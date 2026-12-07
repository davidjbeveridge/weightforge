"""Jeveration-inspired Parallel Multi-Token Realizer for WeightForge (EXP-004).

Compiles an analytical dual-factorized multi-slot weight program from
calibration prefill hidden states to predict K future token hidden states
strictly in parallel (1, 2, or 4 passes) without autoregressive decoding.
Evaluates strict non-AR token accuracy, prefix match, JSON/task validity,
latency, and matched Frobenius-norm random controls.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from weightforge.eval_suite import (
    DECODING_CONFIG,
    HARNESS_VERSION,
    compute_comparison_id,
    evaluate_response,
    format_prompt,
    load_tasks,
    percentile,
    wilson_interval,
)
from weightforge.weight_program import sha256_file


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (x / norms).astype(np.float32)


def make_shared_latent(dim: int = 64, seed: int = 0) -> np.ndarray:
    """Create a deterministic unit-variance shared stochastic latent vector."""
    if dim <= 0:
        return np.zeros((0,), dtype=np.float32)
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0 / np.sqrt(float(dim)), size=(dim,)).astype(np.float32)
    return z


def fit_dual_parallel_slots(
    x_ctx: np.ndarray,
    y_slots: np.ndarray,
    l2_reg: float = 1.0,
) -> dict[str, np.ndarray]:
    """Fit dual-factorized parallel multi-slot ridge operators.

    Because N_cal << D, the exact ridge solution for slot t is:
        W_t = Y_t^T (X X^T + lambda I)^{-1} X  = B_t @ A
    where A = (X X^T + lambda I)^{-1} X  [R, D_in] is shared across all K slots,
    and B_t = Y_t^T [D_out, R] is slot-specific (R = N_cal).
    Also fits centered mean offsets so zero-mean residual structure is preserved.

    Args:
        x_ctx: [N, D_in] float32 context features.
        y_slots: [N, K, D_out] float32 target pre-lm_head hidden states.
        l2_reg: L2 ridge regularization penalty.

    Returns:
        Dict with 'A' [R, D_in], 'B' [K, D_out, R], 'x_mean' [D_in], 'y_mean' [K, D_out].
    """
    x = np.asarray(x_ctx, dtype=np.float64)
    y = np.asarray(y_slots, dtype=np.float64)
    n, d_in = x.shape
    n_y, k, d_out = y.shape
    if n != n_y:
        raise ValueError(f"Mismatched sample counts: {n} vs {n_y}")

    x_mean = np.mean(x, axis=0, keepdims=True)
    y_mean = np.mean(y, axis=0, keepdims=True)  # [1, K, D_out]
    xc = x - x_mean
    yc = y - y_mean

    gram = xc @ xc.T + float(l2_reg) * np.eye(n, dtype=np.float64)
    gram_inv = np.linalg.inv(gram)
    a_mat = gram_inv @ xc  # [N, D_in]
    # B[k] = yc[:, k, :].T -> [D_out, N]
    b_tensor = np.transpose(yc, (1, 2, 0))  # [K, D_out, N]

    return {
        "A": a_mat.astype(np.float32),
        "B": b_tensor.astype(np.float32),
        "x_mean": x_mean.ravel().astype(np.float32),
        "y_mean": y_mean[0].astype(np.float32),
    }


def predict_parallel_slots(
    x_feat: np.ndarray,
    weights: dict[str, np.ndarray],
) -> np.ndarray:
    """Predict K slot hidden states strictly in parallel from [B, D_in] or [D_in]."""
    x = np.asarray(x_feat, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None, :]
    xc = x - weights["x_mean"][None, :]
    u = xc @ weights["A"].T  # [B, R]
    # H_hat[b, k, d] = sum_r B[k, d, r] * u[b, r] + y_mean[k, d]
    h_hat = np.einsum("kdr,br->bkd", weights["B"], u) + weights["y_mean"][None, :, :]
    return h_hat[0] if single else h_hat


def make_matched_random_parallel(
    weights: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Create a matched Frobenius-norm random control for dual parallel slots."""
    rng = np.random.default_rng(seed)
    a_ref = weights["A"]
    b_ref = weights["B"]

    a_rand = rng.normal(0.0, 1.0, size=a_ref.shape).astype(np.float32)
    a_norm = float(np.linalg.norm(a_rand))
    if a_norm > 1e-12:
        a_rand = a_rand * (float(np.linalg.norm(a_ref)) / a_norm)

    b_rand = rng.normal(0.0, 1.0, size=b_ref.shape).astype(np.float32)
    b_norm = float(np.linalg.norm(b_rand))
    if b_norm > 1e-12:
        b_rand = b_rand * (float(np.linalg.norm(b_ref)) / b_norm)

    return {
        "A": a_rand.astype(np.float32),
        "B": b_rand.astype(np.float32),
        "x_mean": weights["x_mean"].copy(),
        "y_mean": weights["y_mean"].copy(),
    }


def save_parallel_manifest(
    out_dir: Path,
    name: str,
    weights: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> Path:
    """Persist parallel slot weights to safetensors and write SHA-256 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / f"{name}.safetensors"
    save_file(weights, str(st_path))
    manifest_path = out_dir / f"{name}_manifest.json"
    payload = {
        "name": name,
        "weights_file": str(st_path),
        "weights_sha256": sha256_file(st_path),
        "shapes": {k: list(v.shape) for k, v in weights.items()},
        "metadata": metadata,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _logits_from_hidden(model: Any, hidden_batch: Any) -> Any:
    """Project [K, D] or [1, K, D] hidden states to vocabulary logits in one pass."""
    lang = model.language_model
    if lang.args.tie_word_embeddings:
        return lang.model.embed_tokens.as_linear(hidden_batch)
    return lang.lm_head(hidden_batch)


def _collect_calibration_targets(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    num_slots: int,
    mx: Any,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Run donor on calibration prompts to collect prefill states and K target states/tokens."""
    text_model = model.model
    eos_ids = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    pad_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    tok_lists: list[list[int]] = []

    for prompt in prompts:
        formatted = format_prompt(tokenizer, prompt)
        toks = tokenizer.encode(formatted)
        x_ids = mx.array([toks])
        cache = model.language_model.make_cache()

        # Full prefill -> get context state h_ctx (final norm_h)
        h_prefill = text_model(x_ids, cache=cache)
        h_ctx = h_prefill[:, -1, :].astype(mx.float32)
        logits = _logits_from_hidden(model, h_prefill[:, -1:, :])
        next_tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(h_ctx, next_tok)

        ctx_vec = np.array(h_ctx[0], dtype=np.float32)
        x_list.append(ctx_vec)

        slot_vecs: list[np.ndarray] = [ctx_vec]
        gen_toks: list[int] = [int(next_tok[0].item())]

        for _ in range(num_slots - 1):
            if gen_toks[-1] in eos_ids:
                # Pad remaining slots with final hidden state and EOS token
                slot_vecs.append(slot_vecs[-1])
                gen_toks.append(pad_id)
                continue
            h_step = text_model(next_tok[:, None], cache=cache)
            h_vec = h_step[:, -1, :].astype(mx.float32)
            step_logits = _logits_from_hidden(model, h_step[:, -1:, :])
            next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
            mx.eval(h_vec, next_tok)
            slot_vecs.append(np.array(h_vec[0], dtype=np.float32))
            gen_toks.append(int(next_tok[0].item()))

        y_list.append(np.stack(slot_vecs, axis=0))
        tok_lists.append(gen_toks)

    x_arr = _l2_normalize_rows(np.stack(x_list, axis=0))
    y_arr = np.stack(y_list, axis=0).astype(np.float32)
    return x_arr, y_arr, tok_lists


def _parallel_decode_passes(
    model: Any,
    tokenizer: Any,
    x_ctx_norm: np.ndarray,
    stage1_weights: dict[str, np.ndarray],
    refine_weights: dict[str, np.ndarray] | None,
    z_vec: np.ndarray,
    n_passes: int,
    eos_ids: set[int],
    mx: Any,
) -> tuple[list[int], str, float]:
    """Execute strict non-AR parallel realization in 1, 2, or 4 passes."""
    t0 = time.perf_counter()
    feat1 = np.concatenate([x_ctx_norm, z_vec], axis=0)
    h_hat = predict_parallel_slots(feat1, stage1_weights)  # [K, D]

    logits_mx = _logits_from_hidden(model, mx.array(h_hat)[None, :, :])
    pred_ids_mx = mx.argmax(logits_mx[0], axis=-1)
    mx.eval(pred_ids_mx)
    pred_ids = [int(v) for v in np.array(pred_ids_mx, dtype=np.int64).tolist()]

    if n_passes > 1 and refine_weights is not None:
        embed_layer = model.model.embed_tokens
        for _ in range(n_passes - 1):
            emb_mx = embed_layer(mx.array([pred_ids]))[0].astype(mx.float32)  # [K, D]
            mx.eval(emb_mx)
            emb_np = np.array(emb_mx, dtype=np.float32)
            draft_pool = _l2_normalize_rows(np.mean(emb_np, axis=0, keepdims=True))[0]
            feat_ref = np.concatenate([x_ctx_norm, draft_pool, z_vec], axis=0)
            delta_h = predict_parallel_slots(feat_ref, refine_weights)
            h_hat = h_hat + 0.5 * delta_h
            logits_mx = _logits_from_hidden(model, mx.array(h_hat)[None, :, :])
            pred_ids_mx = mx.argmax(logits_mx[0], axis=-1)
            mx.eval(pred_ids_mx)
            pred_ids = [int(v) for v in np.array(pred_ids_mx, dtype=np.int64).tolist()]

    # Truncate at first EOS for text decoding
    trimmed: list[int] = []
    for tid in pred_ids:
        if tid in eos_ids:
            break
        trimmed.append(tid)
    text = tokenizer.decode(trimmed)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return pred_ids, text, elapsed_ms


def _token_match_metrics(pred_ids: list[int], ref_ids: list[int]) -> tuple[float, int]:
    """Compute slot-wise token accuracy and contiguous prefix match length."""
    k = min(len(pred_ids), len(ref_ids))
    if k == 0:
        return 0.0, 0
    exact = sum(1 for a, b in zip(pred_ids[:k], ref_ids[:k]) if a == b)
    prefix = 0
    for a, b in zip(pred_ids[:k], ref_ids[:k]):
        if a == b:
            prefix += 1
        else:
            break
    return exact / float(k), prefix


def run_exp004_parallel_eval(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    out_dir: Path,
    num_slots: int = 16,
    latent_dim: int = 64,
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Compile and evaluate strict non-AR parallel realization (1, 2, 4 passes + random control)."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))
    mx.reset_peak_memory()

    t_load0 = time.perf_counter()
    model, tokenizer = mlx_load(str(model_path))
    load_seconds = round(time.perf_counter() - t_load0, 3)

    eos_ids = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    cal_tasks = load_tasks(calibration_path)
    dev_tasks = load_tasks(development_path)
    comparison_id = compute_comparison_id(development_path, "development", cpu_brand=cpu_brand)

    # 1. Collect calibration context hidden states and K-slot target hidden states
    cal_x, cal_y, _ = _collect_calibration_targets(
        model, tokenizer, [t["prompt"] for t in cal_tasks], num_slots=num_slots, mx=mx
    )

    z_vec = make_shared_latent(dim=latent_dim, seed=7)
    z_cal = np.repeat(z_vec[None, :], cal_x.shape[0], axis=0)
    cal_feat1 = np.concatenate([cal_x, z_cal], axis=1)

    stage1_weights = fit_dual_parallel_slots(cal_feat1, cal_y, l2_reg=1.0)
    random_weights = make_matched_random_parallel(stage1_weights, seed=42)

    # Fit stage-2 residual refinement operator on calibration pass-1 residuals
    cal_h1 = predict_parallel_slots(cal_feat1, stage1_weights)  # [N, K, D]
    cal_res = cal_y - cal_h1
    cal_logits1 = _logits_from_hidden(model, mx.array(cal_h1))
    cal_pred1_mx = mx.argmax(cal_logits1, axis=-1)  # [N, K]
    mx.eval(cal_pred1_mx)
    cal_emb1_mx = model.model.embed_tokens(cal_pred1_mx).astype(mx.float32)  # [N, K, D]
    mx.eval(cal_emb1_mx)
    cal_emb1_np = np.array(cal_emb1_mx, dtype=np.float32)
    cal_pool1 = _l2_normalize_rows(np.mean(cal_emb1_np, axis=1))
    cal_feat_ref = np.concatenate([cal_x, cal_pool1, z_cal], axis=1)
    refine_weights = fit_dual_parallel_slots(cal_feat_ref, cal_res, l2_reg=2.0)

    save_parallel_manifest(
        out_dir,
        "parallel_k16_stage1",
        stage1_weights,
        {"num_slots": num_slots, "latent_dim": latent_dim, "l2_reg": 1.0, "n_cal": int(cal_x.shape[0])},
    )
    save_parallel_manifest(
        out_dir,
        "parallel_k16_refine",
        refine_weights,
        {"num_slots": num_slots, "latent_dim": latent_dim, "l2_reg": 2.0, "n_cal": int(cal_x.shape[0])},
    )

    # 2. Collect dev prefill context states + AR reference first-K tokens for token accuracy
    dev_x, _, dev_ref_toks = _collect_calibration_targets(
        model, tokenizer, [t["prompt"] for t in dev_tasks], num_slots=num_slots, mx=mx
    )

    configs = [
        ("parallel_1pass", stage1_weights, None, 1, z_vec),
        ("parallel_2pass", stage1_weights, refine_weights, 2, z_vec),
        ("parallel_4pass", stage1_weights, refine_weights, 4, z_vec),
        ("parallel_1pass_no_z", stage1_weights, None, 1, np.zeros_like(z_vec)),
        ("parallel_random_control", random_weights, None, 1, z_vec),
    ]

    variants: dict[str, Any] = {}
    aborted_early = False
    eval_tmp = out_dir / "tmp"
    eval_tmp.mkdir(parents=True, exist_ok=True)

    for cfg_name, w1, wref, n_passes, z_use in configs:
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        task_rows: list[dict[str, Any]] = []
        t_cfg0 = time.perf_counter()
        for idx, task in enumerate(dev_tasks):
            pred_ids, text, realize_ms = _parallel_decode_passes(
                model=model,
                tokenizer=tokenizer,
                x_ctx_norm=dev_x[idx],
                stage1_weights=w1,
                refine_weights=wref,
                z_vec=z_use,
                n_passes=n_passes,
                eos_ids=eos_ids,
                mx=mx,
            )
            ev = evaluate_response(task, text, eval_tmp)
            tok_acc, prefix_len = _token_match_metrics(pred_ids, dev_ref_toks[idx])
            task_rows.append(
                {
                    "id": task["id"],
                    "category": task["category"],
                    "passed": bool(ev.get("passed", False)),
                    "schema_valid": bool(ev.get("schema_valid", False)),
                    "false_refusal": bool(ev.get("false_refusal", False)),
                    "token_acc_k": round(tok_acc, 4),
                    "prefix_match": prefix_len,
                    "realize_ms": round(realize_ms, 2),
                    "neural_passes": n_passes,
                    "response_preview": text[:160],
                }
            )

        total_s = round(time.perf_counter() - t_cfg0, 3)
        n_done = len(task_rows)
        n_passed = sum(1 for r in task_rows if r["passed"])
        n_schema = sum(1 for r in task_rows if r["schema_valid"])
        mean_tok_acc = round(sum(r["token_acc_k"] for r in task_rows) / max(1, n_done), 4)
        mean_prefix = round(sum(r["prefix_match"] for r in task_rows) / max(1, n_done), 2)
        p50_ms = round(percentile([r["realize_ms"] for r in task_rows], 50.0), 2)
        p95_ms = round(percentile([r["realize_ms"] for r in task_rows], 95.0), 2)

        by_cat: dict[str, Any] = {}
        for cat in sorted({r["category"] for r in task_rows}):
            cr = [r for r in task_rows if r["category"] == cat]
            by_cat[cat] = {
                "passed": sum(1 for r in cr if r["passed"]),
                "total": len(cr),
                "mean_token_acc_k": round(sum(r["token_acc_k"] for r in cr) / len(cr), 4),
                "mean_prefix_match": round(sum(r["prefix_match"] for r in cr) / len(cr), 2),
            }

        variants[cfg_name] = {
            "n_passes": n_passes,
            "total_tasks": n_done,
            "passed": n_passed,
            "pass_rate": round(n_passed / max(1, n_done), 4),
            "pass_rate_wilson_95": list(wilson_interval(n_passed, n_done)),
            "schema_valid_rate": round(n_schema / max(1, n_done), 4),
            "mean_token_acc_k": mean_tok_acc,
            "mean_prefix_match": mean_prefix,
            "p50_realize_ms": p50_ms,
            "p95_realize_ms": p95_ms,
            "total_realize_seconds": total_s,
            "by_category": by_cat,
            "tasks": task_rows,
        }

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4)
    return {
        "experiment_id": "EXP-004",
        "candidate_id": "wf-parallel-k16-v1",
        "model_path": str(model_path),
        "evaluation_split": "development",
        "comparison_id": comparison_id,
        "harness_version": HARNESS_VERSION,
        "decoding": DECODING_CONFIG,
        "num_slots": num_slots,
        "latent_dim": latent_dim,
        "load_seconds": load_seconds,
        "peak_memory_gb": peak_gb,
        "aborted_early": aborted_early,
        "variants": variants,
    }
