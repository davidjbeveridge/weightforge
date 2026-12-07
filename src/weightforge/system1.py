"""System 1 prefill-only readout and early-exit layer-depth evaluation.

Extracts single-pass prefill hidden states from Qwen3.5-9B at configurable
layer depths (e.g., 8, 16, 32), compiles analytical ridge heads and executable
weight-program variants, and evaluates them against matched random controls.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from weightforge.eval_suite import (
    compute_comparison_id,
    format_prompt,
    load_tasks,
    percentile,
    wilson_interval,
)
from weightforge.weight_program import (
    fit_ridge_head,
    magnitude_prune_program,
    matched_random_head_like,
    save_head_with_manifest,
    svd_low_rank_program,
)

STRUCTURED_CATEGORIES = frozenset({"tool_call", "structured_json"})


def task_binary_label(task: dict[str, Any], target: str) -> int:
    """Map a task dict to a binary routing label."""
    cat = task["category"]
    if target == "needs_tool":
        return 1 if cat == "tool_call" else 0
    if target == "needs_structured":
        return 1 if cat in STRUCTURED_CATEGORIES else 0
    if target == "is_code":
        return 1 if cat == "code_gen" else 0
    if target == "is_reasoning":
        return 1 if cat == "reasoning" else 0
    raise ValueError(f"Unknown binary target: {target}")


def predict_linear_head(
    features: np.ndarray, w: np.ndarray, b: np.ndarray, threshold: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute logits, softmax probabilities, and class predictions."""
    logits = features.astype(np.float64) @ w.astype(np.float64) + b.astype(np.float64)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    if threshold is not None and probs.shape[1] == 2:
        preds = (probs[:, 1] >= float(threshold)).astype(np.int64)
    else:
        preds = np.argmax(probs, axis=1)
    return logits, probs, preds


def calibrate_binary_threshold(pos_probs: np.ndarray, y_true: np.ndarray) -> float:
    """Select probability threshold maximizing balanced accuracy on calibration data."""
    scores = np.sort(np.unique(pos_probs.astype(np.float64)))
    if len(scores) < 2:
        return 0.5
    candidates = [0.5] + [float(0.5 * (scores[i] + scores[i + 1])) for i in range(len(scores) - 1)]
    best_t = 0.5
    best_bal = -1.0
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = max(1, int(np.sum(pos_mask)))
    n_neg = max(1, int(np.sum(neg_mask)))
    for t in candidates:
        pred = pos_probs >= t
        tpr = float(np.sum(pred & pos_mask)) / n_pos
        tnr = float(np.sum((~pred) & neg_mask)) / n_neg
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal + 1e-12 or (abs(bal - best_bal) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_bal = bal
            best_t = t
    return round(float(best_t), 6)


def compute_binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, pos_prob: np.ndarray
) -> dict[str, Any]:
    """Compute accuracy, Wilson CI, balanced accuracy, macro-F1, and AUROC."""
    n = int(len(y_true))
    correct = int(np.sum(y_true == y_pred))
    acc = correct / n if n else 0.0
    lo, hi = wilson_interval(correct, n)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    bal_acc = 0.5 * (tpr + tnr)

    f1_pos = (2 * tp) / max(1, 2 * tp + fp + fn)
    f1_neg = (2 * tn) / max(1, 2 * tn + fn + fp)
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    # Exact Mann-Whitney U AUROC
    pos_scores = pos_prob[y_true == 1]
    neg_scores = pos_prob[y_true == 0]
    if len(pos_scores) > 0 and len(neg_scores) > 0:
        wins = 0.0
        for ps in pos_scores:
            wins += float(np.sum(ps > neg_scores)) + 0.5 * float(np.sum(ps == neg_scores))
        auroc = wins / (len(pos_scores) * len(neg_scores))
    else:
        auroc = 0.5

    return {
        "correct": correct,
        "total": n,
        "accuracy": round(acc, 4),
        "accuracy_wilson_95": [lo, hi],
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "auroc": round(auroc, 4),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def compile_head_variants(
    cal_features: np.ndarray,
    cal_labels: np.ndarray,
    num_classes: int,
    out_dir: Path,
    prefix: str,
    donor_ref: str,
    calibration_source: str,
    l2_reg: float = 10.0,
    svd_rank: int = 1,
    keep_ratio: float = 0.25,
    random_seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compile direct, SVD, combined-sparse, and matched-random heads with manifests."""
    w_dir, b_dir = fit_ridge_head(cal_features, cal_labels, num_classes, l2_reg=l2_reg)
    w_svd, svd_meta = svd_low_rank_program(w_dir, rank=svd_rank)
    w_comb, prune_meta = magnitude_prune_program(w_svd, keep_ratio=keep_ratio, rescale=True)
    w_rand, b_rand, rand_meta = matched_random_head_like(w_dir, b_dir, seed=random_seed)

    specs = [
        (
            f"{prefix}_direct_ridge",
            w_dir,
            b_dir,
            [{"op": "ridge_regression", "l2_reg": l2_reg, "num_classes": num_classes}],
        ),
        (
            f"{prefix}_program_svd",
            w_svd,
            b_dir,
            [{"op": "ridge_regression", "l2_reg": l2_reg}, svd_meta],
        ),
        (
            f"{prefix}_program_combined",
            w_comb,
            b_dir,
            [{"op": "ridge_regression", "l2_reg": l2_reg}, svd_meta, prune_meta],
        ),
        (
            f"{prefix}_random_control",
            w_rand,
            b_rand,
            [rand_meta],
        ),
    ]

    compiled: dict[str, dict[str, Any]] = {}
    for cid, w, b, steps in specs:
        threshold = 0.5
        if num_classes == 2:
            _, cal_probs, _ = predict_linear_head(cal_features, w, b)
            threshold = calibrate_binary_threshold(cal_probs[:, 1], cal_labels)
        art = save_head_with_manifest(
            out_dir=out_dir,
            candidate_id=cid,
            tensors={"weight": w, "bias": b},
            program_steps=steps,
            donor_ref=donor_ref,
            calibration_source=calibration_source,
            extra_meta={"threshold": threshold},
        )
        compiled[cid] = {
            "candidate_id": cid,
            "weight": w,
            "bias": b,
            "threshold": threshold,
            "weights_path": str(art.weights_path),
            "manifest_path": str(art.manifest_path),
            "weights_sha256": art.manifest["weights_sha256"],
            "nnz": int(np.count_nonzero(w)),
            "total_params": int(w.size),
        }
    return compiled


def _extract_prefill_hidden_mlx(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_depth: int,
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
) -> tuple[np.ndarray, list[float], list[int], float]:
    """Run single-pass prefill up to `layer_depth` and return L2-normalized features."""
    text_model = model.model  # Qwen3_5TextModel
    layers = text_model.pipeline_layers[:layer_depth]
    ssm_idx = text_model.ssm_idx
    fa_idx = text_model.fa_idx

    # Warmup once for this layer depth so Metal graph compilation is excluded
    warm_ids = mx.array([tokenizer.encode(format_prompt(tokenizer, "Reply ok."))])
    h_w = text_model.embed_tokens(warm_ids)
    fa_m = create_attention_mask(h_w, None) if fa_idx is not None and fa_idx < layer_depth else None
    ssm_m = create_ssm_mask(h_w, None) if ssm_idx is not None and ssm_idx < layer_depth else None
    for layer in layers:
        m = ssm_m if layer.is_linear else fa_m
        h_w = layer(h_w, mask=m, cache=None)
    h_w = text_model.norm(h_w)[:, -1, :]
    mx.eval(h_w)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    feats: list[np.ndarray] = []
    latencies_ms: list[float] = []
    prompt_lens: list[int] = []

    for p in prompts:
        formatted = format_prompt(tokenizer, p)
        toks = tokenizer.encode(formatted)
        prompt_lens.append(len(toks))
        x_ids = mx.array([toks])

        t0 = time.perf_counter()
        h = text_model.embed_tokens(x_ids)
        fa_mask = (
            create_attention_mask(h, None)
            if fa_idx is not None and fa_idx < layer_depth
            else None
        )
        ssm_mask = (
            create_ssm_mask(h, None)
            if ssm_idx is not None and ssm_idx < layer_depth
            else None
        )
        for layer in layers:
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=None)
        last_h = text_model.norm(h)[:, -1, :].astype(mx.float32)
        mx.eval(last_h)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        vec = np.array(last_h[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        feats.append(vec)
        latencies_ms.append(round(elapsed_ms, 3))

    peak_gb = (
        round(mx.get_peak_memory() / (1024**3), 4)
        if hasattr(mx, "get_peak_memory")
        else 0.0
    )
    return np.stack(feats, axis=0), latencies_ms, prompt_lens, peak_gb


def run_system1_experiment(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    cpu_brand: str | None = None,
    layer_depths: tuple[int, ...] = (8, 16, 32),
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-002: System 1 prefill readout + weight-program ablation on GPU."""
    import mlx.core as mx  # type: ignore
    from mlx_lm import load  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore

    mx.random.seed(0)
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    load_seconds = round(time.perf_counter() - t_load0, 3)

    cal_tasks = load_tasks(calibration_path)
    dev_tasks = load_tasks(development_path)
    cal_prompts = [t["prompt"] for t in cal_tasks]
    dev_prompts = [t["prompt"] for t in dev_tasks]

    comparison_id = compute_comparison_id(development_path, "development", cpu_brand)
    depth_results: list[dict[str, Any]] = []
    aborted_early = False

    for depth in layer_depths:
        if deadline_epoch is not None and time.time() > deadline_epoch:
            aborted_early = True
            break

        cal_x, _, _, _ = _extract_prefill_hidden_mlx(
            model, tokenizer, cal_prompts, depth, mx, create_attention_mask, create_ssm_mask
        )
        dev_x, dev_lat_ms, dev_tok_lens, peak_gb = _extract_prefill_hidden_mlx(
            model, tokenizer, dev_prompts, depth, mx, create_attention_mask, create_ssm_mask
        )

        target_reports: dict[str, Any] = {}
        for target in ("needs_tool", "needs_structured"):
            y_cal = np.array([task_binary_label(t, target) for t in cal_tasks], dtype=np.int64)
            y_dev = np.array([task_binary_label(t, target) for t in dev_tasks], dtype=np.int64)

            prefix = f"sys1_L{depth}_{target}"
            compiled = compile_head_variants(
                cal_features=cal_x,
                cal_labels=y_cal,
                num_classes=2,
                out_dir=candidates_dir / f"L{depth}",
                prefix=prefix,
                donor_ref=str(model_path),
                calibration_source=str(calibration_path),
                l2_reg=1.0,
                svd_rank=1,
                keep_ratio=0.25,
                random_seed=42 + depth,
            )

            variants_eval: dict[str, Any] = {}
            for cid, info in compiled.items():
                t_head0 = time.perf_counter()
                _, probs, preds = predict_linear_head(
                    dev_x, info["weight"], info["bias"], threshold=info["threshold"]
                )
                head_ms = (time.perf_counter() - t_head0) * 1000.0
                metrics = compute_binary_metrics(y_dev, preds, probs[:, 1])
                variants_eval[cid] = {
                    **metrics,
                    "threshold": info["threshold"],
                    "nnz": info["nnz"],
                    "total_params": info["total_params"],
                    "head_eval_total_ms": round(head_ms, 4),
                    "weights_path": info["weights_path"],
                    "manifest_path": info["manifest_path"],
                    "weights_sha256": info["weights_sha256"],
                }
            target_reports[target] = variants_eval

        depth_results.append(
            {
                "layer_depth": depth,
                "prefill_p50_ms": round(percentile(dev_lat_ms, 50), 2),
                "prefill_p95_ms": round(percentile(dev_lat_ms, 95), 2),
                "prefill_mean_ms": round(float(np.mean(dev_lat_ms)), 2),
                "mean_prompt_tokens": round(float(np.mean(dev_tok_lens)), 1),
                "peak_memory_gb": peak_gb,
                "under_250ms_p50": bool(percentile(dev_lat_ms, 50) < 250.0),
                "targets": target_reports,
            }
        )

    return {
        "experiment_id": "EXP-002",
        "model_path": str(model_path),
        "calibration_path": str(calibration_path),
        "development_path": str(development_path),
        "comparison_id": comparison_id,
        "load_seconds": load_seconds,
        "aborted_early": aborted_early,
        "depths": depth_results,
    }
