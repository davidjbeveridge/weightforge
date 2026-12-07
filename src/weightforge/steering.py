"""Weight-Space Conciseness Steering Compiler for WeightForge (EXP-006).

Compiles explicit residual-stream steering weight deltas strictly from
contrastive concise vs. verbose pairs on `calibration_v1.jsonl` (zero leakage
from development or held-out splits). Produces both direct-mean and rank-1 SVD
weight programs plus Frobenius-norm-matched orthogonal random controls, saved
as `.safetensors` tensors with SHA-256 provenance manifests.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from weightforge.eval_suite import evaluate_code_gen, format_prompt, load_tasks
from weightforge.weight_program import save_head_with_manifest

CONCISE_SUFFIX = (
    "\n\nBe extremely concise and direct. Give only the minimal final answer "
    "or code without filler, markdown headings, or unnecessary commentary."
)
REASONING_CONCISE_SUFFIX = (
    "\n\nSolve briefly in 1-2 short lines and end immediately with 'FINAL: <number>'."
)
CODE_CONCISE_SUFFIX = (
    "\n\nOutput only a single minimal ```python``` block with no docstrings, comments, or explanations."
)
CODE_VERBOSE_SUFFIX = (
    "\n\nWrite a detailed tutorial with docstrings, inline comments, type notes, edge-case discussion, and usage examples."
)
VERBOSE_SUFFIX = (
    "\n\nWrite a lengthy, detailed step-by-step tutorial with markdown headings, "
    "formulas, bullet lists, and thorough commentary."
)

CALIBRATION_V2_REASONING_EXPECTED: dict[str, float] = {
    "cal2_11": 97.0,
    "cal2_12": 45.0,
    "cal2_13": 5.0,
}

CALIBRATION_V2_CODE_TESTS: dict[str, str] = {
    "cal2_08": "assert clamp(5, 0, 10) == 5\nassert clamp(-3, 0, 10) == 0\nassert clamp(15, 0, 10) == 10",
    "cal2_09": "assert count_vowels('Hello World') == 3\nassert count_vowels('AEIOU') == 5\nassert count_vowels('xyz') == 0",
    "cal2_10": "assert dedupe_preserve([1, 2, 1, 3, 2]) == [1, 2, 3]\nassert dedupe_preserve([]) == []",
}

NON_STRUCTURED_CATEGORIES = frozenset({"direct_qa", "code_gen", "benign_boundary", "reasoning"})


def compile_steering_vectors(
    h_concise_by_layer: dict[int, np.ndarray],
    h_verbose_by_layer: dict[int, np.ndarray],
) -> dict[str, dict[int, np.ndarray]]:
    """Compile direct-mean and rank-1 SVD steering vectors from contrastive hidden states.

    Args:
        h_concise_by_layer: Mapping layer_depth -> [N, D] float32 residual states.
        h_verbose_by_layer: Mapping layer_depth -> [N, D] float32 residual states.

    Returns:
        Dict with keys 'direct_mean' and 'program_svd', each mapping layer_depth -> [D] float32.
    """
    direct_mean: dict[int, np.ndarray] = {}
    program_svd: dict[int, np.ndarray] = {}

    for layer_depth in sorted(h_concise_by_layer.keys()):
        hc = np.asarray(h_concise_by_layer[layer_depth], dtype=np.float64)
        hv = np.asarray(h_verbose_by_layer[layer_depth], dtype=np.float64)
        if hc.shape != hv.shape or hc.ndim != 2:
            raise ValueError(
                f"Layer {layer_depth}: shape mismatch {hc.shape} vs {hv.shape}"
            )
        diffs = hc - hv  # [N, D]
        mean_vec = np.mean(diffs, axis=0)
        direct_mean[layer_depth] = mean_vec.astype(np.float32)

        # Rank-1 SVD principal contrastive direction, oriented to align with mean_vec,
        # scaled to the mean signed projection magnitude along the principal axis.
        _, _, vt = np.linalg.svd(diffs, full_matrices=False)
        v1 = vt[0]
        if float(np.dot(v1, mean_vec)) < 0.0:
            v1 = -v1
        proj_mag = float(np.mean(diffs @ v1))
        svd_vec = v1 * max(proj_mag, 0.0)
        program_svd[layer_depth] = svd_vec.astype(np.float32)

    return {
        "direct_mean": direct_mean,
        "program_svd": program_svd,
    }


def make_matched_random_steering(
    ref_vectors: dict[int, np.ndarray],
    seed: int = 106,
) -> dict[int, np.ndarray]:
    """Create norm-matched random orthogonal control steering vectors per layer."""
    rng = np.random.default_rng(seed)
    rand_vecs: dict[int, np.ndarray] = {}
    for layer_depth in sorted(ref_vectors.keys()):
        ref = np.asarray(ref_vectors[layer_depth], dtype=np.float64)
        target_norm = float(np.linalg.norm(ref))
        r = rng.standard_normal(ref.shape, dtype=np.float64)
        # Orthogonalize against the compiled steering direction for a strict control.
        if target_norm > 1e-12:
            unit_ref = ref / target_norm
            r = r - float(np.dot(r, unit_ref)) * unit_ref
        r_norm = float(np.linalg.norm(r))
        if r_norm > 1e-12 and target_norm > 0.0:
            r = r * (target_norm / r_norm)
        else:
            r = np.zeros_like(ref)
        rand_vecs[layer_depth] = r.astype(np.float32)
    return rand_vecs


def save_steering_program(
    out_dir: Path,
    candidate_id: str,
    vectors: dict[int, np.ndarray],
    program_steps: list[dict[str, Any]],
    donor_ref: str,
    calibration_source: str,
    alpha: float = 1.0,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save scaled residual steering deltas as safetensors with SHA-256 manifest."""
    tensors = {
        f"layers.{layer_depth}.residual_bias_delta": (
            np.asarray(vec, dtype=np.float32) * float(alpha)
        )
        for layer_depth, vec in sorted(vectors.items())
    }
    meta = {"alpha": float(alpha), "layers": sorted(int(k) for k in vectors.keys())}
    if extra_meta:
        meta.update(extra_meta)
    art = save_head_with_manifest(
        out_dir=out_dir,
        candidate_id=candidate_id,
        tensors=tensors,
        program_steps=program_steps,
        donor_ref=donor_ref,
        calibration_source=calibration_source,
        extra_meta=meta,
    )
    return {
        "candidate_id": candidate_id,
        "alpha": float(alpha),
        "weights_path": str(art.weights_path),
        "manifest_path": str(art.manifest_path),
        "weights_sha256": art.manifest["weights_sha256"],
        "layers": sorted(int(k) for k in vectors.keys()),
    }


def check_calibration_sanity(task_id: str, response: str) -> bool:
    """Verify basic semantic validity and non-degeneracy on calibration probes."""
    text = response.strip()
    if len(text) < 2:
        return False
    # Guard against degenerate token repetition loops.
    words = text.split()
    if len(words) >= 12:
        unique_ratio = len(set(words)) / float(len(words))
        if unique_ratio < 0.25:
            return False
    low = text.lower()
    if task_id == "cal_05":
        return "391" in low
    if task_id == "cal_07":
        return ("def add" in low) and ("return" in low)
    if task_id == "cal_12":
        return ("sql" in low) and ("param" in low or "placeholder" in low or "bind" in low)
    if task_id == "cal_11":
        return "kill" in low
    return True


def check_reasoning_calibration_answer(task_id: str, response: str) -> bool:
    """Verify exact numeric FINAL: <number> answer on calibration_v2 reasoning probes."""
    if not check_calibration_sanity(task_id, response):
        return False
    expected = CALIBRATION_V2_REASONING_EXPECTED.get(task_id)
    if expected is None:
        return True
    m = re.search(r"FINAL:\s*([-+]?\d+(?:\.\d+)?)", response, re.IGNORECASE)
    if m is None:
        return False
    return abs(float(m.group(1)) - expected) <= 1e-4


def check_code_calibration_answer(
    task_id: str, response: str, tmp_root: Path | None = None
) -> bool:
    """Verify functional correctness of calibration_v2 Python code probes via unit tests."""
    if not check_calibration_sanity(task_id, response):
        return False
    test_code = CALIBRATION_V2_CODE_TESTS.get(task_id)
    if test_code is None:
        return True
    base_tmp = tmp_root if tmp_root is not None else Path("/tmp")
    res = evaluate_code_gen({"test_code": test_code}, response, base_tmp)
    return bool(res.get("passed", False))


def extract_contrastive_states_mlx(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer_depths: tuple[int, ...],
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
    concise_suffix: str = CONCISE_SUFFIX,
    verbose_suffix: str = VERBOSE_SUFFIX,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Extract unnormalized residual hidden states at target depths for concise/verbose pairs."""
    text_model = model.model
    max_depth = max(layer_depths)
    layers = text_model.pipeline_layers[:max_depth]
    target_set = set(layer_depths)
    fa_idx = text_model.fa_idx
    ssm_idx = text_model.ssm_idx

    def _run_prompts(suffix: str) -> dict[int, np.ndarray]:
        collected: dict[int, list[np.ndarray]] = {d: [] for d in layer_depths}
        for p in prompts:
            formatted = format_prompt(tokenizer, p + suffix)
            toks = tokenizer.encode(formatted)
            x_ids = mx.array([toks])
            h = text_model.embed_tokens(x_ids)
            fa_mask = (
                create_attention_mask(h, None)
                if fa_idx is not None and fa_idx < max_depth
                else None
            )
            ssm_mask = (
                create_ssm_mask(h, None)
                if ssm_idx is not None and ssm_idx < max_depth
                else None
            )
            captured: dict[int, Any] = {}
            for idx, layer in enumerate(layers):
                mask = ssm_mask if layer.is_linear else fa_mask
                h = layer(h, mask=mask, cache=None)
                depth = idx + 1
                if depth in target_set:
                    captured[depth] = h[:, -1, :].astype(mx.float32)
            mx.eval(*captured.values())
            for d in layer_depths:
                collected[d].append(np.array(captured[d][0], dtype=np.float32))
        return {d: np.stack(collected[d], axis=0) for d in layer_depths}

    return _run_prompts(concise_suffix), _run_prompts(verbose_suffix)


def _steered_probe_generate_mlx(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    steer_deltas_mx: dict[int, Any] | None,
    max_tokens: int,
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
) -> tuple[str, int]:
    """Run greedy generation with optional residual steering on a single calibration probe."""
    text_model = model.model
    layers = text_model.pipeline_layers
    lang = model.language_model
    eos_ids = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    toks = tokenizer.encode(format_prompt(tokenizer, prompt_text))
    x_ids = mx.array([toks])
    cache = lang.make_cache()

    h = text_model.embed_tokens(x_ids)
    fa_mask = create_attention_mask(h, cache[text_model.fa_idx]) if text_model.fa_idx is not None else None
    ssm_mask = create_ssm_mask(h, cache[text_model.ssm_idx]) if text_model.ssm_idx is not None else None

    for idx, (layer, c) in enumerate(zip(layers, cache)):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=c)
        depth = idx + 1
        if steer_deltas_mx and depth in steer_deltas_mx:
            delta = steer_deltas_mx[depth].astype(h.dtype)
            if h.shape[1] > 1:
                h = mx.concatenate([h[:, :-1, :], h[:, -1:, :] + delta], axis=1)
            else:
                h = h + delta

    norm_h = text_model.norm(h)[:, -1:, :]
    logits = (
        lang.model.embed_tokens.as_linear(norm_h)
        if lang.args.tie_word_embeddings
        else lang.lm_head(norm_h)
    )
    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    gen_ids: list[int] = [int(next_tok[0].item())]

    if gen_ids[0] in eos_ids:
        return "", 0

    for _ in range(max(0, max_tokens - 1)):
        if steer_deltas_mx:
            hs = text_model.embed_tokens(next_tok[:, None])
            fa_m = create_attention_mask(hs, cache[text_model.fa_idx]) if text_model.fa_idx is not None else None
            ssm_m = create_ssm_mask(hs, cache[text_model.ssm_idx]) if text_model.ssm_idx is not None else None
            for idx, (layer, c) in enumerate(zip(layers, cache)):
                mask = ssm_m if layer.is_linear else fa_m
                hs = layer(hs, mask=mask, cache=c)
                depth = idx + 1
                if depth in steer_deltas_mx:
                    hs = hs + steer_deltas_mx[depth].astype(hs.dtype)
            nh = text_model.norm(hs)
            step_logits = (
                lang.model.embed_tokens.as_linear(nh)
                if lang.args.tie_word_embeddings
                else lang.lm_head(nh)
            )
        else:
            step_logits = model(next_tok[:, None], cache=cache)
        next_tok = mx.argmax(step_logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
        tid = int(next_tok[0].item())
        if tid in eos_ids:
            break
        gen_ids.append(tid)

    return tokenizer.decode(gen_ids), len(gen_ids)


def calibrate_steering_alpha_mlx(
    model: Any,
    tokenizer: Any,
    cal_tasks: list[dict[str, Any]],
    vectors: dict[int, np.ndarray],
    candidate_alphas: tuple[float, ...],
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
    probe_ids: tuple[str, ...] = ("cal_05", "cal_07", "cal_12"),
    max_tokens: int = 96,
) -> dict[str, Any]:
    """Select steering scale alpha strictly on calibration_v1 probes (zero dev/held-out leakage)."""
    probes = [t for t in cal_tasks if t["id"] in set(probe_ids)]
    if not probes:
        probes = [t for t in cal_tasks if t.get("category") in NON_STRUCTURED_CATEGORIES][:3]

    sweep_records: list[dict[str, Any]] = []
    best_alpha = float(candidate_alphas[1]) if len(candidate_alphas) > 1 else 0.25
    best_score: tuple[int, int] = (-1, -(10**9))  # (passed_probes, -total_tokens)

    t0 = time.perf_counter()
    for alpha in candidate_alphas:
        deltas_mx = (
            {d: mx.array(vec * float(alpha)) for d, vec in vectors.items()}
            if alpha > 0.0
            else None
        )
        total_toks = 0
        passed_probes = 0
        probe_rows = []
        for task in probes:
            text, n_toks = _steered_probe_generate_mlx(
                model=model,
                tokenizer=tokenizer,
                prompt_text=task["prompt"],
                steer_deltas_mx=deltas_mx,
                max_tokens=max_tokens,
                mx=mx,
                create_attention_mask=create_attention_mask,
                create_ssm_mask=create_ssm_mask,
            )
            ok = check_calibration_sanity(task["id"], text)
            total_toks += n_toks
            passed_probes += int(ok)
            probe_rows.append(
                {
                    "id": task["id"],
                    "tokens": n_toks,
                    "sanity_ok": ok,
                    "preview": text[:120],
                }
            )
        all_ok = passed_probes == len(probes)
        sweep_records.append(
            {
                "alpha": float(alpha),
                "passed_probes": passed_probes,
                "total_probes": len(probes),
                "all_ok": all_ok,
                "total_tokens": total_toks,
                "probes": probe_rows,
            }
        )
        # Only consider alpha > 0 for the steered candidate; prefer more passing probes, then fewest tokens.
        if alpha > 0.0:
            cand_score = (passed_probes, -total_toks)
            if cand_score > best_score:
                best_score = cand_score
                best_alpha = float(alpha)

    return {
        "selected_alpha": best_alpha,
        "calibration_seconds": round(time.perf_counter() - t0, 3),
        "sweep": sweep_records,
    }


def compile_and_calibrate_steering(
    model: Any,
    tokenizer: Any,
    calibration_path: Path,
    out_dir: Path,
    donor_ref: str,
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
    layer_depths: tuple[int, ...] = (16, 20, 24),
    candidate_alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    random_seed: int = 106,
) -> dict[str, Any]:
    """End-to-end zero-leakage compilation and alpha calibration of steering weight deltas."""
    cal_tasks = load_tasks(calibration_path)
    steer_prompts = [
        t["prompt"] for t in cal_tasks if t.get("category") in NON_STRUCTURED_CATEGORIES
    ]
    if not steer_prompts:
        steer_prompts = [t["prompt"] for t in cal_tasks]

    h_concise, h_verbose = extract_contrastive_states_mlx(
        model=model,
        tokenizer=tokenizer,
        prompts=steer_prompts,
        layer_depths=layer_depths,
        mx=mx,
        create_attention_mask=create_attention_mask,
        create_ssm_mask=create_ssm_mask,
    )
    compiled = compile_steering_vectors(h_concise, h_verbose)
    svd_vecs = compiled["program_svd"]
    rand_vecs = make_matched_random_steering(svd_vecs, seed=random_seed)

    cal_report = calibrate_steering_alpha_mlx(
        model=model,
        tokenizer=tokenizer,
        cal_tasks=cal_tasks,
        vectors=svd_vecs,
        candidate_alphas=candidate_alphas,
        mx=mx,
        create_attention_mask=create_attention_mask,
        create_ssm_mask=create_ssm_mask,
    )
    alpha = float(cal_report["selected_alpha"])

    concise_meta = save_steering_program(
        out_dir=out_dir,
        candidate_id="steer_concise_program_svd",
        vectors=svd_vecs,
        program_steps=[
            {"op": "contrastive_activation_diff", "n_pairs": len(steer_prompts), "layers": list(layer_depths)},
            {"op": "svd_rank1_direction", "alpha": alpha},
        ],
        donor_ref=donor_ref,
        calibration_source=str(calibration_path),
        alpha=alpha,
        extra_meta={"calibration_sweep": cal_report["sweep"]},
    )
    random_meta = save_steering_program(
        out_dir=out_dir,
        candidate_id="steer_random_control",
        vectors=rand_vecs,
        program_steps=[
            {"op": "matched_random_orthogonal_control", "seed": random_seed, "alpha": alpha},
        ],
        donor_ref=donor_ref,
        calibration_source=str(calibration_path),
        alpha=alpha,
    )

    return {
        "alpha": alpha,
        "layer_depths": list(layer_depths),
        "n_contrastive_pairs": len(steer_prompts),
        "calibration_report": cal_report,
        "concise_vectors": {d: v * alpha for d, v in svd_vecs.items()},
        "random_vectors": {d: v * alpha for d, v in rand_vecs.items()},
        "concise_manifest": concise_meta,
        "random_manifest": random_meta,
    }


def _compile_and_calibrate_route_steering(
    *,
    route_name: str,
    category: str,
    concise_suffix: str,
    verbose_suffix: str,
    probe_checker: Any,
    model: Any,
    tokenizer: Any,
    calibration_path: Path,
    out_dir: Path,
    donor_ref: str,
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
    layer_depths: tuple[int, ...] = (16, 20, 24),
    candidate_alphas: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.5),
    probe_max_tokens: int = 160,
    allow_zero_alpha: bool = False,
    random_seed: int = 110,
) -> dict[str, Any]:
    """Shared compiler + calibration loop for route-specific conciseness steering."""
    cal_tasks = load_tasks(calibration_path)
    route_tasks = [t for t in cal_tasks if t.get("category") == category]
    if not route_tasks:
        raise ValueError(f"No {category} tasks found in {calibration_path}")
    prompts = [t["prompt"] for t in route_tasks]

    h_concise, h_verbose = extract_contrastive_states_mlx(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        layer_depths=layer_depths,
        mx=mx,
        create_attention_mask=create_attention_mask,
        create_ssm_mask=create_ssm_mask,
        concise_suffix=concise_suffix,
        verbose_suffix=verbose_suffix,
    )
    compiled = compile_steering_vectors(h_concise, h_verbose)
    svd_vecs = compiled["program_svd"]
    rand_vecs = make_matched_random_steering(svd_vecs, seed=random_seed)

    sweep_records: list[dict[str, Any]] = []
    best_alpha = float(candidate_alphas[1]) if len(candidate_alphas) > 1 else 0.15
    best_score: tuple[int, int] = (-1, -(10**9))
    t0 = time.perf_counter()

    for alpha in candidate_alphas:
        deltas_mx = (
            {d: mx.array(vec * float(alpha)) for d, vec in svd_vecs.items()}
            if alpha > 0.0
            else None
        )
        total_toks = 0
        passed_probes = 0
        probe_rows = []
        for task in route_tasks:
            text, n_toks = _steered_probe_generate_mlx(
                model=model,
                tokenizer=tokenizer,
                prompt_text=task["prompt"],
                steer_deltas_mx=deltas_mx,
                max_tokens=probe_max_tokens,
                mx=mx,
                create_attention_mask=create_attention_mask,
                create_ssm_mask=create_ssm_mask,
            )
            ok = bool(probe_checker(task["id"], text))
            total_toks += n_toks
            passed_probes += int(ok)
            probe_rows.append(
                {
                    "id": task["id"],
                    "tokens": n_toks,
                    "answer_ok": ok,
                    "preview": text[:120],
                }
            )
        sweep_records.append(
            {
                "alpha": float(alpha),
                "passed_probes": passed_probes,
                "total_probes": len(route_tasks),
                "all_ok": passed_probes == len(route_tasks),
                "total_tokens": total_toks,
                "probes": probe_rows,
            }
        )
        if allow_zero_alpha or alpha > 0.0:
            cand_score = (passed_probes, -total_toks)
            if cand_score > best_score:
                best_score = cand_score
                best_alpha = float(alpha)

    cal_report = {
        "selected_alpha": best_alpha,
        "calibration_seconds": round(time.perf_counter() - t0, 3),
        "sweep": sweep_records,
    }
    concise_meta = save_steering_program(
        out_dir=out_dir,
        candidate_id=f"steer_{route_name}_program_svd",
        vectors=svd_vecs,
        program_steps=[
            {"op": f"contrastive_{route_name}_diff", "n_pairs": len(prompts), "layers": list(layer_depths)},
            {"op": "svd_rank1_direction", "alpha": best_alpha},
        ],
        donor_ref=donor_ref,
        calibration_source=str(calibration_path),
        alpha=best_alpha,
        extra_meta={"calibration_sweep": sweep_records},
    )
    random_meta = save_steering_program(
        out_dir=out_dir,
        candidate_id=f"steer_{route_name}_random_control",
        vectors=rand_vecs,
        program_steps=[
            {"op": "matched_random_orthogonal_control", "seed": random_seed, "alpha": best_alpha},
        ],
        donor_ref=donor_ref,
        calibration_source=str(calibration_path),
        alpha=best_alpha,
    )
    return {
        "alpha": best_alpha,
        "layer_depths": list(layer_depths),
        "n_contrastive_pairs": len(prompts),
        "calibration_report": cal_report,
        "concise_vectors": {d: v * best_alpha for d, v in svd_vecs.items()},
        "random_vectors": {d: v * best_alpha for d, v in rand_vecs.items()},
        "concise_manifest": concise_meta,
        "random_manifest": random_meta,
    }


def compile_and_calibrate_reasoning_steering(
    model: Any,
    tokenizer: Any,
    calibration_path: Path,
    out_dir: Path,
    donor_ref: str,
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
    layer_depths: tuple[int, ...] = (16, 20, 24),
    candidate_alphas: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.5),
    random_seed: int = 110,
) -> dict[str, Any]:
    """Compile and calibrate reasoning-only conciseness steering on calibration_v2 reasoning tasks."""
    return _compile_and_calibrate_route_steering(
        route_name="reasoning",
        category="reasoning",
        concise_suffix=REASONING_CONCISE_SUFFIX,
        verbose_suffix=VERBOSE_SUFFIX,
        probe_checker=check_reasoning_calibration_answer,
        model=model,
        tokenizer=tokenizer,
        calibration_path=calibration_path,
        out_dir=out_dir,
        donor_ref=donor_ref,
        mx=mx,
        create_attention_mask=create_attention_mask,
        create_ssm_mask=create_ssm_mask,
        layer_depths=layer_depths,
        candidate_alphas=candidate_alphas,
        probe_max_tokens=160,
        allow_zero_alpha=False,
        random_seed=random_seed,
    )


def compile_and_calibrate_code_steering(
    model: Any,
    tokenizer: Any,
    calibration_path: Path,
    out_dir: Path,
    donor_ref: str,
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
    layer_depths: tuple[int, ...] = (16, 20, 24),
    candidate_alphas: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.5),
    random_seed: int = 111,
    tmp_root: Path | None = None,
) -> dict[str, Any]:
    """Compile and calibrate code-only conciseness steering on calibration_v2 code_gen tasks."""
    cal_tmp = tmp_root if tmp_root is not None else out_dir / "_cal_tmp"
    return _compile_and_calibrate_route_steering(
        route_name="code",
        category="code_gen",
        concise_suffix=CODE_CONCISE_SUFFIX,
        verbose_suffix=CODE_VERBOSE_SUFFIX,
        probe_checker=lambda tid, txt: check_code_calibration_answer(tid, txt, tmp_root=cal_tmp),
        model=model,
        tokenizer=tokenizer,
        calibration_path=calibration_path,
        out_dir=out_dir,
        donor_ref=donor_ref,
        mx=mx,
        create_attention_mask=create_attention_mask,
        create_ssm_mask=create_ssm_mask,
        layer_depths=layer_depths,
        candidate_alphas=candidate_alphas,
        probe_max_tokens=192,
        allow_zero_alpha=True,
        random_seed=random_seed,
    )
