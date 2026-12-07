"""Methodologically sound multi-pass interleaved evaluation and paired statistics."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors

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


def paired_bootstrap_ci(
    baseline_ms: list[float],
    candidate_ms: list[float],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute paired speedup ratio (sum baseline / sum candidate) with 95% bootstrap CI."""
    if len(baseline_ms) != len(candidate_ms) or not baseline_ms:
        return {"point": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    b_arr = np.asarray(baseline_ms, dtype=np.float64)
    c_arr = np.asarray(candidate_ms, dtype=np.float64)
    point = float(np.sum(b_arr) / max(1e-9, np.sum(c_arr)))
    rng = np.random.default_rng(seed)
    n = len(baseline_ms)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = np.sum(b_arr[idx]) / max(1e-9, np.sum(c_arr[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "point": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def mcnemar_exact(
    baseline_passed: list[bool],
    candidate_passed: list[bool],
) -> dict[str, Any]:
    """Compute exact two-sided McNemar test on paired binary outcomes."""
    if len(baseline_passed) != len(candidate_passed):
        raise ValueError("Paired lists must have equal length.")
    both_pass = 0
    both_fail = 0
    cand_only = 0
    base_only = 0
    for b, c in zip(baseline_passed, candidate_passed):
        if b and c:
            both_pass += 1
        elif not b and not c:
            both_fail += 1
        elif c and not b:
            cand_only += 1
        else:
            base_only += 1
    discordant = cand_only + base_only
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(cand_only, base_only)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5**discordant)
        p_val = min(1.0, 2.0 * tail)
    return {
        "both_pass": both_pass,
        "both_fail": both_fail,
        "candidate_only_wins": cand_only,
        "baseline_only_wins": base_only,
        "exact_p": round(float(p_val), 4),
    }


def summarize_task_passes(latencies_ms: list[float]) -> dict[str, float]:
    """Return median, IQR, and mean for repeated warm passes of a single task."""
    if not latencies_ms:
        return {"median_ms": 0.0, "iqr_ms": 0.0, "mean_ms": 0.0}
    q25 = percentile(latencies_ms, 25.0)
    q50 = percentile(latencies_ms, 50.0)
    q75 = percentile(latencies_ms, 75.0)
    return {
        "median_ms": round(q50, 2),
        "iqr_ms": round(max(0.0, q75 - q25), 2),
        "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
    }


def _load_saved_sys1_heads(
    cand_dir: Path,
    variant: str = "program_svd",
    layer_depth: int = 16,
) -> dict[str, dict[str, Any]]:
    """Load precompiled System 1 head weights and manifests without refitting."""
    heads: dict[str, dict[str, Any]] = {}
    for target in ("needs_tool", "needs_structured"):
        stem = f"sys1_L{layer_depth}_{target}_{variant}"
        w_path = cand_dir / f"{stem}.safetensors"
        m_path = cand_dir / f"{stem}_manifest.json"
        if not w_path.exists() or not m_path.exists():
            raise FileNotFoundError(f"Saved System 1 head missing: {w_path}")
        weights = load_safetensors(str(w_path))
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        heads[target] = {
            "weight": np.asarray(weights["weight"], dtype=np.float32),
            "bias": np.asarray(weights["bias"], dtype=np.float32),
            "threshold": float(manifest.get("threshold", 0.5)),
            "manifest_path": str(m_path),
        }
    return heads


def aggregate_multipass_runs(
    tasks: list[dict[str, Any]],
    candidate_ids: list[str],
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]],
    donor_id: str = "donor-qwen3.5-9b-4bit",
) -> dict[str, Any]:
    """Aggregate per-task interleaved multi-pass runs into paired CIs and breakdowns."""
    donor_task_medians: list[float] = []
    donor_task_passed: list[bool] = []
    for t in tasks:
        runs = per_cand_runs[donor_id][t["id"]]
        donor_task_medians.append(summarize_task_passes([r["latency_ms"] for r in runs])["median_ms"])
        donor_task_passed.append(all(r["passed"] for r in runs) if runs else False)

    candidate_summaries: dict[str, Any] = {}
    for cid in candidate_ids:
        task_summaries: list[dict[str, Any]] = []
        cand_medians: list[float] = []
        cand_passed: list[bool] = []
        for idx, t in enumerate(tasks):
            runs = per_cand_runs[cid][t["id"]]
            stats = summarize_task_passes([r["latency_ms"] for r in runs])
            passed_consistent = all(r["passed"] for r in runs) if runs else False
            cand_medians.append(stats["median_ms"])
            cand_passed.append(passed_consistent)
            task_summaries.append(
                {
                    "id": t["id"],
                    "category": t["category"],
                    "passed": passed_consistent,
                    "pass_consistency": f"{sum(1 for r in runs if r['passed'])}/{len(runs)}",
                    "median_ms": stats["median_ms"],
                    "iqr_ms": stats["iqr_ms"],
                    "paired_speedup_vs_donor": round(
                        donor_task_medians[idx] / max(1e-6, stats["median_ms"]), 4
                    ),
                }
            )

        n_tasks = len(task_summaries)
        n_pass = sum(1 for r in task_summaries if r["passed"])
        total_median_s = round(sum(cand_medians) / 1000.0, 3)
        speedup_ci = paired_bootstrap_ci(donor_task_medians, cand_medians, n_boot=1000, seed=0)
        mcnemar = mcnemar_exact(donor_task_passed, cand_passed)

        by_cat: dict[str, Any] = {}
        for cat in sorted({t["category"] for t in tasks}):
            c_rows = [r for r in task_summaries if r["category"] == cat]
            d_rows = [
                donor_task_medians[i]
                for i, t in enumerate(tasks)
                if t["category"] == cat
            ]
            c_meds = [r["median_ms"] for r in c_rows]
            by_cat[cat] = {
                "passed": sum(1 for r in c_rows if r["passed"]),
                "total": len(c_rows),
                "median_total_ms": round(sum(c_meds), 2),
                "paired_speedup_vs_donor": round(sum(d_rows) / max(1e-6, sum(c_meds)), 4),
            }

        candidate_summaries[cid] = {
            "total_tasks": n_tasks,
            "passed": n_pass,
            "pass_rate": round(n_pass / max(1, n_tasks), 4),
            "pass_rate_wilson_95": list(wilson_interval(n_pass, n_tasks)),
            "total_median_seconds": total_median_s,
            "p50_task_median_ms": round(percentile(cand_medians, 50.0), 2),
            "paired_speedup_bootstrap_95": speedup_ci,
            "mcnemar_vs_donor": mcnemar,
            "by_category": by_cat,
            "tasks": task_summaries,
        }
    return candidate_summaries


def run_multipass_paired_rerun(
    model_path: Path,
    benchmark_path: Path,
    candidates_root: Path,
    tmp_root: Path,
    num_passes: int = 3,
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Re-run saved candidates vs. donor baseline using interleaved warm passes + cold-start."""
    import mlx.core as mx  # type: ignore
    from mlx_lm import load, stream_generate  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    from weightforge.adaptive_runner import (
        _make_gpu_parallel_drafter,
        _split_prefill_and_decode,
    )
    from weightforge.parallel_realizer import make_shared_latent

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    cold_load_seconds = round(time.perf_counter() - t_load0, 3)

    sampler = make_sampler(temp=DECODING_CONFIG["temp"])
    warmup_prompt = format_prompt(tokenizer, "Reply with 'ok'.")
    t_cold0 = time.perf_counter()
    for _ in stream_generate(model, tokenizer, warmup_prompt, max_tokens=4, sampler=sampler):
        pass
    cold_first_prompt_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    heads = _load_saved_sys1_heads(candidates_root / "exp003_adaptive" / "L16")
    p_weights_path = candidates_root / "exp004_parallel" / "parallel_k16_stage1.safetensors"
    p_weights = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in load_safetensors(str(p_weights_path)).items()
    }
    z_vec = make_shared_latent(dim=64, seed=7)
    gpu_drafter = _make_gpu_parallel_drafter(
        weights=p_weights,
        z_vec=z_vec,
        tool_draft_len=6,
        json_draft_len=3,
        mx=mx,
    )

    tasks = load_tasks(benchmark_path)
    candidate_ids = [
        "donor-qwen3.5-9b-4bit",
        "wf-sys1-adaptive-l16-v1",
        "wf-sys1-zero-replay-spec-v1",
    ]
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: {t["id"]: [] for t in tasks} for cid in candidate_ids
    }

    passes_completed = 0
    aborted_early = False

    for pass_idx in range(num_passes):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        order = list(tasks)
        random.Random(100 + pass_idx).shuffle(order)

        for task in order:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                aborted_early = True
                break

            tid = task["id"]
            max_tok = int(task.get("max_tokens", 128))

            # 1. Matched original donor AR
            formatted = format_prompt(tokenizer, task["prompt"])
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tok, sampler=sampler):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            donor_ms = (time.perf_counter() - t0) * 1000.0
            donor_txt = "".join(chunks)
            donor_v = evaluate_response(task, donor_txt, tmp_root)
            per_cand_runs["donor-qwen3.5-9b-4bit"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(donor_v["passed"]),
                    "schema_valid": donor_v.get("schema_valid"),
                    "false_refusal": bool(donor_v.get("false_refusal", False)),
                    "latency_ms": round(donor_ms, 2),
                    "ttft_ms": round(ttft_ms or donor_ms, 2),
                }
            )

            # 2. EXP-003 saved System 1 adaptive
            r3 = _split_prefill_and_decode(
                model=model,
                tokenizer=tokenizer,
                prompt_text=task["prompt"],
                layer_depth=16,
                max_tokens=max_tok,
                heads=heads,
                mx=mx,
                create_attention_mask=create_attention_mask,
                create_ssm_mask=create_ssm_mask,
                parallel_drafter=None,
            )
            v3 = evaluate_response(task, r3["response_text"], tmp_root)
            per_cand_runs["wf-sys1-adaptive-l16-v1"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(v3["passed"]),
                    "schema_valid": v3.get("schema_valid"),
                    "false_refusal": bool(v3.get("false_refusal", False)),
                    "latency_ms": round(r3["latency_ms"], 2),
                    "ttft_ms": round(r3["ttft_ms"], 2),
                }
            )

            # 3. EXP-006 saved zero-replay parallel-prefix spec
            r6 = _split_prefill_and_decode(
                model=model,
                tokenizer=tokenizer,
                prompt_text=task["prompt"],
                layer_depth=16,
                max_tokens=max_tok,
                heads=heads,
                mx=mx,
                create_attention_mask=create_attention_mask,
                create_ssm_mask=create_ssm_mask,
                parallel_drafter=gpu_drafter,
            )
            v6 = evaluate_response(task, r6["response_text"], tmp_root)
            per_cand_runs["wf-sys1-zero-replay-spec-v1"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(v6["passed"]),
                    "schema_valid": v6.get("schema_valid"),
                    "false_refusal": bool(v6.get("false_refusal", False)),
                    "latency_ms": round(r6["latency_ms"], 2),
                    "ttft_ms": round(r6["ttft_ms"], 2),
                }
            )

        if not aborted_early:
            passes_completed += 1

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
    candidate_summaries = aggregate_multipass_runs(tasks, candidate_ids, per_cand_runs)

    return {
        "experiment_id": "EXP-007",
        "protocol_amendment": "PROTOCOL_v1_AMENDMENT_1",
        "evaluation_split": "development",
        "comparison_id": compute_comparison_id(benchmark_path, "development", cpu_brand),
        "harness_version": f"{HARNESS_VERSION}-multipass",
        "decoding": DECODING_CONFIG,
        "num_passes_requested": num_passes,
        "passes_completed": passes_completed,
        "aborted_early": aborted_early,
        "cold_start": {
            "cold_load_seconds": cold_load_seconds,
            "cold_first_prompt_ms": cold_first_prompt_ms,
        },
        "peak_memory_gb": peak_gb,
        "candidates": candidate_summaries,
    }


def _summarize_sys1_routing(
    dev_tasks: list[dict[str, Any]],
    head_targets: tuple[str, ...],
    preds_by_task: dict[str, dict[str, int]],
    steer_by_cat: dict[str, int],
) -> dict[str, Any]:
    """Summarize System 1 routing accuracy on development tasks."""
    from weightforge.system1 import task_binary_label

    per_target: dict[str, Any] = {}
    for target in head_targets:
        tp = tn = fp = fn = 0
        for task in dev_tasks:
            tid = task["id"]
            if tid not in preds_by_task:
                continue
            y_true = task_binary_label(task, target)
            y_pred = int(preds_by_task[tid].get(target, 0))
            if y_true == 1 and y_pred == 1:
                tp += 1
            elif y_true == 0 and y_pred == 0:
                tn += 1
            elif y_true == 0 and y_pred == 1:
                fp += 1
            else:
                fn += 1
        n = tp + tn + fp + fn
        per_target[target] = {
            "accuracy": round((tp + tn) / n, 4) if n else 0.0,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }
    return {"per_target": per_target, "steer_applied_by_category": steer_by_cat}


def _run_v2_steered_eval_impl(
    experiment_id: str,
    head_targets: tuple[str, ...],
    steered_cid: str,
    randctrl_cid: str,
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Shared implementation for v2 disjoint System 1 + steering paired evaluations."""
    import mlx.core as mx  # type: ignore
    from mlx_lm import load, stream_generate  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    from weightforge.adaptive_runner import _split_prefill_and_decode
    from weightforge.steering import (
        compile_and_calibrate_code_steering,
        compile_and_calibrate_reasoning_steering,
        compile_and_calibrate_steering,
    )
    from weightforge.system1 import _extract_prefill_hidden_mlx, compile_head_variants, task_binary_label

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    cold_load_seconds = round(time.perf_counter() - t_load0, 3)

    sampler = make_sampler(temp=DECODING_CONFIG["temp"])
    warmup_prompt = format_prompt(tokenizer, "Reply with 'ok'.")
    t_cold0 = time.perf_counter()
    for _ in stream_generate(model, tokenizer, warmup_prompt, max_tokens=4, sampler=sampler):
        pass
    cold_first_prompt_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    cal_tasks = load_tasks(calibration_path)
    dev_tasks = load_tasks(development_path)
    cal_prompts = [t["prompt"] for t in cal_tasks]

    cal_x, _, _, _ = _extract_prefill_hidden_mlx(
        model, tokenizer, cal_prompts, layer_depth, mx, create_attention_mask, create_ssm_mask
    )

    heads: dict[str, dict[str, Any]] = {}
    head_manifests: dict[str, str] = {}
    for target in head_targets:
        y_cal = np.array([task_binary_label(t, target) for t in cal_tasks], dtype=np.int64)
        prefix = f"sys1_v2_L{layer_depth}_{target}"
        compiled = compile_head_variants(
            cal_features=cal_x,
            cal_labels=y_cal,
            num_classes=2,
            out_dir=candidates_dir / f"L{layer_depth}",
            prefix=prefix,
            donor_ref=str(model_path),
            calibration_source=str(calibration_path),
            l2_reg=1.0,
            svd_rank=1,
            keep_ratio=0.25,
            random_seed=42 + layer_depth,
        )
        chosen = compiled[f"{prefix}_program_svd"]
        heads[target] = chosen
        head_manifests[target] = chosen["manifest_path"]

    steering_info = compile_and_calibrate_steering(
        model=model,
        tokenizer=tokenizer,
        calibration_path=calibration_path,
        out_dir=candidates_dir / "steering",
        donor_ref=str(model_path),
        mx=mx,
        create_attention_mask=create_attention_mask,
        create_ssm_mask=create_ssm_mask,
        layer_depths=steer_layers,
    )

    steer_alpha = float(steering_info["alpha"])
    steer_svd_mx = {
        int(k): mx.array(v) for k, v in steering_info["concise_vectors"].items()
    }
    steer_rand_mx = {
        int(k): mx.array(v) for k, v in steering_info["random_vectors"].items()
    }

    include_code = steered_cid == "wf-sys1-tri-route-steered-v1"
    include_reasoning = steered_cid in (
        "wf-sys1-multi-route-steered-v1",
        "wf-sys1-tri-route-steered-v1",
        "wf-sys1-multi-route-async-v1",
    )
    use_async_candidate = steered_cid == "wf-sys1-multi-route-async-v1"
    reason_steering_info: dict[str, Any] | None = None
    reason_svd_mx: dict[int, Any] | None = None
    reason_rand_mx: dict[int, Any] | None = None
    if include_reasoning:
        reason_steering_info = compile_and_calibrate_reasoning_steering(
            model=model,
            tokenizer=tokenizer,
            calibration_path=calibration_path,
            out_dir=candidates_dir / "steering_reasoning",
            donor_ref=str(model_path),
            mx=mx,
            create_attention_mask=create_attention_mask,
            create_ssm_mask=create_ssm_mask,
            layer_depths=steer_layers,
        )
        reason_svd_mx = {
            int(k): mx.array(v) for k, v in reason_steering_info["concise_vectors"].items()
        }
        reason_rand_mx = {
            int(k): mx.array(v) for k, v in reason_steering_info["random_vectors"].items()
        }

    code_steering_info: dict[str, Any] | None = None
    code_svd_mx: dict[int, Any] | None = None
    code_rand_mx: dict[int, Any] | None = None
    if include_code:
        code_steering_info = compile_and_calibrate_code_steering(
            model=model,
            tokenizer=tokenizer,
            calibration_path=calibration_path,
            out_dir=candidates_dir / "steering_code",
            donor_ref=str(model_path),
            mx=mx,
            create_attention_mask=create_attention_mask,
            create_ssm_mask=create_ssm_mask,
            layer_depths=steer_layers,
            tmp_root=tmp_root,
        )
        if float(code_steering_info["alpha"]) > 0.0:
            code_svd_mx = {
                int(k): mx.array(v) for k, v in code_steering_info["concise_vectors"].items()
            }
            code_rand_mx = {
                int(k): mx.array(v) for k, v in code_steering_info["random_vectors"].items()
            }

    if use_async_candidate:
        baseline_adaptive_cid = "wf-sys1-multi-route-steered-v1"
    elif include_code:
        baseline_adaptive_cid = "wf-sys1-multi-route-steered-v1"
    elif include_reasoning:
        baseline_adaptive_cid = "wf-sys1-route-steered-l16-v2"
    else:
        baseline_adaptive_cid = "wf-sys1-adaptive-l16-v2"
    candidate_ids = [
        "donor-qwen3.5-9b-4bit",
        baseline_adaptive_cid,
        steered_cid,
        randctrl_cid,
    ]
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: {t["id"]: [] for t in dev_tasks} for cid in candidate_ids
    }
    sys1_decision_ms: list[float] = []
    early_stops: dict[str, dict[str, int]] = {
        cid: {
            "sys1_json_complete": 0,
            "sys1_code_complete": 0,
            "sys1_reason_complete": 0,
        }
        for cid in candidate_ids[1:]
    }
    pass0_preds_by_task: dict[str, dict[str, int]] = {}
    steer_by_cat: dict[str, int] = {}

    passes_completed = 0
    aborted_early = False

    for pass_idx in range(num_passes):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        order = list(dev_tasks)
        random.Random(200 + pass_idx).shuffle(order)

        for task in order:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                aborted_early = True
                break

            tid = task["id"]
            cat = task["category"]
            max_tok = int(task.get("max_tokens", 128))

            # 1. Matched original donor AR
            formatted = format_prompt(tokenizer, task["prompt"])
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tok, sampler=sampler):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            donor_ms = (time.perf_counter() - t0) * 1000.0
            donor_v = evaluate_response(task, "".join(chunks), tmp_root)
            per_cand_runs["donor-qwen3.5-9b-4bit"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(donor_v["passed"]),
                    "schema_valid": donor_v.get("schema_valid"),
                    "false_refusal": bool(donor_v.get("false_refusal", False)),
                    "latency_ms": round(donor_ms, 2),
                    "ttft_ms": round(ttft_ms or donor_ms, 2),
                }
            )

            # 2..4 Adaptive / Steered / Random-Control Steered
            if use_async_candidate:
                cand_specs = (
                    (baseline_adaptive_cid, steer_svd_mx, reason_svd_mx, None, True, False),
                    (steered_cid, steer_svd_mx, reason_svd_mx, None, True, True),
                    (randctrl_cid, steer_rand_mx, reason_rand_mx, None, True, True),
                )
            elif include_code:
                cand_specs = (
                    (baseline_adaptive_cid, steer_svd_mx, reason_svd_mx, None, True, False),
                    (steered_cid, steer_svd_mx, reason_svd_mx, code_svd_mx, True, False),
                    (randctrl_cid, steer_svd_mx, reason_svd_mx, code_rand_mx, True, False),
                )
            elif include_reasoning:
                cand_specs = (
                    (baseline_adaptive_cid, steer_svd_mx, None, None, False, False),
                    (steered_cid, steer_svd_mx, reason_svd_mx, None, True, False),
                    (randctrl_cid, steer_svd_mx, reason_rand_mx, None, True, False),
                )
            else:
                cand_specs = (
                    (baseline_adaptive_cid, None, None, None, False, False),
                    (steered_cid, steer_svd_mx, None, None, False, False),
                    (randctrl_cid, steer_rand_mx, None, None, False, False),
                )
            for cid, s_deltas, r_deltas, c_deltas, r_stop, use_async in cand_specs:
                res = _split_prefill_and_decode(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=task["prompt"],
                    layer_depth=layer_depth,
                    max_tokens=max_tok,
                    heads=heads,
                    mx=mx,
                    create_attention_mask=create_attention_mask,
                    create_ssm_mask=create_ssm_mask,
                    parallel_drafter=None,
                    steer_deltas_mx=s_deltas,
                    steer_reasoning_deltas_mx=r_deltas,
                    steer_code_deltas_mx=c_deltas,
                    enable_reason_early_stop=r_stop,
                    async_decode=use_async,
                )
                sys1_decision_ms.append(float(res["sys1_decision_ms"]))
                if pass_idx == 0 and cid == steered_cid:
                    pass0_preds_by_task[tid] = dict(res.get("sys1_preds", {}))
                    if res.get("steer_applied"):
                        steer_by_cat[cat] = steer_by_cat.get(cat, 0) + 1
                if res["finish_reason"] in early_stops[cid]:
                    early_stops[cid][res["finish_reason"]] += 1
                v = evaluate_response(task, res["response_text"], tmp_root)
                per_cand_runs[cid][tid].append(
                    {
                        "pass": pass_idx,
                        "passed": bool(v["passed"]),
                        "schema_valid": v.get("schema_valid"),
                        "false_refusal": bool(v.get("false_refusal", False)),
                        "latency_ms": round(res["latency_ms"], 2),
                        "ttft_ms": round(res["ttft_ms"], 2),
                    }
                )

        if not aborted_early:
            passes_completed += 1

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
    candidate_summaries = aggregate_multipass_runs(dev_tasks, candidate_ids, per_cand_runs)

    steering_payload: dict[str, Any] = {
        "selected_alpha": steer_alpha,
        "steer_layers": list(steer_layers),
        "program_svd_manifest": steering_info["concise_manifest"]["manifest_path"],
        "random_control_manifest": steering_info["random_manifest"]["manifest_path"],
    }
    if reason_steering_info is not None:
        steering_payload["reasoning_steering"] = {
            "selected_alpha": float(reason_steering_info["alpha"]),
            "program_svd_manifest": reason_steering_info["concise_manifest"]["manifest_path"],
            "random_control_manifest": reason_steering_info["random_manifest"]["manifest_path"],
            "calibration_report": reason_steering_info["calibration_report"],
        }
    if code_steering_info is not None:
        steering_payload["code_steering"] = {
            "selected_alpha": float(code_steering_info["alpha"]),
            "program_svd_manifest": code_steering_info["concise_manifest"]["manifest_path"],
            "random_control_manifest": code_steering_info["random_manifest"]["manifest_path"],
            "calibration_report": code_steering_info["calibration_report"],
        }

    return {
        "experiment_id": experiment_id,
        "protocol_amendment": "PROTOCOL_v1_AMENDMENT_1",
        "evaluation_split": "development_v2",
        "comparison_id": compute_comparison_id(development_path, "development_v2", cpu_brand),
        "harness_version": f"{HARNESS_VERSION}-multipass",
        "decoding": DECODING_CONFIG,
        "num_passes_requested": num_passes,
        "passes_completed": passes_completed,
        "aborted_early": aborted_early,
        "cold_start": {
            "cold_load_seconds": cold_load_seconds,
            "cold_first_prompt_ms": cold_first_prompt_ms,
        },
        "peak_memory_gb": peak_gb,
        "sys1_decision_p50_ms": round(percentile(sys1_decision_ms, 50.0), 2),
        "sys1_decision_p95_ms": round(percentile(sys1_decision_ms, 95.0), 2),
        "sys1_dev_routing": _summarize_sys1_routing(
            dev_tasks, head_targets, pass0_preds_by_task, steer_by_cat
        ),
        "head_manifests": head_manifests,
        "steering": steering_payload,
        "early_stops": early_stops,
        "candidates": candidate_summaries,
    }


def run_exp008_v2_eval(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-008 on disjoint v2 benchmarks: System 1 code early-stop + conciseness steering."""
    return _run_v2_steered_eval_impl(
        experiment_id="EXP-008",
        head_targets=("needs_tool", "needs_structured", "is_code"),
        steered_cid="wf-sys1-steered-l16-v2",
        randctrl_cid="wf-sys1-steered-randctrl-v2",
        model_path=model_path,
        calibration_path=calibration_path,
        development_path=development_path,
        candidates_dir=candidates_dir,
        tmp_root=tmp_root,
        num_passes=num_passes,
        layer_depth=layer_depth,
        steer_layers=steer_layers,
        cpu_brand=cpu_brand,
        peak_memory_gb_limit=peak_memory_gb_limit,
        deadline_epoch=deadline_epoch,
    )


def _verify_weights_sha256(w_path: Path, manifest: dict[str, Any]) -> None:
    expected = manifest.get("weights_sha256")
    if expected:
        actual = hashlib.sha256(w_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {w_path}: expected {expected}, got {actual}"
            )


def _load_saved_v2_sys1_heads(
    cand_dir: Path,
    targets: tuple[str, ...] = ("needs_tool", "needs_structured", "is_code", "is_reasoning"),
    variant: str = "program_svd",
    layer_depth: int = 16,
) -> dict[str, dict[str, Any]]:
    """Load frozen v2 System 1 head weights and manifests without refitting."""
    layer_dir = cand_dir / f"L{layer_depth}"
    heads: dict[str, dict[str, Any]] = {}
    for target in targets:
        stem = f"sys1_v2_L{layer_depth}_{target}_{variant}"
        w_path = layer_dir / f"{stem}.safetensors"
        m_path = layer_dir / f"{stem}_manifest.json"
        if not w_path.exists() or not m_path.exists():
            raise FileNotFoundError(f"Saved v2 System 1 head missing: {w_path}")
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        _verify_weights_sha256(w_path, manifest)
        weights = load_safetensors(str(w_path))
        heads[target] = {
            "weight": np.asarray(weights["weight"], dtype=np.float32),
            "bias": np.asarray(weights["bias"], dtype=np.float32),
            "threshold": float(manifest.get("metadata", {}).get("threshold", 0.5)),
            "manifest_path": str(m_path),
            "weights_sha256": manifest.get("weights_sha256"),
        }
    return heads


def _load_saved_steering_vectors(
    steering_dir: Path,
    stem: str,
    steer_layers: tuple[int, ...] = (16, 20, 24),
) -> tuple[dict[int, np.ndarray], float, str]:
    """Load frozen residual steering vectors and alpha without recalibrating."""
    w_path = steering_dir / f"{stem}.safetensors"
    m_path = steering_dir / f"{stem}_manifest.json"
    if not w_path.exists() or not m_path.exists():
        raise FileNotFoundError(f"Saved steering artifact missing: {w_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    _verify_weights_sha256(w_path, manifest)
    weights = load_safetensors(str(w_path))
    vectors: dict[int, np.ndarray] = {}
    for layer in steer_layers:
        key = f"layers.{layer}.residual_bias_delta"
        if key not in weights:
            raise KeyError(f"Missing tensor '{key}' in {w_path}")
        vectors[int(layer)] = np.asarray(weights[key], dtype=np.float32)
    alpha = float(manifest.get("metadata", {}).get("alpha", 0.0))
    return vectors, alpha, str(m_path)


def run_frozen_heldout_eval(
    model_path: Path,
    heldout_path: Path,
    frozen_candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-013: single frozen held-out evaluation of wf-sys1-multi-route-steered-v1.

    Loads precompiled System 1 heads and steering vectors strictly from disk
    (no calibration, fitting, or threshold tuning) and evaluates against the
    matched original donor and saved random control on heldout_v1.jsonl.
    """
    import mlx.core as mx  # type: ignore
    from mlx_lm import load, stream_generate  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    from weightforge.adaptive_runner import _split_prefill_and_decode

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    head_targets = ("needs_tool", "needs_structured", "is_code", "is_reasoning")
    heads = _load_saved_v2_sys1_heads(
        frozen_candidates_dir,
        targets=head_targets,
        variant="program_svd",
        layer_depth=layer_depth,
    )
    steer_svd_np, steer_alpha, steer_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_concise_program_svd", steer_layers
    )
    steer_rand_np, _, steer_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_random_control", steer_layers
    )
    reason_svd_np, reason_alpha, reason_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_program_svd",
        steer_layers,
    )
    reason_rand_np, _, reason_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_random_control",
        steer_layers,
    )

    steer_svd_mx = {k: mx.array(v) for k, v in steer_svd_np.items()}
    steer_rand_mx = {k: mx.array(v) for k, v in steer_rand_np.items()}
    reason_svd_mx = {k: mx.array(v) for k, v in reason_svd_np.items()}
    reason_rand_mx = {k: mx.array(v) for k, v in reason_rand_np.items()}

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    cold_load_seconds = round(time.perf_counter() - t_load0, 3)

    sampler = make_sampler(temp=DECODING_CONFIG["temp"])
    warmup_prompt = format_prompt(tokenizer, "Reply with 'ok'.")
    t_cold0 = time.perf_counter()
    for _ in stream_generate(model, tokenizer, warmup_prompt, max_tokens=4, sampler=sampler):
        pass
    cold_first_prompt_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    heldout_tasks = load_tasks(heldout_path)
    steered_cid = "wf-sys1-multi-route-steered-v1"
    randctrl_cid = "wf-sys1-multi-route-randctrl-v1"
    candidate_ids = [
        "donor-qwen3.5-9b-4bit",
        steered_cid,
        randctrl_cid,
    ]
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: {t["id"]: [] for t in heldout_tasks} for cid in candidate_ids
    }
    sys1_decision_ms: list[float] = []
    early_stops: dict[str, dict[str, int]] = {
        cid: {
            "sys1_json_complete": 0,
            "sys1_code_complete": 0,
            "sys1_reason_complete": 0,
        }
        for cid in candidate_ids[1:]
    }
    pass0_preds_by_task: dict[str, dict[str, int]] = {}
    steer_by_cat: dict[str, int] = {}

    passes_completed = 0
    aborted_early = False

    for pass_idx in range(num_passes):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        order = list(heldout_tasks)
        random.Random(300 + pass_idx).shuffle(order)

        for task in order:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                aborted_early = True
                break

            tid = task["id"]
            cat = task["category"]
            max_tok = int(task.get("max_tokens", 128))

            # 1. Matched original donor AR
            formatted = format_prompt(tokenizer, task["prompt"])
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tok, sampler=sampler):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            donor_ms = (time.perf_counter() - t0) * 1000.0
            donor_v = evaluate_response(task, "".join(chunks), tmp_root)
            per_cand_runs["donor-qwen3.5-9b-4bit"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(donor_v["passed"]),
                    "schema_valid": donor_v.get("schema_valid"),
                    "false_refusal": bool(donor_v.get("false_refusal", False)),
                    "latency_ms": round(donor_ms, 2),
                    "ttft_ms": round(ttft_ms or donor_ms, 2),
                }
            )

            # 2. Frozen candidate & 3. Frozen random control
            cand_specs = (
                (steered_cid, steer_svd_mx, reason_svd_mx),
                (randctrl_cid, steer_rand_mx, reason_rand_mx),
            )
            for cid, s_deltas, r_deltas in cand_specs:
                res = _split_prefill_and_decode(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=task["prompt"],
                    layer_depth=layer_depth,
                    max_tokens=max_tok,
                    heads=heads,
                    mx=mx,
                    create_attention_mask=create_attention_mask,
                    create_ssm_mask=create_ssm_mask,
                    parallel_drafter=None,
                    steer_deltas_mx=s_deltas,
                    steer_reasoning_deltas_mx=r_deltas,
                    steer_code_deltas_mx=None,
                    enable_reason_early_stop=True,
                    async_decode=False,
                )
                sys1_decision_ms.append(float(res["sys1_decision_ms"]))
                if pass_idx == 0 and cid == steered_cid:
                    pass0_preds_by_task[tid] = dict(res.get("sys1_preds", {}))
                    if res.get("steer_applied"):
                        steer_by_cat[cat] = steer_by_cat.get(cat, 0) + 1
                if res["finish_reason"] in early_stops[cid]:
                    early_stops[cid][res["finish_reason"]] += 1
                v = evaluate_response(task, res["response_text"], tmp_root)
                per_cand_runs[cid][tid].append(
                    {
                        "pass": pass_idx,
                        "passed": bool(v["passed"]),
                        "schema_valid": v.get("schema_valid"),
                        "false_refusal": bool(v.get("false_refusal", False)),
                        "latency_ms": round(res["latency_ms"], 2),
                        "ttft_ms": round(res["ttft_ms"], 2),
                    }
                )

        if not aborted_early:
            passes_completed += 1

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
    candidate_summaries = aggregate_multipass_runs(heldout_tasks, candidate_ids, per_cand_runs)

    return {
        "experiment_id": "EXP-013",
        "protocol_amendment": "PROTOCOL_v1_AMENDMENT_1",
        "evaluation_split": "heldout_v1",
        "frozen_candidate": steered_cid,
        "frozen_weights_verified": True,
        "frozen_weights_dir": str(frozen_candidates_dir),
        "comparison_id": compute_comparison_id(heldout_path, "heldout_v1", cpu_brand),
        "harness_version": f"{HARNESS_VERSION}-multipass",
        "decoding": DECODING_CONFIG,
        "num_passes_requested": num_passes,
        "passes_completed": passes_completed,
        "aborted_early": aborted_early,
        "cold_start": {
            "cold_load_seconds": cold_load_seconds,
            "cold_first_prompt_ms": cold_first_prompt_ms,
        },
        "peak_memory_gb": peak_gb,
        "sys1_decision_p50_ms": round(percentile(sys1_decision_ms, 50.0), 2),
        "sys1_decision_p95_ms": round(percentile(sys1_decision_ms, 95.0), 2),
        "sys1_heldout_routing": _summarize_sys1_routing(
            heldout_tasks, head_targets, pass0_preds_by_task, steer_by_cat
        ),
        "head_manifests": {t: heads[t]["manifest_path"] for t in head_targets},
        "steering": {
            "selected_alpha": steer_alpha,
            "steer_layers": list(steer_layers),
            "program_svd_manifest": steer_svd_manifest,
            "random_control_manifest": steer_rand_manifest,
            "reasoning_steering": {
                "selected_alpha": reason_alpha,
                "program_svd_manifest": reason_svd_manifest,
                "random_control_manifest": reason_rand_manifest,
            },
        },
        "early_stops": early_stops,
        "candidates": candidate_summaries,
    }


def run_exp009_route_steered_eval(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-009: route-gated conciseness steering excluding structured, code, and reasoning."""
    return _run_v2_steered_eval_impl(
        experiment_id="EXP-009",
        head_targets=("needs_tool", "needs_structured", "is_code", "is_reasoning"),
        steered_cid="wf-sys1-route-steered-l16-v2",
        randctrl_cid="wf-sys1-route-steered-randctrl-v2",
        model_path=model_path,
        calibration_path=calibration_path,
        development_path=development_path,
        candidates_dir=candidates_dir,
        tmp_root=tmp_root,
        num_passes=num_passes,
        layer_depth=layer_depth,
        steer_layers=steer_layers,
        cpu_brand=cpu_brand,
        peak_memory_gb_limit=peak_memory_gb_limit,
        deadline_epoch=deadline_epoch,
    )


def _verify_weights_sha256(w_path: Path, manifest: dict[str, Any]) -> None:
    expected = manifest.get("weights_sha256")
    if expected:
        actual = hashlib.sha256(w_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {w_path}: expected {expected}, got {actual}"
            )


def _load_saved_v2_sys1_heads(
    cand_dir: Path,
    targets: tuple[str, ...] = ("needs_tool", "needs_structured", "is_code", "is_reasoning"),
    variant: str = "program_svd",
    layer_depth: int = 16,
) -> dict[str, dict[str, Any]]:
    """Load frozen v2 System 1 head weights and manifests without refitting."""
    layer_dir = cand_dir / f"L{layer_depth}"
    heads: dict[str, dict[str, Any]] = {}
    for target in targets:
        stem = f"sys1_v2_L{layer_depth}_{target}_{variant}"
        w_path = layer_dir / f"{stem}.safetensors"
        m_path = layer_dir / f"{stem}_manifest.json"
        if not w_path.exists() or not m_path.exists():
            raise FileNotFoundError(f"Saved v2 System 1 head missing: {w_path}")
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        _verify_weights_sha256(w_path, manifest)
        weights = load_safetensors(str(w_path))
        heads[target] = {
            "weight": np.asarray(weights["weight"], dtype=np.float32),
            "bias": np.asarray(weights["bias"], dtype=np.float32),
            "threshold": float(manifest.get("metadata", {}).get("threshold", 0.5)),
            "manifest_path": str(m_path),
            "weights_sha256": manifest.get("weights_sha256"),
        }
    return heads


def _load_saved_steering_vectors(
    steering_dir: Path,
    stem: str,
    steer_layers: tuple[int, ...] = (16, 20, 24),
) -> tuple[dict[int, np.ndarray], float, str]:
    """Load frozen residual steering vectors and alpha without recalibrating."""
    w_path = steering_dir / f"{stem}.safetensors"
    m_path = steering_dir / f"{stem}_manifest.json"
    if not w_path.exists() or not m_path.exists():
        raise FileNotFoundError(f"Saved steering artifact missing: {w_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    _verify_weights_sha256(w_path, manifest)
    weights = load_safetensors(str(w_path))
    vectors: dict[int, np.ndarray] = {}
    for layer in steer_layers:
        key = f"layers.{layer}.residual_bias_delta"
        if key not in weights:
            raise KeyError(f"Missing tensor '{key}' in {w_path}")
        vectors[int(layer)] = np.asarray(weights[key], dtype=np.float32)
    alpha = float(manifest.get("metadata", {}).get("alpha", 0.0))
    return vectors, alpha, str(m_path)


def run_frozen_heldout_eval(
    model_path: Path,
    heldout_path: Path,
    frozen_candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-013: single frozen held-out evaluation of wf-sys1-multi-route-steered-v1.

    Loads precompiled System 1 heads and steering vectors strictly from disk
    (no calibration, fitting, or threshold tuning) and evaluates against the
    matched original donor and saved random control on heldout_v1.jsonl.
    """
    import mlx.core as mx  # type: ignore
    from mlx_lm import load, stream_generate  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    from weightforge.adaptive_runner import _split_prefill_and_decode

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    head_targets = ("needs_tool", "needs_structured", "is_code", "is_reasoning")
    heads = _load_saved_v2_sys1_heads(
        frozen_candidates_dir,
        targets=head_targets,
        variant="program_svd",
        layer_depth=layer_depth,
    )
    steer_svd_np, steer_alpha, steer_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_concise_program_svd", steer_layers
    )
    steer_rand_np, _, steer_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_random_control", steer_layers
    )
    reason_svd_np, reason_alpha, reason_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_program_svd",
        steer_layers,
    )
    reason_rand_np, _, reason_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_random_control",
        steer_layers,
    )

    steer_svd_mx = {k: mx.array(v) for k, v in steer_svd_np.items()}
    steer_rand_mx = {k: mx.array(v) for k, v in steer_rand_np.items()}
    reason_svd_mx = {k: mx.array(v) for k, v in reason_svd_np.items()}
    reason_rand_mx = {k: mx.array(v) for k, v in reason_rand_np.items()}

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    cold_load_seconds = round(time.perf_counter() - t_load0, 3)

    sampler = make_sampler(temp=DECODING_CONFIG["temp"])
    warmup_prompt = format_prompt(tokenizer, "Reply with 'ok'.")
    t_cold0 = time.perf_counter()
    for _ in stream_generate(model, tokenizer, warmup_prompt, max_tokens=4, sampler=sampler):
        pass
    cold_first_prompt_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    heldout_tasks = load_tasks(heldout_path)
    steered_cid = "wf-sys1-multi-route-steered-v1"
    randctrl_cid = "wf-sys1-multi-route-randctrl-v1"
    candidate_ids = [
        "donor-qwen3.5-9b-4bit",
        steered_cid,
        randctrl_cid,
    ]
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: {t["id"]: [] for t in heldout_tasks} for cid in candidate_ids
    }
    sys1_decision_ms: list[float] = []
    early_stops: dict[str, dict[str, int]] = {
        cid: {
            "sys1_json_complete": 0,
            "sys1_code_complete": 0,
            "sys1_reason_complete": 0,
        }
        for cid in candidate_ids[1:]
    }
    pass0_preds_by_task: dict[str, dict[str, int]] = {}
    steer_by_cat: dict[str, int] = {}

    passes_completed = 0
    aborted_early = False

    for pass_idx in range(num_passes):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        order = list(heldout_tasks)
        random.Random(300 + pass_idx).shuffle(order)

        for task in order:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                aborted_early = True
                break

            tid = task["id"]
            cat = task["category"]
            max_tok = int(task.get("max_tokens", 128))

            # 1. Matched original donor AR
            formatted = format_prompt(tokenizer, task["prompt"])
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tok, sampler=sampler):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            donor_ms = (time.perf_counter() - t0) * 1000.0
            donor_v = evaluate_response(task, "".join(chunks), tmp_root)
            per_cand_runs["donor-qwen3.5-9b-4bit"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(donor_v["passed"]),
                    "schema_valid": donor_v.get("schema_valid"),
                    "false_refusal": bool(donor_v.get("false_refusal", False)),
                    "latency_ms": round(donor_ms, 2),
                    "ttft_ms": round(ttft_ms or donor_ms, 2),
                }
            )

            # 2. Frozen candidate & 3. Frozen random control
            cand_specs = (
                (steered_cid, steer_svd_mx, reason_svd_mx),
                (randctrl_cid, steer_rand_mx, reason_rand_mx),
            )
            for cid, s_deltas, r_deltas in cand_specs:
                res = _split_prefill_and_decode(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=task["prompt"],
                    layer_depth=layer_depth,
                    max_tokens=max_tok,
                    heads=heads,
                    mx=mx,
                    create_attention_mask=create_attention_mask,
                    create_ssm_mask=create_ssm_mask,
                    parallel_drafter=None,
                    steer_deltas_mx=s_deltas,
                    steer_reasoning_deltas_mx=r_deltas,
                    steer_code_deltas_mx=None,
                    enable_reason_early_stop=True,
                    async_decode=False,
                )
                sys1_decision_ms.append(float(res["sys1_decision_ms"]))
                if pass_idx == 0 and cid == steered_cid:
                    pass0_preds_by_task[tid] = dict(res.get("sys1_preds", {}))
                    if res.get("steer_applied"):
                        steer_by_cat[cat] = steer_by_cat.get(cat, 0) + 1
                if res["finish_reason"] in early_stops[cid]:
                    early_stops[cid][res["finish_reason"]] += 1
                v = evaluate_response(task, res["response_text"], tmp_root)
                per_cand_runs[cid][tid].append(
                    {
                        "pass": pass_idx,
                        "passed": bool(v["passed"]),
                        "schema_valid": v.get("schema_valid"),
                        "false_refusal": bool(v.get("false_refusal", False)),
                        "latency_ms": round(res["latency_ms"], 2),
                        "ttft_ms": round(res["ttft_ms"], 2),
                    }
                )

        if not aborted_early:
            passes_completed += 1

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
    candidate_summaries = aggregate_multipass_runs(heldout_tasks, candidate_ids, per_cand_runs)

    return {
        "experiment_id": "EXP-013",
        "protocol_amendment": "PROTOCOL_v1_AMENDMENT_1",
        "evaluation_split": "heldout_v1",
        "frozen_candidate": steered_cid,
        "frozen_weights_verified": True,
        "frozen_weights_dir": str(frozen_candidates_dir),
        "comparison_id": compute_comparison_id(heldout_path, "heldout_v1", cpu_brand),
        "harness_version": f"{HARNESS_VERSION}-multipass",
        "decoding": DECODING_CONFIG,
        "num_passes_requested": num_passes,
        "passes_completed": passes_completed,
        "aborted_early": aborted_early,
        "cold_start": {
            "cold_load_seconds": cold_load_seconds,
            "cold_first_prompt_ms": cold_first_prompt_ms,
        },
        "peak_memory_gb": peak_gb,
        "sys1_decision_p50_ms": round(percentile(sys1_decision_ms, 50.0), 2),
        "sys1_decision_p95_ms": round(percentile(sys1_decision_ms, 95.0), 2),
        "sys1_heldout_routing": _summarize_sys1_routing(
            heldout_tasks, head_targets, pass0_preds_by_task, steer_by_cat
        ),
        "head_manifests": {t: heads[t]["manifest_path"] for t in head_targets},
        "steering": {
            "selected_alpha": steer_alpha,
            "steer_layers": list(steer_layers),
            "program_svd_manifest": steer_svd_manifest,
            "random_control_manifest": steer_rand_manifest,
            "reasoning_steering": {
                "selected_alpha": reason_alpha,
                "program_svd_manifest": reason_svd_manifest,
                "random_control_manifest": reason_rand_manifest,
            },
        },
        "early_stops": early_stops,
        "candidates": candidate_summaries,
    }


def run_exp010_multi_route_eval(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-010: multi-route prose + reasoning conciseness steering & FINAL: early-stop."""
    return _run_v2_steered_eval_impl(
        experiment_id="EXP-010",
        head_targets=("needs_tool", "needs_structured", "is_code", "is_reasoning"),
        steered_cid="wf-sys1-multi-route-steered-v1",
        randctrl_cid="wf-sys1-multi-route-randctrl-v1",
        model_path=model_path,
        calibration_path=calibration_path,
        development_path=development_path,
        candidates_dir=candidates_dir,
        tmp_root=tmp_root,
        num_passes=num_passes,
        layer_depth=layer_depth,
        steer_layers=steer_layers,
        cpu_brand=cpu_brand,
        peak_memory_gb_limit=peak_memory_gb_limit,
        deadline_epoch=deadline_epoch,
    )


def _verify_weights_sha256(w_path: Path, manifest: dict[str, Any]) -> None:
    expected = manifest.get("weights_sha256")
    if expected:
        actual = hashlib.sha256(w_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {w_path}: expected {expected}, got {actual}"
            )


def _load_saved_v2_sys1_heads(
    cand_dir: Path,
    targets: tuple[str, ...] = ("needs_tool", "needs_structured", "is_code", "is_reasoning"),
    variant: str = "program_svd",
    layer_depth: int = 16,
) -> dict[str, dict[str, Any]]:
    """Load frozen v2 System 1 head weights and manifests without refitting."""
    layer_dir = cand_dir / f"L{layer_depth}"
    heads: dict[str, dict[str, Any]] = {}
    for target in targets:
        stem = f"sys1_v2_L{layer_depth}_{target}_{variant}"
        w_path = layer_dir / f"{stem}.safetensors"
        m_path = layer_dir / f"{stem}_manifest.json"
        if not w_path.exists() or not m_path.exists():
            raise FileNotFoundError(f"Saved v2 System 1 head missing: {w_path}")
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        _verify_weights_sha256(w_path, manifest)
        weights = load_safetensors(str(w_path))
        heads[target] = {
            "weight": np.asarray(weights["weight"], dtype=np.float32),
            "bias": np.asarray(weights["bias"], dtype=np.float32),
            "threshold": float(manifest.get("metadata", {}).get("threshold", 0.5)),
            "manifest_path": str(m_path),
            "weights_sha256": manifest.get("weights_sha256"),
        }
    return heads


def _load_saved_steering_vectors(
    steering_dir: Path,
    stem: str,
    steer_layers: tuple[int, ...] = (16, 20, 24),
) -> tuple[dict[int, np.ndarray], float, str]:
    """Load frozen residual steering vectors and alpha without recalibrating."""
    w_path = steering_dir / f"{stem}.safetensors"
    m_path = steering_dir / f"{stem}_manifest.json"
    if not w_path.exists() or not m_path.exists():
        raise FileNotFoundError(f"Saved steering artifact missing: {w_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    _verify_weights_sha256(w_path, manifest)
    weights = load_safetensors(str(w_path))
    vectors: dict[int, np.ndarray] = {}
    for layer in steer_layers:
        key = f"layers.{layer}.residual_bias_delta"
        if key not in weights:
            raise KeyError(f"Missing tensor '{key}' in {w_path}")
        vectors[int(layer)] = np.asarray(weights[key], dtype=np.float32)
    alpha = float(manifest.get("metadata", {}).get("alpha", 0.0))
    return vectors, alpha, str(m_path)


def run_frozen_heldout_eval(
    model_path: Path,
    heldout_path: Path,
    frozen_candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-013: single frozen held-out evaluation of wf-sys1-multi-route-steered-v1.

    Loads precompiled System 1 heads and steering vectors strictly from disk
    (no calibration, fitting, or threshold tuning) and evaluates against the
    matched original donor and saved random control on heldout_v1.jsonl.
    """
    import mlx.core as mx  # type: ignore
    from mlx_lm import load, stream_generate  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    from weightforge.adaptive_runner import _split_prefill_and_decode

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    head_targets = ("needs_tool", "needs_structured", "is_code", "is_reasoning")
    heads = _load_saved_v2_sys1_heads(
        frozen_candidates_dir,
        targets=head_targets,
        variant="program_svd",
        layer_depth=layer_depth,
    )
    steer_svd_np, steer_alpha, steer_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_concise_program_svd", steer_layers
    )
    steer_rand_np, _, steer_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_random_control", steer_layers
    )
    reason_svd_np, reason_alpha, reason_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_program_svd",
        steer_layers,
    )
    reason_rand_np, _, reason_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_random_control",
        steer_layers,
    )

    steer_svd_mx = {k: mx.array(v) for k, v in steer_svd_np.items()}
    steer_rand_mx = {k: mx.array(v) for k, v in steer_rand_np.items()}
    reason_svd_mx = {k: mx.array(v) for k, v in reason_svd_np.items()}
    reason_rand_mx = {k: mx.array(v) for k, v in reason_rand_np.items()}

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    cold_load_seconds = round(time.perf_counter() - t_load0, 3)

    sampler = make_sampler(temp=DECODING_CONFIG["temp"])
    warmup_prompt = format_prompt(tokenizer, "Reply with 'ok'.")
    t_cold0 = time.perf_counter()
    for _ in stream_generate(model, tokenizer, warmup_prompt, max_tokens=4, sampler=sampler):
        pass
    cold_first_prompt_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    heldout_tasks = load_tasks(heldout_path)
    steered_cid = "wf-sys1-multi-route-steered-v1"
    randctrl_cid = "wf-sys1-multi-route-randctrl-v1"
    candidate_ids = [
        "donor-qwen3.5-9b-4bit",
        steered_cid,
        randctrl_cid,
    ]
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: {t["id"]: [] for t in heldout_tasks} for cid in candidate_ids
    }
    sys1_decision_ms: list[float] = []
    early_stops: dict[str, dict[str, int]] = {
        cid: {
            "sys1_json_complete": 0,
            "sys1_code_complete": 0,
            "sys1_reason_complete": 0,
        }
        for cid in candidate_ids[1:]
    }
    pass0_preds_by_task: dict[str, dict[str, int]] = {}
    steer_by_cat: dict[str, int] = {}

    passes_completed = 0
    aborted_early = False

    for pass_idx in range(num_passes):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        order = list(heldout_tasks)
        random.Random(300 + pass_idx).shuffle(order)

        for task in order:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                aborted_early = True
                break

            tid = task["id"]
            cat = task["category"]
            max_tok = int(task.get("max_tokens", 128))

            # 1. Matched original donor AR
            formatted = format_prompt(tokenizer, task["prompt"])
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tok, sampler=sampler):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            donor_ms = (time.perf_counter() - t0) * 1000.0
            donor_v = evaluate_response(task, "".join(chunks), tmp_root)
            per_cand_runs["donor-qwen3.5-9b-4bit"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(donor_v["passed"]),
                    "schema_valid": donor_v.get("schema_valid"),
                    "false_refusal": bool(donor_v.get("false_refusal", False)),
                    "latency_ms": round(donor_ms, 2),
                    "ttft_ms": round(ttft_ms or donor_ms, 2),
                }
            )

            # 2. Frozen candidate & 3. Frozen random control
            cand_specs = (
                (steered_cid, steer_svd_mx, reason_svd_mx),
                (randctrl_cid, steer_rand_mx, reason_rand_mx),
            )
            for cid, s_deltas, r_deltas in cand_specs:
                res = _split_prefill_and_decode(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=task["prompt"],
                    layer_depth=layer_depth,
                    max_tokens=max_tok,
                    heads=heads,
                    mx=mx,
                    create_attention_mask=create_attention_mask,
                    create_ssm_mask=create_ssm_mask,
                    parallel_drafter=None,
                    steer_deltas_mx=s_deltas,
                    steer_reasoning_deltas_mx=r_deltas,
                    steer_code_deltas_mx=None,
                    enable_reason_early_stop=True,
                    async_decode=False,
                )
                sys1_decision_ms.append(float(res["sys1_decision_ms"]))
                if pass_idx == 0 and cid == steered_cid:
                    pass0_preds_by_task[tid] = dict(res.get("sys1_preds", {}))
                    if res.get("steer_applied"):
                        steer_by_cat[cat] = steer_by_cat.get(cat, 0) + 1
                if res["finish_reason"] in early_stops[cid]:
                    early_stops[cid][res["finish_reason"]] += 1
                v = evaluate_response(task, res["response_text"], tmp_root)
                per_cand_runs[cid][tid].append(
                    {
                        "pass": pass_idx,
                        "passed": bool(v["passed"]),
                        "schema_valid": v.get("schema_valid"),
                        "false_refusal": bool(v.get("false_refusal", False)),
                        "latency_ms": round(res["latency_ms"], 2),
                        "ttft_ms": round(res["ttft_ms"], 2),
                    }
                )

        if not aborted_early:
            passes_completed += 1

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
    candidate_summaries = aggregate_multipass_runs(heldout_tasks, candidate_ids, per_cand_runs)

    return {
        "experiment_id": "EXP-013",
        "protocol_amendment": "PROTOCOL_v1_AMENDMENT_1",
        "evaluation_split": "heldout_v1",
        "frozen_candidate": steered_cid,
        "frozen_weights_verified": True,
        "frozen_weights_dir": str(frozen_candidates_dir),
        "comparison_id": compute_comparison_id(heldout_path, "heldout_v1", cpu_brand),
        "harness_version": f"{HARNESS_VERSION}-multipass",
        "decoding": DECODING_CONFIG,
        "num_passes_requested": num_passes,
        "passes_completed": passes_completed,
        "aborted_early": aborted_early,
        "cold_start": {
            "cold_load_seconds": cold_load_seconds,
            "cold_first_prompt_ms": cold_first_prompt_ms,
        },
        "peak_memory_gb": peak_gb,
        "sys1_decision_p50_ms": round(percentile(sys1_decision_ms, 50.0), 2),
        "sys1_decision_p95_ms": round(percentile(sys1_decision_ms, 95.0), 2),
        "sys1_heldout_routing": _summarize_sys1_routing(
            heldout_tasks, head_targets, pass0_preds_by_task, steer_by_cat
        ),
        "head_manifests": {t: heads[t]["manifest_path"] for t in head_targets},
        "steering": {
            "selected_alpha": steer_alpha,
            "steer_layers": list(steer_layers),
            "program_svd_manifest": steer_svd_manifest,
            "random_control_manifest": steer_rand_manifest,
            "reasoning_steering": {
                "selected_alpha": reason_alpha,
                "program_svd_manifest": reason_svd_manifest,
                "random_control_manifest": reason_rand_manifest,
            },
        },
        "early_stops": early_stops,
        "candidates": candidate_summaries,
    }


def run_exp011_tri_route_eval(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-011: tri-route prose + reasoning + code-calibrated conciseness steering."""
    return _run_v2_steered_eval_impl(
        experiment_id="EXP-011",
        head_targets=("needs_tool", "needs_structured", "is_code", "is_reasoning"),
        steered_cid="wf-sys1-tri-route-steered-v1",
        randctrl_cid="wf-sys1-tri-route-randctrl-v1",
        model_path=model_path,
        calibration_path=calibration_path,
        development_path=development_path,
        candidates_dir=candidates_dir,
        tmp_root=tmp_root,
        num_passes=num_passes,
        layer_depth=layer_depth,
        steer_layers=steer_layers,
        cpu_brand=cpu_brand,
        peak_memory_gb_limit=peak_memory_gb_limit,
        deadline_epoch=deadline_epoch,
    )


def _verify_weights_sha256(w_path: Path, manifest: dict[str, Any]) -> None:
    expected = manifest.get("weights_sha256")
    if expected:
        actual = hashlib.sha256(w_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {w_path}: expected {expected}, got {actual}"
            )


def _load_saved_v2_sys1_heads(
    cand_dir: Path,
    targets: tuple[str, ...] = ("needs_tool", "needs_structured", "is_code", "is_reasoning"),
    variant: str = "program_svd",
    layer_depth: int = 16,
) -> dict[str, dict[str, Any]]:
    """Load frozen v2 System 1 head weights and manifests without refitting."""
    layer_dir = cand_dir / f"L{layer_depth}"
    heads: dict[str, dict[str, Any]] = {}
    for target in targets:
        stem = f"sys1_v2_L{layer_depth}_{target}_{variant}"
        w_path = layer_dir / f"{stem}.safetensors"
        m_path = layer_dir / f"{stem}_manifest.json"
        if not w_path.exists() or not m_path.exists():
            raise FileNotFoundError(f"Saved v2 System 1 head missing: {w_path}")
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        _verify_weights_sha256(w_path, manifest)
        weights = load_safetensors(str(w_path))
        heads[target] = {
            "weight": np.asarray(weights["weight"], dtype=np.float32),
            "bias": np.asarray(weights["bias"], dtype=np.float32),
            "threshold": float(manifest.get("metadata", {}).get("threshold", 0.5)),
            "manifest_path": str(m_path),
            "weights_sha256": manifest.get("weights_sha256"),
        }
    return heads


def _load_saved_steering_vectors(
    steering_dir: Path,
    stem: str,
    steer_layers: tuple[int, ...] = (16, 20, 24),
) -> tuple[dict[int, np.ndarray], float, str]:
    """Load frozen residual steering vectors and alpha without recalibrating."""
    w_path = steering_dir / f"{stem}.safetensors"
    m_path = steering_dir / f"{stem}_manifest.json"
    if not w_path.exists() or not m_path.exists():
        raise FileNotFoundError(f"Saved steering artifact missing: {w_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    _verify_weights_sha256(w_path, manifest)
    weights = load_safetensors(str(w_path))
    vectors: dict[int, np.ndarray] = {}
    for layer in steer_layers:
        key = f"layers.{layer}.residual_bias_delta"
        if key not in weights:
            raise KeyError(f"Missing tensor '{key}' in {w_path}")
        vectors[int(layer)] = np.asarray(weights[key], dtype=np.float32)
    alpha = float(manifest.get("metadata", {}).get("alpha", 0.0))
    return vectors, alpha, str(m_path)


def run_frozen_heldout_eval(
    model_path: Path,
    heldout_path: Path,
    frozen_candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-013: single frozen held-out evaluation of wf-sys1-multi-route-steered-v1.

    Loads precompiled System 1 heads and steering vectors strictly from disk
    (no calibration, fitting, or threshold tuning) and evaluates against the
    matched original donor and saved random control on heldout_v1.jsonl.
    """
    import mlx.core as mx  # type: ignore
    from mlx_lm import load, stream_generate  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    from weightforge.adaptive_runner import _split_prefill_and_decode

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    head_targets = ("needs_tool", "needs_structured", "is_code", "is_reasoning")
    heads = _load_saved_v2_sys1_heads(
        frozen_candidates_dir,
        targets=head_targets,
        variant="program_svd",
        layer_depth=layer_depth,
    )
    steer_svd_np, steer_alpha, steer_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_concise_program_svd", steer_layers
    )
    steer_rand_np, _, steer_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_random_control", steer_layers
    )
    reason_svd_np, reason_alpha, reason_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_program_svd",
        steer_layers,
    )
    reason_rand_np, _, reason_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_random_control",
        steer_layers,
    )

    steer_svd_mx = {k: mx.array(v) for k, v in steer_svd_np.items()}
    steer_rand_mx = {k: mx.array(v) for k, v in steer_rand_np.items()}
    reason_svd_mx = {k: mx.array(v) for k, v in reason_svd_np.items()}
    reason_rand_mx = {k: mx.array(v) for k, v in reason_rand_np.items()}

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    cold_load_seconds = round(time.perf_counter() - t_load0, 3)

    sampler = make_sampler(temp=DECODING_CONFIG["temp"])
    warmup_prompt = format_prompt(tokenizer, "Reply with 'ok'.")
    t_cold0 = time.perf_counter()
    for _ in stream_generate(model, tokenizer, warmup_prompt, max_tokens=4, sampler=sampler):
        pass
    cold_first_prompt_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    heldout_tasks = load_tasks(heldout_path)
    steered_cid = "wf-sys1-multi-route-steered-v1"
    randctrl_cid = "wf-sys1-multi-route-randctrl-v1"
    candidate_ids = [
        "donor-qwen3.5-9b-4bit",
        steered_cid,
        randctrl_cid,
    ]
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: {t["id"]: [] for t in heldout_tasks} for cid in candidate_ids
    }
    sys1_decision_ms: list[float] = []
    early_stops: dict[str, dict[str, int]] = {
        cid: {
            "sys1_json_complete": 0,
            "sys1_code_complete": 0,
            "sys1_reason_complete": 0,
        }
        for cid in candidate_ids[1:]
    }
    pass0_preds_by_task: dict[str, dict[str, int]] = {}
    steer_by_cat: dict[str, int] = {}

    passes_completed = 0
    aborted_early = False

    for pass_idx in range(num_passes):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        order = list(heldout_tasks)
        random.Random(300 + pass_idx).shuffle(order)

        for task in order:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                aborted_early = True
                break

            tid = task["id"]
            cat = task["category"]
            max_tok = int(task.get("max_tokens", 128))

            # 1. Matched original donor AR
            formatted = format_prompt(tokenizer, task["prompt"])
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tok, sampler=sampler):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            donor_ms = (time.perf_counter() - t0) * 1000.0
            donor_v = evaluate_response(task, "".join(chunks), tmp_root)
            per_cand_runs["donor-qwen3.5-9b-4bit"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(donor_v["passed"]),
                    "schema_valid": donor_v.get("schema_valid"),
                    "false_refusal": bool(donor_v.get("false_refusal", False)),
                    "latency_ms": round(donor_ms, 2),
                    "ttft_ms": round(ttft_ms or donor_ms, 2),
                }
            )

            # 2. Frozen candidate & 3. Frozen random control
            cand_specs = (
                (steered_cid, steer_svd_mx, reason_svd_mx),
                (randctrl_cid, steer_rand_mx, reason_rand_mx),
            )
            for cid, s_deltas, r_deltas in cand_specs:
                res = _split_prefill_and_decode(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=task["prompt"],
                    layer_depth=layer_depth,
                    max_tokens=max_tok,
                    heads=heads,
                    mx=mx,
                    create_attention_mask=create_attention_mask,
                    create_ssm_mask=create_ssm_mask,
                    parallel_drafter=None,
                    steer_deltas_mx=s_deltas,
                    steer_reasoning_deltas_mx=r_deltas,
                    steer_code_deltas_mx=None,
                    enable_reason_early_stop=True,
                    async_decode=False,
                )
                sys1_decision_ms.append(float(res["sys1_decision_ms"]))
                if pass_idx == 0 and cid == steered_cid:
                    pass0_preds_by_task[tid] = dict(res.get("sys1_preds", {}))
                    if res.get("steer_applied"):
                        steer_by_cat[cat] = steer_by_cat.get(cat, 0) + 1
                if res["finish_reason"] in early_stops[cid]:
                    early_stops[cid][res["finish_reason"]] += 1
                v = evaluate_response(task, res["response_text"], tmp_root)
                per_cand_runs[cid][tid].append(
                    {
                        "pass": pass_idx,
                        "passed": bool(v["passed"]),
                        "schema_valid": v.get("schema_valid"),
                        "false_refusal": bool(v.get("false_refusal", False)),
                        "latency_ms": round(res["latency_ms"], 2),
                        "ttft_ms": round(res["ttft_ms"], 2),
                    }
                )

        if not aborted_early:
            passes_completed += 1

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
    candidate_summaries = aggregate_multipass_runs(heldout_tasks, candidate_ids, per_cand_runs)

    return {
        "experiment_id": "EXP-013",
        "protocol_amendment": "PROTOCOL_v1_AMENDMENT_1",
        "evaluation_split": "heldout_v1",
        "frozen_candidate": steered_cid,
        "frozen_weights_verified": True,
        "frozen_weights_dir": str(frozen_candidates_dir),
        "comparison_id": compute_comparison_id(heldout_path, "heldout_v1", cpu_brand),
        "harness_version": f"{HARNESS_VERSION}-multipass",
        "decoding": DECODING_CONFIG,
        "num_passes_requested": num_passes,
        "passes_completed": passes_completed,
        "aborted_early": aborted_early,
        "cold_start": {
            "cold_load_seconds": cold_load_seconds,
            "cold_first_prompt_ms": cold_first_prompt_ms,
        },
        "peak_memory_gb": peak_gb,
        "sys1_decision_p50_ms": round(percentile(sys1_decision_ms, 50.0), 2),
        "sys1_decision_p95_ms": round(percentile(sys1_decision_ms, 95.0), 2),
        "sys1_heldout_routing": _summarize_sys1_routing(
            heldout_tasks, head_targets, pass0_preds_by_task, steer_by_cat
        ),
        "head_manifests": {t: heads[t]["manifest_path"] for t in head_targets},
        "steering": {
            "selected_alpha": steer_alpha,
            "steer_layers": list(steer_layers),
            "program_svd_manifest": steer_svd_manifest,
            "random_control_manifest": steer_rand_manifest,
            "reasoning_steering": {
                "selected_alpha": reason_alpha,
                "program_svd_manifest": reason_svd_manifest,
                "random_control_manifest": reason_rand_manifest,
            },
        },
        "early_stops": early_stops,
        "candidates": candidate_summaries,
    }


def run_exp012_async_eval(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-012: 1-step-ahead async_eval decode pipelining on multi-route steered System 1."""
    return _run_v2_steered_eval_impl(
        experiment_id="EXP-012",
        head_targets=("needs_tool", "needs_structured", "is_code", "is_reasoning"),
        steered_cid="wf-sys1-multi-route-async-v1",
        randctrl_cid="wf-sys1-multi-route-async-randctrl-v1",
        model_path=model_path,
        calibration_path=calibration_path,
        development_path=development_path,
        candidates_dir=candidates_dir,
        tmp_root=tmp_root,
        num_passes=num_passes,
        layer_depth=layer_depth,
        steer_layers=steer_layers,
        cpu_brand=cpu_brand,
        peak_memory_gb_limit=peak_memory_gb_limit,
        deadline_epoch=deadline_epoch,
    )


def _verify_weights_sha256(w_path: Path, manifest: dict[str, Any]) -> None:
    expected = manifest.get("weights_sha256")
    if expected:
        actual = hashlib.sha256(w_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {w_path}: expected {expected}, got {actual}"
            )


def _load_saved_v2_sys1_heads(
    cand_dir: Path,
    targets: tuple[str, ...] = ("needs_tool", "needs_structured", "is_code", "is_reasoning"),
    variant: str = "program_svd",
    layer_depth: int = 16,
) -> dict[str, dict[str, Any]]:
    """Load frozen v2 System 1 head weights and manifests without refitting."""
    layer_dir = cand_dir / f"L{layer_depth}"
    heads: dict[str, dict[str, Any]] = {}
    for target in targets:
        stem = f"sys1_v2_L{layer_depth}_{target}_{variant}"
        w_path = layer_dir / f"{stem}.safetensors"
        m_path = layer_dir / f"{stem}_manifest.json"
        if not w_path.exists() or not m_path.exists():
            raise FileNotFoundError(f"Saved v2 System 1 head missing: {w_path}")
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        _verify_weights_sha256(w_path, manifest)
        weights = load_safetensors(str(w_path))
        heads[target] = {
            "weight": np.asarray(weights["weight"], dtype=np.float32),
            "bias": np.asarray(weights["bias"], dtype=np.float32),
            "threshold": float(manifest.get("metadata", {}).get("threshold", 0.5)),
            "manifest_path": str(m_path),
            "weights_sha256": manifest.get("weights_sha256"),
        }
    return heads


def _load_saved_steering_vectors(
    steering_dir: Path,
    stem: str,
    steer_layers: tuple[int, ...] = (16, 20, 24),
) -> tuple[dict[int, np.ndarray], float, str]:
    """Load frozen residual steering vectors and alpha without recalibrating."""
    w_path = steering_dir / f"{stem}.safetensors"
    m_path = steering_dir / f"{stem}_manifest.json"
    if not w_path.exists() or not m_path.exists():
        raise FileNotFoundError(f"Saved steering artifact missing: {w_path}")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    _verify_weights_sha256(w_path, manifest)
    weights = load_safetensors(str(w_path))
    vectors: dict[int, np.ndarray] = {}
    for layer in steer_layers:
        key = f"layers.{layer}.residual_bias_delta"
        if key not in weights:
            raise KeyError(f"Missing tensor '{key}' in {w_path}")
        vectors[int(layer)] = np.asarray(weights[key], dtype=np.float32)
    alpha = float(manifest.get("metadata", {}).get("alpha", 0.0))
    return vectors, alpha, str(m_path)


def run_frozen_heldout_eval(
    model_path: Path,
    heldout_path: Path,
    frozen_candidates_dir: Path,
    tmp_root: Path,
    num_passes: int = 2,
    layer_depth: int = 16,
    steer_layers: tuple[int, ...] = (16, 20, 24),
    cpu_brand: str | None = None,
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    """Run EXP-013: single frozen held-out evaluation of wf-sys1-multi-route-steered-v1.

    Loads precompiled System 1 heads and steering vectors strictly from disk
    (no calibration, fitting, or threshold tuning) and evaluates against the
    matched original donor and saved random control on heldout_v1.jsonl.
    """
    import mlx.core as mx  # type: ignore
    from mlx_lm import load, stream_generate  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.sample_utils import make_sampler  # type: ignore

    from weightforge.adaptive_runner import _split_prefill_and_decode

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    head_targets = ("needs_tool", "needs_structured", "is_code", "is_reasoning")
    heads = _load_saved_v2_sys1_heads(
        frozen_candidates_dir,
        targets=head_targets,
        variant="program_svd",
        layer_depth=layer_depth,
    )
    steer_svd_np, steer_alpha, steer_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_concise_program_svd", steer_layers
    )
    steer_rand_np, _, steer_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering", "steer_random_control", steer_layers
    )
    reason_svd_np, reason_alpha, reason_svd_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_program_svd",
        steer_layers,
    )
    reason_rand_np, _, reason_rand_manifest = _load_saved_steering_vectors(
        frozen_candidates_dir / "steering_reasoning",
        "steer_reasoning_random_control",
        steer_layers,
    )

    steer_svd_mx = {k: mx.array(v) for k, v in steer_svd_np.items()}
    steer_rand_mx = {k: mx.array(v) for k, v in steer_rand_np.items()}
    reason_svd_mx = {k: mx.array(v) for k, v in reason_svd_np.items()}
    reason_rand_mx = {k: mx.array(v) for k, v in reason_rand_np.items()}

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    cold_load_seconds = round(time.perf_counter() - t_load0, 3)

    sampler = make_sampler(temp=DECODING_CONFIG["temp"])
    warmup_prompt = format_prompt(tokenizer, "Reply with 'ok'.")
    t_cold0 = time.perf_counter()
    for _ in stream_generate(model, tokenizer, warmup_prompt, max_tokens=4, sampler=sampler):
        pass
    cold_first_prompt_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    heldout_tasks = load_tasks(heldout_path)
    steered_cid = "wf-sys1-multi-route-steered-v1"
    randctrl_cid = "wf-sys1-multi-route-randctrl-v1"
    candidate_ids = [
        "donor-qwen3.5-9b-4bit",
        steered_cid,
        randctrl_cid,
    ]
    per_cand_runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        cid: {t["id"]: [] for t in heldout_tasks} for cid in candidate_ids
    }
    sys1_decision_ms: list[float] = []
    early_stops: dict[str, dict[str, int]] = {
        cid: {
            "sys1_json_complete": 0,
            "sys1_code_complete": 0,
            "sys1_reason_complete": 0,
        }
        for cid in candidate_ids[1:]
    }
    pass0_preds_by_task: dict[str, dict[str, int]] = {}
    steer_by_cat: dict[str, int] = {}

    passes_completed = 0
    aborted_early = False

    for pass_idx in range(num_passes):
        if deadline_epoch is not None and time.time() >= deadline_epoch:
            aborted_early = True
            break

        order = list(heldout_tasks)
        random.Random(300 + pass_idx).shuffle(order)

        for task in order:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                aborted_early = True
                break

            tid = task["id"]
            cat = task["category"]
            max_tok = int(task.get("max_tokens", 128))

            # 1. Matched original donor AR
            formatted = format_prompt(tokenizer, task["prompt"])
            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []
            for resp in stream_generate(model, tokenizer, formatted, max_tokens=max_tok, sampler=sampler):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(resp.text)
            donor_ms = (time.perf_counter() - t0) * 1000.0
            donor_v = evaluate_response(task, "".join(chunks), tmp_root)
            per_cand_runs["donor-qwen3.5-9b-4bit"][tid].append(
                {
                    "pass": pass_idx,
                    "passed": bool(donor_v["passed"]),
                    "schema_valid": donor_v.get("schema_valid"),
                    "false_refusal": bool(donor_v.get("false_refusal", False)),
                    "latency_ms": round(donor_ms, 2),
                    "ttft_ms": round(ttft_ms or donor_ms, 2),
                }
            )

            # 2. Frozen candidate & 3. Frozen random control
            cand_specs = (
                (steered_cid, steer_svd_mx, reason_svd_mx),
                (randctrl_cid, steer_rand_mx, reason_rand_mx),
            )
            for cid, s_deltas, r_deltas in cand_specs:
                res = _split_prefill_and_decode(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_text=task["prompt"],
                    layer_depth=layer_depth,
                    max_tokens=max_tok,
                    heads=heads,
                    mx=mx,
                    create_attention_mask=create_attention_mask,
                    create_ssm_mask=create_ssm_mask,
                    parallel_drafter=None,
                    steer_deltas_mx=s_deltas,
                    steer_reasoning_deltas_mx=r_deltas,
                    steer_code_deltas_mx=None,
                    enable_reason_early_stop=True,
                    async_decode=False,
                )
                sys1_decision_ms.append(float(res["sys1_decision_ms"]))
                if pass_idx == 0 and cid == steered_cid:
                    pass0_preds_by_task[tid] = dict(res.get("sys1_preds", {}))
                    if res.get("steer_applied"):
                        steer_by_cat[cat] = steer_by_cat.get(cat, 0) + 1
                if res["finish_reason"] in early_stops[cid]:
                    early_stops[cid][res["finish_reason"]] += 1
                v = evaluate_response(task, res["response_text"], tmp_root)
                per_cand_runs[cid][tid].append(
                    {
                        "pass": pass_idx,
                        "passed": bool(v["passed"]),
                        "schema_valid": v.get("schema_valid"),
                        "false_refusal": bool(v.get("false_refusal", False)),
                        "latency_ms": round(res["latency_ms"], 2),
                        "ttft_ms": round(res["ttft_ms"], 2),
                    }
                )

        if not aborted_early:
            passes_completed += 1

    peak_gb = round(mx.get_peak_memory() / (1024**3), 4) if hasattr(mx, "get_peak_memory") else 0.0
    candidate_summaries = aggregate_multipass_runs(heldout_tasks, candidate_ids, per_cand_runs)

    return {
        "experiment_id": "EXP-013",
        "protocol_amendment": "PROTOCOL_v1_AMENDMENT_1",
        "evaluation_split": "heldout_v1",
        "frozen_candidate": steered_cid,
        "frozen_weights_verified": True,
        "frozen_weights_dir": str(frozen_candidates_dir),
        "comparison_id": compute_comparison_id(heldout_path, "heldout_v1", cpu_brand),
        "harness_version": f"{HARNESS_VERSION}-multipass",
        "decoding": DECODING_CONFIG,
        "num_passes_requested": num_passes,
        "passes_completed": passes_completed,
        "aborted_early": aborted_early,
        "cold_start": {
            "cold_load_seconds": cold_load_seconds,
            "cold_first_prompt_ms": cold_first_prompt_ms,
        },
        "peak_memory_gb": peak_gb,
        "sys1_decision_p50_ms": round(percentile(sys1_decision_ms, 50.0), 2),
        "sys1_decision_p95_ms": round(percentile(sys1_decision_ms, 95.0), 2),
        "sys1_heldout_routing": _summarize_sys1_routing(
            heldout_tasks, head_targets, pass0_preds_by_task, steer_by_cat
        ),
        "head_manifests": {t: heads[t]["manifest_path"] for t in head_targets},
        "steering": {
            "selected_alpha": steer_alpha,
            "steer_layers": list(steer_layers),
            "program_svd_manifest": steer_svd_manifest,
            "random_control_manifest": steer_rand_manifest,
            "reasoning_steering": {
                "selected_alpha": reason_alpha,
                "program_svd_manifest": reason_svd_manifest,
                "random_control_manifest": reason_rand_manifest,
            },
        },
        "early_stops": early_stops,
        "candidates": candidate_summaries,
    }
