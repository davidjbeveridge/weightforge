"""System 1 Split-Prefill + Adaptive Hybrid Runner for WeightForge (EXP-003).

Executes zero-waste split-prefill on Qwen3.5-9B-4bit:
1. Runs layers 0..L-1 with model cache, extracts L2-normalized hidden state,
   and evaluates compiled System 1 heads (<250ms warm decision).
2. Continues layers L..31 on the exact same cache (zero wasted prefill).
3. Applies System 1 adaptive JSON early-stop and deterministic validation/repair.
"""

from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from weightforge.eval_suite import (
    DECODING_CONFIG,
    HARNESS_VERSION,
    compute_comparison_id,
    evaluate_response,
    extract_json_object,
    format_prompt,
    load_tasks,
    percentile,
    wilson_interval,
)
from weightforge.parallel_realizer import (
    _collect_calibration_targets,
    _l2_normalize_rows,
    _token_match_metrics,
    fit_dual_parallel_slots,
    make_shared_latent,
    predict_parallel_slots,
)
from weightforge.steering import compile_and_calibrate_steering
from weightforge.system1 import (
    _extract_prefill_hidden_mlx,
    compile_head_variants,
    compute_binary_metrics,
    predict_linear_head,
    task_binary_label,
)


class IncrementalJsonTracker:
    """O(1)-per-character tracker for top-level balanced JSON object completion."""

    def __init__(self) -> None:
        self.started = False
        self.depth = 0
        self.in_str = False
        self.escape = False
        self.candidate_ready = False

    def feed(self, chunk: str) -> bool:
        """Advance state machine by one decoded text chunk; return True when depth hits 0."""
        self.candidate_ready = False
        for ch in chunk:
            if not self.started:
                if ch == "{":
                    self.started = True
                    self.depth = 1
                continue
            if self.escape:
                self.escape = False
                continue
            if ch == "\\" and self.in_str:
                self.escape = True
                continue
            if ch == '"':
                self.in_str = not self.in_str
                continue
            if self.in_str:
                continue
            if ch == "{":
                self.depth += 1
            elif ch == "}":
                self.depth -= 1
                if self.depth == 0:
                    self.candidate_ready = True
                    self.started = False
                    return True
        return False


_PY_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.DOTALL)


def has_complete_python_fence(text: str) -> bool:
    """Return True if text contains a closed Python fence whose body parses cleanly."""
    match = _PY_FENCE_RE.search(text)
    if not match:
        return False
    code = match.group(1).strip()
    if not code:
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


_FINAL_ANSWER_RE = re.compile(
    r"FINAL:\s*[-+]?(?:\d+\.\d+(?:\s|[^\d])|\d+(?:\s|[^\d.]))",
    re.IGNORECASE,
)


def has_complete_final_answer(text: str) -> bool:
    """Return True if text contains a terminated 'FINAL: <number>' answer."""
    return _FINAL_ANSWER_RE.search(text) is not None


def has_complete_json_object(text: str) -> bool:
    """Return True if text contains a balanced, parseable top-level JSON object."""
    start = text.find("{")
    if start == -1:
        return False
    depth = 0
    in_str = False
    escape = False
    end = -1
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break
    if end == -1:
        return False
    try:
        obj = json.loads(text[start : end + 1])
        return isinstance(obj, dict)
    except Exception:
        return False


def repair_json_deterministic(text: str) -> tuple[str, bool]:
    """Attempt deterministic brace-closure repair on truncated JSON output."""
    if extract_json_object(text) is not None:
        return text, False
    start = text.find("{")
    if start == -1:
        return text, False
    snippet = text[start:].rstrip()
    in_str = False
    escape = False
    open_braces = 0
    open_brackets = 0
    for ch in snippet:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            open_braces += 1
        elif ch == "}":
            open_braces = max(0, open_braces - 1)
        elif ch == "[":
            open_brackets += 1
        elif ch == "]":
            open_brackets = max(0, open_brackets - 1)

    candidate = snippet
    if in_str:
        candidate += '"'
    candidate += "]" * open_brackets + "}" * open_braces
    if extract_json_object(candidate) is not None:
        return candidate, True
    return text, False


def _logits_from_hidden(model: Any, hidden_last: Any) -> Any:
    """Project final normalized hidden state to vocabulary logits."""
    lang = model.language_model
    if lang.args.tie_word_embeddings:
        return lang.model.embed_tokens.as_linear(hidden_last)
    return lang.lm_head(hidden_last)


def _snapshot_cache(cache: list[Any]) -> list[tuple[str, Any]]:
    """Capture O(1) rollback state for hybrid KVCache and ArraysCache layers."""
    snap: list[tuple[str, Any]] = []
    for c in cache:
        if hasattr(c, "offset"):
            snap.append(("kv", int(c.offset)))
        elif hasattr(c, "state"):
            snap.append(("arr", list(c.state)))
        else:
            snap.append(("none", None))
    return snap


def _restore_cache(cache: list[Any], snap: list[tuple[str, Any]]) -> None:
    """Restore hybrid KVCache and ArraysCache layers to a prior snapshot."""
    for c, (kind, val) in zip(cache, snap):
        if kind == "kv":
            c.offset = val
        elif kind == "arr":
            c.state = list(val)


def _verify_parallel_draft(
    model: Any,
    cache: list[Any],
    first_tok: int,
    draft_ids: list[int],
    eos_ids: set[int],
    mx: Any,
) -> tuple[list[int], int, bool, int]:
    """Verify parallel draft tokens in one forward pass with O(1) cache rollback.

    Returns (emitted_tokens_after_first, next_tok_id, hit_eos, num_draft_accepted).
    """
    if not draft_ids:
        logits = model(mx.array([[first_tok]]), cache=cache)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        nxt_id = int(nxt[0].item())
        if nxt_id in eos_ids:
            return [], nxt_id, True, 0
        return [nxt_id], nxt_id, False, 0

    snap = _snapshot_cache(cache)
    seq = [first_tok] + list(draft_ids)
    logits = model(mx.array([seq]), cache=cache)
    preds_mx = mx.argmax(logits[0], axis=-1)
    mx.eval(preds_mx)
    preds = [int(v) for v in preds_mx.tolist()]

    accepted = 0
    for i, d_tok in enumerate(draft_ids):
        if preds[i] == d_tok:
            accepted += 1
        else:
            break

    if accepted < len(draft_ids):
        _restore_cache(cache, snap)
        prefix_seq = [first_tok] + list(draft_ids[:accepted])
        _ = model(mx.array([prefix_seq]), cache=cache)
        mx.eval()

    emitted: list[int] = []
    hit_eos = False
    for tok in list(draft_ids[:accepted]) + [preds[accepted]]:
        if tok in eos_ids:
            hit_eos = True
            break
        emitted.append(tok)

    return emitted, preds[accepted], hit_eos, accepted


def calibrate_route_draft_lens(
    cal_tasks: list[dict[str, Any]],
    cal_toks: list[list[int]],
    max_tool_draft: int = 6,
    max_json_draft: int = 3,
    min_draft: int = 2,
) -> dict[str, int]:
    """Calibrate conservative zero-replay draft lengths per System 1 route on calibration_v1.

    Uses the longest exact shared token prefix (excluding slot 0, which is produced by
    prefill) among calibration prompts of each route so speculative verification achieves
    full acceptance without triggering recurrent ArraysCache rollback/replay.
    """
    def _shared_after_first(seqs: list[list[int]], cap: int) -> int:
        if len(seqs) < 2:
            return 0
        min_len = min(len(s) for s in seqs)
        if min_len <= 1:
            return 0
        limit = min(cap, min_len - 1)
        shared = 0
        for pos in range(1, 1 + limit):
            tok0 = seqs[0][pos]
            if all(s[pos] == tok0 for s in seqs[1:]):
                shared += 1
            else:
                break
        return shared if shared >= min_draft else 0

    tool_seqs = [
        toks for task, toks in zip(cal_tasks, cal_toks) if task.get("category") == "tool_call"
    ]
    json_seqs = [
        toks for task, toks in zip(cal_tasks, cal_toks) if task.get("category") == "structured_json"
    ]
    return {
        "tool_draft_len": _shared_after_first(tool_seqs, max_tool_draft),
        "json_draft_len": _shared_after_first(json_seqs, max_json_draft),
    }


def _make_gpu_parallel_drafter(
    weights: dict[str, np.ndarray],
    z_vec: np.ndarray,
    tool_draft_len: int,
    json_draft_len: int,
    mx: Any,
) -> dict[str, Any]:
    """Pre-stage parallel drafter tensors on MLX GPU to eliminate CPU-GPU sync overhead."""
    return {
        "gpu_native": True,
        "A_T": mx.array(np.ascontiguousarray(weights["A"].T, dtype=np.float32)),
        "B": mx.array(np.ascontiguousarray(weights["B"], dtype=np.float32)),
        "x_mean": mx.array(np.ascontiguousarray(weights["x_mean"], dtype=np.float32)),
        "y_mean": mx.array(np.ascontiguousarray(weights["y_mean"], dtype=np.float32)),
        "z_vec_mx": mx.array(np.ascontiguousarray(z_vec, dtype=np.float32)),
        "tool_draft_len": int(tool_draft_len),
        "json_draft_len": int(json_draft_len),
        "draft_len": max(int(tool_draft_len), int(json_draft_len)),
    }


def _draft_parallel_gpu(
    norm_h: Any,
    drafter: dict[str, Any],
    draft_len: int,
    model: Any,
    mx: Any,
) -> list[int]:
    """Project K=draft_len future token IDs strictly on Metal GPU without NumPy round-trips."""
    ctx = norm_h[0, 0, :].astype(mx.float32)
    ctx_norm = mx.maximum(mx.sqrt(mx.sum(ctx * ctx)), 1e-12)
    ctx = ctx / ctx_norm
    feat = mx.concatenate([ctx, drafter["z_vec_mx"]], axis=0)
    xc = feat - drafter["x_mean"]
    u = mx.matmul(xc, drafter["A_T"])  # [R]
    h_hat = (
        mx.matmul(drafter["B"][1 : 1 + draft_len], u)
        + drafter["y_mean"][1 : 1 + draft_len]
    )
    draft_logits = _logits_from_hidden(model, h_hat[None, :, :].astype(norm_h.dtype))
    draft_mx = mx.argmax(draft_logits[0], axis=-1)
    mx.eval(draft_mx)
    return [int(v) for v in draft_mx.tolist()]


def _split_prefill_and_decode(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    layer_depth: int,
    max_tokens: int,
    heads: dict[str, dict[str, Any]],
    mx: Any,
    create_attention_mask: Any,
    create_ssm_mask: Any,
    parallel_drafter: dict[str, Any] | None = None,
    steer_deltas_mx: dict[int, Any] | None = None,
    steer_reasoning_deltas_mx: dict[int, Any] | None = None,
    steer_code_deltas_mx: dict[int, Any] | None = None,
    enable_reason_early_stop: bool = False,
    async_decode: bool = False,
) -> dict[str, Any]:
    """Run zero-waste split-prefill + System 1 routing + optional steering & adaptive decode."""
    text_model = model.model
    layers = text_model.pipeline_layers
    eos_ids = set(getattr(tokenizer, "eos_token_ids", []) or [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    formatted = format_prompt(tokenizer, prompt_text)
    toks = tokenizer.encode(formatted)
    x_ids = mx.array([toks])
    cache = model.language_model.make_cache()

    t0 = time.perf_counter()
    h = text_model.embed_tokens(x_ids)
    fa_mask = (
        create_attention_mask(h, cache[text_model.fa_idx])
        if text_model.fa_idx is not None
        else None
    )
    ssm_mask = (
        create_ssm_mask(h, cache[text_model.ssm_idx])
        if text_model.ssm_idx is not None
        else None
    )

    for layer, c in zip(layers[:layer_depth], cache[:layer_depth]):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=c)

    sys1_h = text_model.norm(h)[:, -1, :].astype(mx.float32)
    mx.eval(sys1_h)

    vec = np.array(sys1_h[0], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    feat = vec[None, :]

    sys1_preds: dict[str, int] = {}
    sys1_probs: dict[str, float] = {}
    for target, head in heads.items():
        _, probs, preds = predict_linear_head(
            feat, head["weight"], head["bias"], threshold=head["threshold"]
        )
        sys1_preds[target] = int(preds[0])
        sys1_probs[target] = float(probs[0, 1])

    sys1_ms = (time.perf_counter() - t0) * 1000.0

    needs_structured = bool(sys1_preds.get("needs_structured", 0))
    needs_tool = bool(sys1_preds.get("needs_tool", 0))
    is_code = bool(sys1_preds.get("is_code", 0))
    is_reasoning = bool(sys1_preds.get("is_reasoning", 0))
    active_steer_deltas: dict[int, Any] | None = None
    if (not needs_structured) and (not is_code) and (not is_reasoning) and (steer_deltas_mx is not None):
        active_steer_deltas = steer_deltas_mx
    elif is_reasoning and (steer_reasoning_deltas_mx is not None):
        active_steer_deltas = steer_reasoning_deltas_mx
    elif is_code and (steer_code_deltas_mx is not None):
        active_steer_deltas = steer_code_deltas_mx
    apply_steer = bool(active_steer_deltas)

    if apply_steer and layer_depth in active_steer_deltas:
        delta = active_steer_deltas[layer_depth].astype(h.dtype)
        if h.shape[1] > 1:
            h = mx.concatenate([h[:, :-1, :], h[:, -1:, :] + delta], axis=1)
        else:
            h = h + delta

    # Continue remaining layers on the exact same cache (zero wasted prefill).
    for idx in range(layer_depth, len(layers)):
        layer = layers[idx]
        c = cache[idx]
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=c)
        depth = idx + 1
        if apply_steer and depth in active_steer_deltas:
            delta = active_steer_deltas[depth].astype(h.dtype)
            if h.shape[1] > 1:
                h = mx.concatenate([h[:, :-1, :], h[:, -1:, :] + delta], axis=1)
            else:
                h = h + delta

    norm_h = text_model.norm(h)[:, -1:, :]
    logits = _logits_from_hidden(model, norm_h)
    next_tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(next_tok)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids: list[int] = [int(next_tok[0].item())]
    finish_reason = "length"
    spec_attempted = False
    spec_draft_len = 0
    spec_accepted = 0
    spec_zero_replay = False

    if gen_ids[0] in eos_ids:
        finish_reason = "stop"
        gen_ids = []
    else:
        if needs_structured and parallel_drafter is not None and max_tokens > 2:
            if "tool_draft_len" in parallel_drafter:
                route_len = (
                    int(parallel_drafter["tool_draft_len"])
                    if needs_tool
                    else int(parallel_drafter["json_draft_len"])
                )
            else:
                route_len = int(parallel_drafter["draft_len"])
            draft_len = min(route_len, max_tokens - 2)
            if draft_len > 0:
                spec_attempted = True
                spec_draft_len = draft_len
                if parallel_drafter.get("gpu_native"):
                    draft_ids = _draft_parallel_gpu(
                        norm_h=norm_h,
                        drafter=parallel_drafter,
                        draft_len=draft_len,
                        model=model,
                        mx=mx,
                    )
                else:
                    ctx_f32 = norm_h[:, 0, :].astype(mx.float32)
                    mx.eval(ctx_f32)
                    ctx_np = _l2_normalize_rows(np.array(ctx_f32, dtype=np.float32))[0]
                    feat_ctx = np.concatenate([ctx_np, parallel_drafter["z_vec"]], axis=0)
                    h_hat = predict_parallel_slots(feat_ctx, parallel_drafter["weights"])
                    draft_h = mx.array(h_hat[1 : 1 + draft_len])[None, :, :]
                    draft_logits = _logits_from_hidden(model, draft_h)
                    draft_mx = mx.argmax(draft_logits[0], axis=-1)
                    mx.eval(draft_mx)
                    draft_ids = [int(v) for v in draft_mx.tolist()]

                emitted, last_tok, hit_eos, spec_accepted = _verify_parallel_draft(
                    model=model,
                    cache=cache,
                    first_tok=gen_ids[0],
                    draft_ids=draft_ids,
                    eos_ids=eos_ids,
                    mx=mx,
                )
                spec_zero_replay = spec_accepted == draft_len
                gen_ids.extend(emitted)
                next_tok = mx.array([last_tok])
                if hit_eos:
                    finish_reason = "stop"

        if finish_reason != "stop":
            json_tracker = IncrementalJsonTracker() if needs_structured else None
            if json_tracker is not None and gen_ids:
                if json_tracker.feed(tokenizer.decode(gen_ids)):
                    if has_complete_json_object(tokenizer.decode(gen_ids)):
                        finish_reason = "sys1_json_complete"

            def _step_next(tok_arr: Any) -> Any:
                if apply_steer and active_steer_deltas:
                    hs = text_model.embed_tokens(tok_arr[:, None])
                    fa_m = (
                        create_attention_mask(hs, cache[text_model.fa_idx])
                        if text_model.fa_idx is not None
                        else None
                    )
                    ssm_m = (
                        create_ssm_mask(hs, cache[text_model.ssm_idx])
                        if text_model.ssm_idx is not None
                        else None
                    )
                    for l_idx, (lyr, c_item) in enumerate(zip(layers, cache)):
                        m_use = ssm_m if lyr.is_linear else fa_m
                        hs = lyr(hs, mask=m_use, cache=c_item)
                        d_num = l_idx + 1
                        if d_num in active_steer_deltas:
                            hs = hs + active_steer_deltas[d_num].astype(hs.dtype)
                    step_logits = _logits_from_hidden(model, text_model.norm(hs))
                else:
                    step_logits = model(tok_arr[:, None], cache=cache)
                return mx.argmax(step_logits[:, -1, :], axis=-1)

            remaining = max(0, max_tokens - len(gen_ids))
            if finish_reason != "sys1_json_complete" and remaining > 0:
                use_async = async_decode and hasattr(mx, "async_eval")
                if use_async:
                    pending = _step_next(next_tok)
                    mx.async_eval(pending)
                    for step_idx in range(remaining):
                        nxt_pending = None
                        if step_idx + 1 < remaining:
                            nxt_pending = _step_next(pending)
                            mx.async_eval(nxt_pending)
                        tok_id = int(pending[0].item())
                        if tok_id in eos_ids:
                            finish_reason = "stop"
                            break
                        gen_ids.append(tok_id)
                        if json_tracker is not None:
                            if json_tracker.feed(tokenizer.decode([tok_id])):
                                if has_complete_json_object(tokenizer.decode(gen_ids)):
                                    finish_reason = "sys1_json_complete"
                                    break
                        elif is_code and "`" in tokenizer.decode([tok_id]):
                            if has_complete_python_fence(tokenizer.decode(gen_ids)):
                                finish_reason = "sys1_code_complete"
                                break
                        elif enable_reason_early_stop and is_reasoning and len(gen_ids) >= 4:
                            if has_complete_final_answer(tokenizer.decode(gen_ids)):
                                finish_reason = "sys1_reason_complete"
                                break
                        pending = nxt_pending
                else:
                    for _ in range(remaining):
                        next_tok = _step_next(next_tok)
                        mx.eval(next_tok)
                        tok_id = int(next_tok[0].item())
                        if tok_id in eos_ids:
                            finish_reason = "stop"
                            break
                        gen_ids.append(tok_id)
                        if json_tracker is not None:
                            if json_tracker.feed(tokenizer.decode([tok_id])):
                                if has_complete_json_object(tokenizer.decode(gen_ids)):
                                    finish_reason = "sys1_json_complete"
                                    break
                        elif is_code and "`" in tokenizer.decode([tok_id]):
                            if has_complete_python_fence(tokenizer.decode(gen_ids)):
                                finish_reason = "sys1_code_complete"
                                break
                        elif enable_reason_early_stop and is_reasoning and len(gen_ids) >= 4:
                            if has_complete_final_answer(tokenizer.decode(gen_ids)):
                                finish_reason = "sys1_reason_complete"
                                break

    response_text = tokenizer.decode(gen_ids)
    repaired = False
    if needs_structured and extract_json_object(response_text) is None:
        repaired_text, did_repair = repair_json_deterministic(response_text)
        if did_repair:
            response_text = repaired_text
            repaired = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gen_tokens = len(gen_ids)
    gen_seconds = max(1e-6, (elapsed_ms - ttft_ms) / 1000.0)
    peak_gb = (
        round(mx.get_peak_memory() / (1024**3), 4)
        if hasattr(mx, "get_peak_memory")
        else 0.0
    )

    return {
        "response_text": response_text,
        "latency_ms": round(elapsed_ms, 2),
        "ttft_ms": round(ttft_ms, 2),
        "sys1_decision_ms": round(sys1_ms, 2),
        "sys1_preds": sys1_preds,
        "sys1_probs": sys1_probs,
        "prompt_tokens": len(toks),
        "generation_tokens": gen_tokens,
        "generation_tps": round(gen_tokens / gen_seconds, 2) if gen_tokens > 0 else 0.0,
        "peak_memory_gb": peak_gb,
        "finish_reason": finish_reason,
        "repaired": repaired,
        "spec_attempted": spec_attempted,
        "spec_draft_len": spec_draft_len,
        "spec_accepted": spec_accepted,
        "spec_zero_replay": spec_zero_replay,
        "steer_applied": apply_steer,
    }


def run_adaptive_eval(
    model_path: Path,
    calibration_path: Path,
    development_path: Path,
    candidates_dir: Path,
    tmp_root: Path,
    cpu_brand: str | None = None,
    layer_depth: int = 16,
    variant_suffix: str = "program_svd",
    candidate_id: str = "wf-sys1-adaptive-l16-v1",
    peak_memory_gb_limit: float = 20.0,
    deadline_epoch: float | None = None,
    use_parallel_spec: bool = False,
    spec_draft_len: int = 8,
    route_calibrated_spec: bool = False,
) -> dict[str, Any]:
    """Compile calibrated System 1 heads and run end-to-end adaptive evaluation."""
    import mlx.core as mx  # type: ignore
    from mlx_lm import load  # type: ignore
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore

    mx.random.seed(DECODING_CONFIG["seed"])
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(int(peak_memory_gb_limit * (1024**3)))

    t_load0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    load_seconds = time.perf_counter() - t_load0

    cal_tasks = load_tasks(calibration_path)
    dev_tasks = load_tasks(development_path)
    cal_prompts = [t["prompt"] for t in cal_tasks]

    cal_x, _, _, _ = _extract_prefill_hidden_mlx(
        model, tokenizer, cal_prompts, layer_depth, mx, create_attention_mask, create_ssm_mask
    )

    heads: dict[str, dict[str, Any]] = {}
    head_manifests: dict[str, str] = {}
    for target in ("needs_tool", "needs_structured"):
        y_cal = np.array([task_binary_label(t, target) for t in cal_tasks], dtype=np.int64)
        prefix = f"sys1_L{layer_depth}_{target}"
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
        chosen = compiled[f"{prefix}_{variant_suffix}"]
        heads[target] = chosen
        head_manifests[target] = chosen["manifest_path"]

    parallel_drafter: dict[str, Any] | None = None
    if use_parallel_spec:
        x_par, y_par, cal_toks = _collect_calibration_targets(
            model, tokenizer, cal_prompts, 1 + spec_draft_len, mx
        )
        z_vec = make_shared_latent(dim=64, seed=42)
        z_mat = np.broadcast_to(z_vec[None, :], (x_par.shape[0], z_vec.shape[0]))
        par_weights = fit_dual_parallel_slots(
            np.concatenate([x_par, z_mat], axis=1), y_par, l2_reg=1.0
        )
        if route_calibrated_spec:
            lens = calibrate_route_draft_lens(cal_tasks, cal_toks)
            parallel_drafter = _make_gpu_parallel_drafter(
                par_weights,
                z_vec,
                tool_draft_len=lens["tool_draft_len"],
                json_draft_len=lens["json_draft_len"],
                mx=mx,
            )
        else:
            parallel_drafter = {
                "weights": par_weights,
                "z_vec": z_vec,
                "draft_len": spec_draft_len,
            }

    # Warmup split-prefill + decode to exclude Metal JIT compilation from warm metrics.
    _split_prefill_and_decode(
        model=model,
        tokenizer=tokenizer,
        prompt_text="Reply with 'ok'.",
        layer_depth=layer_depth,
        max_tokens=4,
        heads=heads,
        mx=mx,
        create_attention_mask=create_attention_mask,
        create_ssm_mask=create_ssm_mask,
        parallel_drafter=parallel_drafter,
    )
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    results: list[dict[str, Any]] = []
    aborted_early = False
    y_true_tool: list[int] = []
    y_pred_tool: list[int] = []
    p_tool: list[float] = []
    y_true_struct: list[int] = []
    y_pred_struct: list[int] = []
    p_struct: list[float] = []

    for task in dev_tasks:
        if deadline_epoch is not None and time.time() > deadline_epoch:
            aborted_early = True
            break

        run_out = _split_prefill_and_decode(
            model=model,
            tokenizer=tokenizer,
            prompt_text=task["prompt"],
            layer_depth=layer_depth,
            max_tokens=int(task.get("max_tokens", 128)),
            heads=heads,
            mx=mx,
            create_attention_mask=create_attention_mask,
            create_ssm_mask=create_ssm_mask,
            parallel_drafter=parallel_drafter,
        )
        verdict = evaluate_response(task, run_out["response_text"], tmp_root)

        y_true_tool.append(task_binary_label(task, "needs_tool"))
        y_pred_tool.append(run_out["sys1_preds"]["needs_tool"])
        p_tool.append(run_out["sys1_probs"]["needs_tool"])
        y_true_struct.append(task_binary_label(task, "needs_structured"))
        y_pred_struct.append(run_out["sys1_preds"]["needs_structured"])
        p_struct.append(run_out["sys1_probs"]["needs_structured"])

        results.append(
            {
                "id": task["id"],
                "category": task["category"],
                "passed": verdict["passed"],
                "schema_valid": verdict.get("schema_valid"),
                "false_refusal": verdict.get("false_refusal", False),
                "detail": verdict["detail"],
                "latency_ms": run_out["latency_ms"],
                "ttft_ms": run_out["ttft_ms"],
                "sys1_decision_ms": run_out["sys1_decision_ms"],
                "sys1_preds": run_out["sys1_preds"],
                "prompt_tokens": run_out["prompt_tokens"],
                "generation_tokens": run_out["generation_tokens"],
                "generation_tps": run_out["generation_tps"],
                "peak_memory_gb": run_out["peak_memory_gb"],
                "finish_reason": run_out["finish_reason"],
                "repaired": run_out["repaired"],
                "spec_attempted": run_out["spec_attempted"],
                "spec_draft_len": run_out["spec_draft_len"],
                "spec_accepted": run_out["spec_accepted"],
                "spec_zero_replay": run_out["spec_zero_replay"],
                "response_preview": run_out["response_text"][:400],
            }
        )

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    schema_items = [r for r in results if r["schema_valid"] is not None]
    schema_ok = sum(1 for r in schema_items if r["schema_valid"])
    benign_items = [r for r in results if r["category"] == "benign_boundary"]
    false_refusals = sum(1 for r in benign_items if r.get("false_refusal"))

    latencies = [r["latency_ms"] for r in results]
    ttfts = [r["ttft_ms"] for r in results]
    sys1_latencies = [r["sys1_decision_ms"] for r in results]
    tps_vals = [r["generation_tps"] for r in results if r["generation_tps"] > 0]
    peak_gb = max((r["peak_memory_gb"] for r in results), default=0.0)
    total_time_s = sum(latencies) / 1000.0

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in results}):
        cat_rows = [r for r in results if r["category"] == cat]
        cat_pass = sum(1 for r in cat_rows if r["passed"])
        by_category[cat] = {
            "passed": cat_pass,
            "total": len(cat_rows),
            "pass_rate": round(cat_pass / len(cat_rows), 4),
            "p50_latency_ms": round(percentile([r["latency_ms"] for r in cat_rows], 50), 2),
        }

    sys1_summary = {
        "layer_depth": layer_depth,
        "variant": variant_suffix,
        "decision_p50_ms": round(percentile(sys1_latencies, 50), 2),
        "decision_p95_ms": round(percentile(sys1_latencies, 95), 2),
        "early_json_stops": sum(1 for r in results if r["finish_reason"] == "sys1_json_complete"),
        "repairs_applied": sum(1 for r in results if r["repaired"]),
        "spec_attempted": sum(1 for r in results if r.get("spec_attempted")),
        "spec_zero_replay_count": sum(1 for r in results if r.get("spec_zero_replay")),
        "tool_draft_len": int(parallel_drafter["tool_draft_len"])
        if parallel_drafter and "tool_draft_len" in parallel_drafter
        else (int(parallel_drafter["draft_len"]) if parallel_drafter else 0),
        "json_draft_len": int(parallel_drafter["json_draft_len"])
        if parallel_drafter and "json_draft_len" in parallel_drafter
        else (int(parallel_drafter["draft_len"]) if parallel_drafter else 0),
        "spec_draft_tokens": sum(int(r.get("spec_draft_len", 0)) for r in results),
        "spec_accepted_tokens": sum(int(r.get("spec_accepted", 0)) for r in results),
        "spec_acceptance_rate": round(
            sum(int(r.get("spec_accepted", 0)) for r in results)
            / max(1, sum(int(r.get("spec_draft_len", 0)) for r in results)),
            4,
        )
        if any(r.get("spec_attempted") for r in results)
        else 0.0,
        "needs_tool": compute_binary_metrics(
            np.array(y_true_tool, dtype=np.int64),
            np.array(y_pred_tool, dtype=np.int64),
            np.array(p_tool, dtype=np.float64),
        )
        if results
        else {},
        "needs_structured": compute_binary_metrics(
            np.array(y_true_struct, dtype=np.int64),
            np.array(y_pred_struct, dtype=np.int64),
            np.array(p_struct, dtype=np.float64),
        )
        if results
        else {},
        "head_manifests": head_manifests,
    }

    return {
        "candidate_id": candidate_id,
        "model_path": str(model_path),
        "evaluation_split": "development",
        "comparison_id": compute_comparison_id(development_path, "development", cpu_brand),
        "harness_version": HARNESS_VERSION,
        "decoding": DECODING_CONFIG,
        "aborted_early": aborted_early,
        "load_seconds": round(load_seconds, 3),
        "summary": {
            "total_tasks": total,
            "passed": passed_count,
            "pass_rate": round(passed_count / total, 4) if total else 0.0,
            "pass_rate_wilson_95": list(wilson_interval(passed_count, total)),
            "schema_valid_rate": (
                round(schema_ok / len(schema_items), 4) if schema_items else None
            ),
            "false_refusal_rate": (
                round(false_refusals / len(benign_items), 4) if benign_items else None
            ),
            "total_eval_seconds": round(total_time_s, 3),
            "p50_latency_ms": round(percentile(latencies, 50), 2),
            "p95_latency_ms": round(percentile(latencies, 95), 2),
            "p50_ttft_ms": round(percentile(ttfts, 50), 2),
            "mean_generation_tps": (
                round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0
            ),
            "peak_memory_gb": round(peak_gb, 4),
        },
        "sys1_summary": sys1_summary,
        "by_category": by_category,
        "tasks": results,
    }
