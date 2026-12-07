"""Executable weight-program primitives and provenance manifests for WeightForge.

All transforms operate on real NumPy/safetensors weight arrays, emit deterministic
weight-delta manifests with SHA-256 digests, and support matched random controls.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_ridge_head(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    l2_reg: float = 10.0,
    class_weight: str | None = "balanced",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a linear classification head (W, b) via closed-form ridge regression.

    Args:
        features: [N, D] float32/float64 array of prefill hidden states.
        labels: [N] integer class indices in [0, num_classes).
        num_classes: Number of target classes.
        l2_reg: L2 regularization strength (ridge penalty on W, unpenalized bias).
        class_weight: Optional 'balanced' inverse-frequency sample weighting.

    Returns:
        W: [D, num_classes] float32 weight matrix.
        b: [num_classes] float32 bias vector.
    """
    x = np.asarray(features, dtype=np.float64)
    n, d = x.shape
    y = np.zeros((n, num_classes), dtype=np.float64)
    for i, cls in enumerate(labels):
        y[i, int(cls)] = 1.0

    if class_weight == "balanced":
        counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        cls_w = n / (num_classes * counts)
        sw = cls_w[labels.astype(np.int64)]
        sw = sw / np.sum(sw)
    else:
        sw = np.full(n, 1.0 / max(1, n), dtype=np.float64)

    x_mean = np.sum(x * sw[:, None], axis=0, keepdims=True)
    y_mean = np.sum(y * sw[:, None], axis=0, keepdims=True)
    sqrt_w = np.sqrt(sw * n)[:, None]
    xc = (x - x_mean) * sqrt_w
    yc = (y - y_mean) * sqrt_w

    # Dual ridge (Woodbury) when N < D for numerical stability and speed:
    # W = Xc^T (Xc Xc^T + lambda I_N)^{-1} Yc
    if n < d:
        gram = xc @ xc.T + l2_reg * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(gram, yc)
        w = xc.T @ dual
    else:
        cov = xc.T @ xc + l2_reg * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(cov, xc.T @ yc)

    b = (y_mean - x_mean @ w).ravel()
    return w.astype(np.float32), b.astype(np.float32)


def svd_low_rank_program(w: np.ndarray, rank: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Executable weight program: truncated SVD low-rank projection of a weight matrix."""
    w64 = np.asarray(w, dtype=np.float64)
    u, s, vt = np.linalg.svd(w64, full_matrices=False)
    r = max(1, min(int(rank), len(s)))
    w_lr = (u[:, :r] * s[:r]) @ vt[:r, :]
    total_energy = float(np.sum(s**2)) + 1e-12
    retained_energy = float(np.sum(s[:r] ** 2)) / total_energy
    meta = {
        "op": "svd_low_rank",
        "rank": r,
        "full_rank": int(len(s)),
        "retained_energy_ratio": round(retained_energy, 6),
        "frobenius_norm": round(float(np.linalg.norm(w_lr)), 6),
    }
    return w_lr.astype(np.float32), meta


def magnitude_prune_program(
    w: np.ndarray, keep_ratio: float = 0.25, rescale: bool = True
) -> tuple[np.ndarray, dict[str, Any]]:
    """Executable weight program: unstructured magnitude pruning with optional norm rescale."""
    w64 = np.asarray(w, dtype=np.float64)
    flat = np.abs(w64).ravel()
    k = max(1, min(flat.size, int(round(flat.size * keep_ratio))))
    if k < flat.size:
        thresh = np.partition(flat, flat.size - k)[flat.size - k]
        mask = np.abs(w64) >= thresh
        # Tie-break if exact threshold duplicates exceed k
        w_pruned = np.where(mask, w64, 0.0)
    else:
        w_pruned = w64.copy()

    orig_norm = float(np.linalg.norm(w64))
    pruned_norm = float(np.linalg.norm(w_pruned))
    scale = (orig_norm / pruned_norm) if (rescale and pruned_norm > 1e-12) else 1.0
    w_out = w_pruned * scale
    nnz = int(np.count_nonzero(w_out))
    meta = {
        "op": "magnitude_prune",
        "keep_ratio_target": float(keep_ratio),
        "actual_density": round(nnz / max(1, w_out.size), 6),
        "nnz": nnz,
        "total_params": int(w_out.size),
        "rescale_factor": round(scale, 6),
        "frobenius_norm": round(float(np.linalg.norm(w_out)), 6),
    }
    return w_out.astype(np.float32), meta


def matched_random_head_like(
    w: np.ndarray, b: np.ndarray, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Create a matched random control head with identical shape and Frobenius norm."""
    rng = np.random.default_rng(seed)
    w_rand = rng.standard_normal(w.shape, dtype=np.float64)
    target_norm = float(np.linalg.norm(w.astype(np.float64)))
    rand_norm = float(np.linalg.norm(w_rand))
    if rand_norm > 1e-12 and target_norm > 0.0:
        w_rand = w_rand * (target_norm / rand_norm)
    b_rand = np.zeros_like(b, dtype=np.float32) + float(np.mean(b))
    meta = {
        "op": "matched_random_control",
        "seed": seed,
        "frobenius_norm": round(float(np.linalg.norm(w_rand)), 6),
    }
    return w_rand.astype(np.float32), b_rand, meta


@dataclass
class HeadArtifacts:
    """Saved safetensors weights and provenance manifest for a compiled head."""

    weights_path: Path
    manifest_path: Path
    manifest: dict[str, Any]


def save_head_with_manifest(
    out_dir: Path,
    candidate_id: str,
    tensors: dict[str, np.ndarray],
    program_steps: list[dict[str, Any]],
    donor_ref: str,
    calibration_source: str,
    extra_meta: dict[str, Any] | None = None,
) -> HeadArtifacts:
    """Persist tensors as safetensors and write a provenance/weight-delta manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / f"{candidate_id}.safetensors"
    manifest_path = out_dir / f"{candidate_id}_manifest.json"

    clean_tensors = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()}
    save_file(clean_tensors, str(weights_path))
    weights_sha256 = sha256_file(weights_path)

    tensor_stats = {
        k: {
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "numel": int(v.size),
            "nnz": int(np.count_nonzero(v)),
            "frobenius_norm": round(float(np.linalg.norm(v.astype(np.float64))), 6),
        }
        for k, v in clean_tensors.items()
    }

    manifest: dict[str, Any] = {
        "candidate_id": candidate_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "donor_checkpoint": donor_ref,
        "calibration_source": calibration_source,
        "weights_file": str(weights_path),
        "weights_sha256": weights_sha256,
        "program_steps": program_steps,
        "tensors": tensor_stats,
    }
    if extra_meta:
        manifest["metadata"] = extra_meta

    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)

    return HeadArtifacts(
        weights_path=weights_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def load_head_tensors(weights_path: Path) -> dict[str, np.ndarray]:
    """Load compiled head tensors from safetensors."""
    return load_file(str(weights_path))
