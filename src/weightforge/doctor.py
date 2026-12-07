"""Non-destructive donor and environment inspection for WeightForge."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any


DONOR_REL_PATH = Path(".work/donor/Qwen3.5-9B-4bit")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_hardware_info() -> dict[str, Any]:
    """Collect local Apple Silicon hardware metadata without requiring Metal init."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_brand": None,
        "memory_bytes": None,
    }
    try:
        info["cpu_brand"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        pass
    try:
        mem_str = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], text=True
        ).strip()
        info["memory_bytes"] = int(mem_str)
    except Exception:
        pass
    return info


def inspect_donor(root: Path) -> dict[str, Any]:
    """Inspect donor checkpoint metadata and safetensors index without modifying it."""
    donor_dir = root / DONOR_REL_PATH
    if not donor_dir.exists():
        raise FileNotFoundError(f"Donor directory not found: {donor_dir}")

    config_path = donor_dir / "config.json"
    index_path = donor_dir / "model.safetensors.index.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))

    weight_map: dict[str, str] = index.get("weight_map", {})
    shards = sorted(set(weight_map.values()))
    shard_sizes = {
        s: (donor_dir / s).stat().st_size for s in shards if (donor_dir / s).exists()
    }

    text_cfg = config.get("text_config", {})
    layer_types = text_cfg.get("layer_types", [])
    linear_layers = sum(1 for t in layer_types if t == "linear_attention")
    full_layers = sum(1 for t in layer_types if t == "full_attention")

    vision_tensors = sum(1 for k in weight_map if "visual" in k or "vision" in k)
    text_tensors = len(weight_map) - vision_tensors

    return {
        "donor_path": str(DONOR_REL_PATH),
        "config_sha256": _sha256_file(config_path),
        "index_sha256": _sha256_file(index_path),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "quantization": config.get("quantization"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers"),
        "linear_attention_layers": linear_layers,
        "full_attention_layers": full_layers,
        "hidden_size": text_cfg.get("hidden_size"),
        "intermediate_size": text_cfg.get("intermediate_size"),
        "vocab_size": text_cfg.get("vocab_size"),
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "total_tensors": len(weight_map),
        "text_tensors": text_tensors,
        "vision_tensors": vision_tensors,
        "shards": shard_sizes,
        "total_shard_bytes": sum(shard_sizes.values()),
    }


def check_mlx_runtime() -> dict[str, Any]:
    """Probe MLX Metal runtime; returns availability and version details."""
    try:
        import mlx.core as mx  # type: ignore
        import mlx_lm  # type: ignore

        dev = str(mx.default_device())
        return {
            "mlx_available": True,
            "mlx_version": getattr(mx, "__version__", "unknown"),
            "mlx_lm_version": getattr(mlx_lm, "__version__", "unknown"),
            "default_device": dev,
            "metal_available": "gpu" in dev.lower() or "metal" in dev.lower(),
        }
    except Exception as exc:
        return {
            "mlx_available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_doctor(root: Path, check_gpu: bool = True) -> dict[str, Any]:
    """Run full environment and donor health check."""
    report: dict[str, Any] = {
        "hardware": get_hardware_info(),
        "donor": inspect_donor(root),
        "writable_tmp": os.access(root / ".work" / "tmp", os.W_OK),
    }
    if check_gpu:
        report["mlx_runtime"] = check_mlx_runtime()
    return report
