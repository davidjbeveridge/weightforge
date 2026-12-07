"""Headless reproducibility and evidence-registry validator for WeightForge.

Validates experiment manifests, candidate lineage manifests, claims registry,
frozen candidate SHA-256 weight checksums, and benchmark split disjointness
without importing mlx.core or touching Metal GPU resources.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_benchmarks(root: Path) -> dict[str, Any]:
    """Verify all benchmark JSONL splits exist, parse cleanly, and are disjoint."""
    split_names = [
        "calibration_v1.jsonl",
        "development_v1.jsonl",
        "calibration_v2.jsonl",
        "development_v2.jsonl",
        "heldout_v1.jsonl",
    ]
    seen_ids: dict[str, str] = {}
    seen_prompts: dict[str, str] = {}
    counts: dict[str, int] = {}
    errors: list[str] = []

    for name in split_names:
        p = root / "benchmarks" / name
        if not p.exists():
            errors.append(f"Missing benchmark split: {p}")
            continue
        rows = 0
        for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON in {name}:{line_no}: {exc}")
                continue
            rows += 1
            tid = str(rec.get("id", ""))
            prompt = str(rec.get("prompt", ""))
            if not tid or not prompt:
                errors.append(f"Missing id/prompt in {name}:{line_no}")
                continue
            if tid in seen_ids:
                errors.append(f"Duplicate task id {tid!r} in {name} and {seen_ids[tid]}")
            else:
                seen_ids[tid] = name
            if prompt in seen_prompts:
                errors.append(f"Duplicate prompt in {name} and {seen_prompts[prompt]}")
            else:
                seen_prompts[prompt] = name
        counts[name] = rows
        if rows == 0:
            errors.append(f"Empty benchmark split: {name}")

    return {"ok": not errors, "counts": counts, "errors": errors}


def validate_experiments(root: Path) -> dict[str, Any]:
    """Verify EXP-000..EXP-013 manifests and candidate lineage manifests."""
    exp_dir = root / "research" / "experiments"
    errors: list[str] = []
    exp_files = sorted(exp_dir.glob("EXP-*.json"))
    if not exp_files:
        errors.append("No EXP-*.json manifests found")

    for p in exp_files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {p.name}: {exc}")
            continue
        for req in ("id", "status", "artifacts"):
            if req not in data:
                errors.append(f"Missing {req!r} in {p.name}")
        for art in data.get("artifacts", []):
            if not (root / art).exists():
                errors.append(f"Missing artifact {art!r} referenced by {p.name}")

    cand_files = sorted(exp_dir.glob("manifest_*.json"))
    if not cand_files:
        errors.append("No manifest_*.json candidate lineage files found")
    for p in cand_files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {p.name}: {exc}")
            continue
        for req in ("checkpoint_id", "candidate_id", "parent", "transformation", "status"):
            if req not in data:
                errors.append(f"Missing {req!r} in {p.name}")

    return {
        "ok": not errors,
        "num_experiments": len(exp_files),
        "num_candidates": len(cand_files),
        "errors": errors,
    }


def validate_claims(root: Path) -> dict[str, Any]:
    """Verify claims_registry.json schema and non-empty existing evidence paths."""
    reg_path = root / "research" / "evidence" / "claims_registry.json"
    errors: list[str] = []
    if not reg_path.exists():
        return {"ok": False, "num_claims": 0, "errors": ["Missing claims_registry.json"]}

    data = json.loads(reg_path.read_text(encoding="utf-8"))
    claims = data.get("claims", [])
    if not claims:
        errors.append("No claims found in claims_registry.json")
    for c in claims:
        cid = c.get("id", "<unknown>")
        ev = c.get("evidence", [])
        if not ev:
            errors.append(f"Claim {cid} has empty evidence list")
            continue
        for rel in ev:
            if not (root / rel).exists():
                errors.append(f"Claim {cid} references missing evidence {rel!r}")

    return {
        "ok": not errors,
        "registry_status": data.get("status"),
        "num_claims": len(claims),
        "errors": errors,
    }


def validate_frozen_weights(root: Path, weights_rel: str = ".work/candidates/exp010_v2") -> dict[str, Any]:
    """Verify SHA-256 checksums for all frozen candidate weight manifests."""
    weights_dir = root / weights_rel
    errors: list[str] = []
    checked = 0
    if not weights_dir.exists():
        return {"ok": False, "checked": 0, "errors": [f"Missing frozen weights dir: {weights_rel}"]}

    for manifest_path in sorted(weights_dir.rglob("*_manifest.json")):
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sha = data.get("weights_sha256")
        weights_file = manifest_path.with_name(manifest_path.name.replace("_manifest.json", ".safetensors"))
        if not weights_file.exists():
            errors.append(f"Missing weights file for {manifest_path.name}")
            continue
        if not expected_sha:
            errors.append(f"Missing weights_sha256 in {manifest_path.name}")
            continue
        actual_sha = sha256_file(weights_file)
        if actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch for {weights_file.name}: expected {expected_sha}, got {actual_sha}")
        checked += 1

    if checked == 0:
        errors.append(f"No weight manifests found in {weights_rel}")
    return {"ok": not errors, "checked": checked, "errors": errors}


def run_all_checks(root: Path) -> dict[str, Any]:
    """Run all headless reproducibility and evidence validation checks."""
    benchmarks = validate_benchmarks(root)
    experiments = validate_experiments(root)
    claims = validate_claims(root)
    frozen_weights = validate_frozen_weights(root)
    ok = benchmarks["ok"] and experiments["ok"] and claims["ok"] and frozen_weights["ok"]
    return {
        "ok": ok,
        "benchmarks": benchmarks,
        "experiments": experiments,
        "claims": claims,
        "frozen_weights": frozen_weights,
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    report = run_all_checks(root)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
