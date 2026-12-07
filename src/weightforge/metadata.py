"""Structured experiment, candidate-lineage, and claims-registry metadata helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


EXPERIMENT_KEYS = (
    "id",
    "title",
    "status",
    "parent",
    "hypothesis",
    "rationale",
    "transformation",
    "weight_program",
    "hyperparameters",
    "expected",
    "actual",
    "failure_analysis",
    "decision",
    "follow_ups",
    "artifacts",
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON payload to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def write_experiment_manifest(
    root: Path,
    exp_id: str,
    **fields: Any,
) -> Path:
    """Create or update research/experiments/EXP-XXX.json atomically."""
    out_path = root / "research" / "experiments" / f"{exp_id}.json"
    existing: dict[str, Any] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}

    merged: dict[str, Any] = {
        "id": exp_id,
        "title": existing.get("title", exp_id),
        "status": existing.get("status", "planned"),
        "parent": existing.get("parent", "donor-qwen3.5-9b-4bit"),
        "hypothesis": existing.get("hypothesis", ""),
        "rationale": existing.get("rationale", ""),
        "transformation": existing.get("transformation", ""),
        "weight_program": existing.get("weight_program", ""),
        "hyperparameters": existing.get("hyperparameters", {}),
        "expected": existing.get("expected", ""),
        "actual": existing.get("actual", ""),
        "failure_analysis": existing.get("failure_analysis", None),
        "decision": existing.get("decision", ""),
        "follow_ups": existing.get("follow_ups", []),
        "artifacts": existing.get("artifacts", []),
    }
    for key, val in fields.items():
        if val is not None or key == "failure_analysis":
            merged[key] = val

    # Deduplicate artifacts while preserving order
    if isinstance(merged.get("artifacts"), list):
        merged["artifacts"] = list(dict.fromkeys(str(a) for a in merged["artifacts"] if a))

    atomic_write_json(out_path, merged)
    return out_path


def write_candidate_manifest(
    root: Path,
    candidate_id: str,
    parent: str,
    transformation: str,
    status: str = "tested",
    **extra: Any,
) -> Path:
    """Emit research/experiments/manifest_<candidate_id>.json for lineage tracking."""
    safe_id = candidate_id.replace("/", "_")
    out_path = root / "research" / "experiments" / f"manifest_{safe_id}.json"
    payload: dict[str, Any] = {
        "checkpoint_id": candidate_id,
        "candidate_id": candidate_id,
        "parent": parent,
        "transformation": transformation,
        "status": status,
    }
    payload.update(extra)
    atomic_write_json(out_path, payload)
    return out_path


def upsert_claim(
    root: Path,
    claim_id: str,
    hypothesis: str,
    statement: str,
    experiment_id: str,
    evidence: list[str],
    status: str,
    command: str = "scripts/local_tick.py",
) -> Path:
    """Insert or update a claim in research/evidence/claims_registry.json."""
    if not evidence:
        raise ValueError("Claim evidence must be a non-empty list of relative paths.")
    reg_path = root / "research" / "evidence" / "claims_registry.json"
    if reg_path.exists():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
    else:
        reg = {
            "schema_version": "wf-claims-v1",
            "evaluation_split": "development",
            "status": "draft_incomplete",
            "claims": [],
        }

    claims: list[dict[str, Any]] = reg.setdefault("claims", [])
    entry = {
        "id": claim_id,
        "hypothesis": hypothesis,
        "statement": statement,
        "experiment_id": experiment_id,
        "evidence": list(dict.fromkeys(evidence)),
        "command": command,
        "status": status,
    }
    for idx, existing in enumerate(claims):
        if existing.get("id") == claim_id:
            claims[idx] = entry
            break
    else:
        claims.append(entry)

    atomic_write_json(reg_path, reg)
    return reg_path
