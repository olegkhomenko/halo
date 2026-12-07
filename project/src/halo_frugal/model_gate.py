"""Reliability and headroom selection for the two instruct checkpoints."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from halo_frugal.verify import is_near_duplicate

ACCURACY_HEADROOM_CEILING = 0.90
ABSTENTION_HEADROOM_CEILING = 0.90
MIN_TOOL_CALLS_FOR_CUT = 2.0
MIN_TOKENS_FOR_CUT = 100.0
CANDIDATE_MODELS = ("Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B")
GATE_SITE_QUOTAS = (
    {"exact_parameter": 4, "multi_hop": 3, "troubleshooting": 3, "abstention": 1},
    {"exact_parameter": 3, "multi_hop": 3, "troubleshooting": 2, "abstention": 1},
)
SMOKE_CONFIG = {
    "Qwen/Qwen3-4B": "project/configs/smoke-qwen3-4b.yaml",
    "Qwen/Qwen3-4B-Instruct-2507": "project/configs/smoke-qwen3-4b.yaml",
    "Qwen/Qwen3.5-4B": "project/configs/smoke-qwen3.5-4b.yaml",
}


def quota_plan(slots: tuple) -> list[tuple[Any, dict[str, int]]]:
    """Split the 20-row sample across the gate sites. The sums are 7, 6, 5, and 2."""
    if len(slots) != len(GATE_SITE_QUOTAS):
        raise ValueError(
            f"the model gate plans {len(GATE_SITE_QUOTAS)} test sites, got {len(slots)}"
        )
    plan = []
    for slot, quotas in zip(slots, GATE_SITE_QUOTAS, strict=True):
        plan.append((slot, dict(quotas)))
    totals: dict[str, int] = {}
    for _slot, quotas in plan:
        for name, count in quotas.items():
            totals[name] = totals.get(name, 0) + count
    expected = {"exact_parameter": 7, "multi_hop": 6, "troubleshooting": 5, "abstention": 2}
    if totals != expected:
        raise ValueError(f"gate quota plan sums to {totals}, expected {expected}")
    return plan


def view_for_selector(report: dict[str, Any]) -> dict[str, Any]:
    """Turn one eval primary block into the means the headroom check compares."""
    points = report.get("per_task") or []
    count = len(points) or 1
    stored_calls = report.get("total_calls")
    if stored_calls is None:
        stored_calls = report.get("tool_calls") or 0
    total_calls = int(stored_calls)
    malformed = int(report.get("malformed_calls") or 0)
    parsed = report.get("parsed_calls")
    if parsed is None:
        parsed = total_calls - malformed
    quality = (report.get("quality_versus_cost") or {}).get("quality")
    if quality is None:
        quality = report.get("quality") or 0.0
    accuracy = report.get("exact_parameter")
    if accuracy is None:
        accuracy = report.get("accuracy") or 0.0
    abstention = report.get("abstention_accuracy")
    if abstention is None:
        abstention = 0.0
    model = report.get("model") or report.get("checkpoint")
    return {
        "model": model,
        "quality": float(quality),
        "accuracy": float(accuracy),
        "abstention_accuracy": float(abstention),
        "tool_calls": float(report["tool_calls"]) / count,
        "total_tokens": float(report["total_tokens"]) / count,
        "malformed_calls": malformed,
        "parsed_calls": int(parsed),
        "total_calls": total_calls,
    }


def is_reliable(report: dict[str, Any]) -> bool:
    total = int(report.get("total_calls") or 0)
    malformed = int(report.get("malformed_calls") or 0)
    return total > 0 and malformed == 0


def has_headroom(report: dict[str, Any]) -> bool:
    """Accuracy and abstention can still rise, and a 40–60% cost cut is a real target."""
    return (
        float(report["accuracy"]) < ACCURACY_HEADROOM_CEILING
        and float(report["abstention_accuracy"]) < ABSTENTION_HEADROOM_CEILING
        and float(report["tool_calls"]) >= MIN_TOOL_CALLS_FOR_CUT
        and float(report["total_tokens"]) >= MIN_TOKENS_FOR_CUT
    )


def choose(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick the reliable candidate with headroom. A higher raw score does not win by itself."""
    annotated = []
    for report in reports:
        reliable = is_reliable(report)
        headroom = has_headroom(report)
        total = int(report.get("total_calls") or 0)
        parsed = int(report.get("parsed_calls") or 0)
        annotated.append(
            {
                **report,
                "reliable": reliable,
                "headroom": headroom,
                "parse_rate": (parsed / total) if total else 0.0,
            }
        )
    pool = [item for item in annotated if item["reliable"] and item["headroom"]]
    pool.sort(key=lambda item: (-item["parse_rate"], -float(item["tool_calls"]), item["model"]))
    winner = pool[0]["model"] if pool else None
    reason = None
    if winner is None:
        reason = "neither candidate has clean tool calls and headroom"
    return {
        "candidates": annotated,
        "winner": winner,
        "locked": False,
        "model": None,
        "reason": reason,
    }


def judge_smoke_log(text: str) -> dict[str, Any]:
    """A Hopper load-time warning is not a failure. An error, OOM, or no step is."""
    lowered = text.lower()
    if "out of memory" in lowered:
        return {"passed": False, "reason": "out of memory"}
    errors = []
    for line in text.splitlines():
        if "warning" in line.lower():
            continue
        if re.search(r"\b(error|exception|traceback)\b", line, re.IGNORECASE):
            errors.append(line.strip())
    if errors:
        return {"passed": False, "reason": errors[0]}
    completed = re.search(r"global_step[^\d]*[1-9]", text) or re.search(
        r"\bstep\s+[1-9]\d*\b", text, re.IGNORECASE
    )
    if completed or "'loss'" in lowered or '"loss"' in lowered:
        return {"passed": True, "reason": "completed step"}
    return {"passed": False, "reason": "no completed step"}


def apply_smoke(decision: dict[str, Any], smoke: dict[str, Any] | None) -> dict[str, Any]:
    """A missing or failed smoke leaves the Hub id unlocked."""
    result = dict(decision)
    result["model"] = None
    result["locked"] = False
    if not result.get("winner"):
        result["smoke"] = smoke
        return result
    verdict = smoke or {"passed": False, "reason": "no completed step"}
    result["smoke"] = verdict
    result["smoke_config"] = SMOKE_CONFIG.get(result["winner"])
    if verdict.get("passed"):
        result["locked"] = True
        result["model"] = result["winner"]
        result["reason"] = "smoke passed; the submission model line stays unchanged until a later commit"
        return result
    result["reason"] = str(verdict.get("reason") or "smoke did not pass")
    return result


def question_overlaps(sample: list[dict[str, Any]], existing: list[dict[str, Any]]) -> list[dict[str, str]]:
    hits = []
    protected = [row for row in existing if row.get("split") in ("train", "val")]
    for row in sample:
        for other in protected:
            if is_near_duplicate(row["question"], other["question"]):
                hits.append(
                    {
                        "sample_id": row["id"],
                        "other_id": other["id"],
                        "other_split": other["split"],
                    }
                )
                break
    return hits


def refuse_overlap(sample: list[dict[str, Any]], existing: list[dict[str, Any]]) -> dict[str, Any] | None:
    hits = question_overlaps(sample, existing)
    if not hits:
        return None
    return {
        "candidates": [],
        "winner": None,
        "locked": False,
        "model": None,
        "reason": "question overlap with train or val",
        "overlaps": hits,
        "smoke": None,
    }


def write_decision(path: Path, decision: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
