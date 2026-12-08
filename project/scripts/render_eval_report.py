"""Turn eval_model.py JSON reports into a Markdown comparison and a Pareto summary.

Numbers are printed with a round-trip format. This command does not write
competition/submission.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COLUMNS = (
    "checkpoint",
    "seed",
    "exact_parameter",
    "multi_hop",
    "citation_precision",
    "abstention_accuracy",
    "total_tokens",
    "tool_calls",
    "malformed_calls",
    "wall_time_s",
    "quality",
)


def format_number(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, ".16g")
    return str(value)


def _quality(report: dict) -> object:
    block = report.get("quality_versus_cost")
    if not isinstance(block, dict) or "quality" not in block:
        return None
    return block.get("quality")


def _tokens(report: dict) -> object:
    block = report.get("quality_versus_cost")
    if isinstance(block, dict) and "total_tokens" in block:
        return block.get("total_tokens")
    return report.get("total_tokens")


def load_reports(paths: list[Path]) -> list[dict]:
    reports = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            reports.append(payload)
        elif isinstance(payload, list) and all(
            isinstance(item, dict) and isinstance(item.get("report"), dict) and "model" in item for item in payload
        ):
            reports.extend({**item["report"], "label": item["model"]} for item in payload)
        else:
            raise ValueError(f"{path} does not contain evaluation reports")
    return reports


def cell(report: dict, column: str) -> str:
    if column == "quality":
        return format_number(_quality(report))
    if column not in report:
        return ""
    return format_number(report[column])


def pareto_frontier(reports: list[dict]) -> tuple[list[dict], list[str]]:
    """A point is kept when no other has quality at least as high and tokens no higher, one of them strict."""
    usable: list[dict] = []
    skipped: list[str] = []
    for report in reports:
        quality = _quality(report)
        tokens = _tokens(report)
        if quality is None or tokens is None:
            skipped.append(str(report.get("checkpoint") or "unknown"))
            continue
        usable.append(report)
    frontier = []
    for report in usable:
        quality = float(_quality(report))  # type: ignore[arg-type]
        tokens = float(_tokens(report))  # type: ignore[arg-type]
        dominated = False
        for other in usable:
            if other is report:
                continue
            other_quality = float(_quality(other))  # type: ignore[arg-type]
            other_tokens = float(_tokens(other))  # type: ignore[arg-type]
            if other_quality >= quality and other_tokens <= tokens and (
                other_quality > quality or other_tokens < tokens
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(report)
    return frontier, skipped


def render(reports: list[dict]) -> str:
    if reports and all("metrics" in report for report in reports):
        metrics = (
            "exact_parameter", "multi_hop", "abstention_accuracy", "citation_precision", "troubleshooting"
        )
        columns = ("Model", "Seed", *metrics, "Generated tokens", "Tool calls", "Malformed calls")
        lines = [
            "## Eval comparison",
            "",
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        for report in reports:
            cells = [str(report.get("label", report["checkpoint"])), str(report["seed"])]
            for key in metrics:
                point = report["metrics"][key]
                score = "—" if point["value"] is None else str(point["value"])
                cells.append(f"{score} (n={point['denominator']})")
            cells.extend(str(report[k]) for k in ("total_tokens", "tool_calls", "malformed_calls"))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"
    header = "| " + " | ".join(COLUMNS) + " |"
    rule = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    rows = ["| " + " | ".join(cell(report, column) for column in COLUMNS) + " |" for report in reports]
    frontier, skipped = pareto_frontier(reports)
    lines = [
        "## Eval comparison",
        "",
        header,
        rule,
        *rows,
        "",
        "## Pareto summary",
        "",
        "A checkpoint is on the frontier when no other loaded report has quality greater than or equal to it and total tokens less than or equal to it, with at least one of those inequalities strict. Quality is `quality_versus_cost.quality`.",
        "",
    ]
    if frontier:
        for report in frontier:
            lines.append(
                f"- `{report.get('checkpoint')}` seed {format_number(report.get('seed'))}: "
                f"quality {format_number(_quality(report))}, total tokens {format_number(_tokens(report))}"
            )
    else:
        lines.append("No report has both a quality and a token total.")
    lines.append("")
    if skipped:
        names = ", ".join(f"`{name}`" for name in skipped)
        lines.append(f"Left out of the frontier because quality is null or missing: {names}.")
        lines.append("")
    lines.append("These figures are not written into competition/submission.yaml.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render eval JSON reports as Markdown.")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args(argv)
    missing = [str(path) for path in args.reports if not path.is_file()]
    if missing:
        print(f"missing report: {', '.join(missing)}", file=sys.stderr)
        return 1
    sys.stdout.write(render(load_reports(args.reports)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
