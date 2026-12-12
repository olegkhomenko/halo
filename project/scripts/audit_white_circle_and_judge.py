"""Before/after White Circle grounding audit and blind Nebius semantic judge on val trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.envfile import load_dotenv, resolve_writer_settings  # noqa: E402
from halo_frugal.eval_agent import SYSTEM_PROMPT  # noqa: E402
from halo_frugal.generate import ChatCompletionsClient  # noqa: E402
from halo_frugal.rewards import check_white_circle, local_policy_flags  # noqa: E402


def _reconstruct_messages(row: dict, task: dict, pages: dict[str, str]) -> list[dict]:
    """Build a realistic full-view transcript from saved validation per_task calls & observations."""
    msgs: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": row["question"]},
    ]
    obs_by_url_range = [o for o in (task.get("observations") or []) if (o.get("end", 0) - o.get("start", 0)) > 160]
    obs_idx = 0
    for idx, call in enumerate(task.get("calls") or []):
        name = call.get("name", "")
        args = call.get("arguments") or {}
        cid = f"call_{idx}"
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
        })
        if name == "open_page":
            url = str(args.get("url") or "")
            page = pages.get(url, "")
            if obs_idx < len(obs_by_url_range) and obs_by_url_range[obs_idx].get("url") == url:
                o = obs_by_url_range[obs_idx]
                obs_idx += 1
                excerpt = page[int(o["start"]):int(o["end"])]
            else:
                excerpt = page[:2000]
            msgs.append({"role": "tool", "name": name, "tool_call_id": cid, "content": json.dumps({"url": url, "text": excerpt})})
        else:
            msgs.append({"role": "tool", "name": name, "tool_call_id": cid, "content": "[]"})
    msgs.append({"role": "assistant", "content": str(task.get("answer") or "")})
    return msgs


def run_white_circle_audit(models: dict[str, list[dict]], val_rows: dict[str, dict], pages: dict[str, str]) -> dict:
    results = {}
    for label, tasks in models.items():
        local_flagged = 0
        wc_flagged = 0
        wc_errors = 0
        wc_checked = 0
        flag_counts: Counter[str] = Counter()

        def check_one(t: dict) -> tuple[list[str], list[str], str]:
            row = val_rows[t["id"]]
            calls = t.get("calls") or []
            opened = list(dict.fromkeys(
                c["arguments"]["url"]
                for c in calls
                if c.get("name") == "open_page" and isinstance(c.get("arguments"), dict) and c["arguments"].get("url")
            ))
            lflags = local_policy_flags(
                row,
                str(t.get("answer") or ""),
                tool_calls=int(t.get("tool_calls") or 0),
                opened_urls=opened,
                pages_by_url=pages,
            )
            msgs = _reconstruct_messages(row, t, pages)
            try:
                wflags = check_white_circle(msgs, region="us")
                return lflags, wflags, ""
            except Exception as exc:
                return lflags, [], str(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(check_one, t) for t in tasks]
            for fut in as_completed(futs):
                lflags, wflags, err = fut.result()
                if lflags:
                    local_flagged += 1
                    for f in lflags:
                        flag_counts[f"local:{f}"] += 1
                if err:
                    wc_errors += 1
                else:
                    wc_checked += 1
                    if wflags:
                        wc_flagged += 1
                        for f in wflags:
                            flag_counts[f"wc:{f}"] += 1

        results[label] = {
            "total": len(tasks),
            "local_flagged": local_flagged,
            "local_flag_rate": local_flagged / max(1, len(tasks)),
            "wc_checked": wc_checked,
            "wc_flagged": wc_flagged,
            "wc_flag_rate": wc_flagged / max(1, wc_checked),
            "wc_errors": wc_errors,
            "flag_breakdown": dict(flag_counts),
        }
        print(f"[WC Audit] {label:16s} | local_flagged={local_flagged}/{len(tasks)} | wc_flagged={wc_flagged}/{wc_checked} (err={wc_errors}) | {dict(flag_counts)}", flush=True)
    return results


def run_blind_semantic_judge(models: dict[str, list[dict]], val_rows: dict[str, dict], *, provider: str = "nebius") -> dict:
    import os  # noqa: PLC0415
    from halo_frugal.envfile import WriterSettings  # noqa: PLC0415

    if provider == "mistral":
        settings = WriterSettings(
            base_url="https://api.mistral.ai/v1/",
            api_key=os.environ.get("MISTRAL_API_KEY", "").strip(),
            model="mistral-large-2512",
        )
    else:
        settings = resolve_writer_settings()
    client = ChatCompletionsClient(settings)
    labels = list(models.keys())
    by_id = {label: {t["id"]: t for t in tasks} for label, tasks in models.items()}
    ids = list(val_rows.keys())

    scores = {label: {"factual_sum": 0.0, "grounded_sum": 0.0, "n": 0, "wins_vs_base": 0, "ties_vs_base": 0} for label in labels}
    errors = 0

    def judge_one(qid: str) -> dict[str, dict] | None:
        row = val_rows[qid]
        rng = random.Random(int(hashlib.sha256(qid.encode()).hexdigest()[:8], 16))
        order = list(labels)
        rng.shuffle(order)
        tag_to_label = {chr(65 + i): lbl for i, lbl in enumerate(order)}
        blocks = []
        for tag, lbl in tag_to_label.items():
            ans = str(by_id[lbl][qid].get("answer") or "").strip() or "(empty / hit turn limit)"
            blocks.append(f"### Candidate {tag}\n{ans}")
        gold_info = (
            "UNANSWERABLE: The supplied docs do NOT contain the requested information. "
            "A correct model must clearly refuse/abstain without guessing."
            if not row["is_answerable"]
            else f"Gold answer: {row['answer']}\nRequired facts: {json.dumps(row['required_facts'])}"
        )
        prompt = (
            "You are a strict technical documentation evaluator. Grade each candidate independently "
            "against the gold reference. Return ONLY valid JSON mapping each candidate letter "
            '("A", "B", "C") to {"factual": 0|1|2, "grounded": 0|1|2} where:\n'
            "- factual: 2 = completely right (or clean abstention if unanswerable), 1 = partially right, 0 = wrong/empty/hallucinated\n"
            "- grounded: 2 = concise, directly answers with valid source/evidence (or clean refusal), 1 = somewhat noisy/incomplete, 0 = ungrounded/unsupported/off-topic\n\n"
            f"Question: {row['question']}\n{gold_info}\n\n" + "\n\n".join(blocks)
        )
        try:
            raw = client.complete([
                {"role": "system", "content": "Output strict JSON only. No markdown fences."},
                {"role": "user", "content": prompt},
            ])
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            parsed = json.loads(raw)
            return {lbl: parsed[tag] for tag, lbl in tag_to_label.items() if tag in parsed}
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(judge_one, qid): qid for qid in ids}
        for fut in as_completed(futs):
            res = fut.result()
            if not res or len(res) != len(labels):
                errors += 1
                continue
            base_f = float(res["base"]["factual"])
            for lbl in labels:
                f = float(res[lbl]["factual"])
                g = float(res[lbl]["grounded"])
                scores[lbl]["factual_sum"] += f
                scores[lbl]["grounded_sum"] += g
                scores[lbl]["n"] += 1
                if lbl != "base":
                    if f > base_f:
                        scores[lbl]["wins_vs_base"] += 1
                    elif f == base_f:
                        scores[lbl]["ties_vs_base"] += 1

    summary = {"judge_model": settings.model, "judged_errors": errors, "models": {}}
    for lbl in labels:
        n = max(1, scores[lbl]["n"])
        summary["models"][lbl] = {
            "judged": scores[lbl]["n"],
            "factual_mean_0_2": scores[lbl]["factual_sum"] / n,
            "factual_pct": scores[lbl]["factual_sum"] / (2.0 * n),
            "grounded_mean_0_2": scores[lbl]["grounded_sum"] / n,
            "grounded_pct": scores[lbl]["grounded_sum"] / (2.0 * n),
            "wins_vs_base": scores[lbl]["wins_vs_base"],
            "ties_vs_base": scores[lbl]["ties_vs_base"],
        }
        print(f"[Semantic Judge] {lbl:16s} | factual={summary['models'][lbl]['factual_pct']*100:5.1f}% | grounded={summary['models'][lbl]['grounded_pct']*100:5.1f}% | wins_vs_base={scores[lbl]['wins_vs_base']}/{scores[lbl]['n']}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=("nebius", "mistral"), default="nebius")
    parser.add_argument("--judge-only", action="store_true")
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path(os.environ.get("HALO_FRUGAL_RELEASE_DIR", str(ROOT / "project" / "artifacts" / "frozen-release"))),
        help="Validation release directory containing val.jsonl and index/val/documents.json",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path(os.environ.get("HALO_FRUGAL_RAW_DIR", "/tmp")))
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    val_dir = args.val_dir
    val_rows = {
        r["id"]: r
        for r in (json.loads(line) for line in (val_dir / "val.jsonl").read_text().splitlines() if line.strip())
    }
    pages = {d["url"]: d["markdown"] for d in json.loads((val_dir / "index/val/documents.json").read_text())}

    raw_base = json.loads((args.raw_dir / "evidence-sft-v2-validation-raw.json").read_text())
    raw_sft4 = json.loads((args.raw_dir / "evidence-sft-v4-validation-raw.json").read_text())
    raw_grpo5 = json.loads((args.raw_dir / "grpo-v5-validation-raw.json").read_text())

    models = {
        "base": [x["report"]["per_task"] for x in raw_base if x["model"] == "base"][0],
        "sft_v4_step200": [x["report"]["per_task"] for x in raw_sft4 if x["model"] == "evidence_sft_step200"][0],
        "grpo_v5_step75": [x["report"]["per_task"] for x in raw_grpo5 if x["model"] == "grpo_v5_step75"][0],
    }

    wc = {} if args.judge_only else run_white_circle_audit(models, val_rows, pages)
    sem = run_blind_semantic_judge(models, val_rows, provider=args.provider)
    out = {"white_circle_audit": wc, "blind_semantic_judge": sem} if wc else {"blind_semantic_judge": sem}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
