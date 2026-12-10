"""Build a public, open-licensed tool-free general reasoning & chat replay JSONL for SFT v5.

Fetches:
  - 250 math word problems from openai/gsm8k (train split, MIT) with zero overlap vs test split
  - 100 concise single-turn instruction examples from HuggingFaceH4/ultrachat_200k (train_sft, MIT)

Each row uses a clean tool-free system prompt and `tools: []` so the model preserves general
reasoning and chat quality without bleeding doc-search formatting into non-tool tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "scripts"))

from run_modal_regression_check import CHAT_PROMPTS  # noqa: E402

SYSTEM_CHAT = "You are a helpful, accurate assistant."
SYSTEM_MATH = "Solve the following math problem step by step and give the final numeric answer after ####."


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    params = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "halo-frugal/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in payload.get("rows", [])]


def _gsm8k_rows(count: int) -> list[dict]:
    # Load test questions first to guarantee zero overlap
    test_qs: set[str] = set()
    for offset in (0, 100, 200):
        for r in _fetch_hf_rows("openai/gsm8k", "main", "test", offset, 100):
            test_qs.add(_norm(r.get("question", "")))

    out: list[dict] = []
    seen: set[str] = set(test_qs)
    for offset in range(0, 1000, 100):
        if len(out) >= count:
            break
        for r in _fetch_hf_rows("openai/gsm8k", "main", "train", offset, 100):
            q = (r.get("question") or "").strip()
            a = (r.get("answer") or "").strip()
            if not q or not a or "####" not in a:
                continue
            nq = _norm(q)
            if nq in seen:
                continue
            seen.add(nq)
            rid = "replay-gsm8k-" + hashlib.sha256(nq.encode("utf-8")).hexdigest()[:12]
            out.append(
                {
                    "id": rid,
                    "messages": [
                        {"role": "system", "content": SYSTEM_MATH},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ],
                    "tools": [],
                }
            )
            if len(out) >= count:
                break
    return out


def _ultrachat_rows(count: int) -> list[dict]:
    forbidden = {_norm(p) for p in CHAT_PROMPTS}
    out: list[dict] = []
    seen: set[str] = set(forbidden)
    for offset in range(0, 1500, 100):
        if len(out) >= count:
            break
        for r in _fetch_hf_rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", offset, 100):
            msgs = r.get("messages") or []
            if len(msgs) < 2:
                continue
            if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            user = (msgs[0].get("content") or "").strip()
            assistant = (msgs[1].get("content") or "").strip()
            if not user or not assistant:
                continue
            if len(user) > 800 or len(assistant) < 80 or len(assistant) > 2200:
                continue
            # Keep clean tool-free responses only
            lowered = assistant.lower()
            if any(m in lowered for m in ("<tool_call>", "search_docs", "open_page", "sources:")):
                continue
            nu = _norm(user)
            if nu in seen:
                continue
            seen.add(nu)
            rid = "replay-chat-" + hashlib.sha256(nu.encode("utf-8")).hexdigest()[:12]
            out.append(
                {
                    "id": rid,
                    "messages": [
                        {"role": "system", "content": SYSTEM_CHAT},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                    ],
                    "tools": [],
                }
            )
            if len(out) >= count:
                break
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", type=int, default=250)
    parser.add_argument("--chat", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "project/artifacts/scaled/general_replay.jsonl")
    args = parser.parse_args()

    gsm = _gsm8k_rows(args.gsm8k)
    chat = _ultrachat_rows(args.chat)
    rows = gsm + chat
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[replay] Wrote {len(rows)} rows (gsm8k={len(gsm)}, ultrachat={len(chat)}) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
