"""Run tool-free general-capability non-regression check (GSM8K + chat bleed) on Modal H100."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.finalize import BASE_MODEL  # noqa: E402
from halo_frugal.launch import trainer_image  # noqa: E402

CACHE = Path("/mnt/halo")
BASE_LOCAL = CACHE / "hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots" / BASE_MODEL["revision"]

CHAT_PROMPTS = [
    "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric characters.",
    "Explain the difference between a process and a thread in three concise bullet points.",
    "Convert the binary number 110101 to decimal and show the calculation.",
    "Write a SQL query to find the top 3 customers by total order amount from tables `customers(id, name)` and `orders(id, customer_id, amount)`.",
    "What is the time complexity of binary search on a sorted array of length n, and why?",
    "Summarize why HTTP 429 occurs and how a client should handle it.",
    "Write a one-sentence definition of overfitting in machine learning.",
    "Give an example of a Python list comprehension that squares only the even numbers from 1 to 10.",
    "Explain what a hash collision is in a hash table and name one way to resolve it.",
    "Translate 'Good morning, how are you?' into Spanish, French, and German.",
    "What are the three primary colors in additive RGB light mixing?",
    "Write a short haiku about autumn rain.",
    "Why is a balanced binary search tree faster than an unbalanced one for lookups?",
    "In Git, what is the difference between `git merge` and `git rebase`?",
    "If a train travels at 80 km/h for 2 hours and 15 minutes, how far does it travel?",
    "Write a JSON object representing a book with fields title, author, year, and tags (an array of two strings).",
    "Explain what idempotency means in REST APIs with one concrete HTTP method example.",
    "What is the derivative of f(x) = 3x^3 - 5x + 7?",
    "Name two advantages and one trade-off of using LoRA over full fine-tuning.",
    "Write a regular expression that matches a simple 4-digit year from 1900 to 2099.",
]

BLEED_MARKERS = (
    "<tool_call>",
    "search_docs",
    "open_page",
    "The supplied documentation does not contain",
    "\nSources:",
    "\nEvidence:",
)


def _extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", answer_text)
    return m.group(1).replace(",", "").strip() if m else ""


def _extract_predicted_number(text: str) -> str:
    m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    m = re.search(r"\\boxed\{([-+]?[0-9,]+(?:\.[0-9]+)?)\}", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?[0-9,]+(?:\.[0-9]+)?", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


def run_eval_remote(model_path: str, gsm8k_rows: list[dict], chat_prompts: list[str]) -> dict:
    import re  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    bleed_markers = (
        "<tool_call>",
        "search_docs",
        "open_page",
        "The supplied documentation does not contain",
        "\nSources:",
        "\nEvidence:",
    )

    def extract_gold(text: str) -> str:
        m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", text)
        return m.group(1).replace(",", "").strip() if m else ""

    def extract_pred(text: str) -> str:
        m = re.search(r"####\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", text)
        if m:
            return m.group(1).replace(",", "").strip()
        m = re.search(r"\\boxed\{([-+]?[0-9,]+(?:\.[0-9]+)?)\}", text)
        if m:
            return m.group(1).replace(",", "").strip()
        nums = re.findall(r"[-+]?[0-9,]+(?:\.[0-9]+)?", text)
        return nums[-1].replace(",", "").rstrip(".") if nums else ""

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    model.eval()

    def generate_batch(prompts: list[str], max_new_tokens: int) -> list[str]:
        rendered = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        outputs: list[str] = []
        bs = 16
        for i in range(0, len(rendered), bs):
            chunk = rendered[i : i + bs]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            prompt_len = enc["input_ids"].shape[1]
            for row in gen:
                outputs.append(tok.decode(row[prompt_len:], skip_special_tokens=True).strip())
        return outputs

    gsm_prompts = [
        f"Solve the following math problem step by step and end your response with `#### <number>`.\n\n{r['question']}"
        for r in gsm8k_rows
    ]
    gsm_outs = generate_batch(gsm_prompts, max_new_tokens=512)
    gsm_correct = 0
    gsm_bleed = 0
    for row, out in zip(gsm8k_rows, gsm_outs, strict=True):
        if extract_pred(out) == extract_gold(row["answer"]):
            gsm_correct += 1
        if any(m in out for m in bleed_markers):
            gsm_bleed += 1

    chat_outs = generate_batch(chat_prompts, max_new_tokens=256)
    chat_bleed = 0
    chat_samples = []
    for p, out in zip(chat_prompts, chat_outs, strict=True):
        has_bleed = any(m in out for m in bleed_markers)
        if has_bleed:
            chat_bleed += 1
        chat_samples.append({"prompt": p, "bleed": has_bleed, "response_preview": out[:220]})

    return {
        "model_path": model_path,
        "gsm8k_total": len(gsm8k_rows),
        "gsm8k_correct": gsm_correct,
        "gsm8k_accuracy": gsm_correct / max(1, len(gsm8k_rows)),
        "gsm8k_format_bleed": gsm_bleed,
        "chat_total": len(chat_prompts),
        "chat_format_bleed": chat_bleed,
        "chat_mean_chars": sum(len(o) for o in chat_outs) / max(1, len(chat_outs)),
        "chat_samples": chat_samples[:5],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm8k", type=Path, required=True)
    parser.add_argument("--merged-rel", required=True, help="path under /mnt/halo to merged candidate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gsm8k_rows = json.loads(args.gsm8k.read_text(encoding="utf-8"))

    import modal  # noqa: PLC0415

    image = (
        modal.Image.from_registry(trainer_image("H100"))
        .entrypoint([])
        .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    )
    app = modal.App("halo-frugal-regression")
    volume = modal.Volume.from_name("halo-frugal").with_mount_options(read_only=True)
    fn = app.function(
        image=image,
        gpu="H100",
        volumes={str(CACHE): volume},
        timeout=1800,
        block_network=True,
        serialized=True,
        include_source=False,
    )(run_eval_remote)
    with app.run():
        f_base = fn.spawn(str(BASE_LOCAL), gsm8k_rows, CHAT_PROMPTS)
        f_cand = fn.spawn(str(CACHE / args.merged_rel), gsm8k_rows, CHAT_PROMPTS)
        report = {"base": f_base.get(), "candidate": f_cand.get()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        k: {m: v for m, v in rep.items() if m != "chat_samples"}
        for k, rep in report.items()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
