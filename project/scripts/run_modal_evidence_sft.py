"""Train a new evidence SFT adapter on one private Modal H100."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.finalize import BASE_MODEL  # noqa: E402
from halo_frugal.launch import trainer_image  # noqa: E402

CACHE = Path("/mnt/halo")
RECIPE = ROOT / "project/configs/sft-qwen3-4b.yaml"
INPUT = Path("/input")
TRAIN_ROWS = INPUT / "conversations.jsonl"
TRAIN_RECIPE = INPUT / "recipe.yaml"
OUTPUTS = CACHE / "halo-frugal/evidence-sft"


def verify_tokenization(rows: list[dict], recipe: dict, tokenizer) -> int:
    """Return the longest rendered sample, rejecting dropped rows or ambiguous masking markers."""
    lengths = []
    marker = recipe["assistant_message_template"]
    for row in rows:
        messages = row[recipe["conversation_field"]]
        text = tokenizer.apply_chat_template(messages, tools=row[recipe["tools_field"]] or None, tokenize=False)
        length = len(tokenizer(text, add_special_tokens=False).input_ids)
        if length > recipe["max_length"] or text.count(marker) != sum(msg["role"] == "assistant" for msg in messages):
            raise ValueError(f"conversation {row['id']} exceeds the sequence limit or lacks assistant mask markers")
        lengths.append(length)
    return max(lengths)


def run_training(destination: Path, config_text: str) -> Path:
    """Keep Halo's output directory empty at startup and preserve the effective recipe after training."""
    destination.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as scratch:
        config = Path(scratch) / "recipe.yaml"
        config.write_text(config_text, encoding="utf-8")
        subprocess.run([sys.executable, "scripts/training/sft.py", str(config)], cwd="/workspace", check=True)
    saved_config = destination / "recipe.yaml"
    saved_config.write_text(config_text, encoding="utf-8")
    return saved_config


def train(
    run_id: str,
    input_digest: str,
    volume,
    base_model_id: str = BASE_MODEL["id"],
    base_revision: str = BASE_MODEL["revision"],
) -> dict:
    """Verify the staged inputs and return the checkpoint identity after committing the volume."""
    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    data = TRAIN_ROWS.read_bytes()
    if hashlib.sha256(data).hexdigest() != input_digest:
        raise ValueError("training conversations differ from the local input digest")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) < 2 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("training needs at least two unique conversations")

    recipe = yaml.safe_load(TRAIN_RECIPE.read_bytes())
    destination = OUTPUTS / run_id
    max_steps = int(recipe["max_steps"])
    if max_steps < 1 or recipe["save_strategy"] != "steps" or max_steps % int(recipe["save_steps"]):
        raise ValueError(f"the training recipe must save checkpoint-{max_steps}")
    recipe.update(model_name_or_path=base_model_id, model_revision=base_revision,
                  dataset=str(TRAIN_ROWS), output_dir=str(destination), seed=42, report_to="none", push_to_hub=False)
    gpu = torch.cuda.get_device_name()
    free_gpu, total_gpu = torch.cuda.mem_get_info()
    disk = shutil.disk_usage(CACHE)
    gib = 1024**3
    print(f"{gpu}, {free_gpu / gib:.1f}/{total_gpu / gib:.1f} GiB GPU memory free, "
          f"{disk.free / gib:.1f} GiB free on the checkpoint volume.", flush=True)
    if "H100" not in gpu or free_gpu < 32 * gib:
        raise RuntimeError(f"expected an H100 with 32 GiB free for the LoRA recipe, got {gpu} with {free_gpu / gib:.1f} GiB")
    if disk.free < 2 * gib:
        raise RuntimeError(f"checkpoint volume has {disk.free / gib:.2f} GiB free, need 2 GiB for saves")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, revision=base_revision, local_files_only=True)
    max_tokens = verify_tokenization(rows, recipe, tokenizer)
    print(f"Verified {len(rows)} tokenized conversations. Longest sequence has {max_tokens} tokens.", flush=True)

    config = run_training(destination, yaml.safe_dump(recipe, sort_keys=False))
    checkpoints = sorted(
        (path for path in destination.glob("checkpoint-*") if (path / "adapter_config.json").is_file()),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    final_name = f"checkpoint-{max_steps}"
    checkpoint = destination / final_name
    if not (checkpoint / "adapter_config.json").is_file():
        raise ValueError(f"training finished without saving {final_name}")
    checkpoint_digests = {}
    for saved in checkpoints:
        cfg_path = saved / "adapter_config.json"
        adapter_cfg = json.loads(cfg_path.read_bytes())
        if adapter_cfg["base_model_name_or_path"] != base_model_id:
            raise ValueError(f"saved adapter {saved.name} names a different base model")
        digests = {}
        for file in (cfg_path, saved / "adapter_model.safetensors"):
            with file.open("rb") as handle:
                digests[file.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        checkpoint_digests[saved.name] = digests
    base_meta = {"id": base_model_id, "revision": base_revision}
    receipt = {"checkpoint": str(checkpoint), "base_model": base_meta, "training_sha256": input_digest,
               "training_seed": recipe["seed"], "conversations": len(rows), "max_tokens": max_tokens,
               "recipe_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
               "gpu": gpu, "adapter_sha256": checkpoint_digests[final_name],
               "checkpoints": checkpoint_digests}
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversations", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, default=RECIPE, help="Halo SFT YAML recipe")
    parser.add_argument("--run-id", required=True, help="new identifier for the saved checkpoint directory")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--base-model-id", default=BASE_MODEL["id"], help="HuggingFace base model ID")
    parser.add_argument("--base-revision", default=BASE_MODEL["revision"], help="Pinned base revision SHA")
    parser.add_argument("--dry-run", action="store_true", help="print the staged files and exit offline")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9-]{1,48}", args.run_id) or not args.run_id.strip("-"):
        parser.error("use a run ID of 1 to 48 ASCII letters, digits, or hyphens")
    if not args.conversations.is_file() or not args.recipe.is_file() or args.receipt.exists():
        parser.error("supply an existing conversation file, an existing recipe, and a new receipt path")
    digest = hashlib.sha256(args.conversations.read_bytes()).hexdigest()
    if args.dry_run:
        import yaml  # noqa: PLC0415

        recipe_data = yaml.safe_load(args.recipe.read_bytes())
        max_steps = int(recipe_data.get("max_steps", 100))
        print(json.dumps({
            "inputs": [str(args.conversations), str(args.recipe)],
            "training_sha256": digest,
            "training_seed": 42,
            "base_model": {"id": args.base_model_id, "revision": args.base_revision},
            "checkpoint": str(OUTPUTS / args.run_id / f"checkpoint-{max_steps}"),
        }, indent=2))
        return 0

    import modal  # noqa: PLC0415

    image = (modal.Image.from_registry(trainer_image("H100")).entrypoint([])
             .env({"HF_HOME": str(CACHE / "hf"), "HF_DATASETS_CACHE": str(CACHE / "hf/datasets"),
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
             .add_local_file(args.conversations, str(TRAIN_ROWS))
             .add_local_file(args.recipe, str(TRAIN_RECIPE)))
    app = modal.App("halo-frugal-evidence-sft")
    volume = modal.Volume.from_name("halo-frugal")
    run = app.function(image=image, gpu="H100", volumes={str(CACHE): volume}, timeout=3600,
                       block_network=True, serialized=True, include_source=False)(train)
    with app.run():
        receipt = run.remote(args.run_id, digest, volume, args.base_model_id, args.base_revision)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
