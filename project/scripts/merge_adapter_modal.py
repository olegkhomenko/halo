"""Merge a saved Modal PEFT adapter into its pinned base and sync to an HF bucket."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.finalize import BASE_MODEL  # noqa: E402
from halo_frugal.launch import trainer_image  # noqa: E402

CACHE = Path("/mnt/halo")


def merge_and_sync(adapter_rel: str, merged_name: str, bucket_dest: str, volume) -> dict:
    """Merge the PEFT adapter with Halo's merge tool, verify files, and sync to HF bucket."""
    adapter_dir = CACHE / adapter_rel
    output_dir = CACHE / "halo-frugal/merged" / merged_name
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing adapter_config.json at {adapter_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter_dir),
            "--output_dir",
            str(output_dir),
            "--base_revision",
            BASE_MODEL["revision"],
            "--dtype",
            "bfloat16",
            "--device_map",
            "auto",
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()
    files = {}
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            with path.open("rb") as handle:
                files[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    if "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise RuntimeError(f"merged checkpoint at {output_dir} is incomplete: {sorted(files)}")
    if bucket_dest:
        subprocess.run(["hf", "buckets", "sync", str(output_dir), bucket_dest], check=True)
    return {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(output_dir),
        "bucket_dest": bucket_dest,
        "base_model": BASE_MODEL,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-rel", required=True, help="path under /mnt/halo to the adapter")
    parser.add_argument("--merged-name", required=True, help="folder name under /mnt/halo/halo-frugal/merged/")
    parser.add_argument("--bucket-dest", default="", help="optional hf://buckets/... destination")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("supply a new receipt path")

    import modal  # noqa: PLC0415

    image = (
        modal.Image.from_registry(trainer_image("H100"))
        .entrypoint([])
        .env({"HF_HOME": str(CACHE / "hf"), "HF_DATASETS_CACHE": str(CACHE / "hf/datasets"),
              "HF_HUB_DISABLE_TELEMETRY": "1"})
    )
    app = modal.App("halo-frugal-merge")
    volume = modal.Volume.from_name("halo-frugal")
    run = app.function(
        image=image,
        gpu="H100",
        volumes={str(CACHE): volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=1800,
        serialized=True,
        include_source=False,
    )(merge_and_sync)
    with app.run():
        receipt = run.remote(args.adapter_rel, args.merged_name, args.bucket_dest, volume)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"merged_dir": receipt["merged_dir"], "bucket_dest": receipt["bucket_dest"],
                      "file_count": len(receipt["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
