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


def merge_and_sync(
    adapter_rel: str,
    merged_name: str,
    bucket_dest: str,
    volume,
    base_dir_rel: str = "",
    base_revision: str = BASE_MODEL["revision"],
) -> dict:
    """Merge the PEFT adapter with Halo's merge tool, verify files, and sync to HF bucket."""
    import shutil  # noqa: PLC0415
    from tempfile import TemporaryDirectory  # noqa: PLC0415

    adapter_dir = Path("/local-adapter") if adapter_rel == "__LOCAL__" else CACHE / adapter_rel
    output_dir = CACHE / "halo-frugal/merged" / merged_name
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing adapter_config.json at {adapter_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        effective_adapter = adapter_dir
        cmd = [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--output_dir",
            str(output_dir),
            "--dtype",
            "bfloat16",
            "--device_map",
            "auto",
        ]
        if base_dir_rel:
            base_dir = CACHE / base_dir_rel
            if not (base_dir / "config.json").is_file():
                raise FileNotFoundError(f"missing merged base config.json at {base_dir}")
            staged = Path(scratch) / "adapter"
            shutil.copytree(adapter_dir, staged)
            cfg = json.loads((staged / "adapter_config.json").read_text(encoding="utf-8"))
            cfg["base_model_name_or_path"] = str(base_dir)
            (staged / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            effective_adapter = staged
        else:
            cmd.extend(["--base_revision", base_revision])
        cmd.extend(["--adapter_dir", str(effective_adapter)])
        subprocess.run(cmd, cwd="/workspace", check=True)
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
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    resolved_base_id = str(CACHE / base_dir_rel) if base_dir_rel else str(adapter_cfg.get("base_model_name_or_path", BASE_MODEL["id"]))
    return {
        "adapter_dir": str(adapter_dir),
        "base_dir_rel": base_dir_rel,
        "merged_dir": str(output_dir),
        "bucket_dest": bucket_dest,
        "base_model": {"id": resolved_base_id, "revision": base_revision},
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-rel", default="", help="path under /mnt/halo to the adapter")
    parser.add_argument("--local-adapter", type=Path, default=None, help="local PEFT adapter directory to upload")
    parser.add_argument("--base-dir-rel", default="", help="optional merged base directory under /mnt/halo")
    parser.add_argument("--base-revision", default=BASE_MODEL["revision"], help="base revision SHA when merging onto Hub base")
    parser.add_argument("--merged-name", required=True, help="folder name under /mnt/halo/halo-frugal/merged/")
    parser.add_argument("--bucket-dest", default="", help="optional hf://buckets/... destination")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.adapter_rel) == bool(args.local_adapter):
        parser.error("supply exactly one of --adapter-rel or --local-adapter")
    if args.receipt.exists():
        parser.error("supply a new receipt path")

    import modal  # noqa: PLC0415

    image = (
        modal.Image.from_registry(trainer_image("H100"))
        .entrypoint([])
        .env({"HF_HOME": str(CACHE / "hf"), "HF_DATASETS_CACHE": str(CACHE / "hf/datasets"),
              "HF_HUB_DISABLE_TELEMETRY": "1"})
    )
    if args.local_adapter is not None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            image = image.add_local_file(args.local_adapter / name, f"/local-adapter/{name}")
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
    adapter_arg = "__LOCAL__" if args.local_adapter is not None else args.adapter_rel
    with app.run():
        receipt = run.remote(
            adapter_arg,
            args.merged_name,
            args.bucket_dest,
            volume,
            args.base_dir_rel,
            args.base_revision,
        )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"merged_dir": receipt["merged_dir"], "bucket_dest": receipt["bucket_dest"],
                      "file_count": len(receipt["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
