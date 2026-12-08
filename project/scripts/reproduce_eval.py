"""Stage immutable, publicly readable Hub snapshots and score one checkpoint in the Halo image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.export_hub import verify_release, verify_source_rights  # noqa: E402


def stage_snapshot(scratch: Path, kind: str, repo: str, revision: str) -> Path:
    """Stage the named public commit and verify files against the Hub's content metadata."""
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(f"{repo} requires a full lowercase Hub commit SHA")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or any(p in {".", ".."} for p in repo.split("/")):
        raise ValueError(f"invalid Hub repository ID {repo!r}")
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415

    api = HfApi(token=False)
    info = api.repo_info(repo_id=repo, repo_type=kind, revision=revision, files_metadata=True)
    if info.sha != revision or info.private or info.gated:
        raise ValueError(f"{repo}@{revision} must be publicly downloadable without authentication")
    target = scratch / kind / repo / "snapshots" / revision
    snapshot_download(repo_id=repo, repo_type=kind, revision=revision, token=False, local_dir=target)
    for item in info.siblings:
        path = target / item.rfilename
        if not path.resolve().is_relative_to(target.resolve()):
            raise ValueError(f"invalid snapshot path {item.rfilename!r}")
        if item.lfs is not None:
            digest = hashlib.sha256()
            expected = item.lfs.sha256
        else:
            size = path.stat().st_size
            digest = hashlib.sha1(f"blob {size}\0".encode())
            expected = item.blob_id
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"file content differs from {repo}@{revision}: {item.rfilename}")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--adapter", help="Hub ID of the selected adapter; omit to score the base")
    parser.add_argument("--adapter-revision", help="full commit SHA of the adapter")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scratch", type=Path, required=True, help="persistent directory outside the checkout")
    args = parser.parse_args(argv)
    if bool(args.adapter) != bool(args.adapter_revision):
        parser.error("supply --adapter and --adapter-revision together")
    scratch = args.scratch.resolve()
    if scratch.is_relative_to(ROOT):
        parser.error("use a scratch directory outside the checkout")
    try:
        dataset = stage_snapshot(scratch, "dataset", args.dataset, args.dataset_revision)
        manifest_path = dataset / "manifest.json"
        manifest = verify_release(manifest_path)
        if "source-rights.json" not in manifest["files"]:
            raise ValueError("published release is missing source-rights.json")
        verify_source_rights(dataset, json.loads((dataset / "source-rights.json").read_bytes()))
        if manifest["base_model"] != {"id": args.base_model, "revision": args.base_revision}:
            raise ValueError("requested base does not match the release's frozen base")
        base = stage_snapshot(scratch, "model", args.base_model, args.base_revision)
        checkpoint = base
        adapter_flags = []
        if args.adapter:
            checkpoint = stage_snapshot(scratch, "model", args.adapter, args.adapter_revision)
            config = json.loads((checkpoint / "adapter_config.json").read_bytes())
            if config.get("base_model_name_or_path") != args.base_model:
                raise ValueError("adapter was trained from a different base model")
            adapter_flags = ["--base-checkpoint", str(base)]
        output = scratch / "results" / args.dataset_revision / (args.adapter_revision or args.base_revision)
        command = [sys.executable, str(ROOT / "project/scripts/eval_model.py"), "--split", args.split,
                   "--release", str(manifest_path), "--checkpoint", str(checkpoint), *adapter_flags,
                   "--seed", str(args.seed), "--output-dir", str(output)]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        return subprocess.run(command, env=env, check=False).returncode
    except (KeyError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
