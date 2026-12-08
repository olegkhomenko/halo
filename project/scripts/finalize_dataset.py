"""Verify and assemble the held-out documentation release."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.finalize import assemble  # noqa: E402
from halo_frugal.sites import ARTIFACTS_ROOT, RAW_ROOT, load_matrix  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-draft", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = assemble(
            matrix=load_matrix(), raw_root=RAW_ROOT, artifacts=ARTIFACTS_ROOT, staged=args.staged,
            destination=args.output_dir, validation_draft=args.validation_draft,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"finalization refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"manifest": str(args.output_dir / "manifest.json"), "splits": manifest["splits"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
