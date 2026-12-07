"""Build the local page index for one split. This command does not call live search."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.collect import load_manifest  # noqa: E402
from halo_frugal.generate import active_directory, load_kept_pages  # noqa: E402
from halo_frugal.index_store import build_index  # noqa: E402
from halo_frugal.sites import ARTIFACTS_ROOT, RAW_ROOT, load_matrix  # noqa: E402


def pages_for_split(
    raw_root: Path,
    split: str,
    sites: set[str] | None = None,
) -> list[dict[str, str]]:
    matrix = load_matrix()
    manifest = load_manifest(raw_root, matrix)
    pages: list[dict[str, str]] = []
    if split == "fresh":
        fresh_root = raw_root / "fresh"
        if fresh_root.is_dir():
            for directory in sorted(path for path in fresh_root.iterdir() if path.is_dir()):
                for page in load_kept_pages(directory):
                    pages.append({"url": page.url, "markdown": page.markdown})
        return pages
    for slot in matrix.slots:
        if slot.split != split:
            continue
        if sites is not None and slot.site not in sites:
            continue
        directory = active_directory(raw_root, manifest, slot)
        for page in load_kept_pages(directory):
            pages.append({"url": page.url, "markdown": page.markdown})
    return pages


def main(
    argv: list[str] | None = None,
    *,
    raw_root: Path | None = None,
    artifacts_root: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Build a deterministic page index for one split.")
    parser.add_argument("--split", required=True, choices=("train", "val", "test", "fresh"))
    parser.add_argument("--sites", default="", help="Comma-separated site ids. Limits this split to those sites.")
    parser.add_argument("--output", default="", help="Index directory. Defaults to project/artifacts/index/<split>.")
    parser.add_argument("--mode", default="bm25", choices=("bm25", "hybrid"))
    args = parser.parse_args(argv)
    del args.mode  # both statistics are written; search chooses the mode
    source = raw_root or RAW_ROOT
    named = {site.strip() for site in args.sites.split(",") if site.strip()}
    pages = pages_for_split(source, args.split, named or None)
    if args.output:
        destination = Path(args.output)
    else:
        destination = (artifacts_root or ARTIFACTS_ROOT) / "index" / args.split
    build_index(pages, destination)
    print(f"wrote {len(pages)} pages to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
