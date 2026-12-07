"""Collect documentation pages. `--pilot` is vLLM, Stripe, and DuckDB."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.collect import CreditCapError, SlotBlocked, collect_matrix  # noqa: E402
from halo_frugal.envfile import load_dotenv  # noqa: E402
from halo_frugal.firecrawl_client import FirecrawlClient, FirecrawlError  # noqa: E402
from halo_frugal.sites import RAW_ROOT, load_matrix  # noqa: E402


def main(argv: list[str] | None = None, *, client: FirecrawlClient | None = None, raw_root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect the documentation matrix or the pilot sites.")
    parser.add_argument("--sites", default="", help="Comma-separated site ids. Ignored when --pilot is set.")
    parser.add_argument("--pilot", action="store_true", help="Collect vllm, stripe, and duckdb at 40 pages each.")
    parser.add_argument("--page-limit", type=int, default=None, help="Override the slot page limit for this run.")
    args = parser.parse_args(argv)
    if args.page_limit is not None and args.page_limit < 1:
        print("--page-limit must be at least 1", file=sys.stderr)
        return 1
    matrix = load_matrix()
    site_ids = [site for site in args.sites.split(",") if site] or None
    slots = matrix.select(site_ids, pilot=args.pilot)
    if client is None:
        load_dotenv(ROOT / ".env")
        api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
        if not api_key:
            print("Set FIRECRAWL_API_KEY. The key is not written to disk.", file=sys.stderr)
            return 1
        client = FirecrawlClient(api_key)
    root = raw_root or RAW_ROOT
    if args.page_limit is not None:
        limit = args.page_limit
    elif args.pilot:
        limit = matrix.pilot_page_limit
    else:
        limit = None
    try:
        manifest = collect_matrix(slots, matrix, root, client, pilot=args.pilot, page_limit=limit)
    except CreditCapError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except SlotBlocked as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except FirecrawlError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"spent {manifest['spent_credits']} credits, "
        f"sites {', '.join(slot.site for slot in slots)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
