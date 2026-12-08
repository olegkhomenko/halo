"""Write verified question rows. `--pilot` does not write the published train split."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.envfile import NEBIUS_BASE_URL, WriterSettings, load_dotenv, resolve_writer_settings  # noqa: E402
from halo_frugal.generate import (  # noqa: E402
    ChatCompletionsClient,
    WriterError,
    generate_finalization,
    generate_pilot,
    generate_published,
    generate_slice,
    refuse_published,
)
from halo_frugal.sites import ARTIFACTS_ROOT, RAW_ROOT, load_matrix  # noqa: E402


def main(
    argv: list[str] | None = None,
    *,
    client: ChatCompletionsClient | None = None,
    raw_root: Path | None = None,
    artifacts_root: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(description="Generate verified documentation questions.")
    parser.add_argument("--pilot", action="store_true", help="20 verified rows for vllm, stripe, and duckdb.")
    parser.add_argument("--sites", default="", help="Comma-separated site ids. Writes project/artifacts/slice/.")
    parser.add_argument("--splits", default="", help="Published splits. Requires a locked Hub id and writer_freeze for test.")
    parser.add_argument("--regenerate-all", action="store_true", help="Regenerate test and append a manifest note.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", choices=("finalization",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-only", action="store_true", help="Refuse uncached finalization writer requests.")
    args = parser.parse_args(argv)
    artifacts = artifacts_root or ARTIFACTS_ROOT
    matrix = load_matrix()
    if args.profile == "finalization":
        if not args.sites.strip() or not args.output_dir or args.pilot or args.splits or args.regenerate_all:
            print("finalization requires --sites and --output-dir, without pilot or published split flags", file=sys.stderr)
            return 1
        try:
            slots = tuple(matrix.slot_by_site(name.strip()) for name in args.sites.split(","))
            if len(slots) != len(set(slots)):
                raise ValueError("site names must be unique")
            if client is None:
                load_dotenv(ROOT / ".env")
                try:
                    settings = resolve_writer_settings()
                except RuntimeError:
                    settings = WriterSettings(
                        base_url=(os.getenv("OPENAI_BASE_URL") or os.getenv("WRITER_BASE_URL") or NEBIUS_BASE_URL).rstrip("/") + "/",
                        api_key="", model=os.getenv("LLM_MODEL") or os.getenv("WRITER_MODEL") or "",
                    )
                client = ChatCompletionsClient(settings)
            generate_finalization(slots=slots, matrix=matrix, raw_root=raw_root or RAW_ROOT,
                                  artifacts_root=artifacts, output_dir=args.output_dir, client=client,
                                  seed=args.seed, cache_only=args.cache_only)
        except (KeyError, OSError, ValueError, WriterError) as exc:
            print(f"finalization writer: {exc}", file=sys.stderr)
            return 1
        print(f"staged candidates under {args.output_dir / 'candidates'}")
        return 0
    if args.output_dir or args.cache_only:
        print("--output-dir and --cache-only require --profile finalization", file=sys.stderr)
        return 1
    if args.pilot and args.sites.strip():
        print("pass either --pilot or --sites", file=sys.stderr)
        return 1
    if args.sites.strip():
        site_ids = tuple(part.strip() for part in args.sites.split(",") if part.strip())
        try:
            slots = tuple(matrix.slot_by_site(site) for site in site_ids)
        except KeyError as exc:
            print(f"unknown site {exc}", file=sys.stderr)
            return 1
        if client is None:
            load_dotenv(ROOT / ".env")
            try:
                settings = resolve_writer_settings()
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            client = ChatCompletionsClient(settings)
        code = generate_slice(
            slots=slots,
            matrix=matrix,
            raw_root=raw_root or RAW_ROOT,
            artifacts_root=artifacts,
            client=client,
            seed=args.seed,
        )
        if code != 0:
            print(
                "slice generation did not fill every site quota; see project/artifacts/slice/shortfall.json",
                file=sys.stderr,
            )
        else:
            print(f"wrote 20 verified rows for {', '.join(site_ids)} under project/artifacts/slice/")
        return code
    if not args.pilot:
        refusal = refuse_published(artifacts)
        if refusal:
            print(refusal, file=sys.stderr)
            return 1
        if client is None:
            load_dotenv(ROOT / ".env")
            try:
                settings = resolve_writer_settings()
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            client = ChatCompletionsClient(settings)
        named = tuple(part.strip() for part in args.splits.split(",") if part.strip()) or ("train", "val", "test")
        code, message = generate_published(
            slots=matrix.slots,
            raw_root=raw_root or RAW_ROOT,
            artifacts_root=artifacts,
            client=client,
            splits=named,
            seed=args.seed,
            regenerate_all=args.regenerate_all,
        )
        print(message, file=sys.stderr if code else sys.stdout)
        return code
    if client is None:
        load_dotenv(ROOT / ".env")
        try:
            settings = resolve_writer_settings()
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        client = ChatCompletionsClient(settings)
    code = generate_pilot(
        slots=matrix.pilot_slots(),
        matrix=matrix,
        raw_root=raw_root or RAW_ROOT,
        artifacts_root=artifacts,
        client=client,
        seed=args.seed,
    )
    if code != 0:
        print("pilot generation did not fill every site quota; see project/artifacts/pilot/shortfall.json", file=sys.stderr)
    else:
        print("wrote 20 verified rows for vllm, stripe, and duckdb under project/artifacts/pilot/")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
