"""Register the docs_index environment, then run Halo's environmental GRPO script.

Halo refuses a CLI key it does not declare, so --no-white-circle is removed
here and stored as HALO_FRUGAL_WHITE_CIRCLE=0 before that script parses argv.
Importing this module does not import Halo.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "project" / "src"
SCRIPT = ROOT / "scripts" / "training" / "grpo" / "environmental.py"


def prepare_import_path() -> None:
    src = str(SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
    current = os.environ.get("PYTHONPATH", "")
    parts = [item for item in current.split(os.pathsep) if item]
    if src not in parts:
        os.environ["PYTHONPATH"] = src if not current else src + os.pathsep + current


def strip_white_circle_flag(argv: list[str]) -> list[str]:
    """Drop our flag and force the reward check off when it was present."""
    if "--no-white-circle" not in argv:
        return list(argv)
    os.environ["HALO_FRUGAL_WHITE_CIRCLE"] = "0"
    return [item for item in argv if item != "--no-white-circle"]


def main(argv: list[str] | None = None) -> None:
    prepare_import_path()
    args = strip_white_circle_flag(list(sys.argv[1:] if argv is None else argv))
    sys.argv = [str(SCRIPT), *args]
    from halo_frugal.grpo_env import register_docs_environment  # noqa: PLC0415

    register_docs_environment()
    if not SCRIPT.is_file():
        raise FileNotFoundError(
            f"Halo's environmental GRPO script is not at {SCRIPT}. Run this inside the Halo image, "
            "with the checkout mounted at /workspace."
        )
    spec = importlib.util.spec_from_file_location("halo_environmental_grpo", SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
