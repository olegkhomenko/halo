"""Score the 20-row gate sample on one H100 inside the Halo image.

The local machine does not load the weights. Reports come back here, and the
decision stays unlocked until a smoke log is passed separately.

    modal run project/scripts/run_modal_gate.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _repo_root() -> Path:
    """The checkout locally, and /workspace when Modal runs this file from /root."""
    file = Path(__file__).resolve()
    if len(file.parents) > 2:
        candidate = file.parents[2]
        if (candidate / "project").is_dir():
            return candidate
    return Path("/workspace")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.launch import trainer_image  # noqa: E402
from halo_frugal.model_gate import apply_smoke, choose, view_for_selector, write_decision  # noqa: E402

VOLUME_MOUNT = "/mnt/halo"
CHECKPOINTS = ("Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-4B")
REMOTE_ROOT = Path("/workspace/project")
SAMPLE = REMOTE_ROOT / "artifacts" / "model_gate" / "sample.jsonl"
INDEX = REMOTE_ROOT / "artifacts" / "model_gate" / "index"

if __name__ == "__main__":
    print("Launch with: modal run project/scripts/run_modal_gate.py", file=sys.stderr)
    raise SystemExit(2)

import modal  # noqa: E402

app = modal.App("halo-frugal-gate")
image = (
    modal.Image.from_registry(trainer_image("H100"))
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": "/workspace/project/src",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": f"{VOLUME_MOUNT}/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TMPDIR": f"{VOLUME_MOUNT}/tmp",
        }
    )
    .add_local_dir(str(ROOT / "project"), remote_path="/workspace/project")
)
volume = modal.Volume.from_name("halo-frugal", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_MOUNT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def score_gate() -> dict:
    from halo_frugal.checkpoint_completer import CheckpointCompleter  # noqa: PLC0415
    from halo_frugal.generate import read_jsonl  # noqa: PLC0415

    sys.path.insert(0, "/workspace/project/scripts")
    import eval_model  # noqa: PLC0415

    for subdir in ("hf", "tmp"):
        Path(VOLUME_MOUNT, subdir).mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(SAMPLE)
    if len(rows) != 20:
        raise RuntimeError(f"the gate sample has {len(rows)} rows, expected 20")
    reports = []
    for checkpoint in CHECKPOINTS:
        print(f"scoring {checkpoint}", flush=True)
        completer = CheckpointCompleter(checkpoint)
        report = eval_model.score_split(
            rows_path=SAMPLE,
            index_dir=INDEX,
            checkpoint=checkpoint,
            seed=0,
            completer=completer,
        )
        reports.append(report)
        completer.close()
    volume.commit()
    views = [view_for_selector(report) for report in reports]
    decision = apply_smoke(choose(views), None)
    return {"reports": reports, "decision": decision}


@app.local_entrypoint()
def main() -> None:
    payload = score_gate.remote()
    destination = ROOT / "project" / "artifacts" / "model_gate"
    destination.mkdir(parents=True, exist_ok=True)
    for report in payload["reports"]:
        safe = str(report["checkpoint"]).replace("/", "__")
        path = destination / f"{safe}-seed0.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")
    decision_path = destination / "decision.json"
    write_decision(decision_path, payload["decision"])
    print(json.dumps(payload["decision"], indent=2))
