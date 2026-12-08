"""The final profile stages the verified corpus and model files from anonymous pinned snapshots."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "project" / "src"))

from halo_frugal.export_hub import BASE_MODEL, PROTECTED, TRAIN_SITES, export_release, verify_release  # noqa: E402


def load_wrapper():
    spec = importlib.util.spec_from_file_location("reproduce_eval", ROOT / "project/scripts/reproduce_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_fixture(root: Path) -> Path:
    sites = {"train": TRAIN_SITES, "val": ["sglang", "ruff"], "test": ["pydantic"]}
    splits = {}
    for split, roster in sites.items():
        rows = [json.dumps({"site": site}) for site in roster for _ in range(11 if site == "sglang" else 20)]
        (root / f"{split}.jsonl").write_text("\n".join(rows) + "\n")
        splits[split] = {"rows": len(rows), "sites": sorted(roster)}
        index = root / "index" / split
        index.mkdir(parents=True)
        (index / "documents.json").write_text('[{"url":"https://example.com/docs/one", "markdown":"text"}]')
        for part in ("bm25.json", "hybrid.json"):
            (index / part).write_text("{}")
    for name in ("inventory.json", "rejections.json", "sft_warmup.jsonl"):
        (root / name).write_text("[]")
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in root.rglob("*") if p.is_file()}
    path = root / "manifest.json"
    path.write_text(json.dumps({"profile": "finalization", "base_model": BASE_MODEL, "splits": splits, "files": files}))
    return path


class ReleaseStagingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = write_fixture(self.root)
        files = json.loads(self.manifest.read_bytes())["files"]
        patched = patch.dict(PROTECTED, {f"dataset/{k}": files[k] for k in ("train.jsonl", "sft_warmup.jsonl")})
        patched.start()
        self.addCleanup(patched.stop)
        self.rights = self.root / "reviewed-source-rights.json"
        self.rights.write_text(json.dumps({"https://example.com": {"source_version": "fixture version 1",
                             "license": "fixture permission", "redistribution_evidence": "fixture rights statement"}}))

    def test_tampered_corpus_and_validation_draft_fail_before_upload(self):
        (self.root / "index/test/documents.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_release(self.manifest)
        manifest = json.loads(self.manifest.read_bytes())
        manifest["profile"] = "validation-draft"
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "completed finalization"):
            verify_release(self.manifest)

    def test_missing_rights_refuses_export_before_hub_access(self):
        self.rights.write_text("{}")
        with self.assertRaisesRegex(ValueError, "https://example.com"):
            export_release(repo="demo/test", manifest_path=self.manifest, rights_path=self.rights, public=True, token="fake")

    def test_finalization_publishes_all_index_files_and_card_in_one_commit(self):
        api = Mock()
        api.dataset_info.return_value = SimpleNamespace(private=True, sha="1" * 40)
        api.create_commit.return_value = SimpleNamespace(oid="2" * 40)
        hub = SimpleNamespace(HfApi=Mock(return_value=api), CommitOperationAdd=SimpleNamespace)
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            revision = export_release(repo="demo/test", manifest_path=self.manifest, rights_path=self.rights,
                                      public=False, token="fake")
        self.assertEqual(revision, "2" * 40)
        api.create_commit.assert_called_once()
        contents = {item.path_in_repo: item.path_or_fileobj for item in api.create_commit.call_args.kwargs["operations"]}
        manifest = json.loads(contents["manifest.json"])
        self.assertEqual(set(contents), {*manifest["files"], "README.md", "manifest.json"})
        self.assertIn("index/test/documents.json", contents)
        self.assertEqual(manifest["files"]["source-rights.json"], hashlib.sha256(contents["source-rights.json"]).hexdigest())

    def test_snapshot_requires_immutable_public_and_hashes_remote_files(self):
        wrapper = load_wrapper()
        with self.assertRaisesRegex(ValueError, "full lowercase"):
            wrapper.stage_snapshot(self.root, "model", "demo/base", "main")
        revision = "1" * 40
        api = Mock()
        leaf = SimpleNamespace(rfilename="weights.safetensors", lfs=SimpleNamespace(sha256="0" * 64))
        api.repo_info.return_value = SimpleNamespace(sha=revision, private=False, gated=False, siblings=[leaf])

        def download(**kwargs):
            self.assertIs(kwargs["token"], False)
            path = kwargs["local_dir"]
            path.mkdir(parents=True)
            (path / leaf.rfilename).write_bytes(b"damaged")

        hub = SimpleNamespace(HfApi=Mock(return_value=api), snapshot_download=download)
        with patch.dict(sys.modules, {"huggingface_hub": hub}):
            with self.assertRaisesRegex(ValueError, "file content differs"):
                wrapper.stage_snapshot(self.root, "model", "demo/base", revision)
            hub.HfApi.assert_called_once_with(token=False)
            api.repo_info.return_value.private = True
            with self.assertRaisesRegex(ValueError, "publicly downloadable"):
                wrapper.stage_snapshot(self.root, "model", "demo/base", revision)


if __name__ == "__main__":
    unittest.main()
