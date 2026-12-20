"""Offline Hub contract tests. No credentials or remote access required."""
import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
from huggingface_hub import HfApi, CommitOperationCopy

path = Path(__file__).resolve().parents[2] / "src/MagicQuant/Services/Publication/hub.py"
spec = importlib.util.spec_from_file_location("mq_hub", path)
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)


class Client(HfApi):
    def __init__(self):
        super().__init__(token=False)
        self.files = {}
        self.head = "a" * 40

    def get_paths_info(self, repo, names, revision):
        return [self.files[n] for n in names if n in self.files]

    def repo_info(self, repo, revision):
        return SimpleNamespace(sha=self.head)


class Publication(unittest.TestCase):
    def test_identity_without_repository(self):
        api = SimpleNamespace(whoami=lambda: {"name": "owner"})
        self.assertEqual(hub.execute({"op": "identity"}, api), "owner")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder = Path(self.tmp.name)
        self.api = Client()
        name = "Example-A-Q4.gguf"
        self.data = b"synthetic payload"
        (folder / name).write_bytes(self.data)
        (folder / "private.txt").write_text("never include")
        (folder / (name + ".mq.json")).write_text("local only")
        self.row = dict(Name=name, ArtifactSha256=hashlib.sha256(self.data).hexdigest(), BuiltBytes=len(self.data))
        self.q = dict(repo="owner/repo", op="upload", folder=str(folder), head="b"*40, branch="mq-job", row=self.row)
        self.file = SimpleNamespace(path=name, size=len(self.data), lfs=SimpleNamespace(sha256=self.row["ArtifactSha256"]))

    def test_real_sdk_routes_exactly_one_path_to_xet(self):
        def sink(*args, **kwargs):
            self.assertEqual([x.path_in_repo for x in kwargs["add_operations"]], [self.file.path])
            self.assertEqual(kwargs["revision"], "mq-job")
            self.assertEqual(kwargs["parent_commit"], self.q["head"])
            self.api.files[self.file.path] = self.file
            return SimpleNamespace(oid="c"*40)
        with patch("huggingface_hub._upload_pipeline.pipelined_upload", side_effect=sink) as upload:
            self.assertEqual(hub.execute(self.q, self.api), "c"*40)
            self.q["head"] = "c"*40
            self.assertEqual(hub.execute(self.q, self.api), "c"*40)
            upload.assert_called_once()

    def test_disabled_xet_cannot_fall_back(self):
        with patch("huggingface_hub.utils._runtime.is_xet_available", return_value=False):
            with self.assertRaises(RuntimeError):
                hub.main()

    def test_mismatch_or_missing_proof_fails(self):
        self.api.files[self.file.path] = self.file
        for item in [None, SimpleNamespace(sha256="0"*64)]:
            self.file.lfs = item
            with self.assertRaises(ValueError):
                hub.verify(self.api, "owner/repo", self.api.head, {self.file.path: self.row})
        self.file.lfs = SimpleNamespace(sha256=self.row["ArtifactSha256"])
        self.file.size += 1
        with self.assertRaises(ValueError):
            hub.execute(self.q, self.api)

    def test_final_commit_copies_by_revision_and_rejects_moved_main(self):
        self.api.files[self.file.path] = self.file
        self.q.update(op="finish", base=self.api.head, files={self.file.path:self.row},
                      index="index.json",metadata={"index.json":"index.json"})
        (Path(self.tmp.name) / "index.json").write_text("{}")
        with patch.object(self.api,"create_commit",return_value=SimpleNamespace(oid="e"*40)) as commit:
            self.assertEqual(hub.execute(self.q,self.api), "e"*40)
            opts = commit.call_args.kwargs
            self.assertEqual(opts["parent_commit"],self.api.head)
            copy, metadata = opts["operations"]
            self.assertIsInstance(copy,CommitOperationCopy)
            self.assertEqual(copy.src_revision,self.q["head"])
            self.assertEqual(metadata.path_in_repo,"index.json")
            self.api.head = "f"*40
            with self.assertRaises(ValueError):
                hub.execute(self.q, self.api)
            commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
