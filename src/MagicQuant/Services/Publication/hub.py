"""One authenticated Hub operation. Input is data, never shell arguments."""
import json
import os
import sys
from pathlib import Path


def verify(api, repo, revision, files):
    if not files:
        return
    found = {f.path: f for f in api.get_paths_info(repo, list(files), revision=revision)}
    for name, row in files.items():
        f = found.get(name)
        if not f or not f.lfs or f.size != row["BuiltBytes"] or f.lfs.sha256 != row["ArtifactSha256"]:
            raise ValueError("Remote size or SHA-256 missing or different for " + name)


def execute(q, api):
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy
    from huggingface_hub.errors import RevisionNotFoundError
    op = q["op"]
    if op == "identity":
        return api.whoami()["name"]
    repo, branch = q["repo"], q.get("branch")
    if op == "create":
        api.create_repo(repo, private=q["private"], exist_ok=False)
    if op in ("create", "existing"):
        api.auth_check(repo, write=True)
        info = api.repo_info(repo, revision="main")
        if info.id.lower() != repo.lower() or not info.sha:
            raise ValueError("Repository identity mismatch or missing main commit")
        return info.sha
    if op == "stage":
        try:
            head = api.repo_info(repo, revision=branch).sha
        except RevisionNotFoundError:
            api.create_branch(repo, branch=branch, revision=q["base"])
            head = q["base"]
        verify(api, repo, head, q["files"])
        return head
    if op == "upload":
        row = q["row"]
        name = row["Name"]
        if Path(name).name != name or any(c in name for c in "*?[]"):
            raise ValueError("Expected an exact filename")
        head = q["head"]
        # A committed upload may have lost its response before journal promotion.
        existing = api.get_paths_info(repo, [name], revision=head)
        if not existing or not existing[0].lfs or existing[0].lfs.sha256 != row["ArtifactSha256"]:
            commit = api.upload_folder(repo_id=repo, folder_path=q["folder"], allow_patterns=[name],
                                       revision=branch, parent_commit=head, commit_message="Stage " + name)
            head = commit.oid
        verify(api, repo, head, {name: row})
        return head
    if op != "finish":
        raise ValueError("Unknown operation")
    # Main receives one commit. Copy verified large objects by immutable revision.
    root, head, files = Path(q["folder"]), q["head"], q["files"]
    verify(api, repo, head, files)
    current = api.repo_info(repo, revision="main").sha
    if current != q["base"]:
        # Recover a final commit whose response was lost. Never overwrite a moved main.
        import hashlib
        data = (root / q["index"]).read_bytes()
        index = api.get_paths_info(repo, [q["index"]], revision=current)
        if not index or index[0].blob_id != hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest():
            raise ValueError("Remote main changed. Review before publishing.")
        verify(api, repo, current, files)
        return current
    ops = [CommitOperationCopy(src_path_in_repo=name, path_in_repo=name, src_revision=head) for name in files]
    ops.extend(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(root / path))
               for name, path in q["metadata"].items())
    commit = api.create_commit(repo, operations=ops, revision="main", parent_commit=current,
                               commit_message="Publish reviewed MagicQuant release")
    verify(api, repo, commit.oid, files)
    return commit.oid


def main():
    import huggingface_hub as hub
    from huggingface_hub.utils._runtime import is_xet_available
    from huggingface_hub.constants import ENDPOINT
    if ENDPOINT.rstrip("/") != "https://huggingface.co":
        raise ValueError("Streaming supports the official Hugging Face endpoint only")
    if tuple(map(int, hub.__version__.split(".")[:2])) < (2, 8) or not is_xet_available():
        raise RuntimeError("Use huggingface_hub 2.8+ with hf_xet enabled and hf auth login")
    print(json.dumps(execute(json.load(sys.stdin), hub.HfApi(token=True))))


if __name__ == "__main__":
    main()
