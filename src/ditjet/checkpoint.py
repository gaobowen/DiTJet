"""Only audited, pinned local data files are inputs to inference."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

MANIFEST = json.loads(files("ditjet").joinpath("h3_manifest.json").read_text("utf8"))


def required_files(workflow: str) -> dict:
    if workflow == "all":
        return MANIFEST["files"].copy()
    if workflow not in ("t2va", "fl2va", "ref2va"):
        raise ValueError(f"Unknown H3 workflow {workflow}")
    skip = "transformer/" if workflow == "ref2va" else "transformer_ref/"
    return {p: info for p, info in MANIFEST["files"].items() if not p.startswith(skip)}


def _path(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink() or path.parent.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Refusing linked model path: {path}")
    return path


def _check(path: Path, info: dict):
    if not path.is_file() or path.stat().st_size != info["size"]:
        raise ValueError(f"Missing or incomplete H3 file: {path}. Run ditjet download.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}. Replace the damaged file.")


def verify(root: Path, workflow: str):
    root = root.resolve()
    expected = required_files(workflow)
    # Prevent optional tokenizer/config files from changing how the loaders behave.
    for folder in {root / Path(name).parent for name in expected if "/" in name}:
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"Missing or unsafe H3 directory: {folder}")
        for path in folder.iterdir():
            if path.relative_to(root).as_posix() not in expected:
                raise ValueError(f"Unexpected model file: {path}")
    for name, info in expected.items():
        _check(_path(root, name), info)


def download(root: Path, workflow: str):
    from huggingface_hub import hf_hub_download

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name, info in required_files(workflow).items():
        target = _path(root, name)
        if target.exists():
            _check(target, info)
            continue
        hf_hub_download(
            repo_id=MANIFEST["repo"],
            filename=name,
            revision=MANIFEST["revision"],
            local_dir=root,
        )
        _check(_path(root, name), info)
