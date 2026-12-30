"""Only audited, pinned local data files are inputs to inference."""

import hashlib
import json
import os
import stat
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path

from .config import FASTH3, VIDEO_DECODERS, Options

MANIFEST = json.loads(files("ditjet").joinpath("h3_manifest.json").read_text("utf8"))
SOL = {
    "repo": "Comfy-Org/MiniMax-H3",
    "revision": "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
    "filename": "vae/minimax_h3_sol_vae_int8_convrot.safetensors",
    "size": 1988306504,
    "sha256": "a742069ba173bc3aba64cf8d8289d073e0818f2753f2fc2768f0342645089682",
}
EXPORTS = {
    FASTH3: {
        "repo": "FastVideo/FastH3-Omni-Comfy",
        "revision": "82eff2a6eee6c962846879f4bab52610a4df24d3",
        "filename": "diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors",
        "size": 22213723064,
        "sha256": "851b2dc9670ed864b7f1e951ac9da047d83b1c04ded9bfcc1a9e5bba0ee33f80",
    },
    "h3-convrot": {
        "repo": "Comfy-Org/MiniMax-H3",
        "revision": "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
        "filename": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "size": 20970379616,
        "sha256": "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
    },
}


def extra_weights(denoiser, video_decoder):
    if video_decoder not in VIDEO_DECODERS:
        raise ValueError("Unknown H3 video decoder")
    selected = {}
    if denoiser != "h3":
        selected["denoiser"] = EXPORTS[denoiser]
    if video_decoder == "sol-int8":
        selected["video_decoder"] = SOL
    return selected


def required_files(workflow: str, denoiser="h3") -> dict:
    if denoiser != "h3" and (denoiser not in EXPORTS or workflow != "ref2va"):
        raise ValueError("ConvRot denoisers require the ref2va workflow and reference inputs")
    if workflow == "all":
        return MANIFEST["files"].copy()
    if workflow not in ("t2va", "fl2va", "ref2va"):
        raise ValueError(f"Unknown H3 workflow {workflow}")
    skip = "transformer/" if workflow == "ref2va" else "transformer_ref/"
    expected = {p: info for p, info in MANIFEST["files"].items() if not p.startswith(skip)}
    if denoiser != "h3":
        # Only the architecture config is used from the original Ref2VA denoiser.
        expected = {
            k: v
            for k, v in expected.items()
            if not k.startswith("transformer_ref/") or k == "transformer_ref/config.json"
        }
    return expected


def _path(root: Path, name: str) -> Path:
    path = root / name
    if path.is_symlink() or path.parent.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Refusing linked model path: {path}")
    return path


def _identity(path: Path, info: dict):
    try:
        s = path.lstat()
    except FileNotFoundError:
        s = None
    if s is None or not stat.S_ISREG(s.st_mode) or s.st_size != info["size"]:
        raise ValueError(f"Missing or incomplete H3 file: {path}. Run ditjet download.")
    return [info["sha256"], s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _check(path: Path, info: dict):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}. Replace the damaged file.")


def _cache_path(root: Path, revision=None, exclude=()) -> Path | None:
    # A model directory can come from someone else. Never accept receipts from it.
    if os.name != "posix":
        return None
    try:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        directory = base / "ditjet" / "verified-v1"
        if not base.is_absolute() or any(
            directory.resolve().is_relative_to(p) for p in (root, *exclude)
        ):
            return None
        directory.mkdir(mode=0o700, exist_ok=True, parents=True)
        s = directory.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
            return None
        key = hashlib.sha256(
            os.fsencode(root) + b"\0" + (revision or MANIFEST["revision"]).encode()
        ).hexdigest()
        return directory / f"{key}.json"
    except (OSError, RuntimeError):
        return None


def _read_cache(path):
    if path is not None:
        try:
            s = path.lstat()
            if stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid() and not s.st_mode & 0o077:
                entries = json.loads(path.read_bytes())
                if isinstance(entries, dict):
                    return entries
        except (OSError, ValueError, RecursionError):
            pass
    return {}


def _save_cache(path, entries):
    if path is None:
        return
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            staging = Path(temp) / "verified.json"
            staging.write_text(json.dumps(entries))
            staging.chmod(0o600)
            staging.replace(path)
    except OSError:
        # A read-only cache must not prevent verified files from loading.
        pass


def verify(
    root: Path,
    workflow: str,
    *,
    reuse: bool = False,
    denoiser="h3",
    video_decoder="h3",
    weights_dir=Options.weights_dir,
) -> dict:
    """Hash every file unless inference explicitly permits prior local verification."""
    root = root.resolve()
    expected = required_files(workflow, denoiser)
    # Prevent optional tokenizer/config files from changing how the loaders behave.
    for folder in {root / Path(name).parent for name in expected if "/" in name}:
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"Missing or unsafe H3 directory: {folder}")
        for path in folder.iterdir():
            name = path.relative_to(root).as_posix()
            if name not in expected and name not in MANIFEST["files"]:
                raise ValueError(f"Unexpected model file: {path}")
    extras = extra_weights(denoiser, video_decoder)
    if not extras:
        return _verify_files(root, expected, _cache_path(root), reuse)

    directory = Path(weights_dir).resolve()
    base = _verify_files(root, expected, _cache_path(root, exclude=(directory,)), reuse)
    for name, export in extras.items():
        extra_cache = _cache_path(directory, export["revision"], (root,))
        start = time.perf_counter()
        extra = _verify_files(directory, {export["filename"]: export}, extra_cache, reuse)
        base[name] = {**extra, "seconds": time.perf_counter() - start}
        for key in ("hashed_files", "hashed_bytes", "cache_hits", "cached_bytes"):
            base[key] += extra[key]
    return base


def _verify_files(root, expected, cache, reuse):
    prior = _read_cache(cache)
    identities = {k: _identity(_path(root, k), v) for k, v in expected.items()}
    # Always rehash small configs and tokenizer inputs. A cache hit is only for
    # an unchanged shard and the exact digest in this version of the manifest.
    pending = [
        k
        for k, identity in identities.items()
        if not (reuse and k.endswith(".safetensors") and prior.get(k) == identity)
    ]
    workers = min(len(pending), os.cpu_count() or 1, 6)
    try:
        if pending:
            pending.sort(key=lambda k: expected[k]["size"], reverse=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(lambda k: _check(root / k, expected[k]), pending):
                    pass
        # A file may have changed while another shard was being hashed.
        for k, identity in identities.items():
            if _identity(_path(root, k), expected[k]) != identity:
                raise ValueError(f"Model file changed during verification: {k}")
    except (ValueError, OSError):
        # A full rescan may discover silent corruption even when stat metadata
        # did not change. Do not let the next generation reuse that receipt.
        if prior:
            _save_cache(cache, {k: v for k, v in prior.items() if k not in pending})
        raise
    verified = {k: v for k, v in identities.items() if k.endswith(".safetensors")}
    if any(prior.get(k) != v for k, v in verified.items()):
        _save_cache(cache, {**prior, **verified})
    hashed = sum(expected[k]["size"] for k in pending)
    return {
        "workers": workers,
        "hashed_files": len(pending),
        "hashed_bytes": hashed,
        "cache_hits": len(expected) - len(pending),
        "cached_bytes": sum(v["size"] for v in expected.values()) - hashed,
    }


def download(
    root: Path, workflow: str, *, denoiser="h3", video_decoder="h3", weights_dir=Options.weights_dir
):
    from huggingface_hub import hf_hub_download

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for name in required_files(workflow, denoiser):
        target = _path(root, name)
        if not target.exists():
            hf_hub_download(
                repo_id=MANIFEST["repo"],
                filename=name,
                revision=MANIFEST["revision"],
                local_dir=root,
            )
    for export in extra_weights(denoiser, video_decoder).values():
        directory = Path(weights_dir).resolve()
        if not _path(directory, export["filename"]).exists():
            hf_hub_download(
                repo_id=export["repo"],
                revision=export["revision"],
                filename=export["filename"],
                local_dir=directory,
            )
    return verify(
        root, workflow, denoiser=denoiser, video_decoder=video_decoder, weights_dir=weights_dir
    )
