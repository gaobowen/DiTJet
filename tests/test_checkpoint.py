import hashlib
from pathlib import Path

import pytest

from ditjet import Options
from ditjet.checkpoint import MANIFEST, required_files, verify
from ditjet.cli import main


def test_locked_files_and_workflows():
    base = required_files("t2va")
    ref = required_files("ref2va")
    assert base == required_files("fl2va")
    assert not any(x.startswith("transformer_ref/") for x in base)
    assert not any(x.startswith("transformer/") for x in ref)
    assert base | ref == required_files("all")
    assert len([p for p in base.keys() - ref.keys() if p.endswith(".safetensors")]) == 14
    assert len([p for p in ref.keys() - base.keys() if p.endswith(".safetensors")]) == 14
    for path, info in (base | ref).items():
        assert not Path(path).is_absolute() and ".." not in Path(path).parts
        assert path == "LICENSE" or path.endswith((".safetensors", ".txt", ".json"))
        assert len(bytes.fromhex(info["sha256"])) == 32


def test_verification(tmp_path, monkeypatch):
    root = tmp_path / "model"
    path = root / "transformer" / "weights.safetensors"
    path.parent.mkdir(parents=True)
    payload = b"test"
    monkeypatch.setitem(
        MANIFEST,
        "files",
        {
            "transformer/weights.safetensors": {
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        },
    )
    with pytest.raises(ValueError, match="Missing"):
        verify(root, "t2va")
    path.write_bytes(payload)
    verify(root, "t2va")
    path.write_bytes(b"evil")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(root, "t2va")
    path.unlink()
    outside = tmp_path / "outside"
    outside.write_bytes(payload)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="linked"):
        verify(root, "t2va")
    (path.parent / "unexpected.py").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        verify(root, "t2va")


def test_dry_run_without_download(tmp_path, capsys):
    target = tmp_path / "model"
    assert main(["download", "--dry-run", "--workflow", "all", "--model-dir", str(target)]) == 0
    assert "195.89 GiB" in capsys.readouterr().out
    assert not target.exists()


@pytest.mark.parametrize(
    "bad",
    [
        {"width": 511},
        {"height": 0},
        {"tile": 64},
        {"frames": 346},
        {"steps": 1},
        {"reserve_mib": 8192},
        {"text_quantization": "invalid"},
        {"reference_image_short_edge": 513},
    ],
)
def test_invalid_options(bad):
    with pytest.raises(ValueError):
        Options(**bad)
    assert Options(frames=120).aligned_frames == 124


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "h3"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    files = {}
    for component in ("transformer", "transformer_ref", "text_encoder"):
        for filename in ("weights.safetensors", "config.json"):
            path = root / component / filename
            path.parent.mkdir(exist_ok=True, parents=True)
            raw = b"data" if filename.endswith(".safetensors") else b"{}"
            path.write_bytes(raw)
            files[path.relative_to(root).as_posix()] = {
                "size": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
    monkeypatch.setitem(MANIFEST, "files", files)
    return root


def test_cache_reuse_across_workflows_and_forced_recheck(checkpoint, monkeypatch):
    first = verify(checkpoint, "t2va", reuse=True)
    assert (first["cache_hits"], first["hashed_bytes"]) == (0, 12)
    hit = verify(checkpoint, "fl2va", reuse=True)
    assert (hit["cache_hits"], hit["cached_bytes"], hit["hashed_bytes"]) == (2, 8, 4)
    assert verify(checkpoint, "ref2va", reuse=True)["cache_hits"] == 1
    assert verify(checkpoint, "all", reuse=True)["cache_hits"] == 3
    assert verify(checkpoint, "all")["hashed_bytes"] == 18
    monkeypatch.setitem(MANIFEST, "revision", "changed")
    assert verify(checkpoint, "all", reuse=True)["cache_hits"] == 0


def test_same_size_replacement_restored_mtime_and_modified_manifest(checkpoint, monkeypatch):
    import os

    verify(checkpoint, "all")
    name = "transformer/weights.safetensors"
    path = checkpoint / name
    before = path.stat()
    temp = path.with_suffix(".new")
    temp.write_bytes(b"evil")
    os.utime(temp, ns=(before.st_atime_ns, before.st_mtime_ns))
    temp.replace(path)
    with pytest.raises(ValueError, match="SHA-256"):
        verify(checkpoint, "t2va", reuse=True)
    path.write_bytes(b"data")
    assert verify(checkpoint, "t2va", reuse=True)["cache_hits"] == 1
    monkeypatch.setitem(MANIFEST["files"][name], "sha256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        verify(checkpoint, "t2va", reuse=True)


def test_untrusted_or_incomplete_receipts_rehash(checkpoint, monkeypatch):
    from ditjet.checkpoint import _cache_path

    verify(checkpoint, "all")
    receipt = _cache_path(checkpoint)
    receipt.write_text("{")
    assert verify(checkpoint, "t2va", reuse=True)["cache_hits"] == 0
    receipt.chmod(0o666)
    assert verify(checkpoint, "t2va", reuse=True)["cache_hits"] == 0
    monkeypatch.setenv("XDG_CACHE_HOME", str(checkpoint))
    assert verify(checkpoint, "t2va", reuse=True)["cache_hits"] == 0
    assert not (checkpoint / "ditjet").exists()


def test_concurrent_change_never_publishes_receipt(checkpoint, monkeypatch):
    import ditjet.checkpoint as cp

    original = cp._check

    def changed(path, info):
        original(path, info)
        if path.name == "weights.safetensors":
            path.write_bytes(b"evil")

    monkeypatch.setattr(cp, "_check", changed)
    with pytest.raises(ValueError, match="changed during verification"):
        verify(checkpoint, "all", reuse=True)
    assert not cp._cache_path(checkpoint).exists()


def test_cache_hit_still_checks_directory_and_file_type(checkpoint):
    verify(checkpoint, "t2va")
    path = checkpoint / "text_encoder" / "weights.safetensors"
    path.unlink()
    path.symlink_to(checkpoint / "transformer" / "weights.safetensors")
    with pytest.raises(ValueError, match="linked"):
        verify(checkpoint, "t2va", reuse=True)
    (checkpoint / "transformer" / "unexpected.json").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        verify(checkpoint, "t2va", reuse=True)


def test_failed_rescan_invalidates_matching_receipts(checkpoint, monkeypatch):
    import ditjet.checkpoint as cp

    verify(checkpoint, "all")
    original = cp._check

    def corrupt(path, info):
        if path.suffix == ".safetensors":
            raise ValueError("SHA-256 mismatch")
        original(path, info)

    monkeypatch.setattr(cp, "_check", corrupt)
    with pytest.raises(ValueError, match="SHA-256"):
        verify(checkpoint, "all")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(checkpoint, "all", reuse=True)
