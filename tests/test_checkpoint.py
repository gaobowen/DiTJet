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


def test_convrot_receipt_is_scoped_and_omits_unused_shards(checkpoint, tmp_path, monkeypatch):
    from ditjet.checkpoint import EXPORTS
    from ditjet.config import FASTH3

    root = tmp_path / "export"
    info = EXPORTS[FASTH3]
    path = root / info["filename"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"data")
    monkeypatch.setitem(info, "size", 4)
    monkeypatch.setitem(info, "sha256", hashlib.sha256(b"data").hexdigest())
    (checkpoint / "transformer_ref/weights.safetensors").unlink()

    def check(reuse=True):
        return verify(checkpoint, "ref2va", denoiser=FASTH3, weights_dir=root, reuse=reuse)

    first = check()
    assert first["denoiser"]["hashed_bytes"] == 4
    assert check()["denoiser"]["cache_hits"] == 1
    assert check(False)["denoiser"]["hashed_files"] == 1
    monkeypatch.setitem(info, "revision", "different")
    assert check()["denoiser"]["cache_hits"] == 0
    assert check()["cache_hits"] == 2
    monkeypatch.setenv("XDG_CACHE_HOME", str(checkpoint))
    assert check()["cache_hits"] == 0
    monkeypatch.setenv("XDG_CACHE_HOME", str(root))
    assert check()["cache_hits"] == 0
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path.write_bytes(b"junk")
    with pytest.raises(ValueError, match="SHA-256"):
        check()
    path.unlink()
    path.symlink_to(checkpoint / "text_encoder/weights.safetensors")
    with pytest.raises(ValueError, match="linked"):
        check()


def test_export_download_and_verify_cli(checkpoint, tmp_path, monkeypatch, capsys):
    import huggingface_hub

    from ditjet.checkpoint import EXPORTS
    from ditjet.config import FASTH3

    weights = tmp_path / "exports"
    entry = EXPORTS[FASTH3]
    monkeypatch.setitem(entry, "size", 4)
    monkeypatch.setitem(entry, "sha256", hashlib.sha256(b"test").hexdigest())
    args = ["--denoiser", FASTH3, "--model-dir", str(checkpoint), "--weights-dir", str(weights)]
    assert main(["download", *args, "--dry-run"]) == 0
    assert entry["revision"] in capsys.readouterr().out
    assert not weights.exists()
    calls = []

    def fetch(repo_id, revision, filename, local_dir):
        calls.append((repo_id, revision, filename))
        target = local_dir / filename
        target.parent.mkdir(parents=True)
        target.write_bytes(b"test")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    assert main(["download", *args]) == 0
    assert calls == [(entry["repo"], entry["revision"], entry["filename"])]
    assert main(["verify", *args]) == 0
    assert main(["verify", *args, "--workflow", "t2va"]) == 1
    assert main(["verify", "--workflow", "all", "--model-dir", str(checkpoint)]) == 0


def test_separate_sol_receipt(checkpoint, tmp_path, monkeypatch):
    from ditjet.checkpoint import EXPORTS, SOL

    # Same repo revision. Checking one export must retain the other receipt.
    weights = tmp_path / "export"
    for data, item in zip((b"video", b"dit"), (SOL, EXPORTS["h3-convrot"])):
        p = weights / item["filename"]
        p.parent.mkdir(parents=True)
        p.write_bytes(data)
        monkeypatch.setitem(item, "size", len(data))
        monkeypatch.setitem(item, "sha256", hashlib.sha256(data).hexdigest())

    def check():
        return verify(
            checkpoint,
            "ref2va",
            denoiser="h3-convrot",
            video_decoder="sol-int8",
            weights_dir=weights,
            reuse=True,
        )

    assert check()["video_decoder"]["hashed_files"] == 1
    second = check()
    assert second["video_decoder"]["cache_hits"] == second["denoiser"]["cache_hits"] == 1
    (weights / SOL["filename"]).write_bytes(b"VIDEO")
    with pytest.raises(ValueError, match="SHA-256"):
        check()


def test_sol_dry_run_and_profile_guard(checkpoint, tmp_path, capsys):
    from ditjet.checkpoint import SOL
    from ditjet.config import FASTH3

    weights = tmp_path / "sol"
    args = [
        "--model-dir",
        str(checkpoint),
        "--weights-dir",
        str(weights),
        "--video-decoder",
        "sol-int8",
        "--denoiser",
        FASTH3,
    ]
    assert main(["download", *args, "--dry-run"]) == 0
    assert SOL["repo"] + "@" + SOL["revision"] in capsys.readouterr().out
    assert not weights.exists()
    assert (
        main(
            [
                "generate",
                *args,
                "--prompt",
                "x",
                "--output",
                str(tmp_path / "out.mp4"),
                "--profile",
                str(weights / "unsafe.json"),
            ]
        )
        == 1
    )
    assert "profile" in capsys.readouterr().err
    assert not weights.exists()
