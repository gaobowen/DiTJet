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
