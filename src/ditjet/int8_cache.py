"""Per-block, mmap-backed INT8 and INT4 data derived from verified H3 checkpoints."""

import hashlib
import json
import mmap
import os
import stat
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from .checkpoint import MANIFEST
from .quant import INT4_GROUP, PackedLinear, linear_layers, projection_mode


def _stamp(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError(f"Unsafe block cache file: {path}")
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _checksum(path):
    # Files written within a single filesystem clock tick can have identical
    # stat fields. Check the derived bytes too, without copying entire shards.
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        return zlib.crc32(data)


def projection_layouts(blocks):
    """Snapshot only names and shapes before model modules are replaced."""
    return tuple(
        tuple(
            (name, (layer.out_features, layer.in_features))
            for name, _, _, layer in linear_layers(block)
        )
        for block in blocks
    )


class BlockCache:
    """Each component and source revision gets an independent cache namespace."""

    def __init__(self, directory, component, *, mode="int8", rebuild=False, compact=False):
        if component not in ("transformer", "transformer_ref", "text_encoder"):
            raise ValueError(f"Unknown cache component: {component}")
        source = {k: v for k, v in MANIFEST["files"].items() if k.startswith(component + "/")}
        # Bump the schema if rounding, packing, or module traversal changes.
        allowed = ("int8", "int4" if component == "text_encoder" else "mixed-int4")
        if mode not in allowed:
            raise ValueError("Unsupported block cache format")
        self.mode = mode
        fmt = "int8-row-v1" if mode == "int8" else f"int4-group{INT4_GROUP}-v1"
        if mode == "mixed-int4":
            fmt = f"attn-int8-row-ff-int4-group{INT4_GROUP}-ls2-v1"
        self.compact = compact
        if compact:
            fmt += "-escape7-t512-scale513-v1"
        schema = [fmt, MANIFEST["revision"], component, source, str(torch.__version__)]
        self.key = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
        self.root = Path(directory) / f"{component}-{self.key}"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        s = self.root.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
            raise ValueError(f"Use a private, user-owned block cache directory: {self.root}")
        self.rebuild = rebuild
        self.stats = {"hits": 0, "built": 0, "file_bytes": 0}

    def _load(self, path, layout):
        receipt = path.with_suffix(".json")
        _stamp(receipt)
        stamp = _stamp(path)
        record = json.loads(receipt.read_bytes())
        if not isinstance(record, list) or record[:-1] != [self.key, path.name, stamp]:
            return None
        if record[-1] != _checksum(path):
            return None
        weights = load_file(path, device="cpu", backend="mmap")
        count = 0
        for name, shape in layout:
            packed, scale = weights[name + ".packed"], weights[name + ".scale"]
            int4 = projection_mode(self.mode, name) == "int4"
            groups = (shape[1] + INT4_GROUP - 1) // INT4_GROUP if int4 else 1
            width = groups * INT4_GROUP // 2 if int4 else shape[1]
            dtype = torch.uint8 if int4 else torch.int8
            if self.compact and not int4 and packed.dtype == torch.uint8:
                from .transport import TILE

                n = shape[0] * width
                if (
                    n % TILE
                    or packed.ndim != 1
                    or not n // 8 * 7 + n // TILE * 4 <= packed.numel() < n
                ):
                    return None
            elif packed.shape != (shape[0], width) or packed.dtype != dtype:
                return None
            binned = int4 and self.compact and scale.dtype == torch.int16
            if scale.shape != (shape[0], groups) or not (binned or scale.dtype == torch.float32):
                return None
            count += 2
        if count != len(weights) or _stamp(path) != stamp:
            return None
        return weights

    def _read(self, item):
        i, layout = item
        path = self.root / f"{i:04d}.safetensors"
        try:
            data = self._load(path, layout)
            if data is not None:
                return data, path.stat().st_size
        except (KeyError, OSError, ValueError, SafetensorError, RecursionError):
            pass
        return None, 0

    def read_blocks(self, blocks, indices=None):
        return self.read_layouts(projection_layouts(blocks), indices)

    def read_layouts(self, layouts, indices=None):
        if self.rebuild:
            return [None] * (len(layouts) if indices is None else len(indices))
        with ThreadPoolExecutor(max_workers=min(os.cpu_count() or 1, 4)) as pool:
            items = enumerate(layouts) if indices is None else ((i, layouts[i]) for i in indices)
            entries = list(pool.map(self._read, items))
        self.stats["hits"] = sum(data is not None for data, _ in entries)
        self.stats["file_bytes"] = sum(size for _, size in entries)
        return [data for data, _ in entries]

    def write(self, i, block):
        path = self.root / f"{i:04d}.safetensors"
        data = {}
        for name, layer in block.named_modules():
            if isinstance(layer, PackedLinear) and layer.mode == projection_mode(self.mode, name):
                data[name + ".packed"] = layer.packed
                data[name + ".scale"] = layer.scale
        # A crash between the two atomic replacements gives a cache miss.
        with tempfile.TemporaryDirectory(dir=self.root) as temp:
            tmp = Path(temp) / "weights"
            save_file(data, tmp)
            tmp.chmod(0o600)
            crc = _checksum(tmp)
            tmp.replace(path)
            stamp = _stamp(path)
            tmp.write_text(json.dumps([self.key, path.name, stamp, crc]))
            tmp.chmod(0o600)
            tmp.replace(path.with_suffix(".json"))
        self.stats["built"] += 1
        self.stats["file_bytes"] += stamp[2]
        # Remap new entries immediately to bound anonymous RAM on the first run.
        return load_file(path, device="cpu", backend="mmap")
