"""Measure device headroom and stream frozen sequential blocks through bounded buffers."""

import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .config import MIB


def available_bytes():
    free, total = torch.cuda.mem_get_info()
    # WSL can report the OS paging budget instead of physical free VRAM.
    smi = Path("/usr/lib/wsl/lib/nvidia-smi")
    if smi.is_file():
        try:
            raw = subprocess.check_output(
                [str(smi), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            )
            free = min(free, min(int(n) for n in raw.splitlines()) * MIB)
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    return free, total


@dataclass(frozen=True)
class Plan:
    resident: int
    swapped: int
    slots: int
    slot_bytes: int
    budget: int


def plan_blocks(sizes: list[int], budget: int, prefetch: bool) -> Plan:
    total = sum(sizes)
    if not sizes or total <= budget:
        return Plan(len(sizes), 0, 0, 0, budget)
    if max(sizes) > budget:
        raise RuntimeError(
            f"Not enough free VRAM for a block ({max(sizes, default=0) / MIB:.0f} MiB) "
            f"after reserve ({budget / MIB:.0f} MiB left). Close GPU apps or use lower precision."
        )
    # Only the swapped suffix must fit a slot. A large resident layer should
    # not reduce the available space twice more by inflating both swap slots.
    for slots in (2, 1) if prefetch else (1,):
        prefix, largest = total, 0
        for resident in reversed(range(len(sizes))):
            prefix -= sizes[resident]
            largest = max(largest, sizes[resident])
            if prefix + slots * largest <= budget:
                return Plan(resident, len(sizes) - resident, slots, largest, budget)
    raise AssertionError("A single slot must fit the largest block")


def _tensors(block):
    for module in block.modules():
        for storage in (module._parameters, module._buffers):
            for key, value in storage.items():
                if value is not None:
                    yield storage, key, value


def _aligned(t):
    return (t.nbytes + 255) // 256 * 256


def block_bytes(block):
    return sum(_aligned(t) for _, _, t in _tensors(block))


def _record_peaks(report, device):
    # Per-block counters share the CUDA allocator with the enclosing stage.
    # Keep the high-water mark across resets, including setup and inter-block work.
    stats = torch.cuda.memory_stats_as_nested_dict(device)
    for kind in ("allocated", "reserved"):
        key = f"peak_{kind}_mib"
        peak = stats[f"{kind}_bytes"]["all"]["peak"]
        report[key] = max(report.get(key, 0), round(peak / MIB, 2))
    return stats["allocated_bytes"]["all"]


class _Slot:
    """One GPU buffer and, for async copies, one page-locked staging buffer."""

    def __init__(self, size, device, stream):
        self.gpu = torch.empty(size, device=device, dtype=torch.uint8)
        self.host = torch.empty(size, pin_memory=True, dtype=torch.uint8) if stream else None
        self.stream = stream
        self.ready = None
        self.used = None

    def load(self, block, stats):
        # Do not refill pinned memory while DMA still reads it.
        if self.ready is not None:
            self.ready.synchronize()
        offset = 0
        self.bindings = []
        stream = self.stream or torch.cuda.current_stream()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        if self.used is not None:
            stream.wait_event(self.used)
        with torch.cuda.stream(stream):
            if self.host is None:
                start.record()
            for mapping, name, tensor in _tensors(block):
                view = self.gpu[offset : offset + tensor.nbytes].view(tensor.dtype).view_as(tensor)
                if self.host is not None:
                    self.host[offset : offset + tensor.nbytes].view(tensor.dtype).view_as(
                        tensor
                    ).copy_(tensor)
                else:
                    view.copy_(tensor)
                self.bindings.append((mapping, name, tensor, view))
                offset += _aligned(tensor)
            if self.host is not None:
                start.record()
                self.gpu[:offset].copy_(self.host[:offset], non_blocking=True)
            end.record()
        self.ready = end
        stats["copies"].append((start, end))
        stats["bytes"] += offset

    def bind(self):
        torch.cuda.current_stream().wait_event(self.ready)
        for mapping, name, original, view in self.bindings:
            mapping[name] = (
                nn.Parameter(view, requires_grad=False)
                if isinstance(original, nn.Parameter)
                else view
            )

    def release(self):
        self.used = torch.cuda.current_stream().record_event()
        for mapping, name, original, _ in self.bindings:
            mapping[name] = original
        self.bindings = []


@contextmanager
def stream_blocks(blocks, device, options, report, *, reserve=None):
    """A stage owns its blocks. Resident modules are discarded at stage exit."""
    if device.type == "cpu":
        yield
        return
    torch.cuda.empty_cache()
    free, _ = available_bytes()
    limit = options.vram_mib * MIB - torch.cuda.memory_allocated()
    budget = min(limit, free) - (reserve or options.reserve_mib) * MIB
    sizes = [block_bytes(block) for block in blocks]
    plan = plan_blocks(sizes, budget, options.prefetch)
    stream = torch.cuda.Stream() if plan.slots == 2 else None
    try:
        slots = [_Slot(plan.slot_bytes, device, stream) for _ in range(plan.slots)]
    except RuntimeError as exc:
        if not stream or not any(x in str(exc).lower() for x in ("pin", "host", "memory")):
            raise
        plan = plan_blocks(sizes, budget, False)
        slots = [_Slot(plan.slot_bytes, device, None)]
        report["fallback"] = "synchronous copy"
    report["plan"] = asdict(plan)
    report["resident_weight_bytes"] = sum(sizes[: plan.resident])
    if plan.slots == 2:
        stream.wait_stream(torch.cuda.current_stream())
    stats = [{"copies": [], "runs": [], "bytes": 0, "peak": 0, "extra": 0} for _ in blocks]
    handles = []

    def attach(i, block):
        layer = stats[i]
        index = i - plan.resident
        slot = slots[index % plan.slots] if index >= 0 else None

        def before(module, args):
            if slot:
                if plan.slots == 1 or i == 0:
                    slot.load(module, layer)
                slot.bind()
                if plan.slots == 2 and i + 1 < len(blocks):
                    slots[(index + 1) % 2].load(blocks[i + 1], stats[i + 1])
            layer["entry"] = _record_peaks(report, device)["current"]
            torch.cuda.reset_peak_memory_stats(device)
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            layer["runs"].append((event, torch.cuda.Event(enable_timing=True)))

        def after(module, args, output):
            if layer["runs"]:
                layer["runs"][-1][1].record()
                peak = _record_peaks(report, device)["peak"]
                layer["peak"] = max(layer["peak"], peak)
                layer["extra"] = max(layer["extra"], peak - layer["entry"])
            if slot and getattr(slot, "bindings", None):
                slot.release()
            if i == 0 and plan.resident and plan.slots == 2 and output is not None:
                # Overlap the first upload with the resident prefix too.
                slots[0].load(blocks[plan.resident], stats[plan.resident])

        if slot is None:
            block.to(device)
        handles.append(block.register_forward_pre_hook(before))
        handles.append(block.register_forward_hook(after, always_call=True))

    try:
        for i, block in enumerate(blocks):
            attach(i, block)
        yield
        torch.cuda.synchronize()
        report["layers"] = [
            {
                "layer": i,
                "weight_bytes": sizes[i],
                "calls": len(s["runs"]),
                "peak_allocated_mib": round(s["peak"] / MIB, 2),
                "peak_extra_mib": round(s["extra"] / MIB, 2),
                "h2d_bytes": s["bytes"],
                "h2d_ms": sum(a.elapsed_time(b) for a, b in s["copies"]),
                "compute_ms": sum(a.elapsed_time(b) for a, b in s["runs"]),
            }
            for i, s in enumerate(stats)
        ]
        report["swap_h2d_bytes"] = sum(s["h2d_bytes"] for s in report["layers"])
        report["swap_h2d_ms"] = sum(s["h2d_ms"] for s in report["layers"])
    finally:
        for handle in handles:
            handle.remove()
        if stream:
            stream.synchronize()


@contextmanager
def stage(name, report, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    record = report[name] = {}
    start = time.perf_counter()
    try:
        yield record
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize()
            _record_peaks(record, device)
        record["seconds"] = round(time.perf_counter() - start, 3)
