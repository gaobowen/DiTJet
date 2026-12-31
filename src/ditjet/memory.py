"""Measure device headroom and stream frozen sequential blocks through bounded buffers."""

import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .config import MIB, VRAM_PROFILES


@contextmanager
def allocator_limit(options, device):
    """Scope a device profile to this request, preserving a stricter caller cap."""
    limit = VRAM_PROFILES.get(options.vram_profile)
    if limit is None:
        yield
        return
    total = torch.cuda.get_device_properties(device).total_memory
    previous = torch.cuda.get_per_process_memory_fraction(device)
    fraction = min(previous, limit * MIB / total)
    if fraction < previous:
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    try:
        yield
    finally:
        if fraction < previous:
            torch.cuda.set_per_process_memory_fraction(previous, device)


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
    resident_indices: tuple[int, ...] | None = None
    kv_blocks: int = 0
    kv_bytes: int = 0
    ff_bytes: int = 0  # FFN partition within a single pipelined slot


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


def plan_joint(sizes, budget, prefetch, requested, bytes_per_kv):
    """Admit KV and weights together, accounting for the actual largest swap.

    H3 has one block size per precision. Enumerate both populations, including
    non-prefix placements, to minimize swapped bytes at a given cache depth.
    """
    if not 0 <= requested <= len(sizes) or (requested and bytes_per_kv <= 0):
        raise ValueError("Invalid joint KV request")
    if not sizes or max(sizes) > budget:
        return plan_blocks(sizes, budget, prefetch)
    if sum(sizes) <= budget:
        # Never introduce a CPU swap just to admit optional snapshots.
        count = min(requested, (budget - sum(sizes)) // max(1, bytes_per_kv))
        return Plan(
            len(sizes), 0, 0, 0, budget, tuple(range(len(sizes))), count, count * bytes_per_kv
        )
    largest = max(sizes)
    large = [i for i, size in enumerate(sizes) if size == largest]
    small = [i for i, size in enumerate(sizes) if size != largest]
    # Pinning every large layer may enable two small slots even if two
    # large ones would not fit.
    double = 2 * largest
    if small:
        double = min(double, len(large) * largest + 2 * max(sizes[i] for i in small))
    slots = 2 if prefetch and budget >= double else 1
    # Also handle atypical heterogeneous checkpoints using original-order
    # prefixes within each set. Never assume the smaller blocks are identical.
    candidates = []
    for n in range(len(large) + 1):
        used = n * largest
        if used > budget:
            break
        for m in range(len(small) + 1):
            if m:
                used += sizes[small[m - 1]]
            if used > budget:
                break
            slot = largest if n < len(large) else max(sizes[i] for i in small[m:])
            left = budget - used - slots * slot
            if left >= 0:
                count = min(requested, left // max(1, bytes_per_kv))
                candidates.append((used, count, slot, n, m))
    # Keep double buffering if possible. Allow the KV cache to displace at
    # most one smallest block relative to the best zero-KV placement.
    floor = max(row[0] for row in candidates) - min(sizes)
    _, count, slot, n, m = max(
        (row for row in candidates if row[0] >= floor),
        key=lambda row: (row[1], row[0], -row[2]),
    )
    resident = tuple(sorted(large[:n] + small[:m]))
    return Plan(
        len(resident),
        len(sizes) - len(resident),
        slots,
        slot,
        budget,
        resident,
        count,
        count * bytes_per_kv,
    )


def plan_compact(sizes, budget, prefetch, requested, bytes_per_kv, span=None):
    """Pack uneven transport blocks without displacing the active KV prefix.

    Each possible slot size forces all larger blocks to stay resident.
    Fill the remaining space with always-called layers before gated ones.
    """
    if not sizes or sum(sizes) <= budget or max(sizes) > budget:
        return plan_joint(sizes, budget, prefetch, requested, bytes_per_kv)
    if not 0 <= requested <= len(sizes) or (requested and bytes_per_kv <= 0):
        raise ValueError("Invalid joint KV request")

    def hot(i):
        return span is None or not span[0] <= i < span[1]

    order = sorted(range(len(sizes)), key=lambda i: (hot(i), sizes[i]), reverse=True)
    for slots in (2, 1) if prefetch else (1,):
        choices = []
        for limit in set(sizes):
            resident = {i for i, size in enumerate(sizes) if size > limit}
            left = budget - slots * limit - sum(sizes[i] for i in resident)
            if left < 0:
                continue
            count = min(requested, left // max(1, bytes_per_kv))
            left -= count * bytes_per_kv
            for i in order:
                if i not in resident and sizes[i] <= left:
                    resident.add(i)
                    left -= sizes[i]
            # Middle groups can skip up to five out of twenty passes.
            benefit = sum(sizes[i] * (4 if hot(i) else 3) for i in resident)
            choices.append((count, benefit, -limit, tuple(sorted(resident))))
        if choices:
            count, _, neg, indices = max(choices)
            return Plan(
                len(indices),
                len(sizes) - len(indices),
                slots,
                -neg,
                budget,
                indices,
                count,
                count * bytes_per_kv,
            )
    raise AssertionError("One slot must fit the largest block")


def weight_budget(options, reserve=None):
    torch.cuda.empty_cache()
    free, total = available_bytes()
    limit = options.vram_mib * MIB
    if options.vram_profile:
        limit = min(limit, round(torch.cuda.get_per_process_memory_fraction() * total))
    limit -= torch.cuda.memory_allocated()
    return min(limit, free) - (reserve or options.reserve_mib) * MIB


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
    """A GPU buffer with event-protected staging for asynchronous transfers."""

    def __init__(self, size, device, stream, *, staging=None, alternate=None):
        self.gpu = torch.empty(size, device=device, dtype=torch.uint8)
        self.host = staging
        self.alternate = alternate
        self.previous = None
        if stream and self.host is None:
            self.host = torch.empty(size, pin_memory=True, dtype=torch.uint8)
        self.stream = stream
        self.ready = None
        self.used = None
        self.bindings = []

    def load(self, block, stats, *, tensors=None):
        # Do not refill pinned memory while DMA still reads it.
        pending = self.ready
        if self.alternate is not None:
            self.host, self.alternate = self.alternate, self.host
            pending, self.previous = self.previous, self.ready
        if pending is not None:
            pending.synchronize()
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
            for mapping, name, tensor in _tensors(block) if tensors is None else tensors:
                view = self.gpu[offset : offset + tensor.nbytes].view(tensor.dtype).view_as(tensor)
                if self.host is None:
                    view.copy_(tensor)
                else:
                    self.host[offset : offset + tensor.nbytes].view(tensor.dtype).view_as(
                        tensor
                    ).copy_(tensor)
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


def _split_weights(block):
    """Capture CPU bindings before either partition enters the GPU slot."""
    ff = list(_tensors(block.ff))
    keys = {(id(m), k) for m, k, _ in ff}
    head = [item for item in _tensors(block) if (id(item[0]), item[1]) not in keys]
    return head, ff


def _slots(plan, device, stream):
    if not plan.ff_bytes:
        return [_Slot(plan.slot_bytes, device, stream) for _ in range(plan.slots)]
    # Two alternating CPU areas per partition let the host prepare the
    # next layer while DMA still reads this one. Only one GPU copy lives.
    front = plan.slot_bytes - plan.ff_bytes
    a, b = (torch.empty(plan.slot_bytes, pin_memory=True, dtype=torch.uint8) for _ in range(2))
    return [
        _Slot(front, device, stream, staging=a[:front], alternate=b[:front]),
        _Slot(plan.ff_bytes, device, stream, staging=a[front:], alternate=b[front:]),
    ]


def _upload_residents(blocks, indices, sizes, device, report, expansions):
    """Coalesce the one-time upload, rotating two pinned buffers even without swaps."""
    start = time.perf_counter()
    size = max(sizes[i] for i in indices)
    try:
        staging = [torch.empty(size, pin_memory=True, dtype=torch.uint8) for _ in range(2)]
    except RuntimeError as exc:
        if not any(x in str(exc).lower() for x in ("pin", "host", "memory")):
            raise
        report["resident_fallback"] = "pageable upload"
        return False
    stream = torch.cuda.current_stream(device)
    pending = [None, None]
    stats = {"copies": [], "bytes": 0}
    for j, i in enumerate(sorted(indices)):
        lane = j % 2
        if pending[lane] is not None:
            pending[lane].synchronize()
        # Each block retains its own GPU allocation via the bound tensor views.
        # Only the two CPU staging areas are overwritten during initialization.
        slot = _Slot(sizes[i], device, stream, staging=staging[lane])
        slot.load(blocks[i], stats)
        slot.bind()
        if i in expansions:
            from .adaptive import expand_resident

            try:
                expand_resident(blocks[i], expansions[i])
            except (ImportError, RuntimeError) as exc:
                if any(layer.kernel != "auto" for layer in expansions[i]):
                    raise
                report["adaptive"]["expansion_fallback"] = type(exc).__name__
                del expansions[i]
        pending[lane] = slot.ready
        del slot
    for event in pending:
        if event is not None:
            event.synchronize()
    report["resident_upload"] = {
        "bytes": stats["bytes"],
        "h2d_ms": sum(a.elapsed_time(b) for a, b in stats["copies"]),
        "seconds": round(time.perf_counter() - start, 4),
    }
    return True


@contextmanager
def stream_blocks(
    blocks, device, options, report, *, reserve=None, placement=None, reuse_span=None, history=None
):
    """A stage owns its blocks. Resident modules are discarded at stage exit."""
    if device.type == "cpu":
        yield
        return
    sizes = [block_bytes(block) for block in blocks]
    if placement is None:
        headroom = report["features"]["input_bytes"] if reuse_span is not None else 0
        plan = plan_blocks(sizes, weight_budget(options, reserve) - headroom, options.prefetch)
    else:
        plan = placement
    split = bool(plan.ff_bytes)
    stream = torch.cuda.Stream() if plan.slots == 2 or split else None
    try:
        slots = _slots(plan, device, stream)
    except RuntimeError as exc:
        if not stream or not any(x in str(exc).lower() for x in ("pin", "host", "memory")):
            raise
        from dataclasses import replace

        split, stream = False, None
        fallback = plan_blocks(sizes, plan.budget - plan.kv_bytes, False)
        plan = replace(
            fallback, budget=plan.budget, kv_bytes=plan.kv_bytes, kv_blocks=plan.kv_blocks
        )
        slots = [_Slot(plan.slot_bytes, device, None)]
        report["fallback"] = "synchronous copy"
    report["plan"] = asdict(plan)
    resident = set(range(plan.resident) if plan.resident_indices is None else plan.resident_indices)
    swaps = [i for i in range(len(blocks)) if i not in resident]
    positions = {i: j for j, i in enumerate(swaps)}
    parts = {i: _split_weights(blocks[i]) for i in swaps} if split else None

    def segment(i):
        if reuse_span is None:
            return 0
        return sum(i >= boundary for boundary in reuse_span)

    # Only steps explicitly known to run every group can safely prefetch
    # across boundaries. Keep the conservative path for arbitrary wrappers.
    conditional = report.get("features", {}).get("conditional_steps")
    guarded = set()
    if stream:
        for j, i in enumerate(swaps):
            predecessor = swaps[j - 1] if j else 0
            if i != 0 and segment(predecessor) == segment(i):
                guarded.add(i)
    preloaded = guarded
    dense = set(swaps) - {0}
    if conditional is not None:
        report["cross_group_prefetches"] = 0

    report["resident_weight_bytes"] = sum(sizes[i] for i in resident)
    expansions = {}
    if "adaptive" in report and options.prefetch and resident:
        from .adaptive import expansion_plan, free_bytes

        spare = free_bytes(plan, sizes)
        features = report.get("features", {})
        tokens = features.get("tokens", {})
        if tokens.get("storage") == "pinned":
            # Leave a contiguous replay-sized gap. A few cached projections
            # can otherwise force allocator retries during selective updates.
            spare = max(0, spare - features["input_bytes"] - tokens["staging_bytes"])
            if split and history is not None:
                # Admit one high-priority projection if it fits half of
                # the remaining room. Spend whole rows on device history.
                _, hot = expansion_plan(blocks, resident, spare // 2, reuse_span, first_only=True)
                spare -= history.promote(spare - hot)
        expansions, _ = expansion_plan(blocks, resident, spare, reuse_span)
    uploaded = (
        placement is not None
        and options.prefetch
        and resident
        and _upload_residents(blocks, resident, sizes, device, report, expansions)
    )
    if "adaptive" in report:
        if not uploaded:
            expansions = {}
        growth = sum(block_bytes(blocks[i]) - sizes[i] for i in expansions)
        report["adaptive"].update(
            weight_staging_bytes=(2 if split else plan.slots if stream else 0) * plan.slot_bytes,
            expanded_layers=sorted(expansions),
            expanded_projections=sum(map(len, expansions.values())),
            expansion_growth_bytes=growth,
            resident_device_bytes=report["resident_weight_bytes"] + growth,
        )
    if stream:
        stream.wait_stream(torch.cuda.current_stream())
    stats = [{"copies": [], "runs": [], "bytes": 0, "peak": 0, "extra": 0} for _ in blocks]
    handles = []

    def load(i, part=None):
        if part is None:
            slots[positions[i] % plan.slots].load(blocks[i], stats[i])
        else:
            slots[part].load(blocks[i], stats[i], tensors=parts[i][part])

    def load_block(i):
        if split:
            load(i, 0)
            load(i, 1)
        else:
            load(i)

    def attach(i, block):
        layer = stats[i]
        index = positions.get(i, -1)
        slot = slots[index % plan.slots] if index >= 0 else None
        nxt = swaps[index + 1] if 0 <= index < len(swaps) - 1 else None

        def before_ff(module, args):
            # H3 has already consumed both norms and attention. Overwrite
            # only those bytes while the current FFN is still executing.
            slot.release()
            if nxt in preloaded:
                load(nxt, 0)
            slots[1].bind()

        def before(module, args):
            nonlocal preloaded
            if i == 0 and conditional is not None and stream:
                step = len(layer["runs"]) + 1
                preloaded = guarded if step in conditional else dense
                report["cross_group_prefetches"] += len(preloaded) - len(guarded)
            if slot:
                if i not in preloaded:
                    load_block(i)
                slot.bind()
                if not split and nxt in preloaded:
                    load(nxt)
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
            if slot and split and output is not None:
                slots[1].release()
                if nxt in preloaded:
                    load(nxt, 1)
            elif slot:
                for active in slots if split else [slot]:
                    if active.bindings:
                        active.release()
            if i == 0 and slot is None and swaps and swaps[0] in preloaded and output is not None:
                # Overlap the first upload with the resident prefix too.
                load_block(swaps[0])

        if slot and split:
            handles.append(block.ff.register_forward_pre_hook(before_ff))
        if slot is None and not uploaded:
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
        if "adaptive" in report:
            report["adaptive"]["saved_expansions"] = sum(
                len(modules) * max(0, len(stats[i]["runs"]) - 1)
                for i, modules in expansions.items()
            )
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
