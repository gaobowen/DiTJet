from dataclasses import dataclass
from pathlib import Path

MIB = 1024**2
MODES = ("int8", "fp8", "w6a8", "bf16")
INT8_KERNELS = ("auto", "torch", "fused", "gemm")


@dataclass(frozen=True)
class Options:
    width: int = 512
    height: int = 288
    frames: int = 124
    steps: int = 50
    seed: int = 42
    quantization: str = "int8"
    text_quantization: str = "bf16"
    vram_mib: int = 7168
    reserve_mib: int = 1536
    prefetch: bool = True
    adaln_cache: bool = True
    tile: int = 256
    scratch: Path | None = None
    reference_image_short_edge: int | None = None
    full_verify: bool = False
    int8_cache: Path | None = None
    int8_kernel: str = "auto"

    def __post_init__(self):
        if self.int8_kernel not in INT8_KERNELS:
            raise ValueError(f"int8_kernel must be one of {INT8_KERNELS}")
        if self.quantization not in MODES:
            raise ValueError(f"quantization must be one of {MODES}")
        if self.text_quantization not in MODES:
            raise ValueError(f"text_quantization must be one of {MODES}")
        if any(d < 32 or d % 32 for d in (self.width, self.height)):
            raise ValueError("width and height must be positive multiples of 32")
        if not 1 / 4 <= self.width / self.height <= 4:
            raise ValueError("aspect ratio must be between 1:4 and 4:1")
        if not 120 <= self.frames <= self.aligned_frames <= 360:
            raise ValueError("frames must fall within 5–15 s at 24 fps after alignment (120–345)")
        if self.steps < 2:
            raise ValueError("steps must include at least one evaluation and the terminal zero")
        if self.tile < 96 or self.tile % 32:
            raise ValueError("tile must be a multiple of 32 and larger than the 64px overlap")
        edge = self.reference_image_short_edge
        if edge is not None and (edge < 32 or edge % 32):
            raise ValueError("reference_image_short_edge must be a positive multiple of 32")
        if not 0 < self.reserve_mib < self.vram_mib:
            raise ValueError("require 0 < reserve_mib < vram_mib")
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")

    @property
    def aligned_frames(self) -> int:
        return self.frames + (5 - self.frames) % 17
