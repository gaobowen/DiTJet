from dataclasses import dataclass
from pathlib import Path

MIB = 1024**2
# Device targets leave space outside PyTorch for the CUDA context and libraries.
VRAM_PROFILES = {"7g": 7 * 1024 - 640, "14g": 14 * 1024 - 640, "open": None}
MODES = ("int8", "fp8", "w6a8", "bf16")
TEXT_MODES = (*MODES, "int4")
DIT_MODES = (*MODES, "mixed-int4")
INT8_KERNELS = ("auto", "torch", "fused", "gemm")
FASTH3 = "fasth3-omniref-r2v"
DENOISERS = ("h3", FASTH3, "h3-convrot")
SAMPLERS = ("auto", "euler", "res20", "pdd8")
VIDEO_DECODERS = ("h3", "sol-int8")


@dataclass(frozen=True)
class Options:
    width: int = 512
    height: int = 288
    frames: int = 124
    steps: int | None = None
    seed: int = 42
    quantization: str = "int8"
    text_quantization: str = "bf16"
    vram_mib: int | None = None
    reserve_mib: int = 1536
    prefetch: bool = True
    adaln_cache: bool = True
    tile: int = 256
    scratch: Path | None = None
    reference_image_short_edge: int | None = None
    full_verify: bool = False
    int8_cache: Path | None = None
    int8_kernel: str = "auto"
    denoiser: str = "h3"
    sampler: str = "auto"
    weights_dir: Path = Path("models/h3-comparison")
    video_decoder: str = "h3"
    fused_rope: bool = False
    refine_steps: int = 0
    refine_sigma: float = 0.2
    refmod_cache: Path | None = None
    qkv_chunk: int = 0
    ref_kv_blocks: int = 0
    ref_kv_interval: int = 2
    int4_edge_blocks: int = 4
    joint_kv: bool = False
    feature_threshold: float = 0.0
    fast_ffn: bool = False
    fast_attention: bool = False
    motion_guard: bool = False
    token_recompute: bool = False
    token_history: str | None = None
    compact_weights: bool = False
    detail_guard: bool = False
    vram_profile: str | None = None
    transition_guard: bool = False
    face_guard: Path | None = None

    @property
    def adaptive(self):
        return self.vram_profile is not None and self.denoiser == "h3" and self.sampler == "res20"

    def __post_init__(self):
        if self.vram_profile is not None and self.vram_profile not in VRAM_PROFILES:
            raise ValueError("Unknown VRAM profile")
        limit = VRAM_PROFILES.get(self.vram_profile)
        if limit is not None and self.vram_mib not in (None, limit):
            raise ValueError("vram_mib conflicts with the selected VRAM profile")
        if self.vram_mib is None and self.vram_profile != "open":
            object.__setattr__(self, "vram_mib", limit or 7168)

        if self.video_decoder not in VIDEO_DECODERS:
            raise ValueError("Unknown H3 video decoder")
        if self.refine_steps < 0 or not 0 < self.refine_sigma < 1:
            raise ValueError("Require refine_steps >= 0 and 0 < refine_sigma < 1")
        if self.refine_steps and self.denoiser == FASTH3:
            raise ValueError("FastH3 requires exactly eight PDD passes. Use H3 for refinement.")
        if self.denoiser not in DENOISERS or self.sampler not in SAMPLERS:
            raise ValueError("Unknown H3 denoiser or sampler")
        if self.sampler == "auto":
            default = {"h3": "euler", FASTH3: "pdd8", "h3-convrot": "res20"}
            object.__setattr__(self, "sampler", default[self.denoiser])
        if (self.sampler == "pdd8") != (self.denoiser == FASTH3):
            raise ValueError("FastH3 OmniRef and its pdd8 sampler must be used together")
        if self.denoiser != "h3":
            if self.int8_cache is not None or self.quantization != "int8":
                raise ValueError("ConvRot is already INT8. Omit int8_cache and use int8.")
            if self.reference_image_short_edge is None:
                object.__setattr__(self, "reference_image_short_edge", 512)
        # As in Diffusers H3, steps counts the terminal zero as a grid node.
        fixed = {"res20": 21, "pdd8": 9}.get(self.sampler)
        if self.steps is None:
            object.__setattr__(self, "steps", fixed or 50)
        elif fixed and self.steps != fixed:
            raise ValueError(f"{self.sampler} requires {fixed} grid nodes including zero")
        if not 0 <= self.feature_threshold <= 1:
            raise ValueError("feature_threshold must be between 0 and 1")
        if self.feature_threshold and (self.denoiser != "h3" or self.sampler != "res20"):
            raise ValueError("Feature reuse requires original H3 RES 20")
        if self.motion_guard and not self.feature_threshold:
            raise ValueError("Motion guard requires a positive feature_threshold")
        if self.compact_weights and (
            self.denoiser != "h3"
            or self.quantization not in ("mixed-int4", "int8")
            or self.int8_kernel == "gemm"
        ):
            raise ValueError(
                "Compact weights require H3 INT8 or mixed-int4 with an expansion kernel"
            )
        if self.detail_guard and not self.motion_guard:
            raise ValueError("Detail guard requires motion_guard")
        if self.transition_guard and not self.token_recompute:
            raise ValueError("Transition protection requires token_recompute")
        if self.face_guard is not None and not self.transition_guard:
            raise ValueError("Face protection requires transition_guard")
        if self.token_recompute and not self.motion_guard:
            raise ValueError("Token recomputation requires motion_guard")
        if self.token_recompute:
            if self.token_history is None:
                object.__setattr__(self, "token_history", "int8")
            if self.token_history not in ("int8", "bf16"):
                raise ValueError("Expected int8 or bf16 token history")
        elif self.token_history is not None:
            raise ValueError("Token history requires token_recompute")
        if (self.fast_ffn or self.fast_attention) and self.denoiser != "h3":
            raise ValueError("Fused FFN and Q/K normalization require original H3")
        if self.int8_kernel not in INT8_KERNELS:
            raise ValueError(f"int8_kernel must be one of {INT8_KERNELS}")
        if self.int4_edge_blocks < 0:
            raise ValueError("int4_edge_blocks must be nonnegative")
        if self.joint_kv and self.denoiser != "h3":
            raise ValueError("Joint planning requires original H3 projections")
        if self.quantization not in DIT_MODES:
            raise ValueError(f"quantization must be one of {DIT_MODES}")
        if self.text_quantization not in TEXT_MODES:
            raise ValueError(f"text_quantization must be one of {TEXT_MODES}")
        if self.qkv_chunk < 0 or self.ref_kv_blocks < 0 or self.ref_kv_interval < 2:
            raise ValueError(
                "Require nonnegative qkv_chunk and ref_kv_blocks, ref_kv_interval >= 2"
            )
        if (self.qkv_chunk or self.ref_kv_blocks) and self.denoiser != "h3":
            raise ValueError(
                "Chunking and reference KV reuse require separate H3 Q/K/V projections"
            )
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
        if self.reserve_mib <= 0 or (
            self.vram_mib is not None and self.reserve_mib >= self.vram_mib
        ):
            raise ValueError("require 0 < reserve_mib < vram_mib")
        if not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")

    @property
    def aligned_frames(self) -> int:
        return self.frames + (5 - self.frames) % 17
