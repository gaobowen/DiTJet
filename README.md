# DiTJet

DiTJet runs MiniMax H3 locally on a single NVIDIA GPU. It uses PyTorch, Transformers
and the MiniMax H3 blocks in Diffusers. No ComfyUI installation, plugin manager,
custom model code or inference server is required.

## Install

Use Python 3.12 on Linux or WSL2 and a BF16-capable NVIDIA GPU. Install the CUDA
build of PyTorch first. The commands below use the CUDA 12.8 wheels.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e '.[dev]'
ditjet doctor
```

Select the device **before** starting Python. On a shared server, first check
the assigned card with `nvidia-smi -i 4` and set
`export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)`
for physical GPU 4. The one visible device is logical `cuda:0` inside the process.

## Weights

Review the [MiniMax H3 model license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
The code in this repository is MIT licensed. Weights are distributed separately.
Configure any required HTTP(S) proxy in the download process environment.
DiTJet does not load shell commands or credentials from a project file.

```bash
ditjet download --workflow all --dry-run
ditjet download --workflow all
ditjet verify --workflow all
```

The default location is `models/MiniMax-H3`. Set `--model-dir` to override it.
The complete Diffusers checkpoint is about **195.89 GiB**. It contains both the
`transformer` and `transformer_ref` partitions plus the shared conditioner, VAEs,
schedulers, tokenizer and processor. For just text and keyframes use `--workflow
t2va` (134.16 GiB). For just references use `--workflow ref2va`. Both reuse
already verified files. The original duplicate layouts and Python scripts in
the model repository are not needed.

The package includes a [file manifest](src/ditjet/h3_manifest.json) pinned to
a specific Hub commit. Keep model component directories free of other files.
Only local Safetensors data is loaded with fixed model classes.

Download, `ditjet verify` and `ditjet generate --full-verify` always check SHA-256
for every selected file, using up to six workers. Normal generation still
hashes all configs, tokenizer files, new shards and changed shards. On Linux
and WSL it can reuse previous SHA-256 results for unchanged Safetensors files.
The private cache is under `$XDG_CACHE_HOME/ditjet/verified-v1` (by default
`~/.cache/ditjet/verified-v1`). A receipt is tied to the model path, revision,
expected digest, device, inode, size, modification time and change time. If
the cache is unavailable or invalid, verification falls back to hashing.

Use `--full-verify` for untrusted storage or to detect corruption that leaves
filesystem metadata unchanged. The profile's `verify` stage includes the
number of files and bytes actually hashed and the number reused.

## Generate

The default is one 512 × 288 video with 124 frames at 24 fps, stereo audio,
a 50-point noise schedule and a fixed seed. A schedule includes the terminal
zero, so the model runs 49 denoising passes. The output MP4 and profile must
be new files outside the model directory.

```bash
HF_HUB_OFFLINE=1 ditjet generate \
  --prompt "A red fox trots across a shallow stream. Water ripples and splashes around its paws. Natural forest ambience." \
  --output outputs/fox.mp4 --profile outputs/fox.json \
  --vram-mib 7168 --reserve-mib 1536 --quantization int8 \
  --scratch .ditjet/scratch
```

- For a start or end frame, add `--image first.png` or `--last-image last.png`, or both.
- For reference conditioning use ordered `--reference image=subject.png`,
  `--reference video=motion.mp4` or `--reference audio=voice.wav` entries. Audio
  needs an image or video. References use the second transformer partition
  and cannot be combined with start or end frames.
- H3 normally resizes the shorter edge of reference images to 2048 pixels.
  For low VRAM try `--reference-image-short-edge 512`. Smaller reference images
  reduce vision tokens and memory use and may lose fine detail. This option
  leaves video references, keyframes and output dimensions unchanged.
- `--width` and `--height` must be multiples of 32. `--frames` is rounded up to
  the next `17n + 5` value. Accepted requests are 120–345 frames.
- To use more of a 40 GiB card, try `--vram-mib 35840 --reserve-mib 6144`.
  Larger canvases and references require more activation memory.

### FastH3 OmniRef and RES 20

The default remains 49 Euler passes. Use `--sampler res20` for 20 multistep
updates on H3. Use `--denoiser fasth3-omniref-r2v` for FastVideo's distilled
reference model. It automatically selects eight PDD steps. Omit `--steps`
for both fixed schedules. The internal node counts are 21 and 9 respectively.
FastH3 and RES require different sampling rules and cannot be combined.

```bash
ditjet download --denoiser fasth3-omniref-r2v --dry-run
ditjet download --denoiser fasth3-omniref-r2v
prompt="A red fox walks through a stream, splashing water with its paws."
ditjet generate --denoiser fasth3-omniref-r2v --reference image=subject.png \
  --prompt "$prompt" --vram-mib 6528 --output outputs/fast.mp4 --profile outputs/fast.json

# RES uses the original H3 checkpoint. Reuse the INT8 block cache if available.
ditjet download --workflow ref2va
ditjet generate --sampler res20 --reference image=subject.png \
  --reference-image-short-edge 512 --int8-cache .ditjet/int8-cache \
  --prompt "$prompt" --vram-mib 6528 --output outputs/res.mp4 --profile outputs/res.json
```

The Python API accepts `Options(denoiser="fasth3-omniref-r2v")` or
`Options(sampler="res20", reference_image_short_edge=512)` in the same
`generate(..., references=["image=subject.png"], options=...)` call.
For the other pinned H3 INT8 export, use `--denoiser h3-convrot` with
`download`, `verify` or `generate`. Its default sampler is RES 20.

Both ConvRot variants require references and default to a 512 px reference
short edge. They already contain packed INT8 projections. Omit `--int8-cache`.
The CLI reads their pinned files from `--weights-dir` (default
`models/h3-comparison`) and shared H3 components from `--model-dir`.
Only `transformer_ref/config.json` is needed from the original denoiser.
An existing full H3 installation works without removing anything.

FastH3 currently supports dense attention below 12,288 packed tokens.
The limit includes conditioning inputs. Reduce resolution, reference size
or clip length if it is exceeded. The profile reports the packed length.
The first check hashes the entire export and stores a separate receipt
outside both model directories. Inspect `stages.verify.denoiser` for
per-export time, bytes and hits. To rescan the selected files explicitly,
use `ditjet verify --denoiser fasth3-omniref-r2v`.

### P0 options for H3 RES 20

The four controls below are opt-in. They draw on the
[reference encoding](https://github.com/MieMieeeee/ComfyUI-Mie-Tela#create-and-reuse-a-refmod)
and [tuning options](https://github.com/MieMieeeee/ComfyUI-Mie-Tela#performance-and-precision-tuning)
in Mie-Tela. DiTJet implements them directly in its H3 backend. Use original
H3 weights and input media. The cache format is private to DiTJet.

```bash
ditjet generate --sampler res20 --reference image=subject.png \
  --reference-image-short-edge 512 --vram-mib 6528 --seed 42 \
  --int8-cache .ditjet/int8-cache --text-quantization int4 \
  --refmod-cache .ditjet/refmod --qkv-chunk 4096 \
  --ref-kv-blocks 8 --ref-kv-interval 2 \
  --prompt "$prompt" --output outputs/p0.mp4 --profile outputs/p0.json
```

* **RefMod** caches clean, normalized image, video and audio VAE latents per
  reference before request-specific noise. Reuse the directory across prompts
  and seeds. Input media is still required for preprocessing and Qwen vision.
  The key covers the preprocessed content, H3 revision, library versions,
  tiling and encoder settings. All hits skip loading both VAE encoders.
  Private entries contain a checksum and safetensors data. Protect these files
  like the input media. Deleting them discards the cache. `--full-verify`
  rebuilds requested entries.
* **QKV chunking** bounds the rows of each projection and attention query
  batch. Each query sees every key and value. Full K/V and output buffers
  remain live. Smaller chunks can cost throughput and change rounding.
  Fix the chunk size for comparisons. Zero uses the original path when KV
  reuse is also off.
* **Reference KV** keeps the rotated keys and values of the packed reference
  rows for the first N DiT layers within a single generation. Text and
  generated rows are always recomputed. A refresh interval of two alternates
  writes and reads. A change in reference timestep or the start of refinement
  forces a refresh. Hidden states can depend on generated rows, so this is an
  approximation. It costs `2 × blocks × reference rows × attention width ×
  element bytes` on the GPU and can displace resident weights. Use
  `--ref-kv-blocks 0` to disable it. Both attention options require separate
  H3 projections. ConvRot exports are unsupported.
* **INT4 text** stores two signed weights per byte with a float32 scale per
  64 input channels. The Qwen language layers use W4A16. The vision encoder,
  embedding table and DiT keep their own precision. Triton unpacks and scales
  each matrix before a BF16 linear operation. A PyTorch fallback is available.
  `--int8-cache` also persists the 51 INT4 language blocks in a separate
  namespace (13.03 GiB). Without it, every request repacks the weights.

For measurements, use the same four controls with the benchmark harness.
It takes a plain image path and fixes the reference short edge at 512.

```bash
python benchmarks/r2v.py --recipe r2v --reference subject.png --allocator-mib 6528 \
  --refmod-cache .ditjet/refmod --text-quantization int4 --qkv-chunk 4096 \
  --ref-kv-blocks 8 --ref-kv-interval 2 --output outputs/p0-bench.mp4
```

Compare two profiles with `python benchmarks/compare.py --p0 before.json after.json`
and the matching MP4s. This permits differences in text precision and the
attention controls while checking input hashes, model, prompt, seed, sampler
and hardware. Inspect `stages.vae_encoder.refmod`, `stages.text_encoder.int4_cache`
and `stages["denoise.denoise"].reference_kv` for cache behavior.

### Mixed INT4 DiT and joint weight / reference KV planning

Two independent opt-ins extend original H3, including RES 20. Both work with
the earlier P0 controls. The default DiT precision is still INT8. ConvRot
exports already contain quantized weights and cannot use this policy.

```bash
ditjet prequantize --workflow ref2va --quantization mixed-int4 \
  --int4-edge-blocks 4 --int8-cache .ditjet/int8-cache
ditjet generate --sampler res20 --quantization mixed-int4 --int4-edge-blocks 4 \
  --int8-cache .ditjet/int8-cache --joint-kv --vram-mib 6528 \
  --refmod-cache .ditjet/refmod --text-quantization int4 \
  --qkv-chunk 4096 --ref-kv-blocks 8 --ref-kv-interval 2 \
  --reference image=benchmarks/references/person.png --reference-image-short-edge 512 \
  --prompt "The woman in <Picture 1> takes a sip from her mug." \
  --output outputs/person-mixed.mp4 --profile outputs/person-mixed.json
```

* **Layer policy.** The first and last four of H3's 50 DiT blocks use INT8.
  In the middle 42 blocks, Q/K/V and the attention output stay INT8 while
  both SwiGLU projections use signed 4-bit groups of 64. Each group gets
  two least-squares scale updates with re-rounding. Increasing
  `--int4-edge-blocks` protects more layers. Zero applies INT4 to every
  block's FFN. This setting leaves the prompt refiner, AdaLN, text encoder
  and VAEs under their existing precision controls.
* **Cache.** The edge blocks reuse INT8 entries. The mixed blocks use their
  own versioned, checksummed files keyed by source and block index, so
  changing the edge count can reuse all compatible files. Prequantization
  populates DiT files only. Warm the text and reference caches with a prior
  generation before timing. Inspect `int8_cache`, `mixed-int4_cache`,
  `int4_ffn_blocks` and `mixed-int4_calls` under `stages.denoise.denoise`.
* **Placement.** With `--joint-kv`, the planner accounts for reference rows,
  precision, actual block sizes and swap buffers before allocating KV.
  It can pin large blocks at either end to reduce both swap buffers. It
  prefers double buffering with prefetch, and admits as many requested KV
  blocks as possible while losing at most one smallest block's worth of
  resident weights against a zero-KV plan. If all weights fit, they remain
  resident. A smaller actual KV depth changes the approximate attention
  path. Check `reference_kv.blocks` and `plan.resident_indices` in each
  run. Without the flag, the original fixed KV count and prefix placement
  apply. The new planner also batches resident uploads through two reusable
  pinned buffers when prefetch is enabled. The profile separates
  `resident_upload` from repeated `swap_h2d_bytes`.
* **GEMM.** The existing `--int8-kernel` switch controls both W8A16 and W4A16.
  `gemm` forces the Triton BF16 tensor-core kernel with tile-local unpacking,
  FP32 accumulation and grouped tile ordering. Short, wide projections
  (up to 64 rows, at most 8192 outputs and K divisible by 256 with K ≥ 4096)
  split K into four parts with a deterministic reduction using at most
  8 MiB of temporary FP32 storage. `fused` expands the packed
  weights on the GPU for a BF16 linear operation. The FFN reuses that
  expansion across chunks of a single call. In `auto`, short, unshared
  projections can use the direct kernel while large or reused projections
  use the expansion path. `torch` selects the portable implementation.
  Compare `python benchmarks/int8.py --mode int8` and
  `python benchmarks/int8.py --mode int4` on one visible GPU. The error
  columns compare arithmetic on the same packed weights. Use the video
  scores to assess the effect of changing precision.

See [the matched test commands](benchmarks/references/README.md#mixed-dit-comparison)
and [A100 results](benchmarks/references/README.md#mixed-dit-results-on-a-single-a100).
In three uncapped reference cases the observed wall time fell by 5.6–6.7%.
At the 7 GiB target, denoising transfers fell by 30% with no consistent
end-to-end gain. The placement target alone does not enforce a process-wide
cap.

### Cross-step reuse, fused FFN and attention

All three switches default to off. For an original H3 RES 20 run, add any
combination of these flags to the mixed INT4 generation command above.

* `--feature-threshold 0.12` enables approximate reuse of the middle of
  the DiT on passes 6, 8, 10, 12 and 14 (one-based). With eight reference
  KV blocks the engine always runs blocks 1–8 and 47–50. A larger requested
  KV depth extends the protected prefix. On a hit it adds the previous
  full pass's middle-block residual to the **current** prefix output and
  skips both the middle blocks and their swap transfers. All 20 solver
  updates still run. Refinement passes always run the full stack.
* The gate samples up to 128 generated rows per modality and every 16th
  feature channel. Both video and audio must stay within the threshold
  for mean absolute change divided by previous mean absolute magnitude.
  A change in reference noise forces a full pass. The BF16 residual lives
  for one request and can reduce the number of resident weights. This
  approximation can change motion and appearance. Set the threshold to
  zero to disable it while retaining the two independent kernel options.
* `--fast-ffn` fuses the SwiGLU gate and multiplication in Triton and
  projects packed FFN chunks into the result buffer where possible.
* `--fast-attention` fuses Q/K RMS normalization and rotary embedding
  in Triton and writes K/V into the attention buffers. It works with
  `--qkv-chunk` and reference KV reuse. Queries retain access to all
  unmasked keys. This path handles RoPE itself.

Use `Options(sampler="res20", feature_threshold=0.12, fast_ffn=True,
fast_attention=True)` in Python. Inspect `features.hit_steps`,
`features.relative_l1`, `fast_ffn.fused_chunks` and
`fast_attention.norm_rope` under `stages.denoise.denoise` in the profile.
The recorded block interval `[first, stop)` is zero-based. See the
[paired benchmark and scoring guide](benchmarks/references/README.md#cross-step-reuse-and-fused-blocks).

### Motion protection for RES 20

Add `--motion-guard` to a run with a positive `--feature-threshold`. In
Python use `Options(sampler="res20", feature_threshold=0.12, motion_guard=True)`.
The switches for FFN and attention fusion remain independent.

With up to eight reference KV blocks this divides blocks 9–46 into three
groups (9–20, 21–34 and 35–46). Each group measures its own input drift
and may rerun even if the preceding group reused its residual. The guard
reduces the threshold according to depth, sampling phase and motion in
the previous full pass's clean video estimate. It separately checks local
features at active patches to catch small movements that can be lost in
global averages. It needs no extra weights or hand annotations.

This mode trades some speed and residual storage for a stricter reuse
decision. Moving boundaries and temporal changes are proxies for motion,
so inspect the rendered frames when contact or occlusion matters. Omitting
`--motion-guard` keeps the single fixed-threshold gate. Omitting both
options disables cross-step feature reuse.

Under `stages.denoise.denoise.features`, `motion` contains per-pass risk
and the zero-based peak latent cell in time, row, column order.
`groups[].decisions` records the effective limit, active-region drift
and the decision. `hit_steps` at the top level counts complete hits,
`partial_steps` lists partial hits and `skipped_calls` counts individual
block calls saved. See [motion protection tests and scoring](benchmarks/references/README.md#motion-aware-feature-reuse).

### Selective video token recomputation

For original H3 RES 20, add `--token-recompute` to
`--feature-threshold 0.12 --motion-guard`, or set `token_recompute=True`
on the guarded Python options. This experimental mode is off by default.
It trades additional history storage and a small amount of trajectory
drift for fewer query, output projection and FFN rows.

When local motion or upstream drift blocks reuse and a matching snapshot
is available, each layer in a selected group updates all prompt,
reference and audio rows plus a subset of the generated video. The
subset combines the motion peaks and their immediate
spatial and temporal neighbours with the top 1% of video rows by relative
feature change. It preserves row positions for RoPE and modulation.
Every query attends to the full sequence. Inactive video keys and values
come from the preceding full pass's per-layer attention inputs, and these
video rows receive the previous group residual. This is approximate.
Global vetoes, selections over one third of the video and unavailable
history keep the full group update. No benchmark boxes enter inference.

With selective updates enabled, `--token-history int8` (the default)
keeps at most one predicted group. The first prediction uses the previous
RES estimate. Subsequent ones compare recent local and upstream drift
with the next step's threshold. A miss runs the full group. For multiple
references the first eligible step and direct local vetoes always use
full updates when protection triggers. Only an upstream veto in the
last group can use selective replay, with a 3 × 5 × 5 spatiotemporal
neighbourhood instead of the usual 3 × 3 × 3.

The INT8 policy stores one BF16 peak per 128 activation channels.
It keeps the compressed history on device when the model fits. Otherwise
it uses pinned host memory up to the smaller of 3 GiB and 25% of available
RAM. A single compressed staging slot is allocated before placing weights
and KV. Replay prefetches only the next layer in the selected group.
Weight prefetch may cross a group boundary on guaranteed full passes.
With AdaLN caching and prefetch enabled, the INT8 policy also streams
the one-shot modulation projections through two reusable slots. This
overlaps staging and PCIe uploads without quantizing those projections
or writing persistent activation files. If two slots do not fit the
placement budget, table construction uses the original sequential path.
Use `--token-history bf16` to restore the previous all-group policy.
The policy changes history, protection and transfer scheduling.
DiT weight precision and the reference KV cache have separate controls.

Inspect `features.tokens` for history bytes, staging bytes, host transfers,
partial calls and saved query rows. The INT8 policy also records
`planned_groups` (one-based pass, zero-based group or null), `saved_layers`,
`prefetched_layers` and `dense_fallbacks`. Each partial decision records
video and total query counts. Layer call counts include these updates.
See the [cache comparison](benchmarks/references/README.md#compressed-activation-history)
and [original selective results](benchmarks/references/README.md#selective-token-recomputation).

### Compact weight transfers and local detail

Add `--compact-weights` to both prequantization and generation to
reduce repeated PCIe uploads of original H3 INT8 or mixed INT4 weights.
The option uses a separate versioned cache. An initial run can convert
verified ordinary packs in the same cache directory. Keep enough space
for both sets. Text, VAE, AdaLN and reference KV precision are unchanged.
Use the default `auto` kernel or select `fused` or `torch`. The direct
`gemm` kernel requires ordinary weight packs.

* An INT8 code in −63…63 uses seven bits. Other values go into a byte
  stream with a starting offset every 512 weights. A matrix keeps its
  original representation if packing would expand it. The CUDA kernel
  decodes escapes while expanding weights for BF16 multiplication.
* For INT4, the stored 16-bit index identifies the FP32 exponent and
  a shared rounding interval for products with 1, 3, 5 and 7. Products
  with 2, 4 and 6 follow by power-of-two scaling. The original FP32
  scales can change within an interval. Every resulting BF16 weight
  stays identical. Scales outside the supported range retain FP32.
* Use `--joint-kv` for placement based on the actual compressed layer
  sizes, reserving KV and swap slots and prioritizing always-used layers.
  `stages.denoise.denoise.compact_weights` counts packed projections
  and bytes saved in one copy. `swap_h2d_bytes` records actual repeated
  uploads. `resident_upload` covers the one-time resident weights.
* With compact weights, prefetch, the weight cache and AdaLN caching
  enabled, CPU validation overlaps the AdaLN projection uploads. The
  loader snapshots projection names and shapes before scheduling any
  reads. A missing or invalid pack is rebuilt after AdaLN preparation.
  Full verification bypasses this overlap. Compare `pack_read_seconds`
  with the remaining `pack_wait_seconds`. On this path
  `prepare_seconds` counts the wait and layer installation only.

For RES 20, `--detail-guard` is independent of weight packing. Add it to
`--feature-threshold 0.12 --motion-guard --token-recompute` to tighten
the first group's reuse gate when motion is concentrated near a strong
boundary. This can change the output and increase computation. Multiple
references keep the existing occlusion policy. No evaluation boxes or
reference-case names enter the denoiser.

See the [matched tests and hand crops](benchmarks/references/README.md#compact-weight-transport).

### Protecting a shot change

For H3 RES 20, enable `--transition-guard` with `--feature-threshold 0.12
--motion-guard --token-recompute`. In Python use `transition_guard=True`
with the corresponding reuse options. This is an opt-in quality setting.
You can keep `--detail-guard` and `--token-history int8` enabled.

The denoiser looks for a sustained change across most of the generated
video grid. Two consecutive clean estimates must agree within one latent
frame. At a confirmed cut, the first middle group can update the rows
around the edit and a ranked subset of the new shot. If the boundary
and the entire new shot fit in half the video rows, all of those rows
are updated without ranking. For longer shots, the ranking combines
similarity to first-shot patches, nearby matches and local feature drift
with matches to up to 512 visual reference tokens. A persistent reference
match gets a boost. When the quota allows, the selector keeps at least
one patch per 2 × 2 tile in every remaining frame. Inference needs no
face detector, decoded video, prompt tags or manual cut time.

Passes 8 and 12 protect layout and detail. On pass 10 the middle groups
can reuse residuals if all four estimates from passes 8 and 10 identify
exactly the same edit. Both local and global drift in the first group
must stay within 90% of its motion-adjusted limit. Each later group still
checks motion and requires reuse all the way through the preceding groups.
The INT8 cache skips rows guaranteed to be overwritten during replay.
If the confirmed boundary differs from the planned one, the partial
snapshot is discarded. Allocation still covers the worst case.

The detector targets a single hard cut, with at least five latent frames
per side and fifteen in total. Short shots, fades and multiple edits are
outside the tested scope. Inspect `features.transition` in the denoising
profile for predicted and confirmed zero-based latent positions, and
`features.groups[].decisions` for actual query counts and dense fallbacks.
`features.tokens` records omitted rows, invalidated steps and the bytes
saved by trimming each direction of the history transfer.
The [three-seed comparison](benchmarks/references/README.md#reference-aware-transition-replay)
reports decoded frame numbers, second-shot face and landmark scores,
hand and occlusion fidelity, and a two-person sparring check.

### Protecting a reference face after a cut

For Ref2VA, add `--face-guard models/quality/face_detection_yunet_2023mar.onnx`
to the transition settings above. The Python equivalent is
`face_guard=Path("models/quality/face_detection_yunet_2023mar.onnx")`.
Install the optional `face` extra for OpenCV and use the
[verified YuNet file](benchmarks/references/README.md#reproduce-one-pair).
DiTJet checks the local file before loading H3. No detector runs on
generated frames during inference.

This option targets cuts with strong motion and long second shots
already confirmed at pass 6. It uses the largest face relative to its
input image. Pass 8 can fully refresh the layout. Pass 10 retains
the motion and stability checks. Selective updates prioritize an
estimated face region and a second match elsewhere in the shot. Reused
patches can interpolate between neighbors from the preceding sampling
pass within the same latent frame. If the reference contains no detected
face, the existing transition policy stays active. The option is off by
default. Multi-person tracking and edits that move the subject far from
the original framing remain difficult.

See the [motion compensation benchmark](benchmarks/references/README.md#motion-compensated-face-protection)
for matched results and the difference between reference similarity,
center drift and fidelity to a full-compute control.

### Sol INT8 video decoding

Select `--video-decoder sol-int8` independently of the denoiser. The
[Sol workflow](https://github.com/sepiablue-ai/ComfyUI-FastH3-OmniRef-Accel/blob/main/workflows/fasth3_omniref_accel_sol.api.json)
uses a separate decoder on the final video latents. DiTJet keeps its own H3
reference encoder, eight FastH3 updates and audio path. The example isolates
the decoder at native resolution. It omits the workflow's staged resizing,
LBH upscaler, Real-ESRGAN and NVENC.

```bash
ditjet download --denoiser fasth3-omniref-r2v --video-decoder sol-int8
ditjet generate --denoiser fasth3-omniref-r2v --video-decoder sol-int8 \
  --reference image=subject.png --prompt "$prompt" --vram-mib 6528 \
  --output outputs/sol.mp4 --profile outputs/sol.json
```

The [INT8 ConvRot checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae)
adds 1.85 GiB under `--weights-dir`. Verification pins the file size,
revision and SHA-256. DiTJet reads only its decoder and post-quantization
weights. The [Sol architecture](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE)
uses 24 blocks with alternating 5 × 16 × 16 windows and shared tokens.
Windows of equal size run together without a padded attention mask. Sol
processes the entire clip, so activation memory grows with the clip size.
`--tile` still controls the H3 encoder. It has no effect on Sol decoding.

### Experimental H3 refinement and attention

The **Fine** experiment here combines H3 RES 20 with three additional Euler
passes at the same resolution. It uses the base checkpoint. We chose an
initial noise fraction of 0.2 and a linear schedule down to zero, inspired
by the [same-size refinement option in Mie-Tela](https://github.com/MieMieeeee/ComfyUI-Mie-Tela#sampling-settings).
Only generated video rows receive new noise and updates. The audio and
conditioning rows stay fixed. FastH3's distilled heads are limited to the
first eight passes, so select H3 for refinement.

```bash
ditjet generate --sampler res20 --fused-rope --refine-steps 3 --refine-sigma 0.2 \
  --reference image=subject.png --reference-image-short-edge 512 \
  --int8-cache .ditjet/int8-cache --vram-mib 6528 --prompt "$prompt" \
  --output outputs/fine.mp4 --profile outputs/fine.json
```

The optional `--fused-rope` path applies Q and K rotations together with
Triton before full SDPA. It keeps all video, text and audio tokens. This
is a CUDA optimization for dense attention. The model-specific sparse
backends described in [Ascend-H3](https://github.com/Huage001/Ascend-H3#models)
and Tela's Spark runtime are outside this experiment. Omit both refinement
arguments to test the attention change alone. The Python API accepts the
same options with underscores, e.g. `Options(sampler="res20", fused_rope=True,
refine_steps=3, refine_sigma=0.2, reference_image_short_edge=512)`.
Defaults keep the original decoder, attention processor and one sampling pass.

Profiles report total forward calls in `steps`, the first pass in `sigmas`
and the optional second schedule in `stages["denoise.denoise"].refinement`.
Use `python benchmarks/rope.py --output outputs/rope.json` on one visible
CUDA GPU to test paired rotary operations and rotation plus SDPA separately.
The benchmark checks exact BF16 outputs before timing each pair.

### Memory controls

Use `--vram-profile 7g`, `--vram-profile 14g` or `--vram-profile open`
to select a device target. The Python equivalent is
`Options(sampler="res20", vram_profile="14g")`. Without a profile the original
manual planning budget defaults to 7168 MiB.

| Device target | PyTorch allocation ceiling | Planning limit before the workspace reserve |
| --- | ---: | ---: |
| `7g` | 6,528 MiB | 6,528 MiB |
| `14g` | 13,696 MiB | 13,696 MiB |
| `open` | No additional limit | Visible device capacity |

Finite profiles leave 640 MiB for CUDA and other allocations outside PyTorch.
That allowance is an estimate. Check actual device use on your hardware.
DiTJet respects a tighter existing allocator limit, accounts for free VRAM
and restores the previous limit on exit. The CUDA allocator setting applies
to the process. Use one generation at a time on that device. The separate
`--reserve-mib` defaults to 1536 MiB inside the planning limit.
When the allocator uses fixed segments, streamed RES 20 requests
try to leave another 256 MiB for fragmentation while preserving
the selected KV depth. The profile records this separately as
`adaptive.allocator_margin_bytes`.

For the original H3 RES 20 backend, the profiles also enable adaptive
placement and chunking. For example, on a device with sufficient VRAM:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 ditjet generate \
  --sampler res20 --vram-profile 14g --seed 45 \
  --prompt "The woman in <Picture 1> lifts the yellow mug, sips and puts it down." \
  --reference image=benchmarks/references/person.png --reference-image-short-edge 512 \
  --int8-cache .ditjet/int8-cache --refmod-cache .ditjet/refmod \
  --text-quantization int4 --quantization mixed-int4 --int4-edge-blocks 4 \
  --compact-weights --joint-kv --ref-kv-blocks 8 --ref-kv-interval 2 \
  --fast-ffn --fast-attention --feature-threshold 0.12 --motion-guard \
  --token-recompute --token-history int8 --detail-guard \
  --output outputs/person-14g.mp4 --profile outputs/person-14g.json
```

- The single-pass text stack uses two streaming slots when prefetch and
  device memory permit. This avoids retaining text weights during the
  largest vision and text activations.
- With `--joint-kv --compact-weights` and prefetch, the H3 planner keeps
  the negotiated reference KV depth and considers a single GPU buffer
  split between pre-FFN weights and the FFN. Each partition can start its
  next transfer once the current block has finished reading it. The planner
  counts the two largest partitions separately, even when they belong to
  different blocks. The unsplit path remains available.
- When weights stream, the planner favors frequently used layers. It
  reserves an INT8 history staging slot, uses spare memory to retain the
  first layers of each predicted group and budgets BF16 expansions by
  their net growth. Read `features.tokens.prefix_layers`, `prefix_captures`
  and `prefix_replays` for GPU hits on a hybrid history. If everything
  fits, the whole history stays on the GPU.
- Two alternating page-locked CPU buffers serve all streamed layers.
  Events protect each partition until DMA finishes reading it. The split
  path has the same number of host staging buffers as the two-slot path.
  See `adaptive.weight_staging_bytes` for the logical staging size.
- Eligible resident projections expand once to BF16 during upload. Releasing
  the packed device allocation keeps only the extra BF16 bytes in the budget.
  Swapped matrices expire at the end of each block. The profile records
  packed upload bytes separately from `adaptive.resident_device_bytes`.
- QKV and FFN chunk sizes depend on the packed row count, projection widths
  and workspace. A positive `--qkv-chunk` sets an upper bound with a profile.
  Every query still attends to all keys. In `stages.denoise.denoise`, inspect
  `adaptive`, `features.tokens` and `plan` for actual placement and chunk sizes.

See the [joint scheduling benchmark](benchmarks/references/README.md#joint-scheduling)
for the three profiles, four scenes and post-cut reference scores.
The [earlier profile benchmark](benchmarks/references/README.md#adaptive-residency)
measures the initial adaptive placement and chunking changes.

The engine maps checkpoint shards and loads components by stage. It releases
the text encoder, runs the prompt projection and token refiner once, then
releases their weights before sizing the denoiser's resident layers. The
refined prompt belongs to one request. The engine precomputes AdaLN for the
actual video, audio and conditioning timesteps and transfers all modulation
rows for a step together. Use `--no-adaln-cache` to run the original projections.

The planner uses free memory and `--vram-mib` to choose a resident prefix and
one or two swap buffers. A second buffer enables asynchronous prefetch via
pinned host memory and a CUDA stream. Use `--no-prefetch` to force synchronous
copies. The manual `--vram-mib` budget controls placement only.
`--reserve-mib` leaves room for activations, conversions and workspaces.
Profiles report PyTorch peak allocation and reservation per stage. Each streamed
block records its weight size, CUDA timings, swap traffic and peak allocation.
`peak_extra_mib` measures the largest increase above the allocation at entry to
that block. Overlapping times are not additive.

The H3 denoiser uses chunked feed-forward evaluation. Video VAE tiling defaults
to 256 pixels with a 64-pixel overlap and H3's temporal chunking. Set
`--tile 192` to reduce spatial workspace. Smaller tiles can affect seam quality.
On a memory-constrained host, `--scratch` maps temporary compressed blocks
from disk. Allow roughly 30 GiB extra SSD space for INT8. These temporary
files are released between stages. Without scratch the compressed blocks
occupy host RAM.

The denoiser uses `--quantization int8` by default. The text encoder runs once
per request and streams its original weights with `--text-quantization bf16`.
This avoids a conversion pass and extra RAM for compressed weights. Both
options accept these modes. DiT additionally supports `mixed-int4`, and
the text encoder supports `int4`.

| Mode | Transformer and text decoder linear layers |
| --- | --- |
| `int8` | Per-output INT8 weights, expanded to the activation dtype per projection |
| `fp8` | Scaled E4M3 storage with the same expansion path on Ampere |
| `w6a8` | Packed signed 6-bit weights and dynamic per-row INT8 activations, INT8 matrix multiplication on aligned CUDA shapes |
| `bf16` | Original mixed-precision weights |

These are runtime conversions of the official weights. They do not load
third-party quantized formats. Reduced precision can affect quality. Conversions
and PCIe traffic can increase runtime. Free other GPU applications before
trying an 8 GiB card, especially if it is also driving the desktop.

### Reusing INT8 weights

Choose a private cache directory on a fast local SSD outside the model tree.
Generation with `--int8-cache` builds missing blocks on demand. You can also
prepare the denoiser in advance on the selected CUDA device.

```bash
ditjet prequantize --workflow ref2va --int8-cache .ditjet/int8-cache
ditjet generate --int8-cache .ditjet/int8-cache --int8-kernel auto \
  --reference image=subject.png --reference-image-short-edge 512 \
  --prompt "A fox walks across a sunlit stream. Forest ambience." \
  --output outputs/stream.mp4 --profile outputs/stream.json
```

Use `--workflow t2va` for text or keyframes, `ref2va` for references, or
`all` for both DiTs. Allow about 18 GiB per DiT. If you enable INT8 text
conditioning, generation caches those layers separately. Keep the original
checkpoint installed. Biases, norms, the refiner and AdaLN still use the
verified source. The runtime maps INT8 weights and row scales directly from
Safetensors. These blocks do not need additional `--scratch` files.

Each cache key covers the component, source digests, pinned revision, PyTorch
version and packing format. Up to four readers check file ownership, permissions,
metadata, tensor names, shapes, dtypes and a CRC32 checksum per block. CRC32
helps detect accidental corruption even when file timestamps stay unchanged.
Damaged or changed entries are rebuilt individually. Keep the derived cache
on trusted local storage. Use
`--full-verify` with `generate` to rehash the source and rebuild selected
INT8 entries, including after suspected silent disk corruption.

### GPU dequantization

On NVIDIA GPUs with Triton, `auto` selects the BF16 path by projection size.
For long sequences, `fused` combines the INT8 cast and per-row scaling into
one kernel followed by a BF16 linear operation. The feed-forward network
keeps the two expanded weights only across chunks of one block invocation.
For projections with at most 64 input rows and no chunk reuse, `auto` selects
`gemm`, which performs dequantization inside a tiled matrix
multiplication without a full BF16 weight buffer. The latter may change
rounding. Use `--int8-kernel torch` for the previous eager implementation.
Profiles count the actual kernels used, fallback calls and chunk reuse.
Run `python benchmarks/int8.py` to measure each path on H3 projection shapes.

## Python

```python
from ditjet import Options, generate

profile = generate(
    "models/MiniMax-H3",
    "Close-up of a small wave breaking over smooth pebbles, soft surf.",
    "outputs/shore.mp4",
    options=Options(quantization="int8", seed=7),
)
```

## Tests

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 pytest -q
ruff check src tests
```

Tests construct tiny random H3, Qwen3-VL and VAE checkpoints locally, run
the denoising loop and decode exported audio and video. CUDA tests also
exercise repeated swaps and quantization. Tests skip CUDA paths if no GPU is
visible. These tests check plumbing and numerical behavior, not pretrained
model quality or full-size GPU requirements.

For a full checkpoint test, expose one GPU and run the benchmark below. It
records stage and layer measurements in a JSON file next to the MP4 and checks
the decoded video frames, timestamps and stereo audio. Use `--image first.png`
for keyframe conditioning or `--reference image=subject.png
--reference-image-short-edge 512` for reference conditioning.

```bash
HF_HUB_OFFLINE=1 python benchmarks/e2e.py --output outputs/benchmark.mp4 \
  --allocator-mib 7168 --scratch .ditjet/scratch
```

`--allocator-mib` caps the PyTorch CUDA allocator for the benchmark. GPU
contexts and memory used outside that allocator can increase device usage.

Keep the MP4 and JSON files together when comparing runs. The comparison
checks the input settings, GPU UUID, hashes of all conditioning media in
order and output file hashes. It reports
denoiser block swaps separately from stage duration. Swap traffic counts
host-to-device weight uploads through swap buffers. Initial placement, runtime
quantization and the small AdaLN tables are outside that counter. CUDA copy
times can overlap computation.

```bash
python benchmarks/e2e.py --allocator-mib 7168 --full-verify --output outputs/full.mp4
python benchmarks/e2e.py --allocator-mib 7168 --output outputs/reuse.mp4
python benchmarks/compare.py outputs/before.json outputs/full.json outputs/reuse.json
```

Use the same command without `--full-verify` on the baseline checkout to
produce `outputs/before.mp4` and its profile before running the new build.
For a 40 GiB A100 test without an allocator cap, omit `--allocator-mib`
and pass `--vram-mib 40960` on both builds. The planner still accounts for
free memory and activation headroom.

### Person, market and two-image reference tests

Use `python benchmarks/r2v.py --recipe r2v --case pair --output outputs/pair.mp4`
for a fixed person-plus-place prompt. Choose `person` or `market` for the
individual references. Each preset binds its own reference order, prompt
and seed. Use repeated `--reference` arguments for custom multi-image runs.

The [reference case guide](benchmarks/references/README.md) covers baseline
and P0 commands, input hashes, the face detector, scene regions and event
review. Use the matching `--case` in `benchmarks/quality.py` to score the
references independently with DINOv2. A missing face remains unscored.

### Frame quality

Run scoring after generation to keep the quality model outside the benchmark
timings and memory peaks. Install the optional quality dependencies and review
the [MUSIQ checkpoint and its license](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/blob/d2af2e56a564959ea8bb989b78add5c4371046c5/musiq_koniq_ckpt-e95806b9.pth)
before downloading the separate weights.

```bash
uv pip install -e '.[quality]'
hf download chaofengc/IQA-PyTorch-Weights musiq_koniq_ckpt-e95806b9.pth \
  --revision d2af2e56a564959ea8bb989b78add5c4371046c5 --local-dir models/quality
python benchmarks/quality.py outputs/before.mp4 outputs/full.mp4 outputs/reuse.mp4 \
  --output outputs/quality.json
```

The script checks the checkpoint digest, scores every decoded RGB frame using
[MUSIQ](https://research.google/pubs/musiq-multi-scale-image-quality-transformer/)
trained on KonIQ-10k, and reports the mean and 5th/95th percentiles. Higher
scores indicate better predicted still-image quality on an approximate 0–100
scale. It also compares frame timestamps, RGB SSIM and maximum 8-bit channel
error against the first video. Identical outputs can have a modest MUSIQ
score. These metrics do not assess motion naturalness, prompt fit or sound.

For reference-image runs, use the original conditioning image to measure
consistency independently of the baseline video. If a benchmark JSON file
beside a video records image input hashes, scoring checks that the supplied
reference matches one of them.

```bash
hf download facebook/dinov2-base config.json model.safetensors \
  --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415 \
  --local-dir models/quality/dinov2-base
python benchmarks/quality.py outputs/before.mp4 outputs/after.mp4 \
  --reference-image subject.png --output outputs/quality-reference.json
```

The evaluator compares normalized [DINOv2 Base](https://huggingface.co/facebook/dinov2-base)
CLS embeddings of the input and every frame using cosine similarity.
Both use the 256-pixel short edge and 224-pixel center crop. The report
contains every score, the mean, 5th percentile, and first and last values.
Higher scores indicate more similar visual content. Background, cropping
and viewpoint affect the scores. They do not establish subject identity.

### Ref2VA results with INT8 caching and GPU dequantization

Each row represents one generation on the same A100 PCIe 40 GB. The input
was the first frame of the fox text benchmark, used as a reference with a
512 px short edge. All runs used seed 42, 512 × 288, 124 frames, 49 denoising
passes, INT8 DiT, BF16 text, no scratch and a 1536 MiB activation reserve.
The baseline was `b362818`. SHA-256 receipts for source shards were already
warm. The OS page cache was left in place. Timings cover `generate()` through
MP4 export and exclude scoring. Preparation is part of the denoising stage.
Both builds timed block preparation with CUDA synchronization at its boundaries.

| PyTorch cap | Build | Prepare (s) | Denoise (s) | Total (s) | Allocated peak (MiB) | Device sample peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 6528 MiB | Baseline | 32.71 | 188.54 | 210.73 | 5800 | 6853 |
| 6528 MiB | Reuse INT8 cache | 2.05 | 117.86 | 140.81 | 6003 | 6975 |
| 7168 MiB | Baseline | 26.88 | 182.29 | 204.43 | 6169 | 7201 |
| 7168 MiB | Build empty INT8 cache | 55.12 | 172.72 | 195.09 | 6373 | 7497 |
| 7168 MiB | Reuse INT8 cache | 2.08 | 117.60 | 139.49 | 6373 | 7497 |
| Uncapped | Baseline | 33.58 | 193.17 | 224.66 | 38866 | 39483 |
| Uncapped | Reuse INT8 cache | 2.06 | 120.80 | 150.98 | 38866 | 39483 |

The 50 Ref2VA blocks occupied 17.96 GiB on disk. Reusing all 50 cut total
time by 31.8% with the 7168 MiB cap and 32.8% without a cap. The 7168 MiB
runs each transferred 668.71 GiB through DiT swap buffers. Uncapped runs
kept all DiT blocks resident. Each optimized run used 14,700 fused expansions
and reused the resulting BF16 weights 29,400 times within feed-forward
chunks. These long projections used the BF16 linear operation after expansion.

Device samples include CUDA overhead and were taken every 500 ms. For a
7 GiB whole-device target, `--allocator-mib 6528 --vram-mib 6528` left
640 MiB for overhead and cut runtime by 33.2% with cache hits. Both sampled
peaks stayed below 7168 MiB on this A100. Sampling can miss short peaks.
Other devices and desktop applications can require different headroom.

All seven MP4s had the same SHA-256. Across all 124 frames, RGB SSIM was
1.000 and the maximum channel error was zero. Mean MUSIQ was 60.16
(5th–95th percentiles 53.63–63.81). Mean DINOv2 cosine similarity to the
original reference was 0.9525 with a 5th percentile of 0.9356, first-frame
score of 0.9565 and last-frame score of 0.9385. This evaluation covers one
reference, prompt and seed.

With a 7168 MiB allocator limit, the sampled peak of anonymous host memory
(`RssAnon` in `/proc/PID/status`) fell from 20.53 to 5.43 GiB. The process
still accessed memory-mapped files. Its sampled peak RSS, including file
pages, fell from 85.29 to 48.37 GiB. These numbers depend on available host
RAM and page caching.

To repeat the two paths in the current checkout with one device exposed,
use the same reference image for both commands.

```bash
python benchmarks/e2e.py --allocator-mib 7168 --reference image=subject.png \
  --reference-image-short-edge 512 --int8-kernel torch --output outputs/eager.mp4
ditjet prequantize --workflow ref2va --int8-cache .ditjet/int8-cache
python benchmarks/e2e.py --allocator-mib 7168 --reference image=subject.png \
  --reference-image-short-edge 512 --int8-cache .ditjet/int8-cache \
  --int8-kernel auto --output outputs/cached.mp4
python benchmarks/compare.py outputs/eager.json outputs/cached.json
python benchmarks/quality.py outputs/eager.mp4 outputs/cached.mp4 \
  --reference-image subject.png --output outputs/quality-ref2va.json
```

### Short-clip R2V comparison

`benchmarks/r2v.py` runs four recipes inside DiTJet. By default they use the same H3
BF16 text encoder, original video and audio VAEs, reference preprocessing,
prompt and output size. The [MiniMax H3 template](https://github.com/Comfy-Org/workflow_templates/blob/0b7d926a3ea5e40a26e930dae06813d79c572b45/templates/video_minimax_h3_r2v.json)
and [FastH3 OmniRef template](https://github.com/Comfy-Org/workflow_templates/blob/0b7d926a3ea5e40a26e930dae06813d79c572b45/templates/video_fasth3_ominiref_r2v.json)
identify the denoisers and sampling settings. Their quantized text and video
VAE variants, optional enhancements and UI runtime are outside this test.
DiTJet never imports ComfyUI or executes workflow nodes.

| Recipe | Denoiser | Sampling |
| --- | --- | --- |
| `ditjet` | Original H3 with DiTJet INT8 cache | 49 Euler passes |
| `r2v` | Same cache, sampling-only control | 20 RES multistep passes |
| `h3-r2v` | [MiniMax H3 Ref2VA](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models), pruned INT8 ConvRot | 20 RES multistep passes |
| `omniref` | [FastH3 OmniRef](https://huggingface.co/FastVideo/FastH3-Omni-Comfy), pruned INT8 ConvRot | 8 Euler passes with 4 PDD heads each |

The ConvRot adapter reads only the two pinned Safetensors files. It reuses
DiTJet's INT8 kernels and weight streaming. The OmniRef test uses dense
attention and rejects sequences of 12,288 packed tokens or more. The
benchmark targets short clips and does not evaluate long-video sparsity.

Use a single visible GPU, the original Ref2VA checkpoint and the quality
models above. Set `reference` to the conditioning image. Use fresh output
names for every run.

```bash
hf download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --revision 7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e --local-dir models/h3-comparison
hf download FastVideo/FastH3-Omni-Comfy \
  diffusion_models/fasth3_omniref_8step_pruned_int8_convrot.safetensors \
  --revision 82eff2a6eee6c962846879f4bab52610a4df24d3 --local-dir models/h3-comparison
ditjet prequantize --workflow ref2va --int8-cache .ditjet/int8-cache
reference=subject.png
mkdir -p outputs
for recipe in ditjet r2v h3-r2v omniref; do
  python benchmarks/r2v.py --recipe "$recipe" --reference "$reference" --seed 42 \
    --allocator-mib 6528 --vram-mib 6528 --output "outputs/${recipe}-42.mp4"
done
python benchmarks/quality.py outputs/{ditjet,r2v,h3-r2v,omniref}-42.mp4 \
  --reference-image "$reference" --output outputs/scores-42.json
```

For the uncapped run on a 40 GB A100, drop `--allocator-mib` and set
`--vram-mib 40960`. The harness calls the public `generate` API. It records
the actual denoiser in `options.denoiser`, `weight_format` and, for external
weights, `denoiser_weights`. Use `with_extra_sha256_s` for the full measured
time. For comparison with older reports, `elapsed_s` excludes the separate
ConvRot verification. Use `--prompt` to test another action.

#### Motion and physical plausibility

Run these optional diagnostics separately after generation. The vision
judge uses all 64 Qwen3-VL layers in the H3 checkpoint and streams blocks
on one 40 GB GPU. Its memory use is independent of the generation budget.

```bash
mkdir -p models/quality
curl -fL https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth \
  -o models/quality/raft_large_C_T_SKHT_V2-ff5fadd5.pth
python benchmarks/motion.py outputs/{ditjet,r2v,omniref}-42.mp4 --output outputs/flow.json
python benchmarks/physics.py --group outputs/{omniref,ditjet,r2v}-42.mp4 \
  --output outputs/physical-preference.json
```

- The motion test checks the [RAFT](https://arxiv.org/abs/2003.12039)
  checkpoint digest, decodes all frames,
  estimates bidirectional flow, masks occlusions and compares RGB along
  corresponding trajectories. It records mean speed (px/frame), flow
  change (px/frame²), visibility and warp errors for every pair or triplet.
  `residual_speed_px` subtracts the component-wise median displacement of
  visible pixels to approximate camera translation. Zoom, rotation, parallax
  and moving backgrounds remain. The result includes the entire scene.
  The [temporal warping error](https://openaccess.thecvf.com/content_ECCV_2018/papers/Wei-Sheng_Lai_Real-Time_Blind_Video_ECCV_2018_paper.pdf)
  measures appearance stability. Static clips can score well. Camera motion,
  reflections and occlusion affect these numbers.
- The local judge compares the first video in each group against each other
  video, in both presentation orders. The two rubrics target gait and
  water contact in the fox scene. It samples 32 frames and conditions on
  A/B answers. Disagreement across orders or less than half of the answer
  probability on A/B in either order yields an abstention. An additional
  shuffled-frame control checks temporal sensitivity. Exclude any rubric
  with `controls.<rubric>.all_passed` set to false. These are custom
  diagnostics using the model's own conditioner, with no independent human
  calibration. The judge currently verifies the full original Ref2VA
  installation even when assessing an exported model's output.

#### Scoring visible events

Choose the observable events for one prompt before reviewing its videos.
Use the MP4 digests in the motion report to record inclusive, one-based
frame ranges in a review file. Use `null` when evidence is absent or unclear.
Every event requires an explicit entry for each distinct digest.

```json
{
  "criteria": {
    "flight": "All four paws are visibly clear of the water",
    "spray": "A foot in contact with the water produces local spray"
  },
  "evidence": {
    "<MP4 SHA-256>": {"flight": null, "spray": [72, 84]}
  }
}
```

Run `python benchmarks/events.py outputs/flow.json review.json --output outputs/events.json`
with the motion report beside its clips. The script verifies the videos and
frame ranges and counts one point for each confirmed event. This is a
reviewer-assigned score for that prompt. Compare only runs with the same
checklist and report motion diagnostics separately.

#### H3 RES 20 with the four P0 controls

The baseline is commit `b8d3fe3`. Both versions ran from separate processes
on the same A100 PCIe 40 GB. Both used the original H3 DiT with all 50 INT8
blocks cached. The four options were RefMod, 4096-row QKV chunks, the first
eight reference KV blocks refreshed every two steps, and INT4 text. Each
row used one reference image with a 512 px short edge, 512 × 288 output,
124 frames and 24 fps. The walking seed was 42 and the leap seed was 43.
The 7 GiB runs used a 6528 MiB placement target and allocator cap. Uncapped
runs used a 40960 MiB target with no allocator cap. Device peaks are the
largest 500 ms samples. Each timing is a single run of the generation API,
including verification and export. The scoring pass ran separately.

| Prompt | Budget | Baseline (s) | Warm P0 (s) | Baseline peak (MiB) | P0 peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Walk | 7 GiB | 76.09 | 73.94 | 6971 | 6935 |
| Walk | Uncapped | 84.75 | 78.94 | 39483 | 20999 |
| Leap | 7 GiB | 75.12 | 71.71 | 6981 | 6941 |
| Leap | Uncapped | 85.48 | 79.71 | 39507 | 21153 |

For a given configuration and prompt, both budgets produced identical MP4
hashes. The first 7 GiB walk with an empty INT4 and RefMod cache took
134.35 s, including 38.79 s to prepare the 51 text blocks. Its MP4 matched
the warm P0 run. On the warm walk the reference VAE stage fell from
1.325 s to 0.010 s and text swap traffic fell from 44.50 to 9.96 GiB.
The reference KV buffers for 448 rows occupied 98 MiB with 80 hits and
80 refreshes. One fewer DiT layer fit, increasing denoiser swap traffic
from 280.12 to 287.31 GiB. With the full card, the text layers fit without
swapping and the overall device peak moved to the denoiser.

| Prompt | Settings | 7 GiB (s) | MUSIQ | DINOv2 | Events | Residual px/frame | Warp MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk | Baseline | 76.09 | 60.42 | 0.95002 | 3/4 | 1.856 | 3.611 |
| Walk | All four | 73.94 | 61.13 | 0.95014 | 3/4 | 1.806 | 3.675 |
| Walk | RefMod and chunks | 80.49 | 60.42 | 0.95002 | 3/4 | 1.856 | 3.611 |
| Walk | All except KV reuse | 72.71 | 60.74 | 0.94883 | 3/4 | 1.847 | 3.667 |
| Walk | RefMod and INT4 text | 71.48 | 60.74 | 0.94883 | 3/4 | 1.847 | 3.667 |
| Leap | Baseline | 75.12 | 65.21 | 0.90832 | 1/4 | 0.462 | 2.239 |
| Leap | All four | 71.71 | 64.79 | 0.87742 | 1/4 | 0.530 | 2.291 |
| Leap | All except KV reuse | 72.83 | 65.32 | 0.87663 | 1/4 | 0.522 | 2.297 |

RefMod plus chunking matched the walking baseline byte for byte. The two
lossy options changed the frames. A single short reference gave little
opportunity to skip projection work. These measurements cannot establish
a general speed ranking or predict performance on an RTX 3070.

The walking review checked progress relative to the bank, alternating
forepaw support, water disturbance at contact, and a distinct expanding
ripple from one footfall. The leap review checked hind-leg takeoff, all
four paws in the air, a subsequent forepaw-first landing, and local spray.
Scores count visible events in a single visual review. Both the baseline
and the full P0 run showed spray without a clear leap. DINOv2 compares
the whole frame with the reference and includes the background.


For an isolated allocation test, use
`python benchmarks/qkv.py --output outputs/qkv.json`. This uses a synthetic
INT8 layer with H3 dimensions, BF16 activations and no KV reuse. The extra
peak measures active allocations above the input and weights, including
the result. Timings are medians of five runs after warm-up. End-to-end
memory can instead be dominated by the feed-forward block or text encoder.

| Tokens | Chunk rows | Extra peak (MiB) | Median (ms) | Max absolute output difference |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | off | 675.0 | 34.80 | 0 |
| 8192 | 4096 | 692.0 | 28.51 | 0 |
| 8192 | 2048 | 551.2 | 29.98 | 0 |
| 16384 | off | 1350.0 | 77.54 | 0 |
| 16384 | 4096 | 1028.0 | 79.81 | 0 |
| 16384 | 2048 | 887.2 | 84.61 | 0 |

#### Comparing Sol, full attention and refinement

Reuse the reference and caches above. Download the Sol weights first.
Run these commands with one visible GPU. To measure the uncapped case
on a 40 GB A100, replace both memory flags with `--vram-mib 40960`.

```bash
run_h3_case() {
  name="$1"
  shift
  python benchmarks/r2v.py --reference "$reference" --seed 42 \
    --allocator-mib 6528 --vram-mib 6528 --output "outputs/$name.mp4" "$@"
}
run_h3_case fast-base --recipe omniref
run_h3_case fast-sol --recipe omniref --video-decoder sol-int8
run_h3_case res-base --recipe r2v
run_h3_case res-fused --recipe r2v --fused-rope
run_h3_case res-fine --recipe r2v --fused-rope --refine-steps 3 --refine-sigma 0.2
python benchmarks/compare.py outputs/res-base.json outputs/res-fused.json
python benchmarks/quality.py outputs/fast-{base,sol}.mp4 --reference-image "$reference" \
  --output outputs/sol-quality.json
python benchmarks/quality.py outputs/res-{base,fused,fine}.mp4 --reference-image "$reference" \
  --output outputs/fine-quality.json
python benchmarks/motion.py outputs/fast-{base,sol}.mp4 outputs/res-{base,fused,fine}.mp4 \
  --output outputs/sol-fine-motion.json
```

Use `compare.py` for numerically equivalent optimizations. It rejects changes to
decoder weights or refinement settings. Use direct quality and motion reports
for those comparisons. SSIM is relative to the first input of each invocation.

Single warm-cache runs with seed 42 on the A100 PCIe 40 GB used the same
walking prompt, 512 × 288 resolution, 124 frames and 512 px reference short
edge as the cache test. The original RES row is from that test. Total time
covers verification through MP4 export. The two memory settings produced
identical MP4 files for each recipe.

| Recipe | 7 GiB (s) | Uncapped (s) | 7 GiB sampled peak (MiB) | MUSIQ | DINOv2 | Residual px/frame | Warp MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FastH3 PDD 8 | 41.06 | 51.06 | 6877 | 66.84 | 0.9523 | 1.021 | 3.536 |
| FastH3 PDD 8 + Sol | 37.14 | 46.88 | 6877 | 67.07 | 0.9564 | 1.076 | 3.586 |
| H3 RES 20 | 75.73 | 84.68 | 6971 | 60.42 | 0.9500 | 1.856 | 3.611 |
| H3 RES 20 + fused RoPE | 75.51 | 84.34 | 7063 | 60.42 | 0.9500 | 1.856 | 3.611 |
| H3 RES 20 + fused RoPE + 3 refine steps | 82.65 | 91.02 | 7063 | 60.27 | 0.9512 | 1.982 | 3.563 |

With the lower memory budget, Sol reduced decode time from 7.49 s to
2.17 s and peak allocated memory during decode from 5287 to 2819 MiB.
Other stages determined the overall peak. The audio stream stayed identical.
RGB SSIM between the two decoder outputs was 0.8504. Refinement also
preserved audio and changed the rendered frames. Its score changes are
too small to establish a quality advantage on one clip.

The 6712-token, 56-head BF16 microbenchmark measured 3.284 → 0.332 ms
for rotary embedding and 10.234 → 7.902 ms including SDPA (medians of
30 paired iterations, excluding projections and Q/K normalization).
The end-to-end difference was below 0.5% for both RES 20 runs. Enabling
only fused RoPE preserved the complete MP4 digest in both cases.

#### Public API and verification cache measurements

Single runs on one A100 PCIe 40 GB with the same fox image, prompt, seed
42, 512 × 288 output, 124 frames, BF16 text encoder and original VAEs.
The baseline is the standalone benchmark in `c9687a9`. Both builds reused
the original H3 receipts and the H3 INT8 block cache. Timings include
verification through export and exclude interpreter startup, downloads,
the initial creation of H3 caches and separate scoring.

| Target | Denoiser and sampling | Before (s) | After, cache hit (s) | After peak (MiB) | MUSIQ | DINOv2 cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 7 GiB | H3 Euler 49 | 135.37 | 136.99 | 6975 | 60.16 | 0.9525 |
| 7 GiB | H3 RES 20 | 75.59 | 75.73 | 6971 | 60.42 | 0.9500 |
| 7 GiB | FastH3 PDD 8 | 92.84 | 40.58 | 6877 | 66.84 | 0.9523 |
| Uncapped | H3 Euler 49 | 145.61 | 147.69 | 39483 | 60.16 | 0.9525 |
| Uncapped | H3 RES 20 | 84.96 | 84.68 | 39483 | 60.42 | 0.9500 |
| Uncapped | FastH3 PDD 8 | 102.02 | 51.55 | 39483 | 66.84 | 0.9523 |

All six matched pairs had identical MP4 digests. The first FastH3 run with
no export receipt took 92.90 s at the 7 GiB target. The 20.69 GiB file took
51.99 s to hash and 0.32 ms to check on a subsequent hit. Total warm
verification including shared H3 files took 47 ms. This optimization avoids
repeated file reads. The number of denoising passes is unchanged. Differences
of a few seconds on one run are insufficient to establish a speed change.

#### Motion results for the fox reference

The 7 GiB runs use a 6528 MiB allocator cap and placement target, leaving
room for the CUDA context. Peak usage sampled every 500 ms stayed below
7168 MiB. The walking comparison averages seeds 42, 43 and 44. Seed 42
was regenerated for the three recipes above. The other clips and the H3
ConvRot control are from the earlier run. All motion statistics were
measured together, counting each distinct MP4 once.

| Walking recipe | MUSIQ | DINOv2 | Flow (px/frame) | After translation (px/frame) | RGB warp MAE (0–255) |
| --- | ---: | ---: | ---: | ---: | ---: |
| H3 Euler 49 | 61.72 | 0.9543 | 3.62 | 2.03 | 3.60 |
| H3 RES 20 | 62.47 | 0.9526 | 3.46 | 1.87 | 3.58 |
| H3 ConvRot RES 20 | 61.55 | 0.9535 | 3.49 | 1.89 | 3.54 |
| FastH3 PDD 8 | 66.46 | 0.9508 | 1.96 | 1.06 | 3.71 |

FastH3 showed less motion in all three pairs with H3 RES 20. Warp MAE
varied by seed. Neither metric establishes physical correctness. On two
additional seeds (42 and 43) with a fixed-camera leap prompt, both recipes
showed water spray but neither produced a clear four-paw airborne phase
in the reviewed frames. The judge preferred original over shuffled frames
in both orders for 0/3 gait controls and 1/3 contact controls. We excluded
both votes. These observations are specific to one reference and two prompts.

#### Earlier standalone comparison (c9687a9)

Each 7 GiB row averages seeds 42, 43 and 44. Each uncapped row uses seed 42
only. The input was the same fox reference and prompt as in the cache test,
at 512 × 288 and 124 frames. All four seed-42 outputs matched their own MP4
SHA-256 across memory budgets. Peak device memory is the largest 500 ms
sample across runs. All low-memory runs used a 6528 MiB allocator cap.

| Target | Recipe | Generation (s) | With extra SHA-256 (s) | Denoiser swaps (GiB) | Peak (MiB) | MUSIQ | DINOv2 cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 GiB | `ditjet` | 136.70 | 136.70 | 686.31 | 6975 | 61.72 | 0.9543 |
| 7 GiB | `r2v` | 75.53 | 75.53 | 280.12 | 6971 | 62.47 | 0.9526 |
| 7 GiB | `h3-r2v` | 66.36 | 115.55 | 280.51 | 6851 | 61.55 | 0.9535 |
| 7 GiB | `omniref` | 44.42 | 97.23 | 112.20 | 6877 | 66.46 | 0.9508 |
| Uncapped | `ditjet` | 146.54 | 146.54 | 0 | 39483 | 60.16 | 0.9525 |
| Uncapped | `r2v` | 85.66 | 85.66 | 0 | 39483 | 60.42 | 0.9500 |
| Uncapped | `h3-r2v` | 76.38 | 126.91 | 0 | 39483 | 59.20 | 0.9504 |
| Uncapped | `omniref` | 53.47 | 105.79 | 0 | 39483 | 66.84 | 0.9523 |

Generation includes normal cached H3 verification, model preparation and
MP4 export. The next column adds the full digest of the separate ConvRot
file, computed on every launch. Downloads, initial INT8 cache creation,
interpreter startup and scoring are excluded. For this scene OmniRef had
the highest mean frame quality and the lowest mean reference similarity.
The numbers cover one scene and 6,712 packed tokens. They do not establish
how these recipes perform on other content or on an RTX 3070.

### INT8 projection measurements

Median GPU time in milliseconds over 20 iterations on an A100 PCIe 40 GB.
These BF16 projections map 5376 input features to 7168 output features.
The measurements exclude compilation and weight quantization.

| Input rows | PyTorch | Fused cast and scale + BF16 linear | Dequantization inside GEMM |
| ---: | ---: | ---: | ---: |
| 32 | 0.700 | 0.204 | 0.120 |
| 64 | 0.681 | 0.184 | 0.166 |
| 1024 | 1.322 | 0.821 | 0.978 |
| 4096 | 2.762 | 2.264 | 3.576 |

Fused cast and scale matched the PyTorch output exactly in all six tested
shapes, including both feed-forward projections. The maximum absolute
difference for the tiled GEMM was 0.0078125. The crossover depends on the
GPU and shapes. Use the microbenchmark to check it on a different card.

### Verification and swap measurements

These are individual text-only runs on one A100 PCIe 40 GB with identical
512 × 288 output, 124 frames, seed 42, 49 denoising passes, INT8 DiT and BF16
text. The baseline is `29eba0f`. Both budgets use 1536 MiB of activation
headroom. Peak device usage was sampled every 500 ms. Total time covers
`generate()`, including verification and export. Scoring ran separately.

| Allocator | Build | Verify (s) | Denoise (s) | Denoiser swaps (GiB) | Total (s) | Peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 7 GiB | Baseline | 337.941 | 222.54 | 774.29 | 581.59 | 6847 |
| 7 GiB | Optimized, full SHA-256 | 55.905 | 169.21 | 668.71 | 247.20 | 7045 |
| 7 GiB | Optimized, cache hits | 0.052 | 166.59 | 668.71 | 186.99 | 7045 |
| Uncapped | Baseline | 343.618 | 162.63 | 0 | 534.02 | 38731 |
| Uncapped | Optimized, cache hits | 0.045 | 162.39 | 0 | 190.61 | 38731 |

The 7 GiB runs swapped 38 denoiser blocks per pass after optimization, down
from 44. Aggregate swap copy time fell from 67.65 s to 58.75–60.46 s. The
uncapped runs kept the full denoiser resident and took about 190 s each
excluding verification. Cache hits covered all 32 weight shards. The other
30 files were hashed again. Filesystem page caches were left in place.

All five MP4 files had the same SHA-256. Each had a mean MUSIQ of 64.14
(5th–95th percentiles 60.97–67.47), RGB SSIM of 1.000 and zero maximum channel
error against the baseline across all 124 frames. This comparison covers
one prompt and seed.

### Initial full checkpoint results (29eba0f)

One A100 PCIe 40 GB ran each workflow at 512 × 288, 124 frames, seed 42,
49 denoising passes, BF16 text and INT8 DiT. Each MP4 decoded to 24 fps video
and 32 kHz stereo audio. These are single runs with a 7168 MiB placement
target. Device memory was sampled every 500 ms with `nvidia-smi`.

| Workflow | Peak device sample | Total | SHA-256 check included in total |
| --- | ---: | ---: | ---: |
| Text | 6847 MiB | 641 s | 384 s |
| First frame | 6861 MiB | 733 s | 375 s |
| Reference image, 512 px short edge | 6855 MiB | 654 s | 367 s |

The two image runs used the first frame of the text result, SSD scratch and
a 7168 MiB PyTorch allocator cap. The text run used host RAM and no allocator
cap. Host file caching, PCIe bandwidth and desktop GPU use affect the results.
Full-size inference on an RTX 3070 8 GB remains unverified.

See the [Diffusers MiniMax H3 documentation](https://huggingface.co/docs/diffusers/v0.43.0/en/api/pipelines/minimax_h3)
for the native block contracts and conditioning formats.
