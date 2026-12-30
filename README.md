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

### Memory controls

The engine maps checkpoint shards and loads components by stage. It releases
the text encoder, runs the prompt projection and token refiner once, then
releases their weights before sizing the denoiser's resident layers. The
refined prompt belongs to one request. The engine precomputes AdaLN for the
actual video, audio and conditioning timesteps and transfers all modulation
rows for a step together. Use `--no-adaln-cache` to run the original projections.

The planner uses free memory and `--vram-mib` to choose a resident prefix and
one or two swap buffers. A second buffer enables asynchronous prefetch via
pinned host memory and a CUDA stream. Use `--no-prefetch` to force synchronous
copies. The budget is a placement target. It is **not a hard process limit**.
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
options accept these modes.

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

`benchmarks/r2v.py` runs four recipes inside DiTJet. All use the same H3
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
`--vram-mib 40960`. The profiler records the actual denoiser in
`weight_format` and `assets`. For prepacked ConvRot weights, the internal
`options.quantization` stays at `bf16` to skip a second round of packing.

#### A100 PCIe 40 GB measurements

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
