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
a specific Hub commit. Each required file is checked against its size and SHA-256
before loading. Keep model component directories free of other files. Only local
Safetensors data is loaded with fixed model classes. Verification reads the
whole selected partition and can be a significant part of startup time.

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

The engine maps checkpoint shards, loads components by stage and releases
the text encoder before denoising. It computes the AdaLN projections for the
actual video, audio and conditioning timesteps, then discards the projection
weights. This table belongs to a single request. Use `--no-adaln-cache` to
run the original projections.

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

### Full checkpoint results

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
