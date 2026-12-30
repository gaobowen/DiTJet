# H3 image-reference cases

These two synthetic PNGs were created for DiTJet with OpenAI image generation.
The adult subject and street are fictional. Input file digests, picture order,
prompts, seeds and observable events are fixed in `reference_cases.py` and
[`cases.json`](cases.json). Each case uses 512 × 288 output, 124 frames, 24 fps
and a 512 px reference short edge.

| Case | References in order | Seed | What to inspect |
| --- | --- | ---: | --- |
| `person` | [Woman with mug](person.png) | 45 | Grasp, lift, sip, return |
| `market` | [Market](market.png) | 46 | Pedalling, recession, walking and occlusion |
| `pair` | [Woman](person.png), [market](market.png) | 47 | Approach, head turn, return of gaze and a cyclist passing behind her |

## Reproduce one pair

Run from the project root after installing DiTJet and the quality dependencies,
preparing H3 and the MUSIQ, DINOv2 and RAFT files, and selecting one GPU as
described in the [project README](../../README.md). The person and pair
diagnostics also require OpenCV with FaceDetectorYN and the
[YuNet detector](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
The detector file is checked against the SHA-256 in the OpenCV Zoo LFS pointer.

```bash
mkdir -p models/quality
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
  -o models/quality/face_detection_yunet_2023mar.onnx
case_name=pair
prefix=outputs/$case_name
budget=(--vram-mib 6528 --allocator-mib 6528)
python benchmarks/r2v.py --recipe r2v --case "$case_name" "${budget[@]}" \
  --output "$prefix-before.mp4"
python benchmarks/r2v.py --recipe r2v --case "$case_name" "${budget[@]}" \
  --refmod-cache .ditjet/refmod --text-quantization int4 \
  --qkv-chunk 4096 --ref-kv-blocks 8 --ref-kv-interval 2 \
  --output "$prefix-after.mp4"
python benchmarks/compare.py --p0 "$prefix-before.json" "$prefix-after.json"
python benchmarks/quality.py --case "$case_name" "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-quality.json"
python benchmarks/motion.py "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-flow.json"
```

Use fresh output names for each run. For warm comparisons, fill the selected
caches first and check the cache hit counts in the timing profiles. On a 40 GB
A100 the uncapped comparison uses `budget=(--vram-mib 40960)`. The quality and
flow passes run separately from the capped generation processes.

The case preset fixes the prompt and seed. For custom experiments, repeat
`--reference` in picture order and use your own prompt and seed. The preset
scorer rejects changes in image digests, picture order, prompt or seed.

## Reading scores

- MUSIQ estimates frame quality. SSIM measures similarity to the first
  video in the command. The diagnostic named `person` or `market` is DINOv2
  cosine against that picture. The standard transform resizes the short edge
  to 256 px then takes the center 224 px square. These global features can
  respond to background, framing and pose.
- `face` compares padded crops of the largest detected face in each frame
  and in the person reference. YuNet runs on CPU on 512 × 288 RGB frames
  converted to BGR. A detection needs confidence of at least 0.8 and both
  dimensions at least 32 px. The crop is a square 1.4 times the longer
  face dimension and is shifted inside the frame. Scores describe appearance
  and do not verify identity. Look at the boxes when other faces enter.
  Missing detections stay null. Read the observed count and longest gap with
  the mean. The `shared_faces` section also gives one-based frames detected
  in all clips and each clip’s mean over those same frames. Occlusion, head turns and distance can bias which frames qualify.
- The market cases also compare three matching 128 px squares for fruit,
  arch and flowers. These boxes stay fixed on the output grid. Displacement,
  occlusion and camera movement can all affect the score. The output JSON
  records each box as `[left, top, right, bottom]` with exclusive upper bounds.
  A dual-reference result reports each picture and region separately.
- For event scoring, follow the [event review procedure](../../README.md#scoring-visible-events).
  Use the case's `events` mapping as the review's `criteria`. Mark a frame
  range for each confirmed event and null for missing or ambiguous events.
  A hand already on the handle in frame one does not demonstrate closing a
  grip. Compare event totals only within the same prompt.

## A100 observations

The baseline engine is `b8d3fe3` with a multi-image benchmark harness. P0
used a warm RefMod and INT4 text cache, 4096-row chunks and eight reference
KV blocks refreshed every two passes. Both used a warm H3 INT8 DiT cache
and RES 20. These are single observations on physical GPU 4 of a 40 GB
A100 PCIe host. The 7 GiB target used a 6528 MiB allocator cap. The uncapped
test used the full-card placement budget. Peaks are the largest 500 ms
device samples. Scoring ran after generation.

| Case | Budget | Baseline (s) | P0 (s) | Baseline peak (MiB) | P0 peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| person | 7 GiB | 77.96 | 71.35 | 6981 | 6829 |
| person | Uncapped | 86.00 | 78.41 | 39507 | 21019 |
| market | 7 GiB | 74.66 | 71.27 | 6981 | 6839 |
| market | Uncapped | 86.65 | 77.94 | 39507 | 21151 |
| pair | 7 GiB | 82.87 | 78.93 | 6883 | 7023 |
| pair | Uncapped | 91.86 | 86.10 | 40079 | 21199 |

For each case and configuration the MP4 hashes matched across memory
budgets. The person and market columns use the center-crop protocol.
Face uses shared detection frames, and landmarks is the unweighted mean
of the fruit, arch and flower crop cosines. Missing targets are marked
with a dash. No composite score mixes the two references.

| Case | Version | MUSIQ | Person | Face | Shared frames | Market | Landmarks | Warp MAE | Events |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | Baseline | 74.12 | 0.7620 | 0.5041 | 124 | – | – | 0.721 | 3/4 |
| person | P0 | 74.48 | 0.7642 | 0.5020 | 124 | – | – | 0.721 | 3/4 |
| market | Baseline | 67.88 | – | – | – | 0.9343 | 0.8900 | 1.214 | 3/4 |
| market | P0 | 68.02 | – | – | – | 0.9354 | 0.8895 | 1.230 | 3/4 |
| pair | Baseline | 68.90 | 0.1145 | 0.3833 | 112 | 0.8190 | 0.7917 | 1.492 | 4/4 |
| pair | P0 | 69.80 | 0.1271 | 0.4047 | 112 | 0.8107 | 0.7850 | 1.552 | 4/4 |

The single-reviewer event assessment credited the following one-based
frame intervals. An empty interval means the event was absent or unclear.
Both mug clips open with the hand already around the handle. In the market
the rider stays to the right of the main walkers. In the two-picture case
the rider is briefly hidden by the woman and the blue jacket reappears
behind her shoulder. Visibility alone does not establish a continuous
trajectory behind an occluder.

| Case | Event | Baseline frames | P0 frames |
| --- | --- | ---: | ---: |
| person | `grasp` | – | – |
| person | `lift` | 12–28 | 12–28 |
| person | `sip` | 32–75 | 32–75 |
| person | `return` | 91–112 | 91–112 |
| market | `pedal` | 1–42 | 1–42 |
| market | `depth` | 1–98 | 1–98 |
| market | `walk` | 1–44 | 1–44 |
| market | `occlusion` | – | – |
| pair | `approach` | 1–38 | 1–38 |
| pair | `turn` | 19–60 | 22–62 |
| pair | `return` | 64–85 | 65–88 |
| pair | `occlusion` | 36–101 | 37–105 |

## Mixed DiT comparison

Use a separate checkout of `090f389` for the baseline engine to reproduce
the historical comparison. Keep the working directory, model files and
shared caches fixed. For a current-build precision comparison, use the same
checkout for both runs. Verify both caches are warm and use new file names.

```bash
case_name=pair
prefix="outputs/mixed-$case_name-7g"
budget=(--vram-mib 6528 --allocator-mib 6528)
common=(--recipe r2v --case "$case_name" --text-quantization int4
        --refmod-cache .ditjet/refmod --qkv-chunk 4096
        --ref-kv-blocks 8 --ref-kv-interval 2)
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --output "$prefix-before.mp4"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --quantization mixed-int4 \
  --int4-edge-blocks 4 --joint-kv --output "$prefix-after.mp4"
python benchmarks/compare.py --mixed "$prefix-before.json" "$prefix-after.json"
python benchmarks/quality.py --case "$case_name" "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-quality.json"
python benchmarks/motion.py "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-flow.json"
```

Repeat with `person`, `market` and `pair`. For the uncapped 40 GB A100 use
`budget=(--vram-mib 40960)` and a new output prefix. Use the reference
engine's own benchmark script and set `PYTHONPATH` to its `src` directory
for the historical run. The `--mixed` comparator allows the DiT precision,
edge depth and joint planning to differ. It checks requested reference KV
settings, text precision, inputs, prompt, seed and hardware. Check the
effective KV depth separately, especially on memory-constrained devices.
Review the four case events on the actual output videos before using
`benchmarks/events.py`. Event intervals cannot be inferred from RAFT alone.

## Mixed DiT results on a single A100

The baseline is `090f389`. All runs used the same original H3 checkpoint,
RES 20, warm reference and pack caches, INT4 text, 4096-row QKV chunks
and eight effective KV layers with a two-step refresh interval. The
candidate enabled mixed INT4 with four INT8 blocks at each end, automatic
GEMM selection and joint placement. Each row is one sequential comparison
on physical GPU 4 of an A100 PCIe 40 GB system. Timings include all stages
from verification through MP4 export and exclude offline scoring. Device
peaks are 500 ms samples. The 7 GiB simulation used a 6528 MiB PyTorch
allocator limit. These measurements cannot predict RTX 3070 timings.

| Case | Budget | Time (s), INT8 → mixed | Change | Peak (MiB), INT8 → mixed |
| --- | --- | ---: | ---: | ---: |
| person | 7 GiB | 72.24 → 75.93 | +5.1% | 6,793 → 7,033 |
| person | Uncapped | 78.50 → 73.24 | -6.7% | 21,019 → 16,775 |
| market | 7 GiB | 71.82 → 71.51 | -0.4% | 6,839 → 6,885 |
| market | Uncapped | 78.40 → 73.34 | -6.5% | 21,151 → 16,779 |
| pair | 7 GiB | 78.54 → 77.69 | -1.1% | 7,023 → 7,051 |
| pair | Uncapped | 85.42 → 80.68 | -5.6% | 21,199 → 16,821 |
| person, reversed run order | 7 GiB | 72.28 → 72.60 | +0.4% | 6,829 → 7,033 |

For each version the 7 GiB and uncapped clips were byte-identical.
The repeat also matched its corresponding clip. Scores use all 124 frames.
Face is the DINOv2 mean on frames with detections in both versions.
Landmarks averages the three fixed scene crops. Events are a single
reviewer's count of the four visible actions in each case.

| Case | Version | MUSIQ | Person | Face | Shared frames | Market | Landmarks | Warp MAE | Events |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | INT8 | 74.48 | 0.7642 | 0.5020 | 124 | – | – | 0.721 | 3/4 |
| person | Mixed | 73.88 | 0.7621 | 0.4912 | 124 | – | – | 0.697 | 3/4 |
| market | INT8 | 68.02 | – | – | – | 0.9354 | 0.8895 | 1.230 | 3/4 |
| market | Mixed | 68.75 | – | – | – | 0.9343 | 0.8774 | 1.207 | 3/4 |
| pair | INT8 | 69.80 | 0.1271 | 0.4280 | 98 | 0.8107 | 0.7850 | 1.552 | 4/4 |
| pair | Mixed | 68.99 | 0.1136 | 0.4081 | 98 | 0.8007 | 0.7861 | 1.483 | 4/4 |

Mixed precision reduced the aligned DiT block footprint from 17.96 to
13.99 GiB. At 7 GiB it kept blocks 0–7 and 46–49 resident, up from a
10-block prefix. The two staging buffers each shrank from 367.8 to
271.2 MiB. Total repeated denoiser transfers fell from 287.31 to 201.25
GiB. This leaves both compute time and the cost of one-time uploads,
which can hide much of the transfer gain. The initial pack reused eight
INT8 blocks and wrote 11.12 GiB of mixed blocks in 37.54 seconds.

All video runs used the expansion and chunk reuse path. Direct GEMM
tuning was measured separately on synthetic projection shapes.

### Packed GEMM crossover

A100 timings in milliseconds for 5376 input and 7168 output features,
using the median of 20 iterations after four warmups. The old INT4 text
path always expanded the weights. The new automatic path uses split-K
GEMM on these 32- and 64-row projections and expansion for long inputs.

| Precision | Rows | Previous auto | New expansion | New direct GEMM | Direct peak MiB | Direct max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8A16 | 32 | 0.1205 | 0.1935 | 0.0868 | 4.31 | 0.00781 |
| W8A16 | 64 | 0.1660 | 0.1768 | 0.0970 | 7.88 | 0.00781 |
| W8A16 | 1024 | 0.8220 | 0.7200 | 0.8427 | 14.00 | 0.00781 |
| W8A16 | 4096 | 2.0290 | 1.9663 | 3.0821 | 56.00 | 0.00781 |
| W4A16 | 32 | 0.2153 | 0.2169 | 0.0902 | 3.94 | 0.00781 |
| W4A16 | 64 | 0.1939 | 0.1941 | 0.1476 | 7.88 | 0.00781 |
| W4A16 | 1024 | 0.8292 | 0.8163 | 1.4414 | 14.00 | 0.00781 |
| W4A16 | 4096 | 2.2711 | 1.5176 | 3.2250 | 56.00 | 0.01562 |

Peak denotes extra allocator bytes during the projection, including its
output. Error compares against PyTorch on the same quantized weights.
The direct kernel can save memory at large M at the cost of throughput.
These crossovers were measured on one A100 and may differ on other GPUs.

### Interpreting the clips

Both mug clips start with a hand already on the handle. The rider in
the market recedes without clearly crossing and separating from the
walkers. Both paired clips show a rider reappearing behind the subject.
The person score in the paired scene includes a background change. For
the face region, the shared-frame cosine fell by 0.0199, and face
detections fell from 113 to 98 frames. Head angle and occlusion affect
this measurement. Lower warp error alongside a smaller movement amplitude
is insufficient evidence for improved physical realism. There is only
one seed per prompt.
