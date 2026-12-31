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
| `transition` | [Woman](person.png), [market](market.png) | 48 | Same woman across a hard cut from the cafe to the rainy street |
| `cut49`, `cut50`, `cut52` | [Woman](person.png), [market](market.png) | 49, 50, 52 | Same hard-cut prompt and event checklist, different seeds |
| `fight` | [Woman](person.png) | 51 | Two adult sparring partners, guard, block, counter and reset |

See [motion-compensated face protection](#motion-compensated-face-protection)
for the eight-case run, [reference-aware transition replay](#reference-aware-transition-replay)
for the seven-case comparison and [joint scheduling](#joint-scheduling)
for the earlier four-case setup.

## Reproduce one pair

Run from the project root after installing DiTJet and the quality dependencies,
preparing H3 and the MUSIQ, DINOv2 and RAFT files, and selecting one GPU as
described in the [project README](../../README.md). All cases except `market`
also require OpenCV with FaceDetectorYN and the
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

## Cross-step reuse and fused blocks

The reference build for this comparison is `db4310f`. Both sides run the
same mixed INT4 H3 RES 20 model and placement policy. Use the reference
build's own `benchmarks/r2v.py` and `src` on the first invocation for an
exact historical baseline. To isolate the three switches on the same
build, run the commands below as written. Keep one GPU visible, use
warmed DiT, text and RefMod caches and choose new output paths.

```bash
case_name=person
prefix="outputs/reuse-$case_name-7g"
budget=(--vram-mib 6528 --allocator-mib 6528)
common=(--recipe r2v --case "$case_name" --quantization mixed-int4
        --int4-edge-blocks 4 --joint-kv --text-quantization int4
        --refmod-cache .ditjet/refmod --qkv-chunk 4096
        --ref-kv-blocks 8 --ref-kv-interval 2)
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --output "$prefix-before.mp4"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --feature-threshold 0.12 \
  --fast-ffn --fast-attention --output "$prefix-after.mp4"
python benchmarks/compare.py --features "$prefix-before.json" "$prefix-after.json"
python benchmarks/quality.py --case "$case_name" "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-quality.json"
python benchmarks/motion.py "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-flow.json"
python benchmarks/blocks.py --tokens 8192 --repeats 20 --output outputs/blocks.json
```

Repeat the video tests for `market` and `pair`. For the uncapped A100 use
`budget=(--vram-mib 40960)` and change the file prefix. Measure the whole
device separately. The 6,528 MiB allocator limit reserves room for CUDA
overhead inside a 7 GiB target. The comparator's `--features` option
allows the three new switches to vary while checking the seed, inputs,
model, precision, requested KV depth, placement policy and hardware.
Check the effective reference KV depth and actual `features.hit_steps`.
For a kernel-only video comparison, omit `--feature-threshold`. Review the
four events per case against the frames and score with `benchmarks/events.py`
as above. Only reuse annotations across files with the same SHA-256.

### Block measurements

On the same A100 PCIe 40 GB, each path used identical packed weights
and 8,192 random BF16 rows with the H3 projection sizes. These are the
medians of 20 CUDA event timings after three warmups, without streaming
or residual reuse. Peak counts additional PyTorch allocations including
the output. Error is relative to the original path on the same inputs.

| Block | Baseline ms | Fused ms | Extra peak MiB, before → after | Max absolute error |
| --- | ---: | ---: | ---: | ---: |
| Mixed middle FFN (INT4) | 21.468 | 20.058 | 638 → 610 | 0 |
| Edge FFN (INT8) | 21.024 | 20.338 | 637 → 609 | 0 |
| Dense attention (INT8) | 28.419 | 24.796 | 691 → 522.4 | 0.000244 |

A small arithmetic difference can accumulate over many blocks. End-to-end
video deltas below include both fusions and approximate residual reuse.

### H3 RES 20 results with all three switches

One serial run per configuration on physical GPU 4, with one fixed seed per
case, 512 × 288, 124 frames at 24 fps. Elapsed time includes verification,
loading, generation and export. The external 500 ms device samples can
miss brief peaks. The uncapped runs use a placement target of 40,960 MiB.
These observations describe an A100, including the tests with a 7 GiB
budget. The times do not estimate RTX 3070 latency.

| Case | Budget | End-to-end s | Time saved | Denoise s | Peak MiB | Denoise swap GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| person | 7 GiB | 71.36 → 60.41 | 15.4% | 54.48 → 43.51 | 7033 → 6925 | 201.25 → 150.94 |
| person | Open | 75.05 → 63.49 | 15.4% | 55.67 → 43.94 | 16775 → 16667 | 0.00 → 0.00 |
| market | 7 GiB | 73.03 → 60.85 | 16.7% | 55.12 → 43.52 | 6885 → 6821 | 201.25 → 150.94 |
| market | Open | 74.24 → 62.83 | 15.4% | 55.02 → 44.32 | 16779 → 16671 | 0.00 → 0.00 |
| pair | 7 GiB | 78.48 → 65.62 | 16.4% | 61.29 → 47.85 | 7051 → 7023 | 201.25 → 156.23 |
| pair | Open | 84.33 → 69.06 | 18.1% | 61.87 → 49.25 | 17003 → 17003 | 0.00 → 0.00 |

Each case has identical video file hashes between budgets within a given
version. The following results therefore apply to both budgets. DINOv2
scores compare each full reference against the generated frame using
the model's center crop. The face column uses only frames with detections
in both versions. Warp MAE uses 8-bit pixel units.

| Case | MUSIQ | Person | Market | Shared face | Visible events / 4 | Warp MAE | Residual px/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 73.88 → 74.17 | 0.7621 → 0.7621 | — | 0.4912 → 0.4924 (124) | 3 → 3 | 0.697 → 0.701 | 0.132 → 0.133 |
| market | 68.75 → 69.31 | — | 0.9343 → 0.9362 | — | 3 → 3 | 1.207 → 1.236 | 0.015 → 0.015 |
| pair | 68.99 → 69.13 | 0.1136 → 0.1174 | 0.8007 → 0.7948 | 0.4110 → 0.4127 (97) | 4 → 4 | 1.483 → 1.484 | 0.332 → 0.328 |

Visible evidence spans below are one-based and inclusive. A dash means the
action could not be confirmed. Occlusion in the pair case concerns the
rider behind the person. In the market it concerns the rider and walkers.

| Case | Event | Before | After |
| --- | --- | ---: | ---: |
| person | grasp | — | — |
| person | lift | 12–28 | 13–29 |
| person | sip | 33–78 | 33–78 |
| person | return | 96–113 | 96–115 |
| market | pedal | 1–42 | 5–43 |
| market | depth | 1–98 | 1–98 |
| market | walk | 1–44 | 1–46 |
| market | occlusion | — | — |
| pair | approach | 1–38 | 1–38 |
| pair | turn | 33–60 | 33–62 |
| pair | return | 68–92 | 70–94 |
| pair | occlusion | 37–104 | 38–106 |

Both versions retained eight KV blocks. The 0.12 gate accepted all five
eligible passes in all six candidate runs. This lowered the number of DiT
block calls from 1,000 to 810 per clip. The largest observed relative change
was 0.0594, so these samples do not establish an optimal threshold. All 20
solver updates ran. The 7 GiB runs kept 12 blocks resident except for the
optimized two-reference case, which kept 11. The average denoiser weight
transfer fell by 24.1%. Both uncapped paths kept all 50 blocks resident.
Mean end-to-end time fell by 16.2% under the budget and 16.4% uncapped.

The hand is already on the mug at the start of each person clip. In both
market clips, the gap between the rider and the walkers narrows without a
clear overlap and separation. In each paired clip the rider becomes
visible again over the subject's shoulder. These are visible prompt
events. The scores cannot establish the rider's trajectory while occluded
or overall physical realism.

Mean MUSIQ rose from 70.54 to 70.87. In the paired case, the face
similarity rose by 0.0017 on 97 common frames and the market score fell
by 0.0059. The right flower-stall crop fell by 0.0146 in the market clip
and 0.0097 in the paired clip. Warp MAE increased slightly in all three
cases. There is no clear evidence of better physics from this sample.

## Motion-aware feature reuse

Use `b50695b` for the fixed-threshold baseline. Run the same mixed INT4
configuration as in [the fused comparison](#cross-step-reuse-and-fused-blocks).
Use the old checkout's own `src` and `benchmarks/r2v.py` for the baseline
and the additional no-reuse video. Keep the model directory, precision,
reference KV, prompt, seed, hardware, fusion switches and caches identical.
The current build also supports all three modes.

```bash
case_name=person
prefix="outputs/guard-$case_name-7g"
budget=(--vram-mib 6528 --allocator-mib 6528)
common=(--recipe r2v --case "$case_name" --quantization mixed-int4
        --int4-edge-blocks 4 --joint-kv --text-quantization int4
        --refmod-cache .ditjet/refmod --qkv-chunk 4096
        --ref-kv-blocks 8 --ref-kv-interval 2 --fast-ffn --fast-attention)
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --feature-threshold 0.12 \
  --output "$prefix-before.mp4"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --feature-threshold 0.12 \
  --motion-guard --output "$prefix-after.mp4"
python benchmarks/compare.py --motion-guard "$prefix-before.json" "$prefix-after.json"
python benchmarks/quality.py --case "$case_name" "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-quality.json"
python benchmarks/motion.py "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-flow.json"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --output "$prefix-full.mp4"
python benchmarks/guard.py --case "$case_name" "$prefix-full.mp4" "$prefix-before.mp4" \
  "$prefix-after.mp4" --output "$prefix-guard.json"
```

Repeat with `market` and `pair`. For the 40 GB uncapped A100 change
`budget` to `(--vram-mib 40960)` and use a fresh prefix. The last two
commands measure drift from a generation without cross-step feature reuse.
They can be shared across budgets only when both versions match their
counterparts byte for byte. Reference KV reuse stays enabled everywhere.
Review and score the four events per case with `benchmarks/events.py`.

### What the protection measures

Only generated video rows enter the motion estimator. It uses the previous
full RES pass's clean latent estimate in time, height and width order. First
differences measure temporal activity. Second differences and differences
between neighbouring patches indicate abrupt change and moving edges. The
local terms subtract a per-frame-pair spatial median and divide by mean
absolute latent magnitude. The most active 1% of patch rows (1 to 64 rows)
are checked for localized feature drift at each group boundary. These
signals are proxies for contact, occlusion and complex motion. They cannot
identify a hand or confirm that an object passes behind another one.

Risk combines normalized mean motion, local peaks and boundary changes with
weights 0.30, 0.45 and 0.25. With one-based pass number `s`, the group limit
is `feature_threshold * depth_scale * (1 - 0.05 * abs(s - 10)) / (1 + 0.5 * risk)`.
The depth scales are 1.00, 0.90 and 0.70. Each group checks the previous
global video/audio condition at its own input and separately tests the
mean of the highest eighth of active-row relative changes, sampling every
64th channel. Both checks can veto reuse. An upstream hit can make
later inputs appear artificially stable. Until a group runs in full,
the gate retains 80% of the maximum previous change in this chain as
a lower bound on drift. The reference noise and refinement
exclusions still apply. These coefficients are heuristics.

### Additional local fidelity checks

The regions are fixed from earlier baseline clips before running the new
policy. They are only used for scoring. The time ranges are one-based,
inclusive. Box coordinates are half-open and measured from the upper left.

| Case | Region | XYXY | Frames |
| --- | --- | --- | --- |
| person | Hand and mug | 152,74,306,286 | 10–115 |
| market | Rider and walkers | 172,94,340,226 | 1–101 |
| pair | Shoulder and rider | 250,70,374,188 | 37–108 |

SSIM measures agreement with the no-reuse video. Temporal MAE compares
signed frame-to-frame RGB differences to the same video in 8-bit units.
Both are sensitive to timing changes. These boxes include background and
can miss a subject that moves outside them. Visual event completion and
reference appearance are assessed separately.

### Comparing fixed and motion-aware reuse on A100

Each row is one matched pair in the order fixed → guarded. All runs
used physical GPU 4 on one A100 PCIe 40 GB with warm caches. The
7 GiB target used a 6,528 MiB allocator limit and the same placement
budget. Peak denotes 500 ms device samples. Sub-sample peaks can be
higher. Open uses a 40,960 MiB placement budget with no allocator cap.

| Case | Budget | Total seconds | Change | Denoise seconds | Peak MiB | Denoise swap GiB | Layer calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 7 GiB | 59.91 → 63.73 | +6.4% | 43.18 → 46.94 | 6925 → 6843 | 150.94 → 179.53 | 810 → 898 |
| person | Open | 62.53 → 66.78 | +6.8% | 44.05 → 47.53 | 16667 → 16819 | 0.00 → 0.00 | 810 → 898 |
| market | 7 GiB | 62.00 → 59.89 | -3.4% | 43.39 → 43.25 | 6821 → 6837 | 150.94 → 159.41 | 810 → 822 |
| market | Open | 62.09 → 63.86 | +2.9% | 43.62 → 44.48 | 16671 → 16823 | 0.00 → 0.00 | 810 → 822 |
| pair | 7 GiB | 64.84 → 68.80 | +6.1% | 47.72 → 51.03 | 7023 → 7051 | 156.23 → 169.47 | 810 → 860 |
| pair | Open | 68.13 → 70.47 | +3.4% | 48.71 → 51.44 | 17003 → 17171 | 0.00 → 0.00 | 810 → 860 |

The fixed gate reused all 38 layers on passes 6, 8, 10, 12 and 14.
The table lists guarded hits by layer group and the number of misses
ascribed to each check. Tie order is global, local, then upstream.

| Case | Layers 9–20 | 21–34 | 35–46 | Global vetoes | Local vetoes | Upstream vetoes | No-reuse seconds (7 GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| person | 8 10 12 | 8 10 12 | 10 12 | 4 | 2 | 1 | 69.45 |
| market | 6 8 10 12 14 | 6 8 10 12 14 | 8 10 12 14 | 0 | 0 | 1 | 68.79 |
| pair | 8 10 12 14 | 8 10 12 14 | 10 12 14 | 2 | 1 | 1 | 73.86 |

Each version's MP4 hashes matched between budgets. All three additional
no-reuse videos were generated under the 7 GiB budget and compared
against both versions in that budget. Scores apply to the identical
uncapped outputs too.

| Case | Whole SSIM | Region SSIM | Region SSIM P05 | Temporal MAE | Temporal error P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| person | 0.9529 → 0.9671 | 0.8963 → 0.9424 | 0.7707 → 0.9293 | 4.1050 → 2.3261 | 12.9133 → 4.0811 |
| market | 0.9404 → 0.9426 | 0.9325 → 0.9336 | 0.9228 → 0.9264 | 2.2824 → 2.2902 | 5.7453 → 5.7954 |
| pair | 0.9351 → 0.9404 | 0.9233 → 0.9317 | 0.9019 → 0.9165 | 2.8771 → 2.7921 | 4.7554 → 4.5608 |

DINOv2 scores use center crops and, where applicable, detected face
crops on common frames only. RAFT warp MAE measures errors between
neighbouring frames in the same clip. It is independent of the separate
no-reuse comparison above.

| Case | MUSIQ | Person | Market | Shared face | Visible events / 4 | Warp MAE | Residual px/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 74.17 → 74.16 | 0.7621 → 0.7623 | — | 0.4924 → 0.4949 (124) | 3 → 3 | 0.701 → 0.716 | 0.133 → 0.139 |
| market | 69.31 → 69.16 | — | 0.9362 → 0.9345 | — | 3 → 3 | 1.236 → 1.217 | 0.015 → 0.015 |
| pair | 69.13 → 69.51 | 0.1174 → 0.1135 | 0.7948 → 0.7929 | 0.4100 → 0.4056 (97) | 4 → 4 | 1.484 → 1.479 | 0.328 → 0.328 |

Event spans are one-based and inclusive. A dash means the action was
absent or could not be confirmed from the rendered frames.

| Case | Event | Fixed | Guarded |
| --- | --- | ---: | ---: |
| person | grasp | — | — |
| person | lift | 13–29 | 12–28 |
| person | sip | 33–78 | 33–78 |
| person | return | 96–115 | 96–114 |
| market | pedal | 5–43 | 4–43 |
| market | depth | 1–98 | 1–101 |
| market | walk | 1–46 | 1–46 |
| market | occlusion | — | — |
| pair | approach | 1–38 | 1–38 |
| pair | turn | 33–62 | 33–60 |
| pair | return | 70–94 | 68–92 |
| pair | occlusion | 38–106 | 36–104 |

Compared to fixed reuse, mean latency increased by 3.0% under the 7 GiB
budget and 4.3% uncapped. Under the budget, guarded runs took 9.3% less
time than disabling reuse. In the market budget run, 1.61 of the observed
2.11 seconds saved came from video decoding. Avoid interpreting the
single-run change as a consistent speedup. Region temporal error fell
43.3% for the hand and 3.0% for the shoulder, and rose 0.3% in the market.
The paired case lost 0.0044 on common face frames and 0.0020 against
the market reference. Both policies achieved 10 of 12 visible events.

These are single-seed observations. During development, an earlier gate
rejected all 15 group decisions for the person and reused all three
groups on only one pass for the market. We adjusted the risk penalty
and depth scales and added the upstream floor after inspecting those
two traces. They are excluded from the tables. The final configuration
was fixed for all six guarded runs. The person and market examples are
therefore also calibration cases.

In frames 121–124 of the person clip, the hand leaves the mug handle
with protection and with reuse disabled. The fixed gate keeps the hand
on the handle. This observation falls outside the prespecified local
window and earns no extra checklist point. Both versions begin with the
hand on the handle. The market clips show no clear rider and walker
overlap followed by separation. The double-reference clips show a blue
rider reappearing over the shoulder. One visible event cannot establish
the full trajectory through an occlusion.

## Selective token recomputation

Use the same physical GPU, model revision and warm caches for both runs.
The baseline here uses `fcb8549` and the same motion guard as the candidate.
The current code can run either version. The following example keeps
only physical device 4 visible. Confirm its UUID on the target host first.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)"
case_name=person
prefix="outputs/selective-$case_name-7g"
budget=(--vram-mib 6528 --allocator-mib 6528)
common=(--recipe r2v --case "$case_name" --quantization mixed-int4
        --int4-edge-blocks 4 --joint-kv --text-quantization int4
        --refmod-cache .ditjet/refmod --qkv-chunk 4096
        --ref-kv-blocks 8 --ref-kv-interval 2 --fast-ffn --fast-attention)
gate=(--feature-threshold 0.12 --motion-guard)
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" "${gate[@]}" \
  --output "$prefix-before.mp4"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" "${gate[@]}" \
  --token-recompute --output "$prefix-after.mp4"
python benchmarks/compare.py --token-recompute "$prefix-before.json" "$prefix-after.json"
python benchmarks/quality.py --case "$case_name" "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-quality.json"
python benchmarks/motion.py "$prefix-before.mp4" "$prefix-after.mp4" \
  --output "$prefix-flow.json"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --output "$prefix-full.mp4"
python benchmarks/guard.py --case "$case_name" "$prefix-full.mp4" \
  "$prefix-before.mp4" "$prefix-after.mp4" --output "$prefix-guard.json"
```

Repeat for `market` and `pair`. For uncapped runs on a 40 GB card use
`budget=(--vram-mib 40960)` and change the prefix. Review the original
clips and record the four events per case with `benchmarks/events.py`.
The fixed measurement windows from the preceding section are for
evaluation only. A timestamp shift also lowers local similarity.

Use the candidate's `features.tokens.rows` as the packed sequence length
for both versions. Multiply it by the total number of executed transformer
blocks, then subtract `saved_query_rows` (zero for the baseline).
This counts actual query and FFN input rows across the 50 main blocks.
Key and value projections still cover every row in a partial block.
A partial call also loads its full weights when the block is swapped.
The history counters report copies separately from weight swaps.

### Comparing whole-group and selective recomputation on A100

Each row is one matched pair in the order whole → selective. All runs
used physical GPU 4 on one A100 PCIe 40 GB with warm caches. The
7 GiB target used a 6,528 MiB allocator limit and the same placement
budget. Peak denotes 500 ms device samples. Sub-sample peaks can be
higher. Open uses a 40,960 MiB placement budget with no allocator cap.

| Case | Budget | Total seconds | Change | Denoise seconds | Peak MiB | Denoise swap GiB | Layer calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 7 GiB | 63.69 → 65.21 | +2.4% | 46.58 → 48.25 | 6843 → 6851 | 179.53 → 179.53 | 898 → 898 |
| person | Open | 65.43 → 64.30 | -1.7% | 47.07 → 45.91 | 16819 → 18899 | 0.00 → 0.00 | 898 → 898 |
| market | 7 GiB | 60.51 → 61.62 | +1.8% | 43.59 → 45.14 | 6837 → 6839 | 159.41 → 159.41 | 822 → 822 |
| market | Open | 62.65 → 62.56 | -0.1% | 44.12 → 43.90 | 16823 → 18901 | 0.00 → 0.00 | 822 → 822 |
| pair | 7 GiB | 67.05 → 72.75 | +8.5% | 50.10 → 53.95 | 7051 → 7023 | 169.47 → 174.77 | 860 → 860 |
| pair | Open | 69.76 → 68.75 | -1.4% | 50.77 → 49.82 | 17171 → 19251 | 0.00 → 0.00 | 860 → 860 |

Each partial invocation includes all non-target rows. The history
is kept in pinned host memory for 7 GiB and device memory for Open.
The table reports the two extra transfer directions for the capped case.

| Case | Partial calls | Selected video rows per group update | Partial Q rows / dense | Q and FFN rows across all calls | D2H / H2D GiB |
| --- | ---: | --- | ---: | ---: | ---: |
| person | 50 | 404, 395, 372, 397 of 5328 | 90,110 / 336,950 | 6,051,622 → 5,804,782 | 10.14 / 2.67 |
| market | 12 | 509 of 5328 | 23,160 / 80,988 | 5,547,678 → 5,489,850 | 10.14 / 0.64 |
| pair | 38 | 497, 470, 543 of 5328 | 108,056 / 291,460 | 6,596,200 → 6,412,796 | 10.14 / 2.03 |

Each version's MP4 hashes matched between budgets. We reused the three
previously verified no-reuse videos generated under the 7 GiB budget and compared
them against both versions in that budget. Scores apply to the identical
uncapped outputs too.

| Case | Whole SSIM | Region SSIM | Region SSIM P05 | Temporal MAE | Temporal error P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| person | 0.9671 → 0.9655 | 0.9424 → 0.9421 | 0.9293 → 0.9292 | 2.3261 → 2.3729 | 4.0811 → 4.0526 |
| market | 0.9426 → 0.9326 | 0.9336 → 0.9316 | 0.9264 → 0.9227 | 2.2902 → 2.2701 | 5.7954 → 5.6104 |
| pair | 0.9404 → 0.9371 | 0.9317 → 0.9207 | 0.9165 → 0.8949 | 2.7921 → 3.0085 | 4.5608 → 4.9181 |

DINOv2 scores use center crops and, where applicable, detected face
crops on common frames only. RAFT warp MAE measures errors between
neighbouring frames in the same clip. It is independent of the separate
no-reuse comparison above.

| Case | MUSIQ | Person | Market | Shared face | Visible events / 4 | Warp MAE | Residual px/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 74.16 → 74.27 | 0.7623 → 0.7615 | — | 0.4949 → 0.5004 (124) | 3 → 3 | 0.716 → 0.711 | 0.139 → 0.139 |
| market | 69.16 → 68.86 | — | 0.9345 → 0.9336 | — | 3 → 3 | 1.217 → 1.230 | 0.015 → 0.015 |
| pair | 69.51 → 69.22 | 0.1135 → 0.1136 | 0.7929 → 0.7966 | 0.4056 → 0.4058 (97) | 4 → 4 | 1.479 → 1.479 | 0.328 → 0.328 |

Event spans are one-based and inclusive. A dash means the action was
absent or could not be confirmed from the rendered frames.

| Case | Event | Whole | Selective |
| --- | --- | ---: | ---: |
| person | grasp | — | — |
| person | lift | 12–28 | 12–28 |
| person | sip | 33–78 | 33–78 |
| person | return | 96–114 | 96–114 |
| market | pedal | 4–43 | 3–42 |
| market | depth | 1–101 | 1–101 |
| market | walk | 1–46 | 3–48 |
| market | occlusion | — | — |
| pair | approach | 1–38 | 1–38 |
| pair | turn | 33–60 | 33–61 |
| pair | return | 68–92 | 67–92 |
| pair | occlusion | 36–104 | 35–103 |

### Interpretation

Across the three cases, partial updates used 221,326 of 709,398
query rows. The full denoising stack used 17,707,428 instead of
18,195,500 rows, a 2.68% reduction. Both variants skipped equal numbers
of full layer calls in each case. In the two-reference clip, the last
group changed its protected pass from 8 to 14. The row counts account
for this difference.

Mean end-to-end time rose from 63.75 to 66.53 s with the 7 GiB target.
The 2.03 GiB history wrote 10.14 GiB to the host per request and
read back 0.64–2.67 GiB. An early attempt retained transient activations
during copies and hit the 6,528 MiB allocator limit in the pair case.
All selective runs above used a fixed 69–79 MiB staging buffer allocated
before placement. This reduced the number of resident layers for the
pair from 11 to 10 and added 5.30 GiB of weight transfers. The reference
KV depth remained eight.

With no cap, mean time fell from 65.95 to 65.21 s, including a change
from 47.32 to 46.55 s for denoising. Keeping history on device increased
the largest sampled peak by 2,080 MiB. These are single runs with one
seed per case. Small differences can be timing noise. The feature stays
opt-in, particularly for host-offloaded inference.

The same 10 of 12 events were visible in both variants. Region SSIM
declined most around the shoulder in the two-reference case. At frame
80 it fell from 0.9167 to 0.8873 against the same no-reuse clip. The
associated mean temporal error increased from 2.7921 to 3.0085 across
the evaluation window. Use the whole-group guard for this case when
local fidelity matters. These measurements describe agreement with
another generated clip and visible actions, without physical ground truth.

## Compressed activation history

Use the model, dependencies, cache setup and GPU isolation from
[selective token recomputation](#selective-token-recomputation).
The full-history baseline uses commit `7a82c3d`, which only supports
the original BF16 policy. Omit `--token-history bf16` on that revision.
The commands below run both policies on the current build. The group-only
control checks whether selective replay still regresses against the
version using only motion protection.

```bash
case_name=pair
prefix="outputs/history-$case_name-7g"
budget=(--vram-mib 6528 --allocator-mib 6528)
common=(--recipe r2v --case "$case_name" --quantization mixed-int4
        --int4-edge-blocks 4 --joint-kv --text-quantization int4
        --refmod-cache .ditjet/refmod --qkv-chunk 4096
        --ref-kv-blocks 8 --ref-kv-interval 2 --fast-ffn --fast-attention)
gate=(--feature-threshold 0.12 --motion-guard)
for codec in bf16 int8; do
  python benchmarks/r2v.py "${common[@]}" "${budget[@]}" "${gate[@]}" \
    --token-recompute --token-history "$codec" --output "$prefix-$codec.mp4"
done
python benchmarks/compare.py --token-history "$prefix-bf16.json" "$prefix-int8.json"
python benchmarks/quality.py --case "$case_name" "$prefix-bf16.mp4" "$prefix-int8.mp4" \
  --output "$prefix-quality.json"
python benchmarks/motion.py "$prefix-bf16.mp4" "$prefix-int8.mp4" --output "$prefix-flow.json"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --output "$prefix-full.mp4"
python benchmarks/guard.py --case "$case_name" "$prefix-full.mp4" \
  "$prefix-bf16.mp4" "$prefix-int8.mp4" --output "$prefix-guard.json"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" "${gate[@]}" --output "$prefix-group.mp4"
python benchmarks/compare.py --token-recompute "$prefix-group.json" "$prefix-int8.json"
```

Repeat for `person` and `market`. For an uncapped 40 GB A100, use a
new prefix and `budget=(--vram-mib 40960)`. As before, label the four
visible actions per scene and use `benchmarks/events.py` to validate
the evidence against the clip hashes. Keep the same no-reuse control
and evaluation windows for the two policies within each budget.

### Comparing full BF16 and on-demand INT8 history on A100

Each row is one matched pair in the order BF16 → INT8. All runs
used physical GPU 4 on one A100 PCIe 40 GB with warm caches. The
7 GiB target used a 6,528 MiB allocator limit and the same placement
budget. Peak denotes 500 ms device samples. Sub-sample peaks can be
higher. Open uses a 40,960 MiB placement budget with no allocator cap.

| Case | Budget | Total seconds | Change | Denoise seconds | Peak MiB | Denoise swap GiB | Layer calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 7 GiB | 64.70 → 57.76 | -10.7% | 48.16 → 41.59 | 6851 → 6869 | 179.53 → 182.71 | 898 → 910 |
| person | Open | 64.45 → 60.23 | -6.5% | 46.04 → 41.56 | 18899 → 17157 | 0.00 → 0.00 | 898 → 910 |
| market | 7 GiB | 61.35 → 54.62 | -11.0% | 44.98 → 38.19 | 6785 → 6867 | 159.41 → 159.41 | 822 → 822 |
| market | Open | 62.26 → 56.96 | -8.5% | 43.87 → 38.60 | 18901 → 17139 | 0.00 → 0.00 | 822 → 822 |
| pair | 7 GiB | 68.67 → 61.69 | -10.2% | 51.88 → 44.85 | 7023 → 7023 | 174.77 → 169.47 | 860 → 860 |
| pair | Open | 68.89 → 64.04 | -7.0% | 49.98 → 45.37 | 19251 → 17387 | 0.00 → 0.00 | 860 → 860 |

Both variants used selective token recomputation. The table counts
layer snapshots over all five opportunities, including unused captures.
The two transfer columns cover history only in the capped case. Both
versions kept history on the GPU without the cap.

| Case | Saved layers | Partial calls | D2H GiB | H2D GiB | Resident layers (7 GiB) | Queries across main layers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 190 → 60 | 50 → 36 | 10.14 → 1.63 | 2.67 → 0.98 | 11 → 11 | 5,804,782 → 5,954,926 |
| market | 190 → 24 | 12 → 12 | 10.14 → 0.65 | 0.64 → 0.33 | 11 → 11 | 5,489,850 → 5,489,850 |
| pair | 190 → 48 | 38 → 12 | 10.14 → 1.30 | 2.03 → 0.33 | 10 → 11 | 6,412,796 → 6,545,980 |

Each version's MP4 hashes matched between budgets. We reused the three
previously verified no-reuse videos generated under the 7 GiB budget and compared
them against both versions in that budget. Scores apply to the identical
uncapped outputs too.

| Case | Whole SSIM | Region SSIM | Region SSIM P05 | Temporal MAE | Temporal error P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| person | 0.9655 → 0.9657 | 0.9421 → 0.9400 | 0.9292 → 0.9222 | 2.3729 → 2.3677 | 4.0526 → 4.2194 |
| market | 0.9326 → 0.9396 | 0.9316 → 0.9310 | 0.9227 → 0.9221 | 2.2701 → 2.2659 | 5.6104 → 5.6330 |
| pair | 0.9371 → 0.9412 | 0.9207 → 0.9361 | 0.8949 → 0.9182 | 3.0085 → 2.7600 | 4.9181 → 4.6358 |

DINOv2 scores use center crops and, where applicable, detected face
crops on common frames only. RAFT warp MAE measures errors between
neighbouring frames in the same clip. It is independent of the separate
no-reuse comparison above.

| Case | MUSIQ | Person | Market | Shared face | Visible events / 4 | Warp MAE | Residual px/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 74.27 → 74.17 | 0.7615 → 0.7613 | — | 0.5004 → 0.4943 (124) | 3 → 3 | 0.711 → 0.709 | 0.139 → 0.141 |
| market | 68.86 → 69.09 | — | 0.9336 → 0.9362 | — | 3 → 3 | 1.230 → 1.229 | 0.015 → 0.015 |
| pair | 69.22 → 69.17 | 0.1136 → 0.1120 | 0.7966 → 0.7992 | 0.4074 → 0.4061 (96) | 4 → 4 | 1.479 → 1.482 | 0.328 → 0.327 |

Event spans are one-based and inclusive. A dash means the action was
absent or could not be confirmed from the rendered frames.

| Case | Event | BF16 | INT8 |
| --- | --- | ---: | ---: |
| person | grasp | — | — |
| person | lift | 12–28 | 12–28 |
| person | sip | 33–78 | 33–78 |
| person | return | 96–114 | 96–114 |
| market | pedal | 3–42 | 3–42 |
| market | depth | 1–101 | 1–101 |
| market | walk | 3–48 | 3–48 |
| market | occlusion | — | — |
| pair | approach | 1–38 | 1–38 |
| pair | turn | 33–61 | 33–61 |
| pair | return | 67–92 | 67–92 |
| pair | occlusion | 35–103 | 35–103 |

### Memory, transfer and local fidelity

Each history layer stores signed INT8 codes and one BF16 absolute
maximum per 128 values. Capacity covers the largest eligible group.
At 5,328 video rows and width 5,376 this takes 388.41 MiB, down from
2,076.05 MiB. Group prediction reduced total captures across the
three scenes from 570 to 132. At 7 GiB the mean history traffic per
clip fell from 11.92 to 1.73 GiB in both directions combined. Counting
denoising weight swaps as well, the reduction was 5.94%. These counters
exclude other stages and transfers.

Fifteen guaranteed dense passes admitted 45 prefetches across group
boundaries under the cap. The five conditional passes still enforced
the group boundaries. A single 27.74 MiB staging slot left room for
11 resident layers in the two-reference run, up from 10. The guard
kept eight reference KV blocks in all cases.

### Timing breakdown

The intermediate build included compressed history, group selection,
cross-group prefetch and multi-reference protection. The final build
also pipelined AdaLN projection uploads. This stage still transfers
24.23 GiB at the original precision. It uses two 496.31 MiB slots on
each side of PCIe while building each request's tables. They are released
before denoiser placement. Disabling prefetch or having insufficient
space for two slots retains the sequential path. The MP4 files matched
the intermediate build byte for byte in all six comparisons.

| Case | Group only, 7 GiB | Intermediate, 7 GiB | Final, 7 GiB | Intermediate, open | Final, open |
| --- | ---: | ---: | ---: | ---: | ---: |
| person | 62.82 | 63.34 | 57.76 | 64.96 | 60.23 |
| market | 60.30 | 60.53 | 54.62 | 62.49 | 56.96 |
| pair | 67.08 | 68.02 | 61.69 | 69.40 | 64.04 |
| Mean | 63.40 | 63.96 | 58.02 | 65.62 | 60.41 |

All timings are in seconds. With the 7 GiB limit the intermediate
build still took 0.89% longer than the group-only control. The
final build reduced total time by 8.48% against that control and
10.61% against BF16 history (64.91 → 58.02 s). Uncapped, mean
time fell from 65.20 to 60.41 s and peak sampled memory fell by
1,864 MiB. These are combined gains, including the AdaLN change.
Each case uses one seed and one generation per configuration. Small
differences may reflect run-to-run variation.

### 7 GiB control with the same AdaLN uploads

To measure the remaining cost, we repeated the group-only runs in a
separate copy. The only code change was passing `options=opts` to
`cache_adaln` for the group-only control in `engine.py`. This enabled
the same two-slot pipeline on both sides. The three group-only MP4s
were identical to their earlier counterparts. Selective runs also used
the new boundary prefetch, placement and protection policies.

| Case | Group only, s | Selective INT8, s | Total change | Denoise seconds |
| --- | ---: | ---: | ---: | ---: |
| person | 57.66 | 57.76 | +0.16% | 41.36 → 41.59 |
| market | 54.51 | 54.62 | +0.20% | 38.17 → 38.19 |
| pair | 61.55 | 61.69 | +0.24% | 44.99 → 44.85 |
| Mean | 57.91 | 58.02 | +0.20% | 41.50 → 41.54 |

With sequential AdaLN uploads, BF16 selective recomputation took
2.38% longer than group-only protection. With pipelined uploads on
both sides, mean total duration was 0.20% longer
for selective recomputation. A single sample per case cannot resolve
small timing differences. The two-reference crop scored 0.9317 SSIM
with group-only protection and 0.9361 with compressed selective
recomputation, both against the same no-reuse output.

### Multi-reference occlusion

The two-reference shoulder crop improved from 0.9207 to 0.9361
mean SSIM and from 3.0085 to 2.7600 temporal MAE against the same
no-reuse video. Early layout changes used a full update. Pass 8
updated 1,143 video tokens per layer in the last group. Frame 80
improved from 0.8873 to 0.9139 SSIM. The table subdivides the existing
crop window using approximate action phases. Temporal MAE excludes
pairs crossing an interval boundary.

| Frames | Phase | Region SSIM | Temporal MAE |
| --- | --- | ---: | ---: |
| 37–51 | Entering | 0.9237 → 0.9319 | 3.4919 → 3.3721 |
| 52–86 | Mostly hidden | 0.9100 → 0.9334 | 3.1220 → 2.7154 |
| 87–108 | Reappearing | 0.9357 → 0.9434 | 2.4483 → 2.3450 |

The person and market region SSIM declined slightly. The right flower
stall's DINOv2 score fell from 0.8048 to 0.7820 despite the increase in
whole-image market similarity. Both policies showed 10 of 12 events.

## Compact weight transport

Use the same GPU isolation, hardware, caches and reference setup as
[the previous test](#compressed-activation-history). The baseline is
commit `7a696c7`. To repeat the test on the new version, omit both
new switches for the baseline. Each timing includes warm file checks,
encoding, generation, decoding and export. It excludes Python startup,
pack construction and scoring. Use fresh output names.

```bash
ditjet prequantize --workflow ref2va --quantization mixed-int4 \
  --int4-edge-blocks 4 --int8-cache .ditjet/int8-cache --compact-weights

case_name=person
prefix="outputs/transport-$case_name-7g"
budget=(--allocator-mib 6528 --vram-mib 6528)
common=(--recipe r2v --case "$case_name" --quantization mixed-int4
        --int4-edge-blocks 4 --joint-kv --text-quantization int4
        --refmod-cache .ditjet/refmod --qkv-chunk 4096
        --ref-kv-blocks 8 --ref-kv-interval 2 --fast-ffn --fast-attention)
gate=(--motion-guard --feature-threshold 0.12 --token-recompute --token-history int8)
run=("${common[@]}" "${budget[@]}" "${gate[@]}")
python benchmarks/r2v.py "${run[@]}" --output "$prefix-before.mp4"
python benchmarks/r2v.py "${run[@]}" --compact-weights --detail-guard --output "$prefix-after.mp4"
python benchmarks/compare.py --transport "$prefix-before.json" "$prefix-after.json"
python benchmarks/r2v.py "${common[@]}" "${budget[@]}" --output "$prefix-full.mp4"
clips=("$prefix-before.mp4" "$prefix-after.mp4")
python benchmarks/guard.py --case "$case_name" "$prefix-full.mp4" "${clips[@]}" --output "$prefix-guard.json"
python benchmarks/quality.py --case "$case_name" "${clips[@]}" --output "$prefix-quality.json"
python benchmarks/motion.py "${clips[@]}" --output "$prefix-flow.json"
```

Repeat with `market` and `pair`. Change the output prefix and set
`budget=(--vram-mib 40960)` for uncapped runs. The independent weight
control adds only `--compact-weights` to the baseline. Record visible
events per unique MP4 as described in the [event rubric](#reading-scores)
and validate the frame ranges with `benchmarks/events.py`. The command
examples use the default cache paths. Use the same RefMod directory for
both sides when reusing earlier cached reference encodings.

### Measurements on A100

Each row is one matched pair in the order baseline → compact transfers with detail protection. All runs
used physical GPU 4 on one A100 PCIe 40 GB with warm caches. The
7 GiB target used a 6,528 MiB allocator limit and the same placement
budget. Peak denotes 500 ms device samples. Sub-sample peaks can be
higher. Open uses a 40,960 MiB placement budget with no allocator cap.

| Case | Budget | Total seconds | Change | Denoise seconds | Peak MiB | Denoise swap GiB | Layer calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 7 GiB | 58.26 → 57.56 | -1.2% | 41.41 → 41.01 | 6869 → 7011 | 182.71 → 163.72 | 910 → 924 |
| person | Open | 60.03 → 61.06 | +1.7% | 41.50 → 41.89 | 17157 → 16269 | 0.00 → 0.00 | 910 → 924 |
| market | 7 GiB | 55.40 → 54.26 | -2.1% | 38.30 → 36.93 | 6867 → 7009 | 159.41 → 139.38 | 822 → 822 |
| market | Open | 57.30 → 56.78 | -0.9% | 38.77 → 37.60 | 17139 → 16269 | 0.00 → 0.00 | 822 → 822 |
| pair | 7 GiB | 61.80 → 61.79 | -0.02% | 44.97 → 43.61 | 7023 → 7023 | 169.47 → 152.42 | 860 → 860 |
| pair | Open | 64.15 → 63.95 | -0.3% | 45.48 → 44.48 | 17387 → 17003 | 0.00 → 0.00 | 860 → 860 |

Both variants used selective token recomputation. The table counts
layer snapshots over all five opportunities, including unused captures.
The two transfer columns cover history only in the capped case. Both
versions kept history on the GPU without the cap.

| Case | Saved layers | Partial calls | D2H GiB | H2D GiB | Resident layers (7 GiB) | Queries across main layers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 60 → 24 | 36 → 0 | 1.63 → 0.65 | 0.98 → 0.00 | 11 → 13 | 5,954,926 → 6,226,836 |
| market | 24 → 24 | 12 → 12 | 0.65 → 0.65 | 0.33 → 0.33 | 11 → 13 | 5,489,850 → 5,489,850 |
| pair | 48 → 48 | 12 → 12 | 1.30 → 1.30 | 0.33 → 0.33 | 11 → 12 | 6,545,980 → 6,545,980 |

Each version's MP4 hashes matched between budgets. We reused the three
previously verified no-reuse videos generated under the 7 GiB budget and compared
them against both versions in that budget. Scores apply to the identical
uncapped outputs too.

| Case | Whole SSIM | Region SSIM | Region SSIM P05 | Temporal MAE | Temporal error P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| person | 0.9657 → 0.9681 | 0.9400 → 0.9474 | 0.9222 → 0.9359 | 2.3677 → 2.1402 | 4.2194 → 3.5850 |
| market | 0.9396 → 0.9396 | 0.9310 → 0.9310 | 0.9221 → 0.9221 | 2.2659 → 2.2659 | 5.6330 → 5.6330 |
| pair | 0.9412 → 0.9412 | 0.9361 → 0.9361 | 0.9182 → 0.9182 | 2.7600 → 2.7600 | 4.6358 → 4.6358 |

DINOv2 scores use center crops and, where applicable, detected face
crops on common frames only. RAFT warp MAE measures errors between
neighbouring frames in the same clip. It is independent of the separate
no-reuse comparison above.

| Case | MUSIQ | Person | Market | Shared face | Visible events / 4 | Warp MAE | Residual px/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 74.17 → 74.16 | 0.7613 → 0.7632 | — | 0.4943 → 0.4980 (124) | 3 → 3 | 0.709 → 0.716 | 0.141 → 0.140 |
| market | 69.09 → 69.09 | — | 0.9362 → 0.9362 | — | 3 → 3 | 1.229 → 1.229 | 0.015 → 0.015 |
| pair | 69.17 → 69.17 | 0.1120 → 0.1120 | 0.7992 → 0.7992 | 0.4061 → 0.4061 (96) | 4 → 4 | 1.482 → 1.482 | 0.327 → 0.327 |

Event spans are one-based and inclusive. A dash means the action was
absent or could not be confirmed from the rendered frames.

| Case | Event | Baseline | Candidate |
| --- | --- | ---: | ---: |
| person | grasp | — | — |
| person | lift | 12–28 | 12–28 |
| person | sip | 33–78 | 33–78 |
| person | return | 96–114 | 97–114 |
| market | pedal | 3–42 | 3–42 |
| market | depth | 1–101 | 1–101 |
| market | walk | 3–48 | 3–48 |
| market | occlusion | — | — |
| pair | approach | 1–38 | 1–38 |
| pair | turn | 33–61 | 33–61 |
| pair | return | 67–92 | 67–92 |
| pair | occlusion | 35–103 | 35–103 |

### Transfer accounting and overlap

The model check expanded every one of the 216 INT8 and 84 INT4
projections on the same GPU and compared the BF16 matrices element
by element. They matched exactly. Converting an existing plain cache
to the additional compact packs took 26.85 s and used 12.92 GiB on disk.
CUDA event time for repeated uploads overlaps layer computation.

| Average of three clips | Original | Compact transfers and detail protection |
| --- | ---: | ---: |
| Repeated 7 GiB uploads, GiB | 170.53 | 151.84 |
| Repeated 7 GiB copy time, s | 14.95 | 13.30 |
| 7 GiB uploads plus history, GiB | 200.17 | 180.90 |
| Uncapped main layer upload, GiB | 13.99 | 12.92 |
| Uncapped repeated uploads, GiB | 0.00 | 0.00 |

The combined row counts resident and swapped main weights, AdaLN
projection uploads and both directions of activation traffic. It
excludes other model stages and small auxiliary tensors. Replacing
only the encoded layer sizes at the original call counts and placement
accounts for 12.24 GiB less repeated traffic. Substituting the new
resident sets then saved 7.53 GiB. Changed call counts added back
1.07 GiB on average. The decomposition depends on the substitution order.

At 7 GiB mean denoising time was 41.56 → 40.52 s
and total time was 58.49 → 57.87 s. Uncapped, the
corresponding figures were 41.92 → 41.33 s and
60.49 → 60.60 s. In a separate six-run check, the same
compact packs and detail gate with sequential validation took
59.76 s at 7 GiB and 61.89 s uncapped on average. Overlapping validation
with AdaLN uploads produced byte-identical clips in every case.
Each configuration was measured once per seed. Small changes in wall
time may be within run-to-run variation.

### Detail protection and visible contact

On the person case at 7 GiB, the extra run with only compact weights
and overlapped loading took 58.20 s and transferred
160.51 GiB of swapped main weights. This output
matched the baseline MP4 exactly. Adding the detail gate changed
denoising from 40.49 to 41.01 s, with
163.72 GiB transferred. Passes 6 and 8 refreshed
the first group in full. The two other groups measured the new inputs
and refreshed as well. The person case did more work to protect contact.

The original fixed hand-and-cup region is unchanged. The additional
64 × 64 grip region follows hand centers annotated on the no-reuse
control at frames 1, 9, …, 121, with linear interpolation. The last
three frames use the final center. Both versions use exactly the same
trajectory. It is an evaluation crop only. Temporal comparisons within
each phase exclude crossing pairs.

| Phase | Frames | Grip SSIM | P05 | Temporal MAE |
| --- | ---: | ---: | ---: | ---: |
| Hold | 1–11 | 0.9502 → 0.9542 | 0.9472 → 0.9478 | 2.9364 → 2.7623 |
| Lift | 12–32 | 0.9474 → 0.9509 | 0.9339 → 0.9379 | 6.2321 → 6.0297 |
| Sip | 33–78 | 0.9471 → 0.9523 | 0.9320 → 0.9297 | 4.0580 → 3.9173 |
| Lower | 79–105 | 0.8690 → 0.9312 | 0.8215 → 0.9101 | 8.6800 → 6.6778 |
| Release | 106–124 | 0.8787 → 0.9419 | 0.8061 → 0.9160 | 4.4553 → 2.9707 |
| Full clip | 1–124 | 0.9200 → 0.9460 | 0.8416 → 0.9196 | 5.3819 → 4.6360 |

The market and two-reference outputs each matched their baseline
MP4s byte for byte. The shoulder occlusion retained 0.9361 region
SSIM and 2.7600 temporal MAE. The events measure visible prompt
completion. They cannot establish a hidden object's physical path.

## Adaptive residency

The baseline is `d06aded` with fixed 4,096-row QKV and 1,024-row FFN
chunks. Both sides use the same reference digests and order, 512 × 288
geometry, 124 frames, 24 fps, per-case seed, RES 20 schedule, verified
warm caches and protection settings. Each timed run launches in its own
process on physical A100 PCIe 40 GB number 4. All allocator limits use
the same 1,536 MiB workspace reserve. CUDA saw 40,339 MiB on this board.

### Reproduction

Select the assigned GPU before launching Python. Run from the repository
root with the two revisions in separate checkouts, sharing prepared
weights and cache paths. Set `baseline` to the checkout at `d06aded`.
The example assumes the dependencies are installed in the active
environment. Use fresh output filenames.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
common=(--recipe r2v --refmod-cache .ditjet/p6/refmod --ref-kv-blocks 8
  --ref-kv-interval 2 --text-quantization int4 --quantization mixed-int4
  --int4-edge-blocks 4 --joint-kv --feature-threshold 0.12
  --fast-ffn --fast-attention --motion-guard --token-recompute
  --token-history int8 --compact-weights --detail-guard)
for mode in 7g 14g open; do
  case "$mode" in
    7g) budget=(--allocator-mib 6528 --vram-mib 6528) ;;
    14g) budget=(--allocator-mib 13696 --vram-mib 13696) ;;
    open) budget=(--vram-mib 40339) ;;
  esac
  for scene in person market pair; do
    prefix="outputs/profiles-$scene-$mode"
    PYTHONPATH="$baseline/src" python "$baseline/benchmarks/r2v.py" \
      "${common[@]}" --case "$scene" "${budget[@]}" --qkv-chunk 4096 \
      --output "$prefix-before.mp4"
    PYTHONPATH="$PWD/src" python benchmarks/r2v.py \
      "${common[@]}" --case "$scene" --vram-profile "$mode" \
      --output "$prefix-after.mp4"
    python benchmarks/compare.py --adaptive "$prefix-before.json" "$prefix-after.json"
  done
done
```

For each scene, pass all six MP4s in the same order to
`benchmarks/quality.py --case` and `benchmarks/motion.py`.
Use `benchmarks/guard.py --case` with the existing 7 GiB no-reuse
control and the matching 7 GiB before/after pair. The control uses
the same inputs, schedule, precision and KV prefix. Reuse local
measurements across profiles only after checking exact file digests.
The `--adaptive` comparison checks the device, allocator limit, planning
limit, active KV depth, feature protection, quantization and kernels.

### What changed

The bounded profiles allow 640 MiB outside PyTorch. The manual baseline
and adaptive builds both used expandable segments for the comparison.
In a preliminary run without that setting the 14 GiB baseline failed to
allocate a 250 MiB intermediate during two-image text conditioning.
Only complete runs with the common allocator configuration enter the
comparison. A final separate check used the default allocator.

The joint planner can place the compressed history on device before all
weights fit. This requires enough budget after KV for the prefetch slots,
at least three quarters of the weight bytes and a history allocation of at
most one sixteenth of that budget. When all weights fit, history must fit
alongside them. With pinned history, a replay-sized gap takes precedence
over optional BF16 expansions. The streamed FFN estimate leaves an extra
128 MiB of allocator headroom.

A BF16 projection uses the same expansion kernel at upload and releases
the device copy of its packed codes and scales. Only resident modules
qualify. The `saved_expansions` counter counts subsequent block visits
after the first expansion. It excludes reuse between chunks in one call.
The ordinary small-row automatic GEMM path and explicit GEMM kernels
remain available on their original projections.

The tile probe on this A100 compared BF16 FFN output with 1,024-row
evaluation. A 2,048-row tile produced differences. A 3,072-row tile
matched on both single-reference shapes but changed the final partial
tile on the longer sequence. The planner therefore preserves the final
sub-1,024 rows, including short selective calls, and uses tested full
tiles. This is a measured property of these shapes and this software
stack. Other GEMM implementations can have different rounding.

### Results

All nine pairs produced byte-identical MP4s including audio. One
measurement per cell, one seed per scene. Differences of a fraction
of a second can fall within system variation. Times include warm-cache
verification, conditioning, denoising, decoding and MP4 export. Device
peaks are the largest 500 ms samples across the three cases.

| Target | Total s | Reduction | Text s | Denoise s | Repeated DiT H2D GiB | History both ways GiB | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 GiB | 58.62 → 56.76 | 3.17% | 7.16 → 6.46 | 41.05 → 40.29 | 151.84 → 151.84 | 1.08 → 1.08 | 6,795 → 7,009 |
| 14 GiB | 60.74 → 56.65 | 6.73% | 8.85 → 6.50 | 41.62 → 40.12 | 38.41 → 45.37 | 1.08 → 0 | 13,895 → 14,229 |
| Open | 61.17 → 56.34 | 7.90% | 9.02 → 6.46 | 41.91 → 39.69 | 0 → 0 | 0 → 0 | 16,253 → 39,873 |

| Target | Scene | Total s | Denoise s | Resident layers | BF16 projections | Expansions saved | QKV / FFN rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 GiB | Person | 59.32 → 56.57 | 42.06 → 40.77 | 13 → 13 | 0 | 0 | 4096 / 3072 |
| 7 GiB | Market | 55.08 → 53.63 | 37.20 → 36.66 | 13 → 13 | 0 | 0 | 4096 / 3072 |
| 7 GiB | Pair | 61.46 → 60.07 | 43.89 → 43.42 | 12 → 12 | 0 | 0 | 4096 / 3072 |
| 14 GiB | Person | 60.95 → 57.01 | 42.29 → 40.38 | 41 → 39 | 5 | 95 | 6739 / 3072 |
| 14 GiB | Market | 57.62 → 52.77 | 38.02 → 36.39 | 41 → 39 | 5 | 95 | 6749 / 3072 |
| 14 GiB | Pair | 63.63 → 60.16 | 44.55 → 43.57 | 40 → 39 | 3 | 57 | 7670 / 3072 |
| Open | Person | 61.81 → 56.40 | 42.55 → 40.03 | 50 → 50 | 300 | 5244 | 6739 / 3072 |
| Open | Market | 57.54 → 53.16 | 38.28 → 36.41 | 50 → 50 | 300 | 4632 | 6749 / 3072 |
| Open | Pair | 64.16 → 59.47 | 44.92 → 42.62 | 50 → 50 | 300 | 4860 | 7670 / 4096 |

On 14 GiB, allocating 388.41 MiB of activation history and a net
120–241 MiB of BF16 projections displaced one or two compressed layers.
The additional 6.96 GiB of repeated weight traffic exceeded the 1.08 GiB
saved on activation transfers. The shorter elapsed time includes a
2.35 s reduction in text conditioning. On the open profile, replacing
all packed matrices used an extra 23,517.6 MiB of resident storage.
The 0.31 s mean gap between open and 14 GiB is small for this sample.

The first paired trial used a 4,096-row FFN at 14 GiB. Its 62.39 s
total and 45.68 s denoise dropped to 60.16 and 43.57 s after the extra
workspace allowance. At 7 GiB the paired trial initially kept three
BF16 projections and took 63.37 s with a 7,055 MiB peak. Prioritizing
the pinned replay path reduced those to 60.07 s and 6,935 MiB. The
table uses the revised policy for both affected pairs. The remaining
seven placements and tile sizes were unchanged. Both preliminary clips
matched their respective final files byte for byte.

### Image, reference, local and motion scores

All three profiles kept the same eight reference KV layers, feature
decisions and selective rows. Scores below apply to both versions
at all three budgets. MUSIQ uses 124 frames. DINOv2 scores below show
the full image for the single-image cases. For the pair, they show
the face crop on 96 common frames and the full market reference.
The pair's full-frame similarity to the portrait was 0.1120.
Local SSIM uses the corresponding full-update control. The grip follows
a 64 × 64 crop. Rider and shoulder use the original fixed regions.
The RAFT column is the 8-bit flow-warp MAE. The event column uses
manual frame annotations keyed to the same video hashes.

| Scene | MUSIQ | DINOv2 | Region | Local SSIM | P05 | Temporal MAE | RAFT | Events |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Person | 74.156 | 0.7632 | Grip | 0.9460 | 0.9196 | 4.6360 | 0.716 | 3/4 |
| Market | 69.094 | 0.9362 | Rider | 0.9310 | 0.9221 | 2.2659 | 1.229 | 3/4 |
| Pair | 69.166 | 0.4061 / 0.7992 | Shoulder | 0.9361 | 0.9182 | 2.7600 | 1.482 | 4/4 |

The woman's hand already holds the mug at the start. The single-image
market clip does not clearly show the rider overlapping a walker and
separating. The two-reference case shows the rider pass behind the
woman and reappear. Local SSIM was 0.9334 over frames 52–86 and
0.9434 over frames 87–108. These scores quantify agreement with
the reference run and visible events. They do not certify physical
correctness or the identity of a person.

### Fixed-segment allocator check

With the default allocator the new text streaming strategy completed
conditioning, then the 14 GiB pair ran out of contiguous space requesting
84 MiB for SwiGLU. The final planner detects the active allocator. It
tries to leave 256 MiB extra on streamed fixed-segment plans if the KV
depth still fits. This allowance is zero with expandable segments.
Separately from the table, the 14 GiB pair then completed in 59.64 s
with 38 resident layers and a sampled peak of 14,177 MiB.
The 7 GiB pair completed in 60.34 s with 11 resident layers and a
6,843 MiB peak. Both fixed-segment clips matched the corresponding
baseline MP4s exactly.

## Joint scheduling

Use an isolated copy of commit `e724e7d` for the baseline and the same
`benchmarks/references/cases.json` in both copies. The only added input
in the baseline is the transition preset. Select a single GPU by UUID and
use the same warm quantization and reference caches. Run the following
in each checkout, changing `variant` to `after` in the updated checkout.
All videos and profiles should end up under the same output directory.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
variant=before
base=(--recipe r2v --refmod-cache .ditjet/p6/refmod --ref-kv-blocks 8
      --ref-kv-interval 2 --text-quantization int4 --quantization mixed-int4
      --int4-edge-blocks 4 --joint-kv --fast-ffn --fast-attention --compact-weights)
reuse=(--feature-threshold 0.12 --motion-guard --token-recompute
       --token-history int8 --detail-guard)
for scene in person market pair transition; do
  for mode in 7g 14g open; do
    python benchmarks/r2v.py "${base[@]}" "${reuse[@]}" --case "$scene" \
      --vram-profile "$mode" --output "outputs/p14-$scene-$variant-$mode.mp4"
  done
  if [[ $variant == before ]]; then
    python benchmarks/r2v.py "${base[@]}" --case "$scene" --vram-profile 7g \
      --output "outputs/p14-$scene-full-7g.mp4"
  fi
done
```

Use the updated benchmark tools for both versions. Compare the same
profile with all options matched. Attach the 7 GiB no-reuse measurements
to other profiles only after confirming their respective MP4 hashes match.

```bash
for scene in person market pair transition; do
  clips=(outputs/p14-"$scene"-{before-7g,after-7g,before-14g,after-14g,before-open,after-open}.mp4)
  for mode in 7g 14g open; do
    python benchmarks/compare.py outputs/p14-"$scene"-{before,after}-"$mode".json
  done
  python benchmarks/quality.py "${clips[@]}" --case "$scene" \
    --output "outputs/p14-$scene-quality.json"
  cut=()
  if [[ $scene == transition ]]; then cut=(--single-cut); fi
  python benchmarks/motion.py "${clips[@]}" "${cut[@]}" \
    --output "outputs/p14-$scene-flow.json"
  python benchmarks/guard.py --case "$scene" "outputs/p14-$scene-full-7g.mp4" \
    "${clips[0]}" "${clips[1]}" --output "outputs/p14-$scene-guard.json"
done
```

In `compare.py`, `joint_traffic` sums the initial packed resident upload,
all later main-stack weight uploads, and both directions of token history.
It excludes text, AdaLN, VAE and other transfers. These counters describe
payload sizes. CUDA copy events overlap compute and do not measure the
time spent waiting for PCIe.

For the transition case, `quality.py` looks for one frame-to-frame RGB
mean absolute difference above or equal to the larger of 24/255 and four
times the median. Each side needs at least 12 frames. The two adjacent
12-frame mean images must differ by at least 75% of that threshold.
An absent, ambiguous or too-short cut leaves post-cut scores unavailable.
This is a hard-cut test for the two fixed shots. Check the frames as well.
A flash, moving camera or unexpected scene can fool an RGB detector.

The report includes similarity to the input face crop, both full images
and three fixed market regions before and after the cut and in the two
half-second windows next to it. Face scores use detected crops, include
coverage and longest missing span, and provide a shared-frame comparison
across clips. A different focal length can change these scores substantially.
`motion.py --single-cut` excludes the affected frame pair and both overlapping
triplets. Flow start indices are zero-based. Cut frames and reviewed events
are one-based. For local SSIM, `guard.py` evaluates the central subject box
on the common second shot and excludes cut pairs from the temporal error.

### A100 PCIe results

One run per version, profile and scene on physical GPU 4, an A100 PCIe
40 GB with PyTorch 2.10 and CUDA 12.8. Values are baseline → updated.
Four scenes contribute equally. The sampled whole-device peak is the
maximum across the four clips at 500 ms intervals.

| Profile | Time (s) | Denoising (s) | Repeated uploads (GiB) | Joint traffic (GiB) | Joint change | Repeated copy events (s) | Sampled peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 GiB | 57.95 → 57.53 | 41.29 → 41.33 | 154.32 → 150.25 | 159.16 → 155.34 | -2.40% | 13.52 → 13.19 | 7009 → 7013 |
| 14 GiB | 58.62 → 58.05 | 41.60 → 41.77 | 45.99 → 35.49 | 56.21 → 47.25 | -15.95% | 4.01 → 3.13 | 14247 → 14193 |
| Open | 57.30 → 57.40 | 40.72 → 40.88 | 0.00 → 0.00 | 12.92 → 12.92 | +0.00% | 0.00 → 0.00 | 39893 → 39893 |

The 7 GiB and 14 GiB profiles kept more weights resident and reduced the
transfer volume. Denoising time stayed within 0.5% of baseline. End-to-end
differences under 1% in a single pass do not establish a speedup. At 14 GiB
the additional history traffic averaged 0.92 GiB per clip. At 7 GiB the
history stayed on the host, with one device staging buffer. With no cap,
all 50 layers and the complete history fit in device memory.

| Profile | Scene | Time (s) | Repeated uploads (GiB) | Resident layers | Device history capacity (layers) | Cached BF16 projections |
|---|---|---:|---:|---:|---:|---:|
| 7 GiB | person | 57.56 → 56.84 | 163.72 → 159.28 | 13 → 14 | 0 → 0 | 0 → 0 |
| 7 GiB | market | 52.97 → 52.45 | 139.38 → 135.68 | 13 → 14 | 0 → 0 | 0 → 0 |
| 7 GiB | pair | 60.32 → 59.14 | 152.42 → 148.47 | 12 → 13 | 0 → 0 | 0 → 0 |
| 7 GiB | transition | 60.96 → 61.68 | 161.76 → 157.57 | 12 → 13 | 0 → 0 | 0 → 0 |
| 14 GiB | person | 57.64 → 56.96 | 48.56 → 35.30 | 39 → 42 | 14 → 1 | 5 → 0 |
| 14 GiB | market | 53.26 → 53.16 | 42.43 → 30.89 | 39 → 42 | 14 → 1 | 5 → 0 |
| 14 GiB | pair | 60.63 → 59.79 | 45.13 → 36.78 | 39 → 41 | 14 → 3 | 3 → 1 |
| 14 GiB | transition | 62.95 → 62.27 | 47.83 → 38.98 | 39 → 41 | 14 → 3 | 3 → 1 |
| Open | person | 57.08 → 56.10 | 0.00 → 0.00 | 50 → 50 | 14 → 14 | 300 → 300 |
| Open | market | 51.94 → 52.58 | 0.00 → 0.00 | 50 → 50 | 14 → 14 | 300 → 300 |
| Open | pair | 59.04 → 59.25 | 0.00 → 0.00 | 50 → 50 | 14 → 14 | 300 → 300 |
| Open | transition | 61.14 → 61.67 | 0.00 → 0.00 | 50 → 50 | 14 → 14 | 300 → 300 |

The single partitioned GPU slot uses two alternating pinned CPU staging
buffers, about 0.49 GiB total. A pilot prepacked the entire streamed
set into pinned memory. At 7 GiB this took 69.29 s for the pair and
62.22 s for the person. That strategy was discarded and both cases
were rerun with the same code as the rest of the matrix.

All six MP4s per scene were byte-identical, including audio. The group
decisions, reference KV hits and selective row counts also matched.
There were 24 measured generations and four new 7 GiB controls with
cross-step reuse disabled.

Scores shared by the six clips per scene follow. MUSIQ uses all frames.
DINOv2 face cosine uses shared detections. Market cosine compares the
entire frame to the second reference or the sole market reference.
Local SSIM compares the specified region to the matching no-reuse clip.

| Scene | MUSIQ | Face cosine | Market cosine | Local SSIM | Region | RAFT warp MAE (8-bit) | Reviewed events |
|---|---:|---:|---:|---:|---|---:|---:|
| person | 74.16 | 0.4980 | — | 0.9460 | 64 × 64 grip track | 0.716 | 3/4 |
| market | 69.09 | — | 0.9362 | 0.9310 | Rider and walkers | 1.229 | 3/4 |
| pair | 69.17 | 0.4061 | 0.7992 | 0.9361 | Shoulder and rider | 1.482 | 4/4 |
| transition | 67.93 | 0.5684 | 0.4516 | 0.8010 | Second-shot subject | 1.619 | 4/4 |

The edit falls between frames 50 and 51 in all six clips and the no-reuse
control. The RGB jump was 51.71/255. The full-shot face and market scores
above mix two scenes. These windowed scores separate the second reference
from the original cafe background.

| Frames | Face detections | Face cosine | Market cosine | Mean landmark cosine |
|---|---:|---:|---:|---:|
| 1–50 | 50/50 | 0.6289 | 0.0594 | 0.0404 |
| 39–50 | 12/12 | 0.7904 | 0.0643 | 0.0451 |
| 51–62 | 12/12 | 0.5380 | 0.7404 | 0.4287 |
| 51–124 | 74/74 | 0.5275 | 0.7167 | 0.4656 |

The person already holds the mug when the shot starts. In the market
clip, the full overlap and separation of rider and walker was unclear.
The pair clip shows the cyclist disappearing behind the subject and
reappearing. The transition clip shows a held mug, the edit, forward
motion and market landmarks. Feet are outside the frame. Event counts
describe prompt completion. Flow consistency alone cannot validate
physical realism.

For an additional comparison, run the quality tool with the matching
no-reuse control and the updated clip.

```bash
python benchmarks/quality.py outputs/p14-transition-{full,after}-7g.mp4 \
  --case transition --output outputs/p14-transition-control.json
```

All 74 frames in the second shot had detections in both clips. With
cross-step reuse disabled, second-shot face and market cosines were
0.5303 and 0.7085. With reuse enabled, both builds scored 0.5275 and
0.7167. The second-shot subject SSIM of 0.8010 shows measurable pixel
drift relative to full recomputation. These observations cover one
transition seed, one subject and two settings.

## Transition-aware token recomputation

The baseline is `f31b62a` with compact projections, adaptive placement,
INT8 activation history and detail protection. Follow the
[joint scheduling recipe](#joint-scheduling) with the prefix `p15-`.
In the updated checkout append `reuse+=(--transition-guard)` before
the generation loop. Leave the baseline and the four no-reuse controls
unchanged. Use `compare.py --transition-guard` to allow only this switch
to change, including a check on the effective QKV and FFN chunk sizes
and reference KV depth.

The online detector uses the generated video estimate from RES, before
decoding. For each possible boundary, compare two adjacent five-latent
averages. Rank sustained change by the jump relative to the median jump
at the same phase of the five-frame latent cycle. A widespread jump,
sustained contrast and agreement on two successive estimates are required.
The profile records zero-based latent positions for each eligible pass.
These positions are independent of the RGB test on the decoded video.

A predicted cut reserves the first group's INT8 history on passes 8, 10
and 12. A confirmed cut protects the latent before the boundary and the
first two latents after it, then ranks remaining patches per frame. At
most two thirds of all generated video rows can be chosen. The normal
quota is three quarters of each remaining frame, rounded up. If that
would leave more than half of the video untouched, expand coverage
towards half the video, up to all rows in the new shot. When the entire
second shot fits, skip the feature comparison and take one contiguous
span. Earlier frames outside the boundary keep their previous residual. Text, audio and reference
queries stay fresh. Unselected video queries use the saved residual
while attention still sees all keys and values. A rejected motion gate
or missing history leads to a full update of the group. A prediction
that fails confirmation can still change which history was recorded.

For the transition case run the following in place of the final
`guard.py` invocation. Keep the six-clip quality and single-cut flow
passes. Verify that the control, baseline and candidate all detect
the same edit before interpreting the windowed results.

```bash
python benchmarks/quality.py outputs/p15-transition-{full,before,after}-7g.mp4 \
  --case transition --output outputs/p15-transition-control.json
python benchmarks/guard.py outputs/p15-transition-{full,before,after}-7g.mp4 \
  --case transition --control-quality outputs/p15-transition-control.json \
  --output outputs/p15-transition-guard.json
```

The control report must match the no-reuse MP4 by filename and SHA-256.
Each second-shot face box from that control is applied to all three
versions on the same frame and resized to 64 × 64 for SSIM. Missing
boxes are excluded and temporal differences never bridge a gap.
This measures local drift against the control, including changes in
pose and position. Reference similarity uses independently detected
face crops compared with the original image.

### Protection and reuse on the fixed cases

Two successive estimates located the cut at latent index 14 on passes
6, 8, 10, 12 and 14. The independent decoded check put the first outdoor
frame at 51. The first group updated 2,700 of 5,328 generated video rows
on passes 8, 10 and 12. These were the 432 boundary rows and 108 of the
144 patches in each of the 21 remaining latent frames. All 2,361 prefix
rows were updated. The other two groups refreshed to propagate the changes.

The transition run executed 898 → 1,000 layer calls, of which 12 → 36
were selective. The protected version avoided 94,608 query and FFN rows
relative to updating every row on every call. Full-group reuse previously
skipped 102 calls, so this change increases compute and repeated weight
uploads on the edit. At 7 GiB, 36 layer saves and 36 reads moved 1.95 GiB
of history in total, up from 1.30 GiB. The detector uses an existing
history slab. No additional group is allocated for a cut.

### Query tile check

A preliminary 14 GiB run used a single 5,061-row attention query tile
during local replay. Its first group input matched the 7 GiB run on
pass 8, but the next group's feature probe and the final video differed.
Changing only the replay query tile to 4,096 + 965 rows at 14 GiB
reproduced the 7 GiB MP4 byte for byte. The final code limits this
query tile to 4,096 or the smaller planned size. It leaves dense
attention, all keys and values, ordinary motion replay and FFN tiling
unchanged. The actual tile appears as `query_chunk` in the group
decision. Both constrained profiles were rerun after this change.
The earlier runs are excluded from the tables.

### Final A100 transition results

The final run used only physical GPU 4, an A100 PCIe 40 GB with PyTorch
2.10, CUDA 12.8 and expandable segments. Each 512 × 288 clip has 124
frames at 24 fps. There are 24 timed generations, four 7 GiB controls
with reuse disabled, and separate tuning and diagnostic runs. Timings
include the engine call with warm caches. Each pair is measured once.
The whole-device peak is sampled every 500 ms. Arrows show baseline
to protected, and a single value indicates equal scores at the displayed
precision.

| Profile | Mean time, four cases (s) | Peak (MiB) | Cut time (s) | Cut denoising (s) | Cut repeated weight uploads (GiB) | Cut history traffic (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| 7 GiB | 58.03 → 59.03 | 7013 | 61.99 → 66.32 | 44.96 → 49.82 | 157.57 → 181.91 | 1.30 → 1.95 |
| 14 GiB | 59.13 → 59.45 | 14193 → 14199 | 62.93 → 67.04 | 46.15 → 50.39 | 38.98 → 44.13 | 0.98 → 1.46 |
| Open | 57.59 → 58.70 | 39893 → 39977 | 61.81 → 66.48 | 45.23 → 49.47 | 0.00 | 0.00 |

Outputs were byte-identical across the three budgets for each version.
On the three continuous shots, the MP4s, motion decisions and weight
upload counts also matched between versions. No cut was confirmed on
these clips. The transition profile made all layers resident in the open
run. Refreshing the layout still took more time without weight swapping.

| Case | MUSIQ | Face cosine | Market cosine | Local SSIM | Region | Warp MAE (8-bit) | Events |
|---|---:|---:|---:|---:|---|---:|---:|
| person | 74.156 | 0.4980 | — | 0.9460 | Grip track | 0.716 | 3/4 |
| market | 69.094 | — | 0.9362 | 0.9310 | Rider and walkers | 1.229 | 3/4 |
| pair | 69.166 | 0.4061 | 0.7992 | 0.9361 | Shoulder and rider | 1.482 | 4/4 |
| transition | 67.929 → 67.912 | 0.5684 → 0.5700 | 0.4516 → 0.4613 | 0.8010 → 0.8498 | Second-shot subject | 1.619 → 1.598 | 4/4 |

Face cosine uses common detections and market cosine compares full images.
The full-clip means mix both shots. Warp MAE excludes the frame pair across
the cut. Reviewed events follow the four criteria in each preset. The
subject already holds the mug in the opening frame of the person clip.
Rider and pedestrian overlap is inconclusive in the market clip. The pair
shows the cyclist passing behind the subject. The transition shows a mug,
an edit, forward motion and street landmarks. Feet remain outside the
frame. Neither event counts nor RAFT scores establish physical accuracy.

| Frames | Detected faces | Face cosine | Face P05 | Market cosine | Mean landmark cosine |
|---|---:|---:|---:|---:|---:|
| 1–50 | 50/50 | 0.6289 → 0.6295 | 0.3224 → 0.3338 | 0.0594 → 0.0673 | 0.0404 → 0.0494 |
| 39–50 | 12/12 | 0.7904 → 0.7881 | 0.7841 → 0.7776 | 0.0643 → 0.0798 | 0.0451 → 0.0517 |
| 51–62 | 12/12 | 0.5380 → 0.5545 | 0.4996 → 0.5248 | 0.7404 → 0.7421 | 0.4287 → 0.4324 |
| 51–124 | 74/74 | 0.5275 → 0.5297 | 0.4921 → 0.4781 | 0.7167 → 0.7276 | 0.4656 → 0.4503 |

On seed 48, the second-shot tracked face SSIM was
0.8582 → 0.9458 over all 74 control detections. SSIM improved on 68 frames
and face reference cosine improved on 39. Matching the control can
reflect head position and orientation as well as appearance.
The largest improvement in face reference similarity was in the first
half second after the cut. Face P05 and the mean similarity across
the three landmark crops declined. The change in mean MUSIQ was small.

Three preliminary 7 GiB runs on seed 48 compared replay on steps
8/10/12, replay only on 10/12, and letting later groups reuse at less
than 90% of their drift threshold. The first gave the highest tracked
face SSIM and early face cosine. The second had better fixed-region
SSIM but lower face and street similarity than baseline. The third had
higher full-shot face and street similarity but lower tracked fidelity
than the first. Seed 48 was used for tuning. These results cover a
single hard edit between a cafe and a market.


### Additional seed

We repeated the same prompt and references at
7 GiB with seed 49. Only the transition seed in the two isolated
copies of `cases.json` changed. This check is excluded from the
three-profile means. The second shot started at decoded frame 73
in all three versions. The protected steps 8, 10 and 12
located the edit at latent index 21. With the original quota of
1,944 video rows, tracked face SSIM fell from 0.9225 to 0.8490.
This prompted the short-shot change, so seed 49 became part of
development. Updating the whole new shot only on step 8 yielded
0.9224. The final policy uses 2,448 rows on each selective pass,
covering the full second shot and one preceding latent. The control supplied 52 face boxes out of 52 frames.

| Second-shot measure | Baseline → protected |
|---|---:|
| Subject SSIM | 0.9088 → 0.9266 |
| Tracked face SSIM | 0.9225 → 0.9435 |
| Face cosine, first half second | 0.5123 → 0.5227 |
| Face cosine, entire second shot | 0.5020 → 0.4998 |
| Market cosine | 0.6223 → 0.6173 |
| Landmark mean | 0.5984 → 0.5842 |

On this later edit, face fidelity to the no-reuse control and early
face similarity to the reference increased. Mean face, market and
landmark similarities across the second shot decreased. Both seeds
were used for development. A gain on other shots is uncertain.

After adding short-shot coverage we reran the original seed 48 transition
on all three profiles. Every MP4 and group decision matched the primary
measurement. The table retains the original batch timings. The other
three cases never entered the modified selection branch.

## Reference-aware transition replay

Run the same H3 RES 20 settings with both implementations of
`--transition-guard`. Use the benchmark driver from `c2680f4` with its
own implementation and the `d546deb` baseline. This keeps the case
definitions and options compatible with both versions. Keep the model directory, warm
caches, Python environment and GPU fixed. Set `CUDA_VISIBLE_DEVICES` to
the UUID of the assigned board before starting.

```bash
set -euo pipefail
mkdir -p outputs
base=$(mktemp -d)
git archive d546deb src | tar -x -C "$base"
candidate=$(mktemp -d)
git archive c2680f4 src benchmarks | tar -x -C "$candidate"
export PYTORCH_ALLOC_CONF=expandable_segments:True
cases=(fight cut50 transition cut49 person market pair)
common=(--recipe r2v --refmod-cache .ditjet/refmod --ref-kv-blocks 8
  --ref-kv-interval 2 --text-quantization int4 --quantization mixed-int4
  --int4-edge-blocks 4 --joint-kv --fast-ffn --fast-attention --compact-weights)
reuse=(--feature-threshold 0.12 --motion-guard --token-recompute
  --token-history int8 --detail-guard --transition-guard)
for version in before after; do
  source_dir=$candidate/src
  if [[ $version == before ]]; then source_dir=$base/src; fi
  for mode in 7g 14g open; do
    for scene in "${cases[@]}"; do
      prefix=outputs/p16-$scene
      PYTHONPATH="$source_dir" python "$candidate/benchmarks/r2v.py" "${common[@]}" \
        "${reuse[@]}" --case "$scene" --vram-profile "$mode" \
        --output "$prefix-$version-$mode.mp4"
      if [[ $mode == 7g && $version == before ]]; then
        PYTHONPATH="$source_dir" python "$candidate/benchmarks/r2v.py" "${common[@]}" \
          --case "$scene" --vram-profile 7g --output "$prefix-full-7g.mp4"
      fi
    done
  done
done
```

For each clip sample whole-board memory externally at 500 ms intervals.
Store the corresponding `.gpu.csv` beside the profile for `compare.py`.
Use the same seven matched controls if their model, prompt, reference
digests and inference settings agree. The original run reused five
verified controls and generated new ones for `fight` and `cut50`.

```bash
for scene in "${cases[@]}"; do
  prefix=outputs/p16-$scene
  for mode in 7g 14g open; do
    python benchmarks/compare.py "$prefix"-{before,after}-"$mode".json
  done
  for version in before after; do
    for mode in 14g open; do
      cmp "$prefix-$version-7g.mp4" "$prefix-$version-$mode.mp4"
    done
  done
  clips=("$prefix"-{before-7g,after-7g,before-14g,after-14g,before-open,after-open}.mp4)
  control=$prefix-full-7g.mp4
  extra=()
  cut=()
  track=()
  if [[ $scene == transition || $scene == cut49 || $scene == cut50 ]]; then
    extra=("$control")
    cut=(--single-cut)
    track=(--control-quality "$prefix-quality.json")
  fi
  python benchmarks/quality.py "${clips[@]}" "${extra[@]}" --case "$scene" \
    --output "$prefix-quality.json"
  python benchmarks/motion.py "${clips[@]}" "${cut[@]}" --output "$prefix-flow.json"
  python benchmarks/guard.py --case "$scene" "${track[@]}" "$control" \
    "${clips[0]}" "${clips[1]}" --output "$prefix-guard.json"
done
```

If an MP4 differs across profiles, score that profile against its own
matched control. Review the four event criteria for each unique output
and use [the event scoring procedure](#reading-scores). Do not count
the same clip as independent observations across memory settings.

In the first middle group, the selector samples every 64th channel of
up to 512 visual conditioning rows. Each post-cut patch gets the strongest
nonnegative cosine to a centered reference patch and the temporal mean of
this response at the same location. Both terms are added to the existing
shot affinity, halo and local drift. One winner per 2 × 2 tile gets
priority if the quota permits. The cap on query rows stays in place.
A short second shot still receives contiguous coverage on selective steps.

On pass 10, residual reuse requires stable predictions and confirmations
on passes 8 and 10, a safety margin at the first motion gate, and
successive hits at deeper gates. A veto prevents further skips on that
pass. When the cache predicts stability it records no pass-10 history.
If that prediction fails, the first group can refresh fully. On other
selective passes it packs the retained INT8 row spans into one transfer
per streamed layer. Every omitted position is overwritten before attention.
A change in the effective cut invalidates the incomplete history.

Seeds 48 and 49 guided development. Skipping passes 10 and 12 together
saved 76 layer calls but lowered tracked face SSIM from 0.9458 to 0.8685
on seed 48 and lowered second-shot face cosine from 0.4998 to 0.4947 on
seed 49. The selected policy keeps pass 12. Seed 50 was reserved for
evaluation after policy selection. All three use the same two images
and the same prompt.

The sparring case fixes the two adults on opposite sides. Each frame
gets a DINOv2 cosine per half against the same side of the baseline's
opening frame. The margin is the smaller of the two advantages over
the opposite-side anchor. A frame passes if both advantages are positive.
These crops include clothing and background. Only the woman has an input
portrait. Her face is measured separately on the left, with missing
detections reported. The fixed contact region covers x = 122–389 and
y = 52–243 throughout the clip. Neither this appearance test nor optical
flow validates a strike's force or anatomical correctness.

### A100 results for reference-aware replay

The table shows the three hard cuts with equal weight, using a single
warm run per seed and configuration on physical A100 PCIe 40 GB board
4, with PyTorch 2.10 and CUDA 12.8. Both builds used the same allocator
limits of 6,528 MiB, 13,696 MiB and no limit. Times are seconds and
payloads are GiB. Joint traffic combines initial resident upload,
repeated main-stack uploads and both directions of activation history.
It excludes text, AdaLN and VAE transfers. Each profile retained exactly
the same placement, reference KV depth and adaptive chunk sizes.

| Profile | Time | Denoising | Repeated uploads | History | Joint | Joint change |
|---|---:|---:|---:|---:|---:|---:|
| 7 GiB | 66.44 → 64.77 | 49.87 → 48.33 | 181.910 → 172.815 | 1.951 → 1.031 | 187.689 → 177.673 | −5.34% |
| 14 GiB | 66.98 → 66.34 | 50.42 → 49.14 | 44.133 → 41.926 | 1.463 → 0.773 | 56.313 → 53.416 | −5.14% |
| Open | 65.81 → 65.02 | 49.12 → 47.93 | 0 | 0 | 12.923 | 0% |

Every hard cut took 1,000 → 962 block calls, including 36 → 24 selective
calls. The mean query and FFN row count fell from 7,599,144 to 7,336,914.
K and V retain full attention context. Across all seven cases the
corresponding end-to-end times were 60.66 → 59.98, 61.01 → 61.16 and
60.01 → 60.29 seconds. These small single-run differences do not establish
a general speedup. Whole-board peaks sampled every 500 ms were unchanged
at 7,013, 14,199 and 39,977 MiB. Sampling can miss short peaks.

Each case and version produced byte-identical MP4s across profiles.
The shared second-shot face masks cover every frame of the respective
shots, including the no-reuse controls. The first frame of each video
is frame 1. Face and landmark scores below are DINOv2 cosines against the
input images. Tracked SSIM measures similarity to the no-reuse clip with
its own face boxes applied to both outputs.

| Seed | Frames | Face | Landmarks | Full market | Tracked SSIM | Subject SSIM |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 51–124 | 0.5297 → 0.5338 | 0.4503 → 0.4614 | 0.7276 → 0.7139 | 0.9458 → 0.9323 | 0.8498 → 0.8647 |
| 49 | 73–124 | 0.4998 → 0.5034 | 0.5842 → 0.5898 | 0.6173 → 0.6320 | 0.9435 → 0.9438 | 0.9266 → 0.9153 |
| 50, held out | 28–124 | 0.5543 → 0.5617 | 0.3306 → 0.3409 | 0.6995 → 0.7001 | 0.9266 → 0.8534 | 0.8511 → 0.7965 |

Average face and landmark similarity improved for all three seeds.
Across seeds the fruit and flower crops improved, while the arch fell
from 0.4573 to 0.4544. Full-clip MUSIQ averaged 69.066 → 69.045.
RAFT warp MAE excluding edits changed from 1.885 → 1.897 in 8-bit units.
On seed 50 the largest tracked SSIM drop occurred at frame 51, from
0.8631 to 0.5377. The detected center was 4.74 pixels from the control.
The closer match to the reference image came with a loss of local
similarity to full computation. One held-out seed cannot establish
generalization to other edits.

For each of the four continuous shots, the two implementations produced
identical video and audio bytes. The grip SSIM stayed at 0.9460, and the
two-reference shoulder and cyclist overlap stayed at 0.9361. During
sparring, an unconfirmed cut prediction on pass 10 led to a discarded
snapshot. The 7 GiB run omitted 84,913,920 bytes of writes and did not
read back that snapshot. Traffic checks account for canceled writes
and reads independently, including any GPU-resident prefix.

The sparring role test passed 124/124 frames. The mean opening-crop
cosines were 0.8524 on the left and 0.8634 on the right. The minimum
role margin was only 0.0043 at frame 86. YuNet missed the left face on
frames 84 and 85. Its cosine on 122 detections was 0.3191. The contact
region SSIM was 0.8504, full-clip MUSIQ 62.672 and warp MAE 1.639.
The initial guard, block, counter and reset were visible at frames 1–9,
9–29, 76–90 and 98–124 respectively. Overlapping hands during the counter
make the depth ordering ambiguous in both versions.

| Continuous case | MUSIQ | Local SSIM | RAFT warp MAE | Visible events |
|---|---:|---:|---:|---:|
| Woman with mug, tracked grip | 74.156 | 0.9460 | 0.716 | 3/4 |
| Market, cyclist and walkers | 69.094 | 0.9310 | 1.229 | 3/4 |
| Two references, shoulder occlusion | 69.166 | 0.9361 | 1.482 | 4/4 |
| Sparring, contact area | 62.672 | 0.8504 | 1.639 | 4/4 |

The initial grasp and the cyclist emerging after overlap in the single
market shot could not be confirmed. Both versions showed all four
scripted events on each cut seed. The approach was judged from upper
body movement and the moving background. The feet were out of frame.

## Motion-compensated face protection

Use the [reference-aware replay recipe](#reference-aware-transition-replay)
with the changes below. The baseline is `c2680f4`. Use the current
case definitions for both runs so the new `cut52` case is available.
The older options class has no `face_guard` field. For that checkout
use its `benchmarks/r2v.py` and copy the current
`benchmarks/reference_cases.py` into the extracted benchmark directory.

```bash
base=$(mktemp -d)
git archive c2680f4 src benchmarks | tar -x -C "$base"
cp benchmarks/reference_cases.py "$base/benchmarks/"
cases=(fight cut50 transition cut49 person market pair cut52)
model=models/quality/face_detection_yunet_2023mar.onnx
# Reuse the common and reuse arrays from the preceding recipe.
for version in before after; do
  source_dir=$base/src
  runner=$base/benchmarks/r2v.py
  extra=()
  if [[ $version == after ]]; then
    source_dir=$PWD/src
    runner=benchmarks/r2v.py
    extra=(--face-guard "$model")
  fi
  for mode in 7g 14g open; do
    for scene in "${cases[@]}"; do
      prefix=outputs/p17-$scene
      PYTHONPATH="$source_dir" python "$runner" "${common[@]}" "${reuse[@]}" \
        "${extra[@]}" --case "$scene" --vram-profile "$mode" \
        --output "$prefix-$version-$mode.mp4"
      if [[ $mode == 7g && $version == before ]]; then
        PYTHONPATH="$source_dir" python "$runner" "${common[@]}" \
          --case "$scene" --vram-profile 7g --output "$prefix-full-7g.mp4"
      fi
    done
  done
done
```

For scoring, use the preceding recipe with `outputs/p17-` as the prefix.
Add `--face-guard` to `benchmarks/compare.py` and include `cut52` in
the single-cut branch. Keep both versions of `--transition-guard` enabled.
Supply the same quality report with all six clips and the control to
`guard.py --control-quality`. The new `face_drift` fields record distances
from each detected box center to the control center in pixels on the
common second-shot frames. Missing detections are excluded from both
traces. Tracked SSIM still uses the control's box for all versions,
including frames where a candidate detector misses the face.

### How the guard works

The optional guard uses the largest relative face area detected in any
input image. It maps the rectangle onto that reference's VAE patch grid.
Audio does not consume video positions. A video reference contributes
to the row offsets but is never treated as a portrait. The model file
is checked locally. The detector runs on demand and its result is
request-local. Neither decoded output nor control clips enter inference.

The policy activates on a confirmed edit if the motion risk reaches
0.9, or if the second shot plus the preceding latent exceeds the
two-thirds selective row cap and pass 6 confirmed the same cut.
This extra check prevents a late prediction from forcing a layout
refresh based on duration alone. On pass 8 the first middle
group refreshes fully for such a face. For a long shot predicted at
the same location as the previous confirmed cut, no pass-8 INT8 history
is recorded. The normal pass-10 stability and motion tests still apply.
Later selective passes retain the original query budget. If the
protected rows and the spatial coverage requirement together exceed
the quota, the group falls back to a full update.

For each reused post-cut patch, the implementation compares normalized
features against the preceding sampling pass. It fits a displacement
along each of four spatial directions by least squares, capped at a
quarter patch. The best direction must reduce squared feature error by
more than 5%. The same interpolation map aligns both the cached post-AdaLN
inputs used for K/V and the group residual. Interpolation stays within
one latent frame. Only restored buffers change, and fresh queries are
written last. A zero shift retains the original value.

Two 5×5 regions take priority within that budget. A dense channel
sample matches the centered reference face against each latent frame.
The score combines local similarity, its temporal mean and a weak
penalty for moving away from the reference center. A coarser sample
keeps a second match without the position penalty. This second region
may represent context or a displaced subject. Both use spatial and
temporal smoothing. These are feature peaks, not measured face boxes.
The profile records them as `face_track` and `context_peaks`, with
`compensated_rows` and `inactive_post_rows` for the interpolation step.

### A100 results

All 48 timed generations used physical A100 PCIe 40 GB device 4, H3
Ref2VA RES 20, 512 × 288, 124 frames at 24 fps. Each row below averages
eight scenes with warm caches. Peak memory is the largest board reading
at 500 ms intervals. The allocator caps were 6528 and 13696 MiB. The
uncapped run saw the entire board. Each cell uses a single measurement.
We reran all 24 guarded configurations after refining the duration
trigger. Times here use the final run. Every final MP4 matched its
original scored file byte for byte. We verified the file digests before
reusing the scores.

| Limit | Baseline → guarded, s | Time change | Peak MiB | History traffic GiB | Repeated weight loads GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 GiB | 60.66 → 60.98 | +0.53% | 7013 | 1.014 → 0.939 | 159.903 |
| 14 GiB | 61.64 → 61.14 | −0.81% | 14199 | 0.806 → 0.750 | 37.939 |
| Uncapped | 60.03 → 60.01 | −0.03% | 39977 | 0 | 0 |

The mean differences are below 1%. Single-run timings do not establish
a speedup. The same version produced identical MP4 files across memory
limits. Seven of the eight cases also matched the baseline byte for
byte. The change affected seed 50, whose second shot starts at frame 28.

| Seed 50 metric | Baseline | Guarded |
| --- | ---: | ---: |
| Second-shot tracked face SSIM | 0.85340 | 0.94744 |
| Face SSIM, fifth percentile | 0.55512 | 0.87051 |
| Face center distance to control, mean px | 1.368 | 0.944 |
| Face center distance to control, maximum px | 4.743 | 2.550 |
| Second-shot subject SSIM | 0.79649 | 0.90991 |
| Reference face cosine, all 97 post-cut frames | 0.56165 | 0.56465 |
| Reference face cosine, first 12 post-cut frames | 0.57692 | 0.55543 |
| Landmark cosine, mean of three regions | 0.34091 | 0.34188 |
| Whole market reference cosine after cut | 0.70007 | 0.70288 |
| MUSIQ, entire clip | 69.374 | 69.383 |
| RAFT warp MAE without cut, 8-bit | 2.230 | 2.191 |
| Flow acceleration without cut, px/frame² | 1.013 | 0.979 |

Tracked SSIM improved on 95 of 97 frames. At frame 51 it rose from
0.538 to 0.866. The largest decline was at frame 106, from 0.949 to
0.929. Reference similarity decreased during the first half second.
SSIM measures agreement with the same-seed no-reuse control and can
improve even when similarity to the input portrait decreases.

On seed 50 the first group recorded 12 layers of history instead of 24.
Bidirectional history transfers fell from 1.195 to 0.598 GiB at 7 GiB
and from 0.896 to 0.448 GiB at 14 GiB. Pass 10 still skipped 38 layers.
Pass 12 refreshed 3348 of 5328 generated rows and applied motion
compensation to 408 of the 972 reused rows in the second shot.

The following exploratory 7 GiB runs all used seed 50 and the same
pass-8 layout refresh. The last two columns measure reference similarity.

| Pass 12 | Face SSIM | Subject SSIM | Face cosine | Landmark cosine |
| --- | ---: | ---: | ---: | ---: |
| Baseline selection | 0.94871 | 0.91382 | 0.56472 | 0.33798 |
| Compensation alone | 0.94885 | 0.91127 | 0.56260 | 0.33482 |
| Both priority regions | 0.94765 | 0.91377 | 0.56512 | 0.34211 |
| Both regions and compensation | 0.94744 | 0.90991 | 0.56465 | 0.34188 |

The early refresh accounts for most of the SSIM recovery. With both
priority regions active, interpolation raised the first 12 frames'
tracked SSIM from 0.9609 to 0.9662 and the second-shot face cosine
fifth percentile from 0.5204 to 0.5279. Several means declined slightly.
These differences come from one development seed. The held-out seed 52
kept its original output because the risk gate stayed closed.

| Seed | First frame of shot two | Common detections | Tracked face SSIM | Face cosine | Landmark cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 | 51 | 74/74 | 0.9323 | 0.5338 | 0.4614 |
| 49 | 73 | 52/52 | 0.9438 | 0.5034 | 0.5898 |
| 50 | 28 | 97/97 | 0.8534 → 0.9474 | 0.5617 → 0.5647 | 0.3409 → 0.3419 |
| 52 | 58 | 67/67 | 0.9540 | 0.5461 | 0.3904 |
| Mean over seeds | | | 0.9209 → 0.9444 | 0.5362 → 0.5370 | 0.4456 → 0.4459 |

The tracked hand and mug handle retained 0.9460 SSIM. Shoulder
occlusion in the two-reference clip stayed at 0.9361. The sparring
contact region retained 0.8504. Both fighters stayed on their original
sides for 124/124 frames. The left fighter's face was detected on
122/124 frames, with misses on frames 84 and 85. The role margin at
frame 86 was only 0.0043. Contact is ambiguous where hands overlap.
These checks and RAFT measure visible motion and continuity. They
cannot establish physical contact, force or anatomical accuracy.

### Supplemental check for a late cut prediction

We also tested seed 53 at 7 GiB after the initial comparison. Keep
the same input images. In the transition prompt change the shot
durations from 0–2 and 2–5 to 0–1 and 1–5 seconds and replace the
last action of the first shot with “holds the yellow mug.” The street
began at frame 30. Pass 6 did not yet confirm an edit. The initial
duration-only trigger fired at pass 8 with motion risk 0.843. It
lowered tracked face SSIM from 0.7358 to 0.7238 and increased mean
center drift from 1.84 to 2.12 px. Requiring evidence at pass 6 for
the duration trigger restored the exact baseline MP4, including face
cosine 0.5634 and landmark cosine 0.2885. This diagnostic informed the
final rule and is excluded from the eight-case means.
