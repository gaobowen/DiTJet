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
