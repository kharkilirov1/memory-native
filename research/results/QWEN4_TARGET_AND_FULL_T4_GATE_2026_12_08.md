# Qwen4 target inventory and full dense T4 gate

## Scope and status

Target is the actual Qwen4-35B-A3B deployment in the research project:
low bit rate with real quality retention and a conversion process that fits
one T4, not a claim that a dense 0.5B pilot establishes Qwen4 quality.
The current model is already quantized (GGUF IQ1_S mixed types); do not
use its dequantized weights as an original-BF16 quality reference.

[Full T4 pilot runner](../experiments/ternary_v2_qwen_full_t4_gate.py),
source commit [0714916](https://github.com/kharkilirov1/memory-native/commit/07149168117cc362ba2706c76bcf9609ebe4f492).
Private Kaggle [full decoder gate v1](https://www.kaggle.com/code/lirovkharki/mn-qwen2-5-full-decoder-ternary-t4-gate)
successfully submitted on 2026-12-08, initially QUEUED. No complete
full conversion result at report creation.

## Full decoder test contract

Original pinned Qwen2.5-0.5B checkpoint, exact safetensors SHA-256 checked,
FP16 execution on a single Tesla T4. Public WikiText-2 raw, resolved dataset
revision; 4096 shared fit tokens, 1024 independent selection tokens, 4096
test input tokens (4064 scored next-token targets, 32x128 sequences).
All 168 decoder linear matrices; embedding, normalization and tied
output head remain original. Strict symmetric ternary, group 128,
FP16 scales, no salient channel, no training. Same fit pool for
Solver-v3 (align, up to four refinement iterations) and pair search
(k=8, six rounds max, fused SM75 selector); selection never sees test.
Report PPL, NLL, top-64-plus-tail teacher KL, top-1 teacher agreement,
converted fraction, full-model tensor byte count, per-matrix timings
and peak VRAM. Separate packed artifacts for both arms in layer chunks.
Teacher activation cache is chunked (4 layers), offloaded to CPU, and
shared Q/K/V and gate/up inputs deduplicated. This is not yet a fully
streamed donor loader; the small dense teacher remains on GPU.

## Verified local Qwen4 GGUF inventory (headers/offsets only)

GGUF architecture `qwen4exp`; main shard 35,896,231,808 scalar values,
9,752,076,384 file bytes; separate per-layer token-embedding/Engram shard
20,480,458,752 values, 11,520,258,240 file bytes. No weight data read,
modified or uploaded. 41 stored blocks, 256 routed experts per block,
8 selected experts/token, hidden width 2048, expert intermediate 512.
Stored block count may include the MTP block; do not infer execution
depth from the storage count alone.

| Routed family | GGUF dimensions (input, output, expert) | Stored tensors | Values | Padded current tensor spans (bytes) |
|---|---|---:|---:|---:|
| Gate | 2048, 512, 256 | 41 | 11,005,853,696 | 2,432,696,320 |
| Up | 2048, 512, 256 | 41 | 11,005,853,696 | 2,432,696,320 |
| Down | 512, 2048, 256 | 41 | 11,005,853,696 | 2,986,344,448 |
| Total | | 123 stacked tensors | 33,017,561,088 | 7,851,737,088 |

10,496 stored expert triplets = 31,488 individual linear matrices,
91.98% of main model values. The rest of the current main file,
including its headers, is 1,900,339,296 bytes.

### Actual format arithmetic, not quality measurements

For a matrix with R outputs and n inputs, current PackedTernaryLinear
with FP16 group-128 scales, no bias/salient values:

`bytes(R,n) = R*ceil(n/5) + 2*R*ceil(n/128) + 4*n`.

A gate/up matrix needs 234,496 bytes; down 229,376. Triplet 698,368
bytes, and all routed matrices 7,330,070,528 bytes, **1.77604 bpw**
(including padding and per-matrix permutation, excluding container
overhead). Existing routed spans 7.852 GB, ~1.902 bpw. This is a projected
6.64% decrease in routed bytes versus the existing mixed IQ file, not
an order-of-magnitude decrease. If all other existing GGUF spans were
left unchanged, estimated main payload/file size ~9.230 GB (not 8 GB).
Current PackedTernaryLinear is NOT a native GGUF/Polaris format and
this replacement has not been implemented. With remaining main values
at FP16, the total would instead be 13.087 GB. With all remaining
main values at the ideal 1.725 bpw body (no metadata), ~7.951 GB, before
container overhead; this is not a validated mixed-precision recipe.
Engram remains separate; no claim of safe elimination/compression.
All BF16 main weights alone would require 71.792 GB and Engram another
40.961 GB.

### Why calibration and streaming must change for MoE

A uniform routing average gives N*8/256 = N/32 visits/expert.
4096 model input tokens give only 128 visits/expert on average, not the
4096 dense tokens in the pilot. At least 65,536 model input tokens are
needed for an average 2048 visits; rare experts need adaptive quotas.
This is a mean, not a guarantee of coverage or Hessian rank.
A single expert triplet of original BF16 weights is 6,291,456 bytes;
a full 256-expert BF16 block is 1,610,612,736 bytes. Reuse the gate/up
routed input covariance (FP32 H 16 MiB) and compute the down covariance
from actual expert intermediate states (1 MiB). Keep one expert's
working state and a bounded routed activation cache, not every expert
Gram. Use route weights and composed expert-output error for selection,
and preserve teacher router, shared experts and high-sensitivity
nonexpert paths initially. Later verify routing changes and teacher KL
at network level. Unvisited experts must be explicitly recorded, not
reported as calibrated. The existing streamed manifest recovery is a
starting point but the new fused pair search is not yet wired into
a Qwen4 expert manifest/cascade.

## Required next gates before target deployment

1. Complete dense full conversion matched gate; inspect excess NLL,
   not merely local MSE. If strict PTQ is far from donor, test
   sensitivity-weighted/cascade-aware recovery and KD under same bit
   budget, with a held-out suite across EN/RU/code/math.
2. Verify one actual original-BF16 MoE expert/block with true routed
   activation shards, including gate/up/down composed output and
   measured per-expert solve/search times. Do not silently use IQ1_S
   as the donor. Need authenticated original checkpoint availability.
3. Profile Solver-v3 separately: 31,488 matrices makes the warm
   solve a potential dominant cost even after fused4 search speedup.
   Batch independent experts and share gate/up H where safe.
4. Stream original weights from disk/host, emit per-expert resumable
   shards, allocate a model-wide bit budget including nonexpert tensors
   and Engram, implement actual deployment kernel/format.
