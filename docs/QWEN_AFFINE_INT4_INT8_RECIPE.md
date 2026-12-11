# Qwen affine INT4 and INT8 recipe

The measured reference is the official Qwen2.5-0.5B donor revision
`060db6499f32faf8b98477b0a26969ef7d8b9987`. Run the reference experiment with
[`qwen25_affine_int4_budget.py`](../research/experiments/qwen25_affine_int4_budget.py).
The [compact result](../research/results/qwen25_affine_int4_int8_reference.json)
pins the dataset, checkpoint hash, byte accounting and held-out scores.

- Quantize the input dimension of each of the 168 decoder projections in groups
  of 32. Store two unsigned affine INT4 codes per byte, one FP16 scale and one
  UINT8 zero point per group. Retain the original projection biases.
- Collect the sum of squared inputs to each projection on 32 pinned 128-token
  training windows. Use the group-wise, input-activation-weighted squared error
  to choose among clipping fractions 1.0, 0.95, 0.90, 0.85, 0.80 and 0.75 of
  the negative and positive bounds. Include zero in both bounds. Score after
  rounding the scale and reconstructing the actual packed weights.
- Store the tied token embedding and output projection once, as symmetric INT8
  with one FP16 scale per row. Keep normalization weights in FP16.
- Evaluate the reloaded packed graph on separate WikiText-2 validation and test
  windows. Each evaluation scores 4,064 next-token targets. Report PPL and the
  exact parameter payload, including scales, zero points and biases.

| WikiText-2 | BF16 donor executed in FP16 | Prior full ternary | INT4 / INT8 |
|---|---:|---:|---:|
| Validation PPL | 24.23 | 106.52 | 27.54 |
| Test PPL | 33.70 | 123.34 | 37.78 |
| Model tensor bytes | 988,065,536 | 350,782,208 | 349,041,152 |

The INT4 reference decoder stores 212,514,816 bytes, or 4.75124 bits per
decoder weight with metadata. Total storage is 5.65211 bits per parameter. The
reference forward materializes the decoded matrices on demand. These storage
figures describe the checkpoint payload. The measurements and reload check ran
on an RTX 3060 using PyTorch 2.11.0 CUDA 12.8.

## Applying the recipe to Qwen4-35B-A3B

Use the official `Qwen/Qwen4-35B-A3B` BF16 donor and record its revision.
Qwen4 has separate token embeddings and output weights, a routed MoE decoder,
and a large n-gram/PLE embedding. Each MoE expert needs separate weighted input
statistics. The gate and up projections can reuse the same routed input
statistics. The down projection needs its actual post-SwiGLU input. Record
per-expert coverage and gate probabilities, and measure the composed SwiGLU
output with its teacher routing held fixed before an end-to-end quality gate.

Keep the router, attention, normalization, vision and MTP settings explicit in
the format policy. Account for the n-gram embedding and separate output head as
distinct tensors. Preserve the original checkpoint's sorted shard index and
verify all selected input and output files. The older 7–8 GB main-model goal
requires a separate storage recipe. At 4 bits per weight, 35 billion weights
already occupy about 17.5 GB before quantization metadata.

### One-shard conversion

[`qwen4_stream_affine_int4.py`](../research/experiments/qwen4_stream_affine_int4.py)
reads the BF16 donor at revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`.
It downloads each official shard in resumable 32 MiB ranges and checks the
assembled shard against the publisher's SHA-256. It writes one packed
safetensors file per original tensor and verifies the files before committing
the shard to `manifest.json`. With `--delete-staging`, it removes only the
verified shard's temporary BF16 file and download ranges. Reuse the same
metadata, staging, output and calibration arguments when resuming.

The stream applies g32 INT4 to all routed experts and the selected attention
and shared-expert matrices. It uses the independently measured routed blend
bank for layer 0 with `--layer0-bank`. The other INT4 projections use the same
codec with uniform weighting. Token embeddings, the separate language head and
all 128 n-gram table parts use rowwise INT8. Other tensors, including routers,
normalization, vision and MTP, retain their original representations.

The official tensor headers give a projected payload of 45,195,553,272 bytes for
all 1,466 tensors. Report bytes and coverage from the completed manifest. Use
[`qwen4_stream_eval.py`](../research/experiments/qwen4_stream_eval.py) to evaluate
the packed text graph one resident block at a time, including disk-backed n-gram
lookup. Layer 0's native routed error measurement is a local check. Evaluate
held-out full-model perplexity separately.
