# Ternary V2 — original Qwen2.5-0.5B first real-data gate

Status (2026-12-07): **local real-weight gate and full-network partial-conversion gate completed**.
The first section is not a full-model perplexity result; the final section evaluates the complete network after six projections are converted. The pinned donor is
[Qwen2.5-0.5B, revision 060db649](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987),
with BF16 values from its original safetensors file, not a dequantized GGUF.
The range-based run checked exact HTTP Content-Range or complete local parts
and recorded per-tensor hashes. It did not yet verify the hash of the entire
988,097,824-byte checkpoint.

## Design

- [Runner](../experiments/ternary_v2_qwen_first_layer_gate.py),
  commit [f1c1963](https://github.com/kharkilirov1/memory-native/commit/f1c19636c26cd83e54cf6658c17d91bae4c5cf48).
- [Raw result](ternary_v2_qwen_first_layer_2026_12_07.json).
- Underlying Ternary V2 implementation edee031; PyTorch 2.12.1+cpu,
  Windows, two CPU threads. Original BF16 tensor values are decoded to FP32.
- K and V projections of layer zero, each 128 x 896; fixed FP32 group
  scales (group 128), symmetric Solver-v3, four refinement iterations,
  no salient channel. The original biases are kept identical in both arms.
- First-layer projection inputs are exactly the FP32 embedding/RMSNorm
  calculation for the selected token IDs. 512 distinct IDs per stage
  (128 per EN/RU/code/math domain), disjoint across calibration, search,
  checkpoint selection and final test. Restricted to token IDs < 32768
  because the complete embedding table was not yet available. This is a
  deliberately selected, deduplicated cohort, not corpus-frequency sampling.
  Tokenizer family is Qwen2.5; the corpus manifest names Qwen2.5-1.5B.
- Compare warm solver against eight-neighbor sparse exact pair search,
  six rounds maximum, row tile 16. Each row selects its checkpoint only
  on the selection activations; final test never selects the checkpoint.

## Results

| Projection | Warm test MSE | Sparse test MSE | Relative reduction | Changed trits |
|---|---:|---:|---:|---:|
| K | 0.0195231391 | 0.0192777067 | 1.257% | 709 |
| V | 0.0002191453 | 0.0002174102 | 0.792% | 678 |

6,660 retained edges (1.661% of all possible pairs) per projection.
30,720 bytes per packed deployment, including FP32 scales, permutation,
bias and metadata tensors. That is 2.143 bpw relative to 114,688 matrix
weights; original BF16 matrix alone is 229,376 bytes, ~7.47x larger.
Both arms have identical byte budgets. Whole model bit rate is not measured.

Process peak working set 554,369,024 bytes, total elapsed 6.503 s
(measured from reading inputs through the local projection result, excluding
Python startup/import and prior download). K: solver 1.634 s,
graph 0.056 s, search 1.213 s. V: 1.692, 0.048, 1.207 s.
No extrapolation of these memory or speed values to 35B conversion.

Normalized output error for V remains about 31% of teacher output energy,
so an improvement relative to an already lossy warm start does not show
that ternary conversion preserves original quality. K's output energy
includes its large unchanged bias; do not compare K and V normalized error
as a direct importance score.

## Next gate

The [full-model partial-projection runner](../experiments/ternary_v2_qwen_real_gate.py)
loads the complete pinned donor and evaluates model NLL before/after
replacing explicitly chosen projections. The first layer range gate is
not a substitute for that result, nor for full-model ternarization or
recovery. Keep the defaults unchanged until the model-level comparison.

## Completed full-network partial-conversion gate

The entire checkpoint was subsequently downloaded; SHA-256 matched
`88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`.
[Runner](../experiments/ternary_v2_qwen_real_gate.py),
[24efd6c](https://github.com/kharkilirov1/memory-native/commit/24efd6c5f5e925ad6df902110eab3c6d5f4e8176);
[raw result](ternary_v2_qwen_model_2026_12_07.json). Only K/V projections at
layers 0, 11, 23 were replaced: six matrices, 688,128 weights, 184,320
deployment tensor bytes (both arms), fixed FP32 scales. All other weights
remain original. No subsequent KD/recovery was run. FP32 CPU execution
of original BF16 values; two threads. Each of the calibration, search
and selection sets contains 512 tokens from disjoint corpus windows.
The test set has 1,008 scored next tokens (16 independent sequence windows
of 64 tokens, four domains equally weighted). This is a small pilot,
not a benchmark of a completely converted model.

| Domain | Donor PPL | Solver-v3 | Sparse pair |
|---|---:|---:|---:|
| EN | 28.25342 | 29.85412 | 29.49947 |
| RU | 20.82514 | 21.71777 | 22.05754 |
| Code | 5.20585 | 5.31874 | 5.35484 |
| Math | 33.27767 | 36.59116 | 36.04710 |
| All | 17.86800 | 18.84738 | 18.82552 |
| All NLL | 2.883011 | 2.936374 | 2.935213 |

Sparse search reduced PPL relative to the warm result by 0.116%, or
removed about 2.18% of the excess NLL over the donor. The small dataset
and single split preclude a robust generalization claim. Local held-out
MSE improved on 3/6 projections, while selection error improved on all.
This indicates a generalization/criterion mismatch, not a reliable
whole-model recovery gain. EN and math improved compared with warm;
RU and code degraded. Process peak working set was 3,289,849,856 bytes
and total experiment time 70.719 s, excluding prior download and import.
The local solver-plus-search costs per K/V projection were about
1.6–1.7 s and 1.2 s, respectively. The pilot does not estimate the
whole 35B model's conversion cost.

**Decision:** do not promote this solver recipe to the default. Next,
isolate the effect of a larger calibration/selection set, improve the
selection objective (network NLL or teacher output sensitivity rather
than independent row-local MSE alone), and compare against a matched
no-recovery control and strict KD. A full-model ternary conversion and
MoE test are still open.
