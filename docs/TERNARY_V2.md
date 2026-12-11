# Ternary V2 — strict recovery implementation

Experimental opt-in path. The original Memory-Native and MX6 defaults are unchanged.
This is real packed storage and CPU/CUDA reference code, not a claim of recovered
Qwen4 quality or a fused inference backend.

## Current experimental evidence

See [the 2026-12-07 matched momentum and exact discrete gates](../research/results/TERNARY_V2_GATES_2026_12_07.md). The eight-case synthetic gate did not establish a momentum recovery advantage; exact discrete local search improved mean held-out MSE by 3.35–3.97% at unchanged deployment bytes. These are small-matrix results, not Qwen4 or language-model quality measurements. The subsequent [sparse pair and safe screening report](../research/results/TERNARY_V2_SPARSE_PAIR_2026_12_07.md) records a 33x search speedup at width 512 with 1.81% of pairs and 93.1% of the full reference's local test-MSE gain (two synthetic seeds). Exact omitted-pair screening agreed with exhaustive search but is slower in its current CPU implementation. The next gate is vectorized screening and authentic BF16 donor weights with independent activation shards.

Real-weight validation: [Qwen2.5-0.5B gates](../research/results/TERNARY_V2_QWEN_REAL_2026_12_07.md). The full-network pilot replacing only six K/V projections yielded PPL 17.868 (donor), 18.847 (warm), 18.826 (sparse); no robust recovery advantage established. Full conversion and KD remain open.

T4 implementation: [SM75 optimization and measured gate](../research/results/TERNARY_V2_T4_2026_12_08.md). Cached-Gram FP32 search passed all ten CPU/CUDA mechanism tests on Tesla T4; it reduced incremental temporary memory but did not establish a meaningful speedup. The optional fused SM75 CUDA score backend passed 11/11 CPU/CUDA mechanism tests on T4 (Kaggle v3) and sped up the matched search core by 1.47x–3.58x at identical final MSE; measured temporary PyTorch allocations fell by 70–91%. The full-decoder T4 gate v2 completed 168/168 matrices after the CUDA SPD triangular solve fix. It achieved 1.753 decoder bpw in 570.95 s, but PPL 24.22 (donor) -> 99,088.63 (warm) -> 84,231.58 (sparse), so the quality gate FAILED. See [exact results](../research/results/ternary_v2_qwen_full_t4_v2_2026_12_09_summary.json) and [current Codex/local NVIDIA handoff](CODEX_HANDOFF_QWEN4.md). Prioritize diagnosis and quality recovery before Qwen4 conversion.

## Implementation

- `src/memory_native/ternary_v2.py`: packed 5-trits/byte deployment
  (1.6 bits/value before padding and scales), signed raw-gradient EMA
  (FP32/BF16/packed INT4 or disabled), row/group RMS with startup correction,
  independent INT8/FP32 residual, symmetric nearest transition, stochastic
  rounding of hidden state, rail anti-windup, optional diagonal curvature
  rejection, explicit scale rebasing and a resumable per-layer checkpoint.
- `src/memory_native/donor/ptq.py`: Solver-v3 bridge via opt-in
  `kind="ternary_v2"`, including the existing supported stacked/legacy MoE
  conversion paths, permutations, salient overrides, and fixed bias.
- `src/memory_native/ternary_v2_kd.py`: strict whole-model KD with cached
  teacher top-k probabilities plus tail mass, explicit logical optimizer
  step, matched original counter and STE/AdamW controls, inference-only export.
- `src/memory_native/ternary_v2_recovery.py`: bounded local projection and
  routed SwiGLU expert recovery, warm-candidate preservation, manifest
  checkpoint/resume.
- `tests/test_ternary_v2.py`: mechanism, numerical, checkpoint, KD,
  Solver-v3, MoE and streaming regressions.

## Strict update

With fixed group scale s and visible trit t:

```
m <- mu*m + (1-mu)*g                  # raw gradient before normalization
v <- beta*v + (1-beta)*mean(g^2)       # row/group second moment of raw g
d <- clip(-lr * bias_correct(m)/(sqrt(bias_correct(v))*s))
z <- t + r + d
t_new <- clip(round_symmetric(z), -1, 1)
r_new <- z - t_new                    # separate from m
```

Outward residual at a rail is dropped; other residuals are bounded and
optionally stochastically packed to INT8. A diagonal surrogate can reject
a proposed transition using g*dw + curvature_weight*hdiag*dw^2/2.
It is not a proof of monotonic network loss. The local linear runner uses
a calibration diagonal for the local MSE objective; the full KD CLI leaves
that gate off, because input covariance alone is not a valid end-loss Hessian.
The forward is always s*t plus any explicitly budgeted frozen salient
overrides and bias. No residual exposure at any training step.

INT4 stores two signed codes in each byte with BF16 group-32 scales; the
current update uses the freshly computed float EMA and stores its quantized
version for the next step. Inference export drops m, v, r and the update
clock. For group 128 FP16 scales, the ideal deployment body is 1.725 bpw
(1.6 trit + 0.125 scale), before padding, permutations, salient values,
bias and untouched model parameters. The PTQ API defaults to FP32 scales
to preserve its original solver output; the CLI explicitly selects FP16.

Unlike legacy counter updates, V2 accumulates gradients during backward,
then commits at `step_ternary(model)`. Divide losses by the number of
microbatches when accumulating. Sparse unused layers do not update their
clock; reused layers accumulate their contributions. Never modify weights
between a forward and its backward. A nonfinite gradient is rejected
before model updates; this is not a transactional rollback of arbitrary
hardware failures. Use `model.to(device)`, not dtype-wide casts of the
optimizer buffers. CPU/CUDA only; no DDP, XLA/TPU or fused Vulkan claim.

## Full donor KD (T4-sized models)

Install the existing donor extras, then use separate local text files for
calibration, training and held-out validation. Use the same pinned model
revision, data, LR tuning protocol, scale/salient settings, token budget and
seeds across arms. The CLI builds the teacher cache before converting the
same resident model, avoiding a second resident teacher. The legacy arm
requires accumulation=1. The QAT control uses ordinary FP32 latent weights.

```bash
python scripts/run_ternary_v2_kd.py --model Qwen/Qwen2.5-0.5B \
  --calib calib.txt --train train.txt --val val.txt --output runs/v2-int4 \
  --arm int4 --device cuda --dtype fp16 --hessian-budget-gib 1 \
  --seq 128 --steps 200 --seed 0
```

Use distinct output directories and arms `warm`, `legacy`, `none`,
`fp32`, `bf16`, `int4`, `qat`. The no-EMA V2 arm and original counter
arm are distinct. The warm candidate is always saved before training and
only replaced by a better strict held-out NLL. Save metrics and exact
data hashes. `best.pt` is the custom inference artifact, not a standard
HF safetensors checkpoint; use `load_deployment` on a compatible model
graph and move the restored graph to the device. No native GGUF writer
or Qwen4/Polaris integration is included here.

## Streamed matrices and experts (bounded GPU memory)

Supply CPU tensor shards with actual, separate calibration/train/validation
activations. For an expert use its routed hidden states, not arbitrary
unrouted samples. Never treat zero-token experts as covered.

```json
{"entries":[
  {"name":"block.0.expert.0","file":"expert0.pt","kind":"swiglu"},
  {"name":"block.1.proj","file":"projection.pt","kind":"linear"}
]}
```

Each linear shard contains `weight` [out,in], `train_x`, `val_x` and
optionally `calib_x`, `train_y`, `val_y`. SwiGLU shards contain
`gate`, `up`, `down`, `train_x`, `val_x`, optionally `calib_x`.
This runner operates on one entry at a time, saves only packed deployment
weights and metrics, and resumes by checking source SHA256 and configuration.

```bash
python scripts/run_ternary_v2_stream.py manifest.json runs/stream \
  --device cuda --group 128 --momentum-dtype int4 --curvature-gate
```

The expert runner computes the student gate/up features and uses them
against teacher down targets; the entire expert's held-out MSE is guarded
against its warm baseline. Local MSE is not a substitute for model NLL
or long-context/tool-use tests. Preparing full Qwen4-compatible routed
shards, full network evaluation on the 35B donor, multi-GPU orchestration
and optimized inference are separate integration gates.

## Validation

```bash
python -m pytest tests/test_ternary_v2.py -q
```

The new code uses dense temporary decode/correlation buffers (FP32), so
neither the persistent bit count nor the per-matrix runner proves that a
whole 35B model fits a T4. T4/Kaggle quality and throughput are unmeasured.
