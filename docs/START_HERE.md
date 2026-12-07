# Start here: research navigation

Last reviewed: 2026-12-07. This is the routing index, not a new experimental report.
The package is experimental; published historical measurements are not new
reproductions. Follow the evidence links before quoting numbers.

## 1. Choose exactly one research track

| Track | Purpose | Entry point | Current boundary |
|---|---|---|---|
| T — Ternary donor conversion and recovery | Compress an already-trained model; measure strict deployed quality | [Solver v3](solver_v3_consolidated.md), [workflow tools](../scripts/README.md), [next recovery experiment](TERNARY_RECOVERY_NEXT.md) | Large-donor quality parity remains open; do not start from the failed Gemma recipe |
| M — MX6 / NVFP4 training | Learn using a compact latent grid and first moment, with FP4-visible weights | [MX6 README](../research/mxfp4-native-no-state/mxfp4-native/README.md) | INT4 momentum is promising; 1B quality gap remains |
| K — Kernels and memory | Correctness, throughput, peak memory, decode and update paths | [Evidence](evidence.md), [speed recovery report](https://github.com/kharkilirov1/memory-native/blob/research/speed-recovery/research/results/speed_recovery_2026_10_18/REPORT.md) | Kernel speed is not model speed or time-to-quality |
| A — Archive | Read earlier approaches, including failures | [Research index](../research/README.md), [artifact manifest](../research/results/ARTIFACT_MANIFEST.md) | Historical runners are not current defaults |

Do not conflate T with M: deployment bit rate and training-state bit rate are
different objectives. T may use a temporary high-precision optimizer if that
improves final ternary quality. M studies the stricter training-memory question.

## 2. Branch map

Snapshot before this maintenance branch, based on comparisons against `main`.
Counts are historical snapshot values, not live counters.

| Branch | Role | Relation to main |
|---|---|---|
| [main](https://github.com/kharkilirov1/memory-native/tree/main) | Stable reference for the ternary library and recovery tools | baseline |
| [research/mxfp4-native-no-state](https://github.com/kharkilirov1/memory-native/tree/research/mxfp4-native-no-state) | Current default branch; MX6 plus inherited ternary package | 62 ahead, 0 behind |
| [research/lut-multi-token](https://github.com/kharkilirov1/memory-native/tree/research/lut-multi-token) | LUT and multi-token kernel experiments | 9 ahead, 0 behind |
| [research/speed-recovery](https://github.com/kharkilirov1/memory-native/tree/research/speed-recovery) | Model-level speed investigation and fixes | 18 ahead, 0 behind |
| [research/standard-format-counters](https://github.com/kharkilirov1/memory-native/tree/research/standard-format-counters) | Historical standard-format counter work | same commit history as main in the comparison |

The default branch snapshot used here is
[`77b07348`](https://github.com/kharkilirov1/memory-native/commit/77b07348ebb91ffe4a5f5cae4069d34b7f59e349).
The branches are deliberately retained. The comparison does not establish that
their implementations are interchangeable. A fix in one track does not count as
a fix in another until it has been ported and tested there.

## 3. Physical layout (existing paths remain unchanged)

- `src/memory_native/`: ternary library, counter states, rounding, donor
  conversion, recovery, reversible blocks and CUDA/MLX integration.
- `scripts/` and `notebooks/`: current workflows; use their READMEs.
- `tests/`: library correctness and regression tests.
- `research/mxfp4-native-no-state/mxfp4-native/`: separately scoped MX6
  implementation (`mx6/`, `probes/`, `tests/`). Its training rules and
  validation are not the ternary library's defaults.
- `research/results/`, `research/notes/`, `research/campaigns/`: reports,
  raw measurements, historical decisions and external-runner requirements.
- `docs/`: current user guides, status and this routing index.
- `research/layout-map.json`: historical path mapping after prior migration.

Do not physically move working packages just to make the tree look tidy.
Do not merge experimental branches wholesale to collect isolated fixes.

## 4. Decision register: start here before changing a training rule

The detailed source of truth is [LESSONS.md](LESSONS.md). This table indexes
decisions relevant to the next work. "Observed" means recorded in a historical
report, not independently rerun during this documentation review.

| ID | Mechanism / problem | Evidence | Decision / open gate |
|---|---|---|---|
| D01 | No explicit per-weight first moment: noisy direction reversals in MX6 | [Nov 1 momentum report](../research/results/mx6_g4_momentum_2026_11_01.md) | MX6 has EMA; ternary recovery transfer remains unvalidated. Compare against identical no-EMA control. |
| D02 | Normalise before accumulation: fine-grain RMS can amplify quiet gradients | [Phase 2](../research/mxfp4-native-no-state/mxfp4-native/docs/PHASE2.md), [adaptive threshold proposal](../research/mxfp4-native-no-state/mxfp4-native/docs/ADAPTIVE_THRESHOLD.md) | Negative observations; threshold proposal is not established. Separate raw-gradient EMA from RMS normalization. |
| D03 | Soft readout hides strict error: residual disappears at export | [Gemma failure](../research/results/GEMMA12B_CACHED_KD.md), [counterexample](../tests/test_strict_exposure.py) | Select warm/recovered checkpoints only at alpha=0; no soft-only success claim. |
| D04 | Constant LR creates persistent flip noise; a hot recovery schedule damages a good warm start | [LESSONS R1–R4](LESSONS.md) | Use a decaying LR, record actual visible flip rate, keep warm candidate; tune per model. |
| D05 | Non-uniform FP4 gap, rescale ties, insufficient headroom, scale-byte ceiling and code overflow | [Fix commit](https://github.com/kharkilirov1/memory-native/commit/4418e96ea24809e0de0c252b027c861e4ded616b), [LESSONS T2–T4/T16–T17](LESSONS.md) | Corrected mechanisms in MX6; do not assume universal quality improvement or GPU coverage. |
| D06 | Scale rebase noise can perturb dormant counters; RMS startup bias | [Counter stability report](../research/results/COUNTER_STABILITY.md) | Optional corrections have mechanism tests but mixed quality; not new defaults. |
| D07 | Decimation and updates in backward change optimizer semantics | [LESSONS R5/T11](LESSONS.md), [execution contract](ARCHITECTURE.md) | Match effective batches; update once per logical step. No unsupported multiple-forward usage in ternary. |
| D08 | Redundant rung/counter states consume latent resolution | [LESSONS R9](LESSONS.md) | Latent grid promising in MX6; not yet a verified ternary conversion recipe. |
| D09 | PTQ initialization and salient channels dominate recovery starting point | [October PTQ report](../research/results/PTQ_RECIPE_2026_10_17.md) | Start from calibrated FP donor; compare at equal total deployment bits. Defaults and rotation are not universally optimal. |
| D10 | Unreliable telemetry, train/val leakage, unfair timings and incomplete memory accounting | [LESSONS T1/T7/T8/T12/T14](LESSONS.md), [evidence](evidence.md) | Same held-out data, seeds, budget and baseline; verify actual code updates and end-to-end peak. |
| D11 | Sparse/reused layers need correct update lifecycle | [MX6 reuse commit](https://github.com/kharkilirov1/memory-native/commit/77b07348ebb91ffe4a5f5cae4069d34b7f59e349) | MX6 mechanism exists; verify separately for any ternary MoE port. |

## 5. Current evidence and next action

**Ternary:** warm conversion is often better than failed recovery. The recorded
Gemma 12B cached-KD failure is a stop signal for that recipe, not a failure of
every ternary method. Start with [the controlled next experiment](TERNARY_RECOVERY_NEXT.md).

**MX6:** the November 3 [report](../research/results/mx6_g4_fused_m4_1b_2026_11_03/README.md)
records near-baseline loss on a small char model with INT4 momentum, a 1.21B
step-speed/memory improvement, and an unresolved 1B training-quality gap.
Keep that gap explicit. Do not infer Qwen-scale ternary quality from these runs.

**Kernels:** isolate correctness, training speed, time-to-quality, peak memory
and deployed inference. The [LUT report](https://github.com/kharkilirov1/memory-native/blob/research/lut-multi-token/research/results/lut_scaling_2026_10_17/REPORT.md)
and speed-recovery branch are useful evidence; no branch code was silently
imported.

## 6. Where to record new work

- Use [project status](status.md) for the capability matrix.
- Use [LESSONS.md](LESSONS.md) for cross-track mechanism discoveries and
  superseded findings. Include a source, a status and a falsifier.
- Use [the results index](../research/results/README.md) to link new immutable
  run records; keep commands, pinned commits, seeds, datasets and raw outputs.
- Use [the artifact manifest](../research/results/ARTIFACT_MANIFEST.md) for
  external or missing artifacts. Do not invent or overwrite missing evidence.
- Follow [reproducibility](reproducibility.md) and [contributing](../CONTRIBUTING.md).

For a new experiment identify the track, source commit, one falsifiable question,
baseline, metric, and stop criterion before adding a runner. Keep negative
results. Update the existing indexes, rather than creating another competing
roadmap. Do not change a production default without matched evidence.
