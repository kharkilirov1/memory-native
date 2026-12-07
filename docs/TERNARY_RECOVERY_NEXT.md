# Ternary recovery: next controlled experiment

Status: **planned, not executed** (2026-12-07). Track T from [Start here](START_HERE.md).
This is a testable research protocol, not a claim of a new result.

## Question

Does a persistent per-weight first moment of raw gradients improve the
strict deployable quality of an already-trained ternary donor conversion,
relative to the same conversion and training budget without that moment?

The motivation is the measured [MX6 momentum result](../research/results/mx6_g4_momentum_2026_11_01.md).
It concerns FP4-visible training, not ternary donor recovery, so the transfer
must be demonstrated. The prior [Gemma 12B failure](../research/results/GEMMA12B_CACHED_KD.md)
also motivates selecting every checkpoint with the deployed readout.

## Separate the variables

For a group scale s, visible weight t in {-1,0,+1}, and hidden residual r,
the forward weight is s*t throughout strict recovery. Any salient channel is
identical and fixed across arms unless explicitly accounted for. Never expose r
in the main forward path. Distinguish:

- first moment m = EMA of raw gradient g;
- second moment / RMS statistic v, which determines step scaling;
- quantisation residual r, which tracks unapplied displacement;
- discrete code t and group scale s, which alone determine the visible weight
  (plus any explicitly budgeted salient channel).

A candidate update uses m_new = mu*m_old + (1-mu)*g, then RMS-normalizes the
first moment using a documented v definition, and integrates the displacement
into r before proposing a discrete transition. Quantize m only after the
full-precision reference is understood. Do not conflate this with the old
normalized-gradient counter, or claim this is equivalent to AdamW.

The first experiment holds scales fixed and uses the existing conversion output.
Trainable scales, error-feedback variants and curvature-aware transition
acceptance are subsequent, separately controlled experiments. A transition
gate based on a quadratic loss model is a candidate, not a guarantee on the
nonlinear network loss.

## Stage 0 — mechanism contracts on CPU

Before a donor run, implement any new optimizer path as opt-in, with tests:

1. alpha=0 strict readout at all training, evaluation and export steps;
   changing only hidden state cannot change the visible forward.
2. Persistent direction: alternating gradients cancel in the expected EMA;
   constant gradients converge to the expected value. Use a float reference
   before testing INT4 or FP8 encoding. Track clipping and rounding bias.
3. A visible ternary transition does not reset the first moment; residual
   accounting and saturation are tested independently. No wraparound.
4. Zero LR / frozen scale is a no-op for visible weights; record whether
   hidden optimizer state is intentionally updated. Old-weight gradients
   and exactly one update per logical step must hold.
5. Save/resume equivalence; verify named rounding streams and code paths.
   Do not bypass existing execution guards to implement accumulation.
6. Compare eager reference with any fused kernel before timing.

## Stage 1 — small donor, matched arms

Use one pinned, affordable dense donor (e.g. Qwen2.5-0.5B), one pinned
calibration set, one strict warm conversion using the existing
[solver guide](solver_v3_consolidated.md), and a disjoint held-out evaluation
set. Start from the same weights and identical deployment precision/bit budget.

| Arm | Visible format | Training path | Purpose |
|---|---|---|---|
| W | strict ternary | none | warm checkpoint; always eligible |
| A | strict ternary | existing counter, no added EMA | matched baseline |
| B | strict ternary | same as A + BF16/FP32 raw-gradient EMA | isolate direction memory |
| C | strict ternary | same as B, INT4 momentum | measure cost of compressing the first moment |
| D | strict ternary | conventional latent-weight QAT + optimizer | quality/compute reference |

Do not combine new optimizer changes, scale learning, rotation or curvature
gating in B; isolate them in later arms. Use a small LR sweep selected on a
validation subset, a matched decaying schedule, identical batches/token
budgets, loss terms and teacher logits, and at least four seeds for confirmatory
comparisons. Fix the held-out test set before tuning. Keep the warm candidate
even when all recovered checkpoints are worse.

Measure strict token-weighted NLL/PPL and paired uncertainty, not a ratio
of log-PPL as a quality percentage. Also measure task performance if available
and gradient-direction reversal, actual visible flips, residual saturation,
zero/rail fractions and momentum quantization error. Record deployment bytes
(including scales/salient/metadata), optimizer state, resident and peak memory,
and elapsed time separately.

**Gate:** B must beat both W and A on held-out strict quality with a consistent
paired improvement; no hidden-state export advantage. C must retain the gain
within a predeclared tolerance and show the intended memory saving. D reports
the attainable reference at the matched budget, not a mandatory competitor
to beat. Abort an arm on nonfinite values, violated invariants, or persistent
strict degradation beyond a preregistered tolerance. Negative results remain
valuable. If B does not pass, do not promote the momentum hypothesis as a fix.

## Stage 2 — scale to MoE only after the gate

Use the original BF16 donor, not an already degraded quantization. Route
expert calibration by actual activation coverage, including rare experts.
Keep router, attention/recurrent-state paths, and sensitive non-expert
tensors unchanged at first. Pin the baseline precision of those tensors and
account for all retained weights. Track router agreement, expert output error,
strict end-to-end NLL, reasoning/code/tool-use and long-context quality.
A sparse layer that is reused in a graph must accumulate before the one
logical update; do not assume MX6's reuse mode is available in the ternary path.

Only increase the donor scale after passing the small-model gate and measuring
the required compute and storage. Keep embedding-table compression a separate
experiment. No promised quality percentage or model size is implied.

## Evidence and implementation locations

- [Current workflows](../scripts/README.md) and [architecture contract](ARCHITECTURE.md).
- [Historical mechanism ledger](LESSONS.md), especially R1–R4, T1, T11, M4, S11.
- [Strict-readout counterexample](../tests/test_strict_exposure.py).
- [Counter stability negative results](../research/results/COUNTER_STABILITY.md).
- [MX6 fused INT4 report](../research/results/mx6_g4_fused_m4_1b_2026_11_03/README.md).
- [Reproducibility](reproducibility.md): record exact commit, environment, commands,
  seeds, dataset identity, and raw per-step outputs. Add the result to the existing
  [results index](../research/results/README.md), including failures.

No new runner, optimizer, conversion, or quality measurement was introduced
by this protocol document.
