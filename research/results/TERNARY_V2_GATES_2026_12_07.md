# Ternary V2: matched momentum and exact discrete transition gates

Date: 2026-12-07. Scope: synthetic donor-matrix recovery on Windows CPU,
PyTorch 2.12.1+cpu, one PyTorch thread. No donor LLM, GPU timing, INT4 kernel
or Qwen4 end-to-end quality claim.

## Source and reproducibility

- Implementation tested: [edee031](https://github.com/kharkilirov1/memory-native/commit/edee03115a90f10270219229119b7e0df83eabd5).
- Existing Ternary V2 suite: **28 passed** (3.50 s pytest test time).
  Initial run reported four setup errors because the host denied writes to its
  temporary directory; all 28 passed with a fresh writable test directory.
- [Matched momentum runner](../experiments/ternary_v2_matched_gate.py),
  source commit [6c35101](https://github.com/kharkilirov1/memory-native/commit/6c3510113d5fece7ed798c6f62bca761e350fe42).
  [Recorded results](ternary_v2_matched_gate_2026_12_07.json).
- [Exact discrete runner](../experiments/ternary_v2_discrete_gate.py),
  source commit [d1b81f1](https://github.com/kharkilirov1/memory-native/commit/d1b81f1c64520ff8fbe8ed0faac18c13695299a8).
  [Recorded results](ternary_v2_discrete_gate_2026_12_07.json).

From an installed checkout or with PYTHONPATH=src:

```bash
python -m pytest tests/test_ternary_v2.py -q
python research/experiments/ternary_v2_matched_gate.py --seeds 4 --steps 80
python research/experiments/ternary_v2_discrete_gate.py --seeds 4 --steps 80
```

Eight paired cases: seeds 0–3, isotropic and correlated Gaussian activations.
Each case uses a synthetic 16 x 32 dense teacher, group size 16, fixed FP32
scales, no salient overrides, 96 calibration rows, 192 training rows,
192 selection rows, and 768 untouched test rows. Identical Solver-v3
warm starts per case. The final test split is evaluated only after checkpoint
selection; the warm start remains eligible. The recorded deployment tensor
payload is 368 bytes in every arm. This small shape's padding, permutation,
and scale overhead are substantial, so its bytes must not be extrapolated as
a model-level bit rate.

## Gate 1 — raw-gradient EMA is not a demonstrated recovery fix

128 candidates (8 cases x 4 arms x 4 learning rates), 80 steps per candidate,
batch 32, rates 0.002/0.01/0.03/0.1, cosine to 5% of the starting rate.
The three V2 arms use the same FP32 residual and differ only by momentum
storage; QAT is a separate conventional optimizer control.

| Arm | Mean final test MSE / warm MSE | Wins over warm (of 8) | Non-warm checkpoints selected |
|---|---:|---:|---:|
| V2 no EMA | 1.002443 | 1 | 2 |
| V2 FP32 EMA | 1.002437 | 0 | 1 |
| V2 INT4 EMA | 1.000867 | 0 | 1 |
| FP32 latent QAT + AdamW | 0.996932 | 4 | 4 |

The FP32 and INT4 EMA arms do not pass the strict quality gate against the
warm baseline. No general conclusion about momentum in LLM recovery follows;
the problem and budget are small, and the original initialization is strong.
The INT4 arm's small difference from the no-EMA arm is not a robust win.

## Gate 2 — exact discrete moves

For a row of a strict deployed matrix with fixed scales, let
e = q - w and H = X^T X / N, with q the current quantized row. The exact
quadratic error is e H e^T. Changing one or two coordinates by d gives

    delta = 2 d H e^T + d H d^T.

For two coordinates i, j, this includes the cross-term 2 H[i,j] d_i d_j.
Thus two moves may be beneficial jointly even when neither is beneficial
alone. The oracle exhaustively searches the three possible trits per
coordinate (or nine pairs) and accepts strictly negative exact cost.
Each row is independent in this local objective; each accepted parallel
round is checked against the recomputed training objective in float64.

Analytic counterexample, H=[[1,.9],[.9,1]], s=(1,1), w=(.6,-.6), q=(0,0):
no one-coordinate ternary move improves the objective 0.072; the joint move
q=(1,-1) reduces it to 0.032. This is an exact local quadratic witness, not
a network-loss theorem.

| Arm | Mean test MSE / warm | Test wins (of 8) | Final train objective / warm | Mean search seconds |
|---|---:|---:|---:|---:|
| Exact single-coordinate | 0.966499 | 6 | 0.850261 | 0.00689 |
| Exact two-coordinate | 0.960267 | 6 | 0.813348 | 0.02131 |

Same eight cases, same warm weights, same deployment bytes, max 80 search
rounds per arm. Candidate selection includes the converged checkpoint even
between evaluation intervals. Pair search converged after 2–6 rounds in
these cases. Pair selection is not uniformly better than single selection
on unseen data. Standard deviations of test ratios are 0.03679 and 0.04109.
The average test MSE improvements vs warm are 3.35% and 3.97%, respectively.
These are synthetic local improvements, not percentages of LLM quality.
The search timing is for the tiny prototype and is not comparable to
equal-compute gradient training or production inference.

## Decision and next gate

Keep the EMA implementation as an opt-in, but do not promote it based on
this witness. Exact discrete search is worth investigating as a calibration/
initialization lever, not as a substitute for network-level recovery.
Full pair enumeration scales quadratically in input width and creates large
temporary scores. The prototype deliberately rejects salient overrides.
Next: use a restricted candidate graph of correlated coordinates and
incremental gradients, maintain the same strict bit budget, test on real
routed activation shards, and compare against the current Solver-v3 with
matched calibration/compute and a separate final test. Require model-level
strict NLL and task gates before asserting any benefit for Qwen4.

No default optimizer, model conversion, or inference format was changed.
