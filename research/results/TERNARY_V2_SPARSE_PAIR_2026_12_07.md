# Ternary V2 — sparse correlated pair search and safe omitted-pair screening

Date: 2026-12-07. CPU reference experiments only; no Qwen4 end-to-end
quality, runtime kernel, or production optimizer claim. This continues
[the matched momentum and discrete gates](TERNARY_V2_GATES_2026_12_07.md).

## 1. Algorithm

For a row, hold the group scales fixed. Let q=s*t, e=q-w, X the
training activations, H=X^T X/N and y=X e^T. For a single coordinate i,
a move d_i has exact quadratic cost

    A_i(d_i) = 2 d_i g_i + H_ii d_i^2,  g = y^T X/N.

For two distinct coordinates, the cost is
A_i(d_i)+A_j(d_j)+2 H_ij d_i d_j.

Build an undirected graph by taking the union of each coordinate's k
strongest absolute normalized correlations (excluding self). Compute the
correlations in column blocks; do not retain the full Gram matrix during
the search. Store the exact raw correlations of retained edges.
Always include all single-coordinate moves. Choose the best retained
pair/single per output row; update the actual activation residual with
the changed columns. Every accepted move is checked against its actual
local quadratic objective. Score in edge tiles rather than retaining an
all-edge score tensor. The current reference still uses exact quadratic
arithmetic for graph construction once; the existing Solver-v3 warm-start
also still forms a dense Gram matrix. Do not claim subquadratic total PTQ.

At most n*k undirected edges are retained, versus n*(n-1)/2 exhaustive
pairs. Search cost per round is O(R*N*n + R*n*k) arithmetic (R output
rows, N training activations, fixed three trit values), excluding
graph construction. Deployment remains the same packed ternary format.

## 2. Measured quality and cost

Implementation: [sparse pair runner](../experiments/ternary_v2_sparse_pair_gate.py),
commit [aeaefb0](https://github.com/kharkilirov1/memory-native/commit/aeaefb0bf0776d85723d72b71f12c24c98869a3c).
Underlying Ternary V2 library: edee031. Windows CPU, PyTorch 2.12.1+cpu,
one thread. Each arm shares the warm Solver-v3 weights, fixed scales,
and training/selection/test activations. Test is disjoint from selection.
Max 40 rounds, 32/128 widths four seeds per distribution, 512 width two
seeds. Selection checkpoints every five rounds plus the final candidate.
Thus the width-32 full-pair result need not match the previous report's
different selection cadence.

Raw evidence:
- [32/128 widths, 12 cases](ternary_v2_sparse_pair_32_128_2026_12_07.json)
- [512 width, 2 cases](ternary_v2_sparse_pair_512_2026_12_07.json)

Ratios are mean local test MSE / warm MSE (lower is better); timings
are mean search seconds, excluding graph construction.

| Width / distribution | Full | corr4 | corr8 | corr16 | random8 |
|---|---:|---:|---:|---:|---:|
| 32 isotropic | .98661 | .98153 | .98426 | .98705 | .98942 |
| 32 correlated | .93282 | .94368 | .93379 | .93245 | .93885 |
| 128 clustered | .92814 | .94854 | .95078 | .93754 | .95905 |
| 512 clustered | .91966 | .93626 | .92519 | .92181 | .95963 |

| Width / arm | Fraction of exhaustive edges | Graph seconds | Search seconds |
|---|---:|---:|---:|
| 128 full | 1 | .0280 | .5229 |
| 128 corr16 | .13152 | .0050 | .0988 |
| 512 full | 1 | 2.4714 | 14.5430 |
| 512 corr4 | .00987 | .0886 | .3118 |
| 512 corr8 | .01808 | .1045 | .4408 |
| 512 corr16 | .03272 | .1489 | .6650 |

At width 512, corr8 retains 93.1% of the full search's average test-MSE
improvement with 1.81% of the edges, about 33.0x faster search (31.2x
including this prototype's graph build). corr16 retains 97.3% with
3.27% of edges, about 21.9x faster search (20.9x including graph build).
Only two seeds here. These timings compare the current reference
implementations, not optimal dense BLAS or GPU kernels. All deployment
tensor payloads are unchanged relative to each case's warm checkpoint.
The matched random-edge control shows the value of correlation-aware
selection on the clustered fixtures, not universal superiority.

## 3. Certificate for omitted improving pairs

Let tau_i be the kth largest absolute normalized correlation for column i.
Every omitted edge satisfies |rho_ij| <= min(tau_i,tau_j)
<= sqrt(tau_i*tau_j). For a nonzero move define

    u_i = |d_i| sqrt(H_ii),
    r_i = min_{d_i != 0, u_i > 0} A_i(d_i)/u_i^2.

At a single-coordinate stationary point all A_i >= 0. If an omitted
pair improves the objective, then

    A_i + A_j < 2 |rho_ij| u_i u_j
    2 sqrt(A_i A_j) <= A_i + A_j
    r_i r_j < rho_ij^2 <= tau_i tau_j.

Thus only pairs with (r_i/tau_i)*(r_j/tau_j) < 1 need exact examination
(with conservative numerical slack). Zero-amplitude moves have no
cross-term. A zero correlation bound cannot give a helpful omitted
cross-term when singles are stationary. If the single-coordinate
precondition fails, the screening routine refuses to certify that row.

Sort the ratios, enumerate the eligible pairs by a binary-search cutoff,
exclude existing graph edges, and evaluate exact correlations/costs for
the remaining candidates. If none improve and retained pairs do not
improve, the current row is two-coordinate stationary for the local
fixed-scale quadratic. This is NOT a global optimum certificate and
NOT an end-to-end neural network guarantee.

The earlier additive lower bound in the sparse runner also holds:
A_i+A_j+2H_ij*d_i*d_j >=
(A_i-tau_i*u_i^2)+(A_j-tau_j*u_j^2).
Its two-smallest-margins relaxation is conservative.

## 4. Verification and negative performance result

[Safe screening runner](../experiments/ternary_v2_pair_screen_gate.py),
commit [d22404d](https://github.com/kharkilirov1/memory-native/commit/d22404d9b3aa203b76af96d133f2d98076d95b41).
[Raw results](ternary_v2_pair_screen_2026_12_07.json).
The analytic counterexample has no improving single-coordinate move
but an improving pair with cost -0.04. Verified 48 random stationary
rows against the exhaustive pair oracle; then 32 additional stationary
rows from two seeds at each width 128/512. All screened exact optima
agreed with the full pair oracle within the asserted tolerance.

| Width | Sparse-stationary rows | Actually pair-stationary | Missed improving pair | Fraction of omitted pairs scored | Screen time | Full graph + check |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 16 | 7 | 9 | .19310 | .0801 s | .0493 s |
| 512 | 16 | 7 | 9 | .19617 | 3.1116 s | 2.0855 s |

The criterion eliminates roughly 80% of omitted pair scoring work in
these fixtures. Nevertheless, the current Python CPU screen is slower
than the reference full-graph check because it constructs row-specific
candidates and computes their raw correlations separately. Do not
advertise the certificate as a runtime acceleration yet. A graph-only
stationary point is not necessarily a full pair-stationary point.

## 5. Next gate / real data boundary

The connected PC has actual Qwen4 intermediate traces in Polaris Stream
and an 8x2048 dequantized IQ1_S gate fixture. The inspected activation
families include alternative diagnostic variants of the same code/prose
prefixes, plus neighboring positions of one short prefix. They are not
a sufficient independent routed-activation corpus, nor are the gate
weights the original BF16 donor. No real-donor recovery experiment was
run on them and no quality claim is made for Qwen4.

Next: vectorize and cache the union of row-specific screened edges, use
adaptive k only where improvement remains possible, then test the
strict search against Solver-v3 on authentic BF16 projection weights
with independent routed calibration/selection/test activations. Compare
end-to-end held-out NLL and task metrics at a matched deployment budget.
Do not modify the live Polaris engine or default Memory-Native path
based on the synthetic gate.

Reproduction (from installed checkout or PYTHONPATH=src):

```bash
python research/experiments/ternary_v2_sparse_pair_gate.py --widths 32,128 --seeds 4 --steps 40 --output run_32_128.json
python research/experiments/ternary_v2_sparse_pair_gate.py --widths 512 --seeds 2 --steps 40 --output run_512.json
python research/experiments/ternary_v2_pair_screen_gate.py --widths 128,512 --seeds 2 --neighbors 8 --steps 120 --output run_screen.json
```

Use new output filenames; runners refuse to overwrite existing raw results.
