"""Exact local quadratic ternary search, fixed scales, CPU research only.

Compare one-coordinate moves to joint two-coordinate moves using the full
training activation Gram matrix. Final test data never select a checkpoint.
This exhaustive pair oracle is quadratic in width; not a Qwen-scale kernel.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import torch

from memory_native.donor.ptq import solve_group_state
from memory_native.ternary_v2 import TernaryV2Config, PackedTernaryLinear, from_solver_state, unpack_ternary
from memory_native.ternary_v2_recovery import gram, local_loss
from ternary_v2_matched_gate import make_case, SOLVER


def objective(t, s, w, H):
    e = t * s - w
    return (e * (e @ H)).sum(dim=1)


def best_move(t, s, w, H, *, pairs):
    """Choose the exact best permitted move per row in float64.

    All tensors are packed-column order. One or two trits can change.
    The option to keep a trit is included in the search.
    """
    o, n = t.shape
    g = (t * s - w) @ H
    levels = t.new_tensor([-1, 0, 1])
    d = (levels - t[..., None]) * s[..., None]
    a = 2 * g[..., None] * d + H.diagonal()[None, :, None] * d.square()
    result = t.clone()
    row = torch.arange(o, device=t.device)
    if pairs and n >= 2:
        i, j = torch.triu_indices(n, n, offset=1, device=t.device)
        scores = a[:, i, :, None] + a[:, j, None, :] + (
            2 * H[i, j][None, :, None, None] *
            d[:, i, :, None] * d[:, j, None, :])
        v, idx = scores.flatten(1).min(1)
        p = idx // 9
        u, z = (idx % 9) // 3, idx % 3
        active = v < -1e-12
        rr = row[active]
        result[rr, i[p[active]]] = levels[u[active]]
        result[rr, j[p[active]]] = levels[z[active]]
    else:
        v, idx = a.flatten(1).min(1)
        active = v < -1e-12
        rr = row[active]
        result[rr, (idx // 3)[active]] = levels[(idx % 3)[active]]
    # Fail closed: verify exact loss, not just a linearized gradient.
    old, new = objective(t, s, w, H), objective(result, s, w, H)
    if (new > old + 1e-10 * (1 + old.abs())).any():
        raise AssertionError("accepted move increased exact training objective")
    return result


def mechanism_test():
    H = torch.tensor([[1., .9], [.9, 1.]], dtype=torch.float64)
    t = torch.zeros(1, 2, dtype=torch.float64)
    s = torch.ones_like(t)
    w = torch.tensor([[.6, -.6]], dtype=torch.float64)
    one = best_move(t, s, w, H, pairs=False)
    two = best_move(t, s, w, H, pairs=True)
    assert torch.equal(one, t)
    assert torch.equal(two, torch.tensor([[1., -1.]], dtype=torch.float64))
    before, after = objective(t, s, w, H).item(), objective(two, s, w, H).item()
    assert after < before
    return {"initial_objective": before, "single_objective": before,
            "pair_objective": after, "pair": two.tolist()}


def run_arm(w, train, select, warm, steps, *, pairs):
    if warm.salient_idx.numel():
        raise ValueError("this research oracle does not support salient overrides")
    perm = warm.perm.long()
    wp = w[:, perm].double()
    H = gram(train).double()[perm][:, perm]
    # Gram is symmetric positive semidefinite in exact arithmetic.
    H = (H + H.T) / 2
    s = warm.scales.double().repeat_interleave(warm.group, dim=1)[:, :warm.in_features]
    t = unpack_ternary(warm.packed, warm.in_features).double()
    best, score, best_step = warm, local_loss(warm, w, select), 0
    initial = objective(t, s, wp, H).sum().item()
    changes = 0
    completed = 0
    for k in range(1, steps + 1):
        new = best_move(t, s, wp, H, pairs=pairs)
        changed = int((new != t).sum())
        if changed == 0:
            break
        t = new
        changes += changed
        completed = k
        if k % 10 == 0 or k == steps:
            orig = torch.empty_like(t); orig[:, perm] = t
            layer = PackedTernaryLinear(orig, warm.scales, warm.group,
                                       perm=perm, scale_dtype=warm.scales.dtype)
            val = local_loss(layer, w, select)
            if val < score:
                best, score, best_step = layer, val, k
    # Evaluate the converged/final candidate, even if it stopped between intervals.
    orig = torch.empty_like(t); orig[:, perm] = t
    layer = PackedTernaryLinear(orig, warm.scales, warm.group,
                               perm=perm, scale_dtype=warm.scales.dtype)
    val = local_loss(layer, w, select)
    if val < score:
        best, score, best_step = layer, val, completed
    assert best.deployment_bytes() == warm.deployment_bytes()
    return best, {"selection_mse": score, "selected_step": best_step,
                  "completed_rounds": completed, "accepted_trit_changes": changes,
                  "train_objective_initial": initial,
                  "train_objective_final": objective(t, s, wp, H).sum().item()}


def run_case(seed, domain, steps):
    w, calib, train, select, test = make_case(seed, domain)
    state, _ = solve_group_state(w, gram(calib), group=16, C=11, **SOLVER)
    warm = from_solver_state(state, group=16,
        config=TernaryV2Config(momentum_dtype="none", residual_dtype="fp32"),
        scale_dtype=torch.float32).export()
    candidates = {}
    for label, use_pairs in (("single", False), ("pair", True)):
        start = time.perf_counter()
        dep, info = run_arm(w, train, select, warm, steps, pairs=use_pairs)
        info["search_seconds"] = time.perf_counter() - start
        candidates[label] = (dep, info)
    baseline = local_loss(warm, w, test)
    result = {"seed": seed, "domain": domain, "warm_test_mse": baseline,
              "deployment_bytes": warm.deployment_bytes(), "arms": {}}
    for label, (dep, info) in candidates.items():
        test_mse = local_loss(dep, w, test)
        result["arms"][label] = {**info, "test_mse": test_mse,
                                 "relative_to_warm": test_mse / baseline}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--output", default=None)
    args = p.parse_args()
    if args.seeds < 1 or args.steps < 1:
        p.error("positive seeds/steps required")
    torch.set_num_threads(1)
    witness = mechanism_test()
    rows = [run_case(seed, domain, args.steps)
            for domain in ("isotropic", "correlated") for seed in range(args.seeds)]
    summary = {}
    for arm in ("single", "pair"):
        ratios = [r["arms"][arm]["relative_to_warm"] for r in rows]
        summary[arm] = {
            "mean_test_ratio_to_warm": statistics.mean(ratios),
            "sd_test_ratio_to_warm": statistics.stdev(ratios) if len(ratios) > 1 else 0.,
            "wins_vs_warm": sum(v < 1 - 1e-6 for v in ratios),
            "mean_search_seconds": statistics.mean(r["arms"][arm]["search_seconds"] for r in rows),
            "mean_train_objective_ratio": statistics.mean(
                r["arms"][arm]["train_objective_final"] / r["arms"][arm]["train_objective_initial"]
                for r in rows),
        }
    out = {"status": "synthetic_only", "torch": torch.__version__, "seeds": args.seeds,
           "max_rounds": args.steps, "mechanism_witness": witness, "cases": rows,
           "summary": summary}
    text = json.dumps(out, indent=2)
    if args.output:
        with open(args.output, "x", encoding="utf8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
