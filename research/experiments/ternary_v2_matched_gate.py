"""Small CPU donor-matrix gate; selection and final test data are disjoint.

This is a synthetic local-MSE experiment, not an LLM quality benchmark.
Run with PYTHONPATH=src python research/experiments/ternary_v2_matched_gate.py
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import torch
from torch.nn import functional as F

from memory_native.donor.ptq import solve_group_state
from memory_native.ternary_v2 import TernaryV2Config, from_solver_state, cosine_lr
from memory_native.ternary_v2_recovery import recover_linear, gram, local_loss
from memory_native.ternary_v2_kd import TernaryV2QATLinear

RATES = (0.002, 0.01, 0.03, 0.1)
ARMS = ("none", "fp32", "int4", "qat")
SOLVER = {"grid": "sym", "scale_refit": "align", "refine_iters": 4,
          "salient_first": 0.0, "in_sweep_refit": False}


def make_case(seed, domain):
    # Independent random streams for weights, calibration, training, selection,
    # and final test. Same data and minibatch sequence for every arm.
    def draw(n, stream):
        g = torch.Generator().manual_seed(100003 * seed + 71 * stream + 5)
        x = torch.randn(n, 32, generator=g)
        if domain == "correlated":
            z = torch.randn(n, 4, generator=g)
            a = torch.randn(4, 32, generator=torch.Generator().manual_seed(882))
            x = 0.5 * x + z @ a / 2
            x = x * torch.linspace(0.4, 1.6, 32)
        return x

    w = torch.randn(16, 32, generator=torch.Generator().manual_seed(19 + seed)) * 0.15
    return w, draw(96, 1), draw(192, 2), draw(192, 3), draw(768, 4)


def qat_candidate(w, x, sel, state, cfg, steps, batch, eval_every, seed):
    warm = from_solver_state(state, group=16, config=cfg, scale_dtype=torch.float32)
    q = TernaryV2QATLinear(warm)
    opt = torch.optim.AdamW([q.latent], lr=cfg.lr, weight_decay=0.)
    best = q.export()
    score = local_loss(best, w, sel)
    best_step = 0
    rng = torch.Generator().manual_seed(seed)
    for k in range(steps):
        ids = torch.randint(len(x), (batch,), generator=rng)
        xx = x[ids]
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(q(xx), F.linear(xx, w))
        loss.backward()
        opt.param_groups[0]["lr"] = cosine_lr(k, max(1, steps - 1), cfg.lr, cfg.lr * .05)
        opt.step()
        if (k+1) % eval_every == 0 or k+1 == steps:
            dep = q.export()
            v = local_loss(dep, w, sel)
            if v < score:
                score, best_step, best = v, k+1, dep
    return best, {"best_mse": score, "best_step": best_step}


def run_case(seed, domain, steps):
    w, calib, train, select, test = make_case(seed, domain)
    state, _ = solve_group_state(w, gram(calib), group=16, C=11, **SOLVER)
    base = TernaryV2Config(momentum_dtype="none", residual_dtype="fp32", seed=seed)
    warm = from_solver_state(state, group=16, config=base, scale_dtype=torch.float32).export()
    warm_sel = local_loss(warm, w, select)
    batch, every = 32, 10
    chosen = {}
    for arm in ARMS:
        # Choose hyperparameters/checkpoints only from selection data.
        options = []
        for lr in RATES:
            cfg = TernaryV2Config(lr=lr, momentum=.9,
                momentum_dtype="none" if arm == "qat" else arm,
                residual_dtype="fp32", seed=seed)
            if arm == "qat":
                dep, m = qat_candidate(w, train, select, state, cfg,
                                       steps, batch, every, seed)
            else:
                dep, m = recover_linear(w, train, select, calib_x=calib,
                    initial_state=state, group=16, config=cfg, steps=steps,
                    batch=batch, eval_every=every, lr_end=lr*.05, seed=seed,
                    scale_dtype=torch.float32, solver_kwargs=SOLVER)
            assert m["best_mse"] <= warm_sel + 1e-6
            assert dep.deployment_bytes() == warm.deployment_bytes()
            options.append((m["best_mse"], lr, m["best_step"], dep))
        score, lr, step, dep = min(options, key=lambda v: v[0])
        chosen[arm] = (score, lr, step, dep)
    # Only now evaluate the untouched test split. Never reselect on it.
    wt = local_loss(warm, w, test)
    out = {"seed": seed, "domain": domain, "warm_selection_mse": warm_sel,
           "warm_test_mse": wt, "deployment_bytes": warm.deployment_bytes(),
           "arms": {}}
    for arm, (score, lr, step, dep) in chosen.items():
        t = local_loss(dep, w, test)
        assert math.isfinite(t)
        out["arms"][arm] = {"lr": lr, "step": step, "selection_mse": score,
                            "test_mse": t, "relative_to_warm": t/wt}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--output", default=None)
    args = p.parse_args()
    if args.seeds < 1 or args.steps < 1:
        p.error("positive seeds/steps required")
    torch.set_num_threads(1)
    rows = [run_case(seed, domain, args.steps)
            for domain in ("isotropic", "correlated") for seed in range(args.seeds)]
    summary = {}
    for arm in ARMS:
        ratios = [r["arms"][arm]["relative_to_warm"] for r in rows]
        paired = [r["arms"][arm]["test_mse"]/r["arms"]["none"]["test_mse"] for r in rows]
        summary[arm] = {
            "mean_test_ratio_to_warm": statistics.mean(ratios),
            "sd_test_ratio_to_warm": statistics.stdev(ratios) if len(ratios)>1 else 0.,
            "wins_vs_warm": sum(v < 1-1e-6 for v in ratios),
            "wins_vs_none": sum(v < 1-1e-6 for v in paired),
            "mean_test_ratio_to_none": statistics.mean(paired),
            "nonzero_selected_steps": sum(r["arms"][arm]["step"] > 0 for r in rows),
        }
    result = {"status": "synthetic_only", "torch": torch.__version__,
              "steps_per_candidate": args.steps, "seeds": args.seeds,
              "rates": RATES, "cases": rows, "summary": summary}
    text = json.dumps(result, indent=2)
    if args.output:
        from pathlib import Path
        with Path(args.output).open("x", encoding="utf8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
