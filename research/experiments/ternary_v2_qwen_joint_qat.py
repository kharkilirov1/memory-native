"""Joint trit and scale distillation from a strict packed Qwen2.5-0.5B checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from memory_native.ternary_v2 import PackedTernaryLinear, cosine_lr, unpack_ternary
from memory_native.ternary_v2_kd import TernaryV2JointQATLinear, cached_kl
from ternary_v2_qwen_full_t4_gate import eval_model, token_windows
from ternary_v2_qwen_scale_recovery import load_subset, logits, teacher_fit_cache
from ternary_v2_qwen_subset_audit import evaluate_arm, load_pinned_pilot, replaced


def stack_cache(caches):
    return {**caches[0], **{name: torch.cat([item[name] for item in caches])
                             for name in ("indices", "logp", "tail")}}


@torch.no_grad()
def export_layers(layers):
    return {name: layer.export().deployment_state() for name, layer in layers.items()}


def fit(model, baseline, splits, args, device, result):
    print(f"Caching teacher predictions for {len(splits['fit'])} training windows", flush=True)
    caches = teacher_fit_cache(model, splits["fit"], device)
    _, selection_teacher = eval_model(model, splits["selection"], device)
    probe = splits["selection"][0].to(device)
    with torch.no_grad(), replaced(model, baseline):
        warm_logits = logits(model, probe)
        warm, _ = eval_model(model, splits["selection"], device, teacher=selection_teacher)

    model.requires_grad_(False)
    layers = {name: TernaryV2JointQATLinear(layer, model.get_submodule(name).weight)
              for name, layer in baseline.items()}
    trits, scales = [layer.latent for layer in layers.values()], [layer.log_gain for layer in layers.values()]
    optimizer = torch.optim.Adam([{"params": trits, "lr": args.trit_lr},
                                   {"params": scales, "lr": args.scale_lr}], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    rng = torch.Generator().manual_seed(args.seed)
    best_nll = warm["nll"]
    result["best_step"] = 0
    history = [{"step": 0, "selection_ppl": warm["ppl"], "selection_nll": warm["nll"]}]
    result["selection_history"] = history
    best_path = args.output_dir / "best.pt"
    atomic_torch_save(best_path, {name: layer.deployment_state() for name, layer in baseline.items()})
    mean_loss = 0.0
    skipped = 0
    order = []
    with replaced(model, layers):
        with torch.no_grad():
            torch.testing.assert_close(logits(model, probe), warm_logits, rtol=0, atol=0)
        for step in range(args.steps):
            if not order:
                order = torch.randperm(len(caches), generator=rng).split(args.batch_size)
                order = list(reversed(order))
            indices = order.pop().tolist()
            batch = torch.cat([splits["fit"][index] for index in indices]).to(device)
            cache = stack_cache([caches[index] for index in indices])
            rate = cosine_lr(step, max(1, args.steps - 1), 1.0, 0.15)
            for group, lr in zip(optimizer.param_groups, (args.trit_lr, args.scale_lr), strict=True):
                group["lr"] = lr * rate
            optimizer.zero_grad(set_to_none=True)
            predicted = logits(model, batch)
            kd_loss = cached_kl(predicted, cache)
            nll = F.cross_entropy(predicted.float().flatten(0, 1), batch[:, 1:].reshape(-1))
            loss = kd_loss + 0.15 * nll
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"nonfinite loss at QAT step {step + 1}")
            mean_loss += value
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trits + scales, 1.0, foreach=True)
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < old_scale)
            with torch.no_grad():
                torch._foreach_clamp_min_(trits, -1.45)
                torch._foreach_clamp_max_(trits, 1.45)
                torch._foreach_clamp_min_(scales, -0.5)
                torch._foreach_clamp_max_(scales, 0.5)
            if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
                stats, _ = eval_model(model, splits["selection"], device, teacher=selection_teacher)
                completed = step + 1
                entry = {"step": completed, "selection_ppl": stats["ppl"], "selection_nll": stats["nll"],
                         "selection_teacher_kl": stats["teacher_top64_tail_kl"], "skipped_steps": skipped,
                         "mean_fit_loss": mean_loss / (completed - history[-1]["step"])}
                history.append(entry)
                mean_loss = 0.0
                skipped = 0
                if stats["nll"] < best_nll:
                    best_nll = stats["nll"]
                    result["best_step"] = completed
                    atomic_torch_save(best_path, export_layers(layers))
                atomic_write_json(args.output_dir / "report.json", result)
                print(json.dumps(entry), flush=True)
    return torch.load(best_path, map_location="cpu", weights_only=True)


def verify_precision(baseline, recovered):
    changed = {"trits": 0, "scales": 0}
    for name, before in baseline.items():
        after = recovered[name]
        if before.deployment_bytes() != after.deployment_bytes():
            raise ValueError(f"packed budget changed for {name}")
        for key in ("perm", "salient_idx", "salient_val", "bias"):
            a, b = getattr(before, key), getattr(after, key)
            if a is None and b is None:
                continue
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        a = unpack_ternary(before.packed, before.in_features)
        b = unpack_ternary(after.packed, after.in_features)
        changed["trits"] += int((a != b).sum())
        changed["scales"] += int((before.scales != after.scales).sum())
    return changed


def score_split(model, baseline, recovered, windows, device, params, size):
    donor, teacher = eval_model(model, windows, device)
    split = {"test": windows}
    before = evaluate_arm(model, baseline, split, device, teacher, params, size)
    after = evaluate_arm(model, recovered, split, device, teacher, params, size)
    return {"donor_eval": donor, "baseline_eval": before, "joint_qat_eval": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-windows", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=64)
    parser.add_argument("--trit-lr", type=float, default=0.01)
    parser.add_argument("--scale-lr", type=float, default=0.0025)
    parser.add_argument("--seed", type=int, default=117)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.fit_windows, args.steps, args.batch_size, args.eval_every) < 1:
        parser.error("window, batch, step and evaluation counts must be positive")
    if not all(0 < lr < math.inf for lr in (args.trit_lr, args.scale_lr)):
        parser.error("learning rates must be finite and positive")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required for the full joint QAT run")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    model, splits, provenance = load_pinned_pilot(args, device, fit_windows=args.fit_windows)
    baseline, blocks, digest = load_subset(args.baseline, model, provenance, device)
    params = sum(param.numel() for param in model.parameters())
    size = sum(param.nbytes for param in model.parameters())
    result = {**provenance, "status": "training", "blocks": blocks, "baseline_sha256": digest,
              "settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
              "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__), "cuda": torch.version.cuda}
    atomic_write_json(args.output_dir / "report.json", result)
    states = fit(model, baseline, splits, args, device, result)
    recovered = {name: PackedTernaryLinear.from_deployment_state(state, device=device)
                 for name, state in states.items()}
    changed = verify_precision(baseline, recovered)
    result.update(score_split(model, baseline, recovered, splits["test"], device, params, size))

    from datasets import load_dataset
    from transformers import AutoTokenizer
    parquet = args.corpus_dir / "test.parquet"
    test = load_dataset("parquet", data_files={"test": str(parquet)}, split="test")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    extra = token_windows(test, tokenizer, 0, len(test), count=32, seq=128)
    result["official_test"] = {"parquet": file_fingerprint(parquet),
                               **score_split(model, baseline, recovered, extra, device, params, size)}
    target = args.output_dir / "recovered.pt"
    atomic_torch_save(target, {"version": 1, "provenance": provenance, "blocks": blocks, "layers": states})
    result.update(status="complete", changed=changed, checkpoint=file_fingerprint(target),
                  elapsed_seconds=perf_counter() - started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
    atomic_write_json(args.output_dir / "report.json", result)
    print(json.dumps({key: result[key]["ppl"] for key in ("donor_eval", "baseline_eval", "joint_qat_eval")}),
          flush=True)


if __name__ == "__main__":
    main()
