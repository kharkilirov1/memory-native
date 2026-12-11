"""Optimize only stored FP16 scales against a frozen Qwen2.5-0.5B teacher."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from filelock import FileLock
import torch
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save
from memory_native.ternary_v2 import PackedTernaryLinear, cosine_lr
from memory_native.ternary_v2_kd import TernaryV2ScaleLinear, cache_teacher_batch, cached_kl
from ternary_v2_qwen_full_t4_gate import atomic_json, eval_model
from ternary_v2_qwen_subset_audit import evaluate_arm, load_pinned_pilot, replaced


def load_subset(path, model, provenance, device, *, allow_extended_selection=False):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        payload = torch.load(handle, map_location="cpu", weights_only=True)
    if payload.get("version") != 1:
        raise ValueError("unsupported packed subset version")
    source = payload["provenance"]
    if source["donor_sha256"] != provenance["donor_sha256"]:
        raise ValueError("packed subset belongs to a different donor")
    for name in ("selection", "test"):
        expected = source["corpus"]["window_hashes"][name]
        actual = provenance["corpus"]["window_hashes"][name]
        if name == "selection" and allow_extended_selection:
            actual = actual[:len(expected)]
        if expected != actual:
            raise ValueError(f"the {name} windows differ from the baseline")
    paths = {name for name, module in model.named_modules()
             if isinstance(module, torch.nn.Linear)
             and any(name.startswith(f"model.layers.{index}.") for index in payload["blocks"])}
    if not paths or paths != payload["layers"].keys():
        raise ValueError("packed subset does not cover the declared decoder blocks")
    layers = {}
    for name, state in payload["layers"].items():
        module = model.get_submodule(name)
        layer = PackedTernaryLinear.from_deployment_state(state, device=device)
        if (layer.in_features, layer.out_features) != (module.in_features, module.out_features):
            raise ValueError(f"packed shape mismatch for {name}")
        layers[name] = layer
    return layers, payload["blocks"], digest


def logits(model, ids):
    return model(input_ids=ids, use_cache=False).logits[:, :-1]


@torch.no_grad()
def teacher_fit_cache(model, windows, device):
    return [cache_teacher_batch(logits(model, ids.to(device)), k=64, temperature=1.0)
            for ids in windows]


@torch.no_grad()
def gain_snapshot(layers):
    return {name: module.log_gain.detach().cpu().clone() for name, module in layers.items()}


def execute_fit(model, baseline, splits, device, args, result, fit_identity):
    fit_cache = teacher_fit_cache(model, splits["fit"], device)
    _, selection_teacher = eval_model(model, splits["selection"], device)
    first = splits["selection"][0].to(device)
    with torch.no_grad(), replaced(model, baseline):
        original_logits = logits(model, first)
    model.requires_grad_(False)
    layers = {name: TernaryV2ScaleLinear(layer) for name, layer in baseline.items()}
    params = [module.log_gain for module in layers.values()]
    result["trainable_scales"] = sum(param.numel() for param in params)
    optimizer = torch.optim.Adam(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0, enabled=device.type == "cuda")
    rng = torch.Generator().manual_seed(args.seed)
    total_steps = args.epochs * len(fit_cache)
    resume = None
    if args.fit_checkpoint is not None and args.fit_checkpoint.exists():
        resume = torch.load(args.fit_checkpoint, map_location="cpu", weights_only=True)
        if resume["version"] != 1 or resume["identity"] != fit_identity:
            raise ValueError("fit checkpoint was created with different inputs or optimization settings")
        if not 1 <= resume["epoch"] <= args.epochs or not 0 <= resume["best_epoch"] <= resume["epoch"]:
            raise ValueError("fit checkpoint epoch is outside the declared schedule")
    with replaced(model, layers):
        with torch.no_grad():
            torch.testing.assert_close(logits(model, first), original_logits, rtol=0, atol=0)
        if resume is None:
            initial, _ = eval_model(model, splits["selection"], device, teacher=selection_teacher)
            best_nll = initial["nll"]
            completed_epoch = best_epoch = 0
            best_gains = gain_snapshot(layers)
            history = [{"epoch": 0, "selection_nll": best_nll, "selection_ppl": initial["ppl"]}]
        else:
            completed_epoch, best_epoch = resume["epoch"], resume["best_epoch"]
            best_nll, best_gains, history = resume["best_nll"], resume["best_gains"], resume["history"]
            with torch.no_grad():
                for name, layer in layers.items():
                    layer.log_gain.copy_(resume["gains"][name])
            optimizer.load_state_dict(resume["optimizer"])
            scaler.load_state_dict(resume["scaler"])
            rng.set_state(resume["rng"])
            print(f"Resumed scale recovery after epoch {completed_epoch}", flush=True)
        result["selection_history"] = history
        result["best_epoch"] = best_epoch
        step = completed_epoch * len(fit_cache)
        for epoch in range(completed_epoch + 1, args.epochs + 1):
            train_loss = 0.0
            skipped = 0
            for index in torch.randperm(len(fit_cache), generator=rng).tolist():
                ids = splits["fit"][index].to(device)
                rate = cosine_lr(step, total_steps - 1, args.lr, args.lr * 0.1)
                optimizer.param_groups[0]["lr"] = rate
                optimizer.zero_grad(set_to_none=True)
                predicted = logits(model, ids)
                loss = cached_kl(predicted, fit_cache[index])
                if args.ce_weight:
                    nll = F.cross_entropy(predicted.float().flatten(0, 1), ids[:, 1:].reshape(-1))
                    loss = loss + args.ce_weight * nll
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"nonfinite fitting loss at step {step}")
                train_loss += loss_value
                old_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                skipped += int(scaler.get_scale() < old_scale)
                with torch.no_grad():
                    for param in params:
                        param.clamp_(-args.max_log_gain, args.max_log_gain)
                step += 1
            stats, _ = eval_model(model, splits["selection"], device, teacher=selection_teacher)
            if stats["nll"] < best_nll:
                best_epoch, best_nll, best_gains = epoch, stats["nll"], gain_snapshot(layers)
            entry = {"epoch": epoch, "mean_fit_loss": train_loss / len(fit_cache), "skipped_steps": skipped,
                     "selection_nll": stats["nll"], "selection_ppl": stats["ppl"],
                     "selection_teacher_kl": stats["teacher_top64_tail_kl"]}
            history.append(entry)
            result["best_epoch"] = best_epoch
            if args.fit_checkpoint is not None:
                atomic_torch_save(args.fit_checkpoint, {
                    "version": 1, "identity": fit_identity, "epoch": epoch, "history": history,
                    "best_epoch": best_epoch, "best_nll": best_nll, "best_gains": best_gains,
                    "gains": gain_snapshot(layers), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "rng": rng.get_state(),
                })
            atomic_json(args.output, result)
            print(json.dumps(entry), flush=True)
        with torch.no_grad():
            for name, layer in layers.items():
                layer.log_gain.copy_(best_gains[name])
            fitted_logits = logits(model, first)
    recovered = {name: layer.export() for name, layer in layers.items()}
    with torch.no_grad(), replaced(model, recovered):
        torch.testing.assert_close(logits(model, first), fitted_logits, rtol=0, atol=0)
    return recovered


def verify_export(baseline, recovered):
    changed = 0
    for name, layer in recovered.items():
        before, after = baseline[name], layer
        if before.deployment_bytes() != after.deployment_bytes():
            raise AssertionError(f"deployment size changed for {name}")
        changed += int((before.scales != after.scales).sum())
        for key in ("packed", "perm", "salient_idx", "salient_val", "bias"):
            original = getattr(before, key)
            updated = getattr(after, key)
            if original is not None:
                torch.testing.assert_close(original, updated, rtol=0, atol=0)
            elif updated is not None:
                raise AssertionError(f"added {key} to {name}")
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-packed", type=Path)
    parser.add_argument("--fit-checkpoint", type=Path, help="Save optimizer state after each epoch and resume it")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fit-windows", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--ce-weight", type=float, default=0.15)
    parser.add_argument("--max-log-gain", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.fit_windows) < 1 or args.epochs * args.fit_windows < 2:
        parser.error("at least two optimization steps are required")
    if not 0 < args.lr < math.inf or not 0 <= args.ce_weight < math.inf or not 0 < args.max_log_gain < math.inf:
        parser.error("invalid optimization hyperparameters")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required for the FP16 Qwen pilot")
    if args.output.exists() or (args.save_packed is not None and
                               (args.save_packed.exists() or args.save_packed.resolve() == args.output.resolve())):
        parser.error("choose new output paths")
    if args.fit_checkpoint is not None and args.fit_checkpoint.resolve() in {
            path.resolve() for path in (args.baseline, args.output, args.save_packed) if path is not None}:
        parser.error("fit checkpoint needs its own path")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    model, splits, provenance = load_pinned_pilot(args, device, fit_windows=args.fit_windows)
    baseline, blocks, baseline_sha = load_subset(args.baseline, model, provenance, device)
    original_params = sum(p.numel() for p in model.parameters())
    original_bytes = sum(p.nbytes for p in model.parameters())
    out_args = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    result = {"status": "running", **provenance, "baseline_sha256": baseline_sha,
              "blocks": blocks, "args": out_args, "gpu": torch.cuda.get_device_name(device),
              "cuda_capability": list(torch.cuda.get_device_capability(device)), "torch": str(torch.__version__),
              "cuda": torch.version.cuda}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)
    atomic_json(args.output, result)
    fit_identity = {key: result[key] for key in ("baseline_sha256", "args", "corpus", "torch", "cuda",
                                                 "cuda_capability", "gpu", "transformers", "datasets")}
    fit_lock = nullcontext()
    if args.fit_checkpoint is not None:
        args.fit_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        fit_lock = FileLock(f"{args.fit_checkpoint}.lock", timeout=0)
    with fit_lock:
        recovered = execute_fit(model, baseline, splits, device, args, result, fit_identity)
    result["changed_fp16_scales"] = verify_export(baseline, recovered)
    donor, teacher = eval_model(model, splits["test"], device)
    baseline_metrics = evaluate_arm(model, baseline, splits, device, teacher, original_params, original_bytes)
    recovery_metrics = evaluate_arm(model, recovered, splits, device, teacher, original_params, original_bytes)
    if args.save_packed is not None:
        args.save_packed.parent.mkdir(parents=True, exist_ok=True)
        args.save_packed.touch(exist_ok=False)
        atomic_torch_save(args.save_packed, {"version": 1, "provenance": provenance, "blocks": blocks,
                                            "layers": {name: layer.deployment_state()
                                                       for name, layer in recovered.items()}})
    result.update(status="complete", donor_eval=donor, baseline_eval=baseline_metrics,
                  scale_recovery_eval=recovery_metrics, elapsed_seconds=perf_counter() - started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    atomic_json(args.output, result)
    print(json.dumps({key: result[key]["ppl"] for key in ("donor_eval", "baseline_eval", "scale_recovery_eval")}),
          flush=True)


if __name__ == "__main__":
    main()
