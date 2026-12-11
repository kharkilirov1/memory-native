"""Distill into existing ternary scales, RMSNorm weights and the tied FP16 embedding."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from memory_native.ternary_v2 import PackedTernaryLinear, cosine_lr
from memory_native.ternary_v2_kd import TernaryV2ScaleLinear, cached_kl
from ternary_v2_qwen_full_t4_gate import eval_model, token_windows
from ternary_v2_qwen_joint_qat import export_layers, stack_cache, verify_precision
from ternary_v2_qwen_scale_recovery import load_subset, logits, teacher_fit_cache
from ternary_v2_qwen_subset_audit import evaluate_arm, load_pinned_pilot, replaced


class NormGain(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.log_gain = nn.Parameter(torch.zeros_like(original.weight, dtype=torch.float32))

    def visible(self):
        return (self.original.weight.float() * self.log_gain.exp()).to(self.original.weight.dtype)

    def forward(self, hidden):
        return torch.func.functional_call(self.original, {"weight": self.visible()}, (hidden,))


class TiedFit(nn.Module):
    def __init__(self, model, rank, seed):
        super().__init__()
        self.model = model
        weight = model.get_input_embeddings().weight
        if weight is not model.get_output_embeddings().weight or weight.dtype != torch.float16:
            raise ValueError("expected one tied FP16 input/output embedding")
        rng = torch.Generator(device=weight.device).manual_seed(seed)
        self.left = nn.Parameter(torch.zeros(weight.shape[0], rank, device=weight.device))
        self.right = nn.Parameter(torch.randn(rank, weight.shape[1], device=weight.device, generator=rng) * 0.02)

    def visible(self):
        weight = self.model.get_input_embeddings().weight
        return weight + self.left.to(weight.dtype) @ self.right.to(weight.dtype)

    def forward(self, input_ids, use_cache=False):
        weight = self.visible()
        embedded = F.embedding(input_ids, weight)
        hidden = self.model.model(inputs_embeds=embedded, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=F.linear(hidden, weight))


@torch.no_grad()
def tail_state(adapter, norms):
    embedding = adapter.visible().cpu()
    return {"model.embed_tokens.weight": embedding, "lm_head.weight": embedding,
            **{f"{path}.weight": norm.visible().cpu() for path, norm in norms.items()}}


@contextmanager
def replaced_tail(model, tail):
    prior = {}
    with torch.no_grad():
        for name, value in tail.items():
            param = model.get_parameter(name)
            if param.shape != value.shape or param.dtype != value.dtype:
                raise ValueError(f"tail format changed for {name}")
            if id(param) not in prior:
                prior[id(param)] = param, param.detach().clone(), value
            elif not torch.equal(prior[id(param)][2], value):
                raise ValueError(f"inconsistent replacement for tied parameter {name}")
        for param, _, value in prior.values():
            param.copy_(value)
    try:
        yield
    finally:
        with torch.no_grad():
            for param, value, _ in prior.values():
                param.copy_(value)


def fit(model, baseline, splits, args, result, device):
    print(f"Caching teacher targets for {len(splits['fit'])} windows", flush=True)
    caches = teacher_fit_cache(model, splits["fit"], device)
    _, selection_teacher = eval_model(model, splits["selection"], device)
    probe = splits["selection"][0].to(device)
    with torch.no_grad(), replaced(model, baseline):
        original_logits = logits(model, probe)

    model.requires_grad_(False)
    scales = {name: TernaryV2ScaleLinear(layer) for name, layer in baseline.items()}
    norms = {name: NormGain(layer) for name, layer in model.named_modules()
             if type(layer).__name__ == "Qwen2RMSNorm"}
    if len(norms) != 49 or len(scales) != 168:
        raise ValueError("requires the pinned Qwen model with all 168 decoder linears")
    adapter = TiedFit(model, args.rank, args.seed)
    gains = [module.log_gain for module in (*scales.values(), *norms.values())]
    params = [adapter.left, adapter.right, *gains]
    rates = (0.002, 0.0008, 0.0025)
    opt = torch.optim.Adam([{"params": [adapter.left]}, {"params": [adapter.right]}, {"params": gains}])
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    rng = torch.Generator().manual_seed(args.seed)
    recent = {"loss_sum": 0.0, "skipped": 0}
    batches = []
    best_path = args.output_dir / "best.pt"
    with replaced(model, {**scales, **norms}):
        with torch.no_grad():
            torch.testing.assert_close(logits(adapter, probe), original_logits, rtol=0, atol=0)
        initial, _ = eval_model(adapter, splits["selection"], device, teacher=selection_teacher)
        best, best_step = initial["nll"], 0
        history = [{"step": 0, "selection_ppl": initial["ppl"], "selection_nll": best}]
        atomic_torch_save(best_path, {"layers": export_layers(scales), "tail": tail_state(adapter, norms)})
        for step in range(1, args.steps + 1):
            if not batches:
                batches = list(reversed(torch.randperm(len(caches), generator=rng).split(args.batch_size)))
            indices = batches.pop().tolist()
            ids = torch.cat([splits["fit"][index] for index in indices]).to(device)
            cache = stack_cache([caches[index] for index in indices])
            rate = cosine_lr(step - 1, max(1, args.steps - 1), 1.0, 0.1)
            for group, base in zip(opt.param_groups, rates, strict=True):
                group["lr"] = rate * base
            opt.zero_grad(set_to_none=True)
            predicted = logits(adapter, ids)
            kd = cached_kl(predicted, cache)
            ce = F.cross_entropy(predicted.float().flatten(0, 1), ids[:, 1:].reshape(-1))
            loss = kd + 0.15 * ce
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"nonfinite tail loss at step {step}")
            recent["loss_sum"] += value
            old = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
            scaler.step(opt)
            scaler.update()
            recent["skipped"] += int(scaler.get_scale() < old)
            with torch.no_grad():
                torch._foreach_clamp_min_(gains, -0.5)
                torch._foreach_clamp_max_(gains, 0.5)
            if step % args.eval_every == 0 or step == args.steps:
                stats, _ = eval_model(adapter, splits["selection"], device, teacher=selection_teacher)
                entry = {"step": step, "selection_nll": stats["nll"], "selection_ppl": stats["ppl"],
                         "selection_teacher_kl": stats["teacher_top64_tail_kl"], "skipped_steps": recent["skipped"],
                         "mean_fit_loss": recent["loss_sum"] / (step - history[-1]["step"])}
                history.append(entry)
                recent = {"loss_sum": 0.0, "skipped": 0}
                if stats["nll"] < best:
                    best, best_step = stats["nll"], step
                    atomic_torch_save(best_path, {"layers": export_layers(scales), "tail": tail_state(adapter, norms)})
                result.update(best_step=best_step, selection_history=history)
                atomic_write_json(args.output_dir / "report.json", result)
                print(json.dumps(entry), flush=True)
    return torch.load(best_path, map_location="cpu", weights_only=True)


def score(model, baseline, recovered, tail, windows, device, params, size):
    donor, teacher = eval_model(model, windows, device)
    before = evaluate_arm(model, baseline, {"test": windows}, device, teacher, params, size)
    with replaced_tail(model, tail):
        after = evaluate_arm(model, recovered, {"test": windows}, device, teacher, params, size)
    return {"donor_eval": donor, "baseline_eval": before, "tail_eval": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fit-windows", type=int, default=768)
    parser.add_argument("--steps", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=64)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if min(args.fit_windows, args.steps, args.batch_size, args.eval_every, args.rank) < 1:
        parser.error("window, batch, step, evaluation and rank values must be positive")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    model, splits, provenance = load_pinned_pilot(args, device, fit_windows=args.fit_windows, select_windows=32)
    baseline, blocks, digest = load_subset(args.baseline, model, provenance, device, allow_extended_selection=True)
    size = sum(param.nbytes for param in model.parameters())
    params = sum(param.numel() for param in model.parameters())
    result = {**provenance, "status": "training", "blocks": blocks, "baseline_sha256": digest,
              "settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
              "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__)}
    atomic_write_json(args.output_dir / "report.json", result)
    saved = fit(model, baseline, splits, args, result, device)
    recovered = {name: PackedTernaryLinear.from_deployment_state(state, device=device)
                 for name, state in saved["layers"].items()}
    changes = verify_precision(baseline, recovered)
    if changes["trits"]:
        raise AssertionError("tail tuning changed the frozen trits")
    with replaced(model, recovered):
        expected = {name for name in model.state_dict()
                    if not any(name.startswith(f"{path}.") for path in recovered)}
    if expected != saved["tail"].keys():
        raise ValueError("folded checkpoint does not cover all original FP16 parameters")
    result.update(score(model, baseline, recovered, saved["tail"], splits["test"], device, params, size))

    from datasets import load_dataset
    from transformers import AutoTokenizer
    parquet = args.corpus_dir / "test.parquet"
    test = load_dataset("parquet", data_files={"test": str(parquet)}, split="test")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    extra = token_windows(test, tokenizer, 0, len(test), count=32, seq=128)
    hashes = [hashlib.sha256(row.numpy().astype("<u4").tobytes()).hexdigest() for row in extra]
    seen = {value for group in provenance["corpus"]["window_hashes"].values() for value in group}
    if seen.intersection(hashes) or len(set(hashes)) != len(hashes):
        raise ValueError("secondary test overlaps an earlier partition")
    result["official_test"] = {"parquet": file_fingerprint(parquet), "window_hashes": hashes,
                               **score(model, baseline, recovered, saved["tail"], extra, device, params, size)}
    target = args.output_dir / "recovered.pt"
    atomic_torch_save(target, {"version": 1, "provenance": provenance, "blocks": blocks, **saved})
    result.update(status="complete", changed=changes, checkpoint=file_fingerprint(target),
                  elapsed_seconds=perf_counter() - started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
    atomic_write_json(args.output_dir / "report.json", result)
    print(json.dumps({key: result[key]["ppl"] for key in ("donor_eval", "baseline_eval", "tail_eval")}), flush=True)


if __name__ == "__main__":
    main()
