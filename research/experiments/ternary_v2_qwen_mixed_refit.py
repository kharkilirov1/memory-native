"""Refit a byte-bounded mixed decoder using both its FP16 matrices and ternary scales."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from memory_native.ternary_v2 import PackedTernaryLinear, cosine_lr
from memory_native.ternary_v2_kd import TernaryV2ScaleLinear, cached_kl
from ternary_v2_qwen_budget_reallocation import load_bounded_mixed_deployment
from ternary_v2_qwen_full_t4_gate import eval_model, token_windows
from ternary_v2_qwen_joint_qat import export_layers, stack_cache, verify_precision
from ternary_v2_qwen_scale_recovery import logits, teacher_fit_cache
from ternary_v2_qwen_subset_audit import load_pinned_pilot, replaced
from ternary_v2_qwen_tied_tail import NormGain, replaced_tail


class FP16FitLinear(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.master = nn.Parameter(original.weight.detach().float())

    def visible(self):
        return self.master.half()

    def forward(self, x):
        return F.linear(x, self.visible(), self.original.bias)


def payload_bytes(payload):
    tensors = list(payload["tail"].values())
    tensors.extend(t for state in payload["layers"].values() for t in state["tensors"].values())
    tensors.extend(payload["tied_embedding"][name] for name in ("codes", "scales"))
    return sum(tensor.nbytes for tensor in tensors)


@torch.no_grad()
def snapshot(payload, packed, linear, norms):
    tail = {**payload["tail"], **{f"{path}.weight": layer.visible().cpu() for path, layer in linear.items()},
            **{f"{path}.weight": layer.visible().cpu() for path, layer in norms.items()}}
    return {**payload, "layers": export_layers(packed), "tail": tail}


def fit(model, payload, splits, caches, selection_teacher, args, result, device):
    model.requires_grad_(False)
    packed_base = {name: layer for name, layer in model.named_modules() if isinstance(layer, PackedTernaryLinear)}
    packed = {name: TernaryV2ScaleLinear(layer) for name, layer in packed_base.items()}
    dense = {name: FP16FitLinear(layer) for name, layer in model.named_modules()
             if name.startswith("model.layers.") and isinstance(layer, nn.Linear)}
    norms = {name: NormGain(layer) for name, layer in model.named_modules() if type(layer).__name__ == "Qwen2RMSNorm"}
    if len(packed) + len(dense) != 168 or not dense or len(norms) != 49:
        raise ValueError("the mixed checkpoint must cover all 168 Qwen decoder projections")
    probe = splits["selection"][0].to(device)
    with torch.no_grad():
        warm_logits = logits(model, probe)
    masters = [layer.master for layer in dense.values()]
    gains = [layer.log_gain for layer in (*packed.values(), *norms.values())]
    opt = torch.optim.Adam([{"params": masters}, {"params": gains}], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    rng = torch.Generator().manual_seed(379)
    best_path = args.output_dir / "best.pt"
    atomic_torch_save(best_path, payload)
    history = result["selection_history"]
    best = history[0]["selection_nll"]
    task_loss, skipped = 0.0, 0
    batches = []
    with replaced(model, {**packed, **dense, **norms}):
        with torch.no_grad():
            torch.testing.assert_close(logits(model, probe), warm_logits, rtol=0, atol=0)
        for step in range(1, args.steps + 1):
            if not batches:
                batches = list(reversed(torch.randperm(len(caches), generator=rng).split(2)))
            indices = batches.pop().tolist()
            ids = torch.cat([splits["fit"][index] for index in indices]).to(device)
            cache = stack_cache([caches[index] for index in indices])
            rate = cosine_lr(step - 1, max(1, args.steps - 1), 1.0, 0.15)
            opt.param_groups[0]["lr"] = 0.0001 * rate
            opt.param_groups[1]["lr"] = 0.0025 * rate
            opt.zero_grad(set_to_none=True)
            predicted = logits(model, ids)
            kd = cached_kl(predicted, cache)
            nll = F.cross_entropy(predicted.float().flatten(0, 1), ids[:, 1:].reshape(-1))
            loss = kd + 0.15 * nll
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"nonfinite mixed-refit loss at step {step}")
            task_loss += value
            old = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(masters + gains, 1.0, foreach=True)
            scaler.step(opt)
            scaler.update()
            skipped += int(scaler.get_scale() < old)
            with torch.no_grad():
                torch._foreach_clamp_min_(gains, -0.4)
                torch._foreach_clamp_max_(gains, 0.4)
            if step % 48 == 0 or step == args.steps:
                metrics, _ = eval_model(model, splits["selection"], device, teacher=selection_teacher)
                entry = {"step": step, "selection_ppl": metrics["ppl"], "selection_nll": metrics["nll"],
                         "fit_loss": task_loss / (step - history[-1]["step"]), "skipped_steps": skipped}
                history.append(entry)
                task_loss, skipped = 0.0, 0
                if metrics["nll"] < best:
                    best = metrics["nll"]
                    result["best_step"] = step
                    atomic_torch_save(best_path, snapshot(payload, packed, dense, norms))
                atomic_write_json(args.output_dir / "report.json", result)
                print(json.dumps(entry), flush=True)
    return torch.load(best_path, map_location="cpu", weights_only=True), packed_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "corpus-dir", "baseline", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit-windows", type=int, default=768)
    parser.add_argument("--steps", type=int, default=432)
    args = parser.parse_args()
    if args.fit_windows < 1 or args.steps < 1:
        parser.error("fit windows and steps must be positive")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()

    model, splits, provenance = load_pinned_pilot(args, device, fit_windows=args.fit_windows, select_windows=32)
    payload = torch.load(args.baseline, map_location="cpu", weights_only=True)
    for split in ("selection", "test"):
        if payload["provenance"]["corpus"]["window_hashes"][split] != provenance["corpus"]["window_hashes"][split]:
            raise ValueError(f"unexpected {split} split for mixed model")
    if payload["blocks"] != list(range(24)) or payload["provenance"]["donor_sha256"] != provenance["donor_sha256"]:
        raise ValueError("unexpected donor or decoder coverage")

    from datasets import load_dataset
    from transformers import AutoTokenizer
    parquet = args.corpus_dir / "test.parquet"
    test = load_dataset("parquet", data_files={"test": str(parquet)}, split="test")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    official = token_windows(test, tokenizer, 0, len(test), count=32, seq=128)
    hashes = [hashlib.sha256(window.numpy().astype("<u4").tobytes()).hexdigest() for window in official]
    seen = {digest for group in provenance["corpus"]["window_hashes"].values() for digest in group}
    if len(set(hashes)) != len(hashes) or seen.intersection(hashes):
        raise ValueError("official test windows overlap an earlier partition")

    donor_primary, teacher_primary = eval_model(model, splits["test"], device)
    donor_official, teacher_official = eval_model(model, official, device)
    _, selection_teacher = eval_model(model, splits["selection"], device)
    print(f"Caching teacher targets for {len(splits['fit'])} windows", flush=True)
    cache = teacher_fit_cache(model, splits["fit"], device)
    model = load_bounded_mixed_deployment(model, payload).to(device).eval()
    before, _ = eval_model(model, splits["test"], device, teacher=teacher_primary)
    before_official, _ = eval_model(model, official, device, teacher=teacher_official)
    selection, _ = eval_model(model, splits["selection"], device, teacher=selection_teacher)
    size = payload_bytes(payload)
    result = {**provenance, "status": "training", "baseline_sha256": file_fingerprint(args.baseline)["sha256"],
              "donor_eval": donor_primary, "baseline_eval": before, "model_bytes": size,
              "selection_history": [{"step": 0, "selection_ppl": selection["ppl"], "selection_nll": selection["nll"]}],
              "best_step": 0, "official_test": {"donor_eval": donor_official, "baseline_eval": before_official,
                                                 "parquet": file_fingerprint(parquet), "window_hashes": hashes},
              "gpu": torch.cuda.get_device_name(device)}
    atomic_write_json(args.output_dir / "report.json", result)
    recovered, baseline_layers = fit(model, payload, splits, cache, selection_teacher, args, result, device)
    recovered_layers = {name: PackedTernaryLinear.from_deployment_state(layer, device=device)
                        for name, layer in recovered["layers"].items()}
    changed = verify_precision(baseline_layers, recovered_layers)
    if changed["trits"] or payload_bytes(recovered) != size:
        raise ValueError("mixed refit changed the storage budget or the frozen ternary codes")
    with replaced(model, recovered_layers), replaced_tail(model, recovered["tail"]):
        result["refit_eval"], _ = eval_model(model, splits["test"], device, teacher=teacher_primary)
        result["official_test"]["refit_eval"], _ = eval_model(model, official, device, teacher=teacher_official)
    output = args.output_dir / "recovered.pt"
    recovered["provenance"] = provenance
    atomic_torch_save(output, recovered)
    result.update(status="complete", changed=changed, checkpoint=file_fingerprint(output),
                  elapsed_seconds=perf_counter() - started, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
    atomic_write_json(args.output_dir / "report.json", result)
    print(json.dumps({key: result[key]["ppl"] for key in ("donor_eval", "baseline_eval", "refit_eval")}), flush=True)


if __name__ == "__main__":
    main()
