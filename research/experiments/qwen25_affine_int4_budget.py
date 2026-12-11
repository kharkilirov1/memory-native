"""Fit all Qwen decoder projections in INT4 within the previous full-model byte budget."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from ternary_v2_qwen_budget_reallocation import embedding_tail, pack_embedding
from ternary_v2_qwen_full_t4_gate import eval_model, shared_groups, token_windows
from ternary_v2_qwen_subset_audit import load_pinned_pilot, replaced
from ternary_v2_qwen_tied_tail import replaced_tail


GROUP = 32
BYTE_CAP = 350782208


class AffineInt4Linear(nn.Module):
    """Reference INT4 inference with one FP16 scale and UINT8 zero point per group."""

    def __init__(self, state, group=GROUP):
        super().__init__()
        codes, scales, zeros = (state[name] for name in ("codes", "scales", "zeros"))
        if scales.shape != zeros.shape or codes.ndim != 2 or scales.ndim != 2:
            raise ValueError("invalid INT4 payload geometry")
        if codes.shape[0] != scales.shape[0] or codes.shape[1] * 2 != scales.shape[1] * group:
            raise ValueError("INT4 field sizes do not agree with the group width")
        if codes.dtype != torch.uint8 or scales.dtype != torch.float16 or zeros.dtype != torch.uint8:
            raise ValueError("invalid INT4 tensor dtypes")
        self.group = group
        for name, tensor in state.items():
            self.register_buffer(name, tensor)

    def visible(self):
        codes = torch.stack((self.codes & 15, self.codes >> 4), dim=-1)
        codes = codes.reshape(*self.scales.shape, self.group).to(torch.int16)
        weights = (codes - self.zeros[..., None]).to(torch.float16) * self.scales[..., None]
        return weights.flatten(1)

    def forward(self, x):
        return F.linear(x, self.visible().to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)


def pack_affine_int4(weight, importance, *, bias=None, group=GROUP):
    weight = weight.detach().float()
    if weight.shape[1] % group or group % 2 or importance.shape != (weight.shape[1],):
        raise ValueError("INT4 fitter needs a complete even group and one importance per input")
    weight = weight.reshape(weight.shape[0], -1, group)
    importance = (importance / importance.mean().clamp_min(1e-8)).reshape(1, -1, group)
    lo, hi = weight.amin(-1).clamp_max(0), weight.amax(-1).clamp_min(0)
    best = torch.full_like(lo, torch.inf)
    chosen_scale = torch.zeros_like(lo, dtype=torch.float16)
    chosen_zero = torch.zeros_like(lo, dtype=torch.uint8)
    chosen_codes = torch.zeros_like(weight, dtype=torch.uint8)
    for fraction in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        scale = ((hi - lo) * fraction / 15).clamp_min(2.0 ** -24).half()
        zero = (-lo * fraction / scale.float()).round().clamp_(0, 15).to(torch.uint8)
        codes = (weight / scale.float()[..., None] + zero[..., None]).round().clamp_(0, 15).to(torch.uint8)
        visible = (codes.to(torch.int16) - zero[..., None]).half() * scale[..., None]
        error = ((weight - visible.float()).square() * importance).sum(-1)
        keep = error < best
        best = torch.where(keep, error, best)
        chosen_scale = torch.where(keep, scale, chosen_scale)
        chosen_zero = torch.where(keep, zero, chosen_zero)
        chosen_codes = torch.where(keep[..., None], codes, chosen_codes)
    if not bool((chosen_scale > 0).all()):
        raise FloatingPointError("no finite INT4 candidate for one or more groups")
    flat = chosen_codes.flatten(1)
    codes = (flat[:, ::2] | (flat[:, 1::2] << 4)).contiguous()
    return {"codes": codes.cpu(), "scales": chosen_scale.cpu(), "zeros": chosen_zero.cpu(),
            "bias": None if bias is None else bias.detach().cpu().clone()}


def pack_linear(linear, importance, group=GROUP):
    return pack_affine_int4(linear.weight, importance, bias=linear.bias, group=group)


def collect_importance(model, paths, windows, device):
    owners = shared_groups(paths)
    values = {}
    with ExitStack() as hooks:
        for path in dict.fromkeys(owners.values()):
            layer = model.get_submodule(path)
            values[path] = torch.zeros(layer.in_features, device=device, dtype=torch.float32)

            def collect(module, args, key=path):
                values[key].add_(args[0].reshape(-1, module.in_features).float().square().sum(0))

            hooks.enter_context(layer.register_forward_pre_hook(collect))
        for window in windows:
            model.model(input_ids=window.to(device), use_cache=False)
    return {path: values[owner] for path, owner in owners.items()}


def load_affine_int4_deployment(model, payload):
    """Restore one INT8 tied embedding and all stored INT4 decoder projections."""
    if payload["format"] != "qwen-affine-int4-int8-v1":
        raise ValueError("unknown Qwen INT4 checkpoint format")
    embed = model.get_input_embeddings().weight
    if embed is not model.get_output_embeddings().weight:
        raise ValueError("expected a tied Qwen2.5 input/output embedding")
    for path, state in payload["layers"].items():
        parent, _, attr = path.rpartition(".")
        original = model.get_submodule(path)
        layer = AffineInt4Linear(state, payload["group"])
        if not isinstance(original, nn.Linear) or original.weight.shape != (layer.codes.shape[0], layer.codes.shape[1]*2):
            raise ValueError(f"incompatible decoder layer {path}")
        setattr(model.get_submodule(parent), attr, layer)
    tail = {**payload["tail"], **embedding_tail(payload["tied_embedding"], "cpu")}
    missing, unexpected = model.load_state_dict(tail, strict=False)
    expected = {name for name in model.state_dict()
                if any(name.startswith(f"{path}.") for path in payload["layers"])}
    if set(missing) != expected or unexpected:
        raise ValueError(f"unexpected INT4 checkpoint coverage: {set(missing)-expected}, {unexpected}")
    return model


def score(model, quantized, embed, windows, device):
    donor, teacher = eval_model(model, windows, device)
    with replaced(model, quantized), replaced_tail(model, embed):
        student, _ = eval_model(model, windows, device, teacher=teacher)
    return {"donor_eval": donor, "int4_eval": student}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "corpus-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    model, splits, provenance = load_pinned_pilot(args, device)
    paths = [path for path, layer in model.named_modules()
             if path.startswith("model.layers.") and isinstance(layer, nn.Linear)]
    if len(paths) != 168:
        raise ValueError("expected all 168 decoder matrices")
    params = sum(p.numel() for p in model.parameters())
    decoder_weights = sum(model.get_submodule(path).weight.numel() for path in paths)
    importance = collect_importance(model, paths, splits["fit"], device)
    print("Collected decoder calibration statistics", flush=True)
    states = {path: pack_linear(model.get_submodule(path), importance[path]) for path in paths}
    quantized = {path: AffineInt4Linear(state).to(device) for path, state in states.items()}
    embedding = pack_embedding(model.get_input_embeddings().weight, 8)
    embed = embedding_tail(embedding, device)
    with replaced(model, quantized):
        tail = {name: tensor.cpu().clone() for name, tensor in model.state_dict().items()
                if name not in ("model.embed_tokens.weight", "lm_head.weight")
                and not any(name.startswith(f"{path}.") for path in quantized)}
    decoder_bytes = sum(t.nbytes for state in states.values() for t in state.values() if t is not None)
    model_bytes = decoder_bytes + sum(t.nbytes for t in tail.values())
    model_bytes += embedding["codes"].nbytes + embedding["scales"].nbytes
    if model_bytes > BYTE_CAP:
        raise ValueError("model exceeds the previous packed tensor budget")

    metrics = score(model, quantized, embed, splits["test"], device)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    parquet = args.corpus_dir / "test.parquet"
    test = load_dataset("parquet", data_files={"test": str(parquet)}, split="test")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    official = token_windows(test, tokenizer, 0, len(test), count=32, seq=128)
    hashes = [hashlib.sha256(row.numpy().astype("<u4").tobytes()).hexdigest() for row in official]
    seen = {value for group in provenance["corpus"]["window_hashes"].values() for value in group}
    if len(set(hashes)) != len(hashes) or seen.intersection(hashes):
        raise ValueError("official test windows overlap an earlier split")
    independent = score(model, quantized, embed, official, device)
    target = args.output_dir / "recovered.pt"
    atomic_torch_save(target, {"format": "qwen-affine-int4-int8-v1", "group": GROUP,
                               "layers": states, "tail": tail, "tied_embedding": embedding,
                               "provenance": provenance})
    report = {**provenance, **metrics, "status": "complete", "decoder_matrices": len(states),
              "official_test": {**independent, "parquet": file_fingerprint(parquet), "windows": hashes},
              "model_byte_cap": BYTE_CAP, "model_bytes": model_bytes, "decoder_bytes": decoder_bytes,
              "decoder_bpw": 8 * decoder_bytes / decoder_weights, "model_bpw": 8 * model_bytes / params,
              "checkpoint": file_fingerprint(target), "gpu": torch.cuda.get_device_name(device),
              "elapsed_seconds": perf_counter() - started,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)}
    atomic_write_json(args.output_dir / "report.json", report)
    print(json.dumps({key: report[key]["ppl"] for key in ("donor_eval", "int4_eval")}), flush=True)


if __name__ == "__main__":
    main()
