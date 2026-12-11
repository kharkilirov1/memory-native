"""Trade tied-embedding bytes for sensitive FP16 decoder projections at a fixed model budget."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from memory_native.ternary_v2_kd import load_deployment
from ternary_v2_qwen_full_t4_gate import eval_model, token_windows
from ternary_v2_qwen_scale_recovery import load_subset, logits
from ternary_v2_qwen_subset_audit import evaluate_arm, load_pinned_pilot, replaced
from ternary_v2_qwen_tied_tail import replaced_tail


def pack_embedding(weight, bits):
    if weight.ndim != 2 or weight.shape[1] % 64 or bits not in (4, 8):
        raise ValueError("expected an embedding width divisible by 64 and a 4- or 8-bit format")
    group = weight.shape[1] if bits == 8 else 64
    limit = (1 << (bits - 1)) - 1
    rows = weight.float().reshape(weight.shape[0], -1, group)
    scales = (rows.abs().amax(dim=-1) / limit).clamp_min(2.0 ** -24).half()
    codes = (rows / scales.float().unsqueeze(-1)).round().clamp_(-limit, limit).to(torch.int8)
    codes = codes.flatten(1)
    if bits == 4:
        unsigned = (codes + 8).to(torch.uint8)
        codes = (unsigned[:, ::2] | (unsigned[:, 1::2] << 4)).contiguous()
    return {"bits": bits, "group": group, "codes": codes.cpu(), "scales": scales.cpu()}


def unpack_embedding(state, device="cpu"):
    codes, scales = state["codes"].to(device), state["scales"].to(device)
    if state["bits"] == 4:
        codes = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(1).to(torch.int8) - 8
    return (codes.reshape(*scales.shape, state["group"]).float() * scales.float().unsqueeze(-1)).half().flatten(1)


def embedding_tail(state, device):
    tied = unpack_embedding(state, device)
    return {"model.embed_tokens.weight": tied, "lm_head.weight": tied}


def load_bounded_mixed_deployment(model, payload):
    """Restore mixed decoder weights and materialize one shared tied embedding."""
    tail = {**payload["tail"], **embedding_tail(payload["tied_embedding"], "cpu")}
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("load on the pinned tied Qwen2.5 donor")
    return load_deployment(model, {**payload, "tail": tail})


def nll_for(model, modules, windows, device):
    loss = 0.0
    tokens = 0
    with replaced(model, modules):
        for start in range(0, len(windows), 4):
            ids = torch.cat(windows[start:start + 4]).to(device)
            predicted = logits(model, ids)
            loss += F.cross_entropy(predicted.float().flatten(0, 1), ids[:, 1:].flatten(), reduction="sum").item()
            tokens += ids.numel() - ids.shape[0]
    return loss / tokens


def dense_projections(layers):
    dense = {}
    for path, layer in layers.items():
        module = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None, device="meta")
        module.weight = nn.Parameter(layer.visible_weight(torch.float16), requires_grad=False)
        if layer.bias is not None:
            module.bias = nn.Parameter(layer.bias, requires_grad=False)
        dense[path] = module
    return dense


def group_options(model, baseline):
    units = {}
    costs = {}
    for path, packed in baseline.items():
        name, projection = path.rsplit(".", 1)
        original = model.get_submodule(path)
        costs[path] = sum(param.nbytes for param in original.parameters()) - packed.deployment_bytes()
        units.setdefault(name, set()).add(path)
        if name.endswith(".mlp"):
            branch = "down_proj" if projection == "down_proj" else "gate_up"
            units.setdefault(f"{name}.{branch}", set()).add(path)
    return units, costs


def select_restorations(model, baseline, options, costs, windows, device, budget, rounds=12):
    active = dict(baseline)
    history = []
    current_screen = nll_for(model, active, windows[:4], device)
    current_full = nll_for(model, active, windows, device)
    for _ in range(rounds):
        candidates = []
        seen = set()
        for name, paths in options.items():
            restored = frozenset(paths & active.keys())
            cost = sum(costs[path] for path in restored)
            if not restored or restored in seen or cost > budget:
                continue
            seen.add(restored)
            subset = {path: layer for path, layer in active.items() if path not in restored}
            fast = nll_for(model, subset, windows[:4], device)
            candidates.append((fast, name, cost, subset))
        if not candidates:
            break
        final = [(nll_for(model, subset, windows, device), fast, name, cost, subset)
                 for fast, name, cost, subset in sorted(candidates, key=lambda item: item[0])[:5]]
        quality, screen, name, cost, subset = min(final, key=lambda item: item[0])
        if quality >= current_full:
            break
        budget -= cost
        current_screen, current_full, active = screen, quality, subset
        history.append({"group": name, "selection_nll": quality, "screen_nll": current_screen,
                        "available_bytes": budget})
        print(json.dumps(history[-1]), flush=True)
    return current_full, active, history


def score(model, baseline, selected, baseline_tail, candidate_tail, window_set, device, size, params):
    donor, teacher = eval_model(model, window_set, device)
    with replaced_tail(model, baseline_tail):
        control = evaluate_arm(model, baseline, {"test": window_set}, device, teacher, params, size)
    with replaced_tail(model, candidate_tail):
        restored = evaluate_arm(model, selected, {"test": window_set}, device, teacher, params, size)
    return {"donor_eval": donor, "baseline_eval": control, "reallocated_eval": restored}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "corpus-dir", "baseline", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model, splits, provenance = load_pinned_pilot(args, device, select_windows=32)
    baseline, blocks, digest = load_subset(args.baseline, model, provenance, device, allow_extended_selection=True)
    base_tail = torch.load(args.baseline, map_location="cpu", weights_only=True).get("tail", {})
    options, costs = group_options(model, baseline)
    dense = dense_projections(baseline)
    size = sum(param.nbytes for param in model.parameters())
    params = sum(param.numel() for param in model.parameters())
    embed_bytes = model.get_input_embeddings().weight.nbytes
    removed = sum(sum(param.nbytes for param in model.get_submodule(path).parameters()) for path in baseline)
    packed = sum(layer.deployment_bytes() for layer in baseline.values())
    cap = size - removed + packed
    variants = []
    with replaced_tail(model, base_tail):
        for bits in (8, 4):
            embedding = pack_embedding(model.get_input_embeddings().weight, bits)
            stored = embedding["codes"].nbytes + embedding["scales"].nbytes
            current = embedding_tail(embedding, device)
            print(f"Testing INT{bits} tied embedding with {embed_bytes - stored:,} bytes available to restore decoder projections",
                  flush=True)
            with replaced_tail(model, current):
                quality, subset, restored = select_restorations(
                    model, dense, options, costs, splits["selection"], device, embed_bytes - stored,
                )
            selected_packed = {name: baseline[name] for name in subset}
            dropped = baseline.keys() - selected_packed.keys()
            restored_bytes = sum(sum(p.nbytes for p in model.get_submodule(path).parameters()) for path in dropped)
            decoder_bytes = sum(layer.deployment_bytes() for layer in selected_packed.values()) + restored_bytes
            physical = decoder_bytes + size - removed - embed_bytes + stored
            assert physical <= cap
            metadata = {"embedding_bits": bits, "decoder_bytes": decoder_bytes, "model_bytes": physical,
                        "whole_model_bpw": 8 * physical / params, "selection_nll": quality,
                        "restored_matrices": sorted(dropped), "selection_history": restored}
            variants.append((quality, selected_packed, embedding, metadata))
        _, selected, embedding, winner = min(variants, key=lambda variant: variant[0])
        with replaced(model, selected):
            tail = {name: weight.cpu().clone() for name, weight in model.state_dict().items()
                    if name not in ("model.embed_tokens.weight", "lm_head.weight")
                    and not any(name.startswith(f"{path}.") for path in selected)}

    candidate_tail = {**base_tail, **embedding_tail(embedding, device)}
    metrics = score(model, baseline, selected, base_tail, candidate_tail, splits["test"], device, size, params)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    parquet = args.corpus_dir / "test.parquet"
    test = load_dataset("parquet", data_files={"test": str(parquet)}, split="test")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    windows = token_windows(test, tokenizer, 0, len(test), count=32, seq=128)
    hashes = [hashlib.sha256(window.numpy().astype("<u4").tobytes()).hexdigest() for window in windows]
    seen = {item for values in provenance["corpus"]["window_hashes"].values() for item in values}
    if seen.intersection(hashes) or len(set(hashes)) != len(hashes):
        raise ValueError("official test windows overlap an earlier split")
    official = score(model, baseline, selected, base_tail, candidate_tail, windows, device, size, params)
    target = args.output_dir / "recovered.pt"
    packed_layers = {name: layer.deployment_state() for name, layer in selected.items()}
    payload_bytes = sum(tensor.nbytes for layer in packed_layers.values() for tensor in layer["tensors"].values())
    payload_bytes += sum(tensor.nbytes for tensor in tail.values()) + embedding["codes"].nbytes + embedding["scales"].nbytes
    if payload_bytes != winner["model_bytes"]:
        raise ValueError("serialized tensors do not match the model byte calculation")
    atomic_torch_save(target, {"version": 1, "provenance": provenance, "blocks": blocks,
                              "layers": packed_layers,
                              "tail": tail, "tied_embedding": embedding})
    report = {**provenance, **metrics, "status": "complete", "official_test": official,
              "baseline_sha256": digest, "model_byte_cap": cap, "winner": winner,
              "variants": [variant[3] for variant in variants], "checkpoint": file_fingerprint(target),
              "gpu": torch.cuda.get_device_name(device), "elapsed_seconds": perf_counter() - started}
    atomic_write_json(args.output_dir / "report.json", report)
    print(json.dumps({key: report[key]["ppl"] for key in ("donor_eval", "baseline_eval", "reallocated_eval")}),
          flush=True)


if __name__ == "__main__":
    main()
