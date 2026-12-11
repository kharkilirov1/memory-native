"""Convert and evaluate the complete routed expert bank of Qwen4 decoder block 0."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from qwen25_affine_int4_budget import AffineInt4Linear, pack_affine_int4
from qwen4_affine_int4_expert_pilot import (
    DATA_REVISION, PREFIX, capture, choose_fit, native_block, route_rows, text_windows,
)
from qwen4_bf16_ranges import MODEL, REVISION, SnapshotRanges


class PackedQwen4Experts(nn.Module):
    """Decode only experts that were selected by the original Qwen4 router."""

    def __init__(self, bank):
        super().__init__()
        self.gate_up = nn.ModuleList([AffineInt4Linear({**state["gate_up"], "bias": None}) for state in bank])
        self.down = nn.ModuleList([AffineInt4Linear({**state["down"], "bias": None}) for state in bank])

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        for expert in torch.unique(top_k_index).tolist():
            if expert == len(self.gate_up):
                continue
            token, rank = torch.where(top_k_index == expert)
            gate, up = self.gate_up[expert](hidden_states[token]).chunk(2, dim=-1)
            output = self.down[expert](F.silu(gate) * up) * top_k_weights[token, rank, None]
            result.index_add_(0, token, output.to(result.dtype))
        return result


def pack_bank(gate_up, down, fit, selection, device):
    controls = []
    guarded = []
    records = []
    for expert in range(len(gate_up)):
        fit_x, fit_mass = route_rows(fit, expert, device)
        sel_x, sel_mass = route_rows(selection, expert, device)
        gate, out = gate_up[expert], down[expert]
        if len(fit_x) < 8 or len(sel_x) < 8:
            uniform = {"gate_up": pack_affine_int4(gate, torch.ones(gate.shape[-1], device=device)),
                       "down": pack_affine_int4(out, torch.ones(out.shape[-1], device=device))}
            chosen, blend = uniform, 0.0
        else:
            states, blend = choose_fit(gate, out, fit_x, fit_mass, sel_x, sel_mass)
            uniform, chosen = states[0.0], states[blend]
        controls.append(uniform)
        guarded.append(chosen)
        records.append({"expert": expert, "fit_routes": len(fit_x), "selection_routes": len(sel_x),
                        "diagonal_blend": blend})
        if expert % 32 == 31 or expert + 1 == len(gate_up):
            print(f"Packed {expert + 1}/{len(gate_up)} routed experts", flush=True)
    return controls, guarded, records


def run_block(layer, experts, embeddings, config, device):
    previous = layer.mlp.experts
    layer.mlp.experts = experts
    outputs, mixture = [], []
    with experts.register_forward_hook(lambda _layer, _args, out: mixture.append(out.cpu())):
        try:
            for window in embeddings:
                hidden = window[None].to(device).repeat(1, 1, config.hc_count)
                outputs.append(layer(hidden, position_embeddings=None, attention_mask=None,
                                     conv_mask=None, cache=None).cpu())
        finally:
            layer.mlp.experts = previous
    return torch.cat(outputs), torch.cat(mixture)


def relative_mse(predicted, reference):
    delta = float((predicted.float() - reference.float()).square().sum())
    norm = float(reference.float().square().sum())
    if norm <= 0 or not math.isfinite(delta + norm):
        raise FloatingPointError("invalid output error in complete decoder block")
    return delta / norm


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "corpus-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    snapshot = SnapshotRanges(args.snapshot)

    from tokenizers import Tokenizer
    from transformers import __version__ as transformers_version
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    tokenizer_file = args.snapshot / "tokenizer-compat" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    layer, config, fingerprints = native_block(snapshot, args.snapshot, device)
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    train_file, test_file = args.corpus_dir / "train.parquet", args.corpus_dir / "validation.parquet"
    fit_ids = text_windows(train_file, tokenizer, 8, 128, eos)
    test_ids = text_windows(test_file, tokenizer, 4, 128, eos)
    windows = [tuple(row.tolist()) for row in torch.cat((fit_ids, test_ids))]
    if len(windows) != len(set(windows)):
        raise ValueError("overlapping calibration and held-out token windows")
    embeds = snapshot.rows("model.language_model.embed_tokens.weight", torch.cat((fit_ids, test_ids)))
    fit = capture(layer, embeds[:6], config, device)
    selection = capture(layer, embeds[6:8], config, device)
    test_routes = capture(layer, embeds[8:], config, device)
    print("Captured native fit, selection and held-out routes for the complete bank", flush=True)
    gate_up = snapshot.tensor(PREFIX + "mlp.experts.gate_up_proj").to(device)
    down = snapshot.tensor(PREFIX + "mlp.experts.down_proj").to(device)
    if gate_up.shape != (256, 1024, 2048) or down.shape != (256, 2048, 512):
        raise ValueError("unexpected original expert-bank shape")
    with torch.device("meta"):
        original = Qwen4MoeTextExperts(config)
    original.load_state_dict({"gate_up_proj": gate_up, "down_proj": down}, assign=True)
    reference, reference_mixture = run_block(layer, original, embeds[8:], config, device)
    uniform, guarded, coverage = pack_bank(gate_up, down, fit, selection, device)
    result = {}
    for name, bank in (("uniform", uniform), ("guarded", guarded)):
        hidden, mixture = run_block(layer, PackedQwen4Experts(bank).to(device), embeds[8:], config, device)
        result[name] = {"routed_mixture_relative_mse": relative_mse(mixture, reference_mixture),
                        "block_relative_mse": relative_mse(hidden, reference)}
    best_mode = "guarded" if any(record["diagonal_blend"] for record in coverage) else "uniform"
    target = args.output_dir / "layer0_routed_bank_int4.pt"
    chosen = guarded if best_mode == "guarded" else uniform
    atomic_torch_save(target, {"format": "qwen4-affine-int4-expert-bank-v1", "model": MODEL,
                               "revision": REVISION, "layer": 0, "experts": chosen})
    mixed_weights = gate_up.numel() + down.numel()
    packed_bytes = sum(t.nbytes for expert in chosen for state in expert.values()
                       for t in state.values() if t is not None)
    report = {"status": "complete", "model": MODEL, "revision": REVISION, "layer": 0,
              "transformers": transformers_version, "gpu": torch.cuda.get_device_name(device),
              "experts": len(chosen), "matrices": len(chosen)*3, "weights": mixed_weights,
              "packed_bytes": packed_bytes, "packed_bpw": 8*packed_bytes/mixed_weights,
              "dataset_revision": DATA_REVISION, "calibration": file_fingerprint(train_file),
              "heldout": file_fingerprint(test_file), "tokenizer": file_fingerprint(tokenizer_file),
              "fit_tokens": 768, "selection_tokens": 256, "heldout_tokens": 512,
              "heldout_routes_by_expert": torch.bincount(test_routes[1].flatten(), minlength=256).tolist(),
              "first_block_auxiliary_sha256": fingerprints, "expert_coverage": coverage,
              "source_expert_ranges": {key: list(snapshot.spec(PREFIX + f"mlp.experts.{key}")[:3])
                                       for key in ("gate_up_proj", "down_proj")},
              "results": result, "artifact_policy": best_mode, "checkpoint": file_fingerprint(target),
              "elapsed_seconds": perf_counter() - started,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated(device)}
    atomic_write_json(args.output_dir / "layer0_gate.json", report)
    print(result, flush=True)


if __name__ == "__main__":
    main()
