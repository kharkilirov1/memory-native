"""Measure affine INT4 on original Qwen4 BF16 experts with genuine layer-0 routing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from qwen25_affine_int4_budget import AffineInt4Linear, pack_affine_int4
from qwen4_bf16_ranges import MODEL, REVISION, SnapshotRanges


PREFIX = "model.language_model.layers.0."
DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


class CapturedRoutes(Exception):
    pass


class NativeRouteCapture(nn.Module):
    def forward(self, hidden_states, top_k_index, top_k_weights):
        self.capture = hidden_states.cpu(), top_k_index.cpu(), top_k_weights.cpu()
        raise CapturedRoutes


def text_windows(path, tokenizer, count, sequence, eos):
    import pyarrow.parquet as pq

    tokens = []
    required = count * sequence
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["text"]):
        rows = [row for row in batch.column(0).to_pylist() if row.strip()]
        for encoded in tokenizer.encode_batch(rows, add_special_tokens=False):
            tokens.extend(encoded.ids)
            tokens.append(eos)
        if len(tokens) >= required:
            break
    if len(tokens) < required:
        raise ValueError("too few tokens in pinned corpus split")
    return torch.tensor(tokens[:required], dtype=torch.long).reshape(count, sequence)


def native_block(snapshot, config_path, device):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

    config = Qwen4MoeConfig.from_pretrained(config_path, local_files_only=True).text_config
    if config.hidden_size != 2048 or config.num_experts != 256 or config.layer_types[0] != "linear_attention":
        raise ValueError("unexpected Qwen4 first-block geometry")
    config._experts_implementation = "eager"
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(config, 0)
    if layer.ple is not None:
        raise ValueError("the first block needs PLE inputs for this donor")
    layer.mlp.experts = NativeRouteCapture()
    names = [PREFIX + name for name in layer.state_dict()]
    raw = snapshot.tensors(names)
    state = {name.removeprefix(PREFIX): tensor for name, tensor in raw.items()}
    layer.load_state_dict(state, assign=True)
    if any(parameter.is_meta for parameter in layer.parameters()):
        raise ValueError("incomplete BF16 materialization of the first decoder block")
    fingerprints = {name: hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
                    for name, tensor in raw.items()}
    return layer.to(device).eval(), config, fingerprints


def capture(layer, embeddings, config, device):
    parts = []
    for window in embeddings:
        hidden = window[None].to(device).repeat(1, 1, config.hc_count)
        try:
            layer(hidden, position_embeddings=None, attention_mask=None, conv_mask=None, cache=None)
        except CapturedRoutes:
            parts.append(layer.mlp.experts.capture)
        else:
            raise RuntimeError("native Qwen4 router did not reach the expert hook")
    captures = tuple(torch.cat(items, dim=0) for items in zip(*parts, strict=True))
    if captures[1].shape[1] != config.num_experts_per_tok or not torch.isfinite(captures[0]).all():
        raise ValueError("invalid Qwen4 routed activation capture")
    return captures


def importance(x, mass):
    diagonal = (x.float().square() * mass.float().square()[:, None]).sum(0)
    return diagonal / diagonal.mean().clamp_min(1e-8)


def fit_expert(gate_up, down, fit_x, fit_mass, *, blend):
    if blend:
        first_weights = 1 - blend + blend * importance(fit_x, fit_mass)
        gate, up = F.linear(fit_x, gate_up).chunk(2, dim=-1)
        output_weights = 1 - blend + blend * importance(F.silu(gate) * up, fit_mass)
    else:
        first_weights = torch.ones(gate_up.shape[-1], device=fit_x.device)
        output_weights = torch.ones(down.shape[-1], device=fit_x.device)
    return {"gate_up": pack_affine_int4(gate_up, first_weights),
            "down": pack_affine_int4(down, output_weights)}


def reconstructed(state, x):
    gate, up = AffineInt4Linear(state["gate_up"]).to(x.device)(x).chunk(2, dim=-1)
    return AffineInt4Linear(state["down"]).to(x.device)(F.silu(gate) * up)


def route_rows(capture, expert, device):
    hidden, indices, scores = capture
    token, rank = torch.where(indices == expert)
    return hidden[token].to(device), scores[token, rank].to(device)


def original_expert(gate_up, down, x):
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down).float()


def choose_fit(gate_up, down, train_x, train_mass, validation_x, validation_mass):
    states = {blend: fit_expert(gate_up, down, train_x, train_mass, blend=blend)
              for blend in (0.0, 0.25, 0.5, 1.0)}
    if len(validation_x) < 8:
        return states, 0.0
    reference = original_expert(gate_up, down, validation_x)
    mass = validation_mass.float().square()[:, None]
    losses = {blend: float(((reconstructed(state, validation_x).float() - reference).square() * mass).sum())
              for blend, state in states.items()}
    best = min(losses, key=losses.get)
    return states, best if losses[best] < 0.99 * losses[0.0] else 0.0


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "corpus-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit-windows", type=int, default=8)
    parser.add_argument("--select-windows", type=int, default=2)
    parser.add_argument("--test-windows", type=int, default=4)
    parser.add_argument("--sequence", type=int, default=128)
    parser.add_argument("--experts", type=int, default=12)
    args = parser.parse_args()
    if (min(args.fit_windows, args.test_windows, args.sequence, args.experts, args.select_windows) < 1
            or args.experts > 256 or args.select_windows >= args.fit_windows):
        parser.error("window counts, sequence length and expert count must be positive")
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output_dir.mkdir(parents=True, exist_ok=False)
    snapshot = SnapshotRanges(args.snapshot)

    from tokenizers import Tokenizer
    from transformers import __version__ as transformers_version

    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer-compat" / "tokenizer.json"))
    layer, config, anchor = native_block(snapshot, args.snapshot, device)
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    train_file, test_file = args.corpus_dir / "train.parquet", args.corpus_dir / "validation.parquet"
    fit_ids = text_windows(train_file, tokenizer, args.fit_windows, args.sequence, eos)
    test_ids = text_windows(test_file, tokenizer, args.test_windows, args.sequence, eos)
    fit_set, test_set = {tuple(row.tolist()) for row in fit_ids}, {tuple(row.tolist()) for row in test_ids}
    if len(fit_set) != len(fit_ids) or len(test_set) != len(test_ids) or fit_set.intersection(test_set):
        raise ValueError("expected distinct training and held-out token windows")
    tokens = torch.cat((fit_ids, test_ids))
    embedding = snapshot.rows("model.language_model.embed_tokens.weight", tokens)
    captured = capture(layer, embedding[:len(fit_ids)], config, device)
    boundary = (args.fit_windows - args.select_windows) * args.sequence
    fit = tuple(rows[:boundary] for rows in captured)
    selection = tuple(rows[boundary:] for rows in captured)
    test = capture(layer, embedding[len(fit_ids):], config, device)
    routes = torch.bincount(fit[1].flatten(), minlength=config.num_experts)
    heldout = torch.bincount(test[1].flatten(), minlength=config.num_experts)
    chosen = torch.argsort(routes, descending=True, stable=True)[:args.experts].tolist()
    print(f"Captured {fit[0].shape[0]} training and {test[0].shape[0]} held-out tokens from the native router", flush=True)
    report = {"status": "running", "model": MODEL, "revision": REVISION, "layer": 0,
              "transformers": transformers_version, "device": torch.cuda.get_device_name(device),
              "routing": "original BF16 model through the first causal Gated DeltaNet and native top-k router",
              "dataset_revision": DATA_REVISION, "calibration": file_fingerprint(train_file),
              "held_out": file_fingerprint(test_file), "fit_tokens": fit[0].shape[0],
              "selection_tokens": selection[0].shape[0], "held_out_tokens": test[0].shape[0],
              "input_embedding_sha256": hashlib.sha256(embedding.view(torch.uint8).numpy().tobytes()).hexdigest(),
              "first_block_bf16_sha256": anchor, "fit_routes_by_expert": routes.tolist(),
              "held_out_routes_by_expert": heldout.tolist(), "selected_by_fit_coverage": chosen, "expert_results": []}
    journal = args.output_dir / "expert_gate.json"
    atomic_write_json(journal, report)
    baseline_error = weighted_error = guarded_error = denominator = 0.0
    packed = {}
    for expert in chosen:
        fit_x, fit_mass = route_rows(fit, expert, device)
        select_x, select_mass = route_rows(selection, expert, device)
        held_x, held_mass = route_rows(test, expert, device)
        if not len(fit_x) or not len(held_x):
            continue
        originals = {name: snapshot.tensor(PREFIX + f"mlp.experts.{name}_proj", expert, expert + 1)[0]
                     for name in ("gate_up", "down")}
        gate_up, down = (originals[key].to(device) for key in ("gate_up", "down"))
        hashes = {name: hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
                  for name, tensor in originals.items()}
        reference = original_expert(gate_up, down, held_x)
        weights = held_mass.float().square()[:, None]
        norm = float((reference.square() * weights).sum())
        if norm <= 0 or not math.isfinite(norm):
            raise FloatingPointError("invalid held-out BF16 expert contribution")
        measured = {}
        states, chosen_blend = choose_fit(gate_up, down, fit_x, fit_mass, select_x, select_mass)
        for name, blend in (("uniform", 0.0), ("routed", 1.0), ("guarded", chosen_blend)):
            payload = states[blend]
            error = float(((reconstructed(payload, held_x).float() - reference).square() * weights).sum())
            measured[name] = error
            if name == "guarded":
                packed[str(expert)] = payload
        byte_count = sum(t.nbytes for state in packed[str(expert)].values() for t in state.values() if t is not None)
        weights_count = gate_up.numel() + down.numel()
        baseline_error += measured["uniform"]
        weighted_error += measured["routed"]
        guarded_error += measured["guarded"]
        denominator += norm
        record = {"expert": expert, "fit_routes": len(fit_x), "held_out_routes": len(held_x),
                  "selection_routes": len(select_x), "selected_diagonal_blend": chosen_blend,
                  "weights": weights_count, "packed_bytes": byte_count, "source_slices_sha256": hashes,
                  "uniform_relative_output_mse": measured["uniform"] / norm,
                  "routed_relative_output_mse": measured["routed"] / norm,
                  "guarded_relative_output_mse": measured["guarded"] / norm}
        report["expert_results"].append(record)
        atomic_write_json(journal, report)
        print(json.dumps(record), flush=True)
    if not packed:
        raise ValueError("none of the selected experts received held-out tokens")
    target = args.output_dir / "layer0_experts_int4.pt"
    atomic_torch_save(target, {"format": "qwen4-routed-affine-int4-pilot-v1", "model": MODEL,
                               "revision": REVISION, "layer": 0, "experts": packed})
    report.update(status="complete", tested_experts=len(packed), tested_matrices=3 * len(packed),
                  decoder_weights=sum(item["weights"] for item in report["expert_results"]),
                  packed_bytes=sum(item["packed_bytes"] for item in report["expert_results"]),
                  uniform_relative_output_mse=baseline_error / denominator,
                  routed_relative_output_mse=weighted_error / denominator,
                  guarded_relative_output_mse=guarded_error / denominator, checkpoint=file_fingerprint(target))
    atomic_write_json(journal, report)
    print(json.dumps({key: report[key] for key in ("tested_experts", "uniform_relative_output_mse",
                                                  "routed_relative_output_mse")}), flush=True)


if __name__ == "__main__":
    main()
