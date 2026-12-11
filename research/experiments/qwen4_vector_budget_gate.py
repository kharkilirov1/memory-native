"""Measure a 1.5-bit vector codec and routed recovery on the BF16 Qwen4 block."""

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
from qwen4_affine_int4_expert_pilot import DATA_REVISION, PREFIX, capture, native_block, route_rows, text_windows
from qwen4_affine_int4_routed_block import PackedQwen4Experts, relative_mse, run_block
from qwen4_bf16_ranges import MODEL, REVISION, SnapshotRanges


def nearest(vectors, table):
    return (2 * (vectors @ table.T) - table.square().sum(-1)).argmax(-1)


def row_scale(weight):
    return weight.float().square().mean(-1, keepdim=True).sqrt().clamp_min(2.0**-24).half()


def fit_table(bank, seed, bits=6, *, samples_per_expert=8192, iterations=24):
    generator = torch.Generator(device=bank.device).manual_seed(seed)
    selections = torch.linspace(0, len(bank) - 1, 16).round().int().tolist()
    samples = []
    for index in selections:
        weight = bank[index]
        vectors = (weight.float() / row_scale(weight).float()).reshape(-1, 4)
        sample = torch.randint(len(vectors), (samples_per_expert,), device=bank.device, generator=generator)
        samples.append(vectors[sample])
    vectors = torch.cat(samples)
    count = 1 << bits
    table = vectors[torch.randperm(len(vectors), device=bank.device, generator=generator)[:count]].clone()
    for _ in range(iterations):
        index = nearest(vectors, table)
        sums = table.new_zeros(table.shape).index_add_(0, index, vectors)
        sizes = torch.bincount(index, minlength=count)[:, None]
        table = torch.where(sizes > 0, sums / sizes.clamp_min(1), table)
    return table.half()


def encode(weight, table, *, refit_scale=False):
    scales = row_scale(weight)
    vectors = (weight.float() / scales.float()).reshape(-1, 4)
    table_float = table.float()
    codes = torch.cat([nearest(chunk, table_float) for chunk in vectors.split(65536)]).reshape(weight.shape[0], -1)
    if refit_scale:
        visible = table_float[codes].reshape_as(weight)
        gain = ((visible * weight).sum(-1, keepdim=True) / visible.square().sum(-1, keepdim=True).clamp_min(1e-8))
        scales = gain.clamp_min(2.0**-24).half()
    bits = len(table).bit_length() - 1
    group = 8 // math.gcd(bits, 8)
    shifts = torch.arange(group, device=weight.device) * bits
    words = (codes.unflatten(-1, (-1, group)) << shifts).sum(-1)
    octets = torch.arange(group * bits // 8, device=weight.device) * 8
    packed = (words[..., None] >> octets).byte().flatten(1)
    return {"codes": packed.contiguous(), "scales": scales}


def decode(state, table, dtype):
    bits = len(table).bit_length() - 1
    group = 8 // math.gcd(bits, 8)
    codes = state["codes"]
    octets = torch.arange(group * bits // 8, device=codes.device) * 8
    packed = codes.unflatten(-1, (-1, len(octets))).long()
    words = (packed << octets).sum(-1)
    shifts = torch.arange(group, device=codes.device) * bits
    indices = (words[..., None] >> shifts) & ((1 << bits) - 1)
    values = table[indices].flatten(1).float() * state["scales"].float()
    return values.to(dtype)


def expert_output(gate_up, down, x):
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


def fit_skip(x, error, mass, rank):
    x = x.float() * mass.float()[:, None]
    y = error.float() * mass.float()[:, None]
    gram = x @ x.T
    ridge = gram.diag().mean().clamp_min(1e-8) * 0.1
    gram.diagonal().add_(ridge)
    factor = torch.linalg.cholesky(gram)
    z = torch.linalg.solve_triangular(factor, y, upper=False)
    _, basis = torch.linalg.eigh(z @ z.T)
    dominant = basis[:, -rank:]
    left = torch.linalg.solve_triangular(factor.T, dominant, upper=True).T @ x
    right = z.T @ dominant
    norm = left.square().mean(-1).sqrt().clamp_min(1e-8)
    return {"left": (left / norm[:, None]).half(), "right": (right * norm).half()}


def skip_output(residual, x):
    return F.linear(F.linear(x.float(), residual["left"].float()), residual["right"].float())


class VectorExperts(nn.Module):
    def __init__(self, tables, experts, residual, shared=None):
        super().__init__()
        self.tables, self.experts, self.residual = tables, experts, residual
        self.shared = shared

    @classmethod
    def from_checkpoint(cls, path, device):
        bank = torch.load(path, map_location=device, weights_only=True)
        if (bank["format"], bank["model"], bank["revision"], bank["layer"], len(bank["experts"])) != (
                "qwen4-mixed-vq4-v1", MODEL, REVISION, 0, 256):
            raise ValueError("checkpoint does not contain the pinned mixed Qwen4 block-0 bank")
        return cls(bank["tables"], bank["experts"], True, bank["shared"])

    def forward(self, hidden, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden)
        for index in torch.unique(top_k_index).tolist():
            if index == len(self.experts):
                continue
            token, slot = torch.where(top_k_index == index)
            expert = self.experts[index]
            x = hidden[token]
            gate, down = expert_weights(expert, self.tables, x.dtype)
            output = expert_output(gate, down, x)
            if self.residual and "residual" in expert:
                output = (output.float() + skip_output(expert["residual"], x)).to(x.dtype)
            output = output * top_k_weights[token, slot, None]
            result.index_add_(0, token, output.to(result.dtype))
        if self.shared is not None:
            result = (result.float() + skip_output(self.shared, hidden)).to(result.dtype)
        return result


def expert_weights(expert, tables, dtype):
    mode = expert.get("mode", 6)
    if mode == "affine":
        return tuple(AffineInt4Linear(expert[key]).visible().to(dtype) for key in ("gate_up", "down"))
    codebooks = tables[mode] if mode in tables else tables
    return tuple(decode(expert[key], codebooks[key], dtype) for key in ("gate_up", "down"))


def state_bytes(expert):
    return sum(t.nbytes for state in expert.values() if isinstance(state, dict) for t in state.values() if t is not None)


def selection_loss(expert, tables, x, mass, reference):
    if not len(x):
        return 0.0
    gate, down = expert_weights(expert, tables, x.dtype)
    error = expert_output(gate, down, x).float() - reference
    return float((error.square() * mass.float().square()[:, None]).sum())


def recover_expert(state, tables, original, fit, selection, index, rank):
    fit_x, fit_mass = route_rows(fit, index, original[0].device)
    sel_x, sel_mass = route_rows(selection, index, original[0].device)
    if len(fit_x) < 16 or len(sel_x) < 8:
        return None
    g, d = expert_weights(state, tables, fit_x.dtype)
    fit_error = expert_output(*original, fit_x).float() - expert_output(g, d, fit_x).float()
    sel_error = expert_output(*original, sel_x).float() - expert_output(g, d, sel_x).float()
    residual = fit_skip(fit_x, fit_error, fit_mass, rank)
    gain = (sel_error - skip_output(residual, sel_x)).square() * sel_mass.float().square()[:, None]
    baseline = sel_error.square() * sel_mass.float().square()[:, None]
    return residual if gain.sum() < baseline.sum() * 0.99 else None


def mixed_gate(layer, config, original, fit, selection, evaluation, originals, rank, output_dir):
    gate_up, down = original.gate_up_proj, original.down_proj
    tables = {bits: {"gate_up": fit_table(gate_up, 44, bits), "down": fit_table(down, 45, bits)}
              for bits in (5, 6, 8)}
    table_bytes = {bits: sum(t.nbytes for t in codebooks.values()) for bits, codebooks in tables.items()}
    target = gate_up.numel() * 3 // 16 + down.numel() * 3 // 16
    target += (gate_up.numel() // gate_up.shape[-1] + down.numel() // down.shape[-1]) * 2 + table_bytes[6]
    routes = []
    for index in range(len(gate_up)):
        x, mass = route_rows(selection, index, gate_up.device)
        reference = expert_output(gate_up[index], down[index], x).float()
        energy = float((reference.square() * mass.float().square()[:, None]).sum())
        routes.append((x, mass, reference, energy))
    likely_affine = set(sorted(range(len(routes)), key=lambda i: routes[i][-1], reverse=True)[:64])
    banks = {key: {} for key in (5, 6, 8, "affine")}
    losses = {key: {} for key in banks}
    for index, (gate_weight, down_weight) in enumerate(zip(gate_up, down, strict=True)):
        x, mass, reference, _ = routes[index]
        for bits in (5, 6, 8):
            bank = {"mode": bits, "gate_up": encode(gate_weight, tables[bits]["gate_up"], refit_scale=True),
                    "down": encode(down_weight, tables[bits]["down"], refit_scale=True)}
            banks[bits][index] = bank
            losses[bits][index] = selection_loss(bank, tables, x, mass, reference)
        if index in likely_affine:
            bank = {"mode": "affine"}
            for key, weight in (("gate_up", gate_weight), ("down", down_weight)):
                state = pack_affine_int4(weight, torch.ones(weight.shape[-1], device=weight.device))
                bank[key] = {name: None if item is None else item.to(weight.device) for name, item in state.items()}
            banks["affine"][index] = bank
            losses["affine"][index] = selection_loss(bank, tables, x, mass, reference)
        if (index + 1) % 32 == 0:
            print(f"Compared precision levels for {index + 1}/{len(gate_up)} experts", flush=True)

    group_bytes = sum(state_bytes(expert) for expert in banks[5].values()) + table_bytes[5]
    candidates = {"uniform_vector": ([banks[6][index] for index in range(len(gate_up))], {6: tables[6]},
                                     sum(losses[6].values()))}
    for upgrade in (8, "affine"):
        bytes_used = group_bytes + table_bytes.get(upgrade, 0)
        chosen = list(banks[5].values())
        objective = sum(losses[5].values())
        ranked = sorted(banks[upgrade], key=lambda index: losses[5][index] - losses[upgrade][index], reverse=True)
        for index in ranked:
            delta = state_bytes(banks[upgrade][index]) - state_bytes(banks[5][index])
            benefit = losses[5][index] - losses[upgrade][index]
            if benefit > 0 and bytes_used + delta <= target:
                chosen[index] = banks[upgrade][index]
                bytes_used += delta
                objective -= benefit
        codebooks = {5: tables[5], 8: tables[8]} if upgrade == 8 else {5: tables[5]}
        candidates[f"mixed_{upgrade}"] = (chosen, codebooks, objective)

    output = {}
    for name, (bank, codebooks, objective) in candidates.items():
        hidden, mixture = run_block(layer, VectorExperts(codebooks, bank, False), evaluation, config, gate_up.device)
        packed_bytes = sum(state_bytes(expert) for expert in bank) + sum(table_bytes[mode] for mode in codebooks)
        if packed_bytes > target:
            raise ValueError("precision allocation exceeded the uniform-vector byte budget")
        output[name] = {"selection_loss": objective, "packed_bytes": packed_bytes,
                        "routed_mixture_relative_mse": relative_mse(mixture, originals[1]),
                        "block_relative_mse": relative_mse(hidden, originals[0]),
                        "experts_by_mode": {str(mode): sum(expert["mode"] == mode for expert in bank)
                                            for mode in set(expert["mode"] for expert in bank)}}
    selected = min(candidates, key=lambda key: candidates[key][-1])
    bank, codebooks, _ = candidates[selected]
    corrected = []
    for index, state in enumerate(bank):
        residual = recover_expert(state, codebooks, (gate_up[index], down[index]), fit, selection, index, rank)
        corrected.append(state if residual is None else {**state, "residual": residual})
    packed = VectorExperts(codebooks, corrected, True)
    fit_error = original(*fit).float() - packed(*fit).float()
    selection_error = original(*selection).float() - packed(*selection).float()
    shared = fit_skip(fit[0], fit_error, torch.ones(len(fit[0]), device=gate_up.device), 8)
    corrected_error = selection_error - skip_output(shared, selection[0])
    if corrected_error.square().sum() >= selection_error.square().sum() * 0.99:
        shared = None
    trials = {"mixed_with_expert_recovery": None}
    if shared is not None:
        trials["mixed_with_expert_and_shared_recovery"] = shared
    for name, shared_state in trials.items():
        packed.shared = shared_state
        hidden, mixture = run_block(layer, packed, evaluation, config, gate_up.device)
        extra = sum(state_bytes(a) - state_bytes(b) for a, b in zip(corrected, bank, strict=True))
        shared_bytes = sum(t.nbytes for t in shared_state.values()) if shared_state is not None else 0
        output[name] = {"packed_bytes": output[selected]["packed_bytes"] + extra + shared_bytes,
                        "routed_mixture_relative_mse": relative_mse(mixture, originals[1]),
                        "block_relative_mse": relative_mse(hidden, originals[0]),
                        "corrected_experts": sum("residual" in expert for expert in corrected),
                        "expert_recovery_bytes": extra, "shared_recovery_bytes": shared_bytes}
    checkpoint = output_dir / "layer0_mixed_vector_bank.pt"
    atomic_torch_save(checkpoint, {"format": "qwen4-mixed-vq4-v1", "model": MODEL, "revision": REVISION,
                                    "layer": 0, "allocation": selected, "experts": corrected,
                                    "tables": codebooks, "shared": shared})
    output["checkpoint"] = file_fingerprint(checkpoint)
    return output, selected, target


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "corpus-dir", "output-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--fit-windows", type=int, default=16)
    parser.add_argument("--selection-windows", type=int, default=8)
    parser.add_argument("--test-windows", type=int, default=4)
    parser.add_argument("--test-split", choices=("test", "validation"), default="validation")
    parser.add_argument("--test-offset", type=int, default=0)
    parser.add_argument("--int4-control", type=Path)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--rank", type=int, default=4)
    args = parser.parse_args()
    if (min(args.fit_windows, args.selection_windows, args.test_windows) < 1 or args.test_offset < 0
            or not 1 <= args.rank <= 8):
        parser.error("invalid recovery rank or window count")

    from tokenizers import Tokenizer
    from transformers import __version__ as transformers_version
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    started = perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda:0")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    snapshot = SnapshotRanges(args.snapshot)
    tokenizer_file = args.snapshot / "tokenizer-compat" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    layer, config, first_block = native_block(snapshot, args.snapshot, device)
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    train_file, test_file = args.corpus_dir / "train.parquet", args.corpus_dir / f"{args.test_split}.parquet"
    train = text_windows(train_file, tokenizer, args.fit_windows + args.selection_windows, 128, eos)
    test = text_windows(test_file, tokenizer, args.test_offset + args.test_windows, 128, eos)[args.test_offset:]
    all_ids = torch.cat((train, test))
    if len(set(map(tuple, all_ids.tolist()))) != len(all_ids):
        raise ValueError("overlapping vector codec evaluation windows")
    embeddings = snapshot.rows(PREFIX.removesuffix("layers.0.") + "embed_tokens.weight", all_ids)
    fit = capture(layer, embeddings[:args.fit_windows], config, device)
    selection = capture(layer, embeddings[args.fit_windows:len(train)], config, device)
    evaluation = embeddings[len(train):]

    gate_up = snapshot.tensor(PREFIX + "mlp.experts.gate_up_proj").to(device)
    down = snapshot.tensor(PREFIX + "mlp.experts.down_proj").to(device)
    with torch.device("meta"):
        original = Qwen4MoeTextExperts(config)
    original.load_state_dict({"gate_up_proj": gate_up, "down_proj": down}, assign=True)
    original_hidden, original_mixture = run_block(layer, original, evaluation, config, device)
    if args.mixed:
        fit = tuple(tensor.to(device) for tensor in fit)
        selection = tuple(tensor.to(device) for tensor in selection)
        result, selected, cap = mixed_gate(layer, config, original, fit, selection, evaluation,
                                          (original_hidden, original_mixture), args.rank, args.output_dir)
        if args.int4_control:
            control = torch.load(args.int4_control, map_location="cpu", weights_only=True)
            if (control["model"], control["revision"], control["layer"]) != (MODEL, REVISION, 0):
                raise ValueError("affine INT4 control is from a different donor or layer")
            hidden, mixture = run_block(layer, PackedQwen4Experts(control["experts"]).to(device), evaluation,
                                        config, device)
            result["affine_int4_control"] = {"routed_mixture_relative_mse": relative_mse(mixture, original_mixture),
                                            "block_relative_mse": relative_mse(hidden, original_hidden),
                                            "source": file_fingerprint(args.int4_control)}
        atomic_write_json(args.output_dir / "gate.json", {
            "status": "complete", "model": MODEL, "revision": REVISION, "layer": 0,
            "dataset_revision": DATA_REVISION, "heldout": file_fingerprint(test_file), "heldout_tokens": test.numel(),
            "heldout_window_offset": args.test_offset, "fit_tokens": args.fit_windows * 128,
            "selection_tokens": args.selection_windows * 128, "expert_recovery_rank": args.rank,
            "byte_cap": cap, "results": result, "selected_on_calibration": selected,
            "elapsed_seconds": perf_counter() - started,
        })
        print(result, flush=True)
        return
    tables = {"gate_up": fit_table(gate_up, 44), "down": fit_table(down, 45)}
    print("Fitted shared 64-entry codebooks on pinned BF16 weights", flush=True)
    experts, coverage = [], []
    for index, (gate_weight, down_weight) in enumerate(zip(gate_up, down, strict=True)):
        state = {"gate_up": encode(gate_weight, tables["gate_up"]), "down": encode(down_weight, tables["down"])}
        residual = recover_expert(state, tables, (gate_weight, down_weight), fit, selection, index, args.rank)
        if residual is not None:
            state["residual"] = residual
        experts.append(state)
        coverage.append({"fit_routes": int((fit[1] == index).sum()), "selection_routes": int((selection[1] == index).sum()),
                         "corrected": residual is not None})
        if (index + 1) % 32 == 0:
            print(f"Encoded {index + 1}/{len(gate_up)} BF16 experts", flush=True)
    result = {}
    for option, residual in (("vector", False), ("guarded_skip", True)):
        hidden, mixture = run_block(layer, VectorExperts(tables, experts, residual), evaluation, config, device)
        result[option] = {"routed_mixture_relative_mse": relative_mse(mixture, original_mixture),
                          "block_relative_mse": relative_mse(hidden, original_hidden)}
    tensor_bytes = sum(t.nbytes for t in tables.values()) + sum(
        t.nbytes for expert in experts for state in expert.values() for t in state.values())
    correction_bytes = sum(t.nbytes for expert in experts for t in expert.get("residual", {}).values())
    weights = gate_up.numel() + down.numel()
    target = args.output_dir / "layer0_vector_bank.pt"
    atomic_torch_save(target, {"format": "qwen4-vq4-64-v1", "model": MODEL, "revision": REVISION, "layer": 0,
                               "tables": {name: table.cpu() for name, table in tables.items()},
                               "experts": [{name: {key: t.cpu() for key, t in state.items()} for name, state in expert.items()}
                                           for expert in experts]})
    atomic_write_json(args.output_dir / "gate.json", {
        "model": MODEL, "revision": REVISION, "dataset_revision": DATA_REVISION, "layer": 0,
        "status": "complete", "fit_tokens": args.fit_windows * 128, "selection_tokens": args.selection_windows * 128,
        "heldout_tokens": test.numel(), "train": file_fingerprint(train_file), "test": file_fingerprint(test_file),
        "expert_coverage": coverage, "teachers": first_block, "gpu": torch.cuda.get_device_name(),
        "transformers": transformers_version, "results": result, "packed_bytes": tensor_bytes,
        "weights": weights, "packed_bpw": tensor_bytes * 8 / weights, "correction_bytes": correction_bytes,
        "codec_bytes": tensor_bytes - correction_bytes, "expert_count": len(experts), "rank": args.rank,
        "artifact": file_fingerprint(target), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": perf_counter() - started,
    })
    print(result, flush=True)


if __name__ == "__main__":
    main()
