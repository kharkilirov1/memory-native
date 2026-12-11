"""Load the main Qwen4 checkpoint with one live text block and separate BF16 PLE."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_write_json, file_fingerprint
from qwen25_affine_int4_budget import AffineInt4Linear
from qwen4_affine_int4_expert_pilot import text_windows
from qwen4_bf16_ranges import MODEL, REVISION
from qwen4_convert_main_8gb import PROJECTIONS, TEXT, group_for
from qwen4_main_budget import LIMIT
from qwen4_vector_budget_gate import VectorExperts, decode


def expert_bank(fields, count, device):
    tables, experts = {}, [None] * count
    for key, ids in fields.items():
        if not key.startswith("experts.ids."):
            continue
        mode = key.removeprefix("experts.ids.")
        value = mode if mode == "affine" else int(mode)
        if mode != "affine":
            tables[value] = {projection: fields[f"experts.table.{mode}.{projection}"].to(device)
                             for projection in PROJECTIONS}
        for row, index in enumerate(ids.tolist()):
            if not 0 <= index < count or experts[index] is not None:
                raise ValueError(f"invalid duplicate or out-of-range expert ID {index}")
            expert = {"mode": value}
            for projection in PROJECTIONS:
                state_fields = ("codes", "scales", "zeros") if mode == "affine" else ("codes", "scales")
                expert[projection] = {name: fields[f"experts.{mode}.{projection}.{name}"][row].to(device)
                                      for name in state_fields}
                if mode == "affine":
                    expert[projection]["bias"] = None
            experts[index] = expert
    if any(expert is None for expert in experts):
        raise ValueError("packed expert bank has incomplete coverage")
    if "experts.repair.ids" in fields:
        for row, index in enumerate(fields["experts.repair.ids"].tolist()):
            experts[index]["residual"] = {key: fields[f"experts.repair.{key}"][row].to(device)
                                           for key in ("left", "right")}
    shared = {key: fields[f"experts.shared.{key}"].to(device) for key in ("left", "right")} if (
        "experts.shared.left" in fields) else None
    return VectorExperts(tables, experts, True, shared)


def decode_embedding(codes, scales, dtype):
    digits = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(*scales.shape, 64)
    values = (digits.to(torch.int8) - 8).float() * scales.float()[..., None]
    return values.flatten(-2).to(dtype)


class PackedEmbedding(nn.Module):
    def __init__(self, codes, scales, dtype):
        super().__init__()
        self.codes, self.scales, self.dtype = codes, scales, dtype

    def forward(self, ids):
        rows = ids.cpu()
        return decode_embedding(self.codes[rows], self.scales[rows], self.dtype).to(ids.device)


class VectorLinear(nn.Module):
    def __init__(self, fields, bias):
        super().__init__()
        self.table = fields["table"]
        self.state = {key: fields[key] for key in ("codes", "scales")}
        self.bias = bias

    def forward(self, x):
        return F.linear(x, decode(self.state, self.table, x.dtype), self.bias)


class ResidualCorrection(nn.Module):
    def __init__(self, width, rank, scale, device):
        super().__init__()
        self.register_buffer("scale", scale.to(device))
        self.down = nn.Linear(width, rank, bias=False, device=device)
        self.up = nn.Linear(rank, width, bias=False, device=device)
        nn.init.zeros_(self.up.weight)

    @classmethod
    def load(cls, path, device):
        state = load_file(str(path))
        rank, width = state["down.weight"].shape
        correction = cls(width, rank, state["scale"], device)
        correction.load_state_dict(state)
        return correction.eval()

    def forward(self, values):
        return self.up(self.down(values.float() / self.scale))


class CorrectedBlock(nn.Module):
    def __init__(self, base, correction):
        super().__init__()
        self.base, self.correction = base, correction

    def forward(self, x, **kwargs):
        output = self.base(x, **kwargs)
        return (output.float() + self.correction(output)).to(output.dtype)


class PLEEmbedding(nn.Module):
    """Use the official n-gram row mapping with the independently stored Engram."""

    def __init__(self, prefix, source_index, source_dir, shape, device, dtype):
        super().__init__()
        if source_dir is None:
            raise FileNotFoundError("place the separate Qwen4 PLE BF16 shards in --engram-dir")
        names = [(int(name.removeprefix(prefix).removesuffix(".weight")), name, owner)
                 for name, owner in source_index.items() if name.startswith(prefix)]
        self.entry, self.ends, self.width = [], [], shape[1]
        self.register_buffer("weight", torch.empty(0, device=device, dtype=dtype), persistent=False)
        total = 0
        for expected, (index, name, owner) in enumerate(sorted(names)):
            if expected != index:
                raise ValueError("Engram shard indices are not contiguous")
            path = source_dir / owner
            with safe_open(str(path), framework="pt", device="cpu") as f:
                rows, width = f.get_slice(name).get_shape()
            if width != self.width:
                raise ValueError(f"Engram width mismatch for {name}")
            self.entry.append((path, name))
            total += rows
            self.ends.append(total)
        if total != shape[0]:
            raise ValueError("separate Engram weights have the wrong number of rows")

    def forward(self, indices):
        unique, inverse = torch.unique(indices.cpu().flatten(), sorted=True, return_inverse=True)
        values = torch.empty((len(unique), self.width), dtype=self.weight.dtype)
        if len(unique) and (unique[0] < 0 or bisect_right(self.ends, int(unique[-1])) == len(self.ends)):
            raise IndexError("Engram lookup is outside the source vocabulary")
        boundaries = torch.searchsorted(unique, torch.tensor(self.ends)).tolist()
        start, first = 0, 0
        for (path, name), stop, last in zip(self.entry, self.ends, boundaries, strict=True):
            if first < last:
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    values[first:last] = f.get_tensor(name)[unique[first:last] - start]
            start, first = stop, last
        return values[inverse].reshape(*indices.shape, self.width).to(indices.device)


class MainCheckpoint:
    def __init__(self, root, device, dtype, engram_dir=None, *, partial=False, block0_correction=None,
                 head_correction=None):
        self.root, self.device, self.dtype, self.engram_dir = root, device, dtype, engram_dir
        self.block0_correction = ResidualCorrection.load(block0_correction, device) if block0_correction else None
        self.head_correction = ResidualCorrection.load(head_correction, device) if head_correction else None
        manifest_bytes = (root / "manifest.json").read_bytes()
        self.manifest, self.manifest_size = json.loads(manifest_bytes), len(manifest_bytes)
        config = self.manifest["config"]
        if (config["format"], config["model"], config["revision"]) != ("qwen4-main-8gb-v1", MODEL, REVISION):
            raise ValueError("expected the pinned packed main Qwen4 model")
        if not partial and self.manifest["status"] != "complete":
            raise ValueError("the packed Qwen4 model is still incomplete")
        for name, identity in config["assets"].items():
            if file_fingerprint(root / name) != identity:
                raise ValueError(f"model asset checksum mismatch: {name}")
        self.checked = set()
        self.source_index = json.loads((root / "source.index.json").read_text(encoding="utf-8"))["weight_map"]

    def group(self, name):
        entry = self.manifest["groups"][name]
        path = self.root / (name + ".safetensors")
        if name not in self.checked:
            if file_fingerprint(path) != entry["identity"]:
                raise ValueError(f"packed model checksum mismatch: {name}")
            self.checked.add(name)
        return load_file(str(path)), entry

    def engram_embedding(self, prefix, shape):
        return PLEEmbedding(prefix, self.source_index, self.engram_dir, shape, self.device, self.dtype)

    def verify(self, *, partial=False):
        expected = {}
        for name in self.source_index:
            group = group_for(name)
            if group is not None:
                expected.setdefault(group, set()).add(name)
        groups = self.manifest["groups"]
        if (not partial and groups.keys() != expected.keys()) or not groups.keys() <= expected.keys():
            raise ValueError("main Qwen4 group coverage differs from its source index")
        files, all_tensors, experts = {}, 0, 0
        for group, entry in groups.items():
            if entry["tensors"].keys() != expected[group]:
                raise ValueError(f"main Qwen4 tensor coverage mismatch: {group}")
            path = self.root / (group + ".safetensors")
            identity = file_fingerprint(path)
            if identity != entry["identity"]:
                raise ValueError(f"main Qwen4 group checksum mismatch: {group}")
            files[group] = identity
            all_tensors += len(entry["tensors"])
            with safe_open(str(path), framework="pt", device="cpu") as f:
                routes = sorted(index for key in f.keys() if key.startswith("experts.ids.")
                                for index in f.get_tensor(key).tolist())
                if entry["expert_bank"]:
                    gate = entry["expert_bank"]["tensors"]["gate_up"]
                    if routes != list(range(entry["tensors"][gate]["shape"][0])):
                        raise ValueError(f"main Qwen4 expert coverage mismatch: {group}")
                    experts += len(routes)
                elif routes:
                    raise ValueError(f"unexpected expert bank: {group}")
                for record in entry["tensors"].values():
                    if record["policy"] == "original" and tuple(
                            f.get_slice(record["prefix"] + "weight").get_shape()) != tuple(record["shape"]):
                        raise ValueError(f"main Qwen4 retained tensor shape mismatch: {group}")
        actual = sum(identity["bytes"] for identity in files.values())
        actual += sum(identity["bytes"] for identity in self.manifest["config"]["assets"].values())
        actual += self.manifest_size
        if actual > LIMIT:
            raise ValueError("main Qwen4 checkpoint exceeds the configured byte cap")
        return {"model": MODEL, "revision": REVISION, "status": self.manifest["status"],
                "verified_groups": len(files), "expected_groups": len(expected),
                "verified_tensors": all_tensors, "routed_experts_including_mtp": experts,
                "verified_checkpoint_bytes": actual, "byte_cap": LIMIT}

    def fill(self, module, prefix, fields, entries):
        raw, packed = {}, {}
        for key, target in module.state_dict().items():
            name = prefix + key
            if key.endswith(".ngram_embedding.weight"):
                parts = name.removesuffix(".weight") + ".shard_"
                module.set_submodule(key.removesuffix(".weight"), self.engram_embedding(parts, target.shape))
                continue
            record = entries[name]
            if tuple(record["shape"]) != tuple(target.shape):
                raise ValueError(f"shape mismatch for {name}")
            mode = record["policy"]
            if mode == "expert_vector_6":
                continue
            field_prefix = record["prefix"]
            if mode == "original":
                weight = fields[field_prefix + "weight"]
                raw[key] = weight.to(self.device, self.dtype if weight.dtype == torch.bfloat16 else weight.dtype)
            else:
                names = ("codes", "scales", "table" if mode == "linear_vector_8" else "zeros")
                packed[key.removesuffix(".weight")] = (mode, {k: fields[field_prefix + k].to(self.device) for k in names})
        for key, (mode, state) in packed.items():
            bias = raw.pop(key + ".bias", None)
            restored = VectorLinear(state, bias) if mode == "linear_vector_8" else AffineInt4Linear({**state, "bias": bias})
            module.set_submodule(key, restored)
            raw.update({key + "." + field: value for field, value in restored.state_dict().items()})
        if hasattr(module, "mlp") and any(key.startswith("experts.ids.") for key in fields):
            count = module.mlp.experts.gate_up_proj.shape[0]
            module.mlp.experts = expert_bank(fields, count, self.device)
        module.load_state_dict(raw, assign=True)
        if any(tensor.is_meta for tensor in (*module.parameters(), *module.buffers())):
            raise ValueError(f"uninitialized native state at {prefix}")
        return module.eval()

    def layer(self, config, index):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

        fields, entry = self.group(f"layer-{index:02d}")
        with torch.device("meta"):
            module = Qwen4MoeTextDecoderLayer(config, index)
        module = self.fill(module, TEXT + f"layers.{index}.", fields, entry["tensors"])
        if index == 0 and self.block0_correction is not None:
            return CorrectedBlock(module, self.block0_correction)
        return module

    def model(self, config):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel, Qwen4MoeTextRotaryEmbedding

        with torch.device("meta"):
            model = Qwen4MoeTextModel(config)
        fields, entry = self.group("text-endpoints")
        entries = entry["tensors"]
        prefix = entries[TEXT + "embed_tokens.weight"]["prefix"]
        model.embed_tokens = PackedEmbedding(fields[prefix + "codes"], fields[prefix + "scales"], self.dtype)
        model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config).to(self.device)
        self.fill(model.hyper_connection_mixer, TEXT + "hyper_connection_mixer.", fields, entries)
        model.layers = nn.ModuleList([DiskLayer(self, config, index) for index in range(config.num_hidden_layers)])
        return model.eval()

    def next_token_nll(self, hidden, input_ids):
        fields, entry = self.group("text-endpoints")
        prefix = entry["tensors"]["lm_head.weight"]["prefix"]
        codes, scales = fields[prefix + "codes"], fields[prefix + "scales"]
        targets = input_ids[:, 1:].flatten()
        hidden = hidden[:, :-1].flatten(0, 1)
        if self.head_correction is not None:
            hidden = (hidden.float() + self.head_correction(hidden)).to(hidden.dtype)
        normalizer = torch.full_like(targets, -torch.inf, dtype=torch.float32)
        target_logit = torch.full_like(normalizer, -torch.inf)
        for start in range(0, len(codes), 8192):
            stop = min(start + 8192, len(codes))
            weight = decode_embedding(codes[start:stop].to(self.device), scales[start:stop].to(self.device), self.dtype)
            logits = F.linear(hidden, weight).float()
            normalizer = torch.logaddexp(normalizer, torch.logsumexp(logits, -1))
            match = (targets >= start) & (targets < stop)
            target_logit[match] = logits[match, targets[match] - start]
        return (normalizer - target_logit).mean().item()


class DiskLayer(nn.Module):
    def __init__(self, checkpoint, config, index):
        super().__init__()
        self.checkpoint, self.config, self.index = checkpoint, config, index

    def forward(self, hidden, **kwargs):
        result = self.checkpoint.layer(self.config, self.index)(hidden, **kwargs)
        print(f"Evaluated native text layer {self.index + 1}/{self.config.num_hidden_layers}", flush=True)
        return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("engram-dir", "test-parquet"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--block0-correction", type=Path)
    parser.add_argument("--head-correction", type=Path)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--sequence", type=int, default=128)
    args = parser.parse_args()
    if args.windows < 1 or args.sequence < 2:
        parser.error("expected at least one window with two or more tokens")
    if args.verify_only:
        checkpoint = MainCheckpoint(args.checkpoint, torch.device("cpu"), torch.bfloat16, partial=args.allow_partial)
        result = checkpoint.verify(partial=args.allow_partial)
        atomic_write_json(args.output, result)
        print(result, flush=True)
        return
    if not args.test_parquet or not args.engram_dir:
        parser.error("text evaluation requires --test-parquet and --engram-dir")

    from tokenizers import Tokenizer
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    checkpoint = MainCheckpoint(args.checkpoint, device, dtype, args.engram_dir,
                                block0_correction=args.block0_correction, head_correction=args.head_correction)
    config = Qwen4MoeConfig.from_pretrained(args.checkpoint, local_files_only=True).text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    ids = text_windows(args.test_parquet, tokenizer, args.windows, args.sequence, eos).to(device)
    hidden = checkpoint.model(config)(input_ids=ids, use_cache=False).last_hidden_state
    mean_nll = checkpoint.next_token_nll(hidden, ids)
    if not math.isfinite(mean_nll):
        raise FloatingPointError("packed Qwen4 produced a nonfinite held-out next token score")
    atomic_write_json(args.output, {"model": MODEL, "revision": REVISION,
                                    "manifest": file_fingerprint(args.checkpoint / "manifest.json"),
                                    "corpus": file_fingerprint(args.test_parquet), "execution_dtype": str(dtype),
                                    "targets": args.windows * (args.sequence - 1), "mean_nll": mean_nll,
                                    "perplexity": math.exp(mean_nll)})


if __name__ == "__main__":
    main()
