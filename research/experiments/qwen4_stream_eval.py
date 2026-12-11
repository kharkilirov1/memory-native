"""Evaluate the packed Qwen4 text graph with one decoder block on the GPU at a time."""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from qwen4_affine_int4_expert_pilot import DATA_REVISION, text_windows
from qwen4_affine_int4_routed_block import PackedQwen4Experts
from qwen4_bf16_ranges import MODEL, REVISION


PREFIX = "model.language_model."


class DiskEmbedding(nn.Module):
    """Index CPU-mapped INT8 shards and transfer only the requested rows."""

    def __init__(self, parts, width, device, dtype):
        super().__init__()
        self.parts = parts
        self.width = width
        self.register_buffer("weight", torch.empty(0, device=device, dtype=dtype), persistent=False)

    def forward(self, ids):
        unique, inverse = torch.unique(ids.cpu().flatten(), sorted=True, return_inverse=True)
        rows = torch.empty((len(unique), self.width), dtype=self.weight.dtype)
        boundaries = torch.searchsorted(unique, torch.tensor([stop for stop, _ in self.parts])).tolist()
        if len(unique) and (unique[0] < 0 or boundaries[-1] != len(unique)):
            raise IndexError("packed embedding lookup is outside the vocabulary")
        start, first = 0, 0
        for (stop, path), last in zip(self.parts, boundaries, strict=True):
            if last > first:
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    local = unique[first:last] - start
                    codes = f.get_tensor("codes")[local]
                    scales = f.get_tensor("scales")[local]
                    rows[first:last] = codes.float() * scales.float()
            start, first = stop, last
        return rows[inverse].reshape(*ids.shape, self.width).to(ids.device)


class PackedText:
    def __init__(self, packed_dir, metadata_dir, device, dtype):
        root = Path(packed_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.entries = manifest["tensors"]
        source_index = json.loads((metadata_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        if (manifest["status"] != "complete" or set(self.entries) != set(source_index["weight_map"])
                or manifest["config"]["model"] != MODEL or manifest["config"]["revision"] != REVISION
                or manifest["config"]["format"] != "qwen4-affine-stream-v1" or manifest["config"]["group"] != 32):
            raise ValueError("expected a complete packed Qwen4 snapshot of the pinned donor")
        self.root, self.device, self.dtype = root.resolve(), device, dtype
        self.verified = set()
        self.ngram = defaultdict(list)
        for name in self.entries:
            if name.startswith(PREFIX) and ".ngram_embedding.shard_" in name:
                parent, suffix = name.split(".shard_")
                self.ngram[parent + ".weight"].append((int(suffix.removesuffix(".weight")), name))

    def path(self, name):
        entry = self.entries[name]
        path = (self.root / entry["path"]).resolve()
        if self.root not in path.parents:
            raise ValueError(f"packed tensor is outside the snapshot: {name}")
        if name not in self.verified:
            if file_fingerprint(path) != entry["identity"]:
                raise ValueError(f"packed tensor checksum mismatch: {name}")
            self.verified.add(name)
        return path

    def rows(self, name, shape, order=None):
        names = [name] if order is None else [key for _, key in order]
        if order is not None and [index for index, _ in order] != list(range(len(order))):
            raise ValueError("noncontiguous packed n-gram shard numbers")
        count, parts = 0, []
        for key in names:
            entry = self.entries[key]
            rows, width = entry["source_shape"]
            if entry["policy"] != "int8-row" or width != shape[1]:
                raise ValueError(f"invalid rowwise embedding layout: {key}")
            count += rows
            parts.append((count, self.path(key)))
        if count != shape[0]:
            raise ValueError(f"packed embeddings have the wrong number of rows: {name}")
        return DiskEmbedding(parts, shape[1], self.device, self.dtype)

    def fill(self, module, prefix):
        raw, affine, expert_parts = {}, {}, {}
        for key, tensor in module.state_dict().items():
            name = prefix + key
            if name in self.ngram:
                module.set_submodule(key.removesuffix(".weight"),
                                     self.rows(name, tensor.shape, sorted(self.ngram[name])))
                continue
            entry = self.entries[name]
            if tuple(entry["source_shape"]) != tuple(tensor.shape):
                raise ValueError(f"native Qwen4 tensor shape mismatch: {name}")
            fields = load_file(str(self.path(name)))
            mode = entry["policy"]
            if mode == "original":
                weight = fields["weight"]
                raw[key] = weight.to(self.device, self.dtype if weight.dtype == torch.bfloat16 else weight.dtype)
            elif mode.startswith("int4-"):
                if key.startswith("mlp.experts."):
                    expert_parts[key.removeprefix("mlp.experts.").removesuffix("_proj")] = fields
                else:
                    affine[key.removesuffix(".weight")] = fields
            else:
                raise ValueError(f"unsupported packed module tensor: {name} ({mode})")
        for key, fields in affine.items():
            bias = raw.pop(key + ".bias", None)
            layer = AffineInt4Linear({**fields, "bias": bias}).to(self.device)
            module.set_submodule(key, layer)
            raw.update({f"{key}.{field}": value for field, value in layer.state_dict().items()})
        if expert_parts:
            gate, down = expert_parts["gate_up"], expert_parts["down"]
            bank = [{"gate_up": {key: array[index] for key, array in gate.items()},
                     "down": {key: array[index] for key, array in down.items()}}
                    for index in range(gate["codes"].shape[0])]
            module.mlp.experts = PackedQwen4Experts(bank).to(self.device)
            raw.update({f"mlp.experts.{key}": value for key, value in module.mlp.experts.state_dict().items()})
        module.load_state_dict(raw, assign=True)
        if any(tensor.is_meta for tensor in (*module.parameters(), *module.buffers())):
            raise ValueError(f"uninitialized tensors in native Qwen4 module {prefix}")
        return module.eval()

    def model(self, config):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel, Qwen4MoeTextRotaryEmbedding

        with torch.device("meta"):
            model = Qwen4MoeTextModel(config)
        model.embed_tokens = self.rows(PREFIX + "embed_tokens.weight", model.embed_tokens.weight.shape)
        model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config).to(self.device)
        self.fill(model.hyper_connection_mixer, PREFIX + "hyper_connection_mixer.")
        model.layers = nn.ModuleList([DiskBlock(self, config, index) for index in range(config.num_hidden_layers)])
        return model.eval()

    def loss(self, hidden, targets):
        name = "lm_head.weight"
        entry = self.entries[name]
        count, width = entry["source_shape"]
        if entry["policy"] != "int8-row" or width != hidden.shape[-1]:
            raise ValueError("expected a separate rowwise INT8 language model head")
        hidden, targets = hidden[:, :-1].flatten(0, 1), targets[:, 1:].flatten()
        normalizer = torch.full_like(targets, -torch.inf, dtype=torch.float32)
        target_logit = torch.full_like(normalizer, -torch.inf)
        with safe_open(str(self.path(name)), framework="pt", device="cpu") as f:
            codes, scales = f.get_slice("codes"), f.get_slice("scales")
            for start in range(0, count, 8192):
                stop = min(start + 8192, count)
                weight = codes[start:stop].to(self.device).float() * scales[start:stop].to(self.device).float()
                logits = F.linear(hidden, weight.to(hidden.dtype)).float()
                normalizer = torch.logaddexp(normalizer, torch.logsumexp(logits, dim=-1))
                match = (targets >= start) & (targets < stop)
                target_logit[match] = logits[match, targets[match] - start]
        return (normalizer - target_logit).mean().item()


class DiskBlock(nn.Module):
    def __init__(self, snapshot, config, index):
        super().__init__()
        self.snapshot, self.config, self.index = snapshot, config, index

    def forward(self, hidden, **kwargs):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(self.config, self.index)
        self.snapshot.fill(layer, f"{PREFIX}layers.{self.index}.")
        hidden = layer(hidden, **kwargs)
        print(f"Evaluated decoder layer {self.index + 1}/{self.config.num_hidden_layers}", flush=True)
        return hidden


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("packed-dir", "metadata-dir", "test-parquet", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--sequence", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    args = parser.parse_args()
    if args.windows < 1 or args.sequence < 2:
        parser.error("evaluation needs at least one window and two tokens")

    from tokenizers import Tokenizer
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    dtype = torch.bfloat16 if args.dtype != "fp16" else torch.float16
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if args.dtype == "auto" and not torch.cuda.is_bf16_supported(including_emulation=False):
            dtype = torch.float16
    config = Qwen4MoeConfig.from_pretrained(args.metadata_dir, local_files_only=True).text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    snapshot = PackedText(args.packed_dir, args.metadata_dir, device, dtype)
    tokenizer_path = args.metadata_dir / "tokenizer-compat" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    tokens = text_windows(args.test_parquet, tokenizer, args.windows, args.sequence, eos).to(device)
    model = snapshot.model(config)
    hidden = model(input_ids=tokens, use_cache=False).last_hidden_state
    mean_nll = snapshot.loss(hidden, tokens)
    if not math.isfinite(mean_nll):
        raise FloatingPointError("packed Qwen4 returned a nonfinite held-out score")
    atomic_write_json(args.output, {"model": MODEL, "revision": REVISION, "dataset_revision": DATA_REVISION,
                                    "manifest": file_fingerprint(args.packed_dir / "manifest.json"),
                                    "tokenizer": file_fingerprint(tokenizer_path),
                                    "held_out": file_fingerprint(args.test_parquet),
                                    "execution_dtype": str(dtype),
                                    "mean_nll": mean_nll, "perplexity": math.exp(mean_nll),
                                    "targets": args.windows * (args.sequence - 1)})


if __name__ == "__main__":
    main()
