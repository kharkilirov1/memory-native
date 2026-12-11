"""Collect native BF16 routes for all Qwen4 decoder blocks on a suitable host."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from qwen4_affine_int4_expert_pilot import DATA_REVISION, text_windows
from qwen4_bf16_ranges import MODEL, REVISION, SnapshotRanges
from ternary_v2_qwen_full_t4_gate import eval_model


def validate_local_snapshot(path, metadata):
    source = SnapshotRanges(metadata)
    for name in ("config.json", "model.safetensors.index.json"):
        if file_fingerprint(path / name) != file_fingerprint(metadata / name):
            raise ValueError(f"local {name} differs from the pinned source")
    for shard, expected in source.sizes.items():
        if (path / shard).stat().st_size != expected:
            raise ValueError(f"incomplete BF16 shard {shard}")
    return source


def collect(model, windows, device):
    layers = model.model.language_model.layers
    if len(layers) != 40:
        raise ValueError(f"expected 40 Qwen4 text layers, received {len(layers)}")
    parts = {index: [] for index in range(len(layers))}
    with ExitStack() as hooks:
        for index, layer in enumerate(layers):
            def record(_module, inputs, key=index):
                hidden, routes, scores = inputs
                if hidden.dtype != torch.bfloat16 or routes.shape != scores.shape or routes.shape[-1] != 8:
                    raise ValueError(f"unexpected BF16 routed inputs in layer {key}")
                parts[key].append(tuple(tensor.detach().to("cpu", copy=True) for tensor in inputs))

            hooks.enter_context(layer.mlp.experts.register_forward_pre_hook(record))
        for index, window in enumerate(windows):
            model(input_ids=window.unsqueeze(0).to(device), use_cache=False)
            if (index + 1) % 4 == 0:
                print(f"Captured native 40-layer routes for {index + 1}/{len(windows)} windows", flush=True)
    captures = {index: tuple(torch.cat(group) for group in zip(*values, strict=True))
                for index, values in parts.items()}
    if any(hidden.shape != (windows.numel(), 2048) for hidden, _, _ in captures.values()):
        raise ValueError("routing captures do not cover all input tokens")
    return captures


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot-dir", "metadata-dir", "corpus-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--input-device", default="cuda:0")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-memory", help='JSON, for example {"0":"40GiB","cpu":"120GiB"}')
    parser.add_argument("--offload-dir", type=Path)
    parser.add_argument("--fit-windows", type=int, default=32)
    parser.add_argument("--selection-windows", type=int, default=8)
    parser.add_argument("--test-windows", type=int, default=32)
    args = parser.parse_args()
    if min(args.fit_windows, args.selection_windows, args.test_windows) < 1:
        parser.error("all window counts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = validate_local_snapshot(args.snapshot_dir, args.metadata_dir)

    from tokenizers import Tokenizer
    from transformers import AutoModelForMultimodalLM, __version__ as transformers_version

    tokenizer_file = args.metadata_dir / "tokenizer-compat" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    config = json.loads((args.metadata_dir / "config.json").read_text(encoding="utf-8"))["text_config"]
    eos = config["eos_token_id"]
    eos = eos[0] if isinstance(eos, list) else eos
    train_file, test_file = args.corpus_dir / "train.parquet", args.corpus_dir / "validation.parquet"
    train = text_windows(train_file, tokenizer, args.fit_windows + args.selection_windows, 128, eos)
    test = text_windows(test_file, tokenizer, args.test_windows, 128, eos)
    windows = [tuple(row.tolist()) for row in torch.cat((train, test))]
    if len(windows) != len(set(windows)):
        raise ValueError("overlapping token windows")
    options = {}
    if args.max_memory:
        options["max_memory"] = {int(key) if key.isdecimal() else key: value
                                 for key, value in json.loads(args.max_memory).items()}
    if args.offload_dir:
        options["offload_folder"] = str(args.offload_dir)
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForMultimodalLM.from_pretrained(args.snapshot_dir, dtype=torch.bfloat16,
                                                     local_files_only=True, device_map=args.device_map,
                                                     **options).eval()
    captures = collect(model, train, args.input_device)
    train_boundary = args.fit_windows * train.shape[1]
    records = {}
    for layer, parts in captures.items():
        file = args.output_dir / f"layer_{layer:02d}.pt"
        atomic_torch_save(file, {"fit": tuple(array[:train_boundary] for array in parts),
                                 "selection": tuple(array[train_boundary:] for array in parts)})
        records[str(layer)] = {"file": file.name, **file_fingerprint(file)}
    baseline, _ = eval_model(model, [item.unsqueeze(0) for item in test], args.input_device)
    atomic_torch_save(args.output_dir / "test_windows.pt", test)
    atomic_write_json(args.output_dir / "manifest.json", {
        "status": "complete", "model": MODEL, "revision": REVISION, "transformers": transformers_version,
        "dataset_revision": DATA_REVISION, "training_parquet": file_fingerprint(train_file),
        "test_parquet": file_fingerprint(test_file), "tokenizer": file_fingerprint(tokenizer_file),
        "fit_tokens": train_boundary, "selection_tokens": train.numel() - train_boundary,
        "source_index": file_fingerprint(args.metadata_dir / "model.safetensors.index.json"),
        "source_shards": len(source.sizes), "layers": records, "bf16_baseline": baseline,
        "test_windows": file_fingerprint(args.output_dir / "test_windows.pt"),
    })


if __name__ == "__main__":
    main()
