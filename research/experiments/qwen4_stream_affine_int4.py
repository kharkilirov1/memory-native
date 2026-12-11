"""Convert official Qwen4 BF16 tensors one verified safetensors shard at a time."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
from time import perf_counter

from filelock import FileLock
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from memory_native.donor.provenance import atomic_write_json, file_fingerprint
from qwen25_affine_int4_budget import pack_affine_int4
from qwen4_bf16_ranges import CHUNK_BYTES, MODEL, REVISION, SnapshotRanges
from qwen4_download_shard import get_shard
from ternary_v2_qwen_budget_reallocation import pack_embedding


BLOCK = r"model\.language_model\.layers\.\d+\."
EXPERT = re.compile(BLOCK + r"mlp\.experts\.(gate_up_proj|down_proj)$")
TEXT_LINEAR = re.compile(BLOCK + r"(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|"
                         r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.shared_expert\.(?:gate|up|down)_proj)\.weight$")
NGRAM = re.compile(BLOCK + r"ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")
GROUP = 32


def policy(name, gate):
    if gate is not None and name.startswith("model.language_model.layers.0.mlp.experts.") and EXPERT.fullmatch(name):
        return "int4-routed"
    if EXPERT.fullmatch(name) or TEXT_LINEAR.fullmatch(name):
        return "int4-uniform"
    if NGRAM.fullmatch(name) or name in {"model.language_model.embed_tokens.weight", "lm_head.weight"}:
        return "int8-row"
    return "original"


def pack_uniform(view, shape, device):
    n, width = shape[-2:]
    if len(shape) not in (2, 3) or width % GROUP:
        raise ValueError(f"unsupported affine INT4 geometry {shape}")
    importance = torch.ones(width, device=device)
    prefix = shape[:-1]
    codes = torch.empty((*prefix, width // 2), dtype=torch.uint8)
    scales = torch.empty((*prefix, width // GROUP), dtype=torch.float16)
    zeros = torch.empty_like(scales, dtype=torch.uint8)
    packed = {"codes": codes.view(-1, width // 2), "scales": scales.view(-1, width // GROUP),
              "zeros": zeros.view(-1, width // GROUP)}
    experts = shape[0] if len(shape) == 3 else 1
    for expert in range(experts):
        for low in range(0, n, 1024):
            high = min(low + 1024, n)
            weight = view[expert, low:high, :] if len(shape) == 3 else view[low:high, :]
            state = pack_affine_int4(weight.to(device), importance, group=GROUP)
            for field, target in packed.items():
                target[expert * n + low:expert * n + high] = state[field]
    return {"codes": codes, "scales": scales, "zeros": zeros}


def pack_rows(view, shape, device):
    if len(shape) != 2 or shape[1] % 64:
        raise ValueError(f"unsupported INT8 row embedding geometry {shape}")
    codes = torch.empty(shape, dtype=torch.int8)
    scales = torch.empty((shape[0], 1), dtype=torch.float16)
    for start in range(0, shape[0], 8192):
        stop = min(shape[0], start + 8192)
        values = pack_embedding(view[start:stop, :].to(device), bits=8)
        codes[start:stop], scales[start:stop] = values["codes"], values["scales"]
    return {"codes": codes, "scales": scales}


def calibrated_bank(gate, name, shape):
    key = "gate_up" if name.endswith("gate_up_proj") else "down"
    if len(gate["experts"]) != shape[0]:
        raise ValueError("native calibration bank has incomplete expert coverage")
    state = {field: torch.stack([expert[key][field] for expert in gate["experts"]])
             for field in ("codes", "scales", "zeros")}
    if tuple(state["codes"].shape) != (*shape[:-1], shape[-1] // 2):
        raise ValueError("native calibration bank shape does not match the BF16 source")
    return state


def write_part(path, tensors):
    temporary = path.with_suffix(".partial")
    save_file(tensors, str(temporary))
    with safe_open(str(temporary), framework="pt") as check:
        if sorted(check.keys()) != sorted(tensors):
            raise ValueError(f"incomplete packed tensor validation: {path}")
        for name, tensor in tensors.items():
            if tuple(check.get_slice(name).get_shape()) != tuple(tensor.shape):
                raise ValueError(f"packed shape mismatch in {path}")
    with temporary.open("r+b") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prune_verified_source(source, raw_file):
    shard = raw_file.name
    size = source.sizes[shard]
    roots = (raw_file.parent.resolve(), source.cache.resolve())
    files = [raw_file]
    files.extend(source.cache / f"{shard}.{start}-{min(size, start + CHUNK_BYTES)}.bin"
                 for start in range(0, size, CHUNK_BYTES))
    for index, path in enumerate(files):
        expected_root = roots[0] if index == 0 else roots[1]
        if path.is_symlink() or path.resolve().parent != expected_root:
            raise ValueError(f"refusing to delete a path outside the owned staging cache: {path}")
    for path in files:
        path.unlink(missing_ok=True)
    print(f"Released verified BF16 staging data for {shard}", flush=True)


def check_outputs(root, report):
    for entry in report["tensors"].values():
        part = root / entry["path"]
        if file_fingerprint(part) != entry["identity"]:
            raise ValueError(f"packed output integrity check failed: {part}")


def convert_shard(source, shard, staging, output, device, gate):
    part_dir = output / Path(shard).stem
    part_dir.mkdir(parents=True, exist_ok=True)
    journal = part_dir / "shard.json"
    if journal.exists():
        report = json.loads(journal.read_text(encoding="utf-8"))
        if report["source_sha256"] != source.hashes[shard]:
            raise ValueError("source shard changed since the journal was written")
        check_outputs(output, report)
        if report["status"] == "complete":
            return report
    else:
        report = {"status": "running", "source_sha256": source.hashes[shard], "tensors": {}}
    expected = {name for name, owner in source.index.items() if owner == shard}
    raw = get_shard(source, shard, staging)
    with safe_open(str(raw), framework="pt", device="cpu") as original:
        if set(original.keys()) != expected:
            raise ValueError(f"source index coverage mismatch in {shard}")
        ordered = sorted(expected)
        for index, name in enumerate(ordered):
            mode = policy(name, gate)
            if name in report["tensors"]:
                if report["tensors"][name]["policy"] != mode:
                    raise ValueError(f"policy changed when resuming {name}")
                continue
            view = original.get_slice(name)
            shape = tuple(view.get_shape())
            if mode == "int4-routed":
                tensors = calibrated_bank(gate, name, shape)
            elif mode == "int4-uniform":
                tensors = pack_uniform(view, shape, device)
            elif mode == "int8-row":
                tensors = pack_rows(view, shape, device)
            else:
                tensors = {"weight": original.get_tensor(name)}
            target = part_dir / f"tensor_{index:04d}.safetensors"
            write_part(target, tensors)
            report["tensors"][name] = {"path": target.relative_to(output).as_posix(), "policy": mode,
                                       "source_shape": list(shape), "source_dtype": view.get_dtype(),
                                       "identity": file_fingerprint(target),
                                       "tensor_bytes": sum(tensor.nbytes for tensor in tensors.values())}
            atomic_write_json(journal, report)
            print(f"{shard}: {len(report['tensors'])}/{len(ordered)} {mode} {name}", flush=True)
    if set(report["tensors"]) != expected:
        raise ValueError(f"incomplete packed shard {shard}")
    check_outputs(output, report)
    report["status"] = "complete"
    atomic_write_json(journal, report)
    return report


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata-dir", "staging-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--layer0-bank", type=Path)
    parser.add_argument("--max-shards", type=int, default=33)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--delete-staging", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.max_shards <= 33 or not 1 <= args.workers <= 32:
        parser.error("invalid shard or worker count")
    staging, output = args.staging_dir.resolve(), args.output_dir.resolve()
    if staging == output or staging in output.parents or output in staging.parents:
        parser.error("staging and packed outputs must use separate directories")
    output.mkdir(parents=True, exist_ok=True)
    source = SnapshotRanges(args.metadata_dir, args.workers, cache_dir=staging / "ranges")
    gate = None
    if args.layer0_bank is not None:
        gate = torch.load(args.layer0_bank, map_location="cpu", weights_only=True)
        if (gate["format"], gate["model"], gate["revision"], gate["layer"]) != (
                "qwen4-affine-int4-expert-bank-v1", MODEL, REVISION, 0):
            parser.error("layer-0 calibration bank is incompatible with this donor")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = perf_counter()
    journal = output / "manifest.json"
    config = {"format": "qwen4-affine-stream-v1", "model": MODEL, "revision": REVISION,
              "layer0_bank": None if gate is None else file_fingerprint(args.layer0_bank), "group": GROUP}
    with FileLock(output / ".stream.lock", timeout=0):
        if journal.exists():
            final = json.loads(journal.read_text(encoding="utf-8"))
            if final["config"] != config:
                raise ValueError("cannot resume with different conversion options")
        else:
            final = {"config": config, "status": "running", "shards": {}, "tensors": {}}
        for shard in sorted(source.sizes)[:args.max_shards]:
            needed = source.sizes[shard] * 2 + 512 * 1024**2
            if shard not in final["shards"] and not (staging / shard).exists() and shutil.disk_usage(staging.parent).free < needed:
                raise OSError(f"not enough disk for the next source shard ({needed:,} bytes of working space)")
            converted = convert_shard(source, shard, staging, output, device, gate)
            final["shards"][shard] = {"source_sha256": converted["source_sha256"],
                                      "tensors": len(converted["tensors"])}
            final["tensors"].update(converted["tensors"])
            final["status"] = "complete" if final["tensors"].keys() == source.index.keys() else "running"
            final["packed_tensor_bytes"] = sum(item["tensor_bytes"] for item in final["tensors"].values())
            final["elapsed_seconds_current_run"] = perf_counter() - started
            atomic_write_json(journal, final)
            if args.delete_staging:
                prune_verified_source(source, staging / shard)
            print(f"Verified {len(final['shards'])}/33 shards, {len(final['tensors'])}/{len(source.index)} tensors", flush=True)


if __name__ == "__main__":
    main()
