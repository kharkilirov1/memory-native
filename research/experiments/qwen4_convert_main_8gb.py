"""Convert every main Qwen4 block into a resumable, capped mixed-vector checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

from filelock import FileLock
import torch

from memory_native.donor.provenance import atomic_write_json, file_fingerprint
from qwen25_affine_int4_budget import pack_affine_int4
from qwen4_bf16_ranges import CHUNK_BYTES, MODEL, REVISION, SnapshotRanges
from qwen4_main_budget import LIMIT, layout
from qwen4_stream_affine_int4 import write_part
from qwen4_vector_budget_gate import decode, encode, fit_table, state_bytes
from ternary_v2_qwen_budget_reallocation import pack_embedding


PROJECTIONS = {"gate_up": "gate_up_proj", "down": "down_proj"}
TEXT = "model.language_model."


def group_for(name):
    if ".ngram_embedding.shard_" in name or name.startswith("model.visual."):
        return None
    if name.startswith(TEXT + "layers."):
        return f"layer-{int(name.split('.')[3]):02d}"
    if name.startswith("mtp."):
        return "mtp"
    if name.startswith(TEXT) or name == "lm_head.weight":
        return "text-endpoints"
    raise ValueError(f"cannot place source tensor {name}")


def packed_weight(weight, policy, device):
    if policy == "original":
        return {"weight": weight}
    chunks = weight.split(2048)
    importance = torch.ones(weight.shape[1], device=device)
    if policy == "linear_vector_8":
        codebook = fit_table(weight.to(device).unsqueeze(0), 84, bits=8, samples_per_expert=1024, iterations=12)
        packed = [encode(part.to(device), codebook, refit_scale=True) for part in chunks]
        return {"table": codebook.cpu(), **{field: torch.cat([part[field].cpu() for part in packed])
                                            for field in ("codes", "scales")}}
    if policy == "embedding_int4":
        packed = [pack_embedding(part.to(device), bits=4) for part in chunks]
        fields = ("codes", "scales")
    elif policy == "linear_affine_int4":
        packed = [pack_affine_int4(part.to(device), importance) for part in chunks]
        fields = ("codes", "scales", "zeros")
    else:
        raise ValueError(f"invalid standalone tensor policy {policy}")
    return {field: torch.cat([part[field] for part in packed]) for field in fields}


def mixed_weight_bank(matrices, base_cap):
    """Allocate 5- and 8-bit four-weight vectors by BF16 reconstruction gain."""
    codebooks = {mode: {key: fit_table(value, 44 + index, mode)
                        for index, (key, value) in enumerate(matrices.items())} for mode in (5, 8)}
    lower, higher, gains = [], [], []
    for expert in range(len(matrices["gate_up"])):
        lo, hi = {"mode": 5}, {"mode": 8}
        gain = 0.0
        for name, values in matrices.items():
            weight = values[expert]
            losses = []
            for mode, entry in ((5, lo), (8, hi)):
                table = codebooks[mode][name]
                packed = encode(weight, table, refit_scale=True)
                entry[name] = packed
                visible = decode(packed, table, weight.dtype)
                losses.append(float((weight.float() - visible.float()).square().sum()))
            gain += losses[0] - losses[1]
        lower.append(lo)
        higher.append(hi)
        gains.append(gain)
    table_bytes = sum(table.nbytes for group in codebooks.values() for table in group.values())
    total = table_bytes + sum(state_bytes(expert) for expert in lower)
    for index in sorted(range(len(gains)), key=gains.__getitem__, reverse=True):
        delta = state_bytes(higher[index]) - state_bytes(lower[index])
        if gains[index] > 0 and total + delta <= base_cap:
            lower[index] = higher[index]
            total += delta
    if total > base_cap:
        raise ValueError("mixed expert bank exceeded its capped storage")
    return {"experts": lower, "tables": codebooks, "shared": None}


def flatten_bank(bank):
    fields = {}
    for mode, tables in bank["tables"].items():
        fields.update({f"experts.table.{mode}.{key}": table.cpu() for key, table in tables.items()})
    experts = bank["experts"]
    for mode in sorted({expert["mode"] for expert in experts}, key=str):
        ids = [index for index, expert in enumerate(experts) if expert["mode"] == mode]
        fields[f"experts.ids.{mode}"] = torch.tensor(ids, dtype=torch.int16)
        for projection in PROJECTIONS:
            for field, tensor in experts[ids[0]][projection].items():
                if tensor is not None:
                    fields[f"experts.{mode}.{projection}.{field}"] = torch.stack(
                        [experts[index][projection][field] for index in ids]).cpu()
    ids = [index for index, expert in enumerate(experts) if "residual" in expert]
    if ids:
        fields["experts.repair.ids"] = torch.tensor(ids, dtype=torch.int16)
        for field in ("left", "right"):
            fields[f"experts.repair.{field}"] = torch.stack([experts[index]["residual"][field] for index in ids]).cpu()
    if bank["shared"] is not None:
        fields.update({f"experts.shared.{key}": state.cpu() for key, state in bank["shared"].items()})
    return fields


def clear_verified_ranges(directory):
    root = directory.resolve()
    files = list(directory.glob("model-*-of-*.safetensors.*-*.bin"))
    if any(path.is_symlink() or path.resolve().parent != root for path in files):
        raise ValueError(f"range cache contains a path outside its assigned directory: {directory}")
    for path in files:
        path.unlink(missing_ok=True)


def tensor_identity(weight):
    return hashlib.sha256(memoryview(weight.reshape(-1).view(torch.uint8).numpy()).cast("B")).hexdigest()


def prefetch_group(group, names, source):
    requested = set()
    for name in names:
        shard, start, stop, *_ = source.spec(name)
        requested.update((shard, pos, min(pos + CHUNK_BYTES, stop)) for pos in range(start, stop, CHUNK_BYTES))
    missing = []
    for shard, start, stop in requested:
        path = source.cache / f"{shard}.{start}-{stop}.bin"
        if not path.is_file() or path.stat().st_size != stop - start:
            missing.append((shard, start, stop))
    if not missing:
        return
    missing.sort(key=lambda item: item[2] - item[1], reverse=True)
    total = sum(stop - start for _, start, stop in missing)
    started = perf_counter()

    def cache_part(part):
        return len(source.read(*part))

    transferred = 0
    with ThreadPoolExecutor(max_workers=source.workers) as pool:
        for index, job in enumerate(as_completed([pool.submit(cache_part, part) for part in missing]), 1):
            transferred += job.result()
            if index % 16 == 0 or index == len(missing):
                print(f"{group} downloaded {transferred:,}/{total:,} BF16 bytes "
                      f"({perf_counter() - started:.1f} sec)", flush=True)


def prepare_group(group, names, source, staging, *, calibrated=False):
    if staging.is_symlink() or staging.resolve().parent != staging.parent:
        raise ValueError(f"unexpected staging location: {staging}")
    reader = source if calibrated else SnapshotRanges(source.metadata, source.workers, cache_dir=staging)
    reader.header = source.header
    if calibrated:
        names = [name for name in names if ".mlp.experts." not in name]
    prefetch_group(group, names, reader)
    return reader


def convert_group(group, names, staging_source, device, calibrated):
    expert_names = {key: name for name in names for key, suffix in PROJECTIONS.items()
                    if name.endswith(f".mlp.experts.{suffix}")}
    skip_source = set(expert_names.values()) if calibrated is not None else set()
    packed, entries, matrices, bank_cap = {}, {}, {}, 0
    for index, name in enumerate(names):
        _, start, stop, shape, dtype = staging_source.spec(name)
        policy, allowed_bytes = layout(name, shape, stop - start)
        record = {"policy": policy, "shape": list(shape), "dtype": str(dtype)}
        entries[name] = record
        if policy == "expert_vector_6":
            bank_cap += allowed_bytes
        if name in skip_source:
            continue
        raw = staging_source.tensor(name)
        record["source_tensor_sha256"] = tensor_identity(raw)
        if policy == "expert_vector_6":
            key = next(key for key, other in expert_names.items() if other == name)
            matrices[key] = raw.to(device)
        else:
            fields = packed_weight(raw, policy, device)
            field_prefix = f"tensor.{index:04d}."
            packed.update({field_prefix + key: value for key, value in fields.items()})
            record["prefix"] = field_prefix
        print(f"{group} {index + 1}/{len(names)} {policy} {name}", flush=True)
    bank_summary = None
    if expert_names:
        bank = calibrated if calibrated is not None else mixed_weight_bank(matrices, bank_cap)
        fields = flatten_bank(bank)
        packed.update(fields)
        bank_summary = {"calibration": "native_routing_then_recovery" if calibrated is not None else "bf16_weight_error",
                        "tensors": expert_names, "expert_modes": dict(Counter(str(expert["mode"]) for expert in bank["experts"])),
                        "expert_repairs": sum("residual" in expert for expert in bank["experts"]),
                        "shared_repair": bank["shared"] is not None,
                        "payload_bytes": sum(t.nbytes for t in fields.values())}
    return packed, entries, bank_summary


def snapshot_assets(source, target):
    files = {"config.json": source / "config.json", "source.index.json": source / "model.safetensors.index.json",
             "tokenizer.json": source / "tokenizer-compat" / "tokenizer.json"}
    for name, path in files.items():
        destination = target / name
        identity = file_fingerprint(path)
        if not destination.exists():
            temporary = destination.with_suffix(".partial")
            shutil.copyfile(path, temporary)
            temporary.replace(destination)
        if file_fingerprint(destination) != identity:
            raise ValueError(f"snapshot asset checksum mismatch: {destination}")
    return {name: file_fingerprint(target / name) for name in files}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("metadata-dir", "staging-dir", "output-dir", "layer0-bank"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--groups", type=int, default=42)
    parser.add_argument("--lookahead", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or not 1 <= args.groups <= 42:
        parser.error("invalid worker or group count")
    staging, output = args.staging_dir.resolve(), args.output_dir.resolve()
    if staging == output or staging in output.parents or output in staging.parents:
        parser.error("staging and output must use independent directories")
    stage_marker = staging / ".qwen4-main-stage.json"
    if not stage_marker.exists():
        atomic_write_json(stage_marker, {"model": MODEL, "revision": REVISION})
    if json.loads(stage_marker.read_text(encoding="utf-8")) != {"model": MODEL, "revision": REVISION}:
        parser.error("staging was assigned to a different donor")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    source = SnapshotRanges(args.metadata_dir.resolve(), args.workers)
    groups = {}
    for name in sorted(source.index):
        group = group_for(name)
        if group is not None:
            groups.setdefault(group, []).append(name)
    if set(groups) != {"text-endpoints", "mtp", *(f"layer-{index:02d}" for index in range(40))}:
        raise ValueError("pinned Qwen4 main model group coverage changed")
    bank_identity = file_fingerprint(args.layer0_bank)
    with FileLock(output / ".conversion.lock", timeout=0), ThreadPoolExecutor(max_workers=1) as lookahead:
        assets = snapshot_assets(args.metadata_dir, output)
        ids = {"format": "qwen4-main-8gb-v1", "model": MODEL, "revision": REVISION, "byte_cap": LIMIT,
               "source_shard_sha256": source.hashes, "layer0_bank": bank_identity, "assets": assets}
        journal = output / "manifest.json"
        manifest = {"config": ids, "status": "running", "groups": {}}
        if journal.exists():
            manifest = json.loads(journal.read_text(encoding="utf-8"))
            if manifest["config"] != ids:
                raise ValueError("cannot resume with changed format or calibration assets")
        for group, entry in manifest["groups"].items():
            if file_fingerprint(output / (group + ".safetensors")) != entry["identity"]:
                raise ValueError(f"committed group has a checksum mismatch: {group}")
        order = [*(f"layer-{index:02d}" for index in range(40)), "mtp", "text-endpoints"]
        pending = None
        for index, group in enumerate(order[:args.groups]):
            group_staging = staging / group
            if group_staging.is_symlink() or group_staging.resolve().parent != staging:
                raise ValueError(f"unexpected staging location: {group_staging}")
            if group in manifest["groups"]:
                clear_verified_ranges(group_staging)
                continue
            calibrated = None
            if group == "layer-00":
                calibrated = torch.load(args.layer0_bank, map_location="cpu", weights_only=True)
                if (calibrated["format"], calibrated["revision"], calibrated["model"], calibrated["layer"]) != (
                        "qwen4-mixed-vq4-v1", REVISION, MODEL, 0):
                    raise ValueError("layer-0 bank is incompatible with the pinned donor")
            if pending is None:
                reader = prepare_group(group, groups[group], source, group_staging, calibrated=calibrated is not None)
            else:
                reader = pending.result()
                pending = None
            if args.lookahead and index + 1 < args.groups and shutil.disk_usage(staging).free >= 6 * 1024**3:
                next_group = order[index + 1]
                if next_group not in manifest["groups"]:
                    pending = lookahead.submit(prepare_group, next_group, groups[next_group], source, staging / next_group)
            fields, entries, bank = convert_group(group, groups[group], reader, device, calibrated)
            target = output / (group + ".safetensors")
            write_part(target, fields)
            physical_size = target.stat().st_size
            if physical_size >= LIMIT:
                raise ValueError(f"invalid main model group size {physical_size}")
            manifest["groups"][group] = {"tensors": entries, "expert_bank": bank, "identity": file_fingerprint(target),
                                          "payload_bytes": sum(t.nbytes for t in fields.values())}
            entire_files = sum(entry["identity"]["bytes"] for entry in manifest["groups"].values())
            entire_files += sum(asset["bytes"] for asset in assets.values())
            if entire_files + 1024 * 1024 > LIMIT:
                raise ValueError("packed files plus manifest reserve exceeded the 8 GB cap")
            manifest["verified_bytes_excluding_manifest"] = entire_files
            manifest["status"] = "complete" if set(manifest["groups"]) == set(groups) else "running"
            atomic_write_json(journal, manifest)
            clear_verified_ranges(group_staging)
            print(f"Committed {group} ({len(manifest['groups'])}/42 groups, {entire_files:,} durable bytes)", flush=True)
            del fields
        if manifest["status"] == "complete":
            actual = manifest["verified_bytes_excluding_manifest"] + journal.stat().st_size
            if actual > LIMIT:
                raise ValueError(f"final main model has {actual:,} bytes and exceeds its cap")
            print(f"Complete main model: {actual:,} bytes with manifest and assets", flush=True)


if __name__ == "__main__":
    main()
