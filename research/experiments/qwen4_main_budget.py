"""Account for every Qwen4 tensor under the 8 GB main-model research cap."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path

from memory_native.donor.provenance import atomic_write_json
from qwen4_bf16_ranges import MODEL, REVISION, SnapshotRanges


LIMIT = 8_000_000_000
CONTAINER_ALLOWANCE = 8 * 1024**2


def layout(name, shape, source_bytes):
    count = prod(shape)
    if ".ngram_embedding.shard_" in name:
        return "ple", source_bytes
    if name.startswith("model.visual."):
        return "vision", source_bytes
    if ".mlp.experts." in name and len(shape) == 3:
        experts, rows, width = shape
        if width % 16:
            raise ValueError(f"incompatible expert vector geometry: {name}")
        return "expert_vector_6", count * 3 // 16 + experts * rows * 2 + 64 * 4 * 2
    if name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        if shape[1] % 64:
            raise ValueError(f"incompatible embedding geometry: {name}")
        return "embedding_int4", count // 2 + count // 64 * 2
    if len(shape) == 2 and shape[1] % 32 == 0 and count >= 32768 and ".mlp.gate." not in name:
        if "hyper_connection" in name or ".linear_attn.in_proj_z." in name:
            return "linear_vector_8", count // 4 + shape[0] * 2 + 256 * 4 * 2
        return "linear_affine_int4", count // 2 + count // 32 * 3
    return "original", source_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = SnapshotRanges(args.metadata_dir, 12)
    totals = defaultdict(lambda: {"tensors": 0, "parameters": 0, "original_bytes": 0, "candidate_bytes": 0})
    names, groups = set(), defaultdict(dict)
    with ThreadPoolExecutor(max_workers=source.workers) as pool:
        for shard, (_, header) in zip(source.sizes, pool.map(source.header, source.sizes), strict=True):
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if source.index[name] != shard or name in names:
                    raise ValueError(f"ambiguous donor tensor placement: {name}")
                names.add(name)
                shape = entry["shape"]
                first, last = entry["data_offsets"]
                mode, estimate = layout(name, shape, last - first)
                totals[mode]["tensors"] += 1
                totals[mode]["parameters"] += prod(shape)
                totals[mode]["original_bytes"] += last - first
                totals[mode]["candidate_bytes"] += estimate
                if mode == "expert_vector_6":
                    prefix, projection = name.rsplit(".", 1)
                    groups[prefix][projection] = shape
    if names != source.index.keys():
        raise ValueError("donor header coverage is incomplete")
    candidates = [data for key, data in totals.items() if key not in ("ple", "vision")]
    base = sum(data["candidate_bytes"] for data in candidates)
    width_count = set()
    expert_count = 0
    for group in groups.values():
        count, _, width = group["gate_up_proj"]
        down_count, out, _ = group["down_proj"]
        if count != down_count:
            raise ValueError("expert gate and down bank counts differ")
        expert_count += count
        width_count.add(width + out)
    if len(width_count) != 1:
        raise ValueError("correction budget requires equal input and output dimensions across routed banks")
    width_sum = width_count.pop()
    correction_bytes = {str(rank): rank * width_sum * 2 for rank in (3, 4)}
    shared_rank8_bytes = len(groups) * 8 * width_sum * 2
    rank3_total = base + correction_bytes["3"] * expert_count + CONTAINER_ALLOWANCE
    available = LIMIT - CONTAINER_ALLOWANCE - base
    capacity = {rank: min(expert_count, available // size) for rank, size in correction_bytes.items()}
    if min(capacity.values()) < 0:
        raise ValueError("candidate payload alone does not fit the main-model cap")
    atomic_write_json(args.output, {
        "status": "header_estimate", "model": MODEL, "revision": REVISION, "tensor_count": len(names),
        "main_parameter_count": sum(data["parameters"] for data in candidates), "main_cap_bytes": LIMIT,
        "main_candidate_bytes": base, "main_original_tensor_bytes": sum(data["original_bytes"] for data in candidates),
        "container_allowance_bytes": CONTAINER_ALLOWANCE, "routed_experts_including_mtp": expert_count,
        "correction_bytes_per_expert_by_rank": correction_bytes, "correction_capacity_by_rank": capacity,
        "fit_all_rank3_including_allowance_bytes": rank3_total,
        "shared_rank8_all_banks_bytes": shared_rank8_bytes,
        "fit_all_rank3_and_shared_rank8_including_allowance_bytes": rank3_total + shared_rank8_bytes,
        "excluded_ancillary_parts": ["ple", "vision"], "policy": dict(totals),
    })


if __name__ == "__main__":
    main()
