"""Download one official BF16 shard with resumable ranges and verify its SHA256."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path

from memory_native.donor.provenance import file_fingerprint
from qwen4_bf16_ranges import CHUNK_BYTES, SnapshotRanges


def get_shard(source, shard, staging):
    staging = Path(staging).resolve()
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / shard
    size = source.sizes[shard]
    expected = {"bytes": size, "sha256": source.hashes[shard]}
    if target.exists():
        if file_fingerprint(target) != expected:
            raise ValueError(f"staged source shard checksum failed: {target}")
        return target
    ranges = [(offset, min(size, offset + CHUNK_BYTES)) for offset in range(0, size, CHUNK_BYTES)]
    with ThreadPoolExecutor(max_workers=source.workers) as pool:
        def task(span):
            return len(source.read(shard, *span))

        futures = [pool.submit(task, interval) for interval in ranges]
        for count, pending in enumerate(as_completed(futures), 1):
            pending.result()
            if count % 16 == 0 or count == len(ranges):
                print(f"{shard}: cached {count}/{len(ranges)} source ranges", flush=True)
    checksum = hashlib.sha256()
    temporary = target.with_suffix(".assembling")
    with temporary.open("wb") as handle:
        for start, end in ranges:
            payload = source.read(shard, start, end)
            checksum.update(payload)
            handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    if checksum.hexdigest() != expected["sha256"] or temporary.stat().st_size != size:
        raise ValueError(f"assembled source shard checksum failed: {shard}")
    os.replace(temporary, target)
    print(f"Verified BF16 shard {shard} ({size:,} bytes)", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", required=True, type=Path)
    parser.add_argument("--staging-dir", required=True, type=Path)
    parser.add_argument("--shard-number", required=True, type=int)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.shard_number <= 33 or not 1 <= args.workers <= 32:
        parser.error("invalid shard number or worker count")
    source = SnapshotRanges(args.metadata_dir, workers=args.workers, cache_dir=args.staging_dir / "ranges")
    get_shard(source, f"model-{args.shard_number:05d}-of-00033.safetensors", args.staging_dir)


if __name__ == "__main__":
    main()
