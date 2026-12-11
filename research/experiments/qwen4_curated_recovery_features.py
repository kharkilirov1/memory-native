"""Cache frozen Qwen4 features at matched answer positions in the curated corpus."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from safetensors.torch import save_file
import torch

from memory_native.donor.provenance import atomic_write_json, file_fingerprint
from qwen4_sparse_engram_ppl import EvaluationCheckpoint, ExactRows, Qwen4MoeConfig, REVISION, SnapshotRanges, load_rows, physical_rows, required_engram


def pilot_samples(corpus, per_subject):
    topics = defaultdict(list)
    for sample in corpus["segments"]:
        topics[sample["subject"]].append(sample)
    chosen = []
    for values in topics.values():
        values = sorted(values, key=lambda sample: (len(sample["ids"]), sample["name"]))[:per_subject]
        for index, sample in enumerate(values):
            chosen.append({**sample, "split": "selection" if index == 0 else "fit"})
    return chosen


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint", "source", "corpus", "cache-dir", "output-dir", "block0-correction"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--local-shards", type=Path)
    parser.add_argument("--workers", type=int, default=36)
    parser.add_argument("--per-subject", type=int, default=3)
    parser.add_argument("--positions", type=int, default=384)
    parser.add_argument("--batch", type=int, default=3)
    args = parser.parse_args()
    if not 2 <= args.per_subject <= 6 or not 1 <= args.workers <= 64 or min(args.positions, args.batch) < 1:
        parser.error("invalid pilot size, request concurrency or runtime batch size")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    corpus = json.loads(args.corpus.read_bytes())
    selected = pilot_samples(corpus, args.per_subject)
    package = EvaluationCheckpoint(args.checkpoint, device, torch.bfloat16,
                                   block0_correction=args.block0_correction)
    config = Qwen4MoeConfig.from_pretrained(args.checkpoint, local_files_only=True).text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    padded = torch.full((len(selected), max(map(lambda sample: len(sample["ids"]), selected))), eos,
                        dtype=torch.long)
    attention = torch.zeros_like(padded)
    for row, sample in enumerate(selected):
        n = len(sample["ids"])
        padded[row, :n] = torch.tensor(sample["ids"])
        attention[row, :n] = 1
    manifest = {"status": "running", "inputs": {"corpus": file_fingerprint(args.corpus),
                "checkpoint": file_fingerprint(args.checkpoint / "manifest.json"),
                "block0_correction": file_fingerprint(args.block0_correction)}, "segments": {}}
    output_manifest = args.output_dir / "manifest.json"
    if output_manifest.exists():
        prior = json.loads(output_manifest.read_bytes())
        if prior["inputs"] != manifest["inputs"]:
            raise ValueError("saved features were calculated from different inputs")
        manifest = prior
        for segment in manifest["segments"].values():
            if file_fingerprint(args.output_dir / segment["file"]) != segment["identity"]:
                raise ValueError(f"saved activations failed verification: {segment['file']}")
        if len(manifest["segments"]) == len(selected):
            print("All corpus recovery activations already verified.", flush=True)
            return
    prefix, shape, rows = required_engram(package, config, padded)
    source = SnapshotRanges(args.source, args.workers)
    plan = physical_rows(source, prefix, shape, rows)
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    cache = args.cache_dir / (REVISION + "-" + digest)
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(selected)} matched corpus sequences, {int(attention.sum()):,} tokens and {len(rows):,} BF16 Engram rows.", flush=True)
    values, transferred, _ = load_rows(source, plan, shape[1], rows, cache, args.local_shards)
    package.rows = ExactRows(prefix, shape, rows, values, device, torch.bfloat16)
    model = package.model(config)
    manifest["engram"] = {"unique_rows": len(rows), "row_ids_sha256": digest, "downloaded_bytes": transferred}
    for first in range(0, len(selected), args.batch):
        samples = selected[first:first + args.batch]
        if all(sample["name"] in manifest["segments"] for sample in samples):
            continue
        width = max(len(sample["ids"]) for sample in samples)
        batch_ids = padded[first:first + args.batch, :width].to(device)
        mask = attention[first:first + args.batch, :width].to(device)
        hidden = model(input_ids=batch_ids, attention_mask=mask, use_cache=False).last_hidden_state
        if not torch.isfinite(hidden).all():
            raise FloatingPointError("nonfinite activations in the packed corpus forward")
        for row, sample in enumerate(samples):
            start = sample["last_answer_from_token"] - 1
            stop = len(sample["ids"]) - 2
            positions = torch.linspace(start, stop, min(stop - start + 1, args.positions)).round().long()
            name = sample["name"] + ".safetensors"
            path = args.output_dir / name
            partial = path.with_suffix(".partial")
            save_file({"hidden": hidden[row, positions.to(device)].cpu().contiguous(), "positions": positions,
                       "next_ids": padded[first + row, positions + 1]}, str(partial))
            partial.replace(path)
            manifest["segments"][sample["name"]] = {"file": name, "identity": file_fingerprint(path),
                "split": sample["split"], "subject": sample["subject"], "positions": len(positions)}
        manifest["status"] = "complete" if len(manifest["segments"]) == len(selected) else "running"
        atomic_write_json(output_manifest, manifest)
        print(f"Cached {len(manifest['segments'])}/{len(selected)} sequences for corpus recovery", flush=True)


if __name__ == "__main__":
    main()
