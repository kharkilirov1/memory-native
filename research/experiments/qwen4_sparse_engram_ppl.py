"""Score the packed text model with exact BF16 Engram rows for the given corpus."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import math
from pathlib import Path
import re
from threading import local
from time import perf_counter, sleep
from urllib.parse import urlparse

import requests
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch import nn
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

from memory_native.donor.provenance import atomic_write_json, file_fingerprint
from qwen4_affine_int4_expert_pilot import text_windows
from qwen4_bf16_ranges import MODEL, REVISION, SnapshotRanges
from qwen4_main_8gb_runtime import MainCheckpoint, TEXT


class CapturedRows(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.empty(0), persistent=False)

    def forward(self, indices):
        self.indices = indices
        return torch.empty((*indices.shape, 1), device=indices.device)


class ExactRows(nn.Module):
    def __init__(self, prefix, shape, ids, weights, device, dtype):
        super().__init__()
        if weights.shape != (len(ids), shape[1]) or weights.dtype != torch.bfloat16:
            raise ValueError("invalid sparse BF16 Engram checkpoint geometry")
        self.prefix, self.shape = prefix, shape
        self.register_buffer("ids", ids.to(device), persistent=False)
        self.register_buffer("weight", weights.to(device, dtype), persistent=False)

    def forward(self, indices):
        positions = torch.searchsorted(self.ids, indices.contiguous())
        if (positions >= len(self.ids)).any() or not torch.equal(self.ids[positions], indices):
            raise ValueError("native Engram lookup requested a row absent from the exact row cache")
        return self.weight[positions]


class EvaluationCheckpoint(MainCheckpoint):
    def engram_embedding(self, prefix, shape):
        if prefix != self.rows.prefix or tuple(shape) != self.rows.shape:
            raise ValueError("native model requested an unexpected Engram table")
        return self.rows



def required_engram(checkpoint, config, ids):
    if len(config.ple_layer_ids) != 1:
        raise ValueError("expected a single Engram table for the pinned Qwen4 donor")
    index = config.ple_layer_ids[0] - 1
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(config, index)
    ngram = layer.ple.ple_embedding
    shape = tuple(ngram.ngram_embedding.weight.shape)
    capture = CapturedRows()
    ngram.ngram_embedding = capture
    prefix = f"{TEXT}layers.{index}.ple.ple_embedding."
    fields, entry = checkpoint.group(f"layer-{index:02d}")
    state = {}
    for key in ngram.state_dict():
        record = entry["tensors"][prefix + key]
        if record["policy"] != "original":
            raise ValueError("Engram hashing parameters must match the source")
        state[key] = fields[record["prefix"] + "weight"]
    ngram.load_state_dict(state, assign=True)
    ngram(ids, cache=None)
    rows = torch.unique(capture.indices, sorted=True)
    return prefix + "ngram_embedding.shard_", shape, rows


def physical_rows(source, prefix, shape, required):
    names = {(int(match.group(1)), name) for name in source.index
             if (match := re.fullmatch(re.escape(prefix) + r"(\d+)\.weight", name))}
    result, total, first = defaultdict(list), 0, 0
    for expected, (index, name) in enumerate(sorted(names)):
        if expected != index:
            raise ValueError("Engram source parts are not contiguous")
        shard, start, _, (rows, width), dtype = source.spec(name)
        if width != shape[1] or dtype != torch.bfloat16:
            raise ValueError("unexpected official Engram part geometry")
        end = int(torch.searchsorted(required, total + rows))
        if end > first:
            result[shard].append((name, start, first, end, required[first:end] - total))
        total, first = total + rows, end
    if total != shape[0] or not len(required) or required[0] < 0 or first != len(required):
        raise ValueError("required rows do not match the official Engram index")
    return dict(result)


def resolve_url(shard):
    official = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{shard}"
    with requests.get(official, headers={"Range": "bytes=0-255"}, allow_redirects=False, stream=True,
                      timeout=(10, 35)) as response:
        destination = urlparse(response.headers.get("Location", ""))
        if response.status_code not in (301, 302, 303, 307, 308) or destination.scheme != "https" or not (
                destination.hostname and destination.hostname.endswith(".hf.co")):
            raise OSError(f"official shard resolver returned HTTP {response.status_code} for {shard}")
        return response.headers["Location"]


def fetch_span(worker, url, shard, size, start, stop):
    if not hasattr(worker, "session"):
        worker.session = requests.Session()
    expected = f"bytes {start}-{stop - 1}/{size}"
    failure = "download interrupted"
    for attempt in range(5):
        try:
            with worker.session.get(url, headers={"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"},
                                    allow_redirects=False, timeout=(12, 40)) as response:
                failure = f"HTTP {response.status_code}"
                if response.status_code == 206:
                    if response.headers.get("Content-Range") != expected or len(response.content) != stop - start:
                        raise ValueError(f"CDN range identity mismatch in {shard}[{start}:{stop}]")
                    return response.content
                if response.status_code not in (408, 429, 500, 502, 503, 504):
                    break
        except requests.RequestException as exc:
            failure = type(exc).__name__
        if attempt < 4:
            sleep(2 ** attempt)
    raise OSError(f"{failure} while fetching {shard}[{start}:{stop}]")


def spans(parts, row_size):
    for _, start, output_start, _, rows in parts:
        indices = rows.tolist()
        first = 0
        for index in range(1, len(rows) + 1):
            if index == len(rows) or indices[index] - indices[index - 1] > 256 or indices[index] - indices[first] > 4096:
                yield (start + indices[first] * row_size, start + (indices[index - 1] + 1) * row_size,
                       output_start + first, output_start + index, rows[first:index] - indices[first])
                first = index


def load_rows(source, plan, width, required, cache, local_shards):
    selected = torch.empty((len(required), width), dtype=torch.bfloat16)
    worker = local()
    downloaded, requests_used = 0, 0
    with ThreadPoolExecutor(max_workers=source.workers) as pool:
        for index, (shard, parts) in enumerate(sorted(plan.items()), 1):
            locations = torch.cat([torch.arange(first, end) for _, _, first, end, _ in parts])
            path = cache / shard
            if path.is_file():
                stored = load_file(str(path))
                if not torch.equal(stored["ids"], required[locations]) or stored["rows"].dtype != torch.bfloat16:
                    raise ValueError(f"staged Engram rows do not match the current test: {path.name}")
                selected[locations] = stored["rows"]
            else:
                local_path = local_shards / shard if local_shards is not None else None
                if local_path is not None and local_path.is_file():
                    identity = file_fingerprint(local_path)
                    if identity != {"bytes": source.sizes[shard], "sha256": source.hashes[shard]}:
                        raise ValueError(f"local source shard checksum mismatch: {shard}")
                    with safe_open(str(local_path), framework="pt", device="cpu") as file:
                        for name, _, first, end, rows in parts:
                            selected[first:end] = file.get_tensor(name)[rows]
                else:
                    url = resolve_url(shard)
                    tasks = {pool.submit(fetch_span, worker, url, shard, source.sizes[shard], start, stop):
                             (first, end, offsets) for start, stop, first, end, offsets in spans(parts, width * 2)}
                    requests_used += len(tasks)
                    for job in as_completed(tasks):
                        first, end, offsets = tasks[job]
                        blob = job.result()
                        downloaded += len(blob)
                        selected[first:end] = torch.frombuffer(bytearray(blob), dtype=torch.bfloat16).reshape(-1, width)[offsets]
                temporary = path.with_suffix(".partial")
                save_file({"ids": required[locations], "rows": selected[locations]}, str(temporary))
                temporary.replace(path)
            print(f"Engram {index}/{len(plan)} source shards: {len(locations):,} exact rows in {shard}; "
                  f"downloaded {downloaded:,} bytes", flush=True)
    return selected, downloaded, requests_used


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "test-parquet", "cache-dir", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--local-shards", type=Path)
    parser.add_argument("--block0-correction", type=Path)
    parser.add_argument("--head-correction", type=Path)
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--sequence", type=int, default=128)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=40)
    args = parser.parse_args()
    if args.windows < 1 or args.sequence < 2 or args.offset < 0 or not 1 <= args.workers <= 64:
        parser.error("invalid test window selection or request concurrency")

    started = perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    checkpoint = EvaluationCheckpoint(args.checkpoint, device, dtype, block0_correction=args.block0_correction,
                                      head_correction=args.head_correction)
    config = Qwen4MoeConfig.from_pretrained(args.checkpoint, local_files_only=True).text_config
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    ids = text_windows(args.test_parquet, tokenizer, args.offset + args.windows, args.sequence, eos)[args.offset:]
    prefix, shape, rows = required_engram(checkpoint, config, ids)
    source = SnapshotRanges(args.source, args.workers)
    plan = physical_rows(source, prefix, shape, rows)
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    cache = args.cache_dir / (REVISION + "-" + digest)
    cache.mkdir(parents=True, exist_ok=True)
    print(f"{args.windows}x{args.sequence} held-out input tokens require {len(rows):,} exact BF16 rows "
          f"from {len(plan)} source shards", flush=True)
    values, transferred, requests_used = load_rows(source, plan, shape[1], rows, cache, args.local_shards)
    checkpoint.rows = ExactRows(prefix, shape, rows, values, device, dtype)
    ids = ids.to(device)
    hidden = checkpoint.model(config)(input_ids=ids, use_cache=False).last_hidden_state
    mean_nll = checkpoint.next_token_nll(hidden, ids)
    if not math.isfinite(mean_nll):
        raise FloatingPointError("packed Qwen4 produced a nonfinite held-out next token score")
    result = {"model": MODEL, "revision": REVISION, "status": "complete",
              "manifest": file_fingerprint(args.checkpoint / "manifest.json"), "gpu": torch.cuda.get_device_name(),
              "corpus": file_fingerprint(args.test_parquet), "execution_dtype": str(dtype),
              "window_offset": args.offset, "window_count": args.windows, "context_tokens": args.sequence,
              "engram": {"mode": "exact_official_bf16_rows", "unique_rows": len(rows), "row_ids_sha256": digest,
                         "bf16_row_payload_sha256": hashlib.sha256(values.view(torch.uint8).numpy().tobytes()).hexdigest(),
                         "downloaded_bytes": transferred, "range_requests": requests_used},
              "targets": args.windows * (args.sequence - 1), "mean_nll": mean_nll, "perplexity": math.exp(mean_nll),
              "elapsed_seconds": perf_counter() - started}
    if args.block0_correction is not None:
        result["block0_correction"] = file_fingerprint(args.block0_correction)
    if args.head_correction is not None:
        result["head_correction"] = file_fingerprint(args.head_correction)
    atomic_write_json(args.output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
