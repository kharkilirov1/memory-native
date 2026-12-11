"""Read authenticated-by-revision byte ranges from the official Qwen4 safetensors."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
          "I32": torch.int32, "I64": torch.int64, "U8": torch.uint8}
CHUNK_BYTES = 32 * 1024**2


class SnapshotRanges:
    """Bound reads by the pinned shard sizes and validate HTTP Content-Range."""

    def __init__(self, directory, workers=8, *, cache_dir=None):
        root = Path(directory)
        self.metadata = root
        metadata = json.loads((root / "model-info.json").read_text(encoding="utf-8-sig"))
        if metadata["id"] != MODEL or metadata["sha"] != REVISION:
            raise ValueError("metadata does not match the pinned Qwen4 BF16 donor")
        index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.index = index["weight_map"]
        self.sizes = {entry["rfilename"]: int(entry["size"]) for entry in metadata["siblings"]
                      if re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", entry["rfilename"])}
        self.hashes = {entry["rfilename"]: entry["lfs"]["sha256"] for entry in metadata["siblings"]
                       if entry["rfilename"] in self.sizes}
        if set(self.index.values()) != set(self.sizes):
            raise ValueError("weight index and shard metadata disagree")
        self.cache = Path(cache_dir) if cache_dir is not None else root / "ranges"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.workers = workers

    def read(self, shard, start, stop):
        size = self.sizes[shard]
        if not 0 <= start < stop <= size:
            raise ValueError(f"invalid shard span {shard}[{start}:{stop}]")
        path = self.cache / f"{shard}.{start}-{stop}.bin"
        if path.exists() and path.stat().st_size == stop - start:
            return path.read_bytes()
        request = Request(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{shard}",
                          headers={"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=65) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{size}":
                        raise ValueError(f"server returned the wrong byte range for {shard}[{start}:{stop}]")
                    data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise OSError("incomplete safetensors range")
                break
            except HTTPError as exc:
                if exc.code not in {408, 429, 500, 502, 503, 504} or attempt == 3:
                    raise
                time.sleep(2 ** attempt)
            except (URLError, OSError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        with tempfile.NamedTemporaryFile(dir=self.cache, suffix=".partial", delete=False) as handle:
            temp = handle.name
            handle.write(data)
        try:
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        return data

    @lru_cache(maxsize=None)
    def header(self, shard):
        initial = self.read(shard, 0, min(self.sizes[shard], 65536))
        start = 8 + struct.unpack_from("<Q", initial)[0]
        if not 8 < start <= min(self.sizes[shard], 8_000_000):
            raise ValueError(f"invalid safetensors header for {shard}")
        data = initial[:start] if len(initial) >= start else initial + self.read(shard, len(initial), start)
        return start, json.loads(data[8:])

    def spec(self, name):
        shard = self.index[name]
        base, header = self.header(shard)
        entry = header[name]
        shape = tuple(entry["shape"])
        dtype = DTYPES[entry["dtype"]]
        first, last = entry["data_offsets"]
        if any(dimension < 1 for dimension in shape) or last - first != math.prod(shape) * dtype.itemsize:
            raise ValueError(f"invalid tensor geometry for {name}")
        return shard, base + first, base + last, shape, dtype

    def tensor(self, name, start=None, stop=None):
        shard, first, end, shape, dtype = self.spec(name)
        if start is not None or stop is not None:
            start = 0 if start is None else start
            stop = shape[0] if stop is None else stop
            if not 0 <= start < stop <= shape[0]:
                raise ValueError(f"invalid slice for {name}")
            row = (end - first) // shape[0]
            first, end = first + row * start, first + row * stop
            shape = (stop - start, *shape[1:])
        if end - first <= CHUNK_BYTES:
            buffer = bytearray(self.read(shard, first, end))
        else:
            buffer = bytearray(end - first)
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                jobs = [pool.submit(self.read, shard, offset, min(end, offset + CHUNK_BYTES))
                        for offset in range(first, end, CHUNK_BYTES)]
                for offset, job in enumerate(jobs):
                    data = job.result()
                    start = offset * CHUNK_BYTES
                    buffer[start:start + len(data)] = data
        return torch.frombuffer(buffer, dtype=dtype).reshape(shape)

    def tensors(self, names):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return dict(zip(names, pool.map(self.tensor, names), strict=True))

    def rows(self, name, indices, max_gap=48):
        rows, inverse = torch.unique(indices.cpu().flatten(), sorted=True, return_inverse=True)
        starts = []
        prior = None
        for index in rows.tolist():
            if prior is None or index - prior > max_gap:
                starts.append([])
            starts[-1].append(index)
            prior = index

        def fetch(group):
            block = self.tensor(name, group[0], group[-1] + 1)
            return block[torch.tensor(group) - group[0]]

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            ordered = torch.cat(list(pool.map(fetch, starts)))
        return ordered[inverse].reshape(*indices.shape, *ordered.shape[1:])
