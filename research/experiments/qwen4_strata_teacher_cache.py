"""Save and validate teacher-forced Strata top-64 distributions for each token."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import monotonic

import numpy as np
from safetensors.numpy import save_file

from memory_native.donor.provenance import atomic_write_json, file_fingerprint


TOPK = 64


def read_rows(raw, ids, vocab):
    tokens = len(ids) - 1
    top_ids = np.empty((tokens, TOPK), dtype=np.int32)
    logp = np.empty((tokens, TOPK), dtype=np.float32)
    tail = np.empty(tokens, dtype=np.float32)
    target_logp = np.empty(tokens, dtype=np.float32)
    rows = raw.decode("ascii").splitlines()
    if len(rows) != tokens:
        raise ValueError(f"teacher scored {len(rows)} positions, expected {tokens}")
    for index, row in enumerate(rows):
        items = row.split("\t")
        if len(items) != 8 + TOPK or int(items[0]) != index or int(items[1]) != ids[index + 1]:
            raise ValueError(f"teacher log row is misaligned at target position {index + 1}")
        target = float(items[2])
        pairs = [value.split(":", 1) for value in items[8:]]
        alternatives = [int(i) for i, _ in pairs]
        probabilities = [float(value) for _, value in pairs]
        if not (len(set(alternatives)) == TOPK and all(0 <= item < vocab for item in alternatives)
                and probabilities == sorted(probabilities, reverse=True)
                and all(math.isfinite(lp) and lp <= 1e-7 for lp in [target, *probabilities])):
            raise ValueError(f"invalid Strata distribution at target position {index + 1}")
        if alternatives[0] != int(items[3]) and abs(float(items[4]) - probabilities[0]) > 1e-6:
            raise ValueError(f"teacher argmax disagrees with its top-k at target position {index + 1}")
        retained = math.fsum(math.exp(value) for value in probabilities)
        if retained > 1.000002:
            raise ValueError(f"teacher probabilities exceed one at target position {index + 1}")
        correction = math.log(retained) if retained > 1.0 else 0.0
        top_ids[index], logp[index] = alternatives, [value - correction for value in probabilities]
        tail[index], target_logp[index] = max(0.0, 1.0 - retained), target
    return {"input_ids": np.asarray(ids, dtype=np.int32), "idx": top_ids, "logp": logp,
            "tail": tail, "target_logp": target_logp}


class StrataProcess:
    def __init__(self, command, cwd, environment, stderr):
        self.child = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=stderr, text=True, encoding="utf-8", errors="replace", env=environment,
                                      bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.lines = Queue()

        def read():
            for line in self.child.stdout:
                self.lines.put(line.strip())
            self.lines.put(None)

        Thread(target=read, daemon=True).start()

    def receive(self, prefixes, timeout):
        deadline = monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0, deadline - monotonic()))
            except Empty:
                raise TimeoutError(f"Strata did not report any of {prefixes} before the deadline") from None
            if line is None:
                raise RuntimeError(f"Strata ended prematurely with code {self.child.poll()}; inspect its stderr log")
            if line.startswith(prefixes):
                return line

    def send(self, text):
        self.child.stdin.write(text + "\n")
        self.child.stdin.flush()

    def close(self):
        if self.child.poll() is None:
            try:
                self.send("QUIT")
                self.child.wait(timeout=12)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.child.kill()
                self.child.wait()
        self.child.stdin.close()
        self.child.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine-config", "corpus", "work-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-segments", type=int)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(args.corpus.read_bytes())
    config = json.loads(args.engine_config.read_bytes())
    segments, vocab, context = corpus["segments"], corpus["vocab_size"], corpus["seg_tokens"]
    for segment in segments:
        ids = segment["ids"]
        if (not 2 <= len(ids) <= context or any(not 0 <= token < vocab for token in ids)
                or not 0 < segment["last_answer_from_token"] < len(ids)):
            raise ValueError(f"invalid token IDs or response span for {segment['name']}")
    if len({segment["name"] for segment in segments}) != len(segments):
        raise ValueError("duplicate corpus names")
    inputs = {"engine": file_fingerprint(config["exe"]), "engine_config": file_fingerprint(args.engine_config),
              "corpus": file_fingerprint(args.corpus), "teacher": config["teacher"], "vocabulary": vocab,
              "topk": TOPK, "temperature": 1.0}
    path = args.output_dir / "manifest.json"
    manifest = json.loads(path.read_bytes()) if path.exists() else {"inputs": inputs, "segments": {}, "status": "running"}
    if manifest["inputs"] != inputs:
        raise ValueError("cannot reuse a teacher cache with changed input identity")
    for item in manifest["segments"].values():
        if file_fingerprint(args.output_dir / item["file"]) != item["identity"]:
            raise ValueError(f"saved teacher distribution failed its checksum: {item['file']}")
    remaining = [segment for segment in segments[:args.max_segments] if segment["name"] not in manifest["segments"]]
    if not remaining:
        print(f"No pending segments in this slice ({len(manifest['segments'])}/{len(segments)} verified).", flush=True)
        return
    raw = (args.work_dir / "logpos.tsv").resolve()
    raw.touch(exist_ok=True)
    environment = {**os.environ, **config.get("env", {}), "STRATA_LOGPOS": str(raw), "STRATA_LOGPOS_TOPK": str(TOPK),
                   "STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_PREFILL_CPU_SHARE": "0"}
    command = [config["exe"], "--serve", *config["args"], "--max-context", str(context + 512),
               "--short-read", str(context + 64), "--prefill", "512", "--prompt-cache", "0", "--suffix-draft", "0"]
    started = monotonic()
    with (args.work_dir / "strata.stderr.log").open("a", encoding="utf-8") as stderr:
        process = StrataProcess(command, config.get("cwd"), environment, stderr)
        try:
            process.receive(("READY",), timeout=900)
            print("Strata teacher is ready; reading exact next-token distributions.", flush=True)
            for sample in remaining:
                begin, offset = monotonic(), raw.stat().st_size
                ids = sample["ids"]
                process.send("GEN 1 " + ",".join(map(str, ids)))
                done = process.receive(("DONE", "ERR"), timeout=1800)
                if not done.startswith("DONE") or "nonfinite" in done:
                    raise RuntimeError(f"Strata failed on {sample['name']}: {done}")
                with raw.open("rb") as stream:
                    stream.seek(offset)
                    scored = read_rows(stream.read(), ids, vocab)
                pack = args.output_dir / (sample["name"] + ".safetensors")
                temporary = pack.with_suffix(".partial")
                save_file(scored, str(temporary))
                with temporary.open("rb+") as spool:
                    os.fsync(spool.fileno())
                temporary.replace(pack)
                manifest["segments"][sample["name"]] = {"file": pack.name, "identity": file_fingerprint(pack),
                    "subject": sample["subject"], "targets": len(ids) - 1,
                    "last_answer_from_token": sample["last_answer_from_token"],
                    "target_nll_sum": float(-scored["target_logp"].sum(dtype=np.float64))}
                manifest["status"] = "complete" if len(manifest["segments"]) == len(segments) else "running"
                manifest["total_targets"] = sum(item["targets"] for item in manifest["segments"].values())
                atomic_write_json(path, manifest)
                print(f"{len(manifest['segments'])}/{len(segments)} {sample['name']}: {len(ids) - 1} targets "
                      f"in {monotonic() - begin:.1f}s; total {manifest['total_targets']:,}", flush=True)
        finally:
            process.close()
    print(f"Teacher cache {manifest['status']}, {manifest['total_targets']:,} targets, "
          f"{monotonic() - started:.1f}s in this run.", flush=True)


if __name__ == "__main__":
    main()
