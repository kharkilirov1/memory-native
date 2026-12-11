"""Build a pinned, balanced token corpus for the Qwen4 Strata teacher pass."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq
import requests
from transformers import PreTrainedTokenizerFast

from memory_native.donor.provenance import atomic_write_json, canonical_json, file_fingerprint
from qwen4_bf16_ranges import MODEL, REVISION


MIX = "open-r1/Mixture-of-Thoughts"
MIX_REV = "e55fa28006c0d0ec60fb3547520f775dd42d02cd"
SAIGA = "IlyaGusev/saiga_scored"
SAIGA_REV = "67b92821ebc018ba0e3a0fc0f2b54854c2ab089b"
COHORTS = {
    "math": (MIX, MIX_REV, "math/train-00000-of-00004.parquet", 20),
    "code": (MIX, MIX_REV, "code/train-00000-of-00008.parquet", 20),
    "science": (MIX, MIX_REV, "science/train-00000-of-00004.parquet", 12),
    "russian": (SAIGA, SAIGA_REV, "train.parquet", 12),
}


def load_tokenizer(metadata):
    source = json.loads((metadata / "tokenizer_config.json").read_text(encoding="utf-8"))
    template = source.get("chat_template")
    if not isinstance(template, str):
        local_template = metadata / "tokenizer-compat" / "chat_template.jinja"
        if not local_template.is_file():
            address = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/tokenizer-compat/chat_template.jinja"
            response = requests.get(address, timeout=30)
            response.raise_for_status()
            local_template.write_bytes(response.content)
        template = local_template.read_text(encoding="utf-8")
    path = metadata / "tokenizer-compat" / "tokenizer.json"
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path), chat_template=template,
                                        eos_token="<|endoftext|>")
    return tokenizer, file_fingerprint(path), hashlib.sha256(template.encode()).hexdigest()


def candidates(cohort, repo, revision, shard, fs, tokenizer, max_tokens):
    fields = ("messages", "source", "language", "opus_score", "is_bad_by_regex") if cohort == "russian" else (
        "messages", "source", "num_tokens")
    address = f"hf://datasets/{repo}@{revision}/{shard}"
    with fs.open(address, "rb", block_size=2 * 1024**2) as handle:
        parquet = pq.ParquetFile(handle)
        row_index = -1
        for batch in parquet.iter_batches(batch_size=32, columns=fields):
            for row in batch.to_pylist():
                row_index += 1
                if cohort == "russian" and (row["opus_score"] < 8 or row["language"] != "Russian"
                                            or row["is_bad_by_regex"]):
                    continue
                if cohort != "russian" and row["num_tokens"] > int(max_tokens * 1.6):
                    continue
                messages = row["messages"]
                if cohort == "russian" and messages:
                    messages = [{**message, "role": "assistant" if message["role"] == "bot" else message["role"]}
                                for message in messages]
                if (not messages or messages[-1]["role"] != "assistant"
                        or not any(message["role"] == "user" for message in messages)
                        or any(message["role"] not in {"user", "assistant", "system"}
                               or not isinstance(message["content"], str) for message in messages)):
                    continue
                ids = tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=True,
                                                    return_dict=False)
                assistant_ids = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
                if not 320 <= len(ids) <= max_tokens or len(assistant_ids) < 96:
                    continue
                last_user = next(message["content"] for message in reversed(messages) if message["role"] == "user")
                prompt_id = hashlib.sha256(" ".join(last_user.casefold().split()).encode()).hexdigest()
                prompt_prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=True,
                                                             return_dict=False)
                common_prefix = 0
                for actual, prompt in zip(ids, prompt_prefix):
                    if actual != prompt:
                        break
                    common_prefix += 1
                if common_prefix == 0 or common_prefix == len(ids):
                    continue
                identifier = hashlib.sha256(canonical_json(messages)).hexdigest()
                yield {"name": f"{cohort}-{identifier[:16]}", "ids": ids, "subject": cohort,
                       "source": {"repository": repo, "revision": revision, "parquet": shard, "row": row_index,
                                  "origin": row["source"]}, "sha256_messages": identifier,
                       "prompt_sha256": prompt_id, "last_answer_from_token": common_prefix, "messages": messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=1600)
    args = parser.parse_args()
    if not 512 <= args.max_tokens <= 4096:
        parser.error("max-tokens must be between 512 and 4096")

    tokenizer, identity, template_hash = load_tokenizer(args.metadata)
    fs = HfFileSystem()
    segments, known_prompts = [], set()
    for cohort, (repo, revision, shard, quota) in COHORTS.items():
        gathered = []
        for item in candidates(cohort, repo, revision, shard, fs, tokenizer, args.max_tokens):
            if item["prompt_sha256"] in known_prompts:
                continue
            gathered.append(item)
            known_prompts.add(item["prompt_sha256"])
            if len(gathered) >= 2 * quota:
                break
        if len(gathered) < quota:
            raise ValueError(f"only {len(gathered)} usable {cohort} prompts for a quota of {quota}")
        chosen = sorted(gathered, key=lambda item: item["sha256_messages"])[:quota]
        segments.extend(chosen)
        print(f"{cohort}: {len(chosen)} complete training transcripts, {sum(len(s['ids']) for s in chosen):,} tokens", flush=True)
    segments.sort(key=lambda item: item["sha256_messages"])
    summary = {"version": "qwen4-curated-strata-v1", "model": MODEL, "tokenizer": identity,
               "tokenizer_revision": REVISION, "chat_template_sha256": template_hash,
               "seg_tokens": max(len(sample["ids"]) for sample in segments), "vocab_size": 248320,
               "total_tokens": sum(len(sample["ids"]) for sample in segments),
               "subjects": dict(Counter(sample["subject"] for sample in segments)), "segments": segments}
    atomic_write_json(args.output, summary)
    print(f"Saved {len(segments)} pinned transcripts and {summary['total_tokens']:,} token IDs", flush=True)


if __name__ == "__main__":
    main()
