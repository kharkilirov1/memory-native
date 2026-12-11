"""Fit a compact Qwen4 block-0 correction on the curated Strata corpus."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

from memory_native.donor.provenance import atomic_write_json, file_fingerprint
from qwen4_affine_int4_expert_pilot import PREFIX, native_block
from qwen4_affine_int4_routed_block import run_block
from qwen4_bf16_ranges import SnapshotRanges
from qwen4_main_8gb_runtime import MainCheckpoint, PackedEmbedding, ResidualCorrection, TEXT


def split_windows(corpus, context):
    subjects = defaultdict(list)
    for sample in corpus["segments"]:
        subjects[sample["subject"]].append(sample)
    fit, selection = [], []
    for samples in subjects.values():
        for index, sample in enumerate(samples):
            ids = sample["ids"]
            first = min(len(ids) - context, max(0, sample["last_answer_from_token"] - context // 4))
            ids = ids[first:first + context]
            (selection if index % 4 == 0 else fit).append((sample["name"], ids))
    return fit, selection


@torch.inference_mode()
def capture(source, package, snapshot, windows, device):
    layer, config, _ = native_block(source, snapshot, device)
    with torch.device("meta"):
        experts = Qwen4MoeTextExperts(config)
    expert_fields = ("gate_up_proj", "down_proj")
    originals = {field: source.tensor(PREFIX + "mlp.experts." + field).to(device) for field in expert_fields}
    experts.load_state_dict(originals, assign=True)
    packed = package.layer(config, 0)
    fields, entry = package.group("text-endpoints")
    prefix = entry["tensors"][TEXT + "embed_tokens.weight"]["prefix"]
    embedding = PackedEmbedding(fields[prefix + "codes"], fields[prefix + "scales"], torch.bfloat16)
    captured = []
    for label, samples in windows:
        x, errors = [], []
        for start in range(0, len(samples), 4):
            ids = torch.tensor([ids for _, ids in samples[start:start + 4]], device=device)
            inputs = embedding(ids)
            teacher, _ = run_block(layer, experts, inputs, config, device)
            student, _ = run_block(packed, packed.mlp.experts, inputs, config, device)
            x.append(student.flatten(0, 1))
            errors.append((teacher.float() - student.float()).to(torch.bfloat16).flatten(0, 1))
            print(f"{label}: captured {min(start + 4, len(samples))}/{len(samples)} corpus windows", flush=True)
        captured.append((torch.cat(x), torch.cat(errors)))
    return captured


@torch.no_grad()
def score(model, data, device):
    x, delta = data
    error, baseline = 0.0, 0.0
    for start in range(0, len(x), 256):
        y = delta[start:start + 256].to(device).float()
        current = x[start:start + 256].to(device)
        changed = (current.float() + model(current)).to(current.dtype).float() - current.float()
        error += float((changed - y).square().sum())
        baseline += float(y.square().sum())
    return error / baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "snapshot", "corpus", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--context", type=int, default=192)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if not 1 <= args.rank <= 128 or not 64 <= args.context <= 256 or args.steps < 1:
        parser.error("invalid recovery rank, context or step count")
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.manual_seed(1921)
    torch.set_float32_matmul_precision("highest")
    corpus = json.loads(args.corpus.read_bytes())
    fit_windows, selection_windows = split_windows(corpus, args.context)
    package = MainCheckpoint(args.checkpoint, device, torch.bfloat16)
    fit, selection = capture(SnapshotRanges(args.snapshot), package, args.snapshot,
                             (("fit", fit_windows), ("selection", selection_windows)), device)
    x, errors = fit
    scale = x[:2048].float().square().mean().sqrt().clamp_min(1e-5)
    loss_scale = errors[:2048].float().square().mean().clamp_min(1e-10).to(device)
    correction = ResidualCorrection(x.shape[1], args.rank, scale, device)
    optimizer = torch.optim.AdamW(correction.parameters(), lr=0.001)
    best, state = 1.0, None
    for step in range(1, args.steps + 1):
        batch = torch.randint(0, len(x), (192,))
        before, target = x[batch].to(device), errors[batch].to(device).float()
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(correction(before), target) / loss_scale
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == args.steps:
            ratio = score(correction, selection, device)
            print(f"step {step}/{args.steps}: selection error ratio {ratio:.6f}", flush=True)
            if ratio < best:
                best = ratio
                state = {key: value.detach().cpu().clone() for key, value in correction.state_dict().items()}
    if state is None:
        raise RuntimeError("the correction did not improve its independent selection split")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for key in ("up.weight", "down.weight"):
        state[key] = state[key].to(torch.float16)
    correction.load_state_dict(state)
    verified = score(correction, selection, device)
    if verified >= 1:
        raise RuntimeError("the FP16 correction lost its gain after serialization")
    target = args.output_dir / "layer0-correction.safetensors"
    save_file(state, str(target))
    atomic_write_json(args.output_dir / "report.json", {"status": "complete", "mode": "bf16_block_activation_recovery",
        "layer": 0, "gpu": torch.cuda.get_device_name(), "checkpoint": file_fingerprint(args.checkpoint / "manifest.json"),
        "corpus": file_fingerprint(args.corpus), "fit_examples": [name for name, _ in fit_windows],
        "selection_examples": [name for name, _ in selection_windows], "context": args.context, "rank": args.rank,
        "selection_error_ratio": verified, "correction": file_fingerprint(target), "teacher_input": "student_packed_embedding"})
    print(f"Saved rank-{args.rank} correction, verified selection error ratio {verified:.6f}", flush=True)


if __name__ == "__main__":
    main()
