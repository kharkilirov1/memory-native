"""Fit a small output correction from curated targets, with optional Strata KL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from memory_native.donor.provenance import atomic_write_json, file_fingerprint
from memory_native.ternary_v2_kd import cached_kl
from qwen4_main_8gb_runtime import MainCheckpoint, ResidualCorrection, decode_embedding


def load_training(features, teacher):
    manifest = json.loads((features / "manifest.json").read_bytes())
    if manifest["status"] != "complete":
        raise ValueError("wait for the complete curated feature cache")
    teacher_report = None if teacher is None else json.loads((teacher / "manifest.json").read_bytes())
    if teacher_report is not None and teacher_report["inputs"]["corpus"] != manifest["inputs"]["corpus"]:
        raise ValueError("teacher cache and student features use different token corpora")
    result = {"fit": [], "selection": []}
    for name, info in manifest["segments"].items():
        file = features / info["file"]
        if file_fingerprint(file) != info["identity"]:
            raise ValueError(f"feature checksum mismatch: {name}")
        sample = load_file(str(file))
        if teacher_report is not None:
            saved = teacher_report["segments"].get(name)
            if saved is None:
                raise ValueError(f"Strata has not scored the required sample {name}")
            file = teacher / saved["file"]
            if file_fingerprint(file) != saved["identity"]:
                raise ValueError(f"teacher checksum mismatch: {name}")
            labels = load_file(str(file))
            pos = sample["positions"]
            if not torch.equal(labels["input_ids"][pos + 1].long(), sample["next_ids"]):
                raise ValueError(f"teacher next-token IDs do not align with the student for {name}")
            sample.update({"indices": labels["idx"][pos], "logp": labels["logp"][pos], "tail": labels["tail"][pos]})
        sample.pop("positions")
        result[info["split"]].append(sample)
    return {split: {key: torch.cat([sample[key] for sample in group]) for key in group[0]}
            for split, group in result.items()}, manifest


class Objective:
    def __init__(self, correction, weight, mix):
        self.correction, self.weight, self.mix = correction, weight, mix

    def evaluate(self, data, index):
        hidden = data["hidden"][index].to(self.weight.device)
        output = (hidden.float() + self.correction(hidden)).to(hidden.dtype)
        logits = F.linear(output, self.weight).float()
        ce = F.cross_entropy(logits, data["next_ids"][index].to(logits.device))
        if self.mix:
            labels = {key: data[key][index] for key in ("indices", "logp", "tail")}
            kd = cached_kl(logits, {**labels, "vocab": logits.shape[-1], "temperature": 1.0})
            return (1 - self.mix) * ce + self.mix * kd, ce, kd
        return ce, ce, ce.new_zeros(())

    @torch.no_grad()
    def selection(self, data, batch):
        size = len(data["hidden"])
        sums = [0.0, 0.0, 0.0]
        for start in range(0, size, batch):
            stop = min(start + batch, size)
            values = self.evaluate(data, slice(start, stop))
            sums = [prior + float(value) * (stop - start) for prior, value in zip(sums, values, strict=True)]
        return tuple(total / size for total in sums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "features", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path)
    parser.add_argument("--initial-head", type=Path)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.rank <= 128 or min(args.steps, args.batch) < 1:
        parser.error("invalid optimizer steps, microbatch or correction rank")
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.manual_seed(12348)
    torch.set_float32_matmul_precision("highest")
    samples, manifest = load_training(args.features, args.teacher_cache)
    if manifest["inputs"]["checkpoint"] != file_fingerprint(args.checkpoint / "manifest.json"):
        raise ValueError("the feature cache belongs to a different student checkpoint")
    package = MainCheckpoint(args.checkpoint, device, torch.bfloat16)
    fields, entry = package.group("text-endpoints")
    prefix = entry["tensors"]["lm_head.weight"]["prefix"]
    codes, scales = fields[prefix + "codes"], fields[prefix + "scales"]
    weight = torch.empty((len(codes), codes.shape[1] * 2), device=device, dtype=torch.bfloat16)
    for index, (chunk, gains) in enumerate(zip(codes.split(8192), scales.split(8192), strict=True)):
        weight[index * 8192:index * 8192 + len(chunk)] = decode_embedding(chunk.to(device), gains.to(device), weight.dtype)
    del fields, codes, scales
    hidden = samples["fit"]["hidden"]
    scale = hidden.float().square().mean().sqrt().clamp_min(1e-5)
    correction = (ResidualCorrection.load(args.initial_head, device) if args.initial_head else
                  ResidualCorrection(hidden.shape[1], args.rank, scale, device))
    optimizer = torch.optim.AdamW(correction.parameters(), lr=0.0006)
    objective = Objective(correction, weight, 0.8 if args.teacher_cache else 0.0)
    baseline = objective.selection(samples["selection"], args.batch)
    best, state = baseline[0], None
    print(f"initial selection loss {baseline[0]:.6f} and NLL {baseline[1]:.6f}", flush=True)
    for step in range(1, args.steps + 1):
        index = torch.randint(0, len(hidden), (args.batch,))
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = objective.evaluate(samples["fit"], index)
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == args.steps:
            measured = objective.selection(samples["selection"], args.batch)
            print(f"step {step}/{args.steps}: selection loss {measured[0]:.6f} and NLL {measured[1]:.6f}", flush=True)
            if measured[0] < best:
                best = measured[0]
                state = {key: value.detach().cpu().clone() for key, value in correction.state_dict().items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"mode": "strata_top64_distillation" if args.teacher_cache else "verified_corpus_supervised",
        "base": manifest["inputs"], "features": file_fingerprint(args.features / "manifest.json"),
        "teacher": file_fingerprint(args.teacher_cache / "manifest.json") if args.teacher_cache else None,
        "baseline_selection": list(baseline), "fit_targets": len(hidden),
        "selection_targets": len(samples["selection"]["hidden"])}
    if state is not None:
        for name in ("down.weight", "up.weight"):
            state[name] = state[name].half()
        correction.load_state_dict(state)
        result = objective.selection(samples["selection"], args.batch)
        report["final_selection"] = list(result)
        if result[0] < baseline[0]:
            target = args.output_dir / "head-correction.safetensors"
            save_file(state, str(target))
            report["correction"] = file_fingerprint(target)
    report["status"] = "complete" if "correction" in report else "no_selection_gain"
    atomic_write_json(args.output_dir / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
