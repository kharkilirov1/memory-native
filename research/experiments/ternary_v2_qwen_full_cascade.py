"""Build a resumable, strict-ternary checkpoint for all 168 Qwen2.5-0.5B decoder linears."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import math
from pathlib import Path
from time import perf_counter

from filelock import FileLock
import torch
from torch import nn

from memory_native.donor.provenance import atomic_torch_save, atomic_write_json, file_fingerprint
from memory_native.ternary_v2 import PackedTernaryLinear
from ternary_v2_qwen_full_t4_gate import shared_groups
from ternary_v2_qwen_subset_audit import load_pinned_pilot, replaced, solve_block


class BlockInputCaptured(Exception):
    pass


def decoder_input(model, block, ids):
    captured = []

    def stop(_layer, args, kwargs):
        captured.append((args[0], kwargs))
        raise BlockInputCaptured

    with block.register_forward_pre_hook(stop, with_kwargs=True):
        try:
            model.model(input_ids=ids, use_cache=False)
        except BlockInputCaptured:
            pass
    if len(captured) != 1:
        raise RuntimeError("expected one decoder call per calibration window")
    return captured[0]


def run_block(model, block, batches, paths=()):
    owners = shared_groups(paths)
    activations = {}
    advanced = {}
    with ExitStack() as hooks:
        for owner in dict.fromkeys(owners.values()):
            def tap(module, args, key=owner):
                activations[key].append(args[0].reshape(-1, module.in_features).cpu())

            hooks.enter_context(model.get_submodule(owner).register_forward_pre_hook(tap))
        inputs = {}
        for split, windows in batches.items():
            activations = {name: [] for name in owners.values()}
            advanced[split] = []
            for hidden, kwargs in windows:
                output = block(hidden, **kwargs)
                if isinstance(output, tuple):
                    output = output[0]
                if not isinstance(output, torch.Tensor):
                    raise TypeError("expected the Qwen decoder block to return hidden states")
                advanced[split].append((output, kwargs))
            mapped = {name: torch.cat(captured) for name, captured in activations.items()}
            inputs[split] = {path: mapped[owner] for path, owner in owners.items()}
    return advanced, inputs


def load_block(folder, index, record, paths):
    target = folder / f"block_{index:02d}.pt"
    if record["file"] != target.name or file_fingerprint(target) != record["identity"]:
        raise ValueError(f"checkout failed integrity check for block {index}")
    state = torch.load(target, map_location="cpu", weights_only=True)
    if state.keys() != set(paths):
        raise ValueError(f"checkpoint coverage mismatch in block {index}")
    return state


def save_block(folder, index, modules, clamps):
    state = {path: module.deployment_state() for path, module in modules.items()}
    target = folder / f"block_{index:02d}.pt"
    atomic_torch_save(target, state)
    return {"index": index, "file": target.name, "identity": file_fingerprint(target),
            "scale_floor_clamps": sum(clamps.values()),
            "packed_bytes": sum(module.deployment_bytes() for module in modules.values())}


def convert(args, device):
    import json

    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model, splits, provenance = load_pinned_pilot(args, device)
    blocks = model.model.layers
    if len(blocks) != 24 or set(model.config.layer_types) != {"full_attention"}:
        raise ValueError("expected 24 full-attention decoder blocks in the pinned Qwen donor")
    paths_by_block = [[name for name, layer in model.named_modules()
                       if name.startswith(f"model.layers.{index}.") and isinstance(layer, nn.Linear)]
                      for index in range(len(blocks))]
    if any(len(paths) != 7 for paths in paths_by_block):
        raise ValueError("expected seven linear projections in each decoder block")
    options = {"provenance": provenance, "asym_strength": args.asym_strength, "group": args.group,
               "refine_iters": args.refine_iters, "salient_first": args.salient_first,
               "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(device),
               "dtype": "float16", "blocks": len(blocks)}
    manifest_path = args.output_dir / "conversion.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["version"] != 1 or manifest["options"] != options:
            raise ValueError("conversion settings changed since the first checkpoint")
        finished = [item["index"] for item in manifest["completed"]]
        if len(finished) > len(blocks) or finished != list(range(len(finished))):
            raise ValueError("conversion checkpoints must cover a contiguous decoder prefix")
        if manifest["status"] == "complete":
            target = args.output_dir / "cascade.pt"
            if len(finished) != len(blocks) or manifest["matrices"] != 168 or file_fingerprint(target) != manifest["checkpoint"]:
                raise ValueError("completed conversion failed integrity verification")
            print(f"Full cascade already verified at {target}", flush=True)
            return
    else:
        manifest = {"version": 1, "status": "running", "options": options, "completed": []}
        atomic_write_json(manifest_path, manifest)

    fit = {split: [decoder_input(model, blocks[0], ids.to(device)) for ids in splits[split]]
           for split in ("fit", "selection")}
    teacher = student = fit
    probe = splits["fit"][0].to(device)
    for index, (block, paths) in enumerate(zip(blocks, paths_by_block, strict=True)):
        block_started = perf_counter()
        if index < len(manifest["completed"]):
            state = load_block(args.output_dir, index, manifest["completed"][index], paths)
            modules = {path: PackedTernaryLinear.from_deployment_state(layer, device=device)
                       for path, layer in state.items()}
            teacher, _ = run_block(model, block, teacher)
            label = "replayed"
        else:
            teacher, teacher_inputs = run_block(model, block, teacher, paths)
            student_inputs = None if index == 0 else run_block(model, block, student, paths)[1]
            modules, _, clamps = solve_block(model, paths, teacher_inputs, student_inputs, args, device)
            manifest["completed"].append(save_block(args.output_dir, index, modules, clamps))
            atomic_write_json(manifest_path, manifest)
            label = "converted"
        if index == 0:
            expected, _ = decoder_input(model, blocks[1], probe)
            torch.testing.assert_close(teacher["fit"][0][0], expected, rtol=0, atol=0)
        with replaced(model, modules):
            student, _ = run_block(model, block, student)
            if index == 0:
                expected, _ = decoder_input(model, blocks[1], probe)
                torch.testing.assert_close(student["fit"][0][0], expected, rtol=0, atol=0)
        print(f"Block {index + 1}/{len(blocks)} {label} in {perf_counter() - block_started:.1f} s", flush=True)

    states = {}
    for index, record in enumerate(manifest["completed"]):
        states.update(load_block(args.output_dir, index, record, paths_by_block[index]))
    if len(states) != 168:
        raise ValueError("expected a complete 168-matrix checkpoint")
    target = args.output_dir / "cascade.pt"
    atomic_torch_save(target, {"version": 1, "provenance": provenance, "blocks": list(range(len(blocks))),
                               "asym_strength": args.asym_strength, "layers": states})
    manifest.update(status="complete", checkpoint=file_fingerprint(target),
                    matrices=len(states), elapsed_seconds_this_run=perf_counter() - started,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
    atomic_write_json(manifest_path, manifest)
    print(f"Full cascade written to {target}", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asym-strength", type=float, default=0.15)
    args = parser.parse_args()
    if not math.isfinite(args.asym_strength) or not 0 < args.asym_strength <= 1:
        parser.error("asymmetric target strength must be in (0, 1]")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required for the FP16 Qwen conversion")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output_dir / ".conversion.lock", timeout=0):
        convert(args, device)


if __name__ == "__main__":
    main()
