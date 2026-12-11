"""Audit strict Qwen2.5-0.5B packing and compare selected decoder blocks.

For a matched-budget test, solve the same projections once on teacher
activations and once on the already converted prefix with asymmetric
targets. Evaluate both using the original T4 gate's held-out LM metrics.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from memory_native.donor.asym import asym_target_weights
from memory_native.donor.provenance import atomic_torch_save
from memory_native.ternary_v2 import PackedTernaryLinear, unpack_ternary
from memory_native.ternary_v2_recovery import gram
from ternary_v2_qwen_full_t4_gate import (
    DONOR, DONOR_SHA, REV, atomic_json, collect_chunk, eval_model, make_splits,
    set_module, shared_groups, warm_solve,
)


DATA_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


@contextmanager
def replaced(model, modules):
    original = {path: model.get_submodule(path) for path in modules}
    try:
        for path, module in modules.items():
            set_module(model, path, module)
        yield
    finally:
        for path, module in original.items():
            set_module(model, path, module)


def explicit_weight(state):
    tensors = state["tensors"]
    inverse = tensors["perm"].argsort().long()
    group_ids = inverse // state["group"]
    codes = unpack_ternary(tensors["packed"], state["in_features"])[:, inverse]
    weight = codes.float() * tensors["scales"][:, group_ids].float()
    weight.flatten()[tensors["salient_idx"].long()] = tensors["salient_val"].float()
    return weight


def check_packing(layer, inputs):
    state = layer.deployment_state()
    restored = PackedTernaryLinear.from_deployment_state(state, device=inputs.device)
    ref = explicit_weight(state).to(inputs.device)
    torch.testing.assert_close(ref, restored.visible_weight(), rtol=0, atol=0)
    bias = state["tensors"].get("bias")
    if bias is not None:
        bias = bias.to(inputs)
    expected = F.linear(inputs, ref.to(inputs.dtype), bias)
    actual = restored(inputs)
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    torch.testing.assert_close(layer(inputs), actual, rtol=0, atol=0)
    if restored.deployment_bytes() != layer.deployment_bytes():
        raise AssertionError("deployment-state round trip changed storage size")
    dense = nn.Linear(layer.in_features, layer.out_features, bias=bias is not None, device="meta")
    dense.weight = nn.Parameter(ref.to(inputs.dtype), requires_grad=False)
    if bias is not None:
        dense.bias = nn.Parameter(bias, requires_grad=False)
    return dense


def solve_block(model, paths, teacher, student, args, device):
    owners = shared_groups(paths)
    statistics = {}
    layers, references, clamps = {}, {}, {}
    for path in paths:
        teacher_x = teacher["fit"][path].to(device, torch.float32)
        student_x = teacher_x if student is None else student["fit"][path].to(device, torch.float32)
        owner = owners[path]
        if owner not in statistics:
            covariance = gram(student_x)
            cross = None if student is None else student_x.T @ teacher_x / len(student_x)
            statistics[owner] = covariance, cross
        covariance, cross = statistics[owner]
        original = model.get_submodule(path)
        target = original.weight.float()
        if cross is not None:
            target = asym_target_weights(target, covariance, cross, strength=args.asym_strength)
        layer, clamps[path] = warm_solve(target, original.bias, covariance, args)
        probe = teacher["selection"][path][:args.seq].to(device)
        references[path] = check_packing(layer, probe)
        layers[path] = layer
    return layers, references, clamps


def evaluate_arm(model, modules, splits, device, teacher_cache, original_params, original_bytes):
    original_layers = [model.get_submodule(path) for path in modules]
    weights = sum(layer.weight.numel() for layer in original_layers)
    replaced_bytes = sum(sum(p.nbytes for p in layer.parameters()) for layer in original_layers)
    packed_bytes = sum(layer.deployment_bytes() for layer in modules.values())
    with replaced(model, modules):
        metrics, _ = eval_model(model, splits["test"], device, teacher=teacher_cache)
    return {**metrics, "matrices": len(modules), "weights": weights,
            "packed_bytes": packed_bytes, "converted_bpw": 8 * packed_bytes / weights,
            "whole_model_bpw": 8 * (original_bytes - replaced_bytes + packed_bytes) / original_params}


def load_pinned_pilot(args, device, *, fit_windows=32, select_windows=8):
    from datasets import __version__ as datasets_version, load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    with (args.model_path / "model.safetensors").open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    if sha != DONOR_SHA:
        raise ValueError("pinned donor checkpoint checksum mismatch")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    args.data_revision = DATA_REVISION
    args.seq, args.fit_windows, args.select_windows, args.test_windows = 128, fit_windows, select_windows, 32
    args.group, args.refine_iters, args.salient_first = 128, 4, 0.0
    corpus = None
    corpus_sha256 = {}
    if args.corpus_dir is not None:
        files = {split: str(args.corpus_dir / f"{split}.parquet") for split in ("train", "validation")}
        for split, path in files.items():
            with open(path, "rb") as handle:
                corpus_sha256[split] = hashlib.file_digest(handle, "sha256").hexdigest()
        corpus = load_dataset("parquet", data_files=files)
    splits, corpus_info = make_splits(tokenizer, args, corpus=corpus)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, dtype=torch.float16, attn_implementation="eager",
    ).to(device).eval()
    provenance = {"donor": DONOR, "donor_revision": REV, "donor_sha256": sha,
                  "corpus": corpus_info, "corpus_sha256": corpus_sha256,
                  "transformers": transformers_version, "datasets": datasets_version}
    return model, splits, provenance


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path, help="Pinned train.parquet and validation.parquet")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 12, 23])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asym-strength", type=float, default=0.15)
    parser.add_argument("--save-cascade", type=Path, help="Save a packed subset for follow-up recovery")
    args = parser.parse_args()
    if sorted(set(args.layers)) != args.layers or not all(0 <= layer < 24 for layer in args.layers):
        parser.error("choose unique increasing decoder block indices from 0 to 23")
    if not 0 < args.asym_strength <= 1:
        parser.error("asymmetric target strength must be in (0, 1]")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.save_cascade is not None and (args.save_cascade.exists() or args.save_cascade == args.output):
        raise FileExistsError(args.save_cascade)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    if cuda:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    model, splits, provenance = load_pinned_pilot(args, device)
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    if embedding.weight is not head.weight:
        raise AssertionError("expected tied donor embedding and output head")
    original_params = sum(p.numel() for p in model.parameters())
    original_bytes = sum(p.nbytes for p in model.parameters())
    paths_by_block = {index: [path for path, module in model.named_modules()
                             if path.startswith(f"model.layers.{index}.") and isinstance(module, nn.Linear)]
                      for index in args.layers}
    if any(len(paths) != 7 for paths in paths_by_block.values()):
        raise ValueError("expected seven projections per selected Qwen2.5 block")

    donor, teacher_cache = eval_model(model, splits["test"], device)
    print(f"Donor PPL {donor['ppl']:.4f}", flush=True)
    result = {"status": "running", "device": str(device), "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(device) if cuda else None,
              "cuda_capability": torch.cuda.get_device_capability(device) if cuda else None,
              "cuda_scale_spd_backend": os.environ.get("MEMORY_NATIVE_CUDA_SPD", "triangular") if cuda else None,
              "cuda": torch.version.cuda, **provenance, "layers": args.layers,
              "group": args.group, "refine_iters": args.refine_iters, "asym_strength": args.asym_strength,
              "donor_eval": donor, "isolated_warm_blocks": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)
    atomic_json(args.output, result)

    heldout_ids = splits["test"][0].to(device)
    donor_logits = model(heldout_ids, use_cache=False).logits
    warm, sequential, dense, clamps, cascade_clamps = {}, {}, {}, {}, {}
    for index, paths in paths_by_block.items():
        teacher = collect_chunk(model, paths, splits, device)
        block, dense_block, block_clamps = solve_block(model, paths, teacher, None, args, device)
        warm.update(block)
        dense.update(dense_block)
        clamps.update(block_clamps)
        stats = evaluate_arm(model, block, splits, device, teacher_cache, original_params, original_bytes)
        result["isolated_warm_blocks"][str(index)] = stats
        print(f"Block {index}: isolated warm PPL {stats['ppl']:.4f}", flush=True)
        if sequential:
            with replaced(model, sequential):
                student = collect_chunk(model, paths, splits, device)
            block, _, block_clamps = solve_block(model, paths, teacher, student, args, device)
        sequential.update(block)
        cascade_clamps.update(block_clamps)
        atomic_json(args.output, result)

    with replaced(model, dense):
        dense_logits = model(heldout_ids, use_cache=False).logits
    with replaced(model, warm):
        warm_logits = model(heldout_ids, use_cache=False).logits
    torch.testing.assert_close(warm_logits, dense_logits, rtol=0, atol=0)
    torch.testing.assert_close(model(heldout_ids, use_cache=False).logits, donor_logits, rtol=0, atol=0)
    if model.get_input_embeddings() is not embedding or model.get_output_embeddings() is not head:
        raise AssertionError("model replacement disturbed the tied embedding/head")
    warm_metrics = evaluate_arm(model, warm, splits, device, teacher_cache, original_params, original_bytes)
    sequential_metrics = evaluate_arm(model, sequential, splits, device, teacher_cache, original_params, original_bytes)
    if warm_metrics["packed_bytes"] != sequential_metrics["packed_bytes"]:
        raise AssertionError("packed byte budget changed between arms")
    if args.save_cascade is not None:
        args.save_cascade.parent.mkdir(parents=True, exist_ok=True)
        args.save_cascade.touch(exist_ok=False)
        atomic_torch_save(args.save_cascade, {"version": 1, "provenance": provenance,
                                             "blocks": args.layers, "asym_strength": args.asym_strength,
                                             "layers": {path: layer.deployment_state()
                                                        for path, layer in sequential.items()}})
    result.update(status="complete", warm_eval=warm_metrics, cascade_eval=sequential_metrics,
                  warm_scale_floor_clamps=clamps, cascade_scale_floor_clamps=cascade_clamps,
                  warm_projection_parity_checks=len(warm), cascade_projection_parity_checks=len(sequential),
                  full_forward_checked_tokens=heldout_ids.numel(),
                  packed_vs_dense_logits_max_abs=float((warm_logits - dense_logits).abs().max()),
                  elapsed_seconds=perf_counter() - started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                  peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None)
    atomic_json(args.output, result)
    print(json.dumps({k: result[k]["ppl"] for k in ("donor_eval", "warm_eval", "cascade_eval")}), flush=True)


if __name__ == "__main__":
    main()
