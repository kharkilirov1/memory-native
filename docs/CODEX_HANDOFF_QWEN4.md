# Start here — Qwen4 low-bit conversion research (2026-12-11)

**Goal:** recover the original model's actual language/reasoning quality at very low bit rate, ultimately for Qwen4-35B-A3B. Target roughly 7–8 GB for the main model, with its large additional Engram/per-layer embedding separate. This target is **not yet achieved**. Do not trade accuracy for an impressive compression number. Do not confuse this project with Polaris-Stream inference speed, KV-cache compression, or MX6 pretraining.

## Current state (read before running)

- Branch: `research/ternary-v2`.
- Original Solver-v3 is GPTQ-like ternary, group scales, act-order, joint Hessian-aware alignment, optional salient channel. Strict Ternary V2 export stores five trits per byte plus scales, permutation and optional salient overrides. There is no hidden residual at deployment.
- Fused pair search is working: exact four changed-trit candidate combinations plus singles on an activation-correlated graph, cached Gram and incremental gradient; SM75 CUDA score selector. [Measured T4 mechanism gate](../research/results/TERNARY_V2_T4_2026_12_08.md): 11/11 checks, up to 3.58x search-core speedup, identical measured objective. This is NOT full conversion throughput or quality.
- Full Qwen2.5-0.5B T4 gate v1 failed at the first matrix on `torch.cholesky_solve` in PyTorch 2.11/cu130.
- Fixed CUDA solver: two triangular solves instead of CUDA potrs. Isolated preflight plus explicit CPU scale-only fallback. Source commit `a6557fa9bcf3d4ffd9d395c9fc6f0d67fbab13c0`.
- Full gate v2 subsequently **COMPLETED**, triangular CUDA backend, no fallback. The old monitor is stopped because the complete result was retrieved. [Exact key metrics](../research/results/ternary_v2_qwen_full_t4_v2_2026_12_09_summary.json); [Kaggle v2](https://www.kaggle.com/code/lirovkharki/mn-qwen2-5-full-decoder-ternary-t4-gate/2).

### Full model result — quality gate FAILED

Pinned original Qwen2.5-0.5B revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, original BF16 checkpoint checksum verified; FP16 execution. WikiText-2 raw revision `b08601e04326c79dfdd32d625aee71d232d685c3`, 4096 fit tokens, 1024 selection tokens, 4064 scored independent test targets. All 168 decoder linears, all 24 layers. Group128 FP16 scales, no salient overrides; the embedding/head/norm parameters remain original.

| Metric | Donor | Solver-v3 warm | Warm + fused sparse pair |
|---|---:|---:|---:|
| PPL | 24.2226 | 99,088.6291 | 84,231.5787 |
| NLL | 3.187286 | 11.503770 | 11.341325 |
| Teacher top64+tail KL | — | 7.597757 | 7.477046 |
| Teacher top1 agreement | 100% | 2.5098% | 2.3868% |

The search improved selection-set local MSE in all 168 matrices (mean reduction ~2.91%, as recorded by the completed monitor), but that metric was used for selecting candidates, not independent local validation. PPL is still catastrophic. A small relative improvement over a bad warm start is not retained intelligence. Do not deploy this conversion of the whole Qwen4 donor.

Exact tensor storage: 357,826,560 converted weights of 494,032,768 parameters; 78,425,088 packed decoder bytes, 1.753365 decoder bpw; entire model tensor bytes 350,782,208, 5.680307 whole-model bpw. Both arms identical byte budget. Original tensor bytes 988,065,536. No claim of a native GGUF container or fused inference path.

Times on one Tesla T4 (cu130): warm solver 524.16 s; graph 2.41 s; pair search 32.17 s; conversion 570.95 s; all 620.03 s; peak allocated VRAM 1,720,004,608 B (~1.60 GiB). Solver dominates time, but quality is now more important than speeding up this failed recipe.

## Run on a local NVIDIA machine (including Windows)

Use a temporary workspace permitted by the machine owner. Do not change drivers, install system services or save credentials on a shared PC. Reuse an existing working CUDA Python environment where possible, and check available disk and RAM. Python 3.11+ recommended. The pinned donor is ~1 GB; keep working space for dependencies and results. Use a compatible CUDA-enabled PyTorch build for the installed GPU and driver, not a CPU build. If PyTorch is missing choose its official installation command for the actual CUDA/driver/OS. Install a matching CuPy CUDA wheel only if necessary (e.g. cupy-cuda12x for CUDA 12, cupy-cuda13x for CUDA 13, after checking availability); never install multiple CuPy variants. The new Windows/non-T4 opt-in runner changes are not yet GPU-validated on the club's machine.

PowerShell from an authorized scratch directory:

```powershell
nvidia-smi
git clone --single-branch --branch research/ternary-v2 https://github.com/kharkilirov1/memory-native.git
cd memory-native
git rev-parse HEAD
python -c "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))"
python -m pip install -e ".[donor,corpus,dev]"
python -c "import cupy; print(cupy.__version__)"
$env:MEMORY_NATIVE_CUDA_SPD = "triangular"
python -m pytest tests/test_ptq_spd_t4.py tests/test_ternary_v2_pair_search.py -q
python tests/test_ptq_spd_t4.py --backend triangular --allow-other-cuda
python research/experiments/ternary_v2_t4_bench.py --device cuda:0 --include-fused --output local_pair_gate.json
```

Do not use `--require-t4` on a non-T4 GPU. The full runner defaults to strict T4 mode; opt into another GPU with `--allow-other-cuda`. Report GPU name, CC, PyTorch, CUDA, peak allocated/reserved memory, wall time; do not present local RTX timings as T4. If triangular preflight fails specifically due to GPU-library incompatibility, launch a **new process** with `MEMORY_NATIVE_CUDA_SPD=cpu` and preflight that backend. Do not silently fallback on numerical failures.

For a matched reproduction only (not the main research priority):

```powershell
python -u research/experiments/ternary_v2_qwen_full_t4_gate.py --allow-other-cuda --device cuda:0 --output-dir runs/local_full_baseline --data-revision b08601e04326c79dfdd32d625aee71d232d685c3 --seq 128 --fit-windows 32 --select-windows 8 --test-windows 32 --layer-chunk 4 --group 128 --refine-iters 4 --neighbors 8 --rounds 6 --row-tile 128
```

Choose a fresh output directory. This uses public pinned donor/corpus; results written after each matrix and both packed arms per layer chunk. Check available GPU memory, and do not start multiple GPU jobs in parallel. If using a limited-time shared machine, prioritize short experiments and save compact JSON/results/code to the repository or authorized user storage rather than depending on temporary local files. Never commit checkpoint binaries or tokens/credentials.

## Highest-priority work on the club GPU

1. Audit correctness of the failed all-decoder experiment BEFORE interpreting it as a fundamental impossibility. Check FP16 donor/teacher parity, exact packed vs explicit reconstructed dense linear outputs for every tested projection, permutations, scale rounding/floors, full graph replacement (including tied head), cumulative errors, numerical overflow/underflow, and independent evaluation. Check both original and converted forward passes with identical input. Distinguish actual code bugs from quantization error.
2. Reproduce a cheap layer/subset sensitivity sweep with teacher-forced independent selection and held-out test. Measure single layer, layer chunks, early/mid/late, attention versus gate/up/down. Use actual target-domain data, not only a synthetic matrix. Identify whether warm solver itself is defective or independent teacher-activation PTQ accumulates error. Do not use test data to choose candidates.
3. Compare at identical budget: stronger historical warm recipes (align/sym, refine4, 1% salient and activation-aware salient refit; separately matched saliency byte budget), sequential/student-activation cascade correction, scale alignment, asymmetric target reconstruction for composed SwiGLU, then bounded local KD. Compare to same-budget warm control, report both decoder and whole-model bpw. Changing saliency or scales changes budget; label explicitly. Use fresh held-out windows and EN/RU/code/math before making quality claims. Existing historical recipe documented in `research/results/PTQ_RECIPE_2026_10_17.md`. First fix the catastrophic dense quality result; do not spend the club session merely repeating the failed full baseline.
4. Once dense quality is promising, test actual MoE expert matrices and joint expert output using routed activations, including gate/up shared input and down post-SwiGLU input. Record per-expert routing coverage; unvisited experts are not calibrated. Use an original BF16 donor (do not call dequantized IQ1_S original). See [Qwen4 inventory and budget](../research/results/QWEN4_TARGET_AND_FULL_T4_GATE_2026_12_08.md). Actual local GGUF inventory: 41 stored blocks, 256 routed experts/block, 8 active per token, hidden=2048, intermediate=512, 31,488 expert matrices, 91.98% of main weights. Current format estimate 7.33 GB for expert matrices alone, main with remaining current spans ~9.23 GB, not the full target. Engram separate. At 4096 inputs average 128 routed visits/expert; adaptive coverage needed.
5. Preserve a strict warm control, matched storage, pinned versions, data split hashes, test coverage, explicit failed arms and negative results. Save durable small results and a concise report. No force-push; keep work on the research branch or a new branch from it. Avoid touching unrelated projects.

## Code map

- `src/memory_native/donor/ptq.py`: Solver-v3, scale alignment and SPD fix, MoE target handling.
- `src/memory_native/ternary_v2.py`: exact packed format and strict state/export.
- `src/memory_native/ternary_v2_pair_search.py`, `ternary_v2_pair_cuda.py`: pair optimizer and fused CUDA scoring.
- `src/memory_native/ternary_v2_recovery.py`, `ternary_v2_kd.py`: local asymmetric cascade, streamed recovery and KD.
- `research/experiments/ternary_v2_qwen_full_t4_gate.py`: matched full decoder experiment.
- `tests/test_ptq_spd_t4.py`, `tests/test_ternary_v2_pair_search.py`: regression/preflight.
- `docs/TERNARY_V2.md`: overall status, historical negative results, runner links.

**Decision:** prioritize quality recovery, accurate measurement and a strict bit budget; only then move to the 35B target. Do not claim 98–99% of original accuracy without matched task-level evidence.
