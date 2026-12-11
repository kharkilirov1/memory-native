"""Qwen2.5-0.5B all-decoder-linear matched PTQ gate on a single Tesla T4.

Pilot for Qwen4 MoE: strict 1.6-bit packed trits + FP16 group scales,
one layer chunk of teacher activations at a time, independent selection
and test. Both arms have identical calibration data and deploy bytes.
This dense Qwen2 runner is NOT a Qwen4 or fully streamed donor loader.
No embeddings, norms or output head are quantized; no KD or training.
Public pinned BF16 donor and public WikiText-2 raw corpus only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import torch
from torch.nn import functional as F

from memory_native.donor.ptq import gptq_group_ternary
from memory_native.ternary_v2 import PackedTernaryLinear
from memory_native.ternary_v2_recovery import gram
from memory_native.ternary_v2_pair_search import PairSearchConfig, search_packed
from memory_native.ternary_v2_pair_cuda import _kernels

DONOR="Qwen/Qwen2.5-0.5B"
REV="060db6499f32faf8b98477b0a26969ef7d8b9987"
DONOR_SHA="88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
DATA="Salesforce/wikitext"
CONFIG="wikitext-2-raw-v1"

def peak_host_rss_bytes():
    """Peak resident/working-set bytes on Linux and Windows."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                 "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                 "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    import sys
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == "darwin" else 1024)


def log(message):
    print(message,flush=True)

def atomic_json(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    os.replace(temp,path)

def token_windows(ds,tokenizer,lo,hi,count,seq):
    # Tokenize only the required prefix of a pre-defined row partition.
    # Fit/selection partitions are disjoint by construction.
    need=count*seq
    ids=[]
    for start in range(lo,hi,32):
        text=ds[start:min(hi,start+32)]["text"]
        text=[v for v in text if v.strip()]
        if text:
            vals=tokenizer(text,add_special_tokens=False,return_attention_mask=False)["input_ids"]
            for v in vals:
                ids.extend(v)
                ids.append(tokenizer.eos_token_id)
        if len(ids)>=need:break
    if len(ids)<need:raise ValueError("not enough public corpus tokens")
    return [torch.tensor(ids[i:i+seq],dtype=torch.long).view(1,-1) for i in range(0,need,seq)]

def make_splits(tokenizer,a, *, corpus=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    if corpus is not None and not a.data_revision:
        raise ValueError("a local corpus requires the corresponding dataset revision")
    revision=a.data_revision or HfApi().dataset_info(DATA,timeout=30).sha
    d=load_dataset(DATA,CONFIG,revision=revision) if corpus is None else corpus
    train,valid=d["train"],d["validation"]
    splits={
      "fit":token_windows(train,tokenizer,0,len(train)//4,a.fit_windows,a.seq),
      "selection":token_windows(train,tokenizer,3*len(train)//4,len(train),a.select_windows,a.seq),
      "test":token_windows(valid,tokenizer,0,len(valid),a.test_windows,a.seq),
    }
    hashes={}
    for key,items in splits.items():
        hashes[key]=[hashlib.sha256(x.numpy().astype("<u4").tobytes()).hexdigest() for x in items]
    all_h=[h for v in hashes.values() for h in v]
    if len(set(all_h))!=len(all_h):raise ValueError("duplicate windows across splits")
    return splits,{"dataset":DATA,"config":CONFIG,"revision":revision,"window_hashes":hashes,
        "tokens":{k:sum(x.numel() for x in v) for k,v in splits.items()}}

@torch.no_grad()
def eval_model(model,items,device,teacher=None):
    loss=kl=0.;count=match=0;cache=[];windows=[]
    for k,ids in enumerate(items):
        ids=ids.to(device)
        logits=model(input_ids=ids,use_cache=False).logits[0,:-1].float()
        logp=F.log_softmax(logits,dim=-1)
        y=ids[0,1:]
        ce=-logp.gather(1,y[:,None]).squeeze(1)
        if not bool(torch.isfinite(ce).all()):raise FloatingPointError("nonfinite LM loss")
        n=len(y);count+=n;loss+=float(ce.sum())
        entry={"nll_sum":float(ce.sum()),"tokens":n}
        if teacher is None:
            lp,ix=logp.topk(64,dim=-1)
            cache.append((ix.cpu(),lp.cpu()))
        else:
            ix,lp=teacher[k];ix=ix.to(device);lp=lp.to(device)
            lq=logp.gather(1,ix)
            p=lp.exp()
            pt=(1-p.sum(-1)).clamp_min(0)
            qt=(1-lq.exp().sum(-1)).clamp_min(1e-30)
            value=(p*(lp-lq)).sum(-1)+pt*(pt.clamp_min(1e-30).log()-qt.log())
            if not bool(torch.isfinite(value).all()):raise FloatingPointError("nonfinite KL")
            kl+=float(value.sum())
            match+=int((logp.argmax(-1)==ix[:,0]).sum())
            entry["top64_tail_kl_sum"]=float(value.sum())
        windows.append(entry)
    stats={"nll":loss/count,"ppl":math.exp(loss/count),"tokens":count,"windows":windows}
    if teacher is not None:stats.update(teacher_top64_tail_kl=kl/count,teacher_top1_agreement=match/count)
    return stats,cache

def shared_groups(paths):
    owners={};rep={}
    for name in paths:
        parent,_,leaf=name.rpartition(".")
        family="qkv" if leaf in ("q_proj","k_proj","v_proj") else "gate_up" if leaf in ("gate_proj","up_proj") else leaf
        key=(parent,family)
        rep.setdefault(key,name)
        owners[name]=rep[key]
    return owners

@torch.no_grad()
def collect_chunk(model,paths,splits,device):
    # Qwen2-only input sharing: q/k/v and gate/up read the same activation.
    # A chunk retains only its unique inputs on host, never all H matrices.
    owners=shared_groups(paths)
    reps=list(dict.fromkeys(owners.values()))
    out={};parts={};hooks=[]
    for name in reps:
        def tap(mod,args,key=name):
            x=args[0].detach().reshape(-1,mod.in_features)
            parts[key].append(x.to(device="cpu",copy=True))
        hooks.append(model.get_submodule(name).register_forward_pre_hook(tap))
    try:
        for stage in ("fit","selection"):
            parts={p:[] for p in reps}
            for ids in splits[stage]:
                model.model(input_ids=ids.to(device),use_cache=False)
            data={p:torch.cat(v,0) for p,v in parts.items()}
            expected=sum(x.numel() for x in splits[stage])
            if any(len(v)!=expected for v in data.values()):raise ValueError("activation coverage mismatch")
            out[stage]={p:data[owners[p]] for p in paths}
    finally:
        for h in hooks:h.remove()
    return out

def sync(device):
    torch.cuda.synchronize(device)

def set_module(model,path,module):
    p,_,name=path.rpartition(".")
    setattr(model.get_submodule(p),name,module)

@torch.no_grad()
def warm_solve(w,bias,H,a):
    # No legacy residual/counter state is allocated: deployment-only solver.
    _,scales,t,perm,_,(idx,val)=gptq_group_ternary(w,H,group=a.group,
        refine_iters=a.refine_iters,scale_refit="align",grid="sym",
        salient_first=a.salient_first,return_perm=True,return_salient=True)
    # FP16 smallest positive subnormal, prevent 1e-8 solver floor -> zero
    # scale on completely inactive groups. Count every such storage change.
    floor=2.0**-24
    clamped=int((scales<floor).sum())
    scales=scales.clamp_min(floor)
    return PackedTernaryLinear(t,scales,a.group,perm=perm,salient_idx=idx,
        salient_val=val,bias=bias,scale_dtype=torch.float16),clamped

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--allow-other-cuda",action="store_true",help="Opt in to an NVIDIA GPU other than T4; report timings separately")
    p.add_argument("--model-path")
    p.add_argument("--data-revision")
    p.add_argument("--seq",type=int,default=128)
    p.add_argument("--fit-windows",type=int,default=32)
    p.add_argument("--select-windows",type=int,default=8)
    p.add_argument("--test-windows",type=int,default=32)
    p.add_argument("--layer-chunk",type=int,default=4)
    p.add_argument("--group",type=int,default=128)
    p.add_argument("--refine-iters",type=int,default=4)
    p.add_argument("--neighbors",type=int,default=8)
    p.add_argument("--rounds",type=int,default=6)
    p.add_argument("--row-tile",type=int,default=128)
    p.add_argument("--salient-first",type=float,default=0.)
    p.add_argument("--no-save-packed",action="store_true")
    a=p.parse_args()
    if min(a.seq-1,a.fit_windows,a.select_windows,a.test_windows,a.layer_chunk,a.group,a.rounds,a.row_tile)<1:
        raise ValueError("invalid positive dimensions")
    if not 0<=a.salient_first<1:raise ValueError("invalid salient fraction")
    device=torch.device(a.device)
    if device.type!="cuda" or not torch.cuda.is_available():raise RuntimeError("CUDA required")
    torch.cuda.set_device(device)
    if not a.allow_other_cuda and ("T4" not in torch.cuda.get_device_name(device) or torch.cuda.get_device_capability(device)!=(7,5)):
        raise RuntimeError("T4 required by default; use --allow-other-cuda for a separately labelled local NVIDIA experiment")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats(device)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    result_path=out/"qwen_full_gate.json"
    if result_path.exists():raise FileExistsError(result_path)
    result={"status":"initializing","stage":"nvrtc","args":vars(a),"device":torch.cuda.get_device_name(device),
            "cc":list(torch.cuda.get_device_capability(device)),"torch":torch.__version__,"cuda":torch.version.cuda,
            "donor":DONOR,"donor_revision":REV,"matrices":[],"shards":[],
            "cuda_spd_backend":os.environ.get("MEMORY_NATIVE_CUDA_SPD","triangular")}
    atomic_json(result_path,result)
    start=time.perf_counter();_kernels(device.index or 0)
    log("NVRTC_COMPILE_PASS")
    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM,AutoTokenizer
        result["stage"]="donor_download";atomic_json(result_path,result)
        root=Path(a.model_path or snapshot_download(DONOR,revision=REV,allow_patterns=["*.json","*.safetensors","*.txt","tokenizer*"],max_workers=2))
        with (root/"model.safetensors").open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        if sha!=DONOR_SHA:raise ValueError("pinned BF16 checkpoint checksum mismatch")
        result["donor_sha256"]=sha
        log("DONOR_CHECKSUM_PASS")
        result["stage"]="public_corpus";atomic_json(result_path,result)
        tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
        splits,meta=make_splits(tokenizer,a);result["corpus"]=meta
        log("PUBLIC_CORPUS_READY "+json.dumps(meta["tokens"]))
        result["stage"]="teacher_load";atomic_json(result_path,result)
        model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,
            torch_dtype=torch.float16,attn_implementation="eager").to(device).eval()
        if model.config.model_type!="qwen2":raise ValueError("unsupported model layout")
        n_layers=model.config.num_hidden_layers
        paths=[p for p,m in model.named_modules() if p.startswith("model.layers.") and isinstance(m,torch.nn.Linear)]
        # Qwen2 must have 7 decoder projections per block. Fail closed on other layouts.
        if len(paths)!=7*n_layers:raise ValueError("incomplete decoder projection coverage")
        originals={p:model.get_submodule(p) for p in paths}
        original_params=sum(p.numel() for p in model.parameters())
        original_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
        covered=sum(m.weight.numel() for m in originals.values())
        covered_bytes=sum(m.weight.numel()*m.weight.element_size()+(m.bias.numel()*m.bias.element_size() if m.bias is not None else 0) for m in originals.values())
        result.update(status="running",stage="teacher_eval",layers=n_layers,target_matrices=len(paths),
            total_parameters=original_params,converted_weight_parameters=covered,
            converted_weight_fraction=covered/original_params,original_parameter_bytes=original_bytes,
            unconverted_parameter_bytes=original_bytes-covered_bytes)
        atomic_json(result_path,result)
        donor_eval,teacher_cache=eval_model(model,splits["test"],device)
        result["donor_eval"]=donor_eval
        log("DONOR_PPL "+str(donor_eval["ppl"]))
        cfg=PairSearchConfig(neighbors=a.neighbors,rounds=a.rounds,row_tile=a.row_tile,
            gram_budget_mib=512,score_backend="cuda_fused")
        variants={"warm":{},"sparse":{}}
        result["stage"]="converting";atomic_json(result_path,result)
        convert_start=time.perf_counter()
        for lo in range(0,n_layers,a.layer_chunk):
            hi=min(lo+a.layer_chunk,n_layers)
            group_paths=[p for p in paths if lo<=int(p.split(".")[2])<hi]
            sync(device);st=time.perf_counter()
            acts=collect_chunk(model,group_paths,splits,device);sync(device)
            log(f"ACTIVATIONS {lo}:{hi} seconds={time.perf_counter()-st:.3f}")
            # Reuse the warm-start Gram within each identical-input family.
            owners=shared_groups(group_paths)
            grams={}
            chunk={"warm":{},"sparse":{}}
            for path in group_paths:
                lin=originals[path];w=lin.weight.detach().float()
                fit=acts["fit"][path].to(device,dtype=torch.float32)
                sel=acts["selection"][path].to(device,dtype=torch.float32)
                sync(device);st=time.perf_counter()
                key=owners[path]
                if key not in grams:grams[key]=gram(fit,device=device)
                H=grams[key]
                warm,clamped=warm_solve(w,lin.bias,H,a)
                sync(device);warm_s=time.perf_counter()-st
                pair,info=search_packed(w,fit,sel,warm,cfg)
                assert pair.deployment_bytes()==warm.deployment_bytes()
                rec={"path":path,"shape":list(w.shape),"weights":w.numel(),
                    "packed_bytes":warm.deployment_bytes(),"scale_floor_clamps":clamped,
                    "warm_seconds":warm_s,**info}
                result["matrices"].append(rec)
                variants["warm"][path]=warm.cpu();variants["sparse"][path]=pair.cpu()
                if not a.no_save_packed:
                    chunk["warm"][path]=warm.deployment_state()
                    chunk["sparse"][path]=pair.deployment_state()
                del w,fit,sel,H
                if not any(owners[q]==key and q not in variants["warm"] for q in group_paths):grams.pop(key)
                log("MATRIX "+json.dumps({"done":len(result["matrices"]),"total":len(paths),**rec}))
                atomic_json(result_path,result)
            if not a.no_save_packed:
                for arm,state in chunk.items():
                    folder=out/"packed_states"/arm;folder.mkdir(parents=True,exist_ok=True)
                    target=folder/f"layers_{lo:02d}_{hi:02d}.pt"
                    tmp=target.with_suffix(".tmp")
                    torch.save(state,tmp);os.replace(tmp,target)
                    result["shards"].append({"arm":arm,"path":str(target.relative_to(out)),
                                             "file_bytes":target.stat().st_size})
                del chunk
            del acts,grams
            result["completed_layers"]=hi
            atomic_json(result_path,result)
        sync(device);result["conversion_seconds"]=time.perf_counter()-convert_start
        assert len(result["matrices"])==len(paths)
        assert sum(q["weights"] for q in result["matrices"])==covered
        packed=sum(q["packed_bytes"] for q in result["matrices"])
        result.update(packed_decoder_bytes=packed,decoder_bpw=8*packed/covered,
            whole_model_tensor_bytes=packed+result["unconverted_parameter_bytes"],
            whole_model_bpw=8*(packed+result["unconverted_parameter_bytes"])/original_params,
            warm_seconds=sum(q["warm_seconds"] for q in result["matrices"]),
            graph_seconds=sum(q["graph_seconds"] for q in result["matrices"]),
            search_seconds=sum(q["search_seconds"] for q in result["matrices"]))
        for arm,mods in variants.items():
            result["stage"]="eval_"+arm;atomic_json(result_path,result)
            for path,mod in mods.items():set_module(model,path,mod.to(device))
            stats,_=eval_model(model,splits["test"],device,teacher=teacher_cache)
            result[arm+"_eval"]=stats
            log(arm.upper()+"_PPL "+str(stats["ppl"]))
            atomic_json(result_path,result)
            for path,mod in mods.items():
                set_module(model,path,originals[path]);mod.cpu()
        result.update(status="complete",stage="complete",elapsed_seconds=time.perf_counter()-start,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
            peak_host_rss_bytes=peak_host_rss_bytes())
        atomic_json(result_path,result)
        log("COMPLETE "+json.dumps({k:result[k] for k in ("decoder_bpw","whole_model_bpw","warm_seconds","search_seconds","conversion_seconds","peak_cuda_allocated_bytes")}))
    except BaseException as exc:
        result.update(status="error",error=repr(exc),elapsed_seconds=time.perf_counter()-start)
        atomic_json(result_path,result)
        raise

if __name__=="__main__":main()
