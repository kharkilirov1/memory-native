"""Matched real Qwen2.5 donor PTQ gate (CPU reference or cached CUDA search).

Uses disjoint calibration/search/selection/test token windows. By default
replaces only explicitly named projections. --all-linears replaces every
decoder linear; embeddings, norms and lm_head are still original.
Teacher activation collection is offloaded to host memory. No training.
FP16 CUDA inference is optional on SM75/T4; solver/search math stays FP32.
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
import numpy as np
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from memory_native.donor.ptq import solve_group_state
from memory_native.ternary_v2 import TernaryV2Config, PackedTernaryLinear, from_solver_state, unpack_ternary
from memory_native.ternary_v2_recovery import gram
from memory_native.ternary_v2_pair_search import PairSearchConfig, search_packed
from ternary_v2_sparse_pair_gate import graph, choose

DOMAINS=("en","ru","code","math")

def log(s):
    print(s,flush=True)

def proc_peak():
    if os.name!="nt":
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    import ctypes
    from ctypes import wintypes
    class PM(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
            ("PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage",
             "QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage")]
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    k.GetCurrentProcess.restype=wintypes.HANDLE
    p=ctypes.WinDLL("psapi",use_last_error=True)
    p.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PM),wintypes.DWORD]
    m=PM();m.cb=ctypes.sizeof(m)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(m),m.cb):
        raise OSError(ctypes.get_last_error())
    return int(m.PeakWorkingSetSize)

def batches(root,seq,per_domain,vocab):
    if seq<2 or per_domain<1 or seq*per_domain>8192:
        raise ValueError("calibration/search/selection windows must be nonempty and disjoint")
    out={k:[] for k in ("calib","search","select","test")}
    meta=[]
    for domain in DOMAINS:
        for split in ("train","val"):
            file=root/f"{split}_{domain}.bin"
            arr=np.memmap(file,mode="r",dtype="<u4")
            for stage,offset in (("calib",0),("search",8192),("select",16384)) if split=="train" else (("test",4096),):
                for j in range(per_domain if stage!="test" else per_domain*2):
                    start=offset+j*seq
                    data=np.asarray(arr[start:start+seq],dtype=np.int64).copy()
                    if len(data)!=seq or data.min()<0 or data.max()>=vocab:
                        raise ValueError(f"invalid window {domain} {stage}")
                    out[stage].append((domain,torch.from_numpy(data).view(1,-1)))
                    meta.append({"domain":domain,"split":split,"stage":stage,"offset":start,
                                 "length":seq,"sha256":hashlib.sha256(data.astype("<u4").tobytes()).hexdigest()})
    hashes=[m["sha256"] for m in meta]
    if len(set(hashes))!=len(hashes):
        raise ValueError("duplicate token windows")
    return out,meta

@torch.no_grad()
def evaluate(model,items):
    accum={}
    device=next(model.parameters()).device
    for name,ids in items:
        ids=ids.to(device)
        z=model(input_ids=ids,use_cache=False).logits
        y=ids[:,1:].reshape(-1)
        loss=float(F.cross_entropy(z[:,:-1].float().reshape(-1,z.shape[-1]),y,reduction="sum"))
        if not math.isfinite(loss):raise FloatingPointError("nonfinite model loss")
        old=accum.get(name,[0.,0]);accum[name]=[old[0]+loss,old[1]+y.numel()]
    total=sum(v[0] for v in accum.values());count=sum(v[1] for v in accum.values())
    return {"nll":total/count,"ppl":math.exp(total/count),"tokens":count,
            "domains":{k:{"nll":a/b,"ppl":math.exp(a/b),"tokens":b} for k,(a,b) in accum.items()}}

@torch.no_grad()
def collect(model,paths,stages):
    result={};current={};hooks=[]
    device=next(model.parameters()).device
    # Q/K/V share inputs, as do gate/up in Qwen2.5. Keep one copy of each
    # shared group. Other model architectures are not assumed to share them.
    owners={}
    for path in paths:
        parent,_,leaf=path.rpartition(".")
        family=("qkv" if leaf in ("q_proj","k_proj","v_proj") else
                "gate_up" if leaf in ("gate_proj","up_proj") else leaf)
        key=(parent,family)
        owners[path]=key
    representative={}
    for path,key in owners.items():
        if key in representative:continue
        representative[key]=path
        def tap(mod,args,name=path):
            current[name].append(args[0].detach().reshape(-1,mod.in_features).to("cpu",copy=True))
        hooks.append(model.get_submodule(path).register_forward_pre_hook(tap))
    try:
        # Skip language-model head during activation extraction.
        for stage,items in stages.items():
            current={p:[] for p in representative.values()}
            for _,ids in items:
                model.model(input_ids=ids.to(device),use_cache=False)
            packed={p:torch.cat(current[p],dim=0) for p in current}
            result[stage]={p:packed[representative[key]] for p,key in owners.items()}
            log(f"collected {stage}: {sum(ids.numel() for _,ids in items)} tokens")
    finally:
        for h in hooks:h.remove()
    return result

@torch.no_grad()
def improve(w,x,sel,warm,k,rounds,row_tile):
    # Work in the solver's permuted coordinates. Bias cancels in local error.
    p=warm.perm.long()
    xp=x[:,p].double();sp=sel[:,p].double();wp=w[:,p].double()
    t=unpack_ternary(warm.packed,warm.in_features).double()
    s=warm.scales.double().repeat_interleave(warm.group,1)[:,:warm.in_features]
    st=time.perf_counter()
    edges=graph(xp,min(k,xp.shape[1]-1))
    build=time.perf_counter()-st
    best=t.clone();changed=0;initial_sel=0.;final_sel=0.
    st=time.perf_counter()
    for lo in range(0,t.shape[0],row_tile):
        hi=min(lo+row_tile,t.shape[0])
        q=t[lo:hi].clone();scale=s[lo:hi];target=wp[lo:hi]
        err=(q*scale-target)@xp.T
        mse=((q*scale-target)@sp.T).square().mean(1)
        initial_sel+=float(mse.sum())
        localbest=q.clone()
        for _ in range(rounds):
            new,err,_,_=choose(q,scale,xp,err,edges,tile=1024)
            if torch.equal(new,q):break
            q=new
            score=((q*scale-target)@sp.T).square().mean(1)
            take=score<mse
            localbest[take]=q[take];mse=torch.minimum(mse,score)
        changed+=int((localbest!=t[lo:hi]).sum())
        best[lo:hi]=localbest
        final_sel+=float(mse.sum())
    original=torch.empty_like(best);original[:,p]=best
    dep=PackedTernaryLinear(original,warm.scales,warm.group,perm=p,
        scale_dtype=warm.scales.dtype,bias=warm.bias)
    assert dep.deployment_bytes()==warm.deployment_bytes()
    return dep,{"edges":len(edges[0]),"edge_fraction":len(edges[0])/(xp.shape[1]*(xp.shape[1]-1)/2),
                "changed_trits":changed,"graph_seconds":build,"search_seconds":time.perf_counter()-st,
                "selection_mse_ratio":final_sel/max(initial_sel,1e-30)}

@torch.no_grad()
def local_mse(w,dep,x):
    # Keep FP64 diagnostics on CPU; SM75's slow FP64 units are not used
    # for the search or evaluation. Tile output rows for wide FFN matrices.
    x=x.to(device="cpu",dtype=torch.float64)
    q=dep.visible_weight().to("cpu")
    w=w.detach().to("cpu")
    total=0.
    for lo in range(0,w.shape[0],256):
        err=x@(q[lo:lo+256].double()-w[lo:lo+256].double()).T
        total+=float(err.square().sum())
    return total/(len(x)*w.shape[0])

def set_module(model,path,m):
    p,_,name=path.rpartition(".")
    setattr(model.get_submodule(p),name,m)

def atomic_result(path,result):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    os.replace(tmp,path)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True);p.add_argument("--corpus",required=True)
    p.add_argument("--output",required=True);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seq",type=int,default=64);p.add_argument("--per-domain",type=int,default=2)
    p.add_argument("--layers",default="0,11,23");p.add_argument("--projections",default="v_proj")
    p.add_argument("--group",type=int,default=128);p.add_argument("--neighbors",type=int,default=8)
    p.add_argument("--rounds",type=int,default=6);p.add_argument("--row-tile",type=int,default=16)
    p.add_argument("--device",default="cpu")
    p.add_argument("--backend",choices=("reference","cached"),default="reference")
    p.add_argument("--model-dtype",choices=("fp32","fp16"),default="fp32")
    p.add_argument("--all-linears",action="store_true")
    p.add_argument("--edge-tile",type=int,default=2048)
    p.add_argument("--score-backend",choices=("torch","cuda_fused"),default="torch")
    p.add_argument("--gram-budget-mib",type=int,default=512)
    p.add_argument("--salient-first",type=float,default=0.)
    p.add_argument("--scale-dtype",choices=("fp32","fp16"),default="fp32")
    a=p.parse_args(); torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    device=torch.device(a.device)
    dtype=torch.float32 if a.model_dtype=="fp32" else torch.float16
    scale_dtype=torch.float32 if a.scale_dtype=="fp32" else torch.float16
    if not 0<=a.salient_first<1:raise ValueError("invalid salient fraction")
    if a.backend=="reference" and (device.type!="cpu" or a.salient_first!=0):
        raise ValueError("reference path is CPU-only and has no salient overrides")
    if a.score_backend=="cuda_fused" and (a.backend!="cached" or device.type!="cuda"):
        raise ValueError("cuda_fused requires --backend cached and a CUDA device")
    torch.set_float32_matmul_precision("highest")
    if device.type=="cuda":
        if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.reset_peak_memory_stats(device)
    cfg=PairSearchConfig(neighbors=a.neighbors,rounds=a.rounds,row_tile=a.row_tile,
                         edge_tile=a.edge_tile,gram_budget_mib=a.gram_budget_mib,
                         score_backend=a.score_backend)
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    st=time.perf_counter()
    log(f"loading real donor ({a.model_dtype} compute on {device})")
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,
             torch_dtype=dtype,attn_implementation="eager").to(device).eval()
    if model.config.model_type!="qwen2":raise ValueError("this runner's shared activation assumption is Qwen2-specific")
    paths=([p for p,m in model.named_modules() if p.startswith("model.layers.") and isinstance(m,torch.nn.Linear)]
           if a.all_linears else
           [f"model.layers.{i}.self_attn.{q}" for i in map(int,a.layers.split(",")) for q in a.projections.split(",")])
    if not paths:raise ValueError("no target linears")
    items,meta=batches(Path(a.corpus),a.seq,a.per_domain,model.config.vocab_size)
    result={"status":"running","scope":"all_decoder_linears_ptq" if a.all_linears else "partial_projection_ptq","args":vars(a),
            "device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
            "torch":torch.__version__,"model_type":model.config.model_type,
            "model_config": {"hidden_size":model.config.hidden_size,"num_hidden_layers":model.config.num_hidden_layers,
                             "vocab_size":model.config.vocab_size},
            "windows":meta,"matrices":[],
            "total_parameters":sum(p.numel() for p in model.parameters())}
    atomic_result(out,result)
    baseline=evaluate(model,items["test"]);result["donor"]=baseline
    log(f"donor NLL={baseline['nll']:.6f} PPL={baseline['ppl']:.5f}")
    acts=collect(model,paths,{k:items[k] for k in ("calib","search","select","test")})
    originals={path:model.get_submodule(path) for path in paths}
    variants={"warm":{},"sparse":{}}
    for path,lin in originals.items():
        w=lin.weight.detach().float()
        log(f"solving {path} {tuple(w.shape)}")
        t0=time.perf_counter()
        state,_q=solve_group_state(w,gram(acts["calib"][path],device=device),group=a.group,C=11,
                     refine_iters=4,scale_refit="align",grid="sym",salient_first=a.salient_first,in_sweep_refit=False)
        scales,t,c,perm,salient_idx,salient_val=state
        warm=PackedTernaryLinear(t,scales,a.group,perm=perm,salient_idx=salient_idx,
                                 salient_val=salient_val,bias=lin.bias,scale_dtype=scale_dtype)
        del state,_q,scales,t,c,perm,salient_idx,salient_val
        if device.type=="cuda":torch.cuda.synchronize(device)
        solve_sec=time.perf_counter()-t0
        x=acts["search"][path].to(device,dtype=torch.float32)
        sel=acts["select"][path].to(device,dtype=torch.float32)
        if a.backend=="cached":
            sparse,info=search_packed(w,x,sel,warm,cfg)
        else:
            sparse,info=improve(w,x,sel,warm,a.neighbors,a.rounds,a.row_tile)
        del x,sel
        wm=local_mse(w,warm,acts["test"][path]);sm=local_mse(w,sparse,acts["test"][path])
        rec={"path":path,"shape":list(w.shape),"weight_parameters":w.numel(),"warm_seconds":solve_sec,
             "warm_test_mse":wm,"sparse_test_mse":sm,"test_ratio":sm/wm,
             "deployment_bytes":warm.deployment_bytes(),**info}
        result["matrices"].append(rec)
        variants["warm"][path]=warm.cpu();variants["sparse"][path]=sparse.cpu()
        del w
        for stage in acts:acts[stage].pop(path)
        log(json.dumps(rec));atomic_result(out,result)
    for arm,mods in variants.items():
        for path,mod in mods.items():set_module(model,path,mod.to(device))
        result[arm]=evaluate(model,items["test"])
        log(f"{arm} NLL={result[arm]['nll']:.6f} PPL={result[arm]['ppl']:.5f}")
        atomic_result(out,result)
        for path,mod in mods.items():
            set_module(model,path,originals[path]);mod.cpu()
    result.update(status="complete",converted_weight_parameters=sum(z["weight_parameters"] for z in result["matrices"]),
        converted_deployment_bytes=sum(z["deployment_bytes"] for z in result["matrices"]),
        elapsed_seconds=time.perf_counter()-st,process_peak_working_set_bytes=proc_peak(),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None)
    atomic_result(out,result);log(json.dumps({k:result[k] for k in ("status","donor","warm","sparse","converted_weight_parameters","converted_deployment_bytes","elapsed_seconds","process_peak_working_set_bytes")}))
if __name__=="__main__":main()
