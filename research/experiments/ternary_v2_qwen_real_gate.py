"""Real Qwen2.5 donor partial-projection PTQ gate.

Uses disjoint calibration/search/selection/test token windows from a local
uint32 corpus prepared for the Qwen2.5 tokenizer family. Replaces only
explicitly named projections; remaining weights and biases are identical
in every arm. No whole-model ternary quality claim. CPU FP32 execution of
original donor weights; no training. A bounded pilot, not a production solver.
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
    for name,ids in items:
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
    for path in paths:
        def tap(mod,args,name=path):
            current[name].append(args[0].detach().reshape(-1,mod.in_features).float().clone())
        hooks.append(model.get_submodule(path).register_forward_pre_hook(tap))
    try:
        # Skip language-model head during activation extraction.
        for stage,items in stages.items():
            current={p:[] for p in paths}
            for _,ids in items:
                model.model(input_ids=ids,use_cache=False)
            result[stage]={p:torch.cat(current[p],dim=0) for p in paths}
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
    return float((x.double()@(dep.visible_weight().double()-w.double()).T).square().mean())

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
    a=p.parse_args(); torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    st=time.perf_counter()
    log("loading real donor (FP32 compute, original weight values)")
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,
             dtype=torch.float32,attn_implementation="eager").eval()
    paths=[f"model.layers.{i}.self_attn.{q}" for i in map(int,a.layers.split(",")) for q in a.projections.split(",")]
    items,meta=batches(Path(a.corpus),a.seq,a.per_domain,model.config.vocab_size)
    result={"status":"running","scope":"partial_projection_ptq","args":vars(a),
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
        state,_=solve_group_state(w,gram(acts["calib"][path]),group=a.group,C=11,
                     refine_iters=4,scale_refit="align",grid="sym",salient_first=0.,in_sweep_refit=False)
        warm=from_solver_state(state,group=a.group,config=TernaryV2Config(momentum_dtype="none"),
                               scale_dtype=torch.float32,bias=lin.bias).export()
        solve_sec=time.perf_counter()-t0
        sparse,info=improve(w,acts["search"][path],acts["select"][path],warm,a.neighbors,a.rounds,a.row_tile)
        wm=local_mse(w,warm,acts["test"][path]);sm=local_mse(w,sparse,acts["test"][path])
        rec={"path":path,"shape":list(w.shape),"weight_parameters":w.numel(),"warm_seconds":solve_sec,
             "warm_test_mse":wm,"sparse_test_mse":sm,"test_ratio":sm/wm,
             "deployment_bytes":warm.deployment_bytes(),**info}
        result["matrices"].append(rec)
        variants["warm"][path]=warm;variants["sparse"][path]=sparse
        log(json.dumps(rec));atomic_result(out,result)
    for arm,mods in variants.items():
        for path,mod in mods.items():set_module(model,path,mod)
        result[arm]=evaluate(model,items["test"])
        log(f"{arm} NLL={result[arm]['nll']:.6f} PPL={result[arm]['ppl']:.5f}")
        atomic_result(out,result)
    for path,mod in originals.items():set_module(model,path,mod)
    result.update(status="complete",converted_weight_parameters=sum(z["weight_parameters"] for z in result["matrices"]),
        converted_deployment_bytes=sum(z["deployment_bytes"] for z in result["matrices"]),
        elapsed_seconds=time.perf_counter()-st,process_peak_working_set_bytes=proc_peak())
    atomic_result(out,result);log(json.dumps({k:result[k] for k in ("status","donor","warm","sparse","converted_weight_parameters","converted_deployment_bytes","elapsed_seconds","process_peak_working_set_bytes")}))
if __name__=="__main__":main()
