"""Matched single-device CUDA benchmark for cached-Gram strict pair search.

Times the search core on identical FP32 operands/graphs, with no BF16 or
TF32 requirement. Baseline recomputes g from activations and enumerates
all 9 trit pairs per edge. Optimized arm caches g/H and checks 4 pairs.
The exact graph construction is timed separately. Synthetic operands,
not language-model quality or whole-conversion throughput.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from memory_native.ternary_v2_pair_search import (
    PairSearchConfig, build_pair_graph, accepted_move,
)


def sync(dev):
    if dev.type=="cuda":torch.cuda.synchronize(dev)


@torch.no_grad()
def baseline(t,s,x,e,pg,edge_tile):
    """Matched legacy nine-candidate round, same numerical acceptance."""
    g=e@x/len(x)
    R,n=t.shape;dev=t.device;r=torch.arange(R,device=dev)
    levels=t.new_tensor([-1,0,1])
    d=(levels-t[...,None])*s[...,None]
    a=2*g[...,None]*d+pg.diag[None,:,None]*d.square()
    best,idx=a.flatten(1).min(1)
    p=idx//3;q=p.clone();dp=d[r,p,idx%3];dq=torch.zeros_like(dp)
    for lo in range(0,len(pg.i),edge_tile):
        hi=min(lo+edge_tile,len(pg.i));ii,jj=pg.i[lo:hi],pg.j[lo:hi]
        z=a[:,ii,:,None]+a[:,jj,None,:]+2*pg.hij[None,lo:hi,None,None]*d[:,ii,:,None]*d[:,jj,None,:]
        val,ix=z.flatten(1).min(1)
        take=val<best;k=ix//9;pi,qi=ii[k],jj[k]
        p=torch.where(take,pi,p);q=torch.where(take,qi,q)
        dp=torch.where(take,d[r,pi,(ix%9)//3],dp)
        dq=torch.where(take,d[r,qi,ix%3],dq)
        best=torch.minimum(best,val)
    shift=dp[:,None]*x[:,p].T+dq[:,None]*x[:,q].T
    lin=2*e*shift;quad=shift.square()
    cost=(lin+quad).mean(1)
    tol=16*torch.finfo(x.dtype).eps*(lin.abs()+quad).mean(1)+torch.finfo(x.dtype).tiny
    ok=(best<0)&(cost < -tol)&torch.isfinite(cost)
    dp=torch.where(ok,dp,0.);dq=torch.where(ok,dq,0.)
    out=t.clone()
    out[r,p]=(t[r,p]+dp/s[r,p]).round().clamp(-1,1)
    out[r,q]=torch.where(p==q,out[r,q],(t[r,q]+dq/s[r,q]).round().clamp(-1,1))
    return out,e+torch.where(ok[:,None],shift,0.)


@torch.no_grad()
def fixture(n,rows,tokens,device,seed):
    rng=torch.Generator().manual_seed(seed)
    x=torch.randn(tokens,n,generator=rng).to(device)
    # Inject shared factors so retained edges have meaningful correlations.
    shared=torch.randn(tokens,(n+15)//16,generator=rng).to(device)
    x=x*.7+shared.repeat_interleave(16,dim=1)[:,:n]
    target=torch.randn(rows,n,generator=rng).to(device)*.1
    s=torch.full_like(target,.14)
    t=(target/s).round().clamp(-1,1)
    return x,target,s,t


@torch.no_grad()
def run_case(n,rows,tokens,device,rounds,repeats,cfg,include_fused=False):
    x,target,s,t0=fixture(n,rows,tokens,device,19+n)
    sync(device);start=time.perf_counter();pg=build_pair_graph(x,cfg);sync(device)
    graph_s=time.perf_counter()-start
    e0=(t0*s-target)@x.T
    # Compare one-step cost to legacy at a common point, then separately
    # verify each final objective with a fresh GEMM.
    a,ae=baseline(t0,s,x,e0,pg,cfg.edge_tile)
    b,be,bg,*_=accepted_move(t0,s,x,e0,e0@x/len(x),pg,edge_tile=cfg.edge_tile)
    assert torch.allclose(ae.square().mean(1),be.square().mean(1),rtol=3e-5,atol=3e-5), "one-step parity"
    assert torch.allclose(bg,be@x/len(x),rtol=3e-4,atol=3e-5), "incremental g parity"
    if include_fused:
        c,ce,cg,*_=accepted_move(t0,s,x,e0,e0@x/len(x),pg,score_backend="cuda_fused")
        assert torch.allclose(be.square().mean(1),ce.square().mean(1),rtol=3e-5,atol=3e-5), "fused one-step parity"
    def run(arm):
        opt=arm!="recompute9"
        t=t0.clone();e=e0.clone()
        g=e@x/len(x) if opt else None
        for j in range(rounds):
            if opt:
                t,e,g,*_=accepted_move(t,s,x,e,g,pg,edge_tile=cfg.edge_tile,
                    score_backend="cuda_fused" if arm=="fused4" else "torch")
                if (j+1)%cfg.refresh==0:
                    e=(t*s-target)@x.T;g=e@x/len(x)
            else:
                t,e=baseline(t,s,x,e,pg,cfg.edge_tile)
        return t,e
    arms=["recompute9","cached4"]+["fused4"]*int(include_fused)
    for arm in arms:run(arm)
    sync(device)
    result={"width":n,"rows":rows,"tokens":tokens,"edges":len(pg.i),
            "gram_bytes":pg.H.numel()*pg.H.element_size(),"graph_seconds":graph_s,
            "rounds":rounds,"initial_mse":float(e0.square().mean()),"arms":{}}
    for arm in arms:
        ts=[];mem=[]
        for _ in range(repeats):
            sync(device)
            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device);base=torch.cuda.memory_allocated(device)
            start=time.perf_counter();t,e=run(arm);sync(device)
            ts.append(time.perf_counter()-start)
            if device.type=="cuda":mem.append(torch.cuda.max_memory_allocated(device)-base)
        exact=((t*s-target)@x.T).square().mean()
        assert float(exact)<=result["initial_mse"]+1e-6
        result["arms"][arm]={"seconds":statistics.median(ts),
            "times":ts,"peak_incremental_bytes":max(mem) if mem else None,"final_mse":float(exact)}
    aa,bb=result["arms"]["recompute9"],result["arms"]["cached4"]
    result["speedup"]=aa["seconds"]/bb["seconds"]
    result["final_mse_relative_delta"]=(bb["final_mse"]-aa["final_mse"])/aa["final_mse"]
    if include_fused:
        cc=result["arms"]["fused4"]
        result["fused_speedup"]=aa["seconds"]/cc["seconds"]
        result["fused_mse_relative_delta"]=(cc["final_mse"]-aa["final_mse"])/aa["final_mse"]
        assert abs(result["fused_mse_relative_delta"])<1e-4, "fused trajectory objective mismatch"
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--widths",default="896,2048,4864")
    p.add_argument("--rows",type=int,default=64)
    p.add_argument("--tokens",type=int,default=512)
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--edge-tile",type=int,default=2048)
    p.add_argument("--neighbors",type=int,default=8)
    p.add_argument("--require-t4",action="store_true")
    p.add_argument("--include-fused",action="store_true")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    dev=torch.device(a.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if dev.type=="cuda":
        if not torch.cuda.is_available():raise RuntimeError("CUDA not available")
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False
        name=torch.cuda.get_device_name(dev);cc=list(torch.cuda.get_device_capability(dev))
        if a.require_t4 and ("T4" not in name or cc!=[7,5]):raise RuntimeError(f"not a T4: {name} cc={cc}")
    else:
        name="CPU";cc=None
        if a.require_t4:raise ValueError("T4 requested for non-CUDA device")
    cfg=PairSearchConfig(neighbors=a.neighbors,rounds=a.rounds,row_tile=a.rows,edge_tile=a.edge_tile)
    result={"device":name,"cc":cc,"torch":torch.__version__,"cuda":torch.version.cuda,"args":vars(a),"cases":[]}
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    for n in map(int,a.widths.split(",")):
        v=run_case(n,a.rows,a.tokens,dev,a.rounds,a.repeats,cfg,a.include_fused)
        result["cases"].append(v)
        print(json.dumps(v),flush=True)
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
        tmp.replace(out)
    print("COMPLETE",flush=True)


if __name__=="__main__":main()
