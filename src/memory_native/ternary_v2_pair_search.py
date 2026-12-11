"""Bounded-memory sparse strict ternary search for CPU and CUDA (SM75/T4).

Fixed scales, optional frozen salient overrides. The research reference
scores nine candidates per edge and rebuilds g from all tokens every
round. Here only the two genuinely different trits at each endpoint
are scored (four candidates); singles are scored separately. An FP32
Gram cache supplies incremental gradient updates. Actual activation
residuals verify each accepted move. FP64 is available as an oracle.

No claim of global optimality or end-to-end network loss monotonicity.
CUDA path uses ordinary PyTorch kernels, not BF16/TF32/Triton requirements.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import torch

from .ternary_v2 import PackedTernaryLinear, unpack_ternary


@dataclass(frozen=True)
class PairSearchConfig:
    neighbors: int = 8
    rounds: int = 12
    row_tile: int = 64
    edge_tile: int = 2048
    graph_block: int = 128
    refresh: int = 8
    gram_budget_mib: int = 512
    precision: str = "fp32"
    score_backend: str = "torch"  # explicit cuda_fused uses CuPy/NVRTC

    def __post_init__(self):
        if min(self.neighbors,self.rounds,self.row_tile,self.edge_tile,
               self.graph_block,self.refresh,self.gram_budget_mib)<1:
            raise ValueError("all pair-search sizes must be positive")
        if self.precision not in ("fp32","fp64"):
            raise ValueError("precision must be fp32 or fp64")
        if self.score_backend not in ("torch","cuda_fused"):
            raise ValueError("invalid score backend")
        if self.score_backend=="cuda_fused" and self.precision!="fp32":
            raise ValueError("cuda_fused requires FP32")

    @property
    def dtype(self):
        return torch.float32 if self.precision=="fp32" else torch.float64


@dataclass
class PairGraph:
    H: torch.Tensor
    i: torch.Tensor
    j: torch.Tensor
    hij: torch.Tensor
    diag: torch.Tensor


def _sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def build_pair_graph(x, cfg):
    """One GEMM for H, blockwise exact top-k; no all-pairs score allocation."""
    if x.ndim!=2 or x.shape[0]<1 or x.shape[1]<2:
        raise ValueError("expected nonempty activation matrix, width >= 2")
    n=x.shape[1]
    needed=n*n*torch.empty((),dtype=cfg.dtype).element_size()
    if needed>cfg.gram_budget_mib*1024**2:
        raise MemoryError(f"Gram cache needs {needed/1024**2:.1f} MiB; "
                          "increase explicit budget or use a different solver")
    x=x.to(dtype=cfg.dtype).contiguous()
    if not bool(torch.isfinite(x).all()):
        raise ValueError("nonfinite activations")
    H=(x.T@x)/len(x)
    diag=H.diagonal().clone().clamp_min_(0)
    inv=diag.clamp_min(torch.finfo(x.dtype).tiny).rsqrt()
    k=min(cfg.neighbors,n-1)
    keys=[]
    for lo in range(0,n,cfg.graph_block):
        hi=min(lo+cfg.graph_block,n)
        corr=H[lo:hi].abs()*inv[lo:hi,None]*inv[None,:]
        corr[torch.arange(hi-lo,device=x.device),
             torch.arange(lo,hi,device=x.device)]=-1
        # A zero-energy coordinate has zero covariance; the score remains zero.
        idx=corr.topk(k,dim=1).indices
        src=torch.arange(lo,hi,device=x.device)[:,None].expand_as(idx)
        keys.append((torch.minimum(src,idx)*n+torch.maximum(src,idx)).flatten())
    key=torch.cat(keys).unique(sorted=True)
    i,j=key//n,key%n
    return PairGraph(H,i,j,H[i,j],diag)


def alternatives(t):
    """Exactly the two other trits per coordinate, ascending order."""
    low=torch.where(t==-1,0.,-1.)
    high=torch.where(t==1,0.,1.)
    return torch.stack((low,high),dim=-1)


@torch.no_grad()
def select_moves(t,s,g,pg,*,edge_tile=2048,frozen=None):
    """Best estimated move, with no-op and all singles included.

    Returns (row indices p, q, delta_p, delta_q, predicted cost).
    No host synchronization in the edge loop. All tensors stay on device.
    """
    R,n=t.shape
    device=t.device
    r=torch.arange(R,device=device)
    alt=alternatives(t)
    d=(alt-t[...,None])*s[...,None]
    a=2*g[...,None]*d+pg.diag[None,:,None]*d.square()
    if frozen is not None:
        a=a.masked_fill(frozen[...,None],float("inf"))
    best,idx=a.flatten(1).min(1)
    p=idx//2;u=idx%2
    dp=d[r,p,u]
    q=p.clone();dq=torch.zeros_like(dp)
    for lo in range(0,len(pg.i),edge_tile):
        hi=min(lo+edge_tile,len(pg.i))
        i,j=pg.i[lo:hi],pg.j[lo:hi]
        # Four genuine pair moves. Singles already covered above.
        ai,aj=a[:,i],a[:,j]
        di,dj=d[:,i],d[:,j]
        score=ai[...,None]+aj[:,:,None,:]
        score=score+2*pg.hij[None,lo:hi,None,None]*di[...,None]*dj[:,:,None,:]
        val,ix=score.flatten(1).min(1)
        take=val<best
        e=ix//4
        pi,qi=i[e],j[e]
        p=torch.where(take,pi,p);q=torch.where(take,qi,q)
        dp=torch.where(take,d[r,pi,(ix%4)//2],dp)
        dq=torch.where(take,d[r,qi,ix%2],dq)
        best=torch.minimum(best,val)
    active=best<0
    return p,q,torch.where(active,dp,0.),torch.where(active,dq,0.),torch.minimum(best,torch.zeros_like(best))


@torch.no_grad()
def accepted_move(t,s,x,residual,g,pg,*,edge_tile=2048,frozen=None,score_backend="torch"):
    """Verify actual move on activation residual, then update g via cached H.

    An FP32 safety margin rejects cancellation-sized improvements. Exact
    FP64 can be used for validation, but is intentionally not the T4 default.
    A rejected proposal is a no-op; the algorithm does not certify that no
    other move was possible when a numerical proposal is rejected.
    """
    if score_backend=="cuda_fused":
        from .ternary_v2_pair_cuda import fused_select_moves
        p,q,dp,dq,pred=fused_select_moves(t,s,g,pg,frozen=frozen)
    elif score_backend=="torch":
        p,q,dp,dq,pred=select_moves(t,s,g,pg,edge_tile=edge_tile,frozen=frozen)
    else:
        raise ValueError("invalid score backend")
    shift=dp[:,None]*x[:,p].T+dq[:,None]*x[:,q].T
    lin=2*residual*shift
    quad=shift.square()
    # Stable difference, without subtracting two almost equal squared norms.
    cost=(lin+quad).mean(1)
    bound=(lin.abs()+quad).mean(1)
    tol=16*torch.finfo(x.dtype).eps*bound+torch.finfo(x.dtype).tiny
    ok=(pred<0)&(cost < -tol)&torch.isfinite(cost)
    dp=torch.where(ok,dp,0.);dq=torch.where(ok,dq,0.)
    shift=torch.where(ok[:,None],shift,0.)
    r=torch.arange(len(t),device=t.device)
    out=t.clone()
    out[r,p]=(t[r,p]+dp/s[r,p]).round().clamp(-1,1)
    # Singles have p==q, dq==0. Do not undo their first write.
    out[r,q]=torch.where(p==q,out[r,q],(t[r,q]+dq/s[r,q]).round().clamp(-1,1))
    # O(R*n), instead of repeating O(R*N*n) correlation per round.
    g=g+dp[:,None]*pg.H[p]+dq[:,None]*pg.H[q]
    return out,residual+shift,g,p,q,dp,dq,torch.where(ok,cost,0.)


@torch.no_grad()
def search_packed(w,train,selection,warm,cfg=None):
    """Return equal-byte packed candidate, selected per row on separate data.

    All inputs should be on the intended device. The donor and activation
    tensors are not changed. All scales, permutation, biases, and salient
    values are fixed. Test activations must NOT be supplied for selection.
    """
    cfg=cfg or PairSearchConfig()
    dev=w.device
    if train.device!=dev or selection.device!=dev or warm.packed.device!=dev:
        raise ValueError("w, activations and warm must be on one device")
    if w.shape!=(warm.out_features,warm.in_features):
        raise ValueError("donor/warm shape mismatch")
    if any(x.ndim!=2 or x.shape[1]!=warm.in_features or len(x)<1
           for x in (train,selection)):
        raise ValueError("invalid activation shapes")
    perm=warm.perm.long()
    x=train[:,perm].to(cfg.dtype).contiguous()
    xs=selection[:,perm].to(cfg.dtype).contiguous()
    if not bool(torch.isfinite(xs).all()) or not bool(torch.isfinite(w).all()):
        raise ValueError("nonfinite selection or donor")
    _sync(dev);start=time.perf_counter()
    pg=build_pair_graph(x,cfg)
    _sync(dev);build_seconds=time.perf_counter()-start;start=time.perf_counter()
    n=warm.in_features;R=warm.out_features
    initial=unpack_ternary(warm.packed,n)
    best=initial.clone()
    frozen_rows=warm.salient_idx.long()//n
    frozen_cols=torch.argsort(perm)[warm.salient_idx.long()%n]
    base_sel=torch.zeros((),dtype=torch.float64,device=dev)
    best_sel=torch.zeros_like(base_sel)
    changed=torch.zeros((),dtype=torch.int64,device=dev)
    logical_rounds=0
    for lo in range(0,R,cfg.row_tile):
        hi=min(lo+cfg.row_tile,R)
        q=initial[lo:hi].to(cfg.dtype)
        s=warm._scale_cols(lo,hi).to(cfg.dtype)
        target=w[lo:hi][:,perm].to(cfg.dtype).clone()
        mask=(frozen_rows>=lo)&(frozen_rows<hi)
        fr,fc=frozen_rows[mask]-lo,frozen_cols[mask]
        frozen=torch.zeros_like(q,dtype=torch.bool)
        frozen[fr,fc]=True
        # q is zero at salient positions. Incorporate the exact fixed
        # override into the target so residual == visible - donor.
        target[fr,fc]-=warm.salient_val[mask].to(cfg.dtype)
        e=(q*s-target)@x.T
        es=(q*s-target)@xs.T
        g=e@x/len(x)
        val=es.square().mean(1)
        base_sel+=val.double().sum()
        localbest=q.clone()
        for step in range(cfg.rounds):
            old=q
            q,e,g,p,j,dp,dq,cost=accepted_move(q,s,x,e,g,pg,
                edge_tile=cfg.edge_tile,frozen=frozen,score_backend=cfg.score_backend)
            # Only one synchronization to check termination per tile/round.
            if not bool((q!=old).any()):
                break
            logical_rounds+=1
            es=es+dp[:,None]*xs[:,p].T+dq[:,None]*xs[:,j].T
            if (step+1)%cfg.refresh==0:
                e=(q*s-target)@x.T
                es=(q*s-target)@xs.T
                g=e@x/len(x)
            v=es.square().mean(1)
            take=v<val
            localbest=torch.where(take[:,None],q,localbest)
            val=torch.minimum(v,val)
        # Recheck selected candidate with a fresh matmul (no accumulated drift).
        warm_q=initial[lo:hi].to(cfg.dtype)
        warm_val=((warm_q*s-target)@xs.T).square().mean(1)
        final_val=((localbest*s-target)@xs.T).square().mean(1)
        keep=final_val<warm_val
        localbest=torch.where(keep[:,None],localbest,warm_q)
        best_sel+=torch.minimum(warm_val,final_val).double().sum()
        changed+=(localbest!=warm_q).sum()
        best[lo:hi]=localbest.to(torch.int8)
    original=torch.empty_like(best);original[:,perm]=best
    dep=PackedTernaryLinear(original,warm.scales,warm.group,perm=perm,
        salient_idx=warm.salient_idx,salient_val=warm.salient_val,
        bias=warm.bias,scale_dtype=warm.scales.dtype)
    if dep.deployment_bytes()!=warm.deployment_bytes():
        raise AssertionError("deployment byte budget changed")
    _sync(dev);search_seconds=time.perf_counter()-start
    return dep,{"backend":"cached_gram_"+cfg.precision+"_"+cfg.score_backend,"device":str(dev),
        "edges":len(pg.i),"edge_fraction":len(pg.i)/(n*(n-1)/2),
        "gram_bytes":pg.H.numel()*pg.H.element_size(),
        "edge_score_tile_elements":cfg.row_tile*cfg.edge_tile*4 if cfg.score_backend=="torch" else 0,
        "changed_trits":int(changed),"logical_rounds":logical_rounds,
        "graph_seconds":build_seconds,"search_seconds":search_seconds,
        "selection_mse_ratio":float(best_sel/base_sel.clamp_min(1e-30))}
