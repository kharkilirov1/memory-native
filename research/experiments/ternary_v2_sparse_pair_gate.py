"""Sparse exact-cost pair search in strict ternary weight space.

Research oracle, CPU only. No dense Hessian retained, no all-row pair score
tensor. Graph construction uses exact blockwise correlations (quadratic
arithmetic once); scoring uses O(rows * edges) candidates per round.
A certificate bounds the best omitted pair, not the global ternary optimum.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import torch

from memory_native.donor.ptq import solve_group_state
from memory_native.ternary_v2 import TernaryV2Config, PackedTernaryLinear, from_solver_state, unpack_ternary
from memory_native.ternary_v2_recovery import gram, local_loss
from ternary_v2_matched_gate import make_case, SOLVER


def graph(x, k, *, kind="corr", block=64, seed=0):
    """Return undirected edge union, exact raw H_ij, omitted-correlation bounds.

    Columns are normalized by their RMS. Each omitted edge satisfies
    abs(rho_ij) <= min(tau_i,tau_j) for the correlation graph.
    Random graph is a control with the same number of undirected edges.
    """
    x = x.double()
    n = x.shape[1]
    if not 1 <= k < n or block < 1:
        raise ValueError("invalid graph size")
    diag = x.square().mean(0)
    unit = x / diag.clamp_min(1e-30).sqrt() / math.sqrt(len(x))
    ij, taus = [], []
    for lo in range(0, n, block):
        hi = min(lo+block,n)
        z = (unit[:,lo:hi].T @ unit).abs()
        z[torch.arange(hi-lo), torch.arange(lo,hi)] = -1
        vals, inds = z.topk(k, dim=1)
        a = torch.arange(lo,hi)[:,None].expand_as(inds).flatten()
        b = inds.flatten()
        ij.append(torch.minimum(a,b)*n+torch.maximum(a,b))
        taus.append(vals[:,-1])
    keys = torch.cat(ij).unique(sorted=True)
    tau = torch.cat(taus)
    if kind == "random":
        # Same edge budget, sampled uniformly without replacement.
        # Only for these bounded research fixtures, not a large-model builder.
        all_i, all_j = torch.triu_indices(n,n,offset=1)
        p = torch.randperm(len(all_i), generator=torch.Generator().manual_seed(seed))[:len(keys)]
        keys = (all_i[p]*n+all_j[p]).sort().values
        tau = torch.ones_like(tau)
    elif kind != "corr":
        raise ValueError("unknown graph")
    i,j = keys//n, keys%n
    h = torch.cat([(x[:,a]*x[:,b]).mean(0)
                   for a,b in zip(i.split(4096),j.split(4096))])
    return i,j,h,tau,diag


def full_graph(x):
    n=x.shape[1]
    i,j=torch.triu_indices(n,n,offset=1)
    h=torch.cat([(x[:,a]*x[:,b]).mean(0) for a,b in zip(i.split(4096),j.split(4096))])
    return i,j,h,torch.zeros(n,dtype=x.dtype),x.square().mean(0)


def choose(t,s,x,residual,edges,*,tile=2048):
    """Best single or retained-pair transition for each row (strict exact cost)."""
    i,j,h,tau,diag=edges
    rows,n=t.shape
    g=residual@x/len(x)
    levels=t.new_tensor([-1,0,1])
    d=(levels-t[...,None])*s[...,None]
    a=2*g[...,None]*d+diag[None,:,None]*d.square()
    best,idx=a.flatten(1).min(1)
    # Return choices even when unchanged; no positive-cost move is committed.
    p=idx//3
    u=idx%3
    q=p.clone()
    v=u.clone()
    # An omitted pair has delta >= (A_i - tau_i H_ii d_i^2)
    #                            + (A_j - tau_j H_jj d_j^2).
    margin=(a-tau[None,:,None]*diag[None,:,None]*d.square()).min(-1).values
    omit_lb=margin.topk(2,dim=1,largest=False).values.sum(1)
    for lo in range(0,len(i),tile):
        hi=min(lo+tile,len(i))
        ii,jj=i[lo:hi],j[lo:hi]
        z=a[:,ii,:,None]+a[:,jj,None,:]+2*h[None,lo:hi,None,None]*d[:,ii,:,None]*d[:,jj,None,:]
        val,idx=z.flatten(1).min(1)
        take=val<best
        pos=idx//9
        p=torch.where(take,ii[pos],p)
        q=torch.where(take,jj[pos],q)
        u=torch.where(take,(idx%9)//3,u)
        v=torch.where(take,idx%3,v)
        best=torch.minimum(best,val)
    r=torch.arange(rows)
    new=t.clone()
    active=best < -1e-12
    rr=r[active]
    new[rr,p[active]]=levels[u[active]]
    new[rr,q[active]]=levels[v[active]]
    # For a single move p==q; u==v. Incrementally maintain actual residual.
    dp=(new[r,p]-t[r,p])*s[r,p]
    dq=(new[r,q]-t[r,q])*s[r,q]
    dq=torch.where(p==q,0.,dq)
    after=residual+dp[:,None]*x[:,p].T+dq[:,None]*x[:,q].T
    actual=(after.square().sum(1)-residual.square().sum(1))/len(x)
    if not torch.allclose(actual,torch.where(active,best,0.),atol=2e-10,rtol=1e-8):
        raise AssertionError("predicted move and actual objective disagree")
    if (actual>2e-10).any():
        raise AssertionError("accepted move increases training loss")
    return new,after,best,omit_lb


def mechanism_tests():
    gen=torch.Generator().manual_seed(9123)
    checked=certified=0
    for _ in range(16):
        x=torch.randn(40,12,generator=gen,dtype=torch.float64)
        t=torch.randint(-1,2,(3,12),generator=gen).double()
        s=torch.rand(3,12,generator=gen,dtype=torch.float64)+.1
        w=torch.randn(3,12,generator=gen,dtype=torch.float64)
        e=(t*s-w)@x.T
        gr=graph(x,3)
        _,_,b,l=choose(t,s,x,e,gr)
        _,_,f,_=choose(t,s,x,e,full_graph(x))
        # Every full optimum is bounded below by min(retained best, omitted lb).
        assert (f>=torch.minimum(b,l)-1e-10).all()
        assert (f<=b+1e-10).all()
        cert=b<=l+1e-10
        assert torch.allclose(f[cert],b[cert],atol=1e-10,rtol=1e-8)
        checked+=len(t);certified+=int(cert.sum())
    # Analytic counterexample: one-coordinate stationary, correlated pair helpful.
    H=torch.tensor([[1.,.9],[.9,1.]],dtype=torch.float64)
    x=torch.linalg.cholesky(H).T*math.sqrt(2)
    t=torch.zeros(1,2,dtype=x.dtype)
    s=torch.ones_like(t)
    e=(t-t.new_tensor([[.6,-.6]]))@x.T
    new,after,_,_=choose(t,s,x,e,graph(x,1))
    assert torch.equal(new,t.new_tensor([[1.,-1.]]))
    return {"random_rows_checked":checked,"best_pair_certified_rows":certified,
            "analytic_before":float(e.square().mean()),"analytic_after":float(after.square().mean())}


def make_wide(seed,n):
    # Two distributions of correlations: a few large clusters plus weak
    # cross-cluster components. Train/selection/test streams are disjoint.
    r=torch.Generator().manual_seed(321+seed)
    w=torch.randn(8,n,generator=r)*.15
    labels=torch.randperm(n,generator=r)%max(4,n//16)
    weights=torch.rand(n,generator=r)*.8+.5
    signs=torch.where(torch.rand(n,generator=r)>.5,1.,-1.)
    def draw(m,stream):
        g=torch.Generator().manual_seed(seed*100003+stream*71+9)
        common=torch.randn(m,int(labels.max())+1,generator=g)
        global_f=torch.randn(m,1,generator=g)
        return (.65*torch.randn(m,n,generator=g)+common[:,labels]*signs+.2*global_f)*weights
    return w,draw(max(192,n*2),1),draw(max(192,n*2),2),draw(192,3),draw(768,4)


def search(w,x,selection,warm,edges,steps):
    if warm.salient_idx.numel():
        raise ValueError("salient channel not supported in this oracle")
    perm=warm.perm.long()
    xp=x[:,perm].double()
    wp=w[:,perm].double()
    t=unpack_ternary(warm.packed,warm.in_features).double()
    s=warm.scales.double().repeat_interleave(warm.group,1)[:,:warm.in_features]
    residual=(t*s-wp)@xp.T
    initial=float(residual.square().mean())
    best=warm;score=local_loss(warm,w,selection);selected=0;changes=0
    count=0
    for k in range(1,steps+1):
        new,residual,b,lb=choose(t,s,xp,residual,edges)
        delta=int((new!=t).sum())
        if not delta:
            break
        count=k;changes+=delta;t=new
        if k%5==0 or k==steps:
            orig=torch.empty_like(t);orig[:,perm]=t
            dep=PackedTernaryLinear(orig,warm.scales,warm.group,perm=perm,scale_dtype=warm.scales.dtype)
            val=local_loss(dep,w,selection)
            if val<score:
                best,score,selected=dep,val,k
    orig=torch.empty_like(t);orig[:,perm]=t
    dep=PackedTernaryLinear(orig,warm.scales,warm.group,perm=perm,scale_dtype=warm.scales.dtype)
    val=local_loss(dep,w,selection)
    if val<score:
        best,score,selected=dep,val,count
    exact=(t*s-wp)@xp.T
    assert torch.allclose(residual,exact,atol=1e-9,rtol=1e-9)
    _,_,b,lb=choose(t,s,xp,residual,edges)
    assert best.deployment_bytes()==warm.deployment_bytes()
    return best,{"selection_mse":score,"selected_round":selected,"rounds":count,
        "changes":changes,"train_ratio":float(exact.square().mean())/initial,
        "final_certified_best_pair_fraction":float((b<=lb+1e-10).double().mean()),
        "final_retained_stationary_fraction":float((b>=-1e-12).double().mean())}


def run_case(w,calib,train,selection,test,*,seed,label,steps,group,ks,include_full):
    state,_=solve_group_state(w,gram(calib),group=group,C=11,**SOLVER)
    warm=from_solver_state(state,group=group,config=TernaryV2Config(momentum_dtype="none"),scale_dtype=torch.float32).export()
    xp=train[:,warm.perm.long()].double()
    n=w.shape[1];total=n*(n-1)//2
    graphs=[]
    if include_full:
        graphs.append(("full",None))
    for k in ks:
        if k<n:
            graphs.append((f"corr{k}",k))
    if 8<n:
        graphs.append(("random8",8))
    candidates={}
    for arm,k in graphs:
        t0=time.perf_counter()
        edges=full_graph(xp) if k is None else graph(xp,k,kind="random" if arm.startswith("random") else "corr",seed=seed)
        build=time.perf_counter()-t0
        t0=time.perf_counter()
        dep,info=search(w,train,selection,warm,edges,steps)
        info.update(edges=len(edges[0]),edge_fraction=len(edges[0])/total,graph_seconds=build,search_seconds=time.perf_counter()-t0)
        candidates[arm]=(dep,info)
    base=local_loss(warm,w,test)
    return {"label":label,"seed":seed,"width":n,"output_rows":w.shape[0],"warm_test_mse":base,
            "deployment_bytes":warm.deployment_bytes(),"arms":{arm:{**info,
            "test_mse":local_loss(dep,w,test),"test_ratio":local_loss(dep,w,test)/base}
            for arm,(dep,info) in candidates.items()}}


def summarize(rows):
    out={}
    for label in sorted(set(r["label"] for r in rows)):
        rs=[r for r in rows if r["label"]==label]
        out[label]={}
        for arm in rs[0]["arms"]:
            a=[r["arms"][arm] for r in rs]
            out[label][arm]={"cases":len(a),"mean_test_ratio":statistics.mean(z["test_ratio"] for z in a),
                "wins_vs_warm":sum(z["test_ratio"]<1-1e-6 for z in a),
                "mean_edge_fraction":statistics.mean(z["edge_fraction"] for z in a),
                "mean_train_ratio":statistics.mean(z["train_ratio"] for z in a),
                "mean_graph_seconds":statistics.mean(z["graph_seconds"] for z in a),
                "mean_search_seconds":statistics.mean(z["search_seconds"] for z in a),
                "mean_final_certified_best_pair_fraction":statistics.mean(z["final_certified_best_pair_fraction"] for z in a)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,default=4)
    p.add_argument("--widths",default="32,128,512")
    p.add_argument("--steps",type=int,default=40)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    tests=mechanism_tests()
    rows=[]
    for n in map(int,a.widths.split(",")):
        for seed in range(a.seeds):
            if n==32:
                for domain in ("isotropic","correlated"):
                    rows.append(run_case(*make_case(seed,domain),seed=seed,label=f"32_{domain}",steps=a.steps,group=16,ks=(4,8,16),include_full=True))
            else:
                rows.append(run_case(*make_wide(seed,n),seed=seed,label=f"{n}_clustered",steps=a.steps,group=32,ks=(4,8,16),include_full=True))
            print(f"finished width={n} seed={seed}",flush=True)
    result={"status":"synthetic_only","torch":torch.__version__,"seeds":a.seeds,"steps":a.steps,
            "widths":a.widths,"mechanism_tests":tests,"cases":rows,"summary":summarize(rows)}
    with open(a.output,"x",encoding="utf8") as f:
        json.dump(result,f,indent=2);f.write("\n")
    print(json.dumps(result["summary"],indent=2),flush=True)


if __name__=="__main__":
    main()
