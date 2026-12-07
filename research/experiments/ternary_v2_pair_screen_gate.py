"""Screen omitted pair moves at a sparse stationary point.

CPU reference only. At a point where all one-coordinate costs are nonnegative,
AM-GM gives a necessary condition for a strictly improving omitted pair.
Enumerate only pairs passing that condition, then evaluate their exact costs.
This certifies two-coordinate stationarity of the LOCAL fixed-scale quadratic,
not global ternary optimality or a nonlinear network loss.
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
import time
import torch
from memory_native.donor.ptq import solve_group_state
from memory_native.ternary_v2 import TernaryV2Config, from_solver_state, unpack_ternary
from memory_native.ternary_v2_recovery import gram
from ternary_v2_matched_gate import make_case, SOLVER
from ternary_v2_sparse_pair_gate import graph, full_graph, choose, make_wide

EPS=1e-12


def omitted_screen(t,s,x,residual,edges):
    """Return exact best improving omitted pair per row, and screening counts.

    Rows with a negative single-coordinate cost are deliberately not certified.
    A conservative slack on the correlation bound admits marginal pairs.
    """
    i,j,h,tau,diag=edges
    n=t.shape[1]
    keys=(i*n+j).unique(sorted=True)
    levels=t.new_tensor([-1,0,1])
    d=(levels-t[...,None])*s[...,None]
    g=residual@x/len(x)
    a=2*g[...,None]*d+diag[None,:,None]*d.square()
    one=a.flatten(1).min(1).values
    out=[]
    for row in range(len(t)):
        if one[row]<0:
            out.append({"eligible":False,"single_cost":float(one[row])})
            continue
        ds=diag[:,None]*d[row].square()
        # Zero-amplitude moves contribute no cross-term. Skip them.
        r=torch.where(ds>0,a[row]/ds.clamp_min(torch.finfo(ds.dtype).tiny),torch.inf).min(1).values
        ratio=r/(tau+EPS)
        vals,idx=ratio.sort()
        candidates=[]
        for p in range(n-1):
            v=float(vals[p])
            if math.isinf(v):
                break
            end=n if v==0 else int(torch.searchsorted(vals,vals.new_tensor((1+EPS)/v),right=True))
            if end<=p+1:
                continue
            jj=idx[p+1:end]
            ii=idx[p].expand_as(jj)
            candidates.append(torch.minimum(ii,jj)*n+torch.maximum(ii,jj))
        cand=torch.cat(candidates) if candidates else keys.new_empty(0)
        if len(cand) and len(keys):
            pos=torch.searchsorted(keys,cand)
            kept=(pos<len(keys)) & (keys[pos.clamp_max(len(keys)-1)]==cand)
            cand=cand[~kept]
        # Use exact raw H entries only for the screened edges.
        best=0.0; move=None
        for tile in cand.split(2048):
            if not len(tile):
                continue
            ii,jj=tile//n,tile%n
            hh=(x[:,ii]*x[:,jj]).mean(0)
            z=a[row,ii,:,None]+a[row,jj,None,:]+2*hh[:,None,None]*d[row,ii,:,None]*d[row,jj,None,:]
            v,p=z.flatten().min(0)
            if float(v)<best:
                p=int(p); best=float(v)
                move=[int(ii[p//9]),int(jj[p//9]),int(levels[p%9//3]),int(levels[p%3])]
        out.append({"eligible":True,"candidate_count":len(cand),"omitted_count":n*(n-1)//2-len(keys),
                    "best_omitted_cost":best,"move":move})
    return out


def test_witnesses():
    # Include a genuine single-stationary point with a helpful omitted pair.
    H=torch.tensor([[1.,.9,0.],[.9,1.,0.],[0.,0.,1.]],dtype=torch.float64)
    x=torch.linalg.cholesky(H).T*math.sqrt(3)
    t=torch.zeros(1,3,dtype=x.dtype)
    s=torch.ones_like(t)
    w=t.new_tensor([[.6,-.6,0.]])
    e=(t*s-w)@x.T
    # Empty retained graph; Cauchy-Schwarz bounds all correlations by 1.
    empty=torch.empty(0,dtype=torch.long)
    gr=(empty,empty,torch.empty(0,dtype=x.dtype),torch.ones(3,dtype=x.dtype),x.square().mean(0))
    got=omitted_screen(t,s,x,e,gr)[0]
    assert got["eligible"] and got["move"]==[0,1,1,-1]
    assert abs(got["best_omitted_cost"]+.04)<1e-10
    # Exhaustively compare stationary rows on random positive-semidefinite problems.
    gen=torch.Generator().manual_seed(642)
    checked=0
    for _ in range(12):
        x=torch.randn(50,16,generator=gen,dtype=torch.float64)
        w=torch.randn(4,16,generator=gen,dtype=x.dtype)
        s=torch.rand(4,16,generator=gen,dtype=x.dtype)+.3
        t=torch.zeros_like(w)
        e=(t*s-w)@x.T
        gr=graph(x,3)
        for k in range(80):
            new,e,b,_=choose(t,s,x,e,gr)
            if torch.equal(new,t):
                break
            t=new
        got=omitted_screen(t,s,x,e,gr)
        _,_,full,_=choose(t,s,x,e,full_graph(x))
        for row,z in enumerate(got):
            if z["eligible"]:
                assert abs(min(float(b[row]),z["best_omitted_cost"])-float(full[row]))<1e-9
                checked+=1
    assert checked>=20
    return {"random_stationary_rows":checked,"analytic_pair_cost":got_analytic_cost()}


def got_analytic_cost():
    return -.04


def run_case(seed,n,k,steps):
    w,calib,train,selection,test=make_wide(seed,n)
    state,_=solve_group_state(w,gram(calib),group=32,C=11,**SOLVER)
    warm=from_solver_state(state,group=32,config=TernaryV2Config(momentum_dtype="none"),scale_dtype=torch.float32).export()
    p=warm.perm.long()
    x=train[:,p].double()
    wp=w[:,p].double()
    s=warm.scales.double().repeat_interleave(warm.group,1)[:,:n]
    t=unpack_ternary(warm.packed,n).double()
    e=(t*s-wp)@x.T
    gr=graph(x,k)
    # First converge under the sparse graph. No selection/test data used here.
    for step in range(1,steps+1):
        new,e,b,_=choose(t,s,x,e,gr)
        if torch.equal(new,t):
            break
        t=new
    _,_,b,_=choose(t,s,x,e,gr)
    start=time.perf_counter()
    screened=omitted_screen(t,s,x,e,gr)
    screen_seconds=time.perf_counter()-start
    # Independent full-pair oracle for verification, not part of screened search.
    start=time.perf_counter()
    full=full_graph(x)
    _,_,f,_=choose(t,s,x,e,full)
    full_seconds=time.perf_counter()-start
    rows=[]
    for row,z in enumerate(screened):
        if z["eligible"] and b[row]>=-EPS:
            actual=min(float(b[row]),z["best_omitted_cost"])
            assert abs(actual-float(f[row]))<1e-9
            rows.append({**z,"row":row,"retained_best":float(b[row]),"full_best":float(f[row]),
                         "pair_stationary":actual>=-EPS})
    return {"seed":seed,"width":n,"k":k,"rounds":step,"row_count":len(t),
            "verified_sparse_stationary_rows":len(rows),
            "full_pair_stationary_rows":sum(z["pair_stationary"] for z in rows),
            "missed_improvements":sum(not z["pair_stationary"] for z in rows),
            "screen_seconds":screen_seconds,"full_graph_and_check_seconds":full_seconds,
            "screened_fraction":sum(z["candidate_count"] for z in rows)/max(1,sum(z["omitted_count"] for z in rows)),
            "rows":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--widths",default="128,512")
    p.add_argument("--seeds",type=int,default=2)
    p.add_argument("--neighbors",type=int,default=8)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    witness=test_witnesses()
    rows=[]
    for n in map(int,a.widths.split(",")):
        for seed in range(a.seeds):
            v=run_case(seed,n,a.neighbors,a.steps)
            rows.append(v)
            print(json.dumps({k:v for k,v in v.items() if k!="rows"}),flush=True)
    summary={}
    for n in sorted({v["width"] for v in rows}):
        rs=[v for v in rows if v["width"]==n]
        eligible=sum(v["verified_sparse_stationary_rows"] for v in rs)
        summary[str(n)]={"verified_rows":eligible,
            "pair_stationary_rows":sum(v["full_pair_stationary_rows"] for v in rs),
            "missed_improvements":sum(v["missed_improvements"] for v in rs),
            "screened_fraction":sum(z["candidate_count"] for v in rs for z in v["rows"])/max(1,sum(z["omitted_count"] for v in rs for z in v["rows"])),
            "mean_screen_seconds":statistics.mean(v["screen_seconds"] for v in rs),
            "mean_full_graph_and_check_seconds":statistics.mean(v["full_graph_and_check_seconds"] for v in rs)}
    result={"status":"synthetic_only","torch":torch.__version__,"mechanism_tests":witness,"cases":rows,"summary":summary}
    with open(a.output,"x",encoding="utf8") as f:
        json.dump(result,f,indent=2);f.write("\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
