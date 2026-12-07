"""Parity and strict deployment checks for cached-Gram sparse pair search."""
from itertools import combinations, product
import pytest
import torch

from memory_native.ternary_v2 import PackedTernaryLinear
from memory_native.ternary_v2_pair_search import (
    PairSearchConfig, PairGraph, build_pair_graph, select_moves, accepted_move, search_packed,
)

DEVICES=["cpu", pytest.param("cuda",marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable"))]


def oracle(t,s,x,target,frozen,edges):
    # Independent brute-force actual objective (not another cost-formula implementation).
    old=((t*s-target)@x.T).square().mean(1)
    best=old.clone()
    n=t.shape[1]
    ij=list(zip(edges.i.tolist(),edges.j.tolist()))
    for i in range(n):
        for u in (-1,0,1):
            cand=t.clone();cand[:,i]=torch.where(frozen[:,i],t[:,i],u)
            best=torch.minimum(best,((cand*s-target)@x.T).square().mean(1))
    for i,j in ij:
        for u,v in product((-1,0,1),repeat=2):
            cand=t.clone()
            cand[:,i]=torch.where(frozen[:,i],t[:,i],u)
            cand[:,j]=torch.where(frozen[:,j],t[:,j],v)
            best=torch.minimum(best,((cand*s-target)@x.T).square().mean(1))
    return best


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("precision",["fp32","fp64"])
def test_exact_retained_move_and_incremental_gradient(device,precision):
    gen=torch.Generator().manual_seed(53)
    dtype=torch.float32 if precision=="fp32" else torch.float64
    def rand(*shape):
        return torch.randn(*shape,generator=gen,dtype=dtype).to(device)
    x=rand(23,9);s=rand(4,9).abs()+.4
    t=torch.randint(-1,2,(4,9),generator=gen).to(device,dtype)
    target=rand(4,9);frozen=torch.zeros_like(t,dtype=torch.bool)
    frozen[0,0]=True;frozen[1,3]=True;frozen[2]=True
    cfg=PairSearchConfig(neighbors=3,precision=precision,edge_tile=4)
    pg=build_pair_graph(x,cfg)
    e=(t*s-target)@x.T;g=e@x/len(x)
    tol=2e-5 if precision=="fp32" else 1e-10
    for _ in range(5):
        want=oracle(t,s,x,target,frozen,pg)
        new,e2,g2,p,q,dp,dq,cost=accepted_move(t,s,x,e,g,pg,edge_tile=4,frozen=frozen)
        actual=((new*s-target)@x.T)
        assert torch.allclose(actual.square().mean(1),want,atol=tol,rtol=tol)
        assert torch.equal(t[frozen],new[frozen])
        assert torch.allclose(e2,actual,atol=tol,rtol=tol)
        assert torch.allclose(g2,actual@x/len(x),atol=tol,rtol=tol)
        assert (cost<=0).all()
        t,e,g=new,e2,g2


@pytest.mark.parametrize("device",DEVICES)
def test_joint_escape_and_edge_tiles(device):
    H=torch.tensor([[1.,.9],[.9,1.]],device=device,dtype=torch.float64)
    x=torch.linalg.cholesky(H).T*2**.5
    t=torch.zeros(1,2,device=device,dtype=x.dtype)
    s=torch.ones_like(t);target=t.new_tensor([[.6,-.6]])
    pg=build_pair_graph(x,PairSearchConfig(neighbors=1,precision="fp64"))
    e=(t*s-target)@x.T
    new,after,*_=accepted_move(t,s,x,e,e@x/len(x),pg,edge_tile=1)
    assert torch.equal(new,t.new_tensor([[1.,-1.]]))
    assert abs(float(e.square().mean())-.072)<1e-10
    assert abs(float(after.square().mean())-.032)<1e-10


@pytest.mark.parametrize("device",DEVICES)
def test_frozen_salient_export_and_selection(device):
    gen=torch.Generator().manual_seed(38)
    w=torch.randn(7,13,generator=gen).to(device)
    t=torch.randint(-1,2,w.shape,generator=gen).to(device)
    scale=torch.rand(7,4,generator=gen).to(device)+.2
    perm=torch.randperm(13,generator=gen).to(device)
    idx=torch.tensor([1,13,31,87],device=device)
    val=torch.tensor([.125,-.625,.75,-.25],device=device)
    bias=torch.randn(7,generator=gen).to(device)
    warm=PackedTernaryLinear(t,scale,4,perm=perm,salient_idx=idx,salient_val=val,
        bias=bias,scale_dtype=torch.float32)
    x=torch.randn(31,13,generator=gen).to(device)
    sel=torch.randn(17,13,generator=gen).to(device)
    snapshot=warm.packed.clone()
    out,m=search_packed(w,x,sel,warm,PairSearchConfig(neighbors=4,rounds=7,row_tile=3,edge_tile=5,refresh=2))
    assert torch.equal(warm.packed,snapshot)
    assert out.deployment_bytes()==warm.deployment_bytes()
    assert torch.equal(out.scales,warm.scales)
    assert torch.equal(out.perm,warm.perm)
    assert torch.equal(out.bias,warm.bias)
    assert torch.equal(out.visible_weight().flatten()[idx],warm.visible_weight().flatten()[idx])
    err0=(sel@(warm.visible_weight()-w).T).square().mean(0)
    err1=(sel@(out.visible_weight()-w).T).square().mean(0)
    assert (err1<=err0+2e-5).all()
    assert m["selection_mse_ratio"]<=1+1e-6


def test_budget_refuses_before_dense_gram():
    with pytest.raises(MemoryError,match="Gram cache"):
        build_pair_graph(torch.ones(3,1024),PairSearchConfig(gram_budget_mib=1))


def test_nonfinite_activation_rejected():
    with pytest.raises(ValueError,match="nonfinite"):
        build_pair_graph(torch.tensor([[0.,float("nan")]]),PairSearchConfig())


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
def test_fused_cuda_matches_reference_with_frozen_and_empty_moves():
    from memory_native.ternary_v2_pair_cuda import fused_select_moves
    import importlib.util
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy unavailable")
    gen=torch.Generator().manual_seed(39)
    x=torch.randn(53,513,generator=gen).cuda()
    t=torch.randint(-1,2,(11,513),generator=gen).float().cuda()
    s=torch.rand(11,513,generator=gen).cuda()+.1
    w=torch.randn(11,513,generator=gen).cuda()
    pg=build_pair_graph(x,PairSearchConfig(neighbors=8))
    mask=torch.rand(11,513,generator=gen).cuda()<.2
    mask[0]=True
    e=(t*s-w)@x.T;g=e@x/len(x)
    for _ in range(6):
        p,q,dp,dq,b=fused_select_moves(t,s,g,pg,frozen=mask)
        p0,q0,dp0,dq0,b0=select_moves(t,s,g,pg,edge_tile=257,frozen=mask)
        assert torch.allclose(b,b0,rtol=3e-5,atol=3e-6)
        assert float(b[0])==0.
        ta,ea,ga,*_=accepted_move(t,s,x,e,g,pg,edge_tile=257,frozen=mask)
        tb,eb,gb,*_=accepted_move(t,s,x,e,g,pg,frozen=mask,score_backend="cuda_fused")
        assert torch.allclose(ea.square().mean(1),eb.square().mean(1),rtol=3e-5,atol=3e-6)
        assert torch.equal(t[mask],tb[mask])
        actual=(tb*s-w)@x.T
        assert torch.allclose(eb,actual,atol=4e-5,rtol=4e-5)
        t,e,g=tb,eb,gb
