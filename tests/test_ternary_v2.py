import copy
from dataclasses import replace
import math
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from memory_native.ternary_v2 import (
    TernaryV2Config, TernaryV2Linear, PackedTernaryLinear, pack_ternary,
    unpack_ternary, pack_momentum, unpack_momentum, step_ternary,
    training_checkpoint, restore_training_checkpoint, from_solver_state,
)
from memory_native.ternary_v2_recovery import recover_linear, recover_manifest, recover_swiglu_expert


def layer(*,cfg=None,t=None,**kw):
    if t is None:
        t=torch.zeros(2,5,dtype=torch.int8)
    s=torch.ones(t.shape[0],(t.shape[1]+3)//4)
    return TernaryV2Linear(t,s,4,config=cfg or TernaryV2Config(
        lr=.1,momentum_dtype="fp32",residual_dtype="fp32",stochastic=False),**kw)


@pytest.mark.parametrize("width",[1,4,5,6,31,32,33,129])
def test_base3_roundtrip(width):
    t=torch.randint(-1,2,(3,width),generator=torch.Generator().manual_seed(width))
    p=pack_ternary(t)
    assert p.numel()==3*((width+4)//5)
    assert torch.equal(unpack_ternary(p,width),t)
    assert int(p.max())<243


def test_bad_pack_rejected():
    with pytest.raises(ValueError):
        pack_ternary(torch.tensor([[2]]))
    with pytest.raises(ValueError):
        unpack_ternary(torch.tensor([[243]],dtype=torch.uint8),1)


def test_int4_momentum_real_nibbles_and_error():
    m=torch.linspace(-1.,1.,66).view(2,33)
    q,s=pack_momentum(m,32,stochastic=False)
    assert q.dtype==torch.uint8 and q.shape==(2,32)
    assert s.dtype==torch.bfloat16 and s.shape==(2,2)
    r=unpack_momentum(q,s,33,32)
    assert (m-r).abs().max()<.08
    q,s=pack_momentum(torch.zeros_like(m),32,stochastic=False)
    assert torch.equal(unpack_momentum(q,s,33),torch.zeros_like(m))


def test_strict_readout_and_export_do_not_include_hidden_state():
    t=torch.tensor([[-1,0,1,0,1],[0,1,0,-1,0]])
    a=layer(t=t,perm=torch.tensor([4,0,2,1,3]),salient_idx=torch.tensor([2]),
            salient_val=torch.tensor([.25]),bias=torch.tensor([.1,.2]))
    x=torch.randn(3,5)
    before=a(x).detach().clone()
    a.m.fill_(123)
    a.r.fill_(.35)
    assert torch.equal(before,a(x))
    dep=a.export()
    assert set(dep.state_dict())=={"packed","scales","perm","salient_idx","salient_val","bias"}
    assert torch.equal(before,dep(x))
    assert dep.deployment_bytes()<a.training_state_bytes()
    assert torch.equal(dep.visible_weight(),a.visible_weight())


def test_raw_ema_is_before_rms_and_survives_flip():
    c=TernaryV2Config(lr=.2,momentum=.5,momentum_dtype="fp32",
                     residual_dtype="fp32",stochastic=False,rms_beta=.5)
    a=layer(cfg=c)
    g=-torch.ones(2,5)
    a.apply_gradient(g)
    assert torch.allclose(a.m,torch.full_like(a.m,-.5))
    a.apply_gradient(g)
    assert torch.allclose(a.m,torch.full_like(a.m,-.75))
    a.apply_gradient(g)
    assert (a.visible_weight()>0).all()
    assert torch.allclose(a.m,torch.full_like(a.m,-.875))
    a.apply_gradient(-g)
    assert torch.allclose(a.m,torch.full_like(a.m,.0625))
    # Raw EMA, not a mean of normalized g.
    b=layer(cfg=c)
    b.apply_gradient(g*3)
    assert torch.allclose(b.m,torch.full_like(b.m,-1.5))


def test_saturation_and_curvature_gate():
    c=TernaryV2Config(lr=.8,momentum_dtype="none",residual_dtype="fp32",
                     stochastic=False,curvature_gate=True)
    a=layer(cfg=c)
    a.set_curvature(torch.full((5,),10.))
    result=a.apply_gradient(-torch.ones(2,5))
    assert result["blocked"]==10 and result["flips"]==0
    assert a.visible_weight().abs().sum()==0
    b=layer(cfg=replace(c,curvature_gate=False))
    b.apply_gradient(-torch.ones(2,5))
    assert (b.visible_weight()==1).all()
    report=b.apply_gradient(-torch.ones(2,5))
    assert report["saturated"]==10
    assert b.residual_units().abs().sum()==0
    b.apply_gradient(torch.ones(2,5))
    assert (b.visible_weight()==0).all()


def test_noop_and_nonfinite_preflight():
    a=layer()
    old=copy.deepcopy(a.state_dict())
    a.apply_gradient(torch.ones(2,5),lr=0)
    for k,v in old.items():
        if isinstance(v,torch.Tensor):
            assert torch.equal(v,a.state_dict()[k])
    with pytest.raises(FloatingPointError):
        a.apply_gradient(torch.full((2,5),float("nan")))
    assert int(a.step_index)==0


def test_reused_layer_accumulates_gradient_and_old_weight_dx():
    a=layer(t=torch.tensor([[1,0,-1,0,1],[0,-1,0,1,0]]))
    x=torch.randn(3,5,requires_grad=True)
    W=a.visible_weight().clone()
    y=a(x)+a(2*x)
    y.sum().backward()
    assert torch.allclose(x.grad,3*W.sum(0).expand_as(x))
    expected=3*x.detach().sum(0).expand(2,-1)
    assert torch.allclose(a._gradient,expected,atol=1e-6)
    assert int(a.step_index)==0
    a.step()
    assert int(a.step_index)==1 and a._gradient is None
    assert a.step() is None
    assert int(a.step_index)==1


def test_sparse_and_model_preflight():
    a,b=layer(),layer()
    net=nn.ModuleList([a,b])
    x=torch.ones(1,5)
    a(x).sum().backward()
    assert len(step_ternary(net))==1
    assert int(a.step_index)==1 and int(b.step_index)==0
    a(x).sum().backward()
    b(x).sum().backward()
    b._gradient.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        step_ternary(net)
    assert int(a.step_index)==1 and int(b.step_index)==0


def test_stale_backward_rejected():
    a=layer()
    y=a(torch.ones(1,5)).sum()
    a.apply_gradient(torch.ones(2,5))
    with pytest.raises(RuntimeError,match="changed before"):
        y.backward()


def test_int4_checkpoint_exact_resume():
    c=TernaryV2Config(lr=.25,momentum_dtype="int4",residual_dtype="int8",seed=121,tile_rows=1)
    a=layer(cfg=c)
    g=torch.randn(2,5,generator=torch.Generator().manual_seed(90))
    a.apply_gradient(g)
    b=restore_training_checkpoint(training_checkpoint(a))
    for _ in range(3):
        assert a.apply_gradient(g)==b.apply_gradient(g)
    for k,v in a.state_dict().items():
        if isinstance(v,torch.Tensor):
            assert torch.equal(v,b.state_dict()[k])


def test_frozen_salient_and_scale_rebase():
    a=layer(salient_idx=torch.tensor([0]),salient_val=torch.tensor([.3]))
    a.apply_gradient(-torch.ones(2,5))
    assert a.visible_weight()[0,0]==torch.tensor(.3,dtype=torch.float16).float()
    assert a.m[0,0]==0 and a.r[0,0]==0
    a.r[1,1]=.2
    old=a.r.clone()
    new=a.scales.clone();new[0,0]=2.
    a.rescale_(new)
    assert torch.equal(a.r[1],old[1])


def test_solver_bridge_actual_calibration():
    from memory_native.donor.ptq import solve_group_state,ptq_warm_start
    gen=torch.Generator().manual_seed(42)
    W=torch.randn(8,8,generator=gen)
    x=torch.randn(64,8,generator=gen)
    state,Q=solve_group_state(W,x.T@x,group=4,refine_iters=1,grid="sym",
                             salient_first=.125)
    a=from_solver_state(state,group=4,scale_dtype=torch.float32)
    # Existing format stores salient values in FP16, match that boundary.
    expect=Q.clone()
    expect.reshape(-1)[state[4].long()]=state[5].half().float()
    assert torch.allclose(a.visible_weight(),expect,atol=1e-6)
    net=nn.Sequential(nn.Linear(8,8))
    report=ptq_warm_start(net,[x],mode="gptq_group",kind="ternary_v2",
                         group=4,refine_iters=1,progress=False)
    assert report.swapped==["0"] and isinstance(net[0],TernaryV2Linear)
    net(x[:4]).square().mean().backward()
    step_ternary(net)
    assert int(net[0].step_index)==1


def test_stream_and_resume(tmp_path):
    import json
    rng=torch.Generator().manual_seed(1)
    W=torch.randn(6,8,generator=rng)
    x=torch.randn(32,8,generator=rng)
    v=torch.randn(16,8,generator=rng)
    c=TernaryV2Config(lr=.01,momentum_dtype="int4",tile_rows=3)
    data={"weight":W,"train_x":x,"val_x":v}
    torch.save(data,tmp_path/"linear.pt")
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"entries":[{"name":"expert.proj","file":"linear.pt"}]}))
    kw=dict(config=c,steps=3,group=4,batch=8,eval_every=1,
            solver_kwargs={"grid":"sym","refine_iters":1,"in_sweep_refit":False})
    r=recover_manifest(manifest,tmp_path/"out",**kw)
    assert len(r)==1 and r[0]["metrics"]["best_mse"]<=r[0]["metrics"]["warm_mse"]
    assert recover_manifest(manifest,tmp_path/"out",resume=True,**kw)==r
    with pytest.raises(ValueError,match="signature"):
        recover_manifest(manifest,tmp_path/"out",resume=True,**{**kw,"steps":4})
    dep=torch.load(tmp_path/"out"/r[0]["file"],weights_only=True)["weights"]["linear"]
    a=PackedTernaryLinear.from_deployment_state(dep)
    assert torch.isfinite(a(v)).all()


def test_swiglu_one_expert():
    g,u,d=torch.randn(6,8),torch.randn(6,8),torch.randn(8,6)
    x,v=torch.randn(32,8),torch.randn(16,8)
    layers,metrics=recover_swiglu_expert(g,u,d,x,v,steps=2,group=4,batch=8,
                        eval_every=1,solver_kwargs={"grid":"sym","refine_iters":1})
    assert set(layers)=={"gate","up","down"}
    assert math.isfinite(metrics["strict_expert_val_mse"])
    assert metrics["strict_expert_val_mse"]<=metrics["strict_expert_warm_mse"]


from memory_native.ternary_v2_kd import (
    TernaryV2JointQATLinear, TernaryV2QATLinear, TernaryV2ScaleLinear,
    cache_teacher_batch, cached_kl, build_teacher_cache,
    evaluate_nll, recover_kd, deployment_payload, load_deployment,
    use_qat_control, configure_ternary_streams,
)


def test_cached_full_kl_matches_dense():
    teacher=torch.randn(2,3,11)
    student=torch.randn(2,3,11,requires_grad=True)
    T=2.
    exact=F.kl_div(F.log_softmax(student/T,-1),F.softmax(teacher/T,-1),
                   reduction="none").sum(-1).mean()*T*T
    got=cached_kl(student,cache_teacher_batch(teacher,11,T))
    assert torch.allclose(got,exact,atol=1e-6)
    assert torch.allclose(torch.autograd.grad(got,student)[0],
                          torch.autograd.grad(exact,student)[0],atol=1e-6)
    coarse=cached_kl(student,cache_teacher_batch(teacher,3,T))
    assert -1e-6<=coarse<=exact+1e-6


def test_qat_warm_parity_and_export():
    a=layer(t=torch.tensor([[-1,0,1,0,1],[0,1,0,-1,0]]),
            salient_idx=torch.tensor([0]),salient_val=torch.tensor([.3]))
    q=TernaryV2QATLinear(a)
    x=torch.randn(3,5)
    assert torch.equal(q(x),a(x))
    q(x).sum().backward()
    assert q.latent.grad[0,0]==0
    assert q.latent.grad.abs().sum()>0
    with torch.no_grad():
        q.latent[1,0]=1.
    assert torch.equal(q(x),q.export()(x))


def test_scale_recovery_changes_only_exported_fp16_scales():
    packed = PackedTernaryLinear(
        torch.tensor([[-1, 0, 1, 0, -1], [1, 0, -1, 0, 1]]),
        torch.tensor([[0.3, 0.4], [0.2, 0.1]]), group=3,
        perm=torch.tensor([4, 2, 0, 3, 1]), salient_idx=torch.tensor([3]),
        salient_val=torch.tensor([0.2]), bias=torch.tensor([0.1, -0.1]),
    )
    baseline = packed.deployment_state()["tensors"]
    tuning = TernaryV2ScaleLinear(packed)
    x = torch.ones(2, 5, dtype=torch.float16)
    assert torch.equal(tuning(x), packed(x))
    tuning(x).sum().backward()
    assert tuning.log_gain.grad is not None and tuning.log_gain.grad.abs().sum() > 0
    with torch.no_grad():
        tuning.log_gain.add_(0.1)
    exported = tuning.export()
    assert torch.equal(tuning(x), exported(x))
    assert exported.deployment_bytes() == packed.deployment_bytes()
    assert torch.equal(packed.scales, baseline["scales"])
    assert not torch.equal(exported.scales, baseline["scales"])
    for key, value in exported.deployment_state()["tensors"].items():
        if key != "scales":
            assert torch.equal(value, baseline[key])


def test_joint_qat_has_strict_warm_and_export_forwards():
    packed = PackedTernaryLinear(
        torch.tensor([[0, 1, -1, 0, 1], [-1, 0, 0, 1, -1]]),
        torch.tensor([[0.2, 0.4], [0.3, 0.1]]), group=3,
        perm=torch.tensor([4, 2, 0, 3, 1]), salient_idx=torch.tensor([4]),
        salient_val=torch.tensor([0.2]), bias=torch.tensor([0.1, -0.1]),
    )
    joint = TernaryV2JointQATLinear(packed, packed.visible_weight() + 0.13)
    x = torch.ones(2, 5, dtype=torch.float16)
    assert torch.equal(joint(x), packed(x))
    joint(x).sum().backward()
    assert joint.latent.grad[0, 0] != 0 and joint.latent.grad[0, 4] == 0
    assert joint.log_gain.grad.abs().sum() > 0
    with torch.no_grad():
        joint.latent[0, 0] = 0.7
        joint.log_gain.add_(0.1)
    exported = joint.export()
    assert torch.equal(joint(x), exported(x))
    assert exported.deployment_bytes() == packed.deployment_bytes()
    assert not torch.equal(exported.packed, packed.packed)
    assert not torch.equal(exported.scales, packed.scales)


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(11,8)
        self.proj=nn.Linear(8,8)
        self.head=nn.Linear(8,11)
    def forward(self,x):
        return self.head(torch.tanh(self.proj(self.embed(x))))


@pytest.mark.parametrize("qat",[False,True])
def test_end_to_end_kd_and_restore(tmp_path,qat):
    from memory_native.donor.ptq import ptq_warm_start
    torch.manual_seed(99)
    net=_TinyLM()
    train=[torch.randint(0,11,(2,5)) for _ in range(3)]
    val=[torch.randint(0,11,(2,5)) for _ in range(2)]
    cache=build_teacher_cache(net,train,device="cpu",k=5)
    ptq_warm_start(net,train,mode="gptq_group",kind="ternary_v2",group=4,
                   refine_iters=1,progress=False,extra_skip=["head"],v2_seed_residual=False)
    configure_ternary_streams(net,777)
    if qat:
        assert use_qat_control(net)==1
    warm=evaluate_nll(net,val,"cpu")
    path=tmp_path/"best.pt"
    result=recover_kd(net,train,cache,val,device="cpu",steps=3,lr=.01,lr_end=.001,
                       eval_every=1,accumulate=2,output=path,qat=qat)
    assert result["warm_nll"]==warm and result["best_nll"]<=warm
    best=torch.load(path,weights_only=True)
    deployed=load_deployment(_TinyLM(),best)
    assert abs(evaluate_nll(deployed,val,"cpu")-result["best_nll"])<1e-6
    if not qat:
        assert int(net.proj.step_index)==3


def test_stacked_moe_export_and_restore():
    from memory_native.moe_ffn import HFModuleListSwiGLUExperts,SwiGLUCounterExpert
    class Container(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts=nn.Identity()
    a=Container()
    def projection(o,i):
        return TernaryV2Linear(torch.randint(-1,2,(o,i)),torch.ones(o,1),i)
    a.experts=HFModuleListSwiGLUExperts(
       [SwiGLUCounterExpert(projection(3,5),projection(3,5),projection(5,3)) for _ in range(2)],
       hidden_dim=5,intermediate_dim=3)
    x=torch.randn(4,5)
    routing=torch.tensor([[0],[0],[1],[0]])
    weights=torch.ones(4,1)
    before=a.experts(x,routing,weights)
    before.sum().backward()
    assert len(step_ternary(a))==6
    expect=a.experts(x,routing,weights)
    b=load_deployment(Container(),deployment_payload(a))
    assert torch.equal(expect,b.experts(x,routing,weights))


def test_legacy_actual_counter_control(tmp_path):
    from memory_native.ternary_v2_kd import use_legacy_control
    from memory_native.donor.ptq import ptq_warm_start
    torch.manual_seed(19)
    net=_TinyLM()
    train=[torch.randint(0,11,(1,8)) for _ in range(3)]
    cache=build_teacher_cache(net,train,device="cpu",k=5)
    ptq_warm_start(net,train,mode="gptq_group",kind="ternary_v2",group=4,
                   refine_iters=1,progress=False,extra_skip=["head"],v2_seed_residual=False)
    warm=evaluate_nll(net,train,"cpu")
    assert use_legacy_control(net)==1
    assert abs(evaluate_nll(net,train,"cpu")-warm)<1e-6
    path=tmp_path/"legacy.pt"
    result=recover_kd(net,train,cache,train,device="cpu",steps=2,lr=.01,lr_end=.001,
                   eval_every=1,output=path,legacy=True)
    assert result["best_nll"]<=warm and int(net.proj.counter.sr_step)==2
    deployed=load_deployment(_TinyLM(),torch.load(path,weights_only=True))
    assert abs(evaluate_nll(deployed,train,"cpu")-result["best_nll"])<1e-6
