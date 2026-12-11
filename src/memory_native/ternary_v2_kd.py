"""End-to-end strict ternary KD; a cached teacher, a single student, matched arms.

The teacher is evaluated before conversion and is not kept beside the student.
Sparse teacher distributions retain a separate tail-mass bin. This is a
coarsened KL, not full-vocabulary KD unless k equals the vocabulary size.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import hashlib
import math
import os
import torch
from torch import nn
from torch.nn import functional as F
from .ternary_v2 import (TernaryV2Linear, PackedTernaryLinear, unpack_ternary,
                         step_ternary, cosine_lr, _round)


class TernaryV2ScaleLinear(nn.Module):
    """Train existing group scales while keeping the strict trits and metadata fixed."""

    def __init__(self, layer: PackedTernaryLinear):
        super().__init__()
        self.base = layer
        self.log_gain = nn.Parameter(torch.zeros_like(layer.scales, dtype=torch.float32))
        inverse = torch.argsort(layer.perm.long())
        self.register_buffer("group_index", inverse // layer.group, persistent=False)
        trits = unpack_ternary(layer.packed, layer.in_features)[:, inverse]
        self.register_buffer("trits", trits, persistent=False)

    def storage_scales(self):
        dtype = self.base.scales.dtype
        limits = torch.finfo(dtype)
        min_subnormal = limits.tiny * limits.eps
        scales = self.base.scales.float() * self.log_gain.exp()
        return scales.clamp(min_subnormal, limits.max).to(dtype)

    def forward_codes(self, x, codes):
        scales = self.storage_scales().to(x.dtype)
        weight = codes * scales[:, self.group_index]
        if self.base.salient_idx.numel():
            weight.flatten()[self.base.salient_idx.long()] = self.base.salient_val.to(x.dtype)
        bias = None if self.base.bias is None else self.base.bias.to(x.dtype)
        return F.linear(x, weight, bias)

    def forward(self, x):
        return self.forward_codes(x, self.trits.to(x.dtype))

    @torch.no_grad()
    def export(self):
        state = self.base.deployment_state()
        state["tensors"]["scales"] = self.storage_scales().cpu()
        return PackedTernaryLinear.from_deployment_state(state, device=self.log_gain.device)


class TernaryV2JointQATLinear(TernaryV2ScaleLinear):
    """Learn both strict trits and stored scales with a straight-through gradient."""

    def __init__(self, layer: PackedTernaryLinear, donor_weight: torch.Tensor):
        super().__init__(layer)
        if donor_weight.shape != self.trits.shape:
            raise ValueError("donor matrix shape does not match the packed layer")
        codes = self.trits.float()
        with torch.no_grad():
            original_scales = layer.scales.float()[:, self.group_index]
            residual = donor_weight.to(codes) / original_scales - codes
            # Start inside each existing trit's quantization cell.
            latent = codes + residual.clamp_(-0.35, 0.35)
        self.latent = nn.Parameter(latent)
        del self.trits

    def hard_codes(self):
        return self.latent.detach().round().clamp_(-1, 1)

    def forward(self, x):
        latent = self.latent.to(x.dtype)
        codes = self.hard_codes().to(x.dtype) + (latent - latent.detach())
        return self.forward_codes(x, codes)

    @torch.no_grad()
    def export(self):
        return PackedTernaryLinear(
            self.hard_codes(), self.storage_scales(), self.base.group, perm=self.base.perm,
            salient_idx=self.base.salient_idx, salient_val=self.base.salient_val,
            bias=self.base.bias, scale_dtype=self.base.scales.dtype,
        )


class TernaryV2QATLinear(PackedTernaryLinear):
    """Matched warm-start conventional FP32 latent / AdamW STE control."""
    def __init__(self, layer):
        t=unpack_ternary(layer.packed,layer.in_features)
        orig=torch.empty_like(t); orig[:,layer.perm.long()]=t
        super().__init__(orig,layer.scales,layer.group,perm=layer.perm,
                         salient_idx=layer.salient_idx,salient_val=layer.salient_val,
                         bias=layer.bias,scale_dtype=layer.scales.dtype)
        self.latent=nn.Parameter(layer.visible_weight().detach().clone())

    def _original_scale(self):
        s=self._scale_cols()
        out=torch.empty_like(s);out[:,self.perm.long()]=s
        return out

    def _codes(self):
        t=_round(self.latent.detach()/self._original_scale()).clamp(-1,1)
        t.reshape(-1)[self.salient_idx.long()]=0
        return t

    def visible_weight(self,dtype=None):
        w=self._codes()*self._original_scale()
        w.reshape(-1)[self.salient_idx.long()]=self.salient_val.float()
        return w if dtype is None else w.to(dtype)

    def forward(self,x):
        hard=self.visible_weight()
        correction=self.latent-self.latent.detach()
        if self.salient_idx.numel():
            correction=correction.clone()
            correction.reshape(-1)[self.salient_idx.long()]=0
        w=hard+correction
        return F.linear(x,w.to(x.dtype),None if self.bias is None else self.bias.to(x.dtype))

    def export(self):
        return PackedTernaryLinear(self._codes(),self.scales,self.group,perm=self.perm,
                   salient_idx=self.salient_idx,salient_val=self.salient_val,
                   bias=self.bias,scale_dtype=self.scales.dtype)

    def deployment_state(self):
        return self.export().deployment_state()


class LegacyTernaryControl(PackedTernaryLinear):
    """Use the original Memory-Native group counter as a matched strict control.

    The original implementation updates in backward, so gradient accumulation
    and reused outstanding forwards are deliberately not allowed in this arm.
    """
    def __init__(self, layer, C=11):
        from .group_scale_packed import PackedGroupScaleCounterLinear
        from .group_scale_counter import GroupScaleCounterLinear
        t=unpack_ternary(layer.packed,layer.in_features)
        orig=torch.empty_like(t);orig[:,layer.perm.long()]=t
        super().__init__(orig,layer.scales,layer.group,perm=layer.perm,
                         salient_idx=layer.salient_idx,salient_val=layer.salient_val,
                         bias=layer.bias,scale_dtype=layer.scales.dtype)
        packed=(layer.in_features%4==0 and layer.group%4==0)
        cls=PackedGroupScaleCounterLinear if packed else GroupScaleCounterLinear
        kw={"kernel_mode":"torch"} if packed else {}
        self.counter=cls(layer.in_features,layer.out_features,group=layer.group,C=C,
                         lr=layer.config.lr,lr_scale=0.,residual_alpha=0.,
                         rms_beta=layer.config.rms_beta,rms_eps=layer.config.eps,**kw).to(layer.packed.device)
        self.counter.load_group_state(layer.scales.float(),orig,
            torch.zeros_like(orig),layer.perm,salient_idx=layer.salient_idx,salient_val=layer.salient_val)

    def forward(self,x):
        y=self.counter(x)
        return y if self.bias is None else y+self.bias.to(y.dtype)

    def visible_weight(self,dtype=None):
        return self.counter.visible_weight(dtype)

    def export(self):
        # Use the original strict weights; freeze the exact same group scales.
        w=self.counter.visible_weight().float()
        s=self._scale_cols();original_s=torch.empty_like(s)
        original_s[:,self.perm.long()]=s
        t=_round(w/original_s).clamp(-1,1)
        t.reshape(-1)[self.salient_idx.long()]=0
        return PackedTernaryLinear(t,self.scales,self.group,perm=self.perm,
               salient_idx=self.salient_idx,salient_val=self.salient_val,
               bias=self.bias,scale_dtype=self.scales.dtype)

    def deployment_state(self):
        return self.export().deployment_state()


def use_legacy_control(model,seed=0):
    from .rounding import configure_rounding_streams
    targets=[(n,m) for n,m in model.named_modules() if isinstance(m,TernaryV2Linear)]
    for path,m in targets:
        p,k=_parent(model,path);setattr(p,k,LegacyTernaryControl(m))
    configure_rounding_streams(model,seed=seed)
    return len(targets)


def _parent(model,path):
    base,_,key=path.rpartition(".")
    return (model.get_submodule(base) if base else model),key


def use_qat_control(model):
    targets=[(n,m) for n,m in model.named_modules() if isinstance(m,TernaryV2Linear)]
    for path,m in targets:
        p,k=_parent(model,path);setattr(p,k,TernaryV2QATLinear(m))
    return len(targets)


def configure_ternary_streams(model,seed=0):
    for path,m in model.named_modules():
        if isinstance(m,TernaryV2Linear):
            if int(m.step_index):
                raise ValueError("cannot reseed a live training stream")
            val=int.from_bytes(hashlib.sha256(f"{seed}:{path}".encode()).digest()[:8],"little")
            m.config=replace(m.config,seed=val%(2**63-1))


@torch.no_grad()
def cache_teacher_batch(logits,k,temperature):
    if temperature<=0 or k<1:
        raise ValueError("invalid KD parameters")
    z=logits.float()/temperature
    k=min(k,z.shape[-1])
    lp,idx=z.topk(k,dim=-1)
    lp=lp-torch.logsumexp(z,dim=-1,keepdim=True)
    if k<z.shape[-1]:
        tail=(torch.logsumexp(z.scatter(-1,idx,float("-inf")),dim=-1)
              -torch.logsumexp(z,dim=-1)).exp().clamp(0,1)
    else:
        tail=torch.zeros_like(lp[...,0])
    return {"indices":idx.cpu().to(torch.int32),"logp":lp.cpu(),
            "tail":tail.cpu(),"vocab":z.shape[-1],"temperature":float(temperature)}


def cached_kl(student,cache):
    if student.shape[:-1]!=cache["indices"].shape[:-1] or student.shape[-1]!=cache["vocab"]:
        raise ValueError("teacher/student shape mismatch")
    T=cache["temperature"]
    z=student.float()/T
    idx=cache["indices"].to(z.device,torch.long)
    lp=cache["logp"].to(z.device)
    p=lp.exp()
    logq=z.gather(-1,idx)-torch.logsumexp(z,dim=-1,keepdim=True)
    kl=(p*(lp-logq)).sum(-1)
    if idx.shape[-1]<z.shape[-1]:
        p_tail=cache["tail"].to(z.device)
        # Compute the tail partition exactly, with one temporary masked tensor.
        # Stable even when top-k carries essentially all the student mass.
        tail_logits=z.scatter(-1,idx,float("-inf"))
        logq_tail=torch.logsumexp(tail_logits,dim=-1)-torch.logsumexp(z,dim=-1)
        kl=kl+p_tail*(p_tail.clamp_min(1e-30).log()-logq_tail)
    return kl.mean()*T*T


def _logits(model,ids):
    out=model(ids)
    return out.logits if hasattr(out,"logits") else out


@torch.no_grad()
def build_teacher_cache(model,batches,*,device,k=64,temperature=2.0):
    model.eval()
    return [cache_teacher_batch(_logits(model,x.to(device)),k,temperature) for x in batches]


@torch.no_grad()
def evaluate_nll(model,batches,device):
    model.eval()
    total=count=0
    for x in batches:
        ids=x.to(device)
        z=_logits(model,ids)
        y=ids[:,1:].reshape(-1)
        total+=float(F.cross_entropy(z[:,:-1].float().reshape(-1,z.shape[-1]),y,reduction="sum"))
        count+=y.numel()
    if not count:
        raise ValueError("no validation tokens")
    return total/count


def deployment_payload(model):
    from .moe_ffn import HFModuleListSwiGLUExperts
    layers={n:m.deployment_state() for n,m in model.named_modules()
            if isinstance(m,PackedTernaryLinear)}
    topology={}
    for n,m in model.named_modules():
        if isinstance(m,HFModuleListSwiGLUExperts):
            topology[n]={"num_experts":m.num_experts,"hidden_dim":m.hidden_dim,
                         "intermediate_dim":m.intermediate_dim}
    def belongs(key):
        return any(key.startswith(n+".") for n in layers)
    tail={k:v.detach().cpu().clone() for k,v in model.state_dict().items()
          if not belongs(k) and isinstance(v,torch.Tensor)}
    return {"version":1,"layers":layers,"tail":tail,"stacked_moe":topology}


def load_deployment(model,payload):
    """Load on a compatible donor graph; supports the existing stacked MoE adapter."""
    from .moe_ffn import HFModuleListSwiGLUExperts,SwiGLUCounterExpert
    if payload["version"]!=1:
        raise ValueError("unknown model deployment version")
    remaining=dict(payload["layers"])
    for path,info in payload.get("stacked_moe",{}).items():
        experts=[]
        for e in range(info["num_experts"]):
            p=f"{path}.experts.{e}."
            modules=[PackedTernaryLinear.from_deployment_state(remaining.pop(p+n))
                     for n in ("gate","up","down")]
            experts.append(SwiGLUCounterExpert(*modules))
        parent,key=_parent(model,path)
        setattr(parent,key,HFModuleListSwiGLUExperts(experts,hidden_dim=info["hidden_dim"],
                                          intermediate_dim=info["intermediate_dim"]))
    for path,state in remaining.items():
        parent,key=_parent(model,path)
        if not isinstance(getattr(parent,key),nn.Linear):
            raise ValueError("incompatible donor layer: "+path)
        setattr(parent,key,PackedTernaryLinear.from_deployment_state(state))
    missing,unexpected=model.load_state_dict(payload["tail"],strict=False)
    expected={k for k in model.state_dict() if any(k.startswith(n+".") for n in payload["layers"])}
    if set(missing)!=expected or unexpected:
        raise ValueError(f"incompatible tail: missing={set(missing)-expected}, unexpected={unexpected}")
    return model


def _atomic_save(obj,path):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+".tmp")
    torch.save(obj,temp)
    os.replace(temp,p)


def recover_kd(student,train,teacher_cache,val,*,device,steps,lr,lr_end,
               eval_every=20,ce_alpha=.3,accumulate=1,output=None,qat=False,legacy=False):
    """Freeze non-ternary tail; commit exactly once after logical microbatch step."""
    if steps<0 or accumulate<1 or eval_every<1 or not train or len(train)!=len(teacher_cache):
        raise ValueError("invalid KD budget/cache")
    if not 0<=ce_alpha<=1:
        raise ValueError("invalid CE alpha")
    for p in student.parameters():
        p.requires_grad_(False)
    layers=[m for m in student.modules() if isinstance(m,TernaryV2Linear)]
    qats=[m for m in student.modules() if isinstance(m,TernaryV2QATLinear)]
    old=[m for m in student.modules() if isinstance(m,LegacyTernaryControl)]
    if (qat and legacy) or sum(bool(x) for x in (layers,qats,old)) != 1:
        raise ValueError("mixed or absent update mechanisms")
    if qat != bool(qats) or legacy != bool(old):
        raise ValueError("runner arm does not match model")
    if legacy and accumulate!=1:
        raise ValueError("legacy updates in backward; accumulation is unsupported")
    for m in layers:
        m._tap.requires_grad_(True)
    for m in qats:
        m.latent.requires_grad_(True)
    for m in old:
        for p in m.counter.parameters():
            p.requires_grad_(True)
    opt=torch.optim.AdamW([m.latent for m in qats],lr=lr,weight_decay=0.) if qat else None
    warm=evaluate_nll(student,val,device)
    if not math.isfinite(warm):
        raise FloatingPointError("nonfinite warm checkpoint")
    best=warm; best_step=0
    history=[{"step":0,"strict_nll":warm}]
    if output:
        if Path(output).exists():
            raise FileExistsError(output)
        _atomic_save(deployment_payload(student),output)
    for i in range(steps):
        # Eval on the frozen graph disables dropout, but custom V2 layers need train mode.
        student.eval()
        for m in layers:
            m.train()
            m.zero_grad()
        rate=cosine_lr(i,max(1,steps-1),lr,lr_end)
        for m in old:
            m.train()
            m.counter.lr=rate
        if opt:
            opt.zero_grad(set_to_none=True)
        lsum=0.
        for micro in range(accumulate):
            j=(i*accumulate+micro)%len(train)
            ids=train[j].to(device)
            z=_logits(student,ids)
            loss=(1-ce_alpha)*cached_kl(z,teacher_cache[j])
            if ce_alpha:
                loss=loss+ce_alpha*F.cross_entropy(z[:,:-1].float().reshape(-1,z.shape[-1]),
                                                   ids[:,1:].reshape(-1))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite KD loss")
            (loss/accumulate).backward()
            lsum+=float(loss.detach())/accumulate
        if opt:
            for m in qats:
                if m.latent.grad is not None and not bool(torch.isfinite(m.latent.grad).all()):
                    raise FloatingPointError("nonfinite QAT gradient")
            for group in opt.param_groups: group["lr"]=rate
            opt.step()
            telemetry=[]
        elif legacy:
            telemetry=[]
        else:
            telemetry=step_ternary(student,lr=rate)
        if (i+1)%eval_every==0 or i+1==steps:
            score=evaluate_nll(student,val,device)
            if not math.isfinite(score):
                raise FloatingPointError("nonfinite strict validation")
            history.append({"step":i+1,"strict_nll":score,"train_loss":lsum,"lr":rate,
                            "flips":sum(t["flips"] for t in telemetry),
                            "blocked":sum(t["blocked"] for t in telemetry),
                            "active_layers":len(telemetry)})
            if score<best:
                best,best_step=score,i+1
                if output:
                    _atomic_save(deployment_payload(student),output)
    return {"warm_nll":warm,"best_nll":best,"best_step":best_step,"history":history}
