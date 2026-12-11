"""Strict packed ternary recovery v2. Eager reference backend, CPU/CUDA.

Visible state, raw-gradient EMA and quantisation residual are independent.
No hidden state participates in the forward. The caller accumulates gradients
and commits once per logical step, including reused/sparsely activated layers.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Optional
import torch
from torch import nn
from torch.nn import functional as F


def _pad(x, width, value=0):
    return F.pad(x, (0, (-x.shape[-1]) % width), value=value)


def pack_ternary(t: torch.Tensor) -> torch.Tensor:
    """Five trits per byte (little-endian base 3), padding with zero weights."""
    if t.ndim != 2 or not bool(((t == -1) | (t == 0) | (t == 1)).all()):
        raise ValueError("expected a 2D ternary matrix")
    return _pack_ternary(t)


def _pack_ternary(t):
    d = (_pad(t.to(torch.int16), 5) + 1).reshape(t.shape[0], -1, 5)
    p = torch.tensor([1, 3, 9, 27, 81], device=t.device, dtype=torch.int16)
    return (d * p).sum(-1).to(torch.uint8)


def unpack_ternary(packed: torch.Tensor, width: int) -> torch.Tensor:
    if packed.dtype != torch.uint8 or packed.ndim != 2 or width < 1 or packed.shape[-1] != (width + 4)//5:
        raise ValueError("invalid packed ternary shape or type")
    if bool((packed >= 243).any()):
        raise ValueError("invalid base-3 byte")
    return _unpack_ternary(packed, width)


def _unpack_ternary(packed, width):
    p = torch.tensor([1, 3, 9, 27, 81], device=packed.device, dtype=torch.int16)
    return (((packed.to(torch.int16).unsqueeze(-1) // p) % 3) - 1).reshape(packed.shape[0], -1)[:, :width].to(torch.int8)


def _round(x, generator=None, stochastic=False):
    if not stochastic:
        # nearest, midpoint ties away from zero, odd-symmetric
        return x.sign() * (x.abs() + 0.5).floor()
    lo = x.floor()
    return lo + (torch.rand(x.shape, device=x.device, generator=generator) < x-lo).to(x.dtype)


def pack_momentum(m: torch.Tensor, group: int = 32, *, generator=None, stochastic=True):
    """Symmetric signed INT4 EMA; BF16 per-group scales, true nibble packing."""
    if m.ndim != 2 or group < 2 or group % 2:
        raise ValueError("momentum group must be positive and even")
    if not bool(torch.isfinite(m).all()):
        raise FloatingPointError("nonfinite momentum")
    return _pack_momentum(m, group, generator, stochastic)


def _pack_momentum(m, group, generator, stochastic):
    x = _pad(m.float(), group).reshape(m.shape[0], -1, group)
    s = (x.abs().amax(-1)/7).clamp_min(torch.finfo(torch.bfloat16).tiny).to(torch.bfloat16)
    # BF16 scale rounding can slightly reduce the range; the clamp is intentional.
    q = _round(x/s.float().unsqueeze(-1), generator, stochastic).clamp(-7, 7).to(torch.int16) + 8
    q = q.reshape(m.shape[0], -1)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8), s


def unpack_momentum(codes, scales, width, group=32):
    q = torch.stack(((codes & 15).to(torch.int16), (codes >> 4).to(torch.int16)), -1)
    q = q.reshape(codes.shape[0], -1, group).float() - 8
    return (q*scales.float().unsqueeze(-1)).reshape(codes.shape[0], -1)[:, :width]


@dataclass(frozen=True)
class TernaryV2Config:
    lr: float = 0.002
    momentum: float = 0.9
    momentum_dtype: str = "int4"  # none, fp32, bf16, int4
    momentum_group: int = 32
    rms_beta: float = 0.99
    eps: float = 1e-8
    rms_scope: str = "row"       # row or group; v is EMA of raw gradient squares
    rms_bias_correction: bool = True
    residual_dtype: str = "int8" # int8, fp32
    residual_bound: float = 1.0  # units of the fixed group scale
    stochastic: bool = True      # SR of hidden states, not forward weights
    curvature_gate: bool = False
    curvature_weight: float = 1.0
    max_step: float = 1.0       # maximum proposed displacement in scale units
    tile_rows: int = 128
    seed: int = 0

    def __post_init__(self):
        if (self.momentum_dtype not in {"none","fp32","bf16","int4"}
                or self.residual_dtype not in {"int8","fp32"}
                or self.rms_scope not in {"row","group"}):
            raise ValueError("unsupported training state format")
        if (not 0 <= self.momentum < 1 or not 0 <= self.rms_beta < 1
                or not 0 < self.eps or not 0 < self.residual_bound
                or not 0 < self.max_step or self.lr < 0 or self.curvature_weight < 0
                or self.tile_rows < 1 or self.momentum_group < 2 or self.momentum_group % 2):
            raise ValueError("invalid recovery configuration")
        if not all(math.isfinite(x) for x in (self.lr,self.momentum,self.rms_beta,self.eps,
                    self.residual_bound,self.max_step,self.curvature_weight)):
            raise ValueError("nonfinite recovery configuration")


class PackedTernaryLinear(nn.Module):
    """Inference-only artifact. No optimizer buffers or master weights.

    Column permutation follows Solver-v3: perm maps packed columns to original
    columns; salient indices are ORIGINAL-order flat indices. Scales are fixed.
    The reference forward decodes a dense matrix temporarily; not a fused kernel.
    """
    def __init__(self, t, scales, group=128, *, perm=None, salient_idx=None,
                 salient_val=None, bias=None, scale_dtype=torch.float16):
        super().__init__()
        if t.ndim != 2 or min(t.shape) < 1 or group < 1:
            raise ValueError("invalid matrix/group")
        if scale_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("invalid scale dtype")
        self.out_features, self.in_features = t.shape
        self.group = int(group)
        self.n_groups = (self.in_features + group - 1)//group
        dev = t.device
        if scales.shape != (self.out_features, self.n_groups):
            raise ValueError("scale shape mismatch")
        scales = scales.detach().to(device=dev, dtype=scale_dtype)
        if not bool((torch.isfinite(scales) & (scales > 0)).all()):
            raise ValueError("scale is nonpositive/nonfinite after storage conversion")
        perm = torch.arange(self.in_features, device=dev) if perm is None else perm.to(dev, torch.long)
        if perm.shape != (self.in_features,) or not torch.equal(perm.sort().values, torch.arange(self.in_features,device=dev)):
            raise ValueError("invalid column permutation")
        idx = torch.empty(0,dtype=torch.int64,device=dev) if salient_idx is None else salient_idx.to(dev,torch.long).flatten()
        val = torch.empty(0,dtype=torch.float16,device=dev) if salient_val is None else salient_val.detach().to(dev,torch.float16).flatten()
        if idx.numel() != val.numel() or idx.unique().numel() != idx.numel() or not bool(torch.isfinite(val).all()):
            raise ValueError("invalid salient channel")
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= t.numel()):
            raise ValueError("salient index out of range")
        if not bool(((t == -1)|(t == 0)|(t == 1)).all()):
            raise ValueError("nonternary donor codes")
        t = t.detach().to(torch.int8).clone()
        t.reshape(-1)[idx] = 0
        self.register_buffer("packed", pack_ternary(t[:,perm]))
        self.register_buffer("scales", scales.clone())
        self.register_buffer("perm", perm.to(torch.int32).clone())
        self.register_buffer("salient_idx", idx.to(torch.int32) if t.numel() < 2**31 else idx)
        self.register_buffer("salient_val", val.clone())
        if bias is not None and (bias.shape != (self.out_features,) or not bool(torch.isfinite(bias).all())):
            raise ValueError("invalid bias")
        self.register_buffer("bias", None if bias is None else bias.detach().to(dev).clone())

    def _scale_cols(self, lo=0, hi=None):
        return self.scales[lo:hi].float().repeat_interleave(self.group, dim=1)[:, :self.in_features]

    def _salient_positions(self):
        idx = self.salient_idx.long()
        return idx//self.in_features, torch.argsort(self.perm.long())[idx%self.in_features]

    def visible_weight(self, dtype=None):
        t = _unpack_ternary(self.packed,self.in_features)
        w = t.float()*self._scale_cols()
        out = torch.empty_like(w)
        out[:, self.perm.long()] = w
        out.reshape(-1)[self.salient_idx.long()] = self.salient_val.float()
        return out if dtype is None else out.to(dtype)

    def forward(self, x):
        return F.linear(x, self.visible_weight(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    def deployment_bytes(self):
        return sum(b.numel()*b.element_size() for b in (
            self.packed,self.scales,self.perm,self.salient_idx,self.salient_val,self.bias) if b is not None)

    def deployment_state(self):
        names = ("packed","scales","perm","salient_idx","salient_val","bias")
        return {"version": 1, "group": self.group, "in_features":self.in_features,
                "out_features":self.out_features, "tensors": {
                    n:getattr(self,n).detach().cpu().clone() for n in names if getattr(self,n) is not None}}

    @classmethod
    def from_deployment_state(cls, state, device="cpu"):
        if state["version"] != 1:
            raise ValueError("unknown deployment format")
        a = state["tensors"]
        p = a["perm"].long()
        t = unpack_ternary(a["packed"],state["in_features"])
        if t.shape[0] != state["out_features"]:
            raise ValueError("invalid output width")
        orig = torch.empty_like(t); orig[:,p] = t
        return cls(orig,a["scales"],state["group"],perm=p,
                   salient_idx=a["salient_idx"],salient_val=a["salient_val"],
                   bias=a.get("bias"),scale_dtype=a["scales"].dtype).to(device)


class _StrictLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tap, layer):
        ctx.layer = layer
        ctx.generation = layer._generation
        ctx.save_for_backward(x)
        return PackedTernaryLinear.forward(layer,x)

    @staticmethod
    def backward(ctx, dy):
        layer = ctx.layer
        if ctx.generation != layer._generation:
            raise RuntimeError("visible weights changed before all backward calls")
        (x,) = ctx.saved_tensors
        with torch.no_grad():
            # Match the pre-update forward weight and gradient dtype.
            dx = (dy @ layer.visible_weight(dy.dtype)).to(x.dtype) if ctx.needs_input_grad[0] else None
            layer.accumulate_io(x,dy)
        return dx,None,None


class TernaryV2Linear(PackedTernaryLinear):
    """Strict training with an explicit optimizer step; no update inside backward.

    Only active layers allocate a temporary FP32 gradient buffer. This is a
    reference algorithm, not a zero-gradient-memory implementation. Gradients
    from repeated calls are summed; caller scales microbatch losses if needed.
    """
    def __init__(self,t,scales,group=128,*,config=None,residual=None,**kw):
        super().__init__(t,scales,group,**kw)
        self.config = config or TernaryV2Config()
        c = self.config
        dev = self.packed.device
        o,i = self.out_features,self.in_features
        self.register_buffer("step_index",torch.zeros((),dtype=torch.int64,device=dev))
        self.register_buffer("v",torch.zeros(o,1 if c.rms_scope=="row" else self.n_groups,device=dev))
        if c.momentum_dtype == "int4":
            width = ((i+c.momentum_group-1)//c.momentum_group)*c.momentum_group
            self.register_buffer("m",torch.full((o,width//2),136,dtype=torch.uint8,device=dev))
            self.register_buffer("m_scale",torch.ones(o,width//c.momentum_group,dtype=torch.bfloat16,device=dev))
        elif c.momentum_dtype == "none":
            self.register_buffer("m",torch.empty(0,device=dev))
            self.register_buffer("m_scale",torch.empty(0,device=dev))
        else:
            self.register_buffer("m",torch.zeros(o,i,device=dev,dtype=torch.float32 if c.momentum_dtype=="fp32" else torch.bfloat16))
            self.register_buffer("m_scale",torch.empty(0,device=dev))
        self.register_buffer("r",torch.zeros(o,i,device=dev,dtype=torch.int8 if c.residual_dtype=="int8" else torch.float32))
        self.register_buffer("hdiag",torch.empty(0,device=dev))
        self._tap = nn.Parameter(torch.zeros((),device=dev),requires_grad=True)
        self._gradient = None
        self._generation = 0
        if residual is not None:
            if residual.shape != (o,i) or not bool(torch.isfinite(residual).all()):
                raise ValueError("invalid initial residual")
            r = residual.to(dev,torch.float32)[:,self.perm.long()]
            # Residual is a physical displacement in weight units.
            r = (r/self._scale_cols()).clamp(-c.residual_bound,c.residual_bound)
            rows,cols = self._salient_positions()
            r[rows,cols] = 0
            self.r.copy_(self._encode_residual(r,None,False))

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        key = prefix+"hdiag"
        if key in state_dict:
            self.hdiag = torch.empty_like(state_dict[key],device=self.packed.device)
        super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)
        self._gradient = None
        self._generation += 1

    def _encode_residual(self,r,generator,stochastic):
        if self.config.residual_dtype=="fp32":
            return r
        return _round(r*(127/self.config.residual_bound),generator,stochastic).clamp(-127,127).to(torch.int8)

    def residual_units(self,lo=0,hi=None):
        r = self.r[lo:hi].float()
        return r if self.config.residual_dtype=="fp32" else r*(self.config.residual_bound/127)

    def momentum_value(self,lo=0,hi=None):
        if self.config.momentum_dtype=="none":
            raise ValueError("momentum disabled")
        if self.config.momentum_dtype=="int4":
            return unpack_momentum(self.m[lo:hi],self.m_scale[lo:hi],self.in_features,self.config.momentum_group)
        return self.m[lo:hi].float()

    def set_curvature(self,hdiag):
        h = torch.as_tensor(hdiag,device=self.packed.device,dtype=torch.float32)
        if h.shape != (self.in_features,) or not bool((torch.isfinite(h)&(h>=0)).all()):
            raise ValueError("curvature must be a finite nonnegative input-column diagonal")
        self.hdiag = h[self.perm.long()].clone()

    def forward(self,x):
        if self.training and torch.is_grad_enabled():
            return _StrictLinearFn.apply(x,self._tap,self)
        return super().forward(x)

    @torch.no_grad()
    def accumulate_io(self,x,dy):
        x = x.reshape(-1,self.in_features).float()[:,self.perm.long()]
        dy = dy.reshape(-1,self.out_features).float()
        if x.shape[0] != dy.shape[0]:
            raise ValueError("activation/gradient length mismatch")
        if self._gradient is None:
            self._gradient = torch.zeros(self.out_features,self.in_features,device=self.packed.device)
        # Tile correlation to avoid another full-sized gradient temporary.
        for lo in range(0,self.out_features,self.config.tile_rows):
            hi = min(lo+self.config.tile_rows,self.out_features)
            self._gradient[lo:hi].addmm_(dy[:,lo:hi].T,x)

    def zero_grad(self,set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        self._gradient = None

    @torch.no_grad()
    def apply_gradient(self,gradient,*,lr=None,grad_scale=1.0):
        """Direct reference update; gradient is in original column order."""
        if self._gradient is not None:
            raise RuntimeError("pending backward gradient; commit or clear it first")
        if gradient.shape != (self.out_features,self.in_features):
            raise ValueError("gradient shape mismatch")
        return self._update(gradient.detach().to(self.packed.device,torch.float32)[:,self.perm.long()],lr,grad_scale)

    @torch.no_grad()
    def step(self,*,lr=None,grad_scale=1.0):
        if self._gradient is None:
            return None # sparse expert not activated: no update, no clock advance
        result = self._update(self._gradient,lr,grad_scale)
        self._gradient = None
        return result

    @torch.no_grad()
    def _update(self,grad,lr,grad_scale):
        c = self.config
        lr = c.lr if lr is None else float(lr)
        if not math.isfinite(lr) or lr<0 or not math.isfinite(grad_scale) or grad_scale<=0:
            raise ValueError("invalid LR/gradient scale")
        if c.curvature_gate and self.hdiag.numel()==0:
            raise RuntimeError("curvature gate requires a calibrated diagonal")
        if not bool(torch.isfinite(grad).all()):
            raise FloatingPointError("nonfinite gradient, update rejected before mutation")
        if lr==0:
            return {"flips":0,"blocked":0,"saturated":0,"coefficients":grad.numel(),"step":int(self.step_index)}
        k = int(self.step_index)+1
        rng = torch.Generator(device=self.packed.device)
        rng.manual_seed((c.seed+1000003*k)%(2**63-1))
        rows,cols = self._salient_positions()
        flips=blocked=saturated=0
        discarded=0.0
        for lo in range(0,self.out_features,c.tile_rows):
            hi = min(lo+c.tile_rows,self.out_features)
            g = grad[lo:hi].float()/grad_scale
            g = g.clone()
            sel = (rows>=lo)&(rows<hi)
            frozen = (rows[sel]-lo,cols[sel])
            g[frozen]=0
            t = _unpack_ternary(self.packed[lo:hi],self.in_features).float()
            s = self._scale_cols(lo,hi)
            # Integrate raw signed gradients BEFORE normalization.
            if c.momentum_dtype=="none":
                m = g
            else:
                m = c.momentum*self.momentum_value(lo,hi)+(1-c.momentum)*g
                m[frozen]=0
                if c.momentum_dtype=="int4":
                    q,ms = _pack_momentum(m,c.momentum_group,rng,c.stochastic)
                    self.m[lo:hi].copy_(q); self.m_scale[lo:hi].copy_(ms)
                else:
                    self.m[lo:hi].copy_(m)
            # Row/group RMS of raw g; padding does not dilute a short last group.
            if c.rms_scope=="row":
                g2 = g.square().mean(1,keepdim=True)
            else:
                gp = _pad(g,self.group).reshape(hi-lo,-1,self.group)
                sizes = (self.in_features-torch.arange(self.n_groups,device=g.device)*self.group).clamp(max=self.group)
                g2 = gp.square().sum(-1)/sizes
            v = self.v[lo:hi]
            v.mul_(c.rms_beta).add_(g2,alpha=1-c.rms_beta)
            vv = v/(1-c.rms_beta**k) if c.rms_bias_correction else v
            den = vv.sqrt().clamp_min(c.eps)
            if c.rms_scope=="group":
                den = den.repeat_interleave(self.group,1)[:,:self.in_features]
            mhat = m if c.momentum_dtype=="none" else m/(1-c.momentum**k)
            delta = (-lr*mhat/den/s).clamp(-c.max_step,c.max_step)
            old_r = self.residual_units(lo,hi)
            z = t+old_r+delta
            proposal = _round(z).clamp(-1,1)
            if c.curvature_gate:
                dw = (proposal-t)*s
                # Diagonal quadratic surrogate, NOT an exact network-loss guarantee.
                score = g*dw+0.5*c.curvature_weight*self.hdiag*dw.square()
                reject = (proposal!=t)&(score>=0)
                blocked += int(reject.sum())
                proposal = torch.where(reject,t,proposal)
            proposal[frozen]=0
            r = z-proposal
            # Anti-windup: discard outward residual at a representational rail.
            rail = ((proposal==1)&(r>0))|((proposal==-1)&(r<0))
            bounded = torch.where(rail,0.,r.clamp(-c.residual_bound,c.residual_bound))
            bounded[frozen]=0
            saturated += int((rail|(r.abs()>c.residual_bound)).sum())
            discarded += float(((r-bounded)*s).abs().sum())
            flips += int((proposal!=t).sum())
            self.packed[lo:hi].copy_(_pack_ternary(proposal))
            self.r[lo:hi].copy_(self._encode_residual(bounded,rng,c.stochastic))
        self.step_index.fill_(k)
        self._generation += 1
        return {"flips":flips,"blocked":blocked,"saturated":saturated,
                "discarded_displacement_l1":discarded,"coefficients":grad.numel(),"step":k}

    @torch.no_grad()
    def rescale_(self,new_scales):
        """Explicit scale ablation: preserve latent physical position before clipping."""
        if self._gradient is not None:
            raise RuntimeError("rescale with pending gradients")
        new = new_scales.to(self.scales.device,self.scales.dtype)
        if new.shape!=self.scales.shape or not bool((torch.isfinite(new)&(new>0)).all()):
            raise ValueError("invalid new scales")
        t = _unpack_ternary(self.packed,self.in_features).float()
        old = self._scale_cols()
        newcols = new.float().repeat_interleave(self.group,1)[:,:self.in_features]
        r = (old*(t+self.residual_units())/newcols-t).clamp(-self.config.residual_bound,self.config.residual_bound)
        # Preserve unchanged groups exactly; do not re-round dormant residuals.
        enc = self._encode_residual(r,None,False)
        self.r.copy_(torch.where(old==newcols,self.r,enc))
        self.scales.copy_(new)
        self._generation += 1

    def training_state_bytes(self):
        return sum(b.numel()*b.element_size() for b in self.buffers())+self._tap.numel()*self._tap.element_size()

    def export(self):
        return PackedTernaryLinear.from_deployment_state(self.deployment_state(),self.packed.device)

    def get_extra_state(self):
        return {"format":1,"config":asdict(self.config),"group":self.group}

    def set_extra_state(self,state):
        if state != self.get_extra_state():
            raise ValueError("checkpoint configuration mismatch; construct matching training layer")


def step_ternary(model,*,lr=None,grad_scale=1.0):
    layers = [m for m in model.modules() if isinstance(m,TernaryV2Linear)]
    # Preflight all active grads before changing any layer.
    if not math.isfinite(grad_scale) or grad_scale<=0:
        raise ValueError("invalid gradient scale")
    for m in layers:
        if m._gradient is not None:
            if not bool(torch.isfinite(m._gradient).all()):
                raise FloatingPointError("nonfinite model gradient; no layers updated")
            if m.config.curvature_gate and m.hdiag.numel()==0:
                raise RuntimeError("missing curvature for active layer")
    return [m.step(lr=lr,grad_scale=grad_scale) for m in layers if m._gradient is not None]


def cosine_lr(step,steps,start,end):
    if steps<1 or not 0<=step<=steps or not 0<=end<=start:
        raise ValueError("invalid cosine schedule")
    return end+(start-end)*0.5*(1+math.cos(math.pi*step/steps))



def from_solver_state(state, *, group=128, C=11, config=None,
                      seed_residual=True, scale_dtype=torch.float32, bias=None):
    """Bridge to the existing calibrated Solver-v3, including act order/salient."""
    S,t,c,perm,idx,val = state
    if C < 1:
        raise ValueError("invalid solver C")
    dev = t.device
    S,perm,c = S.to(dev),perm.to(dev,torch.long),c.to(dev)
    gidx = torch.empty_like(perm)
    gidx[perm] = torch.arange(t.shape[1],device=dev)//group
    residual = c.float()/C*S.float()[:,gidx] if seed_residual else None
    return TernaryV2Linear(t,S,group,config=config,perm=perm,salient_idx=idx,
                           salient_val=val,bias=bias,residual=residual,scale_dtype=scale_dtype)


def training_checkpoint(layer):
    """Portable checkpoint, distinct from the inference artifact."""
    if layer._gradient is not None:
        raise RuntimeError("checkpoint requires a completed logical step")
    return {"version":1, "deployment":layer.deployment_state(),
            "config":asdict(layer.config), "state":{
                k:v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v
                for k,v in layer.state_dict().items()}}


def restore_training_checkpoint(payload, device="cpu"):
    if payload["version"] != 1:
        raise ValueError("unknown training checkpoint")
    deploy = PackedTernaryLinear.from_deployment_state(payload["deployment"],"cpu")
    t = unpack_ternary(deploy.packed,deploy.in_features)
    orig = torch.empty_like(t); orig[:,deploy.perm.long()] = t
    layer = TernaryV2Linear(orig,deploy.scales,deploy.group,
        config=TernaryV2Config(**payload["config"]),perm=deploy.perm,
        salient_idx=deploy.salient_idx,salient_val=deploy.salient_val,
        bias=deploy.bias,scale_dtype=deploy.scales.dtype)
    layer.load_state_dict(payload["state"])
    return layer.to(device)
