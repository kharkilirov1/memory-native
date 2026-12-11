"""Layer/expert-wise bounded recovery using real strict ternary state.

Input pairs are taken from a frozen teacher (or the original linear weights).
For a MoE expert, supply the actual routed activations, not synthetic coverage.
This module does not change routers or invent calibration for dead experts.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import math
import os

import torch
from torch.nn import functional as F

from .ternary_v2 import (TernaryV2Config, PackedTernaryLinear, from_solver_state,
                         cosine_lr, training_checkpoint, restore_training_checkpoint)
from .donor.ptq import solve_group_state


@torch.no_grad()
def gram(inputs, *, chunk=1024, device=None):
    x = inputs.reshape(-1,inputs.shape[-1])
    if not x.shape[0]:
        raise ValueError("empty routed calibration")
    d = torch.device(device or x.device)
    H = torch.zeros(x.shape[1],x.shape[1],device=d,dtype=torch.float32)
    for xx in x.split(chunk):
        xx = xx.to(d,torch.float32)
        H.addmm_(xx.T,xx)
    return H/x.shape[0]


@torch.no_grad()
def local_loss(layer, weight, inputs, *, targets=None, chunk=128):
    x = inputs.reshape(-1,layer.in_features)
    if not len(x):
        raise ValueError("empty held-out data")
    w = layer.visible_weight(torch.float32)
    total = 0.
    for start in range(0,len(x),chunk):
        xx = x[start:start+chunk].to(w.device,torch.float32)
        yy = F.linear(xx,weight) if targets is None else targets[start:start+chunk].to(w.device,torch.float32)
        total += float((F.linear(xx,w)-yy).square().sum())
    return total/(len(x)*layer.out_features)


def recover_linear(weight, train_x, val_x, *, calib_x=None, train_y=None, val_y=None,
                   group=128, C=11, config=None, steps=200, batch=64, lr_end=1e-4,
                   eval_every=20, seed=0, device="cpu", scale_dtype=torch.float16,
                   solver_kwargs=None, initial_state=None, return_warm=False):
    """Fit one linear projection, keeping the warm checkpoint if recovery fails.

    Calibration/train/held-out sets must be disjoint (caller supplies separate
    tensors). Local MSE is a proxy, NOT end-to-end language-model quality.
    Only one weight matrix, its optimizer state and bounded token batches are
    placed on the requested device. No full model is allocated by this function.
    """
    if weight.ndim!=2 or min(weight.shape)<1:
        raise ValueError("weight must be [out,in]")
    if steps<0 or batch<1 or eval_every<1:
        raise ValueError("invalid recovery budget")
    for name,x in (("train",train_x),("val",val_x),("calib",calib_x if calib_x is not None else train_x)):
        if x.ndim!=2 or x.shape[1]!=weight.shape[1] or not len(x) or not bool(torch.isfinite(x).all()):
            raise ValueError("invalid "+name+" activation matrix")
    for name,y,x in (("train",train_y,train_x),("val",val_y,val_x)):
        if y is not None and (y.shape!=(len(x),weight.shape[0]) or not bool(torch.isfinite(y).all())):
            raise ValueError("invalid "+name+" targets")
    c=config or TernaryV2Config(seed=seed)
    if not 0<=lr_end<=c.lr:
        raise ValueError("invalid final LR")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("nonfinite donor")
    w=weight.detach().to(device,torch.float32)
    H=gram(calib_x if calib_x is not None else train_x,device=device)
    options=dict(refine_iters=4,scale_refit="align",grid="itf",
                 salient_first=0.,in_sweep_refit=True)
    options.update(solver_kwargs or {})
    if initial_state is None:
        initial_state,_=solve_group_state(w,H,group=group,C=C,**options)
    student=from_solver_state(initial_state,group=group,C=C,config=c,scale_dtype=scale_dtype).to(device)
    # Local mean squared error has diagonal 2 E[x_i^2]/out_features per output row.
    student.set_curvature(2*torch.diagonal(H)/student.out_features)
    del H
    best=local_loss(student,w,val_x,targets=val_y)
    warm=best
    best_step=0
    best_payload=student.deployment_state()
    warm_payload=best_payload
    history=[{"step":0,"strict_val_mse":warm}]
    rng=torch.Generator(device="cpu").manual_seed(seed)
    for k in range(1,steps+1):
        ids=torch.randint(len(train_x),(batch,),generator=rng)
        x=train_x[ids].to(device,torch.float32)
        y=F.linear(x,w) if train_y is None else train_y[ids].to(device,torch.float32)
        pred=student(x)
        loss=F.mse_loss(pred,y)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite local loss")
        loss.backward()
        lr=cosine_lr(k-1,max(1,steps-1),c.lr,lr_end)
        telemetry=student.step(lr=lr)
        if k%eval_every==0 or k==steps:
            score=local_loss(student,w,val_x,targets=val_y)
            if not math.isfinite(score):
                raise FloatingPointError("nonfinite strict validation")
            history.append({"step":k,"strict_val_mse":score,"train_mse":float(loss.detach()),
                            "lr":lr,**telemetry})
            if score<best:
                best,best_step=score,k
                best_payload=student.deployment_state()
    best_layer=PackedTernaryLinear.from_deployment_state(best_payload)
    metrics={"warm_mse":warm,"best_mse":best,"best_step":best_step,
             "history":history,"train_tokens":len(train_x),"val_tokens":len(val_x),
             "calib_tokens":len(calib_x if calib_x is not None else train_x),
             "deployment_bytes":best_layer.deployment_bytes(),
             "training_state_bytes":student.training_state_bytes(),
             "config":asdict(c),"solver":options}
    if return_warm:
        return best_layer,metrics,PackedTernaryLinear.from_deployment_state(warm_payload)
    return best_layer,metrics


def recover_swiglu_expert(gate, up, down, train_x, val_x, *, calib_x=None, **kw):
    """Recover one routed SwiGLU expert from actual hidden-state activations.

    Gate and up are independently fit. Down uses STUDENT activations and teacher
    targets (asymmetric/cascade-aware local reconstruction). Return three packed
    projections and the end-to-end expert held-out error. Router is untouched.
    """
    if gate.shape!=up.shape or down.shape!=(gate.shape[1],gate.shape[0]):
        raise ValueError("invalid SwiGLU shapes")
    calib=train_x if calib_x is None else calib_x
    g,gm,gw=recover_linear(gate,train_x,val_x,calib_x=calib,return_warm=True,**kw)
    u,um,uw=recover_linear(up,train_x,val_x,calib_x=calib,return_warm=True,**kw)
    # Bounded expert token cache on CPU; both actual and warm branches use it.
    gate,up,down=(z.detach().cpu() for z in (gate,up,down))
    train_x,val_x,calib=(z.detach().cpu() for z in (train_x,val_x,calib))
    def features(x,gp,up):
        return F.silu(gp(x.float()))*up(x.float())
    def teacher(x):
        return F.silu(F.linear(x.float(),gate.float()))*F.linear(x.float(),up.float())
    xs,vs,cs=(features(x,g,u) for x in (train_x,val_x,calib))
    yt=F.linear(teacher(train_x),down.float())
    yv=F.linear(teacher(val_x),down.float())
    d,dm=recover_linear(down,xs,vs,calib_x=cs,train_y=yt,val_y=yv,**kw)
    err=float(F.mse_loss(d(vs),yv))
    # Protect the composed expert, not just individual projections.
    if gm["best_step"]==0 and um["best_step"]==0:
        warm_down=dm["warm_mse"]
        warm=warm_down
        layers={"gate":g,"up":u,"down":d}
    else:
        wx,wv,wc=(features(x,gw,uw) for x in (train_x,val_x,calib))
        wkw={**kw,"steps":0}
        dw,wm=recover_linear(down,wx,wv,calib_x=wc,train_y=yt,val_y=yv,**wkw)
        warm=float(F.mse_loss(dw(wv),yv))
        layers={"gate":g,"up":u,"down":d} if err<=warm else {"gate":gw,"up":uw,"down":dw}
    return layers,{"gate":gm,"up":um,"down":dm,"strict_expert_warm_mse":warm,
                   "strict_expert_val_mse":min(warm,err),"recovered_expert_mse":err,
                   "accepted_recovery":err<=warm}


def _sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def _atomic_save(payload,path):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,tmp)
    os.replace(tmp,path)


def recover_manifest(manifest,output_dir,*,device="cpu",config=None,steps=200,
                     group=128,batch=64,eval_every=20,lr_end=1e-4,
                     solver_kwargs=None,scale_dtype=torch.float16,resume=False):
    """One artifact at a time: CPU input shards, bounded GPU working set.

    Manifest JSON: {"entries":[{"name":"layer.0.expert.0","file":"e0.pt",
    "kind":"swiglu" or "linear"}]}. Tensor-only PT shard has train_x, val_x,
    optional calib_x, and weight OR gate/up/down. Relative files resolve
    from the manifest directory. A zero-token expert is rejected, not silently
    converted using fictitious calibration. Existing outputs are never overwritten
    unless resuming exactly matching input/config; resume then skips them.
    """
    manifest=Path(manifest)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    spec=json.loads(manifest.read_text(encoding="utf-8"))
    c=config or TernaryV2Config()
    common=dict(device=device,config=c,steps=steps,group=group,batch=batch,
                eval_every=eval_every,lr_end=lr_end,solver_kwargs=solver_kwargs,
                scale_dtype=scale_dtype,seed=c.seed)
    result=[]
    names=set()
    for i,e in enumerate(spec["entries"]):
        name=e["name"]
        if not isinstance(name,str) or not name or name in names:
            raise ValueError("duplicate or empty entry name")
        names.add(name)
        src=manifest.parent/e["file"]
        kind=e.get("kind","linear")
        signature={"source_sha256":_sha(src),"name":name,"kind":kind,
                   "config":asdict(c),"steps":steps,"group":group,"batch":batch,
                   "eval_every":eval_every,"lr_end":lr_end,"solver":solver_kwargs,
                   "scale_dtype":str(scale_dtype),"device":str(device)}
        dest=out/("%05d.pt"%i)
        if dest.exists():
            if not resume:
                raise FileExistsError(dest)
            saved=torch.load(dest,map_location="cpu",weights_only=True)
            if saved["signature"]!=signature:
                raise ValueError("resume signature mismatch: "+name)
            result.append({"name":name,"file":dest.name,"metrics":saved["metrics"]})
            del saved
            continue
        data=torch.load(src,map_location="cpu",weights_only=True)
        x,v=data["train_x"],data["val_x"]
        if kind=="linear":
            layer,metrics=recover_linear(data["weight"],x,v,calib_x=data.get("calib_x"),
                                         train_y=data.get("train_y"),val_y=data.get("val_y"),**common)
            weights={"linear":layer.deployment_state()}
        elif kind=="swiglu":
            layers,metrics=recover_swiglu_expert(data["gate"],data["up"],data["down"],x,v,
                                                calib_x=data.get("calib_x"),**common)
            weights={k:v.deployment_state() for k,v in layers.items()}
        else:
            raise ValueError("unknown entry kind: "+str(kind))
        _atomic_save({"signature":signature,"weights":weights,"metrics":metrics},dest)
        result.append({"name":name,"file":dest.name,"metrics":metrics})
        del data,weights
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    summary=out/"index.json"
    tmp=summary.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result,indent=2),encoding="utf-8")
    os.replace(tmp,summary)
    return result
