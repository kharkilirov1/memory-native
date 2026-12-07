"""CLI for bounded layer/expert recovery. No model downloads."""
import argparse
import json
import torch
from memory_native.ternary_v2 import TernaryV2Config
from memory_native.ternary_v2_recovery import recover_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest")
    p.add_argument("output")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps",type=int,default=200)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--group",type=int,default=128)
    p.add_argument("--tile-rows",type=int,default=128)
    p.add_argument("--lr",type=float,default=0.002)
    p.add_argument("--lr-end",type=float,default=0.0001)
    p.add_argument("--momentum",type=float,default=0.9)
    p.add_argument("--momentum-dtype",choices=["none","fp32","bf16","int4"],default="int4")
    p.add_argument("--residual-dtype",choices=["int8","fp32"],default="int8")
    p.add_argument("--rms-scope",choices=["row","group"],default="row")
    p.add_argument("--curvature-gate",action="store_true")
    p.add_argument("--salient",type=float,default=0.)
    p.add_argument("--scale-dtype",choices=["fp16","bf16","fp32"],default="fp16")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    cfg=TernaryV2Config(lr=a.lr,momentum=a.momentum,momentum_dtype=a.momentum_dtype,
        residual_dtype=a.residual_dtype,rms_scope=a.rms_scope,curvature_gate=a.curvature_gate,
        tile_rows=a.tile_rows,seed=a.seed)
    results=recover_manifest(a.manifest,a.output,device=a.device,config=cfg,
        steps=a.steps,group=a.group,batch=a.batch,lr_end=a.lr_end,
        solver_kwargs={"salient_first":a.salient},scale_dtype={"fp16":torch.float16,
        "bf16":torch.bfloat16,"fp32":torch.float32}[a.scale_dtype],resume=a.resume)
    print(json.dumps({"entries":len(results),"index":a.output+"/index.json"}))


if __name__=="__main__":
    main()
