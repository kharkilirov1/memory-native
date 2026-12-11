"""Run one matched strict V2 or QAT arm on a Hugging Face donor (small model first).

Teacher cache is built before converting the single resident model. No private
datasets or downloads are assumed. Supply three disjoint local text files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from memory_native.ternary_v2 import TernaryV2Config
from memory_native.ternary_v2_kd import (build_teacher_cache,configure_ternary_streams,
                          recover_kd,evaluate_nll,use_qat_control,use_legacy_control)
from memory_native.donor.ptq import ptq_warm_start


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--revision",default=None)
    p.add_argument("--calib",required=True)
    p.add_argument("--train",required=True)
    p.add_argument("--val",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype",choices=["fp32","fp16","bf16"],default="fp16" if torch.cuda.is_available() else "fp32")
    p.add_argument("--arm",choices=["warm","legacy","none","fp32","bf16","int4","qat"],default="int4")
    p.add_argument("--seq",type=int,default=128)
    p.add_argument("--calib-batches",type=int,default=32)
    p.add_argument("--train-batches",type=int,default=64)
    p.add_argument("--val-batches",type=int,default=16)
    p.add_argument("--steps",type=int,default=200)
    p.add_argument("--accumulate",type=int,default=1)
    p.add_argument("--eval-every",type=int,default=20)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--lr-end",type=float,default=.0001)
    p.add_argument("--group",type=int,default=128)
    p.add_argument("--salient",type=float,default=0.)
    p.add_argument("--hessian-budget-gib",type=float,default=1.)
    p.add_argument("--topk",type=int,default=64)
    p.add_argument("--temperature",type=float,default=2.)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    if a.seq<2:
        raise ValueError("sequence length must be at least 2")
    output=Path(a.output)
    output.mkdir(parents=True,exist_ok=False)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    tokenizer=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
    seen=set(); hashes={}
    def batches(path,n):
        b=Path(path).read_bytes(); digest=hashlib.sha256(b).hexdigest()
        if digest in hashes.values():
            raise ValueError("data files must be disjoint")
        hashes[path]=digest
        ids=tokenizer(b.decode("utf-8"),add_special_tokens=False,return_tensors="pt").input_ids.flatten()
        if len(ids)<n*a.seq:
            raise ValueError("too few tokens in "+path)
        out=[x.unsqueeze(0) for x in ids[:n*a.seq].split(a.seq)]
        for x in out:
            key=hashlib.sha256(x.numpy().tobytes()).hexdigest()
            if key in seen:
                raise ValueError("duplicate token sequence across experiment batches")
            seen.add(key)
        return out
    cal=batches(a.calib,a.calib_batches)
    train=batches(a.train,a.train_batches)
    val=batches(a.val,a.val_batches)
    dtype={"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[a.dtype]
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,torch_dtype=dtype).to(a.device)
    model.config.use_cache=False
    model.eval()
    donor=evaluate_nll(model,val,a.device)
    cache=build_teacher_cache(model,train,device=a.device,k=a.topk,temperature=a.temperature) if a.arm!="warm" else [None]*len(train)
    cfg=TernaryV2Config(lr=a.lr,momentum_dtype=a.arm if a.arm not in ("qat","warm","legacy") else "none",seed=a.seed)
    report=ptq_warm_start(model,[x.to(a.device) for x in cal],mode="gptq_group",
        kind="ternary_v2",group=a.group,grid="itf",scale_refit="align",refine_iters=4,
        salient_first=a.salient,in_sweep_refit=True,hessian_gpu_budget_gib=a.hessian_budget_gib,
        v2_config=cfg,v2_scale_dtype=torch.float16,v2_seed_residual=False)
    configure_ternary_streams(model,a.seed)
    if a.arm=="qat":
        use_qat_control(model)
    elif a.arm=="legacy":
        use_legacy_control(model,a.seed)
    result=recover_kd(model,train,cache,val,device=a.device,
        steps=0 if a.arm=="warm" else a.steps,lr=a.lr,lr_end=a.lr_end,
        eval_every=a.eval_every,accumulate=a.accumulate,output=output/"best.pt",qat=a.arm=="qat",legacy=a.arm=="legacy")
    best=torch.load(output/"best.pt",map_location="cpu",weights_only=True)
    deploy_bytes=sum(v.numel()*v.element_size() for state in best["layers"].values()
                     for v in state["tensors"].values())
    tail_bytes=sum(v.numel()*v.element_size() for v in best["tail"].values())
    result.update({"packed_layer_bytes":deploy_bytes,"tail_tensor_bytes":tail_bytes,
                   "artifact_file_bytes":(output/"best.pt").stat().st_size,
                   "donor_nll":donor,"model":a.model,"revision":getattr(model.config,"_commit_hash",a.revision),
                   "args":vars(a),"data_sha256":hashes,"converted":report.swapped,
                   "expert_token_counts":report.expert_token_counts,"dead_experts":report.dead_experts,
                   "rank_deficient_experts":report.rank_deficient_experts})
    (output/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    model.config.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(json.dumps({k:result[k] for k in ("donor_nll","warm_nll","best_nll","best_step")}))


if __name__=="__main__":
    main()
