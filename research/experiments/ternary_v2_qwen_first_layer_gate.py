"""Real BF16 Qwen2.5 first-layer K/V PTQ, using verified byte ranges.

A local-projection test, not an end-to-end language-model benchmark. Requires
the first 7 complete 8 MiB parts of the pinned safetensors file, plus tiny
ranges fetched for the original RMSNorm and projection tensors. The token
cohort is explicitly restricted to IDs < 32768 and deduplicated across
calibration/search/selection/test. This is not corpus-wide perplexity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time
import numpy as np
import requests
import torch
from memory_native.donor.ptq import solve_group_state
from memory_native.ternary_v2 import TernaryV2Config, from_solver_state
from memory_native.ternary_v2_recovery import gram
from ternary_v2_qwen_real_gate import improve, local_mse, proc_peak, atomic_result, DOMAINS

REV="060db6499f32faf8b98477b0a26969ef7d8b9987"
URL=f"https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/{REV}/model.safetensors"
SIZE=988097824
CHUNK=8*1024*1024
LIMIT=32768

def read_range(parts,start,end):
    """Read from completed local parts; otherwise request an exact small range."""
    if not 0<=start<end<=SIZE:raise ValueError("invalid requested interval")
    starts=list(range(start//CHUNK*CHUNK,(end-1)//CHUNK*CHUNK+1,CHUNK))
    if all((parts/f"{a:010d}.part").exists() and
           (parts/f"{a:010d}.part").stat().st_size==min(CHUNK,SIZE-a) for a in starts):
        data=bytearray()
        for a in starts:
            with (parts/f"{a:010d}.part").open("rb") as f:
                lo=max(start,a)-a;hi=min(end,a+CHUNK)-a
                f.seek(lo);data.extend(f.read(hi-lo))
        if len(data)!=end-start:raise IOError("short local range")
        return bytes(data)
    if end-start>4*1024*1024:raise RuntimeError("required local embedding parts not ready")
    for k in range(3):
        try:
            with requests.get(URL,headers={"Range":f"bytes={start}-{end-1}"},timeout=(15,30)) as response:
                if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{SIZE}":
                    raise IOError("server did not return exact byte range")
                if len(response.content)!=end-start:raise IOError("short HTTP range")
                return response.content
        except Exception:
            if k==2:raise
            time.sleep(k+1)

def load_header(parts):
    n=struct.unpack("<Q",read_range(parts,0,8))[0]
    if not 0<n<1024*1024:raise ValueError("unexpected safetensors header")
    return json.loads(read_range(parts,8,8+n)),8+n

def tensor(parts,h,base,name,rows=None):
    t=h[name];shape=list(t["shape"])
    assert t["dtype"]=="BF16"
    start,end=(base+a for a in t["data_offsets"])
    if rows is not None:
        assert 0<rows<=shape[0]
        shape[0]=rows;end=start+2*math.prod(shape)
    raw=read_range(parts,start,end)
    return torch.from_numpy(np.frombuffer(raw,dtype="<u2").copy()).view(torch.bfloat16).reshape(shape).float(),hashlib.sha256(raw).hexdigest()

def tokens(corpus,per_domain):
    used=set();result={};meta=[]
    for stage,split,offset in (("calib","train",0),("search","train",50000),("select","train",100000),("test","val",0)):
        ids=[]
        for di,domain in enumerate(DOMAINS):
            a=np.memmap(corpus/f"{split}_{domain}.bin",mode="r",dtype="<u4")
            v=np.unique(a[offset:offset+40000])
            v=np.asarray([i for i in v if int(i)<LIMIT and int(i) not in used],dtype=np.int64)
            g=np.random.default_rng(8101+di+11*len(result))
            if len(v)<per_domain:raise ValueError(f"too few eligible IDs: {stage}/{domain}")
            picked=g.choice(v,size=per_domain,replace=False)
            used.update(map(int,picked));ids.extend(map(int,picked))
            meta.append({"stage":stage,"domain":domain,"source":f"{split}_{domain}.bin",
               "offset":offset,"scan_tokens":40000,"eligible_ids":len(v),"count":len(picked),
               "id_sha256":hashlib.sha256(picked.astype("<u4").tobytes()).hexdigest()})
        result[stage]=torch.tensor(ids,dtype=torch.long)
    assert len(used)==sum(map(len,result.values()))
    return result,meta

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parts",required=True);p.add_argument("--config",required=True)
    p.add_argument("--corpus",required=True);p.add_argument("--output",required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--per-domain",type=int,default=128)
    p.add_argument("--rounds",type=int,default=6);p.add_argument("--neighbors",type=int,default=8)
    p.add_argument("--group",type=int,default=128)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    start=time.perf_counter();parts=Path(a.parts)
    h,base=load_header(parts)
    config=json.loads(Path(a.config).read_text(encoding="utf8"))
    eps=config["rms_norm_eps"]
    ids,meta=tokens(Path(a.corpus),a.per_domain)
    emb,esh=tensor(parts,h,base,"model.embed_tokens.weight",LIMIT)
    norm,nsh=tensor(parts,h,base,"model.layers.0.input_layernorm.weight")
    # Qwen2's first attention projection input: token embedding then RMSNorm.
    x={}
    for key,i in ids.items():
        xx=emb[i];x[key]=xx*torch.rsqrt(xx.square().mean(dim=-1,keepdim=True)+eps)*norm
    del emb
    result={"status":"running","scope":"real_first_layer_local_projection_only","revision":REV,
      "args":vars(a),"torch":torch.__version__,"embedding_prefix_sha256":esh,
      "rmsnorm_sha256":nsh,"token_limit":LIMIT,"windows":meta,"matrix_results":[]}
    atomic_result(out,result)
    print("authentic first-layer activations "+str({k:tuple(v.shape) for k,v in x.items()}),flush=True)
    for name in ("k_proj","v_proj"):
        key=f"model.layers.0.self_attn.{name}"
        w,wsha=tensor(parts,h,base,key+".weight")
        bias,bsha=tensor(parts,h,base,key+".bias")
        print("solving "+key+" "+str(tuple(w.shape)),flush=True)
        t0=time.perf_counter()
        state,_=solve_group_state(w,gram(x["calib"]),group=a.group,C=11,
           refine_iters=4,scale_refit="align",grid="sym",salient_first=0.,in_sweep_refit=False)
        warm=from_solver_state(state,group=a.group,config=TernaryV2Config(momentum_dtype="none"),
           scale_dtype=torch.float32,bias=bias).export()
        solve_sec=time.perf_counter()-t0
        sparse,info=improve(w,x["search"],x["select"],warm,a.neighbors,a.rounds,16)
        m0=local_mse(w,warm,x["test"]);m1=local_mse(w,sparse,x["test"])
        y=x["test"]@w.T+bias
        energy=float(y.double().square().mean())
        rec={"path":key,"shape":list(w.shape),"bf16_weight_sha256":wsha,"bf16_bias_sha256":bsha,
             "warm_test_mse":m0,"sparse_test_mse":m1,"test_ratio":m1/m0,
             "teacher_output_energy":energy,"warm_nmse":m0/energy,"sparse_nmse":m1/energy,
             "deployment_bytes":warm.deployment_bytes(),"weight_parameters":w.numel(),
             "warm_seconds":solve_sec,**info}
        result["matrix_results"].append(rec);atomic_result(out,result);print(json.dumps(rec),flush=True)
    result.update(status="complete",elapsed_seconds=time.perf_counter()-start,process_peak_working_set_bytes=proc_peak())
    atomic_result(out,result)
    print(json.dumps({k:result[k] for k in ("status","matrix_results","elapsed_seconds","process_peak_working_set_bytes")}),flush=True)
if __name__=="__main__":main()
