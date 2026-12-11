"""Optional CUDA FP32 score kernel for strict ternary pair search.

Designed for SM75/Tesla T4: ordinary FP32 arithmetic, warp shuffle reduction,
no Tensor Core or newer-architecture instructions. CuPy/NVRTC is imported
only when the fused backend is explicitly selected. PyTorch owns all tensor
memory; CuPy launches on the current PyTorch stream. No silent fallback.
"""
from __future__ import annotations

from functools import lru_cache
import torch


_SOURCE = r"""
// NVRTC must compile on minimal CUDA containers without host C headers.
// Torch int64 tensors use signed eight-byte elements on every supported host.
typedef long long index64_t;
static_assert(sizeof(index64_t) == 8, "expected 64-bit index ABI");

__device__ __forceinline__ void offer(float value, int key, float &best, int &id) {
    if (value < best || (value == best && key < id)) { best = value; id = key; }
}

__device__ __forceinline__ void warp_min(float &best, int &id) {
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        float v = __shfl_down_sync(0xffffffffu, best, step);
        int k = __shfl_down_sync(0xffffffffu, id, step);
        offer(v, k, best, id);
    }
}

__device__ __forceinline__ void alternatives(float t, float s, float &d0, float &d1) {
    d0 = ((t == -1.f ? 0.f : -1.f) - t) * s;
    d1 = ((t ==  1.f ? 0.f :  1.f) - t) * s;
}

__device__ __forceinline__ float single(float g, float h, float d) {
    return (2.f*g)*d + h*d*d;
}

extern "C" __global__ void score_blocks(
    const float* __restrict__ t, const float* __restrict__ s,
    const float* __restrict__ g, const float* __restrict__ diag,
    const index64_t* __restrict__ ii, const index64_t* __restrict__ jj,
    const float* __restrict__ hij, const unsigned char* __restrict__ frozen,
    float* __restrict__ scores, int* __restrict__ keys,
    int R, int n, int E, int B, int mask_on)
{
    // 128 threads/block, four independent coordinate/edge items per thread.
    // Each warp reduces (cost,key); the first warp reduces the four warp minima.
    const int row=blockIdx.y, b=blockIdx.x;
    const int lane=threadIdx.x & 31, warp=threadIdx.x >> 5;
    const int base=row*n;
    float best=0.f; int key=-1;
    #pragma unroll
    for(int k=0;k<4;++k) {
        int item=b*(blockDim.x*4)+threadIdx.x+k*blockDim.x;
        if(item<n) {
            const int p=item;
            if(!mask_on || !frozen[base+p]) {
                float a,b;
                alternatives(t[base+p],s[base+p],a,b);
                offer(single(g[base+p],diag[p],a),2*p,best,key);
                offer(single(g[base+p],diag[p],b),2*p+1,best,key);
            }
        } else if(item<n+E) {
            const int e=item-n, p=(int)ii[e], q=(int)jj[e];
            if(!mask_on || (!frozen[base+p] && !frozen[base+q])) {
                float a,b,c,d;
                alternatives(t[base+p],s[base+p],a,b);
                alternatives(t[base+q],s[base+q],c,d);
                const float p0=single(g[base+p],diag[p],a);
                const float p1=single(g[base+p],diag[p],b);
                const float q0=single(g[base+q],diag[q],c);
                const float q1=single(g[base+q],diag[q],d);
                const float h=2.f*hij[e];
                const int id=2*n+4*e;
                offer(p0+q0+h*a*c,id,best,key);
                offer(p0+q1+h*a*d,id+1,best,key);
                offer(p1+q0+h*b*c,id+2,best,key);
                offer(p1+q1+h*b*d,id+3,best,key);
            }
        }
    }
    warp_min(best,key);
    __shared__ float vshared[4]; __shared__ int kshared[4];
    if(lane==0){vshared[warp]=best;kshared[warp]=key;}
    __syncthreads();
    if(warp==0){
        best=lane<4?vshared[lane]:0.f;
        key=lane<4?kshared[lane]:-1;
        warp_min(best,key);
        if(lane==0){scores[row*B+b]=best;keys[row*B+b]=key;}
    }
}

extern "C" __global__ void reduce_rows(
    const float* __restrict__ t, const float* __restrict__ s,
    const index64_t* __restrict__ ii, const index64_t* __restrict__ jj,
    const float* __restrict__ scores, const int* __restrict__ keys,
    index64_t* __restrict__ pp, index64_t* __restrict__ qq,
    float* __restrict__ dp, float* __restrict__ dq, float* __restrict__ cost,
    int R, int n, int B)
{
    const int row=blockIdx.x, lane=threadIdx.x;
    float best=0.f; int key=-1;
    for(int b=lane;b<B;b+=32) offer(scores[row*B+b],keys[row*B+b],best,key);
    warp_min(best,key);
    if(lane==0){
        int p=0,q=0; float a=0.f,b=0.f;
        if(key>=0 && key<2*n){
            p=q=key/2;
            float u,v;alternatives(t[row*n+p],s[row*n+p],u,v);
            a=(key&1)?v:u;
        } else if(key>=2*n){
            int e=(key-2*n)/4, c=(key-2*n)%4;
            p=(int)ii[e];q=(int)jj[e];
            float u,v,x,y;
            alternatives(t[row*n+p],s[row*n+p],u,v);
            alternatives(t[row*n+q],s[row*n+q],x,y);
            a=c>=2?v:u;b=(c&1)?y:x;
        }
        pp[row]=p;qq[row]=q;dp[row]=a;dq[row]=b;cost[row]=best;
    }
}
"""


@lru_cache(maxsize=None)
def _kernels(device_index):
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("cuda_fused requires a CUDA-compatible CuPy install") from exc
    with cp.cuda.Device(device_index):
        # Disable contraction to match the FP32 reference arithmetic closely.
        mod=cp.RawModule(code=_SOURCE,options=("--std=c++11","--fmad=false"))
        return cp,mod.get_function("score_blocks"),mod.get_function("reduce_rows")


@torch.no_grad()
def fused_select_moves(t,s,g,pg,*,frozen=None):
    if t.device.type!="cuda" or t.dtype!=torch.float32:
        raise ValueError("cuda_fused requires CUDA FP32")
    R,n=t.shape
    if R<1 or R>65535 or n<2 or 2*n+4*len(pg.i)>=2**31 or R*n>=2**31:
        raise ValueError("unsupported CUDA score geometry")
    for v in (s,g,pg.diag,pg.hij):
        if v.device!=t.device or v.dtype!=torch.float32:
            raise ValueError("score operands must be FP32 on one CUDA device")
    if pg.i.dtype!=torch.int64 or pg.j.dtype!=torch.int64 or pg.i.device!=t.device or pg.j.device!=t.device:
        raise ValueError("edge indices must be int64 on same device")
    if s.shape!=t.shape or g.shape!=t.shape or pg.diag.shape!=(n,) or pg.j.shape!=pg.i.shape or pg.hij.shape!=pg.i.shape:
        raise ValueError("invalid CUDA score operand shapes")
    mask_on=frozen is not None
    if mask_on and (frozen.shape!=t.shape or frozen.device!=t.device or frozen.dtype!=torch.bool):
        raise ValueError("invalid frozen mask")
    dev=t.device; idx=dev.index if dev.index is not None else torch.cuda.current_device()
    cp,score,reduce=_kernels(idx)
    import numpy as np
    t,s,g=t.contiguous(),s.contiguous(),g.contiguous()
    mask=frozen.contiguous() if mask_on else t
    B=(n+len(pg.i)+511)//512
    scores=torch.empty((R,B),dtype=torch.float32,device=dev)
    keys=torch.empty((R,B),dtype=torch.int32,device=dev)
    p=torch.empty(R,dtype=torch.long,device=dev);q=torch.empty_like(p)
    dp=torch.empty(R,dtype=torch.float32,device=dev);dq=torch.empty_like(dp);best=torch.empty_like(dp)
    with cp.cuda.Device(idx), cp.cuda.ExternalStream(torch.cuda.current_stream(dev).cuda_stream):
        # DLPack aliases existing PyTorch allocations; all launches are ordered
        # on the same stream. Keep tensor owners alive through both launches.
        tv,sv,gv,hv,iv,jv,ev,mv,cv,kv,pv,qv,av,bv,ov=[
            cp.from_dlpack(v) for v in (t,s,g,pg.diag,pg.i,pg.j,pg.hij,mask,
                                       scores,keys,p,q,dp,dq,best)]
        scalar=np.int32
        score((B,R),(128,),(tv,sv,gv,hv,iv,jv,ev,mv,cv,kv,
                            scalar(R),scalar(n),scalar(len(pg.i)),scalar(B),scalar(mask_on)))
        reduce((R,),(32,),(tv,sv,iv,jv,cv,kv,pv,qv,av,bv,ov,
                           scalar(R),scalar(n),scalar(B)))
    return p,q,dp,dq,best
