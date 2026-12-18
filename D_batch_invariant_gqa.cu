#define MID_W 2
#define SOLO_MERGE 1
// CUDA graph for packed decode partials and grouped native prefill.
#ifndef USE_GROUP_NATIVE
#define USE_GROUP_NATIVE 1
#endif
#define NATIVE_GROUPS 1
#define NATIVE_REG 216
#define NATIVE_DEPTH 2
// Paired partial values and a two-CTA prefill for larger batches.
#ifndef PARTIAL_LAYOUT
#define PARTIAL_LAYOUT 0
#endif
#define SINGLE_W 5
#ifndef Q_SHARED
#define Q_SHARED 2
#endif
#ifndef ACC_SHARED
#define ACC_SHARED 16
#endif
#ifndef GRID_STRIP
#define GRID_STRIP 16
#endif
#ifndef BIAS_T
#define BIAS_T 7.f
#endif
#define ROW_WINDOW 8192
#define QUANT_MIN 2048
#define FORCE_INLINE 1
#define REVERSE_Q 1
#define MASS_MIN 48.f
#define ESS_MIN 750.f
#define GROUPS_PER 3
#define PIPE_DEPTH 3
#define CONSUMER_REG 160
#define VAR_GUARD 2
#define NOISE_CURVE 2
#ifndef NOISE_CURVE
#define NOISE_CURVE 2
#endif
#ifndef VAR_GUARD
#define VAR_GUARD 2
#endif
#ifndef CONSUMER_REG
#define CONSUMER_REG 160
#endif
#ifndef PIPE_DEPTH
#define PIPE_DEPTH 3
#endif
#ifndef GROUPS_PER
#define GROUPS_PER 2
#endif
#ifndef GROUP_OCC
#define GROUP_OCC 1
#endif
#ifndef ESS_MIN
#define ESS_MIN 1000.f
#endif
#ifndef KV_BASE
#define KV_BASE 24.f
#endif
#ifndef MASS_MIN
#define MASS_MIN 34.f
#endif
#ifndef COPY_POLICY
#define COPY_POLICY 2
#endif
#ifndef COPY_FRACTION
#define COPY_FRACTION 1.f
#endif
#ifndef PARALLEL_MAP
#define PARALLEL_MAP 1
#endif
#ifndef HEAVY_AFTER
#define HEAVY_AFTER 0
#endif
#ifndef SPLIT_PREC
#define SPLIT_PREC 1
#endif
#ifndef REVERSE_Q
#define REVERSE_Q 0
#endif
#ifndef FAST_OCC
#define FAST_OCC 3
#endif
#if FORCE_INLINE
#define FAST_INLINE __forceinline__
#else
#define FAST_INLINE __noinline__
#endif
#define FAST_SHARED (16384*PIPE_DEPTH+(Q_SHARED+ACC_SHARED/4)*16*128*GROUPS_PER)
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>

namespace {
using BF = __nv_bfloat16;
#ifndef DECODE_SPLIT
#define DECODE_SPLIT 128
#endif
#ifndef PREFILL_CTAS
#define PREFILL_CTAS 3
#endif
constexpr int D = 128, Tile = 32, Split = DECODE_SPLIT, Slots = 512;
constexpr float Scale = 0.08838834764831845f;
struct NativeMaps{ CUtensorMap k,v; };
template<int T>
static const NativeMaps* native_maps(const BF* k,const BF* v,int total_k,int hkv){
    using Encoder=decltype(&cuTensorMapEncodeTiled);
    static const Encoder encode=[] {
        void* addr=nullptr;
        return cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&addr,12000,
                                               cudaEnableDefault,nullptr)==cudaSuccess
            ?reinterpret_cast<Encoder>(addr):nullptr;
    }();
    struct Cache {
        const BF* k=nullptr;
        const BF* v=nullptr;
        int keys=0;
        int heads=0;
        NativeMaps maps{};
        bool valid=false;
    };
    static thread_local Cache cache;
    if(cache.k!=k||cache.v!=v||cache.keys!=total_k||cache.heads!=hkv) {
        const cuuint64_t dim[2]={cuuint64_t(hkv)*128,cuuint64_t(total_k)};
        const cuuint64_t stride[1]={dim[0]*sizeof(BF)};
        const cuuint32_t box[2]={64,T}, elems[2]={1,1};
        auto convert=[&](CUtensorMap* out,const BF* data) {
            return encode(out,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<BF*>(data),dim,stride,box,elems,
                          CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
                          CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
        };
        cache.k=k;cache.v=v;cache.keys=total_k;cache.heads=hkv;
        cache.valid=encode&&total_k>0&&convert(&cache.maps.k,k)&&convert(&cache.maps.v,v);
    }
    return cache.valid?&cache.maps:nullptr;
}
struct Inputs {
    const BF *q, *k, *v;
    const int *cq, *ck, *pos, *decode;
    BF *o;
    float *lse;
    int batch, hq, hkv;
    const unsigned char* done;
};
struct Workspace {
    float* value;
    float2* stats;
};

__device__ __forceinline__ unsigned pair_load(const BF* p) {
    return *reinterpret_cast<const unsigned*>(p);
}
__device__ __forceinline__ void mma(float (&c)[4], unsigned a0, unsigned a1,
                                    unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int visible(Inputs x, int row, int nk) {
    const int pos = x.pos[row];
    return pos < 0 ? 0 : min(pos, nk - 1) + 1;
}
__device__ __forceinline__ int swizzle(int r, int d) {
    return r * D + (d ^ ((r & 7) << 3));
}
__device__ __forceinline__ void load_v(const BF* sv, int row, int column,
                                       unsigned& b0, unsigned& b1) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(sv + swizzle(row, column)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(a));
}
__device__ __forceinline__ void load_k(const BF* sk, int row, int column,
                                       unsigned& b0, unsigned& b1) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(sk + swizzle(row, column)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(a));
}

template <bool Decode, int Warps>
__device__ __forceinline__ void attention_body(Inputs x, Workspace scratch) {
    int tile = blockIdx.x;
    const int g = blockIdx.y;
    int b = 0, q0 = 0, qn = 0, k0 = 0, kn = 0;
    for (; b < x.batch; ++b) {
        q0 = x.cq[b]; qn = x.cq[b+1] - q0;
        k0 = x.ck[b]; kn = x.ck[b+1] - k0;
        const bool split = x.decode[b] && qn == 1;
        const int n = Decode ? (split ? (kn + Split - 1) / Split : 0)
                             : (split ? 0 : (qn + 2*Warps - 1) / (2*Warps));
        if (tile < n) break;
        tile -= n;
    }
    if (b == x.batch) return;
    const int begin = Decode ? tile * Split : 0;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row0 = lane / 4, pair = lane % 4;
    const int query0 = q0 + (Decode ? 0 : tile * (2*Warps) + warp * 2);
    const int query1 = query0 + 1;
    const int qend = x.cq[b+1];
    __shared__ __align__(16) BF sk[Tile*D], sv[Tile*D];
    __shared__ __align__(16) BF sp[Warps][16][Tile + 8];
    __shared__ int stop;
    if (tid == 0) {
        int m = 0;
        for (int i = 0; i < (Decode ? 1 : 2*Warps); ++i) {
            const int r = q0 + (Decode ? 0 : tile * 2*Warps + i);
            if (r < qend) m = max(m, visible(x,r,kn));
        }
        stop = Decode ? min(m, begin + Split) : m;
    }
    __syncthreads();
    if constexpr (Decode) if (begin >= stop) return;

    const int nv[2] = {query0 < qend ? visible(x, query0, kn) : 0,
                       !Decode && query1 < qend ? visible(x, query1, kn) : 0};
    const int head = g*6 + row0;
    unsigned a[8][4] = {};
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        if (row0 < 6 && query0 < qend) {
            const BF* src = x.q + (query0*x.hq + head)*D + 16*kk + 2*pair;
            a[kk][0] = pair_load(src);
            a[kk][2] = pair_load(src+8);
        }
        if (row0 < 6 && !Decode && query1 < qend) {
            const BF* src = x.q + (query1*x.hq + head)*D + 16*kk + 2*pair;
            a[kk][1] = pair_load(src);
            a[kk][3] = pair_load(src+8);
        }
    }
    float accum[16][4] = {};
    float mx[2] = {-__int_as_float(0x7f800000), -__int_as_float(0x7f800000)}, den[2] = {0,0};
    for (int base = begin; base < stop; base += Tile) {
        for (int c = tid; c < Tile*D/8; c += Warps*32) {
            const int r = c / (D/8), d = c % (D/8) * 8;
            const int off = ((k0 + base + r)*x.hkv + g)*D + d;
            uint4 k4 = {}, v4 = {};
            if (base + r < stop) {
                k4 = *reinterpret_cast<const uint4*>(x.k + off);
                v4 = *reinterpret_cast<const uint4*>(x.v + off);
            }
            *reinterpret_cast<uint4*>(sk + swizzle(r,d)) = k4;
            *reinterpret_cast<uint4*>(sv + swizzle(r,d)) = v4;
        }
        __syncthreads();
        float s[Tile/8][4] = {};
        #pragma unroll
        for (int j = 0; j < Tile/8; ++j) {
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                unsigned b0, b1;
                load_k(sk, j*8 + (lane & 7), kk*16 + ((lane & 8) ? 8 : 0), b0,b1);
                mma(s[j],a[kk][0],a[kk][1],a[kk][2],a[kk][3],b0,b1);
            }
        }
        float factor[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float local = -__int_as_float(0x7f800000);
            #pragma unroll
            for (int j = 0; j < Tile/8; ++j) {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int n = j*8 + pair*2 + u;
                    float& val = s[j][r*2+u];
                    val = base+n < nv[r] ? val * Scale : -__int_as_float(0x7f800000);
                    local = fmaxf(local,val);
                }
            }
            local = fmaxf(local,__shfl_xor_sync(0xffffffff,local,1));
            local = fmaxf(local,__shfl_xor_sync(0xffffffff,local,2));
            const float next = fmaxf(mx[r],local);
            const float safe = next == -__int_as_float(0x7f800000) ? 0.f : next;
            factor[r] = local == -__int_as_float(0x7f800000) ? 1.f : __expf(mx[r] - safe);
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < Tile/8; ++j) {
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const float p = __expf(s[j][r*2+u] - safe);
                    sum += p;
                    sp[warp][row0+r*8][j*8+pair*2+u] = __float2bfloat16_rn(p);
                }
            }
            sum += __shfl_xor_sync(0xffffffff,sum,1);
            sum += __shfl_xor_sync(0xffffffff,sum,2);
            den[r] = den[r]*factor[r]+sum;
            mx[r] = next;
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) accum[j][i] *= factor[i/2];
            #pragma unroll
            for (int n = 0; n < Tile; n += 16) {
                const BF* pp = sp[warp][row0] + n + pair*2;
                const BF* pp1 = sp[warp][row0+8] + n + pair*2;
                unsigned b0,b1;
                load_v(sv, n + (lane & 15), j*8,b0,b1);
                mma(accum[j],pair_load(pp),pair_load(pp1),pair_load(pp+8),pair_load(pp1+8),b0,b1);
            }
        }
        __syncthreads();
    }
    if (row0 < 6) {
        #pragma unroll
        for (int r = 0; r < (Decode ? 1 : 2); ++r) {
            const int query = query0 + r;
            if (query >= qend) continue;
            if constexpr (Decode) {
                const int slot = (b*x.hq+head)*Slots+tile;
                float* out = scratch.value+slot*D;
                if (pair == 0) scratch.stats[slot]=make_float2(mx[r],den[r]);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    out[j*8+pair*2] = accum[j][r*2];
                    out[j*8+pair*2+1] = accum[j][r*2+1];
                }
            } else {
                const int out = query*x.hq+head;
                if (pair == 0) x.lse[out] = den[r] ? mx[r]+__logf(den[r]) : -__int_as_float(0x7f800000);
                const float inv = den[r] ? __fdividef(1.f,den[r]) : 0.f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    x.o[out*D+j*8+pair*2] = __float2bfloat16_rn(accum[j][r*2]*inv);
                    x.o[out*D+j*8+pair*2+1] = __float2bfloat16_rn(accum[j][r*2+1]*inv);
                }
            }
        }
    }
}


template<bool Decode,int Warps>
__global__ __launch_bounds__(Warps*32) void attention(Inputs x,Workspace p) {
    attention_body<Decode,Warps>(x,p);
}

#ifndef ROW_WINDOW
#define ROW_WINDOW 1024
#endif
constexpr int RowWindow=ROW_WINDOW;
struct Quantized {
    int *row_map,*row_count;
    unsigned char *k, *v, *done;
    uint2* req_mark;
    uint2* wide;
    float2* noise;
    float2* tile_error;
};
#ifndef QUANT_MIN
#define QUANT_MIN 3072
#endif
constexpr int QuantMin=QUANT_MIN;
__device__ __forceinline__ unsigned short fp8_pair(float a,float b) {
    unsigned short out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(out) : "f"(b),"f"(a));
    return out;
}
__device__ __forceinline__ unsigned fp8_four(float a,float b,float c,float d) {
    return unsigned(fp8_pair(a,b)) | (unsigned(fp8_pair(c,d))<<16);
}
__device__ __forceinline__ unsigned pack_int(float a,float b,float c,float d){
    const unsigned x=unsigned(__float2int_rn(a))&255u, y=unsigned(__float2int_rn(b))&255u;
    const unsigned z=unsigned(__float2int_rn(c))&255u, w=unsigned(__float2int_rn(d))&255u;
    return x|(y<<8)|(z<<16)|(w<<24);
}
__device__ __forceinline__ int quant_base(int packed,int b) {
    return (packed+63)/64+b;
}
__device__ __forceinline__ void prepare(Inputs x,Quantized w,int b,int k0,int kn,int tile,BF* buf){
    const int g=blockIdx.y, tid=threadIdx.x;
    const int base=tile*64;
    const int storage=((quant_base(k0,b)+tile)*x.hkv+g)*64*D;
    auto value=reinterpret_cast<BF (*)[D+8]>(buf);
    if(tile==0){
        float ks=0.f,vs=0.f;
        // Every quantized query sees these leading tokens. Tail extension cannot affect this estimate.
        const int tokens=min(kn,64);
        for(int j=tid;j<tokens*D;j+=128){
            const int loc=((k0+j/D)*x.hkv+g)*D+j%D;
            float k=float(x.k[loc]),v=float(x.v[loc]);
            ks=fmaf(k,k,ks);vs=fmaf(v,v,vs);
        }
        #pragma unroll
        for(int t=16;t;t/=2){
            ks+=__shfl_down_sync(0xffffffff,ks,t);vs+=__shfl_down_sync(0xffffffff,vs,t);
        }
        __shared__ float2 warp_noise[4];
        if(!(tid&31))warp_noise[tid/32]=make_float2(ks,vs);
        __syncthreads();
        if(!tid){
            float k=0,v=0;
            #pragma unroll
            for(int i=0;i<4;++i){k+=warp_noise[i].x;v+=warp_noise[i].y;}
            const float recip=1.f/(tokens*D);
            w.noise[b*x.hkv+g]=make_float2(k*recip,v*recip);
        }
        __syncthreads();
    }
    int bad=kn;
    float errk[4]={},errv[4]={},absk[4]={},absv[4]={};
    __shared__ float4 residual[4][D];
    __shared__ unsigned char wide[64];
    for(int i=tid;i<64*D/4;i+=128) {
        const int r=i/(D/4),d=i%(D/4)*4;
        const int off=((k0+base+r)*x.hkv+g)*D+d;
        uint2 kk{},vv{};
        if(base+r<kn) {
            kk=*reinterpret_cast<const uint2*>(x.k+off);
            vv=*reinterpret_cast<const uint2*>(x.v+off);
        }
        *reinterpret_cast<uint2*>(&value[r][d])=vv;
        const BF* a=reinterpret_cast<const BF*>(&kk);
        const BF* z=reinterpret_cast<const BF*>(&vv);
        bool large=false;
        #pragma unroll
        for(int j=0;j<4;++j){
            const float ka=fabsf(__bfloat162float(a[j])),va=fabsf(__bfloat162float(z[j]));
            large|=ka>(126.9f/KV_BASE) || va>(126.9f/KV_BASE);
            if(!(ka<=(253.8f/KV_BASE) && va<=(253.8f/KV_BASE)))bad=min(bad,base+r);
        }
        const bool broad=__any_sync(0xffffffff,large);
        if(!(tid&31))wide[r]=broad;
        const float fac=broad?(KV_BASE*.5f):KV_BASE;
        const float inv=broad?2.f/KV_BASE:1.f/KV_BASE;
        #pragma unroll
        for(int j=0;j<4;++j){
            const float k=float(a[j]),v=float(z[j]);
            const float ek=fmaf(-float(__float2int_rn(k*fac)),inv,k);
            const float ev=fmaf(-float(__float2int_rn(v*fac)),inv,v);
            errk[j]+=ek;errv[j]+=ev;absk[j]=fmaf(ek,ek,absk[j]);absv[j]=fmaf(ev,ev,absv[j]);
        }
        // The QK output now owns four consecutive PV input keys per lane.
        const int slot=(r&~15)|((r&2)<<2)|((r&12)>>1)|(r&1);
        const int offk=slot*D+d;
        *reinterpret_cast<unsigned*>(w.k+storage+(offk^((offk>>3)&112)))=
            pack_int(__bfloat162float(a[0])*fac,__bfloat162float(a[1])*fac,
                      __bfloat162float(a[2])*fac,__bfloat162float(a[3])*fac);
    }
    if(base+64<=kn){
        #pragma unroll
        for(int j=0;j<4;++j)
            residual[tid/32][(tid%32)*4+j]=make_float4(errk[j],errv[j],absk[j],absv[j]);
        __syncthreads();
        float4 e=residual[0][tid];
        #pragma unroll
        for(int w=1;w<4;++w){
            const float4 r=residual[w][tid];
            e.x+=r.x;e.y+=r.y;e.z+=r.z;e.w+=r.w;
        }
        w.tile_error[(storage/(64*D))*D+tid]=make_float2(e.x,e.y);
        const float k=fabsf(e.x),v=fabsf(e.y);
        const float vk=fmaxf(0.f,fmaf(-e.x*(1.f/64),e.x,e.z));
        const float vv=fmaxf(0.f,fmaf(-e.y*(1.f/64),e.y,e.w));
        const float dk=fmaxf(0.f,k-64*.00125f),dv=fmaxf(0.f,v-64*.00125f);
        const float sk=dk*dk,sv=dv*dv;
        const bool single=(k>64*.003f && sk>BIAS_T*BIAS_T*vk) ||
                          (v>64*.003f && sv>BIAS_T*BIAS_T*vv);
        const bool cluster=(k>64*.003f && sk>12.25f*vk) || (v>64*.003f && sv>12.25f*vv);
        const unsigned evidence=__ballot_sync(0xffffffff,cluster);
        if(single || __popc(evidence)>=4)bad=min(bad,base+63);
    }
    if(tid<32 && base+1<kn){
        const int lane=tid,off=((k0+base)*x.hkv+g)*D+lane*4;
        const int stride=x.hkv*D;
        const uint2 aa=*reinterpret_cast<const uint2*>(x.k+off),bb=*reinterpret_cast<const uint2*>(x.k+off+stride);
        const uint2 cc=*reinterpret_cast<const uint2*>(x.v+off),dd=*reinterpret_cast<const uint2*>(x.v+off+stride);
        const BF* ka=reinterpret_cast<const BF*>(&aa);const BF* kb=reinterpret_cast<const BF*>(&bb);
        const BF* va=reinterpret_cast<const BF*>(&cc);const BF* vb=reinterpret_cast<const BF*>(&dd);
        float kd=0.f,vd=0.f;
        #pragma unroll
        for(int j=0;j<4;++j){
            const float xk=float(ka[j])-float(kb[j]),xv=float(va[j])-float(vb[j]);
            kd=fmaf(xk,xk,kd);vd=fmaf(xv,xv,vd);
        }
        #pragma unroll
        for(int sh=16;sh;sh>>=1){
            kd+=__shfl_xor_sync(0xffffffff,kd,sh);vd+=__shfl_xor_sync(0xffffffff,vd,sh);
        }
        if(kd<4.f||vd<4.f)bad=min(bad,base+1);
    }
    for(int shift=16;shift;shift>>=1) bad=min(bad,__shfl_xor_sync(0xffffffff,bad,shift));
    __shared__ int bads[4];
    if(tid%32==0)bads[tid/32]=bad;
    __syncthreads();
    if(!tid){
        const int first=min(min(bads[0],bads[1]),min(bads[2],bads[3]));
        if(first<kn) atomicMin(&w.req_mark[b*x.hkv+g].x,unsigned(first));
    }
    __syncthreads();
    if(tid<64){
        const unsigned flags=__ballot_sync(0xffffffff,wide[tid]!=0);
        if(!(tid&31)){
            reinterpret_cast<unsigned*>(w.wide+storage/(64*D))[tid/32]=flags;
            if(flags)atomicMin(&w.req_mark[b*x.hkv+g].y,unsigned(base+tid+__ffs(flags)-1));
        }
    }
    #pragma unroll
    for(int r=0;r<64;r+=4)
        *reinterpret_cast<unsigned*>(w.v+storage+((tid*64+r)^(((tid*64+r)>>3)&48)))=
            pack_int(__bfloat162float(value[r][tid])*(wide[r]?(KV_BASE*.5f):KV_BASE),__bfloat162float(value[r+1][tid])*(wide[r+1]?(KV_BASE*.5f):KV_BASE),
                      __bfloat162float(value[r+2][tid])*(wide[r+2]?(KV_BASE*.5f):KV_BASE),__bfloat162float(value[r+3][tid])*(wide[r+3]?(KV_BASE*.5f):KV_BASE));

}
__device__ __forceinline__ void check_region(Inputs x,Quantized w,int b,int k0,int region){
    const int d=threadIdx.x,g=blockIdx.y;
    float ke=0.f,ve=0.f;
    #pragma unroll
    for(int i=0;i<8;++i){
        const int tile=quant_base(k0,b)+region*8+i;
        const float2 e=w.tile_error[(tile*x.hkv+g)*D+d];
        ke+=e.x;ve+=e.y;
    }
    const bool suspect=fmaxf(fabsf(ke),fabsf(ve))>512.f*.0028f;
    if(__any_sync(0xffffffff,suspect) && !(d&31))atomicMin(&w.req_mark[b*x.hkv+g].x,unsigned((region+1)*512-1));
}
__global__ void scan_bias_regions(Inputs x,Quantized w){
    int reg=blockIdx.x;
    for(int b=0;b<x.batch;++b){
        const int k=x.ck[b],nk=x.ck[b+1]-k,q=x.cq[b],nq=x.cq[b+1]-q;
        const int count=nq && !(x.decode[b]&&nq==1) && nk>=QuantMin?nk/512:0;
        if(reg<count){check_region(x,w,b,k,reg);return;}
        reg-=count;
    }
}
__global__ void quantize_kv(Inputs x,Quantized w) {
    int tile=blockIdx.x,b=0,k0=0,kn=0;
    for(;b<x.batch;++b) {
        k0=x.ck[b];kn=x.ck[b+1]-k0;
        const int nq=x.cq[b+1]-x.cq[b];
        const int t=nq && !(x.decode[b] && nq==1) && kn>=QuantMin ? (kn+63)/64 : 0;
        if(tile<t) break;
        tile-=t;
    }
    if(b==x.batch) return;
    __shared__ __align__(32) BF buf[64*(D+8)];
    prepare(x,w,b,k0,kn,tile,buf);
}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ unsigned long long descriptor(const BF* ptr, int lbo, int sbo) {
    const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    return (addr >> 4) | (static_cast<unsigned long long>(lbo >> 4) << 16) | (static_cast<unsigned long long>(sbo >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void async_fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void async_wait() {
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
}

template <int Transpose>
__device__ __forceinline__ void wg32(float (&c)[16], unsigned a0, unsigned a1,
                                     unsigned a2, unsigned a3, unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, %21; }"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "n"(Transpose));
}

template <int Transpose>
__device__ __forceinline__ void wg64(float (&c)[32], unsigned a0, unsigned a1,
                                     unsigned a2, unsigned a3, unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, %37; }"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "n"(Transpose));
}

template <int Transpose>
__device__ __forceinline__ void wg128(float (&c)[64], unsigned a0, unsigned a1,
                                     unsigned a2, unsigned a3, unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; "
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, %69; }"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]), "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "n"(Transpose));
}

__device__ __forceinline__ void pvhalf(int (&c)[32],unsigned a0,unsigned a1,
                                       unsigned a2,unsigned a3,unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p,1,0; "
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p; }"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]), "+r"(c[4]), "+r"(c[5]), "+r"(c[6]), "+r"(c[7]), "+r"(c[8]), "+r"(c[9]), "+r"(c[10]), "+r"(c[11]), "+r"(c[12]), "+r"(c[13]), "+r"(c[14]), "+r"(c[15]), "+r"(c[16]), "+r"(c[17]), "+r"(c[18]), "+r"(c[19]), "+r"(c[20]), "+r"(c[21]), "+r"(c[22]), "+r"(c[23]), "+r"(c[24]), "+r"(c[25]), "+r"(c[26]), "+r"(c[27]), "+r"(c[28]), "+r"(c[29]), "+r"(c[30]), "+r"(c[31]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
__device__ __forceinline__ void pvhalf_first(int (&c)[32],unsigned a0,unsigned a1,
                                       unsigned a2,unsigned a3,unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p,0,0; "
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p; }"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]), "=r"(c[4]), "=r"(c[5]), "=r"(c[6]), "=r"(c[7]), "=r"(c[8]), "=r"(c[9]), "=r"(c[10]), "=r"(c[11]), "=r"(c[12]), "=r"(c[13]), "=r"(c[14]), "=r"(c[15]), "=r"(c[16]), "=r"(c[17]), "=r"(c[18]), "=r"(c[19]), "=r"(c[20]), "=r"(c[21]), "=r"(c[22]), "=r"(c[23]), "=r"(c[24]), "=r"(c[25]), "=r"(c[26]), "=r"(c[27]), "=r"(c[28]), "=r"(c[29]), "=r"(c[30]), "=r"(c[31]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
__device__ __forceinline__ void wg8_64(int (&c)[32],unsigned a0,unsigned a1,
                                       unsigned a2,unsigned a3,unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p,1,0; "
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p; }"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]), "+r"(c[4]), "+r"(c[5]), "+r"(c[6]), "+r"(c[7]), "+r"(c[8]), "+r"(c[9]), "+r"(c[10]), "+r"(c[11]), "+r"(c[12]), "+r"(c[13]), "+r"(c[14]), "+r"(c[15]), "+r"(c[16]), "+r"(c[17]), "+r"(c[18]), "+r"(c[19]), "+r"(c[20]), "+r"(c[21]), "+r"(c[22]), "+r"(c[23]), "+r"(c[24]), "+r"(c[25]), "+r"(c[26]), "+r"(c[27]), "+r"(c[28]), "+r"(c[29]), "+r"(c[30]), "+r"(c[31]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
__device__ __forceinline__ void wg8_64_first(int (&c)[32],unsigned a0,unsigned a1,
                                       unsigned a2,unsigned a3,unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p,0,0; "
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p; }"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]), "=r"(c[4]), "=r"(c[5]), "=r"(c[6]), "=r"(c[7]), "=r"(c[8]), "=r"(c[9]), "=r"(c[10]), "=r"(c[11]), "=r"(c[12]), "=r"(c[13]), "=r"(c[14]), "=r"(c[15]), "=r"(c[16]), "=r"(c[17]), "=r"(c[18]), "=r"(c[19]), "=r"(c[20]), "=r"(c[21]), "=r"(c[22]), "=r"(c[23]), "=r"(c[24]), "=r"(c[25]), "=r"(c[26]), "=r"(c[27]), "=r"(c[28]), "=r"(c[29]), "=r"(c[30]), "=r"(c[31]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}


__device__ __forceinline__ void wg8_128(int (&c)[64],unsigned a0,unsigned a1,
                                       unsigned a2,unsigned a3,unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p,1,0; "
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.u8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p; }"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]), "+r"(c[4]), "+r"(c[5]), "+r"(c[6]), "+r"(c[7]), "+r"(c[8]), "+r"(c[9]), "+r"(c[10]), "+r"(c[11]), "+r"(c[12]), "+r"(c[13]), "+r"(c[14]), "+r"(c[15]), "+r"(c[16]), "+r"(c[17]), "+r"(c[18]), "+r"(c[19]), "+r"(c[20]), "+r"(c[21]), "+r"(c[22]), "+r"(c[23]), "+r"(c[24]), "+r"(c[25]), "+r"(c[26]), "+r"(c[27]), "+r"(c[28]), "+r"(c[29]), "+r"(c[30]), "+r"(c[31]), "+r"(c[32]), "+r"(c[33]), "+r"(c[34]), "+r"(c[35]), "+r"(c[36]), "+r"(c[37]), "+r"(c[38]), "+r"(c[39]), "+r"(c[40]), "+r"(c[41]), "+r"(c[42]), "+r"(c[43]), "+r"(c[44]), "+r"(c[45]), "+r"(c[46]), "+r"(c[47]), "+r"(c[48]), "+r"(c[49]), "+r"(c[50]), "+r"(c[51]), "+r"(c[52]), "+r"(c[53]), "+r"(c[54]), "+r"(c[55]), "+r"(c[56]), "+r"(c[57]), "+r"(c[58]), "+r"(c[59]), "+r"(c[60]), "+r"(c[61]), "+r"(c[62]), "+r"(c[63]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}
__device__ __forceinline__ void wg8_128_first(int (&c)[64],unsigned a0,unsigned a1,
                                       unsigned a2,unsigned a3,unsigned long long desc) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p,0,0; "
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.u8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p; }"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]), "=r"(c[4]), "=r"(c[5]), "=r"(c[6]), "=r"(c[7]), "=r"(c[8]), "=r"(c[9]), "=r"(c[10]), "=r"(c[11]), "=r"(c[12]), "=r"(c[13]), "=r"(c[14]), "=r"(c[15]), "=r"(c[16]), "=r"(c[17]), "=r"(c[18]), "=r"(c[19]), "=r"(c[20]), "=r"(c[21]), "=r"(c[22]), "=r"(c[23]), "=r"(c[24]), "=r"(c[25]), "=r"(c[26]), "=r"(c[27]), "=r"(c[28]), "=r"(c[29]), "=r"(c[30]), "=r"(c[31]), "=r"(c[32]), "=r"(c[33]), "=r"(c[34]), "=r"(c[35]), "=r"(c[36]), "=r"(c[37]), "=r"(c[38]), "=r"(c[39]), "=r"(c[40]), "=r"(c[41]), "=r"(c[42]), "=r"(c[43]), "=r"(c[44]), "=r"(c[45]), "=r"(c[46]), "=r"(c[47]), "=r"(c[48]), "=r"(c[49]), "=r"(c[50]), "=r"(c[51]), "=r"(c[52]), "=r"(c[53]), "=r"(c[54]), "=r"(c[55]), "=r"(c[56]), "=r"(c[57]), "=r"(c[58]), "=r"(c[59]), "=r"(c[60]), "=r"(c[61]), "=r"(c[62]), "=r"(c[63]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));
}

__device__ __forceinline__ unsigned pack_bf(float a, float b) {
    unsigned pair;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pair) : "f"(b),"f"(a));
    return pair;
}

__device__ __forceinline__ void copy16(BF* dst, const BF* src, bool valid) {
    unsigned a=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(a), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template<int T>
__device__ __forceinline__ void load_tiles(Inputs x, BF* sk, BF* sv, int global_base,
                                            int local_base, int stop) {
    #pragma unroll
    for (int c=threadIdx.x; c<T*D/8; c+=128) {
        const int r=c/16, d=c%16*8;
        const int logical=(d/64)*T*64+r*64+(d%64);
        const int shared=logical^((logical>>3)&56);
        const int offset=((global_base+r)*x.hkv+blockIdx.y)*D+d;
        copy16(sk+shared,x.k+offset,local_base+r<stop);
        copy16(sv+shared,x.v+offset,local_base+r<stop);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ bool large_query(const BF* q,bool valid,int pair){
    float norm=0;
    if(valid){
        #pragma unroll
        for(int d=0;d<32;++d){const float v=float(q[pair*32+d]);norm=fmaf(v,v,norm);}
    }
    norm+=__shfl_xor_sync(0xffffffff,norm,1);
    norm+=__shfl_xor_sync(0xffffffff,norm,2);
    return norm>256.f;
}
template<int T,bool SkipLong=false,bool Selected=false>
__device__ __forceinline__ void prefill_hopper(Inputs x,BF* shared,int ix=-1,const int* selected=nullptr,int count=0,int rb=0) {
#ifndef GQA_DENSE_HEAD_TILE
#define GQA_DENSE_HEAD_TILE 1
#endif
#ifndef GQA_REVERSE_TILES
#define GQA_REVERSE_TILES 0
#endif
#ifndef GQA_MASK_FAST
#define GQA_MASK_FAST 1
#endif
    constexpr int Rows = GQA_DENSE_HEAD_TILE ? 64 : 60;
    int tile = ix<0?int(blockIdx.x):ix;
    int b = 0, q0 = 0, qn = 0, k0 = 0, kn = 0;
    if constexpr(Selected){
        b=rb;q0=x.cq[b];qn=x.cq[b+1]-q0;k0=x.ck[b];kn=x.ck[b+1]-k0;
    }else     for (; b < x.batch; ++b) {
        q0 = x.cq[b]; qn = x.cq[b+1]-q0;
        k0 = x.ck[b]; kn = x.ck[b+1]-k0;
        const int n = x.decode[b] && qn == 1 ? 0 : (qn*6 + Rows-1)/Rows;
        if (tile < n) {
            if constexpr(GQA_REVERSE_TILES) tile=n-1-tile;
            break;
        }
        tile -= n;
    }
    if (b == x.batch) return;
    if constexpr(SkipLong){if(kn>=QuantMin)return;}
    const int tid = threadIdx.x, warp = tid/32, quad = (tid%32)/4, pair = tid%4;
    const int r0 = warp*16 + quad, r1 = r0+8;
    const int first_row=tile*Rows;
    const int qbase=q0+first_row/6;
    const int id[2]={Selected?selected[min(r0,count-1)]:q0*6+first_row+r0,
                     Selected?selected[min(r1,count-1)]:q0*6+first_row+r1};
    const int qr[2]={id[0]/6,id[1]/6};
    const int h[2]={int(blockIdx.y)*6+id[0]%6,int(blockIdx.y)*6+id[1]%6};
    const bool valid[2]={Selected?r0<count:r0<Rows&&qr[0]<q0+qn&&(!x.done||!x.done[qr[0]*x.hq+h[0]]),
                         Selected?r1<count:r1<Rows&&qr[1]<q0+qn&&(!x.done||!x.done[qr[1]*x.hq+h[1]])};
    const int nv[2] = {valid[0]?visible(x,qr[0],kn):0,valid[1]?visible(x,qr[1],kn):0};
    BF (*sk)[T*D]=reinterpret_cast<BF (*)[T*D]>(shared);
    BF (*sv)[T*D]=reinterpret_cast<BF (*)[T*D]>(shared+2*T*D);
    __shared__ int stop, common;
    if (tid == 0) {
        int maximum=0,minimum=kn;
        if constexpr(Selected){
            for(int r=0;r<count;++r){const int size=visible(x,selected[r]/6,kn);maximum=max(maximum,size);minimum=min(minimum,size);}
        }else         for(int r=qbase;r<q0+min(qn,(first_row+Rows+5)/6);++r) {
            bool need=!x.done;
            if(x.done)for(int h=0;h<6;++h)need|=!x.done[r*x.hq+blockIdx.y*6+h];
            const int size=need?visible(x,r,kn):0;
            maximum=max(maximum,size);
            minimum=min(minimum,size);
        }
        stop=maximum;
        common=(Selected?count==Rows:first_row+Rows<=qn*6)?minimum:0;
    }
    unsigned a[8][4] = {};
    #pragma unroll
    for (int kk=0;kk<8;++kk) {
        #pragma unroll
        for (int r=0;r<2;++r) if (valid[r]) {
            const BF* src=x.q+(qr[r]*x.hq+h[r])*D+kk*16+pair*2;
            a[kk][r]=pair_load(src);
            a[kk][r+2]=pair_load(src+8);
        }
    }
    __syncthreads();
    float accum[64]={};
    float mx[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)}, den[2]={0,0};

    if (stop != 0) load_tiles<T>(x,sk[0],sv[0],k0,0,stop);
    for (int base=0;base<stop;base+=T) {
        const int buf=(base/T)&1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (base+T<stop) load_tiles<T>(x,sk[buf^1],sv[buf^1],k0+base+T,base+T,stop);
        float scores[T/2]={};
        async_fence();
        #pragma unroll
        for (int kk=0;kk<8;++kk) {
            const auto kd=descriptor(sk[buf]+(kk/4)*T*64+(kk%4)*16,16,1024);
            if constexpr (T==32) wg32<0>(scores,a[kk][0],a[kk][1],a[kk][2],a[kk][3],kd);
            if constexpr (T==64) wg64<0>(scores,a[kk][0],a[kk][1],a[kk][2],a[kk][3],kd);
        }
        async_wait();

        const bool full=GQA_MASK_FAST && base+T<=common;
        #pragma unroll
        for (int r=0;r<2;++r) {
            float local=-__int_as_float(0x7f800000);
            if(full) {
                #pragma unroll
                for(int j=0;j<T/8;++j) {
                    #pragma unroll
                    for(int u=0;u<2;++u) {
                        float& val=scores[j*4+r*2+u];
                        val*=Scale;
                        local=fmaxf(local,val);
                    }
                }
            } else {
            #pragma unroll
            for (int j=0;j<T/8;++j) {
                #pragma unroll
                for (int u=0;u<2;++u) {
                    const int n=j*8+pair*2+u;
                    float& val=scores[j*4+r*2+u];
                    val=base+n<nv[r]?val*Scale:-__int_as_float(0x7f800000);
                    local=fmaxf(local,val);
                }
            }
            }
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,1));
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,2));
            const float next=fmaxf(mx[r],local);
            const float safe=next==-__int_as_float(0x7f800000)?0.f:next;
            const float factor=local==-__int_as_float(0x7f800000)?1.f:__expf(mx[r]-safe);
            float sum=0;
            #pragma unroll
            for (int j=0;j<T/8;++j) {
                #pragma unroll
                for (int u=0;u<2;++u) {
                    float& val=scores[j*4+r*2+u];
                    val=__expf(val-safe);
                    sum+=val;
                }
            }
            sum+=__shfl_xor_sync(0xffffffff,sum,1);
            sum+=__shfl_xor_sync(0xffffffff,sum,2);
            den[r]=den[r]*factor+sum;
            mx[r]=next;
            #pragma unroll
            for (int j=0;j<16;++j) {
                accum[j*4+r*2]*=factor;
                accum[j*4+r*2+1]*=factor;
            }
        }

        async_fence();
        #pragma unroll
        for (int j=0;j<T/16;++j) {
            const auto vd=descriptor(sv[buf]+j*16*64,T*128,1024);
            const float* s=scores+j*8;
            wg128<1>(accum,pack_bf(s[0],s[1]),pack_bf(s[2],s[3]),
                          pack_bf(s[4],s[5]),pack_bf(s[6],s[7]),vd);
        }
        async_wait();
    }
    #pragma unroll
    for (int r=0;r<2;++r) if(valid[r]) {
        const int out=qr[r]*x.hq+h[r];
        if (pair==0) x.lse[out]=den[r]?mx[r]+__logf(den[r]):-__int_as_float(0x7f800000);
        const float inv=den[r]?__fdividef(1.f,den[r]):0.f;
        #pragma unroll
        for(int j=0;j<16;++j) {
            const unsigned packed=pack_bf(accum[j*4+r*2]*inv,accum[j*4+r*2+1]*inv);
            *reinterpret_cast<unsigned*>(x.o+out*D+j*8+pair*2)=packed;
        }
    }

}
__device__ __forceinline__ void copy8(unsigned char* dst,const unsigned char* src,bool present) {
    unsigned a=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                 ::"r"(a),"l"(src),"r"(present?16:0):"memory");
}
__device__ __forceinline__ void load8(Inputs x,Quantized z,unsigned char* sk,unsigned char* sv,
                                    int b,int k0,int base,int stop) {
    constexpr int T=64;
    const int g=blockIdx.y;
    const int storage=((quant_base(k0,b)+base/64)*x.hkv+g)*64*D;
    #pragma unroll
    for(int off=threadIdx.x*16;off<T*D;off+=128*16){
        copy8(sk+off,z.k+storage+off,true);
        copy8(sv+off,z.v+storage+off,true);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ unsigned pack_q8(const BF* p,float gain) {
    return pack_int(__bfloat162float(p[0])*gain,__bfloat162float(p[1])*gain,
                   __bfloat162float(p[2])*gain,__bfloat162float(p[3])*gain);
}
__device__ __forceinline__ unsigned pack_p8(const float* v,int lane,int r,float gain){
    unsigned a=__float_as_uint(fmaf(v[2*r],gain,12582912.f));
    unsigned b=__float_as_uint(fmaf(v[2*r+1],gain,12582912.f));
    unsigned c=__float_as_uint(fmaf(v[2*r+4],gain,12582912.f));
    unsigned d=__float_as_uint(fmaf(v[2*r+5],gain,12582912.f));
    unsigned x=__byte_perm(a,b,0x4440), y=__byte_perm(c,d,0x4440);
    unsigned word=__byte_perm(x,y,0x5410);
    return word;
}
__device__ __forceinline__ float fast_pow2(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}


template<bool Plain>
__device__ FAST_INLINE bool prefill_mode(Inputs x,Quantized z,int ix) {
    constexpr int T=64,Rows=64;
    int tile=ix,b=0,q0=0,qn=0,k0=0,kn=0;
    for(;b<x.batch;++b) {
        q0=x.cq[b];qn=x.cq[b+1]-q0;k0=x.ck[b];kn=x.ck[b+1]-k0;
        const int n=x.decode[b]&&qn==1?0:(qn*6+Rows-1)/Rows;
        if(tile<n) break;
        tile-=n;
    }
    if(b==x.batch)return false;
    const int tid=threadIdx.x,lane=tid%32,warp=tid/32,quad=lane/4,pair=lane%4;
    const int rr[2]={warp*16+quad,warp*16+quad+8}, first=tile*Rows, qbase=q0+first/6;
    const int qr[2]={q0+(first+rr[0])/6,q0+(first+rr[1])/6};
    const int g=blockIdx.y,h[2]={g*6+(first+rr[0])%6,g*6+(first+rr[1])%6};
    const bool row[2]={qr[0]<q0+qn,qr[1]<q0+qn};
    const int limit=int(min(unsigned(kn),z.req_mark[b*x.hkv+g].x));
    const int nv[2]={row[0]?visible(x,qr[0],kn):0,row[1]?visible(x,qr[1],kn):0};
    const bool eligible[2]={nv[0]>=QuantMin&&nv[0]<=limit,nv[1]>=QuantMin&&nv[1]<=limit};
    extern __shared__ __align__(1024) BF temporary[];
    auto sk=reinterpret_cast<unsigned char (*)[T*D]>(temporary);
    auto sv=sk+2;
    __shared__ int stop,common;
    if(tid==0) {
        int m=0,low=kn;
        for(int r=qbase;r<q0+min(qn,(first+Rows+5)/6);++r) {
            const int n=visible(x,r,kn);
            if(n>=QuantMin&&n<=limit)m=max(m,n);
            low=min(low,n>=QuantMin&&n<=limit?n:0);
        }
        stop=m;common=first+Rows<=qn*6?low:0;
    }
    unsigned a[4][4]={};
    float gain[2],score_gain[2],safety[2];
    const float2 noise=z.noise[b*x.hkv+g];
    bool bounded[2];
    #pragma unroll
    for(int r=0;r<2;++r){
        const BF* ptr=x.q+((eligible[r]?qr[r]:0)*x.hq+h[r])*D;
        float peak=0.f,norm=0.f;
        #pragma unroll
        for(int d=0;d<32;++d){
            const float v=float(ptr[pair*32+d]);
            peak=fmaxf(peak,fabsf(v));
            norm=fmaf(v,v,norm);
        }
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
        norm+=__shfl_xor_sync(0xffffffff,norm,1);
        norm+=__shfl_xor_sync(0xffffffff,norm,2);
        gain[r]=peak==0.f?32.f:fminf(8192.f,__fdividef(127.f,peak));
        score_gain[r]=__fdividef(Scale*1.4426950408889634f,KV_BASE*gain[r]);
        safety[r]=fmaxf(1.f,noise.y)*fmaxf(1.f,.5f*(noise.x+norm*(1.f/128.f)));
        if constexpr(VAR_GUARD>=2)safety[r]*=fmaxf(1.f,noise.x);
        const float extra=fmaxf(1.f,noise.x*noise.y);
        safety[r]*=extra;
        if constexpr(NOISE_CURVE>=2)safety[r]*=extra;
        bounded[r]=norm<=256.f && peak<=10.55f;
        #pragma unroll
        for(int kk=0;kk<4;++kk){
            const BF* p=ptr+kk*32+pair*4;
            a[kk][r]=pack_q8(p,gain[r]);a[kk][r+2]=pack_q8(p+16,gain[r]);
        }
    }
    __syncthreads();
    if(stop) load8(x,z,sk[0],sv[0],b,k0,0,stop);
    float accum[64]={};
    float mx[2]={},den[2]={},energy[2]={};
    for(int base=0;base<stop;base+=T) {
        const int buf=(base/T)&1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if(base+T<stop) load8(x,z,sk[buf^1],sv[buf^1],b,k0,base+T,stop);
        int dots[T/2];
        float scores[T/2];
        async_fence();
        #pragma unroll
        for(int kk=0;kk<4;++kk) {
            const auto d=descriptor(reinterpret_cast<const BF*>(sk[buf]+kk*32),16,1024);
            if(kk==0)wg8_64_first(dots,a[kk][0],a[kk][1],a[kk][2],a[kk][3],d);
            else wg8_64(dots,a[kk][0],a[kk][1],a[kk][2],a[kk][3],d);
        }
        async_wait();
        const uint2 flags=Plain?make_uint2(0,0):z.wide[(quant_base(k0,b)+base/64)*x.hkv+g];
        float scale[2],pgain[2];
        auto weights=[&](auto whole,auto broad){
            #pragma unroll
            for(int r=0;r<2;++r){
                float peak=0.f;
                #pragma unroll
                for(int j=0;j<T/8;++j){
                    #pragma unroll
                    for(int u=0;u<2;++u){
                        const int index=j*4+r*2+u;
                        const int token=(j/2)*16+4*pair+2*(j%2)+u;
                        bool wide=broad && (((j<4?flags.x:flags.y)>>(token&31))&1u);
                        float logit=dots[index]*score_gain[r];
                        if(wide)logit+=logit;
                        float p=fast_pow2(logit);
                        if(!whole && !(eligible[r] && base+token<nv[r]))p=0.f;
                        scores[index]=wide?p+p:p;
                        peak=fmaxf(peak,scores[index]);
                    }
                }
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
                mx[r]=fmaxf(mx[r],peak);
                scale[r]=fmaxf(peak,0x1p-65f);
                pgain[r]=__fdividef(255.f,scale[r]);
            }
        };
        if(base+T<=common){
            if(flags.x|flags.y) weights(true,true); else weights(true,false);
        }else{
            if(flags.x|flags.y) weights(false,true); else weights(false,false);
        }
        int tile_out[64];
        unsigned pv[T/32][4];
        #pragma unroll
        for(int j=0;j<T/32;++j){
            const float* pp=scores+j*16;
            pv[j][0]=pack_p8(pp,lane,0,pgain[0]);pv[j][1]=pack_p8(pp,lane,1,pgain[1]);
            pv[j][2]=pack_p8(pp+8,lane,0,pgain[0]);pv[j][3]=pack_p8(pp+8,lane,1,pgain[1]);
        }
        {
            auto count=[&](auto broad){
                #pragma unroll
                for(int r=0;r<2;++r){
                    unsigned total=0,power=0,wide_power=0;
                    #pragma unroll
                    for(int j=0;j<T/32;++j){
                        #pragma unroll
                        for(int k=0;k<2;++k){
                            const unsigned p=pv[j][r+2*k];
                            if(broad){
                                const unsigned nib=((j?flags.y:flags.x)>>(pair*4+16*k))&15u;
                                const unsigned ones=(nib*0x00204081u)&0x01010101u;
                                const unsigned clipped=p&(ones*255u);
                                total=__dp4a(p,0x02020202u-ones,total);
                                wide_power=__dp4a(clipped,clipped,wide_power);
                            }else total=__dp4a(p,0x01010101u,total);
                            power=__dp4a(p,p,power);
                        }
                    }
                    const float u=scale[r]*(1.f/255.f)*(broad?.5f:1.f);
                    den[r]=fmaf(float(total),u,den[r]);
                    energy[r]=fmaf(float(broad?4*power-3*wide_power:power),u*u,energy[r]);
                }
            };
            if(!Plain && (flags.x|flags.y))count(true);else count(false);
        }
        async_fence();
        #pragma unroll
        for(int j=0;j<T/32;++j){
            const auto desc=descriptor(reinterpret_cast<const BF*>(sv[buf]+j*32),16,512)^(3ull<<62);
            if(j==0)wg8_128_first(tile_out,pv[j][0],pv[j][1],pv[j][2],pv[j][3],desc);
            else wg8_128(tile_out,pv[j][0],pv[j][1],pv[j][2],pv[j][3],desc);
        }
        async_wait();
        #pragma unroll
        for(int j=0;j<64;++j)accum[j]=fmaf(float(tile_out[j]),scale[(j/2)%2],accum[j]);
    }
    #pragma unroll
    for(int r=0;r<2;++r){
        energy[r]+=__shfl_xor_sync(0xffffffff,energy[r],1);
        energy[r]+=__shfl_xor_sync(0xffffffff,energy[r],2);
        den[r]+=__shfl_xor_sync(0xffffffff,den[r],1);
        den[r]+=__shfl_xor_sync(0xffffffff,den[r],2);
    }
    bool missing=false;
    #pragma unroll
    for(int r=0;r<2;++r) if(row[r]) {
        const int idx=qr[r]*x.hq+h[r];
        const bool ready=eligible[r]&&bounded[r]&&mx[r]<0x1p65f&&mx[r]>0x1p-65f&&den[r]>=mx[r]*MASS_MIN && den[r]*den[r]>=(ESS_MIN*safety[r])*energy[r];
        missing|=!ready;
        if(pair==0) z.done[idx]=ready;
        if(ready) {
            if(pair==0) x.lse[idx]=__logf(den[r]);
            const float inv=__fdividef(1.f,den[r]*(KV_BASE*255.f));
            #pragma unroll
            for(int j=0;j<16;++j)
                *reinterpret_cast<unsigned*>(x.o+idx*D+j*8+pair*2)=
                    pack_bf(accum[j*4+r*2]*inv,accum[j*4+r*2+1]*inv);
        }
    }
    return __syncthreads_or(missing);
}

__device__ __forceinline__ void load_multi(Inputs x,Quantized z,unsigned char* sk,unsigned char* sv,
                                    int b,int k0,int base,int stop) {
    constexpr int T=64;
    const int g=blockIdx.y;
    const int storage=((quant_base(k0,b)+base/64)*x.hkv+g)*64*D;
    #pragma unroll
    for(int off=threadIdx.x*16;off<T*D;off+=blockDim.x*16){
        copy8(sk+off,z.k+storage+off,true);
        copy8(sv+off,z.v+storage+off,true);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ unsigned stage_addr(const void* p){return unsigned(__cvta_generic_to_shared(p));}
__device__ __forceinline__ void stage_wait(unsigned bar,int parity){
    asm volatile("{ .reg .pred p; PST%=: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra.uni PST%=; }"::"r"(bar),"r"(parity):"memory");
}
template<bool Plain>
__device__ FAST_INLINE bool prefill_multi(Inputs x,Quantized z,int ix,int scheduling_head) {
    constexpr int T=64,Rows=64;
    int tile=ix,b=0,q0=0,qn=0,k0=0,kn=0;
    for(;b<x.batch;++b) {
        q0=x.cq[b];qn=x.cq[b+1]-q0;k0=x.ck[b];kn=x.ck[b+1]-k0;
        const int n=x.decode[b]&&qn==1?0:(qn*6+Rows*GROUPS_PER-1)/(Rows*GROUPS_PER);
        if(tile<n) break;
        tile-=n;
    }
    if(b==x.batch)return false;
    const int wg=min(int(threadIdx.x/128),GROUPS_PER-1),tid=threadIdx.x%128,lane=tid%32,warp=tid/32,quad=lane/4,pair=lane%4;
    const int rr[2]={warp*16+quad,warp*16+quad+8}, first=(tile*GROUPS_PER+wg)*Rows, shared_first=tile*Rows*GROUPS_PER, qbase=q0+shared_first/6;
    const int qr[2]={q0+(first+rr[0])/6,q0+(first+rr[1])/6};
    const int g=scheduling_head,h[2]={g*6+(first+rr[0])%6,g*6+(first+rr[1])%6};
    const bool row[2]={qr[0]<q0+qn,qr[1]<q0+qn};
    const int limit=int(min(unsigned(kn),z.req_mark[b*x.hkv+g].x));
    const int nv[2]={row[0]?visible(x,qr[0],kn):0,row[1]?visible(x,qr[1],kn):0};
    const bool eligible[2]={nv[0]>=QuantMin&&nv[0]<=limit,nv[1]>=QuantMin&&nv[1]<=limit};
    extern __shared__ __align__(1024) BF temporary[];
    auto sk=reinterpret_cast<unsigned char (*)[T*D]>(temporary);
    auto sv=sk+PIPE_DEPTH;
    __shared__ __align__(8) unsigned long long ready[PIPE_DEPTH],free_stage[PIPE_DEPTH];
    __shared__ int stop,common;
    if(threadIdx.x==0) {
        int m=0,low=kn;
        for(int r=qbase;r<q0+min(qn,(shared_first+GROUPS_PER*Rows+5)/6);++r) {
            const int n=visible(x,r,kn);
            if(n>=QuantMin&&n<=limit)m=max(m,n);
            low=min(low,n>=QuantMin&&n<=limit?n:0);
        }
        stop=m;common=shared_first+GROUPS_PER*Rows<=qn*6?low:0;
    }
    if(threadIdx.x<PIPE_DEPTH){
        const int s=threadIdx.x;
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(stage_addr(ready+s)):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(stage_addr(free_stage+s)),"r"(GROUPS_PER):"memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if(threadIdx.x>=128*GROUPS_PER){
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        if(threadIdx.x==128*GROUPS_PER){
            for(int base=0,i=0;base<stop;base+=T,++i){
                const int stage=i%PIPE_DEPTH;
                if(i>=PIPE_DEPTH)stage_wait(stage_addr(free_stage+stage),((i/PIPE_DEPTH)-1)&1);
                const unsigned barrier=stage_addr(ready+stage);
                const int off=((quant_base(k0,b)+i)*x.hkv+g)*64*D;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],16384;"::"r"(barrier):"memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],8192,[%2];"::"r"(stage_addr(sk[stage])),"l"(z.k+off),"r"(barrier):"memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],8192,[%2];"::"r"(stage_addr(sv[stage])),"l"(z.v+off),"r"(barrier):"memory");
            }
        }
        return false;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CONSUMER_REG):"memory");
    unsigned a[4][4]={};
    float gain[2],score_gain[2],safety[2];
    const float2 noise=z.noise[b*x.hkv+g];
    bool bounded[2];
    #pragma unroll
    for(int r=0;r<2;++r){
        const BF* ptr=x.q+((eligible[r]?qr[r]:0)*x.hq+h[r])*D;
        float peak=0.f,norm=0.f;
        #pragma unroll
        for(int d=0;d<32;++d){
            const float v=float(ptr[pair*32+d]);
            peak=fmaxf(peak,fabsf(v));
            norm=fmaf(v,v,norm);
        }
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
        norm+=__shfl_xor_sync(0xffffffff,norm,1);
        norm+=__shfl_xor_sync(0xffffffff,norm,2);
        gain[r]=peak==0.f?32.f:fminf(8192.f,__fdividef(127.f,peak));
        score_gain[r]=__fdividef(Scale*1.4426950408889634f,KV_BASE*gain[r]);
        safety[r]=fmaxf(1.f,noise.y)*fmaxf(1.f,.5f*(noise.x+norm*(1.f/128.f)));
        if constexpr(VAR_GUARD>=2)safety[r]*=fmaxf(1.f,noise.x);
        const float extra=fmaxf(1.f,noise.x*noise.y);
        safety[r]*=extra;
        if constexpr(NOISE_CURVE>=2)safety[r]*=extra;
        bounded[r]=norm<=256.f && peak<=10.55f;
        #pragma unroll
        for(int kk=0;kk<4;++kk){
            const BF* p=ptr+kk*32+pair*4;
            a[kk][r]=pack_q8(p,gain[r]);a[kk][r+2]=pack_q8(p+16,gain[r]);
        }
    }
    auto* aux=reinterpret_cast<uint4*>(sv+PIPE_DEPTH)+threadIdx.x;
    constexpr int workers=128*GROUPS_PER;
    constexpr int local_acc=64-ACC_SHARED;
    #pragma unroll
    for(int kk=0;kk<Q_SHARED;++kk){
        const auto addr=stage_addr(aux+kk*workers);
        asm volatile("st.shared.v4.b32 [%0],{%1,%2,%3,%4};"::"r"(addr),"r"(a[kk][0]),"r"(a[kk][1]),"r"(a[kk][2]),"r"(a[kk][3]):"memory");
    }
    #pragma unroll
    for(int j=0;j<ACC_SHARED/4;++j){aux[(j+Q_SHARED)*workers]=make_uint4(0,0,0,0);}
    float accum[64]={};
    float mx[2]={},den[2]={},energy[2]={};
    for(int base=0;base<stop;base+=T) {
        const int i=base/T,buf=i%PIPE_DEPTH;
        stage_wait(stage_addr(ready+buf),(i/PIPE_DEPTH)&1);
        int dots[T/2];
        float scores[T/2];
        async_fence();
        #pragma unroll
        for(int kk=0;kk<4;++kk) {
            const auto d=descriptor(reinterpret_cast<const BF*>(sk[buf]+kk*32),16,1024);
            unsigned qreg[4];
            if(kk<Q_SHARED){
                const auto addr=stage_addr(aux+kk*workers);
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(qreg[0]),"=r"(qreg[1]),"=r"(qreg[2]),"=r"(qreg[3]):"r"(addr):"memory");
            }else{
                #pragma unroll
                for(int j=0;j<4;++j)qreg[j]=a[kk][j];
            }
            if(kk==0)wg8_64_first(dots,qreg[0],qreg[1],qreg[2],qreg[3],d);
            else wg8_64(dots,qreg[0],qreg[1],qreg[2],qreg[3],d);
        }
        async_wait();
        const uint2 flags=Plain?make_uint2(0,0):z.wide[(quant_base(k0,b)+base/64)*x.hkv+g];
        float scale[2],pgain[2];
        auto weights=[&](auto whole,auto broad){
            #pragma unroll
            for(int r=0;r<2;++r){
                float peak=0.f;
                #pragma unroll
                for(int j=0;j<T/8;++j){
                    #pragma unroll
                    for(int u=0;u<2;++u){
                        const int index=j*4+r*2+u;
                        const int token=(j/2)*16+4*pair+2*(j%2)+u;
                        bool wide=broad && (((j<4?flags.x:flags.y)>>(token&31))&1u);
                        float logit=dots[index]*score_gain[r];
                        if(wide)logit+=logit;
                        float p=fast_pow2(logit);
                        if(!whole && !(eligible[r] && base+token<nv[r]))p=0.f;
                        scores[index]=wide?p+p:p;
                        peak=fmaxf(peak,scores[index]);
                    }
                }
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
                mx[r]=fmaxf(mx[r],peak);
                scale[r]=fmaxf(peak,0x1p-65f);
                pgain[r]=__fdividef(255.f,scale[r]);
            }
        };
        if(base+T<=common){
            if(flags.x|flags.y) weights(true,true); else weights(true,false);
        }else{
            if(flags.x|flags.y) weights(false,true); else weights(false,false);
        }
        int tile_out[64];
        unsigned pv[T/32][4];
        #pragma unroll
        for(int j=0;j<T/32;++j){
            const float* pp=scores+j*16;
            pv[j][0]=pack_p8(pp,lane,0,pgain[0]);pv[j][1]=pack_p8(pp,lane,1,pgain[1]);
            pv[j][2]=pack_p8(pp+8,lane,0,pgain[0]);pv[j][3]=pack_p8(pp+8,lane,1,pgain[1]);
        }
        {
            auto count=[&](auto broad){
                #pragma unroll
                for(int r=0;r<2;++r){
                    unsigned total=0,power=0,wide_power=0;
                    #pragma unroll
                    for(int j=0;j<T/32;++j){
                        #pragma unroll
                        for(int k=0;k<2;++k){
                            const unsigned p=pv[j][r+2*k];
                            if(broad){
                                const unsigned nib=((j?flags.y:flags.x)>>(pair*4+16*k))&15u;
                                const unsigned ones=(nib*0x00204081u)&0x01010101u;
                                const unsigned clipped=p&(ones*255u);
                                total=__dp4a(p,0x02020202u-ones,total);
                                wide_power=__dp4a(clipped,clipped,wide_power);
                            }else total=__dp4a(p,0x01010101u,total);
                            power=__dp4a(p,p,power);
                        }
                    }
                    const float u=scale[r]*(1.f/255.f)*(broad?.5f:1.f);
                    den[r]=fmaf(float(total),u,den[r]);
                    energy[r]=fmaf(float(broad?4*power-3*wide_power:power),u*u,energy[r]);
                }
            };
            if(!Plain && (flags.x|flags.y))count(true);else count(false);
        }
        async_fence();
        #pragma unroll
        for(int j=0;j<T/32;++j){
            const auto desc=descriptor(reinterpret_cast<const BF*>(sv[buf]+j*32),16,512)^(3ull<<62);
            if(j==0)wg8_128_first(tile_out,pv[j][0],pv[j][1],pv[j][2],pv[j][3],desc);
            else wg8_128(tile_out,pv[j][0],pv[j][1],pv[j][2],pv[j][3],desc);
        }
        async_wait();
        if(tid==0)asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"::"r"(stage_addr(free_stage+buf)):"memory");
        #pragma unroll
        for(int j=0;j<local_acc;++j)accum[j]=fmaf(float(tile_out[j]),scale[(j/2)%2],accum[j]);
        #pragma unroll
        for(int k=0;k<ACC_SHARED/4;++k){
            auto p=reinterpret_cast<float4*>(aux+(Q_SHARED+k)*workers);
            float4 v=*p;const int j=local_acc+k*4;
            v.x=fmaf(float(tile_out[j]),scale[0],v.x);v.y=fmaf(float(tile_out[j+1]),scale[0],v.y);
            v.z=fmaf(float(tile_out[j+2]),scale[1],v.z);v.w=fmaf(float(tile_out[j+3]),scale[1],v.w);
            *p=v;
        }
    }
    #pragma unroll
    for(int r=0;r<2;++r){
        energy[r]+=__shfl_xor_sync(0xffffffff,energy[r],1);
        energy[r]+=__shfl_xor_sync(0xffffffff,energy[r],2);
        den[r]+=__shfl_xor_sync(0xffffffff,den[r],1);
        den[r]+=__shfl_xor_sync(0xffffffff,den[r],2);
    }
    #pragma unroll
    for(int k=0;k<ACC_SHARED/4;++k){
        const auto v=*reinterpret_cast<float4*>(aux+(Q_SHARED+k)*workers);
        const int j=local_acc+k*4;accum[j]=v.x;accum[j+1]=v.y;accum[j+2]=v.z;accum[j+3]=v.w;
    }
    bool missing=false;
    #pragma unroll
    for(int r=0;r<2;++r) if(row[r]) {
        const int idx=qr[r]*x.hq+h[r];
        const bool ready=eligible[r]&&bounded[r]&&mx[r]<0x1p65f&&mx[r]>0x1p-65f&&den[r]>=mx[r]*MASS_MIN && den[r]*den[r]>=(ESS_MIN*safety[r])*energy[r];
        missing|=!ready;
        if(pair==0) z.done[idx]=ready;
        if(ready) {
            if(pair==0) x.lse[idx]=__logf(den[r]);
            const float inv=__fdividef(1.f,den[r]*(KV_BASE*255.f));
            #pragma unroll
            for(int j=0;j<16;++j)
                *reinterpret_cast<unsigned*>(x.o+idx*D+j*8+pair*2)=
                    pack_bf(accum[j*4+r*2]*inv,accum[j*4+r*2+1]*inv);
        }
    }
    return missing;
}

template<bool Plain>
__device__ FAST_INLINE bool prefill_batched(Inputs x,Quantized z,int ix,int scheduling_head) {
    constexpr int T=64,Rows=64;
    int tile=ix,b=0,q0=0,qn=0,k0=0,kn=0;
    for(;b<x.batch;++b) {
        q0=x.cq[b];qn=x.cq[b+1]-q0;k0=x.ck[b];kn=x.ck[b+1]-k0;
        const int n=x.decode[b]&&qn==1?0:(qn*6+Rows*2-1)/(Rows*2);
        if(tile<n) break;
        tile-=n;
    }
    if(b==x.batch)return false;
    const int wg=min(int(threadIdx.x/128),2-1),tid=threadIdx.x%128,lane=tid%32,warp=tid/32,quad=lane/4,pair=lane%4;
    const int rr[2]={warp*16+quad,warp*16+quad+8}, first=(tile*2+wg)*Rows, shared_first=tile*Rows*2, qbase=q0+shared_first/6;
    const int qr[2]={q0+(first+rr[0])/6,q0+(first+rr[1])/6};
    const int g=scheduling_head,h[2]={g*6+(first+rr[0])%6,g*6+(first+rr[1])%6};
    const bool row[2]={qr[0]<q0+qn,qr[1]<q0+qn};
    const int limit=int(min(unsigned(kn),z.req_mark[b*x.hkv+g].x));
    const int nv[2]={row[0]?visible(x,qr[0],kn):0,row[1]?visible(x,qr[1],kn):0};
    const bool eligible[2]={nv[0]>=QuantMin&&nv[0]<=limit,nv[1]>=QuantMin&&nv[1]<=limit};
    extern __shared__ __align__(1024) BF temporary[];
    auto sk=reinterpret_cast<unsigned char (*)[T*D]>(temporary);
    auto sv=sk+2;
    __shared__ __align__(8) unsigned long long ready[2],free_stage[2];
    __shared__ int stop,common;
    if(threadIdx.x==0) {
        int m=0,low=kn;
        for(int r=qbase;r<q0+min(qn,(shared_first+2*Rows+5)/6);++r) {
            const int n=visible(x,r,kn);
            if(n>=QuantMin&&n<=limit)m=max(m,n);
            low=min(low,n>=QuantMin&&n<=limit?n:0);
        }
        stop=m;common=shared_first+2*Rows<=qn*6?low:0;
    }
    if(threadIdx.x<2){
        const int s=threadIdx.x;
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(stage_addr(ready+s)):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(stage_addr(free_stage+s)),"r"(2):"memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if(threadIdx.x>=128*2){
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        if(threadIdx.x==128*2){
            for(int base=0,i=0;base<stop;base+=T,++i){
                const int stage=i%2;
                if(i>=2)stage_wait(stage_addr(free_stage+stage),((i/2)-1)&1);
                const unsigned barrier=stage_addr(ready+stage);
                const int off=((quant_base(k0,b)+i)*x.hkv+g)*64*D;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],16384;"::"r"(barrier):"memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],8192,[%2];"::"r"(stage_addr(sk[stage])),"l"(z.k+off),"r"(barrier):"memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],8192,[%2];"::"r"(stage_addr(sv[stage])),"l"(z.v+off),"r"(barrier):"memory");
            }
        }
        return false;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(104):"memory");
    unsigned a[4][4]={};
    float gain[2],score_gain[2],safety[2];
    const float2 noise=z.noise[b*x.hkv+g];
    bool bounded[2];
    #pragma unroll
    for(int r=0;r<2;++r){
        const BF* ptr=x.q+((eligible[r]?qr[r]:0)*x.hq+h[r])*D;
        float peak=0.f,norm=0.f;
        #pragma unroll
        for(int d=0;d<32;++d){
            const float v=float(ptr[pair*32+d]);
            peak=fmaxf(peak,fabsf(v));
            norm=fmaf(v,v,norm);
        }
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
        norm+=__shfl_xor_sync(0xffffffff,norm,1);
        norm+=__shfl_xor_sync(0xffffffff,norm,2);
        gain[r]=peak==0.f?32.f:fminf(8192.f,__fdividef(127.f,peak));
        score_gain[r]=__fdividef(Scale*1.4426950408889634f,KV_BASE*gain[r]);
        safety[r]=fmaxf(1.f,noise.y)*fmaxf(1.f,.5f*(noise.x+norm*(1.f/128.f)));
        if constexpr(VAR_GUARD>=2)safety[r]*=fmaxf(1.f,noise.x);
        const float extra=fmaxf(1.f,noise.x*noise.y);
        safety[r]*=extra;
        if constexpr(NOISE_CURVE>=2)safety[r]*=extra;
        bounded[r]=norm<=256.f && peak<=10.55f;
        #pragma unroll
        for(int kk=0;kk<4;++kk){
            const BF* p=ptr+kk*32+pair*4;
            a[kk][r]=pack_q8(p,gain[r]);a[kk][r+2]=pack_q8(p+16,gain[r]);
        }
    }
    auto* aux=reinterpret_cast<uint4*>(sv+2)+threadIdx.x;
    constexpr int workers=128*2;
    constexpr int local_acc=64-32;
    #pragma unroll
    for(int kk=0;kk<2;++kk){
        const auto addr=stage_addr(aux+kk*workers);
        asm volatile("st.shared.v4.b32 [%0],{%1,%2,%3,%4};"::"r"(addr),"r"(a[kk][0]),"r"(a[kk][1]),"r"(a[kk][2]),"r"(a[kk][3]):"memory");
    }
    #pragma unroll
    for(int j=0;j<32/4;++j){aux[(j+2)*workers]=make_uint4(0,0,0,0);}
    float accum[64]={};
    float mx[2]={},den[2]={},energy[2]={};
    for(int base=0;base<stop;base+=T) {
        const int i=base/T,buf=i%2;
        stage_wait(stage_addr(ready+buf),(i/2)&1);
        int dots[T/2];
        float scores[T/2];
        async_fence();
        #pragma unroll
        for(int kk=0;kk<4;++kk) {
            const auto d=descriptor(reinterpret_cast<const BF*>(sk[buf]+kk*32),16,1024);
            unsigned qreg[4];
            if(kk<2){
                const auto addr=stage_addr(aux+kk*workers);
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];":"=r"(qreg[0]),"=r"(qreg[1]),"=r"(qreg[2]),"=r"(qreg[3]):"r"(addr):"memory");
            }else{
                #pragma unroll
                for(int j=0;j<4;++j)qreg[j]=a[kk][j];
            }
            if(kk==0)wg8_64_first(dots,qreg[0],qreg[1],qreg[2],qreg[3],d);
            else wg8_64(dots,qreg[0],qreg[1],qreg[2],qreg[3],d);
        }
        async_wait();
        const uint2 flags=Plain?make_uint2(0,0):z.wide[(quant_base(k0,b)+base/64)*x.hkv+g];
        float scale[2],pgain[2];
        auto weights=[&](auto whole,auto broad){
            #pragma unroll
            for(int r=0;r<2;++r){
                float peak=0.f;
                #pragma unroll
                for(int j=0;j<T/8;++j){
                    #pragma unroll
                    for(int u=0;u<2;++u){
                        const int index=j*4+r*2+u;
                        const int token=(j/2)*16+4*pair+2*(j%2)+u;
                        bool wide=broad && (((j<4?flags.x:flags.y)>>(token&31))&1u);
                        float logit=dots[index]*score_gain[r];
                        if(wide)logit+=logit;
                        float p=fast_pow2(logit);
                        if(!whole && !(eligible[r] && base+token<nv[r]))p=0.f;
                        scores[index]=wide?p+p:p;
                        peak=fmaxf(peak,scores[index]);
                    }
                }
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1));
                peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2));
                mx[r]=fmaxf(mx[r],peak);
                scale[r]=fmaxf(peak,0x1p-65f);
                pgain[r]=__fdividef(255.f,scale[r]);
            }
        };
        if(base+T<=common){
            if(flags.x|flags.y) weights(true,true); else weights(true,false);
        }else{
            if(flags.x|flags.y) weights(false,true); else weights(false,false);
        }
        int tile_out[64];
        unsigned pv[T/32][4];
        #pragma unroll
        for(int j=0;j<T/32;++j){
            const float* pp=scores+j*16;
            pv[j][0]=pack_p8(pp,lane,0,pgain[0]);pv[j][1]=pack_p8(pp,lane,1,pgain[1]);
            pv[j][2]=pack_p8(pp+8,lane,0,pgain[0]);pv[j][3]=pack_p8(pp+8,lane,1,pgain[1]);
        }
        {
            auto count=[&](auto broad){
                #pragma unroll
                for(int r=0;r<2;++r){
                    unsigned total=0,power=0,wide_power=0;
                    #pragma unroll
                    for(int j=0;j<T/32;++j){
                        #pragma unroll
                        for(int k=0;k<2;++k){
                            const unsigned p=pv[j][r+2*k];
                            if(broad){
                                const unsigned nib=((j?flags.y:flags.x)>>(pair*4+16*k))&15u;
                                const unsigned ones=(nib*0x00204081u)&0x01010101u;
                                const unsigned clipped=p&(ones*255u);
                                total=__dp4a(p,0x02020202u-ones,total);
                                wide_power=__dp4a(clipped,clipped,wide_power);
                            }else total=__dp4a(p,0x01010101u,total);
                            power=__dp4a(p,p,power);
                        }
                    }
                    const float u=scale[r]*(1.f/255.f)*(broad?.5f:1.f);
                    den[r]=fmaf(float(total),u,den[r]);
                    energy[r]=fmaf(float(broad?4*power-3*wide_power:power),u*u,energy[r]);
                }
            };
            if(!Plain && (flags.x|flags.y))count(true);else count(false);
        }
        #pragma unroll
        for(int half=0;half<2;++half){
            int part[32];
            async_fence();
            #pragma unroll
            for(int j=0;j<T/32;++j){
                const auto desc=descriptor(reinterpret_cast<const BF*>(sv[buf]+half*64*T+j*32),16,512)^(3ull<<62);
                if(!j)pvhalf_first(part,pv[j][0],pv[j][1],pv[j][2],pv[j][3],desc);
                else pvhalf(part,pv[j][0],pv[j][1],pv[j][2],pv[j][3],desc);
            }
            async_wait();
            #pragma unroll
            for(int v=0;v<32;v+=4){
                const int j=half*32+v;
                if(j<local_acc){
                    #pragma unroll
                    for(int u=0;u<4;++u)accum[j+u]=fmaf(float(part[v+u]),scale[u/2],accum[j+u]);
                }else{
                    auto ptr=reinterpret_cast<float4*>(aux+(2+(j-local_acc)/4)*workers);
                    float4 x=*ptr;
                    x.x=fmaf(float(part[v]),scale[0],x.x);x.y=fmaf(float(part[v+1]),scale[0],x.y);
                    x.z=fmaf(float(part[v+2]),scale[1],x.z);x.w=fmaf(float(part[v+3]),scale[1],x.w);
                    *ptr=x;
                }
            }
        }
        if(tid==0)asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"::"r"(stage_addr(free_stage+buf)):"memory");
    }
    #pragma unroll
    for(int r=0;r<2;++r){
        energy[r]+=__shfl_xor_sync(0xffffffff,energy[r],1);
        energy[r]+=__shfl_xor_sync(0xffffffff,energy[r],2);
        den[r]+=__shfl_xor_sync(0xffffffff,den[r],1);
        den[r]+=__shfl_xor_sync(0xffffffff,den[r],2);
    }
    #pragma unroll
    for(int k=0;k<32/4;++k){
        const auto v=*reinterpret_cast<float4*>(aux+(2+k)*workers);
        const int j=local_acc+k*4;accum[j]=v.x;accum[j+1]=v.y;accum[j+2]=v.z;accum[j+3]=v.w;
    }
    bool missing=false;
    #pragma unroll
    for(int r=0;r<2;++r) if(row[r]) {
        const int idx=qr[r]*x.hq+h[r];
        const bool ready=eligible[r]&&bounded[r]&&mx[r]<0x1p65f&&mx[r]>0x1p-65f&&den[r]>=mx[r]*MASS_MIN && den[r]*den[r]>=(ESS_MIN*safety[r])*energy[r];
        missing|=!ready;
        if(pair==0) z.done[idx]=ready;
        if(ready) {
            if(pair==0) x.lse[idx]=__logf(den[r]);
            const float inv=__fdividef(1.f,den[r]*(KV_BASE*255.f));
            #pragma unroll
            for(int j=0;j<16;++j)
                *reinterpret_cast<unsigned*>(x.o+idx*D+j*8+pair*2)=
                    pack_bf(accum[j*4+r*2]*inv,accum[j*4+r*2+1]*inv);
        }
    }
    return missing;
}

__device__ __forceinline__ bool prefill_fp8(Inputs x,Quantized w,int tile){
#if SPLIT_PREC
    int rem=tile;
    for(int b=0;b<x.batch;++b){
        int lo=x.cq[b],n=x.cq[b+1]-lo;
        const int count=x.decode[b]&&n==1?0:(n*6+63)/64;
        if(rem>=count){rem-=count;continue;}
        if(w.req_mark[b*x.hkv+blockIdx.y].y==~0u)return prefill_mode<true>(x,w,tile);
        break;
    }
#endif
    return prefill_mode<false>(x,w,tile);
}

#endif

template<int T>
__global__ __launch_bounds__(128,PREFILL_CTAS) void prefill(Inputs x, Workspace p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    __shared__ __align__(1024) BF storage[4*T*D];
    prefill_hopper<T>(x,storage);
#else
    attention_body<false,4>(x,p);
#endif
}


__device__ __forceinline__ int locate_window(Inputs x,int& window){
    for(int b=0;b<x.batch;++b){
        const int qn=x.cq[b+1]-x.cq[b];
        const int span=x.decode[b]&&qn==1?0:(qn*6+RowWindow-1)/RowWindow;
        if(window<span)return b;
        window-=span;
    }
    return x.batch;
}
__global__ void collect_rows(Inputs x,Quantized w){
    constexpr int chunks=RowWindow/32;
    __shared__ unsigned masks[chunks];
    __shared__ int offsets[chunks];
    const int slot=blockIdx.x*x.hkv+blockIdx.y;
    int loc=blockIdx.x;
    const int batch=locate_window(x,loc);
    if(batch>=x.batch){if(!threadIdx.x)w.row_count[slot]=0;return;}
    const int lo=x.cq[batch]*6+loc*RowWindow, hi=x.cq[batch+1]*6;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    for(int tile=warp;tile<chunks;tile+=8){
        const int i=lo+tile*32+lane;
        const bool need=i<hi && !w.done[(i/6)*x.hq+blockIdx.y*6+i%6];
        const unsigned mask=__ballot_sync(0xffffffff,need);
        if(!lane)masks[tile]=mask;
    }
    __syncthreads();
    if(warp==0){
        int base=0;
        for(int k=0;k<chunks;k+=32){
            int n=k+lane<chunks?__popc(masks[k+lane]):0, prefix=n;
            #pragma unroll
            for(int shift=1;shift<32;shift*=2){
                int other=__shfl_up_sync(0xffffffff,prefix,shift);
                if(lane>=shift)prefix+=other;
            }
            if(k+lane<chunks)offsets[k+lane]=base+prefix-n;
            base+=__shfl_sync(0xffffffff,prefix,31);
        }
        if(lane==0)w.row_count[slot]=base;
    }
    __syncthreads();
    for(int tile=warp;tile<chunks;tile+=8){
        const unsigned mask=masks[tile];
        if((mask>>lane)&1u)w.row_map[slot*RowWindow+offsets[tile]+__popc(mask&((1u<<lane)-1))]=lo+32*tile+lane;
    }
}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template<int T,int G>
__device__ __forceinline__ void native_groups(Inputs x,Quantized w,int b,const int* rows,int count,BF* mem,const NativeMaps& maps){
    const int wg=threadIdx.x/128,tid=threadIdx.x%128,warp=tid/32,quad=(tid&31)/4,pair=tid%4;
    const int k0=x.ck[b],kn=x.ck[b+1]-k0;
    auto sk=reinterpret_cast<BF (*)[T*D]>(mem);
    auto sv=sk+NATIVE_DEPTH;
    __shared__ int stop,common;
    __shared__ __align__(8) unsigned long long ready[NATIVE_DEPTH],free_buf[NATIVE_DEPTH];
    if(threadIdx.x<32){
        int hi=0,lo=kn;
        for(int j=tid;j<count;j+=32){
            const int n=visible(x,rows[j]/6,kn);
            hi=max(hi,n);lo=min(lo,n);
        }
        #pragma unroll
        for(int d=16;d;d/=2){
            hi=max(hi,__shfl_down_sync(0xffffffff,hi,d));
            lo=min(lo,__shfl_down_sync(0xffffffff,lo,d));
        }
        if(!tid){stop=hi;common=lo;}
    }
    if(threadIdx.x<NATIVE_DEPTH){
        const int st=tid;
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(stage_addr(ready+st)):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(stage_addr(free_buf+st)),"r"(G):"memory");
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
    }
    __syncthreads();
    if(wg==G){
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;":::"memory");
        for(int base=0,i=0;base<stop;base+=T,++i){
            const int st=i%NATIVE_DEPTH;
            if(!tid && i>=NATIVE_DEPTH)stage_wait(stage_addr(free_buf+st),((i/NATIVE_DEPTH)-1)&1);
            const unsigned bar=stage_addr(ready+st);
            if(base+T<=stop){
                if(tid)continue;
                asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;"::"r"(bar),"r"(unsigned(2*T*D*sizeof(BF))):"memory");
                #pragma unroll
                for(int j=0;j<2;++j){
                    const int col=blockIdx.y*D+j*64,row=k0+base;
                    const unsigned ks=stage_addr(sk[st]+j*T*64),vs=stage_addr(sv[st]+j*T*64);
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.tile [%0],[%1,{%2,%3}],[%4];"::"r"(ks),"l"(&maps.k),"r"(col),"r"(row),"r"(bar):"memory");
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.tile [%0],[%1,{%2,%3}],[%4];"::"r"(vs),"l"(&maps.v),"r"(col),"r"(row),"r"(bar):"memory");
                }
            }else{
                asm volatile("bar.sync 10,128;":::"memory");
                #pragma unroll
                for(int c=tid;c<T*D/8;c+=128){
                    const int r=c/16,d=c%16*8,logical=(d/64)*T*64+r*64+(d%64);
                    const int sh=logical^((logical>>3)&56);
                    const bool valid=base+r<stop;
                    const int off=((k0+base+(valid?r:0))*x.hkv+blockIdx.y)*D+d;
                    copy16(sk[st]+sh,x.k+off,valid);copy16(sv[st]+sh,x.v+off,valid);
                }
                asm volatile("cp.async.commit_group;cp.async.wait_group 0;bar.sync 10,128;":::"memory");
                if(!tid)asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"::"r"(bar):"memory");
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;"::"n"(NATIVE_REG):"memory");
    const int r0=wg*64+warp*16+quad,r1=r0+8;
    const int id[2]={rows[min(r0,count-1)],rows[min(r1,count-1)]};
    const int qr[2]={id[0]/6,id[1]/6},h[2]={int(blockIdx.y)*6+id[0]%6,int(blockIdx.y)*6+id[1]%6};
    const bool valid[2]={r0<count,r1<count};
    const int nv[2]={valid[0]?visible(x,qr[0],kn):0,valid[1]?visible(x,qr[1],kn):0};
unsigned a[8][4] = {};
    #pragma unroll
    for (int kk=0;kk<8;++kk) {
        #pragma unroll
        for (int r=0;r<2;++r) if (valid[r]) {
            const BF* src=x.q+(qr[r]*x.hq+h[r])*D+kk*16+pair*2;
            a[kk][r]=pair_load(src);
            a[kk][r+2]=pair_load(src+8);
        }
    }
    float accum[64]={};
    float mx[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)}, den[2]={0,0};

    for(int base=0,i=0;base<stop;base+=T,++i){
        const int buf=i%NATIVE_DEPTH;
        stage_wait(stage_addr(ready+buf),(i/NATIVE_DEPTH)&1);
        float scores[T/2]={};
        async_fence();
        #pragma unroll
        for (int kk=0;kk<8;++kk) {
            const auto kd=descriptor(sk[buf]+(kk/4)*T*64+(kk%4)*16,16,1024);
            if constexpr (T==32) wg32<0>(scores,a[kk][0],a[kk][1],a[kk][2],a[kk][3],kd);
            if constexpr (T==64) wg64<0>(scores,a[kk][0],a[kk][1],a[kk][2],a[kk][3],kd);
        }
        async_wait();

        const bool full=GQA_MASK_FAST && base+T<=common;
        #pragma unroll
        for (int r=0;r<2;++r) {
            float local=-__int_as_float(0x7f800000);
            if(full) {
                #pragma unroll
                for(int j=0;j<T/8;++j) {
                    #pragma unroll
                    for(int u=0;u<2;++u) {
                        float& val=scores[j*4+r*2+u];
                        val*=Scale;
                        local=fmaxf(local,val);
                    }
                }
            } else {
            #pragma unroll
            for (int j=0;j<T/8;++j) {
                #pragma unroll
                for (int u=0;u<2;++u) {
                    const int n=j*8+pair*2+u;
                    float& val=scores[j*4+r*2+u];
                    val=base+n<nv[r]?val*Scale:-__int_as_float(0x7f800000);
                    local=fmaxf(local,val);
                }
            }
            }
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,1));
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,2));
            const float next=fmaxf(mx[r],local);
            const float safe=next==-__int_as_float(0x7f800000)?0.f:next;
            const float factor=local==-__int_as_float(0x7f800000)?1.f:__expf(mx[r]-safe);
            float sum=0;
            #pragma unroll
            for (int j=0;j<T/8;++j) {
                #pragma unroll
                for (int u=0;u<2;++u) {
                    float& val=scores[j*4+r*2+u];
                    val=__expf(val-safe);
                    sum+=val;
                }
            }
            sum+=__shfl_xor_sync(0xffffffff,sum,1);
            sum+=__shfl_xor_sync(0xffffffff,sum,2);
            den[r]=den[r]*factor+sum;
            mx[r]=next;
            #pragma unroll
            for (int j=0;j<16;++j) {
                accum[j*4+r*2]*=factor;
                accum[j*4+r*2+1]*=factor;
            }
        }

        async_fence();
        #pragma unroll
        for (int j=0;j<T/16;++j) {
            const auto vd=descriptor(sv[buf]+j*16*64,T*128,1024);
            const float* s=scores+j*8;
            wg128<1>(accum,pack_bf(s[0],s[1]),pack_bf(s[2],s[3]),
                          pack_bf(s[4],s[5]),pack_bf(s[6],s[7]),vd);
        }
        async_wait();
        if(!tid)asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0];"::"r"(stage_addr(free_buf+buf)):"memory");
    }
    #pragma unroll
    for (int r=0;r<2;++r) if(valid[r]) {
        const int out=qr[r]*x.hq+h[r];
        if (pair==0) x.lse[out]=den[r]?mx[r]+__logf(den[r]):-__int_as_float(0x7f800000);
        const float inv=den[r]?__fdividef(1.f,den[r]):0.f;
        #pragma unroll
        for(int j=0;j<16;++j) {
            const unsigned packed=pack_bf(accum[j*4+r*2]*inv,accum[j*4+r*2+1]*inv);
            *reinterpret_cast<unsigned*>(x.o+out*D+j*8+pair*2)=packed;
        }
    }

}
#endif
template<int T,int G>
__global__ __launch_bounds__(128*(G+1)) void grouped_selected(Inputs x,Quantized w,const __grid_constant__ NativeMaps maps){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int blocks=(RowWindow+64*G-1)/(64*G);
    const int wi=blockIdx.x/blocks,off=blockIdx.x%blocks*(64*G);
    const int slot=wi*x.hkv+blockIdx.y,rows=min(64*G,w.row_count[slot]-off);
    if(rows<=0)return;
    int local=wi,b=locate_window(x,local);
    extern __shared__ __align__(1024) BF buf[];
    native_groups<T,G>(x,w,b,w.row_map+slot*RowWindow+off,rows,buf,maps);
#endif
}
template<int T>
__global__ __launch_bounds__(128,3) void selected_prefill(Inputs x,Quantized w){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    const int wi=blockIdx.x/(RowWindow/64),offset=(blockIdx.x%(RowWindow/64))*64;
    const int slot=wi*x.hkv+blockIdx.y;
    const int count=min(64,w.row_count[slot]-offset);
    if(count<=0)return;
    int local=wi,b=locate_window(x,local);
    __shared__ __align__(1024) BF buf[4*T*D];
    prefill_hopper<T,false,true>(x,buf,0,w.row_map+slot*RowWindow+offset,count,b);
#endif
}

template <bool Transpose>
__device__ __forceinline__ void load_x4(const BF* ptr, unsigned (&a)[4]) {
    const unsigned sm=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(sm));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(sm));
    }
}

#ifndef STEP_K
#define STEP_K 32
#endif

template<int T>
__device__ __forceinline__ void copy_short(BF* target,const BF* source,int gh,int start,int n) {
    const int lane=threadIdx.x%32;
#if DECODE_PREFETCH==128
#define DECODE_CACHE ".L2::128B"
#elif DECODE_PREFETCH==64
#define DECODE_CACHE ".L2::64B"
#elif DECODE_PREFETCH==256
#define DECODE_CACHE ".L2::256B"
#else
#define DECODE_CACHE ""
#endif
    #pragma unroll
    for(int i=lane;i<T*D/8;i+=32) {
        const int r=i/16,d=i%16*8;
        const BF* ptr=source+(start+(r<n?r:0)*gh)*D+d;
        const unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(target+swizzle(r,d)));
        asm volatile("cp.async.cg.shared.global" DECODE_CACHE " [%0], [%1], 16, %2;"
                     ::"r"(address),"l"(ptr),"r"(r<n?16:0):"memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#undef DECODE_CACHE

template<int T>
__device__ __forceinline__ void copy_decode(BF* target,const BF* source,int gh,int start,int n) {
    const int lane=threadIdx.x%32;
#if DECODE_PREFETCH==128
#define DECODE_CACHE ".L2::128B"
#elif DECODE_PREFETCH==64
#define DECODE_CACHE ".L2::64B"
#elif DECODE_PREFETCH==256
#define DECODE_CACHE ".L2::256B"
#else
#define DECODE_CACHE ""
#endif
    const BF* from=source+static_cast<long long>(start)*D;
    if(n>=T && gh==8){
#if COPY_POLICY==2
        unsigned long long policy;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;" : "=l"(policy) : "f"(COPY_FRACTION));
#endif
        #pragma unroll
        for(int i=lane;i<T*D/8;i+=32){
            const int r=i/16,d=i%16*8;
            const unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(target+swizzle(r,d)));
            const BF* ptr=from+r*(8*D)+d;
#if COPY_POLICY==1
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;"::"r"(address),"l"(ptr):"memory");
#elif COPY_POLICY==2
            asm volatile("cp.async.cg.shared.global.L2::cache_hint" DECODE_CACHE " [%0],[%1],16,16,%2;"::"r"(address),"l"(ptr),"l"(policy):"memory");
#else
            asm volatile("cp.async.cg.shared.global" DECODE_CACHE " [%0],[%1],16;"::"r"(address),"l"(ptr):"memory");
#endif
        }
    }else{
    #pragma unroll
    for(int i=lane;i<T*D/8;i+=32) {
        const int r=i/16,d=i%16*8;
        const BF* ptr=source+(start+(r<n?r:0)*gh)*D+d;
        const unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(target+swizzle(r,d)));
        asm volatile("cp.async.cg.shared.global" DECODE_CACHE " [%0], [%1], 16, %2;"
                     ::"r"(address),"l"(ptr),"r"(r<n?16:0):"memory");
    }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#undef DECODE_CACHE

#ifndef GQA_SHORT_WIDTH
#define GQA_SHORT_WIDTH 32
#endif
#ifndef GQA_LONG_WIDTH
#define GQA_LONG_WIDTH 256
#endif
#ifndef GQA_MID_WIDTH
#define GQA_MID_WIDTH 128
#endif
__device__ __forceinline__ int split_width(int visible) {
#ifndef GQA_MID_CUTOFF
#define GQA_MID_CUTOFF 8192
#endif
    return visible<=1024?GQA_SHORT_WIDTH:(visible<=GQA_MID_CUTOFF?GQA_MID_WIDTH:GQA_LONG_WIDTH);
}

__device__ __forceinline__ BF* partial_pair(Workspace ws,int headslot,int tile,int d){
    const int inner=(d&~15)+2*(d&7)+(d>>3&1);
    if constexpr(PARTIAL_LAYOUT==0)
        return reinterpret_cast<BF*>(ws.value+(headslot*Slots+tile)*D)+inner;
    if constexpr(PARTIAL_LAYOUT==1)
        return reinterpret_cast<BF*>(ws.value+headslot*Slots*D)+tile*D+inner;
    if constexpr(PARTIAL_LAYOUT==2){
        const int grouped=headslot/6,head=headslot%6;
        return reinterpret_cast<BF*>(ws.value+grouped*6*Slots*D)+((tile*6+head)*D+inner);
    }else{
        const int grouped=headslot/6,head=headslot%6;
        return reinterpret_cast<BF*>(ws.value+grouped*6*Slots*D)+tile*8*D+(d/16*32+(d&7)*4+head/2)*4+2*(head%2)+(d>>3&1);
    }
}
template<int T>
__device__ __forceinline__ void evaluate_decode_tile(Inputs x,Workspace ws,int b,int q,int k0,
        int n,int width,int tile,int g,BF* sk,BF* sv,BF (*sp)[T+8]){
    const int lane=threadIdx.x%32,quad=lane/4,pair=lane%4;
    const int begin=tile*width,stop=min(n,begin+width);
    const int stride=x.hkv;
    copy_decode<T>(sk,x.k,stride,(k0+begin)*stride+g,stop-begin);
    copy_decode<T>(sv,x.v,stride,(k0+begin)*stride+g,stop-begin);
    unsigned qq[8][2]={};
    #pragma unroll
    for(int step=0;step<8;++step) {
        if(quad<6) {
            const BF* ptr=x.q+(q*x.hq+g*6+quad)*D+step*16+2*pair;
            qq[step][0]=pair_load(ptr);
            qq[step][1]=pair_load(ptr+8);
        }
    }
    float accum[8][4]={};
    float mx[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)},sum[2]={};
    for(int base=begin;base<stop;base+=T) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        float scores[T/16][4]={};
        #pragma unroll
        for(int j=0;j<T/16;++j) {
            #pragma unroll
            for(int step=0;step<8;++step) {
                unsigned a[4];
                const int kr=j*16+(lane&15),kd=step*16+(lane/16)*8;
                load_x4<false>(sk+swizzle(kr,kd),a);
                mma(scores[j],a[0],a[1],a[2],a[3],qq[step][0],qq[step][1]);
            }
        }
        const int next=base+T;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        if(next<stop) copy_decode<T>(sk,x.k,stride,(k0+next)*stride+g,stop-next);
        float fac[2];
        #pragma unroll
        for(int h=0;h<2;++h) {
            float local=-__int_as_float(0x7f800000);
            #pragma unroll
            for(int j=0;j<T/16;++j) {
                #pragma unroll
                for(int r=0;r<2;++r) {
                    float& z=scores[j][r*2+h];
                    z=base+j*16+r*8+quad<stop?z*Scale:-__int_as_float(0x7f800000);
                    local=fmaxf(local,z);
                }
            }
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,4));
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,8));
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,16));
            const float high=fmaxf(mx[h],local);
            fac[h]=__expf(mx[h]-high);
            float d=0;
            #pragma unroll
            for(int j=0;j<T/16;++j) {
                #pragma unroll
                for(int r=0;r<2;++r) {
                    const float v=__expf(scores[j][r*2+h]-high);
                    d+=v;
                    sp[pair*2+h][j*16+r*8+quad]=__float2bfloat16_rn(v);
                }
            }
            d+=__shfl_xor_sync(0xffffffff,d,4);
            d+=__shfl_xor_sync(0xffffffff,d,8);
            d+=__shfl_xor_sync(0xffffffff,d,16);
            sum[h]=sum[h]*fac[h]+d;
            mx[h]=high;
        }
        __syncwarp();
        #pragma unroll
        for(int j=0;j<8;++j) {
            #pragma unroll
            for(int l=0;l<4;++l) accum[j][l]*=fac[l%2];
            #pragma unroll
            for(int r=0;r<T;r+=16) {
                unsigned a[4];
                const int vr=r+(lane&7)+(lane/16)*8,vd=j*16+((lane&8)?8:0);
                load_x4<true>(sv+swizzle(vr,vd),a);
                const BF* pp=sp[quad]+r+2*pair;
                mma(accum[j],a[0],a[1],a[2],a[3],pair_load(pp),pair_load(pp+8));
            }
        }
        __syncwarp();
        if(next<stop) copy_decode<T>(sv,x.v,stride,(k0+next)*stride+g,stop-next);
    }
    if(pair<3) {
        #pragma unroll
        for(int h=0;h<2;++h) {
            const int head=g*6+pair*2+h;
            const int slot=(b*x.hq+head)*Slots+tile;
            if(quad==0) ws.stats[slot]=make_float2(mx[h],sum[h]);
            #pragma unroll
            for(int j=0;j<8;++j) {
                float* target=ws.value+slot*D;
                if(n<=1024) {
                    target[j*16+quad]=accum[j][h];
                    target[j*16+quad+8]=accum[j][h+2];
                } else {
                    BF* dest=partial_pair(ws,b*x.hq+head,tile,j*16+quad);
                    *reinterpret_cast<__nv_bfloat162*>(dest)=__floats2bfloat162_rn(accum[j][h],accum[j][h+2]);
                }
            }
        }
    }
}

template<int T>
__device__ __forceinline__ void evaluate_eight_heads(Inputs x,Workspace ws,int b,int q,int k0,
        int n,int width,int tile,int g,BF* sk,BF* sv,BF (*sp)[T+8]){
    const int lane=threadIdx.x%32,quad=lane/4,pair=lane%4;
    const int begin=tile*width,stop=min(n,begin+width);
    constexpr int stride=8;
    copy_decode<T>(sk,x.k,stride,(k0+begin)*stride+g,stop-begin);
    copy_decode<T>(sv,x.v,stride,(k0+begin)*stride+g,stop-begin);
    unsigned qq[8][2]={};
    #pragma unroll
    for(int step=0;step<8;++step) {
        if(quad<6) {
            const BF* ptr=x.q+(q*48+g*6+quad)*D+step*16+2*pair;
            qq[step][0]=pair_load(ptr);
            qq[step][1]=pair_load(ptr+8);
        }
    }
    float accum[8][4]={};
    float mx[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)},sum[2]={};
    for(int base=begin;base<stop;base+=T) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        float scores[T/16][4]={};
        #pragma unroll
        for(int j=0;j<T/16;++j) {
            #pragma unroll
            for(int step=0;step<8;++step) {
                unsigned a[4];
                const int kr=j*16+(lane&15),kd=step*16+(lane/16)*8;
                load_x4<false>(sk+swizzle(kr,kd),a);
                mma(scores[j],a[0],a[1],a[2],a[3],qq[step][0],qq[step][1]);
            }
        }
        const int next=base+T;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        if(next<stop) copy_decode<T>(sk,x.k,stride,(k0+next)*stride+g,stop-next);
        float fac[2];
        #pragma unroll
        for(int h=0;h<2;++h) {
            float local=-__int_as_float(0x7f800000);
            #pragma unroll
            for(int j=0;j<T/16;++j) {
                #pragma unroll
                for(int r=0;r<2;++r) {
                    float& z=scores[j][r*2+h];
                    z=base+j*16+r*8+quad<stop?z*Scale:-__int_as_float(0x7f800000);
                    local=fmaxf(local,z);
                }
            }
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,4));
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,8));
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,16));
            const float high=fmaxf(mx[h],local);
            fac[h]=__expf(mx[h]-high);
            float d=0;
            #pragma unroll
            for(int j=0;j<T/16;++j) {
                #pragma unroll
                for(int r=0;r<2;++r) {
                    const float v=__expf(scores[j][r*2+h]-high);
                    d+=v;
                    sp[pair*2+h][j*16+r*8+quad]=__float2bfloat16_rn(v);
                }
            }
            d+=__shfl_xor_sync(0xffffffff,d,4);
            d+=__shfl_xor_sync(0xffffffff,d,8);
            d+=__shfl_xor_sync(0xffffffff,d,16);
            sum[h]=sum[h]*fac[h]+d;
            mx[h]=high;
        }
        __syncwarp();
        #pragma unroll
        for(int j=0;j<8;++j) {
            #pragma unroll
            for(int l=0;l<4;++l) accum[j][l]*=fac[l%2];
            #pragma unroll
            for(int r=0;r<T;r+=16) {
                unsigned a[4];
                const int vr=r+(lane&7)+(lane/16)*8,vd=j*16+((lane&8)?8:0);
                load_x4<true>(sv+swizzle(vr,vd),a);
                const BF* pp=sp[quad]+r+2*pair;
                mma(accum[j],a[0],a[1],a[2],a[3],pair_load(pp),pair_load(pp+8));
            }
        }
        __syncwarp();
        if(next<stop) copy_decode<T>(sv,x.v,stride,(k0+next)*stride+g,stop-next);
    }
    if(pair<3) {
        #pragma unroll
        for(int h=0;h<2;++h) {
            const int head=g*6+pair*2+h;
            const int slot=(b*x.hq+head)*Slots+tile;
            if(quad==0) ws.stats[slot]=make_float2(mx[h],sum[h]);
            #pragma unroll
            for(int j=0;j<8;++j) {
                float* target=ws.value+slot*D;
                if(n<=1024) {
                    target[j*16+quad]=accum[j][h];
                    target[j*16+quad+8]=accum[j][h+2];
                } else {
                    BF* dest=partial_pair(ws,b*x.hq+head,tile,j*16+quad);
                    *reinterpret_cast<__nv_bfloat162*>(dest)=__floats2bfloat162_rn(accum[j][h],accum[j][h+2]);
                }
            }
        }
    }
}

template<int T>
__device__ __forceinline__ void decode_body(Inputs x,Workspace ws,int start,
                              BF* sk,BF* sv,BF (*sp)[T+8]) {
    const int g=blockIdx.y,lane=threadIdx.x%32;
#if PARALLEL_MAP
    int tile=start,b=0,q=0,k0=0,n=0,width=0;
    if(x.batch==1){
        q=x.cq[0];k0=x.ck[0];
        if(!x.decode[0]||x.cq[1]!=q+1)return;
        n=visible(x,q,x.ck[1]-k0);width=split_width(n);
        if(start>=(n+width-1)/width)return;
    }else{
        int supplied=0;
        if(lane<x.batch){
            q=x.cq[lane];k0=x.ck[lane];
            if(x.decode[lane] && x.cq[lane+1]==q+1){
                n=visible(x,q,x.ck[lane+1]-k0);width=split_width(n);
                supplied=(n+width-1)/width;
            }
        }
        int prefix=supplied;
        #pragma unroll
        for(int off=1;off<8;off*=2){
            int from=__shfl_up_sync(0xffffffff,prefix,off);
            if(lane>=off)prefix+=from;
        }
        const int begin=prefix-supplied;
        const unsigned owners=__ballot_sync(0xffffffff,lane<x.batch && start>=begin && start<prefix);
        if(!owners)return;
        b=__ffs(owners)-1;
        tile=start-__shfl_sync(0xffffffff,begin,b);
        q=__shfl_sync(0xffffffff,q,b);k0=__shfl_sync(0xffffffff,k0,b);
        n=__shfl_sync(0xffffffff,n,b);width=__shfl_sync(0xffffffff,width,b);
    }
#else
    int tile=start,b=0,q=0,k0=0,n=0,width=0;
    for (;b<x.batch;++b) {
        q=x.cq[b]; k0=x.ck[b];
        if (!x.decode[b] || x.cq[b+1]!=q+1) continue;
        n=visible(x,q,x.ck[b+1]-k0);
        width=split_width(n);
        const int tiles=(n+width-1)/width;
        if (tile<tiles) break;
        tile-=tiles;
    }
    if (b==x.batch) return;

#endif
    evaluate_decode_tile<T>(x,ws,b,q,k0,n,width,tile,g,sk,sv,sp);
}

template<int T,int W>
__global__ __launch_bounds__(32*W) void single_request_decode(Inputs x,Workspace ws){
    if(!x.decode[0])return;
    const int warp=threadIdx.x/32;
    constexpr int q=0,b=0,k0=0;
    const int n=visible(x,0,x.ck[1]),width=split_width(n);
    const int g=blockIdx.y,tile=blockIdx.x*W+warp;
    if(tile*width>=n)return;
    extern __shared__ __align__(128) BF mem[];
    BF* sk=mem+warp*(2*T*D+8*(T+8));BF* sv=sk+T*D;
    auto sp=reinterpret_cast<BF (*)[T+8]>(sv+T*D);
    evaluate_decode_tile<T>(x,ws,b,q,k0,n,width,tile,g,sk,sv,sp);
}
template<int T,int W>
__global__ __launch_bounds__(32*W) void single_known_keys(Inputs x,Workspace ws,int keys){
    if(!x.decode[0])return;
    const int warp=threadIdx.x/32;
    constexpr int q=0,b=0,k0=0;
    const int n=visible(x,0,keys),width=split_width(n);
    const int g=blockIdx.y,tile=blockIdx.x*W+warp;
    if(tile*width>=n)return;
    extern __shared__ __align__(128) BF mem[];
    BF* sk=mem+warp*(2*T*D+8*(T+8));BF* sv=sk+T*D;
    auto sp=reinterpret_cast<BF (*)[T+8]>(sv+T*D);
    if(x.hkv==8)evaluate_eight_heads<T>(x,ws,b,q,k0,n,width,tile,g,sk,sv,sp);
    else evaluate_decode_tile<T>(x,ws,b,q,k0,n,width,tile,g,sk,sv,sp);
}
template<int T>
__global__ __launch_bounds__(32) void decode_transpose(Inputs x, Workspace ws) {
    __shared__ __align__(16) BF sk[T*D],sv[T*D];
    __shared__ __align__(16) BF sp[8][T+8];
    decode_body<T>(x,ws,blockIdx.x,sk,sv,sp);
}

template<int T,int P>
__global__ __launch_bounds__(128,3) void fused_dispatch(Inputs x,Workspace ws,int pre_ctas) {
    extern __shared__ __align__(1024) BF scratch[];
    if(blockIdx.x<pre_ctas) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        prefill_hopper<P>(x,scratch);
#else
        attention_body<false,4>(x,ws);
#endif
        return;
    }
    constexpr int stride=2*T*D+8*(T+8);
    const int warp=threadIdx.x/32;
    BF* sk=scratch+warp*stride;
    BF* sv=sk+T*D;
    BF (*sp)[T+8]=reinterpret_cast<BF (*)[T+8]>(sv+T*D);
    decode_body<T>(x,ws,(blockIdx.x-pre_ctas)*4+warp,sk,sv,sp);
}
template<int T,int P>
__global__ __launch_bounds__(128,3) void decode_small(Inputs x,Workspace ws,int pre_ctas) {
    extern __shared__ __align__(1024) BF scratch[];
    if(blockIdx.x<pre_ctas) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        prefill_hopper<P,true>(x,scratch);
#else
        attention_body<false,4>(x,ws);
#endif
        return;
    }
    constexpr int stride=2*T*D+8*(T+8);
    const int warp=threadIdx.x/32;
    BF* sk=scratch+warp*stride;
    BF* sv=sk+T*D;
    BF (*sp)[T+8]=reinterpret_cast<BF (*)[T+8]>(sv+T*D);
    decode_body<T>(x,ws,(blockIdx.x-pre_ctas)*4+warp,sk,sv,sp);
}
__device__ __forceinline__ float warp_max(float x) {
    for (int d=16;d;d>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,d));
    return x;
}
__device__ __forceinline__ float warp_sum(float x) {
    for (int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}

#ifndef CANON_W
#define CANON_W 16
#endif
#ifndef CANON_D
#define CANON_D 32
#endif
template<int W,int DD>
__device__ __forceinline__ void canonical_short(Inputs x,int b,int g,int frag,BF* buf) {
    constexpr int T=32, SD=DD+8, len=T*D+T*SD+8*(T+8);
    const int q=x.cq[b];
    if(!x.decode[b] || x.cq[b+1]!=q+1)return;
    const int k0=x.ck[b], n=visible(x,q,x.ck[b+1]-k0), tiles=(n+31)/32;
    const int tid=threadIdx.x,warp=tid/32,lane=tid%32,quad=lane/4,pair=lane%4;
    BF* sk=buf+warp*len; BF* sv=sk+T*D; BF* sp=sv+T*SD;
    float* vals=reinterpret_cast<float*>(buf+W*len);
    float* maxs=vals+32*6*DD; float* sums=maxs+32*6;
    unsigned qq[8][2]={};
    #pragma unroll
    for(int k=0;k<8;++k) if(quad<6){
        const BF* src=x.q+(q*x.hq+g*6+quad)*D+k*16+pair*2;
        qq[k][0]=pair_load(src);qq[k][1]=pair_load(src+8);
    }
    for(int tile=warp;tile<tiles;tile+=W){
        const int base=tile*T;
        copy_short<T>(sk,x.k,x.hkv,(k0+base)*x.hkv+g,n-base);
        #pragma unroll
        for(int z=lane;z<T*DD/8;z+=32){
            const int r=z/(DD/8),d=z%(DD/8)*8;
            const BF* src=x.v+((k0+base+(base+r<n?r:0))*x.hkv+g)*D+frag*DD+d;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(sv+r*SD+d));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(base+r<n?16:0):"memory");
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;":::"memory");
        __syncwarp();
        float scores[2][4]={};
        #pragma unroll
        for(int j=0;j<2;++j){
            #pragma unroll
            for(int k=0;k<8;++k){
                unsigned a[4]; load_x4<false>(sk+swizzle(j*16+(lane&15),k*16+(lane/16)*8),a);
                mma(scores[j],a[0],a[1],a[2],a[3],qq[k][0],qq[k][1]);
            }
        }
        #pragma unroll
        for(int h=0;h<2;++h){
            float m=-__int_as_float(0x7f800000);
            #pragma unroll
            for(int j=0;j<2;++j){
                #pragma unroll
                for(int r=0;r<2;++r){
                    float& v=scores[j][2*r+h];
                    v=base+j*16+r*8+quad<n?v*Scale:-__int_as_float(0x7f800000);
                    m=fmaxf(m,v);
                }
            }
            #pragma unroll
            for(int d=4;d<=16;d*=2)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
            float den=0;
            #pragma unroll
            for(int j=0;j<2;++j){
                #pragma unroll
                for(int r=0;r<2;++r){
                    const float v=__expf(scores[j][2*r+h]-m);
                    den+=v; sp[(pair*2+h)*(T+8)+j*16+r*8+quad]=__float2bfloat16_rn(v);
                }
            }
            #pragma unroll
            for(int d=4;d<=16;d*=2)den+=__shfl_xor_sync(0xffffffff,den,d);
            if(!quad && pair<3){
                maxs[tile*6+pair*2+h]=m;
                sums[tile*6+pair*2+h]=den;
            }
        }
        asm volatile("cp.async.wait_group 0;":::"memory"); __syncwarp();
        #pragma unroll
        for(int j=0;j<DD/16;++j){
            float acc[4]={};
            #pragma unroll
            for(int r=0;r<T;r+=16){
                unsigned a[4];
                load_x4<true>(sv+(r+(lane&7)+(lane/16)*8)*SD+j*16+((lane&8)?8:0),a);
                const BF* pp=sp+quad*(T+8)+r+2*pair;
                mma(acc,a[0],a[1],a[2],a[3],pair_load(pp),pair_load(pp+8));
            }
            if(pair<3){
                #pragma unroll
                for(int h=0;h<2;++h){
                    float* out=vals+(tile*6+pair*2+h)*DD;
                    out[j*16+quad]=acc[h];out[j*16+quad+8]=acc[h+2];
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();
    for(int h=warp;h<6;h+=W){
        float m=lane<tiles?maxs[lane*6+h]:-__int_as_float(0x7f800000);
        float high=warp_max(m);
        const float w=lane<tiles?__expf(m-high):0.f;
        const float den=warp_sum(lane<tiles?w*sums[lane*6+h]:0.f);
        const float inv=den?__fdividef(1.f,den):0.f;
        const int dest=q*x.hq+g*6+h;
        if(lane==0 && frag==0)x.lse[dest]=den?high+__logf(den):-__int_as_float(0x7f800000);
        for(int k=0;k<DD;k+=32){
            float acc=0;
            for(int j=0;j<tiles;++j){
                const float weight=__shfl_sync(0xffffffff,w,j);
                if(lane+k<DD)acc=fmaf(weight,vals[(j*6+h)*DD+lane+k],acc);
            }
            if(lane+k<DD)x.o[dest*D+frag*DD+lane+k]=__float2bfloat16_rn(acc*inv);
        }
    }
}
template<int P>
__global__ __launch_bounds__(32*CANON_W) void canonical_entry(Inputs x,Workspace ws,int pre) {
    extern __shared__ __align__(1024) BF buf[];
    if(blockIdx.x<pre){
        if(threadIdx.x>=128)return;
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        prefill_hopper<P>(x,buf);
#else
        attention_body<false,4>(x,ws);
#endif
    }else{
        const int i=blockIdx.x-pre;
        canonical_short<CANON_W,CANON_D>(x,i/(D/CANON_D),blockIdx.y,i%(D/CANON_D),buf);
    }
}



#ifndef MERGE_W
#define MERGE_W 8
#endif
#ifndef MERGE_D
#define MERGE_D 32
#endif
template<int W,int DD>
__device__ __forceinline__ void reduce_tile(Inputs x,Workspace scratch,int b,int h,int frag) {
    const int tid=threadIdx.x;
    const int q=x.cq[b],nk=x.ck[b+1]-x.ck[b];
    if (!x.decode[b] || x.cq[b+1]-q!=1) return;
    const int nv=visible(x,q,nk),width=split_width(nv);
    const int n=(nv+width-1)/width;
    const int slot=(b*x.hq+h)*Slots;
    const float2* stats=scratch.stats+slot;
    const float* values=scratch.value+slot*D+frag*DD;
    __shared__ float weights[Slots], group[W], m, inv;
    __shared__ float parts[W*32/DD][DD];
#ifndef GQA_FAST_MERGE
#define GQA_FAST_MERGE 32
#endif
    if(n<=GQA_FAST_MERGE) {
        if(frag!=0) return;
        if(tid<32) {
            float maxval=-__int_as_float(0x7f800000);
            for(int i=tid;i<n;i+=32) maxval=fmaxf(maxval,stats[i].x);
            maxval=warp_max(maxval);
            float total=0;
            for(int i=tid;i<n;i+=32) {
                const float2 st=stats[i];
                const float w=__expf(st.x-maxval);
                weights[i]=w;
                total+=w*st.y;
            }
            total=warp_sum(total);
            if(tid==0) {
                inv=total?__fdividef(1.f,total):0.f;
                x.lse[q*x.hq+h]=total?maxval+__logf(total):-__int_as_float(0x7f800000);
            }
        }
        __syncthreads();
        if(tid<D) {
            float sum=0;
            for(int i=0;i<n;++i) sum=fmaf(weights[i],(nv<=1024?values[i*D+tid]:__bfloat162float(*partial_pair(scratch,b*x.hq+h,i,tid))),sum);
            x.o[(q*x.hq+h)*D+tid]=__float2bfloat16_rn(sum*inv);
        }
        return;
    }
    float high=-__int_as_float(0x7f800000);
    for (int j=tid;j<n;j+=32*W) high=fmaxf(high,stats[j].x);
    high=warp_max(high);
    if (tid%32==0) group[tid/32]=high;
    __syncthreads();
    float local=tid<W?group[tid]:-__int_as_float(0x7f800000);
    local=warp_max(local);
    if(tid==0) m=local;
    __syncthreads();
    float sum=0;
    for (int j=tid;j<n;j+=32*W) {
        const float2 st=stats[j];
        const float w=__expf(st.x-m);
        weights[j]=w;
        sum+=w*st.y;
    }
    sum=warp_sum(sum);
    if (tid%32==0) group[tid/32]=sum;
    __syncthreads();
    local=tid<W?group[tid]:0.f;
    local=warp_sum(local);
    if (tid==0) {
        inv=local?__fdividef(1.f,local):0.f;
        if(frag==0) x.lse[q*x.hq+h]=local?m+__logf(local):-__int_as_float(0x7f800000);
    }
    __syncthreads();
    const int d=tid%DD,r=tid/DD;
    float out=0;
    for(int j=r;j<n;j+=W*32/DD) out=fmaf(weights[j],(nv<=1024?values[j*D+d]:__bfloat162float(*partial_pair(scratch,b*x.hq+h,j,frag*DD+d))),out);
    parts[r][d]=out;
    __syncthreads();
    if(r==0) {
        #pragma unroll
        for(int j=1;j<W*32/DD;++j) out+=parts[j][d];
        x.o[(q*x.hq+h)*D+frag*DD+d]=__float2bfloat16_rn(out*inv);
    }
}
template<int W,int DD>
__device__ __forceinline__ void known_reduce(Inputs x,Workspace scratch,int keys,int h,int frag) {
    const int tid=threadIdx.x;
    const int q=0,b=0,nk=keys;if(!x.decode[0])return;
    const int nv=visible(x,q,nk),width=split_width(nv);
    const int n=(nv+width-1)/width;
    const int slot=(b*x.hq+h)*Slots;
    const float2* stats=scratch.stats+slot;
    const float* values=scratch.value+slot*D+frag*DD;
    __shared__ float weights[Slots], group[W], m, inv;
    __shared__ float parts[W*32/DD][DD];
#ifndef GQA_FAST_MERGE
#define GQA_FAST_MERGE 32
#endif
    if(n<=GQA_FAST_MERGE) {
        if(frag!=0) return;
        if(tid<32) {
            float maxval=-__int_as_float(0x7f800000);
            for(int i=tid;i<n;i+=32) maxval=fmaxf(maxval,stats[i].x);
            maxval=warp_max(maxval);
            float total=0;
            for(int i=tid;i<n;i+=32) {
                const float2 st=stats[i];
                const float w=__expf(st.x-maxval);
                weights[i]=w;
                total+=w*st.y;
            }
            total=warp_sum(total);
            if(tid==0) {
                inv=total?__fdividef(1.f,total):0.f;
                x.lse[q*x.hq+h]=total?maxval+__logf(total):-__int_as_float(0x7f800000);
            }
        }
        __syncthreads();
        if(tid<D) {
            float sum=0;
            for(int i=0;i<n;++i) sum=fmaf(weights[i],(nv<=1024?values[i*D+tid]:__bfloat162float(*partial_pair(scratch,b*x.hq+h,i,tid))),sum);
            x.o[(q*x.hq+h)*D+tid]=__float2bfloat16_rn(sum*inv);
        }
        return;
    }
    float high=-__int_as_float(0x7f800000);
    for (int j=tid;j<n;j+=32*W) high=fmaxf(high,stats[j].x);
    high=warp_max(high);
    if (tid%32==0) group[tid/32]=high;
    __syncthreads();
    float local=tid<W?group[tid]:-__int_as_float(0x7f800000);
    local=warp_max(local);
    if(tid==0) m=local;
    __syncthreads();
    float sum=0;
    for (int j=tid;j<n;j+=32*W) {
        const float2 st=stats[j];
        const float w=__expf(st.x-m);
        weights[j]=w;
        sum+=w*st.y;
    }
    sum=warp_sum(sum);
    if (tid%32==0) group[tid/32]=sum;
    __syncthreads();
    local=tid<W?group[tid]:0.f;
    local=warp_sum(local);
    if (tid==0) {
        inv=local?__fdividef(1.f,local):0.f;
        if(frag==0) x.lse[q*x.hq+h]=local?m+__logf(local):-__int_as_float(0x7f800000);
    }
    __syncthreads();
    const int d=tid%DD,r=tid/DD;
    float out=0;
    for(int j=r;j<n;j+=W*32/DD) out=fmaf(weights[j],(nv<=1024?values[j*D+d]:__bfloat162float(*partial_pair(scratch,b*x.hq+h,j,frag*DD+d))),out);
    parts[r][d]=out;
    __syncthreads();
    if(r==0) {
        #pragma unroll
        for(int j=1;j<W*32/DD;++j) out+=parts[j][d];
        x.o[(q*x.hq+h)*D+frag*DD+d]=__float2bfloat16_rn(out*inv);
    }
}
template<int W,int DD> __global__ void single_merge(Inputs x,Workspace ws,int keys){
    known_reduce<W,DD>(x,ws,keys,blockIdx.y,blockIdx.z);
}
template<int W,int DD> __global__ void merge(Inputs x,Workspace ws){
#if __CUDA_ARCH__>=900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    reduce_tile<W,DD>(x,ws,blockIdx.x,blockIdx.y,blockIdx.z);
}
template<int T,int P>
__global__ __launch_bounds__(128,2) void only_heavy(Inputs x,Workspace ws,Quantized w){
    extern __shared__ __align__(1024) BF buf[];
#if __CUDA_ARCH__>=900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    if(blockIdx.x<x.batch){
        int b=blockIdx.x,q=x.cq[b],nq=x.cq[b+1]-q,k=x.ck[b],nk=x.ck[b+1]-k;
        if(!nq || nk<QuantMin || (x.decode[b]&&nq==1))return;
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        int first=0;
        for(int j=0;j<b;++j){int n=x.cq[j+1]-x.cq[j]; if(!(x.decode[j]&&n==1))first+=(n*6+63)/64;}
        if(nk>=QuantMin){
            if(!threadIdx.x)w.req_mark[b*x.hkv+blockIdx.y]=make_uint2(~0u,~0u);
            __syncthreads();
        }
        if(nk>=QuantMin)for(int tile=0;tile<(nk+63)/64;++tile){prepare(x,w,b,k,nk,tile,buf);__syncthreads();}
        if(nk>=QuantMin){
            for(int j=0;j<nk/512;++j)check_region(x,w,b,k,j);
            __syncthreads();
        }
        const int tiles=(nq*6+63)/64;
        for(int t=first;t<first+tiles;++t){
            Inputs fallback=x;
            if(nk<QuantMin || prefill_fp8(x,w,t)){
                if(nk>=QuantMin)fallback.done=w.done;
                prefill_hopper<P>(fallback,buf,t);
            }
            __syncthreads();
        }
#endif
        return;
    }
}
template<int T,int P>
__global__ __launch_bounds__(128,2) void short_stage(Inputs x,Workspace ws,Quantized w){
    extern __shared__ __align__(1024) BF buf[];
#if __CUDA_ARCH__>=900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    if(blockIdx.x<x.batch){
        int b=blockIdx.x,q=x.cq[b],nq=x.cq[b+1]-q,k=x.ck[b],nk=x.ck[b+1]-k;
        if(!nq || (x.decode[b]&&nq==1))return;
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        int first=0;
        for(int j=0;j<b;++j){int n=x.cq[j+1]-x.cq[j]; if(!(x.decode[j]&&n==1))first+=(n*6+63)/64;}
        if(nk>=QuantMin){
            if(!threadIdx.x)w.req_mark[b*x.hkv+blockIdx.y]=make_uint2(~0u,~0u);
            __syncthreads();
        }
        if(nk>=QuantMin)for(int tile=0;tile<(nk+63)/64;++tile){prepare(x,w,b,k,nk,tile,buf);__syncthreads();}
        if(nk>=QuantMin){
            for(int j=0;j<nk/512;++j)check_region(x,w,b,k,j);
            __syncthreads();
        }
        const int tiles=(nq*6+63)/64;
        for(int t=first;t<first+tiles;++t){
            Inputs fallback=x;
            if(nk<QuantMin || prefill_fp8(x,w,t)){
                if(nk>=QuantMin)fallback.done=w.done;
                prefill_hopper<P>(fallback,buf,t);
            }
            __syncthreads();
        }
#endif
        return;
    }
    constexpr int stride=2*T*D+8*(T+8);
    int warp=threadIdx.x/32; BF* sk=buf+warp*stride;
    BF* sv=sk+T*D;auto sp=reinterpret_cast<BF (*)[T+8]>(sv+T*D);
    decode_body<T>(x,ws,(blockIdx.x-x.batch)*4+warp,sk,sv,sp);
}
template<int GroupCount>
__global__ __launch_bounds__(128*(GroupCount+1),GROUP_OCC) void multi_stage(Inputs x,Quantized w){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    const bool swapped=x.batch==1;
    const int head=swapped?blockIdx.x:blockIdx.y;
    const int tile=swapped?blockIdx.y:blockIdx.x;
    const int groups=swapped?gridDim.y:gridDim.x;
    const int ix=REVERSE_Q?groups-1-tile:tile;
    int rem=ix;
    for(int b=0;b<x.batch;++b){
        const int lo=x.cq[b],n=x.cq[b+1]-lo;
        const int count=x.decode[b]&&n==1?0:(n*6+GroupCount*64-1)/(GroupCount*64);
        if(rem>=count){rem-=count;continue;}
        if(w.req_mark[b*x.hkv+head].y==~0u)prefill_multi<true>(x,w,ix,head);
        else prefill_multi<false>(x,w,ix,head);
        return;
    }
#endif
}
template<int GroupCount>
__global__ __launch_bounds__(128*(GroupCount+1),2) void batched_stage(Inputs x,Quantized w){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    const bool swapped=x.batch==1;
    const int head=swapped?blockIdx.x:blockIdx.y;
    const int tile=swapped?blockIdx.y:blockIdx.x;
    const int groups=swapped?gridDim.y:gridDim.x;
    const int ix=REVERSE_Q?groups-1-tile:tile;
    int rem=ix;
    for(int b=0;b<x.batch;++b){
        const int lo=x.cq[b],n=x.cq[b+1]-lo;
        const int count=x.decode[b]&&n==1?0:(n*6+GroupCount*64-1)/(GroupCount*64);
        if(rem>=count){rem-=count;continue;}
        if(w.req_mark[b*x.hkv+head].y==~0u)prefill_batched<true>(x,w,ix,head);
        else prefill_batched<false>(x,w,ix,head);
        return;
    }
#endif
}
__global__ __launch_bounds__(128,FAST_OCC) void fast_stage(Inputs x,Quantized w){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    prefill_fp8(x,w,REVERSE_Q ? int(gridDim.x-1-blockIdx.x):int(blockIdx.x));
#endif
}


}

struct LaunchPlan {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaGraphNode_t attention_node{}, reduce_node{},heavy_node{};
    Inputs previous{};
    int previous_tiles=-1,previous_prefill=-1;
    bool disabled=false;int previous_keys=-1;

    ~LaunchPlan() {
        if(exec) cudaGraphExecDestroy(exec);
        if(graph) cudaGraphDestroy(graph);
    }

    template<int T,int P>
    bool launch(Inputs x, Workspace ws, int tiles, int pre, int shared,Quantized w,bool single=false,int midkeys=0) {
        if(disabled) return false;
        // The plan stores launch dimensions and pointer arguments only.
        // Both kernels read request boundaries, positions, flags and tensors on each launch.
        const bool unchanged=exec && previous_keys==midkeys && previous_tiles==tiles && previous_prefill==pre &&
            previous.q==x.q && previous.k==x.k && previous.v==x.v && previous.o==x.o &&
            previous.lse==x.lse && previous.cq==x.cq && previous.ck==x.ck &&
            previous.pos==x.pos && previous.decode==x.decode &&
            previous.hq==x.hq && previous.hkv==x.hkv && previous.batch==x.batch;
        if(!unchanged){
            void* args[]={&x,&ws,&pre};
            void* reduce_args[]={&x,&ws};
            cudaKernelNodeParams attention{},reduce{},heavy{};
            void* hargs[]={&x,&ws,&w};
            heavy.func=reinterpret_cast<void*>(only_heavy<T,P>);
            heavy.gridDim=dim3(x.batch,x.hkv);heavy.blockDim=dim3(128);
            heavy.sharedMemBytes=shared;heavy.kernelParams=hargs;
            attention.func=reinterpret_cast<void*>(decode_small<T,P>);
            attention.gridDim=dim3(pre+(tiles+3)/4,x.hkv);
            attention.blockDim=dim3(128);
            attention.sharedMemBytes=shared;
            attention.kernelParams=args;
            if(single){
                constexpr int W=SINGLE_W;
                attention.func=reinterpret_cast<void*>(single_request_decode<T,W>);
                attention.kernelParams=reduce_args;
                attention.gridDim=dim3((tiles+W-1)/W,x.hkv);
                attention.blockDim=dim3(32*W);
                attention.sharedMemBytes=W*(2*T*D+8*(T+8))*sizeof(BF);
            }
            reduce.func=reinterpret_cast<void*>(merge<MERGE_W,MERGE_D>);
            reduce.gridDim=dim3(x.batch,x.hq,D/MERGE_D);
            reduce.blockDim=dim3(32*MERGE_W);
            reduce.kernelParams=reduce_args;
            void* midargs[]={&x,&ws,&midkeys};
            if(midkeys){
                attention.func=(void*)single_known_keys<T,MID_W>;attention.kernelParams=midargs;
                attention.gridDim=dim3((tiles+MID_W-1)/MID_W,x.hkv);attention.blockDim=dim3(32*MID_W);
                attention.sharedMemBytes=MID_W*(2*T*D+8*(T+8))*sizeof(BF);
                if constexpr(SOLO_MERGE){reduce.func=(void*)single_merge<MERGE_W,MERGE_D>;reduce.kernelParams=midargs;}
            }
            cudaError_t status;
            if(!exec){
                status=cudaGraphCreate(&graph,0);
                if(status==cudaSuccess)status=cudaGraphAddKernelNode(&attention_node,graph,nullptr,0,&attention);
                if(status==cudaSuccess && x.batch>1){
                    status=cudaGraphAddKernelNode(&reduce_node,graph,nullptr,0,&reduce);
                    if(status==cudaSuccess){
                        cudaGraphEdgeData edge{};
                        edge.type=cudaGraphDependencyTypeProgrammatic;
                        edge.from_port=cudaGraphKernelNodePortLaunchCompletion;
#if CUDART_VERSION>=13000
                        status=cudaGraphAddDependencies(graph,&attention_node,&reduce_node,&edge,1);
#else
                        status=cudaGraphAddDependencies_v2(graph,&attention_node,&reduce_node,&edge,1);
#endif
                    }
                }else if(status==cudaSuccess){
                    status=cudaGraphAddKernelNode(&reduce_node,graph,&attention_node,1,&reduce);
                }
                if(status==cudaSuccess)status=cudaGraphAddKernelNode(&heavy_node,graph,HEAVY_AFTER?&attention_node:nullptr,HEAVY_AFTER?1:0,&heavy);
                if(status==cudaSuccess)status=cudaGraphInstantiate(&exec,graph,0);
            }else{
                status=cudaGraphExecKernelNodeSetParams(exec,attention_node,&attention);
                if(status==cudaSuccess)status=cudaGraphExecKernelNodeSetParams(exec,reduce_node,&reduce);
                if(status==cudaSuccess)status=cudaGraphExecKernelNodeSetParams(exec,heavy_node,&heavy);
            }
            if(status!=cudaSuccess){disabled=true;return false;}
            previous=x;previous_keys=midkeys;previous_tiles=tiles;previous_prefill=pre;
        }
        return cudaGraphLaunch(exec,0)==cudaSuccess;
    }
};


struct LargePlan{
    cudaGraph_t graph{};cudaGraphExec_t run{};
    Inputs prev{};int nq=-1,nk=-1;
    cudaGraphNode_t clear{},quant{},scan{},groups{},collect{},selected{},dc{},reduce{};
    bool failed=false;
    ~LargePlan(){if(run)cudaGraphExecDestroy(run);if(graph)cudaGraphDestroy(graph);}
    bool launch(Inputs x,Workspace ws,Quantized w,int qn,int kn,int ndec){
        if(failed)return false;
        bool pure=x.batch==1&&qn>1;
        bool unchanged=run&&nq==qn&&nk==kn&&x.batch==prev.batch&&x.hq==prev.hq&&x.hkv==prev.hkv&&
                  x.q==prev.q&&x.k==prev.k&&x.v==prev.v&&x.o==prev.o&&x.lse==prev.lse&&
                  x.cq==prev.cq&&x.ck==prev.ck&&x.pos==prev.pos&&x.decode==prev.decode;
        if(!unchanged){
            cudaError_t st=cudaSuccess;
            if(!run)st=cudaGraphCreate(&graph,0);
            auto node=[&](cudaGraphNode_t &n,void* fn,dim3 grid,dim3 block,size_t sm,void** args,cudaGraphNode_t* dep){
                if(st!=cudaSuccess)return;
                cudaKernelNodeParams par{};par.func=fn;par.gridDim=grid;par.blockDim=block;
                par.sharedMemBytes=sm;par.kernelParams=args;
                st=run?cudaGraphExecKernelNodeSetParams(run,n,&par):cudaGraphAddKernelNode(&n,graph,dep,dep?1:0,&par);
            };
            void* qargs[]={&x,&w};void* dargs[]={&x,&ws};
            if(!pure && true)node(dc,(void*)decode_transpose<STEP_K>,dim3(ndec,x.hkv),32,0,dargs,nullptr);
            cudaMemsetParams mm{};mm.dst=w.req_mark;mm.value=255;mm.elementSize=1;mm.width=x.batch*x.hkv*sizeof(uint2);mm.height=1;
            if(st==cudaSuccess)st=run?cudaGraphExecMemsetNodeSetParams(run,clear,&mm):cudaGraphAddMemsetNode(&clear,graph,nullptr,0,&mm);
            node(quant,(void*)quantize_kv,dim3((kn+63)/64+x.batch,x.hkv),128,0,qargs,&clear);
            node(scan,(void*)scan_bias_regions,dim3(kn/512+1,x.hkv),128,0,qargs,&quant);
            if(!pure && false)node(dc,(void*)decode_transpose<STEP_K>,dim3(ndec,x.hkv),32,0,dargs,nullptr);
            constexpr int bs=16384*2+(2+32/4)*16*128*2;
            static const bool can_batches=cudaFuncSetAttribute(batched_stage<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,bs)==cudaSuccess;
            if(x.batch>=3 && qn>=384 && can_batches){
                int ng=(qn*6+127)/128+x.batch-1;
                node(groups,(void*)batched_stage<2>,dim3(ng,x.hkv),384,bs,qargs,&scan);
            }else{
            const int ng=(qn*6+GROUPS_PER*64-1)/(GROUPS_PER*64)+x.batch-1;
            node(groups,(void*)multi_stage<GROUPS_PER>,pure?dim3(x.hkv,ng):dim3(ng,x.hkv),128*(GROUPS_PER+1),FAST_SHARED,qargs,&scan);
            }
            const int nw=(qn*6+RowWindow-1)/RowWindow+x.batch-1;
            node(collect,(void*)collect_rows,dim3(nw,x.hkv),256,0,qargs,&groups);
            constexpr int ns=2*64*D*sizeof(BF)*NATIVE_DEPTH;
            static const bool can_native=cudaFuncSetAttribute(grouped_selected<64,NATIVE_GROUPS>,cudaFuncAttributeMaxDynamicSharedMemorySize,ns)==cudaSuccess;
            const auto* map=USE_GROUP_NATIVE && !pure && can_native?native_maps<64>(x.k,x.v,kn,x.hkv):nullptr;
            if(map){
                void* args[]={&x,&w,const_cast<NativeMaps*>(map)};
                constexpr int units=(RowWindow+64*NATIVE_GROUPS-1)/(64*NATIVE_GROUPS);
                node(selected,(void*)grouped_selected<64,NATIVE_GROUPS>,dim3(nw*units,x.hkv),128*(NATIVE_GROUPS+1),ns,args,&collect);
            }else
            node(selected,(void*)selected_prefill<64>,dim3(nw*(RowWindow/64),x.hkv),128,0,qargs,&collect);
            if(!pure && false)node(dc,(void*)decode_transpose<STEP_K>,dim3(ndec,x.hkv),32,0,dargs,nullptr);
            if(!pure)node(reduce,(void*)merge<MERGE_W,MERGE_D>,dim3(x.batch,x.hq,D/MERGE_D),32*MERGE_W,0,dargs,&dc);
            if(!run&&st==cudaSuccess)st=cudaGraphInstantiate(&run,graph,0);
            if(st!=cudaSuccess){failed=true;return false;}
            prev=x;nq=qn;nk=kn;
        }
        return cudaGraphLaunch(run,0)==cudaSuccess;
    }
};
static int max_decode_tiles(int keys,int batch){
    struct Key{int keys=-1,batch=-1,tiles=0;};
    static thread_local Key last;
    if(last.keys==keys && last.batch==batch)return last.tiles;
    int result=1;
    for(int short_count=0;short_count<=batch;++short_count){
        for(int medium_count=0;medium_count<=batch-short_count;++medium_count){
            const int long_count=batch-short_count-medium_count;
            int rest=keys;
            const int small=min(rest,1024*short_count);rest-=small;
            const int middle=min(rest,GQA_MID_CUTOFF*medium_count);rest-=middle;
            const int large=min(rest,65536*long_count);
            // Widths are ordered from smallest to largest. The fractional relaxation
            // bounds the sum, and each request accounts for its own rounded-up tile.
            const double upper=double(small)/GQA_SHORT_WIDTH+double(middle)/GQA_MID_WIDTH+double(large)/GQA_LONG_WIDTH
                +short_count*(1.-1./GQA_SHORT_WIDTH)+medium_count*(1.-1./GQA_MID_WIDTH)+long_count*(1.-1./GQA_LONG_WIDTH);
            const int caps=short_count*((1024+GQA_SHORT_WIDTH-1)/GQA_SHORT_WIDTH)
                          +medium_count*((GQA_MID_CUTOFF+GQA_MID_WIDTH-1)/GQA_MID_WIDTH)
                          +long_count*((65536+GQA_LONG_WIDTH-1)/GQA_LONG_WIDTH);
            result=max(result,min(caps,int(upper+1.e-8)));
        }
    }
    last={keys,batch,result};return result;
}

extern "C" void solution(const BF* q, const BF* k, const BF* v,
                         const int* cq, const int* ck, const int* pos, const int* decode,
                         BF* o, float* lse, int batch, int total_q, int total_k,
                         int hq, int hkv, int d) {
    if (total_q == 0) return;
    static Workspace workspace=[] {
        Workspace result{};
        const size_t slots=7*48*Slots;
        cudaMalloc(&result.value,slots*D*sizeof(float));
        cudaMalloc(&result.stats,slots*sizeof(float2));
        return result;
    }();
    const Inputs x{q,k,v,cq,ck,pos,decode,o,lse,batch,hq,hkv};

#ifndef PREFILL_TILE
#define PREFILL_TILE 64
#endif
#ifndef GQA_FUSED_LIMIT
#define GQA_FUSED_LIMIT 32
#endif
    constexpr int width=GQA_MID_WIDTH<GQA_LONG_WIDTH?GQA_MID_WIDTH:GQA_LONG_WIDTH;
    int decode_ctas=(total_k+width-1)/width+batch*(2+1024/GQA_SHORT_WIDTH);
    if(batch==1) {
        const int short_tasks=(min(total_k,1024)+GQA_SHORT_WIDTH-1)/GQA_SHORT_WIDTH;
        const int mid_tasks=(min(total_k,GQA_MID_CUTOFF)+GQA_MID_WIDTH-1)/GQA_MID_WIDTH;
        const int long_tasks=(total_k+GQA_LONG_WIDTH-1)/GQA_LONG_WIDTH;
        decode_ctas=max(1,max(short_tasks,max(mid_tasks,long_tasks)));
    } else {
        decode_ctas=min(decode_ctas,(total_k+GQA_SHORT_WIDTH-1)/GQA_SHORT_WIDTH+batch-1);
    }
    if(batch>1)decode_ctas=min(decode_ctas,max_decode_tiles(total_k,batch));
    const int prefill_ctas=(total_q+7)/8+batch;
    constexpr int decode_shared=4*(2*STEP_K*D+8*(STEP_K+8))*sizeof(BF);
    constexpr int prefill_shared=4*PREFILL_TILE*D*sizeof(BF);
    constexpr int shared=decode_shared>prefill_shared?decode_shared:prefill_shared;
#ifndef GQA_CARVEOUT
#define GQA_CARVEOUT 100
#endif
    static const bool fused_ok=[] {
        if constexpr(GQA_CARVEOUT>=0) {
            cudaFuncSetAttribute(fused_dispatch<STEP_K,PREFILL_TILE>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,GQA_CARVEOUT);
            cudaFuncSetAttribute(prefill<PREFILL_TILE>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,GQA_CARVEOUT);
            cudaFuncSetAttribute(decode_transpose<STEP_K>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,GQA_CARVEOUT);
        }
        return cudaFuncSetAttribute(fused_dispatch<STEP_K,PREFILL_TILE>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,shared)==cudaSuccess;
    }();
    if(total_q<=32 && total_k<=1024) {
        constexpr int storage=CANON_W*(32*D+32*(CANON_D+8)+8*40)*2+(32*6*CANON_D+32*12)*4;
        constexpr int bytes=storage>prefill_shared?storage:prefill_shared;
        static const bool ok=cudaFuncSetAttribute(canonical_entry<PREFILL_TILE>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)==cudaSuccess;
        if(ok) {
            canonical_entry<PREFILL_TILE><<<dim3(prefill_ctas+batch*(D/CANON_D),hkv),32*CANON_W,bytes>>>(x,workspace,prefill_ctas);
            return;
        }
    }
    if(total_k>=QuantMin){
        static Quantized w=[] {
            Quantized z{};
            const size_t bytes=(262144+64*7)*8*128ull;
            cudaMalloc(&z.k,bytes);
            cudaMalloc(&z.v,bytes);
            cudaMalloc(&z.done,8196*48);
            constexpr int windows=(8196*6+RowWindow-1)/RowWindow+7;
            cudaMalloc(&z.row_map,windows*8*RowWindow*sizeof(int));
            cudaMalloc(&z.row_count,windows*8*sizeof(int));
            cudaMalloc(&z.tile_error,(262144/64+8)*8*D*sizeof(float2));
            cudaMalloc(&z.noise,7*8*sizeof(float2));
            cudaMalloc(&z.wide,(262144/64+8)*8*sizeof(uint2));
            cudaMalloc(&z.req_mark,7*8*sizeof(uint2));
            return z;
        }();
        static const bool ok=[]{
            int dev=0;cudaDeviceProp prop{};cudaGetDevice(&dev);cudaGetDeviceProperties(&prop,dev);
            return prop.major==9 &&
              cudaFuncSetAttribute(short_stage<STEP_K,PREFILL_TILE>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared)==cudaSuccess &&
              cudaFuncSetAttribute(multi_stage<GROUPS_PER>,cudaFuncAttributeMaxDynamicSharedMemorySize,FAST_SHARED)==cudaSuccess;
        }();
        if(ok){
            if(total_q<=GQA_FUSED_LIMIT){
                static const bool can_plan=[]{
                    cudaFuncSetAttribute(decode_small<STEP_K,PREFILL_TILE>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
                    cudaFuncSetAttribute(only_heavy<STEP_K,PREFILL_TILE>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
                    return cudaFuncSetAttribute(decode_small<STEP_K,PREFILL_TILE>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared)==cudaSuccess &&
                           cudaFuncSetAttribute(only_heavy<STEP_K,PREFILL_TILE>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared)==cudaSuccess;
                }();
                if(batch==1 && total_q==1 && total_k>=QuantMin && total_k<32768){
                    constexpr int bytes=MID_W*(2*STEP_K*D+8*(STEP_K+8))*sizeof(BF);
                    static const bool ok_mid=cudaFuncSetAttribute(single_known_keys<STEP_K,MID_W>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)==cudaSuccess;
                    static thread_local LaunchPlan mid;
                    if(ok_mid && can_plan && mid.launch<STEP_K,PREFILL_TILE>(x,workspace,decode_ctas,prefill_ctas,shared,w,false,total_k))return;
                }
                if(batch==1 && total_q==1 && total_k>=32768){
                    constexpr int bytes=SINGLE_W*(2*STEP_K*D+8*(STEP_K+8))*sizeof(BF);
                    static const bool ok_single=cudaFuncSetAttribute(single_request_decode<STEP_K,SINGLE_W>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)==cudaSuccess;
                    static thread_local LaunchPlan singleton;
                    if(ok_single && can_plan && singleton.launch<STEP_K,PREFILL_TILE>(
                       x,workspace,decode_ctas,prefill_ctas,shared,w,true))return;
                }
                static thread_local LaunchPlan plan;
                if(can_plan && plan.launch<STEP_K,PREFILL_TILE>(x,workspace,decode_ctas,prefill_ctas,shared,w))return;
                short_stage<STEP_K,PREFILL_TILE><<<dim3(batch+(decode_ctas+3)/4,hkv),128,shared>>>(x,workspace,w);
            }else{
                const bool pure=batch==1 && total_q>1;
                static thread_local LargePlan single_graph,mixed_graph;
                if((pure?single_graph:mixed_graph).launch(x,workspace,w,total_q,total_k,decode_ctas))return;

                if(!pure)decode_transpose<STEP_K><<<dim3(decode_ctas,hkv),32>>>(x,workspace);
                cudaMemsetAsync(w.req_mark,255,batch*hkv*sizeof(uint2));
                quantize_kv<<<dim3((total_k+63)/64+batch,hkv),128>>>(x,w);
                scan_bias_regions<<<dim3(total_k/512+1,hkv),128>>>(x,w);
                const int pre=(total_q*6+63)/64+batch-1;
                const int groups=(total_q*6+GROUPS_PER*64-1)/(GROUPS_PER*64)+batch-1;
                constexpr int batched_smem=16384*2+(2+32/4)*16*128*2;
                if(batch>=3 && total_q>=384){
                    static const bool can_batch=cudaFuncSetAttribute(batched_stage<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,batched_smem)==cudaSuccess;
                    if(can_batch){
                        const int grid=(total_q*6+127)/128+batch-1;
                        batched_stage<2><<<dim3(grid,hkv),384,batched_smem>>>(x,w);
                    }else multi_stage<GROUPS_PER><<<dim3(groups,hkv),128*(GROUPS_PER+1),FAST_SHARED>>>(x,w);
                }else
                multi_stage<GROUPS_PER><<<(batch==1?dim3(hkv,groups):dim3(groups,hkv)),128*(GROUPS_PER+1),FAST_SHARED>>>(x,w);
                const int windows=(total_q*6+RowWindow-1)/RowWindow+batch-1;
                collect_rows<<<dim3(windows,hkv),256>>>(x,w);
                selected_prefill<PREFILL_TILE><<<dim3(windows*(RowWindow/64),hkv),128>>>(x,w);
                if(pure)return;
            }
            if(total_q<=GQA_FUSED_LIMIT){
                cudaLaunchAttribute attr{};
                attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed=1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim=dim3(batch,hq,D/MERGE_D);cfg.blockDim=dim3(32*MERGE_W);
                cfg.attrs=&attr;cfg.numAttrs=1;
                cudaLaunchKernelEx(&cfg,merge<MERGE_W,MERGE_D>,x,workspace);
            }else merge<MERGE_W,MERGE_D><<<dim3(batch,hq,D/MERGE_D),32*MERGE_W>>>(x,workspace);
            return;
        }
    }
    if(batch==1 && total_q>1){
        prefill<PREFILL_TILE><<<dim3(prefill_ctas,hkv),128>>>(x,workspace);
        return;
    }
    if(fused_ok && total_q<=GQA_FUSED_LIMIT) {
        const dim3 grid(prefill_ctas+(decode_ctas+3)/4,hkv);
        fused_dispatch<STEP_K,PREFILL_TILE><<<grid,128,shared>>>(x,workspace,prefill_ctas);
    } else {
        decode_transpose<STEP_K><<<dim3(decode_ctas,hkv),32>>>(x,workspace);
        prefill<PREFILL_TILE><<<dim3(prefill_ctas,hkv),128>>>(x,workspace);
    }
    merge<MERGE_W,MERGE_D><<<dim3(batch,hq,D/MERGE_D),32*MERGE_W>>>(x,workspace);
}
