#define DWIN 2
#define ORDERK 1
#define JSTR 1024
#define JWIDTH 4
#define JORDER 2
#define JPRIO 4
#define KTILES 2
#define OUTMODE 0
#define PC_STRIPE 1536
#define PC_WIDTH 3
#define FUSEPRE 1
#define FASTSHORT 0
#ifndef ORDERK
#define ORDERK 1
#endif
#define SEL 256
#define SHIFTS 1
#define MAXRANK 30
#ifndef OUTMODE
#define OUTMODE 1
#endif
#ifndef PC_BINS
#define PC_BINS 384
#endif
#ifndef P_STRIPE
#define P_STRIPE 1024
#endif
#ifndef PC_STRIPE
#define PC_STRIPE 1024
#endif
#ifndef P_WIDTH
#define P_WIDTH 3
#endif
#ifndef PC_WIDTH
#define PC_WIDTH 3
#endif
#define CHUNK 2048
#define SUBRANK 30
#ifndef ROWS_PER
#define ROWS_PER 512
#endif
#ifndef PIPE_WIDTH
#define PIPE_WIDTH 2
#endif
#ifndef ORDERED
#define ORDERED 1
#endif
#ifndef PRIORITY
#define PRIORITY 1
#endif
#ifndef QUERY
#define QUERY 8
#endif
#ifndef KTILES
#define KTILES 4
#endif
#ifndef SEL
#define SEL 512
#endif
#define NSTAGE 3
#define PIPE 1
#define SG 1
#define GROUP 4
#define COMMON_SCALE 0
#define QCHOICE 5
#define KCHOICE 8
#define DEPTH 2
#define ROT_BF 0
#define NORM_BF 1
#define DIRECT4 1
#define HALF_NORM 1
#define GROUP 4
#define MINBLOCKS 4
#define CACHE 3
#ifndef DEPTH
#define DEPTH 1
#endif
#ifndef PN
#define PN 128
#endif
#ifndef DSPLIT
#define DSPLIT 16
#endif
#ifndef QCUT
#define QCUT 3072
#endif
#ifndef QG
#define QG 768
#endif
#ifndef TUNE
#define TUNE 1
#endif
#ifndef ALSO_P
#define ALSO_P 1
#endif
#ifndef EXACT
#define EXACT 32
#endif
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <cuda.h>
struct MatrixMap {
    CUtensorMap value{};
    const void* last=nullptr;
    int m=0,n=0,v=0;
    void set(const void* ptr,int rows,int cols,int tile_rows) {
        if(last==ptr && m==rows && n==cols && v==tile_rows)return;
        static decltype(&cuTensorMapEncodeTiled) fn=nullptr;
        if(!fn) cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&fn,12000,0);
        cuuint64_t shape[]={cuuint64_t(cols),cuuint64_t(rows)}, stride[]={cuuint64_t(cols*2)};
        cuuint32_t tile[]={64u,(unsigned)tile_rows},one[]={1,1};
        fn(&value,CU_TENSOR_MAP_DATA_TYPE_UINT16,2,(void*)ptr,shape,stride,tile,one,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        last=ptr;m=rows;n=cols;v=tile_rows;
    }
};
__device__ __forceinline__ unsigned sa(const void* a){return __cvta_generic_to_shared(a);}
__device__ __forceinline__ void init_bar(unsigned long long* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(sa(bar)):"memory");
}
__device__ __forceinline__ void load_tma(const CUtensorMap* map,void* dst,int col,int row,unsigned long long* bar){
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"::"r"(sa(dst)),"l"(map),"r"(col),"r"(row),"r"(sa(bar)):"memory");
}
__device__ __forceinline__ void tma_expect(unsigned long long* bar,unsigned bytes){
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(sa(bar)),"r"(bytes):"memory");
}
__device__ __forceinline__ void wait_bar(unsigned long long* bar,int phase){
    asm volatile("{ .reg .pred p; L_W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra.uni L_W; }"::"r"(sa(bar)),"r"(phase):"memory");
}


using bf = __nv_bfloat16;
namespace wm = nvcuda::wmma;

__global__ void contiguous(int* out, int tq, int tc) {
    int row=blockIdx.x, pos=tc+row%tq;
    for(int i=threadIdx.x;i<2176;i+=blockDim.x) out[row*2176+i]=i<=pos?i:-1;
}

// Four warps compute a 64 x 64 output tile. All inputs have K=3072.
template<int Split> __global__ void project(const bf* x, const bf* wq, const bf* wk, float* y, int rows, int width) {
    __shared__ __align__(32) bf a[64][40], b[64][40];
    __shared__ __align__(32) float tile[64][64];
    int lane=threadIdx.x, warp=lane/32, i0=blockIdx.y*64,j0=blockIdx.x*64;
    const bf *w=j0<1024 ? wq+j0*3072 : wk+(j0-1024)*3072;
    wm::fragment<wm::accumulator,16,16,16,float> acc[2][2];
    #pragma unroll
    for(int i=0;i<2;i++) for(int j=0;j<2;j++) wm::fill_fragment(acc[i][j],0.f);
    for(int k=blockIdx.z*(3072/Split);k<(blockIdx.z+1)*(3072/Split);k+=32) {
        #pragma unroll
        for(int p=0;p<2;p++) {
            int z=p*128+lane,r=z/4,c=(z%4)*8;
            ((int4*)a[r])[c/8]=(i0+r<rows)?*(const int4*)(x+(i0+r)*3072+k+c):make_int4(0,0,0,0);
            ((int4*)b[r])[c/8]=*(const int4*)(w+r*3072+k+c);
        }
        __syncthreads();
        #pragma unroll
        for(int dk=0;dk<32;dk+=16) {
            wm::fragment<wm::matrix_a,16,16,16,bf,wm::row_major> af[2];
            wm::fragment<wm::matrix_b,16,16,16,bf,wm::col_major> wf[2];
            #pragma unroll
            for(int i=0;i<2;i++) {
                wm::load_matrix_sync(af[i],&a[(warp/2)*32+i*16][dk],40);
                wm::load_matrix_sync(wf[i],&b[(warp%2)*32+i*16][dk],40);
            }
            #pragma unroll
            for(int i=0;i<2;i++) for(int j=0;j<2;j++) wm::mma_sync(acc[i][j],af[i],wf[j],acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<2;i++) for(int j=0;j<2;j++)
        wm::store_matrix_sync(&tile[warp/2*32+i*16][warp%2*32+j*16],acc[i][j],64,wm::mem_row_major);
    __syncthreads();
    for(int z=lane;z<1024;z+=128) {
        int r=z/16,c=z%16*4;
        if(i0+r<rows) *(float4*)(y+(blockIdx.z*rows+i0+r)*width+j0+c)=*(float4*)&tile[r][c];
    }
}

__device__ __forceinline__ float wsum(float v) {
    #pragma unroll
    for(int step=16;step;step>>=1) v+=__shfl_xor_sync(0xffffffff,v,step);
    return v;
}

template<bool Key>
__global__ void prepare(const float* proj,const bf* cache,const bf* weight,half* dest,
                        int tq,int tc,int width,int per_batch,int logical) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32, idx=blockIdx.x*8+warp;
    if(idx>=logical) return;
    int batch=blockIdx.y,pos=Key?4*idx:tc+idx/8;
    float v[4],ss=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int d=lane+j*32;
        if(Key) {
            float s=0;
            #pragma unroll
            for(int t=0;t<4;t++) {
                int tok=pos+t;
                s+=tok<tc?__bfloat162float(cache[(batch*tc+tok)*128+d]):proj[((batch*tq+tok-tc)*width)+1024+d];
            }
            v[j]=__bfloat162float(__float2bfloat16_rn(s*0.25f));
        } else v[j]=proj[(batch*tq+idx/8)*width+(idx%8)*128+d];
        ss+=v[j]*v[j];
    }
    float inv=rsqrtf(wsum(ss)*(1.f/128)+1.e-5f);
    #pragma unroll
    for(int j=0;j<4;j++) v[j]*=inv*__bfloat162float(weight[lane+j*32]);
    float sn,cs;
    sincosf(pos*__frcp_rn(powf(10000.f,lane*(1.f/32))),&sn,&cs);
    float a=v[0],b=v[1];
    v[0]=a*cs-b*sn; v[1]=b*cs+a*sn;
    #pragma unroll
    for(int j=0;j<4;j++) dest[(batch*per_batch+idx)*128+lane+j*32]=__float2half_rn(v[j]);
}

__device__ __forceinline__ int swizzled(int row,int col) {
    return row*128+(col^((row&7)*8));
}
__device__ __forceinline__ void load_matrix(unsigned (&r)[4],const half* ptr) {
    unsigned a=__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        :"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a));
}
__device__ __forceinline__ void dot_mma(float (&z)[4],unsigned (&a)[4],unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
       :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}

__global__ void rotary_table(float2* tab,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n*32) return;
    float freq=1.f/powf(10000.f,(i%32)*(1.f/32));
    float sn,cs;sincosf((i/32*4)*freq,&sn,&cs);tab[i]=make_float2(cs,sn);
}

__device__ inline int4 fused_mean(const bf* cache,const bf* weight,const float2* tab,int block,int dim) {
    int4 v[4];
    #pragma unroll
    for(int t=0;t<4;t++) v[t]=*(const int4*)(cache+(block*4+t)*128+dim);
    float val[8],ss=0;
    #pragma unroll
    for(int d=0;d<8;d++) {
        float a=0;
        #pragma unroll
        for(int t=0;t<4;t++) a+=__bfloat162float(((bf*)&v[t])[d]);
        float y=__bfloat162float(__float2bfloat16(a*0.25f));
        ss+=y*y;val[d]=y;
    }
    #pragma unroll
    for(int sh=1;sh<16;sh*=2) ss+=__shfl_xor_sync(0xffffu << (threadIdx.x & 16),ss,sh,16);
    int4 ww=*(const int4*)(weight+dim);
    float scale=rsqrtf(ss*(1.f/128)+1.e-5f);
    #pragma unroll
    for(int d=0;d<8;d++) val[d]*=scale*__bfloat162float(((bf*)&ww)[d]);
    int4 result;
    #pragma unroll
    for(int d=0;d<8;d++) {
        float y=val[d],other=__shfl_xor_sync(0xffffu << (threadIdx.x & 16),y,4,16);
        if(dim<64) {
            float2 r=tab[block*32+(dim%32)+d];
            y=y*r.x+(dim<32?-other:other)*r.y;
        }
        ((half*)&result)[d]=__float2half_rn(y);
    }
    return result;
}

__global__ void half_angles(half* tab,int n){
 int i=blockIdx.x*256+threadIdx.x;if(i>=n*32)return;
 float sn,cs;sincosf((i/32*4)*(1.f/powf(10000.f,(i%32)*(1.f/32))),&sn,&cs);
 int base=(i/32)*64+(i%32);tab[base]=__float2half(cs);tab[base+32]=__float2half(sn);
}
__device__ __forceinline__ int4 stream_load(const void* p){
 int4 v;
 #if CACHE==1
 asm volatile("ld.global.cg.L2::128B.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
 #elif CACHE==2
 asm volatile("ld.global.L1::no_allocate.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
 #elif CACHE==3
 asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
 #else
 v=*(const int4*)p;
 #endif
 return v;
}
struct RawTile{int4 a,b,c,e;};
__device__ __forceinline__ RawTile load_raw(const bf* cache,int idx,int d){
 int group=idx&~1,side=(threadIdx.x/16)&1;
 RawTile item;
 item.a=stream_load(cache+(group*4+side)*128+d);
 item.b=stream_load(cache+(group*4+side+2)*128+d);
 item.c=stream_load(cache+((group+1)*4+side)*128+d);
 item.e=stream_load(cache+((group+1)*4+side+2)*128+d);
 return item;
}
__device__ __forceinline__ int4 transform_raw(RawTile raw,const bf* weight,const half* angles,int idx,int d){
 int side=(threadIdx.x/16)&1;
 int4 a=raw.a,b=raw.b,c=raw.c,e=raw.e;
 float2 pairs[4];float ss=0;half2 hp[4],sum2=__float2half2_rn(0.f);
 #pragma unroll
 for(int h=0;h<4;h++){
  __nv_bfloat162 x=__hadd2(((__nv_bfloat162*)&a)[h],((__nv_bfloat162*)&b)[h]);
  __nv_bfloat162 y=__hadd2(((__nv_bfloat162*)&c)[h],((__nv_bfloat162*)&e)[h]);
  unsigned send=side?*(unsigned*)&x:*(unsigned*)&y;
  unsigned rem=__shfl_xor_sync(0xffffffff,send,16);
  float2 v=__bfloat1622float2(__hadd2(side?y:x,*(__nv_bfloat162*)&rem));v.x*=.25f;v.y*=.25f;
  if constexpr(HALF_NORM){hp[h]=__float22half2_rn(v);sum2=__hfma2(hp[h],hp[h],sum2);}else{ss+=v.x*v.x+v.y*v.y;pairs[h]=v;}
 }
 if constexpr(HALF_NORM){float2 sums=__half22float2(sum2);ss=sums.x+sums.y;}
 unsigned mask=0xffffu<<(threadIdx.x&16);
 #pragma unroll
 for(int z=8;z;z>>=1) ss+=__shfl_xor_sync(mask,ss,z,16);
 float inv=rsqrtf(ss*(1.f/128)+1.e-5f);int4 ww=*(const int4*)(weight+d),result;
 int4 cv,sv;
 if(d<64){cv=*(const int4*)(angles+idx*64+d%32);sv=*(const int4*)(angles+idx*64+32+d%32);}
 #pragma unroll
 for(int h=0;h<4;h++){
  float2 w=__bfloat1622float2(((__nv_bfloat162*)&ww)[h]);
  half2 v;if constexpr(HALF_NORM)v=__hmul2(hp[h],__floats2half2_rn(inv*w.x,inv*w.y));else v=__floats2half2_rn(pairs[h].x*inv*w.x,pairs[h].y*inv*w.y);
  unsigned bits=__shfl_xor_sync(mask,*((unsigned*)&v),4,16);half2 other=*((half2*)&bits);
  if(d<64){if(d<32)other=__hneg2(other);v=__hfma2(other,((half2*)&sv)[h],__hmul2(v,((half2*)&cv)[h]));}
  ((half2*)&result)[h]=v;
 }
 return result;
}
#ifndef NORM_BF
#define NORM_BF 1
#endif
#ifndef ROT_BF
#define ROT_BF 1
#endif
#ifndef DIRECT4
#define DIRECT4 0
#endif
__device__ __forceinline__ int4 project_raw_key(RawTile raw,const bf* weight,const half* angles,int idx,int d,half* scales){
    int t=threadIdx.x,side=(t/16)%2;
    auto sums=__float2bfloat162_rn(0.f);
    __nv_bfloat162 vals[4];float ss=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        auto a=__hadd2(((__nv_bfloat162*)&raw.a)[j],((__nv_bfloat162*)&raw.b)[j]);
        auto b=__hadd2(((__nv_bfloat162*)&raw.c)[j],((__nv_bfloat162*)&raw.e)[j]);
        if constexpr(DIRECT4){vals[j]=__hadd2(a,b);}
        else{unsigned send=side?*(unsigned*)&a:*(unsigned*)&b;
            unsigned rec=__shfl_xor_sync(~0u,send,16);
            vals[j]=__hadd2(side?b:a,*(__nv_bfloat162*)&rec);}
        if constexpr(NORM_BF)sums=__hfma2(vals[j],vals[j],sums);
        else{float2 v=__bfloat1622float2(vals[j]);ss=fmaf(v.x,v.x,fmaf(v.y,v.y,ss));}
    }
    if constexpr(NORM_BF){float2 f=__bfloat1622float2(sums);ss=f.x+f.y;}
    #pragma unroll
    for(int a=1;a<=8;a*=2)ss+=__shfl_xor_sync(~0u,ss,a,16);
    if(d==0)scales[idx%64]=__float2half_rn(rsqrtf(ss*(1.f/128.f)+.00016f));
    int4 ww=*(const int4*)(weight+d),vout,co,si;
    if(d<64){co=*(const int4*)(angles+idx*64+d%32);si=*(const int4*)(angles+idx*64+32+d%32);}
    #pragma unroll
    for(int j=0;j<4;j++){
        auto vw=__hmul2(vals[j],((__nv_bfloat162*)&ww)[j]);
        if constexpr(ROT_BF){
            unsigned b=__shfl_xor_sync(~0u,*(unsigned*)&vw,4,16);auto other=*(__nv_bfloat162*)&b;
            if(d<64){if(d<32)other=__hneg2(other);vw=__hfma2(other,((__nv_bfloat162*)&si)[j],__hmul2(vw,((__nv_bfloat162*)&co)[j]));}
            ((half2*)&vout)[j]=__float22half2_rn(__bfloat1622float2(vw));
        }else{
            half2 v=__float22half2_rn(__bfloat1622float2(vw));unsigned b=__shfl_xor_sync(~0u,*(unsigned*)&v,4,16);half2 other=*(half2*)&b;
            if(d<64){if(d<32)other=__hneg2(other);v=__hfma2(other,((half2*)&si)[j],__hmul2(v,((half2*)&co)[j]));}((half2*)&vout)[j]=v;
        }
    }
    return vout;
}
template<bool Fused> __global__ void score_fast(const half* q,const half* k,unsigned* scores,int tq,int tc,int blocks,int padded,const bf* cache,const bf* weight,const float2* tab) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32,batch=blockIdx.z;
    int qi=blockIdx.y*8,ki=blockIdx.x*128;
    int end=(tc+min(qi+7,tq-1))/4+1-32;
    if(ki>=end || tc+min(qi+7,tq-1)<2176) return;
    __shared__ __align__(128) half qs[64*128],ks[128*128];
    float (*reduced)[128]=(float (*)[128])qs;
    for(int i=threadIdx.x;i<128*16;i+=256) {
        int row=i/16,col=i%16*8,off=swizzled(row,col);
        if(row<64) {
            if(qi+row/8<tq) *(int4*)(qs+off)=*(const int4*)(q+((batch*((tq+1)/2*2)+qi)*8+row)*128+col);
            else *(int4*)(qs+off)=make_int4(0,0,0,0);
        }
        if(ki+row<blocks) {
            if constexpr(Fused) *(int4*)(ks+off)=fused_mean(cache+size_t(batch)*tc*128,weight,tab,ki+row,col);
            else *(int4*)(ks+off)=*(const int4*)(k+(batch*padded+ki+row)*128+col);
        }
        else *(int4*)(ks+off)=make_int4(0,0,0,0);
    }
    __syncthreads();
    float z[8][4]={};
    #pragma unroll
    for(int d=0;d<128;d+=16) {
        unsigned a[4];
        load_matrix(a,ks+swizzled(warp*16+lane%16,d+lane/16*8));
        #pragma unroll
        for(int j=0;j<4;j++) {
            unsigned b[4];
            load_matrix(b,qs+swizzled(j*16+lane%8+lane/16*8,d+(lane/8%2)*8));
            dot_mma(z[2*j],a,b);dot_mma(z[2*j+1],a,b+2);
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<8;j++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            float s=fmaxf(z[j][2*h],0.f)+fmaxf(z[j][2*h+1],0.f);
            s+=__shfl_xor_sync(0xffffffff,s,1);
            s+=__shfl_xor_sync(0xffffffff,s,2);
            if(lane%4==0) reduced[j][warp*16+lane/4+8*h]=s;
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<8*128;i+=256) {
        int row=qi+i/128,col=ki+i%128;
        if(row<tq && col<blocks) scores[(batch*tq+row)*padded+col]=__float_as_uint(reduced[i/128][i%128]);
    }
}

__global__ void sum_parts(const float* parts,float* out,int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=count) return;
    float4 s=make_float4(0,0,0,0);
    #pragma unroll
    for(int p=0;p<8;p++) {
        float4 v=((const float4*)parts)[p*count+i];
        s.x+=v.x;s.y+=v.y;s.z+=v.z;s.w+=v.w;
    }
    ((float4*)out)[i]=s;
}

// Quantize each row's nonnegative scores to ten bits relative to its maximum.
// The selection order for equal bins is the original block index.
__global__ void select_bins(const unsigned* scores,int* out,int tq,int tc,int padded) {
    int t=threadIdx.x,w=t>>5,l=t&31,row=blockIdx.x,pos=tc+row%tq,n=pos/4+1-32;
    int* dst=out+row*2176;
    if(n<=512) {for(int i=t;i<2176;i+=256) dst[i]=i<=pos?i:-1;return;}
    const unsigned* src=scores+size_t(row)*padded;
    __shared__ unsigned hist[1024],group[32],maxval,threshold,remaining;
    __shared__ int great[8],same[8];
    if(t==0) maxval=0;
    #pragma unroll
    for(int z=0;z<4;z++) hist[t+256*z]=0;
    __syncthreads();
    // Interleaved reads within a warp, with consecutive warps owning ordered ranges.
    int span=((n+255)/256)*32, begin=w*span+l;
    unsigned mx=0;
    for(int i=begin;i<n && i<begin+span;i+=32) mx=max(mx,src[i]);
    #pragma unroll
    for(int d=16;d;d/=2) mx=max(mx,__shfl_xor_sync(0xffffffff,mx,d));
    if(!l) atomicMax(&maxval,mx);
    __syncthreads();
    float scale=maxval?1023.f/__uint_as_float(maxval):0.f;
    for(int i=begin;i<n && i<begin+span;i+=32) {
        int bin=min(1023u,__float2uint_rn(__uint_as_float(src[i])*scale));
        atomicAdd(hist+bin,1u);
    }
    __syncthreads();
    for(int z=w;z<32;z+=8) {
        unsigned sum=hist[z*32+l];
        #pragma unroll
        for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
        if(!l) group[z]=sum;
    }
    __syncthreads();
    if(w==0) {
        unsigned sum=group[l],own=sum;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        unsigned chosen=__ballot_sync(0xffffffff,sum>=512 && sum-own<512);
        int g=__ffs(chosen)-1;
        int wanted=512-__shfl_sync(0xffffffff,sum-own,g);
        unsigned cnt=hist[g*32+l];sum=cnt;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        if(sum>=wanted && sum-cnt<wanted) {threshold=g*32+l;remaining=wanted-(sum-cnt);}
    }
    __syncthreads();
    int gcount=0,ecount=0;
    for(int j=0;j<span;j+=32) {
        int i=begin+j;
        int b=i<n?int(min(1023u,__float2uint_rn(__uint_as_float(src[i])*scale))):-1;
        gcount+=__popc(__ballot_sync(0xffffffff,b>(int)threshold));
        ecount+=__popc(__ballot_sync(0xffffffff,b==(int)threshold));
    }
    if(!l) {great[w]=gcount;same[w]=ecount;}
    __syncthreads();
    int eq=0,gt=0;
    for(int j=0;j<w;j++){eq+=same[j];gt+=great[j];}
    int dest=gt+min(eq,(int)remaining),left=max(0,(int)remaining-eq);
    unsigned lower=(1u<<l)-1;
    for(int j=0;j<span;j+=32) {
        int i=begin+j;
        int b=i<n?int(min(1023u,__float2uint_rn(__uint_as_float(src[i])*scale))):-1;
        unsigned ties=__ballot_sync(0xffffffff,b==(int)threshold);
        bool take=b>(int)threshold || (b==(int)threshold && __popc(ties&lower)<left);
        left-=__popc(ties);
        unsigned active=__ballot_sync(0xffffffff,take);
        if(take) ((int4*)dst)[dest+__popc(active&lower)]=make_int4(4*i,4*i+1,4*i+2,4*i+3);
        dest+=__popc(active);
    }
    if(t<128) dst[2048+t]=n*4+t<=pos?n*4+t:-1;
}
template<int Threads,int V> __global__ __launch_bounds__(Threads) void reg_select(const unsigned* scores,int* out,int tq,int tc,int padded) {
    int t=threadIdx.x,w=t>>5,l=t&31,row=blockIdx.x,pos=tc+row%tq,n=pos/4+1-32;
    int* dst=out+row*2176;
    if(n<=512) {for(int i=t;i<2176;i+=Threads) dst[i]=i<=pos?i:-1;return;}
    const unsigned* src=scores+size_t(row)*padded;
    __shared__ unsigned hist[1024],group[32],maxval,threshold,remaining;
    __shared__ int great[Threads/32],same[Threads/32];
    if(t==0) maxval=0;
    #pragma unroll
    for(int z=0;z<1024/Threads;z++) hist[t+Threads*z]=0;
    __syncthreads();
    // Interleaved reads within a warp, with consecutive warps owning ordered ranges.
    int begin=w*V*32+l;
    unsigned data[V]; int bins[V];
    unsigned mx=0;
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32; data[j]=i<n?src[i]:0;mx=max(mx,data[j]);}
    #pragma unroll
    for(int d=16;d;d/=2) mx=max(mx,__shfl_xor_sync(0xffffffff,mx,d));
    if(!l) atomicMax(&maxval,mx);
    __syncthreads();
    float scale=maxval?1023.f/__uint_as_float(maxval):0.f;
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32;bins[j]=i<n?int(min(1023u,__float2uint_rn(__uint_as_float(data[j])*scale))):-1;
        if(bins[j]>=0)atomicAdd(hist+bins[j],1u);
    }
    __syncthreads();
    for(int z=w;z<32;z+=Threads/32) {
        unsigned sum=hist[z*32+l];
        #pragma unroll
        for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
        if(!l) group[z]=sum;
    }
    __syncthreads();
    if(w==0) {
        unsigned sum=group[l],own=sum;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        unsigned chosen=__ballot_sync(0xffffffff,sum>=512 && sum-own<512);
        int g=__ffs(chosen)-1;
        int wanted=512-__shfl_sync(0xffffffff,sum-own,g);
        unsigned cnt=hist[g*32+l];sum=cnt;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        if(sum>=wanted && sum-cnt<wanted) {threshold=g*32+l;remaining=wanted-(sum-cnt);}
    }
    __syncthreads();
    int gcount=0,ecount=0;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        gcount+=__popc(__ballot_sync(0xffffffff,b>(int)threshold));
        ecount+=__popc(__ballot_sync(0xffffffff,b==(int)threshold));
    }
    if(!l) {great[w]=gcount;same[w]=ecount;}
    __syncthreads();
    int eq=0,gt=0;
    for(int j=0;j<w;j++){eq+=same[j];gt+=great[j];}
    int dest=gt+min(eq,(int)remaining),left=max(0,(int)remaining-eq);
    unsigned lower=(1u<<l)-1;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        unsigned ties=__ballot_sync(0xffffffff,b==(int)threshold);
        bool take=b>(int)threshold || (b==(int)threshold && __popc(ties&lower)<left);
        left-=__popc(ties);
        unsigned active=__ballot_sync(0xffffffff,take);
        if(take) ((int4*)dst)[dest+__popc(active&lower)]=make_int4(4*i,4*i+1,4*i+2,4*i+3);
        dest+=__popc(active);
    }
    if(t<128) dst[2048+t]=n*4+t<=pos?n*4+t:-1;
}


// A warp computes 16 adjacent rows using the same 128-byte swizzled shared tiles.
template<bool BF,int N>
__device__ __forceinline__ void warp_tile(float* z,unsigned long long a,unsigned long long b) {
    int lane=threadIdx.x%32, w=(threadIdx.x%128)/32;
    unsigned ab=(unsigned(a)&0x3fff)<<4,bb=(unsigned(b)&0x3fff)<<4;
    int ar=w*16+lane%16;
    unsigned addr=(ab+ar*128+lane/16*16)^((ar&7)*16);
    unsigned av[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(av[0]),"=r"(av[1]),"=r"(av[2]),"=r"(av[3]):"r"(addr));
    #pragma unroll
    for(int col=0;col<N;col+=16) {
        int br=col+lane%8+lane/16*8;
        unsigned addr2=(bb+br*128+(lane/8%2)*16)^((br&7)*16),bv[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bv[0]),"=r"(bv[1]),"=r"(bv[2]),"=r"(bv[3]):"r"(addr2));
        #pragma unroll
        for(int j=0;j<2;j++){
            float* d=z+col/2+j*4;
            if constexpr(BF) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(bv[2*j]),"r"(bv[2*j+1]));
            else asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(bv[2*j]),"r"(bv[2*j+1]));
        }
    }
}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_FENCE() asm volatile("wgmma.fence.sync.aligned;":::"memory")
#define WG_COMMIT() asm volatile("wgmma.commit_group.sync.aligned;":::"memory")
#define WG_WAIT() asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory")
#else
#define WG_FENCE() __syncwarp()
#define WG_COMMIT() __syncwarp()
#define WG_WAIT() __syncwarp()
#endif
template<bool BF> __device__ inline void group_mma(float (&c)[64], unsigned long long a,unsigned long long b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    if constexpr(BF) asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),"+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),"+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43]),"+f"(c[44]),"+f"(c[45]),"+f"(c[46]),"+f"(c[47]),"+f"(c[48]),"+f"(c[49]),"+f"(c[50]),"+f"(c[51]),"+f"(c[52]),"+f"(c[53]),"+f"(c[54]),"+f"(c[55]),"+f"(c[56]),"+f"(c[57]),"+f"(c[58]),"+f"(c[59]),"+f"(c[60]),"+f"(c[61]),"+f"(c[62]),"+f"(c[63]) : "l"(a),"l"(b));
    else asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),"+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),"+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43]),"+f"(c[44]),"+f"(c[45]),"+f"(c[46]),"+f"(c[47]),"+f"(c[48]),"+f"(c[49]),"+f"(c[50]),"+f"(c[51]),"+f"(c[52]),"+f"(c[53]),"+f"(c[54]),"+f"(c[55]),"+f"(c[56]),"+f"(c[57]),"+f"(c[58]),"+f"(c[59]),"+f"(c[60]),"+f"(c[61]),"+f"(c[62]),"+f"(c[63]) : "l"(a),"l"(b));
#else
    warp_tile<BF,128>(c,a,b);
#endif
}
__device__ inline unsigned long long desc(const void* p) {
    return ((unsigned long long)(__cvta_generic_to_shared(p)>>4)&0x3fffull) | (1ull<<16) | (64ull<<32) | (1ull<<62);
}
__device__ inline void copy16(void* dst,const void* src) {
    unsigned a=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1],16;"::"r"(a),"l"(src));
}
__device__ inline int gsw(int r,int c){return r*64+(c^((r&7)*8));}

__global__ void group_score(const half* q,const half* k,unsigned* scores,int tq,int tc,int blocks,int padded) {
    int t=threadIdx.x,w=t/32,l=t%32,qi=blockIdx.y*16,ki=blockIdx.x*64;
    if(ki>=(tc+min(qi+15,tq-1))/4+1-32 || tc+qi+15<2176) return;
    __shared__ __align__(1024) half tile[2][192*64];
    for(int p=t;p<192*16;p+=128) {
        int r=p/16,d=p%16*8;
        const half* src=r<64 ? k+(ki+r)*128+d : q+(qi*8+r-64)*128+d;
        // K is padded to 64 rows, and prefill fast path requires 16 aligned queries.
        copy16(&tile[d/64][gsw(r,d%64)],src);
    }
    asm volatile("cp.async.commit_group;"); asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    WG_FENCE();
    float c[64]={};
    #pragma unroll
    for(int part=0;part<2;part++) {
        #pragma unroll
        for(int d=0;d<64;d+=16)
            group_mma<false>(c,desc(&tile[part][d]),desc(&tile[part][64*64+d]));
    }
    WG_COMMIT();WG_WAIT();
    float (*tmp)[64]=(float (*)[64])tile;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<16;j++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            float s=fmaxf(c[4*j+2*h],0.f)+fmaxf(c[4*j+2*h+1],0.f);
            s+=__shfl_xor_sync(0xffffffff,s,1);s+=__shfl_xor_sync(0xffffffff,s,2);
            if((l&3)==0) tmp[j][w*16+l/4+h*8]=s;
        }
    }
    __syncthreads();
    for(int j=t;j<16*64;j+=128) scores[(qi+j/64)*padded+ki+j%64]=__float_as_uint(tmp[j/64][j%64]);
}


__device__ __forceinline__ void hmma64(float (&z)[32],unsigned long long a,unsigned long long b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]),"+f"(z[4]),"+f"(z[5]),"+f"(z[6]),"+f"(z[7]),"+f"(z[8]),"+f"(z[9]),"+f"(z[10]),"+f"(z[11]),"+f"(z[12]),"+f"(z[13]),"+f"(z[14]),"+f"(z[15]),"+f"(z[16]),"+f"(z[17]),"+f"(z[18]),"+f"(z[19]),"+f"(z[20]),"+f"(z[21]),"+f"(z[22]),"+f"(z[23]),"+f"(z[24]),"+f"(z[25]),"+f"(z[26]),"+f"(z[27]),"+f"(z[28]),"+f"(z[29]),"+f"(z[30]),"+f"(z[31]):"l"(a),"l"(b));
#else
    warp_tile<false,64>(z,a,b);
#endif
}
#ifndef DCT
#define DCT 256
#endif
__device__ __forceinline__ void rsmma(unsigned (&z)[16],uint4 a,unsigned long long b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1,1,1,0;":"+r"(z[0]),"+r"(z[1]),"+r"(z[2]),"+r"(z[3]),"+r"(z[4]),"+r"(z[5]),"+r"(z[6]),"+r"(z[7]),"+r"(z[8]),"+r"(z[9]),"+r"(z[10]),"+r"(z[11]),"+r"(z[12]),"+r"(z[13]),"+r"(z[14]),"+r"(z[15]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"l"(b));
#else
    int l=threadIdx.x%32;unsigned base=(unsigned(b)&0x3fff)<<4;
    #pragma unroll
    for(int j=0;j<4;j++){
        int r=j*16+l%8+l/16*8;unsigned addr=(base+r*128+(l/8%2)*16)^((r&7)*16),br[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(br[0]),"=r"(br[1]),"=r"(br[2]),"=r"(br[3]):"r"(addr));
        #pragma unroll
        for(int u=0;u<2;u++)asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
            :"+r"(z[4*j+2*u]),"+r"(z[4*j+2*u+1]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(br[2*u]),"r"(br[2*u+1]));
    }
#endif
}
__device__ __forceinline__ int4 bronze_fold_key(RawTile raw,const bf* weight,const half* angles,int idx,int d,half* scales){
    int t=threadIdx.x,side=(t/16)%2;
    auto sums=__float2bfloat162_rn(0.f);
    __nv_bfloat162 vals[4];float ss=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        auto a=__hadd2(((__nv_bfloat162*)&raw.a)[j],((__nv_bfloat162*)&raw.b)[j]);
        auto b=__hadd2(((__nv_bfloat162*)&raw.c)[j],((__nv_bfloat162*)&raw.e)[j]);
        if constexpr(DIRECT4){vals[j]=__hadd2(a,b);}
        else{unsigned send=side?*(unsigned*)&a:*(unsigned*)&b;
            unsigned rec=__shfl_xor_sync(~0u,send,16);
            vals[j]=__hadd2(side?b:a,*(__nv_bfloat162*)&rec);}
        if constexpr(NORM_BF)sums=__hfma2(vals[j],vals[j],sums);
        else{float2 v=__bfloat1622float2(vals[j]);ss=fmaf(v.x,v.x,fmaf(v.y,v.y,ss));}
    }
    if constexpr(NORM_BF){float2 f=__bfloat1622float2(sums);ss=f.x+f.y;}
    #pragma unroll
    for(int a=1;a<=8;a*=2)ss+=__shfl_xor_sync(~0u,ss,a,16);
    if(d==0)scales[idx%64]=__float2half_rn(rsqrtf(ss*(1.f/128.f)+.00016f));
    int4 vout,co,si;
    if(d<64){co=*(const int4*)(angles+idx*128+d);si=*(const int4*)(angles+idx*128+64+d);}
    #pragma unroll
    for(int j=0;j<4;j++){
        half2 v=__float22half2_rn(__bfloat1622float2(vals[j]));
        unsigned bits=__shfl_xor_sync(~0u,*(unsigned*)&v,4,16);
        if(d<64)v=__hfma2(*(half2*)&bits,((half2*)&si)[j],__hmul2(v,((half2*)&co)[j]));
        ((half2*)&vout)[j]=v;
    }
    return vout;
}
__global__ void bronze_fold_table(const half* base,const bf* weights,half* folded,int pitch){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=pitch*32)return;
    int col=i%32*2,row=i/32;
    half2 cs=*(const half2*)(base+row*64+col%32),sn=*(const half2*)(base+row*64+32+col%32);
    half2 g=__float22half2_rn(__bfloat1622float2(*(const __nv_bfloat162*)(weights+col)));
    half2 other=__float22half2_rn(__bfloat1622float2(*(const __nv_bfloat162*)(weights+(col^32))));
    if(col<32)sn=__hneg2(sn);
    *(half2*)(folded+row*128+col)=__hmul2(cs,g);
    *(half2*)(folded+row*128+64+col)=__hmul2(sn,other);
}
template<int NT>
__global__ __launch_bounds__(NT,MINBLOCKS) void cached_score(const half* q,const bf* cache,const bf* weight,const float2* tab,unsigned* scores,int tc,int blocks,int padded,unsigned short* maxima=nullptr) {
    constexpr int tiles=NT/128;
    extern __shared__ __align__(1024) half data[];
    auto ks=(half (*)[2][4096])data;__shared__ __align__(16) half factors[tiles][64];
    int t=threadIdx.x,l=t%32,w=(t%128)/32,b=blockIdx.y,headblock=blockIdx.x*tiles*64,part=t/128;
    const int d=t%16*8;
    const bf* src=cache+size_t(b)*tc*128;
    auto read=[&](int step){
        int rr=step*8+t%128/16,idx=headblock+part*64+rr;const bf* p=src+idx*512+d;
        RawTile v={stream_load(p),stream_load(p+128),stream_load(p+256),stream_load(p+384)};return v;
    };
    RawTile window[DWIN];
    #pragma unroll
    for(int d=0;d<DWIN;d++)window[d]=read(d);
    #pragma unroll
    for(int j=0;j<8;j++){
        RawTile now=window[j%DWIN];
        if(j+DWIN<8)window[j%DWIN]=read(j+DWIN);
        int rr=j*8+t%128/16;
        int4 v=bronze_fold_key(now,weight,(const half*)tab,headblock+part*64+rr,d,factors[part]);*(int4*)(ks[part][d/64]+gsw(rr,d%64))=v;
    }
    cudaGridDependencySynchronize();
    __syncthreads();asm volatile("fence.proxy.async.shared::cta;":::"memory");
    unsigned z[16]={};WG_FENCE();
    #pragma unroll
    for(int step=0;step<8;step++){
        uint4 av=((const uint4*)q)[(b*8+step)*128+t%128];
        rsmma(z,av,desc(ks[part][step/4]+(step%4)*16));
    }
    WG_COMMIT();WG_WAIT();
    #pragma unroll
    for(int h=0;h<2;h++){
        half2 vec[8];
        #pragma unroll
        for(int j=0;j<8;j++)vec[j]=__hmax2(*(half2*)&z[2*j+h],__float2half2_rn(0.f));
        #pragma unroll
        for(int d=4;d;d/=2){
            int bit=4*d;
            #pragma unroll
            for(int j=0;j<d;j++){
                half2 first=vec[j],second=vec[j+d],send=(l&bit)?first:second,own=(l&bit)?second:first;
                unsigned other=__shfl_xor_sync(~0u,*(unsigned*)&send,bit);vec[j]=__hadd2(own,*(half2*)&other);
            }
        }
        int col=headblock+part*64+2*l;
        half2 res=__hmul2(vec[0],*(half2*)(factors[part]+2*l));int row=b*8+2*w+h;
        if(maxima){
            unsigned pack=*(unsigned*)&res;
            if(col>=blocks)pack=0;
            if(col==blocks-1)pack&=65535;
            ((unsigned short*)scores+(size_t)row*padded)[col]=pack&65535;
            ((unsigned short*)scores+(size_t)row*padded)[col+1]=pack>>16;
            unsigned high=max(pack&65535,pack>>16);high=max(high,__shfl_xor_sync(~0u,high,1));high=max(high,__shfl_xor_sync(~0u,high,2));
            if(!(l&3))maxima[(size_t)row*(padded/8)+col/8]=high;
        }else if(col<blocks)*(float2*)(scores+(size_t)row*padded+col)=__half22float2(res);
    }
}

template<int NT>
__global__ __launch_bounds__(NT,MINBLOCKS) void cached_short(const half* q,const bf* cache,const bf* weight,const float2* tab,unsigned* scores,int tc,int blocks,int padded) {
    constexpr int tiles=NT/128;
    extern __shared__ __align__(1024) half data[];
    auto ks=(half (*)[2][4096])data;__shared__ __align__(16) half factors[tiles][64];
    int t=threadIdx.x,l=t%32,w=(t%128)/32,b=blockIdx.x%gridDim.y,headblock=(blockIdx.x/gridDim.y*gridDim.y+blockIdx.y)*tiles*64,part=t/128;
    #pragma unroll
    for(int base=0;base<8;base+=DEPTH){
        RawTile packs[DEPTH];int d=t%16*8;
        #pragma unroll
        for(int j=0;j<DEPTH;j++){int rr=(base+j)*8+t%128/16;int idx=headblock+part*64+rr;const bf* src=cache+size_t(b)*tc*128;
            if constexpr(DIRECT4){const bf* p=src+idx*512+d;packs[j]={stream_load(p),stream_load(p+128),stream_load(p+256),stream_load(p+384)};}else packs[j]=load_raw(src,idx,d);}
        #pragma unroll
        for(int j=0;j<DEPTH;j++){int rr=(base+j)*8+t%128/16;int4 v=project_raw_key(packs[j],weight,(const half*)tab,headblock+part*64+rr,d,factors[part]);*(int4*)(ks[part][d/64]+gsw(rr,d%64))=v;}
    }
    cudaGridDependencySynchronize();
    __syncthreads();asm volatile("fence.proxy.async.shared::cta;":::"memory");
    unsigned z[16]={};WG_FENCE();
    #pragma unroll
    for(int step=0;step<8;step++){
        uint4 av=((const uint4*)q)[(b*8+step)*128+t%128];
        rsmma(z,av,desc(ks[part][step/4]+(step%4)*16));
    }
    WG_COMMIT();WG_WAIT();
    #pragma unroll
    for(int h=0;h<2;h++){
        half2 vec[8];
        #pragma unroll
        for(int j=0;j<8;j++)vec[j]=__hmax2(*(half2*)&z[2*j+h],__float2half2_rn(0.f));
        #pragma unroll
        for(int d=4;d;d/=2){
            int bit=4*d;
            #pragma unroll
            for(int j=0;j<d;j++){
                half2 first=vec[j],second=vec[j+d],send=(l&bit)?first:second,own=(l&bit)?second:first;
                unsigned other=__shfl_xor_sync(~0u,*(unsigned*)&send,bit);vec[j]=__hadd2(own,*(half2*)&other);
            }
        }
        int col=headblock+part*64+2*l;
        half2 res=__hmul2(vec[0],*(half2*)(factors[part]+2*l));int row=b*8+2*w+h;
        if(col<padded){
            unsigned v=*(unsigned*)&res;
            unsigned lo=((v&65535)+(SHIFTS?1<<(SHIFTS-1):0))>>SHIFTS,hi=((v>>16)+(SHIFTS?1<<(SHIFTS-1):0))>>SHIFTS;
            *(unsigned*)((unsigned short*)scores+(size_t)row*padded+col)=lo|(hi<<16);
        }
    }
}

template<int Split> __global__ void project_group(const bf* x,const bf* wq,const bf* wk,float* proj,int rows,int width,int tc) {
    int i0=blockIdx.y*64,j0=blockIdx.x*128,t=threadIdx.x;
    if(tc+i0+63<2176 && j0<1024 && rows>256) return;
    const bf* weights=(j0<1024?wq+j0*3072:wk+(j0-1024)*3072);
    extern __shared__ __align__(1024) bf buf[];
    constexpr int stage=192*64, steps=48/Split;
    float c[64]={};
    WG_FENCE();
    for(int step=0;step<steps+1;step++) {
        if(step<steps) {
            bf* dest=buf+(step%2)*stage;
            int k0=(step+blockIdx.z*steps)*64;
            #pragma unroll
            for(int off=0;off<192*8;off+=128) {
                int p=t+off,r=p/8,col=p%8*8;
                const bf* src=r<64?x+(i0+r)*3072+k0+col:weights+(r-64)*3072+k0+col;
                copy16(dest+gsw(r,col),src);
            }
        }
        asm volatile("cp.async.commit_group;");
        if(step) {
            asm volatile("cp.async.wait_group 1;");__syncthreads();
            const bf* a=buf+((step-1)%2)*stage;
            #pragma unroll
            for(int d=0;d<64;d+=16) group_mma<true>(c,desc(a+d),desc(a+64*64+d));
            WG_COMMIT();WG_WAIT();
            __syncthreads();
        }
    }
    int r=i0+t/32*16+(t%32)/4,col=j0+(t%4)*2;
    proj+=blockIdx.z*rows*width;
    #pragma unroll
    for(int j=0;j<16;j++) {
        *(float2*)(proj+r*width+col+j*8)=make_float2(c[j*4],c[j*4+1]);
        *(float2*)(proj+(r+8)*width+col+j*8)=make_float2(c[j*4+2],c[j*4+3]);
    }
}

#ifndef DSPLIT
#define DSPLIT 8
#endif
template<int S>
__global__ void project_decode(const bf* x,const bf* w,float* dst,int rows) {
    int t=threadIdx.x,r0=blockIdx.y*16,c0=blockIdx.x*32,warp=t/32;
    constexpr int ks=3072/S;
    float acc[4]={};int lane=t%32;
    #pragma unroll 4
    for(int k=blockIdx.z*ks;k<(blockIdx.z+1)*ks;k+=16) {
        int r=lane/4,c=(lane%4)*2;
        unsigned a[4],b[2];
        const bf* ax=x+(r0+r)*3072+k+c;
        const bf* bx=w+(c0+warp*8+r)*3072+k+c;
        a[0]=*(const unsigned*)ax;a[1]=*(const unsigned*)(ax+8*3072);
        a[2]=*(const unsigned*)(ax+8);a[3]=*(const unsigned*)(ax+8+8*3072);
        b[0]=*(const unsigned*)bx;b[1]=*(const unsigned*)(bx+8);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
    }
    float* out=dst+((blockIdx.z*rows+r0+lane/4)*1024+c0+warp*8+lane%4*2);
    *(float2*)out=make_float2(acc[0],acc[1]);*(float2*)(out+8*1024)=make_float2(acc[2],acc[3]);
}
template<int S>
__global__ void sum_prepare(const float* parts,const bf* nw,half* q,int rows,int tc) {
    int t=threadIdx.x,w=t/32,l=t%32,row=blockIdx.x,head=w;
    cudaGridDependencySynchronize();
    float v[4]={};
    #pragma unroll
    for(int d=0;d<4;d++) {
        #pragma unroll
        for(int i=0;i<S;i++) v[d]+=parts[((i*rows+row)*8+head)*128+d*32+l];
    }
    float ss=0;
    #pragma unroll
    for(int d=0;d<4;d++) ss+=v[d]*v[d];
    float scale=rsqrtf(wsum(ss)*(1.f/128)+1.e-5f);
    #pragma unroll
    for(int d=0;d<4;d++) v[d]*=scale*__bfloat162float(nw[l+d*32]);
    float freq=1.f/powf(10000.f,l*(1.f/32)),sn,cs;
    sincosf((tc+(row%8))*freq,&sn,&cs);
    float a=v[0],b=v[1];v[0]=a*cs-b*sn;v[1]=b*cs+a*sn;
    #pragma unroll
    for(int d=0;d<4;d++) q[(row*8+head)*128+d*32+l]=__float2half_rn(v[d]);
}

__global__ void hidden_mean(const bf* x,bf* avg,int rows) {
 int i=(blockIdx.x*256+threadIdx.x)*8;if(i>=rows/4*3072)return;
 int r=i/3072,c=i%3072;int4 v[4],o;
 #pragma unroll
 for(int j=0;j<4;j++)v[j]=*(const int4*)(x+(r*4+j)*3072+c);
 #pragma unroll
 for(int d=0;d<8;d++){float a=0;
 #pragma unroll
 for(int j=0;j<4;j++)a+=__bfloat162float(((bf*)&v[j])[d]);((bf*)&o)[d]=__float2bfloat16_rn(a*.25f);}
 *(int4*)(avg+i)=o;
}
__global__ void token_table(float2* table,int n) {
 int i=blockIdx.x*256+threadIdx.x;if(i>=n*32)return;float sn,cs;
 sincosf((i/32)*(1.f/powf(10000.f,(i%32)*(1.f/32))),&sn,&cs);table[i]=make_float2(cs,sn);
}
__device__ __forceinline__ void pre_project(const bf* x,const bf* avg,const bf* wq,const bf* wk,const bf* qw,const bf* kw,half* q,half* key,int rows,int tc,int start,int n,const float2* table) {
 int t=threadIdx.x,count=(rows-start)/64*8,tile=blockIdx.x;bool is_key=tile>=count;
 int i0=is_key?(tile-count)*64:start+tile/8*64,j0=is_key?0:(tile%8)*128;
 if(is_key)x=avg; const bf* weights=is_key?wk:wq+j0*3072;
    extern __shared__ __align__(1024) bf buf[];
    constexpr int stage=192*64, steps=48;
    float c[64]={};
    WG_FENCE();
    for(int step=0;step<steps+1;step++) {
        if(step<steps) {
            bf* dest=buf+(step%2)*stage;
            int k0=step*64;
            #pragma unroll
            for(int off=0;off<192*8;off+=128) {
                int p=t+off,r=p/8,col=p%8*8;
                const bf* src=r<64?x+(i0+r)*3072+k0+col:weights+(r-64)*3072+k0+col;
                copy16(dest+gsw(r,col),src);
            }
        }
        asm volatile("cp.async.commit_group;");
        if(step) {
            asm volatile("cp.async.wait_group 1;");__syncthreads();
            const bf* a=buf+((step-1)%2)*stage;
            #pragma unroll
            for(int d=0;d<64;d+=16) group_mma<true>(c,desc(a+d),desc(a+64*64+d));
            WG_COMMIT();WG_WAIT();
            __syncthreads();
        }
    }

 int row0=i0+t/32*16+(t%32)/4,c0=t%4*2;const bf* weight=is_key?kw:qw;
 #pragma unroll
 for(int sub=0;sub<2;sub++){
  int row=row0+sub*8,pos=is_key?tc+row*4:tc+row;
  float sq=0;
  #pragma unroll
  for(int j=0;j<16;j++){
   #pragma unroll
   for(int d=0;d<2;d++){float v=c[4*j+sub*2+d];if(is_key)v=__bfloat162float(__float2bfloat16_rn(v));c[4*j+sub*2+d]=v;sq+=v*v;}
  }
  sq+=__shfl_xor_sync(0xffffffff,sq,1);sq+=__shfl_xor_sync(0xffffffff,sq,2);float inv=rsqrtf(sq*(1.f/128)+1.e-5f);
  #pragma unroll
  for(int j=0;j<16;j++){int col=c0+j*8;c[4*j+sub*2]*=inv*__bfloat162float(weight[col]);c[4*j+sub*2+1]*=inv*__bfloat162float(weight[col+1]);}
  #pragma unroll
  for(int j=0;j<4;j++){
   #pragma unroll
   for(int d=0;d<2;d++){float a=c[4*j+sub*2+d],b=c[4*(j+4)+sub*2+d];float2 cs=table[pos*32+c0+j*8+d];c[4*j+sub*2+d]=a*cs.x-b*cs.y;c[4*(j+4)+sub*2+d]=b*cs.x+a*cs.y;}
  }
  half* dst=is_key?key+(tc/4+row)*128:q+row*1024+j0;
  if(!is_key || tc/4+row<n){
   #pragma unroll
   for(int j=0;j<16;j++)*(half2*)(dst+c0+j*8)=__floats2half2_rn(c[4*j+sub*2],c[4*j+sub*2+1]);
  }
 }
}
#ifndef SEPARATE_KEY
#define SEPARATE_KEY 0
#endif
template<class... Args> cudaGraphNode_t node(cudaGraph_t g,const cudaGraphNode_t* deps,int n,void* fn,dim3 grid,dim3 block,size_t smem,Args... vals){
    cudaGraphNode_t out{};void* params[]={static_cast<void*>(&vals)...};
    cudaKernelNodeParams p{};p.func=fn;p.kernelParams=params;p.gridDim=grid;p.blockDim=block;p.sharedMemBytes=smem;
    if(cudaGraphAddKernelNode(&out,g,deps,n,&p)!=cudaSuccess)return nullptr;return out;
}
__global__ void prepare_cached(const bf* cache,const bf* weight,const float2* tab,half* key,int tc,int n,int pitch){
    int d=(threadIdx.x&15)*8,i=blockIdx.x*16+threadIdx.x/16,b=blockIdx.y;
    if(i<n) *(int4*)(key+(b*pitch+i)*128+d)=fused_mean(cache+size_t(b)*tc*128,weight,tab,i,d);
}
#ifndef QG
#define QG 256
#endif
#ifndef QCUT
#define QCUT 2048
#endif
#ifndef TUNE
#define TUNE 3
#endif
// One warp quantizes a K-group for a single activation or weight row.
__global__ void rank_channels(const bf* qw,const bf* kw,int* map,int* inverse,float* mult){
    __shared__ float priorities[128];int d=threadIdx.x;
    float k=__bfloat162float(kw[d]),k2=k*k;
    if(d<64){float other=__bfloat162float(kw[d^32]);k2=(k2+other*other)*.5f;}
    float q=__bfloat162float(qw[d]);priorities[d]=q*q*k2;
    float q2=q*q;if(d<64){float other=__bfloat162float(qw[d^32]);q2=(q2+other*other)*.5f;}
    float f=sqrtf(sqrtf((k2+1e-8f)/(q2+1e-8f)));mult[d]=f;mult[128+d]=1.f/f;
    __syncthreads();int pos=0;
    for(int j=0;j<128;j++)pos+=priorities[j]>priorities[d]||(priorities[j]==priorities[d]&&j<d);
    #pragma unroll
    for(int h=0;h<8;h++){int j=pos<EXACT?8*(128-EXACT)+h*EXACT+pos:h*(128-EXACT)+pos-EXACT;map[j]=h*128+d;inverse[h*128+d]=j;}
}
__global__ void merged_pack(const bf* x,const bf* w,signed char* vals,float* scales,bf* avg,int rows,int start,const int* map){
    constexpr int F=QG/32, groups=3072/QG;int t=threadIdx.x,l=t%32,warp=t/32;
    int row=blockIdx.y*4+warp,g=blockIdx.x;
    __shared__ bf in[4][QG];
    if(row>=rows+8*(128-EXACT))return;
    const bf* src=(row<rows?x+row*3072:w+map[row-rows]*3072)+g*QG;
    __align__(16) bf v[F];
    #pragma unroll
    for(int j=0;j<F;j+=8)*(int4*)(v+j)=*(const int4*)(src+j*32+l*8);
    if(row<rows){
        #pragma unroll
        for(int j=0;j<F;j+=8)*(int4*)(&in[warp][j*32+l*8])=*(int4*)(v+j);
    }
    __syncthreads();
    if(row<rows){
        #pragma unroll
        for(int i=t*2;i<QG;i+=256){
            float2 a=__bfloat1622float2(*(const __nv_bfloat162*)(&in[0][i]));
            float2 b=__bfloat1622float2(*(const __nv_bfloat162*)(&in[1][i]));
            float2 c=__bfloat1622float2(*(const __nv_bfloat162*)(&in[2][i]));
            float2 e=__bfloat1622float2(*(const __nv_bfloat162*)(&in[3][i]));
            *(__nv_bfloat162*)(avg+blockIdx.y*3072+g*QG+i)=__floats2bfloat162_rn((a.x+b.x+c.x+e.x)*.25f,(a.y+b.y+c.y+e.y)*.25f);
        }
    }
    if(row<start||g>=QCUT/QG)return;
    unsigned mx=0;
    #pragma unroll
    for(int j=0;j<F;j+=2)mx=__vmaxu2(mx,*(unsigned*)(v+j)&0x7fff7fffu);
    mx=__reduce_max_sync(~0u,max(mx>>16,mx&65535u));float base=fmaxf(__uint_as_float(mx<<16)/127.f,1e-20f);
    float step=base;
    if constexpr(TUNE>1){
        float best=1e30f;
        #pragma unroll
        for(int z=0;z<TUNE;z++){float scale=base*(1.f+z*.012f),inv=1.f/scale,err=0;
            #pragma unroll
            for(int j=0;j<F;j++){float u=__bfloat162float(v[j])*inv,delta=u-rintf(u);err+=delta*delta;}
            err=wsum(err)*scale*scale;
            if(err<best){best=err;step=scale;}
        }
    }
    float inv=1.f/step;
    __align__(8) signed char q[F];
    #pragma unroll
    for(int j=0;j<F;j++)q[j]=__float2int_rn(__bfloat162float(v[j])*inv);
    #pragma unroll
    for(int j=0;j<F;j+=8) {
        const int k=g*QG+j*32+l*8;
        *(uint2*)(vals+size_t(k/128)*(rows+1024)*128+row*128+((k%128)^((row&7)*16)))=*(uint2*)(q+j);
    }
    if(!l)scales[row*(QCUT/QG)+g]=step;
}
__device__ __forceinline__ void smma(int(&z)[64],unsigned long long a,unsigned long long b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
 asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1;" : "+r"(z[0]),"+r"(z[1]),"+r"(z[2]),"+r"(z[3]),"+r"(z[4]),"+r"(z[5]),"+r"(z[6]),"+r"(z[7]),"+r"(z[8]),"+r"(z[9]),"+r"(z[10]),"+r"(z[11]),"+r"(z[12]),"+r"(z[13]),"+r"(z[14]),"+r"(z[15]),"+r"(z[16]),"+r"(z[17]),"+r"(z[18]),"+r"(z[19]),"+r"(z[20]),"+r"(z[21]),"+r"(z[22]),"+r"(z[23]),"+r"(z[24]),"+r"(z[25]),"+r"(z[26]),"+r"(z[27]),"+r"(z[28]),"+r"(z[29]),"+r"(z[30]),"+r"(z[31]),"+r"(z[32]),"+r"(z[33]),"+r"(z[34]),"+r"(z[35]),"+r"(z[36]),"+r"(z[37]),"+r"(z[38]),"+r"(z[39]),"+r"(z[40]),"+r"(z[41]),"+r"(z[42]),"+r"(z[43]),"+r"(z[44]),"+r"(z[45]),"+r"(z[46]),"+r"(z[47]),"+r"(z[48]),"+r"(z[49]),"+r"(z[50]),"+r"(z[51]),"+r"(z[52]),"+r"(z[53]),"+r"(z[54]),"+r"(z[55]),"+r"(z[56]),"+r"(z[57]),"+r"(z[58]),"+r"(z[59]),"+r"(z[60]),"+r"(z[61]),"+r"(z[62]),"+r"(z[63]):"l"(a),"l"(b));
#else
    int lane=threadIdx.x%32,warp=(threadIdx.x%128)/32,row=warp*16+lane%16;
    unsigned abase=(unsigned(a)&0x3fff)<<4,bbase=(unsigned(b)&0x3fff)<<4;
    unsigned ptr=(abase+row*128+lane/16*16)^((row&7)*16),av[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(av[0]),"=r"(av[1]),"=r"(av[2]),"=r"(av[3]):"r"(ptr));
    #pragma unroll
    for(int col=0;col<128;col+=16){
        int br=col+lane%8+lane/16*8;unsigned addr=(bbase+br*128+(lane/8%2)*16)^((br&7)*16),bv[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bv[0]),"=r"(bv[1]),"=r"(bv[2]),"=r"(bv[3]):"r"(addr));
        #pragma unroll
        for(int j=0;j<2;j++){int* d=z+col/2+j*4;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(bv[2*j]),"r"(bv[2*j+1]));
        }
    }
#endif
}
__device__ __forceinline__ void init_transaction(unsigned long long* bar) {
    unsigned b=__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(b):"memory");
}
__device__ __forceinline__ void expect_bytes(unsigned long long* bar,int bytes) {
    unsigned b=__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(bytes):"memory");
}
__device__ __forceinline__ void load_bulk(void* dst,const void* src,int bytes,unsigned long long* bar) {
    unsigned d=__cvta_generic_to_shared(dst), b=__cvta_generic_to_shared(bar);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(d),"l"(src),"r"(bytes),"r"(b):"memory");
}
__device__ __forceinline__ void wait_bulk(unsigned long long* bar,int parity) {
    unsigned b=__cvta_generic_to_shared(bar);
    asm volatile("{ .reg .pred p; waitLoop: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra.uni waitLoop; }"::"r"(b),"r"(parity):"memory");
}
__device__ __forceinline__ void load_iq_stage(signed char* dst,const signed char* vals,int rows,int row0,int out0,int chunk,unsigned long long* bar){
    const signed char* slab=vals+size_t(chunk)*(rows+1024)*128;
    expect_bytes(bar,192*128);
    load_bulk(dst,slab+row0*128,64*128,bar);
    load_bulk(dst+64*128,slab+(rows+out0)*128,128*128,bar);
}

__global__ void iq_project(const bf* x,const bf* wq,const bf* qw,half* q,int rows,int tc,int start,const float2* table,const signed char* vals,const float* scales,const bf* avg,const bf* wk,const bf* kw0,half* key0,int n0,const int* map,half* raw){
    if(blockIdx.x>=(rows-start)/64*8){pre_project(x,avg,wq,wk,qw,kw0,q,key0,rows,tc,start,n0,table);return;}
    int t=threadIdx.x,tile=blockIdx.x, i0=start+tile/8*64,j0=tile%8*128;


    extern __shared__ __align__(1024) bf buf[];
    auto bytes=(signed char*)buf;
    float c[64]={};
    if(j0>=8*(128-EXACT)){
        constexpr int stage=192*64,steps=48;
    WG_FENCE();
    for(int step=0;step<steps+1;step++) {
        if(step<steps) {
            bf* dest=buf+(step%2)*stage;
            int k0=step*64;
            #pragma unroll
            for(int off=0;off<192*8;off+=128) {
                int p=t+off,r=p/8,col=p%8*8;
                const bf* src=r<64?x+(i0+r)*3072+k0+col:wq+map[j0+r-64]*3072+k0+col;
                copy16(dest+gsw(r,col),src);
            }
        }
        asm volatile("cp.async.commit_group;");
        if(step) {
            asm volatile("cp.async.wait_group 1;");__syncthreads();
            const bf* a=buf+((step-1)%2)*stage;
            #pragma unroll
            for(int d=0;d<64;d+=16) group_mma<true>(c,desc(a+d),desc(a+64*64+d));
            WG_COMMIT();WG_WAIT();
            __syncthreads();
        }
    }

    }else{
    // Integer MMA groups are separately rescaled along K before accumulating.
    __shared__ __align__(8) unsigned long long barriers[2];
    if(!t){
        init_transaction(barriers);init_transaction(barriers+1);
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        load_iq_stage(bytes,vals,rows,i0,j0,0,barriers);
    }
    __syncthreads();
    for(int g=0;g<QCUT/QG;g++){
        int z[64]={};
        WG_FENCE();
        #pragma unroll
        for(int step=0;step<QG/128;step++){
            int slot=g*(QG/128)+step;
            signed char* tile=bytes+(slot%2)*192*128;
            if(t==0 && slot+1<QCUT/128)
                load_iq_stage(bytes+((slot+1)%2)*192*128,vals,rows,i0,j0,slot+1,barriers+((slot+1)%2));
            wait_bulk(barriers+slot%2,(slot/2)&1);
            #pragma unroll
            for(int d=0;d<128;d+=32)smma(z,desc(tile+d),desc(tile+64*128+d));
            WG_COMMIT();WG_WAIT();__syncthreads();
        }
        int r=i0+t/32*16+(t%32)/4, col=rows+j0+t%4*2;
        float sx=scales[r*(QCUT/QG)+g],sy=scales[(r+8)*(QCUT/QG)+g];
        #pragma unroll
        for(int j=0;j<16;j++){
            float w0=scales[(col+8*j)*(QCUT/QG)+g],w1=scales[(col+8*j+1)*(QCUT/QG)+g];
            c[4*j]=fmaf(z[4*j],sx*w0,c[4*j]);c[4*j+1]=fmaf(z[4*j+1],sx*w1,c[4*j+1]);
            c[4*j+2]=fmaf(z[4*j+2],sy*w0,c[4*j+2]);c[4*j+3]=fmaf(z[4*j+3],sy*w1,c[4*j+3]);
        }
    }
    }
    int r=i0+t/32*16+(t%32)/4,col=j0+t%4*2;
    #pragma unroll
    for(int j=0;j<16;j++){
        *(half2*)(raw+r*1024+col+j*8)=__floats2half2_rn(c[4*j],c[4*j+1]);
        *(half2*)(raw+(r+8)*1024+col+j*8)=__floats2half2_rn(c[4*j+2],c[4*j+3]);
    }
}
__global__ void gather_norm(const half* raw,const int* inverse,const bf* weight,const float2* table,half* q,int rows,int tc,int skip,const float* mult){
    int t=threadIdx.x,l=t%32,h=t/32,row=skip+blockIdx.x;float v[4],sq=0;
    #pragma unroll
    for(int j=0;j<4;j++){int d=j*32+l;v[j]=__half2float(raw[row*1024+inverse[h*128+d]]);sq+=v[j]*v[j];}
    float inv=rsqrtf(wsum(sq)*(1.f/128)+1.e-5f);
    #pragma unroll
    for(int j=0;j<4;j++)v[j]*=inv*__bfloat162float(weight[j*32+l]);
    float2 cs=table[(tc+row)*32+l];float x=v[0],y=v[1];v[0]=x*cs.x-y*cs.y;v[1]=y*cs.x+x*cs.y;
    if(!mult){
        #pragma unroll
        for(int j=0;j<4;j++)q[(row*8+h)*128+j*32+l]=__float2half_rn(v[j]);
        return;
    }
    #pragma unroll
    for(int j=0;j<4;j++)v[j]*=mult[j*32+l];
    #pragma unroll
    for(int delta=1;delta<32;delta*=2){
        #pragma unroll
        for(int j=0;j<4;j++){float other=__shfl_xor_sync(~0u,v[j],delta);v[j]=(l&delta)?other-v[j]:v[j]+other;}
    }
    float a=v[0],b=v[1],c=v[2],e=v[3];v[0]=a+b+c+e;v[1]=a-b+c-e;v[2]=a+b-c-e;v[3]=a-b-c+e;
    #pragma unroll
    for(int g=0;g<SG;g++){
       float mx=0;
       #pragma unroll
       for(int j=g*(4/SG);j<(g+1)*(4/SG);j++)mx=fmaxf(mx,fabsf(v[j]));
       #pragma unroll
       for(int k=16;k;k/=2)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,k));
       float invq=mx?127.f/mx:0;
       #pragma unroll
       for(int j=g*(4/SG);j<(g+1)*(4/SG);j++)
           ((signed char*)q)[(row*8+h)*128+((j*32+l)^(h*16))]=__float2int_rn(v[j]*invq);
       if(!l)((float*)((signed char*)q+size_t(rows)*1024))[g*rows*8+row*8+h]=mx*(0.08838834764831844f/127.f);
    }

}

__global__ void balance_norms(const bf* qw,const bf* kw,float* factor){
    int d=threadIdx.x;float qa=__bfloat162float(qw[d]),ka=__bfloat162float(kw[d]);
    float q2=qa*qa,k2=ka*ka;
    if(d<64){qa=__bfloat162float(qw[d^32]);ka=__bfloat162float(kw[d^32]);q2+=qa*qa;k2+=ka*ka;}
    float f=sqrtf(sqrtf((k2+1e-8f)/(q2+1e-8f)));factor[d]=f;factor[d+128]=1.f/f;
}
__global__ void quant_vec(const half* src,signed char* dst,float* scales,int rows,const float* balance) {
 int t=threadIdx.x,w=t/32,l=t%32,r=blockIdx.x*8+w;if(r>=rows)return;
 float v[4];
 #pragma unroll
 for(int j=0;j<4;j++)v[j]=__half2float(src[r*128+j*32+l])*balance[j*32+l];
 #pragma unroll
 for(int delta=1;delta<=16;delta*=2){
    #pragma unroll
    for(int j=0;j<4;j++){float partner=__shfl_xor_sync(0xffffffff,v[j],delta);v[j]=(l&delta)?partner-v[j]:v[j]+partner;}
 }
 float a=v[0],b=v[1],c=v[2],e=v[3];
 v[0]=a+b+c+e;v[1]=a-b+c-e;v[2]=a+b-c-e;v[3]=a-b-c+e;
 #pragma unroll
 for(int g=0;g<SG;g++){
    float mx=0;
    #pragma unroll
    for(int j=g*(4/SG);j<(g+1)*(4/SG);j++)mx=fmaxf(mx,fabsf(v[j]));
    #pragma unroll
    for(int d=16;d;d/=2)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d));
    
    float best_err=3.4e38f, level=127.f,unit=mx?1.f/mx:0.f;
    #pragma unroll
    for(int trial=0;trial<KCHOICE;trial++){
        float top=127.f-trial*.45f;
        float err=0.f, inv=unit*top, scale=mx/top;
        #pragma unroll
 for(int j=0;j<4;j++){
            float value=v[j];
            float delta=fmaf(rintf(value*inv),scale,-value);
            err=fmaf(delta,delta,err);
        }
        #pragma unroll
        for(int b=16;b;b/=2)err+=__shfl_xor_sync(~0u,err,b);
        if(err<best_err){best_err=err;level=top;}
    }
    float inv=unit*level;
    
    #pragma unroll
    for(int j=g*(4/SG);j<(g+1)*(4/SG);j++)dst[r*128+((j*32+l)^((r&7)*16))]=__float2int_rn(v[j]*inv);
    if(!l)scales[g*rows+r]=mx*(0.08838834764831844f/level);
 }
}
__global__ void quant_cache(const bf* cache,const bf* weight,const float2* table,signed char* dst,float* scales,int rows,const float* balance){
 int t=threadIdx.x,l=t%32,r=blockIdx.x*8+t/32;if(r>=rows)return;
 float v[4],ss=0;
 #pragma unroll
 for(int j=0;j<4;j++){
     int d=l+j*32;float total=0.f;
     #pragma unroll
     for(int tok=0;tok<4;tok++)total+=__bfloat162float(cache[(size_t(r)*4+tok)*128+d]);
     v[j]=__bfloat162float(__float2bfloat16_rn(total*.25f)); ss+=v[j]*v[j];
 }
 float inv=rsqrtf(wsum(ss)*(1.f/128)+1.e-5f);
 #pragma unroll
 for(int j=0;j<4;j++)v[j]*=inv*__bfloat162float(weight[l+j*32]);
 float2 trig=table[r*4*32+l];float x=v[0],y=v[1];
 v[0]=x*trig.x-y*trig.y;v[1]=y*trig.x+x*trig.y;
 #pragma unroll
 for(int j=0;j<4;j++)v[j]=__half2float(__float2half_rn(v[j]))*balance[j*32+l];
 #pragma unroll
 for(int delta=1;delta<=16;delta*=2){
    #pragma unroll
    for(int j=0;j<4;j++){float partner=__shfl_xor_sync(0xffffffff,v[j],delta);v[j]=(l&delta)?partner-v[j]:v[j]+partner;}
 }
 float a=v[0],b=v[1],c=v[2],e=v[3];
 v[0]=a+b+c+e;v[1]=a-b+c-e;v[2]=a+b-c-e;v[3]=a-b-c+e;
 #pragma unroll
 for(int g=0;g<SG;g++){
    float mx=0;
    #pragma unroll
    for(int j=g*(4/SG);j<(g+1)*(4/SG);j++)mx=fmaxf(mx,fabsf(v[j]));
    #pragma unroll
    for(int d=16;d;d/=2)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d));
    
    float best_err=3.4e38f, level=127.f,unit=mx?1.f/mx:0.f;
    #pragma unroll
    for(int trial=0;trial<KCHOICE;trial++){
        float top=127.f-trial*.45f;
        float err=0.f, inv=unit*top, scale=mx/top;
        #pragma unroll
 for(int j=0;j<4;j++){
            float value=v[j];
            float delta=fmaf(rintf(value*inv),scale,-value);
            err=fmaf(delta,delta,err);
        }
        #pragma unroll
        for(int b=16;b;b/=2)err+=__shfl_xor_sync(~0u,err,b);
        if(err<best_err){best_err=err;level=top;}
    }
    float inv=unit*level;
    
    #pragma unroll
    for(int j=g*(4/SG);j<(g+1)*(4/SG);j++)dst[r*128+((j*32+l)^((r&7)*16))]=__float2int_rn(v[j]*inv);
    if(!l)scales[g*rows+r]=mx*(0.08838834764831844f/level);
 }
}

#if QUERY==8
__device__ __forceinline__ void stream_mma(int(&z)[32],unsigned long long a,unsigned long long b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
 asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1;" : "+r"(z[0]),"+r"(z[1]),"+r"(z[2]),"+r"(z[3]),"+r"(z[4]),"+r"(z[5]),"+r"(z[6]),"+r"(z[7]),"+r"(z[8]),"+r"(z[9]),"+r"(z[10]),"+r"(z[11]),"+r"(z[12]),"+r"(z[13]),"+r"(z[14]),"+r"(z[15]),"+r"(z[16]),"+r"(z[17]),"+r"(z[18]),"+r"(z[19]),"+r"(z[20]),"+r"(z[21]),"+r"(z[22]),"+r"(z[23]),"+r"(z[24]),"+r"(z[25]),"+r"(z[26]),"+r"(z[27]),"+r"(z[28]),"+r"(z[29]),"+r"(z[30]),"+r"(z[31]):"l"(a),"l"(b));
#else
    int lane=threadIdx.x%32,warp=(threadIdx.x%128)/32,row=warp*16+lane%16;
    unsigned abase=(unsigned(a)&0x3fff)<<4,bbase=(unsigned(b)&0x3fff)<<4;
    unsigned ptr=(abase+row*128+lane/16*16)^((row&7)*16),av[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(av[0]),"=r"(av[1]),"=r"(av[2]),"=r"(av[3]):"r"(ptr));
    #pragma unroll
    for(int col=0;col<64;col+=16){
        int br=col+lane%8+lane/16*8;unsigned addr=(bbase+br*128+(lane/8%2)*16)^((br&7)*16),bv[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bv[0]),"=r"(bv[1]),"=r"(bv[2]),"=r"(bv[3]):"r"(addr));
        #pragma unroll
        for(int j=0;j<2;j++){int* d=z+col/2+j*4;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(bv[2*j]),"r"(bv[2*j+1]));
        }
    }
#endif
}
#elif QUERY==32
__device__ __forceinline__ void stream_mma(int(&z)[128],unsigned long long a,unsigned long long b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
 asm volatile("wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1;" : "+r"(z[0]),"+r"(z[1]),"+r"(z[2]),"+r"(z[3]),"+r"(z[4]),"+r"(z[5]),"+r"(z[6]),"+r"(z[7]),"+r"(z[8]),"+r"(z[9]),"+r"(z[10]),"+r"(z[11]),"+r"(z[12]),"+r"(z[13]),"+r"(z[14]),"+r"(z[15]),"+r"(z[16]),"+r"(z[17]),"+r"(z[18]),"+r"(z[19]),"+r"(z[20]),"+r"(z[21]),"+r"(z[22]),"+r"(z[23]),"+r"(z[24]),"+r"(z[25]),"+r"(z[26]),"+r"(z[27]),"+r"(z[28]),"+r"(z[29]),"+r"(z[30]),"+r"(z[31]),"+r"(z[32]),"+r"(z[33]),"+r"(z[34]),"+r"(z[35]),"+r"(z[36]),"+r"(z[37]),"+r"(z[38]),"+r"(z[39]),"+r"(z[40]),"+r"(z[41]),"+r"(z[42]),"+r"(z[43]),"+r"(z[44]),"+r"(z[45]),"+r"(z[46]),"+r"(z[47]),"+r"(z[48]),"+r"(z[49]),"+r"(z[50]),"+r"(z[51]),"+r"(z[52]),"+r"(z[53]),"+r"(z[54]),"+r"(z[55]),"+r"(z[56]),"+r"(z[57]),"+r"(z[58]),"+r"(z[59]),"+r"(z[60]),"+r"(z[61]),"+r"(z[62]),"+r"(z[63]),"+r"(z[64]),"+r"(z[65]),"+r"(z[66]),"+r"(z[67]),"+r"(z[68]),"+r"(z[69]),"+r"(z[70]),"+r"(z[71]),"+r"(z[72]),"+r"(z[73]),"+r"(z[74]),"+r"(z[75]),"+r"(z[76]),"+r"(z[77]),"+r"(z[78]),"+r"(z[79]),"+r"(z[80]),"+r"(z[81]),"+r"(z[82]),"+r"(z[83]),"+r"(z[84]),"+r"(z[85]),"+r"(z[86]),"+r"(z[87]),"+r"(z[88]),"+r"(z[89]),"+r"(z[90]),"+r"(z[91]),"+r"(z[92]),"+r"(z[93]),"+r"(z[94]),"+r"(z[95]),"+r"(z[96]),"+r"(z[97]),"+r"(z[98]),"+r"(z[99]),"+r"(z[100]),"+r"(z[101]),"+r"(z[102]),"+r"(z[103]),"+r"(z[104]),"+r"(z[105]),"+r"(z[106]),"+r"(z[107]),"+r"(z[108]),"+r"(z[109]),"+r"(z[110]),"+r"(z[111]),"+r"(z[112]),"+r"(z[113]),"+r"(z[114]),"+r"(z[115]),"+r"(z[116]),"+r"(z[117]),"+r"(z[118]),"+r"(z[119]),"+r"(z[120]),"+r"(z[121]),"+r"(z[122]),"+r"(z[123]),"+r"(z[124]),"+r"(z[125]),"+r"(z[126]),"+r"(z[127]):"l"(a),"l"(b));
#else
    int lane=threadIdx.x%32,warp=(threadIdx.x%128)/32,row=warp*16+lane%16;
    unsigned abase=(unsigned(a)&0x3fff)<<4,bbase=(unsigned(b)&0x3fff)<<4;
    unsigned ptr=(abase+row*128+lane/16*16)^((row&7)*16),av[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(av[0]),"=r"(av[1]),"=r"(av[2]),"=r"(av[3]):"r"(ptr));
    #pragma unroll
    for(int col=0;col<256;col+=16){
        int br=col+lane%8+lane/16*8;unsigned addr=(bbase+br*128+(lane/8%2)*16)^((br&7)*16),bv[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bv[0]),"=r"(bv[1]),"=r"(bv[2]),"=r"(bv[3]):"r"(addr));
        #pragma unroll
        for(int j=0;j<2;j++){int* d=z+col/2+j*4;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(bv[2*j]),"r"(bv[2*j+1]));
        }
    }
#endif
}
#else
__device__ __forceinline__ void stream_mma(int(&z)[64],unsigned long long a,unsigned long long b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
 asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1;" : "+r"(z[0]),"+r"(z[1]),"+r"(z[2]),"+r"(z[3]),"+r"(z[4]),"+r"(z[5]),"+r"(z[6]),"+r"(z[7]),"+r"(z[8]),"+r"(z[9]),"+r"(z[10]),"+r"(z[11]),"+r"(z[12]),"+r"(z[13]),"+r"(z[14]),"+r"(z[15]),"+r"(z[16]),"+r"(z[17]),"+r"(z[18]),"+r"(z[19]),"+r"(z[20]),"+r"(z[21]),"+r"(z[22]),"+r"(z[23]),"+r"(z[24]),"+r"(z[25]),"+r"(z[26]),"+r"(z[27]),"+r"(z[28]),"+r"(z[29]),"+r"(z[30]),"+r"(z[31]),"+r"(z[32]),"+r"(z[33]),"+r"(z[34]),"+r"(z[35]),"+r"(z[36]),"+r"(z[37]),"+r"(z[38]),"+r"(z[39]),"+r"(z[40]),"+r"(z[41]),"+r"(z[42]),"+r"(z[43]),"+r"(z[44]),"+r"(z[45]),"+r"(z[46]),"+r"(z[47]),"+r"(z[48]),"+r"(z[49]),"+r"(z[50]),"+r"(z[51]),"+r"(z[52]),"+r"(z[53]),"+r"(z[54]),"+r"(z[55]),"+r"(z[56]),"+r"(z[57]),"+r"(z[58]),"+r"(z[59]),"+r"(z[60]),"+r"(z[61]),"+r"(z[62]),"+r"(z[63]):"l"(a),"l"(b));
#else
    int lane=threadIdx.x%32,warp=(threadIdx.x%128)/32,row=warp*16+lane%16;
    unsigned abase=(unsigned(a)&0x3fff)<<4,bbase=(unsigned(b)&0x3fff)<<4;
    unsigned ptr=(abase+row*128+lane/16*16)^((row&7)*16),av[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(av[0]),"=r"(av[1]),"=r"(av[2]),"=r"(av[3]):"r"(ptr));
    #pragma unroll
    for(int col=0;col<128;col+=16){
        int br=col+lane%8+lane/16*8;unsigned addr=(bbase+br*128+(lane/8%2)*16)^((br&7)*16),bv[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(bv[0]),"=r"(bv[1]),"=r"(bv[2]),"=r"(bv[3]):"r"(addr));
        #pragma unroll
        for(int j=0;j<2;j++){int* d=z+col/2+j*4;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(bv[2*j]),"r"(bv[2*j+1]));
        }
    }
#endif
}
#endif
static inline dim3 score_grid(int x,int y){return ORDERK==1?dim3(y,x):dim3(x,y);}
__global__ void score_stream(const signed char* q,const signed char* k,const float* qs,
        const float* ks,unsigned* scores,int tq,int tc,int blocks,int padded,int rowBase=0) {
    int xb=blockIdx.x,yb=blockIdx.y;
#if ORDERK==1
    xb=blockIdx.y;yb=blockIdx.x;
#elif ORDERK>1
    // Traverse small rectangles to keep the same query and key tiles in L2.
    int linear=blockIdx.x+blockIdx.y*gridDim.x;
    int span=gridDim.x*ORDERK, y0=(linear/span)*ORDERK;
    int rowsHere=min(int(ORDERK),int(gridDim.y)-y0);
    xb=(linear%span)/rowsHere;yb=y0+(linear%span)%rowsHere;
#endif
    int tid=threadIdx.x,l=tid%32,w=tid/32;
    int qi=rowBase+yb*QUERY,ki=xb*64*KTILES;
    int end=min(blocks,(tc+qi+QUERY-1)/4+1-32);
    if(ki>=end || tc+qi+QUERY-1<2176)return;
    extern __shared__ __align__(1024) signed char qtile[]; auto ktile=(signed char (*)[64*128])(qtile+QUERY*8*128);
    __shared__ __align__(8) unsigned long long bars[2];
    __shared__ float2 normqs[QUERY][4];
    __shared__ float undo[QUERY];
    if(tid<QUERY*4){
         int j=tid/4;
         float2 v=*(const float2*)(qs+(qi+j)*8+(tid%4)*2);
         float m=fmaxf(v.x,v.y);
         m=fmaxf(m,__shfl_xor_sync(~0u,m,1));m=fmaxf(m,__shfl_xor_sync(~0u,m,2));
         float scale=m?__uint_as_float((__float_as_uint(m)&0x7f800000u)+(10u<<23)):1.f;
         normqs[j][tid%4]=make_float2(v.x/scale,v.y/scale);
         if(!(tid&3))undo[j]=scale;
    }
    if(!tid){
        init_transaction(bars);init_transaction(bars+1);
        asm volatile("fence.proxy.async.shared::cta;":::"memory");
        expect_bytes(bars,QUERY*8*128+64*128);
        load_bulk(qtile,q+qi*8*128,QUERY*8*128,bars);
        load_bulk(ktile[0],k+ki*128,64*128,bars);
    }
    __syncthreads();
    for(int jj=0;jj<KTILES && ki+64*jj<end;jj++){
        int col=ki+64*jj,slot=jj%2;
        if(tid==0 && jj+1<KTILES && col+64<end){
            expect_bytes(bars+1-slot,64*128);
            load_bulk(ktile[1-slot],k+(col+64)*128,64*128,bars+1-slot);
        }
        wait_bulk(bars+slot,(jj/2)&1);
        int acc[QUERY*4]={}; WG_FENCE();
        #pragma unroll
        for(int d=0;d<128;d+=32)stream_mma(acc,desc(ktile[slot]+d),desc(qtile+d));
        WG_COMMIT();WG_WAIT();__syncthreads();
        auto tmp=(unsigned short (*)[64])ktile[slot];
        int r=w*16+l/4;
        float k0=ks[col+r],k1=ks[col+r+8];
        #pragma unroll
        for(int base=0;base<QUERY;base+=4){
            half2 v[4];
            #pragma unroll
            for(int j=0;j<4;j++){
                float2 sc=normqs[base+j][l%4];int a=4*(base+j);
                v[j]=__floats2half2_rn(sc.x*max(0,acc[a])+sc.y*max(0,acc[a+1]),sc.x*max(0,acc[a+2])+sc.y*max(0,acc[a+3]));
            }
            #pragma unroll
            for(int d=1;d<=2;d*=2){
                #pragma unroll
                for(int j=0;j<4;j+=2*d){
                    half2 first=v[j],second=v[j+d],send=(l&d)?first:second,own=(l&d)?second:first;
                    unsigned other=__shfl_xor_sync(~0u,*(unsigned*)&send,d);
                    v[j]=__hadd2(own,*(half2*)&other);
                }
            }
            int query=base+l%4;float2 pair=__half22float2(v[0]);
            tmp[query][r]=(__float_as_uint(pair.x*(k0*undo[query]))+0x4000u)>>15;
            tmp[query][r+8]=(__float_as_uint(pair.y*(k1*undo[query]))+0x4000u)>>15;
        }
        __syncthreads();
        for(int i=tid;i<QUERY*8;i+=blockDim.x){
            ((int4*)((unsigned short*)scores+size_t(qi+i/8)*padded+col))[i%8]=((int4*)tmp)[i];
        }
        __syncthreads();
    }
}

__global__ void coarse_score(const signed char* q,const signed char* k,const float* qs,const float* ks,unsigned* scores,int tq,int tc,int blocks,int padded) {
 int t=threadIdx.x,w=t/32,l=t%32,qi=blockIdx.y*16,ki=blockIdx.x*64;
 if(ki>=(tc+min(qi+15,tq-1))/4+1-32 || tc+qi+15<2176)return;
 __shared__ __align__(1024) signed char tile[192*128];
 for(int i=t;i<192*8;i+=128){int r=i/8,c=i%8*16;
  copy16(tile+r*128+(c^((r&7)*16)),r<64?k+(ki+r)*128+c:q+(qi*8+r-64)*128+c);
 }
 asm volatile("cp.async.commit_group;");asm volatile("cp.async.wait_group 0;");__syncthreads();
 int z[64]={};WG_FENCE();
 #pragma unroll
 for(int d=0;d<128;d+=32)smma(z,desc(tile+d),desc(tile+64*128+d));
 WG_COMMIT();WG_WAIT();
 __syncthreads();float (*tmp)[64]=(float (*)[64])tile;
 #pragma unroll
 for(int j=0;j<16;j++){
  float2 sc=*(const float2*)(qs+(qi+j)*8+l%4*2);
  float f0,f1;
#if COMMON_SCALE
  f0=(max(0,z[4*j])+max(0,z[4*j+1]))*(1.f/512);
  f1=(max(0,z[4*j+2])+max(0,z[4*j+3]))*(1.f/512);
#else
  f0=sc.x*max(0,z[4*j])+sc.y*max(0,z[4*j+1]);
  f1=sc.x*max(0,z[4*j+2])+sc.y*max(0,z[4*j+3]);
#endif
  half2 v=__floats2half2_rn(f0,f1);
  #pragma unroll
  for(int u=1;u<=2;u*=2){
    unsigned x=__shfl_xor_sync(~0u,*(unsigned*)&v,u);
    v=__hadd2(v,*(half2*)&x);
  }
  if(l%4==0){
   int k=w*16+l/4;float2 pair=__half22float2(v);
   tmp[j][k]=pair.x*ks[ki+k];tmp[j][k+8]=pair.y*ks[ki+k+8];
  }
 }
 __syncthreads();
 for(int i=t;i<16*64;i+=128)((unsigned short*)scores)[(qi+i/64)*padded+ki+i%64]=(__float_as_uint(tmp[i/64][i%64])+0x4000u)>>15;
}
template<int Threads,int Items>
__global__ void bronze_vecselect(const unsigned short* scores,int* out,int tq,int tc,int pitch,int rowBase=0) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32, row=blockIdx.x+rowBase;
    int pos=tc+row%tq, n=pos/4+1-32;
    int* dst=out+size_t(row)*2176;
    if(n<=512){
        for(int i=threadIdx.x;i<2176;i+=Threads) dst[i]=i<=pos?i:-1;
        return;
    }
    constexpr int bins=Threads*Items==8192?PC_BINS:1024;
    __shared__ unsigned hist[bins*2],warpMax[32],base,cut,needed;
    __shared__ int matches[32],above[32];
    __shared__ int chosenIds[1?512:1];
    const int start=threadIdx.x*Items;
    const auto* src=scores+size_t(row)*pitch;
    uint4 words[Items/8];unsigned mx=0;
    #pragma unroll
    for(int j=0;j<Items/8;j++){
        uint4 v=*(const uint4*)(src+start+8*j);
        if(start+8*j+7>=n){
            #pragma unroll
            for(int u=0;u<8;u++)if(start+8*j+u>=n)((unsigned short*)&v)[u]=0;
        }
        words[j]=v;
        mx=__vmaxu2(mx,__vmaxu2(__vmaxu2(v.x,v.y),__vmaxu2(v.z,v.w)));
    }
    mx=max(mx>>16,mx&65535u);
    mx=__reduce_max_sync(~0u,mx);
    if(!lane)warpMax[warp]=mx;
    for(int j=threadIdx.x;j<bins*2;j+=Threads)hist[j]=0;
    __syncthreads();
    if(warp==0){
        unsigned hi=__reduce_max_sync(~0u,lane<Threads/32?warpMax[lane]:0);
        if(!lane)base=hi>bins-1?hi-(bins-1):0;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<Items;j++){
        unsigned v=((unsigned short*)words)[j],bin=v-base;
        if(bin<bins && (v || start+j<n))atomicAdd(hist+(warp%2)*bins+bin,1u);
    }
    __syncthreads();
    if constexpr(2>1){
        for(int b=threadIdx.x;b<bins;b+=Threads){
            unsigned v=hist[b];
            #pragma unroll
            for(int j=1;j<2;j++)v+=hist[j*bins+b];
            hist[b]=v;
        }
        __syncthreads();
    }
    for(int group=warp;group<bins/32;group+=Threads/32){
        unsigned cnt=__reduce_add_sync(~0u,hist[group*32+lane]);
        if(!lane)warpMax[group]=cnt;
    }
    __syncthreads();
    if(warp==0) {
        unsigned own=lane<bins/32?warpMax[lane]:0,sum=own;
        for(int i=1;i<32;i*=2){unsigned x=__shfl_down_sync(~0u,sum,i);if(lane+i<32)sum+=x;}
        unsigned flags=__ballot_sync(~0u,sum>=512 && sum-own<512);
        if(flags){
            int g=__ffs(flags)-1;
            int left=512-__shfl_sync(~0u,sum-own,g);
            own=hist[g*32+lane];sum=own;
            for(int i=1;i<32;i*=2){unsigned x=__shfl_down_sync(~0u,sum,i);if(lane+i<32)sum+=x;}
            if(sum>=left && sum-own<left){cut=base+g*32+lane;needed=left-(sum-own);}
        } else if(!lane)cut=~0u;
    }
    __syncthreads();
    if(cut==~0u) {
        // Irregular score distributions can put the order statistic below the
        // histogram. Recover the exact encoded cutoff by counting the full row.
        unsigned lo=0,hi=base;
        while(lo+1<hi){
            unsigned mid=(lo+hi)/2;int hits=0;
            #pragma unroll
            for(int j=0;j<Items;j++)hits+=((unsigned short*)words)[j]>=mid && start+j<n;
            hits=__reduce_add_sync(~0u,hits);if(!lane)above[warp]=hits;
            __syncthreads();
            int total=0;for(int i=0;i<Threads/32;i++)total+=above[i];
            __syncthreads();
            if(total>=512)lo=mid;else hi=mid;
        }
        int hits=0;
        #pragma unroll
        for(int j=0;j<Items;j++)hits+=((unsigned short*)words)[j]>lo && start+j<n;
        hits=__reduce_add_sync(~0u,hits);if(!lane)above[warp]=hits;
        __syncthreads();
        if(threadIdx.x==0){int total=0;for(int i=0;i<Threads/32;i++)total+=above[i];needed=512-total;cut=lo;}
        __syncthreads();
    }
    unsigned am=0,em=0,th=cut;
    #pragma unroll
    for(int j=0;j<Items;j++){
        unsigned x=((unsigned short*)words)[j];am|=unsigned(x>th)<<j;em|=unsigned(x==th && start+j<n)<<j;
    }
    unsigned ac=__popc(am),ec=__popc(em),pa=ac,pe=ec;
    #pragma unroll
    for(int delta=1;delta<32;delta*=2){
        unsigned a=__shfl_up_sync(~0u,pa,delta),b=__shfl_up_sync(~0u,pe,delta);
        if(lane>=delta){pa+=a;pe+=b;}
    }
    if(lane==31){above[warp]=pa;matches[warp]=pe;}
    __syncthreads();pa-=ac;pe-=ec;
    pa+=__reduce_add_sync(~0u,lane<warp?above[lane]:0);
    pe+=__reduce_add_sync(~0u,lane<warp?matches[lane]:0);
    unsigned outidx=pa+min(pe,needed);int left=max(0,int(needed)-int(pe));
    if(left>=int(ec))am|=em;
    else for(int j=0;j<left;j++){am|=em&-em;em&=em-1;}
    while(am){
        int col=start+__ffs(am)-1;am&=am-1;
        if constexpr(1)chosenIds[outidx]=col;
        else ((int4*)dst)[outidx]=make_int4(col*4,col*4+1,col*4+2,col*4+3);
        outidx++;
    }
    if constexpr(1){__syncthreads();for(int v=threadIdx.x;v<512;v+=Threads){int col=chosenIds[v]*4;((int4*)dst)[v]=make_int4(col,col+1,col+2,col+3);}}
    if(threadIdx.x<128){int v=4*n+threadIdx.x;dst[2048+threadIdx.x]=v<=pos?v:-1;}
}
template<int Threads,int Items>
__global__ void packed_select(const unsigned short* scores,int* out,int tq,int tc,int pitch,int rowBase=0) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32, row=blockIdx.x+rowBase;
    int pos=tc+row%tq, n=pos/4+1-32;
    int* dst=out+size_t(row)*2176;
    if(n<=512){
        for(int i=threadIdx.x;i<2176;i+=Threads) dst[i]=i<=pos?i:-1;
        return;
    }
    constexpr int bins=Threads*Items==8192?PC_BINS:1024;
    __shared__ unsigned hist[bins],warpMax[32],base,cut,needed;
    __shared__ int matches[32],above[32];
    __shared__ int chosenIds[OUTMODE?512:1];
    const int start=threadIdx.x*Items;
    unsigned val[Items],mx=0;
    const auto* src=scores+size_t(row)*pitch;
    #pragma unroll
    for(int j=0;j<Items;j+=8){
        uint4 z=make_uint4(0,0,0,0);
        if(start+j<pitch)z=((const uint4*)(src+start))[j/8];
        #pragma unroll
        for(int u=0;u<8;u++){
            unsigned v=(((unsigned*)&z)[u/2]>>((u%2)*16))&65535;
            val[j+u]=v;
            if(start+j+u<n)mx=max(mx,v);
        }
    }
    mx=__reduce_max_sync(~0u,mx);
    if(!lane)warpMax[warp]=mx;
    for(int j=threadIdx.x;j<bins;j+=Threads)hist[j]=0;
    __syncthreads();
    if(warp==0){
        unsigned hi=__reduce_max_sync(~0u,lane<Threads/32?warpMax[lane]:0);
        if(!lane)base=hi>bins-1?hi-(bins-1):0;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<Items;j++){
        unsigned bin=val[j]-base;
        if(bin<bins && start+j<n)atomicAdd(hist+bin,1);
    }
    __syncthreads();
    for(int group=warp;group<bins/32;group+=Threads/32){
        unsigned cnt=__reduce_add_sync(~0u,hist[group*32+lane]);
        if(!lane)warpMax[group]=cnt;
    }
    __syncthreads();
    if(warp==0) {
        unsigned own=lane<bins/32?warpMax[lane]:0,sum=own;
        for(int i=1;i<32;i*=2){unsigned x=__shfl_down_sync(~0u,sum,i);if(lane+i<32)sum+=x;}
        unsigned flags=__ballot_sync(~0u,sum>=512 && sum-own<512);
        if(flags){
            int g=__ffs(flags)-1;
            int left=512-__shfl_sync(~0u,sum-own,g);
            own=hist[g*32+lane];sum=own;
            for(int i=1;i<32;i*=2){unsigned x=__shfl_down_sync(~0u,sum,i);if(lane+i<32)sum+=x;}
            if(sum>=left && sum-own<left){cut=base+g*32+lane;needed=left-(sum-own);}
        } else if(!lane)cut=~0u;
    }
    __syncthreads();
    if(cut==~0u) {
        // Irregular score distributions can put the order statistic below the
        // histogram. Recover the exact encoded cutoff by counting the full row.
        unsigned lo=0,hi=base;
        while(lo+1<hi){
            unsigned mid=(lo+hi)/2;int hits=0;
            #pragma unroll
            for(int j=0;j<Items;j++)hits+=val[j]>=mid && start+j<n;
            hits=__reduce_add_sync(~0u,hits);if(!lane)above[warp]=hits;
            __syncthreads();
            int total=0;for(int i=0;i<Threads/32;i++)total+=above[i];
            __syncthreads();
            if(total>=512)lo=mid;else hi=mid;
        }
        int hits=0;
        #pragma unroll
        for(int j=0;j<Items;j++)hits+=val[j]>lo && start+j<n;
        hits=__reduce_add_sync(~0u,hits);if(!lane)above[warp]=hits;
        __syncthreads();
        if(threadIdx.x==0){int total=0;for(int i=0;i<Threads/32;i++)total+=above[i];needed=512-total;cut=lo;}
        __syncthreads();
    }
    unsigned gt=0,eq=0;
    #pragma unroll
    for(int j=0;j<Items;j++){
        unsigned v=val[j];gt|=unsigned(start+j<n && v>cut)<<j;
        eq|=unsigned(start+j<n && v==cut)<<j;
    }
    unsigned counts=(__popc(eq)<<16)|__popc(gt);
    unsigned tail=counts;
    #pragma unroll
    for(int d=1;d<32;d*=2){unsigned p=__shfl_up_sync(~0u,tail,d);if(lane>=d)tail+=p;}
    if(lane==31)above[warp]=tail;
    __syncthreads();
    unsigned prefix=__reduce_add_sync(~0u,lane<warp?unsigned(above[lane]):0u)+tail-counts;
    int prevA=prefix&65535,prevE=prefix>>16;
    int dest=prevA+min(int(needed),prevE),left=int(needed)-prevE;
    if(left>=__popc(eq))gt|=eq;
    else while(left-->0 && eq){unsigned low=eq&-eq;eq^=low;gt|=low;}
    while(gt){
        int first=__ffs(gt)-1;int col=start+first;
        if constexpr(OUTMODE)chosenIds[dest]=col;
        else ((int4*)dst)[dest]=make_int4(col*4,col*4+1,col*4+2,col*4+3);
        gt&=gt-1;dest++;
    }
    if constexpr(OUTMODE){__syncthreads();for(int i=threadIdx.x;i<512;i+=Threads){int k=chosenIds[i]*4;((int4*)dst)[i]=make_int4(k,k+1,k+2,k+3);}}
    if(threadIdx.x<128){int v=4*n+threadIdx.x;dst[2048+threadIdx.x]=v<=pos?v:-1;}
}

#ifndef PN
#define PN 64
#endif
__device__ __forceinline__ void small_mma(float (&c)[PN/2],unsigned long long a,unsigned long long b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#if PN==16
asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]):"l"(a),"l"(b));
#endif
#if PN==32
asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]):"l"(a),"l"(b));
#endif
#if PN==64
asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]):"l"(a),"l"(b));
#endif
#if PN==128
asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),"+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),"+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),"+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),"+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),"+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),"+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31]),"+f"(c[32]),"+f"(c[33]),"+f"(c[34]),"+f"(c[35]),"+f"(c[36]),"+f"(c[37]),"+f"(c[38]),"+f"(c[39]),"+f"(c[40]),"+f"(c[41]),"+f"(c[42]),"+f"(c[43]),"+f"(c[44]),"+f"(c[45]),"+f"(c[46]),"+f"(c[47]),"+f"(c[48]),"+f"(c[49]),"+f"(c[50]),"+f"(c[51]),"+f"(c[52]),"+f"(c[53]),"+f"(c[54]),"+f"(c[55]),"+f"(c[56]),"+f"(c[57]),"+f"(c[58]),"+f"(c[59]),"+f"(c[60]),"+f"(c[61]),"+f"(c[62]),"+f"(c[63]):"l"(a),"l"(b));
#endif
#else
    warp_tile<true,PN>(c,a,b);
#endif
}
template<int Split> __global__ void compact_project(const bf* x,const bf* wq,const bf* wk,float* proj,int rows,int width,int tc) {
    int i0=blockIdx.y*64,j0=blockIdx.x*PN,t=threadIdx.x;
    if(tc+i0+63<2176 && j0<1024 && rows>256) return;
    const bf* weights=(j0<1024?wq+j0*3072:wk+(j0-1024)*3072);
    extern __shared__ __align__(1024) bf buf[];
    constexpr int stage=(64+PN)*64, steps=48/Split;
    float c[PN/2]={};
    WG_FENCE();
    for(int step=0;step<steps+1;step++) {
        if(step<steps) {
            bf* dest=buf+(step%2)*stage;
            int k0=(step+blockIdx.z*steps)*64;
            #pragma unroll
            for(int off=0;off<(64+PN)*8;off+=128) {
                int p=t+off,r=p/8,col=p%8*8;
                const bf* src=r<64?x+(i0+r)*3072+k0+col:weights+(r-64)*3072+k0+col;
                copy16(dest+gsw(r,col),src);
            }
        }
        asm volatile("cp.async.commit_group;");
        if(step) {
            asm volatile("cp.async.wait_group 1;");__syncthreads();
            const bf* a=buf+((step-1)%2)*stage;
            #pragma unroll
            for(int d=0;d<64;d+=16) small_mma(c,desc(a+d),desc(a+64*64+d));
            WG_COMMIT();WG_WAIT();
            __syncthreads();
        }
    }
    int r=i0+t/32*16+(t%32)/4,col=j0+(t%4)*2;
    half* partial=(half*)proj+size_t(blockIdx.z)*rows*width;
    #pragma unroll
    for(int j=0;j<PN/8;j++) {
        *(half2*)(partial+r*width+col+j*8)=__floats2half2_rn(c[j*4],c[j*4+1]);
        *(half2*)(partial+(r+8)*width+col+j*8)=__floats2half2_rn(c[j*4+2],c[j*4+3]);
    }
}
__global__ void small_angles(float2* cs,int tc){int i=threadIdx.x;float c,s;sincosf((tc+i/32)*(1.f/powf(10000.f,(i%32)*(1.f/32))),&s,&c);cs[i]=make_float2(c,s);}
template<int S> __global__ void compact_reduce(const float* raw,const bf* nw,half* q,int rows,int tc,const float2* trig){
    int t=threadIdx.x,w=t/32,l=t%32,row=blockIdx.x;
    const half* src=(const half*)raw+(row*8+w)*128+l*4;
    float v[4]={};cudaGridDependencySynchronize();
    #pragma unroll
    for(int split=0;split<S;split++){
        uint2 pair=*(const uint2*)(src+size_t(split)*rows*1024);
        float2 a=__half22float2(*(half2*)&pair.x),b=__half22float2(*(half2*)&pair.y);
        v[0]+=a.x;v[1]+=a.y;v[2]+=b.x;v[3]+=b.y;
    }
    float ss=0;
    #pragma unroll
    for(int j=0;j<4;j++)ss+=v[j]*v[j];
    float inv=rsqrtf(wsum(ss)*(1.f/128)+1e-5f);
    uint2 weights=*(const uint2*)(nw+l*4);
    #pragma unroll
    for(int j=0;j<4;j++)v[j]*=inv*__bfloat162float(((bf*)&weights)[j]);
    #pragma unroll
    for(int j=0;j<4;j++){
        float other=__shfl_xor_sync(~0u,v[j],8);if(l<16){float2 cs=trig[(row%8)*32+(l%8)*4+j];v[j]=v[j]*cs.x+(l<8?-other:other)*cs.y;}
    }
    int rr=((row%8)*8+w),qbatch=row/8;
    #pragma unroll
    for(int j=0;j<4;j+=2){
        int ch=l*4+j,th=rr/16*32+(rr%8)*4+(ch%8)/2,reg=((ch%16)/8)*2+rr%16/8;
        ((half2*)q)[((qbatch*8+ch/16)*128+th)*4+reg]=__floats2half2_rn(v[j],v[j+1]);
    }
}
template<int S> __global__ void bronze_long_reduce(const float* raw,const bf* nw,half* q,int rows,int tc,const float2* trig,const bf* keynorm=nullptr){
    int t=threadIdx.x,w=t/32,l=t%32,row=blockIdx.x;
    const half* src=(const half*)raw+(row*8+w)*128+l*4;
    float v[4]={};cudaGridDependencySynchronize();
    #pragma unroll
    for(int split=0;split<S;split++){
        uint2 pair=*(const uint2*)(src+size_t(split)*rows*1024);
        float2 a=__half22float2(*(half2*)&pair.x),b=__half22float2(*(half2*)&pair.y);
        v[0]+=a.x;v[1]+=a.y;v[2]+=b.x;v[3]+=b.y;
    }
    float ss=0;
    #pragma unroll
    for(int j=0;j<4;j++)ss+=v[j]*v[j];
    float inv=rsqrtf(wsum(ss)*(1.f/128)+1e-5f);
    uint2 weights=*(const uint2*)(nw+l*4);
    #pragma unroll
    for(int j=0;j<4;j++)v[j]*=inv*__bfloat162float(((bf*)&weights)[j]);
    #pragma unroll
    for(int j=0;j<4;j++){
        float other=__shfl_xor_sync(~0u,v[j],8);if(l<16){float2 cs=trig[(row%8)*32+(l%8)*4+j];v[j]=v[j]*cs.x+(l<8?-other:other)*cs.y;}
    }
    if(keynorm && l>=16){
        #pragma unroll
        for(int j=0;j<4;j++)v[j]*=__bfloat162float(keynorm[l*4+j]);
    }
    int rr=((row%8)*8+w),qbatch=row/8;
    #pragma unroll
    for(int j=0;j<4;j+=2){
        int ch=l*4+j,th=rr/16*32+(rr%8)*4+(ch%8)/2,reg=((ch%16)/8)*2+rr%16/8;
        ((half2*)q)[((qbatch*8+ch/16)*128+th)*4+reg]=__floats2half2_rn(v[j],v[j+1]);
    }
}

#ifndef CHUNK
#define CHUNK 1024
#endif
#ifndef SUBNT
#define SUBNT 128
#endif
#ifndef SUBRANK
#define SUBRANK 29
#endif
__global__ void partial_subset(const unsigned* scores,unsigned* pairs,int* counts,int tc,int pitch){
    int row=blockIdx.y,t=threadIdx.x,w=t/32,l=t%32,chunk=blockIdx.x,begin=chunk*CHUNK;
    int n=(tc+row%8)/4+1-32;
    const unsigned* src=scores+size_t(row)*pitch;
    unsigned a=src[l*(pitch/32)+w*4];
    #pragma unroll
    for(int size=2;size<=32;size*=2){
        #pragma unroll
        for(int d=size/2;d;d/=2){unsigned o=__shfl_xor_sync(~0u,a,d);a=bool(l&size)==bool(l&d)?min(a,o):max(a,o);}
    }
    __shared__ float cuts[SUBNT/32];if(l==SUBRANK)cuts[w]=__uint_as_float(a);
    __syncthreads();
    float val=0;
    #pragma unroll
    for(int v=0;v<SUBNT/32;v++)val+=cuts[v]*(32.f/SUBNT);
    unsigned floor=__float_as_uint(val);
    constexpr int V=CHUNK/SUBNT;unsigned raw[V],m[V];int cnt=0;
    int first=begin+w*32*V+l;
    #pragma unroll
    for(int j=0;j<V;j++){int p=first+j*32;raw[j]=p<n?src[p]:0;m[j]=__ballot_sync(~0u,p<n&&raw[j]>=floor);cnt+=__popc(m[j]);}
    __shared__ int wins[SUBNT/32];if(!l)wins[w]=cnt;__syncthreads();
    int off=0;for(int z=0;z<w;z++)off+=wins[z];
    if(t==SUBNT-1)counts[row*33+chunk]=off+cnt;
    unsigned* dst=pairs+size_t(row)*pitch+begin;
    #pragma unroll
    for(int j=0;j<V;j++){if(m[j]&(1u<<l))dst[off+__popc(m[j]&((1u<<l)-1))]=(unsigned(__half_as_ushort(__float2half(__uint_as_float(raw[j]))))<<16)|(first+j*32);off+=__popc(m[j]);}
}
template<int Threads,int V> __global__ __launch_bounds__(Threads) void finish_subset(const unsigned* scores,int* out,int tq,int tc,int padded,const unsigned* pairs,int* meta) {
    int t=threadIdx.x,w=t>>5,l=t&31,row=blockIdx.x,pos=tc+row%tq,n=pos/4+1-32;
    int* dst=out+row*2176;
    if(n<=512) {for(int i=t;i<2176;i+=Threads) dst[i]=i<=pos?i:-1;return;}
    constexpr int CAP=Threads*V;
    __shared__ unsigned subset[CAP];__shared__ int offsets[33],num;
    int tiles=(n+CHUNK-1)/CHUNK;
    if(w==0){int count=l<tiles?meta[row*33+l]:0,at=count;
        #pragma unroll
        for(int d=1;d<32;d*=2){int v=__shfl_up_sync(~0u,at,d);if(l>=d)at+=v;}
        offsets[l]=at-count;if(l==31){num=at;meta[row*33+32]=(at<512||at>CAP);}
    }
    __syncthreads();if(num<512||num>CAP)return;
    for(int tile=w;tile<tiles;tile+=Threads/32){
        int end=meta[row*33+tile];int base=offsets[tile];
        for(int jj=l;jj<end;jj+=32)subset[base+jj]=pairs[size_t(row)*padded+tile*CHUNK+jj];
    }
    __syncthreads();
    const unsigned* src=subset;
    __shared__ unsigned hist[1024],group[32],maxval,threshold,remaining;
    __shared__ int great[Threads/32],same[Threads/32];
    if(t==0) maxval=0;
    #pragma unroll
    for(int z=0;z<1024/Threads;z++) hist[t+Threads*z]=0;
    __syncthreads();
    // Interleaved reads within a warp, with consecutive warps owning ordered ranges.
    int begin=w*V*32+l;
    unsigned data[V]; int bins[V];
    unsigned mx=0;
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32; data[j]=i<num?__float_as_uint(__half2float(__ushort_as_half(src[i]>>16))):0;mx=max(mx,data[j]);}
    #pragma unroll
    for(int d=16;d;d/=2) mx=max(mx,__shfl_xor_sync(0xffffffff,mx,d));
    if(!l) atomicMax(&maxval,mx);
    __syncthreads();
    float scale=maxval?1023.f/__uint_as_float(maxval):0.f;
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32;bins[j]=i<num?int(min(1023u,__float2uint_rn(__uint_as_float(data[j])*scale))):-1;
        if(bins[j]>=0)atomicAdd(hist+bins[j],1u);
    }
    __syncthreads();
    for(int z=w;z<32;z+=Threads/32) {
        unsigned sum=hist[z*32+l];
        #pragma unroll
        for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
        if(!l) group[z]=sum;
    }
    __syncthreads();
    if(w==0) {
        unsigned sum=group[l],own=sum;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        unsigned chosen=__ballot_sync(0xffffffff,sum>=512 && sum-own<512);
        int g=__ffs(chosen)-1;
        int wanted=512-__shfl_sync(0xffffffff,sum-own,g);
        unsigned cnt=hist[g*32+l];sum=cnt;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        if(sum>=wanted && sum-cnt<wanted) {threshold=g*32+l;remaining=wanted-(sum-cnt);}
    }
    __syncthreads();
    int gcount=0,ecount=0;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        gcount+=__popc(__ballot_sync(0xffffffff,b>(int)threshold));
        ecount+=__popc(__ballot_sync(0xffffffff,b==(int)threshold));
    }
    if(!l) {great[w]=gcount;same[w]=ecount;}
    __syncthreads();
    int eq=0,gt=0;
    for(int j=0;j<w;j++){eq+=same[j];gt+=great[j];}
    int dest=gt+min(eq,(int)remaining),left=max(0,(int)remaining-eq);
    unsigned lower=(1u<<l)-1;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        unsigned ties=__ballot_sync(0xffffffff,b==(int)threshold);
        bool take=b>(int)threshold || (b==(int)threshold && __popc(ties&lower)<left);
        left-=__popc(ties);
        unsigned active=__ballot_sync(0xffffffff,take);
        if(take){int k=4*(src[i]&65535);((int4*)dst)[dest+__popc(active&lower)]=make_int4(k,k+1,k+2,k+3);}
        dest+=__popc(active);
    }
    if(t<128) dst[2048+t]=n*4+t<=pos?n*4+t:-1;
}
template<int Threads,int V> __global__ __launch_bounds__(Threads) void fallback_subset(const unsigned* scores,int* out,int tq,int tc,int padded,const int* counts) {
    int t=threadIdx.x,w=t>>5,l=t&31,row=blockIdx.x,pos=tc+row%tq,n=pos/4+1-32;
    if(!counts[row*33+32])return;
    int* dst=out+row*2176;
    if(n<=512) {for(int i=t;i<2176;i+=Threads) dst[i]=i<=pos?i:-1;return;}
    const unsigned* src=scores+size_t(row)*padded;
    __shared__ unsigned hist[1024],group[32],maxval,threshold,remaining;
    __shared__ int great[Threads/32],same[Threads/32];
    if(t==0) maxval=0;
    #pragma unroll
    for(int z=0;z<1024/Threads;z++) hist[t+Threads*z]=0;
    __syncthreads();
    // Interleaved reads within a warp, with consecutive warps owning ordered ranges.
    int begin=w*V*32+l;
    unsigned data[V]; int bins[V];
    unsigned mx=0;
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32; data[j]=i<n?src[i]:0;mx=max(mx,data[j]);}
    #pragma unroll
    for(int d=16;d;d/=2) mx=max(mx,__shfl_xor_sync(0xffffffff,mx,d));
    if(!l) atomicMax(&maxval,mx);
    __syncthreads();
    float scale=maxval?1023.f/__uint_as_float(maxval):0.f;
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32;bins[j]=i<n?int(min(1023u,__float2uint_rn(__uint_as_float(data[j])*scale))):-1;
        if(bins[j]>=0)atomicAdd(hist+bins[j],1u);
    }
    __syncthreads();
    for(int z=w;z<32;z+=Threads/32) {
        unsigned sum=hist[z*32+l];
        #pragma unroll
        for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
        if(!l) group[z]=sum;
    }
    __syncthreads();
    if(w==0) {
        unsigned sum=group[l],own=sum;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        unsigned chosen=__ballot_sync(0xffffffff,sum>=512 && sum-own<512);
        int g=__ffs(chosen)-1;
        int wanted=512-__shfl_sync(0xffffffff,sum-own,g);
        unsigned cnt=hist[g*32+l];sum=cnt;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        if(sum>=wanted && sum-cnt<wanted) {threshold=g*32+l;remaining=wanted-(sum-cnt);}
    }
    __syncthreads();
    int gcount=0,ecount=0;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        gcount+=__popc(__ballot_sync(0xffffffff,b>(int)threshold));
        ecount+=__popc(__ballot_sync(0xffffffff,b==(int)threshold));
    }
    if(!l) {great[w]=gcount;same[w]=ecount;}
    __syncthreads();
    int eq=0,gt=0;
    for(int j=0;j<w;j++){eq+=same[j];gt+=great[j];}
    int dest=gt+min(eq,(int)remaining),left=max(0,(int)remaining-eq);
    unsigned lower=(1u<<l)-1;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        unsigned ties=__ballot_sync(0xffffffff,b==(int)threshold);
        bool take=b>(int)threshold || (b==(int)threshold && __popc(ties&lower)<left);
        left-=__popc(ties);
        unsigned active=__ballot_sync(0xffffffff,take);
        if(take) ((int4*)dst)[dest+__popc(active&lower)]=make_int4(4*i,4*i+1,4*i+2,4*i+3);
        dest+=__popc(active);
    }
    if(t<128) dst[2048+t]=n*4+t<=pos?n*4+t:-1;
}
struct DecodePlan {
    const void* p[10]{};int b=0,c=0;cudaGraphExec_t exec{};
};

// The SM90a kernels below are compiled from the CUDA definitions in this file.
// Plain PTX keeps the warp-group instructions available when the caller builds
// its outer translation unit for the generic SM90 target.
template<int Threads,int V> __global__ __launch_bounds__(Threads) void early_select(const unsigned* scores,int* out,int tq,int tc,int padded) {
    int t=threadIdx.x,w=t>>5,l=t&31,row=blockIdx.x,pos=tc+row%tq,n=pos/4+1-32;
    int* dst=out+row*2176;
    if(n<=512) {for(int i=t;i<2176;i+=Threads) dst[i]=i<=pos?i:-1;return;}
    const unsigned* src=scores+size_t(row)*padded;
    __shared__ unsigned hist[1024],group[32],maxval,threshold,remaining;
    __shared__ int great[Threads/32],same[Threads/32];
    if(t==0) maxval=0;
    #pragma unroll
    for(int z=0;z<1024/Threads;z++) hist[t+Threads*z]=0;
    __syncthreads();
    // Interleaved reads within a warp, with consecutive warps owning ordered ranges.
    int begin=w*V*32+l;
    unsigned data[V]; int bins[V];
    unsigned mx=0;cudaGridDependencySynchronize();
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32; data[j]=i<n?src[i]:0;mx=max(mx,data[j]);}
    mx=__reduce_max_sync(~0u,mx);
    if(!l) atomicMax(&maxval,mx);
    __syncthreads();
    float scale=maxval?1023.f/__uint_as_float(maxval):0.f;
    #pragma unroll
    for(int j=0;j<V;j++){int i=begin+j*32;bins[j]=i<n?int(min(1023u,__float2uint_rn(__uint_as_float(data[j])*scale))):-1;
        if(bins[j]>=0)atomicAdd(hist+bins[j],1u);
    }
    __syncthreads();
    for(int z=w;z<32;z+=Threads/32) {
        unsigned sum=hist[z*32+l];
        sum=__reduce_add_sync(~0u,sum);
        if(!l) group[z]=sum;
    }
    __syncthreads();
    if(w==0) {
        unsigned sum=group[l],own=sum;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        unsigned chosen=__ballot_sync(0xffffffff,sum>=512 && sum-own<512);
        int g=__ffs(chosen)-1;
        int wanted=512-__shfl_sync(0xffffffff,sum-own,g);
        unsigned cnt=hist[g*32+l];sum=cnt;
        #pragma unroll
        for(int d=1;d<32;d*=2) {unsigned v=__shfl_down_sync(0xffffffff,sum,d);if(l+d<32)sum+=v;}
        if(sum>=wanted && sum-cnt<wanted) {threshold=g*32+l;remaining=wanted-(sum-cnt);}
    }
    __syncthreads();
    int gcount=0,ecount=0;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        gcount+=__popc(__ballot_sync(0xffffffff,b>(int)threshold));
        ecount+=__popc(__ballot_sync(0xffffffff,b==(int)threshold));
    }
    if(!l) {great[w]=gcount;same[w]=ecount;}
    __syncthreads();
    int eq=__reduce_add_sync(~0u,l<w?same[l]:0),gt=__reduce_add_sync(~0u,l<w?great[l]:0);
    int dest=gt+min(eq,(int)remaining),left=max(0,(int)remaining-eq);
    unsigned lower=(1u<<l)-1;
    #pragma unroll
    for(int j=0;j<V;j++) {
        int i=begin+j*32;
        int b=bins[j];
        unsigned ties=__ballot_sync(0xffffffff,b==(int)threshold);
        bool take=b>(int)threshold || (b==(int)threshold && __popc(ties&lower)<left);
        left-=__popc(ties);
        unsigned active=__ballot_sync(0xffffffff,take);
        if(take) ((int4*)dst)[dest+__popc(active&lower)]=make_int4(4*i,4*i+1,4*i+2,4*i+3);
        dest+=__popc(active);
    }
    if(t<128) dst[2048+t]=n*4+t<=pos?n*4+t:-1;
}
template<int Th,int N>
__global__ __launch_bounds__(Th) void sparse_max_select(const unsigned short* scores,const unsigned short* mx,int* out,int* retry,int tc){
    int row=blockIdx.x,t=threadIdx.x,l=t%32,w=t/32,pos=tc+row%8,n=pos/4+1-32;
    const auto src=scores+(size_t)row*N;const auto ms=mx+(size_t)row*(N/8);int* dst=out+(size_t)row*2176;
    constexpr int V=N/(8*Th),W=Th/32,Bins=512;
    __shared__ unsigned hist[Bins],sumW[32],equalW[32],floor,cut,needed,fine[4],selected[512];
    const int ng=(n+7)/8;
    int sampleAt=w*(N/8/W)+l;
    unsigned sample=true?ms[min(ng-1,sampleAt)]:src[min(n-1,w*(N/W)+l*8)];
    #pragma unroll
    for(int k=2;k<=32;k*=2){
        #pragma unroll
        for(int j=k/2;j;j/=2){unsigned y=__shfl_xor_sync(~0u,sample,j);sample=(((l&k)==0)==((l&j)==0))?min(sample,y):max(sample,y);}
    }
    if(l==27)sumW[w]=sample;
    for(int j=t;j<Bins;j+=Th)hist[j]=0;
    if(t<4)fine[t]=0;__syncthreads();
    if(!w){unsigned avg=__reduce_add_sync(~0u,l<W?sumW[l]:0u)/W;if(!l)floor=(avg>12?avg-12:0)&~3u;}
    __syncthreads();
    unsigned packed[V][4];unsigned fl=floor;
    #pragma unroll
    for(int j=0;j<V;j++){
        int g=t*V+j;uint4 v={};
        if(ms[g]>=fl && g*8<n){
            v=*(const uint4*)(src+g*8);unsigned m[4]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for(int u=0;u<8;u++){unsigned x=(m[u/2]>>(16*(u&1)))&65535;if(x>=fl && g*8+u<n)atomicAdd(hist+min(511u,(x-fl)>>2),1u);}
        }
        packed[j][0]=v.x;packed[j][1]=v.y;packed[j][2]=v.z;packed[j][3]=v.w;
    }
    __syncthreads();
    for(int g=w;g<16;g+=W){unsigned v=__reduce_add_sync(~0u,hist[g*32+l]);if(!l)sumW[g]=v;}
    __syncthreads();
    if(!w){
        unsigned own=l<16?sumW[l]:0u,v=own;
        #pragma unroll
        for(int i=1;i<32;i*=2){unsigned y=__shfl_down_sync(~0u,v,i);if(l+i<32)v+=y;}
        unsigned flags=__ballot_sync(~0u,v>=512 && v-own<512);
        if(!flags){if(!l){retry[row]=1;cut=65536;}}
        else{
            int g=__ffs(flags)-1;unsigned left=512-__shfl_sync(~0u,v-own,g);
            own=hist[g*32+l];v=own;
            #pragma unroll
            for(int i=1;i<32;i*=2){unsigned y=__shfl_down_sync(~0u,v,i);if(l+i<32)v+=y;}
            if(v>=left && v-own<left){bool fail=g*32+l==511;cut=fail?65536:fl+(g*32+l)*4;needed=left-(v-own);retry[row]=fail;}
        }
    }
    __syncthreads();if(cut==65536)return;
    unsigned coarse=cut,high=0;
    #pragma unroll
    for(int j=0;j<V;j++){
        #pragma unroll
        for(int u=0;u<8;u++){unsigned x=(packed[j][u/2]>>(16*(u&1)))&65535u;if(x-coarse<4 && (t*V+j)*8+u<n)atomicAdd(fine+(x&3),1u);}
    }
    __syncthreads();
    if(!t){unsigned left=needed;for(int j=3;j>=0;j--){if(fine[j]>=left){cut=coarse+j;needed=left;break;}left-=fine[j];}}
    __syncthreads();
    unsigned xcut=cut,budget=needed,maskA[V],maskE[V],ac=0,ec=0;
    #pragma unroll
    for(int j=0;j<V;j++){
        unsigned a=0,e=0;
        #pragma unroll
        for(int u=0;u<8;u++){unsigned x=(packed[j][u/2]>>(16*(u&1)))&65535u;a|=(x>xcut && (t*V+j)*8+u<n)<<u;e|=(x==xcut && (t*V+j)*8+u<n)<<u;}
        maskA[j]=a;maskE[j]=e;ac+=__popc(a);ec+=__popc(e);
    }
    unsigned pa=ac,pe=ec;
    #pragma unroll
    for(int d=1;d<32;d*=2){unsigned ia=__shfl_up_sync(~0u,pa,d),ie=__shfl_up_sync(~0u,pe,d);if(l>=d){pa+=ia;pe+=ie;}}
    if(l==31){sumW[w]=pa;equalW[w]=pe;}__syncthreads();pa-=ac;pe-=ec;
    pa+=__reduce_add_sync(~0u,l<w?sumW[l]:0);pe+=__reduce_add_sync(~0u,l<w?equalW[l]:0);
    int dest=pa+min(pe,budget),left=int(budget)-int(pe);
    #pragma unroll
    for(int j=0;j<V;j++){
        unsigned e=maskE[j],m=maskA[j];int k=min(max(0,left),__popc(e));
        if(k==__popc(e))m|=e;else for(int z=0;z<k;z++){m|=e&-e;e&=e-1;}
        left-=k;
        while(m){selected[dest++]=(t*V+j)*8+__ffs(m)-1;m&=m-1;}
    }
    __syncthreads();
    for(int i=t;i<512;i+=Th){int k=selected[i]*4;((int4*)dst)[i]=make_int4(k,k+1,k+2,k+3);}
    if(t<128)dst[2048+t]=n*4+t<=pos?n*4+t:-1;
}
template<int Threads,int Items>
__global__ __launch_bounds__(Threads) void recover_max(const unsigned short* scores,int* out,int tq,int tc,int pitch,const int* retry) {
    if(!retry[blockIdx.x])return;
    int lane=threadIdx.x%32, warp=threadIdx.x/32, row=blockIdx.x;
    int pos=tc+row%tq, n=pos/4+1-32;
    int* dst=out+size_t(row)*2176;
    if(n<=512){
        for(int i=threadIdx.x;i<2176;i+=Threads) dst[i]=i<=pos?i:-1;
        return;
    }
    __shared__ unsigned hist[1024],warpMax[32],base,cut,needed;
    __shared__ int matches[32],above[32];
    const int start=warp*Items*32;
    unsigned val[Items], mx=0;
    const auto* src=scores+size_t(row)*pitch;
    #pragma unroll
    for(int j=0;j<Items;j++) {
        int col=start+j*32+lane;
        val[j]=col<n?src[col]:0;
        mx=max(mx,val[j]);
    }
    mx=__reduce_max_sync(~0u,mx);
    if(!lane)warpMax[warp]=mx;
    for(int j=threadIdx.x;j<1024;j+=Threads)hist[j]=0;
    __syncthreads();
    if(warp==0){
        unsigned hi=__reduce_max_sync(~0u,lane<Threads/32?warpMax[lane]:0);
        if(!lane)base=hi>1023?hi-1023:0;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<Items;j++){
        unsigned bin=val[j]-base;
        if(bin<1024 && start+j*32+lane<n)atomicAdd(hist+bin,1);
    }
    __syncthreads();
    for(int group=warp;group<32;group+=Threads/32){
        unsigned cnt=__reduce_add_sync(~0u,hist[group*32+lane]);
        if(!lane)warpMax[group]=cnt;
    }
    __syncthreads();
    if(warp==0) {
        unsigned own=warpMax[lane],sum=own;
        for(int i=1;i<32;i*=2){unsigned x=__shfl_down_sync(~0u,sum,i);if(lane+i<32)sum+=x;}
        unsigned flags=__ballot_sync(~0u,sum>=512 && sum-own<512);
        if(flags){
            int g=__ffs(flags)-1;
            int left=512-__shfl_sync(~0u,sum-own,g);
            own=hist[g*32+lane];sum=own;
            for(int i=1;i<32;i*=2){unsigned x=__shfl_down_sync(~0u,sum,i);if(lane+i<32)sum+=x;}
            if(sum>=left && sum-own<left){cut=base+g*32+lane;needed=left-(sum-own);}
        } else if(!lane)cut=~0u;
    }
    __syncthreads();
    if(cut==~0u) {
        // Irregular score distributions can put the order statistic below the
        // histogram. Recover the exact encoded cutoff by counting the full row.
        unsigned lo=0,hi=base;
        while(lo+1<hi){
            unsigned mid=(lo+hi)/2;int hits=0;
            #pragma unroll
            for(int j=0;j<Items;j++)hits+=val[j]>=mid && start+j*32+lane<n;
            hits=__reduce_add_sync(~0u,hits);if(!lane)above[warp]=hits;
            __syncthreads();
            int total=0;for(int i=0;i<Threads/32;i++)total+=above[i];
            __syncthreads();
            if(total>=512)lo=mid;else hi=mid;
        }
        int hits=0;
        #pragma unroll
        for(int j=0;j<Items;j++)hits+=val[j]>lo && start+j*32+lane<n;
        hits=__reduce_add_sync(~0u,hits);if(!lane)above[warp]=hits;
        __syncthreads();
        if(threadIdx.x==0){int total=0;for(int i=0;i<Threads/32;i++)total+=above[i];needed=512-total;cut=lo;}
        __syncthreads();
    }
    int a=0,e=0;
    unsigned gt[Items],eq[Items];
    #pragma unroll
    for(int j=0;j<Items;j++) {
        int col=start+j*32+lane;
        gt[j]=__ballot_sync(~0u,col<n && val[j]>cut);
        eq[j]=__ballot_sync(~0u,col<n && val[j]==cut);
        a+=__popc(gt[j]);e+=__popc(eq[j]);
    }
    if(!lane){above[warp]=a;matches[warp]=e;}
    __syncthreads();
    int startA=0,startE=0;
    for(int i=0;i<warp;i++){startA+=above[i];startE+=matches[i];}
    int used=min(int(needed),startE),dest=startA+used,left=needed-used;
    unsigned before=(1u<<lane)-1;
    #pragma unroll
    for(int j=0;j<Items;j++){
        unsigned ties=eq[j],take=gt[j];
        int eqRank=__popc(ties&before);
        bool chosen=((take>>lane)&1u)||(((ties>>lane)&1u)&&eqRank<left);
        unsigned mask=__ballot_sync(~0u,chosen);
        int col=start+j*32+lane;
        if(chosen)((int4*)dst)[dest+__popc(mask&before)]=make_int4(col*4,col*4+1,col*4+2,col*4+3);
        dest+=__popc(mask);left-=__popc(ties);
    }
    if(threadIdx.x<128){int v=4*n+threadIdx.x;dst[2048+threadIdx.x]=v<=pos?v:-1;}
}

// The SM90a kernels below are compiled from the CUDA definitions in this file.
// Plain PTX keeps the warp-group instructions available when the caller builds
// its outer translation unit for the generic SM90 target.

// The SM90a kernels below are compiled from the CUDA definitions in this file.
// Plain PTX keeps the warp-group instructions available when the caller builds
// its outer translation unit for the generic SM90 target.
static const char sm90a_ptx[]=R"SM90_PTX(
.version 9.0
.target sm_90a
.address_size 64
.extern .shared .align 1024 .b8 buf[];
.extern .shared .align 1024 .b8 qtile[];
.extern .shared .align 1024 .b8 data[];
.global .align 4 .b8 __cudart_i2opi_f[24] = {65, 144, 67, 60, 153, 149, 98, 219, 192, 221, 52, 245, 209, 87, 39, 252, 41, 21, 68, 78, 110, 131, 249, 162};
.visible .entry _Z12score_streamPKaS0_PKfS2_Pjiiiii(
	.param .u64 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_0,
	.param .u64 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_1,
	.param .u64 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_2,
	.param .u64 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_3,
	.param .u64 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_4,
	.param .u32 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_5,
	.param .u32 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_6,
	.param .u32 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_7,
	.param .u32 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_8,
	.param .u32 _Z12score_streamPKaS0_PKfS2_Pjiiiii_param_9
)
{
	.reg .pred 	%p<35>;
	.reg .f32 	%f<238>;
	.reg .b32 	%r<893>;
	.reg .b64 	%rd<79>;
	.shared .align 8 .b8 _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4bars[16];
	.shared .align 8 .b8 _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE6normqs[256];
	.shared .align 4 .b8 _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4undo[32];
	ld.param.u64 	%rd6, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_0];
	ld.param.u64 	%rd7, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_1];
	ld.param.u64 	%rd8, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_2];
	ld.param.u64 	%rd9, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_3];
	ld.param.u64 	%rd10, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_4];
	ld.param.u32 	%r19, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_6];
	ld.param.u32 	%r20, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_7];
	ld.param.u32 	%r18, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_8];
	ld.param.u32 	%r21, [_Z12score_streamPKaS0_PKfS2_Pjiiiii_param_9];
	cvta.to.global.u64 	%rd1, %rd10;
	mov.u32 	%r1, %tid.x;
	mov.u32 	%r22, %ctaid.x;
	shl.b32 	%r23, %r22, 3;
	add.s32 	%r2, %r23, %r21;
	mov.u32 	%r3, %ctaid.y;
	shl.b32 	%r4, %r3, 7;
	add.s32 	%r24, %r2, %r19;
	add.s32 	%r25, %r24, 7;
	shr.s32 	%r26, %r25, 31;
	shr.u32 	%r27, %r26, 30;
	add.s32 	%r28, %r25, %r27;
	shr.s32 	%r29, %r28, 2;
	add.s32 	%r30, %r29, -31;
	min.s32 	%r5, %r30, %r20;
	setp.ge.s32 	%p1, %r4, %r5;
	setp.lt.s32 	%p2, %r24, 2169;
	or.pred  	%p3, %p2, %p1;
	@%p3 bra 	$L__BB17_16;
	setp.gt.s32 	%p4, %r1, 31;
	@%p4 bra 	$L__BB17_4;
	shr.s32 	%r31, %r1, 31;
	shr.u32 	%r32, %r31, 30;
	add.s32 	%r33, %r1, %r32;
	shr.s32 	%r6, %r33, 2;
	add.s32 	%r34, %r2, %r6;
	shl.b32 	%r35, %r34, 3;
	cvt.s64.s32 	%rd11, %r35;
	and.b32  	%r36, %r33, -4;
	sub.s32 	%r37, %r1, %r36;
	shl.b32 	%r38, %r37, 1;
	mov.u32 	%r39, 1;
	cvt.s64.s32 	%rd12, %r38;
	add.s64 	%rd13, %rd11, %rd12;
	cvta.to.global.u64 	%rd14, %rd8;
	shl.b64 	%rd15, %rd13, 2;
	add.s64 	%rd16, %rd14, %rd15;
	ld.global.v2.f32 	{%f2, %f3}, [%rd16];
	max.f32 	%f6, %f2, %f3;
	mov.b32 	%r40, %f6;
	mov.u32 	%r41, 31;
	mov.u32 	%r42, -1;
	shfl.sync.bfly.b32 	%r43|%p5, %r40, %r39, %r41, %r42;
	mov.b32 	%f7, %r43;
	max.f32 	%f8, %f6, %f7;
	mov.b32 	%r44, %f8;
	mov.u32 	%r45, 2;
	shfl.sync.bfly.b32 	%r46|%p6, %r44, %r45, %r41, %r42;
	mov.b32 	%f9, %r46;
	max.f32 	%f10, %f8, %f9;
	setp.neu.f32 	%p7, %f10, 0f00000000;
	mov.b32 	%r47, %f10;
	and.b32  	%r48, %r47, 2139095040;
	add.s32 	%r49, %r48, 83886080;
	mov.b32 	%f11, %r49;
	selp.f32 	%f1, %f11, 0f3F800000, %p7;
	shl.b32 	%r50, %r6, 5;
	mov.u32 	%r51, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE6normqs;
	add.s32 	%r52, %r51, %r50;
	shl.b32 	%r53, %r37, 3;
	add.s32 	%r54, %r52, %r53;
	div.rn.f32 	%f12, %f3, %f1;
	div.rn.f32 	%f13, %f2, %f1;
	st.shared.v2.f32 	[%r54], {%f13, %f12};
	and.b32  	%r55, %r1, 3;
	setp.ne.s32 	%p8, %r55, 0;
	@%p8 bra 	$L__BB17_4;
	shl.b32 	%r56, %r6, 2;
	mov.u32 	%r57, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4undo;
	add.s32 	%r58, %r57, %r56;
	st.shared.f32 	[%r58], %f1;
$L__BB17_4:
	setp.ne.s32 	%p9, %r1, 0;
	@%p9 bra 	$L__BB17_6;
	mov.u32 	%r59, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4bars;
	mbarrier.init.shared::cta.b64 [%r59], 1;
	add.s32 	%r60, %r59, 8;
	mbarrier.init.shared::cta.b64 [%r60], 1;
	fence.proxy.async.shared::cta;
	mov.u32 	%r62, 16384;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r59], %r62;
	shl.b32 	%r69, %r2, 10;
	cvt.s64.s32 	%rd19, %r69;
	add.s64 	%rd17, %rd6, %rd19;
	mov.u32 	%r63, qtile;
	mov.u32 	%r67, 8192;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r63],[%rd17],%r67,[%r59];
	shl.b32 	%r70, %r3, 14;
	cvt.s64.s32 	%rd20, %r70;
	add.s64 	%rd18, %rd7, %rd20;
	add.s32 	%r66, %r63, 8192;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r66],[%rd18],%r67,[%r59];
$L__BB17_6:
	bar.sync 	0;
	cvt.s64.s32 	%rd2, %r18;
	mov.u32 	%r7, %ntid.x;
	add.s32 	%r8, %r4, 64;
	setp.ge.s32 	%p11, %r8, %r5;
	or.pred  	%p12, %p9, %p11;
	@%p12 bra 	$L__BB17_8;
	mov.u32 	%r76, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4bars;
	add.s32 	%r75, %r76, 8;
	mov.u32 	%r74, 8192;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r75], %r74;
	shl.b32 	%r77, %r3, 14;
	or.b32  	%r78, %r77, 8192;
	cvt.s64.s32 	%rd22, %r78;
	add.s64 	%rd21, %rd7, %rd22;
	mov.u32 	%r79, qtile;
	add.s32 	%r73, %r79, 16384;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r73],[%rd21],%r74,[%r75];
$L__BB17_8:
	shr.s32 	%r368, %r1, 31;
	shr.u32 	%r369, %r368, 27;
	add.s32 	%r370, %r1, %r369;
	and.b32  	%r371, %r370, -32;
	sub.s32 	%r372, %r1, %r371;
	shr.s32 	%r373, %r370, 5;
	shl.b32 	%r374, %r373, 4;
	shr.s32 	%r375, %r372, 31;
	shr.u32 	%r376, %r375, 30;
	add.s32 	%r377, %r372, %r376;
	shr.s32 	%r378, %r377, 2;
	add.s32 	%r379, %r374, %r378;
	and.b32  	%r380, %r377, -4;
	sub.s32 	%r381, %r372, %r380;
	setp.gt.s32 	%p13, %r1, 63;
	mov.u32 	%r80, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4bars;
	mov.u32 	%r146, 0;
	{ .reg .pred p; waitLoop: mbarrier.try_wait.parity.shared::cta.b64 p,[%r80],%r146; @!p bra.uni waitLoop; }
	wgmma.fence.sync.aligned;
	mov.u32 	%r382, qtile;
	shr.u32 	%r383, %r382, 4;
	and.b32  	%r384, %r383, 16382;
	cvt.u64.u32 	%rd31, %r384;
	or.b64  	%rd24, %rd31, 4611686293305360384;
	add.s32 	%r385, %r382, 8192;
	shr.u32 	%r386, %r385, 4;
	and.b32  	%r387, %r386, 16383;
	cvt.u64.u32 	%rd32, %r387;
	or.b64  	%rd23, %rd32, 4611686293305360384;
	mov.u32 	%r147, %r146;
	mov.u32 	%r148, %r146;
	mov.u32 	%r149, %r146;
	mov.u32 	%r150, %r146;
	mov.u32 	%r151, %r146;
	mov.u32 	%r152, %r146;
	mov.u32 	%r153, %r146;
	mov.u32 	%r154, %r146;
	mov.u32 	%r155, %r146;
	mov.u32 	%r156, %r146;
	mov.u32 	%r157, %r146;
	mov.u32 	%r158, %r146;
	mov.u32 	%r159, %r146;
	mov.u32 	%r160, %r146;
	mov.u32 	%r161, %r146;
	mov.u32 	%r162, %r146;
	mov.u32 	%r163, %r146;
	mov.u32 	%r164, %r146;
	mov.u32 	%r165, %r146;
	mov.u32 	%r166, %r146;
	mov.u32 	%r167, %r146;
	mov.u32 	%r168, %r146;
	mov.u32 	%r169, %r146;
	mov.u32 	%r170, %r146;
	mov.u32 	%r171, %r146;
	mov.u32 	%r172, %r146;
	mov.u32 	%r173, %r146;
	mov.u32 	%r174, %r146;
	mov.u32 	%r175, %r146;
	mov.u32 	%r176, %r146;
	mov.u32 	%r177, %r146;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r146,%r147,%r148,%r149,%r150,%r151,%r152,%r153,%r154,%r155,%r156,%r157,%r158,%r159,%r160,%r161,%r162,%r163,%r164,%r165,%r166,%r167,%r168,%r169,%r170,%r171,%r172,%r173,%r174,%r175,%r176,%r177}, %rd23, %rd24, 1;
	add.s32 	%r388, %r382, 8224;
	shr.u32 	%r389, %r388, 4;
	and.b32  	%r390, %r389, 16383;
	cvt.u64.u32 	%rd33, %r390;
	or.b64  	%rd25, %rd33, 4611686293305360384;
	add.s32 	%r391, %r382, 32;
	shr.u32 	%r392, %r391, 4;
	and.b32  	%r393, %r392, 16382;
	cvt.u64.u32 	%rd34, %r393;
	or.b64  	%rd26, %rd34, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r146,%r147,%r148,%r149,%r150,%r151,%r152,%r153,%r154,%r155,%r156,%r157,%r158,%r159,%r160,%r161,%r162,%r163,%r164,%r165,%r166,%r167,%r168,%r169,%r170,%r171,%r172,%r173,%r174,%r175,%r176,%r177}, %rd25, %rd26, 1;
	add.s32 	%r394, %r382, 8256;
	shr.u32 	%r395, %r394, 4;
	and.b32  	%r396, %r395, 16383;
	cvt.u64.u32 	%rd35, %r396;
	or.b64  	%rd27, %rd35, 4611686293305360384;
	add.s32 	%r397, %r382, 64;
	shr.u32 	%r398, %r397, 4;
	and.b32  	%r399, %r398, 16382;
	cvt.u64.u32 	%rd36, %r399;
	or.b64  	%rd28, %rd36, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r146,%r147,%r148,%r149,%r150,%r151,%r152,%r153,%r154,%r155,%r156,%r157,%r158,%r159,%r160,%r161,%r162,%r163,%r164,%r165,%r166,%r167,%r168,%r169,%r170,%r171,%r172,%r173,%r174,%r175,%r176,%r177}, %rd27, %rd28, 1;
	add.s32 	%r400, %r382, 8288;
	shr.u32 	%r401, %r400, 4;
	and.b32  	%r402, %r401, 16383;
	cvt.u64.u32 	%rd37, %r402;
	or.b64  	%rd29, %rd37, 4611686293305360384;
	add.s32 	%r403, %r382, 96;
	shr.u32 	%r404, %r403, 4;
	and.b32  	%r405, %r404, 16382;
	cvt.u64.u32 	%rd38, %r405;
	or.b64  	%rd30, %rd38, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r146,%r147,%r148,%r149,%r150,%r151,%r152,%r153,%r154,%r155,%r156,%r157,%r158,%r159,%r160,%r161,%r162,%r163,%r164,%r165,%r166,%r167,%r168,%r169,%r170,%r171,%r172,%r173,%r174,%r175,%r176,%r177}, %rd29, %rd30, 1;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	bar.sync 	0;
	add.s32 	%r406, %r4, %r379;
	cvta.to.global.u64 	%rd39, %rd9;
	mul.wide.s32 	%rd40, %r406, 4;
	add.s64 	%rd3, %rd39, %rd40;
	ld.global.f32 	%f34, [%rd3];
	ld.global.f32 	%f35, [%rd3+32];
	shl.b32 	%r407, %r381, 3;
	mov.u32 	%r408, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE6normqs;
	add.s32 	%r9, %r408, %r407;
	ld.shared.v2.f32 	{%f36, %f37}, [%r9];
	mov.u32 	%r409, 1;
	max.s32 	%r410, %r146, 0;
	cvt.rn.f32.s32 	%f40, %r410;
	max.s32 	%r411, %r147, 0;
	cvt.rn.f32.s32 	%f41, %r411;
	mul.f32 	%f42, %f37, %f41;
	fma.rn.f32 	%f14, %f36, %f40, %f42;
	max.s32 	%r412, %r148, 0;
	cvt.rn.f32.s32 	%f43, %r412;
	max.s32 	%r413, %r149, 0;
	cvt.rn.f32.s32 	%f44, %r413;
	mul.f32 	%f45, %f37, %f44;
	fma.rn.f32 	%f15, %f36, %f43, %f45;
	{ cvt.rn.f16x2.f32 %r338, %f15, %f14; }
	ld.shared.v2.f32 	{%f46, %f47}, [%r9+32];
	max.s32 	%r414, %r150, 0;
	cvt.rn.f32.s32 	%f50, %r414;
	max.s32 	%r415, %r151, 0;
	cvt.rn.f32.s32 	%f51, %r415;
	mul.f32 	%f52, %f47, %f51;
	fma.rn.f32 	%f16, %f46, %f50, %f52;
	max.s32 	%r416, %r152, 0;
	cvt.rn.f32.s32 	%f53, %r416;
	max.s32 	%r417, %r153, 0;
	cvt.rn.f32.s32 	%f54, %r417;
	mul.f32 	%f55, %f47, %f54;
	fma.rn.f32 	%f17, %f46, %f53, %f55;
	{ cvt.rn.f16x2.f32 %r339, %f17, %f16; }
	ld.shared.v2.f32 	{%f56, %f57}, [%r9+64];
	max.s32 	%r418, %r154, 0;
	cvt.rn.f32.s32 	%f60, %r418;
	max.s32 	%r419, %r155, 0;
	cvt.rn.f32.s32 	%f61, %r419;
	mul.f32 	%f62, %f57, %f61;
	fma.rn.f32 	%f18, %f56, %f60, %f62;
	max.s32 	%r420, %r156, 0;
	cvt.rn.f32.s32 	%f63, %r420;
	max.s32 	%r421, %r157, 0;
	cvt.rn.f32.s32 	%f64, %r421;
	mul.f32 	%f65, %f57, %f64;
	fma.rn.f32 	%f19, %f56, %f63, %f65;
	{ cvt.rn.f16x2.f32 %r340, %f19, %f18; }
	ld.shared.v2.f32 	{%f66, %f67}, [%r9+96];
	max.s32 	%r422, %r158, 0;
	cvt.rn.f32.s32 	%f70, %r422;
	max.s32 	%r423, %r159, 0;
	cvt.rn.f32.s32 	%f71, %r423;
	mul.f32 	%f72, %f67, %f71;
	fma.rn.f32 	%f20, %f66, %f70, %f72;
	max.s32 	%r424, %r160, 0;
	cvt.rn.f32.s32 	%f73, %r424;
	max.s32 	%r425, %r161, 0;
	cvt.rn.f32.s32 	%f74, %r425;
	mul.f32 	%f75, %f67, %f74;
	fma.rn.f32 	%f21, %f66, %f73, %f75;
	{ cvt.rn.f16x2.f32 %r341, %f21, %f20; }
	and.b32  	%r10, %r372, 1;
	setp.eq.s32 	%p14, %r10, 0;
	selp.b32 	%r426, %r339, %r338, %p14;
	selp.b32 	%r343, %r338, %r339, %p14;
	mov.u32 	%r427, 31;
	mov.u32 	%r428, -1;
	shfl.sync.bfly.b32 	%r344|%p15, %r426, %r409, %r427, %r428;
	{add.f16x2 %r342,%r343,%r344;
}
	selp.b32 	%r429, %r341, %r340, %p14;
	selp.b32 	%r346, %r340, %r341, %p14;
	shfl.sync.bfly.b32 	%r347|%p16, %r429, %r409, %r427, %r428;
	{add.f16x2 %r345,%r346,%r347;
}
	and.b32  	%r11, %r372, 2;
	mov.u32 	%r430, 2;
	setp.eq.s32 	%p17, %r11, 0;
	selp.b32 	%r431, %r345, %r342, %p17;
	selp.b32 	%r349, %r342, %r345, %p17;
	shfl.sync.bfly.b32 	%r350|%p18, %r431, %r430, %r427, %r428;
	{add.f16x2 %r348,%r349,%r350;
}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r348;
  cvt.f32.f16 %f22, low;}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r348;
  cvt.f32.f16 %f23, high;}
	shl.b32 	%r432, %r381, 2;
	mov.u32 	%r433, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4undo;
	add.s32 	%r12, %r433, %r432;
	ld.shared.f32 	%f76, [%r12];
	mul.f32 	%f77, %f34, %f76;
	mul.f32 	%f78, %f22, %f77;
	mov.b32 	%r434, %f78;
	add.s32 	%r435, %r434, 16384;
	shr.u32 	%r436, %r435, 15;
	shl.b32 	%r437, %r381, 7;
	add.s32 	%r438, %r385, %r437;
	shl.b32 	%r439, %r379, 1;
	add.s32 	%r13, %r438, %r439;
	st.shared.u16 	[%r13], %r436;
	mul.f32 	%f79, %f35, %f76;
	mul.f32 	%f80, %f23, %f79;
	mov.b32 	%r440, %f80;
	add.s32 	%r441, %r440, 16384;
	shr.u32 	%r442, %r441, 15;
	st.shared.u16 	[%r13+16], %r442;
	ld.shared.v2.f32 	{%f81, %f82}, [%r9+128];
	max.s32 	%r443, %r162, 0;
	cvt.rn.f32.s32 	%f85, %r443;
	max.s32 	%r444, %r163, 0;
	cvt.rn.f32.s32 	%f86, %r444;
	mul.f32 	%f87, %f82, %f86;
	fma.rn.f32 	%f24, %f81, %f85, %f87;
	max.s32 	%r445, %r164, 0;
	cvt.rn.f32.s32 	%f88, %r445;
	max.s32 	%r446, %r165, 0;
	cvt.rn.f32.s32 	%f89, %r446;
	mul.f32 	%f90, %f82, %f89;
	fma.rn.f32 	%f25, %f81, %f88, %f90;
	{ cvt.rn.f16x2.f32 %r353, %f25, %f24; }
	ld.shared.v2.f32 	{%f91, %f92}, [%r9+160];
	max.s32 	%r447, %r166, 0;
	cvt.rn.f32.s32 	%f95, %r447;
	max.s32 	%r448, %r167, 0;
	cvt.rn.f32.s32 	%f96, %r448;
	mul.f32 	%f97, %f92, %f96;
	fma.rn.f32 	%f26, %f91, %f95, %f97;
	max.s32 	%r449, %r168, 0;
	cvt.rn.f32.s32 	%f98, %r449;
	max.s32 	%r450, %r169, 0;
	cvt.rn.f32.s32 	%f99, %r450;
	mul.f32 	%f100, %f92, %f99;
	fma.rn.f32 	%f27, %f91, %f98, %f100;
	{ cvt.rn.f16x2.f32 %r354, %f27, %f26; }
	ld.shared.v2.f32 	{%f101, %f102}, [%r9+192];
	max.s32 	%r451, %r170, 0;
	cvt.rn.f32.s32 	%f105, %r451;
	max.s32 	%r452, %r171, 0;
	cvt.rn.f32.s32 	%f106, %r452;
	mul.f32 	%f107, %f102, %f106;
	fma.rn.f32 	%f28, %f101, %f105, %f107;
	max.s32 	%r453, %r172, 0;
	cvt.rn.f32.s32 	%f108, %r453;
	max.s32 	%r454, %r173, 0;
	cvt.rn.f32.s32 	%f109, %r454;
	mul.f32 	%f110, %f102, %f109;
	fma.rn.f32 	%f29, %f101, %f108, %f110;
	{ cvt.rn.f16x2.f32 %r355, %f29, %f28; }
	ld.shared.v2.f32 	{%f111, %f112}, [%r9+224];
	max.s32 	%r455, %r174, 0;
	cvt.rn.f32.s32 	%f115, %r455;
	max.s32 	%r456, %r175, 0;
	cvt.rn.f32.s32 	%f116, %r456;
	mul.f32 	%f117, %f112, %f116;
	fma.rn.f32 	%f30, %f111, %f115, %f117;
	max.s32 	%r457, %r176, 0;
	cvt.rn.f32.s32 	%f118, %r457;
	max.s32 	%r458, %r177, 0;
	cvt.rn.f32.s32 	%f119, %r458;
	mul.f32 	%f120, %f112, %f119;
	fma.rn.f32 	%f31, %f111, %f118, %f120;
	{ cvt.rn.f16x2.f32 %r356, %f31, %f30; }
	selp.b32 	%r459, %r354, %r353, %p14;
	selp.b32 	%r358, %r353, %r354, %p14;
	shfl.sync.bfly.b32 	%r359|%p19, %r459, %r409, %r427, %r428;
	{add.f16x2 %r357,%r358,%r359;
}
	selp.b32 	%r460, %r356, %r355, %p14;
	selp.b32 	%r361, %r355, %r356, %p14;
	shfl.sync.bfly.b32 	%r362|%p20, %r460, %r409, %r427, %r428;
	{add.f16x2 %r360,%r361,%r362;
}
	selp.b32 	%r461, %r360, %r357, %p17;
	selp.b32 	%r364, %r357, %r360, %p17;
	shfl.sync.bfly.b32 	%r365|%p21, %r461, %r430, %r427, %r428;
	{add.f16x2 %r363,%r364,%r365;
}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r363;
  cvt.f32.f16 %f32, low;}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r363;
  cvt.f32.f16 %f33, high;}
	ld.shared.f32 	%f121, [%r12+16];
	mul.f32 	%f122, %f34, %f121;
	mul.f32 	%f123, %f32, %f122;
	mov.b32 	%r462, %f123;
	add.s32 	%r463, %r462, 16384;
	shr.u32 	%r464, %r463, 15;
	st.shared.u16 	[%r13+512], %r464;
	mul.f32 	%f124, %f35, %f121;
	mul.f32 	%f125, %f33, %f124;
	mov.b32 	%r465, %f125;
	add.s32 	%r466, %r465, 16384;
	shr.u32 	%r467, %r466, 15;
	st.shared.u16 	[%r13+528], %r467;
	bar.sync 	0;
	@%p13 bra 	$L__BB17_11;
	mov.u32 	%r884, %ctaid.y;
	shl.b32 	%r883, %r884, 7;
	mov.u32 	%r891, %tid.x;
	cvt.s64.s32 	%rd4, %r883;
$L__BB17_10:
	shr.s32 	%r468, %r891, 31;
	shr.u32 	%r469, %r468, 29;
	add.s32 	%r470, %r891, %r469;
	shr.s32 	%r471, %r470, 3;
	add.s32 	%r472, %r471, %r2;
	cvt.s64.s32 	%rd41, %r472;
	mul.lo.s64 	%rd42, %rd41, %rd2;
	add.s64 	%rd43, %rd42, %rd4;
	shl.b64 	%rd44, %rd43, 1;
	add.s64 	%rd45, %rd1, %rd44;
	and.b32  	%r473, %r470, -8;
	sub.s32 	%r474, %r891, %r473;
	mul.wide.s32 	%rd46, %r474, 16;
	add.s64 	%rd47, %rd45, %rd46;
	shl.b32 	%r475, %r891, 4;
	add.s32 	%r477, %r382, %r475;
	ld.shared.v4.u32 	{%r478, %r479, %r480, %r481}, [%r477+8192];
	st.global.v4.u32 	[%rd47], {%r478, %r479, %r480, %r481};
	add.s32 	%r891, %r891, %r7;
	setp.lt.s32 	%p22, %r891, 64;
	@%p22 bra 	$L__BB17_10;
$L__BB17_11:
	bar.sync 	0;
	@%p11 bra 	$L__BB17_16;
	add.s32 	%r890, %r382, 64;
	shr.u32 	%r889, %r890, 4;
	and.b32  	%r888, %r889, 16382;
	cvt.u64.u32 	%rd78, %r888;
	or.b64  	%rd77, %rd78, 4611686293305360384;
	add.s32 	%r887, %r382, 32;
	shr.u32 	%r886, %r887, 4;
	and.b32  	%r885, %r886, 16382;
	cvt.u64.u32 	%rd76, %r885;
	or.b64  	%rd75, %rd76, 4611686293305360384;
	mov.u32 	%r877, %tid.x;
	setp.gt.s32 	%p34, %r877, 63;
	add.s32 	%r876, %r382, 96;
	shr.u32 	%r875, %r876, 4;
	and.b32  	%r874, %r875, 16382;
	cvt.u64.u32 	%rd74, %r874;
	or.b64  	%rd73, %rd74, 4611686293305360384;
	shr.u32 	%r873, %r382, 4;
	and.b32  	%r872, %r873, 16382;
	cvt.u64.u32 	%rd72, %r872;
	or.b64  	%rd71, %rd72, 4611686293305360384;
	mov.u32 	%r871, _ZZ12score_streamPKaS0_PKfS2_PjiiiiiE4bars;
	mov.u32 	%r552, 0;
	add.s32 	%r486, %r871, 8;
	{ .reg .pred p; waitLoop: mbarrier.try_wait.parity.shared::cta.b64 p,[%r486],%r552; @!p bra.uni waitLoop; }
	wgmma.fence.sync.aligned;
	add.s32 	%r778, %r382, 16384;
	shr.u32 	%r779, %r778, 4;
	and.b32  	%r780, %r779, 16383;
	cvt.u64.u32 	%rd57, %r780;
	or.b64  	%rd48, %rd57, 4611686293305360384;
	mov.u32 	%r553, %r552;
	mov.u32 	%r554, %r552;
	mov.u32 	%r555, %r552;
	mov.u32 	%r556, %r552;
	mov.u32 	%r557, %r552;
	mov.u32 	%r558, %r552;
	mov.u32 	%r559, %r552;
	mov.u32 	%r560, %r552;
	mov.u32 	%r561, %r552;
	mov.u32 	%r562, %r552;
	mov.u32 	%r563, %r552;
	mov.u32 	%r564, %r552;
	mov.u32 	%r565, %r552;
	mov.u32 	%r566, %r552;
	mov.u32 	%r567, %r552;
	mov.u32 	%r568, %r552;
	mov.u32 	%r569, %r552;
	mov.u32 	%r570, %r552;
	mov.u32 	%r571, %r552;
	mov.u32 	%r572, %r552;
	mov.u32 	%r573, %r552;
	mov.u32 	%r574, %r552;
	mov.u32 	%r575, %r552;
	mov.u32 	%r576, %r552;
	mov.u32 	%r577, %r552;
	mov.u32 	%r578, %r552;
	mov.u32 	%r579, %r552;
	mov.u32 	%r580, %r552;
	mov.u32 	%r581, %r552;
	mov.u32 	%r582, %r552;
	mov.u32 	%r583, %r552;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r552,%r553,%r554,%r555,%r556,%r557,%r558,%r559,%r560,%r561,%r562,%r563,%r564,%r565,%r566,%r567,%r568,%r569,%r570,%r571,%r572,%r573,%r574,%r575,%r576,%r577,%r578,%r579,%r580,%r581,%r582,%r583}, %rd48, %rd71, 1;
	add.s32 	%r781, %r382, 16416;
	shr.u32 	%r782, %r781, 4;
	and.b32  	%r783, %r782, 16383;
	cvt.u64.u32 	%rd58, %r783;
	or.b64  	%rd50, %rd58, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r552,%r553,%r554,%r555,%r556,%r557,%r558,%r559,%r560,%r561,%r562,%r563,%r564,%r565,%r566,%r567,%r568,%r569,%r570,%r571,%r572,%r573,%r574,%r575,%r576,%r577,%r578,%r579,%r580,%r581,%r582,%r583}, %rd50, %rd75, 1;
	add.s32 	%r787, %r382, 16448;
	shr.u32 	%r788, %r787, 4;
	and.b32  	%r789, %r788, 16383;
	cvt.u64.u32 	%rd60, %r789;
	or.b64  	%rd52, %rd60, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r552,%r553,%r554,%r555,%r556,%r557,%r558,%r559,%r560,%r561,%r562,%r563,%r564,%r565,%r566,%r567,%r568,%r569,%r570,%r571,%r572,%r573,%r574,%r575,%r576,%r577,%r578,%r579,%r580,%r581,%r582,%r583}, %rd52, %rd77, 1;
	add.s32 	%r793, %r382, 16480;
	shr.u32 	%r794, %r793, 4;
	and.b32  	%r795, %r794, 16383;
	cvt.u64.u32 	%rd62, %r795;
	or.b64  	%rd54, %rd62, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%r552,%r553,%r554,%r555,%r556,%r557,%r558,%r559,%r560,%r561,%r562,%r563,%r564,%r565,%r566,%r567,%r568,%r569,%r570,%r571,%r572,%r573,%r574,%r575,%r576,%r577,%r578,%r579,%r580,%r581,%r582,%r583}, %rd54, %rd73, 1;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	bar.sync 	0;
	ld.global.f32 	%f146, [%rd3+256];
	ld.global.f32 	%f147, [%rd3+288];
	ld.shared.v2.f32 	{%f148, %f149}, [%r9];
	mov.u32 	%r799, 1;
	max.s32 	%r800, %r552, 0;
	cvt.rn.f32.s32 	%f152, %r800;
	max.s32 	%r801, %r553, 0;
	cvt.rn.f32.s32 	%f153, %r801;
	mul.f32 	%f154, %f149, %f153;
	fma.rn.f32 	%f126, %f148, %f152, %f154;
	max.s32 	%r802, %r554, 0;
	cvt.rn.f32.s32 	%f155, %r802;
	max.s32 	%r803, %r555, 0;
	cvt.rn.f32.s32 	%f156, %r803;
	mul.f32 	%f157, %f149, %f156;
	fma.rn.f32 	%f127, %f148, %f155, %f157;
	{ cvt.rn.f16x2.f32 %r744, %f127, %f126; }
	ld.shared.v2.f32 	{%f158, %f159}, [%r9+32];
	max.s32 	%r804, %r556, 0;
	cvt.rn.f32.s32 	%f162, %r804;
	max.s32 	%r805, %r557, 0;
	cvt.rn.f32.s32 	%f163, %r805;
	mul.f32 	%f164, %f159, %f163;
	fma.rn.f32 	%f128, %f158, %f162, %f164;
	max.s32 	%r806, %r558, 0;
	cvt.rn.f32.s32 	%f165, %r806;
	max.s32 	%r807, %r559, 0;
	cvt.rn.f32.s32 	%f166, %r807;
	mul.f32 	%f167, %f159, %f166;
	fma.rn.f32 	%f129, %f158, %f165, %f167;
	{ cvt.rn.f16x2.f32 %r745, %f129, %f128; }
	ld.shared.v2.f32 	{%f168, %f169}, [%r9+64];
	max.s32 	%r808, %r560, 0;
	cvt.rn.f32.s32 	%f172, %r808;
	max.s32 	%r809, %r561, 0;
	cvt.rn.f32.s32 	%f173, %r809;
	mul.f32 	%f174, %f169, %f173;
	fma.rn.f32 	%f130, %f168, %f172, %f174;
	max.s32 	%r810, %r562, 0;
	cvt.rn.f32.s32 	%f175, %r810;
	max.s32 	%r811, %r563, 0;
	cvt.rn.f32.s32 	%f176, %r811;
	mul.f32 	%f177, %f169, %f176;
	fma.rn.f32 	%f131, %f168, %f175, %f177;
	{ cvt.rn.f16x2.f32 %r746, %f131, %f130; }
	ld.shared.v2.f32 	{%f178, %f179}, [%r9+96];
	max.s32 	%r812, %r564, 0;
	cvt.rn.f32.s32 	%f182, %r812;
	max.s32 	%r813, %r565, 0;
	cvt.rn.f32.s32 	%f183, %r813;
	mul.f32 	%f184, %f179, %f183;
	fma.rn.f32 	%f132, %f178, %f182, %f184;
	max.s32 	%r814, %r566, 0;
	cvt.rn.f32.s32 	%f185, %r814;
	max.s32 	%r815, %r567, 0;
	cvt.rn.f32.s32 	%f186, %r815;
	mul.f32 	%f187, %f179, %f186;
	fma.rn.f32 	%f133, %f178, %f185, %f187;
	{ cvt.rn.f16x2.f32 %r747, %f133, %f132; }
	selp.b32 	%r816, %r745, %r744, %p14;
	selp.b32 	%r749, %r744, %r745, %p14;
	mov.u32 	%r817, 31;
	mov.u32 	%r818, -1;
	shfl.sync.bfly.b32 	%r750|%p26, %r816, %r799, %r817, %r818;
	{add.f16x2 %r748,%r749,%r750;
}
	selp.b32 	%r819, %r747, %r746, %p14;
	selp.b32 	%r752, %r746, %r747, %p14;
	shfl.sync.bfly.b32 	%r753|%p27, %r819, %r799, %r817, %r818;
	{add.f16x2 %r751,%r752,%r753;
}
	selp.b32 	%r820, %r751, %r748, %p17;
	selp.b32 	%r755, %r748, %r751, %p17;
	mov.u32 	%r821, 2;
	shfl.sync.bfly.b32 	%r756|%p28, %r820, %r821, %r817, %r818;
	{add.f16x2 %r754,%r755,%r756;
}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r754;
  cvt.f32.f16 %f134, low;}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r754;
  cvt.f32.f16 %f135, high;}
	ld.shared.f32 	%f188, [%r12];
	mul.f32 	%f189, %f146, %f188;
	mul.f32 	%f190, %f134, %f189;
	mov.b32 	%r822, %f190;
	add.s32 	%r823, %r822, 16384;
	shr.u32 	%r824, %r823, 15;
	st.shared.u16 	[%r13+8192], %r824;
	mul.f32 	%f191, %f147, %f188;
	mul.f32 	%f192, %f135, %f191;
	mov.b32 	%r825, %f192;
	add.s32 	%r826, %r825, 16384;
	shr.u32 	%r827, %r826, 15;
	st.shared.u16 	[%r13+8208], %r827;
	ld.shared.v2.f32 	{%f193, %f194}, [%r9+128];
	max.s32 	%r828, %r568, 0;
	cvt.rn.f32.s32 	%f197, %r828;
	max.s32 	%r829, %r569, 0;
	cvt.rn.f32.s32 	%f198, %r829;
	mul.f32 	%f199, %f194, %f198;
	fma.rn.f32 	%f136, %f193, %f197, %f199;
	max.s32 	%r830, %r570, 0;
	cvt.rn.f32.s32 	%f200, %r830;
	max.s32 	%r831, %r571, 0;
	cvt.rn.f32.s32 	%f201, %r831;
	mul.f32 	%f202, %f194, %f201;
	fma.rn.f32 	%f137, %f193, %f200, %f202;
	{ cvt.rn.f16x2.f32 %r759, %f137, %f136; }
	ld.shared.v2.f32 	{%f203, %f204}, [%r9+160];
	max.s32 	%r832, %r572, 0;
	cvt.rn.f32.s32 	%f207, %r832;
	max.s32 	%r833, %r573, 0;
	cvt.rn.f32.s32 	%f208, %r833;
	mul.f32 	%f209, %f204, %f208;
	fma.rn.f32 	%f138, %f203, %f207, %f209;
	max.s32 	%r834, %r574, 0;
	cvt.rn.f32.s32 	%f210, %r834;
	max.s32 	%r835, %r575, 0;
	cvt.rn.f32.s32 	%f211, %r835;
	mul.f32 	%f212, %f204, %f211;
	fma.rn.f32 	%f139, %f203, %f210, %f212;
	{ cvt.rn.f16x2.f32 %r760, %f139, %f138; }
	ld.shared.v2.f32 	{%f213, %f214}, [%r9+192];
	max.s32 	%r836, %r576, 0;
	cvt.rn.f32.s32 	%f217, %r836;
	max.s32 	%r837, %r577, 0;
	cvt.rn.f32.s32 	%f218, %r837;
	mul.f32 	%f219, %f214, %f218;
	fma.rn.f32 	%f140, %f213, %f217, %f219;
	max.s32 	%r838, %r578, 0;
	cvt.rn.f32.s32 	%f220, %r838;
	max.s32 	%r839, %r579, 0;
	cvt.rn.f32.s32 	%f221, %r839;
	mul.f32 	%f222, %f214, %f221;
	fma.rn.f32 	%f141, %f213, %f220, %f222;
	{ cvt.rn.f16x2.f32 %r761, %f141, %f140; }
	ld.shared.v2.f32 	{%f223, %f224}, [%r9+224];
	max.s32 	%r840, %r580, 0;
	cvt.rn.f32.s32 	%f227, %r840;
	max.s32 	%r841, %r581, 0;
	cvt.rn.f32.s32 	%f228, %r841;
	mul.f32 	%f229, %f224, %f228;
	fma.rn.f32 	%f142, %f223, %f227, %f229;
	max.s32 	%r842, %r582, 0;
	cvt.rn.f32.s32 	%f230, %r842;
	max.s32 	%r843, %r583, 0;
	cvt.rn.f32.s32 	%f231, %r843;
	mul.f32 	%f232, %f224, %f231;
	fma.rn.f32 	%f143, %f223, %f230, %f232;
	{ cvt.rn.f16x2.f32 %r762, %f143, %f142; }
	selp.b32 	%r844, %r760, %r759, %p14;
	selp.b32 	%r764, %r759, %r760, %p14;
	shfl.sync.bfly.b32 	%r765|%p29, %r844, %r799, %r817, %r818;
	{add.f16x2 %r763,%r764,%r765;
}
	selp.b32 	%r845, %r762, %r761, %p14;
	selp.b32 	%r767, %r761, %r762, %p14;
	shfl.sync.bfly.b32 	%r768|%p30, %r845, %r799, %r817, %r818;
	{add.f16x2 %r766,%r767,%r768;
}
	selp.b32 	%r846, %r766, %r763, %p17;
	selp.b32 	%r770, %r763, %r766, %p17;
	shfl.sync.bfly.b32 	%r771|%p31, %r846, %r821, %r817, %r818;
	{add.f16x2 %r769,%r770,%r771;
}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r769;
  cvt.f32.f16 %f144, low;}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r769;
  cvt.f32.f16 %f145, high;}
	ld.shared.f32 	%f233, [%r12+16];
	mul.f32 	%f234, %f146, %f233;
	mul.f32 	%f235, %f144, %f234;
	mov.b32 	%r847, %f235;
	add.s32 	%r848, %r847, 16384;
	shr.u32 	%r849, %r848, 15;
	st.shared.u16 	[%r13+8704], %r849;
	mul.f32 	%f236, %f147, %f233;
	mul.f32 	%f237, %f145, %f236;
	mov.b32 	%r850, %f237;
	add.s32 	%r851, %r850, 16384;
	shr.u32 	%r852, %r851, 15;
	st.shared.u16 	[%r13+8720], %r852;
	bar.sync 	0;
	@%p34 bra 	$L__BB17_15;
	mov.u32 	%r881, %ctaid.y;
	shl.b32 	%r880, %r881, 7;
	add.s32 	%r879, %r880, 64;
	mov.u32 	%r892, %tid.x;
	cvt.s64.s32 	%rd5, %r879;
$L__BB17_14:
	shr.s32 	%r853, %r892, 31;
	shr.u32 	%r854, %r853, 29;
	add.s32 	%r855, %r892, %r854;
	shr.s32 	%r856, %r855, 3;
	add.s32 	%r857, %r856, %r2;
	cvt.s64.s32 	%rd64, %r857;
	mul.lo.s64 	%rd65, %rd64, %rd2;
	add.s64 	%rd66, %rd65, %rd5;
	shl.b64 	%rd67, %rd66, 1;
	add.s64 	%rd68, %rd1, %rd67;
	and.b32  	%r858, %r855, -8;
	sub.s32 	%r859, %r892, %r858;
	mul.wide.s32 	%rd69, %r859, 16;
	add.s64 	%rd70, %rd68, %rd69;
	shl.b32 	%r860, %r892, 4;
	add.s32 	%r862, %r382, %r860;
	ld.shared.v4.u32 	{%r863, %r864, %r865, %r866}, [%r862+16384];
	st.global.v4.u32 	[%rd70], {%r863, %r864, %r865, %r866};
	add.s32 	%r892, %r892, %r7;
	setp.lt.s32 	%p33, %r892, 64;
	@%p33 bra 	$L__BB17_14;
$L__BB17_15:
	bar.sync 	0;
$L__BB17_16:
	ret;
}
.visible .entry _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii(
	.param .u64 _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_0,
	.param .u64 _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_1,
	.param .u64 _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_2,
	.param .u64 _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_3,
	.param .u32 _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_4,
	.param .u32 _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_5,
	.param .u32 _Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_6
)
{
	.reg .pred 	%p<22>;
	.reg .f32 	%f<961>;
	.reg .b32 	%r<378>;
	.reg .b64 	%rd<226>;
	ld.param.u64 	%rd41, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_0];
	ld.param.u64 	%rd42, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_1];
	ld.param.u64 	%rd43, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_2];
	ld.param.u32 	%r32, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_4];
	ld.param.u32 	%r34, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_6];
	mov.u32 	%r35, %ctaid.y;
	shl.b32 	%r36, %r35, 6;
	mov.u32 	%r1, %ctaid.x;
	shl.b32 	%r2, %r1, 7;
	mov.u32 	%r3, %tid.x;
	add.s32 	%r37, %r36, %r34;
	setp.lt.s32 	%p1, %r37, 2113;
	setp.lt.s32 	%p2, %r2, 1024;
	and.pred  	%p3, %p2, %p1;
	setp.gt.s32 	%p4, %r32, 256;
	and.pred  	%p5, %p4, %p3;
	@%p5 bra 	$L__BB21_47;
	mul.lo.s32 	%r4, %r1, 393216;
	@%p2 bra 	$L__BB21_3;
	bra.uni 	$L__BB21_2;
$L__BB21_3:
	mul.wide.s32 	%rd46, %r4, 2;
	add.s64 	%rd213, %rd42, %rd46;
	bra.uni 	$L__BB21_4;
$L__BB21_2:
	add.s32 	%r38, %r4, -3145728;
	mul.wide.s32 	%rd45, %r38, 2;
	add.s64 	%rd213, %rd43, %rd45;
$L__BB21_4:
	wgmma.fence.sync.aligned;
	shr.s32 	%r40, %r3, 31;
	shr.u32 	%r41, %r40, 29;
	add.s32 	%r42, %r3, %r41;
	and.b32  	%r43, %r42, 536870904;
	sub.s32 	%r44, %r3, %r43;
	shl.b32 	%r5, %r44, 3;
	shr.s32 	%r6, %r42, 3;
	add.s32 	%r45, %r3, 128;
	shr.s32 	%r46, %r45, 31;
	shr.u32 	%r47, %r46, 29;
	add.s32 	%r48, %r45, %r47;
	shr.s32 	%r7, %r48, 3;
	and.b32  	%r49, %r48, 536870904;
	sub.s32 	%r50, %r45, %r49;
	shl.b32 	%r8, %r50, 3;
	add.s32 	%r51, %r3, 256;
	shr.s32 	%r52, %r51, 31;
	shr.u32 	%r53, %r52, 29;
	add.s32 	%r54, %r51, %r53;
	shr.s32 	%r9, %r54, 3;
	and.b32  	%r55, %r54, 536870904;
	sub.s32 	%r56, %r51, %r55;
	shl.b32 	%r10, %r56, 3;
	add.s32 	%r57, %r3, 384;
	shr.s32 	%r58, %r57, 31;
	shr.u32 	%r59, %r58, 29;
	add.s32 	%r60, %r57, %r59;
	shr.s32 	%r11, %r60, 3;
	and.b32  	%r61, %r60, 536870904;
	sub.s32 	%r62, %r57, %r61;
	shl.b32 	%r12, %r62, 3;
	add.s32 	%r63, %r3, 512;
	shr.s32 	%r64, %r63, 31;
	shr.u32 	%r65, %r64, 29;
	add.s32 	%r66, %r63, %r65;
	shr.s32 	%r13, %r66, 3;
	and.b32  	%r67, %r66, 536870904;
	sub.s32 	%r68, %r63, %r67;
	shl.b32 	%r14, %r68, 3;
	add.s32 	%r69, %r3, 640;
	shr.s32 	%r70, %r69, 31;
	shr.u32 	%r71, %r70, 29;
	add.s32 	%r72, %r69, %r71;
	shr.s32 	%r15, %r72, 3;
	and.b32  	%r73, %r72, 536870904;
	sub.s32 	%r74, %r69, %r73;
	shl.b32 	%r16, %r74, 3;
	add.s32 	%r75, %r3, 768;
	shr.s32 	%r76, %r75, 31;
	shr.u32 	%r77, %r76, 29;
	add.s32 	%r78, %r75, %r77;
	shr.s32 	%r17, %r78, 3;
	and.b32  	%r79, %r78, 536870904;
	sub.s32 	%r80, %r75, %r79;
	shl.b32 	%r18, %r80, 3;
	add.s32 	%r81, %r3, 896;
	shr.s32 	%r82, %r81, 31;
	shr.u32 	%r83, %r82, 29;
	add.s32 	%r84, %r81, %r83;
	shr.s32 	%r19, %r84, 3;
	and.b32  	%r85, %r84, 536870904;
	sub.s32 	%r86, %r81, %r85;
	shl.b32 	%r20, %r86, 3;
	add.s32 	%r87, %r3, 1024;
	shr.s32 	%r88, %r87, 31;
	shr.u32 	%r89, %r88, 29;
	add.s32 	%r90, %r87, %r89;
	shr.s32 	%r21, %r90, 3;
	and.b32  	%r91, %r90, 536870904;
	sub.s32 	%r92, %r87, %r91;
	shl.b32 	%r22, %r92, 3;
	add.s32 	%r93, %r3, 1152;
	shr.s32 	%r94, %r93, 31;
	shr.u32 	%r95, %r94, 29;
	add.s32 	%r96, %r93, %r95;
	shr.s32 	%r23, %r96, 3;
	and.b32  	%r97, %r96, 536870904;
	sub.s32 	%r98, %r93, %r97;
	shl.b32 	%r24, %r98, 3;
	add.s32 	%r99, %r3, 1280;
	shr.s32 	%r100, %r99, 31;
	shr.u32 	%r101, %r100, 29;
	add.s32 	%r102, %r99, %r101;
	shr.s32 	%r25, %r102, 3;
	and.b32  	%r103, %r102, 536870904;
	sub.s32 	%r104, %r99, %r103;
	shl.b32 	%r26, %r104, 3;
	add.s32 	%r105, %r3, 1408;
	shr.s32 	%r106, %r105, 31;
	shr.u32 	%r107, %r106, 29;
	add.s32 	%r108, %r105, %r107;
	shr.s32 	%r27, %r108, 3;
	and.b32  	%r109, %r108, 536870904;
	sub.s32 	%r110, %r105, %r109;
	shl.b32 	%r28, %r110, 3;
	mov.u32 	%r377, 0;
	mov.f32 	%f897, 0f00000000;
	cvt.s64.s32 	%rd47, %r5;
	mov.f32 	%f898, %f897;
	mov.f32 	%f899, %f897;
	mov.f32 	%f900, %f897;
	mov.f32 	%f901, %f897;
	mov.f32 	%f902, %f897;
	mov.f32 	%f903, %f897;
	mov.f32 	%f904, %f897;
	mov.f32 	%f905, %f897;
	mov.f32 	%f906, %f897;
	mov.f32 	%f907, %f897;
	mov.f32 	%f908, %f897;
	mov.f32 	%f909, %f897;
	mov.f32 	%f910, %f897;
	mov.f32 	%f911, %f897;
	mov.f32 	%f912, %f897;
	mov.f32 	%f913, %f897;
	mov.f32 	%f914, %f897;
	mov.f32 	%f915, %f897;
	mov.f32 	%f916, %f897;
	mov.f32 	%f917, %f897;
	mov.f32 	%f918, %f897;
	mov.f32 	%f919, %f897;
	mov.f32 	%f920, %f897;
	mov.f32 	%f921, %f897;
	mov.f32 	%f922, %f897;
	mov.f32 	%f923, %f897;
	mov.f32 	%f924, %f897;
	mov.f32 	%f925, %f897;
	mov.f32 	%f926, %f897;
	mov.f32 	%f927, %f897;
	mov.f32 	%f928, %f897;
	mov.f32 	%f929, %f897;
	mov.f32 	%f930, %f897;
	mov.f32 	%f931, %f897;
	mov.f32 	%f932, %f897;
	mov.f32 	%f933, %f897;
	mov.f32 	%f934, %f897;
	mov.f32 	%f935, %f897;
	mov.f32 	%f936, %f897;
	mov.f32 	%f937, %f897;
	mov.f32 	%f938, %f897;
	mov.f32 	%f939, %f897;
	mov.f32 	%f940, %f897;
	mov.f32 	%f941, %f897;
	mov.f32 	%f942, %f897;
	mov.f32 	%f943, %f897;
	mov.f32 	%f944, %f897;
	mov.f32 	%f945, %f897;
	mov.f32 	%f946, %f897;
	mov.f32 	%f947, %f897;
	mov.f32 	%f948, %f897;
	mov.f32 	%f949, %f897;
	mov.f32 	%f950, %f897;
	mov.f32 	%f951, %f897;
	mov.f32 	%f952, %f897;
	mov.f32 	%f953, %f897;
	mov.f32 	%f954, %f897;
	mov.f32 	%f955, %f897;
	mov.f32 	%f956, %f897;
	mov.f32 	%f957, %f897;
	mov.f32 	%f958, %f897;
	mov.f32 	%f959, %f897;
	mov.f32 	%f960, %f897;
$L__BB21_5:
	setp.eq.s32 	%p7, %r377, 3;
	@%p7 bra 	$L__BB21_43;
	setp.lt.s32 	%p8, %r3, 512;
	and.b32  	%r111, %r377, 1;
	mul.lo.s32 	%r30, %r111, 12288;
	mov.u32 	%r112, %ctaid.z;
	mad.lo.s32 	%r113, %r112, 3, %r377;
	shl.b32 	%r114, %r113, 6;
	cvt.s64.s32 	%rd4, %r114;
	@%p8 bra 	$L__BB21_8;
	bra.uni 	$L__BB21_7;
$L__BB21_8:
	add.s64 	%rd53, %rd47, %rd4;
	add.s32 	%r118, %r6, %r36;
	mul.lo.s32 	%r119, %r118, 3072;
	cvt.s64.s32 	%rd54, %r119;
	add.s64 	%rd55, %rd53, %rd54;
	shl.b64 	%rd56, %rd55, 1;
	add.s64 	%rd214, %rd41, %rd56;
	bra.uni 	$L__BB21_9;
$L__BB21_7:
	add.s64 	%rd48, %rd47, %rd4;
	mad.lo.s32 	%r115, %r6, 3072, -196608;
	cvt.s64.s32 	%rd49, %r115;
	add.s64 	%rd50, %rd48, %rd49;
	shl.b64 	%rd51, %rd50, 1;
	add.s64 	%rd214, %rd213, %rd51;
$L__BB21_9:
	shl.b32 	%r121, %r6, 6;
	add.s32 	%r122, %r121, %r30;
	shl.b32 	%r123, %r6, 3;
	and.b32  	%r124, %r123, 56;
	xor.b32  	%r125, %r124, %r5;
	add.s32 	%r126, %r122, %r125;
	shl.b32 	%r127, %r126, 1;
	mov.u32 	%r128, buf;
	add.s32 	%r120, %r128, %r127;
	cp.async.cg.shared.global [%r120], [%rd214],16;
	setp.lt.s32 	%p9, %r3, 384;
	@%p9 bra 	$L__BB21_11;
	bra.uni 	$L__BB21_10;
$L__BB21_11:
	cvt.s64.s32 	%rd63, %r8;
	add.s64 	%rd64, %rd63, %rd4;
	add.s32 	%r132, %r7, %r36;
	mul.lo.s32 	%r133, %r132, 3072;
	cvt.s64.s32 	%rd65, %r133;
	add.s64 	%rd66, %rd64, %rd65;
	shl.b64 	%rd67, %rd66, 1;
	add.s64 	%rd215, %rd41, %rd67;
	bra.uni 	$L__BB21_12;
$L__BB21_10:
	cvt.s64.s32 	%rd58, %r8;
	add.s64 	%rd59, %rd58, %rd4;
	mad.lo.s32 	%r129, %r7, 3072, -196608;
	cvt.s64.s32 	%rd60, %r129;
	add.s64 	%rd61, %rd59, %rd60;
	shl.b64 	%rd62, %rd61, 1;
	add.s64 	%rd215, %rd213, %rd62;
$L__BB21_12:
	shl.b32 	%r135, %r7, 6;
	add.s32 	%r136, %r135, %r30;
	shl.b32 	%r137, %r7, 3;
	and.b32  	%r138, %r137, 56;
	xor.b32  	%r139, %r138, %r8;
	add.s32 	%r140, %r136, %r139;
	shl.b32 	%r141, %r140, 1;
	add.s32 	%r134, %r128, %r141;
	cp.async.cg.shared.global [%r134], [%rd215],16;
	setp.lt.s32 	%p10, %r3, 256;
	@%p10 bra 	$L__BB21_14;
	bra.uni 	$L__BB21_13;
$L__BB21_14:
	cvt.s64.s32 	%rd74, %r10;
	add.s64 	%rd75, %rd74, %rd4;
	add.s32 	%r146, %r9, %r36;
	mul.lo.s32 	%r147, %r146, 3072;
	cvt.s64.s32 	%rd76, %r147;
	add.s64 	%rd77, %rd75, %rd76;
	shl.b64 	%rd78, %rd77, 1;
	add.s64 	%rd216, %rd41, %rd78;
	bra.uni 	$L__BB21_15;
$L__BB21_13:
	cvt.s64.s32 	%rd69, %r10;
	add.s64 	%rd70, %rd69, %rd4;
	mad.lo.s32 	%r143, %r9, 3072, -196608;
	cvt.s64.s32 	%rd71, %r143;
	add.s64 	%rd72, %rd70, %rd71;
	shl.b64 	%rd73, %rd72, 1;
	add.s64 	%rd216, %rd213, %rd73;
$L__BB21_15:
	shl.b32 	%r149, %r9, 6;
	add.s32 	%r150, %r149, %r30;
	shl.b32 	%r151, %r9, 3;
	and.b32  	%r152, %r151, 56;
	xor.b32  	%r153, %r152, %r10;
	add.s32 	%r154, %r150, %r153;
	shl.b32 	%r155, %r154, 1;
	add.s32 	%r148, %r128, %r155;
	cp.async.cg.shared.global [%r148], [%rd216],16;
	setp.lt.s32 	%p11, %r3, 128;
	@%p11 bra 	$L__BB21_17;
	bra.uni 	$L__BB21_16;
$L__BB21_17:
	cvt.s64.s32 	%rd85, %r12;
	add.s64 	%rd86, %rd85, %rd4;
	add.s32 	%r160, %r11, %r36;
	mul.lo.s32 	%r161, %r160, 3072;
	cvt.s64.s32 	%rd87, %r161;
	add.s64 	%rd88, %rd86, %rd87;
	shl.b64 	%rd89, %rd88, 1;
	add.s64 	%rd217, %rd41, %rd89;
	bra.uni 	$L__BB21_18;
$L__BB21_16:
	cvt.s64.s32 	%rd80, %r12;
	add.s64 	%rd81, %rd80, %rd4;
	mad.lo.s32 	%r157, %r11, 3072, -196608;
	cvt.s64.s32 	%rd82, %r157;
	add.s64 	%rd83, %rd81, %rd82;
	shl.b64 	%rd84, %rd83, 1;
	add.s64 	%rd217, %rd213, %rd84;
$L__BB21_18:
	shl.b32 	%r163, %r11, 6;
	add.s32 	%r164, %r163, %r30;
	shl.b32 	%r165, %r11, 3;
	and.b32  	%r166, %r165, 56;
	xor.b32  	%r167, %r166, %r12;
	add.s32 	%r168, %r164, %r167;
	shl.b32 	%r169, %r168, 1;
	add.s32 	%r162, %r128, %r169;
	cp.async.cg.shared.global [%r162], [%rd217],16;
	setp.lt.s32 	%p12, %r3, 0;
	@%p12 bra 	$L__BB21_20;
	cvt.s64.s32 	%rd91, %r14;
	add.s64 	%rd92, %rd91, %rd4;
	mad.lo.s32 	%r171, %r13, 3072, -196608;
	cvt.s64.s32 	%rd93, %r171;
	add.s64 	%rd94, %rd92, %rd93;
	shl.b64 	%rd95, %rd94, 1;
	add.s64 	%rd218, %rd213, %rd95;
	bra.uni 	$L__BB21_21;
$L__BB21_20:
	cvt.s64.s32 	%rd96, %r14;
	add.s64 	%rd97, %rd96, %rd4;
	add.s32 	%r174, %r13, %r36;
	mul.lo.s32 	%r175, %r174, 3072;
	cvt.s64.s32 	%rd98, %r175;
	add.s64 	%rd99, %rd97, %rd98;
	shl.b64 	%rd100, %rd99, 1;
	add.s64 	%rd218, %rd41, %rd100;
$L__BB21_21:
	shl.b32 	%r177, %r13, 6;
	add.s32 	%r178, %r177, %r30;
	shl.b32 	%r179, %r13, 3;
	and.b32  	%r180, %r179, 56;
	xor.b32  	%r181, %r180, %r14;
	add.s32 	%r182, %r178, %r181;
	shl.b32 	%r183, %r182, 1;
	add.s32 	%r176, %r128, %r183;
	cp.async.cg.shared.global [%r176], [%rd218],16;
	setp.lt.s32 	%p13, %r3, -128;
	@%p13 bra 	$L__BB21_23;
	bra.uni 	$L__BB21_22;
$L__BB21_23:
	cvt.s64.s32 	%rd107, %r16;
	add.s64 	%rd108, %rd107, %rd4;
	add.s32 	%r188, %r15, %r36;
	mul.lo.s32 	%r189, %r188, 3072;
	cvt.s64.s32 	%rd109, %r189;
	add.s64 	%rd110, %rd108, %rd109;
	shl.b64 	%rd111, %rd110, 1;
	add.s64 	%rd219, %rd41, %rd111;
	bra.uni 	$L__BB21_24;
$L__BB21_22:
	cvt.s64.s32 	%rd102, %r16;
	add.s64 	%rd103, %rd102, %rd4;
	mad.lo.s32 	%r185, %r15, 3072, -196608;
	cvt.s64.s32 	%rd104, %r185;
	add.s64 	%rd105, %rd103, %rd104;
	shl.b64 	%rd106, %rd105, 1;
	add.s64 	%rd219, %rd213, %rd106;
$L__BB21_24:
	shl.b32 	%r191, %r15, 6;
	add.s32 	%r192, %r191, %r30;
	shl.b32 	%r193, %r15, 3;
	and.b32  	%r194, %r193, 56;
	xor.b32  	%r195, %r194, %r16;
	add.s32 	%r196, %r192, %r195;
	shl.b32 	%r197, %r196, 1;
	add.s32 	%r190, %r128, %r197;
	cp.async.cg.shared.global [%r190], [%rd219],16;
	setp.lt.s32 	%p14, %r3, -256;
	@%p14 bra 	$L__BB21_26;
	bra.uni 	$L__BB21_25;
$L__BB21_26:
	cvt.s64.s32 	%rd118, %r18;
	add.s64 	%rd119, %rd118, %rd4;
	add.s32 	%r202, %r17, %r36;
	mul.lo.s32 	%r203, %r202, 3072;
	cvt.s64.s32 	%rd120, %r203;
	add.s64 	%rd121, %rd119, %rd120;
	shl.b64 	%rd122, %rd121, 1;
	add.s64 	%rd220, %rd41, %rd122;
	bra.uni 	$L__BB21_27;
$L__BB21_25:
	cvt.s64.s32 	%rd113, %r18;
	add.s64 	%rd114, %rd113, %rd4;
	mad.lo.s32 	%r199, %r17, 3072, -196608;
	cvt.s64.s32 	%rd115, %r199;
	add.s64 	%rd116, %rd114, %rd115;
	shl.b64 	%rd117, %rd116, 1;
	add.s64 	%rd220, %rd213, %rd117;
$L__BB21_27:
	shl.b32 	%r205, %r17, 6;
	add.s32 	%r206, %r205, %r30;
	shl.b32 	%r207, %r17, 3;
	and.b32  	%r208, %r207, 56;
	xor.b32  	%r209, %r208, %r18;
	add.s32 	%r210, %r206, %r209;
	shl.b32 	%r211, %r210, 1;
	add.s32 	%r204, %r128, %r211;
	cp.async.cg.shared.global [%r204], [%rd220],16;
	setp.lt.s32 	%p15, %r3, -384;
	@%p15 bra 	$L__BB21_29;
	bra.uni 	$L__BB21_28;
$L__BB21_29:
	cvt.s64.s32 	%rd129, %r20;
	add.s64 	%rd130, %rd129, %rd4;
	add.s32 	%r216, %r19, %r36;
	mul.lo.s32 	%r217, %r216, 3072;
	cvt.s64.s32 	%rd131, %r217;
	add.s64 	%rd132, %rd130, %rd131;
	shl.b64 	%rd133, %rd132, 1;
	add.s64 	%rd221, %rd41, %rd133;
	bra.uni 	$L__BB21_30;
$L__BB21_28:
	cvt.s64.s32 	%rd124, %r20;
	add.s64 	%rd125, %rd124, %rd4;
	mad.lo.s32 	%r213, %r19, 3072, -196608;
	cvt.s64.s32 	%rd126, %r213;
	add.s64 	%rd127, %rd125, %rd126;
	shl.b64 	%rd128, %rd127, 1;
	add.s64 	%rd221, %rd213, %rd128;
$L__BB21_30:
	shl.b32 	%r219, %r19, 6;
	add.s32 	%r220, %r219, %r30;
	shl.b32 	%r221, %r19, 3;
	and.b32  	%r222, %r221, 56;
	xor.b32  	%r223, %r222, %r20;
	add.s32 	%r224, %r220, %r223;
	shl.b32 	%r225, %r224, 1;
	add.s32 	%r218, %r128, %r225;
	cp.async.cg.shared.global [%r218], [%rd221],16;
	setp.lt.s32 	%p16, %r3, -512;
	@%p16 bra 	$L__BB21_32;
	bra.uni 	$L__BB21_31;
$L__BB21_32:
	cvt.s64.s32 	%rd140, %r22;
	add.s64 	%rd141, %rd140, %rd4;
	add.s32 	%r230, %r21, %r36;
	mul.lo.s32 	%r231, %r230, 3072;
	cvt.s64.s32 	%rd142, %r231;
	add.s64 	%rd143, %rd141, %rd142;
	shl.b64 	%rd144, %rd143, 1;
	add.s64 	%rd222, %rd41, %rd144;
	bra.uni 	$L__BB21_33;
$L__BB21_31:
	cvt.s64.s32 	%rd135, %r22;
	add.s64 	%rd136, %rd135, %rd4;
	mad.lo.s32 	%r227, %r21, 3072, -196608;
	cvt.s64.s32 	%rd137, %r227;
	add.s64 	%rd138, %rd136, %rd137;
	shl.b64 	%rd139, %rd138, 1;
	add.s64 	%rd222, %rd213, %rd139;
$L__BB21_33:
	shl.b32 	%r233, %r21, 6;
	add.s32 	%r234, %r233, %r30;
	shl.b32 	%r235, %r21, 3;
	and.b32  	%r236, %r235, 56;
	xor.b32  	%r237, %r236, %r22;
	add.s32 	%r238, %r234, %r237;
	shl.b32 	%r239, %r238, 1;
	add.s32 	%r232, %r128, %r239;
	cp.async.cg.shared.global [%r232], [%rd222],16;
	setp.lt.s32 	%p17, %r3, -640;
	@%p17 bra 	$L__BB21_35;
	bra.uni 	$L__BB21_34;
$L__BB21_35:
	cvt.s64.s32 	%rd151, %r24;
	add.s64 	%rd152, %rd151, %rd4;
	add.s32 	%r244, %r23, %r36;
	mul.lo.s32 	%r245, %r244, 3072;
	cvt.s64.s32 	%rd153, %r245;
	add.s64 	%rd154, %rd152, %rd153;
	shl.b64 	%rd155, %rd154, 1;
	add.s64 	%rd223, %rd41, %rd155;
	bra.uni 	$L__BB21_36;
$L__BB21_34:
	cvt.s64.s32 	%rd146, %r24;
	add.s64 	%rd147, %rd146, %rd4;
	mad.lo.s32 	%r241, %r23, 3072, -196608;
	cvt.s64.s32 	%rd148, %r241;
	add.s64 	%rd149, %rd147, %rd148;
	shl.b64 	%rd150, %rd149, 1;
	add.s64 	%rd223, %rd213, %rd150;
$L__BB21_36:
	shl.b32 	%r247, %r23, 6;
	add.s32 	%r248, %r247, %r30;
	shl.b32 	%r249, %r23, 3;
	and.b32  	%r250, %r249, 56;
	xor.b32  	%r251, %r250, %r24;
	add.s32 	%r252, %r248, %r251;
	shl.b32 	%r253, %r252, 1;
	add.s32 	%r246, %r128, %r253;
	cp.async.cg.shared.global [%r246], [%rd223],16;
	setp.lt.s32 	%p18, %r3, -768;
	@%p18 bra 	$L__BB21_38;
	bra.uni 	$L__BB21_37;
$L__BB21_38:
	cvt.s64.s32 	%rd162, %r26;
	add.s64 	%rd163, %rd162, %rd4;
	add.s32 	%r258, %r25, %r36;
	mul.lo.s32 	%r259, %r258, 3072;
	cvt.s64.s32 	%rd164, %r259;
	add.s64 	%rd165, %rd163, %rd164;
	shl.b64 	%rd166, %rd165, 1;
	add.s64 	%rd224, %rd41, %rd166;
	bra.uni 	$L__BB21_39;
$L__BB21_37:
	cvt.s64.s32 	%rd157, %r26;
	add.s64 	%rd158, %rd157, %rd4;
	mad.lo.s32 	%r255, %r25, 3072, -196608;
	cvt.s64.s32 	%rd159, %r255;
	add.s64 	%rd160, %rd158, %rd159;
	shl.b64 	%rd161, %rd160, 1;
	add.s64 	%rd224, %rd213, %rd161;
$L__BB21_39:
	shl.b32 	%r261, %r25, 6;
	add.s32 	%r262, %r261, %r30;
	shl.b32 	%r263, %r25, 3;
	and.b32  	%r264, %r263, 56;
	xor.b32  	%r265, %r264, %r26;
	add.s32 	%r266, %r262, %r265;
	shl.b32 	%r267, %r266, 1;
	add.s32 	%r260, %r128, %r267;
	cp.async.cg.shared.global [%r260], [%rd224],16;
	setp.lt.s32 	%p19, %r3, -896;
	@%p19 bra 	$L__BB21_41;
	bra.uni 	$L__BB21_40;
$L__BB21_41:
	cvt.s64.s32 	%rd173, %r28;
	add.s64 	%rd174, %rd173, %rd4;
	add.s32 	%r272, %r27, %r36;
	mul.lo.s32 	%r273, %r272, 3072;
	cvt.s64.s32 	%rd175, %r273;
	add.s64 	%rd176, %rd174, %rd175;
	shl.b64 	%rd177, %rd176, 1;
	add.s64 	%rd225, %rd41, %rd177;
	bra.uni 	$L__BB21_42;
$L__BB21_40:
	cvt.s64.s32 	%rd168, %r28;
	add.s64 	%rd169, %rd168, %rd4;
	mad.lo.s32 	%r269, %r27, 3072, -196608;
	cvt.s64.s32 	%rd170, %r269;
	add.s64 	%rd171, %rd169, %rd170;
	shl.b64 	%rd172, %rd171, 1;
	add.s64 	%rd225, %rd213, %rd172;
$L__BB21_42:
	shl.b32 	%r275, %r27, 6;
	add.s32 	%r276, %r275, %r30;
	shl.b32 	%r277, %r27, 3;
	and.b32  	%r278, %r277, 56;
	xor.b32  	%r279, %r278, %r28;
	add.s32 	%r280, %r276, %r279;
	shl.b32 	%r281, %r280, 1;
	add.s32 	%r274, %r128, %r281;
	cp.async.cg.shared.global [%r274], [%rd225],16;
$L__BB21_43:
	cp.async.commit_group;
	setp.eq.s32 	%p20, %r377, 0;
	@%p20 bra 	$L__BB21_45;
	cp.async.wait_group 1;
	bar.sync 	0;
	add.s32 	%r283, %r377, -1;
	shr.u32 	%r284, %r283, 31;
	add.s32 	%r285, %r283, %r284;
	and.b32  	%r286, %r285, -2;
	sub.s32 	%r287, %r283, %r286;
	mov.u32 	%r288, buf;
	mad.lo.s32 	%r289, %r287, 24576, %r288;
	shr.u32 	%r290, %r289, 4;
	and.b32  	%r291, %r290, 16320;
	cvt.u64.u32 	%rd187, %r291;
	or.b64  	%rd179, %rd187, 4611686293305360384;
	add.s32 	%r292, %r289, 8192;
	shr.u32 	%r293, %r292, 4;
	and.b32  	%r294, %r293, 16320;
	cvt.u64.u32 	%rd188, %r294;
	or.b64  	%rd180, %rd188, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f960,%f959,%f958,%f957,%f956,%f955,%f954,%f953,%f952,%f951,%f950,%f949,%f948,%f947,%f946,%f945,%f944,%f943,%f942,%f941,%f940,%f939,%f938,%f937,%f936,%f935,%f934,%f933,%f932,%f931,%f930,%f929,%f928,%f927,%f926,%f925,%f924,%f923,%f922,%f921,%f920,%f919,%f918,%f917,%f916,%f915,%f914,%f913,%f912,%f911,%f910,%f909,%f908,%f907,%f906,%f905,%f904,%f903,%f902,%f901,%f900,%f899,%f898,%f897}, %rd179, %rd180, 1, 1, 1, 0, 0;
	add.s32 	%r295, %r289, 32;
	shr.u32 	%r296, %r295, 4;
	and.b32  	%r297, %r296, 16382;
	cvt.u64.u32 	%rd189, %r297;
	or.b64  	%rd181, %rd189, 4611686293305360384;
	add.s32 	%r298, %r289, 8224;
	shr.u32 	%r299, %r298, 4;
	and.b32  	%r300, %r299, 16382;
	cvt.u64.u32 	%rd190, %r300;
	or.b64  	%rd182, %rd190, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f960,%f959,%f958,%f957,%f956,%f955,%f954,%f953,%f952,%f951,%f950,%f949,%f948,%f947,%f946,%f945,%f944,%f943,%f942,%f941,%f940,%f939,%f938,%f937,%f936,%f935,%f934,%f933,%f932,%f931,%f930,%f929,%f928,%f927,%f926,%f925,%f924,%f923,%f922,%f921,%f920,%f919,%f918,%f917,%f916,%f915,%f914,%f913,%f912,%f911,%f910,%f909,%f908,%f907,%f906,%f905,%f904,%f903,%f902,%f901,%f900,%f899,%f898,%f897}, %rd181, %rd182, 1, 1, 1, 0, 0;
	add.s32 	%r301, %r289, 64;
	shr.u32 	%r302, %r301, 4;
	and.b32  	%r303, %r302, 16380;
	cvt.u64.u32 	%rd191, %r303;
	or.b64  	%rd183, %rd191, 4611686293305360384;
	add.s32 	%r304, %r289, 8256;
	shr.u32 	%r305, %r304, 4;
	and.b32  	%r306, %r305, 16380;
	cvt.u64.u32 	%rd192, %r306;
	or.b64  	%rd184, %rd192, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f960,%f959,%f958,%f957,%f956,%f955,%f954,%f953,%f952,%f951,%f950,%f949,%f948,%f947,%f946,%f945,%f944,%f943,%f942,%f941,%f940,%f939,%f938,%f937,%f936,%f935,%f934,%f933,%f932,%f931,%f930,%f929,%f928,%f927,%f926,%f925,%f924,%f923,%f922,%f921,%f920,%f919,%f918,%f917,%f916,%f915,%f914,%f913,%f912,%f911,%f910,%f909,%f908,%f907,%f906,%f905,%f904,%f903,%f902,%f901,%f900,%f899,%f898,%f897}, %rd183, %rd184, 1, 1, 1, 0, 0;
	add.s32 	%r307, %r289, 96;
	shr.u32 	%r308, %r307, 4;
	and.b32  	%r309, %r308, 16382;
	cvt.u64.u32 	%rd193, %r309;
	or.b64  	%rd185, %rd193, 4611686293305360384;
	add.s32 	%r310, %r289, 8288;
	shr.u32 	%r311, %r310, 4;
	and.b32  	%r312, %r311, 16382;
	cvt.u64.u32 	%rd194, %r312;
	or.b64  	%rd186, %rd194, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f960,%f959,%f958,%f957,%f956,%f955,%f954,%f953,%f952,%f951,%f950,%f949,%f948,%f947,%f946,%f945,%f944,%f943,%f942,%f941,%f940,%f939,%f938,%f937,%f936,%f935,%f934,%f933,%f932,%f931,%f930,%f929,%f928,%f927,%f926,%f925,%f924,%f923,%f922,%f921,%f920,%f919,%f918,%f917,%f916,%f915,%f914,%f913,%f912,%f911,%f910,%f909,%f908,%f907,%f906,%f905,%f904,%f903,%f902,%f901,%f900,%f899,%f898,%f897}, %rd185, %rd186, 1, 1, 1, 0, 0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	bar.sync 	0;
$L__BB21_45:
	add.s32 	%r377, %r377, 1;
	setp.ne.s32 	%p21, %r377, 4;
	@%p21 bra 	$L__BB21_5;
	ld.param.u32 	%r376, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_5];
	ld.param.u32 	%r375, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_4];
	ld.param.u64 	%rd212, [_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii_param_3];
	mov.u32 	%r374, %ctaid.x;
	shl.b32 	%r373, %r374, 7;
	shr.s32 	%r372, %r3, 31;
	shr.u32 	%r346, %r372, 27;
	add.s32 	%r347, %r3, %r346;
	shr.s32 	%r348, %r347, 5;
	shl.b32 	%r349, %r348, 4;
	add.s32 	%r352, %r349, %r36;
	and.b32  	%r353, %r347, -32;
	sub.s32 	%r354, %r3, %r353;
	shr.s32 	%r355, %r354, 31;
	shr.u32 	%r356, %r355, 30;
	add.s32 	%r357, %r354, %r356;
	shr.s32 	%r358, %r357, 2;
	add.s32 	%r359, %r352, %r358;
	shr.u32 	%r360, %r372, 30;
	add.s32 	%r361, %r3, %r360;
	and.b32  	%r362, %r361, 2147483644;
	sub.s32 	%r363, %r3, %r362;
	shl.b32 	%r364, %r363, 1;
	add.s32 	%r367, %r364, %r373;
	cvta.to.global.u64 	%rd195, %rd212;
	mov.u32 	%r368, %ctaid.z;
	cvt.u64.u32 	%rd196, %r368;
	cvt.s64.s32 	%rd197, %r375;
	mul.lo.s64 	%rd198, %rd197, %rd196;
	cvt.s64.s32 	%rd199, %r376;
	mul.lo.s64 	%rd200, %rd198, %rd199;
	{ cvt.rn.f16x2.f32 %r313, %f959, %f960; }
	mul.lo.s32 	%r369, %r359, %r376;
	cvt.s64.s32 	%rd201, %r369;
	cvt.s64.s32 	%rd202, %r367;
	add.s64 	%rd203, %rd201, %rd202;
	add.s64 	%rd204, %rd203, %rd200;
	shl.b64 	%rd205, %rd204, 1;
	add.s64 	%rd206, %rd195, %rd205;
	st.global.u32 	[%rd206], %r313;
	{ cvt.rn.f16x2.f32 %r314, %f957, %f958; }
	shl.b32 	%r370, %r376, 3;
	add.s32 	%r371, %r369, %r370;
	cvt.s64.s32 	%rd207, %r371;
	add.s64 	%rd208, %rd207, %rd202;
	add.s64 	%rd209, %rd208, %rd200;
	shl.b64 	%rd210, %rd209, 1;
	add.s64 	%rd211, %rd195, %rd210;
	st.global.u32 	[%rd211], %r314;
	{ cvt.rn.f16x2.f32 %r315, %f955, %f956; }
	st.global.u32 	[%rd206+16], %r315;
	{ cvt.rn.f16x2.f32 %r316, %f953, %f954; }
	st.global.u32 	[%rd211+16], %r316;
	{ cvt.rn.f16x2.f32 %r317, %f951, %f952; }
	st.global.u32 	[%rd206+32], %r317;
	{ cvt.rn.f16x2.f32 %r318, %f949, %f950; }
	st.global.u32 	[%rd211+32], %r318;
	{ cvt.rn.f16x2.f32 %r319, %f947, %f948; }
	st.global.u32 	[%rd206+48], %r319;
	{ cvt.rn.f16x2.f32 %r320, %f945, %f946; }
	st.global.u32 	[%rd211+48], %r320;
	{ cvt.rn.f16x2.f32 %r321, %f943, %f944; }
	st.global.u32 	[%rd206+64], %r321;
	{ cvt.rn.f16x2.f32 %r322, %f941, %f942; }
	st.global.u32 	[%rd211+64], %r322;
	{ cvt.rn.f16x2.f32 %r323, %f939, %f940; }
	st.global.u32 	[%rd206+80], %r323;
	{ cvt.rn.f16x2.f32 %r324, %f937, %f938; }
	st.global.u32 	[%rd211+80], %r324;
	{ cvt.rn.f16x2.f32 %r325, %f935, %f936; }
	st.global.u32 	[%rd206+96], %r325;
	{ cvt.rn.f16x2.f32 %r326, %f933, %f934; }
	st.global.u32 	[%rd211+96], %r326;
	{ cvt.rn.f16x2.f32 %r327, %f931, %f932; }
	st.global.u32 	[%rd206+112], %r327;
	{ cvt.rn.f16x2.f32 %r328, %f929, %f930; }
	st.global.u32 	[%rd211+112], %r328;
	{ cvt.rn.f16x2.f32 %r329, %f927, %f928; }
	st.global.u32 	[%rd206+128], %r329;
	{ cvt.rn.f16x2.f32 %r330, %f925, %f926; }
	st.global.u32 	[%rd211+128], %r330;
	{ cvt.rn.f16x2.f32 %r331, %f923, %f924; }
	st.global.u32 	[%rd206+144], %r331;
	{ cvt.rn.f16x2.f32 %r332, %f921, %f922; }
	st.global.u32 	[%rd211+144], %r332;
	{ cvt.rn.f16x2.f32 %r333, %f919, %f920; }
	st.global.u32 	[%rd206+160], %r333;
	{ cvt.rn.f16x2.f32 %r334, %f917, %f918; }
	st.global.u32 	[%rd211+160], %r334;
	{ cvt.rn.f16x2.f32 %r335, %f915, %f916; }
	st.global.u32 	[%rd206+176], %r335;
	{ cvt.rn.f16x2.f32 %r336, %f913, %f914; }
	st.global.u32 	[%rd211+176], %r336;
	{ cvt.rn.f16x2.f32 %r337, %f911, %f912; }
	st.global.u32 	[%rd206+192], %r337;
	{ cvt.rn.f16x2.f32 %r338, %f909, %f910; }
	st.global.u32 	[%rd211+192], %r338;
	{ cvt.rn.f16x2.f32 %r339, %f907, %f908; }
	st.global.u32 	[%rd206+208], %r339;
	{ cvt.rn.f16x2.f32 %r340, %f905, %f906; }
	st.global.u32 	[%rd211+208], %r340;
	{ cvt.rn.f16x2.f32 %r341, %f903, %f904; }
	st.global.u32 	[%rd206+224], %r341;
	{ cvt.rn.f16x2.f32 %r342, %f901, %f902; }
	st.global.u32 	[%rd211+224], %r342;
	{ cvt.rn.f16x2.f32 %r343, %f899, %f900; }
	st.global.u32 	[%rd206+240], %r343;
	{ cvt.rn.f16x2.f32 %r344, %f897, %f898; }
	st.global.u32 	[%rd211+240], %r344;
$L__BB21_47:
	ret;
}
.visible .entry _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii(
	.param .u64 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_0,
	.param .u64 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_1,
	.param .u64 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_2,
	.param .u64 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_3,
	.param .u64 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_4,
	.param .u32 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_5,
	.param .u32 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_6,
	.param .u32 _Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_7
)
.maxntid 256, 1, 1
.minnctapersm 4
{
	.reg .pred 	%p<167>;
	.reg .b16 	%rs<89>;
	.reg .f32 	%f<257>;
	.reg .b32 	%r<2743>;
	.reg .b64 	%rd<150>;
	.shared .align 16 .b8 _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors[256];
	ld.param.u64 	%rd8, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_0];
	ld.param.u64 	%rd9, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_1];
	ld.param.u64 	%rd10, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_2];
	ld.param.u64 	%rd11, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_3];
	ld.param.u32 	%r524, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_5];
	ld.param.u32 	%r525, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_7];
	mov.u32 	%r611, %tid.x;
	shr.s32 	%r612, %r611, 31;
	shr.u32 	%r613, %r612, 25;
	add.s32 	%r614, %r611, %r613;
	and.b32  	%r615, %r614, -128;
	sub.s32 	%r1, %r611, %r615;
	mov.u32 	%r616, %nctaid.y;
	mov.u32 	%r617, %ctaid.x;
	rem.u32 	%r2, %r617, %r616;
	mov.u32 	%r618, %ctaid.y;
	add.s32 	%r619, %r618, %r617;
	sub.s32 	%r620, %r619, %r2;
	shl.b32 	%r621, %r620, 7;
	shr.s32 	%r3, %r614, 7;
	shr.u32 	%r622, %r612, 28;
	add.s32 	%r623, %r611, %r622;
	and.b32  	%r624, %r623, -16;
	sub.s32 	%r4, %r611, %r624;
	shl.b32 	%r625, %r4, 3;
	shr.s32 	%r626, %r1, 31;
	shr.u32 	%r627, %r626, 28;
	add.s32 	%r628, %r1, %r627;
	shr.s32 	%r5, %r628, 4;
	shl.b32 	%r629, %r3, 6;
	add.s32 	%r630, %r5, %r629;
	add.s32 	%r631, %r630, %r621;
	mul.wide.s32 	%rd21, %r524, %r2;
	shl.b64 	%rd22, %rd21, 7;
	cvt.s64.s32 	%rd1, %r625;
	add.s64 	%rd23, %rd22, %rd1;
	shl.b32 	%r632, %r631, 9;
	cvt.s64.s32 	%rd24, %r632;
	add.s64 	%rd25, %rd23, %rd24;
	shl.b64 	%rd26, %rd25, 1;
	add.s64 	%rd13, %rd9, %rd26;
	ld.global.cs.v4.b32 {%r526,%r527,%r528,%r529}, [%rd13];
	add.s64 	%rd14, %rd13, 256;
	ld.global.cs.v4.b32 {%r530,%r531,%r532,%r533}, [%rd14];
	add.s64 	%rd15, %rd13, 512;
	ld.global.cs.v4.b32 {%r534,%r535,%r536,%r537}, [%rd15];
	add.s64 	%rd16, %rd13, 768;
	ld.global.cs.v4.b32 {%r538,%r539,%r540,%r541}, [%rd16];
	add.s32 	%r633, %r632, 4096;
	cvt.s64.s32 	%rd27, %r633;
	add.s64 	%rd28, %rd23, %rd27;
	shl.b64 	%rd29, %rd28, 1;
	add.s64 	%rd17, %rd9, %rd29;
	ld.global.cs.v4.b32 {%r542,%r543,%r544,%r545}, [%rd17];
	add.s64 	%rd18, %rd17, 256;
	ld.global.cs.v4.b32 {%r546,%r547,%r548,%r549}, [%rd18];
	add.s64 	%rd19, %rd17, 512;
	ld.global.cs.v4.b32 {%r550,%r551,%r552,%r553}, [%rd19];
	add.s64 	%rd20, %rd17, 768;
	ld.global.cs.v4.b32 {%r554,%r555,%r556,%r557}, [%rd20];
	add.s32 	%r634, %r621, %r629;
	setp.ne.s32 	%p34, %r4, 0;
	shr.s32 	%r635, %r625, 31;
	shr.u32 	%r636, %r635, 27;
	add.s32 	%r637, %r625, %r636;
	and.b32  	%r638, %r637, -32;
	sub.s32 	%r639, %r625, %r638;
	cvt.s64.s32 	%rd2, %r639;
	shr.s32 	%r640, %r4, 31;
	shr.u32 	%r641, %r640, 29;
	add.s32 	%r642, %r4, %r641;
	shr.s32 	%r22, %r642, 3;
	mov.u32 	%r643, 8;
	shr.u32 	%r644, %r635, 26;
	add.s32 	%r645, %r625, %r644;
	and.b32  	%r646, %r645, -64;
	sub.s32 	%r23, %r625, %r646;
	mov.f32 	%f9, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f9;
  mov.b32 %r558, {low,low};}
	{ add.bf16x2 %r559,%r526,%r530; }
	{ add.bf16x2 %r562,%r534,%r538; }
	{ add.bf16x2 %r565,%r559,%r562; }
	{fma.rn.bf16x2 %r568,%r565,%r565,%r558;
}
	{ add.bf16x2 %r572,%r527,%r531; }
	{ add.bf16x2 %r575,%r535,%r539; }
	{ add.bf16x2 %r578,%r572,%r575; }
	{fma.rn.bf16x2 %r581,%r578,%r578,%r568;
}
	{ add.bf16x2 %r585,%r528,%r532; }
	{ add.bf16x2 %r588,%r536,%r540; }
	{ add.bf16x2 %r591,%r585,%r588; }
	{fma.rn.bf16x2 %r594,%r591,%r591,%r581;
}
	{ add.bf16x2 %r598,%r529,%r533; }
	{ add.bf16x2 %r601,%r537,%r541; }
	{ add.bf16x2 %r604,%r598,%r601; }
	{fma.rn.bf16x2 %r607,%r604,%r604,%r594;
}
	mov.b32 	{%rs1, %rs2}, %r607;
	{ cvt.f32.bf16 %f10, %rs1;}
	mov.u32 	%r647, 1;
	{ cvt.f32.bf16 %f11, %rs2;}
	add.f32 	%f12, %f10, %f11;
	mov.b32 	%r648, %f12;
	mov.u32 	%r649, 4127;
	mov.u32 	%r650, -1;
	shfl.sync.bfly.b32 	%r651|%p35, %r648, %r647, %r649, %r650;
	mov.b32 	%f13, %r651;
	add.f32 	%f14, %f12, %f13;
	mov.b32 	%r652, %f14;
	mov.u32 	%r653, 2;
	shfl.sync.bfly.b32 	%r654|%p36, %r652, %r653, %r649, %r650;
	mov.b32 	%f15, %r654;
	add.f32 	%f16, %f14, %f15;
	mov.b32 	%r655, %f16;
	mov.u32 	%r656, 4;
	shfl.sync.bfly.b32 	%r657|%p37, %r655, %r656, %r649, %r650;
	mov.b32 	%f17, %r657;
	add.f32 	%f1, %f16, %f17;
	mov.b32 	%r658, %f1;
	shfl.sync.bfly.b32 	%r28|%p1, %r658, %r643, %r649, %r650;
	add.s32 	%r29, %r634, %r5;
	@%p34 bra 	$L__BB24_2;
	mov.b32 	%f19, %r28;
	add.f32 	%f20, %f1, %f19;
	fma.rn.f32 	%f21, %f20, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f18, %f21;
	{  cvt.rn.f16.f32 %rs3, %f18;}
	shr.s32 	%r659, %r29, 31;
	shr.u32 	%r660, %r659, 26;
	add.s32 	%r661, %r29, %r660;
	and.b32  	%r662, %r661, 2147483584;
	sub.s32 	%r663, %r29, %r662;
	shl.b32 	%r664, %r3, 7;
	mov.u32 	%r665, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r666, %r665, %r664;
	shl.b32 	%r667, %r663, 1;
	add.s32 	%r668, %r666, %r667;
	st.shared.u16 	[%r668], %rs3;
$L__BB24_2:
	setp.gt.s32 	%p38, %r4, 7;
	cvta.to.global.u64 	%rd30, %rd10;
	shl.b64 	%rd31, %rd1, 1;
	add.s64 	%rd32, %rd30, %rd31;
	ld.global.v4.u32 	{%r670, %r671, %r672, %r673}, [%rd32];
	shl.b32 	%r34, %r29, 6;
	or.b32  	%r674, %r34, 32;
	cvt.s64.s32 	%rd33, %r674;
	add.s64 	%rd34, %rd33, %rd2;
	cvta.to.global.u64 	%rd3, %rd11;
	shl.b64 	%rd35, %rd34, 1;
	add.s64 	%rd4, %rd3, %rd35;
	@%p38 bra 	$L__BB24_4;
	cvt.s64.s32 	%rd36, %r34;
	add.s64 	%rd37, %rd36, %rd2;
	shl.b64 	%rd38, %rd37, 1;
	add.s64 	%rd39, %rd3, %rd38;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd39];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4];
$L__BB24_4:
	{ mul.bf16x2 %r683,%r565,%r670; }
	mov.b32 	{%rs4, %rs5}, %r683;
	{ cvt.f32.bf16 %f22, %rs4;}
	{ cvt.f32.bf16 %f23, %rs5;}
	{ cvt.rn.f16x2.f32 %r2624, %f23, %f22; }
	mov.u32 	%r687, 4127;
	mov.u32 	%r688, 4;
	mov.u32 	%r689, -1;
	shfl.sync.bfly.b32 	%r2623|%p2, %r2624, %r688, %r687, %r689;
	@%p38 bra 	$L__BB24_8;
	setp.gt.s32 	%p40, %r4, 3;
	@%p40 bra 	$L__BB24_7;
	{neg.f16x2 %r2623,%r2623;
}
$L__BB24_7:
	{mul.f16x2 %r692,%r2624,%r2634;
}
	{fma.rn.f16x2 %r2624,%r2623,%r2638,%r692;
}
$L__BB24_8:
	{ mul.bf16x2 %r699,%r578,%r671; }
	mov.b32 	{%rs6, %rs7}, %r699;
	{ cvt.f32.bf16 %f26, %rs6;}
	{ cvt.f32.bf16 %f27, %rs7;}
	{ cvt.rn.f16x2.f32 %r2626, %f27, %f26; }
	shfl.sync.bfly.b32 	%r2625|%p3, %r2626, %r688, %r687, %r689;
	@%p38 bra 	$L__BB24_12;
	setp.gt.s32 	%p42, %r4, 3;
	@%p42 bra 	$L__BB24_11;
	{neg.f16x2 %r2625,%r2625;
}
$L__BB24_11:
	{mul.f16x2 %r708,%r2626,%r2633;
}
	{fma.rn.f16x2 %r2626,%r2625,%r2637,%r708;
}
$L__BB24_12:
	{ mul.bf16x2 %r715,%r591,%r672; }
	mov.b32 	{%rs8, %rs9}, %r715;
	{ cvt.f32.bf16 %f30, %rs8;}
	{ cvt.f32.bf16 %f31, %rs9;}
	{ cvt.rn.f16x2.f32 %r2628, %f31, %f30; }
	mov.u32 	%r719, 4127;
	mov.u32 	%r720, 4;
	mov.u32 	%r721, -1;
	shfl.sync.bfly.b32 	%r2627|%p4, %r2628, %r720, %r719, %r721;
	@%p38 bra 	$L__BB24_16;
	setp.gt.s32 	%p44, %r4, 3;
	@%p44 bra 	$L__BB24_15;
	{neg.f16x2 %r2627,%r2627;
}
$L__BB24_15:
	{mul.f16x2 %r724,%r2628,%r2632;
}
	{fma.rn.f16x2 %r2628,%r2627,%r2636,%r724;
}
$L__BB24_16:
	{ mul.bf16x2 %r731,%r604,%r673; }
	mov.b32 	{%rs10, %rs11}, %r731;
	{ cvt.f32.bf16 %f34, %rs10;}
	{ cvt.f32.bf16 %f35, %rs11;}
	{ cvt.rn.f16x2.f32 %r2630, %f35, %f34; }
	shfl.sync.bfly.b32 	%r2629|%p5, %r2630, %r720, %r719, %r721;
	@%p38 bra 	$L__BB24_20;
	setp.gt.s32 	%p46, %r4, 3;
	@%p46 bra 	$L__BB24_19;
	{neg.f16x2 %r2629,%r2629;
}
$L__BB24_19:
	{mul.f16x2 %r740,%r2630,%r2631;
}
	{fma.rn.f16x2 %r2630,%r2629,%r2635,%r740;
}
$L__BB24_20:
	shl.b32 	%r800, %r5, 3;
	and.b32  	%r801, %r800, 56;
	xor.b32  	%r802, %r801, %r23;
	shl.b32 	%r803, %r5, 6;
	add.s32 	%r804, %r802, %r803;
	shl.b32 	%r805, %r3, 14;
	mov.u32 	%r806, data;
	add.s32 	%r807, %r806, %r805;
	shl.b32 	%r808, %r22, 13;
	add.s32 	%r809, %r807, %r808;
	shl.b32 	%r810, %r804, 1;
	add.s32 	%r811, %r809, %r810;
	mov.u32 	%r812, 1;
	mov.u32 	%r813, 2;
	st.shared.v4.u32 	[%r811], {%r2624, %r2626, %r2628, %r2630};
	mov.f32 	%f38, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f38;
  mov.b32 %r747, {low,low};}
	{ add.bf16x2 %r748,%r542,%r546; }
	{ add.bf16x2 %r751,%r550,%r554; }
	{ add.bf16x2 %r754,%r748,%r751; }
	{fma.rn.bf16x2 %r757,%r754,%r754,%r747;
}
	{ add.bf16x2 %r761,%r543,%r547; }
	{ add.bf16x2 %r764,%r551,%r555; }
	{ add.bf16x2 %r767,%r761,%r764; }
	{fma.rn.bf16x2 %r770,%r767,%r767,%r757;
}
	{ add.bf16x2 %r774,%r544,%r548; }
	{ add.bf16x2 %r777,%r552,%r556; }
	{ add.bf16x2 %r780,%r774,%r777; }
	{fma.rn.bf16x2 %r783,%r780,%r780,%r770;
}
	{ add.bf16x2 %r787,%r545,%r549; }
	{ add.bf16x2 %r790,%r553,%r557; }
	{ add.bf16x2 %r793,%r787,%r790; }
	{fma.rn.bf16x2 %r796,%r793,%r793,%r783;
}
	mov.b32 	{%rs12, %rs13}, %r796;
	{ cvt.f32.bf16 %f39, %rs12;}
	{ cvt.f32.bf16 %f40, %rs13;}
	add.f32 	%f41, %f39, %f40;
	mov.b32 	%r814, %f41;
	mov.u32 	%r815, 4127;
	mov.u32 	%r816, -1;
	shfl.sync.bfly.b32 	%r817|%p47, %r814, %r812, %r815, %r816;
	mov.b32 	%f42, %r817;
	add.f32 	%f43, %f41, %f42;
	mov.b32 	%r818, %f43;
	shfl.sync.bfly.b32 	%r819|%p48, %r818, %r813, %r815, %r816;
	mov.b32 	%f44, %r819;
	add.f32 	%f45, %f43, %f44;
	mov.b32 	%r820, %f45;
	mov.u32 	%r821, 4;
	shfl.sync.bfly.b32 	%r822|%p49, %r820, %r821, %r815, %r816;
	mov.b32 	%f46, %r822;
	add.f32 	%f47, %f45, %f46;
	mov.b32 	%r823, %f47;
	mov.u32 	%r824, 8;
	shfl.sync.bfly.b32 	%r825|%p50, %r823, %r824, %r815, %r816;
	mov.b32 	%f48, %r825;
	add.f32 	%f2, %f47, %f48;
	add.s32 	%r83, %r5, 8;
	@%p34 bra 	$L__BB24_22;
	fma.rn.f32 	%f50, %f2, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f49, %f50;
	{  cvt.rn.f16.f32 %rs14, %f49;}
	add.s32 	%r833, %r634, %r83;
	shr.s32 	%r834, %r833, 31;
	shr.u32 	%r835, %r834, 26;
	add.s32 	%r836, %r833, %r835;
	and.b32  	%r837, %r836, 2147483584;
	sub.s32 	%r838, %r833, %r837;
	shl.b32 	%r839, %r838, 1;
	shl.b32 	%r840, %r3, 7;
	mov.u32 	%r841, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r842, %r841, %r840;
	add.s32 	%r843, %r842, %r839;
	st.shared.u16 	[%r843], %rs14;
$L__BB24_22:
	mul.wide.s32 	%rd41, %r625, 2;
	add.s64 	%rd42, %rd30, %rd41;
	ld.global.v4.u32 	{%r845, %r846, %r847, %r848}, [%rd42];
	@%p38 bra 	$L__BB24_24;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd4+960];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4+1024];
$L__BB24_24:
	{ mul.bf16x2 %r857,%r754,%r845; }
	mov.b32 	{%rs15, %rs16}, %r857;
	{ cvt.f32.bf16 %f51, %rs15;}
	{ cvt.f32.bf16 %f52, %rs16;}
	{ cvt.rn.f16x2.f32 %r2640, %f52, %f51; }
	mov.u32 	%r861, 4127;
	mov.u32 	%r862, 4;
	mov.u32 	%r863, -1;
	shfl.sync.bfly.b32 	%r2639|%p6, %r2640, %r862, %r861, %r863;
	@%p38 bra 	$L__BB24_28;
	setp.gt.s32 	%p54, %r4, 3;
	@%p54 bra 	$L__BB24_27;
	{neg.f16x2 %r2639,%r2639;
}
$L__BB24_27:
	{mul.f16x2 %r866,%r2640,%r2634;
}
	{fma.rn.f16x2 %r2640,%r2639,%r2638,%r866;
}
$L__BB24_28:
	{ mul.bf16x2 %r873,%r767,%r846; }
	mov.b32 	{%rs17, %rs18}, %r873;
	{ cvt.f32.bf16 %f55, %rs17;}
	{ cvt.f32.bf16 %f56, %rs18;}
	{ cvt.rn.f16x2.f32 %r2642, %f56, %f55; }
	shfl.sync.bfly.b32 	%r2641|%p7, %r2642, %r862, %r861, %r863;
	@%p38 bra 	$L__BB24_32;
	setp.gt.s32 	%p56, %r4, 3;
	@%p56 bra 	$L__BB24_31;
	{neg.f16x2 %r2641,%r2641;
}
$L__BB24_31:
	{mul.f16x2 %r882,%r2642,%r2633;
}
	{fma.rn.f16x2 %r2642,%r2641,%r2637,%r882;
}
$L__BB24_32:
	{ mul.bf16x2 %r889,%r780,%r847; }
	mov.b32 	{%rs19, %rs20}, %r889;
	{ cvt.f32.bf16 %f59, %rs19;}
	{ cvt.f32.bf16 %f60, %rs20;}
	{ cvt.rn.f16x2.f32 %r2644, %f60, %f59; }
	mov.u32 	%r893, 4127;
	mov.u32 	%r894, 4;
	mov.u32 	%r895, -1;
	shfl.sync.bfly.b32 	%r2643|%p8, %r2644, %r894, %r893, %r895;
	@%p38 bra 	$L__BB24_36;
	setp.gt.s32 	%p58, %r4, 3;
	@%p58 bra 	$L__BB24_35;
	{neg.f16x2 %r2643,%r2643;
}
$L__BB24_35:
	{mul.f16x2 %r898,%r2644,%r2632;
}
	{fma.rn.f16x2 %r2644,%r2643,%r2636,%r898;
}
$L__BB24_36:
	{ mul.bf16x2 %r905,%r793,%r848; }
	mov.b32 	{%rs21, %rs22}, %r905;
	{ cvt.f32.bf16 %f63, %rs21;}
	{ cvt.f32.bf16 %f64, %rs22;}
	{ cvt.rn.f16x2.f32 %r2646, %f64, %f63; }
	shfl.sync.bfly.b32 	%r2645|%p9, %r2646, %r894, %r893, %r895;
	@%p38 bra 	$L__BB24_40;
	setp.gt.s32 	%p60, %r4, 3;
	@%p60 bra 	$L__BB24_39;
	{neg.f16x2 %r2645,%r2645;
}
$L__BB24_39:
	{mul.f16x2 %r914,%r2646,%r2631;
}
	{fma.rn.f16x2 %r2646,%r2645,%r2635,%r914;
}
$L__BB24_40:
	shl.b32 	%r1006, %r83, 3;
	and.b32  	%r1007, %r1006, 56;
	xor.b32  	%r1008, %r1007, %r23;
	shl.b32 	%r1009, %r83, 6;
	add.s32 	%r1010, %r1008, %r1009;
	shl.b32 	%r1016, %r1010, 1;
	add.s32 	%r1017, %r809, %r1016;
	mov.u32 	%r1018, 1;
	mov.u32 	%r1019, 2;
	st.shared.v4.u32 	[%r1017], {%r2640, %r2642, %r2644, %r2646};
	add.s32 	%r1029, %r632, 8192;
	cvt.s64.s32 	%rd51, %r1029;
	add.s64 	%rd56, %rd23, %rd51;
	shl.b64 	%rd57, %rd56, 1;
	add.s64 	%rd43, %rd9, %rd57;
	ld.global.cs.v4.b32 {%r921,%r922,%r923,%r924}, [%rd43];
	add.s64 	%rd44, %rd43, 256;
	ld.global.cs.v4.b32 {%r925,%r926,%r927,%r928}, [%rd44];
	add.s64 	%rd45, %rd43, 512;
	ld.global.cs.v4.b32 {%r929,%r930,%r931,%r932}, [%rd45];
	add.s64 	%rd46, %rd43, 768;
	ld.global.cs.v4.b32 {%r933,%r934,%r935,%r936}, [%rd46];
	add.s32 	%r1031, %r632, 12288;
	cvt.s64.s32 	%rd58, %r1031;
	add.s64 	%rd59, %rd23, %rd58;
	shl.b64 	%rd60, %rd59, 1;
	add.s64 	%rd47, %rd9, %rd60;
	ld.global.cs.v4.b32 {%r937,%r938,%r939,%r940}, [%rd47];
	add.s64 	%rd48, %rd47, 256;
	ld.global.cs.v4.b32 {%r941,%r942,%r943,%r944}, [%rd48];
	add.s64 	%rd49, %rd47, 512;
	ld.global.cs.v4.b32 {%r945,%r946,%r947,%r948}, [%rd49];
	add.s64 	%rd50, %rd47, 768;
	ld.global.cs.v4.b32 {%r949,%r950,%r951,%r952}, [%rd50];
	mov.f32 	%f67, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f67;
  mov.b32 %r953, {low,low};}
	{ add.bf16x2 %r954,%r921,%r925; }
	{ add.bf16x2 %r957,%r929,%r933; }
	{ add.bf16x2 %r960,%r954,%r957; }
	{fma.rn.bf16x2 %r963,%r960,%r960,%r953;
}
	{ add.bf16x2 %r967,%r922,%r926; }
	{ add.bf16x2 %r970,%r930,%r934; }
	{ add.bf16x2 %r973,%r967,%r970; }
	{fma.rn.bf16x2 %r976,%r973,%r973,%r963;
}
	{ add.bf16x2 %r980,%r923,%r927; }
	{ add.bf16x2 %r983,%r931,%r935; }
	{ add.bf16x2 %r986,%r980,%r983; }
	{fma.rn.bf16x2 %r989,%r986,%r986,%r976;
}
	{ add.bf16x2 %r993,%r924,%r928; }
	{ add.bf16x2 %r996,%r932,%r936; }
	{ add.bf16x2 %r999,%r993,%r996; }
	{fma.rn.bf16x2 %r1002,%r999,%r999,%r989;
}
	mov.b32 	{%rs23, %rs24}, %r1002;
	{ cvt.f32.bf16 %f68, %rs23;}
	{ cvt.f32.bf16 %f69, %rs24;}
	add.f32 	%f70, %f68, %f69;
	mov.b32 	%r1032, %f70;
	mov.u32 	%r1033, 4127;
	mov.u32 	%r1034, -1;
	shfl.sync.bfly.b32 	%r1035|%p61, %r1032, %r1018, %r1033, %r1034;
	mov.b32 	%f71, %r1035;
	add.f32 	%f72, %f70, %f71;
	mov.b32 	%r1036, %f72;
	shfl.sync.bfly.b32 	%r1037|%p62, %r1036, %r1019, %r1033, %r1034;
	mov.b32 	%f73, %r1037;
	add.f32 	%f74, %f72, %f73;
	mov.b32 	%r1038, %f74;
	mov.u32 	%r1039, 4;
	shfl.sync.bfly.b32 	%r1040|%p63, %r1038, %r1039, %r1033, %r1034;
	mov.b32 	%f75, %r1040;
	add.f32 	%f76, %f74, %f75;
	mov.b32 	%r1041, %f76;
	mov.u32 	%r1042, 8;
	shfl.sync.bfly.b32 	%r1043|%p64, %r1041, %r1042, %r1033, %r1034;
	mov.b32 	%f77, %r1043;
	add.f32 	%f3, %f76, %f77;
	add.s32 	%r153, %r5, 16;
	@%p34 bra 	$L__BB24_42;
	fma.rn.f32 	%f79, %f3, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f78, %f79;
	{  cvt.rn.f16.f32 %rs25, %f78;}
	add.s32 	%r1044, %r634, %r153;
	shr.s32 	%r1045, %r1044, 31;
	shr.u32 	%r1046, %r1045, 26;
	add.s32 	%r1047, %r1044, %r1046;
	and.b32  	%r1048, %r1047, 2147483584;
	sub.s32 	%r1049, %r1044, %r1048;
	shl.b32 	%r1050, %r1049, 1;
	shl.b32 	%r1051, %r3, 7;
	mov.u32 	%r1052, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r1053, %r1052, %r1051;
	add.s32 	%r1054, %r1053, %r1050;
	st.shared.u16 	[%r1054], %rs25;
$L__BB24_42:
	ld.global.v4.u32 	{%r1056, %r1057, %r1058, %r1059}, [%rd42];
	@%p38 bra 	$L__BB24_44;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd4+1984];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4+2048];
$L__BB24_44:
	{ mul.bf16x2 %r1068,%r960,%r1056; }
	mov.b32 	{%rs26, %rs27}, %r1068;
	{ cvt.f32.bf16 %f80, %rs26;}
	{ cvt.f32.bf16 %f81, %rs27;}
	{ cvt.rn.f16x2.f32 %r2656, %f81, %f80; }
	mov.u32 	%r1072, 4127;
	mov.u32 	%r1073, 4;
	mov.u32 	%r1074, -1;
	shfl.sync.bfly.b32 	%r2655|%p10, %r2656, %r1073, %r1072, %r1074;
	@%p38 bra 	$L__BB24_48;
	setp.gt.s32 	%p68, %r4, 3;
	@%p68 bra 	$L__BB24_47;
	{neg.f16x2 %r2655,%r2655;
}
$L__BB24_47:
	{mul.f16x2 %r1077,%r2656,%r2634;
}
	{fma.rn.f16x2 %r2656,%r2655,%r2638,%r1077;
}
$L__BB24_48:
	{ mul.bf16x2 %r1084,%r973,%r1057; }
	mov.b32 	{%rs28, %rs29}, %r1084;
	{ cvt.f32.bf16 %f84, %rs28;}
	{ cvt.f32.bf16 %f85, %rs29;}
	{ cvt.rn.f16x2.f32 %r2658, %f85, %f84; }
	shfl.sync.bfly.b32 	%r2657|%p11, %r2658, %r1073, %r1072, %r1074;
	@%p38 bra 	$L__BB24_52;
	setp.gt.s32 	%p70, %r4, 3;
	@%p70 bra 	$L__BB24_51;
	{neg.f16x2 %r2657,%r2657;
}
$L__BB24_51:
	{mul.f16x2 %r1093,%r2658,%r2633;
}
	{fma.rn.f16x2 %r2658,%r2657,%r2637,%r1093;
}
$L__BB24_52:
	{ mul.bf16x2 %r1100,%r986,%r1058; }
	mov.b32 	{%rs30, %rs31}, %r1100;
	{ cvt.f32.bf16 %f88, %rs30;}
	{ cvt.f32.bf16 %f89, %rs31;}
	{ cvt.rn.f16x2.f32 %r2660, %f89, %f88; }
	mov.u32 	%r1104, 4127;
	mov.u32 	%r1105, 4;
	mov.u32 	%r1106, -1;
	shfl.sync.bfly.b32 	%r2659|%p12, %r2660, %r1105, %r1104, %r1106;
	@%p38 bra 	$L__BB24_56;
	setp.gt.s32 	%p72, %r4, 3;
	@%p72 bra 	$L__BB24_55;
	{neg.f16x2 %r2659,%r2659;
}
$L__BB24_55:
	{mul.f16x2 %r1109,%r2660,%r2632;
}
	{fma.rn.f16x2 %r2660,%r2659,%r2636,%r1109;
}
$L__BB24_56:
	{ mul.bf16x2 %r1116,%r999,%r1059; }
	mov.b32 	{%rs32, %rs33}, %r1116;
	{ cvt.f32.bf16 %f92, %rs32;}
	{ cvt.f32.bf16 %f93, %rs33;}
	{ cvt.rn.f16x2.f32 %r2662, %f93, %f92; }
	shfl.sync.bfly.b32 	%r2661|%p13, %r2662, %r1105, %r1104, %r1106;
	@%p38 bra 	$L__BB24_60;
	setp.gt.s32 	%p74, %r4, 3;
	@%p74 bra 	$L__BB24_59;
	{neg.f16x2 %r2661,%r2661;
}
$L__BB24_59:
	{mul.f16x2 %r1125,%r2662,%r2631;
}
	{fma.rn.f16x2 %r2662,%r2661,%r2635,%r1125;
}
$L__BB24_60:
	shl.b32 	%r1185, %r153, 3;
	and.b32  	%r1186, %r1185, 56;
	xor.b32  	%r1187, %r1186, %r23;
	shl.b32 	%r1188, %r153, 6;
	add.s32 	%r1189, %r1187, %r1188;
	shl.b32 	%r1195, %r1189, 1;
	add.s32 	%r1196, %r809, %r1195;
	mov.u32 	%r1197, 1;
	mov.u32 	%r1198, 2;
	st.shared.v4.u32 	[%r1196], {%r2656, %r2658, %r2660, %r2662};
	mov.f32 	%f96, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f96;
  mov.b32 %r1132, {low,low};}
	{ add.bf16x2 %r1133,%r937,%r941; }
	{ add.bf16x2 %r1136,%r945,%r949; }
	{ add.bf16x2 %r1139,%r1133,%r1136; }
	{fma.rn.bf16x2 %r1142,%r1139,%r1139,%r1132;
}
	{ add.bf16x2 %r1146,%r938,%r942; }
	{ add.bf16x2 %r1149,%r946,%r950; }
	{ add.bf16x2 %r1152,%r1146,%r1149; }
	{fma.rn.bf16x2 %r1155,%r1152,%r1152,%r1142;
}
	{ add.bf16x2 %r1159,%r939,%r943; }
	{ add.bf16x2 %r1162,%r947,%r951; }
	{ add.bf16x2 %r1165,%r1159,%r1162; }
	{fma.rn.bf16x2 %r1168,%r1165,%r1165,%r1155;
}
	{ add.bf16x2 %r1172,%r940,%r944; }
	{ add.bf16x2 %r1175,%r948,%r952; }
	{ add.bf16x2 %r1178,%r1172,%r1175; }
	{fma.rn.bf16x2 %r1181,%r1178,%r1178,%r1168;
}
	mov.b32 	{%rs34, %rs35}, %r1181;
	{ cvt.f32.bf16 %f97, %rs34;}
	{ cvt.f32.bf16 %f98, %rs35;}
	add.f32 	%f99, %f97, %f98;
	mov.b32 	%r1199, %f99;
	mov.u32 	%r1200, 4127;
	mov.u32 	%r1201, -1;
	shfl.sync.bfly.b32 	%r1202|%p75, %r1199, %r1197, %r1200, %r1201;
	mov.b32 	%f100, %r1202;
	add.f32 	%f101, %f99, %f100;
	mov.b32 	%r1203, %f101;
	shfl.sync.bfly.b32 	%r1204|%p76, %r1203, %r1198, %r1200, %r1201;
	mov.b32 	%f102, %r1204;
	add.f32 	%f103, %f101, %f102;
	mov.b32 	%r1205, %f103;
	mov.u32 	%r1206, 4;
	shfl.sync.bfly.b32 	%r1207|%p77, %r1205, %r1206, %r1200, %r1201;
	mov.b32 	%f104, %r1207;
	add.f32 	%f105, %f103, %f104;
	mov.b32 	%r1208, %f105;
	mov.u32 	%r1209, 8;
	shfl.sync.bfly.b32 	%r1210|%p78, %r1208, %r1209, %r1200, %r1201;
	mov.b32 	%f106, %r1210;
	add.f32 	%f4, %f105, %f106;
	add.s32 	%r206, %r5, 24;
	@%p34 bra 	$L__BB24_62;
	fma.rn.f32 	%f108, %f4, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f107, %f108;
	{  cvt.rn.f16.f32 %rs36, %f107;}
	add.s32 	%r1218, %r634, %r206;
	shr.s32 	%r1219, %r1218, 31;
	shr.u32 	%r1220, %r1219, 26;
	add.s32 	%r1221, %r1218, %r1220;
	and.b32  	%r1222, %r1221, 2147483584;
	sub.s32 	%r1223, %r1218, %r1222;
	shl.b32 	%r1224, %r1223, 1;
	shl.b32 	%r1225, %r3, 7;
	mov.u32 	%r1226, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r1227, %r1226, %r1225;
	add.s32 	%r1228, %r1227, %r1224;
	st.shared.u16 	[%r1228], %rs36;
$L__BB24_62:
	ld.global.v4.u32 	{%r1230, %r1231, %r1232, %r1233}, [%rd42];
	@%p38 bra 	$L__BB24_64;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd4+3008];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4+3072];
$L__BB24_64:
	{ mul.bf16x2 %r1242,%r1139,%r1230; }
	mov.b32 	{%rs37, %rs38}, %r1242;
	{ cvt.f32.bf16 %f109, %rs37;}
	{ cvt.f32.bf16 %f110, %rs38;}
	{ cvt.rn.f16x2.f32 %r2672, %f110, %f109; }
	mov.u32 	%r1246, 4127;
	mov.u32 	%r1247, 4;
	mov.u32 	%r1248, -1;
	shfl.sync.bfly.b32 	%r2671|%p14, %r2672, %r1247, %r1246, %r1248;
	@%p38 bra 	$L__BB24_68;
	setp.gt.s32 	%p82, %r4, 3;
	@%p82 bra 	$L__BB24_67;
	{neg.f16x2 %r2671,%r2671;
}
$L__BB24_67:
	{mul.f16x2 %r1251,%r2672,%r2634;
}
	{fma.rn.f16x2 %r2672,%r2671,%r2638,%r1251;
}
$L__BB24_68:
	{ mul.bf16x2 %r1258,%r1152,%r1231; }
	mov.b32 	{%rs39, %rs40}, %r1258;
	{ cvt.f32.bf16 %f113, %rs39;}
	{ cvt.f32.bf16 %f114, %rs40;}
	{ cvt.rn.f16x2.f32 %r2674, %f114, %f113; }
	shfl.sync.bfly.b32 	%r2673|%p15, %r2674, %r1247, %r1246, %r1248;
	@%p38 bra 	$L__BB24_72;
	setp.gt.s32 	%p84, %r4, 3;
	@%p84 bra 	$L__BB24_71;
	{neg.f16x2 %r2673,%r2673;
}
$L__BB24_71:
	{mul.f16x2 %r1267,%r2674,%r2633;
}
	{fma.rn.f16x2 %r2674,%r2673,%r2637,%r1267;
}
$L__BB24_72:
	{ mul.bf16x2 %r1274,%r1165,%r1232; }
	mov.b32 	{%rs41, %rs42}, %r1274;
	{ cvt.f32.bf16 %f117, %rs41;}
	{ cvt.f32.bf16 %f118, %rs42;}
	{ cvt.rn.f16x2.f32 %r2676, %f118, %f117; }
	mov.u32 	%r1278, 4127;
	mov.u32 	%r1279, 4;
	mov.u32 	%r1280, -1;
	shfl.sync.bfly.b32 	%r2675|%p16, %r2676, %r1279, %r1278, %r1280;
	@%p38 bra 	$L__BB24_76;
	setp.gt.s32 	%p86, %r4, 3;
	@%p86 bra 	$L__BB24_75;
	{neg.f16x2 %r2675,%r2675;
}
$L__BB24_75:
	{mul.f16x2 %r1283,%r2676,%r2632;
}
	{fma.rn.f16x2 %r2676,%r2675,%r2636,%r1283;
}
$L__BB24_76:
	{ mul.bf16x2 %r1290,%r1178,%r1233; }
	mov.b32 	{%rs43, %rs44}, %r1290;
	{ cvt.f32.bf16 %f121, %rs43;}
	{ cvt.f32.bf16 %f122, %rs44;}
	{ cvt.rn.f16x2.f32 %r2678, %f122, %f121; }
	shfl.sync.bfly.b32 	%r2677|%p17, %r2678, %r1279, %r1278, %r1280;
	@%p38 bra 	$L__BB24_80;
	setp.gt.s32 	%p88, %r4, 3;
	@%p88 bra 	$L__BB24_79;
	{neg.f16x2 %r2677,%r2677;
}
$L__BB24_79:
	{mul.f16x2 %r1299,%r2678,%r2631;
}
	{fma.rn.f16x2 %r2678,%r2677,%r2635,%r1299;
}
$L__BB24_80:
	shl.b32 	%r1391, %r206, 3;
	and.b32  	%r1392, %r1391, 56;
	xor.b32  	%r1393, %r1392, %r23;
	shl.b32 	%r1394, %r206, 6;
	add.s32 	%r1395, %r1393, %r1394;
	shl.b32 	%r1401, %r1395, 1;
	add.s32 	%r1402, %r809, %r1401;
	mov.u32 	%r1403, 1;
	mov.u32 	%r1404, 2;
	st.shared.v4.u32 	[%r1402], {%r2672, %r2674, %r2676, %r2678};
	add.s32 	%r1414, %r632, 16384;
	cvt.s64.s32 	%rd75, %r1414;
	add.s64 	%rd80, %rd23, %rd75;
	shl.b64 	%rd81, %rd80, 1;
	add.s64 	%rd67, %rd9, %rd81;
	ld.global.cs.v4.b32 {%r1306,%r1307,%r1308,%r1309}, [%rd67];
	add.s64 	%rd68, %rd67, 256;
	ld.global.cs.v4.b32 {%r1310,%r1311,%r1312,%r1313}, [%rd68];
	add.s64 	%rd69, %rd67, 512;
	ld.global.cs.v4.b32 {%r1314,%r1315,%r1316,%r1317}, [%rd69];
	add.s64 	%rd70, %rd67, 768;
	ld.global.cs.v4.b32 {%r1318,%r1319,%r1320,%r1321}, [%rd70];
	add.s32 	%r1416, %r632, 20480;
	cvt.s64.s32 	%rd82, %r1416;
	add.s64 	%rd83, %rd23, %rd82;
	shl.b64 	%rd84, %rd83, 1;
	add.s64 	%rd71, %rd9, %rd84;
	ld.global.cs.v4.b32 {%r1322,%r1323,%r1324,%r1325}, [%rd71];
	add.s64 	%rd72, %rd71, 256;
	ld.global.cs.v4.b32 {%r1326,%r1327,%r1328,%r1329}, [%rd72];
	add.s64 	%rd73, %rd71, 512;
	ld.global.cs.v4.b32 {%r1330,%r1331,%r1332,%r1333}, [%rd73];
	add.s64 	%rd74, %rd71, 768;
	ld.global.cs.v4.b32 {%r1334,%r1335,%r1336,%r1337}, [%rd74];
	mov.f32 	%f125, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f125;
  mov.b32 %r1338, {low,low};}
	{ add.bf16x2 %r1339,%r1306,%r1310; }
	{ add.bf16x2 %r1342,%r1314,%r1318; }
	{ add.bf16x2 %r1345,%r1339,%r1342; }
	{fma.rn.bf16x2 %r1348,%r1345,%r1345,%r1338;
}
	{ add.bf16x2 %r1352,%r1307,%r1311; }
	{ add.bf16x2 %r1355,%r1315,%r1319; }
	{ add.bf16x2 %r1358,%r1352,%r1355; }
	{fma.rn.bf16x2 %r1361,%r1358,%r1358,%r1348;
}
	{ add.bf16x2 %r1365,%r1308,%r1312; }
	{ add.bf16x2 %r1368,%r1316,%r1320; }
	{ add.bf16x2 %r1371,%r1365,%r1368; }
	{fma.rn.bf16x2 %r1374,%r1371,%r1371,%r1361;
}
	{ add.bf16x2 %r1378,%r1309,%r1313; }
	{ add.bf16x2 %r1381,%r1317,%r1321; }
	{ add.bf16x2 %r1384,%r1378,%r1381; }
	{fma.rn.bf16x2 %r1387,%r1384,%r1384,%r1374;
}
	mov.b32 	{%rs45, %rs46}, %r1387;
	{ cvt.f32.bf16 %f126, %rs45;}
	{ cvt.f32.bf16 %f127, %rs46;}
	add.f32 	%f128, %f126, %f127;
	mov.b32 	%r1417, %f128;
	mov.u32 	%r1418, 4127;
	mov.u32 	%r1419, -1;
	shfl.sync.bfly.b32 	%r1420|%p89, %r1417, %r1403, %r1418, %r1419;
	mov.b32 	%f129, %r1420;
	add.f32 	%f130, %f128, %f129;
	mov.b32 	%r1421, %f130;
	shfl.sync.bfly.b32 	%r1422|%p90, %r1421, %r1404, %r1418, %r1419;
	mov.b32 	%f131, %r1422;
	add.f32 	%f132, %f130, %f131;
	mov.b32 	%r1423, %f132;
	mov.u32 	%r1424, 4;
	shfl.sync.bfly.b32 	%r1425|%p91, %r1423, %r1424, %r1418, %r1419;
	mov.b32 	%f133, %r1425;
	add.f32 	%f134, %f132, %f133;
	mov.b32 	%r1426, %f134;
	mov.u32 	%r1427, 8;
	shfl.sync.bfly.b32 	%r1428|%p92, %r1426, %r1427, %r1418, %r1419;
	mov.b32 	%f135, %r1428;
	add.f32 	%f5, %f134, %f135;
	add.s32 	%r276, %r5, 32;
	@%p34 bra 	$L__BB24_82;
	fma.rn.f32 	%f137, %f5, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f136, %f137;
	{  cvt.rn.f16.f32 %rs47, %f136;}
	add.s32 	%r1429, %r634, %r276;
	shr.s32 	%r1430, %r1429, 31;
	shr.u32 	%r1431, %r1430, 26;
	add.s32 	%r1432, %r1429, %r1431;
	and.b32  	%r1433, %r1432, 2147483584;
	sub.s32 	%r1434, %r1429, %r1433;
	shl.b32 	%r1435, %r1434, 1;
	shl.b32 	%r1436, %r3, 7;
	mov.u32 	%r1437, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r1438, %r1437, %r1436;
	add.s32 	%r1439, %r1438, %r1435;
	st.shared.u16 	[%r1439], %rs47;
$L__BB24_82:
	ld.global.v4.u32 	{%r1441, %r1442, %r1443, %r1444}, [%rd42];
	@%p38 bra 	$L__BB24_84;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd4+4032];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4+4096];
$L__BB24_84:
	{ mul.bf16x2 %r1453,%r1345,%r1441; }
	mov.b32 	{%rs48, %rs49}, %r1453;
	{ cvt.f32.bf16 %f138, %rs48;}
	{ cvt.f32.bf16 %f139, %rs49;}
	{ cvt.rn.f16x2.f32 %r2688, %f139, %f138; }
	mov.u32 	%r1457, 4127;
	mov.u32 	%r1458, 4;
	mov.u32 	%r1459, -1;
	shfl.sync.bfly.b32 	%r2687|%p18, %r2688, %r1458, %r1457, %r1459;
	@%p38 bra 	$L__BB24_88;
	setp.gt.s32 	%p96, %r4, 3;
	@%p96 bra 	$L__BB24_87;
	{neg.f16x2 %r2687,%r2687;
}
$L__BB24_87:
	{mul.f16x2 %r1462,%r2688,%r2634;
}
	{fma.rn.f16x2 %r2688,%r2687,%r2638,%r1462;
}
$L__BB24_88:
	{ mul.bf16x2 %r1469,%r1358,%r1442; }
	mov.b32 	{%rs50, %rs51}, %r1469;
	{ cvt.f32.bf16 %f142, %rs50;}
	{ cvt.f32.bf16 %f143, %rs51;}
	{ cvt.rn.f16x2.f32 %r2690, %f143, %f142; }
	shfl.sync.bfly.b32 	%r2689|%p19, %r2690, %r1458, %r1457, %r1459;
	@%p38 bra 	$L__BB24_92;
	setp.gt.s32 	%p98, %r4, 3;
	@%p98 bra 	$L__BB24_91;
	{neg.f16x2 %r2689,%r2689;
}
$L__BB24_91:
	{mul.f16x2 %r1478,%r2690,%r2633;
}
	{fma.rn.f16x2 %r2690,%r2689,%r2637,%r1478;
}
$L__BB24_92:
	{ mul.bf16x2 %r1485,%r1371,%r1443; }
	mov.b32 	{%rs52, %rs53}, %r1485;
	{ cvt.f32.bf16 %f146, %rs52;}
	{ cvt.f32.bf16 %f147, %rs53;}
	{ cvt.rn.f16x2.f32 %r2692, %f147, %f146; }
	mov.u32 	%r1489, 4127;
	mov.u32 	%r1490, 4;
	mov.u32 	%r1491, -1;
	shfl.sync.bfly.b32 	%r2691|%p20, %r2692, %r1490, %r1489, %r1491;
	@%p38 bra 	$L__BB24_96;
	setp.gt.s32 	%p100, %r4, 3;
	@%p100 bra 	$L__BB24_95;
	{neg.f16x2 %r2691,%r2691;
}
$L__BB24_95:
	{mul.f16x2 %r1494,%r2692,%r2632;
}
	{fma.rn.f16x2 %r2692,%r2691,%r2636,%r1494;
}
$L__BB24_96:
	{ mul.bf16x2 %r1501,%r1384,%r1444; }
	mov.b32 	{%rs54, %rs55}, %r1501;
	{ cvt.f32.bf16 %f150, %rs54;}
	{ cvt.f32.bf16 %f151, %rs55;}
	{ cvt.rn.f16x2.f32 %r2694, %f151, %f150; }
	shfl.sync.bfly.b32 	%r2693|%p21, %r2694, %r1490, %r1489, %r1491;
	@%p38 bra 	$L__BB24_100;
	setp.gt.s32 	%p102, %r4, 3;
	@%p102 bra 	$L__BB24_99;
	{neg.f16x2 %r2693,%r2693;
}
$L__BB24_99:
	{mul.f16x2 %r1510,%r2694,%r2631;
}
	{fma.rn.f16x2 %r2694,%r2693,%r2635,%r1510;
}
$L__BB24_100:
	shl.b32 	%r1570, %r276, 3;
	and.b32  	%r1571, %r1570, 56;
	xor.b32  	%r1572, %r1571, %r23;
	shl.b32 	%r1573, %r276, 6;
	add.s32 	%r1574, %r1572, %r1573;
	shl.b32 	%r1580, %r1574, 1;
	add.s32 	%r1581, %r809, %r1580;
	mov.u32 	%r1582, 1;
	mov.u32 	%r1583, 2;
	st.shared.v4.u32 	[%r1581], {%r2688, %r2690, %r2692, %r2694};
	mov.f32 	%f154, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f154;
  mov.b32 %r1517, {low,low};}
	{ add.bf16x2 %r1518,%r1322,%r1326; }
	{ add.bf16x2 %r1521,%r1330,%r1334; }
	{ add.bf16x2 %r1524,%r1518,%r1521; }
	{fma.rn.bf16x2 %r1527,%r1524,%r1524,%r1517;
}
	{ add.bf16x2 %r1531,%r1323,%r1327; }
	{ add.bf16x2 %r1534,%r1331,%r1335; }
	{ add.bf16x2 %r1537,%r1531,%r1534; }
	{fma.rn.bf16x2 %r1540,%r1537,%r1537,%r1527;
}
	{ add.bf16x2 %r1544,%r1324,%r1328; }
	{ add.bf16x2 %r1547,%r1332,%r1336; }
	{ add.bf16x2 %r1550,%r1544,%r1547; }
	{fma.rn.bf16x2 %r1553,%r1550,%r1550,%r1540;
}
	{ add.bf16x2 %r1557,%r1325,%r1329; }
	{ add.bf16x2 %r1560,%r1333,%r1337; }
	{ add.bf16x2 %r1563,%r1557,%r1560; }
	{fma.rn.bf16x2 %r1566,%r1563,%r1563,%r1553;
}
	mov.b32 	{%rs56, %rs57}, %r1566;
	{ cvt.f32.bf16 %f155, %rs56;}
	{ cvt.f32.bf16 %f156, %rs57;}
	add.f32 	%f157, %f155, %f156;
	mov.b32 	%r1584, %f157;
	mov.u32 	%r1585, 4127;
	mov.u32 	%r1586, -1;
	shfl.sync.bfly.b32 	%r1587|%p103, %r1584, %r1582, %r1585, %r1586;
	mov.b32 	%f158, %r1587;
	add.f32 	%f159, %f157, %f158;
	mov.b32 	%r1588, %f159;
	shfl.sync.bfly.b32 	%r1589|%p104, %r1588, %r1583, %r1585, %r1586;
	mov.b32 	%f160, %r1589;
	add.f32 	%f161, %f159, %f160;
	mov.b32 	%r1590, %f161;
	mov.u32 	%r1591, 4;
	shfl.sync.bfly.b32 	%r1592|%p105, %r1590, %r1591, %r1585, %r1586;
	mov.b32 	%f162, %r1592;
	add.f32 	%f163, %f161, %f162;
	mov.b32 	%r1593, %f163;
	mov.u32 	%r1594, 8;
	shfl.sync.bfly.b32 	%r1595|%p106, %r1593, %r1594, %r1585, %r1586;
	mov.b32 	%f164, %r1595;
	add.f32 	%f6, %f163, %f164;
	add.s32 	%r329, %r5, 40;
	@%p34 bra 	$L__BB24_102;
	fma.rn.f32 	%f166, %f6, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f165, %f166;
	{  cvt.rn.f16.f32 %rs58, %f165;}
	add.s32 	%r1603, %r634, %r329;
	shr.s32 	%r1604, %r1603, 31;
	shr.u32 	%r1605, %r1604, 26;
	add.s32 	%r1606, %r1603, %r1605;
	and.b32  	%r1607, %r1606, 2147483584;
	sub.s32 	%r1608, %r1603, %r1607;
	shl.b32 	%r1609, %r1608, 1;
	shl.b32 	%r1610, %r3, 7;
	mov.u32 	%r1611, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r1612, %r1611, %r1610;
	add.s32 	%r1613, %r1612, %r1609;
	st.shared.u16 	[%r1613], %rs58;
$L__BB24_102:
	ld.global.v4.u32 	{%r1615, %r1616, %r1617, %r1618}, [%rd42];
	@%p38 bra 	$L__BB24_104;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd4+5056];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4+5120];
$L__BB24_104:
	{ mul.bf16x2 %r1627,%r1524,%r1615; }
	mov.b32 	{%rs59, %rs60}, %r1627;
	{ cvt.f32.bf16 %f167, %rs59;}
	{ cvt.f32.bf16 %f168, %rs60;}
	{ cvt.rn.f16x2.f32 %r2704, %f168, %f167; }
	mov.u32 	%r1631, 4127;
	mov.u32 	%r1632, 4;
	mov.u32 	%r1633, -1;
	shfl.sync.bfly.b32 	%r2703|%p22, %r2704, %r1632, %r1631, %r1633;
	@%p38 bra 	$L__BB24_108;
	setp.gt.s32 	%p110, %r4, 3;
	@%p110 bra 	$L__BB24_107;
	{neg.f16x2 %r2703,%r2703;
}
$L__BB24_107:
	{mul.f16x2 %r1636,%r2704,%r2634;
}
	{fma.rn.f16x2 %r2704,%r2703,%r2638,%r1636;
}
$L__BB24_108:
	{ mul.bf16x2 %r1643,%r1537,%r1616; }
	mov.b32 	{%rs61, %rs62}, %r1643;
	{ cvt.f32.bf16 %f171, %rs61;}
	{ cvt.f32.bf16 %f172, %rs62;}
	{ cvt.rn.f16x2.f32 %r2706, %f172, %f171; }
	shfl.sync.bfly.b32 	%r2705|%p23, %r2706, %r1632, %r1631, %r1633;
	@%p38 bra 	$L__BB24_112;
	setp.gt.s32 	%p112, %r4, 3;
	@%p112 bra 	$L__BB24_111;
	{neg.f16x2 %r2705,%r2705;
}
$L__BB24_111:
	{mul.f16x2 %r1652,%r2706,%r2633;
}
	{fma.rn.f16x2 %r2706,%r2705,%r2637,%r1652;
}
$L__BB24_112:
	{ mul.bf16x2 %r1659,%r1550,%r1617; }
	mov.b32 	{%rs63, %rs64}, %r1659;
	{ cvt.f32.bf16 %f175, %rs63;}
	{ cvt.f32.bf16 %f176, %rs64;}
	{ cvt.rn.f16x2.f32 %r2708, %f176, %f175; }
	mov.u32 	%r1663, 4127;
	mov.u32 	%r1664, 4;
	mov.u32 	%r1665, -1;
	shfl.sync.bfly.b32 	%r2707|%p24, %r2708, %r1664, %r1663, %r1665;
	@%p38 bra 	$L__BB24_116;
	setp.gt.s32 	%p114, %r4, 3;
	@%p114 bra 	$L__BB24_115;
	{neg.f16x2 %r2707,%r2707;
}
$L__BB24_115:
	{mul.f16x2 %r1668,%r2708,%r2632;
}
	{fma.rn.f16x2 %r2708,%r2707,%r2636,%r1668;
}
$L__BB24_116:
	{ mul.bf16x2 %r1675,%r1563,%r1618; }
	mov.b32 	{%rs65, %rs66}, %r1675;
	{ cvt.f32.bf16 %f179, %rs65;}
	{ cvt.f32.bf16 %f180, %rs66;}
	{ cvt.rn.f16x2.f32 %r2710, %f180, %f179; }
	shfl.sync.bfly.b32 	%r2709|%p25, %r2710, %r1664, %r1663, %r1665;
	@%p38 bra 	$L__BB24_120;
	setp.gt.s32 	%p116, %r4, 3;
	@%p116 bra 	$L__BB24_119;
	{neg.f16x2 %r2709,%r2709;
}
$L__BB24_119:
	{mul.f16x2 %r1684,%r2710,%r2631;
}
	{fma.rn.f16x2 %r2710,%r2709,%r2635,%r1684;
}
$L__BB24_120:
	shl.b32 	%r1776, %r329, 3;
	and.b32  	%r1777, %r1776, 56;
	xor.b32  	%r1778, %r1777, %r23;
	shl.b32 	%r1779, %r329, 6;
	add.s32 	%r1780, %r1778, %r1779;
	shl.b32 	%r1786, %r1780, 1;
	add.s32 	%r1787, %r809, %r1786;
	mov.u32 	%r1788, 1;
	mov.u32 	%r1789, 2;
	st.shared.v4.u32 	[%r1787], {%r2704, %r2706, %r2708, %r2710};
	add.s32 	%r1799, %r632, 24576;
	cvt.s64.s32 	%rd99, %r1799;
	add.s64 	%rd104, %rd23, %rd99;
	shl.b64 	%rd105, %rd104, 1;
	add.s64 	%rd91, %rd9, %rd105;
	ld.global.cs.v4.b32 {%r1691,%r1692,%r1693,%r1694}, [%rd91];
	add.s64 	%rd92, %rd91, 256;
	ld.global.cs.v4.b32 {%r1695,%r1696,%r1697,%r1698}, [%rd92];
	add.s64 	%rd93, %rd91, 512;
	ld.global.cs.v4.b32 {%r1699,%r1700,%r1701,%r1702}, [%rd93];
	add.s64 	%rd94, %rd91, 768;
	ld.global.cs.v4.b32 {%r1703,%r1704,%r1705,%r1706}, [%rd94];
	add.s32 	%r1801, %r632, 28672;
	cvt.s64.s32 	%rd106, %r1801;
	add.s64 	%rd107, %rd23, %rd106;
	shl.b64 	%rd108, %rd107, 1;
	add.s64 	%rd95, %rd9, %rd108;
	ld.global.cs.v4.b32 {%r1707,%r1708,%r1709,%r1710}, [%rd95];
	add.s64 	%rd96, %rd95, 256;
	ld.global.cs.v4.b32 {%r1711,%r1712,%r1713,%r1714}, [%rd96];
	add.s64 	%rd97, %rd95, 512;
	ld.global.cs.v4.b32 {%r1715,%r1716,%r1717,%r1718}, [%rd97];
	add.s64 	%rd98, %rd95, 768;
	ld.global.cs.v4.b32 {%r1719,%r1720,%r1721,%r1722}, [%rd98];
	mov.f32 	%f183, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f183;
  mov.b32 %r1723, {low,low};}
	{ add.bf16x2 %r1724,%r1691,%r1695; }
	{ add.bf16x2 %r1727,%r1699,%r1703; }
	{ add.bf16x2 %r1730,%r1724,%r1727; }
	{fma.rn.bf16x2 %r1733,%r1730,%r1730,%r1723;
}
	{ add.bf16x2 %r1737,%r1692,%r1696; }
	{ add.bf16x2 %r1740,%r1700,%r1704; }
	{ add.bf16x2 %r1743,%r1737,%r1740; }
	{fma.rn.bf16x2 %r1746,%r1743,%r1743,%r1733;
}
	{ add.bf16x2 %r1750,%r1693,%r1697; }
	{ add.bf16x2 %r1753,%r1701,%r1705; }
	{ add.bf16x2 %r1756,%r1750,%r1753; }
	{fma.rn.bf16x2 %r1759,%r1756,%r1756,%r1746;
}
	{ add.bf16x2 %r1763,%r1694,%r1698; }
	{ add.bf16x2 %r1766,%r1702,%r1706; }
	{ add.bf16x2 %r1769,%r1763,%r1766; }
	{fma.rn.bf16x2 %r1772,%r1769,%r1769,%r1759;
}
	mov.b32 	{%rs67, %rs68}, %r1772;
	{ cvt.f32.bf16 %f184, %rs67;}
	{ cvt.f32.bf16 %f185, %rs68;}
	add.f32 	%f186, %f184, %f185;
	mov.b32 	%r1802, %f186;
	mov.u32 	%r1803, 4127;
	mov.u32 	%r1804, -1;
	shfl.sync.bfly.b32 	%r1805|%p117, %r1802, %r1788, %r1803, %r1804;
	mov.b32 	%f187, %r1805;
	add.f32 	%f188, %f186, %f187;
	mov.b32 	%r1806, %f188;
	shfl.sync.bfly.b32 	%r1807|%p118, %r1806, %r1789, %r1803, %r1804;
	mov.b32 	%f189, %r1807;
	add.f32 	%f190, %f188, %f189;
	mov.b32 	%r1808, %f190;
	mov.u32 	%r1809, 4;
	shfl.sync.bfly.b32 	%r1810|%p119, %r1808, %r1809, %r1803, %r1804;
	mov.b32 	%f191, %r1810;
	add.f32 	%f192, %f190, %f191;
	mov.b32 	%r1811, %f192;
	mov.u32 	%r1812, 8;
	shfl.sync.bfly.b32 	%r1813|%p120, %r1811, %r1812, %r1803, %r1804;
	mov.b32 	%f193, %r1813;
	add.f32 	%f7, %f192, %f193;
	add.s32 	%r399, %r5, 48;
	@%p34 bra 	$L__BB24_122;
	fma.rn.f32 	%f195, %f7, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f194, %f195;
	{  cvt.rn.f16.f32 %rs69, %f194;}
	add.s32 	%r1814, %r634, %r399;
	shr.s32 	%r1815, %r1814, 31;
	shr.u32 	%r1816, %r1815, 26;
	add.s32 	%r1817, %r1814, %r1816;
	and.b32  	%r1818, %r1817, 2147483584;
	sub.s32 	%r1819, %r1814, %r1818;
	shl.b32 	%r1820, %r1819, 1;
	shl.b32 	%r1821, %r3, 7;
	mov.u32 	%r1822, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r1823, %r1822, %r1821;
	add.s32 	%r1824, %r1823, %r1820;
	st.shared.u16 	[%r1824], %rs69;
$L__BB24_122:
	ld.global.v4.u32 	{%r1826, %r1827, %r1828, %r1829}, [%rd42];
	@%p38 bra 	$L__BB24_124;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd4+6080];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4+6144];
$L__BB24_124:
	{ mul.bf16x2 %r1838,%r1730,%r1826; }
	mov.b32 	{%rs70, %rs71}, %r1838;
	{ cvt.f32.bf16 %f196, %rs70;}
	{ cvt.f32.bf16 %f197, %rs71;}
	{ cvt.rn.f16x2.f32 %r2720, %f197, %f196; }
	mov.u32 	%r1842, 4127;
	mov.u32 	%r1843, 4;
	mov.u32 	%r1844, -1;
	shfl.sync.bfly.b32 	%r2719|%p26, %r2720, %r1843, %r1842, %r1844;
	@%p38 bra 	$L__BB24_128;
	setp.gt.s32 	%p124, %r4, 3;
	@%p124 bra 	$L__BB24_127;
	{neg.f16x2 %r2719,%r2719;
}
$L__BB24_127:
	{mul.f16x2 %r1847,%r2720,%r2634;
}
	{fma.rn.f16x2 %r2720,%r2719,%r2638,%r1847;
}
$L__BB24_128:
	{ mul.bf16x2 %r1854,%r1743,%r1827; }
	mov.b32 	{%rs72, %rs73}, %r1854;
	{ cvt.f32.bf16 %f200, %rs72;}
	{ cvt.f32.bf16 %f201, %rs73;}
	{ cvt.rn.f16x2.f32 %r2722, %f201, %f200; }
	shfl.sync.bfly.b32 	%r2721|%p27, %r2722, %r1843, %r1842, %r1844;
	@%p38 bra 	$L__BB24_132;
	setp.gt.s32 	%p126, %r4, 3;
	@%p126 bra 	$L__BB24_131;
	{neg.f16x2 %r2721,%r2721;
}
$L__BB24_131:
	{mul.f16x2 %r1863,%r2722,%r2633;
}
	{fma.rn.f16x2 %r2722,%r2721,%r2637,%r1863;
}
$L__BB24_132:
	{ mul.bf16x2 %r1870,%r1756,%r1828; }
	mov.b32 	{%rs74, %rs75}, %r1870;
	{ cvt.f32.bf16 %f204, %rs74;}
	{ cvt.f32.bf16 %f205, %rs75;}
	{ cvt.rn.f16x2.f32 %r2724, %f205, %f204; }
	mov.u32 	%r1874, 4127;
	mov.u32 	%r1875, 4;
	mov.u32 	%r1876, -1;
	shfl.sync.bfly.b32 	%r2723|%p28, %r2724, %r1875, %r1874, %r1876;
	@%p38 bra 	$L__BB24_136;
	setp.gt.s32 	%p128, %r4, 3;
	@%p128 bra 	$L__BB24_135;
	{neg.f16x2 %r2723,%r2723;
}
$L__BB24_135:
	{mul.f16x2 %r1879,%r2724,%r2632;
}
	{fma.rn.f16x2 %r2724,%r2723,%r2636,%r1879;
}
$L__BB24_136:
	{ mul.bf16x2 %r1886,%r1769,%r1829; }
	mov.b32 	{%rs76, %rs77}, %r1886;
	{ cvt.f32.bf16 %f208, %rs76;}
	{ cvt.f32.bf16 %f209, %rs77;}
	{ cvt.rn.f16x2.f32 %r2726, %f209, %f208; }
	shfl.sync.bfly.b32 	%r2725|%p29, %r2726, %r1875, %r1874, %r1876;
	@%p38 bra 	$L__BB24_140;
	setp.gt.s32 	%p130, %r4, 3;
	@%p130 bra 	$L__BB24_139;
	{neg.f16x2 %r2725,%r2725;
}
$L__BB24_139:
	{mul.f16x2 %r1895,%r2726,%r2631;
}
	{fma.rn.f16x2 %r2726,%r2725,%r2635,%r1895;
}
$L__BB24_140:
	shl.b32 	%r1955, %r399, 3;
	and.b32  	%r1956, %r1955, 56;
	xor.b32  	%r1957, %r1956, %r23;
	shl.b32 	%r1958, %r399, 6;
	add.s32 	%r1959, %r1957, %r1958;
	shl.b32 	%r1965, %r1959, 1;
	add.s32 	%r1966, %r809, %r1965;
	mov.u32 	%r1967, 1;
	mov.u32 	%r1968, 2;
	st.shared.v4.u32 	[%r1966], {%r2720, %r2722, %r2724, %r2726};
	mov.f32 	%f212, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f212;
  mov.b32 %r1902, {low,low};}
	{ add.bf16x2 %r1903,%r1707,%r1711; }
	{ add.bf16x2 %r1906,%r1715,%r1719; }
	{ add.bf16x2 %r1909,%r1903,%r1906; }
	{fma.rn.bf16x2 %r1912,%r1909,%r1909,%r1902;
}
	{ add.bf16x2 %r1916,%r1708,%r1712; }
	{ add.bf16x2 %r1919,%r1716,%r1720; }
	{ add.bf16x2 %r1922,%r1916,%r1919; }
	{fma.rn.bf16x2 %r1925,%r1922,%r1922,%r1912;
}
	{ add.bf16x2 %r1929,%r1709,%r1713; }
	{ add.bf16x2 %r1932,%r1717,%r1721; }
	{ add.bf16x2 %r1935,%r1929,%r1932; }
	{fma.rn.bf16x2 %r1938,%r1935,%r1935,%r1925;
}
	{ add.bf16x2 %r1942,%r1710,%r1714; }
	{ add.bf16x2 %r1945,%r1718,%r1722; }
	{ add.bf16x2 %r1948,%r1942,%r1945; }
	{fma.rn.bf16x2 %r1951,%r1948,%r1948,%r1938;
}
	mov.b32 	{%rs78, %rs79}, %r1951;
	{ cvt.f32.bf16 %f213, %rs78;}
	{ cvt.f32.bf16 %f214, %rs79;}
	add.f32 	%f215, %f213, %f214;
	mov.b32 	%r1969, %f215;
	mov.u32 	%r1970, 4127;
	mov.u32 	%r1971, -1;
	shfl.sync.bfly.b32 	%r1972|%p131, %r1969, %r1967, %r1970, %r1971;
	mov.b32 	%f216, %r1972;
	add.f32 	%f217, %f215, %f216;
	mov.b32 	%r1973, %f217;
	shfl.sync.bfly.b32 	%r1974|%p132, %r1973, %r1968, %r1970, %r1971;
	mov.b32 	%f218, %r1974;
	add.f32 	%f219, %f217, %f218;
	mov.b32 	%r1975, %f219;
	mov.u32 	%r1976, 4;
	shfl.sync.bfly.b32 	%r1977|%p133, %r1975, %r1976, %r1970, %r1971;
	mov.b32 	%f220, %r1977;
	add.f32 	%f221, %f219, %f220;
	mov.b32 	%r1978, %f221;
	mov.u32 	%r1979, 8;
	shfl.sync.bfly.b32 	%r1980|%p134, %r1978, %r1979, %r1970, %r1971;
	mov.b32 	%f222, %r1980;
	add.f32 	%f8, %f221, %f222;
	add.s32 	%r452, %r5, 56;
	@%p34 bra 	$L__BB24_142;
	fma.rn.f32 	%f224, %f8, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f223, %f224;
	{  cvt.rn.f16.f32 %rs80, %f223;}
	add.s32 	%r1988, %r634, %r452;
	shr.s32 	%r1989, %r1988, 31;
	shr.u32 	%r1990, %r1989, 26;
	add.s32 	%r1991, %r1988, %r1990;
	and.b32  	%r1992, %r1991, 2147483584;
	sub.s32 	%r1993, %r1988, %r1992;
	shl.b32 	%r1994, %r1993, 1;
	shl.b32 	%r1995, %r3, 7;
	mov.u32 	%r1996, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r1997, %r1996, %r1995;
	add.s32 	%r1998, %r1997, %r1994;
	st.shared.u16 	[%r1998], %rs80;
$L__BB24_142:
	ld.global.v4.u32 	{%r2000, %r2001, %r2002, %r2003}, [%rd42];
	@%p38 bra 	$L__BB24_144;
	ld.global.v4.u32 	{%r2634, %r2633, %r2632, %r2631}, [%rd4+7104];
	ld.global.v4.u32 	{%r2638, %r2637, %r2636, %r2635}, [%rd4+7168];
$L__BB24_144:
	{ mul.bf16x2 %r2012,%r1909,%r2000; }
	mov.b32 	{%rs81, %rs82}, %r2012;
	{ cvt.f32.bf16 %f225, %rs81;}
	{ cvt.f32.bf16 %f226, %rs82;}
	{ cvt.rn.f16x2.f32 %r2736, %f226, %f225; }
	mov.u32 	%r2016, 4127;
	mov.u32 	%r2017, 4;
	mov.u32 	%r2018, -1;
	shfl.sync.bfly.b32 	%r2735|%p30, %r2736, %r2017, %r2016, %r2018;
	@%p38 bra 	$L__BB24_148;
	setp.gt.s32 	%p138, %r4, 3;
	@%p138 bra 	$L__BB24_147;
	{neg.f16x2 %r2735,%r2735;
}
$L__BB24_147:
	{mul.f16x2 %r2021,%r2736,%r2634;
}
	{fma.rn.f16x2 %r2736,%r2735,%r2638,%r2021;
}
$L__BB24_148:
	{ mul.bf16x2 %r2028,%r1922,%r2001; }
	mov.b32 	{%rs83, %rs84}, %r2028;
	{ cvt.f32.bf16 %f229, %rs83;}
	{ cvt.f32.bf16 %f230, %rs84;}
	{ cvt.rn.f16x2.f32 %r2738, %f230, %f229; }
	shfl.sync.bfly.b32 	%r2737|%p31, %r2738, %r2017, %r2016, %r2018;
	@%p38 bra 	$L__BB24_152;
	setp.gt.s32 	%p140, %r4, 3;
	@%p140 bra 	$L__BB24_151;
	{neg.f16x2 %r2737,%r2737;
}
$L__BB24_151:
	{mul.f16x2 %r2037,%r2738,%r2633;
}
	{fma.rn.f16x2 %r2738,%r2737,%r2637,%r2037;
}
$L__BB24_152:
	{ mul.bf16x2 %r2044,%r1935,%r2002; }
	mov.b32 	{%rs85, %rs86}, %r2044;
	{ cvt.f32.bf16 %f233, %rs85;}
	{ cvt.f32.bf16 %f234, %rs86;}
	{ cvt.rn.f16x2.f32 %r2740, %f234, %f233; }
	mov.u32 	%r2048, 4127;
	mov.u32 	%r2049, 4;
	mov.u32 	%r2050, -1;
	shfl.sync.bfly.b32 	%r2739|%p32, %r2740, %r2049, %r2048, %r2050;
	@%p38 bra 	$L__BB24_156;
	setp.gt.s32 	%p142, %r4, 3;
	@%p142 bra 	$L__BB24_155;
	{neg.f16x2 %r2739,%r2739;
}
$L__BB24_155:
	{mul.f16x2 %r2053,%r2740,%r2632;
}
	{fma.rn.f16x2 %r2740,%r2739,%r2636,%r2053;
}
$L__BB24_156:
	{ mul.bf16x2 %r2060,%r1948,%r2003; }
	mov.b32 	{%rs87, %rs88}, %r2060;
	{ cvt.f32.bf16 %f237, %rs87;}
	{ cvt.f32.bf16 %f238, %rs88;}
	{ cvt.rn.f16x2.f32 %r2742, %f238, %f237; }
	shfl.sync.bfly.b32 	%r2741|%p33, %r2742, %r2049, %r2048, %r2050;
	@%p38 bra 	$L__BB24_160;
	setp.gt.s32 	%p144, %r4, 3;
	@%p144 bra 	$L__BB24_159;
	{neg.f16x2 %r2741,%r2741;
}
$L__BB24_159:
	{mul.f16x2 %r2069,%r2742,%r2631;
}
	{fma.rn.f16x2 %r2742,%r2741,%r2635,%r2069;
}
$L__BB24_160:
	shl.b32 	%r2420, %r452, 3;
	and.b32  	%r2421, %r2420, 56;
	xor.b32  	%r2422, %r2421, %r23;
	shl.b32 	%r2423, %r452, 6;
	add.s32 	%r2424, %r2422, %r2423;
	shl.b32 	%r2430, %r2424, 1;
	add.s32 	%r2431, %r809, %r2430;
	mov.u32 	%r2112, 0;
	st.shared.v4.u32 	[%r2431], {%r2736, %r2738, %r2740, %r2742};
	shr.u32 	%r2434, %r612, 27;
	add.s32 	%r2435, %r611, %r2434;
	and.b32  	%r2436, %r2435, -32;
	sub.s32 	%r2437, %r611, %r2436;
	griddepcontrol.wait;
	bar.sync 	0;
	fence.proxy.async.shared::cta;
	wgmma.fence.sync.aligned;
	cvta.to.global.u64 	%rd123, %rd8;
	shl.b32 	%r2438, %r2, 10;
	add.s32 	%r2439, %r2438, %r1;
	mul.wide.s32 	%rd124, %r2439, 16;
	add.s64 	%rd125, %rd123, %rd124;
	ld.global.v4.u32 	{%r2440, %r2441, %r2442, %r2443}, [%rd125];
	shr.u32 	%r2444, %r807, 4;
	mov.u32 	%r2445, 4;
	and.b32  	%r2446, %r2444, 16320;
	cvt.u64.u32 	%rd126, %r2446;
	or.b64  	%rd115, %rd126, 4611686293305360384;
	mov.u32 	%r2113, %r2112;
	mov.u32 	%r2114, %r2112;
	mov.u32 	%r2115, %r2112;
	mov.u32 	%r2116, %r2112;
	mov.u32 	%r2117, %r2112;
	mov.u32 	%r2118, %r2112;
	mov.u32 	%r2119, %r2112;
	mov.u32 	%r2120, %r2112;
	mov.u32 	%r2121, %r2112;
	mov.u32 	%r2122, %r2112;
	mov.u32 	%r2123, %r2112;
	mov.u32 	%r2124, %r2112;
	mov.u32 	%r2125, %r2112;
	mov.u32 	%r2126, %r2112;
	mov.u32 	%r2127, %r2112;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2440,%r2441,%r2442,%r2443}, %rd115, 1,1,1,0;
	ld.global.v4.u32 	{%r2447, %r2448, %r2449, %r2450}, [%rd125+2048];
	add.s32 	%r2451, %r807, 32;
	shr.u32 	%r2452, %r2451, 4;
	and.b32  	%r2453, %r2452, 16382;
	cvt.u64.u32 	%rd127, %r2453;
	or.b64  	%rd116, %rd127, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2447,%r2448,%r2449,%r2450}, %rd116, 1,1,1,0;
	ld.global.v4.u32 	{%r2454, %r2455, %r2456, %r2457}, [%rd125+4096];
	add.s32 	%r2458, %r807, 64;
	shr.u32 	%r2459, %r2458, 4;
	and.b32  	%r2460, %r2459, 16380;
	cvt.u64.u32 	%rd128, %r2460;
	or.b64  	%rd117, %rd128, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2454,%r2455,%r2456,%r2457}, %rd117, 1,1,1,0;
	ld.global.v4.u32 	{%r2461, %r2462, %r2463, %r2464}, [%rd125+6144];
	add.s32 	%r2465, %r807, 96;
	shr.u32 	%r2466, %r2465, 4;
	and.b32  	%r2467, %r2466, 16382;
	cvt.u64.u32 	%rd129, %r2467;
	or.b64  	%rd118, %rd129, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2461,%r2462,%r2463,%r2464}, %rd118, 1,1,1,0;
	ld.global.v4.u32 	{%r2468, %r2469, %r2470, %r2471}, [%rd125+8192];
	add.s32 	%r2472, %r807, 8192;
	shr.u32 	%r2473, %r2472, 4;
	and.b32  	%r2474, %r2473, 16320;
	cvt.u64.u32 	%rd130, %r2474;
	or.b64  	%rd119, %rd130, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2468,%r2469,%r2470,%r2471}, %rd119, 1,1,1,0;
	ld.global.v4.u32 	{%r2475, %r2476, %r2477, %r2478}, [%rd125+10240];
	add.s32 	%r2479, %r807, 8224;
	shr.u32 	%r2480, %r2479, 4;
	and.b32  	%r2481, %r2480, 16382;
	cvt.u64.u32 	%rd131, %r2481;
	or.b64  	%rd120, %rd131, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2475,%r2476,%r2477,%r2478}, %rd120, 1,1,1,0;
	ld.global.v4.u32 	{%r2482, %r2483, %r2484, %r2485}, [%rd125+12288];
	add.s32 	%r2486, %r807, 8256;
	shr.u32 	%r2487, %r2486, 4;
	and.b32  	%r2488, %r2487, 16380;
	cvt.u64.u32 	%rd132, %r2488;
	or.b64  	%rd121, %rd132, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2482,%r2483,%r2484,%r2485}, %rd121, 1,1,1,0;
	ld.global.v4.u32 	{%r2489, %r2490, %r2491, %r2492}, [%rd125+14336];
	add.s32 	%r2493, %r807, 8288;
	shr.u32 	%r2494, %r2493, 4;
	and.b32  	%r2495, %r2494, 16382;
	cvt.u64.u32 	%rd133, %r2495;
	or.b64  	%rd122, %rd133, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r2112,%r2113,%r2114,%r2115,%r2116,%r2117,%r2118,%r2119,%r2120,%r2121,%r2122,%r2123,%r2124,%r2125,%r2126,%r2127}, {%r2489,%r2490,%r2491,%r2492}, %rd122, 1,1,1,0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	shl.b32 	%r2496, %r2437, 1;
	add.s32 	%r2504, %r634, %r2496;
	shl.b32 	%r2505, %r3, 7;
	mov.u32 	%r2506, _ZZ12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiE7factors;
	add.s32 	%r2507, %r2506, %r2505;
	shl.b32 	%r2508, %r2437, 2;
	add.s32 	%r517, %r2507, %r2508;
	shr.u32 	%r2510, %r626, 27;
	add.s32 	%r2511, %r1, %r2510;
	shr.s32 	%r2512, %r2511, 5;
	shl.b32 	%r2513, %r2512, 1;
	shl.b32 	%r2514, %r2, 3;
	add.s32 	%r518, %r2514, %r2513;
	setp.ge.s32 	%p145, %r2504, %r525;
	cvt.s64.s32 	%rd7, %r2504;
	mov.f32 	%f248, 0f00000000;
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2364, {low,low};}
	{max.f16x2 %r2365,%r2112,%r2364;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2368, {low,low};}
	{max.f16x2 %r2369,%r2114,%r2368;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2372, {low,low};}
	{max.f16x2 %r2373,%r2116,%r2372;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2376, {low,low};}
	{max.f16x2 %r2377,%r2118,%r2376;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2380, {low,low};}
	{max.f16x2 %r2381,%r2120,%r2380;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2384, {low,low};}
	{max.f16x2 %r2385,%r2122,%r2384;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2388, {low,low};}
	{max.f16x2 %r2389,%r2124,%r2388;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2392, {low,low};}
	{max.f16x2 %r2393,%r2126,%r2392;
}
	and.b32  	%r519, %r2437, 16;
	mov.u32 	%r2515, 16;
	setp.eq.s32 	%p146, %r519, 0;
	selp.b32 	%r2516, %r2381, %r2365, %p146;
	selp.b32 	%r2397, %r2365, %r2381, %p146;
	mov.u32 	%r2517, 31;
	mov.u32 	%r2518, -1;
	shfl.sync.bfly.b32 	%r2398|%p147, %r2516, %r2515, %r2517, %r2518;
	{add.f16x2 %r2396,%r2397,%r2398;
}
	selp.b32 	%r2519, %r2385, %r2369, %p146;
	selp.b32 	%r2400, %r2369, %r2385, %p146;
	shfl.sync.bfly.b32 	%r2401|%p148, %r2519, %r2515, %r2517, %r2518;
	{add.f16x2 %r2399,%r2400,%r2401;
}
	selp.b32 	%r2520, %r2389, %r2373, %p146;
	selp.b32 	%r2403, %r2373, %r2389, %p146;
	shfl.sync.bfly.b32 	%r2404|%p149, %r2520, %r2515, %r2517, %r2518;
	{add.f16x2 %r2402,%r2403,%r2404;
}
	selp.b32 	%r2521, %r2393, %r2377, %p146;
	selp.b32 	%r2406, %r2377, %r2393, %p146;
	shfl.sync.bfly.b32 	%r2407|%p150, %r2521, %r2515, %r2517, %r2518;
	{add.f16x2 %r2405,%r2406,%r2407;
}
	and.b32  	%r520, %r2437, 8;
	mov.u32 	%r2522, 8;
	setp.eq.s32 	%p151, %r520, 0;
	selp.b32 	%r2523, %r2402, %r2396, %p151;
	selp.b32 	%r2409, %r2396, %r2402, %p151;
	shfl.sync.bfly.b32 	%r2410|%p152, %r2523, %r2522, %r2517, %r2518;
	{add.f16x2 %r2408,%r2409,%r2410;
}
	selp.b32 	%r2524, %r2405, %r2399, %p151;
	selp.b32 	%r2412, %r2399, %r2405, %p151;
	shfl.sync.bfly.b32 	%r2413|%p153, %r2524, %r2522, %r2517, %r2518;
	{add.f16x2 %r2411,%r2412,%r2413;
}
	and.b32  	%r521, %r2437, 4;
	setp.eq.s32 	%p154, %r521, 0;
	selp.b32 	%r2525, %r2411, %r2408, %p154;
	selp.b32 	%r2415, %r2408, %r2411, %p154;
	shfl.sync.bfly.b32 	%r2416|%p155, %r2525, %r2445, %r2517, %r2518;
	{add.f16x2 %r2414,%r2415,%r2416;
}
	ld.shared.u32 	%r2419, [%r517];
	{mul.f16x2 %r2417,%r2414,%r2419;
}
	@%p145 bra 	$L__BB24_162;
	ld.param.u32 	%r2614, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_7];
	cvt.s64.s32 	%rd149, %r2614;
	ld.param.u64 	%rd147, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_4];
	cvta.to.global.u64 	%rd146, %rd147;
	and.b32  	%r2526, %r2417, 65535;
	add.s32 	%r2527, %r2526, 1;
	shr.u32 	%r2528, %r2527, 1;
	shr.u32 	%r2529, %r2417, 1;
	and.b32  	%r2530, %r2529, 2147450880;
	add.s32 	%r2531, %r2530, 32768;
	and.b32  	%r2532, %r2531, -65536;
	or.b32  	%r2533, %r2532, %r2528;
	cvt.s64.s32 	%rd134, %r518;
	mul.lo.s64 	%rd135, %rd134, %rd149;
	add.s64 	%rd136, %rd135, %rd7;
	shl.b64 	%rd137, %rd136, 1;
	add.s64 	%rd138, %rd146, %rd137;
	st.global.u32 	[%rd138], %r2533;
$L__BB24_162:
	ld.param.u32 	%r2612, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_7];
	cvt.u32.u64 	%r2590, %rd7;
	setp.ge.s32 	%p157, %r2590, %r2612;
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2534, {low,low};}
	{max.f16x2 %r2535,%r2113,%r2534;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2538, {low,low};}
	{max.f16x2 %r2539,%r2115,%r2538;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2542, {low,low};}
	{max.f16x2 %r2543,%r2117,%r2542;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2546, {low,low};}
	{max.f16x2 %r2547,%r2119,%r2546;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2550, {low,low};}
	{max.f16x2 %r2551,%r2121,%r2550;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2554, {low,low};}
	{max.f16x2 %r2555,%r2123,%r2554;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2558, {low,low};}
	{max.f16x2 %r2559,%r2125,%r2558;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2562, {low,low};}
	{max.f16x2 %r2563,%r2127,%r2562;
}
	selp.b32 	%r2591, %r2551, %r2535, %p146;
	selp.b32 	%r2567, %r2535, %r2551, %p146;
	shfl.sync.bfly.b32 	%r2568|%p159, %r2591, %r2515, %r2517, %r2518;
	{add.f16x2 %r2566,%r2567,%r2568;
}
	selp.b32 	%r2595, %r2555, %r2539, %p146;
	selp.b32 	%r2570, %r2539, %r2555, %p146;
	shfl.sync.bfly.b32 	%r2571|%p160, %r2595, %r2515, %r2517, %r2518;
	{add.f16x2 %r2569,%r2570,%r2571;
}
	selp.b32 	%r2596, %r2559, %r2543, %p146;
	selp.b32 	%r2573, %r2543, %r2559, %p146;
	shfl.sync.bfly.b32 	%r2574|%p161, %r2596, %r2515, %r2517, %r2518;
	{add.f16x2 %r2572,%r2573,%r2574;
}
	selp.b32 	%r2597, %r2563, %r2547, %p146;
	selp.b32 	%r2576, %r2547, %r2563, %p146;
	shfl.sync.bfly.b32 	%r2577|%p162, %r2597, %r2515, %r2517, %r2518;
	{add.f16x2 %r2575,%r2576,%r2577;
}
	selp.b32 	%r2598, %r2572, %r2566, %p151;
	selp.b32 	%r2579, %r2566, %r2572, %p151;
	shfl.sync.bfly.b32 	%r2580|%p164, %r2598, %r2522, %r2517, %r2518;
	{add.f16x2 %r2578,%r2579,%r2580;
}
	selp.b32 	%r2600, %r2575, %r2569, %p151;
	selp.b32 	%r2582, %r2569, %r2575, %p151;
	shfl.sync.bfly.b32 	%r2583|%p165, %r2600, %r2522, %r2517, %r2518;
	{add.f16x2 %r2581,%r2582,%r2583;
}
	selp.b32 	%r2601, %r2581, %r2578, %p154;
	selp.b32 	%r2585, %r2578, %r2581, %p154;
	shfl.sync.bfly.b32 	%r2586|%p166, %r2601, %r2445, %r2517, %r2518;
	{add.f16x2 %r2584,%r2585,%r2586;
}
	ld.shared.u32 	%r2589, [%r517];
	{mul.f16x2 %r2587,%r2584,%r2589;
}
	@%p157 bra 	$L__BB24_164;
	ld.param.u32 	%r2613, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_7];
	cvt.s64.s32 	%rd148, %r2613;
	ld.param.u64 	%rd145, [_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii_param_4];
	cvta.to.global.u64 	%rd144, %rd145;
	and.b32  	%r2603, %r2587, 65535;
	add.s32 	%r2604, %r2603, 1;
	shr.u32 	%r2605, %r2604, 1;
	shr.u32 	%r2606, %r2587, 1;
	and.b32  	%r2607, %r2606, 2147450880;
	add.s32 	%r2608, %r2607, 32768;
	and.b32  	%r2609, %r2608, -65536;
	or.b32  	%r2610, %r2609, %r2605;
	add.s32 	%r2611, %r518, 1;
	cvt.s64.s32 	%rd139, %r2611;
	mul.lo.s64 	%rd140, %rd139, %rd148;
	add.s64 	%rd141, %rd140, %rd7;
	shl.b64 	%rd142, %rd141, 1;
	add.s64 	%rd143, %rd144, %rd142;
	st.global.u32 	[%rd143], %r2610;
$L__BB24_164:
	ret;
}
.visible .entry _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt(
	.param .u64 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_0,
	.param .u64 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_1,
	.param .u64 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_2,
	.param .u64 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_3,
	.param .u64 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_4,
	.param .u32 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_5,
	.param .u32 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_6,
	.param .u32 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_7,
	.param .u64 _Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_8
)
.maxntid 256, 1, 1
.minnctapersm 4
{
	.reg .pred 	%p<167>;
	.reg .b16 	%rs<89>;
	.reg .f32 	%f<269>;
	.reg .b32 	%r<2541>;
	.reg .b64 	%rd<159>;
	.shared .align 16 .b8 _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors[256];
	ld.param.u64 	%rd10, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_0];
	ld.param.u64 	%rd11, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_1];
	ld.param.u64 	%rd12, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_3];
	ld.param.u32 	%r454, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_5];
	ld.param.u32 	%r456, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_7];
	ld.param.u64 	%rd14, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_8];
	mov.u32 	%r558, %tid.x;
	shr.s32 	%r559, %r558, 31;
	shr.u32 	%r560, %r559, 27;
	add.s32 	%r561, %r558, %r560;
	and.b32  	%r562, %r561, -32;
	sub.s32 	%r1, %r558, %r562;
	shr.u32 	%r563, %r559, 25;
	add.s32 	%r564, %r558, %r563;
	and.b32  	%r565, %r564, -128;
	sub.s32 	%r2, %r558, %r565;
	mov.u32 	%r566, %ctaid.x;
	shl.b32 	%r567, %r566, 7;
	shr.s32 	%r3, %r564, 7;
	shr.u32 	%r568, %r559, 28;
	add.s32 	%r569, %r558, %r568;
	and.b32  	%r570, %r569, -16;
	sub.s32 	%r4, %r558, %r570;
	shl.b32 	%r571, %r4, 3;
	mov.u32 	%r572, %ctaid.y;
	mul.wide.s32 	%rd27, %r572, %r454;
	shl.b64 	%rd28, %rd27, 7;
	shr.s32 	%r573, %r2, 31;
	shr.u32 	%r574, %r573, 28;
	add.s32 	%r575, %r2, %r574;
	shr.s32 	%r5, %r575, 4;
	shl.b32 	%r576, %r3, 6;
	add.s32 	%r577, %r576, %r567;
	add.s32 	%r6, %r577, %r5;
	cvt.s64.s32 	%rd1, %r571;
	shl.b32 	%r578, %r6, 9;
	cvt.s64.s32 	%rd29, %r578;
	add.s64 	%rd30, %rd29, %rd1;
	add.s64 	%rd31, %rd30, %rd28;
	shl.b64 	%rd32, %rd31, 1;
	add.s64 	%rd15, %rd11, %rd32;
	ld.global.cs.v4.b32 {%r457,%r458,%r459,%r460}, [%rd15];
	add.s64 	%rd16, %rd15, 256;
	ld.global.cs.v4.b32 {%r461,%r462,%r463,%r464}, [%rd16];
	add.s64 	%rd17, %rd15, 512;
	ld.global.cs.v4.b32 {%r465,%r466,%r467,%r468}, [%rd17];
	add.s64 	%rd18, %rd15, 768;
	ld.global.cs.v4.b32 {%r469,%r470,%r471,%r472}, [%rd18];
	add.s32 	%r579, %r578, 4096;
	cvt.s64.s32 	%rd33, %r579;
	add.s64 	%rd34, %rd33, %rd1;
	add.s64 	%rd35, %rd34, %rd28;
	shl.b64 	%rd36, %rd35, 1;
	add.s64 	%rd19, %rd11, %rd36;
	ld.global.cs.v4.b32 {%r473,%r474,%r475,%r476}, [%rd19];
	add.s64 	%rd20, %rd19, 256;
	ld.global.cs.v4.b32 {%r477,%r478,%r479,%r480}, [%rd20];
	add.s64 	%rd21, %rd19, 512;
	ld.global.cs.v4.b32 {%r481,%r482,%r483,%r484}, [%rd21];
	add.s64 	%rd22, %rd19, 768;
	ld.global.cs.v4.b32 {%r485,%r486,%r487,%r488}, [%rd22];
	add.s32 	%r580, %r578, 8192;
	cvt.s64.s32 	%rd37, %r580;
	add.s64 	%rd38, %rd37, %rd1;
	add.s64 	%rd39, %rd38, %rd28;
	shl.b64 	%rd40, %rd39, 1;
	add.s64 	%rd23, %rd11, %rd40;
	ld.global.cs.v4.b32 {%r489,%r490,%r491,%r492}, [%rd23];
	add.s64 	%rd24, %rd23, 256;
	ld.global.cs.v4.b32 {%r493,%r494,%r495,%r496}, [%rd24];
	add.s64 	%rd25, %rd23, 512;
	ld.global.cs.v4.b32 {%r497,%r498,%r499,%r500}, [%rd25];
	add.s64 	%rd26, %rd23, 768;
	ld.global.cs.v4.b32 {%r501,%r502,%r503,%r504}, [%rd26];
	mov.f32 	%f9, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f9;
  mov.b32 %r505, {low,low};}
	{ add.bf16x2 %r506,%r457,%r461; }
	{ add.bf16x2 %r509,%r465,%r469; }
	{ add.bf16x2 %r512,%r506,%r509; }
	{fma.rn.bf16x2 %r515,%r512,%r512,%r505;
}
	{ add.bf16x2 %r519,%r458,%r462; }
	{ add.bf16x2 %r522,%r466,%r470; }
	{ add.bf16x2 %r525,%r519,%r522; }
	{fma.rn.bf16x2 %r528,%r525,%r525,%r515;
}
	{ add.bf16x2 %r532,%r459,%r463; }
	{ add.bf16x2 %r535,%r467,%r471; }
	{ add.bf16x2 %r538,%r532,%r535; }
	{fma.rn.bf16x2 %r541,%r538,%r538,%r528;
}
	{ add.bf16x2 %r545,%r460,%r464; }
	{ add.bf16x2 %r548,%r468,%r472; }
	{ add.bf16x2 %r551,%r545,%r548; }
	{fma.rn.bf16x2 %r554,%r551,%r551,%r541;
}
	mov.b32 	{%rs1, %rs2}, %r554;
	{ cvt.f32.bf16 %f10, %rs1;}
	mov.u32 	%r581, 1;
	{ cvt.f32.bf16 %f11, %rs2;}
	add.f32 	%f12, %f10, %f11;
	mov.b32 	%r582, %f12;
	mov.u32 	%r583, 4127;
	mov.u32 	%r584, -1;
	shfl.sync.bfly.b32 	%r585|%p36, %r582, %r581, %r583, %r584;
	mov.b32 	%f13, %r585;
	add.f32 	%f14, %f12, %f13;
	mov.b32 	%r586, %f14;
	mov.u32 	%r587, 2;
	shfl.sync.bfly.b32 	%r588|%p37, %r586, %r587, %r583, %r584;
	mov.b32 	%f15, %r588;
	add.f32 	%f16, %f14, %f15;
	mov.b32 	%r589, %f16;
	mov.u32 	%r590, 4;
	shfl.sync.bfly.b32 	%r591|%p38, %r589, %r590, %r583, %r584;
	mov.b32 	%f17, %r591;
	add.f32 	%f1, %f16, %f17;
	mov.b32 	%r592, %f1;
	mov.u32 	%r593, 8;
	shfl.sync.bfly.b32 	%r43|%p1, %r592, %r593, %r583, %r584;
	setp.ne.s32 	%p39, %r4, 0;
	@%p39 bra 	$L__BB25_2;
	mov.b32 	%f19, %r43;
	add.f32 	%f20, %f1, %f19;
	fma.rn.f32 	%f21, %f20, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f18, %f21;
	{  cvt.rn.f16.f32 %rs3, %f18;}
	shr.s32 	%r594, %r6, 31;
	shr.u32 	%r595, %r594, 26;
	add.s32 	%r596, %r6, %r595;
	and.b32  	%r597, %r596, 2147483584;
	sub.s32 	%r598, %r6, %r597;
	shl.b32 	%r599, %r3, 7;
	mov.u32 	%r600, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r601, %r600, %r599;
	shl.b32 	%r602, %r598, 1;
	add.s32 	%r603, %r601, %r602;
	st.shared.u16 	[%r603], %rs3;
$L__BB25_2:
	setp.gt.s32 	%p40, %r4, 7;
	shl.b32 	%r44, %r6, 7;
	or.b32  	%r605, %r44, 64;
	cvt.s64.s32 	%rd41, %r605;
	add.s64 	%rd42, %rd41, %rd1;
	cvta.to.global.u64 	%rd2, %rd12;
	shl.b64 	%rd43, %rd42, 1;
	add.s64 	%rd3, %rd2, %rd43;
	@%p40 bra 	$L__BB25_4;
	cvt.s64.s32 	%rd44, %r44;
	add.s64 	%rd45, %rd44, %rd1;
	shl.b64 	%rd46, %rd45, 1;
	add.s64 	%rd47, %rd2, %rd46;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd47];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3];
$L__BB25_4:
	mov.b32 	{%rs4, %rs5}, %r512;
	{ cvt.f32.bf16 %f22, %rs4;}
	{ cvt.f32.bf16 %f23, %rs5;}
	{ cvt.rn.f16x2.f32 %r2453, %f23, %f22; }
	mov.u32 	%r615, 4127;
	mov.u32 	%r616, 4;
	mov.u32 	%r617, -1;
	shfl.sync.bfly.b32 	%r62|%p2, %r2453, %r616, %r615, %r617;
	@%p40 bra 	$L__BB25_6;
	{mul.f16x2 %r618,%r2453,%r2460;
}
	{fma.rn.f16x2 %r2453,%r62,%r2464,%r618;
}
$L__BB25_6:
	mov.b32 	{%rs6, %rs7}, %r525;
	{ cvt.f32.bf16 %f26, %rs6;}
	{ cvt.f32.bf16 %f27, %rs7;}
	{ cvt.rn.f16x2.f32 %r2454, %f27, %f26; }
	shfl.sync.bfly.b32 	%r66|%p3, %r2454, %r616, %r615, %r617;
	@%p40 bra 	$L__BB25_8;
	{mul.f16x2 %r629,%r2454,%r2459;
}
	{fma.rn.f16x2 %r2454,%r66,%r2463,%r629;
}
$L__BB25_8:
	mov.b32 	{%rs8, %rs9}, %r538;
	{ cvt.f32.bf16 %f30, %rs8;}
	{ cvt.f32.bf16 %f31, %rs9;}
	{ cvt.rn.f16x2.f32 %r2455, %f31, %f30; }
	mov.u32 	%r637, 4127;
	mov.u32 	%r638, 4;
	mov.u32 	%r639, -1;
	shfl.sync.bfly.b32 	%r70|%p4, %r2455, %r638, %r637, %r639;
	@%p40 bra 	$L__BB25_10;
	{mul.f16x2 %r640,%r2455,%r2458;
}
	{fma.rn.f16x2 %r2455,%r70,%r2462,%r640;
}
$L__BB25_10:
	mov.b32 	{%rs10, %rs11}, %r551;
	{ cvt.f32.bf16 %f34, %rs10;}
	{ cvt.f32.bf16 %f35, %rs11;}
	{ cvt.rn.f16x2.f32 %r2456, %f35, %f34; }
	shfl.sync.bfly.b32 	%r74|%p5, %r2456, %r638, %r637, %r639;
	@%p40 bra 	$L__BB25_12;
	{mul.f16x2 %r651,%r2456,%r2457;
}
	{fma.rn.f16x2 %r2456,%r74,%r2461,%r651;
}
$L__BB25_12:
	shr.s32 	%r728, %r571, 31;
	shr.u32 	%r729, %r728, 26;
	add.s32 	%r730, %r571, %r729;
	and.b32  	%r731, %r730, -64;
	sub.s32 	%r77, %r571, %r731;
	shl.b32 	%r732, %r5, 3;
	and.b32  	%r733, %r732, 56;
	xor.b32  	%r734, %r733, %r77;
	shl.b32 	%r735, %r5, 6;
	add.s32 	%r736, %r734, %r735;
	shr.s32 	%r737, %r4, 31;
	shr.u32 	%r738, %r737, 29;
	add.s32 	%r739, %r4, %r738;
	shr.s32 	%r78, %r739, 3;
	mov.u32 	%r740, 8;
	shl.b32 	%r741, %r3, 14;
	mov.u32 	%r742, data;
	add.s32 	%r743, %r742, %r741;
	shl.b32 	%r744, %r78, 13;
	add.s32 	%r745, %r743, %r744;
	shl.b32 	%r746, %r736, 1;
	add.s32 	%r747, %r745, %r746;
	mov.u32 	%r748, 1;
	mov.u32 	%r749, 2;
	st.shared.v4.u32 	[%r747], {%r2453, %r2454, %r2455, %r2456};
	add.s32 	%r756, %r578, 12288;
	cvt.s64.s32 	%rd53, %r756;
	add.s64 	%rd56, %rd53, %rd1;
	add.s64 	%rd57, %rd56, %rd28;
	shl.b64 	%rd58, %rd57, 1;
	add.s64 	%rd48, %rd11, %rd58;
	ld.global.cs.v4.b32 {%r658,%r659,%r660,%r661}, [%rd48];
	add.s64 	%rd49, %rd48, 256;
	ld.global.cs.v4.b32 {%r662,%r663,%r664,%r665}, [%rd49];
	add.s64 	%rd50, %rd48, 512;
	ld.global.cs.v4.b32 {%r666,%r667,%r668,%r669}, [%rd50];
	add.s64 	%rd51, %rd48, 768;
	ld.global.cs.v4.b32 {%r670,%r671,%r672,%r673}, [%rd51];
	mov.f32 	%f38, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f38;
  mov.b32 %r674, {low,low};}
	{ add.bf16x2 %r675,%r473,%r477; }
	{ add.bf16x2 %r678,%r481,%r485; }
	{ add.bf16x2 %r681,%r675,%r678; }
	{fma.rn.bf16x2 %r684,%r681,%r681,%r674;
}
	{ add.bf16x2 %r688,%r474,%r478; }
	{ add.bf16x2 %r691,%r482,%r486; }
	{ add.bf16x2 %r694,%r688,%r691; }
	{fma.rn.bf16x2 %r697,%r694,%r694,%r684;
}
	{ add.bf16x2 %r701,%r475,%r479; }
	{ add.bf16x2 %r704,%r483,%r487; }
	{ add.bf16x2 %r707,%r701,%r704; }
	{fma.rn.bf16x2 %r710,%r707,%r707,%r697;
}
	{ add.bf16x2 %r714,%r476,%r480; }
	{ add.bf16x2 %r717,%r484,%r488; }
	{ add.bf16x2 %r720,%r714,%r717; }
	{fma.rn.bf16x2 %r723,%r720,%r720,%r710;
}
	add.s32 	%r99, %r5, 8;
	add.s32 	%r100, %r577, %r99;
	mov.b32 	{%rs12, %rs13}, %r723;
	{ cvt.f32.bf16 %f39, %rs12;}
	{ cvt.f32.bf16 %f40, %rs13;}
	add.f32 	%f41, %f39, %f40;
	mov.b32 	%r758, %f41;
	mov.u32 	%r759, 4127;
	mov.u32 	%r760, -1;
	shfl.sync.bfly.b32 	%r761|%p45, %r758, %r748, %r759, %r760;
	mov.b32 	%f42, %r761;
	add.f32 	%f43, %f41, %f42;
	mov.b32 	%r762, %f43;
	shfl.sync.bfly.b32 	%r763|%p46, %r762, %r749, %r759, %r760;
	mov.b32 	%f44, %r763;
	add.f32 	%f45, %f43, %f44;
	mov.b32 	%r764, %f45;
	mov.u32 	%r765, 4;
	shfl.sync.bfly.b32 	%r766|%p47, %r764, %r765, %r759, %r760;
	mov.b32 	%f46, %r766;
	add.f32 	%f47, %f45, %f46;
	mov.b32 	%r767, %f47;
	shfl.sync.bfly.b32 	%r768|%p48, %r767, %r740, %r759, %r760;
	mov.b32 	%f48, %r768;
	add.f32 	%f2, %f47, %f48;
	@%p39 bra 	$L__BB25_14;
	fma.rn.f32 	%f50, %f2, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f49, %f50;
	{  cvt.rn.f16.f32 %rs14, %f49;}
	shr.s32 	%r769, %r100, 31;
	shr.u32 	%r770, %r769, 26;
	add.s32 	%r771, %r100, %r770;
	and.b32  	%r772, %r771, 2147483584;
	sub.s32 	%r773, %r100, %r772;
	shl.b32 	%r774, %r3, 7;
	mov.u32 	%r775, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r776, %r775, %r774;
	shl.b32 	%r777, %r773, 1;
	add.s32 	%r778, %r776, %r777;
	st.shared.u16 	[%r778], %rs14;
$L__BB25_14:
	@%p40 bra 	$L__BB25_16;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd3+1920];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3+2048];
$L__BB25_16:
	mov.b32 	{%rs15, %rs16}, %r681;
	{ cvt.f32.bf16 %f51, %rs15;}
	{ cvt.f32.bf16 %f52, %rs16;}
	{ cvt.rn.f16x2.f32 %r2465, %f52, %f51; }
	mov.u32 	%r788, 4127;
	mov.u32 	%r789, 4;
	mov.u32 	%r790, -1;
	shfl.sync.bfly.b32 	%r118|%p6, %r2465, %r789, %r788, %r790;
	@%p40 bra 	$L__BB25_18;
	{mul.f16x2 %r791,%r2465,%r2460;
}
	{fma.rn.f16x2 %r2465,%r118,%r2464,%r791;
}
$L__BB25_18:
	mov.b32 	{%rs17, %rs18}, %r694;
	{ cvt.f32.bf16 %f55, %rs17;}
	{ cvt.f32.bf16 %f56, %rs18;}
	{ cvt.rn.f16x2.f32 %r2466, %f56, %f55; }
	shfl.sync.bfly.b32 	%r122|%p7, %r2466, %r789, %r788, %r790;
	@%p40 bra 	$L__BB25_20;
	{mul.f16x2 %r802,%r2466,%r2459;
}
	{fma.rn.f16x2 %r2466,%r122,%r2463,%r802;
}
$L__BB25_20:
	mov.b32 	{%rs19, %rs20}, %r707;
	{ cvt.f32.bf16 %f59, %rs19;}
	{ cvt.f32.bf16 %f60, %rs20;}
	{ cvt.rn.f16x2.f32 %r2467, %f60, %f59; }
	mov.u32 	%r810, 4127;
	mov.u32 	%r811, 4;
	mov.u32 	%r812, -1;
	shfl.sync.bfly.b32 	%r126|%p8, %r2467, %r811, %r810, %r812;
	@%p40 bra 	$L__BB25_22;
	{mul.f16x2 %r813,%r2467,%r2458;
}
	{fma.rn.f16x2 %r2467,%r126,%r2462,%r813;
}
$L__BB25_22:
	mov.b32 	{%rs21, %rs22}, %r720;
	{ cvt.f32.bf16 %f63, %rs21;}
	{ cvt.f32.bf16 %f64, %rs22;}
	{ cvt.rn.f16x2.f32 %r2468, %f64, %f63; }
	shfl.sync.bfly.b32 	%r130|%p9, %r2468, %r811, %r810, %r812;
	@%p40 bra 	$L__BB25_24;
	{mul.f16x2 %r824,%r2468,%r2457;
}
	{fma.rn.f16x2 %r2468,%r130,%r2461,%r824;
}
$L__BB25_24:
	shl.b32 	%r900, %r99, 3;
	and.b32  	%r901, %r900, 56;
	xor.b32  	%r902, %r901, %r77;
	shl.b32 	%r903, %r99, 6;
	add.s32 	%r904, %r902, %r903;
	shl.b32 	%r910, %r904, 1;
	add.s32 	%r911, %r745, %r910;
	mov.u32 	%r912, 1;
	mov.u32 	%r913, 2;
	st.shared.v4.u32 	[%r911], {%r2465, %r2466, %r2467, %r2468};
	add.s32 	%r920, %r578, 16384;
	cvt.s64.s32 	%rd63, %r920;
	add.s64 	%rd67, %rd63, %rd1;
	add.s64 	%rd68, %rd67, %rd28;
	shl.b64 	%rd69, %rd68, 1;
	add.s64 	%rd59, %rd11, %rd69;
	ld.global.cs.v4.b32 {%r831,%r832,%r833,%r834}, [%rd59];
	add.s64 	%rd60, %rd59, 256;
	ld.global.cs.v4.b32 {%r835,%r836,%r837,%r838}, [%rd60];
	add.s64 	%rd61, %rd59, 512;
	ld.global.cs.v4.b32 {%r839,%r840,%r841,%r842}, [%rd61];
	add.s64 	%rd62, %rd59, 768;
	ld.global.cs.v4.b32 {%r843,%r844,%r845,%r846}, [%rd62];
	mov.f32 	%f67, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f67;
  mov.b32 %r847, {low,low};}
	{ add.bf16x2 %r848,%r489,%r493; }
	{ add.bf16x2 %r851,%r497,%r501; }
	{ add.bf16x2 %r854,%r848,%r851; }
	{fma.rn.bf16x2 %r857,%r854,%r854,%r847;
}
	{ add.bf16x2 %r861,%r490,%r494; }
	{ add.bf16x2 %r864,%r498,%r502; }
	{ add.bf16x2 %r867,%r861,%r864; }
	{fma.rn.bf16x2 %r870,%r867,%r867,%r857;
}
	{ add.bf16x2 %r874,%r491,%r495; }
	{ add.bf16x2 %r877,%r499,%r503; }
	{ add.bf16x2 %r880,%r874,%r877; }
	{fma.rn.bf16x2 %r883,%r880,%r880,%r870;
}
	{ add.bf16x2 %r887,%r492,%r496; }
	{ add.bf16x2 %r890,%r500,%r504; }
	{ add.bf16x2 %r893,%r887,%r890; }
	{fma.rn.bf16x2 %r896,%r893,%r893,%r883;
}
	add.s32 	%r153, %r5, 16;
	add.s32 	%r154, %r577, %r153;
	mov.b32 	{%rs23, %rs24}, %r896;
	{ cvt.f32.bf16 %f68, %rs23;}
	{ cvt.f32.bf16 %f69, %rs24;}
	add.f32 	%f70, %f68, %f69;
	mov.b32 	%r923, %f70;
	mov.u32 	%r924, 4127;
	mov.u32 	%r925, -1;
	shfl.sync.bfly.b32 	%r926|%p55, %r923, %r912, %r924, %r925;
	mov.b32 	%f71, %r926;
	add.f32 	%f72, %f70, %f71;
	mov.b32 	%r927, %f72;
	shfl.sync.bfly.b32 	%r928|%p56, %r927, %r913, %r924, %r925;
	mov.b32 	%f73, %r928;
	add.f32 	%f74, %f72, %f73;
	mov.b32 	%r929, %f74;
	mov.u32 	%r930, 4;
	shfl.sync.bfly.b32 	%r931|%p57, %r929, %r930, %r924, %r925;
	mov.b32 	%f75, %r931;
	add.f32 	%f76, %f74, %f75;
	mov.b32 	%r932, %f76;
	mov.u32 	%r933, 8;
	shfl.sync.bfly.b32 	%r934|%p58, %r932, %r933, %r924, %r925;
	mov.b32 	%f77, %r934;
	add.f32 	%f3, %f76, %f77;
	@%p39 bra 	$L__BB25_26;
	fma.rn.f32 	%f79, %f3, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f78, %f79;
	{  cvt.rn.f16.f32 %rs25, %f78;}
	shr.s32 	%r935, %r154, 31;
	shr.u32 	%r936, %r935, 26;
	add.s32 	%r937, %r154, %r936;
	and.b32  	%r938, %r937, 2147483584;
	sub.s32 	%r939, %r154, %r938;
	shl.b32 	%r940, %r3, 7;
	mov.u32 	%r941, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r942, %r941, %r940;
	shl.b32 	%r943, %r939, 1;
	add.s32 	%r944, %r942, %r943;
	st.shared.u16 	[%r944], %rs25;
$L__BB25_26:
	@%p40 bra 	$L__BB25_28;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd3+3968];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3+4096];
$L__BB25_28:
	mov.b32 	{%rs26, %rs27}, %r854;
	{ cvt.f32.bf16 %f80, %rs26;}
	{ cvt.f32.bf16 %f81, %rs27;}
	{ cvt.rn.f16x2.f32 %r2477, %f81, %f80; }
	mov.u32 	%r954, 4127;
	mov.u32 	%r955, 4;
	mov.u32 	%r956, -1;
	shfl.sync.bfly.b32 	%r172|%p10, %r2477, %r955, %r954, %r956;
	@%p40 bra 	$L__BB25_30;
	{mul.f16x2 %r957,%r2477,%r2460;
}
	{fma.rn.f16x2 %r2477,%r172,%r2464,%r957;
}
$L__BB25_30:
	mov.b32 	{%rs28, %rs29}, %r867;
	{ cvt.f32.bf16 %f84, %rs28;}
	{ cvt.f32.bf16 %f85, %rs29;}
	{ cvt.rn.f16x2.f32 %r2478, %f85, %f84; }
	shfl.sync.bfly.b32 	%r176|%p11, %r2478, %r955, %r954, %r956;
	@%p40 bra 	$L__BB25_32;
	{mul.f16x2 %r968,%r2478,%r2459;
}
	{fma.rn.f16x2 %r2478,%r176,%r2463,%r968;
}
$L__BB25_32:
	mov.b32 	{%rs30, %rs31}, %r880;
	{ cvt.f32.bf16 %f88, %rs30;}
	{ cvt.f32.bf16 %f89, %rs31;}
	{ cvt.rn.f16x2.f32 %r2479, %f89, %f88; }
	mov.u32 	%r976, 4127;
	mov.u32 	%r977, 4;
	mov.u32 	%r978, -1;
	shfl.sync.bfly.b32 	%r180|%p12, %r2479, %r977, %r976, %r978;
	@%p40 bra 	$L__BB25_34;
	{mul.f16x2 %r979,%r2479,%r2458;
}
	{fma.rn.f16x2 %r2479,%r180,%r2462,%r979;
}
$L__BB25_34:
	mov.b32 	{%rs32, %rs33}, %r893;
	{ cvt.f32.bf16 %f92, %rs32;}
	{ cvt.f32.bf16 %f93, %rs33;}
	{ cvt.rn.f16x2.f32 %r2480, %f93, %f92; }
	shfl.sync.bfly.b32 	%r184|%p13, %r2480, %r977, %r976, %r978;
	@%p40 bra 	$L__BB25_36;
	{mul.f16x2 %r990,%r2480,%r2457;
}
	{fma.rn.f16x2 %r2480,%r184,%r2461,%r990;
}
$L__BB25_36:
	shl.b32 	%r1066, %r153, 3;
	and.b32  	%r1067, %r1066, 56;
	xor.b32  	%r1068, %r1067, %r77;
	shl.b32 	%r1069, %r153, 6;
	add.s32 	%r1070, %r1068, %r1069;
	shl.b32 	%r1076, %r1070, 1;
	add.s32 	%r1077, %r745, %r1076;
	mov.u32 	%r1078, 1;
	mov.u32 	%r1079, 2;
	st.shared.v4.u32 	[%r1077], {%r2477, %r2478, %r2479, %r2480};
	add.s32 	%r1086, %r578, 20480;
	cvt.s64.s32 	%rd74, %r1086;
	add.s64 	%rd78, %rd74, %rd1;
	add.s64 	%rd79, %rd78, %rd28;
	shl.b64 	%rd80, %rd79, 1;
	add.s64 	%rd70, %rd11, %rd80;
	ld.global.cs.v4.b32 {%r997,%r998,%r999,%r1000}, [%rd70];
	add.s64 	%rd71, %rd70, 256;
	ld.global.cs.v4.b32 {%r1001,%r1002,%r1003,%r1004}, [%rd71];
	add.s64 	%rd72, %rd70, 512;
	ld.global.cs.v4.b32 {%r1005,%r1006,%r1007,%r1008}, [%rd72];
	add.s64 	%rd73, %rd70, 768;
	ld.global.cs.v4.b32 {%r1009,%r1010,%r1011,%r1012}, [%rd73];
	mov.f32 	%f96, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f96;
  mov.b32 %r1013, {low,low};}
	{ add.bf16x2 %r1014,%r658,%r662; }
	{ add.bf16x2 %r1017,%r666,%r670; }
	{ add.bf16x2 %r1020,%r1014,%r1017; }
	{fma.rn.bf16x2 %r1023,%r1020,%r1020,%r1013;
}
	{ add.bf16x2 %r1027,%r659,%r663; }
	{ add.bf16x2 %r1030,%r667,%r671; }
	{ add.bf16x2 %r1033,%r1027,%r1030; }
	{fma.rn.bf16x2 %r1036,%r1033,%r1033,%r1023;
}
	{ add.bf16x2 %r1040,%r660,%r664; }
	{ add.bf16x2 %r1043,%r668,%r672; }
	{ add.bf16x2 %r1046,%r1040,%r1043; }
	{fma.rn.bf16x2 %r1049,%r1046,%r1046,%r1036;
}
	{ add.bf16x2 %r1053,%r661,%r665; }
	{ add.bf16x2 %r1056,%r669,%r673; }
	{ add.bf16x2 %r1059,%r1053,%r1056; }
	{fma.rn.bf16x2 %r1062,%r1059,%r1059,%r1049;
}
	add.s32 	%r207, %r5, 24;
	add.s32 	%r208, %r577, %r207;
	mov.b32 	{%rs34, %rs35}, %r1062;
	{ cvt.f32.bf16 %f97, %rs34;}
	{ cvt.f32.bf16 %f98, %rs35;}
	add.f32 	%f99, %f97, %f98;
	mov.b32 	%r1089, %f99;
	mov.u32 	%r1090, 4127;
	mov.u32 	%r1091, -1;
	shfl.sync.bfly.b32 	%r1092|%p65, %r1089, %r1078, %r1090, %r1091;
	mov.b32 	%f100, %r1092;
	add.f32 	%f101, %f99, %f100;
	mov.b32 	%r1093, %f101;
	shfl.sync.bfly.b32 	%r1094|%p66, %r1093, %r1079, %r1090, %r1091;
	mov.b32 	%f102, %r1094;
	add.f32 	%f103, %f101, %f102;
	mov.b32 	%r1095, %f103;
	mov.u32 	%r1096, 4;
	shfl.sync.bfly.b32 	%r1097|%p67, %r1095, %r1096, %r1090, %r1091;
	mov.b32 	%f104, %r1097;
	add.f32 	%f105, %f103, %f104;
	mov.b32 	%r1098, %f105;
	mov.u32 	%r1099, 8;
	shfl.sync.bfly.b32 	%r1100|%p68, %r1098, %r1099, %r1090, %r1091;
	mov.b32 	%f106, %r1100;
	add.f32 	%f4, %f105, %f106;
	@%p39 bra 	$L__BB25_38;
	fma.rn.f32 	%f108, %f4, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f107, %f108;
	{  cvt.rn.f16.f32 %rs36, %f107;}
	shr.s32 	%r1101, %r208, 31;
	shr.u32 	%r1102, %r1101, 26;
	add.s32 	%r1103, %r208, %r1102;
	and.b32  	%r1104, %r1103, 2147483584;
	sub.s32 	%r1105, %r208, %r1104;
	shl.b32 	%r1106, %r3, 7;
	mov.u32 	%r1107, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r1108, %r1107, %r1106;
	shl.b32 	%r1109, %r1105, 1;
	add.s32 	%r1110, %r1108, %r1109;
	st.shared.u16 	[%r1110], %rs36;
$L__BB25_38:
	@%p40 bra 	$L__BB25_40;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd3+6016];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3+6144];
$L__BB25_40:
	mov.b32 	{%rs37, %rs38}, %r1020;
	{ cvt.f32.bf16 %f109, %rs37;}
	{ cvt.f32.bf16 %f110, %rs38;}
	{ cvt.rn.f16x2.f32 %r2489, %f110, %f109; }
	mov.u32 	%r1120, 4127;
	mov.u32 	%r1121, 4;
	mov.u32 	%r1122, -1;
	shfl.sync.bfly.b32 	%r226|%p14, %r2489, %r1121, %r1120, %r1122;
	@%p40 bra 	$L__BB25_42;
	{mul.f16x2 %r1123,%r2489,%r2460;
}
	{fma.rn.f16x2 %r2489,%r226,%r2464,%r1123;
}
$L__BB25_42:
	mov.b32 	{%rs39, %rs40}, %r1033;
	{ cvt.f32.bf16 %f113, %rs39;}
	{ cvt.f32.bf16 %f114, %rs40;}
	{ cvt.rn.f16x2.f32 %r2490, %f114, %f113; }
	shfl.sync.bfly.b32 	%r230|%p15, %r2490, %r1121, %r1120, %r1122;
	@%p40 bra 	$L__BB25_44;
	{mul.f16x2 %r1134,%r2490,%r2459;
}
	{fma.rn.f16x2 %r2490,%r230,%r2463,%r1134;
}
$L__BB25_44:
	mov.b32 	{%rs41, %rs42}, %r1046;
	{ cvt.f32.bf16 %f117, %rs41;}
	{ cvt.f32.bf16 %f118, %rs42;}
	{ cvt.rn.f16x2.f32 %r2491, %f118, %f117; }
	mov.u32 	%r1142, 4127;
	mov.u32 	%r1143, 4;
	mov.u32 	%r1144, -1;
	shfl.sync.bfly.b32 	%r234|%p16, %r2491, %r1143, %r1142, %r1144;
	@%p40 bra 	$L__BB25_46;
	{mul.f16x2 %r1145,%r2491,%r2458;
}
	{fma.rn.f16x2 %r2491,%r234,%r2462,%r1145;
}
$L__BB25_46:
	mov.b32 	{%rs43, %rs44}, %r1059;
	{ cvt.f32.bf16 %f121, %rs43;}
	{ cvt.f32.bf16 %f122, %rs44;}
	{ cvt.rn.f16x2.f32 %r2492, %f122, %f121; }
	shfl.sync.bfly.b32 	%r238|%p17, %r2492, %r1143, %r1142, %r1144;
	@%p40 bra 	$L__BB25_48;
	{mul.f16x2 %r1156,%r2492,%r2457;
}
	{fma.rn.f16x2 %r2492,%r238,%r2461,%r1156;
}
$L__BB25_48:
	shl.b32 	%r1232, %r207, 3;
	and.b32  	%r1233, %r1232, 56;
	xor.b32  	%r1234, %r1233, %r77;
	shl.b32 	%r1235, %r207, 6;
	add.s32 	%r1236, %r1234, %r1235;
	shl.b32 	%r1242, %r1236, 1;
	add.s32 	%r1243, %r745, %r1242;
	mov.u32 	%r1244, 1;
	mov.u32 	%r1245, 2;
	st.shared.v4.u32 	[%r1243], {%r2489, %r2490, %r2491, %r2492};
	add.s32 	%r1252, %r578, 24576;
	cvt.s64.s32 	%rd85, %r1252;
	add.s64 	%rd89, %rd85, %rd1;
	add.s64 	%rd90, %rd89, %rd28;
	shl.b64 	%rd91, %rd90, 1;
	add.s64 	%rd81, %rd11, %rd91;
	ld.global.cs.v4.b32 {%r1163,%r1164,%r1165,%r1166}, [%rd81];
	add.s64 	%rd82, %rd81, 256;
	ld.global.cs.v4.b32 {%r1167,%r1168,%r1169,%r1170}, [%rd82];
	add.s64 	%rd83, %rd81, 512;
	ld.global.cs.v4.b32 {%r1171,%r1172,%r1173,%r1174}, [%rd83];
	add.s64 	%rd84, %rd81, 768;
	ld.global.cs.v4.b32 {%r1175,%r1176,%r1177,%r1178}, [%rd84];
	mov.f32 	%f125, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f125;
  mov.b32 %r1179, {low,low};}
	{ add.bf16x2 %r1180,%r831,%r835; }
	{ add.bf16x2 %r1183,%r839,%r843; }
	{ add.bf16x2 %r1186,%r1180,%r1183; }
	{fma.rn.bf16x2 %r1189,%r1186,%r1186,%r1179;
}
	{ add.bf16x2 %r1193,%r832,%r836; }
	{ add.bf16x2 %r1196,%r840,%r844; }
	{ add.bf16x2 %r1199,%r1193,%r1196; }
	{fma.rn.bf16x2 %r1202,%r1199,%r1199,%r1189;
}
	{ add.bf16x2 %r1206,%r833,%r837; }
	{ add.bf16x2 %r1209,%r841,%r845; }
	{ add.bf16x2 %r1212,%r1206,%r1209; }
	{fma.rn.bf16x2 %r1215,%r1212,%r1212,%r1202;
}
	{ add.bf16x2 %r1219,%r834,%r838; }
	{ add.bf16x2 %r1222,%r842,%r846; }
	{ add.bf16x2 %r1225,%r1219,%r1222; }
	{fma.rn.bf16x2 %r1228,%r1225,%r1225,%r1215;
}
	add.s32 	%r261, %r5, 32;
	add.s32 	%r262, %r577, %r261;
	mov.b32 	{%rs45, %rs46}, %r1228;
	{ cvt.f32.bf16 %f126, %rs45;}
	{ cvt.f32.bf16 %f127, %rs46;}
	add.f32 	%f128, %f126, %f127;
	mov.b32 	%r1255, %f128;
	mov.u32 	%r1256, 4127;
	mov.u32 	%r1257, -1;
	shfl.sync.bfly.b32 	%r1258|%p75, %r1255, %r1244, %r1256, %r1257;
	mov.b32 	%f129, %r1258;
	add.f32 	%f130, %f128, %f129;
	mov.b32 	%r1259, %f130;
	shfl.sync.bfly.b32 	%r1260|%p76, %r1259, %r1245, %r1256, %r1257;
	mov.b32 	%f131, %r1260;
	add.f32 	%f132, %f130, %f131;
	mov.b32 	%r1261, %f132;
	mov.u32 	%r1262, 4;
	shfl.sync.bfly.b32 	%r1263|%p77, %r1261, %r1262, %r1256, %r1257;
	mov.b32 	%f133, %r1263;
	add.f32 	%f134, %f132, %f133;
	mov.b32 	%r1264, %f134;
	mov.u32 	%r1265, 8;
	shfl.sync.bfly.b32 	%r1266|%p78, %r1264, %r1265, %r1256, %r1257;
	mov.b32 	%f135, %r1266;
	add.f32 	%f5, %f134, %f135;
	@%p39 bra 	$L__BB25_50;
	fma.rn.f32 	%f137, %f5, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f136, %f137;
	{  cvt.rn.f16.f32 %rs47, %f136;}
	shr.s32 	%r1267, %r262, 31;
	shr.u32 	%r1268, %r1267, 26;
	add.s32 	%r1269, %r262, %r1268;
	and.b32  	%r1270, %r1269, 2147483584;
	sub.s32 	%r1271, %r262, %r1270;
	shl.b32 	%r1272, %r3, 7;
	mov.u32 	%r1273, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r1274, %r1273, %r1272;
	shl.b32 	%r1275, %r1271, 1;
	add.s32 	%r1276, %r1274, %r1275;
	st.shared.u16 	[%r1276], %rs47;
$L__BB25_50:
	@%p40 bra 	$L__BB25_52;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd3+8064];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3+8192];
$L__BB25_52:
	mov.b32 	{%rs48, %rs49}, %r1186;
	{ cvt.f32.bf16 %f138, %rs48;}
	{ cvt.f32.bf16 %f139, %rs49;}
	{ cvt.rn.f16x2.f32 %r2501, %f139, %f138; }
	mov.u32 	%r1286, 4127;
	mov.u32 	%r1287, 4;
	mov.u32 	%r1288, -1;
	shfl.sync.bfly.b32 	%r280|%p18, %r2501, %r1287, %r1286, %r1288;
	@%p40 bra 	$L__BB25_54;
	{mul.f16x2 %r1289,%r2501,%r2460;
}
	{fma.rn.f16x2 %r2501,%r280,%r2464,%r1289;
}
$L__BB25_54:
	mov.b32 	{%rs50, %rs51}, %r1199;
	{ cvt.f32.bf16 %f142, %rs50;}
	{ cvt.f32.bf16 %f143, %rs51;}
	{ cvt.rn.f16x2.f32 %r2502, %f143, %f142; }
	shfl.sync.bfly.b32 	%r284|%p19, %r2502, %r1287, %r1286, %r1288;
	@%p40 bra 	$L__BB25_56;
	{mul.f16x2 %r1300,%r2502,%r2459;
}
	{fma.rn.f16x2 %r2502,%r284,%r2463,%r1300;
}
$L__BB25_56:
	mov.b32 	{%rs52, %rs53}, %r1212;
	{ cvt.f32.bf16 %f146, %rs52;}
	{ cvt.f32.bf16 %f147, %rs53;}
	{ cvt.rn.f16x2.f32 %r2503, %f147, %f146; }
	mov.u32 	%r1308, 4127;
	mov.u32 	%r1309, 4;
	mov.u32 	%r1310, -1;
	shfl.sync.bfly.b32 	%r288|%p20, %r2503, %r1309, %r1308, %r1310;
	@%p40 bra 	$L__BB25_58;
	{mul.f16x2 %r1311,%r2503,%r2458;
}
	{fma.rn.f16x2 %r2503,%r288,%r2462,%r1311;
}
$L__BB25_58:
	mov.b32 	{%rs54, %rs55}, %r1225;
	{ cvt.f32.bf16 %f150, %rs54;}
	{ cvt.f32.bf16 %f151, %rs55;}
	{ cvt.rn.f16x2.f32 %r2504, %f151, %f150; }
	shfl.sync.bfly.b32 	%r292|%p21, %r2504, %r1309, %r1308, %r1310;
	@%p40 bra 	$L__BB25_60;
	{mul.f16x2 %r1322,%r2504,%r2457;
}
	{fma.rn.f16x2 %r2504,%r292,%r2461,%r1322;
}
$L__BB25_60:
	shl.b32 	%r1398, %r261, 3;
	and.b32  	%r1399, %r1398, 56;
	xor.b32  	%r1400, %r1399, %r77;
	shl.b32 	%r1401, %r261, 6;
	add.s32 	%r1402, %r1400, %r1401;
	shl.b32 	%r1408, %r1402, 1;
	add.s32 	%r1409, %r745, %r1408;
	mov.u32 	%r1410, 1;
	mov.u32 	%r1411, 2;
	st.shared.v4.u32 	[%r1409], {%r2501, %r2502, %r2503, %r2504};
	add.s32 	%r1418, %r578, 28672;
	cvt.s64.s32 	%rd96, %r1418;
	add.s64 	%rd100, %rd96, %rd1;
	add.s64 	%rd101, %rd100, %rd28;
	shl.b64 	%rd102, %rd101, 1;
	add.s64 	%rd92, %rd11, %rd102;
	ld.global.cs.v4.b32 {%r1329,%r1330,%r1331,%r1332}, [%rd92];
	add.s64 	%rd93, %rd92, 256;
	ld.global.cs.v4.b32 {%r1333,%r1334,%r1335,%r1336}, [%rd93];
	add.s64 	%rd94, %rd92, 512;
	ld.global.cs.v4.b32 {%r1337,%r1338,%r1339,%r1340}, [%rd94];
	add.s64 	%rd95, %rd92, 768;
	ld.global.cs.v4.b32 {%r1341,%r1342,%r1343,%r1344}, [%rd95];
	mov.f32 	%f154, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f154;
  mov.b32 %r1345, {low,low};}
	{ add.bf16x2 %r1346,%r997,%r1001; }
	{ add.bf16x2 %r1349,%r1005,%r1009; }
	{ add.bf16x2 %r1352,%r1346,%r1349; }
	{fma.rn.bf16x2 %r1355,%r1352,%r1352,%r1345;
}
	{ add.bf16x2 %r1359,%r998,%r1002; }
	{ add.bf16x2 %r1362,%r1006,%r1010; }
	{ add.bf16x2 %r1365,%r1359,%r1362; }
	{fma.rn.bf16x2 %r1368,%r1365,%r1365,%r1355;
}
	{ add.bf16x2 %r1372,%r999,%r1003; }
	{ add.bf16x2 %r1375,%r1007,%r1011; }
	{ add.bf16x2 %r1378,%r1372,%r1375; }
	{fma.rn.bf16x2 %r1381,%r1378,%r1378,%r1368;
}
	{ add.bf16x2 %r1385,%r1000,%r1004; }
	{ add.bf16x2 %r1388,%r1008,%r1012; }
	{ add.bf16x2 %r1391,%r1385,%r1388; }
	{fma.rn.bf16x2 %r1394,%r1391,%r1391,%r1381;
}
	add.s32 	%r315, %r5, 40;
	add.s32 	%r316, %r577, %r315;
	mov.b32 	{%rs56, %rs57}, %r1394;
	{ cvt.f32.bf16 %f155, %rs56;}
	{ cvt.f32.bf16 %f156, %rs57;}
	add.f32 	%f157, %f155, %f156;
	mov.b32 	%r1421, %f157;
	mov.u32 	%r1422, 4127;
	mov.u32 	%r1423, -1;
	shfl.sync.bfly.b32 	%r1424|%p85, %r1421, %r1410, %r1422, %r1423;
	mov.b32 	%f158, %r1424;
	add.f32 	%f159, %f157, %f158;
	mov.b32 	%r1425, %f159;
	shfl.sync.bfly.b32 	%r1426|%p86, %r1425, %r1411, %r1422, %r1423;
	mov.b32 	%f160, %r1426;
	add.f32 	%f161, %f159, %f160;
	mov.b32 	%r1427, %f161;
	mov.u32 	%r1428, 4;
	shfl.sync.bfly.b32 	%r1429|%p87, %r1427, %r1428, %r1422, %r1423;
	mov.b32 	%f162, %r1429;
	add.f32 	%f163, %f161, %f162;
	mov.b32 	%r1430, %f163;
	mov.u32 	%r1431, 8;
	shfl.sync.bfly.b32 	%r1432|%p88, %r1430, %r1431, %r1422, %r1423;
	mov.b32 	%f164, %r1432;
	add.f32 	%f6, %f163, %f164;
	@%p39 bra 	$L__BB25_62;
	fma.rn.f32 	%f166, %f6, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f165, %f166;
	{  cvt.rn.f16.f32 %rs58, %f165;}
	shr.s32 	%r1433, %r316, 31;
	shr.u32 	%r1434, %r1433, 26;
	add.s32 	%r1435, %r316, %r1434;
	and.b32  	%r1436, %r1435, 2147483584;
	sub.s32 	%r1437, %r316, %r1436;
	shl.b32 	%r1438, %r3, 7;
	mov.u32 	%r1439, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r1440, %r1439, %r1438;
	shl.b32 	%r1441, %r1437, 1;
	add.s32 	%r1442, %r1440, %r1441;
	st.shared.u16 	[%r1442], %rs58;
$L__BB25_62:
	@%p40 bra 	$L__BB25_64;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd3+10112];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3+10240];
$L__BB25_64:
	mov.b32 	{%rs59, %rs60}, %r1352;
	{ cvt.f32.bf16 %f167, %rs59;}
	{ cvt.f32.bf16 %f168, %rs60;}
	{ cvt.rn.f16x2.f32 %r2513, %f168, %f167; }
	mov.u32 	%r1452, 4127;
	mov.u32 	%r1453, 4;
	mov.u32 	%r1454, -1;
	shfl.sync.bfly.b32 	%r334|%p22, %r2513, %r1453, %r1452, %r1454;
	@%p40 bra 	$L__BB25_66;
	{mul.f16x2 %r1455,%r2513,%r2460;
}
	{fma.rn.f16x2 %r2513,%r334,%r2464,%r1455;
}
$L__BB25_66:
	mov.b32 	{%rs61, %rs62}, %r1365;
	{ cvt.f32.bf16 %f171, %rs61;}
	{ cvt.f32.bf16 %f172, %rs62;}
	{ cvt.rn.f16x2.f32 %r2514, %f172, %f171; }
	shfl.sync.bfly.b32 	%r338|%p23, %r2514, %r1453, %r1452, %r1454;
	@%p40 bra 	$L__BB25_68;
	{mul.f16x2 %r1466,%r2514,%r2459;
}
	{fma.rn.f16x2 %r2514,%r338,%r2463,%r1466;
}
$L__BB25_68:
	mov.b32 	{%rs63, %rs64}, %r1378;
	{ cvt.f32.bf16 %f175, %rs63;}
	{ cvt.f32.bf16 %f176, %rs64;}
	{ cvt.rn.f16x2.f32 %r2515, %f176, %f175; }
	mov.u32 	%r1474, 4127;
	mov.u32 	%r1475, 4;
	mov.u32 	%r1476, -1;
	shfl.sync.bfly.b32 	%r342|%p24, %r2515, %r1475, %r1474, %r1476;
	@%p40 bra 	$L__BB25_70;
	{mul.f16x2 %r1477,%r2515,%r2458;
}
	{fma.rn.f16x2 %r2515,%r342,%r2462,%r1477;
}
$L__BB25_70:
	mov.b32 	{%rs65, %rs66}, %r1391;
	{ cvt.f32.bf16 %f179, %rs65;}
	{ cvt.f32.bf16 %f180, %rs66;}
	{ cvt.rn.f16x2.f32 %r2516, %f180, %f179; }
	shfl.sync.bfly.b32 	%r346|%p25, %r2516, %r1475, %r1474, %r1476;
	@%p40 bra 	$L__BB25_72;
	{mul.f16x2 %r1488,%r2516,%r2457;
}
	{fma.rn.f16x2 %r2516,%r346,%r2461,%r1488;
}
$L__BB25_72:
	shl.b32 	%r1548, %r315, 3;
	and.b32  	%r1549, %r1548, 56;
	xor.b32  	%r1550, %r1549, %r77;
	shl.b32 	%r1551, %r315, 6;
	add.s32 	%r1552, %r1550, %r1551;
	shl.b32 	%r1558, %r1552, 1;
	add.s32 	%r1559, %r745, %r1558;
	mov.u32 	%r1560, 1;
	mov.u32 	%r1561, 2;
	st.shared.v4.u32 	[%r1559], {%r2513, %r2514, %r2515, %r2516};
	mov.f32 	%f183, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f183;
  mov.b32 %r1495, {low,low};}
	{ add.bf16x2 %r1496,%r1163,%r1167; }
	{ add.bf16x2 %r1499,%r1171,%r1175; }
	{ add.bf16x2 %r1502,%r1496,%r1499; }
	{fma.rn.bf16x2 %r1505,%r1502,%r1502,%r1495;
}
	{ add.bf16x2 %r1509,%r1164,%r1168; }
	{ add.bf16x2 %r1512,%r1172,%r1176; }
	{ add.bf16x2 %r1515,%r1509,%r1512; }
	{fma.rn.bf16x2 %r1518,%r1515,%r1515,%r1505;
}
	{ add.bf16x2 %r1522,%r1165,%r1169; }
	{ add.bf16x2 %r1525,%r1173,%r1177; }
	{ add.bf16x2 %r1528,%r1522,%r1525; }
	{fma.rn.bf16x2 %r1531,%r1528,%r1528,%r1518;
}
	{ add.bf16x2 %r1535,%r1166,%r1170; }
	{ add.bf16x2 %r1538,%r1174,%r1178; }
	{ add.bf16x2 %r1541,%r1535,%r1538; }
	{fma.rn.bf16x2 %r1544,%r1541,%r1541,%r1531;
}
	add.s32 	%r353, %r5, 48;
	mov.b32 	{%rs67, %rs68}, %r1544;
	{ cvt.f32.bf16 %f184, %rs67;}
	{ cvt.f32.bf16 %f185, %rs68;}
	add.f32 	%f186, %f184, %f185;
	mov.b32 	%r1562, %f186;
	mov.u32 	%r1563, 4127;
	mov.u32 	%r1564, -1;
	shfl.sync.bfly.b32 	%r1565|%p95, %r1562, %r1560, %r1563, %r1564;
	mov.b32 	%f187, %r1565;
	add.f32 	%f188, %f186, %f187;
	mov.b32 	%r1566, %f188;
	shfl.sync.bfly.b32 	%r1567|%p96, %r1566, %r1561, %r1563, %r1564;
	mov.b32 	%f189, %r1567;
	add.f32 	%f190, %f188, %f189;
	mov.b32 	%r1568, %f190;
	mov.u32 	%r1569, 4;
	shfl.sync.bfly.b32 	%r1570|%p97, %r1568, %r1569, %r1563, %r1564;
	mov.b32 	%f191, %r1570;
	add.f32 	%f7, %f190, %f191;
	mov.b32 	%r1571, %f7;
	mov.u32 	%r1572, 8;
	shfl.sync.bfly.b32 	%r354|%p26, %r1571, %r1572, %r1563, %r1564;
	@%p39 bra 	$L__BB25_74;
	mov.b32 	%f193, %r354;
	add.f32 	%f194, %f7, %f193;
	fma.rn.f32 	%f195, %f194, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f192, %f195;
	{  cvt.rn.f16.f32 %rs69, %f192;}
	add.s32 	%r1577, %r577, %r353;
	shr.s32 	%r1578, %r1577, 31;
	shr.u32 	%r1579, %r1578, 26;
	add.s32 	%r1580, %r1577, %r1579;
	and.b32  	%r1581, %r1580, 2147483584;
	sub.s32 	%r1582, %r1577, %r1581;
	shl.b32 	%r1583, %r1582, 1;
	shl.b32 	%r1584, %r3, 7;
	mov.u32 	%r1585, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r1586, %r1585, %r1584;
	add.s32 	%r1587, %r1586, %r1583;
	st.shared.u16 	[%r1587], %rs69;
$L__BB25_74:
	@%p40 bra 	$L__BB25_76;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd3+12160];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3+12288];
$L__BB25_76:
	mov.b32 	{%rs70, %rs71}, %r1502;
	{ cvt.f32.bf16 %f196, %rs70;}
	{ cvt.f32.bf16 %f197, %rs71;}
	{ cvt.rn.f16x2.f32 %r2525, %f197, %f196; }
	mov.u32 	%r1597, 4127;
	mov.u32 	%r1598, 4;
	mov.u32 	%r1599, -1;
	shfl.sync.bfly.b32 	%r372|%p27, %r2525, %r1598, %r1597, %r1599;
	@%p40 bra 	$L__BB25_78;
	{mul.f16x2 %r1600,%r2525,%r2460;
}
	{fma.rn.f16x2 %r2525,%r372,%r2464,%r1600;
}
$L__BB25_78:
	mov.b32 	{%rs72, %rs73}, %r1515;
	{ cvt.f32.bf16 %f200, %rs72;}
	{ cvt.f32.bf16 %f201, %rs73;}
	{ cvt.rn.f16x2.f32 %r2526, %f201, %f200; }
	shfl.sync.bfly.b32 	%r376|%p28, %r2526, %r1598, %r1597, %r1599;
	@%p40 bra 	$L__BB25_80;
	{mul.f16x2 %r1611,%r2526,%r2459;
}
	{fma.rn.f16x2 %r2526,%r376,%r2463,%r1611;
}
$L__BB25_80:
	mov.b32 	{%rs74, %rs75}, %r1528;
	{ cvt.f32.bf16 %f204, %rs74;}
	{ cvt.f32.bf16 %f205, %rs75;}
	{ cvt.rn.f16x2.f32 %r2527, %f205, %f204; }
	mov.u32 	%r1619, 4127;
	mov.u32 	%r1620, 4;
	mov.u32 	%r1621, -1;
	shfl.sync.bfly.b32 	%r380|%p29, %r2527, %r1620, %r1619, %r1621;
	@%p40 bra 	$L__BB25_82;
	{mul.f16x2 %r1622,%r2527,%r2458;
}
	{fma.rn.f16x2 %r2527,%r380,%r2462,%r1622;
}
$L__BB25_82:
	mov.b32 	{%rs76, %rs77}, %r1541;
	{ cvt.f32.bf16 %f208, %rs76;}
	{ cvt.f32.bf16 %f209, %rs77;}
	{ cvt.rn.f16x2.f32 %r2528, %f209, %f208; }
	shfl.sync.bfly.b32 	%r384|%p30, %r2528, %r1620, %r1619, %r1621;
	@%p40 bra 	$L__BB25_84;
	{mul.f16x2 %r1633,%r2528,%r2457;
}
	{fma.rn.f16x2 %r2528,%r384,%r2461,%r1633;
}
$L__BB25_84:
	shl.b32 	%r1693, %r353, 3;
	and.b32  	%r1694, %r1693, 56;
	xor.b32  	%r1695, %r1694, %r77;
	shl.b32 	%r1696, %r353, 6;
	add.s32 	%r1697, %r1695, %r1696;
	shl.b32 	%r1703, %r1697, 1;
	add.s32 	%r1704, %r745, %r1703;
	mov.u32 	%r1705, 1;
	mov.u32 	%r1706, 2;
	st.shared.v4.u32 	[%r1704], {%r2525, %r2526, %r2527, %r2528};
	mov.f32 	%f212, 0f00000000;
	{.reg .b16 low;
  cvt.rn.bf16.f32 low, %f212;
  mov.b32 %r1640, {low,low};}
	{ add.bf16x2 %r1641,%r1329,%r1333; }
	{ add.bf16x2 %r1644,%r1337,%r1341; }
	{ add.bf16x2 %r1647,%r1641,%r1644; }
	{fma.rn.bf16x2 %r1650,%r1647,%r1647,%r1640;
}
	{ add.bf16x2 %r1654,%r1330,%r1334; }
	{ add.bf16x2 %r1657,%r1338,%r1342; }
	{ add.bf16x2 %r1660,%r1654,%r1657; }
	{fma.rn.bf16x2 %r1663,%r1660,%r1660,%r1650;
}
	{ add.bf16x2 %r1667,%r1331,%r1335; }
	{ add.bf16x2 %r1670,%r1339,%r1343; }
	{ add.bf16x2 %r1673,%r1667,%r1670; }
	{fma.rn.bf16x2 %r1676,%r1673,%r1673,%r1663;
}
	{ add.bf16x2 %r1680,%r1332,%r1336; }
	{ add.bf16x2 %r1683,%r1340,%r1344; }
	{ add.bf16x2 %r1686,%r1680,%r1683; }
	{fma.rn.bf16x2 %r1689,%r1686,%r1686,%r1676;
}
	add.s32 	%r391, %r5, 56;
	mov.b32 	{%rs78, %rs79}, %r1689;
	{ cvt.f32.bf16 %f213, %rs78;}
	{ cvt.f32.bf16 %f214, %rs79;}
	add.f32 	%f215, %f213, %f214;
	mov.b32 	%r1707, %f215;
	mov.u32 	%r1708, 4127;
	mov.u32 	%r1709, -1;
	shfl.sync.bfly.b32 	%r1710|%p104, %r1707, %r1705, %r1708, %r1709;
	mov.b32 	%f216, %r1710;
	add.f32 	%f217, %f215, %f216;
	mov.b32 	%r1711, %f217;
	shfl.sync.bfly.b32 	%r1712|%p105, %r1711, %r1706, %r1708, %r1709;
	mov.b32 	%f218, %r1712;
	add.f32 	%f219, %f217, %f218;
	mov.b32 	%r1713, %f219;
	mov.u32 	%r1714, 4;
	shfl.sync.bfly.b32 	%r1715|%p106, %r1713, %r1714, %r1708, %r1709;
	mov.b32 	%f220, %r1715;
	add.f32 	%f8, %f219, %f220;
	mov.b32 	%r1716, %f8;
	mov.u32 	%r1717, 8;
	shfl.sync.bfly.b32 	%r392|%p31, %r1716, %r1717, %r1708, %r1709;
	@%p39 bra 	$L__BB25_86;
	mov.b32 	%f222, %r392;
	add.f32 	%f223, %f8, %f222;
	fma.rn.f32 	%f224, %f223, 0f3C000000, 0f3927C5AC;
	rsqrt.approx.f32 	%f221, %f224;
	{  cvt.rn.f16.f32 %rs80, %f221;}
	add.s32 	%r1722, %r577, %r391;
	shr.s32 	%r1723, %r1722, 31;
	shr.u32 	%r1724, %r1723, 26;
	add.s32 	%r1725, %r1722, %r1724;
	and.b32  	%r1726, %r1725, 2147483584;
	sub.s32 	%r1727, %r1722, %r1726;
	shl.b32 	%r1728, %r1727, 1;
	shl.b32 	%r1729, %r3, 7;
	mov.u32 	%r1730, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r1731, %r1730, %r1729;
	add.s32 	%r1732, %r1731, %r1728;
	st.shared.u16 	[%r1732], %rs80;
$L__BB25_86:
	@%p40 bra 	$L__BB25_88;
	ld.global.v4.u32 	{%r2460, %r2459, %r2458, %r2457}, [%rd3+14208];
	ld.global.v4.u32 	{%r2464, %r2463, %r2462, %r2461}, [%rd3+14336];
$L__BB25_88:
	mov.b32 	{%rs81, %rs82}, %r1647;
	{ cvt.f32.bf16 %f225, %rs81;}
	{ cvt.f32.bf16 %f226, %rs82;}
	{ cvt.rn.f16x2.f32 %r2537, %f226, %f225; }
	mov.u32 	%r1742, 4127;
	mov.u32 	%r1743, 4;
	mov.u32 	%r1744, -1;
	shfl.sync.bfly.b32 	%r410|%p32, %r2537, %r1743, %r1742, %r1744;
	@%p40 bra 	$L__BB25_90;
	{mul.f16x2 %r1745,%r2537,%r2460;
}
	{fma.rn.f16x2 %r2537,%r410,%r2464,%r1745;
}
$L__BB25_90:
	mov.b32 	{%rs83, %rs84}, %r1660;
	{ cvt.f32.bf16 %f229, %rs83;}
	{ cvt.f32.bf16 %f230, %rs84;}
	{ cvt.rn.f16x2.f32 %r2538, %f230, %f229; }
	shfl.sync.bfly.b32 	%r414|%p33, %r2538, %r1743, %r1742, %r1744;
	@%p40 bra 	$L__BB25_92;
	{mul.f16x2 %r1756,%r2538,%r2459;
}
	{fma.rn.f16x2 %r2538,%r414,%r2463,%r1756;
}
$L__BB25_92:
	mov.b32 	{%rs85, %rs86}, %r1673;
	{ cvt.f32.bf16 %f233, %rs85;}
	{ cvt.f32.bf16 %f234, %rs86;}
	{ cvt.rn.f16x2.f32 %r2539, %f234, %f233; }
	mov.u32 	%r1764, 4127;
	mov.u32 	%r1765, 4;
	mov.u32 	%r1766, -1;
	shfl.sync.bfly.b32 	%r418|%p34, %r2539, %r1765, %r1764, %r1766;
	@%p40 bra 	$L__BB25_94;
	{mul.f16x2 %r1767,%r2539,%r2458;
}
	{fma.rn.f16x2 %r2539,%r418,%r2462,%r1767;
}
$L__BB25_94:
	mov.b32 	{%rs87, %rs88}, %r1686;
	{ cvt.f32.bf16 %f237, %rs87;}
	{ cvt.f32.bf16 %f238, %rs88;}
	{ cvt.rn.f16x2.f32 %r2540, %f238, %f237; }
	shfl.sync.bfly.b32 	%r422|%p35, %r2540, %r1765, %r1764, %r1766;
	@%p40 bra 	$L__BB25_96;
	{mul.f16x2 %r1778,%r2540,%r2457;
}
	{fma.rn.f16x2 %r2540,%r422,%r2461,%r1778;
}
$L__BB25_96:
	shl.b32 	%r2105, %r391, 3;
	and.b32  	%r2106, %r2105, 56;
	xor.b32  	%r2107, %r2106, %r77;
	shl.b32 	%r2108, %r391, 6;
	add.s32 	%r2109, %r2107, %r2108;
	shl.b32 	%r2115, %r2109, 1;
	add.s32 	%r2116, %r745, %r2115;
	mov.u32 	%r1821, 0;
	st.shared.v4.u32 	[%r2116], {%r2537, %r2538, %r2539, %r2540};
	griddepcontrol.wait;
	bar.sync 	0;
	fence.proxy.async.shared::cta;
	wgmma.fence.sync.aligned;
	cvta.to.global.u64 	%rd111, %rd10;
	shl.b32 	%r2118, %r572, 10;
	add.s32 	%r2119, %r2118, %r2;
	mul.wide.s32 	%rd112, %r2119, 16;
	add.s64 	%rd113, %rd111, %rd112;
	ld.global.v4.u32 	{%r2120, %r2121, %r2122, %r2123}, [%rd113];
	shr.u32 	%r2124, %r743, 4;
	and.b32  	%r2125, %r2124, 16320;
	cvt.u64.u32 	%rd114, %r2125;
	or.b64  	%rd103, %rd114, 4611686293305360384;
	mov.u32 	%r1822, %r1821;
	mov.u32 	%r1823, %r1821;
	mov.u32 	%r1824, %r1821;
	mov.u32 	%r1825, %r1821;
	mov.u32 	%r1826, %r1821;
	mov.u32 	%r1827, %r1821;
	mov.u32 	%r1828, %r1821;
	mov.u32 	%r1829, %r1821;
	mov.u32 	%r1830, %r1821;
	mov.u32 	%r1831, %r1821;
	mov.u32 	%r1832, %r1821;
	mov.u32 	%r1833, %r1821;
	mov.u32 	%r1834, %r1821;
	mov.u32 	%r1835, %r1821;
	mov.u32 	%r1836, %r1821;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2120,%r2121,%r2122,%r2123}, %rd103, 1,1,1,0;
	ld.global.v4.u32 	{%r2126, %r2127, %r2128, %r2129}, [%rd113+2048];
	add.s32 	%r2130, %r743, 32;
	shr.u32 	%r2131, %r2130, 4;
	and.b32  	%r2132, %r2131, 16382;
	cvt.u64.u32 	%rd115, %r2132;
	or.b64  	%rd104, %rd115, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2126,%r2127,%r2128,%r2129}, %rd104, 1,1,1,0;
	ld.global.v4.u32 	{%r2133, %r2134, %r2135, %r2136}, [%rd113+4096];
	add.s32 	%r2137, %r743, 64;
	shr.u32 	%r2138, %r2137, 4;
	and.b32  	%r2139, %r2138, 16380;
	cvt.u64.u32 	%rd116, %r2139;
	or.b64  	%rd105, %rd116, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2133,%r2134,%r2135,%r2136}, %rd105, 1,1,1,0;
	ld.global.v4.u32 	{%r2140, %r2141, %r2142, %r2143}, [%rd113+6144];
	add.s32 	%r2144, %r743, 96;
	shr.u32 	%r2145, %r2144, 4;
	and.b32  	%r2146, %r2145, 16382;
	cvt.u64.u32 	%rd117, %r2146;
	or.b64  	%rd106, %rd117, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2140,%r2141,%r2142,%r2143}, %rd106, 1,1,1,0;
	ld.global.v4.u32 	{%r2147, %r2148, %r2149, %r2150}, [%rd113+8192];
	add.s32 	%r2151, %r743, 8192;
	shr.u32 	%r2152, %r2151, 4;
	and.b32  	%r2153, %r2152, 16320;
	cvt.u64.u32 	%rd118, %r2153;
	or.b64  	%rd107, %rd118, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2147,%r2148,%r2149,%r2150}, %rd107, 1,1,1,0;
	ld.global.v4.u32 	{%r2154, %r2155, %r2156, %r2157}, [%rd113+10240];
	add.s32 	%r2158, %r743, 8224;
	shr.u32 	%r2159, %r2158, 4;
	and.b32  	%r2160, %r2159, 16382;
	cvt.u64.u32 	%rd119, %r2160;
	or.b64  	%rd108, %rd119, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2154,%r2155,%r2156,%r2157}, %rd108, 1,1,1,0;
	ld.global.v4.u32 	{%r2161, %r2162, %r2163, %r2164}, [%rd113+12288];
	add.s32 	%r2165, %r743, 8256;
	shr.u32 	%r2166, %r2165, 4;
	and.b32  	%r2167, %r2166, 16380;
	cvt.u64.u32 	%rd120, %r2167;
	or.b64  	%rd109, %rd120, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2161,%r2162,%r2163,%r2164}, %rd109, 1,1,1,0;
	ld.global.v4.u32 	{%r2168, %r2169, %r2170, %r2171}, [%rd113+14336];
	add.s32 	%r2172, %r743, 8288;
	shr.u32 	%r2173, %r2172, 4;
	and.b32  	%r2174, %r2173, 16382;
	cvt.u64.u32 	%rd121, %r2174;
	or.b64  	%rd110, %rd121, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 {%r1821,%r1822,%r1823,%r1824,%r1825,%r1826,%r1827,%r1828,%r1829,%r1830,%r1831,%r1832,%r1833,%r1834,%r1835,%r1836}, {%r2168,%r2169,%r2170,%r2171}, %rd110, 1,1,1,0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	shl.b32 	%r2179, %r1, 1;
	add.s32 	%r2180, %r577, %r2179;
	shl.b32 	%r2181, %r3, 7;
	mov.u32 	%r2182, _ZZ12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPtE7factors;
	add.s32 	%r2183, %r2182, %r2181;
	shl.b32 	%r2184, %r1, 2;
	add.s32 	%r445, %r2183, %r2184;
	shl.b32 	%r2185, %r572, 3;
	shr.u32 	%r2187, %r573, 27;
	add.s32 	%r2188, %r2, %r2187;
	shr.s32 	%r2189, %r2188, 5;
	shl.b32 	%r2190, %r2189, 1;
	add.s32 	%r433, %r2190, %r2185;
	cvt.s64.s32 	%rd4, %r456;
	cvt.s64.s32 	%rd5, %r2180;
	shr.s32 	%r2191, %r456, 31;
	shr.u32 	%r2192, %r2191, 29;
	add.s32 	%r2193, %r456, %r2192;
	shr.s32 	%r2194, %r2193, 3;
	cvt.s64.s32 	%rd6, %r2194;
	shr.s32 	%r2195, %r2180, 31;
	shr.u32 	%r2196, %r2195, 29;
	add.s32 	%r2197, %r2180, %r2196;
	shr.s32 	%r2198, %r2197, 3;
	cvt.s64.s32 	%rd7, %r2198;
	mov.f32 	%f248, 0f00000000;
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2073, {low,low};}
	{max.f16x2 %r2074,%r1821,%r2073;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2077, {low,low};}
	{max.f16x2 %r2078,%r1823,%r2077;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2081, {low,low};}
	{max.f16x2 %r2082,%r1825,%r2081;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2085, {low,low};}
	{max.f16x2 %r2086,%r1827,%r2085;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2089, {low,low};}
	{max.f16x2 %r2090,%r1829,%r2089;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2093, {low,low};}
	{max.f16x2 %r2094,%r1831,%r2093;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2097, {low,low};}
	{max.f16x2 %r2098,%r1833,%r2097;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f248;
  mov.b32 %r2101, {low,low};}
	{max.f16x2 %r2102,%r1835,%r2101;
}
	and.b32  	%r442, %r1, 16;
	setp.eq.s32 	%p113, %r442, 0;
	selp.b32 	%r443, %r2090, %r2074, %p113;
	selp.b32 	%r444, %r2074, %r2090, %p113;
	setp.eq.s64 	%p114, %rd14, 0;
	@%p114 bra 	$L__BB25_101;
	mov.u32 	%r2443, %tid.x;
	ld.param.u32 	%r2442, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_6];
	shr.s32 	%r2441, %r2443, 31;
	shr.u32 	%r2440, %r2441, 27;
	add.s32 	%r2439, %r2443, %r2440;
	and.b32  	%r2438, %r2439, -32;
	sub.s32 	%r2437, %r2443, %r2438;
	and.b32  	%r2436, %r2437, 3;
	add.s32 	%r2435, %r2442, -1;
	ld.param.u64 	%rd154, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_4];
	cvt.u32.u64 	%r2223, %rd5;
	cvta.to.global.u64 	%rd122, %rd154;
	setp.eq.s32 	%p115, %r2223, %r2435;
	setp.lt.s32 	%p116, %r2223, %r2442;
	mov.u32 	%r2224, 31;
	mov.u32 	%r2225, 16;
	mov.u32 	%r2226, -1;
	shfl.sync.bfly.b32 	%r2201|%p117, %r443, %r2225, %r2224, %r2226;
	{add.f16x2 %r2199,%r444,%r2201;
}
	selp.b32 	%r2227, %r2094, %r2078, %p113;
	selp.b32 	%r2203, %r2078, %r2094, %p113;
	shfl.sync.bfly.b32 	%r2204|%p119, %r2227, %r2225, %r2224, %r2226;
	{add.f16x2 %r2202,%r2203,%r2204;
}
	selp.b32 	%r2228, %r2098, %r2082, %p113;
	selp.b32 	%r2206, %r2082, %r2098, %p113;
	shfl.sync.bfly.b32 	%r2207|%p120, %r2228, %r2225, %r2224, %r2226;
	{add.f16x2 %r2205,%r2206,%r2207;
}
	selp.b32 	%r2229, %r2102, %r2086, %p113;
	selp.b32 	%r2209, %r2086, %r2102, %p113;
	shfl.sync.bfly.b32 	%r2210|%p121, %r2229, %r2225, %r2224, %r2226;
	{add.f16x2 %r2208,%r2209,%r2210;
}
	and.b32  	%r446, %r2437, 8;
	mov.u32 	%r2230, 8;
	setp.eq.s32 	%p122, %r446, 0;
	selp.b32 	%r2231, %r2205, %r2199, %p122;
	selp.b32 	%r2212, %r2199, %r2205, %p122;
	shfl.sync.bfly.b32 	%r2213|%p123, %r2231, %r2230, %r2224, %r2226;
	{add.f16x2 %r2211,%r2212,%r2213;
}
	selp.b32 	%r2232, %r2208, %r2202, %p122;
	selp.b32 	%r2215, %r2202, %r2208, %p122;
	shfl.sync.bfly.b32 	%r2216|%p124, %r2232, %r2230, %r2224, %r2226;
	{add.f16x2 %r2214,%r2215,%r2216;
}
	and.b32  	%r447, %r2437, 4;
	mov.u32 	%r2233, 4;
	setp.eq.s32 	%p125, %r447, 0;
	selp.b32 	%r2234, %r2214, %r2211, %p125;
	selp.b32 	%r2218, %r2211, %r2214, %p125;
	shfl.sync.bfly.b32 	%r2219|%p126, %r2234, %r2233, %r2224, %r2226;
	{add.f16x2 %r2217,%r2218,%r2219;
}
	ld.shared.u32 	%r2222, [%r445];
	{mul.f16x2 %r2220,%r2217,%r2222;
}
	selp.b32 	%r2235, %r2220, 0, %p116;
	and.b32  	%r2236, %r2235, 65535;
	cvt.s64.s32 	%rd8, %r433;
	mul.lo.s64 	%rd123, %rd8, %rd4;
	add.s64 	%rd124, %rd123, %rd5;
	shl.b64 	%rd125, %rd124, 1;
	add.s64 	%rd126, %rd122, %rd125;
	st.global.u16 	[%rd126], %r2235;
	shr.u32 	%r2237, %r2235, 16;
	selp.b32 	%r2238, 0, %r2237, %p115;
	st.global.u16 	[%rd126+2], %r2238;
	max.u32 	%r2239, %r2236, %r2238;
	mov.u32 	%r2240, 1;
	shfl.sync.bfly.b32 	%r2241|%p127, %r2239, %r2240, %r2224, %r2226;
	max.u32 	%r2242, %r2239, %r2241;
	mov.u32 	%r2243, 2;
	shfl.sync.bfly.b32 	%r2244|%p128, %r2242, %r2243, %r2224, %r2226;
	max.u32 	%r448, %r2242, %r2244;
	setp.ne.s32 	%p129, %r2436, 0;
	@%p129 bra 	$L__BB25_99;
	ld.param.u64 	%rd156, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_8];
	mul.lo.s64 	%rd127, %rd8, %rd6;
	add.s64 	%rd128, %rd127, %rd7;
	cvta.to.global.u64 	%rd129, %rd156;
	shl.b64 	%rd130, %rd128, 1;
	add.s64 	%rd131, %rd129, %rd130;
	st.global.u16 	[%rd131], %r448;
$L__BB25_99:
	mov.f32 	%f256, 0f00000000;
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2245, {low,low};}
	{max.f16x2 %r2246,%r1822,%r2245;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2249, {low,low};}
	{max.f16x2 %r2250,%r1824,%r2249;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2253, {low,low};}
	{max.f16x2 %r2254,%r1826,%r2253;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2257, {low,low};}
	{max.f16x2 %r2258,%r1828,%r2257;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2261, {low,low};}
	{max.f16x2 %r2262,%r1830,%r2261;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2265, {low,low};}
	{max.f16x2 %r2266,%r1832,%r2265;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2269, {low,low};}
	{max.f16x2 %r2270,%r1834,%r2269;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f256;
  mov.b32 %r2273, {low,low};}
	{max.f16x2 %r2274,%r1836,%r2273;
}
	selp.b32 	%r2302, %r2262, %r2246, %p113;
	selp.b32 	%r2278, %r2246, %r2262, %p113;
	shfl.sync.bfly.b32 	%r2279|%p133, %r2302, %r2225, %r2224, %r2226;
	{add.f16x2 %r2277,%r2278,%r2279;
}
	selp.b32 	%r2306, %r2266, %r2250, %p113;
	selp.b32 	%r2281, %r2250, %r2266, %p113;
	shfl.sync.bfly.b32 	%r2282|%p134, %r2306, %r2225, %r2224, %r2226;
	{add.f16x2 %r2280,%r2281,%r2282;
}
	selp.b32 	%r2307, %r2270, %r2254, %p113;
	selp.b32 	%r2284, %r2254, %r2270, %p113;
	shfl.sync.bfly.b32 	%r2285|%p135, %r2307, %r2225, %r2224, %r2226;
	{add.f16x2 %r2283,%r2284,%r2285;
}
	selp.b32 	%r2308, %r2274, %r2258, %p113;
	selp.b32 	%r2287, %r2258, %r2274, %p113;
	shfl.sync.bfly.b32 	%r2288|%p136, %r2308, %r2225, %r2224, %r2226;
	{add.f16x2 %r2286,%r2287,%r2288;
}
	selp.b32 	%r2309, %r2283, %r2277, %p122;
	selp.b32 	%r2290, %r2277, %r2283, %p122;
	shfl.sync.bfly.b32 	%r2291|%p138, %r2309, %r2230, %r2224, %r2226;
	{add.f16x2 %r2289,%r2290,%r2291;
}
	selp.b32 	%r2311, %r2286, %r2280, %p122;
	selp.b32 	%r2293, %r2280, %r2286, %p122;
	shfl.sync.bfly.b32 	%r2294|%p139, %r2311, %r2230, %r2224, %r2226;
	{add.f16x2 %r2292,%r2293,%r2294;
}
	selp.b32 	%r2312, %r2292, %r2289, %p125;
	selp.b32 	%r2296, %r2289, %r2292, %p125;
	shfl.sync.bfly.b32 	%r2297|%p141, %r2312, %r2233, %r2224, %r2226;
	{add.f16x2 %r2295,%r2296,%r2297;
}
	ld.shared.u32 	%r2300, [%r445];
	{mul.f16x2 %r2298,%r2295,%r2300;
}
	selp.b32 	%r2314, %r2298, 0, %p116;
	and.b32  	%r2315, %r2314, 65535;
	add.s32 	%r2316, %r433, 1;
	cvt.s64.s32 	%rd9, %r2316;
	mul.lo.s64 	%rd133, %rd9, %rd4;
	add.s64 	%rd134, %rd133, %rd5;
	shl.b64 	%rd135, %rd134, 1;
	add.s64 	%rd136, %rd122, %rd135;
	st.global.u16 	[%rd136], %r2314;
	shr.u32 	%r2318, %r2314, 16;
	selp.b32 	%r2319, 0, %r2318, %p115;
	st.global.u16 	[%rd136+2], %r2319;
	max.u32 	%r2320, %r2315, %r2319;
	shfl.sync.bfly.b32 	%r2321|%p142, %r2320, %r2240, %r2224, %r2226;
	max.u32 	%r2322, %r2320, %r2321;
	shfl.sync.bfly.b32 	%r2324|%p143, %r2322, %r2243, %r2224, %r2226;
	max.u32 	%r449, %r2322, %r2324;
	@%p129 bra 	$L__BB25_105;
	ld.param.u64 	%rd155, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_8];
	mul.lo.s64 	%rd137, %rd9, %rd6;
	add.s64 	%rd138, %rd137, %rd7;
	cvta.to.global.u64 	%rd139, %rd155;
	shl.b64 	%rd140, %rd138, 1;
	add.s64 	%rd141, %rd139, %rd140;
	st.global.u16 	[%rd141], %r449;
	bra.uni 	$L__BB25_105;
$L__BB25_101:
	ld.param.u32 	%r2444, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_6];
	cvt.u32.u64 	%r2349, %rd5;
	setp.ge.s32 	%p145, %r2349, %r2444;
	mov.u32 	%r2350, 31;
	mov.u32 	%r2351, 16;
	mov.u32 	%r2352, -1;
	shfl.sync.bfly.b32 	%r2327|%p146, %r443, %r2351, %r2350, %r2352;
	{add.f16x2 %r2325,%r444,%r2327;
}
	selp.b32 	%r2353, %r2094, %r2078, %p113;
	selp.b32 	%r2329, %r2078, %r2094, %p113;
	shfl.sync.bfly.b32 	%r2330|%p148, %r2353, %r2351, %r2350, %r2352;
	{add.f16x2 %r2328,%r2329,%r2330;
}
	selp.b32 	%r2354, %r2098, %r2082, %p113;
	selp.b32 	%r2332, %r2082, %r2098, %p113;
	shfl.sync.bfly.b32 	%r2333|%p149, %r2354, %r2351, %r2350, %r2352;
	{add.f16x2 %r2331,%r2332,%r2333;
}
	selp.b32 	%r2355, %r2102, %r2086, %p113;
	selp.b32 	%r2335, %r2086, %r2102, %p113;
	shfl.sync.bfly.b32 	%r2336|%p150, %r2355, %r2351, %r2350, %r2352;
	{add.f16x2 %r2334,%r2335,%r2336;
}
	and.b32  	%r450, %r1, 8;
	mov.u32 	%r2356, 8;
	setp.eq.s32 	%p151, %r450, 0;
	selp.b32 	%r2357, %r2331, %r2325, %p151;
	selp.b32 	%r2338, %r2325, %r2331, %p151;
	shfl.sync.bfly.b32 	%r2339|%p152, %r2357, %r2356, %r2350, %r2352;
	{add.f16x2 %r2337,%r2338,%r2339;
}
	selp.b32 	%r2358, %r2334, %r2328, %p151;
	selp.b32 	%r2341, %r2328, %r2334, %p151;
	shfl.sync.bfly.b32 	%r2342|%p153, %r2358, %r2356, %r2350, %r2352;
	{add.f16x2 %r2340,%r2341,%r2342;
}
	and.b32  	%r451, %r1, 4;
	mov.u32 	%r2359, 4;
	setp.eq.s32 	%p154, %r451, 0;
	selp.b32 	%r2360, %r2340, %r2337, %p154;
	selp.b32 	%r2344, %r2337, %r2340, %p154;
	shfl.sync.bfly.b32 	%r2345|%p155, %r2360, %r2359, %r2350, %r2352;
	{add.f16x2 %r2343,%r2344,%r2345;
}
	ld.shared.u32 	%r2348, [%r445];
	{mul.f16x2 %r2346,%r2343,%r2348;
}
	@%p145 bra 	$L__BB25_103;
	ld.param.u64 	%rd158, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_4];
	cvt.s64.s32 	%rd142, %r433;
	mul.lo.s64 	%rd143, %rd142, %rd4;
	add.s64 	%rd144, %rd143, %rd5;
	cvta.to.global.u64 	%rd145, %rd158;
	shl.b64 	%rd146, %rd144, 2;
	add.s64 	%rd147, %rd145, %rd146;
	{.reg .f16 low,high;
  mov.b32 {low,high},%r2346;
  cvt.f32.f16 %f258, high;}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r2346;
  cvt.f32.f16 %f257, low;}
	st.global.v2.f32 	[%rd147], {%f257, %f258};
$L__BB25_103:
	mov.f32 	%f266, 0f00000000;
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2363, {low,low};}
	{max.f16x2 %r2364,%r1822,%r2363;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2367, {low,low};}
	{max.f16x2 %r2368,%r1824,%r2367;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2371, {low,low};}
	{max.f16x2 %r2372,%r1826,%r2371;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2375, {low,low};}
	{max.f16x2 %r2376,%r1828,%r2375;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2379, {low,low};}
	{max.f16x2 %r2380,%r1830,%r2379;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2383, {low,low};}
	{max.f16x2 %r2384,%r1832,%r2383;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2387, {low,low};}
	{max.f16x2 %r2388,%r1834,%r2387;
}
	{.reg .f16 low;
  cvt.rn.f16.f32 low, %f266;
  mov.b32 %r2391, {low,low};}
	{max.f16x2 %r2392,%r1836,%r2391;
}
	selp.b32 	%r2420, %r2380, %r2364, %p113;
	selp.b32 	%r2396, %r2364, %r2380, %p113;
	shfl.sync.bfly.b32 	%r2397|%p158, %r2420, %r2351, %r2350, %r2352;
	{add.f16x2 %r2395,%r2396,%r2397;
}
	selp.b32 	%r2424, %r2384, %r2368, %p113;
	selp.b32 	%r2399, %r2368, %r2384, %p113;
	shfl.sync.bfly.b32 	%r2400|%p159, %r2424, %r2351, %r2350, %r2352;
	{add.f16x2 %r2398,%r2399,%r2400;
}
	selp.b32 	%r2425, %r2388, %r2372, %p113;
	selp.b32 	%r2402, %r2372, %r2388, %p113;
	shfl.sync.bfly.b32 	%r2403|%p160, %r2425, %r2351, %r2350, %r2352;
	{add.f16x2 %r2401,%r2402,%r2403;
}
	selp.b32 	%r2426, %r2392, %r2376, %p113;
	selp.b32 	%r2405, %r2376, %r2392, %p113;
	shfl.sync.bfly.b32 	%r2406|%p161, %r2426, %r2351, %r2350, %r2352;
	{add.f16x2 %r2404,%r2405,%r2406;
}
	selp.b32 	%r2427, %r2401, %r2395, %p151;
	selp.b32 	%r2408, %r2395, %r2401, %p151;
	shfl.sync.bfly.b32 	%r2409|%p163, %r2427, %r2356, %r2350, %r2352;
	{add.f16x2 %r2407,%r2408,%r2409;
}
	selp.b32 	%r2429, %r2404, %r2398, %p151;
	selp.b32 	%r2411, %r2398, %r2404, %p151;
	shfl.sync.bfly.b32 	%r2412|%p164, %r2429, %r2356, %r2350, %r2352;
	{add.f16x2 %r2410,%r2411,%r2412;
}
	selp.b32 	%r2430, %r2410, %r2407, %p154;
	selp.b32 	%r2414, %r2407, %r2410, %p154;
	shfl.sync.bfly.b32 	%r2415|%p166, %r2430, %r2359, %r2350, %r2352;
	{add.f16x2 %r2413,%r2414,%r2415;
}
	ld.shared.u32 	%r2418, [%r445];
	{mul.f16x2 %r2416,%r2413,%r2418;
}
	@%p145 bra 	$L__BB25_105;
	ld.param.u64 	%rd157, [_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt_param_4];
	add.s32 	%r2434, %r433, 1;
	cvt.s64.s32 	%rd148, %r2434;
	mul.lo.s64 	%rd149, %rd148, %rd4;
	add.s64 	%rd150, %rd149, %rd5;
	cvta.to.global.u64 	%rd151, %rd157;
	shl.b64 	%rd152, %rd150, 2;
	add.s64 	%rd153, %rd151, %rd152;
	{.reg .f16 low,high;
  mov.b32 {low,high},%r2416;
  cvt.f32.f16 %f268, high;}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r2416;
  cvt.f32.f16 %f267, low;}
	st.global.v2.f32 	[%rd153], {%f267, %f268};
$L__BB25_105:
	ret;
}
.visible .entry _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi(
	.param .align 128 .b8 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_0[128],
	.param .align 128 .b8 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_1[128],
	.param .align 128 .b8 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_2[128],
	.param .align 128 .b8 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_3[128],
	.param .u64 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_4,
	.param .u64 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_5,
	.param .u64 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_6,
	.param .u64 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_7,
	.param .u32 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_8,
	.param .u32 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_9,
	.param .u32 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_10,
	.param .u32 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_11,
	.param .u64 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_12,
	.param .u64 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_13,
	.param .u64 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_14,
	.param .u32 _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_15
)
{
	.reg .pred 	%p<188>;
	.reg .b16 	%rs<203>;
	.reg .f32 	%f<4935>;
	.reg .b32 	%r<768>;
	.reg .b64 	%rd<194>;
	.shared .align 8 .b8 _ZZ7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfiE4bars[24];
	mov.b64 	%rd10, _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_0;
	mov.b64 	%rd11, _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_1;
	mov.b64 	%rd12, _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_2;
	mov.b64 	%rd13, _Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_3;
	ld.param.u32 	%r23, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_8];
	ld.param.u32 	%r25, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_10];
	ld.param.u64 	%rd19, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_13];
	ld.param.u32 	%r27, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_15];
	cvta.to.global.u64 	%rd3, %rd19;
	mov.u32 	%r1, %tid.x;
	sub.s32 	%r28, %r23, %r25;
	shr.s32 	%r29, %r28, 31;
	shr.u32 	%r30, %r29, 26;
	add.s32 	%r31, %r28, %r30;
	shr.s32 	%r32, %r31, 6;
	shl.b32 	%r2, %r32, 3;
	mov.u32 	%r33, %ctaid.x;
	add.s32 	%r3, %r33, %r27;
	setp.ge.s32 	%p3, %r3, %r2;
	@%p3 bra 	$L__BB30_2;
	bra.uni 	$L__BB30_1;
$L__BB30_2:
	sub.s32 	%r42, %r3, %r2;
	shl.b32 	%r765, %r42, 6;
	mov.u32 	%r766, 0;
	bra.uni 	$L__BB30_3;
$L__BB30_1:
	shr.s32 	%r34, %r3, 31;
	shr.u32 	%r35, %r34, 29;
	add.s32 	%r36, %r3, %r35;
	shl.b32 	%r37, %r36, 3;
	and.b32  	%r38, %r37, -64;
	add.s32 	%r765, %r38, %r25;
	and.b32  	%r39, %r36, 33554424;
	sub.s32 	%r40, %r3, %r39;
	shl.b32 	%r766, %r40, 7;
$L__BB30_3:
	selp.b64 	%rd20, %rd11, %rd10, %p3;
	selp.b64 	%rd21, %rd13, %rd12, %p3;
	setp.ne.s32 	%p5, %r1, 0;
	@%p5 bra 	$L__BB30_5;
	mov.u32 	%r43, _ZZ7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfiE4bars;
	mbarrier.init.shared::cta.b64 [%r43],1;
	add.s32 	%r44, %r43, 8;
	mbarrier.init.shared::cta.b64 [%r44],1;
	add.s32 	%r45, %r43, 16;
	mbarrier.init.shared::cta.b64 [%r45],1;
	fence.proxy.async.shared::cta;
$L__BB30_5:
	bar.sync 	0;
	wgmma.fence.sync.aligned;
	mov.u32 	%r767, 0;
	mov.f32 	%f4803, 0f00000000;
	mov.u32 	%r61, _ZZ7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfiE4bars;
	mov.u32 	%r62, buf;
	cvta.param.u64 	%rd22, %rd20;
	cvta.param.u64 	%rd23, %rd21;
	mov.f32 	%f4804, %f4803;
	mov.f32 	%f4805, %f4803;
	mov.f32 	%f4806, %f4803;
	mov.f32 	%f4807, %f4803;
	mov.f32 	%f4808, %f4803;
	mov.f32 	%f4809, %f4803;
	mov.f32 	%f4810, %f4803;
	mov.f32 	%f4811, %f4803;
	mov.f32 	%f4812, %f4803;
	mov.f32 	%f4813, %f4803;
	mov.f32 	%f4814, %f4803;
	mov.f32 	%f4815, %f4803;
	mov.f32 	%f4816, %f4803;
	mov.f32 	%f4817, %f4803;
	mov.f32 	%f4818, %f4803;
	mov.f32 	%f4819, %f4803;
	mov.f32 	%f4820, %f4803;
	mov.f32 	%f4821, %f4803;
	mov.f32 	%f4822, %f4803;
	mov.f32 	%f4823, %f4803;
	mov.f32 	%f4824, %f4803;
	mov.f32 	%f4825, %f4803;
	mov.f32 	%f4826, %f4803;
	mov.f32 	%f4827, %f4803;
	mov.f32 	%f4828, %f4803;
	mov.f32 	%f4829, %f4803;
	mov.f32 	%f4830, %f4803;
	mov.f32 	%f4831, %f4803;
	mov.f32 	%f4832, %f4803;
	mov.f32 	%f4833, %f4803;
	mov.f32 	%f4834, %f4803;
	mov.f32 	%f4835, %f4803;
	mov.f32 	%f4836, %f4803;
	mov.f32 	%f4837, %f4803;
	mov.f32 	%f4838, %f4803;
	mov.f32 	%f4839, %f4803;
	mov.f32 	%f4840, %f4803;
	mov.f32 	%f4841, %f4803;
	mov.f32 	%f4842, %f4803;
	mov.f32 	%f4843, %f4803;
	mov.f32 	%f4844, %f4803;
	mov.f32 	%f4845, %f4803;
	mov.f32 	%f4846, %f4803;
	mov.f32 	%f4847, %f4803;
	mov.f32 	%f4848, %f4803;
	mov.f32 	%f4849, %f4803;
	mov.f32 	%f4850, %f4803;
	mov.f32 	%f4851, %f4803;
	mov.f32 	%f4852, %f4803;
	mov.f32 	%f4853, %f4803;
	mov.f32 	%f4854, %f4803;
	mov.f32 	%f4855, %f4803;
	mov.f32 	%f4856, %f4803;
	mov.f32 	%f4857, %f4803;
	mov.f32 	%f4858, %f4803;
	mov.f32 	%f4859, %f4803;
	mov.f32 	%f4860, %f4803;
	mov.f32 	%f4861, %f4803;
	mov.f32 	%f4862, %f4803;
	mov.f32 	%f4863, %f4803;
	mov.f32 	%f4864, %f4803;
	mov.f32 	%f4865, %f4803;
	mov.f32 	%f4866, %f4803;
	bra.uni 	$L__BB30_6;
$L__BB30_13:
	mul.wide.u32 	%rd50, %r767, -1431655765;
	shr.u64 	%rd51, %rd50, 33;
	cvt.u32.u64 	%r116, %rd51;
	mul.lo.s32 	%r117, %r116, 3;
	sub.s32 	%r118, %r767, %r117;
	and.b32  	%r115, %r116, 1;
	shl.b32 	%r119, %r118, 3;
	add.s32 	%r114, %r61, %r119;
	{ .reg .pred p; L_W: mbarrier.try_wait.parity.shared::cta.b64 p,[%r114],%r115; @!p bra.uni L_W; }
	mad.lo.s32 	%r122, %r118, 24576, %r62;
	shr.u32 	%r123, %r122, 4;
	and.b32  	%r124, %r123, 16320;
	cvt.u64.u32 	%rd52, %r124;
	or.b64  	%rd42, %rd52, 4611686293305360384;
	add.s32 	%r125, %r122, 8192;
	shr.u32 	%r126, %r125, 4;
	and.b32  	%r127, %r126, 16320;
	cvt.u64.u32 	%rd53, %r127;
	or.b64  	%rd43, %rd53, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd42, %rd43, 1, 1, 1, 0, 0;
	add.s32 	%r128, %r122, 32;
	shr.u32 	%r129, %r128, 4;
	and.b32  	%r130, %r129, 16382;
	cvt.u64.u32 	%rd54, %r130;
	or.b64  	%rd44, %rd54, 4611686293305360384;
	add.s32 	%r131, %r122, 8224;
	shr.u32 	%r132, %r131, 4;
	and.b32  	%r133, %r132, 16382;
	cvt.u64.u32 	%rd55, %r133;
	or.b64  	%rd45, %rd55, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd44, %rd45, 1, 1, 1, 0, 0;
	add.s32 	%r134, %r122, 64;
	shr.u32 	%r135, %r134, 4;
	and.b32  	%r136, %r135, 16380;
	cvt.u64.u32 	%rd56, %r136;
	or.b64  	%rd46, %rd56, 4611686293305360384;
	add.s32 	%r137, %r122, 8256;
	shr.u32 	%r138, %r137, 4;
	and.b32  	%r139, %r138, 16380;
	cvt.u64.u32 	%rd57, %r139;
	or.b64  	%rd47, %rd57, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd46, %rd47, 1, 1, 1, 0, 0;
	add.s32 	%r140, %r122, 96;
	shr.u32 	%r141, %r140, 4;
	and.b32  	%r142, %r141, 16382;
	cvt.u64.u32 	%rd58, %r142;
	or.b64  	%rd48, %rd58, 4611686293305360384;
	add.s32 	%r143, %r122, 8288;
	shr.u32 	%r144, %r143, 4;
	and.b32  	%r145, %r144, 16382;
	cvt.u64.u32 	%rd59, %r145;
	or.b64  	%rd49, %rd59, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd48, %rd49, 1, 1, 1, 0, 0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 1;
	bar.sync 	0;
	add.s32 	%r767, %r767, 2;
$L__BB30_6:
	setp.eq.s32 	%p6, %r767, 48;
	or.pred  	%p8, %p5, %p6;
	@%p8 bra 	$L__BB30_8;
	cvt.u16.u32 	%rs1, %r767;
	and.b16  	%rs2, %rs1, 255;
	mul.wide.u16 	%r57, %rs2, -21845;
	shr.u32 	%r58, %r57, 17;
	cvt.u16.u32 	%rs3, %r58;
	mul.lo.s16 	%rs4, %rs3, 3;
	sub.s16 	%rs5, %rs2, %rs4;
	cvt.u32.u16 	%r59, %rs5;
	mul.wide.u16 	%r60, %rs5, 8;
	add.s32 	%r56, %r61, %r60;
	mov.u32 	%r48, 24576;
	mbarrier.arrive.expect_tx.shared::cta.b64 _,[%r56],%r48;
	mad.lo.s32 	%r49, %r59, 24576, %r62;
	shl.b32 	%r54, %r767, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r49],[%rd22,{%r54,%r765}],[%r56];
	add.s32 	%r53, %r49, 8192;
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r53],[%rd23,{%r54,%r766}],[%r56];
$L__BB30_8:
	setp.eq.s32 	%p9, %r767, 0;
	@%p9 bra 	$L__BB30_10;
	add.s32 	%r65, %r767, -1;
	mul.hi.s32 	%r66, %r65, 1431655766;
	shr.u32 	%r67, %r66, 31;
	add.s32 	%r68, %r66, %r67;
	mul.lo.s32 	%r69, %r68, 3;
	sub.s32 	%r70, %r65, %r69;
	and.b32  	%r64, %r68, 1;
	shl.b32 	%r71, %r70, 3;
	add.s32 	%r63, %r61, %r71;
	{ .reg .pred p; L_W: mbarrier.try_wait.parity.shared::cta.b64 p,[%r63],%r64; @!p bra.uni L_W; }
	mad.lo.s32 	%r74, %r70, 24576, %r62;
	shr.u32 	%r75, %r74, 4;
	and.b32  	%r76, %r75, 16320;
	cvt.u64.u32 	%rd32, %r76;
	or.b64  	%rd24, %rd32, 4611686293305360384;
	add.s32 	%r77, %r74, 8192;
	shr.u32 	%r78, %r77, 4;
	and.b32  	%r79, %r78, 16320;
	cvt.u64.u32 	%rd33, %r79;
	or.b64  	%rd25, %rd33, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd24, %rd25, 1, 1, 1, 0, 0;
	add.s32 	%r80, %r74, 32;
	shr.u32 	%r81, %r80, 4;
	and.b32  	%r82, %r81, 16382;
	cvt.u64.u32 	%rd34, %r82;
	or.b64  	%rd26, %rd34, 4611686293305360384;
	add.s32 	%r83, %r74, 8224;
	shr.u32 	%r84, %r83, 4;
	and.b32  	%r85, %r84, 16382;
	cvt.u64.u32 	%rd35, %r85;
	or.b64  	%rd27, %rd35, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd26, %rd27, 1, 1, 1, 0, 0;
	add.s32 	%r86, %r74, 64;
	shr.u32 	%r87, %r86, 4;
	and.b32  	%r88, %r87, 16380;
	cvt.u64.u32 	%rd36, %r88;
	or.b64  	%rd28, %rd36, 4611686293305360384;
	add.s32 	%r89, %r74, 8256;
	shr.u32 	%r90, %r89, 4;
	and.b32  	%r91, %r90, 16380;
	cvt.u64.u32 	%rd37, %r91;
	or.b64  	%rd29, %rd37, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd28, %rd29, 1, 1, 1, 0, 0;
	add.s32 	%r92, %r74, 96;
	shr.u32 	%r93, %r92, 4;
	and.b32  	%r94, %r93, 16382;
	cvt.u64.u32 	%rd38, %r94;
	or.b64  	%rd30, %rd38, 4611686293305360384;
	add.s32 	%r95, %r74, 8288;
	shr.u32 	%r96, %r95, 4;
	and.b32  	%r97, %r96, 16382;
	cvt.u64.u32 	%rd39, %r97;
	or.b64  	%rd31, %rd39, 4611686293305360384;
	wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f4866,%f4865,%f4864,%f4863,%f4862,%f4861,%f4860,%f4859,%f4858,%f4857,%f4856,%f4855,%f4854,%f4853,%f4852,%f4851,%f4850,%f4849,%f4848,%f4847,%f4846,%f4845,%f4844,%f4843,%f4842,%f4841,%f4840,%f4839,%f4838,%f4837,%f4836,%f4835,%f4834,%f4833,%f4832,%f4831,%f4830,%f4829,%f4828,%f4827,%f4826,%f4825,%f4824,%f4823,%f4822,%f4821,%f4820,%f4819,%f4818,%f4817,%f4816,%f4815,%f4814,%f4813,%f4812,%f4811,%f4810,%f4809,%f4808,%f4807,%f4806,%f4805,%f4804,%f4803}, %rd30, %rd31, 1, 1, 1, 0, 0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 1;
	bar.sync 	0;
$L__BB30_10:
	add.s32 	%r10, %r767, 1;
	setp.eq.s32 	%p10, %r10, 49;
	@%p10 bra 	$L__BB30_14;
	@%p5 bra 	$L__BB30_13;
	cvt.u16.u32 	%rs6, %r10;
	and.b16  	%rs7, %rs6, 255;
	mul.wide.u16 	%r108, %rs7, -21845;
	shr.u32 	%r109, %r108, 17;
	cvt.u16.u32 	%rs8, %r109;
	mul.lo.s16 	%rs9, %rs8, 3;
	sub.s16 	%rs10, %rs7, %rs9;
	cvt.u32.u16 	%r110, %rs10;
	mul.wide.u16 	%r111, %rs10, 8;
	add.s32 	%r107, %r61, %r111;
	mov.u32 	%r99, 24576;
	mbarrier.arrive.expect_tx.shared::cta.b64 _,[%r107],%r99;
	mad.lo.s32 	%r100, %r110, 24576, %r62;
	shl.b32 	%r105, %r10, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r100],[%rd22,{%r105,%r765}],[%r107];
	add.s32 	%r104, %r100, 8192;
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r104],[%rd23,{%r105,%r766}],[%r107];
	bra.uni 	$L__BB30_13;
$L__BB30_14:
	mov.u32 	%r754, %tid.x;
	wgmma.wait_group.sync.aligned 0;
	shr.s32 	%r146, %r754, 31;
	shr.u32 	%r147, %r146, 27;
	add.s32 	%r148, %r754, %r147;
	shr.s32 	%r149, %r148, 5;
	shl.b32 	%r150, %r149, 4;
	and.b32  	%r151, %r148, -32;
	sub.s32 	%r152, %r754, %r151;
	shr.s32 	%r153, %r152, 31;
	shr.u32 	%r154, %r153, 30;
	add.s32 	%r155, %r152, %r154;
	shr.s32 	%r156, %r155, 2;
	shr.u32 	%r157, %r146, 30;
	add.s32 	%r158, %r754, %r157;
	and.b32  	%r159, %r158, 2147483644;
	sub.s32 	%r160, %r754, %r159;
	shl.b32 	%r12, %r160, 1;
	and.b32  	%r13, %r754, 3;
	add.s32 	%r161, %r156, %r150;
	add.s32 	%r14, %r161, %r765;
	@%p3 bra 	$L__BB30_16;
	bra.uni 	$L__BB30_15;
$L__BB30_16:
	{  cvt.rn.bf16.f32 %rs11, %f4866;}
	{ cvt.f32.bf16 %f4866, %rs11;}
	fma.rn.f32 	%f1710, %f4866, %f4866, 0f00000000;
	{  cvt.rn.bf16.f32 %rs13, %f4865;}
	{ cvt.f32.bf16 %f4865, %rs13;}
	fma.rn.f32 	%f1711, %f4865, %f4865, %f1710;
	{  cvt.rn.bf16.f32 %rs15, %f4862;}
	{ cvt.f32.bf16 %f4862, %rs15;}
	fma.rn.f32 	%f1712, %f4862, %f4862, %f1711;
	{  cvt.rn.bf16.f32 %rs17, %f4861;}
	{ cvt.f32.bf16 %f4861, %rs17;}
	fma.rn.f32 	%f1713, %f4861, %f4861, %f1712;
	{  cvt.rn.bf16.f32 %rs19, %f4858;}
	{ cvt.f32.bf16 %f4858, %rs19;}
	fma.rn.f32 	%f1714, %f4858, %f4858, %f1713;
	{  cvt.rn.bf16.f32 %rs21, %f4857;}
	{ cvt.f32.bf16 %f4857, %rs21;}
	fma.rn.f32 	%f1715, %f4857, %f4857, %f1714;
	{  cvt.rn.bf16.f32 %rs23, %f4854;}
	{ cvt.f32.bf16 %f4854, %rs23;}
	fma.rn.f32 	%f1716, %f4854, %f4854, %f1715;
	{  cvt.rn.bf16.f32 %rs25, %f4853;}
	{ cvt.f32.bf16 %f4853, %rs25;}
	fma.rn.f32 	%f1717, %f4853, %f4853, %f1716;
	{  cvt.rn.bf16.f32 %rs27, %f4850;}
	{ cvt.f32.bf16 %f4850, %rs27;}
	fma.rn.f32 	%f1718, %f4850, %f4850, %f1717;
	{  cvt.rn.bf16.f32 %rs29, %f4849;}
	{ cvt.f32.bf16 %f4849, %rs29;}
	fma.rn.f32 	%f1719, %f4849, %f4849, %f1718;
	{  cvt.rn.bf16.f32 %rs31, %f4846;}
	{ cvt.f32.bf16 %f4846, %rs31;}
	fma.rn.f32 	%f1720, %f4846, %f4846, %f1719;
	{  cvt.rn.bf16.f32 %rs33, %f4845;}
	{ cvt.f32.bf16 %f4845, %rs33;}
	fma.rn.f32 	%f1721, %f4845, %f4845, %f1720;
	{  cvt.rn.bf16.f32 %rs35, %f4842;}
	{ cvt.f32.bf16 %f4842, %rs35;}
	fma.rn.f32 	%f1722, %f4842, %f4842, %f1721;
	{  cvt.rn.bf16.f32 %rs37, %f4841;}
	{ cvt.f32.bf16 %f4841, %rs37;}
	fma.rn.f32 	%f1723, %f4841, %f4841, %f1722;
	{  cvt.rn.bf16.f32 %rs39, %f4838;}
	{ cvt.f32.bf16 %f4838, %rs39;}
	fma.rn.f32 	%f1724, %f4838, %f4838, %f1723;
	{  cvt.rn.bf16.f32 %rs41, %f4837;}
	{ cvt.f32.bf16 %f4837, %rs41;}
	fma.rn.f32 	%f1725, %f4837, %f4837, %f1724;
	{  cvt.rn.bf16.f32 %rs43, %f4834;}
	{ cvt.f32.bf16 %f4834, %rs43;}
	fma.rn.f32 	%f1726, %f4834, %f4834, %f1725;
	{  cvt.rn.bf16.f32 %rs45, %f4833;}
	{ cvt.f32.bf16 %f4833, %rs45;}
	fma.rn.f32 	%f1727, %f4833, %f4833, %f1726;
	{  cvt.rn.bf16.f32 %rs47, %f4830;}
	{ cvt.f32.bf16 %f4830, %rs47;}
	fma.rn.f32 	%f1728, %f4830, %f4830, %f1727;
	{  cvt.rn.bf16.f32 %rs49, %f4829;}
	{ cvt.f32.bf16 %f4829, %rs49;}
	fma.rn.f32 	%f1729, %f4829, %f4829, %f1728;
	{  cvt.rn.bf16.f32 %rs51, %f4826;}
	{ cvt.f32.bf16 %f4826, %rs51;}
	fma.rn.f32 	%f1730, %f4826, %f4826, %f1729;
	{  cvt.rn.bf16.f32 %rs53, %f4825;}
	{ cvt.f32.bf16 %f4825, %rs53;}
	fma.rn.f32 	%f1731, %f4825, %f4825, %f1730;
	{  cvt.rn.bf16.f32 %rs55, %f4822;}
	{ cvt.f32.bf16 %f4822, %rs55;}
	fma.rn.f32 	%f1732, %f4822, %f4822, %f1731;
	{  cvt.rn.bf16.f32 %rs57, %f4821;}
	{ cvt.f32.bf16 %f4821, %rs57;}
	fma.rn.f32 	%f1733, %f4821, %f4821, %f1732;
	{  cvt.rn.bf16.f32 %rs59, %f4818;}
	{ cvt.f32.bf16 %f4818, %rs59;}
	fma.rn.f32 	%f1734, %f4818, %f4818, %f1733;
	{  cvt.rn.bf16.f32 %rs61, %f4817;}
	{ cvt.f32.bf16 %f4817, %rs61;}
	fma.rn.f32 	%f1735, %f4817, %f4817, %f1734;
	{  cvt.rn.bf16.f32 %rs63, %f4814;}
	{ cvt.f32.bf16 %f4814, %rs63;}
	fma.rn.f32 	%f1736, %f4814, %f4814, %f1735;
	{  cvt.rn.bf16.f32 %rs65, %f4813;}
	{ cvt.f32.bf16 %f4813, %rs65;}
	fma.rn.f32 	%f1737, %f4813, %f4813, %f1736;
	{  cvt.rn.bf16.f32 %rs67, %f4810;}
	{ cvt.f32.bf16 %f4810, %rs67;}
	fma.rn.f32 	%f1738, %f4810, %f4810, %f1737;
	{  cvt.rn.bf16.f32 %rs69, %f4809;}
	{ cvt.f32.bf16 %f4809, %rs69;}
	fma.rn.f32 	%f1739, %f4809, %f4809, %f1738;
	{  cvt.rn.bf16.f32 %rs71, %f4806;}
	{ cvt.f32.bf16 %f4806, %rs71;}
	fma.rn.f32 	%f1740, %f4806, %f4806, %f1739;
	{  cvt.rn.bf16.f32 %rs73, %f4805;}
	{ cvt.f32.bf16 %f4805, %rs73;}
	fma.rn.f32 	%f4899, %f4805, %f4805, %f1740;
	bra.uni 	$L__BB30_17;
$L__BB30_15:
	fma.rn.f32 	%f1615, %f4866, %f4866, 0f00000000;
	fma.rn.f32 	%f1616, %f4865, %f4865, %f1615;
	fma.rn.f32 	%f1617, %f4862, %f4862, %f1616;
	fma.rn.f32 	%f1618, %f4861, %f4861, %f1617;
	fma.rn.f32 	%f1619, %f4858, %f4858, %f1618;
	fma.rn.f32 	%f1620, %f4857, %f4857, %f1619;
	fma.rn.f32 	%f1621, %f4854, %f4854, %f1620;
	fma.rn.f32 	%f1622, %f4853, %f4853, %f1621;
	fma.rn.f32 	%f1623, %f4850, %f4850, %f1622;
	fma.rn.f32 	%f1624, %f4849, %f4849, %f1623;
	fma.rn.f32 	%f1625, %f4846, %f4846, %f1624;
	fma.rn.f32 	%f1626, %f4845, %f4845, %f1625;
	fma.rn.f32 	%f1627, %f4842, %f4842, %f1626;
	fma.rn.f32 	%f1628, %f4841, %f4841, %f1627;
	fma.rn.f32 	%f1629, %f4838, %f4838, %f1628;
	fma.rn.f32 	%f1630, %f4837, %f4837, %f1629;
	fma.rn.f32 	%f1631, %f4834, %f4834, %f1630;
	fma.rn.f32 	%f1632, %f4833, %f4833, %f1631;
	fma.rn.f32 	%f1633, %f4830, %f4830, %f1632;
	fma.rn.f32 	%f1634, %f4829, %f4829, %f1633;
	fma.rn.f32 	%f1635, %f4826, %f4826, %f1634;
	fma.rn.f32 	%f1636, %f4825, %f4825, %f1635;
	fma.rn.f32 	%f1637, %f4822, %f4822, %f1636;
	fma.rn.f32 	%f1638, %f4821, %f4821, %f1637;
	fma.rn.f32 	%f1639, %f4818, %f4818, %f1638;
	fma.rn.f32 	%f1640, %f4817, %f4817, %f1639;
	fma.rn.f32 	%f1641, %f4814, %f4814, %f1640;
	fma.rn.f32 	%f1642, %f4813, %f4813, %f1641;
	fma.rn.f32 	%f1643, %f4810, %f4810, %f1642;
	fma.rn.f32 	%f1644, %f4809, %f4809, %f1643;
	fma.rn.f32 	%f1645, %f4806, %f4806, %f1644;
	fma.rn.f32 	%f4899, %f4805, %f4805, %f1645;
$L__BB30_17:
	ld.param.u64 	%rd187, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_12];
	cvta.to.global.u64 	%rd186, %rd187;
	ld.param.u64 	%rd185, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_14];
	cvta.to.global.u64 	%rd184, %rd185;
	ld.param.u32 	%r755, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_9];
	ld.param.u64 	%rd183, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_4];
	ld.param.u64 	%rd182, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_5];
	mov.b32 	%r162, %f4899;
	mov.u32 	%r163, 31;
	mov.u32 	%r164, 1;
	mov.u32 	%r165, -1;
	shfl.sync.bfly.b32 	%r166|%p12, %r162, %r164, %r163, %r165;
	mov.b32 	%f1773, %r166;
	add.f32 	%f1774, %f4899, %f1773;
	mov.b32 	%r167, %f1774;
	mov.u32 	%r168, 2;
	shfl.sync.bfly.b32 	%r169|%p13, %r167, %r168, %r163, %r165;
	mov.b32 	%f1775, %r169;
	add.f32 	%f1776, %f1774, %f1775;
	fma.rn.f32 	%f1777, %f1776, 0f3C000000, 0f3727C5AC;
	rsqrt.approx.f32 	%f1778, %f1777;
	cvt.s64.s32 	%rd7, %r12;
	selp.b64 	%rd60, %rd182, %rd183, %p3;
	cvta.to.global.u64 	%rd61, %rd60;
	mul.wide.s32 	%rd62, %r12, 2;
	add.s64 	%rd8, %rd61, %rd62;
	ld.global.u16 	%rs75, [%rd8];
	{ cvt.f32.bf16 %f1741, %rs75;}
	mul.f32 	%f1779, %f1778, %f1741;
	mul.f32 	%f1780, %f4866, %f1779;
	ld.global.u16 	%rs76, [%rd8+2];
	{ cvt.f32.bf16 %f1742, %rs76;}
	mul.f32 	%f1781, %f1778, %f1742;
	mul.f32 	%f1782, %f4865, %f1781;
	add.s32 	%r15, %r12, 8;
	ld.global.u16 	%rs77, [%rd8+16];
	{ cvt.f32.bf16 %f1743, %rs77;}
	mul.f32 	%f1783, %f1778, %f1743;
	mul.f32 	%f1784, %f4862, %f1783;
	ld.global.u16 	%rs78, [%rd8+18];
	{ cvt.f32.bf16 %f1744, %rs78;}
	mul.f32 	%f1785, %f1778, %f1744;
	mul.f32 	%f1786, %f4861, %f1785;
	ld.global.u16 	%rs79, [%rd8+32];
	{ cvt.f32.bf16 %f1745, %rs79;}
	mul.f32 	%f1787, %f1778, %f1745;
	mul.f32 	%f1788, %f4858, %f1787;
	ld.global.u16 	%rs80, [%rd8+34];
	{ cvt.f32.bf16 %f1746, %rs80;}
	mul.f32 	%f1789, %f1778, %f1746;
	mul.f32 	%f1790, %f4857, %f1789;
	ld.global.u16 	%rs81, [%rd8+48];
	{ cvt.f32.bf16 %f1747, %rs81;}
	mul.f32 	%f1791, %f1778, %f1747;
	mul.f32 	%f1792, %f4854, %f1791;
	ld.global.u16 	%rs82, [%rd8+50];
	{ cvt.f32.bf16 %f1748, %rs82;}
	mul.f32 	%f1793, %f1778, %f1748;
	mul.f32 	%f1794, %f4853, %f1793;
	ld.global.u16 	%rs83, [%rd8+64];
	{ cvt.f32.bf16 %f1749, %rs83;}
	mul.f32 	%f1795, %f1778, %f1749;
	mul.f32 	%f1796, %f4850, %f1795;
	ld.global.u16 	%rs84, [%rd8+66];
	{ cvt.f32.bf16 %f1750, %rs84;}
	mul.f32 	%f1797, %f1778, %f1750;
	mul.f32 	%f1798, %f4849, %f1797;
	ld.global.u16 	%rs85, [%rd8+80];
	{ cvt.f32.bf16 %f1751, %rs85;}
	mul.f32 	%f1799, %f1778, %f1751;
	mul.f32 	%f1800, %f4846, %f1799;
	ld.global.u16 	%rs86, [%rd8+82];
	{ cvt.f32.bf16 %f1752, %rs86;}
	mul.f32 	%f1801, %f1778, %f1752;
	mul.f32 	%f1802, %f4845, %f1801;
	ld.global.u16 	%rs87, [%rd8+96];
	{ cvt.f32.bf16 %f1753, %rs87;}
	mul.f32 	%f1803, %f1778, %f1753;
	mul.f32 	%f1804, %f4842, %f1803;
	ld.global.u16 	%rs88, [%rd8+98];
	{ cvt.f32.bf16 %f1754, %rs88;}
	mul.f32 	%f1805, %f1778, %f1754;
	mul.f32 	%f1806, %f4841, %f1805;
	ld.global.u16 	%rs89, [%rd8+112];
	{ cvt.f32.bf16 %f1755, %rs89;}
	mul.f32 	%f1807, %f1778, %f1755;
	mul.f32 	%f1808, %f4838, %f1807;
	ld.global.u16 	%rs90, [%rd8+114];
	{ cvt.f32.bf16 %f1756, %rs90;}
	mul.f32 	%f1809, %f1778, %f1756;
	mul.f32 	%f1810, %f4837, %f1809;
	ld.global.u16 	%rs91, [%rd8+128];
	{ cvt.f32.bf16 %f1757, %rs91;}
	mul.f32 	%f1811, %f1778, %f1757;
	mul.f32 	%f324, %f4834, %f1811;
	ld.global.u16 	%rs92, [%rd8+130];
	{ cvt.f32.bf16 %f1758, %rs92;}
	mul.f32 	%f1812, %f1778, %f1758;
	mul.f32 	%f325, %f4833, %f1812;
	ld.global.u16 	%rs93, [%rd8+144];
	{ cvt.f32.bf16 %f1759, %rs93;}
	mul.f32 	%f1813, %f1778, %f1759;
	mul.f32 	%f326, %f4830, %f1813;
	ld.global.u16 	%rs94, [%rd8+146];
	{ cvt.f32.bf16 %f1760, %rs94;}
	mul.f32 	%f1814, %f1778, %f1760;
	mul.f32 	%f327, %f4829, %f1814;
	ld.global.u16 	%rs95, [%rd8+160];
	{ cvt.f32.bf16 %f1761, %rs95;}
	mul.f32 	%f1815, %f1778, %f1761;
	mul.f32 	%f328, %f4826, %f1815;
	ld.global.u16 	%rs96, [%rd8+162];
	{ cvt.f32.bf16 %f1762, %rs96;}
	mul.f32 	%f1816, %f1778, %f1762;
	mul.f32 	%f329, %f4825, %f1816;
	ld.global.u16 	%rs97, [%rd8+176];
	{ cvt.f32.bf16 %f1763, %rs97;}
	mul.f32 	%f1817, %f1778, %f1763;
	mul.f32 	%f330, %f4822, %f1817;
	ld.global.u16 	%rs98, [%rd8+178];
	{ cvt.f32.bf16 %f1764, %rs98;}
	mul.f32 	%f1818, %f1778, %f1764;
	mul.f32 	%f331, %f4821, %f1818;
	ld.global.u16 	%rs99, [%rd8+192];
	{ cvt.f32.bf16 %f1765, %rs99;}
	mul.f32 	%f1819, %f1778, %f1765;
	mul.f32 	%f332, %f4818, %f1819;
	ld.global.u16 	%rs100, [%rd8+194];
	{ cvt.f32.bf16 %f1766, %rs100;}
	mul.f32 	%f1820, %f1778, %f1766;
	mul.f32 	%f333, %f4817, %f1820;
	ld.global.u16 	%rs101, [%rd8+208];
	{ cvt.f32.bf16 %f1767, %rs101;}
	mul.f32 	%f1821, %f1778, %f1767;
	mul.f32 	%f334, %f4814, %f1821;
	ld.global.u16 	%rs102, [%rd8+210];
	{ cvt.f32.bf16 %f1768, %rs102;}
	mul.f32 	%f1822, %f1778, %f1768;
	mul.f32 	%f335, %f4813, %f1822;
	ld.global.u16 	%rs103, [%rd8+224];
	{ cvt.f32.bf16 %f1769, %rs103;}
	mul.f32 	%f1823, %f1778, %f1769;
	mul.f32 	%f336, %f4810, %f1823;
	ld.global.u16 	%rs104, [%rd8+226];
	{ cvt.f32.bf16 %f1770, %rs104;}
	mul.f32 	%f1824, %f1778, %f1770;
	mul.f32 	%f337, %f4809, %f1824;
	ld.global.u16 	%rs105, [%rd8+240];
	{ cvt.f32.bf16 %f1771, %rs105;}
	mul.f32 	%f1825, %f1778, %f1771;
	mul.f32 	%f338, %f4806, %f1825;
	ld.global.u16 	%rs106, [%rd8+242];
	{ cvt.f32.bf16 %f1772, %rs106;}
	mul.f32 	%f1826, %f1778, %f1772;
	mul.f32 	%f339, %f4805, %f1826;
	shl.b32 	%r170, %r14, 2;
	selp.b32 	%r171, %r170, %r14, %p3;
	add.s32 	%r172, %r171, %r755;
	shl.b32 	%r173, %r172, 5;
	add.s32 	%r174, %r173, %r12;
	mul.wide.s32 	%rd63, %r174, 8;
	add.s64 	%rd64, %rd186, %rd63;
	ld.global.v2.f32 	{%f1827, %f1828}, [%rd64];
	mul.f32 	%f1831, %f1780, %f1827;
	mul.f32 	%f1832, %f1796, %f1828;
	sub.f32 	%f340, %f1831, %f1832;
	mul.f32 	%f1833, %f1780, %f1828;
	fma.rn.f32 	%f341, %f1796, %f1827, %f1833;
	ld.global.v2.f32 	{%f1834, %f1835}, [%rd64+8];
	mul.f32 	%f1838, %f1782, %f1834;
	mul.f32 	%f1839, %f1798, %f1835;
	sub.f32 	%f342, %f1838, %f1839;
	mul.f32 	%f1840, %f1782, %f1835;
	fma.rn.f32 	%f343, %f1798, %f1834, %f1840;
	ld.global.v2.f32 	{%f1841, %f1842}, [%rd64+64];
	mul.f32 	%f1845, %f1784, %f1841;
	mul.f32 	%f1846, %f1800, %f1842;
	sub.f32 	%f344, %f1845, %f1846;
	mul.f32 	%f1847, %f1784, %f1842;
	fma.rn.f32 	%f345, %f1800, %f1841, %f1847;
	ld.global.v2.f32 	{%f1848, %f1849}, [%rd64+72];
	mul.f32 	%f1852, %f1786, %f1848;
	mul.f32 	%f1853, %f1802, %f1849;
	sub.f32 	%f346, %f1852, %f1853;
	mul.f32 	%f1854, %f1786, %f1849;
	fma.rn.f32 	%f347, %f1802, %f1848, %f1854;
	ld.global.v2.f32 	{%f1855, %f1856}, [%rd64+128];
	mul.f32 	%f1859, %f1788, %f1855;
	mul.f32 	%f1860, %f1804, %f1856;
	sub.f32 	%f348, %f1859, %f1860;
	mul.f32 	%f1861, %f1788, %f1856;
	fma.rn.f32 	%f349, %f1804, %f1855, %f1861;
	ld.global.v2.f32 	{%f1862, %f1863}, [%rd64+136];
	mul.f32 	%f1866, %f1790, %f1862;
	mul.f32 	%f1867, %f1806, %f1863;
	sub.f32 	%f350, %f1866, %f1867;
	mul.f32 	%f1868, %f1790, %f1863;
	fma.rn.f32 	%f351, %f1806, %f1862, %f1868;
	ld.global.v2.f32 	{%f1869, %f1870}, [%rd64+192];
	mul.f32 	%f1873, %f1792, %f1869;
	mul.f32 	%f1874, %f1808, %f1870;
	sub.f32 	%f352, %f1873, %f1874;
	mul.f32 	%f1875, %f1792, %f1870;
	fma.rn.f32 	%f353, %f1808, %f1869, %f1875;
	ld.global.v2.f32 	{%f1876, %f1877}, [%rd64+200];
	mul.f32 	%f1880, %f1794, %f1876;
	mul.f32 	%f1881, %f1810, %f1877;
	sub.f32 	%f354, %f1880, %f1881;
	mul.f32 	%f1882, %f1794, %f1877;
	fma.rn.f32 	%f355, %f1810, %f1876, %f1882;
	mul.wide.s32 	%rd65, %r12, 4;
	add.s64 	%rd9, %rd184, %rd65;
	@%p3 bra 	$L__BB30_22;
	bra.uni 	$L__BB30_18;
$L__BB30_22:
	ld.param.u32 	%r764, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_11];
	ld.param.u32 	%r763, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_9];
	shr.s32 	%r437, %r763, 31;
	shr.u32 	%r438, %r437, 30;
	add.s32 	%r439, %r763, %r438;
	shr.s32 	%r440, %r439, 2;
	add.s32 	%r18, %r14, %r440;
	setp.ge.s32 	%p99, %r18, %r764;
	@%p99 bra 	$L__BB30_24;
	ld.param.u64 	%rd193, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_7];
	cvta.to.global.u64 	%rd192, %rd193;
	shl.b32 	%r457, %r18, 7;
	cvt.s64.s32 	%rd119, %r457;
	add.s64 	%rd120, %rd119, %rd7;
	{ cvt.rn.f16x2.f32 %r441, %f342, %f340; }
	shl.b64 	%rd121, %rd120, 1;
	add.s64 	%rd122, %rd192, %rd121;
	st.global.u32 	[%rd122], %r441;
	{ cvt.rn.f16x2.f32 %r442, %f346, %f344; }
	st.global.u32 	[%rd122+16], %r442;
	{ cvt.rn.f16x2.f32 %r443, %f350, %f348; }
	st.global.u32 	[%rd122+32], %r443;
	{ cvt.rn.f16x2.f32 %r444, %f354, %f352; }
	st.global.u32 	[%rd122+48], %r444;
	{ cvt.rn.f16x2.f32 %r445, %f343, %f341; }
	st.global.u32 	[%rd122+64], %r445;
	{ cvt.rn.f16x2.f32 %r446, %f347, %f345; }
	st.global.u32 	[%rd122+80], %r446;
	{ cvt.rn.f16x2.f32 %r447, %f351, %f349; }
	st.global.u32 	[%rd122+96], %r447;
	{ cvt.rn.f16x2.f32 %r448, %f355, %f353; }
	st.global.u32 	[%rd122+112], %r448;
	{ cvt.rn.f16x2.f32 %r449, %f325, %f324; }
	st.global.u32 	[%rd122+128], %r449;
	{ cvt.rn.f16x2.f32 %r450, %f327, %f326; }
	st.global.u32 	[%rd122+144], %r450;
	{ cvt.rn.f16x2.f32 %r451, %f329, %f328; }
	st.global.u32 	[%rd122+160], %r451;
	{ cvt.rn.f16x2.f32 %r452, %f331, %f330; }
	st.global.u32 	[%rd122+176], %r452;
	{ cvt.rn.f16x2.f32 %r453, %f333, %f332; }
	st.global.u32 	[%rd122+192], %r453;
	{ cvt.rn.f16x2.f32 %r454, %f335, %f334; }
	st.global.u32 	[%rd122+208], %r454;
	{ cvt.rn.f16x2.f32 %r455, %f337, %f336; }
	st.global.u32 	[%rd122+224], %r455;
	{ cvt.rn.f16x2.f32 %r456, %f339, %f338; }
	st.global.u32 	[%rd122+240], %r456;
	bra.uni 	$L__BB30_24;
$L__BB30_18:
	mov.u32 	%r756, %tid.x;
	ld.global.f32 	%f1884, [%rd9];
	mul.f32 	%f1885, %f340, %f1884;
	ld.global.f32 	%f1886, [%rd9+4];
	mul.f32 	%f1887, %f342, %f1886;
	ld.global.f32 	%f1888, [%rd9+32];
	mul.f32 	%f1889, %f344, %f1888;
	ld.global.f32 	%f1890, [%rd9+36];
	mul.f32 	%f1891, %f346, %f1890;
	ld.global.f32 	%f1892, [%rd9+64];
	mul.f32 	%f1893, %f348, %f1892;
	ld.global.f32 	%f1894, [%rd9+68];
	mul.f32 	%f1895, %f350, %f1894;
	ld.global.f32 	%f1896, [%rd9+96];
	mul.f32 	%f1897, %f352, %f1896;
	ld.global.f32 	%f1898, [%rd9+100];
	mul.f32 	%f1899, %f354, %f1898;
	ld.global.f32 	%f1900, [%rd9+128];
	mul.f32 	%f1901, %f341, %f1900;
	ld.global.f32 	%f1902, [%rd9+132];
	mul.f32 	%f1903, %f343, %f1902;
	ld.global.f32 	%f1904, [%rd9+160];
	mul.f32 	%f1905, %f345, %f1904;
	ld.global.f32 	%f1906, [%rd9+164];
	mul.f32 	%f1907, %f347, %f1906;
	ld.global.f32 	%f1908, [%rd9+192];
	mul.f32 	%f1909, %f349, %f1908;
	ld.global.f32 	%f1910, [%rd9+196];
	mul.f32 	%f1911, %f351, %f1910;
	ld.global.f32 	%f1912, [%rd9+224];
	mul.f32 	%f1913, %f353, %f1912;
	ld.global.f32 	%f1914, [%rd9+228];
	mul.f32 	%f1915, %f355, %f1914;
	ld.global.f32 	%f1916, [%rd9+256];
	mul.f32 	%f1917, %f324, %f1916;
	ld.global.f32 	%f1918, [%rd9+260];
	mul.f32 	%f1919, %f325, %f1918;
	ld.global.f32 	%f1920, [%rd9+288];
	mul.f32 	%f1921, %f326, %f1920;
	ld.global.f32 	%f1922, [%rd9+292];
	mul.f32 	%f1923, %f327, %f1922;
	ld.global.f32 	%f1924, [%rd9+320];
	mul.f32 	%f1925, %f328, %f1924;
	ld.global.f32 	%f1926, [%rd9+324];
	mul.f32 	%f1927, %f329, %f1926;
	ld.global.f32 	%f1928, [%rd9+352];
	mul.f32 	%f1929, %f330, %f1928;
	ld.global.f32 	%f1930, [%rd9+356];
	mul.f32 	%f1931, %f331, %f1930;
	ld.global.f32 	%f1932, [%rd9+384];
	mul.f32 	%f1933, %f332, %f1932;
	ld.global.f32 	%f1934, [%rd9+388];
	mul.f32 	%f1935, %f333, %f1934;
	ld.global.f32 	%f1936, [%rd9+416];
	mul.f32 	%f1937, %f334, %f1936;
	ld.global.f32 	%f1938, [%rd9+420];
	mul.f32 	%f1939, %f335, %f1938;
	ld.global.f32 	%f1940, [%rd9+448];
	mul.f32 	%f1941, %f336, %f1940;
	ld.global.f32 	%f1942, [%rd9+452];
	mul.f32 	%f1943, %f337, %f1942;
	ld.global.f32 	%f1944, [%rd9+480];
	mul.f32 	%f1945, %f338, %f1944;
	ld.global.f32 	%f1946, [%rd9+484];
	mul.f32 	%f1947, %f339, %f1946;
	add.f32 	%f1948, %f1885, %f1887;
	sub.f32 	%f1949, %f1885, %f1887;
	add.f32 	%f1950, %f1889, %f1891;
	sub.f32 	%f1951, %f1889, %f1891;
	add.f32 	%f1952, %f1893, %f1895;
	sub.f32 	%f1953, %f1893, %f1895;
	add.f32 	%f1954, %f1897, %f1899;
	sub.f32 	%f1955, %f1897, %f1899;
	add.f32 	%f1956, %f1901, %f1903;
	sub.f32 	%f1957, %f1901, %f1903;
	add.f32 	%f1958, %f1905, %f1907;
	sub.f32 	%f1959, %f1905, %f1907;
	add.f32 	%f1960, %f1909, %f1911;
	sub.f32 	%f1961, %f1909, %f1911;
	add.f32 	%f1962, %f1913, %f1915;
	sub.f32 	%f1963, %f1913, %f1915;
	add.f32 	%f1964, %f1917, %f1919;
	sub.f32 	%f1965, %f1917, %f1919;
	add.f32 	%f1966, %f1921, %f1923;
	sub.f32 	%f1967, %f1921, %f1923;
	add.f32 	%f1968, %f1925, %f1927;
	sub.f32 	%f1969, %f1925, %f1927;
	add.f32 	%f1970, %f1929, %f1931;
	sub.f32 	%f1971, %f1929, %f1931;
	add.f32 	%f1972, %f1933, %f1935;
	sub.f32 	%f1973, %f1933, %f1935;
	add.f32 	%f1974, %f1937, %f1939;
	sub.f32 	%f1975, %f1937, %f1939;
	add.f32 	%f1976, %f1941, %f1943;
	sub.f32 	%f1977, %f1941, %f1943;
	add.f32 	%f1978, %f1945, %f1947;
	sub.f32 	%f1979, %f1945, %f1947;
	and.b32  	%r176, %r756, 1;
	setp.eq.b32 	%p15, %r176, 1;
	mov.b32 	%r177, %f1948;
	shfl.sync.bfly.b32 	%r180|%p16, %r177, %r164, %r163, %r165;
	mov.b32 	%f1980, %r180;
	neg.f32 	%f1981, %f1948;
	selp.f32 	%f1982, %f1981, %f1948, %p15;
	add.f32 	%f1983, %f1982, %f1980;
	mov.b32 	%r181, %f1949;
	shfl.sync.bfly.b32 	%r182|%p17, %r181, %r164, %r163, %r165;
	mov.b32 	%f1984, %r182;
	neg.f32 	%f1985, %f1949;
	selp.f32 	%f1986, %f1985, %f1949, %p15;
	add.f32 	%f1987, %f1986, %f1984;
	mov.b32 	%r183, %f1950;
	shfl.sync.bfly.b32 	%r184|%p18, %r183, %r164, %r163, %r165;
	mov.b32 	%f1988, %r184;
	neg.f32 	%f1989, %f1950;
	selp.f32 	%f1990, %f1989, %f1950, %p15;
	add.f32 	%f1991, %f1990, %f1988;
	mov.b32 	%r185, %f1951;
	shfl.sync.bfly.b32 	%r186|%p19, %r185, %r164, %r163, %r165;
	mov.b32 	%f1992, %r186;
	neg.f32 	%f1993, %f1951;
	selp.f32 	%f1994, %f1993, %f1951, %p15;
	add.f32 	%f1995, %f1994, %f1992;
	mov.b32 	%r187, %f1952;
	shfl.sync.bfly.b32 	%r188|%p20, %r187, %r164, %r163, %r165;
	mov.b32 	%f1996, %r188;
	neg.f32 	%f1997, %f1952;
	selp.f32 	%f1998, %f1997, %f1952, %p15;
	add.f32 	%f1999, %f1998, %f1996;
	mov.b32 	%r189, %f1953;
	shfl.sync.bfly.b32 	%r190|%p21, %r189, %r164, %r163, %r165;
	mov.b32 	%f2000, %r190;
	neg.f32 	%f2001, %f1953;
	selp.f32 	%f2002, %f2001, %f1953, %p15;
	add.f32 	%f2003, %f2002, %f2000;
	mov.b32 	%r191, %f1954;
	shfl.sync.bfly.b32 	%r192|%p22, %r191, %r164, %r163, %r165;
	mov.b32 	%f2004, %r192;
	neg.f32 	%f2005, %f1954;
	selp.f32 	%f2006, %f2005, %f1954, %p15;
	add.f32 	%f2007, %f2006, %f2004;
	mov.b32 	%r193, %f1955;
	shfl.sync.bfly.b32 	%r194|%p23, %r193, %r164, %r163, %r165;
	mov.b32 	%f2008, %r194;
	neg.f32 	%f2009, %f1955;
	selp.f32 	%f2010, %f2009, %f1955, %p15;
	add.f32 	%f2011, %f2010, %f2008;
	mov.b32 	%r195, %f1956;
	shfl.sync.bfly.b32 	%r196|%p24, %r195, %r164, %r163, %r165;
	mov.b32 	%f2012, %r196;
	neg.f32 	%f2013, %f1956;
	selp.f32 	%f2014, %f2013, %f1956, %p15;
	add.f32 	%f2015, %f2014, %f2012;
	mov.b32 	%r197, %f1957;
	shfl.sync.bfly.b32 	%r198|%p25, %r197, %r164, %r163, %r165;
	mov.b32 	%f2016, %r198;
	neg.f32 	%f2017, %f1957;
	selp.f32 	%f2018, %f2017, %f1957, %p15;
	add.f32 	%f2019, %f2018, %f2016;
	mov.b32 	%r199, %f1958;
	shfl.sync.bfly.b32 	%r200|%p26, %r199, %r164, %r163, %r165;
	mov.b32 	%f2020, %r200;
	neg.f32 	%f2021, %f1958;
	selp.f32 	%f2022, %f2021, %f1958, %p15;
	add.f32 	%f2023, %f2022, %f2020;
	mov.b32 	%r201, %f1959;
	shfl.sync.bfly.b32 	%r202|%p27, %r201, %r164, %r163, %r165;
	mov.b32 	%f2024, %r202;
	neg.f32 	%f2025, %f1959;
	selp.f32 	%f2026, %f2025, %f1959, %p15;
	add.f32 	%f2027, %f2026, %f2024;
	mov.b32 	%r203, %f1960;
	shfl.sync.bfly.b32 	%r204|%p28, %r203, %r164, %r163, %r165;
	mov.b32 	%f2028, %r204;
	neg.f32 	%f2029, %f1960;
	selp.f32 	%f2030, %f2029, %f1960, %p15;
	add.f32 	%f2031, %f2030, %f2028;
	mov.b32 	%r205, %f1961;
	shfl.sync.bfly.b32 	%r206|%p29, %r205, %r164, %r163, %r165;
	mov.b32 	%f2032, %r206;
	neg.f32 	%f2033, %f1961;
	selp.f32 	%f2034, %f2033, %f1961, %p15;
	add.f32 	%f2035, %f2034, %f2032;
	mov.b32 	%r207, %f1962;
	shfl.sync.bfly.b32 	%r208|%p30, %r207, %r164, %r163, %r165;
	mov.b32 	%f2036, %r208;
	neg.f32 	%f2037, %f1962;
	selp.f32 	%f2038, %f2037, %f1962, %p15;
	add.f32 	%f2039, %f2038, %f2036;
	mov.b32 	%r209, %f1963;
	shfl.sync.bfly.b32 	%r210|%p31, %r209, %r164, %r163, %r165;
	mov.b32 	%f2040, %r210;
	neg.f32 	%f2041, %f1963;
	selp.f32 	%f2042, %f2041, %f1963, %p15;
	add.f32 	%f2043, %f2042, %f2040;
	mov.b32 	%r211, %f1964;
	shfl.sync.bfly.b32 	%r212|%p32, %r211, %r164, %r163, %r165;
	mov.b32 	%f2044, %r212;
	neg.f32 	%f2045, %f1964;
	selp.f32 	%f2046, %f2045, %f1964, %p15;
	add.f32 	%f2047, %f2046, %f2044;
	mov.b32 	%r213, %f1965;
	shfl.sync.bfly.b32 	%r214|%p33, %r213, %r164, %r163, %r165;
	mov.b32 	%f2048, %r214;
	neg.f32 	%f2049, %f1965;
	selp.f32 	%f2050, %f2049, %f1965, %p15;
	add.f32 	%f2051, %f2050, %f2048;
	mov.b32 	%r215, %f1966;
	shfl.sync.bfly.b32 	%r216|%p34, %r215, %r164, %r163, %r165;
	mov.b32 	%f2052, %r216;
	neg.f32 	%f2053, %f1966;
	selp.f32 	%f2054, %f2053, %f1966, %p15;
	add.f32 	%f2055, %f2054, %f2052;
	mov.b32 	%r217, %f1967;
	shfl.sync.bfly.b32 	%r218|%p35, %r217, %r164, %r163, %r165;
	mov.b32 	%f2056, %r218;
	neg.f32 	%f2057, %f1967;
	selp.f32 	%f2058, %f2057, %f1967, %p15;
	add.f32 	%f2059, %f2058, %f2056;
	mov.b32 	%r219, %f1968;
	shfl.sync.bfly.b32 	%r220|%p36, %r219, %r164, %r163, %r165;
	mov.b32 	%f2060, %r220;
	neg.f32 	%f2061, %f1968;
	selp.f32 	%f2062, %f2061, %f1968, %p15;
	add.f32 	%f2063, %f2062, %f2060;
	mov.b32 	%r221, %f1969;
	shfl.sync.bfly.b32 	%r222|%p37, %r221, %r164, %r163, %r165;
	mov.b32 	%f2064, %r222;
	neg.f32 	%f2065, %f1969;
	selp.f32 	%f2066, %f2065, %f1969, %p15;
	add.f32 	%f2067, %f2066, %f2064;
	mov.b32 	%r223, %f1970;
	shfl.sync.bfly.b32 	%r224|%p38, %r223, %r164, %r163, %r165;
	mov.b32 	%f2068, %r224;
	neg.f32 	%f2069, %f1970;
	selp.f32 	%f2070, %f2069, %f1970, %p15;
	add.f32 	%f2071, %f2070, %f2068;
	mov.b32 	%r225, %f1971;
	shfl.sync.bfly.b32 	%r226|%p39, %r225, %r164, %r163, %r165;
	mov.b32 	%f2072, %r226;
	neg.f32 	%f2073, %f1971;
	selp.f32 	%f2074, %f2073, %f1971, %p15;
	add.f32 	%f2075, %f2074, %f2072;
	mov.b32 	%r227, %f1972;
	shfl.sync.bfly.b32 	%r228|%p40, %r227, %r164, %r163, %r165;
	mov.b32 	%f2076, %r228;
	neg.f32 	%f2077, %f1972;
	selp.f32 	%f2078, %f2077, %f1972, %p15;
	add.f32 	%f2079, %f2078, %f2076;
	mov.b32 	%r229, %f1973;
	shfl.sync.bfly.b32 	%r230|%p41, %r229, %r164, %r163, %r165;
	mov.b32 	%f2080, %r230;
	neg.f32 	%f2081, %f1973;
	selp.f32 	%f2082, %f2081, %f1973, %p15;
	add.f32 	%f2083, %f2082, %f2080;
	mov.b32 	%r231, %f1974;
	shfl.sync.bfly.b32 	%r232|%p42, %r231, %r164, %r163, %r165;
	mov.b32 	%f2084, %r232;
	neg.f32 	%f2085, %f1974;
	selp.f32 	%f2086, %f2085, %f1974, %p15;
	add.f32 	%f2087, %f2086, %f2084;
	mov.b32 	%r233, %f1975;
	shfl.sync.bfly.b32 	%r234|%p43, %r233, %r164, %r163, %r165;
	mov.b32 	%f2088, %r234;
	neg.f32 	%f2089, %f1975;
	selp.f32 	%f2090, %f2089, %f1975, %p15;
	add.f32 	%f2091, %f2090, %f2088;
	mov.b32 	%r235, %f1976;
	shfl.sync.bfly.b32 	%r236|%p44, %r235, %r164, %r163, %r165;
	mov.b32 	%f2092, %r236;
	neg.f32 	%f2093, %f1976;
	selp.f32 	%f2094, %f2093, %f1976, %p15;
	add.f32 	%f2095, %f2094, %f2092;
	mov.b32 	%r237, %f1977;
	shfl.sync.bfly.b32 	%r238|%p45, %r237, %r164, %r163, %r165;
	mov.b32 	%f2096, %r238;
	neg.f32 	%f2097, %f1977;
	selp.f32 	%f2098, %f2097, %f1977, %p15;
	add.f32 	%f2099, %f2098, %f2096;
	mov.b32 	%r239, %f1978;
	shfl.sync.bfly.b32 	%r240|%p46, %r239, %r164, %r163, %r165;
	mov.b32 	%f2100, %r240;
	neg.f32 	%f2101, %f1978;
	selp.f32 	%f2102, %f2101, %f1978, %p15;
	add.f32 	%f2103, %f2102, %f2100;
	mov.b32 	%r241, %f1979;
	shfl.sync.bfly.b32 	%r242|%p47, %r241, %r164, %r163, %r165;
	mov.b32 	%f2104, %r242;
	neg.f32 	%f2105, %f1979;
	selp.f32 	%f2106, %f2105, %f1979, %p15;
	add.f32 	%f2107, %f2106, %f2104;
	and.b32  	%r243, %r756, 2;
	setp.eq.s32 	%p48, %r243, 0;
	mov.b32 	%r245, %f1983;
	shfl.sync.bfly.b32 	%r246|%p49, %r245, %r168, %r163, %r165;
	mov.b32 	%f2108, %r246;
	neg.f32 	%f2109, %f1983;
	selp.f32 	%f2110, %f1983, %f2109, %p48;
	add.f32 	%f2111, %f2110, %f2108;
	mov.b32 	%r247, %f1987;
	shfl.sync.bfly.b32 	%r248|%p50, %r247, %r168, %r163, %r165;
	mov.b32 	%f2112, %r248;
	neg.f32 	%f2113, %f1987;
	selp.f32 	%f2114, %f1987, %f2113, %p48;
	add.f32 	%f2115, %f2114, %f2112;
	mov.b32 	%r249, %f1991;
	shfl.sync.bfly.b32 	%r250|%p51, %r249, %r168, %r163, %r165;
	mov.b32 	%f2116, %r250;
	neg.f32 	%f2117, %f1991;
	selp.f32 	%f2118, %f1991, %f2117, %p48;
	add.f32 	%f2119, %f2118, %f2116;
	mov.b32 	%r251, %f1995;
	shfl.sync.bfly.b32 	%r252|%p52, %r251, %r168, %r163, %r165;
	mov.b32 	%f2120, %r252;
	neg.f32 	%f2121, %f1995;
	selp.f32 	%f2122, %f1995, %f2121, %p48;
	add.f32 	%f2123, %f2122, %f2120;
	mov.b32 	%r253, %f1999;
	shfl.sync.bfly.b32 	%r254|%p53, %r253, %r168, %r163, %r165;
	mov.b32 	%f2124, %r254;
	neg.f32 	%f2125, %f1999;
	selp.f32 	%f2126, %f1999, %f2125, %p48;
	add.f32 	%f2127, %f2126, %f2124;
	mov.b32 	%r255, %f2003;
	shfl.sync.bfly.b32 	%r256|%p54, %r255, %r168, %r163, %r165;
	mov.b32 	%f2128, %r256;
	neg.f32 	%f2129, %f2003;
	selp.f32 	%f2130, %f2003, %f2129, %p48;
	add.f32 	%f2131, %f2130, %f2128;
	mov.b32 	%r257, %f2007;
	shfl.sync.bfly.b32 	%r258|%p55, %r257, %r168, %r163, %r165;
	mov.b32 	%f2132, %r258;
	neg.f32 	%f2133, %f2007;
	selp.f32 	%f2134, %f2007, %f2133, %p48;
	add.f32 	%f2135, %f2134, %f2132;
	mov.b32 	%r259, %f2011;
	shfl.sync.bfly.b32 	%r260|%p56, %r259, %r168, %r163, %r165;
	mov.b32 	%f2136, %r260;
	neg.f32 	%f2137, %f2011;
	selp.f32 	%f2138, %f2011, %f2137, %p48;
	add.f32 	%f2139, %f2138, %f2136;
	mov.b32 	%r261, %f2015;
	shfl.sync.bfly.b32 	%r262|%p57, %r261, %r168, %r163, %r165;
	mov.b32 	%f2140, %r262;
	neg.f32 	%f2141, %f2015;
	selp.f32 	%f2142, %f2015, %f2141, %p48;
	add.f32 	%f2143, %f2142, %f2140;
	mov.b32 	%r263, %f2019;
	shfl.sync.bfly.b32 	%r264|%p58, %r263, %r168, %r163, %r165;
	mov.b32 	%f2144, %r264;
	neg.f32 	%f2145, %f2019;
	selp.f32 	%f2146, %f2019, %f2145, %p48;
	add.f32 	%f2147, %f2146, %f2144;
	mov.b32 	%r265, %f2023;
	shfl.sync.bfly.b32 	%r266|%p59, %r265, %r168, %r163, %r165;
	mov.b32 	%f2148, %r266;
	neg.f32 	%f2149, %f2023;
	selp.f32 	%f2150, %f2023, %f2149, %p48;
	add.f32 	%f2151, %f2150, %f2148;
	mov.b32 	%r267, %f2027;
	shfl.sync.bfly.b32 	%r268|%p60, %r267, %r168, %r163, %r165;
	mov.b32 	%f2152, %r268;
	neg.f32 	%f2153, %f2027;
	selp.f32 	%f2154, %f2027, %f2153, %p48;
	add.f32 	%f2155, %f2154, %f2152;
	mov.b32 	%r269, %f2031;
	shfl.sync.bfly.b32 	%r270|%p61, %r269, %r168, %r163, %r165;
	mov.b32 	%f2156, %r270;
	neg.f32 	%f2157, %f2031;
	selp.f32 	%f2158, %f2031, %f2157, %p48;
	add.f32 	%f2159, %f2158, %f2156;
	mov.b32 	%r271, %f2035;
	shfl.sync.bfly.b32 	%r272|%p62, %r271, %r168, %r163, %r165;
	mov.b32 	%f2160, %r272;
	neg.f32 	%f2161, %f2035;
	selp.f32 	%f2162, %f2035, %f2161, %p48;
	add.f32 	%f2163, %f2162, %f2160;
	mov.b32 	%r273, %f2039;
	shfl.sync.bfly.b32 	%r274|%p63, %r273, %r168, %r163, %r165;
	mov.b32 	%f2164, %r274;
	neg.f32 	%f2165, %f2039;
	selp.f32 	%f2166, %f2039, %f2165, %p48;
	add.f32 	%f2167, %f2166, %f2164;
	mov.b32 	%r275, %f2043;
	shfl.sync.bfly.b32 	%r276|%p64, %r275, %r168, %r163, %r165;
	mov.b32 	%f2168, %r276;
	neg.f32 	%f2169, %f2043;
	selp.f32 	%f2170, %f2043, %f2169, %p48;
	add.f32 	%f2171, %f2170, %f2168;
	mov.b32 	%r277, %f2047;
	shfl.sync.bfly.b32 	%r278|%p65, %r277, %r168, %r163, %r165;
	mov.b32 	%f2172, %r278;
	neg.f32 	%f2173, %f2047;
	selp.f32 	%f2174, %f2047, %f2173, %p48;
	add.f32 	%f2175, %f2174, %f2172;
	mov.b32 	%r279, %f2051;
	shfl.sync.bfly.b32 	%r280|%p66, %r279, %r168, %r163, %r165;
	mov.b32 	%f2176, %r280;
	neg.f32 	%f2177, %f2051;
	selp.f32 	%f2178, %f2051, %f2177, %p48;
	add.f32 	%f2179, %f2178, %f2176;
	mov.b32 	%r281, %f2055;
	shfl.sync.bfly.b32 	%r282|%p67, %r281, %r168, %r163, %r165;
	mov.b32 	%f2180, %r282;
	neg.f32 	%f2181, %f2055;
	selp.f32 	%f2182, %f2055, %f2181, %p48;
	add.f32 	%f2183, %f2182, %f2180;
	mov.b32 	%r283, %f2059;
	shfl.sync.bfly.b32 	%r284|%p68, %r283, %r168, %r163, %r165;
	mov.b32 	%f2184, %r284;
	neg.f32 	%f2185, %f2059;
	selp.f32 	%f2186, %f2059, %f2185, %p48;
	add.f32 	%f2187, %f2186, %f2184;
	mov.b32 	%r285, %f2063;
	shfl.sync.bfly.b32 	%r286|%p69, %r285, %r168, %r163, %r165;
	mov.b32 	%f2188, %r286;
	neg.f32 	%f2189, %f2063;
	selp.f32 	%f2190, %f2063, %f2189, %p48;
	add.f32 	%f2191, %f2190, %f2188;
	mov.b32 	%r287, %f2067;
	shfl.sync.bfly.b32 	%r288|%p70, %r287, %r168, %r163, %r165;
	mov.b32 	%f2192, %r288;
	neg.f32 	%f2193, %f2067;
	selp.f32 	%f2194, %f2067, %f2193, %p48;
	add.f32 	%f2195, %f2194, %f2192;
	mov.b32 	%r289, %f2071;
	shfl.sync.bfly.b32 	%r290|%p71, %r289, %r168, %r163, %r165;
	mov.b32 	%f2196, %r290;
	neg.f32 	%f2197, %f2071;
	selp.f32 	%f2198, %f2071, %f2197, %p48;
	add.f32 	%f2199, %f2198, %f2196;
	mov.b32 	%r291, %f2075;
	shfl.sync.bfly.b32 	%r292|%p72, %r291, %r168, %r163, %r165;
	mov.b32 	%f2200, %r292;
	neg.f32 	%f2201, %f2075;
	selp.f32 	%f2202, %f2075, %f2201, %p48;
	add.f32 	%f2203, %f2202, %f2200;
	mov.b32 	%r293, %f2079;
	shfl.sync.bfly.b32 	%r294|%p73, %r293, %r168, %r163, %r165;
	mov.b32 	%f2204, %r294;
	neg.f32 	%f2205, %f2079;
	selp.f32 	%f2206, %f2079, %f2205, %p48;
	add.f32 	%f2207, %f2206, %f2204;
	mov.b32 	%r295, %f2083;
	shfl.sync.bfly.b32 	%r296|%p74, %r295, %r168, %r163, %r165;
	mov.b32 	%f2208, %r296;
	neg.f32 	%f2209, %f2083;
	selp.f32 	%f2210, %f2083, %f2209, %p48;
	add.f32 	%f2211, %f2210, %f2208;
	mov.b32 	%r297, %f2087;
	shfl.sync.bfly.b32 	%r298|%p75, %r297, %r168, %r163, %r165;
	mov.b32 	%f2212, %r298;
	neg.f32 	%f2213, %f2087;
	selp.f32 	%f2214, %f2087, %f2213, %p48;
	add.f32 	%f2215, %f2214, %f2212;
	mov.b32 	%r299, %f2091;
	shfl.sync.bfly.b32 	%r300|%p76, %r299, %r168, %r163, %r165;
	mov.b32 	%f2216, %r300;
	neg.f32 	%f2217, %f2091;
	selp.f32 	%f2218, %f2091, %f2217, %p48;
	add.f32 	%f2219, %f2218, %f2216;
	mov.b32 	%r301, %f2095;
	shfl.sync.bfly.b32 	%r302|%p77, %r301, %r168, %r163, %r165;
	mov.b32 	%f2220, %r302;
	neg.f32 	%f2221, %f2095;
	selp.f32 	%f2222, %f2095, %f2221, %p48;
	add.f32 	%f2223, %f2222, %f2220;
	mov.b32 	%r303, %f2099;
	shfl.sync.bfly.b32 	%r304|%p78, %r303, %r168, %r163, %r165;
	mov.b32 	%f2224, %r304;
	neg.f32 	%f2225, %f2099;
	selp.f32 	%f2226, %f2099, %f2225, %p48;
	add.f32 	%f2227, %f2226, %f2224;
	mov.b32 	%r305, %f2103;
	shfl.sync.bfly.b32 	%r306|%p79, %r305, %r168, %r163, %r165;
	mov.b32 	%f2228, %r306;
	neg.f32 	%f2229, %f2103;
	selp.f32 	%f2230, %f2103, %f2229, %p48;
	add.f32 	%f2231, %f2230, %f2228;
	mov.b32 	%r307, %f2107;
	shfl.sync.bfly.b32 	%r308|%p80, %r307, %r168, %r163, %r165;
	mov.b32 	%f2232, %r308;
	neg.f32 	%f2233, %f2107;
	selp.f32 	%f2234, %f2107, %f2233, %p48;
	add.f32 	%f2235, %f2234, %f2232;
	add.f32 	%f2236, %f2111, %f2119;
	sub.f32 	%f2237, %f2111, %f2119;
	add.f32 	%f2238, %f2115, %f2123;
	sub.f32 	%f2239, %f2115, %f2123;
	add.f32 	%f2240, %f2127, %f2135;
	sub.f32 	%f2241, %f2127, %f2135;
	add.f32 	%f2242, %f2131, %f2139;
	sub.f32 	%f2243, %f2131, %f2139;
	add.f32 	%f2244, %f2143, %f2151;
	sub.f32 	%f2245, %f2143, %f2151;
	add.f32 	%f2246, %f2147, %f2155;
	sub.f32 	%f2247, %f2147, %f2155;
	add.f32 	%f2248, %f2159, %f2167;
	sub.f32 	%f2249, %f2159, %f2167;
	add.f32 	%f2250, %f2163, %f2171;
	sub.f32 	%f2251, %f2163, %f2171;
	add.f32 	%f2252, %f2175, %f2183;
	sub.f32 	%f2253, %f2175, %f2183;
	add.f32 	%f2254, %f2179, %f2187;
	sub.f32 	%f2255, %f2179, %f2187;
	add.f32 	%f2256, %f2191, %f2199;
	sub.f32 	%f2257, %f2191, %f2199;
	add.f32 	%f2258, %f2195, %f2203;
	sub.f32 	%f2259, %f2195, %f2203;
	add.f32 	%f2260, %f2207, %f2215;
	sub.f32 	%f2261, %f2207, %f2215;
	add.f32 	%f2262, %f2211, %f2219;
	sub.f32 	%f2263, %f2211, %f2219;
	add.f32 	%f2264, %f2223, %f2231;
	sub.f32 	%f2265, %f2223, %f2231;
	add.f32 	%f2266, %f2227, %f2235;
	sub.f32 	%f2267, %f2227, %f2235;
	add.f32 	%f2268, %f2236, %f2240;
	sub.f32 	%f2269, %f2236, %f2240;
	add.f32 	%f2270, %f2238, %f2242;
	sub.f32 	%f2271, %f2238, %f2242;
	add.f32 	%f2272, %f2237, %f2241;
	sub.f32 	%f2273, %f2237, %f2241;
	add.f32 	%f2274, %f2239, %f2243;
	sub.f32 	%f2275, %f2239, %f2243;
	add.f32 	%f2276, %f2244, %f2248;
	sub.f32 	%f2277, %f2244, %f2248;
	add.f32 	%f2278, %f2246, %f2250;
	sub.f32 	%f2279, %f2246, %f2250;
	add.f32 	%f2280, %f2245, %f2249;
	sub.f32 	%f2281, %f2245, %f2249;
	add.f32 	%f2282, %f2247, %f2251;
	sub.f32 	%f2283, %f2247, %f2251;
	add.f32 	%f2284, %f2252, %f2256;
	sub.f32 	%f2285, %f2252, %f2256;
	add.f32 	%f2286, %f2254, %f2258;
	sub.f32 	%f2287, %f2254, %f2258;
	add.f32 	%f2288, %f2253, %f2257;
	sub.f32 	%f2289, %f2253, %f2257;
	add.f32 	%f2290, %f2255, %f2259;
	sub.f32 	%f2291, %f2255, %f2259;
	add.f32 	%f2292, %f2260, %f2264;
	sub.f32 	%f2293, %f2260, %f2264;
	add.f32 	%f2294, %f2262, %f2266;
	sub.f32 	%f2295, %f2262, %f2266;
	add.f32 	%f2296, %f2261, %f2265;
	sub.f32 	%f2297, %f2261, %f2265;
	add.f32 	%f2298, %f2263, %f2267;
	sub.f32 	%f2299, %f2263, %f2267;
	add.f32 	%f2300, %f2268, %f2276;
	sub.f32 	%f2301, %f2268, %f2276;
	add.f32 	%f2302, %f2270, %f2278;
	sub.f32 	%f2303, %f2270, %f2278;
	add.f32 	%f2304, %f2272, %f2280;
	sub.f32 	%f2305, %f2272, %f2280;
	add.f32 	%f2306, %f2274, %f2282;
	sub.f32 	%f2307, %f2274, %f2282;
	add.f32 	%f2308, %f2269, %f2277;
	sub.f32 	%f2309, %f2269, %f2277;
	add.f32 	%f2310, %f2271, %f2279;
	sub.f32 	%f2311, %f2271, %f2279;
	add.f32 	%f2312, %f2273, %f2281;
	sub.f32 	%f2313, %f2273, %f2281;
	add.f32 	%f2314, %f2275, %f2283;
	sub.f32 	%f2315, %f2275, %f2283;
	add.f32 	%f2316, %f2284, %f2292;
	sub.f32 	%f2317, %f2284, %f2292;
	add.f32 	%f2318, %f2286, %f2294;
	sub.f32 	%f2319, %f2286, %f2294;
	add.f32 	%f2320, %f2288, %f2296;
	sub.f32 	%f2321, %f2288, %f2296;
	add.f32 	%f2322, %f2290, %f2298;
	sub.f32 	%f2323, %f2290, %f2298;
	add.f32 	%f2324, %f2285, %f2293;
	sub.f32 	%f2325, %f2285, %f2293;
	add.f32 	%f2326, %f2287, %f2295;
	sub.f32 	%f2327, %f2287, %f2295;
	add.f32 	%f2328, %f2289, %f2297;
	sub.f32 	%f2329, %f2289, %f2297;
	add.f32 	%f2330, %f2291, %f2299;
	sub.f32 	%f2331, %f2291, %f2299;
	add.f32 	%f356, %f2300, %f2316;
	sub.f32 	%f357, %f2300, %f2316;
	add.f32 	%f358, %f2302, %f2318;
	sub.f32 	%f359, %f2302, %f2318;
	add.f32 	%f360, %f2304, %f2320;
	sub.f32 	%f361, %f2304, %f2320;
	add.f32 	%f362, %f2306, %f2322;
	sub.f32 	%f363, %f2306, %f2322;
	add.f32 	%f364, %f2308, %f2324;
	sub.f32 	%f365, %f2308, %f2324;
	add.f32 	%f366, %f2310, %f2326;
	sub.f32 	%f367, %f2310, %f2326;
	add.f32 	%f368, %f2312, %f2328;
	sub.f32 	%f369, %f2312, %f2328;
	add.f32 	%f370, %f2314, %f2330;
	sub.f32 	%f371, %f2314, %f2330;
	add.f32 	%f372, %f2301, %f2317;
	sub.f32 	%f373, %f2301, %f2317;
	add.f32 	%f374, %f2303, %f2319;
	sub.f32 	%f375, %f2303, %f2319;
	add.f32 	%f376, %f2305, %f2321;
	sub.f32 	%f377, %f2305, %f2321;
	add.f32 	%f378, %f2307, %f2323;
	sub.f32 	%f379, %f2307, %f2323;
	add.f32 	%f380, %f2309, %f2325;
	sub.f32 	%f381, %f2309, %f2325;
	add.f32 	%f382, %f2311, %f2327;
	sub.f32 	%f383, %f2311, %f2327;
	add.f32 	%f384, %f2313, %f2329;
	sub.f32 	%f385, %f2313, %f2329;
	add.f32 	%f386, %f2315, %f2331;
	sub.f32 	%f387, %f2315, %f2331;
	abs.f32 	%f2332, %f356;
	abs.f32 	%f2333, %f358;
	max.f32 	%f2334, %f2332, %f2333;
	mov.f32 	%f1883, 0f00000000;
	max.f32 	%f2335, %f1883, %f2334;
	abs.f32 	%f2336, %f360;
	abs.f32 	%f2337, %f362;
	max.f32 	%f2338, %f2336, %f2337;
	max.f32 	%f2339, %f2335, %f2338;
	abs.f32 	%f2340, %f364;
	abs.f32 	%f2341, %f366;
	max.f32 	%f2342, %f2340, %f2341;
	max.f32 	%f2343, %f2339, %f2342;
	abs.f32 	%f2344, %f368;
	abs.f32 	%f2345, %f370;
	max.f32 	%f2346, %f2344, %f2345;
	max.f32 	%f2347, %f2343, %f2346;
	abs.f32 	%f2348, %f372;
	abs.f32 	%f2349, %f374;
	max.f32 	%f2350, %f2348, %f2349;
	max.f32 	%f2351, %f2347, %f2350;
	abs.f32 	%f2352, %f376;
	abs.f32 	%f2353, %f378;
	max.f32 	%f2354, %f2352, %f2353;
	max.f32 	%f2355, %f2351, %f2354;
	abs.f32 	%f2356, %f380;
	abs.f32 	%f2357, %f382;
	max.f32 	%f2358, %f2356, %f2357;
	max.f32 	%f2359, %f2355, %f2358;
	abs.f32 	%f2360, %f384;
	abs.f32 	%f2361, %f386;
	max.f32 	%f2362, %f2360, %f2361;
	max.f32 	%f2363, %f2359, %f2362;
	abs.f32 	%f2364, %f357;
	abs.f32 	%f2365, %f359;
	max.f32 	%f2366, %f2364, %f2365;
	max.f32 	%f2367, %f2363, %f2366;
	abs.f32 	%f2368, %f361;
	abs.f32 	%f2369, %f363;
	max.f32 	%f2370, %f2368, %f2369;
	max.f32 	%f2371, %f2367, %f2370;
	abs.f32 	%f2372, %f365;
	abs.f32 	%f2373, %f367;
	max.f32 	%f2374, %f2372, %f2373;
	max.f32 	%f2375, %f2371, %f2374;
	abs.f32 	%f2376, %f369;
	abs.f32 	%f2377, %f371;
	max.f32 	%f2378, %f2376, %f2377;
	max.f32 	%f2379, %f2375, %f2378;
	abs.f32 	%f2380, %f373;
	abs.f32 	%f2381, %f375;
	max.f32 	%f2382, %f2380, %f2381;
	max.f32 	%f2383, %f2379, %f2382;
	abs.f32 	%f2384, %f377;
	abs.f32 	%f2385, %f379;
	max.f32 	%f2386, %f2384, %f2385;
	max.f32 	%f2387, %f2383, %f2386;
	abs.f32 	%f2388, %f381;
	abs.f32 	%f2389, %f383;
	max.f32 	%f2390, %f2388, %f2389;
	max.f32 	%f2391, %f2387, %f2390;
	abs.f32 	%f2392, %f385;
	abs.f32 	%f2393, %f387;
	max.f32 	%f2394, %f2392, %f2393;
	max.f32 	%f2395, %f2391, %f2394;
	shl.b32 	%r309, %r14, 3;
	shr.s32 	%r310, %r766, 31;
	shr.u32 	%r311, %r310, 25;
	add.s32 	%r312, %r766, %r311;
	shr.s32 	%r16, %r312, 7;
	add.s32 	%r17, %r309, %r16;
	mov.b32 	%r313, %f2395;
	shfl.sync.bfly.b32 	%r314|%p81, %r313, %r164, %r163, %r165;
	mov.b32 	%f2396, %r314;
	max.f32 	%f2397, %f2395, %f2396;
	mov.b32 	%r315, %f2397;
	shfl.sync.bfly.b32 	%r316|%p82, %r315, %r168, %r163, %r165;
	mov.b32 	%f2398, %r316;
	max.f32 	%f388, %f2397, %f2398;
	setp.eq.f32 	%p83, %f388, 0f00000000;
	mov.f32 	%f4900, %f1883;
	@%p83 bra 	$L__BB30_20;
	rcp.rn.f32 	%f4900, %f388;
$L__BB30_20:
	mul.f32 	%f2399, %f4900, 0f42FE0000;
	mul.f32 	%f2400, %f2399, %f356;
	cvt.rni.f32.f32 	%f2401, %f2400;
	neg.f32 	%f2402, %f356;
	div.rn.f32 	%f2403, %f388, 0f42FE0000;
	fma.rn.f32 	%f2404, %f2401, %f2403, %f2402;
	fma.rn.f32 	%f2406, %f2404, %f2404, %f1883;
	mul.f32 	%f2407, %f2399, %f358;
	cvt.rni.f32.f32 	%f2408, %f2407;
	neg.f32 	%f2409, %f358;
	fma.rn.f32 	%f2410, %f2408, %f2403, %f2409;
	fma.rn.f32 	%f2411, %f2410, %f2410, %f2406;
	mul.f32 	%f2412, %f2399, %f360;
	cvt.rni.f32.f32 	%f2413, %f2412;
	neg.f32 	%f2414, %f360;
	fma.rn.f32 	%f2415, %f2413, %f2403, %f2414;
	fma.rn.f32 	%f2416, %f2415, %f2415, %f2411;
	mul.f32 	%f2417, %f2399, %f362;
	cvt.rni.f32.f32 	%f2418, %f2417;
	neg.f32 	%f2419, %f362;
	fma.rn.f32 	%f2420, %f2418, %f2403, %f2419;
	fma.rn.f32 	%f2421, %f2420, %f2420, %f2416;
	mul.f32 	%f2422, %f2399, %f364;
	cvt.rni.f32.f32 	%f2423, %f2422;
	neg.f32 	%f2424, %f364;
	fma.rn.f32 	%f2425, %f2423, %f2403, %f2424;
	fma.rn.f32 	%f2426, %f2425, %f2425, %f2421;
	mul.f32 	%f2427, %f2399, %f366;
	cvt.rni.f32.f32 	%f2428, %f2427;
	neg.f32 	%f2429, %f366;
	fma.rn.f32 	%f2430, %f2428, %f2403, %f2429;
	fma.rn.f32 	%f2431, %f2430, %f2430, %f2426;
	mul.f32 	%f2432, %f2399, %f368;
	cvt.rni.f32.f32 	%f2433, %f2432;
	neg.f32 	%f2434, %f368;
	fma.rn.f32 	%f2435, %f2433, %f2403, %f2434;
	fma.rn.f32 	%f2436, %f2435, %f2435, %f2431;
	mul.f32 	%f2437, %f2399, %f370;
	cvt.rni.f32.f32 	%f2438, %f2437;
	neg.f32 	%f2439, %f370;
	fma.rn.f32 	%f2440, %f2438, %f2403, %f2439;
	fma.rn.f32 	%f2441, %f2440, %f2440, %f2436;
	mul.f32 	%f2442, %f2399, %f372;
	cvt.rni.f32.f32 	%f2443, %f2442;
	neg.f32 	%f2444, %f372;
	fma.rn.f32 	%f2445, %f2443, %f2403, %f2444;
	fma.rn.f32 	%f2446, %f2445, %f2445, %f2441;
	mul.f32 	%f2447, %f2399, %f374;
	cvt.rni.f32.f32 	%f2448, %f2447;
	neg.f32 	%f2449, %f374;
	fma.rn.f32 	%f2450, %f2448, %f2403, %f2449;
	fma.rn.f32 	%f2451, %f2450, %f2450, %f2446;
	mul.f32 	%f2452, %f2399, %f376;
	cvt.rni.f32.f32 	%f2453, %f2452;
	neg.f32 	%f2454, %f376;
	fma.rn.f32 	%f2455, %f2453, %f2403, %f2454;
	fma.rn.f32 	%f2456, %f2455, %f2455, %f2451;
	mul.f32 	%f2457, %f2399, %f378;
	cvt.rni.f32.f32 	%f2458, %f2457;
	neg.f32 	%f2459, %f378;
	fma.rn.f32 	%f2460, %f2458, %f2403, %f2459;
	fma.rn.f32 	%f2461, %f2460, %f2460, %f2456;
	mul.f32 	%f2462, %f2399, %f380;
	cvt.rni.f32.f32 	%f2463, %f2462;
	neg.f32 	%f2464, %f380;
	fma.rn.f32 	%f2465, %f2463, %f2403, %f2464;
	fma.rn.f32 	%f2466, %f2465, %f2465, %f2461;
	mul.f32 	%f2467, %f2399, %f382;
	cvt.rni.f32.f32 	%f2468, %f2467;
	neg.f32 	%f2469, %f382;
	fma.rn.f32 	%f2470, %f2468, %f2403, %f2469;
	fma.rn.f32 	%f2471, %f2470, %f2470, %f2466;
	mul.f32 	%f2472, %f2399, %f384;
	cvt.rni.f32.f32 	%f2473, %f2472;
	neg.f32 	%f2474, %f384;
	fma.rn.f32 	%f2475, %f2473, %f2403, %f2474;
	fma.rn.f32 	%f2476, %f2475, %f2475, %f2471;
	mul.f32 	%f2477, %f2399, %f386;
	cvt.rni.f32.f32 	%f2478, %f2477;
	neg.f32 	%f2479, %f386;
	fma.rn.f32 	%f2480, %f2478, %f2403, %f2479;
	fma.rn.f32 	%f2481, %f2480, %f2480, %f2476;
	mul.f32 	%f2482, %f2399, %f357;
	cvt.rni.f32.f32 	%f2483, %f2482;
	neg.f32 	%f2484, %f357;
	fma.rn.f32 	%f2485, %f2483, %f2403, %f2484;
	fma.rn.f32 	%f2486, %f2485, %f2485, %f2481;
	mul.f32 	%f2487, %f2399, %f359;
	cvt.rni.f32.f32 	%f2488, %f2487;
	neg.f32 	%f2489, %f359;
	fma.rn.f32 	%f2490, %f2488, %f2403, %f2489;
	fma.rn.f32 	%f2491, %f2490, %f2490, %f2486;
	mul.f32 	%f2492, %f2399, %f361;
	cvt.rni.f32.f32 	%f2493, %f2492;
	neg.f32 	%f2494, %f361;
	fma.rn.f32 	%f2495, %f2493, %f2403, %f2494;
	fma.rn.f32 	%f2496, %f2495, %f2495, %f2491;
	mul.f32 	%f2497, %f2399, %f363;
	cvt.rni.f32.f32 	%f2498, %f2497;
	neg.f32 	%f2499, %f363;
	fma.rn.f32 	%f2500, %f2498, %f2403, %f2499;
	fma.rn.f32 	%f2501, %f2500, %f2500, %f2496;
	mul.f32 	%f2502, %f2399, %f365;
	cvt.rni.f32.f32 	%f2503, %f2502;
	neg.f32 	%f2504, %f365;
	fma.rn.f32 	%f2505, %f2503, %f2403, %f2504;
	fma.rn.f32 	%f2506, %f2505, %f2505, %f2501;
	mul.f32 	%f2507, %f2399, %f367;
	cvt.rni.f32.f32 	%f2508, %f2507;
	neg.f32 	%f2509, %f367;
	fma.rn.f32 	%f2510, %f2508, %f2403, %f2509;
	fma.rn.f32 	%f2511, %f2510, %f2510, %f2506;
	mul.f32 	%f2512, %f2399, %f369;
	cvt.rni.f32.f32 	%f2513, %f2512;
	neg.f32 	%f2514, %f369;
	fma.rn.f32 	%f2515, %f2513, %f2403, %f2514;
	fma.rn.f32 	%f2516, %f2515, %f2515, %f2511;
	mul.f32 	%f2517, %f2399, %f371;
	cvt.rni.f32.f32 	%f2518, %f2517;
	neg.f32 	%f2519, %f371;
	fma.rn.f32 	%f2520, %f2518, %f2403, %f2519;
	fma.rn.f32 	%f2521, %f2520, %f2520, %f2516;
	mul.f32 	%f2522, %f2399, %f373;
	cvt.rni.f32.f32 	%f2523, %f2522;
	neg.f32 	%f2524, %f373;
	fma.rn.f32 	%f2525, %f2523, %f2403, %f2524;
	fma.rn.f32 	%f2526, %f2525, %f2525, %f2521;
	mul.f32 	%f2527, %f2399, %f375;
	cvt.rni.f32.f32 	%f2528, %f2527;
	neg.f32 	%f2529, %f375;
	fma.rn.f32 	%f2530, %f2528, %f2403, %f2529;
	fma.rn.f32 	%f2531, %f2530, %f2530, %f2526;
	mul.f32 	%f2532, %f2399, %f377;
	cvt.rni.f32.f32 	%f2533, %f2532;
	neg.f32 	%f2534, %f377;
	fma.rn.f32 	%f2535, %f2533, %f2403, %f2534;
	fma.rn.f32 	%f2536, %f2535, %f2535, %f2531;
	mul.f32 	%f2537, %f2399, %f379;
	cvt.rni.f32.f32 	%f2538, %f2537;
	neg.f32 	%f2539, %f379;
	fma.rn.f32 	%f2540, %f2538, %f2403, %f2539;
	fma.rn.f32 	%f2541, %f2540, %f2540, %f2536;
	mul.f32 	%f2542, %f2399, %f381;
	cvt.rni.f32.f32 	%f2543, %f2542;
	neg.f32 	%f2544, %f381;
	fma.rn.f32 	%f2545, %f2543, %f2403, %f2544;
	fma.rn.f32 	%f2546, %f2545, %f2545, %f2541;
	mul.f32 	%f2547, %f2399, %f383;
	cvt.rni.f32.f32 	%f2548, %f2547;
	neg.f32 	%f2549, %f383;
	fma.rn.f32 	%f2550, %f2548, %f2403, %f2549;
	fma.rn.f32 	%f2551, %f2550, %f2550, %f2546;
	mul.f32 	%f2552, %f2399, %f385;
	cvt.rni.f32.f32 	%f2553, %f2552;
	neg.f32 	%f2554, %f385;
	fma.rn.f32 	%f2555, %f2553, %f2403, %f2554;
	fma.rn.f32 	%f2556, %f2555, %f2555, %f2551;
	mul.f32 	%f2557, %f2399, %f387;
	cvt.rni.f32.f32 	%f2558, %f2557;
	neg.f32 	%f2559, %f387;
	fma.rn.f32 	%f2560, %f2558, %f2403, %f2559;
	fma.rn.f32 	%f2561, %f2560, %f2560, %f2556;
	mov.b32 	%r317, %f2561;
	mov.u32 	%r318, 31;
	mov.u32 	%r319, 2;
	mov.u32 	%r320, -1;
	shfl.sync.bfly.b32 	%r321|%p84, %r317, %r319, %r318, %r320;
	mov.b32 	%f2562, %r321;
	add.f32 	%f2563, %f2561, %f2562;
	mov.b32 	%r322, %f2563;
	mov.u32 	%r323, 1;
	shfl.sync.bfly.b32 	%r324|%p85, %r322, %r323, %r318, %r320;
	mov.b32 	%f2564, %r324;
	add.f32 	%f2565, %f2563, %f2564;
	min.f32 	%f2566, %f2565, 0f7F7FC99E;
	mul.f32 	%f2567, %f4900, 0f42FD199A;
	mul.f32 	%f2568, %f2567, %f356;
	cvt.rni.f32.f32 	%f2569, %f2568;
	div.rn.f32 	%f2570, %f388, 0f42FD199A;
	fma.rn.f32 	%f2571, %f2569, %f2570, %f2402;
	fma.rn.f32 	%f2572, %f2571, %f2571, %f1883;
	mul.f32 	%f2573, %f2567, %f358;
	cvt.rni.f32.f32 	%f2574, %f2573;
	fma.rn.f32 	%f2575, %f2574, %f2570, %f2409;
	fma.rn.f32 	%f2576, %f2575, %f2575, %f2572;
	mul.f32 	%f2577, %f2567, %f360;
	cvt.rni.f32.f32 	%f2578, %f2577;
	fma.rn.f32 	%f2579, %f2578, %f2570, %f2414;
	fma.rn.f32 	%f2580, %f2579, %f2579, %f2576;
	mul.f32 	%f2581, %f2567, %f362;
	cvt.rni.f32.f32 	%f2582, %f2581;
	fma.rn.f32 	%f2583, %f2582, %f2570, %f2419;
	fma.rn.f32 	%f2584, %f2583, %f2583, %f2580;
	mul.f32 	%f2585, %f2567, %f364;
	cvt.rni.f32.f32 	%f2586, %f2585;
	fma.rn.f32 	%f2587, %f2586, %f2570, %f2424;
	fma.rn.f32 	%f2588, %f2587, %f2587, %f2584;
	mul.f32 	%f2589, %f2567, %f366;
	cvt.rni.f32.f32 	%f2590, %f2589;
	fma.rn.f32 	%f2591, %f2590, %f2570, %f2429;
	fma.rn.f32 	%f2592, %f2591, %f2591, %f2588;
	mul.f32 	%f2593, %f2567, %f368;
	cvt.rni.f32.f32 	%f2594, %f2593;
	fma.rn.f32 	%f2595, %f2594, %f2570, %f2434;
	fma.rn.f32 	%f2596, %f2595, %f2595, %f2592;
	mul.f32 	%f2597, %f2567, %f370;
	cvt.rni.f32.f32 	%f2598, %f2597;
	fma.rn.f32 	%f2599, %f2598, %f2570, %f2439;
	fma.rn.f32 	%f2600, %f2599, %f2599, %f2596;
	mul.f32 	%f2601, %f2567, %f372;
	cvt.rni.f32.f32 	%f2602, %f2601;
	fma.rn.f32 	%f2603, %f2602, %f2570, %f2444;
	fma.rn.f32 	%f2604, %f2603, %f2603, %f2600;
	mul.f32 	%f2605, %f2567, %f374;
	cvt.rni.f32.f32 	%f2606, %f2605;
	fma.rn.f32 	%f2607, %f2606, %f2570, %f2449;
	fma.rn.f32 	%f2608, %f2607, %f2607, %f2604;
	mul.f32 	%f2609, %f2567, %f376;
	cvt.rni.f32.f32 	%f2610, %f2609;
	fma.rn.f32 	%f2611, %f2610, %f2570, %f2454;
	fma.rn.f32 	%f2612, %f2611, %f2611, %f2608;
	mul.f32 	%f2613, %f2567, %f378;
	cvt.rni.f32.f32 	%f2614, %f2613;
	fma.rn.f32 	%f2615, %f2614, %f2570, %f2459;
	fma.rn.f32 	%f2616, %f2615, %f2615, %f2612;
	mul.f32 	%f2617, %f2567, %f380;
	cvt.rni.f32.f32 	%f2618, %f2617;
	fma.rn.f32 	%f2619, %f2618, %f2570, %f2464;
	fma.rn.f32 	%f2620, %f2619, %f2619, %f2616;
	mul.f32 	%f2621, %f2567, %f382;
	cvt.rni.f32.f32 	%f2622, %f2621;
	fma.rn.f32 	%f2623, %f2622, %f2570, %f2469;
	fma.rn.f32 	%f2624, %f2623, %f2623, %f2620;
	mul.f32 	%f2625, %f2567, %f384;
	cvt.rni.f32.f32 	%f2626, %f2625;
	fma.rn.f32 	%f2627, %f2626, %f2570, %f2474;
	fma.rn.f32 	%f2628, %f2627, %f2627, %f2624;
	mul.f32 	%f2629, %f2567, %f386;
	cvt.rni.f32.f32 	%f2630, %f2629;
	fma.rn.f32 	%f2631, %f2630, %f2570, %f2479;
	fma.rn.f32 	%f2632, %f2631, %f2631, %f2628;
	mul.f32 	%f2633, %f2567, %f357;
	cvt.rni.f32.f32 	%f2634, %f2633;
	fma.rn.f32 	%f2635, %f2634, %f2570, %f2484;
	fma.rn.f32 	%f2636, %f2635, %f2635, %f2632;
	mul.f32 	%f2637, %f2567, %f359;
	cvt.rni.f32.f32 	%f2638, %f2637;
	fma.rn.f32 	%f2639, %f2638, %f2570, %f2489;
	fma.rn.f32 	%f2640, %f2639, %f2639, %f2636;
	mul.f32 	%f2641, %f2567, %f361;
	cvt.rni.f32.f32 	%f2642, %f2641;
	fma.rn.f32 	%f2643, %f2642, %f2570, %f2494;
	fma.rn.f32 	%f2644, %f2643, %f2643, %f2640;
	mul.f32 	%f2645, %f2567, %f363;
	cvt.rni.f32.f32 	%f2646, %f2645;
	fma.rn.f32 	%f2647, %f2646, %f2570, %f2499;
	fma.rn.f32 	%f2648, %f2647, %f2647, %f2644;
	mul.f32 	%f2649, %f2567, %f365;
	cvt.rni.f32.f32 	%f2650, %f2649;
	fma.rn.f32 	%f2651, %f2650, %f2570, %f2504;
	fma.rn.f32 	%f2652, %f2651, %f2651, %f2648;
	mul.f32 	%f2653, %f2567, %f367;
	cvt.rni.f32.f32 	%f2654, %f2653;
	fma.rn.f32 	%f2655, %f2654, %f2570, %f2509;
	fma.rn.f32 	%f2656, %f2655, %f2655, %f2652;
	mul.f32 	%f2657, %f2567, %f369;
	cvt.rni.f32.f32 	%f2658, %f2657;
	fma.rn.f32 	%f2659, %f2658, %f2570, %f2514;
	fma.rn.f32 	%f2660, %f2659, %f2659, %f2656;
	mul.f32 	%f2661, %f2567, %f371;
	cvt.rni.f32.f32 	%f2662, %f2661;
	fma.rn.f32 	%f2663, %f2662, %f2570, %f2519;
	fma.rn.f32 	%f2664, %f2663, %f2663, %f2660;
	mul.f32 	%f2665, %f2567, %f373;
	cvt.rni.f32.f32 	%f2666, %f2665;
	fma.rn.f32 	%f2667, %f2666, %f2570, %f2524;
	fma.rn.f32 	%f2668, %f2667, %f2667, %f2664;
	mul.f32 	%f2669, %f2567, %f375;
	cvt.rni.f32.f32 	%f2670, %f2669;
	fma.rn.f32 	%f2671, %f2670, %f2570, %f2529;
	fma.rn.f32 	%f2672, %f2671, %f2671, %f2668;
	mul.f32 	%f2673, %f2567, %f377;
	cvt.rni.f32.f32 	%f2674, %f2673;
	fma.rn.f32 	%f2675, %f2674, %f2570, %f2534;
	fma.rn.f32 	%f2676, %f2675, %f2675, %f2672;
	mul.f32 	%f2677, %f2567, %f379;
	cvt.rni.f32.f32 	%f2678, %f2677;
	fma.rn.f32 	%f2679, %f2678, %f2570, %f2539;
	fma.rn.f32 	%f2680, %f2679, %f2679, %f2676;
	mul.f32 	%f2681, %f2567, %f381;
	cvt.rni.f32.f32 	%f2682, %f2681;
	fma.rn.f32 	%f2683, %f2682, %f2570, %f2544;
	fma.rn.f32 	%f2684, %f2683, %f2683, %f2680;
	mul.f32 	%f2685, %f2567, %f383;
	cvt.rni.f32.f32 	%f2686, %f2685;
	fma.rn.f32 	%f2687, %f2686, %f2570, %f2549;
	fma.rn.f32 	%f2688, %f2687, %f2687, %f2684;
	mul.f32 	%f2689, %f2567, %f385;
	cvt.rni.f32.f32 	%f2690, %f2689;
	fma.rn.f32 	%f2691, %f2690, %f2570, %f2554;
	fma.rn.f32 	%f2692, %f2691, %f2691, %f2688;
	mul.f32 	%f2693, %f2567, %f387;
	cvt.rni.f32.f32 	%f2694, %f2693;
	fma.rn.f32 	%f2695, %f2694, %f2570, %f2559;
	fma.rn.f32 	%f2696, %f2695, %f2695, %f2692;
	mov.b32 	%r325, %f2696;
	shfl.sync.bfly.b32 	%r326|%p86, %r325, %r319, %r318, %r320;
	mov.b32 	%f2697, %r326;
	add.f32 	%f2698, %f2696, %f2697;
	mov.b32 	%r327, %f2698;
	shfl.sync.bfly.b32 	%r328|%p87, %r327, %r323, %r318, %r320;
	mov.b32 	%f2699, %r328;
	add.f32 	%f2700, %f2698, %f2699;
	setp.lt.f32 	%p88, %f2700, %f2566;
	selp.f32 	%f2701, %f2700, %f2566, %p88;
	selp.f32 	%f2702, 0f42FD199A, 0f42FE0000, %p88;
	mul.f32 	%f2703, %f4900, 0f42FC3333;
	mul.f32 	%f2704, %f2703, %f356;
	cvt.rni.f32.f32 	%f2705, %f2704;
	div.rn.f32 	%f2706, %f388, 0f42FC3333;
	fma.rn.f32 	%f2707, %f2705, %f2706, %f2402;
	fma.rn.f32 	%f2708, %f2707, %f2707, %f1883;
	mul.f32 	%f2709, %f2703, %f358;
	cvt.rni.f32.f32 	%f2710, %f2709;
	fma.rn.f32 	%f2711, %f2710, %f2706, %f2409;
	fma.rn.f32 	%f2712, %f2711, %f2711, %f2708;
	mul.f32 	%f2713, %f2703, %f360;
	cvt.rni.f32.f32 	%f2714, %f2713;
	fma.rn.f32 	%f2715, %f2714, %f2706, %f2414;
	fma.rn.f32 	%f2716, %f2715, %f2715, %f2712;
	mul.f32 	%f2717, %f2703, %f362;
	cvt.rni.f32.f32 	%f2718, %f2717;
	fma.rn.f32 	%f2719, %f2718, %f2706, %f2419;
	fma.rn.f32 	%f2720, %f2719, %f2719, %f2716;
	mul.f32 	%f2721, %f2703, %f364;
	cvt.rni.f32.f32 	%f2722, %f2721;
	fma.rn.f32 	%f2723, %f2722, %f2706, %f2424;
	fma.rn.f32 	%f2724, %f2723, %f2723, %f2720;
	mul.f32 	%f2725, %f2703, %f366;
	cvt.rni.f32.f32 	%f2726, %f2725;
	fma.rn.f32 	%f2727, %f2726, %f2706, %f2429;
	fma.rn.f32 	%f2728, %f2727, %f2727, %f2724;
	mul.f32 	%f2729, %f2703, %f368;
	cvt.rni.f32.f32 	%f2730, %f2729;
	fma.rn.f32 	%f2731, %f2730, %f2706, %f2434;
	fma.rn.f32 	%f2732, %f2731, %f2731, %f2728;
	mul.f32 	%f2733, %f2703, %f370;
	cvt.rni.f32.f32 	%f2734, %f2733;
	fma.rn.f32 	%f2735, %f2734, %f2706, %f2439;
	fma.rn.f32 	%f2736, %f2735, %f2735, %f2732;
	mul.f32 	%f2737, %f2703, %f372;
	cvt.rni.f32.f32 	%f2738, %f2737;
	fma.rn.f32 	%f2739, %f2738, %f2706, %f2444;
	fma.rn.f32 	%f2740, %f2739, %f2739, %f2736;
	mul.f32 	%f2741, %f2703, %f374;
	cvt.rni.f32.f32 	%f2742, %f2741;
	fma.rn.f32 	%f2743, %f2742, %f2706, %f2449;
	fma.rn.f32 	%f2744, %f2743, %f2743, %f2740;
	mul.f32 	%f2745, %f2703, %f376;
	cvt.rni.f32.f32 	%f2746, %f2745;
	fma.rn.f32 	%f2747, %f2746, %f2706, %f2454;
	fma.rn.f32 	%f2748, %f2747, %f2747, %f2744;
	mul.f32 	%f2749, %f2703, %f378;
	cvt.rni.f32.f32 	%f2750, %f2749;
	fma.rn.f32 	%f2751, %f2750, %f2706, %f2459;
	fma.rn.f32 	%f2752, %f2751, %f2751, %f2748;
	mul.f32 	%f2753, %f2703, %f380;
	cvt.rni.f32.f32 	%f2754, %f2753;
	fma.rn.f32 	%f2755, %f2754, %f2706, %f2464;
	fma.rn.f32 	%f2756, %f2755, %f2755, %f2752;
	mul.f32 	%f2757, %f2703, %f382;
	cvt.rni.f32.f32 	%f2758, %f2757;
	fma.rn.f32 	%f2759, %f2758, %f2706, %f2469;
	fma.rn.f32 	%f2760, %f2759, %f2759, %f2756;
	mul.f32 	%f2761, %f2703, %f384;
	cvt.rni.f32.f32 	%f2762, %f2761;
	fma.rn.f32 	%f2763, %f2762, %f2706, %f2474;
	fma.rn.f32 	%f2764, %f2763, %f2763, %f2760;
	mul.f32 	%f2765, %f2703, %f386;
	cvt.rni.f32.f32 	%f2766, %f2765;
	fma.rn.f32 	%f2767, %f2766, %f2706, %f2479;
	fma.rn.f32 	%f2768, %f2767, %f2767, %f2764;
	mul.f32 	%f2769, %f2703, %f357;
	cvt.rni.f32.f32 	%f2770, %f2769;
	fma.rn.f32 	%f2771, %f2770, %f2706, %f2484;
	fma.rn.f32 	%f2772, %f2771, %f2771, %f2768;
	mul.f32 	%f2773, %f2703, %f359;
	cvt.rni.f32.f32 	%f2774, %f2773;
	fma.rn.f32 	%f2775, %f2774, %f2706, %f2489;
	fma.rn.f32 	%f2776, %f2775, %f2775, %f2772;
	mul.f32 	%f2777, %f2703, %f361;
	cvt.rni.f32.f32 	%f2778, %f2777;
	fma.rn.f32 	%f2779, %f2778, %f2706, %f2494;
	fma.rn.f32 	%f2780, %f2779, %f2779, %f2776;
	mul.f32 	%f2781, %f2703, %f363;
	cvt.rni.f32.f32 	%f2782, %f2781;
	fma.rn.f32 	%f2783, %f2782, %f2706, %f2499;
	fma.rn.f32 	%f2784, %f2783, %f2783, %f2780;
	mul.f32 	%f2785, %f2703, %f365;
	cvt.rni.f32.f32 	%f2786, %f2785;
	fma.rn.f32 	%f2787, %f2786, %f2706, %f2504;
	fma.rn.f32 	%f2788, %f2787, %f2787, %f2784;
	mul.f32 	%f2789, %f2703, %f367;
	cvt.rni.f32.f32 	%f2790, %f2789;
	fma.rn.f32 	%f2791, %f2790, %f2706, %f2509;
	fma.rn.f32 	%f2792, %f2791, %f2791, %f2788;
	mul.f32 	%f2793, %f2703, %f369;
	cvt.rni.f32.f32 	%f2794, %f2793;
	fma.rn.f32 	%f2795, %f2794, %f2706, %f2514;
	fma.rn.f32 	%f2796, %f2795, %f2795, %f2792;
	mul.f32 	%f2797, %f2703, %f371;
	cvt.rni.f32.f32 	%f2798, %f2797;
	fma.rn.f32 	%f2799, %f2798, %f2706, %f2519;
	fma.rn.f32 	%f2800, %f2799, %f2799, %f2796;
	mul.f32 	%f2801, %f2703, %f373;
	cvt.rni.f32.f32 	%f2802, %f2801;
	fma.rn.f32 	%f2803, %f2802, %f2706, %f2524;
	fma.rn.f32 	%f2804, %f2803, %f2803, %f2800;
	mul.f32 	%f2805, %f2703, %f375;
	cvt.rni.f32.f32 	%f2806, %f2805;
	fma.rn.f32 	%f2807, %f2806, %f2706, %f2529;
	fma.rn.f32 	%f2808, %f2807, %f2807, %f2804;
	mul.f32 	%f2809, %f2703, %f377;
	cvt.rni.f32.f32 	%f2810, %f2809;
	fma.rn.f32 	%f2811, %f2810, %f2706, %f2534;
	fma.rn.f32 	%f2812, %f2811, %f2811, %f2808;
	mul.f32 	%f2813, %f2703, %f379;
	cvt.rni.f32.f32 	%f2814, %f2813;
	fma.rn.f32 	%f2815, %f2814, %f2706, %f2539;
	fma.rn.f32 	%f2816, %f2815, %f2815, %f2812;
	mul.f32 	%f2817, %f2703, %f381;
	cvt.rni.f32.f32 	%f2818, %f2817;
	fma.rn.f32 	%f2819, %f2818, %f2706, %f2544;
	fma.rn.f32 	%f2820, %f2819, %f2819, %f2816;
	mul.f32 	%f2821, %f2703, %f383;
	cvt.rni.f32.f32 	%f2822, %f2821;
	fma.rn.f32 	%f2823, %f2822, %f2706, %f2549;
	fma.rn.f32 	%f2824, %f2823, %f2823, %f2820;
	mul.f32 	%f2825, %f2703, %f385;
	cvt.rni.f32.f32 	%f2826, %f2825;
	fma.rn.f32 	%f2827, %f2826, %f2706, %f2554;
	fma.rn.f32 	%f2828, %f2827, %f2827, %f2824;
	mul.f32 	%f2829, %f2703, %f387;
	cvt.rni.f32.f32 	%f2830, %f2829;
	fma.rn.f32 	%f2831, %f2830, %f2706, %f2559;
	fma.rn.f32 	%f2832, %f2831, %f2831, %f2828;
	mov.b32 	%r329, %f2832;
	shfl.sync.bfly.b32 	%r330|%p89, %r329, %r319, %r318, %r320;
	mov.b32 	%f2833, %r330;
	add.f32 	%f2834, %f2832, %f2833;
	mov.b32 	%r331, %f2834;
	shfl.sync.bfly.b32 	%r332|%p90, %r331, %r323, %r318, %r320;
	mov.b32 	%f2835, %r332;
	add.f32 	%f2836, %f2834, %f2835;
	setp.lt.f32 	%p91, %f2836, %f2701;
	selp.f32 	%f2837, %f2836, %f2701, %p91;
	selp.f32 	%f2838, 0f42FC3333, %f2702, %p91;
	mul.f32 	%f2839, %f4900, 0f42FB4CCD;
	mul.f32 	%f2840, %f2839, %f356;
	cvt.rni.f32.f32 	%f2841, %f2840;
	div.rn.f32 	%f2842, %f388, 0f42FB4CCD;
	fma.rn.f32 	%f2843, %f2841, %f2842, %f2402;
	fma.rn.f32 	%f2844, %f2843, %f2843, %f1883;
	mul.f32 	%f2845, %f2839, %f358;
	cvt.rni.f32.f32 	%f2846, %f2845;
	fma.rn.f32 	%f2847, %f2846, %f2842, %f2409;
	fma.rn.f32 	%f2848, %f2847, %f2847, %f2844;
	mul.f32 	%f2849, %f2839, %f360;
	cvt.rni.f32.f32 	%f2850, %f2849;
	fma.rn.f32 	%f2851, %f2850, %f2842, %f2414;
	fma.rn.f32 	%f2852, %f2851, %f2851, %f2848;
	mul.f32 	%f2853, %f2839, %f362;
	cvt.rni.f32.f32 	%f2854, %f2853;
	fma.rn.f32 	%f2855, %f2854, %f2842, %f2419;
	fma.rn.f32 	%f2856, %f2855, %f2855, %f2852;
	mul.f32 	%f2857, %f2839, %f364;
	cvt.rni.f32.f32 	%f2858, %f2857;
	fma.rn.f32 	%f2859, %f2858, %f2842, %f2424;
	fma.rn.f32 	%f2860, %f2859, %f2859, %f2856;
	mul.f32 	%f2861, %f2839, %f366;
	cvt.rni.f32.f32 	%f2862, %f2861;
	fma.rn.f32 	%f2863, %f2862, %f2842, %f2429;
	fma.rn.f32 	%f2864, %f2863, %f2863, %f2860;
	mul.f32 	%f2865, %f2839, %f368;
	cvt.rni.f32.f32 	%f2866, %f2865;
	fma.rn.f32 	%f2867, %f2866, %f2842, %f2434;
	fma.rn.f32 	%f2868, %f2867, %f2867, %f2864;
	mul.f32 	%f2869, %f2839, %f370;
	cvt.rni.f32.f32 	%f2870, %f2869;
	fma.rn.f32 	%f2871, %f2870, %f2842, %f2439;
	fma.rn.f32 	%f2872, %f2871, %f2871, %f2868;
	mul.f32 	%f2873, %f2839, %f372;
	cvt.rni.f32.f32 	%f2874, %f2873;
	fma.rn.f32 	%f2875, %f2874, %f2842, %f2444;
	fma.rn.f32 	%f2876, %f2875, %f2875, %f2872;
	mul.f32 	%f2877, %f2839, %f374;
	cvt.rni.f32.f32 	%f2878, %f2877;
	fma.rn.f32 	%f2879, %f2878, %f2842, %f2449;
	fma.rn.f32 	%f2880, %f2879, %f2879, %f2876;
	mul.f32 	%f2881, %f2839, %f376;
	cvt.rni.f32.f32 	%f2882, %f2881;
	fma.rn.f32 	%f2883, %f2882, %f2842, %f2454;
	fma.rn.f32 	%f2884, %f2883, %f2883, %f2880;
	mul.f32 	%f2885, %f2839, %f378;
	cvt.rni.f32.f32 	%f2886, %f2885;
	fma.rn.f32 	%f2887, %f2886, %f2842, %f2459;
	fma.rn.f32 	%f2888, %f2887, %f2887, %f2884;
	mul.f32 	%f2889, %f2839, %f380;
	cvt.rni.f32.f32 	%f2890, %f2889;
	fma.rn.f32 	%f2891, %f2890, %f2842, %f2464;
	fma.rn.f32 	%f2892, %f2891, %f2891, %f2888;
	mul.f32 	%f2893, %f2839, %f382;
	cvt.rni.f32.f32 	%f2894, %f2893;
	fma.rn.f32 	%f2895, %f2894, %f2842, %f2469;
	fma.rn.f32 	%f2896, %f2895, %f2895, %f2892;
	mul.f32 	%f2897, %f2839, %f384;
	cvt.rni.f32.f32 	%f2898, %f2897;
	fma.rn.f32 	%f2899, %f2898, %f2842, %f2474;
	fma.rn.f32 	%f2900, %f2899, %f2899, %f2896;
	mul.f32 	%f2901, %f2839, %f386;
	cvt.rni.f32.f32 	%f2902, %f2901;
	fma.rn.f32 	%f2903, %f2902, %f2842, %f2479;
	fma.rn.f32 	%f2904, %f2903, %f2903, %f2900;
	mul.f32 	%f2905, %f2839, %f357;
	cvt.rni.f32.f32 	%f2906, %f2905;
	fma.rn.f32 	%f2907, %f2906, %f2842, %f2484;
	fma.rn.f32 	%f2908, %f2907, %f2907, %f2904;
	mul.f32 	%f2909, %f2839, %f359;
	cvt.rni.f32.f32 	%f2910, %f2909;
	fma.rn.f32 	%f2911, %f2910, %f2842, %f2489;
	fma.rn.f32 	%f2912, %f2911, %f2911, %f2908;
	mul.f32 	%f2913, %f2839, %f361;
	cvt.rni.f32.f32 	%f2914, %f2913;
	fma.rn.f32 	%f2915, %f2914, %f2842, %f2494;
	fma.rn.f32 	%f2916, %f2915, %f2915, %f2912;
	mul.f32 	%f2917, %f2839, %f363;
	cvt.rni.f32.f32 	%f2918, %f2917;
	fma.rn.f32 	%f2919, %f2918, %f2842, %f2499;
	fma.rn.f32 	%f2920, %f2919, %f2919, %f2916;
	mul.f32 	%f2921, %f2839, %f365;
	cvt.rni.f32.f32 	%f2922, %f2921;
	fma.rn.f32 	%f2923, %f2922, %f2842, %f2504;
	fma.rn.f32 	%f2924, %f2923, %f2923, %f2920;
	mul.f32 	%f2925, %f2839, %f367;
	cvt.rni.f32.f32 	%f2926, %f2925;
	fma.rn.f32 	%f2927, %f2926, %f2842, %f2509;
	fma.rn.f32 	%f2928, %f2927, %f2927, %f2924;
	mul.f32 	%f2929, %f2839, %f369;
	cvt.rni.f32.f32 	%f2930, %f2929;
	fma.rn.f32 	%f2931, %f2930, %f2842, %f2514;
	fma.rn.f32 	%f2932, %f2931, %f2931, %f2928;
	mul.f32 	%f2933, %f2839, %f371;
	cvt.rni.f32.f32 	%f2934, %f2933;
	fma.rn.f32 	%f2935, %f2934, %f2842, %f2519;
	fma.rn.f32 	%f2936, %f2935, %f2935, %f2932;
	mul.f32 	%f2937, %f2839, %f373;
	cvt.rni.f32.f32 	%f2938, %f2937;
	fma.rn.f32 	%f2939, %f2938, %f2842, %f2524;
	fma.rn.f32 	%f2940, %f2939, %f2939, %f2936;
	mul.f32 	%f2941, %f2839, %f375;
	cvt.rni.f32.f32 	%f2942, %f2941;
	fma.rn.f32 	%f2943, %f2942, %f2842, %f2529;
	fma.rn.f32 	%f2944, %f2943, %f2943, %f2940;
	mul.f32 	%f2945, %f2839, %f377;
	cvt.rni.f32.f32 	%f2946, %f2945;
	fma.rn.f32 	%f2947, %f2946, %f2842, %f2534;
	fma.rn.f32 	%f2948, %f2947, %f2947, %f2944;
	mul.f32 	%f2949, %f2839, %f379;
	cvt.rni.f32.f32 	%f2950, %f2949;
	fma.rn.f32 	%f2951, %f2950, %f2842, %f2539;
	fma.rn.f32 	%f2952, %f2951, %f2951, %f2948;
	mul.f32 	%f2953, %f2839, %f381;
	cvt.rni.f32.f32 	%f2954, %f2953;
	fma.rn.f32 	%f2955, %f2954, %f2842, %f2544;
	fma.rn.f32 	%f2956, %f2955, %f2955, %f2952;
	mul.f32 	%f2957, %f2839, %f383;
	cvt.rni.f32.f32 	%f2958, %f2957;
	fma.rn.f32 	%f2959, %f2958, %f2842, %f2549;
	fma.rn.f32 	%f2960, %f2959, %f2959, %f2956;
	mul.f32 	%f2961, %f2839, %f385;
	cvt.rni.f32.f32 	%f2962, %f2961;
	fma.rn.f32 	%f2963, %f2962, %f2842, %f2554;
	fma.rn.f32 	%f2964, %f2963, %f2963, %f2960;
	mul.f32 	%f2965, %f2839, %f387;
	cvt.rni.f32.f32 	%f2966, %f2965;
	fma.rn.f32 	%f2967, %f2966, %f2842, %f2559;
	fma.rn.f32 	%f2968, %f2967, %f2967, %f2964;
	mov.b32 	%r333, %f2968;
	shfl.sync.bfly.b32 	%r334|%p92, %r333, %r319, %r318, %r320;
	mov.b32 	%f2969, %r334;
	add.f32 	%f2970, %f2968, %f2969;
	mov.b32 	%r335, %f2970;
	shfl.sync.bfly.b32 	%r336|%p93, %r335, %r323, %r318, %r320;
	mov.b32 	%f2971, %r336;
	add.f32 	%f2972, %f2970, %f2971;
	setp.lt.f32 	%p94, %f2972, %f2837;
	selp.f32 	%f2973, %f2972, %f2837, %p94;
	selp.f32 	%f2974, 0f42FB4CCD, %f2838, %p94;
	mul.f32 	%f2975, %f4900, 0f42FA6666;
	mul.f32 	%f2976, %f2975, %f356;
	cvt.rni.f32.f32 	%f2977, %f2976;
	div.rn.f32 	%f2978, %f388, 0f42FA6666;
	fma.rn.f32 	%f2979, %f2977, %f2978, %f2402;
	fma.rn.f32 	%f2980, %f2979, %f2979, %f1883;
	mul.f32 	%f2981, %f2975, %f358;
	cvt.rni.f32.f32 	%f2982, %f2981;
	fma.rn.f32 	%f2983, %f2982, %f2978, %f2409;
	fma.rn.f32 	%f2984, %f2983, %f2983, %f2980;
	mul.f32 	%f2985, %f2975, %f360;
	cvt.rni.f32.f32 	%f2986, %f2985;
	fma.rn.f32 	%f2987, %f2986, %f2978, %f2414;
	fma.rn.f32 	%f2988, %f2987, %f2987, %f2984;
	mul.f32 	%f2989, %f2975, %f362;
	cvt.rni.f32.f32 	%f2990, %f2989;
	fma.rn.f32 	%f2991, %f2990, %f2978, %f2419;
	fma.rn.f32 	%f2992, %f2991, %f2991, %f2988;
	mul.f32 	%f2993, %f2975, %f364;
	cvt.rni.f32.f32 	%f2994, %f2993;
	fma.rn.f32 	%f2995, %f2994, %f2978, %f2424;
	fma.rn.f32 	%f2996, %f2995, %f2995, %f2992;
	mul.f32 	%f2997, %f2975, %f366;
	cvt.rni.f32.f32 	%f2998, %f2997;
	fma.rn.f32 	%f2999, %f2998, %f2978, %f2429;
	fma.rn.f32 	%f3000, %f2999, %f2999, %f2996;
	mul.f32 	%f3001, %f2975, %f368;
	cvt.rni.f32.f32 	%f3002, %f3001;
	fma.rn.f32 	%f3003, %f3002, %f2978, %f2434;
	fma.rn.f32 	%f3004, %f3003, %f3003, %f3000;
	mul.f32 	%f3005, %f2975, %f370;
	cvt.rni.f32.f32 	%f3006, %f3005;
	fma.rn.f32 	%f3007, %f3006, %f2978, %f2439;
	fma.rn.f32 	%f3008, %f3007, %f3007, %f3004;
	mul.f32 	%f3009, %f2975, %f372;
	cvt.rni.f32.f32 	%f3010, %f3009;
	fma.rn.f32 	%f3011, %f3010, %f2978, %f2444;
	fma.rn.f32 	%f3012, %f3011, %f3011, %f3008;
	mul.f32 	%f3013, %f2975, %f374;
	cvt.rni.f32.f32 	%f3014, %f3013;
	fma.rn.f32 	%f3015, %f3014, %f2978, %f2449;
	fma.rn.f32 	%f3016, %f3015, %f3015, %f3012;
	mul.f32 	%f3017, %f2975, %f376;
	cvt.rni.f32.f32 	%f3018, %f3017;
	fma.rn.f32 	%f3019, %f3018, %f2978, %f2454;
	fma.rn.f32 	%f3020, %f3019, %f3019, %f3016;
	mul.f32 	%f3021, %f2975, %f378;
	cvt.rni.f32.f32 	%f3022, %f3021;
	fma.rn.f32 	%f3023, %f3022, %f2978, %f2459;
	fma.rn.f32 	%f3024, %f3023, %f3023, %f3020;
	mul.f32 	%f3025, %f2975, %f380;
	cvt.rni.f32.f32 	%f3026, %f3025;
	fma.rn.f32 	%f3027, %f3026, %f2978, %f2464;
	fma.rn.f32 	%f3028, %f3027, %f3027, %f3024;
	mul.f32 	%f3029, %f2975, %f382;
	cvt.rni.f32.f32 	%f3030, %f3029;
	fma.rn.f32 	%f3031, %f3030, %f2978, %f2469;
	fma.rn.f32 	%f3032, %f3031, %f3031, %f3028;
	mul.f32 	%f3033, %f2975, %f384;
	cvt.rni.f32.f32 	%f3034, %f3033;
	fma.rn.f32 	%f3035, %f3034, %f2978, %f2474;
	fma.rn.f32 	%f3036, %f3035, %f3035, %f3032;
	mul.f32 	%f3037, %f2975, %f386;
	cvt.rni.f32.f32 	%f3038, %f3037;
	fma.rn.f32 	%f3039, %f3038, %f2978, %f2479;
	fma.rn.f32 	%f3040, %f3039, %f3039, %f3036;
	mul.f32 	%f3041, %f2975, %f357;
	cvt.rni.f32.f32 	%f3042, %f3041;
	fma.rn.f32 	%f3043, %f3042, %f2978, %f2484;
	fma.rn.f32 	%f3044, %f3043, %f3043, %f3040;
	mul.f32 	%f3045, %f2975, %f359;
	cvt.rni.f32.f32 	%f3046, %f3045;
	fma.rn.f32 	%f3047, %f3046, %f2978, %f2489;
	fma.rn.f32 	%f3048, %f3047, %f3047, %f3044;
	mul.f32 	%f3049, %f2975, %f361;
	cvt.rni.f32.f32 	%f3050, %f3049;
	fma.rn.f32 	%f3051, %f3050, %f2978, %f2494;
	fma.rn.f32 	%f3052, %f3051, %f3051, %f3048;
	mul.f32 	%f3053, %f2975, %f363;
	cvt.rni.f32.f32 	%f3054, %f3053;
	fma.rn.f32 	%f3055, %f3054, %f2978, %f2499;
	fma.rn.f32 	%f3056, %f3055, %f3055, %f3052;
	mul.f32 	%f3057, %f2975, %f365;
	cvt.rni.f32.f32 	%f3058, %f3057;
	fma.rn.f32 	%f3059, %f3058, %f2978, %f2504;
	fma.rn.f32 	%f3060, %f3059, %f3059, %f3056;
	mul.f32 	%f3061, %f2975, %f367;
	cvt.rni.f32.f32 	%f3062, %f3061;
	fma.rn.f32 	%f3063, %f3062, %f2978, %f2509;
	fma.rn.f32 	%f3064, %f3063, %f3063, %f3060;
	mul.f32 	%f3065, %f2975, %f369;
	cvt.rni.f32.f32 	%f3066, %f3065;
	fma.rn.f32 	%f3067, %f3066, %f2978, %f2514;
	fma.rn.f32 	%f3068, %f3067, %f3067, %f3064;
	mul.f32 	%f3069, %f2975, %f371;
	cvt.rni.f32.f32 	%f3070, %f3069;
	fma.rn.f32 	%f3071, %f3070, %f2978, %f2519;
	fma.rn.f32 	%f3072, %f3071, %f3071, %f3068;
	mul.f32 	%f3073, %f2975, %f373;
	cvt.rni.f32.f32 	%f3074, %f3073;
	fma.rn.f32 	%f3075, %f3074, %f2978, %f2524;
	fma.rn.f32 	%f3076, %f3075, %f3075, %f3072;
	mul.f32 	%f3077, %f2975, %f375;
	cvt.rni.f32.f32 	%f3078, %f3077;
	fma.rn.f32 	%f3079, %f3078, %f2978, %f2529;
	fma.rn.f32 	%f3080, %f3079, %f3079, %f3076;
	mul.f32 	%f3081, %f2975, %f377;
	cvt.rni.f32.f32 	%f3082, %f3081;
	fma.rn.f32 	%f3083, %f3082, %f2978, %f2534;
	fma.rn.f32 	%f3084, %f3083, %f3083, %f3080;
	mul.f32 	%f3085, %f2975, %f379;
	cvt.rni.f32.f32 	%f3086, %f3085;
	fma.rn.f32 	%f3087, %f3086, %f2978, %f2539;
	fma.rn.f32 	%f3088, %f3087, %f3087, %f3084;
	mul.f32 	%f3089, %f2975, %f381;
	cvt.rni.f32.f32 	%f3090, %f3089;
	fma.rn.f32 	%f3091, %f3090, %f2978, %f2544;
	fma.rn.f32 	%f3092, %f3091, %f3091, %f3088;
	mul.f32 	%f3093, %f2975, %f383;
	cvt.rni.f32.f32 	%f3094, %f3093;
	fma.rn.f32 	%f3095, %f3094, %f2978, %f2549;
	fma.rn.f32 	%f3096, %f3095, %f3095, %f3092;
	mul.f32 	%f3097, %f2975, %f385;
	cvt.rni.f32.f32 	%f3098, %f3097;
	fma.rn.f32 	%f3099, %f3098, %f2978, %f2554;
	fma.rn.f32 	%f3100, %f3099, %f3099, %f3096;
	mul.f32 	%f3101, %f2975, %f387;
	cvt.rni.f32.f32 	%f3102, %f3101;
	fma.rn.f32 	%f3103, %f3102, %f2978, %f2559;
	fma.rn.f32 	%f3104, %f3103, %f3103, %f3100;
	mov.b32 	%r337, %f3104;
	shfl.sync.bfly.b32 	%r338|%p95, %r337, %r319, %r318, %r320;
	mov.b32 	%f3105, %r338;
	add.f32 	%f3106, %f3104, %f3105;
	mov.b32 	%r339, %f3106;
	shfl.sync.bfly.b32 	%r340|%p96, %r339, %r323, %r318, %r320;
	mov.b32 	%f3107, %r340;
	add.f32 	%f3108, %f3106, %f3107;
	setp.lt.f32 	%p97, %f3108, %f2973;
	selp.f32 	%f391, 0f42FA6666, %f2974, %p97;
	mul.f32 	%f3109, %f4900, %f391;
	shl.b32 	%r341, %r17, 7;
	cvt.s64.s32 	%rd66, %r341;
	mul.f32 	%f3110, %f3109, %f356;
	cvt.rni.s32.f32 	%r342, %f3110;
	and.b32  	%r343, %r342, 255;
	mul.f32 	%f3111, %f3109, %f358;
	cvt.rni.s32.f32 	%r344, %f3111;
	prmt.b32 	%r345, %r344, %r343, 8452;
	shl.b32 	%r346, %r16, 4;
	xor.b32  	%r347, %r12, %r346;
	cvt.s64.s32 	%rd67, %r347;
	add.s64 	%rd68, %rd67, %rd66;
	add.s64 	%rd69, %rd3, %rd68;
	st.global.u16 	[%rd69], %r345;
	mul.f32 	%f3112, %f3109, %f360;
	cvt.rni.s32.f32 	%r348, %f3112;
	and.b32  	%r349, %r348, 255;
	mul.f32 	%f3113, %f3109, %f362;
	cvt.rni.s32.f32 	%r350, %f3113;
	prmt.b32 	%r351, %r350, %r349, 8452;
	xor.b32  	%r352, %r15, %r346;
	cvt.s64.s32 	%rd70, %r352;
	add.s64 	%rd71, %rd70, %rd66;
	add.s64 	%rd72, %rd3, %rd71;
	st.global.u16 	[%rd72], %r351;
	mul.f32 	%f3114, %f3109, %f364;
	cvt.rni.s32.f32 	%r353, %f3114;
	and.b32  	%r354, %r353, 255;
	mul.f32 	%f3115, %f3109, %f366;
	cvt.rni.s32.f32 	%r355, %f3115;
	prmt.b32 	%r356, %r355, %r354, 8452;
	add.s32 	%r357, %r15, 8;
	xor.b32  	%r358, %r357, %r346;
	cvt.s64.s32 	%rd73, %r358;
	add.s64 	%rd74, %rd73, %rd66;
	add.s64 	%rd75, %rd3, %rd74;
	st.global.u16 	[%rd75], %r356;
	mul.f32 	%f3116, %f3109, %f368;
	cvt.rni.s32.f32 	%r359, %f3116;
	and.b32  	%r360, %r359, 255;
	mul.f32 	%f3117, %f3109, %f370;
	cvt.rni.s32.f32 	%r361, %f3117;
	prmt.b32 	%r362, %r361, %r360, 8452;
	add.s32 	%r363, %r15, 16;
	xor.b32  	%r364, %r363, %r346;
	cvt.s64.s32 	%rd76, %r364;
	add.s64 	%rd77, %rd76, %rd66;
	add.s64 	%rd78, %rd3, %rd77;
	st.global.u16 	[%rd78], %r362;
	mul.f32 	%f3118, %f3109, %f372;
	cvt.rni.s32.f32 	%r365, %f3118;
	and.b32  	%r366, %r365, 255;
	mul.f32 	%f3119, %f3109, %f374;
	cvt.rni.s32.f32 	%r367, %f3119;
	prmt.b32 	%r368, %r367, %r366, 8452;
	add.s32 	%r369, %r15, 24;
	xor.b32  	%r370, %r369, %r346;
	cvt.s64.s32 	%rd79, %r370;
	add.s64 	%rd80, %rd79, %rd66;
	add.s64 	%rd81, %rd3, %rd80;
	st.global.u16 	[%rd81], %r368;
	mul.f32 	%f3120, %f3109, %f376;
	cvt.rni.s32.f32 	%r371, %f3120;
	and.b32  	%r372, %r371, 255;
	mul.f32 	%f3121, %f3109, %f378;
	cvt.rni.s32.f32 	%r373, %f3121;
	prmt.b32 	%r374, %r373, %r372, 8452;
	add.s32 	%r375, %r15, 32;
	xor.b32  	%r376, %r375, %r346;
	cvt.s64.s32 	%rd82, %r376;
	add.s64 	%rd83, %rd82, %rd66;
	add.s64 	%rd84, %rd3, %rd83;
	st.global.u16 	[%rd84], %r374;
	mul.f32 	%f3122, %f3109, %f380;
	cvt.rni.s32.f32 	%r377, %f3122;
	and.b32  	%r378, %r377, 255;
	mul.f32 	%f3123, %f3109, %f382;
	cvt.rni.s32.f32 	%r379, %f3123;
	prmt.b32 	%r380, %r379, %r378, 8452;
	add.s32 	%r381, %r15, 40;
	xor.b32  	%r382, %r381, %r346;
	cvt.s64.s32 	%rd85, %r382;
	add.s64 	%rd86, %rd85, %rd66;
	add.s64 	%rd87, %rd3, %rd86;
	st.global.u16 	[%rd87], %r380;
	mul.f32 	%f3124, %f3109, %f384;
	cvt.rni.s32.f32 	%r383, %f3124;
	and.b32  	%r384, %r383, 255;
	mul.f32 	%f3125, %f3109, %f386;
	cvt.rni.s32.f32 	%r385, %f3125;
	prmt.b32 	%r386, %r385, %r384, 8452;
	add.s32 	%r387, %r15, 48;
	xor.b32  	%r388, %r387, %r346;
	cvt.s64.s32 	%rd88, %r388;
	add.s64 	%rd89, %rd88, %rd66;
	add.s64 	%rd90, %rd3, %rd89;
	st.global.u16 	[%rd90], %r386;
	mul.f32 	%f3126, %f3109, %f357;
	cvt.rni.s32.f32 	%r389, %f3126;
	and.b32  	%r390, %r389, 255;
	mul.f32 	%f3127, %f3109, %f359;
	cvt.rni.s32.f32 	%r391, %f3127;
	prmt.b32 	%r392, %r391, %r390, 8452;
	add.s32 	%r393, %r15, 56;
	xor.b32  	%r394, %r393, %r346;
	cvt.s64.s32 	%rd91, %r394;
	add.s64 	%rd92, %rd91, %rd66;
	add.s64 	%rd93, %rd3, %rd92;
	st.global.u16 	[%rd93], %r392;
	mul.f32 	%f3128, %f3109, %f361;
	cvt.rni.s32.f32 	%r395, %f3128;
	and.b32  	%r396, %r395, 255;
	mul.f32 	%f3129, %f3109, %f363;
	cvt.rni.s32.f32 	%r397, %f3129;
	prmt.b32 	%r398, %r397, %r396, 8452;
	add.s32 	%r399, %r15, 64;
	xor.b32  	%r400, %r399, %r346;
	cvt.s64.s32 	%rd94, %r400;
	add.s64 	%rd95, %rd94, %rd66;
	add.s64 	%rd96, %rd3, %rd95;
	st.global.u16 	[%rd96], %r398;
	mul.f32 	%f3130, %f3109, %f365;
	cvt.rni.s32.f32 	%r401, %f3130;
	and.b32  	%r402, %r401, 255;
	mul.f32 	%f3131, %f3109, %f367;
	cvt.rni.s32.f32 	%r403, %f3131;
	prmt.b32 	%r404, %r403, %r402, 8452;
	add.s32 	%r405, %r15, 72;
	xor.b32  	%r406, %r405, %r346;
	cvt.s64.s32 	%rd97, %r406;
	add.s64 	%rd98, %rd97, %rd66;
	add.s64 	%rd99, %rd3, %rd98;
	st.global.u16 	[%rd99], %r404;
	mul.f32 	%f3132, %f3109, %f369;
	cvt.rni.s32.f32 	%r407, %f3132;
	and.b32  	%r408, %r407, 255;
	mul.f32 	%f3133, %f3109, %f371;
	cvt.rni.s32.f32 	%r409, %f3133;
	prmt.b32 	%r410, %r409, %r408, 8452;
	add.s32 	%r411, %r15, 80;
	xor.b32  	%r412, %r411, %r346;
	cvt.s64.s32 	%rd100, %r412;
	add.s64 	%rd101, %rd100, %rd66;
	add.s64 	%rd102, %rd3, %rd101;
	st.global.u16 	[%rd102], %r410;
	mul.f32 	%f3134, %f3109, %f373;
	cvt.rni.s32.f32 	%r413, %f3134;
	and.b32  	%r414, %r413, 255;
	mul.f32 	%f3135, %f3109, %f375;
	cvt.rni.s32.f32 	%r415, %f3135;
	prmt.b32 	%r416, %r415, %r414, 8452;
	add.s32 	%r417, %r15, 88;
	xor.b32  	%r418, %r417, %r346;
	cvt.s64.s32 	%rd103, %r418;
	add.s64 	%rd104, %rd103, %rd66;
	add.s64 	%rd105, %rd3, %rd104;
	st.global.u16 	[%rd105], %r416;
	mul.f32 	%f3136, %f3109, %f377;
	cvt.rni.s32.f32 	%r419, %f3136;
	and.b32  	%r420, %r419, 255;
	mul.f32 	%f3137, %f3109, %f379;
	cvt.rni.s32.f32 	%r421, %f3137;
	prmt.b32 	%r422, %r421, %r420, 8452;
	add.s32 	%r423, %r15, 96;
	xor.b32  	%r424, %r423, %r346;
	cvt.s64.s32 	%rd106, %r424;
	add.s64 	%rd107, %rd106, %rd66;
	add.s64 	%rd108, %rd3, %rd107;
	st.global.u16 	[%rd108], %r422;
	mul.f32 	%f3138, %f3109, %f381;
	cvt.rni.s32.f32 	%r425, %f3138;
	and.b32  	%r426, %r425, 255;
	mul.f32 	%f3139, %f3109, %f383;
	cvt.rni.s32.f32 	%r427, %f3139;
	prmt.b32 	%r428, %r427, %r426, 8452;
	add.s32 	%r429, %r15, 104;
	xor.b32  	%r430, %r429, %r346;
	cvt.s64.s32 	%rd109, %r430;
	add.s64 	%rd110, %rd109, %rd66;
	add.s64 	%rd111, %rd3, %rd110;
	st.global.u16 	[%rd111], %r428;
	mul.f32 	%f3140, %f3109, %f385;
	cvt.rni.s32.f32 	%r431, %f3140;
	and.b32  	%r432, %r431, 255;
	mul.f32 	%f3141, %f3109, %f387;
	cvt.rni.s32.f32 	%r433, %f3141;
	prmt.b32 	%r434, %r433, %r432, 8452;
	add.s32 	%r435, %r15, 112;
	xor.b32  	%r436, %r435, %r346;
	cvt.s64.s32 	%rd112, %r436;
	add.s64 	%rd113, %rd112, %rd66;
	add.s64 	%rd114, %rd3, %rd113;
	st.global.u16 	[%rd114], %r434;
	setp.ne.s32 	%p98, %r13, 0;
	@%p98 bra 	$L__BB30_24;
	ld.param.u32 	%r762, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_8];
	mov.f32 	%f3142, 0f3DB504F3;
	div.rn.f32 	%f3143, %f3142, %f391;
	mul.f32 	%f3144, %f388, %f3143;
	mul.wide.s32 	%rd115, %r762, 1024;
	add.s64 	%rd116, %rd3, %rd115;
	mul.wide.s32 	%rd117, %r17, 4;
	add.s64 	%rd118, %rd116, %rd117;
	st.global.f32 	[%rd118], %f3144;
$L__BB30_24:
	add.s32 	%r19, %r14, 8;
	@%p3 bra 	$L__BB30_26;
	bra.uni 	$L__BB30_25;
$L__BB30_26:
	{  cvt.rn.bf16.f32 %rs107, %f4864;}
	{ cvt.f32.bf16 %f4864, %rs107;}
	fma.rn.f32 	%f3272, %f4864, %f4864, 0f00000000;
	{  cvt.rn.bf16.f32 %rs109, %f4863;}
	{ cvt.f32.bf16 %f4863, %rs109;}
	fma.rn.f32 	%f3273, %f4863, %f4863, %f3272;
	{  cvt.rn.bf16.f32 %rs111, %f4860;}
	{ cvt.f32.bf16 %f4860, %rs111;}
	fma.rn.f32 	%f3274, %f4860, %f4860, %f3273;
	{  cvt.rn.bf16.f32 %rs113, %f4859;}
	{ cvt.f32.bf16 %f4859, %rs113;}
	fma.rn.f32 	%f3275, %f4859, %f4859, %f3274;
	{  cvt.rn.bf16.f32 %rs115, %f4856;}
	{ cvt.f32.bf16 %f4856, %rs115;}
	fma.rn.f32 	%f3276, %f4856, %f4856, %f3275;
	{  cvt.rn.bf16.f32 %rs117, %f4855;}
	{ cvt.f32.bf16 %f4855, %rs117;}
	fma.rn.f32 	%f3277, %f4855, %f4855, %f3276;
	{  cvt.rn.bf16.f32 %rs119, %f4852;}
	{ cvt.f32.bf16 %f4852, %rs119;}
	fma.rn.f32 	%f3278, %f4852, %f4852, %f3277;
	{  cvt.rn.bf16.f32 %rs121, %f4851;}
	{ cvt.f32.bf16 %f4851, %rs121;}
	fma.rn.f32 	%f3279, %f4851, %f4851, %f3278;
	{  cvt.rn.bf16.f32 %rs123, %f4848;}
	{ cvt.f32.bf16 %f4848, %rs123;}
	fma.rn.f32 	%f3280, %f4848, %f4848, %f3279;
	{  cvt.rn.bf16.f32 %rs125, %f4847;}
	{ cvt.f32.bf16 %f4847, %rs125;}
	fma.rn.f32 	%f3281, %f4847, %f4847, %f3280;
	{  cvt.rn.bf16.f32 %rs127, %f4844;}
	{ cvt.f32.bf16 %f4844, %rs127;}
	fma.rn.f32 	%f3282, %f4844, %f4844, %f3281;
	{  cvt.rn.bf16.f32 %rs129, %f4843;}
	{ cvt.f32.bf16 %f4843, %rs129;}
	fma.rn.f32 	%f3283, %f4843, %f4843, %f3282;
	{  cvt.rn.bf16.f32 %rs131, %f4840;}
	{ cvt.f32.bf16 %f4840, %rs131;}
	fma.rn.f32 	%f3284, %f4840, %f4840, %f3283;
	{  cvt.rn.bf16.f32 %rs133, %f4839;}
	{ cvt.f32.bf16 %f4839, %rs133;}
	fma.rn.f32 	%f3285, %f4839, %f4839, %f3284;
	{  cvt.rn.bf16.f32 %rs135, %f4836;}
	{ cvt.f32.bf16 %f4836, %rs135;}
	fma.rn.f32 	%f3286, %f4836, %f4836, %f3285;
	{  cvt.rn.bf16.f32 %rs137, %f4835;}
	{ cvt.f32.bf16 %f4835, %rs137;}
	fma.rn.f32 	%f3287, %f4835, %f4835, %f3286;
	{  cvt.rn.bf16.f32 %rs139, %f4832;}
	{ cvt.f32.bf16 %f4832, %rs139;}
	fma.rn.f32 	%f3288, %f4832, %f4832, %f3287;
	{  cvt.rn.bf16.f32 %rs141, %f4831;}
	{ cvt.f32.bf16 %f4831, %rs141;}
	fma.rn.f32 	%f3289, %f4831, %f4831, %f3288;
	{  cvt.rn.bf16.f32 %rs143, %f4828;}
	{ cvt.f32.bf16 %f4828, %rs143;}
	fma.rn.f32 	%f3290, %f4828, %f4828, %f3289;
	{  cvt.rn.bf16.f32 %rs145, %f4827;}
	{ cvt.f32.bf16 %f4827, %rs145;}
	fma.rn.f32 	%f3291, %f4827, %f4827, %f3290;
	{  cvt.rn.bf16.f32 %rs147, %f4824;}
	{ cvt.f32.bf16 %f4824, %rs147;}
	fma.rn.f32 	%f3292, %f4824, %f4824, %f3291;
	{  cvt.rn.bf16.f32 %rs149, %f4823;}
	{ cvt.f32.bf16 %f4823, %rs149;}
	fma.rn.f32 	%f3293, %f4823, %f4823, %f3292;
	{  cvt.rn.bf16.f32 %rs151, %f4820;}
	{ cvt.f32.bf16 %f4820, %rs151;}
	fma.rn.f32 	%f3294, %f4820, %f4820, %f3293;
	{  cvt.rn.bf16.f32 %rs153, %f4819;}
	{ cvt.f32.bf16 %f4819, %rs153;}
	fma.rn.f32 	%f3295, %f4819, %f4819, %f3294;
	{  cvt.rn.bf16.f32 %rs155, %f4816;}
	{ cvt.f32.bf16 %f4816, %rs155;}
	fma.rn.f32 	%f3296, %f4816, %f4816, %f3295;
	{  cvt.rn.bf16.f32 %rs157, %f4815;}
	{ cvt.f32.bf16 %f4815, %rs157;}
	fma.rn.f32 	%f3297, %f4815, %f4815, %f3296;
	{  cvt.rn.bf16.f32 %rs159, %f4812;}
	{ cvt.f32.bf16 %f4812, %rs159;}
	fma.rn.f32 	%f3298, %f4812, %f4812, %f3297;
	{  cvt.rn.bf16.f32 %rs161, %f4811;}
	{ cvt.f32.bf16 %f4811, %rs161;}
	fma.rn.f32 	%f3299, %f4811, %f4811, %f3298;
	{  cvt.rn.bf16.f32 %rs163, %f4808;}
	{ cvt.f32.bf16 %f4808, %rs163;}
	fma.rn.f32 	%f3300, %f4808, %f4808, %f3299;
	{  cvt.rn.bf16.f32 %rs165, %f4807;}
	{ cvt.f32.bf16 %f4807, %rs165;}
	fma.rn.f32 	%f3301, %f4807, %f4807, %f3300;
	{  cvt.rn.bf16.f32 %rs167, %f4804;}
	{ cvt.f32.bf16 %f4804, %rs167;}
	fma.rn.f32 	%f3302, %f4804, %f4804, %f3301;
	{  cvt.rn.bf16.f32 %rs169, %f4803;}
	{ cvt.f32.bf16 %f4803, %rs169;}
	fma.rn.f32 	%f4933, %f4803, %f4803, %f3302;
	bra.uni 	$L__BB30_27;
$L__BB30_25:
	fma.rn.f32 	%f3177, %f4864, %f4864, 0f00000000;
	fma.rn.f32 	%f3178, %f4863, %f4863, %f3177;
	fma.rn.f32 	%f3179, %f4860, %f4860, %f3178;
	fma.rn.f32 	%f3180, %f4859, %f4859, %f3179;
	fma.rn.f32 	%f3181, %f4856, %f4856, %f3180;
	fma.rn.f32 	%f3182, %f4855, %f4855, %f3181;
	fma.rn.f32 	%f3183, %f4852, %f4852, %f3182;
	fma.rn.f32 	%f3184, %f4851, %f4851, %f3183;
	fma.rn.f32 	%f3185, %f4848, %f4848, %f3184;
	fma.rn.f32 	%f3186, %f4847, %f4847, %f3185;
	fma.rn.f32 	%f3187, %f4844, %f4844, %f3186;
	fma.rn.f32 	%f3188, %f4843, %f4843, %f3187;
	fma.rn.f32 	%f3189, %f4840, %f4840, %f3188;
	fma.rn.f32 	%f3190, %f4839, %f4839, %f3189;
	fma.rn.f32 	%f3191, %f4836, %f4836, %f3190;
	fma.rn.f32 	%f3192, %f4835, %f4835, %f3191;
	fma.rn.f32 	%f3193, %f4832, %f4832, %f3192;
	fma.rn.f32 	%f3194, %f4831, %f4831, %f3193;
	fma.rn.f32 	%f3195, %f4828, %f4828, %f3194;
	fma.rn.f32 	%f3196, %f4827, %f4827, %f3195;
	fma.rn.f32 	%f3197, %f4824, %f4824, %f3196;
	fma.rn.f32 	%f3198, %f4823, %f4823, %f3197;
	fma.rn.f32 	%f3199, %f4820, %f4820, %f3198;
	fma.rn.f32 	%f3200, %f4819, %f4819, %f3199;
	fma.rn.f32 	%f3201, %f4816, %f4816, %f3200;
	fma.rn.f32 	%f3202, %f4815, %f4815, %f3201;
	fma.rn.f32 	%f3203, %f4812, %f4812, %f3202;
	fma.rn.f32 	%f3204, %f4811, %f4811, %f3203;
	fma.rn.f32 	%f3205, %f4808, %f4808, %f3204;
	fma.rn.f32 	%f3206, %f4807, %f4807, %f3205;
	fma.rn.f32 	%f3207, %f4804, %f4804, %f3206;
	fma.rn.f32 	%f4933, %f4803, %f4803, %f3207;
$L__BB30_27:
	ld.param.u64 	%rd189, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_12];
	cvta.to.global.u64 	%rd188, %rd189;
	ld.param.u32 	%r757, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_9];
	mov.b32 	%r458, %f4933;
	mov.u32 	%r459, 31;
	mov.u32 	%r460, 1;
	mov.u32 	%r461, -1;
	shfl.sync.bfly.b32 	%r462|%p100, %r458, %r460, %r459, %r461;
	mov.b32 	%f3335, %r462;
	add.f32 	%f3336, %f4933, %f3335;
	mov.b32 	%r463, %f3336;
	mov.u32 	%r464, 2;
	shfl.sync.bfly.b32 	%r465|%p101, %r463, %r464, %r459, %r461;
	mov.b32 	%f3337, %r465;
	add.f32 	%f3338, %f3336, %f3337;
	fma.rn.f32 	%f3339, %f3338, 0f3C000000, 0f3727C5AC;
	rsqrt.approx.f32 	%f3340, %f3339;
	ld.global.u16 	%rs171, [%rd8];
	{ cvt.f32.bf16 %f3303, %rs171;}
	mul.f32 	%f3341, %f3340, %f3303;
	mul.f32 	%f3342, %f4864, %f3341;
	ld.global.u16 	%rs172, [%rd8+2];
	{ cvt.f32.bf16 %f3304, %rs172;}
	mul.f32 	%f3343, %f3340, %f3304;
	mul.f32 	%f3344, %f4863, %f3343;
	ld.global.u16 	%rs173, [%rd8+16];
	{ cvt.f32.bf16 %f3305, %rs173;}
	mul.f32 	%f3345, %f3340, %f3305;
	mul.f32 	%f3346, %f4860, %f3345;
	ld.global.u16 	%rs174, [%rd8+18];
	{ cvt.f32.bf16 %f3306, %rs174;}
	mul.f32 	%f3347, %f3340, %f3306;
	mul.f32 	%f3348, %f4859, %f3347;
	ld.global.u16 	%rs175, [%rd8+32];
	{ cvt.f32.bf16 %f3307, %rs175;}
	mul.f32 	%f3349, %f3340, %f3307;
	mul.f32 	%f3350, %f4856, %f3349;
	ld.global.u16 	%rs176, [%rd8+34];
	{ cvt.f32.bf16 %f3308, %rs176;}
	mul.f32 	%f3351, %f3340, %f3308;
	mul.f32 	%f3352, %f4855, %f3351;
	ld.global.u16 	%rs177, [%rd8+48];
	{ cvt.f32.bf16 %f3309, %rs177;}
	mul.f32 	%f3353, %f3340, %f3309;
	mul.f32 	%f3354, %f4852, %f3353;
	ld.global.u16 	%rs178, [%rd8+50];
	{ cvt.f32.bf16 %f3310, %rs178;}
	mul.f32 	%f3355, %f3340, %f3310;
	mul.f32 	%f3356, %f4851, %f3355;
	ld.global.u16 	%rs179, [%rd8+64];
	{ cvt.f32.bf16 %f3311, %rs179;}
	mul.f32 	%f3357, %f3340, %f3311;
	mul.f32 	%f3358, %f4848, %f3357;
	ld.global.u16 	%rs180, [%rd8+66];
	{ cvt.f32.bf16 %f3312, %rs180;}
	mul.f32 	%f3359, %f3340, %f3312;
	mul.f32 	%f3360, %f4847, %f3359;
	ld.global.u16 	%rs181, [%rd8+80];
	{ cvt.f32.bf16 %f3313, %rs181;}
	mul.f32 	%f3361, %f3340, %f3313;
	mul.f32 	%f3362, %f4844, %f3361;
	ld.global.u16 	%rs182, [%rd8+82];
	{ cvt.f32.bf16 %f3314, %rs182;}
	mul.f32 	%f3363, %f3340, %f3314;
	mul.f32 	%f3364, %f4843, %f3363;
	ld.global.u16 	%rs183, [%rd8+96];
	{ cvt.f32.bf16 %f3315, %rs183;}
	mul.f32 	%f3365, %f3340, %f3315;
	mul.f32 	%f3366, %f4840, %f3365;
	ld.global.u16 	%rs184, [%rd8+98];
	{ cvt.f32.bf16 %f3316, %rs184;}
	mul.f32 	%f3367, %f3340, %f3316;
	mul.f32 	%f3368, %f4839, %f3367;
	ld.global.u16 	%rs185, [%rd8+112];
	{ cvt.f32.bf16 %f3317, %rs185;}
	mul.f32 	%f3369, %f3340, %f3317;
	mul.f32 	%f3370, %f4836, %f3369;
	ld.global.u16 	%rs186, [%rd8+114];
	{ cvt.f32.bf16 %f3318, %rs186;}
	mul.f32 	%f3371, %f3340, %f3318;
	mul.f32 	%f3372, %f4835, %f3371;
	ld.global.u16 	%rs187, [%rd8+128];
	{ cvt.f32.bf16 %f3319, %rs187;}
	mul.f32 	%f3373, %f3340, %f3319;
	mul.f32 	%f459, %f4832, %f3373;
	ld.global.u16 	%rs188, [%rd8+130];
	{ cvt.f32.bf16 %f3320, %rs188;}
	mul.f32 	%f3374, %f3340, %f3320;
	mul.f32 	%f460, %f4831, %f3374;
	ld.global.u16 	%rs189, [%rd8+144];
	{ cvt.f32.bf16 %f3321, %rs189;}
	mul.f32 	%f3375, %f3340, %f3321;
	mul.f32 	%f461, %f4828, %f3375;
	ld.global.u16 	%rs190, [%rd8+146];
	{ cvt.f32.bf16 %f3322, %rs190;}
	mul.f32 	%f3376, %f3340, %f3322;
	mul.f32 	%f462, %f4827, %f3376;
	ld.global.u16 	%rs191, [%rd8+160];
	{ cvt.f32.bf16 %f3323, %rs191;}
	mul.f32 	%f3377, %f3340, %f3323;
	mul.f32 	%f463, %f4824, %f3377;
	ld.global.u16 	%rs192, [%rd8+162];
	{ cvt.f32.bf16 %f3324, %rs192;}
	mul.f32 	%f3378, %f3340, %f3324;
	mul.f32 	%f464, %f4823, %f3378;
	ld.global.u16 	%rs193, [%rd8+176];
	{ cvt.f32.bf16 %f3325, %rs193;}
	mul.f32 	%f3379, %f3340, %f3325;
	mul.f32 	%f465, %f4820, %f3379;
	ld.global.u16 	%rs194, [%rd8+178];
	{ cvt.f32.bf16 %f3326, %rs194;}
	mul.f32 	%f3380, %f3340, %f3326;
	mul.f32 	%f466, %f4819, %f3380;
	ld.global.u16 	%rs195, [%rd8+192];
	{ cvt.f32.bf16 %f3327, %rs195;}
	mul.f32 	%f3381, %f3340, %f3327;
	mul.f32 	%f467, %f4816, %f3381;
	ld.global.u16 	%rs196, [%rd8+194];
	{ cvt.f32.bf16 %f3328, %rs196;}
	mul.f32 	%f3382, %f3340, %f3328;
	mul.f32 	%f468, %f4815, %f3382;
	ld.global.u16 	%rs197, [%rd8+208];
	{ cvt.f32.bf16 %f3329, %rs197;}
	mul.f32 	%f3383, %f3340, %f3329;
	mul.f32 	%f469, %f4812, %f3383;
	ld.global.u16 	%rs198, [%rd8+210];
	{ cvt.f32.bf16 %f3330, %rs198;}
	mul.f32 	%f3384, %f3340, %f3330;
	mul.f32 	%f470, %f4811, %f3384;
	ld.global.u16 	%rs199, [%rd8+224];
	{ cvt.f32.bf16 %f3331, %rs199;}
	mul.f32 	%f3385, %f3340, %f3331;
	mul.f32 	%f471, %f4808, %f3385;
	ld.global.u16 	%rs200, [%rd8+226];
	{ cvt.f32.bf16 %f3332, %rs200;}
	mul.f32 	%f3386, %f3340, %f3332;
	mul.f32 	%f472, %f4807, %f3386;
	ld.global.u16 	%rs201, [%rd8+240];
	{ cvt.f32.bf16 %f3333, %rs201;}
	mul.f32 	%f3387, %f3340, %f3333;
	mul.f32 	%f473, %f4804, %f3387;
	ld.global.u16 	%rs202, [%rd8+242];
	{ cvt.f32.bf16 %f3334, %rs202;}
	mul.f32 	%f3388, %f3340, %f3334;
	mul.f32 	%f474, %f4803, %f3388;
	shl.b32 	%r466, %r19, 2;
	selp.b32 	%r467, %r466, %r19, %p3;
	add.s32 	%r468, %r467, %r757;
	shl.b32 	%r469, %r468, 5;
	add.s32 	%r470, %r469, %r12;
	mul.wide.s32 	%rd123, %r470, 8;
	add.s64 	%rd124, %rd188, %rd123;
	ld.global.v2.f32 	{%f3389, %f3390}, [%rd124];
	mul.f32 	%f3393, %f3342, %f3389;
	mul.f32 	%f3394, %f3358, %f3390;
	sub.f32 	%f475, %f3393, %f3394;
	mul.f32 	%f3395, %f3342, %f3390;
	fma.rn.f32 	%f476, %f3358, %f3389, %f3395;
	ld.global.v2.f32 	{%f3396, %f3397}, [%rd124+8];
	mul.f32 	%f3400, %f3344, %f3396;
	mul.f32 	%f3401, %f3360, %f3397;
	sub.f32 	%f477, %f3400, %f3401;
	mul.f32 	%f3402, %f3344, %f3397;
	fma.rn.f32 	%f478, %f3360, %f3396, %f3402;
	ld.global.v2.f32 	{%f3403, %f3404}, [%rd124+64];
	mul.f32 	%f3407, %f3346, %f3403;
	mul.f32 	%f3408, %f3362, %f3404;
	sub.f32 	%f479, %f3407, %f3408;
	mul.f32 	%f3409, %f3346, %f3404;
	fma.rn.f32 	%f480, %f3362, %f3403, %f3409;
	ld.global.v2.f32 	{%f3410, %f3411}, [%rd124+72];
	mul.f32 	%f3414, %f3348, %f3410;
	mul.f32 	%f3415, %f3364, %f3411;
	sub.f32 	%f481, %f3414, %f3415;
	mul.f32 	%f3416, %f3348, %f3411;
	fma.rn.f32 	%f482, %f3364, %f3410, %f3416;
	ld.global.v2.f32 	{%f3417, %f3418}, [%rd124+128];
	mul.f32 	%f3421, %f3350, %f3417;
	mul.f32 	%f3422, %f3366, %f3418;
	sub.f32 	%f483, %f3421, %f3422;
	mul.f32 	%f3423, %f3350, %f3418;
	fma.rn.f32 	%f484, %f3366, %f3417, %f3423;
	ld.global.v2.f32 	{%f3424, %f3425}, [%rd124+136];
	mul.f32 	%f3428, %f3352, %f3424;
	mul.f32 	%f3429, %f3368, %f3425;
	sub.f32 	%f485, %f3428, %f3429;
	mul.f32 	%f3430, %f3352, %f3425;
	fma.rn.f32 	%f486, %f3368, %f3424, %f3430;
	ld.global.v2.f32 	{%f3431, %f3432}, [%rd124+192];
	mul.f32 	%f3435, %f3354, %f3431;
	mul.f32 	%f3436, %f3370, %f3432;
	sub.f32 	%f487, %f3435, %f3436;
	mul.f32 	%f3437, %f3354, %f3432;
	fma.rn.f32 	%f488, %f3370, %f3431, %f3437;
	ld.global.v2.f32 	{%f3438, %f3439}, [%rd124+200];
	mul.f32 	%f3442, %f3356, %f3438;
	mul.f32 	%f3443, %f3372, %f3439;
	sub.f32 	%f489, %f3442, %f3443;
	mul.f32 	%f3444, %f3356, %f3439;
	fma.rn.f32 	%f490, %f3372, %f3438, %f3444;
	@%p3 bra 	$L__BB30_32;
	bra.uni 	$L__BB30_28;
$L__BB30_32:
	ld.param.u32 	%r761, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_11];
	ld.param.u32 	%r760, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_9];
	shr.s32 	%r733, %r760, 31;
	shr.u32 	%r734, %r733, 30;
	add.s32 	%r735, %r760, %r734;
	shr.s32 	%r736, %r735, 2;
	add.s32 	%r22, %r19, %r736;
	setp.ge.s32 	%p187, %r22, %r761;
	@%p187 bra 	$L__BB30_34;
	ld.param.u64 	%rd191, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_7];
	cvta.to.global.u64 	%rd190, %rd191;
	shl.b32 	%r753, %r22, 7;
	cvt.s64.s32 	%rd178, %r753;
	add.s64 	%rd179, %rd178, %rd7;
	{ cvt.rn.f16x2.f32 %r737, %f477, %f475; }
	shl.b64 	%rd180, %rd179, 1;
	add.s64 	%rd181, %rd190, %rd180;
	st.global.u32 	[%rd181], %r737;
	{ cvt.rn.f16x2.f32 %r738, %f481, %f479; }
	st.global.u32 	[%rd181+16], %r738;
	{ cvt.rn.f16x2.f32 %r739, %f485, %f483; }
	st.global.u32 	[%rd181+32], %r739;
	{ cvt.rn.f16x2.f32 %r740, %f489, %f487; }
	st.global.u32 	[%rd181+48], %r740;
	{ cvt.rn.f16x2.f32 %r741, %f478, %f476; }
	st.global.u32 	[%rd181+64], %r741;
	{ cvt.rn.f16x2.f32 %r742, %f482, %f480; }
	st.global.u32 	[%rd181+80], %r742;
	{ cvt.rn.f16x2.f32 %r743, %f486, %f484; }
	st.global.u32 	[%rd181+96], %r743;
	{ cvt.rn.f16x2.f32 %r744, %f490, %f488; }
	st.global.u32 	[%rd181+112], %r744;
	{ cvt.rn.f16x2.f32 %r745, %f460, %f459; }
	st.global.u32 	[%rd181+128], %r745;
	{ cvt.rn.f16x2.f32 %r746, %f462, %f461; }
	st.global.u32 	[%rd181+144], %r746;
	{ cvt.rn.f16x2.f32 %r747, %f464, %f463; }
	st.global.u32 	[%rd181+160], %r747;
	{ cvt.rn.f16x2.f32 %r748, %f466, %f465; }
	st.global.u32 	[%rd181+176], %r748;
	{ cvt.rn.f16x2.f32 %r749, %f468, %f467; }
	st.global.u32 	[%rd181+192], %r749;
	{ cvt.rn.f16x2.f32 %r750, %f470, %f469; }
	st.global.u32 	[%rd181+208], %r750;
	{ cvt.rn.f16x2.f32 %r751, %f472, %f471; }
	st.global.u32 	[%rd181+224], %r751;
	{ cvt.rn.f16x2.f32 %r752, %f474, %f473; }
	st.global.u32 	[%rd181+240], %r752;
	bra.uni 	$L__BB30_34;
$L__BB30_28:
	mov.u32 	%r758, %tid.x;
	ld.global.f32 	%f3446, [%rd9];
	mul.f32 	%f3447, %f475, %f3446;
	ld.global.f32 	%f3448, [%rd9+4];
	mul.f32 	%f3449, %f477, %f3448;
	ld.global.f32 	%f3450, [%rd9+32];
	mul.f32 	%f3451, %f479, %f3450;
	ld.global.f32 	%f3452, [%rd9+36];
	mul.f32 	%f3453, %f481, %f3452;
	ld.global.f32 	%f3454, [%rd9+64];
	mul.f32 	%f3455, %f483, %f3454;
	ld.global.f32 	%f3456, [%rd9+68];
	mul.f32 	%f3457, %f485, %f3456;
	ld.global.f32 	%f3458, [%rd9+96];
	mul.f32 	%f3459, %f487, %f3458;
	ld.global.f32 	%f3460, [%rd9+100];
	mul.f32 	%f3461, %f489, %f3460;
	ld.global.f32 	%f3462, [%rd9+128];
	mul.f32 	%f3463, %f476, %f3462;
	ld.global.f32 	%f3464, [%rd9+132];
	mul.f32 	%f3465, %f478, %f3464;
	ld.global.f32 	%f3466, [%rd9+160];
	mul.f32 	%f3467, %f480, %f3466;
	ld.global.f32 	%f3468, [%rd9+164];
	mul.f32 	%f3469, %f482, %f3468;
	ld.global.f32 	%f3470, [%rd9+192];
	mul.f32 	%f3471, %f484, %f3470;
	ld.global.f32 	%f3472, [%rd9+196];
	mul.f32 	%f3473, %f486, %f3472;
	ld.global.f32 	%f3474, [%rd9+224];
	mul.f32 	%f3475, %f488, %f3474;
	ld.global.f32 	%f3476, [%rd9+228];
	mul.f32 	%f3477, %f490, %f3476;
	ld.global.f32 	%f3478, [%rd9+256];
	mul.f32 	%f3479, %f459, %f3478;
	ld.global.f32 	%f3480, [%rd9+260];
	mul.f32 	%f3481, %f460, %f3480;
	ld.global.f32 	%f3482, [%rd9+288];
	mul.f32 	%f3483, %f461, %f3482;
	ld.global.f32 	%f3484, [%rd9+292];
	mul.f32 	%f3485, %f462, %f3484;
	ld.global.f32 	%f3486, [%rd9+320];
	mul.f32 	%f3487, %f463, %f3486;
	ld.global.f32 	%f3488, [%rd9+324];
	mul.f32 	%f3489, %f464, %f3488;
	ld.global.f32 	%f3490, [%rd9+352];
	mul.f32 	%f3491, %f465, %f3490;
	ld.global.f32 	%f3492, [%rd9+356];
	mul.f32 	%f3493, %f466, %f3492;
	ld.global.f32 	%f3494, [%rd9+384];
	mul.f32 	%f3495, %f467, %f3494;
	ld.global.f32 	%f3496, [%rd9+388];
	mul.f32 	%f3497, %f468, %f3496;
	ld.global.f32 	%f3498, [%rd9+416];
	mul.f32 	%f3499, %f469, %f3498;
	ld.global.f32 	%f3500, [%rd9+420];
	mul.f32 	%f3501, %f470, %f3500;
	ld.global.f32 	%f3502, [%rd9+448];
	mul.f32 	%f3503, %f471, %f3502;
	ld.global.f32 	%f3504, [%rd9+452];
	mul.f32 	%f3505, %f472, %f3504;
	ld.global.f32 	%f3506, [%rd9+480];
	mul.f32 	%f3507, %f473, %f3506;
	ld.global.f32 	%f3508, [%rd9+484];
	mul.f32 	%f3509, %f474, %f3508;
	add.f32 	%f3510, %f3447, %f3449;
	sub.f32 	%f3511, %f3447, %f3449;
	add.f32 	%f3512, %f3451, %f3453;
	sub.f32 	%f3513, %f3451, %f3453;
	add.f32 	%f3514, %f3455, %f3457;
	sub.f32 	%f3515, %f3455, %f3457;
	add.f32 	%f3516, %f3459, %f3461;
	sub.f32 	%f3517, %f3459, %f3461;
	add.f32 	%f3518, %f3463, %f3465;
	sub.f32 	%f3519, %f3463, %f3465;
	add.f32 	%f3520, %f3467, %f3469;
	sub.f32 	%f3521, %f3467, %f3469;
	add.f32 	%f3522, %f3471, %f3473;
	sub.f32 	%f3523, %f3471, %f3473;
	add.f32 	%f3524, %f3475, %f3477;
	sub.f32 	%f3525, %f3475, %f3477;
	add.f32 	%f3526, %f3479, %f3481;
	sub.f32 	%f3527, %f3479, %f3481;
	add.f32 	%f3528, %f3483, %f3485;
	sub.f32 	%f3529, %f3483, %f3485;
	add.f32 	%f3530, %f3487, %f3489;
	sub.f32 	%f3531, %f3487, %f3489;
	add.f32 	%f3532, %f3491, %f3493;
	sub.f32 	%f3533, %f3491, %f3493;
	add.f32 	%f3534, %f3495, %f3497;
	sub.f32 	%f3535, %f3495, %f3497;
	add.f32 	%f3536, %f3499, %f3501;
	sub.f32 	%f3537, %f3499, %f3501;
	add.f32 	%f3538, %f3503, %f3505;
	sub.f32 	%f3539, %f3503, %f3505;
	add.f32 	%f3540, %f3507, %f3509;
	sub.f32 	%f3541, %f3507, %f3509;
	and.b32  	%r472, %r758, 1;
	setp.eq.b32 	%p103, %r472, 1;
	mov.b32 	%r473, %f3510;
	shfl.sync.bfly.b32 	%r476|%p104, %r473, %r460, %r459, %r461;
	mov.b32 	%f3542, %r476;
	neg.f32 	%f3543, %f3510;
	selp.f32 	%f3544, %f3543, %f3510, %p103;
	add.f32 	%f3545, %f3544, %f3542;
	mov.b32 	%r477, %f3511;
	shfl.sync.bfly.b32 	%r478|%p105, %r477, %r460, %r459, %r461;
	mov.b32 	%f3546, %r478;
	neg.f32 	%f3547, %f3511;
	selp.f32 	%f3548, %f3547, %f3511, %p103;
	add.f32 	%f3549, %f3548, %f3546;
	mov.b32 	%r479, %f3512;
	shfl.sync.bfly.b32 	%r480|%p106, %r479, %r460, %r459, %r461;
	mov.b32 	%f3550, %r480;
	neg.f32 	%f3551, %f3512;
	selp.f32 	%f3552, %f3551, %f3512, %p103;
	add.f32 	%f3553, %f3552, %f3550;
	mov.b32 	%r481, %f3513;
	shfl.sync.bfly.b32 	%r482|%p107, %r481, %r460, %r459, %r461;
	mov.b32 	%f3554, %r482;
	neg.f32 	%f3555, %f3513;
	selp.f32 	%f3556, %f3555, %f3513, %p103;
	add.f32 	%f3557, %f3556, %f3554;
	mov.b32 	%r483, %f3514;
	shfl.sync.bfly.b32 	%r484|%p108, %r483, %r460, %r459, %r461;
	mov.b32 	%f3558, %r484;
	neg.f32 	%f3559, %f3514;
	selp.f32 	%f3560, %f3559, %f3514, %p103;
	add.f32 	%f3561, %f3560, %f3558;
	mov.b32 	%r485, %f3515;
	shfl.sync.bfly.b32 	%r486|%p109, %r485, %r460, %r459, %r461;
	mov.b32 	%f3562, %r486;
	neg.f32 	%f3563, %f3515;
	selp.f32 	%f3564, %f3563, %f3515, %p103;
	add.f32 	%f3565, %f3564, %f3562;
	mov.b32 	%r487, %f3516;
	shfl.sync.bfly.b32 	%r488|%p110, %r487, %r460, %r459, %r461;
	mov.b32 	%f3566, %r488;
	neg.f32 	%f3567, %f3516;
	selp.f32 	%f3568, %f3567, %f3516, %p103;
	add.f32 	%f3569, %f3568, %f3566;
	mov.b32 	%r489, %f3517;
	shfl.sync.bfly.b32 	%r490|%p111, %r489, %r460, %r459, %r461;
	mov.b32 	%f3570, %r490;
	neg.f32 	%f3571, %f3517;
	selp.f32 	%f3572, %f3571, %f3517, %p103;
	add.f32 	%f3573, %f3572, %f3570;
	mov.b32 	%r491, %f3518;
	shfl.sync.bfly.b32 	%r492|%p112, %r491, %r460, %r459, %r461;
	mov.b32 	%f3574, %r492;
	neg.f32 	%f3575, %f3518;
	selp.f32 	%f3576, %f3575, %f3518, %p103;
	add.f32 	%f3577, %f3576, %f3574;
	mov.b32 	%r493, %f3519;
	shfl.sync.bfly.b32 	%r494|%p113, %r493, %r460, %r459, %r461;
	mov.b32 	%f3578, %r494;
	neg.f32 	%f3579, %f3519;
	selp.f32 	%f3580, %f3579, %f3519, %p103;
	add.f32 	%f3581, %f3580, %f3578;
	mov.b32 	%r495, %f3520;
	shfl.sync.bfly.b32 	%r496|%p114, %r495, %r460, %r459, %r461;
	mov.b32 	%f3582, %r496;
	neg.f32 	%f3583, %f3520;
	selp.f32 	%f3584, %f3583, %f3520, %p103;
	add.f32 	%f3585, %f3584, %f3582;
	mov.b32 	%r497, %f3521;
	shfl.sync.bfly.b32 	%r498|%p115, %r497, %r460, %r459, %r461;
	mov.b32 	%f3586, %r498;
	neg.f32 	%f3587, %f3521;
	selp.f32 	%f3588, %f3587, %f3521, %p103;
	add.f32 	%f3589, %f3588, %f3586;
	mov.b32 	%r499, %f3522;
	shfl.sync.bfly.b32 	%r500|%p116, %r499, %r460, %r459, %r461;
	mov.b32 	%f3590, %r500;
	neg.f32 	%f3591, %f3522;
	selp.f32 	%f3592, %f3591, %f3522, %p103;
	add.f32 	%f3593, %f3592, %f3590;
	mov.b32 	%r501, %f3523;
	shfl.sync.bfly.b32 	%r502|%p117, %r501, %r460, %r459, %r461;
	mov.b32 	%f3594, %r502;
	neg.f32 	%f3595, %f3523;
	selp.f32 	%f3596, %f3595, %f3523, %p103;
	add.f32 	%f3597, %f3596, %f3594;
	mov.b32 	%r503, %f3524;
	shfl.sync.bfly.b32 	%r504|%p118, %r503, %r460, %r459, %r461;
	mov.b32 	%f3598, %r504;
	neg.f32 	%f3599, %f3524;
	selp.f32 	%f3600, %f3599, %f3524, %p103;
	add.f32 	%f3601, %f3600, %f3598;
	mov.b32 	%r505, %f3525;
	shfl.sync.bfly.b32 	%r506|%p119, %r505, %r460, %r459, %r461;
	mov.b32 	%f3602, %r506;
	neg.f32 	%f3603, %f3525;
	selp.f32 	%f3604, %f3603, %f3525, %p103;
	add.f32 	%f3605, %f3604, %f3602;
	mov.b32 	%r507, %f3526;
	shfl.sync.bfly.b32 	%r508|%p120, %r507, %r460, %r459, %r461;
	mov.b32 	%f3606, %r508;
	neg.f32 	%f3607, %f3526;
	selp.f32 	%f3608, %f3607, %f3526, %p103;
	add.f32 	%f3609, %f3608, %f3606;
	mov.b32 	%r509, %f3527;
	shfl.sync.bfly.b32 	%r510|%p121, %r509, %r460, %r459, %r461;
	mov.b32 	%f3610, %r510;
	neg.f32 	%f3611, %f3527;
	selp.f32 	%f3612, %f3611, %f3527, %p103;
	add.f32 	%f3613, %f3612, %f3610;
	mov.b32 	%r511, %f3528;
	shfl.sync.bfly.b32 	%r512|%p122, %r511, %r460, %r459, %r461;
	mov.b32 	%f3614, %r512;
	neg.f32 	%f3615, %f3528;
	selp.f32 	%f3616, %f3615, %f3528, %p103;
	add.f32 	%f3617, %f3616, %f3614;
	mov.b32 	%r513, %f3529;
	shfl.sync.bfly.b32 	%r514|%p123, %r513, %r460, %r459, %r461;
	mov.b32 	%f3618, %r514;
	neg.f32 	%f3619, %f3529;
	selp.f32 	%f3620, %f3619, %f3529, %p103;
	add.f32 	%f3621, %f3620, %f3618;
	mov.b32 	%r515, %f3530;
	shfl.sync.bfly.b32 	%r516|%p124, %r515, %r460, %r459, %r461;
	mov.b32 	%f3622, %r516;
	neg.f32 	%f3623, %f3530;
	selp.f32 	%f3624, %f3623, %f3530, %p103;
	add.f32 	%f3625, %f3624, %f3622;
	mov.b32 	%r517, %f3531;
	shfl.sync.bfly.b32 	%r518|%p125, %r517, %r460, %r459, %r461;
	mov.b32 	%f3626, %r518;
	neg.f32 	%f3627, %f3531;
	selp.f32 	%f3628, %f3627, %f3531, %p103;
	add.f32 	%f3629, %f3628, %f3626;
	mov.b32 	%r519, %f3532;
	shfl.sync.bfly.b32 	%r520|%p126, %r519, %r460, %r459, %r461;
	mov.b32 	%f3630, %r520;
	neg.f32 	%f3631, %f3532;
	selp.f32 	%f3632, %f3631, %f3532, %p103;
	add.f32 	%f3633, %f3632, %f3630;
	mov.b32 	%r521, %f3533;
	shfl.sync.bfly.b32 	%r522|%p127, %r521, %r460, %r459, %r461;
	mov.b32 	%f3634, %r522;
	neg.f32 	%f3635, %f3533;
	selp.f32 	%f3636, %f3635, %f3533, %p103;
	add.f32 	%f3637, %f3636, %f3634;
	mov.b32 	%r523, %f3534;
	shfl.sync.bfly.b32 	%r524|%p128, %r523, %r460, %r459, %r461;
	mov.b32 	%f3638, %r524;
	neg.f32 	%f3639, %f3534;
	selp.f32 	%f3640, %f3639, %f3534, %p103;
	add.f32 	%f3641, %f3640, %f3638;
	mov.b32 	%r525, %f3535;
	shfl.sync.bfly.b32 	%r526|%p129, %r525, %r460, %r459, %r461;
	mov.b32 	%f3642, %r526;
	neg.f32 	%f3643, %f3535;
	selp.f32 	%f3644, %f3643, %f3535, %p103;
	add.f32 	%f3645, %f3644, %f3642;
	mov.b32 	%r527, %f3536;
	shfl.sync.bfly.b32 	%r528|%p130, %r527, %r460, %r459, %r461;
	mov.b32 	%f3646, %r528;
	neg.f32 	%f3647, %f3536;
	selp.f32 	%f3648, %f3647, %f3536, %p103;
	add.f32 	%f3649, %f3648, %f3646;
	mov.b32 	%r529, %f3537;
	shfl.sync.bfly.b32 	%r530|%p131, %r529, %r460, %r459, %r461;
	mov.b32 	%f3650, %r530;
	neg.f32 	%f3651, %f3537;
	selp.f32 	%f3652, %f3651, %f3537, %p103;
	add.f32 	%f3653, %f3652, %f3650;
	mov.b32 	%r531, %f3538;
	shfl.sync.bfly.b32 	%r532|%p132, %r531, %r460, %r459, %r461;
	mov.b32 	%f3654, %r532;
	neg.f32 	%f3655, %f3538;
	selp.f32 	%f3656, %f3655, %f3538, %p103;
	add.f32 	%f3657, %f3656, %f3654;
	mov.b32 	%r533, %f3539;
	shfl.sync.bfly.b32 	%r534|%p133, %r533, %r460, %r459, %r461;
	mov.b32 	%f3658, %r534;
	neg.f32 	%f3659, %f3539;
	selp.f32 	%f3660, %f3659, %f3539, %p103;
	add.f32 	%f3661, %f3660, %f3658;
	mov.b32 	%r535, %f3540;
	shfl.sync.bfly.b32 	%r536|%p134, %r535, %r460, %r459, %r461;
	mov.b32 	%f3662, %r536;
	neg.f32 	%f3663, %f3540;
	selp.f32 	%f3664, %f3663, %f3540, %p103;
	add.f32 	%f3665, %f3664, %f3662;
	mov.b32 	%r537, %f3541;
	shfl.sync.bfly.b32 	%r538|%p135, %r537, %r460, %r459, %r461;
	mov.b32 	%f3666, %r538;
	neg.f32 	%f3667, %f3541;
	selp.f32 	%f3668, %f3667, %f3541, %p103;
	add.f32 	%f3669, %f3668, %f3666;
	and.b32  	%r539, %r758, 2;
	setp.eq.s32 	%p136, %r539, 0;
	mov.b32 	%r541, %f3545;
	shfl.sync.bfly.b32 	%r542|%p137, %r541, %r464, %r459, %r461;
	mov.b32 	%f3670, %r542;
	neg.f32 	%f3671, %f3545;
	selp.f32 	%f3672, %f3545, %f3671, %p136;
	add.f32 	%f3673, %f3672, %f3670;
	mov.b32 	%r543, %f3549;
	shfl.sync.bfly.b32 	%r544|%p138, %r543, %r464, %r459, %r461;
	mov.b32 	%f3674, %r544;
	neg.f32 	%f3675, %f3549;
	selp.f32 	%f3676, %f3549, %f3675, %p136;
	add.f32 	%f3677, %f3676, %f3674;
	mov.b32 	%r545, %f3553;
	shfl.sync.bfly.b32 	%r546|%p139, %r545, %r464, %r459, %r461;
	mov.b32 	%f3678, %r546;
	neg.f32 	%f3679, %f3553;
	selp.f32 	%f3680, %f3553, %f3679, %p136;
	add.f32 	%f3681, %f3680, %f3678;
	mov.b32 	%r547, %f3557;
	shfl.sync.bfly.b32 	%r548|%p140, %r547, %r464, %r459, %r461;
	mov.b32 	%f3682, %r548;
	neg.f32 	%f3683, %f3557;
	selp.f32 	%f3684, %f3557, %f3683, %p136;
	add.f32 	%f3685, %f3684, %f3682;
	mov.b32 	%r549, %f3561;
	shfl.sync.bfly.b32 	%r550|%p141, %r549, %r464, %r459, %r461;
	mov.b32 	%f3686, %r550;
	neg.f32 	%f3687, %f3561;
	selp.f32 	%f3688, %f3561, %f3687, %p136;
	add.f32 	%f3689, %f3688, %f3686;
	mov.b32 	%r551, %f3565;
	shfl.sync.bfly.b32 	%r552|%p142, %r551, %r464, %r459, %r461;
	mov.b32 	%f3690, %r552;
	neg.f32 	%f3691, %f3565;
	selp.f32 	%f3692, %f3565, %f3691, %p136;
	add.f32 	%f3693, %f3692, %f3690;
	mov.b32 	%r553, %f3569;
	shfl.sync.bfly.b32 	%r554|%p143, %r553, %r464, %r459, %r461;
	mov.b32 	%f3694, %r554;
	neg.f32 	%f3695, %f3569;
	selp.f32 	%f3696, %f3569, %f3695, %p136;
	add.f32 	%f3697, %f3696, %f3694;
	mov.b32 	%r555, %f3573;
	shfl.sync.bfly.b32 	%r556|%p144, %r555, %r464, %r459, %r461;
	mov.b32 	%f3698, %r556;
	neg.f32 	%f3699, %f3573;
	selp.f32 	%f3700, %f3573, %f3699, %p136;
	add.f32 	%f3701, %f3700, %f3698;
	mov.b32 	%r557, %f3577;
	shfl.sync.bfly.b32 	%r558|%p145, %r557, %r464, %r459, %r461;
	mov.b32 	%f3702, %r558;
	neg.f32 	%f3703, %f3577;
	selp.f32 	%f3704, %f3577, %f3703, %p136;
	add.f32 	%f3705, %f3704, %f3702;
	mov.b32 	%r559, %f3581;
	shfl.sync.bfly.b32 	%r560|%p146, %r559, %r464, %r459, %r461;
	mov.b32 	%f3706, %r560;
	neg.f32 	%f3707, %f3581;
	selp.f32 	%f3708, %f3581, %f3707, %p136;
	add.f32 	%f3709, %f3708, %f3706;
	mov.b32 	%r561, %f3585;
	shfl.sync.bfly.b32 	%r562|%p147, %r561, %r464, %r459, %r461;
	mov.b32 	%f3710, %r562;
	neg.f32 	%f3711, %f3585;
	selp.f32 	%f3712, %f3585, %f3711, %p136;
	add.f32 	%f3713, %f3712, %f3710;
	mov.b32 	%r563, %f3589;
	shfl.sync.bfly.b32 	%r564|%p148, %r563, %r464, %r459, %r461;
	mov.b32 	%f3714, %r564;
	neg.f32 	%f3715, %f3589;
	selp.f32 	%f3716, %f3589, %f3715, %p136;
	add.f32 	%f3717, %f3716, %f3714;
	mov.b32 	%r565, %f3593;
	shfl.sync.bfly.b32 	%r566|%p149, %r565, %r464, %r459, %r461;
	mov.b32 	%f3718, %r566;
	neg.f32 	%f3719, %f3593;
	selp.f32 	%f3720, %f3593, %f3719, %p136;
	add.f32 	%f3721, %f3720, %f3718;
	mov.b32 	%r567, %f3597;
	shfl.sync.bfly.b32 	%r568|%p150, %r567, %r464, %r459, %r461;
	mov.b32 	%f3722, %r568;
	neg.f32 	%f3723, %f3597;
	selp.f32 	%f3724, %f3597, %f3723, %p136;
	add.f32 	%f3725, %f3724, %f3722;
	mov.b32 	%r569, %f3601;
	shfl.sync.bfly.b32 	%r570|%p151, %r569, %r464, %r459, %r461;
	mov.b32 	%f3726, %r570;
	neg.f32 	%f3727, %f3601;
	selp.f32 	%f3728, %f3601, %f3727, %p136;
	add.f32 	%f3729, %f3728, %f3726;
	mov.b32 	%r571, %f3605;
	shfl.sync.bfly.b32 	%r572|%p152, %r571, %r464, %r459, %r461;
	mov.b32 	%f3730, %r572;
	neg.f32 	%f3731, %f3605;
	selp.f32 	%f3732, %f3605, %f3731, %p136;
	add.f32 	%f3733, %f3732, %f3730;
	mov.b32 	%r573, %f3609;
	shfl.sync.bfly.b32 	%r574|%p153, %r573, %r464, %r459, %r461;
	mov.b32 	%f3734, %r574;
	neg.f32 	%f3735, %f3609;
	selp.f32 	%f3736, %f3609, %f3735, %p136;
	add.f32 	%f3737, %f3736, %f3734;
	mov.b32 	%r575, %f3613;
	shfl.sync.bfly.b32 	%r576|%p154, %r575, %r464, %r459, %r461;
	mov.b32 	%f3738, %r576;
	neg.f32 	%f3739, %f3613;
	selp.f32 	%f3740, %f3613, %f3739, %p136;
	add.f32 	%f3741, %f3740, %f3738;
	mov.b32 	%r577, %f3617;
	shfl.sync.bfly.b32 	%r578|%p155, %r577, %r464, %r459, %r461;
	mov.b32 	%f3742, %r578;
	neg.f32 	%f3743, %f3617;
	selp.f32 	%f3744, %f3617, %f3743, %p136;
	add.f32 	%f3745, %f3744, %f3742;
	mov.b32 	%r579, %f3621;
	shfl.sync.bfly.b32 	%r580|%p156, %r579, %r464, %r459, %r461;
	mov.b32 	%f3746, %r580;
	neg.f32 	%f3747, %f3621;
	selp.f32 	%f3748, %f3621, %f3747, %p136;
	add.f32 	%f3749, %f3748, %f3746;
	mov.b32 	%r581, %f3625;
	shfl.sync.bfly.b32 	%r582|%p157, %r581, %r464, %r459, %r461;
	mov.b32 	%f3750, %r582;
	neg.f32 	%f3751, %f3625;
	selp.f32 	%f3752, %f3625, %f3751, %p136;
	add.f32 	%f3753, %f3752, %f3750;
	mov.b32 	%r583, %f3629;
	shfl.sync.bfly.b32 	%r584|%p158, %r583, %r464, %r459, %r461;
	mov.b32 	%f3754, %r584;
	neg.f32 	%f3755, %f3629;
	selp.f32 	%f3756, %f3629, %f3755, %p136;
	add.f32 	%f3757, %f3756, %f3754;
	mov.b32 	%r585, %f3633;
	shfl.sync.bfly.b32 	%r586|%p159, %r585, %r464, %r459, %r461;
	mov.b32 	%f3758, %r586;
	neg.f32 	%f3759, %f3633;
	selp.f32 	%f3760, %f3633, %f3759, %p136;
	add.f32 	%f3761, %f3760, %f3758;
	mov.b32 	%r587, %f3637;
	shfl.sync.bfly.b32 	%r588|%p160, %r587, %r464, %r459, %r461;
	mov.b32 	%f3762, %r588;
	neg.f32 	%f3763, %f3637;
	selp.f32 	%f3764, %f3637, %f3763, %p136;
	add.f32 	%f3765, %f3764, %f3762;
	mov.b32 	%r589, %f3641;
	shfl.sync.bfly.b32 	%r590|%p161, %r589, %r464, %r459, %r461;
	mov.b32 	%f3766, %r590;
	neg.f32 	%f3767, %f3641;
	selp.f32 	%f3768, %f3641, %f3767, %p136;
	add.f32 	%f3769, %f3768, %f3766;
	mov.b32 	%r591, %f3645;
	shfl.sync.bfly.b32 	%r592|%p162, %r591, %r464, %r459, %r461;
	mov.b32 	%f3770, %r592;
	neg.f32 	%f3771, %f3645;
	selp.f32 	%f3772, %f3645, %f3771, %p136;
	add.f32 	%f3773, %f3772, %f3770;
	mov.b32 	%r593, %f3649;
	shfl.sync.bfly.b32 	%r594|%p163, %r593, %r464, %r459, %r461;
	mov.b32 	%f3774, %r594;
	neg.f32 	%f3775, %f3649;
	selp.f32 	%f3776, %f3649, %f3775, %p136;
	add.f32 	%f3777, %f3776, %f3774;
	mov.b32 	%r595, %f3653;
	shfl.sync.bfly.b32 	%r596|%p164, %r595, %r464, %r459, %r461;
	mov.b32 	%f3778, %r596;
	neg.f32 	%f3779, %f3653;
	selp.f32 	%f3780, %f3653, %f3779, %p136;
	add.f32 	%f3781, %f3780, %f3778;
	mov.b32 	%r597, %f3657;
	shfl.sync.bfly.b32 	%r598|%p165, %r597, %r464, %r459, %r461;
	mov.b32 	%f3782, %r598;
	neg.f32 	%f3783, %f3657;
	selp.f32 	%f3784, %f3657, %f3783, %p136;
	add.f32 	%f3785, %f3784, %f3782;
	mov.b32 	%r599, %f3661;
	shfl.sync.bfly.b32 	%r600|%p166, %r599, %r464, %r459, %r461;
	mov.b32 	%f3786, %r600;
	neg.f32 	%f3787, %f3661;
	selp.f32 	%f3788, %f3661, %f3787, %p136;
	add.f32 	%f3789, %f3788, %f3786;
	mov.b32 	%r601, %f3665;
	shfl.sync.bfly.b32 	%r602|%p167, %r601, %r464, %r459, %r461;
	mov.b32 	%f3790, %r602;
	neg.f32 	%f3791, %f3665;
	selp.f32 	%f3792, %f3665, %f3791, %p136;
	add.f32 	%f3793, %f3792, %f3790;
	mov.b32 	%r603, %f3669;
	shfl.sync.bfly.b32 	%r604|%p168, %r603, %r464, %r459, %r461;
	mov.b32 	%f3794, %r604;
	neg.f32 	%f3795, %f3669;
	selp.f32 	%f3796, %f3669, %f3795, %p136;
	add.f32 	%f3797, %f3796, %f3794;
	add.f32 	%f3798, %f3673, %f3681;
	sub.f32 	%f3799, %f3673, %f3681;
	add.f32 	%f3800, %f3677, %f3685;
	sub.f32 	%f3801, %f3677, %f3685;
	add.f32 	%f3802, %f3689, %f3697;
	sub.f32 	%f3803, %f3689, %f3697;
	add.f32 	%f3804, %f3693, %f3701;
	sub.f32 	%f3805, %f3693, %f3701;
	add.f32 	%f3806, %f3705, %f3713;
	sub.f32 	%f3807, %f3705, %f3713;
	add.f32 	%f3808, %f3709, %f3717;
	sub.f32 	%f3809, %f3709, %f3717;
	add.f32 	%f3810, %f3721, %f3729;
	sub.f32 	%f3811, %f3721, %f3729;
	add.f32 	%f3812, %f3725, %f3733;
	sub.f32 	%f3813, %f3725, %f3733;
	add.f32 	%f3814, %f3737, %f3745;
	sub.f32 	%f3815, %f3737, %f3745;
	add.f32 	%f3816, %f3741, %f3749;
	sub.f32 	%f3817, %f3741, %f3749;
	add.f32 	%f3818, %f3753, %f3761;
	sub.f32 	%f3819, %f3753, %f3761;
	add.f32 	%f3820, %f3757, %f3765;
	sub.f32 	%f3821, %f3757, %f3765;
	add.f32 	%f3822, %f3769, %f3777;
	sub.f32 	%f3823, %f3769, %f3777;
	add.f32 	%f3824, %f3773, %f3781;
	sub.f32 	%f3825, %f3773, %f3781;
	add.f32 	%f3826, %f3785, %f3793;
	sub.f32 	%f3827, %f3785, %f3793;
	add.f32 	%f3828, %f3789, %f3797;
	sub.f32 	%f3829, %f3789, %f3797;
	add.f32 	%f3830, %f3798, %f3802;
	sub.f32 	%f3831, %f3798, %f3802;
	add.f32 	%f3832, %f3800, %f3804;
	sub.f32 	%f3833, %f3800, %f3804;
	add.f32 	%f3834, %f3799, %f3803;
	sub.f32 	%f3835, %f3799, %f3803;
	add.f32 	%f3836, %f3801, %f3805;
	sub.f32 	%f3837, %f3801, %f3805;
	add.f32 	%f3838, %f3806, %f3810;
	sub.f32 	%f3839, %f3806, %f3810;
	add.f32 	%f3840, %f3808, %f3812;
	sub.f32 	%f3841, %f3808, %f3812;
	add.f32 	%f3842, %f3807, %f3811;
	sub.f32 	%f3843, %f3807, %f3811;
	add.f32 	%f3844, %f3809, %f3813;
	sub.f32 	%f3845, %f3809, %f3813;
	add.f32 	%f3846, %f3814, %f3818;
	sub.f32 	%f3847, %f3814, %f3818;
	add.f32 	%f3848, %f3816, %f3820;
	sub.f32 	%f3849, %f3816, %f3820;
	add.f32 	%f3850, %f3815, %f3819;
	sub.f32 	%f3851, %f3815, %f3819;
	add.f32 	%f3852, %f3817, %f3821;
	sub.f32 	%f3853, %f3817, %f3821;
	add.f32 	%f3854, %f3822, %f3826;
	sub.f32 	%f3855, %f3822, %f3826;
	add.f32 	%f3856, %f3824, %f3828;
	sub.f32 	%f3857, %f3824, %f3828;
	add.f32 	%f3858, %f3823, %f3827;
	sub.f32 	%f3859, %f3823, %f3827;
	add.f32 	%f3860, %f3825, %f3829;
	sub.f32 	%f3861, %f3825, %f3829;
	add.f32 	%f3862, %f3830, %f3838;
	sub.f32 	%f3863, %f3830, %f3838;
	add.f32 	%f3864, %f3832, %f3840;
	sub.f32 	%f3865, %f3832, %f3840;
	add.f32 	%f3866, %f3834, %f3842;
	sub.f32 	%f3867, %f3834, %f3842;
	add.f32 	%f3868, %f3836, %f3844;
	sub.f32 	%f3869, %f3836, %f3844;
	add.f32 	%f3870, %f3831, %f3839;
	sub.f32 	%f3871, %f3831, %f3839;
	add.f32 	%f3872, %f3833, %f3841;
	sub.f32 	%f3873, %f3833, %f3841;
	add.f32 	%f3874, %f3835, %f3843;
	sub.f32 	%f3875, %f3835, %f3843;
	add.f32 	%f3876, %f3837, %f3845;
	sub.f32 	%f3877, %f3837, %f3845;
	add.f32 	%f3878, %f3846, %f3854;
	sub.f32 	%f3879, %f3846, %f3854;
	add.f32 	%f3880, %f3848, %f3856;
	sub.f32 	%f3881, %f3848, %f3856;
	add.f32 	%f3882, %f3850, %f3858;
	sub.f32 	%f3883, %f3850, %f3858;
	add.f32 	%f3884, %f3852, %f3860;
	sub.f32 	%f3885, %f3852, %f3860;
	add.f32 	%f3886, %f3847, %f3855;
	sub.f32 	%f3887, %f3847, %f3855;
	add.f32 	%f3888, %f3849, %f3857;
	sub.f32 	%f3889, %f3849, %f3857;
	add.f32 	%f3890, %f3851, %f3859;
	sub.f32 	%f3891, %f3851, %f3859;
	add.f32 	%f3892, %f3853, %f3861;
	sub.f32 	%f3893, %f3853, %f3861;
	add.f32 	%f491, %f3862, %f3878;
	sub.f32 	%f492, %f3862, %f3878;
	add.f32 	%f493, %f3864, %f3880;
	sub.f32 	%f494, %f3864, %f3880;
	add.f32 	%f495, %f3866, %f3882;
	sub.f32 	%f496, %f3866, %f3882;
	add.f32 	%f497, %f3868, %f3884;
	sub.f32 	%f498, %f3868, %f3884;
	add.f32 	%f499, %f3870, %f3886;
	sub.f32 	%f500, %f3870, %f3886;
	add.f32 	%f501, %f3872, %f3888;
	sub.f32 	%f502, %f3872, %f3888;
	add.f32 	%f503, %f3874, %f3890;
	sub.f32 	%f504, %f3874, %f3890;
	add.f32 	%f505, %f3876, %f3892;
	sub.f32 	%f506, %f3876, %f3892;
	add.f32 	%f507, %f3863, %f3879;
	sub.f32 	%f508, %f3863, %f3879;
	add.f32 	%f509, %f3865, %f3881;
	sub.f32 	%f510, %f3865, %f3881;
	add.f32 	%f511, %f3867, %f3883;
	sub.f32 	%f512, %f3867, %f3883;
	add.f32 	%f513, %f3869, %f3885;
	sub.f32 	%f514, %f3869, %f3885;
	add.f32 	%f515, %f3871, %f3887;
	sub.f32 	%f516, %f3871, %f3887;
	add.f32 	%f517, %f3873, %f3889;
	sub.f32 	%f518, %f3873, %f3889;
	add.f32 	%f519, %f3875, %f3891;
	sub.f32 	%f520, %f3875, %f3891;
	add.f32 	%f521, %f3877, %f3893;
	sub.f32 	%f522, %f3877, %f3893;
	abs.f32 	%f3894, %f491;
	abs.f32 	%f3895, %f493;
	max.f32 	%f3896, %f3894, %f3895;
	mov.f32 	%f3445, 0f00000000;
	max.f32 	%f3897, %f3445, %f3896;
	abs.f32 	%f3898, %f495;
	abs.f32 	%f3899, %f497;
	max.f32 	%f3900, %f3898, %f3899;
	max.f32 	%f3901, %f3897, %f3900;
	abs.f32 	%f3902, %f499;
	abs.f32 	%f3903, %f501;
	max.f32 	%f3904, %f3902, %f3903;
	max.f32 	%f3905, %f3901, %f3904;
	abs.f32 	%f3906, %f503;
	abs.f32 	%f3907, %f505;
	max.f32 	%f3908, %f3906, %f3907;
	max.f32 	%f3909, %f3905, %f3908;
	abs.f32 	%f3910, %f507;
	abs.f32 	%f3911, %f509;
	max.f32 	%f3912, %f3910, %f3911;
	max.f32 	%f3913, %f3909, %f3912;
	abs.f32 	%f3914, %f511;
	abs.f32 	%f3915, %f513;
	max.f32 	%f3916, %f3914, %f3915;
	max.f32 	%f3917, %f3913, %f3916;
	abs.f32 	%f3918, %f515;
	abs.f32 	%f3919, %f517;
	max.f32 	%f3920, %f3918, %f3919;
	max.f32 	%f3921, %f3917, %f3920;
	abs.f32 	%f3922, %f519;
	abs.f32 	%f3923, %f521;
	max.f32 	%f3924, %f3922, %f3923;
	max.f32 	%f3925, %f3921, %f3924;
	abs.f32 	%f3926, %f492;
	abs.f32 	%f3927, %f494;
	max.f32 	%f3928, %f3926, %f3927;
	max.f32 	%f3929, %f3925, %f3928;
	abs.f32 	%f3930, %f496;
	abs.f32 	%f3931, %f498;
	max.f32 	%f3932, %f3930, %f3931;
	max.f32 	%f3933, %f3929, %f3932;
	abs.f32 	%f3934, %f500;
	abs.f32 	%f3935, %f502;
	max.f32 	%f3936, %f3934, %f3935;
	max.f32 	%f3937, %f3933, %f3936;
	abs.f32 	%f3938, %f504;
	abs.f32 	%f3939, %f506;
	max.f32 	%f3940, %f3938, %f3939;
	max.f32 	%f3941, %f3937, %f3940;
	abs.f32 	%f3942, %f508;
	abs.f32 	%f3943, %f510;
	max.f32 	%f3944, %f3942, %f3943;
	max.f32 	%f3945, %f3941, %f3944;
	abs.f32 	%f3946, %f512;
	abs.f32 	%f3947, %f514;
	max.f32 	%f3948, %f3946, %f3947;
	max.f32 	%f3949, %f3945, %f3948;
	abs.f32 	%f3950, %f516;
	abs.f32 	%f3951, %f518;
	max.f32 	%f3952, %f3950, %f3951;
	max.f32 	%f3953, %f3949, %f3952;
	abs.f32 	%f3954, %f520;
	abs.f32 	%f3955, %f522;
	max.f32 	%f3956, %f3954, %f3955;
	max.f32 	%f3957, %f3953, %f3956;
	shl.b32 	%r605, %r19, 3;
	shr.s32 	%r606, %r766, 31;
	shr.u32 	%r607, %r606, 25;
	add.s32 	%r608, %r766, %r607;
	shr.s32 	%r20, %r608, 7;
	add.s32 	%r21, %r605, %r20;
	mov.b32 	%r609, %f3957;
	shfl.sync.bfly.b32 	%r610|%p169, %r609, %r460, %r459, %r461;
	mov.b32 	%f3958, %r610;
	max.f32 	%f3959, %f3957, %f3958;
	mov.b32 	%r611, %f3959;
	shfl.sync.bfly.b32 	%r612|%p170, %r611, %r464, %r459, %r461;
	mov.b32 	%f3960, %r612;
	max.f32 	%f523, %f3959, %f3960;
	setp.eq.f32 	%p171, %f523, 0f00000000;
	mov.f32 	%f4934, %f3445;
	@%p171 bra 	$L__BB30_30;
	rcp.rn.f32 	%f4934, %f523;
$L__BB30_30:
	mul.f32 	%f3961, %f4934, 0f42FE0000;
	mul.f32 	%f3962, %f3961, %f491;
	cvt.rni.f32.f32 	%f3963, %f3962;
	neg.f32 	%f3964, %f491;
	div.rn.f32 	%f3965, %f523, 0f42FE0000;
	fma.rn.f32 	%f3966, %f3963, %f3965, %f3964;
	fma.rn.f32 	%f3968, %f3966, %f3966, %f3445;
	mul.f32 	%f3969, %f3961, %f493;
	cvt.rni.f32.f32 	%f3970, %f3969;
	neg.f32 	%f3971, %f493;
	fma.rn.f32 	%f3972, %f3970, %f3965, %f3971;
	fma.rn.f32 	%f3973, %f3972, %f3972, %f3968;
	mul.f32 	%f3974, %f3961, %f495;
	cvt.rni.f32.f32 	%f3975, %f3974;
	neg.f32 	%f3976, %f495;
	fma.rn.f32 	%f3977, %f3975, %f3965, %f3976;
	fma.rn.f32 	%f3978, %f3977, %f3977, %f3973;
	mul.f32 	%f3979, %f3961, %f497;
	cvt.rni.f32.f32 	%f3980, %f3979;
	neg.f32 	%f3981, %f497;
	fma.rn.f32 	%f3982, %f3980, %f3965, %f3981;
	fma.rn.f32 	%f3983, %f3982, %f3982, %f3978;
	mul.f32 	%f3984, %f3961, %f499;
	cvt.rni.f32.f32 	%f3985, %f3984;
	neg.f32 	%f3986, %f499;
	fma.rn.f32 	%f3987, %f3985, %f3965, %f3986;
	fma.rn.f32 	%f3988, %f3987, %f3987, %f3983;
	mul.f32 	%f3989, %f3961, %f501;
	cvt.rni.f32.f32 	%f3990, %f3989;
	neg.f32 	%f3991, %f501;
	fma.rn.f32 	%f3992, %f3990, %f3965, %f3991;
	fma.rn.f32 	%f3993, %f3992, %f3992, %f3988;
	mul.f32 	%f3994, %f3961, %f503;
	cvt.rni.f32.f32 	%f3995, %f3994;
	neg.f32 	%f3996, %f503;
	fma.rn.f32 	%f3997, %f3995, %f3965, %f3996;
	fma.rn.f32 	%f3998, %f3997, %f3997, %f3993;
	mul.f32 	%f3999, %f3961, %f505;
	cvt.rni.f32.f32 	%f4000, %f3999;
	neg.f32 	%f4001, %f505;
	fma.rn.f32 	%f4002, %f4000, %f3965, %f4001;
	fma.rn.f32 	%f4003, %f4002, %f4002, %f3998;
	mul.f32 	%f4004, %f3961, %f507;
	cvt.rni.f32.f32 	%f4005, %f4004;
	neg.f32 	%f4006, %f507;
	fma.rn.f32 	%f4007, %f4005, %f3965, %f4006;
	fma.rn.f32 	%f4008, %f4007, %f4007, %f4003;
	mul.f32 	%f4009, %f3961, %f509;
	cvt.rni.f32.f32 	%f4010, %f4009;
	neg.f32 	%f4011, %f509;
	fma.rn.f32 	%f4012, %f4010, %f3965, %f4011;
	fma.rn.f32 	%f4013, %f4012, %f4012, %f4008;
	mul.f32 	%f4014, %f3961, %f511;
	cvt.rni.f32.f32 	%f4015, %f4014;
	neg.f32 	%f4016, %f511;
	fma.rn.f32 	%f4017, %f4015, %f3965, %f4016;
	fma.rn.f32 	%f4018, %f4017, %f4017, %f4013;
	mul.f32 	%f4019, %f3961, %f513;
	cvt.rni.f32.f32 	%f4020, %f4019;
	neg.f32 	%f4021, %f513;
	fma.rn.f32 	%f4022, %f4020, %f3965, %f4021;
	fma.rn.f32 	%f4023, %f4022, %f4022, %f4018;
	mul.f32 	%f4024, %f3961, %f515;
	cvt.rni.f32.f32 	%f4025, %f4024;
	neg.f32 	%f4026, %f515;
	fma.rn.f32 	%f4027, %f4025, %f3965, %f4026;
	fma.rn.f32 	%f4028, %f4027, %f4027, %f4023;
	mul.f32 	%f4029, %f3961, %f517;
	cvt.rni.f32.f32 	%f4030, %f4029;
	neg.f32 	%f4031, %f517;
	fma.rn.f32 	%f4032, %f4030, %f3965, %f4031;
	fma.rn.f32 	%f4033, %f4032, %f4032, %f4028;
	mul.f32 	%f4034, %f3961, %f519;
	cvt.rni.f32.f32 	%f4035, %f4034;
	neg.f32 	%f4036, %f519;
	fma.rn.f32 	%f4037, %f4035, %f3965, %f4036;
	fma.rn.f32 	%f4038, %f4037, %f4037, %f4033;
	mul.f32 	%f4039, %f3961, %f521;
	cvt.rni.f32.f32 	%f4040, %f4039;
	neg.f32 	%f4041, %f521;
	fma.rn.f32 	%f4042, %f4040, %f3965, %f4041;
	fma.rn.f32 	%f4043, %f4042, %f4042, %f4038;
	mul.f32 	%f4044, %f3961, %f492;
	cvt.rni.f32.f32 	%f4045, %f4044;
	neg.f32 	%f4046, %f492;
	fma.rn.f32 	%f4047, %f4045, %f3965, %f4046;
	fma.rn.f32 	%f4048, %f4047, %f4047, %f4043;
	mul.f32 	%f4049, %f3961, %f494;
	cvt.rni.f32.f32 	%f4050, %f4049;
	neg.f32 	%f4051, %f494;
	fma.rn.f32 	%f4052, %f4050, %f3965, %f4051;
	fma.rn.f32 	%f4053, %f4052, %f4052, %f4048;
	mul.f32 	%f4054, %f3961, %f496;
	cvt.rni.f32.f32 	%f4055, %f4054;
	neg.f32 	%f4056, %f496;
	fma.rn.f32 	%f4057, %f4055, %f3965, %f4056;
	fma.rn.f32 	%f4058, %f4057, %f4057, %f4053;
	mul.f32 	%f4059, %f3961, %f498;
	cvt.rni.f32.f32 	%f4060, %f4059;
	neg.f32 	%f4061, %f498;
	fma.rn.f32 	%f4062, %f4060, %f3965, %f4061;
	fma.rn.f32 	%f4063, %f4062, %f4062, %f4058;
	mul.f32 	%f4064, %f3961, %f500;
	cvt.rni.f32.f32 	%f4065, %f4064;
	neg.f32 	%f4066, %f500;
	fma.rn.f32 	%f4067, %f4065, %f3965, %f4066;
	fma.rn.f32 	%f4068, %f4067, %f4067, %f4063;
	mul.f32 	%f4069, %f3961, %f502;
	cvt.rni.f32.f32 	%f4070, %f4069;
	neg.f32 	%f4071, %f502;
	fma.rn.f32 	%f4072, %f4070, %f3965, %f4071;
	fma.rn.f32 	%f4073, %f4072, %f4072, %f4068;
	mul.f32 	%f4074, %f3961, %f504;
	cvt.rni.f32.f32 	%f4075, %f4074;
	neg.f32 	%f4076, %f504;
	fma.rn.f32 	%f4077, %f4075, %f3965, %f4076;
	fma.rn.f32 	%f4078, %f4077, %f4077, %f4073;
	mul.f32 	%f4079, %f3961, %f506;
	cvt.rni.f32.f32 	%f4080, %f4079;
	neg.f32 	%f4081, %f506;
	fma.rn.f32 	%f4082, %f4080, %f3965, %f4081;
	fma.rn.f32 	%f4083, %f4082, %f4082, %f4078;
	mul.f32 	%f4084, %f3961, %f508;
	cvt.rni.f32.f32 	%f4085, %f4084;
	neg.f32 	%f4086, %f508;
	fma.rn.f32 	%f4087, %f4085, %f3965, %f4086;
	fma.rn.f32 	%f4088, %f4087, %f4087, %f4083;
	mul.f32 	%f4089, %f3961, %f510;
	cvt.rni.f32.f32 	%f4090, %f4089;
	neg.f32 	%f4091, %f510;
	fma.rn.f32 	%f4092, %f4090, %f3965, %f4091;
	fma.rn.f32 	%f4093, %f4092, %f4092, %f4088;
	mul.f32 	%f4094, %f3961, %f512;
	cvt.rni.f32.f32 	%f4095, %f4094;
	neg.f32 	%f4096, %f512;
	fma.rn.f32 	%f4097, %f4095, %f3965, %f4096;
	fma.rn.f32 	%f4098, %f4097, %f4097, %f4093;
	mul.f32 	%f4099, %f3961, %f514;
	cvt.rni.f32.f32 	%f4100, %f4099;
	neg.f32 	%f4101, %f514;
	fma.rn.f32 	%f4102, %f4100, %f3965, %f4101;
	fma.rn.f32 	%f4103, %f4102, %f4102, %f4098;
	mul.f32 	%f4104, %f3961, %f516;
	cvt.rni.f32.f32 	%f4105, %f4104;
	neg.f32 	%f4106, %f516;
	fma.rn.f32 	%f4107, %f4105, %f3965, %f4106;
	fma.rn.f32 	%f4108, %f4107, %f4107, %f4103;
	mul.f32 	%f4109, %f3961, %f518;
	cvt.rni.f32.f32 	%f4110, %f4109;
	neg.f32 	%f4111, %f518;
	fma.rn.f32 	%f4112, %f4110, %f3965, %f4111;
	fma.rn.f32 	%f4113, %f4112, %f4112, %f4108;
	mul.f32 	%f4114, %f3961, %f520;
	cvt.rni.f32.f32 	%f4115, %f4114;
	neg.f32 	%f4116, %f520;
	fma.rn.f32 	%f4117, %f4115, %f3965, %f4116;
	fma.rn.f32 	%f4118, %f4117, %f4117, %f4113;
	mul.f32 	%f4119, %f3961, %f522;
	cvt.rni.f32.f32 	%f4120, %f4119;
	neg.f32 	%f4121, %f522;
	fma.rn.f32 	%f4122, %f4120, %f3965, %f4121;
	fma.rn.f32 	%f4123, %f4122, %f4122, %f4118;
	mov.b32 	%r613, %f4123;
	mov.u32 	%r614, 31;
	mov.u32 	%r615, 2;
	mov.u32 	%r616, -1;
	shfl.sync.bfly.b32 	%r617|%p172, %r613, %r615, %r614, %r616;
	mov.b32 	%f4124, %r617;
	add.f32 	%f4125, %f4123, %f4124;
	mov.b32 	%r618, %f4125;
	mov.u32 	%r619, 1;
	shfl.sync.bfly.b32 	%r620|%p173, %r618, %r619, %r614, %r616;
	mov.b32 	%f4126, %r620;
	add.f32 	%f4127, %f4125, %f4126;
	min.f32 	%f4128, %f4127, 0f7F7FC99E;
	mul.f32 	%f4129, %f4934, 0f42FD199A;
	mul.f32 	%f4130, %f4129, %f491;
	cvt.rni.f32.f32 	%f4131, %f4130;
	div.rn.f32 	%f4132, %f523, 0f42FD199A;
	fma.rn.f32 	%f4133, %f4131, %f4132, %f3964;
	fma.rn.f32 	%f4134, %f4133, %f4133, %f3445;
	mul.f32 	%f4135, %f4129, %f493;
	cvt.rni.f32.f32 	%f4136, %f4135;
	fma.rn.f32 	%f4137, %f4136, %f4132, %f3971;
	fma.rn.f32 	%f4138, %f4137, %f4137, %f4134;
	mul.f32 	%f4139, %f4129, %f495;
	cvt.rni.f32.f32 	%f4140, %f4139;
	fma.rn.f32 	%f4141, %f4140, %f4132, %f3976;
	fma.rn.f32 	%f4142, %f4141, %f4141, %f4138;
	mul.f32 	%f4143, %f4129, %f497;
	cvt.rni.f32.f32 	%f4144, %f4143;
	fma.rn.f32 	%f4145, %f4144, %f4132, %f3981;
	fma.rn.f32 	%f4146, %f4145, %f4145, %f4142;
	mul.f32 	%f4147, %f4129, %f499;
	cvt.rni.f32.f32 	%f4148, %f4147;
	fma.rn.f32 	%f4149, %f4148, %f4132, %f3986;
	fma.rn.f32 	%f4150, %f4149, %f4149, %f4146;
	mul.f32 	%f4151, %f4129, %f501;
	cvt.rni.f32.f32 	%f4152, %f4151;
	fma.rn.f32 	%f4153, %f4152, %f4132, %f3991;
	fma.rn.f32 	%f4154, %f4153, %f4153, %f4150;
	mul.f32 	%f4155, %f4129, %f503;
	cvt.rni.f32.f32 	%f4156, %f4155;
	fma.rn.f32 	%f4157, %f4156, %f4132, %f3996;
	fma.rn.f32 	%f4158, %f4157, %f4157, %f4154;
	mul.f32 	%f4159, %f4129, %f505;
	cvt.rni.f32.f32 	%f4160, %f4159;
	fma.rn.f32 	%f4161, %f4160, %f4132, %f4001;
	fma.rn.f32 	%f4162, %f4161, %f4161, %f4158;
	mul.f32 	%f4163, %f4129, %f507;
	cvt.rni.f32.f32 	%f4164, %f4163;
	fma.rn.f32 	%f4165, %f4164, %f4132, %f4006;
	fma.rn.f32 	%f4166, %f4165, %f4165, %f4162;
	mul.f32 	%f4167, %f4129, %f509;
	cvt.rni.f32.f32 	%f4168, %f4167;
	fma.rn.f32 	%f4169, %f4168, %f4132, %f4011;
	fma.rn.f32 	%f4170, %f4169, %f4169, %f4166;
	mul.f32 	%f4171, %f4129, %f511;
	cvt.rni.f32.f32 	%f4172, %f4171;
	fma.rn.f32 	%f4173, %f4172, %f4132, %f4016;
	fma.rn.f32 	%f4174, %f4173, %f4173, %f4170;
	mul.f32 	%f4175, %f4129, %f513;
	cvt.rni.f32.f32 	%f4176, %f4175;
	fma.rn.f32 	%f4177, %f4176, %f4132, %f4021;
	fma.rn.f32 	%f4178, %f4177, %f4177, %f4174;
	mul.f32 	%f4179, %f4129, %f515;
	cvt.rni.f32.f32 	%f4180, %f4179;
	fma.rn.f32 	%f4181, %f4180, %f4132, %f4026;
	fma.rn.f32 	%f4182, %f4181, %f4181, %f4178;
	mul.f32 	%f4183, %f4129, %f517;
	cvt.rni.f32.f32 	%f4184, %f4183;
	fma.rn.f32 	%f4185, %f4184, %f4132, %f4031;
	fma.rn.f32 	%f4186, %f4185, %f4185, %f4182;
	mul.f32 	%f4187, %f4129, %f519;
	cvt.rni.f32.f32 	%f4188, %f4187;
	fma.rn.f32 	%f4189, %f4188, %f4132, %f4036;
	fma.rn.f32 	%f4190, %f4189, %f4189, %f4186;
	mul.f32 	%f4191, %f4129, %f521;
	cvt.rni.f32.f32 	%f4192, %f4191;
	fma.rn.f32 	%f4193, %f4192, %f4132, %f4041;
	fma.rn.f32 	%f4194, %f4193, %f4193, %f4190;
	mul.f32 	%f4195, %f4129, %f492;
	cvt.rni.f32.f32 	%f4196, %f4195;
	fma.rn.f32 	%f4197, %f4196, %f4132, %f4046;
	fma.rn.f32 	%f4198, %f4197, %f4197, %f4194;
	mul.f32 	%f4199, %f4129, %f494;
	cvt.rni.f32.f32 	%f4200, %f4199;
	fma.rn.f32 	%f4201, %f4200, %f4132, %f4051;
	fma.rn.f32 	%f4202, %f4201, %f4201, %f4198;
	mul.f32 	%f4203, %f4129, %f496;
	cvt.rni.f32.f32 	%f4204, %f4203;
	fma.rn.f32 	%f4205, %f4204, %f4132, %f4056;
	fma.rn.f32 	%f4206, %f4205, %f4205, %f4202;
	mul.f32 	%f4207, %f4129, %f498;
	cvt.rni.f32.f32 	%f4208, %f4207;
	fma.rn.f32 	%f4209, %f4208, %f4132, %f4061;
	fma.rn.f32 	%f4210, %f4209, %f4209, %f4206;
	mul.f32 	%f4211, %f4129, %f500;
	cvt.rni.f32.f32 	%f4212, %f4211;
	fma.rn.f32 	%f4213, %f4212, %f4132, %f4066;
	fma.rn.f32 	%f4214, %f4213, %f4213, %f4210;
	mul.f32 	%f4215, %f4129, %f502;
	cvt.rni.f32.f32 	%f4216, %f4215;
	fma.rn.f32 	%f4217, %f4216, %f4132, %f4071;
	fma.rn.f32 	%f4218, %f4217, %f4217, %f4214;
	mul.f32 	%f4219, %f4129, %f504;
	cvt.rni.f32.f32 	%f4220, %f4219;
	fma.rn.f32 	%f4221, %f4220, %f4132, %f4076;
	fma.rn.f32 	%f4222, %f4221, %f4221, %f4218;
	mul.f32 	%f4223, %f4129, %f506;
	cvt.rni.f32.f32 	%f4224, %f4223;
	fma.rn.f32 	%f4225, %f4224, %f4132, %f4081;
	fma.rn.f32 	%f4226, %f4225, %f4225, %f4222;
	mul.f32 	%f4227, %f4129, %f508;
	cvt.rni.f32.f32 	%f4228, %f4227;
	fma.rn.f32 	%f4229, %f4228, %f4132, %f4086;
	fma.rn.f32 	%f4230, %f4229, %f4229, %f4226;
	mul.f32 	%f4231, %f4129, %f510;
	cvt.rni.f32.f32 	%f4232, %f4231;
	fma.rn.f32 	%f4233, %f4232, %f4132, %f4091;
	fma.rn.f32 	%f4234, %f4233, %f4233, %f4230;
	mul.f32 	%f4235, %f4129, %f512;
	cvt.rni.f32.f32 	%f4236, %f4235;
	fma.rn.f32 	%f4237, %f4236, %f4132, %f4096;
	fma.rn.f32 	%f4238, %f4237, %f4237, %f4234;
	mul.f32 	%f4239, %f4129, %f514;
	cvt.rni.f32.f32 	%f4240, %f4239;
	fma.rn.f32 	%f4241, %f4240, %f4132, %f4101;
	fma.rn.f32 	%f4242, %f4241, %f4241, %f4238;
	mul.f32 	%f4243, %f4129, %f516;
	cvt.rni.f32.f32 	%f4244, %f4243;
	fma.rn.f32 	%f4245, %f4244, %f4132, %f4106;
	fma.rn.f32 	%f4246, %f4245, %f4245, %f4242;
	mul.f32 	%f4247, %f4129, %f518;
	cvt.rni.f32.f32 	%f4248, %f4247;
	fma.rn.f32 	%f4249, %f4248, %f4132, %f4111;
	fma.rn.f32 	%f4250, %f4249, %f4249, %f4246;
	mul.f32 	%f4251, %f4129, %f520;
	cvt.rni.f32.f32 	%f4252, %f4251;
	fma.rn.f32 	%f4253, %f4252, %f4132, %f4116;
	fma.rn.f32 	%f4254, %f4253, %f4253, %f4250;
	mul.f32 	%f4255, %f4129, %f522;
	cvt.rni.f32.f32 	%f4256, %f4255;
	fma.rn.f32 	%f4257, %f4256, %f4132, %f4121;
	fma.rn.f32 	%f4258, %f4257, %f4257, %f4254;
	mov.b32 	%r621, %f4258;
	shfl.sync.bfly.b32 	%r622|%p174, %r621, %r615, %r614, %r616;
	mov.b32 	%f4259, %r622;
	add.f32 	%f4260, %f4258, %f4259;
	mov.b32 	%r623, %f4260;
	shfl.sync.bfly.b32 	%r624|%p175, %r623, %r619, %r614, %r616;
	mov.b32 	%f4261, %r624;
	add.f32 	%f4262, %f4260, %f4261;
	setp.lt.f32 	%p176, %f4262, %f4128;
	selp.f32 	%f4263, %f4262, %f4128, %p176;
	selp.f32 	%f4264, 0f42FD199A, 0f42FE0000, %p176;
	mul.f32 	%f4265, %f4934, 0f42FC3333;
	mul.f32 	%f4266, %f4265, %f491;
	cvt.rni.f32.f32 	%f4267, %f4266;
	div.rn.f32 	%f4268, %f523, 0f42FC3333;
	fma.rn.f32 	%f4269, %f4267, %f4268, %f3964;
	fma.rn.f32 	%f4270, %f4269, %f4269, %f3445;
	mul.f32 	%f4271, %f4265, %f493;
	cvt.rni.f32.f32 	%f4272, %f4271;
	fma.rn.f32 	%f4273, %f4272, %f4268, %f3971;
	fma.rn.f32 	%f4274, %f4273, %f4273, %f4270;
	mul.f32 	%f4275, %f4265, %f495;
	cvt.rni.f32.f32 	%f4276, %f4275;
	fma.rn.f32 	%f4277, %f4276, %f4268, %f3976;
	fma.rn.f32 	%f4278, %f4277, %f4277, %f4274;
	mul.f32 	%f4279, %f4265, %f497;
	cvt.rni.f32.f32 	%f4280, %f4279;
	fma.rn.f32 	%f4281, %f4280, %f4268, %f3981;
	fma.rn.f32 	%f4282, %f4281, %f4281, %f4278;
	mul.f32 	%f4283, %f4265, %f499;
	cvt.rni.f32.f32 	%f4284, %f4283;
	fma.rn.f32 	%f4285, %f4284, %f4268, %f3986;
	fma.rn.f32 	%f4286, %f4285, %f4285, %f4282;
	mul.f32 	%f4287, %f4265, %f501;
	cvt.rni.f32.f32 	%f4288, %f4287;
	fma.rn.f32 	%f4289, %f4288, %f4268, %f3991;
	fma.rn.f32 	%f4290, %f4289, %f4289, %f4286;
	mul.f32 	%f4291, %f4265, %f503;
	cvt.rni.f32.f32 	%f4292, %f4291;
	fma.rn.f32 	%f4293, %f4292, %f4268, %f3996;
	fma.rn.f32 	%f4294, %f4293, %f4293, %f4290;
	mul.f32 	%f4295, %f4265, %f505;
	cvt.rni.f32.f32 	%f4296, %f4295;
	fma.rn.f32 	%f4297, %f4296, %f4268, %f4001;
	fma.rn.f32 	%f4298, %f4297, %f4297, %f4294;
	mul.f32 	%f4299, %f4265, %f507;
	cvt.rni.f32.f32 	%f4300, %f4299;
	fma.rn.f32 	%f4301, %f4300, %f4268, %f4006;
	fma.rn.f32 	%f4302, %f4301, %f4301, %f4298;
	mul.f32 	%f4303, %f4265, %f509;
	cvt.rni.f32.f32 	%f4304, %f4303;
	fma.rn.f32 	%f4305, %f4304, %f4268, %f4011;
	fma.rn.f32 	%f4306, %f4305, %f4305, %f4302;
	mul.f32 	%f4307, %f4265, %f511;
	cvt.rni.f32.f32 	%f4308, %f4307;
	fma.rn.f32 	%f4309, %f4308, %f4268, %f4016;
	fma.rn.f32 	%f4310, %f4309, %f4309, %f4306;
	mul.f32 	%f4311, %f4265, %f513;
	cvt.rni.f32.f32 	%f4312, %f4311;
	fma.rn.f32 	%f4313, %f4312, %f4268, %f4021;
	fma.rn.f32 	%f4314, %f4313, %f4313, %f4310;
	mul.f32 	%f4315, %f4265, %f515;
	cvt.rni.f32.f32 	%f4316, %f4315;
	fma.rn.f32 	%f4317, %f4316, %f4268, %f4026;
	fma.rn.f32 	%f4318, %f4317, %f4317, %f4314;
	mul.f32 	%f4319, %f4265, %f517;
	cvt.rni.f32.f32 	%f4320, %f4319;
	fma.rn.f32 	%f4321, %f4320, %f4268, %f4031;
	fma.rn.f32 	%f4322, %f4321, %f4321, %f4318;
	mul.f32 	%f4323, %f4265, %f519;
	cvt.rni.f32.f32 	%f4324, %f4323;
	fma.rn.f32 	%f4325, %f4324, %f4268, %f4036;
	fma.rn.f32 	%f4326, %f4325, %f4325, %f4322;
	mul.f32 	%f4327, %f4265, %f521;
	cvt.rni.f32.f32 	%f4328, %f4327;
	fma.rn.f32 	%f4329, %f4328, %f4268, %f4041;
	fma.rn.f32 	%f4330, %f4329, %f4329, %f4326;
	mul.f32 	%f4331, %f4265, %f492;
	cvt.rni.f32.f32 	%f4332, %f4331;
	fma.rn.f32 	%f4333, %f4332, %f4268, %f4046;
	fma.rn.f32 	%f4334, %f4333, %f4333, %f4330;
	mul.f32 	%f4335, %f4265, %f494;
	cvt.rni.f32.f32 	%f4336, %f4335;
	fma.rn.f32 	%f4337, %f4336, %f4268, %f4051;
	fma.rn.f32 	%f4338, %f4337, %f4337, %f4334;
	mul.f32 	%f4339, %f4265, %f496;
	cvt.rni.f32.f32 	%f4340, %f4339;
	fma.rn.f32 	%f4341, %f4340, %f4268, %f4056;
	fma.rn.f32 	%f4342, %f4341, %f4341, %f4338;
	mul.f32 	%f4343, %f4265, %f498;
	cvt.rni.f32.f32 	%f4344, %f4343;
	fma.rn.f32 	%f4345, %f4344, %f4268, %f4061;
	fma.rn.f32 	%f4346, %f4345, %f4345, %f4342;
	mul.f32 	%f4347, %f4265, %f500;
	cvt.rni.f32.f32 	%f4348, %f4347;
	fma.rn.f32 	%f4349, %f4348, %f4268, %f4066;
	fma.rn.f32 	%f4350, %f4349, %f4349, %f4346;
	mul.f32 	%f4351, %f4265, %f502;
	cvt.rni.f32.f32 	%f4352, %f4351;
	fma.rn.f32 	%f4353, %f4352, %f4268, %f4071;
	fma.rn.f32 	%f4354, %f4353, %f4353, %f4350;
	mul.f32 	%f4355, %f4265, %f504;
	cvt.rni.f32.f32 	%f4356, %f4355;
	fma.rn.f32 	%f4357, %f4356, %f4268, %f4076;
	fma.rn.f32 	%f4358, %f4357, %f4357, %f4354;
	mul.f32 	%f4359, %f4265, %f506;
	cvt.rni.f32.f32 	%f4360, %f4359;
	fma.rn.f32 	%f4361, %f4360, %f4268, %f4081;
	fma.rn.f32 	%f4362, %f4361, %f4361, %f4358;
	mul.f32 	%f4363, %f4265, %f508;
	cvt.rni.f32.f32 	%f4364, %f4363;
	fma.rn.f32 	%f4365, %f4364, %f4268, %f4086;
	fma.rn.f32 	%f4366, %f4365, %f4365, %f4362;
	mul.f32 	%f4367, %f4265, %f510;
	cvt.rni.f32.f32 	%f4368, %f4367;
	fma.rn.f32 	%f4369, %f4368, %f4268, %f4091;
	fma.rn.f32 	%f4370, %f4369, %f4369, %f4366;
	mul.f32 	%f4371, %f4265, %f512;
	cvt.rni.f32.f32 	%f4372, %f4371;
	fma.rn.f32 	%f4373, %f4372, %f4268, %f4096;
	fma.rn.f32 	%f4374, %f4373, %f4373, %f4370;
	mul.f32 	%f4375, %f4265, %f514;
	cvt.rni.f32.f32 	%f4376, %f4375;
	fma.rn.f32 	%f4377, %f4376, %f4268, %f4101;
	fma.rn.f32 	%f4378, %f4377, %f4377, %f4374;
	mul.f32 	%f4379, %f4265, %f516;
	cvt.rni.f32.f32 	%f4380, %f4379;
	fma.rn.f32 	%f4381, %f4380, %f4268, %f4106;
	fma.rn.f32 	%f4382, %f4381, %f4381, %f4378;
	mul.f32 	%f4383, %f4265, %f518;
	cvt.rni.f32.f32 	%f4384, %f4383;
	fma.rn.f32 	%f4385, %f4384, %f4268, %f4111;
	fma.rn.f32 	%f4386, %f4385, %f4385, %f4382;
	mul.f32 	%f4387, %f4265, %f520;
	cvt.rni.f32.f32 	%f4388, %f4387;
	fma.rn.f32 	%f4389, %f4388, %f4268, %f4116;
	fma.rn.f32 	%f4390, %f4389, %f4389, %f4386;
	mul.f32 	%f4391, %f4265, %f522;
	cvt.rni.f32.f32 	%f4392, %f4391;
	fma.rn.f32 	%f4393, %f4392, %f4268, %f4121;
	fma.rn.f32 	%f4394, %f4393, %f4393, %f4390;
	mov.b32 	%r625, %f4394;
	shfl.sync.bfly.b32 	%r626|%p177, %r625, %r615, %r614, %r616;
	mov.b32 	%f4395, %r626;
	add.f32 	%f4396, %f4394, %f4395;
	mov.b32 	%r627, %f4396;
	shfl.sync.bfly.b32 	%r628|%p178, %r627, %r619, %r614, %r616;
	mov.b32 	%f4397, %r628;
	add.f32 	%f4398, %f4396, %f4397;
	setp.lt.f32 	%p179, %f4398, %f4263;
	selp.f32 	%f4399, %f4398, %f4263, %p179;
	selp.f32 	%f4400, 0f42FC3333, %f4264, %p179;
	mul.f32 	%f4401, %f4934, 0f42FB4CCD;
	mul.f32 	%f4402, %f4401, %f491;
	cvt.rni.f32.f32 	%f4403, %f4402;
	div.rn.f32 	%f4404, %f523, 0f42FB4CCD;
	fma.rn.f32 	%f4405, %f4403, %f4404, %f3964;
	fma.rn.f32 	%f4406, %f4405, %f4405, %f3445;
	mul.f32 	%f4407, %f4401, %f493;
	cvt.rni.f32.f32 	%f4408, %f4407;
	fma.rn.f32 	%f4409, %f4408, %f4404, %f3971;
	fma.rn.f32 	%f4410, %f4409, %f4409, %f4406;
	mul.f32 	%f4411, %f4401, %f495;
	cvt.rni.f32.f32 	%f4412, %f4411;
	fma.rn.f32 	%f4413, %f4412, %f4404, %f3976;
	fma.rn.f32 	%f4414, %f4413, %f4413, %f4410;
	mul.f32 	%f4415, %f4401, %f497;
	cvt.rni.f32.f32 	%f4416, %f4415;
	fma.rn.f32 	%f4417, %f4416, %f4404, %f3981;
	fma.rn.f32 	%f4418, %f4417, %f4417, %f4414;
	mul.f32 	%f4419, %f4401, %f499;
	cvt.rni.f32.f32 	%f4420, %f4419;
	fma.rn.f32 	%f4421, %f4420, %f4404, %f3986;
	fma.rn.f32 	%f4422, %f4421, %f4421, %f4418;
	mul.f32 	%f4423, %f4401, %f501;
	cvt.rni.f32.f32 	%f4424, %f4423;
	fma.rn.f32 	%f4425, %f4424, %f4404, %f3991;
	fma.rn.f32 	%f4426, %f4425, %f4425, %f4422;
	mul.f32 	%f4427, %f4401, %f503;
	cvt.rni.f32.f32 	%f4428, %f4427;
	fma.rn.f32 	%f4429, %f4428, %f4404, %f3996;
	fma.rn.f32 	%f4430, %f4429, %f4429, %f4426;
	mul.f32 	%f4431, %f4401, %f505;
	cvt.rni.f32.f32 	%f4432, %f4431;
	fma.rn.f32 	%f4433, %f4432, %f4404, %f4001;
	fma.rn.f32 	%f4434, %f4433, %f4433, %f4430;
	mul.f32 	%f4435, %f4401, %f507;
	cvt.rni.f32.f32 	%f4436, %f4435;
	fma.rn.f32 	%f4437, %f4436, %f4404, %f4006;
	fma.rn.f32 	%f4438, %f4437, %f4437, %f4434;
	mul.f32 	%f4439, %f4401, %f509;
	cvt.rni.f32.f32 	%f4440, %f4439;
	fma.rn.f32 	%f4441, %f4440, %f4404, %f4011;
	fma.rn.f32 	%f4442, %f4441, %f4441, %f4438;
	mul.f32 	%f4443, %f4401, %f511;
	cvt.rni.f32.f32 	%f4444, %f4443;
	fma.rn.f32 	%f4445, %f4444, %f4404, %f4016;
	fma.rn.f32 	%f4446, %f4445, %f4445, %f4442;
	mul.f32 	%f4447, %f4401, %f513;
	cvt.rni.f32.f32 	%f4448, %f4447;
	fma.rn.f32 	%f4449, %f4448, %f4404, %f4021;
	fma.rn.f32 	%f4450, %f4449, %f4449, %f4446;
	mul.f32 	%f4451, %f4401, %f515;
	cvt.rni.f32.f32 	%f4452, %f4451;
	fma.rn.f32 	%f4453, %f4452, %f4404, %f4026;
	fma.rn.f32 	%f4454, %f4453, %f4453, %f4450;
	mul.f32 	%f4455, %f4401, %f517;
	cvt.rni.f32.f32 	%f4456, %f4455;
	fma.rn.f32 	%f4457, %f4456, %f4404, %f4031;
	fma.rn.f32 	%f4458, %f4457, %f4457, %f4454;
	mul.f32 	%f4459, %f4401, %f519;
	cvt.rni.f32.f32 	%f4460, %f4459;
	fma.rn.f32 	%f4461, %f4460, %f4404, %f4036;
	fma.rn.f32 	%f4462, %f4461, %f4461, %f4458;
	mul.f32 	%f4463, %f4401, %f521;
	cvt.rni.f32.f32 	%f4464, %f4463;
	fma.rn.f32 	%f4465, %f4464, %f4404, %f4041;
	fma.rn.f32 	%f4466, %f4465, %f4465, %f4462;
	mul.f32 	%f4467, %f4401, %f492;
	cvt.rni.f32.f32 	%f4468, %f4467;
	fma.rn.f32 	%f4469, %f4468, %f4404, %f4046;
	fma.rn.f32 	%f4470, %f4469, %f4469, %f4466;
	mul.f32 	%f4471, %f4401, %f494;
	cvt.rni.f32.f32 	%f4472, %f4471;
	fma.rn.f32 	%f4473, %f4472, %f4404, %f4051;
	fma.rn.f32 	%f4474, %f4473, %f4473, %f4470;
	mul.f32 	%f4475, %f4401, %f496;
	cvt.rni.f32.f32 	%f4476, %f4475;
	fma.rn.f32 	%f4477, %f4476, %f4404, %f4056;
	fma.rn.f32 	%f4478, %f4477, %f4477, %f4474;
	mul.f32 	%f4479, %f4401, %f498;
	cvt.rni.f32.f32 	%f4480, %f4479;
	fma.rn.f32 	%f4481, %f4480, %f4404, %f4061;
	fma.rn.f32 	%f4482, %f4481, %f4481, %f4478;
	mul.f32 	%f4483, %f4401, %f500;
	cvt.rni.f32.f32 	%f4484, %f4483;
	fma.rn.f32 	%f4485, %f4484, %f4404, %f4066;
	fma.rn.f32 	%f4486, %f4485, %f4485, %f4482;
	mul.f32 	%f4487, %f4401, %f502;
	cvt.rni.f32.f32 	%f4488, %f4487;
	fma.rn.f32 	%f4489, %f4488, %f4404, %f4071;
	fma.rn.f32 	%f4490, %f4489, %f4489, %f4486;
	mul.f32 	%f4491, %f4401, %f504;
	cvt.rni.f32.f32 	%f4492, %f4491;
	fma.rn.f32 	%f4493, %f4492, %f4404, %f4076;
	fma.rn.f32 	%f4494, %f4493, %f4493, %f4490;
	mul.f32 	%f4495, %f4401, %f506;
	cvt.rni.f32.f32 	%f4496, %f4495;
	fma.rn.f32 	%f4497, %f4496, %f4404, %f4081;
	fma.rn.f32 	%f4498, %f4497, %f4497, %f4494;
	mul.f32 	%f4499, %f4401, %f508;
	cvt.rni.f32.f32 	%f4500, %f4499;
	fma.rn.f32 	%f4501, %f4500, %f4404, %f4086;
	fma.rn.f32 	%f4502, %f4501, %f4501, %f4498;
	mul.f32 	%f4503, %f4401, %f510;
	cvt.rni.f32.f32 	%f4504, %f4503;
	fma.rn.f32 	%f4505, %f4504, %f4404, %f4091;
	fma.rn.f32 	%f4506, %f4505, %f4505, %f4502;
	mul.f32 	%f4507, %f4401, %f512;
	cvt.rni.f32.f32 	%f4508, %f4507;
	fma.rn.f32 	%f4509, %f4508, %f4404, %f4096;
	fma.rn.f32 	%f4510, %f4509, %f4509, %f4506;
	mul.f32 	%f4511, %f4401, %f514;
	cvt.rni.f32.f32 	%f4512, %f4511;
	fma.rn.f32 	%f4513, %f4512, %f4404, %f4101;
	fma.rn.f32 	%f4514, %f4513, %f4513, %f4510;
	mul.f32 	%f4515, %f4401, %f516;
	cvt.rni.f32.f32 	%f4516, %f4515;
	fma.rn.f32 	%f4517, %f4516, %f4404, %f4106;
	fma.rn.f32 	%f4518, %f4517, %f4517, %f4514;
	mul.f32 	%f4519, %f4401, %f518;
	cvt.rni.f32.f32 	%f4520, %f4519;
	fma.rn.f32 	%f4521, %f4520, %f4404, %f4111;
	fma.rn.f32 	%f4522, %f4521, %f4521, %f4518;
	mul.f32 	%f4523, %f4401, %f520;
	cvt.rni.f32.f32 	%f4524, %f4523;
	fma.rn.f32 	%f4525, %f4524, %f4404, %f4116;
	fma.rn.f32 	%f4526, %f4525, %f4525, %f4522;
	mul.f32 	%f4527, %f4401, %f522;
	cvt.rni.f32.f32 	%f4528, %f4527;
	fma.rn.f32 	%f4529, %f4528, %f4404, %f4121;
	fma.rn.f32 	%f4530, %f4529, %f4529, %f4526;
	mov.b32 	%r629, %f4530;
	shfl.sync.bfly.b32 	%r630|%p180, %r629, %r615, %r614, %r616;
	mov.b32 	%f4531, %r630;
	add.f32 	%f4532, %f4530, %f4531;
	mov.b32 	%r631, %f4532;
	shfl.sync.bfly.b32 	%r632|%p181, %r631, %r619, %r614, %r616;
	mov.b32 	%f4533, %r632;
	add.f32 	%f4534, %f4532, %f4533;
	setp.lt.f32 	%p182, %f4534, %f4399;
	selp.f32 	%f4535, %f4534, %f4399, %p182;
	selp.f32 	%f4536, 0f42FB4CCD, %f4400, %p182;
	mul.f32 	%f4537, %f4934, 0f42FA6666;
	mul.f32 	%f4538, %f4537, %f491;
	cvt.rni.f32.f32 	%f4539, %f4538;
	div.rn.f32 	%f4540, %f523, 0f42FA6666;
	fma.rn.f32 	%f4541, %f4539, %f4540, %f3964;
	fma.rn.f32 	%f4542, %f4541, %f4541, %f3445;
	mul.f32 	%f4543, %f4537, %f493;
	cvt.rni.f32.f32 	%f4544, %f4543;
	fma.rn.f32 	%f4545, %f4544, %f4540, %f3971;
	fma.rn.f32 	%f4546, %f4545, %f4545, %f4542;
	mul.f32 	%f4547, %f4537, %f495;
	cvt.rni.f32.f32 	%f4548, %f4547;
	fma.rn.f32 	%f4549, %f4548, %f4540, %f3976;
	fma.rn.f32 	%f4550, %f4549, %f4549, %f4546;
	mul.f32 	%f4551, %f4537, %f497;
	cvt.rni.f32.f32 	%f4552, %f4551;
	fma.rn.f32 	%f4553, %f4552, %f4540, %f3981;
	fma.rn.f32 	%f4554, %f4553, %f4553, %f4550;
	mul.f32 	%f4555, %f4537, %f499;
	cvt.rni.f32.f32 	%f4556, %f4555;
	fma.rn.f32 	%f4557, %f4556, %f4540, %f3986;
	fma.rn.f32 	%f4558, %f4557, %f4557, %f4554;
	mul.f32 	%f4559, %f4537, %f501;
	cvt.rni.f32.f32 	%f4560, %f4559;
	fma.rn.f32 	%f4561, %f4560, %f4540, %f3991;
	fma.rn.f32 	%f4562, %f4561, %f4561, %f4558;
	mul.f32 	%f4563, %f4537, %f503;
	cvt.rni.f32.f32 	%f4564, %f4563;
	fma.rn.f32 	%f4565, %f4564, %f4540, %f3996;
	fma.rn.f32 	%f4566, %f4565, %f4565, %f4562;
	mul.f32 	%f4567, %f4537, %f505;
	cvt.rni.f32.f32 	%f4568, %f4567;
	fma.rn.f32 	%f4569, %f4568, %f4540, %f4001;
	fma.rn.f32 	%f4570, %f4569, %f4569, %f4566;
	mul.f32 	%f4571, %f4537, %f507;
	cvt.rni.f32.f32 	%f4572, %f4571;
	fma.rn.f32 	%f4573, %f4572, %f4540, %f4006;
	fma.rn.f32 	%f4574, %f4573, %f4573, %f4570;
	mul.f32 	%f4575, %f4537, %f509;
	cvt.rni.f32.f32 	%f4576, %f4575;
	fma.rn.f32 	%f4577, %f4576, %f4540, %f4011;
	fma.rn.f32 	%f4578, %f4577, %f4577, %f4574;
	mul.f32 	%f4579, %f4537, %f511;
	cvt.rni.f32.f32 	%f4580, %f4579;
	fma.rn.f32 	%f4581, %f4580, %f4540, %f4016;
	fma.rn.f32 	%f4582, %f4581, %f4581, %f4578;
	mul.f32 	%f4583, %f4537, %f513;
	cvt.rni.f32.f32 	%f4584, %f4583;
	fma.rn.f32 	%f4585, %f4584, %f4540, %f4021;
	fma.rn.f32 	%f4586, %f4585, %f4585, %f4582;
	mul.f32 	%f4587, %f4537, %f515;
	cvt.rni.f32.f32 	%f4588, %f4587;
	fma.rn.f32 	%f4589, %f4588, %f4540, %f4026;
	fma.rn.f32 	%f4590, %f4589, %f4589, %f4586;
	mul.f32 	%f4591, %f4537, %f517;
	cvt.rni.f32.f32 	%f4592, %f4591;
	fma.rn.f32 	%f4593, %f4592, %f4540, %f4031;
	fma.rn.f32 	%f4594, %f4593, %f4593, %f4590;
	mul.f32 	%f4595, %f4537, %f519;
	cvt.rni.f32.f32 	%f4596, %f4595;
	fma.rn.f32 	%f4597, %f4596, %f4540, %f4036;
	fma.rn.f32 	%f4598, %f4597, %f4597, %f4594;
	mul.f32 	%f4599, %f4537, %f521;
	cvt.rni.f32.f32 	%f4600, %f4599;
	fma.rn.f32 	%f4601, %f4600, %f4540, %f4041;
	fma.rn.f32 	%f4602, %f4601, %f4601, %f4598;
	mul.f32 	%f4603, %f4537, %f492;
	cvt.rni.f32.f32 	%f4604, %f4603;
	fma.rn.f32 	%f4605, %f4604, %f4540, %f4046;
	fma.rn.f32 	%f4606, %f4605, %f4605, %f4602;
	mul.f32 	%f4607, %f4537, %f494;
	cvt.rni.f32.f32 	%f4608, %f4607;
	fma.rn.f32 	%f4609, %f4608, %f4540, %f4051;
	fma.rn.f32 	%f4610, %f4609, %f4609, %f4606;
	mul.f32 	%f4611, %f4537, %f496;
	cvt.rni.f32.f32 	%f4612, %f4611;
	fma.rn.f32 	%f4613, %f4612, %f4540, %f4056;
	fma.rn.f32 	%f4614, %f4613, %f4613, %f4610;
	mul.f32 	%f4615, %f4537, %f498;
	cvt.rni.f32.f32 	%f4616, %f4615;
	fma.rn.f32 	%f4617, %f4616, %f4540, %f4061;
	fma.rn.f32 	%f4618, %f4617, %f4617, %f4614;
	mul.f32 	%f4619, %f4537, %f500;
	cvt.rni.f32.f32 	%f4620, %f4619;
	fma.rn.f32 	%f4621, %f4620, %f4540, %f4066;
	fma.rn.f32 	%f4622, %f4621, %f4621, %f4618;
	mul.f32 	%f4623, %f4537, %f502;
	cvt.rni.f32.f32 	%f4624, %f4623;
	fma.rn.f32 	%f4625, %f4624, %f4540, %f4071;
	fma.rn.f32 	%f4626, %f4625, %f4625, %f4622;
	mul.f32 	%f4627, %f4537, %f504;
	cvt.rni.f32.f32 	%f4628, %f4627;
	fma.rn.f32 	%f4629, %f4628, %f4540, %f4076;
	fma.rn.f32 	%f4630, %f4629, %f4629, %f4626;
	mul.f32 	%f4631, %f4537, %f506;
	cvt.rni.f32.f32 	%f4632, %f4631;
	fma.rn.f32 	%f4633, %f4632, %f4540, %f4081;
	fma.rn.f32 	%f4634, %f4633, %f4633, %f4630;
	mul.f32 	%f4635, %f4537, %f508;
	cvt.rni.f32.f32 	%f4636, %f4635;
	fma.rn.f32 	%f4637, %f4636, %f4540, %f4086;
	fma.rn.f32 	%f4638, %f4637, %f4637, %f4634;
	mul.f32 	%f4639, %f4537, %f510;
	cvt.rni.f32.f32 	%f4640, %f4639;
	fma.rn.f32 	%f4641, %f4640, %f4540, %f4091;
	fma.rn.f32 	%f4642, %f4641, %f4641, %f4638;
	mul.f32 	%f4643, %f4537, %f512;
	cvt.rni.f32.f32 	%f4644, %f4643;
	fma.rn.f32 	%f4645, %f4644, %f4540, %f4096;
	fma.rn.f32 	%f4646, %f4645, %f4645, %f4642;
	mul.f32 	%f4647, %f4537, %f514;
	cvt.rni.f32.f32 	%f4648, %f4647;
	fma.rn.f32 	%f4649, %f4648, %f4540, %f4101;
	fma.rn.f32 	%f4650, %f4649, %f4649, %f4646;
	mul.f32 	%f4651, %f4537, %f516;
	cvt.rni.f32.f32 	%f4652, %f4651;
	fma.rn.f32 	%f4653, %f4652, %f4540, %f4106;
	fma.rn.f32 	%f4654, %f4653, %f4653, %f4650;
	mul.f32 	%f4655, %f4537, %f518;
	cvt.rni.f32.f32 	%f4656, %f4655;
	fma.rn.f32 	%f4657, %f4656, %f4540, %f4111;
	fma.rn.f32 	%f4658, %f4657, %f4657, %f4654;
	mul.f32 	%f4659, %f4537, %f520;
	cvt.rni.f32.f32 	%f4660, %f4659;
	fma.rn.f32 	%f4661, %f4660, %f4540, %f4116;
	fma.rn.f32 	%f4662, %f4661, %f4661, %f4658;
	mul.f32 	%f4663, %f4537, %f522;
	cvt.rni.f32.f32 	%f4664, %f4663;
	fma.rn.f32 	%f4665, %f4664, %f4540, %f4121;
	fma.rn.f32 	%f4666, %f4665, %f4665, %f4662;
	mov.b32 	%r633, %f4666;
	shfl.sync.bfly.b32 	%r634|%p183, %r633, %r615, %r614, %r616;
	mov.b32 	%f4667, %r634;
	add.f32 	%f4668, %f4666, %f4667;
	mov.b32 	%r635, %f4668;
	shfl.sync.bfly.b32 	%r636|%p184, %r635, %r619, %r614, %r616;
	mov.b32 	%f4669, %r636;
	add.f32 	%f4670, %f4668, %f4669;
	setp.lt.f32 	%p185, %f4670, %f4535;
	selp.f32 	%f526, 0f42FA6666, %f4536, %p185;
	mul.f32 	%f4671, %f4934, %f526;
	shl.b32 	%r637, %r21, 7;
	cvt.s64.s32 	%rd125, %r637;
	mul.f32 	%f4672, %f4671, %f491;
	cvt.rni.s32.f32 	%r638, %f4672;
	and.b32  	%r639, %r638, 255;
	mul.f32 	%f4673, %f4671, %f493;
	cvt.rni.s32.f32 	%r640, %f4673;
	prmt.b32 	%r641, %r640, %r639, 8452;
	shl.b32 	%r642, %r20, 4;
	xor.b32  	%r643, %r12, %r642;
	cvt.s64.s32 	%rd126, %r643;
	add.s64 	%rd127, %rd126, %rd125;
	add.s64 	%rd128, %rd3, %rd127;
	st.global.u16 	[%rd128], %r641;
	mul.f32 	%f4674, %f4671, %f495;
	cvt.rni.s32.f32 	%r644, %f4674;
	and.b32  	%r645, %r644, 255;
	mul.f32 	%f4675, %f4671, %f497;
	cvt.rni.s32.f32 	%r646, %f4675;
	prmt.b32 	%r647, %r646, %r645, 8452;
	xor.b32  	%r648, %r15, %r642;
	cvt.s64.s32 	%rd129, %r648;
	add.s64 	%rd130, %rd129, %rd125;
	add.s64 	%rd131, %rd3, %rd130;
	st.global.u16 	[%rd131], %r647;
	mul.f32 	%f4676, %f4671, %f499;
	cvt.rni.s32.f32 	%r649, %f4676;
	and.b32  	%r650, %r649, 255;
	mul.f32 	%f4677, %f4671, %f501;
	cvt.rni.s32.f32 	%r651, %f4677;
	prmt.b32 	%r652, %r651, %r650, 8452;
	add.s32 	%r653, %r15, 8;
	xor.b32  	%r654, %r653, %r642;
	cvt.s64.s32 	%rd132, %r654;
	add.s64 	%rd133, %rd132, %rd125;
	add.s64 	%rd134, %rd3, %rd133;
	st.global.u16 	[%rd134], %r652;
	mul.f32 	%f4678, %f4671, %f503;
	cvt.rni.s32.f32 	%r655, %f4678;
	and.b32  	%r656, %r655, 255;
	mul.f32 	%f4679, %f4671, %f505;
	cvt.rni.s32.f32 	%r657, %f4679;
	prmt.b32 	%r658, %r657, %r656, 8452;
	add.s32 	%r659, %r15, 16;
	xor.b32  	%r660, %r659, %r642;
	cvt.s64.s32 	%rd135, %r660;
	add.s64 	%rd136, %rd135, %rd125;
	add.s64 	%rd137, %rd3, %rd136;
	st.global.u16 	[%rd137], %r658;
	mul.f32 	%f4680, %f4671, %f507;
	cvt.rni.s32.f32 	%r661, %f4680;
	and.b32  	%r662, %r661, 255;
	mul.f32 	%f4681, %f4671, %f509;
	cvt.rni.s32.f32 	%r663, %f4681;
	prmt.b32 	%r664, %r663, %r662, 8452;
	add.s32 	%r665, %r15, 24;
	xor.b32  	%r666, %r665, %r642;
	cvt.s64.s32 	%rd138, %r666;
	add.s64 	%rd139, %rd138, %rd125;
	add.s64 	%rd140, %rd3, %rd139;
	st.global.u16 	[%rd140], %r664;
	mul.f32 	%f4682, %f4671, %f511;
	cvt.rni.s32.f32 	%r667, %f4682;
	and.b32  	%r668, %r667, 255;
	mul.f32 	%f4683, %f4671, %f513;
	cvt.rni.s32.f32 	%r669, %f4683;
	prmt.b32 	%r670, %r669, %r668, 8452;
	add.s32 	%r671, %r15, 32;
	xor.b32  	%r672, %r671, %r642;
	cvt.s64.s32 	%rd141, %r672;
	add.s64 	%rd142, %rd141, %rd125;
	add.s64 	%rd143, %rd3, %rd142;
	st.global.u16 	[%rd143], %r670;
	mul.f32 	%f4684, %f4671, %f515;
	cvt.rni.s32.f32 	%r673, %f4684;
	and.b32  	%r674, %r673, 255;
	mul.f32 	%f4685, %f4671, %f517;
	cvt.rni.s32.f32 	%r675, %f4685;
	prmt.b32 	%r676, %r675, %r674, 8452;
	add.s32 	%r677, %r15, 40;
	xor.b32  	%r678, %r677, %r642;
	cvt.s64.s32 	%rd144, %r678;
	add.s64 	%rd145, %rd144, %rd125;
	add.s64 	%rd146, %rd3, %rd145;
	st.global.u16 	[%rd146], %r676;
	mul.f32 	%f4686, %f4671, %f519;
	cvt.rni.s32.f32 	%r679, %f4686;
	and.b32  	%r680, %r679, 255;
	mul.f32 	%f4687, %f4671, %f521;
	cvt.rni.s32.f32 	%r681, %f4687;
	prmt.b32 	%r682, %r681, %r680, 8452;
	add.s32 	%r683, %r15, 48;
	xor.b32  	%r684, %r683, %r642;
	cvt.s64.s32 	%rd147, %r684;
	add.s64 	%rd148, %rd147, %rd125;
	add.s64 	%rd149, %rd3, %rd148;
	st.global.u16 	[%rd149], %r682;
	mul.f32 	%f4688, %f4671, %f492;
	cvt.rni.s32.f32 	%r685, %f4688;
	and.b32  	%r686, %r685, 255;
	mul.f32 	%f4689, %f4671, %f494;
	cvt.rni.s32.f32 	%r687, %f4689;
	prmt.b32 	%r688, %r687, %r686, 8452;
	add.s32 	%r689, %r15, 56;
	xor.b32  	%r690, %r689, %r642;
	cvt.s64.s32 	%rd150, %r690;
	add.s64 	%rd151, %rd150, %rd125;
	add.s64 	%rd152, %rd3, %rd151;
	st.global.u16 	[%rd152], %r688;
	mul.f32 	%f4690, %f4671, %f496;
	cvt.rni.s32.f32 	%r691, %f4690;
	and.b32  	%r692, %r691, 255;
	mul.f32 	%f4691, %f4671, %f498;
	cvt.rni.s32.f32 	%r693, %f4691;
	prmt.b32 	%r694, %r693, %r692, 8452;
	add.s32 	%r695, %r15, 64;
	xor.b32  	%r696, %r695, %r642;
	cvt.s64.s32 	%rd153, %r696;
	add.s64 	%rd154, %rd153, %rd125;
	add.s64 	%rd155, %rd3, %rd154;
	st.global.u16 	[%rd155], %r694;
	mul.f32 	%f4692, %f4671, %f500;
	cvt.rni.s32.f32 	%r697, %f4692;
	and.b32  	%r698, %r697, 255;
	mul.f32 	%f4693, %f4671, %f502;
	cvt.rni.s32.f32 	%r699, %f4693;
	prmt.b32 	%r700, %r699, %r698, 8452;
	add.s32 	%r701, %r15, 72;
	xor.b32  	%r702, %r701, %r642;
	cvt.s64.s32 	%rd156, %r702;
	add.s64 	%rd157, %rd156, %rd125;
	add.s64 	%rd158, %rd3, %rd157;
	st.global.u16 	[%rd158], %r700;
	mul.f32 	%f4694, %f4671, %f504;
	cvt.rni.s32.f32 	%r703, %f4694;
	and.b32  	%r704, %r703, 255;
	mul.f32 	%f4695, %f4671, %f506;
	cvt.rni.s32.f32 	%r705, %f4695;
	prmt.b32 	%r706, %r705, %r704, 8452;
	add.s32 	%r707, %r15, 80;
	xor.b32  	%r708, %r707, %r642;
	cvt.s64.s32 	%rd159, %r708;
	add.s64 	%rd160, %rd159, %rd125;
	add.s64 	%rd161, %rd3, %rd160;
	st.global.u16 	[%rd161], %r706;
	mul.f32 	%f4696, %f4671, %f508;
	cvt.rni.s32.f32 	%r709, %f4696;
	and.b32  	%r710, %r709, 255;
	mul.f32 	%f4697, %f4671, %f510;
	cvt.rni.s32.f32 	%r711, %f4697;
	prmt.b32 	%r712, %r711, %r710, 8452;
	add.s32 	%r713, %r15, 88;
	xor.b32  	%r714, %r713, %r642;
	cvt.s64.s32 	%rd162, %r714;
	add.s64 	%rd163, %rd162, %rd125;
	add.s64 	%rd164, %rd3, %rd163;
	st.global.u16 	[%rd164], %r712;
	mul.f32 	%f4698, %f4671, %f512;
	cvt.rni.s32.f32 	%r715, %f4698;
	and.b32  	%r716, %r715, 255;
	mul.f32 	%f4699, %f4671, %f514;
	cvt.rni.s32.f32 	%r717, %f4699;
	prmt.b32 	%r718, %r717, %r716, 8452;
	add.s32 	%r719, %r15, 96;
	xor.b32  	%r720, %r719, %r642;
	cvt.s64.s32 	%rd165, %r720;
	add.s64 	%rd166, %rd165, %rd125;
	add.s64 	%rd167, %rd3, %rd166;
	st.global.u16 	[%rd167], %r718;
	mul.f32 	%f4700, %f4671, %f516;
	cvt.rni.s32.f32 	%r721, %f4700;
	and.b32  	%r722, %r721, 255;
	mul.f32 	%f4701, %f4671, %f518;
	cvt.rni.s32.f32 	%r723, %f4701;
	prmt.b32 	%r724, %r723, %r722, 8452;
	add.s32 	%r725, %r15, 104;
	xor.b32  	%r726, %r725, %r642;
	cvt.s64.s32 	%rd168, %r726;
	add.s64 	%rd169, %rd168, %rd125;
	add.s64 	%rd170, %rd3, %rd169;
	st.global.u16 	[%rd170], %r724;
	mul.f32 	%f4702, %f4671, %f520;
	cvt.rni.s32.f32 	%r727, %f4702;
	and.b32  	%r728, %r727, 255;
	mul.f32 	%f4703, %f4671, %f522;
	cvt.rni.s32.f32 	%r729, %f4703;
	prmt.b32 	%r730, %r729, %r728, 8452;
	add.s32 	%r731, %r15, 112;
	xor.b32  	%r732, %r731, %r642;
	cvt.s64.s32 	%rd171, %r732;
	add.s64 	%rd172, %rd171, %rd125;
	add.s64 	%rd173, %rd3, %rd172;
	st.global.u16 	[%rd173], %r730;
	setp.ne.s32 	%p186, %r13, 0;
	@%p186 bra 	$L__BB30_34;
	ld.param.u32 	%r759, [_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi_param_8];
	mov.f32 	%f4704, 0f3DB504F3;
	div.rn.f32 	%f4705, %f4704, %f526;
	mul.f32 	%f4706, %f523, %f4705;
	mul.wide.s32 	%rd174, %r759, 1024;
	add.s64 	%rd175, %rd3, %rd174;
	mul.wide.s32 	%rd176, %r21, 4;
	add.s64 	%rd177, %rd175, %rd176;
	st.global.f32 	[%rd177], %f4706;
$L__BB30_34:
	ret;
}
)SM90_PTX";
struct Sm90Functions {
    cudaLibrary_t library{};
    cudaKernel_t fn[5]{};
    bool ready=false;
    Sm90Functions() {
        if(cudaLibraryLoadData(&library,sm90a_ptx,nullptr,nullptr,0,nullptr,nullptr,0)!=cudaSuccess)return;
        const char* name[]={"_Z7pre_tma14CUtensorMap_stS_S_S_PK13__nv_bfloat16S2_P6__halfS4_iiiiPK6float2PaPKfi","_Z12score_streamPKaS0_PKfS2_Pjiiiii","_Z15compact_projectILi16EEvPK13__nv_bfloat16S2_S2_Pfiii","_Z12cached_scoreILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2PjiiiPt","_Z12cached_shortILi256EEvPK6__halfPK13__nv_bfloat16S5_PK6float2Pjiii"};
        for(int i=0;i<5;i++)if(cudaLibraryGetKernel(&fn[i],library,name[i])!=cudaSuccess)return;
        int device=0;
        if(cudaGetDevice(&device)!=cudaSuccess)return;
        if(cudaKernelSetAttributeForDevice(fn[0],cudaFuncAttributeMaxDynamicSharedMemorySize,NSTAGE*24576,device)!=cudaSuccess)return;
        if(cudaKernelSetAttributeForDevice(fn[1],cudaFuncAttributeMaxDynamicSharedMemorySize,(QUERY*8+128)*128,device)!=cudaSuccess)return;
        ready=true;
    }
    void* pointer(int i,void* fallback) const {
        return ready?reinterpret_cast<void*>(fn[i]):fallback;
    }
    template<class... A> void launch(int i,dim3 grid,dim3 threads,size_t memory,A... args) const {
        void* p[]={static_cast<void*>(&args)...};
        cudaLaunchKernel(reinterpret_cast<const void*>(fn[i]),grid,threads,p,memory,nullptr);
    }
};
static Sm90Functions& sm90(){static Sm90Functions api;return api;}

static bool launch_decode_graph(const bf* x,const bf* cache,const bf* wq,const bf* nw,const bf* kw,int* out,int b,int tc,int n,int pitch,float* proj,float* parts,half* q,half* k,unsigned* scores,const float2* tab) {
    static DecodePlan plans[8];static unsigned next=0;
    const void* p[]={x,cache,wq,nw,kw,out,parts,q,tab,scores};
    for(auto &plan:plans) {
        if(plan.b==b && plan.c==tc && plan.exec && !memcmp(plan.p,p,sizeof(p)))
            return cudaGraphLaunch(plan.exec,nullptr)==cudaSuccess;
    }
    auto &plan=plans[next++%8];
    if(plan.exec){cudaGraphExecDestroy(plan.exec);plan.exec=nullptr;}
    cudaGraph_t g{};if(cudaGraphCreate(&g,0)!=cudaSuccess)return false;
    int rows=b*8;
    static float2* qt[2]{};int ti=b==8?0:1;
    if(!qt[ti]){cudaMalloc(&qt[ti],256*sizeof(float2));small_angles<<<1,256>>>(qt[ti],tc);}
    auto a=node(g,nullptr,0,sm90().pointer(2,(void*)compact_project<DSPLIT>),dim3(1024/PN,rows/64,DSPLIT),128,(64+PN)*256,x,wq,wq,parts,rows,1024,tc);
    auto v=b==8?node(g,nullptr,0,(void*)compact_reduce<DSPLIT>,rows,256,0,parts,nw,q,rows,tc,qt[ti]):node(g,nullptr,0,(void*)bronze_long_reduce<DSPLIT>,rows,256,0,parts,nw,q,rows,tc,qt[ti],kw);
    cudaGraphNode_t sr{};
    cudaGraphEdgeData early{};
    early.type=cudaGraphDependencyTypeProgrammatic;early.from_port=cudaGraphKernelNodePortLaunchCompletion;
    cudaGraphAddDependencies(g,&a,&v,&early,1);
    auto folded=k+size_t(b)*pitch;cudaGraphNode_t foldNode{};if(b==32)foldNode=node(g,nullptr,0,(void*)bronze_fold_table,(pitch*32+255)/256,256,0,(const half*)tab,kw,folded,pitch);
    cudaGraphNode_t sel{};
    for(int start=0;start<b;start+=b==8?8:8){
        int count=min(b==8?8:8,b-start);
        if(b==8){
        sr=node(g,nullptr,0,sm90().pointer(4,(void*)cached_short<DCT>),dim3((n+DCT/2-1)/(DCT/2),count),DCT,(DCT/128)*16384,q+size_t(start)*8192,cache+size_t(start)*tc*128,kw,tab,scores+size_t(start)*8*pitch,tc,n,pitch);
        }else{
        sr=node(g,&foldNode,1,sm90().pointer(3,(void*)cached_score<DCT>),dim3((n+DCT/2-1)/(DCT/2),count),DCT,(DCT/128)*16384,q+size_t(start)*8192,cache+size_t(start)*tc*128,kw,(const float2*)folded,scores+size_t(start)*8*pitch,tc,n,pitch,(unsigned short*)k+size_t(start)*pitch);
        }
        cudaGraphAddDependencies(g,&v,&sr,&early,1);
        if(b==8){
            if(FASTSHORT){
            sel=node(g,nullptr,0,(void*)early_select<1024,4>,count*8,1024,0,scores+size_t(start)*8*pitch,out+size_t(start)*8*2176,8,tc,pitch);
            cudaGraphAddDependencies(g,&sr,&sel,&early,1);
            }else sel=node(g,&sr,1,(void*)bronze_vecselect<512,8>,count*8,512,0,(unsigned short*)(scores+size_t(start)*8*pitch),out+size_t(start)*8*2176,8,tc,pitch,0);
        }else{
            auto ms=(unsigned short*)k+size_t(start)*pitch;
            auto retry=(int*)proj+start*8;
            auto sc=(unsigned short*)(scores+size_t(start)*8*pitch);
            auto dst=out+size_t(start)*8*2176;
            sel=node(g,&sr,1,(void*)sparse_max_select<1024,32768>,count*8,1024,0,sc,ms,dst,retry,tc);
            sel=node(g,&sel,1,(void*)recover_max<1024,32>,count*8,1024,0,sc,dst,8,tc,pitch,retry);
        }
    }
    if(!sel || cudaGraphInstantiate(&plan.exec,g,0)!=cudaSuccess){cudaGraphDestroy(g);return false;}
    cudaGraphDestroy(g);memcpy(plan.p,p,sizeof(p));plan.b=b;plan.c=tc;
    return cudaGraphLaunch(plan.exec,nullptr)==cudaSuccess;
}

__global__ void pre_tma(const __grid_constant__ CUtensorMap xm,const __grid_constant__ CUtensorMap am,const __grid_constant__ CUtensorMap wm,const __grid_constant__ CUtensorMap km,const bf* qw,const bf* kw,half* q,half* key,int rows,int tc,int start,int n,const float2* table,signed char* qdata,const float* balance,int tileBase=0) {
 int t=threadIdx.x,count=(rows-start)/64*8,tile=blockIdx.x+tileBase;bool is_key=tile>=count;
 int i0=is_key?(tile-count)*64:start+tile/8*64,j0=is_key?0:(tile%8)*128;
 const CUtensorMap* a_map=is_key?&am:&xm;const CUtensorMap* b_map=is_key?&km:&wm;
 constexpr int stages=NSTAGE,sz=192*64;
 extern __shared__ __align__(1024) bf buf[];
 __shared__ __align__(8) unsigned long long bars[stages];
 if(!t){for(int u=0;u<stages;u++) init_bar(bars+u);asm volatile("fence.proxy.async.shared::cta;":::"memory");}
 __syncthreads();
 float c[64]={};WG_FENCE();
 for(int step=0;step<48+stages-1-PIPE;step++){
  if(step<48 && !t){int u=step%stages;bf* base=buf+u*sz;
   tma_expect(bars+u,sz*2);load_tma(a_map,base,step*64,i0,bars+u);load_tma(b_map,base+64*64,step*64,j0,bars+u);
  }
  if(step>=stages-1-PIPE){
   int current=step-(stages-1-PIPE),u=current%stages;
   wait_bar(bars+u,(current/stages)&1);bf* base=buf+u*sz;
   #pragma unroll
   for(int d=0;d<64;d+=16)group_mma<true>(c,desc(base+d),desc(base+64*64+d));
   WG_COMMIT();
#if PIPE && defined(__CUDA_ARCH_FEAT_SM90_ALL)
   asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
#else
   WG_WAIT();
#endif
   __syncthreads();
  }
 }
 WG_WAIT();
 int row0=i0+t/32*16+(t%32)/4,c0=t%4*2;const bf* weight=is_key?kw:qw;
 #pragma unroll
 for(int sub=0;sub<2;sub++){
  int row=row0+sub*8,pos=is_key?tc+row*4:tc+row;
  float sq=0;
  #pragma unroll
  for(int j=0;j<16;j++){
   #pragma unroll
   for(int d=0;d<2;d++){float v=c[4*j+sub*2+d];if(is_key)v=__bfloat162float(__float2bfloat16_rn(v));c[4*j+sub*2+d]=v;sq+=v*v;}
  }
  sq+=__shfl_xor_sync(0xffffffff,sq,1);sq+=__shfl_xor_sync(0xffffffff,sq,2);float inv=rsqrtf(sq*(1.f/128)+1.e-5f);
  #pragma unroll
  for(int j=0;j<16;j++){int col=c0+j*8;c[4*j+sub*2]*=inv*__bfloat162float(weight[col]);c[4*j+sub*2+1]*=inv*__bfloat162float(weight[col+1]);}
  #pragma unroll
  for(int j=0;j<4;j++){
   #pragma unroll
   for(int d=0;d<2;d++){float a=c[4*j+sub*2+d],b=c[4*(j+4)+sub*2+d];float2 cs=table[pos*32+c0+j*8+d];c[4*j+sub*2+d]=a*cs.x-b*cs.y;c[4*(j+4)+sub*2+d]=b*cs.x+a*cs.y;}
  }
  if(!is_key) {
      float v[16][2];
      #pragma unroll
      for(int j=0;j<16;j++){
        #pragma unroll
        for(int u=0;u<2;u++)v[j][u]=c[4*j+sub*2+u]*balance[c0+j*8+u];
      }
      #pragma unroll
      for(int j=0;j<16;j++){float a=v[j][0],b=v[j][1];v[j][0]=a+b;v[j][1]=a-b;}
      #pragma unroll
      for(int bit=1;bit<=2;bit*=2){
        #pragma unroll
        for(int j=0;j<16;j++){
           #pragma unroll
           for(int u=0;u<2;u++){float here=v[j][u],other=__shfl_xor_sync(~0u,here,bit);v[j][u]=(t&bit)?other-here:here+other;}
        }
      }
      #pragma unroll
      for(int bit=1;bit<16;bit*=2){
        #pragma unroll
        for(int j=0;j<16;j++)if(!(j&bit)){
           #pragma unroll
           for(int u=0;u<2;u++){
               float a=v[j][u],b=v[j|bit][u];v[j][u]=a+b;v[j|bit][u]=a-b;
           }
        }
      }
      int head=j0/128, qr=row*8+head;
      #pragma unroll
      for(int g=0;g<SG;g++){
        float mx=0;
        #pragma unroll
        for(int j=g*(16/SG);j<(g+1)*(16/SG);j++)mx=fmaxf(mx,fmaxf(fabsf(v[j][0]),fabsf(v[j][1])));
        mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
        
    float best_err=3.4e38f, level=127.f,unit=mx?1.f/mx:0.f;
    #pragma unroll
    for(int trial=0;trial<QCHOICE;trial++){
        float top=127.f-trial*.45f;
        float err=0.f, inv=unit*top, scale=mx/top;
        #pragma unroll
 for(int j=0;j<16;j++){
 #pragma unroll
 for(int u=0;u<2;u++){
            float value=v[j][u];
            float delta=fmaf(rintf(value*inv),scale,-value);
            err=fmaf(delta,delta,err);
        }}
        #pragma unroll
        for(int b=2;b;b/=2)err+=__shfl_xor_sync(~0u,err,b);
        if(err<best_err){best_err=err;level=top;}
    }
    float inv=unit*level;
    
        #pragma unroll
        for(int j=g*(16/SG);j<(g+1)*(16/SG);j++){
            unsigned xy=(__float2int_rn(v[j][0]*inv)&255)|((__float2int_rn(v[j][1]*inv)&255)<<8);
            *(unsigned short*)(qdata+qr*128+((c0+j*8)^(head*16)))=(unsigned short)xy;
        }
        if(!(t&3))((float*)(qdata+size_t(rows)*1024))[g*rows*8+qr]=mx*(0.08838834764831844f/level);
      }
  } else if(tc/4+row<n){
     half* dst=key+(tc/4+row)*128;
     #pragma unroll
     for(int j=0;j<16;j++)*(half2*)(dst+c0+j*8)=__floats2half2_rn(c[4*j+sub*2],c[4*j+sub*2+1]);
  }
 }
}
struct FullGraph { const void* ptr[14]{};int tc=-1;cudaGraphExec_t exec{}; };
__global__ void podium_fill(int* out, int tq, int tc) {
    int row=blockIdx.x, pos=tc+row%tq;
    auto dst=(int4*)(out+size_t(row)*2176);
    for(int j=threadIdx.x;j<544;j+=blockDim.x){int n=j*4;dst[j]=make_int4(n<=pos?n:-1,n+1<=pos?n+1:-1,n+2<=pos?n+2:-1,n+3<=pos?n+3:-1);}
}
static bool launch_full_graph(const MatrixMap& xm,const MatrixMap& am,const MatrixMap& wm,const MatrixMap& km,
    const bf* qw,const bf* kw,const bf* cache,half* q,half* key,int rows,int tc,int skip,int n,int pitch,const float2* trig,signed char* iq,float* factors,float* proj,unsigned* scores,int* out){
    static FullGraph plans[8];static unsigned next=0;const void* ptr[]={xm.last,am.last,wm.last,km.last,qw,kw,cache,q,key,trig,iq,proj,scores,out};
    const int stripeC=tc?1024:(896),widthC=tc?2:(4),orderC=tc?4:(2),prioC=tc?0:(2),depC=tc?2:(2),limC=tc?6:(0),varC=tc?-1:(1);
    for(auto &p:plans)if(p.exec && p.tc==tc && !memcmp(p.ptr,ptr,sizeof(ptr)))return cudaGraphLaunch(p.exec,nullptr)==cudaSuccess;
    auto &p=plans[next++%8];if(p.exec){cudaGraphExecDestroy(p.exec);p.exec=nullptr;}
    cudaGraph_t g{};if(cudaGraphCreate(&g,0)!=cudaSuccess)return false;
    auto ik=(signed char*)q;auto ks=(float*)(ik+size_t(pitch)*128);auto qs=(float*)(iq+size_t(rows)*1024);
    auto meanNode=node(g,nullptr,0,(void*)hidden_mean,(rows*3072/32+255)/256,256,0,(const bf*)xm.last,(bf*)proj,rows);
    auto normNode=node(g,nullptr,0,(void*)balance_norms,1,128,0,qw,kw,factors);
    if(!meanNode || !normNode){cudaGraphDestroy(g);return false;}
    int keyTile=(rows-skip)/64*8;
    auto kn=node(g,&meanNode,1,sm90().pointer(0,(void*)pre_tma),rows/256,128,NSTAGE*24576,xm.value,am.value,wm.value,km.value,qw,kw,q,key,rows,tc,skip,n,trig,iq,factors,keyTile);
    int prefix=min(n,tc/4);
    cudaGraphNode_t cacheNode{};
    if(prefix)cacheNode=node(g,&normNode,1,(void*)quant_cache,(prefix+7)/8,256,0,cache,kw,trig,ik,ks,prefix,factors+128);
    cudaGraphNode_t kd[]={kn,normNode};
    auto kq=node(g,kd,2,(void*)quant_vec,(n-prefix+7)/8,256,0,key+size_t(prefix)*128,ik+size_t(prefix)*128,ks+prefix,n-prefix,factors+128);
    int stripe=stripeC,width=widthC;int order=orderC;
    int offset=tc?0:skip;
    if(offset)node(g,nullptr,0,(void*)podium_fill,offset,128,0,out,rows,tc);
    int chunks=(rows-offset+stripe-1)/stripe;cudaGraphNode_t sels[32]{},qnodes[32]{},snodes[32]{};
    int bounds[33]={};bounds[0]=offset;for(int i=1;i<=chunks;i++)bounds[i]=min(rows,offset+i*stripe);
    if(varC && chunks>2)for(int i=1;i<chunks;i++){int curve=64*((varC*i*(chunks-i)+chunks/2)/chunks);bounds[i]=min(rows-64*(chunks-i),bounds[i]+curve);}
    int least=0,greatest=0;cudaDeviceGetStreamPriorityRange(&least,&greatest);
    for(int j=0;j<chunks;j++){
        int ji=order==1?chunks-1-j:order==2?(j%2?j/2:chunks-1-j/2):order==3?(j%2?chunks-1-j/2:j/2):order==4?(j+chunks/2)%chunks:j;
        int row=bounds[ji],last=bounds[ji+1],len=last-row,beg=max(row,skip);cudaGraphNode_t scoreParent{};
        if(last>beg){
            int tile=(beg-skip)/64*8;
            cudaGraphNode_t depsQ[3]={normNode};int nQ=1;if(j>=width){
                auto parent=(depC==0)?sels[j-width]:depC==1?snodes[j-width]:qnodes[j-width];
                if(parent)depsQ[nQ++]=parent;
            }
            if(limC>width && j>=limC)depsQ[nQ++]=sels[j-limC];
            auto pq=node(g,depsQ,nQ,sm90().pointer(0,(void*)pre_tma),(last-beg)/64*8,128,NSTAGE*24576,xm.value,am.value,wm.value,km.value,qw,kw,q,key,rows,tc,skip,n,trig,iq,factors,tile);
            cudaGraphNode_t parents[]={pq,kq,cacheNode};
            scoreParent=node(g,parents,prefix?3:2,sm90().pointer(1,(void*)score_stream),score_grid((min(n,(tc+last-1)/4+1-32)+KTILES*64-1)/(KTILES*64),len/QUERY),128,(QUERY*8+128)*128,iq,ik,qs,ks,scores,rows,tc,n,pitch,row);
            qnodes[j]=pq;snodes[j]=scoreParent;
            if((prioC==4 || prioC==5)){cudaKernelNodeAttrValue attr{};attr.priority=greatest;cudaGraphKernelNodeSetAttribute(pq,cudaLaunchAttributePriority,&attr);}
            if((prioC==2 || prioC==5)){cudaKernelNodeAttrValue o{};o.priority=greatest;cudaGraphKernelNodeSetAttribute(scoreParent,cudaLaunchAttributePriority,&o);}
            if(!pq || !scoreParent){cudaGraphDestroy(g);return false;}
        }
        auto deps=scoreParent?&scoreParent:nullptr;auto sc=(unsigned short*)scores;
        sels[j]=pitch<=2048?node(g,deps,deps?1:0,(void*)packed_select<256,8>,len,256,0,sc,out,rows,tc,pitch,row):node(g,deps,deps?1:0,(void*)bronze_vecselect<256,32>,len,256,0,sc,out,rows,tc,pitch,row);
        if(!sels[j]){cudaGraphDestroy(g);return false;}
        if(PRIORITY && prioC==1){cudaKernelNodeAttrValue opt{};opt.priority=greatest;cudaGraphKernelNodeSetAttribute(sels[j],cudaLaunchAttributePriority,&opt);}
    }
    auto ok=cudaGraphInstantiateWithFlags(&p.exec,g,PRIORITY?cudaGraphInstantiateFlagUseNodePriority:0);
    cudaGraphDestroy(g);if(ok!=cudaSuccess)return false;memcpy(p.ptr,ptr,sizeof(ptr));p.tc=tc;return cudaGraphLaunch(p.exec,nullptr)==cudaSuccess;
}

extern "C" void solution(const bf* hidden_new,const bf* cached_ik,const bf* w_q,const bf* w_k,
    const bf* q_norm_w,const bf* k_norm_w,int* out,int batch,int t_q,int t_c,int hidden,
    int n_heads,int head_dim,int block_size,int topk) {
    int rows=batch*t_q;
    if(t_c+t_q<=2176) {contiguous<<<rows,256>>>(out,t_q,t_c);return;}
    int n=(t_c+t_q-1)/4+1-32,padded=(n+63)/64*64, qrows=(t_q+1)/2*2*8;
    int width=4*n>t_c?1152:1024;
    size_t psize=(size_t)rows*width*sizeof(float),qsize=(size_t)batch*qrows*128*sizeof(half);
    size_t ksize=(size_t)batch*padded*128*sizeof(half),ssize=(size_t)rows*padded*sizeof(unsigned);
    static char* work=nullptr;static size_t cap=0;
    bool split=rows<=256; bool specialized=split && t_q==8 && width==1024 && rows%64==0; size_t size=psize+qsize+ksize+ssize+(split?psize*max(8,DSPLIT):0);
    if(size>cap){if(work) cudaFree(work);cudaMalloc(&work,size); cap=size;}
    float* proj=(float*)work;half* q=(half*)(work+psize);half* k=(half*)(work+psize+qsize);
    unsigned* scores=(unsigned*)(work+psize+qsize+ksize);
    bool pre=batch==1 && t_q==8192 && (t_c==0 || t_c==24576);
    if(specialized && ((batch==8 && t_c==16384)||(batch==32 && t_c==131072))) {
        static float2* decode_tab=nullptr;static int dt=0;
        if(padded>dt){if(decode_tab)cudaFree(decode_tab);cudaMalloc(&decode_tab,padded*32*sizeof(float2));half_angles<<<(padded*32+255)/256,256>>>((half*)decode_tab,padded);dt=padded;}
        if(launch_decode_graph(hidden_new,cached_ik,w_q,q_norm_w,k_norm_w,out,batch,t_c,n,padded,proj,(float*)(work+psize+qsize+ksize+ssize),q,k,scores,decode_tab))return;
    }
    static float* codec=nullptr;static signed char* qdata=nullptr;static size_t qcapacity=0;
    bool intscore=pre;
    if(pre){
        int skip=min(t_q,max(0,2176-t_c))/64*64; bf* avg=(bf*)proj;

        static float2* trig=nullptr;static int maxt=0;
        if(maxt<t_c+t_q){if(trig)cudaFree(trig);maxt=t_c+t_q;cudaMalloc(&trig,maxt*32*sizeof(float2));token_table<<<(maxt*32+255)/256,256>>>(trig,maxt);}
        static MatrixMap xm,am,qm,km;
        xm.set(hidden_new,t_q,3072,64);am.set(avg,t_q/4,3072,64);qm.set(w_q,1024,3072,128);km.set(w_k,128,3072,128);
        static bool tuned=false;if(!tuned){cudaFuncSetAttribute(pre_tma,cudaFuncAttributeMaxDynamicSharedMemorySize,(NSTAGE*24576));tuned=true;}

        if(!codec)cudaMalloc(&codec,256*sizeof(float));
        size_t amount=size_t(rows)*1024+size_t(rows)*8*SG*sizeof(float);
        if(amount>qcapacity){if(qdata)cudaFree(qdata);cudaMalloc(&qdata,amount);qcapacity=amount;}

        static bool allScoreSet=(cudaFuncSetAttribute(score_stream,cudaFuncAttributeMaxDynamicSharedMemorySize,(QUERY*8+128)*128)==cudaSuccess);
        if(allScoreSet && launch_full_graph(xm,am,qm,km,q_norm_w,k_norm_w,cached_ik,q,k,t_q,t_c,skip,n,padded,trig,qdata,codec,proj,scores,out))return;
        hidden_mean<<<(t_q*3072/32+255)/256,256>>>(hidden_new,avg,t_q);
        balance_norms<<<1,128>>>(q_norm_w,k_norm_w,codec);
        { if(sm90().ready)sm90().launch(0,(t_q-skip)/64*8+t_q/256,128,(NSTAGE*24576),xm.value,am.value,qm.value,km.value,q_norm_w,k_norm_w,q,k,t_q,t_c,skip,n,trig,qdata,codec,0);else pre_tma<<<(t_q-skip)/64*8+t_q/256,128,(NSTAGE*24576)>>>(xm.value,am.value,qm.value,km.value,q_norm_w,k_norm_w,q,k,t_q,t_c,skip,n,trig,qdata,codec,0); }
    } else if(specialized) {
        float* parts=(float*)(work+psize+qsize+ksize+ssize);
        project_group<DSPLIT><<<dim3(8,rows/64,DSPLIT),128,49152>>>(hidden_new,w_q,w_k,parts,rows,1024,t_c);
        sum_prepare<DSPLIT><<<rows,256>>>(parts,q_norm_w,q,rows,t_c);
    } else if(split) {
        float* parts=(float*)(work+psize+qsize+ksize+ssize);
        project<8><<<dim3(width/64,(rows+63)/64,8),128>>>(hidden_new,w_q,w_k,parts,rows,width);
        sum_parts<<<(rows*width/4+255)/256,256>>>(parts,proj,rows*width/4);
    } else if(batch==1 && rows%64==0) {
        project_group<1><<<dim3(width/128,rows/64),128,49152>>>(hidden_new,w_q,w_k,proj,rows,width,t_c);
    } else project<1><<<dim3(width/64,(rows+63)/64),128>>>(hidden_new,w_q,w_k,proj,rows,width);
    if(!specialized && !pre) prepare<false><<<dim3(t_q,batch),256>>>(proj,cached_ik,q_norm_w,q,t_q,t_c,width,qrows,t_q*8);
    bool fused=t_q<=8 && width==1024;
    static float2* tab=nullptr; static int tab_n=0;
    if(fused) {
        if(n>tab_n) { if(tab) cudaFree(tab); cudaMalloc(&tab,sizeof(float2)*n*32); rotary_table<<<(n*32+255)/256,256>>>(tab,n); tab_n=n; }
        score_fast<true><<<dim3((n+127)/128,(t_q+7)/8,batch),256>>>(q,k,scores,t_q,t_c,n,padded,cached_ik,k_norm_w,tab);
    } else {
    int prep_n=pre?min(n,t_c/4):n;
    if(prep_n) prepare<true><<<dim3((prep_n+7)/8,batch),256>>>(proj,cached_ik,k_norm_w,k,t_q,t_c,width,padded,prep_n);
    
    if(intscore){
        auto iq=qdata;auto qs=(float*)(iq+size_t(t_q)*1024);
        auto ik=(signed char*)proj;auto ks=(float*)(ik+size_t(padded)*128);
        quant_vec<<<(n+7)/8,256>>>(k,ik,ks,n,codec+128);
        static bool score_set=false;if(!score_set){cudaFuncSetAttribute(score_stream,cudaFuncAttributeMaxDynamicSharedMemorySize,(QUERY*8+128)*128);score_set=true;} { if(sm90().ready)sm90().launch(1,score_grid((padded+KTILES*64-1)/(KTILES*64),t_q/QUERY),128,(QUERY*8+128)*128,iq,ik,qs,ks,scores,t_q,t_c,n,padded,0);else score_stream<<<score_grid((padded+KTILES*64-1)/(KTILES*64),t_q/QUERY),128,(QUERY*8+128)*128>>>(iq,ik,qs,ks,scores,t_q,t_c,n,padded,0); }
    } else if(batch==1 && t_q%16==0) group_score<<<dim3(padded/64,t_q/16),128>>>(q,k,scores,t_q,t_c,n,padded);
    else
    
    score_fast<false><<<dim3((n+127)/128,(t_q+7)/8,batch),256>>>(q,k,scores,t_q,t_c,n,padded,cached_ik,k_norm_w,nullptr);
    }
    if(intscore && padded<=2048) packed_select<256,8><<<rows,256>>>((unsigned short*)scores,out,t_q,t_c,padded);
    else if(intscore && padded<=8192) packed_select<SEL,8192/SEL><<<rows,SEL>>>((unsigned short*)scores,out,t_q,t_c,padded);
    else if(padded<=2048) reg_select<256,8><<<rows,256>>>(scores,out,t_q,t_c,padded);
    else if(padded<=4096) reg_select<512,8><<<rows,512>>>(scores,out,t_q,t_c,padded);
    else if(padded<=8192) reg_select<512,16><<<rows,512>>>(scores,out,t_q,t_c,padded);
    else if(padded<=32768) reg_select<1024,32><<<rows,1024>>>(scores,out,t_q,t_c,padded);
    else select_bins<<<rows,256>>>(scores,out,t_q,t_c,padded);
}
