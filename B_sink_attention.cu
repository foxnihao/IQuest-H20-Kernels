#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
using bf = __nv_bfloat16;
using u32 = uint32_t;
constexpr float LOG2E = 1.4426950408889634f;
__device__ __forceinline__ float fast_exp2(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ float fast_log2(float x){float y;asm("lg2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
constexpr float LN2 = 0.6931471805599453f;

__device__ __forceinline__ float warp_sum(float x) {
    for(int d=16;d;d>>=1) x+=__shfl_xor_sync(~0u,x,d);
    return x;
}
__device__ __forceinline__ float quad_max(float x) {
    x=fmaxf(x,__shfl_xor_sync(~0u,x,1)); return fmaxf(x,__shfl_xor_sync(~0u,x,2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x+=__shfl_xor_sync(~0u,x,1);return x+__shfl_xor_sync(~0u,x,2);
}
template<int D>
__global__ void generic(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
                        bf* o,float* l,int tq,int hq,int hk) {
    const int b=blockIdx.z, h=blockIdx.y,g=h/(hq/hk),lane=threadIdx.x%32;
    const int r=blockIdx.x*4+threadIdx.x/32,qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    if(r>=nq)return;
    int off=((qs+r)*hq+h)*D+lane;
    float qr[D/32],acc[D/32]={};
    #pragma unroll
    for(int x=0;x<D/32;++x)qr[x]=float(q[off+32*x]);
    float m=-INFINITY,z=0;
    for(int j=-8;j<min(nk,r+nk-nq+1) || (j<0);++j){
        const bf* key=(j<0?s+(g*8+j+8)*D:k+((ks+j)*hk+g)*D)+lane;
        float val=0;
        #pragma unroll
        for(int x=0;x<D/32;++x)val=fmaf(qr[x],float(key[x*32]),val);
        val=warp_sum(val)*(LOG2E/sqrtf(float(D)));
        float m2=fmaxf(m,val),alpha=fast_exp2(m-m2),p=fast_exp2(val-m2);
        z=fmaf(z,alpha,p);
        #pragma unroll
        for(int x=0;x<D/32;++x)acc[x]=fmaf(acc[x],alpha,j<0?0.f:p*float(v[((ks+j)*hk+g)*D+lane+32*x]));
        m=m2;
    }
    #pragma unroll
    for(int x=0;x<D/32;++x)o[off+32*x]=bf(acc[x]/z);
    if(!lane)l[h*tq+qs+r]=(m+fast_log2(z))*LN2;
}

__device__ __forceinline__ u32 smaddr(const void* p){return __cvta_generic_to_shared(p);}
__device__ __forceinline__ void ldm2(u32 &x,u32 &y,const bf* p) {
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(x),"=r"(y):"r"(smaddr(p)));
}
__device__ __forceinline__ void ldm2t(u32 &x,u32 &y,const bf* p) {
    asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(x),"=r"(y):"r"(smaddr(p)));
}
__device__ __forceinline__ void mmab(float *c,u32 a0,u32 a1,u32 a2,u32 a3,u32 b0,u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ u32 packbf(float x,float y) {
    u32 p;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(p):"f"(x),"f"(y));return p;
}
__device__ __forceinline__ void load16(bf* dest,const bf* src,int bytes){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(smaddr(dest)),"l"(src),"r"(bytes));
}
__device__ __forceinline__ void commit_copy(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait_copy(){asm volatile("cp.async.wait_group 0;":::"memory");}
__device__ __forceinline__ int sw64(int r,int c){return r*64+(c^((r&7)*8));}


__device__ __forceinline__ u32 desc_base(unsigned long long desc){return (u32(desc)&0x3fffu)<<4;}
__device__ __forceinline__ u32 sw_addr(unsigned long long desc,int r,int c){
    u32 p=desc_base(desc);return (p&~127u)+r*128+(((p&127u)+c*2)^((r&7)*16));
}
__device__ __forceinline__ void frag4(u32 (&a)[4],u32 p){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(p):"memory");
}
__device__ __forceinline__ void frag2(u32 (&a)[2],u32 p){
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(a[0]),"=r"(a[1]):"r"(p):"memory");
}
__device__ __forceinline__ void frag2t(u32 (&a)[2],u32 p){
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(a[0]),"=r"(a[1]):"r"(p):"memory");
}
template<int N,bool U> __device__ __forceinline__ void warp_i8(int* out,unsigned long long ad,unsigned long long bd,int add){
    int lane=threadIdx.x%32,arows=(ad>>16)&0x3fff,brows=(bd>>16)&0x3fff;
    u32 a[4];frag4(a,desc_base(ad)+((threadIdx.x/32%4)*16+lane%16)*16+lane/16*arows*16);
    #pragma unroll
    for(int j=0;j<N/8;++j){
        u32 b[2];frag2(b,desc_base(bd)+(8*j+lane%8)*16+(lane/8%2)*brows*16);
        int* c=out+4*j;
        if(!add){c[0]=0;c[1]=0;c[2]=0;c[3]=0;}
#define WARP_OP : "+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])
        if constexpr(U)asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" WARP_OP);
        else asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" WARP_OP);
#undef WARP_OP
    }
}
template<int N,bool Trans> __device__ __forceinline__ void warp_b(float* out,const u32* a,unsigned long long desc,int add){
    int lane=threadIdx.x%32;int stride=(desc>>16)&0x3fff;
    #pragma unroll
    for(int j=0;j<N/8;++j){
        u32 b[2];
        if constexpr(Trans)frag2t(b,sw_addr(desc,lane%16,j*8));
        else{
            if(desc>>62)frag2(b,sw_addr(desc,j*8+lane%8,(lane/8%2)*8));
            else frag2(b,desc_base(desc)+(j*8+lane%8)*16+(lane/8%2)*stride*16);
        }
        float* c=out+4*j;if(!add){c[0]=0;c[1]=0;c[2]=0;c[3]=0;}
        mmab(c,a[0],a[1],a[2],a[3],b[0],b[1]);
    }
}
template<int N> __device__ __forceinline__ void warp_bss(float* out,unsigned long long ad,unsigned long long bd,int add){
    int lane=threadIdx.x%32;u32 a[4];
    frag4(a,sw_addr(ad,threadIdx.x/32%4*16+lane%16,(lane/16)*8));
    warp_b<N,false>(out,a,bd,add);
}
__device__ __forceinline__ void group_fence(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
#endif
}
__device__ __forceinline__ void group_commit(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
#endif
}
__device__ __forceinline__ void group_wait(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#endif
}


// Included after the warp MMA and shared-memory helpers.
__device__ __forceinline__ int layout8(int row,int k,int rows){return (k>>4)*rows*16+row*16+(k&15);}
__device__ __forceinline__ unsigned long long desc8(const void* p,int rows){
    return ((smaddr(p)&0x3ffff)>>4) | ((unsigned long long)rows<<16) | (8ull<<32);
}
template<bool U> __device__ __forceinline__ void wg64(int* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG64_ARGS :"+r"(out[0]),"+r"(out[1]),"+r"(out[2]),"+r"(out[3]),"+r"(out[4]),"+r"(out[5]),"+r"(out[6]),"+r"(out[7]),"+r"(out[8]),"+r"(out[9]),"+r"(out[10]),"+r"(out[11]),"+r"(out[12]),"+r"(out[13]),"+r"(out[14]),"+r"(out[15]),"+r"(out[16]),"+r"(out[17]),"+r"(out[18]),"+r"(out[19]),"+r"(out[20]),"+r"(out[21]),"+r"(out[22]),"+r"(out[23]),"+r"(out[24]),"+r"(out[25]),"+r"(out[26]),"+r"(out[27]),"+r"(out[28]),"+r"(out[29]),"+r"(out[30]),"+r"(out[31]):"l"(a),"l"(b),"r"(add)
    if constexpr(U) asm volatile("{.reg .pred p; setp.ne.b32 p,%34,0; wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,p;}" WG64_ARGS);
    else asm volatile("{.reg .pred p; setp.ne.b32 p,%34,0; wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,p;}" WG64_ARGS);
#undef WG64_ARGS
#else
    warp_i8<64,U>(out,a,b,add);
#endif
}
template<bool U> __device__ __forceinline__ void wg128(int* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG128_ARGS :"+r"(out[0]),"+r"(out[1]),"+r"(out[2]),"+r"(out[3]),"+r"(out[4]),"+r"(out[5]),"+r"(out[6]),"+r"(out[7]),"+r"(out[8]),"+r"(out[9]),"+r"(out[10]),"+r"(out[11]),"+r"(out[12]),"+r"(out[13]),"+r"(out[14]),"+r"(out[15]),"+r"(out[16]),"+r"(out[17]),"+r"(out[18]),"+r"(out[19]),"+r"(out[20]),"+r"(out[21]),"+r"(out[22]),"+r"(out[23]),"+r"(out[24]),"+r"(out[25]),"+r"(out[26]),"+r"(out[27]),"+r"(out[28]),"+r"(out[29]),"+r"(out[30]),"+r"(out[31]),"+r"(out[32]),"+r"(out[33]),"+r"(out[34]),"+r"(out[35]),"+r"(out[36]),"+r"(out[37]),"+r"(out[38]),"+r"(out[39]),"+r"(out[40]),"+r"(out[41]),"+r"(out[42]),"+r"(out[43]),"+r"(out[44]),"+r"(out[45]),"+r"(out[46]),"+r"(out[47]),"+r"(out[48]),"+r"(out[49]),"+r"(out[50]),"+r"(out[51]),"+r"(out[52]),"+r"(out[53]),"+r"(out[54]),"+r"(out[55]),"+r"(out[56]),"+r"(out[57]),"+r"(out[58]),"+r"(out[59]),"+r"(out[60]),"+r"(out[61]),"+r"(out[62]),"+r"(out[63]):"l"(a),"l"(b),"r"(add)
    if constexpr(U) asm volatile("{.reg .pred p; setp.ne.b32 p,%66,0; wgmma.mma_async.sync.aligned.m64n128k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},%64,%65,p;}" WG128_ARGS);
    else asm volatile("{.reg .pred p; setp.ne.b32 p,%66,0; wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},%64,%65,p;}" WG128_ARGS);
#undef WG128_ARGS
#else
    warp_i8<128,U>(out,a,b,add);
#endif
}
__device__ __forceinline__ void wgf(){group_fence();}
__device__ __forceinline__ void wgw(){group_commit();group_wait();}
__device__ __forceinline__ void proxyf(){asm volatile("fence.proxy.async.shared::cta;":::"memory");}
__device__ __forceinline__ void binit(unsigned long long* p){
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(smaddr(p)):"memory");
}
template<bool High> __device__ __forceinline__ unsigned long long hint(){
    unsigned long long p;
    if constexpr(High)asm("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(p));
    else asm("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(p));
    return p;
}
__device__ __forceinline__ void bulk(void* out,const void* in,int bytes,unsigned long long* bar){
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(smaddr(bar)),"r"(bytes):"memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
        ::"r"(smaddr(out)),"l"(in),"r"(bytes),"r"(smaddr(bar)):"memory");
}
__device__ __forceinline__ void bwait(unsigned long long* p,int phase){
    asm volatile("{ .reg .pred ready; Lwait%=: mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @!ready bra Lwait%=; }"
        ::"r"(smaddr(p)),"r"(phase):"memory");
}
struct QInfo { float scale, sinkmax, sinksum, qvar; };
template<int D,bool Fixed=false>
__global__ void pack_q(const bf* q,const bf* s,signed char* buf,QInfo* info,int t,int head_arg,int group_arg){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    const int b=blockIdx.y,hh=blockIdx.x,gg=hh/(h/g),lane=threadIdx.x%32;
    const int r=16*(threadIdx.x/32)+lane/4,base=b*64;
    const bf* qs=q+(base*h+hh)*D;
    signed char* dest=buf+(hh*gridDim.y+b)*64*D;
    float qm[2]={},qe[2]={};float sc[4]={};u32 regs[D/16][4];
    __shared__ __align__(16) bf input[64*D];
    for(int i=threadIdx.x*8;i<64*D;i+=128*8){
        int r=i/D,c=i%D;
        if(base+r<t)*(uint4*)(input+r*D+(c^((r&7)*8)))=*(const uint4*)(qs+r*h*D+c);
        else *(uint4*)(input+r*D+(c^((r&7)*8)))=make_uint4(0,0,0,0);
    }
    __syncthreads();
    #pragma unroll
    for(int kk=0;kk<D/16;++kk){
        int ar=(threadIdx.x/32)*16+lane%16,ac=kk*16+(lane/16)*8;
        frag4(regs[kk],smaddr(input+ar*D+(ac^((ar&7)*8))));
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 u=regs[kk][j];
            float2 v=__bfloat1622float2(*(__nv_bfloat162*)&u);
            qe[j%2]=fmaf(v.x,v.x,fmaf(v.y,v.y,qe[j%2]));
            qm[j%2]=fmaxf(qm[j%2],fmaxf(fabsf(v.x),fabsf(v.y)));
        }
        int kc=kk*16+(lane%4)*2;
        const bf* sk=s+(gg*8+lane/4)*D+kc;
        mmab(sc,regs[kk][0],regs[kk][1],regs[kk][2],regs[kk][3],*(const u32*)sk,*(const u32*)(sk+8));
    }
    #pragma unroll
    for(int u=0;u<2;++u){
        qm[u]=fmaxf(quad_max(qm[u]),1.e-20f)/127.f;
        float m=quad_max(fmaxf(sc[u*2],sc[u*2+1]))*(LOG2E/sqrtf(float(D)));
        float z=quad_sum(fast_exp2(sc[u*2]*(LOG2E/sqrtf(float(D)))-m)+fast_exp2(sc[u*2+1]*(LOG2E/sqrtf(float(D)))-m));
        float var=quad_sum(qe[u])/float(D);
        if(lane%4==0)info[(hh*gridDim.y+b)*64+r+8*u]={qm[u],m,z,var};
    }
    qm[0]=__frcp_rn(qm[0]);qm[1]=__frcp_rn(qm[1]);
    #pragma unroll
    for(int kk=0;kk<D/16;++kk){
        #pragma unroll
        for(int u=0;u<2;++u){
            int col=kk*16+4*(lane%4);float inv=qm[u];
            float2 a=__bfloat1622float2(*(__nv_bfloat162*)&regs[kk][u]),b=__bfloat1622float2(*(__nv_bfloat162*)&regs[kk][u+2]);
            u32 a0=__float_as_uint(__fmaf_rn(a.x,inv,12582912.f)),a1=__float_as_uint(__fmaf_rn(a.y,inv,12582912.f));
            u32 b0=__float_as_uint(__fmaf_rn(b.x,inv,12582912.f)),b1=__float_as_uint(__fmaf_rn(b.y,inv,12582912.f));
            *(u32*)(dest+layout8(r+8*u,col,64))=__byte_perm(__byte_perm(a0,a1,0x4440),__byte_perm(b0,b1,0x4440),0x5410);
        }

    }
}
template<int D,bool Tail=false> __device__ __forceinline__ void encode_q_shared(const bf* q,const bf* s,u32 (&rqa)[D/32][4],QInfo* info,QInfo* local,bf* input,int b,int hh,int qt,int t,int h,int g,int prefix){
    const int gg=hh/(h/g),lane=threadIdx.x%32;
    const int r=16*(threadIdx.x/32)+lane/4,base=b*64;
    const bf* qs=q+(base*h+hh)*D;

    float qm[2]={},qe[2]={};float sc[4]={};u32 regs[D/16][4];

    #pragma unroll
    for(int kk=0;kk<D/16;++kk){
        int ar=(threadIdx.x/32)*16+lane%16,ac=kk*16+(lane/16)*8;
        frag4(regs[kk],smaddr(input+(kk/4)*4096+sw64(ar,ac%64)));
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 u=regs[kk][j];
            float2 v=__bfloat1622float2(*(__nv_bfloat162*)&u);
            qe[j%2]=fmaf(v.x,v.x,fmaf(v.y,v.y,qe[j%2]));
            qm[j%2]=fmaxf(qm[j%2],fmaxf(fabsf(v.x),fabsf(v.y)));
        }
        int kc=kk*16+(lane%4)*2;
        const bf* sk=s+(gg*8+lane/4)*D+kc;
        mmab(sc,regs[kk][0],regs[kk][1],regs[kk][2],regs[kk][3],*(const u32*)sk,*(const u32*)(sk+8));
    }
    #pragma unroll
    for(int u=0;u<2;++u){
        qm[u]=fmaxf(quad_max(qm[u]),1.e-20f)/127.f;
        float m=quad_max(fmaxf(sc[u*2],sc[u*2+1]))*(LOG2E/sqrtf(float(D)));
        float z=quad_sum(fast_exp2(sc[u*2]*(LOG2E/sqrtf(float(D)))-m)+fast_exp2(sc[u*2+1]*(LOG2E/sqrtf(float(D)))-m));
        float var=quad_sum(qe[u])/float(D);
        local[u]={qm[u],m,z,var};if(lane%4==0){
            if constexpr(Tail){int v=r+8*u,oh=hh+v%(h/g),rr=b*64+v/(h/g);if(rr<t)info[oh*qt*64+rr]=local[u];}
            else info[(hh*qt+b)*64+r+8*u]=local[u];}
    }
    if(b<prefix)return;
    qm[0]=__frcp_rn(qm[0]);qm[1]=__frcp_rn(qm[1]);
    #pragma unroll
    for(int kk=0;kk<D/16;++kk){
        #pragma unroll
        for(int u=0;u<2;++u){
            int col=kk*16+4*(lane%4);float inv=qm[u];
            float2 a=__bfloat1622float2(*(__nv_bfloat162*)&regs[kk][u]),b=__bfloat1622float2(*(__nv_bfloat162*)&regs[kk][u+2]);
            u32 a0=(D==256?u32(__float2int_rn(__fmul_rn(a.x,inv))):__float_as_uint(__fmaf_rn(a.x,inv,12582912.f))),a1=(D==256?u32(__float2int_rn(__fmul_rn(a.y,inv))):__float_as_uint(__fmaf_rn(a.y,inv,12582912.f)));
            u32 b0=(D==256?u32(__float2int_rn(__fmul_rn(b.x,inv))):__float_as_uint(__fmaf_rn(b.x,inv,12582912.f))),b1=(D==256?u32(__float2int_rn(__fmul_rn(b.y,inv))):__float_as_uint(__fmaf_rn(b.y,inv,12582912.f)));
            rqa[kk/2][(kk%2)*2+u]=__byte_perm(__byte_perm(a0,a1,0x4440),__byte_perm(b0,b1,0x4440),0x5410);
        }

    }
}
template<int D,int N>
__global__ void pack_kv(const bf* k,const bf* v,signed char* data,float* scales,int t,int g){
    int b=blockIdx.y,gg=blockIdx.x,tid=threadIdx.x,bid=gg*gridDim.y+b;
    signed char* dest=data+bid*(2*N*D);
    __shared__ float ks[N],vs,vm[8];__shared__ float2 energy[8];
    __shared__ __align__(16) char tile[N*D];
    int lane=tid%32,warp=tid/32;
    float vmax=0,ek=0,ev=0;
    for(int r=warp;r<N;r+=8){
        int off=((b*N+r)*g+gg)*D;
        float kmax=0;
        #pragma unroll
        for(int j=0;j<D/32;++j){
            if(b*N+r<t){
                float key=float(k[off+j*32+lane]),val=float(v[off+j*32+lane]);
                ek=fmaf(key,key,ek);ev=fmaf(val,val,ev);kmax=fmaxf(kmax,fabsf(key));
                vmax=fmaxf(vmax,fabsf(float(v[off+j*32+lane])));
            }
        }
        for(int a=16;a;a>>=1)kmax=fmaxf(kmax,__shfl_xor_sync(~0u,kmax,a));
        if(!lane){float v=fmaxf(kmax,1.e-20f)/127.f;scales[bid*(N+2)+r]=v;ks[r]=__frcp_rn(v);}
    }
    for(int a=16;a;a>>=1)vmax=fmaxf(vmax,__shfl_xor_sync(~0u,vmax,a));
    ek=warp_sum(ek);ev=warp_sum(ev);if(!lane){vm[warp]=vmax;energy[warp]=make_float2(ek,ev);}
    __syncthreads();
    if(tid==0){
        float x=0;ek=0;ev=0;for(int w=0;w<8;++w){x=fmaxf(x,vm[w]);ek+=energy[w].x;ev+=energy[w].y;}
        float inv=__frcp_rn(float(max(1,min(N,t-b*N))*D));float kr=ek*inv/1.04f,vr=ev*inv/1.04f;scales[bid*(N+2)+N+1]=fmaxf(1.f,kr*kr*kr*vr);
        float v=fmaxf(x,1.e-20f)/127.f;scales[bid*(N+2)+N]=v;vs=__frcp_rn(v);
    }
    __syncthreads();
    for(int j=tid*4;j<N*D;j+=256*4){
        int r=j/D,c=j%D,off=((b*N+r)*g+gg)*D+c;
        uint2 x={0,0},y={0,0};
        if(b*N+r<t){const bf* src=k+off-c+(c&~15)+(c%16)/2;x.x=*(const u32*)src;x.y=*(const u32*)(src+8);y=*(const uint2*)(v+off);}
        u32 pk=0,pv=0;
        #pragma unroll
        for(int i=0;i<4;++i){
            pk|=(u32(__float2int_rn(float(((bf*)&x)[i])*ks[r]))&255)<<(8*i);
            pv|=(u32(__float2int_rn(float(((bf*)&y)[i])*vs))&255)<<(8*i);
        }
        *(u32*)(dest+layout8(r,c,N))=pk;
        *(u32*)(tile+r*D+(c^((r&31)*4)))=pv;
    }
    __syncthreads();
    for(int i=tid*4;i<N*D;i+=256*4){
        int c=(i/16)%D, rp=(i/(16*D))*16+(i&15);
        u32 val=0;
        #pragma unroll
        for(int a=0;a<4;++a){
            int j=rp+a;
            int r=(j&~15)+(j%4/2)*8+(j%16/4)*2+(j%2);
            val|=u32((unsigned char)tile[r*D+(c^((r&31)*4))])<<(8*a);
        }
        *(u32*)(dest+N*D+i)=val;
    }
}

__device__ __forceinline__ void pv64(int* out,const u32* a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p; setp.ne.b32 p,%37,0; wgmma.mma_async.sync.aligned.m64n64k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%36,p;}" :"+r"(out[0]),"+r"(out[1]),"+r"(out[2]),"+r"(out[3]),"+r"(out[4]),"+r"(out[5]),"+r"(out[6]),"+r"(out[7]),"+r"(out[8]),"+r"(out[9]),"+r"(out[10]),"+r"(out[11]),"+r"(out[12]),"+r"(out[13]),"+r"(out[14]),"+r"(out[15]),"+r"(out[16]),"+r"(out[17]),"+r"(out[18]),"+r"(out[19]),"+r"(out[20]),"+r"(out[21]),"+r"(out[22]),"+r"(out[23]),"+r"(out[24]),"+r"(out[25]),"+r"(out[26]),"+r"(out[27]),"+r"(out[28]),"+r"(out[29]),"+r"(out[30]),"+r"(out[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b),"r"(add));
#else
    int lane=threadIdx.x%32,rows=(b>>16)&0x3fff;
    #pragma unroll
    for(int j=0;j<8;++j){
        u32 v[2]; frag2(v,desc_base(b)+(8*j+lane%8)*16+(lane/8%2)*rows*16);
        int* c=out+4*j;
        if(!add){c[0]=c[1]=c[2]=c[3]=0;}
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(v[0]),"r"(v[1]));
    }
#endif
}
__device__ __forceinline__ void pv128(int* out,const u32* a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p; setp.ne.b32 p,%69,0; wgmma.mma_async.sync.aligned.m64n128k32.s32.u8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%68,p;}" :"+r"(out[0]),"+r"(out[1]),"+r"(out[2]),"+r"(out[3]),"+r"(out[4]),"+r"(out[5]),"+r"(out[6]),"+r"(out[7]),"+r"(out[8]),"+r"(out[9]),"+r"(out[10]),"+r"(out[11]),"+r"(out[12]),"+r"(out[13]),"+r"(out[14]),"+r"(out[15]),"+r"(out[16]),"+r"(out[17]),"+r"(out[18]),"+r"(out[19]),"+r"(out[20]),"+r"(out[21]),"+r"(out[22]),"+r"(out[23]),"+r"(out[24]),"+r"(out[25]),"+r"(out[26]),"+r"(out[27]),"+r"(out[28]),"+r"(out[29]),"+r"(out[30]),"+r"(out[31]),"+r"(out[32]),"+r"(out[33]),"+r"(out[34]),"+r"(out[35]),"+r"(out[36]),"+r"(out[37]),"+r"(out[38]),"+r"(out[39]),"+r"(out[40]),"+r"(out[41]),"+r"(out[42]),"+r"(out[43]),"+r"(out[44]),"+r"(out[45]),"+r"(out[46]),"+r"(out[47]),"+r"(out[48]),"+r"(out[49]),"+r"(out[50]),"+r"(out[51]),"+r"(out[52]),"+r"(out[53]),"+r"(out[54]),"+r"(out[55]),"+r"(out[56]),"+r"(out[57]),"+r"(out[58]),"+r"(out[59]),"+r"(out[60]),"+r"(out[61]),"+r"(out[62]),"+r"(out[63]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b),"r"(add));
#else
    int lane=threadIdx.x%32,rows=(b>>16)&0x3fff;
    #pragma unroll
    for(int j=0;j<16;++j){
        u32 v[2]; frag2(v,desc_base(b)+(8*j+lane%8)*16+(lane/8%2)*rows*16);
        int* c=out+4*j;
        if(!add){c[0]=c[1]=c[2]=c[3]=0;}
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(v[0]),"r"(v[1]));
    }
#endif
}
__device__ __forceinline__ void qreg64(int* out,const u32* a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p; setp.ne.b32 p,%37,0; wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%36,p;}" :"+r"(out[0]),"+r"(out[1]),"+r"(out[2]),"+r"(out[3]),"+r"(out[4]),"+r"(out[5]),"+r"(out[6]),"+r"(out[7]),"+r"(out[8]),"+r"(out[9]),"+r"(out[10]),"+r"(out[11]),"+r"(out[12]),"+r"(out[13]),"+r"(out[14]),"+r"(out[15]),"+r"(out[16]),"+r"(out[17]),"+r"(out[18]),"+r"(out[19]),"+r"(out[20]),"+r"(out[21]),"+r"(out[22]),"+r"(out[23]),"+r"(out[24]),"+r"(out[25]),"+r"(out[26]),"+r"(out[27]),"+r"(out[28]),"+r"(out[29]),"+r"(out[30]),"+r"(out[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b),"r"(add));
#else
    int lane=threadIdx.x%32,rows=(b>>16)&0x3fff;
    #pragma unroll
    for(int j=0;j<8;++j){
        u32 v[2]; frag2(v,desc_base(b)+(8*j+lane%8)*16+(lane/8%2)*rows*16);
        int* c=out+4*j;
        if(!add){c[0]=c[1]=c[2]=c[3]=0;}
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(v[0]),"r"(v[1]));
    }
#endif
}
__device__ __forceinline__ void qreg128(int* out,const u32* a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p; setp.ne.b32 p,%69,0; wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},{%64,%65,%66,%67},%68,p;}" :"+r"(out[0]),"+r"(out[1]),"+r"(out[2]),"+r"(out[3]),"+r"(out[4]),"+r"(out[5]),"+r"(out[6]),"+r"(out[7]),"+r"(out[8]),"+r"(out[9]),"+r"(out[10]),"+r"(out[11]),"+r"(out[12]),"+r"(out[13]),"+r"(out[14]),"+r"(out[15]),"+r"(out[16]),"+r"(out[17]),"+r"(out[18]),"+r"(out[19]),"+r"(out[20]),"+r"(out[21]),"+r"(out[22]),"+r"(out[23]),"+r"(out[24]),"+r"(out[25]),"+r"(out[26]),"+r"(out[27]),"+r"(out[28]),"+r"(out[29]),"+r"(out[30]),"+r"(out[31]),"+r"(out[32]),"+r"(out[33]),"+r"(out[34]),"+r"(out[35]),"+r"(out[36]),"+r"(out[37]),"+r"(out[38]),"+r"(out[39]),"+r"(out[40]),"+r"(out[41]),"+r"(out[42]),"+r"(out[43]),"+r"(out[44]),"+r"(out[45]),"+r"(out[46]),"+r"(out[47]),"+r"(out[48]),"+r"(out[49]),"+r"(out[50]),"+r"(out[51]),"+r"(out[52]),"+r"(out[53]),"+r"(out[54]),"+r"(out[55]),"+r"(out[56]),"+r"(out[57]),"+r"(out[58]),"+r"(out[59]),"+r"(out[60]),"+r"(out[61]),"+r"(out[62]),"+r"(out[63]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b),"r"(add));
#else
    int lane=threadIdx.x%32,rows=(b>>16)&0x3fff;
    #pragma unroll
    for(int j=0;j<16;++j){
        u32 v[2]; frag2(v,desc_base(b)+(8*j+lane%8)*16+(lane/8%2)*rows*16);
        int* c=out+4*j;
        if(!add){c[0]=c[1]=c[2]=c[3]=0;}
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(v[0]),"r"(v[1]));
    }
#endif
}
__device__ __forceinline__ void stblock(bf* p,int warp,int lane,int c,const u32* a){
    int r=warp*16+lane%16,d=c+(lane/16)*8;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"::"r"(smaddr(p+sw64(r,d))),"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]):"memory");
}
__device__ __forceinline__ void tmastore(const CUtensorMap*,int,int,int,const void*);
__device__ __forceinline__ void expect(unsigned long long*,int);
__device__ __forceinline__ void tmaload(void*,const CUtensorMap*,int,int,int,unsigned long long*);
template<int D,int N,int G,bool Tail>
__device__ __forceinline__ void long_work(const CUtensorMap& O,const CUtensorMap& Q,const bf* q,const bf* sink,QInfo* qi,const signed char* kv,
        const float* scales,bf* out,float* l,int t,int h,int g,int nt,int qt,int prefix,unsigned char* repair){
    extern __shared__ __align__(1024) char sm[];
    auto sq=sm;auto staging=sm;u32 rqa[D/32][4];
    __shared__ __align__(8) unsigned long long bars[3];
    int batch=blockIdx.x/(G*h),local=blockIdx.x%(G*h),grp=h/g;
    int gg=local/(grp*G),hh=gg*grp+local%grp;
    int block=qt-1-batch*G-(local/grp)%G,tid=threadIdx.x,lane=tid%32;
    if(block<0)return;
    if constexpr(Tail)if(hh%grp)return;
    QInfo info[2];
    if(!tid){binit(bars);binit(bars+1);binit(bars+2);proxyf();}
    __syncthreads();
    if(!tid && block>=prefix)bulk(staging,kv+(gg*nt)*(2*N*D),2*N*D,bars);
    if constexpr(Tail){
        for(int i=tid*8;i<64*D;i+=128*8){
            int r=i/D,c=i%D,rt=block*64+(r/grp),ht=hh+r%grp;uint4 vec={0,0,0,0};
            if(rt<t)vec=*(const uint4*)(q+(size_t(rt)*h+ht)*D+c);
            *(uint4*)((bf*)(staging+2*N*D)+(c/64)*4096+sw64(r,c%64))=vec;
        }
        __syncthreads();
    }else{
    if(!tid){
        expect(bars+2,128*D);
        #pragma unroll
        for(int c=0;c<D/64;++c)tmaload((bf*)(staging+2*N*D)+c*4096,&Q,0,hh*(D/64)+c,block*64,bars+2);
    }
    bwait(bars+2,0);
    }
    encode_q_shared<D,Tail>(q,sink,rqa,qi,info,(bf*)(staging+2*N*D),block,hh,qt,t,h,g,prefix);
    if(block<prefix)return;
    proxyf();__syncthreads();
    int row=(tid/32)*16+lane/4, qr=block*64+row;
    auto rr=[&](int u){return Tail?block*64+(row+8*u)/grp:qr+8*u;};
    int num=min(nt,(block*64+64+N-1)/N);
    float mx[2]={info[0].sinkmax,info[1].sinkmax},z[2]={0.25f*info[0].sinksum,0.25f*info[1].sinksum};
    float peak[2]={mx[0],mx[1]};
    float acc[D/2]={};float variance[2]={0.f,0.f};

    int score[N/2];bwait(bars,0);
    {
        char* sk=staging;
        wgf();
        #pragma unroll
        for(int kk=0;kk<D;kk+=32){
            if constexpr(N==64)qreg64(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
            else qreg128(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
        }
        group_commit();
    }
    for(int it=0;it<num;++it){
        char* sk=staging+(it&1)*2*N*D;char* sv=sk+N*D;
        if(it+1<num && !tid)bulk(staging+((it+1)&1)*2*N*D,kv+(gg*nt+it+1)*2*N*D,2*N*D,bars+((it+1)&1));
        group_wait();
        float bm[2]={-INFINITY,-INFINITY};
        float logits[N/2];
        const float* sc=scales+(gg*nt+it)*(N+2);
        #pragma unroll
        for(int j=0;j<N/8;++j){
            int col=j*8+(lane%4)*2;
            float k0=sc[col],k1=sc[col+1];
            #pragma unroll
            for(int i=0;i<4;++i){
                int u=i/2;
                float x=float(score[j*4+i])*(info[u].scale*(LOG2E/sqrtf(float(D))))*(i%2?k1:k0);
                
                logits[j*4+i]=x;
            }
        }
        if((it+1)*N>block*64){
            #pragma unroll
            for(int j=0;j<N/2;++j)if(it*N+j/4*8+(lane%4)*2+j%2>rr(j/2%2)) logits[j]=-INFINITY;
        }
        #pragma unroll
        for(int j=0;j<N/2;++j)bm[j/2%2]=fmaxf(bm[j/2%2],logits[j]);
        float beta[2],zadd[2]={},energy[2]={};
        #pragma unroll
        for(int u=0;u<2;++u){
            bm[u]=fmaxf(quad_max(bm[u]),-1.e25f);peak[u]=fmaxf(peak[u],bm[u]);
        }
        if(__any_sync(~0u,bm[0]>mx[0]+16.f || bm[1]>mx[1]+16.f)){
            #pragma unroll
            for(int u=0;u<2;++u){
                float m=fmaxf(mx[u],bm[u]),factor=fast_exp2(mx[u]-m);z[u]*=factor;variance[u]*=factor*factor;mx[u]=m;
                #pragma unroll
                for(int j=0;j<D/8;++j){acc[4*j+2*u]*=factor;acc[4*j+2*u+1]*=factor;}
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)beta[u]=fast_exp2(bm[u]-mx[u]);
        u32 pr[N/32][4];
        #pragma unroll
        for(int j=0;j<N/32;++j){
            #pragma unroll
            for(int a=0;a<4;++a){
                int u=a%2, k=j*16+(a/2)*8+2*u;
                float x=fast_exp2(logits[k]-bm[u]),y=fast_exp2(logits[k+1]-bm[u]);
                float p=fast_exp2(logits[k+4]-bm[u]),q=fast_exp2(logits[k+5]-bm[u]);
                zadd[u]+=(x+y)+(p+q);energy[u]=fmaf(x,x,fmaf(y,y,fmaf(p,p,fmaf(q,q,energy[u]))));
                u32 p0=__float_as_uint(__fmaf_rn(x,255.f,12582912.f)),p1=__float_as_uint(__fmaf_rn(y,255.f,12582912.f));
                u32 p2=__float_as_uint(__fmaf_rn(p,255.f,12582912.f)),p3=__float_as_uint(__fmaf_rn(q,255.f,12582912.f));
                pr[j][a]=__byte_perm(__byte_perm(p0,p1,0x4440),__byte_perm(p2,p3,0x4440),0x5410);
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(zadd[u],beta[u],z[u]);
        #pragma unroll
        for(int u=0;u<2;++u){
            float qstep=info[u].scale,vsstep=sc[N];
            float kvRisk=sc[N+1],kstep=(D==128?.024f:.026f);
            float qk2=fmaf(qstep,qstep,kstep*kstep*info[u].qvar)*kvRisk;
            float intensity=beta[u]*beta[u]/12.f;
            variance[u]=fmaf(intensity,fmaf(energy[u],qk2+vsstep*vsstep,float(min(N,max(0,rr(u)-it*N+1)))*(.25f/(255.f*255.f))*kvRisk),variance[u]);
        }
        float vs=sc[N]*(1.f/255);
        constexpr int C=64;
        int temp[2][C/2];
        auto update=[&](int part){
            #pragma unroll
            for(int a=0;a<C/2;++a){
                int u=a/2%2,ix=part*(C/2)+a;
                acc[ix]=fmaf(float(temp[part&1][a]),beta[u]*vs,acc[ix]);
            }
        };
        #pragma unroll
        for(int part=0;part<D/C;++part){
            int* dst=temp[part&1];wgf();
            #pragma unroll
            for(int j=0;j<N;j+=32)pv64(dst,pr[j/32],desc8(sv+j*D+part*C*16,D),j!=0);
            group_commit();
            if(part){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
                asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
#endif
                update(part-1);
            }
        }
        if(it+1<num){
                bwait(bars+((it+1)&1),((it+1)/2)&1);
                char* sk=staging+((it+1)&1)*2*N*D;
        wgf();
        #pragma unroll
        for(int kk=0;kk<D;kk+=32){
            if constexpr(N==64)qreg64(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
            else qreg128(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
        }
        group_commit();

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
            asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
#endif
        }else group_wait();
        update(D/C-1);
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        __syncthreads();
#endif
    }
    z[0]=quad_sum(z[0]);z[1]=quad_sum(z[1]);
    #pragma unroll
    for(int u=0;u<2;++u){
        float sigma=sqrtf(quad_sum(variance[u]))*__frcp_rn(z[u]);
        float peakWeight=fast_exp2(peak[u]-mx[u])*__frcp_rn(z[u]);
        float peakRisk=peakWeight*(D==128?.021f:.024f)*sqrtf(fmaxf(1.f,info[u].qvar));
        float est=fmaxf(sigma,peakRisk);
        if(lane%4==0 && (!Tail || rr(u)<t))repair[Tail?(block*h+hh+(row+8*u)%grp)*64+(row+8*u)/grp:(block*h+hh)*64+row+8*u]=__float2uint_rz(fminf(255.f,est*100000.f));
    }
    __syncthreads();
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && rr(u)<t)l[(Tail?hh+(row+8*u)%grp:hh)*t+rr(u)]=(mx[u]+fast_log2(z[u]))*LN2;
    #pragma unroll
    for(int j=0;j<D/16;++j){
        u32 a[4];
        #pragma unroll
        for(int i=0;i<4;++i)a[i]=packbf(acc[j*8+i*2]*rec[i%2],acc[j*8+i*2+1]*rec[i%2]);
        stblock((bf*)sm+(j/4)*4096,tid/32,lane,(j%4)*16,a);
    }
    proxyf();__syncthreads();
    if constexpr(Tail){
        for(int i=tid*8;i<min(64,(t-block*64)*grp)*D;i+=128*8){
            int r=i/D,c=i%D,rt=block*64+r/grp,ht=hh+r%grp;
            *(uint4*)(out+(size_t(rt)*h+ht)*D+c)=*(uint4*)((bf*)sm+(c/64)*4096+sw64(r,c%64));
        }
    }else if(!tid){
        #pragma unroll
        for(int j=0;j<D/64;++j)tmastore(&O,0,hh*(D/64)+j,block*64,(bf*)sm+j*4096);
        asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
    }

}
template<int D,int N,int G=1,bool Fixed=false>
__global__ __launch_bounds__(128,1) void tail_entry(const __grid_constant__ CUtensorMap O,const __grid_constant__ CUtensorMap Q,const bf* q,const bf* sink,QInfo* qi,const signed char* kv,
        const float* scales,bf* out,float* l,int t,int head_arg,int group_arg,int nt,int qt,int prefix,unsigned char* repair=nullptr){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    bool use=(t%64)>0 && (t%64)*(h/g)<=64 && G==1 && blockIdx.x<h;
    if(use)long_work<D,N,G,true>(O,Q,q,sink,qi,kv,scales,out,l,t,h,g,nt,qt,prefix,repair);
    else long_work<D,N,G,false>(O,Q,q,sink,qi,kv,scales,out,l,t,h,g,nt,qt,prefix,repair);
}
template<int D,int N,int G=1,bool Fixed=false>
__global__ __launch_bounds__(128,1) void long_attn(const __grid_constant__ CUtensorMap O,const __grid_constant__ CUtensorMap Q,const bf* q,const bf* sink,QInfo* qi,const signed char* kv,
        const float* scales,bf* out,float* l,int t,int head_arg,int group_arg,int nt,int qt,int prefix,unsigned char* repair=nullptr){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    extern __shared__ __align__(1024) char sm[];
    auto sq=sm;auto staging=sm;u32 rqa[D/32][4];
    __shared__ __align__(8) unsigned long long bars[3];
    int batch=blockIdx.x/(G*h),local=blockIdx.x%(G*h),grp=h/g;
    int gg=local/(grp*G),hh=gg*grp+local%grp;
    int block=qt-1-batch*G-(local/grp)%G,tid=threadIdx.x,lane=tid%32;
    if(block<0)return;
    QInfo info[2];
    if(!tid){binit(bars);binit(bars+1);binit(bars+2);proxyf();}
    __syncthreads();
    if(!tid && block>=prefix)bulk(staging,kv+(gg*nt)*(2*N*D),2*N*D,bars);
    if(!tid){
        expect(bars+2,128*D);
        #pragma unroll
        for(int c=0;c<D/64;++c)tmaload((bf*)(staging+2*N*D)+c*4096,&Q,0,hh*(D/64)+c,block*64,bars+2);
    }
    bwait(bars+2,0);
    encode_q_shared<D>(q,sink,rqa,qi,info,(bf*)(staging+2*N*D),block,hh,qt,t,h,g,prefix);
    if(block<prefix)return;
    proxyf();__syncthreads();
    int row=(tid/32)*16+lane/4, qr=block*64+row;
    int num=min(nt,(block*64+64+N-1)/N);
    float mx[2]={info[0].sinkmax,info[1].sinkmax},z[2]={0.25f*info[0].sinksum,0.25f*info[1].sinksum};
    float peak[2]={mx[0],mx[1]};
    float acc[D/2]={};float variance[2]={0.f,0.f};

    int score[N/2];bwait(bars,0);
    {
        char* sk=staging;
        wgf();
        #pragma unroll
        for(int kk=0;kk<D;kk+=32){
            if constexpr(N==64)qreg64(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
            else qreg128(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
        }
        group_commit();
    }
    for(int it=0;it<num;++it){
        char* sk=staging+(it&1)*2*N*D;char* sv=sk+N*D;
        if(it+1<num && !tid)bulk(staging+((it+1)&1)*2*N*D,kv+(gg*nt+it+1)*2*N*D,2*N*D,bars+((it+1)&1));
        group_wait();
        float bm[2]={-INFINITY,-INFINITY};
        float logits[N/2];
        const float* sc=scales+(gg*nt+it)*(N+2);
        #pragma unroll
        for(int j=0;j<N/8;++j){
            int col=j*8+(lane%4)*2;
            float k0=sc[col],k1=sc[col+1];
            #pragma unroll
            for(int i=0;i<4;++i){
                int u=i/2;
                float x=float(score[j*4+i])*(info[u].scale*(LOG2E/sqrtf(float(D))))*(i%2?k1:k0);
                
                logits[j*4+i]=x;
            }
        }
        if((it+1)*N>block*64){
            #pragma unroll
            for(int j=0;j<N/2;++j)if(it*N+j/4*8+(lane%4)*2+j%2>qr+(j/2%2)*8) logits[j]=-INFINITY;
        }
        #pragma unroll
        for(int j=0;j<N/2;++j)bm[j/2%2]=fmaxf(bm[j/2%2],logits[j]);
        float beta[2],zadd[2]={},energy[2]={};
        #pragma unroll
        for(int u=0;u<2;++u){
            bm[u]=fmaxf(quad_max(bm[u]),-1.e25f);peak[u]=fmaxf(peak[u],bm[u]);
        }
        if(__any_sync(~0u,bm[0]>mx[0]+16.f || bm[1]>mx[1]+16.f)){
            #pragma unroll
            for(int u=0;u<2;++u){
                float m=fmaxf(mx[u],bm[u]),factor=fast_exp2(mx[u]-m);z[u]*=factor;variance[u]*=factor*factor;mx[u]=m;
                #pragma unroll
                for(int j=0;j<D/8;++j){acc[4*j+2*u]*=factor;acc[4*j+2*u+1]*=factor;}
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)beta[u]=fast_exp2(bm[u]-mx[u]);
        u32 pr[N/32][4];
        #pragma unroll
        for(int j=0;j<N/32;++j){
            #pragma unroll
            for(int a=0;a<4;++a){
                int u=a%2, k=j*16+(a/2)*8+2*u;
                float x=fast_exp2(logits[k]-bm[u]),y=fast_exp2(logits[k+1]-bm[u]);
                float p=fast_exp2(logits[k+4]-bm[u]),q=fast_exp2(logits[k+5]-bm[u]);
                zadd[u]+=(x+y)+(p+q);energy[u]=fmaf(x,x,fmaf(y,y,fmaf(p,p,fmaf(q,q,energy[u]))));
                u32 p0=__float_as_uint(__fmaf_rn(x,255.f,12582912.f)),p1=__float_as_uint(__fmaf_rn(y,255.f,12582912.f));
                u32 p2=__float_as_uint(__fmaf_rn(p,255.f,12582912.f)),p3=__float_as_uint(__fmaf_rn(q,255.f,12582912.f));
                pr[j][a]=__byte_perm(__byte_perm(p0,p1,0x4440),__byte_perm(p2,p3,0x4440),0x5410);
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(zadd[u],beta[u],z[u]);
        #pragma unroll
        for(int u=0;u<2;++u){
            float qstep=info[u].scale,vsstep=sc[N];
            float kvRisk=sc[N+1],kstep=(D==128?.024f:.026f);
            float qk2=fmaf(qstep,qstep,kstep*kstep*info[u].qvar)*kvRisk;
            float intensity=beta[u]*beta[u]/12.f;
            variance[u]=fmaf(intensity,fmaf(energy[u],qk2+vsstep*vsstep,float(min(N,max(0,qr+8*u-it*N+1)))*(.25f/(255.f*255.f))*kvRisk),variance[u]);
        }
        float vs=sc[N]*(1.f/255);
        constexpr int C=64;
        int temp[2][C/2];
        auto update=[&](int part){
            #pragma unroll
            for(int a=0;a<C/2;++a){
                int u=a/2%2,ix=part*(C/2)+a;
                acc[ix]=fmaf(float(temp[part&1][a]),beta[u]*vs,acc[ix]);
            }
        };
        #pragma unroll
        for(int part=0;part<D/C;++part){
            int* dst=temp[part&1];wgf();
            #pragma unroll
            for(int j=0;j<N;j+=32)pv64(dst,pr[j/32],desc8(sv+j*D+part*C*16,D),j!=0);
            group_commit();
            if(part){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
                asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
#endif
                update(part-1);
            }
        }
        if(it+1<num){
                bwait(bars+((it+1)&1),((it+1)/2)&1);
                char* sk=staging+((it+1)&1)*2*N*D;
        wgf();
        #pragma unroll
        for(int kk=0;kk<D;kk+=32){
            if constexpr(N==64)qreg64(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
            else qreg128(score,rqa[kk/32],desc8(sk+kk*N,N),kk!=0);
        }
        group_commit();

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
            asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
#endif
        }else group_wait();
        update(D/C-1);
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        __syncthreads();
#endif
    }
    z[0]=quad_sum(z[0]);z[1]=quad_sum(z[1]);
    #pragma unroll
    for(int u=0;u<2;++u){
        float sigma=sqrtf(quad_sum(variance[u]))*__frcp_rn(z[u]);
        float peakWeight=fast_exp2(peak[u]-mx[u])*__frcp_rn(z[u]);
        float peakRisk=peakWeight*(D==128?.021f:.024f)*sqrtf(fmaxf(1.f,info[u].qvar));
        float est=fmaxf(sigma,peakRisk);
        if(lane%4==0)repair[(block*h+hh)*64+row+8*u]=__float2uint_rz(fminf(255.f,est*100000.f));
    }
    __syncthreads();
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && qr+8*u<t)l[hh*t+qr+8*u]=(mx[u]+fast_log2(z[u]))*LN2;
    #pragma unroll
    for(int j=0;j<D/16;++j){
        u32 a[4];
        #pragma unroll
        for(int i=0;i<4;++i)a[i]=packbf(acc[j*8+i*2]*rec[i%2],acc[j*8+i*2+1]*rec[i%2]);
        stblock((bf*)sm+(j/4)*4096,tid/32,lane,(j%4)*16,a);
    }
    proxyf();__syncthreads();
    if(!tid){
        #pragma unroll
        for(int j=0;j<D/64;++j)tmastore(&O,0,hh*(D/64)+j,block*64,(bf*)sm+j*4096);
        asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
    }

}
struct BWork {void* p=nullptr;size_t bytes=0;};
static BWork bw;

template<bool Trans> __device__ __forceinline__ void wg_bf(float* out,const u32* a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p; setp.ne.b32 p,%37,0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},{%32,%33,%34,%35},%36,p,1,1,%38;}"
      :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b),"r"(add),"n"(int(Trans)));
#else
    warp_b<64,Trans>(out,a,b,add);
#endif
}


__device__ __forceinline__ void bfss8(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p; setp.ne.b32 p,%6,0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3},%4,%5,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]):"l"(a),"l"(b),"r"(add));
#else
    warp_bss<8>(out,a,b,add);
#endif
}
__device__ __forceinline__ void bfss64(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p; setp.ne.b32 p,%34,0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]):"l"(a),"l"(b),"r"(add));
#else
    warp_bss<64>(out,a,b,add);
#endif
}
__device__ __forceinline__ unsigned long long swdesc(const void* p){
    return ((smaddr(p)&0x3ffff)>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);
}
__device__ __forceinline__ void tmaload(void* dest,const CUtensorMap* map,int x,int y,int z,unsigned long long* bar){
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3,%4}],[%5];"
        ::"r"(smaddr(dest)),"l"(map),"r"(x),"r"(y),"r"(z),"r"(smaddr(bar)):"memory");
}
__device__ __forceinline__ void expect(unsigned long long* p,int bytes){
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(smaddr(p)),"r"(bytes):"memory");
}
__device__ __forceinline__ void tmastore(const CUtensorMap* map,int x,int y,int z,const void* src){
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{%1,%2,%3}],[%4];"
                 "cp.async.bulk.commit_group;"::"l"(map),"r"(x),"r"(y),"r"(z),"r"(smaddr(src)):"memory");
}
__device__ __forceinline__ void swstore(void* ptr,int row,int col,u32 val){
    *(u32*)((bf*)ptr+sw64(row,col))=val;
}
using EncodeTMap = CUresult (CUDAAPI *)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,
            const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);
static bool encode_map(CUtensorMap& map,const void* base,int hh,int t,int f,int span=64){
    static EncodeTMap enc=nullptr;
    if(!enc)cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault);
    if(!enc)return false;
    cuuint64_t dims[3]={64,(unsigned)hh,(unsigned)t};
    cuuint64_t strides[2]={128,(unsigned long long)hh*128};
    cuuint32_t box[3]={64,(unsigned)f,(unsigned)(span/f)}, ones[3]={1,1,1};
    return enc(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)base,dims,strides,box,ones,CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}

template<int F,int MT,bool E,bool STORE,int WG=1>
__global__ __launch_bounds__(128*WG) void band_short(const __grid_constant__ CUtensorMap Q,const __grid_constant__ CUtensorMap K,
        const __grid_constant__ CUtensorMap V,const __grid_constant__ CUtensorMap O,const __grid_constant__ CUtensorMap O31,const __grid_constant__ CUtensorMap S,const bf* s,const int* cq,const int* ck,
        bf* o,float* l,int tq,int h,int g,int mq,int mk){
    extern __shared__ __align__(1024) char data[];
    bf* sq=(bf*)data;bf* sk=sq+4096*WG; bf* sv=sk+MT*4096; bf* sink=sv+MT*4096;
    __shared__ __align__(8) unsigned long long bar,vbar;
    int tid=threadIdx.x,lane=tid%32,hh=blockIdx.y*F,gg=hh/(h/g),b=blockIdx.z;
    int qs=E?b*mq:cq[b],ks=E?b*mk:ck[b];
    int nq=E?mq:cq[b+1]-qs,nk=E?mk:ck[b+1]-ks;
    int base=(MT-1)*64+blockIdx.x*(64*WG/F);
    if(base>=nq || nq!=nk || (!E && h/g<=16 && base+1==nq))return;
    int shift=(!E && h/g<=16 && nq%32==1);base+=shift;
    constexpr int tiles=MT;
    if(!tid){
        binit(&bar);binit(&vbar);proxyf();
        expect(&bar,(WG+tiles)*8192+1024);expect(&vbar,tiles*8192);
        tmaload(sink,&S,0,0,gg*8,&bar);
        tmaload(sq,&Q,0,hh,qs+base,&bar);
        #pragma unroll
        for(int i=0;i<MT;++i)if(i<tiles){
            tmaload(sk+i*4096,&K,0,gg,ks+i*64,&bar);
            tmaload(sv+i*4096,&V,0,gg,ks+i*64,&vbar);
        }
    }
    __syncthreads();bwait(&bar,0);
    float ss[4],score[MT][32];
    wgf();
    #pragma unroll
    for(int k=0;k<4;++k)bfss8(ss,swdesc(sq+(tid/128)*4096+k*16),swdesc(sink+k*16),k);
    group_commit();
    #pragma unroll
    for(int i=0;i<MT;++i)if(i<tiles){
        #pragma unroll
        for(int j=0;j<4;++j)bfss64(score[i],swdesc(sq+(tid/128)*4096+j*16),swdesc(sk+i*4096+j*16),j);
        group_commit();
    }
    group_wait();
    int r0=(tid/32)*16+lane/4;
    float mx[2]={fmaxf(ss[0],ss[1]),fmaxf(ss[2],ss[3])};
    #pragma unroll
    for(int i=0;i<MT;++i)if(i<tiles){
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2, row=base+(r0+u*8)/F, col=i*64+j/4*8+lane%4*2+j%2;
            float x=(i<MT-1 || col<=row)?score[i][j]:-INFINITY;
            mx[u]=fmaxf(mx[u],x);score[i][j]=x;
        }
    }
    bwait(&vbar,0);
    float z[2],out[32]={};
    #pragma unroll
    for(int u=0;u<2;++u){mx[u]=quad_max(mx[u]);z[u]=fast_exp2((ss[2*u]-mx[u])*(LOG2E/8))+fast_exp2((ss[2*u+1]-mx[u])*(LOG2E/8));}
    #pragma unroll
    for(int i=0;i<MT;++i)if(i<tiles){
        #pragma unroll
        for(int k=0;k<4;++k){
            u32 p[4];
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2((score[i][k*8+j*2]-mx[u])*(LOG2E/8));
                float y=fast_exp2((score[i][k*8+j*2+1]-mx[u])*(LOG2E/8));
                p[j]=packbf(x,y);z[u]+=x+y;
            }
            wgf();wg_bf<true>(out,p,swdesc(sv+i*4096+k*16*64),i+k!=0);
        }
        group_commit();
    }

    bool ts=STORE&&(base+64*WG/F<=nq || nq-base==31);
    float rec[2],lse[2];
    #pragma unroll
    for(int u=0;u<2;++u){
        float sum=quad_sum(z[u]);rec[u]=__frcp_rn(sum);lse[u]=mx[u]/8+fast_log2(sum)*LN2;
        int r=r0+u*8,row=base+r/2,oh=hh+r%2;
        if(row<nq && lane%4==0)l[oh*tq+qs+row]=lse[u];
    }
    group_wait();
    #pragma unroll
    for(int j=0;j<4;++j){
        u32 reg[4];
        #pragma unroll
        for(int i=0;i<4;++i)reg[i]=packbf(out[j*8+i*2]*rec[i%2],out[j*8+i*2+1]*rec[i%2]);
        stblock(sq,tid/32,lane,j*16,reg);
    }
    if(!ts){
        __syncthreads();
        for(int it=tid;it<64*WG*8;it+=128*WG){
            int r=it/8,c=(it%8)*8,row=base+r/F,oh=hh+r%F;
            if(row<nq)*(uint4*)(o+((qs+row)*h+oh)*64+c)=*(uint4*)(sq+sw64(r,c));
        }
    }
    if(ts){proxyf();__syncthreads();if(!tid){if(nq-base==31)tmastore(&O31,0,hh,qs+base,sq);else tmastore(&O,0,hh,qs+base,sq);asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");}}
}

template<int F,int MT,bool E,bool STORE=true,int WG=1>
static bool band_short_launch(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,bf* o,float* l,
                            int b,int tq,int tk,int h,int g,int mq,int mk){
    struct Maps{CUtensorMap q,k,v,o,S,o31;const void *sp=nullptr;const void* qptr=nullptr;const void* kptr=nullptr;const void* vptr=nullptr;const void* optr=nullptr;int tq=0,tk=0,h=0,g=0;};
    static Maps m;
    if(m.sp!=s||m.qptr!=q||m.kptr!=k||m.vptr!=v||m.optr!=o||m.tq!=tq||m.tk!=tk||m.h!=h||m.g!=g){
        if(!encode_map(m.o31,o,h,tq,2,62)||!encode_map(m.S,s,1,g*8,1,8)||!encode_map(m.q,q,h,tq,F,64*WG)||!encode_map(m.o,o,h,tq,F,64*WG)||!encode_map(m.k,k,g,tk,1)||!encode_map(m.v,v,g,tk,1))return false;
        m.sp=s;m.qptr=q;m.kptr=k;m.vptr=v;m.optr=o;m.tq=tq;m.tk=tk;m.h=h;m.g=g;
    }
    constexpr int smem=(WG+2*MT)*8192+1024;
    static bool ok=false;
    if(!ok){cudaFuncSetAttribute(band_short<F,MT,E,STORE,WG>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);ok=true;}
    band_short<F,MT,E,STORE,WG><<<dim3(min(F/WG,(mq-(MT-1)*64+64*WG/F-1)/(64*WG/F)),h/F,b),128*WG,smem>>>(m.q,m.k,m.v,m.o,m.o31,m.S,s,cq,ck,o,l,tq,h,g,mq,mk);
    return true;
}


template<int F,int MT,bool E,bool STORE,int WG=1>
__global__ __launch_bounds__(128*WG) void tma_short(const __grid_constant__ CUtensorMap Q,const __grid_constant__ CUtensorMap K,
        const __grid_constant__ CUtensorMap V,const __grid_constant__ CUtensorMap O,const bf* s,const int* cq,const int* ck,
        bf* o,float* l,int tq,int h,int g,int mq,int mk){
    extern __shared__ __align__(1024) char data[];
    bf* sq=(bf*)data;bf* sk=sq+4096*WG; bf* sv=sk+MT*4096; bf* sink=sv+MT*4096;
    __shared__ __align__(8) unsigned long long bar;
    int tid=threadIdx.x,lane=tid%32,hh=blockIdx.y*F,gg=hh/(h/g),b=blockIdx.z;
    int qs=E?b*mq:cq[b],ks=E?b*mk:ck[b];
    int nq=E?mq:cq[b+1]-qs,nk=E?mk:ck[b+1]-ks;
    int base=blockIdx.x*(64*WG/F);
    if(base>=nq || (!E && F==2 && WG==1 && nq-base<=4))return;
    int tiles=(max(0,min(nk,base+64*WG/F+nk-nq))+63)/64;
    if(!tid){
        binit(&bar);proxyf();
        expect(&bar,(WG+2*tiles)*8192);
        tmaload(sq,&Q,0,hh,qs+base,&bar);
        #pragma unroll
        for(int i=0;i<MT;++i)if(i<tiles){
            tmaload(sk+i*4096,&K,0,gg,ks+i*64,&bar);
            tmaload(sv+i*4096,&V,0,gg,ks+i*64,&bar);
        }
    }
    if(tid<64){
        int r=tid/8,c=tid%8*8;
        load16(sink+(c/8)*64+r*8,s+(gg*8+r)*64+c,16);
    }
    commit_copy();wait_copy();proxyf();__syncthreads();bwait(&bar,0);
    float ss[4],score[MT][32];
    wgf();
    #pragma unroll
    for(int k=0;k<4;++k)bfss8(ss,swdesc(sq+(tid/128)*4096+k*16),desc8(sink+k*16*8,8),k);
    group_commit();
    #pragma unroll
    for(int i=0;i<MT;++i)if(i<tiles){
        #pragma unroll
        for(int j=0;j<4;++j)bfss64(score[i],swdesc(sq+(tid/128)*4096+j*16),swdesc(sk+i*4096+j*16),j);
        group_commit();
    }
    group_wait();
    int r0=(tid/32)*16+lane/4;
    float mx[2]={fmaxf(ss[0],ss[1]),fmaxf(ss[2],ss[3])};
    #pragma unroll
    for(int i=0;i<MT;++i)if(i<tiles){
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2, row=base+(r0+u*8)/F, col=i*64+j/4*8+lane%4*2+j%2;
            float x=col<=row+nk-nq&&col<nk?score[i][j]:-INFINITY;
            mx[u]=fmaxf(mx[u],x);score[i][j]=x;
        }
    }
    float z[2],out[32]={};
    #pragma unroll
    for(int u=0;u<2;++u){mx[u]=quad_max(mx[u]);z[u]=fast_exp2((ss[2*u]-mx[u])*(LOG2E/8))+fast_exp2((ss[2*u+1]-mx[u])*(LOG2E/8));}
    #pragma unroll
    for(int i=0;i<MT;++i)if(i<tiles){
        #pragma unroll
        for(int k=0;k<4;++k){
            u32 p[4];
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2((score[i][k*8+j*2]-mx[u])*(LOG2E/8));
                float y=fast_exp2((score[i][k*8+j*2+1]-mx[u])*(LOG2E/8));
                p[j]=packbf(x,y);z[u]+=x+y;
            }
            wgf();wg_bf<true>(out,p,swdesc(sv+i*4096+k*16*64),i+k!=0);
        }
        group_commit();
    }
    group_wait();
    bool ts=STORE&&(base+64*WG/F<=nq);
    #pragma unroll
    for(int u=0;u<2;++u){
        int r=r0+u*8,row=base+r/F,oh=hh+r%F;
        float sum=quad_sum(z[u]),inv=__frcp_rn(sum);
        if(row<nq){
            #pragma unroll
            for(int c=0;c<8;++c){
                u32 y=packbf(out[c*4+u*2]*inv,out[c*4+u*2+1]*inv);
                int d=c*8+lane%4*2;
                if(ts)swstore(sq,r,d,y);else *(u32*)(o+((qs+row)*h+oh)*64+d)=y;
            }
            if(lane%4==0)l[oh*tq+qs+row]=mx[u]/8+fast_log2(sum)*LN2;
        }
    }
    if(ts){proxyf();__syncthreads();if(!tid){tmastore(&O,0,hh,qs+base,sq);asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");}}
}

template<int F,int MT,bool E,bool STORE=true,int WG=1>
static bool tma_short_launch(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,bf* o,float* l,
                            int b,int tq,int tk,int h,int g,int mq,int mk){
    struct Maps{CUtensorMap q,k,v,o;const void* qptr=nullptr;const void* kptr=nullptr;const void* vptr=nullptr;const void* optr=nullptr;int tq=0,tk=0,h=0,g=0;};
    static Maps m;
    if(m.qptr!=q||m.kptr!=k||m.vptr!=v||m.optr!=o||m.tq!=tq||m.tk!=tk||m.h!=h||m.g!=g){
        if(!encode_map(m.q,q,h,tq,F,64*WG)||!encode_map(m.o,o,h,tq,F,64*WG)||!encode_map(m.k,k,g,tk,1)||!encode_map(m.v,v,g,tk,1))return false;
        m.qptr=q;m.kptr=k;m.vptr=v;m.optr=o;m.tq=tq;m.tk=tk;m.h=h;m.g=g;
    }
    constexpr int smem=(WG+2*MT)*8192+1024;
    static bool ok=false;
    if(!ok){cudaFuncSetAttribute(tma_short<F,MT,E,STORE,WG>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);ok=true;}
    tma_short<F,MT,E,STORE,WG><<<dim3((mq+64*WG/F-1)/(64*WG/F),h/F,b),128*WG,smem>>>(m.q,m.k,m.v,m.o,s,cq,ck,o,l,tq,h,g,mq,mk);
    return true;
}


__global__ void tail64(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
        bf* out,float* l,int tq,int h,int g){
    int hh=blockIdx.x,b=blockIdx.y,gg=hh/(h/g),qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    int span=nq%32;
    if(!span || span>4)return;
    int id=threadIdx.x,lane=id%32;__shared__ float weights[264],qr[64],tmp[128],red[4];
    for(int r=nq-span;r<nq;++r){
        int stop=max(0,min(nk,r+nk-nq+1)),n=stop+8;
        if(id<64)qr[id]=float(q[((qs+r)*h+hh)*64+id]);
        __syncthreads();
        for(int chunk=0;chunk<n;chunk+=32){
            int j=chunk+id/4,c=id%4*2;
            const bf* key=j<8?s+(gg*8+j)*64:k+((ks+min(j-8,max(0,nk-1)))*g+gg)*64;
            float dot=0;
            if(j<n){
                #pragma unroll
                for(int i=0;i<8;++i){
                    float2 kv=__bfloat1622float2(*(const __nv_bfloat162*)(key+c+i*8));
                    dot=fmaf(kv.x,qr[c+i*8],fmaf(kv.y,qr[c+i*8+1],dot));
                }
            }
            dot=quad_sum(dot);
            if(id%4==0&&j<n)weights[j]=dot*(LOG2E/8);
        }
        __syncthreads();
        float mx=-INFINITY;
        for(int j=id;j<n;j+=128)mx=fmaxf(mx,weights[j]);
        for(int b=16;b;b>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,b));
        if(!lane)red[id/32]=mx;
        __syncthreads();mx=fmaxf(fmaxf(red[0],red[1]),fmaxf(red[2],red[3]));
        float z=0;for(int j=id;j<n;j+=128){float p=fast_exp2(weights[j]-mx);weights[j]=p;z+=p;}
        z=warp_sum(z);__syncthreads();
        if(!lane)red[id/32]=z;__syncthreads();
        z=(red[0]+red[1])+(red[2]+red[3]);
        int c=id%64;float y=0;
        for(int j=id/64;j<stop;j+=2)y=fmaf(weights[8+j],float(v[((ks+j)*g+gg)*64+c]),y);
        tmp[id]=y;__syncthreads();
        if(id<64)out[((qs+r)*h+hh)*64+c]=bf((tmp[c]+tmp[64+c])/z);
        if(!id)l[hh*tq+qs+r]=(mx+fast_log2(z))*LN2;
        __syncthreads();
    }
}


template<int D,bool Fixed=false> __global__ __launch_bounds__(128) void exact_prefix_double(const __grid_constant__ CUtensorMap O,const __grid_constant__ CUtensorMap Q,
        const __grid_constant__ CUtensorMap K,const __grid_constant__ CUtensorMap V,const QInfo* qi,bf* o,float* l,
        int t,int head_arg,int group_arg,int qt,int prefix,const unsigned char* repair=nullptr,int mandatory=0){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    constexpr int C=D/64;
    extern __shared__ __align__(1024) char mem[];
    bf* sq=(bf*)mem;bf* sk=sq+C*4096;bf* sv=sk+C*4096;
    __shared__ __align__(8) unsigned long long bar;
    int tid=threadIdx.x,lane=tid%32,hh=blockIdx.x%h,gg=hh/(h/g),block=prefix-1-blockIdx.x/h,base=64*block;
    if(repair && block>=mandatory && !repair[block*h+hh])return;
    int row=(tid/32)*16+lane/4;
    if(!tid){
        binit(&bar);proxyf();expect(&bar,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sq+c*4096,&Q,0,hh*C+c,base,&bar);
    }
    __syncthreads();bwait(&bar,0);
    QInfo a[2]={qi[(hh*qt+block)*64+row],qi[(hh*qt+block)*64+row+8]};
    __shared__ __align__(8) unsigned long long bars[2];
    if(!tid){binit(bars);binit(bars+1);proxyf();}
    __syncthreads();
    auto stage=[&](int idx){
        if(!tid){
            expect(bars+(idx&1),2*C*8192);
            #pragma unroll
            for(int c=0;c<C;++c){
                tmaload(sk+((idx&1)*2*C+c)*4096,&K,0,gg*C+c,idx*64,bars+(idx&1));
                tmaload(sv+((idx&1)*2*C+c)*4096,&V,0,gg*C+c,idx*64,bars+(idx&1));
            }
        }
    };
    stage(0);
    float mx[2]={a[0].sinkmax,a[1].sinkmax},z[2]={a[0].sinksum,a[1].sinksum},out[C][32]={};
    for(int it=0;it<=block;++it){
        if(it<block)stage(it+1);
        bwait(bars+(it&1),(it/2)&1);
        float logit[32];wgf();
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<4;++j)bfss64(logit,swdesc(sq+c*4096+j*16),swdesc(sk+((it&1)*2*C+c)*4096+j*16),c+j!=0);
        }
        wgw();
        float m[2]={mx[0],mx[1]},alpha[2],sum[2]={};
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2,col=it*64+j/4*8+(lane%4)*2+j%2;
            logit[j]=col<=base+row+8*u?logit[j]*(LOG2E/sqrtf(float(D))):-INFINITY;
            m[u]=fmaxf(m[u],logit[j]);
        }
        #pragma unroll
        for(int u=0;u<2;++u){m[u]=quad_max(m[u]);alpha[u]=fast_exp2(mx[u]-m[u]);mx[u]=m[u];}
        u32 p[4][4];
        #pragma unroll
        for(int k=0;k<4;++k){
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2(logit[k*8+2*j]-m[u]),y=fast_exp2(logit[k*8+2*j+1]-m[u]);
                p[k][j]=packbf(x,y);sum[u]+=x+y;
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(z[u],alpha[u],quad_sum(sum[u]));
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<32;++j)out[c][j]*=alpha[j/2%2];
            wgf();
            #pragma unroll
            for(int k=0;k<4;++k)wg_bf<true>(out[c],p[k],swdesc(sv+((it&1)*2*C+c)*4096+k*1024),1);
            group_commit();
        }
        group_wait();__syncthreads();
    }
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int c=0;c<C;++c){
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 reg[4];
            #pragma unroll
            for(int i=0;i<4;++i)reg[i]=packbf(out[c][j*8+i*2]*rec[i%2],out[c][j*8+i*2+1]*rec[i%2]);
            stblock(sq+c*4096,tid/32,lane,j*16,reg);
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && base+row+8*u<t)l[hh*t+base+row+8*u]=(mx[u]+fast_log2(z[u]))*LN2;
    proxyf();__syncthreads();if(!tid){
        #pragma unroll
        for(int c=0;c<C;++c)tmastore(&O,0,hh*C+c,base,sq+c*4096);
        asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
    }
}
template<int D,bool Fixed=false> __global__ __launch_bounds__(128) void exact_prefix(const __grid_constant__ CUtensorMap O,const __grid_constant__ CUtensorMap Q,
        const __grid_constant__ CUtensorMap K,const __grid_constant__ CUtensorMap V,const QInfo* qi,bf* o,float* l,
        int t,int head_arg,int group_arg,int qt,int prefix,const unsigned char* repair=nullptr,int mandatory=0){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    constexpr int C=D/64;
    extern __shared__ __align__(1024) char mem[];
    bf* sq=(bf*)mem;bf* sk=sq+C*4096;bf* sv=sk+C*4096;
    __shared__ __align__(8) unsigned long long bar;
    int tid=threadIdx.x,lane=tid%32,hh=blockIdx.x%h,gg=hh/(h/g),block=prefix-1-blockIdx.x/h,base=64*block;
    if(repair && block>=mandatory && !repair[block*h+hh])return;
    int row=(tid/32)*16+lane/4;
    if(!tid){
        binit(&bar);proxyf();expect(&bar,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sq+c*4096,&Q,0,hh*C+c,base,&bar);
    }
    __syncthreads();bwait(&bar,0);
    QInfo a[2]={qi[(hh*qt+block)*64+row],qi[(hh*qt+block)*64+row+8]};
    __shared__ __align__(8) unsigned long long bk,bv;
    if(!tid){binit(&bk);binit(&bv);proxyf();}
    __syncthreads();
    auto stagek=[&](int idx){if(!tid){
        expect(&bk,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sk+c*4096,&K,0,gg*C+c,idx*64,&bk);
    }};
    auto stagev=[&](int idx){if(!tid){
        expect(&bv,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sv+c*4096,&V,0,gg*C+c,idx*64,&bv);
    }};
    stagek(0);stagev(0);
    float mx[2]={a[0].sinkmax,a[1].sinkmax},z[2]={a[0].sinksum,a[1].sinksum},out[C][32]={};
    for(int it=0;it<=block;++it){
        bwait(&bk,it&1);
        float logit[32];wgf();
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<4;++j)bfss64(logit,swdesc(sq+c*4096+j*16),swdesc(sk+c*4096+j*16),c+j!=0);
        }
        wgw();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        __syncthreads();
#endif
        if(it<block)stagek(it+1);
        float m[2]={mx[0],mx[1]},alpha[2],sum[2]={};
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2,col=it*64+j/4*8+(lane%4)*2+j%2;
            logit[j]=col<=base+row+8*u?logit[j]*(LOG2E/sqrtf(float(D))):-INFINITY;
            m[u]=fmaxf(m[u],logit[j]);
        }
        #pragma unroll
        for(int u=0;u<2;++u){m[u]=quad_max(m[u]);alpha[u]=fast_exp2(mx[u]-m[u]);mx[u]=m[u];}
        u32 p[4][4];
        #pragma unroll
        for(int k=0;k<4;++k){
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2(logit[k*8+2*j]-m[u]),y=fast_exp2(logit[k*8+2*j+1]-m[u]);
                p[k][j]=packbf(x,y);sum[u]+=x+y;
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(z[u],alpha[u],quad_sum(sum[u]));
        bwait(&bv,it&1);
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<32;++j)out[c][j]*=alpha[j/2%2];
            wgf();
            #pragma unroll
            for(int k=0;k<4;++k)wg_bf<true>(out[c],p[k],swdesc(sv+c*4096+k*1024),1);
            group_commit();
        }
        group_wait();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        __syncthreads();
#endif
        if(it<block)stagev(it+1);
    }
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int c=0;c<C;++c){
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 reg[4];
            #pragma unroll
            for(int i=0;i<4;++i)reg[i]=packbf(out[c][j*8+i*2]*rec[i%2],out[c][j*8+i*2+1]*rec[i%2]);
            stblock(sq+c*4096,tid/32,lane,j*16,reg);
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && base+row+8*u<t)l[hh*t+base+row+8*u]=(mx[u]+fast_log2(z[u]))*LN2;
    proxyf();__syncthreads();if(!tid){
        #pragma unroll
        for(int c=0;c<C;++c)tmastore(&O,0,hh*C+c,base,sq+c*4096);
        asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
    }
}
template<int D> static const CUtensorMap& outmap(bf*,int,int);
template<int D,bool Fixed=false>
static void correct_prefix(const bf* q,const bf* k,const bf* v,const QInfo* qi,bf* o,float* l,int t,int h,int g,int rows,const unsigned char* repair=nullptr,int mandatory=0){
    struct Maps{CUtensorMap q,k,v;const void* a=nullptr;const void* b=nullptr;const void* c=nullptr;int t=0,h=0,g=0;};
    static Maps m;
    if(q!=m.a||k!=m.b||v!=m.c||m.t!=t||m.h!=h||m.g!=g){
        encode_map(m.q,q,h*(D/64),t,1);encode_map(m.k,k,g*(D/64),t,1);encode_map(m.v,v,g*(D/64),t,1);
        m.a=q;m.b=k;m.c=v;m.t=t;m.h=h;m.g=g;
    }
    constexpr int mem=(D==128?5:3)*(D/64)*8192;static bool init=false;if(!init){cudaFuncSetAttribute(D==128?exact_prefix_double<D,Fixed>:exact_prefix<D,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,mem);init=true;}
    int qt=(t+63)/64,pt=(min(t,rows)+63)/64;
    if constexpr(D==128)exact_prefix_double<D,Fixed><<<pt*h,128,mem>>>(outmap<D>(o,h,t),m.q,m.k,m.v,qi,o,l,t,h,g,qt,pt,repair,mandatory);else exact_prefix<D,Fixed><<<pt*h,128,mem>>>(outmap<D>(o,h,t),m.q,m.k,m.v,qi,o,l,t,h,g,qt,pt,repair,mandatory);
}


template<int D,int N,bool Fixed=false> __global__ void bucket_rows(const QInfo* qi,const float* scales,const unsigned char* flags,int* counts,unsigned short* ids,int t,int head_arg,int group_arg,int qt,int prefix){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    int bucket=blockIdx.x/g,gg=blockIdx.x%g,grp=h/g,tid=threadIdx.x,lane=tid%32,start=(prefix+bucket*8)*64;
    if(!blockIdx.x&&!tid)counts[gridDim.x]=0;
    __shared__ unsigned count;
    if(!tid)count=0;
    __syncthreads();
    int nt=(t+N-1)/N,limit=min(nt,(start+8*64+N-1)/N);
    float risk=1.f;
    for(int i=tid;i<limit;i+=128)risk=fmaxf(risk,scales[(gg*nt+i)*(N+2)+N+1]);
    for(int j=16;j;j>>=1)risk=fmaxf(risk,__shfl_xor_sync(~0u,risk,j));
    __shared__ float factors[4];if(!lane)factors[tid/32]=risk;
    __syncthreads();risk=fmaxf(fmaxf(factors[0],factors[1]),fmaxf(factors[2],factors[3]));
    __shared__ int rowcounts[4];
    int w=tid/32,n=8*64*grp/4,work=0;
    for(int idx=lane;idx<n;idx+=32){
        int i=w*n+idx,r=start+i/grp,hh=gg*grp+i%grp;
        bool yes=r<t && flags[((r/64)*h+hh)*64+r%64]>=84.f/sqrtf(risk);
        work+=__popc(__ballot_sync(~0u,yes));
    }
    if(!lane)rowcounts[w]=work;__syncthreads();
    if(!tid)counts[blockIdx.x]=rowcounts[0]+rowcounts[1]+rowcounts[2]+rowcounts[3];
    int off=0;for(int j=0;j<w;j++)off+=rowcounts[j];
    for(int idx=lane;idx<n;idx+=32){
        int i=w*n+idx,r=start+i/grp,hh=gg*grp+i%grp;
        bool yes=r<t && flags[((r/64)*h+hh)*64+r%64]>=84.f/sqrtf(risk);
        unsigned votes=__ballot_sync(~0u,yes);
        if(yes)ids[size_t(blockIdx.x)*8*64*grp+off+__popc(votes&((1u<<lane)-1))]=i;
        off+=__popc(votes);
    }

}
template<int D> __global__ __launch_bounds__(128) void sparse_exact_double(const bf* q,
        const __grid_constant__ CUtensorMap K,const __grid_constant__ CUtensorMap V,const QInfo* qi,bf* o,float* l,
        int t,int h,int g,int qt,int prefix,const int* counts,const unsigned short* allids){
    constexpr int C=D/64;
    extern __shared__ __align__(1024) char mem[];
    bf* sq=(bf*)mem;bf* sk=sq+C*4096;bf* sv=sk+C*4096;
    __shared__ __align__(8) unsigned long long bar;
    int tid=threadIdx.x,lane=tid%32,grp=h/g,ntiles=8*grp;
    int bucket=(qt-prefix+8-1)/8-1-int(blockIdx.x/(g*ntiles));
    int gg=blockIdx.x/ntiles%g,iy=bucket*g+gg,tile=(blockIdx.x%ntiles)*64,count=counts[iy];
    if(tile>=count)return;
    int base=(prefix+bucket*8)*64;
    const unsigned short* ids=allids+size_t(iy)*8*64*grp;
    int block=(base+ids[min(tile+63,count-1)]/grp)/64;
    int row=(tid/32)*16+lane/4;
    for(int i=tid*8;i<64*D;i+=128*8){
        int r=i/D,c=i%D;
        int ix=ids[tile+r<count?tile+r:tile],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(sq+(c/64)*4096+sw64(r,c%64))=*(const uint4*)(q+(qr*h+hh)*D+c);
    }
    int ix[2]={ids[tile+row<count?tile+row:tile],ids[tile+row+8<count?tile+row+8:tile]};
    int real[2]={base+ix[0]/grp,base+ix[1]/grp},head[2]={gg*grp+ix[0]%grp,gg*grp+ix[1]%grp};
    QInfo a[2]={qi[head[0]*qt*64+real[0]],qi[head[1]*qt*64+real[1]]};
    if(!tid)binit(&bar);proxyf();__syncthreads();
    __shared__ __align__(8) unsigned long long bars[2];
    if(!tid){binit(bars);binit(bars+1);proxyf();}
    __syncthreads();
    auto stage=[&](int idx){
        if(!tid){
            expect(bars+(idx&1),2*C*8192);
            #pragma unroll
            for(int c=0;c<C;++c){
                tmaload(sk+((idx&1)*2*C+c)*4096,&K,0,gg*C+c,idx*64,bars+(idx&1));
                tmaload(sv+((idx&1)*2*C+c)*4096,&V,0,gg*C+c,idx*64,bars+(idx&1));
            }
        }
    };
    stage(0);
    float mx[2]={a[0].sinkmax,a[1].sinkmax},z[2]={a[0].sinksum,a[1].sinksum},out[C][32]={};
    for(int it=0;it<=block;++it){
        if(it<block)stage(it+1);
        bwait(bars+(it&1),(it/2)&1);
        float logit[32];wgf();
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<4;++j)bfss64(logit,swdesc(sq+c*4096+j*16),swdesc(sk+((it&1)*2*C+c)*4096+j*16),c+j!=0);
        }
        wgw();
        float m[2]={mx[0],mx[1]},alpha[2],sum[2]={};
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2,col=it*64+j/4*8+(lane%4)*2+j%2;
            logit[j]=col<=real[u]?logit[j]*(LOG2E/sqrtf(float(D))):-INFINITY;
            m[u]=fmaxf(m[u],logit[j]);
        }
        #pragma unroll
        for(int u=0;u<2;++u){m[u]=quad_max(m[u]);alpha[u]=fast_exp2(mx[u]-m[u]);mx[u]=m[u];}
        u32 p[4][4];
        #pragma unroll
        for(int k=0;k<4;++k){
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2(logit[k*8+2*j]-m[u]),y=fast_exp2(logit[k*8+2*j+1]-m[u]);
                p[k][j]=packbf(x,y);sum[u]+=x+y;
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(z[u],alpha[u],quad_sum(sum[u]));
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<32;++j)out[c][j]*=alpha[j/2%2];
            wgf();
            #pragma unroll
            for(int k=0;k<4;++k)wg_bf<true>(out[c],p[k],swdesc(sv+((it&1)*2*C+c)*4096+k*1024),1);
            group_commit();
        }
        group_wait();__syncthreads();
    }
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int c=0;c<C;++c){
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 reg[4];
            #pragma unroll
            for(int i=0;i<4;++i)reg[i]=packbf(out[c][j*8+i*2]*rec[i%2],out[c][j*8+i*2+1]*rec[i%2]);
            stblock(sq+c*4096,tid/32,lane,j*16,reg);
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && tile+row+8*u<count)l[head[u]*t+real[u]]=(mx[u]+fast_log2(z[u]))*LN2;
    __syncthreads();
    for(int i=tid*8;i<min(64,int(count)-tile)*D;i+=128*8){
        int r=i/D,c=i%D,ix=ids[tile+r],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(o+(qr*h+hh)*D+c)=*(uint4*)(sq+(c/64)*4096+sw64(r,c%64));
    }

}
template<int D> __global__ __launch_bounds__(128) void sparse_exact(const bf* q,
        const __grid_constant__ CUtensorMap K,const __grid_constant__ CUtensorMap V,const QInfo* qi,bf* o,float* l,
        int t,int h,int g,int qt,int prefix,const int* counts,const unsigned short* allids){
    constexpr int C=D/64;
    extern __shared__ __align__(1024) char mem[];
    bf* sq=(bf*)mem;bf* sk=sq+C*4096;bf* sv=sk+C*4096;
    __shared__ __align__(8) unsigned long long bar;
    int tid=threadIdx.x,lane=tid%32,grp=h/g,ntiles=8*grp;
    int bucket=(qt-prefix+8-1)/8-1-int(blockIdx.x/(g*ntiles));
    int gg=blockIdx.x/ntiles%g,iy=bucket*g+gg,tile=(blockIdx.x%ntiles)*64,count=counts[iy];
    if(tile>=count)return;
    int base=(prefix+bucket*8)*64;
    const unsigned short* ids=allids+size_t(iy)*8*64*grp;
    int block=(base+ids[min(tile+63,count-1)]/grp)/64;
    int row=(tid/32)*16+lane/4;
    for(int i=tid*8;i<64*D;i+=128*8){
        int r=i/D,c=i%D;
        int ix=ids[tile+r<count?tile+r:tile],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(sq+(c/64)*4096+sw64(r,c%64))=*(const uint4*)(q+(qr*h+hh)*D+c);
    }
    int ix[2]={ids[tile+row<count?tile+row:tile],ids[tile+row+8<count?tile+row+8:tile]};
    int real[2]={base+ix[0]/grp,base+ix[1]/grp},head[2]={gg*grp+ix[0]%grp,gg*grp+ix[1]%grp};
    QInfo a[2]={qi[head[0]*qt*64+real[0]],qi[head[1]*qt*64+real[1]]};
    if(!tid)binit(&bar);proxyf();__syncthreads();
    __shared__ __align__(8) unsigned long long bk,bv;
    if(!tid){binit(&bk);binit(&bv);proxyf();}
    __syncthreads();
    auto stagek=[&](int idx){if(!tid){
        expect(&bk,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sk+c*4096,&K,0,gg*C+c,idx*64,&bk);
    }};
    auto stagev=[&](int idx){if(!tid){
        expect(&bv,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sv+c*4096,&V,0,gg*C+c,idx*64,&bv);
    }};
    stagek(0);stagev(0);
    float mx[2]={a[0].sinkmax,a[1].sinkmax},z[2]={a[0].sinksum,a[1].sinksum},out[C][32]={};
    for(int it=0;it<=block;++it){
        bwait(&bk,it&1);
        float logit[32];wgf();
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<4;++j)bfss64(logit,swdesc(sq+c*4096+j*16),swdesc(sk+c*4096+j*16),c+j!=0);
        }
        wgw();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        __syncthreads();
#endif
        if(it<block)stagek(it+1);
        float m[2]={mx[0],mx[1]},alpha[2],sum[2]={};
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2,col=it*64+j/4*8+(lane%4)*2+j%2;
            logit[j]=col<=real[u]?logit[j]*(LOG2E/sqrtf(float(D))):-INFINITY;
            m[u]=fmaxf(m[u],logit[j]);
        }
        #pragma unroll
        for(int u=0;u<2;++u){m[u]=quad_max(m[u]);alpha[u]=fast_exp2(mx[u]-m[u]);mx[u]=m[u];}
        u32 p[4][4];
        #pragma unroll
        for(int k=0;k<4;++k){
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2(logit[k*8+2*j]-m[u]),y=fast_exp2(logit[k*8+2*j+1]-m[u]);
                p[k][j]=packbf(x,y);sum[u]+=x+y;
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(z[u],alpha[u],quad_sum(sum[u]));
        bwait(&bv,it&1);
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<32;++j)out[c][j]*=alpha[j/2%2];
            wgf();
            #pragma unroll
            for(int k=0;k<4;++k)wg_bf<true>(out[c],p[k],swdesc(sv+c*4096+k*1024),1);
            group_commit();
        }
        group_wait();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        __syncthreads();
#endif
        if(it<block)stagev(it+1);
    }
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int c=0;c<C;++c){
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 reg[4];
            #pragma unroll
            for(int i=0;i<4;++i)reg[i]=packbf(out[c][j*8+i*2]*rec[i%2],out[c][j*8+i*2+1]*rec[i%2]);
            stblock(sq+c*4096,tid/32,lane,j*16,reg);
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && tile+row+8*u<count)l[head[u]*t+real[u]]=(mx[u]+fast_log2(z[u]))*LN2;
    __syncthreads();
    for(int i=tid*8;i<min(64,int(count)-tile)*D;i+=128*8){
        int r=i/D,c=i%D,ix=ids[tile+r],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(o+(qr*h+hh)*D+c)=*(uint4*)(sq+(c/64)*4096+sw64(r,c%64));
    }

}
template<int D> __device__ __forceinline__ void sparse_leaf(const bf* q,
        const CUtensorMap& K,const CUtensorMap& V,const QInfo* qi,bf* o,float* l,
        int t,int h,int g,int qt,int prefix,const int* counts,const unsigned short* allids,int bucket,int gg,int tile,int count){
    constexpr int C=D/64;
    extern __shared__ __align__(1024) char mem[];
    constexpr int W=2;int wg=threadIdx.x/128;bf* sq=(bf*)mem;bf* sk=sq+(1+2*wg)*C*4096;bf* sv=sk+C*4096;
    __shared__ __align__(8) unsigned long long bar;
    int tid=threadIdx.x%128,lane=tid%32,grp=h/g,ntiles=8*grp;
    int iy=bucket*g+gg;
    int base=(prefix+bucket*8)*64;
    const unsigned short* ids=allids+size_t(iy)*8*64*grp;
    int block=(base+ids[min(tile+63,count-1)]/grp)/64;
    int row=(tid/32)*16+lane/4;
    for(int i=threadIdx.x*8;i<64*D;i+=128*W*8){
        int r=i/D,c=i%D;
        int ix=ids[tile+r<count?tile+r:tile],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(sq+(c/64)*4096+sw64(r,c%64))=*(const uint4*)(q+(qr*h+hh)*D+c);
    }
    int ix[2]={ids[tile+row<count?tile+row:tile],ids[tile+row+8<count?tile+row+8:tile]};
    int real[2]={base+ix[0]/grp,base+ix[1]/grp},head[2]={gg*grp+ix[0]%grp,gg*grp+ix[1]%grp};
    QInfo a[2]={qi[head[0]*qt*64+real[0]],qi[head[1]*qt*64+real[1]]};
    proxyf();__syncthreads();
    __shared__ __align__(8) unsigned long long bks[W],bvs[W];auto& bk=bks[wg];auto& bv=bvs[wg];
    if(!tid){binit(&bk);binit(&bv);proxyf();}
    __syncthreads();
    auto stagek=[&](int idx){if(!tid){
        expect(&bk,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sk+c*4096,&K,0,gg*C+c,idx*64,&bk);
    }};
    auto stagev=[&](int idx){if(!tid){
        expect(&bv,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sv+c*4096,&V,0,gg*C+c,idx*64,&bv);
    }};
    int first=(block+1)*wg/W,stop=(block+1)*(wg+1)/W;stagek(first);stagev(first);
    float mx[2]={a[0].sinkmax,a[1].sinkmax},z[2]={a[0].sinksum,a[1].sinksum},out[C][32]={};
    if(wg)z[0]=z[1]=0.f;
    for(int it=first;it<stop;++it){
        bwait(&bk,(it-first)&1);
        float logit[32];wgf();
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<4;++j)bfss64(logit,swdesc(sq+c*4096+j*16),swdesc(sk+c*4096+j*16),c+j!=0);
        }
        wgw();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("bar.sync %0,128;"::"r"(wg+1):"memory");
#endif
        if(it+1<stop)stagek(it+1);
        float m[2]={mx[0],mx[1]},alpha[2],sum[2]={};
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2,col=it*64+j/4*8+(lane%4)*2+j%2;
            logit[j]=col<=real[u]?logit[j]*(LOG2E/sqrtf(float(D))):-INFINITY;
            m[u]=fmaxf(m[u],logit[j]);
        }
        #pragma unroll
        for(int u=0;u<2;++u){m[u]=quad_max(m[u]);alpha[u]=fast_exp2(mx[u]-m[u]);mx[u]=m[u];}
        u32 p[4][4];
        #pragma unroll
        for(int k=0;k<4;++k){
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2(logit[k*8+2*j]-m[u]),y=fast_exp2(logit[k*8+2*j+1]-m[u]);
                p[k][j]=packbf(x,y);sum[u]+=x+y;
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(z[u],alpha[u],quad_sum(sum[u]));
        bwait(&bv,(it-first)&1);
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<32;++j)out[c][j]*=alpha[j/2%2];
            wgf();
            #pragma unroll
            for(int k=0;k<4;++k)wg_bf<true>(out[c],p[k],swdesc(sv+c*4096+k*1024),1);
            group_commit();
        }
        group_wait();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("bar.sync %0,128;"::"r"(wg+1):"memory");
#endif
        if(it+1<stop)stagev(it+1);
    }
    __syncthreads();
    __shared__ float shared_m[W][64],shared_z[W][64];
    float* parts=(float*)(sq+C*4096);
    #pragma unroll
    for(int u=0;u<2;u++)if(lane%4==0){shared_m[wg][row+8*u]=mx[u];shared_z[wg][row+8*u]=z[u];}
    if(wg){
        #pragma unroll
        for(int c=0;c<C;c++){
            #pragma unroll
            for(int j=0;j<32;j++)parts[(wg-1)*64*D+(c*32+j)*128+tid]=out[c][j];
        }
    }
    __syncthreads();if(wg)return;
    #pragma unroll
    for(int u=0;u<2;u++){
        int r=row+8*u;
        #pragma unroll
        for(int p=1;p<W;p++)mx[u]=fmaxf(mx[u],shared_m[p][r]);
        float factor[W];z[u]=0.f;
        #pragma unroll
        for(int p=0;p<W;p++){factor[p]=fast_exp2(shared_m[p][r]-mx[u]);z[u]=fmaf(shared_z[p][r],factor[p],z[u]);}
        #pragma unroll
        for(int c=0;c<C;c++){
            #pragma unroll
            for(int n=0;n<16;n++){int j=n/2*4+2*u+n%2;float v=out[c][j]*factor[0];
                #pragma unroll
                for(int p=1;p<W;p++)v=fmaf(parts[(p-1)*64*D+(c*32+j)*128+tid],factor[p],v);
                out[c][j]=v;
            }
        }
    }
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int c=0;c<C;++c){
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 reg[4];
            #pragma unroll
            for(int i=0;i<4;++i)reg[i]=packbf(out[c][j*8+i*2]*rec[i%2],out[c][j*8+i*2+1]*rec[i%2]);
            stblock(sq+c*4096,tid/32,lane,j*16,reg);
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && tile+row+8*u<count)l[head[u]*t+real[u]]=(mx[u]+fast_log2(z[u]))*LN2;
    asm volatile("bar.sync %0,128;"::"r"(wg+1):"memory");
    for(int i=tid*8;i<min(64,int(count)-tile)*D;i+=128*8){
        int r=i/D,c=i%D,ix=ids[tile+r],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(o+(qr*h+hh)*D+c)=*(uint4*)(sq+(c/64)*4096+sw64(r,c%64));
    }

}

template<int D,bool Fixed=false> __global__ __launch_bounds__(256) void sparse_queue(const bf* q,const __grid_constant__ CUtensorMap K,
    const __grid_constant__ CUtensorMap V,const QInfo* qi,bf* o,float* l,int t,int head_arg,int group_arg,int qt,int prefix,int* counts,const unsigned short* ids){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    int groups=(qt-prefix+7)/8*g,id=threadIdx.x,lan=id&31,w=id/32;
    __shared__ int ends[256],warp_sum8[8],next;
    int n=id<groups?(counts[groups-id-1]+63)/64:0;
    for(int dist=1;dist<32;dist*=2){int p=__shfl_up_sync(~0u,n,dist);if(lan>=dist)n+=p;}
    if(lan==31)warp_sum8[w]=n;
    __syncthreads();
    int base=0;
    #pragma unroll
    for(int j=0;j<8;++j)if(j<w)base+=warp_sum8[j];
    ends[id]=n+base;
    __syncthreads();
    int pos=blockIdx.x,total=ends[groups-1],wave=0;
    while(pos<total){
        int lo=0,hi=groups-1;
        while(lo<hi){int m=(lo+hi)/2;if(ends[m]<=pos)lo=m+1;else hi=m;}
        int group=groups-1-lo,tile=(pos-(lo?ends[lo-1]:0))*64;
        sparse_leaf<D>(q,K,V,qi,o,l,t,h,g,qt,prefix,counts,ids,group/g,group%g,tile,counts[group]);
        __syncthreads();
        if(!id)next=gridDim.x+atomicAdd(counts+groups,1);__syncthreads();pos=next;
    }
}
template<int D,bool Fixed=false> __global__ __launch_bounds__(256) void sparse_team(const bf* q,
        const __grid_constant__ CUtensorMap K,const __grid_constant__ CUtensorMap V,const QInfo* qi,bf* o,float* l,
        int t,int head_arg,int group_arg,int qt,int prefix,const int* counts,const unsigned short* allids){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    constexpr int C=D/64;
    extern __shared__ __align__(1024) char mem[];
    constexpr int W=2;int wg=threadIdx.x/128;bf* sq=(bf*)mem;bf* sk=sq+(1+2*wg)*C*4096;bf* sv=sk+C*4096;
    __shared__ __align__(8) unsigned long long bar;
    int tid=threadIdx.x%128,lane=tid%32,grp=h/g,ntiles=8*grp;
    int bucket=(qt-prefix+8-1)/8-1-int(blockIdx.x/(g*ntiles));
    int gg=blockIdx.x/ntiles%g,iy=bucket*g+gg,tile=(blockIdx.x%ntiles)*64,count=counts[iy];
    if(tile>=count)return;
    int base=(prefix+bucket*8)*64;
    const unsigned short* ids=allids+size_t(iy)*8*64*grp;
    int block=(base+ids[min(tile+63,count-1)]/grp)/64;
    int row=(tid/32)*16+lane/4;
    for(int i=threadIdx.x*8;i<64*D;i+=128*W*8){
        int r=i/D,c=i%D;
        int ix=ids[tile+r<count?tile+r:tile],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(sq+(c/64)*4096+sw64(r,c%64))=*(const uint4*)(q+(qr*h+hh)*D+c);
    }
    int ix[2]={ids[tile+row<count?tile+row:tile],ids[tile+row+8<count?tile+row+8:tile]};
    int real[2]={base+ix[0]/grp,base+ix[1]/grp},head[2]={gg*grp+ix[0]%grp,gg*grp+ix[1]%grp};
    QInfo a[2]={qi[head[0]*qt*64+real[0]],qi[head[1]*qt*64+real[1]]};
    proxyf();__syncthreads();
    __shared__ __align__(8) unsigned long long bks[W],bvs[W];auto& bk=bks[wg];auto& bv=bvs[wg];
    if(!tid){binit(&bk);binit(&bv);proxyf();}
    __syncthreads();
    auto stagek=[&](int idx){if(!tid){
        expect(&bk,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sk+c*4096,&K,0,gg*C+c,idx*64,&bk);
    }};
    auto stagev=[&](int idx){if(!tid){
        expect(&bv,C*8192);
        #pragma unroll
        for(int c=0;c<C;++c)tmaload(sv+c*4096,&V,0,gg*C+c,idx*64,&bv);
    }};
    int first=(block+1)*wg/W,stop=(block+1)*(wg+1)/W;stagek(first);stagev(first);
    float mx[2]={a[0].sinkmax,a[1].sinkmax},z[2]={a[0].sinksum,a[1].sinksum},out[C][32]={};
    if(wg)z[0]=z[1]=0.f;
    for(int it=first;it<stop;++it){
        bwait(&bk,(it-first)&1);
        float logit[32];wgf();
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<4;++j)bfss64(logit,swdesc(sq+c*4096+j*16),swdesc(sk+c*4096+j*16),c+j!=0);
        }
        wgw();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("bar.sync %0,128;"::"r"(wg+1):"memory");
#endif
        if(it+1<stop)stagek(it+1);
        float m[2]={mx[0],mx[1]},alpha[2],sum[2]={};
        #pragma unroll
        for(int j=0;j<32;++j){
            int u=j/2%2,col=it*64+j/4*8+(lane%4)*2+j%2;
            logit[j]=col<=real[u]?logit[j]*(LOG2E/sqrtf(float(D))):-INFINITY;
            m[u]=fmaxf(m[u],logit[j]);
        }
        #pragma unroll
        for(int u=0;u<2;++u){m[u]=quad_max(m[u]);alpha[u]=fast_exp2(mx[u]-m[u]);mx[u]=m[u];}
        u32 p[4][4];
        #pragma unroll
        for(int k=0;k<4;++k){
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2(logit[k*8+2*j]-m[u]),y=fast_exp2(logit[k*8+2*j+1]-m[u]);
                p[k][j]=packbf(x,y);sum[u]+=x+y;
            }
        }
        #pragma unroll
        for(int u=0;u<2;++u)z[u]=fmaf(z[u],alpha[u],quad_sum(sum[u]));
        bwait(&bv,(it-first)&1);
        #pragma unroll
        for(int c=0;c<C;++c){
            #pragma unroll
            for(int j=0;j<32;++j)out[c][j]*=alpha[j/2%2];
            wgf();
            #pragma unroll
            for(int k=0;k<4;++k)wg_bf<true>(out[c],p[k],swdesc(sv+c*4096+k*1024),1);
            group_commit();
        }
        group_wait();
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("bar.sync %0,128;"::"r"(wg+1):"memory");
#endif
        if(it+1<stop)stagev(it+1);
    }
    __syncthreads();
    __shared__ float shared_m[W][64],shared_z[W][64];
    float* parts=(float*)(sq+C*4096);
    #pragma unroll
    for(int u=0;u<2;u++)if(lane%4==0){shared_m[wg][row+8*u]=mx[u];shared_z[wg][row+8*u]=z[u];}
    if(wg){
        #pragma unroll
        for(int c=0;c<C;c++){
            #pragma unroll
            for(int j=0;j<32;j++)parts[(wg-1)*64*D+(c*32+j)*128+tid]=out[c][j];
        }
    }
    __syncthreads();if(wg)return;
    #pragma unroll
    for(int u=0;u<2;u++){
        int r=row+8*u;
        #pragma unroll
        for(int p=1;p<W;p++)mx[u]=fmaxf(mx[u],shared_m[p][r]);
        float factor[W];z[u]=0.f;
        #pragma unroll
        for(int p=0;p<W;p++){factor[p]=fast_exp2(shared_m[p][r]-mx[u]);z[u]=fmaf(shared_z[p][r],factor[p],z[u]);}
        #pragma unroll
        for(int c=0;c<C;c++){
            #pragma unroll
            for(int n=0;n<16;n++){int j=n/2*4+2*u+n%2;float v=out[c][j]*factor[0];
                #pragma unroll
                for(int p=1;p<W;p++)v=fmaf(parts[(p-1)*64*D+(c*32+j)*128+tid],factor[p],v);
                out[c][j]=v;
            }
        }
    }
    float rec[2]={__frcp_rn(z[0]),__frcp_rn(z[1])};
    #pragma unroll
    for(int c=0;c<C;++c){
        #pragma unroll
        for(int j=0;j<4;++j){
            u32 reg[4];
            #pragma unroll
            for(int i=0;i<4;++i)reg[i]=packbf(out[c][j*8+i*2]*rec[i%2],out[c][j*8+i*2+1]*rec[i%2]);
            stblock(sq+c*4096,tid/32,lane,j*16,reg);
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u)if(lane%4==0 && tile+row+8*u<count)l[head[u]*t+real[u]]=(mx[u]+fast_log2(z[u]))*LN2;
    asm volatile("bar.sync %0,128;"::"r"(wg+1):"memory");
    for(int i=tid*8;i<min(64,int(count)-tile)*D;i+=128*8){
        int r=i/D,c=i%D,ix=ids[tile+r],hh=gg*grp+ix%grp,qr=base+ix/grp;
        *(uint4*)(o+(qr*h+hh)*D+c)=*(uint4*)(sq+(c/64)*4096+sw64(r,c%64));
    }

}
template<int D> static const CUtensorMap& outmap(bf* o,int h,int t){
    struct Store{CUtensorMap o;bf* ptr=nullptr;int h=0,t=0;};static Store m;
    if(m.ptr!=o||m.h!=h||m.t!=t){encode_map(m.o,o,h*(D/64),t,1);m.ptr=o;m.h=h;m.t=t;}
    return m.o;
}
template<int D,int N,int G=1,bool Fixed=false>
static void mixed_long(const bf* q,const bf* k,const bf* v,const bf* s,bf* o,float* l,int t,int h,int g){
    int qt=(t+63)/64,nt=(t+N-1)/N,prefix=min(qt,D==256?9:7);
    size_t qb=size_t(h)*qt*64*D,kb=size_t(g)*nt*N*D*2,ib=size_t(h)*qt*64*sizeof(QInfo);
    size_t meta=size_t(g)*nt*(N+2)*sizeof(float);
    int nb=(qt-prefix+8-1)/8;size_t fb=size_t(qt)*h*64,cb=(size_t(nb)*g+1)*sizeof(int);
    size_t bytes=qb+kb+ib+meta+fb+cb+size_t(nb)*8*64*h*sizeof(unsigned short);
    if(bw.bytes<bytes){if(bw.p)cudaFree(bw.p);cudaMalloc(&bw.p,bytes);bw.bytes=bytes;}
    auto qbuf=(signed char*)bw.p;auto kv=qbuf+qb;auto info=(QInfo*)(kv+kb);auto scales=(float*)((char*)info+ib);
    auto repair=(unsigned char*)scales+meta;
    if(qt<=prefix)pack_q<D,Fixed><<<dim3(h,qt),128>>>(q,s,qbuf,info,t,h,g);
    if(qt>prefix){
        pack_kv<D,N><<<dim3(g,nt),256>>>(k,v,kv,scales,t,g);
        constexpr int mem=4*N*D;

        struct Input{CUtensorMap m;const bf* ptr=nullptr;int h=0,t=0;};static Input qm;
        if(qm.ptr!=q||qm.h!=h||qm.t!=t){encode_map(qm.m,q,h*(D/64),t,1);qm.ptr=q;qm.h=h;qm.t=t;}
        if(G==1 && t%64 && (t%64)*(h/g)<=64){
            static bool attr=false;if(!attr){cudaFuncSetAttribute(tail_entry<D,N,G,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,mem);attr=true;}
            tail_entry<D,N,G,Fixed><<<((qt+G-1)/G)*G*h,128,mem>>>(outmap<D>(o,h,t),qm.m,q,s,info,kv,scales,o,l,t,h,g,nt,qt,prefix,repair);
        }else{
            static bool attr=false;if(!attr){cudaFuncSetAttribute(long_attn<D,N,G,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,mem);attr=true;}
            long_attn<D,N,G,Fixed><<<((qt+G-1)/G)*G*h,128,mem>>>(outmap<D>(o,h,t),qm.m,q,s,info,kv,scales,o,l,t,h,g,nt,qt,prefix,repair);
        }
    }
    correct_prefix<D,Fixed>(q,k,v,info,o,l,t,h,g,prefix*64,nullptr,0);
    if(nb){
        auto counts=(int*)(repair+fb);auto ids=(unsigned short*)((char*)counts+cb);
        bucket_rows<D,N,Fixed><<<nb*g,128>>>(info,scales,repair,counts,ids,t,h,g,qt,prefix);
        struct Maps{CUtensorMap k,v;const void* kp=nullptr;const void* vp=nullptr;int t=0,g=0;};static Maps m;
        if(m.kp!=k||m.vp!=v||m.t!=t||m.g!=g){encode_map(m.k,k,g*(D/64),t,1);encode_map(m.v,v,g*(D/64),t,1);m.kp=k;m.vp=v;m.t=t;m.g=g;}
        constexpr int mem=(1+2*2)*(D/64)*8192;
        static bool ok=false;if(!ok){cudaFuncSetAttribute(sparse_team<D,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,mem);ok=true;}
        if(nb*g<=256){
            static bool use=false;if(!use){cudaFuncSetAttribute(sparse_queue<D,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,mem);use=true;}
            sparse_queue<D,Fixed><<<min(nb*8*h,156),256,mem>>>(q,m.k,m.v,info,o,l,t,h,g,qt,prefix,counts,ids);
        }else sparse_team<D,Fixed><<<nb*8*h,256,mem>>>(q,m.k,m.v,info,o,l,t,h,g,qt,prefix,counts,ids);
    }
}

template<bool E> static bool bands(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,bf* o,float* l,int b,int tq,int tk,int h,int g,int mq,int mk){
#define BAND(M) if((E || h/g>16 || mq!=(M-1)*64+1) && mq>(M-1)*64 && !band_short_launch<2,M,E>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk))return false;
    BAND(1) BAND(2) BAND(3) BAND(4)
#undef BAND
    return true;
}

__global__ void unequal64(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
                        bf* o,float* l,int tq,int hq,int hk) {
    constexpr int D=64; const int b=blockIdx.y, h=blockIdx.x,g=h/(hq/hk),lane=threadIdx.x%32;
    const int qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    if(nq==nk)return; for(int r=threadIdx.x/32;r<nq;r+=4){
    int off=((qs+r)*hq+h)*D+lane;
    float qr[D/32],acc[D/32]={};
    #pragma unroll
    for(int x=0;x<D/32;++x)qr[x]=float(q[off+32*x]);
    float m=-INFINITY,z=0;
    for(int j=-8;j<min(nk,r+nk-nq+1) || (j<0);++j){
        const bf* key=(j<0?s+(g*8+j+8)*D:k+((ks+j)*hk+g)*D)+lane;
        float val=0;
        #pragma unroll
        for(int x=0;x<D/32;++x)val=fmaf(qr[x],float(key[x*32]),val);
        val=warp_sum(val)*(LOG2E/sqrtf(float(D)));
        float m2=fmaxf(m,val),alpha=fast_exp2(m-m2),p=fast_exp2(val-m2);
        z=fmaf(z,alpha,p);
        #pragma unroll
        for(int x=0;x<D/32;++x)acc[x]=fmaf(acc[x],alpha,j<0?0.f:p*float(v[((ks+j)*hk+g)*D+lane+32*x]));
        m=m2;
    }
    #pragma unroll
    for(int x=0;x<D/32;++x)o[off+32*x]=bf(acc[x]/z);
    if(!lane)l[h*tq+qs+r]=(m+fast_log2(z))*LN2;
}

}

__device__ __forceinline__ void one_unequal(int b,int h,const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
                        bf* o,float* l,int tq,int hq,int hk) {
    constexpr int D=64; const int g=h/(hq/hk),lane=threadIdx.x%32;
    const int qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    if(nq==nk)return; for(int r=threadIdx.x/32;r<nq;r+=4){
    int off=((qs+r)*hq+h)*D+lane;
    float qr[D/32],acc[D/32]={};
    #pragma unroll
    for(int x=0;x<D/32;++x)qr[x]=float(q[off+32*x]);
    float m=-INFINITY,z=0;
    for(int j=-8;j<min(nk,r+nk-nq+1) || (j<0);++j){
        const bf* key=(j<0?s+(g*8+j+8)*D:k+((ks+j)*hk+g)*D)+lane;
        float val=0;
        #pragma unroll
        for(int x=0;x<D/32;++x)val=fmaf(qr[x],float(key[x*32]),val);
        val=warp_sum(val)*(LOG2E/sqrtf(float(D)));
        float m2=fmaxf(m,val),alpha=fast_exp2(m-m2),p=fast_exp2(val-m2);
        z=fmaf(z,alpha,p);
        #pragma unroll
        for(int x=0;x<D/32;++x)acc[x]=fmaf(acc[x],alpha,j<0?0.f:p*float(v[((ks+j)*hk+g)*D+lane+32*x]));
        m=m2;
    }
    #pragma unroll
    for(int x=0;x<D/32;++x)o[off+32*x]=bf(acc[x]/z);
    if(!lane)l[h*tq+qs+r]=(m+fast_log2(z))*LN2;
}

}
__global__ void tinyrow(const __grid_constant__ CUtensorMap K,const __grid_constant__ CUtensorMap V,
        const bf* k,const bf* v,const bf* q,const bf* s,const int* cq,const int* ck,bf* o,float* l,int tq,int h,int g){
    int b=blockIdx.y,gg=blockIdx.x,grp=h/g,qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    if(nq!=nk){for(int z=0;z<grp;++z)one_unequal(b,gg*grp+z,q,k,v,s,cq,ck,o,l,tq,h,g);return;}
    if(nq%32!=1 || grp>16)return;
    int row=qs+nq-1,tid=threadIdx.x,lane=tid%32,w=tid/32,r0=lane/4,col=lane%4*2;
    extern __shared__ __align__(1024) char buf[];
    bf* sk=(bf*)buf;bf* sv=sk+4*4096;
    __shared__ unsigned long long bar;
    __shared__ float maxbuf[4][16],zbuf[4][16],ob[4][16][64];
    int tiles=(nk+63)/64;
    if(!tid){
        binit(&bar);proxyf();expect(&bar,16384*tiles);
        for(int i=0;i<tiles;++i){tmaload(sk+i*4096,&K,0,gg,ks+i*64,&bar);tmaload(sv+i*4096,&V,0,gg,ks+i*64,&bar);}
    }
    __syncthreads();
    float sc[32]={},ss[4]={};
    u32 qa[4][4];
    #pragma unroll
    for(int kk=0;kk<4;++kk){
        #pragma unroll
        for(int j=0;j<4;++j){
            int rr=r0+8*(j%2);
            qa[kk][j]=rr<grp?*(const u32*)(q+(row*h+gg*grp+rr)*64+kk*16+col+(j/2)*8):0;
        }
        if(w==0){
            auto p=s+(gg*8+r0)*64+kk*16+col;
            mmab(ss,qa[kk][0],qa[kk][1],qa[kk][2],qa[kk][3],*(const u32*)p,*(const u32*)(p+8));
        }
    }
    bwait(&bar,0);
    if(w<tiles){
        #pragma unroll
        for(int kk=0;kk<4;++kk){
            #pragma unroll
            for(int j=0;j<8;++j){
                u32 a,bv;ldm2(a,bv,sk+w*4096+sw64(j*8+lane%8,kk*16+(lane/8%2)*8));
                mmab(sc+j*4,qa[kk][0],qa[kk][1],qa[kk][2],qa[kk][3],a,bv);
            }
        }
    }
    float mx[2],z[2],out[32]={};
    #pragma unroll
    for(int u=0;u<2;++u){
        mx[u]=w==0?fmaxf(ss[u*2],ss[u*2+1]):-INFINITY;
        #pragma unroll
        for(int j=0;j<8;++j){
            #pragma unroll
            for(int v=0;v<2;++v){
                auto& x=sc[j*4+u*2+v];
                if(w*64+j*8+col+v>=nk)x=-INFINITY;
                mx[u]=fmaxf(mx[u],x);
            }
        }
        mx[u]=fmaxf(quad_max(mx[u]),-1.e25f);
        z[u]=w==0?fast_exp2((ss[u*2]-mx[u])*(LOG2E/8))+fast_exp2((ss[u*2+1]-mx[u])*(LOG2E/8)):0.f;
    }
    if(w<tiles){
        #pragma unroll
        for(int kk=0;kk<4;++kk){
            u32 p[4];
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2((sc[kk*8+j*2]-mx[u])*(LOG2E/8)), y=fast_exp2((sc[kk*8+j*2+1]-mx[u])*(LOG2E/8));
                p[j]=packbf(x,y);z[u]+=x+y;
            }
            #pragma unroll
            for(int j=0;j<8;++j){
                u32 a,bv;ldm2t(a,bv,sv+w*4096+sw64(kk*16+lane%16,j*8));
                mmab(out+j*4,p[0],p[1],p[2],p[3],a,bv);
            }
        }
    }
    #pragma unroll
    for(int u=0;u<2;++u){
        int r=r0+8*u;float zz=quad_sum(z[u]);
        if(!col){maxbuf[w][r]=mx[u];zbuf[w][r]=zz;}
        #pragma unroll
        for(int j=0;j<8;++j)*(float2*)(&ob[w][r][j*8+col])=make_float2(out[j*4+u*2],out[j*4+u*2+1]);
    }
    __syncthreads();
    for(int i=tid*2;i<grp*64;i+=256){
        int r=i/64,c=i%64;float m=maxbuf[0][r];
        for(int j=1;j<tiles;++j)m=fmaxf(m,maxbuf[j][r]);
        float z=0,x=0,y=0;
        for(int j=0;j<tiles;++j){float f=fast_exp2((maxbuf[j][r]-m)*(LOG2E/8));z+=zbuf[j][r]*f;x+=ob[j][r][c]*f;y+=ob[j][r][c+1]*f;}
        float inv=__frcp_rn(z);*(u32*)(o+(row*h+gg*grp+r)*64+c)=packbf(x*inv,y*inv);
        if(!c)l[(gg*grp+r)*tq+row]=m/8+fast_log2(z)*LN2;
    }
}
static bool launch_tiny(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,bf* o,float* l,int b,int tq,int tk,int h,int g){
    struct Maps{CUtensorMap k,v;const bf* kptr=nullptr;const bf* vptr=nullptr;int tk=0,g=0;};static Maps maps;
    if(maps.kptr!=k||maps.vptr!=v||maps.tk!=tk||maps.g!=g){
        if(!encode_map(maps.k,k,g,tk,1)||!encode_map(maps.v,v,g,tk,1))return false;
        maps.kptr=k;maps.vptr=v;maps.g=g;maps.tk=tk;
    }
    static bool init=false;if(!init){cudaFuncSetAttribute(tinyrow,cudaFuncAttributeMaxDynamicSharedMemorySize,64*1024);init=true;}
    tinyrow<<<dim3(g,b),128,64*1024>>>(maps.k,maps.v,k,v,q,s,cq,ck,o,l,tq,h,g);return true;
}

template<int N> __device__ __forceinline__ void bfw(float*,unsigned long long,unsigned long long,int);
template<> __device__ __forceinline__ void bfw<32>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%18,0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},%16,%17,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<32>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<64>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%34,0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<64>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<96>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%50,0; wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},%48,%49,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<96>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<128>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%66,0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},%64,%65,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<128>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<160>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%82,0; wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79},%80,%81,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]),"+f"(out[68]),"+f"(out[69]),"+f"(out[70]),"+f"(out[71]),"+f"(out[72]),"+f"(out[73]),"+f"(out[74]),"+f"(out[75]),"+f"(out[76]),"+f"(out[77]),"+f"(out[78]),"+f"(out[79]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<160>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<192>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%98,0; wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95},%96,%97,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]),"+f"(out[68]),"+f"(out[69]),"+f"(out[70]),"+f"(out[71]),"+f"(out[72]),"+f"(out[73]),"+f"(out[74]),"+f"(out[75]),"+f"(out[76]),"+f"(out[77]),"+f"(out[78]),"+f"(out[79]),"+f"(out[80]),"+f"(out[81]),"+f"(out[82]),"+f"(out[83]),"+f"(out[84]),"+f"(out[85]),"+f"(out[86]),"+f"(out[87]),"+f"(out[88]),"+f"(out[89]),"+f"(out[90]),"+f"(out[91]),"+f"(out[92]),"+f"(out[93]),"+f"(out[94]),"+f"(out[95]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<192>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<224>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%114,0; wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111},%112,%113,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]),"+f"(out[68]),"+f"(out[69]),"+f"(out[70]),"+f"(out[71]),"+f"(out[72]),"+f"(out[73]),"+f"(out[74]),"+f"(out[75]),"+f"(out[76]),"+f"(out[77]),"+f"(out[78]),"+f"(out[79]),"+f"(out[80]),"+f"(out[81]),"+f"(out[82]),"+f"(out[83]),"+f"(out[84]),"+f"(out[85]),"+f"(out[86]),"+f"(out[87]),"+f"(out[88]),"+f"(out[89]),"+f"(out[90]),"+f"(out[91]),"+f"(out[92]),"+f"(out[93]),"+f"(out[94]),"+f"(out[95]),"+f"(out[96]),"+f"(out[97]),"+f"(out[98]),"+f"(out[99]),"+f"(out[100]),"+f"(out[101]),"+f"(out[102]),"+f"(out[103]),"+f"(out[104]),"+f"(out[105]),"+f"(out[106]),"+f"(out[107]),"+f"(out[108]),"+f"(out[109]),"+f"(out[110]),"+f"(out[111]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<224>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<256>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p; setp.ne.b32 p,%130,0; wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},%128,%129,p,1,1,0,0;}" :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]),"+f"(out[68]),"+f"(out[69]),"+f"(out[70]),"+f"(out[71]),"+f"(out[72]),"+f"(out[73]),"+f"(out[74]),"+f"(out[75]),"+f"(out[76]),"+f"(out[77]),"+f"(out[78]),"+f"(out[79]),"+f"(out[80]),"+f"(out[81]),"+f"(out[82]),"+f"(out[83]),"+f"(out[84]),"+f"(out[85]),"+f"(out[86]),"+f"(out[87]),"+f"(out[88]),"+f"(out[89]),"+f"(out[90]),"+f"(out[91]),"+f"(out[92]),"+f"(out[93]),"+f"(out[94]),"+f"(out[95]),"+f"(out[96]),"+f"(out[97]),"+f"(out[98]),"+f"(out[99]),"+f"(out[100]),"+f"(out[101]),"+f"(out[102]),"+f"(out[103]),"+f"(out[104]),"+f"(out[105]),"+f"(out[106]),"+f"(out[107]),"+f"(out[108]),"+f"(out[109]),"+f"(out[110]),"+f"(out[111]),"+f"(out[112]),"+f"(out[113]),"+f"(out[114]),"+f"(out[115]),"+f"(out[116]),"+f"(out[117]),"+f"(out[118]),"+f"(out[119]),"+f"(out[120]),"+f"(out[121]),"+f"(out[122]),"+f"(out[123]),"+f"(out[124]),"+f"(out[125]),"+f"(out[126]),"+f"(out[127]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<256>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<40>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p;setp.ne.b32 p,%22,0;wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19},%20,%21,p,1,1,0,0;}":"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<40>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<72>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p;setp.ne.b32 p,%38,0;wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},%36,%37,p,1,1,0,0;}":"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<72>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<104>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p;setp.ne.b32 p,%54,0;wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51},%52,%53,p,1,1,0,0;}":"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<104>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<136>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p;setp.ne.b32 p,%70,0;wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67},%68,%69,p,1,1,0,0;}":"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<136>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<168>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p;setp.ne.b32 p,%86,0;wgmma.mma_async.sync.aligned.m64n168k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83},%84,%85,p,1,1,0,0;}":"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]),"+f"(out[68]),"+f"(out[69]),"+f"(out[70]),"+f"(out[71]),"+f"(out[72]),"+f"(out[73]),"+f"(out[74]),"+f"(out[75]),"+f"(out[76]),"+f"(out[77]),"+f"(out[78]),"+f"(out[79]),"+f"(out[80]),"+f"(out[81]),"+f"(out[82]),"+f"(out[83]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<168>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<200>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p;setp.ne.b32 p,%102,0;wgmma.mma_async.sync.aligned.m64n200k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99},%100,%101,p,1,1,0,0;}":"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]),"+f"(out[68]),"+f"(out[69]),"+f"(out[70]),"+f"(out[71]),"+f"(out[72]),"+f"(out[73]),"+f"(out[74]),"+f"(out[75]),"+f"(out[76]),"+f"(out[77]),"+f"(out[78]),"+f"(out[79]),"+f"(out[80]),"+f"(out[81]),"+f"(out[82]),"+f"(out[83]),"+f"(out[84]),"+f"(out[85]),"+f"(out[86]),"+f"(out[87]),"+f"(out[88]),"+f"(out[89]),"+f"(out[90]),"+f"(out[91]),"+f"(out[92]),"+f"(out[93]),"+f"(out[94]),"+f"(out[95]),"+f"(out[96]),"+f"(out[97]),"+f"(out[98]),"+f"(out[99]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<200>(out,a,b,add);
#endif
}
template<> __device__ __forceinline__ void bfw<232>(float* out,unsigned long long a,unsigned long long b,int add){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("{.reg .pred p;setp.ne.b32 p,%118,0;wgmma.mma_async.sync.aligned.m64n232k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115},%116,%117,p,1,1,0,0;}":"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]),"+f"(out[64]),"+f"(out[65]),"+f"(out[66]),"+f"(out[67]),"+f"(out[68]),"+f"(out[69]),"+f"(out[70]),"+f"(out[71]),"+f"(out[72]),"+f"(out[73]),"+f"(out[74]),"+f"(out[75]),"+f"(out[76]),"+f"(out[77]),"+f"(out[78]),"+f"(out[79]),"+f"(out[80]),"+f"(out[81]),"+f"(out[82]),"+f"(out[83]),"+f"(out[84]),"+f"(out[85]),"+f"(out[86]),"+f"(out[87]),"+f"(out[88]),"+f"(out[89]),"+f"(out[90]),"+f"(out[91]),"+f"(out[92]),"+f"(out[93]),"+f"(out[94]),"+f"(out[95]),"+f"(out[96]),"+f"(out[97]),"+f"(out[98]),"+f"(out[99]),"+f"(out[100]),"+f"(out[101]),"+f"(out[102]),"+f"(out[103]),"+f"(out[104]),"+f"(out[105]),"+f"(out[106]),"+f"(out[107]),"+f"(out[108]),"+f"(out[109]),"+f"(out[110]),"+f"(out[111]),"+f"(out[112]),"+f"(out[113]),"+f"(out[114]),"+f"(out[115]):"l"(a),"l"(b),"r"(add));
#else
        warp_bss<232>(out,a,b,add);
#endif
}
template<int N,bool E,bool Complete=false> __device__ __forceinline__ void inside(const CUtensorMap& Q,
        const CUtensorMap& K,const CUtensorMap& V,const CUtensorMap& O,const CUtensorMap& S,
        const bf* s,const int* cq,const int* ck,bf* o,float* l,int tq,int h,int g,int mq,int mk,int b,int hh){
    extern __shared__ __align__(1024) char data[];
    bf* sq=(bf*)data;bf* sk=sq+4096;bf* sink=sk+N*64;bf* sv=sink+512;
    __shared__ unsigned long long bar,vbar;
    int tid=threadIdx.x,lane=tid%32,gg=hh/(h/g);
    int qs=E?b*mq:cq[b],ks=E?b*mk:ck[b],nq=E?mq:cq[b+1]-qs,nk=E?mk:ck[b+1]-ks;
    constexpr int base=N-32;
    if constexpr(!Complete)if(nq<=base || nq!=nk || (!E && h/g<=16 && base+1==nq))return;
    if(!tid){
        binit(&bar);binit(&vbar);proxyf();expect(&bar,8192+128*N+1024);expect(&vbar,128*N);
        tmaload(sink,&S,0,0,gg*8,&bar);
        tmaload(sq,&Q,0,hh,qs+base,&bar);tmaload(sk,&K,0,gg,ks,&bar);tmaload(sv,&V,0,gg,ks,&vbar);
    }
    __syncthreads();bwait(&bar,0);
    float ss[4],score[N/2+4];
    if constexpr(N<=64){
        wgf();
        #pragma unroll
        for(int j=0;j<4;++j)bfw<N+8>(score,swdesc(sq+j*16),swdesc(sk+j*16),j);
        wgw();
        #pragma unroll
        for(int j=0;j<4;++j)ss[j]=score[N/2+j];
    }else{
    wgf();
    #pragma unroll
    for(int j=0;j<4;++j)bfss8(ss,swdesc(sq+j*16),swdesc(sink+j*16),j);
    group_commit();
    #pragma unroll
    for(int j=0;j<4;++j)bfw<N>(score,swdesc(sq+j*16),swdesc(sk+j*16),j);
    wgw();
    }
    int r0=(tid/32)*16+lane/4;
    float mx[2]={fmaxf(ss[0],ss[1]),fmaxf(ss[2],ss[3])};
    #pragma unroll
    for(int j=0;j<N/2;++j){
        int u=j/2%2,row=base+(r0+u*8)/2,c=j/4*8+(lane%4)*2+j%2;
        if(c>row)score[j]=-INFINITY;
        mx[u]=fmaxf(mx[u],score[j]);
    }
    bwait(&vbar,0);
    float z[2],out[32];
    #pragma unroll
    for(int u=0;u<2;++u){mx[u]=quad_max(mx[u]);z[u]=fast_exp2((ss[2*u]-mx[u])*(LOG2E/8))+fast_exp2((ss[2*u+1]-mx[u])*(LOG2E/8));}
    #pragma unroll
    for(int k=0;k<N/16;++k){
        u32 p[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            int u=j%2;float x=fast_exp2((score[k*8+j*2]-mx[u])*(LOG2E/8)),y=fast_exp2((score[k*8+j*2+1]-mx[u])*(LOG2E/8));
            p[j]=packbf(x,y);z[u]+=x+y;
        }
        wgf();wg_bf<true>(out,p,swdesc(sv+k*16*64),k);
    }
    group_commit();
    bool full=base+32<=nq;
    float rec[2],lse[2];
    #pragma unroll
    for(int u=0;u<2;++u){
        float sum=quad_sum(z[u]);rec[u]=__frcp_rn(sum);lse[u]=mx[u]/8+fast_log2(sum)*LN2;
        int r=r0+u*8,row=base+r/2,oh=hh+r%2;
        if((Complete||row<nq) && lane%4==0)l[oh*tq+qs+row]=lse[u];
    }
    group_wait();
    #pragma unroll
    for(int j=0;j<4;++j){
        u32 reg[4];
        #pragma unroll
        for(int i=0;i<4;++i)reg[i]=packbf(out[j*8+i*2]*rec[i%2],out[j*8+i*2+1]*rec[i%2]);
        stblock(sq,tid/32,lane,j*16,reg);
    }
    proxyf();__syncthreads();
    if(Complete||full){if(!tid){tmastore(&O,0,hh,qs+base,sq);asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");}}
    else{
        for(int it=tid;it<512;it+=128){
            int r=it/8,c=it%8*8,row=base+r/2,oh=hh+r%2;
            if(row<nq)*(uint4*)(o+((qs+row)*h+oh)*64+c)=*(uint4*)(sq+sw64(r,c));
        }
    }
}

struct FusedMaps {CUtensorMap q,o,S,k[8],v[8];};
template<int HIGH,bool E,int ORDER,bool Fixed=false,bool Complete=false> __global__ __launch_bounds__(128) void fused(const __grid_constant__ FusedMaps m,
        const bf* s,const int* cq,const int* ck,bf* o,float* l,int b,int tq,int head_arg,int group_arg,int mqarg,int mkarg){
    const int mq=Complete?HIGH*32:mqarg,mk=Complete?HIGH*32:mkarg;
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    int slot=ORDER==1?blockIdx.x/(h/2):blockIdx.x%gridDim.y;
    int hh=ORDER==1?(blockIdx.x%(h/2))*2:blockIdx.y*2;
    if constexpr(ORDER==0)slot=blockIdx.x;
    int bi,tile;
    if constexpr(E){hh=blockIdx.x*2;bi=blockIdx.z;tile=blockIdx.y;}
    else{
        int lo=0,hi=b;
        while(lo+1<hi){int mid=(lo+hi)/2;if(cq[mid]/32+mid<=slot)lo=mid;else hi=mid;}
        bi=lo;tile=slot-cq[lo]/32-lo;
        int len=cq[bi+1]-cq[bi];
        if(tile*32>=len || (h/g<=16&&tile*32+1==len))return;
    }
#define FC(I) case I-1: if constexpr(HIGH>=I)inside<I*32,E,Complete>(m.q,m.k[I-1],m.v[I-1],m.o,m.S,s,cq,ck,o,l,tq,h,g,mq,mk,bi,hh);break;
    if constexpr(E && ORDER==1){if(!threadIdx.x){
        int future=(int(blockIdx.z)*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x+256;
        if(future<gridDim.x*gridDim.y*gridDim.z){
            int pairs=h/2,slot=future/pairs,head=2*(future%pairs),n=(mq+31)/32,next=slot/n,nx=slot%n;
            auto pf=[](const CUtensorMap& map,int y,int z){asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global [%0,{%1,%2,%3}];"::"l"(&map),"r"(0),"r"(y),"r"(z):"memory");};
            pf(m.q,head,next*mq+32*nx);
            if(!nx && head%(h/g)==0){pf(m.k[n-1],head/(h/g),next*mq);pf(m.v[n-1],head/(h/g),next*mq);}
        }
    }}
    switch(tile){FC(1) FC(2) FC(3) FC(4) FC(5) FC(6) FC(7) FC(8)}
#undef FC
}
template<int HIGH,bool E,int ORDER,bool Fixed=false> static bool fuse_launch(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
        bf* o,float* l,int b,int tq,int tk,int h,int g,int mq,int mk){
    struct Maps{FusedMaps m;const void *sp=nullptr;const void* qptr=nullptr;const void* kptr=nullptr;const void* vptr=nullptr;const void* optr=nullptr;int tq=0,tk=0,h=0,g=0;};static Maps m;
    if(m.sp!=s||m.qptr!=q||m.kptr!=k||m.vptr!=v||m.optr!=o||m.tq!=tq||m.tk!=tk||m.h!=h||m.g!=g){
        if(!encode_map(m.m.S,s,1,g*8,1,8)||!encode_map(m.m.q,q,h,tq,2)||!encode_map(m.m.o,o,h,tq,2))return false;
        for(int i=0;i<HIGH;++i)if(!encode_map(m.m.k[i],k,g,tk,1,(i+1)*32)||!encode_map(m.m.v[i],v,g,tk,1,(i+1)*32))return false;
        m.sp=s;m.qptr=q;m.kptr=k;m.vptr=v;m.optr=o;m.tq=tq;m.tk=tk;m.h=h;m.g=g;
    }
    constexpr int smem=8192+8192*HIGH+1024;static bool ok=false;
    if(!ok){cudaFuncSetAttribute(fused<HIGH,E,ORDER,Fixed,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);cudaFuncSetAttribute(fused<HIGH,E,ORDER,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);ok=true;}
    int slots=E?b*((mq+31)/32):tq/32+b;
    if(E && mq==HIGH*32 && mk==mq){fused<HIGH,E,ORDER,Fixed,true><<<(E?dim3(h/2,(mq+31)/32,b):(ORDER==1?dim3(slots*h/2):dim3(slots,h/2))),128,smem>>>(m.m,s,cq,ck,o,l,b,tq,h,g,mq,mk);}else{fused<HIGH,E,ORDER,Fixed><<<(E?dim3(h/2,(mq+31)/32,b):(ORDER==1?dim3(slots*h/2):dim3(slots,h/2))),128,smem>>>(m.m,s,cq,ck,o,l,b,tq,h,g,mq,mk);}return true;
}
template<bool E,int ORDER,bool Fixed=false> static bool fdispatch(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,bf* o,float* l,int b,int tq,int tk,int h,int g,int mq,int mk){
    int mx=mq;
    if(!E && h/g<=16 && mx%32==1)--mx;
#define FX(I) if(mx<=32*I)return fuse_launch<I,E,ORDER,Fixed>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk);
    FX(4) FX(6) FX(8)
#undef FX
    return false;
}

template<bool High> __device__ __forceinline__ void tmaload_hint(void* dest,const CUtensorMap* map,int x,int y,int z,unsigned long long* bar){
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3,%4}],[%5],%6;"
        ::"r"(smaddr(dest)),"l"(map),"r"(x),"r"(y),"r"(z),"r"(smaddr(bar)),"l"(hint<High>()):"memory");
}
__device__ __forceinline__ void ragged_store(const CUtensorMap* map,int x,int y,int z,const void* src){
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0,{%1,%2,%3}],[%4],%5;"
                 "cp.async.bulk.commit_group;"::"l"(map),"r"(x),"r"(y),"r"(z),"r"(smaddr(src)),"l"(hint<false>()):"memory");
}
template<int N,bool E> __device__ __forceinline__ void coop_tile(const CUtensorMap& Q,
        const CUtensorMap& K,const CUtensorMap& V,const CUtensorMap& O,const CUtensorMap& O31,const CUtensorMap& S,
        const bf* s,const int* cq,const int* ck,bf* o,float* l,int tq,int h,int g,int mq,int mk,int b,int hh){
    extern __shared__ __align__(1024) char data[];
    bf* sq=(bf*)data;bf* sk=(bf*)data+3*4096;bf* sink=sk+N*64;bf* sv=sink+512;
    __shared__ unsigned long long bar,vbar;
    int tid=threadIdx.x%128,lane=tid%32;int gg=hh/(h/g);
    int qs=E?b*mq:cq[b],ks=E?b*mk:ck[b],nq=E?mq:cq[b+1]-qs,nk=E?mk:ck[b+1]-ks;
    int base=N-32;
    if(nq<=base || nq!=nk || (!E && h/g<=16 && base+1==nq))return;
    
    if(!tid){
        binit(&bar);binit(&vbar);proxyf();
        expect(&bar,3*8192+128*N+1024);expect(&vbar,128*N);
        tmaload_hint<true>(sink,&S,0,0,gg*8,&bar);tmaload_hint<true>(sk,&K,0,gg,ks,&bar);tmaload_hint<true>(sv,&V,0,gg,ks,&vbar);
        #pragma unroll
        for(int pair=0;pair<3;++pair)tmaload_hint<false>((bf*)data+pair*4096,&Q,0,hh+2*pair,qs+base,&bar);
    }
    __syncthreads();bwait(&bar,0);
    for(int pair=0;pair<3;++pair,hh+=2){
    sq=(bf*)data+pair*4096;
    float ss[4],score[N/2+4];
    if constexpr(N<=64){
        wgf();
        #pragma unroll
        for(int j=0;j<4;++j)bfw<N+8>(score,swdesc(sq+j*16),swdesc(sk+j*16),j);
        wgw();
        #pragma unroll
        for(int j=0;j<4;++j)ss[j]=score[N/2+j];
    }else{
    wgf();
    #pragma unroll
    for(int j=0;j<4;++j)bfss8(ss,swdesc(sq+j*16),swdesc(sink+j*16),j);
    group_commit();
    #pragma unroll
    for(int j=0;j<4;++j)bfw<N>(score,swdesc(sq+j*16),swdesc(sk+j*16),j);
    wgw();
    }
    int r0=(tid/32)*16+lane/4;
    float mx[2]={fmaxf(ss[0],ss[1]),fmaxf(ss[2],ss[3])};
    #pragma unroll
    for(int j=0;j<N/2;++j){
        int u=j/2%2,row=base+(r0+u*8)/2,c=j/4*8+(lane%4)*2+j%2;
        if(c>row)score[j]=-INFINITY;
        mx[u]=fmaxf(mx[u],score[j]);
    }
    bwait(&vbar,0);
    float z[2],out[32];
    #pragma unroll
    for(int u=0;u<2;++u){mx[u]=quad_max(mx[u]);z[u]=fast_exp2((ss[2*u]-mx[u])*(LOG2E/8))+fast_exp2((ss[2*u+1]-mx[u])*(LOG2E/8));}
    #pragma unroll
    for(int k=0;k<N/16;++k){
        u32 p[4];
        #pragma unroll
        for(int j=0;j<4;++j){
            int u=j%2;float x=fast_exp2((score[k*8+j*2]-mx[u])*(LOG2E/8)),y=fast_exp2((score[k*8+j*2+1]-mx[u])*(LOG2E/8));
            p[j]=packbf(x,y);z[u]+=x+y;
        }
        wgf();wg_bf<true>(out,p,swdesc(sv+k*16*64),k);
    }
    group_commit();
    bool full=base+32<=nq||nq-base==31;
    float rec[2],lse[2];
    #pragma unroll
    for(int u=0;u<2;++u){
        float sum=quad_sum(z[u]);rec[u]=__frcp_rn(sum);lse[u]=mx[u]/8+fast_log2(sum)*LN2;
        int r=r0+u*8,row=base+r/2,oh=hh+r%2;
        if(row<nq && lane%4==0)l[oh*tq+qs+row]=lse[u];
    }
    group_wait();
    #pragma unroll
    for(int j=0;j<4;++j){
        u32 reg[4];
        #pragma unroll
        for(int i=0;i<4;++i)reg[i]=packbf(out[j*8+i*2]*rec[i%2],out[j*8+i*2+1]*rec[i%2]);
        stblock(sq,tid/32,lane,j*16,reg);
    }
    proxyf();__syncthreads();
    if(full){if(!tid){if(nq-base==31)ragged_store(&O31,0,hh,qs+base,sq);else ragged_store(&O,0,hh,qs+base,sq);if(pair==2)asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");}}
    else{
        for(int it=tid;it<512;it+=128){
            int r=it/8,c=it%8*8,row=base+r/2,oh=hh+r%2;
            if(row<nq)*(uint4*)(o+((qs+row)*h+oh)*64+c)=*(uint4*)(sq+sw64(r,c));
        }
    }
    }
}
__device__ __forceinline__ void extra_row(const CUtensorMap& K,const CUtensorMap& V,
        const bf* k,const bf* v,const bf* q,const bf* s,const int* cq,const int* ck,bf* o,float* l,int tq,int h,int g,int b,int gg){
    int grp=h/g,qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    if(nq!=nk){for(int z=0;z<grp;++z)one_unequal(b,gg*grp+z,q,k,v,s,cq,ck,o,l,tq,h,g);return;}
    if(nq%32!=1 || grp>16)return;
    int row=qs+nq-1,tid=threadIdx.x,lane=tid%32,w=tid/32,r0=lane/4,col=lane%4*2;
    extern __shared__ __align__(1024) char buf[];
    bf* sk=(bf*)buf;bf* sv=sk+4*4096;
    __shared__ unsigned long long bar;
    __shared__ float maxbuf[4][16],zbuf[4][16];auto ob=(float (*)[16][64])buf;
    int tiles=(nk+63)/64;
    if(!tid){
        binit(&bar);proxyf();expect(&bar,16384*tiles);
        for(int i=0;i<tiles;++i){tmaload(sk+i*4096,&K,0,gg,ks+i*64,&bar);tmaload(sv+i*4096,&V,0,gg,ks+i*64,&bar);}
    }
    __syncthreads();
    float sc[32]={},ss[4]={};
    u32 qa[4][4];
    #pragma unroll
    for(int kk=0;kk<4;++kk){
        #pragma unroll
        for(int j=0;j<4;++j){
            int rr=r0+8*(j%2);
            qa[kk][j]=rr<grp?*(const u32*)(q+(row*h+gg*grp+rr)*64+kk*16+col+(j/2)*8):0;
        }
        if(w==0){
            auto p=s+(gg*8+r0)*64+kk*16+col;
            mmab(ss,qa[kk][0],qa[kk][1],qa[kk][2],qa[kk][3],*(const u32*)p,*(const u32*)(p+8));
        }
    }
    bwait(&bar,0);
    if(w<tiles){
        #pragma unroll
        for(int kk=0;kk<4;++kk){
            #pragma unroll
            for(int j=0;j<8;++j){
                u32 a,bv;ldm2(a,bv,sk+w*4096+sw64(j*8+lane%8,kk*16+(lane/8%2)*8));
                mmab(sc+j*4,qa[kk][0],qa[kk][1],qa[kk][2],qa[kk][3],a,bv);
            }
        }
    }
    float mx[2],z[2],out[32]={};
    #pragma unroll
    for(int u=0;u<2;++u){
        mx[u]=w==0?fmaxf(ss[u*2],ss[u*2+1]):-INFINITY;
        #pragma unroll
        for(int j=0;j<8;++j){
            #pragma unroll
            for(int v=0;v<2;++v){
                auto& x=sc[j*4+u*2+v];
                if(w*64+j*8+col+v>=nk)x=-INFINITY;
                mx[u]=fmaxf(mx[u],x);
            }
        }
        mx[u]=fmaxf(quad_max(mx[u]),-1.e25f);
        z[u]=w==0?fast_exp2((ss[u*2]-mx[u])*(LOG2E/8))+fast_exp2((ss[u*2+1]-mx[u])*(LOG2E/8)):0.f;
    }
    if(w<tiles){
        #pragma unroll
        for(int kk=0;kk<4;++kk){
            u32 p[4];
            #pragma unroll
            for(int j=0;j<4;++j){
                int u=j%2;float x=fast_exp2((sc[kk*8+j*2]-mx[u])*(LOG2E/8)), y=fast_exp2((sc[kk*8+j*2+1]-mx[u])*(LOG2E/8));
                p[j]=packbf(x,y);z[u]+=x+y;
            }
            #pragma unroll
            for(int j=0;j<8;++j){
                u32 a,bv;ldm2t(a,bv,sv+w*4096+sw64(kk*16+lane%16,j*8));
                mmab(out+j*4,p[0],p[1],p[2],p[3],a,bv);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int u=0;u<2;++u){
        int r=r0+8*u;float zz=quad_sum(z[u]);
        if(!col){maxbuf[w][r]=mx[u];zbuf[w][r]=zz;}
        #pragma unroll
        for(int j=0;j<8;++j)*(float2*)(&ob[w][r][j*8+col])=make_float2(out[j*4+u*2],out[j*4+u*2+1]);
    }
    __syncthreads();
    for(int i=tid*2;i<grp*64;i+=256){
        int r=i/64,c=i%64;float m=maxbuf[0][r];
        for(int j=1;j<tiles;++j)m=fmaxf(m,maxbuf[j][r]);
        float z=0,x=0,y=0;
        for(int j=0;j<tiles;++j){float f=fast_exp2((maxbuf[j][r]-m)*(LOG2E/8));z+=zbuf[j][r]*f;x+=ob[j][r][c]*f;y+=ob[j][r][c+1]*f;}
        float inv=__frcp_rn(z);*(u32*)(o+(row*h+gg*grp+r)*64+c)=packbf(x*inv,y*inv);
        if(!c)l[(gg*grp+r)*tq+row]=m/8+fast_log2(z)*LN2;
    }
}
struct CoopMaps {const bf *qr,*kr,*vr; CUtensorMap q,o,o31,S,k[8],v[8];};
template<int HIGH,bool E,int ORDER,bool Fixed=false> __global__ __launch_bounds__(128) void coops(const __grid_constant__ CoopMaps m,
        const bf* s,const int* cq,const int* ck,bf* o,float* l,int b,int tq,int head_arg,int group_arg,int mq,int mk){
    const int h=Fixed?48:head_arg,g=Fixed?8:group_arg;
    int idx=blockIdx.x;
    if constexpr(!E){
        int jobs=b*HIGH*(h/6);
        bool extra=idx>=jobs;
        if(extra){int slot=idx-jobs;extra_row(m.k[1],m.v[1],m.kr,m.vr,m.qr,s,cq,ck,o,l,tq,h,g,slot/g,slot%g);return;}
        
    }
    int hh=(idx%(h/6))*6;
    int tile=(idx/(h/6))%HIGH,bi=idx/(HIGH*(h/6));
#define FC(I) case I-1: if constexpr(HIGH>=I)coop_tile<I*32,E>(m.q,m.k[I-1],m.v[I-1],m.o,m.o31,m.S,s,cq,ck,o,l,tq,h,g,mq,mk,bi,hh);break;
    switch(tile){FC(1) FC(2) FC(3) FC(4) FC(5) FC(6) FC(7) FC(8)}
#undef FC
}
template<int HIGH,bool E,int ORDER,bool Fixed=false> static bool coop_launch(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
        bf* o,float* l,int b,int tq,int tk,int h,int g,int mq,int mk){
    struct Maps{CoopMaps m;const void *sp=nullptr;const void* qptr=nullptr;const void* kptr=nullptr;const void* vptr=nullptr;const void* optr=nullptr;int tq=0,tk=0,h=0,g=0;};static Maps m;
    if(m.sp!=s||m.qptr!=q||m.kptr!=k||m.vptr!=v||m.optr!=o||m.tq!=tq||m.tk!=tk||m.h!=h||m.g!=g){
        if(!encode_map(m.m.o31,o,h,tq,2,62)||!encode_map(m.m.S,s,1,g*8,1,8)||!encode_map(m.m.q,q,h,tq,2)||!encode_map(m.m.o,o,h,tq,2))return false;
        for(int i=0;i<HIGH;++i)if(!encode_map(m.m.k[i],k,g,tk,1,(i+1)*32)||!encode_map(m.m.v[i],v,g,tk,1,(i+1)*32))return false;
        m.sp=s;m.qptr=q;m.kptr=k;m.vptr=v;m.optr=o;m.tq=tq;m.tk=tk;m.h=h;m.g=g;
    }
    m.m.qr=q;m.m.kr=k;m.m.vr=v;
    constexpr int smem=3*8192+8192*HIGH+1024;static bool ok=false;
    if(!ok){cudaFuncSetAttribute(coops<HIGH,E,ORDER,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);ok=true;}
    coops<HIGH,E,ORDER,Fixed><<<(b*HIGH*(h/6)+(E?0:b*g)),128,smem>>>(m.m,s,cq,ck,o,l,b,tq,h,g,mq,mk);return true;
}
__global__ void edges32(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,bf* o,float* l,int tq,int h,int g){
    int b=blockIdx.y,gg=blockIdx.x,grp=h/g,qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    if(nq!=nk){for(int z=0;z<grp;++z)one_unequal(b,gg*grp+z,q,k,v,s,cq,ck,o,l,tq,h,g);return;}
    if(nq%32!=1 || grp>16)return;
    int lane=threadIdx.x%32,w=threadIdx.x/32;
    for(int slot=w;slot<grp*((nq+31)/32);slot+=4){
        int row=slot/grp*32,hh=gg*grp+slot%grp,off=((qs+row)*h+hh)*64+lane*2;
        float2 x=__bfloat1622float2(*(const __nv_bfloat162*)(q+off));
        int kv=((ks+row)*g+gg)*64+lane*2;
        float2 ky=__bfloat1622float2(*(const __nv_bfloat162*)(k+kv));
        float key=warp_sum(fmaf(x.x,ky.x,x.y*ky.y))*.125f;
        float m,z,scale;
        if(row==0){
            float sc[8];m=key;
            #pragma unroll
            for(int j=0;j<8;++j){
                float2 sk=__bfloat1622float2(*(const __nv_bfloat162*)(s+(gg*8+j)*64+lane*2));
                sc[j]=warp_sum(fmaf(x.x,sk.x,x.y*sk.y))*.125f;m=fmaxf(m,sc[j]);
            }
            scale=fast_exp2((key-m)*LOG2E);z=scale;
            #pragma unroll
            for(int j=0;j<8;++j)z+=fast_exp2((sc[j]-m)*LOG2E);
        }else{
            float old=l[hh*tq+qs+row];m=fmaxf(old,key);scale=fast_exp2((key-m)*LOG2E);z=scale+fast_exp2((old-m)*LOG2E);
        }
        float inv=__frcp_rn(z);float2 vv=__bfloat1622float2(*(const __nv_bfloat162*)(v+kv));
        float a=scale*inv;float2 old={0,0};if(row)old=__bfloat1622float2(*(const __nv_bfloat162*)(o+off));
        float oldWeight=row?fast_exp2((l[hh*tq+qs+row]-m)*LOG2E)*inv:0.f;
        *(u32*)(o+off)=packbf(fmaf(old.x,oldWeight,vv.x*a),fmaf(old.y,oldWeight,vv.y*a));
        if(!lane)l[hh*tq+qs+row]=m+fast_log2(z)*LN2;
    }
}
__global__ void short_edges(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,bf* o,float* l,int tq,int h,int g){
    int b=blockIdx.y,gg=blockIdx.x,grp=h/g,qs=cq[b],ks=ck[b],nq=cq[b+1]-qs,nk=ck[b+1]-ks;
    if(nq!=nk){for(int z=0;z<grp;++z)one_unequal(b,gg*grp+z,q,k,v,s,cq,ck,o,l,tq,h,g);return;}
    if(nq%32!=1 || grp>16)return;
    int lane=threadIdx.x%32,w=threadIdx.x/32;
    for(int slot=w;slot<grp*((nq+63)/64);slot+=4){
        int row=slot/grp*64,hh=gg*grp+slot%grp,off=((qs+row)*h+hh)*64+lane*2;
        float2 x=__bfloat1622float2(*(const __nv_bfloat162*)(q+off));
        int kv=((ks+row)*g+gg)*64+lane*2;
        float2 ky=__bfloat1622float2(*(const __nv_bfloat162*)(k+kv));
        float key=warp_sum(fmaf(x.x,ky.x,x.y*ky.y))*.125f;
        float m,z,scale;
        if(row==0){
            float sc[8];m=key;
            #pragma unroll
            for(int j=0;j<8;++j){
                float2 sk=__bfloat1622float2(*(const __nv_bfloat162*)(s+(gg*8+j)*64+lane*2));
                sc[j]=warp_sum(fmaf(x.x,sk.x,x.y*sk.y))*.125f;m=fmaxf(m,sc[j]);
            }
            scale=fast_exp2((key-m)*LOG2E);z=scale;
            #pragma unroll
            for(int j=0;j<8;++j)z+=fast_exp2((sc[j]-m)*LOG2E);
        }else{
            float old=l[hh*tq+qs+row];m=fmaxf(old,key);scale=fast_exp2((key-m)*LOG2E);z=scale+fast_exp2((old-m)*LOG2E);
        }
        float inv=__frcp_rn(z);float2 vv=__bfloat1622float2(*(const __nv_bfloat162*)(v+kv));
        float a=scale*inv;float2 old={0,0};if(row)old=__bfloat1622float2(*(const __nv_bfloat162*)(o+off));
        float oldWeight=row?fast_exp2((l[hh*tq+qs+row]-m)*LOG2E)*inv:0.f;
        *(u32*)(o+off)=packbf(fmaf(old.x,oldWeight,vv.x*a),fmaf(old.y,oldWeight,vv.y*a));
        if(!lane)l[hh*tq+qs+row]=m+fast_log2(z)*LN2;
    }
}
template<bool Fixed> static void execute(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
        bf* o,float* l,int b,int tq,int tk,int h,int g,int d,int mq,int mk){
    if(!tq)return;
    if(d==64 && (h/g)%6==0 && h/g<=16 && mk>0 && mq>0 && mq<=193 && mk<=193){
        bool eq=(tq==b*mq&&tk==b*mk&&mq==mk);
        bool ok=false;
        if(!eq && mq<=193)ok=coop_launch<6,false,1,Fixed>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk);
        if(ok)return;
    }

    if(d==64 && mk>0 && mq>0 && mq<=256 && mk<=256 && (h/g)%2==0){
        bool uniform=tq==b*mq && tk==b*mk && mq==mk;
        bool tiny_ok=true;
        bool ok=tiny_ok && (uniform?fdispatch<true,1,Fixed>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk):bands<false>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk));
        if(ok){
            if(!uniform && h/g<=16)short_edges<<<dim3(g,b),128>>>(q,k,v,s,cq,ck,o,l,tq,h,g);
            if(!uniform && h/g>16)unequal64<<<dim3(h,b),128>>>(q,k,v,s,cq,ck,o,l,tq,h,g);
            return;
        }
    }
    if(d==64 && mk>0 && mk<=256 && (h/g)%2==0){
        bool ok;
        if(mk<=128 && tq==b*mq && tk==b*mk)ok=tma_short_launch<2,2,true>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk);
        else if(mk<=128)ok=tma_short_launch<2,2,false>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk);
        else ok=tma_short_launch<2,4,false>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,mq,mk);
        if(ok){
            if(!(mk<=128 && tq==b*mq && tk==b*mk))
                tail64<<<dim3(h,b),128>>>(q,k,v,s,cq,ck,o,l,tq,h,g);
            return;
        }
    }
    if(b==1 && tq==tk && tq>=1024 && d!=64){
        if(d==128)mixed_long<128,128,1,Fixed>(q,k,v,s,o,l,tq,h,g);
        else mixed_long<256,64,1,Fixed>(q,k,v,s,o,l,tq,h,g);
        return;
    }
    dim3 grid((mq+3)/4,h,b);
    if(d==64)generic<64><<<grid,128>>>(q,k,v,s,cq,ck,o,l,tq,h,g);
    else if(d==128)generic<128><<<grid,128>>>(q,k,v,s,cq,ck,o,l,tq,h,g);
    else generic<256><<<grid,128>>>(q,k,v,s,cq,ck,o,l,tq,h,g);
}


extern "C" void solution(const bf* q,const bf* k,const bf* v,const bf* s,const int* cq,const int* ck,
        bf* o,float* l,int b,int tq,int tk,int h,int g,int d,int mq,int mk){
    if(h==48&&g==8)execute<true>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,d,mq,mk);
    else execute<false>(q,k,v,s,cq,ck,o,l,b,tq,tk,h,g,d,mq,mk);
}
