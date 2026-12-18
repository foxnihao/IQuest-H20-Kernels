#ifndef GF_WAIT
#define GF_WAIT 1
#endif
#ifndef GATE_LEAD
#define GATE_LEAD 0
#endif
#ifndef ROW_TILE
#define ROW_TILE 48
#endif
#ifndef PIPE_STAGES
#define PIPE_STAGES 3
#endif
#ifndef LATE_INPUT
#define LATE_INPUT 1
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float sigmoid(float gate) {
    float neg = -1.4426950408889634f*gate;
    float exponent, result;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(exponent) : "f"(neg));
    float denom=1.f+exponent;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(result) : "f"(denom));
    return result;
}
__device__ inline unsigned shared_addr(const void* p) { return __cvta_generic_to_shared(p); }

__device__ inline void wait_bar(const void* p, unsigned phase) {
    unsigned ok=0;
    do {
        asm volatile("{ .reg .pred done; mbarrier.try_wait.parity.shared::cta.b64 done,[%1],%2; selp.b32 %0,1,0,done; }"
                     :"=r"(ok):"r"(shared_addr(p)),"r"(phase):"memory");
    } while (!ok);
}

__device__ inline void tma(const CUtensorMap* map, void* dest, int k, int row, const void* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];"
        :: "r"(shared_addr(dest)),"l"(map),"r"(k),"r"(row),"r"(shared_addr(bar)):"memory");
}

__device__ inline uint64_t desc(const bf16* ptr) {
    return ((shared_addr(ptr)&0x3ffffu)>>4) | (uint64_t(1)<<16) | (uint64_t(64)<<32) | (uint64_t(1)<<62);
}

// A TMA stage stores one 64-element K panel per matrix row, swizzled by 128 bytes.
__device__ __forceinline__ unsigned swizzle_address(uint64_t desc,int r,int c) {
    const unsigned base=(desc&0x3fffu)<<4;
    return (base&~127u) + r*128 + (((base&127u)+2*c)^((r&7)*16));
}
template<int N>
__device__ __forceinline__ void warp_mma(float (&acc)[N/2],uint64_t w,uint64_t a) {
    unsigned lane=threadIdx.x%32, frag[4];
    unsigned wp=swizzle_address(w,16*(threadIdx.x/32)+lane%16,8*(lane/16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(frag[0]),"=r"(frag[1]),"=r"(frag[2]),"=r"(frag[3]):"r"(wp));
    #pragma unroll
    for(int n=0;n<N/8;n++) {
        unsigned b0,b1;
        unsigned ap=swizzle_address(a,8*n+lane%8,8*((lane/8)%2));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(b0),"=r"(b1):"r"(ap));
        float* c=acc+4*n;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(frag[0]),"r"(frag[1]),"r"(frag[2]),"r"(frag[3]),"r"(b0),"r"(b1));
    }
}
__device__ __forceinline__ void loadSideWeights(unsigned (&frag)[4], uint64_t w){
    unsigned lane=threadIdx.x%32;
    unsigned wp=swizzle_address(w,16*(threadIdx.x/32)+lane%16,8*(lane/16));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(frag[0]),"=r"(frag[1]),"=r"(frag[2]),"=r"(frag[3]):"r"(wp));
}
template<int N> __device__ __forceinline__ void loadSideInputs(unsigned (&op)[N/8][2],uint64_t a){
    const unsigned lane=threadIdx.x%32;
    #pragma unroll
    for (int n=0;n+1<N/8;n+=2) {
        unsigned ap=swizzle_address(a,8*n+lane%8+8*(lane/16),8*((lane/8)%2));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(op[n][0]),"=r"(op[n][1]),"=r"(op[n+1][0]),"=r"(op[n+1][1]):"r"(ap));
    }
    if constexpr(N%16) {
        constexpr int n=N/8-1;
        unsigned ap=swizzle_address(a,8*n+lane%8,8*((lane/8)%2));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(op[n][0]),"=r"(op[n][1]):"r"(ap));
    }
}
template<int N> __device__ __forceinline__ void applySide(float (&acc)[N/2],const unsigned (&frag)[4],const unsigned (&op)[N/8][2]){
    #pragma unroll
    for(int n=0;n<N/8;n++){
        float* c=acc+4*n;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(frag[0]),"r"(frag[1]),"r"(frag[2]),"r"(frag[3]),"r"(op[n][0]),"r"(op[n][1]));
    }
}
template<int N> __device__ inline void mma(float (&a)[N/2],uint64_t w,uint64_t x) { warp_mma<N>(a,w,x); }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) && !defined(FORCE_WARP)
template<> __device__ inline void mma<8>(float (&a)[4], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]) : "l"(w), "l"(x));
}
template<> __device__ inline void mma<16>(float (&a)[8], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]) : "l"(w), "l"(x));
}
template<> __device__ inline void mma<32>(float (&a)[16], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]) : "l"(w), "l"(x));
}
template<> __device__ inline void mma<64>(float (&a)[32], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]), "+f"(a[24]), "+f"(a[25]), "+f"(a[26]), "+f"(a[27]), "+f"(a[28]), "+f"(a[29]), "+f"(a[30]), "+f"(a[31]) : "l"(w), "l"(x));
}
template<> __device__ inline void mma<24>(float (&a)[12], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]) : "l"(w), "l"(x));
}
template<> __device__ inline void mma<40>(float (&a)[20], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]) : "l"(w), "l"(x));
}
template<> __device__ inline void mma<48>(float (&a)[24], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]) : "l"(w), "l"(x));
}
template<> __device__ inline void mma<56>(float (&a)[28], uint64_t w, uint64_t x) {
    asm volatile("{ .reg .pred p; setp.eq.u32 p,0,0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, %28, %29, p, 1,1,0,0; }"
                 : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]), "+f"(a[24]), "+f"(a[25]), "+f"(a[26]), "+f"(a[27]) : "l"(w), "l"(x));
}
template<> __device__ __forceinline__ void mma<72>(float (&acc)[36],uint64_t w,uint64_t a){
            asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},%36,%37,p,1,1,0,0;}"
                         :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]):"l"(w),"l"(a));
        }
template<> __device__ __forceinline__ void mma<80>(float (&acc)[40],uint64_t w,uint64_t a){
            asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39},%40,%41,p,1,1,0,0;}"
                         :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]):"l"(w),"l"(a));
        }
template<> __device__ __forceinline__ void mma<88>(float (&acc)[44],uint64_t w,uint64_t a){
            asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43},%44,%45,p,1,1,0,0;}"
                         :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]):"l"(w),"l"(a));
        }
template<> __device__ __forceinline__ void mma<96>(float (&acc)[48],uint64_t w,uint64_t a){
            asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},%48,%49,p,1,1,0,0;}"
                         :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]):"l"(w),"l"(a));
        }
template<> __device__ __forceinline__ void mma<104>(float (&acc)[52],uint64_t w,uint64_t a){
            asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51},%52,%53,p,1,1,0,0;}"
                         :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]):"l"(w),"l"(a));
        }
template<> __device__ __forceinline__ void mma<112>(float (&acc)[56],uint64_t w,uint64_t a){
            asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55},%56,%57,p,1,1,0,0;}"
                         :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]):"l"(w),"l"(a));
        }
template<> __device__ __forceinline__ void mma<120>(float (&acc)[60],uint64_t w,uint64_t a){
            asm volatile("{.reg .pred p;setp.ne.u32 p,1,0;wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59},%60,%61,p,1,1,0,0;}"
                         :"+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]),"+f"(acc[4]),"+f"(acc[5]),"+f"(acc[6]),"+f"(acc[7]),"+f"(acc[8]),"+f"(acc[9]),"+f"(acc[10]),"+f"(acc[11]),"+f"(acc[12]),"+f"(acc[13]),"+f"(acc[14]),"+f"(acc[15]),"+f"(acc[16]),"+f"(acc[17]),"+f"(acc[18]),"+f"(acc[19]),"+f"(acc[20]),"+f"(acc[21]),"+f"(acc[22]),"+f"(acc[23]),"+f"(acc[24]),"+f"(acc[25]),"+f"(acc[26]),"+f"(acc[27]),"+f"(acc[28]),"+f"(acc[29]),"+f"(acc[30]),"+f"(acc[31]),"+f"(acc[32]),"+f"(acc[33]),"+f"(acc[34]),"+f"(acc[35]),"+f"(acc[36]),"+f"(acc[37]),"+f"(acc[38]),"+f"(acc[39]),"+f"(acc[40]),"+f"(acc[41]),"+f"(acc[42]),"+f"(acc[43]),"+f"(acc[44]),"+f"(acc[45]),"+f"(acc[46]),"+f"(acc[47]),"+f"(acc[48]),"+f"(acc[49]),"+f"(acc[50]),"+f"(acc[51]),"+f"(acc[52]),"+f"(acc[53]),"+f"(acc[54]),"+f"(acc[55]),"+f"(acc[56]),"+f"(acc[57]),"+f"(acc[58]),"+f"(acc[59]):"l"(w),"l"(a));
        }
#endif

template<int BM,int BN,int ST>
__device__ inline void fill_stage(bf16* smem,unsigned long long* full,const CUtensorMap* a,const CUtensorMap* w,int k,int row,int ch){
    constexpr int bk=64, step=(BM+BN)*bk;
    int stage=k%ST;
    bf16* dst=smem+stage*step;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(shared_addr(full+stage)),"r"(step*2):"memory");
    tma(w,dst,k*bk,ch,full+stage);
    tma(a,dst+BN*bk,k*bk,row,full+stage);
}

template<int ACTIVE,int BM,int BN,int ST,int H,int I,bool VEC,int WAIT,int UNROLL>
__device__ __forceinline__ void calculate(bf16* smem,unsigned long long* full,const CUtensorMap* a,const CUtensorMap* w,
        const CUtensorMap* pm,const CUtensorMap* um,const CUtensorMap* dpm,const CUtensorMap* dum,unsigned long long* postbar,int expert,int row,int col,int end,const bf16* p,const bf16* u,bf16* dp,bf16* du) {
    constexpr int bk=64, step=(BM+BN)*bk, tiles=H/bk;
    int tid=threadIdx.x;
    bf16* sg=smem+(tiles%ST)*step;
    bf16* su=smem+((tiles+1)%ST)*step;
    float accum[BN/64][ACTIVE/2]={}; float side[ACTIVE/2]={};
    if(tid==0) {
        #pragma unroll
        for(int k=0;k<ST-1-WAIT;k++) fill_stage<BM,BN,ST>(smem,full,a,w,k,row,expert*I+col);
    }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) && !defined(FORCE_WARP)
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
#endif
    constexpr int loopUnroll=UNROLL;
    #pragma unroll loopUnroll
    for(int k=0;k<tiles;k++){
        int future=k+ST-1-WAIT;
        int stage=k%ST;
        if(future<tiles && tid==0) fill_stage<BM,BN,ST>(smem,full,a,w,future,row,expert*I+col);
        wait_bar(full+stage,(k/ST)&1);
        bf16* s=smem+stage*step;
        uint64_t dx=desc(s+BN*bk);
        #pragma unroll
        for(int b=0;b<BN/64;b++){
            uint64_t dw=desc(s+b*64*bk);
            unsigned frag[4],op[ACTIVE/8][2];
            loadSideWeights(frag,dw+6);
            
            #pragma unroll
            for(int kk=0;kk<3;kk++) mma<ACTIVE>(accum[b],dw+2*kk,dx+2*kk);
            loadSideInputs<ACTIVE>(op,dx+6);
            applySide<ACTIVE>(side,frag,op);
        }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) && !defined(FORCE_WARP)
asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(WAIT):"memory");
#else
        __syncthreads();
#endif
        if(k==tiles-ST+WAIT && tid==0){
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(shared_addr(postbar)),"r"(2*BM*64):"memory");
            tma(pm,sg,col,row,postbar);
        }
        if(k==tiles-ST+WAIT+1 && tid==0){
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(shared_addr(postbar)),"r"(2*BM*64):"memory");
            tma(um,su,col,row,postbar);
        }
    }
#if defined(__CUDA_ARCH_FEAT_SM90_ALL) && !defined(FORCE_WARP)
    asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#else
    __syncthreads();
#endif

    #pragma unroll
    for(int j=0;j<ACTIVE/2;j++)accum[0][j]+=side[j];
    wait_bar(postbar,0);
    const int lane=tid%32, warp=tid/32;
    uint64_t gd=desc(sg),ud=desc(su);
    #pragma unroll
    for(int g=0;g<ACTIVE/8;g++){
        const int rr=g*8+lane%8,cc=warp*16+8*((lane/8)%2);
        const auto ga=swizzle_address(gd,rr,cc),ua=swizzle_address(ud,rr,cc);
        unsigned gx,gy,ux,uy;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(gx),"=r"(gy):"r"(ga));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];":"=r"(ux),"=r"(uy):"r"(ua));
        const unsigned gates[2]={gx,gy},ups[2]={ux,uy};
        unsigned ox[2],oy[2];
        #pragma unroll
        for(int b=0;b<2;b++){
            float2 gs=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gates[b]));
            float2 us=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ups[b]));
            float s0=sigmoid(gs.x),s1=sigmoid(gs.y);
            float v0=gs.x*s0,v1=gs.y*s1;
            float a0=accum[0][g*4+b*2],a1=accum[0][g*4+b*2+1];
            auto x=__floats2bfloat162_rn(a0*us.x*(s0+v0*(1.f-s0)),a1*us.y*(s1+v1*(1.f-s1)));
            auto y=__floats2bfloat162_rn(a0*v0,a1*v1);
            ox[b]=*reinterpret_cast<unsigned*>(&x); oy[b]=*reinterpret_cast<unsigned*>(&y);
        }
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::"r"(ga),"r"(ox[0]),"r"(ox[1]):"memory");
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::"r"(ua),"r"(oy[0]),"r"(oy[1]):"memory");
    }
    if constexpr(ACTIVE==BM) {
        if(end-row>=BM) {
            asm volatile("fence.proxy.async.shared::cta;":::"memory");
            __syncthreads();
            if(tid==0) {
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];"::"l"(dpm),"r"(col),"r"(row),"r"(shared_addr(sg)):"memory");
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];"::"l"(dum),"r"(col),"r"(row),"r"(shared_addr(su)):"memory");
                asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;":::"memory");
            }
            return;
        }
    }
    __syncthreads();
    for(int j=tid;j<ACTIVE*8;j+=128){
        const int r=j/8,c=(j%8)*8;
        if(row+r<end){
            int ix=(row+r)*I+col+c;
            int sw=r*64+(c^((r&7)*8));
            *reinterpret_cast<uint4*>(dp+ix)=*reinterpret_cast<uint4*>(sg+sw);
            *reinterpret_cast<uint4*>(du+ix)=*reinterpret_cast<uint4*>(su+sw);
        }
    }
}

template<int BM> struct alignas(128) RowMaps {
    CUtensorMap a[BM/8],p[BM/8],u[BM/8],dp[BM/8],du[BM/8];
};
template<int BM,int BN,int ST,int H,int I,bool VEC,int GROUP,int WAIT,int UNROLL,int RESIDENT>
__global__ __launch_bounds__(128,RESIDENT) void coop(const __grid_constant__ RowMaps<BM> maps,const __grid_constant__ CUtensorMap w,
        const bf16* p,const bf16* u,const int* cu,bf16* dp,bf16* du,int e) {
    constexpr int nc=I/BN;
    const int slots=gridDim.x/nc, group=blockIdx.x/(GROUP*nc), first=group*GROUP;
    const int count=min(GROUP,slots-first), inner=blockIdx.x%(GROUP*nc);
    const int slot=first+inner%count,col=(inner/count)*BN;
    const int lane=threadIdx.x&31;
    int l=0, lo=0, end=0;
    for(int base=0;base<e;base+=32) {
        const int probe=base+lane;
        const int low=probe<e?cu[probe]:0, high=probe<e?cu[probe+1]:0;
        const unsigned owners=__ballot_sync(0xffffffffu,probe<e && low/BM+probe<=slot && slot<high/BM+probe+1);
        const int owner=max(__ffs(owners)-1,0);
        const int start=__shfl_sync(0xffffffffu,low,owner), stop=__shfl_sync(0xffffffffu,high,owner);
        if(owners) { l=base+owner; lo=start; end=stop; }
    }
    const int tile=slot-(lo/BM+l),len=end-lo,nt=(len+BM-1)/BM;
    if(tile>=nt)return;
    const int ng=(len+7)/8,base=ng/nt,extra=ng%nt;
    int row=lo+8*(tile*base+min(tile,extra));
    end=min(end,row+8*(base+(tile<extra)));

    extern __shared__ __align__(1024) unsigned char storage[];
    auto* s=reinterpret_cast<bf16*>(storage);
    __shared__ unsigned long long full[ST+1];
    if(threadIdx.x<=ST){
        int arrivals=threadIdx.x==ST?2:1;
        asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(shared_addr(full+threadIdx.x)),"r"(arrivals):"memory");
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if(end-row<=8) calculate<8,8,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[8/8-1],&w,&maps.p[8/8-1],&maps.u[8/8-1],&maps.dp[8/8-1],&maps.du[8/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=16 && BM>16) calculate<16,16,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[16/8-1],&w,&maps.p[16/8-1],&maps.u[16/8-1],&maps.dp[16/8-1],&maps.du[16/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=24 && BM>24) calculate<24,24,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[24/8-1],&w,&maps.p[24/8-1],&maps.u[24/8-1],&maps.dp[24/8-1],&maps.du[24/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=32 && BM>32) calculate<32,32,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[32/8-1],&w,&maps.p[32/8-1],&maps.u[32/8-1],&maps.dp[32/8-1],&maps.du[32/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=40 && BM>40) calculate<40,40,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[40/8-1],&w,&maps.p[40/8-1],&maps.u[40/8-1],&maps.dp[40/8-1],&maps.du[40/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=48 && BM>48) calculate<48,48,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[48/8-1],&w,&maps.p[48/8-1],&maps.u[48/8-1],&maps.dp[48/8-1],&maps.du[48/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=56 && BM>56) calculate<56,56,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[56/8-1],&w,&maps.p[56/8-1],&maps.u[56/8-1],&maps.dp[56/8-1],&maps.du[56/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=64 && BM>64) calculate<64,64,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[64/8-1],&w,&maps.p[64/8-1],&maps.u[64/8-1],&maps.dp[64/8-1],&maps.du[64/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=72 && BM>72) calculate<72,72,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[72/8-1],&w,&maps.p[72/8-1],&maps.u[72/8-1],&maps.dp[72/8-1],&maps.du[72/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=80 && BM>80) calculate<80,80,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[80/8-1],&w,&maps.p[80/8-1],&maps.u[80/8-1],&maps.dp[80/8-1],&maps.du[80/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=88 && BM>88) calculate<88,88,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[88/8-1],&w,&maps.p[88/8-1],&maps.u[88/8-1],&maps.dp[88/8-1],&maps.du[88/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=96 && BM>96) calculate<96,96,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[96/8-1],&w,&maps.p[96/8-1],&maps.u[96/8-1],&maps.dp[96/8-1],&maps.du[96/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=104 && BM>104) calculate<104,104,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[104/8-1],&w,&maps.p[104/8-1],&maps.u[104/8-1],&maps.dp[104/8-1],&maps.du[104/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else if(end-row<=112 && BM>112) calculate<112,112,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[112/8-1],&w,&maps.p[112/8-1],&maps.u[112/8-1],&maps.dp[112/8-1],&maps.du[112/8-1],full+ST,l,row,col,end,p,u,dp,du);
    else calculate<BM,BM,BN,ST,H,I,VEC,WAIT,UNROLL>(s,full,&maps.a[BM/8-1],&w,&maps.p[BM/8-1],&maps.u[BM/8-1],&maps.dp[BM/8-1],&maps.du[BM/8-1],full+ST,l,row,col,end,p,u,dp,du);
}
static CUresult make_map(CUtensorMap* map, const bf16* base, int rows,int h,int tile) {
    const cuuint64_t dims[2]={(unsigned)h,(unsigned)rows},stride[1]={2ull*h};
    const cuuint32_t box[2]={64,(unsigned)tile},elem[2]={1,1};
    using Encode=decltype(&cuTensorMapEncodeTiled);
    static const Encode encode=[](){
        void* entry=nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,nullptr);
        return reinterpret_cast<Encode>(entry);
    }();
    if(!encode) return CUDA_ERROR_NOT_SUPPORTED;
    return encode(map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<bf16*>(base),dims,stride,box,elem,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int BM,int BN,int ST,int H,int I,bool VEC,int GROUP,int WAIT,int UNROLL,int RESIDENT>
static int invoke(const bf16* dy,const bf16* w,const bf16* p,const bf16* u,const int* cu,bf16* dp,bf16* du,int m,int e){
    struct Maps{ RowMaps<BM> maps{}; CUtensorMap b{}; const bf16* dptr=nullptr; const bf16* duptr=nullptr; int destrows=0; const bf16* pptr=nullptr; const bf16* uptr=nullptr; int outrows=0; const bf16* dy=nullptr; const bf16* wd=nullptr; int m=0,e=0; };
    static thread_local Maps cache;
    if(cache.dy!=dy||cache.m!=m){ for(int n=8;n<=BM;n+=8)if(make_map(&cache.maps.a[n/8-1],dy,m,H,n)!=CUDA_SUCCESS)return -1; cache.dy=dy;cache.m=m; }
    if(cache.wd!=w||cache.e!=e){ if(make_map(&cache.b,w,e*I,H,BN)!=CUDA_SUCCESS)return -1; cache.wd=w;cache.e=e; }
    if(cache.pptr!=p||cache.uptr!=u||cache.outrows!=m){
        for(int n=8;n<=BM;n+=8){
            if(make_map(&cache.maps.p[n/8-1],p,m,I,n)!=CUDA_SUCCESS ||
               make_map(&cache.maps.u[n/8-1],u,m,I,n)!=CUDA_SUCCESS)return -1;
        }
        cache.pptr=p;cache.uptr=u;cache.outrows=m;
    }
    if(cache.dptr!=dp || cache.duptr!=du || cache.destrows!=m) {
        for(int n=8;n<=BM;n+=8) {
            if(make_map(&cache.maps.dp[n/8-1],dp,m,I,n)!=CUDA_SUCCESS || make_map(&cache.maps.du[n/8-1],du,m,I,n)!=CUDA_SUCCESS) return -1;
        }
        cache.dptr=dp; cache.duptr=du; cache.destrows=m;
    }
    constexpr int bytes=2*(BN+BM)*64*ST+(LATE_INPUT?0:4*BM*BN);
    if constexpr(bytes>=48000){static const auto ok=cudaFuncSetAttribute(coop<BM,BN,ST,H,I,VEC,GROUP,WAIT,UNROLL,RESIDENT>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes); if(ok!=cudaSuccess)return ok;}
    coop<BM,BN,ST,H,I,VEC,GROUP,WAIT,UNROLL,RESIDENT><<<(m/BM+e)*(I/BN),128,bytes>>>(cache.maps,cache.b,p,u,cu,dp,du,e);
    return cudaPeekAtLastError();
}


extern "C" void solution(const bf16* dy,const bf16* w,const bf16* p,const bf16* u,
                         const int* cu,bf16* dp,bf16* du,int m,int h,int i,int e) {
    if(m==0 || e==0)return;
    if(h==1536 && i==1536){
        if(m<32768)invoke<80,64,3,1536,1536,true,1,1,12,3>(dy,w,p,u,cu,dp,du,m,e);
        else invoke<120,64,3,1536,1536,true,1,1,8,2>(dy,w,p,u,cu,dp,du,m,e);
    } else if(h==3072 && i==2560){
        if(m<32768)invoke<120,64,3,3072,2560,true,1,1,12,3>(dy,w,p,u,cu,dp,du,m,e);
        else invoke<120,64,3,3072,2560,true,1,1,8,2>(dy,w,p,u,cu,dp,du,m,e);
    }
}
