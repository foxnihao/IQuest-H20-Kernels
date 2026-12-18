#include <type_traits>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <cuda.h>
namespace portable_hopper {
#define PREFETCH 1
#define STREAM 1
#define DSTAGES 2
#define WTHREADS 256
#define GROUPS 1
#define STAGES 2
#define PTHREADS 512
#define SPAD 0
#define FWGRID 1
#define WGGRID 4
#define VECTOR_Y 1
#define VECTOR_F 1
#define VECTOR_D 1
#define DVCOL 1
#define PIPE_G 1
#define PIPE_F 1
#define PST_G 3
#define PST_F 3
#define LASTSTYLE 2

using bf = __nv_bfloat16;
using u8 = unsigned char;
using u32 = unsigned;
using u64 = unsigned long long;

struct Route { int first, count, tile; };
__global__ void routes(const int* counts,Route* route,int* table,int experts,int capacity){
    if(!threadIdx.x){
        int first=0,tile=0;
        for(int e=0;e<experts;e++){
            int n=counts[e];route[e]={first,n,tile};first+=n;tile+=(n+127)/128;
        }
        route[experts]={first,0,tile};
    }
    __syncthreads();
    for(int rb=threadIdx.x;rb<capacity;rb+=blockDim.x){
        int4 row=make_int4(0,0,0,0);
        if(rb<route[experts].tile){
            int left=0,right=experts;
            while(right-left>1){int mid=(left+right)/2;if(route[mid].tile<=rb)left=mid;else right=mid;}
            Route g=route[left];int pos=(rb-g.tile)*128;
            row=make_int4(g.first+pos,min(128,g.count-pos),left,g.tile);
        }
        ((int4*)table)[rb]=row;
    }
}
struct Packed { u8* data; float* scale; };
__device__ __forceinline__ int sw(int r,int c){return r*128+(c^((r&7)*16));}
__device__ __forceinline__ float warpmax(float x){
    #pragma unroll
    for(int i=16;i;i/=2)x=fmaxf(x,__shfl_xor_sync(~0u,x,i));
    return x;
}
__device__ __forceinline__ u32 cvt4(float a,float b,float c,float d,float scale){
    __nv_fp8x2_storage_t lo=__nv_cvt_float2_to_fp8x2(make_float2(a*scale,b*scale),__NV_SATFINITE,__NV_E4M3);
    __nv_fp8x2_storage_t hi=__nv_cvt_float2_to_fp8x2(make_float2(c*scale,d*scale),__NV_SATFINITE,__NV_E4M3);
    return (u32)lo|((u32)hi<<16);
}
// Both orientations retain the expert-local 128 boundaries. A block holds one 128x128 tile.
__device__ inline float fast_tanh(float x){
    float result;asm("tanh.approx.f32 %0,%1;":"=f"(result):"f"(x));return result;
}
template<bool Weight,bool Forward,bool Transpose,int Op=0>
__global__ void pack(const bf* src,Packed forward,Packed trans,const Route* route,const int* owner,
                     int experts,int rows,int cols,const bf* aux=nullptr,const float* probs=nullptr){
    __shared__ bf values[128][128+SPAD];
    __shared__ float srow[128],scol[128];
    int rb=blockIdx.y, cb=blockIdx.x, tid=threadIdx.x;
    int base,valid;
    if constexpr(Weight){base=rb*128;valid=min(128,rows-base);}
    else {
        int4 row=((const int4*)owner)[rb];if(!row.y)return;
        base=row.x;valid=row.y;
    }
    int lane=tid%32,warp=tid/32;
    #pragma unroll
    for(int it=0;it<128/(PTHREADS/32);it++){
        int rr=it*(PTHREADS/32)+warp, cc=lane*4;
        uint2 v=make_uint2(0,0);
        if(rr<valid){
            size_t idx=(size_t)(base+rr)*cols+cb*128+cc;
            if constexpr(Op==1){
                uint4 pre=*(const uint4*)(src+2*idx);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<4;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=__frcp_rn(1.f+__expf(-g));
                    ((bf*)&v)[u]=bf((10.f*tg*sig)*(10.f*tu));
                }
            }else if constexpr(Op==2){
                uint2 pre=*(const uint2*)(src+idx);
                auto da=*(const __nv_bfloat162*)(aux+idx/2);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<2;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]),d=u?float(da.y):float(da.x);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=__frcp_rn(1.f+__expf(-g)),ga=10.f*tg*sig;
                    ((bf*)&v)[2*u]=bf(d*(10.f*tu)*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                    ((bf*)&v)[2*u+1]=bf(d*ga*(1.f-tu*tu));
                }
            }else if constexpr(Op==3){
                v=*(const uint2*)(src+idx);float p=probs[base+rr];
                #pragma unroll
                for(int u=0;u<4;u++)((bf*)&v)[u]=bf(p*float(((bf*)&v)[u]));
            }else v=*(const uint2*)(src+idx);
        }
        *(uint2*)&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)]=v;
        if constexpr(Forward || Weight){
            u32 mx=__vmaxu2(v.x&0x7fff7fff,v.y&0x7fff7fff);
            mx=__reduce_max_sync(~0u,max(mx>>16,mx&65535));
            if(!lane)srow[rr]=float(__ushort_as_bfloat16((unsigned short)mx));
        }
    }
    __syncthreads();
    if constexpr(Weight){
        if(!warp){
            float m=0.0001f;
            #pragma unroll
            for(int j=0;j<4;j++)m=fmaxf(m,srow[lane+32*j]);
            m=warpmax(m)*(1.f/448.f);
            if(!lane)scol[0]=m;
        }
    } else if constexpr(Transpose){
        constexpr int parts=PTHREADS/128;
        __shared__ unsigned short maxima[parts][128];
        int col=tid%128,part=tid/128;u32 mx=0;
        #pragma unroll 8
        for(int i=part;i<128;i+=parts)mx=max(mx,(u32)(__bfloat16_as_ushort(values[i][(col) ^ (((((i)>>2) )&31)*4)])&0x7fff));
        maxima[part][col]=mx;
        __syncthreads();
        if(!part){
            #pragma unroll
            for(int j=1;j<parts;j++)mx=max(mx,(u32)maxima[j][col]);
            scol[col]=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)mx)))*(1.f/448.f);
        }
    }
    __syncthreads();
    size_t id=(size_t)rb*(cols/128)+cb;
    if(tid<128){
        if constexpr(Forward){
            float scale=Weight?scol[0]:fmaxf(1e-4f,srow[tid])*(1.f/448.f);
            ((float*)(forward.data+(id*2+tid/64)*9216+8192))[tid%64]=scale;srow[tid]=scale;
        }
        if constexpr(Transpose)((float*)(trans.data+(id*2+tid/64)*9216+8192))[tid%64]=Weight?scol[0]:scol[tid];
    }
    __syncthreads();
    #pragma unroll
    for(int it=0;it<128/(PTHREADS/32);it++){
        int rr=it*(PTHREADS/32)+warp, cc=lane*4;
        if constexpr(Forward){
            float scale=1.f/srow[rr];bf* a=&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)];
            *(u32*)(forward.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(a[0]),float(a[1]),float(a[2]),float(a[3]),scale);
        }
        if constexpr(Transpose){
            float scale=1.f/(Weight?scol[0]:scol[rr]);
            *(u32*)(trans.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(values[cc][(rr) ^ (((((cc)>>2) )&31)*4)]),float(values[cc+1][(rr) ^ (((((cc+1)>>2) )&31)*4)]),float(values[cc+2][(rr) ^ (((((cc+2)>>2) )&31)*4)]),float(values[cc+3][(rr) ^ (((((cc+3)>>2) )&31)*4)]),scale);
        }
    }
}

__global__ void weight_pack(const bf* src,Packed normal,Packed trans,int cols){
    __shared__ u32 bytes[128][33];
    __shared__ u32 maxima[WTHREADS/32];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    int tr=blockIdx.y,tc=blockIdx.x;
    size_t tile=(size_t)tr*(cols/128)+tc;
    uint4 vals[2048/WTHREADS];u32 packedMax=0;
    #pragma unroll
    for(int i=0;i<2048/WTHREADS;i++){
        int index=i*WTHREADS+tid,row=index/16,col=(index%16)*8;
        uint4 word=*(const uint4*)(src+(size_t)(tr*128+row)*cols+tc*128+col);
        vals[i]=word;
        #pragma unroll
        for(int j=0;j<4;j++)packedMax=__vmaxu2(packedMax,((u32*)&word)[j]&0x7fff7fff);
    }
    u32 mx=__reduce_max_sync(~0u,max(packedMax>>16,packedMax&65535));if(!lane)maxima[warp]=mx;__syncthreads();
    if(!warp){mx=lane<WTHREADS/32?maxima[lane]:0;mx=__reduce_max_sync(~0u,mx);if(!lane)maxima[0]=mx;}
    __syncthreads();float scale=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)maxima[0])))*(1.f/448.f),inv=1.f/scale;
    if(tid<2){
        size_t off=(tile*2+tid)*9216+8192;
        ((float*)(normal.data+off))[0]=scale;
        ((float*)(trans.data+off))[0]=scale;
    }
    #pragma unroll
    for(int i=0;i<2048/WTHREADS;i++){
        int index=i*WTHREADS+tid,row=index/16,col=(index%16)*8;
        uint4 v=vals[i];bf* x=(bf*)&v;
        u32 a=cvt4(float(x[0]),float(x[1]),float(x[2]),float(x[3]),inv);
        u32 b=cvt4(float(x[4]),float(x[5]),float(x[6]),float(x[7]),inv);
        *(uint2*)(normal.data+(tile*2+row/64)*9216+sw(row%64,col))=make_uint2(a,b);
        bytes[row][col/4]=a;bytes[row][col/4+1]=b;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<1024/WTHREADS;i++){
        int row=(i*(WTHREADS/32)+warp)*4,col=lane*4;
        u32 a=bytes[col][row/4], b=bytes[col+1][row/4],c=bytes[col+2][row/4],d=bytes[col+3][row/4];
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned lo=__byte_perm(a,b,0x4440+0x11*j),hi=__byte_perm(c,d,0x4440+0x11*j);
            u32 four=__byte_perm(lo,hi,0x5410);
            *(u32*)(trans.data+(tile*2+row/64)*9216+sw(row%64+j,col))=four;
        }
    }
}

enum Direction { Fwd, Dgrad, Wgrad, FwdY };
static const char nativePtx[]=R"HOPPER(
.version 9.0
.target sm_90a
.address_size 64
.extern .shared .align 1024 .b8 storage[];
.visible .entry _Z6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_(
.param .align 8 .b8 arg0[16],
.param .align 8 .b8 arg1[16],
.param .u64 arg2,
.param .u64 arg3,
.param .u64 arg4,
.param .u64 arg5,
.param .u64 arg6,
.param .u32 arg7,
.param .u32 arg8,
.param .u32 arg9,
.param .u32 arg10,
.param .u64 arg11,
.param .u64 arg12,
.param .u64 arg13
)
{
.reg .pred 	p<58>;
.reg .b16 	%rs<185>;
.reg .f32 	f<3151>;
.reg .b32 	r<1118>;
.reg .b64 	a<390>;
.shared .align 8 .b8 _ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars[24];
ld.param.u64 	a32,[arg2];
ld.param.u64 	a34,[arg6];
ld.param.u32 	r105,[arg8];
ld.param.u32 	r106,[arg9];
ld.param.u64 	a33,[arg13];
ld.param.u64 	a30,[arg1];
ld.param.u64 	a28,[arg0];
cvta.to.global.u64 	a1,a32;
cvta.to.global.u64 	a2,a33;
mov.u32 	r1,%ctaid.x;
mov.u32 	r115,%ctaid.y;
and.b32  	r2,r115,1;
shr.u32 	r116,r115,31;
add.s32 	r117,r115,r116;
shr.s32 	r3,r117,1;
mov.u32 	r4,%tid.x;
shr.s32 	r118,r4,31;
shr.u32 	r119,r118,27;
add.s32 	r120,r4,r119;
and.b32  	r121,r120,-32;
sub.s32 	r5,r4,r121;
cvta.to.global.u64 	a35,a34;
mul.wide.s32 	a36,r3,16;
add.s64 	a37,a35,a36;
ld.global.v4.u32 	{r122,r123,r124,r125},[a37];
setp.eq.s32 	p1,r123,0;
mov.u32 	r19,0;
mov.u32 	r22,r19;
mov.u32 	r21,r19;
mov.u32 	r23,r19;
mov.u32 	r24,r19;
mov.u32 	r1109,r19;
@p1 bra 	$L__BB9_2;
shr.s32 	r126,r105,31;
shr.u32 	r127,r126,25;
add.s32 	r128,r105,r127;
shr.s32 	r129,r128,7;
shr.u32 	r130,r1,31;
add.s32 	r131,r1,r130;
shr.s32 	r132,r131,1;
mad.lo.s32 	r133,r124,r129,r132;
shr.s32 	r134,r106,31;
shr.u32 	r135,r134,25;
add.s32 	r136,r106,r135;
shr.s32 	r23,r136,7;
mul.lo.s32 	r21,r133,r23;
mul.lo.s32 	r19,r23,r3;
mov.u32 	r22,1;
mov.u32 	r24,r122;
mov.u32 	r1109,r123;
$L__BB9_2:
shl.b32 	r27,r2,6;
setp.le.s32 	p2,r1109,r27;
@p2 bra 	$L__BB9_94;
setp.gt.s32 	p3,r4,2;
@p3 bra 	$L__BB9_5;
shl.b32 	r138,r4,3;
mov.u32 	r139,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r137,r139,r138;
mbarrier.init.shared::cta.b64 [r137],1;
$L__BB9_5:
bar.sync 	0;
setp.ne.s32 	p4,r4,0;
@p4 bra 	$L__BB9_9;
fence.proxy.async.shared::cta;
setp.lt.s32 	p5,r23,1;
@p5 bra 	$L__BB9_9;
cvt.u64.u32 	a5,r2;
shr.u32 	r141,r1,31;
add.s32 	r142,r1,r141;
and.b32  	r143,r142,-2;
sub.s32 	r144,r1,r143;
cvt.s64.s32 	a6,r144;
min.s32 	r34,r23,3;
mov.u32 	r1110,0;
$L__BB9_8:
mad.lo.s32 	r153,r1110,r22,r19;
mad.lo.s32 	r154,r1110,r22,r21;
mul.wide.u32 	a40,r1110,-1431655765;
shr.u64 	a41,a40,33;
cvt.u32.u64 	r155,a41;
mul.lo.s32 	r156,r155,3;
sub.s32 	r157,r1110,r156;
shl.b32 	r158,r157,3;
mov.u32 	r159,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r152,r159,r158;
mov.u32 	r146,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r152],r146;
mul.wide.s32 	a42,r153,2;
or.b64  	a43,a42,a5;
mul.lo.s64 	a44,a43,9216;
add.s64 	a38,a28,a44;
mov.u32 	r160,storage;
mad.lo.s32 	r147,r157,18432,r160;
mov.u32 	r148,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r147],[a38],r148,[r152];
mul.wide.s32 	a45,r154,2;
add.s64 	a46,a45,a6;
mul.lo.s64 	a47,a46,9216;
add.s64 	a39,a30,a47;
add.s32 	r150,r147,9216;
mov.u32 	r151,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r150],[a39],r151,[r152];
add.s32 	r1110,r1110,1;
setp.lt.s32 	p6,r1110,r34;
@p6 bra 	$L__BB9_8;
$L__BB9_9:
mov.u32 	r161,storage;
shr.u32 	r162,r161,4;
and.b32  	r163,r162,16383;
mov.u32 	r164,31;
mov.u32 	r165,0;
mov.u32 	r166,-1;
shfl.sync.idx.b32 	r167|p7,r163,r165,r164,r166;
or.b32  	r38,r167,65536;
sub.s32 	r39,r1109,r27;
setp.lt.s32 	p8,r39,9;
@p8 bra 	$L__BB9_83;
bra.uni 	$L__BB9_10;
$L__BB9_83:
setp.gt.s32 	p52,r23,0;
@p52 bra 	$L__BB9_85;
bra.uni 	$L__BB9_84;
$L__BB9_85:
shr.s32 	r959,r5,31;
shr.u32 	r960,r959,30;
add.s32 	r961,r5,r960;
and.b32  	r962,r961,2147483644;
sub.s32 	r963,r5,r962;
shl.b32 	r97,r963,1;
cvt.u64.u32 	a26,r2;
shr.u32 	r964,r1,31;
add.s32 	r965,r1,r964;
and.b32  	r966,r965,-2;
sub.s32 	r967,r1,r966;
cvt.s64.s32 	a27,r967;
mov.u32 	r1117,0;
mov.f32 	f3147,0f00000000;
shl.b32 	r983,r97,2;
mov.f32 	f3148,f3147;
mov.f32 	f3149,f3147;
mov.f32 	f3150,f3147;
$L__BB9_86:
mul.wide.u32 	a348,r1117,-1431655765;
shr.u64 	a349,a348,33;
cvt.u32.u64 	r968,a349;
and.b32  	r99,r968,1;
mul.lo.s32 	r969,r968,3;
sub.s32 	r100,r1117,r969;
shl.b32 	r970,r100,3;
mov.u32 	r971,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r101,r971,r970;
$L__BB9_87:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r101],r99; selp.b32 r972,1,0,p;}
setp.eq.s32 	p53,r972,0;
@p53 bra 	$L__BB9_87;
mov.u32 	r975,0;
mad.lo.s32 	r980,r100,18432,r161;
ld.shared.f32 	f2788,[r980+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r981,r100,1152,r38;
add.s32 	r982,r981,576;
cvt.u64.u32 	a358,r982;
or.b64  	a350,a358,4611686293305294848;
cvt.u64.u32 	a359,r981;
or.b64  	a351,a359,4611686293305294848;
mov.f32 	f2764,0f00000000;
mov.f32 	f2765,f2764;
mov.f32 	f2766,f2764;
mov.f32 	f2767,f2764;
{.reg .pred p;setp.ne.u32 p,r975,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2764,f2765,f2766,f2767},a350,a351,p,1,1;}
add.s32 	r984,r980,r983;
add.s32 	r985,r981,578;
cvt.u64.u32 	a360,r985;
or.b64  	a352,a360,4611686293305294848;
add.s32 	r986,r981,2;
cvt.u64.u32 	a361,r986;
or.b64  	a353,a361,4611686293305294848;
mov.u32 	r978,1;
{.reg .pred p;setp.ne.u32 p,r978,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2764,f2765,f2766,f2767},a352,a353,p,1,1;}
add.s32 	r987,r981,580;
cvt.u64.u32 	a362,r987;
or.b64  	a354,a362,4611686293305294848;
add.s32 	r988,r981,4;
cvt.u64.u32 	a363,r988;
or.b64  	a355,a363,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r978,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2764,f2765,f2766,f2767},a354,a355,p,1,1;}
add.s32 	r989,r981,582;
cvt.u64.u32 	a364,r989;
or.b64  	a356,a364,4611686293305294848;
add.s32 	r990,r981,6;
cvt.u64.u32 	a365,r990;
or.b64  	a357,a365,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r978,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2764,f2765,f2766,f2767},a356,a357,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2789,f2790},[r984+8192];
mul.f32 	f2793,f2788,f2789;
fma.rn.f32 	f3147,f2764,f2793,f3147;
mul.f32 	f2794,f2788,f2790;
fma.rn.f32 	f3148,f2765,f2794,f3148;
fma.rn.f32 	f3149,f2766,f2793,f3149;
fma.rn.f32 	f3150,f2767,f2794,f3150;
bar.sync 	0;
@p4 bra 	$L__BB9_91;
add.s32 	r102,r1117,3;
setp.ge.s32 	p55,r102,r23;
@p55 bra 	$L__BB9_91;
mul.wide.u32 	a368,r102,-1431655765;
shr.u64 	a369,a368,33;
cvt.u32.u64 	r999,a369;
mul.lo.s32 	r1000,r999,3;
sub.s32 	r1001,r102,r1000;
mad.lo.s32 	r1002,r102,r22,r19;
mad.lo.s32 	r1003,r102,r22,r21;
shl.b32 	r1004,r1001,3;
add.s32 	r998,r971,r1004;
mov.u32 	r992,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r998],r992;
mul.wide.s32 	a370,r1002,2;
or.b64  	a371,a370,a26;
mul.lo.s64 	a372,a371,9216;
add.s64 	a366,a28,a372;
mad.lo.s32 	r993,r1001,18432,r161;
mov.u32 	r994,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r993],[a366],r994,[r998];
mul.wide.s32 	a373,r1003,2;
add.s64 	a374,a373,a27;
mul.lo.s64 	a375,a374,9216;
add.s64 	a367,a30,a375;
add.s32 	r996,r993,9216;
mov.u32 	r997,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r996],[a367],r997,[r998];
$L__BB9_91:
add.s32 	r1117,r1117,1;
setp.lt.s32 	p56,r1117,r23;
@p56 bra 	$L__BB9_86;
bra.uni 	$L__BB9_92;
$L__BB9_10:
setp.lt.s32 	p9,r39,17;
@p9 bra 	$L__BB9_72;
bra.uni 	$L__BB9_11;
$L__BB9_72:
setp.gt.s32 	p46,r23,0;
@p46 bra 	$L__BB9_74;
bra.uni 	$L__BB9_73;
$L__BB9_74:
shr.s32 	r817,r5,31;
shr.u32 	r818,r817,30;
add.s32 	r819,r5,r818;
and.b32  	r820,r819,2147483644;
sub.s32 	r821,r5,r820;
shl.b32 	r89,r821,1;
cvt.u64.u32 	a24,r2;
shr.u32 	r822,r1,31;
add.s32 	r823,r1,r822;
and.b32  	r824,r823,-2;
sub.s32 	r825,r1,r824;
cvt.s64.s32 	a25,r825;
mov.u32 	r1116,0;
mov.f32 	f3135,0f00000000;
shl.b32 	r841,r89,2;
mov.f32 	f3136,f3135;
mov.f32 	f3137,f3135;
mov.f32 	f3138,f3135;
mov.f32 	f3139,f3135;
mov.f32 	f3140,f3135;
mov.f32 	f3141,f3135;
mov.f32 	f3142,f3135;
$L__BB9_75:
mul.wide.u32 	a306,r1116,-1431655765;
shr.u64 	a307,a306,33;
cvt.u32.u64 	r826,a307;
and.b32  	r91,r826,1;
mul.lo.s32 	r827,r826,3;
sub.s32 	r92,r1116,r827;
shl.b32 	r828,r92,3;
mov.u32 	r829,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r93,r829,r828;
$L__BB9_76:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r93],r91; selp.b32 r830,1,0,p;}
setp.eq.s32 	p47,r830,0;
@p47 bra 	$L__BB9_76;
mov.u32 	r833,0;
mad.lo.s32 	r838,r92,18432,r161;
ld.shared.f32 	f2671,[r838+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r839,r92,1152,r38;
add.s32 	r840,r839,576;
cvt.u64.u32 	a316,r840;
or.b64  	a308,a316,4611686293305294848;
cvt.u64.u32 	a317,r839;
or.b64  	a309,a317,4611686293305294848;
mov.f32 	f2623,0f00000000;
mov.f32 	f2624,f2623;
mov.f32 	f2625,f2623;
mov.f32 	f2626,f2623;
mov.f32 	f2627,f2623;
mov.f32 	f2628,f2623;
mov.f32 	f2629,f2623;
mov.f32 	f2630,f2623;
{.reg .pred p;setp.ne.u32 p,r833,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2623,f2624,f2625,f2626,f2627,f2628,f2629,f2630},a308,a309,p,1,1;}
add.s32 	r842,r838,r841;
add.s32 	r843,r839,578;
cvt.u64.u32 	a318,r843;
or.b64  	a310,a318,4611686293305294848;
add.s32 	r844,r839,2;
cvt.u64.u32 	a319,r844;
or.b64  	a311,a319,4611686293305294848;
mov.u32 	r836,1;
{.reg .pred p;setp.ne.u32 p,r836,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2623,f2624,f2625,f2626,f2627,f2628,f2629,f2630},a310,a311,p,1,1;}
add.s32 	r845,r839,580;
cvt.u64.u32 	a320,r845;
or.b64  	a312,a320,4611686293305294848;
add.s32 	r846,r839,4;
cvt.u64.u32 	a321,r846;
or.b64  	a313,a321,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r836,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2623,f2624,f2625,f2626,f2627,f2628,f2629,f2630},a312,a313,p,1,1;}
add.s32 	r847,r839,582;
cvt.u64.u32 	a322,r847;
or.b64  	a314,a322,4611686293305294848;
add.s32 	r848,r839,6;
cvt.u64.u32 	a323,r848;
or.b64  	a315,a323,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r836,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2623,f2624,f2625,f2626,f2627,f2628,f2629,f2630},a314,a315,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2672,f2673},[r842+8192];
mul.f32 	f2676,f2671,f2672;
fma.rn.f32 	f3135,f2623,f2676,f3135;
mul.f32 	f2677,f2671,f2673;
fma.rn.f32 	f3136,f2624,f2677,f3136;
fma.rn.f32 	f3137,f2625,f2676,f3137;
fma.rn.f32 	f3138,f2626,f2677,f3138;
ld.shared.v2.f32 	{f2678,f2679},[r842+8224];
mul.f32 	f2682,f2671,f2678;
fma.rn.f32 	f3139,f2627,f2682,f3139;
mul.f32 	f2683,f2671,f2679;
fma.rn.f32 	f3140,f2628,f2683,f3140;
fma.rn.f32 	f3141,f2629,f2682,f3141;
fma.rn.f32 	f3142,f2630,f2683,f3142;
bar.sync 	0;
@p4 bra 	$L__BB9_80;
add.s32 	r94,r1116,3;
setp.ge.s32 	p49,r94,r23;
@p49 bra 	$L__BB9_80;
mul.wide.u32 	a326,r94,-1431655765;
shr.u64 	a327,a326,33;
cvt.u32.u64 	r857,a327;
mul.lo.s32 	r858,r857,3;
sub.s32 	r859,r94,r858;
mad.lo.s32 	r860,r94,r22,r19;
mad.lo.s32 	r861,r94,r22,r21;
shl.b32 	r862,r859,3;
add.s32 	r856,r829,r862;
mov.u32 	r850,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r856],r850;
mul.wide.s32 	a328,r860,2;
or.b64  	a329,a328,a24;
mul.lo.s64 	a330,a329,9216;
add.s64 	a324,a28,a330;
mad.lo.s32 	r851,r859,18432,r161;
mov.u32 	r852,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r851],[a324],r852,[r856];
mul.wide.s32 	a331,r861,2;
add.s64 	a332,a331,a25;
mul.lo.s64 	a333,a332,9216;
add.s64 	a325,a30,a333;
add.s32 	r854,r851,9216;
mov.u32 	r855,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r854],[a325],r855,[r856];
$L__BB9_80:
add.s32 	r1116,r1116,1;
setp.lt.s32 	p50,r1116,r23;
@p50 bra 	$L__BB9_75;
bra.uni 	$L__BB9_81;
$L__BB9_11:
setp.lt.s32 	p10,r39,33;
@p10 bra 	$L__BB9_59;
bra.uni 	$L__BB9_12;
$L__BB9_59:
setp.gt.s32 	p39,r23,0;
@p39 bra 	$L__BB9_61;
bra.uni 	$L__BB9_60;
$L__BB9_61:
shr.s32 	r690,r5,31;
shr.u32 	r691,r690,30;
add.s32 	r692,r5,r691;
and.b32  	r693,r692,2147483644;
sub.s32 	r694,r5,r693;
shl.b32 	r78,r694,1;
cvt.u64.u32 	a18,r2;
shr.u32 	r695,r1,31;
add.s32 	r696,r1,r695;
and.b32  	r697,r696,-2;
sub.s32 	r698,r1,r697;
cvt.s64.s32 	a19,r698;
mov.u32 	r1115,0;
mov.f32 	f3111,0f00000000;
shl.b32 	r714,r78,2;
mov.f32 	f3112,f3111;
mov.f32 	f3113,f3111;
mov.f32 	f3114,f3111;
mov.f32 	f3115,f3111;
mov.f32 	f3116,f3111;
mov.f32 	f3117,f3111;
mov.f32 	f3118,f3111;
mov.f32 	f3119,f3111;
mov.f32 	f3120,f3111;
mov.f32 	f3121,f3111;
mov.f32 	f3122,f3111;
mov.f32 	f3123,f3111;
mov.f32 	f3124,f3111;
mov.f32 	f3125,f3111;
mov.f32 	f3126,f3111;
$L__BB9_62:
mul.wide.u32 	a256,r1115,-1431655765;
shr.u64 	a257,a256,33;
cvt.u32.u64 	r699,a257;
and.b32  	r80,r699,1;
mul.lo.s32 	r700,r699,3;
sub.s32 	r81,r1115,r700;
shl.b32 	r701,r81,3;
mov.u32 	r702,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r82,r702,r701;
$L__BB9_63:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r82],r80; selp.b32 r703,1,0,p;}
setp.eq.s32 	p40,r703,0;
@p40 bra 	$L__BB9_63;
mov.u32 	r706,0;
mad.lo.s32 	r711,r81,18432,r161;
ld.shared.f32 	f2438,[r711+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r712,r81,1152,r38;
add.s32 	r713,r712,576;
cvt.u64.u32 	a266,r713;
or.b64  	a258,a266,4611686293305294848;
cvt.u64.u32 	a267,r712;
or.b64  	a259,a267,4611686293305294848;
mov.f32 	f2342,0f00000000;
mov.f32 	f2343,f2342;
mov.f32 	f2344,f2342;
mov.f32 	f2345,f2342;
mov.f32 	f2346,f2342;
mov.f32 	f2347,f2342;
mov.f32 	f2348,f2342;
mov.f32 	f2349,f2342;
mov.f32 	f2350,f2342;
mov.f32 	f2351,f2342;
mov.f32 	f2352,f2342;
mov.f32 	f2353,f2342;
mov.f32 	f2354,f2342;
mov.f32 	f2355,f2342;
mov.f32 	f2356,f2342;
mov.f32 	f2357,f2342;
{.reg .pred p;setp.ne.u32 p,r706,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2342,f2343,f2344,f2345,f2346,f2347,f2348,f2349,f2350,f2351,f2352,f2353,f2354,f2355,f2356,f2357},a258,a259,p,1,1;}
add.s32 	r715,r711,r714;
add.s32 	r716,r712,578;
cvt.u64.u32 	a268,r716;
or.b64  	a260,a268,4611686293305294848;
add.s32 	r717,r712,2;
cvt.u64.u32 	a269,r717;
or.b64  	a261,a269,4611686293305294848;
mov.u32 	r709,1;
{.reg .pred p;setp.ne.u32 p,r709,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2342,f2343,f2344,f2345,f2346,f2347,f2348,f2349,f2350,f2351,f2352,f2353,f2354,f2355,f2356,f2357},a260,a261,p,1,1;}
add.s32 	r718,r712,580;
cvt.u64.u32 	a270,r718;
or.b64  	a262,a270,4611686293305294848;
add.s32 	r719,r712,4;
cvt.u64.u32 	a271,r719;
or.b64  	a263,a271,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r709,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2342,f2343,f2344,f2345,f2346,f2347,f2348,f2349,f2350,f2351,f2352,f2353,f2354,f2355,f2356,f2357},a262,a263,p,1,1;}
add.s32 	r720,r712,582;
cvt.u64.u32 	a272,r720;
or.b64  	a264,a272,4611686293305294848;
add.s32 	r721,r712,6;
cvt.u64.u32 	a273,r721;
or.b64  	a265,a273,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r709,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2342,f2343,f2344,f2345,f2346,f2347,f2348,f2349,f2350,f2351,f2352,f2353,f2354,f2355,f2356,f2357},a264,a265,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2439,f2440},[r715+8192];
mul.f32 	f2443,f2438,f2439;
fma.rn.f32 	f3126,f2342,f2443,f3126;
mul.f32 	f2444,f2438,f2440;
fma.rn.f32 	f3125,f2343,f2444,f3125;
fma.rn.f32 	f3124,f2344,f2443,f3124;
fma.rn.f32 	f3123,f2345,f2444,f3123;
ld.shared.v2.f32 	{f2445,f2446},[r715+8224];
mul.f32 	f2449,f2438,f2445;
fma.rn.f32 	f3122,f2346,f2449,f3122;
mul.f32 	f2450,f2438,f2446;
fma.rn.f32 	f3121,f2347,f2450,f3121;
fma.rn.f32 	f3120,f2348,f2449,f3120;
fma.rn.f32 	f3119,f2349,f2450,f3119;
ld.shared.v2.f32 	{f2451,f2452},[r715+8256];
mul.f32 	f2455,f2438,f2451;
fma.rn.f32 	f3118,f2350,f2455,f3118;
mul.f32 	f2456,f2438,f2452;
fma.rn.f32 	f3117,f2351,f2456,f3117;
fma.rn.f32 	f3116,f2352,f2455,f3116;
fma.rn.f32 	f3115,f2353,f2456,f3115;
ld.shared.v2.f32 	{f2457,f2458},[r715+8288];
mul.f32 	f2461,f2438,f2457;
fma.rn.f32 	f3114,f2354,f2461,f3114;
mul.f32 	f2462,f2438,f2458;
fma.rn.f32 	f3113,f2355,f2462,f3113;
fma.rn.f32 	f3112,f2356,f2461,f3112;
fma.rn.f32 	f3111,f2357,f2462,f3111;
bar.sync 	0;
@p4 bra 	$L__BB9_67;
add.s32 	r83,r1115,3;
setp.ge.s32 	p42,r83,r23;
@p42 bra 	$L__BB9_67;
mul.wide.u32 	a276,r83,-1431655765;
shr.u64 	a277,a276,33;
cvt.u32.u64 	r730,a277;
mul.lo.s32 	r731,r730,3;
sub.s32 	r732,r83,r731;
mad.lo.s32 	r733,r83,r22,r19;
mad.lo.s32 	r734,r83,r22,r21;
shl.b32 	r735,r732,3;
add.s32 	r729,r702,r735;
mov.u32 	r723,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r729],r723;
mul.wide.s32 	a278,r733,2;
or.b64  	a279,a278,a18;
mul.lo.s64 	a280,a279,9216;
add.s64 	a274,a28,a280;
mad.lo.s32 	r724,r732,18432,r161;
mov.u32 	r725,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r724],[a274],r725,[r729];
mul.wide.s32 	a281,r734,2;
add.s64 	a282,a281,a19;
mul.lo.s64 	a283,a282,9216;
add.s64 	a275,a30,a283;
add.s32 	r727,r724,9216;
mov.u32 	r728,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r727],[a275],r728,[r729];
$L__BB9_67:
add.s32 	r1115,r1115,1;
setp.lt.s32 	p43,r1115,r23;
@p43 bra 	$L__BB9_62;
bra.uni 	$L__BB9_68;
$L__BB9_84:
mov.f32 	f3147,0f00000000;
mov.f32 	f3148,f3147;
mov.f32 	f3149,f3147;
mov.f32 	f3150,f3147;
$L__BB9_92:
shr.s32 	r1007,r5,31;
shr.u32 	r1008,r1007,30;
add.s32 	r1009,r5,r1008;
and.b32  	r1010,r1009,-4;
sub.s32 	r1011,r5,r1010;
shl.b32 	r1012,r1011,7;
shr.s32 	r1016,r120,5;
shl.b32 	r1017,r1016,4;
shr.s32 	r1018,r1009,2;
add.s32 	r1019,r1017,r1018;
{  cvt.rn.bf16.f32 %rs169,f3147;}
shl.b32 	r1020,r1011,4;
and.b32  	r1021,r1020,48;
xor.b32  	r1022,r1021,r1019;
add.s32 	r1023,r1022,r1012;
shl.b32 	r1024,r1023,1;
add.s32 	r1026,r161,r1024;
st.shared.u16 	[r1026],%rs169;
{  cvt.rn.bf16.f32 %rs170,f3148;}
or.b32  	r1027,r1012,64;
or.b32  	r1028,r1020,8;
and.b32  	r1029,r1028,56;
xor.b32  	r1030,r1029,r1019;
add.s32 	r1031,r1030,r1027;
shl.b32 	r1032,r1031,1;
add.s32 	r1033,r161,r1032;
st.shared.u16 	[r1033],%rs170;
add.s32 	r1034,r1019,8;
{  cvt.rn.bf16.f32 %rs171,f3149;}
xor.b32  	r1035,r1021,r1034;
add.s32 	r1036,r1035,r1012;
shl.b32 	r1037,r1036,1;
add.s32 	r1038,r161,r1037;
st.shared.u16 	[r1038],%rs171;
{  cvt.rn.bf16.f32 %rs172,f3150;}
xor.b32  	r1039,r1029,r1034;
add.s32 	r1040,r1039,r1027;
shl.b32 	r1041,r1040,1;
add.s32 	r1042,r161,r1041;
st.shared.u16 	[r1042],%rs172;
bar.sync 	0;
shr.u32 	r1043,r118,29;
add.s32 	r1044,r4,r1043;
shr.s32 	r104,r1044,3;
setp.ge.s32 	p57,r104,r39;
@p57 bra 	$L__BB9_94;
and.b32  	r1048,r1044,-8;
sub.s32 	r1049,r4,r1048;
shl.b32 	r1050,r1049,3;
add.s32 	r1051,r27,r104;
add.s32 	r1052,r1051,r24;
mul.wide.s32 	a376,r1052,r105;
shl.b32 	r1053,r1,6;
cvt.s64.s32 	a377,r1053;
cvt.s64.s32 	a378,r1050;
add.s64 	a379,a378,a377;
and.b32  	r1054,r104,7;
xor.b32  	r1055,r1054,r1049;
shl.b32 	r1056,r1055,3;
shl.b32 	r1057,r104,6;
add.s32 	r1058,r1056,r1057;
shl.b32 	r1059,r1058,1;
add.s32 	r1061,r161,r1059;
ld.shared.v4.u32 	{r1062,r1063,r1064,r1065},[r1061];
mov.b32 	{%rs173,%rs174},r1062;
{ cvt.f32.bf16 f2799,%rs173;}
{ cvt.f32.bf16 f2800,%rs174;}
mul.f32 	f2802,f2799,0f3DCCCCCD;
tanh.approx.f32 f2801,f2802;
mul.f32 	f2804,f2800,0f3DCCCCCD;
tanh.approx.f32 f2803,f2804;
mul.f32 	f2827,f2799,0fBFB8AA3B;
ex2.approx.f32 	f2828,f2827;
add.f32 	f2829,f2828,0f3F800000;
rcp.rn.f32 	f2830,f2829;
mul.f32 	f2831,f2801,0f41200000;
mul.f32 	f2832,f2831,f2830;
mul.f32 	f2833,f2803,0f41200000;
mul.f32 	f2805,f2833,f2832;
mov.b32 	{%rs176,%rs177},r1063;
{ cvt.f32.bf16 f2806,%rs176;}
{ cvt.f32.bf16 f2807,%rs177;}
mul.f32 	f2809,f2806,0f3DCCCCCD;
tanh.approx.f32 f2808,f2809;
mul.f32 	f2811,f2807,0f3DCCCCCD;
tanh.approx.f32 f2810,f2811;
mul.f32 	f2834,f2806,0fBFB8AA3B;
ex2.approx.f32 	f2835,f2834;
add.f32 	f2836,f2835,0f3F800000;
rcp.rn.f32 	f2837,f2836;
mul.f32 	f2838,f2808,0f41200000;
mul.f32 	f2839,f2838,f2837;
mul.f32 	f2840,f2810,0f41200000;
mul.f32 	f2812,f2840,f2839;
mov.b32 	{%rs179,%rs180},r1064;
{ cvt.f32.bf16 f2813,%rs179;}
{ cvt.f32.bf16 f2814,%rs180;}
mul.f32 	f2816,f2813,0f3DCCCCCD;
tanh.approx.f32 f2815,f2816;
mul.f32 	f2818,f2814,0f3DCCCCCD;
tanh.approx.f32 f2817,f2818;
mul.f32 	f2841,f2813,0fBFB8AA3B;
ex2.approx.f32 	f2842,f2841;
add.f32 	f2843,f2842,0f3F800000;
rcp.rn.f32 	f2844,f2843;
mul.f32 	f2845,f2815,0f41200000;
mul.f32 	f2846,f2845,f2844;
mul.f32 	f2847,f2817,0f41200000;
mul.f32 	f2819,f2847,f2846;
mov.b32 	{%rs182,%rs183},r1065;
{ cvt.f32.bf16 f2820,%rs182;}
{ cvt.f32.bf16 f2821,%rs183;}
mul.f32 	f2823,f2820,0f3DCCCCCD;
tanh.approx.f32 f2822,f2823;
mul.f32 	f2825,f2821,0f3DCCCCCD;
tanh.approx.f32 f2824,f2825;
mul.f32 	f2848,f2820,0fBFB8AA3B;
ex2.approx.f32 	f2849,f2848;
add.f32 	f2850,f2849,0f3F800000;
rcp.rn.f32 	f2851,f2850;
mul.f32 	f2852,f2822,0f41200000;
mul.f32 	f2853,f2852,f2851;
mul.f32 	f2854,f2824,0f41200000;
mul.f32 	f2826,f2854,f2853;
add.s64 	a380,a379,a376;
shr.u32 	r1070,r105,31;
add.s32 	r1071,r105,r1070;
shr.s32 	r1072,r1071,1;
mul.wide.s32 	a381,r1052,r1072;
shl.b32 	r1073,r1,5;
cvt.s64.s32 	a382,r1073;
shl.b32 	r1074,r1049,2;
cvt.s64.s32 	a383,r1074;
add.s64 	a384,a383,a382;
add.s64 	a385,a384,a381;
shl.b64 	a386,a385,1;
add.s64 	a387,a2,a386;
{  cvt.rn.bf16.f32 %rs184,f2826;}
{  cvt.rn.bf16.f32 %rs181,f2819;}
{  cvt.rn.bf16.f32 %rs178,f2812;}
{  cvt.rn.bf16.f32 %rs175,f2805;}
st.global.v4.u16 	[a387],{%rs175,%rs178,%rs181,%rs184};
shl.b64 	a388,a380,1;
add.s64 	a389,a1,a388;
st.global.v4.u32 	[a389],{r1062,r1063,r1064,r1065};
bra.uni 	$L__BB9_94;
$L__BB9_12:
setp.lt.s32 	p11,r39,49;
@p11 bra 	$L__BB9_44;
bra.uni 	$L__BB9_13;
$L__BB9_44:
setp.gt.s32 	p31,r23,0;
@p31 bra 	$L__BB9_46;
bra.uni 	$L__BB9_45;
$L__BB9_46:
shr.s32 	r549,r5,31;
shr.u32 	r550,r549,30;
add.s32 	r551,r5,r550;
and.b32  	r552,r551,2147483644;
sub.s32 	r553,r5,r552;
shl.b32 	r65,r553,1;
cvt.u64.u32 	a12,r2;
shr.u32 	r554,r1,31;
add.s32 	r555,r1,r554;
and.b32  	r556,r555,-2;
sub.s32 	r557,r1,r556;
cvt.s64.s32 	a13,r557;
mov.u32 	r1114,0;
mov.f32 	f3071,0f00000000;
shl.b32 	r573,r65,2;
mov.f32 	f3072,f3071;
mov.f32 	f3073,f3071;
mov.f32 	f3074,f3071;
mov.f32 	f3075,f3071;
mov.f32 	f3076,f3071;
mov.f32 	f3077,f3071;
mov.f32 	f3078,f3071;
mov.f32 	f3079,f3071;
mov.f32 	f3080,f3071;
mov.f32 	f3081,f3071;
mov.f32 	f3082,f3071;
mov.f32 	f3083,f3071;
mov.f32 	f3084,f3071;
mov.f32 	f3085,f3071;
mov.f32 	f3086,f3071;
mov.f32 	f3087,f3071;
mov.f32 	f3088,f3071;
mov.f32 	f3089,f3071;
mov.f32 	f3090,f3071;
mov.f32 	f3091,f3071;
mov.f32 	f3092,f3071;
mov.f32 	f3093,f3071;
mov.f32 	f3094,f3071;
$L__BB9_47:
mul.wide.u32 	a197,r1114,-1431655765;
shr.u64 	a198,a197,33;
cvt.u32.u64 	r558,a198;
and.b32  	r67,r558,1;
mul.lo.s32 	r559,r558,3;
sub.s32 	r68,r1114,r559;
shl.b32 	r560,r68,3;
mov.u32 	r561,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r69,r561,r560;
$L__BB9_48:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r69],r67; selp.b32 r562,1,0,p;}
setp.eq.s32 	p32,r562,0;
@p32 bra 	$L__BB9_48;
mov.u32 	r565,0;
mad.lo.s32 	r570,r68,18432,r161;
ld.shared.f32 	f2049,[r570+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r571,r68,1152,r38;
add.s32 	r572,r571,576;
cvt.u64.u32 	a207,r572;
or.b64  	a199,a207,4611686293305294848;
cvt.u64.u32 	a208,r571;
or.b64  	a200,a208,4611686293305294848;
mov.f32 	f1905,0f00000000;
mov.f32 	f1906,f1905;
mov.f32 	f1907,f1905;
mov.f32 	f1908,f1905;
mov.f32 	f1909,f1905;
mov.f32 	f1910,f1905;
mov.f32 	f1911,f1905;
mov.f32 	f1912,f1905;
mov.f32 	f1913,f1905;
mov.f32 	f1914,f1905;
mov.f32 	f1915,f1905;
mov.f32 	f1916,f1905;
mov.f32 	f1917,f1905;
mov.f32 	f1918,f1905;
mov.f32 	f1919,f1905;
mov.f32 	f1920,f1905;
mov.f32 	f1921,f1905;
mov.f32 	f1922,f1905;
mov.f32 	f1923,f1905;
mov.f32 	f1924,f1905;
mov.f32 	f1925,f1905;
mov.f32 	f1926,f1905;
mov.f32 	f1927,f1905;
mov.f32 	f1928,f1905;
{.reg .pred p;setp.ne.u32 p,r565,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1905,f1906,f1907,f1908,f1909,f1910,f1911,f1912,f1913,f1914,f1915,f1916,f1917,f1918,f1919,f1920,f1921,f1922,f1923,f1924,f1925,f1926,f1927,f1928},a199,a200,p,1,1;}
add.s32 	r574,r570,r573;
add.s32 	r575,r571,578;
cvt.u64.u32 	a209,r575;
or.b64  	a201,a209,4611686293305294848;
add.s32 	r576,r571,2;
cvt.u64.u32 	a210,r576;
or.b64  	a202,a210,4611686293305294848;
mov.u32 	r568,1;
{.reg .pred p;setp.ne.u32 p,r568,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1905,f1906,f1907,f1908,f1909,f1910,f1911,f1912,f1913,f1914,f1915,f1916,f1917,f1918,f1919,f1920,f1921,f1922,f1923,f1924,f1925,f1926,f1927,f1928},a201,a202,p,1,1;}
add.s32 	r577,r571,580;
cvt.u64.u32 	a211,r577;
or.b64  	a203,a211,4611686293305294848;
add.s32 	r578,r571,4;
cvt.u64.u32 	a212,r578;
or.b64  	a204,a212,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r568,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1905,f1906,f1907,f1908,f1909,f1910,f1911,f1912,f1913,f1914,f1915,f1916,f1917,f1918,f1919,f1920,f1921,f1922,f1923,f1924,f1925,f1926,f1927,f1928},a203,a204,p,1,1;}
add.s32 	r579,r571,582;
cvt.u64.u32 	a213,r579;
or.b64  	a205,a213,4611686293305294848;
add.s32 	r580,r571,6;
cvt.u64.u32 	a214,r580;
or.b64  	a206,a214,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r568,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1905,f1906,f1907,f1908,f1909,f1910,f1911,f1912,f1913,f1914,f1915,f1916,f1917,f1918,f1919,f1920,f1921,f1922,f1923,f1924,f1925,f1926,f1927,f1928},a205,a206,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2050,f2051},[r574+8192];
mul.f32 	f2054,f2049,f2050;
fma.rn.f32 	f3094,f1905,f2054,f3094;
mul.f32 	f2055,f2049,f2051;
fma.rn.f32 	f3093,f1906,f2055,f3093;
fma.rn.f32 	f3092,f1907,f2054,f3092;
fma.rn.f32 	f3091,f1908,f2055,f3091;
ld.shared.v2.f32 	{f2056,f2057},[r574+8224];
mul.f32 	f2060,f2049,f2056;
fma.rn.f32 	f3090,f1909,f2060,f3090;
mul.f32 	f2061,f2049,f2057;
fma.rn.f32 	f3089,f1910,f2061,f3089;
fma.rn.f32 	f3088,f1911,f2060,f3088;
fma.rn.f32 	f3087,f1912,f2061,f3087;
ld.shared.v2.f32 	{f2062,f2063},[r574+8256];
mul.f32 	f2066,f2049,f2062;
fma.rn.f32 	f3086,f1913,f2066,f3086;
mul.f32 	f2067,f2049,f2063;
fma.rn.f32 	f3085,f1914,f2067,f3085;
fma.rn.f32 	f3084,f1915,f2066,f3084;
fma.rn.f32 	f3083,f1916,f2067,f3083;
ld.shared.v2.f32 	{f2068,f2069},[r574+8288];
mul.f32 	f2072,f2049,f2068;
fma.rn.f32 	f3082,f1917,f2072,f3082;
mul.f32 	f2073,f2049,f2069;
fma.rn.f32 	f3081,f1918,f2073,f3081;
fma.rn.f32 	f3080,f1919,f2072,f3080;
fma.rn.f32 	f3079,f1920,f2073,f3079;
ld.shared.v2.f32 	{f2074,f2075},[r574+8320];
mul.f32 	f2078,f2049,f2074;
fma.rn.f32 	f3078,f1921,f2078,f3078;
mul.f32 	f2079,f2049,f2075;
fma.rn.f32 	f3077,f1922,f2079,f3077;
fma.rn.f32 	f3076,f1923,f2078,f3076;
fma.rn.f32 	f3075,f1924,f2079,f3075;
ld.shared.v2.f32 	{f2080,f2081},[r574+8352];
mul.f32 	f2084,f2049,f2080;
fma.rn.f32 	f3074,f1925,f2084,f3074;
mul.f32 	f2085,f2049,f2081;
fma.rn.f32 	f3073,f1926,f2085,f3073;
fma.rn.f32 	f3072,f1927,f2084,f3072;
fma.rn.f32 	f3071,f1928,f2085,f3071;
bar.sync 	0;
@p4 bra 	$L__BB9_52;
add.s32 	r70,r1114,3;
setp.ge.s32 	p34,r70,r23;
@p34 bra 	$L__BB9_52;
mul.wide.u32 	a217,r70,-1431655765;
shr.u64 	a218,a217,33;
cvt.u32.u64 	r589,a218;
mul.lo.s32 	r590,r589,3;
sub.s32 	r591,r70,r590;
mad.lo.s32 	r592,r70,r22,r19;
mad.lo.s32 	r593,r70,r22,r21;
shl.b32 	r594,r591,3;
add.s32 	r588,r561,r594;
mov.u32 	r582,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r588],r582;
mul.wide.s32 	a219,r592,2;
or.b64  	a220,a219,a12;
mul.lo.s64 	a221,a220,9216;
add.s64 	a215,a28,a221;
mad.lo.s32 	r583,r591,18432,r161;
mov.u32 	r584,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r583],[a215],r584,[r588];
mul.wide.s32 	a222,r593,2;
add.s64 	a223,a222,a13;
mul.lo.s64 	a224,a223,9216;
add.s64 	a216,a30,a224;
add.s32 	r586,r583,9216;
mov.u32 	r587,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r586],[a216],r587,[r588];
$L__BB9_52:
add.s32 	r1114,r1114,1;
setp.lt.s32 	p35,r1114,r23;
@p35 bra 	$L__BB9_47;
bra.uni 	$L__BB9_53;
$L__BB9_73:
mov.f32 	f3135,0f00000000;
mov.f32 	f3136,f3135;
mov.f32 	f3137,f3135;
mov.f32 	f3138,f3135;
mov.f32 	f3139,f3135;
mov.f32 	f3140,f3135;
mov.f32 	f3141,f3135;
mov.f32 	f3142,f3135;
$L__BB9_81:
shr.s32 	r865,r5,31;
shr.u32 	r866,r865,30;
add.s32 	r867,r5,r866;
and.b32  	r868,r867,-4;
sub.s32 	r869,r5,r868;
shl.b32 	r870,r869,1;
add.s32 	r871,r870,8;
shl.b32 	r872,r869,7;
add.s32 	r873,r870,9;
shr.s32 	r877,r120,5;
shl.b32 	r878,r877,4;
shr.s32 	r879,r867,2;
add.s32 	r880,r878,r879;
{  cvt.rn.bf16.f32 %rs149,f3135;}
shl.b32 	r881,r869,4;
and.b32  	r882,r881,48;
xor.b32  	r883,r882,r880;
add.s32 	r884,r883,r872;
shl.b32 	r885,r884,1;
add.s32 	r887,r161,r885;
st.shared.u16 	[r887],%rs149;
{  cvt.rn.bf16.f32 %rs150,f3136;}
or.b32  	r888,r872,64;
or.b32  	r889,r881,8;
and.b32  	r890,r889,56;
xor.b32  	r891,r890,r880;
add.s32 	r892,r891,r888;
shl.b32 	r893,r892,1;
add.s32 	r894,r161,r893;
st.shared.u16 	[r894],%rs150;
add.s32 	r895,r880,8;
{  cvt.rn.bf16.f32 %rs151,f3137;}
xor.b32  	r896,r882,r895;
add.s32 	r897,r896,r872;
shl.b32 	r898,r897,1;
add.s32 	r899,r161,r898;
st.shared.u16 	[r899],%rs151;
{  cvt.rn.bf16.f32 %rs152,f3138;}
xor.b32  	r900,r890,r895;
add.s32 	r901,r900,r888;
shl.b32 	r902,r901,1;
add.s32 	r903,r161,r902;
st.shared.u16 	[r903],%rs152;
{  cvt.rn.bf16.f32 %rs153,f3139;}
shl.b32 	r904,r871,6;
shl.b32 	r905,r871,3;
and.b32  	r906,r905,48;
xor.b32  	r907,r906,r880;
add.s32 	r908,r907,r904;
shl.b32 	r909,r908,1;
add.s32 	r910,r161,r909;
st.shared.u16 	[r910],%rs153;
{  cvt.rn.bf16.f32 %rs154,f3140;}
shl.b32 	r911,r873,6;
shl.b32 	r912,r873,3;
and.b32  	r913,r912,56;
xor.b32  	r914,r913,r880;
add.s32 	r915,r914,r911;
shl.b32 	r916,r915,1;
add.s32 	r917,r161,r916;
st.shared.u16 	[r917],%rs154;
{  cvt.rn.bf16.f32 %rs155,f3141;}
xor.b32  	r918,r906,r895;
add.s32 	r919,r918,r904;
shl.b32 	r920,r919,1;
add.s32 	r921,r161,r920;
st.shared.u16 	[r921],%rs155;
{  cvt.rn.bf16.f32 %rs156,f3142;}
xor.b32  	r922,r913,r895;
add.s32 	r923,r922,r911;
shl.b32 	r924,r923,1;
add.s32 	r925,r161,r924;
st.shared.u16 	[r925],%rs156;
bar.sync 	0;
shr.u32 	r926,r118,29;
add.s32 	r927,r4,r926;
shr.s32 	r96,r927,3;
setp.ge.s32 	p51,r96,r39;
@p51 bra 	$L__BB9_94;
and.b32  	r931,r927,-8;
sub.s32 	r932,r4,r931;
shl.b32 	r933,r932,3;
add.s32 	r934,r27,r96;
add.s32 	r935,r934,r24;
mul.wide.s32 	a334,r935,r105;
shl.b32 	r936,r1,6;
cvt.s64.s32 	a335,r936;
cvt.s64.s32 	a336,r933;
add.s64 	a337,a336,a335;
and.b32  	r937,r96,7;
xor.b32  	r938,r937,r932;
shl.b32 	r939,r938,3;
shl.b32 	r940,r96,6;
add.s32 	r941,r939,r940;
shl.b32 	r942,r941,1;
add.s32 	r944,r161,r942;
ld.shared.v4.u32 	{r945,r946,r947,r948},[r944];
mov.b32 	{%rs157,%rs158},r945;
{ cvt.f32.bf16 f2692,%rs157;}
{ cvt.f32.bf16 f2693,%rs158;}
mul.f32 	f2695,f2692,0f3DCCCCCD;
tanh.approx.f32 f2694,f2695;
mul.f32 	f2697,f2693,0f3DCCCCCD;
tanh.approx.f32 f2696,f2697;
mul.f32 	f2720,f2692,0fBFB8AA3B;
ex2.approx.f32 	f2721,f2720;
add.f32 	f2722,f2721,0f3F800000;
rcp.rn.f32 	f2723,f2722;
mul.f32 	f2724,f2694,0f41200000;
mul.f32 	f2725,f2724,f2723;
mul.f32 	f2726,f2696,0f41200000;
mul.f32 	f2698,f2726,f2725;
mov.b32 	{%rs160,%rs161},r946;
{ cvt.f32.bf16 f2699,%rs160;}
{ cvt.f32.bf16 f2700,%rs161;}
mul.f32 	f2702,f2699,0f3DCCCCCD;
tanh.approx.f32 f2701,f2702;
mul.f32 	f2704,f2700,0f3DCCCCCD;
tanh.approx.f32 f2703,f2704;
mul.f32 	f2727,f2699,0fBFB8AA3B;
ex2.approx.f32 	f2728,f2727;
add.f32 	f2729,f2728,0f3F800000;
rcp.rn.f32 	f2730,f2729;
mul.f32 	f2731,f2701,0f41200000;
mul.f32 	f2732,f2731,f2730;
mul.f32 	f2733,f2703,0f41200000;
mul.f32 	f2705,f2733,f2732;
mov.b32 	{%rs163,%rs164},r947;
{ cvt.f32.bf16 f2706,%rs163;}
{ cvt.f32.bf16 f2707,%rs164;}
mul.f32 	f2709,f2706,0f3DCCCCCD;
tanh.approx.f32 f2708,f2709;
mul.f32 	f2711,f2707,0f3DCCCCCD;
tanh.approx.f32 f2710,f2711;
mul.f32 	f2734,f2706,0fBFB8AA3B;
ex2.approx.f32 	f2735,f2734;
add.f32 	f2736,f2735,0f3F800000;
rcp.rn.f32 	f2737,f2736;
mul.f32 	f2738,f2708,0f41200000;
mul.f32 	f2739,f2738,f2737;
mul.f32 	f2740,f2710,0f41200000;
mul.f32 	f2712,f2740,f2739;
mov.b32 	{%rs166,%rs167},r948;
{ cvt.f32.bf16 f2713,%rs166;}
{ cvt.f32.bf16 f2714,%rs167;}
mul.f32 	f2716,f2713,0f3DCCCCCD;
tanh.approx.f32 f2715,f2716;
mul.f32 	f2718,f2714,0f3DCCCCCD;
tanh.approx.f32 f2717,f2718;
mul.f32 	f2741,f2713,0fBFB8AA3B;
ex2.approx.f32 	f2742,f2741;
add.f32 	f2743,f2742,0f3F800000;
rcp.rn.f32 	f2744,f2743;
mul.f32 	f2745,f2715,0f41200000;
mul.f32 	f2746,f2745,f2744;
mul.f32 	f2747,f2717,0f41200000;
mul.f32 	f2719,f2747,f2746;
add.s64 	a338,a337,a334;
shr.u32 	r953,r105,31;
add.s32 	r954,r105,r953;
shr.s32 	r955,r954,1;
mul.wide.s32 	a339,r935,r955;
shl.b32 	r956,r1,5;
cvt.s64.s32 	a340,r956;
shl.b32 	r957,r932,2;
cvt.s64.s32 	a341,r957;
add.s64 	a342,a341,a340;
add.s64 	a343,a342,a339;
shl.b64 	a344,a343,1;
add.s64 	a345,a2,a344;
{  cvt.rn.bf16.f32 %rs168,f2719;}
{  cvt.rn.bf16.f32 %rs165,f2712;}
{  cvt.rn.bf16.f32 %rs162,f2705;}
{  cvt.rn.bf16.f32 %rs159,f2698;}
st.global.v4.u16 	[a345],{%rs159,%rs162,%rs165,%rs168};
shl.b64 	a346,a338,1;
add.s64 	a347,a1,a346;
st.global.v4.u32 	[a347],{r945,r946,r947,r948};
bra.uni 	$L__BB9_94;
$L__BB9_13:
shr.u32 	r169,r118,25;
add.s32 	r170,r4,r169;
and.b32  	r171,r170,-128;
sub.s32 	r172,r4,r171;
shr.s32 	r173,r172,31;
shr.u32 	r174,r173,27;
add.s32 	r175,r172,r174;
shr.s32 	r176,r175,5;
shl.b32 	r177,r176,4;
shr.s32 	r178,r5,31;
shr.u32 	r179,r178,30;
add.s32 	r180,r5,r179;
shr.s32 	r40,r180,2;
add.s32 	r181,r40,r27;
add.s32 	r41,r181,r177;
setp.eq.s32 	p12,r23,0;
mov.f32 	f3015,0f00000000;
mov.f32 	f3016,f3015;
mov.f32 	f3017,f3015;
mov.f32 	f3018,f3015;
mov.f32 	f3019,f3015;
mov.f32 	f3020,f3015;
mov.f32 	f3021,f3015;
mov.f32 	f3022,f3015;
mov.f32 	f3023,f3015;
mov.f32 	f3024,f3015;
mov.f32 	f3025,f3015;
mov.f32 	f3026,f3015;
mov.f32 	f3027,f3015;
mov.f32 	f3028,f3015;
mov.f32 	f3029,f3015;
mov.f32 	f3030,f3015;
mov.f32 	f3031,f3015;
mov.f32 	f3032,f3015;
mov.f32 	f3033,f3015;
mov.f32 	f3034,f3015;
mov.f32 	f3035,f3015;
mov.f32 	f3036,f3015;
mov.f32 	f3037,f3015;
mov.f32 	f3038,f3015;
mov.f32 	f3039,f3015;
mov.f32 	f3040,f3015;
mov.f32 	f3041,f3015;
mov.f32 	f3042,f3015;
mov.f32 	f3043,f3015;
mov.f32 	f3044,f3015;
mov.f32 	f3045,f3015;
mov.f32 	f3046,f3015;
@p12 bra 	$L__BB9_36;
$L__BB9_14:
mov.u32 	r183,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mov.u32 	r184,0;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r183],r184; selp.b32 r182,1,0,p;}
setp.eq.s32 	p13,r182,0;
@p13 bra 	$L__BB9_14;
wgmma.fence.sync.aligned;
cvt.u64.u32 	a56,r38;
or.b64  	a48,a56,4611686293305294848;
add.s32 	r189,r38,576;
cvt.u64.u32 	a57,r189;
or.b64  	a49,a57,4611686293305294848;
mov.f32 	f2951,0f00000000;
mov.f32 	f2918,f2951;
mov.f32 	f2917,f2951;
mov.f32 	f2916,f2951;
mov.f32 	f2915,f2951;
mov.f32 	f2914,f2951;
mov.f32 	f2913,f2951;
mov.f32 	f2912,f2951;
mov.f32 	f2911,f2951;
mov.f32 	f2910,f2951;
mov.f32 	f2909,f2951;
mov.f32 	f2908,f2951;
mov.f32 	f2907,f2951;
mov.f32 	f2906,f2951;
mov.f32 	f2905,f2951;
mov.f32 	f2904,f2951;
mov.f32 	f2903,f2951;
mov.f32 	f2902,f2951;
mov.f32 	f2901,f2951;
mov.f32 	f2900,f2951;
mov.f32 	f2899,f2951;
mov.f32 	f2898,f2951;
mov.f32 	f2897,f2951;
mov.f32 	f2896,f2951;
mov.f32 	f2895,f2951;
mov.f32 	f2894,f2951;
mov.f32 	f2893,f2951;
mov.f32 	f2892,f2951;
mov.f32 	f2891,f2951;
mov.f32 	f2890,f2951;
mov.f32 	f2889,f2951;
mov.f32 	f2888,f2951;
mov.f32 	f2887,f2951;
{.reg .pred p;setp.ne.u32 p,r184,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a48,a49,p,1,1;}
add.s32 	r190,r38,2;
cvt.u64.u32 	a58,r190;
or.b64  	a50,a58,4611686293305294848;
add.s32 	r191,r38,578;
cvt.u64.u32 	a59,r191;
or.b64  	a51,a59,4611686293305294848;
mov.u32 	r1111,1;
{.reg .pred p;setp.ne.u32 p,r1111,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a50,a51,p,1,1;}
add.s32 	r192,r38,4;
cvt.u64.u32 	a60,r192;
or.b64  	a52,a60,4611686293305294848;
add.s32 	r193,r38,580;
cvt.u64.u32 	a61,r193;
or.b64  	a53,a61,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1111,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a52,a53,p,1,1;}
add.s32 	r194,r38,6;
cvt.u64.u32 	a62,r194;
or.b64  	a54,a62,4611686293305294848;
add.s32 	r195,r38,582;
cvt.u64.u32 	a63,r195;
or.b64  	a55,a63,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1111,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a54,a55,p,1,1;}
wgmma.commit_group.sync.aligned;
setp.eq.s32 	p14,r23,1;
@p14 bra 	$L__BB9_32;
bra.uni 	$L__BB9_16;
$L__BB9_32:
mov.u32 	r1113,0;
mov.f32 	f2952,f2951;
mov.f32 	f2953,f2951;
mov.f32 	f2954,f2951;
mov.f32 	f2955,f2951;
mov.f32 	f2956,f2951;
mov.f32 	f2957,f2951;
mov.f32 	f2958,f2951;
mov.f32 	f2959,f2951;
mov.f32 	f2960,f2951;
mov.f32 	f2961,f2951;
mov.f32 	f2962,f2951;
mov.f32 	f2963,f2951;
mov.f32 	f2964,f2951;
mov.f32 	f2965,f2951;
mov.f32 	f2966,f2951;
mov.f32 	f2967,f2951;
mov.f32 	f2968,f2951;
mov.f32 	f2969,f2951;
mov.f32 	f2970,f2951;
mov.f32 	f2971,f2951;
mov.f32 	f2972,f2951;
mov.f32 	f2973,f2951;
mov.f32 	f2974,f2951;
mov.f32 	f2975,f2951;
mov.f32 	f2976,f2951;
mov.f32 	f2977,f2951;
mov.f32 	f2978,f2951;
mov.f32 	f2979,f2951;
mov.f32 	f2980,f2951;
mov.f32 	f2981,f2951;
mov.f32 	f2982,f2951;
bra.uni 	$L__BB9_33;
$L__BB9_60:
mov.f32 	f3111,0f00000000;
mov.f32 	f3112,f3111;
mov.f32 	f3113,f3111;
mov.f32 	f3114,f3111;
mov.f32 	f3115,f3111;
mov.f32 	f3116,f3111;
mov.f32 	f3117,f3111;
mov.f32 	f3118,f3111;
mov.f32 	f3119,f3111;
mov.f32 	f3120,f3111;
mov.f32 	f3121,f3111;
mov.f32 	f3122,f3111;
mov.f32 	f3123,f3111;
mov.f32 	f3124,f3111;
mov.f32 	f3125,f3111;
mov.f32 	f3126,f3111;
$L__BB9_68:
shr.s32 	r738,r5,31;
shr.u32 	r739,r738,30;
add.s32 	r740,r5,r739;
and.b32  	r741,r740,-4;
sub.s32 	r742,r5,r741;
shl.b32 	r743,r742,7;
shr.s32 	r747,r120,5;
shl.b32 	r748,r747,4;
shr.s32 	r749,r740,2;
add.s32 	r750,r748,r749;
shl.b32 	r751,r742,4;
and.b32  	r752,r751,48;
{  cvt.rn.bf16.f32 %rs109,f3126;}
xor.b32  	r753,r752,r750;
add.s32 	r754,r753,r743;
shl.b32 	r755,r754,1;
add.s32 	r757,r161,r755;
st.shared.u16 	[r757],%rs109;
{  cvt.rn.bf16.f32 %rs110,f3125;}
or.b32  	r758,r752,8;
xor.b32  	r759,r758,r750;
add.s32 	r760,r743,r759;
shl.b32 	r761,r760,1;
add.s32 	r762,r161,r761;
st.shared.u16 	[r762+128],%rs110;
add.s32 	r763,r750,8;
{  cvt.rn.bf16.f32 %rs111,f3124;}
xor.b32  	r764,r752,r763;
add.s32 	r765,r764,r743;
shl.b32 	r766,r765,1;
add.s32 	r767,r161,r766;
st.shared.u16 	[r767],%rs111;
{  cvt.rn.bf16.f32 %rs112,f3123;}
xor.b32  	r768,r758,r763;
add.s32 	r769,r743,r768;
shl.b32 	r770,r769,1;
add.s32 	r771,r161,r770;
st.shared.u16 	[r771+128],%rs112;
{  cvt.rn.bf16.f32 %rs113,f3122;}
st.shared.u16 	[r757+1024],%rs113;
{  cvt.rn.bf16.f32 %rs114,f3121;}
st.shared.u16 	[r762+1152],%rs114;
{  cvt.rn.bf16.f32 %rs115,f3120;}
st.shared.u16 	[r767+1024],%rs115;
{  cvt.rn.bf16.f32 %rs116,f3119;}
st.shared.u16 	[r771+1152],%rs116;
{  cvt.rn.bf16.f32 %rs117,f3118;}
st.shared.u16 	[r757+2048],%rs117;
{  cvt.rn.bf16.f32 %rs118,f3117;}
st.shared.u16 	[r762+2176],%rs118;
{  cvt.rn.bf16.f32 %rs119,f3116;}
st.shared.u16 	[r767+2048],%rs119;
{  cvt.rn.bf16.f32 %rs120,f3115;}
st.shared.u16 	[r771+2176],%rs120;
{  cvt.rn.bf16.f32 %rs121,f3114;}
st.shared.u16 	[r757+3072],%rs121;
{  cvt.rn.bf16.f32 %rs122,f3113;}
st.shared.u16 	[r762+3200],%rs122;
{  cvt.rn.bf16.f32 %rs123,f3112;}
st.shared.u16 	[r767+3072],%rs123;
{  cvt.rn.bf16.f32 %rs124,f3111;}
st.shared.u16 	[r771+3200],%rs124;
bar.sync 	0;
shr.u32 	r772,r118,29;
add.s32 	r773,r4,r772;
and.b32  	r774,r773,-8;
sub.s32 	r775,r4,r774;
shl.b32 	r85,r775,3;
add.s32 	r86,r24,r27;
cvt.s64.s32 	a20,r105;
shl.b32 	r776,r1,6;
cvt.s64.s32 	a284,r776;
cvt.s64.s32 	a285,r85;
add.s64 	a21,a285,a284;
shr.u32 	r777,r105,31;
add.s32 	r778,r105,r777;
shr.s32 	r779,r778,1;
cvt.s64.s32 	a22,r779;
shl.b32 	r780,r1,5;
cvt.s64.s32 	a286,r780;
shl.b32 	r781,r775,2;
cvt.s64.s32 	a287,r781;
add.s64 	a23,a287,a286;
shr.s32 	r87,r773,3;
setp.ge.s32 	p44,r87,r39;
@p44 bra 	$L__BB9_70;
add.s32 	r782,r86,r87;
cvt.s64.s32 	a288,r782;
mul.lo.s64 	a289,a288,a20;
shl.b32 	r783,r87,3;
and.b32  	r784,r783,56;
xor.b32  	r785,r784,r85;
shl.b32 	r786,r87,6;
add.s32 	r787,r785,r786;
shl.b32 	r788,r787,1;
add.s32 	r790,r161,r788;
ld.shared.v4.u32 	{r791,r792,r793,r794},[r790];
mov.b32 	{%rs125,%rs126},r791;
{ cvt.f32.bf16 f2479,%rs125;}
{ cvt.f32.bf16 f2480,%rs126;}
mul.f32 	f2482,f2479,0f3DCCCCCD;
tanh.approx.f32 f2481,f2482;
mul.f32 	f2484,f2480,0f3DCCCCCD;
tanh.approx.f32 f2483,f2484;
mul.f32 	f2507,f2479,0fBFB8AA3B;
ex2.approx.f32 	f2508,f2507;
add.f32 	f2509,f2508,0f3F800000;
rcp.rn.f32 	f2510,f2509;
mul.f32 	f2511,f2481,0f41200000;
mul.f32 	f2512,f2511,f2510;
mul.f32 	f2513,f2483,0f41200000;
mul.f32 	f2485,f2513,f2512;
mov.b32 	{%rs128,%rs129},r792;
{ cvt.f32.bf16 f2486,%rs128;}
{ cvt.f32.bf16 f2487,%rs129;}
mul.f32 	f2489,f2486,0f3DCCCCCD;
tanh.approx.f32 f2488,f2489;
mul.f32 	f2491,f2487,0f3DCCCCCD;
tanh.approx.f32 f2490,f2491;
mul.f32 	f2514,f2486,0fBFB8AA3B;
ex2.approx.f32 	f2515,f2514;
add.f32 	f2516,f2515,0f3F800000;
rcp.rn.f32 	f2517,f2516;
mul.f32 	f2518,f2488,0f41200000;
mul.f32 	f2519,f2518,f2517;
mul.f32 	f2520,f2490,0f41200000;
mul.f32 	f2492,f2520,f2519;
mov.b32 	{%rs131,%rs132},r793;
{ cvt.f32.bf16 f2493,%rs131;}
{ cvt.f32.bf16 f2494,%rs132;}
mul.f32 	f2496,f2493,0f3DCCCCCD;
tanh.approx.f32 f2495,f2496;
mul.f32 	f2498,f2494,0f3DCCCCCD;
tanh.approx.f32 f2497,f2498;
mul.f32 	f2521,f2493,0fBFB8AA3B;
ex2.approx.f32 	f2522,f2521;
add.f32 	f2523,f2522,0f3F800000;
rcp.rn.f32 	f2524,f2523;
mul.f32 	f2525,f2495,0f41200000;
mul.f32 	f2526,f2525,f2524;
mul.f32 	f2527,f2497,0f41200000;
mul.f32 	f2499,f2527,f2526;
mov.b32 	{%rs134,%rs135},r794;
{ cvt.f32.bf16 f2500,%rs134;}
{ cvt.f32.bf16 f2501,%rs135;}
mul.f32 	f2503,f2500,0f3DCCCCCD;
tanh.approx.f32 f2502,f2503;
mul.f32 	f2505,f2501,0f3DCCCCCD;
tanh.approx.f32 f2504,f2505;
mul.f32 	f2528,f2500,0fBFB8AA3B;
ex2.approx.f32 	f2529,f2528;
add.f32 	f2530,f2529,0f3F800000;
rcp.rn.f32 	f2531,f2530;
mul.f32 	f2532,f2502,0f41200000;
mul.f32 	f2533,f2532,f2531;
mul.f32 	f2534,f2504,0f41200000;
mul.f32 	f2506,f2534,f2533;
add.s64 	a290,a21,a289;
mul.lo.s64 	a291,a288,a22;
add.s64 	a292,a23,a291;
shl.b64 	a293,a292,1;
add.s64 	a294,a2,a293;
{  cvt.rn.bf16.f32 %rs136,f2506;}
{  cvt.rn.bf16.f32 %rs133,f2499;}
{  cvt.rn.bf16.f32 %rs130,f2492;}
{  cvt.rn.bf16.f32 %rs127,f2485;}
st.global.v4.u16 	[a294],{%rs127,%rs130,%rs133,%rs136};
shl.b64 	a295,a290,1;
add.s64 	a296,a1,a295;
st.global.v4.u32 	[a296],{r791,r792,r793,r794};
$L__BB9_70:
add.s32 	r88,r87,16;
setp.ge.s32 	p45,r88,r39;
@p45 bra 	$L__BB9_94;
add.s32 	r799,r86,r88;
cvt.s64.s32 	a297,r799;
mul.lo.s64 	a298,a297,a20;
shl.b32 	r800,r88,3;
and.b32  	r801,r800,56;
xor.b32  	r802,r801,r85;
shl.b32 	r803,r88,6;
add.s32 	r804,r802,r803;
shl.b32 	r805,r804,1;
add.s32 	r807,r161,r805;
ld.shared.v4.u32 	{r808,r809,r810,r811},[r807];
mov.b32 	{%rs137,%rs138},r808;
{ cvt.f32.bf16 f2535,%rs137;}
{ cvt.f32.bf16 f2536,%rs138;}
mul.f32 	f2538,f2535,0f3DCCCCCD;
tanh.approx.f32 f2537,f2538;
mul.f32 	f2540,f2536,0f3DCCCCCD;
tanh.approx.f32 f2539,f2540;
mul.f32 	f2563,f2535,0fBFB8AA3B;
ex2.approx.f32 	f2564,f2563;
add.f32 	f2565,f2564,0f3F800000;
rcp.rn.f32 	f2566,f2565;
mul.f32 	f2567,f2537,0f41200000;
mul.f32 	f2568,f2567,f2566;
mul.f32 	f2569,f2539,0f41200000;
mul.f32 	f2541,f2569,f2568;
mov.b32 	{%rs140,%rs141},r809;
{ cvt.f32.bf16 f2542,%rs140;}
{ cvt.f32.bf16 f2543,%rs141;}
mul.f32 	f2545,f2542,0f3DCCCCCD;
tanh.approx.f32 f2544,f2545;
mul.f32 	f2547,f2543,0f3DCCCCCD;
tanh.approx.f32 f2546,f2547;
mul.f32 	f2570,f2542,0fBFB8AA3B;
ex2.approx.f32 	f2571,f2570;
add.f32 	f2572,f2571,0f3F800000;
rcp.rn.f32 	f2573,f2572;
mul.f32 	f2574,f2544,0f41200000;
mul.f32 	f2575,f2574,f2573;
mul.f32 	f2576,f2546,0f41200000;
mul.f32 	f2548,f2576,f2575;
mov.b32 	{%rs143,%rs144},r810;
{ cvt.f32.bf16 f2549,%rs143;}
{ cvt.f32.bf16 f2550,%rs144;}
mul.f32 	f2552,f2549,0f3DCCCCCD;
tanh.approx.f32 f2551,f2552;
mul.f32 	f2554,f2550,0f3DCCCCCD;
tanh.approx.f32 f2553,f2554;
mul.f32 	f2577,f2549,0fBFB8AA3B;
ex2.approx.f32 	f2578,f2577;
add.f32 	f2579,f2578,0f3F800000;
rcp.rn.f32 	f2580,f2579;
mul.f32 	f2581,f2551,0f41200000;
mul.f32 	f2582,f2581,f2580;
mul.f32 	f2583,f2553,0f41200000;
mul.f32 	f2555,f2583,f2582;
mov.b32 	{%rs146,%rs147},r811;
{ cvt.f32.bf16 f2556,%rs146;}
{ cvt.f32.bf16 f2557,%rs147;}
mul.f32 	f2559,f2556,0f3DCCCCCD;
tanh.approx.f32 f2558,f2559;
mul.f32 	f2561,f2557,0f3DCCCCCD;
tanh.approx.f32 f2560,f2561;
mul.f32 	f2584,f2556,0fBFB8AA3B;
ex2.approx.f32 	f2585,f2584;
add.f32 	f2586,f2585,0f3F800000;
rcp.rn.f32 	f2587,f2586;
mul.f32 	f2588,f2558,0f41200000;
mul.f32 	f2589,f2588,f2587;
mul.f32 	f2590,f2560,0f41200000;
mul.f32 	f2562,f2590,f2589;
add.s64 	a299,a21,a298;
mul.lo.s64 	a300,a297,a22;
add.s64 	a301,a23,a300;
shl.b64 	a302,a301,1;
add.s64 	a303,a2,a302;
{  cvt.rn.bf16.f32 %rs148,f2562;}
{  cvt.rn.bf16.f32 %rs145,f2555;}
{  cvt.rn.bf16.f32 %rs142,f2548;}
{  cvt.rn.bf16.f32 %rs139,f2541;}
st.global.v4.u16 	[a303],{%rs139,%rs142,%rs145,%rs148};
shl.b64 	a304,a299,1;
add.s64 	a305,a1,a304;
st.global.v4.u32 	[a305],{r808,r809,r810,r811};
bra.uni 	$L__BB9_94;
$L__BB9_45:
mov.f32 	f3071,0f00000000;
mov.f32 	f3072,f3071;
mov.f32 	f3073,f3071;
mov.f32 	f3074,f3071;
mov.f32 	f3075,f3071;
mov.f32 	f3076,f3071;
mov.f32 	f3077,f3071;
mov.f32 	f3078,f3071;
mov.f32 	f3079,f3071;
mov.f32 	f3080,f3071;
mov.f32 	f3081,f3071;
mov.f32 	f3082,f3071;
mov.f32 	f3083,f3071;
mov.f32 	f3084,f3071;
mov.f32 	f3085,f3071;
mov.f32 	f3086,f3071;
mov.f32 	f3087,f3071;
mov.f32 	f3088,f3071;
mov.f32 	f3089,f3071;
mov.f32 	f3090,f3071;
mov.f32 	f3091,f3071;
mov.f32 	f3092,f3071;
mov.f32 	f3093,f3071;
mov.f32 	f3094,f3071;
$L__BB9_53:
shr.s32 	r597,r5,31;
shr.u32 	r598,r597,30;
add.s32 	r599,r5,r598;
and.b32  	r600,r599,-4;
sub.s32 	r601,r5,r600;
shl.b32 	r602,r601,7;
shr.s32 	r606,r120,5;
shl.b32 	r607,r606,4;
shr.s32 	r608,r599,2;
add.s32 	r609,r607,r608;
shl.b32 	r610,r601,4;
and.b32  	r611,r610,48;
{  cvt.rn.bf16.f32 %rs49,f3094;}
xor.b32  	r612,r611,r609;
add.s32 	r613,r612,r602;
shl.b32 	r614,r613,1;
add.s32 	r616,r161,r614;
st.shared.u16 	[r616],%rs49;
{  cvt.rn.bf16.f32 %rs50,f3093;}
or.b32  	r617,r611,8;
xor.b32  	r618,r617,r609;
add.s32 	r619,r602,r618;
shl.b32 	r620,r619,1;
add.s32 	r621,r161,r620;
st.shared.u16 	[r621+128],%rs50;
add.s32 	r622,r609,8;
{  cvt.rn.bf16.f32 %rs51,f3092;}
xor.b32  	r623,r611,r622;
add.s32 	r624,r623,r602;
shl.b32 	r625,r624,1;
add.s32 	r626,r161,r625;
st.shared.u16 	[r626],%rs51;
{  cvt.rn.bf16.f32 %rs52,f3091;}
xor.b32  	r627,r617,r622;
add.s32 	r628,r602,r627;
shl.b32 	r629,r628,1;
add.s32 	r630,r161,r629;
st.shared.u16 	[r630+128],%rs52;
{  cvt.rn.bf16.f32 %rs53,f3090;}
st.shared.u16 	[r616+1024],%rs53;
{  cvt.rn.bf16.f32 %rs54,f3089;}
st.shared.u16 	[r621+1152],%rs54;
{  cvt.rn.bf16.f32 %rs55,f3088;}
st.shared.u16 	[r626+1024],%rs55;
{  cvt.rn.bf16.f32 %rs56,f3087;}
st.shared.u16 	[r630+1152],%rs56;
{  cvt.rn.bf16.f32 %rs57,f3086;}
st.shared.u16 	[r616+2048],%rs57;
{  cvt.rn.bf16.f32 %rs58,f3085;}
st.shared.u16 	[r621+2176],%rs58;
{  cvt.rn.bf16.f32 %rs59,f3084;}
st.shared.u16 	[r626+2048],%rs59;
{  cvt.rn.bf16.f32 %rs60,f3083;}
st.shared.u16 	[r630+2176],%rs60;
{  cvt.rn.bf16.f32 %rs61,f3082;}
st.shared.u16 	[r616+3072],%rs61;
{  cvt.rn.bf16.f32 %rs62,f3081;}
st.shared.u16 	[r621+3200],%rs62;
{  cvt.rn.bf16.f32 %rs63,f3080;}
st.shared.u16 	[r626+3072],%rs63;
{  cvt.rn.bf16.f32 %rs64,f3079;}
st.shared.u16 	[r630+3200],%rs64;
{  cvt.rn.bf16.f32 %rs65,f3078;}
st.shared.u16 	[r616+4096],%rs65;
{  cvt.rn.bf16.f32 %rs66,f3077;}
st.shared.u16 	[r621+4224],%rs66;
{  cvt.rn.bf16.f32 %rs67,f3076;}
st.shared.u16 	[r626+4096],%rs67;
{  cvt.rn.bf16.f32 %rs68,f3075;}
st.shared.u16 	[r630+4224],%rs68;
{  cvt.rn.bf16.f32 %rs69,f3074;}
st.shared.u16 	[r616+5120],%rs69;
{  cvt.rn.bf16.f32 %rs70,f3073;}
st.shared.u16 	[r621+5248],%rs70;
{  cvt.rn.bf16.f32 %rs71,f3072;}
st.shared.u16 	[r626+5120],%rs71;
{  cvt.rn.bf16.f32 %rs72,f3071;}
st.shared.u16 	[r630+5248],%rs72;
bar.sync 	0;
shr.u32 	r631,r118,29;
add.s32 	r632,r4,r631;
and.b32  	r633,r632,-8;
sub.s32 	r634,r4,r633;
shl.b32 	r72,r634,3;
add.s32 	r73,r24,r27;
cvt.s64.s32 	a14,r105;
shl.b32 	r635,r1,6;
cvt.s64.s32 	a225,r635;
cvt.s64.s32 	a226,r72;
add.s64 	a15,a226,a225;
shr.u32 	r636,r105,31;
add.s32 	r637,r105,r636;
shr.s32 	r638,r637,1;
cvt.s64.s32 	a16,r638;
shl.b32 	r639,r1,5;
cvt.s64.s32 	a227,r639;
shl.b32 	r640,r634,2;
cvt.s64.s32 	a228,r640;
add.s64 	a17,a228,a227;
shr.s32 	r74,r632,3;
and.b32  	r75,r74,7;
setp.ge.s32 	p36,r74,r39;
@p36 bra 	$L__BB9_55;
add.s32 	r641,r73,r74;
cvt.s64.s32 	a229,r641;
mul.lo.s64 	a230,a229,a14;
shl.b32 	r642,r75,3;
xor.b32  	r643,r642,r72;
shl.b32 	r644,r74,6;
add.s32 	r645,r643,r644;
shl.b32 	r646,r645,1;
add.s32 	r648,r161,r646;
ld.shared.v4.u32 	{r649,r650,r651,r652},[r648];
mov.b32 	{%rs73,%rs74},r649;
{ cvt.f32.bf16 f2110,%rs73;}
{ cvt.f32.bf16 f2111,%rs74;}
mul.f32 	f2113,f2110,0f3DCCCCCD;
tanh.approx.f32 f2112,f2113;
mul.f32 	f2115,f2111,0f3DCCCCCD;
tanh.approx.f32 f2114,f2115;
mul.f32 	f2138,f2110,0fBFB8AA3B;
ex2.approx.f32 	f2139,f2138;
add.f32 	f2140,f2139,0f3F800000;
rcp.rn.f32 	f2141,f2140;
mul.f32 	f2142,f2112,0f41200000;
mul.f32 	f2143,f2142,f2141;
mul.f32 	f2144,f2114,0f41200000;
mul.f32 	f2116,f2144,f2143;
mov.b32 	{%rs76,%rs77},r650;
{ cvt.f32.bf16 f2117,%rs76;}
{ cvt.f32.bf16 f2118,%rs77;}
mul.f32 	f2120,f2117,0f3DCCCCCD;
tanh.approx.f32 f2119,f2120;
mul.f32 	f2122,f2118,0f3DCCCCCD;
tanh.approx.f32 f2121,f2122;
mul.f32 	f2145,f2117,0fBFB8AA3B;
ex2.approx.f32 	f2146,f2145;
add.f32 	f2147,f2146,0f3F800000;
rcp.rn.f32 	f2148,f2147;
mul.f32 	f2149,f2119,0f41200000;
mul.f32 	f2150,f2149,f2148;
mul.f32 	f2151,f2121,0f41200000;
mul.f32 	f2123,f2151,f2150;
mov.b32 	{%rs79,%rs80},r651;
{ cvt.f32.bf16 f2124,%rs79;}
{ cvt.f32.bf16 f2125,%rs80;}
mul.f32 	f2127,f2124,0f3DCCCCCD;
tanh.approx.f32 f2126,f2127;
mul.f32 	f2129,f2125,0f3DCCCCCD;
tanh.approx.f32 f2128,f2129;
mul.f32 	f2152,f2124,0fBFB8AA3B;
ex2.approx.f32 	f2153,f2152;
add.f32 	f2154,f2153,0f3F800000;
rcp.rn.f32 	f2155,f2154;
mul.f32 	f2156,f2126,0f41200000;
mul.f32 	f2157,f2156,f2155;
mul.f32 	f2158,f2128,0f41200000;
mul.f32 	f2130,f2158,f2157;
mov.b32 	{%rs82,%rs83},r652;
{ cvt.f32.bf16 f2131,%rs82;}
{ cvt.f32.bf16 f2132,%rs83;}
mul.f32 	f2134,f2131,0f3DCCCCCD;
tanh.approx.f32 f2133,f2134;
mul.f32 	f2136,f2132,0f3DCCCCCD;
tanh.approx.f32 f2135,f2136;
mul.f32 	f2159,f2131,0fBFB8AA3B;
ex2.approx.f32 	f2160,f2159;
add.f32 	f2161,f2160,0f3F800000;
rcp.rn.f32 	f2162,f2161;
mul.f32 	f2163,f2133,0f41200000;
mul.f32 	f2164,f2163,f2162;
mul.f32 	f2165,f2135,0f41200000;
mul.f32 	f2137,f2165,f2164;
add.s64 	a231,a15,a230;
mul.lo.s64 	a232,a229,a16;
add.s64 	a233,a17,a232;
shl.b64 	a234,a233,1;
add.s64 	a235,a2,a234;
{  cvt.rn.bf16.f32 %rs84,f2137;}
{  cvt.rn.bf16.f32 %rs81,f2130;}
{  cvt.rn.bf16.f32 %rs78,f2123;}
{  cvt.rn.bf16.f32 %rs75,f2116;}
st.global.v4.u16 	[a235],{%rs75,%rs78,%rs81,%rs84};
shl.b64 	a236,a231,1;
add.s64 	a237,a1,a236;
st.global.v4.u32 	[a237],{r649,r650,r651,r652};
$L__BB9_55:
add.s32 	r76,r74,16;
setp.ge.s32 	p37,r76,r39;
@p37 bra 	$L__BB9_57;
add.s32 	r657,r73,r76;
cvt.s64.s32 	a238,r657;
mul.lo.s64 	a239,a238,a14;
shl.b32 	r658,r75,3;
xor.b32  	r659,r658,r72;
shl.b32 	r660,r76,6;
add.s32 	r661,r659,r660;
shl.b32 	r662,r661,1;
add.s32 	r664,r161,r662;
ld.shared.v4.u32 	{r665,r666,r667,r668},[r664];
mov.b32 	{%rs85,%rs86},r665;
{ cvt.f32.bf16 f2166,%rs85;}
{ cvt.f32.bf16 f2167,%rs86;}
mul.f32 	f2169,f2166,0f3DCCCCCD;
tanh.approx.f32 f2168,f2169;
mul.f32 	f2171,f2167,0f3DCCCCCD;
tanh.approx.f32 f2170,f2171;
mul.f32 	f2194,f2166,0fBFB8AA3B;
ex2.approx.f32 	f2195,f2194;
add.f32 	f2196,f2195,0f3F800000;
rcp.rn.f32 	f2197,f2196;
mul.f32 	f2198,f2168,0f41200000;
mul.f32 	f2199,f2198,f2197;
mul.f32 	f2200,f2170,0f41200000;
mul.f32 	f2172,f2200,f2199;
mov.b32 	{%rs88,%rs89},r666;
{ cvt.f32.bf16 f2173,%rs88;}
{ cvt.f32.bf16 f2174,%rs89;}
mul.f32 	f2176,f2173,0f3DCCCCCD;
tanh.approx.f32 f2175,f2176;
mul.f32 	f2178,f2174,0f3DCCCCCD;
tanh.approx.f32 f2177,f2178;
mul.f32 	f2201,f2173,0fBFB8AA3B;
ex2.approx.f32 	f2202,f2201;
add.f32 	f2203,f2202,0f3F800000;
rcp.rn.f32 	f2204,f2203;
mul.f32 	f2205,f2175,0f41200000;
mul.f32 	f2206,f2205,f2204;
mul.f32 	f2207,f2177,0f41200000;
mul.f32 	f2179,f2207,f2206;
mov.b32 	{%rs91,%rs92},r667;
{ cvt.f32.bf16 f2180,%rs91;}
{ cvt.f32.bf16 f2181,%rs92;}
mul.f32 	f2183,f2180,0f3DCCCCCD;
tanh.approx.f32 f2182,f2183;
mul.f32 	f2185,f2181,0f3DCCCCCD;
tanh.approx.f32 f2184,f2185;
mul.f32 	f2208,f2180,0fBFB8AA3B;
ex2.approx.f32 	f2209,f2208;
add.f32 	f2210,f2209,0f3F800000;
rcp.rn.f32 	f2211,f2210;
mul.f32 	f2212,f2182,0f41200000;
mul.f32 	f2213,f2212,f2211;
mul.f32 	f2214,f2184,0f41200000;
mul.f32 	f2186,f2214,f2213;
mov.b32 	{%rs94,%rs95},r668;
{ cvt.f32.bf16 f2187,%rs94;}
{ cvt.f32.bf16 f2188,%rs95;}
mul.f32 	f2190,f2187,0f3DCCCCCD;
tanh.approx.f32 f2189,f2190;
mul.f32 	f2192,f2188,0f3DCCCCCD;
tanh.approx.f32 f2191,f2192;
mul.f32 	f2215,f2187,0fBFB8AA3B;
ex2.approx.f32 	f2216,f2215;
add.f32 	f2217,f2216,0f3F800000;
rcp.rn.f32 	f2218,f2217;
mul.f32 	f2219,f2189,0f41200000;
mul.f32 	f2220,f2219,f2218;
mul.f32 	f2221,f2191,0f41200000;
mul.f32 	f2193,f2221,f2220;
add.s64 	a240,a15,a239;
mul.lo.s64 	a241,a238,a16;
add.s64 	a242,a17,a241;
shl.b64 	a243,a242,1;
add.s64 	a244,a2,a243;
{  cvt.rn.bf16.f32 %rs96,f2193;}
{  cvt.rn.bf16.f32 %rs93,f2186;}
{  cvt.rn.bf16.f32 %rs90,f2179;}
{  cvt.rn.bf16.f32 %rs87,f2172;}
st.global.v4.u16 	[a244],{%rs87,%rs90,%rs93,%rs96};
shl.b64 	a245,a240,1;
add.s64 	a246,a1,a245;
st.global.v4.u32 	[a246],{r665,r666,r667,r668};
$L__BB9_57:
add.s32 	r77,r74,32;
setp.ge.s32 	p38,r77,r39;
@p38 bra 	$L__BB9_94;
add.s32 	r673,r73,r77;
cvt.s64.s32 	a247,r673;
mul.lo.s64 	a248,a247,a14;
shl.b32 	r674,r75,3;
xor.b32  	r675,r674,r72;
shl.b32 	r676,r77,6;
add.s32 	r677,r675,r676;
shl.b32 	r678,r677,1;
add.s32 	r680,r161,r678;
ld.shared.v4.u32 	{r681,r682,r683,r684},[r680];
mov.b32 	{%rs97,%rs98},r681;
{ cvt.f32.bf16 f2222,%rs97;}
{ cvt.f32.bf16 f2223,%rs98;}
mul.f32 	f2225,f2222,0f3DCCCCCD;
tanh.approx.f32 f2224,f2225;
mul.f32 	f2227,f2223,0f3DCCCCCD;
tanh.approx.f32 f2226,f2227;
mul.f32 	f2250,f2222,0fBFB8AA3B;
ex2.approx.f32 	f2251,f2250;
add.f32 	f2252,f2251,0f3F800000;
rcp.rn.f32 	f2253,f2252;
mul.f32 	f2254,f2224,0f41200000;
mul.f32 	f2255,f2254,f2253;
mul.f32 	f2256,f2226,0f41200000;
mul.f32 	f2228,f2256,f2255;
mov.b32 	{%rs100,%rs101},r682;
{ cvt.f32.bf16 f2229,%rs100;}
{ cvt.f32.bf16 f2230,%rs101;}
mul.f32 	f2232,f2229,0f3DCCCCCD;
tanh.approx.f32 f2231,f2232;
mul.f32 	f2234,f2230,0f3DCCCCCD;
tanh.approx.f32 f2233,f2234;
mul.f32 	f2257,f2229,0fBFB8AA3B;
ex2.approx.f32 	f2258,f2257;
add.f32 	f2259,f2258,0f3F800000;
rcp.rn.f32 	f2260,f2259;
mul.f32 	f2261,f2231,0f41200000;
mul.f32 	f2262,f2261,f2260;
mul.f32 	f2263,f2233,0f41200000;
mul.f32 	f2235,f2263,f2262;
mov.b32 	{%rs103,%rs104},r683;
{ cvt.f32.bf16 f2236,%rs103;}
{ cvt.f32.bf16 f2237,%rs104;}
mul.f32 	f2239,f2236,0f3DCCCCCD;
tanh.approx.f32 f2238,f2239;
mul.f32 	f2241,f2237,0f3DCCCCCD;
tanh.approx.f32 f2240,f2241;
mul.f32 	f2264,f2236,0fBFB8AA3B;
ex2.approx.f32 	f2265,f2264;
add.f32 	f2266,f2265,0f3F800000;
rcp.rn.f32 	f2267,f2266;
mul.f32 	f2268,f2238,0f41200000;
mul.f32 	f2269,f2268,f2267;
mul.f32 	f2270,f2240,0f41200000;
mul.f32 	f2242,f2270,f2269;
mov.b32 	{%rs106,%rs107},r684;
{ cvt.f32.bf16 f2243,%rs106;}
{ cvt.f32.bf16 f2244,%rs107;}
mul.f32 	f2246,f2243,0f3DCCCCCD;
tanh.approx.f32 f2245,f2246;
mul.f32 	f2248,f2244,0f3DCCCCCD;
tanh.approx.f32 f2247,f2248;
mul.f32 	f2271,f2243,0fBFB8AA3B;
ex2.approx.f32 	f2272,f2271;
add.f32 	f2273,f2272,0f3F800000;
rcp.rn.f32 	f2274,f2273;
mul.f32 	f2275,f2245,0f41200000;
mul.f32 	f2276,f2275,f2274;
mul.f32 	f2277,f2247,0f41200000;
mul.f32 	f2249,f2277,f2276;
add.s64 	a249,a15,a248;
mul.lo.s64 	a250,a247,a16;
add.s64 	a251,a17,a250;
shl.b64 	a252,a251,1;
add.s64 	a253,a2,a252;
{  cvt.rn.bf16.f32 %rs108,f2249;}
{  cvt.rn.bf16.f32 %rs105,f2242;}
{  cvt.rn.bf16.f32 %rs102,f2235;}
{  cvt.rn.bf16.f32 %rs99,f2228;}
st.global.v4.u16 	[a253],{%rs99,%rs102,%rs105,%rs108};
shl.b64 	a254,a249,1;
add.s64 	a255,a1,a254;
st.global.v4.u32 	[a255],{r681,r682,r683,r684};
bra.uni 	$L__BB9_94;
$L__BB9_16:
shr.s32 	r198,r41,31;
shr.u32 	r199,r198,26;
add.s32 	r200,r41,r199;
and.b32  	r201,r200,-64;
sub.s32 	r42,r41,r201;
shr.u32 	r202,r1,31;
add.s32 	r203,r1,r202;
and.b32  	r204,r203,-2;
sub.s32 	r205,r1,r204;
cvt.s64.s32 	a7,r205;
mov.u32 	r1113,0;
mov.f32 	f2951,0f00000000;
mov.f32 	f2952,f2951;
mov.f32 	f2953,f2951;
mov.f32 	f2954,f2951;
mov.f32 	f2955,f2951;
mov.f32 	f2956,f2951;
mov.f32 	f2957,f2951;
mov.f32 	f2958,f2951;
mov.f32 	f2959,f2951;
mov.f32 	f2960,f2951;
mov.f32 	f2961,f2951;
mov.f32 	f2962,f2951;
mov.f32 	f2963,f2951;
mov.f32 	f2964,f2951;
mov.f32 	f2965,f2951;
mov.f32 	f2966,f2951;
mov.f32 	f2967,f2951;
mov.f32 	f2968,f2951;
mov.f32 	f2969,f2951;
mov.f32 	f2970,f2951;
mov.f32 	f2971,f2951;
mov.f32 	f2972,f2951;
mov.f32 	f2973,f2951;
mov.f32 	f2974,f2951;
mov.f32 	f2975,f2951;
mov.f32 	f2976,f2951;
mov.f32 	f2977,f2951;
mov.f32 	f2978,f2951;
mov.f32 	f2979,f2951;
mov.f32 	f2980,f2951;
mov.f32 	f2981,f2951;
mov.f32 	f2982,f2951;
mov.f32 	f2919,f2951;
mov.f32 	f2920,f2951;
mov.f32 	f2921,f2951;
mov.f32 	f2922,f2951;
mov.f32 	f2923,f2951;
mov.f32 	f2924,f2951;
mov.f32 	f2925,f2951;
mov.f32 	f2926,f2951;
mov.f32 	f2927,f2951;
mov.f32 	f2928,f2951;
mov.f32 	f2929,f2951;
mov.f32 	f2930,f2951;
mov.f32 	f2931,f2951;
mov.f32 	f2932,f2951;
mov.f32 	f2933,f2951;
mov.f32 	f2934,f2951;
mov.f32 	f2935,f2951;
mov.f32 	f2936,f2951;
mov.f32 	f2937,f2951;
mov.f32 	f2938,f2951;
mov.f32 	f2939,f2951;
mov.f32 	f2940,f2951;
mov.f32 	f2941,f2951;
mov.f32 	f2942,f2951;
mov.f32 	f2943,f2951;
mov.f32 	f2944,f2951;
mov.f32 	f2945,f2951;
mov.f32 	f2946,f2951;
mov.f32 	f2947,f2951;
mov.f32 	f2948,f2951;
mov.f32 	f2949,f2951;
mov.f32 	f2950,f2951;
$L__BB9_17:
mov.u32 	r44,r1113;
mov.u32 	r1084,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a64,r1111,-1431655765;
shr.u64 	a65,a64,33;
cvt.u32.u64 	r206,a65;
and.b32  	r45,r206,1;
mul.lo.s32 	r207,r206,3;
sub.s32 	r46,r1111,r207;
shl.b32 	r208,r46,3;
add.s32 	r47,r1084,r208;
$L__BB9_18:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r47],r45; selp.b32 r210,1,0,p;}
setp.eq.s32 	p15,r210,0;
@p15 bra 	$L__BB9_18;
wgmma.fence.sync.aligned;
mad.lo.s32 	r217,r46,1152,r38;
add.s32 	r218,r217,576;
cvt.u64.u32 	a74,r217;
or.b64  	a66,a74,4611686293305294848;
cvt.u64.u32 	a75,r218;
or.b64  	a67,a75,4611686293305294848;
mov.u32 	r213,0;
{.reg .pred p;setp.ne.u32 p,r213,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2950,f2949,f2948,f2947,f2946,f2945,f2944,f2943,f2942,f2941,f2940,f2939,f2938,f2937,f2936,f2935,f2934,f2933,f2932,f2931,f2930,f2929,f2928,f2927,f2926,f2925,f2924,f2923,f2922,f2921,f2920,f2919},a66,a67,p,1,1;}
add.s32 	r219,r217,2;
cvt.u64.u32 	a76,r219;
or.b64  	a68,a76,4611686293305294848;
add.s32 	r220,r217,578;
cvt.u64.u32 	a77,r220;
or.b64  	a69,a77,4611686293305294848;
mov.u32 	r216,1;
{.reg .pred p;setp.ne.u32 p,r216,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2950,f2949,f2948,f2947,f2946,f2945,f2944,f2943,f2942,f2941,f2940,f2939,f2938,f2937,f2936,f2935,f2934,f2933,f2932,f2931,f2930,f2929,f2928,f2927,f2926,f2925,f2924,f2923,f2922,f2921,f2920,f2919},a68,a69,p,1,1;}
add.s32 	r221,r217,4;
cvt.u64.u32 	a78,r221;
or.b64  	a70,a78,4611686293305294848;
add.s32 	r222,r217,580;
cvt.u64.u32 	a79,r222;
or.b64  	a71,a79,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r216,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2950,f2949,f2948,f2947,f2946,f2945,f2944,f2943,f2942,f2941,f2940,f2939,f2938,f2937,f2936,f2935,f2934,f2933,f2932,f2931,f2930,f2929,f2928,f2927,f2926,f2925,f2924,f2923,f2922,f2921,f2920,f2919},a70,a71,p,1,1;}
add.s32 	r223,r217,6;
cvt.u64.u32 	a80,r223;
or.b64  	a72,a80,4611686293305294848;
add.s32 	r224,r217,582;
cvt.u64.u32 	a81,r224;
or.b64  	a73,a81,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r216,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2950,f2949,f2948,f2947,f2946,f2945,f2944,f2943,f2942,f2941,f2940,f2939,f2938,f2937,f2936,f2935,f2934,f2933,f2932,f2931,f2930,f2929,f2928,f2927,f2926,f2925,f2924,f2923,f2922,f2921,f2920,f2919},a72,a73,p,1,1;}
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 1;
mul.wide.u32 	a82,r44,-1431655765;
shr.u64 	a83,a82,33;
cvt.u32.u64 	r225,a83;
mul.lo.s32 	r226,r225,3;
sub.s32 	r227,r44,r226;
mad.lo.s32 	r229,r227,18432,r161;
shl.b32 	r230,r42,2;
add.s32 	r231,r229,r230;
ld.shared.f32 	f1245,[r229+17408];
ld.shared.f32 	f1246,[r231+8192];
mul.f32 	f1247,f1245,f1246;
fma.rn.f32 	f161,f2918,f1247,f2951;
fma.rn.f32 	f162,f2917,f1247,f2952;
ld.shared.f32 	f1248,[r231+8224];
mul.f32 	f1249,f1245,f1248;
fma.rn.f32 	f163,f2916,f1249,f2953;
fma.rn.f32 	f164,f2915,f1249,f2954;
fma.rn.f32 	f165,f2914,f1247,f2955;
fma.rn.f32 	f166,f2913,f1247,f2956;
fma.rn.f32 	f167,f2912,f1249,f2957;
fma.rn.f32 	f168,f2911,f1249,f2958;
fma.rn.f32 	f169,f2910,f1247,f2959;
fma.rn.f32 	f170,f2909,f1247,f2960;
fma.rn.f32 	f171,f2908,f1249,f2961;
fma.rn.f32 	f172,f2907,f1249,f2962;
fma.rn.f32 	f173,f2906,f1247,f2963;
fma.rn.f32 	f174,f2905,f1247,f2964;
fma.rn.f32 	f175,f2904,f1249,f2965;
fma.rn.f32 	f176,f2903,f1249,f2966;
fma.rn.f32 	f177,f2902,f1247,f2967;
fma.rn.f32 	f178,f2901,f1247,f2968;
fma.rn.f32 	f179,f2900,f1249,f2969;
fma.rn.f32 	f180,f2899,f1249,f2970;
fma.rn.f32 	f181,f2898,f1247,f2971;
fma.rn.f32 	f182,f2897,f1247,f2972;
fma.rn.f32 	f183,f2896,f1249,f2973;
fma.rn.f32 	f184,f2895,f1249,f2974;
fma.rn.f32 	f185,f2894,f1247,f2975;
fma.rn.f32 	f186,f2893,f1247,f2976;
fma.rn.f32 	f187,f2892,f1249,f2977;
fma.rn.f32 	f188,f2891,f1249,f2978;
fma.rn.f32 	f189,f2890,f1247,f2979;
fma.rn.f32 	f190,f2889,f1247,f2980;
fma.rn.f32 	f191,f2888,f1249,f2981;
fma.rn.f32 	f192,f2887,f1249,f2982;
add.s32 	r48,r44,3;
setp.ge.s32 	p16,r48,r23;
@p16 bra 	$L__BB9_22;
bar.sync 	0;
@p4 bra 	$L__BB9_22;
add.s32 	r1099,r44,3;
mov.u32 	r1098,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a86,r1099,-1431655765;
shr.u64 	a87,a86,33;
cvt.u32.u64 	r241,a87;
mul.lo.s32 	r242,r241,3;
sub.s32 	r243,r1099,r242;
mad.lo.s32 	r244,r1099,r22,r19;
mad.lo.s32 	r245,r1099,r22,r21;
shl.b32 	r246,r243,3;
add.s32 	r240,r1098,r246;
mov.u32 	r234,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r240],r234;
mul.wide.s32 	a88,r244,2;
cvt.u64.u32 	a89,r2;
or.b64  	a90,a88,a89;
mul.lo.s64 	a91,a90,9216;
add.s64 	a84,a28,a91;
mad.lo.s32 	r235,r243,18432,r161;
mov.u32 	r236,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r235],[a84],r236,[r240];
mul.wide.s32 	a92,r245,2;
add.s64 	a93,a92,a7;
mul.lo.s64 	a94,a93,9216;
add.s64 	a85,a30,a94;
add.s32 	r238,r235,9216;
mov.u32 	r239,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r238],[a85],r239,[r240];
$L__BB9_22:
add.s32 	r49,r44,2;
setp.eq.s32 	p18,r49,r23;
mad.lo.s32 	r253,r46,18432,r161;
add.s32 	r254,r253,r230;
@p18 bra 	$L__BB9_29;
add.s32 	r1085,r44,2;
mul.wide.u32 	a95,r1085,-1431655765;
shr.u64 	a96,a95,33;
cvt.u32.u64 	r255,a96;
mul.lo.s32 	r256,r255,3;
sub.s32 	r52,r1085,r256;
and.b32  	r53,r255,1;
$L__BB9_24:
mov.u32 	r1086,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
shl.b32 	r260,r52,3;
add.s32 	r258,r1086,r260;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r258],r53; selp.b32 r257,1,0,p;}
setp.eq.s32 	p19,r257,0;
@p19 bra 	$L__BB9_24;
wgmma.fence.sync.aligned;
mad.lo.s32 	r266,r52,1152,r38;
add.s32 	r267,r266,576;
cvt.u64.u32 	a105,r266;
or.b64  	a97,a105,4611686293305294848;
cvt.u64.u32 	a106,r267;
or.b64  	a98,a106,4611686293305294848;
mov.u32 	r262,0;
{.reg .pred p;setp.ne.u32 p,r262,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a97,a98,p,1,1;}
add.s32 	r268,r266,2;
cvt.u64.u32 	a107,r268;
or.b64  	a99,a107,4611686293305294848;
add.s32 	r269,r266,578;
cvt.u64.u32 	a108,r269;
or.b64  	a100,a108,4611686293305294848;
mov.u32 	r265,1;
{.reg .pred p;setp.ne.u32 p,r265,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a99,a100,p,1,1;}
add.s32 	r270,r266,4;
cvt.u64.u32 	a109,r270;
or.b64  	a101,a109,4611686293305294848;
add.s32 	r271,r266,580;
cvt.u64.u32 	a110,r271;
or.b64  	a102,a110,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r265,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a101,a102,p,1,1;}
add.s32 	r272,r266,6;
cvt.u64.u32 	a111,r272;
or.b64  	a103,a111,4611686293305294848;
add.s32 	r273,r266,582;
cvt.u64.u32 	a112,r273;
or.b64  	a104,a112,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r265,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2918,f2917,f2916,f2915,f2914,f2913,f2912,f2911,f2910,f2909,f2908,f2907,f2906,f2905,f2904,f2903,f2902,f2901,f2900,f2899,f2898,f2897,f2896,f2895,f2894,f2893,f2892,f2891,f2890,f2889,f2888,f2887},a103,a104,p,1,1;}
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 1;
add.s32 	r1076,r253,17408;
ld.shared.f32 	f1506,[r1076];
add.s32 	r1077,r254,8192;
ld.shared.f32 	f1507,[r1077];
mul.f32 	f1508,f1506,f1507;
fma.rn.f32 	f2951,f2950,f1508,f161;
fma.rn.f32 	f2952,f2949,f1508,f162;
add.s32 	r1078,r254,8192;
ld.shared.f32 	f1509,[r1078+32];
mul.f32 	f1510,f1506,f1509;
fma.rn.f32 	f2953,f2948,f1510,f163;
fma.rn.f32 	f2954,f2947,f1510,f164;
fma.rn.f32 	f2955,f2946,f1508,f165;
fma.rn.f32 	f2956,f2945,f1508,f166;
fma.rn.f32 	f2957,f2944,f1510,f167;
fma.rn.f32 	f2958,f2943,f1510,f168;
fma.rn.f32 	f2959,f2942,f1508,f169;
fma.rn.f32 	f2960,f2941,f1508,f170;
fma.rn.f32 	f2961,f2940,f1510,f171;
fma.rn.f32 	f2962,f2939,f1510,f172;
fma.rn.f32 	f2963,f2938,f1508,f173;
fma.rn.f32 	f2964,f2937,f1508,f174;
fma.rn.f32 	f2965,f2936,f1510,f175;
fma.rn.f32 	f2966,f2935,f1510,f176;
fma.rn.f32 	f2967,f2934,f1508,f177;
fma.rn.f32 	f2968,f2933,f1508,f178;
fma.rn.f32 	f2969,f2932,f1510,f179;
fma.rn.f32 	f2970,f2931,f1510,f180;
fma.rn.f32 	f2971,f2930,f1508,f181;
fma.rn.f32 	f2972,f2929,f1508,f182;
fma.rn.f32 	f2973,f2928,f1510,f183;
fma.rn.f32 	f2974,f2927,f1510,f184;
fma.rn.f32 	f2975,f2926,f1508,f185;
fma.rn.f32 	f2976,f2925,f1508,f186;
fma.rn.f32 	f2977,f2924,f1510,f187;
fma.rn.f32 	f2978,f2923,f1510,f188;
fma.rn.f32 	f2979,f2922,f1508,f189;
fma.rn.f32 	f2980,f2921,f1508,f190;
fma.rn.f32 	f2981,f2920,f1510,f191;
fma.rn.f32 	f2982,f2919,f1510,f192;
add.s32 	r54,r44,4;
setp.ge.s32 	p20,r54,r23;
@p20 bra 	$L__BB9_28;
bar.sync 	0;
@p4 bra 	$L__BB9_28;
add.s32 	r1103,r44,4;
mov.u32 	r1102,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a115,r1103,-1431655765;
shr.u64 	a116,a115,33;
cvt.u32.u64 	r283,a116;
mul.lo.s32 	r284,r283,3;
sub.s32 	r285,r1103,r284;
mad.lo.s32 	r286,r1103,r22,r19;
mad.lo.s32 	r287,r1103,r22,r21;
shl.b32 	r288,r285,3;
add.s32 	r282,r1102,r288;
mov.u32 	r276,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r282],r276;
mul.wide.s32 	a117,r286,2;
cvt.u64.u32 	a118,r2;
or.b64  	a119,a117,a118;
mul.lo.s64 	a120,a119,9216;
add.s64 	a113,a28,a120;
mad.lo.s32 	r277,r285,18432,r161;
mov.u32 	r278,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r277],[a113],r278,[r282];
mul.wide.s32 	a121,r287,2;
add.s64 	a122,a121,a7;
mul.lo.s64 	a123,a122,9216;
add.s64 	a114,a30,a123;
add.s32 	r280,r277,9216;
mov.u32 	r281,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r280],[a114],r281,[r282];
$L__BB9_28:
add.s32 	r1113,r44,2;
add.s32 	r1111,r44,3;
setp.eq.s32 	p22,r1111,r23;
@p22 bra 	$L__BB9_33;
bra.uni 	$L__BB9_17;
$L__BB9_33:
wgmma.wait_group.sync.aligned 0;
mul.wide.u32 	a135,r1113,-1431655765;
shr.u64 	a136,a135,33;
cvt.u32.u64 	r313,a136;
mul.lo.s32 	r314,r313,3;
sub.s32 	r315,r1113,r314;
mad.lo.s32 	r317,r315,18432,r161;
shr.s32 	r318,r41,31;
shr.u32 	r319,r318,26;
add.s32 	r320,r41,r319;
and.b32  	r321,r320,1073741760;
sub.s32 	r322,r41,r321;
shl.b32 	r323,r322,2;
add.s32 	r324,r317,r323;
ld.shared.f32 	f1548,[r317+17408];
ld.shared.f32 	f1549,[r324+8192];
mul.f32 	f1550,f1548,f1549;
fma.rn.f32 	f3015,f2918,f1550,f2951;
fma.rn.f32 	f3016,f2917,f1550,f2952;
ld.shared.f32 	f1551,[r324+8224];
mul.f32 	f1552,f1548,f1551;
fma.rn.f32 	f3017,f2916,f1552,f2953;
fma.rn.f32 	f3018,f2915,f1552,f2954;
fma.rn.f32 	f3019,f2914,f1550,f2955;
fma.rn.f32 	f3020,f2913,f1550,f2956;
fma.rn.f32 	f3021,f2912,f1552,f2957;
fma.rn.f32 	f3022,f2911,f1552,f2958;
fma.rn.f32 	f3023,f2910,f1550,f2959;
fma.rn.f32 	f3024,f2909,f1550,f2960;
fma.rn.f32 	f3025,f2908,f1552,f2961;
fma.rn.f32 	f3026,f2907,f1552,f2962;
fma.rn.f32 	f3027,f2906,f1550,f2963;
fma.rn.f32 	f3028,f2905,f1550,f2964;
fma.rn.f32 	f3029,f2904,f1552,f2965;
fma.rn.f32 	f3030,f2903,f1552,f2966;
fma.rn.f32 	f3031,f2902,f1550,f2967;
fma.rn.f32 	f3032,f2901,f1550,f2968;
fma.rn.f32 	f3033,f2900,f1552,f2969;
fma.rn.f32 	f3034,f2899,f1552,f2970;
fma.rn.f32 	f3035,f2898,f1550,f2971;
fma.rn.f32 	f3036,f2897,f1550,f2972;
fma.rn.f32 	f3037,f2896,f1552,f2973;
fma.rn.f32 	f3038,f2895,f1552,f2974;
fma.rn.f32 	f3039,f2894,f1550,f2975;
fma.rn.f32 	f3040,f2893,f1550,f2976;
fma.rn.f32 	f3041,f2892,f1552,f2977;
fma.rn.f32 	f3042,f2891,f1552,f2978;
fma.rn.f32 	f3043,f2890,f1550,f2979;
fma.rn.f32 	f3044,f2889,f1550,f2980;
fma.rn.f32 	f3045,f2888,f1552,f2981;
fma.rn.f32 	f3046,f2887,f1552,f2982;
add.s32 	r57,r1113,3;
setp.ge.s32 	p25,r57,r23;
@p25 bra 	$L__BB9_36;
bar.sync 	0;
@p4 bra 	$L__BB9_36;
mov.u32 	r1101,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mov.u32 	r1100,%ctaid.x;
mul.wide.u32 	a139,r57,-1431655765;
shr.u64 	a140,a139,33;
cvt.u32.u64 	r334,a140;
mul.lo.s32 	r335,r334,3;
sub.s32 	r336,r57,r335;
mad.lo.s32 	r337,r57,r22,r19;
mad.lo.s32 	r338,r57,r22,r21;
shl.b32 	r339,r336,3;
add.s32 	r333,r1101,r339;
mov.u32 	r327,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r333],r327;
mul.wide.s32 	a141,r337,2;
cvt.u64.u32 	a142,r2;
or.b64  	a143,a141,a142;
mul.lo.s64 	a144,a143,9216;
add.s64 	a137,a28,a144;
mad.lo.s32 	r328,r336,18432,r161;
mov.u32 	r329,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r328],[a137],r329,[r333];
mul.wide.s32 	a145,r338,2;
shr.u32 	r345,r1100,31;
add.s32 	r346,r1100,r345;
and.b32  	r347,r346,-2;
sub.s32 	r348,r1100,r347;
cvt.s64.s32 	a146,r348;
add.s64 	a147,a145,a146;
mul.lo.s64 	a148,a147,9216;
add.s64 	a138,a30,a148;
add.s32 	r331,r328,9216;
mov.u32 	r332,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r331],[a138],r332,[r333];
bra.uni 	$L__BB9_36;
$L__BB9_29:
wgmma.wait_group.sync.aligned 0;
add.s32 	r1079,r253,17408;
ld.shared.f32 	f1511,[r1079];
add.s32 	r1080,r254,8192;
ld.shared.f32 	f1512,[r1080];
mul.f32 	f1513,f1511,f1512;
fma.rn.f32 	f3015,f2950,f1513,f161;
fma.rn.f32 	f3016,f2949,f1513,f162;
add.s32 	r1081,r254,8192;
ld.shared.f32 	f1514,[r1081+32];
mul.f32 	f1515,f1511,f1514;
fma.rn.f32 	f3017,f2948,f1515,f163;
fma.rn.f32 	f3018,f2947,f1515,f164;
fma.rn.f32 	f3019,f2946,f1513,f165;
fma.rn.f32 	f3020,f2945,f1513,f166;
fma.rn.f32 	f3021,f2944,f1515,f167;
fma.rn.f32 	f3022,f2943,f1515,f168;
fma.rn.f32 	f3023,f2942,f1513,f169;
fma.rn.f32 	f3024,f2941,f1513,f170;
fma.rn.f32 	f3025,f2940,f1515,f171;
fma.rn.f32 	f3026,f2939,f1515,f172;
fma.rn.f32 	f3027,f2938,f1513,f173;
fma.rn.f32 	f3028,f2937,f1513,f174;
fma.rn.f32 	f3029,f2936,f1515,f175;
fma.rn.f32 	f3030,f2935,f1515,f176;
fma.rn.f32 	f3031,f2934,f1513,f177;
fma.rn.f32 	f3032,f2933,f1513,f178;
fma.rn.f32 	f3033,f2932,f1515,f179;
fma.rn.f32 	f3034,f2931,f1515,f180;
fma.rn.f32 	f3035,f2930,f1513,f181;
fma.rn.f32 	f3036,f2929,f1513,f182;
fma.rn.f32 	f3037,f2928,f1515,f183;
fma.rn.f32 	f3038,f2927,f1515,f184;
fma.rn.f32 	f3039,f2926,f1513,f185;
fma.rn.f32 	f3040,f2925,f1513,f186;
fma.rn.f32 	f3041,f2924,f1515,f187;
fma.rn.f32 	f3042,f2923,f1515,f188;
fma.rn.f32 	f3043,f2922,f1513,f189;
fma.rn.f32 	f3044,f2921,f1513,f190;
fma.rn.f32 	f3045,f2920,f1515,f191;
fma.rn.f32 	f3046,f2919,f1515,f192;
add.s32 	r55,r44,4;
setp.ge.s32 	p23,r55,r23;
@p23 bra 	$L__BB9_36;
bar.sync 	0;
@p4 bra 	$L__BB9_36;
mov.u32 	r1097,_ZZ6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a126,r55,-1431655765;
shr.u64 	a127,a126,33;
cvt.u32.u64 	r302,a127;
mul.lo.s32 	r303,r302,3;
sub.s32 	r304,r55,r303;
mad.lo.s32 	r305,r55,r22,r19;
mad.lo.s32 	r306,r55,r22,r21;
shl.b32 	r307,r304,3;
add.s32 	r301,r1097,r307;
mov.u32 	r295,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r301],r295;
mul.wide.s32 	a128,r305,2;
cvt.u64.u32 	a129,r2;
or.b64  	a130,a128,a129;
mul.lo.s64 	a131,a130,9216;
add.s64 	a124,a28,a131;
mad.lo.s32 	r296,r304,18432,r161;
mov.u32 	r297,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r296],[a124],r297,[r301];
mul.wide.s32 	a132,r306,2;
add.s64 	a133,a132,a7;
mul.lo.s64 	a134,a133,9216;
add.s64 	a125,a30,a134;
add.s32 	r299,r296,9216;
mov.u32 	r300,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r299],[a125],r300,[r301];
$L__BB9_36:
mov.u32 	r1096,%tid.x;
shr.s32 	r1095,r1096,31;
mov.u32 	r1094,%ctaid.y;
add.s32 	r1093,r1096,r119;
shr.u32 	r1092,r1095,27;
add.s32 	r1091,r1096,r1092;
and.b32  	r1090,r1091,-32;
sub.s32 	r1089,r1096,r1090;
mov.u32 	r1088,%ctaid.x;
ld.param.u32 	r1087,[arg8];
bar.sync 	0;
shr.s32 	r369,r1091,5;
shl.b32 	r370,r369,4;
add.s32 	r371,r370,r40;
and.b32  	r375,r180,2147483644;
sub.s32 	r376,r1089,r375;
shl.b32 	r377,r376,1;
{ cvt.rn.bf16x2.f32 r349,f3016,f3015;}
shl.b32 	r378,r371,6;
shl.b32 	r379,r371,3;
and.b32  	r380,r379,56;
xor.b32  	r381,r380,r377;
add.s32 	r382,r381,r378;
shl.b32 	r383,r382,1;
add.s32 	r385,r161,r383;
st.shared.u32 	[r385],r349;
add.s32 	r386,r371,8;
{ cvt.rn.bf16x2.f32 r350,f3018,f3017;}
shl.b32 	r387,r386,6;
shl.b32 	r388,r386,3;
and.b32  	r389,r388,56;
xor.b32  	r390,r389,r377;
add.s32 	r391,r390,r387;
shl.b32 	r392,r391,1;
add.s32 	r393,r161,r392;
st.shared.u32 	[r393],r350;
add.s32 	r394,r377,8;
{ cvt.rn.bf16x2.f32 r351,f3020,f3019;}
xor.b32  	r395,r380,r394;
add.s32 	r396,r395,r378;
shl.b32 	r397,r396,1;
add.s32 	r398,r161,r397;
st.shared.u32 	[r398],r351;
{ cvt.rn.bf16x2.f32 r352,f3022,f3021;}
xor.b32  	r399,r389,r394;
add.s32 	r400,r399,r387;
shl.b32 	r401,r400,1;
add.s32 	r402,r161,r401;
st.shared.u32 	[r402],r352;
add.s32 	r403,r377,16;
{ cvt.rn.bf16x2.f32 r353,f3024,f3023;}
xor.b32  	r404,r380,r403;
add.s32 	r405,r404,r378;
shl.b32 	r406,r405,1;
add.s32 	r407,r161,r406;
st.shared.u32 	[r407],r353;
{ cvt.rn.bf16x2.f32 r354,f3026,f3025;}
xor.b32  	r408,r389,r403;
add.s32 	r409,r408,r387;
shl.b32 	r410,r409,1;
add.s32 	r411,r161,r410;
st.shared.u32 	[r411],r354;
add.s32 	r412,r377,24;
{ cvt.rn.bf16x2.f32 r355,f3028,f3027;}
xor.b32  	r413,r380,r412;
add.s32 	r414,r413,r378;
shl.b32 	r415,r414,1;
add.s32 	r416,r161,r415;
st.shared.u32 	[r416],r355;
{ cvt.rn.bf16x2.f32 r356,f3030,f3029;}
xor.b32  	r417,r389,r412;
add.s32 	r418,r417,r387;
shl.b32 	r419,r418,1;
add.s32 	r420,r161,r419;
st.shared.u32 	[r420],r356;
add.s32 	r421,r377,32;
{ cvt.rn.bf16x2.f32 r357,f3032,f3031;}
xor.b32  	r422,r380,r421;
add.s32 	r423,r422,r378;
shl.b32 	r424,r423,1;
add.s32 	r425,r161,r424;
st.shared.u32 	[r425],r357;
{ cvt.rn.bf16x2.f32 r358,f3034,f3033;}
xor.b32  	r426,r389,r421;
add.s32 	r427,r426,r387;
shl.b32 	r428,r427,1;
add.s32 	r429,r161,r428;
st.shared.u32 	[r429],r358;
add.s32 	r430,r377,40;
{ cvt.rn.bf16x2.f32 r359,f3036,f3035;}
xor.b32  	r431,r380,r430;
add.s32 	r432,r431,r378;
shl.b32 	r433,r432,1;
add.s32 	r434,r161,r433;
st.shared.u32 	[r434],r359;
{ cvt.rn.bf16x2.f32 r360,f3038,f3037;}
xor.b32  	r435,r389,r430;
add.s32 	r436,r435,r387;
shl.b32 	r437,r436,1;
add.s32 	r438,r161,r437;
st.shared.u32 	[r438],r360;
add.s32 	r439,r377,48;
{ cvt.rn.bf16x2.f32 r361,f3040,f3039;}
xor.b32  	r440,r380,r439;
add.s32 	r441,r440,r378;
shl.b32 	r442,r441,1;
add.s32 	r443,r161,r442;
st.shared.u32 	[r443],r361;
{ cvt.rn.bf16x2.f32 r362,f3042,f3041;}
xor.b32  	r444,r389,r439;
add.s32 	r445,r444,r387;
shl.b32 	r446,r445,1;
add.s32 	r447,r161,r446;
st.shared.u32 	[r447],r362;
add.s32 	r448,r377,56;
{ cvt.rn.bf16x2.f32 r363,f3044,f3043;}
xor.b32  	r449,r380,r448;
add.s32 	r450,r449,r378;
shl.b32 	r451,r450,1;
add.s32 	r452,r161,r451;
st.shared.u32 	[r452],r363;
{ cvt.rn.bf16x2.f32 r364,f3046,f3045;}
xor.b32  	r453,r389,r448;
add.s32 	r454,r453,r387;
shl.b32 	r455,r454,1;
add.s32 	r456,r161,r455;
st.shared.u32 	[r456],r364;
bar.sync 	0;
shr.u32 	r457,r1095,29;
add.s32 	r458,r1096,r457;
shr.s32 	r58,r458,3;
and.b32  	r459,r458,-8;
sub.s32 	r460,r1096,r459;
shl.b32 	r59,r460,3;
shl.b32 	r462,r1094,6;
and.b32  	r463,r462,64;
add.s32 	r60,r24,r463;
cvt.s64.s32 	a8,r1087;
shl.b32 	r465,r1088,6;
cvt.u64.u32 	a149,r465;
cvt.s64.s32 	a150,r59;
add.s64 	a9,a150,a149;
shr.u32 	r466,r1087,31;
add.s32 	r467,r1087,r466;
shr.s32 	r468,r467,1;
cvt.s64.s32 	a10,r468;
shl.b32 	r469,r1088,5;
cvt.s64.s32 	a151,r469;
shl.b32 	r470,r460,2;
cvt.s64.s32 	a152,r470;
add.s64 	a11,a152,a151;
and.b32  	r61,r58,7;
add.s32 	r471,r58,r463;
setp.ge.s32 	p27,r471,r1109;
@p27 bra 	$L__BB9_38;
add.s32 	r472,r60,r58;
cvt.s64.s32 	a154,r472;
mul.lo.s64 	a155,a154,a8;
shl.b32 	r473,r61,3;
xor.b32  	r474,r473,r59;
shl.b32 	r475,r58,6;
add.s32 	r476,r474,r475;
shl.b32 	r477,r476,1;
add.s32 	r479,r161,r477;
ld.shared.v4.u32 	{r480,r481,r482,r483},[r479];
mov.b32 	{%rs1,%rs2},r480;
{ cvt.f32.bf16 f1585,%rs1;}
{ cvt.f32.bf16 f1586,%rs2;}
mul.f32 	f1588,f1585,0f3DCCCCCD;
tanh.approx.f32 f1587,f1588;
mul.f32 	f1590,f1586,0f3DCCCCCD;
tanh.approx.f32 f1589,f1590;
mul.f32 	f1613,f1585,0fBFB8AA3B;
ex2.approx.f32 	f1614,f1613;
add.f32 	f1615,f1614,0f3F800000;
rcp.rn.f32 	f1616,f1615;
mul.f32 	f1617,f1587,0f41200000;
mul.f32 	f1618,f1617,f1616;
mul.f32 	f1619,f1589,0f41200000;
mul.f32 	f1591,f1619,f1618;
mov.b32 	{%rs4,%rs5},r481;
{ cvt.f32.bf16 f1592,%rs4;}
{ cvt.f32.bf16 f1593,%rs5;}
mul.f32 	f1595,f1592,0f3DCCCCCD;
tanh.approx.f32 f1594,f1595;
mul.f32 	f1597,f1593,0f3DCCCCCD;
tanh.approx.f32 f1596,f1597;
mul.f32 	f1620,f1592,0fBFB8AA3B;
ex2.approx.f32 	f1621,f1620;
add.f32 	f1622,f1621,0f3F800000;
rcp.rn.f32 	f1623,f1622;
mul.f32 	f1624,f1594,0f41200000;
mul.f32 	f1625,f1624,f1623;
mul.f32 	f1626,f1596,0f41200000;
mul.f32 	f1598,f1626,f1625;
mov.b32 	{%rs7,%rs8},r482;
{ cvt.f32.bf16 f1599,%rs7;}
{ cvt.f32.bf16 f1600,%rs8;}
mul.f32 	f1602,f1599,0f3DCCCCCD;
tanh.approx.f32 f1601,f1602;
mul.f32 	f1604,f1600,0f3DCCCCCD;
tanh.approx.f32 f1603,f1604;
mul.f32 	f1627,f1599,0fBFB8AA3B;
ex2.approx.f32 	f1628,f1627;
add.f32 	f1629,f1628,0f3F800000;
rcp.rn.f32 	f1630,f1629;
mul.f32 	f1631,f1601,0f41200000;
mul.f32 	f1632,f1631,f1630;
mul.f32 	f1633,f1603,0f41200000;
mul.f32 	f1605,f1633,f1632;
mov.b32 	{%rs10,%rs11},r483;
{ cvt.f32.bf16 f1606,%rs10;}
{ cvt.f32.bf16 f1607,%rs11;}
mul.f32 	f1609,f1606,0f3DCCCCCD;
tanh.approx.f32 f1608,f1609;
mul.f32 	f1611,f1607,0f3DCCCCCD;
tanh.approx.f32 f1610,f1611;
mul.f32 	f1634,f1606,0fBFB8AA3B;
ex2.approx.f32 	f1635,f1634;
add.f32 	f1636,f1635,0f3F800000;
rcp.rn.f32 	f1637,f1636;
mul.f32 	f1638,f1608,0f41200000;
mul.f32 	f1639,f1638,f1637;
mul.f32 	f1640,f1610,0f41200000;
mul.f32 	f1612,f1640,f1639;
add.s64 	a156,a9,a155;
mul.lo.s64 	a157,a154,a10;
add.s64 	a158,a11,a157;
shl.b64 	a159,a158,1;
add.s64 	a160,a2,a159;
{  cvt.rn.bf16.f32 %rs12,f1612;}
{  cvt.rn.bf16.f32 %rs9,f1605;}
{  cvt.rn.bf16.f32 %rs6,f1598;}
{  cvt.rn.bf16.f32 %rs3,f1591;}
st.global.v4.u16 	[a160],{%rs3,%rs6,%rs9,%rs12};
shl.b64 	a162,a156,1;
add.s64 	a163,a1,a162;
st.global.v4.u32 	[a163],{r480,r481,r482,r483};
$L__BB9_38:
add.s32 	r62,r58,16;
add.s32 	r491,r62,r463;
setp.ge.s32 	p28,r491,r1109;
@p28 bra 	$L__BB9_40;
add.s32 	r492,r60,r62;
cvt.s64.s32 	a165,r492;
mul.lo.s64 	a166,a165,a8;
shl.b32 	r493,r61,3;
xor.b32  	r494,r493,r59;
shl.b32 	r495,r62,6;
add.s32 	r496,r494,r495;
shl.b32 	r497,r496,1;
add.s32 	r499,r161,r497;
ld.shared.v4.u32 	{r500,r501,r502,r503},[r499];
mov.b32 	{%rs13,%rs14},r500;
{ cvt.f32.bf16 f1641,%rs13;}
{ cvt.f32.bf16 f1642,%rs14;}
mul.f32 	f1644,f1641,0f3DCCCCCD;
tanh.approx.f32 f1643,f1644;
mul.f32 	f1646,f1642,0f3DCCCCCD;
tanh.approx.f32 f1645,f1646;
mul.f32 	f1669,f1641,0fBFB8AA3B;
ex2.approx.f32 	f1670,f1669;
add.f32 	f1671,f1670,0f3F800000;
rcp.rn.f32 	f1672,f1671;
mul.f32 	f1673,f1643,0f41200000;
mul.f32 	f1674,f1673,f1672;
mul.f32 	f1675,f1645,0f41200000;
mul.f32 	f1647,f1675,f1674;
mov.b32 	{%rs16,%rs17},r501;
{ cvt.f32.bf16 f1648,%rs16;}
{ cvt.f32.bf16 f1649,%rs17;}
mul.f32 	f1651,f1648,0f3DCCCCCD;
tanh.approx.f32 f1650,f1651;
mul.f32 	f1653,f1649,0f3DCCCCCD;
tanh.approx.f32 f1652,f1653;
mul.f32 	f1676,f1648,0fBFB8AA3B;
ex2.approx.f32 	f1677,f1676;
add.f32 	f1678,f1677,0f3F800000;
rcp.rn.f32 	f1679,f1678;
mul.f32 	f1680,f1650,0f41200000;
mul.f32 	f1681,f1680,f1679;
mul.f32 	f1682,f1652,0f41200000;
mul.f32 	f1654,f1682,f1681;
mov.b32 	{%rs19,%rs20},r502;
{ cvt.f32.bf16 f1655,%rs19;}
{ cvt.f32.bf16 f1656,%rs20;}
mul.f32 	f1658,f1655,0f3DCCCCCD;
tanh.approx.f32 f1657,f1658;
mul.f32 	f1660,f1656,0f3DCCCCCD;
tanh.approx.f32 f1659,f1660;
mul.f32 	f1683,f1655,0fBFB8AA3B;
ex2.approx.f32 	f1684,f1683;
add.f32 	f1685,f1684,0f3F800000;
rcp.rn.f32 	f1686,f1685;
mul.f32 	f1687,f1657,0f41200000;
mul.f32 	f1688,f1687,f1686;
mul.f32 	f1689,f1659,0f41200000;
mul.f32 	f1661,f1689,f1688;
mov.b32 	{%rs22,%rs23},r503;
{ cvt.f32.bf16 f1662,%rs22;}
{ cvt.f32.bf16 f1663,%rs23;}
mul.f32 	f1665,f1662,0f3DCCCCCD;
tanh.approx.f32 f1664,f1665;
mul.f32 	f1667,f1663,0f3DCCCCCD;
tanh.approx.f32 f1666,f1667;
mul.f32 	f1690,f1662,0fBFB8AA3B;
ex2.approx.f32 	f1691,f1690;
add.f32 	f1692,f1691,0f3F800000;
rcp.rn.f32 	f1693,f1692;
mul.f32 	f1694,f1664,0f41200000;
mul.f32 	f1695,f1694,f1693;
mul.f32 	f1696,f1666,0f41200000;
mul.f32 	f1668,f1696,f1695;
add.s64 	a167,a9,a166;
mul.lo.s64 	a168,a165,a10;
add.s64 	a169,a11,a168;
shl.b64 	a170,a169,1;
add.s64 	a171,a2,a170;
{  cvt.rn.bf16.f32 %rs24,f1668;}
{  cvt.rn.bf16.f32 %rs21,f1661;}
{  cvt.rn.bf16.f32 %rs18,f1654;}
{  cvt.rn.bf16.f32 %rs15,f1647;}
st.global.v4.u16 	[a171],{%rs15,%rs18,%rs21,%rs24};
shl.b64 	a173,a167,1;
add.s64 	a174,a1,a173;
st.global.v4.u32 	[a174],{r500,r501,r502,r503};
$L__BB9_40:
add.s32 	r63,r58,32;
add.s32 	r511,r63,r463;
setp.ge.s32 	p29,r511,r1109;
@p29 bra 	$L__BB9_42;
add.s32 	r512,r60,r63;
cvt.s64.s32 	a176,r512;
mul.lo.s64 	a177,a176,a8;
shl.b32 	r513,r61,3;
xor.b32  	r514,r513,r59;
shl.b32 	r515,r63,6;
add.s32 	r516,r514,r515;
shl.b32 	r517,r516,1;
add.s32 	r519,r161,r517;
ld.shared.v4.u32 	{r520,r521,r522,r523},[r519];
mov.b32 	{%rs25,%rs26},r520;
{ cvt.f32.bf16 f1697,%rs25;}
{ cvt.f32.bf16 f1698,%rs26;}
mul.f32 	f1700,f1697,0f3DCCCCCD;
tanh.approx.f32 f1699,f1700;
mul.f32 	f1702,f1698,0f3DCCCCCD;
tanh.approx.f32 f1701,f1702;
mul.f32 	f1725,f1697,0fBFB8AA3B;
ex2.approx.f32 	f1726,f1725;
add.f32 	f1727,f1726,0f3F800000;
rcp.rn.f32 	f1728,f1727;
mul.f32 	f1729,f1699,0f41200000;
mul.f32 	f1730,f1729,f1728;
mul.f32 	f1731,f1701,0f41200000;
mul.f32 	f1703,f1731,f1730;
mov.b32 	{%rs28,%rs29},r521;
{ cvt.f32.bf16 f1704,%rs28;}
{ cvt.f32.bf16 f1705,%rs29;}
mul.f32 	f1707,f1704,0f3DCCCCCD;
tanh.approx.f32 f1706,f1707;
mul.f32 	f1709,f1705,0f3DCCCCCD;
tanh.approx.f32 f1708,f1709;
mul.f32 	f1732,f1704,0fBFB8AA3B;
ex2.approx.f32 	f1733,f1732;
add.f32 	f1734,f1733,0f3F800000;
rcp.rn.f32 	f1735,f1734;
mul.f32 	f1736,f1706,0f41200000;
mul.f32 	f1737,f1736,f1735;
mul.f32 	f1738,f1708,0f41200000;
mul.f32 	f1710,f1738,f1737;
mov.b32 	{%rs31,%rs32},r522;
{ cvt.f32.bf16 f1711,%rs31;}
{ cvt.f32.bf16 f1712,%rs32;}
mul.f32 	f1714,f1711,0f3DCCCCCD;
tanh.approx.f32 f1713,f1714;
mul.f32 	f1716,f1712,0f3DCCCCCD;
tanh.approx.f32 f1715,f1716;
mul.f32 	f1739,f1711,0fBFB8AA3B;
ex2.approx.f32 	f1740,f1739;
add.f32 	f1741,f1740,0f3F800000;
rcp.rn.f32 	f1742,f1741;
mul.f32 	f1743,f1713,0f41200000;
mul.f32 	f1744,f1743,f1742;
mul.f32 	f1745,f1715,0f41200000;
mul.f32 	f1717,f1745,f1744;
mov.b32 	{%rs34,%rs35},r523;
{ cvt.f32.bf16 f1718,%rs34;}
{ cvt.f32.bf16 f1719,%rs35;}
mul.f32 	f1721,f1718,0f3DCCCCCD;
tanh.approx.f32 f1720,f1721;
mul.f32 	f1723,f1719,0f3DCCCCCD;
tanh.approx.f32 f1722,f1723;
mul.f32 	f1746,f1718,0fBFB8AA3B;
ex2.approx.f32 	f1747,f1746;
add.f32 	f1748,f1747,0f3F800000;
rcp.rn.f32 	f1749,f1748;
mul.f32 	f1750,f1720,0f41200000;
mul.f32 	f1751,f1750,f1749;
mul.f32 	f1752,f1722,0f41200000;
mul.f32 	f1724,f1752,f1751;
add.s64 	a178,a9,a177;
mul.lo.s64 	a179,a176,a10;
add.s64 	a180,a11,a179;
shl.b64 	a181,a180,1;
add.s64 	a182,a2,a181;
{  cvt.rn.bf16.f32 %rs36,f1724;}
{  cvt.rn.bf16.f32 %rs33,f1717;}
{  cvt.rn.bf16.f32 %rs30,f1710;}
{  cvt.rn.bf16.f32 %rs27,f1703;}
st.global.v4.u16 	[a182],{%rs27,%rs30,%rs33,%rs36};
shl.b64 	a184,a178,1;
add.s64 	a185,a1,a184;
st.global.v4.u32 	[a185],{r520,r521,r522,r523};
$L__BB9_42:
add.s32 	r64,r58,48;
add.s32 	r531,r64,r463;
setp.ge.s32 	p30,r531,r1109;
@p30 bra 	$L__BB9_94;
add.s32 	r532,r60,r64;
cvt.s64.s32 	a187,r532;
mul.lo.s64 	a188,a187,a8;
shl.b32 	r533,r61,3;
xor.b32  	r534,r533,r59;
shl.b32 	r535,r64,6;
add.s32 	r536,r534,r535;
shl.b32 	r537,r536,1;
add.s32 	r539,r161,r537;
ld.shared.v4.u32 	{r540,r541,r542,r543},[r539];
mov.b32 	{%rs37,%rs38},r540;
{ cvt.f32.bf16 f1753,%rs37;}
{ cvt.f32.bf16 f1754,%rs38;}
mul.f32 	f1756,f1753,0f3DCCCCCD;
tanh.approx.f32 f1755,f1756;
mul.f32 	f1758,f1754,0f3DCCCCCD;
tanh.approx.f32 f1757,f1758;
mul.f32 	f1781,f1753,0fBFB8AA3B;
ex2.approx.f32 	f1782,f1781;
add.f32 	f1783,f1782,0f3F800000;
rcp.rn.f32 	f1784,f1783;
mul.f32 	f1785,f1755,0f41200000;
mul.f32 	f1786,f1785,f1784;
mul.f32 	f1787,f1757,0f41200000;
mul.f32 	f1759,f1787,f1786;
mov.b32 	{%rs40,%rs41},r541;
{ cvt.f32.bf16 f1760,%rs40;}
{ cvt.f32.bf16 f1761,%rs41;}
mul.f32 	f1763,f1760,0f3DCCCCCD;
tanh.approx.f32 f1762,f1763;
mul.f32 	f1765,f1761,0f3DCCCCCD;
tanh.approx.f32 f1764,f1765;
mul.f32 	f1788,f1760,0fBFB8AA3B;
ex2.approx.f32 	f1789,f1788;
add.f32 	f1790,f1789,0f3F800000;
rcp.rn.f32 	f1791,f1790;
mul.f32 	f1792,f1762,0f41200000;
mul.f32 	f1793,f1792,f1791;
mul.f32 	f1794,f1764,0f41200000;
mul.f32 	f1766,f1794,f1793;
mov.b32 	{%rs43,%rs44},r542;
{ cvt.f32.bf16 f1767,%rs43;}
{ cvt.f32.bf16 f1768,%rs44;}
mul.f32 	f1770,f1767,0f3DCCCCCD;
tanh.approx.f32 f1769,f1770;
mul.f32 	f1772,f1768,0f3DCCCCCD;
tanh.approx.f32 f1771,f1772;
mul.f32 	f1795,f1767,0fBFB8AA3B;
ex2.approx.f32 	f1796,f1795;
add.f32 	f1797,f1796,0f3F800000;
rcp.rn.f32 	f1798,f1797;
mul.f32 	f1799,f1769,0f41200000;
mul.f32 	f1800,f1799,f1798;
mul.f32 	f1801,f1771,0f41200000;
mul.f32 	f1773,f1801,f1800;
mov.b32 	{%rs46,%rs47},r543;
{ cvt.f32.bf16 f1774,%rs46;}
{ cvt.f32.bf16 f1775,%rs47;}
mul.f32 	f1777,f1774,0f3DCCCCCD;
tanh.approx.f32 f1776,f1777;
mul.f32 	f1779,f1775,0f3DCCCCCD;
tanh.approx.f32 f1778,f1779;
mul.f32 	f1802,f1774,0fBFB8AA3B;
ex2.approx.f32 	f1803,f1802;
add.f32 	f1804,f1803,0f3F800000;
rcp.rn.f32 	f1805,f1804;
mul.f32 	f1806,f1776,0f41200000;
mul.f32 	f1807,f1806,f1805;
mul.f32 	f1808,f1778,0f41200000;
mul.f32 	f1780,f1808,f1807;
add.s64 	a189,a9,a188;
mul.lo.s64 	a190,a187,a10;
add.s64 	a191,a11,a190;
shl.b64 	a192,a191,1;
add.s64 	a193,a2,a192;
{  cvt.rn.bf16.f32 %rs48,f1780;}
{  cvt.rn.bf16.f32 %rs45,f1773;}
{  cvt.rn.bf16.f32 %rs42,f1766;}
{  cvt.rn.bf16.f32 %rs39,f1759;}
st.global.v4.u16 	[a193],{%rs39,%rs42,%rs45,%rs48};
shl.b64 	a195,a189,1;
add.s64 	a196,a1,a195;
st.global.v4.u32 	[a196],{r540,r541,r542,r543};
$L__BB9_94:
ret;
}
.visible .entry _Z6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_(
.param .align 8 .b8 arg0[16],
.param .align 8 .b8 arg1[16],
.param .u64 arg2,
.param .u64 arg3,
.param .u64 arg4,
.param .u64 arg5,
.param .u64 arg6,
.param .u32 arg7,
.param .u32 arg8,
.param .u32 arg9,
.param .u32 arg10,
.param .u64 arg11,
.param .u64 arg12,
.param .u64 arg13
)
{
.reg .pred 	p<58>;
.reg .b16 	%rs<53>;
.reg .f32 	f<2535>;
.reg .b32 	r<1093>;
.reg .b64 	a<322>;
.shared .align 8 .b8 _ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars[24];
ld.param.u64 	a25,[arg2];
ld.param.u64 	a26,[arg6];
ld.param.u32 	r105,[arg8];
ld.param.u32 	r106,[arg9];
ld.param.u64 	a23,[arg1];
ld.param.u64 	a21,[arg0];
cvta.to.global.u64 	a1,a25;
mov.u32 	r1,%ctaid.x;
mov.u32 	r115,%ctaid.y;
and.b32  	r2,r115,1;
shr.u32 	r116,r115,31;
add.s32 	r117,r115,r116;
shr.s32 	r3,r117,1;
mov.u32 	r4,%tid.x;
shr.s32 	r118,r4,31;
shr.u32 	r119,r118,27;
add.s32 	r120,r4,r119;
and.b32  	r121,r120,-32;
sub.s32 	r5,r4,r121;
cvta.to.global.u64 	a27,a26;
mul.wide.s32 	a28,r3,16;
add.s64 	a29,a27,a28;
ld.global.v4.u32 	{r122,r123,r124,r125},[a29];
setp.eq.s32 	p1,r123,0;
mov.u32 	r19,0;
mov.u32 	r20,r19;
mov.u32 	r21,r19;
mov.u32 	r22,r19;
mov.u32 	r23,r19;
mov.u32 	r24,r19;
mov.u32 	r1084,r19;
@p1 bra 	$L__BB12_2;
shr.s32 	r126,r105,31;
shr.u32 	r127,r126,25;
add.s32 	r128,r105,r127;
shr.s32 	r22,r128,7;
shr.s32 	r129,r106,31;
shr.u32 	r130,r129,25;
add.s32 	r131,r106,r130;
shr.s32 	r23,r131,7;
mul.lo.s32 	r132,r23,r22;
shr.u32 	r133,r1,31;
add.s32 	r134,r1,r133;
shr.s32 	r135,r134,1;
mad.lo.s32 	r21,r132,r124,r135;
mul.lo.s32 	r19,r23,r3;
mov.u32 	r20,1;
mov.u32 	r24,r122;
mov.u32 	r1084,r123;
$L__BB12_2:
shl.b32 	r27,r2,6;
setp.le.s32 	p2,r1084,r27;
@p2 bra 	$L__BB12_94;
setp.gt.s32 	p3,r4,2;
@p3 bra 	$L__BB12_5;
shl.b32 	r137,r4,3;
mov.u32 	r138,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r136,r138,r137;
mbarrier.init.shared::cta.b64 [r136],1;
$L__BB12_5:
bar.sync 	0;
setp.ne.s32 	p4,r4,0;
@p4 bra 	$L__BB12_9;
fence.proxy.async.shared::cta;
setp.lt.s32 	p5,r23,1;
@p5 bra 	$L__BB12_9;
cvt.u64.u32 	a4,r2;
shr.u32 	r140,r1,31;
add.s32 	r141,r1,r140;
and.b32  	r142,r141,-2;
sub.s32 	r143,r1,r142;
cvt.s64.s32 	a5,r143;
min.s32 	r34,r23,3;
mov.u32 	r1085,0;
$L__BB12_8:
mad.lo.s32 	r152,r1085,r20,r19;
mad.lo.s32 	r153,r1085,r22,r21;
mul.wide.u32 	a32,r1085,-1431655765;
shr.u64 	a33,a32,33;
cvt.u32.u64 	r154,a33;
mul.lo.s32 	r155,r154,3;
sub.s32 	r156,r1085,r155;
shl.b32 	r157,r156,3;
mov.u32 	r158,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r151,r158,r157;
mov.u32 	r145,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r151],r145;
mul.wide.s32 	a34,r152,2;
or.b64  	a35,a34,a4;
mul.lo.s64 	a36,a35,9216;
add.s64 	a30,a21,a36;
mov.u32 	r159,storage;
mad.lo.s32 	r146,r156,18432,r159;
mov.u32 	r147,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r146],[a30],r147,[r151];
mul.wide.s32 	a37,r153,2;
add.s64 	a38,a37,a5;
mul.lo.s64 	a39,a38,9216;
add.s64 	a31,a23,a39;
add.s32 	r149,r146,9216;
mov.u32 	r150,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r149],[a31],r150,[r151];
add.s32 	r1085,r1085,1;
setp.lt.s32 	p6,r1085,r34;
@p6 bra 	$L__BB12_8;
$L__BB12_9:
mov.u32 	r160,storage;
shr.u32 	r161,r160,4;
and.b32  	r162,r161,16383;
mov.u32 	r163,31;
mov.u32 	r164,0;
mov.u32 	r165,-1;
shfl.sync.idx.b32 	r166|p7,r162,r164,r163,r165;
or.b32  	r38,r166,65536;
sub.s32 	r39,r1084,r27;
setp.lt.s32 	p8,r39,9;
@p8 bra 	$L__BB12_83;
bra.uni 	$L__BB12_10;
$L__BB12_83:
setp.gt.s32 	p52,r23,0;
@p52 bra 	$L__BB12_85;
bra.uni 	$L__BB12_84;
$L__BB12_85:
shr.s32 	r938,r5,31;
shr.u32 	r939,r938,30;
add.s32 	r940,r5,r939;
and.b32  	r941,r940,2147483644;
sub.s32 	r942,r5,r941;
shl.b32 	r97,r942,1;
cvt.u64.u32 	a19,r2;
shr.u32 	r943,r1,31;
add.s32 	r944,r1,r943;
and.b32  	r945,r944,-2;
sub.s32 	r946,r1,r945;
cvt.s64.s32 	a20,r946;
mov.u32 	r1092,0;
mov.f32 	f2531,0f00000000;
shl.b32 	r962,r97,2;
mov.f32 	f2532,f2531;
mov.f32 	f2533,f2531;
mov.f32 	f2534,f2531;
$L__BB12_86:
mul.wide.u32 	a287,r1092,-1431655765;
shr.u64 	a288,a287,33;
cvt.u32.u64 	r947,a288;
and.b32  	r99,r947,1;
mul.lo.s32 	r948,r947,3;
sub.s32 	r100,r1092,r948;
shl.b32 	r949,r100,3;
mov.u32 	r950,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r101,r950,r949;
$L__BB12_87:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r101],r99; selp.b32 r951,1,0,p;}
setp.eq.s32 	p53,r951,0;
@p53 bra 	$L__BB12_87;
mov.u32 	r954,0;
mad.lo.s32 	r959,r100,18432,r160;
ld.shared.f32 	f2228,[r959+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r960,r100,1152,r38;
add.s32 	r961,r960,576;
cvt.u64.u32 	a297,r961;
or.b64  	a289,a297,4611686293305294848;
cvt.u64.u32 	a298,r960;
or.b64  	a290,a298,4611686293305294848;
mov.f32 	f2204,0f00000000;
mov.f32 	f2205,f2204;
mov.f32 	f2206,f2204;
mov.f32 	f2207,f2204;
{.reg .pred p;setp.ne.u32 p,r954,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2204,f2205,f2206,f2207},a289,a290,p,1,1;}
add.s32 	r963,r959,r962;
add.s32 	r964,r960,578;
cvt.u64.u32 	a299,r964;
or.b64  	a291,a299,4611686293305294848;
add.s32 	r965,r960,2;
cvt.u64.u32 	a300,r965;
or.b64  	a292,a300,4611686293305294848;
mov.u32 	r957,1;
{.reg .pred p;setp.ne.u32 p,r957,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2204,f2205,f2206,f2207},a291,a292,p,1,1;}
add.s32 	r966,r960,580;
cvt.u64.u32 	a301,r966;
or.b64  	a293,a301,4611686293305294848;
add.s32 	r967,r960,4;
cvt.u64.u32 	a302,r967;
or.b64  	a294,a302,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r957,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2204,f2205,f2206,f2207},a293,a294,p,1,1;}
add.s32 	r968,r960,582;
cvt.u64.u32 	a303,r968;
or.b64  	a295,a303,4611686293305294848;
add.s32 	r969,r960,6;
cvt.u64.u32 	a304,r969;
or.b64  	a296,a304,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r957,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2204,f2205,f2206,f2207},a295,a296,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2229,f2230},[r963+8192];
mul.f32 	f2233,f2228,f2229;
fma.rn.f32 	f2531,f2204,f2233,f2531;
mul.f32 	f2234,f2228,f2230;
fma.rn.f32 	f2532,f2205,f2234,f2532;
fma.rn.f32 	f2533,f2206,f2233,f2533;
fma.rn.f32 	f2534,f2207,f2234,f2534;
bar.sync 	0;
@p4 bra 	$L__BB12_91;
add.s32 	r102,r1092,3;
setp.ge.s32 	p55,r102,r23;
@p55 bra 	$L__BB12_91;
mul.wide.u32 	a307,r102,-1431655765;
shr.u64 	a308,a307,33;
cvt.u32.u64 	r978,a308;
mul.lo.s32 	r979,r978,3;
sub.s32 	r980,r102,r979;
mad.lo.s32 	r981,r102,r20,r19;
mad.lo.s32 	r982,r102,r22,r21;
shl.b32 	r983,r980,3;
add.s32 	r977,r950,r983;
mov.u32 	r971,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r977],r971;
mul.wide.s32 	a309,r981,2;
or.b64  	a310,a309,a19;
mul.lo.s64 	a311,a310,9216;
add.s64 	a305,a21,a311;
mad.lo.s32 	r972,r980,18432,r160;
mov.u32 	r973,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r972],[a305],r973,[r977];
mul.wide.s32 	a312,r982,2;
add.s64 	a313,a312,a20;
mul.lo.s64 	a314,a313,9216;
add.s64 	a306,a23,a314;
add.s32 	r975,r972,9216;
mov.u32 	r976,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r975],[a306],r976,[r977];
$L__BB12_91:
add.s32 	r1092,r1092,1;
setp.lt.s32 	p56,r1092,r23;
@p56 bra 	$L__BB12_86;
bra.uni 	$L__BB12_92;
$L__BB12_10:
setp.lt.s32 	p9,r39,17;
@p9 bra 	$L__BB12_72;
bra.uni 	$L__BB12_11;
$L__BB12_72:
setp.gt.s32 	p46,r23,0;
@p46 bra 	$L__BB12_74;
bra.uni 	$L__BB12_73;
$L__BB12_74:
shr.s32 	r801,r5,31;
shr.u32 	r802,r801,30;
add.s32 	r803,r5,r802;
and.b32  	r804,r803,2147483644;
sub.s32 	r805,r5,r804;
shl.b32 	r89,r805,1;
cvt.u64.u32 	a17,r2;
shr.u32 	r806,r1,31;
add.s32 	r807,r1,r806;
and.b32  	r808,r807,-2;
sub.s32 	r809,r1,r808;
cvt.s64.s32 	a18,r809;
mov.u32 	r1091,0;
mov.f32 	f2519,0f00000000;
shl.b32 	r825,r89,2;
mov.f32 	f2520,f2519;
mov.f32 	f2521,f2519;
mov.f32 	f2522,f2519;
mov.f32 	f2523,f2519;
mov.f32 	f2524,f2519;
mov.f32 	f2525,f2519;
mov.f32 	f2526,f2519;
$L__BB12_75:
mul.wide.u32 	a252,r1091,-1431655765;
shr.u64 	a253,a252,33;
cvt.u32.u64 	r810,a253;
and.b32  	r91,r810,1;
mul.lo.s32 	r811,r810,3;
sub.s32 	r92,r1091,r811;
shl.b32 	r812,r92,3;
mov.u32 	r813,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r93,r813,r812;
$L__BB12_76:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r93],r91; selp.b32 r814,1,0,p;}
setp.eq.s32 	p47,r814,0;
@p47 bra 	$L__BB12_76;
mov.u32 	r817,0;
mad.lo.s32 	r822,r92,18432,r160;
ld.shared.f32 	f2167,[r822+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r823,r92,1152,r38;
add.s32 	r824,r823,576;
cvt.u64.u32 	a262,r824;
or.b64  	a254,a262,4611686293305294848;
cvt.u64.u32 	a263,r823;
or.b64  	a255,a263,4611686293305294848;
mov.f32 	f2119,0f00000000;
mov.f32 	f2120,f2119;
mov.f32 	f2121,f2119;
mov.f32 	f2122,f2119;
mov.f32 	f2123,f2119;
mov.f32 	f2124,f2119;
mov.f32 	f2125,f2119;
mov.f32 	f2126,f2119;
{.reg .pred p;setp.ne.u32 p,r817,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2119,f2120,f2121,f2122,f2123,f2124,f2125,f2126},a254,a255,p,1,1;}
add.s32 	r826,r822,r825;
add.s32 	r827,r823,578;
cvt.u64.u32 	a264,r827;
or.b64  	a256,a264,4611686293305294848;
add.s32 	r828,r823,2;
cvt.u64.u32 	a265,r828;
or.b64  	a257,a265,4611686293305294848;
mov.u32 	r820,1;
{.reg .pred p;setp.ne.u32 p,r820,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2119,f2120,f2121,f2122,f2123,f2124,f2125,f2126},a256,a257,p,1,1;}
add.s32 	r829,r823,580;
cvt.u64.u32 	a266,r829;
or.b64  	a258,a266,4611686293305294848;
add.s32 	r830,r823,4;
cvt.u64.u32 	a267,r830;
or.b64  	a259,a267,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r820,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2119,f2120,f2121,f2122,f2123,f2124,f2125,f2126},a258,a259,p,1,1;}
add.s32 	r831,r823,582;
cvt.u64.u32 	a268,r831;
or.b64  	a260,a268,4611686293305294848;
add.s32 	r832,r823,6;
cvt.u64.u32 	a269,r832;
or.b64  	a261,a269,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r820,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2119,f2120,f2121,f2122,f2123,f2124,f2125,f2126},a260,a261,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2168,f2169},[r826+8192];
mul.f32 	f2172,f2167,f2168;
fma.rn.f32 	f2519,f2119,f2172,f2519;
mul.f32 	f2173,f2167,f2169;
fma.rn.f32 	f2520,f2120,f2173,f2520;
fma.rn.f32 	f2521,f2121,f2172,f2521;
fma.rn.f32 	f2522,f2122,f2173,f2522;
ld.shared.v2.f32 	{f2174,f2175},[r826+8224];
mul.f32 	f2178,f2167,f2174;
fma.rn.f32 	f2523,f2123,f2178,f2523;
mul.f32 	f2179,f2167,f2175;
fma.rn.f32 	f2524,f2124,f2179,f2524;
fma.rn.f32 	f2525,f2125,f2178,f2525;
fma.rn.f32 	f2526,f2126,f2179,f2526;
bar.sync 	0;
@p4 bra 	$L__BB12_80;
add.s32 	r94,r1091,3;
setp.ge.s32 	p49,r94,r23;
@p49 bra 	$L__BB12_80;
mul.wide.u32 	a272,r94,-1431655765;
shr.u64 	a273,a272,33;
cvt.u32.u64 	r841,a273;
mul.lo.s32 	r842,r841,3;
sub.s32 	r843,r94,r842;
mad.lo.s32 	r844,r94,r20,r19;
mad.lo.s32 	r845,r94,r22,r21;
shl.b32 	r846,r843,3;
add.s32 	r840,r813,r846;
mov.u32 	r834,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r840],r834;
mul.wide.s32 	a274,r844,2;
or.b64  	a275,a274,a17;
mul.lo.s64 	a276,a275,9216;
add.s64 	a270,a21,a276;
mad.lo.s32 	r835,r843,18432,r160;
mov.u32 	r836,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r835],[a270],r836,[r840];
mul.wide.s32 	a277,r845,2;
add.s64 	a278,a277,a18;
mul.lo.s64 	a279,a278,9216;
add.s64 	a271,a23,a279;
add.s32 	r838,r835,9216;
mov.u32 	r839,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r838],[a271],r839,[r840];
$L__BB12_80:
add.s32 	r1091,r1091,1;
setp.lt.s32 	p50,r1091,r23;
@p50 bra 	$L__BB12_75;
bra.uni 	$L__BB12_81;
$L__BB12_11:
setp.lt.s32 	p10,r39,33;
@p10 bra 	$L__BB12_59;
bra.uni 	$L__BB12_12;
$L__BB12_59:
setp.gt.s32 	p39,r23,0;
@p39 bra 	$L__BB12_61;
bra.uni 	$L__BB12_60;
$L__BB12_61:
shr.s32 	r679,r5,31;
shr.u32 	r680,r679,30;
add.s32 	r681,r5,r680;
and.b32  	r682,r681,2147483644;
sub.s32 	r683,r5,r682;
shl.b32 	r78,r683,1;
cvt.u64.u32 	a13,r2;
shr.u32 	r684,r1,31;
add.s32 	r685,r1,r684;
and.b32  	r686,r685,-2;
sub.s32 	r687,r1,r686;
cvt.s64.s32 	a14,r687;
mov.u32 	r1090,0;
mov.f32 	f2495,0f00000000;
shl.b32 	r703,r78,2;
mov.f32 	f2496,f2495;
mov.f32 	f2497,f2495;
mov.f32 	f2498,f2495;
mov.f32 	f2499,f2495;
mov.f32 	f2500,f2495;
mov.f32 	f2501,f2495;
mov.f32 	f2502,f2495;
mov.f32 	f2503,f2495;
mov.f32 	f2504,f2495;
mov.f32 	f2505,f2495;
mov.f32 	f2506,f2495;
mov.f32 	f2507,f2495;
mov.f32 	f2508,f2495;
mov.f32 	f2509,f2495;
mov.f32 	f2510,f2495;
$L__BB12_62:
mul.wide.u32 	a212,r1090,-1431655765;
shr.u64 	a213,a212,33;
cvt.u32.u64 	r688,a213;
and.b32  	r80,r688,1;
mul.lo.s32 	r689,r688,3;
sub.s32 	r81,r1090,r689;
shl.b32 	r690,r81,3;
mov.u32 	r691,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r82,r691,r690;
$L__BB12_63:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r82],r80; selp.b32 r692,1,0,p;}
setp.eq.s32 	p40,r692,0;
@p40 bra 	$L__BB12_63;
mov.u32 	r695,0;
mad.lo.s32 	r700,r81,18432,r160;
ld.shared.f32 	f2046,[r700+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r701,r81,1152,r38;
add.s32 	r702,r701,576;
cvt.u64.u32 	a222,r702;
or.b64  	a214,a222,4611686293305294848;
cvt.u64.u32 	a223,r701;
or.b64  	a215,a223,4611686293305294848;
mov.f32 	f1950,0f00000000;
mov.f32 	f1951,f1950;
mov.f32 	f1952,f1950;
mov.f32 	f1953,f1950;
mov.f32 	f1954,f1950;
mov.f32 	f1955,f1950;
mov.f32 	f1956,f1950;
mov.f32 	f1957,f1950;
mov.f32 	f1958,f1950;
mov.f32 	f1959,f1950;
mov.f32 	f1960,f1950;
mov.f32 	f1961,f1950;
mov.f32 	f1962,f1950;
mov.f32 	f1963,f1950;
mov.f32 	f1964,f1950;
mov.f32 	f1965,f1950;
{.reg .pred p;setp.ne.u32 p,r695,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f1950,f1951,f1952,f1953,f1954,f1955,f1956,f1957,f1958,f1959,f1960,f1961,f1962,f1963,f1964,f1965},a214,a215,p,1,1;}
add.s32 	r704,r700,r703;
add.s32 	r705,r701,578;
cvt.u64.u32 	a224,r705;
or.b64  	a216,a224,4611686293305294848;
add.s32 	r706,r701,2;
cvt.u64.u32 	a225,r706;
or.b64  	a217,a225,4611686293305294848;
mov.u32 	r698,1;
{.reg .pred p;setp.ne.u32 p,r698,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f1950,f1951,f1952,f1953,f1954,f1955,f1956,f1957,f1958,f1959,f1960,f1961,f1962,f1963,f1964,f1965},a216,a217,p,1,1;}
add.s32 	r707,r701,580;
cvt.u64.u32 	a226,r707;
or.b64  	a218,a226,4611686293305294848;
add.s32 	r708,r701,4;
cvt.u64.u32 	a227,r708;
or.b64  	a219,a227,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r698,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f1950,f1951,f1952,f1953,f1954,f1955,f1956,f1957,f1958,f1959,f1960,f1961,f1962,f1963,f1964,f1965},a218,a219,p,1,1;}
add.s32 	r709,r701,582;
cvt.u64.u32 	a228,r709;
or.b64  	a220,a228,4611686293305294848;
add.s32 	r710,r701,6;
cvt.u64.u32 	a229,r710;
or.b64  	a221,a229,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r698,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f1950,f1951,f1952,f1953,f1954,f1955,f1956,f1957,f1958,f1959,f1960,f1961,f1962,f1963,f1964,f1965},a220,a221,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2047,f2048},[r704+8192];
mul.f32 	f2051,f2046,f2047;
fma.rn.f32 	f2510,f1950,f2051,f2510;
mul.f32 	f2052,f2046,f2048;
fma.rn.f32 	f2509,f1951,f2052,f2509;
fma.rn.f32 	f2508,f1952,f2051,f2508;
fma.rn.f32 	f2507,f1953,f2052,f2507;
ld.shared.v2.f32 	{f2053,f2054},[r704+8224];
mul.f32 	f2057,f2046,f2053;
fma.rn.f32 	f2506,f1954,f2057,f2506;
mul.f32 	f2058,f2046,f2054;
fma.rn.f32 	f2505,f1955,f2058,f2505;
fma.rn.f32 	f2504,f1956,f2057,f2504;
fma.rn.f32 	f2503,f1957,f2058,f2503;
ld.shared.v2.f32 	{f2059,f2060},[r704+8256];
mul.f32 	f2063,f2046,f2059;
fma.rn.f32 	f2502,f1958,f2063,f2502;
mul.f32 	f2064,f2046,f2060;
fma.rn.f32 	f2501,f1959,f2064,f2501;
fma.rn.f32 	f2500,f1960,f2063,f2500;
fma.rn.f32 	f2499,f1961,f2064,f2499;
ld.shared.v2.f32 	{f2065,f2066},[r704+8288];
mul.f32 	f2069,f2046,f2065;
fma.rn.f32 	f2498,f1962,f2069,f2498;
mul.f32 	f2070,f2046,f2066;
fma.rn.f32 	f2497,f1963,f2070,f2497;
fma.rn.f32 	f2496,f1964,f2069,f2496;
fma.rn.f32 	f2495,f1965,f2070,f2495;
bar.sync 	0;
@p4 bra 	$L__BB12_67;
add.s32 	r83,r1090,3;
setp.ge.s32 	p42,r83,r23;
@p42 bra 	$L__BB12_67;
mul.wide.u32 	a232,r83,-1431655765;
shr.u64 	a233,a232,33;
cvt.u32.u64 	r719,a233;
mul.lo.s32 	r720,r719,3;
sub.s32 	r721,r83,r720;
mad.lo.s32 	r722,r83,r20,r19;
mad.lo.s32 	r723,r83,r22,r21;
shl.b32 	r724,r721,3;
add.s32 	r718,r691,r724;
mov.u32 	r712,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r718],r712;
mul.wide.s32 	a234,r722,2;
or.b64  	a235,a234,a13;
mul.lo.s64 	a236,a235,9216;
add.s64 	a230,a21,a236;
mad.lo.s32 	r713,r721,18432,r160;
mov.u32 	r714,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r713],[a230],r714,[r718];
mul.wide.s32 	a237,r723,2;
add.s64 	a238,a237,a14;
mul.lo.s64 	a239,a238,9216;
add.s64 	a231,a23,a239;
add.s32 	r716,r713,9216;
mov.u32 	r717,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r716],[a231],r717,[r718];
$L__BB12_67:
add.s32 	r1090,r1090,1;
setp.lt.s32 	p43,r1090,r23;
@p43 bra 	$L__BB12_62;
bra.uni 	$L__BB12_68;
$L__BB12_84:
mov.f32 	f2531,0f00000000;
mov.f32 	f2532,f2531;
mov.f32 	f2533,f2531;
mov.f32 	f2534,f2531;
$L__BB12_92:
shr.s32 	r986,r5,31;
shr.u32 	r987,r986,30;
add.s32 	r988,r5,r987;
and.b32  	r989,r988,-4;
sub.s32 	r990,r5,r989;
shl.b32 	r991,r990,7;
shr.s32 	r995,r120,5;
shl.b32 	r996,r995,4;
shr.s32 	r997,r988,2;
add.s32 	r998,r996,r997;
{  cvt.rn.bf16.f32 %rs49,f2531;}
shl.b32 	r999,r990,4;
and.b32  	r1000,r999,48;
xor.b32  	r1001,r1000,r998;
add.s32 	r1002,r1001,r991;
shl.b32 	r1003,r1002,1;
add.s32 	r1005,r160,r1003;
st.shared.u16 	[r1005],%rs49;
{  cvt.rn.bf16.f32 %rs50,f2532;}
or.b32  	r1006,r991,64;
or.b32  	r1007,r999,8;
and.b32  	r1008,r1007,56;
xor.b32  	r1009,r1008,r998;
add.s32 	r1010,r1009,r1006;
shl.b32 	r1011,r1010,1;
add.s32 	r1012,r160,r1011;
st.shared.u16 	[r1012],%rs50;
add.s32 	r1013,r998,8;
{  cvt.rn.bf16.f32 %rs51,f2533;}
xor.b32  	r1014,r1000,r1013;
add.s32 	r1015,r1014,r991;
shl.b32 	r1016,r1015,1;
add.s32 	r1017,r160,r1016;
st.shared.u16 	[r1017],%rs51;
{  cvt.rn.bf16.f32 %rs52,f2534;}
xor.b32  	r1018,r1008,r1013;
add.s32 	r1019,r1018,r1006;
shl.b32 	r1020,r1019,1;
add.s32 	r1021,r160,r1020;
st.shared.u16 	[r1021],%rs52;
bar.sync 	0;
shr.u32 	r1022,r118,29;
add.s32 	r1023,r4,r1022;
shr.s32 	r104,r1023,3;
setp.ge.s32 	p57,r104,r39;
@p57 bra 	$L__BB12_94;
and.b32  	r1027,r1023,-8;
sub.s32 	r1028,r4,r1027;
shl.b32 	r1029,r1028,3;
add.s32 	r1030,r27,r104;
add.s32 	r1031,r1030,r24;
mul.wide.s32 	a315,r1031,r105;
shl.b32 	r1032,r1,6;
cvt.s64.s32 	a316,r1032;
cvt.s64.s32 	a317,r1029;
add.s64 	a318,a317,a316;
add.s64 	a319,a318,a315;
and.b32  	r1033,r104,7;
xor.b32  	r1034,r1033,r1028;
shl.b32 	r1035,r1034,3;
shl.b32 	r1036,r104,6;
add.s32 	r1037,r1035,r1036;
shl.b32 	r1038,r1037,1;
add.s32 	r1040,r160,r1038;
shl.b64 	a320,a319,1;
add.s64 	a321,a1,a320;
ld.shared.v4.u32 	{r1041,r1042,r1043,r1044},[r1040];
st.global.v4.u32 	[a321],{r1041,r1042,r1043,r1044};
bra.uni 	$L__BB12_94;
$L__BB12_12:
setp.lt.s32 	p11,r39,49;
@p11 bra 	$L__BB12_44;
bra.uni 	$L__BB12_13;
$L__BB12_44:
setp.gt.s32 	p31,r23,0;
@p31 bra 	$L__BB12_46;
bra.uni 	$L__BB12_45;
$L__BB12_46:
shr.s32 	r543,r5,31;
shr.u32 	r544,r543,30;
add.s32 	r545,r5,r544;
and.b32  	r546,r545,2147483644;
sub.s32 	r547,r5,r546;
shl.b32 	r65,r547,1;
cvt.u64.u32 	a9,r2;
shr.u32 	r548,r1,31;
add.s32 	r549,r1,r548;
and.b32  	r550,r549,-2;
sub.s32 	r551,r1,r550;
cvt.s64.s32 	a10,r551;
mov.u32 	r1089,0;
mov.f32 	f2455,0f00000000;
shl.b32 	r567,r65,2;
mov.f32 	f2456,f2455;
mov.f32 	f2457,f2455;
mov.f32 	f2458,f2455;
mov.f32 	f2459,f2455;
mov.f32 	f2460,f2455;
mov.f32 	f2461,f2455;
mov.f32 	f2462,f2455;
mov.f32 	f2463,f2455;
mov.f32 	f2464,f2455;
mov.f32 	f2465,f2455;
mov.f32 	f2466,f2455;
mov.f32 	f2467,f2455;
mov.f32 	f2468,f2455;
mov.f32 	f2469,f2455;
mov.f32 	f2470,f2455;
mov.f32 	f2471,f2455;
mov.f32 	f2472,f2455;
mov.f32 	f2473,f2455;
mov.f32 	f2474,f2455;
mov.f32 	f2475,f2455;
mov.f32 	f2476,f2455;
mov.f32 	f2477,f2455;
mov.f32 	f2478,f2455;
$L__BB12_47:
mul.wide.u32 	a167,r1089,-1431655765;
shr.u64 	a168,a167,33;
cvt.u32.u64 	r552,a168;
and.b32  	r67,r552,1;
mul.lo.s32 	r553,r552,3;
sub.s32 	r68,r1089,r553;
shl.b32 	r554,r68,3;
mov.u32 	r555,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r69,r555,r554;
$L__BB12_48:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r69],r67; selp.b32 r556,1,0,p;}
setp.eq.s32 	p32,r556,0;
@p32 bra 	$L__BB12_48;
mov.u32 	r559,0;
mad.lo.s32 	r564,r68,18432,r160;
ld.shared.f32 	f1825,[r564+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r565,r68,1152,r38;
add.s32 	r566,r565,576;
cvt.u64.u32 	a177,r566;
or.b64  	a169,a177,4611686293305294848;
cvt.u64.u32 	a178,r565;
or.b64  	a170,a178,4611686293305294848;
mov.f32 	f1681,0f00000000;
mov.f32 	f1682,f1681;
mov.f32 	f1683,f1681;
mov.f32 	f1684,f1681;
mov.f32 	f1685,f1681;
mov.f32 	f1686,f1681;
mov.f32 	f1687,f1681;
mov.f32 	f1688,f1681;
mov.f32 	f1689,f1681;
mov.f32 	f1690,f1681;
mov.f32 	f1691,f1681;
mov.f32 	f1692,f1681;
mov.f32 	f1693,f1681;
mov.f32 	f1694,f1681;
mov.f32 	f1695,f1681;
mov.f32 	f1696,f1681;
mov.f32 	f1697,f1681;
mov.f32 	f1698,f1681;
mov.f32 	f1699,f1681;
mov.f32 	f1700,f1681;
mov.f32 	f1701,f1681;
mov.f32 	f1702,f1681;
mov.f32 	f1703,f1681;
mov.f32 	f1704,f1681;
{.reg .pred p;setp.ne.u32 p,r559,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1681,f1682,f1683,f1684,f1685,f1686,f1687,f1688,f1689,f1690,f1691,f1692,f1693,f1694,f1695,f1696,f1697,f1698,f1699,f1700,f1701,f1702,f1703,f1704},a169,a170,p,1,1;}
add.s32 	r568,r564,r567;
add.s32 	r569,r565,578;
cvt.u64.u32 	a179,r569;
or.b64  	a171,a179,4611686293305294848;
add.s32 	r570,r565,2;
cvt.u64.u32 	a180,r570;
or.b64  	a172,a180,4611686293305294848;
mov.u32 	r562,1;
{.reg .pred p;setp.ne.u32 p,r562,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1681,f1682,f1683,f1684,f1685,f1686,f1687,f1688,f1689,f1690,f1691,f1692,f1693,f1694,f1695,f1696,f1697,f1698,f1699,f1700,f1701,f1702,f1703,f1704},a171,a172,p,1,1;}
add.s32 	r571,r565,580;
cvt.u64.u32 	a181,r571;
or.b64  	a173,a181,4611686293305294848;
add.s32 	r572,r565,4;
cvt.u64.u32 	a182,r572;
or.b64  	a174,a182,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r562,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1681,f1682,f1683,f1684,f1685,f1686,f1687,f1688,f1689,f1690,f1691,f1692,f1693,f1694,f1695,f1696,f1697,f1698,f1699,f1700,f1701,f1702,f1703,f1704},a173,a174,p,1,1;}
add.s32 	r573,r565,582;
cvt.u64.u32 	a183,r573;
or.b64  	a175,a183,4611686293305294848;
add.s32 	r574,r565,6;
cvt.u64.u32 	a184,r574;
or.b64  	a176,a184,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r562,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1681,f1682,f1683,f1684,f1685,f1686,f1687,f1688,f1689,f1690,f1691,f1692,f1693,f1694,f1695,f1696,f1697,f1698,f1699,f1700,f1701,f1702,f1703,f1704},a175,a176,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f1826,f1827},[r568+8192];
mul.f32 	f1830,f1825,f1826;
fma.rn.f32 	f2478,f1681,f1830,f2478;
mul.f32 	f1831,f1825,f1827;
fma.rn.f32 	f2477,f1682,f1831,f2477;
fma.rn.f32 	f2476,f1683,f1830,f2476;
fma.rn.f32 	f2475,f1684,f1831,f2475;
ld.shared.v2.f32 	{f1832,f1833},[r568+8224];
mul.f32 	f1836,f1825,f1832;
fma.rn.f32 	f2474,f1685,f1836,f2474;
mul.f32 	f1837,f1825,f1833;
fma.rn.f32 	f2473,f1686,f1837,f2473;
fma.rn.f32 	f2472,f1687,f1836,f2472;
fma.rn.f32 	f2471,f1688,f1837,f2471;
ld.shared.v2.f32 	{f1838,f1839},[r568+8256];
mul.f32 	f1842,f1825,f1838;
fma.rn.f32 	f2470,f1689,f1842,f2470;
mul.f32 	f1843,f1825,f1839;
fma.rn.f32 	f2469,f1690,f1843,f2469;
fma.rn.f32 	f2468,f1691,f1842,f2468;
fma.rn.f32 	f2467,f1692,f1843,f2467;
ld.shared.v2.f32 	{f1844,f1845},[r568+8288];
mul.f32 	f1848,f1825,f1844;
fma.rn.f32 	f2466,f1693,f1848,f2466;
mul.f32 	f1849,f1825,f1845;
fma.rn.f32 	f2465,f1694,f1849,f2465;
fma.rn.f32 	f2464,f1695,f1848,f2464;
fma.rn.f32 	f2463,f1696,f1849,f2463;
ld.shared.v2.f32 	{f1850,f1851},[r568+8320];
mul.f32 	f1854,f1825,f1850;
fma.rn.f32 	f2462,f1697,f1854,f2462;
mul.f32 	f1855,f1825,f1851;
fma.rn.f32 	f2461,f1698,f1855,f2461;
fma.rn.f32 	f2460,f1699,f1854,f2460;
fma.rn.f32 	f2459,f1700,f1855,f2459;
ld.shared.v2.f32 	{f1856,f1857},[r568+8352];
mul.f32 	f1860,f1825,f1856;
fma.rn.f32 	f2458,f1701,f1860,f2458;
mul.f32 	f1861,f1825,f1857;
fma.rn.f32 	f2457,f1702,f1861,f2457;
fma.rn.f32 	f2456,f1703,f1860,f2456;
fma.rn.f32 	f2455,f1704,f1861,f2455;
bar.sync 	0;
@p4 bra 	$L__BB12_52;
add.s32 	r70,r1089,3;
setp.ge.s32 	p34,r70,r23;
@p34 bra 	$L__BB12_52;
mul.wide.u32 	a187,r70,-1431655765;
shr.u64 	a188,a187,33;
cvt.u32.u64 	r583,a188;
mul.lo.s32 	r584,r583,3;
sub.s32 	r585,r70,r584;
mad.lo.s32 	r586,r70,r20,r19;
mad.lo.s32 	r587,r70,r22,r21;
shl.b32 	r588,r585,3;
add.s32 	r582,r555,r588;
mov.u32 	r576,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r582],r576;
mul.wide.s32 	a189,r586,2;
or.b64  	a190,a189,a9;
mul.lo.s64 	a191,a190,9216;
add.s64 	a185,a21,a191;
mad.lo.s32 	r577,r585,18432,r160;
mov.u32 	r578,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r577],[a185],r578,[r582];
mul.wide.s32 	a192,r587,2;
add.s64 	a193,a192,a10;
mul.lo.s64 	a194,a193,9216;
add.s64 	a186,a23,a194;
add.s32 	r580,r577,9216;
mov.u32 	r581,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r580],[a186],r581,[r582];
$L__BB12_52:
add.s32 	r1089,r1089,1;
setp.lt.s32 	p35,r1089,r23;
@p35 bra 	$L__BB12_47;
bra.uni 	$L__BB12_53;
$L__BB12_73:
mov.f32 	f2519,0f00000000;
mov.f32 	f2520,f2519;
mov.f32 	f2521,f2519;
mov.f32 	f2522,f2519;
mov.f32 	f2523,f2519;
mov.f32 	f2524,f2519;
mov.f32 	f2525,f2519;
mov.f32 	f2526,f2519;
$L__BB12_81:
shr.s32 	r849,r5,31;
shr.u32 	r850,r849,30;
add.s32 	r851,r5,r850;
and.b32  	r852,r851,-4;
sub.s32 	r853,r5,r852;
shl.b32 	r854,r853,1;
add.s32 	r855,r854,8;
shl.b32 	r856,r853,7;
add.s32 	r857,r854,9;
shr.s32 	r861,r120,5;
shl.b32 	r862,r861,4;
shr.s32 	r863,r851,2;
add.s32 	r864,r862,r863;
{  cvt.rn.bf16.f32 %rs41,f2519;}
shl.b32 	r865,r853,4;
and.b32  	r866,r865,48;
xor.b32  	r867,r866,r864;
add.s32 	r868,r867,r856;
shl.b32 	r869,r868,1;
add.s32 	r871,r160,r869;
st.shared.u16 	[r871],%rs41;
{  cvt.rn.bf16.f32 %rs42,f2520;}
or.b32  	r872,r856,64;
or.b32  	r873,r865,8;
and.b32  	r874,r873,56;
xor.b32  	r875,r874,r864;
add.s32 	r876,r875,r872;
shl.b32 	r877,r876,1;
add.s32 	r878,r160,r877;
st.shared.u16 	[r878],%rs42;
add.s32 	r879,r864,8;
{  cvt.rn.bf16.f32 %rs43,f2521;}
xor.b32  	r880,r866,r879;
add.s32 	r881,r880,r856;
shl.b32 	r882,r881,1;
add.s32 	r883,r160,r882;
st.shared.u16 	[r883],%rs43;
{  cvt.rn.bf16.f32 %rs44,f2522;}
xor.b32  	r884,r874,r879;
add.s32 	r885,r884,r872;
shl.b32 	r886,r885,1;
add.s32 	r887,r160,r886;
st.shared.u16 	[r887],%rs44;
{  cvt.rn.bf16.f32 %rs45,f2523;}
shl.b32 	r888,r855,6;
shl.b32 	r889,r855,3;
and.b32  	r890,r889,48;
xor.b32  	r891,r890,r864;
add.s32 	r892,r891,r888;
shl.b32 	r893,r892,1;
add.s32 	r894,r160,r893;
st.shared.u16 	[r894],%rs45;
{  cvt.rn.bf16.f32 %rs46,f2524;}
shl.b32 	r895,r857,6;
shl.b32 	r896,r857,3;
and.b32  	r897,r896,56;
xor.b32  	r898,r897,r864;
add.s32 	r899,r898,r895;
shl.b32 	r900,r899,1;
add.s32 	r901,r160,r900;
st.shared.u16 	[r901],%rs46;
{  cvt.rn.bf16.f32 %rs47,f2525;}
xor.b32  	r902,r890,r879;
add.s32 	r903,r902,r888;
shl.b32 	r904,r903,1;
add.s32 	r905,r160,r904;
st.shared.u16 	[r905],%rs47;
{  cvt.rn.bf16.f32 %rs48,f2526;}
xor.b32  	r906,r897,r879;
add.s32 	r907,r906,r895;
shl.b32 	r908,r907,1;
add.s32 	r909,r160,r908;
st.shared.u16 	[r909],%rs48;
bar.sync 	0;
shr.u32 	r910,r118,29;
add.s32 	r911,r4,r910;
shr.s32 	r96,r911,3;
setp.ge.s32 	p51,r96,r39;
@p51 bra 	$L__BB12_94;
and.b32  	r915,r911,-8;
sub.s32 	r916,r4,r915;
shl.b32 	r917,r916,3;
add.s32 	r918,r27,r96;
add.s32 	r919,r918,r24;
mul.wide.s32 	a280,r919,r105;
shl.b32 	r920,r1,6;
cvt.s64.s32 	a281,r920;
cvt.s64.s32 	a282,r917;
add.s64 	a283,a282,a281;
add.s64 	a284,a283,a280;
and.b32  	r921,r96,7;
xor.b32  	r922,r921,r916;
shl.b32 	r923,r922,3;
shl.b32 	r924,r96,6;
add.s32 	r925,r923,r924;
shl.b32 	r926,r925,1;
add.s32 	r928,r160,r926;
shl.b64 	a285,a284,1;
add.s64 	a286,a1,a285;
ld.shared.v4.u32 	{r929,r930,r931,r932},[r928];
st.global.v4.u32 	[a286],{r929,r930,r931,r932};
bra.uni 	$L__BB12_94;
$L__BB12_13:
shr.u32 	r168,r118,25;
add.s32 	r169,r4,r168;
and.b32  	r170,r169,-128;
sub.s32 	r171,r4,r170;
shr.s32 	r172,r171,31;
shr.u32 	r173,r172,27;
add.s32 	r174,r171,r173;
shr.s32 	r175,r174,5;
shl.b32 	r176,r175,4;
shr.s32 	r177,r5,31;
shr.u32 	r178,r177,30;
add.s32 	r179,r5,r178;
shr.s32 	r40,r179,2;
add.s32 	r180,r40,r27;
add.s32 	r41,r180,r176;
setp.eq.s32 	p12,r23,0;
mov.f32 	f2399,0f00000000;
mov.f32 	f2400,f2399;
mov.f32 	f2401,f2399;
mov.f32 	f2402,f2399;
mov.f32 	f2403,f2399;
mov.f32 	f2404,f2399;
mov.f32 	f2405,f2399;
mov.f32 	f2406,f2399;
mov.f32 	f2407,f2399;
mov.f32 	f2408,f2399;
mov.f32 	f2409,f2399;
mov.f32 	f2410,f2399;
mov.f32 	f2411,f2399;
mov.f32 	f2412,f2399;
mov.f32 	f2413,f2399;
mov.f32 	f2414,f2399;
mov.f32 	f2415,f2399;
mov.f32 	f2416,f2399;
mov.f32 	f2417,f2399;
mov.f32 	f2418,f2399;
mov.f32 	f2419,f2399;
mov.f32 	f2420,f2399;
mov.f32 	f2421,f2399;
mov.f32 	f2422,f2399;
mov.f32 	f2423,f2399;
mov.f32 	f2424,f2399;
mov.f32 	f2425,f2399;
mov.f32 	f2426,f2399;
mov.f32 	f2427,f2399;
mov.f32 	f2428,f2399;
mov.f32 	f2429,f2399;
mov.f32 	f2430,f2399;
@p12 bra 	$L__BB12_36;
$L__BB12_14:
mov.u32 	r182,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mov.u32 	r183,0;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r182],r183; selp.b32 r181,1,0,p;}
setp.eq.s32 	p13,r181,0;
@p13 bra 	$L__BB12_14;
wgmma.fence.sync.aligned;
cvt.u64.u32 	a48,r38;
or.b64  	a40,a48,4611686293305294848;
add.s32 	r188,r38,576;
cvt.u64.u32 	a49,r188;
or.b64  	a41,a49,4611686293305294848;
mov.f32 	f2335,0f00000000;
mov.f32 	f2302,f2335;
mov.f32 	f2301,f2335;
mov.f32 	f2300,f2335;
mov.f32 	f2299,f2335;
mov.f32 	f2298,f2335;
mov.f32 	f2297,f2335;
mov.f32 	f2296,f2335;
mov.f32 	f2295,f2335;
mov.f32 	f2294,f2335;
mov.f32 	f2293,f2335;
mov.f32 	f2292,f2335;
mov.f32 	f2291,f2335;
mov.f32 	f2290,f2335;
mov.f32 	f2289,f2335;
mov.f32 	f2288,f2335;
mov.f32 	f2287,f2335;
mov.f32 	f2286,f2335;
mov.f32 	f2285,f2335;
mov.f32 	f2284,f2335;
mov.f32 	f2283,f2335;
mov.f32 	f2282,f2335;
mov.f32 	f2281,f2335;
mov.f32 	f2280,f2335;
mov.f32 	f2279,f2335;
mov.f32 	f2278,f2335;
mov.f32 	f2277,f2335;
mov.f32 	f2276,f2335;
mov.f32 	f2275,f2335;
mov.f32 	f2274,f2335;
mov.f32 	f2273,f2335;
mov.f32 	f2272,f2335;
mov.f32 	f2271,f2335;
{.reg .pred p;setp.ne.u32 p,r183,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a40,a41,p,1,1;}
add.s32 	r189,r38,2;
cvt.u64.u32 	a50,r189;
or.b64  	a42,a50,4611686293305294848;
add.s32 	r190,r38,578;
cvt.u64.u32 	a51,r190;
or.b64  	a43,a51,4611686293305294848;
mov.u32 	r1086,1;
{.reg .pred p;setp.ne.u32 p,r1086,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a42,a43,p,1,1;}
add.s32 	r191,r38,4;
cvt.u64.u32 	a52,r191;
or.b64  	a44,a52,4611686293305294848;
add.s32 	r192,r38,580;
cvt.u64.u32 	a53,r192;
or.b64  	a45,a53,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1086,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a44,a45,p,1,1;}
add.s32 	r193,r38,6;
cvt.u64.u32 	a54,r193;
or.b64  	a46,a54,4611686293305294848;
add.s32 	r194,r38,582;
cvt.u64.u32 	a55,r194;
or.b64  	a47,a55,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1086,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a46,a47,p,1,1;}
wgmma.commit_group.sync.aligned;
setp.eq.s32 	p14,r23,1;
@p14 bra 	$L__BB12_32;
bra.uni 	$L__BB12_16;
$L__BB12_32:
mov.u32 	r1088,0;
mov.f32 	f2336,f2335;
mov.f32 	f2337,f2335;
mov.f32 	f2338,f2335;
mov.f32 	f2339,f2335;
mov.f32 	f2340,f2335;
mov.f32 	f2341,f2335;
mov.f32 	f2342,f2335;
mov.f32 	f2343,f2335;
mov.f32 	f2344,f2335;
mov.f32 	f2345,f2335;
mov.f32 	f2346,f2335;
mov.f32 	f2347,f2335;
mov.f32 	f2348,f2335;
mov.f32 	f2349,f2335;
mov.f32 	f2350,f2335;
mov.f32 	f2351,f2335;
mov.f32 	f2352,f2335;
mov.f32 	f2353,f2335;
mov.f32 	f2354,f2335;
mov.f32 	f2355,f2335;
mov.f32 	f2356,f2335;
mov.f32 	f2357,f2335;
mov.f32 	f2358,f2335;
mov.f32 	f2359,f2335;
mov.f32 	f2360,f2335;
mov.f32 	f2361,f2335;
mov.f32 	f2362,f2335;
mov.f32 	f2363,f2335;
mov.f32 	f2364,f2335;
mov.f32 	f2365,f2335;
mov.f32 	f2366,f2335;
bra.uni 	$L__BB12_33;
$L__BB12_60:
mov.f32 	f2495,0f00000000;
mov.f32 	f2496,f2495;
mov.f32 	f2497,f2495;
mov.f32 	f2498,f2495;
mov.f32 	f2499,f2495;
mov.f32 	f2500,f2495;
mov.f32 	f2501,f2495;
mov.f32 	f2502,f2495;
mov.f32 	f2503,f2495;
mov.f32 	f2504,f2495;
mov.f32 	f2505,f2495;
mov.f32 	f2506,f2495;
mov.f32 	f2507,f2495;
mov.f32 	f2508,f2495;
mov.f32 	f2509,f2495;
mov.f32 	f2510,f2495;
$L__BB12_68:
shr.s32 	r727,r5,31;
shr.u32 	r728,r727,30;
add.s32 	r729,r5,r728;
and.b32  	r730,r729,-4;
sub.s32 	r731,r5,r730;
shl.b32 	r732,r731,7;
shr.s32 	r736,r120,5;
shl.b32 	r737,r736,4;
shr.s32 	r738,r729,2;
add.s32 	r739,r737,r738;
shl.b32 	r740,r731,4;
and.b32  	r741,r740,48;
{  cvt.rn.bf16.f32 %rs25,f2510;}
xor.b32  	r742,r741,r739;
add.s32 	r743,r742,r732;
shl.b32 	r744,r743,1;
add.s32 	r746,r160,r744;
st.shared.u16 	[r746],%rs25;
{  cvt.rn.bf16.f32 %rs26,f2509;}
or.b32  	r747,r741,8;
xor.b32  	r748,r747,r739;
add.s32 	r749,r732,r748;
shl.b32 	r750,r749,1;
add.s32 	r751,r160,r750;
st.shared.u16 	[r751+128],%rs26;
add.s32 	r752,r739,8;
{  cvt.rn.bf16.f32 %rs27,f2508;}
xor.b32  	r753,r741,r752;
add.s32 	r754,r753,r732;
shl.b32 	r755,r754,1;
add.s32 	r756,r160,r755;
st.shared.u16 	[r756],%rs27;
{  cvt.rn.bf16.f32 %rs28,f2507;}
xor.b32  	r757,r747,r752;
add.s32 	r758,r732,r757;
shl.b32 	r759,r758,1;
add.s32 	r760,r160,r759;
st.shared.u16 	[r760+128],%rs28;
{  cvt.rn.bf16.f32 %rs29,f2506;}
st.shared.u16 	[r746+1024],%rs29;
{  cvt.rn.bf16.f32 %rs30,f2505;}
st.shared.u16 	[r751+1152],%rs30;
{  cvt.rn.bf16.f32 %rs31,f2504;}
st.shared.u16 	[r756+1024],%rs31;
{  cvt.rn.bf16.f32 %rs32,f2503;}
st.shared.u16 	[r760+1152],%rs32;
{  cvt.rn.bf16.f32 %rs33,f2502;}
st.shared.u16 	[r746+2048],%rs33;
{  cvt.rn.bf16.f32 %rs34,f2501;}
st.shared.u16 	[r751+2176],%rs34;
{  cvt.rn.bf16.f32 %rs35,f2500;}
st.shared.u16 	[r756+2048],%rs35;
{  cvt.rn.bf16.f32 %rs36,f2499;}
st.shared.u16 	[r760+2176],%rs36;
{  cvt.rn.bf16.f32 %rs37,f2498;}
st.shared.u16 	[r746+3072],%rs37;
{  cvt.rn.bf16.f32 %rs38,f2497;}
st.shared.u16 	[r751+3200],%rs38;
{  cvt.rn.bf16.f32 %rs39,f2496;}
st.shared.u16 	[r756+3072],%rs39;
{  cvt.rn.bf16.f32 %rs40,f2495;}
st.shared.u16 	[r760+3200],%rs40;
bar.sync 	0;
shr.u32 	r761,r118,29;
add.s32 	r762,r4,r761;
and.b32  	r763,r762,536870904;
sub.s32 	r764,r4,r763;
shl.b32 	r85,r764,3;
add.s32 	r86,r24,r27;
cvt.s64.s32 	a15,r105;
shl.b32 	r765,r1,6;
cvt.s64.s32 	a240,r765;
cvt.s64.s32 	a241,r85;
add.s64 	a16,a241,a240;
shr.s32 	r87,r762,3;
setp.ge.s32 	p44,r87,r39;
@p44 bra 	$L__BB12_70;
add.s32 	r766,r86,r87;
cvt.s64.s32 	a242,r766;
mul.lo.s64 	a243,a242,a15;
add.s64 	a244,a16,a243;
shl.b32 	r767,r87,3;
and.b32  	r768,r767,56;
xor.b32  	r769,r768,r85;
shl.b32 	r770,r87,6;
add.s32 	r771,r769,r770;
shl.b32 	r772,r771,1;
add.s32 	r774,r160,r772;
shl.b64 	a245,a244,1;
add.s64 	a246,a1,a245;
ld.shared.v4.u32 	{r775,r776,r777,r778},[r774];
st.global.v4.u32 	[a246],{r775,r776,r777,r778};
$L__BB12_70:
add.s32 	r88,r87,16;
setp.ge.s32 	p45,r88,r39;
@p45 bra 	$L__BB12_94;
add.s32 	r783,r86,r88;
cvt.s64.s32 	a247,r783;
mul.lo.s64 	a248,a247,a15;
add.s64 	a249,a16,a248;
shl.b32 	r784,r88,3;
and.b32  	r785,r784,56;
xor.b32  	r786,r785,r85;
shl.b32 	r787,r88,6;
add.s32 	r788,r786,r787;
shl.b32 	r789,r788,1;
add.s32 	r791,r160,r789;
shl.b64 	a250,a249,1;
add.s64 	a251,a1,a250;
ld.shared.v4.u32 	{r792,r793,r794,r795},[r791];
st.global.v4.u32 	[a251],{r792,r793,r794,r795};
bra.uni 	$L__BB12_94;
$L__BB12_45:
mov.f32 	f2455,0f00000000;
mov.f32 	f2456,f2455;
mov.f32 	f2457,f2455;
mov.f32 	f2458,f2455;
mov.f32 	f2459,f2455;
mov.f32 	f2460,f2455;
mov.f32 	f2461,f2455;
mov.f32 	f2462,f2455;
mov.f32 	f2463,f2455;
mov.f32 	f2464,f2455;
mov.f32 	f2465,f2455;
mov.f32 	f2466,f2455;
mov.f32 	f2467,f2455;
mov.f32 	f2468,f2455;
mov.f32 	f2469,f2455;
mov.f32 	f2470,f2455;
mov.f32 	f2471,f2455;
mov.f32 	f2472,f2455;
mov.f32 	f2473,f2455;
mov.f32 	f2474,f2455;
mov.f32 	f2475,f2455;
mov.f32 	f2476,f2455;
mov.f32 	f2477,f2455;
mov.f32 	f2478,f2455;
$L__BB12_53:
shr.s32 	r591,r5,31;
shr.u32 	r592,r591,30;
add.s32 	r593,r5,r592;
and.b32  	r594,r593,-4;
sub.s32 	r595,r5,r594;
shl.b32 	r596,r595,7;
shr.s32 	r600,r120,5;
shl.b32 	r601,r600,4;
shr.s32 	r602,r593,2;
add.s32 	r603,r601,r602;
shl.b32 	r604,r595,4;
and.b32  	r605,r604,48;
{  cvt.rn.bf16.f32 %rs1,f2478;}
xor.b32  	r606,r605,r603;
add.s32 	r607,r606,r596;
shl.b32 	r608,r607,1;
add.s32 	r610,r160,r608;
st.shared.u16 	[r610],%rs1;
{  cvt.rn.bf16.f32 %rs2,f2477;}
or.b32  	r611,r605,8;
xor.b32  	r612,r611,r603;
add.s32 	r613,r596,r612;
shl.b32 	r614,r613,1;
add.s32 	r615,r160,r614;
st.shared.u16 	[r615+128],%rs2;
add.s32 	r616,r603,8;
{  cvt.rn.bf16.f32 %rs3,f2476;}
xor.b32  	r617,r605,r616;
add.s32 	r618,r617,r596;
shl.b32 	r619,r618,1;
add.s32 	r620,r160,r619;
st.shared.u16 	[r620],%rs3;
{  cvt.rn.bf16.f32 %rs4,f2475;}
xor.b32  	r621,r611,r616;
add.s32 	r622,r596,r621;
shl.b32 	r623,r622,1;
add.s32 	r624,r160,r623;
st.shared.u16 	[r624+128],%rs4;
{  cvt.rn.bf16.f32 %rs5,f2474;}
st.shared.u16 	[r610+1024],%rs5;
{  cvt.rn.bf16.f32 %rs6,f2473;}
st.shared.u16 	[r615+1152],%rs6;
{  cvt.rn.bf16.f32 %rs7,f2472;}
st.shared.u16 	[r620+1024],%rs7;
{  cvt.rn.bf16.f32 %rs8,f2471;}
st.shared.u16 	[r624+1152],%rs8;
{  cvt.rn.bf16.f32 %rs9,f2470;}
st.shared.u16 	[r610+2048],%rs9;
{  cvt.rn.bf16.f32 %rs10,f2469;}
st.shared.u16 	[r615+2176],%rs10;
{  cvt.rn.bf16.f32 %rs11,f2468;}
st.shared.u16 	[r620+2048],%rs11;
{  cvt.rn.bf16.f32 %rs12,f2467;}
st.shared.u16 	[r624+2176],%rs12;
{  cvt.rn.bf16.f32 %rs13,f2466;}
st.shared.u16 	[r610+3072],%rs13;
{  cvt.rn.bf16.f32 %rs14,f2465;}
st.shared.u16 	[r615+3200],%rs14;
{  cvt.rn.bf16.f32 %rs15,f2464;}
st.shared.u16 	[r620+3072],%rs15;
{  cvt.rn.bf16.f32 %rs16,f2463;}
st.shared.u16 	[r624+3200],%rs16;
{  cvt.rn.bf16.f32 %rs17,f2462;}
st.shared.u16 	[r610+4096],%rs17;
{  cvt.rn.bf16.f32 %rs18,f2461;}
st.shared.u16 	[r615+4224],%rs18;
{  cvt.rn.bf16.f32 %rs19,f2460;}
st.shared.u16 	[r620+4096],%rs19;
{  cvt.rn.bf16.f32 %rs20,f2459;}
st.shared.u16 	[r624+4224],%rs20;
{  cvt.rn.bf16.f32 %rs21,f2458;}
st.shared.u16 	[r610+5120],%rs21;
{  cvt.rn.bf16.f32 %rs22,f2457;}
st.shared.u16 	[r615+5248],%rs22;
{  cvt.rn.bf16.f32 %rs23,f2456;}
st.shared.u16 	[r620+5120],%rs23;
{  cvt.rn.bf16.f32 %rs24,f2455;}
st.shared.u16 	[r624+5248],%rs24;
bar.sync 	0;
shr.u32 	r625,r118,29;
add.s32 	r626,r4,r625;
and.b32  	r627,r626,536870904;
sub.s32 	r628,r4,r627;
shl.b32 	r72,r628,3;
add.s32 	r73,r24,r27;
cvt.s64.s32 	a11,r105;
shl.b32 	r629,r1,6;
cvt.s64.s32 	a195,r629;
cvt.s64.s32 	a196,r72;
add.s64 	a12,a196,a195;
shr.s32 	r74,r626,3;
and.b32  	r75,r74,7;
setp.ge.s32 	p36,r74,r39;
@p36 bra 	$L__BB12_55;
add.s32 	r630,r73,r74;
cvt.s64.s32 	a197,r630;
mul.lo.s64 	a198,a197,a11;
add.s64 	a199,a12,a198;
shl.b32 	r631,r75,3;
xor.b32  	r632,r631,r72;
shl.b32 	r633,r74,6;
add.s32 	r634,r632,r633;
shl.b32 	r635,r634,1;
add.s32 	r637,r160,r635;
shl.b64 	a200,a199,1;
add.s64 	a201,a1,a200;
ld.shared.v4.u32 	{r638,r639,r640,r641},[r637];
st.global.v4.u32 	[a201],{r638,r639,r640,r641};
$L__BB12_55:
add.s32 	r76,r74,16;
setp.ge.s32 	p37,r76,r39;
@p37 bra 	$L__BB12_57;
add.s32 	r646,r73,r76;
cvt.s64.s32 	a202,r646;
mul.lo.s64 	a203,a202,a11;
add.s64 	a204,a12,a203;
shl.b32 	r647,r75,3;
xor.b32  	r648,r647,r72;
shl.b32 	r649,r76,6;
add.s32 	r650,r648,r649;
shl.b32 	r651,r650,1;
add.s32 	r653,r160,r651;
shl.b64 	a205,a204,1;
add.s64 	a206,a1,a205;
ld.shared.v4.u32 	{r654,r655,r656,r657},[r653];
st.global.v4.u32 	[a206],{r654,r655,r656,r657};
$L__BB12_57:
add.s32 	r77,r74,32;
setp.ge.s32 	p38,r77,r39;
@p38 bra 	$L__BB12_94;
add.s32 	r662,r73,r77;
cvt.s64.s32 	a207,r662;
mul.lo.s64 	a208,a207,a11;
add.s64 	a209,a12,a208;
shl.b32 	r663,r75,3;
xor.b32  	r664,r663,r72;
shl.b32 	r665,r77,6;
add.s32 	r666,r664,r665;
shl.b32 	r667,r666,1;
add.s32 	r669,r160,r667;
shl.b64 	a210,a209,1;
add.s64 	a211,a1,a210;
ld.shared.v4.u32 	{r670,r671,r672,r673},[r669];
st.global.v4.u32 	[a211],{r670,r671,r672,r673};
bra.uni 	$L__BB12_94;
$L__BB12_16:
shr.s32 	r197,r41,31;
shr.u32 	r198,r197,26;
add.s32 	r199,r41,r198;
and.b32  	r200,r199,-64;
sub.s32 	r42,r41,r200;
shr.u32 	r201,r1,31;
add.s32 	r202,r1,r201;
and.b32  	r203,r202,-2;
sub.s32 	r204,r1,r203;
cvt.s64.s32 	a6,r204;
mov.u32 	r1088,0;
mov.f32 	f2335,0f00000000;
mov.f32 	f2336,f2335;
mov.f32 	f2337,f2335;
mov.f32 	f2338,f2335;
mov.f32 	f2339,f2335;
mov.f32 	f2340,f2335;
mov.f32 	f2341,f2335;
mov.f32 	f2342,f2335;
mov.f32 	f2343,f2335;
mov.f32 	f2344,f2335;
mov.f32 	f2345,f2335;
mov.f32 	f2346,f2335;
mov.f32 	f2347,f2335;
mov.f32 	f2348,f2335;
mov.f32 	f2349,f2335;
mov.f32 	f2350,f2335;
mov.f32 	f2351,f2335;
mov.f32 	f2352,f2335;
mov.f32 	f2353,f2335;
mov.f32 	f2354,f2335;
mov.f32 	f2355,f2335;
mov.f32 	f2356,f2335;
mov.f32 	f2357,f2335;
mov.f32 	f2358,f2335;
mov.f32 	f2359,f2335;
mov.f32 	f2360,f2335;
mov.f32 	f2361,f2335;
mov.f32 	f2362,f2335;
mov.f32 	f2363,f2335;
mov.f32 	f2364,f2335;
mov.f32 	f2365,f2335;
mov.f32 	f2366,f2335;
mov.f32 	f2303,f2335;
mov.f32 	f2304,f2335;
mov.f32 	f2305,f2335;
mov.f32 	f2306,f2335;
mov.f32 	f2307,f2335;
mov.f32 	f2308,f2335;
mov.f32 	f2309,f2335;
mov.f32 	f2310,f2335;
mov.f32 	f2311,f2335;
mov.f32 	f2312,f2335;
mov.f32 	f2313,f2335;
mov.f32 	f2314,f2335;
mov.f32 	f2315,f2335;
mov.f32 	f2316,f2335;
mov.f32 	f2317,f2335;
mov.f32 	f2318,f2335;
mov.f32 	f2319,f2335;
mov.f32 	f2320,f2335;
mov.f32 	f2321,f2335;
mov.f32 	f2322,f2335;
mov.f32 	f2323,f2335;
mov.f32 	f2324,f2335;
mov.f32 	f2325,f2335;
mov.f32 	f2326,f2335;
mov.f32 	f2327,f2335;
mov.f32 	f2328,f2335;
mov.f32 	f2329,f2335;
mov.f32 	f2330,f2335;
mov.f32 	f2331,f2335;
mov.f32 	f2332,f2335;
mov.f32 	f2333,f2335;
mov.f32 	f2334,f2335;
$L__BB12_17:
mov.u32 	r44,r1088;
mov.u32 	r1058,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a56,r1086,-1431655765;
shr.u64 	a57,a56,33;
cvt.u32.u64 	r205,a57;
and.b32  	r45,r205,1;
mul.lo.s32 	r206,r205,3;
sub.s32 	r46,r1086,r206;
shl.b32 	r207,r46,3;
add.s32 	r47,r1058,r207;
$L__BB12_18:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r47],r45; selp.b32 r209,1,0,p;}
setp.eq.s32 	p15,r209,0;
@p15 bra 	$L__BB12_18;
wgmma.fence.sync.aligned;
mad.lo.s32 	r216,r46,1152,r38;
add.s32 	r217,r216,576;
cvt.u64.u32 	a66,r216;
or.b64  	a58,a66,4611686293305294848;
cvt.u64.u32 	a67,r217;
or.b64  	a59,a67,4611686293305294848;
mov.u32 	r212,0;
{.reg .pred p;setp.ne.u32 p,r212,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2334,f2333,f2332,f2331,f2330,f2329,f2328,f2327,f2326,f2325,f2324,f2323,f2322,f2321,f2320,f2319,f2318,f2317,f2316,f2315,f2314,f2313,f2312,f2311,f2310,f2309,f2308,f2307,f2306,f2305,f2304,f2303},a58,a59,p,1,1;}
add.s32 	r218,r216,2;
cvt.u64.u32 	a68,r218;
or.b64  	a60,a68,4611686293305294848;
add.s32 	r219,r216,578;
cvt.u64.u32 	a69,r219;
or.b64  	a61,a69,4611686293305294848;
mov.u32 	r215,1;
{.reg .pred p;setp.ne.u32 p,r215,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2334,f2333,f2332,f2331,f2330,f2329,f2328,f2327,f2326,f2325,f2324,f2323,f2322,f2321,f2320,f2319,f2318,f2317,f2316,f2315,f2314,f2313,f2312,f2311,f2310,f2309,f2308,f2307,f2306,f2305,f2304,f2303},a60,a61,p,1,1;}
add.s32 	r220,r216,4;
cvt.u64.u32 	a70,r220;
or.b64  	a62,a70,4611686293305294848;
add.s32 	r221,r216,580;
cvt.u64.u32 	a71,r221;
or.b64  	a63,a71,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r215,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2334,f2333,f2332,f2331,f2330,f2329,f2328,f2327,f2326,f2325,f2324,f2323,f2322,f2321,f2320,f2319,f2318,f2317,f2316,f2315,f2314,f2313,f2312,f2311,f2310,f2309,f2308,f2307,f2306,f2305,f2304,f2303},a62,a63,p,1,1;}
add.s32 	r222,r216,6;
cvt.u64.u32 	a72,r222;
or.b64  	a64,a72,4611686293305294848;
add.s32 	r223,r216,582;
cvt.u64.u32 	a73,r223;
or.b64  	a65,a73,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r215,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2334,f2333,f2332,f2331,f2330,f2329,f2328,f2327,f2326,f2325,f2324,f2323,f2322,f2321,f2320,f2319,f2318,f2317,f2316,f2315,f2314,f2313,f2312,f2311,f2310,f2309,f2308,f2307,f2306,f2305,f2304,f2303},a64,a65,p,1,1;}
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 1;
mul.wide.u32 	a74,r44,-1431655765;
shr.u64 	a75,a74,33;
cvt.u32.u64 	r224,a75;
mul.lo.s32 	r225,r224,3;
sub.s32 	r226,r44,r225;
mad.lo.s32 	r228,r226,18432,r160;
shl.b32 	r229,r42,2;
add.s32 	r230,r228,r229;
ld.shared.f32 	f1245,[r228+17408];
ld.shared.f32 	f1246,[r230+8192];
mul.f32 	f1247,f1245,f1246;
fma.rn.f32 	f161,f2302,f1247,f2335;
fma.rn.f32 	f162,f2301,f1247,f2336;
ld.shared.f32 	f1248,[r230+8224];
mul.f32 	f1249,f1245,f1248;
fma.rn.f32 	f163,f2300,f1249,f2337;
fma.rn.f32 	f164,f2299,f1249,f2338;
fma.rn.f32 	f165,f2298,f1247,f2339;
fma.rn.f32 	f166,f2297,f1247,f2340;
fma.rn.f32 	f167,f2296,f1249,f2341;
fma.rn.f32 	f168,f2295,f1249,f2342;
fma.rn.f32 	f169,f2294,f1247,f2343;
fma.rn.f32 	f170,f2293,f1247,f2344;
fma.rn.f32 	f171,f2292,f1249,f2345;
fma.rn.f32 	f172,f2291,f1249,f2346;
fma.rn.f32 	f173,f2290,f1247,f2347;
fma.rn.f32 	f174,f2289,f1247,f2348;
fma.rn.f32 	f175,f2288,f1249,f2349;
fma.rn.f32 	f176,f2287,f1249,f2350;
fma.rn.f32 	f177,f2286,f1247,f2351;
fma.rn.f32 	f178,f2285,f1247,f2352;
fma.rn.f32 	f179,f2284,f1249,f2353;
fma.rn.f32 	f180,f2283,f1249,f2354;
fma.rn.f32 	f181,f2282,f1247,f2355;
fma.rn.f32 	f182,f2281,f1247,f2356;
fma.rn.f32 	f183,f2280,f1249,f2357;
fma.rn.f32 	f184,f2279,f1249,f2358;
fma.rn.f32 	f185,f2278,f1247,f2359;
fma.rn.f32 	f186,f2277,f1247,f2360;
fma.rn.f32 	f187,f2276,f1249,f2361;
fma.rn.f32 	f188,f2275,f1249,f2362;
fma.rn.f32 	f189,f2274,f1247,f2363;
fma.rn.f32 	f190,f2273,f1247,f2364;
fma.rn.f32 	f191,f2272,f1249,f2365;
fma.rn.f32 	f192,f2271,f1249,f2366;
add.s32 	r48,r44,3;
setp.ge.s32 	p16,r48,r23;
@p16 bra 	$L__BB12_22;
bar.sync 	0;
@p4 bra 	$L__BB12_22;
add.s32 	r1073,r44,3;
mov.u32 	r1072,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a78,r1073,-1431655765;
shr.u64 	a79,a78,33;
cvt.u32.u64 	r240,a79;
mul.lo.s32 	r241,r240,3;
sub.s32 	r242,r1073,r241;
mad.lo.s32 	r243,r1073,r20,r19;
mad.lo.s32 	r244,r1073,r22,r21;
shl.b32 	r245,r242,3;
add.s32 	r239,r1072,r245;
mov.u32 	r233,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r239],r233;
mul.wide.s32 	a80,r243,2;
cvt.u64.u32 	a81,r2;
or.b64  	a82,a80,a81;
mul.lo.s64 	a83,a82,9216;
add.s64 	a76,a21,a83;
mad.lo.s32 	r234,r242,18432,r160;
mov.u32 	r235,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r234],[a76],r235,[r239];
mul.wide.s32 	a84,r244,2;
add.s64 	a85,a84,a6;
mul.lo.s64 	a86,a85,9216;
add.s64 	a77,a23,a86;
add.s32 	r237,r234,9216;
mov.u32 	r238,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r237],[a77],r238,[r239];
$L__BB12_22:
add.s32 	r49,r44,2;
setp.eq.s32 	p18,r49,r23;
mad.lo.s32 	r252,r46,18432,r160;
add.s32 	r253,r252,r229;
@p18 bra 	$L__BB12_29;
add.s32 	r1059,r44,2;
mul.wide.u32 	a87,r1059,-1431655765;
shr.u64 	a88,a87,33;
cvt.u32.u64 	r254,a88;
mul.lo.s32 	r255,r254,3;
sub.s32 	r52,r1059,r255;
and.b32  	r53,r254,1;
$L__BB12_24:
mov.u32 	r1060,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
shl.b32 	r259,r52,3;
add.s32 	r257,r1060,r259;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r257],r53; selp.b32 r256,1,0,p;}
setp.eq.s32 	p19,r256,0;
@p19 bra 	$L__BB12_24;
wgmma.fence.sync.aligned;
mad.lo.s32 	r265,r52,1152,r38;
add.s32 	r266,r265,576;
cvt.u64.u32 	a97,r265;
or.b64  	a89,a97,4611686293305294848;
cvt.u64.u32 	a98,r266;
or.b64  	a90,a98,4611686293305294848;
mov.u32 	r261,0;
{.reg .pred p;setp.ne.u32 p,r261,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a89,a90,p,1,1;}
add.s32 	r267,r265,2;
cvt.u64.u32 	a99,r267;
or.b64  	a91,a99,4611686293305294848;
add.s32 	r268,r265,578;
cvt.u64.u32 	a100,r268;
or.b64  	a92,a100,4611686293305294848;
mov.u32 	r264,1;
{.reg .pred p;setp.ne.u32 p,r264,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a91,a92,p,1,1;}
add.s32 	r269,r265,4;
cvt.u64.u32 	a101,r269;
or.b64  	a93,a101,4611686293305294848;
add.s32 	r270,r265,580;
cvt.u64.u32 	a102,r270;
or.b64  	a94,a102,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r264,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a93,a94,p,1,1;}
add.s32 	r271,r265,6;
cvt.u64.u32 	a103,r271;
or.b64  	a95,a103,4611686293305294848;
add.s32 	r272,r265,582;
cvt.u64.u32 	a104,r272;
or.b64  	a96,a104,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r264,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2302,f2301,f2300,f2299,f2298,f2297,f2296,f2295,f2294,f2293,f2292,f2291,f2290,f2289,f2288,f2287,f2286,f2285,f2284,f2283,f2282,f2281,f2280,f2279,f2278,f2277,f2276,f2275,f2274,f2273,f2272,f2271},a95,a96,p,1,1;}
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 1;
add.s32 	r1050,r252,17408;
ld.shared.f32 	f1506,[r1050];
add.s32 	r1051,r253,8192;
ld.shared.f32 	f1507,[r1051];
mul.f32 	f1508,f1506,f1507;
fma.rn.f32 	f2335,f2334,f1508,f161;
fma.rn.f32 	f2336,f2333,f1508,f162;
add.s32 	r1052,r253,8192;
ld.shared.f32 	f1509,[r1052+32];
mul.f32 	f1510,f1506,f1509;
fma.rn.f32 	f2337,f2332,f1510,f163;
fma.rn.f32 	f2338,f2331,f1510,f164;
fma.rn.f32 	f2339,f2330,f1508,f165;
fma.rn.f32 	f2340,f2329,f1508,f166;
fma.rn.f32 	f2341,f2328,f1510,f167;
fma.rn.f32 	f2342,f2327,f1510,f168;
fma.rn.f32 	f2343,f2326,f1508,f169;
fma.rn.f32 	f2344,f2325,f1508,f170;
fma.rn.f32 	f2345,f2324,f1510,f171;
fma.rn.f32 	f2346,f2323,f1510,f172;
fma.rn.f32 	f2347,f2322,f1508,f173;
fma.rn.f32 	f2348,f2321,f1508,f174;
fma.rn.f32 	f2349,f2320,f1510,f175;
fma.rn.f32 	f2350,f2319,f1510,f176;
fma.rn.f32 	f2351,f2318,f1508,f177;
fma.rn.f32 	f2352,f2317,f1508,f178;
fma.rn.f32 	f2353,f2316,f1510,f179;
fma.rn.f32 	f2354,f2315,f1510,f180;
fma.rn.f32 	f2355,f2314,f1508,f181;
fma.rn.f32 	f2356,f2313,f1508,f182;
fma.rn.f32 	f2357,f2312,f1510,f183;
fma.rn.f32 	f2358,f2311,f1510,f184;
fma.rn.f32 	f2359,f2310,f1508,f185;
fma.rn.f32 	f2360,f2309,f1508,f186;
fma.rn.f32 	f2361,f2308,f1510,f187;
fma.rn.f32 	f2362,f2307,f1510,f188;
fma.rn.f32 	f2363,f2306,f1508,f189;
fma.rn.f32 	f2364,f2305,f1508,f190;
fma.rn.f32 	f2365,f2304,f1510,f191;
fma.rn.f32 	f2366,f2303,f1510,f192;
add.s32 	r54,r44,4;
setp.ge.s32 	p20,r54,r23;
@p20 bra 	$L__BB12_28;
bar.sync 	0;
@p4 bra 	$L__BB12_28;
add.s32 	r1077,r44,4;
mov.u32 	r1076,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a107,r1077,-1431655765;
shr.u64 	a108,a107,33;
cvt.u32.u64 	r282,a108;
mul.lo.s32 	r283,r282,3;
sub.s32 	r284,r1077,r283;
mad.lo.s32 	r285,r1077,r20,r19;
mad.lo.s32 	r286,r1077,r22,r21;
shl.b32 	r287,r284,3;
add.s32 	r281,r1076,r287;
mov.u32 	r275,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r281],r275;
mul.wide.s32 	a109,r285,2;
cvt.u64.u32 	a110,r2;
or.b64  	a111,a109,a110;
mul.lo.s64 	a112,a111,9216;
add.s64 	a105,a21,a112;
mad.lo.s32 	r276,r284,18432,r160;
mov.u32 	r277,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r276],[a105],r277,[r281];
mul.wide.s32 	a113,r286,2;
add.s64 	a114,a113,a6;
mul.lo.s64 	a115,a114,9216;
add.s64 	a106,a23,a115;
add.s32 	r279,r276,9216;
mov.u32 	r280,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r279],[a106],r280,[r281];
$L__BB12_28:
add.s32 	r1088,r44,2;
add.s32 	r1086,r44,3;
setp.eq.s32 	p22,r1086,r23;
@p22 bra 	$L__BB12_33;
bra.uni 	$L__BB12_17;
$L__BB12_33:
wgmma.wait_group.sync.aligned 0;
mul.wide.u32 	a127,r1088,-1431655765;
shr.u64 	a128,a127,33;
cvt.u32.u64 	r312,a128;
mul.lo.s32 	r313,r312,3;
sub.s32 	r314,r1088,r313;
mad.lo.s32 	r316,r314,18432,r160;
shr.s32 	r317,r41,31;
shr.u32 	r318,r317,26;
add.s32 	r319,r41,r318;
and.b32  	r320,r319,1073741760;
sub.s32 	r321,r41,r320;
shl.b32 	r322,r321,2;
add.s32 	r323,r316,r322;
ld.shared.f32 	f1548,[r316+17408];
ld.shared.f32 	f1549,[r323+8192];
mul.f32 	f1550,f1548,f1549;
fma.rn.f32 	f2399,f2302,f1550,f2335;
fma.rn.f32 	f2400,f2301,f1550,f2336;
ld.shared.f32 	f1551,[r323+8224];
mul.f32 	f1552,f1548,f1551;
fma.rn.f32 	f2401,f2300,f1552,f2337;
fma.rn.f32 	f2402,f2299,f1552,f2338;
fma.rn.f32 	f2403,f2298,f1550,f2339;
fma.rn.f32 	f2404,f2297,f1550,f2340;
fma.rn.f32 	f2405,f2296,f1552,f2341;
fma.rn.f32 	f2406,f2295,f1552,f2342;
fma.rn.f32 	f2407,f2294,f1550,f2343;
fma.rn.f32 	f2408,f2293,f1550,f2344;
fma.rn.f32 	f2409,f2292,f1552,f2345;
fma.rn.f32 	f2410,f2291,f1552,f2346;
fma.rn.f32 	f2411,f2290,f1550,f2347;
fma.rn.f32 	f2412,f2289,f1550,f2348;
fma.rn.f32 	f2413,f2288,f1552,f2349;
fma.rn.f32 	f2414,f2287,f1552,f2350;
fma.rn.f32 	f2415,f2286,f1550,f2351;
fma.rn.f32 	f2416,f2285,f1550,f2352;
fma.rn.f32 	f2417,f2284,f1552,f2353;
fma.rn.f32 	f2418,f2283,f1552,f2354;
fma.rn.f32 	f2419,f2282,f1550,f2355;
fma.rn.f32 	f2420,f2281,f1550,f2356;
fma.rn.f32 	f2421,f2280,f1552,f2357;
fma.rn.f32 	f2422,f2279,f1552,f2358;
fma.rn.f32 	f2423,f2278,f1550,f2359;
fma.rn.f32 	f2424,f2277,f1550,f2360;
fma.rn.f32 	f2425,f2276,f1552,f2361;
fma.rn.f32 	f2426,f2275,f1552,f2362;
fma.rn.f32 	f2427,f2274,f1550,f2363;
fma.rn.f32 	f2428,f2273,f1550,f2364;
fma.rn.f32 	f2429,f2272,f1552,f2365;
fma.rn.f32 	f2430,f2271,f1552,f2366;
add.s32 	r57,r1088,3;
setp.ge.s32 	p25,r57,r23;
@p25 bra 	$L__BB12_36;
bar.sync 	0;
@p4 bra 	$L__BB12_36;
mov.u32 	r1075,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mov.u32 	r1074,%ctaid.x;
mul.wide.u32 	a131,r57,-1431655765;
shr.u64 	a132,a131,33;
cvt.u32.u64 	r333,a132;
mul.lo.s32 	r334,r333,3;
sub.s32 	r335,r57,r334;
mad.lo.s32 	r336,r57,r20,r19;
mad.lo.s32 	r337,r57,r22,r21;
shl.b32 	r338,r335,3;
add.s32 	r332,r1075,r338;
mov.u32 	r326,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r332],r326;
mul.wide.s32 	a133,r336,2;
cvt.u64.u32 	a134,r2;
or.b64  	a135,a133,a134;
mul.lo.s64 	a136,a135,9216;
add.s64 	a129,a21,a136;
mad.lo.s32 	r327,r335,18432,r160;
mov.u32 	r328,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r327],[a129],r328,[r332];
mul.wide.s32 	a137,r337,2;
shr.u32 	r344,r1074,31;
add.s32 	r345,r1074,r344;
and.b32  	r346,r345,-2;
sub.s32 	r347,r1074,r346;
cvt.s64.s32 	a138,r347;
add.s64 	a139,a137,a138;
mul.lo.s64 	a140,a139,9216;
add.s64 	a130,a23,a140;
add.s32 	r330,r327,9216;
mov.u32 	r331,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r330],[a130],r331,[r332];
bra.uni 	$L__BB12_36;
$L__BB12_29:
wgmma.wait_group.sync.aligned 0;
add.s32 	r1053,r252,17408;
ld.shared.f32 	f1511,[r1053];
add.s32 	r1054,r253,8192;
ld.shared.f32 	f1512,[r1054];
mul.f32 	f1513,f1511,f1512;
fma.rn.f32 	f2399,f2334,f1513,f161;
fma.rn.f32 	f2400,f2333,f1513,f162;
add.s32 	r1055,r253,8192;
ld.shared.f32 	f1514,[r1055+32];
mul.f32 	f1515,f1511,f1514;
fma.rn.f32 	f2401,f2332,f1515,f163;
fma.rn.f32 	f2402,f2331,f1515,f164;
fma.rn.f32 	f2403,f2330,f1513,f165;
fma.rn.f32 	f2404,f2329,f1513,f166;
fma.rn.f32 	f2405,f2328,f1515,f167;
fma.rn.f32 	f2406,f2327,f1515,f168;
fma.rn.f32 	f2407,f2326,f1513,f169;
fma.rn.f32 	f2408,f2325,f1513,f170;
fma.rn.f32 	f2409,f2324,f1515,f171;
fma.rn.f32 	f2410,f2323,f1515,f172;
fma.rn.f32 	f2411,f2322,f1513,f173;
fma.rn.f32 	f2412,f2321,f1513,f174;
fma.rn.f32 	f2413,f2320,f1515,f175;
fma.rn.f32 	f2414,f2319,f1515,f176;
fma.rn.f32 	f2415,f2318,f1513,f177;
fma.rn.f32 	f2416,f2317,f1513,f178;
fma.rn.f32 	f2417,f2316,f1515,f179;
fma.rn.f32 	f2418,f2315,f1515,f180;
fma.rn.f32 	f2419,f2314,f1513,f181;
fma.rn.f32 	f2420,f2313,f1513,f182;
fma.rn.f32 	f2421,f2312,f1515,f183;
fma.rn.f32 	f2422,f2311,f1515,f184;
fma.rn.f32 	f2423,f2310,f1513,f185;
fma.rn.f32 	f2424,f2309,f1513,f186;
fma.rn.f32 	f2425,f2308,f1515,f187;
fma.rn.f32 	f2426,f2307,f1515,f188;
fma.rn.f32 	f2427,f2306,f1513,f189;
fma.rn.f32 	f2428,f2305,f1513,f190;
fma.rn.f32 	f2429,f2304,f1515,f191;
fma.rn.f32 	f2430,f2303,f1515,f192;
add.s32 	r55,r44,4;
setp.ge.s32 	p23,r55,r23;
@p23 bra 	$L__BB12_36;
bar.sync 	0;
@p4 bra 	$L__BB12_36;
mov.u32 	r1071,_ZZ6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a118,r55,-1431655765;
shr.u64 	a119,a118,33;
cvt.u32.u64 	r301,a119;
mul.lo.s32 	r302,r301,3;
sub.s32 	r303,r55,r302;
mad.lo.s32 	r304,r55,r20,r19;
mad.lo.s32 	r305,r55,r22,r21;
shl.b32 	r306,r303,3;
add.s32 	r300,r1071,r306;
mov.u32 	r294,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r300],r294;
mul.wide.s32 	a120,r304,2;
cvt.u64.u32 	a121,r2;
or.b64  	a122,a120,a121;
mul.lo.s64 	a123,a122,9216;
add.s64 	a116,a21,a123;
mad.lo.s32 	r295,r303,18432,r160;
mov.u32 	r296,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r295],[a116],r296,[r300];
mul.wide.s32 	a124,r305,2;
add.s64 	a125,a124,a6;
mul.lo.s64 	a126,a125,9216;
add.s64 	a117,a23,a126;
add.s32 	r298,r295,9216;
mov.u32 	r299,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r298],[a117],r299,[r300];
$L__BB12_36:
mov.u32 	r1070,%tid.x;
shr.s32 	r1069,r1070,31;
mov.u32 	r1068,%ctaid.y;
add.s32 	r1067,r1070,r119;
shr.u32 	r1066,r1069,27;
add.s32 	r1065,r1070,r1066;
and.b32  	r1064,r1065,-32;
sub.s32 	r1063,r1070,r1064;
mov.u32 	r1062,%ctaid.x;
ld.param.u32 	r1061,[arg8];
bar.sync 	0;
shr.s32 	r368,r1065,5;
shl.b32 	r369,r368,4;
add.s32 	r370,r369,r40;
and.b32  	r374,r179,2147483644;
sub.s32 	r375,r1063,r374;
shl.b32 	r376,r375,1;
{ cvt.rn.bf16x2.f32 r348,f2400,f2399;}
shl.b32 	r377,r370,6;
shl.b32 	r378,r370,3;
and.b32  	r379,r378,56;
xor.b32  	r380,r379,r376;
add.s32 	r381,r380,r377;
shl.b32 	r382,r381,1;
add.s32 	r384,r160,r382;
st.shared.u32 	[r384],r348;
add.s32 	r385,r370,8;
{ cvt.rn.bf16x2.f32 r349,f2402,f2401;}
shl.b32 	r386,r385,6;
shl.b32 	r387,r385,3;
and.b32  	r388,r387,56;
xor.b32  	r389,r388,r376;
add.s32 	r390,r389,r386;
shl.b32 	r391,r390,1;
add.s32 	r392,r160,r391;
st.shared.u32 	[r392],r349;
add.s32 	r393,r376,8;
{ cvt.rn.bf16x2.f32 r350,f2404,f2403;}
xor.b32  	r394,r379,r393;
add.s32 	r395,r394,r377;
shl.b32 	r396,r395,1;
add.s32 	r397,r160,r396;
st.shared.u32 	[r397],r350;
{ cvt.rn.bf16x2.f32 r351,f2406,f2405;}
xor.b32  	r398,r388,r393;
add.s32 	r399,r398,r386;
shl.b32 	r400,r399,1;
add.s32 	r401,r160,r400;
st.shared.u32 	[r401],r351;
add.s32 	r402,r376,16;
{ cvt.rn.bf16x2.f32 r352,f2408,f2407;}
xor.b32  	r403,r379,r402;
add.s32 	r404,r403,r377;
shl.b32 	r405,r404,1;
add.s32 	r406,r160,r405;
st.shared.u32 	[r406],r352;
{ cvt.rn.bf16x2.f32 r353,f2410,f2409;}
xor.b32  	r407,r388,r402;
add.s32 	r408,r407,r386;
shl.b32 	r409,r408,1;
add.s32 	r410,r160,r409;
st.shared.u32 	[r410],r353;
add.s32 	r411,r376,24;
{ cvt.rn.bf16x2.f32 r354,f2412,f2411;}
xor.b32  	r412,r379,r411;
add.s32 	r413,r412,r377;
shl.b32 	r414,r413,1;
add.s32 	r415,r160,r414;
st.shared.u32 	[r415],r354;
{ cvt.rn.bf16x2.f32 r355,f2414,f2413;}
xor.b32  	r416,r388,r411;
add.s32 	r417,r416,r386;
shl.b32 	r418,r417,1;
add.s32 	r419,r160,r418;
st.shared.u32 	[r419],r355;
add.s32 	r420,r376,32;
{ cvt.rn.bf16x2.f32 r356,f2416,f2415;}
xor.b32  	r421,r379,r420;
add.s32 	r422,r421,r377;
shl.b32 	r423,r422,1;
add.s32 	r424,r160,r423;
st.shared.u32 	[r424],r356;
{ cvt.rn.bf16x2.f32 r357,f2418,f2417;}
xor.b32  	r425,r388,r420;
add.s32 	r426,r425,r386;
shl.b32 	r427,r426,1;
add.s32 	r428,r160,r427;
st.shared.u32 	[r428],r357;
add.s32 	r429,r376,40;
{ cvt.rn.bf16x2.f32 r358,f2420,f2419;}
xor.b32  	r430,r379,r429;
add.s32 	r431,r430,r377;
shl.b32 	r432,r431,1;
add.s32 	r433,r160,r432;
st.shared.u32 	[r433],r358;
{ cvt.rn.bf16x2.f32 r359,f2422,f2421;}
xor.b32  	r434,r388,r429;
add.s32 	r435,r434,r386;
shl.b32 	r436,r435,1;
add.s32 	r437,r160,r436;
st.shared.u32 	[r437],r359;
add.s32 	r438,r376,48;
{ cvt.rn.bf16x2.f32 r360,f2424,f2423;}
xor.b32  	r439,r379,r438;
add.s32 	r440,r439,r377;
shl.b32 	r441,r440,1;
add.s32 	r442,r160,r441;
st.shared.u32 	[r442],r360;
{ cvt.rn.bf16x2.f32 r361,f2426,f2425;}
xor.b32  	r443,r388,r438;
add.s32 	r444,r443,r386;
shl.b32 	r445,r444,1;
add.s32 	r446,r160,r445;
st.shared.u32 	[r446],r361;
add.s32 	r447,r376,56;
{ cvt.rn.bf16x2.f32 r362,f2428,f2427;}
xor.b32  	r448,r379,r447;
add.s32 	r449,r448,r377;
shl.b32 	r450,r449,1;
add.s32 	r451,r160,r450;
st.shared.u32 	[r451],r362;
{ cvt.rn.bf16x2.f32 r363,f2430,f2429;}
xor.b32  	r452,r388,r447;
add.s32 	r453,r452,r386;
shl.b32 	r454,r453,1;
add.s32 	r455,r160,r454;
st.shared.u32 	[r455],r363;
bar.sync 	0;
shr.u32 	r456,r1069,29;
add.s32 	r457,r1070,r456;
shr.s32 	r58,r457,3;
and.b32  	r458,r457,536870904;
sub.s32 	r459,r1070,r458;
shl.b32 	r59,r459,3;
shl.b32 	r461,r1068,6;
and.b32  	r462,r461,64;
add.s32 	r60,r24,r462;
cvt.s64.s32 	a7,r1061;
shl.b32 	r464,r1062,6;
cvt.u64.u32 	a141,r464;
cvt.s64.s32 	a142,r59;
add.s64 	a8,a142,a141;
and.b32  	r61,r58,7;
add.s32 	r465,r58,r462;
setp.ge.s32 	p27,r465,r1084;
@p27 bra 	$L__BB12_38;
add.s32 	r466,r60,r58;
cvt.s64.s32 	a143,r466;
mul.lo.s64 	a144,a143,a7;
add.s64 	a145,a8,a144;
shl.b32 	r467,r61,3;
xor.b32  	r468,r467,r59;
shl.b32 	r469,r58,6;
add.s32 	r470,r468,r469;
shl.b32 	r471,r470,1;
add.s32 	r473,r160,r471;
shl.b64 	a147,a145,1;
add.s64 	a148,a1,a147;
ld.shared.v4.u32 	{r474,r475,r476,r477},[r473];
st.global.v4.u32 	[a148],{r474,r475,r476,r477};
$L__BB12_38:
add.s32 	r62,r58,16;
add.s32 	r485,r62,r462;
setp.ge.s32 	p28,r485,r1084;
@p28 bra 	$L__BB12_40;
add.s32 	r486,r60,r62;
cvt.s64.s32 	a149,r486;
mul.lo.s64 	a150,a149,a7;
add.s64 	a151,a8,a150;
shl.b32 	r487,r61,3;
xor.b32  	r488,r487,r59;
shl.b32 	r489,r62,6;
add.s32 	r490,r488,r489;
shl.b32 	r491,r490,1;
add.s32 	r493,r160,r491;
shl.b64 	a153,a151,1;
add.s64 	a154,a1,a153;
ld.shared.v4.u32 	{r494,r495,r496,r497},[r493];
st.global.v4.u32 	[a154],{r494,r495,r496,r497};
$L__BB12_40:
add.s32 	r63,r58,32;
add.s32 	r505,r63,r462;
setp.ge.s32 	p29,r505,r1084;
@p29 bra 	$L__BB12_42;
add.s32 	r506,r60,r63;
cvt.s64.s32 	a155,r506;
mul.lo.s64 	a156,a155,a7;
add.s64 	a157,a8,a156;
shl.b32 	r507,r61,3;
xor.b32  	r508,r507,r59;
shl.b32 	r509,r63,6;
add.s32 	r510,r508,r509;
shl.b32 	r511,r510,1;
add.s32 	r513,r160,r511;
shl.b64 	a159,a157,1;
add.s64 	a160,a1,a159;
ld.shared.v4.u32 	{r514,r515,r516,r517},[r513];
st.global.v4.u32 	[a160],{r514,r515,r516,r517};
$L__BB12_42:
add.s32 	r64,r58,48;
add.s32 	r525,r64,r462;
setp.ge.s32 	p30,r525,r1084;
@p30 bra 	$L__BB12_94;
add.s32 	r526,r60,r64;
cvt.s64.s32 	a161,r526;
mul.lo.s64 	a162,a161,a7;
add.s64 	a163,a8,a162;
shl.b32 	r527,r61,3;
xor.b32  	r528,r527,r59;
shl.b32 	r529,r64,6;
add.s32 	r530,r528,r529;
shl.b32 	r531,r530,1;
add.s32 	r533,r160,r531;
shl.b64 	a165,a163,1;
add.s64 	a166,a1,a165;
ld.shared.v4.u32 	{r534,r535,r536,r537},[r533];
st.global.v4.u32 	[a166],{r534,r535,r536,r537};
$L__BB12_94:
ret;
}
.visible .entry _Z6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_(
.param .align 8 .b8 arg0[16],
.param .align 8 .b8 arg1[16],
.param .u64 arg2,
.param .u64 arg3,
.param .u64 arg4,
.param .u64 arg5,
.param .u64 arg6,
.param .u32 arg7,
.param .u32 arg8,
.param .u32 arg9,
.param .u32 arg10,
.param .u64 arg11,
.param .u64 arg12,
.param .u64 arg13
)
{
.reg .pred 	p<44>;
.reg .f32 	f<3753>;
.reg .b32 	r<612>;
.reg .b64 	a<222>;
.shared .align 8 .b8 _ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars[24];
ld.param.u64 	a14,[arg3];
ld.param.u64 	a15,[arg4];
ld.param.u64 	a16,[arg5];
ld.param.u32 	r58,[arg8];
ld.param.u32 	r59,[arg10];
ld.param.u64 	a12,[arg1];
ld.param.u64 	a10,[arg0];
mov.u32 	r602,%ctaid.x;
mov.u32 	r603,%ctaid.y;
shr.s32 	r60,r603,31;
shr.u32 	r61,r60,30;
add.s32 	r62,r603,r61;
and.b32  	r3,r62,-4;
add.s32 	r63,r3,4;
mov.u32 	r64,%nctaid.y;
setp.gt.u32 	p1,r63,r64;
@p1 bra 	$L__BB11_2;
sub.s32 	r69,r603,r3;
mov.u32 	r70,%nctaid.x;
mad.lo.s32 	r71,r69,r70,r602;
shr.s32 	r72,r71,31;
shr.u32 	r73,r72,30;
add.s32 	r74,r71,r73;
shr.s32 	r602,r74,2;
and.b32  	r75,r74,-4;
sub.s32 	r76,r71,r75;
add.s32 	r603,r76,r3;
$L__BB11_2:
mov.u32 	r8,%tid.x;
shr.s32 	r77,r8,31;
shr.u32 	r78,r77,27;
add.s32 	r79,r8,r78;
and.b32  	r80,r79,-32;
sub.s32 	r9,r8,r80;
shr.s32 	r81,r59,31;
shr.u32 	r82,r81,25;
add.s32 	r83,r59,r82;
shr.s32 	r10,r83,7;
shr.u32 	r84,r603,31;
add.s32 	r85,r603,r84;
shr.s32 	r86,r85,1;
div.s32 	r87,r86,r10;
mul.lo.s32 	r88,r87,r10;
sub.s32 	r89,r86,r88;
cvta.to.global.u64 	a18,a16;
mul.wide.s32 	a19,r87,12;
add.s64 	a20,a18,a19;
ld.global.u32 	r90,[a20+8];
mad.lo.s32 	r11,r90,r10,r89;
shr.s32 	r91,r58,31;
shr.u32 	r92,r91,25;
add.s32 	r93,r58,r92;
shr.s32 	r12,r93,7;
shr.u32 	r94,r602,31;
add.s32 	r95,r602,r94;
shr.s32 	r96,r95,1;
mad.lo.s32 	r13,r90,r12,r96;
ld.global.u32 	r14,[a20+4];
add.s32 	r97,r14,127;
shr.s32 	r98,r97,31;
shr.u32 	r99,r98,25;
add.s32 	r100,r97,r99;
shr.s32 	r15,r100,7;
shl.b32 	r101,r86,7;
and.b32  	r16,r97,127;
shr.u32 	r102,r8,31;
add.s32 	r103,r8,r102;
shr.s32 	r104,r103,1;
and.b32  	r105,r103,134217726;
sub.s32 	r106,r8,r105;
shl.b32 	r107,r106,5;
and.b32  	r17,r603,1;
shl.b32 	r108,r603,6;
and.b32  	r18,r108,64;
or.b32  	r19,r101,r18;
add.s32 	r109,r19,r104;
mul.wide.s32 	a21,r109,r58;
shl.b32 	r110,r602,6;
cvt.s64.s32 	a1,r110;
cvt.s64.s32 	a22,r107;
add.s64 	a23,a1,a22;
add.s64 	a24,a23,a21;
shl.b64 	a25,a24,2;
add.s64 	a17,a15,a25;
prefetch.global.L2 [a17];
setp.gt.s32 	p2,r8,2;
@p2 bra 	$L__BB11_4;
shl.b32 	r112,r8,3;
mov.u32 	r113,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r111,r113,r112;
mbarrier.init.shared::cta.b64 [r111],1;
$L__BB11_4:
bar.sync 	0;
setp.ne.s32 	p3,r8,0;
@p3 bra 	$L__BB11_8;
fence.proxy.async.shared::cta;
setp.lt.s32 	p4,r97,128;
@p4 bra 	$L__BB11_8;
cvt.u64.u32 	a4,r17;
and.b32  	r118,r95,-2;
sub.s32 	r119,r602,r118;
cvt.s64.s32 	a5,r119;
min.s32 	r20,r15,3;
mov.u32 	r604,0;
$L__BB11_7:
mad.lo.s32 	r128,r604,r10,r11;
mad.lo.s32 	r129,r604,r12,r13;
mul.wide.u32 	a28,r604,-1431655765;
shr.u64 	a29,a28,33;
cvt.u32.u64 	r130,a29;
mul.lo.s32 	r131,r130,3;
sub.s32 	r132,r604,r131;
shl.b32 	r133,r132,3;
mov.u32 	r134,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r127,r134,r133;
mov.u32 	r121,16896;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r127],r121;
mul.wide.s32 	a30,r128,2;
or.b64  	a31,a30,a4;
mul.lo.s64 	a32,a31,9216;
add.s64 	a26,a10,a32;
mov.u32 	r135,storage;
mad.lo.s32 	r122,r132,18432,r135;
mov.u32 	r126,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r122],[a26],r126,[r127];
mul.wide.s32 	a33,r129,2;
add.s64 	a34,a33,a5;
mul.lo.s64 	a35,a34,9216;
add.s64 	a27,a12,a35;
add.s32 	r125,r122,9216;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r125],[a27],r126,[r127];
add.s32 	r604,r604,1;
setp.lt.s32 	p5,r604,r20;
@p5 bra 	$L__BB11_7;
$L__BB11_8:
mov.u32 	r136,storage;
shr.u32 	r137,r136,4;
and.b32  	r138,r137,16383;
mov.u32 	r139,31;
mov.u32 	r140,0;
mov.u32 	r141,-1;
shfl.sync.idx.b32 	r142|p6,r138,r140,r139,r141;
or.b32  	r23,r142,65536;
shr.u32 	r144,r77,25;
add.s32 	r145,r8,r144;
and.b32  	r146,r145,-128;
sub.s32 	r147,r8,r146;
shr.s32 	r148,r147,31;
shr.u32 	r149,r148,27;
add.s32 	r150,r147,r149;
shr.s32 	r151,r150,5;
shl.b32 	r152,r151,4;
shr.s32 	r153,r9,31;
shr.u32 	r154,r153,30;
add.s32 	r155,r9,r154;
shr.s32 	r156,r155,2;
add.s32 	r24,r152,r156;
add.s32 	r25,r24,r18;
add.s32 	r157,r14,254;
setp.lt.u32 	p7,r157,255;
@p7 bra 	$L__BB11_61;
bra.uni 	$L__BB11_9;
$L__BB11_61:
mov.f32 	f3721,0f00000000;
mov.f32 	f3722,f3721;
mov.f32 	f3723,f3721;
mov.f32 	f3724,f3721;
mov.f32 	f3725,f3721;
mov.f32 	f3726,f3721;
mov.f32 	f3727,f3721;
mov.f32 	f3728,f3721;
mov.f32 	f3729,f3721;
mov.f32 	f3730,f3721;
mov.f32 	f3731,f3721;
mov.f32 	f3732,f3721;
mov.f32 	f3733,f3721;
mov.f32 	f3734,f3721;
mov.f32 	f3735,f3721;
mov.f32 	f3736,f3721;
mov.f32 	f3737,f3721;
mov.f32 	f3738,f3721;
mov.f32 	f3739,f3721;
mov.f32 	f3740,f3721;
mov.f32 	f3741,f3721;
mov.f32 	f3742,f3721;
mov.f32 	f3743,f3721;
mov.f32 	f3744,f3721;
mov.f32 	f3745,f3721;
mov.f32 	f3746,f3721;
mov.f32 	f3747,f3721;
mov.f32 	f3748,f3721;
mov.f32 	f3749,f3721;
mov.f32 	f3750,f3721;
mov.f32 	f3751,f3721;
mov.f32 	f3752,f3721;
bra.uni 	$L__BB11_62;
$L__BB11_9:
add.s32 	r26,r14,-1;
setp.lt.u32 	p8,r26,128;
@p8 bra 	$L__BB11_13;
bra.uni 	$L__BB11_10;
$L__BB11_13:
mov.u32 	r173,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
$L__BB11_14:
mov.u32 	r174,0;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r173],r174; selp.b32 r172,1,0,p;}
setp.eq.s32 	p10,r172,0;
@p10 bra 	$L__BB11_14;
wgmma.fence.sync.aligned;
cvt.u64.u32 	a54,r23;
or.b64  	a52,a54,4611686293305294848;
add.s32 	r176,r23,576;
cvt.u64.u32 	a55,r176;
or.b64  	a53,a55,4611686293305294848;
mov.f32 	f3720,0f00000000;
mov.f32 	f3719,f3720;
mov.f32 	f3718,f3720;
mov.f32 	f3717,f3720;
mov.f32 	f3716,f3720;
mov.f32 	f3715,f3720;
mov.f32 	f3714,f3720;
mov.f32 	f3713,f3720;
mov.f32 	f3712,f3720;
mov.f32 	f3711,f3720;
mov.f32 	f3710,f3720;
mov.f32 	f3709,f3720;
mov.f32 	f3708,f3720;
mov.f32 	f3707,f3720;
mov.f32 	f3706,f3720;
mov.f32 	f3705,f3720;
mov.f32 	f3704,f3720;
mov.f32 	f3703,f3720;
mov.f32 	f3702,f3720;
mov.f32 	f3701,f3720;
mov.f32 	f3700,f3720;
mov.f32 	f3699,f3720;
mov.f32 	f3698,f3720;
mov.f32 	f3697,f3720;
mov.f32 	f3696,f3720;
mov.f32 	f3695,f3720;
mov.f32 	f3694,f3720;
mov.f32 	f3693,f3720;
mov.f32 	f3692,f3720;
mov.f32 	f3691,f3720;
mov.f32 	f3690,f3720;
mov.f32 	f3689,f3720;
{.reg .pred p;setp.ne.u32 p,r174,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a52,a53,p,1,1;}
setp.lt.u32 	p11,r16,32;
@p11 bra 	$L__BB11_17;
add.s32 	r178,r23,2;
cvt.u64.u32 	a58,r178;
or.b64  	a56,a58,4611686293305294848;
add.s32 	r179,r23,578;
cvt.u64.u32 	a59,r179;
or.b64  	a57,a59,4611686293305294848;
mov.u32 	r177,1;
{.reg .pred p;setp.ne.u32 p,r177,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a56,a57,p,1,1;}
$L__BB11_17:
setp.lt.u32 	p12,r16,64;
@p12 bra 	$L__BB11_19;
add.s32 	r181,r23,4;
cvt.u64.u32 	a62,r181;
or.b64  	a60,a62,4611686293305294848;
add.s32 	r182,r23,580;
cvt.u64.u32 	a63,r182;
or.b64  	a61,a63,4611686293305294848;
mov.u32 	r180,1;
{.reg .pred p;setp.ne.u32 p,r180,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a60,a61,p,1,1;}
$L__BB11_19:
setp.lt.u32 	p13,r16,96;
@p13 bra 	$L__BB11_21;
add.s32 	r184,r23,6;
cvt.u64.u32 	a66,r184;
or.b64  	a64,a66,4611686293305294848;
add.s32 	r185,r23,582;
cvt.u64.u32 	a67,r185;
or.b64  	a65,a67,4611686293305294848;
mov.u32 	r183,1;
{.reg .pred p;setp.ne.u32 p,r183,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a64,a65,p,1,1;}
$L__BB11_21:
wgmma.commit_group.sync.aligned;
bra.uni 	$L__BB11_22;
$L__BB11_10:
mov.u32 	r159,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
$L__BB11_11:
mov.u32 	r160,0;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r159],r160; selp.b32 r158,1,0,p;}
setp.eq.s32 	p9,r158,0;
@p9 bra 	$L__BB11_11;
wgmma.fence.sync.aligned;
cvt.u64.u32 	a44,r23;
or.b64  	a36,a44,4611686293305294848;
add.s32 	r165,r23,576;
cvt.u64.u32 	a45,r165;
or.b64  	a37,a45,4611686293305294848;
mov.f32 	f3720,0f00000000;
mov.f32 	f3719,f3720;
mov.f32 	f3718,f3720;
mov.f32 	f3717,f3720;
mov.f32 	f3716,f3720;
mov.f32 	f3715,f3720;
mov.f32 	f3714,f3720;
mov.f32 	f3713,f3720;
mov.f32 	f3712,f3720;
mov.f32 	f3711,f3720;
mov.f32 	f3710,f3720;
mov.f32 	f3709,f3720;
mov.f32 	f3708,f3720;
mov.f32 	f3707,f3720;
mov.f32 	f3706,f3720;
mov.f32 	f3705,f3720;
mov.f32 	f3704,f3720;
mov.f32 	f3703,f3720;
mov.f32 	f3702,f3720;
mov.f32 	f3701,f3720;
mov.f32 	f3700,f3720;
mov.f32 	f3699,f3720;
mov.f32 	f3698,f3720;
mov.f32 	f3697,f3720;
mov.f32 	f3696,f3720;
mov.f32 	f3695,f3720;
mov.f32 	f3694,f3720;
mov.f32 	f3693,f3720;
mov.f32 	f3692,f3720;
mov.f32 	f3691,f3720;
mov.f32 	f3690,f3720;
mov.f32 	f3689,f3720;
{.reg .pred p;setp.ne.u32 p,r160,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a36,a37,p,1,1;}
add.s32 	r166,r23,2;
cvt.u64.u32 	a46,r166;
or.b64  	a38,a46,4611686293305294848;
add.s32 	r167,r23,578;
cvt.u64.u32 	a47,r167;
or.b64  	a39,a47,4611686293305294848;
mov.u32 	r164,1;
{.reg .pred p;setp.ne.u32 p,r164,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a38,a39,p,1,1;}
add.s32 	r168,r23,4;
cvt.u64.u32 	a48,r168;
or.b64  	a40,a48,4611686293305294848;
add.s32 	r169,r23,580;
cvt.u64.u32 	a49,r169;
or.b64  	a41,a49,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r164,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a40,a41,p,1,1;}
add.s32 	r170,r23,6;
cvt.u64.u32 	a50,r170;
or.b64  	a42,a50,4611686293305294848;
add.s32 	r171,r23,582;
cvt.u64.u32 	a51,r171;
or.b64  	a43,a51,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r164,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a42,a43,p,1,1;}
wgmma.commit_group.sync.aligned;
$L__BB11_22:
@p8 bra 	$L__BB11_57;
bra.uni 	$L__BB11_23;
$L__BB11_57:
mov.u32 	r607,0;
mov.f32 	f3657,0f00000000;
mov.f32 	f3658,f3657;
mov.f32 	f3659,f3657;
mov.f32 	f3660,f3657;
mov.f32 	f3661,f3657;
mov.f32 	f3662,f3657;
mov.f32 	f3663,f3657;
mov.f32 	f3664,f3657;
mov.f32 	f3665,f3657;
mov.f32 	f3666,f3657;
mov.f32 	f3667,f3657;
mov.f32 	f3668,f3657;
mov.f32 	f3669,f3657;
mov.f32 	f3670,f3657;
mov.f32 	f3671,f3657;
mov.f32 	f3672,f3657;
mov.f32 	f3673,f3657;
mov.f32 	f3674,f3657;
mov.f32 	f3675,f3657;
mov.f32 	f3676,f3657;
mov.f32 	f3677,f3657;
mov.f32 	f3678,f3657;
mov.f32 	f3679,f3657;
mov.f32 	f3680,f3657;
mov.f32 	f3681,f3657;
mov.f32 	f3682,f3657;
mov.f32 	f3683,f3657;
mov.f32 	f3684,f3657;
mov.f32 	f3685,f3657;
mov.f32 	f3686,f3657;
mov.f32 	f3687,f3657;
mov.f32 	f3688,f3657;
bra.uni 	$L__BB11_58;
$L__BB11_23:
shr.s32 	r188,r25,31;
shr.u32 	r189,r188,26;
add.s32 	r190,r25,r189;
and.b32  	r191,r190,-64;
sub.s32 	r27,r25,r191;
and.b32  	r195,r155,2147483644;
sub.s32 	r196,r9,r195;
shl.b32 	r28,r196,1;
mov.u32 	r605,1;
cvt.u64.u32 	a6,r17;
and.b32  	r199,r95,-2;
sub.s32 	r200,r602,r199;
cvt.s64.s32 	a7,r200;
mov.u32 	r607,0;
mov.f32 	f3657,0f00000000;
mov.f32 	f3658,f3657;
mov.f32 	f3659,f3657;
mov.f32 	f3660,f3657;
mov.f32 	f3661,f3657;
mov.f32 	f3662,f3657;
mov.f32 	f3663,f3657;
mov.f32 	f3664,f3657;
mov.f32 	f3665,f3657;
mov.f32 	f3666,f3657;
mov.f32 	f3667,f3657;
mov.f32 	f3668,f3657;
mov.f32 	f3669,f3657;
mov.f32 	f3670,f3657;
mov.f32 	f3671,f3657;
mov.f32 	f3672,f3657;
mov.f32 	f3673,f3657;
mov.f32 	f3674,f3657;
mov.f32 	f3675,f3657;
mov.f32 	f3676,f3657;
mov.f32 	f3677,f3657;
mov.f32 	f3678,f3657;
mov.f32 	f3679,f3657;
mov.f32 	f3680,f3657;
mov.f32 	f3681,f3657;
mov.f32 	f3682,f3657;
mov.f32 	f3683,f3657;
mov.f32 	f3684,f3657;
mov.f32 	f3685,f3657;
mov.f32 	f3686,f3657;
mov.f32 	f3687,f3657;
mov.f32 	f3688,f3657;
mov.f32 	f3433,f3657;
mov.f32 	f3434,f3657;
mov.f32 	f3435,f3657;
mov.f32 	f3436,f3657;
mov.f32 	f3437,f3657;
mov.f32 	f3438,f3657;
mov.f32 	f3439,f3657;
mov.f32 	f3440,f3657;
mov.f32 	f3441,f3657;
mov.f32 	f3442,f3657;
mov.f32 	f3443,f3657;
mov.f32 	f3444,f3657;
mov.f32 	f3445,f3657;
mov.f32 	f3446,f3657;
mov.f32 	f3447,f3657;
mov.f32 	f3448,f3657;
mov.f32 	f3449,f3657;
mov.f32 	f3450,f3657;
mov.f32 	f3451,f3657;
mov.f32 	f3452,f3657;
mov.f32 	f3453,f3657;
mov.f32 	f3454,f3657;
mov.f32 	f3455,f3657;
mov.f32 	f3456,f3657;
mov.f32 	f3457,f3657;
mov.f32 	f3458,f3657;
mov.f32 	f3459,f3657;
mov.f32 	f3460,f3657;
mov.f32 	f3461,f3657;
mov.f32 	f3462,f3657;
mov.f32 	f3463,f3657;
mov.f32 	f3464,f3657;
$L__BB11_24:
add.s32 	r201,r607,2;
setp.eq.s32 	p15,r201,r15;
mul.wide.u32 	a68,r605,-1431655765;
shr.u64 	a69,a68,33;
cvt.u32.u64 	r202,a69;
and.b32  	r31,r202,1;
mul.lo.s32 	r203,r202,3;
sub.s32 	r32,r605,r203;
shl.b32 	r204,r32,3;
mov.u32 	r205,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r33,r205,r204;
@p15 bra 	$L__BB11_27;
bra.uni 	$L__BB11_25;
$L__BB11_27:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r33],r31; selp.b32 r221,1,0,p;}
setp.eq.s32 	p17,r221,0;
@p17 bra 	$L__BB11_27;
setp.lt.u32 	p18,r16,32;
wgmma.fence.sync.aligned;
mad.lo.s32 	r34,r32,1152,r23;
add.s32 	r225,r34,576;
cvt.u64.u32 	a88,r34;
or.b64  	a86,a88,4611686293305294848;
cvt.u64.u32 	a89,r225;
or.b64  	a87,a89,4611686293305294848;
mov.u32 	r224,0;
{.reg .pred p;setp.ne.u32 p,r224,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a86,a87,p,1,1;}
@p18 bra 	$L__BB11_30;
add.s32 	r227,r34,2;
cvt.u64.u32 	a92,r227;
or.b64  	a90,a92,4611686293305294848;
add.s32 	r228,r34,578;
cvt.u64.u32 	a93,r228;
or.b64  	a91,a93,4611686293305294848;
mov.u32 	r226,1;
{.reg .pred p;setp.ne.u32 p,r226,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a90,a91,p,1,1;}
$L__BB11_30:
setp.lt.u32 	p19,r16,64;
@p19 bra 	$L__BB11_32;
add.s32 	r230,r34,4;
cvt.u64.u32 	a96,r230;
or.b64  	a94,a96,4611686293305294848;
add.s32 	r231,r34,580;
cvt.u64.u32 	a97,r231;
or.b64  	a95,a97,4611686293305294848;
mov.u32 	r229,1;
{.reg .pred p;setp.ne.u32 p,r229,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a94,a95,p,1,1;}
$L__BB11_32:
setp.lt.u32 	p20,r16,96;
@p20 bra 	$L__BB11_34;
add.s32 	r233,r34,6;
cvt.u64.u32 	a100,r233;
or.b64  	a98,a100,4611686293305294848;
add.s32 	r234,r34,582;
cvt.u64.u32 	a101,r234;
or.b64  	a99,a101,4611686293305294848;
mov.u32 	r232,1;
{.reg .pred p;setp.ne.u32 p,r232,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a98,a99,p,1,1;}
$L__BB11_34:
wgmma.commit_group.sync.aligned;
bra.uni 	$L__BB11_35;
$L__BB11_25:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r33],r31; selp.b32 r206,1,0,p;}
setp.eq.s32 	p16,r206,0;
@p16 bra 	$L__BB11_25;
wgmma.fence.sync.aligned;
mad.lo.s32 	r213,r32,1152,r23;
add.s32 	r214,r213,576;
cvt.u64.u32 	a78,r213;
or.b64  	a70,a78,4611686293305294848;
cvt.u64.u32 	a79,r214;
or.b64  	a71,a79,4611686293305294848;
mov.u32 	r209,0;
{.reg .pred p;setp.ne.u32 p,r209,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a70,a71,p,1,1;}
add.s32 	r215,r213,2;
cvt.u64.u32 	a80,r215;
or.b64  	a72,a80,4611686293305294848;
add.s32 	r216,r213,578;
cvt.u64.u32 	a81,r216;
or.b64  	a73,a81,4611686293305294848;
mov.u32 	r212,1;
{.reg .pred p;setp.ne.u32 p,r212,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a72,a73,p,1,1;}
add.s32 	r217,r213,4;
cvt.u64.u32 	a82,r217;
or.b64  	a74,a82,4611686293305294848;
add.s32 	r218,r213,580;
cvt.u64.u32 	a83,r218;
or.b64  	a75,a83,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r212,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a74,a75,p,1,1;}
add.s32 	r219,r213,6;
cvt.u64.u32 	a84,r219;
or.b64  	a76,a84,4611686293305294848;
add.s32 	r220,r213,582;
cvt.u64.u32 	a85,r220;
or.b64  	a77,a85,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r212,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3464,f3463,f3462,f3461,f3460,f3459,f3458,f3457,f3456,f3455,f3454,f3453,f3452,f3451,f3450,f3449,f3448,f3447,f3446,f3445,f3444,f3443,f3442,f3441,f3440,f3439,f3438,f3437,f3436,f3435,f3434,f3433},a76,a77,p,1,1;}
wgmma.commit_group.sync.aligned;
$L__BB11_35:
wgmma.wait_group.sync.aligned 1;
mul.wide.u32 	a102,r607,-1431655765;
shr.u64 	a103,a102,33;
cvt.u32.u64 	r235,a103;
mul.lo.s32 	r236,r235,3;
sub.s32 	r237,r607,r236;
mad.lo.s32 	r239,r237,18432,r136;
shl.b32 	r240,r27,2;
add.s32 	r241,r239,r240;
shl.b32 	r242,r28,2;
add.s32 	r243,r239,r242;
ld.shared.v2.f32 	{f2273,f2274},[r243+17408];
ld.shared.f32 	f2277,[r241+8192];
mul.f32 	f2278,f2277,f2273;
fma.rn.f32 	f673,f3720,f2278,f3688;
mul.f32 	f2279,f2277,f2274;
fma.rn.f32 	f674,f3719,f2279,f3687;
ld.shared.f32 	f2280,[r241+8224];
mul.f32 	f2281,f2280,f2273;
fma.rn.f32 	f675,f3718,f2281,f3686;
mul.f32 	f2282,f2280,f2274;
fma.rn.f32 	f676,f3717,f2282,f3685;
ld.shared.v2.f32 	{f2283,f2284},[r243+17440];
mul.f32 	f2287,f2277,f2283;
fma.rn.f32 	f677,f3716,f2287,f3684;
mul.f32 	f2288,f2277,f2284;
fma.rn.f32 	f678,f3715,f2288,f3683;
mul.f32 	f2289,f2280,f2283;
fma.rn.f32 	f679,f3714,f2289,f3682;
mul.f32 	f2290,f2280,f2284;
fma.rn.f32 	f680,f3713,f2290,f3681;
ld.shared.v2.f32 	{f2291,f2292},[r243+17472];
mul.f32 	f2295,f2277,f2291;
fma.rn.f32 	f681,f3712,f2295,f3680;
mul.f32 	f2296,f2277,f2292;
fma.rn.f32 	f682,f3711,f2296,f3679;
mul.f32 	f2297,f2280,f2291;
fma.rn.f32 	f683,f3710,f2297,f3678;
mul.f32 	f2298,f2280,f2292;
fma.rn.f32 	f684,f3709,f2298,f3677;
ld.shared.v2.f32 	{f2299,f2300},[r243+17504];
mul.f32 	f2303,f2277,f2299;
fma.rn.f32 	f685,f3708,f2303,f3676;
mul.f32 	f2304,f2277,f2300;
fma.rn.f32 	f686,f3707,f2304,f3675;
mul.f32 	f2305,f2280,f2299;
fma.rn.f32 	f687,f3706,f2305,f3674;
mul.f32 	f2306,f2280,f2300;
fma.rn.f32 	f688,f3705,f2306,f3673;
ld.shared.v2.f32 	{f2307,f2308},[r243+17536];
mul.f32 	f2311,f2277,f2307;
fma.rn.f32 	f689,f3704,f2311,f3672;
mul.f32 	f2312,f2277,f2308;
fma.rn.f32 	f690,f3703,f2312,f3671;
mul.f32 	f2313,f2280,f2307;
fma.rn.f32 	f691,f3702,f2313,f3670;
mul.f32 	f2314,f2280,f2308;
fma.rn.f32 	f692,f3701,f2314,f3669;
ld.shared.v2.f32 	{f2315,f2316},[r243+17568];
mul.f32 	f2319,f2277,f2315;
fma.rn.f32 	f693,f3700,f2319,f3668;
mul.f32 	f2320,f2277,f2316;
fma.rn.f32 	f694,f3699,f2320,f3667;
mul.f32 	f2321,f2280,f2315;
fma.rn.f32 	f695,f3698,f2321,f3666;
mul.f32 	f2322,f2280,f2316;
fma.rn.f32 	f696,f3697,f2322,f3665;
ld.shared.v2.f32 	{f2323,f2324},[r243+17600];
mul.f32 	f2327,f2277,f2323;
fma.rn.f32 	f697,f3696,f2327,f3664;
mul.f32 	f2328,f2277,f2324;
fma.rn.f32 	f698,f3695,f2328,f3663;
mul.f32 	f2329,f2280,f2323;
fma.rn.f32 	f699,f3694,f2329,f3662;
mul.f32 	f2330,f2280,f2324;
fma.rn.f32 	f700,f3693,f2330,f3661;
ld.shared.v2.f32 	{f2331,f2332},[r243+17632];
mul.f32 	f2335,f2277,f2331;
fma.rn.f32 	f701,f3692,f2335,f3660;
mul.f32 	f2336,f2277,f2332;
fma.rn.f32 	f702,f3691,f2336,f3659;
mul.f32 	f2337,f2280,f2331;
fma.rn.f32 	f703,f3690,f2337,f3658;
mul.f32 	f2338,f2280,f2332;
fma.rn.f32 	f704,f3689,f2338,f3657;
add.s32 	r35,r607,3;
setp.ge.s32 	p21,r35,r15;
@p21 bra 	$L__BB11_38;
mov.u32 	r244,%tid.x;
setp.ne.s32 	p22,r244,0;
bar.sync 	0;
@p22 bra 	$L__BB11_38;
mov.u32 	r596,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r595,r607,3;
mul.wide.u32 	a106,r595,-1431655765;
shr.u64 	a107,a106,33;
cvt.u32.u64 	r253,a107;
mul.lo.s32 	r254,r253,3;
sub.s32 	r255,r595,r254;
mad.lo.s32 	r256,r595,r10,r11;
mad.lo.s32 	r257,r595,r12,r13;
shl.b32 	r258,r255,3;
add.s32 	r252,r596,r258;
mov.u32 	r246,16896;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r252],r246;
mul.wide.s32 	a108,r256,2;
or.b64  	a109,a108,a6;
mul.lo.s64 	a110,a109,9216;
add.s64 	a104,a10,a110;
mad.lo.s32 	r247,r255,18432,r136;
mov.u32 	r251,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r247],[a104],r251,[r252];
mul.wide.s32 	a111,r257,2;
add.s64 	a112,a111,a7;
mul.lo.s64 	a113,a112,9216;
add.s64 	a105,a12,a113;
add.s32 	r250,r247,9216;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r250],[a105],r251,[r252];
$L__BB11_38:
add.s32 	r601,r607,2;
setp.eq.s32 	p43,r601,r15;
mad.lo.s32 	r264,r32,18432,r136;
add.s32 	r265,r264,r240;
add.s32 	r267,r264,r242;
@p43 bra 	$L__BB11_54;
add.s32 	r577,r607,3;
mov.u32 	r576,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r575,r607,2;
setp.eq.s32 	p24,r577,r15;
mul.wide.u32 	a114,r575,-1431655765;
shr.u64 	a115,a114,33;
cvt.u32.u64 	r269,a115;
mul.lo.s32 	r270,r269,3;
sub.s32 	r38,r575,r270;
and.b32  	r39,r269,1;
shl.b32 	r271,r38,3;
add.s32 	r40,r576,r271;
@p24 bra 	$L__BB11_42;
bra.uni 	$L__BB11_40;
$L__BB11_42:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r40],r39; selp.b32 r288,1,0,p;}
setp.eq.s32 	p26,r288,0;
@p26 bra 	$L__BB11_42;
setp.lt.u32 	p27,r16,32;
wgmma.fence.sync.aligned;
mad.lo.s32 	r41,r38,1152,r23;
add.s32 	r292,r41,576;
cvt.u64.u32 	a134,r41;
or.b64  	a132,a134,4611686293305294848;
cvt.u64.u32 	a135,r292;
or.b64  	a133,a135,4611686293305294848;
mov.u32 	r291,0;
{.reg .pred p;setp.ne.u32 p,r291,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a132,a133,p,1,1;}
@p27 bra 	$L__BB11_45;
add.s32 	r294,r41,2;
cvt.u64.u32 	a138,r294;
or.b64  	a136,a138,4611686293305294848;
add.s32 	r295,r41,578;
cvt.u64.u32 	a139,r295;
or.b64  	a137,a139,4611686293305294848;
mov.u32 	r293,1;
{.reg .pred p;setp.ne.u32 p,r293,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a136,a137,p,1,1;}
$L__BB11_45:
setp.lt.u32 	p28,r16,64;
@p28 bra 	$L__BB11_47;
add.s32 	r297,r41,4;
cvt.u64.u32 	a142,r297;
or.b64  	a140,a142,4611686293305294848;
add.s32 	r298,r41,580;
cvt.u64.u32 	a143,r298;
or.b64  	a141,a143,4611686293305294848;
mov.u32 	r296,1;
{.reg .pred p;setp.ne.u32 p,r296,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a140,a141,p,1,1;}
$L__BB11_47:
setp.lt.u32 	p29,r16,96;
@p29 bra 	$L__BB11_49;
add.s32 	r300,r41,6;
cvt.u64.u32 	a146,r300;
or.b64  	a144,a146,4611686293305294848;
add.s32 	r301,r41,582;
cvt.u64.u32 	a147,r301;
or.b64  	a145,a147,4611686293305294848;
mov.u32 	r299,1;
{.reg .pred p;setp.ne.u32 p,r299,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a144,a145,p,1,1;}
$L__BB11_49:
wgmma.commit_group.sync.aligned;
bra.uni 	$L__BB11_50;
$L__BB11_40:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r40],r39; selp.b32 r273,1,0,p;}
setp.eq.s32 	p25,r273,0;
@p25 bra 	$L__BB11_40;
wgmma.fence.sync.aligned;
mad.lo.s32 	r280,r38,1152,r23;
add.s32 	r281,r280,576;
cvt.u64.u32 	a124,r280;
or.b64  	a116,a124,4611686293305294848;
cvt.u64.u32 	a125,r281;
or.b64  	a117,a125,4611686293305294848;
mov.u32 	r276,0;
{.reg .pred p;setp.ne.u32 p,r276,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a116,a117,p,1,1;}
add.s32 	r282,r280,2;
cvt.u64.u32 	a126,r282;
or.b64  	a118,a126,4611686293305294848;
add.s32 	r283,r280,578;
cvt.u64.u32 	a127,r283;
or.b64  	a119,a127,4611686293305294848;
mov.u32 	r279,1;
{.reg .pred p;setp.ne.u32 p,r279,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a118,a119,p,1,1;}
add.s32 	r284,r280,4;
cvt.u64.u32 	a128,r284;
or.b64  	a120,a128,4611686293305294848;
add.s32 	r285,r280,580;
cvt.u64.u32 	a129,r285;
or.b64  	a121,a129,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r279,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a120,a121,p,1,1;}
add.s32 	r286,r280,6;
cvt.u64.u32 	a130,r286;
or.b64  	a122,a130,4611686293305294848;
add.s32 	r287,r280,582;
cvt.u64.u32 	a131,r287;
or.b64  	a123,a131,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r279,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f3720,f3719,f3718,f3717,f3716,f3715,f3714,f3713,f3712,f3711,f3710,f3709,f3708,f3707,f3706,f3705,f3704,f3703,f3702,f3701,f3700,f3699,f3698,f3697,f3696,f3695,f3694,f3693,f3692,f3691,f3690,f3689},a122,a123,p,1,1;}
wgmma.commit_group.sync.aligned;
$L__BB11_50:
wgmma.wait_group.sync.aligned 1;
add.s32 	r553,r267,17408;
ld.shared.v2.f32 	{f2851,f2852},[r553];
add.s32 	r554,r265,8192;
ld.shared.f32 	f2855,[r554];
mul.f32 	f2856,f2855,f2851;
fma.rn.f32 	f3688,f3464,f2856,f673;
mul.f32 	f2857,f2855,f2852;
fma.rn.f32 	f3687,f3463,f2857,f674;
add.s32 	r555,r265,8192;
ld.shared.f32 	f2858,[r555+32];
mul.f32 	f2859,f2858,f2851;
fma.rn.f32 	f3686,f3462,f2859,f675;
mul.f32 	f2860,f2858,f2852;
fma.rn.f32 	f3685,f3461,f2860,f676;
add.s32 	r556,r267,17408;
ld.shared.v2.f32 	{f2861,f2862},[r556+32];
mul.f32 	f2865,f2855,f2861;
fma.rn.f32 	f3684,f3460,f2865,f677;
mul.f32 	f2866,f2855,f2862;
fma.rn.f32 	f3683,f3459,f2866,f678;
mul.f32 	f2867,f2858,f2861;
fma.rn.f32 	f3682,f3458,f2867,f679;
mul.f32 	f2868,f2858,f2862;
fma.rn.f32 	f3681,f3457,f2868,f680;
add.s32 	r557,r267,17408;
ld.shared.v2.f32 	{f2869,f2870},[r557+64];
mul.f32 	f2873,f2855,f2869;
fma.rn.f32 	f3680,f3456,f2873,f681;
mul.f32 	f2874,f2855,f2870;
fma.rn.f32 	f3679,f3455,f2874,f682;
mul.f32 	f2875,f2858,f2869;
fma.rn.f32 	f3678,f3454,f2875,f683;
mul.f32 	f2876,f2858,f2870;
fma.rn.f32 	f3677,f3453,f2876,f684;
add.s32 	r558,r267,17408;
ld.shared.v2.f32 	{f2877,f2878},[r558+96];
mul.f32 	f2881,f2855,f2877;
fma.rn.f32 	f3676,f3452,f2881,f685;
mul.f32 	f2882,f2855,f2878;
fma.rn.f32 	f3675,f3451,f2882,f686;
mul.f32 	f2883,f2858,f2877;
fma.rn.f32 	f3674,f3450,f2883,f687;
mul.f32 	f2884,f2858,f2878;
fma.rn.f32 	f3673,f3449,f2884,f688;
add.s32 	r559,r267,17408;
ld.shared.v2.f32 	{f2885,f2886},[r559+128];
mul.f32 	f2889,f2855,f2885;
fma.rn.f32 	f3672,f3448,f2889,f689;
mul.f32 	f2890,f2855,f2886;
fma.rn.f32 	f3671,f3447,f2890,f690;
mul.f32 	f2891,f2858,f2885;
fma.rn.f32 	f3670,f3446,f2891,f691;
mul.f32 	f2892,f2858,f2886;
fma.rn.f32 	f3669,f3445,f2892,f692;
add.s32 	r560,r267,17408;
ld.shared.v2.f32 	{f2893,f2894},[r560+160];
mul.f32 	f2897,f2855,f2893;
fma.rn.f32 	f3668,f3444,f2897,f693;
mul.f32 	f2898,f2855,f2894;
fma.rn.f32 	f3667,f3443,f2898,f694;
mul.f32 	f2899,f2858,f2893;
fma.rn.f32 	f3666,f3442,f2899,f695;
mul.f32 	f2900,f2858,f2894;
fma.rn.f32 	f3665,f3441,f2900,f696;
add.s32 	r561,r267,17408;
ld.shared.v2.f32 	{f2901,f2902},[r561+192];
mul.f32 	f2905,f2855,f2901;
fma.rn.f32 	f3664,f3440,f2905,f697;
mul.f32 	f2906,f2855,f2902;
fma.rn.f32 	f3663,f3439,f2906,f698;
mul.f32 	f2907,f2858,f2901;
fma.rn.f32 	f3662,f3438,f2907,f699;
mul.f32 	f2908,f2858,f2902;
fma.rn.f32 	f3661,f3437,f2908,f700;
add.s32 	r562,r267,17408;
ld.shared.v2.f32 	{f2909,f2910},[r562+224];
mul.f32 	f2913,f2855,f2909;
fma.rn.f32 	f3660,f3436,f2913,f701;
mul.f32 	f2914,f2855,f2910;
fma.rn.f32 	f3659,f3435,f2914,f702;
mul.f32 	f2915,f2858,f2909;
fma.rn.f32 	f3658,f3434,f2915,f703;
mul.f32 	f2916,f2858,f2910;
fma.rn.f32 	f3657,f3433,f2916,f704;
add.s32 	r42,r607,4;
setp.ge.s32 	p30,r42,r15;
@p30 bra 	$L__BB11_53;
mov.u32 	r302,%tid.x;
setp.ne.s32 	p31,r302,0;
bar.sync 	0;
@p31 bra 	$L__BB11_53;
mov.u32 	r600,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a150,r42,-1431655765;
shr.u64 	a151,a150,33;
cvt.u32.u64 	r311,a151;
mul.lo.s32 	r312,r311,3;
sub.s32 	r313,r42,r312;
mad.lo.s32 	r314,r42,r10,r11;
mad.lo.s32 	r315,r42,r12,r13;
shl.b32 	r316,r313,3;
add.s32 	r310,r600,r316;
mov.u32 	r304,16896;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r310],r304;
mul.wide.s32 	a152,r314,2;
or.b64  	a153,a152,a6;
mul.lo.s64 	a154,a153,9216;
add.s64 	a148,a10,a154;
mad.lo.s32 	r305,r313,18432,r136;
mov.u32 	r309,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r305],[a148],r309,[r310];
mul.wide.s32 	a155,r315,2;
add.s64 	a156,a155,a7;
mul.lo.s64 	a157,a156,9216;
add.s64 	a149,a12,a157;
add.s32 	r308,r305,9216;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r308],[a149],r309,[r310];
$L__BB11_53:
add.s32 	r605,r607,3;
setp.eq.s32 	p42,r605,r15;
add.s32 	r607,r607,2;
@p42 bra 	$L__BB11_58;
bra.uni 	$L__BB11_24;
$L__BB11_58:
and.b32  	r340,r155,536870908;
sub.s32 	r341,r9,r340;
wgmma.wait_group.sync.aligned 0;
mul.wide.u32 	a168,r607,-1431655765;
shr.u64 	a169,a168,33;
cvt.u32.u64 	r342,a169;
mul.lo.s32 	r343,r342,3;
sub.s32 	r344,r607,r343;
mad.lo.s32 	r346,r344,18432,r136;
shr.s32 	r347,r25,31;
shr.u32 	r348,r347,26;
add.s32 	r349,r25,r348;
and.b32  	r350,r349,1073741760;
sub.s32 	r351,r25,r350;
shl.b32 	r352,r351,2;
add.s32 	r353,r346,r352;
shl.b32 	r354,r341,3;
add.s32 	r355,r346,r354;
ld.shared.f32 	f3015,[r355+17408];
ld.shared.f32 	f3016,[r353+8192];
mul.f32 	f3017,f3016,f3015;
fma.rn.f32 	f3752,f3720,f3017,f3688;
ld.shared.f32 	f3018,[r355+17412];
mul.f32 	f3019,f3016,f3018;
fma.rn.f32 	f3751,f3719,f3019,f3687;
ld.shared.f32 	f3020,[r353+8224];
mul.f32 	f3021,f3020,f3015;
fma.rn.f32 	f3750,f3718,f3021,f3686;
mul.f32 	f3022,f3020,f3018;
fma.rn.f32 	f3749,f3717,f3022,f3685;
ld.shared.f32 	f3023,[r355+17440];
mul.f32 	f3024,f3016,f3023;
fma.rn.f32 	f3748,f3716,f3024,f3684;
ld.shared.f32 	f3025,[r355+17444];
mul.f32 	f3026,f3016,f3025;
fma.rn.f32 	f3747,f3715,f3026,f3683;
mul.f32 	f3027,f3020,f3023;
fma.rn.f32 	f3746,f3714,f3027,f3682;
mul.f32 	f3028,f3020,f3025;
fma.rn.f32 	f3745,f3713,f3028,f3681;
ld.shared.f32 	f3029,[r355+17472];
mul.f32 	f3030,f3016,f3029;
fma.rn.f32 	f3744,f3712,f3030,f3680;
ld.shared.f32 	f3031,[r355+17476];
mul.f32 	f3032,f3016,f3031;
fma.rn.f32 	f3743,f3711,f3032,f3679;
mul.f32 	f3033,f3020,f3029;
fma.rn.f32 	f3742,f3710,f3033,f3678;
mul.f32 	f3034,f3020,f3031;
fma.rn.f32 	f3741,f3709,f3034,f3677;
ld.shared.f32 	f3035,[r355+17504];
mul.f32 	f3036,f3016,f3035;
fma.rn.f32 	f3740,f3708,f3036,f3676;
ld.shared.f32 	f3037,[r355+17508];
mul.f32 	f3038,f3016,f3037;
fma.rn.f32 	f3739,f3707,f3038,f3675;
mul.f32 	f3039,f3020,f3035;
fma.rn.f32 	f3738,f3706,f3039,f3674;
mul.f32 	f3040,f3020,f3037;
fma.rn.f32 	f3737,f3705,f3040,f3673;
ld.shared.f32 	f3041,[r355+17536];
mul.f32 	f3042,f3016,f3041;
fma.rn.f32 	f3736,f3704,f3042,f3672;
ld.shared.f32 	f3043,[r355+17540];
mul.f32 	f3044,f3016,f3043;
fma.rn.f32 	f3735,f3703,f3044,f3671;
mul.f32 	f3045,f3020,f3041;
fma.rn.f32 	f3734,f3702,f3045,f3670;
mul.f32 	f3046,f3020,f3043;
fma.rn.f32 	f3733,f3701,f3046,f3669;
ld.shared.f32 	f3047,[r355+17568];
mul.f32 	f3048,f3016,f3047;
fma.rn.f32 	f3732,f3700,f3048,f3668;
ld.shared.f32 	f3049,[r355+17572];
mul.f32 	f3050,f3016,f3049;
fma.rn.f32 	f3731,f3699,f3050,f3667;
mul.f32 	f3051,f3020,f3047;
fma.rn.f32 	f3730,f3698,f3051,f3666;
mul.f32 	f3052,f3020,f3049;
fma.rn.f32 	f3729,f3697,f3052,f3665;
ld.shared.f32 	f3053,[r355+17600];
mul.f32 	f3054,f3016,f3053;
fma.rn.f32 	f3728,f3696,f3054,f3664;
ld.shared.f32 	f3055,[r355+17604];
mul.f32 	f3056,f3016,f3055;
fma.rn.f32 	f3727,f3695,f3056,f3663;
mul.f32 	f3057,f3020,f3053;
fma.rn.f32 	f3726,f3694,f3057,f3662;
mul.f32 	f3058,f3020,f3055;
fma.rn.f32 	f3725,f3693,f3058,f3661;
ld.shared.f32 	f3059,[r355+17632];
mul.f32 	f3060,f3016,f3059;
fma.rn.f32 	f3724,f3692,f3060,f3660;
ld.shared.f32 	f3061,[r355+17636];
mul.f32 	f3062,f3016,f3061;
fma.rn.f32 	f3723,f3691,f3062,f3659;
mul.f32 	f3063,f3020,f3059;
fma.rn.f32 	f3722,f3690,f3063,f3658;
mul.f32 	f3064,f3020,f3061;
fma.rn.f32 	f3721,f3689,f3064,f3657;
add.s32 	r46,r607,3;
setp.ge.s32 	p35,r46,r15;
@p35 bra 	$L__BB11_62;
mov.u32 	r356,%tid.x;
setp.ne.s32 	p36,r356,0;
bar.sync 	0;
@p36 bra 	$L__BB11_62;
and.b32  	r599,r603,1;
shr.u32 	r598,r602,31;
add.s32 	r597,r602,r598;
mul.wide.u32 	a172,r46,-1431655765;
shr.u64 	a173,a172,33;
cvt.u32.u64 	r365,a173;
mul.lo.s32 	r366,r365,3;
sub.s32 	r367,r46,r366;
mad.lo.s32 	r368,r46,r10,r11;
mad.lo.s32 	r369,r46,r12,r13;
shl.b32 	r370,r367,3;
mov.u32 	r371,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r364,r371,r370;
mov.u32 	r358,16896;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r364],r358;
mul.wide.s32 	a174,r368,2;
cvt.u64.u32 	a175,r599;
or.b64  	a176,a174,a175;
mul.lo.s64 	a177,a176,9216;
add.s64 	a170,a10,a177;
mad.lo.s32 	r359,r367,18432,r136;
mov.u32 	r363,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r359],[a170],r363,[r364];
mul.wide.s32 	a178,r369,2;
and.b32  	r375,r597,-2;
sub.s32 	r376,r602,r375;
cvt.s64.s32 	a179,r376;
add.s64 	a180,a178,a179;
mul.lo.s64 	a181,a180,9216;
add.s64 	a171,a12,a181;
add.s32 	r362,r359,9216;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r362],[a171],r363,[r364];
bra.uni 	$L__BB11_62;
$L__BB11_54:
wgmma.wait_group.sync.aligned 0;
add.s32 	r563,r267,17408;
ld.shared.v2.f32 	{f2917,f2918},[r563];
add.s32 	r564,r265,8192;
ld.shared.f32 	f2921,[r564];
mul.f32 	f2922,f2921,f2917;
fma.rn.f32 	f3752,f3464,f2922,f673;
mul.f32 	f2923,f2921,f2918;
fma.rn.f32 	f3751,f3463,f2923,f674;
add.s32 	r565,r265,8192;
ld.shared.f32 	f2924,[r565+32];
mul.f32 	f2925,f2924,f2917;
fma.rn.f32 	f3750,f3462,f2925,f675;
mul.f32 	f2926,f2924,f2918;
fma.rn.f32 	f3749,f3461,f2926,f676;
add.s32 	r566,r267,17408;
ld.shared.v2.f32 	{f2927,f2928},[r566+32];
mul.f32 	f2931,f2921,f2927;
fma.rn.f32 	f3748,f3460,f2931,f677;
mul.f32 	f2932,f2921,f2928;
fma.rn.f32 	f3747,f3459,f2932,f678;
mul.f32 	f2933,f2924,f2927;
fma.rn.f32 	f3746,f3458,f2933,f679;
mul.f32 	f2934,f2924,f2928;
fma.rn.f32 	f3745,f3457,f2934,f680;
add.s32 	r567,r267,17408;
ld.shared.v2.f32 	{f2935,f2936},[r567+64];
mul.f32 	f2939,f2921,f2935;
fma.rn.f32 	f3744,f3456,f2939,f681;
mul.f32 	f2940,f2921,f2936;
fma.rn.f32 	f3743,f3455,f2940,f682;
mul.f32 	f2941,f2924,f2935;
fma.rn.f32 	f3742,f3454,f2941,f683;
mul.f32 	f2942,f2924,f2936;
fma.rn.f32 	f3741,f3453,f2942,f684;
add.s32 	r568,r267,17408;
ld.shared.v2.f32 	{f2943,f2944},[r568+96];
mul.f32 	f2947,f2921,f2943;
fma.rn.f32 	f3740,f3452,f2947,f685;
mul.f32 	f2948,f2921,f2944;
fma.rn.f32 	f3739,f3451,f2948,f686;
mul.f32 	f2949,f2924,f2943;
fma.rn.f32 	f3738,f3450,f2949,f687;
mul.f32 	f2950,f2924,f2944;
fma.rn.f32 	f3737,f3449,f2950,f688;
add.s32 	r569,r267,17408;
ld.shared.v2.f32 	{f2951,f2952},[r569+128];
mul.f32 	f2955,f2921,f2951;
fma.rn.f32 	f3736,f3448,f2955,f689;
mul.f32 	f2956,f2921,f2952;
fma.rn.f32 	f3735,f3447,f2956,f690;
mul.f32 	f2957,f2924,f2951;
fma.rn.f32 	f3734,f3446,f2957,f691;
mul.f32 	f2958,f2924,f2952;
fma.rn.f32 	f3733,f3445,f2958,f692;
add.s32 	r570,r267,17408;
ld.shared.v2.f32 	{f2959,f2960},[r570+160];
mul.f32 	f2963,f2921,f2959;
fma.rn.f32 	f3732,f3444,f2963,f693;
mul.f32 	f2964,f2921,f2960;
fma.rn.f32 	f3731,f3443,f2964,f694;
mul.f32 	f2965,f2924,f2959;
fma.rn.f32 	f3730,f3442,f2965,f695;
mul.f32 	f2966,f2924,f2960;
fma.rn.f32 	f3729,f3441,f2966,f696;
add.s32 	r571,r267,17408;
ld.shared.v2.f32 	{f2967,f2968},[r571+192];
mul.f32 	f2971,f2921,f2967;
fma.rn.f32 	f3728,f3440,f2971,f697;
mul.f32 	f2972,f2921,f2968;
fma.rn.f32 	f3727,f3439,f2972,f698;
mul.f32 	f2973,f2924,f2967;
fma.rn.f32 	f3726,f3438,f2973,f699;
mul.f32 	f2974,f2924,f2968;
fma.rn.f32 	f3725,f3437,f2974,f700;
add.s32 	r572,r267,17408;
ld.shared.v2.f32 	{f2975,f2976},[r572+224];
mul.f32 	f2979,f2921,f2975;
fma.rn.f32 	f3724,f3436,f2979,f701;
mul.f32 	f2980,f2921,f2976;
fma.rn.f32 	f3723,f3435,f2980,f702;
mul.f32 	f2981,f2924,f2975;
fma.rn.f32 	f3722,f3434,f2981,f703;
mul.f32 	f2982,f2924,f2976;
fma.rn.f32 	f3721,f3433,f2982,f704;
add.s32 	r44,r607,4;
setp.ge.s32 	p33,r44,r15;
@p33 bra 	$L__BB11_62;
mov.u32 	r319,%tid.x;
setp.ne.s32 	p34,r319,0;
bar.sync 	0;
@p34 bra 	$L__BB11_62;
mov.u32 	r594,_ZZ6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a160,r44,-1431655765;
shr.u64 	a161,a160,33;
cvt.u32.u64 	r328,a161;
mul.lo.s32 	r329,r328,3;
sub.s32 	r330,r44,r329;
mad.lo.s32 	r331,r44,r10,r11;
mad.lo.s32 	r332,r44,r12,r13;
shl.b32 	r333,r330,3;
add.s32 	r327,r594,r333;
mov.u32 	r321,16896;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r327],r321;
mul.wide.s32 	a162,r331,2;
or.b64  	a163,a162,a6;
mul.lo.s64 	a164,a163,9216;
add.s64 	a158,a10,a164;
mad.lo.s32 	r322,r330,18432,r136;
mov.u32 	r326,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r322],[a158],r326,[r327];
mul.wide.s32 	a165,r332,2;
add.s64 	a166,a165,a7;
mul.lo.s64 	a167,a166,9216;
add.s64 	a159,a12,a167;
add.s32 	r325,r322,9216;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r325],[a159],r326,[r327];
$L__BB11_62:
mov.u32 	r590,%tid.x;
shr.s32 	r589,r590,31;
shr.u32 	r588,r589,25;
add.s32 	r587,r590,r588;
and.b32  	r586,r587,-128;
sub.s32 	r585,r590,r586;
shr.s32 	r584,r585,31;
shr.u32 	r583,r584,27;
add.s32 	r582,r585,r583;
shr.s32 	r581,r582,5;
shr.s32 	r580,r155,2;
shl.b32 	r579,r581,4;
add.s32 	r578,r579,r580;
and.b32  	r380,r155,2147483644;
sub.s32 	r381,r9,r380;
shl.b32 	r382,r381,1;
add.s32 	r383,r382,8;
add.s32 	r384,r382,16;
add.s32 	r385,r382,24;
add.s32 	r386,r382,32;
add.s32 	r387,r382,40;
add.s32 	r388,r382,48;
add.s32 	r389,r382,56;
bar.sync 	0;
shr.s32 	r394,r587,7;
shl.b32 	r395,r394,6;
add.s32 	r396,r578,r395;
shl.b32 	r397,r396,6;
shl.b32 	r398,r396,2;
and.b32  	r399,r398,28;
xor.b32  	r400,r399,r382;
add.s32 	r401,r400,r397;
shl.b32 	r402,r401,2;
add.s32 	r404,r136,r402;
st.shared.f32 	[r404],f3752;
st.shared.f32 	[r404+4],f3751;
add.s32 	r405,r396,8;
shl.b32 	r406,r405,6;
shl.b32 	r407,r405,2;
and.b32  	r408,r407,28;
xor.b32  	r409,r408,r382;
add.s32 	r410,r409,r406;
shl.b32 	r411,r410,2;
add.s32 	r412,r136,r411;
st.shared.v2.f32 	[r412],{f3750,f3749};
xor.b32  	r413,r399,r383;
add.s32 	r414,r413,r397;
shl.b32 	r415,r414,2;
add.s32 	r416,r136,r415;
st.shared.f32 	[r416],f3748;
st.shared.f32 	[r416+4],f3747;
xor.b32  	r417,r408,r383;
add.s32 	r418,r417,r406;
shl.b32 	r419,r418,2;
add.s32 	r420,r136,r419;
st.shared.v2.f32 	[r420],{f3746,f3745};
xor.b32  	r421,r399,r384;
add.s32 	r422,r421,r397;
shl.b32 	r423,r422,2;
add.s32 	r424,r136,r423;
st.shared.f32 	[r424],f3744;
st.shared.f32 	[r424+4],f3743;
xor.b32  	r425,r408,r384;
add.s32 	r426,r425,r406;
shl.b32 	r427,r426,2;
add.s32 	r428,r136,r427;
st.shared.v2.f32 	[r428],{f3742,f3741};
xor.b32  	r429,r399,r385;
add.s32 	r430,r429,r397;
shl.b32 	r431,r430,2;
add.s32 	r432,r136,r431;
st.shared.f32 	[r432],f3740;
st.shared.f32 	[r432+4],f3739;
xor.b32  	r433,r408,r385;
add.s32 	r434,r433,r406;
shl.b32 	r435,r434,2;
add.s32 	r436,r136,r435;
st.shared.v2.f32 	[r436],{f3738,f3737};
xor.b32  	r437,r399,r386;
add.s32 	r438,r437,r397;
shl.b32 	r439,r438,2;
add.s32 	r440,r136,r439;
st.shared.f32 	[r440],f3736;
st.shared.f32 	[r440+4],f3735;
xor.b32  	r441,r408,r386;
add.s32 	r442,r441,r406;
shl.b32 	r443,r442,2;
add.s32 	r444,r136,r443;
st.shared.v2.f32 	[r444],{f3734,f3733};
xor.b32  	r445,r399,r387;
add.s32 	r446,r445,r397;
shl.b32 	r447,r446,2;
add.s32 	r448,r136,r447;
st.shared.f32 	[r448],f3732;
st.shared.f32 	[r448+4],f3731;
xor.b32  	r449,r408,r387;
add.s32 	r450,r449,r406;
shl.b32 	r451,r450,2;
add.s32 	r452,r136,r451;
st.shared.v2.f32 	[r452],{f3730,f3729};
xor.b32  	r453,r399,r388;
add.s32 	r454,r453,r397;
shl.b32 	r455,r454,2;
add.s32 	r456,r136,r455;
st.shared.f32 	[r456],f3728;
st.shared.f32 	[r456+4],f3727;
xor.b32  	r457,r408,r388;
add.s32 	r458,r457,r406;
shl.b32 	r459,r458,2;
add.s32 	r460,r136,r459;
st.shared.v2.f32 	[r460],{f3726,f3725};
xor.b32  	r461,r399,r389;
add.s32 	r462,r461,r397;
shl.b32 	r463,r462,2;
add.s32 	r464,r136,r463;
st.shared.f32 	[r464],f3724;
st.shared.f32 	[r464+4],f3723;
xor.b32  	r465,r408,r389;
add.s32 	r466,r465,r406;
shl.b32 	r467,r466,2;
add.s32 	r468,r136,r467;
st.shared.v2.f32 	[r468],{f3722,f3721};
bar.sync 	0;
setp.gt.s32 	p37,r590,1023;
@p37 bra 	$L__BB11_69;
mov.u32 	r610,%tid.x;
max.s32 	r469,r610,896;
add.s32 	r470,r469,127;
sub.s32 	r48,r470,r610;
shr.u32 	r471,r48,7;
add.s32 	r472,r471,1;
and.b32  	r609,r472,3;
setp.eq.s32 	p38,r609,0;
@p38 bra 	$L__BB11_66;
ld.param.u32 	r592,[arg8];
mov.u32 	r610,%tid.x;
cvt.s64.s32 	a8,r592;
$L__BB11_65:
.pragma "nounroll";
shr.s32 	r473,r610,31;
shr.u32 	r474,r473,28;
add.s32 	r475,r610,r474;
and.b32  	r476,r475,-16;
sub.s32 	r477,r610,r476;
shl.b32 	r478,r477,2;
shr.s32 	r479,r475,4;
add.s32 	r480,r479,r19;
cvt.s64.s32 	a184,r480;
mul.lo.s64 	a185,a184,a8;
cvt.s64.s32 	a186,r478;
add.s64 	a187,a186,a1;
add.s64 	a188,a187,a185;
shl.b32 	r481,r479,6;
and.b32  	r482,r479,7;
xor.b32  	r483,r482,r477;
shl.b32 	r484,r483,2;
add.s32 	r485,r484,r481;
shl.b32 	r486,r485,2;
add.s32 	r488,r136,r486;
ld.shared.v4.f32 	{f3105,f3106,f3107,f3108},[r488];
shl.b64 	a189,a188,2;
add.s64 	a182,a15,a189;
ld.global.cs.v4.f32 {f3097,f3098,f3099,f3100},[a182];
add.f32 	f3101,f3105,f3097;
add.f32 	f3102,f3106,f3098;
add.f32 	f3103,f3107,f3099;
add.f32 	f3104,f3108,f3100;
add.s64 	a183,a14,a189;
st.global.cs.v4.f32 [a183],{f3101,f3102,f3103,f3104};
add.s32 	r610,r610,128;
add.s32 	r609,r609,-1;
setp.ne.s32 	p39,r609,0;
@p39 bra 	$L__BB11_65;
$L__BB11_66:
setp.lt.u32 	p40,r48,384;
@p40 bra 	$L__BB11_69;
ld.param.u32 	r593,[arg8];
cvt.s64.s32 	a9,r593;
$L__BB11_68:
shr.s32 	r489,r610,31;
shr.u32 	r490,r489,28;
add.s32 	r491,r610,r490;
and.b32  	r492,r491,-16;
sub.s32 	r493,r610,r492;
shl.b32 	r494,r493,2;
shr.s32 	r495,r491,4;
add.s32 	r496,r495,r19;
cvt.s64.s32 	a198,r496;
mul.lo.s64 	a199,a198,a9;
cvt.s64.s32 	a200,r494;
add.s64 	a201,a200,a1;
add.s64 	a202,a201,a199;
shl.b32 	r497,r495,6;
and.b32  	r498,r495,7;
xor.b32  	r499,r498,r493;
shl.b32 	r500,r499,2;
add.s32 	r501,r500,r497;
shl.b32 	r502,r501,2;
add.s32 	r504,r136,r502;
ld.shared.v4.f32 	{f3145,f3146,f3147,f3148},[r504];
shl.b64 	a203,a202,2;
add.s64 	a190,a15,a203;
ld.global.cs.v4.f32 {f3113,f3114,f3115,f3116},[a190];
add.f32 	f3117,f3145,f3113;
add.f32 	f3118,f3146,f3114;
add.f32 	f3119,f3147,f3115;
add.f32 	f3120,f3148,f3116;
add.s64 	a191,a14,a203;
st.global.cs.v4.f32 [a191],{f3117,f3118,f3119,f3120};
add.s32 	r505,r610,128;
shr.s32 	r506,r505,31;
shr.u32 	r507,r506,28;
add.s32 	r508,r505,r507;
shr.s32 	r509,r508,4;
and.b32  	r510,r508,-16;
sub.s32 	r511,r505,r510;
shl.b32 	r512,r511,2;
add.s32 	r513,r509,r19;
cvt.s64.s32 	a204,r513;
mul.lo.s64 	a205,a204,a9;
cvt.s64.s32 	a206,r512;
add.s64 	a207,a206,a1;
add.s64 	a208,a207,a205;
shl.b32 	r514,r509,6;
and.b32  	r515,r509,7;
xor.b32  	r516,r515,r511;
shl.b32 	r517,r516,2;
add.s32 	r518,r517,r514;
shl.b32 	r519,r518,2;
add.s32 	r520,r136,r519;
ld.shared.v4.f32 	{f3153,f3154,f3155,f3156},[r520];
shl.b64 	a209,a208,2;
add.s64 	a192,a15,a209;
ld.global.cs.v4.f32 {f3121,f3122,f3123,f3124},[a192];
add.f32 	f3125,f3153,f3121;
add.f32 	f3126,f3154,f3122;
add.f32 	f3127,f3155,f3123;
add.f32 	f3128,f3156,f3124;
add.s64 	a193,a14,a209;
st.global.cs.v4.f32 [a193],{f3125,f3126,f3127,f3128};
add.s32 	r521,r610,256;
shr.s32 	r522,r521,31;
shr.u32 	r523,r522,28;
add.s32 	r524,r521,r523;
shr.s32 	r525,r524,4;
and.b32  	r526,r524,-16;
sub.s32 	r527,r521,r526;
shl.b32 	r528,r527,2;
add.s32 	r529,r525,r19;
cvt.s64.s32 	a210,r529;
mul.lo.s64 	a211,a210,a9;
cvt.s64.s32 	a212,r528;
add.s64 	a213,a212,a1;
add.s64 	a214,a213,a211;
shl.b32 	r530,r525,6;
and.b32  	r531,r525,7;
xor.b32  	r532,r531,r527;
shl.b32 	r533,r532,2;
add.s32 	r534,r533,r530;
shl.b32 	r535,r534,2;
add.s32 	r536,r136,r535;
ld.shared.v4.f32 	{f3161,f3162,f3163,f3164},[r536];
shl.b64 	a215,a214,2;
add.s64 	a194,a15,a215;
ld.global.cs.v4.f32 {f3129,f3130,f3131,f3132},[a194];
add.f32 	f3133,f3161,f3129;
add.f32 	f3134,f3162,f3130;
add.f32 	f3135,f3163,f3131;
add.f32 	f3136,f3164,f3132;
add.s64 	a195,a14,a215;
st.global.cs.v4.f32 [a195],{f3133,f3134,f3135,f3136};
add.s32 	r537,r610,384;
shr.s32 	r538,r537,31;
shr.u32 	r539,r538,28;
add.s32 	r540,r537,r539;
shr.s32 	r541,r540,4;
and.b32  	r542,r540,-16;
sub.s32 	r543,r537,r542;
shl.b32 	r544,r543,2;
add.s32 	r545,r541,r19;
cvt.s64.s32 	a216,r545;
mul.lo.s64 	a217,a216,a9;
cvt.s64.s32 	a218,r544;
add.s64 	a219,a218,a1;
add.s64 	a220,a219,a217;
shl.b32 	r546,r541,6;
and.b32  	r547,r541,7;
xor.b32  	r548,r547,r543;
shl.b32 	r549,r548,2;
add.s32 	r550,r549,r546;
shl.b32 	r551,r550,2;
add.s32 	r552,r136,r551;
ld.shared.v4.f32 	{f3169,f3170,f3171,f3172},[r552];
shl.b64 	a221,a220,2;
add.s64 	a196,a15,a221;
ld.global.cs.v4.f32 {f3137,f3138,f3139,f3140},[a196];
add.f32 	f3141,f3169,f3137;
add.f32 	f3142,f3170,f3138;
add.f32 	f3143,f3171,f3139;
add.f32 	f3144,f3172,f3140;
add.s64 	a197,a14,a221;
st.global.cs.v4.f32 [a197],{f3141,f3142,f3143,f3144};
add.s32 	r57,r610,512;
setp.lt.s32 	p41,r610,512;
mov.u32 	r610,r57;
@p41 bra 	$L__BB11_68;
$L__BB11_69:
ret;
}
.visible .entry _Z6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_(
.param .align 8 .b8 arg0[16],
.param .align 8 .b8 arg1[16],
.param .u64 arg2,
.param .u64 arg3,
.param .u64 arg4,
.param .u64 arg5,
.param .u64 arg6,
.param .u32 arg7,
.param .u32 arg8,
.param .u32 arg9,
.param .u32 arg10,
.param .u64 arg11,
.param .u64 arg12,
.param .u64 arg13
)
{
.reg .pred 	p<102>;
.reg .b16 	%rs<317>;
.reg .f32 	f<2975>;
.reg .b32 	r<1393>;
.reg .b64 	a<427>;
.shared .align 8 .b8 _ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars[24];
ld.param.u64 	a59,[arg2];
ld.param.u64 	a63,[arg6];
ld.param.u32 	r152,[arg8];
ld.param.u32 	r153,[arg9];
ld.param.u64 	a60,[arg11];
ld.param.u64 	a61,[arg12];
ld.param.u64 	a62,[arg13];
ld.param.u64 	a57,[arg1];
ld.param.u64 	a55,[arg0];
cvta.to.global.u64 	a1,a59;
cvta.to.global.u64 	a2,a62;
cvta.to.global.u64 	a3,a61;
cvta.to.global.u64 	a4,a60;
mov.u32 	r1,%ctaid.x;
mov.u32 	r162,%ctaid.y;
and.b32  	r2,r162,1;
shr.u32 	r163,r162,31;
add.s32 	r164,r162,r163;
shr.s32 	r3,r164,1;
mov.u32 	r4,%tid.x;
shr.s32 	r165,r4,31;
shr.u32 	r166,r165,27;
add.s32 	r167,r4,r166;
and.b32  	r168,r167,-32;
sub.s32 	r5,r4,r168;
cvta.to.global.u64 	a64,a63;
mul.wide.s32 	a65,r3,16;
add.s64 	a66,a64,a65;
ld.global.v4.u32 	{r169,r170,r171,r172},[a66];
setp.eq.s32 	p1,r170,0;
mov.u32 	r19,0;
mov.u32 	r22,r19;
mov.u32 	r21,r19;
mov.u32 	r23,r19;
mov.u32 	r24,r19;
mov.u32 	r1384,r19;
@p1 bra 	$L__BB10_2;
shr.s32 	r173,r152,31;
shr.u32 	r174,r173,25;
add.s32 	r175,r152,r174;
shr.s32 	r176,r175,7;
shr.u32 	r177,r1,31;
add.s32 	r178,r1,r177;
shr.s32 	r179,r178,1;
mad.lo.s32 	r180,r171,r176,r179;
shr.s32 	r181,r153,31;
shr.u32 	r182,r181,25;
add.s32 	r183,r153,r182;
shr.s32 	r23,r183,7;
mul.lo.s32 	r21,r180,r23;
mul.lo.s32 	r19,r23,r3;
mov.u32 	r22,1;
mov.u32 	r24,r169;
mov.u32 	r1384,r170;
$L__BB10_2:
shl.b32 	r28,r2,6;
setp.le.s32 	p2,r1384,r28;
@p2 bra 	$L__BB10_116;
setp.gt.s32 	p3,r4,2;
@p3 bra 	$L__BB10_5;
shl.b32 	r185,r4,3;
mov.u32 	r186,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r184,r186,r185;
mbarrier.init.shared::cta.b64 [r184],1;
$L__BB10_5:
bar.sync 	0;
setp.ne.s32 	p4,r4,0;
@p4 bra 	$L__BB10_9;
fence.proxy.async.shared::cta;
setp.lt.s32 	p5,r23,1;
@p5 bra 	$L__BB10_9;
cvt.u64.u32 	a7,r2;
shr.u32 	r188,r1,31;
add.s32 	r189,r1,r188;
and.b32  	r190,r189,-2;
sub.s32 	r191,r1,r190;
cvt.s64.s32 	a8,r191;
min.s32 	r35,r23,3;
mov.u32 	r1385,0;
$L__BB10_8:
mad.lo.s32 	r200,r1385,r22,r19;
mad.lo.s32 	r201,r1385,r22,r21;
mul.wide.u32 	a69,r1385,-1431655765;
shr.u64 	a70,a69,33;
cvt.u32.u64 	r202,a70;
mul.lo.s32 	r203,r202,3;
sub.s32 	r204,r1385,r203;
shl.b32 	r205,r204,3;
mov.u32 	r206,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r199,r206,r205;
mov.u32 	r193,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r199],r193;
mul.wide.s32 	a71,r200,2;
or.b64  	a72,a71,a7;
mul.lo.s64 	a73,a72,9216;
add.s64 	a67,a55,a73;
mov.u32 	r207,storage;
mad.lo.s32 	r194,r204,18432,r207;
mov.u32 	r195,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r194],[a67],r195,[r199];
mul.wide.s32 	a74,r201,2;
add.s64 	a75,a74,a8;
mul.lo.s64 	a76,a75,9216;
add.s64 	a68,a57,a76;
add.s32 	r197,r194,9216;
mov.u32 	r198,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r197],[a68],r198,[r199];
add.s32 	r1385,r1385,1;
setp.lt.s32 	p6,r1385,r35;
@p6 bra 	$L__BB10_8;
$L__BB10_9:
mov.u32 	r208,storage;
shr.u32 	r209,r208,4;
and.b32  	r210,r209,16383;
mov.u32 	r211,31;
mov.u32 	r212,0;
mov.u32 	r213,-1;
shfl.sync.idx.b32 	r214|p7,r210,r212,r211,r213;
or.b32  	r38,r214,65536;
sub.s32 	r39,r1384,r28;
setp.lt.s32 	p8,r39,9;
@p8 bra 	$L__BB10_103;
bra.uni 	$L__BB10_10;
$L__BB10_103:
setp.gt.s32 	p92,r23,0;
@p92 bra 	$L__BB10_105;
bra.uni 	$L__BB10_104;
$L__BB10_105:
shr.s32 	r1213,r5,31;
shr.u32 	r1214,r1213,30;
add.s32 	r1215,r5,r1214;
and.b32  	r1216,r1215,2147483644;
sub.s32 	r1217,r5,r1216;
shl.b32 	r140,r1217,1;
cvt.u64.u32 	a51,r2;
shr.u32 	r1218,r1,31;
add.s32 	r1219,r1,r1218;
and.b32  	r1220,r1219,-2;
sub.s32 	r1221,r1,r1220;
cvt.s64.s32 	a52,r1221;
mov.u32 	r1392,0;
mov.f32 	f2971,0f00000000;
shl.b32 	r1237,r140,2;
mov.f32 	f2972,f2971;
mov.f32 	f2973,f2971;
mov.f32 	f2974,f2971;
$L__BB10_106:
mul.wide.u32 	a381,r1392,-1431655765;
shr.u64 	a382,a381,33;
cvt.u32.u64 	r1222,a382;
and.b32  	r142,r1222,1;
mul.lo.s32 	r1223,r1222,3;
sub.s32 	r143,r1392,r1223;
shl.b32 	r1224,r143,3;
mov.u32 	r1225,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r144,r1225,r1224;
$L__BB10_107:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r144],r142; selp.b32 r1226,1,0,p;}
setp.eq.s32 	p93,r1226,0;
@p93 bra 	$L__BB10_107;
mov.u32 	r1229,0;
mad.lo.s32 	r1234,r143,18432,r208;
ld.shared.f32 	f2629,[r1234+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r1235,r143,1152,r38;
add.s32 	r1236,r1235,576;
cvt.u64.u32 	a391,r1236;
or.b64  	a383,a391,4611686293305294848;
cvt.u64.u32 	a392,r1235;
or.b64  	a384,a392,4611686293305294848;
mov.f32 	f2605,0f00000000;
mov.f32 	f2606,f2605;
mov.f32 	f2607,f2605;
mov.f32 	f2608,f2605;
{.reg .pred p;setp.ne.u32 p,r1229,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2605,f2606,f2607,f2608},a383,a384,p,1,1;}
add.s32 	r1238,r1234,r1237;
add.s32 	r1239,r1235,578;
cvt.u64.u32 	a393,r1239;
or.b64  	a385,a393,4611686293305294848;
add.s32 	r1240,r1235,2;
cvt.u64.u32 	a394,r1240;
or.b64  	a386,a394,4611686293305294848;
mov.u32 	r1232,1;
{.reg .pred p;setp.ne.u32 p,r1232,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2605,f2606,f2607,f2608},a385,a386,p,1,1;}
add.s32 	r1241,r1235,580;
cvt.u64.u32 	a395,r1241;
or.b64  	a387,a395,4611686293305294848;
add.s32 	r1242,r1235,4;
cvt.u64.u32 	a396,r1242;
or.b64  	a388,a396,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1232,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2605,f2606,f2607,f2608},a387,a388,p,1,1;}
add.s32 	r1243,r1235,582;
cvt.u64.u32 	a397,r1243;
or.b64  	a389,a397,4611686293305294848;
add.s32 	r1244,r1235,6;
cvt.u64.u32 	a398,r1244;
or.b64  	a390,a398,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1232,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {f2605,f2606,f2607,f2608},a389,a390,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2630,f2631},[r1238+8192];
mul.f32 	f2634,f2629,f2630;
fma.rn.f32 	f2971,f2605,f2634,f2971;
mul.f32 	f2635,f2629,f2631;
fma.rn.f32 	f2972,f2606,f2635,f2972;
fma.rn.f32 	f2973,f2607,f2634,f2973;
fma.rn.f32 	f2974,f2608,f2635,f2974;
bar.sync 	0;
@p4 bra 	$L__BB10_111;
add.s32 	r145,r1392,3;
setp.ge.s32 	p95,r145,r23;
@p95 bra 	$L__BB10_111;
mul.wide.u32 	a401,r145,-1431655765;
shr.u64 	a402,a401,33;
cvt.u32.u64 	r1253,a402;
mul.lo.s32 	r1254,r1253,3;
sub.s32 	r1255,r145,r1254;
mad.lo.s32 	r1256,r145,r22,r19;
mad.lo.s32 	r1257,r145,r22,r21;
shl.b32 	r1258,r1255,3;
add.s32 	r1252,r1225,r1258;
mov.u32 	r1246,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r1252],r1246;
mul.wide.s32 	a403,r1256,2;
or.b64  	a404,a403,a51;
mul.lo.s64 	a405,a404,9216;
add.s64 	a399,a55,a405;
mad.lo.s32 	r1247,r1255,18432,r208;
mov.u32 	r1248,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r1247],[a399],r1248,[r1252];
mul.wide.s32 	a406,r1257,2;
add.s64 	a407,a406,a52;
mul.lo.s64 	a408,a407,9216;
add.s64 	a400,a57,a408;
add.s32 	r1250,r1247,9216;
mov.u32 	r1251,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r1250],[a400],r1251,[r1252];
$L__BB10_111:
add.s32 	r1392,r1392,1;
setp.lt.s32 	p96,r1392,r23;
@p96 bra 	$L__BB10_106;
bra.uni 	$L__BB10_112;
$L__BB10_10:
setp.lt.s32 	p9,r39,17;
@p9 bra 	$L__BB10_90;
bra.uni 	$L__BB10_11;
$L__BB10_90:
setp.gt.s32 	p82,r23,0;
@p82 bra 	$L__BB10_92;
bra.uni 	$L__BB10_91;
$L__BB10_92:
shr.s32 	r1050,r5,31;
shr.u32 	r1051,r1050,30;
add.s32 	r1052,r5,r1051;
and.b32  	r1053,r1052,2147483644;
sub.s32 	r1054,r5,r1053;
shl.b32 	r128,r1054,1;
cvt.u64.u32 	a47,r2;
shr.u32 	r1055,r1,31;
add.s32 	r1056,r1,r1055;
and.b32  	r1057,r1056,-2;
sub.s32 	r1058,r1,r1057;
cvt.s64.s32 	a48,r1058;
mov.u32 	r1391,0;
mov.f32 	f2959,0f00000000;
shl.b32 	r1074,r128,2;
mov.f32 	f2960,f2959;
mov.f32 	f2961,f2959;
mov.f32 	f2962,f2959;
mov.f32 	f2963,f2959;
mov.f32 	f2964,f2959;
mov.f32 	f2965,f2959;
mov.f32 	f2966,f2959;
$L__BB10_93:
mul.wide.u32 	a337,r1391,-1431655765;
shr.u64 	a338,a337,33;
cvt.u32.u64 	r1059,a338;
and.b32  	r130,r1059,1;
mul.lo.s32 	r1060,r1059,3;
sub.s32 	r131,r1391,r1060;
shl.b32 	r1061,r131,3;
mov.u32 	r1062,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r132,r1062,r1061;
$L__BB10_94:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r132],r130; selp.b32 r1063,1,0,p;}
setp.eq.s32 	p83,r1063,0;
@p83 bra 	$L__BB10_94;
mov.u32 	r1066,0;
mad.lo.s32 	r1071,r131,18432,r208;
ld.shared.f32 	f2529,[r1071+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r1072,r131,1152,r38;
add.s32 	r1073,r1072,576;
cvt.u64.u32 	a347,r1073;
or.b64  	a339,a347,4611686293305294848;
cvt.u64.u32 	a348,r1072;
or.b64  	a340,a348,4611686293305294848;
mov.f32 	f2481,0f00000000;
mov.f32 	f2482,f2481;
mov.f32 	f2483,f2481;
mov.f32 	f2484,f2481;
mov.f32 	f2485,f2481;
mov.f32 	f2486,f2481;
mov.f32 	f2487,f2481;
mov.f32 	f2488,f2481;
{.reg .pred p;setp.ne.u32 p,r1066,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2481,f2482,f2483,f2484,f2485,f2486,f2487,f2488},a339,a340,p,1,1;}
add.s32 	r1075,r1071,r1074;
add.s32 	r1076,r1072,578;
cvt.u64.u32 	a349,r1076;
or.b64  	a341,a349,4611686293305294848;
add.s32 	r1077,r1072,2;
cvt.u64.u32 	a350,r1077;
or.b64  	a342,a350,4611686293305294848;
mov.u32 	r1069,1;
{.reg .pred p;setp.ne.u32 p,r1069,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2481,f2482,f2483,f2484,f2485,f2486,f2487,f2488},a341,a342,p,1,1;}
add.s32 	r1078,r1072,580;
cvt.u64.u32 	a351,r1078;
or.b64  	a343,a351,4611686293305294848;
add.s32 	r1079,r1072,4;
cvt.u64.u32 	a352,r1079;
or.b64  	a344,a352,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1069,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2481,f2482,f2483,f2484,f2485,f2486,f2487,f2488},a343,a344,p,1,1;}
add.s32 	r1080,r1072,582;
cvt.u64.u32 	a353,r1080;
or.b64  	a345,a353,4611686293305294848;
add.s32 	r1081,r1072,6;
cvt.u64.u32 	a354,r1081;
or.b64  	a346,a354,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1069,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {f2481,f2482,f2483,f2484,f2485,f2486,f2487,f2488},a345,a346,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2530,f2531},[r1075+8192];
mul.f32 	f2534,f2529,f2530;
fma.rn.f32 	f2959,f2481,f2534,f2959;
mul.f32 	f2535,f2529,f2531;
fma.rn.f32 	f2960,f2482,f2535,f2960;
fma.rn.f32 	f2961,f2483,f2534,f2961;
fma.rn.f32 	f2962,f2484,f2535,f2962;
ld.shared.v2.f32 	{f2536,f2537},[r1075+8224];
mul.f32 	f2540,f2529,f2536;
fma.rn.f32 	f2963,f2485,f2540,f2963;
mul.f32 	f2541,f2529,f2537;
fma.rn.f32 	f2964,f2486,f2541,f2964;
fma.rn.f32 	f2965,f2487,f2540,f2965;
fma.rn.f32 	f2966,f2488,f2541,f2966;
bar.sync 	0;
@p4 bra 	$L__BB10_98;
add.s32 	r133,r1391,3;
setp.ge.s32 	p85,r133,r23;
@p85 bra 	$L__BB10_98;
mul.wide.u32 	a357,r133,-1431655765;
shr.u64 	a358,a357,33;
cvt.u32.u64 	r1090,a358;
mul.lo.s32 	r1091,r1090,3;
sub.s32 	r1092,r133,r1091;
mad.lo.s32 	r1093,r133,r22,r19;
mad.lo.s32 	r1094,r133,r22,r21;
shl.b32 	r1095,r1092,3;
add.s32 	r1089,r1062,r1095;
mov.u32 	r1083,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r1089],r1083;
mul.wide.s32 	a359,r1093,2;
or.b64  	a360,a359,a47;
mul.lo.s64 	a361,a360,9216;
add.s64 	a355,a55,a361;
mad.lo.s32 	r1084,r1092,18432,r208;
mov.u32 	r1085,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r1084],[a355],r1085,[r1089];
mul.wide.s32 	a362,r1094,2;
add.s64 	a363,a362,a48;
mul.lo.s64 	a364,a363,9216;
add.s64 	a356,a57,a364;
add.s32 	r1087,r1084,9216;
mov.u32 	r1088,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r1087],[a356],r1088,[r1089];
$L__BB10_98:
add.s32 	r1391,r1391,1;
setp.lt.s32 	p86,r1391,r23;
@p86 bra 	$L__BB10_93;
bra.uni 	$L__BB10_99;
$L__BB10_11:
setp.lt.s32 	p10,r39,33;
@p10 bra 	$L__BB10_73;
bra.uni 	$L__BB10_12;
$L__BB10_73:
setp.gt.s32 	p67,r23,0;
@p67 bra 	$L__BB10_75;
bra.uni 	$L__BB10_74;
$L__BB10_75:
shr.s32 	r882,r5,31;
shr.u32 	r883,r882,30;
add.s32 	r884,r5,r883;
and.b32  	r885,r884,2147483644;
sub.s32 	r886,r5,r885;
shl.b32 	r108,r886,1;
cvt.u64.u32 	a36,r2;
shr.u32 	r887,r1,31;
add.s32 	r888,r1,r887;
and.b32  	r889,r888,-2;
sub.s32 	r890,r1,r889;
cvt.s64.s32 	a37,r890;
mov.u32 	r1390,0;
mov.f32 	f2935,0f00000000;
shl.b32 	r906,r108,2;
mov.f32 	f2936,f2935;
mov.f32 	f2937,f2935;
mov.f32 	f2938,f2935;
mov.f32 	f2939,f2935;
mov.f32 	f2940,f2935;
mov.f32 	f2941,f2935;
mov.f32 	f2942,f2935;
mov.f32 	f2943,f2935;
mov.f32 	f2944,f2935;
mov.f32 	f2945,f2935;
mov.f32 	f2946,f2935;
mov.f32 	f2947,f2935;
mov.f32 	f2948,f2935;
mov.f32 	f2949,f2935;
mov.f32 	f2950,f2935;
$L__BB10_76:
mul.wide.u32 	a288,r1390,-1431655765;
shr.u64 	a289,a288,33;
cvt.u32.u64 	r891,a289;
and.b32  	r110,r891,1;
mul.lo.s32 	r892,r891,3;
sub.s32 	r111,r1390,r892;
shl.b32 	r893,r111,3;
mov.u32 	r894,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r112,r894,r893;
$L__BB10_77:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r112],r110; selp.b32 r895,1,0,p;}
setp.eq.s32 	p68,r895,0;
@p68 bra 	$L__BB10_77;
mov.u32 	r898,0;
mad.lo.s32 	r903,r111,18432,r208;
ld.shared.f32 	f2330,[r903+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r904,r111,1152,r38;
add.s32 	r905,r904,576;
cvt.u64.u32 	a298,r905;
or.b64  	a290,a298,4611686293305294848;
cvt.u64.u32 	a299,r904;
or.b64  	a291,a299,4611686293305294848;
mov.f32 	f2234,0f00000000;
mov.f32 	f2235,f2234;
mov.f32 	f2236,f2234;
mov.f32 	f2237,f2234;
mov.f32 	f2238,f2234;
mov.f32 	f2239,f2234;
mov.f32 	f2240,f2234;
mov.f32 	f2241,f2234;
mov.f32 	f2242,f2234;
mov.f32 	f2243,f2234;
mov.f32 	f2244,f2234;
mov.f32 	f2245,f2234;
mov.f32 	f2246,f2234;
mov.f32 	f2247,f2234;
mov.f32 	f2248,f2234;
mov.f32 	f2249,f2234;
{.reg .pred p;setp.ne.u32 p,r898,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2234,f2235,f2236,f2237,f2238,f2239,f2240,f2241,f2242,f2243,f2244,f2245,f2246,f2247,f2248,f2249},a290,a291,p,1,1;}
add.s32 	r907,r903,r906;
add.s32 	r908,r904,578;
cvt.u64.u32 	a300,r908;
or.b64  	a292,a300,4611686293305294848;
add.s32 	r909,r904,2;
cvt.u64.u32 	a301,r909;
or.b64  	a293,a301,4611686293305294848;
mov.u32 	r901,1;
{.reg .pred p;setp.ne.u32 p,r901,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2234,f2235,f2236,f2237,f2238,f2239,f2240,f2241,f2242,f2243,f2244,f2245,f2246,f2247,f2248,f2249},a292,a293,p,1,1;}
add.s32 	r910,r904,580;
cvt.u64.u32 	a302,r910;
or.b64  	a294,a302,4611686293305294848;
add.s32 	r911,r904,4;
cvt.u64.u32 	a303,r911;
or.b64  	a295,a303,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r901,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2234,f2235,f2236,f2237,f2238,f2239,f2240,f2241,f2242,f2243,f2244,f2245,f2246,f2247,f2248,f2249},a294,a295,p,1,1;}
add.s32 	r912,r904,582;
cvt.u64.u32 	a304,r912;
or.b64  	a296,a304,4611686293305294848;
add.s32 	r913,r904,6;
cvt.u64.u32 	a305,r913;
or.b64  	a297,a305,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r901,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {f2234,f2235,f2236,f2237,f2238,f2239,f2240,f2241,f2242,f2243,f2244,f2245,f2246,f2247,f2248,f2249},a296,a297,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f2331,f2332},[r907+8192];
mul.f32 	f2335,f2330,f2331;
fma.rn.f32 	f2950,f2234,f2335,f2950;
mul.f32 	f2336,f2330,f2332;
fma.rn.f32 	f2949,f2235,f2336,f2949;
fma.rn.f32 	f2948,f2236,f2335,f2948;
fma.rn.f32 	f2947,f2237,f2336,f2947;
ld.shared.v2.f32 	{f2337,f2338},[r907+8224];
mul.f32 	f2341,f2330,f2337;
fma.rn.f32 	f2946,f2238,f2341,f2946;
mul.f32 	f2342,f2330,f2338;
fma.rn.f32 	f2945,f2239,f2342,f2945;
fma.rn.f32 	f2944,f2240,f2341,f2944;
fma.rn.f32 	f2943,f2241,f2342,f2943;
ld.shared.v2.f32 	{f2343,f2344},[r907+8256];
mul.f32 	f2347,f2330,f2343;
fma.rn.f32 	f2942,f2242,f2347,f2942;
mul.f32 	f2348,f2330,f2344;
fma.rn.f32 	f2941,f2243,f2348,f2941;
fma.rn.f32 	f2940,f2244,f2347,f2940;
fma.rn.f32 	f2939,f2245,f2348,f2939;
ld.shared.v2.f32 	{f2349,f2350},[r907+8288];
mul.f32 	f2353,f2330,f2349;
fma.rn.f32 	f2938,f2246,f2353,f2938;
mul.f32 	f2354,f2330,f2350;
fma.rn.f32 	f2937,f2247,f2354,f2937;
fma.rn.f32 	f2936,f2248,f2353,f2936;
fma.rn.f32 	f2935,f2249,f2354,f2935;
bar.sync 	0;
@p4 bra 	$L__BB10_81;
add.s32 	r113,r1390,3;
setp.ge.s32 	p70,r113,r23;
@p70 bra 	$L__BB10_81;
mul.wide.u32 	a308,r113,-1431655765;
shr.u64 	a309,a308,33;
cvt.u32.u64 	r922,a309;
mul.lo.s32 	r923,r922,3;
sub.s32 	r924,r113,r923;
mad.lo.s32 	r925,r113,r22,r19;
mad.lo.s32 	r926,r113,r22,r21;
shl.b32 	r927,r924,3;
add.s32 	r921,r894,r927;
mov.u32 	r915,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r921],r915;
mul.wide.s32 	a310,r925,2;
or.b64  	a311,a310,a36;
mul.lo.s64 	a312,a311,9216;
add.s64 	a306,a55,a312;
mad.lo.s32 	r916,r924,18432,r208;
mov.u32 	r917,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r916],[a306],r917,[r921];
mul.wide.s32 	a313,r926,2;
add.s64 	a314,a313,a37;
mul.lo.s64 	a315,a314,9216;
add.s64 	a307,a57,a315;
add.s32 	r919,r916,9216;
mov.u32 	r920,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r919],[a307],r920,[r921];
$L__BB10_81:
add.s32 	r1390,r1390,1;
setp.lt.s32 	p71,r1390,r23;
@p71 bra 	$L__BB10_76;
bra.uni 	$L__BB10_82;
$L__BB10_104:
mov.f32 	f2971,0f00000000;
mov.f32 	f2972,f2971;
mov.f32 	f2973,f2971;
mov.f32 	f2974,f2971;
$L__BB10_112:
shr.s32 	r1261,r5,31;
shr.u32 	r1262,r1261,30;
add.s32 	r1263,r5,r1262;
and.b32  	r1264,r1263,-4;
sub.s32 	r1265,r5,r1264;
shl.b32 	r1266,r1265,7;
shr.s32 	r1270,r167,5;
shl.b32 	r1271,r1270,4;
shr.s32 	r1272,r1263,2;
add.s32 	r1273,r1271,r1272;
{  cvt.rn.bf16.f32 %rs289,f2971;}
shl.b32 	r1274,r1265,4;
and.b32  	r1275,r1274,48;
xor.b32  	r1276,r1275,r1273;
add.s32 	r1277,r1276,r1266;
shl.b32 	r1278,r1277,1;
add.s32 	r1280,r208,r1278;
st.shared.u16 	[r1280],%rs289;
{  cvt.rn.bf16.f32 %rs290,f2972;}
or.b32  	r1281,r1266,64;
or.b32  	r1282,r1274,8;
and.b32  	r1283,r1282,56;
xor.b32  	r1284,r1283,r1273;
add.s32 	r1285,r1284,r1281;
shl.b32 	r1286,r1285,1;
add.s32 	r1287,r208,r1286;
st.shared.u16 	[r1287],%rs290;
add.s32 	r1288,r1273,8;
{  cvt.rn.bf16.f32 %rs291,f2973;}
xor.b32  	r1289,r1275,r1288;
add.s32 	r1290,r1289,r1266;
shl.b32 	r1291,r1290,1;
add.s32 	r1292,r208,r1291;
st.shared.u16 	[r1292],%rs291;
{  cvt.rn.bf16.f32 %rs292,f2974;}
xor.b32  	r1293,r1283,r1288;
add.s32 	r1294,r1293,r1281;
shl.b32 	r1295,r1294,1;
add.s32 	r1296,r208,r1295;
st.shared.u16 	[r1296],%rs292;
bar.sync 	0;
shr.u32 	r1297,r165,29;
add.s32 	r1298,r4,r1297;
shr.s32 	r147,r1298,3;
setp.ge.s32 	p97,r147,r39;
@p97 bra 	$L__BB10_116;
and.b32  	r1305,r1298,-8;
sub.s32 	r1306,r4,r1305;
shl.b32 	r1307,r1306,3;
add.s32 	r1308,r28,r147;
add.s32 	r1309,r1308,r24;
cvt.s64.s32 	a53,r1309;
mul.wide.s32 	a409,r1309,r152;
shl.b32 	r1310,r1,6;
cvt.s64.s32 	a410,r1310;
cvt.s64.s32 	a411,r1307;
add.s64 	a412,a411,a410;
add.s64 	a54,a412,a409;
and.b32  	r1311,r147,7;
xor.b32  	r1312,r1311,r1306;
shl.b32 	r1313,r1312,3;
shl.b32 	r1314,r147,6;
add.s32 	r1315,r1313,r1314;
shl.b32 	r1316,r1315,1;
add.s32 	r1318,r208,r1316;
mov.u32 	r1319,1;
ld.shared.v4.u32 	{r1320,r1321,r1322,r1323},[r1318];
mov.u32 	r1327,2;
shl.b64 	a413,a54,1;
add.s64 	a414,a4,a413;
ld.global.v4.u32 	{r1329,r1330,r1331,r1332},[a414];
mul.wide.s32 	a415,r1309,4;
add.s64 	a416,a3,a415;
ld.global.f32 	f2664,[a416];
mov.b32 	{%rs293,%rs296},r1320;
{ cvt.f32.bf16 f2640,%rs293;}
mov.b32 	{%rs294,%rs297},r1329;
{ cvt.f32.bf16 f2641,%rs294;}
mov.f32 	f2665,0f00000000;
fma.rn.f32 	f2666,f2640,f2641,f2665;
mul.f32 	f2642,f2664,f2640;
{ cvt.f32.bf16 f2643,%rs296;}
{ cvt.f32.bf16 f2644,%rs297;}
fma.rn.f32 	f2667,f2643,f2644,f2666;
mul.f32 	f2645,f2664,f2643;
{  cvt.rn.bf16.f32 %rs298,f2645;}
{  cvt.rn.bf16.f32 %rs295,f2642;}
mov.b32 	r148,{%rs295,%rs298};
mov.b32 	{%rs299,%rs302},r1321;
{ cvt.f32.bf16 f2646,%rs299;}
mov.b32 	{%rs300,%rs303},r1330;
{ cvt.f32.bf16 f2647,%rs300;}
fma.rn.f32 	f2668,f2646,f2647,f2667;
mul.f32 	f2648,f2664,f2646;
{ cvt.f32.bf16 f2649,%rs302;}
{ cvt.f32.bf16 f2650,%rs303;}
fma.rn.f32 	f2669,f2649,f2650,f2668;
mul.f32 	f2651,f2664,f2649;
{  cvt.rn.bf16.f32 %rs304,f2651;}
{  cvt.rn.bf16.f32 %rs301,f2648;}
mov.b32 	r149,{%rs301,%rs304};
mov.b32 	{%rs305,%rs308},r1322;
{ cvt.f32.bf16 f2652,%rs305;}
mov.b32 	{%rs306,%rs309},r1331;
{ cvt.f32.bf16 f2653,%rs306;}
fma.rn.f32 	f2670,f2652,f2653,f2669;
mul.f32 	f2654,f2664,f2652;
{ cvt.f32.bf16 f2655,%rs308;}
{ cvt.f32.bf16 f2656,%rs309;}
fma.rn.f32 	f2671,f2655,f2656,f2670;
mul.f32 	f2657,f2664,f2655;
{  cvt.rn.bf16.f32 %rs310,f2657;}
{  cvt.rn.bf16.f32 %rs307,f2654;}
mov.b32 	r150,{%rs307,%rs310};
mov.b32 	{%rs311,%rs314},r1323;
{ cvt.f32.bf16 f2658,%rs311;}
mov.b32 	{%rs312,%rs315},r1332;
{ cvt.f32.bf16 f2659,%rs312;}
fma.rn.f32 	f2672,f2658,f2659,f2671;
mul.f32 	f2660,f2664,f2658;
{ cvt.f32.bf16 f2661,%rs314;}
{ cvt.f32.bf16 f2662,%rs315;}
fma.rn.f32 	f2673,f2661,f2662,f2672;
mul.f32 	f2663,f2664,f2661;
{  cvt.rn.bf16.f32 %rs316,f2663;}
{  cvt.rn.bf16.f32 %rs313,f2660;}
mov.b32 	r151,{%rs313,%rs316};
activemask.b32 r1299;
mov.b32 	r1337,f2673;
mov.u32 	r1338,6175;
shfl.sync.bfly.b32 	r1339|p98,r1337,r1319,r1338,r1299;
mov.b32 	f2674,r1339;
add.f32 	f2675,f2673,f2674;
activemask.b32 r1300;
mov.b32 	r1340,f2675;
shfl.sync.bfly.b32 	r1341|p99,r1340,r1327,r1338,r1300;
mov.b32 	f2676,r1341;
add.f32 	f2677,f2675,f2676;
activemask.b32 r1301;
mov.b32 	r1342,f2677;
mov.u32 	r1343,4;
shfl.sync.bfly.b32 	r1344|p100,r1342,r1343,r1338,r1301;
mov.b32 	f2678,r1344;
add.f32 	f647,f2677,f2678;
and.b32  	r1345,r4,7;
setp.ne.s32 	p101,r1345,0;
@p101 bra 	$L__BB10_115;
shr.s32 	r1346,r152,31;
shr.u32 	r1347,r1346,26;
add.s32 	r1348,r152,r1347;
shr.s32 	r1349,r1348,6;
cvt.s64.s32 	a417,r1349;
mul.lo.s64 	a418,a53,a417;
cvt.s64.s32 	a419,r1;
add.s64 	a420,a418,a419;
shl.b64 	a421,a420,2;
add.s64 	a422,a2,a421;
st.global.f32 	[a422],f647;
$L__BB10_115:
add.s64 	a424,a1,a413;
st.global.v4.u32 	[a424],{r148,r149,r150,r151};
bra.uni 	$L__BB10_116;
$L__BB10_12:
setp.lt.s32 	p11,r39,49;
@p11 bra 	$L__BB10_52;
bra.uni 	$L__BB10_13;
$L__BB10_52:
setp.gt.s32 	p47,r23,0;
@p47 bra 	$L__BB10_54;
bra.uni 	$L__BB10_53;
$L__BB10_54:
shr.s32 	r679,r5,31;
shr.u32 	r680,r679,30;
add.s32 	r681,r5,r680;
and.b32  	r682,r681,2147483644;
sub.s32 	r683,r5,r682;
shl.b32 	r82,r683,1;
cvt.u64.u32 	a23,r2;
shr.u32 	r684,r1,31;
add.s32 	r685,r1,r684;
and.b32  	r686,r685,-2;
sub.s32 	r687,r1,r686;
cvt.s64.s32 	a24,r687;
mov.u32 	r1389,0;
mov.f32 	f2895,0f00000000;
shl.b32 	r703,r82,2;
mov.f32 	f2896,f2895;
mov.f32 	f2897,f2895;
mov.f32 	f2898,f2895;
mov.f32 	f2899,f2895;
mov.f32 	f2900,f2895;
mov.f32 	f2901,f2895;
mov.f32 	f2902,f2895;
mov.f32 	f2903,f2895;
mov.f32 	f2904,f2895;
mov.f32 	f2905,f2895;
mov.f32 	f2906,f2895;
mov.f32 	f2907,f2895;
mov.f32 	f2908,f2895;
mov.f32 	f2909,f2895;
mov.f32 	f2910,f2895;
mov.f32 	f2911,f2895;
mov.f32 	f2912,f2895;
mov.f32 	f2913,f2895;
mov.f32 	f2914,f2895;
mov.f32 	f2915,f2895;
mov.f32 	f2916,f2895;
mov.f32 	f2917,f2895;
mov.f32 	f2918,f2895;
$L__BB10_55:
mul.wide.u32 	a230,r1389,-1431655765;
shr.u64 	a231,a230,33;
cvt.u32.u64 	r688,a231;
and.b32  	r84,r688,1;
mul.lo.s32 	r689,r688,3;
sub.s32 	r85,r1389,r689;
shl.b32 	r690,r85,3;
mov.u32 	r691,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
add.s32 	r86,r691,r690;
$L__BB10_56:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r86],r84; selp.b32 r692,1,0,p;}
setp.eq.s32 	p48,r692,0;
@p48 bra 	$L__BB10_56;
mov.u32 	r695,0;
mad.lo.s32 	r700,r85,18432,r208;
ld.shared.f32 	f1992,[r700+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r701,r85,1152,r38;
add.s32 	r702,r701,576;
cvt.u64.u32 	a240,r702;
or.b64  	a232,a240,4611686293305294848;
cvt.u64.u32 	a241,r701;
or.b64  	a233,a241,4611686293305294848;
mov.f32 	f1848,0f00000000;
mov.f32 	f1849,f1848;
mov.f32 	f1850,f1848;
mov.f32 	f1851,f1848;
mov.f32 	f1852,f1848;
mov.f32 	f1853,f1848;
mov.f32 	f1854,f1848;
mov.f32 	f1855,f1848;
mov.f32 	f1856,f1848;
mov.f32 	f1857,f1848;
mov.f32 	f1858,f1848;
mov.f32 	f1859,f1848;
mov.f32 	f1860,f1848;
mov.f32 	f1861,f1848;
mov.f32 	f1862,f1848;
mov.f32 	f1863,f1848;
mov.f32 	f1864,f1848;
mov.f32 	f1865,f1848;
mov.f32 	f1866,f1848;
mov.f32 	f1867,f1848;
mov.f32 	f1868,f1848;
mov.f32 	f1869,f1848;
mov.f32 	f1870,f1848;
mov.f32 	f1871,f1848;
{.reg .pred p;setp.ne.u32 p,r695,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1848,f1849,f1850,f1851,f1852,f1853,f1854,f1855,f1856,f1857,f1858,f1859,f1860,f1861,f1862,f1863,f1864,f1865,f1866,f1867,f1868,f1869,f1870,f1871},a232,a233,p,1,1;}
add.s32 	r704,r700,r703;
add.s32 	r705,r701,578;
cvt.u64.u32 	a242,r705;
or.b64  	a234,a242,4611686293305294848;
add.s32 	r706,r701,2;
cvt.u64.u32 	a243,r706;
or.b64  	a235,a243,4611686293305294848;
mov.u32 	r698,1;
{.reg .pred p;setp.ne.u32 p,r698,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1848,f1849,f1850,f1851,f1852,f1853,f1854,f1855,f1856,f1857,f1858,f1859,f1860,f1861,f1862,f1863,f1864,f1865,f1866,f1867,f1868,f1869,f1870,f1871},a234,a235,p,1,1;}
add.s32 	r707,r701,580;
cvt.u64.u32 	a244,r707;
or.b64  	a236,a244,4611686293305294848;
add.s32 	r708,r701,4;
cvt.u64.u32 	a245,r708;
or.b64  	a237,a245,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r698,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1848,f1849,f1850,f1851,f1852,f1853,f1854,f1855,f1856,f1857,f1858,f1859,f1860,f1861,f1862,f1863,f1864,f1865,f1866,f1867,f1868,f1869,f1870,f1871},a236,a237,p,1,1;}
add.s32 	r709,r701,582;
cvt.u64.u32 	a246,r709;
or.b64  	a238,a246,4611686293305294848;
add.s32 	r710,r701,6;
cvt.u64.u32 	a247,r710;
or.b64  	a239,a247,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r698,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {f1848,f1849,f1850,f1851,f1852,f1853,f1854,f1855,f1856,f1857,f1858,f1859,f1860,f1861,f1862,f1863,f1864,f1865,f1866,f1867,f1868,f1869,f1870,f1871},a238,a239,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
ld.shared.v2.f32 	{f1993,f1994},[r704+8192];
mul.f32 	f1997,f1992,f1993;
fma.rn.f32 	f2918,f1848,f1997,f2918;
mul.f32 	f1998,f1992,f1994;
fma.rn.f32 	f2917,f1849,f1998,f2917;
fma.rn.f32 	f2916,f1850,f1997,f2916;
fma.rn.f32 	f2915,f1851,f1998,f2915;
ld.shared.v2.f32 	{f1999,f2000},[r704+8224];
mul.f32 	f2003,f1992,f1999;
fma.rn.f32 	f2914,f1852,f2003,f2914;
mul.f32 	f2004,f1992,f2000;
fma.rn.f32 	f2913,f1853,f2004,f2913;
fma.rn.f32 	f2912,f1854,f2003,f2912;
fma.rn.f32 	f2911,f1855,f2004,f2911;
ld.shared.v2.f32 	{f2005,f2006},[r704+8256];
mul.f32 	f2009,f1992,f2005;
fma.rn.f32 	f2910,f1856,f2009,f2910;
mul.f32 	f2010,f1992,f2006;
fma.rn.f32 	f2909,f1857,f2010,f2909;
fma.rn.f32 	f2908,f1858,f2009,f2908;
fma.rn.f32 	f2907,f1859,f2010,f2907;
ld.shared.v2.f32 	{f2011,f2012},[r704+8288];
mul.f32 	f2015,f1992,f2011;
fma.rn.f32 	f2906,f1860,f2015,f2906;
mul.f32 	f2016,f1992,f2012;
fma.rn.f32 	f2905,f1861,f2016,f2905;
fma.rn.f32 	f2904,f1862,f2015,f2904;
fma.rn.f32 	f2903,f1863,f2016,f2903;
ld.shared.v2.f32 	{f2017,f2018},[r704+8320];
mul.f32 	f2021,f1992,f2017;
fma.rn.f32 	f2902,f1864,f2021,f2902;
mul.f32 	f2022,f1992,f2018;
fma.rn.f32 	f2901,f1865,f2022,f2901;
fma.rn.f32 	f2900,f1866,f2021,f2900;
fma.rn.f32 	f2899,f1867,f2022,f2899;
ld.shared.v2.f32 	{f2023,f2024},[r704+8352];
mul.f32 	f2027,f1992,f2023;
fma.rn.f32 	f2898,f1868,f2027,f2898;
mul.f32 	f2028,f1992,f2024;
fma.rn.f32 	f2897,f1869,f2028,f2897;
fma.rn.f32 	f2896,f1870,f2027,f2896;
fma.rn.f32 	f2895,f1871,f2028,f2895;
bar.sync 	0;
@p4 bra 	$L__BB10_60;
add.s32 	r87,r1389,3;
setp.ge.s32 	p50,r87,r23;
@p50 bra 	$L__BB10_60;
mul.wide.u32 	a250,r87,-1431655765;
shr.u64 	a251,a250,33;
cvt.u32.u64 	r719,a251;
mul.lo.s32 	r720,r719,3;
sub.s32 	r721,r87,r720;
mad.lo.s32 	r722,r87,r22,r19;
mad.lo.s32 	r723,r87,r22,r21;
shl.b32 	r724,r721,3;
add.s32 	r718,r691,r724;
mov.u32 	r712,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r718],r712;
mul.wide.s32 	a252,r722,2;
or.b64  	a253,a252,a23;
mul.lo.s64 	a254,a253,9216;
add.s64 	a248,a55,a254;
mad.lo.s32 	r713,r721,18432,r208;
mov.u32 	r714,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r713],[a248],r714,[r718];
mul.wide.s32 	a255,r723,2;
add.s64 	a256,a255,a24;
mul.lo.s64 	a257,a256,9216;
add.s64 	a249,a57,a257;
add.s32 	r716,r713,9216;
mov.u32 	r717,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r716],[a249],r717,[r718];
$L__BB10_60:
add.s32 	r1389,r1389,1;
setp.lt.s32 	p51,r1389,r23;
@p51 bra 	$L__BB10_55;
bra.uni 	$L__BB10_61;
$L__BB10_91:
mov.f32 	f2959,0f00000000;
mov.f32 	f2960,f2959;
mov.f32 	f2961,f2959;
mov.f32 	f2962,f2959;
mov.f32 	f2963,f2959;
mov.f32 	f2964,f2959;
mov.f32 	f2965,f2959;
mov.f32 	f2966,f2959;
$L__BB10_99:
shr.s32 	r1098,r5,31;
shr.u32 	r1099,r1098,30;
add.s32 	r1100,r5,r1099;
and.b32  	r1101,r1100,-4;
sub.s32 	r1102,r5,r1101;
shl.b32 	r1103,r1102,1;
add.s32 	r1104,r1103,8;
shl.b32 	r1105,r1102,7;
add.s32 	r1106,r1103,9;
shr.s32 	r1110,r167,5;
shl.b32 	r1111,r1110,4;
shr.s32 	r1112,r1100,2;
add.s32 	r1113,r1111,r1112;
{  cvt.rn.bf16.f32 %rs257,f2959;}
shl.b32 	r1114,r1102,4;
and.b32  	r1115,r1114,48;
xor.b32  	r1116,r1115,r1113;
add.s32 	r1117,r1116,r1105;
shl.b32 	r1118,r1117,1;
add.s32 	r1120,r208,r1118;
st.shared.u16 	[r1120],%rs257;
{  cvt.rn.bf16.f32 %rs258,f2960;}
or.b32  	r1121,r1105,64;
or.b32  	r1122,r1114,8;
and.b32  	r1123,r1122,56;
xor.b32  	r1124,r1123,r1113;
add.s32 	r1125,r1124,r1121;
shl.b32 	r1126,r1125,1;
add.s32 	r1127,r208,r1126;
st.shared.u16 	[r1127],%rs258;
add.s32 	r1128,r1113,8;
{  cvt.rn.bf16.f32 %rs259,f2961;}
xor.b32  	r1129,r1115,r1128;
add.s32 	r1130,r1129,r1105;
shl.b32 	r1131,r1130,1;
add.s32 	r1132,r208,r1131;
st.shared.u16 	[r1132],%rs259;
{  cvt.rn.bf16.f32 %rs260,f2962;}
xor.b32  	r1133,r1123,r1128;
add.s32 	r1134,r1133,r1121;
shl.b32 	r1135,r1134,1;
add.s32 	r1136,r208,r1135;
st.shared.u16 	[r1136],%rs260;
{  cvt.rn.bf16.f32 %rs261,f2963;}
shl.b32 	r1137,r1104,6;
shl.b32 	r1138,r1104,3;
and.b32  	r1139,r1138,48;
xor.b32  	r1140,r1139,r1113;
add.s32 	r1141,r1140,r1137;
shl.b32 	r1142,r1141,1;
add.s32 	r1143,r208,r1142;
st.shared.u16 	[r1143],%rs261;
{  cvt.rn.bf16.f32 %rs262,f2964;}
shl.b32 	r1144,r1106,6;
shl.b32 	r1145,r1106,3;
and.b32  	r1146,r1145,56;
xor.b32  	r1147,r1146,r1113;
add.s32 	r1148,r1147,r1144;
shl.b32 	r1149,r1148,1;
add.s32 	r1150,r208,r1149;
st.shared.u16 	[r1150],%rs262;
{  cvt.rn.bf16.f32 %rs263,f2965;}
xor.b32  	r1151,r1139,r1128;
add.s32 	r1152,r1151,r1137;
shl.b32 	r1153,r1152,1;
add.s32 	r1154,r208,r1153;
st.shared.u16 	[r1154],%rs263;
{  cvt.rn.bf16.f32 %rs264,f2966;}
xor.b32  	r1155,r1146,r1128;
add.s32 	r1156,r1155,r1144;
shl.b32 	r1157,r1156,1;
add.s32 	r1158,r208,r1157;
st.shared.u16 	[r1158],%rs264;
bar.sync 	0;
shr.u32 	r1159,r165,29;
add.s32 	r1160,r4,r1159;
shr.s32 	r135,r1160,3;
setp.ge.s32 	p87,r135,r39;
@p87 bra 	$L__BB10_116;
and.b32  	r1167,r1160,-8;
sub.s32 	r1168,r4,r1167;
shl.b32 	r1169,r1168,3;
add.s32 	r1170,r28,r135;
add.s32 	r1171,r1170,r24;
cvt.s64.s32 	a49,r1171;
mul.wide.s32 	a365,r1171,r152;
shl.b32 	r1172,r1,6;
cvt.s64.s32 	a366,r1172;
cvt.s64.s32 	a367,r1169;
add.s64 	a368,a367,a366;
add.s64 	a50,a368,a365;
and.b32  	r1173,r135,7;
xor.b32  	r1174,r1173,r1168;
shl.b32 	r1175,r1174,3;
shl.b32 	r1176,r135,6;
add.s32 	r1177,r1175,r1176;
shl.b32 	r1178,r1177,1;
add.s32 	r1180,r208,r1178;
mov.u32 	r1181,1;
ld.shared.v4.u32 	{r1182,r1183,r1184,r1185},[r1180];
mov.u32 	r1189,2;
shl.b64 	a369,a50,1;
add.s64 	a370,a4,a369;
ld.global.v4.u32 	{r1191,r1192,r1193,r1194},[a370];
mul.wide.s32 	a371,r1171,4;
add.s64 	a372,a3,a371;
ld.global.f32 	f2574,[a372];
mov.b32 	{%rs265,%rs268},r1182;
{ cvt.f32.bf16 f2550,%rs265;}
mov.b32 	{%rs266,%rs269},r1191;
{ cvt.f32.bf16 f2551,%rs266;}
mov.f32 	f2575,0f00000000;
fma.rn.f32 	f2576,f2550,f2551,f2575;
mul.f32 	f2552,f2574,f2550;
{ cvt.f32.bf16 f2553,%rs268;}
{ cvt.f32.bf16 f2554,%rs269;}
fma.rn.f32 	f2577,f2553,f2554,f2576;
mul.f32 	f2555,f2574,f2553;
{  cvt.rn.bf16.f32 %rs270,f2555;}
{  cvt.rn.bf16.f32 %rs267,f2552;}
mov.b32 	r136,{%rs267,%rs270};
mov.b32 	{%rs271,%rs274},r1183;
{ cvt.f32.bf16 f2556,%rs271;}
mov.b32 	{%rs272,%rs275},r1192;
{ cvt.f32.bf16 f2557,%rs272;}
fma.rn.f32 	f2578,f2556,f2557,f2577;
mul.f32 	f2558,f2574,f2556;
{ cvt.f32.bf16 f2559,%rs274;}
{ cvt.f32.bf16 f2560,%rs275;}
fma.rn.f32 	f2579,f2559,f2560,f2578;
mul.f32 	f2561,f2574,f2559;
{  cvt.rn.bf16.f32 %rs276,f2561;}
{  cvt.rn.bf16.f32 %rs273,f2558;}
mov.b32 	r137,{%rs273,%rs276};
mov.b32 	{%rs277,%rs280},r1184;
{ cvt.f32.bf16 f2562,%rs277;}
mov.b32 	{%rs278,%rs281},r1193;
{ cvt.f32.bf16 f2563,%rs278;}
fma.rn.f32 	f2580,f2562,f2563,f2579;
mul.f32 	f2564,f2574,f2562;
{ cvt.f32.bf16 f2565,%rs280;}
{ cvt.f32.bf16 f2566,%rs281;}
fma.rn.f32 	f2581,f2565,f2566,f2580;
mul.f32 	f2567,f2574,f2565;
{  cvt.rn.bf16.f32 %rs282,f2567;}
{  cvt.rn.bf16.f32 %rs279,f2564;}
mov.b32 	r138,{%rs279,%rs282};
mov.b32 	{%rs283,%rs286},r1185;
{ cvt.f32.bf16 f2568,%rs283;}
mov.b32 	{%rs284,%rs287},r1194;
{ cvt.f32.bf16 f2569,%rs284;}
fma.rn.f32 	f2582,f2568,f2569,f2581;
mul.f32 	f2570,f2574,f2568;
{ cvt.f32.bf16 f2571,%rs286;}
{ cvt.f32.bf16 f2572,%rs287;}
fma.rn.f32 	f2583,f2571,f2572,f2582;
mul.f32 	f2573,f2574,f2571;
{  cvt.rn.bf16.f32 %rs288,f2573;}
{  cvt.rn.bf16.f32 %rs285,f2570;}
mov.b32 	r139,{%rs285,%rs288};
activemask.b32 r1161;
mov.b32 	r1199,f2583;
mov.u32 	r1200,6175;
shfl.sync.bfly.b32 	r1201|p88,r1199,r1181,r1200,r1161;
mov.b32 	f2584,r1201;
add.f32 	f2585,f2583,f2584;
activemask.b32 r1162;
mov.b32 	r1202,f2585;
shfl.sync.bfly.b32 	r1203|p89,r1202,r1189,r1200,r1162;
mov.b32 	f2586,r1203;
add.f32 	f2587,f2585,f2586;
activemask.b32 r1163;
mov.b32 	r1204,f2587;
mov.u32 	r1205,4;
shfl.sync.bfly.b32 	r1206|p90,r1204,r1205,r1200,r1163;
mov.b32 	f2588,r1206;
add.f32 	f634,f2587,f2588;
and.b32  	r1207,r4,7;
setp.ne.s32 	p91,r1207,0;
@p91 bra 	$L__BB10_102;
shr.s32 	r1208,r152,31;
shr.u32 	r1209,r1208,26;
add.s32 	r1210,r152,r1209;
shr.s32 	r1211,r1210,6;
cvt.s64.s32 	a373,r1211;
mul.lo.s64 	a374,a49,a373;
cvt.s64.s32 	a375,r1;
add.s64 	a376,a374,a375;
shl.b64 	a377,a376,2;
add.s64 	a378,a2,a377;
st.global.f32 	[a378],f634;
$L__BB10_102:
add.s64 	a380,a1,a369;
st.global.v4.u32 	[a380],{r136,r137,r138,r139};
bra.uni 	$L__BB10_116;
$L__BB10_13:
shr.u32 	r216,r165,25;
add.s32 	r217,r4,r216;
and.b32  	r218,r217,-128;
sub.s32 	r219,r4,r218;
shr.s32 	r220,r219,31;
shr.u32 	r221,r220,27;
add.s32 	r222,r219,r221;
shr.s32 	r223,r222,5;
shl.b32 	r224,r223,4;
shr.s32 	r225,r5,31;
shr.u32 	r226,r225,30;
add.s32 	r227,r5,r226;
shr.s32 	r40,r227,2;
add.s32 	r228,r40,r28;
add.s32 	r41,r228,r224;
setp.eq.s32 	p12,r23,0;
mov.f32 	f2839,0f00000000;
mov.f32 	f2840,f2839;
mov.f32 	f2841,f2839;
mov.f32 	f2842,f2839;
mov.f32 	f2843,f2839;
mov.f32 	f2844,f2839;
mov.f32 	f2845,f2839;
mov.f32 	f2846,f2839;
mov.f32 	f2847,f2839;
mov.f32 	f2848,f2839;
mov.f32 	f2849,f2839;
mov.f32 	f2850,f2839;
mov.f32 	f2851,f2839;
mov.f32 	f2852,f2839;
mov.f32 	f2853,f2839;
mov.f32 	f2854,f2839;
mov.f32 	f2855,f2839;
mov.f32 	f2856,f2839;
mov.f32 	f2857,f2839;
mov.f32 	f2858,f2839;
mov.f32 	f2859,f2839;
mov.f32 	f2860,f2839;
mov.f32 	f2861,f2839;
mov.f32 	f2862,f2839;
mov.f32 	f2863,f2839;
mov.f32 	f2864,f2839;
mov.f32 	f2865,f2839;
mov.f32 	f2866,f2839;
mov.f32 	f2867,f2839;
mov.f32 	f2868,f2839;
mov.f32 	f2869,f2839;
mov.f32 	f2870,f2839;
@p12 bra 	$L__BB10_36;
$L__BB10_14:
mov.u32 	r230,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mov.u32 	r231,0;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r230],r231; selp.b32 r229,1,0,p;}
setp.eq.s32 	p13,r229,0;
@p13 bra 	$L__BB10_14;
wgmma.fence.sync.aligned;
cvt.u64.u32 	a85,r38;
or.b64  	a77,a85,4611686293305294848;
add.s32 	r236,r38,576;
cvt.u64.u32 	a86,r236;
or.b64  	a78,a86,4611686293305294848;
mov.f32 	f2775,0f00000000;
mov.f32 	f2742,f2775;
mov.f32 	f2741,f2775;
mov.f32 	f2740,f2775;
mov.f32 	f2739,f2775;
mov.f32 	f2738,f2775;
mov.f32 	f2737,f2775;
mov.f32 	f2736,f2775;
mov.f32 	f2735,f2775;
mov.f32 	f2734,f2775;
mov.f32 	f2733,f2775;
mov.f32 	f2732,f2775;
mov.f32 	f2731,f2775;
mov.f32 	f2730,f2775;
mov.f32 	f2729,f2775;
mov.f32 	f2728,f2775;
mov.f32 	f2727,f2775;
mov.f32 	f2726,f2775;
mov.f32 	f2725,f2775;
mov.f32 	f2724,f2775;
mov.f32 	f2723,f2775;
mov.f32 	f2722,f2775;
mov.f32 	f2721,f2775;
mov.f32 	f2720,f2775;
mov.f32 	f2719,f2775;
mov.f32 	f2718,f2775;
mov.f32 	f2717,f2775;
mov.f32 	f2716,f2775;
mov.f32 	f2715,f2775;
mov.f32 	f2714,f2775;
mov.f32 	f2713,f2775;
mov.f32 	f2712,f2775;
mov.f32 	f2711,f2775;
{.reg .pred p;setp.ne.u32 p,r231,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a77,a78,p,1,1;}
add.s32 	r237,r38,2;
cvt.u64.u32 	a87,r237;
or.b64  	a79,a87,4611686293305294848;
add.s32 	r238,r38,578;
cvt.u64.u32 	a88,r238;
or.b64  	a80,a88,4611686293305294848;
mov.u32 	r1386,1;
{.reg .pred p;setp.ne.u32 p,r1386,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a79,a80,p,1,1;}
add.s32 	r239,r38,4;
cvt.u64.u32 	a89,r239;
or.b64  	a81,a89,4611686293305294848;
add.s32 	r240,r38,580;
cvt.u64.u32 	a90,r240;
or.b64  	a82,a90,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1386,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a81,a82,p,1,1;}
add.s32 	r241,r38,6;
cvt.u64.u32 	a91,r241;
or.b64  	a83,a91,4611686293305294848;
add.s32 	r242,r38,582;
cvt.u64.u32 	a92,r242;
or.b64  	a84,a92,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r1386,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a83,a84,p,1,1;}
wgmma.commit_group.sync.aligned;
setp.eq.s32 	p14,r23,1;
@p14 bra 	$L__BB10_32;
bra.uni 	$L__BB10_16;
$L__BB10_32:
mov.u32 	r1388,0;
mov.f32 	f2776,f2775;
mov.f32 	f2777,f2775;
mov.f32 	f2778,f2775;
mov.f32 	f2779,f2775;
mov.f32 	f2780,f2775;
mov.f32 	f2781,f2775;
mov.f32 	f2782,f2775;
mov.f32 	f2783,f2775;
mov.f32 	f2784,f2775;
mov.f32 	f2785,f2775;
mov.f32 	f2786,f2775;
mov.f32 	f2787,f2775;
mov.f32 	f2788,f2775;
mov.f32 	f2789,f2775;
mov.f32 	f2790,f2775;
mov.f32 	f2791,f2775;
mov.f32 	f2792,f2775;
mov.f32 	f2793,f2775;
mov.f32 	f2794,f2775;
mov.f32 	f2795,f2775;
mov.f32 	f2796,f2775;
mov.f32 	f2797,f2775;
mov.f32 	f2798,f2775;
mov.f32 	f2799,f2775;
mov.f32 	f2800,f2775;
mov.f32 	f2801,f2775;
mov.f32 	f2802,f2775;
mov.f32 	f2803,f2775;
mov.f32 	f2804,f2775;
mov.f32 	f2805,f2775;
mov.f32 	f2806,f2775;
bra.uni 	$L__BB10_33;
$L__BB10_74:
mov.f32 	f2935,0f00000000;
mov.f32 	f2936,f2935;
mov.f32 	f2937,f2935;
mov.f32 	f2938,f2935;
mov.f32 	f2939,f2935;
mov.f32 	f2940,f2935;
mov.f32 	f2941,f2935;
mov.f32 	f2942,f2935;
mov.f32 	f2943,f2935;
mov.f32 	f2944,f2935;
mov.f32 	f2945,f2935;
mov.f32 	f2946,f2935;
mov.f32 	f2947,f2935;
mov.f32 	f2948,f2935;
mov.f32 	f2949,f2935;
mov.f32 	f2950,f2935;
$L__BB10_82:
shr.s32 	r930,r5,31;
shr.u32 	r931,r930,30;
add.s32 	r932,r5,r931;
and.b32  	r933,r932,-4;
sub.s32 	r934,r5,r933;
shl.b32 	r935,r934,7;
shr.s32 	r939,r167,5;
shl.b32 	r940,r939,4;
shr.s32 	r941,r932,2;
add.s32 	r942,r940,r941;
shl.b32 	r943,r934,4;
and.b32  	r944,r943,48;
{  cvt.rn.bf16.f32 %rs193,f2950;}
xor.b32  	r945,r944,r942;
add.s32 	r946,r945,r935;
shl.b32 	r947,r946,1;
add.s32 	r949,r208,r947;
st.shared.u16 	[r949],%rs193;
{  cvt.rn.bf16.f32 %rs194,f2949;}
or.b32  	r950,r944,8;
xor.b32  	r951,r950,r942;
add.s32 	r952,r935,r951;
shl.b32 	r953,r952,1;
add.s32 	r954,r208,r953;
st.shared.u16 	[r954+128],%rs194;
add.s32 	r955,r942,8;
{  cvt.rn.bf16.f32 %rs195,f2948;}
xor.b32  	r956,r944,r955;
add.s32 	r957,r956,r935;
shl.b32 	r958,r957,1;
add.s32 	r959,r208,r958;
st.shared.u16 	[r959],%rs195;
{  cvt.rn.bf16.f32 %rs196,f2947;}
xor.b32  	r960,r950,r955;
add.s32 	r961,r935,r960;
shl.b32 	r962,r961,1;
add.s32 	r963,r208,r962;
st.shared.u16 	[r963+128],%rs196;
{  cvt.rn.bf16.f32 %rs197,f2946;}
st.shared.u16 	[r949+1024],%rs197;
{  cvt.rn.bf16.f32 %rs198,f2945;}
st.shared.u16 	[r954+1152],%rs198;
{  cvt.rn.bf16.f32 %rs199,f2944;}
st.shared.u16 	[r959+1024],%rs199;
{  cvt.rn.bf16.f32 %rs200,f2943;}
st.shared.u16 	[r963+1152],%rs200;
{  cvt.rn.bf16.f32 %rs201,f2942;}
st.shared.u16 	[r949+2048],%rs201;
{  cvt.rn.bf16.f32 %rs202,f2941;}
st.shared.u16 	[r954+2176],%rs202;
{  cvt.rn.bf16.f32 %rs203,f2940;}
st.shared.u16 	[r959+2048],%rs203;
{  cvt.rn.bf16.f32 %rs204,f2939;}
st.shared.u16 	[r963+2176],%rs204;
{  cvt.rn.bf16.f32 %rs205,f2938;}
st.shared.u16 	[r949+3072],%rs205;
{  cvt.rn.bf16.f32 %rs206,f2937;}
st.shared.u16 	[r954+3200],%rs206;
{  cvt.rn.bf16.f32 %rs207,f2936;}
st.shared.u16 	[r959+3072],%rs207;
{  cvt.rn.bf16.f32 %rs208,f2935;}
st.shared.u16 	[r963+3200],%rs208;
bar.sync 	0;
shr.u32 	r964,r165,29;
add.s32 	r965,r4,r964;
and.b32  	r966,r965,536870904;
sub.s32 	r967,r4,r966;
shl.b32 	r115,r967,3;
cvt.s64.s32 	a38,r152;
shl.b32 	r968,r1,6;
cvt.s64.s32 	a316,r968;
cvt.s64.s32 	a317,r115;
add.s64 	a39,a317,a316;
and.b32  	r116,r4,7;
shr.s32 	r969,r152,31;
shr.u32 	r970,r969,26;
add.s32 	r971,r152,r970;
shr.s32 	r972,r971,6;
cvt.s64.s32 	a40,r972;
cvt.s64.s32 	a41,r1;
shr.s32 	r117,r965,3;
setp.ge.s32 	p72,r117,r39;
add.s32 	r118,r24,r28;
add.s32 	r973,r118,r117;
cvt.s64.s32 	a42,r973;
mul.wide.s32 	a318,r973,4;
add.s64 	a43,a3,a318;
@p72 bra 	$L__BB10_86;
setp.ne.s32 	p73,r116,0;
mul.lo.s64 	a319,a42,a38;
add.s64 	a44,a39,a319;
shl.b32 	r977,r117,3;
and.b32  	r978,r977,56;
xor.b32  	r979,r978,r115;
shl.b32 	r980,r117,6;
add.s32 	r981,r979,r980;
shl.b32 	r982,r981,1;
add.s32 	r984,r208,r982;
mov.u32 	r985,1;
ld.shared.v4.u32 	{r986,r987,r988,r989},[r984];
mov.u32 	r993,2;
shl.b64 	a320,a44,1;
add.s64 	a321,a4,a320;
ld.global.v4.u32 	{r995,r996,r997,r998},[a321];
ld.global.f32 	f2395,[a43];
mov.b32 	{%rs209,%rs212},r986;
{ cvt.f32.bf16 f2371,%rs209;}
mov.b32 	{%rs210,%rs213},r995;
{ cvt.f32.bf16 f2372,%rs210;}
mov.f32 	f2396,0f00000000;
fma.rn.f32 	f2397,f2371,f2372,f2396;
mul.f32 	f2373,f2395,f2371;
{ cvt.f32.bf16 f2374,%rs212;}
{ cvt.f32.bf16 f2375,%rs213;}
fma.rn.f32 	f2398,f2374,f2375,f2397;
mul.f32 	f2376,f2395,f2374;
{  cvt.rn.bf16.f32 %rs214,f2376;}
{  cvt.rn.bf16.f32 %rs211,f2373;}
mov.b32 	r119,{%rs211,%rs214};
mov.b32 	{%rs215,%rs218},r987;
{ cvt.f32.bf16 f2377,%rs215;}
mov.b32 	{%rs216,%rs219},r996;
{ cvt.f32.bf16 f2378,%rs216;}
fma.rn.f32 	f2399,f2377,f2378,f2398;
mul.f32 	f2379,f2395,f2377;
{ cvt.f32.bf16 f2380,%rs218;}
{ cvt.f32.bf16 f2381,%rs219;}
fma.rn.f32 	f2400,f2380,f2381,f2399;
mul.f32 	f2382,f2395,f2380;
{  cvt.rn.bf16.f32 %rs220,f2382;}
{  cvt.rn.bf16.f32 %rs217,f2379;}
mov.b32 	r120,{%rs217,%rs220};
mov.b32 	{%rs221,%rs224},r988;
{ cvt.f32.bf16 f2383,%rs221;}
mov.b32 	{%rs222,%rs225},r997;
{ cvt.f32.bf16 f2384,%rs222;}
fma.rn.f32 	f2401,f2383,f2384,f2400;
mul.f32 	f2385,f2395,f2383;
{ cvt.f32.bf16 f2386,%rs224;}
{ cvt.f32.bf16 f2387,%rs225;}
fma.rn.f32 	f2402,f2386,f2387,f2401;
mul.f32 	f2388,f2395,f2386;
{  cvt.rn.bf16.f32 %rs226,f2388;}
{  cvt.rn.bf16.f32 %rs223,f2385;}
mov.b32 	r121,{%rs223,%rs226};
mov.b32 	{%rs227,%rs230},r989;
{ cvt.f32.bf16 f2389,%rs227;}
mov.b32 	{%rs228,%rs231},r998;
{ cvt.f32.bf16 f2390,%rs228;}
fma.rn.f32 	f2403,f2389,f2390,f2402;
mul.f32 	f2391,f2395,f2389;
{ cvt.f32.bf16 f2392,%rs230;}
{ cvt.f32.bf16 f2393,%rs231;}
fma.rn.f32 	f2404,f2392,f2393,f2403;
mul.f32 	f2394,f2395,f2392;
{  cvt.rn.bf16.f32 %rs232,f2394;}
{  cvt.rn.bf16.f32 %rs229,f2391;}
mov.b32 	r122,{%rs229,%rs232};
activemask.b32 r974;
mov.b32 	r1003,f2404;
mov.u32 	r1004,6175;
shfl.sync.bfly.b32 	r1005|p74,r1003,r985,r1004,r974;
mov.b32 	f2405,r1005;
add.f32 	f2406,f2404,f2405;
activemask.b32 r975;
mov.b32 	r1006,f2406;
shfl.sync.bfly.b32 	r1007|p75,r1006,r993,r1004,r975;
mov.b32 	f2407,r1007;
add.f32 	f2408,f2406,f2407;
activemask.b32 r976;
mov.b32 	r1008,f2408;
mov.u32 	r1009,4;
shfl.sync.bfly.b32 	r1010|p76,r1008,r1009,r1004,r976;
mov.b32 	f2409,r1010;
add.f32 	f608,f2408,f2409;
@p73 bra 	$L__BB10_85;
mul.lo.s64 	a322,a42,a40;
add.s64 	a323,a322,a41;
shl.b64 	a324,a323,2;
add.s64 	a325,a2,a324;
st.global.f32 	[a325],f608;
$L__BB10_85:
add.s64 	a327,a1,a320;
st.global.v4.u32 	[a327],{r119,r120,r121,r122};
$L__BB10_86:
add.s32 	r123,r117,16;
setp.ge.s32 	p77,r123,r39;
@p77 bra 	$L__BB10_116;
setp.ne.s32 	p78,r116,0;
add.s32 	r1014,r118,r123;
cvt.s64.s32 	a45,r1014;
mul.lo.s64 	a328,a45,a38;
add.s64 	a46,a39,a328;
shl.b32 	r1015,r123,3;
and.b32  	r1016,r1015,56;
xor.b32  	r1017,r1016,r115;
shl.b32 	r1018,r123,6;
add.s32 	r1019,r1017,r1018;
shl.b32 	r1020,r1019,1;
add.s32 	r1022,r208,r1020;
mov.u32 	r1023,1;
ld.shared.v4.u32 	{r1024,r1025,r1026,r1027},[r1022];
mov.u32 	r1031,2;
shl.b64 	a329,a46,1;
add.s64 	a330,a4,a329;
ld.global.v4.u32 	{r1033,r1034,r1035,r1036},[a330];
ld.global.f32 	f2434,[a43+64];
mov.b32 	{%rs233,%rs236},r1024;
{ cvt.f32.bf16 f2410,%rs233;}
mov.b32 	{%rs234,%rs237},r1033;
{ cvt.f32.bf16 f2411,%rs234;}
mov.f32 	f2435,0f00000000;
fma.rn.f32 	f2436,f2410,f2411,f2435;
mul.f32 	f2412,f2434,f2410;
{ cvt.f32.bf16 f2413,%rs236;}
{ cvt.f32.bf16 f2414,%rs237;}
fma.rn.f32 	f2437,f2413,f2414,f2436;
mul.f32 	f2415,f2434,f2413;
{  cvt.rn.bf16.f32 %rs238,f2415;}
{  cvt.rn.bf16.f32 %rs235,f2412;}
mov.b32 	r124,{%rs235,%rs238};
mov.b32 	{%rs239,%rs242},r1025;
{ cvt.f32.bf16 f2416,%rs239;}
mov.b32 	{%rs240,%rs243},r1034;
{ cvt.f32.bf16 f2417,%rs240;}
fma.rn.f32 	f2438,f2416,f2417,f2437;
mul.f32 	f2418,f2434,f2416;
{ cvt.f32.bf16 f2419,%rs242;}
{ cvt.f32.bf16 f2420,%rs243;}
fma.rn.f32 	f2439,f2419,f2420,f2438;
mul.f32 	f2421,f2434,f2419;
{  cvt.rn.bf16.f32 %rs244,f2421;}
{  cvt.rn.bf16.f32 %rs241,f2418;}
mov.b32 	r125,{%rs241,%rs244};
mov.b32 	{%rs245,%rs248},r1026;
{ cvt.f32.bf16 f2422,%rs245;}
mov.b32 	{%rs246,%rs249},r1035;
{ cvt.f32.bf16 f2423,%rs246;}
fma.rn.f32 	f2440,f2422,f2423,f2439;
mul.f32 	f2424,f2434,f2422;
{ cvt.f32.bf16 f2425,%rs248;}
{ cvt.f32.bf16 f2426,%rs249;}
fma.rn.f32 	f2441,f2425,f2426,f2440;
mul.f32 	f2427,f2434,f2425;
{  cvt.rn.bf16.f32 %rs250,f2427;}
{  cvt.rn.bf16.f32 %rs247,f2424;}
mov.b32 	r126,{%rs247,%rs250};
mov.b32 	{%rs251,%rs254},r1027;
{ cvt.f32.bf16 f2428,%rs251;}
mov.b32 	{%rs252,%rs255},r1036;
{ cvt.f32.bf16 f2429,%rs252;}
fma.rn.f32 	f2442,f2428,f2429,f2441;
mul.f32 	f2430,f2434,f2428;
{ cvt.f32.bf16 f2431,%rs254;}
{ cvt.f32.bf16 f2432,%rs255;}
fma.rn.f32 	f2443,f2431,f2432,f2442;
mul.f32 	f2433,f2434,f2431;
{  cvt.rn.bf16.f32 %rs256,f2433;}
{  cvt.rn.bf16.f32 %rs253,f2430;}
mov.b32 	r127,{%rs253,%rs256};
activemask.b32 r1011;
mov.b32 	r1041,f2443;
mov.u32 	r1042,6175;
shfl.sync.bfly.b32 	r1043|p79,r1041,r1023,r1042,r1011;
mov.b32 	f2444,r1043;
add.f32 	f2445,f2443,f2444;
activemask.b32 r1012;
mov.b32 	r1044,f2445;
shfl.sync.bfly.b32 	r1045|p80,r1044,r1031,r1042,r1012;
mov.b32 	f2446,r1045;
add.f32 	f2447,f2445,f2446;
activemask.b32 r1013;
mov.b32 	r1046,f2447;
mov.u32 	r1047,4;
shfl.sync.bfly.b32 	r1048|p81,r1046,r1047,r1042,r1013;
mov.b32 	f2448,r1048;
add.f32 	f609,f2447,f2448;
@p78 bra 	$L__BB10_89;
mul.lo.s64 	a331,a45,a40;
add.s64 	a332,a331,a41;
shl.b64 	a333,a332,2;
add.s64 	a334,a2,a333;
st.global.f32 	[a334],f609;
$L__BB10_89:
add.s64 	a336,a1,a329;
st.global.v4.u32 	[a336],{r124,r125,r126,r127};
bra.uni 	$L__BB10_116;
$L__BB10_53:
mov.f32 	f2895,0f00000000;
mov.f32 	f2896,f2895;
mov.f32 	f2897,f2895;
mov.f32 	f2898,f2895;
mov.f32 	f2899,f2895;
mov.f32 	f2900,f2895;
mov.f32 	f2901,f2895;
mov.f32 	f2902,f2895;
mov.f32 	f2903,f2895;
mov.f32 	f2904,f2895;
mov.f32 	f2905,f2895;
mov.f32 	f2906,f2895;
mov.f32 	f2907,f2895;
mov.f32 	f2908,f2895;
mov.f32 	f2909,f2895;
mov.f32 	f2910,f2895;
mov.f32 	f2911,f2895;
mov.f32 	f2912,f2895;
mov.f32 	f2913,f2895;
mov.f32 	f2914,f2895;
mov.f32 	f2915,f2895;
mov.f32 	f2916,f2895;
mov.f32 	f2917,f2895;
mov.f32 	f2918,f2895;
$L__BB10_61:
shr.s32 	r727,r5,31;
shr.u32 	r728,r727,30;
add.s32 	r729,r5,r728;
and.b32  	r730,r729,-4;
sub.s32 	r731,r5,r730;
shl.b32 	r732,r731,7;
shr.s32 	r736,r167,5;
shl.b32 	r737,r736,4;
shr.s32 	r738,r729,2;
add.s32 	r739,r737,r738;
shl.b32 	r740,r731,4;
and.b32  	r741,r740,48;
{  cvt.rn.bf16.f32 %rs97,f2918;}
xor.b32  	r742,r741,r739;
add.s32 	r743,r742,r732;
shl.b32 	r744,r743,1;
add.s32 	r746,r208,r744;
st.shared.u16 	[r746],%rs97;
{  cvt.rn.bf16.f32 %rs98,f2917;}
or.b32  	r747,r741,8;
xor.b32  	r748,r747,r739;
add.s32 	r749,r732,r748;
shl.b32 	r750,r749,1;
add.s32 	r751,r208,r750;
st.shared.u16 	[r751+128],%rs98;
add.s32 	r752,r739,8;
{  cvt.rn.bf16.f32 %rs99,f2916;}
xor.b32  	r753,r741,r752;
add.s32 	r754,r753,r732;
shl.b32 	r755,r754,1;
add.s32 	r756,r208,r755;
st.shared.u16 	[r756],%rs99;
{  cvt.rn.bf16.f32 %rs100,f2915;}
xor.b32  	r757,r747,r752;
add.s32 	r758,r732,r757;
shl.b32 	r759,r758,1;
add.s32 	r760,r208,r759;
st.shared.u16 	[r760+128],%rs100;
{  cvt.rn.bf16.f32 %rs101,f2914;}
st.shared.u16 	[r746+1024],%rs101;
{  cvt.rn.bf16.f32 %rs102,f2913;}
st.shared.u16 	[r751+1152],%rs102;
{  cvt.rn.bf16.f32 %rs103,f2912;}
st.shared.u16 	[r756+1024],%rs103;
{  cvt.rn.bf16.f32 %rs104,f2911;}
st.shared.u16 	[r760+1152],%rs104;
{  cvt.rn.bf16.f32 %rs105,f2910;}
st.shared.u16 	[r746+2048],%rs105;
{  cvt.rn.bf16.f32 %rs106,f2909;}
st.shared.u16 	[r751+2176],%rs106;
{  cvt.rn.bf16.f32 %rs107,f2908;}
st.shared.u16 	[r756+2048],%rs107;
{  cvt.rn.bf16.f32 %rs108,f2907;}
st.shared.u16 	[r760+2176],%rs108;
{  cvt.rn.bf16.f32 %rs109,f2906;}
st.shared.u16 	[r746+3072],%rs109;
{  cvt.rn.bf16.f32 %rs110,f2905;}
st.shared.u16 	[r751+3200],%rs110;
{  cvt.rn.bf16.f32 %rs111,f2904;}
st.shared.u16 	[r756+3072],%rs111;
{  cvt.rn.bf16.f32 %rs112,f2903;}
st.shared.u16 	[r760+3200],%rs112;
{  cvt.rn.bf16.f32 %rs113,f2902;}
st.shared.u16 	[r746+4096],%rs113;
{  cvt.rn.bf16.f32 %rs114,f2901;}
st.shared.u16 	[r751+4224],%rs114;
{  cvt.rn.bf16.f32 %rs115,f2900;}
st.shared.u16 	[r756+4096],%rs115;
{  cvt.rn.bf16.f32 %rs116,f2899;}
st.shared.u16 	[r760+4224],%rs116;
{  cvt.rn.bf16.f32 %rs117,f2898;}
st.shared.u16 	[r746+5120],%rs117;
{  cvt.rn.bf16.f32 %rs118,f2897;}
st.shared.u16 	[r751+5248],%rs118;
{  cvt.rn.bf16.f32 %rs119,f2896;}
st.shared.u16 	[r756+5120],%rs119;
{  cvt.rn.bf16.f32 %rs120,f2895;}
st.shared.u16 	[r760+5248],%rs120;
bar.sync 	0;
shr.u32 	r761,r165,29;
add.s32 	r762,r4,r761;
and.b32  	r763,r762,536870904;
sub.s32 	r764,r4,r763;
shl.b32 	r89,r764,3;
cvt.s64.s32 	a25,r152;
shl.b32 	r765,r1,6;
cvt.s64.s32 	a258,r765;
cvt.s64.s32 	a259,r89;
add.s64 	a26,a259,a258;
and.b32  	r90,r4,7;
shr.s32 	r766,r152,31;
shr.u32 	r767,r766,26;
add.s32 	r768,r152,r767;
shr.s32 	r769,r768,6;
cvt.s64.s32 	a27,r769;
cvt.s64.s32 	a28,r1;
shr.s32 	r91,r762,3;
and.b32  	r92,r91,7;
setp.ge.s32 	p52,r91,r39;
add.s32 	r93,r24,r28;
add.s32 	r770,r93,r91;
cvt.s64.s32 	a29,r770;
mul.wide.s32 	a260,r770,4;
add.s64 	a30,a3,a260;
@p52 bra 	$L__BB10_65;
setp.ne.s32 	p53,r90,0;
mul.lo.s64 	a261,a29,a25;
add.s64 	a31,a26,a261;
shl.b32 	r774,r92,3;
xor.b32  	r775,r774,r89;
shl.b32 	r776,r91,6;
add.s32 	r777,r775,r776;
shl.b32 	r778,r777,1;
add.s32 	r780,r208,r778;
mov.u32 	r781,1;
ld.shared.v4.u32 	{r782,r783,r784,r785},[r780];
mov.u32 	r789,2;
shl.b64 	a262,a31,1;
add.s64 	a263,a4,a262;
ld.global.v4.u32 	{r791,r792,r793,r794},[a263];
ld.global.f32 	f2077,[a30];
mov.b32 	{%rs121,%rs124},r782;
{ cvt.f32.bf16 f2053,%rs121;}
mov.b32 	{%rs122,%rs125},r791;
{ cvt.f32.bf16 f2054,%rs122;}
mov.f32 	f2078,0f00000000;
fma.rn.f32 	f2079,f2053,f2054,f2078;
mul.f32 	f2055,f2077,f2053;
{ cvt.f32.bf16 f2056,%rs124;}
{ cvt.f32.bf16 f2057,%rs125;}
fma.rn.f32 	f2080,f2056,f2057,f2079;
mul.f32 	f2058,f2077,f2056;
{  cvt.rn.bf16.f32 %rs126,f2058;}
{  cvt.rn.bf16.f32 %rs123,f2055;}
mov.b32 	r94,{%rs123,%rs126};
mov.b32 	{%rs127,%rs130},r783;
{ cvt.f32.bf16 f2059,%rs127;}
mov.b32 	{%rs128,%rs131},r792;
{ cvt.f32.bf16 f2060,%rs128;}
fma.rn.f32 	f2081,f2059,f2060,f2080;
mul.f32 	f2061,f2077,f2059;
{ cvt.f32.bf16 f2062,%rs130;}
{ cvt.f32.bf16 f2063,%rs131;}
fma.rn.f32 	f2082,f2062,f2063,f2081;
mul.f32 	f2064,f2077,f2062;
{  cvt.rn.bf16.f32 %rs132,f2064;}
{  cvt.rn.bf16.f32 %rs129,f2061;}
mov.b32 	r95,{%rs129,%rs132};
mov.b32 	{%rs133,%rs136},r784;
{ cvt.f32.bf16 f2065,%rs133;}
mov.b32 	{%rs134,%rs137},r793;
{ cvt.f32.bf16 f2066,%rs134;}
fma.rn.f32 	f2083,f2065,f2066,f2082;
mul.f32 	f2067,f2077,f2065;
{ cvt.f32.bf16 f2068,%rs136;}
{ cvt.f32.bf16 f2069,%rs137;}
fma.rn.f32 	f2084,f2068,f2069,f2083;
mul.f32 	f2070,f2077,f2068;
{  cvt.rn.bf16.f32 %rs138,f2070;}
{  cvt.rn.bf16.f32 %rs135,f2067;}
mov.b32 	r96,{%rs135,%rs138};
mov.b32 	{%rs139,%rs142},r785;
{ cvt.f32.bf16 f2071,%rs139;}
mov.b32 	{%rs140,%rs143},r794;
{ cvt.f32.bf16 f2072,%rs140;}
fma.rn.f32 	f2085,f2071,f2072,f2084;
mul.f32 	f2073,f2077,f2071;
{ cvt.f32.bf16 f2074,%rs142;}
{ cvt.f32.bf16 f2075,%rs143;}
fma.rn.f32 	f2086,f2074,f2075,f2085;
mul.f32 	f2076,f2077,f2074;
{  cvt.rn.bf16.f32 %rs144,f2076;}
{  cvt.rn.bf16.f32 %rs141,f2073;}
mov.b32 	r97,{%rs141,%rs144};
activemask.b32 r771;
mov.b32 	r799,f2086;
mov.u32 	r800,6175;
shfl.sync.bfly.b32 	r801|p54,r799,r781,r800,r771;
mov.b32 	f2087,r801;
add.f32 	f2088,f2086,f2087;
activemask.b32 r772;
mov.b32 	r802,f2088;
shfl.sync.bfly.b32 	r803|p55,r802,r789,r800,r772;
mov.b32 	f2089,r803;
add.f32 	f2090,f2088,f2089;
activemask.b32 r773;
mov.b32 	r804,f2090;
mov.u32 	r805,4;
shfl.sync.bfly.b32 	r806|p56,r804,r805,r800,r773;
mov.b32 	f2091,r806;
add.f32 	f557,f2090,f2091;
@p53 bra 	$L__BB10_64;
mul.lo.s64 	a264,a29,a27;
add.s64 	a265,a264,a28;
shl.b64 	a266,a265,2;
add.s64 	a267,a2,a266;
st.global.f32 	[a267],f557;
$L__BB10_64:
add.s64 	a269,a1,a262;
st.global.v4.u32 	[a269],{r94,r95,r96,r97};
$L__BB10_65:
add.s32 	r98,r91,16;
setp.ge.s32 	p57,r98,r39;
@p57 bra 	$L__BB10_69;
setp.ne.s32 	p58,r90,0;
add.s32 	r810,r93,r98;
cvt.s64.s32 	a32,r810;
mul.lo.s64 	a270,a32,a25;
add.s64 	a33,a26,a270;
shl.b32 	r811,r92,3;
xor.b32  	r812,r811,r89;
shl.b32 	r813,r98,6;
add.s32 	r814,r812,r813;
shl.b32 	r815,r814,1;
add.s32 	r817,r208,r815;
mov.u32 	r818,1;
ld.shared.v4.u32 	{r819,r820,r821,r822},[r817];
mov.u32 	r826,2;
shl.b64 	a271,a33,1;
add.s64 	a272,a4,a271;
ld.global.v4.u32 	{r828,r829,r830,r831},[a272];
ld.global.f32 	f2116,[a30+64];
mov.b32 	{%rs145,%rs148},r819;
{ cvt.f32.bf16 f2092,%rs145;}
mov.b32 	{%rs146,%rs149},r828;
{ cvt.f32.bf16 f2093,%rs146;}
mov.f32 	f2117,0f00000000;
fma.rn.f32 	f2118,f2092,f2093,f2117;
mul.f32 	f2094,f2116,f2092;
{ cvt.f32.bf16 f2095,%rs148;}
{ cvt.f32.bf16 f2096,%rs149;}
fma.rn.f32 	f2119,f2095,f2096,f2118;
mul.f32 	f2097,f2116,f2095;
{  cvt.rn.bf16.f32 %rs150,f2097;}
{  cvt.rn.bf16.f32 %rs147,f2094;}
mov.b32 	r99,{%rs147,%rs150};
mov.b32 	{%rs151,%rs154},r820;
{ cvt.f32.bf16 f2098,%rs151;}
mov.b32 	{%rs152,%rs155},r829;
{ cvt.f32.bf16 f2099,%rs152;}
fma.rn.f32 	f2120,f2098,f2099,f2119;
mul.f32 	f2100,f2116,f2098;
{ cvt.f32.bf16 f2101,%rs154;}
{ cvt.f32.bf16 f2102,%rs155;}
fma.rn.f32 	f2121,f2101,f2102,f2120;
mul.f32 	f2103,f2116,f2101;
{  cvt.rn.bf16.f32 %rs156,f2103;}
{  cvt.rn.bf16.f32 %rs153,f2100;}
mov.b32 	r100,{%rs153,%rs156};
mov.b32 	{%rs157,%rs160},r821;
{ cvt.f32.bf16 f2104,%rs157;}
mov.b32 	{%rs158,%rs161},r830;
{ cvt.f32.bf16 f2105,%rs158;}
fma.rn.f32 	f2122,f2104,f2105,f2121;
mul.f32 	f2106,f2116,f2104;
{ cvt.f32.bf16 f2107,%rs160;}
{ cvt.f32.bf16 f2108,%rs161;}
fma.rn.f32 	f2123,f2107,f2108,f2122;
mul.f32 	f2109,f2116,f2107;
{  cvt.rn.bf16.f32 %rs162,f2109;}
{  cvt.rn.bf16.f32 %rs159,f2106;}
mov.b32 	r101,{%rs159,%rs162};
mov.b32 	{%rs163,%rs166},r822;
{ cvt.f32.bf16 f2110,%rs163;}
mov.b32 	{%rs164,%rs167},r831;
{ cvt.f32.bf16 f2111,%rs164;}
fma.rn.f32 	f2124,f2110,f2111,f2123;
mul.f32 	f2112,f2116,f2110;
{ cvt.f32.bf16 f2113,%rs166;}
{ cvt.f32.bf16 f2114,%rs167;}
fma.rn.f32 	f2125,f2113,f2114,f2124;
mul.f32 	f2115,f2116,f2113;
{  cvt.rn.bf16.f32 %rs168,f2115;}
{  cvt.rn.bf16.f32 %rs165,f2112;}
mov.b32 	r102,{%rs165,%rs168};
activemask.b32 r807;
mov.b32 	r836,f2125;
mov.u32 	r837,6175;
shfl.sync.bfly.b32 	r838|p59,r836,r818,r837,r807;
mov.b32 	f2126,r838;
add.f32 	f2127,f2125,f2126;
activemask.b32 r808;
mov.b32 	r839,f2127;
shfl.sync.bfly.b32 	r840|p60,r839,r826,r837,r808;
mov.b32 	f2128,r840;
add.f32 	f2129,f2127,f2128;
activemask.b32 r809;
mov.b32 	r841,f2129;
mov.u32 	r842,4;
shfl.sync.bfly.b32 	r843|p61,r841,r842,r837,r809;
mov.b32 	f2130,r843;
add.f32 	f558,f2129,f2130;
@p58 bra 	$L__BB10_68;
mul.lo.s64 	a273,a32,a27;
add.s64 	a274,a273,a28;
shl.b64 	a275,a274,2;
add.s64 	a276,a2,a275;
st.global.f32 	[a276],f558;
$L__BB10_68:
add.s64 	a278,a1,a271;
st.global.v4.u32 	[a278],{r99,r100,r101,r102};
$L__BB10_69:
add.s32 	r103,r91,32;
setp.ge.s32 	p62,r103,r39;
@p62 bra 	$L__BB10_116;
setp.ne.s32 	p63,r90,0;
add.s32 	r847,r93,r103;
cvt.s64.s32 	a34,r847;
mul.lo.s64 	a279,a34,a25;
add.s64 	a35,a26,a279;
shl.b32 	r848,r92,3;
xor.b32  	r849,r848,r89;
shl.b32 	r850,r103,6;
add.s32 	r851,r849,r850;
shl.b32 	r852,r851,1;
add.s32 	r854,r208,r852;
mov.u32 	r855,1;
ld.shared.v4.u32 	{r856,r857,r858,r859},[r854];
mov.u32 	r863,2;
shl.b64 	a280,a35,1;
add.s64 	a281,a4,a280;
ld.global.v4.u32 	{r865,r866,r867,r868},[a281];
ld.global.f32 	f2155,[a30+128];
mov.b32 	{%rs169,%rs172},r856;
{ cvt.f32.bf16 f2131,%rs169;}
mov.b32 	{%rs170,%rs173},r865;
{ cvt.f32.bf16 f2132,%rs170;}
mov.f32 	f2156,0f00000000;
fma.rn.f32 	f2157,f2131,f2132,f2156;
mul.f32 	f2133,f2155,f2131;
{ cvt.f32.bf16 f2134,%rs172;}
{ cvt.f32.bf16 f2135,%rs173;}
fma.rn.f32 	f2158,f2134,f2135,f2157;
mul.f32 	f2136,f2155,f2134;
{  cvt.rn.bf16.f32 %rs174,f2136;}
{  cvt.rn.bf16.f32 %rs171,f2133;}
mov.b32 	r104,{%rs171,%rs174};
mov.b32 	{%rs175,%rs178},r857;
{ cvt.f32.bf16 f2137,%rs175;}
mov.b32 	{%rs176,%rs179},r866;
{ cvt.f32.bf16 f2138,%rs176;}
fma.rn.f32 	f2159,f2137,f2138,f2158;
mul.f32 	f2139,f2155,f2137;
{ cvt.f32.bf16 f2140,%rs178;}
{ cvt.f32.bf16 f2141,%rs179;}
fma.rn.f32 	f2160,f2140,f2141,f2159;
mul.f32 	f2142,f2155,f2140;
{  cvt.rn.bf16.f32 %rs180,f2142;}
{  cvt.rn.bf16.f32 %rs177,f2139;}
mov.b32 	r105,{%rs177,%rs180};
mov.b32 	{%rs181,%rs184},r858;
{ cvt.f32.bf16 f2143,%rs181;}
mov.b32 	{%rs182,%rs185},r867;
{ cvt.f32.bf16 f2144,%rs182;}
fma.rn.f32 	f2161,f2143,f2144,f2160;
mul.f32 	f2145,f2155,f2143;
{ cvt.f32.bf16 f2146,%rs184;}
{ cvt.f32.bf16 f2147,%rs185;}
fma.rn.f32 	f2162,f2146,f2147,f2161;
mul.f32 	f2148,f2155,f2146;
{  cvt.rn.bf16.f32 %rs186,f2148;}
{  cvt.rn.bf16.f32 %rs183,f2145;}
mov.b32 	r106,{%rs183,%rs186};
mov.b32 	{%rs187,%rs190},r859;
{ cvt.f32.bf16 f2149,%rs187;}
mov.b32 	{%rs188,%rs191},r868;
{ cvt.f32.bf16 f2150,%rs188;}
fma.rn.f32 	f2163,f2149,f2150,f2162;
mul.f32 	f2151,f2155,f2149;
{ cvt.f32.bf16 f2152,%rs190;}
{ cvt.f32.bf16 f2153,%rs191;}
fma.rn.f32 	f2164,f2152,f2153,f2163;
mul.f32 	f2154,f2155,f2152;
{  cvt.rn.bf16.f32 %rs192,f2154;}
{  cvt.rn.bf16.f32 %rs189,f2151;}
mov.b32 	r107,{%rs189,%rs192};
activemask.b32 r844;
mov.b32 	r873,f2164;
mov.u32 	r874,6175;
shfl.sync.bfly.b32 	r875|p64,r873,r855,r874,r844;
mov.b32 	f2165,r875;
add.f32 	f2166,f2164,f2165;
activemask.b32 r845;
mov.b32 	r876,f2166;
shfl.sync.bfly.b32 	r877|p65,r876,r863,r874,r845;
mov.b32 	f2167,r877;
add.f32 	f2168,f2166,f2167;
activemask.b32 r846;
mov.b32 	r878,f2168;
mov.u32 	r879,4;
shfl.sync.bfly.b32 	r880|p66,r878,r879,r874,r846;
mov.b32 	f2169,r880;
add.f32 	f559,f2168,f2169;
@p63 bra 	$L__BB10_72;
mul.lo.s64 	a282,a34,a27;
add.s64 	a283,a282,a28;
shl.b64 	a284,a283,2;
add.s64 	a285,a2,a284;
st.global.f32 	[a285],f559;
$L__BB10_72:
add.s64 	a287,a1,a280;
st.global.v4.u32 	[a287],{r104,r105,r106,r107};
bra.uni 	$L__BB10_116;
$L__BB10_16:
shr.s32 	r245,r41,31;
shr.u32 	r246,r245,26;
add.s32 	r247,r41,r246;
and.b32  	r248,r247,-64;
sub.s32 	r42,r41,r248;
shr.u32 	r249,r1,31;
add.s32 	r250,r1,r249;
and.b32  	r251,r250,-2;
sub.s32 	r252,r1,r251;
cvt.s64.s32 	a9,r252;
mov.u32 	r1388,0;
mov.f32 	f2775,0f00000000;
mov.f32 	f2776,f2775;
mov.f32 	f2777,f2775;
mov.f32 	f2778,f2775;
mov.f32 	f2779,f2775;
mov.f32 	f2780,f2775;
mov.f32 	f2781,f2775;
mov.f32 	f2782,f2775;
mov.f32 	f2783,f2775;
mov.f32 	f2784,f2775;
mov.f32 	f2785,f2775;
mov.f32 	f2786,f2775;
mov.f32 	f2787,f2775;
mov.f32 	f2788,f2775;
mov.f32 	f2789,f2775;
mov.f32 	f2790,f2775;
mov.f32 	f2791,f2775;
mov.f32 	f2792,f2775;
mov.f32 	f2793,f2775;
mov.f32 	f2794,f2775;
mov.f32 	f2795,f2775;
mov.f32 	f2796,f2775;
mov.f32 	f2797,f2775;
mov.f32 	f2798,f2775;
mov.f32 	f2799,f2775;
mov.f32 	f2800,f2775;
mov.f32 	f2801,f2775;
mov.f32 	f2802,f2775;
mov.f32 	f2803,f2775;
mov.f32 	f2804,f2775;
mov.f32 	f2805,f2775;
mov.f32 	f2806,f2775;
mov.f32 	f2743,f2775;
mov.f32 	f2744,f2775;
mov.f32 	f2745,f2775;
mov.f32 	f2746,f2775;
mov.f32 	f2747,f2775;
mov.f32 	f2748,f2775;
mov.f32 	f2749,f2775;
mov.f32 	f2750,f2775;
mov.f32 	f2751,f2775;
mov.f32 	f2752,f2775;
mov.f32 	f2753,f2775;
mov.f32 	f2754,f2775;
mov.f32 	f2755,f2775;
mov.f32 	f2756,f2775;
mov.f32 	f2757,f2775;
mov.f32 	f2758,f2775;
mov.f32 	f2759,f2775;
mov.f32 	f2760,f2775;
mov.f32 	f2761,f2775;
mov.f32 	f2762,f2775;
mov.f32 	f2763,f2775;
mov.f32 	f2764,f2775;
mov.f32 	f2765,f2775;
mov.f32 	f2766,f2775;
mov.f32 	f2767,f2775;
mov.f32 	f2768,f2775;
mov.f32 	f2769,f2775;
mov.f32 	f2770,f2775;
mov.f32 	f2771,f2775;
mov.f32 	f2772,f2775;
mov.f32 	f2773,f2775;
mov.f32 	f2774,f2775;
$L__BB10_17:
mov.u32 	r44,r1388;
mov.u32 	r1359,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a93,r1386,-1431655765;
shr.u64 	a94,a93,33;
cvt.u32.u64 	r253,a94;
and.b32  	r45,r253,1;
mul.lo.s32 	r254,r253,3;
sub.s32 	r46,r1386,r254;
shl.b32 	r255,r46,3;
add.s32 	r47,r1359,r255;
$L__BB10_18:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r47],r45; selp.b32 r257,1,0,p;}
setp.eq.s32 	p15,r257,0;
@p15 bra 	$L__BB10_18;
wgmma.fence.sync.aligned;
mad.lo.s32 	r264,r46,1152,r38;
add.s32 	r265,r264,576;
cvt.u64.u32 	a103,r264;
or.b64  	a95,a103,4611686293305294848;
cvt.u64.u32 	a104,r265;
or.b64  	a96,a104,4611686293305294848;
mov.u32 	r260,0;
{.reg .pred p;setp.ne.u32 p,r260,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2774,f2773,f2772,f2771,f2770,f2769,f2768,f2767,f2766,f2765,f2764,f2763,f2762,f2761,f2760,f2759,f2758,f2757,f2756,f2755,f2754,f2753,f2752,f2751,f2750,f2749,f2748,f2747,f2746,f2745,f2744,f2743},a95,a96,p,1,1;}
add.s32 	r266,r264,2;
cvt.u64.u32 	a105,r266;
or.b64  	a97,a105,4611686293305294848;
add.s32 	r267,r264,578;
cvt.u64.u32 	a106,r267;
or.b64  	a98,a106,4611686293305294848;
mov.u32 	r263,1;
{.reg .pred p;setp.ne.u32 p,r263,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2774,f2773,f2772,f2771,f2770,f2769,f2768,f2767,f2766,f2765,f2764,f2763,f2762,f2761,f2760,f2759,f2758,f2757,f2756,f2755,f2754,f2753,f2752,f2751,f2750,f2749,f2748,f2747,f2746,f2745,f2744,f2743},a97,a98,p,1,1;}
add.s32 	r268,r264,4;
cvt.u64.u32 	a107,r268;
or.b64  	a99,a107,4611686293305294848;
add.s32 	r269,r264,580;
cvt.u64.u32 	a108,r269;
or.b64  	a100,a108,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r263,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2774,f2773,f2772,f2771,f2770,f2769,f2768,f2767,f2766,f2765,f2764,f2763,f2762,f2761,f2760,f2759,f2758,f2757,f2756,f2755,f2754,f2753,f2752,f2751,f2750,f2749,f2748,f2747,f2746,f2745,f2744,f2743},a99,a100,p,1,1;}
add.s32 	r270,r264,6;
cvt.u64.u32 	a109,r270;
or.b64  	a101,a109,4611686293305294848;
add.s32 	r271,r264,582;
cvt.u64.u32 	a110,r271;
or.b64  	a102,a110,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r263,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2774,f2773,f2772,f2771,f2770,f2769,f2768,f2767,f2766,f2765,f2764,f2763,f2762,f2761,f2760,f2759,f2758,f2757,f2756,f2755,f2754,f2753,f2752,f2751,f2750,f2749,f2748,f2747,f2746,f2745,f2744,f2743},a101,a102,p,1,1;}
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 1;
mul.wide.u32 	a111,r44,-1431655765;
shr.u64 	a112,a111,33;
cvt.u32.u64 	r272,a112;
mul.lo.s32 	r273,r272,3;
sub.s32 	r274,r44,r273;
mad.lo.s32 	r276,r274,18432,r208;
shl.b32 	r277,r42,2;
add.s32 	r278,r276,r277;
ld.shared.f32 	f1256,[r276+17408];
ld.shared.f32 	f1257,[r278+8192];
mul.f32 	f1258,f1256,f1257;
fma.rn.f32 	f161,f2742,f1258,f2775;
fma.rn.f32 	f162,f2741,f1258,f2776;
ld.shared.f32 	f1259,[r278+8224];
mul.f32 	f1260,f1256,f1259;
fma.rn.f32 	f163,f2740,f1260,f2777;
fma.rn.f32 	f164,f2739,f1260,f2778;
fma.rn.f32 	f165,f2738,f1258,f2779;
fma.rn.f32 	f166,f2737,f1258,f2780;
fma.rn.f32 	f167,f2736,f1260,f2781;
fma.rn.f32 	f168,f2735,f1260,f2782;
fma.rn.f32 	f169,f2734,f1258,f2783;
fma.rn.f32 	f170,f2733,f1258,f2784;
fma.rn.f32 	f171,f2732,f1260,f2785;
fma.rn.f32 	f172,f2731,f1260,f2786;
fma.rn.f32 	f173,f2730,f1258,f2787;
fma.rn.f32 	f174,f2729,f1258,f2788;
fma.rn.f32 	f175,f2728,f1260,f2789;
fma.rn.f32 	f176,f2727,f1260,f2790;
fma.rn.f32 	f177,f2726,f1258,f2791;
fma.rn.f32 	f178,f2725,f1258,f2792;
fma.rn.f32 	f179,f2724,f1260,f2793;
fma.rn.f32 	f180,f2723,f1260,f2794;
fma.rn.f32 	f181,f2722,f1258,f2795;
fma.rn.f32 	f182,f2721,f1258,f2796;
fma.rn.f32 	f183,f2720,f1260,f2797;
fma.rn.f32 	f184,f2719,f1260,f2798;
fma.rn.f32 	f185,f2718,f1258,f2799;
fma.rn.f32 	f186,f2717,f1258,f2800;
fma.rn.f32 	f187,f2716,f1260,f2801;
fma.rn.f32 	f188,f2715,f1260,f2802;
fma.rn.f32 	f189,f2714,f1258,f2803;
fma.rn.f32 	f190,f2713,f1258,f2804;
fma.rn.f32 	f191,f2712,f1260,f2805;
fma.rn.f32 	f192,f2711,f1260,f2806;
add.s32 	r48,r44,3;
setp.ge.s32 	p16,r48,r23;
@p16 bra 	$L__BB10_22;
bar.sync 	0;
@p4 bra 	$L__BB10_22;
add.s32 	r1374,r44,3;
mov.u32 	r1373,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a115,r1374,-1431655765;
shr.u64 	a116,a115,33;
cvt.u32.u64 	r288,a116;
mul.lo.s32 	r289,r288,3;
sub.s32 	r290,r1374,r289;
mad.lo.s32 	r291,r1374,r22,r19;
mad.lo.s32 	r292,r1374,r22,r21;
shl.b32 	r293,r290,3;
add.s32 	r287,r1373,r293;
mov.u32 	r281,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r287],r281;
mul.wide.s32 	a117,r291,2;
cvt.u64.u32 	a118,r2;
or.b64  	a119,a117,a118;
mul.lo.s64 	a120,a119,9216;
add.s64 	a113,a55,a120;
mad.lo.s32 	r282,r290,18432,r208;
mov.u32 	r283,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r282],[a113],r283,[r287];
mul.wide.s32 	a121,r292,2;
add.s64 	a122,a121,a9;
mul.lo.s64 	a123,a122,9216;
add.s64 	a114,a57,a123;
add.s32 	r285,r282,9216;
mov.u32 	r286,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r285],[a114],r286,[r287];
$L__BB10_22:
add.s32 	r49,r44,2;
setp.eq.s32 	p18,r49,r23;
mad.lo.s32 	r300,r46,18432,r208;
add.s32 	r301,r300,r277;
@p18 bra 	$L__BB10_29;
add.s32 	r1360,r44,2;
mul.wide.u32 	a124,r1360,-1431655765;
shr.u64 	a125,a124,33;
cvt.u32.u64 	r302,a125;
mul.lo.s32 	r303,r302,3;
sub.s32 	r52,r1360,r303;
and.b32  	r53,r302,1;
$L__BB10_24:
mov.u32 	r1361,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
shl.b32 	r307,r52,3;
add.s32 	r305,r1361,r307;
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r305],r53; selp.b32 r304,1,0,p;}
setp.eq.s32 	p19,r304,0;
@p19 bra 	$L__BB10_24;
wgmma.fence.sync.aligned;
mad.lo.s32 	r313,r52,1152,r38;
add.s32 	r314,r313,576;
cvt.u64.u32 	a134,r313;
or.b64  	a126,a134,4611686293305294848;
cvt.u64.u32 	a135,r314;
or.b64  	a127,a135,4611686293305294848;
mov.u32 	r309,0;
{.reg .pred p;setp.ne.u32 p,r309,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a126,a127,p,1,1;}
add.s32 	r315,r313,2;
cvt.u64.u32 	a136,r315;
or.b64  	a128,a136,4611686293305294848;
add.s32 	r316,r313,578;
cvt.u64.u32 	a137,r316;
or.b64  	a129,a137,4611686293305294848;
mov.u32 	r312,1;
{.reg .pred p;setp.ne.u32 p,r312,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a128,a129,p,1,1;}
add.s32 	r317,r313,4;
cvt.u64.u32 	a138,r317;
or.b64  	a130,a138,4611686293305294848;
add.s32 	r318,r313,580;
cvt.u64.u32 	a139,r318;
or.b64  	a131,a139,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r312,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a130,a131,p,1,1;}
add.s32 	r319,r313,6;
cvt.u64.u32 	a140,r319;
or.b64  	a132,a140,4611686293305294848;
add.s32 	r320,r313,582;
cvt.u64.u32 	a141,r320;
or.b64  	a133,a141,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r312,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f2742,f2741,f2740,f2739,f2738,f2737,f2736,f2735,f2734,f2733,f2732,f2731,f2730,f2729,f2728,f2727,f2726,f2725,f2724,f2723,f2722,f2721,f2720,f2719,f2718,f2717,f2716,f2715,f2714,f2713,f2712,f2711},a132,a133,p,1,1;}
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 1;
add.s32 	r1351,r300,17408;
ld.shared.f32 	f1517,[r1351];
add.s32 	r1352,r301,8192;
ld.shared.f32 	f1518,[r1352];
mul.f32 	f1519,f1517,f1518;
fma.rn.f32 	f2775,f2774,f1519,f161;
fma.rn.f32 	f2776,f2773,f1519,f162;
add.s32 	r1353,r301,8192;
ld.shared.f32 	f1520,[r1353+32];
mul.f32 	f1521,f1517,f1520;
fma.rn.f32 	f2777,f2772,f1521,f163;
fma.rn.f32 	f2778,f2771,f1521,f164;
fma.rn.f32 	f2779,f2770,f1519,f165;
fma.rn.f32 	f2780,f2769,f1519,f166;
fma.rn.f32 	f2781,f2768,f1521,f167;
fma.rn.f32 	f2782,f2767,f1521,f168;
fma.rn.f32 	f2783,f2766,f1519,f169;
fma.rn.f32 	f2784,f2765,f1519,f170;
fma.rn.f32 	f2785,f2764,f1521,f171;
fma.rn.f32 	f2786,f2763,f1521,f172;
fma.rn.f32 	f2787,f2762,f1519,f173;
fma.rn.f32 	f2788,f2761,f1519,f174;
fma.rn.f32 	f2789,f2760,f1521,f175;
fma.rn.f32 	f2790,f2759,f1521,f176;
fma.rn.f32 	f2791,f2758,f1519,f177;
fma.rn.f32 	f2792,f2757,f1519,f178;
fma.rn.f32 	f2793,f2756,f1521,f179;
fma.rn.f32 	f2794,f2755,f1521,f180;
fma.rn.f32 	f2795,f2754,f1519,f181;
fma.rn.f32 	f2796,f2753,f1519,f182;
fma.rn.f32 	f2797,f2752,f1521,f183;
fma.rn.f32 	f2798,f2751,f1521,f184;
fma.rn.f32 	f2799,f2750,f1519,f185;
fma.rn.f32 	f2800,f2749,f1519,f186;
fma.rn.f32 	f2801,f2748,f1521,f187;
fma.rn.f32 	f2802,f2747,f1521,f188;
fma.rn.f32 	f2803,f2746,f1519,f189;
fma.rn.f32 	f2804,f2745,f1519,f190;
fma.rn.f32 	f2805,f2744,f1521,f191;
fma.rn.f32 	f2806,f2743,f1521,f192;
add.s32 	r54,r44,4;
setp.ge.s32 	p20,r54,r23;
@p20 bra 	$L__BB10_28;
bar.sync 	0;
@p4 bra 	$L__BB10_28;
add.s32 	r1378,r44,4;
mov.u32 	r1377,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a144,r1378,-1431655765;
shr.u64 	a145,a144,33;
cvt.u32.u64 	r330,a145;
mul.lo.s32 	r331,r330,3;
sub.s32 	r332,r1378,r331;
mad.lo.s32 	r333,r1378,r22,r19;
mad.lo.s32 	r334,r1378,r22,r21;
shl.b32 	r335,r332,3;
add.s32 	r329,r1377,r335;
mov.u32 	r323,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r329],r323;
mul.wide.s32 	a146,r333,2;
cvt.u64.u32 	a147,r2;
or.b64  	a148,a146,a147;
mul.lo.s64 	a149,a148,9216;
add.s64 	a142,a55,a149;
mad.lo.s32 	r324,r332,18432,r208;
mov.u32 	r325,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r324],[a142],r325,[r329];
mul.wide.s32 	a150,r334,2;
add.s64 	a151,a150,a9;
mul.lo.s64 	a152,a151,9216;
add.s64 	a143,a57,a152;
add.s32 	r327,r324,9216;
mov.u32 	r328,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r327],[a143],r328,[r329];
$L__BB10_28:
add.s32 	r1388,r44,2;
add.s32 	r1386,r44,3;
setp.eq.s32 	p22,r1386,r23;
@p22 bra 	$L__BB10_33;
bra.uni 	$L__BB10_17;
$L__BB10_33:
wgmma.wait_group.sync.aligned 0;
mul.wide.u32 	a164,r1388,-1431655765;
shr.u64 	a165,a164,33;
cvt.u32.u64 	r360,a165;
mul.lo.s32 	r361,r360,3;
sub.s32 	r362,r1388,r361;
mad.lo.s32 	r364,r362,18432,r208;
shr.s32 	r365,r41,31;
shr.u32 	r366,r365,26;
add.s32 	r367,r41,r366;
and.b32  	r368,r367,1073741760;
sub.s32 	r369,r41,r368;
shl.b32 	r370,r369,2;
add.s32 	r371,r364,r370;
ld.shared.f32 	f1559,[r364+17408];
ld.shared.f32 	f1560,[r371+8192];
mul.f32 	f1561,f1559,f1560;
fma.rn.f32 	f2839,f2742,f1561,f2775;
fma.rn.f32 	f2840,f2741,f1561,f2776;
ld.shared.f32 	f1562,[r371+8224];
mul.f32 	f1563,f1559,f1562;
fma.rn.f32 	f2841,f2740,f1563,f2777;
fma.rn.f32 	f2842,f2739,f1563,f2778;
fma.rn.f32 	f2843,f2738,f1561,f2779;
fma.rn.f32 	f2844,f2737,f1561,f2780;
fma.rn.f32 	f2845,f2736,f1563,f2781;
fma.rn.f32 	f2846,f2735,f1563,f2782;
fma.rn.f32 	f2847,f2734,f1561,f2783;
fma.rn.f32 	f2848,f2733,f1561,f2784;
fma.rn.f32 	f2849,f2732,f1563,f2785;
fma.rn.f32 	f2850,f2731,f1563,f2786;
fma.rn.f32 	f2851,f2730,f1561,f2787;
fma.rn.f32 	f2852,f2729,f1561,f2788;
fma.rn.f32 	f2853,f2728,f1563,f2789;
fma.rn.f32 	f2854,f2727,f1563,f2790;
fma.rn.f32 	f2855,f2726,f1561,f2791;
fma.rn.f32 	f2856,f2725,f1561,f2792;
fma.rn.f32 	f2857,f2724,f1563,f2793;
fma.rn.f32 	f2858,f2723,f1563,f2794;
fma.rn.f32 	f2859,f2722,f1561,f2795;
fma.rn.f32 	f2860,f2721,f1561,f2796;
fma.rn.f32 	f2861,f2720,f1563,f2797;
fma.rn.f32 	f2862,f2719,f1563,f2798;
fma.rn.f32 	f2863,f2718,f1561,f2799;
fma.rn.f32 	f2864,f2717,f1561,f2800;
fma.rn.f32 	f2865,f2716,f1563,f2801;
fma.rn.f32 	f2866,f2715,f1563,f2802;
fma.rn.f32 	f2867,f2714,f1561,f2803;
fma.rn.f32 	f2868,f2713,f1561,f2804;
fma.rn.f32 	f2869,f2712,f1563,f2805;
fma.rn.f32 	f2870,f2711,f1563,f2806;
add.s32 	r57,r1388,3;
setp.ge.s32 	p25,r57,r23;
@p25 bra 	$L__BB10_36;
bar.sync 	0;
@p4 bra 	$L__BB10_36;
mov.u32 	r1376,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mov.u32 	r1375,%ctaid.x;
mul.wide.u32 	a168,r57,-1431655765;
shr.u64 	a169,a168,33;
cvt.u32.u64 	r381,a169;
mul.lo.s32 	r382,r381,3;
sub.s32 	r383,r57,r382;
mad.lo.s32 	r384,r57,r22,r19;
mad.lo.s32 	r385,r57,r22,r21;
shl.b32 	r386,r383,3;
add.s32 	r380,r1376,r386;
mov.u32 	r374,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r380],r374;
mul.wide.s32 	a170,r384,2;
cvt.u64.u32 	a171,r2;
or.b64  	a172,a170,a171;
mul.lo.s64 	a173,a172,9216;
add.s64 	a166,a55,a173;
mad.lo.s32 	r375,r383,18432,r208;
mov.u32 	r376,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r375],[a166],r376,[r380];
mul.wide.s32 	a174,r385,2;
shr.u32 	r392,r1375,31;
add.s32 	r393,r1375,r392;
and.b32  	r394,r393,-2;
sub.s32 	r395,r1375,r394;
cvt.s64.s32 	a175,r395;
add.s64 	a176,a174,a175;
mul.lo.s64 	a177,a176,9216;
add.s64 	a167,a57,a177;
add.s32 	r378,r375,9216;
mov.u32 	r379,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r378],[a167],r379,[r380];
bra.uni 	$L__BB10_36;
$L__BB10_29:
wgmma.wait_group.sync.aligned 0;
add.s32 	r1354,r300,17408;
ld.shared.f32 	f1522,[r1354];
add.s32 	r1355,r301,8192;
ld.shared.f32 	f1523,[r1355];
mul.f32 	f1524,f1522,f1523;
fma.rn.f32 	f2839,f2774,f1524,f161;
fma.rn.f32 	f2840,f2773,f1524,f162;
add.s32 	r1356,r301,8192;
ld.shared.f32 	f1525,[r1356+32];
mul.f32 	f1526,f1522,f1525;
fma.rn.f32 	f2841,f2772,f1526,f163;
fma.rn.f32 	f2842,f2771,f1526,f164;
fma.rn.f32 	f2843,f2770,f1524,f165;
fma.rn.f32 	f2844,f2769,f1524,f166;
fma.rn.f32 	f2845,f2768,f1526,f167;
fma.rn.f32 	f2846,f2767,f1526,f168;
fma.rn.f32 	f2847,f2766,f1524,f169;
fma.rn.f32 	f2848,f2765,f1524,f170;
fma.rn.f32 	f2849,f2764,f1526,f171;
fma.rn.f32 	f2850,f2763,f1526,f172;
fma.rn.f32 	f2851,f2762,f1524,f173;
fma.rn.f32 	f2852,f2761,f1524,f174;
fma.rn.f32 	f2853,f2760,f1526,f175;
fma.rn.f32 	f2854,f2759,f1526,f176;
fma.rn.f32 	f2855,f2758,f1524,f177;
fma.rn.f32 	f2856,f2757,f1524,f178;
fma.rn.f32 	f2857,f2756,f1526,f179;
fma.rn.f32 	f2858,f2755,f1526,f180;
fma.rn.f32 	f2859,f2754,f1524,f181;
fma.rn.f32 	f2860,f2753,f1524,f182;
fma.rn.f32 	f2861,f2752,f1526,f183;
fma.rn.f32 	f2862,f2751,f1526,f184;
fma.rn.f32 	f2863,f2750,f1524,f185;
fma.rn.f32 	f2864,f2749,f1524,f186;
fma.rn.f32 	f2865,f2748,f1526,f187;
fma.rn.f32 	f2866,f2747,f1526,f188;
fma.rn.f32 	f2867,f2746,f1524,f189;
fma.rn.f32 	f2868,f2745,f1524,f190;
fma.rn.f32 	f2869,f2744,f1526,f191;
fma.rn.f32 	f2870,f2743,f1526,f192;
add.s32 	r55,r44,4;
setp.ge.s32 	p23,r55,r23;
@p23 bra 	$L__BB10_36;
bar.sync 	0;
@p4 bra 	$L__BB10_36;
mov.u32 	r1372,_ZZ6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_E4bars;
mul.wide.u32 	a155,r55,-1431655765;
shr.u64 	a156,a155,33;
cvt.u32.u64 	r349,a156;
mul.lo.s32 	r350,r349,3;
sub.s32 	r351,r55,r350;
mad.lo.s32 	r352,r55,r22,r19;
mad.lo.s32 	r353,r55,r22,r21;
shl.b32 	r354,r351,3;
add.s32 	r348,r1372,r354;
mov.u32 	r342,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r348],r342;
mul.wide.s32 	a157,r352,2;
cvt.u64.u32 	a158,r2;
or.b64  	a159,a157,a158;
mul.lo.s64 	a160,a159,9216;
add.s64 	a153,a55,a160;
mad.lo.s32 	r343,r351,18432,r208;
mov.u32 	r344,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r343],[a153],r344,[r348];
mul.wide.s32 	a161,r353,2;
add.s64 	a162,a161,a9;
mul.lo.s64 	a163,a162,9216;
add.s64 	a154,a57,a163;
add.s32 	r346,r343,9216;
mov.u32 	r347,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r346],[a154],r347,[r348];
$L__BB10_36:
mov.u32 	r1371,%tid.x;
shr.s32 	r1370,r1371,31;
ld.param.u64 	a426,[arg12];
cvta.to.global.u64 	a425,a426;
mov.u32 	r1369,%ctaid.y;
add.s32 	r1368,r1371,r166;
shr.u32 	r1367,r1370,27;
add.s32 	r1366,r1371,r1367;
and.b32  	r1365,r1366,-32;
sub.s32 	r1364,r1371,r1365;
mov.u32 	r1363,%ctaid.x;
ld.param.u32 	r1362,[arg8];
bar.sync 	0;
shr.s32 	r416,r1366,5;
shl.b32 	r417,r416,4;
add.s32 	r418,r417,r40;
and.b32  	r422,r227,2147483644;
sub.s32 	r423,r1364,r422;
shl.b32 	r424,r423,1;
{ cvt.rn.bf16x2.f32 r396,f2840,f2839;}
shl.b32 	r425,r418,6;
shl.b32 	r426,r418,3;
and.b32  	r427,r426,56;
xor.b32  	r428,r427,r424;
add.s32 	r429,r428,r425;
shl.b32 	r430,r429,1;
add.s32 	r432,r208,r430;
st.shared.u32 	[r432],r396;
add.s32 	r433,r418,8;
{ cvt.rn.bf16x2.f32 r397,f2842,f2841;}
shl.b32 	r434,r433,6;
shl.b32 	r435,r433,3;
and.b32  	r436,r435,56;
xor.b32  	r437,r436,r424;
add.s32 	r438,r437,r434;
shl.b32 	r439,r438,1;
add.s32 	r440,r208,r439;
st.shared.u32 	[r440],r397;
add.s32 	r441,r424,8;
{ cvt.rn.bf16x2.f32 r398,f2844,f2843;}
xor.b32  	r442,r427,r441;
add.s32 	r443,r442,r425;
shl.b32 	r444,r443,1;
add.s32 	r445,r208,r444;
st.shared.u32 	[r445],r398;
{ cvt.rn.bf16x2.f32 r399,f2846,f2845;}
xor.b32  	r446,r436,r441;
add.s32 	r447,r446,r434;
shl.b32 	r448,r447,1;
add.s32 	r449,r208,r448;
st.shared.u32 	[r449],r399;
add.s32 	r450,r424,16;
{ cvt.rn.bf16x2.f32 r400,f2848,f2847;}
xor.b32  	r451,r427,r450;
add.s32 	r452,r451,r425;
shl.b32 	r453,r452,1;
add.s32 	r454,r208,r453;
st.shared.u32 	[r454],r400;
{ cvt.rn.bf16x2.f32 r401,f2850,f2849;}
xor.b32  	r455,r436,r450;
add.s32 	r456,r455,r434;
shl.b32 	r457,r456,1;
add.s32 	r458,r208,r457;
st.shared.u32 	[r458],r401;
add.s32 	r459,r424,24;
{ cvt.rn.bf16x2.f32 r402,f2852,f2851;}
xor.b32  	r460,r427,r459;
add.s32 	r461,r460,r425;
shl.b32 	r462,r461,1;
add.s32 	r463,r208,r462;
st.shared.u32 	[r463],r402;
{ cvt.rn.bf16x2.f32 r403,f2854,f2853;}
xor.b32  	r464,r436,r459;
add.s32 	r465,r464,r434;
shl.b32 	r466,r465,1;
add.s32 	r467,r208,r466;
st.shared.u32 	[r467],r403;
add.s32 	r468,r424,32;
{ cvt.rn.bf16x2.f32 r404,f2856,f2855;}
xor.b32  	r469,r427,r468;
add.s32 	r470,r469,r425;
shl.b32 	r471,r470,1;
add.s32 	r472,r208,r471;
st.shared.u32 	[r472],r404;
{ cvt.rn.bf16x2.f32 r405,f2858,f2857;}
xor.b32  	r473,r436,r468;
add.s32 	r474,r473,r434;
shl.b32 	r475,r474,1;
add.s32 	r476,r208,r475;
st.shared.u32 	[r476],r405;
add.s32 	r477,r424,40;
{ cvt.rn.bf16x2.f32 r406,f2860,f2859;}
xor.b32  	r478,r427,r477;
add.s32 	r479,r478,r425;
shl.b32 	r480,r479,1;
add.s32 	r481,r208,r480;
st.shared.u32 	[r481],r406;
{ cvt.rn.bf16x2.f32 r407,f2862,f2861;}
xor.b32  	r482,r436,r477;
add.s32 	r483,r482,r434;
shl.b32 	r484,r483,1;
add.s32 	r485,r208,r484;
st.shared.u32 	[r485],r407;
add.s32 	r486,r424,48;
{ cvt.rn.bf16x2.f32 r408,f2864,f2863;}
xor.b32  	r487,r427,r486;
add.s32 	r488,r487,r425;
shl.b32 	r489,r488,1;
add.s32 	r490,r208,r489;
st.shared.u32 	[r490],r408;
{ cvt.rn.bf16x2.f32 r409,f2866,f2865;}
xor.b32  	r491,r436,r486;
add.s32 	r492,r491,r434;
shl.b32 	r493,r492,1;
add.s32 	r494,r208,r493;
st.shared.u32 	[r494],r409;
add.s32 	r495,r424,56;
{ cvt.rn.bf16x2.f32 r410,f2868,f2867;}
xor.b32  	r496,r427,r495;
add.s32 	r497,r496,r425;
shl.b32 	r498,r497,1;
add.s32 	r499,r208,r498;
st.shared.u32 	[r499],r410;
{ cvt.rn.bf16x2.f32 r411,f2870,f2869;}
xor.b32  	r500,r436,r495;
add.s32 	r501,r500,r434;
shl.b32 	r502,r501,1;
add.s32 	r503,r208,r502;
st.shared.u32 	[r503],r411;
bar.sync 	0;
shr.u32 	r504,r1370,29;
add.s32 	r505,r1371,r504;
shr.s32 	r58,r505,3;
and.b32  	r506,r505,536870904;
sub.s32 	r507,r1371,r506;
shl.b32 	r59,r507,3;
shl.b32 	r509,r1369,6;
and.b32  	r510,r509,64;
add.s32 	r60,r24,r510;
cvt.s64.s32 	a10,r1362;
shl.b32 	r512,r1363,6;
cvt.u64.u32 	a178,r512;
cvt.s64.s32 	a179,r59;
add.s64 	a11,a179,a178;
and.b32  	r61,r1371,7;
shr.s32 	r513,r1362,31;
shr.u32 	r514,r513,26;
add.s32 	r515,r1362,r514;
shr.s32 	r516,r515,6;
cvt.s64.s32 	a12,r516;
cvt.u64.u32 	a13,r1363;
and.b32  	r62,r58,7;
add.s32 	r517,r58,r510;
setp.ge.s32 	p27,r517,r1384;
add.s32 	r518,r60,r58;
cvt.s64.s32 	a14,r518;
mul.wide.s32 	a181,r518,4;
add.s64 	a15,a425,a181;
@p27 bra 	$L__BB10_40;
setp.ne.s32 	p28,r61,0;
mul.lo.s64 	a182,a14,a10;
add.s64 	a16,a11,a182;
shl.b32 	r522,r62,3;
xor.b32  	r523,r522,r59;
shl.b32 	r524,r58,6;
add.s32 	r525,r523,r524;
shl.b32 	r526,r525,1;
add.s32 	r528,r208,r526;
mov.u32 	r529,1;
ld.shared.v4.u32 	{r530,r531,r532,r533},[r528];
mov.u32 	r537,2;
shl.b64 	a184,a16,1;
add.s64 	a185,a4,a184;
ld.global.v4.u32 	{r539,r540,r541,r542},[a185];
ld.global.f32 	f1620,[a15];
mov.b32 	{%rs1,%rs4},r530;
{ cvt.f32.bf16 f1596,%rs1;}
mov.b32 	{%rs2,%rs5},r539;
{ cvt.f32.bf16 f1597,%rs2;}
mov.f32 	f1621,0f00000000;
fma.rn.f32 	f1622,f1596,f1597,f1621;
mul.f32 	f1598,f1620,f1596;
{ cvt.f32.bf16 f1599,%rs4;}
{ cvt.f32.bf16 f1600,%rs5;}
fma.rn.f32 	f1623,f1599,f1600,f1622;
mul.f32 	f1601,f1620,f1599;
{  cvt.rn.bf16.f32 %rs6,f1601;}
{  cvt.rn.bf16.f32 %rs3,f1598;}
mov.b32 	r63,{%rs3,%rs6};
mov.b32 	{%rs7,%rs10},r531;
{ cvt.f32.bf16 f1602,%rs7;}
mov.b32 	{%rs8,%rs11},r540;
{ cvt.f32.bf16 f1603,%rs8;}
fma.rn.f32 	f1624,f1602,f1603,f1623;
mul.f32 	f1604,f1620,f1602;
{ cvt.f32.bf16 f1605,%rs10;}
{ cvt.f32.bf16 f1606,%rs11;}
fma.rn.f32 	f1625,f1605,f1606,f1624;
mul.f32 	f1607,f1620,f1605;
{  cvt.rn.bf16.f32 %rs12,f1607;}
{  cvt.rn.bf16.f32 %rs9,f1604;}
mov.b32 	r64,{%rs9,%rs12};
mov.b32 	{%rs13,%rs16},r532;
{ cvt.f32.bf16 f1608,%rs13;}
mov.b32 	{%rs14,%rs17},r541;
{ cvt.f32.bf16 f1609,%rs14;}
fma.rn.f32 	f1626,f1608,f1609,f1625;
mul.f32 	f1610,f1620,f1608;
{ cvt.f32.bf16 f1611,%rs16;}
{ cvt.f32.bf16 f1612,%rs17;}
fma.rn.f32 	f1627,f1611,f1612,f1626;
mul.f32 	f1613,f1620,f1611;
{  cvt.rn.bf16.f32 %rs18,f1613;}
{  cvt.rn.bf16.f32 %rs15,f1610;}
mov.b32 	r65,{%rs15,%rs18};
mov.b32 	{%rs19,%rs22},r533;
{ cvt.f32.bf16 f1614,%rs19;}
mov.b32 	{%rs20,%rs23},r542;
{ cvt.f32.bf16 f1615,%rs20;}
fma.rn.f32 	f1628,f1614,f1615,f1627;
mul.f32 	f1616,f1620,f1614;
{ cvt.f32.bf16 f1617,%rs22;}
{ cvt.f32.bf16 f1618,%rs23;}
fma.rn.f32 	f1629,f1617,f1618,f1628;
mul.f32 	f1619,f1620,f1617;
{  cvt.rn.bf16.f32 %rs24,f1619;}
{  cvt.rn.bf16.f32 %rs21,f1616;}
mov.b32 	r66,{%rs21,%rs24};
activemask.b32 r519;
mov.b32 	r547,f1629;
mov.u32 	r548,6175;
shfl.sync.bfly.b32 	r549|p29,r547,r529,r548,r519;
mov.b32 	f1630,r549;
add.f32 	f1631,f1629,f1630;
activemask.b32 r520;
mov.b32 	r550,f1631;
shfl.sync.bfly.b32 	r551|p30,r550,r537,r548,r520;
mov.b32 	f1632,r551;
add.f32 	f1633,f1631,f1632;
activemask.b32 r521;
mov.b32 	r552,f1633;
mov.u32 	r553,4;
shfl.sync.bfly.b32 	r554|p31,r552,r553,r548,r521;
mov.b32 	f1634,r554;
add.f32 	f481,f1633,f1634;
@p28 bra 	$L__BB10_39;
mul.lo.s64 	a186,a14,a12;
add.s64 	a187,a186,a13;
shl.b64 	a189,a187,2;
add.s64 	a190,a2,a189;
st.global.f32 	[a190],f481;
$L__BB10_39:
add.s64 	a193,a1,a184;
st.global.v4.u32 	[a193],{r63,r64,r65,r66};
$L__BB10_40:
add.s32 	r67,r58,16;
add.s32 	r558,r67,r510;
setp.ge.s32 	p32,r558,r1384;
@p32 bra 	$L__BB10_44;
setp.ne.s32 	p33,r61,0;
add.s32 	r562,r60,r67;
cvt.s64.s32 	a17,r562;
mul.lo.s64 	a194,a17,a10;
add.s64 	a18,a11,a194;
shl.b32 	r563,r62,3;
xor.b32  	r564,r563,r59;
shl.b32 	r565,r67,6;
add.s32 	r566,r564,r565;
shl.b32 	r567,r566,1;
add.s32 	r569,r208,r567;
mov.u32 	r570,1;
ld.shared.v4.u32 	{r571,r572,r573,r574},[r569];
mov.u32 	r578,2;
shl.b64 	a196,a18,1;
add.s64 	a197,a4,a196;
ld.global.v4.u32 	{r580,r581,r582,r583},[a197];
ld.global.f32 	f1659,[a15+64];
mov.b32 	{%rs25,%rs28},r571;
{ cvt.f32.bf16 f1635,%rs25;}
mov.b32 	{%rs26,%rs29},r580;
{ cvt.f32.bf16 f1636,%rs26;}
mov.f32 	f1660,0f00000000;
fma.rn.f32 	f1661,f1635,f1636,f1660;
mul.f32 	f1637,f1659,f1635;
{ cvt.f32.bf16 f1638,%rs28;}
{ cvt.f32.bf16 f1639,%rs29;}
fma.rn.f32 	f1662,f1638,f1639,f1661;
mul.f32 	f1640,f1659,f1638;
{  cvt.rn.bf16.f32 %rs30,f1640;}
{  cvt.rn.bf16.f32 %rs27,f1637;}
mov.b32 	r68,{%rs27,%rs30};
mov.b32 	{%rs31,%rs34},r572;
{ cvt.f32.bf16 f1641,%rs31;}
mov.b32 	{%rs32,%rs35},r581;
{ cvt.f32.bf16 f1642,%rs32;}
fma.rn.f32 	f1663,f1641,f1642,f1662;
mul.f32 	f1643,f1659,f1641;
{ cvt.f32.bf16 f1644,%rs34;}
{ cvt.f32.bf16 f1645,%rs35;}
fma.rn.f32 	f1664,f1644,f1645,f1663;
mul.f32 	f1646,f1659,f1644;
{  cvt.rn.bf16.f32 %rs36,f1646;}
{  cvt.rn.bf16.f32 %rs33,f1643;}
mov.b32 	r69,{%rs33,%rs36};
mov.b32 	{%rs37,%rs40},r573;
{ cvt.f32.bf16 f1647,%rs37;}
mov.b32 	{%rs38,%rs41},r582;
{ cvt.f32.bf16 f1648,%rs38;}
fma.rn.f32 	f1665,f1647,f1648,f1664;
mul.f32 	f1649,f1659,f1647;
{ cvt.f32.bf16 f1650,%rs40;}
{ cvt.f32.bf16 f1651,%rs41;}
fma.rn.f32 	f1666,f1650,f1651,f1665;
mul.f32 	f1652,f1659,f1650;
{  cvt.rn.bf16.f32 %rs42,f1652;}
{  cvt.rn.bf16.f32 %rs39,f1649;}
mov.b32 	r70,{%rs39,%rs42};
mov.b32 	{%rs43,%rs46},r574;
{ cvt.f32.bf16 f1653,%rs43;}
mov.b32 	{%rs44,%rs47},r583;
{ cvt.f32.bf16 f1654,%rs44;}
fma.rn.f32 	f1667,f1653,f1654,f1666;
mul.f32 	f1655,f1659,f1653;
{ cvt.f32.bf16 f1656,%rs46;}
{ cvt.f32.bf16 f1657,%rs47;}
fma.rn.f32 	f1668,f1656,f1657,f1667;
mul.f32 	f1658,f1659,f1656;
{  cvt.rn.bf16.f32 %rs48,f1658;}
{  cvt.rn.bf16.f32 %rs45,f1655;}
mov.b32 	r71,{%rs45,%rs48};
activemask.b32 r559;
mov.b32 	r588,f1668;
mov.u32 	r589,6175;
shfl.sync.bfly.b32 	r590|p34,r588,r570,r589,r559;
mov.b32 	f1669,r590;
add.f32 	f1670,f1668,f1669;
activemask.b32 r560;
mov.b32 	r591,f1670;
shfl.sync.bfly.b32 	r592|p35,r591,r578,r589,r560;
mov.b32 	f1671,r592;
add.f32 	f1672,f1670,f1671;
activemask.b32 r561;
mov.b32 	r593,f1672;
mov.u32 	r594,4;
shfl.sync.bfly.b32 	r595|p36,r593,r594,r589,r561;
mov.b32 	f1673,r595;
add.f32 	f482,f1672,f1673;
@p33 bra 	$L__BB10_43;
mul.lo.s64 	a198,a17,a12;
add.s64 	a199,a198,a13;
shl.b64 	a201,a199,2;
add.s64 	a202,a2,a201;
st.global.f32 	[a202],f482;
$L__BB10_43:
add.s64 	a205,a1,a196;
st.global.v4.u32 	[a205],{r68,r69,r70,r71};
$L__BB10_44:
add.s32 	r72,r58,32;
add.s32 	r599,r72,r510;
setp.ge.s32 	p37,r599,r1384;
@p37 bra 	$L__BB10_48;
setp.ne.s32 	p38,r61,0;
add.s32 	r603,r60,r72;
cvt.s64.s32 	a19,r603;
mul.lo.s64 	a206,a19,a10;
add.s64 	a20,a11,a206;
shl.b32 	r604,r62,3;
xor.b32  	r605,r604,r59;
shl.b32 	r606,r72,6;
add.s32 	r607,r605,r606;
shl.b32 	r608,r607,1;
add.s32 	r610,r208,r608;
mov.u32 	r611,1;
ld.shared.v4.u32 	{r612,r613,r614,r615},[r610];
mov.u32 	r619,2;
shl.b64 	a208,a20,1;
add.s64 	a209,a4,a208;
ld.global.v4.u32 	{r621,r622,r623,r624},[a209];
ld.global.f32 	f1698,[a15+128];
mov.b32 	{%rs49,%rs52},r612;
{ cvt.f32.bf16 f1674,%rs49;}
mov.b32 	{%rs50,%rs53},r621;
{ cvt.f32.bf16 f1675,%rs50;}
mov.f32 	f1699,0f00000000;
fma.rn.f32 	f1700,f1674,f1675,f1699;
mul.f32 	f1676,f1698,f1674;
{ cvt.f32.bf16 f1677,%rs52;}
{ cvt.f32.bf16 f1678,%rs53;}
fma.rn.f32 	f1701,f1677,f1678,f1700;
mul.f32 	f1679,f1698,f1677;
{  cvt.rn.bf16.f32 %rs54,f1679;}
{  cvt.rn.bf16.f32 %rs51,f1676;}
mov.b32 	r73,{%rs51,%rs54};
mov.b32 	{%rs55,%rs58},r613;
{ cvt.f32.bf16 f1680,%rs55;}
mov.b32 	{%rs56,%rs59},r622;
{ cvt.f32.bf16 f1681,%rs56;}
fma.rn.f32 	f1702,f1680,f1681,f1701;
mul.f32 	f1682,f1698,f1680;
{ cvt.f32.bf16 f1683,%rs58;}
{ cvt.f32.bf16 f1684,%rs59;}
fma.rn.f32 	f1703,f1683,f1684,f1702;
mul.f32 	f1685,f1698,f1683;
{  cvt.rn.bf16.f32 %rs60,f1685;}
{  cvt.rn.bf16.f32 %rs57,f1682;}
mov.b32 	r74,{%rs57,%rs60};
mov.b32 	{%rs61,%rs64},r614;
{ cvt.f32.bf16 f1686,%rs61;}
mov.b32 	{%rs62,%rs65},r623;
{ cvt.f32.bf16 f1687,%rs62;}
fma.rn.f32 	f1704,f1686,f1687,f1703;
mul.f32 	f1688,f1698,f1686;
{ cvt.f32.bf16 f1689,%rs64;}
{ cvt.f32.bf16 f1690,%rs65;}
fma.rn.f32 	f1705,f1689,f1690,f1704;
mul.f32 	f1691,f1698,f1689;
{  cvt.rn.bf16.f32 %rs66,f1691;}
{  cvt.rn.bf16.f32 %rs63,f1688;}
mov.b32 	r75,{%rs63,%rs66};
mov.b32 	{%rs67,%rs70},r615;
{ cvt.f32.bf16 f1692,%rs67;}
mov.b32 	{%rs68,%rs71},r624;
{ cvt.f32.bf16 f1693,%rs68;}
fma.rn.f32 	f1706,f1692,f1693,f1705;
mul.f32 	f1694,f1698,f1692;
{ cvt.f32.bf16 f1695,%rs70;}
{ cvt.f32.bf16 f1696,%rs71;}
fma.rn.f32 	f1707,f1695,f1696,f1706;
mul.f32 	f1697,f1698,f1695;
{  cvt.rn.bf16.f32 %rs72,f1697;}
{  cvt.rn.bf16.f32 %rs69,f1694;}
mov.b32 	r76,{%rs69,%rs72};
activemask.b32 r600;
mov.b32 	r629,f1707;
mov.u32 	r630,6175;
shfl.sync.bfly.b32 	r631|p39,r629,r611,r630,r600;
mov.b32 	f1708,r631;
add.f32 	f1709,f1707,f1708;
activemask.b32 r601;
mov.b32 	r632,f1709;
shfl.sync.bfly.b32 	r633|p40,r632,r619,r630,r601;
mov.b32 	f1710,r633;
add.f32 	f1711,f1709,f1710;
activemask.b32 r602;
mov.b32 	r634,f1711;
mov.u32 	r635,4;
shfl.sync.bfly.b32 	r636|p41,r634,r635,r630,r602;
mov.b32 	f1712,r636;
add.f32 	f483,f1711,f1712;
@p38 bra 	$L__BB10_47;
mul.lo.s64 	a210,a19,a12;
add.s64 	a211,a210,a13;
shl.b64 	a213,a211,2;
add.s64 	a214,a2,a213;
st.global.f32 	[a214],f483;
$L__BB10_47:
add.s64 	a217,a1,a208;
st.global.v4.u32 	[a217],{r73,r74,r75,r76};
$L__BB10_48:
add.s32 	r77,r58,48;
add.s32 	r640,r77,r510;
setp.ge.s32 	p42,r640,r1384;
@p42 bra 	$L__BB10_116;
setp.ne.s32 	p43,r61,0;
add.s32 	r644,r60,r77;
cvt.s64.s32 	a21,r644;
mul.lo.s64 	a218,a21,a10;
add.s64 	a22,a11,a218;
shl.b32 	r645,r62,3;
xor.b32  	r646,r645,r59;
shl.b32 	r647,r77,6;
add.s32 	r648,r646,r647;
shl.b32 	r649,r648,1;
add.s32 	r651,r208,r649;
mov.u32 	r652,1;
ld.shared.v4.u32 	{r653,r654,r655,r656},[r651];
mov.u32 	r660,2;
shl.b64 	a220,a22,1;
add.s64 	a221,a4,a220;
ld.global.v4.u32 	{r662,r663,r664,r665},[a221];
ld.global.f32 	f1737,[a15+192];
mov.b32 	{%rs73,%rs76},r653;
{ cvt.f32.bf16 f1713,%rs73;}
mov.b32 	{%rs74,%rs77},r662;
{ cvt.f32.bf16 f1714,%rs74;}
mov.f32 	f1738,0f00000000;
fma.rn.f32 	f1739,f1713,f1714,f1738;
mul.f32 	f1715,f1737,f1713;
{ cvt.f32.bf16 f1716,%rs76;}
{ cvt.f32.bf16 f1717,%rs77;}
fma.rn.f32 	f1740,f1716,f1717,f1739;
mul.f32 	f1718,f1737,f1716;
{  cvt.rn.bf16.f32 %rs78,f1718;}
{  cvt.rn.bf16.f32 %rs75,f1715;}
mov.b32 	r78,{%rs75,%rs78};
mov.b32 	{%rs79,%rs82},r654;
{ cvt.f32.bf16 f1719,%rs79;}
mov.b32 	{%rs80,%rs83},r663;
{ cvt.f32.bf16 f1720,%rs80;}
fma.rn.f32 	f1741,f1719,f1720,f1740;
mul.f32 	f1721,f1737,f1719;
{ cvt.f32.bf16 f1722,%rs82;}
{ cvt.f32.bf16 f1723,%rs83;}
fma.rn.f32 	f1742,f1722,f1723,f1741;
mul.f32 	f1724,f1737,f1722;
{  cvt.rn.bf16.f32 %rs84,f1724;}
{  cvt.rn.bf16.f32 %rs81,f1721;}
mov.b32 	r79,{%rs81,%rs84};
mov.b32 	{%rs85,%rs88},r655;
{ cvt.f32.bf16 f1725,%rs85;}
mov.b32 	{%rs86,%rs89},r664;
{ cvt.f32.bf16 f1726,%rs86;}
fma.rn.f32 	f1743,f1725,f1726,f1742;
mul.f32 	f1727,f1737,f1725;
{ cvt.f32.bf16 f1728,%rs88;}
{ cvt.f32.bf16 f1729,%rs89;}
fma.rn.f32 	f1744,f1728,f1729,f1743;
mul.f32 	f1730,f1737,f1728;
{  cvt.rn.bf16.f32 %rs90,f1730;}
{  cvt.rn.bf16.f32 %rs87,f1727;}
mov.b32 	r80,{%rs87,%rs90};
mov.b32 	{%rs91,%rs94},r656;
{ cvt.f32.bf16 f1731,%rs91;}
mov.b32 	{%rs92,%rs95},r665;
{ cvt.f32.bf16 f1732,%rs92;}
fma.rn.f32 	f1745,f1731,f1732,f1744;
mul.f32 	f1733,f1737,f1731;
{ cvt.f32.bf16 f1734,%rs94;}
{ cvt.f32.bf16 f1735,%rs95;}
fma.rn.f32 	f1746,f1734,f1735,f1745;
mul.f32 	f1736,f1737,f1734;
{  cvt.rn.bf16.f32 %rs96,f1736;}
{  cvt.rn.bf16.f32 %rs93,f1733;}
mov.b32 	r81,{%rs93,%rs96};
activemask.b32 r641;
mov.b32 	r670,f1746;
mov.u32 	r671,6175;
shfl.sync.bfly.b32 	r672|p44,r670,r652,r671,r641;
mov.b32 	f1747,r672;
add.f32 	f1748,f1746,f1747;
activemask.b32 r642;
mov.b32 	r673,f1748;
shfl.sync.bfly.b32 	r674|p45,r673,r660,r671,r642;
mov.b32 	f1749,r674;
add.f32 	f1750,f1748,f1749;
activemask.b32 r643;
mov.b32 	r675,f1750;
mov.u32 	r676,4;
shfl.sync.bfly.b32 	r677|p46,r675,r676,r671,r643;
mov.b32 	f1751,r677;
add.f32 	f484,f1750,f1751;
@p43 bra 	$L__BB10_51;
mul.lo.s64 	a222,a21,a12;
add.s64 	a223,a222,a13;
shl.b64 	a225,a223,2;
add.s64 	a226,a2,a225;
st.global.f32 	[a226],f484;
$L__BB10_51:
add.s64 	a229,a1,a220;
st.global.v4.u32 	[a229],{r78,r79,r80,r81};
$L__BB10_116:
ret;
}
.visible .entry _Z11hopper_dpre6PackedS_PK13__nv_bfloat16S_S_PK5RoutePKiiii(
.param .align 8 .b8 arg0[16],
.param .align 8 .b8 arg1[16],
.param .u64 arg2,
.param .align 8 .b8 arg3[16],
.param .align 8 .b8 arg4[16],
.param .u64 arg5,
.param .u64 arg6,
.param .u32 arg7,
.param .u32 arg8,
.param .u32 arg9
)
.explicitcluster
.reqnctapercluster 1,2,1
{
.reg .pred 	p<37>;
.reg .b16 	%rs<388>;
.reg .f32 	f<1671>;
.reg .b32 	r<1401>;
.reg .b64 	a<333>;
.shared .align 8 .b8 _ZZ11hopper_dpre6PackedS_PK13__nv_bfloat16S_S_PK5RoutePKiiiiE4bars[16];
ld.param.u64 	a27,[arg2];
ld.param.u64 	a28,[arg6];
ld.param.u32 	r160,[arg8];
ld.param.u32 	r161,[arg9];
ld.param.u64 	a25,[arg1];
ld.param.u64 	a23,[arg0];
cvta.to.global.u64 	a1,a27;
mov.u32 	r170,%ctaid.y;
and.b32  	r1,r170,1;
shr.u32 	r171,r170,1;
mov.u32 	r2,%ctaid.x;
and.b32  	r3,r2,1;
shr.u32 	r4,r2,1;
mov.u32 	r5,%tid.x;
shr.s32 	r172,r5,31;
shr.u32 	r173,r172,27;
add.s32 	r174,r5,r173;
and.b32  	r175,r174,-32;
sub.s32 	r6,r5,r175;
shr.u32 	r176,r172,25;
add.s32 	r177,r5,r176;
shr.s32 	r7,r177,7;
cvta.to.global.u64 	a31,a28;
cvt.u64.u32 	a4,r171;
mul.wide.s32 	a32,r171,16;
add.s64 	a33,a31,a32;
ld.global.v4.u32 	{r178,r179,r180,r181},[a33];
setp.eq.s32 	p2,r179,0;
mov.u32 	r1356,0;
mov.u32 	r1357,r1356;
mov.u32 	r1358,r1356;
mov.u32 	r1359,r1356;
mov.u32 	r1360,r1356;
mov.u32 	r1361,r1356;
mov.u32 	r1362,r1356;
@p2 bra 	$L__BB2_2;
cvt.u32.u64 	r182,a4;
shr.s32 	r183,r160,31;
shr.u32 	r184,r183,25;
add.s32 	r185,r160,r184;
shr.s32 	r1359,r185,7;
shr.s32 	r186,r161,31;
shr.u32 	r187,r186,25;
add.s32 	r188,r161,r187;
shr.s32 	r1360,r188,7;
mul.lo.s32 	r189,r1360,r1359;
mad.lo.s32 	r1358,r189,r180,r4;
mul.lo.s32 	r1356,r1360,r182;
mov.u32 	r1357,1;
mov.u32 	r1361,r178;
mov.u32 	r1362,r179;
$L__BB2_2:
setp.eq.s32 	p3,r1362,0;
@p3 bra 	$L__BB2_58;
setp.gt.s32 	p4,r5,1;
@p4 bra 	$L__BB2_5;
shl.b32 	r191,r5,3;
mov.u32 	r192,_ZZ11hopper_dpre6PackedS_PK13__nv_bfloat16S_S_PK5RoutePKiiiiE4bars;
add.s32 	r190,r192,r191;
mbarrier.init.shared::cta.b64 [r190],1;
$L__BB2_5:
bar.sync 	0;
setp.ne.s32 	p5,r5,0;
@p5 bra 	$L__BB2_9;
fence.proxy.async.shared::cta;
setp.lt.s32 	p6,r1360,1;
@p6 bra 	$L__BB2_9;
cvt.u64.u32 	a7,r1;
cvt.u64.u32 	a8,r3;
min.s32 	r36,r1360,2;
mov.u32 	r1367,0;
mov.u32 	r1366,_ZZ11hopper_dpre6PackedS_PK13__nv_bfloat16S_S_PK5RoutePKiiiiE4bars;
mov.u32 	r1365,storage;
mov.u32 	r1363,r1358;
mov.u32 	r1364,r1356;
$L__BB2_8:
mov.u32 	r197,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r1366],r197;
mul.wide.s32 	a36,r1364,2;
or.b64  	a37,a36,a7;
mul.lo.s64 	a38,a37,9216;
add.s64 	a34,a23,a38;
mov.u32 	r199,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r1365],[a34],r199,[r1366];
mul.wide.s32 	a39,r1363,2;
or.b64  	a40,a39,a8;
mul.lo.s64 	a41,a40,9216;
add.s64 	a35,a25,a41;
add.s32 	r201,r1365,9216;
mov.u32 	r202,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r201],[a35],r202,[r1366];
add.s32 	r1366,r1366,8;
add.s32 	r1365,r1365,18432;
add.s32 	r1364,r1364,r1357;
add.s32 	r1363,r1363,r1359;
add.s32 	r1367,r1367,1;
setp.lt.s32 	p7,r1367,r36;
@p7 bra 	$L__BB2_8;
$L__BB2_9:
mov.u32 	r204,storage;
shr.u32 	r205,r204,4;
and.b32  	r206,r205,16383;
mov.u32 	r207,31;
mov.u32 	r208,0;
mov.u32 	r209,-1;
shfl.sync.idx.b32 	r47|p1,r206,r208,r207,r209;
add.s32 	r210,r1,r7;
shl.b32 	r211,r210,6;
and.b32  	r215,r177,-128;
sub.s32 	r216,r5,r215;
shr.s32 	r217,r216,31;
shr.u32 	r218,r217,27;
add.s32 	r219,r216,r218;
shr.s32 	r220,r219,5;
shl.b32 	r221,r220,4;
shr.s32 	r222,r6,31;
shr.u32 	r223,r222,30;
add.s32 	r224,r6,r223;
shr.s32 	r225,r224,2;
add.s32 	r226,r221,r225;
add.s32 	r48,r226,r211;
setp.lt.s32 	p8,r1360,1;
mov.f32 	f1639,0f00000000;
mov.f32 	f1640,f1639;
mov.f32 	f1641,f1639;
mov.f32 	f1642,f1639;
mov.f32 	f1643,f1639;
mov.f32 	f1644,f1639;
mov.f32 	f1645,f1639;
mov.f32 	f1646,f1639;
mov.f32 	f1647,f1639;
mov.f32 	f1648,f1639;
mov.f32 	f1649,f1639;
mov.f32 	f1650,f1639;
mov.f32 	f1651,f1639;
mov.f32 	f1652,f1639;
mov.f32 	f1653,f1639;
mov.f32 	f1654,f1639;
mov.f32 	f1655,f1639;
mov.f32 	f1656,f1639;
mov.f32 	f1657,f1639;
mov.f32 	f1658,f1639;
mov.f32 	f1659,f1639;
mov.f32 	f1660,f1639;
mov.f32 	f1661,f1639;
mov.f32 	f1662,f1639;
mov.f32 	f1663,f1639;
mov.f32 	f1664,f1639;
mov.f32 	f1665,f1639;
mov.f32 	f1666,f1639;
mov.f32 	f1667,f1639;
mov.f32 	f1668,f1639;
mov.f32 	f1669,f1639;
mov.f32 	f1670,f1639;
@p8 bra 	$L__BB2_17;
mad.lo.s32 	r49,r7,9216,8192;
shr.s32 	r228,r48,31;
shr.u32 	r229,r228,26;
add.s32 	r230,r48,r229;
and.b32  	r231,r230,-64;
sub.s32 	r50,r48,r231;
mul.lo.s32 	r51,r7,576;
cvt.u64.u32 	a9,r1;
cvt.u64.u32 	a10,r3;
or.b32  	r52,r47,65536;
mov.u32 	r1368,0;
mov.f32 	f1639,0f00000000;
shl.b32 	r248,r50,2;
$L__BB2_11:
shr.u32 	r232,r1368,1;
and.b32  	r54,r232,1;
and.b32  	r55,r1368,1;
shl.b32 	r233,r1368,3;
and.b32  	r234,r233,8;
mov.u32 	r235,_ZZ11hopper_dpre6PackedS_PK13__nv_bfloat16S_S_PK5RoutePKiiiiE4bars;
add.s32 	r56,r235,r234;
$L__BB2_12:
{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[r56],r54; selp.b32 r236,1,0,p;}
setp.eq.s32 	p9,r236,0;
@p9 bra 	$L__BB2_12;
mov.u32 	r239,0;
mul.lo.s32 	r243,r55,18432;
add.s32 	r244,r49,r243;
add.s32 	r246,r204,r244;
add.s32 	r247,r204,r243;
add.s32 	r249,r246,r248;
ld.shared.f32 	f417,[r249];
ld.shared.f32 	f418,[r249+32];
ld.shared.f32 	f419,[r247+17408];
wgmma.fence.sync.aligned;
mad.lo.s32 	r250,r55,1152,r52;
add.s32 	r251,r250,r51;
add.s32 	r252,r250,576;
cvt.u64.u32 	a50,r251;
or.b64  	a42,a50,4611686293305294848;
cvt.u64.u32 	a51,r252;
or.b64  	a43,a51,4611686293305294848;
mov.f32 	f225,0f00000000;
mov.f32 	f226,f225;
mov.f32 	f227,f225;
mov.f32 	f228,f225;
mov.f32 	f229,f225;
mov.f32 	f230,f225;
mov.f32 	f231,f225;
mov.f32 	f232,f225;
mov.f32 	f233,f225;
mov.f32 	f234,f225;
mov.f32 	f235,f225;
mov.f32 	f236,f225;
mov.f32 	f237,f225;
mov.f32 	f238,f225;
mov.f32 	f239,f225;
mov.f32 	f240,f225;
mov.f32 	f241,f225;
mov.f32 	f242,f225;
mov.f32 	f243,f225;
mov.f32 	f244,f225;
mov.f32 	f245,f225;
mov.f32 	f246,f225;
mov.f32 	f247,f225;
mov.f32 	f248,f225;
mov.f32 	f249,f225;
mov.f32 	f250,f225;
mov.f32 	f251,f225;
mov.f32 	f252,f225;
mov.f32 	f253,f225;
mov.f32 	f254,f225;
mov.f32 	f255,f225;
mov.f32 	f256,f225;
{.reg .pred p;setp.ne.u32 p,r239,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f225,f226,f227,f228,f229,f230,f231,f232,f233,f234,f235,f236,f237,f238,f239,f240,f241,f242,f243,f244,f245,f246,f247,f248,f249,f250,f251,f252,f253,f254,f255,f256},a42,a43,p,1,1;}
add.s32 	r253,r251,2;
cvt.u64.u32 	a52,r253;
or.b64  	a44,a52,4611686293305294848;
add.s32 	r254,r250,578;
cvt.u64.u32 	a53,r254;
or.b64  	a45,a53,4611686293305294848;
mov.u32 	r242,1;
{.reg .pred p;setp.ne.u32 p,r242,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f225,f226,f227,f228,f229,f230,f231,f232,f233,f234,f235,f236,f237,f238,f239,f240,f241,f242,f243,f244,f245,f246,f247,f248,f249,f250,f251,f252,f253,f254,f255,f256},a44,a45,p,1,1;}
add.s32 	r255,r251,4;
cvt.u64.u32 	a54,r255;
or.b64  	a46,a54,4611686293305294848;
add.s32 	r256,r250,580;
cvt.u64.u32 	a55,r256;
or.b64  	a47,a55,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r242,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f225,f226,f227,f228,f229,f230,f231,f232,f233,f234,f235,f236,f237,f238,f239,f240,f241,f242,f243,f244,f245,f246,f247,f248,f249,f250,f251,f252,f253,f254,f255,f256},a46,a47,p,1,1;}
add.s32 	r257,r251,6;
cvt.u64.u32 	a56,r257;
or.b64  	a48,a56,4611686293305294848;
add.s32 	r258,r250,582;
cvt.u64.u32 	a57,r258;
or.b64  	a49,a57,4611686293305294848;
{.reg .pred p;setp.ne.u32 p,r242,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {f225,f226,f227,f228,f229,f230,f231,f232,f233,f234,f235,f236,f237,f238,f239,f240,f241,f242,f243,f244,f245,f246,f247,f248,f249,f250,f251,f252,f253,f254,f255,f256},a48,a49,p,1,1;}
wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
mul.f32 	f420,f419,f417;
fma.rn.f32 	f1639,f225,f420,f1639;
fma.rn.f32 	f1640,f226,f420,f1640;
mul.f32 	f421,f419,f418;
fma.rn.f32 	f1641,f227,f421,f1641;
fma.rn.f32 	f1642,f228,f421,f1642;
fma.rn.f32 	f1643,f229,f420,f1643;
fma.rn.f32 	f1644,f230,f420,f1644;
fma.rn.f32 	f1645,f231,f421,f1645;
fma.rn.f32 	f1646,f232,f421,f1646;
fma.rn.f32 	f1647,f233,f420,f1647;
fma.rn.f32 	f1648,f234,f420,f1648;
fma.rn.f32 	f1649,f235,f421,f1649;
fma.rn.f32 	f1650,f236,f421,f1650;
fma.rn.f32 	f1651,f237,f420,f1651;
fma.rn.f32 	f1652,f238,f420,f1652;
fma.rn.f32 	f1653,f239,f421,f1653;
fma.rn.f32 	f1654,f240,f421,f1654;
fma.rn.f32 	f1655,f241,f420,f1655;
fma.rn.f32 	f1656,f242,f420,f1656;
fma.rn.f32 	f1657,f243,f421,f1657;
fma.rn.f32 	f1658,f244,f421,f1658;
fma.rn.f32 	f1659,f245,f420,f1659;
fma.rn.f32 	f1660,f246,f420,f1660;
fma.rn.f32 	f1661,f247,f421,f1661;
fma.rn.f32 	f1662,f248,f421,f1662;
fma.rn.f32 	f1663,f249,f420,f1663;
fma.rn.f32 	f1664,f250,f420,f1664;
fma.rn.f32 	f1665,f251,f421,f1665;
fma.rn.f32 	f1666,f252,f421,f1666;
fma.rn.f32 	f1667,f253,f420,f1667;
fma.rn.f32 	f1668,f254,f420,f1668;
fma.rn.f32 	f1669,f255,f421,f1669;
fma.rn.f32 	f1670,f256,f421,f1670;
bar.sync 	0;
@p5 bra 	$L__BB2_16;
add.s32 	r57,r1368,2;
setp.ge.s32 	p11,r57,r1360;
@p11 bra 	$L__BB2_16;
shl.b32 	r1355,r1368,3;
and.b32  	r1354,r1355,8;
mov.u32 	r1353,_ZZ11hopper_dpre6PackedS_PK13__nv_bfloat16S_S_PK5RoutePKiiiiE4bars;
add.s32 	r1352,r1353,r1354;
mad.lo.s32 	r267,r57,r1357,r1356;
mad.lo.s32 	r268,r57,r1359,r1358;
mov.u32 	r260,16656;
mbarrier.arrive.expect_tx.shared::cta.b64 _,[r1352],r260;
mul.wide.s32 	a60,r267,2;
or.b64  	a61,a60,a9;
mul.lo.s64 	a62,a61,9216;
add.s64 	a58,a23,a62;
and.b32  	r269,r57,1;
mad.lo.s32 	r261,r269,18432,r204;
mov.u32 	r262,8448;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r261],[a58],r262,[r1352];
mul.wide.s32 	a63,r268,2;
or.b64  	a64,a63,a10;
mul.lo.s64 	a65,a64,9216;
add.s64 	a59,a25,a65;
add.s32 	r264,r261,9216;
mov.u32 	r265,8208;
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [r264],[a59],r265,[r1352];
$L__BB2_16:
add.s32 	r1368,r1368,1;
setp.lt.s32 	p12,r1368,r1360;
@p12 bra 	$L__BB2_11;
$L__BB2_17:
mov.u32 	r1338,%ctaid.x;
mov.u32 	r1369,0;
and.b32  	r1336,r1338,1;
shr.u32 	r1335,r1338,1;
ld.param.u32 	r1334,[arg8];
bar.sync 	0;
and.b32  	r276,r224,-4;
sub.s32 	r277,r6,r276;
shl.b32 	r59,r277,1;
cvt.s64.s32 	a11,r1334;
cvt.s64.s32 	a66,r59;
shl.b32 	r278,r1336,6;
shl.b32 	r279,r1335,7;
or.b32  	r280,r279,r278;
cvt.s64.s32 	a12,r280;
add.s64 	a13,a66,a12;
shl.b32 	r60,r277,2;
setp.ge.s32 	p13,r48,r1362;
mov.u32 	r1370,r1369;
@p13 bra 	$L__BB2_19;
add.s32 	r281,r48,r1361;
cvt.s64.s32 	a67,r281;
mul.lo.s64 	a68,a67,a11;
add.s64 	a69,a13,a68;
shl.b64 	a70,a69,2;
add.s64 	a71,a1,a70;
ld.global.v2.u32 	{r282,r283},[a71];
mov.b32 	{%rs1,%rs2},r282;
{ cvt.f32.bf16 f422,%rs1;}
{ cvt.f32.bf16 f423,%rs2;}
{  cvt.rn.bf16.f32 %rs3,f1639;}
{ cvt.f32.bf16 f425,%rs3;}
mul.f32 	f427,f422,0f3DCCCCCD;
tanh.approx.f32 f426,f427;
mul.f32 	f429,f423,0f3DCCCCCD;
tanh.approx.f32 f428,f429;
mul.f32 	f442,f422,0fBFB8AA3B;
ex2.approx.f32 	f443,f442;
add.f32 	f444,f443,0f3F800000;
mov.f32 	f445,0f3F800000;
rcp.rn.f32 	f446,f444;
mul.f32 	f447,f426,0f41200000;
mul.f32 	f448,f447,f446;
mul.f32 	f449,f428,0f41200000;
mul.f32 	f450,f425,f449;
mul.f32 	f451,f426,f426;
sub.f32 	f452,f445,f451;
sub.f32 	f453,f445,f446;
mul.f32 	f454,f448,f453;
fma.rn.f32 	f455,f452,f446,f454;
mul.f32 	f430,f450,f455;
mul.f32 	f456,f425,f448;
mul.f32 	f457,f428,f428;
sub.f32 	f458,f445,f457;
mul.f32 	f431,f458,f456;
{  cvt.rn.bf16.f32 %rs6,f431;}
{  cvt.rn.bf16.f32 %rs5,f430;}
mov.b32 	r1370,{%rs5,%rs6};
mov.b32 	{%rs7,%rs8},r283;
{ cvt.f32.bf16 f432,%rs7;}
{ cvt.f32.bf16 f433,%rs8;}
{  cvt.rn.bf16.f32 %rs9,f1640;}
{ cvt.f32.bf16 f435,%rs9;}
mul.f32 	f437,f432,0f3DCCCCCD;
tanh.approx.f32 f436,f437;
mul.f32 	f439,f433,0f3DCCCCCD;
tanh.approx.f32 f438,f439;
mul.f32 	f459,f432,0fBFB8AA3B;
ex2.approx.f32 	f460,f459;
add.f32 	f461,f460,0f3F800000;
rcp.rn.f32 	f462,f461;
mul.f32 	f463,f436,0f41200000;
mul.f32 	f464,f463,f462;
mul.f32 	f465,f438,0f41200000;
mul.f32 	f466,f435,f465;
mul.f32 	f467,f436,f436;
sub.f32 	f468,f445,f467;
sub.f32 	f469,f445,f462;
mul.f32 	f470,f464,f469;
fma.rn.f32 	f471,f468,f462,f470;
mul.f32 	f440,f466,f471;
mul.f32 	f472,f435,f464;
mul.f32 	f473,f438,f438;
sub.f32 	f474,f445,f473;
mul.f32 	f441,f474,f472;
{  cvt.rn.bf16.f32 %rs12,f441;}
{  cvt.rn.bf16.f32 %rs11,f440;}
mov.b32 	r1369,{%rs11,%rs12};
$L__BB2_19:
and.b32  	r288,r1369,2147450879;
and.b32  	r287,r1370,2147450879;
max.u16x2 r286,r287,r288;
mov.u32 	r1373,0;
max.u16x2 r289,r1373,r286;
shr.s32 	r294,r48,31;
shr.u32 	r295,r294,26;
add.s32 	r296,r48,r295;
and.b32  	r297,r296,-64;
sub.s32 	r66,r48,r297;
and.b32  	r67,r66,124;
xor.b32  	r298,r67,r60;
shl.b32 	r299,r66,8;
add.s32 	r301,r204,r299;
shl.b32 	r302,r298,1;
add.s32 	r303,r301,r302;
st.shared.v2.u32 	[r303],{r1370,r1369};
add.s32 	r68,r48,8;
setp.ge.s32 	p14,r68,r1362;
mov.u32 	r1371,r1373;
mov.u32 	r1372,r1373;
@p14 bra 	$L__BB2_21;
add.s32 	r304,r68,r1361;
cvt.s64.s32 	a72,r304;
mul.lo.s64 	a73,a72,a11;
add.s64 	a74,a13,a73;
shl.b64 	a75,a74,2;
add.s64 	a76,a1,a75;
ld.global.v2.u32 	{r305,r306},[a76];
mov.b32 	{%rs13,%rs14},r305;
{ cvt.f32.bf16 f475,%rs13;}
{ cvt.f32.bf16 f476,%rs14;}
{  cvt.rn.bf16.f32 %rs15,f1641;}
{ cvt.f32.bf16 f478,%rs15;}
mul.f32 	f480,f475,0f3DCCCCCD;
tanh.approx.f32 f479,f480;
mul.f32 	f482,f476,0f3DCCCCCD;
tanh.approx.f32 f481,f482;
mul.f32 	f495,f475,0fBFB8AA3B;
ex2.approx.f32 	f496,f495;
add.f32 	f497,f496,0f3F800000;
mov.f32 	f498,0f3F800000;
rcp.rn.f32 	f499,f497;
mul.f32 	f500,f479,0f41200000;
mul.f32 	f501,f500,f499;
mul.f32 	f502,f481,0f41200000;
mul.f32 	f503,f478,f502;
mul.f32 	f504,f479,f479;
sub.f32 	f505,f498,f504;
sub.f32 	f506,f498,f499;
mul.f32 	f507,f501,f506;
fma.rn.f32 	f508,f505,f499,f507;
mul.f32 	f483,f503,f508;
mul.f32 	f509,f478,f501;
mul.f32 	f510,f481,f481;
sub.f32 	f511,f498,f510;
mul.f32 	f484,f511,f509;
{  cvt.rn.bf16.f32 %rs18,f484;}
{  cvt.rn.bf16.f32 %rs17,f483;}
mov.b32 	r1372,{%rs17,%rs18};
mov.b32 	{%rs19,%rs20},r306;
{ cvt.f32.bf16 f485,%rs19;}
{ cvt.f32.bf16 f486,%rs20;}
{  cvt.rn.bf16.f32 %rs21,f1642;}
{ cvt.f32.bf16 f488,%rs21;}
mul.f32 	f490,f485,0f3DCCCCCD;
tanh.approx.f32 f489,f490;
mul.f32 	f492,f486,0f3DCCCCCD;
tanh.approx.f32 f491,f492;
mul.f32 	f512,f485,0fBFB8AA3B;
ex2.approx.f32 	f513,f512;
add.f32 	f514,f513,0f3F800000;
rcp.rn.f32 	f515,f514;
mul.f32 	f516,f489,0f41200000;
mul.f32 	f517,f516,f515;
mul.f32 	f518,f491,0f41200000;
mul.f32 	f519,f488,f518;
mul.f32 	f520,f489,f489;
sub.f32 	f521,f498,f520;
sub.f32 	f522,f498,f515;
mul.f32 	f523,f517,f522;
fma.rn.f32 	f524,f521,f515,f523;
mul.f32 	f493,f519,f524;
mul.f32 	f525,f488,f517;
mul.f32 	f526,f491,f491;
sub.f32 	f527,f498,f526;
mul.f32 	f494,f527,f525;
{  cvt.rn.bf16.f32 %rs24,f494;}
{  cvt.rn.bf16.f32 %rs23,f493;}
mov.b32 	r1371,{%rs23,%rs24};
$L__BB2_21:
and.b32  	r311,r1371,2147450879;
and.b32  	r310,r1372,2147450879;
max.u16x2 r309,r310,r311;
max.u16x2 r312,r1373,r309;
shr.s32 	r317,r68,31;
shr.u32 	r318,r317,26;
add.s32 	r319,r68,r318;
and.b32  	r320,r319,-64;
sub.s32 	r74,r68,r320;
and.b32  	r75,r74,124;
xor.b32  	r321,r75,r60;
shl.b32 	r322,r74,8;
add.s32 	r324,r204,r322;
shl.b32 	r325,r321,1;
add.s32 	r326,r324,r325;
st.shared.v2.u32 	[r326],{r1372,r1371};
add.s32 	r327,r59,8;
cvt.s64.s32 	a77,r327;
add.s64 	a14,a77,a12;
shl.b32 	r76,r327,1;
mov.u32 	r1374,r1373;
@p13 bra 	$L__BB2_23;
add.s32 	r328,r48,r1361;
cvt.s64.s32 	a78,r328;
mul.lo.s64 	a79,a78,a11;
add.s64 	a80,a14,a79;
shl.b64 	a81,a80,2;
add.s64 	a82,a1,a81;
ld.global.v2.u32 	{r329,r330},[a82];
mov.b32 	{%rs25,%rs26},r329;
{ cvt.f32.bf16 f528,%rs25;}
{ cvt.f32.bf16 f529,%rs26;}
{  cvt.rn.bf16.f32 %rs27,f1643;}
{ cvt.f32.bf16 f531,%rs27;}
mul.f32 	f533,f528,0f3DCCCCCD;
tanh.approx.f32 f532,f533;
mul.f32 	f535,f529,0f3DCCCCCD;
tanh.approx.f32 f534,f535;
mul.f32 	f548,f528,0fBFB8AA3B;
ex2.approx.f32 	f549,f548;
add.f32 	f550,f549,0f3F800000;
mov.f32 	f551,0f3F800000;
rcp.rn.f32 	f552,f550;
mul.f32 	f553,f532,0f41200000;
mul.f32 	f554,f553,f552;
mul.f32 	f555,f534,0f41200000;
mul.f32 	f556,f531,f555;
mul.f32 	f557,f532,f532;
sub.f32 	f558,f551,f557;
sub.f32 	f559,f551,f552;
mul.f32 	f560,f554,f559;
fma.rn.f32 	f561,f558,f552,f560;
mul.f32 	f536,f556,f561;
mul.f32 	f562,f531,f554;
mul.f32 	f563,f534,f534;
sub.f32 	f564,f551,f563;
mul.f32 	f537,f564,f562;
{  cvt.rn.bf16.f32 %rs30,f537;}
{  cvt.rn.bf16.f32 %rs29,f536;}
mov.b32 	r1374,{%rs29,%rs30};
mov.b32 	{%rs31,%rs32},r330;
{ cvt.f32.bf16 f538,%rs31;}
{ cvt.f32.bf16 f539,%rs32;}
{  cvt.rn.bf16.f32 %rs33,f1644;}
{ cvt.f32.bf16 f541,%rs33;}
mul.f32 	f543,f538,0f3DCCCCCD;
tanh.approx.f32 f542,f543;
mul.f32 	f545,f539,0f3DCCCCCD;
tanh.approx.f32 f544,f545;
mul.f32 	f565,f538,0fBFB8AA3B;
ex2.approx.f32 	f566,f565;
add.f32 	f567,f566,0f3F800000;
rcp.rn.f32 	f568,f567;
mul.f32 	f569,f542,0f41200000;
mul.f32 	f570,f569,f568;
mul.f32 	f571,f544,0f41200000;
mul.f32 	f572,f541,f571;
mul.f32 	f573,f542,f542;
sub.f32 	f574,f551,f573;
sub.f32 	f575,f551,f568;
mul.f32 	f576,f570,f575;
fma.rn.f32 	f577,f574,f568,f576;
mul.f32 	f546,f572,f577;
mul.f32 	f578,f541,f570;
mul.f32 	f579,f544,f544;
sub.f32 	f580,f551,f579;
mul.f32 	f547,f580,f578;
{  cvt.rn.bf16.f32 %rs36,f547;}
{  cvt.rn.bf16.f32 %rs35,f546;}
mov.b32 	r1373,{%rs35,%rs36};
$L__BB2_23:
and.b32  	r335,r1373,2147450879;
and.b32  	r334,r1374,2147450879;
max.u16x2 r333,r334,r335;
max.u16x2 r336,r289,r333;
xor.b32  	r341,r67,r76;
shl.b32 	r345,r341,1;
add.s32 	r346,r301,r345;
mov.u32 	r1377,0;
st.shared.v2.u32 	[r346],{r1374,r1373};
mov.u32 	r1375,r1377;
mov.u32 	r1376,r1377;
@p14 bra 	$L__BB2_25;
add.s32 	r347,r68,r1361;
cvt.s64.s32 	a83,r347;
mul.lo.s64 	a84,a83,a11;
add.s64 	a85,a14,a84;
shl.b64 	a86,a85,2;
add.s64 	a87,a1,a86;
ld.global.v2.u32 	{r348,r349},[a87];
mov.b32 	{%rs37,%rs38},r348;
{ cvt.f32.bf16 f581,%rs37;}
{ cvt.f32.bf16 f582,%rs38;}
{  cvt.rn.bf16.f32 %rs39,f1645;}
{ cvt.f32.bf16 f584,%rs39;}
mul.f32 	f586,f581,0f3DCCCCCD;
tanh.approx.f32 f585,f586;
mul.f32 	f588,f582,0f3DCCCCCD;
tanh.approx.f32 f587,f588;
mul.f32 	f601,f581,0fBFB8AA3B;
ex2.approx.f32 	f602,f601;
add.f32 	f603,f602,0f3F800000;
mov.f32 	f604,0f3F800000;
rcp.rn.f32 	f605,f603;
mul.f32 	f606,f585,0f41200000;
mul.f32 	f607,f606,f605;
mul.f32 	f608,f587,0f41200000;
mul.f32 	f609,f584,f608;
mul.f32 	f610,f585,f585;
sub.f32 	f611,f604,f610;
sub.f32 	f612,f604,f605;
mul.f32 	f613,f607,f612;
fma.rn.f32 	f614,f611,f605,f613;
mul.f32 	f589,f609,f614;
mul.f32 	f615,f584,f607;
mul.f32 	f616,f587,f587;
sub.f32 	f617,f604,f616;
mul.f32 	f590,f617,f615;
{  cvt.rn.bf16.f32 %rs42,f590;}
{  cvt.rn.bf16.f32 %rs41,f589;}
mov.b32 	r1376,{%rs41,%rs42};
mov.b32 	{%rs43,%rs44},r349;
{ cvt.f32.bf16 f591,%rs43;}
{ cvt.f32.bf16 f592,%rs44;}
{  cvt.rn.bf16.f32 %rs45,f1646;}
{ cvt.f32.bf16 f594,%rs45;}
mul.f32 	f596,f591,0f3DCCCCCD;
tanh.approx.f32 f595,f596;
mul.f32 	f598,f592,0f3DCCCCCD;
tanh.approx.f32 f597,f598;
mul.f32 	f618,f591,0fBFB8AA3B;
ex2.approx.f32 	f619,f618;
add.f32 	f620,f619,0f3F800000;
rcp.rn.f32 	f621,f620;
mul.f32 	f622,f595,0f41200000;
mul.f32 	f623,f622,f621;
mul.f32 	f624,f597,0f41200000;
mul.f32 	f625,f594,f624;
mul.f32 	f626,f595,f595;
sub.f32 	f627,f604,f626;
sub.f32 	f628,f604,f621;
mul.f32 	f629,f623,f628;
fma.rn.f32 	f630,f627,f621,f629;
mul.f32 	f599,f625,f630;
mul.f32 	f631,f594,f623;
mul.f32 	f632,f597,f597;
sub.f32 	f633,f604,f632;
mul.f32 	f600,f633,f631;
{  cvt.rn.bf16.f32 %rs48,f600;}
{  cvt.rn.bf16.f32 %rs47,f599;}
mov.b32 	r1375,{%rs47,%rs48};
$L__BB2_25:
and.b32  	r354,r1375,2147450879;
and.b32  	r353,r1376,2147450879;
max.u16x2 r352,r353,r354;
max.u16x2 r355,r312,r352;
xor.b32  	r360,r75,r76;
shl.b32 	r364,r360,1;
add.s32 	r365,r324,r364;
st.shared.v2.u32 	[r365],{r1376,r1375};
add.s32 	r366,r59,16;
cvt.s64.s32 	a88,r366;
add.s64 	a15,a88,a12;
shl.b32 	r87,r366,1;
mov.u32 	r1378,r1377;
@p13 bra 	$L__BB2_27;
add.s32 	r367,r48,r1361;
cvt.s64.s32 	a89,r367;
mul.lo.s64 	a90,a89,a11;
add.s64 	a91,a15,a90;
shl.b64 	a92,a91,2;
add.s64 	a93,a1,a92;
ld.global.v2.u32 	{r368,r369},[a93];
mov.b32 	{%rs49,%rs50},r368;
{ cvt.f32.bf16 f634,%rs49;}
{ cvt.f32.bf16 f635,%rs50;}
{  cvt.rn.bf16.f32 %rs51,f1647;}
{ cvt.f32.bf16 f637,%rs51;}
mul.f32 	f639,f634,0f3DCCCCCD;
tanh.approx.f32 f638,f639;
mul.f32 	f641,f635,0f3DCCCCCD;
tanh.approx.f32 f640,f641;
mul.f32 	f654,f634,0fBFB8AA3B;
ex2.approx.f32 	f655,f654;
add.f32 	f656,f655,0f3F800000;
mov.f32 	f657,0f3F800000;
rcp.rn.f32 	f658,f656;
mul.f32 	f659,f638,0f41200000;
mul.f32 	f660,f659,f658;
mul.f32 	f661,f640,0f41200000;
mul.f32 	f662,f637,f661;
mul.f32 	f663,f638,f638;
sub.f32 	f664,f657,f663;
sub.f32 	f665,f657,f658;
mul.f32 	f666,f660,f665;
fma.rn.f32 	f667,f664,f658,f666;
mul.f32 	f642,f662,f667;
mul.f32 	f668,f637,f660;
mul.f32 	f669,f640,f640;
sub.f32 	f670,f657,f669;
mul.f32 	f643,f670,f668;
{  cvt.rn.bf16.f32 %rs54,f643;}
{  cvt.rn.bf16.f32 %rs53,f642;}
mov.b32 	r1378,{%rs53,%rs54};
mov.b32 	{%rs55,%rs56},r369;
{ cvt.f32.bf16 f644,%rs55;}
{ cvt.f32.bf16 f645,%rs56;}
{  cvt.rn.bf16.f32 %rs57,f1648;}
{ cvt.f32.bf16 f647,%rs57;}
mul.f32 	f649,f644,0f3DCCCCCD;
tanh.approx.f32 f648,f649;
mul.f32 	f651,f645,0f3DCCCCCD;
tanh.approx.f32 f650,f651;
mul.f32 	f671,f644,0fBFB8AA3B;
ex2.approx.f32 	f672,f671;
add.f32 	f673,f672,0f3F800000;
rcp.rn.f32 	f674,f673;
mul.f32 	f675,f648,0f41200000;
mul.f32 	f676,f675,f674;
mul.f32 	f677,f650,0f41200000;
mul.f32 	f678,f647,f677;
mul.f32 	f679,f648,f648;
sub.f32 	f680,f657,f679;
sub.f32 	f681,f657,f674;
mul.f32 	f682,f676,f681;
fma.rn.f32 	f683,f680,f674,f682;
mul.f32 	f652,f678,f683;
mul.f32 	f684,f647,f676;
mul.f32 	f685,f650,f650;
sub.f32 	f686,f657,f685;
mul.f32 	f653,f686,f684;
{  cvt.rn.bf16.f32 %rs60,f653;}
{  cvt.rn.bf16.f32 %rs59,f652;}
mov.b32 	r1377,{%rs59,%rs60};
$L__BB2_27:
and.b32  	r374,r1377,2147450879;
and.b32  	r373,r1378,2147450879;
max.u16x2 r372,r373,r374;
max.u16x2 r375,r336,r372;
xor.b32  	r380,r67,r87;
shl.b32 	r384,r380,1;
add.s32 	r385,r301,r384;
mov.u32 	r1381,0;
st.shared.v2.u32 	[r385],{r1378,r1377};
mov.u32 	r1379,r1381;
mov.u32 	r1380,r1381;
@p14 bra 	$L__BB2_29;
add.s32 	r386,r68,r1361;
cvt.s64.s32 	a94,r386;
mul.lo.s64 	a95,a94,a11;
add.s64 	a96,a15,a95;
shl.b64 	a97,a96,2;
add.s64 	a98,a1,a97;
ld.global.v2.u32 	{r387,r388},[a98];
mov.b32 	{%rs61,%rs62},r387;
{ cvt.f32.bf16 f687,%rs61;}
{ cvt.f32.bf16 f688,%rs62;}
{  cvt.rn.bf16.f32 %rs63,f1649;}
{ cvt.f32.bf16 f690,%rs63;}
mul.f32 	f692,f687,0f3DCCCCCD;
tanh.approx.f32 f691,f692;
mul.f32 	f694,f688,0f3DCCCCCD;
tanh.approx.f32 f693,f694;
mul.f32 	f707,f687,0fBFB8AA3B;
ex2.approx.f32 	f708,f707;
add.f32 	f709,f708,0f3F800000;
mov.f32 	f710,0f3F800000;
rcp.rn.f32 	f711,f709;
mul.f32 	f712,f691,0f41200000;
mul.f32 	f713,f712,f711;
mul.f32 	f714,f693,0f41200000;
mul.f32 	f715,f690,f714;
mul.f32 	f716,f691,f691;
sub.f32 	f717,f710,f716;
sub.f32 	f718,f710,f711;
mul.f32 	f719,f713,f718;
fma.rn.f32 	f720,f717,f711,f719;
mul.f32 	f695,f715,f720;
mul.f32 	f721,f690,f713;
mul.f32 	f722,f693,f693;
sub.f32 	f723,f710,f722;
mul.f32 	f696,f723,f721;
{  cvt.rn.bf16.f32 %rs66,f696;}
{  cvt.rn.bf16.f32 %rs65,f695;}
mov.b32 	r1380,{%rs65,%rs66};
mov.b32 	{%rs67,%rs68},r388;
{ cvt.f32.bf16 f697,%rs67;}
{ cvt.f32.bf16 f698,%rs68;}
{  cvt.rn.bf16.f32 %rs69,f1650;}
{ cvt.f32.bf16 f700,%rs69;}
mul.f32 	f702,f697,0f3DCCCCCD;
tanh.approx.f32 f701,f702;
mul.f32 	f704,f698,0f3DCCCCCD;
tanh.approx.f32 f703,f704;
mul.f32 	f724,f697,0fBFB8AA3B;
ex2.approx.f32 	f725,f724;
add.f32 	f726,f725,0f3F800000;
rcp.rn.f32 	f727,f726;
mul.f32 	f728,f701,0f41200000;
mul.f32 	f729,f728,f727;
mul.f32 	f730,f703,0f41200000;
mul.f32 	f731,f700,f730;
mul.f32 	f732,f701,f701;
sub.f32 	f733,f710,f732;
sub.f32 	f734,f710,f727;
mul.f32 	f735,f729,f734;
fma.rn.f32 	f736,f733,f727,f735;
mul.f32 	f705,f731,f736;
mul.f32 	f737,f700,f729;
mul.f32 	f738,f703,f703;
sub.f32 	f739,f710,f738;
mul.f32 	f706,f739,f737;
{  cvt.rn.bf16.f32 %rs72,f706;}
{  cvt.rn.bf16.f32 %rs71,f705;}
mov.b32 	r1379,{%rs71,%rs72};
$L__BB2_29:
and.b32  	r393,r1379,2147450879;
and.b32  	r392,r1380,2147450879;
max.u16x2 r391,r392,r393;
max.u16x2 r394,r355,r391;
xor.b32  	r399,r75,r87;
shl.b32 	r403,r399,1;
add.s32 	r404,r324,r403;
st.shared.v2.u32 	[r404],{r1380,r1379};
add.s32 	r405,r59,24;
cvt.s64.s32 	a99,r405;
add.s64 	a16,a99,a12;
shl.b32 	r98,r405,1;
mov.u32 	r1382,r1381;
@p13 bra 	$L__BB2_31;
add.s32 	r406,r48,r1361;
cvt.s64.s32 	a100,r406;
mul.lo.s64 	a101,a100,a11;
add.s64 	a102,a16,a101;
shl.b64 	a103,a102,2;
add.s64 	a104,a1,a103;
ld.global.v2.u32 	{r407,r408},[a104];
mov.b32 	{%rs73,%rs74},r407;
{ cvt.f32.bf16 f740,%rs73;}
{ cvt.f32.bf16 f741,%rs74;}
{  cvt.rn.bf16.f32 %rs75,f1651;}
{ cvt.f32.bf16 f743,%rs75;}
mul.f32 	f745,f740,0f3DCCCCCD;
tanh.approx.f32 f744,f745;
mul.f32 	f747,f741,0f3DCCCCCD;
tanh.approx.f32 f746,f747;
mul.f32 	f760,f740,0fBFB8AA3B;
ex2.approx.f32 	f761,f760;
add.f32 	f762,f761,0f3F800000;
mov.f32 	f763,0f3F800000;
rcp.rn.f32 	f764,f762;
mul.f32 	f765,f744,0f41200000;
mul.f32 	f766,f765,f764;
mul.f32 	f767,f746,0f41200000;
mul.f32 	f768,f743,f767;
mul.f32 	f769,f744,f744;
sub.f32 	f770,f763,f769;
sub.f32 	f771,f763,f764;
mul.f32 	f772,f766,f771;
fma.rn.f32 	f773,f770,f764,f772;
mul.f32 	f748,f768,f773;
mul.f32 	f774,f743,f766;
mul.f32 	f775,f746,f746;
sub.f32 	f776,f763,f775;
mul.f32 	f749,f776,f774;
{  cvt.rn.bf16.f32 %rs78,f749;}
{  cvt.rn.bf16.f32 %rs77,f748;}
mov.b32 	r1382,{%rs77,%rs78};
mov.b32 	{%rs79,%rs80},r408;
{ cvt.f32.bf16 f750,%rs79;}
{ cvt.f32.bf16 f751,%rs80;}
{  cvt.rn.bf16.f32 %rs81,f1652;}
{ cvt.f32.bf16 f753,%rs81;}
mul.f32 	f755,f750,0f3DCCCCCD;
tanh.approx.f32 f754,f755;
mul.f32 	f757,f751,0f3DCCCCCD;
tanh.approx.f32 f756,f757;
mul.f32 	f777,f750,0fBFB8AA3B;
ex2.approx.f32 	f778,f777;
add.f32 	f779,f778,0f3F800000;
rcp.rn.f32 	f780,f779;
mul.f32 	f781,f754,0f41200000;
mul.f32 	f782,f781,f780;
mul.f32 	f783,f756,0f41200000;
mul.f32 	f784,f753,f783;
mul.f32 	f785,f754,f754;
sub.f32 	f786,f763,f785;
sub.f32 	f787,f763,f780;
mul.f32 	f788,f782,f787;
fma.rn.f32 	f789,f786,f780,f788;
mul.f32 	f758,f784,f789;
mul.f32 	f790,f753,f782;
mul.f32 	f791,f756,f756;
sub.f32 	f792,f763,f791;
mul.f32 	f759,f792,f790;
{  cvt.rn.bf16.f32 %rs84,f759;}
{  cvt.rn.bf16.f32 %rs83,f758;}
mov.b32 	r1381,{%rs83,%rs84};
$L__BB2_31:
and.b32  	r413,r1381,2147450879;
and.b32  	r412,r1382,2147450879;
max.u16x2 r411,r412,r413;
max.u16x2 r414,r375,r411;
xor.b32  	r419,r67,r98;
shl.b32 	r423,r419,1;
add.s32 	r424,r301,r423;
mov.u32 	r1385,0;
st.shared.v2.u32 	[r424],{r1382,r1381};
mov.u32 	r1383,r1385;
mov.u32 	r1384,r1385;
@p14 bra 	$L__BB2_33;
add.s32 	r425,r68,r1361;
cvt.s64.s32 	a105,r425;
mul.lo.s64 	a106,a105,a11;
add.s64 	a107,a16,a106;
shl.b64 	a108,a107,2;
add.s64 	a109,a1,a108;
ld.global.v2.u32 	{r426,r427},[a109];
mov.b32 	{%rs85,%rs86},r426;
{ cvt.f32.bf16 f793,%rs85;}
{ cvt.f32.bf16 f794,%rs86;}
{  cvt.rn.bf16.f32 %rs87,f1653;}
{ cvt.f32.bf16 f796,%rs87;}
mul.f32 	f798,f793,0f3DCCCCCD;
tanh.approx.f32 f797,f798;
mul.f32 	f800,f794,0f3DCCCCCD;
tanh.approx.f32 f799,f800;
mul.f32 	f813,f793,0fBFB8AA3B;
ex2.approx.f32 	f814,f813;
add.f32 	f815,f814,0f3F800000;
mov.f32 	f816,0f3F800000;
rcp.rn.f32 	f817,f815;
mul.f32 	f818,f797,0f41200000;
mul.f32 	f819,f818,f817;
mul.f32 	f820,f799,0f41200000;
mul.f32 	f821,f796,f820;
mul.f32 	f822,f797,f797;
sub.f32 	f823,f816,f822;
sub.f32 	f824,f816,f817;
mul.f32 	f825,f819,f824;
fma.rn.f32 	f826,f823,f817,f825;
mul.f32 	f801,f821,f826;
mul.f32 	f827,f796,f819;
mul.f32 	f828,f799,f799;
sub.f32 	f829,f816,f828;
mul.f32 	f802,f829,f827;
{  cvt.rn.bf16.f32 %rs90,f802;}
{  cvt.rn.bf16.f32 %rs89,f801;}
mov.b32 	r1384,{%rs89,%rs90};
mov.b32 	{%rs91,%rs92},r427;
{ cvt.f32.bf16 f803,%rs91;}
{ cvt.f32.bf16 f804,%rs92;}
{  cvt.rn.bf16.f32 %rs93,f1654;}
{ cvt.f32.bf16 f806,%rs93;}
mul.f32 	f808,f803,0f3DCCCCCD;
tanh.approx.f32 f807,f808;
mul.f32 	f810,f804,0f3DCCCCCD;
tanh.approx.f32 f809,f810;
mul.f32 	f830,f803,0fBFB8AA3B;
ex2.approx.f32 	f831,f830;
add.f32 	f832,f831,0f3F800000;
rcp.rn.f32 	f833,f832;
mul.f32 	f834,f807,0f41200000;
mul.f32 	f835,f834,f833;
mul.f32 	f836,f809,0f41200000;
mul.f32 	f837,f806,f836;
mul.f32 	f838,f807,f807;
sub.f32 	f839,f816,f838;
sub.f32 	f840,f816,f833;
mul.f32 	f841,f835,f840;
fma.rn.f32 	f842,f839,f833,f841;
mul.f32 	f811,f837,f842;
mul.f32 	f843,f806,f835;
mul.f32 	f844,f809,f809;
sub.f32 	f845,f816,f844;
mul.f32 	f812,f845,f843;
{  cvt.rn.bf16.f32 %rs96,f812;}
{  cvt.rn.bf16.f32 %rs95,f811;}
mov.b32 	r1383,{%rs95,%rs96};
$L__BB2_33:
and.b32  	r432,r1383,2147450879;
and.b32  	r431,r1384,2147450879;
max.u16x2 r430,r431,r432;
max.u16x2 r433,r394,r430;
xor.b32  	r438,r75,r98;
shl.b32 	r442,r438,1;
add.s32 	r443,r324,r442;
st.shared.v2.u32 	[r443],{r1384,r1383};
add.s32 	r444,r59,32;
cvt.s64.s32 	a110,r444;
add.s64 	a17,a110,a12;
shl.b32 	r109,r444,1;
mov.u32 	r1386,r1385;
@p13 bra 	$L__BB2_35;
add.s32 	r445,r48,r1361;
cvt.s64.s32 	a111,r445;
mul.lo.s64 	a112,a111,a11;
add.s64 	a113,a17,a112;
shl.b64 	a114,a113,2;
add.s64 	a115,a1,a114;
ld.global.v2.u32 	{r446,r447},[a115];
mov.b32 	{%rs97,%rs98},r446;
{ cvt.f32.bf16 f846,%rs97;}
{ cvt.f32.bf16 f847,%rs98;}
{  cvt.rn.bf16.f32 %rs99,f1655;}
{ cvt.f32.bf16 f849,%rs99;}
mul.f32 	f851,f846,0f3DCCCCCD;
tanh.approx.f32 f850,f851;
mul.f32 	f853,f847,0f3DCCCCCD;
tanh.approx.f32 f852,f853;
mul.f32 	f866,f846,0fBFB8AA3B;
ex2.approx.f32 	f867,f866;
add.f32 	f868,f867,0f3F800000;
mov.f32 	f869,0f3F800000;
rcp.rn.f32 	f870,f868;
mul.f32 	f871,f850,0f41200000;
mul.f32 	f872,f871,f870;
mul.f32 	f873,f852,0f41200000;
mul.f32 	f874,f849,f873;
mul.f32 	f875,f850,f850;
sub.f32 	f876,f869,f875;
sub.f32 	f877,f869,f870;
mul.f32 	f878,f872,f877;
fma.rn.f32 	f879,f876,f870,f878;
mul.f32 	f854,f874,f879;
mul.f32 	f880,f849,f872;
mul.f32 	f881,f852,f852;
sub.f32 	f882,f869,f881;
mul.f32 	f855,f882,f880;
{  cvt.rn.bf16.f32 %rs102,f855;}
{  cvt.rn.bf16.f32 %rs101,f854;}
mov.b32 	r1386,{%rs101,%rs102};
mov.b32 	{%rs103,%rs104},r447;
{ cvt.f32.bf16 f856,%rs103;}
{ cvt.f32.bf16 f857,%rs104;}
{  cvt.rn.bf16.f32 %rs105,f1656;}
{ cvt.f32.bf16 f859,%rs105;}
mul.f32 	f861,f856,0f3DCCCCCD;
tanh.approx.f32 f860,f861;
mul.f32 	f863,f857,0f3DCCCCCD;
tanh.approx.f32 f862,f863;
mul.f32 	f883,f856,0fBFB8AA3B;
ex2.approx.f32 	f884,f883;
add.f32 	f885,f884,0f3F800000;
rcp.rn.f32 	f886,f885;
mul.f32 	f887,f860,0f41200000;
mul.f32 	f888,f887,f886;
mul.f32 	f889,f862,0f41200000;
mul.f32 	f890,f859,f889;
mul.f32 	f891,f860,f860;
sub.f32 	f892,f869,f891;
sub.f32 	f893,f869,f886;
mul.f32 	f894,f888,f893;
fma.rn.f32 	f895,f892,f886,f894;
mul.f32 	f864,f890,f895;
mul.f32 	f896,f859,f888;
mul.f32 	f897,f862,f862;
sub.f32 	f898,f869,f897;
mul.f32 	f865,f898,f896;
{  cvt.rn.bf16.f32 %rs108,f865;}
{  cvt.rn.bf16.f32 %rs107,f864;}
mov.b32 	r1385,{%rs107,%rs108};
$L__BB2_35:
and.b32  	r452,r1385,2147450879;
and.b32  	r451,r1386,2147450879;
max.u16x2 r450,r451,r452;
max.u16x2 r453,r414,r450;
xor.b32  	r458,r67,r109;
shl.b32 	r462,r458,1;
add.s32 	r463,r301,r462;
mov.u32 	r1389,0;
st.shared.v2.u32 	[r463],{r1386,r1385};
mov.u32 	r1387,r1389;
mov.u32 	r1388,r1389;
@p14 bra 	$L__BB2_37;
add.s32 	r464,r68,r1361;
cvt.s64.s32 	a116,r464;
mul.lo.s64 	a117,a116,a11;
add.s64 	a118,a17,a117;
shl.b64 	a119,a118,2;
add.s64 	a120,a1,a119;
ld.global.v2.u32 	{r465,r466},[a120];
mov.b32 	{%rs109,%rs110},r465;
{ cvt.f32.bf16 f899,%rs109;}
{ cvt.f32.bf16 f900,%rs110;}
{  cvt.rn.bf16.f32 %rs111,f1657;}
{ cvt.f32.bf16 f902,%rs111;}
mul.f32 	f904,f899,0f3DCCCCCD;
tanh.approx.f32 f903,f904;
mul.f32 	f906,f900,0f3DCCCCCD;
tanh.approx.f32 f905,f906;
mul.f32 	f919,f899,0fBFB8AA3B;
ex2.approx.f32 	f920,f919;
add.f32 	f921,f920,0f3F800000;
mov.f32 	f922,0f3F800000;
rcp.rn.f32 	f923,f921;
mul.f32 	f924,f903,0f41200000;
mul.f32 	f925,f924,f923;
mul.f32 	f926,f905,0f41200000;
mul.f32 	f927,f902,f926;
mul.f32 	f928,f903,f903;
sub.f32 	f929,f922,f928;
sub.f32 	f930,f922,f923;
mul.f32 	f931,f925,f930;
fma.rn.f32 	f932,f929,f923,f931;
mul.f32 	f907,f927,f932;
mul.f32 	f933,f902,f925;
mul.f32 	f934,f905,f905;
sub.f32 	f935,f922,f934;
mul.f32 	f908,f935,f933;
{  cvt.rn.bf16.f32 %rs114,f908;}
{  cvt.rn.bf16.f32 %rs113,f907;}
mov.b32 	r1388,{%rs113,%rs114};
mov.b32 	{%rs115,%rs116},r466;
{ cvt.f32.bf16 f909,%rs115;}
{ cvt.f32.bf16 f910,%rs116;}
{  cvt.rn.bf16.f32 %rs117,f1658;}
{ cvt.f32.bf16 f912,%rs117;}
mul.f32 	f914,f909,0f3DCCCCCD;
tanh.approx.f32 f913,f914;
mul.f32 	f916,f910,0f3DCCCCCD;
tanh.approx.f32 f915,f916;
mul.f32 	f936,f909,0fBFB8AA3B;
ex2.approx.f32 	f937,f936;
add.f32 	f938,f937,0f3F800000;
rcp.rn.f32 	f939,f938;
mul.f32 	f940,f913,0f41200000;
mul.f32 	f941,f940,f939;
mul.f32 	f942,f915,0f41200000;
mul.f32 	f943,f912,f942;
mul.f32 	f944,f913,f913;
sub.f32 	f945,f922,f944;
sub.f32 	f946,f922,f939;
mul.f32 	f947,f941,f946;
fma.rn.f32 	f948,f945,f939,f947;
mul.f32 	f917,f943,f948;
mul.f32 	f949,f912,f941;
mul.f32 	f950,f915,f915;
sub.f32 	f951,f922,f950;
mul.f32 	f918,f951,f949;
{  cvt.rn.bf16.f32 %rs120,f918;}
{  cvt.rn.bf16.f32 %rs119,f917;}
mov.b32 	r1387,{%rs119,%rs120};
$L__BB2_37:
and.b32  	r471,r1387,2147450879;
and.b32  	r470,r1388,2147450879;
max.u16x2 r469,r470,r471;
max.u16x2 r472,r433,r469;
xor.b32  	r477,r75,r109;
shl.b32 	r481,r477,1;
add.s32 	r482,r324,r481;
st.shared.v2.u32 	[r482],{r1388,r1387};
add.s32 	r483,r59,40;
cvt.s64.s32 	a121,r483;
add.s64 	a18,a121,a12;
shl.b32 	r120,r483,1;
mov.u32 	r1390,r1389;
@p13 bra 	$L__BB2_39;
add.s32 	r484,r48,r1361;
cvt.s64.s32 	a122,r484;
mul.lo.s64 	a123,a122,a11;
add.s64 	a124,a18,a123;
shl.b64 	a125,a124,2;
add.s64 	a126,a1,a125;
ld.global.v2.u32 	{r485,r486},[a126];
mov.b32 	{%rs121,%rs122},r485;
{ cvt.f32.bf16 f952,%rs121;}
{ cvt.f32.bf16 f953,%rs122;}
{  cvt.rn.bf16.f32 %rs123,f1659;}
{ cvt.f32.bf16 f955,%rs123;}
mul.f32 	f957,f952,0f3DCCCCCD;
tanh.approx.f32 f956,f957;
mul.f32 	f959,f953,0f3DCCCCCD;
tanh.approx.f32 f958,f959;
mul.f32 	f972,f952,0fBFB8AA3B;
ex2.approx.f32 	f973,f972;
add.f32 	f974,f973,0f3F800000;
mov.f32 	f975,0f3F800000;
rcp.rn.f32 	f976,f974;
mul.f32 	f977,f956,0f41200000;
mul.f32 	f978,f977,f976;
mul.f32 	f979,f958,0f41200000;
mul.f32 	f980,f955,f979;
mul.f32 	f981,f956,f956;
sub.f32 	f982,f975,f981;
sub.f32 	f983,f975,f976;
mul.f32 	f984,f978,f983;
fma.rn.f32 	f985,f982,f976,f984;
mul.f32 	f960,f980,f985;
mul.f32 	f986,f955,f978;
mul.f32 	f987,f958,f958;
sub.f32 	f988,f975,f987;
mul.f32 	f961,f988,f986;
{  cvt.rn.bf16.f32 %rs126,f961;}
{  cvt.rn.bf16.f32 %rs125,f960;}
mov.b32 	r1390,{%rs125,%rs126};
mov.b32 	{%rs127,%rs128},r486;
{ cvt.f32.bf16 f962,%rs127;}
{ cvt.f32.bf16 f963,%rs128;}
{  cvt.rn.bf16.f32 %rs129,f1660;}
{ cvt.f32.bf16 f965,%rs129;}
mul.f32 	f967,f962,0f3DCCCCCD;
tanh.approx.f32 f966,f967;
mul.f32 	f969,f963,0f3DCCCCCD;
tanh.approx.f32 f968,f969;
mul.f32 	f989,f962,0fBFB8AA3B;
ex2.approx.f32 	f990,f989;
add.f32 	f991,f990,0f3F800000;
rcp.rn.f32 	f992,f991;
mul.f32 	f993,f966,0f41200000;
mul.f32 	f994,f993,f992;
mul.f32 	f995,f968,0f41200000;
mul.f32 	f996,f965,f995;
mul.f32 	f997,f966,f966;
sub.f32 	f998,f975,f997;
sub.f32 	f999,f975,f992;
mul.f32 	f1000,f994,f999;
fma.rn.f32 	f1001,f998,f992,f1000;
mul.f32 	f970,f996,f1001;
mul.f32 	f1002,f965,f994;
mul.f32 	f1003,f968,f968;
sub.f32 	f1004,f975,f1003;
mul.f32 	f971,f1004,f1002;
{  cvt.rn.bf16.f32 %rs132,f971;}
{  cvt.rn.bf16.f32 %rs131,f970;}
mov.b32 	r1389,{%rs131,%rs132};
$L__BB2_39:
and.b32  	r491,r1389,2147450879;
and.b32  	r490,r1390,2147450879;
max.u16x2 r489,r490,r491;
max.u16x2 r492,r453,r489;
xor.b32  	r497,r67,r120;
shl.b32 	r501,r497,1;
add.s32 	r502,r301,r501;
mov.u32 	r1393,0;
st.shared.v2.u32 	[r502],{r1390,r1389};
mov.u32 	r1391,r1393;
mov.u32 	r1392,r1393;
@p14 bra 	$L__BB2_41;
add.s32 	r503,r68,r1361;
cvt.s64.s32 	a127,r503;
mul.lo.s64 	a128,a127,a11;
add.s64 	a129,a18,a128;
shl.b64 	a130,a129,2;
add.s64 	a131,a1,a130;
ld.global.v2.u32 	{r504,r505},[a131];
mov.b32 	{%rs133,%rs134},r504;
{ cvt.f32.bf16 f1005,%rs133;}
{ cvt.f32.bf16 f1006,%rs134;}
{  cvt.rn.bf16.f32 %rs135,f1661;}
{ cvt.f32.bf16 f1008,%rs135;}
mul.f32 	f1010,f1005,0f3DCCCCCD;
tanh.approx.f32 f1009,f1010;
mul.f32 	f1012,f1006,0f3DCCCCCD;
tanh.approx.f32 f1011,f1012;
mul.f32 	f1025,f1005,0fBFB8AA3B;
ex2.approx.f32 	f1026,f1025;
add.f32 	f1027,f1026,0f3F800000;
mov.f32 	f1028,0f3F800000;
rcp.rn.f32 	f1029,f1027;
mul.f32 	f1030,f1009,0f41200000;
mul.f32 	f1031,f1030,f1029;
mul.f32 	f1032,f1011,0f41200000;
mul.f32 	f1033,f1008,f1032;
mul.f32 	f1034,f1009,f1009;
sub.f32 	f1035,f1028,f1034;
sub.f32 	f1036,f1028,f1029;
mul.f32 	f1037,f1031,f1036;
fma.rn.f32 	f1038,f1035,f1029,f1037;
mul.f32 	f1013,f1033,f1038;
mul.f32 	f1039,f1008,f1031;
mul.f32 	f1040,f1011,f1011;
sub.f32 	f1041,f1028,f1040;
mul.f32 	f1014,f1041,f1039;
{  cvt.rn.bf16.f32 %rs138,f1014;}
{  cvt.rn.bf16.f32 %rs137,f1013;}
mov.b32 	r1392,{%rs137,%rs138};
mov.b32 	{%rs139,%rs140},r505;
{ cvt.f32.bf16 f1015,%rs139;}
{ cvt.f32.bf16 f1016,%rs140;}
{  cvt.rn.bf16.f32 %rs141,f1662;}
{ cvt.f32.bf16 f1018,%rs141;}
mul.f32 	f1020,f1015,0f3DCCCCCD;
tanh.approx.f32 f1019,f1020;
mul.f32 	f1022,f1016,0f3DCCCCCD;
tanh.approx.f32 f1021,f1022;
mul.f32 	f1042,f1015,0fBFB8AA3B;
ex2.approx.f32 	f1043,f1042;
add.f32 	f1044,f1043,0f3F800000;
rcp.rn.f32 	f1045,f1044;
mul.f32 	f1046,f1019,0f41200000;
mul.f32 	f1047,f1046,f1045;
mul.f32 	f1048,f1021,0f41200000;
mul.f32 	f1049,f1018,f1048;
mul.f32 	f1050,f1019,f1019;
sub.f32 	f1051,f1028,f1050;
sub.f32 	f1052,f1028,f1045;
mul.f32 	f1053,f1047,f1052;
fma.rn.f32 	f1054,f1051,f1045,f1053;
mul.f32 	f1023,f1049,f1054;
mul.f32 	f1055,f1018,f1047;
mul.f32 	f1056,f1021,f1021;
sub.f32 	f1057,f1028,f1056;
mul.f32 	f1024,f1057,f1055;
{  cvt.rn.bf16.f32 %rs144,f1024;}
{  cvt.rn.bf16.f32 %rs143,f1023;}
mov.b32 	r1391,{%rs143,%rs144};
$L__BB2_41:
and.b32  	r510,r1391,2147450879;
and.b32  	r509,r1392,2147450879;
max.u16x2 r508,r509,r510;
max.u16x2 r511,r472,r508;
xor.b32  	r516,r75,r120;
shl.b32 	r520,r516,1;
add.s32 	r521,r324,r520;
st.shared.v2.u32 	[r521],{r1392,r1391};
add.s32 	r522,r59,48;
cvt.s64.s32 	a132,r522;
add.s64 	a19,a132,a12;
shl.b32 	r131,r522,1;
mov.u32 	r1394,r1393;
@p13 bra 	$L__BB2_43;
add.s32 	r523,r48,r1361;
cvt.s64.s32 	a133,r523;
mul.lo.s64 	a134,a133,a11;
add.s64 	a135,a19,a134;
shl.b64 	a136,a135,2;
add.s64 	a137,a1,a136;
ld.global.v2.u32 	{r524,r525},[a137];
mov.b32 	{%rs145,%rs146},r524;
{ cvt.f32.bf16 f1058,%rs145;}
{ cvt.f32.bf16 f1059,%rs146;}
{  cvt.rn.bf16.f32 %rs147,f1663;}
{ cvt.f32.bf16 f1061,%rs147;}
mul.f32 	f1063,f1058,0f3DCCCCCD;
tanh.approx.f32 f1062,f1063;
mul.f32 	f1065,f1059,0f3DCCCCCD;
tanh.approx.f32 f1064,f1065;
mul.f32 	f1078,f1058,0fBFB8AA3B;
ex2.approx.f32 	f1079,f1078;
add.f32 	f1080,f1079,0f3F800000;
mov.f32 	f1081,0f3F800000;
rcp.rn.f32 	f1082,f1080;
mul.f32 	f1083,f1062,0f41200000;
mul.f32 	f1084,f1083,f1082;
mul.f32 	f1085,f1064,0f41200000;
mul.f32 	f1086,f1061,f1085;
mul.f32 	f1087,f1062,f1062;
sub.f32 	f1088,f1081,f1087;
sub.f32 	f1089,f1081,f1082;
mul.f32 	f1090,f1084,f1089;
fma.rn.f32 	f1091,f1088,f1082,f1090;
mul.f32 	f1066,f1086,f1091;
mul.f32 	f1092,f1061,f1084;
mul.f32 	f1093,f1064,f1064;
sub.f32 	f1094,f1081,f1093;
mul.f32 	f1067,f1094,f1092;
{  cvt.rn.bf16.f32 %rs150,f1067;}
{  cvt.rn.bf16.f32 %rs149,f1066;}
mov.b32 	r1394,{%rs149,%rs150};
mov.b32 	{%rs151,%rs152},r525;
{ cvt.f32.bf16 f1068,%rs151;}
{ cvt.f32.bf16 f1069,%rs152;}
{  cvt.rn.bf16.f32 %rs153,f1664;}
{ cvt.f32.bf16 f1071,%rs153;}
mul.f32 	f1073,f1068,0f3DCCCCCD;
tanh.approx.f32 f1072,f1073;
mul.f32 	f1075,f1069,0f3DCCCCCD;
tanh.approx.f32 f1074,f1075;
mul.f32 	f1095,f1068,0fBFB8AA3B;
ex2.approx.f32 	f1096,f1095;
add.f32 	f1097,f1096,0f3F800000;
rcp.rn.f32 	f1098,f1097;
mul.f32 	f1099,f1072,0f41200000;
mul.f32 	f1100,f1099,f1098;
mul.f32 	f1101,f1074,0f41200000;
mul.f32 	f1102,f1071,f1101;
mul.f32 	f1103,f1072,f1072;
sub.f32 	f1104,f1081,f1103;
sub.f32 	f1105,f1081,f1098;
mul.f32 	f1106,f1100,f1105;
fma.rn.f32 	f1107,f1104,f1098,f1106;
mul.f32 	f1076,f1102,f1107;
mul.f32 	f1108,f1071,f1100;
mul.f32 	f1109,f1074,f1074;
sub.f32 	f1110,f1081,f1109;
mul.f32 	f1077,f1110,f1108;
{  cvt.rn.bf16.f32 %rs156,f1077;}
{  cvt.rn.bf16.f32 %rs155,f1076;}
mov.b32 	r1393,{%rs155,%rs156};
$L__BB2_43:
and.b32  	r530,r1393,2147450879;
and.b32  	r529,r1394,2147450879;
max.u16x2 r528,r529,r530;
max.u16x2 r531,r492,r528;
xor.b32  	r536,r67,r131;
shl.b32 	r540,r536,1;
add.s32 	r541,r301,r540;
mov.u32 	r1397,0;
st.shared.v2.u32 	[r541],{r1394,r1393};
mov.u32 	r1395,r1397;
mov.u32 	r1396,r1397;
@p14 bra 	$L__BB2_45;
add.s32 	r542,r68,r1361;
cvt.s64.s32 	a138,r542;
mul.lo.s64 	a139,a138,a11;
add.s64 	a140,a19,a139;
shl.b64 	a141,a140,2;
add.s64 	a142,a1,a141;
ld.global.v2.u32 	{r543,r544},[a142];
mov.b32 	{%rs157,%rs158},r543;
{ cvt.f32.bf16 f1111,%rs157;}
{ cvt.f32.bf16 f1112,%rs158;}
{  cvt.rn.bf16.f32 %rs159,f1665;}
{ cvt.f32.bf16 f1114,%rs159;}
mul.f32 	f1116,f1111,0f3DCCCCCD;
tanh.approx.f32 f1115,f1116;
mul.f32 	f1118,f1112,0f3DCCCCCD;
tanh.approx.f32 f1117,f1118;
mul.f32 	f1131,f1111,0fBFB8AA3B;
ex2.approx.f32 	f1132,f1131;
add.f32 	f1133,f1132,0f3F800000;
mov.f32 	f1134,0f3F800000;
rcp.rn.f32 	f1135,f1133;
mul.f32 	f1136,f1115,0f41200000;
mul.f32 	f1137,f1136,f1135;
mul.f32 	f1138,f1117,0f41200000;
mul.f32 	f1139,f1114,f1138;
mul.f32 	f1140,f1115,f1115;
sub.f32 	f1141,f1134,f1140;
sub.f32 	f1142,f1134,f1135;
mul.f32 	f1143,f1137,f1142;
fma.rn.f32 	f1144,f1141,f1135,f1143;
mul.f32 	f1119,f1139,f1144;
mul.f32 	f1145,f1114,f1137;
mul.f32 	f1146,f1117,f1117;
sub.f32 	f1147,f1134,f1146;
mul.f32 	f1120,f1147,f1145;
{  cvt.rn.bf16.f32 %rs162,f1120;}
{  cvt.rn.bf16.f32 %rs161,f1119;}
mov.b32 	r1396,{%rs161,%rs162};
mov.b32 	{%rs163,%rs164},r544;
{ cvt.f32.bf16 f1121,%rs163;}
{ cvt.f32.bf16 f1122,%rs164;}
{  cvt.rn.bf16.f32 %rs165,f1666;}
{ cvt.f32.bf16 f1124,%rs165;}
mul.f32 	f1126,f1121,0f3DCCCCCD;
tanh.approx.f32 f1125,f1126;
mul.f32 	f1128,f1122,0f3DCCCCCD;
tanh.approx.f32 f1127,f1128;
mul.f32 	f1148,f1121,0fBFB8AA3B;
ex2.approx.f32 	f1149,f1148;
add.f32 	f1150,f1149,0f3F800000;
rcp.rn.f32 	f1151,f1150;
mul.f32 	f1152,f1125,0f41200000;
mul.f32 	f1153,f1152,f1151;
mul.f32 	f1154,f1127,0f41200000;
mul.f32 	f1155,f1124,f1154;
mul.f32 	f1156,f1125,f1125;
sub.f32 	f1157,f1134,f1156;
sub.f32 	f1158,f1134,f1151;
mul.f32 	f1159,f1153,f1158;
fma.rn.f32 	f1160,f1157,f1151,f1159;
mul.f32 	f1129,f1155,f1160;
mul.f32 	f1161,f1124,f1153;
mul.f32 	f1162,f1127,f1127;
sub.f32 	f1163,f1134,f1162;
mul.f32 	f1130,f1163,f1161;
{  cvt.rn.bf16.f32 %rs168,f1130;}
{  cvt.rn.bf16.f32 %rs167,f1129;}
mov.b32 	r1395,{%rs167,%rs168};
$L__BB2_45:
and.b32  	r549,r1395,2147450879;
and.b32  	r548,r1396,2147450879;
max.u16x2 r547,r548,r549;
max.u16x2 r550,r511,r547;
xor.b32  	r555,r75,r131;
shl.b32 	r559,r555,1;
add.s32 	r560,r324,r559;
st.shared.v2.u32 	[r560],{r1396,r1395};
add.s32 	r561,r59,56;
cvt.s64.s32 	a143,r561;
add.s64 	a20,a143,a12;
shl.b32 	r142,r561,1;
mov.u32 	r1398,r1397;
@p13 bra 	$L__BB2_47;
add.s32 	r562,r48,r1361;
cvt.s64.s32 	a144,r562;
mul.lo.s64 	a145,a144,a11;
add.s64 	a146,a20,a145;
shl.b64 	a147,a146,2;
add.s64 	a148,a1,a147;
ld.global.v2.u32 	{r563,r564},[a148];
mov.b32 	{%rs169,%rs170},r563;
{ cvt.f32.bf16 f1164,%rs169;}
{ cvt.f32.bf16 f1165,%rs170;}
{  cvt.rn.bf16.f32 %rs171,f1667;}
{ cvt.f32.bf16 f1167,%rs171;}
mul.f32 	f1169,f1164,0f3DCCCCCD;
tanh.approx.f32 f1168,f1169;
mul.f32 	f1171,f1165,0f3DCCCCCD;
tanh.approx.f32 f1170,f1171;
mul.f32 	f1184,f1164,0fBFB8AA3B;
ex2.approx.f32 	f1185,f1184;
add.f32 	f1186,f1185,0f3F800000;
mov.f32 	f1187,0f3F800000;
rcp.rn.f32 	f1188,f1186;
mul.f32 	f1189,f1168,0f41200000;
mul.f32 	f1190,f1189,f1188;
mul.f32 	f1191,f1170,0f41200000;
mul.f32 	f1192,f1167,f1191;
mul.f32 	f1193,f1168,f1168;
sub.f32 	f1194,f1187,f1193;
sub.f32 	f1195,f1187,f1188;
mul.f32 	f1196,f1190,f1195;
fma.rn.f32 	f1197,f1194,f1188,f1196;
mul.f32 	f1172,f1192,f1197;
mul.f32 	f1198,f1167,f1190;
mul.f32 	f1199,f1170,f1170;
sub.f32 	f1200,f1187,f1199;
mul.f32 	f1173,f1200,f1198;
{  cvt.rn.bf16.f32 %rs174,f1173;}
{  cvt.rn.bf16.f32 %rs173,f1172;}
mov.b32 	r1398,{%rs173,%rs174};
mov.b32 	{%rs175,%rs176},r564;
{ cvt.f32.bf16 f1174,%rs175;}
{ cvt.f32.bf16 f1175,%rs176;}
{  cvt.rn.bf16.f32 %rs177,f1668;}
{ cvt.f32.bf16 f1177,%rs177;}
mul.f32 	f1179,f1174,0f3DCCCCCD;
tanh.approx.f32 f1178,f1179;
mul.f32 	f1181,f1175,0f3DCCCCCD;
tanh.approx.f32 f1180,f1181;
mul.f32 	f1201,f1174,0fBFB8AA3B;
ex2.approx.f32 	f1202,f1201;
add.f32 	f1203,f1202,0f3F800000;
rcp.rn.f32 	f1204,f1203;
mul.f32 	f1205,f1178,0f41200000;
mul.f32 	f1206,f1205,f1204;
mul.f32 	f1207,f1180,0f41200000;
mul.f32 	f1208,f1177,f1207;
mul.f32 	f1209,f1178,f1178;
sub.f32 	f1210,f1187,f1209;
sub.f32 	f1211,f1187,f1204;
mul.f32 	f1212,f1206,f1211;
fma.rn.f32 	f1213,f1210,f1204,f1212;
mul.f32 	f1182,f1208,f1213;
mul.f32 	f1214,f1177,f1206;
mul.f32 	f1215,f1180,f1180;
sub.f32 	f1216,f1187,f1215;
mul.f32 	f1183,f1216,f1214;
{  cvt.rn.bf16.f32 %rs180,f1183;}
{  cvt.rn.bf16.f32 %rs179,f1182;}
mov.b32 	r1397,{%rs179,%rs180};
$L__BB2_47:
and.b32  	r569,r1397,2147450879;
and.b32  	r568,r1398,2147450879;
max.u16x2 r567,r568,r569;
max.u16x2 r570,r531,r567;
xor.b32  	r575,r67,r142;
shl.b32 	r579,r575,1;
add.s32 	r580,r301,r579;
mov.u32 	r1399,0;
st.shared.v2.u32 	[r580],{r1398,r1397};
mov.u32 	r1400,r1399;
@p14 bra 	$L__BB2_49;
add.s32 	r581,r68,r1361;
cvt.s64.s32 	a149,r581;
mul.lo.s64 	a150,a149,a11;
add.s64 	a151,a20,a150;
shl.b64 	a152,a151,2;
add.s64 	a153,a1,a152;
ld.global.v2.u32 	{r582,r583},[a153];
mov.b32 	{%rs181,%rs182},r582;
{ cvt.f32.bf16 f1217,%rs181;}
{ cvt.f32.bf16 f1218,%rs182;}
{  cvt.rn.bf16.f32 %rs183,f1669;}
{ cvt.f32.bf16 f1220,%rs183;}
mul.f32 	f1222,f1217,0f3DCCCCCD;
tanh.approx.f32 f1221,f1222;
mul.f32 	f1224,f1218,0f3DCCCCCD;
tanh.approx.f32 f1223,f1224;
mul.f32 	f1237,f1217,0fBFB8AA3B;
ex2.approx.f32 	f1238,f1237;
add.f32 	f1239,f1238,0f3F800000;
mov.f32 	f1240,0f3F800000;
rcp.rn.f32 	f1241,f1239;
mul.f32 	f1242,f1221,0f41200000;
mul.f32 	f1243,f1242,f1241;
mul.f32 	f1244,f1223,0f41200000;
mul.f32 	f1245,f1220,f1244;
mul.f32 	f1246,f1221,f1221;
sub.f32 	f1247,f1240,f1246;
sub.f32 	f1248,f1240,f1241;
mul.f32 	f1249,f1243,f1248;
fma.rn.f32 	f1250,f1247,f1241,f1249;
mul.f32 	f1225,f1245,f1250;
mul.f32 	f1251,f1220,f1243;
mul.f32 	f1252,f1223,f1223;
sub.f32 	f1253,f1240,f1252;
mul.f32 	f1226,f1253,f1251;
{  cvt.rn.bf16.f32 %rs186,f1226;}
{  cvt.rn.bf16.f32 %rs185,f1225;}
mov.b32 	r1400,{%rs185,%rs186};
mov.b32 	{%rs187,%rs188},r583;
{ cvt.f32.bf16 f1227,%rs187;}
{ cvt.f32.bf16 f1228,%rs188;}
{  cvt.rn.bf16.f32 %rs189,f1670;}
{ cvt.f32.bf16 f1230,%rs189;}
mul.f32 	f1232,f1227,0f3DCCCCCD;
tanh.approx.f32 f1231,f1232;
mul.f32 	f1234,f1228,0f3DCCCCCD;
tanh.approx.f32 f1233,f1234;
mul.f32 	f1254,f1227,0fBFB8AA3B;
ex2.approx.f32 	f1255,f1254;
add.f32 	f1256,f1255,0f3F800000;
rcp.rn.f32 	f1257,f1256;
mul.f32 	f1258,f1231,0f41200000;
mul.f32 	f1259,f1258,f1257;
mul.f32 	f1260,f1233,0f41200000;
mul.f32 	f1261,f1230,f1260;
mul.f32 	f1262,f1231,f1231;
sub.f32 	f1263,f1240,f1262;
sub.f32 	f1264,f1240,f1257;
mul.f32 	f1265,f1259,f1264;
fma.rn.f32 	f1266,f1263,f1257,f1265;
mul.f32 	f1235,f1261,f1266;
mul.f32 	f1267,f1230,f1259;
mul.f32 	f1268,f1233,f1233;
sub.f32 	f1269,f1240,f1268;
mul.f32 	f1236,f1269,f1267;
{  cvt.rn.bf16.f32 %rs192,f1236;}
{  cvt.rn.bf16.f32 %rs191,f1235;}
mov.b32 	r1399,{%rs191,%rs192};
$L__BB2_49:
mov.u32 	r1342,%tid.x;
shr.s32 	r1341,r1342,31;
shr.u32 	r1340,r1341,27;
add.s32 	r1339,r1342,r1340;
and.b32  	r588,r1399,2147450879;
and.b32  	r587,r1400,2147450879;
max.u16x2 r586,r587,r588;
max.u16x2 r589,r550,r586;
xor.b32  	r592,r75,r142;
shl.b32 	r596,r592,1;
add.s32 	r597,r324,r596;
mov.u32 	r598,1;
st.shared.v2.u32 	[r597],{r1400,r1399};
shr.s32 	r153,r1339,5;
and.b32  	r154,r6,3;
setp.ne.s32 	p29,r154,0;
and.b32  	r602,r570,65535;
shr.u32 	r603,r570,16;
max.u32 	r604,r603,r602;
mov.u32 	r605,31;
mov.u32 	r606,-1;
shfl.sync.bfly.b32 	r607|p30,r604,r598,r605,r606;
max.u32 	r608,r604,r607;
mov.u32 	r609,2;
shfl.sync.bfly.b32 	r610|p31,r608,r609,r605,r606;
max.u32 	r155,r608,r610;
shl.b32 	r611,r66,2;
add.s32 	r612,r204,r611;
@p29 bra 	$L__BB2_51;
cvt.u16.u32 	%rs193,r155;
{ cvt.f32.bf16 f1270,%rs193;}
mov.f32 	f1271,0f38D1B717;
max.f32 	f1272,f1271,f1270;
mul.f32 	f1273,f1272,0f3B124925;
add.s32 	r1332,r612,16384;
st.shared.f32 	[r1332],f1273;
$L__BB2_51:
and.b32  	r613,r589,65535;
shr.u32 	r614,r589,16;
max.u32 	r615,r614,r613;
shfl.sync.bfly.b32 	r619|p33,r615,r598,r605,r606;
max.u32 	r620,r615,r619;
shfl.sync.bfly.b32 	r622|p34,r620,r609,r605,r606;
max.u32 	r157,r620,r622;
@p29 bra 	$L__BB2_53;
cvt.u16.u32 	%rs194,r157;
{ cvt.f32.bf16 f1274,%rs194;}
mov.f32 	f1275,0f38D1B717;
max.f32 	f1276,f1275,f1274;
mul.f32 	f1277,f1276,0f3B124925;
add.s32 	r1333,r612,16384;
st.shared.f32 	[r1333+32],f1277;
$L__BB2_53:
mov.u32 	r1347,%ctaid.x;
mov.u32 	r1346,%tid.x;
ld.param.u32 	r1345,[arg8];
mov.u32 	r1344,%ctaid.y;
shr.u32 	r1343,r1344,1;
cvt.u64.u32 	a324,r1343;
bar.sync 	0;
shl.b32 	r158,r6,2;
shl.b32 	r719,r153,12;
add.s32 	r721,r204,r719;
shl.b32 	r722,r153,4;
and.b32  	r723,r722,112;
xor.b32  	r724,r723,r158;
shl.b32 	r725,r724,1;
add.s32 	r726,r721,r725;
ld.shared.v2.u32 	{r727,r728},[r726];
mov.u32 	r627,0;
and.b32  	r625,r727,2147450879;
max.u16x2 r623,r627,r625;
and.b32  	r628,r728,2147450879;
max.u16x2 r626,r627,r628;
ld.shared.v2.u32 	{r731,r732},[r726+256];
and.b32  	r631,r731,2147450879;
max.u16x2 r629,r623,r631;
and.b32  	r634,r732,2147450879;
max.u16x2 r632,r626,r634;
ld.shared.v2.u32 	{r735,r736},[r726+512];
and.b32  	r637,r735,2147450879;
max.u16x2 r635,r629,r637;
and.b32  	r640,r736,2147450879;
max.u16x2 r638,r632,r640;
ld.shared.v2.u32 	{r739,r740},[r726+768];
and.b32  	r643,r739,2147450879;
max.u16x2 r641,r635,r643;
and.b32  	r646,r740,2147450879;
max.u16x2 r644,r638,r646;
or.b32  	r743,r722,4;
and.b32  	r744,r743,116;
xor.b32  	r745,r744,r158;
shl.b32 	r746,r745,1;
add.s32 	r747,r721,r746;
ld.shared.v2.u32 	{r748,r749},[r747+1024];
and.b32  	r649,r748,2147450879;
max.u16x2 r647,r641,r649;
and.b32  	r652,r749,2147450879;
max.u16x2 r650,r644,r652;
ld.shared.v2.u32 	{r752,r753},[r747+1280];
and.b32  	r655,r752,2147450879;
max.u16x2 r653,r647,r655;
and.b32  	r658,r753,2147450879;
max.u16x2 r656,r650,r658;
ld.shared.v2.u32 	{r756,r757},[r747+1536];
and.b32  	r661,r756,2147450879;
max.u16x2 r659,r653,r661;
and.b32  	r664,r757,2147450879;
max.u16x2 r662,r656,r664;
ld.shared.v2.u32 	{r760,r761},[r747+1792];
and.b32  	r667,r760,2147450879;
max.u16x2 r665,r659,r667;
and.b32  	r670,r761,2147450879;
max.u16x2 r668,r662,r670;
or.b32  	r764,r722,8;
and.b32  	r765,r764,120;
xor.b32  	r766,r765,r158;
shl.b32 	r767,r766,1;
add.s32 	r768,r721,r767;
ld.shared.v2.u32 	{r769,r770},[r768+2048];
and.b32  	r673,r769,2147450879;
max.u16x2 r671,r665,r673;
and.b32  	r676,r770,2147450879;
max.u16x2 r674,r668,r676;
ld.shared.v2.u32 	{r773,r774},[r768+2304];
and.b32  	r679,r773,2147450879;
max.u16x2 r677,r671,r679;
and.b32  	r682,r774,2147450879;
max.u16x2 r680,r674,r682;
ld.shared.v2.u32 	{r777,r778},[r768+2560];
and.b32  	r685,r777,2147450879;
max.u16x2 r683,r677,r685;
and.b32  	r688,r778,2147450879;
max.u16x2 r686,r680,r688;
ld.shared.v2.u32 	{r781,r782},[r768+2816];
and.b32  	r691,r781,2147450879;
max.u16x2 r689,r683,r691;
and.b32  	r694,r782,2147450879;
max.u16x2 r692,r686,r694;
or.b32  	r785,r722,12;
and.b32  	r786,r785,124;
xor.b32  	r787,r786,r158;
shl.b32 	r788,r787,1;
add.s32 	r789,r721,r788;
ld.shared.v2.u32 	{r790,r791},[r789+3072];
and.b32  	r697,r790,2147450879;
max.u16x2 r695,r689,r697;
and.b32  	r700,r791,2147450879;
max.u16x2 r698,r692,r700;
ld.shared.v2.u32 	{r794,r795},[r789+3328];
and.b32  	r703,r794,2147450879;
max.u16x2 r701,r695,r703;
and.b32  	r706,r795,2147450879;
max.u16x2 r704,r698,r706;
ld.shared.v2.u32 	{r798,r799},[r789+3584];
and.b32  	r709,r798,2147450879;
max.u16x2 r707,r701,r709;
and.b32  	r712,r799,2147450879;
max.u16x2 r710,r704,r712;
ld.shared.v2.u32 	{r802,r803},[r789+3840];
and.b32  	r715,r802,2147450879;
and.b32  	r718,r803,2147450879;
shl.b32 	r806,r1346,3;
add.s32 	r807,r204,r806;
max.u16x2 r716,r710,r718;
max.u16x2 r713,r707,r715;
st.shared.v2.u32 	[r807+17152],{r713,r716};
bar.sync 	0;
shl.b32 	r808,r1346,1;
add.s32 	r809,r204,r808;
ld.shared.u16 	r810,[r809+17152];
ld.shared.u16 	r811,[r809+17408];
max.u32 	r812,r810,r811;
ld.shared.u16 	r813,[r809+17664];
max.u32 	r814,r812,r813;
ld.shared.u16 	r815,[r809+17920];
max.u32 	r816,r814,r815;
cvt.u16.u32 	%rs195,r816;
{ cvt.f32.bf16 f1278,%rs195;}
mov.f32 	f1279,0f38D1B717;
max.f32 	f1280,f1279,f1278;
mul.f32 	f1281,f1280,0f3B124925;
shl.b32 	r817,r1346,2;
add.s32 	r159,r204,r817;
st.shared.f32 	[r159+16640],f1281;
barrier.cluster.arrive;
barrier.cluster.wait;
xor.b32  	r818,r1,1;
{ .reg .b64 %tmp;
cvt.u64.u32 	%tmp,r204;
cvta.shared.u64 	a154,%tmp; }
add.s64 	a155,a154,16640;
mapa.u64 	a156,a155,r818;
cvt.s64.s32 	a21,r1346;
mul.wide.s32 	a157,r1346,4;
add.s64 	a158,a156,a157;
ld.f32 	f1282,[a158];
ld.shared.f32 	f1283,[r159+16640];
max.f32 	f1284,f1283,f1282;
barrier.cluster.arrive;
barrier.cluster.wait;
st.shared.f32 	[r159+16640],f1284;
bar.sync 	0;
shr.s32 	r819,r1345,31;
shr.u32 	r820,r819,26;
add.s32 	r821,r1345,r820;
shr.s32 	r822,r821,6;
cvt.s64.s32 	a159,r822;
mul.lo.s64 	a160,a159,a324;
cvt.u64.u32 	a161,r1347;
add.s64 	a22,a160,a161;
setp.gt.s32 	p35,r1346,63;
@p35 bra 	$L__BB2_55;
ld.param.u64 	a332,[arg3];
cvta.to.global.u64 	a331,a332;
ld.shared.f32 	f1285,[r159+16384];
cvt.u64.u32 	a162,r1;
shl.b64 	a163,a22,1;
or.b64  	a164,a163,a162;
mul.lo.s64 	a165,a164,9216;
add.s64 	a166,a331,a165;
shl.b64 	a167,a21,2;
add.s64 	a168,a166,a167;
st.global.f32 	[a168+8192],f1285;
$L__BB2_55:
setp.eq.s32 	p36,r1,0;
@p36 bra 	$L__BB2_56;
bra.uni 	$L__BB2_57;
$L__BB2_56:
mov.u32 	r1351,%tid.x;
ld.param.u64 	a330,[arg4];
cvta.to.global.u64 	a329,a330;
shr.s32 	r1350,r1351,31;
ld.shared.f32 	f1286,[r159+16640];
shr.u32 	r824,r1350,26;
add.s32 	r825,r1351,r824;
shr.s32 	r826,r825,6;
cvt.s64.s32 	a169,r826;
shl.b64 	a170,a22,1;
add.s64 	a171,a170,a169;
mul.lo.s64 	a172,a171,9216;
add.s64 	a173,a329,a172;
and.b32  	r827,r825,-64;
sub.s32 	r828,r1351,r827;
mul.wide.s32 	a174,r828,4;
add.s64 	a175,a173,a174;
st.global.f32 	[a175+8192],f1286;
$L__BB2_57:
mov.u32 	r1349,%tid.x;
ld.param.u64 	a328,[arg4];
cvta.to.global.u64 	a327,a328;
shr.s32 	r1348,r1349,31;
ld.param.u64 	a326,[arg3];
cvta.to.global.u64 	a325,a326;
shl.b64 	a176,a22,1;
and.b32  	r829,r153,124;
xor.b32  	r830,r829,r158;
cvt.u64.u32 	a177,r1;
or.b64  	a178,a176,a177;
mul.lo.s64 	a179,a178,9216;
shl.b32 	r834,r153,7;
add.s32 	r835,r724,r834;
cvt.s64.s32 	a180,r835;
add.s64 	a181,a179,a180;
shl.b32 	r836,r153,8;
add.s32 	r838,r204,r836;
shl.b32 	r839,r830,1;
add.s32 	r840,r838,r839;
ld.shared.u16 	%rs196,[r840];
{ cvt.f32.bf16 f1287,%rs196;}
ld.shared.u16 	%rs197,[r840+2];
{ cvt.f32.bf16 f1288,%rs197;}
ld.shared.u16 	%rs198,[r840+4];
{ cvt.f32.bf16 f1289,%rs198;}
ld.shared.u16 	%rs199,[r840+6];
{ cvt.f32.bf16 f1290,%rs199;}
shl.b32 	r841,r153,2;
add.s32 	r842,r204,r841;
ld.shared.f32 	f1543,[r842+16384];
rcp.rn.f32 	f1544,f1543;
mul.f32 	f1291,f1287,f1544;
mul.f32 	f1292,f1288,f1544;
{cvt.rn.satfinite.e4m3x2.f32 %rs200,f1292,f1291;}
mul.f32 	f1293,f1289,f1544;
mul.f32 	f1294,f1290,f1544;
{cvt.rn.satfinite.e4m3x2.f32 %rs201,f1294,f1293;}
mov.b32 	r843,{%rs200,%rs201};
add.s64 	a182,a325,a181;
st.global.u32 	[a182],r843;
shr.u32 	r845,r1348,28;
add.s32 	r846,r1349,r845;
and.b32  	r847,r846,-16;
sub.s32 	r848,r1349,r847;
shr.u32 	r849,r1348,22;
add.s32 	r850,r1349,r849;
shr.s32 	r851,r850,10;
cvt.s64.s32 	a183,r851;
add.s64 	a184,a176,a183;
mul.lo.s64 	a185,a184,9216;
shr.s32 	r852,r846,4;
shr.s32 	r853,r846,31;
shr.u32 	r854,r853,26;
add.s32 	r855,r852,r854;
and.b32  	r856,r855,-64;
sub.s32 	r857,r852,r856;
shl.b32 	r858,r1,6;
shl.b32 	r859,r848,2;
add.s32 	r860,r858,r859;
shl.b32 	r861,r857,7;
shl.b32 	r862,r857,4;
and.b32  	r863,r862,112;
xor.b32  	r864,r863,r860;
add.s32 	r865,r864,r861;
cvt.s64.s32 	a186,r865;
add.s64 	a187,a185,a186;
and.b32  	r866,r859,124;
xor.b32  	r867,r852,r866;
shl.b32 	r868,r867,1;
shl.b32 	r869,r848,10;
add.s32 	r870,r204,r869;
add.s32 	r871,r870,r868;
ld.shared.u16 	%rs202,[r871];
{ cvt.f32.bf16 f1295,%rs202;}
add.s32 	r872,r870,256;
add.s32 	r873,r872,r868;
ld.shared.u16 	%rs203,[r873];
{ cvt.f32.bf16 f1296,%rs203;}
add.s32 	r874,r870,512;
add.s32 	r875,r874,r868;
ld.shared.u16 	%rs204,[r875];
{ cvt.f32.bf16 f1297,%rs204;}
add.s32 	r876,r870,768;
add.s32 	r877,r876,r868;
ld.shared.u16 	%rs205,[r877];
{ cvt.f32.bf16 f1298,%rs205;}
shl.b32 	r878,r852,2;
add.s32 	r879,r204,r878;
ld.shared.f32 	f1545,[r879+16640];
rcp.rn.f32 	f1546,f1545;
mul.f32 	f1299,f1295,f1546;
mul.f32 	f1300,f1296,f1546;
{cvt.rn.satfinite.e4m3x2.f32 %rs206,f1300,f1299;}
mul.f32 	f1301,f1297,f1546;
mul.f32 	f1302,f1298,f1546;
{cvt.rn.satfinite.e4m3x2.f32 %rs207,f1302,f1301;}
mov.b32 	r880,{%rs206,%rs207};
add.s64 	a188,a327,a187;
st.global.u32 	[a188],r880;
add.s32 	r881,r153,4;
and.b32  	r882,r881,124;
xor.b32  	r883,r882,r158;
shl.b32 	r884,r881,7;
shl.b32 	r885,r881,4;
and.b32  	r886,r885,112;
xor.b32  	r887,r886,r158;
add.s32 	r888,r887,r884;
cvt.s64.s32 	a189,r888;
add.s64 	a190,a179,a189;
shl.b32 	r889,r883,1;
add.s32 	r890,r838,r889;
ld.shared.u16 	%rs208,[r890+1024];
{ cvt.f32.bf16 f1303,%rs208;}
ld.shared.u16 	%rs209,[r890+1026];
{ cvt.f32.bf16 f1304,%rs209;}
ld.shared.u16 	%rs210,[r890+1028];
{ cvt.f32.bf16 f1305,%rs210;}
ld.shared.u16 	%rs211,[r890+1030];
{ cvt.f32.bf16 f1306,%rs211;}
ld.shared.f32 	f1547,[r842+16400];
rcp.rn.f32 	f1548,f1547;
mul.f32 	f1307,f1303,f1548;
mul.f32 	f1308,f1304,f1548;
{cvt.rn.satfinite.e4m3x2.f32 %rs212,f1308,f1307;}
mul.f32 	f1309,f1305,f1548;
mul.f32 	f1310,f1306,f1548;
{cvt.rn.satfinite.e4m3x2.f32 %rs213,f1310,f1309;}
mov.b32 	r891,{%rs212,%rs213};
add.s64 	a191,a325,a190;
st.global.u32 	[a191],r891;
add.s32 	r892,r852,8;
shr.s32 	r893,r892,31;
shr.u32 	r894,r893,26;
add.s32 	r895,r892,r894;
shr.s32 	r896,r895,6;
cvt.s64.s32 	a192,r896;
add.s64 	a193,a176,a192;
mul.lo.s64 	a194,a193,9216;
and.b32  	r897,r895,-64;
sub.s32 	r898,r892,r897;
shl.b32 	r899,r898,7;
shl.b32 	r900,r898,4;
and.b32  	r901,r900,112;
xor.b32  	r902,r901,r860;
add.s32 	r903,r902,r899;
cvt.s64.s32 	a195,r903;
add.s64 	a196,a194,a195;
xor.b32  	r904,r892,r866;
shl.b32 	r905,r904,1;
add.s32 	r906,r870,r905;
ld.shared.u16 	%rs214,[r906];
{ cvt.f32.bf16 f1311,%rs214;}
add.s32 	r907,r872,r905;
ld.shared.u16 	%rs215,[r907];
{ cvt.f32.bf16 f1312,%rs215;}
add.s32 	r908,r874,r905;
ld.shared.u16 	%rs216,[r908];
{ cvt.f32.bf16 f1313,%rs216;}
add.s32 	r909,r876,r905;
ld.shared.u16 	%rs217,[r909];
{ cvt.f32.bf16 f1314,%rs217;}
ld.shared.f32 	f1549,[r879+16672];
rcp.rn.f32 	f1550,f1549;
mul.f32 	f1315,f1311,f1550;
mul.f32 	f1316,f1312,f1550;
{cvt.rn.satfinite.e4m3x2.f32 %rs218,f1316,f1315;}
mul.f32 	f1317,f1313,f1550;
mul.f32 	f1318,f1314,f1550;
{cvt.rn.satfinite.e4m3x2.f32 %rs219,f1318,f1317;}
mov.b32 	r910,{%rs218,%rs219};
add.s64 	a197,a327,a196;
st.global.u32 	[a197],r910;
add.s32 	r911,r153,8;
and.b32  	r912,r911,124;
xor.b32  	r913,r912,r158;
shl.b32 	r914,r911,7;
shl.b32 	r915,r911,4;
and.b32  	r916,r915,112;
xor.b32  	r917,r916,r158;
add.s32 	r918,r917,r914;
cvt.s64.s32 	a198,r918;
add.s64 	a199,a179,a198;
shl.b32 	r919,r913,1;
add.s32 	r920,r838,r919;
ld.shared.u16 	%rs220,[r920+2048];
{ cvt.f32.bf16 f1319,%rs220;}
ld.shared.u16 	%rs221,[r920+2050];
{ cvt.f32.bf16 f1320,%rs221;}
ld.shared.u16 	%rs222,[r920+2052];
{ cvt.f32.bf16 f1321,%rs222;}
ld.shared.u16 	%rs223,[r920+2054];
{ cvt.f32.bf16 f1322,%rs223;}
ld.shared.f32 	f1551,[r842+16416];
rcp.rn.f32 	f1552,f1551;
mul.f32 	f1323,f1319,f1552;
mul.f32 	f1324,f1320,f1552;
{cvt.rn.satfinite.e4m3x2.f32 %rs224,f1324,f1323;}
mul.f32 	f1325,f1321,f1552;
mul.f32 	f1326,f1322,f1552;
{cvt.rn.satfinite.e4m3x2.f32 %rs225,f1326,f1325;}
mov.b32 	r921,{%rs224,%rs225};
add.s64 	a200,a325,a199;
st.global.u32 	[a200],r921;
add.s32 	r922,r852,16;
shr.s32 	r923,r922,31;
shr.u32 	r924,r923,26;
add.s32 	r925,r922,r924;
shr.s32 	r926,r925,6;
cvt.s64.s32 	a201,r926;
add.s64 	a202,a176,a201;
mul.lo.s64 	a203,a202,9216;
and.b32  	r927,r925,-64;
sub.s32 	r928,r922,r927;
shl.b32 	r929,r928,7;
shl.b32 	r930,r928,4;
and.b32  	r931,r930,112;
xor.b32  	r932,r931,r860;
add.s32 	r933,r932,r929;
cvt.s64.s32 	a204,r933;
add.s64 	a205,a203,a204;
xor.b32  	r934,r922,r866;
shl.b32 	r935,r934,1;
add.s32 	r936,r870,r935;
ld.shared.u16 	%rs226,[r936];
{ cvt.f32.bf16 f1327,%rs226;}
add.s32 	r937,r872,r935;
ld.shared.u16 	%rs227,[r937];
{ cvt.f32.bf16 f1328,%rs227;}
add.s32 	r938,r874,r935;
ld.shared.u16 	%rs228,[r938];
{ cvt.f32.bf16 f1329,%rs228;}
add.s32 	r939,r876,r935;
ld.shared.u16 	%rs229,[r939];
{ cvt.f32.bf16 f1330,%rs229;}
ld.shared.f32 	f1553,[r879+16704];
rcp.rn.f32 	f1554,f1553;
mul.f32 	f1331,f1327,f1554;
mul.f32 	f1332,f1328,f1554;
{cvt.rn.satfinite.e4m3x2.f32 %rs230,f1332,f1331;}
mul.f32 	f1333,f1329,f1554;
mul.f32 	f1334,f1330,f1554;
{cvt.rn.satfinite.e4m3x2.f32 %rs231,f1334,f1333;}
mov.b32 	r940,{%rs230,%rs231};
add.s64 	a206,a327,a205;
st.global.u32 	[a206],r940;
add.s32 	r941,r153,12;
and.b32  	r942,r941,124;
xor.b32  	r943,r942,r158;
shl.b32 	r944,r941,7;
shl.b32 	r945,r941,4;
and.b32  	r946,r945,112;
xor.b32  	r947,r946,r158;
add.s32 	r948,r947,r944;
cvt.s64.s32 	a207,r948;
add.s64 	a208,a179,a207;
shl.b32 	r949,r943,1;
add.s32 	r950,r838,r949;
ld.shared.u16 	%rs232,[r950+3072];
{ cvt.f32.bf16 f1335,%rs232;}
ld.shared.u16 	%rs233,[r950+3074];
{ cvt.f32.bf16 f1336,%rs233;}
ld.shared.u16 	%rs234,[r950+3076];
{ cvt.f32.bf16 f1337,%rs234;}
ld.shared.u16 	%rs235,[r950+3078];
{ cvt.f32.bf16 f1338,%rs235;}
ld.shared.f32 	f1555,[r842+16432];
rcp.rn.f32 	f1556,f1555;
mul.f32 	f1339,f1335,f1556;
mul.f32 	f1340,f1336,f1556;
{cvt.rn.satfinite.e4m3x2.f32 %rs236,f1340,f1339;}
mul.f32 	f1341,f1337,f1556;
mul.f32 	f1342,f1338,f1556;
{cvt.rn.satfinite.e4m3x2.f32 %rs237,f1342,f1341;}
mov.b32 	r951,{%rs236,%rs237};
add.s64 	a209,a325,a208;
st.global.u32 	[a209],r951;
add.s32 	r952,r852,24;
shr.s32 	r953,r952,31;
shr.u32 	r954,r953,26;
add.s32 	r955,r952,r954;
shr.s32 	r956,r955,6;
cvt.s64.s32 	a210,r956;
add.s64 	a211,a176,a210;
mul.lo.s64 	a212,a211,9216;
and.b32  	r957,r955,-64;
sub.s32 	r958,r952,r957;
shl.b32 	r959,r958,7;
shl.b32 	r960,r958,4;
and.b32  	r961,r960,112;
xor.b32  	r962,r961,r860;
add.s32 	r963,r962,r959;
cvt.s64.s32 	a213,r963;
add.s64 	a214,a212,a213;
xor.b32  	r964,r952,r866;
shl.b32 	r965,r964,1;
add.s32 	r966,r870,r965;
ld.shared.u16 	%rs238,[r966];
{ cvt.f32.bf16 f1343,%rs238;}
add.s32 	r967,r872,r965;
ld.shared.u16 	%rs239,[r967];
{ cvt.f32.bf16 f1344,%rs239;}
add.s32 	r968,r874,r965;
ld.shared.u16 	%rs240,[r968];
{ cvt.f32.bf16 f1345,%rs240;}
add.s32 	r969,r876,r965;
ld.shared.u16 	%rs241,[r969];
{ cvt.f32.bf16 f1346,%rs241;}
ld.shared.f32 	f1557,[r879+16736];
rcp.rn.f32 	f1558,f1557;
mul.f32 	f1347,f1343,f1558;
mul.f32 	f1348,f1344,f1558;
{cvt.rn.satfinite.e4m3x2.f32 %rs242,f1348,f1347;}
mul.f32 	f1349,f1345,f1558;
mul.f32 	f1350,f1346,f1558;
{cvt.rn.satfinite.e4m3x2.f32 %rs243,f1350,f1349;}
mov.b32 	r970,{%rs242,%rs243};
add.s64 	a215,a327,a214;
st.global.u32 	[a215],r970;
add.s32 	r971,r153,16;
and.b32  	r972,r971,124;
xor.b32  	r973,r972,r158;
shl.b32 	r974,r971,7;
shl.b32 	r975,r971,4;
and.b32  	r976,r975,112;
xor.b32  	r977,r976,r158;
add.s32 	r978,r977,r974;
cvt.s64.s32 	a216,r978;
add.s64 	a217,a179,a216;
shl.b32 	r979,r973,1;
add.s32 	r980,r838,r979;
ld.shared.u16 	%rs244,[r980+4096];
{ cvt.f32.bf16 f1351,%rs244;}
ld.shared.u16 	%rs245,[r980+4098];
{ cvt.f32.bf16 f1352,%rs245;}
ld.shared.u16 	%rs246,[r980+4100];
{ cvt.f32.bf16 f1353,%rs246;}
ld.shared.u16 	%rs247,[r980+4102];
{ cvt.f32.bf16 f1354,%rs247;}
ld.shared.f32 	f1559,[r842+16448];
rcp.rn.f32 	f1560,f1559;
mul.f32 	f1355,f1351,f1560;
mul.f32 	f1356,f1352,f1560;
{cvt.rn.satfinite.e4m3x2.f32 %rs248,f1356,f1355;}
mul.f32 	f1357,f1353,f1560;
mul.f32 	f1358,f1354,f1560;
{cvt.rn.satfinite.e4m3x2.f32 %rs249,f1358,f1357;}
mov.b32 	r981,{%rs248,%rs249};
add.s64 	a218,a325,a217;
st.global.u32 	[a218],r981;
add.s32 	r982,r852,32;
shr.s32 	r983,r982,31;
shr.u32 	r984,r983,26;
add.s32 	r985,r982,r984;
shr.s32 	r986,r985,6;
cvt.s64.s32 	a219,r986;
add.s64 	a220,a176,a219;
mul.lo.s64 	a221,a220,9216;
and.b32  	r987,r985,-64;
sub.s32 	r988,r982,r987;
shl.b32 	r989,r988,7;
shl.b32 	r990,r988,4;
and.b32  	r991,r990,112;
xor.b32  	r992,r991,r860;
add.s32 	r993,r992,r989;
cvt.s64.s32 	a222,r993;
add.s64 	a223,a221,a222;
xor.b32  	r994,r982,r866;
shl.b32 	r995,r994,1;
add.s32 	r996,r870,r995;
ld.shared.u16 	%rs250,[r996];
{ cvt.f32.bf16 f1359,%rs250;}
add.s32 	r997,r872,r995;
ld.shared.u16 	%rs251,[r997];
{ cvt.f32.bf16 f1360,%rs251;}
add.s32 	r998,r874,r995;
ld.shared.u16 	%rs252,[r998];
{ cvt.f32.bf16 f1361,%rs252;}
add.s32 	r999,r876,r995;
ld.shared.u16 	%rs253,[r999];
{ cvt.f32.bf16 f1362,%rs253;}
ld.shared.f32 	f1561,[r879+16768];
rcp.rn.f32 	f1562,f1561;
mul.f32 	f1363,f1359,f1562;
mul.f32 	f1364,f1360,f1562;
{cvt.rn.satfinite.e4m3x2.f32 %rs254,f1364,f1363;}
mul.f32 	f1365,f1361,f1562;
mul.f32 	f1366,f1362,f1562;
{cvt.rn.satfinite.e4m3x2.f32 %rs255,f1366,f1365;}
mov.b32 	r1000,{%rs254,%rs255};
add.s64 	a224,a327,a223;
st.global.u32 	[a224],r1000;
add.s32 	r1001,r153,20;
and.b32  	r1002,r1001,124;
xor.b32  	r1003,r1002,r158;
shl.b32 	r1004,r1001,7;
shl.b32 	r1005,r1001,4;
and.b32  	r1006,r1005,112;
xor.b32  	r1007,r1006,r158;
add.s32 	r1008,r1007,r1004;
cvt.s64.s32 	a225,r1008;
add.s64 	a226,a179,a225;
shl.b32 	r1009,r1003,1;
add.s32 	r1010,r838,r1009;
ld.shared.u16 	%rs256,[r1010+5120];
{ cvt.f32.bf16 f1367,%rs256;}
ld.shared.u16 	%rs257,[r1010+5122];
{ cvt.f32.bf16 f1368,%rs257;}
ld.shared.u16 	%rs258,[r1010+5124];
{ cvt.f32.bf16 f1369,%rs258;}
ld.shared.u16 	%rs259,[r1010+5126];
{ cvt.f32.bf16 f1370,%rs259;}
ld.shared.f32 	f1563,[r842+16464];
rcp.rn.f32 	f1564,f1563;
mul.f32 	f1371,f1367,f1564;
mul.f32 	f1372,f1368,f1564;
{cvt.rn.satfinite.e4m3x2.f32 %rs260,f1372,f1371;}
mul.f32 	f1373,f1369,f1564;
mul.f32 	f1374,f1370,f1564;
{cvt.rn.satfinite.e4m3x2.f32 %rs261,f1374,f1373;}
mov.b32 	r1011,{%rs260,%rs261};
add.s64 	a227,a325,a226;
st.global.u32 	[a227],r1011;
add.s32 	r1012,r852,40;
shr.s32 	r1013,r1012,31;
shr.u32 	r1014,r1013,26;
add.s32 	r1015,r1012,r1014;
shr.s32 	r1016,r1015,6;
cvt.s64.s32 	a228,r1016;
add.s64 	a229,a176,a228;
mul.lo.s64 	a230,a229,9216;
and.b32  	r1017,r1015,-64;
sub.s32 	r1018,r1012,r1017;
shl.b32 	r1019,r1018,7;
shl.b32 	r1020,r1018,4;
and.b32  	r1021,r1020,112;
xor.b32  	r1022,r1021,r860;
add.s32 	r1023,r1022,r1019;
cvt.s64.s32 	a231,r1023;
add.s64 	a232,a230,a231;
xor.b32  	r1024,r1012,r866;
shl.b32 	r1025,r1024,1;
add.s32 	r1026,r870,r1025;
ld.shared.u16 	%rs262,[r1026];
{ cvt.f32.bf16 f1375,%rs262;}
add.s32 	r1027,r872,r1025;
ld.shared.u16 	%rs263,[r1027];
{ cvt.f32.bf16 f1376,%rs263;}
add.s32 	r1028,r874,r1025;
ld.shared.u16 	%rs264,[r1028];
{ cvt.f32.bf16 f1377,%rs264;}
add.s32 	r1029,r876,r1025;
ld.shared.u16 	%rs265,[r1029];
{ cvt.f32.bf16 f1378,%rs265;}
ld.shared.f32 	f1565,[r879+16800];
rcp.rn.f32 	f1566,f1565;
mul.f32 	f1379,f1375,f1566;
mul.f32 	f1380,f1376,f1566;
{cvt.rn.satfinite.e4m3x2.f32 %rs266,f1380,f1379;}
mul.f32 	f1381,f1377,f1566;
mul.f32 	f1382,f1378,f1566;
{cvt.rn.satfinite.e4m3x2.f32 %rs267,f1382,f1381;}
mov.b32 	r1030,{%rs266,%rs267};
add.s64 	a233,a327,a232;
st.global.u32 	[a233],r1030;
add.s32 	r1031,r153,24;
and.b32  	r1032,r1031,124;
xor.b32  	r1033,r1032,r158;
shl.b32 	r1034,r1031,7;
shl.b32 	r1035,r1031,4;
and.b32  	r1036,r1035,112;
xor.b32  	r1037,r1036,r158;
add.s32 	r1038,r1037,r1034;
cvt.s64.s32 	a234,r1038;
add.s64 	a235,a179,a234;
shl.b32 	r1039,r1033,1;
add.s32 	r1040,r838,r1039;
ld.shared.u16 	%rs268,[r1040+6144];
{ cvt.f32.bf16 f1383,%rs268;}
ld.shared.u16 	%rs269,[r1040+6146];
{ cvt.f32.bf16 f1384,%rs269;}
ld.shared.u16 	%rs270,[r1040+6148];
{ cvt.f32.bf16 f1385,%rs270;}
ld.shared.u16 	%rs271,[r1040+6150];
{ cvt.f32.bf16 f1386,%rs271;}
ld.shared.f32 	f1567,[r842+16480];
rcp.rn.f32 	f1568,f1567;
mul.f32 	f1387,f1383,f1568;
mul.f32 	f1388,f1384,f1568;
{cvt.rn.satfinite.e4m3x2.f32 %rs272,f1388,f1387;}
mul.f32 	f1389,f1385,f1568;
mul.f32 	f1390,f1386,f1568;
{cvt.rn.satfinite.e4m3x2.f32 %rs273,f1390,f1389;}
mov.b32 	r1041,{%rs272,%rs273};
add.s64 	a236,a325,a235;
st.global.u32 	[a236],r1041;
add.s32 	r1042,r852,48;
shr.s32 	r1043,r1042,31;
shr.u32 	r1044,r1043,26;
add.s32 	r1045,r1042,r1044;
shr.s32 	r1046,r1045,6;
cvt.s64.s32 	a237,r1046;
add.s64 	a238,a176,a237;
mul.lo.s64 	a239,a238,9216;
and.b32  	r1047,r1045,-64;
sub.s32 	r1048,r1042,r1047;
shl.b32 	r1049,r1048,7;
shl.b32 	r1050,r1048,4;
and.b32  	r1051,r1050,112;
xor.b32  	r1052,r1051,r860;
add.s32 	r1053,r1052,r1049;
cvt.s64.s32 	a240,r1053;
add.s64 	a241,a239,a240;
xor.b32  	r1054,r1042,r866;
shl.b32 	r1055,r1054,1;
add.s32 	r1056,r870,r1055;
ld.shared.u16 	%rs274,[r1056];
{ cvt.f32.bf16 f1391,%rs274;}
add.s32 	r1057,r872,r1055;
ld.shared.u16 	%rs275,[r1057];
{ cvt.f32.bf16 f1392,%rs275;}
add.s32 	r1058,r874,r1055;
ld.shared.u16 	%rs276,[r1058];
{ cvt.f32.bf16 f1393,%rs276;}
add.s32 	r1059,r876,r1055;
ld.shared.u16 	%rs277,[r1059];
{ cvt.f32.bf16 f1394,%rs277;}
ld.shared.f32 	f1569,[r879+16832];
rcp.rn.f32 	f1570,f1569;
mul.f32 	f1395,f1391,f1570;
mul.f32 	f1396,f1392,f1570;
{cvt.rn.satfinite.e4m3x2.f32 %rs278,f1396,f1395;}
mul.f32 	f1397,f1393,f1570;
mul.f32 	f1398,f1394,f1570;
{cvt.rn.satfinite.e4m3x2.f32 %rs279,f1398,f1397;}
mov.b32 	r1060,{%rs278,%rs279};
add.s64 	a242,a327,a241;
st.global.u32 	[a242],r1060;
add.s32 	r1061,r153,28;
and.b32  	r1062,r1061,124;
xor.b32  	r1063,r1062,r158;
shl.b32 	r1064,r1061,7;
shl.b32 	r1065,r1061,4;
and.b32  	r1066,r1065,112;
xor.b32  	r1067,r1066,r158;
add.s32 	r1068,r1067,r1064;
cvt.s64.s32 	a243,r1068;
add.s64 	a244,a179,a243;
shl.b32 	r1069,r1063,1;
add.s32 	r1070,r838,r1069;
ld.shared.u16 	%rs280,[r1070+7168];
{ cvt.f32.bf16 f1399,%rs280;}
ld.shared.u16 	%rs281,[r1070+7170];
{ cvt.f32.bf16 f1400,%rs281;}
ld.shared.u16 	%rs282,[r1070+7172];
{ cvt.f32.bf16 f1401,%rs282;}
ld.shared.u16 	%rs283,[r1070+7174];
{ cvt.f32.bf16 f1402,%rs283;}
ld.shared.f32 	f1571,[r842+16496];
rcp.rn.f32 	f1572,f1571;
mul.f32 	f1403,f1399,f1572;
mul.f32 	f1404,f1400,f1572;
{cvt.rn.satfinite.e4m3x2.f32 %rs284,f1404,f1403;}
mul.f32 	f1405,f1401,f1572;
mul.f32 	f1406,f1402,f1572;
{cvt.rn.satfinite.e4m3x2.f32 %rs285,f1406,f1405;}
mov.b32 	r1071,{%rs284,%rs285};
add.s64 	a245,a325,a244;
st.global.u32 	[a245],r1071;
add.s32 	r1072,r852,56;
shr.s32 	r1073,r1072,31;
shr.u32 	r1074,r1073,26;
add.s32 	r1075,r1072,r1074;
shr.s32 	r1076,r1075,6;
cvt.s64.s32 	a246,r1076;
add.s64 	a247,a176,a246;
mul.lo.s64 	a248,a247,9216;
and.b32  	r1077,r1075,-64;
sub.s32 	r1078,r1072,r1077;
shl.b32 	r1079,r1078,7;
shl.b32 	r1080,r1078,4;
and.b32  	r1081,r1080,112;
xor.b32  	r1082,r1081,r860;
add.s32 	r1083,r1082,r1079;
cvt.s64.s32 	a249,r1083;
add.s64 	a250,a248,a249;
xor.b32  	r1084,r1072,r866;
shl.b32 	r1085,r1084,1;
add.s32 	r1086,r870,r1085;
ld.shared.u16 	%rs286,[r1086];
{ cvt.f32.bf16 f1407,%rs286;}
add.s32 	r1087,r872,r1085;
ld.shared.u16 	%rs287,[r1087];
{ cvt.f32.bf16 f1408,%rs287;}
add.s32 	r1088,r874,r1085;
ld.shared.u16 	%rs288,[r1088];
{ cvt.f32.bf16 f1409,%rs288;}
add.s32 	r1089,r876,r1085;
ld.shared.u16 	%rs289,[r1089];
{ cvt.f32.bf16 f1410,%rs289;}
ld.shared.f32 	f1573,[r879+16864];
rcp.rn.f32 	f1574,f1573;
mul.f32 	f1411,f1407,f1574;
mul.f32 	f1412,f1408,f1574;
{cvt.rn.satfinite.e4m3x2.f32 %rs290,f1412,f1411;}
mul.f32 	f1413,f1409,f1574;
mul.f32 	f1414,f1410,f1574;
{cvt.rn.satfinite.e4m3x2.f32 %rs291,f1414,f1413;}
mov.b32 	r1090,{%rs290,%rs291};
add.s64 	a251,a327,a250;
st.global.u32 	[a251],r1090;
add.s32 	r1091,r153,32;
and.b32  	r1092,r1091,124;
xor.b32  	r1093,r1092,r158;
shl.b32 	r1094,r1091,7;
shl.b32 	r1095,r1091,4;
and.b32  	r1096,r1095,112;
xor.b32  	r1097,r1096,r158;
add.s32 	r1098,r1097,r1094;
cvt.s64.s32 	a252,r1098;
add.s64 	a253,a179,a252;
shl.b32 	r1099,r1093,1;
add.s32 	r1100,r838,r1099;
ld.shared.u16 	%rs292,[r1100+8192];
{ cvt.f32.bf16 f1415,%rs292;}
ld.shared.u16 	%rs293,[r1100+8194];
{ cvt.f32.bf16 f1416,%rs293;}
ld.shared.u16 	%rs294,[r1100+8196];
{ cvt.f32.bf16 f1417,%rs294;}
ld.shared.u16 	%rs295,[r1100+8198];
{ cvt.f32.bf16 f1418,%rs295;}
ld.shared.f32 	f1575,[r842+16512];
rcp.rn.f32 	f1576,f1575;
mul.f32 	f1419,f1415,f1576;
mul.f32 	f1420,f1416,f1576;
{cvt.rn.satfinite.e4m3x2.f32 %rs296,f1420,f1419;}
mul.f32 	f1421,f1417,f1576;
mul.f32 	f1422,f1418,f1576;
{cvt.rn.satfinite.e4m3x2.f32 %rs297,f1422,f1421;}
mov.b32 	r1101,{%rs296,%rs297};
add.s64 	a254,a325,a253;
st.global.u32 	[a254],r1101;
add.s32 	r1102,r852,64;
shr.s32 	r1103,r1102,31;
shr.u32 	r1104,r1103,26;
add.s32 	r1105,r1102,r1104;
shr.s32 	r1106,r1105,6;
cvt.s64.s32 	a255,r1106;
add.s64 	a256,a176,a255;
mul.lo.s64 	a257,a256,9216;
and.b32  	r1107,r1105,-64;
sub.s32 	r1108,r1102,r1107;
shl.b32 	r1109,r1108,7;
shl.b32 	r1110,r1108,4;
and.b32  	r1111,r1110,112;
xor.b32  	r1112,r1111,r860;
add.s32 	r1113,r1112,r1109;
cvt.s64.s32 	a258,r1113;
add.s64 	a259,a257,a258;
xor.b32  	r1114,r1102,r866;
shl.b32 	r1115,r1114,1;
add.s32 	r1116,r870,r1115;
ld.shared.u16 	%rs298,[r1116];
{ cvt.f32.bf16 f1423,%rs298;}
add.s32 	r1117,r872,r1115;
ld.shared.u16 	%rs299,[r1117];
{ cvt.f32.bf16 f1424,%rs299;}
add.s32 	r1118,r874,r1115;
ld.shared.u16 	%rs300,[r1118];
{ cvt.f32.bf16 f1425,%rs300;}
add.s32 	r1119,r876,r1115;
ld.shared.u16 	%rs301,[r1119];
{ cvt.f32.bf16 f1426,%rs301;}
ld.shared.f32 	f1577,[r879+16896];
rcp.rn.f32 	f1578,f1577;
mul.f32 	f1427,f1423,f1578;
mul.f32 	f1428,f1424,f1578;
{cvt.rn.satfinite.e4m3x2.f32 %rs302,f1428,f1427;}
mul.f32 	f1429,f1425,f1578;
mul.f32 	f1430,f1426,f1578;
{cvt.rn.satfinite.e4m3x2.f32 %rs303,f1430,f1429;}
mov.b32 	r1120,{%rs302,%rs303};
add.s64 	a260,a327,a259;
st.global.u32 	[a260],r1120;
add.s32 	r1121,r153,36;
and.b32  	r1122,r1121,124;
xor.b32  	r1123,r1122,r158;
shl.b32 	r1124,r1121,7;
shl.b32 	r1125,r1121,4;
and.b32  	r1126,r1125,112;
xor.b32  	r1127,r1126,r158;
add.s32 	r1128,r1127,r1124;
cvt.s64.s32 	a261,r1128;
add.s64 	a262,a179,a261;
shl.b32 	r1129,r1123,1;
add.s32 	r1130,r838,r1129;
ld.shared.u16 	%rs304,[r1130+9216];
{ cvt.f32.bf16 f1431,%rs304;}
ld.shared.u16 	%rs305,[r1130+9218];
{ cvt.f32.bf16 f1432,%rs305;}
ld.shared.u16 	%rs306,[r1130+9220];
{ cvt.f32.bf16 f1433,%rs306;}
ld.shared.u16 	%rs307,[r1130+9222];
{ cvt.f32.bf16 f1434,%rs307;}
ld.shared.f32 	f1579,[r842+16528];
rcp.rn.f32 	f1580,f1579;
mul.f32 	f1435,f1431,f1580;
mul.f32 	f1436,f1432,f1580;
{cvt.rn.satfinite.e4m3x2.f32 %rs308,f1436,f1435;}
mul.f32 	f1437,f1433,f1580;
mul.f32 	f1438,f1434,f1580;
{cvt.rn.satfinite.e4m3x2.f32 %rs309,f1438,f1437;}
mov.b32 	r1131,{%rs308,%rs309};
add.s64 	a263,a325,a262;
st.global.u32 	[a263],r1131;
add.s32 	r1132,r852,72;
shr.s32 	r1133,r1132,31;
shr.u32 	r1134,r1133,26;
add.s32 	r1135,r1132,r1134;
shr.s32 	r1136,r1135,6;
cvt.s64.s32 	a264,r1136;
add.s64 	a265,a176,a264;
mul.lo.s64 	a266,a265,9216;
and.b32  	r1137,r1135,-64;
sub.s32 	r1138,r1132,r1137;
shl.b32 	r1139,r1138,7;
shl.b32 	r1140,r1138,4;
and.b32  	r1141,r1140,112;
xor.b32  	r1142,r1141,r860;
add.s32 	r1143,r1142,r1139;
cvt.s64.s32 	a267,r1143;
add.s64 	a268,a266,a267;
xor.b32  	r1144,r1132,r866;
shl.b32 	r1145,r1144,1;
add.s32 	r1146,r870,r1145;
ld.shared.u16 	%rs310,[r1146];
{ cvt.f32.bf16 f1439,%rs310;}
add.s32 	r1147,r872,r1145;
ld.shared.u16 	%rs311,[r1147];
{ cvt.f32.bf16 f1440,%rs311;}
add.s32 	r1148,r874,r1145;
ld.shared.u16 	%rs312,[r1148];
{ cvt.f32.bf16 f1441,%rs312;}
add.s32 	r1149,r876,r1145;
ld.shared.u16 	%rs313,[r1149];
{ cvt.f32.bf16 f1442,%rs313;}
ld.shared.f32 	f1581,[r879+16928];
rcp.rn.f32 	f1582,f1581;
mul.f32 	f1443,f1439,f1582;
mul.f32 	f1444,f1440,f1582;
{cvt.rn.satfinite.e4m3x2.f32 %rs314,f1444,f1443;}
mul.f32 	f1445,f1441,f1582;
mul.f32 	f1446,f1442,f1582;
{cvt.rn.satfinite.e4m3x2.f32 %rs315,f1446,f1445;}
mov.b32 	r1150,{%rs314,%rs315};
add.s64 	a269,a327,a268;
st.global.u32 	[a269],r1150;
add.s32 	r1151,r153,40;
and.b32  	r1152,r1151,124;
xor.b32  	r1153,r1152,r158;
shl.b32 	r1154,r1151,7;
shl.b32 	r1155,r1151,4;
and.b32  	r1156,r1155,112;
xor.b32  	r1157,r1156,r158;
add.s32 	r1158,r1157,r1154;
cvt.s64.s32 	a270,r1158;
add.s64 	a271,a179,a270;
shl.b32 	r1159,r1153,1;
add.s32 	r1160,r838,r1159;
ld.shared.u16 	%rs316,[r1160+10240];
{ cvt.f32.bf16 f1447,%rs316;}
ld.shared.u16 	%rs317,[r1160+10242];
{ cvt.f32.bf16 f1448,%rs317;}
ld.shared.u16 	%rs318,[r1160+10244];
{ cvt.f32.bf16 f1449,%rs318;}
ld.shared.u16 	%rs319,[r1160+10246];
{ cvt.f32.bf16 f1450,%rs319;}
ld.shared.f32 	f1583,[r842+16544];
rcp.rn.f32 	f1584,f1583;
mul.f32 	f1451,f1447,f1584;
mul.f32 	f1452,f1448,f1584;
{cvt.rn.satfinite.e4m3x2.f32 %rs320,f1452,f1451;}
mul.f32 	f1453,f1449,f1584;
mul.f32 	f1454,f1450,f1584;
{cvt.rn.satfinite.e4m3x2.f32 %rs321,f1454,f1453;}
mov.b32 	r1161,{%rs320,%rs321};
add.s64 	a272,a325,a271;
st.global.u32 	[a272],r1161;
add.s32 	r1162,r852,80;
shr.s32 	r1163,r1162,31;
shr.u32 	r1164,r1163,26;
add.s32 	r1165,r1162,r1164;
shr.s32 	r1166,r1165,6;
cvt.s64.s32 	a273,r1166;
add.s64 	a274,a176,a273;
mul.lo.s64 	a275,a274,9216;
and.b32  	r1167,r1165,-64;
sub.s32 	r1168,r1162,r1167;
shl.b32 	r1169,r1168,7;
shl.b32 	r1170,r1168,4;
and.b32  	r1171,r1170,112;
xor.b32  	r1172,r1171,r860;
add.s32 	r1173,r1172,r1169;
cvt.s64.s32 	a276,r1173;
add.s64 	a277,a275,a276;
xor.b32  	r1174,r1162,r866;
shl.b32 	r1175,r1174,1;
add.s32 	r1176,r870,r1175;
ld.shared.u16 	%rs322,[r1176];
{ cvt.f32.bf16 f1455,%rs322;}
add.s32 	r1177,r872,r1175;
ld.shared.u16 	%rs323,[r1177];
{ cvt.f32.bf16 f1456,%rs323;}
add.s32 	r1178,r874,r1175;
ld.shared.u16 	%rs324,[r1178];
{ cvt.f32.bf16 f1457,%rs324;}
add.s32 	r1179,r876,r1175;
ld.shared.u16 	%rs325,[r1179];
{ cvt.f32.bf16 f1458,%rs325;}
ld.shared.f32 	f1585,[r879+16960];
rcp.rn.f32 	f1586,f1585;
mul.f32 	f1459,f1455,f1586;
mul.f32 	f1460,f1456,f1586;
{cvt.rn.satfinite.e4m3x2.f32 %rs326,f1460,f1459;}
mul.f32 	f1461,f1457,f1586;
mul.f32 	f1462,f1458,f1586;
{cvt.rn.satfinite.e4m3x2.f32 %rs327,f1462,f1461;}
mov.b32 	r1180,{%rs326,%rs327};
add.s64 	a278,a327,a277;
st.global.u32 	[a278],r1180;
add.s32 	r1181,r153,44;
and.b32  	r1182,r1181,124;
xor.b32  	r1183,r1182,r158;
shl.b32 	r1184,r1181,7;
shl.b32 	r1185,r1181,4;
and.b32  	r1186,r1185,112;
xor.b32  	r1187,r1186,r158;
add.s32 	r1188,r1187,r1184;
cvt.s64.s32 	a279,r1188;
add.s64 	a280,a179,a279;
shl.b32 	r1189,r1183,1;
add.s32 	r1190,r838,r1189;
ld.shared.u16 	%rs328,[r1190+11264];
{ cvt.f32.bf16 f1463,%rs328;}
ld.shared.u16 	%rs329,[r1190+11266];
{ cvt.f32.bf16 f1464,%rs329;}
ld.shared.u16 	%rs330,[r1190+11268];
{ cvt.f32.bf16 f1465,%rs330;}
ld.shared.u16 	%rs331,[r1190+11270];
{ cvt.f32.bf16 f1466,%rs331;}
ld.shared.f32 	f1587,[r842+16560];
rcp.rn.f32 	f1588,f1587;
mul.f32 	f1467,f1463,f1588;
mul.f32 	f1468,f1464,f1588;
{cvt.rn.satfinite.e4m3x2.f32 %rs332,f1468,f1467;}
mul.f32 	f1469,f1465,f1588;
mul.f32 	f1470,f1466,f1588;
{cvt.rn.satfinite.e4m3x2.f32 %rs333,f1470,f1469;}
mov.b32 	r1191,{%rs332,%rs333};
add.s64 	a281,a325,a280;
st.global.u32 	[a281],r1191;
add.s32 	r1192,r852,88;
shr.s32 	r1193,r1192,31;
shr.u32 	r1194,r1193,26;
add.s32 	r1195,r1192,r1194;
shr.s32 	r1196,r1195,6;
cvt.s64.s32 	a282,r1196;
add.s64 	a283,a176,a282;
mul.lo.s64 	a284,a283,9216;
and.b32  	r1197,r1195,-64;
sub.s32 	r1198,r1192,r1197;
shl.b32 	r1199,r1198,7;
shl.b32 	r1200,r1198,4;
and.b32  	r1201,r1200,112;
xor.b32  	r1202,r1201,r860;
add.s32 	r1203,r1202,r1199;
cvt.s64.s32 	a285,r1203;
add.s64 	a286,a284,a285;
xor.b32  	r1204,r1192,r866;
shl.b32 	r1205,r1204,1;
add.s32 	r1206,r870,r1205;
ld.shared.u16 	%rs334,[r1206];
{ cvt.f32.bf16 f1471,%rs334;}
add.s32 	r1207,r872,r1205;
ld.shared.u16 	%rs335,[r1207];
{ cvt.f32.bf16 f1472,%rs335;}
add.s32 	r1208,r874,r1205;
ld.shared.u16 	%rs336,[r1208];
{ cvt.f32.bf16 f1473,%rs336;}
add.s32 	r1209,r876,r1205;
ld.shared.u16 	%rs337,[r1209];
{ cvt.f32.bf16 f1474,%rs337;}
ld.shared.f32 	f1589,[r879+16992];
rcp.rn.f32 	f1590,f1589;
mul.f32 	f1475,f1471,f1590;
mul.f32 	f1476,f1472,f1590;
{cvt.rn.satfinite.e4m3x2.f32 %rs338,f1476,f1475;}
mul.f32 	f1477,f1473,f1590;
mul.f32 	f1478,f1474,f1590;
{cvt.rn.satfinite.e4m3x2.f32 %rs339,f1478,f1477;}
mov.b32 	r1210,{%rs338,%rs339};
add.s64 	a287,a327,a286;
st.global.u32 	[a287],r1210;
add.s32 	r1211,r153,48;
and.b32  	r1212,r1211,124;
xor.b32  	r1213,r1212,r158;
shl.b32 	r1214,r1211,7;
shl.b32 	r1215,r1211,4;
and.b32  	r1216,r1215,112;
xor.b32  	r1217,r1216,r158;
add.s32 	r1218,r1217,r1214;
cvt.s64.s32 	a288,r1218;
add.s64 	a289,a179,a288;
shl.b32 	r1219,r1213,1;
add.s32 	r1220,r838,r1219;
ld.shared.u16 	%rs340,[r1220+12288];
{ cvt.f32.bf16 f1479,%rs340;}
ld.shared.u16 	%rs341,[r1220+12290];
{ cvt.f32.bf16 f1480,%rs341;}
ld.shared.u16 	%rs342,[r1220+12292];
{ cvt.f32.bf16 f1481,%rs342;}
ld.shared.u16 	%rs343,[r1220+12294];
{ cvt.f32.bf16 f1482,%rs343;}
ld.shared.f32 	f1591,[r842+16576];
rcp.rn.f32 	f1592,f1591;
mul.f32 	f1483,f1479,f1592;
mul.f32 	f1484,f1480,f1592;
{cvt.rn.satfinite.e4m3x2.f32 %rs344,f1484,f1483;}
mul.f32 	f1485,f1481,f1592;
mul.f32 	f1486,f1482,f1592;
{cvt.rn.satfinite.e4m3x2.f32 %rs345,f1486,f1485;}
mov.b32 	r1221,{%rs344,%rs345};
add.s64 	a290,a325,a289;
st.global.u32 	[a290],r1221;
add.s32 	r1222,r852,96;
shr.s32 	r1223,r1222,31;
shr.u32 	r1224,r1223,26;
add.s32 	r1225,r1222,r1224;
shr.s32 	r1226,r1225,6;
cvt.s64.s32 	a291,r1226;
add.s64 	a292,a176,a291;
mul.lo.s64 	a293,a292,9216;
and.b32  	r1227,r1225,-64;
sub.s32 	r1228,r1222,r1227;
shl.b32 	r1229,r1228,7;
shl.b32 	r1230,r1228,4;
and.b32  	r1231,r1230,112;
xor.b32  	r1232,r1231,r860;
add.s32 	r1233,r1232,r1229;
cvt.s64.s32 	a294,r1233;
add.s64 	a295,a293,a294;
xor.b32  	r1234,r1222,r866;
shl.b32 	r1235,r1234,1;
add.s32 	r1236,r870,r1235;
ld.shared.u16 	%rs346,[r1236];
{ cvt.f32.bf16 f1487,%rs346;}
add.s32 	r1237,r872,r1235;
ld.shared.u16 	%rs347,[r1237];
{ cvt.f32.bf16 f1488,%rs347;}
add.s32 	r1238,r874,r1235;
ld.shared.u16 	%rs348,[r1238];
{ cvt.f32.bf16 f1489,%rs348;}
add.s32 	r1239,r876,r1235;
ld.shared.u16 	%rs349,[r1239];
{ cvt.f32.bf16 f1490,%rs349;}
ld.shared.f32 	f1593,[r879+17024];
rcp.rn.f32 	f1594,f1593;
mul.f32 	f1491,f1487,f1594;
mul.f32 	f1492,f1488,f1594;
{cvt.rn.satfinite.e4m3x2.f32 %rs350,f1492,f1491;}
mul.f32 	f1493,f1489,f1594;
mul.f32 	f1494,f1490,f1594;
{cvt.rn.satfinite.e4m3x2.f32 %rs351,f1494,f1493;}
mov.b32 	r1240,{%rs350,%rs351};
add.s64 	a296,a327,a295;
st.global.u32 	[a296],r1240;
add.s32 	r1241,r153,52;
and.b32  	r1242,r1241,124;
xor.b32  	r1243,r1242,r158;
shl.b32 	r1244,r1241,7;
shl.b32 	r1245,r1241,4;
and.b32  	r1246,r1245,112;
xor.b32  	r1247,r1246,r158;
add.s32 	r1248,r1247,r1244;
cvt.s64.s32 	a297,r1248;
add.s64 	a298,a179,a297;
shl.b32 	r1249,r1243,1;
add.s32 	r1250,r838,r1249;
ld.shared.u16 	%rs352,[r1250+13312];
{ cvt.f32.bf16 f1495,%rs352;}
ld.shared.u16 	%rs353,[r1250+13314];
{ cvt.f32.bf16 f1496,%rs353;}
ld.shared.u16 	%rs354,[r1250+13316];
{ cvt.f32.bf16 f1497,%rs354;}
ld.shared.u16 	%rs355,[r1250+13318];
{ cvt.f32.bf16 f1498,%rs355;}
ld.shared.f32 	f1595,[r842+16592];
rcp.rn.f32 	f1596,f1595;
mul.f32 	f1499,f1495,f1596;
mul.f32 	f1500,f1496,f1596;
{cvt.rn.satfinite.e4m3x2.f32 %rs356,f1500,f1499;}
mul.f32 	f1501,f1497,f1596;
mul.f32 	f1502,f1498,f1596;
{cvt.rn.satfinite.e4m3x2.f32 %rs357,f1502,f1501;}
mov.b32 	r1251,{%rs356,%rs357};
add.s64 	a299,a325,a298;
st.global.u32 	[a299],r1251;
add.s32 	r1252,r852,104;
shr.s32 	r1253,r1252,31;
shr.u32 	r1254,r1253,26;
add.s32 	r1255,r1252,r1254;
shr.s32 	r1256,r1255,6;
cvt.s64.s32 	a300,r1256;
add.s64 	a301,a176,a300;
mul.lo.s64 	a302,a301,9216;
and.b32  	r1257,r1255,-64;
sub.s32 	r1258,r1252,r1257;
shl.b32 	r1259,r1258,7;
shl.b32 	r1260,r1258,4;
and.b32  	r1261,r1260,112;
xor.b32  	r1262,r1261,r860;
add.s32 	r1263,r1262,r1259;
cvt.s64.s32 	a303,r1263;
add.s64 	a304,a302,a303;
xor.b32  	r1264,r1252,r866;
shl.b32 	r1265,r1264,1;
add.s32 	r1266,r870,r1265;
ld.shared.u16 	%rs358,[r1266];
{ cvt.f32.bf16 f1503,%rs358;}
add.s32 	r1267,r872,r1265;
ld.shared.u16 	%rs359,[r1267];
{ cvt.f32.bf16 f1504,%rs359;}
add.s32 	r1268,r874,r1265;
ld.shared.u16 	%rs360,[r1268];
{ cvt.f32.bf16 f1505,%rs360;}
add.s32 	r1269,r876,r1265;
ld.shared.u16 	%rs361,[r1269];
{ cvt.f32.bf16 f1506,%rs361;}
ld.shared.f32 	f1597,[r879+17056];
rcp.rn.f32 	f1598,f1597;
mul.f32 	f1507,f1503,f1598;
mul.f32 	f1508,f1504,f1598;
{cvt.rn.satfinite.e4m3x2.f32 %rs362,f1508,f1507;}
mul.f32 	f1509,f1505,f1598;
mul.f32 	f1510,f1506,f1598;
{cvt.rn.satfinite.e4m3x2.f32 %rs363,f1510,f1509;}
mov.b32 	r1270,{%rs362,%rs363};
add.s64 	a305,a327,a304;
st.global.u32 	[a305],r1270;
add.s32 	r1271,r153,56;
and.b32  	r1272,r1271,124;
xor.b32  	r1273,r1272,r158;
shl.b32 	r1274,r1271,7;
shl.b32 	r1275,r1271,4;
and.b32  	r1276,r1275,112;
xor.b32  	r1277,r1276,r158;
add.s32 	r1278,r1277,r1274;
cvt.s64.s32 	a306,r1278;
add.s64 	a307,a179,a306;
shl.b32 	r1279,r1273,1;
add.s32 	r1280,r838,r1279;
ld.shared.u16 	%rs364,[r1280+14336];
{ cvt.f32.bf16 f1511,%rs364;}
ld.shared.u16 	%rs365,[r1280+14338];
{ cvt.f32.bf16 f1512,%rs365;}
ld.shared.u16 	%rs366,[r1280+14340];
{ cvt.f32.bf16 f1513,%rs366;}
ld.shared.u16 	%rs367,[r1280+14342];
{ cvt.f32.bf16 f1514,%rs367;}
ld.shared.f32 	f1599,[r842+16608];
rcp.rn.f32 	f1600,f1599;
mul.f32 	f1515,f1511,f1600;
mul.f32 	f1516,f1512,f1600;
{cvt.rn.satfinite.e4m3x2.f32 %rs368,f1516,f1515;}
mul.f32 	f1517,f1513,f1600;
mul.f32 	f1518,f1514,f1600;
{cvt.rn.satfinite.e4m3x2.f32 %rs369,f1518,f1517;}
mov.b32 	r1281,{%rs368,%rs369};
add.s64 	a308,a325,a307;
st.global.u32 	[a308],r1281;
add.s32 	r1282,r852,112;
shr.s32 	r1283,r1282,31;
shr.u32 	r1284,r1283,26;
add.s32 	r1285,r1282,r1284;
shr.s32 	r1286,r1285,6;
cvt.s64.s32 	a309,r1286;
add.s64 	a310,a176,a309;
mul.lo.s64 	a311,a310,9216;
and.b32  	r1287,r1285,-64;
sub.s32 	r1288,r1282,r1287;
shl.b32 	r1289,r1288,7;
shl.b32 	r1290,r1288,4;
and.b32  	r1291,r1290,112;
xor.b32  	r1292,r1291,r860;
add.s32 	r1293,r1292,r1289;
cvt.s64.s32 	a312,r1293;
add.s64 	a313,a311,a312;
xor.b32  	r1294,r1282,r866;
shl.b32 	r1295,r1294,1;
add.s32 	r1296,r870,r1295;
ld.shared.u16 	%rs370,[r1296];
{ cvt.f32.bf16 f1519,%rs370;}
add.s32 	r1297,r872,r1295;
ld.shared.u16 	%rs371,[r1297];
{ cvt.f32.bf16 f1520,%rs371;}
add.s32 	r1298,r874,r1295;
ld.shared.u16 	%rs372,[r1298];
{ cvt.f32.bf16 f1521,%rs372;}
add.s32 	r1299,r876,r1295;
ld.shared.u16 	%rs373,[r1299];
{ cvt.f32.bf16 f1522,%rs373;}
ld.shared.f32 	f1601,[r879+17088];
rcp.rn.f32 	f1602,f1601;
mul.f32 	f1523,f1519,f1602;
mul.f32 	f1524,f1520,f1602;
{cvt.rn.satfinite.e4m3x2.f32 %rs374,f1524,f1523;}
mul.f32 	f1525,f1521,f1602;
mul.f32 	f1526,f1522,f1602;
{cvt.rn.satfinite.e4m3x2.f32 %rs375,f1526,f1525;}
mov.b32 	r1300,{%rs374,%rs375};
add.s64 	a314,a327,a313;
st.global.u32 	[a314],r1300;
add.s32 	r1301,r153,60;
and.b32  	r1302,r1301,124;
xor.b32  	r1303,r1302,r158;
shl.b32 	r1304,r1301,7;
shl.b32 	r1305,r1301,4;
and.b32  	r1306,r1305,112;
xor.b32  	r1307,r1306,r158;
add.s32 	r1308,r1307,r1304;
cvt.s64.s32 	a315,r1308;
add.s64 	a316,a179,a315;
shl.b32 	r1309,r1303,1;
add.s32 	r1310,r838,r1309;
ld.shared.u16 	%rs376,[r1310+15360];
{ cvt.f32.bf16 f1527,%rs376;}
ld.shared.u16 	%rs377,[r1310+15362];
{ cvt.f32.bf16 f1528,%rs377;}
ld.shared.u16 	%rs378,[r1310+15364];
{ cvt.f32.bf16 f1529,%rs378;}
ld.shared.u16 	%rs379,[r1310+15366];
{ cvt.f32.bf16 f1530,%rs379;}
ld.shared.f32 	f1603,[r842+16624];
rcp.rn.f32 	f1604,f1603;
mul.f32 	f1531,f1527,f1604;
mul.f32 	f1532,f1528,f1604;
{cvt.rn.satfinite.e4m3x2.f32 %rs380,f1532,f1531;}
mul.f32 	f1533,f1529,f1604;
mul.f32 	f1534,f1530,f1604;
{cvt.rn.satfinite.e4m3x2.f32 %rs381,f1534,f1533;}
mov.b32 	r1311,{%rs380,%rs381};
add.s64 	a317,a325,a316;
st.global.u32 	[a317],r1311;
add.s32 	r1312,r852,120;
shr.s32 	r1313,r1312,31;
shr.u32 	r1314,r1313,26;
add.s32 	r1315,r1312,r1314;
shr.s32 	r1316,r1315,6;
cvt.s64.s32 	a318,r1316;
add.s64 	a319,a176,a318;
mul.lo.s64 	a320,a319,9216;
and.b32  	r1317,r1315,-64;
sub.s32 	r1318,r1312,r1317;
shl.b32 	r1319,r1318,7;
shl.b32 	r1320,r1318,4;
and.b32  	r1321,r1320,112;
xor.b32  	r1322,r1321,r860;
add.s32 	r1323,r1322,r1319;
cvt.s64.s32 	a321,r1323;
add.s64 	a322,a320,a321;
xor.b32  	r1324,r1312,r866;
shl.b32 	r1325,r1324,1;
add.s32 	r1326,r870,r1325;
ld.shared.u16 	%rs382,[r1326];
{ cvt.f32.bf16 f1535,%rs382;}
add.s32 	r1327,r872,r1325;
ld.shared.u16 	%rs383,[r1327];
{ cvt.f32.bf16 f1536,%rs383;}
add.s32 	r1328,r874,r1325;
ld.shared.u16 	%rs384,[r1328];
{ cvt.f32.bf16 f1537,%rs384;}
add.s32 	r1329,r876,r1325;
ld.shared.u16 	%rs385,[r1329];
{ cvt.f32.bf16 f1538,%rs385;}
ld.shared.f32 	f1605,[r879+17120];
rcp.rn.f32 	f1606,f1605;
mul.f32 	f1539,f1535,f1606;
mul.f32 	f1540,f1536,f1606;
{cvt.rn.satfinite.e4m3x2.f32 %rs386,f1540,f1539;}
mul.f32 	f1541,f1537,f1606;
mul.f32 	f1542,f1538,f1606;
{cvt.rn.satfinite.e4m3x2.f32 %rs387,f1542,f1541;}
mov.b32 	r1330,{%rs386,%rs387};
add.s64 	a323,a327,a322;
st.global.u32 	[a323],r1330;
$L__BB2_58:
ret;
}
)HOPPER";
struct Native {
    cudaLibrary_t lib{};cudaKernel_t functions[5]{};
    cudaError_t status;
    Native(){
        status=cudaLibraryLoadData(&lib,nativePtx,nullptr,nullptr,0,nullptr,nullptr,0);
        if(status!=cudaSuccess)return;
        const char* names[]={"_Z6hopperIL9Direction0ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_","_Z6hopperIL9Direction1ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_","_Z6hopperIL9Direction2ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_","_Z6hopperIL9Direction3ELi1ELi3EEv6PackedS1_P13__nv_bfloat16PfPKfPK5RoutePKiiiiiPKS2_S6_S4_","_Z11hopper_dpre6PackedS_PK13__nv_bfloat16S_S_PK5RoutePKiiii"};
        for(int i=0;i<5;i++){
            status=cudaLibraryGetKernel(functions+i,lib,names[i]);
            if(status!=cudaSuccess)return;
        }
    }
};
static Native& h20(){static Native native;return native;}
template<int Index,int Smem,int Threads,class... Params>
static void launch(dim3 grid,Params... params){
    Native& mod=h20();
    static const auto attr=[](){
        Native& lib=h20();if(lib.status!=cudaSuccess)return lib.status;
        int gpu=0;cudaGetDevice(&gpu);
        return cudaKernelSetAttributeForDevice(lib.functions[Index],cudaFuncAttributeMaxDynamicSharedMemorySize,Smem,gpu);
    }();
    if(attr==cudaSuccess){
        void* args[]={static_cast<void*>(&params)...};
        cudaLaunchKernel(reinterpret_cast<const void*>(mod.functions[Index]),grid,dim3(Threads),args,Smem,nullptr);
    }
}
template<Direction D>
static void run_hopper(dim3 grid,Packed a,Packed b,bf* out,float* grad,const float* prev,const Route* route,const int* owner,int e,int n,int k,int m,const bf* dy=nullptr,const float* probs=nullptr,float* partial=nullptr){
    grid.x*=2;grid.y*=2;
    launch<D,(D==Wgrad?PST_G:PST_F)*18432,128>(grid,a,b,out,grad,prev,route,owner,e,n,k,m,dy,probs,partial);
}
static void run_dpre(dim3 grid,Packed a,Packed b,const bf* pre,Packed pq,Packed pt,const Route* route,const int* owner,int e,int n,int k){
    grid.x*=2;grid.y*=2;
    launch<4,DSTAGES*18432,128>(grid,a,b,pre,pq,pt,route,owner,e,n,k);
}
__global__ void finish_route(const float* partial,const int* indice,float* dp,bf* y,bf* dx,int rows,int h){
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=rows)return;
    float s=0.f;
    if(indice[row]>=0){
        for(int i=lane;i<h/64;i+=32)s+=partial[(size_t)row*(h/64)+i];
        for(int d=16;d;d/=2)s+=__shfl_down_sync(~0u,s,d);
    }else{
        for(int i=lane;i<h/2;i+=32){
            ((__nv_bfloat162*)y)[(size_t)row*h/2+i]=__float2bfloat162_rn(0.f);
            ((__nv_bfloat162*)dx)[(size_t)row*h/2+i]=__float2bfloat162_rn(0.f);
        }
    }
    if(!lane)dp[row]=s;
}
struct Arena{
    u8* start;size_t used;
    template<class T>T* get(size_t n){size_t pos=used;used+=(n*sizeof(T)+255)&~size_t(255);return start?(T*)(start+pos):nullptr;}
    Packed matrix(size_t tiles){return {get<u8>(tiles*18432),nullptr};}
};
static void run(const bf* x,const int* indice,const float* probs,const int* counts,
    const bf* w1,const bf* w2,const bf* dy,const float* prev1,const float* prev2,
    bf* y,bf* dx,float* dprob,float* dw1,float* dw2,int r,int h,int f,int e,int k){
    if(!r){cudaMemcpyAsync(dw1,prev1,(size_t)e*2*f*h*4,cudaMemcpyDeviceToDevice);cudaMemcpyAsync(dw2,prev2,(size_t)e*h*f*4,cudaMemcpyDeviceToDevice);return;}
    int rt=(r+127)/128+e-1,ht=h/128,ft=f/128;
    static u8* storage=nullptr;static size_t capacity=0;
    for(int pass=0;pass<2;pass++){
        Arena ar{pass?storage:nullptr,0};Route* route=ar.get<Route>(e+1);int* owner=ar.get<int>(rt*4);
        Packed weight=ar.matrix((size_t)e*ft*ht*2),wt=ar.matrix((size_t)e*ft*ht*2);
        Packed wt1=ar.matrix((size_t)e*ft*ht*2);
        Packed ax=ar.matrix(rt*ht),xt=ar.matrix(rt*ht);
        Packed act=ar.matrix(rt*ft),at=ar.matrix(rt*ft);
        Packed dzq=ar.matrix(rt*ht),dzt=ar.matrix(rt*ht);
        Packed pq=ar.matrix(rt*ft*2),pt=ar.matrix(rt*ft*2);
        bf* pre=ar.get<bf>((size_t)r*2*f);float* partial=ar.get<float>((size_t)r*(h/64));
        bf* savedAct=ar.get<bf>((size_t)r*f);
        if(!pass){if(ar.used>capacity){if(storage)cudaFree(storage);cudaMalloc(&storage,ar.used);capacity=ar.used;}continue;}
        routes<<<1,128>>>(counts,route,owner,e,rt);
        pack<false,true,true><<<dim3(ht,rt),PTHREADS>>>(x,ax,xt,route,owner,e,r,h);
        weight_pack<<<dim3(ht,e*2*ft),WTHREADS>>>(w1,weight,wt1,h);
        run_hopper<Fwd>(dim3(2*ft,rt),ax,weight,pre,nullptr,nullptr,route,owner,e,2*f,h,0,nullptr,nullptr,(float*)savedAct);

        pack<false,true,true><<<dim3(ft,rt),PTHREADS>>>(savedAct,act,at,route,owner,e,r,f);
        weight_pack<<<dim3(ft,e*ht),WTHREADS>>>(w2,weight,wt,f);
        run_hopper<FwdY>(dim3(ht,rt),act,weight,y,nullptr,nullptr,route,owner,e,h,f,0,dy,probs,partial);

        pack<false,true,true,3><<<dim3(ht,rt),PTHREADS>>>(dy,dzq,dzt,route,owner,e,r,h,nullptr,probs);
        run_dpre(dim3(ft,rt),dzq,wt,pre,pq,pt,route,owner,e,f,h);
        run_hopper<Wgrad>(dim3(ft,e*ht),dzt,at,nullptr,dw2,prev2,route,owner,e,f,0,h);



        run_hopper<Dgrad>(dim3(ht,rt),pq,wt1,dx,nullptr,nullptr,route,owner,e,h,2*f,0);
        run_hopper<Wgrad>(dim3(ht,e*2*ft),pt,xt,nullptr,dw1,prev1,route,owner,e,h,0,2*f);
        finish_route<<<(r+7)/8,256>>>(partial,indice,dprob,y,dx,r,h);
    }
}

}
#undef FWGRID
#undef GROUPS
#undef VECTOR_F
#undef PIPE_F
#undef PST_F
#undef PIPE_G
#undef PREFETCH
#undef PST_G
#undef WTHREADS
#undef PTHREADS
#undef SPAD
#undef DSTAGES
#undef STAGES
#undef LASTSTYLE
#undef WGGRID
#undef DVCOL
#undef VECTOR_Y
#undef STREAM
#undef VECTOR_D
// CUDA implementation of the complete routed FP8 training step.
#define PREFETCH 1
#define STREAM 1
#define DSTAGES 2
#define WTHREADS 256
#define GROUPS 1
#define STAGES 2
#define PTHREADS 512
#define SPAD 0
#define FWGRID 1
#define WGGRID 4
#define VECTOR_Y 1
#define VECTOR_F 1
#define VECTOR_D 1
#define DVCOL 1
#define PIPE_G 1
#define PIPE_F 1
#define PST_G 3
#define PST_F 3
#define LASTSTYLE 2
#define KEEP_INPUT 1
#define PRE_INV 1
#define BCOL 1
#define BGRADMASK 1
#define TRED 0
#define TSTG 3
#define LAG 0
#define MIX_GRAIN 16
#define MIX_CTAS 4
#define DZ_GRAIN 16
#define DZ_CTAS 4
#define KD_KEEP 1
#define EARLY_RES 4
#define FC_RES 4
#define EARLY_X 1
#define PANEL_TILES 4
#define PANEL_ACT 1
#define PANEL_RES 4
#define FETCH_DA 1
#define FETCH_DY 1
struct True {static constexpr bool value=true;}; struct False {static constexpr bool value=false;};



using bf = __nv_bfloat16;
using u8 = unsigned char;
using u32 = unsigned;
using u64 = unsigned long long;
constexpr int Tile = 128;
struct Route { int first, count, tile; };
__global__ void routes(const int* counts,Route* route,int* table,int experts,int capacity){
    if(!threadIdx.x){
        int first=0,tile=0;
        for(int e=0;e<experts;e++){
            int n=counts[e];route[e]={first,n,tile};first+=n;tile+=(n+127)/128;
        }
        route[experts]={first,0,tile};
    }
    __syncthreads();
    for(int rb=threadIdx.x;rb<capacity;rb+=blockDim.x){
        int4 row=make_int4(0,0,0,0);
        if(rb<route[experts].tile){
            int left=0,right=experts;
            while(right-left>1){int mid=(left+right)/2;if(route[mid].tile<=rb)left=mid;else right=mid;}
            Route g=route[left];int pos=(rb-g.tile)*128;
            row=make_int4(g.first+pos,min(128,g.count-pos),left,g.tile);
        }
        ((int4*)table)[rb]=row;
    }
}
struct Packed { u8* data; float* scale; };
__device__ __forceinline__ int sw(int r,int c){return r*128+(c^((r&7)*16));}
__device__ __forceinline__ float warpmax(float x){
    #pragma unroll
    for(int i=16;i;i/=2)x=fmaxf(x,__shfl_xor_sync(~0u,x,i));
    return x;
}
__device__ __forceinline__ float short_recip(float x){float v;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(v):"f"(x));return v;}
__device__ __forceinline__ u32 cvt4(float a,float b,float c,float d,float scale){
    __nv_fp8x2_storage_t lo=__nv_cvt_float2_to_fp8x2(make_float2(a*scale,b*scale),__NV_SATFINITE,__NV_E4M3);
    __nv_fp8x2_storage_t hi=__nv_cvt_float2_to_fp8x2(make_float2(c*scale,d*scale),__NV_SATFINITE,__NV_E4M3);
    return (u32)lo|((u32)hi<<16);
}
// Both orientations retain the expert-local 128 boundaries. A block holds one 128x128 tile.
__device__ inline float fast_tanh(float x){
    float result;asm("tanh.approx.f32 %0,%1;":"=f"(result):"f"(x));return result;
}
__device__ __forceinline__ size_t act_address(int rb,int local,int column,int cols){
    size_t tile=(size_t)rb*(cols/128)+column/128;
    int c=column%128;
    return tile*16384+local*128+(c^(((local>>2)&31)*4));
}
template<bool Weight,bool Forward,bool Transpose,int Op=0>
__global__ void pack(const bf* src,Packed forward,Packed trans,const Route* route,const int* owner,
                     int experts,int rows,int cols,const bf* aux=nullptr,const float* probs=nullptr){
    __shared__ __align__(128) bf values[128][128+SPAD];
    __shared__ float srow[128],scol[128];
    int rb=blockIdx.y, cb=blockIdx.x, tid=threadIdx.x;
    int base,valid;
    if constexpr(Weight){base=rb*128;valid=min(128,rows-base);}
    else {
        int4 row=((const int4*)owner)[rb];if(!row.y)return;
        base=row.x;valid=row.y;
    }
    int lane=tid%32,warp=tid/32;
    if constexpr(Op==4){
        __shared__ __align__(8) u64 ready;
        unsigned bar=(unsigned)__cvta_generic_to_shared(&ready);
        if(!tid){
            unsigned ptr=(unsigned)__cvta_generic_to_shared(values);
            int bytes=valid*256;
            const bf* tile=src+((size_t)rb*(cols/128)+cb)*16384;
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.proxy.async.shared::cta; mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"r"(bytes):"memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(ptr),"l"(tile),"r"(bytes),"r"(bar):"memory");
        }
        __syncthreads();
        unsigned ok;
        do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(bar):"memory");}while(!ok);
    }
    constexpr int iterations=128/(PTHREADS/32);
    uint2 saved[KEEP_INPUT?iterations:1];
    uint2 cm=make_uint2(0,0);
    __shared__ uint2 cp[PTHREADS/32][32];
    __shared__ float2 inv[128];
    #pragma unroll
    for(int it=0;it<128/(PTHREADS/32);it++){
        int rr=it*(PTHREADS/32)+warp, cc=lane*4;
        uint2 v=make_uint2(0,0);
        if(rr<valid){
            size_t idx=(size_t)(base+rr)*cols+cb*128+cc;
            if constexpr(Op==1){
                uint4 pre=*(const uint4*)(src+2*idx);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<4;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=short_recip(1.f+__expf(-g));
                    ((bf*)&v)[u]=bf((10.f*tg*sig)*(10.f*tu));
                }
            }else if constexpr(Op==2){
                uint2 pre=*(const uint2*)(src+idx);
                auto da=*(const __nv_bfloat162*)(aux+idx/2);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<2;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]),d=u?float(da.y):float(da.x);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=short_recip(1.f+__expf(-g)),ga=10.f*tg*sig;
                    ((bf*)&v)[2*u]=bf(d*(10.f*tu)*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                    ((bf*)&v)[2*u+1]=bf(d*ga*(1.f-tu*tu));
                }
            }else if constexpr(Op==3){
                v=*(const uint2*)(src+idx);float p=probs[base+rr];
                #pragma unroll
                for(int u=0;u<4;u++)((bf*)&v)[u]=bf(p*float(((bf*)&v)[u]));
            }else if constexpr(Op==4)v=*(const uint2*)&values[rr][cc^(((rr>>2)&31)*4)];else v=*(const uint2*)(src+idx);
        }
        if constexpr(KEEP_INPUT)saved[it]=v;
        cm.x=__vmaxu2(cm.x,v.x&0x7fff7fff);
        cm.y=__vmaxu2(cm.y,v.y&0x7fff7fff);
        if(Op!=4 || rr>=valid)*(uint2*)&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)]=v;
        if constexpr(Forward || Weight){
            u32 mx=__vmaxu2(v.x&0x7fff7fff,v.y&0x7fff7fff);
            mx=__reduce_max_sync(~0u,max(mx>>16,mx&65535));
            if(!lane)srow[rr]=float(__ushort_as_bfloat16((unsigned short)mx));
        }
    }
    float colScale=0;
    cp[warp][lane]=cm;
    __syncthreads();
    if(tid<128){
        int index=tid/4, shift=16*(tid&1);
        u32 mx=0;
        #pragma unroll
        for(int w=0;w<PTHREADS/32;w++){
            uint2 pair=cp[w][index];
            mx=max(mx,((tid&2?pair.y:pair.x)>>shift)&65535u);
        }
        colScale=fmaxf(1.e-4f,float(__ushort_as_bfloat16((unsigned short)mx)))*(1.f/448.f);
        if constexpr(Weight||!PRE_INV)scol[tid]=colScale;
    }
    if constexpr(Weight)__syncthreads();
    size_t id=(size_t)rb*(cols/128)+cb;
    if(tid<128){
        if constexpr(Forward){
            float scale=Weight?scol[0]:fmaxf(1e-4f,srow[tid])*(1.f/448.f);
            ((float*)(forward.data+(id*2+tid/64)*9216+8192))[tid%64]=scale;if constexpr(!PRE_INV)srow[tid]=scale;inv[tid]=make_float2(1.f/scale,1.f/colScale);
        }
        if constexpr(Transpose)((float*)(trans.data+(id*2+tid/64)*9216+8192))[tid%64]=Weight?scol[0]:colScale;
    }
    __syncthreads();
    #pragma unroll
    for(int it=0;it<128/(PTHREADS/32);it++){
        int rr=it*(PTHREADS/32)+warp, cc=lane*4;
        if constexpr(Forward){
            float scale=PRE_INV?inv[rr].x:1.f/srow[rr]; bf* a=KEEP_INPUT?(bf*)&saved[it]:&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)];
            *(u32*)(forward.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(a[0]),float(a[1]),float(a[2]),float(a[3]),scale);
        }
        if constexpr(Transpose){
            float scale=PRE_INV?inv[rr].y:1.f/scol[rr];
            *(u32*)(trans.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(values[cc][(rr) ^ (((((cc)>>2) )&31)*4)]),float(values[cc+1][(rr) ^ (((((cc+1)>>2) )&31)*4)]),float(values[cc+2][(rr) ^ (((((cc+2)>>2) )&31)*4)]),float(values[cc+3][(rr) ^ (((((cc+3)>>2) )&31)*4)]),scale);
        }
    }
}

__global__ void weight_pack(const bf* src,Packed normal,Packed trans,int cols){
    __shared__ u32 bytes[128][33];
    __shared__ u32 maxima[WTHREADS/32];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    int tr=blockIdx.y,tc=blockIdx.x;
    size_t tile=(size_t)tr*(cols/128)+tc;
    uint4 vals[2048/WTHREADS];u32 packedMax=0;
    #pragma unroll
    for(int i=0;i<2048/WTHREADS;i++){
        int index=i*WTHREADS+tid,row=index/16,col=(index%16)*8;
        uint4 word=*(const uint4*)(src+(size_t)(tr*128+row)*cols+tc*128+col);
        vals[i]=word;
        #pragma unroll
        for(int j=0;j<4;j++)packedMax=__vmaxu2(packedMax,((u32*)&word)[j]&0x7fff7fff);
    }
    u32 mx=__reduce_max_sync(~0u,max(packedMax>>16,packedMax&65535));if(!lane)maxima[warp]=mx;__syncthreads();
    if(!warp){mx=lane<WTHREADS/32?maxima[lane]:0;mx=__reduce_max_sync(~0u,mx);if(!lane)maxima[0]=mx;}
    __syncthreads();float scale=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)maxima[0])))*(1.f/448.f),inv=1.f/scale;
    if(tid<2){
        size_t off=(tile*2+tid)*9216+8192;
        ((float*)(normal.data+off))[0]=scale;
        ((float*)(trans.data+off))[0]=scale;
    }
    #pragma unroll
    for(int i=0;i<2048/WTHREADS;i++){
        int index=i*WTHREADS+tid,row=index/16,col=(index%16)*8;
        uint4 v=vals[i];bf* x=(bf*)&v;
        u32 a=cvt4(float(x[0]),float(x[1]),float(x[2]),float(x[3]),inv);
        u32 b=cvt4(float(x[4]),float(x[5]),float(x[6]),float(x[7]),inv);
        *(uint2*)(normal.data+(tile*2+row/64)*9216+sw(row%64,col))=make_uint2(a,b);
        bytes[row][col/4]=a;bytes[row][col/4+1]=b;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<1024/WTHREADS;i++){
        int row=(i*(WTHREADS/32)+warp)*4,col=lane*4;
        u32 a=bytes[col][row/4], b=bytes[col+1][row/4],c=bytes[col+2][row/4],d=bytes[col+3][row/4];
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned lo=__byte_perm(a,b,0x4440+0x11*j),hi=__byte_perm(c,d,0x4440+0x11*j);
            u32 four=__byte_perm(lo,hi,0x5410);
            *(u32*)(trans.data+(tile*2+row/64)*9216+sw(row%64+j,col))=four;
        }
    }
}

__global__ void weight_begin(const bf* src,Packed normal,Packed trans,int cols,int len,int full){
    __shared__ u32 bytes[128][33];
    __shared__ u32 maxima[WTHREADS/32];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    int tr=blockIdx.y/len*full+blockIdx.y%len,tc=blockIdx.x;
    size_t tile=(size_t)tr*(cols/128)+tc;
    uint4 vals[2048/WTHREADS];u32 packedMax=0;
    #pragma unroll
    for(int i=0;i<2048/WTHREADS;i++){
        int index=i*WTHREADS+tid,row=index/16,col=(index%16)*8;
        uint4 word=*(const uint4*)(src+(size_t)(tr*128+row)*cols+tc*128+col);
        vals[i]=word;
        #pragma unroll
        for(int j=0;j<4;j++)packedMax=__vmaxu2(packedMax,((u32*)&word)[j]&0x7fff7fff);
    }
    u32 mx=__reduce_max_sync(~0u,max(packedMax>>16,packedMax&65535));if(!lane)maxima[warp]=mx;__syncthreads();
    if(!warp){mx=lane<WTHREADS/32?maxima[lane]:0;mx=__reduce_max_sync(~0u,mx);if(!lane)maxima[0]=mx;}
    __syncthreads();float scale=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)maxima[0])))*(1.f/448.f),inv=1.f/scale;
    if(tid<2){
        size_t off=(tile*2+tid)*9216+8192;
        ((float*)(normal.data+off))[0]=scale;
        ((float*)(trans.data+off))[0]=scale;
    }
    #pragma unroll
    for(int i=0;i<2048/WTHREADS;i++){
        int index=i*WTHREADS+tid,row=index/16,col=(index%16)*8;
        uint4 v=vals[i];bf* x=(bf*)&v;
        u32 a=cvt4(float(x[0]),float(x[1]),float(x[2]),float(x[3]),inv);
        u32 b=cvt4(float(x[4]),float(x[5]),float(x[6]),float(x[7]),inv);
        *(uint2*)(normal.data+(tile*2+row/64)*9216+sw(row%64,col))=make_uint2(a,b);
        bytes[row][col/4]=a;bytes[row][col/4+1]=b;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<1024/WTHREADS;i++){
        int row=(i*(WTHREADS/32)+warp)*4,col=lane*4;
        u32 a=bytes[col][row/4], b=bytes[col+1][row/4],c=bytes[col+2][row/4],d=bytes[col+3][row/4];
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned lo=__byte_perm(a,b,0x4440+0x11*j),hi=__byte_perm(c,d,0x4440+0x11*j);
            u32 four=__byte_perm(lo,hi,0x5410);
            *(u32*)(trans.data+(tile*2+row/64)*9216+sw(row%64+j,col))=four;
        }
    }
}

template<bool Weight,bool Forward,bool Transpose,int Op=0>
__global__ void finish_panel(const bf* src,Packed forward,Packed trans,const Route* route,const int* owner,
                     int experts,int rows,int cols,int offset,const bf* aux=nullptr,const float* probs=nullptr){
    __shared__ __align__(128) bf values[128][128+SPAD];
    __shared__ float srow[128],scol[128];
    int rb=blockIdx.y, cb=blockIdx.x+offset, tid=threadIdx.x;
    int base,valid;
    if constexpr(Weight){base=rb*128;valid=min(128,rows-base);}
    else {
        int4 row=((const int4*)owner)[rb];if(!row.y)return;
        base=row.x;valid=row.y;
    }
    int lane=tid%32,warp=tid/32;
    if constexpr(Op==4){
        __shared__ __align__(8) u64 ready;
        unsigned bar=(unsigned)__cvta_generic_to_shared(&ready);
        if(!tid){
            unsigned ptr=(unsigned)__cvta_generic_to_shared(values);
            int bytes=valid*256;
            const bf* tile=src+((size_t)rb*(cols/128)+cb)*16384;
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.proxy.async.shared::cta; mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"r"(bytes):"memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(ptr),"l"(tile),"r"(bytes),"r"(bar):"memory");
        }
        __syncthreads();
        unsigned ok;
        do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(bar):"memory");}while(!ok);
    }
    constexpr int iterations=128/(PTHREADS/32);
    uint2 saved[KEEP_INPUT?iterations:1];
    uint2 cm=make_uint2(0,0);
    __shared__ uint2 cp[PTHREADS/32][32];
    __shared__ float2 inv[128];
    #pragma unroll
    for(int it=0;it<128/(PTHREADS/32);it++){
        int rr=it*(PTHREADS/32)+warp, cc=lane*4;
        uint2 v=make_uint2(0,0);
        if(rr<valid){
            size_t idx=(size_t)(base+rr)*cols+cb*128+cc;
            if constexpr(Op==1){
                uint4 pre=*(const uint4*)(src+2*idx);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<4;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=short_recip(1.f+__expf(-g));
                    ((bf*)&v)[u]=bf((10.f*tg*sig)*(10.f*tu));
                }
            }else if constexpr(Op==2){
                uint2 pre=*(const uint2*)(src+idx);
                auto da=*(const __nv_bfloat162*)(aux+idx/2);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<2;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]),d=u?float(da.y):float(da.x);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=short_recip(1.f+__expf(-g)),ga=10.f*tg*sig;
                    ((bf*)&v)[2*u]=bf(d*(10.f*tu)*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                    ((bf*)&v)[2*u+1]=bf(d*ga*(1.f-tu*tu));
                }
            }else if constexpr(Op==3){
                v=*(const uint2*)(src+idx);float p=probs[base+rr];
                #pragma unroll
                for(int u=0;u<4;u++)((bf*)&v)[u]=bf(p*float(((bf*)&v)[u]));
            }else if constexpr(Op==4)v=*(const uint2*)&values[rr][cc^(((rr>>2)&31)*4)];else v=*(const uint2*)(src+idx);
        }
        if constexpr(KEEP_INPUT)saved[it]=v;
        cm.x=__vmaxu2(cm.x,v.x&0x7fff7fff);
        cm.y=__vmaxu2(cm.y,v.y&0x7fff7fff);
        if(Op!=4 || rr>=valid)*(uint2*)&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)]=v;
        if constexpr(Forward || Weight){
            u32 mx=__vmaxu2(v.x&0x7fff7fff,v.y&0x7fff7fff);
            mx=__reduce_max_sync(~0u,max(mx>>16,mx&65535));
            if(!lane)srow[rr]=float(__ushort_as_bfloat16((unsigned short)mx));
        }
    }
    float colScale=0;
    cp[warp][lane]=cm;
    __syncthreads();
    if(tid<128){
        int index=tid/4, shift=16*(tid&1);
        u32 mx=0;
        #pragma unroll
        for(int w=0;w<PTHREADS/32;w++){
            uint2 pair=cp[w][index];
            mx=max(mx,((tid&2?pair.y:pair.x)>>shift)&65535u);
        }
        colScale=fmaxf(1.e-4f,float(__ushort_as_bfloat16((unsigned short)mx)))*(1.f/448.f);
        if constexpr(Weight||!PRE_INV)scol[tid]=colScale;
    }
    if constexpr(Weight)__syncthreads();
    size_t id=(size_t)rb*(cols/128)+cb;
    if(tid<128){
        if constexpr(Forward){
            float scale=Weight?scol[0]:fmaxf(1e-4f,srow[tid])*(1.f/448.f);
            ((float*)(forward.data+(id*2+tid/64)*9216+8192))[tid%64]=scale;if constexpr(!PRE_INV)srow[tid]=scale;inv[tid]=make_float2(1.f/scale,1.f/colScale);
        }
        if constexpr(Transpose)((float*)(trans.data+(id*2+tid/64)*9216+8192))[tid%64]=Weight?scol[0]:colScale;
    }
    __syncthreads();
    #pragma unroll
    for(int it=0;it<128/(PTHREADS/32);it++){
        int rr=it*(PTHREADS/32)+warp, cc=lane*4;
        if constexpr(Forward){
            float scale=PRE_INV?inv[rr].x:1.f/srow[rr]; bf* a=KEEP_INPUT?(bf*)&saved[it]:&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)];
            *(u32*)(forward.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(a[0]),float(a[1]),float(a[2]),float(a[3]),scale);
        }
        if constexpr(Transpose){
            float scale=PRE_INV?inv[rr].y:1.f/scol[rr];
            *(u32*)(trans.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(values[cc][(rr) ^ (((((cc)>>2) )&31)*4)]),float(values[cc+1][(rr) ^ (((((cc+1)>>2) )&31)*4)]),float(values[cc+2][(rr) ^ (((((cc+2)>>2) )&31)*4)]),float(values[cc+3][(rr) ^ (((((cc+3)>>2) )&31)*4)]),scale);
        }
    }
}

enum Direction { Fwd, Dgrad, Wgrad, FwdY };
struct Job { int firstA,stepA,firstB,stepB,loops,outRow,valid,tail; };
template<Direction D>
__device__ inline Job job(const Route* route,const int* owner,int e,int rb,int cb,int n,int k,int m){
    int ntiles=n/128, ktiles=k/128;
    if constexpr(D==Wgrad){
        int mt=m/128,ex=rb/mt,local=rb%mt; Route g=route[ex];
        return {g.tile*mt+local,mt,g.tile*ntiles+cb,ntiles,(g.count+127)/128,rb*128,128,((g.count-1)&127)+1};
    }else{
        int4 row=((const int4*)owner)[rb];if(!row.y)return {0,0,0,0,0,0,0};
        int ex=row.z;
        int w=ex*ntiles*ktiles;
        return {rb*ktiles,1,w+((D==Fwd || D==FwdY)?cb*ktiles:cb),(D==Fwd || D==FwdY)?1:ntiles,ktiles,row.x,row.y};
    }
}
__device__ __forceinline__ unsigned saddr(const void* p){return (unsigned)__cvta_generic_to_shared(p);}
__device__ __forceinline__ u64 descriptor(const u8* p){
    return ((saddr(p)>>4)&0x3fffu)|(1ull<<16)|(64ull<<32)|(1ull<<62);
}
__device__ __forceinline__ u64 matrix_descriptor(u32 low){
    return (u64(0x40000040u)<<32)|low;
}
__device__ __forceinline__ void bulk(const u8* src,u8* dst,int bytes,u64* barrier){
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 ::"r"(saddr(dst)),"l"(src),"r"(bytes),"r"(saddr(barrier)):"memory");
}
__device__ __forceinline__ void waitbar(u64* bar,int phase){
    unsigned ok;
    do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.b32 %0,1,0,p;}"
                    :"=r"(ok):"r"(saddr(bar)),"r"(phase):"memory");}while(!ok);
}
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_SYNC(text) asm volatile(text ::: "memory")
#else
#define WG_SYNC(text) __syncthreads()
#endif
template<bool Acc>
__device__ __forceinline__ void wg(float (&v)[32],u64 a,u64 b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p;setp.ne.u32 p,%34,0;wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,p,1,1;}"
                 :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7]),"+f"(v[8]),"+f"(v[9]),"+f"(v[10]),"+f"(v[11]),"+f"(v[12]),"+f"(v[13]),"+f"(v[14]),"+f"(v[15]),"+f"(v[16]),"+f"(v[17]),"+f"(v[18]),"+f"(v[19]),"+f"(v[20]),"+f"(v[21]),"+f"(v[22]),"+f"(v[23]),"+f"(v[24]),"+f"(v[25]),"+f"(v[26]),"+f"(v[27]),"+f"(v[28]),"+f"(v[29]),"+f"(v[30]),"+f"(v[31]):"l"(a),"l"(b),"r"(int(Acc)));
#else
    (void)v; (void)a; (void)b;
#endif
}
template<bool Acc>
__device__ __forceinline__ void wgthin8(float (&v)[4],u64 a,u64 b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p;setp.ne.u32 p,%6,0;wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3},%4,%5,p,1,1;}"
                 :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]):"l"(a),"l"(b),"r"(int(Acc)));
#else
    (void)v; (void)a; (void)b;
#endif
}
template<bool Acc>
__device__ __forceinline__ void wgthin16(float (&v)[8],u64 a,u64 b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p;setp.ne.u32 p,%10,0;wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7},%8,%9,p,1,1;}"
                 :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7]):"l"(a),"l"(b),"r"(int(Acc)));
#else
    (void)v; (void)a; (void)b;
#endif
}
template<bool Acc>
__device__ __forceinline__ void wgthin32(float (&v)[16],u64 a,u64 b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p;setp.ne.u32 p,%18,0;wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},%16,%17,p,1,1;}"
                 :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7]),"+f"(v[8]),"+f"(v[9]),"+f"(v[10]),"+f"(v[11]),"+f"(v[12]),"+f"(v[13]),"+f"(v[14]),"+f"(v[15]):"l"(a),"l"(b),"r"(int(Acc)));
#else
    (void)v; (void)a; (void)b;
#endif
}
template<bool Acc>
__device__ __forceinline__ void wgthin48(float (&v)[24],u64 a,u64 b){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("{.reg .pred p;setp.ne.u32 p,%26,0;wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23},%24,%25,p,1,1;}"
                 :"+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7]),"+f"(v[8]),"+f"(v[9]),"+f"(v[10]),"+f"(v[11]),"+f"(v[12]),"+f"(v[13]),"+f"(v[14]),"+f"(v[15]),"+f"(v[16]),"+f"(v[17]),"+f"(v[18]),"+f"(v[19]),"+f"(v[20]),"+f"(v[21]),"+f"(v[22]),"+f"(v[23]):"l"(a),"l"(b),"r"(int(Acc)));
#else
    (void)v; (void)a; (void)b;
#endif
}
template<Direction D,int Groups,int Stages>
__global__ void grad_tma(Packed a,Packed b,bf* out,float* grad,const float* prev,
        const Route* route,const int* owner,int e,int n,int k,int m,const __grid_constant__ CUtensorMap prevMap,const __grid_constant__ CUtensorMap outMap){
    constexpr int ABytes=9216,Stride=ABytes+9216;
    extern __shared__ __align__(1024) u8 storage[];
    __shared__ u64 bars[Stages];
    u64 streamPolicy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(streamPolicy));
    int bx=blockIdx.x,by=blockIdx.y;
    constexpr int G=D==Wgrad?WGGRID:FWGRID;
    if constexpr(G>1){
        int origin=by/G*G;
        if(origin+G<=gridDim.y){
            int local=(by%G)*gridDim.x+bx;
            bx=local/G;by=origin+local%G;
        }
    }
    int halfTile=Groups==1?(by&1):0, rb=by/(2/Groups),cb=bx/2;
    int t=threadIdx.x,lane=t%32,group=0;
    Job j=job<D>(route,owner,e,rb,cb,n,k,m);
    if(j.valid<=64*halfTile)return;
    if constexpr(false){
        int rr=t/2,cc=(t%2)*32;
        size_t off=(size_t)(j.outRow+halfTile*64+rr)*n+bx*64+cc;
        asm volatile("prefetch.global.L2 [%0];"::"l"(prev+off));
    }
    __shared__ u64 prevReady;
    int readAt=max(0,j.loops-Stages+LAG);
    int slot=(j.loops<Stages?j.loops:readAt)%Stages;
    float* oldTile=(float*)(storage+slot*Stride);
    if(t==32)asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.proxy.async.shared::cta;"::"r"(saddr(&prevReady)):"memory");
    auto preparePrev=[&](){
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],16384;"::"r"(saddr(&prevReady)):"memory");
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3,%4}],[%5],%6;"
                ::"r"(saddr(oldTile)),"l"(&prevMap),"r"(0),"r"(bx*2),"r"(j.outRow+halfTile*64),"r"(saddr(&prevReady)),"l"(streamPolicy):"memory");
    };
    if(t==32 && j.loops<Stages)preparePrev();
    if(t<Stages){
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(saddr(bars+t)):"memory");
    }
    __syncthreads();
    if(t==0)asm volatile("fence.proxy.async.shared::cta;":::"memory");
    auto load=[&](int q){
        int s=q%Stages;int ai=j.firstA+q*j.stepA,bi=j.firstB+q*j.stepB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(saddr(bars+s)),"r"(8448+(D==Wgrad?8448:8208)):"memory");
        bulk(a.data+((size_t)ai*2+halfTile)*9216,storage+s*Stride,8448,bars+s);
        bulk(b.data+((size_t)bi*2+bx%2)*9216,storage+s*Stride+ABytes,(D==Wgrad?8448:8208),bars+s);
    };
    if(!t)for(int warm=0;warm<min(j.loops,Stages);warm++)load(warm);
    u32 sharedBase=__shfl_sync(~0u,(saddr(storage)>>4)&0x3fffu,0)|0x10000u;
    float sums[32]={};
    int row=(halfTile+group)*64+(t%128)/32*16+lane/4;
    auto issue=[&](int q,float (&part)[32],auto last){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+ABytes/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2){
            if constexpr(D==Wgrad && (LASTSTYLE==1 || decltype(last)::value)){
                if((LASTSTYLE==1 && q+1<j.loops) || 16*d<j.tail)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
            }else wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        }
        WG_SYNC("wgmma.commit_group.sync.aligned;");
    };
    auto promote=[&](int q,float (&part)[32]){
        int s=q%Stages;
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+ABytes+8192);
        float sa0=sa[row%64],sa1=sa[row%64+8];
        if constexpr(D!=Wgrad){float bs=sb[0];sa0*=bs;sa1*=bs;}
        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        if(q==readAt && j.loops>=Stages){
            __syncthreads();if(t==32)preparePrev();
        }
        if(q+Stages<j.loops){__syncthreads();if(!t)load(q+Stages);}
    };
    if constexpr(D==Wgrad?PIPE_G:PIPE_F){
        float first[32]={},second[32]={};
        if(j.loops){
            if constexpr(D==Wgrad && LASTSTYLE==2){if(0+1==j.loops)issue(0,first,True{});else issue(0,first,False{});}else issue(0,first,False{});
            for(int q=0;;q+=2){
                if(q+1==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q,first);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+1+1==j.loops)issue(q+1,second,True{});else issue(q+1,second,False{});}else issue(q+1,second,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q,first);
                if(q+2==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q+1,second);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+2+1==j.loops)issue(q+2,first,True{});else issue(q+2,first,False{});}else issue(q+2,first,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q+1,second);
            }
        }
    }else{
    for(int q=0;q<j.loops;q++){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+ABytes+8192);
        float sa0=sa[row%64],sa1=sa[row%64+8];
        if constexpr(D!=Wgrad){float bs=sb[0];sa0*=bs;sa1*=bs;}
        float part[32]={};
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+ABytes/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");

        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        __syncthreads();
        if(!t && q+Stages<j.loops)load(q+Stages);
    }
    }
    __syncthreads();
    if constexpr(TRED)oldTile=(float*)storage;
    else waitbar(&prevReady,0);
    int rl=(t/32)*16+lane/4;
    #pragma unroll
    for(int z=0;z<8;z++)for(int i=0;i<4;i+=2){
        int rr=rl+4*i,cc=z*8+(lane%4)*2;
        int segment=2*rr+cc/32,off=segment*32+((cc%32)^((segment&7)*4));
        float2 v=make_float2(sums[z*4+i],sums[z*4+i+1]);
        if constexpr(!TRED){float2 old=*(float2*)(oldTile+off);v.x+=old.x;v.y+=old.y;}
        *(float2*)(oldTile+off)=v;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");__syncthreads();
    if(t==32){
        if constexpr(TRED){
            asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.bulk_group [%0,{%1,%2,%3}],[%4];"
              ::"l"(&outMap),"r"(0),"r"(bx*2),"r"(j.outRow+halfTile*64),"r"(saddr(oldTile)):"memory");
        }else{
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group.L2::cache_hint [%0,{%1,%2,%3}],[%4],%5;"
              ::"l"(&outMap),"r"(0),"r"(bx*2),"r"(j.outRow+halfTile*64),"r"(saddr(oldTile)),"l"(streamPolicy):"memory");
        }
        asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;":::"memory");
    }
}
template<Direction D,int Groups,int Stages>
__global__ void hopper(Packed a,Packed b,bf* out,float* grad,const float* prev,
        const Route* route,const int* owner,int e,int n,int k,int m,const bf* dy,const float* probs,float* partial,const __grid_constant__ CUtensorMap outputMap){
    constexpr int ABytes=9216,Stride=ABytes+9216;
    extern __shared__ __align__(1024) u8 storage[];
    __shared__ u64 bars[Stages];
    int bx=blockIdx.x,by=blockIdx.y;
    constexpr int G=D==Wgrad?WGGRID:FWGRID;
    if constexpr(G>1){
        int origin=by/G*G;
        if(origin+G<=gridDim.y){
            int local=(by%G)*gridDim.x+bx;
            bx=local/G;by=origin+local%G;
        }
    }
    int halfTile=Groups==1?(by&1):0, rb=by/(2/Groups),cb=bx/2;
    int t=threadIdx.x,lane=t%32,group=0;
    Job j=job<D>(route,owner,e,rb,cb,n,k,m);
    if(j.valid<=64*halfTile)return;
    if constexpr(D==Wgrad && PREFETCH){
        int rr=t/2,cc=(t%2)*32;
        size_t off=(size_t)(j.outRow+halfTile*64+rr)*n+bx*64+cc;
        asm volatile("prefetch.global.L2 [%0];"::"l"(prev+off));
    }
    if(t<Stages){
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(saddr(bars+t)):"memory");
    }
    __syncthreads();
    if(t==0)asm volatile("fence.proxy.async.shared::cta;":::"memory");
    auto load=[&](int q){
        int s=q%Stages;int ai=j.firstA+q*j.stepA,bi=j.firstB+q*j.stepB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(saddr(bars+s)),"r"(8448+(D==Wgrad?8448:8208)):"memory");
        bulk(a.data+((size_t)ai*2+halfTile)*9216,storage+s*Stride,8448,bars+s);
        bulk(b.data+((size_t)bi*2+bx%2)*9216,storage+s*Stride+ABytes,(D==Wgrad?8448:8208),bars+s);
    };
    if(!t)for(int warm=0;warm<min(j.loops,Stages);warm++)load(warm);
    u32 sharedBase=__shfl_sync(~0u,(saddr(storage)>>4)&0x3fffu,0)|0x10000u;
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=8){
            float total[4]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[4]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin8<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin8<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<1;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if(!t && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<1;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<1;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                    }
                    *(uint2*)((bf*)partial+(size_t)globalRow*(n/2)+bx*32+cc/2)=act;
                }
                    *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=16){
            float total[8]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[8]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin16<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin16<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<2;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if(!t && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<2;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<1;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                    }
                    *(uint2*)((bf*)partial+(size_t)globalRow*(n/2)+bx*32+cc/2)=act;
                }
                    *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=32){
            float total[16]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[16]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin32<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin32<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<4;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if(!t && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<4;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<2;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                    }
                    *(uint2*)((bf*)partial+(size_t)globalRow*(n/2)+bx*32+cc/2)=act;
                }
                    *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=48){
            float total[24]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[24]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin48<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin48<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<6;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if(!t && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<6;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<3;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                    }
                    *(uint2*)((bf*)partial+(size_t)globalRow*(n/2)+bx*32+cc/2)=act;
                }
                    *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    float sums[32]={};
    int row=(halfTile+group)*64+(t%128)/32*16+lane/4;
    auto issue=[&](int q,float (&part)[32],float2& saved,auto last){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        if constexpr(D!=Wgrad){
            u8* base=storage+s*Stride;
            unsigned sr=saddr(base+8192+4*(row%64));
            unsigned sw=saddr(base+ABytes+8192);
            float w,a0,a1;
            asm volatile("ld.shared.f32 %0,[%3];ld.shared.f32 %1,[%3+32];ld.shared.f32 %2,[%4];":"=f"(a0),"=f"(a1),"=f"(w):"r"(sr),"r"(sw):"memory");
            saved=make_float2(a0*w,a1*w);
            asm volatile("" : "+f"(saved.x),"+f"(saved.y)::"memory");
        }
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+ABytes/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2){
            if constexpr(D==Wgrad && (LASTSTYLE==1 || decltype(last)::value)){
                if((LASTSTYLE==1 && q+1<j.loops) || 16*d<j.tail)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
            }else wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        }
        WG_SYNC("wgmma.commit_group.sync.aligned;");
    };
    auto promote=[&](int q,float (&part)[32],float2 saved){
        int s=q%Stages;
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+ABytes+8192);
        float sa0,sa1;
        if constexpr(D==Wgrad){sa0=sa[row%64];sa1=sa[row%64+8];}
        else{sa0=saved.x;sa1=saved.y;}
        if constexpr(D!=Wgrad){
            if(q+Stages<j.loops){ if(!t)load(q+Stages);}
        }
        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        if constexpr(D==Wgrad){if(q+Stages<j.loops){__syncthreads();if(!t)load(q+Stages);}}
    };
    if constexpr(D==Wgrad?PIPE_G:PIPE_F){
        float first[32]={},second[32]={};float2 f1{},f2{};
        if(j.loops){
            if constexpr(D==Wgrad && LASTSTYLE==2){if(0+1==j.loops)issue(0,first,f1,True{});else issue(0,first,f1,False{});}else issue(0,first,f1,False{});
            for(int q=0;;q+=2){
                if(q+1==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q,first,f1);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+1+1==j.loops)issue(q+1,second,f2,True{});else issue(q+1,second,f2,False{});}else issue(q+1,second,f2,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q,first,f1);
                if(q+2==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q+1,second,f2);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+2+1==j.loops)issue(q+2,first,f1,True{});else issue(q+2,first,f1,False{});}else issue(q+2,first,f1,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q+1,second,f2);
            }
        }
    }else{
    for(int q=0;q<j.loops;q++){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+ABytes+8192);
        float sa0=sa[row%64],sa1=sa[row%64+8];
        if constexpr(D!=Wgrad){float bs=sb[0];sa0*=bs;sa1*=bs;}
        float part[32]={};
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+ABytes/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");

        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        __syncthreads();
        if(!t && q+Stages<j.loops)load(q+Stages);
    }
    }
    if constexpr(D==Wgrad){
        __syncthreads();
        float* scratch=(float*)storage;
        constexpr int width=64;
        int rlocal=(t%128)/32*16+lane/4+(t/128)*64;
        #pragma unroll
        for(int z=0;z<width/8;z++)for(int i=0;i<4;i+=2){
            int rr=rlocal+4*i,cc=z*8+(lane%4)*2;
            *(float2*)(scratch+rr*width+(cc^((rr&7)*4)))=make_float2(sums[4*z+i],sums[4*z+i+1]);
        }
        __syncthreads();
        for(int v=t;v<Groups*64*width/4;v+=Groups*128){
            int rr=v/(width/4),cc=v%(width/4)*4;
            size_t off=(size_t)(j.outRow+halfTile*64+rr)*n+bx*width+cc;
            float4 val=*(float4*)(scratch+rr*width+(cc^((rr&7)*4)));
            float4 old=STREAM?__ldcs((const float4*)(prev+off)):*(const float4*)(prev+off);
            float4 value=make_float4(val.x+old.x,val.y+old.y,val.z+old.z,val.w+old.w);
            if constexpr(STREAM)__stcs((float4*)(grad+off),value);else *(float4*)(grad+off)=value;
        }
        return;
    }
    if constexpr((D==FwdY && VECTOR_Y) || (D==Fwd && VECTOR_F) || (D==Dgrad && VECTOR_D)){
        __syncthreads();
        bf* scratch=(bf*)storage;
        int local=t/32*16+lane/4;
        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i+=2){
            int rr=local+4*i,cc=z*8+(lane%4)*2;
            *(__nv_bfloat162*)(scratch+rr*64+(cc^((rr&7)*8)))=__floats2bfloat162_rn(sums[z*4+i],sums[z*4+i+1]);
        }
        if constexpr(D==Dgrad){
            if(j.valid-halfTile*64>=64){
                asm volatile("fence.proxy.async.shared::cta;":::"memory");
                __syncthreads();
                if(!t){
                    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{%1,%2,%3}],[%4];"
                                 ::"l"(&outputMap),"r"(0),"r"(bx),"r"(j.outRow+halfTile*64),"r"(saddr(scratch)):"memory");
                    asm volatile("cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;":::"memory");
                }
                return;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int hrow=0;hrow<4;hrow++){
            int rr=t/8+16*hrow,cc=(t%8)*8;
            if(halfTile*64+rr<j.valid){
                int globalRow=j.outRow+halfTile*64+rr;
                size_t off=(size_t)globalRow*n+blockIdx.x*64+cc;
                uint4 v=*(uint4*)(scratch+rr*64+(cc^((rr&7)*8)));
                if constexpr(D==FwdY){
                    uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        float x=float(((bf*)&v)[j]);sum=fmaf(x,float(((bf*)&d)[j]),sum);((bf*)&v)[j]=bf(x*p);
                    }
                    #pragma unroll
                    for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                    if(t%8==0)partial[(size_t)globalRow*(n/64)+blockIdx.x]=sum;
                }
                if constexpr(D==Fwd){
                    uint2 act;
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                    }
                    *(uint2*)((bf*)partial+(size_t)globalRow*(n/2)+bx*32+cc/2)=act;
                }
                *(uint4*)(out+off)=v;
            }
        }
        return;
    }
    if constexpr(D==FwdY){
        #pragma unroll
        for(int hrow=0;hrow<2;hrow++){
            int rr=row+hrow*8;
            float sum=0.f;
            if(rr<j.valid){
                int outrow=j.outRow+rr;float prob=probs[outrow];
                #pragma unroll
                for(int z=0;z<8;z++){
                    size_t pos=(size_t)outrow*n+bx*64+z*8+(lane%4)*2;
                    float2 zz=__bfloat1622float2(__floats2bfloat162_rn(sums[z*4+2*hrow],sums[z*4+2*hrow+1]));
                    float2 dd=__bfloat1622float2(*(const __nv_bfloat162*)(dy+pos));
                    sum+=dd.x*zz.x+dd.y*zz.y;
                    *(__nv_bfloat162*)(out+pos)=__floats2bfloat162_rn(prob*zz.x,prob*zz.y);
                }
            }
            sum+=__shfl_xor_sync(~0u,sum,1);sum+=__shfl_xor_sync(~0u,sum,2);
            if(rr<j.valid && !(lane%4))partial[(size_t)(j.outRow+rr)*(n/64)+bx]=sum;
        }
        return;
    }
    #pragma unroll
    for(int z=0;z<8;z++)for(int i=0;i<4;i+=2){
        int rr=row+4*i;if(rr>=j.valid)continue;
        size_t pos=(size_t)(j.outRow+rr)*n+bx*64+z*8+(lane%4)*2;
        if constexpr(D==Wgrad){
            float2 old=*(const float2*)(prev+pos);
            *(float2*)(grad+pos)=make_float2(old.x+sums[z*4+i],old.y+sums[z*4+i+1]);
        }else *(__nv_bfloat162*)(out+pos)=__floats2bfloat162_rn(sums[z*4+i],sums[z*4+i+1]);
    }
}
__device__ __forceinline__ void tile_weight_bulk(const bf* src,Packed normal,Packed trans,int cols,int bwx,int bwy,const CUtensorMap* map){
    extern __shared__ __align__(1024) u8 auxScratch[]; u32 (*bytes)[33]=(u32 (*)[33])(auxScratch+32768);
    __shared__ u32 maxima[128/32];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    int tr=bwy,tc=bwx;
    size_t tile=(size_t)tr*(cols/128)+tc;
    __shared__ u64 complete;
    if(!tid){
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.proxy.async.shared::cta; mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],32768;"::"r"(saddr(&complete)):"memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3,%4}],[%5];"
          ::"r"(saddr(auxScratch)),"l"(map),"r"(0),"r"(tc*2),"r"(tr*128),"r"(saddr(&complete)):"memory");
    }
    __syncthreads(); waitbar(&complete,0);
    auto raw_read=[&](int r,int c){
        int sw=c^(((2*r+c/64)&7)*8);
        return *(const uint4*)((bf*)auxScratch+r*128+sw);
    };
    uint4 vals[1?2048/128:1];u32 packedMax=0;
    #pragma unroll
    for(int i=0;i<2048/128;i++){
        int index=i*128+tid,row=index/16,col=(index%16)*8;
        uint4 word=raw_read(row,col);
        if constexpr(1)vals[i]=word;
        #pragma unroll
        for(int j=0;j<4;j++)packedMax=__vmaxu2(packedMax,((u32*)&word)[j]&0x7fff7fff);
    }
    u32 mx=__reduce_max_sync(~0u,max(packedMax>>16,packedMax&65535));if(!lane)maxima[warp]=mx;__syncthreads();
    if(!warp){mx=lane<128/32?maxima[lane]:0;mx=__reduce_max_sync(~0u,mx);if(!lane)maxima[0]=mx;}
    __syncthreads();float scale=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)maxima[0])))*(1.f/448.f),inv=1.f/scale;
    if(tid<2){
        size_t off=(tile*2+tid)*9216+8192;
        ((float*)(normal.data+off))[0]=scale;
        ((float*)(trans.data+off))[0]=scale;
    }
    #pragma unroll
    for(int i=0;i<2048/128;i++){
        int index=i*128+tid,row=index/16,col=(index%16)*8;
        uint4 v=1?vals[i]:raw_read(row,col);bf* x=(bf*)&v;
        u32 a=cvt4(float(x[0]),float(x[1]),float(x[2]),float(x[3]),inv);
        u32 b=cvt4(float(x[4]),float(x[5]),float(x[6]),float(x[7]),inv);
        *(uint2*)(normal.data+(tile*2+row/64)*9216+sw(row%64,col))=make_uint2(a,b);
        bytes[row][col/4]=a;bytes[row][col/4+1]=b;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<1024/128;i++){
        int row=(i*(128/32)+warp)*4,col=lane*4;
        u32 a=bytes[col][row/4], b=bytes[col+1][row/4],c=bytes[col+2][row/4],d=bytes[col+3][row/4];
        u32 ab0=__byte_perm(a,b,0x5140),ab1=__byte_perm(a,b,0x7362);
        u32 cd0=__byte_perm(c,d,0x5140),cd1=__byte_perm(c,d,0x7362);
        #pragma unroll
        for(int j=0;j<4;j++){
            u32 four=__byte_perm(j<2?ab0:ab1,j<2?cd0:cd1,(j&1)?0x7632:0x5410);
            *(u32*)(trans.data+(tile*2+row/64)*9216+sw(row%64+j,col))=four;
        }
    }
}

template<Direction D,int Groups,int Stages,bool Derive=false>
__device__ __forceinline__ void tile_forward(Packed a,Packed b,bf* out,float* grad,const float* prev,
        const Route* route,const int* owner,int e,int n,int k,int m,const bf* dy,const float* probs,float* partial,int fwX,int fwY,int extentX,int extentY,const bf* derivative=nullptr){
    constexpr int ABytes=9216,Stride=ABytes+9216;
    extern __shared__ __align__(1024) u8 storage[];
    __shared__ u64 bars[Stages];
    int bx=fwX,by=fwY;
    constexpr int G=D==Wgrad?WGGRID:FWGRID;
    if constexpr(G>1){
        int origin=by/G*G;
        if(origin+G<=extentY){
            int local=(by%G)*extentX+bx;
            bx=local/G;by=origin+local%G;
        }
    }
    int halfTile=Groups==1?(by&1):0, rb=by/(2/Groups),cb=bx/2;
    int t=threadIdx.x,lane=t%32,group=0;
    Job j=job<D>(route,owner,e,rb,cb,n,k,m);
    if(j.valid<=64*halfTile)return;
    if constexpr(D==Wgrad && PREFETCH){
        int rr=t/2,cc=(t%2)*32;
        size_t off=(size_t)(j.outRow+halfTile*64+rr)*n+bx*64+cc;
        asm volatile("prefetch.global.L2 [%0];"::"l"(prev+off));
    }
    if(t<Stages){
        asm volatile("mbarrier.init.shared::cta.b64 [%0],2;"::"r"(saddr(bars+t)):"memory");
    }
    __syncthreads();
    if(t==0||t==32)asm volatile("fence.proxy.async.shared::cta;":::"memory");
    auto load=[&](int q){
        int s=q%Stages;int ai=j.firstA+q*j.stepA,bi=j.firstB+q*j.stepB;
        if(t==0){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(saddr(bars+s)),"r"(8448):"memory");
        bulk(a.data+((size_t)ai*2+halfTile)*9216,storage+s*Stride,8448,bars+s);
        }else{asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(saddr(bars+s)),"r"((D==Wgrad?8448:8208)):"memory");

        bulk(b.data+((size_t)bi*2+bx%2)*9216,storage+s*Stride+ABytes,(D==Wgrad?8448:8208),bars+s);
        }
    };
    if(t==0||t==32)for(int warm=0;warm<min(j.loops,Stages);warm++)load(warm);
    u32 sharedBase=__shfl_sync(~0u,(saddr(storage)>>4)&0x3fffu,0)|0x10000u;
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=8){
            float total[4]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[4]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin8<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin8<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<1;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if((t==0||t==32) && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<1;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<1;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;uint2 da4;if constexpr(Derive)da4=*(const uint2*)(derivative+off/2);
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                        if constexpr(Derive){
                            float d=float(((bf*)&da4)[i]),ga=10.f*tg*sig,ua=10.f*tu;
                            ((bf*)&v)[2*i]=bf(d*ua*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                            ((bf*)&v)[2*i+1]=bf(d*ga*(1.f-tu*tu));
                        }
                    }
                    *(uint2*)((bf*)partial+act_address(rb,globalRow-j.outRow,bx*32+cc/2,n/2))=act;
                }
                    if constexpr(Derive){
                        size_t pos=act_address(rb,globalRow-j.outRow,bx*64+cc,n);
                        *(uint2*)(out+pos)=make_uint2(v.x,v.y);
                        *(uint2*)(out+act_address(rb,globalRow-j.outRow,bx*64+cc+4,n))=make_uint2(v.z,v.w);
                    }else *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=16){
            float total[8]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[8]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin16<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin16<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<2;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if((t==0||t==32) && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<2;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<1;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;uint2 da4;if constexpr(Derive)da4=*(const uint2*)(derivative+off/2);
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                        if constexpr(Derive){
                            float d=float(((bf*)&da4)[i]),ga=10.f*tg*sig,ua=10.f*tu;
                            ((bf*)&v)[2*i]=bf(d*ua*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                            ((bf*)&v)[2*i+1]=bf(d*ga*(1.f-tu*tu));
                        }
                    }
                    *(uint2*)((bf*)partial+act_address(rb,globalRow-j.outRow,bx*32+cc/2,n/2))=act;
                }
                    if constexpr(Derive){
                        size_t pos=act_address(rb,globalRow-j.outRow,bx*64+cc,n);
                        *(uint2*)(out+pos)=make_uint2(v.x,v.y);
                        *(uint2*)(out+act_address(rb,globalRow-j.outRow,bx*64+cc+4,n))=make_uint2(v.z,v.w);
                    }else *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=32){
            float total[16]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[16]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin32<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin32<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<4;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if((t==0||t==32) && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<4;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<2;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;uint2 da4;if constexpr(Derive)da4=*(const uint2*)(derivative+off/2);
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                        if constexpr(Derive){
                            float d=float(((bf*)&da4)[i]),ga=10.f*tg*sig,ua=10.f*tu;
                            ((bf*)&v)[2*i]=bf(d*ua*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                            ((bf*)&v)[2*i+1]=bf(d*ga*(1.f-tu*tu));
                        }
                    }
                    *(uint2*)((bf*)partial+act_address(rb,globalRow-j.outRow,bx*32+cc/2,n/2))=act;
                }
                    if constexpr(Derive){
                        size_t pos=act_address(rb,globalRow-j.outRow,bx*64+cc,n);
                        *(uint2*)(out+pos)=make_uint2(v.x,v.y);
                        *(uint2*)(out+act_address(rb,globalRow-j.outRow,bx*64+cc+4,n))=make_uint2(v.z,v.w);
                    }else *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    if constexpr(D!=Wgrad){
        int count=j.valid-64*halfTile;
        if(count<=48){
            float total[24]={};
            for(int q=0;q<j.loops;q++){
                int slot=q%Stages;
                waitbar(bars+slot,(q/Stages)&1);
                u8* sh=storage+slot*Stride;
                const float* scales=(const float*)(sh+8192);
                float weight=*(const float*)(sh+ABytes+8192);
                float part[24]={};
                WG_SYNC("wgmma.fence.sync.aligned;");
                u32 xs=sharedBase+slot*(Stride/16),ws=xs+ABytes/16;
                wgthin48<false>(part,matrix_descriptor(ws),matrix_descriptor(xs));
                #pragma unroll
                for(int d=2;d<=6;d+=2)wgthin48<true>(part,matrix_descriptor(ws+d),matrix_descriptor(xs+d));
                WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");
                #pragma unroll
                for(int z=0;z<6;z++)for(int i=0;i<4;i++){
                    int token=z*8+(lane%4)*2+i%2;
                    total[z*4+i]=fmaf(part[z*4+i],weight*scales[token],total[z*4+i]);
                }
                __syncthreads();
                if((t==0||t==32) && q+Stages<j.loops)load(q+Stages);
            }
            bf* tile=(bf*)storage;
            #pragma unroll
            for(int z=0;z<6;z++)for(int i=0;i<4;i++){
                int token=z*8+(lane%4)*2+i%2,feature=t/32*16+lane/4+(i/2)*8;
                tile[token*64+(feature^((token&7)*8))]=bf(total[z*4+i]);
            }
            __syncthreads();
            #pragma unroll
            for(int hrow=0;hrow<3;hrow++){
                int token=t/8+hrow*16,cc=t%8*8;
                if(token<count){
                    int globalRow=j.outRow+halfTile*64+token;
                    size_t off=(size_t)globalRow*n+bx*64+cc;
                    uint4 v=*(uint4*)(tile+token*64+(cc^((token&7)*8)));
                    if constexpr(D==FwdY){
                        uint4 d=*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                        #pragma unroll
                        for(int i=0;i<8;i++){
                            float x=float(((bf*)&v)[i]);sum=fmaf(x,float(((bf*)&d)[i]),sum);((bf*)&v)[i]=bf(x*p);
                        }
                        #pragma unroll
                        for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                        if(t%8==0)partial[(size_t)globalRow*(n/64)+bx]=sum;
                    }
                if constexpr(D==Fwd){
                    uint2 act;uint2 da4;if constexpr(Derive)da4=*(const uint2*)(derivative+off/2);
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                        if constexpr(Derive){
                            float d=float(((bf*)&da4)[i]),ga=10.f*tg*sig,ua=10.f*tu;
                            ((bf*)&v)[2*i]=bf(d*ua*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                            ((bf*)&v)[2*i+1]=bf(d*ga*(1.f-tu*tu));
                        }
                    }
                    *(uint2*)((bf*)partial+act_address(rb,globalRow-j.outRow,bx*32+cc/2,n/2))=act;
                }
                    if constexpr(Derive){
                        size_t pos=act_address(rb,globalRow-j.outRow,bx*64+cc,n);
                        *(uint2*)(out+pos)=make_uint2(v.x,v.y);
                        *(uint2*)(out+act_address(rb,globalRow-j.outRow,bx*64+cc+4,n))=make_uint2(v.z,v.w);
                    }else *(uint4*)(out+off)=v;
                }
            }
            return;
        }
    }
    float sums[32]={};
    int row=(halfTile+group)*64+(t%128)/32*16+lane/4;
    constexpr bool stageInput=(D==Fwd && Derive && FETCH_DA)||(D==FwdY && FETCH_DY);
    constexpr int perRow=D==FwdY?64:32;
    int epSlot=(j.loops<Stages?j.loops:j.loops-Stages)%Stages;
    bf* epInput=(bf*)(storage+epSlot*Stride+ABytes);
    auto stageEpilogue=[&](){
        #pragma unroll
        for(int at=t;at<64*(perRow/8);at+=128){
            int rr=at/(perRow/8),cc=at%(perRow/8)*8,offset=halfTile*64+rr;
            if(offset<j.valid){
                size_t pos=(size_t)(j.outRow+offset)*(D==FwdY?n:n/2)+bx*perRow+cc;
                const bf* in=D==FwdY?dy:derivative;
                asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(saddr(epInput+rr*perRow+cc)),"l"(in+pos):"memory");
            }
        }
        asm volatile("cp.async.commit_group;":::"memory");
    };
    if constexpr(stageInput){if(j.loops<Stages)stageEpilogue();}
    auto issue=[&](int q,float (&part)[32],float2& saved,auto last){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        if constexpr(D!=Wgrad){
            u8* base=storage+s*Stride;
            unsigned sr=saddr(base+8192+4*(row%64));
            unsigned sw=saddr(base+ABytes+8192);
            float w,a0,a1;
            asm volatile("ld.shared.f32 %0,[%3];ld.shared.f32 %1,[%3+32];ld.shared.f32 %2,[%4];":"=f"(a0),"=f"(a1),"=f"(w):"r"(sr),"r"(sw):"memory");
            saved=make_float2(a0*w,a1*w);
            asm volatile("" : "+f"(saved.x),"+f"(saved.y)::"memory");
        }
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+ABytes/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2){
            if constexpr(D==Wgrad && (LASTSTYLE==1 || decltype(last)::value)){
                if((LASTSTYLE==1 && q+1<j.loops) || 16*d<j.tail)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
            }else wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        }
        WG_SYNC("wgmma.commit_group.sync.aligned;");
    };
    auto promote=[&](int q,float (&part)[32],float2 saved){
        int s=q%Stages;
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+ABytes+8192);
        float sa0,sa1;
        if constexpr(D==Wgrad){sa0=sa[row%64];sa1=sa[row%64+8];}
        else{sa0=saved.x;sa1=saved.y;}
        if constexpr(D!=Wgrad){
            if(q+Stages<j.loops){ if(t==0||t==32)load(q+Stages);}
        }
        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        if constexpr(stageInput){if(q+Stages==j.loops){__syncthreads();stageEpilogue();}}
        if constexpr(D==Wgrad){if(q+Stages<j.loops){__syncthreads();if(t==0||t==32)load(q+Stages);}}
    };
    if constexpr(D==Wgrad?PIPE_G:PIPE_F){
        float first[32]={},second[32]={};float2 f1{},f2{};
        if(j.loops){
            if constexpr(D==Wgrad && LASTSTYLE==2){if(0+1==j.loops)issue(0,first,f1,True{});else issue(0,first,f1,False{});}else issue(0,first,f1,False{});
            for(int q=0;;q+=2){
                if(q+1==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q,first,f1);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+1+1==j.loops)issue(q+1,second,f2,True{});else issue(q+1,second,f2,False{});}else issue(q+1,second,f2,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q,first,f1);
                if(q+2==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q+1,second,f2);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+2+1==j.loops)issue(q+2,first,f1,True{});else issue(q+2,first,f1,False{});}else issue(q+2,first,f1,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q+1,second,f2);
            }
        }
    }else{
    for(int q=0;q<j.loops;q++){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+ABytes+8192);
        float sa0=sa[row%64],sa1=sa[row%64+8];
        if constexpr(D!=Wgrad){float bs=sb[0];sa0*=bs;sa1*=bs;}
        float part[32]={};
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+ABytes/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");

        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        __syncthreads();
        if((t==0||t==32) && q+Stages<j.loops)load(q+Stages);
    }
    }
    if constexpr(stageInput){asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();}
    if constexpr(D==Wgrad){
        __syncthreads();
        float* scratch=(float*)storage;
        constexpr int width=64;
        int rlocal=(t%128)/32*16+lane/4+(t/128)*64;
        #pragma unroll
        for(int z=0;z<width/8;z++)for(int i=0;i<4;i+=2){
            int rr=rlocal+4*i,cc=z*8+(lane%4)*2;
            *(float2*)(scratch+rr*width+(cc^((rr&7)*4)))=make_float2(sums[4*z+i],sums[4*z+i+1]);
        }
        __syncthreads();
        for(int v=t;v<Groups*64*width/4;v+=Groups*128){
            int rr=v/(width/4),cc=v%(width/4)*4;
            size_t off=(size_t)(j.outRow+halfTile*64+rr)*n+bx*width+cc;
            float4 val=*(float4*)(scratch+rr*width+(cc^((rr&7)*4)));
            float4 old=STREAM?__ldcs((const float4*)(prev+off)):*(const float4*)(prev+off);
            float4 value=make_float4(val.x+old.x,val.y+old.y,val.z+old.z,val.w+old.w);
            if constexpr(STREAM)__stcs((float4*)(grad+off),value);else *(float4*)(grad+off)=value;
        }
        return;
    }
    if constexpr((D==FwdY && VECTOR_Y) || (D==Fwd && VECTOR_F) || (D==Dgrad && VECTOR_D)){
        __syncthreads();
        bf* scratch=(bf*)storage;
        int local=t/32*16+lane/4;
        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i+=2){
            int rr=local+4*i,cc=z*8+(lane%4)*2;
            *(__nv_bfloat162*)(scratch+rr*64+(cc^((rr&7)*8)))=__floats2bfloat162_rn(sums[z*4+i],sums[z*4+i+1]);
        }
        __syncthreads();
        #pragma unroll
        for(int hrow=0;hrow<4;hrow++){
            int rr=t/8+16*hrow,cc=(t%8)*8;
            if(halfTile*64+rr<j.valid){
                int globalRow=j.outRow+halfTile*64+rr;
                size_t off=(size_t)globalRow*n+fwX*64+cc;
                uint4 v=*(uint4*)(scratch+rr*64+(cc^((rr&7)*8)));
                if constexpr(D==FwdY){
                    uint4 d=stageInput?*(const uint4*)(epInput+rr*64+cc):*(const uint4*)(dy+off);float sum=0,p=probs[globalRow];
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        float x=float(((bf*)&v)[j]);sum=fmaf(x,float(((bf*)&d)[j]),sum);((bf*)&v)[j]=bf(x*p);
                    }
                    #pragma unroll
                    for(int i=1;i<8;i*=2)sum+=__shfl_xor_sync(__activemask(),sum,i,8);
                    if(t%8==0)partial[(size_t)globalRow*(n/64)+fwX]=sum;
                }
                if constexpr(D==Fwd){
                    uint2 act;uint2 da4;if constexpr(Derive)da4=stageInput?*(const uint2*)(epInput+rr*32+cc/2):*(const uint2*)(derivative+off/2);
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        float g=float(((bf*)&v)[2*i]),u=float(((bf*)&v)[2*i+1]);
                        float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*u),sig=short_recip(1.f+__expf(-g));
                        ((bf*)&act)[i]=bf((10.f*tg*sig)*(10.f*tu));
                        if constexpr(Derive){
                            float d=float(((bf*)&da4)[i]),ga=10.f*tg*sig,ua=10.f*tu;
                            ((bf*)&v)[2*i]=bf(d*ua*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                            ((bf*)&v)[2*i+1]=bf(d*ga*(1.f-tu*tu));
                        }
                    }
                    *(uint2*)((bf*)partial+act_address(rb,globalRow-j.outRow,bx*32+cc/2,n/2))=act;
                }
                if constexpr(Derive){
                        size_t pos=act_address(rb,globalRow-j.outRow,bx*64+cc,n);
                        *(uint2*)(out+pos)=make_uint2(v.x,v.y);
                        *(uint2*)(out+act_address(rb,globalRow-j.outRow,bx*64+cc+4,n))=make_uint2(v.z,v.w);
                    }else *(uint4*)(out+off)=v;
            }
        }
        return;
    }
    if constexpr(D==FwdY){
        #pragma unroll
        for(int hrow=0;hrow<2;hrow++){
            int rr=row+hrow*8;
            float sum=0.f;
            if(rr<j.valid){
                int outrow=j.outRow+rr;float prob=probs[outrow];
                #pragma unroll
                for(int z=0;z<8;z++){
                    size_t pos=(size_t)outrow*n+bx*64+z*8+(lane%4)*2;
                    float2 zz=__bfloat1622float2(__floats2bfloat162_rn(sums[z*4+2*hrow],sums[z*4+2*hrow+1]));
                    float2 dd=__bfloat1622float2(*(const __nv_bfloat162*)(dy+pos));
                    sum+=dd.x*zz.x+dd.y*zz.y;
                    *(__nv_bfloat162*)(out+pos)=__floats2bfloat162_rn(prob*zz.x,prob*zz.y);
                }
            }
            sum+=__shfl_xor_sync(~0u,sum,1);sum+=__shfl_xor_sync(~0u,sum,2);
            if(rr<j.valid && !(lane%4))partial[(size_t)(j.outRow+rr)*(n/64)+bx]=sum;
        }
        return;
    }
    #pragma unroll
    for(int z=0;z<8;z++)for(int i=0;i<4;i+=2){
        int rr=row+4*i;if(rr>=j.valid)continue;
        size_t pos=(size_t)(j.outRow+rr)*n+bx*64+z*8+(lane%4)*2;
        if constexpr(D==Wgrad){
            float2 old=*(const float2*)(prev+pos);
            *(float2*)(grad+pos)=make_float2(old.x+sums[z*4+i],old.y+sums[z*4+i+1]);
        }else *(__nv_bfloat162*)(out+pos)=__floats2bfloat162_rn(sums[z*4+i],sums[z*4+i+1]);
    }
}

template<bool Weight,bool Forward,bool Transpose,int Op=0>
__device__ __forceinline__ void tile_pack(const bf* src,Packed forward,Packed trans,const Route* route,const int* owner,
                     int experts,int rows,int cols,const bf* aux,const float* probs,int bwx,int bwy){
    extern __shared__ __align__(1024) u8 auxBuf[]; bf (*values)[128]=(bf (*)[128])auxBuf;
    float *srow=(float*)(auxBuf+32768),*scol=srow+128;
    int rb=bwy, cb=bwx, tid=threadIdx.x;
    int base,valid;
    if constexpr(Weight){base=rb*128;valid=min(128,rows-base);}
    else {
        int4 row=((const int4*)owner)[rb];if(!row.y)return;
        base=row.x;valid=row.y;
    }
    int lane=tid%32,warp=tid/32;
    if constexpr(Op==4){
        __shared__ __align__(8) u64 ready;
        unsigned bar=(unsigned)__cvta_generic_to_shared(&ready);
        if(!tid){
            unsigned ptr=(unsigned)__cvta_generic_to_shared(values);
            int bytes=valid*256;
            const bf* tile=src+((size_t)rb*(cols/128)+cb)*16384;
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1; fence.proxy.async.shared::cta; mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar),"r"(bytes):"memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"::"r"(ptr),"l"(tile),"r"(bytes),"r"(bar):"memory");
        }
        __syncthreads();
        unsigned ok;
        do{asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(bar):"memory");}while(!ok);
    }
    constexpr int iterations=128/(128/32);
    uint2 saved[KD_KEEP?iterations:1];
    uint2 cm=make_uint2(0,0);
    uint2 (*cp)[32]=(uint2 (*)[32])(scol+128);
    float2* inv=(float2*)(cp+4);
    #pragma unroll
    for(int it=0;it<128/(128/32);it++){
        int rr=it*(128/32)+warp, cc=lane*4;
        uint2 v=make_uint2(0,0);
        if(rr<valid){
            size_t idx=(size_t)(base+rr)*cols+cb*128+cc;
            if constexpr(Op==1){
                uint4 pre=*(const uint4*)(src+2*idx);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<4;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=short_recip(1.f+__expf(-g));
                    ((bf*)&v)[u]=bf((10.f*tg*sig)*(10.f*tu));
                }
            }else if constexpr(Op==2){
                uint2 pre=*(const uint2*)(src+idx);
                auto da=*(const __nv_bfloat162*)(aux+idx/2);
                bf* gateup=(bf*)&pre;
                #pragma unroll
                for(int u=0;u<2;u++){
                    float g=float(gateup[2*u]),up=float(gateup[2*u+1]),d=u?float(da.y):float(da.x);
                    float tg=fast_tanh(.1f*g),tu=fast_tanh(.1f*up),sig=short_recip(1.f+__expf(-g)),ga=10.f*tg*sig;
                    ((bf*)&v)[2*u]=bf(d*(10.f*tu)*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                    ((bf*)&v)[2*u+1]=bf(d*ga*(1.f-tu*tu));
                }
            }else if constexpr(Op==3){
                v=*(const uint2*)(src+idx);float p=probs[base+rr];
                #pragma unroll
                for(int u=0;u<4;u++)((bf*)&v)[u]=bf(p*float(((bf*)&v)[u]));
            }else if constexpr(Op==4)v=*(const uint2*)&values[rr][cc^(((rr>>2)&31)*4)];else v=*(const uint2*)(src+idx);
        }
        if constexpr(KD_KEEP)saved[it]=v;
        cm.x=__vmaxu2(cm.x,v.x&0x7fff7fff);
        cm.y=__vmaxu2(cm.y,v.y&0x7fff7fff);
        if(Op!=4 || rr>=valid)*(uint2*)&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)]=v;
        if constexpr(Forward || Weight){
            u32 mx=__vmaxu2(v.x&0x7fff7fff,v.y&0x7fff7fff);
            mx=__reduce_max_sync(~0u,max(mx>>16,mx&65535));
            if(!lane)srow[rr]=float(__ushort_as_bfloat16((unsigned short)mx));
        }
    }
    float colScale=0;
    cp[warp][lane]=cm;
    __syncthreads();
    if(tid<128){
        int index=tid/4, shift=16*(tid&1);
        u32 mx=0;
        #pragma unroll
        for(int w=0;w<128/32;w++){
            uint2 pair=cp[w][index];
            mx=max(mx,((tid&2?pair.y:pair.x)>>shift)&65535u);
        }
        colScale=fmaxf(1.e-4f,float(__ushort_as_bfloat16((unsigned short)mx)))*(1.f/448.f);
        if constexpr(Weight||!PRE_INV)scol[tid]=colScale;
    }
    if constexpr(Weight)__syncthreads();
    size_t id=(size_t)rb*(cols/128)+cb;
    if(tid<128){
        if constexpr(Forward){
            float scale=Weight?scol[0]:fmaxf(1e-4f,srow[tid])*(1.f/448.f);
            ((float*)(forward.data+(id*2+tid/64)*9216+8192))[tid%64]=scale;if constexpr(!PRE_INV)srow[tid]=scale;inv[tid]=make_float2(1.f/scale,1.f/colScale);
        }
        if constexpr(Transpose)((float*)(trans.data+(id*2+tid/64)*9216+8192))[tid%64]=Weight?scol[0]:colScale;
    }
    __syncthreads();
    #pragma unroll
    for(int it=0;it<128/(128/32);it++){
        int rr=it*(128/32)+warp, cc=lane*4;
        if constexpr(Forward){
            float scale=PRE_INV?inv[rr].x:1.f/srow[rr]; bf* a=KD_KEEP?(bf*)&saved[it]:&values[rr][(cc) ^ (((((rr)>>2) )&31)*4)];
            *(u32*)(forward.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(a[0]),float(a[1]),float(a[2]),float(a[3]),scale);
        }
        if constexpr(Transpose){
            float scale=PRE_INV?inv[rr].y:1.f/scol[rr];
            *(u32*)(trans.data+(id*2+rr/64)*9216+sw(rr%64,cc))=cvt4(float(values[cc][(rr) ^ (((((cc)>>2) )&31)*4)]),float(values[cc+1][(rr) ^ (((((cc+1)>>2) )&31)*4)]),float(values[cc+2][(rr) ^ (((((cc+2)>>2) )&31)*4)]),float(values[cc+3][(rr) ^ (((((cc+3)>>2) )&31)*4)]),scale);
        }
    }
}


static unsigned role_ratio(unsigned n,unsigned d){return (unsigned)(((unsigned long long)n<<32)/d);}
__device__ __forceinline__ unsigned role_count(unsigned i,unsigned n,unsigned d,unsigned q){
    unsigned v=__umulhi(i,q);
    return v+(i*n-v*d>=d);
}
__global__ __launch_bounds__(128,DZ_CTAS) void interleave_y(Packed a,Packed b,bf* y,Packed dz,Packed dzT,const Route* route,const int* owner,int e,int n,int k,int rt,const bf* dy,const float* probs,float* partial,unsigned roleQ){
    int wx=n/128,nw=rt*wx,nx=n/64,ny=rt*2,nf=nx*ny,id=blockIdx.x,nt=nw+nf;
    int base=(id/DZ_GRAIN)*DZ_GRAIN,end=min(nt,base+DZ_GRAIN);
    int first=role_count(base,nw,nt,roleQ),next=role_count(end,nw,nt,roleQ);
    if(id-base<next-first){
        int i=first+id-base;
        tile_pack<false,true,true,3>(dy,dz,dzT,route,owner,e,0,n,nullptr,probs,i%wx,i/wx);
    }else{
        int i=id-next;
        tile_forward<FwdY,1,PST_F>(a,b,y,nullptr,nullptr,route,owner,e,n,k,0,dy,probs,partial,i%nx,i/nx,nx,ny);
    }
}

__global__ __launch_bounds__(128,EARLY_RES) void early_da(Packed dz,Packed wt,bf* da,const bf* x,Packed ax,Packed xt,const bf* w1,Packed wq1,Packed wt1,const Route* route,const int* owner,int e,int h,int f,int rt,const __grid_constant__ CUtensorMap w1Map,unsigned roleQ){
    int H=h/128,F=f/128,nw=2*F*H*e,nxpack=EARLY_X?rt*H:0,naux=nw+nxpack;
    int nx=f/64,ny=rt*2,nt=naux+nx*ny,id=blockIdx.x;
    int base=id/MIX_GRAIN*MIX_GRAIN,end=min(nt,base+MIX_GRAIN);
    int first=role_count(base,naux,nt,roleQ),after=role_count(end,naux,nt,roleQ);
    if(id-base<after-first){
        int i=first+id-base;
        if(i<nw)tile_weight_bulk(w1,wq1,wt1,h,i%H,i/H,&w1Map);
        else{ i-=nw;tile_pack<false,true,true,0>(x,ax,xt,route,owner,e,0,h,nullptr,nullptr,i%H,i/H); }
    }else{
        int i=id-after;
        tile_forward<Dgrad,1,PST_F>(dz,wt,da,nullptr,nullptr,route,owner,e,f,h,0,nullptr,nullptr,nullptr,i%nx,i/nx,nx,ny);
    }
}
__global__ __launch_bounds__(128,FC_RES) void fwd_act_grad(Packed x,Packed w1,bf* dp,bf* act,const bf* da,const Route* route,const int* owner,int e,int h,int f,int rt){
    tile_forward<Fwd,1,PST_F,true>(x,w1,dp,nullptr,nullptr,route,owner,e,2*f,h,0,nullptr,nullptr,(float*)act,blockIdx.x,blockIdx.y,f/32,2*rt,da);
}
__global__ __launch_bounds__(128,DZ_CTAS) void fused_y_packdp(Packed a,Packed b,bf* y,const bf* dp,Packed pq,Packed pt,const Route* route,const int* owner,int e,int h,int f,int rt,const bf* dy,const float* probs,float* partial,unsigned roleQ){
    int wx=f/64,nw=rt*wx,nx=h/64,ny=rt*2,nt=nw+nx*ny,id=blockIdx.x;
    int base=(id/DZ_GRAIN)*DZ_GRAIN,end=min(nt,base+DZ_GRAIN);
    int first=role_count(base,nw,nt,roleQ),next=role_count(end,nw,nt,roleQ);
    if(id-base<next-first){
        int i=first+id-base;
        tile_pack<false,true,true,4>(dp,pq,pt,route,owner,e,0,f*2,nullptr,nullptr,i%wx,i/wx);
    }else{
        int i=id-next;
        tile_forward<FwdY,1,PST_F>(a,b,y,nullptr,nullptr,route,owner,e,h,f,0,dy,probs,partial,i%nx,i/nx,nx,ny);
    }
}
__global__ __launch_bounds__(128,PANEL_RES) void forward_panel(Packed x,Packed weight,bf* pre,const Route* route,const int* owner,int e,int f,int h,int rt,bf* act,const bf* w1,Packed wt1,const bf* w2,Packed wq2,Packed wt2,Packed aq,Packed at,int lo,int len,int next,int prev,const __grid_constant__ CUtensorMap w1Map,const __grid_constant__ CUtensorMap w2Map,unsigned roleQ){
    int H=h/128,F=f/128,nw1=2*next*H*e,nw2=len*H*e,nact=PANEL_ACT?prev*rt:0;
    int nx=len*4,ny=rt*2,nf=nx*ny,nw=nw1+nw2+nact,nt=nw+nf,id=blockIdx.x;
    int base=id/MIX_GRAIN*MIX_GRAIN,end=min(nt,base+MIX_GRAIN);
    int first=role_count(base,nw,nt,roleQ),after=role_count(end,nw,nt,roleQ);
    if(id-base<after-first){
        int i=first+id-base;
        if(i<nw1){
            int iy=i/H,ex=iy/(2*next),row=ex*2*F+(lo+len)*2+iy%(2*next);
            tile_weight_bulk(w1,weight,wt1,h,i%H,row,&w1Map);
        }else if(i<nw1+nw2){
            i-=nw1;tile_weight_bulk(w2,wq2,wt2,f,lo+i%len,i/len,&w2Map);
        }else{
            i-=nw1+nw2;tile_pack<false,true,true,4>(act,aq,at,route,owner,e,0,f,nullptr,nullptr,lo-prev+i%prev,i/prev);
        }
    }else{
        int i=id-after;
        tile_forward<Fwd,1,PST_F>(x,weight,pre,nullptr,nullptr,route,owner,e,2*f,h,0,nullptr,nullptr,(float*)act,lo*4+i%nx,i/nx,f/32,ny);
    }
}

template<int Depth,bool Pipelined,bool ColumnMax,bool Preload>
__global__ void __cluster_dims__(1,2,1) hopper_dpre(Packed a,Packed b,const bf* pre,Packed result,Packed transpose,
        const Route* route,const int* owner,int e,int n,int k){
    constexpr int GM=1,GN=1,Stages=Depth;constexpr Direction D=Dgrad;int m=0;
    constexpr int Stride=(GM+GN)*9216;
    extern __shared__ __align__(1024) u8 storage[];
    __shared__ u64 bars[Stages];
    int halfTile=GM==1?(blockIdx.y&1):0,rb=blockIdx.y/(2/GM);
    int halfCol=GN==1?(blockIdx.x&1):0,cb=blockIdx.x/(2/GN);
    int t=threadIdx.x,lane=t%32,group=t/128,gm=group/GN,gn=group%GN;
    int colBase=cb*128+(halfCol+gn)*64;
    Job j=job<D>(route,owner,e,rb,cb,n,k,m);
    if(!j.valid)return;
    if constexpr(Preload){
        for(int seg=t;seg<64*2;seg+=128){
            int rr=halfTile*64+seg/2;
            if(rr<j.valid){
                size_t off=((size_t)(j.outRow+rr)*n+colBase)*2+(seg%2)*64;
                asm volatile("prefetch.global.L2 [%0];"::"l"(pre+off));
            }
        }
    }
    if(t<Stages){
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(saddr(bars+t)):"memory");
    }
    __syncthreads();
    if(t==0)asm volatile("fence.proxy.async.shared::cta;":::"memory");
    auto load=[&](int q){
        int s=q%Stages;int ai=j.firstA+q*j.stepA,bi=j.firstB+q*j.stepB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(saddr(bars+s)),"r"(GM*8448+GN*8208):"memory");
        #pragma unroll
        for(int g=0;g<GM;g++)bulk(a.data+((size_t)ai*2+halfTile+g)*9216,storage+s*Stride+g*9216,8448,bars+s);
        #pragma unroll
        for(int g=0;g<GN;g++)bulk(b.data+((size_t)bi*2+halfCol+g)*9216,storage+s*Stride+(GM+g)*9216,8208,bars+s);
    };
    if(!t)for(int warm=0;warm<min(j.loops,Stages);warm++)load(warm);
    u32 sharedBase=__shfl_sync(~0u,(saddr(storage)>>4)&0x3fffu,0)|0x10000u;
    float sums[32]={};
    int row=(halfTile+gm)*64+(t%128)/32*16+lane/4;
    auto issue=[&](int q,float (&part)[32],float2& saved,auto last){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        if constexpr(D!=Wgrad){
            u8* base=storage+s*Stride;
            unsigned sr=saddr(base+8192+4*(row%64));
            unsigned sw=saddr(base+9216+8192);
            float w,a0,a1;
            asm volatile("ld.shared.f32 %0,[%3];ld.shared.f32 %1,[%3+32];ld.shared.f32 %2,[%4];":"=f"(a0),"=f"(a1),"=f"(w):"r"(sr),"r"(sw):"memory");
            saved=make_float2(a0*w,a1*w);
            asm volatile("" : "+f"(saved.x),"+f"(saved.y)::"memory");
        }
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+9216/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2){
            if constexpr(D==Wgrad && (LASTSTYLE==1 || decltype(last)::value)){
                if((LASTSTYLE==1 && q+1<j.loops) || 16*d<j.tail)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
            }else wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        }
        WG_SYNC("wgmma.commit_group.sync.aligned;");
    };
    auto promote=[&](int q,float (&part)[32],float2 saved){
        int s=q%Stages;
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+9216+8192);
        float sa0,sa1;
        if constexpr(D==Wgrad){sa0=sa[row%64];sa1=sa[row%64+8];}
        else{sa0=saved.x;sa1=saved.y;}
        if constexpr(D!=Wgrad){
            if(q+Stages<j.loops){ if(!t)load(q+Stages);}
        }
        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        if constexpr(D==Wgrad){if(q+Stages<j.loops){__syncthreads();if(!t)load(q+Stages);}}
    };
    if constexpr(Pipelined){
        float first[32]={},second[32]={};float2 f1{},f2{};
        if(j.loops){
            if constexpr(D==Wgrad && LASTSTYLE==2){if(0+1==j.loops)issue(0,first,f1,True{});else issue(0,first,f1,False{});}else issue(0,first,f1,False{});
            for(int q=0;;q+=2){
                if(q+1==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q,first,f1);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+1+1==j.loops)issue(q+1,second,f2,True{});else issue(q+1,second,f2,False{});}else issue(q+1,second,f2,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q,first,f1);
                if(q+2==j.loops){WG_SYNC("wgmma.wait_group.sync.aligned 0;");promote(q+1,second,f2);break;}
                if constexpr(D==Wgrad && LASTSTYLE==2){if(q+2+1==j.loops)issue(q+2,first,f1,True{});else issue(q+2,first,f1,False{});}else issue(q+2,first,f1,False{});
                WG_SYNC("wgmma.wait_group.sync.aligned 1;");promote(q+1,second,f2);
            }
        }
    }else{
    for(int q=0;q<j.loops;q++){
        int s=q%Stages;
        waitbar(bars+s,(q/Stages)&1);
        u8* sh=storage+s*Stride;
        const float* sa=(const float*)(sh+8192);
        const float* sb=(const float*)(sh+9216+8192);
        float sa0=sa[row%64],sa1=sa[row%64+8];
        if constexpr(D!=Wgrad){float bs=sb[0];sa0*=bs;sa1*=bs;}
        float part[32]={};
        WG_SYNC("wgmma.fence.sync.aligned;");
        u32 loA=sharedBase+s*(Stride/16)+0,loB=sharedBase+s*(Stride/16)+9216/16;
        wg<false>(part,matrix_descriptor(loA),matrix_descriptor(loB));
        #pragma unroll
        for(int d=2;d<=6;d+=2)wg<true>(part,matrix_descriptor(loA+d),matrix_descriptor(loB+d));
        WG_SYNC("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;");

        #pragma unroll
        for(int z=0;z<8;z++)for(int i=0;i<4;i++){
            float scale=i<2?sa0:sa1;
            if constexpr(D==Wgrad)scale*=sb[z*8+(lane%4)*2+i%2];
            sums[z*4+i]=fmaf(part[z*4+i],scale,sums[z*4+i]);
        }
        __syncthreads();
        if(!t && q+Stages<j.loops)load(q+Stages);
    }
    }
    __syncthreads();
    bf (*vals)[128+SPAD]=(bf (*)[128+SPAD])storage;
    float* sr=(float*)(vals+64);float* sc=sr+64;
    u32 mrow[2]={};
    #pragma unroll
    for(int z=0;z<8;z++){
        uint2 cm=make_uint2(0,0);
        #pragma unroll
        for(int i=0;i<4;i+=2){
        int rr=row+4*i,cc=z*8+(lane%4)*2;
        uint2 packed=make_uint2(0,0);
        if(rr<j.valid){
            size_t pos=(size_t)(j.outRow+rr)*n+colBase+cc;
            uint2 gu=*(const uint2*)(pre+pos*2);
            #pragma unroll
            for(int u=0;u<2;u++){
                float g=float(((bf*)&gu)[2*u]),up=float(((bf*)&gu)[2*u+1]);
                float d=float(bf(sums[z*4+i+u]));
                float tg=fast_tanh(g*.1f),tu=fast_tanh(up*.1f),sig=short_recip(1.f+__expf(-g)),ga=10.f*tg*sig;
                ((bf*)&packed)[2*u]=bf(d*(10.f*tu)*((1.f-tg*tg)*sig+ga*(1.f-sig)));
                ((bf*)&packed)[2*u+1]=bf(d*ga*(1.f-tu*tu));
            }
        }
        if constexpr(ColumnMax){
            cm.x=__vmaxu2(cm.x,packed.x&0x7fff7fffu);
            cm.y=__vmaxu2(cm.y,packed.y&0x7fff7fffu);
        }
        u32 mm=__vmaxu2(packed.x&0x7fff7fff,packed.y&0x7fff7fff);
        mrow[i/2]=__vmaxu2(mrow[i/2],mm);
        *(uint2*)&vals[rr%64][(cc*2) ^ (((((rr%64)>>2) )&31)*4)]=packed;
    }
        if constexpr(ColumnMax){
            #pragma unroll
            for(int step=4;step<=16;step*=2){
                cm.x=__vmaxu2(cm.x,__shfl_xor_sync(~0u,cm.x,step));
                cm.y=__vmaxu2(cm.y,__shfl_xor_sync(~0u,cm.y,step));
            }
            if(lane<4)((uint2*)(sc+128))[(t/32)*32+z*4+lane]=cm;
        }
    }
    int warp=t/32;
    #pragma unroll
    for(int hi=0;hi<2;hi++){
        u32 mx=max(mrow[hi]>>16,mrow[hi]&65535);
        mx=max(mx,__shfl_xor_sync(~0u,mx,1));mx=max(mx,__shfl_xor_sync(~0u,mx,2));
        if(lane%4==0)sr[row%64+hi*8]=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)mx)))*(1.f/448.f);
    }
    __syncthreads();
    if constexpr(ColumnMax){
        auto mx=(unsigned short*)(sc+128);u32 m=0;
        #pragma unroll
        for(int w=0;w<4;w++)m=max(m,(u32)mx[w*128+t]);
        sc[t]=fmaxf(1.e-4f,float(__ushort_as_bfloat16((unsigned short)m)))*(1.f/448.f);
    }else if constexpr(DVCOL){
        uint2 mm=make_uint2(0,0);int cc=lane*4;
        #pragma unroll
        for(int i=0;i<16;i++){
            int rr=warp*16+i;
            uint2 v=*(uint2*)&vals[rr][cc^(((rr>>2)&31)*4)];
            mm.x=__vmaxu2(mm.x,v.x&0x7fff7fff);mm.y=__vmaxu2(mm.y,v.y&0x7fff7fff);
        }
        auto colmax=(unsigned short*)(sc+128);
        ((uint2*)colmax)[t]=mm;
        __syncthreads();
        u32 mx=0;
        #pragma unroll
        for(int i=0;i<4;i++)mx=max(mx,(u32)colmax[i*128+t]);
        sc[t]=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)mx)))*(1.f/448.f);
    }else     if(t<128){
        u32 mx=0;
        for(int i=0;i<64;i++)mx=max(mx,(u32)(__bfloat16_as_ushort(vals[i][(t) ^ (((((i)>>2) )&31)*4)])&0x7fff));
        sc[t]=fmaxf(1e-4f,float(__ushort_as_bfloat16((unsigned short)mx)))*(1.f/448.f);
    }
    auto cluster=cooperative_groups::this_cluster();
    cluster.barrier_arrive();
    size_t id=(size_t)rb*(n/64)+blockIdx.x;
    if(t<64)((float*)(result.data+(id*2+halfTile)*9216+8192))[t]=sr[t];
    float* rowInv=sc+128+256; if(t<64)rowInv[t]=1.f/sr[t];__syncthreads();
    #pragma unroll
    for(int it=0;it<16;it++){
        int rr=it*4+warp,cc=lane*4;
        bf* x=&vals[rr][(cc) ^ (((((rr)>>2) )&31)*4)];size_t pos=(id*2+halfTile)*9216+sw(rr,cc);
        *(u32*)(result.data+pos)=cvt4(float(x[0]),float(x[1]),float(x[2]),float(x[3]),rowInv[rr]);
    }
    cluster.barrier_wait();
    float* peer=cluster.map_shared_rank(sc,halfTile^1);
    float combined=fmaxf(sc[t],peer[t]);cluster.barrier_arrive();
    float* colInv=sc+128;
    colInv[t]=1.f/combined;
    if(!halfTile)((float*)(transpose.data+(id*2+t/64)*9216+8192))[t%64]=combined;
    __syncthreads();
    #pragma unroll
    for(int it=0;it<16;it++){
        int tr=it*8+t/16,tc=(t%16)*4;
        size_t pos=(id*2+tr/64)*9216+sw(tr%64,halfTile*64+tc);
        *(u32*)(transpose.data+pos)=cvt4(float(vals[tc][(tr) ^ (((((tc)>>2) )&31)*4)]),float(vals[tc+1][(tr) ^ (((((tc+1)>>2) )&31)*4)]),float(vals[tc+2][(tr) ^ (((((tc+2)>>2) )&31)*4)]),float(vals[tc+3][(tr) ^ (((((tc+3)>>2) )&31)*4)]),colInv[tr]);
    }

    cluster.barrier_wait();

}
__global__ void finish_route(const float* partial,const int* indice,float* dp,bf* y,bf* dx,int rows,int h){
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=rows)return;
    float s=0.f;
    if(indice[row]>=0){
        for(int i=lane;i<h/64;i+=32)s+=partial[(size_t)row*(h/64)+i];
        for(int d=16;d;d/=2)s+=__shfl_down_sync(~0u,s,d);
    }else{
        for(int i=lane;i<h/2;i+=32){
            ((__nv_bfloat162*)y)[(size_t)row*h/2+i]=__float2bfloat162_rn(0.f);
            ((__nv_bfloat162*)dx)[(size_t)row*h/2+i]=__float2bfloat162_rn(0.f);
        }
    }
    if(!lane)dp[row]=s;
}

static const void* const compiledKernels[]={
    reinterpret_cast<const void*>(&hopper_dpre<3,true,true,true>),
    reinterpret_cast<const void*>(&hopper_dpre<2,false,true,true>),
    reinterpret_cast<const void*>(&grad_tma<Wgrad,1,3>),
    reinterpret_cast<const void*>(&hopper<Wgrad,1,3>),
    reinterpret_cast<const void*>(&hopper<Dgrad,1,3>),
    reinterpret_cast<const void*>(&routes),
    reinterpret_cast<const void*>(&pack<false,true,true,3>),
    reinterpret_cast<const void*>(&weight_pack),
    reinterpret_cast<const void*>(&pack<false,true,true>),
    reinterpret_cast<const void*>(&early_da),
    reinterpret_cast<const void*>(&fwd_act_grad),
    reinterpret_cast<const void*>(&fused_y_packdp),
    reinterpret_cast<const void*>(&weight_begin),
    reinterpret_cast<const void*>(&forward_panel),
    reinterpret_cast<const void*>(&finish_panel<false,true,true,4>),
    reinterpret_cast<const void*>(&interleave_y),
    reinterpret_cast<const void*>(&finish_route),
    reinterpret_cast<const void*>(&pack<false,true,true,4>)
};
template<int Index,class... Args>
static void issue(dim3 grid,dim3 block,int shared,Args... values){
    const void* fn=compiledKernels[Index];
    
    if(shared){
        static const cudaError_t attr=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
        if(attr!=cudaSuccess)return;
    }
    void* raw[]={static_cast<void*>(&values)...};
    cudaLaunchKernel(fn,grid,block,raw,shared,nullptr);
}
struct Maps {const float* prev=nullptr;float* dst=nullptr;int rows=0,cols=0;CUtensorMap input{},output{};};
static void make_map(CUtensorMap* map,void* ptr,int n,int rows){
    static decltype(&cuTensorMapEncodeTiled) encode=[](){
        void* f=nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&f,12000,cudaEnableDefault);
        return (decltype(&cuTensorMapEncodeTiled))f;
    }();
    cuuint64_t dims[]={32,(cuuint64_t)n/32,(cuuint64_t)rows},strides[]={128,(cuuint64_t)n*4};
    cuuint32_t box[]={32,2,64},steps[]={1,1,1};
    if(encode)encode(map,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,3,ptr,dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static void make_dx_map(CUtensorMap* map,void* ptr,int n,int rows){
    static decltype(&cuTensorMapEncodeTiled) encode=[](){
        void* f=nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&f,12000,cudaEnableDefault);
        return (decltype(&cuTensorMapEncodeTiled))f;
    }();
    cuuint64_t dims[]={64,(cuuint64_t)n/64,(cuuint64_t)rows},strides[]={128,(cuuint64_t)n*2};
    cuuint32_t box[]={64,1,64},steps[]={1,1,1};
    if(encode)encode(map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,ptr,dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

static void make_weight_map(CUtensorMap* map,void* ptr,int n,int rows){
    static decltype(&cuTensorMapEncodeTiled) encode=[](){
        void* f=nullptr;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&f,12000,cudaEnableDefault);
        return (decltype(&cuTensorMapEncodeTiled))f;
    }();
    cuuint64_t dims[]={64,(cuuint64_t)n/64,(cuuint64_t)rows},strides[]={128,(cuuint64_t)n*2};
    cuuint32_t box[]={64,2,128},steps[]={1,1,1};
    if(encode)encode(map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,ptr,dims,strides,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
struct WeightDescriptor{
    CUtensorMap map{};const bf* previous=nullptr;int cols=0,rows=0;
    void update(const bf* current,int n,int m){
        if(previous!=current || cols!=n || rows!=m){
            make_weight_map(&map,(void*)current,n,m);previous=current;cols=n;rows=m;
        }
    }
};


static void run_dpre(dim3 grid,Packed a,Packed b,const bf* pre,Packed pq,Packed pt,const Route* route,const int* owner,int e,int n,int k){
    grid.x*=2;grid.y*=2;
    if(n>=2048)issue<0>(grid,128,3*18432,a,b,pre,pq,pt,route,owner,e,n,k);
    else issue<1>(grid,128,2*18432,a,b,pre,pq,pt,route,owner,e,n,k);
}

template<Direction D,bool First=false> void run_hopper(dim3 grid,Packed a,Packed b,bf* dst,float* grad,const float* prev,const Route* route,const int* owner,int e,int n,int k,int m,const bf* dy=nullptr,const float* probs=nullptr,float* partial=nullptr){
    grid.x*=2;grid.y*=2;
    if constexpr(D==Wgrad){
        if(n>=128){
            static Maps slots[2];Maps& map=slots[First];
            if(map.prev!=prev||map.dst!=grad||map.rows!=e*m||map.cols!=n){
                map.prev=prev;map.dst=grad;map.rows=e*m;map.cols=n;
                make_map(&map.input,(void*)prev,n,e*m);make_map(&map.output,grad,n,e*m);
            }
            issue<2>(grid,128,3*18432,a,b,dst,grad,prev,route,owner,e,n,k,m,map.input,map.output);return;
        }
    }
    static CUtensorMap outputMap{};
    if constexpr(D==Dgrad){
        static bf* last=nullptr;static int lastRows=0,lastCols=0;
        if(last!=dst || lastRows!=m || lastCols!=n){
            make_dx_map(&outputMap,dst,n,m);last=dst;lastRows=m;lastCols=n;
        }
    }
    constexpr int id=D==Wgrad?3:4;
    issue<id>(grid,128,3*18432,a,b,dst,grad,prev,route,owner,e,n,k,m,dy,probs,partial,outputMap);
}

struct Arena{
    u8* start;size_t used;
    template<class T>T* get(size_t n){size_t pos=used;used+=(n*sizeof(T)+255)&~size_t(255);return start?(T*)(start+pos):nullptr;}
    Packed matrix(size_t tiles){return {get<u8>(tiles*18432),nullptr};}
};
// The compiler may emit either a generic Hopper image or the architecture-specific image.
__device__ __constant__ int compiledHopper =
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    1;
#else
    0;
#endif
static bool useCompiledHopper(){
    static const bool available=[](){
        int value=0;
        return cudaMemcpyFromSymbol(&value,compiledHopper,sizeof(value))==cudaSuccess && value!=0;
    }();
    return available;
}
extern "C" void solution(const bf* x,const int* indice,const float* probs,const int* counts,
    const bf* w1,const bf* w2,const bf* dy,const float* prev1,const float* prev2,
    bf* y,bf* dx,float* dprob,float* dw1,float* dw2,int r,int h,int f,int e,int k){
    if(!useCompiledHopper()){
        portable_hopper::run(x,indice,probs,counts,w1,w2,dy,prev1,prev2,y,dx,dprob,dw1,dw2,r,h,f,e,k);
        return;
    }
    if(!r){cudaMemcpyAsync(dw1,prev1,(size_t)e*2*f*h*4,cudaMemcpyDeviceToDevice);cudaMemcpyAsync(dw2,prev2,(size_t)e*h*f*4,cudaMemcpyDeviceToDevice);return;}
    int rt=(r+127)/128+e-1,ht=h/128,ft=f/128;
    static u8* storage=nullptr;static size_t capacity=0;
    for(int pass=0;pass<2;pass++){
        Arena ar{pass?storage:nullptr,0};Route* route=ar.get<Route>(e+1);int* owner=ar.get<int>(rt*4);
        Packed weight=ar.matrix((size_t)e*ft*ht*2),wt=ar.matrix((size_t)e*ft*ht*2);
        Packed wq2=ar.matrix((size_t)e*ft*ht);
        Packed wt1=ar.matrix((size_t)e*ft*ht*2);
        Packed ax=ar.matrix(rt*ht),xt=ar.matrix(rt*ht);
        Packed act=ar.matrix(rt*ft),at=ar.matrix(rt*ft);
        Packed dzq=ar.matrix(rt*ht),dzt=ar.matrix(rt*ht);
        Packed pq=ar.matrix(rt*ft*2),pt=ar.matrix(rt*ft*2);
        bf* pre=ar.get<bf>((size_t)(h<2048?rt*128:r)*2*f);float* partial=ar.get<float>((size_t)r*(h/64));
        bf* savedAct=ar.get<bf>((size_t)rt*128*f);bf* da=ar.get<bf>(h<2048?(size_t)r*f:0);
        if(!pass){if(ar.used>capacity){if(storage)cudaFree(storage);cudaMalloc(&storage,ar.used);capacity=ar.used;}continue;}
        issue<5>(1,128,0,counts,route,owner,e,rt);
        static WeightDescriptor w1Desc,w2Desc;
        w1Desc.update(w1,h,2*f*e);w2Desc.update(w2,f,h*e);
        if(h<2048){
        constexpr int bytes=PST_F*18432;
        issue<6>(dim3(ht,rt),PTHREADS,0,dy,dzq,dzt,route,owner,e,r,h,nullptr,probs);
        issue<7>(dim3(ft,e*ht),WTHREADS,0,w2,wq2,wt,f);
        if constexpr(!EARLY_X)issue<8>(dim3(ht,rt),PTHREADS,0,x,ax,xt,route,owner,e,r,h,nullptr,nullptr);
        issue<9>(4*ft*rt+2*ft*ht*e+(EARLY_X?rt*ht:0),128,bytes,dzq,wt,da,x,ax,xt,w1,weight,wt1,route,owner,e,h,f,rt,w1Desc.map,role_ratio(2*ft*ht*e+(EARLY_X?rt*ht:0),4*ft*rt+2*ft*ht*e+(EARLY_X?rt*ht:0)));
        issue<10>(dim3(4*ft,2*rt),128,bytes,ax,weight,pre,savedAct,da,route,owner,e,h,f,rt);
        issue<17>(dim3(ft,rt),PTHREADS,0,savedAct,act,at,route,owner,e,r,f,nullptr,nullptr);
        issue<11>((4*ht+2*ft)*rt,128,bytes,act,wq2,y,pre,pq,pt,route,owner,e,h,f,rt,dy,probs,partial,role_ratio(2*ft*rt,(4*ht+2*ft)*rt));
        }else{
        issue<8>(dim3(ht,rt),PTHREADS,0,x,ax,xt,route,owner,e,r,h,nullptr,nullptr);
        constexpr int widths[]={2,4,6,6,2};constexpr int nw=sizeof(widths)/sizeof(int);int start=min(widths[0],ft);
        issue<12>(dim3(ht,e*2*start),WTHREADS,0,w1,weight,wt1,h,2*start,2*ft);
        constexpr int mixedBytes=PST_F*18432;
        int last=0;for(int lo=0,panel=0,previous=0;lo<ft;panel++){
            int len=min(widths[panel%nw],ft-lo),next=min(widths[(panel+1)%nw],ft-lo-len),prev=previous;
            int blocks=len*8*rt+2*next*ht*e+len*ht*e+(PANEL_ACT?prev*rt:0);
            issue<13>(blocks,128,mixedBytes,ax,weight,pre,route,owner,e,f,h,rt,savedAct,w1,wt1,w2,wq2,wt,act,at,lo,len,next,prev,w1Desc.map,w2Desc.map,role_ratio(blocks-len*8*rt,blocks));
            last=PANEL_ACT?lo:0;lo+=len;previous=len;
        }
        
        issue<14>(dim3(ft-last,rt),PTHREADS,0,savedAct,act,at,route,owner,e,r,f,last,nullptr,nullptr);

        issue<15>(5*ht*rt,128,mixedBytes,act,wq2,y,dzq,dzt,route,owner,e,h,f,rt,dy,probs,partial,role_ratio(rt*ht,5*ht*rt));
        run_dpre(dim3(ft,rt),dzq,wt,pre,pq,pt,route,owner,e,f,h);
        }
        run_hopper<Wgrad,true>(dim3(ht,e*2*ft),pt,xt,nullptr,dw1,prev1,route,owner,e,h,0,2*f);
        run_hopper<Wgrad>(dim3(ft,e*ht),dzt,at,nullptr,dw2,prev2,route,owner,e,f,0,h);
        run_hopper<Dgrad>(dim3(ht,rt),pq,wt1,dx,nullptr,nullptr,route,owner,e,h,2*f,r);
        issue<16>((r+7)/8,256,0,partial,indice,dprob,y,dx,r,h);
    }
}
