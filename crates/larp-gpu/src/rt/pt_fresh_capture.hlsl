#include "shared.hlsli"
#include "rng.hlsli"
RWByteAddressBuffer hmCache:register(u247,space1);
ByteAddressBuffer camBuf:register(t128,space1);
cbuffer Main:register(b128,space1) { uint4 main_d[32]; }
cbuffer Camera:register(b130,space1) { uint4 camera_d[13]; }
cbuffer Options:register(b247,space1)
{
    uint npBias;          // Exact SRV byte bias from host, 0,4,8,12
    uint npHostFrame;     // Diagnostic recording frame
    uint npSource;        // Hashed header+GI descriptor pair
    uint npArmed;         // Host admits all descriptor types and lengths
}
Texture2D<float4> depthTex:register(t3,space2);
Texture2D<float4> altDepthTex:register(t5,space2);
Texture2D<float4> gbufNormRoughTex:register(t6,space2);
Buffer<float4> noiseBuf:register(t8,space2);
#include "math.hlsli"

uint4 NpDirection(uint2 pix,float3 n,uint noise,uint e,uint f,uint cls)
{
    uint spatial=pjMix((pix.x|(pix.y<<16u))^pjMix(noise+cls*0x27d4eb2du));
    uint seed=pjMix(spatial+e*0x9e3779b9u+f*0x85ebca6au);
    PtPathReservoir path=PtResEmpty();
    path.replaySeed=seed;
    path.replayIndex=0u;
    PtPathRng rng=PtResShadingRng(path);
    float2 u1=pjRandomPair(rng);
    return uint4(asuint(pjCos(n,u1)),seed);
}
#define NF_PARITY 0u
#ifndef NF_SCHEDULE
#define NF_SCHEDULE
// Receiver ticketing is injective for the chosen subset. Each low-18-bit
// lane selects one of the full-resolution ranks behind it each epoch.
static const uint NF_CAP=262144u;
static const uint NF_QUEUE=0x0d600600u;
static const uint NF_INPUT=NF_QUEUE+0x02420000u;
static const uint NF_HEADER=NF_QUEUE+0x02414200u;
static const uint NF_META=NF_HEADER+512u;
static const uint NF_MAGIC=0x3152504eu;
uint NfMix(uint x)
{
    x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;
    return x^(x>>16u);
}
uint NfRotate(uint row,uint e,uint width)
{
    return NfMix(row^NfMix(e+0x1024dd31u))%width;
}
uint NfPack(uint2 p) { return p.x|(p.y<<16u); }
bool NfPixel(uint2 dim,uint mode,uint e,uint i,out uint2 pixel)
{
    pixel=0u.xx;
    if(any(dim==0u)||any(dim>16384u)||i>=NF_CAP)return false;
    uint checker=(mode!=0u)?1u:0u;
    uint width=(dim.x+checker)>>checker;
    uint size=width*dim.y;
    if(i>=size)return false;
    uint count=1u+((size-1u-i)>>18u);
    uint layer=NfMix(i^NfMix(e+0xc6b43d75u))%count;
    uint rank=i+(layer<<18u);
    uint y=rank/width;
    uint col=rank-y*width;
    uint x=(col+width-NfRotate(y,e,width))%width;
    // Tile-aligned checker hypothesis. Any mismatch in G is rejected by
    // exact pixel, stored seed, ray and current hit validation.
    pixel=uint2((x<<checker)+(checker&(y^NF_PARITY)),y);
    return all(pixel<dim);
}
uint NfIndex(uint2 p,uint2 dim,uint mode,uint e)
{
    uint checker=(mode!=0u)?1u:0u;
    uint width=(dim.x+checker)>>checker;
    uint col=((p.x>>checker)+NfRotate(p.y,e,width))%width;
    return (p.y*width+col)&(NF_CAP-1u);
}
#endif

[numthreads(64,1,1)]
void Capture(uint id:SV_DispatchThreadID)
{
    if(id>=NF_CAP || npArmed!=NP_MAGIC || npBias>12u || (npBias&3u)!=0u)return;
    uint dst=NF_INPUT+64u*id;
    hmCache.Store(dst,0u);
    uint prev=hmCache.Load(NP_CAMERA+12u);
    if(prev==0u || prev>=0x7ffffffeu)return;
    uint e=prev+1u;
    if(id==0u)
    {
        uint prior;
        hmCache.InterlockedCompareExchange(NP_RAW,0u,e,prior);
        if(prior!=0u)
        {
            uint ignored;
            hmCache.InterlockedOr(NP_RAW+8u,1u,ignored);
        }
        else
        {
            hmCache.Store3(NP_RAW+4u,uint3(e,0u,prev));
            hmCache.Store4(NP_RAW+16u,uint4(main_d[2].z,main_d[31].z,main_d[20].y&1u,npHostFrame));
            hmCache.Store4(NP_RAW+32u,uint4(camera_d[12].xyz,npSource));
            hmCache.Store4(NP_RAW+48u,main_d[1]);
            hmCache.Store4(NP_RAW+64u,camBuf.Load4(npBias+8u));
            hmCache.Store4(NP_RAW+80u,camBuf.Load4(npBias+24u));
            hmCache.Store4(NP_RAW+96u,uint4(camBuf.Load3(npBias+40u),0u));
            hmCache.Store4(NP_RAW+112u,camBuf.Load4(npBias+68u));
        }
    }
    float4 screen=asfloat(main_d[1]);
    if(!all(isfinite(screen)) || any(screen.xy<1.0f) || any(screen.xy>16384.0f)
        || any(floor(screen.xy)!=screen.xy) || any(screen.zw<=0.0f))return;
    float4 c8=asfloat(camBuf.Load4(npBias+8u));
    float4 c24=asfloat(camBuf.Load4(npBias+24u));
    float3 c40=asfloat(camBuf.Load3(npBias+40u));
    float4 c68=asfloat(camBuf.Load4(npBias+68u));
    if(!all(isfinite(c8)) || !all(isfinite(c24)) || !all(isfinite(c40)) || !all(isfinite(c68))
       || any(c68.xy<1.0f) || any(c68.xy>16384.0f) || any(c68.zw<=0.0f))return;
    uint2 dim=uint2(screen.xy);
    uint f=main_d[2].z;
    uint2 pix; if(!NfPixel(dim,main_d[31].z,e,id,pix))return;
    uint2 dz,da,dn;
    depthTex.GetDimensions(dz.x,dz.y);
    altDepthTex.GetDimensions(da.x,da.y);
    gbufNormRoughTex.GetDimensions(dn.x,dn.y);
    uint count;noiseBuf.GetDimensions(count);
    if(any(pix>=dz)||any(pix>=dn)||count<131072u)return;
    float2 uv=saturate((float2(pix)+0.5f)*screen.zw);
    uint2 fullPix=uint2(c68.xy*uv);
    if(any(fullPix>=dz)||any(fullPix>=da))return;
    float2 ndc=float2(mad(c68.z+c68.z,(float)fullPix.x+0.5f,-1.0f),
                      mad(-(c68.w+c68.w),(float)fullPix.y+0.5f,1.0f));
    float3 dir=reconstruct_ray(ndc,c8,c24,c40);
    bool alt=(main_d[20].y&1u)!=0u;
    float depth=depthTex.Load(int3(pix,0)).x;
    float raw=depthTex.Load(int3(fullPix,0)).x;
    float other=abs(altDepthTex.Load(int3(fullPix,0)).x);
    float fullDepth=alt?other:raw;
    float z=c8.x/((c8.y+1.0f)-fullDepth);
    float3 x=dir*z;
    float4 nr=gbufNormRoughTex.Load(int3(pix,0));
    if(!isfinite(depth)||depth==0 || !all(isfinite(x)) || !isfinite(z) || z<=0
        || !all(isfinite(nr)) || any(nr.xyz<0.0f) || any(nr.xyz>1.0f))return;
    float3 n=decode_oct24(nr.xyz);
    if(!all(isfinite(n)))return;
    uint noiseIdx=(pix.x&127u)|((pix.y<<7u)&16256u)|((f<<14u)&114688u);
    uint noise=asuint(noiseBuf[noiseIdx].x);

    if(!(dot(n,-x)>0.0f))return;
    uint4 dirSeed=NpDirection(pix,n,noise,e,f,0u);
    if(!(dot(n,asfloat(dirSeed.xyz))>0.0f))return;
    // Write once per unique receiver. A duplicate dispatch invalidates
    // the entire header at W, so no duplicate payload can be admitted.
    hmCache.Store4(dst,uint4(e,NfPack(pix),dirSeed.w,f));
    hmCache.Store4(dst+16u,asuint(float4(x,z)));
    hmCache.Store4(dst+32u,uint4(asuint(n),asuint(fullDepth)));
    hmCache.Store4(dst+48u,uint4(dirSeed.xyz,noise));
}
