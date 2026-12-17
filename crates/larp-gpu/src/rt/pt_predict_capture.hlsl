// Independent private dispatch directly after cb6a, exactly one group.
// This stage does not trace, resolve a material, or change any guest UAV.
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
groupshared uint acquired;
[numthreads(256,1,1)]
void Capture(uint id:SV_GroupIndex,uint3 group:SV_GroupID)
{
    if(any(group!=0u) || npArmed!=NP_MAGIC || npBias>12u || (npBias&3u)!=0u)return;
    uint prev=hmCache.Load(NP_CAMERA+12u);
    if(prev==0u || prev>=0x7ffffffeu)return;
    uint e=prev+1u;
    if(id==0u)
    {
        uint prior;
        hmCache.InterlockedCompareExchange(NP_RAW,0u,e,prior);
        acquired=prior==0u?1u:0u;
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
    GroupMemoryBarrierWithGroupSync();
    if(acquired==0u)return;
    uint dst=NP_DATA+id*NP_STRIDE;
    hmCache.Store(dst+12u,0u);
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
    uint2 pix=NpPixel(id,dim,f);
    if(any(pix>=dim))return;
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
    uint4 opaque=NpDirection(pix,n,noise,e,f,0u);
    uint4 sss=NpDirection(pix,n,noise,e,f,2u);
    hmCache.Store4(dst,uint4(pix,noise,e));
    hmCache.Store4(dst+16u,uint4(fullPix,asuint(raw),asuint(other)));
    hmCache.Store4(dst+32u,asuint(float4(x,z)));
    hmCache.Store4(dst+48u,asuint(float4(n,depth)));
    hmCache.Store4(dst+64u,opaque);
    hmCache.Store4(dst+80u,sss);
    hmCache.Store4(dst+96u,asuint(nr));
    hmCache.Store4(dst+112u,uint4(asuint(fullDepth),noiseIdx,0u,0u));
}
