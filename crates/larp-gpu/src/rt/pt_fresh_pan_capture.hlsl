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
uint NfPack(uint2 p) { return p.x|(p.y<<16u); }
// Exact inverse of a cyclic window over an interleaved 8x8 hierarchy.
// All ranks occur once per cycle. The low bits choose the larger cells
// first. Pixel selection inside each cell is fixed and independently scrambled.
uint2 NfUnpair(uint v){return uint2(v&1u,(v>>1u)&1u);}
uint NfPair(uint2 xy){return (xy.x&1u)|((xy.y&1u)<<1u);}
uint NfWindow(uint blocks,uint checker,uint e)
{
    // (e * 262144) mod (blocks * 2^(6-checker)). Splitting the shift
    // bounds all intermediates below 2^32 even for a 16384^2 viewport.
    uint u=((e%blocks)<<6u)%blocks;
    return ((u<<(6u+checker))%blocks)<<(6u-checker);
}
uint2 NfBlock(uint i,uint2 ext)
{
    uint v=i/ext.x;
    uint u=i-v*ext.x;
    uint y=(v+NfMix(u^0x617e087bu)%ext.y)%ext.y;
    uint x=(u+NfMix(y^0xbd3f21a9u)%ext.x)%ext.x;
    return uint2(x,y);
}
uint NfBlockInverse(uint2 p,uint2 ext)
{
    uint u=(p.x+ext.x-NfMix(p.y^0xbd3f21a9u)%ext.x)%ext.x;
    uint v=(p.y+ext.y-NfMix(u^0x617e087bu)%ext.y)%ext.y;
    return v*ext.x+u;
}
uint NfScramble(uint2 b,uint salt)
{
    return NfMix((b.x|(b.y<<16u))^salt);
}
bool NfPixel(uint2 dim,uint mode,uint e,uint i,out uint2 pixel)
{
    pixel=0u.xx;
    if(any(dim==0u)||any(dim>16384u)||i>=NF_CAP)return false;
    uint checker=(mode!=0u)?1u:0u;
    uint2 ext=(dim+7u)>>3u;
    uint blocks=ext.x*ext.y;
    uint size=blocks<<(6u-checker);
    if(i>=size)return false;
    uint rank=i+NfWindow(blocks,checker,e);
    if(rank>=size)rank-=size;
    uint layer=rank/blocks;
    uint2 b=NfBlock(rank-layer*blocks,ext);
    uint h=NfScramble(b,0x977e19e7u);
    uint j=(layer^h)&3u;
    uint k=((layer>>2u)^(h>>(2u+2u*j)))&3u;
    uint g=NfScramble(b,0x1c2f86bdu);
    uint q=(layer>>4u)^(g>>(2u*(j+4u*k)));
    uint2 p=NfUnpair(q);
    if(checker!=0u)p=uint2((q^NF_PARITY)&1u,q&1u);
    pixel=(b<<3u)+(NfUnpair(j)<<2u)+(NfUnpair(k)<<1u)+p;
    return all(pixel<dim);
}
uint NfIndex(uint2 p,uint2 dim,uint mode,uint e)
{
    uint checker=(mode!=0u)?1u:0u;
    if(checker!=0u && ((p.x^p.y^NF_PARITY)&1u)!=0u)return NF_CAP;
    uint2 ext=(dim+7u)>>3u;
    uint blocks=ext.x*ext.y;
    uint size=blocks<<(6u-checker);
    uint2 b=p>>3u;
    uint h=NfScramble(b,0x977e19e7u);
    uint j=NfPair(p>>2u);
    uint k=NfPair(p>>1u);
    uint g=NfScramble(b,0x1c2f86bdu);
    uint tail=(checker!=0u)?p.y:NfPair(p);
    uint q=(tail^(g>>(2u*(j+4u*k))))&((1u<<(2u-checker))-1u);
    uint layer=((j^h)&3u)|(((k^(h>>(2u+2u*j)))&3u)<<2u)|(q<<4u);
    uint rank=layer*blocks+NfBlockInverse(b,ext);
    uint start=NfWindow(blocks,checker,e);
    return rank>=start?rank-start:rank+size-start;
}

#endif

// Priority shift only. No sample, geometry or radiant energy is imported.
// A fully joined W epoch is required before its basis can affect scheduling.
uint NpPanAddress(uint e){return NF_META+256u+((e&1u)<<7u);}
bool NpAxis(float3 a,float3 b,float3 c,out float3 center)
{
    center=0.0f.xxx;
    float3 axis=cross(a,b);
    float sq=dot(axis,axis);
    if(!(sq>1.0e-12f && sq<1.0e8f))return false;
    center=axis*(dot(axis,c)/sq);
    float len=dot(center,center);
    return all(isfinite(center)) && len>1.0e-8f && len<1.0e5f;
}
uint2 NpPan(uint id,uint e,uint2 dim,uint mode,float4 c8,float4 c24,float3 c40,float3 neg)
{
    uint2 shift=0u.xx;
    if(WaveIsFirstLane() || id==0u)
    {
        float3 a=float3(c8.z,c24.y,c40.x);
        float3 b=float3(c8.w,c24.z,c40.y);
        float3 c=float3(c24.x,c24.w,c40.z);
        float3 forward;
        bool valid=NpAxis(a,b,c,forward) && all(isfinite(neg)) && mode==0u;
        float2 phase=0.0f.xx;
        uint state=0u;
        uint prior=e-1u;
        uint old=NpPanAddress(prior);
        uint4 oldHdr=hmCache.Load4(old);
        uint4 current=uint4(e,NfPack(dim),mode,valid?1u:0u);
        if(valid && prior>0u && all(oldHdr==uint4(prior,current.yz,1u)) &&
           all(hmCache.Load4(NpStats(prior))==uint4(NP_MAGIC,prior,prior,63u)))
        {
            float3 u=asfloat(hmCache.Load3(old+32u));
            float3 v=asfloat(hmCache.Load3(old+48u));
            float3 center=asfloat(hmCache.Load3(old+64u));
            float3 delta=neg-asfloat(hmCache.Load3(old+80u));
            float2 history=asfloat(hmCache.Load2(old+16u));
            float3 n=cross(u,v);
            float z=dot(n,forward);
            float2 scale=float2(dot(u,u),dot(v,v));
            float2 now=float2(dot(a,a),dot(b,b));
            if(dot(delta,delta)<=0.0625f && all(isfinite(history)) &&
               all(history>=0.0f) && all(history<float2(dim)) &&
               abs(z)>1.0e-8f && dot(center,forward)>0.0f &&
               all(abs(now-scale)<=0.005f*scale) && dot(a,u)>0.99f*scale.x &&
               dot(b,v)>0.99f*scale.y)
            {
                // Project the current unjittered forward direction into the
                // last basis. A fixed scene direction maps to p + change.
                float3 move=forward-center;
                float2 ndc=float2(dot(cross(v,center),move),dot(cross(center,u),move))/z;
                float2 change=ndc*float2(0.5f,-0.5f)*float2(dim);
                if(all(isfinite(change)) && all(abs(change)<=min(float2(dim)*0.08f,64.0f.xx)))
                {
                    change=select(abs(change)<0.000244140625f,0.0f.xx,change);
                    float2 sum=history+change;
                    phase=sum-floor(sum/float2(dim))*float2(dim);
                    phase=select(phase>=float2(dim),0.0f.xx,max(0.0f.xx,phase));
                    shift=uint2(floor(phase+0.5f))%dim;
                    state=1u;
                }
            }
        }
        if(id==0u)
        {
            uint outAt=NpPanAddress(e);
            hmCache.Store4(outAt,current);
            hmCache.Store2(outAt+16u,asuint(phase));
            hmCache.Store3(outAt+32u,asuint(a));
            hmCache.Store3(outAt+48u,asuint(b));
            hmCache.Store3(outAt+64u,asuint(forward));
            hmCache.Store3(outAt+80u,asuint(neg));
            hmCache.Store4(NF_META+128u,uint4(e,shift,state));
        }
    }
    return WaveReadLaneFirst(shift);
}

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
    uint2 pan=NpPan(id,e,dim,main_d[31].z,c8,c24,c40,asfloat(camera_d[12].xyz));
    uint2 pix; if(!NfPixel(dim,main_d[31].z,e,id,pix))return;
    pix=(pix+dim-pan)%dim;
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
