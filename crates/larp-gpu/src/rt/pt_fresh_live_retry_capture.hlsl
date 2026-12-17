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
    uint4 lpTag;
    float4 lpRowX,lpRowY,lpRowZ;
}
Texture2D<float4> depthTex:register(t3,space2);
Texture2D<float4> altDepthTex:register(t5,space2);
Texture2D<float4> gbufNormRoughTex:register(t6,space2);
Buffer<float4> noiseBuf:register(t8,space2);
#include "math.hlsli"
// W always verifies the original native context. Only PT uses these rows.
struct LpPose {
    uint kind;
    float4 c8;
    float4 c24;
    float3 c40;
    float3 neg;
};
bool LpFinite(float4 v) {
    return all((asuint(v)&0x7f800000u)!=0x7f800000u);
}
bool LpNearAxis(float3 a,float3 b,float aa,float bb) {
    float d=dot(a,b);
    return d>0.0f && d*d>(0.95f*0.95f)*aa*bb;
}
// 0 raster, 1 pose only, 2 disabled, 3 unsuitable, 4 failed registration.
uint LpDecode(uint4 tag,float4 rowX,float4 rowY,float4 rowZ,float3 nativeNeg,
             float4 c8,float4 c24,float3 c40,float4 c68,bool alt,out LpPose pose) {
    pose=(LpPose)0;
    if(all(tag==0u))return 2u;
    if(alt || tag.x!=0x3156504cu || (tag.w!=1u && tag.w!=2u)
        || any(tag.yz<1u) || any(tag.yz>16384u) || any(float2(tag.yz)!=c68.xy)
        || !LpFinite(c68) || any(abs(c68.xy*c68.zw-1.0f)>0.001f))return 3u;
    if(!LpFinite(rowX)||!LpFinite(rowY)||!LpFinite(rowZ)||!LpFinite(float4(nativeNeg,0))
        || !LpFinite(c8) || !LpFinite(c24) || !LpFinite(float4(c40,0)))return 4u;
    float3 a=float3(rowX.x,rowY.x,rowZ.x);
    float3 b=float3(rowX.y,rowY.y,rowZ.y);
    float3 c=float3(rowX.z,rowY.z,rowZ.z);
    float3 neg=float3(rowX.w,rowY.w,rowZ.w);
    float3 u=float3(c8.z,c24.y,c40.x);
    float3 v=float3(c8.w,c24.z,c40.y);
    float3 w=float3(c24.x,c24.w,c40.z);
    float3 d=neg-nativeNeg;
    float aa=dot(a,a),bb=dot(b,b),cc=dot(c,c);
    float uu=dot(u,u),vv=dot(v,v),ww=dot(w,w);
    // Squared lens lengths. Native lens permits 8e-5 relative.
    if(!(dot(d,d)<16.0f && aa>1.0e-8f && bb>1.0e-8f && aa<1.0e6f && bb<1.0e6f
         && abs(aa-uu)<=0.00016f*uu && abs(bb-vv)<=0.00016f*vv
         && abs(cc-1.0f)<0.002f && abs(ww-1.0f)<0.002f
         && LpNearAxis(a,u,aa,uu) && LpNearAxis(b,v,bb,vv) && LpNearAxis(c,w,cc,ww)))return 4u;
    float ab=dot(a,b),ac=dot(a,c),bc=dot(b,c);
    float2 lim=(tag.w==1u?1.0002f*c68.zw:0.0f.xx);
    if(ab*ab>0.00000025f*aa*bb || dot(cross(a,b),c)>=0.0f
       || abs(ac)>aa*lim.x+0.00051f*sqrt(aa)
       || abs(bc)>bb*lim.y+0.00051f*sqrt(bb))return 4u;
    pose.kind=tag.w;
    pose.neg=neg;
    pose.c8=float4(c8.xy,rowX.xy);
    pose.c24=float4(rowX.z,rowY.xyz);
    pose.c40=rowZ.xyz;
    return tag.w-1u;
}
float3 LpPosition(LpPose pose,float2 ndc,float depth) {
    return reconstruct_ray(ndc,pose.c8,pose.c24,pose.c40)*depth;
}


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
    if(any(dim==0u)||any(dim>16384u))return false;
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

// Private receiver scheduling. The three arrays occupy disjoint regions of
// retired diagnostic scratch in fresh mode. No queue ABI or guard changes.
static const uint NU_DWORDS=3904u;
uint NuBank(uint e){return NF_META+1024u+(e%3u)*(4u*NU_DWORDS);}
uint NuHeader(uint e){return NF_META+512u+(e%3u)*80u;}
uint2 NuShape(uint2 dim)
{
    uint2 shape=uint2(4,4);
    [unroll] for(uint j=0u;j<4u;++j) {
        uint2 span=1u.xx<<shape;
        uint2 ext=(dim+span-1u)>>shape;
        if(ext.x*ext.y>NU_DWORDS) shape+=((j&1u)==0u?uint2(1,0):uint2(0,1));
    }
    return shape;
}
bool NuGrid(uint2 dim,out uint2 shape,out uint width)
{
    shape=NuShape(dim);
    uint2 span=1u.xx<<shape;
    uint2 ext=(dim+span-1u)>>shape;
    width=ext.x;
    return all(ext>0u) && ext.x*ext.y<=NU_DWORDS;
}
uint NuSize(uint2 dim,uint m)
{
    uint2 ext=(dim+7u)>>3u;
    return (ext.x*ext.y)<<(6u-m);
}
uint NuOffset(uint windows,uint j)
{
    return (windows==2u?1u:((j+1u)*windows)/3u)<<18u;
}
uint NuSalt(uint e,uint j)
{
    return NfMix(e^(j==0u?0xf6295891u:0x359df9b3u))&(NF_CAP-1u);
}
// This runs only in the existing camera predictor, before making a fresh
// random direction. Each physical ticket is the sole owner of every offer.
bool NuPrevious(uint e,uint2 dim,uint mode,float3 neg,float3 a,float3 b,float3 c)
{
    if(e==0u)return false;
    uint h=NuHeader(e);
    if(any(hmCache.Load4(h)!=uint4(e,NfPack(dim),mode,1u)))return false;
    if(any(hmCache.Load4(NpStats(e))!=uint4(NP_MAGIC,e,e,63u)))return false;
    float3 d=neg-asfloat(hmCache.Load3(h+16u));
    float3 da=a-asfloat(hmCache.Load3(h+32u));
    float3 db=b-asfloat(hmCache.Load3(h+48u));
    float3 dc=c-asfloat(hmCache.Load3(h+64u));
    return dot(d,d)<=0.25f && dot(da,da)<=0.0025f*dot(a,a)
        && dot(db,db)<=0.0025f*dot(b,b) && dot(dc,dc)<=0.0025f*dot(c,c);
}
bool NuHistory(uint id,uint e,uint2 dim,uint mode,float4 c8,float4 c24,float3 c40,float3 neg)
{
    uint valid=0u;
    if(WaveIsFirstLane() || id==0u)
    {
        float3 a=float3(c8.z,c24.y,c40.x),b=float3(c8.w,c24.z,c40.y),c=float3(c24.x,c24.w,c40.z);
        bool ok=all(isfinite(neg)) && dot(a,a)>1.0e-8f && dot(b,b)>1.0e-8f && dot(c,c)>1.0e-8f;
        if(id==0u)
        {
            uint h=NuHeader(e);
            hmCache.Store4(h,uint4(e,NfPack(dim),mode,ok?1u:0u));
            hmCache.Store3(h+16u,asuint(neg));
            hmCache.Store3(h+32u,asuint(a));
            hmCache.Store3(h+48u,asuint(b));
            hmCache.Store3(h+64u,asuint(c));
        }
        if(ok && e>2u) valid=(NuPrevious(e-1u,dim,mode,neg,a,b,c)
                             && NuPrevious(e-2u,dim,mode,neg,a,b,c))?1u:0u;
    }
    return WaveReadLaneFirst(valid)!=0u;
}
uint2 NuScore(uint frame,uint cell,uint samples)
{
    uint packed=hmCache.Load(NuBank(frame)+4u*cell);
    uint need=packed&1023u,selected=(packed>>10u)&1023u,paths=packed>>20u;
    if(paths>selected || selected>need || need>samples)return 0u.xx;
    // A Beta(3,1) prior shrinks noisy per-tile success rates. This is
    // scheduling only. Neither radiance nor the new receiver seed is used.
    return uint2(need*(paths+3u),selected+4u);
}
bool NuPrefer(uint2 cur,uint2 alt,uint gap)
{
    if(cur.y==0u || alt.y==0u)return false;
    return alt.x*cur.y>(cur.x+gap*cur.y)*alt.y;
}
bool NuPick(uint id,uint e,uint2 dim,uint mode,float4 c8,float4 c24,float3 c40,float3 neg,out uint2 pixel,out bool pickedOther)
{
    pickedOther=false;
    uint m=(mode!=0u)?1u:0u,size=NuSize(dim,m),windows=size>>18u;
    bool ok=NfPixel(dim,mode,e,id,pixel);
    if(windows<2u)return ok;
    if(id<NU_DWORDS)hmCache.Store(NuBank(e)+id*4u,0u);
    if(!NuHistory(id,e,dim,mode,c8,c24,c40,neg) || !ok)return ok;
    uint2 shape;uint width;
    if(!NuGrid(dim,shape,width))return ok;
    uint2 ext=(dim+7u)>>3u;
    uint a=NfWindow(2u*ext.x*ext.y,m,e)+id;
    if(a>=2u*size)a-=2u*size;
    uint turn=(a>=size)?1u:0u;
    if((((a-turn*size)>>6u)^turn)%2u==0u)return ok;
    uint cell=(pixel.y>>shape.y)*width+(pixel.x>>shape.x);
    uint samples=1u<<min(9u,shape.x+shape.y-m);
    uint2 current=NuScore(e-1u,cell,samples),older=NuScore(e-2u,cell,samples);
    uint gap=(3u*samples)>>6u;
    [loop] for(uint j=0u;j<min(windows-1u,2u);++j)
    {
        uint i=NuOffset(windows,j)+(id^NuSalt(e,j));
        uint2 other;
        if(!NfPixel(dim,mode,e,i,other))continue;
        uint alternate=(other.y>>shape.y)*width+(other.x>>shape.x);
        uint2 p=NuScore(e-1u,alternate,samples),q=NuScore(e-2u,alternate,samples);
        if(NuPrefer(current,p,gap) && NuPrefer(older,q,gap))
        {
            current=p;older=q;pixel=other;pickedOther=true;
        }
    }
    return true;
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
            // The same exclusive epoch owner publishes all four rows, including disabled.
            hmCache.Store4(NP_RAW+128u,lpTag);
            hmCache.Store4(NP_RAW+144u,asuint(lpRowX));
            hmCache.Store4(NP_RAW+160u,asuint(lpRowY));
            hmCache.Store4(NP_RAW+176u,asuint(lpRowZ));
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
    uint2 firstPixel; bool pickedOther;
    if(!NuPick(id,e,dim,main_d[31].z,c8,c24,c40,asfloat(camera_d[12].xyz),firstPixel,pickedOther))return;
    [loop] for(uint attempt=0u;attempt<2u;++attempt)
    {
    uint2 pix=firstPixel;
    [branch] if(attempt!=0u)
    {
        uint windows=NuSize(dim,(main_d[31].z!=0u)?1u:0u)>>18u;
        if(windows<2u)return;
        // NuTicket in G inverts both offers to the same unique physical id.
        uint rank=pickedOther?id:NuOffset(windows,0u)+(id^NuSalt(e,0u));
        if(!NfPixel(dim,main_d[31].z,e,rank,pix) || all(pix==firstPixel))return;
    }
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
    if(depth==0.0f)continue;
    float raw=depthTex.Load(int3(fullPix,0)).x;
    float other=abs(altDepthTex.Load(int3(fullPix,0)).x);
    float fullDepth=alt?other:raw;
    float z=c8.x/((c8.y+1.0f)-fullDepth);
    float3 x=dir*z;
    LpPose lpPose;
    LpDecode(lpTag,lpRowX,lpRowY,lpRowZ,asfloat(camera_d[12].xyz),c8,c24,c40,c68,alt,lpPose);
    if(lpPose.kind!=0u)x=LpPosition(lpPose,ndc,z);
    float4 nr=gbufNormRoughTex.Load(int3(pix,0));
    if(!isfinite(depth)||depth==0 || !all(isfinite(x)) || !isfinite(z) || z<=0
        || !all(isfinite(nr)) || any(nr.xyz<0.0f) || any(nr.xyz>1.0f))return;
    float3 n=decode_oct24(nr.xyz);
    if(!all(isfinite(n)))return;
    if(!(dot(n,-x)>0.0f))continue;
    uint noiseIdx=(pix.x&127u)|((pix.y<<7u)&16256u)|((f<<14u)&114688u);
    uint noise=asuint(noiseBuf[noiseIdx].x);

    uint4 dirSeed=NpDirection(pix,n,noise,e,f,0u);
    if(!(dot(n,asfloat(dirSeed.xyz))>0.0f))return;
    // Write once per unique receiver. A duplicate dispatch invalidates
    // the entire header at W, so no duplicate payload can be admitted.
    hmCache.Store4(dst,uint4(e,NfPack(pix),dirSeed.w,f));
    hmCache.Store4(dst+16u,asuint(float4(x,z)));
    hmCache.Store4(dst+32u,uint4(asuint(n),asuint(fullDepth)));
    hmCache.Store4(dst+48u,uint4(dirSeed.xyz,noise));
    return;
    }
}
