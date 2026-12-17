// All three entry modes use the full cache base. The four existing
// helpers and secondary materials still receive the original tail pointer.
static const uint NT_A=0x0d600600u;
static const uint NT_B=0x10b20600u;
static uint NT_BASE; // Thread-private value selected only by dispatch row 0 or 1.
ByteAddressBuffer records:register(t246,space1);
// NT_TAG is a quiet NaN. A freshly recorded ray has a finite direction.
static const uint NT_TAG=0x7fc2b733u;
static const uint NT_MAGIC=0x32524d44u;
// Private kernel replacing v4 Revalidate for this pack only.
// Each scheduled slot can retry after proving a receiver crossing. Prior requests are disabled.
// Producer and consumer shared hit contract. All positions use the current
// main camera origin. The hit fields are the actual committed DXR values.
#ifndef NR_RECORDS
#define NR_RECORDS
static const uint NR_CAP=262144;
static const uint NR_RECORD_COUNT=16384;
static const uint NR_MAX_ROWS=3072;
static const uint NR_MAX_RAYS=128;
static const uint NR_ROWS=0x004000;
static const uint NR_COUNTS=0x404000;
static const uint NR_LANES=0x414000;
static const uint NR_HITS=0xC14000;
static const uint NR_RESULTS=0x1C14000;
static const uint NR_STATS=0x2414000;
static const uint NR_CAPTURE=0x2414040;
static const uint NR_CAMERA=0x2414050;
static const uint NR_PAIR=0x2414060;
static const uint NR_PENDING=0x2420000;
static const uint NR_CLAIMS=0x3420000;
static const uint NR_BYTES=0x3520000;

struct NrHit
{
    uint4 ids;   // instance contribution + geometry, primitive, instance, geometry
    float4 uvtd; // DXR barycentrics X,Y, RayT, camera distance to primary origin
    float3 origin;
    uint flags;  // 0 valid, 1 front face, 8..31 InstanceID
    float3 wi;
    uint key;
};
bool NrValid(NrHit h)
{
    return (h.flags&3u)==3u && h.ids.w<=h.ids.x
        && all(h.ids<=uint4(0xffffff,131071,32767,1023))
        && all(isfinite(h.origin)) && all(isfinite(h.wi))
        && all(isfinite(h.uvtd)) && all(h.uvtd>=0.0f)
        && h.uvtd.x+h.uvtd.y<=1.00001f && abs(dot(h.wi,h.wi)-1.0f)<=0.005f
        && h.uvtd.z>0.0f && h.uvtd.z<65504.0f;
}
NrHit NrMake(uint contribution,uint instanceId,uint instanceIndex,uint geometry,
             uint primitive,float2 bary,bool front,float travel,float3 origin,
             float3 direction,uint callerKey)
{
    NrHit h;
    h.ids=uint4(contribution+geometry,primitive,instanceIndex,geometry);
    h.uvtd=float4(bary,travel,length(origin));
    h.origin=origin;
    h.flags=1u|(front?2u:0u)|(instanceId<<8u);
    h.wi=direction;
    h.key=callerKey;
    return h;
}
#endif

RWByteAddressBuffer queue:register(u247,space1);
RaytracingAccelerationStructure nearScene:register(t249,space1);
cbuffer Relocation:register(b247,space1)
{
    uint nrCount;
    uint nrRecordBias;
    uint nrRecords;
    uint nrEpoch;
}
// Three non-overlapping regions of the original 8 MiB lane area.
// Publication allocates a page only on the first lane of a 32-hit group.
// The Revalidate->Classify UAV barrier completes the entire directory.
static const uint NS_RANK=NR_LANES;
static const uint NS_MAP=NR_LANES+0x100000;
static const uint NS_TICKETS=NR_LANES+0x500000;
static const uint NS_COUNT=NR_PAIR+16u;
static const uint NS_PAGE_CAP=24576u;
static const uint NS_LIMIT=98304u;
static const uint NS_ROW_DIRECTORY=NR_ROWS+0x200000u;
static const uint NS_ROW_BODY=NR_ROWS+0x300000u;

uint NsAddress(uint tag,uint attempt)
{
    uint x=tag;
    x^=x>>16u; x*=0x7feb352du;
    x^=x>>15u; x*=0x846ca68bu; x^=x>>16u;
    return NS_MAP+8u*((x+attempt)&524287u);
}
void NsClear(uint i)
{
    // Invalidate every directory key and every ticket including unused rows.
    queue.Store4(NT_BASE+NS_MAP+16u*i,0u.xxxx);
    queue.Store(NT_BASE+NS_ROW_DIRECTORY+4u*i,0u);
    queue.Store3(NT_BASE+NS_TICKETS+12u*i,uint3(NR_CAP,NR_CAP,NR_CAP));
    if(i==0u) queue.Store(NT_BASE+NS_COUNT,0u);
}
void NsReserve(uint i,uint r)
{
    uint rank;
    queue.InterlockedAdd(NT_BASE+NR_COUNTS+4u*r,1u,rank);
    queue.Store(NT_BASE+NS_RANK+4u*i,rank);
    if(rank>=NS_LIMIT || (rank&31u)!=0u) return;
    uint tag=1u+r+((rank>>5u)<<14u);
    [loop] for(uint j=0u;j<16u;++j)
    {
        uint addr=NsAddress(tag,j);
        uint prev;
        queue.InterlockedCompareExchange(NT_BASE+addr,0u,tag,prev);
        if(prev!=0u) continue;
        uint page;
        queue.InterlockedAdd(NT_BASE+NS_COUNT,1u,page);
        queue.Store(NT_BASE+addr+4u,page);
        return;
    }
}
uint NsLocate(uint r,uint rank)
{
    uint tag=1u+r+((rank>>5u)<<14u);
    [loop] for(uint j=0u;j<16u;++j)
    {
        uint2 pair=queue.Load2(NT_BASE+NsAddress(tag,j));
        if(pair.x==tag) return pair.y;
        if(pair.x==0u) break;
    }
    return NS_PAGE_CAP;
}
void NtOverflow(uint word) {
    uint prev;
    queue.InterlockedAdd(NT_A+0x02414200u+((nrEpoch&1u)<<8u)+word*4u,1u,prev);
}
void NsClassify(uint i,uint r,uint key)
{
    uint lane=queue.Load(NT_BASE+NS_RANK+4u*i);
    uint count=queue.Load(NT_BASE+NR_COUNTS+4u*r);
    uint old;
    if (lane>=NS_LIMIT || lane>=count)
    {
        NtOverflow(30u);
        
        return;
    }
    uint page=NsLocate(r,lane);
    if(page>=NS_PAGE_CAP)
    {
        NtOverflow(30u);
        
        return;
    }
    queue.Store(NT_BASE+NS_TICKETS+4u*(32u*page+(lane&31u)),i);
    if ((lane&31u)==0u)
    {
        uint row;
        queue.InterlockedAdd(NT_BASE+16u*key+12u,1u,row);
        if(row>=NR_MAX_ROWS)
        {
            NtOverflow(31u);
            
            return;
        }
        uint last=min(31u,count-lane-1u);
        // Top three bits cover the final four-lane group. Its unused
        // suffix still fails the cleared ticket < NR_CAP check.
        uint info=r|(page<<14u)|((last>>2u)<<29u);
        // The first 512 entries never touch the directory. Each further
        // group of 10 chooses one page from its own unique row leaders.
        uint rowAt;
        [branch] if(row<512u)
        {
            rowAt=NR_ROWS+4u*(key*512u+row);
        }
        else
        {
            uint relative=row-512u;
            uint chunk=relative/10u;
            uint part=relative-10u*chunk;
            uint prior;
            queue.InterlockedCompareExchange(NT_BASE+NS_ROW_DIRECTORY+4u*(key*256u+chunk),0u,page+1u,prior);
            uint owner=(prior==0u)?page:prior-1u;
            if(owner>=NS_PAGE_CAP) {NtOverflow(31u);return;}
            rowAt=NS_ROW_BODY+4u*(owner*10u+part);
        }
        queue.Store(NT_BASE+rowAt,info);
        queue.InterlockedMax(NT_BASE+16u*key,row+1u,old);
        
    }
    
}

#include "rng.hlsli"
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
// Two banks occupy only the retired claim array. No previously computed
// radiance, ray or material is imported. The stamp selects a random stream.
static const uint NF_TILE_CAP=131072u;
bool NfTileAddress(uint2 pixel,uint2 dim,uint epoch,out uint relative)
{
    relative=0u;
    if(!epoch || epoch>=0x80000000u || any(dim<1u) || any(dim>16384u) || any(pixel>=dim))return false;
    uint2 tiles=(dim+15u)>>4u;
    if(tiles.x*tiles.y>NF_TILE_CAP)return false;
    uint cell=(pixel.y>>4u)*tiles.x+(pixel.x>>4u);
    relative=NR_CLAIMS+4u*(cell+(epoch&1u)*NF_TILE_CAP);
    return true;
}

void Note(uint k)
{
    uint old;
    
}

// A backface of the exact camera triangle can be an exit from a buried raster sample.
// The first inward hit must lie ahead of the raster point. Keep ambiguous contacts.
bool PraReceiver(float3 x,uint4 identity,uint instance)
{
    float r=length(x);
    float eps=clamp(0.0005f*r,0.002f,0.012f);
    if (!(r>0.025f && r+eps<64.0f) || !all(isfinite(x))) return false;
    RayDesc c={0.0f.xxx,0.0001f,x/r,r+eps};
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> eye;
    eye.TraceRayInline(nearScene,RAY_FLAG_NONE,0xc0u,c);
    [loop] while(eye.Proceed()) { eye.Abort();return false; }
    if(eye.CommittedStatus()!=COMMITTED_TRIANGLE_HIT)return false;
    float delta=eye.CommittedRayT()-r;
    if(!eye.CommittedTriangleFrontFace() || !(delta>=-eps && delta<0.0f))return false;
    uint4 check=uint4(eye.CommittedInstanceIndex(),eye.CommittedGeometryIndex(),
                      eye.CommittedPrimitiveIndex(),eye.CommittedInstanceContributionToHitGroupIndex());
    return all(check==identity) && eye.CommittedInstanceID()==instance;
}

// Alternate-ray diagnostics use the already cleared quiet NpStats bank.
static const uint NC_ALT=0x7fc24032u;  // impossible as a positive finite A depth
static const uint NC_MAGIC=0x3141434eu; // NCA1
static const uint NC_PAD=0x40040000u;
static const uint NC_SECOND=0x80040000u;

uint NcAt() {return 0x02414200u+((nrEpoch&1u)<<8u);}
struct PtProjection
{
    float3 invX;
    float3 invY;
    float3 invZ;
};

bool ptMakeProjection(float4 cam8, float4 cam24, float3 cam40, out PtProjection p)
{
    float3 a = float3(cam8.z, cam24.y, cam40.x);
    float3 b = float3(cam8.w, cam24.z, cam40.y);
    float3 c = float3(cam24.x, cam24.w, cam40.z);
    float3 bc = cross(b, c);
    float det = dot(a, bc);
    p = (PtProjection)0;
    if (!isfinite(det) || abs(det) < 1.0e-10f)
        return false;
    p.invX = bc / det;
    p.invY = cross(c, a) / det;
    p.invZ = cross(a, b) / det;
    return true;
}

bool ptHitUV(PtProjection p, float3 hitRel, out float2 uv, out float z)
{
    z = dot(p.invZ, hitRel);
    uv = 0;
    if (!(z > 0.0f) || !isfinite(z))
        return false;
    float2 ndc = float2(dot(p.invX, hitRel), dot(p.invY, hitRel)) / z;
    uv = ndc * float2(0.5f, -0.5f) + 0.5f;
    return all(uv >= 0.0f) && all(uv < 1.0f);
}

float3 HmUnpackN(uint v)
{
    float2 uv = float2(v & 65535u,v >> 16u) * (2.0f/65535.0f) - 1.0f;
    float3 n = float3(uv,1.0f - abs(uv.x) - abs(uv.y));
    n.xy += saturate(-n.z) * select(uv < 0.0f, 1.0f.xx, -1.0f.xx);
    return normalize(n);
}
float3 HmDecode8(uint e)
{
    return HmUnpackN(((e & 255u) * 257u) | (((e >> 8u) * 257u) << 16u));
}
bool pePositive(float x)
{
    return (asuint(x) & 0x7f800000u) != 0x7f800000u && x > 0.0f;
}
static const uint PJ_LIMIT=4u;
static const uint PJ_CAP = 2097152u;
static const uint PJ_HEADER = 0x01600400u;
static const uint PJ_BODY = PJ_HEADER+256u;
uint pjBody(uint lane, uint2 dim, uint2 pixel) {
    uint tile = (pixel.x>>1) + ((dim.x+1u)>>1) * (pixel.y>>1);
    return PJ_BODY + (lane*PJ_CAP+tile)*24u;
}
struct PjInput {
    uint seed;
    float w;
    uint count;
    uint age;
};
bool pjValid(PjInput r) {
    return r.count>0 && r.count<=PJ_LIMIT && r.age<PJ_LIMIT &&
           r.w>0.0f && r.w<64.0f && isfinite(r.w);
}
bool pjReproject(uint2 pixel, uint cls, uint lane,uint2 dim, uint mode, float3 camNeg,
                 float3 x, float3 n, out PjInput incoming) {
    incoming=(PjInput)0;
    // Independent age phase per current tile, regardless of the path winner.
    // Reprojection into another tile still obeys the hard age cap below.
    uint tileId=(pixel.x>>1u)|((pixel.y>>1u)<<16u);
    uint phase=pjMix(tileId^0x68bc21ebu^(cls*0x27d4eb2du));
    if((nrEpoch+phase)%PJ_LIMIT==0u) return false;
    uint a=PJ_HEADER+lane*64u;
    uint4 header=queue.Load4(a);
    if(nrEpoch<2u || header.x!=nrEpoch-1u || header.y!=(dim.x|(dim.y<<16u)) ||
       header.w!=mode) return false;

    float4 h1=asfloat(queue.Load4(a+16u)),h2=asfloat(queue.Load4(a+32u)),
           h3=asfloat(queue.Load4(a+48u));
    float3 delta=h1.xyz-camNeg;
    if (!all(isfinite(delta)) || dot(delta,delta)>9.0f) return false;
    PtProjection old;
    if (!ptMakeProjection(float4(0,0,h1.w,h2.x),float4(h2.yzw,h3.x),h3.yzw,old)) return false;
    float2 uv;
    float projectedZ;
    if (!ptHitUV(old,x+delta,uv,projectedZ)) return false;
    uint2 previous=min((uint2)(uv*float2(dim)),dim-1u);
    uint at=pjBody(lane,dim,previous);
    uint4 p=queue.Load4(at);
    if(p.x!=header.x) return false;
    float z=asfloat(p.z);
    if (!pePositive(z) || abs(z-projectedZ)>max(0.02f,0.015f*projectedZ) ||
        dot(n,HmDecode8(p.y&65535u))<0.93f) return false;

    incoming.seed=p.w;
    incoming.count=(p.y>>16u)&255u;
    incoming.age=1u+(p.y>>24u);
    uint2 footer=queue.Load2(at+16u);
    if(footer.y!=header.z) return false;
    incoming.w=asfloat(footer.x);
    return pjValid(incoming);
}
uint NfPair(uint2 xy){return (xy.x&1u)|((xy.y&1u)<<1u);}
static const uint NF_CAP=262144u;
#define NF_PARITY 0u
uint NfMix(uint x)
{
    x^=x>>16u;x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;
    return x^(x>>16u);
}
uint NfWindow(uint blocks,uint checker,uint e)
{
    // (e * 262144) mod (blocks * 2^(6-checker)). Splitting the shift
    // bounds all intermediates below 2^32 even for a 16384^2 viewport.
    uint u=((e%blocks)<<6u)%blocks;
    return ((u<<(6u+checker))%blocks)<<(6u-checker);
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
uint NuTicket(uint2 pixel,uint2 dim,uint mode,uint e)
{
    uint rank=NfIndex(pixel,dim,mode,e);
    if(rank<NF_CAP)return rank;
    uint m=(mode!=0u)?1u:0u;
    if(m!=0u && ((pixel.x^pixel.y^NF_PARITY)&1u)!=0u)return NF_CAP;
    uint windows=NuSize(dim,m)>>18u;
    if(windows<2u) {
        // The ordinary scheduler uses the whole first page. Allow B to use
        // the remaining partial window with the same one-to-one inverse.
        if(windows==1u && rank>=NF_CAP && rank<NuSize(dim,m))
            return (rank-NF_CAP)^NuSalt(e,0u);
        return NF_CAP;
    }
    [unroll] for(uint j=0u;j<2u;++j)
    {
        if(j+1u>=windows)break;
        uint offset=NuOffset(windows,j);
        if(rank>=offset && rank-offset<NF_CAP)return (rank-offset)^NuSalt(e,j);
    }
    return NF_CAP;
}
bool NcSample(uint i) {
    uint x=i^nrEpoch^0x85ae718du;
    x^=x>>16u; x*=0x7feb352du;x^=x>>15u;x*=0x846ca68bu;
    return ((x^(x>>16u))&63u)==0u;
}

void NtR(uint word,uint i) {
    if(NcSample(i)) {
        uint ignored;
        queue.InterlockedAdd(NT_A+NcAt()+word*4u,1u,ignored);
    }
}

void NtTrace(uint i) {
    uint primary=NR_PENDING+64u*i;
    uint dst0=NR_HITS+64u*i;
    if(queue.Load(NT_BASE+dst0+44u)!=0u)return;
    uint4 token=queue.Load4(NT_BASE+primary);
    uint4 info=queue.Load4(NT_BASE+0x02414410u);
    if(token.x!=nrEpoch || token.w!=info.x || info.y!=0u || info.z!=0u)return;
    // Own queue only. A and B independently preserve all their accepted fresh records.
    // An NC_ALT marker is impossible as a finite positive A depth.
    float4 xz=asfloat(queue.Load4(NT_BASE+primary+16u));
    float3 n=asfloat(queue.Load3(NT_BASE+primary+32u));
    uint cls=queue.Load(NT_BASE+primary+44u);
    uint2 pixel=uint2(token.y&65535u,token.y>>16u);
    float2 dims=asfloat(queue.Load2(NT_BASE+0x02414430u));
    if(!all(isfinite(dims)) || any(dims<1.0f) || any(dims>16384.0f) || any(floor(dims)!=dims))return;
    uint2 dim=uint2(dims),tiles=(dim+1u)>>1u;
    if(any(pixel>=dim) || tiles.x*tiles.y>PJ_CAP || NuTicket(pixel,dim,0u,nrEpoch)!=i)return;
    if(!all(isfinite(xz)) || !all(isfinite(n)) || !(xz.w>0.0f) || !(dot(n,-xz.xyz)>0.0f)
       || abs(dot(n,n)-1.0f)>0.01f || (cls!=0u && cls!=2u))return;
    uint addr;
    if(!NfTileAddress(pixel,dim,nrEpoch-1u,addr) || cls!=((queue.Load(NT_BASE+addr)==nrEpoch-1u)?2u:0u))return;
    // Verify the original seed before changing anything. The remaining
    // token and receiver state remain valid for the original A lookup.
    uint4 initial=queue.Load4(NT_BASE+primary+48u);
    float3 freshWi=asfloat(initial.xyz);
    if(initial.x==NT_TAG || !all(isfinite(freshWi)) || !(dot(freshWi,n)>0.0f)
        || abs(dot(freshWi,freshWi)-1.0f)>0.005f)return;
    uint noise=initial.w;
    uint fresh=pjMix(pjMix(token.y^pjMix(noise+cls*0x27d4eb2du))+nrEpoch*0x9e3779b9u+token.w*0x85ebca6au);
    if(fresh!=token.z)return;
    uint3 rawNeg=queue.Load3(NT_BASE+0x02414420u);
    if(any(rawNeg!=queue.Load3(NT_BASE+NR_CAMERA)) || !all(isfinite(asfloat(rawNeg))))return;
    NtR(26u,i);
    uint phase=pjMix(((pixel.x>>1u)|((pixel.y>>1u)<<16u))^0x68bc21ebu^(cls*0x27d4eb2du));
    if((nrEpoch+phase)%PJ_LIMIT==0u)return;
    NtR(27u,i);
    PjInput prior;
    uint lane=cls|((nrEpoch-1u)&1u);
    if(!pjReproject(pixel,cls,lane,dim,info.y,asfloat(rawNeg),xz.xyz,n,prior) || prior.seed==fresh)return;
    NtR(28u,i);
    token.z=prior.seed;
    PtPathReservoir path=PtResEmpty();
    path.replaySeed=token.z;
    path.replayIndex=0u;
    PtPathRng rng=PtResShadingRng(path);
    float2 u1=pjRandomPair(rng);
    float3 w=pjCos(n,u1);
    Note(7);
    if(!all(isfinite(xz)) || !all(isfinite(n)) || !all(isfinite(w))
        || !(xz.w>0.0f) || !(dot(n,-xz.xyz)>0.0f) || !(dot(n,w)>0.0f)
        || abs(dot(n,n)-1.0f)>0.01f || abs(dot(w,w)-1.0f)>0.005f)
    {
        Note(11);return;
    }
    float bias=clamp(2.0e-5f*xz.w,1.0e-4f,1.0e-2f);
    RayDesc ray={xz.xyz+n*bias+w*1.0e-4f,0.0f,w,64.0f};
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
    rq.TraceRayInline(nearScene,RAY_FLAG_NONE,0xc0u,ray);
    [loop] while(rq.Proceed())
    {
        rq.Abort();
        Note(8);return;
    }
    if (true && rq.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        
        float advance=rq.CommittedRayT();
        [branch] if (!rq.CommittedTriangleFrontFace() && advance>0.0f && advance<=0.020f) {
            
            uint4 identity=uint4(rq.CommittedInstanceIndex(),rq.CommittedGeometryIndex(),
                          rq.CommittedPrimitiveIndex(),rq.CommittedInstanceContributionToHitGroupIndex());
            if(PraReceiver(xz.xyz,identity,rq.CommittedInstanceID())) {
                
                // Leave the original ray line and t parameter in the material ticket.
                // Only skip past the proven backface. Keep adjacent contacts visible.
                ray.TMin=asfloat(asuint(advance)+4u);
                rq.TraceRayInline(nearScene,RAY_FLAG_NONE,0xc0u,ray);
                [loop] while (rq.Proceed()) { rq.Abort(); Note(8);return; }
                if(rq.CommittedStatus()==COMMITTED_NOTHING) {  }
                else if(rq.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
                    if(rq.CommittedTriangleFrontFace()){}
                    else {}
                }
            } else {  }
        }
    }
    if(rq.CommittedStatus()!=COMMITTED_TRIANGLE_HIT) {Note(9);return;}
    float t=rq.CommittedRayT();
    if(!rq.CommittedTriangleFrontFace() || t<=2.0f*bias || t>=64.0f)
    {Note(10);return;}
    NrHit hit=NrMake(rq.CommittedInstanceContributionToHitGroupIndex(),rq.CommittedInstanceID(),
                     rq.CommittedInstanceIndex(),rq.CommittedGeometryIndex(),rq.CommittedPrimitiveIndex(),
                     rq.CommittedTriangleBarycentrics(),true,t,ray.Origin,w,token.z);
    if(!NrValid(hit)){Note(11);return;}
    uint record=hit.ids.x&16383u;
    if(record>=nrRecords)return;
    if((records.Load(nrRecordBias*4u+record*116u)>>22u)>=1023u)return;
    uint dst=NR_HITS+64u*i;

    // Only +48..63 are retired for this empty slot after fresh Revalidate. The original
    // token at +0, receiver x,z,n and class all stay byte-for-byte intact.
    queue.Store4(NT_BASE+primary+48u,uint4(NT_TAG,nrEpoch,token.z,fresh));
    NsReserve(i,hit.ids.x&16383u);
    queue.Store4(NT_BASE+dst,hit.ids);
    queue.Store4(NT_BASE+dst+16u,asuint(hit.uvtd));
    queue.Store4(NT_BASE+dst+32u,uint4(asuint(hit.origin),hit.flags));
    queue.Store4(NT_BASE+dst+48u,uint4(asuint(hit.wi),hit.key));

    NtR(29u,i);
}

void NtClassify(uint i) {
    uint start=NR_PENDING+64u*i;
    uint4 marker=queue.Load4(NT_BASE+start+48u);
    if(marker.x!=NT_TAG || marker.y!=nrEpoch || marker.z==marker.w)return;
    uint4 a=queue.Load4(NT_BASE+start);
    if(a.x!=nrEpoch || a.w!=queue.Load(NT_BASE+0x02414410u) || a.z!=marker.w ||
       queue.Load(NT_BASE+NR_HITS+64u*i+60u)!=marker.z)return;
    uint at=NR_HITS+64u*i;
    uint4 hit=queue.Load4(NT_BASE+at);
    uint4 origin=queue.Load4(NT_BASE+at+32u);
    if ((origin.w&3u)!=3u) return;
    Note(0);
    float4 p=asfloat(queue.Load4(NT_BASE+at+16u));
    float3 wi=asfloat(queue.Load3(NT_BASE+at+48u));
    if (hit.w>hit.x || any(hit>uint4(0xffffffu,131071u,32767u,1023u)) ||
        !all(isfinite(asfloat(origin.xyz))) || !all(isfinite(p)) ||
        !all(isfinite(wi)) || abs(dot(wi,wi)-1.0f)>0.005f ||
        any(p<0.0f) || p.x+p.y>1.00001f || p.z<=0.0f || p.z>=65504.0f ||
        nrRecordBias>3u || (hit.x&16383u)>=nrRecords) { Note(1); return; }
    uint r=hit.x&16383u;
    uint key=records.Load(nrRecordBias*4u+r*116u)>>22u;
    if(key>=1023u) { Note(2); return; }
    NsClassify(i,r,key);

}

// These are full-cache addresses. The helper is embedded and permitted only on
// a split allocation. Both dispatch lanes use the same independently sealed W.
bool NtReady(uint phase,uint stat) {
    uint e=nrEpoch;
    if (e<2u || e>=0x7fffffffu || nrRecords==0u || nrRecords>NR_RECORD_COUNT ||
        nrRecordBias>3u || (phase!=0x51040000u && phase!=0x52040000u && phase!=0x53040000u)) return false;
    uint4 w=uint4(0x3152504eu,e,e,63u);
    if (any(queue.Load4(NT_A+stat)!=w) || any(queue.Load4(NT_B+stat)!=w)) return false;
    // Fresh Revalidate and Classify are already complete. No NC_PAD or NC_SECOND.
    uint4 control=uint4(NC_MAGIC,e,e,0u);
    if (any(queue.Load4(NT_A+stat+64u)!=control) || any(queue.Load4(NT_B+stat+64u)!=control) ||
        any(queue.Load2(NT_A+stat+80u)!=0u.xx) || any(queue.Load2(NT_B+stat+80u)!=0u.xx)) return false;
    if (phase==0x51040000u) {
        // W and Split have both cleared their T phase markers. The current phase
        // writes +88 and +92, so do not read those addresses within this dispatch.
        uint a=NT_A+0x02414400u, b=NT_B+0x02414400u;
        uint4 info=queue.Load4(a+16u), camera=queue.Load4(a+32u);
        if (any(queue.Load4(a)!=uint4(0u,e,0u,e-1u)) || info.y!=0u || info.z!=0u || camera.w==0u ||
            any(queue.Load4(NT_B+0x02414100u)!=uint4(0x31505342u,e,info.x,camera.w))) return false;
        uint4 eye=queue.Load4(NT_A+NR_CAMERA), pair=queue.Load4(NT_A+NR_PAIR);
        if (eye.w!=e || pair.w!=e || any(eye.xyz!=camera.xyz) ||
            any(queue.Load4(NT_B+NR_CAMERA)!=eye) || any(queue.Load4(NT_B+NR_PAIR)!=pair) ||
            any(queue.Load4(NT_A+NR_CAPTURE)!=0u.xxxx) || any(queue.Load4(NT_B+NR_CAPTURE)!=0u.xxxx))return false;
        [unroll] for(uint j=0u;j<8u;++j)
            if (any(queue.Load4(a+16u*j)!=queue.Load4(b+16u*j))) return false;
    } else {
        // +96 is written by trace and +100 by classify, and neither is read
        // here until a UAV barrier has completed the preceding dispatch.
        uint2 tag=uint2(NT_MAGIC,e);
        if(any(queue.Load2(NT_A+stat+88u)!=tag) || any(queue.Load2(NT_B+stat+88u)!=tag)) return false;
        if(phase==0x53040000u &&
           (queue.Load(NT_A+stat+96u)!=e || queue.Load(NT_B+stat+96u)!=e)) return false;
    }
    return true;
}
groupshared uint ntAdmitted;
[numthreads(64,1,1)]
void SplitReplay(uint3 dt:SV_DispatchThreadID,uint lane:SV_GroupIndex) {
    uint i=dt.x;
    NT_BASE=dt.y==0u?NT_A:NT_B;
    uint stat=NcAt();
    if (lane==0u) ntAdmitted=(dt.y<2u && dt.z==0u && NtReady(nrCount,stat))?1u:0u;
    GroupMemoryBarrierWithGroupSync();
    if(ntAdmitted==0u || i>=NR_CAP)return;
    if(nrCount==0x51040000u) {
        if(i>=NR_RECORD_COUNT)return;
        if(i==0u)queue.Store2(NT_BASE+stat+88u,uint2(NT_MAGIC,nrEpoch));
        uint address=NT_BASE+NR_COUNTS+4u*i;
        uint n=queue.Load(address);
        // Appending on a whole new page preserves every already admitted row.
        if(n>0u && n<NS_LIMIT && (n&31u)!=0u)queue.Store(address,(n+31u)&~31u);
        return;
    }
    if(nrCount==0x52040000u) {
        if(i==0u)queue.Store(NT_BASE+stat+96u,nrEpoch);
        NtTrace(i);
        return;
    }
    if(nrCount==0x53040000u) {
        if(i==0u)queue.Store(NT_BASE+stat+100u,nrEpoch);
        NtClassify(i);
    }
}
