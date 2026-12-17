// Hidden diagnostic only. The production trace and the older depth capture
// have the same dispatch, resource bindings and writes as mirror_depth.hlsl.
#include "mirror.hlsl"
#define SCENE_RS RS ",UAV(u1),RootConstants(num32BitConstants=16,b1)"
RWByteAddressBuffer depthSamples : register(u1);
cbuffer Stamping : register(b1) {
    uint serial;
    uint sceneTag;
    uint hostFrame;
    uint sceneCount;
    float4 liveRight; // xyz camera-to-world row, w live-minus-old world origin x
    float4 liveUp;
    float4 liveBack;
};
static const uint SceneTag=0x314e4353u; // SCN1
static const uint SceneBase=48u*27u*32u;
static const uint SceneStride=224u;
static const uint SceneCount=24u*14u;
static const uint NearMask=0xc0u;
static const uint MirrorMask=0xd5u;
static const uint Front=1u, Ambiguous=2u, Back=3u, NoHit=4u, Invalid=5u;

struct Witness {
    uint state;
    float t;
    uint3 ids;
};

Witness primary(RayDesc ray, uint mask, bool forced)
{
    Witness v=(Witness)0;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    uint flags=forced?(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES):RAY_FLAG_NONE;
    q.TraceRayInline(nearScene,flags,mask,ray);
    [loop] while(q.Proceed()) {
        // A potential cutout is not an opaque opacity proof. Do not shade it.
        q.Abort();
        v.state=Ambiguous;
        return v;
    }
    if(q.CommittedStatus()!=COMMITTED_TRIANGLE_HIT) {
        v.state=NoHit;
        return v;
    }
    float t=q.CommittedRayT();
    if(!isfinite(t) || t<ray.TMin || t>ray.TMax) {
        v.state=Invalid;
        return v;
    }
    v.state=q.CommittedTriangleFrontFace()?Front:Back;
    v.t=t;
    v.ids=uint3(q.CommittedInstanceIndex(),q.CommittedGeometryIndex(),q.CommittedPrimitiveIndex());
    return v;
}

bool agrees(Witness a,Witness b)
{
    return a.state==Front && b.state==Front && all(a.ids==b.ids)
        && abs(a.t-b.t)<=max(0.00002f,0.00002f*a.t);
}

void trial(uint address,RayDesc ray)
{
    // Primary control has the near replay mask, no backface cull and no
    // opacity override. The two probes isolate the mask from forced culling.
    Witness a=primary(ray,NearMask,false);
    Witness b=primary(ray,NearMask,true);
    Witness c=primary(ray,MirrorMask,true);
    uint states=a.state|(b.state<<4u)|(c.state<<8u)
        |(agrees(a,b)?0x1000u:0u)|(agrees(a,c)?0x2000u:0u);
    depthSamples.Store4(address,uint4(asuint(a.t),a.ids));
    depthSamples.Store4(address+16u,uint4(states,asuint(b.t),asuint(c.t),serial));
}

void survey(uint2 cell,int3 p)
{
    uint i=cell.y*24u+cell.x;
    if(i>=SceneCount || sceneCount!=SceneCount || sceneTag!=SceneTag || !serial
        || !hostFrame || instanceMask!=MirrorMask)return;
    uint at=SceneBase+i*SceneStride;
    depthSamples.Store4(at,uint4(serial,i,hostFrame,sceneTag));
    float d=hardwareDepth.Load(p);
    float2 ndc=((float2(p.xy)+0.5f-jitterPixels)/float2(size))*float2(2.0f,-2.0f)+float2(-1.0f,1.0f);
    float2 plane=ndc*float2(invScaleX,invScaleY);
    float3 axis=plane.x*liveRight.xyz+plane.y*liveUp.xyz-liveBack.xyz;
    float3 oldAxis=plane.x*rightAxis+plane.y*upAxis-backAxis;
    float3 delta=float3(liveRight.w,liveUp.w,liveBack.w);
    float z=(d+projA)!=0.0f?projB/(d+projA):0.0f;
    float len=length(axis);
    float radius=z*len;
    // Keep all hypotheses inside the title's near structure. Primary rays
    // begin at the optical center with a camera near-plane clip. They never
    // start on the receiver, where a self hit could mimic an accurate depth.
    float lo=max(0.001f,nearPlane*max(len,length(oldAxis)));
    float hi=min(63.999f,min(farPlane*min(len,length(oldAxis)),
        radius+max(1.0f,2.0f*length(delta)+z*length(axis-oldAxis)+0.1f)));
    bool usable=d>0.0f && d<1.0f && isfinite(z) && isfinite(radius)
        && all(isfinite(axis)) && all(isfinite(oldAxis)) && all(isfinite(delta))
        && z>nearPlane && z<farPlane && radius>=max(lo+0.02f,0.10f)
        && radius<=60.0f && hi>=radius+0.02f && lo<hi;
    depthSamples.Store4(at+16u,uint4(asuint(d),usable?asuint(z):0u,
        usable?asuint(lo):0u,usable?asuint(hi):0u));
    if(!usable) {
        [loop] for(uint k=0u;k<6u;++k) {
            depthSamples.Store4(at+32u+k*32u,0u.xxxx);
            depthSamples.Store4(at+48u+k*32u,uint4(0u,0u,0u,serial));
        }
        return;
    }
    [loop] for(uint j=0u;j<6u;++j) {
        RayDesc ray;
        ray.Origin=j%3u==0u?0.0f.xxx:(j%3u==1u?delta:-delta);
        ray.Direction=normalize(j<3u?axis:oldAxis);
        ray.TMin=lo;
        ray.TMax=hi;
        trial(at+32u+j*32u,ray);
    }
}

// Private 8e geometry check, no material shading or opacity claim.
// The two call sites select their existing TLAS and output UAV, nothing new.
#ifdef PAIR_AT_W
#define PS_SCENE _37
#define PS_OUT hmCache
static const uint PsBase=0x0DA03F80u; // 0x0D9F4600 + 0xF980
#else
#define PS_SCENE nearScene
#define PS_OUT depthSamples
static const uint PsBase=116736u; // Original depth and every SCN1 trial retained.
#endif

// Uniform face centers at coordinates (+/-4, +/-1 or 3, +/-1 or 3).
// Exact nearest f32 encodings. No sqrt, sincos or camera transform during tracing.
float3 PsDirection(uint i)
{
    uint face=i>>4u, x=i&3u, y=(i>>2u)&3u;
    bool outerX=x==0u || x==3u;
    bool outerY=y==0u || y==3u;
    uint large,small,center;
    if(outerX && outerY) {
        center=0x3f2f9d53u; small=0u; large=0x3f03b5feu;
    } else if(outerX || outerY) {
        center=0x3f48d2abu; small=0x3e48d2abu; large=0x3f169e00u;
    } else {
        center=0x3f715befu; small=0x3e715befu; large=0u;
    }
    uint3 v=uint3(center|((face&1u)<<31u),
        (outerX?large:small)|(x<2u?0x80000000u:0u),
        (outerY?large:small)|(y<2u?0x80000000u:0u));
    if(face>=4u)return asfloat(v.yzx);
    if(face>=2u)return asfloat(v.zxy);
    return asfloat(v);
}

uint4 PsHit(uint i,uint stamp)
{
    RayDesc r;
    r.Origin=0.0f.xxx;
    r.Direction=PsDirection(i);
    r.TMin=0.125f;
    r.TMax=63.875f;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(PS_SCENE,RAY_FLAG_NONE,0xc0u,r);
    uint bits=i<<24u;
    uint4 failure=uint4(stamp,bits|0x80000000u,2u,0u);
    [loop] while(q.Proceed()) {
        // No candidate is expected with only forced-opaque triangles.
        q.Abort();
        return failure;
    }
    if(q.CommittedStatus()==COMMITTED_NOTHING)return uint4(stamp,bits|0x80000000u,0u,0u);
    if(q.CommittedStatus()!=COMMITTED_TRIANGLE_HIT)return failure;
    float t=q.CommittedRayT();
    if(!isfinite(t) || t<r.TMin || t>r.TMax)return failure;
    uint psInstance=q.CommittedInstanceIndex();
    uint psGeometry=q.CommittedGeometryIndex();
    uint psPrimitive=q.CommittedPrimitiveIndex();
    if(psInstance>=0x100000u || psGeometry>=0x1000u || psPrimitive>=0x1000000u)
        return uint4(stamp,bits|0x80000000u,1u,0u);
    return uint4(stamp, bits|((psGeometry>>8u)<<20u)|psInstance,
        ((psGeometry&255u)<<24u)|psPrimitive, asuint(t)|(q.CommittedTriangleFrontFace()?0u:0x80000000u));
}

void PsStamp(uint4 owner)
{
    // A repeated write within one epoch poisons word 31 until a new epoch arrives.
    uint prior;
    PS_OUT.InterlockedExchange(PsBase+124u,owner.y,prior);
    if((prior&0x7fffffffu)==owner.y) {
        uint ignored;
        PS_OUT.InterlockedOr(PsBase+124u,0x80000000u,ignored);
    }
    PS_OUT.Store4(PsBase,owner);
    PS_OUT.Store4(PsBase+16u,uint4(1u,96u,16u,128u));
    PS_OUT.Store4(PsBase+32u,uint4(0xc0u,0x201u,asuint(0.125f),asuint(63.875f)));
    PS_OUT.Store4(PsBase+48u,uint4(0x31425543u,0u,0u,0u));
    PS_OUT.Store4(PsBase+64u,0u.xxxx);
    PS_OUT.Store4(PsBase+80u,0u.xxxx);
    PS_OUT.Store4(PsBase+96u,0u.xxxx);
    PS_OUT.Store3(PsBase+112u,0u.xxx);
}
#ifdef PAIR_AT_W
void PsWitness()
{
    if(hmEpoch==0u || hmEpoch>=0x80000000u || npSource==0u || pjScene==0u
        || any(gl_WorkGroupID!=0u) || asuint(_44_m0[2u].x)!=0u)return;
    uint lane=gl_LocalInvocationIndex;
    if(lane==0u)PsStamp(uint4(0x31535057u,hmEpoch,npSource,pjScene));
    [loop] for(uint i=lane;i<96u;i+=32u)
        PS_OUT.Store4(PsBase+128u+16u*i,PsHit(i,hmEpoch));
}
#else
void PsLate(uint i)
{
    if(i>=96u || sceneTag!=0x314e4353u || serial==0u || serial>224u ||
       hostFrame==0u || sceneCount!=336u || instanceMask!=0xd5u)return;
    if(i==0u)PsStamp(uint4(0x31535052u,serial,hostFrame,sceneTag));
    PS_OUT.Store4(PsBase+128u+16u*i,PsHit(i,serial));
}
#endif
#undef PS_SCENE
#undef PS_OUT

[RootSignature(SCENE_RS)]
[numthreads(8, 8, 1)]
void measure(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= size)) return;
    hitDistance[tid.xy] = traceMirror(tid.xy);
    if (tid.x >= 48 || tid.y >= 27) return;
    int3 p = int3((tid.xy * 2u + 1u) * size / uint2(96,54), 0);
    const int3 x = int3(1,0,0), y = int3(0,1,0);
    uint i = tid.y * 48u + tid.x;
    depthSamples.Store4(32u*i, uint4(asuint(hardwareDepth.Load(p)),
        asuint(hardwareDepth.Load(p+x)), asuint(hardwareDepth.Load(p+y)), serial));
    depthSamples.Store4(32u*i+16u, uint4(asuint(hardwareDepth.Load(p-x)),
        asuint(hardwareDepth.Load(p-y)), asuint(hardwareDepth.Load(p+x+y)), i));
    if (((tid.x|tid.y)&1u)==0u)survey(tid.xy>>1u,p);
    PsLate(i);
}
