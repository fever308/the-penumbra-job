// Unified Primary Direct Lighting PT -- resource bindings and the surface/light bridge (PtSurf*).
//
// Uses the clean-room GPL-3.0-or-later ReSTIR DI header (penumbra_restir_di.hlsli). This file
// configures it, declares every resource of the subsystem (see pt_direct_abi.hlsli, "Bindings") and
// implements the PtSurf* callbacks. Include it once per shader, before the second-phase include.
//
// ReSTIR DI configuration:
//   * no presampling / RIS buffers / ReGIR: lights are picked uniformly from the 248 record slots,
//     stratified over the candidate count; slots that are empty or CHAR_ONLY have a zero target pdf
//   * no BRDF sampling and no environment map (the sun is evaluated outside the reservoirs)
//   * bias correction up to RAY_TRACED (unbiased) is compiled in; the mode is chosen in the CB
#ifndef PT_DIRECT_SURFACE_HLSLI
#define PT_DIRECT_SURFACE_HLSLI

#include "pt_direct_abi.hlsli"

#define PT_DI_ENABLE_PRESAMPLING 0
#define PT_DI_STRATIFY_LOCAL_SAMPLING 1
#define PT_DI_ALLOWED_BIAS_CORRECTION PT_DI_BIAS_CORRECTION_RAY_TRACED
#define PT_DI_BOILING_FILTER_GROUP_SIZE 16

#include "penumbra_restir_di.hlsli"

#include "pl_direct_brdf.hlsli"
#include "pl_emitter_table.hlsli"
#include "pt_sun_direct.hlsli"

// ---------------------------------------------------------------------------------------------
// Resources (space0)
// ---------------------------------------------------------------------------------------------
ConstantBuffer<PtDirectDiCB> gDi : register(b0, space0);

Texture2D<float>   gDepth           : register(t0, space0);
Texture2D<float4>  gDiffNorm        : register(t1, space0);
Texture2D<float4>  gGb0             : register(t2, space0);
ByteAddressBuffer  gPlRecords       : register(t3, space0);
ByteAddressBuffer  gPlPalette       : register(t4, space0);
RaytracingAccelerationStructure gSceneNear : register(t5, space0);
RaytracingAccelerationStructure gSceneFar  : register(t6, space0);
Buffer<float2>     gNeighborOffsets : register(t7, space0);
Texture2D<float2>  gMotionVectors   : register(t8, space0);
Texture2D<float4>  gSpecF0          : register(t9, space0);
ByteAddressBuffer  gProjSlots       : register(t10, space0);
Texture2D<uint4>   gFlagsTex        : register(t11, space0);
Texture2D<float4>  gRegionFadeTex   : register(t12, space0);

SamplerState       gSampProjCube    : register(s0, space0);
SamplerState       gSampProj2D      : register(s1, space0);

RWStructuredBuffer<PtDiPackedReservoir> gReservoirs : register(u0, space0);
RWStructuredBuffer<PtDirectPackedSurface>   gSurfaces   : register(u1, space0);
RWTexture2D<float4> gDirectDiffuse  : register(u2, space0);
RWTexture2D<float4> gDirectSpecular : register(u3, space0);
RWByteAddressBuffer gTelemetry      : register(u4, space0);

#define PT_DI_RESERVOIR_BUFFER gReservoirs
#define PT_DI_NEIGHBOR_OFFSETS_BUFFER gNeighborOffsets

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------
bool PtFlag(uint bit)
{
    return (gDi.flags & bit) != 0u;
}

void PtTelemetryAdd(uint slot, uint value)
{
    if (value != 0u)
        gTelemetry.InterlockedAdd(slot * 4u, value);
}

float3 PtViewRay(float2 pixelCenter, float4 camA, float4 camB, float4 camC)
{
    float2 ndc = float2(2.0f * gDi.camD.z * pixelCenter.x - 1.0f, 1.0f - 2.0f * gDi.camD.w * pixelCenter.y);
    return float3(
        mad(camA.z, ndc.x, mad(camA.w, ndc.y, camB.x)),
        mad(camB.y, ndc.x, mad(camB.z, ndc.y, camB.w)),
        mad(camC.x, ndc.x, mad(camC.y, ndc.y, camC.z)));
}

PtDirectSurface PtEmptySurface()
{
    PtDirectSurface s;
    s.P = 0.0f; s.viewDepth = 0.0f; s.N = float3(0.0f, 0.0f, 1.0f); s.roughness = 1.0f;
    s.V = float3(0.0f, 0.0f, 1.0f); s.albedoLuma = 0.0f; s.F0 = 0.0f; s.matId = 0u; s.regionFade = 1.0f; s.skin = false; s.skip = true;
    return s;
}

PtDirectPackedSurface PtEmptyPackedSurface()
{
    PtDirectPackedSurface p;
    p.viewDepth = 0.0f; p.normalOct = 0u; p.f0Mat = 0u; p.roughFlags = (2u << 16u) | (255u << 18u);
    return p;
}

uint PtSurfaceSlot(uint2 pixel, uint arrayIndex)
{
    return arrayIndex * PT_DIRECT_PIXELS + pixel.y * PT_DIRECT_WIDTH + pixel.x;
}

// Rebuilds a surface from its 16-byte record. previousFrame: the record was written last frame; its
// position is rebuilt with the previous camera and moved into the current camera-relative frame.
PtDirectSurface PtUnpackSurface(PtDirectPackedSurface p, uint2 pixel, bool previousFrame)
{
    PtDirectSurface s = PtEmptySurface();
    if (!(p.viewDepth > 0.0f))
        return s;
    float2 center = float2(pixel) + 0.5f;
    if (previousFrame)
    {
        float3 rel = PtViewRay(center, gDi.prevCamA, gDi.prevCamB, gDi.prevCamC) * p.viewDepth;
        s.P = rel + gDi.prevCamDelta.xyz;
        s.V = normalize(-rel);
    }
    else
    {
        s.P = PtViewRay(center, gDi.camA, gDi.camB, gDi.camC) * p.viewDepth;
        s.V = normalize(-s.P);
    }
    s.viewDepth = p.viewDepth;
    s.N = PtDecodeOct16(p.normalOct);
    float3 f = float3(float(p.f0Mat & 255u), float((p.f0Mat >> 8u) & 255u), float((p.f0Mat >> 16u) & 255u)) * (1.0f / 255.0f);
    s.F0 = f * f;
    s.matId = p.f0Mat >> 24u;
    s.roughness = float(p.roughFlags & 255u) * (1.0f / 255.0f);
    float al = float((p.roughFlags >> 8u) & 255u) * (1.0f / 255.0f);
    s.albedoLuma = al * al;
    s.skin = ((p.roughFlags >> 16u) & 1u) != 0u;
    s.skip = ((p.roughFlags >> 16u) & 2u) != 0u;
    s.regionFade = float((p.roughFlags >> 18u) & 255u) * (1.0f / 255.0f);
    return s;
}

// Reads the host G-buffer for one pixel and packs it. Sky and far-plane pixels give viewDepth == 0.
PtDirectPackedSurface PtLoadGBuffer(uint2 pixel)
{
    PtDirectPackedSurface p = PtEmptyPackedSurface();
    float depth = gDepth.Load(int3(pixel, 0));
    if (!(depth > 0.0f) || !isfinite(depth))
        return p;
    float linearZ = gDi.camA.x / ((gDi.camA.y + 1.0f) - depth);
    if (!(linearZ > 0.0f) || !isfinite(linearZ))
        return p;

    float4 dn = gDiffNorm.Load(int3(pixel, 0));
    float4 g0 = gGb0.Load(int3(pixel, 0));
    float3 n = PtDecodeOct24(dn.xyz);
    float roughness = float(uint(255.0f * dn.w) & 127u) * 0.00787401572f;
    uint matId = uint(floor(saturate(g0.w) * 255.0f + 0.5f)) & 31u;

    float3 f0 = gDi.defaultF0;
    if (PtFlag(DIRECT_FLAG_F0_TEXTURE))
    {
        float3 x = saturate(gSpecF0.Load(int3(pixel, 0)).rgb);
        float3 x2 = x * x;
        f0 = x2 * (2.0f - x2);
    }
    bool skin = PtFlag(DIRECT_FLAG_SKIN_WRAP) && ((gDi.skinMatIdMask >> matId) & 1u) != 0u;
    bool skip = ((gDi.skipMatIdMask >> matId) & 1u) != 0u;

    float regionFade = saturate(gDi.sunIrradianceAndFade.w);
    if (PtFlag(DIRECT_FLAG_REGION_TABLE) && gDi.regionCount > 0u)
    {
        // Primary-pixel interior mask matching TL_PS (1cd9bc63 / 01999631):
        //   regionMask = max(((flagsTex.y >> 3) & 1) ? 1 : 0, regionFadeTex.x)  (0 exterior .. 1 interior)
        // Stored in pt_direct_di convention: regionFade = 1 - regionMask (1 exterior .. 0 interior).
        uint flagBits = gFlagsTex.Load(int3(pixel, 0)).y;
        float texMask = gRegionFadeTex.Load(int3(pixel, 0)).x;
        float mask = max(((flagBits >> 3u) & 1u) != 0u ? 1.0f : 0.0f, isfinite(texMask) ? saturate(texMask) : 0.0f);
        regionFade = 1.0f - saturate(mask);
    }

    uint3 f0q = uint3(round(sqrt(saturate(f0)) * 255.0f));
    uint roughQ = uint(round(saturate(roughness) * 255.0f));
    uint lumaQ = uint(round(sqrt(saturate(PtLuminance(g0.rgb))) * 255.0f));
    uint regionQ = uint(round(saturate(regionFade) * 255.0f));

    p.viewDepth = linearZ;
    p.normalOct = PtEncodeOct16(n);
    p.f0Mat = f0q.x | (f0q.y << 8u) | (f0q.z << 16u) | (matId << 24u);
    p.roughFlags = roughQ | (lumaQ << 8u) | ((skin ? 1u : 0u) << 16u) | ((skip ? 2u : 0u) << 16u) | (regionQ << 18u);
    return p;
}

float PtLocalRegionMask(PtDirectSurface s)
{
    // The interior region mask of the native light gates, taken as the complement of the sun fade.
    return 1.0f - saturate(s.regionFade);
}

// ---------------------------------------------------------------------------------------------
// Surface and light callback bridge
// ---------------------------------------------------------------------------------------------
#define PtSurf PtDirectSurface
#define PtSurfLightInfo PtLight
#define PtSurfLightSample PtLightSample

struct PtSurfMaterial
{
    uint  matId;
    float roughness;
};

PtSurf PtSurfEmpty() { return PtEmptySurface(); }
PtSurfLightInfo PtSurfEmptyLightInfo() { return PtEmptyLight(); }
PtSurfLightSample PtSurfEmptyLightSample() { return PtEmptyLightSample(); }

bool PtSurfIsValid(PtSurf s) { return s.viewDepth > 0.0f && !s.skip; }
float3 PtSurfGetWorldPos(PtSurf s) { return s.P; }
float3 PtSurfGetNormal(PtSurf s) { return s.N; }
float PtSurfGetLinearDepth(PtSurf s) { return s.viewDepth; }

PtSurfMaterial PtSurfGetMaterial(PtSurf s)
{
    PtSurfMaterial m;
    m.matId = s.matId;
    m.roughness = s.roughness;
    return m;
}

bool PtSurfAreMaterialsSimilar(PtSurfMaterial a, PtSurfMaterial b)
{
    return a.matId == b.matId && abs(a.roughness - b.roughness) < 0.25f;
}

PtSurf PtSurfLoadGBuffer(int2 pixel, bool previousFrame)
{
    if (any(pixel < 0) || pixel.x >= int(PT_DIRECT_WIDTH) || pixel.y >= int(PT_DIRECT_HEIGHT))
        return PtEmptySurface();
    uint arrayIndex = (previousFrame ? gDi.surfacePrevIndex : gDi.surfaceCurIndex) & 1u;
    return PtUnpackSurface(gSurfaces[PtSurfaceSlot(uint2(pixel), arrayIndex)], uint2(pixel), previousFrame);
}

int2 PtSurfClampToView(int2 pixel, bool previousFrame)
{
    return clamp(pixel, int2(0, 0), int2(int(PT_DIRECT_WIDTH) - 1, int(PT_DIRECT_HEIGHT) - 1));
}

// Light slots are stable between frames (the table is rebuilt in place); a slot that changed owner only
// costs variance, never bias, because every reused sample is re-evaluated against the current record.
int PtSurfTranslateLightIndex(uint lightIndex, bool currentToPrevious)
{
    return int(lightIndex);
}

PtSurfLightInfo PtSurfLoadLightInfo(uint index, bool previousFrame)
{
    PtLight l = PtLoadLight(gPlRecords, gPlPalette, index);
    // Character-only lights are never sampled here: the replaced TL_PS keeps them (or skips them when
    // the end-user toggle is off).
    if (PtLightIsCharOnly(l))
        l.valid = false;
    return l;
}

PtSurfLightInfo PtSurfLoadCompactLightInfo(uint linearIndex)
{
    return PtEmptyLight();
}

PtSurfLightSample PtSurfSampleLight(PtSurfLightInfo lightInfo, PtSurf surface, float2 uv)
{
    PtLightSample s = PtSampleLight(lightInfo, surface.P, uv, PtLocalRegionMask(surface), PtFlag(DIRECT_FLAG_SPOT_CONE), gDi.localIntensityScale);
    if (s.solidAnglePdf > 0.0f && PtFlag(DIRECT_FLAG_PROJECTOR))
        s.radiance *= PtEvalProjector(gPlRecords, gProjSlots, gSampProjCube, gSampProj2D, lightInfo, surface.P);
    return s;
}

float PtSurfLightSamplePdf(PtSurfLightSample s) { return s.solidAnglePdf; }
bool PtSurfIsAnalyticLightSample(PtSurfLightSample s) { return false; }

void PtSurfGetLightDirDistance(PtSurf surface, PtSurfLightSample s, out float3 o_lightDir, out float o_lightDistance)
{
    o_lightDir = s.dir;
    o_lightDistance = s.dist;
}

// Unshadowed luminance the sample would add to this surface, divided by its solid-angle pdf.
float PtSurfEvalTargetPdf(PtSurfLightSample s, PtSurf surface)
{
    if (!(s.solidAnglePdf > 0.0f) || !PtSurfIsValid(surface))
        return 0.0f;
    if (!PtDirectionContributes(surface, s.dir, gDi.skinWrap, gDi.skinScatterWeight))
        return 0.0f;
    PtBrdfEval e = PtEvalBrdf(surface, s.dir, gDi.skinWrap, gDi.skinScatterWeight, 0.0f);
    float f = PtLuminance(s.radiance) * PtBrdfImportance(surface, e) / s.solidAnglePdf;
    return (f > 0.0f && isfinite(f)) ? f : 0.0f;
}

// Local-light shadow query: matches 559d TraceShadowRays_Checkerboard and 2dc364df PlVisible
// (opaque, accept-first, back-face culled, skip procedural).
bool PtTraceLocalOccluded(RaytracingAccelerationStructure tlas, float3 origin, float3 dir, float tMin, float tMax, uint mask)
{
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
             RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, mask & 0xffu, ray);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_NOTHING;
}

bool PtLocalVisible(PtSurf surface, float3 dir, float dist, float endClearance)
{
    float3 origin = PtDirectRayOrigin(surface, dir, gDi.rayBias, gDi.tlasOriginOffset.xyz);
    float surfaceBias = gDi.rayBias * max(1.0f, surface.viewDepth * 0.1f);
    float tMax = dist - surfaceBias - max(surfaceBias, endClearance);
    // Skip degenerate/non-positive intervals (DXR closed [0, 0] can self-hit; matches 559d guard).
    if (!(tMax > 0.0f))
        return true;
    if (PtTraceLocalOccluded(gSceneNear, origin, dir, 0.0f, tMax, gDi.nearMaskLocal))
        return false;
    if (PtFlag(DIRECT_FLAG_LOCAL_FAR_TLAS) && PtTraceLocalOccluded(gSceneFar, origin, dir, 0.0f, tMax, gDi.farMaskLocal))
        return false;
    return true;
}

bool PtSurfIsVisible(PtSurf surface, PtSurfLightSample s)
{
    return PtLocalVisible(surface, s.dir, s.dist, s.endClearance);
}

// The previous frame's acceleration structure is not kept; the current one stands in for it.
bool PtSurfIsTemporallyVisible(PtSurf currentSurface, PtSurf previousSurface, PtSurfLightSample s)
{
    return PtLocalVisible(previousSurface, s.dir, s.dist, s.endClearance);
}

// BRDF sampling and environment-map sampling are not used (numBrdfSamples == 0, no environment light).
bool PtSurfSampleBrdf(PtSurf surface, inout PtDiRng rng, out float3 dir)
{
    dir = float3(0.0f, 0.0f, 1.0f);
    return false;
}

float PtSurfEvalBrdfPdf(PtSurf surface, float3 dir) { return 0.0f; }

bool PtSurfTraceLocalLight(float3 origin, float3 direction, float tMin, float tMax, out uint o_lightIndex, out float2 o_randXY)
{
    o_lightIndex = 0u;
    o_randXY = 0.0f;
    return false;
}

float PtSurfLocalLightSourcePdf(uint lightIndex) { return 1.0f / float(max(gDi.lightCount, 1u)); }
float2 PtSurfEnvMapRandFromDir(float3 worldDir) { return 0.0f; }
float PtSurfEnvMapPdf(float3 L) { return 0.0f; }

// ---------------------------------------------------------------------------------------------
// Parameter blocks shared by the three passes
// ---------------------------------------------------------------------------------------------
PtDiRuntimeParams PtRuntimeParams()
{
    PtDiRuntimeParams p;
    p.neighborOffsetMask = gDi.neighborOffsetMask;
    p.activeCheckerboardField = 0u;
    p.frameIndex = gDi.frameIndex;
    p.pad1 = 0u;
    return p;
}

PtDiReservoirBufferParams PtReservoirParams()
{
    PtDiReservoirBufferParams p;
    p.reservoirBlockRowPitch = gDi.reservoirBlockRowPitch;
    p.reservoirArrayPitch = gDi.reservoirArrayPitch;
    p.pad1 = 0u;
    p.pad2 = 0u;
    return p;
}

#endif // PT_DIRECT_SURFACE_HLSLI
