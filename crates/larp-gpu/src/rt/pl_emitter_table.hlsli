// Unified Primary Direct Lighting PT -- local-light emitter table.
//
// Decodes the live plRecords buffer (248 x 512 B) and its 384 x 16 B palette, and importance-samples the
// emitters as finite area lights so that shadow rays produce soft penumbras:
//   kind 0 point / kind 1 spot : sphere of radius r, uniform sampling of the cone it subtends
//   kind 2 capsule             : tube of radius r and length 2h, uniform sampling of the half cylinder
//                                facing the surface (a line segment when r is tiny)
//   kind 3 rectangle           : approximated by the sphere of radius r (not expanded, see README)
//
// Field layout and the native attenuation terms were read from TL_PS 1cd9bc634417a981:
//   irradiance(d) = palette.rgb * palette.w * (I88 * r^2) / d^2 * window * nearFade * cone * radial
//   window   = saturate(1 - (cutoff * d^2)^2)^2          cutoff = half @ +12 = 1 / range^2
//   nearFade = saturate(K * d^2 + B)                     K = half @ +60, B = float @ +56
//   cone     = t * (t^4 * (3 - 2 t^2) + t - t^2),  t = saturate(dot(axis, -L) * scale + offset)   (halves @ +28)
// I88 * r^2 is 0.9989 or 1 in nearly every captured record (two Night records: 2.09 and 2.36), so
// palette.rgb * w is close to the radiant intensity; PtLoadLight multiplies by I88 * r^2 exactly.
//
// A light sample is a pure function of (record, surface position, uv): that is what ReSTIR DI stores.
#ifndef PL_EMITTER_TABLE_HLSLI
#define PL_EMITTER_TABLE_HLSLI

#include "pt_direct_abi.hlsli"
#include "pl_direct_brdf.hlsli"

// Minimum emitter-end shadow-ray clearance for spot lights (m). Kept out of pt_direct_abi.hlsli so
// the host ABI define list stays untouched. Vehicle headlights (e.g. radius 0.02 m, emitterOffset
// 0.051 m, trim 0.01 m, atlas_slot 511) sit recessed behind their housing/glass lens; 0.25 m clears
// lenses/bezels even at oblique angles (~0.15 m / cos 50 deg) while keeping real blockers crisp.
#define PT_LOCAL_SPOT_CLEARANCE 0.25f

struct PtLight
{
    float3 pos;          // camera-relative record position
    float  radius;
    float3 axis;         // unit axis (spot forward / capsule direction)
    float  halfLen;      // capsule half length (0 for point and spot)
    float3 intensity;    // radiant intensity: irradiance at distance d is intensity / d^2
    float  cutoff;       // 1 / range^2
    float3 center;       // emitter centre (spots: pos + axis * emitterOffset)
    float  coneScale;
    float  coneOffset;
    float  nearFadeK;
    float  nearFadeB;
    float  radialNear;   // spot radial mask slopes (0 = no mask)
    float  radialFar;
    float  radialScale;
    float  radialStart;
    float  trim;         // authored endpoint trim (half @ +104, m), matching 559d / PlEvaluate
    uint   index;        // record slot 0..247
    uint   kind;
    uint   flags;        // record word +24
    bool   valid;
};

struct PtLightSample
{
    float3 dir;            // unit, surface -> sampled emitter point
    float  dist;           // distance to the sampled point
    float3 radiance;       // emitted radiance toward the surface, all native fades included
    float  solidAnglePdf;  // 0 = no sample
    float  endClearance;   // emitter-end tMax pull-back (m) to clear the light's own housing/lens
};

float PtF16(uint u)
{
    return f16tof32(u & 0xffffu);
}

PtLight PtEmptyLight()
{
    PtLight l;
    l.pos = 0.0f; l.radius = 0.0f; l.axis = float3(0.0f, 0.0f, 1.0f); l.halfLen = 0.0f;
    l.intensity = 0.0f; l.cutoff = 0.0f; l.center = 0.0f;
    l.coneScale = 0.0f; l.coneOffset = 1.0f; l.nearFadeK = 0.0f; l.nearFadeB = 1.0f;
    l.radialNear = 0.0f; l.radialFar = 0.0f; l.radialScale = 0.0f; l.radialStart = 0.0f;
    l.trim = 0.0f;
    l.index = 0u; l.kind = 0u; l.flags = 0u; l.valid = false;
    return l;
}

PtLightSample PtEmptyLightSample()
{
    PtLightSample s;
    s.dir = float3(0.0f, 0.0f, 1.0f);
    s.dist = 0.0f;
    s.radiance = 0.0f;
    s.solidAnglePdf = 0.0f;
    s.endClearance = 0.0f;
    return s;
}

bool PtLightIsCharOnly(PtLight l)
{
    return (l.flags & PT_DIRECT_PL_FLAG_CHAR_ONLY) != 0u;
}

PtLight PtLoadLight(ByteAddressBuffer records, ByteAddressBuffer palette, uint index)
{
    PtLight l = PtEmptyLight();
    if (index >= PT_DIRECT_PL_RECORDS)
        return l;

    l.index = index;
    uint addr = index * PT_DIRECT_PL_STRIDE;
    uint4 a = records.Load4(addr);             // pos.xyz, w12
    uint4 b = records.Load4(addr + 16u);       // b.x palette, b.y axis xy, b.z axis z + flags + kind, b.w cone
    uint  w44 = records.Load(addr + 44u);      // radius | capsule length
    uint2 e = records.Load2(addr + 56u);       // f56 nearFade bias, w60 nearFade scale
    uint2 f = records.Load2(addr + 64u);       // w64 emitter offset (hi8), w68 radial slopes
    uint2 g = records.Load2(addr + 88u);       // f88 I88, w92 radial ramp
    uint  w104 = records.Load(addr + 104u);    // trim (lo16 f16) | region (hi16)

    l.pos = asfloat(a.xyz);
    l.cutoff = PtF16(a.w);
    l.flags = b.z;
    l.kind = b.z >> 30u;
    l.radius = PtF16(w44);
    float fullLen = PtF16(w44 >> 16u);
    l.halfLen = (l.kind == PT_DIRECT_PL_KIND_CAPSULE) ? 0.5f * fullLen : 0.0f;

    float3 axisRaw = float3(PtF16(b.y), PtF16(b.y >> 16u), PtF16(b.z));
    float axisLen2 = dot(axisRaw, axisRaw);
    l.axis = (axisLen2 > 1.0e-12f && isfinite(axisLen2)) ? axisRaw * rsqrt(axisLen2) : float3(0.0f, 0.0f, 1.0f);

    l.coneScale = PtF16(b.w);
    l.coneOffset = PtF16(b.w >> 16u);
    l.nearFadeB = asfloat(e.x);
    l.nearFadeK = PtF16(e.y);
    float emitterOffset = (l.kind == PT_DIRECT_PL_KIND_SPOT) ? float(f.x >> 24u) * (1.0f / 255.0f) : 0.0f;
    l.center = l.pos + l.axis * emitterOffset;
    l.radialNear = PtF16(f.y);
    l.radialFar = PtF16(f.y >> 16u);
    l.radialScale = PtF16(g.y);
    l.radialStart = PtF16(g.y >> 16u);
    float trimRaw = PtF16(w104);
    l.trim = isfinite(trimRaw) ? max(trimRaw, 0.0f) : 0.0f;

    float i88 = asfloat(g.x);
    uint palIndex = b.x & 511u;
    float4 pal = (palIndex < PT_DIRECT_PL_PALETTE_ENTRIES) ? asfloat(palette.Load4(palIndex * 16u)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    l.intensity = pal.rgb * pal.w * (i88 * l.radius * l.radius);

    bool finiteAll = all(isfinite(l.pos)) && isfinite(l.cutoff) && isfinite(l.radius) && isfinite(i88)
                  && all(isfinite(l.intensity)) && isfinite(l.halfLen)
                  && isfinite(l.coneScale) && isfinite(l.coneOffset) && isfinite(l.nearFadeK) && isfinite(l.nearFadeB);
    l.valid = finiteAll && i88 > 0.0f && l.cutoff > 0.0f && l.radius > 0.0f
           && all(l.intensity >= 0.0f) && any(l.intensity > 0.0f);
    return l;
}

float PtLightWindow(float cutoff, float d2)
{
    float x = cutoff * d2;
    float w = saturate(1.0f - x * x);
    return w * w;
}

float PtSpotCone(PtLight l, float3 lightToSurfaceDir)
{
    float t = saturate(saturate(dot(l.axis, lightToSurfaceDir)) * l.coneScale + l.coneOffset);
    float t2 = t * t;
    return t * (t2 * t2 * (3.0f - 2.0f * t2) + t - t2);
}

float PtSpotRadial(PtLight l, float3 surfaceMinusPos)
{
    float z = dot(l.axis, surfaceMinusPos);
    float ns = saturate(max(0.0f, z - l.radialStart) * l.radialScale);
    ns = ns * ns * (3.0f - 2.0f * ns);
    float k = lerp(l.radialFar, l.radialNear, ns);
    float x = saturate(k * length(surfaceMinusPos - l.axis * z));
    return 1.0f - x * x * (3.0f - 2.0f * x);
}

// Closest point of the capsule axis segment to P.
float3 PtCapsuleClosest(PtLight l, float3 P)
{
    float t = clamp(dot(P - l.pos, l.axis), -l.halfLen, l.halfLen);
    return l.pos + l.axis * t;
}

// All surface-position dependent fades of a light, evaluated toward the emitter centre (not the sampled
// point), so they are smooth and independent of uv. regionMask: 0 outside the interior region .. 1 inside.
float PtLightFade(PtLight l, float3 P, float regionMask, bool spotCone)
{
    float3 ref = (l.kind == PT_DIRECT_PL_KIND_CAPSULE) ? PtCapsuleClosest(l, P) : l.pos;
    float3 toSurface = P - ref;
    float d2 = dot(toSurface, toSurface);
    float fade = PtLightWindow(l.cutoff, d2) * saturate(l.nearFadeK * d2 + l.nearFadeB);
    if (fade <= 0.0f)
        return 0.0f;
    if (l.kind == PT_DIRECT_PL_KIND_SPOT && spotCone)
    {
        fade *= PtSpotCone(l, toSurface * rsqrt(max(d2, 1.0e-12f)));
        fade *= PtSpotRadial(l, toSurface);
    }
    if ((l.flags & PT_DIRECT_PL_FLAG_REGION_FADE) != 0u)
        fade *= regionMask;
    if ((l.flags & PT_DIRECT_PL_FLAG_INV_REGION_FADE) != 0u)
        fade *= 1.0f - regionMask;
    return fade;
}

// Sphere emitter: uniform direction inside the cone the sphere subtends from P.
PtLightSample PtSampleSphere(float3 center, float radius, float3 intensity, float3 P, float2 u)
{
    PtLightSample s = PtEmptyLightSample();
    float3 toC = center - P;
    float d2 = dot(toC, toC);
    if (!(d2 > 1.0e-10f))
        return s;
    float d = sqrt(d2);
    float r = min(radius, 0.99f * d);                // a surface inside the emitter sees a slightly smaller one
    float sin2Max = (r * r) / d2;
    float cosMax = sqrt(1.0f - sin2Max);
    float oneMinusCosMax = sin2Max / (1.0f + cosMax); // stable for tiny emitters
    float dc = u.x * oneMinusCosMax;
    float cosT = 1.0f - dc;
    float sinT = sqrt(dc * (2.0f - dc));
    float phi = PT_TWO_PI * u.y;
    float3 w = toC / d;
    float3 t, b;
    PtBasis(w, t, b);
    s.dir = normalize(w * cosT + (t * cos(phi) + b * sin(phi)) * sinT);
    s.dist = max(d * cosT - sqrt(max(r * r - d2 * sinT * sinT, 0.0f)), 1.0e-4f);
    s.radiance = intensity / (PT_PI * r * r);
    s.solidAnglePdf = 1.0f / (PT_TWO_PI * oneMinusCosMax);
    return s;
}

// Capsule emitter: uniform point on the half cylinder that faces P.
// Radiance L = I / (4 h r): the tube seen side-on from far away has intensity L * (2h * 2r) = I.
PtLightSample PtSampleCapsule(PtLight l, float3 P, float2 u)
{
    PtLightSample s = PtEmptyLightSample();
    float h = l.halfLen;
    float r = l.radius;
    float3 c = l.pos + l.axis * ((2.0f * u.x - 1.0f) * h);
    float3 w = P - c;
    float3 wPerp = w - l.axis * dot(w, l.axis);
    float perpLen2 = dot(wPerp, wPerp);
    float3 e1, e2;
    if (perpLen2 > 1.0e-12f)
    {
        e1 = wPerp * rsqrt(perpLen2);
        e2 = cross(l.axis, e1);
    }
    else
    {
        PtBasis(l.axis, e1, e2);
    }
    float phi = (u.y - 0.5f) * PT_PI;
    float3 n = e1 * cos(phi) + e2 * sin(phi);
    float3 toP = (c + n * r) - P;
    float dist2 = dot(toP, toP);
    if (!(dist2 > 1.0e-10f))
        return s;
    float dist = sqrt(dist2);
    float3 dir = toP / dist;
    float cosL = dot(n, -dir);
    if (!(cosL > 1.0e-6f))
        return s;
    s.dir = dir;
    s.dist = dist;
    s.radiance = l.intensity / (4.0f * h * r);
    s.solidAnglePdf = dist2 / (cosL * (2.0f * h * PT_PI * r));
    return s;
}

// regionMask: 0 outside the interior region .. 1 inside (the host passes 1 - sun regionFade).
PtLightSample PtSampleLight(PtLight l, float3 P, float2 u, float regionMask, bool spotCone, float intensityScale)
{
    PtLightSample s = PtEmptyLightSample();
    if (!l.valid)
        return s;
    float fade = PtLightFade(l, P, regionMask, spotCone) * intensityScale;
    if (!(fade > 0.0f))
        return s;
    if (l.kind == PT_DIRECT_PL_KIND_CAPSULE && l.halfLen > 1.0e-4f)
        s = PtSampleCapsule(l, P, u);
    else
        s = PtSampleSphere(l.center, l.radius, l.intensity, P, u);
    s.radiance *= fade;
    s.endClearance = (l.kind == PT_DIRECT_PL_KIND_SPOT) ? max(l.trim, PT_LOCAL_SPOT_CLEARANCE) : l.trim;
    if (!(s.solidAnglePdf > 0.0f) || !isfinite(s.solidAnglePdf) || !all(isfinite(s.radiance)))
        return PtEmptyLightSample();
    return s;
}

// Per-light projector texture (plRecord +0x30 d.x & 0x00FFFFFF), matching PlProjected (75aa / 1cd9).
// projSlots (t10) stores 248 x uint2: .x = (shape << 24) | projectorId (shape 1 = 2D, 2 = Cube),
// .y = private descriptor heap slot copied via HostHeap::pt_projection_copy (0 = unresolved -> 1.0).
// Pure function of (record, P), independent of sampling uv so ReSTIR DI reuse stays unbiased.
float3 PtEvalProjector(ByteAddressBuffer records, ByteAddressBuffer projSlots,
                       SamplerState sampCube, SamplerState samp2D, PtLight l, float3 P)
{
    if (l.index >= PT_DIRECT_PL_RECORDS || l.kind > 2u)
        return float3(1.0f, 1.0f, 1.0f);
    uint2 entry = projSlots.Load2(l.index * 8u);
    if (entry.y == 0u)
        return float3(1.0f, 1.0f, 1.0f);

    uint addr = l.index * PT_DIRECT_PL_STRIDE;
    uint2 d = records.Load2(addr + 48u); // +0x30 projector_id | capsuleBlend<<24, +0x34 proj_fade_slope (lo16)
    uint projId = d.x & 0x00ffffffu;
    uint shape = (l.kind == PT_DIRECT_PL_KIND_SPOT) ? 1u : 2u;
    if (projId == 0u || entry.x != (projId | (shape << 24u)))
        return float3(1.0f, 1.0f, 1.0f);

    float3 centerDelta = l.pos - P;
    float3 delta = (l.kind == PT_DIRECT_PL_KIND_CAPSULE) ? (PtCapsuleClosest(l, P) - P) : centerDelta;
    float d2 = dot(delta, delta);
    float slope = PtF16(d.y);
    float start = asfloat(records.Load(addr + 100u)); // +0x64 proj_fade_start
    float fade = mad(slope, d2, start);
    if (!isfinite(slope) || !isfinite(start) || !isfinite(fade) || fade >= 1.0f)
        return float3(1.0f, 1.0f, 1.0f);

    uint2 packedUp = records.Load2(addr + 32u); // +0x20 up.xy, +0x24 up.z (lo16)
    float3 upRaw = float3(PtF16(packedUp.x), PtF16(packedUp.x >> 16u), PtF16(packedUp.y));
    float upLen2 = dot(upRaw, upRaw);
    if (!isfinite(upLen2) || upLen2 < 1.0e-6f)
        return float3(1.0f, 1.0f, 1.0f);
    float3 up = upRaw * rsqrt(upLen2);
    float3 right = cross(l.axis, up);
    if (!all(isfinite(right)) || dot(right, right) < 1.0e-6f)
        return float3(1.0f, 1.0f, 1.0f);

    float3 wi = delta * rsqrt(max(d2, 1.0e-12f));
    float3 sampled;
    [branch] if (l.kind == PT_DIRECT_PL_KIND_SPOT)
    {
        uint w40 = records.Load(addr + 40u);  // +0x28 spread.xy
        uint w112 = records.Load(addr + 112u); // +0x70 proj_scale.xy
        float2 spread = float2(PtF16(w40), PtF16(w40 >> 16u));
        float2 scale = float2(PtF16(w112), PtF16(w112 >> 16u));
        float axial = dot(l.axis, wi);
        float denom = spread.y * axial;
        if (!(axial < 0.0f) || !isfinite(denom) || abs(denom) < 1.0e-6f || !all(isfinite(float3(scale, spread.x))))
            return float3(1.0f, 1.0f, 1.0f);
        float2 xy = spread.x * float2(dot(right, wi), dot(up, wi));
        float2 uv = mad(float2(0.5f, -0.5f) * scale, xy / denom, 0.5f);
        if (!all(isfinite(uv)))
            return float3(1.0f, 1.0f, 1.0f);
        Texture2D<float4> spotMask = ResourceDescriptorHeap[NonUniformResourceIndex(entry.y)];
        sampled = spotMask.SampleLevel(samp2D, uv, 0.0f).rgb;
    }
    else
    {
        float3 v = wi;
        if (l.kind == PT_DIRECT_PL_KIND_CAPSULE)
            v = mad(float(d.x >> 24u) * (1.0f / 255.0f), centerDelta - delta, delta);
        float3 localDir = float3(dot(right, v), -dot(up, v), dot(l.axis, v));
        float major = max(abs(localDir.x), max(abs(localDir.y), abs(localDir.z)));
        if (!all(isfinite(localDir)) || !(major > 1.0e-6f))
            return float3(1.0f, 1.0f, 1.0f);
        TextureCube<float4> cubeMask = ResourceDescriptorHeap[NonUniformResourceIndex(entry.y)];
        sampled = cubeMask.SampleLevel(sampCube, localDir / major, 0.0f).rgb;
    }
    if (!all(isfinite(sampled)))
        return float3(1.0f, 1.0f, 1.0f);
    sampled = saturate(sampled);
    uint tint = records.Load(addr + 64u) & 0x00ffffffu; // +0x40 tint_rgb (hi8 is emitterOffset)
    if (tint != 0u)
    {
        float3 color = float3(float(tint & 255u), float((tint >> 8u) & 255u), float(tint >> 16u));
        sampled = sampled.r * saturate(mad(color, 1.0f / 255.0f, 1.0f - sampled.g));
    }
    return lerp(sampled, 1.0f, saturate(fade));
}

#endif // PL_EMITTER_TABLE_HLSLI
