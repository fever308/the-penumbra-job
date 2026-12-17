// Unified Primary Direct Lighting PT -- directional sun: solar-disk sampling, dual-TLAS shadow
// visibility and sun BRDF evaluation.
//
// Solar disk: uniform sampling of the spherical cap of angular radius R (default 0.00465 rad), with the
// paired R2 sequence validated by path-primary/ownership-next/disk_fixture.py:
//   cap = 2 sin^2(R / 2);  dc = cap * u;  cos(theta) = 1 - dc;  sin(theta) = sqrt(dc * (2 - dc))
//   pair = (u, angle) and (1 - u, angle + pi)     -- the second sample mirrors the first through the centre
// The estimator per sample is  sunIrradiance * BRDFcos(dir) * visibility(dir): the cap pdf 1 / Omega
// cancels the disk radiance sunIrradiance / Omega.
//
// Visibility: the near TLAS only covers the surroundings of the camera, so a miss there is NOT clear sky.
// Every near miss is followed by a far-TLAS ray up to 10,000 m (distant buildings and hills).
#ifndef PT_SUN_DIRECT_HLSLI
#define PT_SUN_DIRECT_HLSLI

#include "pt_direct_abi.hlsli"
#include "pl_direct_brdf.hlsli"

#define PT_SUN_R2_A        0.7548776662466927f
#define PT_SUN_R2_B        0.5698402909980532f
#define PT_SUN_SALT_U      104395301u
#define PT_SUN_SALT_THETA  838666507u
#define PT_SUN_MAX_SAMPLES 8u

#define PT_SUN_VIS_LIT      0u
#define PT_SUN_VIS_NEAR_HIT 1u
#define PT_SUN_VIS_FAR_HIT  2u

// Per-pixel phase offset; identical for the two pixels of a horizontal pair (x and x ^ 1).
float PtSunSalt(uint2 p, uint h)
{
    uint k = (p.y * 2654435769u) ^ (p.x >> 1u) ^ h;
    k = (k ^ (k >> 16u)) * 2146121005u;
    k = (k ^ (k >> 15u)) * 2221713035u;
    k ^= k >> 16u;
    return (float(k & 0x7fffffu) + 0.5f) / 8388608.0f;
}

float PtSunCap(float angularRadius)
{
    float s = sin(0.5f * angularRadius);
    return 2.0f * s * s;
}

// (u, angle) of phase i for a pixel; the mirrored sample of the pair is (1 - u, angle + pi).
void PtSunPhase(uint2 pixel, uint phase, out float u, out float angle)
{
    float i = float(phase & 4095u);
    u = frac(PT_SUN_R2_A * i + PtSunSalt(pixel, PT_SUN_SALT_U));
    angle = PT_TWO_PI * frac(PT_SUN_R2_B * i + PtSunSalt(pixel, PT_SUN_SALT_THETA));
}

// Direction inside the solar cap. normalizedRadius is the tangent-plane radius in units of the disk
// radius (0 centre .. 1 limb), the quantity disk_fixture.py checks.
float3 PtSunCapDirection(float3 sunDir, float3 t1, float3 t2, float cap, float angularRadius,
                         float u, float angle, out float2 disk)
{
    float dc = cap * u;
    float cosT = 1.0f - dc;
    float sinT = sqrt(dc * (2.0f - dc));
    float nr = sinT / (cosT * tan(angularRadius));
    float ca = cos(angle);
    float sa = sin(angle);
    disk = float2(ca, sa) * nr;
    return normalize(sunDir * cosT + (t1 * ca + t2 * sa) * sinT);
}

// Shadow-ray origin: pushed off the surface along the normal on the lit side, scaled with distance so
// the offset survives the depth-buffer reconstruction error; wrap-region rays (skin, N.L <= 0) start a
// little inside along the ray instead, so thin features let light through and thick ones do not.
float3 PtDirectRayOrigin(PtDirectSurface s, float3 dir, float rayBias, float3 tlasOriginOffset)
{
    float scale = max(1.0f, s.viewDepth * 0.1f);
    float3 o = (dot(s.N, dir) > 0.0f) ? s.P + s.N * (rayBias * scale) : s.P + dir * (0.03f + rayBias * scale);
    return o + tlasOriginOffset;
}

bool PtTraceOccluded(RaytracingAccelerationStructure tlas, float3 origin, float3 dir, float tMin, float tMax, uint mask)
{
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, mask & 0xffu, ray);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_NOTHING;
}

// Dual-TLAS sun visibility. Returns PT_SUN_VIS_*; the far ray starts at tMaxNear so coarse
// far-TLAS LOD/terrain proxies overlapping the near TLAS cannot self-intersect near the camera.
uint PtTraceSun(RaytracingAccelerationStructure nearTlas, RaytracingAccelerationStructure farTlas,
                float3 origin, float3 dir, float tMaxNear, float tMaxFar, uint maskNear, uint maskFar)
{
    if (PtTraceOccluded(nearTlas, origin, dir, 0.0f, tMaxNear, maskNear))
        return PT_SUN_VIS_NEAR_HIT;
    float tMinFar = max(tMaxNear, 0.0f);
    if (tMinFar < tMaxFar && PtTraceOccluded(farTlas, origin, dir, tMinFar, tMaxFar, maskFar))
        return PT_SUN_VIS_FAR_HIT;
    return PT_SUN_VIS_LIT;
}

struct PtSunResult
{
    float3 diffuse;      // demodulated direct sun diffuse
    float3 specular;     // direct sun specular radiance
    float  visibility;   // mean visibility of the traced disk samples (0 for a surface facing away)
    uint   raysNear;
    uint   raysFar;
    uint   nearHits;
    uint   farHits;
    uint   lit;
};

PtSunResult PtEmptySunResult()
{
    PtSunResult r;
    r.diffuse = 0.0f; r.specular = 0.0f; r.visibility = 0.0f;
    r.raysNear = 0u; r.raysFar = 0u; r.nearHits = 0u; r.farHits = 0u; r.lit = 0u;
    return r;
}

PtSunResult PtEvalSun(RaytracingAccelerationStructure nearTlas, RaytracingAccelerationStructure farTlas,
                      PtDirectSurface s, uint2 pixel, PtDirectDiCB cb)
{
    PtSunResult r = PtEmptySunResult();

    float fade = saturate(s.regionFade);
    float3 sunE = max(cb.sunIrradianceAndFade.rgb, 0.0f) * (cb.sunIntensityScale * fade);
    float3 sunDir = cb.sunDirAndRadius.xyz;
    float dirLen2 = dot(sunDir, sunDir);
    // Interior (regionFade == 0), no sun, or an unusable direction: no rays at all.
    if (!(fade > 0.0f) || !(PtLuminance(sunE) > 0.0f) || !(dirLen2 > 0.25f) || !all(isfinite(sunE)))
        return r;
    sunDir *= rsqrt(dirLen2);

    float radius = clamp(cb.sunDirAndRadius.w, 1.0e-5f, 0.1f);
    float cap = PtSunCap(radius);
    float3 t1, t2;
    PtBasis(sunDir, t1, t2);

    uint count = clamp(cb.sunSampleCount, 1u, PT_SUN_MAX_SAMPLES);
    uint pairs = (count + 1u) / 2u;
    float visSum = 0.0f;
    uint traced = 0u;

    for (uint i = 0u; i < count; i++)
    {
        float u, angle;
        PtSunPhase(pixel, cb.frameIndex * pairs + (i >> 1u), u, angle);
        if ((i & 1u) != 0u)
        {
            u = 1.0f - u;
            angle += PT_PI;
        }
        float2 disk;
        float3 dir = PtSunCapDirection(sunDir, t1, t2, cap, radius, u, angle, disk);
        if (!PtDirectionContributes(s, dir, cb.skinWrap, cb.skinScatterWeight))
            continue;

        float3 origin = PtDirectRayOrigin(s, dir, cb.rayBias, cb.tlasOriginOffset.xyz);
        uint vis = PtTraceSun(nearTlas, farTlas, origin, dir, cb.sunTMaxNear, cb.sunTMaxFar, cb.nearMaskSun, cb.farMaskSun);
        traced++;
        r.raysNear++;
        if (vis == PT_SUN_VIS_NEAR_HIT)
        {
            r.nearHits++;
            continue;
        }
        r.raysFar++;
        if (vis == PT_SUN_VIS_FAR_HIT)
        {
            r.farHits++;
            continue;
        }
        r.lit++;
        visSum += 1.0f;
        PtBrdfEval e = PtEvalBrdf(s, dir, cb.skinWrap, cb.skinScatterWeight, radius);
        r.diffuse += sunE * e.diffuse;
        r.specular += sunE * e.specular;
    }

    float inv = 1.0f / float(count);
    r.diffuse *= inv;
    r.specular *= inv;
    r.visibility = (traced > 0u) ? visSum / float(traced) : 0.0f;
    return r;
}

#endif // PT_SUN_DIRECT_HLSLI
