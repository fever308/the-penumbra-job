// Optional full-grid diagnostic for the near TLAS. No title UAV writes.
// Root t2 is an acceleration structure GPU VA held by the recording list.
#define RS "RootConstants(num32BitConstants=24,b0)," \
           "DescriptorTable(SRV(t0,numDescriptors=2),UAV(u0,numDescriptors=1)),SRV(t2)"

cbuffer Frame : register(b0)
{
    uint2 size;
    uint reversedZ;
    uint instanceMask;
    float2 jitterPixels;
    float nearPlane;
    float farPlane;
    float3 rightAxis;
    float invScaleX;
    float3 upAxis;
    float invScaleY;
    float3 backAxis;
    float projA;
    float projB;
    float maxDistance;
    float relativeBias;
    float minDistance;
};

Texture2D<float> hardwareDepth : register(t0);
Texture2D<float4> normalRoughness : register(t1);
RaytracingAccelerationStructure nearScene : register(t2);
RWTexture2D<float> hitDistance : register(u0);
static const float Miss = 65504.0f;

float traceMirror(uint2 p)
{
    float d = hardwareDepth.Load(int3(p, 0));
    if (!isfinite(d) || d < 0.0f || d > 1.0f || d == (reversedZ != 0u ? 0.0f : 1.0f))
        return Miss;
    float3 n = normalRoughness.Load(int3(p, 0)).xyz;
    float nn = dot(n, n);
    if (!isfinite(nn) || nn < 0.95f || nn > 1.05f)
        return Miss;
    n *= rsqrt(nn);

    // Row-vector D3D projection [A,-1] [B,0]. Depth = B / (-viewZ) - A.
    float denom = d + projA;
    if (denom == 0.0f)
        return Miss;
    float z = projB / denom;
    if (!isfinite(z) || z < nearPlane * 0.999f || z > farPlane * 1.001f)
        return Miss;
    // FFX jitter is expressed in raster pixels before NGX sign adaptation.
    float2 uv = (float2(p) + 0.5f - jitterPixels) / float2(size);
    float2 ndc = uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
    float3 primaryRay = ndc.x * invScaleX * rightAxis + ndc.y * invScaleY * upAxis - backAxis;
    float3 primary = z * primaryRay;
    float3 direction = normalize(reflect(normalize(primaryRay), n));
    if (!all(isfinite(primary)) || !all(isfinite(direction)))
        return Miss;

    // The title's near scene uses camera-relative world axes. Its ordinary
    // opaque reflection offsets the primary point 0.0005 toward the camera.
    RayDesc ray;
    ray.Origin = primary * (1.0f - relativeBias);
    ray.Direction = direction;
    ray.TMin = minDistance;
    ray.TMax = maxDistance;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES |
             RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(nearScene, RAY_FLAG_NONE, instanceMask, ray);
    while (query.Proceed()) {}
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return Miss;
    // Measure from the original primary surface and retain the nearest hit.
    float t = query.CommittedRayT();
    float result = length(t * direction - relativeBias * primary);
    return isfinite(result) && result >= minDistance && result < Miss ? result : Miss;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= size))
        return;
    hitDistance[tid.xy] = traceMirror(tid.xy);
}
