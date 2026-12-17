// Validation entry only. The production main and DXIL stay unchanged.
#include "mirror.hlsl"
#define VALIDATION_RS RS ",UAV(u1),RootConstants(num32BitConstants=1,b1)"
RWByteAddressBuffer mirrorCounters : register(u1);
cbuffer Sampling : register(b1) { uint sampleTick; };

void countSample(uint slot)
{
    mirrorCounters.InterlockedAdd(4u * slot, 1u);
}

void inspectSample(uint2 pixel, float result)
{
    // One lane per 16x16 tile, visiting every local position in 256 ticks.
    uint lane = (pixel.x & 15u) + ((pixel.y & 15u) << 4u);
    if (lane != ((sampleTick * 157u + 31u) & 255u))
        return;

    // All samples partition into sky, invalid depth, no normal, miss,
    // invalid distance or valid hit. Counter 7 overlaps the last three.
    countSample(0u);
    float d = hardwareDepth.Load(int3(pixel, 0));
    if (d == (reversedZ != 0u ? 0.0f : 1.0f))
    {
        countSample(1u);
        return;
    }
    float denom = d + projA;
    float z = (denom != 0.0f) ? projB / denom : 0.0f;
    if (!isfinite(d) || d < 0.0f || d > 1.0f || !isfinite(z) ||
        z < nearPlane * 0.999f || z > farPlane * 1.001f)
    {
        countSample(2u);
        return;
    }
    float3 n = normalRoughness.Load(int3(pixel, 0)).xyz;
    float nn = dot(n, n);
    if (!isfinite(nn) || nn < 0.95f || nn > 1.05f)
    {
        countSample(3u);
        return;
    }
    float2 uv = (float2(pixel) + 0.5f - jitterPixels) / float2(size);
    float2 ndc = uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
    float3 ray = ndc.x * invScaleX * rightAxis + ndc.y * invScaleY * upAxis - backAxis;
    if (dot(n, ray) >= 0.0f)
        countSample(7u);

    // Round exactly to the scalar guide's FP16 precision before binning.
    float t = f16tof32(f32tof16(result));
    if (t == Miss)
        countSample(4u);
    else if (!isfinite(t) || t <= 0.0f || t > Miss)
        countSample(5u);
    else
    {
        countSample(6u);
        uint bin = t < 0.01f ? 8u : t < 0.1f ? 9u : t < 1.0f ? 10u :
                   t < 5.0f ? 11u : t < 10.0f ? 12u : t < 25.0f ? 13u :
                   t < 100.0f ? 14u : 15u;
        countSample(bin);
    }
}

[RootSignature(VALIDATION_RS)]
[numthreads(8, 8, 1)]
void validate(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= size))
        return;
    float result = traceMirror(tid.xy);
    hitDistance[tid.xy] = result;
    inspectSample(tid.xy, result);
}
