// SPDX-License-Identifier: GPL-3.0-or-later
// Clean-room primary-sample-space replay RNG adapter backed by penumbra_restir_pt.hlsli.
// Reuses a seed (never previous radiance or a stale hit position) at a new receiver.
// Preserves the wire-compatible MurmurHash3_x86_32 shading counter offset (+4).
#ifndef PJ_RANDOM_REPLAY_HLSLI
#define PJ_RANDOM_REPLAY_HLSLI
#include "penumbra_restir_pt.hlsli"

uint pjMix(uint a)
{
    a ^= a >> 16u;
    a *= 0x7feb352du;
    a ^= a >> 15u;
    a *= 0x846ca68bu;
    return a ^ (a >> 16u);
}

float2 pjRandomPair(inout PtPathRng randomState)
{
    float u = PtPathRngNext(randomState);
    float v = PtPathRngNext(randomState);
    return float2(u, v);
}

float3 pjCos(float3 n, float2 u)
{
    float3 basis = abs(n.z) < 0.999f ? float3(0, 0, 1) : float3(0, 1, 0);
    float3 t = normalize(cross(basis, n));
    float s, c;
    sincos(6.283185307179586f * u.y, s, c);
    return sqrt(u.x) * (c * t + s * cross(n, t)) + sqrt(saturate(1.0f - u.x)) * n;
}

float3 pjNextDirection(float3 n, uint seed)
{
    PtPathRng stream = PtPathRngFromSeed(seed, 8u);
    return pjCos(n, pjRandomPair(stream));
}
#endif
