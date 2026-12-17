// Independent sparse measurement of the actual depth supplied to RR.
// This compute entry is only selected for hidden diagnostic runs.
#include "mirror.hlsl"
#define DEPTH_RS RS ",UAV(u1),RootConstants(num32BitConstants=1,b1)"
RWByteAddressBuffer depthSamples : register(u1);
cbuffer Stamping : register(b1) { uint serial; };

[RootSignature(DEPTH_RS)]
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
}
