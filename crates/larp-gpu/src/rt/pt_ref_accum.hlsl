// Pre-H Multi-Frame Reference Diffuse Accumulator — REF2 (Audit Item 10 + A5).
// Captures G's raw pre-H RGB9E5 diffuse output (66198d56.1920x1088.42) right BEFORE
// 34fb51b8 (H) runs — zero G edits, completely bypassing H temporal filtering & DLSS-RR.
//
// REF2 stores 32 B/px (2 x float4 = 66,846,720 B at 1920x1088) for per-pixel mean,
// exact Bessel-corrected sample variance, standard error of the mean, and Welch's z-score:
//   base +  0: float4(sumR, sumG, sumB, count)
//   base + 16: float4(sumLumaSq, sumR2, sumG2, sumB2)
//   where base = (dt.y * width + dt.x) << 5u, luma = dot(c, float3(0.2126, 0.7152, 0.0722)).
//
// Root signature (3 parameters = 5 root DWORDs; 0 static samplers):
//   Param 0: ROOT_CBV   b0, space0 (RefAccumCB, 32 B, 256-byte aligned GPU VA)
//   Param 1: SRV_TABLE  t0, space0 (1 descriptor: Texture2D<float4> bound as DXGI_FORMAT_R9G9B9E5_SHAREDEXP)
//   Param 2: ROOT_UAV   u0, space0 (RWByteAddressBuffer accumBuf, width * height * 32 B = 66,846,720 B @ 1920x1088)
//
// Dispatch: Dispatch((width + 7) / 8, (height + 7) / 8, 1)  [numthreads(8, 8, 1)]
// Compile:  dxc.exe -nologo -E main -T cs_6_6 -HV 2021 -O3 -Qstrip_reflect -Fo pt_ref_accum.dxil -Fc pt_ref_accum.asm pt_ref_accum.hlsl

static const uint   REF_ACCUM_FLAG_RESET = 1u;
static const float3 REF_LUMA_WEIGHTS     = float3(0.2126f, 0.7152f, 0.0722f);

cbuffer RefAccumCB : register(b0, space0)
{
    uint  width;    // +0x00: surface width  (e.g. 1920)
    uint  height;   // +0x04: surface height (e.g. 1088)
    uint  flags;    // +0x08: bit0 = reset (overwrite both float4s instead of adding)
    uint  _pad0;    // +0x0C: reserved (0)
    float expScale; // +0x10: optional linear scale (<= 0 or non-finite defaults to 1.0f)
    float _pad1;    // +0x14: reserved (0.0f)
    float _pad2;    // +0x18: reserved (0.0f)
    float _pad3;    // +0x1C: reserved (0.0f)
};

Texture2D<float4> preHDiffTex : register(t0, space0);
RWByteAddressBuffer accumBuf  : register(u0, space0);

[numthreads(8, 8, 1)]
void main(uint3 dt : SV_DispatchThreadID)
{
    if (dt.x >= width || dt.y >= height)
        return;

    float3 c = preHDiffTex.Load(int3(dt.xy, 0)).rgb;
    float scale = (isfinite(expScale) && expScale > 0.0f) ? expScale : 1.0f;
    c *= scale;

    float  luma = dot(c, REF_LUMA_WEIGHTS);
    float4 sq   = float4(luma * luma, c * c);
    bool   valid = all(isfinite(c)) && all(c >= 0.0f) && all(isfinite(sq));

    uint base = (dt.y * width + dt.x) << 5u;

    if ((flags & REF_ACCUM_FLAG_RESET) != 0u)
    {
        float4 initSum = valid ? float4(c, 1.0f) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 initSq  = valid ? sq              : float4(0.0f, 0.0f, 0.0f, 0.0f);
        accumBuf.Store4(base,       asuint(initSum));
        accumBuf.Store4(base + 16u, asuint(initSq));
        return;
    }

    if (!valid)
        return;

    float4 prevSum = asfloat(accumBuf.Load4(base));
    float4 prevSq  = asfloat(accumBuf.Load4(base + 16u));

    bool prevOk = all(isfinite(prevSum)) && all(prevSum >= 0.0f)
               && all(isfinite(prevSq))  && all(prevSq >= 0.0f);
    if (!prevOk)
    {
        prevSum = float4(0.0f, 0.0f, 0.0f, 0.0f);
        prevSq  = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float4 nextSum = prevSum + float4(c, 1.0f);
    float4 nextSq  = prevSq  + sq;

    if (all(isfinite(nextSum)) && all(isfinite(nextSq)))
    {
        accumBuf.Store4(base,       asuint(nextSum));
        accumBuf.Store4(base + 16u, asuint(nextSq));
    }
}
