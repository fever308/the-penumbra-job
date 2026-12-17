// SPDX-License-Identifier: GPL-3.0-or-later
//
// The Penumbra Job — Clean-Room ReSTIR Path Tracing (HybridShift v2) Header
//
// Derived strictly from published academic literature and open hardware specs:
//   - Lin et al. (SIGGRAPH 2022), Generalized Resampled Importance Sampling
//   - Bitterli et al. (SIGGRAPH 2020), Spatiotemporal Reservoir Resampling
//   - Ouyang et al. (HPG 2021), ReSTIR GI: Path Resampling for Real-Time PT
//   - Cigolle et al. (JCGT 2014), Survey of Efficient Unit-Vector Encodings
//   - ITU-R BT.709-6 relative luminance
//
// Phased inclusion model (safe to include multiple times in one translation unit):
//   Phase 1 (always):                core types, PRNG, octahedral normals, 64 B pack/unpack, RIS
//   Phase 2 (PT_PATH_RESERVOIR_BUFFER): 16x16 block-linear load/store
//   Phase 3 (PT_PATH_ENABLE_INIT_CTX):  PtPathInitContext & PtPathTracerCtx<T>
//   Phase 4 (PT_PATH_ENABLE_INIT_SAMPLE): PtPathGenerateInitial
//   Phase 5 (PT_PATH_ENABLE_SHIFT_CTX): PtPathShiftContext & PtPathTracerCtx<T>
//   Phase 6 (PT_PATH_ENABLE_TEMPORAL):  hybrid shift, reconnection & temporal resampling

// ============================================================================
// Phase 1: Core Types, Constants, PRNG, Packing & Streaming RIS
// ============================================================================
#ifndef PENUMBRA_RESTIR_PT_CORE_H
#define PENUMBRA_RESTIR_PT_CORE_H

#define PT_RES_BLOCK_SIZE 16

static const uint  PT_RES_AGE_MAX          = 31u;
static const float PT_RES_MAX_M            = 65504.0f;

static const uint  PT_PATH_INVALID_LIGHT   = 0xFFFFFFFFu;
static const uint  PT_PATH_LIGHT_IDX_MASK  = 0x7FFFFFFFu;
static const uint  PT_PATH_LIGHT_VALID_BIT = 0x80000000u;

static const uint  PT_RES_FLAG_NEE_LIGHT   = (1u << 0u);
static const uint  PT_RES_FLAG_AUX         = (1u << 1u);
static const uint  PT_RES_FLAG_SKY         = (1u << 2u);
static const uint  PT_RES_FLAG_MASK        = (PT_RES_FLAG_NEE_LIGHT | PT_RES_FLAG_AUX | PT_RES_FLAG_SKY);

static const float PT_PATH_PI              = 3.14159265358979323846f;
static const float PT_PATH_TWO_PI          = 6.28318530717958647692f;
static const float PT_PATH_DISTANT_DIST    = 10000.0f;

static const uint  PT_PATH_RECONN_FIXED     = 0u;
static const uint  PT_PATH_RECONN_FOOTPRINT = 1u;

static const uint  PT_PATH_TRACE_INITIAL      = 1u;
static const uint  PT_PATH_TRACE_TEMPORAL     = 2u;
static const uint  PT_PATH_TRACE_TEMPORAL_INV = 3u;
static const uint  PT_PATH_TRACE_SPATIAL      = 4u;
static const uint  PT_PATH_TRACE_SPATIAL_INV  = 5u;

static const uint  PT_PATH_GATE_NONE    = 0u;
static const uint  PT_PATH_GATE_INVALID = 1u;
static const uint  PT_PATH_GATE_INVERT  = 2u;
static const uint  PT_PATH_GATE_SYMJ    = 3u;
static const uint  PT_PATH_GATE_VIS     = 4u;
static const uint  PT_PATH_GATE_LIGHT   = 5u;
static const uint  PT_PATH_GATE_REPLAY  = 6u;
static const uint  PT_PATH_GATE_AGE     = 7u;

// --- Counter-Based PRNG & Luminance ---

struct PtPathRng
{
    uint seed;
    uint index;
};

struct PtPathRngPair
{
    PtPathRng initial;
    PtPathRng replay;
};

uint PtPathRotL32(uint x, uint r)
{
    return (x << r) | (x >> (32u - r));
}

// MurmurHash3_x86_32 single-word (4-byte) hash of key into seed.
uint PtPathHash32(uint seed, uint key)
{
    uint k = key;
    k *= 0xcc9e2d51u;
    k = PtPathRotL32(k, 15u);
    k *= 0x1b873593u;

    uint h = seed ^ k;
    h = PtPathRotL32(h, 13u);
    h = h * 5u + 0xe6546b64u;

    h ^= 4u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

PtPathRng PtPathRngFromSeed(uint seed, uint index)
{
    PtPathRng r;
    r.seed = seed;
    r.index = index;
    return r;
}

PtPathRng PtPathRngInit(uint2 pixelPos, uint frameIndex, uint passIndex)
{
    uint h = PtPathHash32(frameIndex, pixelPos.x);
    h = PtPathHash32(h, pixelPos.y);
    h = PtPathHash32(h, passIndex);
    return PtPathRngFromSeed(h, 0u);
}

float PtPathRngNext(inout PtPathRng rng)
{
    uint v = PtPathHash32(rng.seed, rng.index);
    rng.index += 1u;
    return asfloat((v & 0x007FFFFFu) | 0x3f800000u) - 1.0f;
}

float PtPathRngGaussian(float mean, float relStdDev, inout PtPathRng rng)
{
    float u0 = max(PtPathRngNext(rng), 1e-7f);
    float u1 = PtPathRngNext(rng);
    float z = sqrt(-2.0f * log(u0)) * cos(PT_PATH_TWO_PI * u1);
    return mean + relStdDev * mean * z;
}

// ITU-R BT.709-6 relative luminance.
float PtResLuma(float3 rgb)
{
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

// --- Octahedral Unit-Vector Encoding (Cigolle et al. 2014, unorm16 x 2) ---

uint PtPathEncodeOct32(float3 v)
{
    float s = abs(v.x) + abs(v.y) + abs(v.z);
    float2 p = float2(0.0f, 0.0f);
    if (isfinite(s) && s > 1e-20f)
    {
        p = v.xy / s;
        if (v.z < 0.0f)
        {
            float2 folded;
            folded.x = (1.0f - abs(p.y)) * (p.x >= 0.0f ? 1.0f : -1.0f);
            folded.y = (1.0f - abs(p.x)) * (p.y >= 0.0f ? 1.0f : -1.0f);
            p = folded;
        }
    }
    uint qx = (uint)round(saturate(0.5f * p.x + 0.5f) * 65535.0f);
    uint qy = (uint)round(saturate(0.5f * p.y + 0.5f) * 65535.0f);
    return (qx & 0xFFFFu) | ((qy & 0xFFFFu) << 16u);
}

float3 PtPathDecodeOct32(uint packed)
{
    float ex = ((float)(packed & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
    float ey = ((float)((packed >> 16u) & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
    float nz = 1.0f - abs(ex) - abs(ey);
    float t = saturate(-nz);
    float3 n;
    n.x = ex + (ex >= 0.0f ? -t : t);
    n.y = ey + (ey >= 0.0f ? -t : t);
    n.z = nz;
    float l2 = dot(n, n);
    return (isfinite(l2) && l2 > 1e-12f) ? (n * rsqrt(l2)) : float3(0.0f, 0.0f, 1.0f);
}

// --- BRDF Sample & Sampled-Light Reference ---

struct PtPathBrdfFlags
{
    uint bits;

    void SetContinuous() { bits |= (1u << 0u); }
    void SetDiffuse()    { bits |= (1u << 1u); }
    void SetReflection() { bits |= (1u << 2u); }

    bool IsContinuous()  { return (bits & (1u << 0u)) != 0u; }
    bool IsDiffuse()     { return (bits & (1u << 1u)) != 0u; }
    bool IsReflection()  { return (bits & (1u << 2u)) != 0u; }
};

struct PtPathBrdfSample
{
    float3          brdfTimesNoL;
    float3          outDir;
    float           outPdf;
    PtPathBrdfFlags flags;
};

struct PtPathLightRef
{
    uint idWord;
    uint uvWord;
};

PtPathLightRef PtPathLightInvalid()
{
    PtPathLightRef d;
    d.idWord = 0u;
    d.uvWord = 0u;
    return d;
}

bool PtPathLightIsValid(PtPathLightRef d)
{
    return (d.idWord & PT_PATH_LIGHT_VALID_BIT) != 0u;
}

uint PtPathLightGetIndex(PtPathLightRef d)
{
    return PtPathLightIsValid(d) ? (d.idWord & PT_PATH_LIGHT_IDX_MASK) : PT_PATH_INVALID_LIGHT;
}

void PtPathLightSetIndex(inout PtPathLightRef d, uint lightIndex)
{
    if (lightIndex == PT_PATH_INVALID_LIGHT || (lightIndex & PT_PATH_LIGHT_VALID_BIT) != 0u)
    {
        d.idWord = 0u;
    }
    else
    {
        d.idWord = (lightIndex & PT_PATH_LIGHT_IDX_MASK) | PT_PATH_LIGHT_VALID_BIT;
    }
}

void PtPathLightSetUv(inout PtPathLightRef d, float2 uv)
{
    uint uq = (uint)floor(saturate(uv.x) * 65535.0f);
    uint vq = (uint)floor(saturate(uv.y) * 65535.0f);
    d.uvWord = (uq & 0xFFFFu) | ((vq & 0xFFFFu) << 16u);
}

float2 PtPathLightGetUv(PtPathLightRef d)
{
    float u = (float)(d.uvWord & 0xFFFFu) / 65535.0f;
    float v = (float)((d.uvWord >> 16u) & 0xFFFFu) / 65535.0f;
    return float2(u, v);
}

// --- 64-Byte Packed Wire Format & Unpacked Reservoir ---

struct PtPathReservoirPacked
{
    uint4 q0; // targetFn.rgb (f32x3), w (f32)
    uint4 q1; // rcNormal (oct unorm16x2), rcPos.xyz (f32x3)
    uint4 q2; // replaySeed (u32), suffixRad.rgb (f32x3) OR (lightRef.idWord, lightRef.uvWord, 0)
    uint4 q3; // rcScatterPdf (f32), rcJacobian (f32), confM(f16)|flags(u8)|age(u5), pathLen(u8)|rcLen(u8)|replayIndex(u8)
};

struct PtPathReservoir
{
    float3         targetFn;
    float          w;
    float          confM;
    float3         rcPos;
    float3         rcNormal;
    float          rcJacobian;
    float          rcScatterPdf;
    float3         suffixRad;
    PtPathLightRef lightRef;
    uint           replaySeed;
    uint           replayIndex;
    uint           pathLen;
    uint           rcLen;
    uint           age;
    uint           flags;
};

PtPathReservoir PtResEmpty()
{
    PtPathReservoir r = (PtPathReservoir)0;
    return r;
}

PtPathReservoir PtResMake(
    float3 targetFn,
    uint   replaySeed,
    uint   replayIndex,
    uint   pathLen,
    uint   rcLen,
    float  rcScatterPdf,
    float  rcJacobian,
    float3 rcPos,
    float3 rcNormal,
    float3 suffixRad,
    float  w)
{
    PtPathReservoir r = (PtPathReservoir)0;
    r.targetFn     = targetFn;
    r.w            = w;
    r.confM        = 1.0f;
    r.rcPos        = rcPos;
    r.rcNormal     = rcNormal;
    r.rcJacobian   = rcJacobian;
    r.rcScatterPdf = rcScatterPdf;
    r.suffixRad    = suffixRad;
    r.lightRef     = PtPathLightInvalid();
    r.replaySeed   = replaySeed;
    r.replayIndex  = replayIndex;
    r.pathLen      = pathLen;
    r.rcLen        = rcLen;
    r.age          = 0u;
    r.flags        = 0u;
    return r;
}

bool PtResIsValid(PtPathReservoir r)
{
    return isfinite(r.confM) && r.confM > 0.0f;
}

bool PtResHasNeeLight(PtPathReservoir r)
{
    return (r.flags & PT_RES_FLAG_NEE_LIGHT) != 0u;
}

PtPathLightRef PtResGetLightRef(PtPathReservoir r)
{
    if (PtResHasNeeLight(r))
    {
        return r.lightRef;
    }
    return PtPathLightInvalid();
}

void PtResSetLightRef(inout PtPathReservoir r, PtPathLightRef d)
{
    r.lightRef  = d;
    r.suffixRad = float3(0.0f, 0.0f, 0.0f);
    r.flags    |= PT_RES_FLAG_NEE_LIGHT;
}

PtPathRng PtResShadingRng(PtPathReservoir r)
{
    return PtPathRngFromSeed(r.replaySeed, r.replayIndex + 4u);
}

PtPathReservoirPacked PtResPack(PtPathReservoir r)
{
    PtPathReservoirPacked p = (PtPathReservoirPacked)0;
    if (!PtResIsValid(r))
    {
        return p;
    }

    p.q0 = uint4(asuint(r.targetFn.x), asuint(r.targetFn.y), asuint(r.targetFn.z), asuint(r.w));
    p.q1 = uint4(PtPathEncodeOct32(r.rcNormal), asuint(r.rcPos.x), asuint(r.rcPos.y), asuint(r.rcPos.z));

    uint maskedFlags = r.flags & PT_RES_FLAG_MASK;
    if ((maskedFlags & PT_RES_FLAG_NEE_LIGHT) != 0u)
    {
        p.q2 = uint4(r.replaySeed, r.lightRef.idWord, r.lightRef.uvWord, 0u);
    }
    else
    {
        p.q2 = uint4(r.replaySeed, asuint(r.suffixRad.x), asuint(r.suffixRad.y), asuint(r.suffixRad.z));
    }

    float clampedM = clamp(r.confM, 0.0f, PT_RES_MAX_M);
    uint mHalf = f32tof16(clampedM) & 0xFFFFu;
    uint ageBits = min(r.age, PT_RES_AGE_MAX) & 0x1Fu;
    uint word14 = mHalf | (maskedFlags << 16u) | (ageBits << 24u);
    uint word15 = (r.pathLen & 0xFFu) | ((r.rcLen & 0xFFu) << 8u) | ((r.replayIndex & 0xFFu) << 16u);
    p.q3 = uint4(asuint(r.rcScatterPdf), asuint(r.rcJacobian), word14, word15);
    return p;
}

PtPathReservoir PtResUnpack(PtPathReservoirPacked p)
{
    PtPathReservoir r = (PtPathReservoir)0;
    r.targetFn     = float3(asfloat(p.q0.x), asfloat(p.q0.y), asfloat(p.q0.z));
    r.w            = asfloat(p.q0.w);
    r.rcNormal     = PtPathDecodeOct32(p.q1.x);
    r.rcPos        = float3(asfloat(p.q1.y), asfloat(p.q1.z), asfloat(p.q1.w));
    r.replaySeed   = p.q2.x;
    r.rcScatterPdf = asfloat(p.q3.x);
    r.rcJacobian   = asfloat(p.q3.y);
    r.confM        = f16tof32(p.q3.z & 0xFFFFu);
    r.flags        = (p.q3.z >> 16u) & PT_RES_FLAG_MASK;
    r.age          = (p.q3.z >> 24u) & 0x1Fu;
    r.pathLen      = p.q3.w & 0xFFu;
    r.rcLen        = (p.q3.w >> 8u) & 0xFFu;
    r.replayIndex  = (p.q3.w >> 16u) & 0xFFu;

    if ((r.flags & PT_RES_FLAG_NEE_LIGHT) != 0u)
    {
        r.lightRef.idWord = p.q2.y;
        r.lightRef.uvWord = p.q2.z;
        r.suffixRad       = float3(0.0f, 0.0f, 0.0f);
    }
    else
    {
        r.suffixRad = float3(asfloat(p.q2.y), asfloat(p.q2.z), asfloat(p.q2.w));
        r.lightRef  = PtPathLightInvalid();
    }
    return r;
}

bool PtResCombine(inout PtPathReservoir dst, PtPathReservoir src, float u, float3 targetFn)
{
    float srcM = isfinite(src.confM) ? max(0.0f, src.confM) : 0.0f;
    float pHat = all(isfinite(targetFn)) ? max(0.0f, PtResLuma(targetFn)) : 0.0f;
    float wi = pHat * src.w * srcM;

    float dstM = isfinite(dst.confM) ? max(0.0f, dst.confM) : 0.0f;
    dst.confM = min(dstM + srcM, PT_RES_MAX_M);

    if (isfinite(wi) && wi > 0.0f)
    {
        dst.w += wi;
        bool accept = (dst.w == wi) || (u * dst.w < wi);
        if (accept)
        {
            dst.targetFn     = targetFn;
            dst.rcPos        = src.rcPos;
            dst.rcNormal     = src.rcNormal;
            dst.rcJacobian   = src.rcJacobian;
            dst.rcScatterPdf = src.rcScatterPdf;
            dst.suffixRad    = src.suffixRad;
            dst.lightRef     = src.lightRef;
            dst.replaySeed   = src.replaySeed;
            dst.replayIndex  = src.replayIndex;
            dst.pathLen      = src.pathLen;
            dst.rcLen        = src.rcLen;
            dst.age          = src.age;
            dst.flags        = src.flags;
            return true;
        }
    }
    return false;
}

void PtResFinalize(inout PtPathReservoir r, float numFactor, float denomFactor)
{
    if (isfinite(denomFactor) && denomFactor > 0.0f && isfinite(numFactor) && isfinite(r.w))
    {
        float res = (r.w * numFactor) / denomFactor;
        r.w = (isfinite(res) && res >= 0.0f) ? res : 0.0f;
    }
    else
    {
        r.w = 0.0f;
    }
}

// --- Parameter Structs ---

struct PtResRuntimeParams
{
    uint activeCheckerField;
    uint frameIndex;
};

struct PtResBufferParams
{
    uint blockRowPitch;
    uint arrayPitch;
};

struct PtResSlotIndices
{
    uint initialOutSlot;
    uint temporalInSlot;
    uint temporalOutSlot;
};

struct PtPathReconnParams
{
    uint  mode;
    float minFootprint;
    float minFootprintSigma;
    float minPdfRoughness;
    float minPdfRoughnessSigma;
};

struct PtPathInitParams
{
    uint numInitialSamples;
    uint maxBounceDepth;
    uint maxRcLen;
};

struct PtPathInitRuntime
{
    float3 cameraPos;
};

struct PtResTemporalParams
{
    float depthThreshold;
    float normalThreshold;
    uint  enablePermutation;
    uint  maxHistoryLength;
    uint  maxReservoirAge;
    uint  enableFallback;
    uint  enableVisibility;
    uint  permSalt;
    uint  enableDupReduction;
    float dupReductionStrength;
    uint  enableAgeRejection;
};

struct PtResTemporalRuntime
{
    uint2  pixelPos;
    uint2  resPos;
    float3 motionVec;
    float3 cameraPos;
    float3 prevCameraPos;
    float3 prevPrevCameraPos;
};

struct PtPathShiftFrameParams
{
    uint maxBounceDepth;
    uint maxRcLen;
};

struct PtPathShiftRuntime
{
    float3 cameraPos;
    float3 prevCameraPos;
    float3 prevPrevCameraPos;
    bool   isPrevFrame;
};

PtPathInitRuntime PtPathEmptyInitRuntime()
{
    PtPathInitRuntime rt = (PtPathInitRuntime)0;
    return rt;
}

PtResTemporalRuntime PtResEmptyTemporalRuntime()
{
    PtResTemporalRuntime trr = (PtResTemporalRuntime)0;
    return trr;
}

// --- Footprint Thresholds ---

void PtPathComputeFootprintThresholds(
    float3             surfPos,
    float3             surfNormal,
    float3             surfView,
    float3             refCamPos,
    PtPathReconnParams rcParams,
    inout PtPathRng    replayRng,
    out float          outFpThresh,
    out float          outPdfThresh)
{
    if (rcParams.mode == PT_PATH_RECONN_FOOTPRINT)
    {
        float localMinFp  = PtPathRngGaussian(rcParams.minFootprint, rcParams.minFootprintSigma, replayRng);
        float localMinPdf = PtPathRngGaussian(rcParams.minPdfRoughness, rcParams.minPdfRoughnessSigma, replayRng);
        float3 d = surfPos - refCamPos;
        float cv = abs(dot(surfNormal, surfView));
        float aPrim = (cv > 0.0f) ? ((4.0f * PT_PATH_PI * dot(d, d)) / cv) : 0.0f;
        outFpThresh = aPrim * localMinFp * localMinFp;
        float r2 = localMinPdf * localMinPdf;
        outPdfThresh = (r2 > 0.0f) ? (1.0f / r2) : 0.0f;
    }
    else
    {
        outFpThresh = rcParams.minFootprint;
        float r2 = rcParams.minPdfRoughness * rcParams.minPdfRoughness;
        outPdfThresh = (r2 > 0.0f) ? (1.0f / r2) : 0.0f;
    }
}

#endif // PENUMBRA_RESTIR_PT_CORE_H

// ============================================================================
// Phase 2: 16x16 Block-Linear Buffer I/O
// ============================================================================
#if defined(PT_PATH_RESERVOIR_BUFFER) && !defined(PENUMBRA_RESTIR_PT_BUF_H)
#define PENUMBRA_RESTIR_PT_BUF_H

uint PtResBlockLinearIndex(PtResBufferParams params, uint2 pos, uint slotIndex)
{
    uint2 blockIdx = pos >> 4u;
    uint2 inBlock  = pos & 15u;
    return slotIndex * params.arrayPitch
         + blockIdx.y * params.blockRowPitch
         + blockIdx.x * 256u
         + (inBlock.y << 4u)
         + inBlock.x;
}

PtPathReservoir PtResLoad(PtResBufferParams params, uint2 pos, uint slotIndex)
{
    uint idx = PtResBlockLinearIndex(params, pos, slotIndex);
    return PtResUnpack(PT_PATH_RESERVOIR_BUFFER[idx]);
}

void PtResStore(PtPathReservoir r, PtResBufferParams params, uint2 pos, uint slotIndex)
{
    uint idx = PtResBlockLinearIndex(params, pos, slotIndex);
    PT_PATH_RESERVOIR_BUFFER[idx] = PtResPack(r);
}

#endif // PT_PATH_RESERVOIR_BUFFER && !PENUMBRA_RESTIR_PT_BUF_H

// ============================================================================
// Shared Tracer Context Adapter Template (Phases 3 & 5)
// ============================================================================
#if (defined(PT_PATH_ENABLE_INIT_CTX) || defined(PT_PATH_ENABLE_SHIFT_CTX)) && !defined(PENUMBRA_RESTIR_PT_TRACER_CTX_H)
#define PENUMBRA_RESTIR_PT_TRACER_CTX_H

template<typename TImpl>
struct PtPathTracerCtx
{
    TImpl impl;

    void BeginPathState() { impl.BeginPathState(); }
    uint GetBounceDepth() { return impl.GetBounceDepth(); }
    PtSurf GetSurface()   { return impl.GetSurface(); }
    float GetFootprintThreshold() { return impl.GetFootprintThreshold(); }
    float GetPdfThreshold()       { return impl.GetPdfThreshold(); }
    void SetBrdfSample(PtPathBrdfSample s) { impl.SetBrdfSample(s); }
    bool IsBrdfOverPdfValid()     { return impl.IsBrdfOverPdfValid(); }
    float3 GetBrdfOverPdf()       { return impl.GetBrdfOverPdf(); }
    void MulThroughput(float3 f)  { impl.MulThroughput(f); }
    void SetRay(RayDesc r)        { impl.SetRay(r); }
    bool CheckReconnectBeforeTrace() { return impl.CheckReconnectBeforeTrace(); }
    bool IsLastVertexRough()      { return impl.IsLastVertexRough(); }
    bool ShouldSampleNee()        { return impl.ShouldSampleNee(); }
    void SetHit(PtPathRayHit h)   { impl.SetHit(h); }
    void RecordHit(PtSurf s)      { impl.RecordHit(s); }
    void SetTerminated(bool t)    { impl.SetTerminated(t); }
    bool RecordEnvSample(float3 envRad, PtSurf originSurf, inout PtPathRng rng)
    {
        return impl.RecordEnvSample(envRad, originSurf, rng);
    }
    void RecordMiss(inout PtPathRng rng) { impl.RecordMiss(rng); }
    bool RecordNeeSample(PtPathLightRef lightRef, float3 neeRad, float lightPdf, float scatterPdf, PtPathLightEval lightEval, inout PtPathRng rng)
    {
        return impl.RecordNeeSample(lightRef, neeRad, lightPdf, scatterPdf, lightEval, rng);
    }
};

#endif // TracerCtx

// ============================================================================
// Phase 3: Initial Sampling Context
// ============================================================================
#if defined(PT_PATH_ENABLE_INIT_CTX) && !defined(PENUMBRA_RESTIR_PT_INIT_CTX_H)
#define PENUMBRA_RESTIR_PT_INIT_CTX_H

struct PtPathInitContext
{
    PtPathInitParams params;
    uint             replaySeed;
    uint             replayIndex;
    float            fpThresh;
    float            pdfThresh;
    uint             bounceDepth;
    PtSurf           primarySurf;
    PtSurf           curSurf;
    float3           throughput;
    PtPathBrdfSample brdfSample;
    RayDesc          ray;
    PtPathRayHit     hit;
    bool             terminated;
    bool             lastVertexRough;
    bool             hasCandidate;
    PtPathReservoir  best;
    float            totalWeight;

    void BeginPathState()
    {
        terminated = false;
        brdfSample = (PtPathBrdfSample)0;
        hit        = (PtPathRayHit)0;
    }

    uint GetBounceDepth()         { return bounceDepth; }
    PtSurf GetSurface()           { return curSurf; }
    float GetFootprintThreshold() { return fpThresh; }
    float GetPdfThreshold()       { return pdfThresh; }

    void SetBrdfSample(PtPathBrdfSample s) { brdfSample = s; }

    bool IsBrdfOverPdfValid()
    {
        return isfinite(brdfSample.outPdf) && brdfSample.outPdf > 0.0f && all(isfinite(brdfSample.brdfTimesNoL));
    }

    float3 GetBrdfOverPdf()
    {
        return IsBrdfOverPdfValid() ? (brdfSample.brdfTimesNoL / brdfSample.outPdf) : float3(0.0f, 0.0f, 0.0f);
    }

    void MulThroughput(float3 f) { throughput *= f; }
    void SetRay(RayDesc r)       { ray = r; }

    bool CheckReconnectBeforeTrace()
    {
        lastVertexRough = brdfSample.flags.IsContinuous() && (brdfSample.outPdf <= pdfThresh);
        return true;
    }

    bool IsLastVertexRough() { return lastVertexRough; }
    bool ShouldSampleNee()   { return !terminated && bounceDepth <= params.maxBounceDepth; }
    void SetHit(PtPathRayHit h) { hit = h; }

    void RecordHit(PtSurf s)
    {
        curSurf = s;
        float3 n = PtSurfNormal(s);
        float l2 = dot(n, n);
        if (isfinite(l2) && l2 > 1e-12f)
        {
            PtSurfSetNormal(curSurf, n * rsqrt(l2));
        }
        bounceDepth += 1u;
    }

    void SetTerminated(bool t) { terminated = t; }

    bool StreamCandidate(PtPathReservoir cand, float w, inout PtPathRng rng)
    {
        totalWeight += w;
        float u = PtPathRngNext(rng);
        if (!hasCandidate || totalWeight == w || u * totalWeight < w)
        {
            best = cand;
            hasCandidate = true;
            return true;
        }
        return false;
    }

    bool RecordEnvSample(float3 envRad, PtSurf originSurf, inout PtPathRng rng)
    {
        float3 c = throughput * envRad;
        float w = all(isfinite(c)) ? max(0.0f, PtResLuma(c)) : 0.0f;
        if (!isfinite(w) || w <= 0.0f) return false;

        float3 wi = brdfSample.outDir;
        PtPathReservoir cand = PtResMake(
            c * brdfSample.outPdf,
            replaySeed,
            replayIndex,
            bounceDepth,
            bounceDepth,
            0.0f,
            PT_PATH_DISTANT_DIST * PT_PATH_DISTANT_DIST,
            PtSurfPos(originSurf) + PT_PATH_DISTANT_DIST * wi,
            -wi,
            c,
            w);
        cand.flags = PT_RES_FLAG_SKY;
        return StreamCandidate(cand, w, rng);
    }

    void RecordMiss(inout PtPathRng rng)
    {
        terminated = true;
    }

    bool RecordNeeSample(PtPathLightRef lightRef, float3 neeRad, float lightPdf, float scatterPdf, PtPathLightEval lightEval, inout PtPathRng rng)
    {
        float3 c = throughput * neeRad;
        float w = all(isfinite(c)) ? max(0.0f, PtResLuma(c)) : 0.0f;
        if (!isfinite(w) || w <= 0.0f) return false;

        float t = PtPathRayHitT(hit);
        float t2 = t * t;
        float3 wi = brdfSample.outDir;
        float3 nx = PtSurfNormal(primarySurf);
        float3 ny = PtSurfNormal(curSurf);
        float pBrdf = brdfSample.outPdf;

        float denomFwd = abs(dot(ny, wi)) * pBrdf;
        float denomRev = abs(dot(nx, wi)) * scatterPdf;
        float fFwd = (isfinite(denomFwd) && denomFwd > 0.0f) ? (t2 / denomFwd) : 0.0f;
        float fRev = (isfinite(denomRev) && denomRev > 0.0f) ? (t2 / denomRev) : 0.0f;

        bool reconnSurf = (pBrdf <= pdfThresh)
                       && (fFwd > fpThresh)
                       && (fRev > fpThresh)
                       && ((bounceDepth - 1u) <= params.maxRcLen);

        PtPathReservoir cand;
        if (reconnSurf)
        {
            float cosY = saturate(dot(ny, -wi));
            float rcJac = (cosY > 0.0f) ? (t2 / cosY) : 0.0f;
            cand = PtResMake(
                c * pBrdf,
                replaySeed,
                replayIndex,
                bounceDepth,
                bounceDepth - 1u,
                scatterPdf,
                rcJac,
                PtSurfPos(curSurf),
                ny,
                c,
                w);
            cand.flags = 0u;
        }
        else
        {
            float omegaPdf = PtPathLightEvalPdf(lightEval);
            if (!isfinite(omegaPdf) || omegaPdf <= 0.0f) omegaPdf = lightPdf;
            cand = PtResMake(
                c * omegaPdf,
                replaySeed,
                replayIndex,
                bounceDepth,
                bounceDepth,
                scatterPdf,
                omegaPdf,
                PtSurfPos(primarySurf),
                nx,
                float3(0.0f, 0.0f, 0.0f),
                w);
            PtResSetLightRef(cand, lightRef);
        }
        return StreamCandidate(cand, w, rng);
    }
};

#endif // PT_PATH_ENABLE_INIT_CTX && !PENUMBRA_RESTIR_PT_INIT_CTX_H

// ============================================================================
// Phase 4: Initial Sampling Driver
// ============================================================================
#if defined(PT_PATH_ENABLE_INIT_SAMPLE) && !defined(PENUMBRA_RESTIR_PT_INIT_SAMPLE_H)
#define PENUMBRA_RESTIR_PT_INIT_SAMPLE_H

PtPathReservoir PtPathGenerateInitial(
    PtPathInitParams      params,
    PtPathInitRuntime     rt,
    PtPathReconnParams    rc,
    inout PtPathRngPair   rng,
    PtSurf                primary,
    inout PtPathTraceState state)
{
    uint nSamples = max(params.numInitialSamples, 1u);
    PtPathReservoir outRes = PtResEmpty();
    float accumW = 0.0f;
    bool hasAny = false;

    for (uint i = 0u; i < nSamples; ++i)
    {
        uint startSeed = rng.replay.seed;
        uint startIdx  = rng.replay.index;
        float fpTh = 0.0f;
        float pdfTh = 0.0f;
        PtPathComputeFootprintThresholds(
            PtSurfPos(primary), PtSurfNormal(primary), PtSurfView(primary),
            rt.cameraPos, rc, rng.replay, fpTh, pdfTh);

        PtPathTracerCtx<PtPathInitContext> ctx = (PtPathTracerCtx<PtPathInitContext>)0;
        ctx.impl.params      = params;
        ctx.impl.replaySeed  = startSeed;
        ctx.impl.replayIndex = startIdx;
        ctx.impl.fpThresh    = fpTh;
        ctx.impl.pdfThresh   = pdfTh;
        ctx.impl.bounceDepth = 2u;
        ctx.impl.primarySurf = primary;
        ctx.impl.curSurf     = primary;
        ctx.impl.throughput  = float3(1.0f, 1.0f, 1.0f);

        PtPathStateSetKind(state, PT_PATH_TRACE_INITIAL);
        PtPathTrace(ctx, rng, state);

        if (ctx.impl.hasCandidate && isfinite(ctx.impl.totalWeight) && ctx.impl.totalWeight > 0.0f)
        {
            accumW += ctx.impl.totalWeight;
            if (!hasAny || nSamples == 1u || accumW == ctx.impl.totalWeight
                || (PtPathRngNext(rng.initial) * accumW < ctx.impl.totalWeight))
            {
                outRes = ctx.impl.best;
                hasAny = true;
            }
        }
    }

    if (hasAny && isfinite(accumW) && accumW > 0.0f)
    {
        outRes.confM = (float)nSamples;
        float tfLum = all(isfinite(outRes.targetFn)) ? max(0.0f, PtResLuma(outRes.targetFn)) : 0.0f;
        float denom = tfLum * outRes.confM;
        outRes.w = (isfinite(denom) && denom > 0.0f) ? (accumW / denom) : 0.0f;
        if (!isfinite(outRes.w) || outRes.w < 0.0f) outRes.w = 0.0f;
        return outRes;
    }
    return PtResEmpty();
}

#endif // PT_PATH_ENABLE_INIT_SAMPLE && !PENUMBRA_RESTIR_PT_INIT_SAMPLE_H

// ============================================================================
// Phase 5: Shift / Random-Replay Context
// ============================================================================
#if defined(PT_PATH_ENABLE_SHIFT_CTX) && !defined(PENUMBRA_RESTIR_PT_SHIFT_CTX_H)
#define PENUMBRA_RESTIR_PT_SHIFT_CTX_H

struct PtPathShiftContext
{
    PtPathShiftFrameParams params;
    float                  fpThresh;
    float                  pdfThresh;
    uint                   bounceDepth;
    PtSurf                 origSurf;
    PtSurf                 curSurf;
    float3                 throughput;
    PtPathBrdfSample       brdfSample;
    RayDesc                ray;
    PtPathRayHit           hit;
    bool                   terminated;
    bool                   hasHit;
    bool                   lastVertexRough;

    void BeginPathState()
    {
        terminated = false;
        hasHit     = false;
        brdfSample = (PtPathBrdfSample)0;
        hit        = (PtPathRayHit)0;
    }

    uint GetBounceDepth()         { return bounceDepth; }
    PtSurf GetSurface()           { return curSurf; }
    float GetFootprintThreshold() { return fpThresh; }
    float GetPdfThreshold()       { return pdfThresh; }

    void SetBrdfSample(PtPathBrdfSample s) { brdfSample = s; }

    bool IsBrdfOverPdfValid()
    {
        return isfinite(brdfSample.outPdf) && brdfSample.outPdf > 0.0f && all(isfinite(brdfSample.brdfTimesNoL));
    }

    float3 GetBrdfOverPdf()
    {
        return IsBrdfOverPdfValid() ? (brdfSample.brdfTimesNoL / brdfSample.outPdf) : float3(0.0f, 0.0f, 0.0f);
    }

    void MulThroughput(float3 f) { throughput *= f; }
    void SetRay(RayDesc r)       { ray = r; }

    bool CheckReconnectBeforeTrace()
    {
        lastVertexRough = brdfSample.flags.IsContinuous() && (brdfSample.outPdf <= pdfThresh);
        return true;
    }

    bool IsLastVertexRough()    { return lastVertexRough; }
    bool ShouldSampleNee()      { return false; }
    void SetHit(PtPathRayHit h) { hit = h; }

    void RecordHit(PtSurf s)
    {
        curSurf = s;
        hasHit = true;
        bounceDepth += 1u;
    }

    void SetTerminated(bool t) { terminated = t; }

    bool RecordEnvSample(float3 envRad, PtSurf originSurf, inout PtPathRng rng)
    {
        return false;
    }

    void RecordMiss(inout PtPathRng rng)
    {
        terminated = true;
        hasHit = false;
    }

    bool RecordNeeSample(PtPathLightRef lightRef, float3 neeRad, float lightPdf, float scatterPdf, PtPathLightEval lightEval, inout PtPathRng rng)
    {
        return false;
    }
};

#endif // PT_PATH_ENABLE_SHIFT_CTX && !PENUMBRA_RESTIR_PT_SHIFT_CTX_H

// ============================================================================
// Phase 6: Hybrid Shift Mapping, Reconnection & Temporal Resampling
// ============================================================================
#if defined(PT_PATH_ENABLE_TEMPORAL) && !defined(PENUMBRA_RESTIR_PT_TEMPORAL_H)
#define PENUMBRA_RESTIR_PT_TEMPORAL_H

PtPathShiftRuntime PtPathBuildShiftRuntime(PtResTemporalRuntime trr)
{
    PtPathShiftRuntime sRt;
    sRt.cameraPos         = trr.cameraPos;
    sRt.prevCameraPos     = trr.prevCameraPos;
    sRt.prevPrevCameraPos = trr.prevPrevCameraPos;
    sRt.isPrevFrame       = false;
    return sRt;
}

bool PtPathShouldEvalReconn(PtPathReservoir r)
{
    return PtResIsValid(r) && (r.rcLen == 2u || (r.rcLen == 3u && PtResHasNeeLight(r)));
}

// Evaluates target PDF (including symmetric Jacobian-ratio MIS gate) strictly BEFORE
// tracing any visibility ray so gated or zero-contribution paths skip ray queries.
void PtPathEvalReconnection(
    PtPathShiftFrameParams fParams,
    inout float3           targetFn,
    PtSurf                 surf,
    inout PtPathReservoir  r,
    bool                   enableVis,
    bool                   isPrevFrame,
    inout PtPathTraceState state)
{
    if (!PtResIsValid(r) || !PtSurfIsValid(surf))
    {
        state.gateCode = PT_PATH_GATE_INVALID;
        targetFn = float3(0.0f, 0.0f, 0.0f);
        return;
    }
    if (!all(isfinite(targetFn)) || PtResLuma(targetFn) <= 0.0f)
    {
        targetFn = float3(0.0f, 0.0f, 0.0f);
        return;
    }

    if (PtResHasNeeLight(r))
    {
        PtPathLightRef lref = PtResGetLightRef(r);
        if (!PtPathLightIsValid(lref))
        {
            state.gateCode = PT_PATH_GATE_LIGHT;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        uint lIdx = PtPathLightGetIndex(lref);
        float2 uv = PtPathLightGetUv(lref);
        PtPathLightInfo lInfo = PtPathLoadLight(lIdx, isPrevFrame);
        PtPathLightEval ls = PtPathSampleLight(lInfo, surf, uv);
        if (!ls.valid)
        {
            state.gateCode = PT_PATH_GATE_LIGHT;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        float3 reflected = PtSurfEvalReflected(ls.pos, ls.radiance, surf);
        if (!all(isfinite(reflected)) || any(reflected < 0.0f) || PtResLuma(reflected) <= 0.0f)
        {
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        if (enableVis && !PtSurfVisibleLight(surf, ls))
        {
            state.gateCode = PT_PATH_GATE_VIS;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        targetFn *= reflected;
    }
    else
    {
        bool symJRej = false;
        float3 contrib = PtSurfEvalTargetPdf(r.rcPos, r.suffixRad, surf, symJRej);
        if (symJRej)
        {
            state.gateCode = PT_PATH_GATE_SYMJ;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        if (!all(isfinite(contrib)) || any(contrib < 0.0f) || PtResLuma(contrib) <= 0.0f)
        {
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        if (enableVis && PtSurfVisiblePos(surf, r.rcPos) <= 0.0f)
        {
            state.gateCode = PT_PATH_GATE_VIS;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        targetFn *= contrib;
    }
}

void PtPathShiftEval(
    inout PtSurf           surf,
    inout PtPathReservoir  res,
    PtPathShiftFrameParams fParams,
    PtPathShiftRuntime     sRt,
    PtPathReconnParams     rcParams,
    inout float3           targetFn,
    inout float            jacobian,
    inout PtPathTraceState state)
{
    state.gateCode = PT_PATH_GATE_NONE;
    if (!PtResIsValid(res) || !PtSurfIsValid(surf))
    {
        state.gateCode = PT_PATH_GATE_INVALID;
        jacobian = 0.0f;
        targetFn = float3(0.0f, 0.0f, 0.0f);
        return;
    }

    PtPathRng replayRng = PtPathRngFromSeed(res.replaySeed, res.replayIndex);
    float3 refCam = sRt.isPrevFrame
        ? (sRt.prevCameraPos + (sRt.prevCameraPos - sRt.prevPrevCameraPos))
        : sRt.cameraPos;
    float fpTh = 0.0f;
    float pdfTh = 0.0f;
    PtPathComputeFootprintThresholds(
        PtSurfPos(surf), PtSurfNormal(surf), PtSurfView(surf),
        refCam, rcParams, replayRng, fpTh, pdfTh);

    if (!isfinite(fpTh) || fpTh <= 0.0f || !isfinite(pdfTh) || pdfTh <= 0.0f)
    {
        state.gateCode = PT_PATH_GATE_INVERT;
        jacobian = 0.0f;
        targetFn = float3(0.0f, 0.0f, 0.0f);
        return;
    }

    if (res.rcLen == 2u)
    {
        float3 v = PtSurfPos(surf) - res.rcPos;
        float d2 = dot(v, v);
        if (!isfinite(d2) || d2 <= 0.0f)
        {
            state.gateCode = PT_PATH_GATE_INVERT;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }
        float invD = rsqrt(d2);
        float3 wPrime = v * invD;
        float cosRcPrime = saturate(dot(res.rcNormal, wPrime));
        float gPrime = cosRcPrime / d2;
        float J = gPrime * res.rcJacobian;
        if (!isfinite(gPrime) || gPrime <= 0.0f || !isfinite(J) || J <= 0.0f)
        {
            state.gateCode = PT_PATH_GATE_INVERT;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }

        float3 dRc = -wPrime;
        float pS = PtSurfEvalBrdfPdf(surf, dRc);
        float denomFwd = abs(dot(res.rcNormal, dRc)) * pS;
        if (!isfinite(denomFwd) || denomFwd <= 0.0f || (d2 / denomFwd) <= fpTh)
        {
            state.gateCode = PT_PATH_GATE_INVERT;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }

        if (res.rcLen < res.pathLen)
        {
            float denomRev = abs(dot(PtSurfNormal(surf), dRc)) * res.rcScatterPdf;
            if (pS > pdfTh || !isfinite(denomRev) || denomRev <= 0.0f || (d2 / denomRev) <= fpTh)
            {
                state.gateCode = PT_PATH_GATE_INVERT;
                jacobian = 0.0f;
                targetFn = float3(0.0f, 0.0f, 0.0f);
                return;
            }
        }

        res.rcJacobian = 1.0f / gPrime;
        jacobian = J;
        return;
    }

    if (res.rcLen == 3u)
    {
        PtPathLightRef lref = PtResGetLightRef(res);
        if (!PtResHasNeeLight(res) || !PtPathLightIsValid(lref))
        {
            state.gateCode = PT_PATH_GATE_LIGHT;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }

        uint lightIdx = PtPathLightGetIndex(lref);
        if (!sRt.isPrevFrame)
        {
            int mapped = PtPathTranslateLight(lightIdx, false);
            if (mapped < 0)
            {
                state.gateCode = PT_PATH_GATE_LIGHT;
                jacobian = 0.0f;
                targetFn = float3(0.0f, 0.0f, 0.0f);
                return;
            }
            lightIdx = (uint)mapped;
            PtPathLightSetIndex(lref, lightIdx);
            PtResSetLightRef(res, lref);
        }

        PtPathTracerCtx<PtPathShiftContext> ctx = (PtPathTracerCtx<PtPathShiftContext>)0;
        ctx.impl.params      = fParams;
        ctx.impl.fpThresh    = fpTh;
        ctx.impl.pdfThresh   = pdfTh;
        ctx.impl.bounceDepth = 2u;
        ctx.impl.origSurf    = surf;
        ctx.impl.curSurf     = surf;
        ctx.impl.throughput  = targetFn;

        PtPathRngPair rngPair;
        rngPair.initial = PtPathRngFromSeed(res.replaySeed ^ 0x90bfa9cbu, 0u);
        rngPair.replay  = replayRng;

        PtPathStateSetKind(state, sRt.isPrevFrame ? PT_PATH_TRACE_TEMPORAL_INV : PT_PATH_TRACE_TEMPORAL);
        PtPathTrace(ctx, rngPair, state);

        if (ctx.impl.terminated || !ctx.impl.hasHit)
        {
            state.gateCode = PT_PATH_GATE_REPLAY;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }

        PtSurf surfY = ctx.impl.curSurf;
        PtPathLightInfo lInfo = PtPathLoadLight(lightIdx, sRt.isPrevFrame);
        PtPathLightEval ls = PtPathSampleLight(lInfo, surfY, PtPathLightGetUv(lref));
        float pLPrime = ls.omegaPdf;
        if (!ls.valid || !isfinite(pLPrime) || pLPrime <= 0.0f
            || !isfinite(res.rcJacobian) || res.rcJacobian <= 0.0f)
        {
            state.gateCode = PT_PATH_GATE_LIGHT;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }

        float3 wi = ctx.impl.brdfSample.outDir;
        float pBrdf = ctx.impl.brdfSample.outPdf;
        float hitT = PtPathRayHitT(ctx.impl.hit);
        float t2 = hitT * hitT;
        float3 lVec = ls.pos - PtSurfPos(surfY);
        float lDist2 = dot(lVec, lVec);
        float pScatter = (isfinite(lDist2) && lDist2 > 0.0f)
            ? PtSurfEvalBrdfPdf(surfY, lVec * rsqrt(lDist2))
            : 0.0f;
        float denomFwd = abs(dot(PtSurfNormal(surfY), wi)) * pBrdf;
        float denomRev = abs(dot(PtSurfNormal(ctx.impl.origSurf), wi)) * pScatter;
        bool wouldReconnSurf = (pBrdf <= pdfTh)
                            && (isfinite(denomFwd) && denomFwd > 0.0f && (t2 / denomFwd) > fpTh)
                            && (isfinite(denomRev) && denomRev > 0.0f && (t2 / denomRev) > fpTh);
        if (wouldReconnSurf)
        {
            state.gateCode = PT_PATH_GATE_INVERT;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }

        float J = res.rcJacobian / pLPrime;
        if (!isfinite(J) || J <= 0.0f)
        {
            state.gateCode = PT_PATH_GATE_INVERT;
            jacobian = 0.0f;
            targetFn = float3(0.0f, 0.0f, 0.0f);
            return;
        }

        res.rcPos      = PtSurfPos(ctx.impl.origSurf);
        res.rcNormal   = normalize(PtSurfNormal(ctx.impl.origSurf));
        res.rcJacobian = pLPrime;
        surf           = surfY;
        targetFn       = ctx.impl.throughput;
        jacobian       = J;
        return;
    }

    state.gateCode = PT_PATH_GATE_INVALID;
    jacobian = 0.0f;
    targetFn = float3(0.0f, 0.0f, 0.0f);
}

int2 PtPathCardinalOffset(uint idx)
{
    uint k = idx & 3u;
    if (k == 0u) return int2( 1,  0);
    if (k == 1u) return int2(-1,  0);
    if (k == 2u) return int2( 0,  1);
    return int2(0, -1);
}

int2 PtPathDiagonalOffset(uint idx)
{
    uint k = idx & 3u;
    if (k == 0u) return int2( 1,  1);
    if (k == 1u) return int2(-1,  1);
    if (k == 2u) return int2(-1, -1);
    return int2(1, -1);
}

PtPathReservoir PtResTemporalResample(
    PtResTemporalParams    tParams,
    PtResTemporalRuntime   trr,
    PtPathShiftFrameParams fParams,
    PtPathReconnParams     rcParams,
    PtResRuntimeParams     rParams,
    PtResBufferParams      bParams,
    inout PtPathRng        rng,
    PtResSlotIndices       slots,
    out bool               selectedPrev,
    inout PtPathTraceState state)
{
    selectedPrev = false;
    PtPathReservoir curRes = PtResLoad(bParams, trr.resPos, slots.initialOutSlot);
    PtSurf curSurf = PtSurfLoadGBuffer(int2(trr.pixelPos), false);
    if (!PtSurfIsValid(curSurf))
    {
        return curRes;
    }

    PtSurfMat curMat = PtSurfGetMat(curSurf);
    float3 curNormal = PtSurfNormal(curSurf);
    float expectedPrevZ = PtSurfLinearDepth(curSurf) + trr.motionVec.z;

    // 9-tap deterministic 3x3 spiral search (never zero-MV fallback).
    int2 basePrevPos = int2(round(float2(trr.pixelPos) + trr.motionVec.xy));
    int2 permPos = basePrevPos;
    if (tParams.enablePermutation != 0u)
    {
        permPos.x ^= int(tParams.permSalt & 1u);
        permPos.y ^= int((tParams.permSalt >> 1u) & 1u);
    }
    bool hasPerm = any(permPos != basePrevPos);

    uint rot = PtPathHash32(trr.pixelPos.x ^ (trr.pixelPos.y * 0x9e3779b1u), rParams.frameIndex ^ tParams.permSalt);
    uint cardStart = rot & 3u;
    uint diagStart = (rot >> 2u) & 3u;

    PtSurf prevSurf = PtSurfEmpty();
    PtPathReservoir prevRes = PtResEmpty();
    bool found = false;

    [loop] for (uint tap = 0u; tap < 10u; ++tap)
    {
        int2 candPos = permPos;
        if (tap == 0u)
        {
            candPos = permPos;
        }
        else if (tap == 1u)
        {
            if (!hasPerm) continue;
            candPos = basePrevPos;
        }
        else if (tap < 6u)
        {
            candPos = basePrevPos + PtPathCardinalOffset(cardStart + (tap - 2u));
            if (hasPerm && all(candPos == permPos)) continue;
        }
        else
        {
            candPos = basePrevPos + PtPathDiagonalOffset(diagStart + (tap - 6u));
            if (hasPerm && all(candPos == permPos)) continue;
        }

        if (candPos.x < 0 || candPos.y < 0) continue;

        PtSurf candSurf = PtSurfLoadGBuffer(candPos, true);
        if (!PtSurfIsValid(candSurf)) continue;

        float prevZ = PtSurfLinearDepth(candSurf);
        float maxZ = max(max(expectedPrevZ, prevZ), 1e-6f);
        if (abs(expectedPrevZ - prevZ) / maxZ > tParams.depthThreshold) continue;

        if (dot(curNormal, PtSurfNormal(candSurf)) < tParams.normalThreshold) continue;
        if (!PtSurfMatsSimilar(curMat, PtSurfGetMat(candSurf))) continue;

        PtPathReservoir candRes = PtResLoad(bParams, uint2(candPos), slots.temporalInSlot);
        if (!PtResIsValid(candRes)) continue;

        if (tParams.enableAgeRejection != 0u && candRes.age >= tParams.maxReservoirAge)
        {
            state.gateCode = PT_PATH_GATE_AGE;
            continue;
        }

        prevSurf = candSurf;
        prevRes  = candRes;
        found    = true;
        break;
    }

    if (!found)
    {
        return curRes;
    }

    float mC = isfinite(curRes.confM) ? max(0.0f, curRes.confM) : 0.0f;
    float maxHist = (float)clamp(tParams.maxHistoryLength, 1u, 20u);
    float mP = min(isfinite(prevRes.confM) ? max(0.0f, prevRes.confM) : 0.0f, maxHist);
    if (tParams.enableDupReduction != 0u && tParams.dupReductionStrength > 0.0f)
    {
        uint dup = PtSurfGetDupCount(int2(trr.pixelPos));
        if (dup > 1u)
        {
            mP = max(1.0f, mP / (1.0f + tParams.dupReductionStrength * (float)(dup - 1u)));
        }
    }
    if (mP <= 0.0f)
    {
        return curRes;
    }

    // 1. Forward shift (prev -> cur).
    PtPathShiftRuntime sRtFwd = PtPathBuildShiftRuntime(trr);
    sRtFwd.isPrevFrame = false;
    PtSurf fwdSurf = curSurf;
    PtPathReservoir shiftedPrev = prevRes;
    float3 fwdTf = float3(1.0f, 1.0f, 1.0f);
    float jFwd = 1.0f;
    PtPathShiftEval(fwdSurf, shiftedPrev, fParams, sRtFwd, rcParams, fwdTf, jFwd, state);
    if (isfinite(jFwd) && jFwd > 0.0f && PtPathShouldEvalReconn(shiftedPrev))
    {
        PtPathEvalReconnection(fParams, fwdTf, fwdSurf, shiftedPrev, tParams.enableVisibility != 0u, false, state);
    }

    float pCurYp  = all(isfinite(fwdTf)) ? max(0.0f, PtResLuma(fwdTf)) : 0.0f;
    float pPrevXp = all(isfinite(prevRes.targetFn)) ? max(0.0f, PtResLuma(prevRes.targetFn)) : 0.0f;
    float wP = 0.0f;
    if (pCurYp > 0.0f && pPrevXp > 0.0f && isfinite(jFwd) && jFwd > 0.0f
        && isfinite(prevRes.w) && prevRes.w > 0.0f)
    {
        float denomP = mC * pCurYp * jFwd + mP * pPrevXp;
        float misP = (isfinite(denomP) && denomP > 0.0f) ? ((mP * pPrevXp) / denomP) : 0.0f;
        wP = misP * pCurYp * prevRes.w * jFwd;
        if (!isfinite(wP) || wP <= 0.0f) wP = 0.0f;
    }

    // 2. Inverse shift (cur -> prev), unconditional when p_c(x_c) > 0 and m_p > 0.
    float pCurXc = all(isfinite(curRes.targetFn)) ? max(0.0f, PtResLuma(curRes.targetFn)) : 0.0f;
    float wC = 0.0f;
    if (pCurXc > 0.0f)
    {
        PtPathShiftRuntime sRtInv = PtPathBuildShiftRuntime(trr);
        sRtInv.isPrevFrame = true;
        PtSurf invSurf = prevSurf;
        PtPathReservoir shiftedCur = curRes;
        float3 invTf = float3(1.0f, 1.0f, 1.0f);
        float jInv = 1.0f;
        PtPathShiftEval(invSurf, shiftedCur, fParams, sRtInv, rcParams, invTf, jInv, state);
        if (isfinite(jInv) && jInv > 0.0f && PtPathShouldEvalReconn(shiftedCur))
        {
            PtPathEvalReconnection(fParams, invTf, invSurf, shiftedCur, tParams.enableVisibility != 0u, true, state);
        }

        float pPrevScaled = 0.0f;
        if (all(isfinite(invTf)) && isfinite(jInv) && jInv > 0.0f)
        {
            float ps = max(0.0f, PtResLuma(invTf)) * jInv;
            if (isfinite(ps) && ps > 0.0f) pPrevScaled = ps;
        }

        float denomC = mC * pCurXc + mP * pPrevScaled;
        float misC = (isfinite(denomC) && denomC > 0.0f) ? ((mC * pCurXc) / denomC) : 1.0f;
        if (isfinite(curRes.w) && curRes.w > 0.0f)
        {
            wC = misC * pCurXc * curRes.w;
            if (!isfinite(wC) || wC <= 0.0f) wC = 0.0f;
        }
    }

    // 3. Combine & finalize.
    float wSum = wC + wP;
    PtPathReservoir outRes;
    if (isfinite(wSum) && wSum > 0.0f && (PtPathRngNext(rng) * wSum < wP))
    {
        outRes = shiftedPrev;
        outRes.targetFn = fwdTf;
        outRes.age = min(prevRes.age + 1u, PT_RES_AGE_MAX);
        selectedPrev = true;
    }
    else
    {
        outRes = curRes;
        outRes.age = 0u;
        selectedPrev = false;
    }

    outRes.confM = min(mC + mP, PT_RES_MAX_M);
    float outLum = all(isfinite(outRes.targetFn)) ? max(0.0f, PtResLuma(outRes.targetFn)) : 0.0f;
    outRes.w = (isfinite(wSum) && wSum > 0.0f && outLum > 0.0f) ? (wSum / outLum) : 0.0f;
    if (!isfinite(outRes.w) || outRes.w < 0.0f) outRes.w = 0.0f;
    return outRes;
}

#endif // PT_PATH_ENABLE_TEMPORAL && !PENUMBRA_RESTIR_PT_TEMPORAL_H
