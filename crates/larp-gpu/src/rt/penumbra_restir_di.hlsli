// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// Penumbra Clean-Room ReSTIR DI Header (penumbra_restir_di.hlsli)
// ============================================================================
// Original GPL-3.0-or-later HLSL 2021 implementation of ReSTIR Direct
// Illumination based on the published algorithm:
//   Benedikt Bitterli, Chris Wyman, Matt Pharr, Peter Shirley, Aaron Lefohn,
//   and Wojciech Jarosz, "Spatiotemporal reservoir resampling for real-time
//   ray tracing with dynamic direct lighting," ACM Trans. Graph. (SIGGRAPH),
//   39(4), 2020.
//
// Pairwise MIS option follows the defensive pairwise balance heuristic from:
//   Daqi Lin, Markus Kettunen, Benedikt Bitterli, Jacopo Pantaleoni,
//   Cem Yuksel, and Chris Wyman, "Generalized Resampled Importance Sampling:
//   Foundations of ReSTIR," ACM Trans. Graph. (SIGGRAPH), 41(4), 2022.
//
// Zero proprietary code or comments. Uses Penumbra's internal 24-byte packed
// DI reservoir layout, 16x16 block-linear tile addressing, and the PtSurf*
// surface bridge implemented by pt_direct_surface.hlsli for the three
// pt_direct_di_* compute shaders.
//
// Phased inclusion (guard-protected, safe to #include multiple times):
//   - Phase 1 (first include): constants, PRNG (public-domain
//     MurmurHash3_x86_32), 24-byte packed DI reservoir, unpack/pack/helpers,
//     and parameter structs.
//   - Phase 2 (after PT_DI_RESERVOIR_BUFFER and PtSurf are
//     defined): 16x16 block-linear load/store, stratified uniform initial
//     sampling, temporal resampling, and spatial resampling.
//   - Phase 3 (when PT_DI_ENABLE_BOILING_FILTER is defined): 16x16
//     wave/groupshared boiling filter.
// ============================================================================

// ----------------------------------------------------------------------------
// Phase 1: Core Constants, PRNG, Reservoir Format & Parameter Structs
// ----------------------------------------------------------------------------
#ifndef PENUMBRA_RESTIR_DI_CORE_INCLUDED
#define PENUMBRA_RESTIR_DI_CORE_INCLUDED

#define PT_DI_RESERVOIR_BLOCK_SIZE 16
#define PT_DI_TILE_SIZE_IN_PIXELS  16
#define PT_DI_INVALID_LIGHT_INDEX  0xffffffffu

#define PT_DI_BIAS_CORRECTION_OFF        0
#define PT_DI_BIAS_CORRECTION_BASIC      1
#define PT_DI_BIAS_CORRECTION_PAIRWISE   2
#define PT_DI_BIAS_CORRECTION_RAY_TRACED 3

#ifndef PT_DI_ENABLE_PRESAMPLING
#define PT_DI_ENABLE_PRESAMPLING 0
#endif

#ifndef PT_DI_STRATIFY_LOCAL_SAMPLING
#define PT_DI_STRATIFY_LOCAL_SAMPLING 1
#endif

#ifndef PT_DI_ALLOWED_BIAS_CORRECTION
#define PT_DI_ALLOWED_BIAS_CORRECTION PT_DI_BIAS_CORRECTION_RAY_TRACED
#endif

#ifndef PT_DI_BOILING_FILTER_GROUP_SIZE
#define PT_DI_BOILING_FILTER_GROUP_SIZE 16
#endif

#define PT_DI_LOCAL_SAMPLING_UNIFORM 0

#define PT_DI_SEED_INITIAL_SAMPLES 1u
#define PT_DI_SEED_TEMPORAL_RESAMPLING      2u
#define PT_DI_SEED_SPATIAL_RESAMPLING       3u

static const uint PT_RESTIR_DI_LIGHT_VALID_BIT   = 0x80000000u;
static const uint PT_RESTIR_DI_LIGHT_INDEX_MASK  = 0x7fffffffu;
static const uint PT_DI_PACKED_RESERVOIR_MAX_M   = 0xffffu;
static const int  PT_RESTIR_DI_TEMPORAL_SAMPLES  = 9;
static const int  PT_RESTIR_DI_TEMPORAL_RADIUS   = 4;
static const float PT_RESTIR_DI_BOIL_NUM         = 10.0f;
static const float PT_RESTIR_DI_BOIL_SUB         = 9.0f;

// --- Counter-based PRNG (public-domain MurmurHash3_x86_32) ---
struct PtDiRng
{
    uint seed;
    uint index;
};

uint PtRestirDiRotl32(uint x, uint r)
{
    return (x << r) | (x >> (32u - r));
}

uint PtRestirDiMurmur3Mix(uint seed, uint key)
{
    uint h = seed;
    uint k = key * 0xcc9e2d51u;
    k = PtRestirDiRotl32(k, 15u);
    k *= 0x1b873593u;
    h ^= k;
    h = PtRestirDiRotl32(h, 13u) * 5u + 0xe6546b64u;
    h ^= 4u;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

PtDiRng PtDiInitRng(uint2 pixelPos, uint frameIndex, uint passIndex)
{
    PtDiRng state;
    uint h = PtRestirDiMurmur3Mix(pixelPos.x + pixelPos.y * 0x9e3779b1u, frameIndex);
    state.seed  = PtRestirDiMurmur3Mix(h, passIndex);
    state.index = 0u;
    return state;
}

float PtDiNextRandom(inout PtDiRng state)
{
    uint v = PtRestirDiMurmur3Mix(state.seed, state.index);
    state.index += 1u;
    uint bits = (v & 0x007fffffu) | 0x3f800000u;
    return asfloat(bits) - 1.0f;
}

// --- 24-Byte Packed DI Reservoir (6 x 32-bit words, internal Penumbra layout) ---
// Zero-initialized memory decodes as an empty/invalid reservoir (sampleLight == 0).
struct PtDiPackedReservoir
{
    float weight;       // +0  finalized inverse-PDF weight W = weightSum / (denom * p_hat(y))
    float targetPdf;    // +4  p_hat(y)
    uint  sampleLight;  // +8  bit 31 = valid, bits 0..30 = light index
    uint  metaAgeShift; // +12 bits 0..7 = dx (i8), bits 8..15 = dy (i8), bits 16..23 = age
    uint  sampleUv;     // +16 unorm16x2: u | (v << 16)
    uint  countVis;     // +20 bits 0..15 = integer M (clamped to MaxM), bits 16..31 = packed visibility
};

struct PtDiReservoir
{
    uint  lightData;
    uint  uvData;
    float weightSum;
    float targetPdf;
    float M;
    uint  packedVisibility;
    int2  spatialDistance;
    uint  age;
};

PtDiReservoir PtDiEmptyReservoir()
{
    PtDiReservoir r;
    r.lightData        = 0u;
    r.uvData           = 0u;
    r.weightSum        = 0.0f;
    r.targetPdf        = 0.0f;
    r.M                = 0.0f;
    r.packedVisibility = 0u;
    r.spatialDistance  = int2(0, 0);
    r.age              = 0u;
    return r;
}

bool PtDiIsValidReservoir(PtDiReservoir r)
{
    return (r.lightData & PT_RESTIR_DI_LIGHT_VALID_BIT) != 0u;
}

uint PtDiGetReservoirLightIndex(PtDiReservoir r)
{
    return r.lightData & PT_RESTIR_DI_LIGHT_INDEX_MASK;
}

uint PtRestirDiPackUV(float2 uv)
{
    uint ux = uint(saturate(uv.x) * 65535.0f);
    uint uy = uint(saturate(uv.y) * 65535.0f);
    return (ux & 0xffffu) | (uy << 16u);
}

float2 PtDiGetReservoirSampleUV(PtDiReservoir r)
{
    return float2(r.uvData & 0xffffu, r.uvData >> 16u) / 65535.0f;
}

float PtDiGetReservoirInvPdf(PtDiReservoir r)
{
    return r.weightSum;
}

void PtDiStoreVisibility(inout PtDiReservoir r, float3 visibility, bool discardIfInvisible)
{
    if (discardIfInvisible && all(visibility <= 0.0f))
    {
        // Drop the occluded sample while preserving M so the estimator stays unbiased.
        r.lightData = 0u;
        r.weightSum = 0.0f;
        return;
    }
    uint vr = uint(round(saturate(visibility.x) * 31.0f));
    uint vg = uint(round(saturate(visibility.y) * 31.0f));
    uint vb = uint(round(saturate(visibility.z) * 31.0f));
    r.packedVisibility = (vr & 31u) | ((vg & 31u) << 5u) | ((vb & 31u) << 10u);
}

PtDiPackedReservoir PtDiPackReservoir(PtDiReservoir r)
{
    PtDiPackedReservoir p;
    if (!isfinite(r.weightSum) || !isfinite(r.targetPdf) || r.weightSum < 0.0f || r.targetPdf < 0.0f)
    {
        p.weight       = 0.0f;
        p.targetPdf    = 0.0f;
        p.sampleLight  = 0u;
        p.metaAgeShift = 0u;
        p.sampleUv     = 0u;
        p.countVis     = 0u;
        return p;
    }
    uint clampedM = min(uint(floor(max(r.M, 0.0f))), PT_DI_PACKED_RESERVOIR_MAX_M);
    uint dx = uint(clamp(r.spatialDistance.x, -128, 127)) & 0xffu;
    uint dy = uint(clamp(r.spatialDistance.y, -128, 127)) & 0xffu;
    p.weight       = r.weightSum;
    p.targetPdf    = r.targetPdf;
    p.sampleLight  = r.lightData;
    p.metaAgeShift = dx | (dy << 8u) | ((r.age & 0xffu) << 16u);
    p.sampleUv     = r.uvData;
    p.countVis     = (clampedM & 0xffffu) | ((r.packedVisibility & 0xffffu) << 16u);
    return p;
}

PtDiReservoir PtDiUnpackReservoir(PtDiPackedReservoir p)
{
    PtDiReservoir r = PtDiEmptyReservoir();
    if (!isfinite(p.weight) || !isfinite(p.targetPdf) || p.weight < 0.0f || p.targetPdf < 0.0f)
        return r;
    r.weightSum        = p.weight;
    r.targetPdf        = p.targetPdf;
    r.lightData        = p.sampleLight;
    r.spatialDistance  = int2(int(p.metaAgeShift << 24u) >> 24, int(p.metaAgeShift << 16u) >> 24);
    r.age              = (p.metaAgeShift >> 16u) & 0xffu;
    r.uvData           = p.sampleUv;
    r.M                = float(p.countVis & 0xffffu);
    r.packedVisibility = p.countVis >> 16u;
    return r;
}

// --- Core RIS / Reservoir Operations (Bitterli et al. 2020, Alg. 2 & 4) ---
bool PtRestirDiStreamSample(
    inout PtDiReservoir reservoir,
    uint lightIndex,
    float2 uv,
    float random,
    float targetPdf,
    float invSourcePdf)
{
    float risWeight = targetPdf * invSourcePdf;
    reservoir.M += 1.0f;
    reservoir.weightSum += risWeight;

    bool selectSample = (random * reservoir.weightSum < risWeight);
    if (selectSample)
    {
        reservoir.lightData = PT_RESTIR_DI_LIGHT_VALID_BIT | (lightIndex & PT_RESTIR_DI_LIGHT_INDEX_MASK);
        reservoir.uvData    = PtRestirDiPackUV(uv);
        reservoir.targetPdf = targetPdf;
        reservoir.age       = 0u;
    }
    return selectSample;
}

bool PtDiCombineReservoirs(
    inout PtDiReservoir reservoir,
    PtDiReservoir newReservoir,
    float random,
    float targetPdf)
{
    float risWeight = targetPdf * newReservoir.weightSum * newReservoir.M;
    reservoir.M += newReservoir.M;
    reservoir.weightSum += risWeight;

    bool selectSample = (random * reservoir.weightSum < risWeight);
    if (selectSample)
    {
        reservoir.lightData        = newReservoir.lightData;
        reservoir.uvData           = newReservoir.uvData;
        reservoir.targetPdf        = targetPdf;
        reservoir.packedVisibility = newReservoir.packedVisibility;
        reservoir.spatialDistance  = newReservoir.spatialDistance;
        reservoir.age              = newReservoir.age;
    }
    return selectSample;
}

void PtDiFinalizeResampling(
    inout PtDiReservoir reservoir,
    float normalizationNumerator,
    float normalizationDenominator)
{
    float denom = reservoir.targetPdf * normalizationDenominator;
    reservoir.weightSum = (denom > 0.0f) ? ((reservoir.weightSum * normalizationNumerator) / denom) : 0.0f;
}

// --- Parameter Structs ---
struct PtDiRuntimeParams
{
    uint neighborOffsetMask;
    uint activeCheckerboardField;
    uint frameIndex;
    uint pad1;
};

struct PtDiReservoirBufferParams
{
    uint reservoirBlockRowPitch;
    uint reservoirArrayPitch;
    uint pad1;
    uint pad2;
};

struct PtDiLightRegion
{
    uint firstLightIndex;
    uint numLights;
    uint pad1;
    uint pad2;
};

struct PtDiEnvironmentLightParams
{
    uint lightPresent;
    uint lightIndex;
    uint pad1;
    uint pad2;
};

struct PtDiLightBufferParams
{
    PtDiLightRegion          localLightBufferRegion;
    PtDiLightRegion          infiniteLightBufferRegion;
    PtDiEnvironmentLightParams environmentLightParams;
};

struct PtDiInitialSamplingParams
{
    uint  numLocalLightSamples;
    uint  numInfiniteLightSamples;
    uint  numEnvironmentSamples;
    uint  numBrdfSamples;
    float brdfCutoff;
    float brdfRayMinT;
    uint  localLightSamplingMode;
    uint  enableInitialVisibility;
    uint  environmentMapImportanceSampling;
    uint  pad1;
    uint  pad2;
    uint  pad3;
};

struct PtDiTemporalResamplingParams
{
    uint  maxHistoryLength;
    uint  biasCorrectionMode;
    float depthThreshold;
    float normalThreshold;
    uint  enableVisibilityShortcut;
    uint  enablePermutationSampling;
    uint  uniformRandomNumber;
    float permutationSamplingThreshold;
    uint  enableFallbackSampling;
    uint  pad1;
    uint  pad2;
    uint  pad3;
};

struct PtDiSpatialResamplingParams
{
    uint  numSamples;
    uint  numDisocclusionBoostSamples;
    float samplingRadius;
    uint  biasCorrectionMode;
    float depthThreshold;
    float normalThreshold;
    uint  targetHistoryLength;
    uint  enableMaterialSimilarityTest;
    uint  discountNaiveSamples;
    uint  neighborOffsetSamplingMode;
    uint  pad2;
    uint  pad3;
};

#endif // PENUMBRA_RESTIR_DI_CORE_INCLUDED

// ----------------------------------------------------------------------------
// Phase 2: Buffer Storage & ReSTIR DI Resampling Passes
// ----------------------------------------------------------------------------
#if defined(PT_DI_RESERVOIR_BUFFER) && defined(PtSurf) && !defined(PENUMBRA_RESTIR_DI_ALGO_INCLUDED)
#define PENUMBRA_RESTIR_DI_ALGO_INCLUDED

// 16x16 block-linear reservoir index matching host ReservoirLayout::reservoir_pointer.
uint PtDiReservoirIndex(PtDiReservoirBufferParams params, uint2 pos, uint arrayIndex)
{
    uint2 blockIdx = pos >> 4u;
    uint2 inBlock  = pos & 15u;
    return arrayIndex * params.reservoirArrayPitch
         + blockIdx.y * params.reservoirBlockRowPitch
         + blockIdx.x * 256u
         + (inBlock.y << 4u)
         + inBlock.x;
}

PtDiReservoir PtDiLoadReservoir(PtDiReservoirBufferParams params, uint2 pos, uint arrayIndex)
{
    return PtDiUnpackReservoir(PT_DI_RESERVOIR_BUFFER[PtDiReservoirIndex(params, pos, arrayIndex)]);
}

void PtDiStoreReservoir(PtDiReservoir r, PtDiReservoirBufferParams params, uint2 pos, uint arrayIndex)
{
    PT_DI_RESERVOIR_BUFFER[PtDiReservoirIndex(params, pos, arrayIndex)] = PtDiPackReservoir(r);
}

bool PtRestirDiIsValidNeighbor(
    float3 refNormal,
    float  refDepth,
    PtSurf neighbor,
    float  normalThreshold,
    float  depthThreshold)
{
    if (!PtSurfIsValid(neighbor))
        return false;
    if (dot(PtSurfGetNormal(neighbor), refNormal) < normalThreshold)
        return false;
    if (depthThreshold > 0.0f)
    {
        float nd = PtSurfGetLinearDepth(neighbor);
        if (abs(refDepth - nd) > depthThreshold * max(refDepth, nd))
            return false;
    }
    return true;
}

// --- Initial Candidate Sampling (Stratified Uniform over Local Lights) ---
PtDiReservoir PtDiSampleInitialLights(
    inout PtDiRng rng,
    inout PtDiRng tileRng,
    PtSurf surface,
    PtDiInitialSamplingParams sampleParams,
    PtDiLightBufferParams lightParams,
    out PtSurfLightSample lightSample)
{
    PtDiReservoir state = PtDiEmptyReservoir();
    lightSample = PtSurfEmptyLightSample();

    uint firstLight = lightParams.localLightBufferRegion.firstLightIndex;
    uint numLights  = lightParams.localLightBufferRegion.numLights;
    uint numSamples = sampleParams.numLocalLightSamples;
    if (numLights == 0u || numSamples == 0u)
        return state;

    float invSourcePdf = float(numLights);
    for (uint i = 0u; i < numSamples; ++i)
    {
        float rnd = PtDiNextRandom(rng);
#if PT_DI_STRATIFY_LOCAL_SAMPLING
        rnd = (rnd + float(i)) / float(numSamples);
#endif
        uint lightIndex = firstLight + min(uint(floor(rnd * float(numLights))), numLights - 1u);
        float2 uv = float2(PtDiNextRandom(rng), PtDiNextRandom(rng));

        PtSurfLightInfo lightInfo = PtSurfLoadLightInfo(lightIndex, false);
        PtSurfLightSample candSample = PtSurfSampleLight(lightInfo, surface, uv);
        float targetPdf = PtSurfEvalTargetPdf(candSample, surface);

        float risRnd = PtDiNextRandom(rng);
        if (PtRestirDiStreamSample(state, lightIndex, uv, risRnd, targetPdf, invSourcePdf))
            lightSample = candSample;
    }

    PtDiFinalizeResampling(state, 1.0f, float(numSamples));
    state.M = 1.0f;

    if (sampleParams.enableInitialVisibility != 0u && PtDiIsValidReservoir(state))
    {
        if (!PtSurfIsVisible(surface, lightSample))
            PtDiStoreVisibility(state, 0.0f, true);
    }

    return state;
}

// --- Temporal Resampling (Bitterli et al. 2020, Sec. 4.2 & 4.3) ---
PtDiReservoir PtDiTemporalResampling(
    uint2 pixelPosition,
    PtSurf surface,
    PtDiReservoir curSample,
    inout PtDiRng rng,
    PtDiRuntimeParams runtimeParams,
    PtDiReservoirBufferParams reservoirParams,
    float3 motionVector,
    uint historyBufferIndex,
    PtDiTemporalResamplingParams tparams,
    out int2 temporalSamplePixelPos,
    out PtSurfLightSample selectedLightSample)
{
    temporalSamplePixelPos = int2(-1, -1);
    selectedLightSample = PtSurfEmptyLightSample();

    float historyLimit = min(float(PT_DI_PACKED_RESERVOIR_MAX_M), float(tparams.maxHistoryLength) * curSample.M);

    PtDiReservoir state = PtDiEmptyReservoir();
    PtDiCombineReservoirs(state, curSample, 0.5f, curSample.targetPdf);

    int selectedPrevLightIdx = PtDiIsValidReservoir(curSample)
        ? PtSurfTranslateLightIndex(PtDiGetReservoirLightIndex(curSample), true)
        : -1;

    float2 jitter = float2(PtDiNextRandom(rng), PtDiNextRandom(rng)) - 0.5f;
    int2 basePrevPixel = int2(round(float2(pixelPosition) + motionVector.xy + jitter));
    float expectedDepth = PtSurfGetLinearDepth(surface) + motionVector.z;
    float3 refNormal = PtSurfGetNormal(surface);

    int searchRadius = (runtimeParams.activeCheckerboardField == 0u) ? PT_RESTIR_DI_TEMPORAL_RADIUS : 8;
    bool found = false;
    PtSurf temporalSurface = PtSurfEmpty();

    for (int i = 0; i < PT_RESTIR_DI_TEMPORAL_SAMPLES; ++i)
    {
        int2 offset = int2(0, 0);
        if (i > 0)
        {
            offset = int2(
                int((PtDiNextRandom(rng) - 0.5f) * float(searchRadius)),
                int((PtDiNextRandom(rng) - 0.5f) * float(searchRadius)));
        }
        int2 candPixel = basePrevPixel + offset;
        PtSurf candSurface = PtSurfLoadGBuffer(candPixel, true);
        if (PtRestirDiIsValidNeighbor(refNormal, expectedDepth, candSurface, tparams.normalThreshold, tparams.depthThreshold))
        {
            temporalSurface = candSurface;
            temporalSamplePixelPos = candPixel;
            found = true;
            break;
        }
    }

    float prevM = 0.0f;
    bool selectedPrev = false;

    if (found)
    {
        PtDiReservoir prevReservoir = PtDiLoadReservoir(reservoirParams, uint2(temporalSamplePixelPos), historyBufferIndex);
        prevReservoir.M = min(prevReservoir.M, historyLimit);
        prevM = prevReservoir.M;

        float prevTargetPdf = 0.0f;
        PtSurfLightSample prevSample = PtSurfEmptyLightSample();
        int origPrevLightIdx = -1;

        if (PtDiIsValidReservoir(prevReservoir))
        {
            origPrevLightIdx = int(PtDiGetReservoirLightIndex(prevReservoir));
            int curLightIdx = PtSurfTranslateLightIndex(uint(origPrevLightIdx), false);
            if (curLightIdx >= 0)
            {
                prevReservoir.lightData = PT_RESTIR_DI_LIGHT_VALID_BIT | (uint(curLightIdx) & PT_RESTIR_DI_LIGHT_INDEX_MASK);
                float2 uv = PtDiGetReservoirSampleUV(prevReservoir);
                PtSurfLightInfo lightInfo = PtSurfLoadLightInfo(uint(curLightIdx), false);
                prevSample = PtSurfSampleLight(lightInfo, surface, uv);
                prevTargetPdf = PtSurfEvalTargetPdf(prevSample, surface);
            }
            else
            {
                prevReservoir.lightData = 0u;
                prevReservoir.weightSum = 0.0f;
            }
        }

        float combineRnd = PtDiNextRandom(rng);
        if (PtDiCombineReservoirs(state, prevReservoir, combineRnd, prevTargetPdf))
        {
            selectedPrev = true;
            selectedPrevLightIdx = origPrevLightIdx;
            selectedLightSample = prevSample;
            state.age = min(state.age + 1u, 255u);
        }
    }

#if PT_DI_ALLOWED_BIAS_CORRECTION >= PT_DI_BIAS_CORRECTION_BASIC
    uint biasMode = min(tparams.biasCorrectionMode, uint(PT_DI_ALLOWED_BIAS_CORRECTION));
    if (biasMode >= PT_DI_BIAS_CORRECTION_BASIC)
    {
        float pi = state.targetPdf;
        float piSum = state.targetPdf * curSample.M;

        if (PtDiIsValidReservoir(state) && found && selectedPrevLightIdx >= 0 && prevM > 0.0f)
        {
            float2 uv = PtDiGetReservoirSampleUV(state);
            PtSurfLightInfo lightInfo = PtSurfLoadLightInfo(uint(selectedPrevLightIdx), true);
            PtSurfLightSample candSample = PtSurfSampleLight(lightInfo, temporalSurface, uv);
            float ps = PtSurfEvalTargetPdf(candSample, temporalSurface);

#if PT_DI_ALLOWED_BIAS_CORRECTION >= PT_DI_BIAS_CORRECTION_RAY_TRACED
            if (biasMode == PT_DI_BIAS_CORRECTION_RAY_TRACED && ps > 0.0f)
            {
                if (!PtSurfIsTemporallyVisible(surface, temporalSurface, candSample))
                    ps = 0.0f;
            }
#endif
            pi = selectedPrev ? ps : pi;
            piSum += ps * prevM;
        }

        PtDiFinalizeResampling(state, pi, piSum);
    }
    else
#endif
    {
        PtDiFinalizeResampling(state, 1.0f, state.M);
    }

    return state;
}

// --- Spatial Resampling (Bitterli et al. 2020, Sec. 4.4 & 4.5) ---
int2 PtRestirDiSpatialNeighborPos(
    uint2 pixelPosition,
    uint startSeqIdx,
    uint sampleIdx,
    uint neighborOffsetMask,
    float samplingRadius)
{
    uint idx = (startSeqIdx + sampleIdx) & neighborOffsetMask;
    float2 offset = PT_DI_NEIGHBOR_OFFSETS_BUFFER[idx].xy;
    int2 pos = int2(pixelPosition) + int2(offset * samplingRadius);
    return PtSurfClampToView(pos, false);
}

PtDiReservoir PtDiSpatialResampling(
    uint2 pixelPosition,
    PtSurf surface,
    PtDiReservoir centerSample,
    inout PtDiRng rng,
    PtDiRuntimeParams runtimeParams,
    PtDiReservoirBufferParams reservoirParams,
    uint inputBufferIndex,
    PtDiSpatialResamplingParams sparams,
    out PtSurfLightSample selectedLightSample)
{
    selectedLightSample = PtSurfEmptyLightSample();

    uint numSpatialSamples = (centerSample.M < float(sparams.targetHistoryLength))
        ? max(sparams.numDisocclusionBoostSamples, sparams.numSamples)
        : sparams.numSamples;
    numSpatialSamples = min(numSpatialSamples, 32u);

    uint startSeqIdx = uint(PtDiNextRandom(rng) * float(runtimeParams.neighborOffsetMask));
    float3 refNormal = PtSurfGetNormal(surface);
    float refDepth = PtSurfGetLinearDepth(surface);
    PtSurfMaterial refMaterial = PtSurfGetMaterial(surface);

    uint biasMode = min(sparams.biasCorrectionMode, uint(PT_DI_ALLOWED_BIAS_CORRECTION));

#if PT_DI_ALLOWED_BIAS_CORRECTION >= PT_DI_BIAS_CORRECTION_PAIRWISE
    if (biasMode == PT_DI_BIAS_CORRECTION_PAIRWISE)
    {
        // Single-pass defensive pairwise MIS (zero local arrays -> zero alloca).
        PtDiReservoir state = PtDiEmptyReservoir();
        bool centerValid = PtDiIsValidReservoir(centerSample);
        float centerM = centerSample.M;
        float kFactor = float(max(numSpatialSamples, 1u));
        float canonicalMisSum = 0.0f;
        uint validCount = 0u;

        PtSurfLightInfo centerLightInfo = PtSurfEmptyLightInfo();
        if (centerValid)
            centerLightInfo = PtSurfLoadLightInfo(PtDiGetReservoirLightIndex(centerSample), false);
        float2 centerUv = PtDiGetReservoirSampleUV(centerSample);

        for (uint i = 0u; i < numSpatialSamples; ++i)
        {
            int2 neighborPos = PtRestirDiSpatialNeighborPos(
                pixelPosition, startSeqIdx, i, runtimeParams.neighborOffsetMask, sparams.samplingRadius);
            PtSurf neighborSurface = PtSurfLoadGBuffer(neighborPos, false);
            bool ok = PtRestirDiIsValidNeighbor(refNormal, refDepth, neighborSurface, sparams.normalThreshold, sparams.depthThreshold);
            if (ok && sparams.enableMaterialSimilarityTest != 0u)
                ok = PtSurfAreMaterialsSimilar(refMaterial, PtSurfGetMaterial(neighborSurface));
            if (!ok)
                continue;

            validCount += 1u;
            PtDiReservoir nb = PtDiLoadReservoir(reservoirParams, uint2(neighborPos), inputBufferIndex);
            float nbM = nb.M;
            float nbTargetAtCenter = 0.0f;
            PtSurfLightSample nbSample = PtSurfEmptyLightSample();

            if (PtDiIsValidReservoir(nb))
            {
                PtSurfLightInfo nbLightInfo = PtSurfLoadLightInfo(PtDiGetReservoirLightIndex(nb), false);
                nbSample = PtSurfSampleLight(nbLightInfo, surface, PtDiGetReservoirSampleUV(nb));
                nbTargetAtCenter = PtSurfEvalTargetPdf(nbSample, surface);
            }

            // Pairwise balance weight for neighbor sample x_i against canonical pixel c.
            float nbNum = kFactor * nbM * nb.targetPdf;
            float nbDen = nbNum + centerM * nbTargetAtCenter;
            float misNb = (nbDen > 0.0f) ? (nbNum / nbDen) : 0.0f;
            float risWeight = misNb * nbTargetAtCenter * nb.weightSum;

            float rnd = PtDiNextRandom(rng);
            state.M += nbM;
            state.weightSum += risWeight;
            if (rnd * state.weightSum < risWeight)
            {
                state.lightData        = nb.lightData;
                state.uvData           = nb.uvData;
                state.targetPdf        = nbTargetAtCenter;
                state.packedVisibility = nb.packedVisibility;
                state.spatialDistance  = nb.spatialDistance;
                state.age              = nb.age;
                selectedLightSample    = nbSample;
            }

            // Complement pairwise balance weight for canonical sample x_c against neighbor i.
            if (centerValid && centerSample.targetPdf > 0.0f)
            {
                PtSurfLightSample cAtNb = PtSurfSampleLight(centerLightInfo, neighborSurface, centerUv);
                float cTargetAtNb = PtSurfEvalTargetPdf(cAtNb, neighborSurface);
                float cNum = centerM * centerSample.targetPdf;
                float cDen = cNum + kFactor * nbM * cTargetAtNb;
                canonicalMisSum += (cDen > 0.0f) ? (cNum / cDen) : 1.0f;
            }
            else if (nbM <= 0.0f)
            {
                canonicalMisSum += 1.0f;
            }
        }

        float normDenom = (validCount > 0u) ? float(validCount) : 1.0f;
        float misCanonical = (validCount > 0u) ? (canonicalMisSum / normDenom) : 1.0f;
        float centerRisWeight = misCanonical * centerSample.targetPdf * centerSample.weightSum * normDenom;
        state.M += centerM;
        state.weightSum += centerRisWeight;
        float centerRnd = PtDiNextRandom(rng);
        if (centerRisWeight > 0.0f && centerRnd * state.weightSum < centerRisWeight)
        {
            state.lightData        = centerSample.lightData;
            state.uvData           = centerSample.uvData;
            state.targetPdf        = centerSample.targetPdf;
            state.packedVisibility = centerSample.packedVisibility;
            state.spatialDistance  = centerSample.spatialDistance;
            state.age              = centerSample.age;
            selectedLightSample    = PtSurfEmptyLightSample();
        }

        PtDiFinalizeResampling(state, 1.0f, normDenom);
        return state;
    }
#endif

    // Standard RIS + optional balance-heuristic MIS (OFF / BASIC / RAY_TRACED).
    // Uses a 32-bit validNeighborMask and recomputes neighbor coords in pass 2 to avoid dynamic alloca.
    PtDiReservoir state = PtDiEmptyReservoir();
    PtDiCombineReservoirs(state, centerSample, 0.5f, centerSample.targetPdf);

    uint validNeighborMask = 0u;
    int selectedIdx = -1;

    for (uint i = 0u; i < numSpatialSamples; ++i)
    {
        int2 neighborPos = PtRestirDiSpatialNeighborPos(
            pixelPosition, startSeqIdx, i, runtimeParams.neighborOffsetMask, sparams.samplingRadius);
        PtSurf neighborSurface = PtSurfLoadGBuffer(neighborPos, false);
        bool ok = PtRestirDiIsValidNeighbor(refNormal, refDepth, neighborSurface, sparams.normalThreshold, sparams.depthThreshold);
        if (ok && sparams.enableMaterialSimilarityTest != 0u)
            ok = PtSurfAreMaterialsSimilar(refMaterial, PtSurfGetMaterial(neighborSurface));
        if (!ok)
            continue;

        validNeighborMask |= (1u << i);
        PtDiReservoir nb = PtDiLoadReservoir(reservoirParams, uint2(neighborPos), inputBufferIndex);

        float nbTargetPdf = 0.0f;
        PtSurfLightSample nbSample = PtSurfEmptyLightSample();
        if (PtDiIsValidReservoir(nb))
        {
            PtSurfLightInfo nbLightInfo = PtSurfLoadLightInfo(PtDiGetReservoirLightIndex(nb), false);
            nbSample = PtSurfSampleLight(nbLightInfo, surface, PtDiGetReservoirSampleUV(nb));
            nbTargetPdf = PtSurfEvalTargetPdf(nbSample, surface);
        }

        float combineRnd = PtDiNextRandom(rng);
        if (PtDiCombineReservoirs(state, nb, combineRnd, nbTargetPdf))
        {
            selectedIdx = int(i);
            selectedLightSample = nbSample;
        }
    }

#if PT_DI_ALLOWED_BIAS_CORRECTION >= PT_DI_BIAS_CORRECTION_BASIC
    if (biasMode >= PT_DI_BIAS_CORRECTION_BASIC && PtDiIsValidReservoir(state))
    {
        float pi = state.targetPdf;
        float piSum = state.targetPdf * centerSample.M;

        PtSurfLightInfo selLightInfo = PtSurfLoadLightInfo(PtDiGetReservoirLightIndex(state), false);
        float2 selUv = PtDiGetReservoirSampleUV(state);

        for (uint i = 0u; i < numSpatialSamples; ++i)
        {
            if ((validNeighborMask & (1u << i)) == 0u)
                continue;

            int2 neighborPos = PtRestirDiSpatialNeighborPos(
                pixelPosition, startSeqIdx, i, runtimeParams.neighborOffsetMask, sparams.samplingRadius);
            PtSurf neighborSurface = PtSurfLoadGBuffer(neighborPos, false);
            PtDiReservoir nb = PtDiLoadReservoir(reservoirParams, uint2(neighborPos), inputBufferIndex);

            PtSurfLightSample candSample = PtSurfSampleLight(selLightInfo, neighborSurface, selUv);
            float ps = PtSurfEvalTargetPdf(candSample, neighborSurface);

#if PT_DI_ALLOWED_BIAS_CORRECTION >= PT_DI_BIAS_CORRECTION_RAY_TRACED
            if (biasMode == PT_DI_BIAS_CORRECTION_RAY_TRACED && ps > 0.0f)
            {
                if (!PtSurfIsVisible(neighborSurface, candSample))
                    ps = 0.0f;
            }
#endif
            pi = (selectedIdx == int(i)) ? ps : pi;
            piSum += ps * nb.M;
        }

        PtDiFinalizeResampling(state, pi, piSum);
    }
    else
#endif
    {
        PtDiFinalizeResampling(state, 1.0f, state.M);
    }

    return state;
}

#endif // PT_DI_RESERVOIR_BUFFER && PtSurf

// ----------------------------------------------------------------------------
// Phase 3: 16x16 Boiling Filter (Wave + Group-Shared Reduction)
// ----------------------------------------------------------------------------
#if defined(PT_DI_ENABLE_BOILING_FILTER) && !defined(PENUMBRA_RESTIR_DI_BOILING_INCLUDED)
#define PENUMBRA_RESTIR_DI_BOILING_INCLUDED

// Supports any SM 6.6 wave size in [4, 128] for a 16x16 thread group (at most 64 waves).
static const uint PT_RESTIR_DI_BOIL_MAX_WAVES = 64u;
groupshared float g_PtRestirDiBoilWeightSum[PT_RESTIR_DI_BOIL_MAX_WAVES];
groupshared uint  g_PtRestirDiBoilCount[PT_RESTIR_DI_BOIL_MAX_WAVES];

bool PtDiBoilingFilter(uint2 localIndex, float filterStrength, inout PtDiReservoir reservoir)
{
    if (filterStrength <= 0.0f)
        return false;

    float boilingFilterMultiplier = PT_RESTIR_DI_BOIL_NUM / clamp(filterStrength, 1e-6f, 1.0f) - PT_RESTIR_DI_BOIL_SUB;

    uint linearIdx = localIndex.y * PT_DI_BOILING_FILTER_GROUP_SIZE + localIndex.x;
    uint laneCount = WaveGetLaneCount();
    uint waveIdx   = linearIdx / laneCount;
    uint numWaves  = (PT_DI_BOILING_FILTER_GROUP_SIZE * PT_DI_BOILING_FILTER_GROUP_SIZE) / laneCount;

    float w = (reservoir.weightSum > 0.0f && isfinite(reservoir.weightSum)) ? reservoir.weightSum : 0.0f;
    uint  c = (w > 0.0f) ? 1u : 0u;

    float waveSum = WaveActiveSum(w);
    uint  waveCnt = WaveActiveSum(c);

    if (WaveIsFirstLane())
    {
        g_PtRestirDiBoilWeightSum[waveIdx] = waveSum;
        g_PtRestirDiBoilCount[waveIdx]     = waveCnt;
    }

    GroupMemoryBarrierWithGroupSync();

    float totalSum = 0.0f;
    uint  totalCnt = 0u;
    for (uint i = 0u; i < numWaves; ++i)
    {
        totalSum += g_PtRestirDiBoilWeightSum[i];
        totalCnt += g_PtRestirDiBoilCount[i];
    }

    float avgWeight = (totalCnt > 0u) ? (totalSum / float(totalCnt)) : 0.0f;
    if (w > avgWeight * boilingFilterMultiplier)
    {
        reservoir = PtDiEmptyReservoir();
        return true;
    }
    return false;
}

#endif // PT_DI_ENABLE_BOILING_FILTER
