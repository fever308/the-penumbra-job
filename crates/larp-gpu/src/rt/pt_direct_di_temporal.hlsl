// Unified Primary Direct Lighting PT -- pass 2 of 3: ReSTIR DI temporal resampling + boiling filter.
//
//   PtDirectTemporalCS, numthreads(16, 16, 1), Dispatch(120, 68, 1) for 1920x1088.
//   (16x16 groups: the ReSTIR DI boiling filter works on one reservoir block per thread group.)
//
// Reads reservoir array 0 (this frame's initial samples) and array 2 (last frame's final reservoirs),
// combines them with clean-room ReSTIR DI temporal resampling and writes array 1.
// The previous surface comes from the other half of the surface ping-pong buffer (u1); reprojection uses
// the camera matrices in the CB, or the motion-vector texture when DIRECT_FLAG_USE_MOTION_VECTORS is set.
#define PT_DI_ENABLE_BOILING_FILTER
#include "pt_direct_surface.hlsli"
#include "penumbra_restir_di.hlsli"

// Screen-space motion of a current-frame point: xy in pixels (previous = current + motion), z = change
// of linear view depth. Returns false when the point was behind the previous camera.
bool PtCameraMotion(uint2 pixel, PtDirectSurface surface, out float3 motion)
{
    float4 p = float4(surface.P, 1.0f);
    float3 c = float3(dot(gDi.prevFromCur0, p), dot(gDi.prevFromCur1, p), dot(gDi.prevFromCur2, p));
    motion = 0.0f;
    if (!(c.z > 1.0e-4f))
        return false;
    float2 ndc = c.xy / c.z;
    float2 prevPixel = float2((ndc.x + 1.0f) * 0.5f * gDi.camD.x, (1.0f - ndc.y) * 0.5f * gDi.camD.y) - 0.5f;
    motion.xy = prevPixel - float2(pixel);
    motion.z = c.z - surface.viewDepth;
    return all(isfinite(motion));
}

[numthreads(16, 16, 1)]
void PtDirectTemporalCS(uint3 dispatchId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID)
{
    uint2 pixel = dispatchId.xy;
    bool inside = pixel.x < PT_DIRECT_WIDTH && pixel.y < PT_DIRECT_HEIGHT;
    PtDiReservoirBufferParams reservoirParams = PtReservoirParams();

    PtDiReservoir reservoir = PtDiEmptyReservoir();
    PtDirectSurface surface = PtEmptySurface();
    if (inside)
    {
        surface = PtSurfLoadGBuffer(int2(pixel), false);
        reservoir = PtDiLoadReservoir(reservoirParams, pixel, PT_DIRECT_RESERVOIR_INIT);
    }

    bool reuse = inside && PtSurfIsValid(surface)
              && PtFlag(DIRECT_FLAG_ENABLE_LOCAL) && PtFlag(DIRECT_FLAG_TEMPORAL) && PtFlag(DIRECT_FLAG_HISTORY_VALID);
    if (reuse)
    {
        float3 motion;
        bool onScreen = PtCameraMotion(pixel, surface, motion);
        if (onScreen && PtFlag(DIRECT_FLAG_USE_MOTION_VECTORS))
            motion.xy = gMotionVectors.Load(int3(pixel, 0)).xy;

        if (onScreen)
        {
            PtDiRng rng = PtDiInitRng(pixel, gDi.frameIndex, PT_DI_SEED_TEMPORAL_RESAMPLING);

            PtDiTemporalResamplingParams tparams;
            tparams.maxHistoryLength = clamp(gDi.maxHistoryLength, 1u, 64u);
            tparams.biasCorrectionMode = min(gDi.temporalBiasCorrection, PT_DI_BIAS_CORRECTION_RAY_TRACED);
            tparams.depthThreshold = gDi.temporalDepthThreshold;
            tparams.normalThreshold = gDi.temporalNormalThreshold;
            tparams.enableVisibilityShortcut = 0u;
            tparams.enablePermutationSampling = 0u;
            tparams.uniformRandomNumber = 0u;
            tparams.permutationSamplingThreshold = 0.0f;
            tparams.enableFallbackSampling = 0u;
            tparams.pad1 = 0u;
            tparams.pad2 = 0u;
            tparams.pad3 = 0u;

            int2 temporalPixel;
            PtSurfLightSample lightSample = PtSurfEmptyLightSample();
            reservoir = PtDiTemporalResampling(pixel, surface, reservoir, rng, PtRuntimeParams(), reservoirParams,
                motion, PT_DIRECT_RESERVOIR_SPATIAL, tparams, temporalPixel, lightSample);

            if (PtFlag(DIRECT_FLAG_TELEMETRY))
                PtTelemetryAdd(PT_DIRECT_TM_TEMPORAL_REUSED, temporalPixel.x >= 0 ? 1u : 0u);
        }
    }

    // Every thread of the group takes part in the filter (it synchronises on a group barrier).
    if (PtFlag(DIRECT_FLAG_BOILING_FILTER))
        PtDiBoilingFilter(groupThreadId.xy, gDi.boilingFilterStrength, reservoir);

    if (inside)
        PtDiStoreReservoir(reservoir, reservoirParams, pixel, PT_DIRECT_RESERVOIR_TEMPORAL);
}
