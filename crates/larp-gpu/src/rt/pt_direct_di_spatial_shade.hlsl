// Unified Primary Direct Lighting PT -- pass 3 of 3: ReSTIR DI spatial resampling, final shading of
// the local lights, direct sun, and the two output textures.
//
//   PtDirectSpatialShadeCS, numthreads(8, 8, 1), Dispatch(240, 136, 1) for 1920x1088.
//
// Reads reservoir array 1, runs clean-room ReSTIR DI spatial resampling, traces the final local-light
// shadow ray, stores the result in array 2 (next frame's history), then evaluates the sun disk with
// dual-TLAS shadow rays and writes
//   u2 ptDirectDiffuse  (TL_PS t244 space1): demodulated direct diffuse, a = valid + 2 * charLightsOff
//   u3 ptDirectSpecular (TL_PS t245 space1): direct specular radiance,   a = sun visibility
// DIRECT_FLAG_ENABLE_SUN and DIRECT_FLAG_ENABLE_LOCAL select sun-only, local-only or both.
#include "pt_direct_surface.hlsli"
#include "penumbra_restir_di.hlsli"

[numthreads(8, 8, 1)]
void PtDirectSpatialShadeCS(uint3 dispatchId : SV_DispatchThreadID)
{
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= PT_DIRECT_WIDTH || pixel.y >= PT_DIRECT_HEIGHT)
        return;

    bool telemetry = PtFlag(DIRECT_FLAG_TELEMETRY);
    // Runtime end-user toggle (lead reservation: flags bit 2, 1 = ON). Forwarded to TL_PS in alpha.
    float charLightsAlpha = PtFlag(DIRECT_FLAG_CHAR_ONLY_LIGHTS) ? 0.0f : PT_DIRECT_ALPHA_CHAR_LIGHTS_OFF;

    PtDiReservoirBufferParams reservoirParams = PtReservoirParams();
    PtDirectSurface surface = PtSurfLoadGBuffer(int2(pixel), false);
    bool valid = PtSurfIsValid(surface);

    float3 diffuse = 0.0f;
    float3 specular = 0.0f;
    float sunVisibility = 1.0f;

    PtDiReservoir reservoir = PtDiEmptyReservoir();
    if (valid && PtFlag(DIRECT_FLAG_ENABLE_LOCAL))
    {
        reservoir = PtDiLoadReservoir(reservoirParams, pixel, PT_DIRECT_RESERVOIR_TEMPORAL);
        PtSurfLightSample lightSample = PtSurfEmptyLightSample();

        if (PtFlag(DIRECT_FLAG_SPATIAL))
        {
            PtDiRng rng = PtDiInitRng(pixel, gDi.frameIndex, PT_DI_SEED_SPATIAL_RESAMPLING);

            PtDiSpatialResamplingParams sparams;
            sparams.numSamples = clamp(gDi.numSpatialSamples, 1u, 16u);
            sparams.numDisocclusionBoostSamples = min(gDi.numDisocclusionBoostSamples, 16u);
            sparams.samplingRadius = gDi.spatialSamplingRadius;
            sparams.biasCorrectionMode = min(gDi.spatialBiasCorrection, PT_DI_BIAS_CORRECTION_RAY_TRACED);
            sparams.depthThreshold = gDi.spatialDepthThreshold;
            sparams.normalThreshold = gDi.spatialNormalThreshold;
            sparams.targetHistoryLength = clamp(gDi.maxHistoryLength, 1u, 64u);
            sparams.enableMaterialSimilarityTest = 1u;
            sparams.discountNaiveSamples = 0u;
            sparams.neighborOffsetSamplingMode = 0u;
            sparams.pad2 = 0u;
            sparams.pad3 = 0u;

            reservoir = PtDiSpatialResampling(pixel, surface, reservoir, rng, PtRuntimeParams(), reservoirParams,
                PT_DIRECT_RESERVOIR_TEMPORAL, sparams, lightSample);
        }

        if (PtDiIsValidReservoir(reservoir))
        {
            // Re-evaluate the stored (light, uv) against this surface: the sample is a pure function of them.
            PtSurfLightInfo lightInfo = PtSurfLoadLightInfo(PtDiGetReservoirLightIndex(reservoir), false);
            lightSample = PtSurfSampleLight(lightInfo, surface, PtDiGetReservoirSampleUV(reservoir));

            bool lit = false;
            if (lightSample.solidAnglePdf > 0.0f && PtDirectionContributes(surface, lightSample.dir, gDi.skinWrap, gDi.skinScatterWeight))
            {
                lit = PtSurfIsVisible(surface, lightSample);
                if (lit)
                {
                    PtBrdfEval e = PtEvalBrdf(surface, lightSample.dir, gDi.skinWrap, gDi.skinScatterWeight, 0.0f);
                    float3 weighted = lightSample.radiance * (PtDiGetReservoirInvPdf(reservoir) / lightSample.solidAnglePdf);
                    diffuse += weighted * e.diffuse;
                    specular += weighted * e.specular;
                }
                if (telemetry)
                {
                    PtTelemetryAdd(PT_DIRECT_TM_LOCAL_SHADE_RAYS, 1u);
                    PtTelemetryAdd(PT_DIRECT_TM_LOCAL_SHADE_LIT, lit ? 1u : 0u);
                }
            }
            // An occluded sample is dropped from the history; its M is kept, so the estimate stays unbiased.
            if (!lit)
                PtDiStoreVisibility(reservoir, 0.0f, true);
            if (telemetry)
                PtTelemetryAdd(PT_DIRECT_TM_SPATIAL_VALID, 1u);
        }
    }
    PtDiStoreReservoir(reservoir, reservoirParams, pixel, PT_DIRECT_RESERVOIR_SPATIAL);

    if (valid && PtFlag(DIRECT_FLAG_ENABLE_SUN))
    {
        PtSunResult sun = PtEvalSun(gSceneNear, gSceneFar, surface, pixel, gDi);
        diffuse += sun.diffuse;
        specular += sun.specular;
        sunVisibility = sun.visibility;
        if (telemetry)
        {
            PtTelemetryAdd(PT_DIRECT_TM_SUN_PIXELS, 1u);
            PtTelemetryAdd(PT_DIRECT_TM_SUN_RAYS_NEAR, sun.raysNear);
            PtTelemetryAdd(PT_DIRECT_TM_SUN_RAYS_FAR, sun.raysFar);
            PtTelemetryAdd(PT_DIRECT_TM_SUN_NEAR_HITS, sun.nearHits);
            PtTelemetryAdd(PT_DIRECT_TM_SUN_FAR_HITS, sun.farHits);
            PtTelemetryAdd(PT_DIRECT_TM_SUN_LIT, sun.lit);
        }
    }

    if (!all(isfinite(diffuse)) || !all(isfinite(specular)) || !isfinite(sunVisibility))
    {
        diffuse = 0.0f;
        specular = 0.0f;
        sunVisibility = 0.0f;
        if (telemetry)
            PtTelemetryAdd(PT_DIRECT_TM_NAN_REJECTED, 1u);
    }

    gDirectDiffuse[pixel] = float4(min(max(diffuse, 0.0f), 65504.0f), (valid ? PT_DIRECT_ALPHA_VALID : 0.0f) + charLightsAlpha);
    gDirectSpecular[pixel] = float4(min(max(specular, 0.0f), 65504.0f), sunVisibility);
}
