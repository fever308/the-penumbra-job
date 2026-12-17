// Unified Primary Direct Lighting PT -- pass 1 of 3: G-buffer capture + ReSTIR DI initial sampling.
//
//   PtDirectInitCS, numthreads(8, 8, 1), Dispatch(240, 136, 1) for 1920x1088.
//
// Per pixel:
//   1. read the host G-buffer (depth, normal/roughness, albedo/matId, optional F0), pack it into the
//      16-byte surface record of this frame (u1) -- the two later passes and next frame's temporal pass
//      read the record instead of the G-buffer, so the pipeline needs no previous-frame G-buffer;
//   2. draw localInitialSamples uniform, stratified candidates from the 248 light slots with
//      clean-room ReSTIR DI initial sampling, each as a finite-area sample (sphere cone / capsule cylinder);
//   3. trace one shadow ray for the selected sample and store the reservoir in array 0.
#include "pt_direct_surface.hlsli"
#include "penumbra_restir_di.hlsli"

[numthreads(8, 8, 1)]
void PtDirectInitCS(uint3 dispatchId : SV_DispatchThreadID)
{
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= PT_DIRECT_WIDTH || pixel.y >= PT_DIRECT_HEIGHT)
        return;

    PtDirectPackedSurface packed = PtLoadGBuffer(pixel);
    gSurfaces[PtSurfaceSlot(pixel, gDi.surfaceCurIndex & 1u)] = packed;
    PtDirectSurface surface = PtUnpackSurface(packed, pixel, false);

    bool telemetry = PtFlag(DIRECT_FLAG_TELEMETRY);
    if (telemetry && pixel.x == 0u && pixel.y == 0u)
    {
        gTelemetry.Store(PT_DIRECT_TM_MAGIC * 4u, PT_DIRECT_TM_MAGIC_VALUE);
        gTelemetry.Store(PT_DIRECT_TM_FRAME * 4u, gDi.frameIndex);

        // Light-table census, once per frame: records the passes may sample, and CHAR_ONLY records they never
        // sample (TL_PS keeps them, or the toggle is off). Lets the host see whether a scene has any.
        uint eligible = 0u;
        uint charOnly = 0u;
        uint records = min(gDi.lightCount, PT_DIRECT_PL_RECORDS);
        for (uint i = 0u; i < records; i++)
        {
            PtLight l = PtLoadLight(gPlRecords, gPlPalette, i);
            if (!l.valid)
                continue;
            if (PtLightIsCharOnly(l))
                charOnly++;
            else
                eligible++;
        }
        PtTelemetryAdd(PT_DIRECT_TM_LOCAL_CANDIDATES, eligible);
        PtTelemetryAdd(PT_DIRECT_TM_CHAR_ONLY_SKIPPED, charOnly);
    }

    PtDiReservoir reservoir = PtDiEmptyReservoir();
    bool valid = PtSurfIsValid(surface);

    if (valid && PtFlag(DIRECT_FLAG_ENABLE_LOCAL) && gDi.lightCount > 0u)
    {
        PtDiRng rng = PtDiInitRng(pixel, gDi.frameIndex, PT_DI_SEED_INITIAL_SAMPLES);
        PtDiRng tileRng = PtDiInitRng(pixel / PT_DI_TILE_SIZE_IN_PIXELS, gDi.frameIndex, PT_DI_SEED_INITIAL_SAMPLES);

        PtDiInitialSamplingParams sampleParams;
        sampleParams.numLocalLightSamples = clamp(gDi.localInitialSamples, 1u, 32u);
        sampleParams.numInfiniteLightSamples = 0u;
        sampleParams.numEnvironmentSamples = 0u;
        sampleParams.numBrdfSamples = 0u;
        sampleParams.brdfCutoff = 0.0f;
        sampleParams.brdfRayMinT = 0.001f;
        sampleParams.localLightSamplingMode = PT_DI_LOCAL_SAMPLING_UNIFORM;
        sampleParams.enableInitialVisibility = 0u;      // traced below, so it can be counted
        sampleParams.environmentMapImportanceSampling = 0u;
        sampleParams.pad1 = 0u;
        sampleParams.pad2 = 0u;
        sampleParams.pad3 = 0u;

        PtDiLightBufferParams lightParams;
        lightParams.localLightBufferRegion.firstLightIndex = 0u;
        lightParams.localLightBufferRegion.numLights = min(gDi.lightCount, PT_DIRECT_PL_RECORDS);
        lightParams.localLightBufferRegion.pad1 = 0u;
        lightParams.localLightBufferRegion.pad2 = 0u;
        lightParams.infiniteLightBufferRegion.firstLightIndex = 0u;
        lightParams.infiniteLightBufferRegion.numLights = 0u;
        lightParams.infiniteLightBufferRegion.pad1 = 0u;
        lightParams.infiniteLightBufferRegion.pad2 = 0u;
        lightParams.environmentLightParams.lightPresent = 0u;
        lightParams.environmentLightParams.lightIndex = 0u;
        lightParams.environmentLightParams.pad1 = 0u;
        lightParams.environmentLightParams.pad2 = 0u;

        PtSurfLightSample lightSample;
        reservoir = PtDiSampleInitialLights(rng, tileRng, surface, sampleParams, lightParams, lightSample);

        if (PtDiIsValidReservoir(reservoir))
        {
            bool visible = PtSurfIsVisible(surface, lightSample);
            if (!visible)
                PtDiStoreVisibility(reservoir, 0.0f, true);
            if (telemetry)
            {
                PtTelemetryAdd(PT_DIRECT_TM_LOCAL_INIT_VALID, 1u);
                PtTelemetryAdd(PT_DIRECT_TM_LOCAL_INIT_OCCLUDED, visible ? 0u : 1u);
            }
        }
    }

    PtDiStoreReservoir(reservoir, PtReservoirParams(), pixel, PT_DIRECT_RESERVOIR_INIT);

    if (telemetry && valid)
        PtTelemetryAdd(PT_DIRECT_TM_VALID_PIXELS, 1u);
}
