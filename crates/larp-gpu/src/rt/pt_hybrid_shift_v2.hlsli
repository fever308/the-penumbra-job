// ============================================================================
// HybridShift v2 G-Shader Producer & Readback Bridge Header
// ============================================================================
// Rebased cleanly onto canonical `larp-pt-contract::layout::sharc_v2_hybridshift()`:
//   - u247 tail   : [HS_BASE_U247 = 0x17049800u .. HS_U247_END = 0x1B44E600u)
//   - arm bit     : hmArgs.y & HS_ARM_BIT (bit 11 = 0x00000800u, collision-free!)
//   - descriptors : 0 added (Opaque G 60/64 DW, SSS G 64/64 DW), WaveSize=32, alloca=0
//
// Uses clean-room GPL-3.0-or-later penumbra_restir_pt.hlsli (zero proprietary headers).
//
// Host/G prerequisites (already present in 2dc364df / 940c2635):
//   hmCache (u247, space1), hmEpoch, hmArgs, HM_READY, cbCam_d, cbMain_d,
//   pjLights, PE_INV_PI, PD_INV_PI, PT_INPUT_TMAX, PdFinite, PdFinite3,
//   PdPositive3, PdUnit, PdSun, PdReadSun, pjMix, pjRandomPair, pjCos,
//   PeContext, NrHit, PiSolar.
// ============================================================================

#ifndef PT_HYBRID_SHIFT_V2_BRIDGE_HLSLI
#define PT_HYBRID_SHIFT_V2_BRIDGE_HLSLI

#include "hybrid_shift_v2_layout.hlsli"

static const uint  HS_V2_SUN_ID = HS_SUN_LIGHT_ID;      // 0x01000001u

struct HsV2LocalSample
{
    uint   id;
    uint   kind;
    uint   activeCount;
    uint   samples;
    float  weight;
    float  total;
    float3 wi;
    float3 rgb;
    float2 uv;
};

struct PtSurf          { float3 p, n, v; };
struct PtPathRayHit    { float t; };
struct PtPathLightEval { float omegaPdf; };

PtSurf PtSurfEmpty() { return (PtSurf)0; }
float3 PtSurfPos(PtSurf s) { return s.p; }
float3 PtSurfNormal(PtSurf s) { return s.n; }
float3 PtSurfView(PtSurf s) { return s.v; }
void   PtSurfSetPos(inout PtSurf s, float3 p) { s.p = p; }
void   PtSurfSetNormal(inout PtSurf s, float3 n) { s.n = n; }
float  PtPathRayHitT(PtPathRayHit h) { return h.t; }
float  PtPathLightEvalPdf(PtPathLightEval l) { return l.omegaPdf; }

#define PT_PATH_ENABLE_INIT_CTX
#include "penumbra_restir_pt.hlsli"

struct PtPathTraceState
{
    uint   kind, seed, issue;
    uint   gateCode;
    bool   escape;
    bool   hasSun, hasLocal, localExactPmf, localRisFailClosed;
    float3 origin, dir;
    float  hitT;
    PtSurf          y;
    PiSolar         solar;
    HsV2LocalSample local;
    float3 sunRef, localRef;
    float  forwardPdf;
    float  sunScatterPdf, sunLightPdf;
    float  localScatterPdf, localPmf;
    uint   sunEncodedUV, localEncodedUV;
    uint   expectedSunRC, expectedLocalRC;
    uint   selectedBranch; // 1=sun, 2=local, 3=sky
};

void PtPathStateSetKind(inout PtPathTraceState d, uint kind) { d.kind = kind; }

bool HsV2Close(float3 a, float3 b, float absolute, float fraction)
{
    return PdFinite3(a) && PdFinite3(b) && all(abs(a - b) <= absolute + fraction * abs(b));
}

bool HsV2Positive(float a) { return a > 0.0f && PdFinite(a); }

bool HsV2ScalarClose(float a, float b)
{
    return HsV2Positive(a) && HsV2Positive(b) && abs(a - b) <= 2.0e-5f * abs(b);
}

void PtPathTrace(inout PtPathTracerCtx<PtPathInitContext> ctx,
                 inout PtPathRngPair rng,
                 inout PtPathTraceState d)
{
    d.issue = 2u;
    if (d.kind != PT_PATH_TRACE_INITIAL || ctx.GetBounceDepth() != 2u
        || rng.replay.seed != d.seed || rng.replay.index != 4u) return;

    ctx.BeginPathState();
    PtSurf x = ctx.GetSurface();
    float3 wi = pjCos(x.n, pjRandomPair(rng.replay));
    d.issue = 3u;
    if (!HsV2Close(wi, d.dir, 1.0e-6f, 0.0f)) return;

    d.issue = 4u;
    float pdf = saturate(dot(x.n, wi)) * PE_INV_PI;
    if (!HsV2Positive(pdf) || !HsV2Positive(ctx.GetFootprintThreshold()) || !HsV2Positive(ctx.GetPdfThreshold())) return;

    d.forwardPdf = pdf;
    PtPathBrdfSample scatter = (PtPathBrdfSample)0;
    scatter.outPdf       = pdf;
    scatter.outDir       = wi;
    scatter.brdfTimesNoL = pdf.xxx;
    scatter.flags.SetContinuous();
    scatter.flags.SetDiffuse();
    scatter.flags.SetReflection();
    ctx.SetBrdfSample(scatter);
    if (!ctx.IsBrdfOverPdfValid()) return;
    ctx.MulThroughput(ctx.GetBrdfOverPdf());

    RayDesc lineSeg = { d.origin, 0.0f, wi, d.escape ? HS_DISTANT_LIGHT_DIST : PT_INPUT_TMAX };
    ctx.SetRay(lineSeg);
    if (!ctx.CheckReconnectBeforeTrace()) return;

    d.issue = 5u;
    if (d.escape)
    {
        if (!ctx.IsLastVertexRough()) return;
        if (!any(d.sunRef > 0.0f)) { d.issue = 6u; return; }
        d.issue = 9u;
        if (ctx.RecordEnvSample(d.sunRef, x, rng.initial))
        {
            d.selectedBranch = 3u;
        }
        ctx.RecordMiss(rng.initial);
        if (d.selectedBranch != 3u) return;
    }
    else
    {
        PtPathRayHit payload;
        payload.t = d.hitT;
        ctx.SetHit(payload);
        ctx.RecordHit(d.y);
        if (!HsV2Close(ctx.GetSurface().p, d.origin + wi * d.hitT, 1.0e-5f, 1.0e-6f)
            || !HsV2Close(ctx.GetSurface().n, normalize(d.y.n), 1.0e-5f, 0.0f)) return;
        if (!d.hasSun && !d.hasLocal) { d.issue = 6u; return; }
        if (!ctx.ShouldSampleNee()) { d.issue = 7u; return; }

        float t2 = d.hitT * d.hitT;
        float f = t2 / (abs(dot(normalize(d.y.n), wi)) * pdf);
        if (!HsV2Positive(f)) { d.issue = 8u; return; }

        bool streamedAny = false;
        if (d.hasSun)
        {
            if (!HsV2Positive(d.solar.cap) || !PdUnit(d.solar.dir)) { d.issue = 7u; return; }
            float sPdf = saturate(dot(d.y.n, d.solar.dir)) * PE_INV_PI;
            float lPdf = 1.0f / (6.283185307179586f * d.solar.cap);
            if (!HsV2Positive(sPdf) || !HsV2Positive(lPdf) || !all(isfinite(d.solar.uv))) { d.issue = 7u; return; }
            float rSun = t2 / (abs(dot(x.n, wi)) * sPdf);
            if (!HsV2Positive(rSun)) { d.issue = 8u; return; }
            d.sunScatterPdf = sPdf;
            d.sunLightPdf   = lPdf;
            d.expectedSunRC = (pdf <= ctx.GetPdfThreshold() && f > ctx.GetFootprintThreshold()
                               && rSun > ctx.GetFootprintThreshold()) ? 2u : 3u;
            PtPathLightRef ls = PtPathLightInvalid();
            PtPathLightSetIndex(ls, HS_V2_SUN_ID);
            PtPathLightSetUv(ls, d.solar.uv);
            d.sunEncodedUV = ls.uvWord;
            PtPathLightEval sunSample;
            sunSample.omegaPdf = lPdf;
            if (ctx.RecordNeeSample(ls, d.sunRef, lPdf, sPdf, sunSample, rng.initial))
            {
                d.selectedBranch = 1u;
            }
            streamedAny = true;
        }
        if (d.hasLocal)
        {
            if (d.local.id >= HS_PL_MAX_LIGHTS || d.local.activeCount == 0u || d.local.samples == 0u
                || d.local.samples > d.local.activeCount || !PdUnit(d.local.wi)
                || !HsV2Positive(d.local.weight) || !HsV2Positive(d.local.total) || !all(isfinite(d.local.uv)))
            {
                d.issue = 7u; return;
            }
            float sPdf = saturate(dot(d.y.n, d.local.wi)) * PE_INV_PI;
            float rLoc = t2 / (abs(dot(x.n, wi)) * sPdf);
            if (!HsV2Positive(sPdf) || !HsV2Positive(rLoc)) { d.issue = 8u; return; }
            d.localScatterPdf = sPdf;
            d.expectedLocalRC = (pdf <= ctx.GetPdfThreshold() && f > ctx.GetFootprintThreshold()
                                 && rLoc > ctx.GetFootprintThreshold()) ? 2u : 3u;
            d.localExactPmf = (d.local.samples == d.local.activeCount);
            if (d.expectedLocalRC == 3u && !d.localExactPmf)
            {
                d.localRisFailClosed = true;
                d.issue = 7u;
                return;
            }
            float pmf = d.localExactPmf ? (d.local.weight / d.local.total) : 1.0f;
            if (!HsV2Positive(pmf)) { d.issue = 7u; return; }
            d.localPmf = pmf;
            PtPathLightRef ll = PtPathLightInvalid();
            PtPathLightSetIndex(ll, d.local.id);
            PtPathLightSetUv(ll, d.local.uv);
            d.localEncodedUV = ll.uvWord;
            PtPathLightEval locSample;
            locSample.omegaPdf = pmf;
            if (ctx.RecordNeeSample(ll, d.localRef, pmf, sPdf, locSample, rng.initial))
            {
                d.selectedBranch = 2u;
            }
            streamedAny = true;
        }
        if (!streamedAny || d.selectedBranch == 0u) { d.issue = 9u; return; }
    }
    d.issue = 0u;
}

#define PT_PATH_ENABLE_INIT_SAMPLE
#include "penumbra_restir_pt.hlsli"

// ============================================================================
// HybridShift v2 Disjoint u247 Tail Producer ([0x17049800 .. 0x1B44E600))
// ============================================================================
bool HsV2GCanWrite(PeContext pe)
{
    if ((hmArgs.y & HS_ARM_BIT) == 0u || !pe.nfFresh || pe.nsrPass != 0u
        || hmEpoch == 0u || hmEpoch >= HM_READY
        || hmArgs.z != 2097152u || hmArgs.w != 1u) return false;
    uint2 tile = pe.pixel >> 1u;
    return tile.x < HS_TILE_W && tile.y < HS_TILE_H;
}

bool HsV2GIsTileRep(PeContext pe)
{
    uint mode = cbMain_d[31].z;
    return ((pe.pixel.x & 1u) == (hmEpoch & 1u))
        && (mode != 0u || ((pe.pixel.y & 1u) == ((hmEpoch >> 1u) & 1u)));
}

void HsV2GStampCameraRing(PeContext ctx, float3 hitRel)
{
    if (!WaveIsFirstLane()) return;
    float3 camNeg = asfloat(cbCam_d[12].xyz);
    if (!PdFinite3(camNeg)) return;

    // 1. Latch session-fixed anchorCamNeg once in slot 0 footer (+0x90..+0x9F).
    uint anchorOff = HS_BASE_U247 + HS_OFF_CAM_RING + 0x90u;
    uint prevMagic = 0u;
    hmCache.InterlockedCompareExchange(anchorOff + 12u, 0u, HS_MAGIC_CAM, prevMagic);
    if (prevMagic == 0u)
    {
        hmCache.Store3(anchorOff, asuint(camNeg));
    }

    // 2. Claim current epoch's camera ring slot (epoch & 3) atomically.
    uint slotOff = HsCamRingSlotOffset(HS_BASE_U247, hmEpoch);
    uint lastEpoch = 0u;
    hmCache.InterlockedExchange(slotOff + 4u, hmEpoch, lastEpoch);
    if (lastEpoch == hmEpoch) return;

    uint2 dim = uint2(ctx.screenParams.xy);
    uint mode = cbMain_d[31].z;
    uint activePl = min(pjLights.x, HS_PL_MAX_LIGHTS);

    PdSun sun;
    bool sunOk = PdReadSun(hitRel, 0.0f, sun);
    float3 sunDir = float3(0.0f, 0.0f, 1.0f);
    float  sunCap = 0.0f;
    float3 sunColorOverPi = float3(0.0f, 0.0f, 0.0f);
    float  sunCosMax = 1.0f;
    if (sunOk && sun.tanRadius > 0.0f)
    {
        float r2 = sun.tanRadius * sun.tanRadius;
        sunCosMax = rsqrt(1.0f + r2);
        sunCap = r2 / ((1.0f + r2) * (1.0f + sunCosMax));
        sunDir = sun.toward;
        sunColorOverPi = sun.irradiance * PD_INV_PI;
    }

    hmCache.Store(slotOff + 0x00u, HS_MAGIC_CAM);
    hmCache.Store2(slotOff + 0x08u, uint2(ctx.frame, dim.x | (dim.y << 16u)));
    hmCache.Store4(slotOff + 0x10u, uint4(mode, activePl, (sunOk && sunCap > 0.0f) ? 1u : 0u, 0u));
    hmCache.Store4(slotOff + 0x20u, asuint(float4(camNeg, ctx.cam8.x)));
    hmCache.Store4(slotOff + 0x30u, asuint(float4(ctx.cam8.yzw, ctx.cam24.x)));
    hmCache.Store4(slotOff + 0x40u, asuint(float4(ctx.cam24.yzw, ctx.cam40.x)));
    hmCache.Store4(slotOff + 0x50u, asuint(float4(ctx.cam40.yz, ctx.exposureX, ctx.exposureZ)));
    hmCache.Store4(slotOff + 0x60u, asuint(ctx.cam68));
    hmCache.Store4(slotOff + 0x70u, asuint(float4(sunDir, sunCap)));
    hmCache.Store4(slotOff + 0x80u, asuint(float4(sunColorOverPi, sunCosMax)));
}

void HsV2GClearTile(PeContext ctx)
{
#ifdef PT_INPUT_SSS
    const uint lane = 1u;
#else
    const uint lane = 0u;
#endif
    uint2 tilePos = ctx.pixel >> 1u;
    uint slot = hmEpoch & 1u;
    uint meta = HsPackTileMeta(hmEpoch, ctx.pixel & 1u, lane, false, false, false, 0u);
    hmCache.Store(HsTileMetaByteOffset(HS_BASE_U247, tilePos, slot), meta);
    uint ignored;
    hmCache.InterlockedAdd(HS_BASE_U247 + HS_OFF_STATS + HS_STAT_G_INELIGIBLE_CLEARED, 1u, ignored);
}

void HsV2GStoreReservoir(PeContext ctx, PtPathReservoir r, bool isSky, bool isLocal, float3 wi, float hitT)
{
#ifdef PT_INPUT_SSS
    const uint lane = 1u;
#else
    const uint lane = 0u;
#endif
    float3 camNeg = asfloat(cbCam_d[12].xyz);
    uint anchorOff = HS_BASE_U247 + HS_OFF_CAM_RING + 0x90u;
    float4 anchorW = asfloat(hmCache.Load4(anchorOff));
    float3 anchorCamNeg = (asuint(anchorW.w) == HS_MAGIC_CAM && PdFinite3(anchorW.xyz)) ? anchorW.xyz : camNeg;

    // Translate into session-anchored world space (0.0 ULP drift on stationary camera).
    r.rcPos -= (camNeg - anchorCamNeg);

    // Align cached rcJacobian with quantized octahedral rcNormal for rcLen==2
    // surface paths so identity shift yields |J - 1| <= 1e-5.
    if (!isSky && r.rcLen == 2u && HsV2Positive(hitT))
    {
        float3 qNorm = normalize(PtPathDecodeOct32(PtPathEncodeOct32(r.rcNormal)));
        float cosQ = saturate(dot(qNorm, -wi));
        if (cosQ > 1e-6f)
        {
            r.rcJacobian = (hitT * hitT) / cosQ;
        }
    }

    PtPathReservoirPacked packed = PtResPack(r);
    uint2 tilePos = ctx.pixel >> 1u;
    uint slot = hmEpoch & 1u;
    uint resOff = HsReservoirByteOffset(HS_BASE_U247, tilePos, slot);
    hmCache.Store4(resOff + 0u,  packed.q0);
    hmCache.Store4(resOff + 16u, packed.q1);
    hmCache.Store4(resOff + 32u, packed.q2);
    hmCache.Store4(resOff + 48u, packed.q3);

    uint meta = HsPackTileMeta(hmEpoch, ctx.pixel & 1u, lane, isSky, isLocal, true, 0u);
    hmCache.Store(HsTileMetaByteOffset(HS_BASE_U247, tilePos, slot), meta);

    uint statBase = HS_BASE_U247 + HS_OFF_STATS;
    uint ignored;
    hmCache.InterlockedAdd(statBase + (lane == 0u ? HS_STAT_G_STORED_OPAQUE : HS_STAT_G_STORED_SSS), 1u, ignored);
    uint kindStat = isSky ? HS_STAT_G_STORED_SKY
                          : ((r.rcLen == 3u) ? HS_STAT_G_STORED_LIGHT : HS_STAT_G_STORED_SURFACE);
    hmCache.InterlockedAdd(statBase + kindStat, 1u, ignored);
}

// Optional display-promotion readback: reads temporally shifted diffuse radiance for a tile
// from the current parity slot without adding any descriptors to G or H.
bool HsV2ReadTemporalEstimate(uint2 tilePos, uint epoch, out float3 outRadiance, out float outM)
{
    outRadiance = float3(0.0f, 0.0f, 0.0f);
    outM = 0.0f;
    if ((hmArgs.y & HS_ARM_BIT) == 0u || epoch == 0u || tilePos.x >= HS_TILE_W || tilePos.y >= HS_TILE_H) return false;

    uint slot = epoch & 1u;
    uint meta = hmCache.Load(HsTileMetaByteOffset(HS_BASE_U247, tilePos, slot));
    if ((meta & HS_META_EPOCH_MASK) != (epoch & HS_META_EPOCH_MASK)) return false;
    if ((meta & HS_META_BIT_VALID) == 0u) return false;

    uint resOff = HsReservoirByteOffset(HS_BASE_U247, tilePos, slot);
    PtPathReservoirPacked packed;
    packed.q0 = hmCache.Load4(resOff + 0u);
    packed.q1 = hmCache.Load4(resOff + 16u);
    packed.q2 = hmCache.Load4(resOff + 32u);
    packed.q3 = hmCache.Load4(resOff + 48u);
    PtPathReservoir r = PtResUnpack(packed);
    if (!PtResIsValid(r) || !PdFinite3(r.targetFn) || !PdFinite(r.w) || r.w < 0.0f) return false;

    float3 est = r.targetFn * r.w;
    if (!PdFinite3(est) || any(est < 0.0f)) return false;
    outRadiance = est;
    outM = r.confM;
    return true;
}

uint HsV2CheckInitial(PtPathTraceState d, PtSurf x, PtPathReservoir r)
{
    if (d.issue != 0u) return d.issue;
    bool isSky = d.escape;
    bool isLocal = (!isSky && d.selectedBranch == 2u);
    uint expRC = isSky ? 2u : (isLocal ? d.expectedLocalRC : d.expectedSunRC);
    if (r.pathLen != (isSky ? 2u : 3u) || r.rcLen != expRC
        || r.replaySeed != d.seed || r.replayIndex != 0u || r.confM != 1.0f || r.age != 0u) return 10u;

    PtPathReservoir unpacked = PtResUnpack(PtResPack(r));
    if (unpacked.pathLen != r.pathLen || unpacked.rcLen != r.rcLen
        || unpacked.replaySeed != r.replaySeed || unpacked.replayIndex != 0u || unpacked.confM != r.confM
        || !HsV2Close(unpacked.rcNormal, normalize(r.rcNormal), 7.0e-5f, 0.0f)) return 11u;

    bool toLight = (expRC == 3u);
    float3 expectedPos = isSky ? (x.p + HS_DISTANT_LIGHT_DIST * d.dir) : (toLight ? x.p : d.y.p);
    float3 expectedNormal = isSky ? (-d.dir) : (toLight ? x.n : normalize(d.y.n));
    if (!HsV2Close(unpacked.rcPos, expectedPos, isSky ? 0.02f : 1.0e-5f, 1.0e-6f)
        || !HsV2Close(unpacked.rcNormal, normalize(expectedNormal), 7.0e-5f, 0.0f)) return 12u;

    float expectedJ = isSky ? (HS_DISTANT_LIGHT_DIST * HS_DISTANT_LIGHT_DIST)
        : (toLight ? (isLocal ? d.localPmf : d.sunLightPdf)
                   : (d.hitT * d.hitT / saturate(dot(normalize(d.y.n), -d.dir))));
    float expectedScatterPdf = isLocal ? d.localScatterPdf : d.sunScatterPdf;
    if (!HsV2ScalarClose(unpacked.rcJacobian, expectedJ)
        || (!isSky && !toLight && !HsV2ScalarClose(unpacked.rcScatterPdf, expectedScatterPdf))) return 13u;

    float3 selectedRef = isSky ? d.sunRef : (isLocal ? d.localRef : d.sunRef);
    if (toLight)
    {
        PtPathLightRef l = PtResGetLightRef(unpacked);
        uint expId = isLocal ? d.local.id : HS_V2_SUN_ID;
        uint expUV = isLocal ? d.localEncodedUV : d.sunEncodedUV;
        if (!PtResHasNeeLight(unpacked) || !PtPathLightIsValid(l)
            || PtPathLightGetIndex(l) != expId || l.uvWord != expUV
            || (isLocal && expId >= HS_PL_MAX_LIGHTS)) return 14u;
    }
    else if (!HsV2Close(unpacked.suffixRad, selectedRef, 0.0f, 5.0e-6f))
    {
        return 14u;
    }

    float selectedPdf = toLight ? (isLocal ? d.localPmf : d.sunLightPdf) : d.forwardPdf;
    float3 totalRef = isSky ? d.sunRef : ((d.hasSun ? d.sunRef : 0.0f) + (d.hasLocal ? d.localRef : 0.0f));
    float expLum = PtResLuma(totalRef);
    float3 expectedTarget = selectedRef * selectedPdf;
    float expectedTargetLum = PtResLuma(expectedTarget);
    if (!HsV2Positive(expectedTargetLum) || !HsV2ScalarClose(unpacked.w, expLum / expectedTargetLum)
        || !HsV2Close(unpacked.targetFn, expectedTarget, 0.0f, 2.0e-5f)) return 15u;

    float3 estimate = unpacked.targetFn * unpacked.w;
    float estLum = PtResLuma(estimate);
    if (!HsV2ScalarClose(estLum, expLum)) return 16u;
    if ((isSky || !(d.hasSun && d.hasLocal)) && !HsV2Close(estimate, totalRef, 0.0f, 2.0e-5f)) return 16u;
    return toLight ? 18u : 17u;
}

void HsV2GObserveAndStore(PeContext ctx, bool doStore,
                          float3 x, float3 n, float3 wi, uint seed, NrHit ticket, float3 pointY, float3 ny,
                          float3 sunRef, PiSolar solar, float3 localRef, HsV2LocalSample local, bool escape)
{
    if (!doStore) return;
    PtSurf primary = { x, n, -normalize(x) };
    if (!PdUnit(n) || !PdUnit(wi) || !PdUnit(primary.v) || !PdPositive3(sunRef) || !PdPositive3(localRef)
        || (!escape && (!PdUnit(ny) || !HsV2Positive(ticket.uvtd.z) || ticket.uvtd.z >= PT_INPUT_TMAX
            || !HsV2Close(wi, ticket.wi, 1.0e-7f, 0.0f)
            || !HsV2Close(ticket.origin + ticket.uvtd.z * wi, pointY, 1.0e-5f, 1.0e-6f)
            || !(dot(ny, -wi) > 0.0f))))
    {
        HsV2GClearTile(ctx);
        return;
    }

    PtPathTraceState d = (PtPathTraceState)0;
    d.seed     = seed;
    d.escape   = escape;
    d.hasSun   = any(sunRef > 0.0f);
    d.hasLocal = any(localRef > 0.0f);
    d.origin   = escape ? x : ticket.origin;
    d.dir      = wi;
    d.hitT     = ticket.uvtd.z;
    d.y.p      = pointY;
    d.y.n      = ny;
    d.y.v      = -wi;
    d.solar    = solar;
    d.local    = local;
    d.sunRef   = sunRef;
    d.localRef = localRef;

    PtPathRngPair rng = (PtPathRngPair)0;
    rng.initial = PtPathRngFromSeed(pjMix(seed ^ 0x90bfa9cbu), 0u);
    rng.replay  = PtPathRngFromSeed(seed, 0u);

    PtPathReconnParams rc = (PtPathReconnParams)0;
    rc.mode                 = PT_PATH_RECONN_FOOTPRINT;
    rc.minFootprint         = 0.02f;
    rc.minFootprintSigma    = 0.2f;
    rc.minPdfRoughness      = 0.1f;
    rc.minPdfRoughnessSigma = 0.01f;

    PtPathInitParams a = (PtPathInitParams)0;
    a.numInitialSamples = 1u;
    a.maxBounceDepth    = 3u;
    a.maxRcLen          = 5u;

    PtPathInitRuntime cur = PtPathEmptyInitRuntime();
    PtPathReservoir r = PtPathGenerateInitial(a, cur, rc, rng, primary, d);
    uint slot = HsV2CheckInitial(d, primary, r);

    if (slot == 17u || slot == 18u)
    {
        bool isLocal = (!escape && d.selectedBranch == 2u);
        HsV2GStoreReservoir(ctx, r, escape, isLocal, wi, d.hitT);
    }
    else
    {
        HsV2GClearTile(ctx);
    }
}

#endif // PT_HYBRID_SHIFT_V2_BRIDGE_HLSLI
