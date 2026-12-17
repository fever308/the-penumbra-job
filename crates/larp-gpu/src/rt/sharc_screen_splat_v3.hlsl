// SHaRC v3 Screen-Space HDR + Emissive Direct-Accumulation compute shader (Stage 1).
// Runs right after e6d8226a (CS_CacheScreenSpaceRadiance) & SharcUpdateCS, BEFORE SharcResolveCS.
//
// v3 changes over sharc_screen_splat.hlsl (root signature, CB size, dispatch and all v2 flag bits unchanged):
//   - SharcSplatCB.cbFlags bit 5 (SHARC_SPLAT_HYBRID_EMISSIVE, implies bit 4): deferred matId {4,23,24} +
//     gbExt > 0 is ALWAYS accepted; a non-mat4 pixel is additionally tagged emissive when it passes the strict
//     forward gate SharcV3ForwardEmissiveGate (exposure < 64, chroma, excess over albedo * E_MAX), or when its
//     voxel is already emissive and it still passes the exposure-free HOLD form of the same gate.
//   - In hybrid mode the deferred gbExt gate is evaluated at the fixed reference exposure, so the set of
//     tagged deferred pixels does not depend on live auto-exposure, and it has enter 0.05 / hold 0.035
//     hysteresis against the voxel state so texture / fixed-point quantization cannot make it flicker.
//   - Keys: SharcV3SelectInsertKey (6-face normal key for ordinary cells, position-only key for cells owned
//     by an emissive voxel). With SHARC_KEY_NORMALS == 0 this is the exact v2 key.
//   - New cumulative counter SHARC_STAT_FORWARD_EM_SPLATS (0xDC).
//   - Optional sun bound (header 0xF0 from G, or cbFwdSunEOverPi): raises the diffuse ceiling so sunlit surfaces
//     can never pass the forward gate, whatever the exposure. cbFlags bit 6 keeps the forward gate OFF until a
//     sun bound is available (recommended: 0x70 = bit4 | bit5 | bit6).
// With bit 5 clear the classification is the v2 one, bit for bit (bit 4 = TRUE_EMISSIVE, else brightness+glint).
//
// Root signature (3 parameters = 5 root DWORDs; Texture2D SRVs MUST be in a descriptor table in D3D12!):
//   Param 0: Root CBV  b0, space0        (SharcSplatCB, 96 bytes / 24 DWORDs, 256-byte aligned GPU VA)
//   Param 1: SRV Descriptor Table t0..t5, space0 (6 contiguous Texture2D descriptors):
//              t0: Texture2D<float4> hdrColorTex  (3db419a6, R16G16B16A16_FLOAT, 1920x1088, display-exposed)
//              t1: Texture2D<float>  depthTex     (97612ada, R24_UNORM_X8_TYPELESS, 1920x1088)
//              t2: Texture2D<float4> diffNormTex  (60016d51, R8G8B8A8_UNORM, 1920x1088, oct24 + roughLin)
//              t3: Texture2D<float4> expTex       (652428f9, R32G32B32A32_FLOAT, 1x1)
//              t4: Texture2D<float4> gb0Tex       (e9e9744b, R8G8B8A8_UNORM_SRGB, 1920x1088, linear albedo + matId)
//              t5: Texture2D<float4> gbExtTex     (11b4784c, R8G8B8A8_UNORM, 1920x1088, RGB9E5 pure self-emission)
//   Param 2: Root UAV  u0, space0        (RWByteAddressBuffer pointing to u247 GPU VA)
//
// Dispatch dimensions (covering 1920x1088 as 960x544 2x2 tiles):
//   SharcScreenSplatCS : Dispatch(120, 68, 1)  [numthreads(8, 8, 1)]

#include "sharc_v3.hlsli"

cbuffer SharcSplatCB : register(b0, space0)
{
    uint  cbStatsOffset;        // +0x00: 0x14040600 (512 B header)
    uint  cbKeysOffset;         // +0x04: 0x15040800 (8 MiB hash keys)
    uint  cbAccumOffset;        // +0x08: 0x15840800 (16 MiB accumulators)
    uint  cbResolvedOffset;     // +0x0C: 0x16840800 (8 MiB resolved cache)

    uint  cbCapacity;           // +0x10: 1048576 (power of two)
    uint  cbFlags;              // +0x14: bit0=disable, bit1=emissiveOnly, bit2=useExpTex, bit3=noSpecGuard, bit4=trueEmissive, bit5=hybridEmissive,
                                //        bit6=fwdNeedsSunBound
    float cbBaseVoxelSize;      // +0x18: 0.125f
    float cbLevelScale;         // +0x1C: 0.25f

    float cbEmissiveThreshold;  // +0x20: 1.5f (display-exposed luma threshold, legacy brightness path)
    float cbMaxSplatDispLuma;   // +0x24: 32.0f (display-exposed luma cap -> sceneLin <= 32 * expCur.x)
    float cbMinRoughness;       // +0x28: 0.35f (non-emissive roughness guard)
    float cbGlintMaxRoughness;  // +0x2C: 0.20f (smooth specular-glint rejection threshold, legacy brightness path)

    float cbSmoothEmMinMaxC;    // +0x30: 6.0f (min peak channel for smooth neon tube, legacy brightness path)
    float cbSmoothEmMinSat;     // +0x34: 0.75f (min saturation for smooth neon tube, legacy brightness path)
    float cbFpScale;            // +0x38: 0.0f = auto from G's header fp_scale_used
    uint  cbEpoch;              // +0x3C: 0 = accept latest G-published header

    // v3 forward-gate thresholds (hybrid mode). 0 = compiled default, so a v2 host CB (all zero) is valid.
    float cbFwdMinExcess;       // +0x40: 1.0f  SHARC_V3_FWD_MIN_EXCESS
    float cbFwdDiffuseEMax;     // +0x44: 3.0f  SHARC_V3_FWD_DIFFUSE_E_MAX
    float cbFwdWhiteExcess;     // +0x48: 4.0f  SHARC_V3_FWD_WHITE_EXCESS
    float cbFwdMaxInvExposure;  // +0x4C: 64.0f SHARC_V3_FWD_MAX_INV_EXPOSURE (values above 64 are clamped to 64)
    float cbFwdSunEOverPi;      // +0x50: optional host value of the sun + sky irradiance / pi bound (scene-linear); 0 = use
                                //        header word SHARC_STAT_SUN_E_OVER_PI (0 there too = exposure lock only)
    uint3 cbPad1;               // +0x54..+0x5F: reserved (0)
};

Texture2D<float4> hdrColorTex : register(t0, space0);
Texture2D<float>  depthTex    : register(t1, space0);
Texture2D<float4> diffNormTex : register(t2, space0);
Texture2D<float4> expTex      : register(t3, space0);
Texture2D<float4> gb0Tex      : register(t4, space0);
Texture2D<float4> gbExtTex    : register(t5, space0);

RWByteAddressBuffer sharcBuf  : register(u0, space0);

float3 SplatReconstructRay(float2 ndc, float4 cam8, float4 cam24, float3 cam40)
{
    return float3(
        mad(cam8.z,  ndc.x, mad(cam8.w,  ndc.y, cam24.x)),
        mad(cam24.y, ndc.x, mad(cam24.z, ndc.y, cam24.w)),
        mad(cam40.x, ndc.x, mad(cam40.y, ndc.y, cam40.z)));
}

// G-buffer pass (TRUE_EMISSIVE / HYBRID): one pixel of the 2x2 tile.
//   matEm   : deferred emissive matId with gbExt self-emission above the gate (emd = display-exposed emission)
//   matHold : hybrid only - deferred emissive matId between the hold and enter gates; tagged only when the
//             voxel of its cell is already emissive (resolved in the per-pixel loop)
//   fwdCand : hybrid only - passes the roughness-independent superset of the forward gate (the per-pixel test
//             needs the real roughness and the voxel state); hdr/alb are kept for that test.
void SplatLoadGbufferPixel(uint2 pix, bool hybrid, bool fwdArmed, float2 expCur, float emGateScale, SharcV3FwdParams fwd,
                           out float3 emd, out bool matEm, out bool matHold,
                           out float3 hdr, out float3 alb, out bool fwdCand)
{
    emd = 0.0f;
    matEm = false;
    matHold = false;
    hdr = 0.0f;
    alb = 0.0f;
    fwdCand = false;

    float4 g0 = gb0Tex.Load(int3(pix, 0));
    uint matId = ((uint)floor(saturate(g0.w) * 255.0f + 0.5f)) & 31u;
    if (SharcV2IsEmissiveMatId(matId))
    {
        emd   = SharcV2DecodeGbExtRGB9E5(gbExtTex.Load(int3(pix, 0)));
        float emMetric = all(isfinite(emd)) ? (SharcV2EmissiveMetric(emd) * emGateScale) : 0.0f;
        matEm   = emMetric > SHARC_V3_TRUE_EM_MIN_REF;
        matHold = hybrid && !matEm && (emMetric > SHARC_V3_TRUE_EM_HOLD_REF);
    }
    if (hybrid && !matEm)
    {
        // hdr is kept even when non-finite: the per-pixel loop rejects it exactly like the v2 path does.
        hdr = hdrColorTex.Load(int3(pix, 0)).rgb;
        alb = g0.rgb;
        if (fwdArmed && all(isfinite(hdr)))
            fwdCand = SharcV3ForwardEmissiveCandidate(hdr, alb, expCur, fwd);
    }
}

[numthreads(8, 8, 1)]
void SharcScreenSplatCS(uint3 dt : SV_DispatchThreadID)
{
    // Unconditionally reference expTex (t3) so DXC retains t0..t3 descriptor table ABI and
    // records live 652428f9 diagnostic values in the 512 B header.
    float2 expTexVal = expTex.Load(int3(0, 0, 0)).xy;
    if (dt.x == 0u && dt.y == 0u)
    {
        sharcBuf.Store(cbStatsOffset + SHARC_STAT_EXP_TEX_X, asuint(expTexVal.x));
        sharcBuf.Store(cbStatsOffset + SHARC_STAT_EXP_TEX_Y, asuint(expTexVal.y));
    }

    if ((cbFlags & SHARC_SPLAT_DISABLE) != 0u)
        return;

    // Load G-published camera basis, screenParams, frameIndex, and exact expBuf expCur.xy.
    uint4  hdrCamNegFrame = sharcBuf.Load4(cbStatsOffset + SHARC_HDR_CAM_NEG_FRAME);
    float4 cam8           = asfloat(sharcBuf.Load4(cbStatsOffset + SHARC_HDR_CAM8));
    float4 cam24          = asfloat(sharcBuf.Load4(cbStatsOffset + SHARC_HDR_CAM24));
    uint4  hdrCam40Alt    = sharcBuf.Load4(cbStatsOffset + SHARC_HDR_CAM40_ALT);
    float4 cam68          = asfloat(sharcBuf.Load4(cbStatsOffset + SHARC_HDR_CAM68));
    float4 screenParams   = asfloat(sharcBuf.Load4(cbStatsOffset + SHARC_HDR_SCREEN_PARAMS));
    uint4  hdrExpEpoch    = sharcBuf.Load4(cbStatsOffset + SHARC_HDR_EXP_EPOCH_MODE);

    float3 camNeg         = asfloat(hdrCamNegFrame.xyz);
    uint   frameIndex     = hdrCamNegFrame.w;
    float3 cam40          = asfloat(hdrCam40Alt.xyz);
    float2 expCur         = asfloat(hdrExpEpoch.xy);
    uint   pubEpoch       = hdrExpEpoch.z;

    // Fail closed if G has not published a valid camera header yet (e.g. menu/loading frame).
    if (pubEpoch == 0u || (cbEpoch != 0u && pubEpoch != cbEpoch))
        return;
    if (!all(isfinite(camNeg)) || !all(isfinite(screenParams)) || any(screenParams.xy < 1.0f) || any(cam68.xy < 1.0f))
        return;

    if ((cbFlags & SHARC_SPLAT_USE_EXPTEX) != 0u || !(isfinite(expCur.x) && expCur.x > 0.0f))
    {
        expCur.x = (isfinite(expTexVal.x) && expTexVal.x > 0.0f) ? expTexVal.x : 1.0f;
        expCur.y = (isfinite(expTexVal.y) && expTexVal.y > 0.0f) ? expTexVal.y : (1.0f / expCur.x);
    }

    float hdrFp = asfloat(sharcBuf.Load(cbStatsOffset + SHARC_STAT_FP_SCALE_USED));
    float fpScale = (isfinite(cbFpScale) && cbFpScale > 0.0f)
        ? clamp(cbFpScale, 16.0f, 4096.0f)
        : ((isfinite(hdrFp) && hdrFp >= 16.0f && hdrFp <= 4096.0f) ? hdrFp : 1024.0f);

    SharcV2Config cfg;
    cfg.statsOffset         = cbStatsOffset;
    cfg.ringOffset          = SHARC_V2_RING_BASE;
    cfg.ringCapacity        = SHARC_V2_RING_CAP;
    cfg.keysOffset          = (cbKeysOffset > 0u) ? cbKeysOffset : SHARC_V2_KEYS_BASE;
    cfg.accumOffset         = (cbAccumOffset > 0u) ? cbAccumOffset : SHARC_V2_ACCUM_BASE;
    cfg.resolvedOffset      = (cbResolvedOffset > 0u) ? cbResolvedOffset : SHARC_V2_RESOLVED_BASE;
    cfg.emissiveTableOffset = SHARC_V2_EMISSIVE_TABLE_BASE;
    cfg.emissiveTableCap    = SHARC_V2_EMISSIVE_TABLE_CAP;
    cfg.capacity            = (cbCapacity > 0u) ? cbCapacity : SHARC_V2_CAPACITY;
    cfg.baseVoxelSize       = (isfinite(cbBaseVoxelSize) && cbBaseVoxelSize > 0.0f) ? cbBaseVoxelSize : SHARC_V2_BASE_VOXEL_SIZE;
    cfg.levelScale          = (isfinite(cbLevelScale) && cbLevelScale > 0.0f) ? cbLevelScale : SHARC_V2_LEVEL_SCALE;
    cfg.fpScale             = fpScale;
    cfg.invFpScale          = 1.0f / fpScale;
    cfg.maxAccumFrames      = SHARC_V2_MAX_ACCUM;
    cfg.maxStaleFrames      = SHARC_V2_MAX_STALE;
    cfg.emissiveMinDispLuma = SHARC_V2_EMISSIVE_MIN_DISP;
    cfg.cameraWorldPos      = -camNeg;
    cfg.expCur              = expCur;
    cfg.epoch               = pubEpoch;

    uint2 dim      = uint2(screenParams.xy);
    uint2 tileBase = dt.xy * 2u;
    if (any(tileBase >= dim))
        return;

    float emThresh      = (isfinite(cbEmissiveThreshold) && cbEmissiveThreshold > 0.0f) ? cbEmissiveThreshold : SHARC_V2_EMISSIVE_MIN_DISP;
    float maxDispLuma   = (isfinite(cbMaxSplatDispLuma)  && cbMaxSplatDispLuma  > 0.0f) ? cbMaxSplatDispLuma  : SHARC_V2_MAX_SPLAT_DISP_LUMA;
    float minRough      = (isfinite(cbMinRoughness)      && cbMinRoughness      >= 0.0f) ? cbMinRoughness     : SHARC_V2_MIN_ROUGHNESS;
    float glintMaxRough = (isfinite(cbGlintMaxRoughness) && cbGlintMaxRoughness >= 0.0f) ? cbGlintMaxRoughness : SHARC_V2_GLINT_MAX_ROUGH;
    float smoothMinMaxC = (isfinite(cbSmoothEmMinMaxC)   && cbSmoothEmMinMaxC   > 0.0f) ? cbSmoothEmMinMaxC   : SHARC_V2_SMOOTH_EM_MIN_MAXC;
    float smoothMinSat  = (isfinite(cbSmoothEmMinSat)    && cbSmoothEmMinSat    > 0.0f) ? cbSmoothEmMinSat    : SHARC_V2_SMOOTH_EM_MIN_SAT;

    bool emissiveOnly = (cbFlags & SHARC_SPLAT_EMISSIVE_ONLY) != 0u;
    bool noSpecGuard  = (cbFlags & SHARC_SPLAT_NO_SPEC_GUARD) != 0u;
    bool hybrid       = (cbFlags & SHARC_SPLAT_HYBRID_EMISSIVE) != 0u;
    bool trueEmissive = hybrid || ((cbFlags & SHARC_SPLAT_TRUE_EMISSIVE) != 0u);

    // Deferred gbExt gate: v2 TRUE_EMISSIVE compares the display-exposed metric with 0.05; hybrid compares the
    // same emission re-exposed at the fixed reference exposure (independent of live auto-exposure).
    float emGateScale = hybrid ? (expCur.x * SHARC_V3_NEE_REF_EXPOSURE_Y) : 1.0f;
    SharcV3FwdParams fwd = SharcV3MakeFwdParams(
        float4(cbFwdMinExcess, cbFwdDiffuseEMax, cbFwdWhiteExcess, cbFwdMaxInvExposure),
        cbFwdSunEOverPi, asfloat(sharcBuf.Load(cbStatsOffset + SHARC_STAT_SUN_E_OVER_PI)));
    // Fail-closed option: with bit 6 set the forward gate stays off until G or the host publishes a sun bound,
    // so a build without the G-side publish can never tag sunlit surfaces from a dark-adapted daytime interior.
    bool fwdArmed = hybrid && (((cbFlags & SHARC_SPLAT_FWD_NEEDS_SUN_BOUND) == 0u) || (fwd.sunEOverPi > 0.0f));

    // Unbiased Neon Tile Catcher (see sharc_screen_splat.hlsl): any tile with an emissive pixel processes all
    // 4 pixels. In hybrid mode forward-emissive candidates also promote the tile.
    float3 hdr0 = 0.0f, hdr1 = 0.0f, hdr2 = 0.0f, hdr3 = 0.0f;
    float  lum0 = 0.0f, lum1 = 0.0f, lum2 = 0.0f, lum3 = 0.0f;
    float3 emd0 = 0.0f, emd1 = 0.0f, emd2 = 0.0f, emd3 = 0.0f;
    float3 alb0 = 0.0f, alb1 = 0.0f, alb2 = 0.0f, alb3 = 0.0f;
    bool   em0  = false, em1 = false, em2 = false, em3 = false;
    bool   fw0  = false, fw1 = false, fw2 = false, fw3 = false;
    bool   mh0  = false, mh1 = false, mh2 = false, mh3 = false;
    bool   ok0  = all((tileBase + uint2(0u, 0u)) < dim);
    bool   ok1  = all((tileBase + uint2(1u, 0u)) < dim);
    bool   ok2  = all((tileBase + uint2(0u, 1u)) < dim);
    bool   ok3  = all((tileBase + uint2(1u, 1u)) < dim);

    bool tileHasNeon = false;
    if (trueEmissive)
    {
        if (ok0) SplatLoadGbufferPixel(tileBase + uint2(0u, 0u), hybrid, fwdArmed, expCur, emGateScale, fwd, emd0, em0, mh0, hdr0, alb0, fw0);
        if (ok1) SplatLoadGbufferPixel(tileBase + uint2(1u, 0u), hybrid, fwdArmed, expCur, emGateScale, fwd, emd1, em1, mh1, hdr1, alb1, fw1);
        if (ok2) SplatLoadGbufferPixel(tileBase + uint2(0u, 1u), hybrid, fwdArmed, expCur, emGateScale, fwd, emd2, em2, mh2, hdr2, alb2, fw2);
        if (ok3) SplatLoadGbufferPixel(tileBase + uint2(1u, 1u), hybrid, fwdArmed, expCur, emGateScale, fwd, emd3, em3, mh3, hdr3, alb3, fw3);
        tileHasNeon = (em0 || em1 || em2 || em3) || (fw0 || fw1 || fw2 || fw3) || (mh0 || mh1 || mh2 || mh3);
    }
    else
    {
        if (ok0) { hdr0 = hdrColorTex.Load(int3(tileBase + uint2(0u, 0u), 0)).rgb; if (all(isfinite(hdr0))) lum0 = SharcV2EmissiveMetric(max(hdr0, 0.0f)); else ok0 = false; }
        if (ok1) { hdr1 = hdrColorTex.Load(int3(tileBase + uint2(1u, 0u), 0)).rgb; if (all(isfinite(hdr1))) lum1 = SharcV2EmissiveMetric(max(hdr1, 0.0f)); else ok1 = false; }
        if (ok2) { hdr2 = hdrColorTex.Load(int3(tileBase + uint2(0u, 1u), 0)).rgb; if (all(isfinite(hdr2))) lum2 = SharcV2EmissiveMetric(max(hdr2, 0.0f)); else ok2 = false; }
        if (ok3) { hdr3 = hdrColorTex.Load(int3(tileBase + uint2(1u, 1u), 0)).rgb; if (all(isfinite(hdr3))) lum3 = SharcV2EmissiveMetric(max(hdr3, 0.0f)); else ok3 = false; }
        float maxTileLuma = max(max(lum0, lum1), max(lum2, lum3));
        tileHasNeon = (maxTileLuma > emThresh);
    }

    uint jitterSub    = (frameIndex & 1u) | (frameIndex & 2u);
    uint subCount     = tileHasNeon ? 4u : 1u;
    float maxSceneLuma = maxDispLuma * expCur.x;

    uint localSplats   = 0u;
    uint localEmissive = 0u;
    uint localForward  = 0u;
    uint localInserts  = 0u;
    uint localNewKeys  = 0u;
    uint localDrops    = 0u;
    uint localOverflows = 0u;
    uint localGlintRej = 0u;
    uint localNormRef  = 0u;

    [unroll]
    for (uint iter = 0u; iter < 4u; ++iter)
    {
        if (iter >= subCount)
            continue;

        uint sub = tileHasNeon ? iter : jitterSub;
        bool   pixOk     = false;
        float3 hdrRgb    = 0.0f;
        float  pixLum    = 0.0f;
        float3 pixEmDisp = 0.0f;
        float3 pixAlb    = 0.0f;
        bool   pixMatEm  = false;
        bool   pixFwd    = false;
        bool   pixMatHold = false;
        uint2  pix       = tileBase + uint2(sub & 1u, (sub >> 1u) & 1u);

        if (sub == 0u)      { pixOk = ok0; hdrRgb = hdr0; pixLum = lum0; pixEmDisp = emd0; pixMatEm = em0; pixAlb = alb0; pixFwd = fw0; pixMatHold = mh0; }
        else if (sub == 1u) { pixOk = ok1; hdrRgb = hdr1; pixLum = lum1; pixEmDisp = emd1; pixMatEm = em1; pixAlb = alb1; pixFwd = fw1; pixMatHold = mh1; }
        else if (sub == 2u) { pixOk = ok2; hdrRgb = hdr2; pixLum = lum2; pixEmDisp = emd2; pixMatEm = em2; pixAlb = alb2; pixFwd = fw2; pixMatHold = mh2; }
        else                { pixOk = ok3; hdrRgb = hdr3; pixLum = lum3; pixEmDisp = emd3; pixMatEm = em3; pixAlb = alb3; pixFwd = fw3; pixMatHold = mh3; }

        if (!pixOk)
            continue;

        // Exact 2dc364df depth & G-buffer decode
        float2 uv       = saturate((float2(pix) + 0.5f) * screenParams.zw);
        float2 fullPixF = cam68.xy * uv;
        uint2  fullPix  = uint2(fullPixF);
        float  depth    = depthTex.Load(int3(fullPix, 0));
        if (depth == 0.0f || !isfinite(depth))
            continue;

        float4 normRough = diffNormTex.Load(int3(pix, 0));
        float  roughLin  = (float)(((uint)(255.0f * normRough.w)) & 127u) * 0.00787401572f;

        bool   isEmissive = false;   // tagged emissive (deferred, forward-enter, or legacy brightness)
        bool   isForward  = false;   // tagged by the forward gate (enter or hold)
        bool   holdCand   = false;   // forward HOLD candidate: needs "voxel already emissive" (resolved below)
        bool   nonEmOk    = false;   // may be splatted as an ordinary non-emissive sample
        float3 dispRad    = 0.0f;
        if (trueEmissive)
        {
            if (pixMatEm)
            {
                // True G-buffer deferred emissive (matId in {4,23,24}): pure self-emission from gbExtTex,
                // zero analytic-light or specular contamination, bypassing the roughness/glint gate!
                isEmissive = true;
                dispRad    = max(pixEmDisp, 0.0f);
            }
            else
            {
                if (hybrid && pixFwd)
                {
                    uint gate = SharcV3ForwardEmissiveGate(hdrRgb, pixAlb, roughLin, expCur, fwd);
                    if ((gate & 1u) != 0u)
                    {
                        isEmissive = true;
                        isForward  = true;
                    }
                    else
                    {
                        holdCand = (gate & 2u) != 0u;
                        if ((gate & 4u) != 0u)
                            localGlintRej += 1u;
                    }
                }
                // Non-emissive matId without a forward tag: NEVER emissive regardless of rt0 brightness.
                nonEmOk = !emissiveOnly && (noSpecGuard || roughLin >= minRough);
                if (!isEmissive && !holdCand && !pixMatHold && !nonEmOk)
                    continue;
                // Hybrid mode already loaded rt0 for every non-mat4 pixel of the tile.
                float3 h = hybrid ? hdrRgb : hdrColorTex.Load(int3(pix, 0)).rgb;
                if (!all(isfinite(h)))
                    continue;
                dispRad = max(h, 0.0f);
            }
        }
        else
        {
            // Specular-Glint Rejection Gate (audit refinement #2):
            // Smooth mirror/chrome/glass/wet-asphalt pixels (roughLin < 0.20) with bright sun/lamp reflections
            // are NOT classified as diffuse emissives unless they exhibit unmistakable vivid neon chroma
            // (maxC > 6.0 && chromaSat >= 0.75).
            float3 posHdr    = max(hdrRgb, 0.0f);
            float  maxC      = max(posHdr.r, max(posHdr.g, posHdr.b));
            float  minC      = min(posHdr.r, min(posHdr.g, posHdr.b));
            float  chromaSat = (maxC > 1.0e-5f) ? ((maxC - minC) / maxC) : 0.0f;
            bool   aboveEm   = (pixLum > emThresh);
            bool   smoothGlint = !noSpecGuard && aboveEm && (roughLin < glintMaxRough)
                              && !(maxC > smoothMinMaxC && chromaSat >= smoothMinSat);
            if (smoothGlint)
            {
                localGlintRej += 1u;
                continue;
            }

            isEmissive = aboveEm;
            if (emissiveOnly && !isEmissive)
                continue;
            if (!noSpecGuard && !isEmissive && roughLin < minRough)
                continue;
            nonEmOk = true;
            dispRad = posHdr;
        }

        float2 fullNdc = float2(
            mad(cam68.z + cam68.z, (float)fullPix.x + 0.5f, -1.0f),
            mad(-(cam68.w + cam68.w), (float)fullPix.y + 0.5f, 1.0f));
        float3 rayDir  = SplatReconstructRay(fullNdc, cam8, cam24, cam40);
        float  linearZ = cam8.x / ((cam8.y + 1.0f) - depth);
        if (!isfinite(linearZ) || linearZ <= 0.0f)
            continue;

        float3 posRel   = rayDir * linearZ;
        float3 worldPos = posRel - camNeg;
        float3 N        = SharcV2DecodeOct24(normRough.xyz);

        uint oct8 = SharcV2EncodeNormal8(N);

        // HOLD tiers (hybrid): a pixel that only passes the exposure-free forward gate, or a mat4 pixel between
        // the hold and enter emission gates, stays emissive while the position-keyed voxel of its cell is
        // already emissive. Entry is the only event that can depend on exposure; exit never does.
        if ((holdCand || pixMatHold) && !isEmissive && all(isfinite(worldPos)))
        {
            uint ownerMeta = SharcV3CellOwnerMeta(sharcBuf, cfg, SharcV3ComputeKeyOmni(worldPos, cfg));
            if ((ownerMeta & SHARC_META_EMISSIVE) != 0u)
            {
                isEmissive = true;
                if (pixMatHold)
                    dispRad = max(pixEmDisp, 0.0f);   // deferred: pure gbExt self-emission, as for matEm
                else
                    isForward = true;
            }
        }

        // Radiometric conversion: display-exposed -> pre-exposure scene-linear
        float3 sceneLin = dispRad * expCur.x;
        float  sLuma    = SharcV2Luma(sceneLin);
        if (sLuma > maxSceneLuma)
        {
            // Chromaticity-preserving luminance clamp (bounded closed-loop ceiling)
            sceneLin *= (maxSceneLuma / sLuma);
        }

        if (!all(isfinite(worldPos)) || !all(isfinite(N)) || !all(isfinite(sceneLin)))
        {
            localOverflows += 1u;
            continue;
        }
        if (!isEmissive && !nonEmOk)
            continue;

        // Direct Keys + Accum accumulation (audit refinement #1: zero G-ring overflow!)
        uint64_t key = SharcV3SelectInsertKey(sharcBuf, cfg, worldPos, oct8, isEmissive);
        bool isNewKey = false;
        uint slot = SharcV2FindOrInsertSlot(sharcBuf, cfg, key, isNewKey);
        if (slot != SHARC_V2_INVALID_SLOT)
        {
            if (isNewKey)
                localNewKeys += 1u;
            if (SharcV2RefreshSlotNormal(sharcBuf, cfg, slot, oct8, isNewKey, true))
                localNormRef += 1u;

            float3 scaled = sceneLin * cfg.fpScale + 0.5f;
            if (any(scaled > SHARC_V2_FP_CLAMP))
                localOverflows += 1u;

            uint3 fp = uint3(clamp(scaled, 0.0f, SHARC_V2_FP_CLAMP));
            uint accAddr = cfg.accumOffset + (slot << 4u);
            uint wInc = 1u | (isEmissive ? 0x10000u : 0u);
            uint ig;
            sharcBuf.InterlockedAdd(accAddr + 0u,  fp.x, ig);
            sharcBuf.InterlockedAdd(accAddr + 4u,  fp.y, ig);
            sharcBuf.InterlockedAdd(accAddr + 8u,  fp.z, ig);
            sharcBuf.InterlockedAdd(accAddr + 12u, wInc, ig);

            localSplats  += 1u;
            localInserts += 1u;
            if (isEmissive)
                localEmissive += 1u;
            if (isForward)
                localForward += 1u;
        }
        else
        {
            localDrops += 1u;
        }
    }

    // Wave-coalesced telemetry reductions
    uint wSpl  = WaveActiveSum(localSplats);
    uint wEmi  = WaveActiveSum(localEmissive);
    uint wFwd  = WaveActiveSum(localForward);
    uint wIns  = WaveActiveSum(localInserts);
    uint wNew  = WaveActiveSum(localNewKeys);
    uint wDrp  = WaveActiveSum(localDrops);
    uint wOvf  = WaveActiveSum(localOverflows);
    uint wGln  = WaveActiveSum(localGlintRej);
    uint wNrm  = WaveActiveSum(localNormRef);
    if (WaveIsFirstLane())
    {
        uint ig;
        if (wSpl > 0u)
        {
            sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_SCREEN_SPLATS,      wSpl, ig);
            sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_SCREEN_SPLATS_LAST, wSpl, ig);
        }
        if (wEmi > 0u)
        {
            sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_EMISSIVE_SPLATS,      wEmi, ig);
            sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_EMISSIVE_SPLATS_LAST, wEmi, ig);
        }
        if (wFwd > 0u) sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_FORWARD_EM_SPLATS, wFwd, ig);
        if (wIns > 0u) sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_INSERTS,          wIns, ig);
        if (wNew > 0u) sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_NEW_KEYS,         wNew, ig);
        if (wDrp > 0u) sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_DROPS,            wDrp, ig);
        if (wOvf > 0u) sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_OVERFLOWS,        wOvf, ig);
        if (wGln > 0u) sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_GLINT_REJECTED,   wGln, ig);
        if (wNrm > 0u) sharcBuf.InterlockedAdd(cbStatsOffset + SHARC_STAT_NORMAL_REFRESHED, wNrm, ig);
    }
}
