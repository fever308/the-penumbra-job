// ============================================================================
// HybridShift v2: Bijective Cross-Frame plRecords (0..247) Light Matcher
// ============================================================================
// Canonical rebased u247 tail: HS_BASE_U247 = 0x17049800u (zero SHaRC v2/v3 overlap).
// Implements HYBRID-SHIFT-AND-EMISSIVES.md section A.4 with zero CPU readback.
//
// Shared Host Root Signature (4 root parameters = 8 root DWORDs):
//   Param 0: Root CBV  b0, space0  (MatchLightsCB, 64 bytes / 16 DWORDs, 256-byte aligned)
//   Param 1: Root SRV  t0, space0  (ByteAddressBuffer plRecords, live 0/34 table, 248 x 512 B)
//   Param 2: Root SRV  t1, space0  (ByteAddressBuffer plPalette, live 0/37 table, optional)
//   Param 3: Root UAV  u0, space0  (RWByteAddressBuffer hsBuf: u247 GPU VA or private buffer)
//
// Per-Frame Execution Sequence:
//   1. PtSnapshotLightsCS : Dispatch(4, 1, 1)  [numthreads(64, 1, 1)]
//   2. UAVBarrier(hsBuf)
//   3. PtMatchLightsCS    : Dispatch(4, 1, 1)  [numthreads(64, 1, 1)]
//   4. UAVBarrier(hsBuf)
// ============================================================================

#include "hybrid_shift_v2_layout.hlsli"

cbuffer MatchLightsCB : register(b0, space0)
{
    uint   cbHsBaseOffset;      // +0x00: HS_BASE_U247 (0x17049800u) or 0 for private buffer
    uint   cbEpoch;             // +0x04: current hmEpoch (>= 1)
    uint   cbFrameIndex;        // +0x08: current frameIndex
    uint   cbFlags;             // +0x0C: HS_MATCH_FLAG_* bitmask

    uint   cbRecordCount;       // +0x10: pjLights.x (active plRecords count, clamped to 248)
    uint   cbRecordByteBias;    // +0x14: tsrv_bias(3u) byte offset into plRecords
    uint   cbPaletteCount;      // +0x18: pjLights.y (plPalette count)
    uint   cbPaletteByteBias;   // +0x1C: tsrv_bias(4u) byte offset into plPalette

    float3 cbCamNeg;            // +0x20..+0x28: -cameraWorldPos (used when bit0=1, else auto from cam ring)
    float  cbPosTolerance;      // +0x2C: world-space match radius in meters (default 0.01f)

    float  cbRadiusTolerance;   // +0x30: emitter radius delta limit (default 1e-3f)
    float  cbAxisDotMin;        // +0x34: spot/capsule axis dot min (default 0.999f)
    float  cbHalfLenTolerance;  // +0x38: capsule half-length delta limit (default 1e-3f)
    uint   cbPad0;              // +0x3C: reserved (0)
};

ByteAddressBuffer   plRecords : register(t0, space0);
ByteAddressBuffer   plPalette : register(t1, space0);
RWByteAddressBuffer hsBuf     : register(u0, space0);

float3 ResolveCamNeg(uint hsBase, uint epoch)
{
    if ((cbFlags & HS_MATCH_FLAG_USE_HOST_CAM) != 0u)
    {
        return HsFinite3(cbCamNeg) ? cbCamNeg : float3(0.0f, 0.0f, 0.0f);
    }
    uint camOff = HsCamRingSlotOffset(hsBase, epoch);
    uint4 hdr = hsBuf.Load4(camOff);
    if (hdr.x == HS_MAGIC_CAM && hdr.y == epoch)
    {
        float3 camNeg = asfloat(hsBuf.Load3(camOff + 0x20u));
        if (HsFinite3(camNeg)) return camNeg;
    }
    return HsFinite3(cbCamNeg) ? cbCamNeg : float3(0.0f, 0.0f, 0.0f);
}

// ============================================================================
// Pass 1: PtSnapshotLightsCS
// Extracts active plRecords[0..247] world-space fingerprints and raw 512 B
// records into plSnap[epoch & 1], and resets latest-frame match gauges.
// ============================================================================
[numthreads(64, 1, 1)]
void PtSnapshotLightsCS(uint3 dtid : SV_DispatchThreadID)
{
    const uint tid = dtid.x;
    const uint hsBase = cbHsBaseOffset;
    const uint epoch = cbEpoch;

    if (epoch == 0u || !HsValidBaseOffset(hsBase)) return;

    const uint curSlot = epoch & 1u;
    const uint mStatBase = hsBase + HS_OFF_MATCH_STATS;
    const float3 camNeg = ResolveCamNeg(hsBase, epoch);
    const bool skipCharOnly = (cbFlags & HS_MATCH_FLAG_SKIP_CHAR_ONLY) != 0u;

    // Reset latest-frame gauges once in thread 0 before PtMatchLightsCS runs.
    if (tid == 0u)
    {
        hsBuf.Store4(mStatBase + HS_MSTAT_MAGIC, uint4(HS_MAGIC_MATCH, epoch, cbFrameIndex, 0u));
        hsBuf.Store4(mStatBase + HS_MSTAT_CUR_ACTIVE, uint4(0u, 0u, 0u, 0u));
        hsBuf.Store(mStatBase + HS_MSTAT_COLLISIONS, 0u);
        hsBuf.Store(mStatBase + HS_MSTAT_SNAP_VALID_COUNT, 0u);
        hsBuf.Store(mStatBase + HS_MSTAT_CONTINUITY_OK, 0u);
        hsBuf.Store(mStatBase + HS_MSTAT_CHAR_ONLY_SKIPPED, 0u);

        uint snapHdrOff = HsPlSnapHeaderOffset(hsBase, curSlot);
        hsBuf.Store4(snapHdrOff + 0u,  uint4(HS_MAGIC_SNAP, epoch, cbFrameIndex, min(cbRecordCount, HS_PL_MAX_LIGHTS)));
        hsBuf.Store4(snapHdrOff + 16u, uint4(asuint(camNeg), cbFlags));
    }

    const bool inRange = (tid < HS_PL_MAX_LIGHTS);
    bool isActive = false;
    bool skippedCharOnly = false;

    if (inRange)
    {
        HsPlFingerprint fp = (HsPlFingerprint)0;
        fp.epoch = epoch;

        uint recLimit = min(cbRecordCount, HS_PL_MAX_LIGHTS);
        uint srcOff = cbRecordByteBias + (tid << 9u);

        if (tid < recLimit)
        {
            // Copy full 512 B raw record into plSnap[curSlot] for PtTemporalShiftCS.
            uint dstRawOff = HsPlRawRecordOffset(hsBase, curSlot, tid);
            [unroll]
            for (uint w = 0u; w < 32u; ++w)
            {
                uint4 chunk = plRecords.Load4(srcOff + (w << 4u));
                hsBuf.Store4(dstRawOff + (w << 4u), chunk);
            }

            // Decode exact Vodka plRecords fields (2dc364df:1935-2018).
            uint4 a = plRecords.Load4(srcOff + 0u);
            uint4 b = plRecords.Load4(srcOff + 16u);
            uint sizeWord  = plRecords.Load(srcOff + 44u);
            uint2 values   = plRecords.Load2(srcOff + 88u);
            uint word104   = plRecords.Load(srcOff + 104u);
            uint word508   = plRecords.Load(srcOff + 508u);

            uint kind    = b.z >> 30u;
            uint palette = b.x & 511u;
            uint region  = word104 >> 16u;
            bool isCharOnly = (b.z & HS_PL_CHAR_ONLY_BIT) != 0u;
            float3 posRel = asfloat(a.xyz);
            float cutoff  = f16tof32(a.w & 65535u);
            float gain    = f16tof32((b.x >> 17u) & 0x7fe0u);
            float trim    = f16tof32(word104 & 65535u);
            float2 size   = HsPlHalves(sizeWord);
            float radius  = size.x;
            float intensity = asfloat(values.x);

            bool valid = (kind <= 2u)
                      && (word508 == 0u)
                      && HsFinite3(posRel)
                      && HsFinite(cutoff) && (cutoff > 0.0f)
                      && HsFinite(gain) && (gain > 0.0f)
                      && HsFinite(trim) && (trim >= 0.0f)
                      && HsFinite(radius) && (radius > 0.0f)
                      && HsFinite(intensity) && (intensity > 0.0f);

            if (valid && skipCharOnly && isCharOnly)
            {
                valid = false;
                skippedCharOnly = true;
            }

            float3 axis = float3(0.0f, 0.0f, 0.0f);
            float halfLen = 0.0f;
            if (valid && kind != 0u)
            {
                float3 dir = float3(HsPlHalves(b.y), f16tof32(b.z & 65535u));
                float d2 = dot(dir, dir);
                if (!HsFinite3(dir) || d2 < 1e-6f)
                {
                    valid = false;
                }
                else
                {
                    axis = dir * rsqrt(d2);
                }
            }
            if (valid && kind == 2u)
            {
                if (!HsFinite(size.y) || size.y <= 0.0f)
                {
                    valid = false;
                }
                else
                {
                    halfLen = 0.5f * size.y;
                }
            }

            if (valid)
            {
                // World-space lock: worldPos = posRel - camNeg (since camNeg = -cameraWorldPos).
                float3 worldPos = posRel - camNeg;
                float3 colorRgb = float3(intensity, gain, cutoff);

                if ((cbFlags & HS_MATCH_FLAG_USE_PALETTE) != 0u && palette < cbPaletteCount)
                {
                    uint palOff = cbPaletteByteBias + (palette << 4u);
                    float4 palCol = asfloat(plPalette.Load4(palOff));
                    if (HsFinite3(palCol.rgb) && HsFinite(palCol.w) && palCol.w > 0.0f)
                    {
                        colorRgb = palCol.rgb * palCol.w;
                    }
                }

                if (HsFinite3(worldPos))
                {
                    fp.worldPos         = worldPos;
                    fp.activeKindRegion = 1u | ((kind & 3u) << 1u) | ((region & 0xFFFFu) << 16u);
                    fp.axis             = axis;
                    fp.radius           = radius;
                    fp.colorRgb         = colorRgb;
                    fp.halfLen          = halfLen;
                    fp.flags            = b.z;
                    fp.cutoff           = cutoff;
                    fp.gainIntensity    = gain * intensity;
                    fp.epoch            = epoch;
                    isActive            = true;
                }
            }
        }

        HsStorePlFingerprint(hsBuf, hsBase, curSlot, tid, fp);
    }

    uint waveAct = WaveActiveCountBits(isActive);
    uint waveSkipCo = WaveActiveCountBits(skippedCharOnly);
    if (WaveIsFirstLane())
    {
        uint ignored;
        if (waveAct > 0u)    hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_SNAP_VALID_COUNT, waveAct, ignored);
        if (waveSkipCo > 0u) hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CHAR_ONLY_SKIPPED, waveSkipCo, ignored);
    }
}

// ============================================================================
// Pass 2: PtMatchLightsCS
// Bijectively matches plSnap[(epoch^1)&1] -> plSnap[epoch&1] across all 248
// slots with zero cross-group races via symmetric forward+reverse degree checks.
// Enforces strict mutual bijection: curToPrev[prevToCur[i]] == i for all
// matched pairs, clearing both directions to -1 on any collision or ambiguity.
// ============================================================================
[numthreads(64, 1, 1)]
void PtMatchLightsCS(uint3 dtid : SV_DispatchThreadID)
{
    const uint tid = dtid.x;
    const uint hsBase = cbHsBaseOffset;
    const uint epoch = cbEpoch;

    if (epoch == 0u || !HsValidBaseOffset(hsBase)) return;

    const uint curSlot = epoch & 1u;
    const uint prevSlot = curSlot ^ 1u;
    const uint mStatBase = hsBase + HS_OFF_MATCH_STATS;

    const bool activeThread = (tid < HS_PL_MAX_LIGHTS);
    const bool identityMode = (cbFlags & HS_MATCH_FLAG_IDENTITY) != 0u;

    uint4 curHdr  = hsBuf.Load4(HsPlSnapHeaderOffset(hsBase, curSlot));
    uint4 prevHdr = hsBuf.Load4(HsPlSnapHeaderOffset(hsBase, prevSlot));

    // Strict 1:1 (hmEpoch, frameIndex) continuity check.
    const bool curOk  = (curHdr.x == HS_MAGIC_SNAP && curHdr.y == epoch);
    const bool prevOk = identityMode
        ? curOk
        : (epoch >= 2u && prevHdr.x == HS_MAGIC_SNAP && prevHdr.y == (epoch - 1u)
           && prevHdr.z == (curHdr.z - 1u));

    if (!curOk || !prevOk)
    {
        // Fail closed on cold start or frame discontinuity.
        if (activeThread)
        {
            hsBuf.Store(HsPrevToCurOffset(hsBase, tid), asuint(-1));
            hsBuf.Store(HsCurToPrevOffset(hsBase, tid), asuint(-1));
        }
        if (tid == 0u)
        {
            hsBuf.Store(mStatBase + HS_MSTAT_CONTINUITY_OK, 0u);
        }
        return;
    }

    const float posTol     = (HsFinite(cbPosTolerance) && cbPosTolerance > 0.0f) ? cbPosTolerance : 0.01f;
    const float posTolSq   = posTol * posTol;
    const float radTol     = (HsFinite(cbRadiusTolerance) && cbRadiusTolerance > 0.0f) ? cbRadiusTolerance : 1e-3f;
    const float axisDotMin = (HsFinite(cbAxisDotMin) && cbAxisDotMin > 0.0f && cbAxisDotMin < 1.0f) ? cbAxisDotMin : 0.999f;
    const float halfLenTol = (HsFinite(cbHalfLenTolerance) && cbHalfLenTolerance > 0.0f) ? cbHalfLenTolerance : 1e-3f;

    bool isPrevActive = false;
    bool isCurActive  = false;
    bool isMatched    = false;
    bool isAmbiguous  = false;
    bool isUnmatched  = false;
    bool isCollision  = false;

    int outPrevToCur = -1;
    int outCurToPrev = -1;

    if (activeThread)
    {
        HsPlFingerprint curFp = HsLoadPlFingerprint(hsBuf, hsBase, curSlot, tid);
        isCurActive = HsPlFpIsActive(curFp);

        if (identityMode)
        {
            isPrevActive = isCurActive;
            if (isCurActive)
            {
                outPrevToCur = int(tid);
                outCurToPrev = int(tid);
                isMatched = true;
            }
        }
        else
        {
            HsPlFingerprint prevFp = HsLoadPlFingerprint(hsBuf, hsBase, prevSlot, tid);
            isPrevActive = HsPlFpIsActive(prevFp);

            // 1. Forward map: prev[tid] -> cur[j], enforcing deg_prev(tid) == 1 AND deg_cur(j) == 1.
            if (isPrevActive)
            {
                uint fwdCount = 0u;
                int candJ = -1;
                [loop]
                for (uint j = 0u; j < HS_PL_MAX_LIGHTS; ++j)
                {
                    HsPlFingerprint cFp = HsLoadPlFingerprint(hsBuf, hsBase, curSlot, j);
                    if (HsPlFingerprintMatches(prevFp, cFp, posTolSq, radTol, axisDotMin, halfLenTol))
                    {
                        fwdCount++;
                        candJ = int(j);
                        if (fwdCount >= 2u) break;
                    }
                }

                if (fwdCount == 0u)
                {
                    isUnmatched = true;
                    outPrevToCur = -1;
                }
                else if (fwdCount >= 2u)
                {
                    isAmbiguous = true;
                    outPrevToCur = -1;
                }
                else
                {
                    // Verify reverse uniqueness of candJ (strict mutual bijection).
                    HsPlFingerprint candCurFp = HsLoadPlFingerprint(hsBuf, hsBase, curSlot, uint(candJ));
                    uint revCount = 0u;
                    [loop]
                    for (uint k = 0u; k < HS_PL_MAX_LIGHTS; ++k)
                    {
                        HsPlFingerprint pFp = HsLoadPlFingerprint(hsBuf, hsBase, prevSlot, k);
                        if (HsPlFingerprintMatches(pFp, candCurFp, posTolSq, radTol, axisDotMin, halfLenTol))
                        {
                            revCount++;
                            if (revCount >= 2u) break;
                        }
                    }

                    if (revCount == 1u)
                    {
                        outPrevToCur = candJ;
                        isMatched = true;
                    }
                    else
                    {
                        // Multiple prev lights uniquely wanted candJ -> bijection collision; clear to -1.
                        outPrevToCur = -1;
                        isCollision = true;
                    }
                }
            }

            // 2. Inverse map: cur[tid] -> prev[i], exact mirror enforcing deg_cur(tid) == 1 AND deg_prev(i) == 1.
            if (isCurActive)
            {
                uint revCount = 0u;
                int candI = -1;
                [loop]
                for (uint i = 0u; i < HS_PL_MAX_LIGHTS; ++i)
                {
                    HsPlFingerprint pFp = HsLoadPlFingerprint(hsBuf, hsBase, prevSlot, i);
                    if (HsPlFingerprintMatches(pFp, curFp, posTolSq, radTol, axisDotMin, halfLenTol))
                    {
                        revCount++;
                        candI = int(i);
                        if (revCount >= 2u) break;
                    }
                }

                if (revCount == 1u)
                {
                    HsPlFingerprint candPrevFp = HsLoadPlFingerprint(hsBuf, hsBase, prevSlot, uint(candI));
                    uint fwdCount = 0u;
                    [loop]
                    for (uint m = 0u; m < HS_PL_MAX_LIGHTS; ++m)
                    {
                        HsPlFingerprint cFp = HsLoadPlFingerprint(hsBuf, hsBase, curSlot, m);
                        if (HsPlFingerprintMatches(candPrevFp, cFp, posTolSq, radTol, axisDotMin, halfLenTol))
                        {
                            fwdCount++;
                            if (fwdCount >= 2u) break;
                        }
                    }

                    if (fwdCount == 1u)
                    {
                        outCurToPrev = candI;
                    }
                }
            }
        }

        hsBuf.Store(HsPrevToCurOffset(hsBase, tid), asuint(outPrevToCur));
        hsBuf.Store(HsCurToPrevOffset(hsBase, tid), asuint(outCurToPrev));
    }

    // Wave-coalesced telemetry accumulation (uniform across full wave).
    uint wPrev  = WaveActiveCountBits(isPrevActive);
    uint wCur   = WaveActiveCountBits(isCurActive);
    uint wMatch = WaveActiveCountBits(isMatched);
    uint wAmbig = WaveActiveCountBits(isAmbiguous);
    uint wUnmat = WaveActiveCountBits(isUnmatched);
    uint wColl  = WaveActiveCountBits(isCollision);

    if (WaveIsFirstLane())
    {
        uint ignored;
        if (wPrev > 0u)
        {
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_PREV_ACTIVE,     wPrev, ignored);
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CUM_PREV_ACTIVE, wPrev, ignored);
        }
        if (wCur > 0u)
        {
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CUR_ACTIVE,     wCur, ignored);
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CUM_CUR_ACTIVE, wCur, ignored);
        }
        if (wMatch > 0u)
        {
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_MATCHED,     wMatch, ignored);
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CUM_MATCHED, wMatch, ignored);
        }
        if (wAmbig > 0u)
        {
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_AMBIGUOUS,     wAmbig, ignored);
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CUM_AMBIGUOUS, wAmbig, ignored);
        }
        if (wUnmat > 0u)
        {
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_UNMATCHED,     wUnmat, ignored);
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CUM_UNMATCHED, wUnmat, ignored);
        }
        if (wColl > 0u)
        {
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_COLLISIONS,     wColl, ignored);
            hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_CUM_COLLISIONS, wColl, ignored);
        }
    }

    if (tid == 0u)
    {
        uint ignored;
        hsBuf.Store(mStatBase + HS_MSTAT_CONTINUITY_OK, 1u);
        hsBuf.InterlockedAdd(mStatBase + HS_MSTAT_FRAMES_MATCHED, 1u, ignored);
    }
}
