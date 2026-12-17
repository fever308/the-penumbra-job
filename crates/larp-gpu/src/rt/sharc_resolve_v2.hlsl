// SHaRC v2 Resolve + Emissive-Voxel NEE Table Compaction compute shader.
// Root signature (shared with SharcUpdateCS, 2 parameters = 4 root DWORDs):
//   Param 0: Root CBV  b0, space0  (SharcV2CB, 96 bytes / 24 DWORDs, 256-byte aligned GPU VA)
//   Param 1: Root UAV  u0, space0  (RWByteAddressBuffer pointing to u247 GPU VA)
//
// Dispatch dimensions (capacity = 2^20 = 1,048,576):
//   SharcResolveCS : Dispatch(16384, 1, 1)  [numthreads(64, 1, 1)]
//   UAVBarrier(u247) -> ready for next frame's G (Stage 1 SharcQuery + Stage 2 EmissiveNEE)

#include "sharc_v2.hlsli"

cbuffer SharcV2CB : register(b0, space0)
{
    uint   cbStatsOffset;         // +0x00: 0x14040600 (512 B stats & camera header)
    uint   cbRingOffset;          // +0x04: 0x14040800 (16 MiB widened sample ring)
    uint   cbRingCapacity;        // +0x08: 524288
    uint   cbKeysOffset;          // +0x0C: 0x15040800 (8 MiB hash keys)

    uint   cbAccumOffset;         // +0x10: 0x15840800 (16 MiB accumulators)
    uint   cbResolvedOffset;      // +0x14: 0x16840800 (8 MiB resolved cache)
    uint   cbCapacity;            // +0x18: 1048576 (power of two)
    uint   cbFlags;               // +0x1C: bit0=useHostCam, bit1=useHostFpScale, bit2=clearAll, bit3=dedupPlLights

    float  cbBaseVoxelSize;       // +0x20: 0.125f
    float  cbLevelScale;          // +0x24: 0.25f
    float  cbFpScale;             // +0x28: host override if bit1 set, else auto from stats header
    uint   cbMaxAccumFrames;      // +0x2C: 16

    float3 cbCameraWorldPos;      // +0x30..+0x38: host override if bit0 set, else auto from stats header
    uint   cbMaxStaleFrames;      // +0x3C: 16

    uint   cbEpoch;               // +0x40: current hmEpoch (0 = keep header epoch)
    uint   cbEmissiveTableOffset; // +0x44: 0x17040800 (32 KiB emissive NEE table)
    uint   cbEmissiveTableCap;    // +0x48: 1024
    float  cbEmissiveMinDispLuma; // +0x4C: 0.08f (area-diluted display metric threshold for NEE table)

    uint   cbPlTableOffset;       // +0x50: 0x17048800 (4 KiB active analytic plRecords table; 0 = default)
    uint3  cbPad;                 // +0x54..+0x5F: reserved (0)
};

RWByteAddressBuffer sharcBuf : register(u0, space0);

float ResolveEffectiveFpScale()
{
    if ((cbFlags & SHARC_CB_USE_HOST_FPSCALE) != 0u)
    {
        return (isfinite(cbFpScale) && cbFpScale > 0.0f) ? clamp(cbFpScale, 16.0f, 4096.0f) : 1024.0f;
    }
    float hdr = asfloat(sharcBuf.Load(cbStatsOffset + SHARC_STAT_FP_SCALE_USED));
    return (isfinite(hdr) && hdr >= 16.0f && hdr <= 4096.0f) ? hdr : 1024.0f;
}

float3 ResolveEffectiveCamera()
{
    if ((cbFlags & SHARC_CB_USE_HOST_CAM) != 0u)
    {
        return cbCameraWorldPos;
    }
    float3 hdrCam = asfloat(sharcBuf.Load3(cbStatsOffset + SHARC_STAT_CAM_WORLD_X));
    return all(isfinite(hdrCam)) ? hdrCam : float3(0.0f, 0.0f, 0.0f);
}

float2 ResolveEffectiveExpCur()
{
    float2 e = asfloat(sharcBuf.Load2(cbStatsOffset + SHARC_HDR_EXP_EPOCH_MODE));
    if (isfinite(e.x) && e.x > 0.0f && isfinite(e.y) && e.y > 0.0f)
        return e;
    return float2(1.0f, 1.0f);
}

SharcV2Config BuildResolveConfig()
{
    SharcV2Config cfg;
    cfg.statsOffset         = cbStatsOffset;
    cfg.ringOffset          = cbRingOffset;
    cfg.ringCapacity        = (cbRingCapacity > 0u) ? cbRingCapacity : SHARC_V2_RING_CAP;
    cfg.keysOffset          = cbKeysOffset;
    cfg.accumOffset         = cbAccumOffset;
    cfg.resolvedOffset      = cbResolvedOffset;
    cfg.emissiveTableOffset = (cbEmissiveTableOffset > 0u) ? cbEmissiveTableOffset : SHARC_V2_EMISSIVE_TABLE_BASE;
    cfg.emissiveTableCap    = (cbEmissiveTableCap > 0u) ? min(cbEmissiveTableCap, SHARC_V2_EMISSIVE_TABLE_CAP) : SHARC_V2_EMISSIVE_TABLE_CAP;
    cfg.capacity            = cbCapacity;
    cfg.baseVoxelSize       = (isfinite(cbBaseVoxelSize) && cbBaseVoxelSize > 0.0f) ? cbBaseVoxelSize : SHARC_V2_BASE_VOXEL_SIZE;
    cfg.levelScale          = (isfinite(cbLevelScale) && cbLevelScale > 0.0f) ? cbLevelScale : SHARC_V2_LEVEL_SCALE;
    cfg.fpScale             = ResolveEffectiveFpScale();
    cfg.invFpScale          = 1.0f / cfg.fpScale;
    cfg.maxAccumFrames      = (cbMaxAccumFrames > 0u) ? cbMaxAccumFrames : SHARC_V2_MAX_ACCUM;
    cfg.maxStaleFrames      = (cbMaxStaleFrames > 0u) ? cbMaxStaleFrames : SHARC_V2_MAX_STALE;
    // For NEE compaction of area-diluted thin neon voxels (which already passed pixel emThresh=1.5 + glint gate),
    // default to SHARC_V2_NEE_COMPACT_MIN_DISP (0.08) unless host passes an explicit fine-tuned < 1.0 threshold.
    cfg.emissiveMinDispLuma = (isfinite(cbEmissiveMinDispLuma) && cbEmissiveMinDispLuma > 0.0f && cbEmissiveMinDispLuma < 1.0f)
        ? cbEmissiveMinDispLuma : SHARC_V2_NEE_COMPACT_MIN_DISP;
    cfg.cameraWorldPos      = ResolveEffectiveCamera();
    cfg.expCur              = ResolveEffectiveExpCur();
    cfg.epoch               = cbEpoch;
    return cfg;
}

[numthreads(64, 1, 1)]
void SharcResolveCS(uint3 dt : SV_DispatchThreadID)
{
    SharcV2Config cfg = BuildResolveConfig();

    // Safe to reset ring_count here: SharcUpdateCS finished before UAVBarrier(u247).
    if (dt.x == 0u)
    {
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_MAGIC,      SHARC_V2_MAGIC);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_VERSION,    SHARC_V2_VERSION);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_RING_COUNT, 0u);
        if (cbEpoch != 0u)
        {
            sharcBuf.Store(cfg.statsOffset + SHARC_STAT_LAST_EPOCH, cbEpoch);
        }
    }

    if ((cbFlags & SHARC_CB_CLEAR_ALL) != 0u)
    {
        if (dt.x < cfg.capacity)
        {
            sharcBuf.Store<uint64_t>(cfg.keysOffset + (dt.x << 3u), 0ull);
            sharcBuf.Store4(cfg.accumOffset + (dt.x << 4u), uint4(0u, 0u, 0u, 0u));
            sharcBuf.Store2(cfg.resolvedOffset + (dt.x << 3u), uint2(0u, 0u));
        }
        if (dt.x < cfg.emissiveTableCap)
        {
            uint dst = cfg.emissiveTableOffset + (dt.x << 5u);
            sharcBuf.Store4(dst,       uint4(0u, 0u, 0u, 0u));
            sharcBuf.Store4(dst + 16u, uint4(0u, 0u, 0u, 0u));
        }
        if (dt.x < SHARC_V2_PL_TABLE_CAP)
        {
            uint plBase = (cbPlTableOffset > 0u) ? cbPlTableOffset : SHARC_V2_PL_TABLE_BASE;
            sharcBuf.Store4(plBase + (dt.x << 4u), uint4(0u, 0u, 0u, 0u));
        }
        if (dt.x == 0u)
        {
            [loop]
            for (uint off = 4u; off < 512u; off += 4u)
            {
                sharcBuf.Store(cfg.statsOffset + off, (off == SHARC_STAT_VERSION) ? SHARC_V2_VERSION : 0u);
            }
        }
        return;
    }

    bool isOccupied  = false;
    bool wasUpdated  = false;
    bool wasEvicted  = false;
    bool isEmissive  = false;
    bool wantCompact = false;

    uint     slot        = dt.x;
    uint64_t key         = 0ull;
    float3   resolvedRad = 0.0f;
    uint     oct8Normal  = 0u;
    bool     hasNormal   = false;
    uint     finalMeta   = 0u;
    uint     resAddr     = 0u;

    if (slot < cfg.capacity)
    {
        uint keyAddr = cfg.keysOffset + (slot << 3u);
        key = sharcBuf.Load<uint64_t>(keyAddr);
        if (key != 0ull)
        {
            uint accAddr = cfg.accumOffset + (slot << 4u);
            uint4 acc = sharcBuf.Load4(accAddr);
            if (any(acc != 0u))
            {
                sharcBuf.Store4(accAddr, uint4(0u, 0u, 0u, 0u));
            }

            uint cnt   = acc.w & 0xffffu;
            uint emCnt = acc.w >> 16u;

            resAddr = cfg.resolvedOffset + (slot << 3u);
            uint2 prevRaw = sharcBuf.Load2(resAddr);
            float3 prevRad    = SharcV2UnpackRGB9E5(prevRaw.x);
            uint prevSamples  = prevRaw.y & 0xffu;
            uint staleFrames  = (prevRaw.y >> 8u) & 0xffu;
            uint normalBits   = prevRaw.y & (0xff0000u | SHARC_META_HAS_NORMAL);
            bool prevEmissive = (prevRaw.y & SHARC_META_EMISSIVE) != 0u;
            uint fromScrBit   = prevRaw.y & SHARC_META_FROM_SCREEN;

            oct8Normal = (prevRaw.y >> 16u) & 0xffu;
            hasNormal  = (prevRaw.y & SHARC_META_HAS_NORMAL) != 0u;

            if (cnt > 0u)
            {
                float3 newRad = (float3(acc.xyz) * cfg.invFpScale) / (float)cnt;
                uint maxAcc = max(cfg.maxAccumFrames, 1u);
                uint totalSamples = min(prevSamples + cnt, min(maxAcc, 255u));
                float alpha = clamp((float)cnt / (float)max(totalSamples, cnt),
                                    1.0f / (float)maxAcc, 1.0f);
                float3 blended = (prevSamples == 0u) ? newRad : lerp(prevRad, newRad, alpha);
                if (!all(isfinite(blended)) || any(blended < 0.0f))
                    blended = 0.0f;

                float dispMetric = SharcV2EmissiveMetric(blended) * cfg.expCur.y;
                // Keep isEmissive if any fresh pixel > 1.5 hit this voxel OR previously emissive with non-trivial
                // area-diluted radiance (>= 0.05); extinguishes cleanly if a dynamic neon sign turns off.
                isEmissive = (emCnt > 0u) || (prevEmissive && dispMetric >= SHARC_V2_EMISSIVE_KEEP_MIN_DISP);
                uint strength4 = isEmissive
                    ? clamp((uint)(log2(max(dispMetric * 16.0f, 1.0f)) * 1.5f + 0.5f), 1u, 15u)
                    : 0u;

                resolvedRad = blended;
                finalMeta   = (totalSamples & 0xffu)
                            | normalBits
                            | (isEmissive ? SHARC_META_EMISSIVE : 0u)
                            | fromScrBit
                            | (strength4 << SHARC_META_STRENGTH_SHIFT);
                // Store RGB9E5 + meta now (bit 31 inNeeTable may be OR'd below if compacted).
                sharcBuf.Store2(resAddr, uint2(SharcV2PackRGB9E5(blended), finalMeta));
                isOccupied  = true;
                wasUpdated  = true;
                // Area-diluted blended * voxelArea already conserves exact physical flux L_tube * A_tube;
                // compact any isEmissive voxel above 0.08 display-exposed area average so thin neon tubes enter NEE!
                wantCompact = isEmissive && (dispMetric >= cfg.emissiveMinDispLuma) && (totalSamples > 0u);
            }
            else
            {
                staleFrames += 1u;
                if (staleFrames > cfg.maxStaleFrames)
                {
                    sharcBuf.Store<uint64_t>(keyAddr, 0ull);
                    sharcBuf.Store2(resAddr, uint2(0u, 0u));
                    wasEvicted = true;
                }
                else
                {
                    float dispMetric = SharcV2EmissiveMetric(prevRad) * cfg.expCur.y;
                    isEmissive = prevEmissive && (prevSamples > 0u) && (dispMetric >= SHARC_V2_EMISSIVE_KEEP_MIN_DISP);
                    uint strength4 = isEmissive
                        ? clamp((uint)(log2(max(dispMetric * 16.0f, 1.0f)) * 1.5f + 0.5f), 1u, 15u)
                        : 0u;
                    resolvedRad = prevRad;
                    finalMeta   = (prevSamples & 0xffu)
                                | (min(staleFrames, 255u) << 8u)
                                | normalBits
                                | (isEmissive ? SHARC_META_EMISSIVE : 0u)
                                | fromScrBit
                                | (strength4 << SHARC_META_STRENGTH_SHIFT);
                    sharcBuf.Store(resAddr + 4u, finalMeta);
                    isOccupied  = true;
                    wantCompact = isEmissive && (dispMetric >= cfg.emissiveMinDispLuma) && (prevSamples > 0u);
                }
            }
        }
    }

    // A2/A3: Deduplicate emissive voxels co-located with active analytic plRecords lights
    // (prevents double-counting native purple awning/fixture local lights in NEE & Stage 1 self-add!).
    // Runs ONLY on the tiny subset of wantCompact candidates (~100-400 voxels out of 1M).
    bool didDedupPl = false;
    float3 voxelWorldPos = 0.0f;
    float  voxelSize     = cfg.baseVoxelSize;
    uint   voxelLevel    = 0u;
    if (wantCompact)
    {
        SharcV2DecodeKeyWorldPos(key, cfg, voxelWorldPos, voxelSize, voxelLevel);
        if ((cbFlags & SHARC_CB_DEDUP_PL_LIGHTS) != 0u)
        {
            uint plCount = min(sharcBuf.Load(cfg.statsOffset + SHARC_STAT_PL_COUNT), SHARC_V2_PL_TABLE_CAP);
            uint plBase  = (cbPlTableOffset > 0u) ? cbPlTableOffset : SHARC_V2_PL_TABLE_BASE;
            [loop]
            for (uint pi = 0u; pi < plCount; ++pi)
            {
                float4 pl = asfloat(sharcBuf.Load4(plBase + (pi << 4u)));
                if (pl.w > 0.0f)
                {
                    float3 diff = voxelWorldPos - pl.xyz;
                    if (dot(diff, diff) < pl.w * pl.w)
                    {
                        wantCompact = false;
                        isEmissive  = false;
                        didDedupPl  = true;
                        // Keep as normal diffuse SHaRC voxel, clearing SHARC_META_EMISSIVE & strength bits.
                        finalMeta &= ~(SHARC_META_EMISSIVE | SHARC_META_STRENGTH_MASK | SHARC_META_IN_NEE_TABLE);
                        sharcBuf.Store(resAddr + 4u, finalMeta);
                        break;
                    }
                }
            }
        }
    }

    // Compact up to cfg.emissiveTableCap (1024) bright emissive voxels into the Stage 2 NEE table.
    // Wave-coalesced slot allocation + exact bit-31 (SHARC_META_IN_NEE_TABLE) tagging for unbiased MIS!
    uint wWant   = WaveActiveCountBits(wantCompact);
    uint laneOff = WavePrefixCountBits(wantCompact);
    uint wBase   = 0u;
    if (wWant > 0u)
    {
        if (WaveIsFirstLane())
        {
            sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EMISSIVE_TABLE_RAW, wWant, wBase);
        }
        wBase = WaveReadLaneFirst(wBase);
    }

    bool didCompact = false;
    uint powerFp    = 0u;
    if (wantCompact)
    {
        uint idx = wBase + laneOff;
        if (idx < cfg.emissiveTableCap)
        {
            float3 decodedN   = hasNormal ? SharcV2DecodeNormal8(oct8Normal) : float3(0.0f, 0.0f, 1.0f);
            float3 nudgedPos  = SharcV2ApplyEmissiveNudge(voxelWorldPos, voxelSize, decodedN, hasNormal);
            float voxelRadius = SHARC_V2_VOXEL_RADIUS_SCALE * voxelSize;
            float voxelArea   = voxelSize * voxelSize;
            float dispLuma    = SharcV2Luma(resolvedRad) * cfg.expCur.y;
            float dispPower   = max(dispLuma * voxelArea, 1.0e-5f);

            SharcV2StoreEmissiveEntry(
                sharcBuf, cfg.emissiveTableOffset, idx,
                nudgedPos, voxelRadius, resolvedRad,
                oct8Normal, hasNormal, voxelLevel, dispPower);

            // Mark bit 31 (SHARC_META_IN_NEE_TABLE) in resolved.y so G applies MIS ONLY to emitters
            // actually present in the compacted table (zero energy loss even if emissive_voxels > 1024!).
            sharcBuf.Store(resAddr + 4u, finalMeta | SHARC_META_IN_NEE_TABLE);

            powerFp    = (uint)clamp(dispPower * 256.0f + 0.5f, 1.0f, 4194303.0f);
            didCompact = true;
        }
    }

    // Wave-coalesced telemetry reductions
    uint wOcc  = WaveActiveCountBits(isOccupied);
    uint wUpd  = WaveActiveCountBits(wasUpdated);
    uint wEv   = WaveActiveCountBits(wasEvicted);
    uint wEmV  = WaveActiveCountBits(isEmissive);
    uint wTab  = WaveActiveCountBits(didCompact);
    uint wDed  = WaveActiveCountBits(didDedupPl);
    uint wPow  = WaveActiveSum(powerFp);
    if (WaveIsFirstLane())
    {
        uint ig;
        if (wOcc > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_OCCUPIED,               wOcc, ig);
        if (wUpd > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_RESOLVED_UPDATED,       wUpd, ig);
        if (wEv  > 0u)
        {
            sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EVICTED,      wEv, ig);
            sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EVICTED_LAST, wEv, ig);
        }
        if (wEmV > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EMISSIVE_VOXELS,        wEmV, ig);
        if (wTab > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EMISSIVE_TABLE_COUNT,   wTab, ig);
        if (wDed > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EMISSIVE_DEDUP_PL,      wDed, ig);
        if (wPow > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EMISSIVE_TOTAL_POW_FP,  wPow, ig);
    }
}
