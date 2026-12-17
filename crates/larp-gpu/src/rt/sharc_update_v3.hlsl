// SHaRC v3 Update compute shader (drains widened 524,288-entry ring of G + screen/emissive samples).
// Root signature (shared with SharcResolveCS, 2 parameters = 4 root DWORDs):
//   Param 0: Root CBV  b0, space0  (SharcV2CB, 96 bytes / 24 DWORDs, 256-byte aligned GPU VA)
//   Param 1: Root UAV  u0, space0  (RWByteAddressBuffer pointing to u247 GPU VA)
//
// Dispatch dimensions (ringCapacity = 524,288):
//   SharcUpdateCS : Dispatch(8192, 1, 1)  [numthreads(64, 1, 1)]
//   UAVBarrier(u247)
//   SharcResolveCS: Dispatch(16384, 1, 1) [numthreads(64, 1, 1)]

// v3 changes over sharc_update_v2.hlsl (root signature, CB layout and dispatch unchanged):
//   - Keys come from SharcV3SelectInsertKey: 6-face normal key for ordinary cells, position-only key for
//     emissive samples and for cells owned by an emissive voxel (exact v2 key when SHARC_KEY_NORMALS == 0).
//   - Thread 0 also zeroes the per-frame gauge SHARC_STAT_RESOLVE_SKIPPED_WAVES before SharcResolveCS.

#include "sharc_v3.hlsli"

cbuffer SharcV2CB : register(b0, space0)
{
    uint   cbStatsOffset;         // +0x00: 0x14040600 (512 B stats & camera header)
    uint   cbRingOffset;          // +0x04: 0x14040800 (16 MiB widened sample ring)
    uint   cbRingCapacity;        // +0x08: 524288
    uint   cbKeysOffset;          // +0x0C: 0x15040800 (8 MiB hash keys)

    uint   cbAccumOffset;         // +0x10: 0x15840800 (16 MiB accumulators)
    uint   cbResolvedOffset;      // +0x14: 0x16840800 (8 MiB resolved cache)
    uint   cbCapacity;            // +0x18: 1048576 (power of two)
    uint   cbFlags;               // +0x1C: bit0=useHostCam, bit1=useHostFpScale, bit2=clearAll (bits 3..6 are Resolve-only)

    float  cbBaseVoxelSize;       // +0x20: 0.125f
    float  cbLevelScale;          // +0x24: 0.25f
    float  cbFpScale;             // +0x28: host override if bit1 set, else auto from stats header
    uint   cbMaxAccumFrames;      // +0x2C: 16

    float3 cbCameraWorldPos;      // +0x30..+0x38: host override if bit0 set, else auto from stats header
    uint   cbMaxStaleFrames;      // +0x3C: 16

    uint   cbEpoch;               // +0x40: current hmEpoch (0 = keep header epoch)
    uint   cbEmissiveTableOffset; // +0x44: 0x17040800 (32 KiB emissive NEE table)
    uint   cbEmissiveTableCap;    // +0x48: 1024
    float  cbEmissiveMinDispLuma; // +0x4C: 1.5f (display-exposed luma threshold for NEE table)

    uint4  cbPad;                 // +0x50..+0x5F: reserved (0)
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

SharcV2Config BuildUpdateConfig()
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
    cfg.emissiveMinDispLuma = (isfinite(cbEmissiveMinDispLuma) && cbEmissiveMinDispLuma > 0.0f) ? cbEmissiveMinDispLuma : SHARC_V2_EMISSIVE_MIN_DISP;
    cfg.cameraWorldPos      = ResolveEffectiveCamera();
    cfg.expCur              = float2(1.0f, 1.0f);
    cfg.epoch               = cbEpoch;
    return cfg;
}

[numthreads(64, 1, 1)]
void SharcUpdateCS(uint3 dt : SV_DispatchThreadID)
{
    SharcV2Config cfg = BuildUpdateConfig();
    uint ringCount = sharcBuf.Load(cfg.statsOffset + SHARC_STAT_RING_COUNT);

    // Thread 0 prepares all per-frame Resolve gauges BEFORE UAVBarrier -> SharcResolveCS (100% race-free!).
    // Never mutates ring_count here (all other Update threads read ring_count).
    if (dt.x == 0u)
    {
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_MAGIC,                  SHARC_V2_MAGIC);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_VERSION,                SHARC_V2_VERSION);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_LAST_RING_COUNT,        ringCount);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_OCCUPIED,               0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_EVICTED_LAST,           0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_RESOLVED_UPDATED,       0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_EMISSIVE_VOXELS,        0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_EMISSIVE_TABLE_COUNT,   0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_EMISSIVE_TABLE_RAW,     0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_EMISSIVE_TOTAL_POW_FP,  0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_EMISSIVE_DEDUP_PL,      0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_RESOLVE_SKIPPED_WAVES,  0u);
        if (cbEpoch != 0u)
        {
            sharcBuf.Store(cfg.statsOffset + SHARC_STAT_LAST_EPOCH, cbEpoch);
        }
        if ((cbFlags & SHARC_CB_USE_HOST_FPSCALE) != 0u)
        {
            sharcBuf.Store(cfg.statsOffset + SHARC_STAT_FP_SCALE_USED, asuint(cfg.fpScale));
        }
        if (ringCount > cfg.ringCapacity)
        {
            uint ig;
            sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_RING_OVERFLOWS, ringCount - cfg.ringCapacity, ig);
        }
    }

    uint count = min(ringCount, cfg.ringCapacity);
    bool didInsert   = false;
    bool didNewKey   = false;
    bool didDrop     = false;
    bool didOverflow = false;
    bool didNormRef  = false;

    if (dt.x < count && (cbFlags & SHARC_CB_CLEAR_ALL) == 0u)
    {
        uint src = cfg.ringOffset + (dt.x << 5u);
        uint4 s0 = sharcBuf.Load4(src);
        uint4 s1 = sharcBuf.Load4(src + 16u);
        float3 worldPos = asfloat(s0.xyz);
        uint   oct8     = s0.w & 255u;
        bool   isEmiss    = ((s0.w & SHARC_SAMPLE_EMISSIVE) != 0u);
        bool   fromScreen = ((s0.w & SHARC_SAMPLE_FROM_SCREEN) != 0u);
        float3 radiance   = asfloat(s1.xyz);

        if (all(isfinite(worldPos)) && all(isfinite(radiance)) && all(radiance >= 0.0f))
        {
            uint64_t key = SharcV3SelectInsertKey(sharcBuf, cfg, worldPos, oct8, isEmiss);
            bool isNewKey = false;
            uint slot = SharcV2FindOrInsertSlot(sharcBuf, cfg, key, isNewKey);
            if (slot != SHARC_V2_INVALID_SLOT)
            {
                if (isNewKey)
                    didNewKey = true;
                didNormRef = SharcV2RefreshSlotNormal(sharcBuf, cfg, slot, oct8, isNewKey, fromScreen);

                float3 scaled = radiance * cfg.fpScale + 0.5f;
                if (any(scaled > SHARC_V2_FP_CLAMP))
                {
                    didOverflow = true;
                }
                uint3 fp = uint3(clamp(scaled, 0.0f, SHARC_V2_FP_CLAMP));
                uint accAddr = cfg.accumOffset + (slot << 4u);
                // Pack total sample count in low 16 bits and emissive sample count in high 16 bits.
                uint wInc = 1u | (isEmiss ? 0x10000u : 0u);
                uint ig;
                sharcBuf.InterlockedAdd(accAddr + 0u,  fp.x, ig);
                sharcBuf.InterlockedAdd(accAddr + 4u,  fp.y, ig);
                sharcBuf.InterlockedAdd(accAddr + 8u,  fp.z, ig);
                sharcBuf.InterlockedAdd(accAddr + 12u, wInc, ig);
                didInsert = true;
            }
            else
            {
                didDrop = true;
            }
        }
        else
        {
            didOverflow = true;
        }
    }

    // Wave-coalesced stats updates
    uint wIns = WaveActiveCountBits(didInsert);
    uint wNew = WaveActiveCountBits(didNewKey);
    uint wDrp = WaveActiveCountBits(didDrop);
    uint wOvf = WaveActiveCountBits(didOverflow);
    uint wNrm = WaveActiveCountBits(didNormRef);
    if (WaveIsFirstLane())
    {
        uint ig;
        if (wIns > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_INSERTS,          wIns, ig);
        if (wNew > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_NEW_KEYS,         wNew, ig);
        if (wDrp > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_DROPS,            wDrp, ig);
        if (wOvf > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_OVERFLOWS,        wOvf, ig);
        if (wNrm > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_NORMAL_REFRESHED, wNrm, ig);
    }
}
