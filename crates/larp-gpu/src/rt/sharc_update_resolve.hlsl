// Production live SHaRC Update & Resolve compute shaders for Vodka u247 tail.
// Root signature (shared by both PSOs, 2 parameters total = 4 root DWORDs):
//   Param 0: Root CBV  b0, space0  (SharcCB, 80 bytes / 20 DWORDs, 256-byte aligned GPU VA)
//   Param 1: Root UAV  u0, space0  (RWByteAddressBuffer pointing to u247 GPU VA)
//
// Dispatch dimensions (for default capacity = 2^20 = 1,048,576, ringCapacity = 2^17 = 131,072):
//   SharcUpdateCS  : Dispatch(2048,  1, 1)  [numthreads(64, 1, 1)]
//   UAVBarrier(u247)
//   SharcResolveCS : Dispatch(16384, 1, 1)  [numthreads(64, 1, 1)]
//   UAVBarrier(u247)

#include "sharc_live.hlsli"

cbuffer SharcCB : register(b0, space0)
{
    uint   cbStatsOffset;    // +0x00: 0x14040600 (256 B stats & control header)
    uint   cbRingOffset;     // +0x04: 0x14040700 (4 MiB sample ring)
    uint   cbRingCapacity;   // +0x08: 131072
    uint   cbKeysOffset;     // +0x0C: 0x14440700 (8 MiB keys)

    uint   cbAccumOffset;    // +0x10: 0x14C40700 (16 MiB accumulators)
    uint   cbResolvedOffset; // +0x14: 0x15C40700 (8 MiB resolved RGB9E5 + meta)
    uint   cbCapacity;       // +0x18: 1048576 (power of two)
    uint   cbFlags;          // +0x1C: bit0=useHostCam, bit1=useHostFpScale, bit2=clearAll

    float  cbBaseVoxelSize;  // +0x20: 0.125f
    float  cbLevelScale;     // +0x24: 0.25f
    float  cbFpScale;        // +0x28: host override if bit1 set, else auto from stats header
    uint   cbMaxAccumFrames; // +0x2C: 16

    float3 cbCameraWorldPos; // +0x30..+0x38: host override if bit0 set, else auto from stats header
    uint   cbMaxStaleFrames; // +0x3C: 16

    uint   cbEpoch;          // +0x40: current hmEpoch (0 = keep header epoch)
    uint3  cbPad;            // +0x44..+0x4C: reserved (0)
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

SharcLiveConfig BuildLiveConfig(bool needCam)
{
    SharcLiveConfig cfg;
    cfg.statsOffset    = cbStatsOffset;
    cfg.ringOffset     = cbRingOffset;
    cfg.ringCapacity   = cbRingCapacity;
    cfg.keysOffset     = cbKeysOffset;
    cfg.accumOffset    = cbAccumOffset;
    cfg.resolvedOffset = cbResolvedOffset;
    cfg.capacity       = cbCapacity;
    cfg.baseVoxelSize  = (isfinite(cbBaseVoxelSize) && cbBaseVoxelSize > 0.0f) ? cbBaseVoxelSize : SHARC_BASE_VOXEL_SIZE;
    cfg.levelScale     = (isfinite(cbLevelScale) && cbLevelScale > 0.0f) ? cbLevelScale : SHARC_LEVEL_SCALE;
    cfg.fpScale        = ResolveEffectiveFpScale();
    cfg.invFpScale     = 1.0f / cfg.fpScale;
    cfg.maxAccumFrames = (cbMaxAccumFrames > 0u) ? cbMaxAccumFrames : SHARC_MAX_ACCUM;
    cfg.maxStaleFrames = (cbMaxStaleFrames > 0u) ? cbMaxStaleFrames : SHARC_MAX_STALE;
    cfg.cameraWorldPos = needCam ? ResolveEffectiveCamera() : float3(0.0f, 0.0f, 0.0f);
    cfg.epoch          = cbEpoch;
    return cfg;
}

// ---------------------------------------------------------------------------
// Pass 1: Drain the write-only sample ring into Keys + Accum (race-free!)
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void SharcUpdateCS(uint3 dt : SV_DispatchThreadID)
{
    SharcLiveConfig cfg = BuildLiveConfig(true);
    uint ringCount = sharcBuf.Load(cfg.statsOffset + SHARC_STAT_RING_COUNT);

    // Thread 0 prepares per-frame Resolve gauges and records ring telemetry.
    // Never mutates ring_count here (all other threads read ring_count).
    if (dt.x == 0u)
    {
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_MAGIC, SHARC_MAGIC);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_LAST_RING_COUNT, ringCount);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_OCCUPIED, 0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_EVICTED_LAST, 0u);
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_RESOLVED_UPDATED, 0u);
        if (cbEpoch != 0u)
        {
            sharcBuf.Store(cfg.statsOffset + SHARC_STAT_LAST_EPOCH, cbEpoch);
        }
        if ((cbFlags & SHARC_CB_USE_HOST_FPSCALE) != 0u)
        {
            // Safe: when bit1 is set, no thread reads SHARC_STAT_FP_SCALE_USED.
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

    if (dt.x < count && (cbFlags & SHARC_CB_CLEAR_ALL) == 0u)
    {
        uint src = cfg.ringOffset + (dt.x << 5u);
        uint4 s0 = sharcBuf.Load4(src);
        uint4 s1 = sharcBuf.Load4(src + 16u);
        float3 worldPos = asfloat(s0.xyz);
        uint   oct8     = s0.w & 255u;
        float3 radiance = asfloat(s1.xyz);

        if (all(isfinite(worldPos)) && all(isfinite(radiance)) && all(radiance >= 0.0f))
        {
            uint64_t key = SharcLiveComputeKey64(worldPos, oct8, cfg);
            bool isNewKey = false;
            uint slot = SharcLiveFindOrInsertSlot(sharcBuf, cfg, key, isNewKey);
            if (slot != SHARC_INVALID_SLOT)
            {
                if (isNewKey)
                {
                    // Only the unique CAS winner writes the initial normal meta; sampleCount stays 0 until Resolve.
                    uint resMetaAddr = cfg.resolvedOffset + (slot << 3u) + 4u;
                    sharcBuf.Store(resMetaAddr, (oct8 << 16u) | (1u << 24u));
                    didNewKey = true;
                }
                float3 scaled = radiance * cfg.fpScale + 0.5f;
                if (any(scaled > SHARC_FP_CLAMP))
                {
                    didOverflow = true;
                }
                uint3 fp = uint3(clamp(scaled, 0.0f, SHARC_FP_CLAMP));
                uint accAddr = cfg.accumOffset + (slot << 4u);
                uint ig;
                sharcBuf.InterlockedAdd(accAddr + 0u,  fp.x, ig);
                sharcBuf.InterlockedAdd(accAddr + 4u,  fp.y, ig);
                sharcBuf.InterlockedAdd(accAddr + 8u,  fp.z, ig);
                sharcBuf.InterlockedAdd(accAddr + 12u, 1u,   ig);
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

    // Wave-coalesced stats updates (uniform wave execution).
    uint wIns = WaveActiveCountBits(didInsert);
    uint wNew = WaveActiveCountBits(didNewKey);
    uint wDrp = WaveActiveCountBits(didDrop);
    uint wOvf = WaveActiveCountBits(didOverflow);
    if (WaveIsFirstLane())
    {
        uint ig;
        if (wIns > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_INSERTS,   wIns, ig);
        if (wNew > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_NEW_KEYS,  wNew, ig);
        if (wDrp > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_DROPS,     wDrp, ig);
        if (wOvf > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_OVERFLOWS, wOvf, ig);
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Resolve Accum -> Resolved EMA, age/evict stale slots, reset ring_count
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void SharcResolveCS(uint3 dt : SV_DispatchThreadID)
{
    SharcLiveConfig cfg = BuildLiveConfig(false);

    // Safe to reset ring_count here: SharcUpdateCS finished before UAVBarrier(u247).
    if (dt.x == 0u)
    {
        sharcBuf.Store(cfg.statsOffset + SHARC_STAT_MAGIC, SHARC_MAGIC);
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
        if (dt.x == 0u)
        {
            [unroll]
            for (uint off = 4u; off < 256u; off += 4u)
            {
                sharcBuf.Store(cfg.statsOffset + off, 0u);
            }
        }
        return;
    }

    bool isOccupied = false;
    bool wasUpdated = false;
    bool wasEvicted = false;
    SharcLiveResolveSlot(sharcBuf, cfg, dt.x, isOccupied, wasUpdated, wasEvicted);

    uint wOcc = WaveActiveCountBits(isOccupied);
    uint wUpd = WaveActiveCountBits(wasUpdated);
    uint wEv  = WaveActiveCountBits(wasEvicted);
    if (WaveIsFirstLane())
    {
        uint ig;
        if (wOcc > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_OCCUPIED,         wOcc, ig);
        if (wUpd > 0u) sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_RESOLVED_UPDATED, wUpd, ig);
        if (wEv  > 0u)
        {
            sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EVICTED,      wEv, ig);
            sharcBuf.InterlockedAdd(cfg.statsOffset + SHARC_STAT_EVICTED_LAST, wEv, ig);
        }
    }
}
