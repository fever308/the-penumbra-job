// Live race-free SHaRC spatial hash radiance cache for Vodka's u247 tail (HLSL SM 6.6 / HV 2021).
//
// Memory layout inside existing RWByteAddressBuffer hmCache : register(u247, space1)
// (0 extra root signature DWORDs for Opaque G 60/64 DW and SSS G 64/64 DW):
//   [0x0000_0000 .. 0x1404_0600) : Existing Vodka SPLIT_BYTES (335,808,000 B)
//   [0x1404_0600 .. 0x1404_0700) : 256 B    SHaRC stats & control header (64 x u32)
//   [0x1404_0700 .. 0x1444_0700) :   4 MiB  Write-only sample ring (131,072 x 32 B)
//   [0x1444_0700 .. 0x14C4_0700) :   8 MiB  Hash keys (2^20 x u64)
//   [0x14C4_0700 .. 0x15C4_0700) :  16 MiB  Accumulators (2^20 x 4 x u32 fixed-point RGB + count)
//   [0x15C4_0700 .. 0x1644_0700) :   8 MiB  Resolved cache (2^20 x 2 x u32: RGB9E5 + packed meta)
//   Total u247 size: SHARC_TOTAL_BYTES = 0x1644_0700 (373,556,992 B; +36 MiB + 256 B)
//
// Race-freedom invariant across the 3 GPU passes (separated by D3D12 UAVBarrier(u247)):
//   1. G (Opaque 2dc364df + SSS 940c2635):
//        - Read-only SharcQuery against Keys + Resolved (zero atomics in hash probe).
//        - Append-only 1-in-32 wave-coalesced samples to disjoint Sample Ring + ring_count.
//        - Publishes frame magic, last_epoch, exposure-adaptive fp_scale_used, cam_world_xyz once/frame.
//      --- UAVBarrier(u247) ---
//   2. SharcUpdateCS (Dispatch(2048, 1, 1), 64x1x1, root sig = b0 CBV + u0 UAV):
//        - Reads ring_count (never resets it here), drains min(ring_count, 131072) samples.
//        - Inserts/accumulates into Keys + Accum using SM 6.6 64-bit CAS + fixed-point InterlockedAdd.
//        - On brand-new key CAS winner (prevKey == 0), stores surface oct8 normal into Resolved.y[16..24].
//        - Thread 0 zeroes per-frame gauges (occupied, evicted_last, resolved_updated).
//      --- UAVBarrier(u247) ---
//   3. SharcResolveCS (Dispatch(16384, 1, 1), 64x1x1, same root sig = b0 CBV + u0 UAV):
//        - Thread 0 resets ring_count = 0 for the next frame.
//        - Merges Accum -> Resolved RGB9E5 EMA (maxAccum=16), ages stale slots, evicts stale > 16,
//          zeroes Accum in-place, and wave-reduces occupied / evicted / resolved_updated into header.
//      --- UAVBarrier(u247) ---
//
// Radiometric contract:
//   - All cached values are PRE-EXPOSURE, SCENE-LINEAR outgoing diffuse radiance L_o (exact same
//     units as Vodka's peOutgoing(), psSubstrate(), pjSecondary(), WNext(), and peFallback()).
//   - Primary pixel X diffIrr is NOT cached because G lacks primary direct sun/local lighting and
//     primary albedo multiplication; instead, G caches exact shaded Y, Z, and W surface hits.
//   - Hash keys use world-locked (cell.x, cell.y, cell.z, lodLevel) without normal bits so off-screen
//     RayQuery misses (which only have incoming ray -wi, not vertex normals) achieve high hit rates,
//     while stored oct8 surface normals in Resolved.y[16..24] reject opposite-side thin-wall leaks.

#ifndef SHARC_LIVE_HLSLI
#define SHARC_LIVE_HLSLI

#ifndef SHARC_KEY_NORMALS
#define SHARC_KEY_NORMALS 0
#endif

static const uint  SHARC_MAGIC           = 0x53485243u; // "SHRC"
static const uint  SHARC_STATS_BASE      = 0x14040600u; // 256 B header
static const uint  SHARC_RING_BASE       = 0x14040700u; // 4 MiB sample ring
static const uint  SHARC_RING_CAP        = 131072u;     // 2^17 samples x 32 B
static const uint  SHARC_KEYS_BASE       = 0x14440700u; // 8 MiB keys (2^20 x 8 B)
static const uint  SHARC_ACCUM_BASE      = 0x14C40700u; // 16 MiB accum (2^20 x 16 B)
static const uint  SHARC_RESOLVED_BASE   = 0x15C40700u; // 8 MiB resolved (2^20 x 8 B)
static const uint  SHARC_TOTAL_BYTES     = 0x16440700u; // End of u247 (256-byte aligned)

static const uint  SHARC_CAPACITY        = 1048576u;    // 2^20 entries
static const uint  SHARC_BUCKET_SIZE     = 32u;         // Bucket-aligned linear probe window
static const uint  SHARC_POS_BITS        = 17u;
static const uint  SHARC_POS_MASK        = (1u << SHARC_POS_BITS) - 1u;
static const uint  SHARC_LEVEL_BITS      = 5u;
static const uint  SHARC_LEVEL_MASK      = (1u << SHARC_LEVEL_BITS) - 1u;
static const uint  SHARC_INVALID_SLOT    = 0xffffffffu;

static const float SHARC_BASE_VOXEL_SIZE = 0.125f;      // 12.5 cm at LOD 0
static const float SHARC_LEVEL_SCALE     = 0.25f;       // LOD doubles every 4m * 2^L
static const uint  SHARC_MAX_ACCUM       = 16u;         // EMA cap (balances noise vs dynamic lag)
static const uint  SHARC_MAX_STALE       = 16u;         // Evict after 16 untouched frames
static const float SHARC_FP_CLAMP        = 8388607.0f;  // < 2^23 so 512 concurrent adds never wrap u32

// Byte offsets inside the 256-byte stats header (relative to statsOffset = 0x1404_0600)
static const uint  SHARC_STAT_MAGIC            = 0x00u; // u32: 0x53485243
static const uint  SHARC_STAT_RING_COUNT       = 0x04u; // u32: current-frame ring write cursor (reset in Resolve)
static const uint  SHARC_STAT_QUERIES          = 0x08u; // u32: cumulative SharcQuery attempts (Y + W)
static const uint  SHARC_STAT_HITS             = 0x0Cu; // u32: cumulative SharcQuery hits (y_hits + w_hits)
static const uint  SHARC_STAT_Y_HITS           = 0x10u; // u32: cumulative SharcQuery hits on Y miss (peFallback)
static const uint  SHARC_STAT_W_HITS           = 0x14u; // u32: cumulative SharcQuery hits on W miss (WNext)
static const uint  SHARC_STAT_SAMPLES_WRITTEN  = 0x18u; // u32: cumulative samples written to ring by G
static const uint  SHARC_STAT_RING_OVERFLOWS   = 0x1Cu; // u32: cumulative samples dropped (ring full)
static const uint  SHARC_STAT_INSERTS          = 0x20u; // u32: cumulative samples accumulated in hash table
static const uint  SHARC_STAT_DROPS            = 0x24u; // u32: cumulative samples dropped (bucket full)
static const uint  SHARC_STAT_OVERFLOWS        = 0x28u; // u32: cumulative fixed-point clamps / invalid samples
static const uint  SHARC_STAT_OCCUPIED         = 0x2Cu; // u32: exact live occupied hash slots (latest Resolve)
static const uint  SHARC_STAT_EVICTED          = 0x30u; // u32: cumulative evicted stale slots
static const uint  SHARC_STAT_LAST_EPOCH       = 0x34u; // u32: last processed hmEpoch
static const uint  SHARC_STAT_FP_SCALE_USED    = 0x38u; // f32 bits: exposure-adaptive fpScale
static const uint  SHARC_STAT_NEW_KEYS         = 0x3Cu; // u32: cumulative brand-new voxel keys inserted
static const uint  SHARC_STAT_Y_SAMPLES        = 0x40u; // u32: cumulative Y-hit samples appended to ring
static const uint  SHARC_STAT_Z_SAMPLES        = 0x44u; // u32: cumulative Z-hit samples appended to ring
static const uint  SHARC_STAT_W_SAMPLES        = 0x48u; // u32: cumulative W-hit samples appended to ring
static const uint  SHARC_STAT_EVICTED_LAST     = 0x4Cu; // u32: evictions in latest Resolve frame
static const uint  SHARC_STAT_RESOLVED_UPDATED = 0x50u; // u32: slots updated in latest Resolve frame
static const uint  SHARC_STAT_LAST_RING_COUNT  = 0x54u; // u32: ring_count seen by latest Update pass
static const uint  SHARC_STAT_CAM_WORLD_X      = 0x58u; // f32 bits: camera world X published by G
static const uint  SHARC_STAT_CAM_WORLD_Y      = 0x5Cu; // f32 bits: camera world Y published by G
static const uint  SHARC_STAT_CAM_WORLD_Z      = 0x60u; // f32 bits: camera world Z published by G

// Host CBV flag bits (SharcCB.flags)
static const uint  SHARC_CB_USE_HOST_CAM       = 1u << 0u;
static const uint  SHARC_CB_USE_HOST_FPSCALE   = 1u << 1u;
static const uint  SHARC_CB_CLEAR_ALL          = 1u << 2u;

struct SharcLiveConfig
{
    uint   statsOffset;
    uint   ringOffset;
    uint   ringCapacity;
    uint   keysOffset;
    uint   accumOffset;
    uint   resolvedOffset;
    uint   capacity;
    float  baseVoxelSize;
    float  levelScale;
    float  fpScale;
    float  invFpScale;
    uint   maxAccumFrames;
    uint   maxStaleFrames;
    float3 cameraWorldPos;
    uint   epoch;
};

uint SharcLiveEncodeNormal8(float3 n)
{
    float denom = abs(n.x) + abs(n.y) + abs(n.z);
    float3 p = (denom > 1.0e-7f) ? (n / denom) : float3(0.0f, 0.0f, 1.0f);
    float2 oct = p.xy;
    if (p.z < 0.0f)
    {
        oct = (1.0f - abs(p.yx)) * select(p.xy >= 0.0f, 1.0f, -1.0f);
    }
    float2 u = saturate(oct * 0.5f + 0.5f);
    uint2 q = min(uint2(floor(u * 15.0f + 0.5f)), uint2(15u, 15u));
    return q.x | (q.y << 4u);
}

float3 SharcLiveDecodeNormal8(uint oct8)
{
    float2 u = float2(oct8 & 15u, (oct8 >> 4u) & 15u) * (1.0f / 15.0f);
    float2 e = u * 2.0f - 1.0f;
    float nz = 1.0f - abs(e.x) - abs(e.y);
    float t = saturate(-nz);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, nz));
}

uint SharcLivePackRGB9E5(float3 rgb)
{
    float3 c = min(max(rgb, 0.0f), 65408.0f);
    float maxC = max(1.52587891e-05f, max(c.x, max(c.y, c.z)));
    uint e = (asuint(maxC) + 125845504u) & 2139095040u;
    float bias = asfloat(e);
    uint r = asuint(bias + c.x) & 511u;
    uint g = asuint(bias + c.y);
    uint b = asuint(bias + c.z);
    return ((e << 4u) + 268435456u) | (b << 18u) | (g << 9u) | r;
}

float3 SharcLiveUnpackRGB9E5(uint packed)
{
    int expBits = (int)(packed >> 27u) - 24;
    float scale = exp2((float)expBits);
    float3 mant = float3(
        (float)(packed & 511u),
        (float)((packed >> 9u) & 511u),
        (float)((packed >> 18u) & 511u));
    return mant * scale;
}

uint SharcLiveGetGridLevel(float3 worldPos, SharcLiveConfig cfg)
{
    float dist = length(worldPos - cfg.cameraWorldPos);
    float scaled = max(dist * cfg.levelScale, 1.0f);
    uint level = (uint)floor(log2(scaled));
    return min(level, SHARC_LEVEL_MASK);
}

uint64_t SharcLiveComputeKey64(float3 worldPos, uint oct8Normal, SharcLiveConfig cfg)
{
    uint level = SharcLiveGetGridLevel(worldPos, cfg);
    float voxelSize = cfg.baseVoxelSize * exp2((float)level);
    int3 cell = int3(floor(worldPos / voxelSize));

    uint64_t xBits = (uint64_t)((uint)cell.x & SHARC_POS_MASK);
    uint64_t yBits = (uint64_t)((uint)cell.y & SHARC_POS_MASK);
    uint64_t zBits = (uint64_t)((uint)cell.z & SHARC_POS_MASK);
    uint64_t lBits = (uint64_t)(level & SHARC_LEVEL_MASK);
#if SHARC_KEY_NORMALS
    uint64_t nBits = (uint64_t)(oct8Normal & 255u);
#else
    uint64_t nBits = 0ull;
#endif

    uint64_t key = xBits
                 | (yBits << 17ull)
                 | (zBits << 34ull)
                 | (lBits << 51ull)
                 | (nBits << 56ull);
    return (key == 0ull) ? 1ull : key;
}

uint SharcLiveHashKeyToSlot(uint64_t key, uint capacity)
{
    uint64_t h = key;
    h ^= h >> 30ull;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27ull;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31ull;
    return (uint)(h & (uint64_t)(capacity - 1u));
}

// Pure read-only lookup (zero atomics). Safe during concurrent Opaque G + SSS G.
uint SharcLiveFindSlot(RWByteAddressBuffer buf, SharcLiveConfig cfg, uint64_t key)
{
    uint baseSlot = SharcLiveHashKeyToSlot(key, cfg.capacity) & ~(SHARC_BUCKET_SIZE - 1u);
    [loop]
    for (uint i = 0u; i < SHARC_BUCKET_SIZE; ++i)
    {
        uint slot = baseSlot + i;
        uint64_t stored = buf.Load<uint64_t>(cfg.keysOffset + (slot << 3u));
        if (stored == key)
            return slot;
        if (stored == 0ull)
            return SHARC_INVALID_SLOT;
    }
    return SHARC_INVALID_SLOT;
}

// Lock-free SM 6.6 64-bit CAS insert/lookup (called ONLY in SharcUpdateCS after UAVBarrier).
uint SharcLiveFindOrInsertSlot(RWByteAddressBuffer buf, SharcLiveConfig cfg, uint64_t key, out bool isNewKey)
{
    isNewKey = false;
    uint baseSlot = SharcLiveHashKeyToSlot(key, cfg.capacity) & ~(SHARC_BUCKET_SIZE - 1u);
    [loop]
    for (uint i = 0u; i < SHARC_BUCKET_SIZE; ++i)
    {
        uint slot = baseSlot + i;
        uint addr = cfg.keysOffset + (slot << 3u);
        uint64_t prevKey;
        buf.InterlockedCompareExchange64(addr, 0ull, key, prevKey);
        if (prevKey == 0ull)
        {
            isNewKey = true;
            return slot;
        }
        if (prevKey == key)
            return slot;
    }
    return SHARC_INVALID_SLOT;
}

// Read-only query with stored oct8 surface-normal backface guard.
// Resolved.y layout: bits 0..7 = sampleCount, bits 8..15 = staleFrames,
//                    bits 16..23 = oct8Normal, bit 24 = hasNormal.
bool SharcLiveQuery(RWByteAddressBuffer buf, SharcLiveConfig cfg,
                    float3 worldPos, float3 queryDir, bool hasExactNormal,
                    out float3 radiance, out uint sampleCount)
{
    radiance = 0.0f;
    sampleCount = 0u;
    if (!all(isfinite(worldPos)) || !all(isfinite(queryDir)))
        return false;

    uint oct8 = SharcLiveEncodeNormal8(queryDir);
    uint64_t key = SharcLiveComputeKey64(worldPos, oct8, cfg);
    uint slot = SharcLiveFindSlot(buf, cfg, key);
    if (slot == SHARC_INVALID_SLOT)
        return false;

    uint2 raw = buf.Load2(cfg.resolvedOffset + (slot << 3u));
    sampleCount = raw.y & 0xffu;
    if (sampleCount == 0u)
        return false;

    if ((raw.y & (1u << 24u)) != 0u)
    {
        float3 storedN = SharcLiveDecodeNormal8((raw.y >> 16u) & 255u);
        float minDot = hasExactNormal ? 0.25f : -0.15f;
        if (dot(storedN, queryDir) < minDot)
            return false;
    }

    radiance = SharcLiveUnpackRGB9E5(raw.x);
    return all(isfinite(radiance)) && all(radiance >= 0.0f);
}

// Per-slot resolve pass (called ONLY in SharcResolveCS after UAVBarrier).
void SharcLiveResolveSlot(RWByteAddressBuffer buf, SharcLiveConfig cfg, uint slot,
                          out bool isOccupied, out bool wasUpdated, out bool wasEvicted)
{
    isOccupied = false;
    wasUpdated = false;
    wasEvicted = false;
    if (slot >= cfg.capacity)
        return;

    uint keyAddr = cfg.keysOffset + (slot << 3u);
    uint64_t key = buf.Load<uint64_t>(keyAddr);
    if (key == 0ull)
        return;

    uint accAddr = cfg.accumOffset + (slot << 4u);
    uint4 acc = buf.Load4(accAddr);
    if (any(acc != 0u))
    {
        buf.Store4(accAddr, uint4(0u, 0u, 0u, 0u));
    }

    uint resAddr = cfg.resolvedOffset + (slot << 3u);
    uint2 prevRaw = buf.Load2(resAddr);
    float3 prevRad = SharcLiveUnpackRGB9E5(prevRaw.x);
    uint prevSamples = prevRaw.y & 0xffu;
    uint staleFrames = (prevRaw.y >> 8u) & 0xffu;
    uint normalBits  = prevRaw.y & 0xffff0000u;

    if (acc.w > 0u)
    {
        float3 newRad = (float3(acc.xyz) * cfg.invFpScale) / (float)acc.w;
        uint maxAcc = max(cfg.maxAccumFrames, 1u);
        uint totalSamples = min(prevSamples + acc.w, min(maxAcc, 255u));
        float alpha = clamp((float)acc.w / (float)max(totalSamples, acc.w),
                            1.0f / (float)maxAcc, 1.0f);
        float3 blended = (prevSamples == 0u) ? newRad : lerp(prevRad, newRad, alpha);
        if (!all(isfinite(blended)) || any(blended < 0.0f))
            blended = 0.0f;

        uint packedMeta = (totalSamples & 0xffu) | normalBits; // staleFrames = 0
        buf.Store2(resAddr, uint2(SharcLivePackRGB9E5(blended), packedMeta));
        isOccupied = true;
        wasUpdated = true;
    }
    else
    {
        staleFrames += 1u;
        if (staleFrames > cfg.maxStaleFrames)
        {
            buf.Store<uint64_t>(keyAddr, 0ull);
            buf.Store2(resAddr, uint2(0u, 0u));
            wasEvicted = true;
        }
        else
        {
            uint packedMeta = (prevSamples & 0xffu) | (min(staleFrames, 255u) << 8u) | normalBits;
            buf.Store(resAddr + 4u, packedMeta);
            isOccupied = true;
        }
    }
}

#endif // SHARC_LIVE_HLSLI
