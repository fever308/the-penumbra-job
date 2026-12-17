// ============================================================================
// HybridShift v2 Canonical u247 Layout & Feature-Bit Contract
// ============================================================================
// Byte-identical to `larp-pt-contract::layout::sharc_v2_hybridshift()`
// (`pt-mod-vodka/crates/larp-pt-contract/src/layout.rs`):
//
//   u247 (RWByteAddressBuffer hmCache) disjoint layout (all 256-byte aligned):
//     [0x0000_0000 .. 0x1404_0600) : SPLIT_BYTES (320.25 MiB)
//     [0x1404_0600 .. 0x1704_9800) : SHaRC v2 + Emissive NEE + plRecords table
//     [0x1704_9800 .. 0x1B44_E600) : HybridShift v2 (71,323,136 B = 0x0440_4E00)
//
//   hmArgs.y canonical collision-free feature-bit registry:
//     bit 11 (0x0000_0800u) : HS_ARM                  (HybridShift v2)
//     bit 12 (0x0000_1000u) : NO_PROBE_FALLBACK
//     bit 13 (0x0000_2000u) : SHARC_EMISSIVE_NEE      (NEVER reused by HS!)
//     bit 14 (0x0000_4000u) : SHARC_ARM
//     bit 15 (0x0000_8000u) : PT_PICTURE
//     bit 16 (0x0001_0000u) : DIRECT_CHAR_ONLY_LIGHTS
//
// Zero new descriptors or root DWORDs added to G (2dc364df 60/64 DW, 940c2635 64/64 DW).
// ============================================================================

#ifndef PT_HYBRID_SHIFT_V2_LAYOUT_HLSLI
#define PT_HYBRID_SHIFT_V2_LAYOUT_HLSLI

// Preprocessor canonical constants for compile-time static assertions.
#define HS_V2_SHARC_END_DEF           0x17049800u
#define HS_V2_BASE_U247_DEF           0x17049800u
#define HS_V2_OFF_STATS_DEF           0x00000000u
#define HS_V2_SIZE_STATS_DEF          0x00000100u
#define HS_V2_OFF_MATCH_STATS_DEF     0x00000100u
#define HS_V2_SIZE_MATCH_STATS_DEF    0x00000100u
#define HS_V2_OFF_CAM_RING_DEF        0x00000200u
#define HS_V2_SIZE_CAM_RING_DEF       0x00000400u
#define HS_V2_OFF_PL_RAW_DEF          0x00000600u
#define HS_V2_SIZE_PL_RAW_DEF         0x00040000u
#define HS_V2_OFF_PL_FP_DEF           0x00040600u
#define HS_V2_SIZE_PL_FP_DEF          0x00008000u
#define HS_V2_OFF_PL_MAP_DEF          0x00048600u
#define HS_V2_SIZE_PL_MAP_DEF         0x00000800u
#define HS_V2_OFF_TILE_META_DEF       0x00048E00u
#define HS_V2_SIZE_TILE_META_DEF      0x003FC000u
#define HS_V2_OFF_RESERVOIRS_DEF      0x00444E00u
#define HS_V2_SIZE_RESERVOIRS_DEF     0x03FC0000u
#define HS_V2_TOTAL_BYTES_DEF         0x04404E00u
#define HS_V2_U247_END_DEF            (HS_V2_BASE_U247_DEF + HS_V2_TOTAL_BYTES_DEF)

#define HS_V2_ARM_BIT_INDEX_DEF       11u
#define HS_V2_ARM_BIT_DEF             (1u << HS_V2_ARM_BIT_INDEX_DEF)
#define HS_V2_OTHER_FEATURE_BITS_DEF  (0x00001000u | 0x00002000u | 0x00004000u | 0x00008000u | 0x00010000u)

// Compile-time static assertions enforcing canonical larp-pt-contract ABI.
#if (HS_V2_BASE_U247_DEF != 0x17049800u) || (HS_V2_BASE_U247_DEF < HS_V2_SHARC_END_DEF)
#error HybridShift v2 HS_BASE_U247 must equal canonical SHARC_V2_TOTAL_BYTES (0x17049800u)
#endif
#if ((HS_V2_BASE_U247_DEF & 0xFFu) != 0u) || ((HS_V2_TOTAL_BYTES_DEF & 0xFFu) != 0u)
#error HybridShift v2 base and total size must be 256-byte aligned
#endif
#if (HS_V2_U247_END_DEF != 0x1B44E600u)
#error HybridShift v2 HS_U247_END must equal 0x1B44E600u
#endif
#if ((HS_V2_OFF_STATS_DEF + HS_V2_SIZE_STATS_DEF) != HS_V2_OFF_MATCH_STATS_DEF) \
 || ((HS_V2_OFF_MATCH_STATS_DEF + HS_V2_SIZE_MATCH_STATS_DEF) != HS_V2_OFF_CAM_RING_DEF) \
 || ((HS_V2_OFF_CAM_RING_DEF + HS_V2_SIZE_CAM_RING_DEF) != HS_V2_OFF_PL_RAW_DEF) \
 || ((HS_V2_OFF_PL_RAW_DEF + HS_V2_SIZE_PL_RAW_DEF) != HS_V2_OFF_PL_FP_DEF) \
 || ((HS_V2_OFF_PL_FP_DEF + HS_V2_SIZE_PL_FP_DEF) != HS_V2_OFF_PL_MAP_DEF) \
 || ((HS_V2_OFF_PL_MAP_DEF + HS_V2_SIZE_PL_MAP_DEF) != HS_V2_OFF_TILE_META_DEF) \
 || ((HS_V2_OFF_TILE_META_DEF + HS_V2_SIZE_TILE_META_DEF) != HS_V2_OFF_RESERVOIRS_DEF) \
 || ((HS_V2_OFF_RESERVOIRS_DEF + HS_V2_SIZE_RESERVOIRS_DEF) != HS_V2_TOTAL_BYTES_DEF)
#error HybridShift v2 sub-regions must be contiguous and match HS_RELATIVE
#endif
#if (HS_V2_ARM_BIT_DEF != 0x00000800u) || ((HS_V2_ARM_BIT_DEF & HS_V2_OTHER_FEATURE_BITS_DEF) != 0u)
#error HybridShift v2 HS_ARM_BIT must be bit 11 (0x0800u), disjoint from SHaRC/PT feature bits
#endif

// Canonical u247 tail base & end (strictly disjoint from SHaRC v2/v3).
static const uint HS_SHARC_V2_END       = HS_V2_SHARC_END_DEF;     // 0x17049800u
static const uint HS_BASE_U247          = HS_V2_BASE_U247_DEF;     // 0x17049800u
static const uint HS_TOTAL_BYTES        = HS_V2_TOTAL_BYTES_DEF;   // 0x04404E00u (71,323,136 B)
static const uint HS_U247_END           = HS_V2_U247_END_DEF;      // 0x1B44E600u (457,500,160 B)

// Canonical collision-free arm bit in hmArgs.y (bit 11 = 0x0800u).
static const uint HS_ARM_BIT_INDEX      = HS_V2_ARM_BIT_INDEX_DEF; // 11u
static const uint HS_ARM_BIT            = HS_V2_ARM_BIT_DEF;       // 0x00000800u

// HybridShift v2 magic signatures (distinct from legacy colliding v1 'PHS1'/'PLM1').
static const uint HS_MAGIC_SHIFT        = 0x32534850u; // 'PHS2'
static const uint HS_MAGIC_MATCH        = 0x324D4C50u; // 'PLM2'
static const uint HS_MAGIC_CAM          = 0x32435348u; // 'HSC2'
static const uint HS_MAGIC_SNAP         = 0x32534C50u; // 'PLS2'
static const uint HS_MAGIC_G_METER      = 0x324D5348u; // 'HSM2' (| lane in G ping counters)

// Special sun light ID (disjoint from real plRecords local IDs 0..247).
static const uint  HS_SUN_LIGHT_ID      = 0x01000001u;
static const float HS_DISTANT_LIGHT_DIST = 10000.0f;

// Half-res 2x2 tile grid (exact multiples of PT_RES_BLOCK_SIZE = 16).
static const uint HS_FULL_W             = 1920u;
static const uint HS_FULL_H             = 1088u;
static const uint HS_TILE_W             = 960u;
static const uint HS_TILE_H             = 544u;
static const uint HS_BLOCK_SIZE         = 16u;
static const uint HS_BLOCKS_X           = 60u;         // 960 / 16
static const uint HS_BLOCKS_Y           = 34u;         // 544 / 16
static const uint HS_BLOCK_ROW_PITCH    = 15360u;      // 60 * 256
static const uint HS_ARRAY_PITCH        = 522240u;     // 60 * 34 * 256 = 960 * 544
static const uint HS_RES_STRIDE         = 64u;         // sizeof(PtPathReservoirPacked)
static const uint HS_RES_SLOT_BYTES     = 0x01FE0000u; // 522,240 * 64 = 33,423,360 B (31.875 MiB)
static const uint HS_META_SLOT_BYTES    = 0x001FE000u; // 522,240 * 4  =  2,088,960 B ( 1.992 MiB)

// Local emitter (plRecords) table bounds.
static const uint HS_PL_MAX_LIGHTS      = 248u;
static const uint HS_PL_RECORD_BYTES    = 512u;
static const uint HS_PL_RAW_SLOT_BYTES  = 0x00020000u; // 128 KiB (248*512 = 0x1F000 + 256 B hdr at +0x1F000)
static const uint HS_PL_SNAP_HDR_REL    = 0x0001F000u; // 256 B header inside each raw slot
static const uint HS_PL_FP_STRIDE       = 64u;
static const uint HS_PL_FP_SLOT_BYTES   = 0x00004000u; // 16 KiB (248*64 = 15,872 B)
static const uint HS_PL_MAP_HALF_BYTES  = 0x00000400u; // 1024 B (248*4 = 992 B, padded to 1 KiB)
static const uint HS_PL_CHAR_ONLY_BIT   = (1u << 17u); // plRecords +24 (b.z) CHAR_ONLY flag

// 8 region offsets relative to hsBaseOffset (byte-identical to larp-pt-contract HS_RELATIVE).
static const uint HS_OFF_STATS          = HS_V2_OFF_STATS_DEF;       // 0x00000000u -> u247 0x17049800u (256 B)
static const uint HS_OFF_MATCH_STATS    = HS_V2_OFF_MATCH_STATS_DEF; // 0x00000100u -> u247 0x17049900u (256 B)
static const uint HS_OFF_CAM_RING       = HS_V2_OFF_CAM_RING_DEF;    // 0x00000200u -> u247 0x17049A00u (1024 B)
static const uint HS_OFF_PL_RAW         = HS_V2_OFF_PL_RAW_DEF;      // 0x00000600u -> u247 0x17049E00u (256 KiB)
static const uint HS_OFF_PL_FP          = HS_V2_OFF_PL_FP_DEF;       // 0x00040600u -> u247 0x17089E00u (32 KiB)
static const uint HS_OFF_PL_MAP         = HS_V2_OFF_PL_MAP_DEF;      // 0x00048600u -> u247 0x17091E00u (2 KiB)
static const uint HS_OFF_TILE_META      = HS_V2_OFF_TILE_META_DEF;   // 0x00048E00u -> u247 0x17092600u (3.984 MiB)
static const uint HS_OFF_RESERVOIRS     = HS_V2_OFF_RESERVOIRS_DEF;  // 0x00444E00u -> u247 0x1748E600u (63.75 MiB)

// Camera ring slot stride (4 slots indexed by epoch & 3u).
static const uint HS_CAM_SLOT_BYTES     = 256u;

// Temporal shift control flags (cbFlags in TemporalShiftCB).
static const uint HS_FLAG_IDENTITY           = (1u << 0u); // Milestone 1: current-to-current identity shift
static const uint HS_FLAG_ENABLE_VISIBILITY  = (1u << 1u); // Gate 6: conservative TLAS visibility ray
static const uint HS_FLAG_ENABLE_BIAS_CORR   = (1u << 2u); // Gate 7: inverse shift BiasCorrection
static const uint HS_FLAG_ENABLE_LOCAL_LIGHT = (1u << 3u); // Enable plRecords rc3 light translation
static const uint HS_FLAG_DIAGNOSTIC_ONLY    = (1u << 4u); // Diagnostic telemetry mode
static const uint HS_FLAG_USE_HOST_CAM       = (1u << 5u); // Override camNeg from CBV instead of cam ring
static const uint HS_FLAG_SKIP_RES_STORE     = (1u << 6u); // Keep initial reservoir untouched (identity probe)
static const uint HS_FLAG_DISABLE_PLANE_GATE = (1u << 7u); // Opt-out of tangent-plane thin-wall gate (default ON)
static const uint HS_FLAG_DISABLE_SYM_J_GATE = (1u << 8u); // Opt-out of symmetric Jacobian-ratio MIS gate (default ON)
static const uint HS_FLAG_APPLY_DIFFUSE      = (1u << 9u); // Opt-in display-apply delta to pre_h_diff u2 on tile-rep pixels

// MatchLights control flags (cbFlags in MatchLightsCB).
static const uint HS_MATCH_FLAG_USE_HOST_CAM   = (1u << 0u);
static const uint HS_MATCH_FLAG_IDENTITY       = (1u << 1u);
static const uint HS_MATCH_FLAG_USE_PALETTE    = (1u << 2u);
static const uint HS_MATCH_FLAG_SKIP_CHAR_ONLY = (1u << 3u); // Optional: exclude CHAR_ONLY (+24 bit 17) lights

// Fixed-point scaling for 64-bit diagnostic luminance accumulators.
static const float HS_LUMA_FP_SCALE     = 1024.0f;
static const float HS_LUMA2_FP_SCALE    = 256.0f;
static const float HS_M_FP_SCALE        = 16.0f;

// Tile meta bit-packing (1 uint per half-res tile per slot):
//   bits  0..23 : hmEpoch & 0x00FFFFFFu (exact frame stamp; eliminates stale epoch-2 reads)
//   bits 24..25 : subX | (subY << 1)    (exact 2x2 subpixel written by G)
//   bit  26     : lane                  (0 = opaque G, 1 = SSS G)
//   bit  27     : isSky                 (1 = pathLength==2 && rcVertexLength==2)
//   bit  28     : isLocal               (1 = plRecords local emitter)
//   bit  29     : validReservoir        (1 = valid PtPathReservoirPacked stored)
//   bits 30..31 : surfaceClass          (0..3 G-buffer surface class hint)
static const uint HS_META_EPOCH_MASK    = 0x00FFFFFFu;
static const uint HS_META_BIT_SSS       = (1u << 26u);
static const uint HS_META_BIT_SKY       = (1u << 27u);
static const uint HS_META_BIT_LOCAL     = (1u << 28u);
static const uint HS_META_BIT_VALID     = (1u << 29u);

// Temporal shift + G stats word offsets inside HS_OFF_STATS (64 x u32 = 256 B).
static const uint HS_STAT_MAGIC                  = 0u  * 4u;
static const uint HS_STAT_LAST_EPOCH             = 1u  * 4u;
static const uint HS_STAT_LAST_FRAME             = 2u  * 4u;
static const uint HS_STAT_LAST_FLAGS             = 3u  * 4u;
static const uint HS_STAT_G_STORED_OPAQUE        = 4u  * 4u;
static const uint HS_STAT_G_STORED_SSS           = 5u  * 4u;
static const uint HS_STAT_G_STORED_SURFACE       = 6u  * 4u;
static const uint HS_STAT_G_STORED_LIGHT         = 7u  * 4u;
static const uint HS_STAT_G_STORED_SKY           = 8u  * 4u;
static const uint HS_STAT_G_INELIGIBLE_CLEARED   = 9u  * 4u;
static const uint HS_STAT_SHIFT_TOTAL_TILES      = 10u * 4u;
static const uint HS_STAT_SHIFT_VALID_CUR        = 11u * 4u;
static const uint HS_STAT_GATE1_CONTINUITY_FAIL  = 12u * 4u;
static const uint HS_STAT_GATE2_MV_BOUNDS_FAIL   = 13u * 4u;
static const uint HS_STAT_GATE3_DISOCCLUDED      = 14u * 4u;
static const uint HS_STAT_GATE4_AGE_REJECTED     = 15u * 4u;
static const uint HS_STAT_GATE5_INVERT_FAIL      = 16u * 4u;
static const uint HS_STAT_GATE6_VIS_OCCLUDED     = 17u * 4u;
static const uint HS_STAT_GATE7_BIAS_FAIL        = 18u * 4u;
static const uint HS_STAT_GATE8_REPLAY_FAIL      = 19u * 4u;
static const uint HS_STAT_FOUND_NEIGHBOR         = 20u * 4u;
static const uint HS_STAT_SELECTED_PREV          = 21u * 4u;
static const uint HS_STAT_IDENTITY_CHECKED       = 22u * 4u;
static const uint HS_STAT_IDENTITY_JACOBIAN_OK   = 23u * 4u;
static const uint HS_STAT_IDENTITY_INVERT_OK     = 24u * 4u;
static const uint HS_STAT_IDENTITY_FWD_TARGET_OK = 25u * 4u;
static const uint HS_STAT_IDENTITY_INV_BIAS_OK   = 26u * 4u;
static const uint HS_STAT_IDENTITY_DISAGREE      = 27u * 4u;
static const uint HS_STAT_NANS_REJECTED          = 28u * 4u;
static const uint HS_STAT_LUMA_SAMPLES           = 29u * 4u;
static const uint HS_STAT_SUM_INIT_LUMA_LO       = 30u * 4u;
static const uint HS_STAT_SUM_INIT_LUMA_HI       = 31u * 4u;
static const uint HS_STAT_SUM_TEMP_LUMA_LO       = 32u * 4u;
static const uint HS_STAT_SUM_TEMP_LUMA_HI       = 33u * 4u;
static const uint HS_STAT_SUM_INIT_LUMA2_LO      = 34u * 4u;
static const uint HS_STAT_SUM_INIT_LUMA2_HI      = 35u * 4u;
static const uint HS_STAT_SUM_TEMP_LUMA2_LO      = 36u * 4u;
static const uint HS_STAT_SUM_TEMP_LUMA2_HI      = 37u * 4u;
static const uint HS_STAT_SUM_M_FP               = 38u * 4u; // Legacy 32-bit word (replaced by 64-bit LO/HI at 50..51)
static const uint HS_STAT_RC2_SHIFTED            = 39u * 4u;
static const uint HS_STAT_RC3_SHIFTED            = 40u * 4u;
static const uint HS_STAT_SKY_SHIFTED            = 41u * 4u;
static const uint HS_STAT_LOCAL_TRANSLATED       = 42u * 4u;
static const uint HS_STAT_LOCAL_UNMAPPED         = 43u * 4u;
static const uint HS_STAT_LAST_CAM_DELTA_MM      = 44u * 4u;
static const uint HS_STAT_FRAMES_DISPATCHED      = 45u * 4u;
// v2 extended diagnostics (within existing 64-word HS_OFF_STATS block).
static const uint HS_STAT_GATE5_SYM_J_REJECT     = 46u * 4u;
static const uint HS_STAT_GATE3_PLANE_REJECT     = 47u * 4u;
static const uint HS_STAT_FIREFLY_MIS_GUARD      = 48u * 4u;
static const uint HS_STAT_ABI_GUARD_REJECT       = 49u * 4u;
static const uint HS_STAT_SUM_M_FP_LO            = 50u * 4u; // 8-byte aligned (200) for SM 6.6 InterlockedAdd64
static const uint HS_STAT_SUM_M_FP_HI            = 51u * 4u;
static const uint HS_STAT_INIT_LUMA_CLIPPED      = 52u * 4u;
static const uint HS_STAT_TEMP_LUMA_CLIPPED      = 53u * 4u;
static const uint HS_STAT_APPLY_WRITTEN          = 54u * 4u;
static const uint HS_STAT_APPLY_NEG_CLIPPED      = 55u * 4u;

// MatchLights stats word offsets inside HS_OFF_MATCH_STATS (64 x u32 = 256 B).
static const uint HS_MSTAT_MAGIC                 = 0u  * 4u;
static const uint HS_MSTAT_LAST_EPOCH            = 1u  * 4u;
static const uint HS_MSTAT_LAST_FRAME            = 2u  * 4u;
static const uint HS_MSTAT_PREV_ACTIVE           = 3u  * 4u;
static const uint HS_MSTAT_CUR_ACTIVE            = 4u  * 4u;
static const uint HS_MSTAT_MATCHED               = 5u  * 4u;
static const uint HS_MSTAT_AMBIGUOUS             = 6u  * 4u;
static const uint HS_MSTAT_UNMATCHED             = 7u  * 4u;
static const uint HS_MSTAT_COLLISIONS            = 8u  * 4u;
static const uint HS_MSTAT_CUM_PREV_ACTIVE       = 9u  * 4u;
static const uint HS_MSTAT_CUM_CUR_ACTIVE        = 10u * 4u;
static const uint HS_MSTAT_CUM_MATCHED           = 11u * 4u;
static const uint HS_MSTAT_CUM_AMBIGUOUS         = 12u * 4u;
static const uint HS_MSTAT_CUM_UNMATCHED         = 13u * 4u;
static const uint HS_MSTAT_CUM_COLLISIONS        = 14u * 4u;
static const uint HS_MSTAT_FRAMES_MATCHED        = 15u * 4u;
static const uint HS_MSTAT_SNAP_VALID_COUNT      = 16u * 4u;
static const uint HS_MSTAT_CONTINUITY_OK         = 17u * 4u;
static const uint HS_MSTAT_CHAR_ONLY_SKIPPED     = 18u * 4u;

// Fail-closed ABI base-offset guard:
// Accepts hsBase == 0 (private standalone 71.3 MiB buffer) OR hsBase >= HS_BASE_U247 (0x17049800),
// 256-byte aligned, without 32-bit overflow. Rejects legacy colliding SHaRC-overlapping bases!
bool HsValidBaseOffset(uint hsBase)
{
    if ((hsBase & 0xFFu) != 0u) return false;
    if (hsBase != 0u && hsBase < HS_BASE_U247) return false;
    if (hsBase > (0xFFFFFFFFu - HS_TOTAL_BYTES)) return false;
    return true;
}

// Exact 16x16 block-linear reservoir pointer for a half-res tile (0..959, 0..543).
uint HsTilePointer(uint2 tilePos, uint slotIndex)
{
    uint2 blockIdx = tilePos >> 4u;
    uint2 inBlock  = tilePos & 15u;
    return slotIndex * HS_ARRAY_PITCH
         + blockIdx.y * HS_BLOCK_ROW_PITCH
         + blockIdx.x * 256u
         + (inBlock.y << 4u)
         + inBlock.x;
}

uint HsTileMetaByteOffset(uint hsBase, uint2 tilePos, uint slotIndex)
{
    return hsBase + HS_OFF_TILE_META + HsTilePointer(tilePos, slotIndex) * 4u;
}

uint HsReservoirByteOffset(uint hsBase, uint2 tilePos, uint slotIndex)
{
    return hsBase + HS_OFF_RESERVOIRS + HsTilePointer(tilePos, slotIndex) * HS_RES_STRIDE;
}

uint HsCamRingSlotOffset(uint hsBase, uint epoch)
{
    return hsBase + HS_OFF_CAM_RING + ((epoch & 3u) * HS_CAM_SLOT_BYTES);
}

uint HsPlRawRecordOffset(uint hsBase, uint slotIndex, uint lightId)
{
    return hsBase + HS_OFF_PL_RAW + slotIndex * HS_PL_RAW_SLOT_BYTES + (lightId << 9u);
}

uint HsPlSnapHeaderOffset(uint hsBase, uint slotIndex)
{
    return hsBase + HS_OFF_PL_RAW + slotIndex * HS_PL_RAW_SLOT_BYTES + HS_PL_SNAP_HDR_REL;
}

uint HsPlFpOffset(uint hsBase, uint slotIndex, uint lightId)
{
    return hsBase + HS_OFF_PL_FP + slotIndex * HS_PL_FP_SLOT_BYTES + (lightId << 6u);
}

uint HsPrevToCurOffset(uint hsBase, uint prevId)
{
    return hsBase + HS_OFF_PL_MAP + (prevId << 2u);
}

uint HsCurToPrevOffset(uint hsBase, uint curId)
{
    return hsBase + HS_OFF_PL_MAP + HS_PL_MAP_HALF_BYTES + (curId << 2u);
}

uint HsPackTileMeta(uint epoch, uint2 subPixel, uint lane, bool isSky, bool isLocal, bool validRes, uint surfaceClass)
{
    uint m = (epoch & HS_META_EPOCH_MASK);
    m |= ((subPixel.x & 1u) | ((subPixel.y & 1u) << 1u)) << 24u;
    if (lane != 0u)   m |= HS_META_BIT_SSS;
    if (isSky)        m |= HS_META_BIT_SKY;
    if (isLocal)      m |= HS_META_BIT_LOCAL;
    if (validRes)     m |= HS_META_BIT_VALID;
    m |= (surfaceClass & 3u) << 30u;
    return m;
}

// Helper for 2x16-bit half unpack matching 2dc364df PlHalves.
float2 HsPlHalves(uint word)
{
    return f16tof32(uint2(word & 65535u, word >> 16u));
}

bool HsFinite(float v)   { return isfinite(v); }
bool HsFinite3(float3 v) { return all(isfinite(v)); }

// Fingerprint struct stored at 64 B/light in HS_OFF_PL_FP.
struct HsPlFingerprint
{
    float3 worldPos;
    uint   activeKindRegion; // bit0=active, bits1..2=kind, bits16..31=region
    float3 axis;
    float  radius;
    float3 colorRgb;
    float  halfLen;
    uint   flags;
    float  cutoff;
    float  gainIntensity;
    uint   epoch;
};

bool HsPlFpIsActive(HsPlFingerprint fp) { return (fp.activeKindRegion & 1u) != 0u; }
uint HsPlFpKind(HsPlFingerprint fp)     { return (fp.activeKindRegion >> 1u) & 3u; }
uint HsPlFpRegion(HsPlFingerprint fp)   { return (fp.activeKindRegion >> 16u) & 0xFFFFu; }

HsPlFingerprint HsLoadPlFingerprint(RWByteAddressBuffer buf, uint hsBase, uint slotIndex, uint lightId)
{
    uint off = HsPlFpOffset(hsBase, slotIndex, lightId);
    uint4 w0 = buf.Load4(off + 0u);
    uint4 w1 = buf.Load4(off + 16u);
    uint4 w2 = buf.Load4(off + 32u);
    uint4 w3 = buf.Load4(off + 48u);
    HsPlFingerprint fp;
    fp.worldPos         = asfloat(w0.xyz);
    fp.activeKindRegion = w0.w;
    fp.axis             = asfloat(w1.xyz);
    fp.radius           = asfloat(w1.w);
    fp.colorRgb         = asfloat(w2.xyz);
    fp.halfLen          = asfloat(w2.w);
    fp.flags            = w3.x;
    fp.cutoff           = asfloat(w3.y);
    fp.gainIntensity    = asfloat(w3.z);
    fp.epoch            = w3.w;
    return fp;
}

void HsStorePlFingerprint(RWByteAddressBuffer buf, uint hsBase, uint slotIndex, uint lightId, HsPlFingerprint fp)
{
    uint off = HsPlFpOffset(hsBase, slotIndex, lightId);
    buf.Store4(off + 0u,  uint4(asuint(fp.worldPos), fp.activeKindRegion));
    buf.Store4(off + 16u, uint4(asuint(fp.axis), asuint(fp.radius)));
    buf.Store4(off + 32u, uint4(asuint(fp.colorRgb), asuint(fp.halfLen)));
    buf.Store4(off + 48u, uint4(fp.flags, asuint(fp.cutoff), asuint(fp.gainIntensity), fp.epoch));
}

// Symmetric geometric matching predicate (HYBRID-SHIFT-AND-EMISSIVES.md section A.4).
bool HsPlFingerprintMatches(HsPlFingerprint a, HsPlFingerprint b, float posTolSq, float radTol, float axisDotMin, float halfLenTol)
{
    if (!HsPlFpIsActive(a) || !HsPlFpIsActive(b)) return false;
    uint kindA = HsPlFpKind(a);
    uint kindB = HsPlFpKind(b);
    if (kindA != kindB) return false;
    if (HsPlFpRegion(a) != HsPlFpRegion(b)) return false;

    float3 dp = a.worldPos - b.worldPos;
    if (!HsFinite3(dp) || dot(dp, dp) >= posTolSq) return false;
    if (abs(a.radius - b.radius) >= radTol) return false;

    if (kindA != 0u) // spot (1) or capsule (2)
    {
        if (dot(a.axis, b.axis) <= axisDotMin) return false;
        if (abs(a.halfLen - b.halfLen) >= halfLenTol) return false;
    }
    return true;
}

#endif // PT_HYBRID_SHIFT_V2_LAYOUT_HLSLI
