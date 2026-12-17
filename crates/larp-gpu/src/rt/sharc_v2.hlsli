// Live race-free SHaRC v2 spatial hash radiance cache + Emissive NEE table for Vodka's u247 tail.
// HLSL SM 6.6 / HV 2021. Zero extra root signature DWORDs in Opaque G (60/64 DW) or SSS G (64/64 DW).
//
// Memory layout inside existing RWByteAddressBuffer hmCache : register(u247, space1):
//   [0x0000_0000 .. 0x1404_0600) : Existing Vodka SPLIT_BYTES (335,808,000 B)
//   [0x1404_0600 .. 0x1404_0800) :   512 B  Stats, emissive/ownership telemetry & G camera/exposure header (128 x u32)
//   [0x1404_0800 .. 0x1504_0800) :  16 MiB  Widened G bounce sample ring (524,288 x 32 B; 4x v1 capacity + uniform throttle)
//   [0x1504_0800 .. 0x1584_0800) :   8 MiB  Hash keys (2^20 x u64)
//   [0x1584_0800 .. 0x1684_0800) :  16 MiB  Accumulators (2^20 x u32x4: r_fp, g_fp, b_fp, cnt[0..15] | emCnt[16..31])
//   [0x1684_0800 .. 0x1704_0800) :   8 MiB  Resolved cache (2^20 x u32x2: RGB9E5 + packed meta w/ isEmissive & inNeeTable)
//   [0x1704_0800 .. 0x1704_8800) :  32 KiB  Compacted emissive-voxel NEE table (1,024 x 32 B)
//   [0x1704_8800 .. 0x1704_9800) :   4 KiB  Active analytic plRecords light table (248 x 16 B + 128 B pad)
//   Total u247 size: SHARC_V2_TOTAL_BYTES = 0x1704_9800 (386,177,024 B; 256-byte aligned, < 4 GiB)
//
// Audit Refinements Included:
//   1. SharcScreenSplatCS accumulates DIRECTLY into Keys+Accum (SM 6.6 64-bit CAS + fixed-point InterlockedAdd),
//      leaving the 524,288-entry ring exclusively for G's bounce samples (with uniform hash throttle above 458,752).
//   2. Specular-glint rejection gate prevents chrome/glass/wet-asphalt glints (roughLin < 0.20) from misclassifying
//      as diffuse emissives; Stage 1 adds ONLY bounded isolated residual max(0, sharcRad - outgoing) on Y/Z hits.
//   3. Tightened backface guard: minDot = +0.10f (approx normal) / +0.25f (exact normal) prevents thin-wall &
//      car-interior light leaks; wait-free 1-shot CAS refreshes oct8Normal on active updates; SHARC_CB_CLEAR_ALL
//      performs full 1-frame reset on F12 toggle or camera teleport (> 3m).
//   4. Disjoint path-ownership counters in 512 B header separate exact Y, temporal T, spatial exact, SHaRC Y-miss,
//      sky escapes, and native fallbacks, plus separate ring_overflows / ring_throttled vs bucket drops / fp overflows.

#ifndef SHARC_V2_HLSLI
#define SHARC_V2_HLSLI

#ifndef SHARC_KEY_NORMALS
#define SHARC_KEY_NORMALS 0
#endif

static const uint  SHARC_V2_MAGIC               = 0x53485243u; // "SHRC" (v1 compatible)
static const uint  SHARC_V2_VERSION             = 2u;

static const uint  SHARC_V2_STATS_BASE          = 0x14040600u; // 512 B header
static const uint  SHARC_V2_RING_BASE           = 0x14040800u; // 16 MiB G bounce sample ring
static const uint  SHARC_V2_RING_CAP            = 524288u;     // 2^19 samples x 32 B
static const uint  SHARC_V2_RING_THROTTLE       = 458752u;     // 7/8 capacity: uniform 25% hash admission above this
static const uint  SHARC_V2_KEYS_BASE           = 0x15040800u; // 8 MiB hash keys (2^20 x 8 B)
static const uint  SHARC_V2_ACCUM_BASE          = 0x15840800u; // 16 MiB accumulators (2^20 x 16 B)
static const uint  SHARC_V2_RESOLVED_BASE       = 0x16840800u; // 8 MiB resolved cache (2^20 x 8 B)
static const uint  SHARC_V2_EMISSIVE_TABLE_BASE = 0x17040800u; // 32 KiB emissive NEE table (1024 x 32 B)
static const uint  SHARC_V2_EMISSIVE_TABLE_CAP  = 1024u;       // Max compacted emissive voxels
static const uint  SHARC_V2_PL_TABLE_BASE       = 0x17048800u; // 4 KiB active analytic plRecords table (248 x 16 B)
static const uint  SHARC_V2_PL_TABLE_CAP        = 248u;        // Max active analytic plRecords lights
static const uint  SHARC_V2_TOTAL_BYTES         = 0x17049800u; // 386,177,024 B (256-byte aligned)

static const uint  SHARC_V2_CAPACITY            = 1048576u;    // 2^20 hash slots
static const uint  SHARC_V2_BUCKET_SIZE         = 32u;         // Bucket-aligned linear probe window
static const uint  SHARC_V2_POS_BITS            = 17u;
static const uint  SHARC_V2_POS_MASK            = (1u << SHARC_V2_POS_BITS) - 1u;
static const uint  SHARC_V2_LEVEL_BITS          = 5u;
static const uint  SHARC_V2_LEVEL_MASK          = (1u << SHARC_V2_LEVEL_BITS) - 1u;
static const uint  SHARC_V2_INVALID_SLOT        = 0xffffffffu;

static const float SHARC_V2_BASE_VOXEL_SIZE     = 0.125f;      // 12.5 cm at LOD 0
static const float SHARC_V2_LEVEL_SCALE         = 0.25f;       // LOD doubles every 4m * 2^L
static const uint  SHARC_V2_MAX_ACCUM           = 16u;         // EMA cap
static const uint  SHARC_V2_MAX_STALE           = 16u;         // Evict after 16 untouched frames
static const float SHARC_V2_FP_CLAMP            = 8388607.0f;  // < 2^23 so concurrent InterlockedAdd never wraps
static const float SHARC_V2_EMISSIVE_MIN_DISP   = 1.5f;        // Default pixel display-exposed threshold (ScreenSplat)
static const float SHARC_V2_NEE_COMPACT_MIN_DISP = 0.08f;      // Area-diluted voxel display threshold for NEE table compaction
static const float SHARC_V2_EMISSIVE_KEEP_MIN_DISP = 0.05f;    // Area-diluted voxel hysteresis threshold to retain isEmissive
static const float SHARC_V2_MAX_SPLAT_DISP_LUMA = 32.0f;       // Default display-exposed luma cap (closed-loop ceiling)
static const float SHARC_V2_MIN_ROUGHNESS       = 0.35f;       // Non-emissive specular guard
static const float SHARC_V2_GLINT_MAX_ROUGH     = 0.20f;       // Mirror/chrome/wet-asphalt glint rejection threshold
static const float SHARC_V2_SMOOTH_EM_MIN_MAXC  = 6.0f;        // Smooth neon tube peak channel threshold (display-exposed)
static const float SHARC_V2_SMOOTH_EM_MIN_SAT   = 0.75f;       // Smooth neon tube chroma saturation threshold
static const float SHARC_V2_VOXEL_RADIUS_SCALE  = 0.866025404f;// sqrt(3) / 2
static const float SHARC_V2_NEE_NEAR_MULT       = 0.15f;       // Near-origin guard (capped at 2 cm so 5 cm behind LOD2 tube passes!)
static const float SHARC_V2_NEE_NEAR_MAX_M      = 0.02f;       // 2 cm upper cap on self-origin guard
static const float SHARC_V2_NEE_PLUMMER_MULT    = 0.45f;       // Smooth Plummer softening radius = 0.45 * voxelRadius
static const float SHARC_V2_NEE_ISO_COSE        = 0.5f;        // Isotropic 360-deg cylindrical/spherical emitter factor
static const float SHARC_V2_EMISSIVE_NUDGE_MULT = 0.20f;       // A1 outward normal nudge (+0.20 * voxelSize) for wall-mounted neon
static const float SHARC_V2_INV_PI              = 0.318309886f;
static const float3 SHARC_V2_LUMA_WEIGHTS       = float3(0.2126f, 0.7152f, 0.0722f);

// Normal backface rejection thresholds (tightened per audit refinement #3)
static const float SHARC_V2_MIN_DOT_EXACT       = 0.25f;
static const float SHARC_V2_MIN_DOT_APPROX      = 0.10f;

// Sample ring / accumulation flags
static const uint  SHARC_SAMPLE_EMISSIVE        = 0x100u;      // Bit 8 of s0.w
static const uint  SHARC_SAMPLE_FROM_SCREEN     = 0x200u;      // Bit 9 of s0.w (set by SharcScreenSplatCS)

// Resolved.y metadata bit layout:
//   bits  0.. 7 : sampleCount (0..255)
//   bits  8..15 : staleFrames (0..255)
//   bits 16..23 : oct8Normal  (0..255; refreshed wait-free on active updates!)
//   bit  24     : SHARC_META_HAS_NORMAL
//   bit  25     : SHARC_META_EMISSIVE
//   bit  26     : SHARC_META_FROM_SCREEN (1 iff rt0 screen-splat samples contributed to this voxel)
//   bits 27..30 : emissiveStrength (0..15, 4-bit log-encoded display metric)
//   bit  31     : SHARC_META_IN_NEE_TABLE (1 iff voxel is compacted into the 1024-entry NEE table)
static const uint  SHARC_META_HAS_NORMAL        = 1u << 24u;
static const uint  SHARC_META_EMISSIVE          = 1u << 25u;
static const uint  SHARC_META_FROM_SCREEN       = 1u << 26u;
static const uint  SHARC_META_STRENGTH_SHIFT    = 27u;
static const uint  SHARC_META_STRENGTH_MASK     = 15u << 27u;
static const uint  SHARC_META_IN_NEE_TABLE      = 1u << 31u;

// ---------------------------------------------------------------------------
// 512 B Stats, Emissive/Ownership Telemetry & Camera Header (relative to SHARC_V2_STATS_BASE)
// ---------------------------------------------------------------------------
// Words 0..24 (0x00..0x60): 100% backward-compatible with v1 host_sharc_spec.json
static const uint  SHARC_STAT_MAGIC                  = 0x00u; // u32: 0x53485243
static const uint  SHARC_STAT_RING_COUNT             = 0x04u; // u32: current-frame G ring cursor (reset in Resolve)
static const uint  SHARC_STAT_QUERIES                = 0x08u; // u32: cumulative SharcQuery attempts (Y miss + W miss)
static const uint  SHARC_STAT_HITS                   = 0x0Cu; // u32: cumulative SharcQuery hits (y_hits + w_hits)
static const uint  SHARC_STAT_Y_HITS                 = 0x10u; // u32: cumulative SharcQuery hits on Y miss
static const uint  SHARC_STAT_W_HITS                 = 0x14u; // u32: cumulative SharcQuery hits on W miss
static const uint  SHARC_STAT_SAMPLES_WRITTEN        = 0x18u; // u32: cumulative G bounce samples written to ring
static const uint  SHARC_STAT_RING_OVERFLOWS         = 0x1Cu; // u32: cumulative hard ring-full drops (>= 524288)
static const uint  SHARC_STAT_INSERTS                = 0x20u; // u32: cumulative samples accumulated in hash table (G + screen)
static const uint  SHARC_STAT_DROPS                  = 0x24u; // u32: cumulative hash-bucket full drops (distinct from ring!)
static const uint  SHARC_STAT_OVERFLOWS              = 0x28u; // u32: cumulative fp clamps / invalid samples (distinct from ring!)
static const uint  SHARC_STAT_OCCUPIED               = 0x2Cu; // u32: live occupied slots (latest Resolve)
static const uint  SHARC_STAT_EVICTED                = 0x30u; // u32: cumulative stale slots evicted
static const uint  SHARC_STAT_LAST_EPOCH             = 0x34u; // u32: last hmEpoch published by G
static const uint  SHARC_STAT_FP_SCALE_USED          = 0x38u; // f32 bits: exposure-adaptive fpScale
static const uint  SHARC_STAT_NEW_KEYS               = 0x3Cu; // u32: cumulative brand-new voxel keys inserted
static const uint  SHARC_STAT_Y_SAMPLES              = 0x40u; // u32: cumulative Y-hit samples appended by G
static const uint  SHARC_STAT_Z_SAMPLES              = 0x44u; // u32: cumulative Z-hit samples appended by G
static const uint  SHARC_STAT_W_SAMPLES              = 0x48u; // u32: cumulative W-hit samples appended by G
static const uint  SHARC_STAT_EVICTED_LAST           = 0x4Cu; // u32: slots evicted in latest Resolve
static const uint  SHARC_STAT_RESOLVED_UPDATED       = 0x50u; // u32: slots updated in latest Resolve
static const uint  SHARC_STAT_LAST_RING_COUNT        = 0x54u; // u32: ring_count observed by latest Update
static const uint  SHARC_STAT_CAM_WORLD_X            = 0x58u; // f32 bits: camera world X (-camNeg.x)
static const uint  SHARC_STAT_CAM_WORLD_Y            = 0x5Cu; // f32 bits: camera world Y (-camNeg.y)
static const uint  SHARC_STAT_CAM_WORLD_Z            = 0x60u; // f32 bits: camera world Z (-camNeg.z)

// Words 25..48 (0x64..0xC0): v2 Emissive, Specular-Guard, Ring-Throttle & Disjoint Ownership Telemetry
static const uint  SHARC_STAT_VERSION                = 0x64u; // u32: 2
static const uint  SHARC_STAT_SCREEN_SPLATS          = 0x68u; // u32: cumulative screen splats accumulated directly
static const uint  SHARC_STAT_EMISSIVE_SPLATS        = 0x6Cu; // u32: cumulative emissive screen splats accumulated
static const uint  SHARC_STAT_EMISSIVE_VOXELS        = 0x70u; // u32: gauge - live emissive voxels (latest Resolve)
static const uint  SHARC_STAT_EMISSIVE_TABLE_COUNT   = 0x74u; // u32: gauge - compacted NEE emitters [0..1024]
static const uint  SHARC_STAT_EMISSIVE_HITS_G        = 0x78u; // u32: cumulative emissive SHaRC hits in G
static const uint  SHARC_STAT_EMISSIVE_NEE_ATTEMPTS  = 0x7Cu; // u32: cumulative Stage 2 NEE attempts in G
static const uint  SHARC_STAT_EMISSIVE_NEE_HITS      = 0x80u; // u32: cumulative Stage 2 NEE unoccluded hits in G
static const uint  SHARC_STAT_EMISSIVE_NEE_LUMA_U32  = 0x84u; // u32: cumulative quantized NEE dispLuma * 1024
static const uint  SHARC_STAT_SCREEN_SPLATS_LAST     = 0x88u; // u32: gauge - screen splats in latest frame
static const uint  SHARC_STAT_EMISSIVE_SPLATS_LAST   = 0x8Cu; // u32: gauge - emissive splats in latest frame
static const uint  SHARC_STAT_EMISSIVE_TABLE_RAW     = 0x90u; // u32: internal Resolve cursor (zeroed in Update)
static const uint  SHARC_STAT_EMISSIVE_TOTAL_POW_FP  = 0x94u; // u32: gauge - sum(dispPower * 256) in NEE table
static const uint  SHARC_STAT_EMISSIVE_SELF_ADD_G    = 0x98u; // u32: cumulative Stage 1 self-emission adds on Y/Z
static const uint  SHARC_STAT_EXP_TEX_X              = 0x9Cu; // f32 bits: diagnostic expTex(0,0).x
static const uint  SHARC_STAT_EXP_TEX_Y              = 0xA0u; // f32 bits: diagnostic expTex(0,0).y
static const uint  SHARC_STAT_GLINT_REJECTED         = 0xA4u; // u32: cumulative smooth specular glints rejected as emissive
static const uint  SHARC_STAT_RING_THROTTLED         = 0xA8u; // u32: cumulative uniform hash-throttled G ring drops (>= 458752)
static const uint  SHARC_STAT_OWN_EXACT_Y            = 0xACu; // u32 (w43): disjoint ownership - fresh exact Y paths (passNo==0)
static const uint  SHARC_STAT_OWN_TEMPORAL_T         = 0xB0u; // u32 (w44): disjoint ownership - temporal replay exact paths (passNo==1)
static const uint  SHARC_STAT_OWN_SHARC_Y_MISS       = 0xB4u; // u32 (w45): disjoint ownership - pure bounce-traced SHaRC Y-miss rescues
static const uint  SHARC_STAT_OWN_SKY                = 0xB8u; // u32 (w46): disjoint ownership - verified sky escapes (PE_SKY_X)
static const uint  SHARC_STAT_OWN_NATIVE_FALLBACK    = 0xBCu; // u32 (w47): disjoint ownership - native proxy/stock fallbacks
static const uint  SHARC_STAT_OWN_SPATIAL_EXACT      = 0xC0u; // u32 (w48): disjoint ownership - spatial replay exact paths (passNo==2)
static const uint  SHARC_STAT_OWN_SHARC_SCREEN_SPLAT = 0xC4u; // u32 (w49): disjoint ownership - rt0 screen-splat SHaRC Y-miss rescues
static const uint  SHARC_STAT_NORMAL_REFRESHED       = 0xC8u; // u32 (w50): cumulative wait-free oct8Normal refreshes on active voxels
static const uint  SHARC_STAT_PL_COUNT               = 0xCCu; // u32 (w51): gauge - active analytic plRecords exported by G [0..248]
static const uint  SHARC_STAT_EMISSIVE_DEDUP_PL      = 0xD0u; // u32 (w52): gauge - emissive voxels deduped against plRecords in Resolve

// Words 64..91 (0x100..0x16F): Camera basis & exposure published once/frame by G (16-byte aligned!)
static const uint  SHARC_HDR_CAM_NEG_FRAME           = 0x100u; // float3 camNeg, u32 frameIndex
static const uint  SHARC_HDR_CAM8                    = 0x110u; // float4 cam8
static const uint  SHARC_HDR_CAM24                   = 0x120u; // float4 cam24
static const uint  SHARC_HDR_CAM40_ALT               = 0x130u; // float3 cam40, u32 useAlt
static const uint  SHARC_HDR_CAM68                   = 0x140u; // float4 cam68
static const uint  SHARC_HDR_SCREEN_PARAMS           = 0x150u; // float4 screenParams (w, h, 1/w, 1/h)
static const uint  SHARC_HDR_EXP_EPOCH_MODE          = 0x160u; // float2 expCur.xy, u32 camPublishedEpoch, u32 checkerMode

// Host CBV flag bits (SharcV2CB.cbFlags for Update/Resolve)
static const uint  SHARC_CB_USE_HOST_CAM             = 1u << 0u;
static const uint  SHARC_CB_USE_HOST_FPSCALE         = 1u << 1u;
static const uint  SHARC_CB_CLEAR_ALL                = 1u << 2u;
static const uint  SHARC_CB_DEDUP_PL_LIGHTS          = 1u << 3u; // A2/A3: deduplicate emissives co-located with active plRecords lights

// Host CBV flag bits (SharcSplatCB.cbFlags for ScreenSplat)
static const uint  SHARC_SPLAT_DISABLE               = 1u << 0u;
static const uint  SHARC_SPLAT_EMISSIVE_ONLY         = 1u << 1u;
static const uint  SHARC_SPLAT_USE_EXPTEX            = 1u << 2u;
static const uint  SHARC_SPLAT_NO_SPEC_GUARD         = 1u << 3u;
static const uint  SHARC_SPLAT_TRUE_EMISSIVE         = 1u << 4u; // Switch (b): gate emissives on gb0 matId {4,23,24} + gbExt RGB9E5

struct SharcV2Config
{
    uint   statsOffset;
    uint   ringOffset;
    uint   ringCapacity;
    uint   keysOffset;
    uint   accumOffset;
    uint   resolvedOffset;
    uint   emissiveTableOffset;
    uint   emissiveTableCap;
    uint   capacity;
    float  baseVoxelSize;
    float  levelScale;
    float  fpScale;
    float  invFpScale;
    uint   maxAccumFrames;
    uint   maxStaleFrames;
    float  emissiveMinDispLuma;
    float3 cameraWorldPos;
    float2 expCur;
    uint   epoch;
};

struct SharcEmissiveVoxel
{
    float3 worldPos;
    float  voxelRadius;
    float3 radiance;
    float3 normal;
    bool   hasNormal;
    uint   level;
    float  dispPower;
};

float SharcV2Luma(float3 rgb)
{
    return dot(rgb, SHARC_V2_LUMA_WEIGHTS);
}

// Emissive detection metric: max(Rec709Luma, 0.5 * maxChannel).
// Identical to Rec709Luma for neutral/white surfaces (no false positives on bright white diffuse),
// while catching vivid pure red/magenta/blue neon signs whose Rec709 luma weight is small (0.21/0.07).
float SharcV2EmissiveMetric(float3 rgb)
{
    float maxC = max(rgb.r, max(rgb.g, rgb.b));
    return max(SharcV2Luma(rgb), 0.5f * maxC);
}

// Exact bit-for-bit G-buffer self-emission decode verified from 1b14318ca02eeada L566-657
// (TL_PS_PBR_MATERIAL_EMISSIVE), 785ec243988600c6, and ebe3cfbb7f589b5a.
// gbExtTex (11b4784c, R8G8B8A8_UNORM) stores display-exposed RGB9E5 pure self-emission on matId {4,23,24}.
float3 SharcV2DecodeGbExtRGB9E5(float4 gbExt)
{
    uint4 b = uint4(clamp(floor(saturate(gbExt) * 255.0f + 0.5f), 0.0f, 255.0f));
    uint packed = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
    float scale = exp2((float)((int)(packed >> 27u) - 24));
    return float3((float)(packed & 510u), (float)((packed >> 9u) & 510u), (float)((packed >> 18u) & 510u)) * scale;
}

// Exact deferred emissive material IDs (gb0.w & 31u) with MAT_FLAGS bit 6 (64u) set:
//   matId  4 = PBR_MATERIAL_EMISSIVE
//   matId 23 = PBR_MATERIAL_EMISSIVE_RETROREFLECTION
//   matId 24 = PBR_MATERIAL_EMISSIVE_DIFFRACTION
bool SharcV2IsEmissiveMatId(uint matId)
{
    return (matId == 4u) || (matId == 23u) || (matId == 24u);
}

uint SharcV2Hash32(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

float SharcV2Uniform(uint x)
{
    return (float)(SharcV2Hash32(x) & 16777215u) * 5.96046448e-08f;
}

uint SharcV2EncodeNormal8(float3 n)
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

float3 SharcV2DecodeNormal8(uint oct8)
{
    float2 u = float2(oct8 & 15u, (oct8 >> 4u) & 15u) * (1.0f / 15.0f);
    float2 e = u * 2.0f - 1.0f;
    float nz = 1.0f - abs(e.x) - abs(e.y);
    float t = saturate(-nz);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, nz));
}

float3 SharcV2DecodeOct24(float3 rgb)
{
    uint3 n8 = uint3(255.0f * rgb);
    uint n24 = n8.x | (n8.y << 8u) | (n8.z << 16u);
    float2 e = mad(0.000488400517f, float2(n24 & 4095u, (n24 >> 12u) & 4095u), -1.0f);
    float nz = 1.0f - abs(e.x) - abs(e.y);
    float t  = saturate(-nz);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, nz));
}

uint SharcV2PackRGB9E5(float3 rgb)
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

float3 SharcV2UnpackRGB9E5(uint packed)
{
    int expBits = (int)(packed >> 27u) - 24;
    float scale = exp2((float)expBits);
    float3 mant = float3(
        (float)(packed & 511u),
        (float)((packed >> 9u) & 511u),
        (float)((packed >> 18u) & 511u));
    return mant * scale;
}

uint SharcV2GetGridLevel(float3 worldPos, SharcV2Config cfg)
{
    float dist = length(worldPos - cfg.cameraWorldPos);
    float scaled = max(dist * cfg.levelScale, 1.0f);
    uint level = (uint)floor(log2(scaled));
    return min(level, SHARC_V2_LEVEL_MASK);
}

float SharcV2VoxelSize(uint level, SharcV2Config cfg)
{
    return cfg.baseVoxelSize * exp2((float)level);
}

uint64_t SharcV2ComputeKey64(float3 worldPos, uint oct8Normal, SharcV2Config cfg)
{
    uint level = SharcV2GetGridLevel(worldPos, cfg);
    float voxelSize = SharcV2VoxelSize(level, cfg);
    int3 cell = int3(floor(worldPos / voxelSize));

    uint64_t xBits = (uint64_t)((uint)cell.x & SHARC_V2_POS_MASK);
    uint64_t yBits = (uint64_t)((uint)cell.y & SHARC_V2_POS_MASK);
    uint64_t zBits = (uint64_t)((uint)cell.z & SHARC_V2_POS_MASK);
    uint64_t lBits = (uint64_t)(level & SHARC_V2_LEVEL_MASK);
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

// Reconstruct exact voxel world-space center & size from 64-bit key via 17-bit modular unwrapping around camCell.
void SharcV2DecodeKeyWorldPos(uint64_t key, SharcV2Config cfg, out float3 worldPos, out float voxelSize, out uint level)
{
    uint kx = (uint)(key & (uint64_t)SHARC_V2_POS_MASK);
    uint ky = (uint)((key >> 17ull) & (uint64_t)SHARC_V2_POS_MASK);
    uint kz = (uint)((key >> 34ull) & (uint64_t)SHARC_V2_POS_MASK);
    level   = (uint)((key >> 51ull) & (uint64_t)SHARC_V2_LEVEL_MASK);
    voxelSize = SharcV2VoxelSize(level, cfg);

    int3 camCell = int3(floor(cfg.cameraWorldPos / voxelSize));
    int3 delta = int3(
        ((int)((kx - (uint)camCell.x) << 15u)) >> 15,
        ((int)((ky - (uint)camCell.y) << 15u)) >> 15,
        ((int)((kz - (uint)camCell.z) << 15u)) >> 15);
    int3 exactCell = camCell + delta;
    worldPos = (float3(exactCell) + 0.5f) * voxelSize;
}

// A1 fix: nudge wall-mounted thin emissive voxel centers slightly outward along their surface normal
// (+0.20 * voxelSize) so LOD 2 quantization never traps a wall-mounted neon tube behind the wall plane.
// Shared identically by SharcResolveCS (NEE table build) and PtSharcBsdfMisWeight (100% MIS symmetry!).
float3 SharcV2ApplyEmissiveNudge(float3 voxelWorldPos, float voxelSize, float3 emitterN, bool hasNormal)
{
    return hasNormal ? (voxelWorldPos + emitterN * (SHARC_V2_EMISSIVE_NUDGE_MULT * voxelSize)) : voxelWorldPos;
}

uint SharcV2HashKeyToSlot(uint64_t key, uint capacity)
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
uint SharcV2FindSlot(RWByteAddressBuffer buf, SharcV2Config cfg, uint64_t key)
{
    uint baseSlot = SharcV2HashKeyToSlot(key, cfg.capacity) & ~(SHARC_V2_BUCKET_SIZE - 1u);
    [loop]
    for (uint i = 0u; i < SHARC_V2_BUCKET_SIZE; ++i)
    {
        uint slot = baseSlot + i;
        uint64_t stored = buf.Load<uint64_t>(cfg.keysOffset + (slot << 3u));
        if (stored == key)
            return slot;
        if (stored == 0ull)
            return SHARC_V2_INVALID_SLOT;
    }
    return SHARC_V2_INVALID_SLOT;
}

// Lock-free SM 6.6 64-bit CAS insert/lookup (called in SharcUpdateCS and SharcScreenSplatCS before Resolve).
uint SharcV2FindOrInsertSlot(RWByteAddressBuffer buf, SharcV2Config cfg, uint64_t key, out bool isNewKey)
{
    isNewKey = false;
    uint baseSlot = SharcV2HashKeyToSlot(key, cfg.capacity) & ~(SHARC_V2_BUCKET_SIZE - 1u);
    [loop]
    for (uint i = 0u; i < SHARC_V2_BUCKET_SIZE; ++i)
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
    return SHARC_V2_INVALID_SLOT;
}

// Wait-free 1-shot normal refresh on active updates (audit refinement #3 & item #13).
// Uses InterlockedOr on isNewKey so concurrent SharcScreenSplatCS lanes setting SHARC_META_FROM_SCREEN
// can never be clobbered, and 1-shot CAS on existing slots preserving bits 0..15 and 25..31.
bool SharcV2RefreshSlotNormal(RWByteAddressBuffer buf, SharcV2Config cfg, uint slot, uint oct8, bool isNewKey, bool fromScreen)
{
    uint resMetaAddr = cfg.resolvedOffset + (slot << 3u) + 4u;
    uint desiredNorm = ((oct8 & 0xffu) << 16u) | SHARC_META_HAS_NORMAL;
    uint screenBit   = fromScreen ? SHARC_META_FROM_SCREEN : 0u;
    if (isNewKey)
    {
        uint ig;
        buf.InterlockedOr(resMetaAddr, desiredNorm | screenBit, ig);
        return false;
    }
    if (fromScreen)
    {
        uint ig;
        buf.InterlockedOr(resMetaAddr, SHARC_META_FROM_SCREEN, ig);
    }
    uint curMeta = buf.Load(resMetaAddr);
    uint newMeta = (curMeta & ~(0xff0000u | SHARC_META_HAS_NORMAL)) | desiredNorm | screenBit;
    if (newMeta != curMeta)
    {
        uint prevMeta;
        buf.InterlockedCompareExchange(resMetaAddr, curMeta, newMeta, prevMeta);
        return (prevMeta == curMeta);
    }
    return false;
}

// Read-only query returning radiance, sampleCount, and full meta word (incl. isEmissive bit 25 & inNeeTable bit 31).
// Tightened backface guard: minDot = +0.10f (approx normal) / +0.25f (exact normal) prevents thin-wall leaks.
bool SharcV2QueryMeta(RWByteAddressBuffer buf, SharcV2Config cfg,
                      float3 worldPos, float3 queryDir, bool hasExactNormal,
                      out float3 radiance, out uint sampleCount, out uint meta, out uint64_t outKey)
{
    radiance = 0.0f;
    sampleCount = 0u;
    meta = 0u;
    outKey = 0ull;
    if (!all(isfinite(worldPos)) || !all(isfinite(queryDir)))
        return false;

    uint oct8 = SharcV2EncodeNormal8(queryDir);
    outKey = SharcV2ComputeKey64(worldPos, oct8, cfg);
    uint slot = SharcV2FindSlot(buf, cfg, outKey);
    if (slot == SHARC_V2_INVALID_SLOT)
        return false;

    uint2 raw = buf.Load2(cfg.resolvedOffset + (slot << 3u));
    meta = raw.y;
    sampleCount = meta & 0xffu;
    if (sampleCount == 0u)
        return false;

    // Preserve tightened +0.10 / +0.25 backface guard for ALL non-emissive opaque walls (no thin-wall leaks),
    // while exempting SHARC_META_EMISSIVE voxels (360-deg thin neon tubes/bulbs illuminate walls behind them!).
    if ((meta & SHARC_META_HAS_NORMAL) != 0u && (meta & SHARC_META_EMISSIVE) == 0u)
    {
        float3 storedN = SharcV2DecodeNormal8((meta >> 16u) & 255u);
        float minDot = hasExactNormal ? SHARC_V2_MIN_DOT_EXACT : SHARC_V2_MIN_DOT_APPROX;
        if (dot(storedN, queryDir) < minDot)
            return false;
    }

    radiance = SharcV2UnpackRGB9E5(raw.x);
    return all(isfinite(radiance)) && all(radiance >= 0.0f);
}

// Pack & unpack compacted emissive-voxel NEE table entries (32 B = 2 x uint4)
void SharcV2StoreEmissiveEntry(RWByteAddressBuffer buf, uint baseOffset, uint idx,
                               float3 worldPos, float voxelRadius, float3 radiance,
                               uint oct8Normal, bool hasNormal, uint level, float dispPower)
{
    uint dst = baseOffset + (idx << 5u);
    uint pow16 = f32tof16(clamp(dispPower, 1.0e-5f, 65504.0f));
    uint packedMeta = (oct8Normal & 0xffu)
                    | (hasNormal ? 0x100u : 0u)
                    | ((level & 31u) << 9u)
                    | (pow16 << 16u);
    buf.Store4(dst,       uint4(asuint(worldPos), asuint(voxelRadius)));
    buf.Store4(dst + 16u, uint4(asuint(radiance), packedMeta));
}

bool SharcV2LoadEmissiveEntry(RWByteAddressBuffer buf, uint baseOffset, uint idx, out SharcEmissiveVoxel v)
{
    v = (SharcEmissiveVoxel)0;
    uint src = baseOffset + (idx << 5u);
    uint4 e0 = buf.Load4(src);
    uint4 e1 = buf.Load4(src + 16u);
    v.worldPos    = asfloat(e0.xyz);
    v.voxelRadius = asfloat(e0.w);
    v.radiance    = asfloat(e1.xyz);
    uint pm       = e1.w;
    v.hasNormal   = (pm & 0x100u) != 0u;
    v.normal      = v.hasNormal ? SharcV2DecodeNormal8(pm & 0xffu) : float3(0.0f, 0.0f, 1.0f);
    v.level       = (pm >> 9u) & 31u;
    v.dispPower   = f16tof32(pm >> 16u);
    return all(isfinite(v.worldPos)) && isfinite(v.voxelRadius) && v.voxelRadius > 0.0f
        && all(isfinite(v.radiance)) && all(v.radiance >= 0.0f)
        && isfinite(v.dispPower) && v.dispPower > 0.0f;
}

// Deterministic 360-deg isotropic emitter solid angle & Plummer-softened geometry shared identically
// by Stage 2 PtEmissiveNEE and BSDF PtSharcBsdfMisWeight (100% MIS symmetry!).
bool SharcV2EmitterGeometry(float3 xRel, float3 nx, float3 emitterRel, float voxelRadius,
                            float3 emitterN, bool hasEmitterN,
                            out float3 wi, out float dist, out float cosX, out float solidAngle)
{
    wi = 0.0f;
    dist = 0.0f;
    cosX = 0.0f;
    solidAngle = 0.0f;

    float3 v = emitterRel - xRel;
    float d2 = dot(v, v);
    float minD = min(SHARC_V2_NEE_NEAR_MULT * voxelRadius, SHARC_V2_NEE_NEAR_MAX_M);
    if (!(d2 > minD * minD) || !isfinite(d2))
        return false;

    dist = sqrt(d2);
    wi = v / dist;
    cosX = dot(nx, wi);
    if (!(cosX > 1.0e-4f))
        return false;

    // Treat emissive voxels as 360-deg isotropic cylindrical/spherical emitters (cosE = 0.5)
    // so thin glass neon tubes illuminate BOTH the dark wall behind them and surfaces in front!
    float cosE = SHARC_V2_NEE_ISO_COSE;
    float softR = SHARC_V2_NEE_PLUMMER_MULT * voxelRadius;
    float effD2 = max(d2, softR * softR);
    float voxelArea = (4.0f / 3.0f) * (voxelRadius * voxelRadius);
    solidAngle = min(6.2831853f, (voxelArea * cosE) / effD2);
    return isfinite(solidAngle) && solidAngle > 1.0e-7f;
}

// Deterministic power-heuristic MIS weight for NEE (wNee) and BSDF (1 - wNee).
float SharcV2PowerMisNeeWeight(float cosX, float solidAngle, float emitterDispPower, float totalDispPower)
{
    if (!(totalDispPower > 0.0f) || !(emitterDispPower > 0.0f) || !(solidAngle > 0.0f) || !(cosX > 0.0f))
        return 0.0f;
    float pBsdf = cosX * SHARC_V2_INV_PI;
    float pNee  = (emitterDispPower / totalDispPower) / solidAngle;
    float pB2   = pBsdf * pBsdf;
    float pN2   = pNee * pNee;
    float denom = pN2 + pB2;
    return (denom > 0.0f && isfinite(denom)) ? saturate(pN2 / denom) : 0.0f;
}

#endif // SHARC_V2_HLSLI
