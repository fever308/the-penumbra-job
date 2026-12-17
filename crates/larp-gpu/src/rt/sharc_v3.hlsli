// SHaRC v3 (Emissive Accuracy, Interior Stability & Performance) shared header.
// Superset of sharc_v2.hlsli: every v2 symbol keeps its name, value and byte offset, so G, SharcScreenSplatCS,
// SharcUpdateCS and SharcResolveCS built against it stay inside the locked u247 footprint
// [0x1404_0600 .. 0x1704_9800) with unchanged root signatures. Worker job-20261216-984d6c5d.
//
// v3 additions (all inside the existing footprint, 0 extra bytes, 0 extra root DWORDs):
//   A. PL_TABLE entries may be 16-byte packed capsules: float3 center + uint(oct16 axis | u8 halfLen | u8 radius).
//      Decoded only when SharcV2CB.cbFlags bit 4 (SHARC_CB_PL_CAPSULE_DEDUP) is set AND G marked the table
//      as capsule-packed (bit 31 of SHARC_STAT_PL_CAPSULES_COUNT); otherwise the legacy float4 sphere decode runs.
//   B. Hybrid deferred + forward emissive classifier (SharcSplatCB.cbFlags bit 5, SHARC_SPLAT_HYBRID_EMISSIVE).
//   C. 64-bit NEE attempt/hit counters (HI words 0xD4/0xD8) and a wave-empty early-out in SharcResolveCS.
//   D. SHARC_KEY_NORMALS defaults to 1: non-emissive voxels are keyed by one of 6 normal faces so the two
//      sides of a thin slab never share a slot. Cells owned by an emissive voxel stay position-keyed
//      (key normal bits == 0, identical to v2) so the area-diluted flux model of Stage 2 NEE is unchanged.
//   E. Emissive retention / NEE compaction thresholds are evaluated at a FIXED reference exposure
//      (SHARC_V3_NEE_REF_EXPOSURE_Y) with enter/keep hysteresis; live auto-exposure never enters the decision.
//
// --- Original v2 header follows -------------------------------------------------------------------------------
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

#ifndef SHARC_V3_HLSLI
#define SHARC_V3_HLSLI
#ifdef SHARC_V2_HLSLI
#error sharc_v3.hlsli replaces sharc_v2.hlsli: include only one of them.
#endif
#define SHARC_V2_HLSLI

// 1 (default): 6-face normal-keyed hashing for non-emissive voxels. 0: exact v2 position-only keys.
// Toggle per translation unit with `#define SHARC_KEY_NORMALS 0` (or dxc -D SHARC_KEY_NORMALS=0) BEFORE the
// include. G, ScreenSplat, Update and Resolve MUST all be built with the same value.
#ifndef SHARC_KEY_NORMALS
#define SHARC_KEY_NORMALS 1
#endif

static const uint  SHARC_V2_MAGIC               = 0x53485243u; // "SHRC" (v1 compatible)
static const uint  SHARC_V2_VERSION             = 2u;          // header word 25 stays 2 (host readback compatible)
static const uint  SHARC_V3_REVISION            = 3u;          // published in SHARC_STAT_V3_FEATURES bits 16..23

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

// --- v3: fixed-reference-exposure emissive thresholds (auto-exposure independent) ---
// refMetric = SharcV2EmissiveMetric(sceneLinearVoxelRadiance) * SHARC_V3_NEE_REF_EXPOSURE_Y.
// 0.10 ~ the Night exposure (expCur.y = 0.1057) at which the v2 0.08 / 0.05 thresholds were GPU-validated,
// i.e. scene-linear 0.8 (enter) / 0.5 (keep). Peak irradiance any voxel emitter can deliver through
// SharcV2EmitterGeometry is L * SHARC_V3_NEE_OMEGA_MAX for every LOD, so a radiance threshold is already
// solid-angle normalized and cannot flip with camera distance either.
static const float SHARC_V3_NEE_REF_EXPOSURE_Y  = 0.10f;
static const float SHARC_V3_NEE_ENTER_REF       = 0.08f;       // admit to NEE table (same number as v2 NEE_COMPACT_MIN_DISP)
static const float SHARC_V3_NEE_KEEP_REF        = 0.05f;       // keep isEmissive / keep NEE table membership (hysteresis)
static const float SHARC_V3_TRUE_EM_MIN_REF     = 0.05f;       // deferred gbExt pixel gate in hybrid mode (reference-exposed)
static const float SHARC_V3_TRUE_EM_HOLD_REF    = 0.035f;      // hybrid: a mat4 pixel of an already-emissive voxel stays tagged down to this
static const float SHARC_V3_NEE_OMEGA_MAX       = 3.29218107f; // (4/3 * 0.5) / 0.45^2 sr: LOD-independent solid-angle ceiling

// --- v3: hybrid forward-emissive gate (SharcScreenSplatCS, SHARC_SPLAT_HYBRID_EMISSIVE) ---
static const float SHARC_V3_FWD_MAX_INV_EXPOSURE = 64.0f;      // enter only when expCur.x < 64 (never under daylight exposure)
static const float SHARC_V3_FWD_DIFFUSE_E_MAX    = 3.0f;       // max plausible display-exposed irradiance/pi on the deferred surface
static const float SHARC_V3_FWD_MIN_EXCESS       = 1.0f;       // enter: emissive metric of (rt0 - albedo * E_MAX), display-exposed
static const float SHARC_V3_FWD_HOLD_FRAC        = 0.70f;      // hold: MIN_EXCESS * this, at the reference exposure (voxel already emissive)
static const float SHARC_V3_FWD_MIN_SAT          = 0.60f;      // rough background: neon chroma saturation
static const float SHARC_V3_FWD_WHITE_EXCESS     = 4.0f;       // rough background: unsaturated tube/lens accepted above this excess
static const float SHARC_V3_FWD_WHITE_HOT_SMOOTH = 24.0f;      // smooth background (roughLin < 0.20): unsaturated peak channel
static const float SHARC_V3_FWD_WARM_MIN_GR      = 0.25f;      // smooth background: r >= g >= b with g/r above this = sodium/tungsten glint hue
static const float SHARC_V3_FWD_SUN_SAFETY       = 1.5f;       // diffuse ceiling += albedo * this * (sun+sky irradiance/pi), when published
static const float SHARC_V3_FWD_SUN_WHITE_LOCK   = 0.5f;       // display-exposed sun irradiance/pi above which the unsaturated path is off

// --- v3: 16-byte capsule PL table entry quantization ---
static const float SHARC_V3_PL_HALFLEN_MAX_M    = 4.0f;        // u8 halfLen maps [0 .. 4.0 m]
static const float SHARC_V3_PL_RADIUS_MAX_M     = 2.0f;        // u8 radius  maps [0 .. 2.0 m]; 0 = inactive entry
static const float SHARC_V3_PL_EXCL_MARGIN_M    = 0.30f;       // fixture radius + 0.30 m (same margin as v2)
static const float SHARC_V3_PL_EXCL_MIN_M       = 0.45f;       // v2 clamp, now applied to the capsule CROSS-SECTION radius only
static const float SHARC_V3_PL_EXCL_MAX_M       = 0.85f;
static const float SHARC_V3_PL_RANGE_FRAC       = 0.15f;
static const float SHARC_V3_PL_VOXEL_PAD       = 0.5f;        // tube entries: + this * voxelSize (voxel inscribed radius), capped at EXCL_MAX
static const uint  SHARC_V3_PL_CAPSULE_TABLE_FLAG = 0x80000000u; // bit 31 of SHARC_STAT_PL_CAPSULES_COUNT: table is capsule-packed

// --- v3: key normal bits (key bits 56..63) ---
static const uint  SHARC_V3_KEY_FACE_OMNI       = 0u;          // position-only (emissive-owned cell, or SHARC_KEY_NORMALS == 0)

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
//   bits 27..30 : emissiveStrength (0..15, 4-bit log-encoded metric). v3 + SHARC_KEY_NORMALS: non-zero also marks an
//                 emissive-OWNED position-keyed cell and survives plRecords dedup (G never reads these bits).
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

// Words 53..59 (0xD4..0xEC): v3 telemetry inside the previously free range [0xD4 .. 0xFC)
static const uint  SHARC_STAT_NEE_ATTEMPTS_HI        = 0xD4u; // u32 (w53): high word of 64-bit Stage 2 NEE attempts (low = 0x7C)
static const uint  SHARC_STAT_NEE_HITS_HI            = 0xD8u; // u32 (w54): high word of 64-bit Stage 2 NEE hits     (low = 0x80)
static const uint  SHARC_STAT_FORWARD_EM_SPLATS      = 0xDCu; // u32 (w55): cumulative forward-classified emissive screen splats
static const uint  SHARC_STAT_RESOLVE_SKIPPED_WAVES  = 0xE0u; // u32 (w56): gauge - Resolve waves skipped by the all-empty early-out
static const uint  SHARC_STAT_PL_CAPSULES_COUNT      = 0xE4u; // u32 (w57): gauge - bit31 = capsule-packed table, bits 0..8 = kind-2 capsules
static const uint  SHARC_STAT_NEE_REF_EXPOSURE_Y     = 0xE8u; // f32 (w58): reference exposure used for NEE power (0 = legacy display-exposed)
static const uint  SHARC_STAT_V3_FEATURES            = 0xECu; // u32 (w59): bit0 capsule dedup active, bit1 key normals, bit2 exposure-free
static const uint  SHARC_STAT_SUN_E_OVER_PI          = 0xF0u; // f32 (w60): optional, G-published upper bound of sun + sky irradiance / pi on a
                                                              //            sun-facing surface (pre-exposure scene-linear). 0 = not published.
                                                              //            thresholds, bit3 wave early-out, bits 16..23 = SHARC_V3_REVISION
static const uint  SHARC_V3_STATS_FREE_BEGIN         = 0xD4u; // first byte of the range v3 may claim
static const uint  SHARC_V3_STATS_FREE_END           = 0xFCu; // one past the last byte v3 may claim (0xF4..0xFB still free)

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
static const uint  SHARC_CB_PL_CAPSULE_DEDUP         = 1u << 4u; // v3: decode PL table entries as 16-byte packed capsules
static const uint  SHARC_CB_LEGACY_DISP_THRESHOLDS   = 1u << 5u; // v3 A/B escape hatch: v2 display-exposed thresholds + power (unpatched G)
static const uint  SHARC_CB_NO_WAVE_EARLY_OUT        = 1u << 6u; // v3 A/B escape hatch: disable the Resolve wave-empty early-out

// Host CBV flag bits (SharcSplatCB.cbFlags for ScreenSplat)
static const uint  SHARC_SPLAT_DISABLE               = 1u << 0u;
static const uint  SHARC_SPLAT_EMISSIVE_ONLY         = 1u << 1u;
static const uint  SHARC_SPLAT_USE_EXPTEX            = 1u << 2u;
static const uint  SHARC_SPLAT_NO_SPEC_GUARD         = 1u << 3u;
static const uint  SHARC_SPLAT_TRUE_EMISSIVE         = 1u << 4u; // Switch (b): gate emissives on gb0 matId {4,23,24} + gbExt RGB9E5
static const uint  SHARC_SPLAT_HYBRID_EMISSIVE       = 1u << 5u; // v3: deferred matId gate + strict forward-emissive gate (implies bit 4)
static const uint  SHARC_SPLAT_FWD_NEEDS_SUN_BOUND    = 1u << 6u; // v3 hybrid: forward tagging stays OFF until a sun bound is published (fail closed)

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

// v3 key normal bits: dominant axis face of a unit vector, 1..6 = +X,-X,+Y,-Y,+Z,-Z (never 0).
// n and -n always map to different faces, so the two sides of a thin slab can never share a key.
uint SharcV3NormalFace(float3 n)
{
    float3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z)
        return (n.x >= 0.0f) ? 1u : 2u;
    if (a.y >= a.z)
        return (n.y >= 0.0f) ? 3u : 4u;
    return (n.z >= 0.0f) ? 5u : 6u;
}

// Insert and query both derive the face from the SAME 8-bit oct code, so they always agree.
uint SharcV3NormalFaceFromOct8(uint oct8Normal)
{
    return SharcV3NormalFace(SharcV2DecodeNormal8(oct8Normal & 255u));
}

// Position-only key (normal bits == 0). Bit-identical to the v2 key of the same cell.
uint64_t SharcV3ComputeKeyOmni(float3 worldPos, SharcV2Config cfg)
{
    uint level = SharcV2GetGridLevel(worldPos, cfg);
    float voxelSize = SharcV2VoxelSize(level, cfg);
    int3 cell = int3(floor(worldPos / voxelSize));
    uint64_t key = (uint64_t)((uint)cell.x & SHARC_V2_POS_MASK)
                 | ((uint64_t)((uint)cell.y & SHARC_V2_POS_MASK) << 17ull)
                 | ((uint64_t)((uint)cell.z & SHARC_V2_POS_MASK) << 34ull)
                 | ((uint64_t)(level & SHARC_V2_LEVEL_MASK) << 51ull);
    return (key == 0ull) ? 1ull : key;
}

// Replace the normal bits of a key (face 0 = omni). Keeps the v2 "key 0 is reserved" rule.
uint64_t SharcV3KeyWithFace(uint64_t omniKey, uint face)
{
    uint64_t key = (omniKey & 0x00ffffffffffffffull) | ((uint64_t)(face & 255u) << 56ull);
    return (key == 0ull) ? 1ull : key;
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
    uint64_t nBits = (uint64_t)SharcV3NormalFaceFromOct8(oct8Normal);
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

// v3: resolved meta word of the position-keyed (omni) voxel of a cell, or 0 when the cell has none. Read-only.
uint SharcV3CellOwnerMeta(RWByteAddressBuffer buf, SharcV2Config cfg, uint64_t omniKey)
{
    uint slot = SharcV2FindSlot(buf, cfg, omniKey);
    if (slot == SHARC_V2_INVALID_SLOT)
        return 0u;
    return buf.Load(cfg.resolvedOffset + (slot << 3u) + 4u);
}

// A cell is emissive-OWNED while its omni voxel is emissive, or was emissive and got deduplicated against an
// analytic plRecords light (strength bits survive dedup). Owned cells keep exact v2 position-only semantics.
bool SharcV3MetaOwnsCell(uint meta)
{
    return (meta & (SHARC_META_EMISSIVE | SHARC_META_STRENGTH_MASK)) != 0u;
}

// Shared insert-key rule for SharcScreenSplatCS, SharcUpdateCS and any G-side direct insert:
//   emissive sample              -> omni key (creates / feeds the emissive-owned voxel)
//   non-emissive, owned cell     -> omni key (keeps the v2 area dilution of thin tubes by the wall behind them)
//   non-emissive, ordinary cell  -> 6-face normal key (thin-slab separation)
uint64_t SharcV3SelectInsertKey(RWByteAddressBuffer buf, SharcV2Config cfg, float3 worldPos, uint oct8Normal, bool sampleEmissive)
{
    uint64_t omniKey = SharcV3ComputeKeyOmni(worldPos, cfg);
#if SHARC_KEY_NORMALS
    if (sampleEmissive)
        return omniKey;
    if (SharcV3MetaOwnsCell(SharcV3CellOwnerMeta(buf, cfg, omniKey)))
        return omniKey;
    return SharcV3KeyWithFace(omniKey, SharcV3NormalFaceFromOct8(oct8Normal));
#else
    return omniKey;
#endif
}

// One read-only probe: slot lookup + sampleCount + (optional) owner test + v2 backface guard.
bool SharcV3ProbeKey(RWByteAddressBuffer buf, SharcV2Config cfg, uint64_t key, float3 queryDir, float minDot,
                     bool requireOwner, out uint2 raw)
{
    raw = uint2(0u, 0u);
    uint slot = SharcV2FindSlot(buf, cfg, key);
    if (slot == SHARC_V2_INVALID_SLOT)
        return false;
    raw = buf.Load2(cfg.resolvedOffset + (slot << 3u));
    uint meta = raw.y;
    if ((meta & 0xffu) == 0u)
        return false;
    if (requireOwner && !SharcV3MetaOwnsCell(meta))
        return false;
    // Preserve tightened +0.10 / +0.25 backface guard for ALL non-emissive opaque walls (no thin-wall leaks),
    // while exempting SHARC_META_EMISSIVE voxels (360-deg thin neon tubes/bulbs illuminate walls behind them!).
    if ((meta & SHARC_META_HAS_NORMAL) != 0u && (meta & SHARC_META_EMISSIVE) == 0u)
    {
        float3 storedN = SharcV2DecodeNormal8((meta >> 16u) & 255u);
        if (dot(storedN, queryDir) < minDot)
            return false;
    }
    return true;
}

// Read-only query returning radiance, sampleCount, and full meta word (incl. isEmissive bit 25 & inNeeTable bit 31).
// Tightened backface guard: minDot = +0.10f (approx normal) / +0.25f (exact normal) prevents thin-wall leaks.
// v3 + SHARC_KEY_NORMALS: (1) the emissive-owned omni voxel of the cell wins (v2 semantics for emissive cells);
// (2) otherwise the face-keyed voxel of the query normal; an approximate normal may probe up to 3 faces of its
// octant, largest component first. Signature is unchanged, so G call sites compile as-is.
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
    float minDot = hasExactNormal ? SHARC_V2_MIN_DOT_EXACT : SHARC_V2_MIN_DOT_APPROX;
    uint2 raw = uint2(0u, 0u);
    bool found = false;
#if SHARC_KEY_NORMALS
    uint64_t omniKey = SharcV3ComputeKeyOmni(worldPos, cfg);
    outKey = omniKey;
    found = SharcV3ProbeKey(buf, cfg, omniKey, queryDir, minDot, true, raw);
    if (!found)
    {
        // Face order comes from the SAME quantized normal the insert path used.
        float3 qn = SharcV2DecodeNormal8(oct8);
        float3 a  = abs(qn);
        uint fx = (qn.x >= 0.0f) ? 1u : 2u;
        uint fy = (qn.y >= 0.0f) ? 3u : 4u;
        uint fz = (qn.z >= 0.0f) ? 5u : 6u;
        uint  f0, f1, f2;
        float m1, m2;
        if (a.x >= a.y && a.x >= a.z)
        {
            f0 = fx;
            if (a.y >= a.z) { f1 = fy; m1 = a.y; f2 = fz; m2 = a.z; } else { f1 = fz; m1 = a.z; f2 = fy; m2 = a.y; }
        }
        else if (a.y >= a.z)
        {
            f0 = fy;
            if (a.x >= a.z) { f1 = fx; m1 = a.x; f2 = fz; m2 = a.z; } else { f1 = fz; m1 = a.z; f2 = fx; m2 = a.x; }
        }
        else
        {
            f0 = fz;
            if (a.x >= a.y) { f1 = fx; m1 = a.x; f2 = fy; m2 = a.y; } else { f1 = fy; m1 = a.y; f2 = fx; m2 = a.x; }
        }
        outKey = SharcV3KeyWithFace(omniKey, f0);
        found = SharcV3ProbeKey(buf, cfg, outKey, queryDir, minDot, false, raw);
        if (!found && !hasExactNormal && m1 > SHARC_V2_MIN_DOT_APPROX)
        {
            outKey = SharcV3KeyWithFace(omniKey, f1);
            found = SharcV3ProbeKey(buf, cfg, outKey, queryDir, minDot, false, raw);
        }
        if (!found && !hasExactNormal && m2 > SHARC_V2_MIN_DOT_APPROX)
        {
            outKey = SharcV3KeyWithFace(omniKey, f2);
            found = SharcV3ProbeKey(buf, cfg, outKey, queryDir, minDot, false, raw);
        }
    }
#else
    outKey = SharcV2ComputeKey64(worldPos, oct8, cfg);
    found = SharcV3ProbeKey(buf, cfg, outKey, queryDir, minDot, false, raw);
#endif
    if (!found)
        return false;

    meta = raw.y;
    sampleCount = meta & 0xffu;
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

// =====================================================================================================
// v3 helpers
// =====================================================================================================

// Emissive metric at the fixed reference exposure (input: pre-exposure scene-linear radiance).
float SharcV3RefMetric(float3 sceneLinear)
{
    return SharcV2EmissiveMetric(sceneLinear) * SHARC_V3_NEE_REF_EXPOSURE_Y;
}

// Peak reflected radiance a white Lambertian receiver can get from one voxel emitter at the reference
// exposure (cosX = 1, solid angle at the Plummer floor). Identical factor for every LOD.
float SharcV3RefPeakDeliverable(float refMetric)
{
    return refMetric * (SHARC_V3_NEE_OMEGA_MAX * SHARC_V2_INV_PI);
}

// Exposure scale for emitter selection power / MIS (G and Resolve MUST use the same one).
// SharcResolveCS publishes the reference exposure in the header; 0 means a v2 or legacy-mode Resolve wrote the
// table with the live display exposure, so the live value is used and v2 behaviour is reproduced exactly.
float SharcV3NeePowerScale(RWByteAddressBuffer buf, uint statsBase, float liveExposureY)
{
    float r = asfloat(buf.Load(statsBase + SHARC_STAT_NEE_REF_EXPOSURE_Y));
    return (isfinite(r) && r > 0.0f) ? r : liveExposureY;
}

// 64-bit statistics counter: low word at loAddr, high word at hiAddr. InterlockedAdd returns the value BEFORE
// the add, so exactly one caller observes each 2^32 wrap of the low word and carries into the high word.
void SharcV3StatAdd64(RWByteAddressBuffer buf, uint loAddr, uint hiAddr, uint inc)
{
    uint oldLo;
    buf.InterlockedAdd(loAddr, inc, oldLo);
    if (oldLo + inc < oldLo)
    {
        uint ig;
        buf.InterlockedAdd(hiAddr, 1u, ig);
    }
}

// ---------------------------------------------------------------------------
// 16-byte capsule PL table entry: float3 center (12 B) + uint packed
//   bits  0..15 : hemi-octahedral axis, 8 + 8 bits on a 0..254 grid centred on 127 (cardinal axes are exact;
//                 a capsule axis is a line, so axis and -axis are the same code)
//   bits 16..23 : halfLen, u8 over [0 .. 4.0 m]   (0 = sphere)
//   bits 24..31 : radius,  u8 over [0 .. 2.0 m], rounded UP; 0 = inactive entry
// ---------------------------------------------------------------------------
uint SharcV3PackAxisOct16(float3 axis)
{
    float3 a = (axis.z < 0.0f) ? -axis : axis;
    float denom = abs(a.x) + abs(a.y) + a.z;
    float2 p = (denom > 1.0e-7f) ? (a.xy / denom) : float2(0.0f, 0.0f);
    float2 uv = float2(p.x + p.y, p.x - p.y);
    uint2 q = uint2(clamp(floor(uv * 127.0f + 127.5f), 0.0f, 254.0f));
    return q.x | (q.y << 8u);
}

float3 SharcV3UnpackAxisOct16(uint packed)
{
    float2 uv = (float2((float)(packed & 255u), (float)((packed >> 8u) & 255u)) - 127.0f) * (1.0f / 127.0f);
    float2 p = float2(uv.x + uv.y, uv.x - uv.y) * 0.5f;
    float z = max(1.0f - abs(p.x) - abs(p.y), 0.0f);
    return normalize(float3(p, z));
}

uint SharcV3PackCapsuleWord(float3 axis, float halfLen, float radius)
{
    uint qh = (uint)clamp(floor(halfLen * (255.0f / SHARC_V3_PL_HALFLEN_MAX_M) + 0.5f), 0.0f, 255.0f);
    uint qr = (uint)clamp(ceil(radius * (255.0f / SHARC_V3_PL_RADIUS_MAX_M)), 1.0f, 255.0f);
    return SharcV3PackAxisOct16(axis) | (qh << 16u) | (qr << 24u);
}

void SharcV3UnpackCapsuleWord(uint packed, out float3 axis, out float halfLen, out float radius)
{
    axis    = SharcV3UnpackAxisOct16(packed & 0xffffu);
    halfLen = (float)((packed >> 16u) & 255u) * (SHARC_V3_PL_HALFLEN_MAX_M / 255.0f);
    radius  = (float)(packed >> 24u) * (SHARC_V3_PL_RADIUS_MAX_M / 255.0f);
}

// Exact point-to-segment distance test of a voxel centre against one packed capsule entry.
// A tube entry (halfLen > 0) is tested against the voxel rather than only its centre: the radius is padded by the
// voxel's inscribed radius, but never beyond the v2 maximum exclusion radius (0.85 m), so everything v2 guaranteed
// to keep (e.g. neon 1.5 m above a fixture) is still kept. A sphere entry (halfLen == 0) is the exact v2 test.
bool SharcV3PointInPlCapsule(float3 p, float3 center, uint packed, float voxelSize)
{
    if ((packed >> 24u) == 0u)
        return false;
    float3 axis;
    float  halfLen, radius;
    SharcV3UnpackCapsuleWord(packed, axis, halfLen, radius);
    if (halfLen > 0.0f)
        radius = max(radius, min(radius + SHARC_V3_PL_VOXEL_PAD * voxelSize, SHARC_V3_PL_EXCL_MAX_M));
    float3 d = p - center;
    float  t = clamp(dot(d, axis), -halfLen, halfLen);
    float3 diff = d - axis * t;
    return dot(diff, diff) < radius * radius;
}

// Capsule cross-section exclusion radius. For halfLen == 0 this equals the v2 sphere radius exactly.
float SharcV3PlExclRadius(float rFix, float lightRange)
{
    return clamp(max(rFix + SHARC_V3_PL_EXCL_MARGIN_M, lightRange * SHARC_V3_PL_RANGE_FRAC),
                 SHARC_V3_PL_EXCL_MIN_M, SHARC_V3_PL_EXCL_MAX_M);
}

// ---------------------------------------------------------------------------
// Hybrid forward-emissive gate for one non-mat4 pixel.
//   hdrDisp  : rt0 (display-exposed)      albedo : gb0.rgb of the deferred surface behind the pixel
//   roughLin : deferred roughness         expCur : (invDisplayExposure, displayExposure)
//   p        : thresholds, see SharcV3FwdParams (host-tunable through SharcSplatCB +0x40..+0x4F)
// Returns bit0 = ENTER (strict: exposure + chroma + excess-over-diffuse, display domain)
//         bit1 = HOLD  (same chroma/excess test at the fixed reference exposure; valid only for a voxel that is
//                       already emissive, so tagging can never be switched OFF by an exposure change)
//         bit2 = rejected as a smooth specular glint (telemetry)
// A diffuse surface can reflect at most albedo * E; whatever exceeds albedo * E_MAX is treated as light added on
// top of the deferred surface (forward-rendered emissive, or a specular highlight - hence the chroma tests).
// ---------------------------------------------------------------------------
struct SharcV3FwdParams
{
    float minExcess;       // SHARC_V3_FWD_MIN_EXCESS
    float diffuseEMax;     // SHARC_V3_FWD_DIFFUSE_E_MAX
    float whiteExcess;     // SHARC_V3_FWD_WHITE_EXCESS
    float maxInvExposure;  // SHARC_V3_FWD_MAX_INV_EXPOSURE
    float sunEOverPi;      // scene-linear sun + sky irradiance / pi bound (0 = unknown: exposure lock only)
};

// 0 / non-finite / negative in a host field selects the compiled default.
SharcV3FwdParams SharcV3MakeFwdParams(float4 host, float sunHost, float sunHeader)
{
    SharcV3FwdParams p;
    p.minExcess      = (isfinite(host.x) && host.x > 0.0f) ? host.x : SHARC_V3_FWD_MIN_EXCESS;
    p.diffuseEMax    = (isfinite(host.y) && host.y > 0.0f) ? host.y : SHARC_V3_FWD_DIFFUSE_E_MAX;
    p.whiteExcess    = (isfinite(host.z) && host.z > 0.0f) ? host.z : SHARC_V3_FWD_WHITE_EXCESS;
    p.maxInvExposure = (isfinite(host.w) && host.w > 0.0f) ? min(host.w, SHARC_V3_FWD_MAX_INV_EXPOSURE) : SHARC_V3_FWD_MAX_INV_EXPOSURE;
    // The larger of the host CB value and the G-published header value wins (either side may provide it).
    float sunA = (isfinite(sunHost)   && sunHost   > 0.0f) ? sunHost   : 0.0f;
    float sunB = (isfinite(sunHeader) && sunHeader > 0.0f) ? sunHeader : 0.0f;
    p.sunEOverPi = min(max(sunA, sunB), 1.0e6f);
    return p;
}

uint SharcV3ForwardEmissiveGate(float3 hdrDisp, float3 albedo, float roughLin, float2 expCur, SharcV3FwdParams p)
{
    float3 h   = max(hdrDisp, 0.0f);
    float3 alb = saturate(albedo);
    float maxC = max(h.r, max(h.g, h.b));
    float minC = min(h.r, min(h.g, h.b));
    float sat  = (maxC > 1.0e-5f) ? ((maxC - minC) / maxC) : 0.0f;
    bool smooth = roughLin < SHARC_V2_GLINT_MAX_ROUGH;
    bool warm   = (h.r >= h.g) && (h.g >= h.b) && (h.g > SHARC_V3_FWD_WARM_MIN_GR * h.r);
    // Diffuse ceiling: local lights (display domain) plus, when the sun bound is known, everything the sun and
    // sky can put on a diffuse surface. With the sun up, an unsaturated excess may be a sun glint: white path off.
    float sunDisp = p.sunEOverPi * expCur.y;
    bool  sunUp   = sunDisp > SHARC_V3_FWD_SUN_WHITE_LOCK;
    float3 diffuseCeil = alb * (p.diffuseEMax + SHARC_V3_FWD_SUN_SAFETY * sunDisp);

    uint bits = 0u;
    float excessD = SharcV2EmissiveMetric(max(h - diffuseCeil, 0.0f));
    bool  chromaD = smooth
        ? (sat >= SHARC_V2_SMOOTH_EM_MIN_SAT && maxC > SHARC_V2_SMOOTH_EM_MIN_MAXC && !warm)
        : (sat >= SHARC_V3_FWD_MIN_SAT);
    bool  whiteD  = !sunUp && (smooth ? (maxC >= SHARC_V3_FWD_WHITE_HOT_SMOOTH) : (excessD >= p.whiteExcess));
    if (expCur.x < p.maxInvExposure && excessD >= p.minExcess)
    {
        if (chromaD || whiteD)
            bits |= 1u;
        else if (smooth)
            bits |= 4u;
    }

    float refScale = expCur.x * SHARC_V3_NEE_REF_EXPOSURE_Y;
    float maxR     = maxC * refScale;
    float3 ceilR   = alb * (p.diffuseEMax + SHARC_V3_FWD_SUN_SAFETY * p.sunEOverPi * SHARC_V3_NEE_REF_EXPOSURE_Y);
    float excessR  = SharcV2EmissiveMetric(max(h * refScale - ceilR, 0.0f));
    bool  chromaR  = smooth
        ? (sat >= SHARC_V2_SMOOTH_EM_MIN_SAT && maxR > SHARC_V2_SMOOTH_EM_MIN_MAXC && !warm)
        : (sat >= SHARC_V3_FWD_MIN_SAT);
    if (excessR >= p.minExcess * SHARC_V3_FWD_HOLD_FRAC && chromaR)
        bits |= 2u;
    return bits;
}

// Roughness-independent superset of the gate (tile pre-pass, before the roughness texture is read).
bool SharcV3ForwardEmissiveCandidate(float3 hdrDisp, float3 albedo, float2 expCur, SharcV3FwdParams p)
{
    return ((SharcV3ForwardEmissiveGate(hdrDisp, albedo, 1.0f, expCur, p)
           | SharcV3ForwardEmissiveGate(hdrDisp, albedo, 0.0f, expCur, p)) & 3u) != 0u;
}

#endif // SHARC_V3_HLSLI
