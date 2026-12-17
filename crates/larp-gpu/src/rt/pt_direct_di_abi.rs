//! Host-side mirror of `path-direct-pt/pt_direct_abi.hlsli` (Unified Primary Direct Lighting PT).
//!
//! Sections, in file order:
//!
//! 1. ABI constants and binding slots (every `#define` of the header, see [`HLSL_DEFINES`]).
//! 2. [`PtDirectDiCb`] (448-byte constant buffer, bound as a 512-byte CBV) and
//!    [`PtDirectPackedSurface`], with compile-time layout asserts, safe serialisation and
//!    [`PtDirectDiCb::validate`].
//! 3. Buffer sizing and tiled reservoir addressing ([`ReservoirLayout`], [`SurfaceLayout`],
//!    [`VramBudget`], dispatch sizes on [`Pass`]).
//! 4. [`neighbor_offsets`]: low-discrepancy Vogel-disk / Van der Corput spatial offset table.
//! 5. Root-signature DWORD budget model ([`RootParam`], [`tl_ps_budget_with_direct`]).
//! 6. Pass order / barrier state machine ([`FrameSequencer`]).
//! 7. Native passes that become skippable ([`skippable_native_passes`]).
//! 8. Telemetry decoder ([`Telemetry`]).
//! 9. Character-only lights toggle ([`resolve_char_only_lights`], [`apply_char_only_lights`],
//!    [`direct_diffuse_alpha`]).
//!
//! Nothing here allocates GPU resources or touches D3D12; the resource states and root
//! parameters are a model that the host maps onto the real API.

use core::fmt;
use core::mem::{offset_of, size_of};

// =================================================================================================
// 1. ABI constants
// =================================================================================================

/// Output / G-buffer width in pixels (`PT_DIRECT_WIDTH`).
pub const WIDTH: u32 = 1920;
/// Output / G-buffer height in pixels (`PT_DIRECT_HEIGHT`).
pub const HEIGHT: u32 = 1088;
/// `1920 * 1088` (`PT_DIRECT_PIXELS`).
pub const PIXELS: u32 = 2_088_960;
/// Reservoir tile block edge, `PT_DI_RESERVOIR_BLOCK_SIZE` (`PT_DIRECT_RESERVOIR_BLOCK`).
pub const RESERVOIR_BLOCK: u32 = 16;
/// `ceil(1920 / 16) * 256` (`PT_DIRECT_RESERVOIR_ROW_PITCH`).
pub const RESERVOIR_ROW_PITCH: u32 = 30_720;
/// `row pitch * ceil(1088 / 16)` (`PT_DIRECT_RESERVOIR_ARRAY_PITCH`).
pub const RESERVOIR_ARRAY_PITCH: u32 = 2_088_960;
/// `sizeof(PtDiPackedReservoir)` (`PT_DIRECT_RESERVOIR_STRIDE`).
pub const RESERVOIR_STRIDE: u32 = 24;
/// Reservoir arrays: 0 = initial, 1 = temporal, 2 = spatial (= next frame's history).
pub const RESERVOIR_ARRAYS: u32 = 3;
/// `3 * 2088960 * 24` (`PT_DIRECT_RESERVOIR_BYTES`).
pub const RESERVOIR_BYTES: u64 = 150_405_120;
/// `sizeof(PtDirectPackedSurface)` (`PT_DIRECT_SURFACE_STRIDE`).
pub const SURFACE_STRIDE: u32 = 16;
/// Surface arrays: ping-pong current / previous frame (`PT_DIRECT_SURFACE_ARRAYS`).
pub const SURFACE_ARRAYS: u32 = 2;
/// `2 * 2088960 * 16` (`PT_DIRECT_SURFACE_BYTES`).
pub const SURFACE_BYTES: u64 = 66_846_720;
/// One 1920x1088 `R16G16B16A16_FLOAT` texture (`PT_DIRECT_OUTPUT_BYTES`).
pub const OUTPUT_BYTES: u64 = 16_711_680;
/// Bytes per pixel of `R16G16B16A16_FLOAT` (not a header define; implied by the format).
pub const OUTPUT_BYTES_PER_PIXEL: u32 = 8;
/// Entries of the `R8G8_SNORM` neighbor offset buffer (`PT_DIRECT_NEIGHBOR_OFFSET_COUNT`).
pub const NEIGHBOR_OFFSET_COUNT: u32 = 8192;
/// `PT_DIRECT_NEIGHBOR_OFFSET_COUNT - 1` (`PT_DIRECT_NEIGHBOR_OFFSET_MASK`).
pub const NEIGHBOR_OFFSET_MASK: u32 = 8191;
/// Bytes per neighbor offset entry (`R8G8_SNORM`; not a header define).
pub const NEIGHBOR_OFFSET_STRIDE: u32 = 2;
/// 64 `u32` counters (`PT_DIRECT_TELEMETRY_BYTES`).
pub const TELEMETRY_BYTES: u32 = 256;

/// Reservoir array written by the Init pass (`PT_DIRECT_RESERVOIR_INIT`).
pub const RESERVOIR_INIT: u32 = 0;
/// Reservoir array written by the Temporal pass (`PT_DIRECT_RESERVOIR_TEMPORAL`).
pub const RESERVOIR_TEMPORAL: u32 = 1;
/// Reservoir array written by the SpatialShade pass and read as history by the next frame's
/// Temporal pass (`PT_DIRECT_RESERVOIR_SPATIAL`).
pub const RESERVOIR_SPATIAL: u32 = 2;

/// Live plRecords (guest t47) record count (`PT_DIRECT_PL_RECORDS`).
pub const PL_RECORDS: u32 = 248;
/// Bytes per plRecord (`PT_DIRECT_PL_STRIDE`).
pub const PL_STRIDE: u32 = 512;
/// Palette (guest t55) entries (`PT_DIRECT_PL_PALETTE_ENTRIES`).
pub const PL_PALETTE_ENTRIES: u32 = 384;
/// Bytes per palette entry. Not a header define: taken from the binding comment
/// "plPalette (guest t55, 384 x 16 B)".
pub const PL_PALETTE_STRIDE: u32 = 16;
/// plRecord kind: point light (`PT_DIRECT_PL_KIND_POINT`).
pub const PL_KIND_POINT: u32 = 0;
/// plRecord kind: spot light (`PT_DIRECT_PL_KIND_SPOT`).
pub const PL_KIND_SPOT: u32 = 1;
/// plRecord kind: capsule light (`PT_DIRECT_PL_KIND_CAPSULE`).
pub const PL_KIND_CAPSULE: u32 = 2;
/// plRecord `load(+24)` bit 17: native character fill light (`PT_DIRECT_PL_FLAG_CHAR_ONLY`).
pub const PL_FLAG_CHAR_ONLY: u32 = 1 << 17;
/// plRecord flag: intensity multiplied by `regionFade` (`PT_DIRECT_PL_FLAG_REGION_FADE`).
pub const PL_FLAG_REGION_FADE: u32 = 1 << 20;
/// plRecord flag: intensity multiplied by `1 - regionFade` (`PT_DIRECT_PL_FLAG_INV_REGION_FADE`).
pub const PL_FLAG_INV_REGION_FADE: u32 = 1 << 21;
/// Light id of the sun, disjoint from local ids `0..=247` (`PT_DIRECT_SUN_LIGHT_ID`).
pub const SUN_LIGHT_ID: u32 = 0x0100_0001;

// `PtDirectDiCB.flags`. Bits 0..=2 are the lead's canonical reservation (larp-pt-contract):
// ENABLE_SUN = bit 0, ENABLE_LOCAL = bit 1, CHAR_ONLY_LIGHTS = bit 2. Bits 3.. are private to
// this subsystem.

/// Direct sun disk shadow ray + sun BRDF (canonical bit 0).
pub const DIRECT_FLAG_ENABLE_SUN: u32 = 1 << 0;
/// ReSTIR DI local lights (canonical bit 1).
pub const DIRECT_FLAG_ENABLE_LOCAL: u32 = 1 << 1;
/// Character-only lights toggle (canonical bit 2): 1 = ON (the shipped look), 0 = skipped.
pub const DIRECT_FLAG_CHAR_ONLY_LIGHTS: u32 = 1 << 2;
/// Temporal resampling.
pub const DIRECT_FLAG_TEMPORAL: u32 = 1 << 3;
/// Spatial resampling.
pub const DIRECT_FLAG_SPATIAL: u32 = 1 << 4;
/// ReSTIR DI boiling filter in the temporal pass.
pub const DIRECT_FLAG_BOILING_FILTER: u32 = 1 << 5;
/// Use the t8 motion vectors instead of camera reprojection.
pub const DIRECT_FLAG_USE_MOTION_VECTORS: u32 = 1 << 6;
/// Local-light shadow rays also test the far TLAS.
pub const DIRECT_FLAG_LOCAL_FAR_TLAS: u32 = 1 << 7;
/// Write the u4 telemetry counters.
pub const DIRECT_FLAG_TELEMETRY: u32 = 1 << 8;
/// Previous-frame reservoirs and surfaces are usable (set per frame by [`FrameSequencer`]).
pub const DIRECT_FLAG_HISTORY_VALID: u32 = 1 << 9;
/// Skin / SSS wrap term for matIds in `skinMatIdMask`.
pub const DIRECT_FLAG_SKIN_WRAP: u32 = 1 << 10;
/// Apply the spot cone decode (kind == 1).
pub const DIRECT_FLAG_SPOT_CONE: u32 = 1 << 11;
/// The t9 specular-colour G-buffer is bound (else `defaultF0` is used).
pub const DIRECT_FLAG_F0_TEXTURE: u32 = 1 << 12;
/// The t10 projector remap buffer is bound (bindless `ResourceDescriptorHeap`).
pub const DIRECT_FLAG_PROJECTOR: u32 = 1 << 13;
/// The t11/t12 per-pixel interior mask textures are bound (else `sunIrradianceAndFade.w`).
pub const DIRECT_FLAG_REGION_TABLE: u32 = 1 << 14;
/// Union of every defined `DIRECT_FLAG_*` bit; anything else is rejected by `validate`.
pub const DIRECT_FLAG_KNOWN_MASK: u32 = 0x7FFF;
/// Bits 0..=5, 10 and 11; `HISTORY_VALID`, `F0_TEXTURE`, `PROJECTOR` and `REGION_TABLE` are set
/// per frame by the host when bound.
pub const DIRECT_FLAG_DEFAULT: u32 = 0x0C3F;

/// Added to `ptDirectDiffuse.a` for a shaded surface pixel (`PT_DIRECT_ALPHA_VALID`).
pub const ALPHA_VALID: f32 = 1.0;
/// Added to `ptDirectDiffuse.a` when character-only lights are OFF
/// (`PT_DIRECT_ALPHA_CHAR_LIGHTS_OFF`).
pub const ALPHA_CHAR_LIGHTS_OFF: f32 = 2.0;
/// TL_PS: `charLightsOff = ptDirectDiffuse.a >= 1.5` (`PT_DIRECT_ALPHA_CHAR_OFF_THRESHOLD`).
pub const ALPHA_CHAR_OFF_THRESHOLD: f32 = 1.5;

/// Telemetry slot: magic `'PDT1'` (`InterlockedOr`).
pub const TM_MAGIC: u32 = 0;
/// Telemetry slot: last frame index written (plain store).
pub const TM_FRAME: u32 = 1;
/// Telemetry slot: valid (non-sky, non-skipped) pixels.
pub const TM_VALID_PIXELS: u32 = 2;
/// Telemetry slot: sun rays traced against the near TLAS.
pub const TM_SUN_RAYS_NEAR: u32 = 3;
/// Telemetry slot: sun rays traced against the far TLAS.
pub const TM_SUN_RAYS_FAR: u32 = 4;
/// Telemetry slot: sun rays blocked in the near TLAS.
pub const TM_SUN_NEAR_HITS: u32 = 5;
/// Telemetry slot: near missed, far blocked.
pub const TM_SUN_FAR_HITS: u32 = 6;
/// Telemetry slot: both TLAS missed (lit).
pub const TM_SUN_LIT: u32 = 7;
/// Telemetry slot: valid initial local-light candidates.
pub const TM_LOCAL_CANDIDATES: u32 = 8;
/// Telemetry slot: pixels with a valid initial reservoir.
pub const TM_LOCAL_INIT_VALID: u32 = 9;
/// Telemetry slot: initial samples found occluded.
pub const TM_LOCAL_INIT_OCCLUDED: u32 = 10;
/// Telemetry slot: pixels whose temporal neighbor was accepted.
pub const TM_TEMPORAL_REUSED: u32 = 11;
/// Telemetry slot: pixels with a valid reservoir after spatial reuse.
pub const TM_SPATIAL_VALID: u32 = 12;
/// Telemetry slot: local-light final shading rays.
pub const TM_LOCAL_SHADE_RAYS: u32 = 13;
/// Telemetry slot: local-light final shading rays that were unoccluded.
pub const TM_LOCAL_SHADE_LIT: u32 = 14;
/// Telemetry slot: CHAR_ONLY candidates not sampled here (left to TL_PS, or off).
pub const TM_CHAR_ONLY_SKIPPED: u32 = 15;
/// Telemetry slot: non-finite outputs replaced by zero.
pub const TM_NAN_REJECTED: u32 = 16;
/// Telemetry slot: pixels that evaluated the sun.
pub const TM_SUN_PIXELS: u32 = 17;
/// Number of `u32` telemetry slots.
pub const TM_SLOTS: u32 = 64;
/// `'PDT1'` little-endian.
pub const TM_MAGIC_VALUE: u32 = 0x3154_4450;

// Internal consistency of the mirrored numbers (the header comments state these identities).
const _: () = assert!(PIXELS == WIDTH * HEIGHT);
const _: () = assert!(RESERVOIR_ROW_PITCH == WIDTH.div_ceil(RESERVOIR_BLOCK) * 256);
const _: () =
    assert!(RESERVOIR_ARRAY_PITCH == RESERVOIR_ROW_PITCH * HEIGHT.div_ceil(RESERVOIR_BLOCK));
const _: () = assert!(
    RESERVOIR_BYTES
        == RESERVOIR_ARRAYS as u64 * RESERVOIR_ARRAY_PITCH as u64 * RESERVOIR_STRIDE as u64
);
const _: () =
    assert!(SURFACE_BYTES == SURFACE_ARRAYS as u64 * PIXELS as u64 * SURFACE_STRIDE as u64);
const _: () = assert!(OUTPUT_BYTES == PIXELS as u64 * OUTPUT_BYTES_PER_PIXEL as u64);
const _: () = assert!(NEIGHBOR_OFFSET_COUNT.is_power_of_two());
const _: () = assert!(NEIGHBOR_OFFSET_MASK == NEIGHBOR_OFFSET_COUNT - 1);
const _: () = assert!(TELEMETRY_BYTES == TM_SLOTS * 4);
const _: () = assert!(SUN_LIGHT_ID >= PL_RECORDS);
const _: () = assert!(
    DIRECT_FLAG_DEFAULT
        == (DIRECT_FLAG_ENABLE_SUN
            | DIRECT_FLAG_ENABLE_LOCAL
            | DIRECT_FLAG_CHAR_ONLY_LIGHTS
            | DIRECT_FLAG_TEMPORAL
            | DIRECT_FLAG_SPATIAL
            | DIRECT_FLAG_BOILING_FILTER
            | DIRECT_FLAG_SKIN_WRAP
            | DIRECT_FLAG_SPOT_CONE)
);
const _: () = assert!(
    DIRECT_FLAG_KNOWN_MASK
        == (DIRECT_FLAG_DEFAULT
            | DIRECT_FLAG_USE_MOTION_VECTORS
            | DIRECT_FLAG_LOCAL_FAR_TLAS
            | DIRECT_FLAG_TELEMETRY
            | DIRECT_FLAG_HISTORY_VALID
            | DIRECT_FLAG_F0_TEXTURE
            | DIRECT_FLAG_PROJECTOR
            | DIRECT_FLAG_REGION_TABLE)
);
const _: () = assert!(ALPHA_VALID < ALPHA_CHAR_OFF_THRESHOLD);
const _: () = assert!(ALPHA_CHAR_OFF_THRESHOLD < ALPHA_CHAR_LIGHTS_OFF);

/// Every integer `#define` of `pt_direct_abi.hlsli` next to the Rust constant that mirrors it.
///
/// The cross-language test asserts that this table and the header agree in both directions: every
/// integer define in the header has an entry here with the same value, and every entry here still
/// exists in the header.
pub const HLSL_DEFINES: &[(&str, u64)] = &[
    ("PT_DIRECT_WIDTH", WIDTH as u64),
    ("PT_DIRECT_HEIGHT", HEIGHT as u64),
    ("PT_DIRECT_PIXELS", PIXELS as u64),
    ("PT_DIRECT_RESERVOIR_BLOCK", RESERVOIR_BLOCK as u64),
    ("PT_DIRECT_RESERVOIR_ROW_PITCH", RESERVOIR_ROW_PITCH as u64),
    ("PT_DIRECT_RESERVOIR_ARRAY_PITCH", RESERVOIR_ARRAY_PITCH as u64),
    ("PT_DIRECT_RESERVOIR_STRIDE", RESERVOIR_STRIDE as u64),
    ("PT_DIRECT_RESERVOIR_ARRAYS", RESERVOIR_ARRAYS as u64),
    ("PT_DIRECT_RESERVOIR_BYTES", RESERVOIR_BYTES),
    ("PT_DIRECT_SURFACE_STRIDE", SURFACE_STRIDE as u64),
    ("PT_DIRECT_SURFACE_ARRAYS", SURFACE_ARRAYS as u64),
    ("PT_DIRECT_SURFACE_BYTES", SURFACE_BYTES),
    ("PT_DIRECT_OUTPUT_BYTES", OUTPUT_BYTES),
    ("PT_DIRECT_NEIGHBOR_OFFSET_COUNT", NEIGHBOR_OFFSET_COUNT as u64),
    ("PT_DIRECT_NEIGHBOR_OFFSET_MASK", NEIGHBOR_OFFSET_MASK as u64),
    ("PT_DIRECT_TELEMETRY_BYTES", TELEMETRY_BYTES as u64),
    ("PT_DIRECT_RESERVOIR_INIT", RESERVOIR_INIT as u64),
    ("PT_DIRECT_RESERVOIR_TEMPORAL", RESERVOIR_TEMPORAL as u64),
    ("PT_DIRECT_RESERVOIR_SPATIAL", RESERVOIR_SPATIAL as u64),
    ("PT_DIRECT_PL_RECORDS", PL_RECORDS as u64),
    ("PT_DIRECT_PL_STRIDE", PL_STRIDE as u64),
    ("PT_DIRECT_PL_PALETTE_ENTRIES", PL_PALETTE_ENTRIES as u64),
    ("PT_DIRECT_PL_KIND_POINT", PL_KIND_POINT as u64),
    ("PT_DIRECT_PL_KIND_SPOT", PL_KIND_SPOT as u64),
    ("PT_DIRECT_PL_KIND_CAPSULE", PL_KIND_CAPSULE as u64),
    ("PT_DIRECT_PL_FLAG_CHAR_ONLY", PL_FLAG_CHAR_ONLY as u64),
    ("PT_DIRECT_PL_FLAG_REGION_FADE", PL_FLAG_REGION_FADE as u64),
    ("PT_DIRECT_PL_FLAG_INV_REGION_FADE", PL_FLAG_INV_REGION_FADE as u64),
    ("PT_DIRECT_SUN_LIGHT_ID", SUN_LIGHT_ID as u64),
    ("DIRECT_FLAG_ENABLE_SUN", DIRECT_FLAG_ENABLE_SUN as u64),
    ("DIRECT_FLAG_ENABLE_LOCAL", DIRECT_FLAG_ENABLE_LOCAL as u64),
    ("DIRECT_FLAG_CHAR_ONLY_LIGHTS", DIRECT_FLAG_CHAR_ONLY_LIGHTS as u64),
    ("DIRECT_FLAG_TEMPORAL", DIRECT_FLAG_TEMPORAL as u64),
    ("DIRECT_FLAG_SPATIAL", DIRECT_FLAG_SPATIAL as u64),
    ("DIRECT_FLAG_BOILING_FILTER", DIRECT_FLAG_BOILING_FILTER as u64),
    ("DIRECT_FLAG_USE_MOTION_VECTORS", DIRECT_FLAG_USE_MOTION_VECTORS as u64),
    ("DIRECT_FLAG_LOCAL_FAR_TLAS", DIRECT_FLAG_LOCAL_FAR_TLAS as u64),
    ("DIRECT_FLAG_TELEMETRY", DIRECT_FLAG_TELEMETRY as u64),
    ("DIRECT_FLAG_HISTORY_VALID", DIRECT_FLAG_HISTORY_VALID as u64),
    ("DIRECT_FLAG_SKIN_WRAP", DIRECT_FLAG_SKIN_WRAP as u64),
    ("DIRECT_FLAG_SPOT_CONE", DIRECT_FLAG_SPOT_CONE as u64),
    ("DIRECT_FLAG_F0_TEXTURE", DIRECT_FLAG_F0_TEXTURE as u64),
    ("DIRECT_FLAG_PROJECTOR", DIRECT_FLAG_PROJECTOR as u64),
    ("DIRECT_FLAG_REGION_TABLE", DIRECT_FLAG_REGION_TABLE as u64),
    ("DIRECT_FLAG_KNOWN_MASK", DIRECT_FLAG_KNOWN_MASK as u64),
    ("DIRECT_FLAG_DEFAULT", DIRECT_FLAG_DEFAULT as u64),
    ("PT_DIRECT_HMARGS_CHAR_ONLY_LIGHTS_BIT", HMARGS_DIRECT_CHAR_ONLY_LIGHTS_BIT as u64),
    ("PT_DIRECT_TM_MAGIC", TM_MAGIC as u64),
    ("PT_DIRECT_TM_FRAME", TM_FRAME as u64),
    ("PT_DIRECT_TM_VALID_PIXELS", TM_VALID_PIXELS as u64),
    ("PT_DIRECT_TM_SUN_RAYS_NEAR", TM_SUN_RAYS_NEAR as u64),
    ("PT_DIRECT_TM_SUN_RAYS_FAR", TM_SUN_RAYS_FAR as u64),
    ("PT_DIRECT_TM_SUN_NEAR_HITS", TM_SUN_NEAR_HITS as u64),
    ("PT_DIRECT_TM_SUN_FAR_HITS", TM_SUN_FAR_HITS as u64),
    ("PT_DIRECT_TM_SUN_LIT", TM_SUN_LIT as u64),
    ("PT_DIRECT_TM_LOCAL_CANDIDATES", TM_LOCAL_CANDIDATES as u64),
    ("PT_DIRECT_TM_LOCAL_INIT_VALID", TM_LOCAL_INIT_VALID as u64),
    ("PT_DIRECT_TM_LOCAL_INIT_OCCLUDED", TM_LOCAL_INIT_OCCLUDED as u64),
    ("PT_DIRECT_TM_TEMPORAL_REUSED", TM_TEMPORAL_REUSED as u64),
    ("PT_DIRECT_TM_SPATIAL_VALID", TM_SPATIAL_VALID as u64),
    ("PT_DIRECT_TM_LOCAL_SHADE_RAYS", TM_LOCAL_SHADE_RAYS as u64),
    ("PT_DIRECT_TM_LOCAL_SHADE_LIT", TM_LOCAL_SHADE_LIT as u64),
    ("PT_DIRECT_TM_CHAR_ONLY_SKIPPED", TM_CHAR_ONLY_SKIPPED as u64),
    ("PT_DIRECT_TM_NAN_REJECTED", TM_NAN_REJECTED as u64),
    ("PT_DIRECT_TM_SUN_PIXELS", TM_SUN_PIXELS as u64),
    ("PT_DIRECT_TM_SLOTS", TM_SLOTS as u64),
    ("PT_DIRECT_TM_MAGIC_VALUE", TM_MAGIC_VALUE as u64),
];

/// Every float `#define` of `pt_direct_abi.hlsli` (literals such as `1.5f`) next to the Rust
/// constant that mirrors it; checked in both directions like [`HLSL_DEFINES`].
pub const HLSL_FLOAT_DEFINES: &[(&str, f32)] = &[
    ("PT_DIRECT_ALPHA_VALID", ALPHA_VALID),
    ("PT_DIRECT_ALPHA_CHAR_LIGHTS_OFF", ALPHA_CHAR_LIGHTS_OFF),
    ("PT_DIRECT_ALPHA_CHAR_OFF_THRESHOLD", ALPHA_CHAR_OFF_THRESHOLD),
];

// -------------------------------------------------------------------------------------------------
// Binding slots
// -------------------------------------------------------------------------------------------------

/// Register space of every compute-pass binding.
pub const COMPUTE_SPACE: u32 = 0;
/// `b0`: [`PtDirectDiCb`] (root CBV).
pub const CBV_PT_DIRECT_CB: u32 = 0;

/// `t0` `Texture2D<float>` depth (97612ada, `R24_UNORM_X8_TYPELESS`).
pub const SRV_DEPTH: u32 = 0;
/// `t1` `Texture2D<float4>` diffNorm (60016d51, oct24 normal + roughness).
pub const SRV_DIFF_NORM: u32 = 1;
/// `t2` `Texture2D<float4>` gb0 (e9e9744b, linear albedo + matId).
pub const SRV_GB0: u32 = 2;
/// `t3` `ByteAddressBuffer` plRecords (guest t47, 248 x 512 B).
pub const SRV_PL_RECORDS: u32 = 3;
/// `t4` `ByteAddressBuffer` plPalette (guest t55, 384 x 16 B).
pub const SRV_PL_PALETTE: u32 = 4;
/// `t5` `RaytracingAccelerationStructure` ptSceneNear (TLAS).
pub const SRV_SCENE_NEAR: u32 = 5;
/// `t6` `RaytracingAccelerationStructure` ptSceneFar (TLAS).
pub const SRV_SCENE_FAR: u32 = 6;
/// `t7` `Buffer<float2>` neighborOffsets (`R8G8_SNORM`, 8192 entries).
pub const SRV_NEIGHBOR_OFFSETS: u32 = 7;
/// `t8` `Texture2D<float2>` motionVectors (optional, `DIRECT_FLAG_USE_MOTION_VECTORS`; pixels,
/// previous = current + mv).
pub const SRV_MOTION_VECTORS: u32 = 8;
/// `t9` `Texture2D<float4>` specF0 (optional, `DIRECT_FLAG_F0_TEXTURE`; the texture TL_PS reads
/// as t26 space2, `F0 = x^2 * (2 - x^2)` per channel).
pub const SRV_SPEC_F0: u32 = 9;
/// `t10` `ByteAddressBuffer` projSlots (optional, `DIRECT_FLAG_PROJECTOR`; 248 x `uint2`).
pub const SRV_PROJ_SLOTS: u32 = 10;
/// `t11` `Texture2D<uint4>` flagsTex (optional, `DIRECT_FLAG_REGION_TABLE`; TL_PS 0/54 guest t120).
pub const SRV_FLAGS_TEX: u32 = 11;
/// `t12` `Texture2D<float4>` regionFadeTex (optional, `DIRECT_FLAG_REGION_TABLE`; TL_PS 0/160 guest t49).
pub const SRV_REGION_FADE_TEX: u32 = 12;
/// Size of the SRV descriptor table (`t0..=t12`).
pub const SRV_COUNT: u32 = 13;

/// `u0` `RWStructuredBuffer<PtDiPackedReservoir>` reservoirs (3 arrays).
pub const UAV_RESERVOIRS: u32 = 0;
/// `u1` `RWStructuredBuffer<PtDirectPackedSurface>` surfaces (2 arrays).
pub const UAV_SURFACES: u32 = 1;
/// `u2` `RWTexture2D<float4>` ptDirectDiffuse.
pub const UAV_PT_DIRECT_DIFFUSE: u32 = 2;
/// `u3` `RWTexture2D<float4>` ptDirectSpecular.
pub const UAV_PT_DIRECT_SPECULAR: u32 = 3;
/// `u4` `RWByteAddressBuffer` telemetry (256 B).
pub const UAV_TELEMETRY: u32 = 4;
/// Size of the UAV descriptor table (`u0..=u4`).
pub const UAV_COUNT: u32 = 5;

/// Register space of the TL_PS consumer bindings.
pub const TL_PS_SPACE: u32 = 1;
/// TL_PS `t244, space1`: ptDirectDiffuse.
pub const TL_PS_SRV_PT_DIRECT_DIFFUSE: u32 = 244;
/// TL_PS `t245, space1`: ptDirectSpecular.
pub const TL_PS_SRV_PT_DIRECT_SPECULAR: u32 = 245;

// The two consumer SRVs must stay contiguous for the single-range descriptor table.
const _: () = assert!(TL_PS_SRV_PT_DIRECT_SPECULAR == TL_PS_SRV_PT_DIRECT_DIFFUSE + 1);

// =================================================================================================
// 2. Constant buffer
// =================================================================================================

/// `sizeof(PtDirectDiCB)`: 28 rows of 16 bytes.
pub const CB_BYTES: usize = 448;
/// Size the constant buffer is bound with (CBV sizes are multiples of 256).
pub const CB_CBV_BYTES: usize = 512;

/// One field of [`PtDirectDiCb`]; see [`CB_FIELDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CbField {
    /// Rust field name.
    pub name: &'static str,
    /// Field name in the HLSL `PtDirectDiCB` struct.
    pub hlsl_name: &'static str,
    /// Byte offset (identical in HLSL and Rust).
    pub offset: usize,
    /// Byte size (16 for `float4`, 4 for `uint` / `float`).
    pub size: usize,
}

/// Little-endian (de)serialisation of the three field types the constant buffer uses.
trait CbValue: Copy {
    fn put(self, out: &mut [u8]);
    fn get(bytes: &[u8]) -> Self;
    fn finite(self) -> bool;
}

impl CbValue for u32 {
    fn put(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }

    fn get(bytes: &[u8]) -> Self {
        let mut word = [0u8; 4];
        word.copy_from_slice(bytes);
        u32::from_le_bytes(word)
    }

    fn finite(self) -> bool {
        true
    }
}

impl CbValue for f32 {
    fn put(self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_le_bytes());
    }

    fn get(bytes: &[u8]) -> Self {
        let mut word = [0u8; 4];
        word.copy_from_slice(bytes);
        f32::from_le_bytes(word)
    }

    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl CbValue for [f32; 4] {
    fn put(self, out: &mut [u8]) {
        for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(self) {
            *chunk = value.to_le_bytes();
        }
    }

    fn get(bytes: &[u8]) -> Self {
        let mut value = [0.0f32; 4];
        for (dst, chunk) in value.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
        }
        value
    }

    fn finite(self) -> bool {
        self.iter().all(|v| v.is_finite())
    }
}

/// Declares [`PtDirectDiCb`] from one table so that the struct, the compile-time offset asserts,
/// [`CB_FIELDS`], `to_bytes`, `from_bytes` and the finiteness scan cannot drift apart.
///
/// Row syntax: `rust_field @ offset: type = "hlslName";`
macro_rules! pt_direct_cb {
    ($( $(#[$meta:meta])* $field:ident @ $offset:literal : $ty:ty = $hlsl:literal; )+) => {
        /// Mirror of the HLSL `PtDirectDiCB` (b0, space0): 448 bytes, bound as a 512-byte CBV.
        ///
        /// All positions are camera-relative (the space plRecords positions are stored in).
        /// Camera packing, same as the host words the G shaders already use:
        ///
        /// ```text
        /// linearZ  = camA.x / ((camA.y + 1) - depth)
        /// rayDir.x = camA.z * ndc.x + camA.w * ndc.y + camB.x
        /// rayDir.y = camB.y * ndc.x + camB.z * ndc.y + camB.w
        /// rayDir.z = camC.x * ndc.x + camC.y * ndc.y + camC.z
        /// posRel   = rayDir * linearZ;  ndc = (2 * (px + 0.5) / w - 1, 1 - 2 * (py + 0.5) / h)
        /// ```
        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct PtDirectDiCb {
            $( $(#[$meta])* pub $field: $ty, )+
        }

        $( const _: () = assert!(offset_of!(PtDirectDiCb, $field) == $offset); )+

        /// Every [`PtDirectDiCb`] field in declaration order with its HLSL name, offset and size.
        pub const CB_FIELDS: &[CbField] = &[
            $( CbField {
                name: stringify!($field),
                hlsl_name: $hlsl,
                offset: $offset,
                size: size_of::<$ty>(),
            }, )+
        ];

        impl PtDirectDiCb {
            /// Serialises the buffer field by field, little-endian, at the HLSL offsets.
            #[must_use]
            pub fn to_bytes(&self) -> [u8; CB_BYTES] {
                let mut out = [0u8; CB_BYTES];
                $( <$ty as CbValue>::put(
                    self.$field,
                    &mut out[$offset..$offset + size_of::<$ty>()],
                ); )+
                out
            }

            /// Inverse of [`PtDirectDiCb::to_bytes`] (bit-exact, including NaN payloads).
            #[must_use]
            pub fn from_bytes(bytes: &[u8; CB_BYTES]) -> Self {
                Self {
                    $( $field: <$ty as CbValue>::get(&bytes[$offset..$offset + size_of::<$ty>()]), )+
                }
            }

            /// Rust names of the float fields that hold a NaN or an infinity.
            #[must_use]
            pub fn non_finite_fields(&self) -> Vec<&'static str> {
                let mut fields = Vec::new();
                $( if !<$ty as CbValue>::finite(self.$field) {
                    fields.push(stringify!($field));
                } )+
                fields
            }
        }
    };
}

pt_direct_cb! {
    /// Current camera, row A.
    cam_a @ 0: [f32; 4] = "camA";
    /// Current camera, row B.
    cam_b @ 16: [f32; 4] = "camB";
    /// Current camera, row C (w unused).
    cam_c @ 32: [f32; 4] = "camC";
    /// x,y = width,height (1920,1088); z,w = 1/width,1/height.
    cam_d @ 48: [f32; 4] = "camD";
    /// Previous camera, row A.
    prev_cam_a @ 64: [f32; 4] = "prevCamA";
    /// Previous camera, row B.
    prev_cam_b @ 80: [f32; 4] = "prevCamB";
    /// Previous camera, row C.
    prev_cam_c @ 96: [f32; 4] = "prevCamC";
    /// xyz = prevCamPos - curCamPos (w unused).
    prev_cam_delta @ 112: [f32; 4] = "prevCamDelta";
    /// Camera reprojection row 0 (used when `DIRECT_FLAG_USE_MOTION_VECTORS` is clear).
    prev_from_cur0 @ 128: [f32; 4] = "prevFromCur0";
    /// Camera reprojection row 1.
    prev_from_cur1 @ 144: [f32; 4] = "prevFromCur1";
    /// Camera reprojection row 2 (yields the previous linear view depth).
    prev_from_cur2 @ 160: [f32; 4] = "prevFromCur2";
    /// xyz: added to camera-relative positions to get TLAS-space origins; w unused.
    tlas_origin_offset @ 176: [f32; 4] = "tlasOriginOffset";
    /// xyz: unit direction TO the sun; w: solar disk angular radius in radians (default 0.00465).
    sun_dir_and_radius @ 192: [f32; 4] = "sunDirAndRadius";
    /// rgb: scene-linear sun irradiance on a sun-facing surface; w: regionFade
    /// (1 exterior .. 0 interior).
    sun_irradiance_and_fade @ 208: [f32; 4] = "sunIrradianceAndFade";
    /// Frame counter (see [`FrameSequencer`]).
    frame_index @ 224: u32 = "frameIndex";
    /// `DIRECT_FLAG_*`.
    flags @ 228: u32 = "flags";
    /// 1..=8 solar disk samples per pixel (default 1; pairs when even).
    sun_sample_count @ 232: u32 = "sunSampleCount";
    /// 1..=32 uniform local-light candidates per pixel (default 16).
    local_initial_samples @ 236: u32 = "localInitialSamples";
    /// [`RESERVOIR_ROW_PITCH`].
    reservoir_block_row_pitch @ 240: u32 = "reservoirBlockRowPitch";
    /// [`RESERVOIR_ARRAY_PITCH`].
    reservoir_array_pitch @ 244: u32 = "reservoirArrayPitch";
    /// [`NEIGHBOR_OFFSET_MASK`].
    neighbor_offset_mask @ 248: u32 = "neighborOffsetMask";
    /// [`PL_RECORDS`].
    light_count @ 252: u32 = "lightCount";
    /// 0/1, swaps every frame.
    surface_cur_index @ 256: u32 = "surfaceCurIndex";
    /// `1 - surface_cur_index`.
    surface_prev_index @ 260: u32 = "surfacePrevIndex";
    /// Default 4.
    num_spatial_samples @ 264: u32 = "numSpatialSamples";
    /// Default 8.
    num_disocclusion_boost_samples @ 268: u32 = "numDisocclusionBoostSamples";
    /// Default 20.
    max_history_length @ 272: u32 = "maxHistoryLength";
    /// `PT_DI_BIAS_CORRECTION_*` (default 3 = RAY_TRACED, unbiased).
    temporal_bias_correction @ 276: u32 = "temporalBiasCorrection";
    /// `PT_DI_BIAS_CORRECTION_*` (default 3 = RAY_TRACED, unbiased).
    spatial_bias_correction @ 280: u32 = "spatialBiasCorrection";
    /// Bit i set: gb0 matId i uses the skin wrap term. The header documents no default; this
    /// crate defaults it to 0 (no matId), which makes `DIRECT_FLAG_SKIN_WRAP` a no-op until the
    /// host fills it in.
    skin_mat_id_mask @ 284: u32 = "skinMatIdMask";
    /// Default 0.1.
    temporal_depth_threshold @ 288: f32 = "temporalDepthThreshold";
    /// Default 0.5.
    temporal_normal_threshold @ 292: f32 = "temporalNormalThreshold";
    /// Default 0.1.
    spatial_depth_threshold @ 296: f32 = "spatialDepthThreshold";
    /// Default 0.5.
    spatial_normal_threshold @ 300: f32 = "spatialNormalThreshold";
    /// Default 32 pixels.
    spatial_sampling_radius @ 304: f32 = "spatialSamplingRadius";
    /// Default 0.2.
    boiling_filter_strength @ 308: f32 = "boilingFilterStrength";
    /// Default 0.01 (scaled by distance, see `PtDirectRayOrigin`).
    ray_bias @ 312: f32 = "rayBias";
    /// Default 0.04.
    default_f0 @ 316: f32 = "defaultF0";
    /// Extent of the near TLAS along a sun ray (default 1000).
    sun_t_max_near @ 320: f32 = "sunTMaxNear";
    /// Default 10000.
    sun_t_max_far @ 324: f32 = "sunTMaxFar";
    /// Default 1.
    local_intensity_scale @ 328: f32 = "localIntensityScale";
    /// Default 1.
    sun_intensity_scale @ 332: f32 = "sunIntensityScale";
    /// Default 0xE5 (stricter alternative 0xC0).
    near_mask_sun @ 336: u32 = "nearMaskSun";
    /// Default 0xA0 (stricter alternative 0xFF). Mandatory for the sun: a near-only miss is never
    /// treated as clear sky.
    far_mask_sun @ 340: u32 = "farMaskSun";
    /// Default 0xE5.
    near_mask_local @ 344: u32 = "nearMaskLocal";
    /// Default 0xA0 (used with `DIRECT_FLAG_LOCAL_FAR_TLAS`).
    far_mask_local @ 348: u32 = "farMaskLocal";
    /// Default 0.5.
    skin_wrap @ 352: f32 = "skinWrap";
    /// Default 0.25.
    skin_scatter_weight @ 356: f32 = "skinScatterWeight";
    /// Bit i set: matId i gets no direct lighting (default: 4, 23, 24 emissive).
    skip_mat_id_mask @ 360: u32 = "skipMatIdMask";
    /// Count of bound per-pixel region mask textures (0..=2; used with `DIRECT_FLAG_REGION_TABLE`).
    region_count @ 364: u32 = "regionCount";
    /// Reserved, zero.
    reserved1 @ 368: [f32; 4] = "reserved1";
    /// Reserved, zero.
    reserved2 @ 384: [f32; 4] = "reserved2";
    /// Reserved, zero.
    reserved3 @ 400: [f32; 4] = "reserved3";
    /// Reserved, zero.
    reserved4 @ 416: [f32; 4] = "reserved4";
    /// Reserved, zero.
    reserved5 @ 432: [f32; 4] = "reserved5";
}

/// The name this struct had before the lead's canonical `PtDirectDiCB` naming.
pub type PtDirectCb = PtDirectDiCb;

const _: () = assert!(core::mem::size_of::<PtDirectDiCb>() == 448);
const _: () = assert!(core::mem::size_of::<PtDirectDiCb>() == CB_BYTES);
const _: () = assert!(core::mem::align_of::<PtDirectDiCb>() == 4);
const _: () = assert!(CB_CBV_BYTES >= CB_BYTES && CB_CBV_BYTES.is_multiple_of(256));

/// The field table tiles `0..448` with no gap and no overlap, and no `float4` straddles a
/// 16-byte row (so HLSL cbuffer packing cannot insert padding the Rust struct does not have).
const fn cb_fields_tile_the_buffer() -> bool {
    let mut cursor = 0;
    let mut i = 0;
    while i < CB_FIELDS.len() {
        let field = &CB_FIELDS[i];
        if field.offset != cursor {
            return false;
        }
        if field.offset / 16 != (field.offset + field.size - 1) / 16 {
            return false;
        }
        cursor += field.size;
        i += 1;
    }
    cursor == CB_BYTES
}
const _: () = assert!(cb_fields_tile_the_buffer());

/// Default solar disk angular radius in radians.
pub const DEFAULT_SOLAR_RADIUS: f32 = 0.00465;
/// Default `skipMatIdMask`: matIds 4, 23 and 24 (emissive) get no direct lighting.
pub const DEFAULT_SKIP_MAT_ID_MASK: u32 = (1 << 4) | (1 << 23) | (1 << 24);
/// Default TLAS instance mask for near-TLAS rays (sun and local).
pub const DEFAULT_NEAR_MASK: u32 = 0xE5;
/// Default TLAS instance mask for far-TLAS rays (sun and local).
pub const DEFAULT_FAR_MASK: u32 = 0xA0;
/// Highest valid `PT_DI_BIAS_CORRECTION_*` value (3 = RAY_TRACED).
pub const BIAS_CORRECTION_MAX: u32 = 3;
/// Upper bound of `sunSampleCount`.
pub const SUN_SAMPLE_COUNT_MAX: u32 = 8;
/// Upper bound of `localInitialSamples`.
pub const LOCAL_INITIAL_SAMPLES_MAX: u32 = 32;
/// Upper bound accepted for the solar disk angular radius (radians).
pub const SOLAR_RADIUS_MAX: f32 = 0.1;
/// Tolerance on `|sunDir|` when the sun is enabled.
pub const SUN_DIRECTION_TOLERANCE: f64 = 1e-3;

impl Default for PtDirectDiCb {
    /// The documented defaults. Camera rows, reprojection rows, the TLAS origin offset and the
    /// sun irradiance are zero and must be filled by the host every frame.
    fn default() -> Self {
        Self {
            cam_a: [0.0; 4],
            cam_b: [0.0; 4],
            cam_c: [0.0; 4],
            cam_d: [1920.0, 1088.0, 1.0 / 1920.0, 1.0 / 1088.0],
            prev_cam_a: [0.0; 4],
            prev_cam_b: [0.0; 4],
            prev_cam_c: [0.0; 4],
            prev_cam_delta: [0.0; 4],
            prev_from_cur0: [0.0; 4],
            prev_from_cur1: [0.0; 4],
            prev_from_cur2: [0.0; 4],
            tlas_origin_offset: [0.0; 4],
            sun_dir_and_radius: [0.0, 0.0, 1.0, DEFAULT_SOLAR_RADIUS],
            sun_irradiance_and_fade: [0.0, 0.0, 0.0, 1.0],
            frame_index: 0,
            flags: DIRECT_FLAG_DEFAULT,
            sun_sample_count: 1,
            local_initial_samples: 16,
            reservoir_block_row_pitch: RESERVOIR_ROW_PITCH,
            reservoir_array_pitch: RESERVOIR_ARRAY_PITCH,
            neighbor_offset_mask: NEIGHBOR_OFFSET_MASK,
            light_count: PL_RECORDS,
            surface_cur_index: 0,
            surface_prev_index: 1,
            num_spatial_samples: 4,
            num_disocclusion_boost_samples: 8,
            max_history_length: 20,
            temporal_bias_correction: BIAS_CORRECTION_MAX,
            spatial_bias_correction: BIAS_CORRECTION_MAX,
            skin_mat_id_mask: 0,
            temporal_depth_threshold: 0.1,
            temporal_normal_threshold: 0.5,
            spatial_depth_threshold: 0.1,
            spatial_normal_threshold: 0.5,
            spatial_sampling_radius: 32.0,
            boiling_filter_strength: 0.2,
            ray_bias: 0.01,
            default_f0: 0.04,
            sun_t_max_near: 1000.0,
            sun_t_max_far: 10000.0,
            local_intensity_scale: 1.0,
            sun_intensity_scale: 1.0,
            near_mask_sun: DEFAULT_NEAR_MASK,
            far_mask_sun: DEFAULT_FAR_MASK,
            near_mask_local: DEFAULT_NEAR_MASK,
            far_mask_local: DEFAULT_FAR_MASK,
            skin_wrap: 0.5,
            skin_scatter_weight: 0.25,
            skip_mat_id_mask: DEFAULT_SKIP_MAT_ID_MASK,
            region_count: 0,
            reserved1: [0.0; 4],
            reserved2: [0.0; 4],
            reserved3: [0.0; 4],
            reserved4: [0.0; 4],
            reserved5: [0.0; 4],
        }
    }
}

/// A rule of [`PtDirectDiCb::validate`] that the buffer violates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CbError {
    /// Neither `DIRECT_FLAG_ENABLE_SUN` nor `DIRECT_FLAG_ENABLE_LOCAL` is set.
    NothingEnabled,
    /// `flags` has bits outside [`DIRECT_FLAG_KNOWN_MASK`].
    UnknownFlagBits { bits: u32 },
    /// A float field holds a NaN or an infinity.
    NonFinite { field: &'static str },
    /// The sun is enabled and `sunDirAndRadius.xyz` is not unit length (tolerance 1e-3).
    SunDirectionNotUnit { length: f64 },
    /// The solar disk angular radius is outside `(0, 0.1]`.
    SolarRadiusOutOfRange { radius: f32 },
    /// `sunSampleCount` is outside `1..=8`.
    SunSampleCountOutOfRange { count: u32 },
    /// `localInitialSamples` is outside `1..=32`.
    LocalInitialSamplesOutOfRange { count: u32 },
    /// The resolution passed to `validate_for_resolution` has no reservoir layout.
    InvalidResolution { width: u32, height: u32 },
    /// `reservoirBlockRowPitch` does not match the resolution.
    ReservoirRowPitchMismatch { expected: u32, actual: u32 },
    /// `reservoirArrayPitch` does not match the resolution.
    ReservoirArrayPitchMismatch { expected: u32, actual: u32 },
    /// `neighborOffsetMask` is not `2^k - 1` or exceeds the 8192-entry buffer.
    NeighborOffsetMaskInvalid { mask: u32 },
    /// `lightCount` exceeds the 248 plRecords.
    LightCountOutOfRange { count: u32 },
    /// `surfaceCurIndex` / `surfacePrevIndex` are not the two distinct values 0 and 1.
    SurfaceIndexInvalid { cur: u32, prev: u32 },
    /// `temporalBiasCorrection` is outside `0..=3`.
    TemporalBiasCorrectionOutOfRange { value: u32 },
    /// `spatialBiasCorrection` is outside `0..=3`.
    SpatialBiasCorrectionOutOfRange { value: u32 },
    /// The sun is enabled and `nearMaskSun` has no bit in the 8-bit instance mask.
    SunNearMaskZero,
    /// The sun is enabled and `farMaskSun` has no bit in the 8-bit instance mask. The far TLAS
    /// is mandatory for the sun: a near-only miss must never be treated as clear sky.
    SunFarMaskZero,
    /// The sun is enabled and not (`sunTMaxFar >= sunTMaxNear` and `sunTMaxFar > 0`).
    SunTMaxInvalid { near: f32, far: f32 },
    /// `regionFade` is outside `[0, 1]`.
    RegionFadeOutOfRange { fade: f32 },
}

impl fmt::Display for CbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NothingEnabled => {
                write!(f, "neither DIRECT_FLAG_ENABLE_SUN nor DIRECT_FLAG_ENABLE_LOCAL is set")
            }
            Self::UnknownFlagBits { bits } => write!(f, "unknown flag bits {bits:#x}"),
            Self::NonFinite { field } => write!(f, "field {field} is not finite"),
            Self::SunDirectionNotUnit { length } => {
                write!(f, "sun direction length {length} is not 1 (tolerance 1e-3)")
            }
            Self::SolarRadiusOutOfRange { radius } => {
                write!(f, "solar radius {radius} is outside (0, 0.1]")
            }
            Self::SunSampleCountOutOfRange { count } => {
                write!(f, "sunSampleCount {count} is outside 1..=8")
            }
            Self::LocalInitialSamplesOutOfRange { count } => {
                write!(f, "localInitialSamples {count} is outside 1..=32")
            }
            Self::InvalidResolution { width, height } => {
                write!(f, "resolution {width}x{height} has no reservoir layout")
            }
            Self::ReservoirRowPitchMismatch { expected, actual } => {
                write!(f, "reservoirBlockRowPitch {actual} != expected {expected}")
            }
            Self::ReservoirArrayPitchMismatch { expected, actual } => {
                write!(f, "reservoirArrayPitch {actual} != expected {expected}")
            }
            Self::NeighborOffsetMaskInvalid { mask } => {
                write!(f, "neighborOffsetMask {mask} is not 2^k - 1 within 8191")
            }
            Self::LightCountOutOfRange { count } => {
                write!(f, "lightCount {count} exceeds {PL_RECORDS} plRecords")
            }
            Self::SurfaceIndexInvalid { cur, prev } => {
                write!(f, "surface indices cur={cur} prev={prev} are not {{0,1}} and distinct")
            }
            Self::TemporalBiasCorrectionOutOfRange { value } => {
                write!(f, "temporalBiasCorrection {value} is outside 0..=3")
            }
            Self::SpatialBiasCorrectionOutOfRange { value } => {
                write!(f, "spatialBiasCorrection {value} is outside 0..=3")
            }
            Self::SunNearMaskZero => write!(f, "sun enabled with an empty nearMaskSun"),
            Self::SunFarMaskZero => write!(
                f,
                "sun enabled with an empty farMaskSun (a near-only miss is never clear sky)"
            ),
            Self::SunTMaxInvalid { near, far } => write!(
                f,
                "sun enabled with sunTMaxNear={near} sunTMaxFar={far} (need far >= near and far > 0)"
            ),
            Self::RegionFadeOutOfRange { fade } => {
                write!(f, "regionFade {fade} is outside [0, 1]")
            }
        }
    }
}

impl std::error::Error for CbError {}

/// `lo <= value <= hi`; false for NaN.
fn in_closed(value: f32, lo: f32, hi: f32) -> bool {
    value >= lo && value <= hi
}

/// `lo < value <= hi`; false for NaN.
fn in_open_closed(value: f32, lo: f32, hi: f32) -> bool {
    value > lo && value <= hi
}

impl PtDirectDiCb {
    /// Serialises into the 512-byte block the CBV is bound with (bytes 448.. are zero).
    #[must_use]
    pub fn to_cbv_bytes(&self) -> [u8; CB_CBV_BYTES] {
        let mut out = [0u8; CB_CBV_BYTES];
        out[..CB_BYTES].copy_from_slice(&self.to_bytes());
        out
    }

    /// True when `DIRECT_FLAG_ENABLE_SUN` is set.
    #[must_use]
    pub const fn sun_enabled(&self) -> bool {
        self.flags & DIRECT_FLAG_ENABLE_SUN != 0
    }

    /// True when `DIRECT_FLAG_ENABLE_LOCAL` is set.
    #[must_use]
    pub const fn local_enabled(&self) -> bool {
        self.flags & DIRECT_FLAG_ENABLE_LOCAL != 0
    }

    /// Sets `ENABLE_SUN`, clears `ENABLE_LOCAL`; every other flag bit and field is untouched.
    #[must_use]
    pub const fn with_sun_only(mut self) -> Self {
        self.flags = (self.flags | DIRECT_FLAG_ENABLE_SUN) & !DIRECT_FLAG_ENABLE_LOCAL;
        self
    }

    /// Sets `ENABLE_LOCAL`, clears `ENABLE_SUN`; every other flag bit and field is untouched.
    #[must_use]
    pub const fn with_local_only(mut self) -> Self {
        self.flags = (self.flags | DIRECT_FLAG_ENABLE_LOCAL) & !DIRECT_FLAG_ENABLE_SUN;
        self
    }

    /// Sets both `ENABLE_SUN` and `ENABLE_LOCAL`; every other flag bit and field is untouched.
    #[must_use]
    pub const fn with_sun_and_local(mut self) -> Self {
        self.flags |= DIRECT_FLAG_ENABLE_SUN | DIRECT_FLAG_ENABLE_LOCAL;
        self
    }

    /// Sets (`enabled`, the shipped look) or clears `DIRECT_FLAG_CHAR_ONLY_LIGHTS`; every other
    /// flag bit and field is untouched. The matching `hmArgs.y` bit lives outside this buffer:
    /// use [`apply_char_only_lights`] to update both words together.
    #[must_use]
    pub const fn with_char_only_lights(mut self, enabled: bool) -> Self {
        if enabled {
            self.flags |= DIRECT_FLAG_CHAR_ONLY_LIGHTS;
        } else {
            self.flags &= !DIRECT_FLAG_CHAR_ONLY_LIGHTS;
        }
        self
    }

    /// True when `DIRECT_FLAG_CHAR_ONLY_LIGHTS` is set (character-only lights ON).
    #[must_use]
    pub const fn char_only_lights_enabled(&self) -> bool {
        char_only_lights_enabled(self.flags)
    }

    /// [`PtDirectDiCb::validate_for_resolution`] at the ABI resolution 1920x1088.
    pub fn validate(&self) -> Result<(), Vec<CbError>> {
        self.validate_for_resolution(WIDTH, HEIGHT)
    }

    /// Checks every host-side rule and returns all violations (not just the first).
    ///
    /// Rules: finite floats everywhere; no unknown flag bits; at least one of SUN / LOCAL;
    /// solar radius in `(0, 0.1]`; `sunSampleCount` in `1..=8`; `localInitialSamples` in
    /// `1..=32`; reservoir pitches equal to [`ReservoirLayout::for_resolution`]; surface indices
    /// are 0 and 1 and differ; bias corrections in `0..=3`; `regionFade` in `[0, 1]`; and, when
    /// the sun is enabled, a unit sun direction (1e-3), non-empty near and far sun masks and
    /// `sunTMaxFar >= sunTMaxNear && sunTMaxFar > 0`.
    ///
    /// Two bounds checks go beyond the list in the job text because they guard out-of-bounds
    /// buffer reads: `neighborOffsetMask` must be `2^k - 1` and at most 8191, and `lightCount`
    /// must not exceed 248.
    pub fn validate_for_resolution(&self, width: u32, height: u32) -> Result<(), Vec<CbError>> {
        let mut errors = Vec::new();

        for field in self.non_finite_fields() {
            errors.push(CbError::NonFinite { field });
        }

        let unknown = self.flags & !DIRECT_FLAG_KNOWN_MASK;
        if unknown != 0 {
            errors.push(CbError::UnknownFlagBits { bits: unknown });
        }
        if !self.sun_enabled() && !self.local_enabled() {
            errors.push(CbError::NothingEnabled);
        }

        let radius = self.sun_dir_and_radius[3];
        if !in_open_closed(radius, 0.0, SOLAR_RADIUS_MAX) {
            errors.push(CbError::SolarRadiusOutOfRange { radius });
        }
        if !(1..=SUN_SAMPLE_COUNT_MAX).contains(&self.sun_sample_count) {
            errors.push(CbError::SunSampleCountOutOfRange { count: self.sun_sample_count });
        }
        if !(1..=LOCAL_INITIAL_SAMPLES_MAX).contains(&self.local_initial_samples) {
            errors.push(CbError::LocalInitialSamplesOutOfRange {
                count: self.local_initial_samples,
            });
        }

        match ReservoirLayout::for_resolution(width, height) {
            Some(layout) => {
                if self.reservoir_block_row_pitch != layout.block_row_pitch {
                    errors.push(CbError::ReservoirRowPitchMismatch {
                        expected: layout.block_row_pitch,
                        actual: self.reservoir_block_row_pitch,
                    });
                }
                if self.reservoir_array_pitch != layout.array_pitch {
                    errors.push(CbError::ReservoirArrayPitchMismatch {
                        expected: layout.array_pitch,
                        actual: self.reservoir_array_pitch,
                    });
                }
            }
            None => errors.push(CbError::InvalidResolution { width, height }),
        }

        let mask = self.neighbor_offset_mask;
        if mask > NEIGHBOR_OFFSET_MASK || !(mask + 1).is_power_of_two() {
            errors.push(CbError::NeighborOffsetMaskInvalid { mask });
        }
        if self.light_count > PL_RECORDS {
            errors.push(CbError::LightCountOutOfRange { count: self.light_count });
        }

        let (cur, prev) = (self.surface_cur_index, self.surface_prev_index);
        if cur > 1 || prev > 1 || cur == prev {
            errors.push(CbError::SurfaceIndexInvalid { cur, prev });
        }

        if self.temporal_bias_correction > BIAS_CORRECTION_MAX {
            errors.push(CbError::TemporalBiasCorrectionOutOfRange {
                value: self.temporal_bias_correction,
            });
        }
        if self.spatial_bias_correction > BIAS_CORRECTION_MAX {
            errors.push(CbError::SpatialBiasCorrectionOutOfRange {
                value: self.spatial_bias_correction,
            });
        }

        let fade = self.sun_irradiance_and_fade[3];
        if !in_closed(fade, 0.0, 1.0) {
            errors.push(CbError::RegionFadeOutOfRange { fade });
        }

        if self.sun_enabled() {
            let [x, y, z, _] = self.sun_dir_and_radius;
            let length =
                (f64::from(x).powi(2) + f64::from(y).powi(2) + f64::from(z).powi(2)).sqrt();
            let unit = (length - 1.0).abs() <= SUN_DIRECTION_TOLERANCE;
            if !unit {
                errors.push(CbError::SunDirectionNotUnit { length });
            }
            // TraceRay only uses the low 8 bits of the instance inclusion mask.
            if self.near_mask_sun & 0xFF == 0 {
                errors.push(CbError::SunNearMaskZero);
            }
            if self.far_mask_sun & 0xFF == 0 {
                errors.push(CbError::SunFarMaskZero);
            }
            let (near, far) = (self.sun_t_max_near, self.sun_t_max_far);
            let t_max_ok = far >= near && far > 0.0;
            if !t_max_ok {
                errors.push(CbError::SunTMaxInvalid { near, far });
            }
        }

        if errors.is_empty() { Ok(()) } else { Err(errors) }
    }
}

/// Mirror of the HLSL `PtDirectPackedSurface` (16 bytes), the element type of u1.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PtDirectPackedSurface {
    /// Linear view depth; `<= 0` marks sky / invalid.
    pub view_depth: f32,
    /// 16-bit octahedral `x | y << 16`.
    pub normal_oct: u32,
    /// `F0 R8 | G8 << 8 | B8 << 16` (UNORM, sqrt-encoded) `| matId << 24`.
    pub f0_mat: u32,
    /// `roughness UNORM8 | albedo luminance UNORM8 (sqrt-encoded) << 8 | flags << 16`
    /// (flag bit 0 skin, bit 1 skip).
    pub rough_flags: u32,
}

const _: () = assert!(size_of::<PtDirectPackedSurface>() == SURFACE_STRIDE as usize);
const _: () = assert!(offset_of!(PtDirectPackedSurface, view_depth) == 0);
const _: () = assert!(offset_of!(PtDirectPackedSurface, normal_oct) == 4);
const _: () = assert!(offset_of!(PtDirectPackedSurface, f0_mat) == 8);
const _: () = assert!(offset_of!(PtDirectPackedSurface, rough_flags) == 12);

/// `roughFlags >> 16` bit 0: the surface uses the skin wrap term.
pub const SURFACE_FLAG_SKIN: u32 = 1 << 0;
/// `roughFlags >> 16` bit 1: the surface gets no direct lighting.
pub const SURFACE_FLAG_SKIP: u32 = 1 << 1;

impl PtDirectPackedSurface {
    /// Little-endian serialisation, field by field.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        self.view_depth.put(&mut out[0..4]);
        self.normal_oct.put(&mut out[4..8]);
        self.f0_mat.put(&mut out[8..12]);
        self.rough_flags.put(&mut out[12..16]);
        out
    }

    /// Inverse of [`PtDirectPackedSurface::to_bytes`].
    #[must_use]
    pub fn from_bytes(bytes: &[u8; 16]) -> Self {
        Self {
            view_depth: f32::get(&bytes[0..4]),
            normal_oct: u32::get(&bytes[4..8]),
            f0_mat: u32::get(&bytes[8..12]),
            rough_flags: u32::get(&bytes[12..16]),
        }
    }

    /// `viewDepth <= 0` marks sky / invalid.
    #[must_use]
    pub fn is_sky(&self) -> bool {
        self.view_depth <= 0.0
    }

    /// gb0 material id (`f0Mat >> 24`).
    #[must_use]
    pub const fn mat_id(&self) -> u32 {
        self.f0_mat >> 24
    }

    /// `SURFACE_FLAG_*` bits (`roughFlags >> 16`).
    #[must_use]
    pub const fn surface_flags(&self) -> u32 {
        self.rough_flags >> 16
    }
}

// =================================================================================================
// 3. Sizing and reservoir addressing
// =================================================================================================

/// Standard 16x16 block-linear tiled reservoir index matching `PtDiReservoirIndex` in HLSL:
///
/// ```text
/// block    = (x / 16, y / 16)
/// in_block = (x % 16, y % 16)
/// index    = array_index * array_pitch + block.y * row_pitch + block.x * 256
///          + in_block.y * 16 + in_block.x
/// ```
///
/// Performs no bounds checking; arithmetic wraps like a GPU `uint`.
#[must_use]
pub const fn pt_di_reservoir_index(
    block_row_pitch: u32,
    array_pitch: u32,
    x: u32,
    y: u32,
    array_index: u32,
) -> u32 {
    let block_x = x / RESERVOIR_BLOCK;
    let block_y = y / RESERVOIR_BLOCK;
    let in_block_x = x % RESERVOIR_BLOCK;
    let in_block_y = y % RESERVOIR_BLOCK;
    array_index
        .wrapping_mul(array_pitch)
        .wrapping_add(block_y.wrapping_mul(block_row_pitch))
        .wrapping_add(block_x.wrapping_mul(RESERVOIR_BLOCK * RESERVOIR_BLOCK))
        .wrapping_add(in_block_y * RESERVOIR_BLOCK)
        .wrapping_add(in_block_x)
}

/// 16x16 block-linear tile layout of the reservoir buffer (u0) for one resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservoirLayout {
    /// Pixels per row.
    pub width: u32,
    /// Pixel rows.
    pub height: u32,
    /// `ceil(width / 16) * 256` (`reservoirBlockRowPitch`).
    pub block_row_pitch: u32,
    /// `block_row_pitch * ceil(height / 16)` (`reservoirArrayPitch`).
    pub array_pitch: u32,
}

impl ReservoirLayout {
    /// The ABI layout for 1920x1088.
    pub const PT_DIRECT: Self = match Self::for_resolution(WIDTH, HEIGHT) {
        Some(layout) => layout,
        None => panic!("1920x1088 must have a reservoir layout"),
    };

    /// Computes the layout, or `None` when a dimension is zero or the three arrays would not be
    /// addressable with a 32-bit element index.
    #[must_use]
    pub const fn for_resolution(width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let block_elements = (RESERVOIR_BLOCK * RESERVOIR_BLOCK) as u64;
        let row_pitch = width.div_ceil(RESERVOIR_BLOCK) as u64 * block_elements;
        let array_pitch = row_pitch * height.div_ceil(RESERVOIR_BLOCK) as u64;
        if array_pitch * RESERVOIR_ARRAYS as u64 > u32::MAX as u64 {
            return None;
        }
        Some(Self {
            width,
            height,
            block_row_pitch: row_pitch as u32,
            array_pitch: array_pitch as u32,
        })
    }

    /// Elements in all three arrays.
    #[must_use]
    pub const fn element_count(&self) -> u64 {
        self.array_pitch as u64 * RESERVOIR_ARRAYS as u64
    }

    /// Bytes of the whole buffer: 3 arrays x 24 B per element.
    #[must_use]
    pub const fn byte_size(&self) -> u64 {
        self.element_count() * RESERVOIR_STRIDE as u64
    }

    /// Element index of pixel `(x, y)` in reservoir array `array_index`
    /// ([`pt_di_reservoir_index`] with this layout's pitches).
    ///
    /// Precondition, unchecked as in HLSL: `x < width`, `y < height`, `array_index < 3`.
    #[must_use]
    pub const fn reservoir_pointer(&self, x: u32, y: u32, array_index: u32) -> u32 {
        pt_di_reservoir_index(
            self.block_row_pitch,
            self.array_pitch,
            x,
            y,
            array_index,
        )
    }

    /// [`ReservoirLayout::reservoir_pointer`] that returns `None` for an out-of-range pixel or
    /// array index.
    #[must_use]
    pub const fn reservoir_pointer_checked(&self, x: u32, y: u32, array_index: u32) -> Option<u32> {
        if x < self.width && y < self.height && array_index < RESERVOIR_ARRAYS {
            Some(self.reservoir_pointer(x, y, array_index))
        } else {
            None
        }
    }
}

const _: () = assert!(ReservoirLayout::PT_DIRECT.block_row_pitch == RESERVOIR_ROW_PITCH);
const _: () = assert!(ReservoirLayout::PT_DIRECT.array_pitch == RESERVOIR_ARRAY_PITCH);
const _: () = assert!(ReservoirLayout::PT_DIRECT.byte_size() == RESERVOIR_BYTES);

/// Linear layout of the surface buffer (u1): 2 arrays x `width * height` x 16 B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceLayout {
    /// Pixels per row.
    pub width: u32,
    /// Pixel rows.
    pub height: u32,
    /// `width * height`: elements per array.
    pub array_pitch: u32,
}

impl SurfaceLayout {
    /// The ABI layout for 1920x1088.
    pub const PT_DIRECT: Self = match Self::for_resolution(WIDTH, HEIGHT) {
        Some(layout) => layout,
        None => panic!("1920x1088 must have a surface layout"),
    };

    /// Computes the layout, or `None` when a dimension is zero or both arrays would not be
    /// addressable with a 32-bit element index.
    #[must_use]
    pub const fn for_resolution(width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let array_pitch = width as u64 * height as u64;
        if array_pitch * SURFACE_ARRAYS as u64 > u32::MAX as u64 {
            return None;
        }
        Some(Self { width, height, array_pitch: array_pitch as u32 })
    }

    /// Elements in both arrays.
    #[must_use]
    pub const fn element_count(&self) -> u64 {
        self.array_pitch as u64 * SURFACE_ARRAYS as u64
    }

    /// Bytes of the whole buffer: 2 arrays x 16 B per element.
    #[must_use]
    pub const fn byte_size(&self) -> u64 {
        self.element_count() * SURFACE_STRIDE as u64
    }

    /// `array * width * height + y * width + x`.
    ///
    /// Precondition, unchecked as in HLSL: `x < width`, `y < height`, `array_index < 2`.
    #[must_use]
    pub const fn surface_index(&self, x: u32, y: u32, array_index: u32) -> u32 {
        array_index
            .wrapping_mul(self.array_pitch)
            .wrapping_add(y.wrapping_mul(self.width))
            .wrapping_add(x)
    }
}

const _: () = assert!(SurfaceLayout::PT_DIRECT.byte_size() == SURFACE_BYTES);

/// Bytes of one `R16G16B16A16_FLOAT` output texture (single mip, no alignment padding).
#[must_use]
pub const fn output_texture_bytes(width: u32, height: u32) -> u64 {
    width as u64 * height as u64 * OUTPUT_BYTES_PER_PIXEL as u64
}

/// Dedicated GPU memory of the subsystem, in bytes (payload sizes; allocator alignment and the
/// 512-byte constant buffer upload are not included).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramBudget {
    /// u0 reservoirs.
    pub reservoir_bytes: u64,
    /// u1 surfaces.
    pub surface_bytes: u64,
    /// u2 ptDirectDiffuse.
    pub direct_diffuse_bytes: u64,
    /// u3 ptDirectSpecular.
    pub direct_specular_bytes: u64,
    /// t7 neighbor offsets (8192 x 2 B).
    pub neighbor_offset_bytes: u64,
    /// u4 telemetry.
    pub telemetry_bytes: u64,
}

impl VramBudget {
    /// The budget at the ABI resolution 1920x1088.
    pub const PT_DIRECT: Self = match Self::for_resolution(WIDTH, HEIGHT) {
        Some(budget) => budget,
        None => panic!("1920x1088 must have a VRAM budget"),
    };

    /// Computes the budget, or `None` when the resolution has no layout.
    #[must_use]
    pub const fn for_resolution(width: u32, height: u32) -> Option<Self> {
        let Some(reservoirs) = ReservoirLayout::for_resolution(width, height) else {
            return None;
        };
        let Some(surfaces) = SurfaceLayout::for_resolution(width, height) else {
            return None;
        };
        Some(Self {
            reservoir_bytes: reservoirs.byte_size(),
            surface_bytes: surfaces.byte_size(),
            direct_diffuse_bytes: output_texture_bytes(width, height),
            direct_specular_bytes: output_texture_bytes(width, height),
            neighbor_offset_bytes: NEIGHBOR_OFFSET_COUNT as u64 * NEIGHBOR_OFFSET_STRIDE as u64,
            telemetry_bytes: TELEMETRY_BYTES as u64,
        })
    }

    /// Sum of every buffer and texture.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.reservoir_bytes
            + self.surface_bytes
            + self.direct_diffuse_bytes
            + self.direct_specular_bytes
            + self.neighbor_offset_bytes
            + self.telemetry_bytes
    }
}

/// `Dispatch` arguments of the Init pass at 1920x1088 (`numthreads(8, 8, 1)`).
pub const DISPATCH_INIT: [u32; 3] = [240, 136, 1];
/// `Dispatch` arguments of the Temporal pass at 1920x1088 (`numthreads(16, 16, 1)`).
pub const DISPATCH_TEMPORAL: [u32; 3] = [120, 68, 1];
/// `Dispatch` arguments of the SpatialShade pass at 1920x1088 (`numthreads(8, 8, 1)`).
pub const DISPATCH_SPATIAL_SHADE: [u32; 3] = [240, 136, 1];

// =================================================================================================
// 4. Neighbor offsets
// =================================================================================================

/// Golden angle in radians: `pi * (3 - sqrt(5))` (Vogel 1979).
const VOGEL_GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;

/// Generates a deterministic low-discrepancy sequence of 2D offsets inside the unit disk, packed
/// as signed `R8G8_SNORM` pairs in `[-126, 126]`.
///
/// Combines golden-angle Vogel-disk azimuths with base-2 Van der Corput radical-inverse radii
/// (`r = sqrt(radical_inverse_2(i + 1))`), so both the full table and every contiguous window
/// sampled during spatial reuse cover the unit disk uniformly in area and angle without
/// rejection sampling. Scaling by `126.0` before rounding keeps every quantized `(x, y)` strictly
/// within the radius-127 disk (`x^2 + y^2 <= 127^2`) and symmetric around zero.
#[must_use]
pub fn neighbor_offsets(count: u32) -> Vec<[i8; 2]> {
    const SCALE: f64 = 126.0;
    const INV_2_POW_32: f64 = 1.0 / 4_294_967_296.0;
    let mut offsets = Vec::with_capacity(count as usize);
    for i in 0..count {
        let u = f64::from(i.wrapping_add(1).reverse_bits()) * INV_2_POW_32;
        let r = u.sqrt();
        let theta = (f64::from(i) + 0.5) * VOGEL_GOLDEN_ANGLE;
        let x = (r * theta.cos() * SCALE).round().clamp(-126.0, 126.0) as i8;
        let y = (r * theta.sin() * SCALE).round().clamp(-126.0, 126.0) as i8;
        offsets.push([x, y]);
    }
    offsets
}

/// [`neighbor_offsets`] as the raw `R8G8_SNORM` upload bytes (`count * 2` bytes).
#[must_use]
pub fn neighbor_offsets_snorm_bytes(count: u32) -> Vec<u8> {
    neighbor_offsets(count).into_iter().flat_map(|[x, y]| [x as u8, y as u8]).collect()
}

// =================================================================================================
// 5. Root-signature budget
// =================================================================================================

/// D3D12 hard limit of a root signature, in DWORDs.
pub const ROOT_DWORD_LIMIT: u32 = 64;
/// TL_PS budget target of the original job text, in DWORDs. Superseded by
/// [`TL_PS_BUDGET_APPROVED`]; kept so both numbers stay visible.
pub const TL_PS_BUDGET_TARGET: u32 = 56;
/// TL_PS budget approved by the lead on 2026-12-16 after the live cost turned out to be 57:
/// one 1-DWORD SRV descriptor table for `t244..=t245, space1`, 58 of 64 DWORDs in total.
pub const TL_PS_BUDGET_APPROVED: u32 = 58;
/// TL_PS root-signature cost as documented in RESUME.md / the job text.
///
/// Superseded: the lead confirmed [`TL_PS_ROOT_DWORDS_LIVE_V4`] (57) as the current cost.
pub const TL_PS_ROOT_DWORDS_ASSIGNMENT: u32 = 48;
/// TL_PS root-signature cost observed in `play.log` of vodka v4 `3f0068079ad5`:
/// `PT_LOCAL_METER graphics PSO armed ... cost=57 total=59 param=15 slot=244`
/// (57 existing DWORDs + 2 for the meter's root UAV descriptor = 59).
///
/// Confirmed by the lead as the current cost. It already exceeds the original 56-DWORD target,
/// which is why the approved budget is [`TL_PS_BUDGET_APPROVED`] (58).
pub const TL_PS_ROOT_DWORDS_LIVE_V4: u32 = 57;
/// Cost of the local meter's root UAV descriptor (`u244, space1`) when it is attached.
pub const TL_PS_METER_ROOT_UAV_DWORDS: u32 = 2;
/// Cost of the compute root signature: root CBV b0 (2) + SRV table (1) + UAV table (1).
pub const COMPUTE_ROOT_DWORDS: u32 = 4;

/// What a root descriptor or descriptor range points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorKind {
    /// Constant buffer view.
    ConstantBuffer,
    /// SRV of a buffer (structured / raw).
    BufferSrv,
    /// SRV of a `Texture2D`.
    Texture2dSrv,
    /// SRV of a raytracing acceleration structure.
    AccelerationStructureSrv,
    /// UAV of a buffer (structured / raw).
    BufferUav,
    /// UAV of a `RWTexture2D`.
    Texture2dUav,
}

impl DescriptorKind {
    /// D3D12 only allows CBVs, buffer SRVs / UAVs and acceleration structures as root
    /// descriptors; textures must live in a descriptor table.
    #[must_use]
    pub const fn allowed_as_root_descriptor(self) -> bool {
        !matches!(self, Self::Texture2dSrv | Self::Texture2dUav)
    }
}

/// One root parameter of the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootParam {
    /// A descriptor table: 1 DWORD regardless of how many ranges / descriptors it holds.
    DescriptorTable,
    /// Inline 32-bit constants: 1 DWORD each.
    Constants(u32),
    /// A root descriptor (64-bit GPU virtual address): 2 DWORDs.
    RootDescriptor(DescriptorKind),
}

/// Why a modelled root signature is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootSignatureError {
    /// Texture SRVs / UAVs cannot be root descriptors.
    TextureRootDescriptor { kind: DescriptorKind },
    /// A root-constants parameter needs at least one 32-bit value.
    EmptyConstants,
    /// The signature exceeds [`ROOT_DWORD_LIMIT`].
    OverLimit { dwords: u32 },
}

impl fmt::Display for RootSignatureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TextureRootDescriptor { kind } => {
                write!(f, "{kind:?} cannot be a root descriptor; use a descriptor table")
            }
            Self::EmptyConstants => write!(f, "root constants need at least one 32-bit value"),
            Self::OverLimit { dwords } => {
                write!(f, "root signature costs {dwords} DWORDs, limit is {ROOT_DWORD_LIMIT}")
            }
        }
    }
}

impl std::error::Error for RootSignatureError {}

impl RootParam {
    /// D3D12 cost in DWORDs: table = 1, constants = n, root descriptor = 2.
    pub const fn cost_dwords(self) -> Result<u32, RootSignatureError> {
        match self {
            Self::DescriptorTable => Ok(1),
            Self::Constants(0) => Err(RootSignatureError::EmptyConstants),
            Self::Constants(n) => Ok(n),
            Self::RootDescriptor(kind) => {
                if kind.allowed_as_root_descriptor() {
                    Ok(2)
                } else {
                    Err(RootSignatureError::TextureRootDescriptor { kind })
                }
            }
        }
    }
}

/// Total cost of a root signature; errors on an invalid parameter or when over 64 DWORDs.
pub fn root_signature_dwords(params: &[RootParam]) -> Result<u32, RootSignatureError> {
    let mut dwords = 0u32;
    for param in params {
        dwords = dwords.saturating_add(param.cost_dwords()?);
    }
    if dwords > ROOT_DWORD_LIMIT {
        return Err(RootSignatureError::OverLimit { dwords });
    }
    Ok(dwords)
}

/// The one root signature shared by all three compute passes:
/// param 0 = root CBV b0, param 1 = SRV table t0..t9, param 2 = UAV table u0..u4.
#[must_use]
pub const fn compute_root_signature() -> [RootParam; 3] {
    [
        RootParam::RootDescriptor(DescriptorKind::ConstantBuffer),
        RootParam::DescriptorTable,
        RootParam::DescriptorTable,
    ]
}

/// Which measurement of the existing TL_PS root signature to budget against.
///
/// The two documented numbers disagree (48 vs 57). The lead confirmed 57 ([`Self::LiveV4`]);
/// 48 stays modelled for traceability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlPsBaseline {
    /// [`TL_PS_ROOT_DWORDS_ASSIGNMENT`] (48).
    Assignment,
    /// [`TL_PS_ROOT_DWORDS_LIVE_V4`] (57).
    LiveV4,
    /// Any other measured cost.
    Custom(u32),
}

impl TlPsBaseline {
    /// The baseline cost in DWORDs.
    #[must_use]
    pub const fn dwords(self) -> u32 {
        match self {
            Self::Assignment => TL_PS_ROOT_DWORDS_ASSIGNMENT,
            Self::LiveV4 => TL_PS_ROOT_DWORDS_LIVE_V4,
            Self::Custom(dwords) => dwords,
        }
    }
}

/// How `t244` / `t245` (`space1`) are added to the TL_PS root signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlPsDirectBinding {
    /// One new descriptor table holding both SRVs (contiguous range): +1 DWORD.
    /// This is the lead-approved binding ([`TL_PS_DIRECT_BINDING_APPROVED`]).
    OneTable,
    /// Two new descriptor tables, one SRV each: +2 DWORDs.
    TwoTables,
    /// Both SRVs appended as a range of a descriptor table that already exists in `space1`:
    /// +0 DWORDs.
    AppendToExistingSpace1Table,
    /// One new descriptor table plus the local meter's root UAV (`u244, space1`): +1 +2 DWORDs.
    OneTableWithMeterRootUav,
}

impl TlPsDirectBinding {
    /// The root parameters this choice appends. Texture SRVs cannot be root descriptors, so
    /// every option is table based.
    #[must_use]
    pub fn added_params(self) -> Vec<RootParam> {
        match self {
            Self::OneTable => vec![RootParam::DescriptorTable],
            Self::TwoTables => vec![RootParam::DescriptorTable, RootParam::DescriptorTable],
            Self::AppendToExistingSpace1Table => Vec::new(),
            Self::OneTableWithMeterRootUav => vec![
                RootParam::DescriptorTable,
                RootParam::RootDescriptor(DescriptorKind::BufferUav),
            ],
        }
    }

    /// DWORDs this choice adds.
    #[must_use]
    pub const fn added_dwords(self) -> u32 {
        match self {
            Self::OneTable => 1,
            Self::TwoTables => 2,
            Self::AppendToExistingSpace1Table => 0,
            Self::OneTableWithMeterRootUav => 1 + TL_PS_METER_ROOT_UAV_DWORDS,
        }
    }
}

/// The lead-approved way to bind `t244` / `t245`: a single SRV descriptor table, not two root SRVs
/// (texture SRVs cannot be root descriptors anyway) and not two tables.
pub const TL_PS_DIRECT_BINDING_APPROVED: TlPsDirectBinding = TlPsDirectBinding::OneTable;

// The approved configuration: live cost 57 + one table = 58 <= 58 <= 64.
const _: () = assert!(
    TL_PS_ROOT_DWORDS_LIVE_V4 + TL_PS_DIRECT_BINDING_APPROVED.added_dwords() <= TL_PS_BUDGET_APPROVED
        && TL_PS_BUDGET_APPROVED <= ROOT_DWORD_LIMIT
);

/// Result of [`tl_ps_budget_with_direct`]. Everything is a reported value: with the live baseline
/// the original 56-DWORD target is not met and that is returned truthfully, next to the approved
/// 58-DWORD budget, which is met.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlPsBudget {
    /// Baseline cost.
    pub before: u32,
    /// DWORDs added by the binding choice.
    pub added: u32,
    /// `before + added`.
    pub after: u32,
    /// `64 - after` (negative when over the D3D12 limit).
    pub headroom_to_limit: i64,
    /// `56 - after` (negative when over the target).
    pub headroom_to_target: i64,
    /// `after <= 64`: the signature is legal.
    pub within_limit_64: bool,
    /// `after <= 56`: the signature meets the target of the original job text.
    pub within_target_56: bool,
    /// `after <= 58`: the signature meets the lead-approved budget.
    pub within_approved_58: bool,
}

/// TL_PS root-signature cost after binding ptDirectDiffuse / ptDirectSpecular.
///
/// Expected results: `Assignment` (48) + `OneTable` = 49; `LiveV4` (57) + `OneTable` = 58
/// (the approved configuration: within 58, over the old 56 target);
/// `LiveV4` + `AppendToExistingSpace1Table` = 57;
/// `LiveV4` + `OneTableWithMeterRootUav` = 60.
#[must_use]
pub const fn tl_ps_budget_with_direct(
    baseline: TlPsBaseline,
    binding: TlPsDirectBinding,
) -> TlPsBudget {
    let before = baseline.dwords();
    let added = binding.added_dwords();
    let after = before.saturating_add(added);
    TlPsBudget {
        before,
        added,
        after,
        headroom_to_limit: ROOT_DWORD_LIMIT as i64 - after as i64,
        headroom_to_target: TL_PS_BUDGET_TARGET as i64 - after as i64,
        within_limit_64: after <= ROOT_DWORD_LIMIT,
        within_target_56: after <= TL_PS_BUDGET_TARGET,
        within_approved_58: after <= TL_PS_BUDGET_APPROVED,
    }
}

// =================================================================================================
// 6. Pass order / barrier state machine
// =================================================================================================

/// Every resource the subsystem binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Resource {
    /// u0, dedicated.
    Reservoirs,
    /// u1, dedicated.
    Surfaces,
    /// u2 / TL_PS t244 space1, dedicated.
    DirectDiffuse,
    /// u3 / TL_PS t245 space1, dedicated.
    DirectSpecular,
    /// u4, dedicated.
    Telemetry,
    /// t0, game-owned.
    Depth,
    /// t1, game-owned.
    DiffNorm,
    /// t2, game-owned.
    Gb0,
    /// t3, game-owned (guest t47).
    PlRecords,
    /// t4, game-owned (guest t55).
    PlPalette,
    /// t5, near TLAS.
    SceneNear,
    /// t6, far TLAS.
    SceneFar,
    /// t7, dedicated.
    NeighborOffsets,
    /// t8, game-owned (optional, `DIRECT_FLAG_USE_MOTION_VECTORS`).
    MotionVectors,
    /// t9, game-owned (optional, `DIRECT_FLAG_F0_TEXTURE`; TL_PS reads it as t26 space2).
    SpecF0,
    /// t10, dedicated (optional, `DIRECT_FLAG_PROJECTOR`; 248 x `uint2` remap).
    ProjSlots,
    /// t11, game-owned (optional, `DIRECT_FLAG_REGION_TABLE`; TL_PS 0/54 guest t120).
    FlagsTex,
    /// t12, game-owned (optional, `DIRECT_FLAG_REGION_TABLE`; TL_PS 0/160 guest t49).
    RegionFadeTex,
}

/// Number of [`Resource`] variants.
pub const RESOURCE_COUNT: usize = 18;

impl Resource {
    /// Every resource, in discriminant order.
    pub const ALL: [Self; RESOURCE_COUNT] = [
        Self::Reservoirs,
        Self::Surfaces,
        Self::DirectDiffuse,
        Self::DirectSpecular,
        Self::Telemetry,
        Self::Depth,
        Self::DiffNorm,
        Self::Gb0,
        Self::PlRecords,
        Self::PlPalette,
        Self::SceneNear,
        Self::SceneFar,
        Self::NeighborOffsets,
        Self::MotionVectors,
        Self::SpecF0,
        Self::ProjSlots,
        Self::FlagsTex,
        Self::RegionFadeTex,
    ];

    /// Index into [`Resource::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// True for the two SRVs that are only bound when their flag is set. The sequencer still
    /// tracks them; when one is not bound (null descriptor), pass `NonPixelShaderResource` as
    /// its start state so no transition is planned for it.
    #[must_use]
    pub const fn is_optional(self) -> bool {
        matches!(
            self,
            Self::MotionVectors | Self::SpecF0 | Self::ProjSlots | Self::FlagsTex | Self::RegionFadeTex
        )
    }

    /// True for the two TLAS resources.
    #[must_use]
    pub const fn is_acceleration_structure(self) -> bool {
        matches!(self, Self::SceneNear | Self::SceneFar)
    }

    /// True for resources bound through the UAV table (u0..u4).
    #[must_use]
    pub const fn is_compute_uav(self) -> bool {
        matches!(
            self,
            Self::Reservoirs
                | Self::Surfaces
                | Self::DirectDiffuse
                | Self::DirectSpecular
                | Self::Telemetry
        )
    }

    /// True for resources this subsystem allocates itself (everything else is game-owned and
    /// must be returned to the state the guest expects by the host's own state tracking).
    #[must_use]
    pub const fn is_dedicated(self) -> bool {
        self.is_compute_uav() || matches!(self, Self::NeighborOffsets | Self::ProjSlots)
    }

    /// Register index in the compute root signature (`t` for SRVs, `u` for UAVs).
    #[must_use]
    pub const fn compute_slot(self) -> u32 {
        match self {
            Self::Reservoirs => UAV_RESERVOIRS,
            Self::Surfaces => UAV_SURFACES,
            Self::DirectDiffuse => UAV_PT_DIRECT_DIFFUSE,
            Self::DirectSpecular => UAV_PT_DIRECT_SPECULAR,
            Self::Telemetry => UAV_TELEMETRY,
            Self::Depth => SRV_DEPTH,
            Self::DiffNorm => SRV_DIFF_NORM,
            Self::Gb0 => SRV_GB0,
            Self::PlRecords => SRV_PL_RECORDS,
            Self::PlPalette => SRV_PL_PALETTE,
            Self::SceneNear => SRV_SCENE_NEAR,
            Self::SceneFar => SRV_SCENE_FAR,
            Self::NeighborOffsets => SRV_NEIGHBOR_OFFSETS,
            Self::MotionVectors => SRV_MOTION_VECTORS,
            Self::SpecF0 => SRV_SPEC_F0,
            Self::ProjSlots => SRV_PROJ_SLOTS,
            Self::FlagsTex => SRV_FLAGS_TEX,
            Self::RegionFadeTex => SRV_REGION_FADE_TEX,
        }
    }

    /// State the resource must be in while any compute pass runs.
    #[must_use]
    pub const fn compute_state(self) -> ResourceState {
        if self.is_compute_uav() {
            ResourceState::UnorderedAccess
        } else if self.is_acceleration_structure() {
            ResourceState::AccelerationStructure
        } else {
            ResourceState::NonPixelShaderResource
        }
    }
}

const fn resource_all_is_in_discriminant_order() -> bool {
    let mut i = 0;
    while i < RESOURCE_COUNT {
        if Resource::ALL[i].index() != i {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(resource_all_is_in_discriminant_order());

/// Resource states of the model (not the real D3D12 enum values).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceState {
    /// `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
    UnorderedAccess,
    /// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`.
    NonPixelShaderResource,
    /// `D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE`.
    PixelShaderResource,
    /// `D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE`. A resource is created in this
    /// state and can never transition into or out of it.
    AccelerationStructure,
}

/// The state of every [`Resource`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceStates([ResourceState; RESOURCE_COUNT]);

impl ResourceStates {
    /// Suggested states right after creation, which are also the steady state at the end of a
    /// frame for the dedicated resources: UAV buffers in `UnorderedAccess`, the two outputs and
    /// every game-owned input in `PixelShaderResource`, the neighbor offsets in
    /// `NonPixelShaderResource`, the TLAS in `AccelerationStructure`.
    ///
    /// The game-owned entries are an assumption; overwrite them with [`ResourceStates::set`]
    /// from the host's real state tracking before calling [`FrameSequencer::begin_frame`].
    #[must_use]
    pub const fn suggested_initial() -> Self {
        let mut states = [ResourceState::PixelShaderResource; RESOURCE_COUNT];
        states[Resource::Reservoirs.index()] = ResourceState::UnorderedAccess;
        states[Resource::Surfaces.index()] = ResourceState::UnorderedAccess;
        states[Resource::Telemetry.index()] = ResourceState::UnorderedAccess;
        states[Resource::NeighborOffsets.index()] = ResourceState::NonPixelShaderResource;
        states[Resource::ProjSlots.index()] = ResourceState::NonPixelShaderResource;
        states[Resource::SceneNear.index()] = ResourceState::AccelerationStructure;
        states[Resource::SceneFar.index()] = ResourceState::AccelerationStructure;
        Self(states)
    }

    /// Current state of `resource`.
    #[must_use]
    pub const fn get(&self, resource: Resource) -> ResourceState {
        self.0[resource.index()]
    }

    /// Overwrites the state of `resource`.
    pub const fn set(&mut self, resource: Resource, state: ResourceState) {
        self.0[resource.index()] = state;
    }
}

/// A required `D3D12_RESOURCE_BARRIER_TYPE_TRANSITION`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub resource: Resource,
    pub before: ResourceState,
    pub after: ResourceState,
}

/// How a compute pass uses a UAV-bound resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UavAccess {
    Read,
    Write,
    ReadWrite,
}

impl UavAccess {
    /// True for `Write` and `ReadWrite`.
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// The per-frame passes, in execution order.
///
/// All three compute passes always run; `DIRECT_FLAG_TEMPORAL`, `DIRECT_FLAG_SPATIAL` and the
/// enable bits are honoured inside the shaders (a disabled stage copies its input reservoir
/// through), so the pass order, the reservoir array roles and the barriers never change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pass {
    /// G-buffer -> `Surfaces[cur]`, initial candidates -> reservoir array 0. `numthreads(8,8,1)`.
    Init,
    /// Reads `Surfaces[cur]`, `Surfaces[prev]`, reservoir arrays 0 and 2 (last frame's spatial
    /// output = history); writes array 1. `numthreads(16,16,1)` (boiling filter thread groups).
    Temporal,
    /// Reads array 1; writes array 2, ptDirectDiffuse, ptDirectSpecular and telemetry.
    /// `numthreads(8,8,1)`.
    SpatialShade,
    /// TL_PS samples both outputs at `t244` / `t245` `space1` (`PixelShaderResource`).
    TlPsConsume,
}

impl Pass {
    /// Execution order.
    pub const ORDER: [Self; 4] = [Self::Init, Self::Temporal, Self::SpatialShade, Self::TlPsConsume];

    /// True for the three compute passes.
    #[must_use]
    pub const fn is_compute(self) -> bool {
        !matches!(self, Self::TlPsConsume)
    }

    /// The pass that must follow this one within a frame.
    #[must_use]
    pub const fn next(self) -> Option<Self> {
        match self {
            Self::Init => Some(Self::Temporal),
            Self::Temporal => Some(Self::SpatialShade),
            Self::SpatialShade => Some(Self::TlPsConsume),
            Self::TlPsConsume => None,
        }
    }

    /// Thread-group edge (`numthreads(n, n, 1)`) of a compute pass.
    #[must_use]
    pub const fn group_size(self) -> Option<u32> {
        match self {
            Self::Init | Self::SpatialShade => Some(8),
            Self::Temporal => Some(16),
            Self::TlPsConsume => None,
        }
    }

    /// `Dispatch(x, y, 1)` arguments of a compute pass for a resolution.
    #[must_use]
    pub const fn dispatch_size(self, width: u32, height: u32) -> Option<[u32; 3]> {
        match self.group_size() {
            Some(group) => Some([width.div_ceil(group), height.div_ceil(group), 1]),
            None => None,
        }
    }

    /// Reservoir arrays the pass reads.
    #[must_use]
    pub const fn reservoir_reads(self) -> &'static [u32] {
        match self {
            Self::Init | Self::TlPsConsume => &[],
            Self::Temporal => &[RESERVOIR_INIT, RESERVOIR_SPATIAL],
            Self::SpatialShade => &[RESERVOIR_TEMPORAL],
        }
    }

    /// Reservoir array the pass writes.
    #[must_use]
    pub const fn reservoir_write(self) -> Option<u32> {
        match self {
            Self::Init => Some(RESERVOIR_INIT),
            Self::Temporal => Some(RESERVOIR_TEMPORAL),
            Self::SpatialShade => Some(RESERVOIR_SPATIAL),
            Self::TlPsConsume => None,
        }
    }

    /// UAV-bound resources the pass touches. Telemetry is listed as written by every compute
    /// pass (the slot names cover all three stages); that is a superset of the job text, which
    /// only costs harmless extra UAV barriers.
    #[must_use]
    pub const fn uav_accesses(self) -> &'static [(Resource, UavAccess)] {
        match self {
            Self::Init => &[
                (Resource::Reservoirs, UavAccess::Write),
                (Resource::Surfaces, UavAccess::Write),
                (Resource::Telemetry, UavAccess::Write),
            ],
            Self::Temporal => &[
                (Resource::Reservoirs, UavAccess::ReadWrite),
                (Resource::Surfaces, UavAccess::Read),
                (Resource::Telemetry, UavAccess::Write),
            ],
            Self::SpatialShade => &[
                (Resource::Reservoirs, UavAccess::ReadWrite),
                (Resource::Surfaces, UavAccess::Read),
                (Resource::DirectDiffuse, UavAccess::Write),
                (Resource::DirectSpecular, UavAccess::Write),
                (Resource::Telemetry, UavAccess::Write),
            ],
            Self::TlPsConsume => &[],
        }
    }

    /// State `resource` must be in when the pass runs, or `None` when the pass does not care.
    ///
    /// The three compute passes share one root signature and one pair of descriptor tables, so
    /// each of them requires the whole binding set (t0..t9, u0..u4) in its compute state. All
    /// transitions therefore land in one batch before `Init`, and `Temporal` / `SpatialShade`
    /// need UAV barriers only.
    #[must_use]
    pub const fn required_state(self, resource: Resource) -> Option<ResourceState> {
        match self {
            Self::Init | Self::Temporal | Self::SpatialShade => Some(resource.compute_state()),
            Self::TlPsConsume => match resource {
                Resource::DirectDiffuse | Resource::DirectSpecular => {
                    Some(ResourceState::PixelShaderResource)
                }
                _ => None,
            },
        }
    }
}

const _: () = {
    let [w, h] = [WIDTH, HEIGHT];
    assert!(matches!(Pass::Init.dispatch_size(w, h), Some([240, 136, 1])));
    assert!(matches!(Pass::Temporal.dispatch_size(w, h), Some([120, 68, 1])));
    assert!(matches!(Pass::SpatialShade.dispatch_size(w, h), Some([240, 136, 1])));
};

/// Barriers and dispatch size for one pass, as returned by [`FrameSequencer::run_pass`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassPlan {
    pub pass: Pass,
    /// State transitions to issue before the pass.
    pub transitions: Vec<Transition>,
    /// Resources needing a `D3D12_RESOURCE_BARRIER_TYPE_UAV` barrier before the pass: the
    /// previous compute pass wrote them through a UAV and this pass reads or writes them
    /// through a UAV.
    pub uav_barriers: Vec<Resource>,
    /// `Dispatch` arguments (`None` for [`Pass::TlPsConsume`]).
    pub dispatch: Option<[u32; 3]>,
}

/// Per-frame values the host copies into [`PtDirectDiCb`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameParams {
    pub frame_index: u32,
    /// 0/1, flips after every completed compute chain.
    pub surface_cur_index: u32,
    /// `1 - surface_cur_index`.
    pub surface_prev_index: u32,
    /// False on the first frame, after [`FrameSequencer::reset_history`], after an aborted
    /// compute chain and after a resolution change.
    pub history_valid: bool,
    pub width: u32,
    pub height: u32,
}

impl FrameParams {
    /// Writes `frameIndex`, the surface indices and `DIRECT_FLAG_HISTORY_VALID` into `cb`;
    /// nothing else is touched.
    pub const fn apply_to(&self, cb: &mut PtDirectDiCb) {
        cb.frame_index = self.frame_index;
        cb.surface_cur_index = self.surface_cur_index;
        cb.surface_prev_index = self.surface_prev_index;
        if self.history_valid {
            cb.flags |= DIRECT_FLAG_HISTORY_VALID;
        } else {
            cb.flags &= !DIRECT_FLAG_HISTORY_VALID;
        }
    }
}

/// A whole frame planned in one call ([`FrameSequencer::plan_frame`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramePlan {
    pub params: FrameParams,
    /// One entry per [`Pass::ORDER`] element.
    pub passes: Vec<PassPlan>,
}

/// Misuse of [`FrameSequencer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceError {
    /// `run_pass` was called with no frame open.
    FrameNotStarted { got: Pass },
    /// `run_pass` was called with the wrong pass.
    OutOfOrder { expected: Pass, got: Pass },
    /// `begin_frame` was called while a frame is still open.
    FrameInProgress { expected: Pass },
    /// A dimension is zero or the resolution is not addressable.
    InvalidResolution { width: u32, height: u32 },
    /// A TLAS is not in `AccelerationStructure`, or another resource is. Acceleration
    /// structures cannot be transitioned, so this cannot be fixed with a barrier.
    InvalidStartState { resource: Resource, state: ResourceState },
}

impl fmt::Display for SequenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::FrameNotStarted { got } => write!(f, "pass {got:?} requested with no frame open"),
            Self::OutOfOrder { expected, got } => {
                write!(f, "pass {got:?} requested, expected {expected:?}")
            }
            Self::FrameInProgress { expected } => {
                write!(f, "frame still open, next expected pass is {expected:?}")
            }
            Self::InvalidResolution { width, height } => {
                write!(f, "resolution {width}x{height} is not usable")
            }
            Self::InvalidStartState { resource, state } => {
                write!(f, "{resource:?} cannot start a frame in state {state:?}")
            }
        }
    }
}

impl std::error::Error for SequenceError {}

/// Orders the passes of each frame, tracks resource states and owns the ping-pong / history
/// bookkeeping.
///
/// Per frame: [`FrameSequencer::begin_frame`], then [`FrameSequencer::run_pass`] with `Init`,
/// `Temporal`, `SpatialShade`, `TlPsConsume` in that order (or [`FrameSequencer::plan_frame`]
/// for all of it at once). The frame closes when `TlPsConsume` has been planned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameSequencer {
    states: ResourceStates,
    expected: Option<Pass>,
    last_pass: Option<Pass>,
    frame_index: u32,
    surface_cur_index: u32,
    history_valid: bool,
    reset_pending: bool,
    resolution: Option<(u32, u32)>,
}

impl Default for FrameSequencer {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameSequencer {
    /// A sequencer with no history, frame index 0 and `surface_cur_index` 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            states: ResourceStates::suggested_initial(),
            expected: None,
            last_pass: None,
            frame_index: 0,
            surface_cur_index: 0,
            history_valid: false,
            reset_pending: false,
            resolution: None,
        }
    }

    /// The tracked resource states (the end states of the last planned pass).
    #[must_use]
    pub const fn states(&self) -> &ResourceStates {
        &self.states
    }

    /// The pass `run_pass` expects next, or `None` when no frame is open.
    #[must_use]
    pub const fn expected_pass(&self) -> Option<Pass> {
        self.expected
    }

    /// Makes the next frame that begins run without history (camera cut, teleport, device
    /// reset, buffers recreated). A frame that is already open keeps the parameters it was
    /// given.
    pub const fn reset_history(&mut self) {
        self.reset_pending = true;
    }

    /// Opens a frame. `start_states` are the states every resource is in right now: normally
    /// the previous frame's end states ([`FrameSequencer::states`]) with the game-owned entries
    /// refreshed from the host's own tracking.
    pub fn begin_frame(
        &mut self,
        start_states: &ResourceStates,
        width: u32,
        height: u32,
    ) -> Result<FrameParams, SequenceError> {
        if let Some(expected) = self.expected {
            return Err(SequenceError::FrameInProgress { expected });
        }
        if ReservoirLayout::for_resolution(width, height).is_none()
            || SurfaceLayout::for_resolution(width, height).is_none()
        {
            return Err(SequenceError::InvalidResolution { width, height });
        }
        for resource in Resource::ALL {
            let state = start_states.get(resource);
            let is_as_state = state == ResourceState::AccelerationStructure;
            if resource.is_acceleration_structure() != is_as_state {
                return Err(SequenceError::InvalidStartState { resource, state });
            }
        }

        if self.resolution != Some((width, height)) || self.reset_pending {
            self.history_valid = false;
        }
        self.resolution = Some((width, height));
        self.reset_pending = false;
        self.states = *start_states;
        self.expected = Some(Pass::Init);
        self.last_pass = None;

        Ok(FrameParams {
            frame_index: self.frame_index,
            surface_cur_index: self.surface_cur_index,
            surface_prev_index: 1 - self.surface_cur_index,
            history_valid: self.history_valid,
            width,
            height,
        })
    }

    /// Plans the next pass of the open frame: the transitions and UAV barriers to issue before
    /// it and its dispatch size. Rejects any pass other than the expected one.
    pub fn run_pass(&mut self, pass: Pass) -> Result<PassPlan, SequenceError> {
        let Some(expected) = self.expected else {
            return Err(SequenceError::FrameNotStarted { got: pass });
        };
        if pass != expected {
            return Err(SequenceError::OutOfOrder { expected, got: pass });
        }

        let mut transitions = Vec::new();
        for resource in Resource::ALL {
            let Some(after) = pass.required_state(resource) else {
                continue;
            };
            let before = self.states.get(resource);
            if before != after {
                transitions.push(Transition { resource, before, after });
                self.states.set(resource, after);
            }
        }

        let mut uav_barriers = Vec::new();
        if let Some(previous) = self.last_pass {
            for &(resource, _) in pass.uav_accesses() {
                let previous_wrote = previous
                    .uav_accesses()
                    .iter()
                    .any(|&(written, access)| written == resource && access.writes());
                if previous_wrote {
                    uav_barriers.push(resource);
                }
            }
        }

        let (width, height) = self.resolution.unwrap_or((WIDTH, HEIGHT));
        let dispatch = pass.dispatch_size(width, height);

        self.last_pass = Some(pass);
        self.expected = pass.next();
        if pass == Pass::SpatialShade {
            // The compute chain is complete: this frame's surfaces and reservoir array 2 are
            // the next frame's history.
            self.complete_compute_chain();
        }

        Ok(PassPlan { pass, transitions, uav_barriers, dispatch })
    }

    /// Runs `begin_frame` and all four passes.
    pub fn plan_frame(
        &mut self,
        start_states: &ResourceStates,
        width: u32,
        height: u32,
    ) -> Result<FramePlan, SequenceError> {
        let params = self.begin_frame(start_states, width, height)?;
        let mut passes = Vec::with_capacity(Pass::ORDER.len());
        for pass in Pass::ORDER {
            passes.push(self.run_pass(pass)?);
        }
        Ok(FramePlan { params, passes })
    }

    /// Closes an open frame early (device lost, TL_PS did not draw, ...). When the compute
    /// chain had not finished, the half-written buffers are unusable and the next frame runs
    /// without history; when only `TlPsConsume` was pending, history stays valid. Returns the
    /// pass that was expected, or `None` when no frame was open.
    pub const fn abort_frame(&mut self) -> Option<Pass> {
        let expected = self.expected;
        if let Some(pass) = expected {
            if pass.is_compute() {
                self.history_valid = false;
                self.frame_index = self.frame_index.wrapping_add(1);
            }
            self.expected = None;
            self.last_pass = None;
        }
        expected
    }

    const fn complete_compute_chain(&mut self) {
        self.history_valid = true;
        self.surface_cur_index = 1 - self.surface_cur_index;
        self.frame_index = self.frame_index.wrapping_add(1);
    }
}

// =================================================================================================
// 7. Native passes that become skippable
// =================================================================================================

/// Placeholder hash of a native pass that has not been identified yet.
pub const UNKNOWN_HASH: &str = "unknown";

/// A native (game) pass whose work the compute subsystem can replace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativePass {
    /// 16 lowercase hex digits of the shader hash, or [`UNKNOWN_HASH`].
    pub hash: &'static str,
    pub name: &'static str,
    /// Shader stage.
    pub stage: &'static str,
    /// `DIRECT_FLAG_*` bits that must all be live for the pass to be skippable. The bits also
    /// select the coverage rule: `ENABLE_SUN` requires the sun coverage, `ENABLE_LOCAL` the
    /// local-light coverage.
    pub requires: u32,
    pub note: &'static str,
}

impl NativePass {
    /// The same entry with an identified shader hash (for passes whose hash this job does not
    /// know, see [`NATIVE_LOCAL_SHADOW_ATLAS`]).
    #[must_use]
    pub const fn with_hash(mut self, hash: &'static str) -> Self {
        self.hash = hash;
        self
    }

    /// True when `hash` is 16 lowercase hex digits (so never for [`UNKNOWN_HASH`]).
    #[must_use]
    pub fn has_known_hash(&self) -> bool {
        self.hash.len() == 16
            && self.hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }
}

/// `191ecaed66eea3b1`: the native compute sun shadow-ray pass.
pub const NATIVE_SUN_SHADOW_RAYS: NativePass = NativePass {
    hash: "191ecaed66eea3b1",
    name: "CS_TraceShadowRays",
    stage: "compute",
    requires: DIRECT_FLAG_ENABLE_SUN,
    note: "Native compute sun shadow-ray pass. The HQ solar reference traces the near TLAS with \
           mask 0xE5 and the far TLAS with mask 0xA0. Skippable only when DIRECT_FLAG_ENABLE_SUN \
           is live and every directional TL_PS variant in use is replaced with the \
           direct_sun_and_local_replace variant; any other consumer of its shadow output is not \
           modelled here and must be ruled out by the lead.",
};

/// The native local-light shadow atlas passes. Their shader hashes are not known in this job.
pub const NATIVE_LOCAL_SHADOW_ATLAS: NativePass = NativePass {
    hash: UNKNOWN_HASH,
    name: "local-light shadow atlas passes",
    stage: "unknown",
    requires: DIRECT_FLAG_ENABLE_LOCAL,
    note: "Shader hashes are NOT known in this job: the lead must identify them and pass entries \
           built with NativePass::with_hash to skippable_native_passes_in. Skippable only when \
           DIRECT_FLAG_ENABLE_LOCAL is live, every TL_PS variant is replaced, no CHAR_ONLY light \
           uses the atlas and the native third (translucency) lobe is not kept.",
};

/// The native passes this job knows about.
pub const NATIVE_PASSES: [NativePass; 2] = [NATIVE_SUN_SHADOW_RAYS, NATIVE_LOCAL_SHADOW_ATLAS];

/// How much of the native TL_PS lighting has actually been replaced.
///
/// There is deliberately no `Default`: all-false would claim that no CHAR_ONLY light uses the
/// atlas and that the third lobe is gone. Start from [`TlPsCoverage::NONE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlPsCoverage {
    /// Every directional TL_PS variant in use is replaced with `direct_sun_and_local_replace`.
    pub sun_replaced_all_directional: bool,
    /// Every TL_PS variant in use has its local-light loop replaced.
    pub local_replaced_all: bool,
    /// Some CHAR_ONLY light (evaluated natively by TL_PS while the character-only lights toggle
    /// is ON) still samples the shadow atlas. This is the caller's statement and is not derived
    /// from `DIRECT_FLAG_CHAR_ONLY_LIGHTS`: the toggle is a runtime switch, and an atlas that was
    /// skipped while it was OFF would be stale on the frame it is switched back ON.
    pub char_only_lights_use_atlas: bool,
    /// The native third (translucency) lobe is kept and still samples the shadow atlas.
    pub third_lobe_native: bool,
}

impl TlPsCoverage {
    /// Nothing replaced, every native consumer still present (fail-closed starting point).
    pub const NONE: Self = Self {
        sun_replaced_all_directional: false,
        local_replaced_all: false,
        char_only_lights_use_atlas: true,
        third_lobe_native: true,
    };
}

/// One reason a native pass cannot be skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipBlocker {
    /// The shader hash has not been identified.
    HashUnknown,
    /// The entry names neither `ENABLE_SUN` nor `ENABLE_LOCAL`, so no rule can clear it.
    NoDirectLightRequirement,
    /// Some required `DIRECT_FLAG_*` bits are not live.
    FlagsNotLive { missing: u32 },
    /// A directional TL_PS variant still uses the native sun shadow.
    SunNotReplacedInAllDirectionalVariants,
    /// A TL_PS variant still runs the native local-light loop.
    LocalNotReplacedInAllVariants,
    /// A CHAR_ONLY light still samples the shadow atlas.
    CharOnlyLightsUseAtlas,
    /// The native third (translucency) lobe still samples the shadow atlas.
    ThirdLobeNative,
}

/// Every reason `pass` cannot be skipped with these flags and this coverage; empty means
/// skippable.
#[must_use]
pub fn native_pass_skip_blockers(
    pass: &NativePass,
    flags: u32,
    coverage: &TlPsCoverage,
) -> Vec<SkipBlocker> {
    let mut blockers = Vec::new();
    if !pass.has_known_hash() {
        blockers.push(SkipBlocker::HashUnknown);
    }
    let needs_sun = pass.requires & DIRECT_FLAG_ENABLE_SUN != 0;
    let needs_local = pass.requires & DIRECT_FLAG_ENABLE_LOCAL != 0;
    if !needs_sun && !needs_local {
        blockers.push(SkipBlocker::NoDirectLightRequirement);
    }
    let missing = pass.requires & !flags;
    if missing != 0 {
        blockers.push(SkipBlocker::FlagsNotLive { missing });
    }
    if needs_sun && !coverage.sun_replaced_all_directional {
        blockers.push(SkipBlocker::SunNotReplacedInAllDirectionalVariants);
    }
    if needs_local {
        if !coverage.local_replaced_all {
            blockers.push(SkipBlocker::LocalNotReplacedInAllVariants);
        }
        if coverage.char_only_lights_use_atlas {
            blockers.push(SkipBlocker::CharOnlyLightsUseAtlas);
        }
        if coverage.third_lobe_native {
            blockers.push(SkipBlocker::ThirdLobeNative);
        }
    }
    blockers
}

/// The entries of `passes` that are skippable. Use this with caller-identified hashes, e.g.
/// `NATIVE_LOCAL_SHADOW_ATLAS.with_hash("...")`.
#[must_use]
pub fn skippable_native_passes_in<'a>(
    passes: &'a [NativePass],
    flags: u32,
    coverage: &TlPsCoverage,
) -> Vec<&'a NativePass> {
    passes
        .iter()
        .filter(|pass| native_pass_skip_blockers(pass, flags, coverage).is_empty())
        .collect()
}

/// The entries of [`NATIVE_PASSES`] that are skippable. The shadow atlas entry has an unknown
/// hash and is therefore never returned from here.
#[must_use]
pub fn skippable_native_passes(flags: u32, coverage: &TlPsCoverage) -> Vec<&'static NativePass> {
    skippable_native_passes_in(&NATIVE_PASSES, flags, coverage)
}

// =================================================================================================
// 8. Telemetry
// =================================================================================================

/// Why a telemetry readback could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TelemetryError {
    /// The buffer is not exactly 256 bytes.
    WrongLength { expected: usize, actual: usize },
    /// Slot 0 is not `'PDT1'`. `found == 0` means the shaders never wrote (telemetry flag off,
    /// passes not run, or the buffer was just cleared).
    BadMagic { found: u32 },
}

impl fmt::Display for TelemetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::WrongLength { expected, actual } => {
                write!(f, "telemetry buffer is {actual} bytes, expected {expected}")
            }
            Self::BadMagic { found } => {
                write!(f, "telemetry magic is {found:#010x}, expected {TM_MAGIC_VALUE:#010x}")
            }
        }
    }
}

impl std::error::Error for TelemetryError {}

/// `numerator / denominator`, or `None` when the denominator is zero.
fn ratio(numerator: u64, denominator: u64) -> Option<f64> {
    (denominator != 0).then(|| numerator as f64 / denominator as f64)
}

/// Decoded u4 telemetry buffer: 64 little-endian `u32` counters.
///
/// The counters are `InterlockedAdd` accumulators that only the host clears, and they are 32
/// bits wide: at 1920x1088 a per-pixel counter grows by up to 2.09 million per frame, and
/// `sun_rays_near` by up to 16.7 million with 8 disk samples, which wraps after about 257
/// frames. Clear the buffer every frame (or every few frames) for the derived ratios to be
/// meaningful.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Telemetry {
    slots: [u32; TM_SLOTS as usize],
}

impl Telemetry {
    /// Decodes a 256-byte readback; rejects a wrong length or a missing `'PDT1'` magic.
    pub fn decode(bytes: &[u8]) -> Result<Self, TelemetryError> {
        let expected = TELEMETRY_BYTES as usize;
        if bytes.len() != expected {
            return Err(TelemetryError::WrongLength { expected, actual: bytes.len() });
        }
        let mut slots = [0u32; TM_SLOTS as usize];
        for (slot, chunk) in slots.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *slot = u32::from_le_bytes(*chunk);
        }
        let found = slots[TM_MAGIC as usize];
        if found != TM_MAGIC_VALUE {
            return Err(TelemetryError::BadMagic { found });
        }
        Ok(Self { slots })
    }

    /// All 64 raw slots.
    #[must_use]
    pub const fn slots(&self) -> &[u32; TM_SLOTS as usize] {
        &self.slots
    }

    /// One raw slot by `TM_*` index, or `None` when out of range.
    #[must_use]
    pub fn slot(&self, index: u32) -> Option<u32> {
        self.slots.get(index as usize).copied()
    }

    const fn at(&self, index: u32) -> u32 {
        self.slots[index as usize]
    }

    /// Last frame index written.
    #[must_use]
    pub const fn frame(&self) -> u32 {
        self.at(TM_FRAME)
    }

    #[must_use]
    pub const fn valid_pixels(&self) -> u32 {
        self.at(TM_VALID_PIXELS)
    }

    #[must_use]
    pub const fn sun_rays_near(&self) -> u32 {
        self.at(TM_SUN_RAYS_NEAR)
    }

    #[must_use]
    pub const fn sun_rays_far(&self) -> u32 {
        self.at(TM_SUN_RAYS_FAR)
    }

    #[must_use]
    pub const fn sun_near_hits(&self) -> u32 {
        self.at(TM_SUN_NEAR_HITS)
    }

    /// Near missed, far blocked.
    #[must_use]
    pub const fn sun_far_hits(&self) -> u32 {
        self.at(TM_SUN_FAR_HITS)
    }

    /// Both TLAS missed.
    #[must_use]
    pub const fn sun_lit(&self) -> u32 {
        self.at(TM_SUN_LIT)
    }

    /// Light-table census: valid records the passes may sample, added once per frame by the
    /// init pass (so with a per-frame clear this is the count for that frame).
    #[must_use]
    pub const fn local_candidates(&self) -> u32 {
        self.at(TM_LOCAL_CANDIDATES)
    }

    #[must_use]
    pub const fn local_init_valid(&self) -> u32 {
        self.at(TM_LOCAL_INIT_VALID)
    }

    #[must_use]
    pub const fn local_init_occluded(&self) -> u32 {
        self.at(TM_LOCAL_INIT_OCCLUDED)
    }

    #[must_use]
    pub const fn temporal_reused(&self) -> u32 {
        self.at(TM_TEMPORAL_REUSED)
    }

    #[must_use]
    pub const fn spatial_valid(&self) -> u32 {
        self.at(TM_SPATIAL_VALID)
    }

    #[must_use]
    pub const fn local_shade_rays(&self) -> u32 {
        self.at(TM_LOCAL_SHADE_RAYS)
    }

    #[must_use]
    pub const fn local_shade_lit(&self) -> u32 {
        self.at(TM_LOCAL_SHADE_LIT)
    }

    /// Light-table census: valid CHAR_ONLY records (`+24` bit 17), added once per frame by the
    /// init pass. The compute passes never sample them; TL_PS keeps them, or the toggle is off.
    /// Non-zero means the scene has character-only lights.
    #[must_use]
    pub const fn char_only_skipped(&self) -> u32 {
        self.at(TM_CHAR_ONLY_SKIPPED)
    }

    /// Non-finite outputs replaced by zero.
    #[must_use]
    pub const fn nan_count(&self) -> u32 {
        self.at(TM_NAN_REJECTED)
    }

    /// Pixels that evaluated the sun.
    #[must_use]
    pub const fn sun_pixels(&self) -> u32 {
        self.at(TM_SUN_PIXELS)
    }

    /// `near_hits + far_hits + lit`: resolved sun samples.
    #[must_use]
    pub const fn sun_resolved(&self) -> u64 {
        self.sun_near_hits() as u64 + self.sun_far_hits() as u64 + self.sun_lit() as u64
    }

    /// `lit / (near_hits + far_hits + lit)`.
    #[must_use]
    pub fn sun_lit_fraction(&self) -> Option<f64> {
        ratio(u64::from(self.sun_lit()), self.sun_resolved())
    }

    /// `far_hits / (near_hits + far_hits + lit)`: share of sun samples that only the far TLAS
    /// blocked (what a near-only trace would have wrongly reported as lit).
    #[must_use]
    pub fn sun_far_blocker_share(&self) -> Option<f64> {
        ratio(u64::from(self.sun_far_hits()), self.sun_resolved())
    }

    /// Near-TLAS misses that were not followed by a far-TLAS ray:
    /// `(rays_near - near_hits) - rays_far`, saturating. Must be 0 if the shader honours "never
    /// treat a near-only miss as clear sky" (this assumes one far ray per near miss).
    #[must_use]
    pub const fn sun_near_misses_without_far_ray(&self) -> u64 {
        let near_misses = (self.sun_rays_near() as u64).saturating_sub(self.sun_near_hits() as u64);
        near_misses.saturating_sub(self.sun_rays_far() as u64)
    }

    /// `local_init_valid / valid_pixels`.
    #[must_use]
    pub fn local_init_validity_rate(&self) -> Option<f64> {
        ratio(u64::from(self.local_init_valid()), u64::from(self.valid_pixels()))
    }

    /// `temporal_reused / valid_pixels`.
    #[must_use]
    pub fn temporal_reuse_rate(&self) -> Option<f64> {
        ratio(u64::from(self.temporal_reused()), u64::from(self.valid_pixels()))
    }

    /// `spatial_valid / valid_pixels`.
    #[must_use]
    pub fn spatial_validity_rate(&self) -> Option<f64> {
        ratio(u64::from(self.spatial_valid()), u64::from(self.valid_pixels()))
    }

    /// `local_shade_lit / local_shade_rays`.
    #[must_use]
    pub fn shade_lit_fraction(&self) -> Option<f64> {
        ratio(u64::from(self.local_shade_lit()), u64::from(self.local_shade_rays()))
    }

    /// `nan_count / valid_pixels`.
    #[must_use]
    pub fn nan_rate(&self) -> Option<f64> {
        ratio(u64::from(self.nan_count()), u64::from(self.valid_pixels()))
    }
}

// =================================================================================================
// 9. Character-only lights toggle
// =================================================================================================
//
// Character-only lights (plRecords +24 bit 17, `PL_FLAG_CHAR_ONLY`) are never sampled by the
// compute passes. With the toggle ON (default, the shipped look) the replaced TL_PS keeps
// evaluating them natively; with the toggle OFF it skips them. The switch is a runtime flag, not
// a shader variant, carried in two words with the same polarity (1 = ON, 0 = OFF):
//
//   PtDirectDiCB.flags  bit 2   DIRECT_FLAG_CHAR_ONLY_LIGHTS
//   hmArgs.y            bit 16  DIRECT_CHAR_ONLY_LIGHTS (larp-pt-contract CANONICAL_FEATURE_BITS)
//
// The shade pass forwards the decision to TL_PS in ptDirectDiffuse.a (+2 when OFF), so a texture
// the compute pass never wrote (cleared to zero) reads as ON.

/// Name of the feature bit in the lead's larp-pt-contract `CANONICAL_FEATURE_BITS` (hmArgs.y).
pub const HMARGS_DIRECT_CHAR_ONLY_LIGHTS_NAME: &str = "DIRECT_CHAR_ONLY_LIGHTS";
/// hmArgs.y bit of the character-only lights toggle (1 = ON, 0 = OFF).
///
/// Reserved by the lead in larp-pt-contract `CANONICAL_FEATURE_BITS`: mask `0x0001_0000`, above
/// `PT_PICTURE = 15`. This crate only mirrors the number (and the header's
/// `PT_DIRECT_HMARGS_CHAR_ONLY_LIGHTS_BIT`); it never chooses it. A test checks that it does not
/// collide with the canonical bits 11..=15, and the host should assert at start-up that it equals
/// `FeatureBitRegistry::canonical().bit_of(HMARGS_DIRECT_CHAR_ONLY_LIGHTS_NAME)` with
/// [`check_contract_bit`].
pub const HMARGS_DIRECT_CHAR_ONLY_LIGHTS_BIT: u32 = 16;
/// `1 << 16`.
pub const HMARGS_DIRECT_CHAR_ONLY_LIGHTS_MASK: u32 = 1 << HMARGS_DIRECT_CHAR_ONLY_LIGHTS_BIT;
/// First and last canonical hmArgs.y feature bit that was already taken before this reservation
/// (HS_ARM, NO_PROBE_FALLBACK, SHARC_EMISSIVE_NEE, SHARC_ARM, PT_PICTURE = 15), as stated in
/// the job text; the contract crate itself is not part of this job's snapshot.
pub const HMARGS_CANONICAL_BITS_IN_USE: (u32, u32) = (11, 15);

/// settings.ini key of the toggle: `pt_char_only_lights = on | off` (default `on`).
pub const CHAR_ONLY_LIGHTS_SETTING_KEY: &str = "pt_char_only_lights";
/// Environment override: `LARP_PT_CHAR_ONLY_LIGHTS = 1 | 0`. Wins over everything else.
pub const CHAR_ONLY_LIGHTS_ENV: &str = "LARP_PT_CHAR_ONLY_LIGHTS";
/// Alias of [`CHAR_ONLY_LIGHTS_ENV`]: `PT_CHAR_ONLY_LIGHTS = 1 | 0`.
pub const CHAR_ONLY_LIGHTS_ENV_ALIAS: &str = "PT_CHAR_ONLY_LIGHTS";
/// Character-only lights are ON unless an option says otherwise (the game's shipped look).
pub const CHAR_ONLY_LIGHTS_DEFAULT: bool = true;

/// What can go wrong with the character-only lights toggle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CharLightsError {
    /// The contract registry has no `DIRECT_CHAR_ONLY_LIGHTS` bit.
    NotReservedInContract,
    /// The contract registry reserves a different bit than this crate and the header mirror.
    ContractBitMismatch { expected: u32, found: u32 },
    /// The setting is neither `on` nor `off`.
    InvalidSetting { value: String },
    /// An environment variable is neither `1` nor `0`.
    InvalidEnv { name: &'static str, value: String },
    /// `LARP_PT_CHAR_ONLY_LIGHTS` and its alias `PT_CHAR_ONLY_LIGHTS` are both set and disagree.
    EnvConflict { env: bool, alias: bool },
}

impl fmt::Display for CharLightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotReservedInContract => write!(
                f,
                "larp-pt-contract has no {HMARGS_DIRECT_CHAR_ONLY_LIGHTS_NAME} feature bit"
            ),
            Self::ContractBitMismatch { expected, found } => write!(
                f,
                "{HMARGS_DIRECT_CHAR_ONLY_LIGHTS_NAME} is bit {found} in larp-pt-contract, \
                 expected {expected}"
            ),
            Self::InvalidSetting { value } => {
                write!(f, "{CHAR_ONLY_LIGHTS_SETTING_KEY} = {value:?} is neither on nor off")
            }
            Self::InvalidEnv { name, value } => write!(f, "{name}={value:?} is neither 1 nor 0"),
            Self::EnvConflict { env, alias } => write!(
                f,
                "{CHAR_ONLY_LIGHTS_ENV}={} and {CHAR_ONLY_LIGHTS_ENV_ALIAS}={} disagree",
                u8::from(*env),
                u8::from(*alias)
            ),
        }
    }
}

impl std::error::Error for CharLightsError {}

/// Start-up check of the mirrored hmArgs.y bit against the lead's registry: pass
/// `FeatureBitRegistry::canonical().bit_of(HMARGS_DIRECT_CHAR_ONLY_LIGHTS_NAME)`.
pub fn check_contract_bit(contract_bit: Option<u32>) -> Result<(), CharLightsError> {
    match contract_bit {
        None => Err(CharLightsError::NotReservedInContract),
        Some(HMARGS_DIRECT_CHAR_ONLY_LIGHTS_BIT) => Ok(()),
        Some(found) => Err(CharLightsError::ContractBitMismatch {
            expected: HMARGS_DIRECT_CHAR_ONLY_LIGHTS_BIT,
            found,
        }),
    }
}

/// Sets (`enabled`) or clears `PtDirectDiCB.flags` bit 2 and `hmArgs.y` bit 16 together and
/// returns `(cb_flags, hm_args_y)`; no other bit of either word changes.
#[must_use]
pub const fn apply_char_only_lights(cb_flags: u32, hm_args_y: u32, enabled: bool) -> (u32, u32) {
    if enabled {
        (cb_flags | DIRECT_FLAG_CHAR_ONLY_LIGHTS, hm_args_y | HMARGS_DIRECT_CHAR_ONLY_LIGHTS_MASK)
    } else {
        (cb_flags & !DIRECT_FLAG_CHAR_ONLY_LIGHTS, hm_args_y & !HMARGS_DIRECT_CHAR_ONLY_LIGHTS_MASK)
    }
}

/// True when `PtDirectDiCB.flags` has `DIRECT_FLAG_CHAR_ONLY_LIGHTS` set (lights ON).
#[must_use]
pub const fn char_only_lights_enabled(cb_flags: u32) -> bool {
    cb_flags & DIRECT_FLAG_CHAR_ONLY_LIGHTS != 0
}

fn parse_char_only_lights_setting(raw: &str) -> Result<bool, CharLightsError> {
    match raw.trim() {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(CharLightsError::InvalidSetting { value: raw.to_owned() }),
    }
}

fn parse_char_only_lights_env(name: &'static str, raw: &str) -> Result<bool, CharLightsError> {
    match raw.trim() {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(CharLightsError::InvalidEnv { name, value: raw.to_owned() }),
    }
}

/// Resolves the toggle from the three option sources; `None` means "not set".
///
/// Precedence: `LARP_PT_CHAR_ONLY_LIGHTS` (`env`), then its alias `PT_CHAR_ONLY_LIGHTS`
/// (`env_alias`), then the `pt_char_only_lights` setting, then the default ON.
///
/// Strict: values are trimmed and must be exactly `1` / `0` (environment) or `on` / `off`
/// (setting). Every source that is set is checked, even one that a higher-priority source
/// overrides, and an unknown value (including an empty string) is an error rather than a silent
/// fallback. Both environment names set to different values is an error too.
pub fn resolve_char_only_lights(
    setting: Option<&str>,
    env: Option<&str>,
    env_alias: Option<&str>,
) -> Result<bool, CharLightsError> {
    let env = env.map(|raw| parse_char_only_lights_env(CHAR_ONLY_LIGHTS_ENV, raw)).transpose()?;
    let alias = env_alias
        .map(|raw| parse_char_only_lights_env(CHAR_ONLY_LIGHTS_ENV_ALIAS, raw))
        .transpose()?;
    let setting = setting.map(parse_char_only_lights_setting).transpose()?;
    match (env, alias) {
        (Some(env), Some(alias)) if env != alias => {
            Err(CharLightsError::EnvConflict { env, alias })
        }
        _ => Ok(env.or(alias).or(setting).unwrap_or(CHAR_ONLY_LIGHTS_DEFAULT)),
    }
}

/// [`resolve_char_only_lights`] with the two environment names looked up through `get`, e.g.
/// `resolve_char_only_lights_from_env_map(setting, |name| std::env::var(name).ok())`. This crate
/// never reads the process environment itself.
pub fn resolve_char_only_lights_from_env_map<F: FnMut(&str) -> Option<String>>(
    setting: Option<&str>,
    mut get: F,
) -> Result<bool, CharLightsError> {
    let env = get(CHAR_ONLY_LIGHTS_ENV);
    let alias = get(CHAR_ONLY_LIGHTS_ENV_ALIAS);
    resolve_char_only_lights(setting, env.as_deref(), alias.as_deref())
}

/// `ptDirectDiffuse.a` as the shade pass writes it for every pixel:
/// `(shaded surface pixel ? 1 : 0) + (character-only lights OFF ? 2 : 0)`.
#[must_use]
pub const fn direct_diffuse_alpha(valid: bool, char_lights_enabled: bool) -> f32 {
    let mut alpha = 0.0;
    if valid {
        alpha += ALPHA_VALID;
    }
    if !char_lights_enabled {
        alpha += ALPHA_CHAR_LIGHTS_OFF;
    }
    alpha
}

/// The TL_PS test `charLightsOff = ptDirectDiffuse.a >= 1.5`. A texture cleared to zero (never
/// written by the compute pass) and a NaN both read as ON, the shipped look.
#[must_use]
pub fn alpha_says_char_lights_off(alpha: f32) -> bool {
    alpha >= ALPHA_CHAR_OFF_THRESHOLD
}

/// Host-side decode of the "shaded surface pixel" part of `ptDirectDiffuse.a` (the 0.5 midpoint
/// is this crate's choice for readbacks; the header defines no threshold for it).
#[must_use]
pub fn alpha_says_valid(alpha: f32) -> bool {
    let base = if alpha_says_char_lights_off(alpha) { alpha - ALPHA_CHAR_LIGHTS_OFF } else { alpha };
    base >= ALPHA_VALID * 0.5
}

// =================================================================================================
// Tests
// =================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---------------------------------------------------------------------------------------
    // 1. Constants
    // ---------------------------------------------------------------------------------------

    #[test]
    fn header_numbers_for_1920x1088() {
        assert_eq!(u64::from(WIDTH) * u64::from(HEIGHT), 2_088_960);
        assert_eq!(RESERVOIR_BYTES, 150_405_120);
        assert_eq!(SURFACE_BYTES, 66_846_720);
        assert_eq!(OUTPUT_BYTES, 16_711_680);
        assert_eq!(TM_MAGIC_VALUE.to_le_bytes(), *b"PDT1");
        assert_eq!(DIRECT_FLAG_DEFAULT & DIRECT_FLAG_HISTORY_VALID, 0);
        assert_eq!(DIRECT_FLAG_DEFAULT.count_ones(), 8);
        assert_eq!(DIRECT_FLAG_DEFAULT, 0x0C3F);
        assert_eq!(DIRECT_FLAG_KNOWN_MASK, 0x7FFF);
        // Canonical lead bits.
        assert_eq!(
            (DIRECT_FLAG_ENABLE_SUN, DIRECT_FLAG_ENABLE_LOCAL, DIRECT_FLAG_CHAR_ONLY_LIGHTS),
            (0x0001, 0x0002, 0x0004)
        );
        assert_eq!(DEFAULT_SKIP_MAT_ID_MASK, 0x0180_0010);
    }

    #[test]
    fn hlsl_define_table_has_unique_names() {
        let mut names: Vec<&str> = HLSL_DEFINES.iter().map(|(name, _)| *name).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before);
    }

    #[test]
    fn binding_slots_are_dense() {
        let mut srv = vec![false; SRV_COUNT as usize];
        let mut uav = vec![false; UAV_COUNT as usize];
        for resource in Resource::ALL {
            let table = if resource.is_compute_uav() { &mut uav } else { &mut srv };
            let slot = resource.compute_slot() as usize;
            assert!(!table[slot], "{resource:?} shares slot {slot}");
            table[slot] = true;
        }
        assert!(srv.iter().all(|used| *used));
        assert!(uav.iter().all(|used| *used));
        assert_eq!((TL_PS_SRV_PT_DIRECT_DIFFUSE, TL_PS_SRV_PT_DIRECT_SPECULAR), (244, 245));
        assert_eq!((TL_PS_SPACE, COMPUTE_SPACE, CBV_PT_DIRECT_CB), (1, 0, 0));
    }

    // ---------------------------------------------------------------------------------------
    // 2. Constant buffer
    // ---------------------------------------------------------------------------------------

    fn word(bytes: &[u8], offset: usize) -> [u8; 4] {
        [bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]]
    }

    #[test]
    fn cb_defaults_match_the_header() {
        let cb = PtDirectDiCb::default();
        assert_eq!(cb.cam_d, [1920.0, 1088.0, 1.0 / 1920.0, 1.0 / 1088.0]);
        assert_eq!(cb.sun_dir_and_radius, [0.0, 0.0, 1.0, 0.00465]);
        assert_eq!(cb.sun_irradiance_and_fade[3], 1.0);
        assert_eq!(cb.flags, DIRECT_FLAG_DEFAULT);
        assert_ne!(cb.flags & (1 << 2), 0, "character-only lights default ON");
        assert!(cb.char_only_lights_enabled());
        assert_eq!((cb.sun_sample_count, cb.local_initial_samples), (1, 16));
        assert_eq!((cb.reservoir_block_row_pitch, cb.reservoir_array_pitch), (30_720, 2_088_960));
        assert_eq!((cb.neighbor_offset_mask, cb.light_count), (8191, 248));
        assert_eq!((cb.surface_cur_index, cb.surface_prev_index), (0, 1));
        assert_eq!((cb.num_spatial_samples, cb.num_disocclusion_boost_samples), (4, 8));
        assert_eq!(cb.max_history_length, 20);
        assert_eq!((cb.temporal_bias_correction, cb.spatial_bias_correction), (3, 3));
        assert_eq!((cb.temporal_depth_threshold, cb.temporal_normal_threshold), (0.1, 0.5));
        assert_eq!((cb.spatial_depth_threshold, cb.spatial_normal_threshold), (0.1, 0.5));
        assert_eq!((cb.spatial_sampling_radius, cb.boiling_filter_strength), (32.0, 0.2));
        assert_eq!((cb.ray_bias, cb.default_f0), (0.01, 0.04));
        assert_eq!((cb.sun_t_max_near, cb.sun_t_max_far), (1000.0, 10000.0));
        assert_eq!((cb.local_intensity_scale, cb.sun_intensity_scale), (1.0, 1.0));
        assert_eq!((cb.near_mask_sun, cb.far_mask_sun), (0xE5, 0xA0));
        assert_eq!((cb.near_mask_local, cb.far_mask_local), (0xE5, 0xA0));
        assert_eq!((cb.skin_wrap, cb.skin_scatter_weight), (0.5, 0.25));
        assert_eq!(cb.skip_mat_id_mask, (1 << 4) | (1 << 23) | (1 << 24));
        assert_eq!(cb.validate(), Ok(()));
    }

    #[test]
    fn cb_field_table_covers_448_bytes() {
        assert_eq!(CB_FIELDS.len(), 55);
        assert_eq!(CB_FIELDS[0].offset, 0);
        let last = CB_FIELDS[CB_FIELDS.len() - 1];
        assert_eq!(last.offset + last.size, 448);
        let total: usize = CB_FIELDS.iter().map(|field| field.size).sum();
        assert_eq!(total, 448);
    }

    #[test]
    fn cb_to_bytes_places_fields_at_header_offsets() {
        let cb = PtDirectDiCb {
            cam_a: [1.0, 2.0, 3.0, 4.0],
            frame_index: 0x1234_5678,
            skin_mat_id_mask: 0xDEAD_BEEF,
            reserved5: [0.0, 0.0, 0.0, 7.5],
            ..PtDirectDiCb::default()
        };
        let bytes = cb.to_bytes();
        assert_eq!(word(&bytes, 0), 1.0f32.to_le_bytes());
        assert_eq!(word(&bytes, 12), 4.0f32.to_le_bytes());
        assert_eq!(word(&bytes, 48), 1920.0f32.to_le_bytes());
        assert_eq!(word(&bytes, 200), 1.0f32.to_le_bytes());
        assert_eq!(word(&bytes, 204), 0.00465f32.to_le_bytes());
        assert_eq!(word(&bytes, 220), 1.0f32.to_le_bytes());
        assert_eq!(word(&bytes, 224), [0x78, 0x56, 0x34, 0x12]);
        assert_eq!(word(&bytes, 228), DIRECT_FLAG_DEFAULT.to_le_bytes());
        assert_eq!(word(&bytes, 240), 30_720u32.to_le_bytes());
        assert_eq!(word(&bytes, 244), 2_088_960u32.to_le_bytes());
        assert_eq!(word(&bytes, 248), 8191u32.to_le_bytes());
        assert_eq!(word(&bytes, 252), 248u32.to_le_bytes());
        assert_eq!(word(&bytes, 284), 0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(word(&bytes, 304), 32.0f32.to_le_bytes());
        assert_eq!(word(&bytes, 324), 10000.0f32.to_le_bytes());
        assert_eq!(word(&bytes, 336), 0xE5u32.to_le_bytes());
        assert_eq!(word(&bytes, 340), 0xA0u32.to_le_bytes());
        assert_eq!(word(&bytes, 360), 0x0180_0010u32.to_le_bytes());
        assert_eq!(word(&bytes, 444), 7.5f32.to_le_bytes());

        let cbv = cb.to_cbv_bytes();
        assert_eq!(cbv.len(), 512);
        assert_eq!(cbv[..448], bytes[..]);
        assert!(cbv[448..].iter().all(|b| *b == 0));
    }

    #[test]
    fn cb_bytes_round_trip_and_cover_every_byte() {
        // A distinct byte at every position: any field written to the wrong place, skipped or
        // overlapping would change the image.
        let mut image = [0u8; CB_BYTES];
        for (i, byte) in image.iter_mut().enumerate() {
            *byte = (i * 7 + 3) as u8;
        }
        assert_eq!(PtDirectDiCb::from_bytes(&image).to_bytes(), image);
        assert_eq!(PtDirectDiCb::from_bytes(&[0xA5; CB_BYTES]).to_bytes(), [0xA5; CB_BYTES]);

        let cb = PtDirectDiCb::default();
        assert_eq!(PtDirectDiCb::from_bytes(&cb.to_bytes()), cb);
    }

    #[test]
    fn enable_helpers_touch_only_the_two_enable_bits() {
        let base = PtDirectDiCb {
            flags: DIRECT_FLAG_TEMPORAL | DIRECT_FLAG_TELEMETRY | DIRECT_FLAG_HISTORY_VALID,
            ..PtDirectDiCb::default()
        };
        let others = base.flags;
        let enable = DIRECT_FLAG_ENABLE_SUN | DIRECT_FLAG_ENABLE_LOCAL;

        let sun = base.with_sun_only();
        assert_eq!(sun.flags, others | DIRECT_FLAG_ENABLE_SUN);
        let local = sun.with_local_only();
        assert_eq!(local.flags, others | DIRECT_FLAG_ENABLE_LOCAL);
        let both = local.with_sun_and_local();
        assert_eq!(both.flags, others | enable);
        assert_eq!(both.with_sun_only().flags, others | DIRECT_FLAG_ENABLE_SUN);

        for cb in [sun, local, both] {
            assert_eq!(PtDirectDiCb { flags: base.flags, ..cb }, base);
        }
    }

    fn errors_of(cb: &PtDirectDiCb) -> Vec<CbError> {
        cb.validate().expect_err("expected validation errors")
    }

    #[test]
    fn validate_rejects_nothing_enabled_distinctly() {
        let cb = PtDirectDiCb {
            flags: DIRECT_FLAG_DEFAULT & !(DIRECT_FLAG_ENABLE_SUN | DIRECT_FLAG_ENABLE_LOCAL),
            ..PtDirectDiCb::default()
        };
        assert_eq!(errors_of(&cb), vec![CbError::NothingEnabled]);
    }

    #[test]
    fn validate_flag_and_range_rules() {
        let d = PtDirectDiCb::default();

        let cb = PtDirectDiCb { flags: d.flags | (1 << 15) | (1 << 31), ..d };
        assert_eq!(errors_of(&cb), vec![CbError::UnknownFlagBits { bits: (1 << 15) | (1 << 31) }]);
        // Every known bit is accepted, with character-only lights ON or OFF.
        assert_eq!(PtDirectDiCb { flags: DIRECT_FLAG_KNOWN_MASK, ..d }.validate(), Ok(()));
        assert_eq!(d.with_char_only_lights(false).validate(), Ok(()));

        for count in [0, 9] {
            let cb = PtDirectDiCb { sun_sample_count: count, ..d };
            assert_eq!(errors_of(&cb), vec![CbError::SunSampleCountOutOfRange { count }]);
        }
        for count in [1, 8] {
            assert_eq!(PtDirectDiCb { sun_sample_count: count, ..d }.validate(), Ok(()));
        }
        for count in [0, 33] {
            let cb = PtDirectDiCb { local_initial_samples: count, ..d };
            assert_eq!(errors_of(&cb), vec![CbError::LocalInitialSamplesOutOfRange { count }]);
        }
        for count in [1, 32] {
            assert_eq!(PtDirectDiCb { local_initial_samples: count, ..d }.validate(), Ok(()));
        }

        let cb = PtDirectDiCb { temporal_bias_correction: 4, spatial_bias_correction: 5, ..d };
        assert_eq!(
            errors_of(&cb),
            vec![
                CbError::TemporalBiasCorrectionOutOfRange { value: 4 },
                CbError::SpatialBiasCorrectionOutOfRange { value: 5 },
            ]
        );
        for value in 0..=3 {
            let cb = PtDirectDiCb { temporal_bias_correction: value, spatial_bias_correction: value, ..d };
            assert_eq!(cb.validate(), Ok(()));
        }

        for (cur, prev) in [(0, 0), (1, 1), (2, 1), (0, 2)] {
            let cb = PtDirectDiCb { surface_cur_index: cur, surface_prev_index: prev, ..d };
            assert_eq!(errors_of(&cb), vec![CbError::SurfaceIndexInvalid { cur, prev }]);
        }
        let cb = PtDirectDiCb { surface_cur_index: 1, surface_prev_index: 0, ..d };
        assert_eq!(cb.validate(), Ok(()));

        for radius in [0.0, -0.001, 0.1001] {
            let mut cb = d;
            cb.sun_dir_and_radius[3] = radius;
            assert_eq!(errors_of(&cb), vec![CbError::SolarRadiusOutOfRange { radius }]);
        }
        let mut cb = d;
        cb.sun_dir_and_radius[3] = 0.1;
        assert_eq!(cb.validate(), Ok(()));

        for fade in [-0.01, 1.01] {
            let mut cb = d;
            cb.sun_irradiance_and_fade[3] = fade;
            assert_eq!(errors_of(&cb), vec![CbError::RegionFadeOutOfRange { fade }]);
        }
        let mut cb = d;
        cb.sun_irradiance_and_fade[3] = 0.0;
        assert_eq!(cb.validate(), Ok(()));

        for mask in [8192, 16383, 100] {
            let cb = PtDirectDiCb { neighbor_offset_mask: mask, ..d };
            assert_eq!(errors_of(&cb), vec![CbError::NeighborOffsetMaskInvalid { mask }]);
        }
        let cb = PtDirectDiCb { light_count: 249, ..d };
        assert_eq!(errors_of(&cb), vec![CbError::LightCountOutOfRange { count: 249 }]);
    }

    #[test]
    fn validate_pitch_rules_and_general_resolution() {
        let d = PtDirectDiCb::default();
        let cb = PtDirectDiCb { reservoir_block_row_pitch: 30_976, reservoir_array_pitch: 1, ..d };
        assert_eq!(
            errors_of(&cb),
            vec![
                CbError::ReservoirRowPitchMismatch { expected: 30_720, actual: 30_976 },
                CbError::ReservoirArrayPitchMismatch { expected: 2_088_960, actual: 1 },
            ]
        );

        // 2560x1440: 160 blocks x 256 = 40960 per row, x 90 block rows = 3686400.
        assert_eq!(
            d.validate_for_resolution(2560, 1440),
            Err(vec![
                CbError::ReservoirRowPitchMismatch { expected: 40_960, actual: 30_720 },
                CbError::ReservoirArrayPitchMismatch { expected: 3_686_400, actual: 2_088_960 },
            ])
        );
        let cb = PtDirectDiCb { reservoir_block_row_pitch: 40_960, reservoir_array_pitch: 3_686_400, ..d };
        assert_eq!(cb.validate_for_resolution(2560, 1440), Ok(()));
        assert_eq!(
            d.validate_for_resolution(0, 1088),
            Err(vec![CbError::InvalidResolution { width: 0, height: 1088 }])
        );
    }

    #[test]
    fn validate_sun_rules_apply_only_when_sun_is_enabled() {
        let d = PtDirectDiCb::default();
        let broken = PtDirectDiCb {
            sun_dir_and_radius: [0.0, 0.0, 1.01, DEFAULT_SOLAR_RADIUS],
            near_mask_sun: 0,
            far_mask_sun: 0,
            sun_t_max_near: 1000.0,
            sun_t_max_far: 999.0,
            ..d
        };
        let errors = errors_of(&broken);
        assert_eq!(errors.len(), 4);
        assert!(matches!(errors[0], CbError::SunDirectionNotUnit { length } if (length - 1.01).abs() < 1e-6));
        assert_eq!(errors[1], CbError::SunNearMaskZero);
        assert_eq!(errors[2], CbError::SunFarMaskZero);
        assert_eq!(errors[3], CbError::SunTMaxInvalid { near: 1000.0, far: 999.0 });

        // The same buffer is fine for local lights only.
        assert_eq!(broken.with_local_only().validate(), Ok(()));

        // The far TLAS is mandatory for the sun: an empty far mask alone is an error, and a
        // mask with bits only above the 8-bit instance mask is just as empty.
        let cb = PtDirectDiCb { far_mask_sun: 0, ..d };
        assert_eq!(errors_of(&cb), vec![CbError::SunFarMaskZero]);
        assert_eq!(errors_of(&cb.with_sun_only()), vec![CbError::SunFarMaskZero]);
        let cb = PtDirectDiCb { far_mask_sun: 0x100, ..d };
        assert_eq!(errors_of(&cb), vec![CbError::SunFarMaskZero]);

        let cb = PtDirectDiCb { sun_t_max_near: 0.0, sun_t_max_far: 0.0, ..d };
        assert_eq!(errors_of(&cb), vec![CbError::SunTMaxInvalid { near: 0.0, far: 0.0 }]);
        let cb = PtDirectDiCb { sun_t_max_near: 5000.0, sun_t_max_far: 5000.0, ..d };
        assert_eq!(cb.validate(), Ok(()));

        // Unit-length tolerance is 1e-3.
        let mut cb = d;
        cb.sun_dir_and_radius = [0.6, 0.0, 0.8005, DEFAULT_SOLAR_RADIUS];
        assert_eq!(cb.validate(), Ok(()));
        cb.sun_dir_and_radius = [0.6, 0.0, 0.803, DEFAULT_SOLAR_RADIUS];
        assert!(matches!(errors_of(&cb)[..], [CbError::SunDirectionNotUnit { .. }]));
        cb.sun_dir_and_radius = [0.0, 0.0, 0.0, DEFAULT_SOLAR_RADIUS];
        assert!(matches!(errors_of(&cb)[..], [CbError::SunDirectionNotUnit { .. }]));
    }

    #[test]
    fn validate_rejects_non_finite_values_everywhere() {
        let d = PtDirectDiCb::default();
        let float_fields: Vec<&CbField> = CB_FIELDS
            .iter()
            .filter(|field| {
                // Float fields are exactly those whose all-ones bit pattern is non-finite.
                let mut image = d.to_bytes();
                image[field.offset..field.offset + field.size].fill(0xFF);
                !PtDirectDiCb::from_bytes(&image).non_finite_fields().is_empty()
            })
            .collect();
        // 14 + 5 float4 and 14 scalar floats.
        assert_eq!(float_fields.len(), 33);

        for field in float_fields {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                // Poison the last component so every lane of a float4 is exercised over the set.
                let mut image = d.to_bytes();
                let at = field.offset + field.size - 4;
                image[at..at + 4].copy_from_slice(&value.to_le_bytes());
                let cb = PtDirectDiCb::from_bytes(&image);
                let errors = errors_of(&cb);
                assert!(
                    errors.contains(&CbError::NonFinite { field: field.name }),
                    "{} = {value}: {errors:?}",
                    field.name
                );
            }
        }
    }

    #[test]
    fn packed_surface_round_trips() {
        let surface = PtDirectPackedSurface {
            view_depth: 12.5,
            normal_oct: 0x8000_7FFF,
            f0_mat: (23 << 24) | 0x0011_2233,
            rough_flags: (SURFACE_FLAG_SKIP << 16) | (10 << 8) | 128,
        };
        let bytes = surface.to_bytes();
        assert_eq!(bytes[0..4], 12.5f32.to_le_bytes());
        assert_eq!(bytes[8..12], [0x33, 0x22, 0x11, 23]);
        assert_eq!(PtDirectPackedSurface::from_bytes(&bytes), surface);
        assert_eq!(surface.mat_id(), 23);
        assert_eq!(surface.surface_flags(), SURFACE_FLAG_SKIP);
        assert!(!surface.is_sky());
        assert!(PtDirectPackedSurface { view_depth: 0.0, ..surface }.is_sky());
    }

    // ---------------------------------------------------------------------------------------
    // 3. Sizing
    // ---------------------------------------------------------------------------------------

    #[test]
    fn sizing_matches_the_header_at_1920x1088() {
        let layout = ReservoirLayout::for_resolution(1920, 1088).expect("layout");
        assert_eq!(layout, ReservoirLayout::PT_DIRECT);
        assert_eq!(layout.block_row_pitch, 30_720);
        assert_eq!(layout.array_pitch, 2_088_960);
        assert_eq!(layout.element_count(), 6_266_880);
        assert_eq!(layout.byte_size(), 150_405_120);

        let surfaces = SurfaceLayout::for_resolution(1920, 1088).expect("layout");
        assert_eq!(surfaces.array_pitch, 2_088_960);
        assert_eq!(surfaces.element_count(), 4_177_920);
        assert_eq!(surfaces.byte_size(), 66_846_720);
        assert_eq!(surfaces.surface_index(0, 0, 0), 0);
        assert_eq!(surfaces.surface_index(5, 2, 0), 2 * 1920 + 5);
        assert_eq!(surfaces.surface_index(1919, 1087, 0), 2_088_959);
        assert_eq!(surfaces.surface_index(0, 0, 1), 2_088_960);
        assert_eq!(surfaces.surface_index(1919, 1087, 1), 4_177_919);

        assert_eq!(output_texture_bytes(1920, 1088), 16_711_680);

        let vram = VramBudget::for_resolution(1920, 1088).expect("budget");
        assert_eq!(vram, VramBudget::PT_DIRECT);
        assert_eq!(vram.reservoir_bytes, 150_405_120);
        assert_eq!(vram.surface_bytes, 66_846_720);
        assert_eq!(vram.direct_diffuse_bytes + vram.direct_specular_bytes, 33_423_360);
        assert_eq!(vram.neighbor_offset_bytes, 16_384);
        assert_eq!(vram.telemetry_bytes, 256);
        assert_eq!(vram.total_bytes(), 250_691_840);
    }

    #[test]
    fn sizing_rounds_partial_blocks_up_and_rejects_degenerate_sizes() {
        let layout = ReservoirLayout::for_resolution(1918, 1080).expect("layout");
        assert_eq!(layout.block_row_pitch, 120 * 256);
        assert_eq!(layout.array_pitch, 120 * 256 * 68);
        let layout = ReservoirLayout::for_resolution(1921, 1089).expect("layout");
        assert_eq!(layout.block_row_pitch, 121 * 256);
        assert_eq!(layout.array_pitch, 121 * 256 * 69);
        let layout = ReservoirLayout::for_resolution(1, 1).expect("layout");
        assert_eq!((layout.block_row_pitch, layout.array_pitch), (256, 256));

        assert_eq!(ReservoirLayout::for_resolution(0, 1088), None);
        assert_eq!(ReservoirLayout::for_resolution(1920, 0), None);
        assert_eq!(ReservoirLayout::for_resolution(65_536, 65_536), None);
        assert_eq!(SurfaceLayout::for_resolution(0, 1), None);
        assert_eq!(SurfaceLayout::for_resolution(65_536, 65_536), None);
        assert_eq!(VramBudget::for_resolution(0, 0), None);
    }

    #[test]
    fn dispatch_sizes() {
        assert_eq!(Pass::Init.dispatch_size(1920, 1088), Some([240, 136, 1]));
        assert_eq!(Pass::Temporal.dispatch_size(1920, 1088), Some([120, 68, 1]));
        assert_eq!(Pass::SpatialShade.dispatch_size(1920, 1088), Some([240, 136, 1]));
        assert_eq!(Pass::TlPsConsume.dispatch_size(1920, 1088), None);
        assert_eq!(Pass::Init.dispatch_size(1920, 1088), Some(DISPATCH_INIT));
        assert_eq!(Pass::Temporal.dispatch_size(1920, 1088), Some(DISPATCH_TEMPORAL));
        assert_eq!(Pass::SpatialShade.dispatch_size(1920, 1088), Some(DISPATCH_SPATIAL_SHADE));
        // Partial groups round up.
        assert_eq!(Pass::Init.dispatch_size(1918, 1081), Some([240, 136, 1]));
        assert_eq!(Pass::Temporal.dispatch_size(1921, 1089), Some([121, 69, 1]));
    }

    #[test]
    fn reservoir_pointer_matches_hand_computed_values() {
        let layout = ReservoirLayout::PT_DIRECT;
        assert_eq!(layout.reservoir_pointer(0, 0, 0), 0);
        assert_eq!(layout.reservoir_pointer(15, 0, 0), 15);
        assert_eq!(layout.reservoir_pointer(0, 1, 0), 16);
        assert_eq!(layout.reservoir_pointer(15, 15, 0), 255);
        assert_eq!(layout.reservoir_pointer(16, 0, 0), 256);
        assert_eq!(layout.reservoir_pointer(0, 16, 0), 30_720);
        // (37, 21): block (2, 1), in-block (5, 5).
        assert_eq!(layout.reservoir_pointer(37, 21, 0), 30_720 + 2 * 256 + 5 * 16 + 5);
        assert_eq!(layout.reservoir_pointer(1919, 1087, 0), 2_088_959);
        assert_eq!(layout.reservoir_pointer(37, 21, 2), 2 * 2_088_960 + 30_720 + 597);
        assert_eq!(layout.reservoir_pointer(1919, 1087, 2), 6_266_879);
        assert_eq!(layout.reservoir_pointer_checked(1920, 0, 0), None);
        assert_eq!(layout.reservoir_pointer_checked(0, 1088, 0), None);
        assert_eq!(layout.reservoir_pointer_checked(0, 0, 3), None);
        assert_eq!(layout.reservoir_pointer_checked(37, 21, 1), Some(2_088_960 + 31_317));
    }

    #[test]
    fn reservoir_pointer_is_a_bijection_onto_one_array_at_1920x1088() {
        let layout = ReservoirLayout::PT_DIRECT;
        let mut seen = vec![false; layout.array_pitch as usize];
        for y in 0..layout.height {
            for x in 0..layout.width {
                let pointer = layout.reservoir_pointer(x, y, 0);
                assert!(pointer < layout.array_pitch, "({x},{y}) -> {pointer}");
                assert!(!seen[pointer as usize], "({x},{y}) collides at {pointer}");
                seen[pointer as usize] = true;
            }
        }
        // 1920 and 1088 are multiples of 16, so the pixels fill the array exactly.
        assert!(seen.iter().all(|hit| *hit));

        // The other arrays are the same mapping shifted by whole array pitches.
        for (x, y) in [(0, 0), (17, 33), (1919, 0), (0, 1087), (1919, 1087), (960, 544)] {
            let base = layout.reservoir_pointer(x, y, 0);
            for array in 1..RESERVOIR_ARRAYS {
                assert_eq!(layout.reservoir_pointer(x, y, array), base + array * layout.array_pitch);
            }
        }
    }

    #[test]
    fn reservoir_pointer_stays_in_range_for_a_non_multiple_of_16_size() {
        let layout = ReservoirLayout::for_resolution(1918, 1080).expect("layout");
        let mut seen = vec![false; layout.array_pitch as usize];
        let mut count = 0u32;
        for y in 0..layout.height {
            for x in 0..layout.width {
                let pointer = layout.reservoir_pointer(x, y, 0);
                assert!(pointer < layout.array_pitch, "({x},{y}) -> {pointer}");
                assert!(!seen[pointer as usize], "({x},{y}) collides at {pointer}");
                seen[pointer as usize] = true;
                count += 1;
            }
        }
        assert_eq!(count, 1918 * 1080);
        assert!(count < layout.array_pitch);
        let last = layout.reservoir_pointer(1917, 1079, RESERVOIR_ARRAYS - 1);
        assert!(u64::from(last) < layout.element_count());
    }

    // ---------------------------------------------------------------------------------------
    // 4. Neighbor offsets
    // ---------------------------------------------------------------------------------------

    #[test]
    fn neighbor_offsets_follow_the_vogel_disk_sequence() {
        let offsets = neighbor_offsets(NEIGHBOR_OFFSET_COUNT);
        assert_eq!(offsets.len(), 8192);
        assert_eq!(neighbor_offsets(0), Vec::<[i8; 2]>::new());

        // Deterministic, and a shorter request is a prefix of a longer one.
        assert_eq!(neighbor_offsets(NEIGHBOR_OFFSET_COUNT), offsets);
        assert_eq!(neighbor_offsets(100)[..], offsets[..100]);

        // Inside the radius-127 disk with symmetric [-126, 126] components (never -128).
        for (i, [x, y]) in offsets.iter().enumerate() {
            let (x, y) = (i32::from(*x), i32::from(*y));
            assert!((-126..=126).contains(&x) && (-126..=126).contains(&y), "offset {i} = ({x},{y})");
            assert!(x * x + y * y <= 127 * 127, "offset {i} = ({x},{y})");
        }

        // Low-discrepancy over the disk: mean near zero, all four quadrants populated evenly,
        // area-uniform radial split (half inside r <= 126 / sqrt(2)), and reaches near the edge.
        let n = offsets.len() as f64;
        let mean_x = offsets.iter().map(|o| f64::from(o[0])).sum::<f64>() / n;
        let mean_y = offsets.iter().map(|o| f64::from(o[1])).sum::<f64>() / n;
        assert!(mean_x.abs() < 1.0 && mean_y.abs() < 1.0, "mean = ({mean_x}, {mean_y})");
        let mut quadrants = [0u32; 4];
        let mut inner_half = 0u32;
        let half_area_r_sq = (126.0 * 126.0 * 0.5) as i32;
        for [x, y] in &offsets {
            quadrants[usize::from(*x >= 0) + 2 * usize::from(*y >= 0)] += 1;
            let r_sq = i32::from(*x).pow(2) + i32::from(*y).pow(2);
            if r_sq <= half_area_r_sq {
                inner_half += 1;
            }
        }
        for count in quadrants {
            assert!((1900..=2200).contains(&count), "quadrants = {quadrants:?}");
        }
        assert!((3900..=4300).contains(&inner_half), "inner_half = {inner_half}");
        let max_r_sq =
            offsets.iter().map(|o| i32::from(o[0]).pow(2) + i32::from(o[1]).pow(2)).max();
        assert!(max_r_sq > Some(122 * 122), "max_r_sq = {max_r_sq:?}");

        // Contiguous 8-sample windows span both inner and outer disk regions.
        let win = &offsets[1000..1008];
        let min_r = win.iter().map(|o| f64::from(o[0]).hypot(f64::from(o[1]))).fold(f64::INFINITY, f64::min);
        let max_r = win.iter().map(|o| f64::from(o[0]).hypot(f64::from(o[1]))).fold(0.0, f64::max);
        assert!(max_r - min_r > 50.0, "window radial spread too narrow: [{min_r}, {max_r}]");
    }

    #[test]
    fn neighbor_offsets_snorm_bytes_are_twos_complement_pairs() {
        let offsets = neighbor_offsets(64);
        let bytes = neighbor_offsets_snorm_bytes(64);
        assert_eq!(bytes.len(), 128);
        for (pair, offset) in bytes.as_chunks::<2>().0.iter().zip(&offsets) {
            assert_eq!([pair[0] as i8, pair[1] as i8], *offset);
        }
        assert!(offsets.iter().any(|o| o[0] < 0), "expected negative x offsets");
        assert!(offsets.iter().any(|o| o[1] < 0), "expected negative y offsets");
        assert_eq!(
            neighbor_offsets_snorm_bytes(NEIGHBOR_OFFSET_COUNT).len() as u64,
            VramBudget::PT_DIRECT.neighbor_offset_bytes
        );
    }

    // ---------------------------------------------------------------------------------------
    // 5. Root-signature budget
    // ---------------------------------------------------------------------------------------

    #[test]
    fn root_param_costs() {
        assert_eq!(RootParam::DescriptorTable.cost_dwords(), Ok(1));
        assert_eq!(RootParam::Constants(7).cost_dwords(), Ok(7));
        assert_eq!(RootParam::Constants(0).cost_dwords(), Err(RootSignatureError::EmptyConstants));
        for kind in [
            DescriptorKind::ConstantBuffer,
            DescriptorKind::BufferSrv,
            DescriptorKind::AccelerationStructureSrv,
            DescriptorKind::BufferUav,
        ] {
            assert_eq!(RootParam::RootDescriptor(kind).cost_dwords(), Ok(2));
        }
        for kind in [DescriptorKind::Texture2dSrv, DescriptorKind::Texture2dUav] {
            assert_eq!(
                RootParam::RootDescriptor(kind).cost_dwords(),
                Err(RootSignatureError::TextureRootDescriptor { kind })
            );
        }
        assert_eq!(root_signature_dwords(&[]), Ok(0));
        assert_eq!(root_signature_dwords(&[RootParam::Constants(64)]), Ok(64));
        assert_eq!(
            root_signature_dwords(&[RootParam::Constants(64), RootParam::DescriptorTable]),
            Err(RootSignatureError::OverLimit { dwords: 65 })
        );
    }

    #[test]
    fn compute_root_signature_costs_four_dwords() {
        assert_eq!(root_signature_dwords(&compute_root_signature()), Ok(4));
        assert_eq!(root_signature_dwords(&compute_root_signature()), Ok(COMPUTE_ROOT_DWORDS));
    }

    #[test]
    fn texture_srvs_cannot_be_bound_to_tl_ps_as_root_descriptors() {
        let params = [
            RootParam::RootDescriptor(DescriptorKind::Texture2dSrv),
            RootParam::RootDescriptor(DescriptorKind::Texture2dSrv),
        ];
        assert_eq!(
            root_signature_dwords(&params),
            Err(RootSignatureError::TextureRootDescriptor { kind: DescriptorKind::Texture2dSrv })
        );
    }

    #[test]
    fn tl_ps_binding_costs_agree_with_the_root_param_model() {
        for binding in [
            TlPsDirectBinding::OneTable,
            TlPsDirectBinding::TwoTables,
            TlPsDirectBinding::AppendToExistingSpace1Table,
            TlPsDirectBinding::OneTableWithMeterRootUav,
        ] {
            assert_eq!(
                root_signature_dwords(&binding.added_params()),
                Ok(binding.added_dwords()),
                "{binding:?}"
            );
        }
    }

    #[test]
    fn tl_ps_budget_with_the_assignment_baseline() {
        let one = tl_ps_budget_with_direct(TlPsBaseline::Assignment, TlPsDirectBinding::OneTable);
        assert_eq!((one.before, one.added, one.after), (48, 1, 49));
        assert_eq!((one.headroom_to_target, one.headroom_to_limit), (7, 15));
        assert!(one.within_target_56 && one.within_limit_64);
        assert!(one.after <= TL_PS_BUDGET_TARGET);
        assert!(one.after <= ROOT_DWORD_LIMIT);

        let two = tl_ps_budget_with_direct(TlPsBaseline::Assignment, TlPsDirectBinding::TwoTables);
        assert_eq!((two.before, two.added, two.after), (48, 2, 50));
        assert!(two.within_target_56 && two.within_limit_64);
    }

    #[test]
    fn tl_ps_budget_with_the_live_v4_baseline() {
        // 57 + one table = 58: the lead-approved configuration. Over the old 56 target, which is
        // reported, not asserted away.
        let one = tl_ps_budget_with_direct(TlPsBaseline::LiveV4, TL_PS_DIRECT_BINDING_APPROVED);
        assert_eq!(TL_PS_DIRECT_BINDING_APPROVED, TlPsDirectBinding::OneTable);
        assert_eq!((one.before, one.added, one.after), (57, 1, 58));
        assert_eq!((one.headroom_to_target, one.headroom_to_limit), (-2, 6));
        assert!(one.within_limit_64);
        assert!(one.within_approved_58);
        assert!(!one.within_target_56);
        assert_eq!(TL_PS_DIRECT_BINDING_APPROVED.added_params(), vec![RootParam::DescriptorTable]);

        // Two tables would break the approved budget.
        let two = tl_ps_budget_with_direct(TlPsBaseline::LiveV4, TlPsDirectBinding::TwoTables);
        assert_eq!(two.after, 59);
        assert!(two.within_limit_64 && !two.within_approved_58);

        // 57 + SRVs appended to an existing space1 table = 57: no extra DWORDs.
        let append = tl_ps_budget_with_direct(
            TlPsBaseline::LiveV4,
            TlPsDirectBinding::AppendToExistingSpace1Table,
        );
        assert_eq!((append.before, append.added, append.after), (57, 0, 57));
        assert_eq!((append.headroom_to_target, append.headroom_to_limit), (-1, 7));
        assert!(append.within_limit_64);
        assert!(!append.within_target_56);

        // 57 + table + the meter's root UAV (2) = 60.
        let meter = tl_ps_budget_with_direct(
            TlPsBaseline::LiveV4,
            TlPsDirectBinding::OneTableWithMeterRootUav,
        );
        assert_eq!((meter.before, meter.added, meter.after), (57, 3, 60));
        assert!(meter.within_limit_64);
        assert!(!meter.within_target_56 && !meter.within_approved_58);

        // The log line itself: cost=57 total=59 with the meter's root UAV alone.
        assert_eq!(TL_PS_ROOT_DWORDS_LIVE_V4 + TL_PS_METER_ROOT_UAV_DWORDS, 59);

        let custom = tl_ps_budget_with_direct(TlPsBaseline::Custom(64), TlPsDirectBinding::OneTable);
        assert_eq!((custom.after, custom.headroom_to_limit), (65, -1));
        assert!(!custom.within_limit_64 && !custom.within_target_56);
    }

    // ---------------------------------------------------------------------------------------
    // 6. Frame sequencer
    // ---------------------------------------------------------------------------------------

    fn transition(resource: Resource, before: ResourceState, after: ResourceState) -> Transition {
        Transition { resource, before, after }
    }

    #[test]
    fn pass_reservoir_roles_never_read_and_write_the_same_array() {
        assert_eq!(Pass::Init.reservoir_write(), Some(0));
        assert_eq!(Pass::Temporal.reservoir_reads(), &[0, 2]);
        assert_eq!(Pass::Temporal.reservoir_write(), Some(1));
        assert_eq!(Pass::SpatialShade.reservoir_reads(), &[1]);
        assert_eq!(Pass::SpatialShade.reservoir_write(), Some(2));
        assert_eq!(Pass::TlPsConsume.reservoir_write(), None);
        for pass in Pass::ORDER {
            if let Some(written) = pass.reservoir_write() {
                assert!(!pass.reservoir_reads().contains(&written), "{pass:?}");
            }
        }
        // Order is a chain.
        let mut walked = vec![Pass::Init];
        while let Some(next) = walked[walked.len() - 1].next() {
            walked.push(next);
        }
        assert_eq!(walked, Pass::ORDER);
    }

    #[test]
    fn first_frame_transitions_inputs_and_outputs_before_init() {
        use Resource::*;
        use ResourceState::*;

        let mut seq = FrameSequencer::new();
        let start = ResourceStates::suggested_initial();
        let params = seq.begin_frame(&start, WIDTH, HEIGHT).expect("begin");
        assert_eq!(
            params,
            FrameParams {
                frame_index: 0,
                surface_cur_index: 0,
                surface_prev_index: 1,
                history_valid: false,
                width: 1920,
                height: 1088,
            }
        );

        let init = seq.run_pass(Pass::Init).expect("init");
        assert_eq!(
            init.transitions,
            vec![
                transition(DirectDiffuse, PixelShaderResource, UnorderedAccess),
                transition(DirectSpecular, PixelShaderResource, UnorderedAccess),
                transition(Depth, PixelShaderResource, NonPixelShaderResource),
                transition(DiffNorm, PixelShaderResource, NonPixelShaderResource),
                transition(Gb0, PixelShaderResource, NonPixelShaderResource),
                transition(PlRecords, PixelShaderResource, NonPixelShaderResource),
                transition(PlPalette, PixelShaderResource, NonPixelShaderResource),
                transition(MotionVectors, PixelShaderResource, NonPixelShaderResource),
                transition(SpecF0, PixelShaderResource, NonPixelShaderResource),
                transition(FlagsTex, PixelShaderResource, NonPixelShaderResource),
                transition(RegionFadeTex, PixelShaderResource, NonPixelShaderResource),
            ]
        );
        assert_eq!(init.uav_barriers, vec![]);
        assert_eq!(init.dispatch, Some([240, 136, 1]));

        let temporal = seq.run_pass(Pass::Temporal).expect("temporal");
        assert_eq!(temporal.transitions, vec![]);
        assert_eq!(temporal.uav_barriers, vec![Reservoirs, Surfaces, Telemetry]);
        assert_eq!(temporal.dispatch, Some([120, 68, 1]));

        let spatial = seq.run_pass(Pass::SpatialShade).expect("spatial");
        assert_eq!(spatial.transitions, vec![]);
        assert_eq!(spatial.uav_barriers, vec![Reservoirs, Telemetry]);
        assert_eq!(spatial.dispatch, Some([240, 136, 1]));

        // Every compute binding is in its compute state while the chain runs.
        for resource in Resource::ALL {
            assert_eq!(seq.states().get(resource), resource.compute_state(), "{resource:?}");
        }

        let consume = seq.run_pass(Pass::TlPsConsume).expect("consume");
        assert_eq!(
            consume.transitions,
            vec![
                transition(DirectDiffuse, UnorderedAccess, PixelShaderResource),
                transition(DirectSpecular, UnorderedAccess, PixelShaderResource),
            ]
        );
        assert_eq!(consume.uav_barriers, vec![]);
        assert_eq!(consume.dispatch, None);
        assert_eq!(seq.states().get(DirectDiffuse), PixelShaderResource);
        assert_eq!(seq.states().get(DirectSpecular), PixelShaderResource);
        assert_eq!(seq.expected_pass(), None);
    }

    #[test]
    fn steady_state_frame_only_moves_the_two_outputs() {
        let mut seq = FrameSequencer::new();
        seq.plan_frame(&ResourceStates::suggested_initial(), WIDTH, HEIGHT).expect("frame 0");
        let end_states = *seq.states();
        let plan = seq.plan_frame(&end_states, WIDTH, HEIGHT).expect("frame 1");

        let counts: Vec<usize> = plan.passes.iter().map(|pass| pass.transitions.len()).collect();
        assert_eq!(counts, vec![2, 0, 0, 2]);
        let order: Vec<Pass> = plan.passes.iter().map(|pass| pass.pass).collect();
        assert_eq!(order, Pass::ORDER);
        for t in &plan.passes[0].transitions {
            assert_eq!(t.before, ResourceState::PixelShaderResource);
            assert_eq!(t.after, ResourceState::UnorderedAccess);
        }
        assert_eq!(*seq.states(), end_states);
        // No transition ever involves an acceleration structure.
        for pass in &plan.passes {
            for t in &pass.transitions {
                assert!(!t.resource.is_acceleration_structure());
                assert_ne!(t.before, ResourceState::AccelerationStructure);
                assert_ne!(t.after, ResourceState::AccelerationStructure);
            }
        }
    }

    #[test]
    fn sequencer_flips_surfaces_and_tracks_history() {
        let start = ResourceStates::suggested_initial();
        let mut seq = FrameSequencer::new();

        let f0 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 0").params;
        let f1 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 1").params;
        let f2 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 2").params;
        assert_eq!((f0.frame_index, f1.frame_index, f2.frame_index), (0, 1, 2));
        assert_eq!((f0.surface_cur_index, f0.surface_prev_index), (0, 1));
        assert_eq!((f1.surface_cur_index, f1.surface_prev_index), (1, 0));
        assert_eq!((f2.surface_cur_index, f2.surface_prev_index), (0, 1));
        assert_eq!((f0.history_valid, f1.history_valid, f2.history_valid), (false, true, true));

        // reset_history invalidates exactly the next frame.
        seq.reset_history();
        let f3 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 3").params;
        let f4 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 4").params;
        assert_eq!((f3.history_valid, f4.history_valid), (false, true));
        assert_eq!((f3.surface_cur_index, f4.surface_cur_index), (1, 0));

        // A resolution change invalidates history; going back does so again.
        let f5 = seq.plan_frame(&start, 2560, 1440).expect("frame 5");
        assert!(!f5.params.history_valid);
        assert_eq!(f5.passes[0].dispatch, Some([320, 180, 1]));
        assert_eq!(f5.passes[1].dispatch, Some([160, 90, 1]));
        let f6 = seq.plan_frame(&start, 2560, 1440).expect("frame 6").params;
        assert!(f6.history_valid);
        let f7 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 7").params;
        assert!(!f7.history_valid);

        // reset_history during an open frame affects the next frame, not the open one.
        let f8 = seq.begin_frame(&start, WIDTH, HEIGHT).expect("frame 8");
        assert!(f8.history_valid);
        seq.reset_history();
        for pass in Pass::ORDER {
            seq.run_pass(pass).expect("pass");
        }
        let f9 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 9").params;
        assert!(!f9.history_valid);
    }

    #[test]
    fn frame_params_set_and_clear_history_valid_in_the_cb() {
        let start = ResourceStates::suggested_initial();
        let mut seq = FrameSequencer::new();
        let mut cb = PtDirectDiCb { flags: DIRECT_FLAG_DEFAULT | DIRECT_FLAG_HISTORY_VALID, ..PtDirectDiCb::default() };
        let reference = cb;

        let f0 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 0").params;
        f0.apply_to(&mut cb);
        assert_eq!(cb.flags, DIRECT_FLAG_DEFAULT);
        assert_eq!((cb.frame_index, cb.surface_cur_index, cb.surface_prev_index), (0, 0, 1));
        assert_eq!(cb.validate(), Ok(()));

        let f1 = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 1").params;
        f1.apply_to(&mut cb);
        assert_eq!(cb.flags, DIRECT_FLAG_DEFAULT | DIRECT_FLAG_HISTORY_VALID);
        assert_eq!((cb.frame_index, cb.surface_cur_index, cb.surface_prev_index), (1, 1, 0));
        assert_eq!(cb.validate(), Ok(()));

        // Nothing but the four documented fields changed.
        let restored = PtDirectDiCb {
            flags: reference.flags,
            frame_index: reference.frame_index,
            surface_cur_index: reference.surface_cur_index,
            surface_prev_index: reference.surface_prev_index,
            ..cb
        };
        assert_eq!(restored, reference);
    }

    #[test]
    fn sequencer_rejects_out_of_order_calls() {
        let start = ResourceStates::suggested_initial();
        let mut seq = FrameSequencer::new();
        assert_eq!(
            seq.run_pass(Pass::Init),
            Err(SequenceError::FrameNotStarted { got: Pass::Init })
        );

        seq.begin_frame(&start, WIDTH, HEIGHT).expect("begin");
        assert_eq!(
            seq.begin_frame(&start, WIDTH, HEIGHT),
            Err(SequenceError::FrameInProgress { expected: Pass::Init })
        );
        for wrong in [Pass::Temporal, Pass::SpatialShade, Pass::TlPsConsume] {
            assert_eq!(
                seq.run_pass(wrong),
                Err(SequenceError::OutOfOrder { expected: Pass::Init, got: wrong })
            );
        }
        seq.run_pass(Pass::Init).expect("init");
        assert_eq!(
            seq.run_pass(Pass::Init),
            Err(SequenceError::OutOfOrder { expected: Pass::Temporal, got: Pass::Init })
        );
        assert_eq!(
            seq.run_pass(Pass::SpatialShade),
            Err(SequenceError::OutOfOrder { expected: Pass::Temporal, got: Pass::SpatialShade })
        );
        seq.run_pass(Pass::Temporal).expect("temporal");
        assert_eq!(
            seq.run_pass(Pass::TlPsConsume),
            Err(SequenceError::OutOfOrder { expected: Pass::SpatialShade, got: Pass::TlPsConsume })
        );
        seq.run_pass(Pass::SpatialShade).expect("spatial");
        assert_eq!(
            seq.begin_frame(&start, WIDTH, HEIGHT),
            Err(SequenceError::FrameInProgress { expected: Pass::TlPsConsume })
        );
        seq.run_pass(Pass::TlPsConsume).expect("consume");
        assert_eq!(
            seq.run_pass(Pass::TlPsConsume),
            Err(SequenceError::FrameNotStarted { got: Pass::TlPsConsume })
        );

        // A rejected call leaves the sequencer usable.
        let next = seq.plan_frame(&start, WIDTH, HEIGHT).expect("next frame").params;
        assert!(next.history_valid);
        assert_eq!(next.frame_index, 1);
    }

    #[test]
    fn sequencer_rejects_bad_start_states_and_resolutions() {
        let mut seq = FrameSequencer::new();
        let good = ResourceStates::suggested_initial();
        assert_eq!(
            seq.begin_frame(&good, 0, 1088),
            Err(SequenceError::InvalidResolution { width: 0, height: 1088 })
        );

        let mut bad = good;
        bad.set(Resource::SceneFar, ResourceState::NonPixelShaderResource);
        assert_eq!(
            seq.begin_frame(&bad, WIDTH, HEIGHT),
            Err(SequenceError::InvalidStartState {
                resource: Resource::SceneFar,
                state: ResourceState::NonPixelShaderResource,
            })
        );
        let mut bad = good;
        bad.set(Resource::Depth, ResourceState::AccelerationStructure);
        assert_eq!(
            seq.begin_frame(&bad, WIDTH, HEIGHT),
            Err(SequenceError::InvalidStartState {
                resource: Resource::Depth,
                state: ResourceState::AccelerationStructure,
            })
        );
        // Errors did not open a frame.
        assert_eq!(seq.expected_pass(), None);
        assert!(seq.begin_frame(&good, WIDTH, HEIGHT).is_ok());
    }

    #[test]
    fn aborting_mid_chain_drops_history_but_aborting_before_consume_keeps_it() {
        let start = ResourceStates::suggested_initial();
        let mut seq = FrameSequencer::new();
        assert_eq!(seq.abort_frame(), None);
        seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 0");

        // Abort after Init: surfaces[cur] and array 0 are half a frame; no history next frame.
        let open = seq.begin_frame(&start, WIDTH, HEIGHT).expect("frame 1");
        assert!(open.history_valid);
        seq.run_pass(Pass::Init).expect("init");
        assert_eq!(seq.abort_frame(), Some(Pass::Temporal));
        let next = seq.plan_frame(&start, WIDTH, HEIGHT).expect("frame 2").params;
        assert!(!next.history_valid);
        assert_eq!(next.surface_cur_index, open.surface_cur_index);

        // Abort with only TlPsConsume pending: the compute chain finished, history is valid and
        // the outputs simply stay in UnorderedAccess.
        let open = seq.begin_frame(&start, WIDTH, HEIGHT).expect("frame 3");
        for pass in [Pass::Init, Pass::Temporal, Pass::SpatialShade] {
            seq.run_pass(pass).expect("pass");
        }
        assert_eq!(seq.abort_frame(), Some(Pass::TlPsConsume));
        assert_eq!(seq.states().get(Resource::DirectDiffuse), ResourceState::UnorderedAccess);
        let end_states = *seq.states();
        let next = seq.plan_frame(&end_states, WIDTH, HEIGHT).expect("frame 4");
        assert!(next.params.history_valid);
        assert_eq!(next.params.surface_cur_index, 1 - open.surface_cur_index);
        assert_eq!(next.passes[0].transitions, vec![]);
    }

    // ---------------------------------------------------------------------------------------
    // 7. Native passes
    // ---------------------------------------------------------------------------------------

    const ATLAS_HASH_FOR_TEST: &str = "0123456789abcdef";

    fn all_coverages() -> Vec<TlPsCoverage> {
        (0..16u32)
            .map(|bits| TlPsCoverage {
                sun_replaced_all_directional: bits & 1 != 0,
                local_replaced_all: bits & 2 != 0,
                char_only_lights_use_atlas: bits & 4 != 0,
                third_lobe_native: bits & 8 != 0,
            })
            .collect()
    }

    const FULL_COVERAGE: TlPsCoverage = TlPsCoverage {
        sun_replaced_all_directional: true,
        local_replaced_all: true,
        char_only_lights_use_atlas: false,
        third_lobe_native: false,
    };

    fn hashes(passes: &[&NativePass]) -> Vec<&'static str> {
        passes.iter().map(|pass| pass.hash).collect()
    }

    #[test]
    fn native_pass_table_encodes_the_known_facts() {
        assert_eq!(NATIVE_SUN_SHADOW_RAYS.hash, "191ecaed66eea3b1");
        assert_eq!(NATIVE_SUN_SHADOW_RAYS.name, "CS_TraceShadowRays");
        assert_eq!(NATIVE_SUN_SHADOW_RAYS.requires, DIRECT_FLAG_ENABLE_SUN);
        assert!(NATIVE_SUN_SHADOW_RAYS.note.contains("0xE5"));
        assert!(NATIVE_SUN_SHADOW_RAYS.note.contains("0xA0"));
        assert!(NATIVE_SUN_SHADOW_RAYS.has_known_hash());
        assert_eq!(NATIVE_LOCAL_SHADOW_ATLAS.hash, "unknown");
        assert_eq!(NATIVE_LOCAL_SHADOW_ATLAS.requires, DIRECT_FLAG_ENABLE_LOCAL);
        assert!(!NATIVE_LOCAL_SHADOW_ATLAS.has_known_hash());
        assert!(!NATIVE_LOCAL_SHADOW_ATLAS.with_hash("191ECAED66EEA3B1").has_known_hash());
        assert!(!NATIVE_LOCAL_SHADOW_ATLAS.with_hash("191ecaed").has_known_hash());
    }

    #[test]
    fn sun_only_flags_never_mark_the_atlas_skippable() {
        let flags = PtDirectDiCb::default().with_sun_only().flags;
        let with_hash = [NATIVE_SUN_SHADOW_RAYS, NATIVE_LOCAL_SHADOW_ATLAS.with_hash(ATLAS_HASH_FOR_TEST)];
        for coverage in all_coverages() {
            for pass in skippable_native_passes(flags, &coverage) {
                assert_eq!(pass.hash, "191ecaed66eea3b1", "{coverage:?}");
            }
            for pass in skippable_native_passes_in(&with_hash, flags, &coverage) {
                assert_eq!(pass.hash, "191ecaed66eea3b1", "{coverage:?}");
            }
        }
        assert_eq!(hashes(&skippable_native_passes(flags, &FULL_COVERAGE)), ["191ecaed66eea3b1"]);
    }

    #[test]
    fn local_only_flags_never_mark_the_sun_pass_skippable() {
        let flags = PtDirectDiCb::default().with_local_only().flags;
        let with_hash = [NATIVE_SUN_SHADOW_RAYS, NATIVE_LOCAL_SHADOW_ATLAS.with_hash(ATLAS_HASH_FOR_TEST)];
        for coverage in all_coverages() {
            assert_eq!(skippable_native_passes(flags, &coverage), Vec::<&NativePass>::new());
            for pass in skippable_native_passes_in(&with_hash, flags, &coverage) {
                assert_eq!(pass.hash, ATLAS_HASH_FOR_TEST, "{coverage:?}");
            }
        }
        assert_eq!(
            hashes(&skippable_native_passes_in(&with_hash, flags, &FULL_COVERAGE)),
            [ATLAS_HASH_FOR_TEST]
        );
    }

    #[test]
    fn both_passes_need_the_coverage_booleans() {
        let flags = PtDirectDiCb::default().with_sun_and_local().flags;
        let with_hash = [NATIVE_SUN_SHADOW_RAYS, NATIVE_LOCAL_SHADOW_ATLAS.with_hash(ATLAS_HASH_FOR_TEST)];

        assert_eq!(skippable_native_passes_in(&with_hash, flags, &TlPsCoverage::NONE), Vec::<&NativePass>::new());
        assert_eq!(
            hashes(&skippable_native_passes_in(&with_hash, flags, &FULL_COVERAGE)),
            ["191ecaed66eea3b1", ATLAS_HASH_FOR_TEST]
        );

        for coverage in all_coverages() {
            let skippable = hashes(&skippable_native_passes_in(&with_hash, flags, &coverage));
            assert_eq!(
                skippable.contains(&"191ecaed66eea3b1"),
                coverage.sun_replaced_all_directional,
                "{coverage:?}"
            );
            assert_eq!(
                skippable.contains(&ATLAS_HASH_FOR_TEST),
                coverage.local_replaced_all
                    && !coverage.char_only_lights_use_atlas
                    && !coverage.third_lobe_native,
                "{coverage:?}"
            );
            // The built-in table has no atlas hash, so the atlas entry is never reported.
            for pass in skippable_native_passes(flags, &coverage) {
                assert_ne!(pass.hash, UNKNOWN_HASH);
            }
        }

        // Each atlas blocker is reported on its own.
        let atlas = NATIVE_LOCAL_SHADOW_ATLAS.with_hash(ATLAS_HASH_FOR_TEST);
        let blockers = |coverage: TlPsCoverage| native_pass_skip_blockers(&atlas, flags, &coverage);
        assert_eq!(blockers(FULL_COVERAGE), vec![]);
        assert_eq!(
            blockers(TlPsCoverage { local_replaced_all: false, ..FULL_COVERAGE }),
            vec![SkipBlocker::LocalNotReplacedInAllVariants]
        );
        assert_eq!(
            blockers(TlPsCoverage { char_only_lights_use_atlas: true, ..FULL_COVERAGE }),
            vec![SkipBlocker::CharOnlyLightsUseAtlas]
        );
        assert_eq!(
            blockers(TlPsCoverage { third_lobe_native: true, ..FULL_COVERAGE }),
            vec![SkipBlocker::ThirdLobeNative]
        );
        assert_eq!(
            native_pass_skip_blockers(&NATIVE_LOCAL_SHADOW_ATLAS, flags, &FULL_COVERAGE),
            vec![SkipBlocker::HashUnknown]
        );
        assert_eq!(
            native_pass_skip_blockers(&NATIVE_SUN_SHADOW_RAYS, 0, &FULL_COVERAGE),
            vec![SkipBlocker::FlagsNotLive { missing: DIRECT_FLAG_ENABLE_SUN }]
        );
        // An entry that names neither enable bit can never be cleared.
        let odd = NativePass { requires: DIRECT_FLAG_TEMPORAL, ..NATIVE_SUN_SHADOW_RAYS };
        assert_eq!(
            native_pass_skip_blockers(&odd, DIRECT_FLAG_KNOWN_MASK, &FULL_COVERAGE),
            vec![SkipBlocker::NoDirectLightRequirement]
        );
    }

    // ---------------------------------------------------------------------------------------
    // 8. Telemetry
    // ---------------------------------------------------------------------------------------

    fn telemetry_bytes(slots: &[(u32, u32)]) -> Vec<u8> {
        let mut bytes = vec![0u8; TELEMETRY_BYTES as usize];
        for &(slot, value) in slots {
            let at = slot as usize * 4;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn telemetry_decodes_slots_and_derives_metrics() {
        let bytes = telemetry_bytes(&[
            (TM_MAGIC, TM_MAGIC_VALUE),
            (TM_FRAME, 3075),
            (TM_VALID_PIXELS, 2_000_000),
            (TM_SUN_RAYS_NEAR, 2_000_000),
            (TM_SUN_RAYS_FAR, 1_500_000),
            (TM_SUN_NEAR_HITS, 500_000),
            (TM_SUN_FAR_HITS, 300_000),
            (TM_SUN_LIT, 1_200_000),
            (TM_LOCAL_CANDIDATES, 32_000_000),
            (TM_LOCAL_INIT_VALID, 1_600_000),
            (TM_LOCAL_INIT_OCCLUDED, 400_000),
            (TM_TEMPORAL_REUSED, 1_000_000),
            (TM_SPATIAL_VALID, 1_800_000),
            (TM_LOCAL_SHADE_RAYS, 1_800_000),
            (TM_LOCAL_SHADE_LIT, 450_000),
            (TM_CHAR_ONLY_SKIPPED, 77),
            (TM_NAN_REJECTED, 20),
            (TM_SUN_PIXELS, 1_900_000),
            (63, 0xFFFF_FFFF),
        ]);
        assert_eq!(&bytes[0..4], b"PDT1");
        let tm = Telemetry::decode(&bytes).expect("decode");
        assert_eq!(tm.frame(), 3075);
        assert_eq!(tm.valid_pixels(), 2_000_000);
        assert_eq!((tm.sun_rays_near(), tm.sun_rays_far()), (2_000_000, 1_500_000));
        assert_eq!((tm.sun_near_hits(), tm.sun_far_hits(), tm.sun_lit()), (500_000, 300_000, 1_200_000));
        assert_eq!(tm.local_candidates(), 32_000_000);
        assert_eq!((tm.local_init_valid(), tm.local_init_occluded()), (1_600_000, 400_000));
        assert_eq!((tm.temporal_reused(), tm.spatial_valid()), (1_000_000, 1_800_000));
        assert_eq!((tm.local_shade_rays(), tm.local_shade_lit()), (1_800_000, 450_000));
        assert_eq!((tm.char_only_skipped(), tm.nan_count()), (77, 20));
        assert_eq!(tm.sun_pixels(), 1_900_000);
        assert_eq!(tm.slot(63), Some(0xFFFF_FFFF));
        assert_eq!(tm.slot(64), None);
        assert_eq!(tm.slots()[TM_FRAME as usize], 3075);

        assert_eq!(tm.sun_resolved(), 2_000_000);
        assert_eq!(tm.sun_lit_fraction(), Some(0.6));
        assert_eq!(tm.sun_far_blocker_share(), Some(0.15));
        assert_eq!(tm.sun_near_misses_without_far_ray(), 0);
        assert_eq!(tm.local_init_validity_rate(), Some(0.8));
        assert_eq!(tm.temporal_reuse_rate(), Some(0.5));
        assert_eq!(tm.spatial_validity_rate(), Some(0.9));
        assert_eq!(tm.shade_lit_fraction(), Some(0.25));
        assert_eq!(tm.nan_rate(), Some(0.00001));
    }

    #[test]
    fn telemetry_metrics_never_divide_by_zero() {
        let tm = Telemetry::decode(&telemetry_bytes(&[(TM_MAGIC, TM_MAGIC_VALUE)])).expect("decode");
        assert_eq!(tm.sun_lit_fraction(), None);
        assert_eq!(tm.sun_far_blocker_share(), None);
        assert_eq!(tm.local_init_validity_rate(), None);
        assert_eq!(tm.temporal_reuse_rate(), None);
        assert_eq!(tm.spatial_validity_rate(), None);
        assert_eq!(tm.shade_lit_fraction(), None);
        assert_eq!(tm.nan_rate(), None);
        assert_eq!(tm.nan_count(), 0);
        assert_eq!(tm.sun_near_misses_without_far_ray(), 0);

        // Counter sums do not overflow.
        let tm = Telemetry::decode(&telemetry_bytes(&[
            (TM_MAGIC, TM_MAGIC_VALUE),
            (TM_SUN_RAYS_NEAR, u32::MAX),
            (TM_SUN_NEAR_HITS, u32::MAX),
            (TM_SUN_FAR_HITS, u32::MAX),
            (TM_SUN_LIT, u32::MAX),
        ]))
        .expect("decode");
        assert_eq!(tm.sun_resolved(), 3 * u64::from(u32::MAX));
        let share = tm.sun_far_blocker_share().expect("share");
        assert!((share - 1.0 / 3.0).abs() < 1e-12);

        // A near-only trace shows up as near misses without a far ray.
        let tm = Telemetry::decode(&telemetry_bytes(&[
            (TM_MAGIC, TM_MAGIC_VALUE),
            (TM_SUN_RAYS_NEAR, 1000),
            (TM_SUN_NEAR_HITS, 400),
            (TM_SUN_RAYS_FAR, 0),
            (TM_SUN_LIT, 600),
        ]))
        .expect("decode");
        assert_eq!(tm.sun_near_misses_without_far_ray(), 600);
    }

    #[test]
    fn telemetry_rejects_wrong_length_and_bad_magic() {
        let good = telemetry_bytes(&[(TM_MAGIC, TM_MAGIC_VALUE)]);
        assert_eq!(
            Telemetry::decode(&good[..255]),
            Err(TelemetryError::WrongLength { expected: 256, actual: 255 })
        );
        let mut long = good.clone();
        long.push(0);
        assert_eq!(
            Telemetry::decode(&long),
            Err(TelemetryError::WrongLength { expected: 256, actual: 257 })
        );
        assert_eq!(
            Telemetry::decode(&[]),
            Err(TelemetryError::WrongLength { expected: 256, actual: 0 })
        );
        assert_eq!(
            Telemetry::decode(&telemetry_bytes(&[])),
            Err(TelemetryError::BadMagic { found: 0 })
        );
        // The local meter's 'LLP1' packet magic is not ours.
        assert_eq!(
            Telemetry::decode(&telemetry_bytes(&[(TM_MAGIC, 0x3150_4C4C)])),
            Err(TelemetryError::BadMagic { found: 0x3150_4C4C })
        );
    }

    // ---------------------------------------------------------------------------------------
    // 9. Cross-language check against pt_direct_abi.hlsli
    // ---------------------------------------------------------------------------------------

    const HEADER_PATH: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../path-direct-pt/pt_direct_abi.hlsli");

    /// The header text, or `None` (with a printed note) when the file does not exist.
    fn read_header() -> Option<String> {
        match std::fs::read_to_string(HEADER_PATH) {
            Ok(text) => Some(text),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                println!("note: {HEADER_PATH} not found, skipping the cross-language check");
                None
            }
            Err(error) => panic!("cannot read {HEADER_PATH}: {error}"),
        }
    }

    /// `1920u`, `8191`, `0x0E1Fu`.
    fn parse_uint(token: &str) -> Option<u64> {
        let token = token.trim();
        let token = token.strip_suffix(['u', 'U']).unwrap_or(token);
        if let Some(hex) = token.strip_prefix("0x").or_else(|| token.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).ok()
        } else if !token.is_empty() && token.bytes().all(|b| b.is_ascii_digit()) {
            token.parse().ok()
        } else {
            None
        }
    }

    /// A plain integer literal or `(1u << Nu)`.
    fn parse_define_value(value: &str) -> Option<u64> {
        if let Some(number) = parse_uint(value) {
            return Some(number);
        }
        let inner = value.trim().strip_prefix('(')?.strip_suffix(')')?;
        let (left, right) = inner.split_once("<<")?;
        let (left, right) = (parse_uint(left)?, parse_uint(right)?);
        (left == 1 && right < 32).then(|| 1u64 << right)
    }

    /// A float literal with an `f` suffix and a decimal point: `1.0f`, `1.5f`.
    fn parse_float_define_value(value: &str) -> Option<f32> {
        let digits = value.trim().strip_suffix(['f', 'F'])?;
        let well_formed = digits.contains('.')
            && digits.bytes().all(|b| b.is_ascii_digit() || b == b'.')
            && digits.bytes().filter(|b| *b == b'.').count() == 1;
        if well_formed { digits.parse().ok() } else { None }
    }

    /// `(name, value text)` of every `#define NAME VALUE` (defines without a value are skipped).
    fn header_defines(text: &str) -> Vec<(String, String)> {
        let mut defines = Vec::new();
        for line in text.lines() {
            let Some(rest) = line.trim().strip_prefix("#define") else {
                continue;
            };
            let code = rest.split("//").next().unwrap_or("").trim();
            let (name, value) = match code.split_once(char::is_whitespace) {
                Some((name, value)) => (name, value.trim()),
                None => (code, ""),
            };
            if !value.is_empty() {
                defines.push((name.to_string(), value.to_string()));
            }
        }
        defines
    }

    struct HlslField {
        ty: String,
        name: String,
        /// Leading integer of the trailing `//` comment, if any.
        comment_number: Option<u64>,
    }

    /// Fields of `struct <name> { ... };` plus the leading integer of the comment after `};`.
    fn header_struct(text: &str, name: &str) -> (Vec<HlslField>, Option<u64>) {
        let mut lines = text.lines();
        let opening = format!("struct {name}");
        let found = lines.by_ref().any(|line| {
            line.trim().strip_prefix(&opening).is_some_and(|rest| {
                !rest.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
            })
        });
        assert!(found, "struct {name} not found in the header");

        let comment_number = |comment: Option<&str>| {
            comment.and_then(|c| c.split_whitespace().next()).and_then(parse_uint)
        };
        let mut fields = Vec::new();
        for line in lines {
            let line = line.trim();
            let (code, comment) = match line.split_once("//") {
                Some((code, comment)) => (code.trim(), Some(comment)),
                None => (line, None),
            };
            if code.starts_with("};") {
                return (fields, comment_number(comment));
            }
            if code.is_empty() || code == "{" {
                continue;
            }
            let declaration = code.strip_suffix(';').unwrap_or_else(|| panic!("unparsed line: {line}"));
            let mut tokens = declaration.split_whitespace();
            let (Some(ty), Some(field), None) = (tokens.next(), tokens.next(), tokens.next()) else {
                panic!("unparsed field line: {line}");
            };
            fields.push(HlslField {
                ty: ty.to_string(),
                name: field.to_string(),
                comment_number: comment_number(comment),
            });
        }
        panic!("struct {name} is not terminated");
    }

    fn hlsl_type_size(ty: &str) -> usize {
        match ty {
            "float4" => 16,
            "uint" | "float" => 4,
            other => panic!("unexpected HLSL type {other}"),
        }
    }

    #[test]
    fn header_parsers_handle_the_literal_forms() {
        assert_eq!(parse_define_value("1920u"), Some(1920));
        assert_eq!(parse_define_value("8191"), Some(8191));
        assert_eq!(parse_define_value("0x0E1Fu"), Some(0x0E1F));
        assert_eq!(parse_define_value("0x31544450u"), Some(0x3154_4450));
        assert_eq!(parse_define_value("(1u << 17u)"), Some(1 << 17));
        assert_eq!(parse_define_value("(1u << 0u)"), Some(1));
        assert_eq!(parse_define_value("(2u << 3u)"), None);
        assert_eq!(parse_define_value("1.5"), None);
        assert_eq!(parse_define_value("1.5f"), None);
        assert_eq!(parse_define_value("FOO"), None);
        assert_eq!(parse_float_define_value("1.5f"), Some(1.5));
        assert_eq!(parse_float_define_value("2.0f"), Some(2.0));
        assert_eq!(parse_float_define_value("16u"), None);
        assert_eq!(parse_float_define_value("0x0Fu"), None);
        assert_eq!(parse_float_define_value("0x1f"), None);
        assert_eq!(parse_float_define_value("inf"), None);
        assert_eq!(parse_float_define_value("1.5"), None);

        let text = "#ifndef G\n#define G\n#define A 12u // c\n  #define B (1u << 4u)   // d\n#define C 1.5\n";
        let defines = header_defines(text);
        assert_eq!(
            defines,
            vec![
                ("A".to_string(), "12u".to_string()),
                ("B".to_string(), "(1u << 4u)".to_string()),
                ("C".to_string(), "1.5".to_string()),
            ]
        );

        let text = "struct S2 { };\nstruct S // 8 bytes\n{\n    // note\n    float a; //   0 x\n    uint  b;// 4\n};  // 8\n";
        let (fields, total) = header_struct(text, "S");
        assert_eq!(total, Some(8));
        assert_eq!(fields.len(), 2);
        assert_eq!((fields[0].ty.as_str(), fields[0].name.as_str(), fields[0].comment_number), ("float", "a", Some(0)));
        assert_eq!((fields[1].ty.as_str(), fields[1].name.as_str(), fields[1].comment_number), ("uint", "b", Some(4)));
    }

    #[test]
    fn hlsl_header_defines_match_rust_constants() {
        let Some(text) = read_header() else {
            return;
        };

        let mut checked = 0usize;
        let mut checked_floats = 0usize;
        let mut header_names = Vec::new();
        for (name, value_text) in header_defines(&text) {
            if let Some(value) = parse_define_value(&value_text) {
                let entry = HLSL_DEFINES.iter().find(|(rust_name, _)| *rust_name == name);
                let Some((_, rust_value)) = entry else {
                    panic!("#define {name} {value_text} has no entry in HLSL_DEFINES");
                };
                assert_eq!(*rust_value, value, "#define {name} {value_text}");
                checked += 1;
            } else if let Some(value) = parse_float_define_value(&value_text) {
                let entry = HLSL_FLOAT_DEFINES.iter().find(|(rust_name, _)| *rust_name == name);
                let Some((_, rust_value)) = entry else {
                    panic!("#define {name} {value_text} has no entry in HLSL_FLOAT_DEFINES");
                };
                assert_eq!(rust_value.to_bits(), value.to_bits(), "#define {name} {value_text}");
                checked_floats += 1;
            } else {
                println!("note: #define {name} {value_text} is not a literal define, not checked");
                continue;
            }
            header_names.push(name);
        }

        // And the other direction: no stale Rust entry.
        let rust_names =
            HLSL_DEFINES.iter().map(|(n, _)| *n).chain(HLSL_FLOAT_DEFINES.iter().map(|(n, _)| *n));
        for name in rust_names {
            assert!(header_names.iter().any(|h| h == name), "{name} is no longer in the header");
        }
        assert_eq!(checked, HLSL_DEFINES.len());
        assert_eq!(checked_floats, HLSL_FLOAT_DEFINES.len());

        // The option names documented in the header are the ones this crate exposes.
        assert!(text.contains(&format!("{CHAR_ONLY_LIGHTS_SETTING_KEY} = on | off")));
        assert!(text.contains(&format!("{CHAR_ONLY_LIGHTS_ENV} = 1 | 0")));
        assert!(text.contains(&format!("alias {CHAR_ONLY_LIGHTS_ENV_ALIAS}")));
        assert!(text.contains(&format!(
            "{HMARGS_DIRECT_CHAR_ONLY_LIGHTS_NAME} = bit {HMARGS_DIRECT_CHAR_ONLY_LIGHTS_BIT}"
        )));
    }

    #[test]
    fn hlsl_header_cb_layout_matches_offset_of() {
        let Some(text) = read_header() else {
            return;
        };

        let (fields, total) = header_struct(&text, "PtDirectDiCB");
        assert_eq!(total, Some(448), "the `}};` comment of PtDirectDiCB");
        assert_eq!(fields.len(), CB_FIELDS.len(), "field count");

        let mut cursor = 0usize;
        for (hlsl, rust) in fields.iter().zip(CB_FIELDS) {
            assert_eq!(hlsl.name, rust.hlsl_name, "field order");
            assert_eq!(hlsl_type_size(&hlsl.ty), rust.size, "size of {}", hlsl.name);
            let Some(commented) = hlsl.comment_number else {
                panic!("{} has no offset comment", hlsl.name);
            };
            // `rust.offset` is the literal that is const-asserted against `offset_of!`.
            assert_eq!(commented as usize, rust.offset, "offset comment of {}", hlsl.name);
            assert_eq!(cursor, rust.offset, "{} is not contiguous", hlsl.name);
            cursor += rust.size;
        }
        assert_eq!(cursor, core::mem::size_of::<PtDirectDiCb>());

        // Spot-check the table against offset_of! directly as well.
        assert_eq!(offset_of!(PtDirectDiCb, sun_dir_and_radius), 192);
        assert_eq!(offset_of!(PtDirectDiCb, flags), 228);
        assert_eq!(offset_of!(PtDirectDiCb, far_mask_sun), 340);
        assert_eq!(offset_of!(PtDirectDiCb, reserved5), 432);
    }

    #[test]
    fn hlsl_header_packed_surface_and_bindings_match() {
        let Some(text) = read_header() else {
            return;
        };

        let (fields, _) = header_struct(&text, "PtDirectPackedSurface");
        let actual: Vec<(&str, &str)> =
            fields.iter().map(|field| (field.ty.as_str(), field.name.as_str())).collect();
        assert_eq!(
            actual,
            [("float", "viewDepth"), ("uint", "normalOct"), ("uint", "f0Mat"), ("uint", "roughFlags")]
        );
        let size: usize = fields.iter().map(|field| hlsl_type_size(&field.ty)).sum();
        assert_eq!(size, core::mem::size_of::<PtDirectPackedSurface>());
        let opening = text
            .lines()
            .find(|line| line.trim().starts_with("struct PtDirectPackedSurface"))
            .expect("struct line");
        assert!(opening.contains("// 16 bytes"), "{opening}");

        // Binding comment lines: `//   t3 ByteAddressBuffer  plRecords    (...)`.
        let expected: [(&str, u32, &str); 18] = [
            ("t", SRV_DEPTH, "depth"),
            ("t", SRV_DIFF_NORM, "diffNorm"),
            ("t", SRV_GB0, "gb0"),
            ("t", SRV_PL_RECORDS, "plRecords"),
            ("t", SRV_PL_PALETTE, "plPalette"),
            ("t", SRV_SCENE_NEAR, "ptSceneNear"),
            ("t", SRV_SCENE_FAR, "ptSceneFar"),
            ("t", SRV_NEIGHBOR_OFFSETS, "neighborOffsets"),
            ("t", SRV_MOTION_VECTORS, "motionVectors"),
            ("t", SRV_SPEC_F0, "specF0"),
            ("t", SRV_PROJ_SLOTS, "projSlots"),
            ("t", SRV_FLAGS_TEX, "flagsTex"),
            ("t", SRV_REGION_FADE_TEX, "regionFadeTex"),
            ("u", UAV_RESERVOIRS, "reservoirs"),
            ("u", UAV_SURFACES, "surfaces"),
            ("u", UAV_PT_DIRECT_DIFFUSE, "ptDirectDiffuse"),
            ("u", UAV_PT_DIRECT_SPECULAR, "ptDirectSpecular"),
            ("u", UAV_TELEMETRY, "telemetry"),
        ];
        let mut found = Vec::new();
        for line in text.lines() {
            let Some(comment) = line.trim().strip_prefix("//") else {
                continue;
            };
            let mut tokens = comment.split_whitespace();
            let (Some(register), Some(_ty), Some(name)) = (tokens.next(), tokens.next(), tokens.next())
            else {
                continue;
            };
            let split = register
                .strip_prefix('t')
                .map(|digits| ("t", digits))
                .or_else(|| register.strip_prefix('u').map(|digits| ("u", digits)));
            let Some((class, digits)) = split else {
                continue;
            };
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                let slot: u32 = digits.parse().expect("slot");
                found.push((class.to_string(), slot, name.to_string(), line.to_string()));
            }
        }
        assert_eq!(found.len(), expected.len(), "binding lines: {found:?}");
        for ((class, slot, name, _), (want_class, want_slot, want_name)) in found.iter().zip(expected) {
            assert_eq!((class.as_str(), *slot, name.as_str()), (want_class, want_slot, want_name));
        }
        let line_of = |name: &str| {
            found.iter().find(|entry| entry.2 == name).map(|entry| entry.3.clone()).expect("line")
        };
        assert!(line_of("ptDirectDiffuse").contains("TL_PS t244 space1"));
        assert!(line_of("ptDirectSpecular").contains("TL_PS t245 space1"));
        assert!(text.contains("= 2 + 1 + 1 = 4 root DWORDs."));
        assert!(text.contains(&format!("SRV descriptor table t0..t{}", SRV_COUNT - 1)));
        assert!(text.contains(&format!("UAV descriptor table u0..u{}", UAV_COUNT - 1)));
        // ptDirectDiffuse.a carries the character-only lights decision.
        assert!(text.contains("(shaded surface pixel ? 1 : 0) + (character-only lights OFF ? 2 : 0)"));
    }

    // ---------------------------------------------------------------------------------------
    // 10. Character-only lights toggle
    // ---------------------------------------------------------------------------------------

    #[test]
    fn char_only_lights_default_is_on() {
        assert_eq!(resolve_char_only_lights(None, None, None), Ok(true));
        assert_eq!(resolve_char_only_lights_from_env_map(None, |_| None), Ok(true));
        assert!(char_only_lights_enabled(PtDirectDiCb::default().flags));
        assert!(char_only_lights_enabled(DIRECT_FLAG_DEFAULT));
        assert_eq!(CHAR_ONLY_LIGHTS_SETTING_KEY, "pt_char_only_lights");
        assert_eq!(CHAR_ONLY_LIGHTS_ENV, "LARP_PT_CHAR_ONLY_LIGHTS");
        assert_eq!(CHAR_ONLY_LIGHTS_ENV_ALIAS, "PT_CHAR_ONLY_LIGHTS");
    }

    #[test]
    fn char_only_lights_setting_and_env_precedence() {
        // Setting alone.
        assert_eq!(resolve_char_only_lights(Some("on"), None, None), Ok(true));
        assert_eq!(resolve_char_only_lights(Some("off"), None, None), Ok(false));
        assert_eq!(resolve_char_only_lights(Some("  off \r\n"), None, None), Ok(false));

        // Each environment name overrides the setting, both ways.
        assert_eq!(resolve_char_only_lights(Some("on"), Some("0"), None), Ok(false));
        assert_eq!(resolve_char_only_lights(Some("off"), Some("1"), None), Ok(true));
        assert_eq!(resolve_char_only_lights(Some("on"), None, Some("0")), Ok(false));
        assert_eq!(resolve_char_only_lights(Some("off"), None, Some("1")), Ok(true));
        assert_eq!(resolve_char_only_lights(None, Some(" 0 "), None), Ok(false));
        assert_eq!(resolve_char_only_lights(None, None, Some("0")), Ok(false));

        // Both names set and agreeing is fine.
        assert_eq!(resolve_char_only_lights(Some("on"), Some("0"), Some("0")), Ok(false));
        assert_eq!(resolve_char_only_lights(Some("off"), Some("1"), Some("1")), Ok(true));

        // Both names set and disagreeing is an error, whatever the setting says.
        for setting in [None, Some("on"), Some("off")] {
            assert_eq!(
                resolve_char_only_lights(setting, Some("1"), Some("0")),
                Err(CharLightsError::EnvConflict { env: true, alias: false })
            );
            assert_eq!(
                resolve_char_only_lights(setting, Some("0"), Some("1")),
                Err(CharLightsError::EnvConflict { env: false, alias: true })
            );
        }
    }

    #[test]
    fn char_only_lights_rejects_unknown_values() {
        for bad in ["", " ", "ON", "Off", "true", "false", "1", "0", "yes", "on off"] {
            assert_eq!(
                resolve_char_only_lights(Some(bad), None, None),
                Err(CharLightsError::InvalidSetting { value: bad.to_owned() }),
                "setting {bad:?}"
            );
            // A bad setting is not hidden by a valid override.
            assert_eq!(
                resolve_char_only_lights(Some(bad), Some("1"), None),
                Err(CharLightsError::InvalidSetting { value: bad.to_owned() }),
                "setting {bad:?} with env"
            );
        }
        for bad in ["", " ", "on", "off", "true", "2", "-1", "01", "1 0"] {
            assert_eq!(
                resolve_char_only_lights(None, Some(bad), None),
                Err(CharLightsError::InvalidEnv { name: "LARP_PT_CHAR_ONLY_LIGHTS", value: bad.to_owned() }),
                "env {bad:?}"
            );
            assert_eq!(
                resolve_char_only_lights(None, None, Some(bad)),
                Err(CharLightsError::InvalidEnv { name: "PT_CHAR_ONLY_LIGHTS", value: bad.to_owned() }),
                "alias {bad:?}"
            );
            // A bad alias is not hidden by the primary name, nor a bad primary by the setting.
            assert_eq!(
                resolve_char_only_lights(Some("on"), Some("1"), Some(bad)),
                Err(CharLightsError::InvalidEnv { name: "PT_CHAR_ONLY_LIGHTS", value: bad.to_owned() }),
            );
            assert_eq!(
                resolve_char_only_lights(Some("off"), Some(bad), None),
                Err(CharLightsError::InvalidEnv { name: "LARP_PT_CHAR_ONLY_LIGHTS", value: bad.to_owned() }),
            );
        }
    }

    #[test]
    fn char_only_lights_env_map_asks_for_exactly_the_two_names() {
        let mut asked = Vec::new();
        let result = resolve_char_only_lights_from_env_map(Some("on"), |name| {
            asked.push(name.to_owned());
            (name == "PT_CHAR_ONLY_LIGHTS").then(|| "0".to_owned())
        });
        assert_eq!(result, Ok(false));
        assert_eq!(asked, ["LARP_PT_CHAR_ONLY_LIGHTS", "PT_CHAR_ONLY_LIGHTS"]);

        let result = resolve_char_only_lights_from_env_map(Some("on"), |name| {
            Some(if name == "LARP_PT_CHAR_ONLY_LIGHTS" { "1" } else { "0" }.to_owned())
        });
        assert_eq!(result, Err(CharLightsError::EnvConflict { env: true, alias: false }));

        let result = resolve_char_only_lights_from_env_map(Some("off"), |name| {
            (name == "LARP_PT_CHAR_ONLY_LIGHTS").then(|| "1".to_owned())
        });
        assert_eq!(result, Ok(true));
    }

    #[test]
    fn char_only_lights_apply_sets_and_clears_both_words() {
        let other_flags = DIRECT_FLAG_KNOWN_MASK & !DIRECT_FLAG_CHAR_ONLY_LIGHTS;
        let other_hm = !HMARGS_DIRECT_CHAR_ONLY_LIGHTS_MASK;
        assert_eq!(HMARGS_DIRECT_CHAR_ONLY_LIGHTS_MASK, 0x0001_0000);

        assert_eq!(apply_char_only_lights(0, 0, true), (0x0004, 0x0001_0000));
        assert_eq!(apply_char_only_lights(0, 0, false), (0, 0));
        assert_eq!(apply_char_only_lights(0x0004, 0x0001_0000, false), (0, 0));
        assert_eq!(apply_char_only_lights(0x0004, 0x0001_0000, true), (0x0004, 0x0001_0000));
        // The two words are forced into agreement even when they disagreed before.
        assert_eq!(apply_char_only_lights(0x0004, 0, false), (0, 0));
        assert_eq!(apply_char_only_lights(0, 0x0001_0000, true), (0x0004, 0x0001_0000));
        // No other bit of either word changes.
        assert_eq!(
            apply_char_only_lights(other_flags, other_hm, true),
            (DIRECT_FLAG_KNOWN_MASK, u32::MAX)
        );
        assert_eq!(apply_char_only_lights(DIRECT_FLAG_KNOWN_MASK, u32::MAX, false), (other_flags, other_hm));

        for enabled in [true, false] {
            let (flags, hm) = apply_char_only_lights(DIRECT_FLAG_DEFAULT, 0xF800, enabled);
            assert_eq!(char_only_lights_enabled(flags), enabled);
            assert_eq!(hm & HMARGS_DIRECT_CHAR_ONLY_LIGHTS_MASK != 0, enabled);
            assert_eq!(hm & 0xF800, 0xF800, "canonical bits 11..=15 untouched");

            let cb = PtDirectDiCb::default().with_char_only_lights(enabled);
            assert_eq!(cb.flags, flags);
            assert_eq!(cb.char_only_lights_enabled(), enabled);
            assert_eq!(PtDirectDiCb { flags: DIRECT_FLAG_DEFAULT, ..cb }, PtDirectDiCb::default());
            assert_eq!(cb.validate(), Ok(()));
        }
    }

    #[test]
    fn char_only_lights_contract_bit_check() {
        assert_eq!(HMARGS_DIRECT_CHAR_ONLY_LIGHTS_NAME, "DIRECT_CHAR_ONLY_LIGHTS");
        assert_eq!(check_contract_bit(Some(16)), Ok(()));
        assert_eq!(check_contract_bit(None), Err(CharLightsError::NotReservedInContract));
        for found in [0, 2, 11, 15, 17, 31] {
            assert_eq!(
                check_contract_bit(Some(found)),
                Err(CharLightsError::ContractBitMismatch { expected: 16, found })
            );
        }

        // The mirrored bit does not collide with the canonical bits already in use (11..=15,
        // PT_PICTURE = 15) and fits a 32-bit word.
        let (first, last) = HMARGS_CANONICAL_BITS_IN_USE;
        assert_eq!((first, last), (11, 15));
        let bit = HMARGS_DIRECT_CHAR_ONLY_LIGHTS_BIT;
        assert!(!(first..=last).contains(&bit));
        assert!(bit > last && bit < 32);
        let in_use_mask: u32 = (first..=last).map(|b| 1u32 << b).sum();
        assert_eq!(in_use_mask, 0xF800);
        assert_eq!(in_use_mask & HMARGS_DIRECT_CHAR_ONLY_LIGHTS_MASK, 0);
    }

    #[test]
    fn direct_diffuse_alpha_round_trips_the_four_states() {
        assert_eq!(direct_diffuse_alpha(false, true), 0.0);
        assert_eq!(direct_diffuse_alpha(true, true), 1.0);
        assert_eq!(direct_diffuse_alpha(false, false), 2.0);
        assert_eq!(direct_diffuse_alpha(true, false), 3.0);
        for valid in [false, true] {
            for enabled in [false, true] {
                let alpha = direct_diffuse_alpha(valid, enabled);
                assert_eq!(alpha_says_char_lights_off(alpha), !enabled, "alpha {alpha}");
                assert_eq!(alpha_says_valid(alpha), valid, "alpha {alpha}");
            }
        }
        // The threshold itself is OFF (`>=`), just below it is ON.
        assert!(alpha_says_char_lights_off(1.5));
        assert!(!alpha_says_char_lights_off(1.499));
        // A texture the compute pass never wrote, and garbage, read as ON (the shipped look).
        assert!(!alpha_says_char_lights_off(0.0));
        assert!(!alpha_says_char_lights_off(f32::NAN));
        assert!(!alpha_says_valid(0.0));
        assert!(!alpha_says_valid(f32::NAN));
    }
}
