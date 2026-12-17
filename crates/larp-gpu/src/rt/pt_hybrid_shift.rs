//! Host-side HybridShift v2 compute pipeline (`PtSnapshotLightsCS`,
//! `PtMatchLightsCS`, `PtTemporalShiftCS`) and telemetry readback.
//!
//! Canonical rebased `u247` (`PtMaterial`) tail imported directly from
//! `larp_pt_contract::layout`:
//! - `[HS_BASE .. HS_END)` = `[0x1704_9800 .. 0x1B44_E600)` (`71,323,136` B, 0 overlap with SHaRC v2/v3)
//! - `hmArgs.y` feature bit: `HS_ARM_BIT` = bit 11 (`0x0800`), disjoint from SHaRC/NEE/NPF bits
//!
//! Frame schedule (matching `host_hybrid_shift_v2_spec.json`):
//! 1. Before Gather (`2dc364df` / `940c2635`): if first arm, camera cut (`> 20 m`), or live-mode
//!    re-entry requested a clear, zero `[HS_BASE .. HS_END)` in 1 MiB chunks (`UAV -> COPY_DEST -> UAV`).
//! 2. Opaque G (`2dc364df`) & SSS G (`940c2635`) run with `hmArgs.y |= HS_ARM_BIT`, stamping the
//!    4-slot camera/sun ring and packing initial 960x544 `PtPathReservoirPacked`s into `u247`.
//! 3. After G: `record_snapshot_and_match` runs `UAVBarrier(u247)` -> `PtSnapshotLightsCS(4,1,1)`
//!    -> `UAVBarrier(u247)` -> `PtMatchLightsCS(4,1,1)` -> `UAVBarrier(u247)` once per epoch.
//!    Caller calls `self.host_compute_lost()`.
//! 4. Immediately before H (`34fb51b8`): `record_temporal_shift` runs `UAVBarrier(u247)` ->
//!    `PtTemporalShiftCS(tile_w/8, tile_h/4, 1)` -> `UAVBarrier(u247)` + periodic 512 B stats
//!    readback (`u247 + HS_BASE`, `'PHS2'` + `'PLM2'`). Caller calls `self.after_foreign(list)`
//!    and `self.host_compute_lost()`.

use std::sync::atomic::AtomicBool;

use super::*;

pub(crate) const HS_ARM_BIT: u32 = 1 << larp_pt_contract::layout::HS_ARM_BIT;

pub(super) const HS_BASE_U247: u64 = larp_pt_contract::layout::HS_BASE;
pub(super) const HS_TOTAL_BYTES: u64 = larp_pt_contract::layout::HS_TOTAL_BYTES;
pub(super) const HS_END: u64 = larp_pt_contract::layout::HS_END;
const HS_OFF_STATS: u64 = larp_pt_contract::layout::HS_OFF_STATS;
const HS_OFF_MATCH_STATS: u64 = larp_pt_contract::layout::HS_OFF_MATCH_STATS;
const HS_STATS_READBACK_BYTES: u64 = larp_pt_contract::layout::HS_STATS_READBACK_BYTES;
const HS_OFF_RESERVOIRS: u64 = larp_pt_contract::layout::HS_OFF_RESERVOIRS;

const HS_MAGIC_SHIFT: u32 = 0x3253_4850; // 'PHS2'
const HS_MAGIC_MATCH: u32 = 0x324D_4C50; // 'PLM2'

// TemporalShiftCB flags (`hybrid_shift_v2_layout.hlsli`).
#[allow(dead_code)]
const HS_FLAG_IDENTITY: u32 = 1 << 0;
const HS_FLAG_ENABLE_VISIBILITY: u32 = 1 << 1;
const HS_FLAG_ENABLE_BIAS_CORR: u32 = 1 << 2;
const HS_FLAG_ENABLE_LOCAL_LIGHT: u32 = 1 << 3;
const HS_FLAG_APPLY_DIFFUSE: u32 = 1 << 9;
const HS_DEFAULT_SHIFT_FLAGS: u32 =
    HS_FLAG_ENABLE_VISIBILITY | HS_FLAG_ENABLE_BIAS_CORR | HS_FLAG_ENABLE_LOCAL_LIGHT;

// MatchLightsCB flags (`hybrid_shift_v2_layout.hlsli`).
const HS_MATCH_FLAG_USE_PALETTE: u32 = 1 << 2;

// Default numeric tuning constants matching `pt_match_lights_v2.hlsl` & `pt_hybrid_shift_v2.hlsl`.
const DEFAULT_POS_TOLERANCE: f32 = 0.01;
const DEFAULT_RADIUS_TOLERANCE: f32 = 1e-3;
const DEFAULT_AXIS_DOT_MIN: f32 = 0.999;
const DEFAULT_HALF_LEN_TOLERANCE: f32 = 1e-3;
const DEFAULT_MAX_HISTORY_LENGTH: u32 = 12;
const DEFAULT_MAX_RESERVOIR_AGE: u32 = 20;
const DEFAULT_NORMAL_THRESHOLD: f32 = 0.90;
const DEFAULT_DEPTH_THRESHOLD: f32 = 0.05;
const DEFAULT_MAX_JACOBIAN: f32 = 10.0;
const DEFAULT_RAY_TMAX: f32 = 256.0;

const MATCH_GROUPS: u32 = 4;
const HS_PL_MAX_LIGHTS: u32 = 248;
const CAMERA_CUT_METERS: f32 = 20.0;

const CB_SLOTS: usize = 128;
const CB_STRIDE: usize = 256;
const CB_RING_BYTES: u64 = (CB_SLOTS * CB_STRIDE) as u64;

const SHIFT_SRV_SLOTS: usize = 64;
const SHIFT_SRVS_PER_SLOT: u32 = 8;
const SHIFT_DESCS_PER_SLOT: u32 = SHIFT_SRVS_PER_SLOT + 1; // 8 SRVs (t1..t8) + 1 UAV (u2)
const SHIFT_HEAP_DESCRIPTORS: u32 = (SHIFT_SRV_SLOTS as u32) * SHIFT_DESCS_PER_SLOT;

const ZERO_CHUNK_BYTES: u64 = 1 << 20;

const STATS_INTERVAL: u64 = 60;
const STATS_PENDING_CAP: u64 = 4;

// Embedded runtime SM 6.6 DXIL integrity pins (`host_hybrid_shift_v2_spec.json`).
const SNAPSHOT_DXIL_BYTES: usize = 8380;
const SNAPSHOT_DXIL_BLAKE3: &str =
    "cd6691b57efef3d699a1d81f241af4cf0849a51f8835a2e3d8f59e16db60e2dc";
const SNAPSHOT_DXIL_SHA256: &str =
    "4e837ab00471f3f5cf67ae1a239705c47c400b28bd0d69cb6d3e1e6d74052f4a";

const MATCH_DXIL_BYTES: usize = 6364;
const MATCH_DXIL_BLAKE3: &str =
    "cd3c3cdde784a426cdf488416b459342a38560ba985b6ce6a12b1355063a2700";
const MATCH_DXIL_SHA256: &str =
    "bd45d47fd57497c36f3c9e523823cf999a3abf84ce6ec958277b7e4fabde3023";

const SHIFT_DXIL_BYTES: usize = 61356;
const SHIFT_DXIL_BLAKE3: &str =
    "5e268f87b04c8759e5fbc8ceb834b4e898309eeeaa3e9e700871d31053bcae46";
const SHIFT_DXIL_SHA256: &str =
    "8df1a720f0c13c6ca20406c9609b126c19bfc2d9b51290949bcbec6709afbcc1";

// Contract layout invariants (zero hardcoded duplicate values).
const _: () = assert!(HS_BASE_U247 == larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES);
const _: () = assert!(HS_BASE_U247 + HS_TOTAL_BYTES == HS_END);
const _: () = assert!(HS_END < larp_pt_contract::layout::TOTAL_BYTES_LIMIT);
const _: () = assert!(HS_BASE_U247.is_multiple_of(256));
const _: () = assert!(HS_OFF_RESERVOIRS.is_multiple_of(256));
const _: () = assert!((HS_BASE_U247 + HS_OFF_RESERVOIRS).is_multiple_of(64));
const _: () = assert!(HS_OFF_STATS + 256 == HS_OFF_MATCH_STATS);
const _: () = assert!(HS_STATS_READBACK_BYTES == 512);
const _: () = assert!(HS_ARM_BIT == 0x0800);
const _: () = assert!(SHIFT_HEAP_DESCRIPTORS == 576);

/// Host-side `cbuffer MatchLightsCB : register(b0, space0)` matching
/// `pt_match_lights_v2.hlsl` & `host_hybrid_shift_v2_spec.json` byte-for-byte (64 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MatchLightsCB {
    pub hs_base_offset: u32,     // +0x00
    pub epoch: u32,              // +0x04
    pub frame_index: u32,        // +0x08
    pub flags: u32,              // +0x0C
    pub record_count: u32,       // +0x10
    pub record_byte_bias: u32,   // +0x14
    pub palette_count: u32,      // +0x18
    pub palette_byte_bias: u32,  // +0x1C
    pub cam_neg: [f32; 3],       // +0x20..+0x2C
    pub pos_tolerance: f32,      // +0x2C
    pub radius_tolerance: f32,   // +0x30
    pub axis_dot_min: f32,       // +0x34
    pub half_len_tolerance: f32, // +0x38
    pub pad0: u32,               // +0x3C
}

const _: () = assert!(std::mem::size_of::<MatchLightsCB>() == 64);
const _: () = assert!(std::mem::size_of::<MatchLightsCB>() <= CB_STRIDE);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, hs_base_offset) == 0x00);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, epoch) == 0x04);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, frame_index) == 0x08);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, flags) == 0x0C);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, record_count) == 0x10);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, record_byte_bias) == 0x14);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, palette_count) == 0x18);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, palette_byte_bias) == 0x1C);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, cam_neg) == 0x20);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, pos_tolerance) == 0x2C);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, radius_tolerance) == 0x30);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, axis_dot_min) == 0x34);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, half_len_tolerance) == 0x38);
const _: () = assert!(std::mem::offset_of!(MatchLightsCB, pad0) == 0x3C);

impl MatchLightsCB {
    fn new(
        epoch: u32,
        frame_index: u32,
        record_count: u32,
        record_byte_bias: u32,
        palette_count: u32,
        palette_byte_bias: u32,
        use_palette: bool,
    ) -> Self {
        Self {
            hs_base_offset: HS_BASE_U247 as u32,
            epoch,
            frame_index,
            flags: if use_palette { HS_MATCH_FLAG_USE_PALETTE } else { 0 },
            record_count: record_count.min(HS_PL_MAX_LIGHTS),
            record_byte_bias,
            palette_count,
            palette_byte_bias,
            cam_neg: [0.0; 3],
            pos_tolerance: DEFAULT_POS_TOLERANCE,
            radius_tolerance: DEFAULT_RADIUS_TOLERANCE,
            axis_dot_min: DEFAULT_AXIS_DOT_MIN,
            half_len_tolerance: DEFAULT_HALF_LEN_TOLERANCE,
            pad0: 0,
        }
    }

    fn to_bytes(self) -> [u8; 64] {
        let words: [u32; 16] = [
            self.hs_base_offset,
            self.epoch,
            self.frame_index,
            self.flags,
            self.record_count,
            self.record_byte_bias,
            self.palette_count,
            self.palette_byte_bias,
            self.cam_neg[0].to_bits(),
            self.cam_neg[1].to_bits(),
            self.cam_neg[2].to_bits(),
            self.pos_tolerance.to_bits(),
            self.radius_tolerance.to_bits(),
            self.axis_dot_min.to_bits(),
            self.half_len_tolerance.to_bits(),
            self.pad0,
        ];
        let mut out = [0u8; 64];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Host-side `cbuffer TemporalShiftCB : register(b0, space0)` matching
/// `pt_hybrid_shift_v2.hlsl` & `host_hybrid_shift_v2_spec.json` byte-for-byte (160 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TemporalShiftCB {
    pub hs_base_offset: u32,        // +0x00
    pub epoch: u32,                 // +0x04
    pub frame_index: u32,           // +0x08
    pub flags: u32,                 // +0x0C
    pub full_dim: [u32; 2],         // +0x10
    pub tile_dim: [u32; 2],         // +0x18
    pub max_history_length: u32,    // +0x20
    pub max_reservoir_age: u32,     // +0x24
    pub enable_reproj: u32,         // +0x28
    pub mode: u32,                  // +0x2C
    pub normal_threshold: f32,      // +0x30
    pub depth_threshold: f32,       // +0x34
    pub max_jacobian: f32,          // +0x38
    pub ray_tmax: f32,              // +0x3C
    pub mv_scale: [f32; 2],         // +0x40
    pub inv_full_dim: [f32; 2],     // +0x48
    pub prev_vp0: [f32; 4],         // +0x50
    pub prev_vp1: [f32; 4],         // +0x60
    pub prev_vp2: [f32; 4],         // +0x70
    pub prev_vp3: [f32; 4],         // +0x80
    pub host_cam_neg: [f32; 3],     // +0x90
    pub uniform_random_number: u32, // +0x9C
}

const _: () = assert!(std::mem::size_of::<TemporalShiftCB>() == 160);
const _: () = assert!(std::mem::size_of::<TemporalShiftCB>() <= CB_STRIDE);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, hs_base_offset) == 0x00);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, epoch) == 0x04);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, frame_index) == 0x08);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, flags) == 0x0C);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, full_dim) == 0x10);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, tile_dim) == 0x18);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, max_history_length) == 0x20);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, max_reservoir_age) == 0x24);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, enable_reproj) == 0x28);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, mode) == 0x2C);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, normal_threshold) == 0x30);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, depth_threshold) == 0x34);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, max_jacobian) == 0x38);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, ray_tmax) == 0x3C);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, mv_scale) == 0x40);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, inv_full_dim) == 0x48);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, prev_vp0) == 0x50);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, prev_vp1) == 0x60);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, prev_vp2) == 0x70);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, prev_vp3) == 0x80);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, host_cam_neg) == 0x90);
const _: () = assert!(std::mem::offset_of!(TemporalShiftCB, uniform_random_number) == 0x9C);

impl TemporalShiftCB {
    #[allow(clippy::too_many_arguments)]
    fn new(
        epoch: u32,
        frame_index: u32,
        full_dim: [u32; 2],
        enable_reproj: u32,
        mode: u32,
        mv_scale: [f32; 2],
        prev_vp: [[f32; 4]; 4],
        apply_diffuse: bool,
    ) -> Self {
        let tile_dim = [full_dim[0] / 2, full_dim[1] / 2];
        let inv_full_dim = [
            if full_dim[0] > 0 { 1.0 / full_dim[0] as f32 } else { 0.0 },
            if full_dim[1] > 0 { 1.0 / full_dim[1] as f32 } else { 0.0 },
        ];
        // Deterministic per-frame permutation salt (Wang hash of epoch ^ frame).
        let mut salt = epoch.wrapping_mul(0x9E37_79B9) ^ frame_index.wrapping_mul(0x85EB_CA6B);
        salt ^= salt >> 16;
        salt = salt.wrapping_mul(0x7FEB_352D);
        salt ^= salt >> 15;
        Self {
            hs_base_offset: HS_BASE_U247 as u32,
            epoch,
            frame_index,
            flags: HS_DEFAULT_SHIFT_FLAGS | if apply_diffuse { HS_FLAG_APPLY_DIFFUSE } else { 0 },
            full_dim,
            tile_dim,
            max_history_length: DEFAULT_MAX_HISTORY_LENGTH,
            max_reservoir_age: DEFAULT_MAX_RESERVOIR_AGE,
            enable_reproj,
            mode,
            normal_threshold: DEFAULT_NORMAL_THRESHOLD,
            depth_threshold: DEFAULT_DEPTH_THRESHOLD,
            max_jacobian: DEFAULT_MAX_JACOBIAN,
            ray_tmax: DEFAULT_RAY_TMAX,
            mv_scale,
            inv_full_dim,
            prev_vp0: prev_vp[0],
            prev_vp1: prev_vp[1],
            prev_vp2: prev_vp[2],
            prev_vp3: prev_vp[3],
            host_cam_neg: [0.0; 3],
            uniform_random_number: salt,
        }
    }

    fn to_bytes(self) -> [u8; 160] {
        let words: [u32; 40] = [
            self.hs_base_offset,
            self.epoch,
            self.frame_index,
            self.flags,
            self.full_dim[0],
            self.full_dim[1],
            self.tile_dim[0],
            self.tile_dim[1],
            self.max_history_length,
            self.max_reservoir_age,
            self.enable_reproj,
            self.mode,
            self.normal_threshold.to_bits(),
            self.depth_threshold.to_bits(),
            self.max_jacobian.to_bits(),
            self.ray_tmax.to_bits(),
            self.mv_scale[0].to_bits(),
            self.mv_scale[1].to_bits(),
            self.inv_full_dim[0].to_bits(),
            self.inv_full_dim[1].to_bits(),
            self.prev_vp0[0].to_bits(),
            self.prev_vp0[1].to_bits(),
            self.prev_vp0[2].to_bits(),
            self.prev_vp0[3].to_bits(),
            self.prev_vp1[0].to_bits(),
            self.prev_vp1[1].to_bits(),
            self.prev_vp1[2].to_bits(),
            self.prev_vp1[3].to_bits(),
            self.prev_vp2[0].to_bits(),
            self.prev_vp2[1].to_bits(),
            self.prev_vp2[2].to_bits(),
            self.prev_vp2[3].to_bits(),
            self.prev_vp3[0].to_bits(),
            self.prev_vp3[1].to_bits(),
            self.prev_vp3[2].to_bits(),
            self.prev_vp3[3].to_bits(),
            self.host_cam_neg[0].to_bits(),
            self.host_cam_neg[1].to_bits(),
            self.host_cam_neg[2].to_bits(),
            self.uniform_random_number,
        ];
        let mut out = [0u8; 160];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

pub(crate) fn snapshot_lights_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_snapshot_lights_v2.dxil")
}

pub(crate) fn match_lights_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_match_lights_v2.dxil")
}

pub(crate) fn temporal_shift_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_hybrid_shift_v2.dxil")
}

fn verify_embedded_dxil(
    data: &'static [u8],
    expected_len: usize,
    expected_blake3: &str,
    expected_sha256: &str,
) -> Option<&'static [u8]> {
    let b3 = blake3::Hash::from_hex(expected_blake3).ok()?;
    let sha = crate::pt_config::hex32(&crate::pt_config::sha256(data));
    (data.len() == expected_len
        && data.starts_with(b"DXBC")
        && blake3::hash(data) == b3
        && sha == expected_sha256)
        .then_some(data)
}

fn snapshot_lights_code() -> Option<&'static [u8]> {
    verify_embedded_dxil(
        snapshot_lights_raw_bytes(),
        SNAPSHOT_DXIL_BYTES,
        SNAPSHOT_DXIL_BLAKE3,
        SNAPSHOT_DXIL_SHA256,
    )
}

fn match_lights_code() -> Option<&'static [u8]> {
    verify_embedded_dxil(
        match_lights_raw_bytes(),
        MATCH_DXIL_BYTES,
        MATCH_DXIL_BLAKE3,
        MATCH_DXIL_SHA256,
    )
}

fn temporal_shift_code() -> Option<&'static [u8]> {
    verify_embedded_dxil(
        temporal_shift_raw_bytes(),
        SHIFT_DXIL_BYTES,
        SHIFT_DXIL_BLAKE3,
        SHIFT_DXIL_SHA256,
    )
}

/// Shared 4-parameter root signature (8 root DWORDs) for `PtSnapshotLightsCS` & `PtMatchLightsCS`:
/// - Param 0: Root CBV `b0, space0` (`MatchLightsCB`)
/// - Param 1: Root SRV `t0, space0` (`plRecords`)
/// - Param 2: Root SRV `t1, space0` (`plPalette`)
/// - Param 3: Root UAV `u0, space0` (`hsBuf` = `u247` GPU VA)
fn serialize_match_root_signature() -> windows::core::Result<ID3DBlob> {
    let desc_param = |kind, reg| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: reg,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        desc_param(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
        desc_param(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        desc_param(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        desc_param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
    ];
    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: `params` stays alive across serialization; `blob` receives the output.
    unsafe { D3D12SerializeVersionedRootSignature(&versioned, &mut blob, None)? };
    blob.ok_or_else(windows::core::Error::empty)
}

/// 6-parameter root signature (10 root DWORDs + 1 `PointClamp` static sampler) for `PtTemporalShiftCS`:
/// - Param 0: Root CBV `b0, space0` (`TemporalShiftCB`, 2 DW)
/// - Param 1: Root UAV `u0, space0` (`hsBuf` = `u247` GPU VA, 2 DW)
/// - Param 2: Root UAV `u1, space0` (`ptReservoirBuf` = `u247 + HS_BASE + HS_OFF_RESERVOIRS`, 2 DW)
/// - Param 3: Root SRV `t0, space0` (`ptScene`, near-TLAS, 2 DW)
/// - Param 4: SRV Table `t1..t8, space0` (`depth, gbufNorm, gbufMat, mv, prevDepth, prevNorm, prevMeta, gbufAlbedo`, 1 DW)
/// - Param 5: UAV Table `u2, space0` (`preHDiffTex`, `RWTexture2D<uint>` packed `R9G9B9E5`; null when apply is off, 1 DW)
/// - Static Sampler `s0, space0`: `PointClamp`
fn serialize_shift_root_signature() -> windows::core::Result<ID3DBlob> {
    let desc_param = |kind, reg| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: reg,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let srv_range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: SHIFT_SRVS_PER_SLOT,
        BaseShaderRegister: 1,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let uav_range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 2,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let params = [
        desc_param(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
        desc_param(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        desc_param(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        desc_param(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &srv_range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &uav_range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let static_sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        MinLOD: 0.0,
        MaxLOD: D3D12_FLOAT32_MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 1,
                pStaticSamplers: &static_sampler,
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: `srv_range`, `params`, and `static_sampler` stay alive across serialization.
    unsafe { D3D12SerializeVersionedRootSignature(&versioned, &mut blob, None)? };
    blob.ok_or_else(windows::core::Error::empty)
}

fn create_root_signature_from_blob(
    device: &ID3D12Device,
    label: &'static str,
    blob: windows::core::Result<ID3DBlob>,
) -> Option<ID3D12RootSignature> {
    let blob = match blob {
        Ok(b) => b,
        Err(error) => {
            tracing::warn!(label, %error, "PT_HS2 root signature serialization failed");
            return None;
        }
    };
    // SAFETY: `blob` is a live serialized root signature owned for the duration of the call.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    match unsafe { device.CreateRootSignature::<ID3D12RootSignature>(0, bytes) } {
        Ok(root) => Some(root),
        Err(error) => {
            tracing::warn!(label, %error, "PT_HS2 root signature creation failed");
            None
        }
    }
}

fn create_compute_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    name: &'static str,
    dxil: &[u8],
) -> Option<ID3D12PipelineState> {
    if !dxil.starts_with(b"DXBC") || dxil.len() < 32 {
        return None;
    }
    // SAFETY: borrowed root survives creation; static DXIL bytes are verified.
    let created = unsafe {
        device.CreateComputePipelineState::<ID3D12PipelineState>(
            &D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            },
        )
    };
    match created {
        Ok(pso) => Some(pso),
        Err(error) => {
            tracing::warn!(name, %error, "PT_HS2 compute PSO unavailable");
            None
        }
    }
}

struct Hs2Passes {
    match_root: ID3D12RootSignature,
    snapshot_pso: ID3D12PipelineState,
    match_pso: ID3D12PipelineState,
    shift_root: ID3D12RootSignature,
    shift_pso: ID3D12PipelineState,
    srv_heap: ID3D12DescriptorHeap,
    srv_step: usize,
    srv_cursor: AtomicU64,
    cb_ring: ID3D12Resource,
    cb_gpu: u64,
    cb_data: *mut u8,
    cb_cursor: AtomicU64,
    zero_buf: ID3D12Resource,
    pending_readbacks: AtomicU64,
}

// SAFETY: D3D12 interfaces are free-threaded; CB slots and SRV table slots are
// claimed atomically per dispatch, and `zero_buf` is immutable read-only upload memory.
unsafe impl Send for Hs2Passes {}
unsafe impl Sync for Hs2Passes {}

static PASSES: OnceLock<Option<Hs2Passes>> = OnceLock::new();

fn make_passes() -> Option<Hs2Passes> {
    let host = host()?;
    let snap_dxil = snapshot_lights_code()?;
    let match_dxil = match_lights_code()?;
    let shift_dxil = temporal_shift_code()?;

    let match_root = create_root_signature_from_blob(
        &host.device,
        "match_lights",
        serialize_match_root_signature(),
    )?;
    let snapshot_pso =
        create_compute_pso(&host.device, &match_root, "PtSnapshotLightsCS", snap_dxil)?;
    let match_pso = create_compute_pso(&host.device, &match_root, "PtMatchLightsCS", match_dxil)?;

    let shift_root = create_root_signature_from_blob(
        &host.device,
        "temporal_shift",
        serialize_shift_root_signature(),
    )?;
    let shift_pso =
        create_compute_pso(&host.device, &shift_root, "PtTemporalShiftCS", shift_dxil)?;

    // SAFETY: plain creation of a 512-descriptor shader-visible SRV heap (64 x 8 slots).
    let srv_heap: ID3D12DescriptorHeap = match unsafe {
        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: SHIFT_HEAP_DESCRIPTORS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    } {
        Ok(heap) => heap,
        Err(error) => {
            tracing::warn!(%error, "PT_HS2 SRV descriptor heap creation failed");
            return None;
        }
    };
    // SAFETY: live host device for process lifetime.
    let srv_step = unsafe {
        host.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    if srv_step == 0 {
        tracing::warn!("PT_HS2 invalid SRV descriptor increment size");
        return None;
    }

    let (cb_ring, cb_data) =
        host.upload_buffer(crate::hostmem::Pool::RayTracing, CB_RING_BYTES)?;
    if cb_data.is_null() {
        tracing::warn!("PT_HS2 CB upload ring mapping unavailable");
        return None;
    }
    // SAFETY: live upload buffer owned by `Hs2Passes` for the process lifetime.
    let cb_gpu = unsafe { cb_ring.GetGPUVirtualAddress() };
    if cb_gpu == 0 || !cb_gpu.is_multiple_of(256) || cb_gpu.checked_add(CB_RING_BYTES).is_none() {
        tracing::warn!(cb_gpu, "PT_HS2 CB upload ring address invalid");
        return None;
    }
    crate::host::name(&cb_ring, || "PT HybridShift v2 CB ring".into());

    let (zero_buf, zero_ptr) =
        host.upload_buffer(crate::hostmem::Pool::RayTracing, ZERO_CHUNK_BYTES)?;
    if zero_ptr.is_null() {
        tracing::warn!("PT_HS2 zero upload buffer mapping unavailable");
        return None;
    }
    // SAFETY: upload buffer mapped for `ZERO_CHUNK_BYTES`; zeroed once and unmapped.
    unsafe {
        std::ptr::write_bytes(zero_ptr, 0, ZERO_CHUNK_BYTES as usize);
        zero_buf.Unmap(
            0,
            Some(&D3D12_RANGE {
                Begin: 0,
                End: ZERO_CHUNK_BYTES as usize,
            }),
        );
    }
    crate::host::name(&zero_buf, || "PT HybridShift v2 zero chunk".into());

    tracing::info!(
        hs_base = format_args!("{HS_BASE_U247:#x}"),
        hs_end = format_args!("{HS_END:#x}"),
        hs_bytes = HS_TOTAL_BYTES,
        "PT_HS2 active"
    );

    Some(Hs2Passes {
        match_root,
        snapshot_pso,
        match_pso,
        shift_root,
        shift_pso,
        srv_heap,
        srv_step,
        srv_cursor: AtomicU64::new(0),
        cb_ring,
        cb_gpu,
        cb_data,
        cb_cursor: AtomicU64::new(0),
        zero_buf,
        pending_readbacks: AtomicU64::new(0),
    })
}

fn passes() -> Option<&'static Hs2Passes> {
    PASSES
        .get_or_init(|| {
            let made = make_passes();
            if made.is_none() {
                tracing::warn!("PT_HS2 disabled: failed to initialize compute passes");
            }
            made
        })
        .as_ref()
}

fn cache_ready() -> Option<&'static PtMaterial> {
    let cache = made()?.material.as_ref()?;
    (cache.hybrid_shift_v2
        && cache.bytes >= HS_END
        && cache.gpu != 0
        && cache.gpu.checked_add(HS_END).is_some())
    .then_some(cache)
}

/// True iff HybridShift v2 is authorized by profile + `LARP_PT_HYBRID_SHIFT`
/// (and `LARP_PT_SHARC=1`), live mode enables SHaRC/PT (`>= 2`),
/// `LARP_PT_NO_PROBE_FALLBACK` is off, the verified pack declares `HS_ARM`,
/// `u247` is allocated to `HS_END`, and all 3 compute PSOs initialized cleanly.
pub(crate) fn armed() -> bool {
    if super::pt_sharc::no_probe_fallback()
        || super::pt_sharc::live_mode() < 2
        || !crate::pt_material::hybrid_shift_v2_profile()
    {
        return false;
    }
    let Some(plan) = crate::pt_material::verified_plan() else {
        return false;
    };
    if plan.feature_mask() & HS_ARM_BIT == 0 {
        return false;
    }
    cache_ready().is_some() && passes().is_some()
}

// Clear `[HS_BASE .. HS_END)` once on first armed frame and on any camera cut or live-mode toggle.
static CLEAR_PENDING: AtomicBool = AtomicBool::new(true);
static LAST_CAM_WORLD: Mutex<Option<[f32; 3]>> = Mutex::new(None);
static ALBEDO_VIEW: Mutex<Option<crate::descriptor::View>> = Mutex::new(None);

/// Requests a 1-frame GPU zero-clear of `[HS_BASE .. HS_END)` before the next Gather.
pub(crate) fn request_clear(reason: &'static str) {
    if !crate::pt_material::hybrid_shift_v2_profile() {
        return;
    }
    CLEAR_PENDING.store(true, Ordering::Release);
    tracing::info!(reason, "PT_HS2 clear_tail triggered");
}

fn check_camera_cut(prev: &mut Option<[f32; 3]>, pos: [f32; 3]) -> Option<f32> {
    if !pos.iter().all(|v| v.is_finite()) {
        return None;
    }
    let cut = prev.and_then(|old| {
        let dx = pos[0] - old[0];
        let dy = pos[1] - old[1];
        let dz = pos[2] - old[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        (dist.is_finite() && dist > CAMERA_CUT_METERS).then_some(dist)
    });
    *prev = Some(pos);
    cut
}

/// Observes the live camera world position and requests a 1-frame zero-clear of
/// `[HS_BASE .. HS_END)` whenever a camera cut/teleport (`> 20.0 m`) occurs.
pub(crate) fn note_camera_world_pos(pos: [f32; 3]) {
    if !crate::pt_material::hybrid_shift_v2_profile() {
        return;
    }
    let mut guard = LAST_CAM_WORLD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(dist) = check_camera_cut(&mut guard, pos) {
        CLEAR_PENDING.store(true, Ordering::Release);
        tracing::info!(dist, pos = ?pos, reason = "camera_cut", "PT_HS2 clear_tail triggered");
    }
}

/// Records the live `gbufAlbedoTex` (`gb0`) view observed on Gather (`0/70`) or
/// `f0c91b4d2578f5bf` (`0/73`) for `PtTemporalShiftCS` `t8`.
pub(crate) fn note_albedo_view(view: crate::descriptor::View) {
    if !crate::pt_material::hybrid_shift_v2_profile() {
        return;
    }
    *ALBEDO_VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some(view);
}

fn hs_tail_zero_ranges() -> impl Iterator<Item = (u64, u64)> {
    (0..HS_TOTAL_BYTES)
        .step_by(ZERO_CHUNK_BYTES as usize)
        .map(|rel| (HS_BASE_U247 + rel, ZERO_CHUNK_BYTES.min(HS_TOTAL_BYTES - rel)))
}

/// If a clear of `[HS_BASE .. HS_END)` is pending (first arm, camera cut, or
/// mode toggle), records chunked `CopyBufferRegion` zeroing onto `list` before G runs.
pub(crate) fn maybe_clear_pending(list: &HostList) -> bool {
    if !armed() || !CLEAR_PENDING.load(Ordering::Acquire) {
        return false;
    }
    let Some(cache) = cache_ready() else {
        return false;
    };
    let Some(work) = passes() else {
        return false;
    };
    // SAFETY: `cache.resource` is owned by `Ready` for the process lifetime.
    let desc = unsafe { cache.resource.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < HS_END {
        return false;
    }
    if !CLEAR_PENDING.swap(false, Ordering::AcqRel) {
        return false;
    }

    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&cache.resource);
    list.keep(&work.zero_buf);

    // SAFETY: `cache.resource` is in `UNORDERED_ACCESS`, sized `>= HS_END`;
    // `work.zero_buf` stays in `GENERIC_READ` with `ZERO_CHUNK_BYTES` zeroed bytes.
    unsafe {
        let cmd = &list.list;
        cmd.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        for (dst_off, len) in hs_tail_zero_ranges() {
            cmd.CopyBufferRegion(&cache.resource, dst_off, &work.zero_buf, 0, len);
        }
        cmd.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    tracing::info!(
        hs_base = format_args!("{HS_BASE_U247:#x}"),
        hs_bytes = HS_TOTAL_BYTES,
        "PT_HS2 cleared u247 tail"
    );
    true
}

/// Captured live `plRecords` (`0/34`) or `plPalette` (`0/37`) GPU buffer binding from Gather.
pub(crate) struct LightBufferBinding {
    pub resource: ID3D12Resource,
    pub gpu_va: u64,
    pub byte_bias: u32,
    pub count: u32,
}

/// Per-Gather state carried from `bind()` to `after_compute()` for `PtSnapshotLightsCS` + `PtMatchLightsCS`.
pub(crate) struct GatherPending {
    pub epoch: u32,
    pub frame_index: u32,
    pub near_title: Option<u64>,
    pub near_gpu: u64,
    pub pl_records: Option<LightBufferBinding>,
    pub pl_palette: Option<LightBufferBinding>,
}

/// True when opt-in display-apply to pre-`H` diffuse (`LARP_PT_HYBRID_SHIFT_APPLY`) is enabled.
#[inline]
pub(crate) fn apply_enabled() -> bool {
    crate::pt_config::pt_hybrid_shift_apply()
}

fn validate_pre_h_diff_uav(desc: &D3D12_RESOURCE_DESC, casts: &[u32], full_dim: [u32; 2]) -> bool {
    let r32_uav = desc.Format == DXGI_FORMAT_R32_UINT
        || desc.Format == DXGI_FORMAT_R32_TYPELESS
        || casts.contains(&(DXGI_FORMAT_R32_UINT.0 as u32));
    let rgb9e5_srv = desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        || casts.contains(&(DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32));
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels >= 1
        && desc.SampleDesc.Count == 1
        && desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        && r32_uav
        && rgb9e5_srv
        && desc.Width == u64::from(full_dim[0])
        && desc.Height == full_dim[1]
}

fn resolve_apply_target(
    list: &HostList,
    res_id: usize,
    full_dim: [u32; 2],
) -> Option<(ID3D12Resource, u32)> {
    let warn_once = |reason: &str, fmt: Option<i32>, w: u64, h: u32, flags: u32, layout: Option<u32>| {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                reason,
                ?fmt,
                w,
                h,
                flags = format_args!("{flags:#x}"),
                ?layout,
                "PT_HS2 display-apply skipped (fail-closed, logged once)"
            );
        }
    };
    if res_id == 0 {
        return None;
    }
    let pin = crate::resource::held_texture(res_id)?;
    let copy = crate::resource::host_copy_made(pin.get())?;
    // SAFETY: `Arc<HostTexture>` retains `copy.texture`.
    let desc = unsafe { copy.texture.GetDesc() };
    if !validate_pre_h_diff_uav(&desc, copy.casts(), full_dim) {
        warn_once(
            "pre_h_diff not R32_UINT UAV + R9G9B9E5-viewable at full_dim",
            Some(desc.Format.0),
            desc.Width,
            desc.Height,
            desc.Flags.0 as u32,
            None,
        );
        return None;
    }
    if copy.rest().is_some() {
        warn_once(
            "pre_h_diff is layer-owned (expected title-managed enhanced-barrier texture)",
            Some(desc.Format.0),
            desc.Width,
            desc.Height,
            desc.Flags.0 as u32,
            None,
        );
        return None;
    }
    let layout = list.layout_of_now(&copy, 0);
    let Some(l) = layout.filter(|&l| l != crate::barriers::LAYOUT_UNDEFINED) else {
        warn_once(
            "pre_h_diff layout unknown or UNDEFINED before H",
            Some(desc.Format.0),
            desc.Width,
            desc.Height,
            desc.Flags.0 as u32,
            layout,
        );
        return None;
    };
    Some((copy.texture.clone(), l))
}

/// Live `H` (`34fb51b8`) inputs passed to `record_temporal_shift`.
pub(crate) struct TemporalShiftInputs {
    /// `[depth, gbufNorm, gbufMat, mv, prevDepth, prevNorm, prevMeta]` from `H`'s descriptor tables.
    pub views: [crate::descriptor::View; 7],
    /// Optional `pre_h_diff` (`s1/15`) resource ID, populated only when `apply_enabled()` is true.
    pub pre_h_diff: Option<usize>,
    pub enable_reproj: u32,
    pub mode: u32,
    pub mv_scale: [f32; 2],
    pub prev_vp: [[f32; 4]; 4],
}

#[derive(Default)]
struct Hs2EpochState {
    matched_epoch: u32,
    pending_shift_epoch: u32,
    pending_frame_index: u32,
    pending_near_title: Option<u64>,
    pending_near_gpu: u64,
    shifted_epoch: u32,
    shifted_count: u64,
}

impl Hs2EpochState {
    fn claim_snapshot_match(
        &mut self,
        epoch: u32,
        frame_index: u32,
        near_title: Option<u64>,
        near_gpu: u64,
    ) -> bool {
        if epoch == 0 || epoch == self.matched_epoch {
            return false;
        }
        self.matched_epoch = epoch;
        self.pending_shift_epoch = epoch;
        self.pending_frame_index = frame_index;
        self.pending_near_title = near_title;
        self.pending_near_gpu = near_gpu;
        true
    }

    fn claim_temporal_shift(&mut self) -> Option<(u32, u32, Option<u64>, u64, u64)> {
        if self.pending_shift_epoch == 0 || self.pending_shift_epoch == self.shifted_epoch {
            return None;
        }
        let epoch = self.pending_shift_epoch;
        let frame_index = self.pending_frame_index;
        let near_title = self.pending_near_title;
        let near_gpu = self.pending_near_gpu;
        self.shifted_epoch = epoch;
        self.pending_shift_epoch = 0;
        self.shifted_count = self.shifted_count.saturating_add(1);
        Some((epoch, frame_index, near_title, near_gpu, self.shifted_count))
    }
}

static EPOCHS: Mutex<Hs2EpochState> = Mutex::new(Hs2EpochState {
    matched_epoch: 0,
    pending_shift_epoch: 0,
    pending_frame_index: 0,
    pending_near_title: None,
    pending_near_gpu: 0,
    shifted_epoch: 0,
    shifted_count: 0,
});

fn upload_cb(work: &Hs2Passes, bytes: &[u8]) -> u64 {
    debug_assert!(bytes.len() <= CB_STRIDE);
    let slot = (work.cb_cursor.fetch_add(1, Ordering::Relaxed) as usize) % CB_SLOTS;
    let cb_offset = slot * CB_STRIDE;
    // SAFETY: `cb_data` is persistently mapped for `CB_SLOTS * CB_STRIDE` bytes,
    // and each call claims a disjoint 256-byte slot.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), work.cb_data.add(cb_offset), bytes.len());
    }
    work.cb_gpu + cb_offset as u64
}

fn should_readback(shifted_count: u64) -> bool {
    shifted_count == 1 || shifted_count.is_multiple_of(STATS_INTERVAL)
}

/// Dispatches `PtSnapshotLightsCS(4, 1, 1)` + `UAVBarrier(u247)` + `PtMatchLightsCS(4, 1, 1)`
/// once per epoch immediately after Gather (`2dc364df` / `940c2635`).
///
/// Returns `true` if compute root signature / PSO state on `list` was modified
/// (caller MUST call `self.host_compute_lost()`).
pub(crate) fn record_snapshot_and_match(list: &HostList, gather: &GatherPending) -> bool {
    if gather.epoch == 0 || !armed() {
        return false;
    }
    let Some(cache) = cache_ready() else {
        return false;
    };
    let Some(work) = passes() else {
        return false;
    };
    // SAFETY: `cache.resource` is owned by `Ready` for the process lifetime.
    let desc = unsafe { cache.resource.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < HS_END {
        return false;
    }
    let claimed = EPOCHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .claim_snapshot_match(
            gather.epoch,
            gather.frame_index,
            gather.near_title,
            gather.near_gpu,
        );
    if !claimed {
        return false;
    }

    // Bind live plRecords / plPalette if available; otherwise bind `cache.gpu` as a safe
    // dummy SRV with `record_count = 0` so snapshot/match cleanly zero-fills id maps.
    let (rec_va, rec_bias, rec_count) = match &gather.pl_records {
        Some(b) if b.gpu_va != 0 && b.gpu_va.is_multiple_of(4) => {
            list.keep(&b.resource);
            (b.gpu_va, b.byte_bias, b.count)
        }
        _ => (cache.gpu, 0, 0),
    };
    let (pal_va, pal_bias, pal_count, use_pal) = match &gather.pl_palette {
        Some(b) if b.gpu_va != 0 && b.gpu_va.is_multiple_of(4) && b.count > 0 => {
            list.keep(&b.resource);
            (b.gpu_va, b.byte_bias, b.count, true)
        }
        _ => (rec_va, 0, 0, false),
    };

    let cb = MatchLightsCB::new(
        gather.epoch,
        gather.frame_index,
        rec_count,
        rec_bias,
        pal_count,
        pal_bias,
        use_pal,
    )
    .to_bytes();
    let cb_va = upload_cb(work, &cb);

    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&cache.resource);
    list.keep(&work.match_root);
    list.keep(&work.snapshot_pso);
    list.keep(&work.match_pso);
    list.keep(&work.cb_ring);

    // SAFETY: `u247` is in `UNORDERED_ACCESS`, sized `>= HS_END`; all referenced
    // buffers/PSOs/roots are kept alive on `list`; UAV barriers separate G -> Snapshot -> Match -> next user.
    unsafe {
        let cmd = &list.list;
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        cmd.SetComputeRootSignature(&work.match_root);
        cmd.SetComputeRootConstantBufferView(0, cb_va);
        cmd.SetComputeRootShaderResourceView(1, rec_va);
        cmd.SetComputeRootShaderResourceView(2, pal_va);
        cmd.SetComputeRootUnorderedAccessView(3, cache.gpu);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: HS2 SnapshotLights");
        }
        cmd.SetPipelineState(&work.snapshot_pso);
        cmd.Dispatch(MATCH_GROUPS, 1, 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: HS2 MatchLights");
        }
        cmd.SetPipelineState(&work.match_pso);
        cmd.Dispatch(MATCH_GROUPS, 1, 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: After HS2 Match");
        }
    }
    true
}

/// Dispatches `PtTemporalShiftCS` immediately before `H` (`34fb51b8`) once per
/// epoch, with explicit `UAVBarrier(u247)` before and after and periodic 512 B
/// stats readback every 60 epochs.
///
/// Returns `true` if compute root signature, PSO, and descriptor heap state on
/// `list` were modified (caller MUST call `self.after_foreign(list)` and
/// `self.host_compute_lost()`).
pub(crate) fn record_temporal_shift(list: &HostList, inputs: &TemporalShiftInputs) -> bool {
    if !armed() {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    let Some(cache) = cache_ready() else {
        return false;
    };
    let Some(work) = passes() else {
        return false;
    };
    // SAFETY: `cache.resource` is owned by `Ready` for the process lifetime.
    let desc = unsafe { cache.resource.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < HS_END {
        return false;
    }
    let Some(albedo_view) = ALBEDO_VIEW
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    else {
        return false;
    };

    // Resolve and validate all 8 texture SRV descriptors BEFORE claiming the epoch or touching GPU state.
    let mut resolved_srvs = Vec::with_capacity(SHIFT_SRVS_PER_SLOT as usize);
    for view in inputs.views.iter().chain(std::iter::once(&albedo_view)) {
        let Some(entry) = crate::descriptor::host::resolve_texture_srv_desc(view) else {
            return false;
        };
        resolved_srvs.push(entry);
    }
    let full_dim = resolved_srvs[0].2;
    if full_dim[0] < 2 || full_dim[1] < 2 {
        return false;
    }

    let Some((epoch, frame_index, near_title, expected_near_gpu, shifted_count)) = EPOCHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .claim_temporal_shift()
    else {
        return false;
    };

    // Retain the live near-TLAS on `list` (never reuse a bare VA across command lists).
    let Some((near_tlas, _)) = crate::rt::pt_scene(list, near_title) else {
        return false;
    };
    if expected_near_gpu != 0 && near_tlas != expected_near_gpu && !crate::rt::pt_nonempty(near_tlas) {
        return false;
    }

    let apply_target = if apply_enabled() {
        inputs
            .pre_h_diff
            .and_then(|res_id| resolve_apply_target(list, res_id, full_dim))
    } else {
        None
    };

    let cb = TemporalShiftCB::new(
        epoch,
        frame_index,
        full_dim,
        inputs.enable_reproj,
        inputs.mode,
        inputs.mv_scale,
        inputs.prev_vp,
        apply_target.is_some(),
    );
    let tile_dim = cb.tile_dim;
    let cb_va = upload_cb(work, &cb.to_bytes());

    let slot = (work.srv_cursor.fetch_add(1, Ordering::Relaxed) as usize) % SHIFT_SRV_SLOTS;
    let byte_offset = slot * (SHIFT_DESCS_PER_SLOT as usize) * work.srv_step;
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    // SAFETY: `srv_heap` holds `SHIFT_SRV_SLOTS * 9` shader-visible descriptors;
    // each descriptor write targets a disjoint slot in `slot`. When `apply_target`
    // is `None`, a valid null `R32_UINT` Texture2D UAV is written and never accessed.
    let (srv_table_gpu, uav_table_gpu) = unsafe {
        let cpu_start = work.srv_heap.GetCPUDescriptorHandleForHeapStart().ptr + byte_offset;
        let gpu_start =
            work.srv_heap.GetGPUDescriptorHandleForHeapStart().ptr + byte_offset as u64;
        for (i, (tex, srv_desc, _)) in resolved_srvs.iter().enumerate() {
            let dst = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu_start + i * work.srv_step,
            };
            host.device.CreateShaderResourceView(
                tex,
                srv_desc.as_ref().map(std::ptr::from_ref),
                dst,
            );
            list.keep(tex);
        }
        let uav_idx = SHIFT_SRVS_PER_SLOT as usize;
        let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu_start + uav_idx * work.srv_step,
        };
        let uav_res = apply_target.as_ref().map(|(tex, _)| tex);
        host.device
            .CreateUnorderedAccessView(uav_res, None, Some(&uav_desc), uav_cpu);
        if let Some(tex) = uav_res {
            list.keep(tex);
        }
        (
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_start },
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu_start + (uav_idx * work.srv_step) as u64,
            },
        )
    };

    let reservoirs_va = cache.gpu + HS_BASE_U247 + HS_OFF_RESERVOIRS;

    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&cache.resource);
    list.keep(&work.shift_root);
    list.keep(&work.shift_pso);
    list.keep(&work.srv_heap);
    list.keep(&work.cb_ring);

    let apply_barriers = apply_target.as_ref().map(|(tex, layout)| {
        crate::barriers::around(
            tex,
            [0, 0, 0, 0, 0, 0],
            *layout,
            crate::barriers::ACCESS_UNORDERED_ACCESS,
        )
    });

    // SAFETY: `u247` is in `UNORDERED_ACCESS`, sized `>= HS_END`; `reservoirs_va` is
    // 256-byte aligned within `u247`; `near_tlas`, all 8 SRV textures, and optional
    // `pre_h_diff` are kept on `list`. `pre_h_diff` is bracketed via enhanced barriers
    // from its current layout to `UNORDERED_ACCESS` and back (never legacy `ResourceBarrier`).
    unsafe {
        let cmd = &list.list;
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        if let Some([to_uav, _]) = apply_barriers {
            crate::barriers::record_textures(cmd, &[to_uav]);
        }
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: HS2 TemporalShift");
        }
        cmd.SetDescriptorHeaps(&[Some(work.srv_heap.clone())]);
        cmd.SetComputeRootSignature(&work.shift_root);
        cmd.SetComputeRootConstantBufferView(0, cb_va);
        cmd.SetComputeRootUnorderedAccessView(1, cache.gpu);
        cmd.SetComputeRootUnorderedAccessView(2, reservoirs_va);
        cmd.SetComputeRootShaderResourceView(3, near_tlas);
        cmd.SetComputeRootDescriptorTable(4, srv_table_gpu);
        cmd.SetComputeRootDescriptorTable(5, uav_table_gpu);
        cmd.SetPipelineState(&work.shift_pso);
        cmd.Dispatch(tile_dim[0].div_ceil(8), tile_dim[1].div_ceil(4), 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        if let Some([_, back_layout]) = apply_barriers {
            crate::barriers::record_textures(cmd, &[back_layout]);
        }
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: After HS2 TemporalShift");
        }
    }

    if should_readback(shifted_count) {
        record_stats_readback(list, cache, work);
    }
    true
}

struct StatsTicket(&'static AtomicU64);

impl StatsTicket {
    fn reserve(pending: &'static AtomicU64) -> Option<Self> {
        pending
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < STATS_PENDING_CAP).then(|| n + 1)
            })
            .ok()?;
        Some(Self(pending))
    }
}

impl Drop for StatsTicket {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn format_hs2_stats_lines(words: &[u32; 128]) -> (String, String) {
    let s = &words[0..64];
    let m = &words[64..128];

    let s_magic = s[0];
    let s_epoch = s[1];
    let s_frame = s[2];
    let s_flags = s[3];
    let g_opq = s[4];
    let g_sss = s[5];
    let g_surf = s[6];
    let g_light = s[7];
    let g_sky = s[8];
    let g_clr = s[9];
    let total_tiles = s[10];
    let valid_cur = s[11];
    let g1_cont = s[12];
    let g2_mv = s[13];
    let g3_dis = s[14];
    let g4_age = s[15];
    let g5_inv = s[16];
    let g6_vis = s[17];
    let g7_bias = s[18];
    let g8_rep = s[19];
    let found = s[20];
    let sel_prev = s[21];
    let id_chk = s[22];
    let id_dis = s[27];
    let nan_rej = s[28];
    let luma_n = s[29];
    let init_luma_u64 = (u64::from(s[31]) << 32) | u64::from(s[30]);
    let temp_luma_u64 = (u64::from(s[33]) << 32) | u64::from(s[32]);
    let sum_m_fp_u64 = (u64::from(s[51]) << 32) | u64::from(s[50]);
    let rc2 = s[39];
    let rc3 = s[40];
    let sky = s[41];
    let loc_tr = s[42];
    let loc_un = s[43];
    let cam_mm = s[44];
    let frames = s[45];
    let g5_symj = s[46];
    let g3_plane = s[47];
    let ff_guard = s[48];
    let abi_rej = s[49];
    let init_clip = s[52];
    let temp_clip = s[53];
    let apply_wr = s[54];
    let apply_neg = s[55];

    let (mean_m, mean_init, mean_temp) = if luma_n > 0 {
        let n = f64::from(luma_n);
        (
            (sum_m_fp_u64 as f64 / 16.0) / n,
            (init_luma_u64 as f64 / 1024.0) / n,
            (temp_luma_u64 as f64 / 1024.0) / n,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut stats_line = format!(
        "PT_HS2 stats epoch={s_epoch} frame={s_frame} magic=0x{s_magic:08x} flags=0x{s_flags:08x} frames={frames} g=[opq={g_opq},sss={g_sss},surf={g_surf},light={g_light},sky={g_sky},clr={g_clr}] tiles={total_tiles} valid={valid_cur} found={found} sel_prev={sel_prev} gates=[c={g1_cont},mv={g2_mv},dis={g3_dis},plane={g3_plane},age={g4_age},inv={g5_inv},symj={g5_symj},vis={g6_vis},bias={g7_bias},rep={g8_rep}] nan={nan_rej} rc=[rc2={rc2},rc3={rc3},sky={sky}] local=[tr={loc_tr},un={loc_un}] mean_m={mean_m:.2} luma=[init={mean_init:.4},temp={mean_temp:.4}] cam_mm={cam_mm}"
    );
    if init_clip > 0 || temp_clip > 0 {
        use std::fmt::Write as _;
        let _ = write!(stats_line, " clip=[init={init_clip},temp={temp_clip}]");
    }
    if apply_wr > 0 || apply_neg > 0 {
        use std::fmt::Write as _;
        let _ = write!(stats_line, " apply=[wr={apply_wr},neg={apply_neg}]");
    }
    if id_chk > 0 || ff_guard > 0 || abi_rej > 0 {
        use std::fmt::Write as _;
        let _ = write!(
            stats_line,
            " id=[chk={id_chk},dis={id_dis}] ff={ff_guard} abi={abi_rej}"
        );
    }

    let m_magic = m[0];
    let m_epoch = m[1];
    let m_frame = m[2];
    let prev_act = m[3];
    let cur_act = m[4];
    let matched = m[5];
    let ambig = m[6];
    let unmat = m[7];
    let coll = m[8];
    let cum_prev = m[9];
    let cum_cur = m[10];
    let cum_match = m[11];
    let cum_ambig = m[12];
    let cum_unmat = m[13];
    let cum_coll = m[14];
    let m_frames = m[15];
    let snap_valid = m[16];
    let cont_ok = m[17];
    let char_skip = m[18];

    let match_line = format!(
        "PT_HS2 match epoch={m_epoch} frame={m_frame} magic=0x{m_magic:08x} frames={m_frames} cont={cont_ok} snap={snap_valid} char_skip={char_skip} cur=[prev={prev_act},cur={cur_act},matched={matched},ambig={ambig},unmat={unmat},coll={coll}] cum=[prev={cum_prev},cur={cum_cur},matched={cum_match},ambig={cum_ambig},unmat={cum_unmat},coll={cum_coll}]"
    );

    (stats_line, match_line)
}

struct Hs2StatsSample {
    readback: ID3D12Resource,
    submitted: AtomicU64,
    _ticket: StatsTicket,
}

impl Hs2StatsSample {
    fn on_submit(&self) {
        self.submitted.fetch_add(1, Ordering::Release);
    }
}

impl Drop for Hs2StatsSample {
    fn drop(&mut self) {
        if self.submitted.load(Ordering::Acquire) == 0 {
            return;
        }
        let range = D3D12_RANGE {
            Begin: 0,
            End: HS_STATS_READBACK_BYTES as usize,
        };
        let mut ptr = std::ptr::null_mut();
        let mut words = [0u32; 128];
        // SAFETY: `HostList::clear` drops deferred closures only after the
        // submission fence completes. Read-only copy of 512 bytes, then unmap.
        unsafe {
            if self.readback.Map(0, Some(&range), Some(&mut ptr)).is_err() {
                tracing::warn!("PT_HS2 stats readback map failed");
                return;
            }
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u8>(),
                    words.as_mut_ptr().cast::<u8>(),
                    HS_STATS_READBACK_BYTES as usize,
                );
            }
            self.readback
                .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        if ptr.is_null() {
            tracing::warn!("PT_HS2 stats readback mapping unavailable");
            return;
        }
        if words[0] != 0 && words[0] != HS_MAGIC_SHIFT {
            tracing::warn!(
                got = format_args!("{:#010x}", words[0]),
                expected = format_args!("{HS_MAGIC_SHIFT:#010x}"),
                "PT_HS2 shift stats magic mismatch"
            );
        }
        if words[64] != 0 && words[64] != HS_MAGIC_MATCH {
            tracing::warn!(
                got = format_args!("{:#010x}", words[64]),
                expected = format_args!("{HS_MAGIC_MATCH:#010x}"),
                "PT_HS2 match stats magic mismatch"
            );
        }
        let (stats_line, match_line) = format_hs2_stats_lines(&words);
        tracing::info!("{stats_line}");
        tracing::info!("{match_line}");
    }
}

fn record_stats_readback(list: &HostList, cache: &'static PtMaterial, work: &'static Hs2Passes) {
    let Some(ticket) = StatsTicket::reserve(&work.pending_readbacks) else {
        return;
    };
    let Some(readback) = host()
        .and_then(|h| h.read_back_buffer(crate::hostmem::Pool::RayTracing, HS_STATS_READBACK_BYTES))
    else {
        return;
    };
    list.note_gpu_work();
    // SAFETY: `readback` starts in `COPY_DEST`; `cache.resource` transitions
    // `UAV -> COPY_SOURCE -> UAV` around the 512-byte header copy at `HS_BASE_U247`.
    unsafe {
        list.list.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.list.CopyBufferRegion(
            &readback,
            0,
            &cache.resource,
            HS_BASE_U247 + HS_OFF_STATS,
            HS_STATS_READBACK_BYTES,
        );
        list.list.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    let sample = Hs2StatsSample {
        readback,
        submitted: AtomicU64::new(0),
        _ticket: ticket,
    };
    list.defer_host(move || sample.on_submit());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_hs2_dxils_verify_integrity() {
        let snap = snapshot_lights_code().expect("pt_snapshot_lights_v2.dxil must match pinned hashes");
        let mat = match_lights_code().expect("pt_match_lights_v2.dxil must match pinned hashes");
        let shift = temporal_shift_code().expect("pt_hybrid_shift_v2.dxil must match pinned hashes");

        assert_eq!(snap.len(), SNAPSHOT_DXIL_BYTES);
        assert_eq!(mat.len(), MATCH_DXIL_BYTES);
        assert_eq!(shift.len(), SHIFT_DXIL_BYTES);
        assert!(snap.starts_with(b"DXBC"));
        assert!(mat.starts_with(b"DXBC"));
        assert!(shift.starts_with(b"DXBC"));

        assert_eq!(
            crate::pt_config::hex32(&crate::pt_config::sha256(snap)),
            SNAPSHOT_DXIL_SHA256
        );
        assert_eq!(
            crate::pt_config::hex32(&crate::pt_config::sha256(mat)),
            MATCH_DXIL_SHA256
        );
        assert_eq!(
            crate::pt_config::hex32(&crate::pt_config::sha256(shift)),
            SHIFT_DXIL_SHA256
        );
    }

    #[test]
    fn hs2_layout_and_cbv_layouts_match_spec() {
        assert_eq!(HS_BASE_U247, 0x1704_9800);
        assert_eq!(HS_TOTAL_BYTES, 0x0440_4E00);
        assert_eq!(HS_END, 0x1B44_E600);
        assert_eq!(HS_BASE_U247 + HS_OFF_RESERVOIRS, 0x1748_E600);
        assert_eq!(HS_ARM_BIT, 0x0800);

        let zero_sum: u64 = hs_tail_zero_ranges().map(|(_, len)| len).sum();
        assert_eq!(zero_sum, HS_TOTAL_BYTES);
        let first = hs_tail_zero_ranges().next().unwrap();
        assert_eq!(first.0, HS_BASE_U247);
        let last = hs_tail_zero_ranges().last().unwrap();
        assert_eq!(last.0 + last.1, HS_END);

        let mcb = MatchLightsCB::new(42, 3075, 300, 16, 128, 32, true);
        let mb = mcb.to_bytes();
        let mu32 = |off: usize| u32::from_le_bytes(mb[off..off + 4].try_into().unwrap());
        let mf32 = |off: usize| f32::from_bits(mu32(off));
        assert_eq!(mu32(0x00), 0x1704_9800);
        assert_eq!(mu32(0x04), 42);
        assert_eq!(mu32(0x08), 3075);
        assert_eq!(mu32(0x0C), HS_MATCH_FLAG_USE_PALETTE);
        assert_eq!(mu32(0x10), 248); // clamped to HS_PL_MAX_LIGHTS
        assert_eq!(mu32(0x14), 16);
        assert_eq!(mu32(0x18), 128);
        assert_eq!(mu32(0x1C), 32);
        assert_eq!(mf32(0x2C), DEFAULT_POS_TOLERANCE);
        assert_eq!(mf32(0x30), DEFAULT_RADIUS_TOLERANCE);
        assert_eq!(mf32(0x34), DEFAULT_AXIS_DOT_MIN);
        assert_eq!(mf32(0x38), DEFAULT_HALF_LEN_TOLERANCE);
        assert_eq!(mu32(0x3C), 0);

        let prev_vp = [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ];
        let tcb = TemporalShiftCB::new(42, 3075, [1920, 1088], 1, 0, [0.5, -0.5], prev_vp, false);
        let tb = tcb.to_bytes();
        let tu32 = |off: usize| u32::from_le_bytes(tb[off..off + 4].try_into().unwrap());
        let tf32 = |off: usize| f32::from_bits(tu32(off));
        assert_eq!(tu32(0x00), 0x1704_9800);
        assert_eq!(tu32(0x04), 42);
        assert_eq!(tu32(0x08), 3075);
        assert_eq!(tu32(0x0C), HS_DEFAULT_SHIFT_FLAGS);
        let tcb_apply = TemporalShiftCB::new(42, 3075, [1920, 1088], 1, 0, [0.5, -0.5], prev_vp, true);
        assert_eq!(tcb_apply.flags, HS_DEFAULT_SHIFT_FLAGS | HS_FLAG_APPLY_DIFFUSE);
        assert_eq!([tu32(0x10), tu32(0x14)], [1920, 1088]);
        assert_eq!([tu32(0x18), tu32(0x1C)], [960, 544]);
        assert_eq!(tu32(0x20), DEFAULT_MAX_HISTORY_LENGTH);
        assert_eq!(tu32(0x24), DEFAULT_MAX_RESERVOIR_AGE);
        assert_eq!(tu32(0x28), 1);
        assert_eq!(tu32(0x2C), 0);
        assert_eq!(tf32(0x30), DEFAULT_NORMAL_THRESHOLD);
        assert_eq!(tf32(0x34), DEFAULT_DEPTH_THRESHOLD);
        assert_eq!(tf32(0x38), DEFAULT_MAX_JACOBIAN);
        assert_eq!(tf32(0x3C), DEFAULT_RAY_TMAX);
        assert_eq!([tf32(0x40), tf32(0x44)], [0.5, -0.5]);
        assert!((tf32(0x48) - 1.0 / 1920.0).abs() < 1e-9);
        assert!((tf32(0x4C) - 1.0 / 1088.0).abs() < 1e-9);
        assert_eq!(tf32(0x50), 1.0);
        assert_eq!(tf32(0x60), 5.0);
        assert_eq!(tf32(0x70), 9.0);
        assert_eq!(tf32(0x80), 13.0);
        assert_eq!(tf32(0x8C), 16.0);
        assert_eq!([tf32(0x90), tf32(0x94), tf32(0x98)], [0.0; 3]);
    }

    #[test]
    fn hs2_root_signatures_serialize_with_versioned_api() {
        for (name, res) in [
            ("match_lights", serialize_match_root_signature()),
            ("temporal_shift", serialize_shift_root_signature()),
        ] {
            let blob =
                res.unwrap_or_else(|e| panic!("HS2 {name} root sig serialization failed: {e}"));
            // SAFETY: `blob` is a live `ID3DBlob` returned by D3D12.
            let size = unsafe { blob.GetBufferSize() };
            let ptr = unsafe { blob.GetBufferPointer() };
            assert!(!ptr.is_null());
            assert!(size >= 32);
            // SAFETY: serialized root signature starts with DXBC magic.
            let magic = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 4) };
            assert_eq!(magic, b"DXBC");
        }
    }

    #[test]
    fn hs2_epoch_state_runs_snapshot_and_shift_once_per_epoch() {
        let mut s = Hs2EpochState::default();
        assert!(!s.claim_snapshot_match(0, 1, None, 0));
        assert_eq!(s.claim_temporal_shift(), None);

        // Opaque G claims epoch 7; SSS G for the same epoch 7 must not re-run snapshot/match.
        assert!(s.claim_snapshot_match(7, 100, Some(0x1000), 0x2000));
        assert!(!s.claim_snapshot_match(7, 100, Some(0x1000), 0x2000));
        assert_eq!(
            s.claim_temporal_shift(),
            Some((7, 100, Some(0x1000), 0x2000, 1))
        );
        // Duplicate H must not re-run temporal shift for epoch 7.
        assert_eq!(s.claim_temporal_shift(), None);

        // Next epoch 8 increments shifted_count to 2.
        assert!(s.claim_snapshot_match(8, 101, Some(0x1000), 0x3000));
        assert_eq!(
            s.claim_temporal_shift(),
            Some((8, 101, Some(0x1000), 0x3000, 2))
        );
    }

    #[test]
    fn hs2_camera_cut_and_stats_formatting_match_spec() {
        let mut prev = None;
        assert_eq!(check_camera_cut(&mut prev, [1.0, 2.0, 3.0]), None);
        assert_eq!(check_camera_cut(&mut prev, [10.0, 2.0, 3.0]), None);
        assert_eq!(check_camera_cut(&mut prev, [f32::NAN, 0.0, 0.0]), None);
        let d = check_camera_cut(&mut prev, [35.0, 2.0, 3.0]).expect("25m cut must trigger");
        assert!((d - 25.0).abs() < 1e-5);

        assert!(should_readback(1));
        assert!(!should_readback(2));
        assert!(!should_readback(59));
        assert!(should_readback(60));
        assert!(should_readback(120));

        let mut w = [0u32; 128];
        w[0] = HS_MAGIC_SHIFT;
        w[1] = 60;
        w[2] = 3075;
        w[3] = HS_DEFAULT_SHIFT_FLAGS;
        w[4] = 400_000;
        w[5] = 20_000;
        w[6] = 300_000;
        w[7] = 50_000;
        w[8] = 70_000;
        w[9] = 1000;
        w[10] = 522_240;
        w[11] = 420_000;
        w[20] = 380_000;
        w[21] = 190_000;
        w[29] = 4;
        w[30] = 4 * 1024; // mean_init = 1.0
        w[32] = 4 * 1024; // mean_temp = 1.0
        w[50] = 4 * 16 * 8; // mean_m = 8.0 (u64 lo at word 50)
        w[51] = 0; // u64 hi at word 51
        w[39] = 200_000;
        w[40] = 100_000;
        w[41] = 80_000;
        w[42] = 95_000;
        w[43] = 5_000;
        w[44] = 12;
        w[45] = 60;
        w[46] = 11;
        w[47] = 22;

        w[64] = HS_MAGIC_MATCH;
        w[65] = 60;
        w[66] = 3075;
        w[67] = 40;
        w[68] = 41;
        w[69] = 39;
        w[70] = 0;
        w[71] = 1;
        w[72] = 0;
        w[73] = 2400;
        w[74] = 2460;
        w[75] = 2340;
        w[76] = 0;
        w[77] = 60;
        w[78] = 0;
        w[79] = 60;
        w[80] = 41;
        w[81] = 1;
        w[82] = 3;

        let (l1, l2) = format_hs2_stats_lines(&w);
        assert!(l1.starts_with("PT_HS2 stats epoch=60 frame=3075 magic=0x32534850 flags=0x0000000e frames=60 "), "{l1}");
        assert!(l1.contains("mean_m=8.00 luma=[init=1.0000,temp=1.0000] cam_mm=12"), "{l1}");
        assert!(l1.contains("plane=22"), "{l1}");
        assert!(l1.contains("symj=11"), "{l1}");
        assert!(!l1.contains("clip=["), "{l1}");
        assert!(!l1.contains("apply=["), "{l1}");
        assert_eq!(
            l2,
            "PT_HS2 match epoch=60 frame=3075 magic=0x324d4c50 frames=60 cont=1 snap=41 char_skip=3 cur=[prev=40,cur=41,matched=39,ambig=0,unmat=1,coll=0] cum=[prev=2400,cur=2460,matched=2340,ambig=0,unmat=60,coll=0]"
        );

        // Verify u64 sum_m_fp beyond u32::MAX (e.g. 200 frames * 522,240 tiles * M=20 * 16).
        let n_tiles: u32 = 200 * 522_240;
        let sum_m: u64 = u64::from(n_tiles) * 20 * 16;
        assert!(sum_m > u64::from(u32::MAX));
        w[29] = n_tiles;
        w[50] = sum_m as u32;
        w[51] = (sum_m >> 32) as u32;
        w[52] = 17;
        w[53] = 3;
        w[54] = 123_456;
        w[55] = 9;
        let (l1_big, _) = format_hs2_stats_lines(&w);
        assert!(l1_big.contains("mean_m=20.00"), "{l1_big}");
        assert!(l1_big.contains("clip=[init=17,temp=3]"), "{l1_big}");
        assert!(l1_big.contains("apply=[wr=123456,neg=9]"), "{l1_big}");
    }

    #[test]
    fn pre_h_diff_uav_validation_checks_format_flags_and_size() {
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1088,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(validate_pre_h_diff_uav(&desc, &[67], [1920, 1088]));
        assert!(!validate_pre_h_diff_uav(&desc, &[], [1920, 1088])); // not RGB9E5-viewable
        assert!(!validate_pre_h_diff_uav(&desc, &[67], [1280, 720])); // size mismatch
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        assert!(!validate_pre_h_diff_uav(&desc, &[67], [1920, 1088])); // missing UAV flag
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        desc.Format = DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
        assert!(!validate_pre_h_diff_uav(&desc, &[], [1920, 1088])); // no R32_UINT UAV cast
        assert!(validate_pre_h_diff_uav(&desc, &[42], [1920, 1088])); // explicit R32_UINT cast
    }
}
