//! Opt-in, fail-closed host integration for Unified Primary Direct Lighting PT
//! (direct solar-disk sun + clean-room GPL-3.0-or-later ReSTIR DI local lights).
//!
//! Strictly gated by `LARP_PT_DIRECT_DI=1` (default off). When disabled, zero GPU
//! allocations, zero PSO changes, and zero per-frame work occur. Uses zero bytes
//! of `u247` (`PtMaterial`).
//!
//! Separate unpinned dev shader override folder: `LARP_PT_TLPS_OVERRIDE_DIR` loads
//! `<hash>.pixel.dxil` for the 4 core `TL_PS` hashes using the original shader's
//! translated binding layout (no sidecars required).

#[allow(dead_code, unused_imports, clippy::all)]
#[path = "pt_direct_di_abi.rs"]
pub(crate) mod abi;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{HostList, host, resource_uav_barrier, transition};

pub(crate) use abi::{
    CB_BYTES, CB_CBV_BYTES, DEFAULT_SOLAR_RADIUS, DIRECT_FLAG_BOILING_FILTER,
    DIRECT_FLAG_CHAR_ONLY_LIGHTS, DIRECT_FLAG_DEFAULT, DIRECT_FLAG_ENABLE_LOCAL,
    DIRECT_FLAG_ENABLE_SUN, DIRECT_FLAG_F0_TEXTURE, DIRECT_FLAG_HISTORY_VALID,
    DIRECT_FLAG_PROJECTOR, DIRECT_FLAG_REGION_TABLE, DIRECT_FLAG_SPATIAL, DIRECT_FLAG_TELEMETRY,
    DIRECT_FLAG_TEMPORAL, DISPATCH_INIT, DISPATCH_SPATIAL_SHADE, DISPATCH_TEMPORAL, FrameSequencer,
    HEIGHT, NEIGHBOR_OFFSET_COUNT, NEIGHBOR_OFFSET_STRIDE, OUTPUT_BYTES, PIXELS, PL_RECORDS,
    PL_STRIDE, PtDirectDiCb, RESERVOIR_ARRAY_PITCH, RESERVOIR_ARRAYS, RESERVOIR_BYTES,
    RESERVOIR_STRIDE, SURFACE_ARRAYS, SURFACE_BYTES, SURFACE_STRIDE, TELEMETRY_BYTES,
    TL_PS_SRV_PT_DIRECT_DIFFUSE, TM_CHAR_ONLY_SKIPPED, TM_FRAME, TM_LOCAL_CANDIDATES,
    TM_LOCAL_INIT_OCCLUDED, TM_LOCAL_INIT_VALID, TM_LOCAL_SHADE_LIT, TM_LOCAL_SHADE_RAYS,
    TM_NAN_REJECTED, TM_SLOTS, TM_SPATIAL_VALID, TM_SUN_FAR_HITS, TM_SUN_LIT, TM_SUN_NEAR_HITS,
    TM_SUN_PIXELS, TM_SUN_RAYS_FAR, TM_SUN_RAYS_NEAR, TM_TEMPORAL_REUSED, TM_VALID_PIXELS,
    Telemetry, WIDTH, neighbor_offsets_snorm_bytes,
};

/// The 4 core `TL_PS` pixel shader hashes supported by `pt_direct_di`.
pub(crate) const TARGET_HASHES: [&str; 4] = [
    "1cd9bc634417a981", // TL_PS_PBR_MATERIAL_STANDARD
    "48e74d16cbfa45e3", // TL_PS_NoDir_PBR_MATERIAL_STANDARD
    "01999631eaafe981", // TL_PS_PBR_MATERIAL_SKIN
    "e3bcc5316b65b7b0", // TL_PS_NoDir_PBR_MATERIAL_SKIN
];

/// Base SRV register in `space1` (`t244` = diffuse, `t245` = specular).
pub(crate) const TL_PS_BASE_SRV: u32 = TL_PS_SRV_PT_DIRECT_DIFFUSE;
pub(crate) const TL_PS_SRV_COUNT: u32 = 2;

const CB_SLOTS: usize = 64;
const CB_RING_BYTES: u64 = (CB_SLOTS * CB_CBV_BYTES) as u64;
const PROJ_SLOT_BYTES: usize = 2048; // 248 x uint2 = 1984 B, padded to 256-byte alignment
const PROJ_RING_BYTES: u64 = (CB_SLOTS * PROJ_SLOT_BYTES) as u64;
const PROJ_REMAP_BYTES: usize = (PL_RECORDS as usize) * 8;
const DESC_SLOTS: usize = 64;
const DESCS_PER_SLOT: usize = (abi::SRV_COUNT + abi::UAV_COUNT) as usize; // 13 SRV + 5 UAV = 18
const DESC_HEAP_TOTAL: u32 = (DESC_SLOTS * DESCS_PER_SLOT) as u32;
const CAMERA_CUT_METERS: f32 = 20.0;
const STATS_INTERVAL: u64 = 60;
const STATS_PENDING_CAP: u64 = 4;
const PROJ_RB_PENDING_CAP: u64 = 2;
const ENV_SCALE_RB_PENDING_CAP: u64 = 2;
const ENV_SCALE_RB_BYTES: usize = 4;
const ENV_SCALE_RB_ALLOC_BYTES: u64 = 16;
/// Native `559d9f0184e15fe3` (`CS_TraceShadowRays_Checkerboard`) / `2dc364df` `PlVisible` near mask.
const LOCAL_NEAR_MASK: u32 = 0xC0;

// Embedded SM 6.6 DXIL + serialized root signature integrity pins (`host_direct_di_spec.json`).
const INIT_DXIL_BYTES: usize = 17_672;
const INIT_DXIL_SHA256: &str =
    "d1f666c59f26d517a66b59df98e90fad8b24e3548b917ba30584527ae48f11fe";
const INIT_DXIL_BLAKE3: &str =
    "399f62ff459415d222635f2789048990f96e716da7831c68fff4061a46d972bc";

const TEMPORAL_DXIL_BYTES: usize = 25_064;
const TEMPORAL_DXIL_SHA256: &str =
    "d302a4db3ec79053b5917437b7c5f6d5d0d0953ac1bf840692360340002cbd06";
const TEMPORAL_DXIL_BLAKE3: &str =
    "fed11a9ef6a0c09b39e5267a24f0ea79c9516b0889dbfa0f8d1b49c57318db3d";

const SPATIAL_DXIL_BYTES: usize = 53_204;
const SPATIAL_DXIL_SHA256: &str =
    "e9d52d70f1e4ed167a82349b4754155bbf7e08ba795da44dcc1a3bd9c48eca29";
const SPATIAL_DXIL_BLAKE3: &str =
    "31b8b5eb31c6b214cf264da71bce63a2e3a4531cfc7a06da89986f3f148c20ee";

const ROOTSIG_BYTES: usize = 284;
const ROOTSIG_SHA256: &str =
    "30f5f5f32716fbbd4bd06d5e60e8d6e6d102f7a7af79a3c108b466f79ee63b27";
const ROOTSIG_BLAKE3: &str =
    "6b9edcd6c96ee5c26f450ae00a7a030918250fe1e5b3dbc6cfbdb0f50a0f0e72";

const _: () = assert!(DESCS_PER_SLOT == 18);
const _: () = assert!(CB_CBV_BYTES == 512);
const _: () = assert!(CB_BYTES == 448);
const _: () = assert!(PROJ_REMAP_BYTES <= PROJ_SLOT_BYTES && PROJ_SLOT_BYTES.is_multiple_of(256));

pub(crate) fn init_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_direct_di_init.dxil")
}

pub(crate) fn temporal_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_direct_di_temporal.dxil")
}

pub(crate) fn spatial_shade_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_direct_di_spatial_shade.dxil")
}

pub(crate) fn rootsig_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_direct_di_rootsig.bin")
}

fn verify_embedded_blob(
    name: &str,
    data: &'static [u8],
    expected_len: usize,
    expected_sha256: &str,
    expected_blake3: &str,
) -> Option<&'static [u8]> {
    if data.len() != expected_len || !data.starts_with(b"DXBC") {
        tracing::error!(
            name,
            got = data.len(),
            expected = expected_len,
            "PT_DIRECT_DI embedded blob size/header mismatch (fail-closed)"
        );
        return None;
    }
    let got_sha = crate::pt_config::hex32(&crate::pt_config::sha256(data));
    if got_sha != expected_sha256 {
        tracing::error!(
            name,
            got = %got_sha,
            expected = expected_sha256,
            "PT_DIRECT_DI embedded blob SHA-256 mismatch (fail-closed)"
        );
        return None;
    }
    let got_b3 = blake3::hash(data);
    let exp_b3 = blake3::Hash::from_hex(expected_blake3).ok()?;
    if got_b3 != exp_b3 {
        tracing::error!(
            name,
            got = %got_b3.to_hex(),
            expected = expected_blake3,
            "PT_DIRECT_DI embedded blob BLAKE3 mismatch (fail-closed)"
        );
        return None;
    }
    Some(data)
}

#[inline]
pub(crate) fn is_target_hash(hash: &str) -> bool {
    TARGET_HASHES.contains(&hash)
}

#[inline]
pub(crate) fn is_nodir_hash(hash: &str) -> bool {
    matches!(hash, "48e74d16cbfa45e3" | "e3bcc5316b65b7b0")
}

/// Fast-path gate: `false` with zero allocation when `LARP_PT_DIRECT_DI` is unset/0.
#[inline]
pub(crate) fn enabled() -> bool {
    crate::pt_config::get().direct_di.enabled()
}

/// Returns the optional unpinned dev `TL_PS` override folder (`LARP_PT_TLPS_OVERRIDE_DIR`).
#[inline]
pub(crate) fn override_dir() -> Option<&'static Path> {
    crate::pt_config::get()
        .direct_di
        .pt_tlps_override_dir
        .as_deref()
}

/// Builds the base `PtDirectDiCB.flags` from `PtConfig::direct_di` (excluding dynamic
/// `HISTORY_VALID`, `TELEMETRY`, and `F0_TEXTURE` bits).
pub(crate) fn configured_flags() -> u32 {
    let d = &crate::pt_config::get().direct_di;
    let mut flags = DIRECT_FLAG_DEFAULT;
    if !d.sun_enabled() {
        flags &= !DIRECT_FLAG_ENABLE_SUN;
    }
    if !d.local_enabled() {
        flags &= !DIRECT_FLAG_ENABLE_LOCAL;
    }
    if !d.char_only_lights() {
        flags &= !DIRECT_FLAG_CHAR_ONLY_LIGHTS;
    }
    if !d.temporal_enabled() {
        flags &= !DIRECT_FLAG_TEMPORAL;
    }
    if !d.spatial_enabled() {
        flags &= !DIRECT_FLAG_SPATIAL;
    }
    if !d.boiling_enabled() {
        flags &= !DIRECT_FLAG_BOILING_FILTER;
    }
    flags
}

/// Loads an unpinned dev `<hash>.pixel.dxil` from `LARP_PT_TLPS_OVERRIDE_DIR` for one of
/// the 4 target `TL_PS` hashes, reusing the original shader's translated binding layout.
/// No sidecars are read or required. Logs once per loaded override hash.
pub(crate) fn overlay(hash: &str) -> Option<Arc<[u8]>> {
    let dir = override_dir()?;
    if !is_target_hash(hash) {
        return None;
    }
    overlay_from_dir(dir, hash)
}

fn overlay_from_dir(dir: &Path, hash: &str) -> Option<Arc<[u8]>> {
    let path: PathBuf = dir.join(format!("{hash}.pixel.dxil"));
    if !path.is_file() {
        return None;
    }
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(error) => {
            tracing::warn!(hash, path = %path.display(), %error, "PT_DIRECT_DI: failed to read TL_PS override");
            return None;
        }
    };
    if bytes.len() < 32 || !bytes.starts_with(b"DXBC") {
        tracing::warn!(
            hash,
            path = %path.display(),
            bytes = bytes.len(),
            "PT_DIRECT_DI: TL_PS override is not a valid DXBC container; skipping"
        );
        return None;
    }
    static LOGGED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let seen = LOGGED.get_or_init(|| Mutex::new(HashSet::new()));
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert(hash.to_owned()) {
        let sha_hex = crate::pt_config::hex32(&crate::pt_config::sha256(&bytes));
        tracing::info!(
            hash,
            bytes = bytes.len(),
            sha256_prefix = &sha_hex[..16],
            path = %path.display(),
            "PT_DIRECT_DI: loaded unpinned TL_PS override (using original translated binding layout)"
        );
    }
    Some(Arc::from(bytes))
}

/// Logs a one-time warning when both `PT_LOCAL_METER` and `PT_DIRECT_DI` are active.
pub(crate) fn warn_meter_collision_once(hash: &str) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::AcqRel) {
        tracing::warn!(
            hash,
            slot = TL_PS_BASE_SRV,
            "PT_DIRECT_DI: skipped TL_PS binding because PT_LOCAL_METER owns slot 244 (fail-closed)"
        );
    }
}

// -------------------------------------------------------------------------------------------------
// Per-frame live capture (populated from draw.rs compute passes before TL_PS)
// -------------------------------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct RawBufferCapture {
    pub(crate) resource: ID3D12Resource,
    pub(crate) byte_offset: u64,
    pub(crate) byte_len: u64,
    pub(crate) count: u32,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct CameraCapture {
    pub(crate) cam_a: [f32; 4],
    pub(crate) cam_b: [f32; 4],
    pub(crate) cam_c: [f32; 4],
    pub(crate) world_pos: [f32; 3],
    pub(crate) valid: bool,
}

#[derive(Clone, Copy, Default)]
struct SunCapture {
    frame: u64,
    toward: [f32; 3],
    rgb: [f32; 3],
    valid: bool,
}

struct FrameCapture {
    frame: u64,
    depth: Option<crate::descriptor::View>,
    diff_norm: Option<crate::descriptor::View>,
    gb0: Option<crate::descriptor::View>,
    spec_f0: Option<crate::descriptor::View>,
    pl_records: Option<RawBufferCapture>,
    pl_palette: Option<RawBufferCapture>,
    near_tlas_title: Option<u64>,
    far_tlas_title: Option<u64>,
    far_tlas_frame: u64,
    camera: CameraCapture,
    sun: SunCapture,
    sun_power: Option<f32>,
    sun_scale: Option<f32>,
    env_scale_buf: Option<RawBufferCapture>,
    sun_radius: Option<f32>,
    sun_near_radius: Option<f32>,
    proj_keys: Option<[u32; PL_RECORDS as usize]>,
}

impl Default for FrameCapture {
    fn default() -> Self {
        Self {
            frame: 0,
            depth: None,
            diff_norm: None,
            gb0: None,
            spec_f0: None,
            pl_records: None,
            pl_palette: None,
            near_tlas_title: None,
            far_tlas_title: None,
            far_tlas_frame: 0,
            camera: CameraCapture::default(),
            sun: SunCapture::default(),
            sun_power: None,
            sun_scale: None,
            env_scale_buf: None,
            sun_radius: None,
            sun_near_radius: None,
            proj_keys: None,
        }
    }
}

// SAFETY: `ID3D12Resource` inside `RawBufferCapture` is free-threaded; guarded by `CAPTURE` mutex.
unsafe impl Send for FrameCapture {}

static CAPTURE: Mutex<FrameCapture> = Mutex::new(FrameCapture {
    frame: 0,
    depth: None,
    diff_norm: None,
    gb0: None,
    spec_f0: None,
    pl_records: None,
    pl_palette: None,
    near_tlas_title: None,
    far_tlas_title: None,
    far_tlas_frame: 0,
    camera: CameraCapture {
        cam_a: [0.0; 4],
        cam_b: [0.0; 4],
        cam_c: [0.0; 4],
        world_pos: [0.0; 3],
        valid: false,
    },
    sun: SunCapture {
        frame: 0,
        toward: [0.0, 0.0, 1.0],
        rgb: [0.0; 3],
        valid: false,
    },
    sun_power: None,
    sun_scale: None,
    env_scale_buf: None,
    sun_radius: None,
    sun_near_radius: None,
    proj_keys: None,
});

struct ProjReadbackCache {
    frame: u64,
    keys: [u32; PL_RECORDS as usize],
    valid: bool,
}

static PROJ_RB_CACHE: Mutex<ProjReadbackCache> = Mutex::new(ProjReadbackCache {
    frame: 0,
    keys: [0u32; PL_RECORDS as usize],
    valid: false,
});

struct EnvScaleReadbackCache {
    frame: u64,
    scale: f32,
    valid: bool,
}

static ENV_SCALE_RB_CACHE: Mutex<EnvScaleReadbackCache> = Mutex::new(EnvScaleReadbackCache {
    frame: 0,
    scale: 1.0,
    valid: false,
});

fn decode_env_scale(bytes: &[u8]) -> Option<f32> {
    let raw: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
    let scale = f32::from_le_bytes(raw);
    (scale.is_finite() && scale >= 0.0).then_some(scale)
}

/// Extracts `(shape << 24) | projector_id` per record from raw `plRecords` bytes (`512` B stride).
/// `shape = 1` for spot (`kind == 1`, `Texture2D`), `shape = 2` for point/capsule (`TextureCube`).
pub(crate) fn extract_proj_keys(raw: &[u8], count: usize) -> [u32; PL_RECORDS as usize] {
    let mut keys = [0u32; PL_RECORDS as usize];
    let stride = PL_STRIDE as usize;
    let n = count.min(PL_RECORDS as usize).min(raw.len() / stride);
    for (i, slot) in keys.iter_mut().take(n).enumerate() {
        let base = i * stride;
        let w24 = u32::from_le_bytes(raw[base + 24..base + 28].try_into().unwrap());
        let w48 = u32::from_le_bytes(raw[base + 48..base + 52].try_into().unwrap());
        let kind = w24 >> 30;
        let proj_id = w48 & 0x00FF_FFFF;
        if proj_id != 0 && kind <= 2 {
            let shape = if kind == abi::PL_KIND_SPOT { 1u32 } else { 2u32 };
            *slot = (shape << 24) | proj_id;
        }
    }
    keys
}

fn reset_capture_for_frame(cap: &mut FrameCapture, frame: u64) {
    if cap.frame != frame {
        cap.frame = frame;
        cap.depth = None;
        cap.diff_norm = None;
        cap.gb0 = None;
        cap.spec_f0 = None;
        cap.pl_records = None;
        cap.pl_palette = None;
        cap.near_tlas_title = None;
        // Keep `far_tlas_title` / `far_tlas_frame` across frames (like `sun`) to prevent the
        // `sun_far_hits` 692K <-> 0 race when `TL_PS` runs before `f22a` on the new frame.
        cap.camera = CameraCapture::default();
        cap.sun_power = None;
        cap.sun_scale = None;
        cap.env_scale_buf = None;
        cap.sun_radius = None;
        cap.sun_near_radius = None;
        cap.proj_keys = None;
        // Keep `sun` across a single frame boundary in case `a53a` ran on the prior tick,
        // or refresh when `note_sun` fires for `frame`.
    }
}

pub(crate) fn note_sun_words(frame: u64, words: &[u32; 85]) {
    if !enabled() {
        return;
    }
    let f = |i: usize| f32::from_bits(words[i]);
    let inc = [f(72), f(73), f(74)];
    let rgb = [f(79), f(80), f(81)];
    let len_sq = inc[0] * inc[0] + inc[1] * inc[1] + inc[2] * inc[2];
    if !len_sq.is_finite() || (len_sq - 1.0).abs() >= 0.01 {
        return;
    }
    if !rgb.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    // Title stores incoming sun direction; `PtDirectDiCB.sunDirAndRadius.xyz` is unit TO sun.
    let toward = [-inc[0] * inv_len, -inc[1] * inv_len, -inc[2] * inv_len];
    let mut cap = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    cap.sun = SunCapture { frame, toward, rgb, valid: true };
}

pub(crate) fn note_tlas_titles(frame: u64, near_title: Option<u64>, far_title: Option<u64>) {
    if !enabled() {
        return;
    }
    let mut cap = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    reset_capture_for_frame(&mut cap, frame);
    if near_title.is_some() {
        cap.near_tlas_title = near_title;
    }
    if let Some(far) = far_title && far != 0 {
        cap.far_tlas_title = Some(far);
        cap.far_tlas_frame = frame;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn note_gather_inputs(
    frame: u64,
    depth: Option<crate::descriptor::View>,
    diff_norm: Option<crate::descriptor::View>,
    gb0: Option<crate::descriptor::View>,
    spec_f0: Option<crate::descriptor::View>,
    pl_records: Option<RawBufferCapture>,
    pl_palette: Option<RawBufferCapture>,
    camera: Option<CameraCapture>,
    sun_power: Option<f32>,
    sun_scale: Option<f32>,
    env_scale_buf: Option<RawBufferCapture>,
    sun_radius: Option<f32>,
    sun_near_radius: Option<f32>,
    proj_keys: Option<[u32; PL_RECORDS as usize]>,
) {
    if !enabled() {
        return;
    }
    let mut cap = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    reset_capture_for_frame(&mut cap, frame);
    if depth.is_some() {
        cap.depth = depth;
    }
    if diff_norm.is_some() {
        cap.diff_norm = diff_norm;
    }
    if gb0.is_some() {
        cap.gb0 = gb0;
    }
    if spec_f0.is_some() {
        cap.spec_f0 = spec_f0;
    }
    if pl_records.is_some() {
        cap.pl_records = pl_records;
    }
    if pl_palette.is_some() {
        cap.pl_palette = pl_palette;
    }
    if let Some(cam) = camera && cam.valid {
        cap.camera = cam;
    }
    if let Some(p) = sun_power && p.is_finite() && p >= 0.0 {
        cap.sun_power = Some(p);
    }
    if let Some(s) = sun_scale && s.is_finite() && s >= 0.0 {
        cap.sun_scale = Some(s);
    }
    if env_scale_buf.is_some() {
        cap.env_scale_buf = env_scale_buf;
    }
    if let Some(r) = sun_radius && r.is_finite() && r > 0.0 && r <= abi::SOLAR_RADIUS_MAX {
        cap.sun_radius = Some(r);
    }
    if let Some(r) = sun_near_radius && r.is_finite() && r > 10.0 && r < 4000.0 {
        cap.sun_near_radius = Some(r);
    }
    if proj_keys.is_some() {
        cap.proj_keys = proj_keys;
    }
}

/// Parses `t128` (`1/3`, 84 bytes, same layout as `rr::rays::Basis::read`) + camera world
/// position into `CameraCapture`.
pub(crate) fn parse_t128_camera(bytes: &[u8; 84], world_pos: [f32; 3]) -> Option<CameraCapture> {
    if !world_pos.iter().all(|v| v.is_finite()) {
        return None;
    }
    let w = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    let cam_a = [w(2), w(3), w(4), w(5)];
    let cam_b = [w(6), w(7), w(8), w(9)];
    let cam_c = [w(10), w(11), w(12), 0.0];
    let cam_d = [w(17), w(18), w(19), w(20)];
    if !cam_a
        .iter()
        .chain(&cam_b)
        .chain(&cam_c)
        .chain(&cam_d)
        .all(|v| v.is_finite())
    {
        return None;
    }
    if !(cam_d[0] >= 1.0 && cam_d[1] >= 1.0 && cam_d[2] > 0.0 && cam_d[3] > 0.0) {
        return None;
    }
    Some(CameraCapture { cam_a, cam_b, cam_c, world_pos, valid: true })
}

/// Computes `prevFromCur0..2` (3x4 matrix) mapping current camera-relative `p` to
/// `(prevNdc.x * prevZ, prevNdc.y * prevZ, prevZ)` where
/// `prevRel = M_prev * c` and `prevRel = p - prevCamDelta`.
fn compute_prev_from_cur(
    prev: &CameraCapture,
    prev_cam_delta: [f32; 3],
) -> Option<[[f32; 4]; 3]> {
    let m = [
        [prev.cam_a[2], prev.cam_a[3], prev.cam_b[0]],
        [prev.cam_b[1], prev.cam_b[2], prev.cam_b[3]],
        [prev.cam_c[0], prev.cam_c[1], prev.cam_c[2]],
    ];
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    let out = std::array::from_fn(|r| {
        let tx = -(inv[r][0] * prev_cam_delta[0]
            + inv[r][1] * prev_cam_delta[1]
            + inv[r][2] * prev_cam_delta[2]);
        [inv[r][0], inv[r][1], inv[r][2], tx]
    });
    out.iter()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(out)
}

// -------------------------------------------------------------------------------------------------
// Lazy D3D12 host resources & compute PSOs
// -------------------------------------------------------------------------------------------------

struct DirectDiHost {
    root: ID3D12RootSignature,
    init_pso: ID3D12PipelineState,
    temporal_pso: ID3D12PipelineState,
    spatial_pso: ID3D12PipelineState,
    reservoirs: ID3D12Resource,
    surfaces: ID3D12Resource,
    diffuse_tex: ID3D12Resource,
    specular_tex: ID3D12Resource,
    neighbor_offsets: ID3D12Resource,
    neighbor_upload: ID3D12Resource,
    neighbor_uploaded: AtomicBool,
    telemetry: ID3D12Resource,
    telemetry_zero: ID3D12Resource,
    cb_ring: ID3D12Resource,
    cb_gpu: u64,
    cb_data: *mut u8,
    cb_cursor: AtomicU64,
    proj_ring: ID3D12Resource,
    proj_data: *mut u8,
    desc_heap: ID3D12DescriptorHeap,
    desc_step: usize,
    desc_cursor: AtomicU64,
    pending_readbacks: AtomicU64,
    pending_proj_readbacks: AtomicU64,
    pending_env_scale_readbacks: AtomicU64,
}

// SAFETY: D3D12 interfaces are free-threaded; each dispatch claims disjoint CB upload and
// descriptor heap slots via atomic cursors; `neighbor_uploaded` flips once.
unsafe impl Send for DirectDiHost {}
unsafe impl Sync for DirectDiHost {}

static HOST_STATE: OnceLock<Option<DirectDiHost>> = OnceLock::new();

fn create_committed_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
    label: &'static str,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid default-heap buffer descriptor; D3D12 zero-initializes committed resources.
    if let Err(error) = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            None,
            &mut res,
        )
    } {
        tracing::warn!(label, bytes, %error, "PT_DIRECT_DI: buffer creation failed");
        return None;
    }
    let resource = res?;
    crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &resource);
    crate::host::note_buffer(label, &resource, bytes);
    crate::host::name(&resource, || label.to_owned());
    Some(resource)
}

fn create_output_texture(device: &ID3D12Device, label: &str) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(WIDTH),
        Height: HEIGHT,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid 1920x1088 RGBA16F texture descriptor; D3D12 zero-initializes committed resources.
    if let Err(error) = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            None,
            &mut res,
        )
    } {
        tracing::warn!(label, %error, "PT_DIRECT_DI: output texture creation failed");
        return None;
    }
    let resource = res?;
    crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &resource);
    crate::host::name(&resource, || label.to_owned());
    Some(resource)
}

fn create_compute_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    dxil: &'static [u8],
    name: &str,
) -> Option<ID3D12PipelineState> {
    // SAFETY: borrowed root survives creation; static DXIL is integrity-verified.
    match unsafe {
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
    } {
        Ok(pso) => Some(pso),
        Err(error) => {
            tracing::warn!(name, %error, "PT_DIRECT_DI: compute PSO creation failed");
            None
        }
    }
}

fn make_host() -> Option<DirectDiHost> {
    let h = host()?;
    if super::off() {
        tracing::warn!("PT_DIRECT_DI: disabled because LARP_RT=off");
        return None;
    }
    let init_dxil = verify_embedded_blob(
        "pt_direct_di_init.dxil",
        init_raw_bytes(),
        INIT_DXIL_BYTES,
        INIT_DXIL_SHA256,
        INIT_DXIL_BLAKE3,
    )?;
    let temporal_dxil = verify_embedded_blob(
        "pt_direct_di_temporal.dxil",
        temporal_raw_bytes(),
        TEMPORAL_DXIL_BYTES,
        TEMPORAL_DXIL_SHA256,
        TEMPORAL_DXIL_BLAKE3,
    )?;
    let spatial_dxil = verify_embedded_blob(
        "pt_direct_di_spatial_shade.dxil",
        spatial_shade_raw_bytes(),
        SPATIAL_DXIL_BYTES,
        SPATIAL_DXIL_SHA256,
        SPATIAL_DXIL_BLAKE3,
    )?;
    let rootsig_bytes = verify_embedded_blob(
        "pt_direct_di_rootsig.bin",
        rootsig_raw_bytes(),
        ROOTSIG_BYTES,
        ROOTSIG_SHA256,
        ROOTSIG_BLAKE3,
    )?;

    // SAFETY: integrity-verified serialized root signature blob.
    let root = match unsafe { h.device.CreateRootSignature::<ID3D12RootSignature>(0, rootsig_bytes) }
    {
        Ok(r) => r,
        Err(error) => {
            tracing::warn!(%error, "PT_DIRECT_DI: root signature creation failed");
            return None;
        }
    };
    let init_pso = create_compute_pso(&h.device, &root, init_dxil, "PtDirectInitCS")?;
    let temporal_pso = create_compute_pso(&h.device, &root, temporal_dxil, "PtDirectTemporalCS")?;
    let spatial_pso =
        create_compute_pso(&h.device, &root, spatial_dxil, "PtDirectSpatialShadeCS")?;

    let reservoirs = create_committed_buffer(
        &h.device,
        RESERVOIR_BYTES,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "PT DirectDI reservoirs (u0)",
    )?;
    let surfaces = create_committed_buffer(
        &h.device,
        SURFACE_BYTES,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "PT DirectDI surfaces (u1)",
    )?;
    let diffuse_tex = create_output_texture(&h.device, "PT DirectDI diffuse (u2/t244)")?;
    let specular_tex = create_output_texture(&h.device, "PT DirectDI specular (u3/t245)")?;

    let neighbor_bytes = u64::from(NEIGHBOR_OFFSET_COUNT) * u64::from(NEIGHBOR_OFFSET_STRIDE);
    let neighbor_offsets = create_committed_buffer(
        &h.device,
        neighbor_bytes,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
        "PT DirectDI neighbor offsets (t7)",
    )?;
    let (neighbor_upload, neighbor_ptr) =
        h.upload_buffer(crate::hostmem::Pool::RayTracing, neighbor_bytes)?;
    if neighbor_ptr.is_null() {
        return None;
    }
    let offsets_data = neighbor_offsets_snorm_bytes(NEIGHBOR_OFFSET_COUNT);
    debug_assert_eq!(offsets_data.len() as u64, neighbor_bytes);
    // SAFETY: upload buffer is mapped for `neighbor_bytes`.
    unsafe {
        std::ptr::copy_nonoverlapping(offsets_data.as_ptr(), neighbor_ptr, offsets_data.len());
        neighbor_upload.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: offsets_data.len() }));
    }
    crate::host::name(&neighbor_upload, || "PT DirectDI neighbor offsets upload".into());

    let telemetry = create_committed_buffer(
        &h.device,
        u64::from(TELEMETRY_BYTES),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "PT DirectDI telemetry (u4)",
    )?;
    let (telemetry_zero, tz_ptr) =
        h.upload_buffer(crate::hostmem::Pool::RayTracing, u64::from(TELEMETRY_BYTES))?;
    if tz_ptr.is_null() {
        return None;
    }
    // SAFETY: upload buffer is mapped for `TELEMETRY_BYTES`.
    unsafe {
        std::ptr::write_bytes(tz_ptr, 0, TELEMETRY_BYTES as usize);
        telemetry_zero.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: TELEMETRY_BYTES as usize }));
    }

    let (cb_ring, cb_data) = h.upload_buffer(crate::hostmem::Pool::RayTracing, CB_RING_BYTES)?;
    if cb_data.is_null() {
        return None;
    }
    // SAFETY: live upload buffer owned by `DirectDiHost`.
    let cb_gpu = unsafe { cb_ring.GetGPUVirtualAddress() };
    if cb_gpu == 0 || !cb_gpu.is_multiple_of(256) || cb_gpu.checked_add(CB_RING_BYTES).is_none() {
        return None;
    }
    crate::host::name(&cb_ring, || "PT DirectDI CB ring".into());

    let (proj_ring, proj_data) = h.upload_buffer(crate::hostmem::Pool::RayTracing, PROJ_RING_BYTES)?;
    if proj_data.is_null() {
        return None;
    }
    crate::host::name(&proj_ring, || "PT DirectDI projector remap ring".into());

    // SAFETY: plain shader-visible CBV/SRV/UAV descriptor heap creation.
    let desc_heap: ID3D12DescriptorHeap = match unsafe {
        h.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: DESC_HEAP_TOTAL,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    } {
        Ok(heap) => heap,
        Err(error) => {
            tracing::warn!(%error, "PT_DIRECT_DI: descriptor heap creation failed");
            return None;
        }
    };
    // SAFETY: live device.
    let desc_step = unsafe {
        h.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    if desc_step == 0 {
        return None;
    }

    tracing::info!(
        reservoir_bytes = RESERVOIR_BYTES,
        surface_bytes = SURFACE_BYTES,
        output_bytes = OUTPUT_BYTES,
        total_mb = (abi::VramBudget::PT_DIRECT.total_bytes() as f64) / (1024.0 * 1024.0),
        flags = format_args!("{:#06x}", configured_flags()),
        char_only_lights = crate::pt_config::get().direct_di.char_only_lights(),
        "PT_DIRECT_DI initialized (3 SM 6.6 DXILs + rootsig verified, dedicated VRAM allocated)"
    );

    Some(DirectDiHost {
        root,
        init_pso,
        temporal_pso,
        spatial_pso,
        reservoirs,
        surfaces,
        diffuse_tex,
        specular_tex,
        neighbor_offsets,
        neighbor_upload,
        neighbor_uploaded: AtomicBool::new(false),
        telemetry,
        telemetry_zero,
        cb_ring,
        cb_gpu,
        cb_data,
        cb_cursor: AtomicU64::new(0),
        proj_ring,
        proj_data,
        desc_heap,
        desc_step,
        desc_cursor: AtomicU64::new(0),
        pending_readbacks: AtomicU64::new(0),
        pending_proj_readbacks: AtomicU64::new(0),
        pending_env_scale_readbacks: AtomicU64::new(0),
    })
}

fn ensure_host() -> Option<&'static DirectDiHost> {
    if !enabled() {
        return None;
    }
    HOST_STATE
        .get_or_init(|| {
            let made = make_host();
            if made.is_none() {
                tracing::warn!("PT_DIRECT_DI disabled (fail-closed: initialization failed)");
            }
            made
        })
        .as_ref()
}

fn live_host() -> Option<&'static DirectDiHost> {
    HOST_STATE.get().and_then(Option::as_ref)
}

fn output_srv_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    }
}

/// Retains `ptDirectDiffuse` and `ptDirectSpecular` on `list`.
pub(crate) fn keep_outputs(list: &HostList) {
    if let Some(st) = live_host() {
        list.keep(&st.diffuse_tex);
        list.keep(&st.specular_tex);
    }
}

/// Writes `ptDirectDiffuse` (at `first_slot`) and `ptDirectSpecular` (at `first_slot + 1`)
/// into the bound graphics view heap, retaining both textures on `list`.
pub(crate) fn write_output_srvs(
    list: &HostList,
    heap: &crate::descriptor::host::HostHeap,
    first_slot: u32,
) -> Option<()> {
    let st = ensure_host()?;
    let desc = output_srv_desc();
    heap.write_texture_srv(first_slot, &st.diffuse_tex, &desc);
    heap.write_texture_srv(first_slot + 1, &st.specular_tex, &desc);
    list.keep(&st.diffuse_tex);
    list.keep(&st.specular_tex);
    Some(())
}

// -------------------------------------------------------------------------------------------------
// Per-frame dispatch
// -------------------------------------------------------------------------------------------------

struct DispatchState {
    last_frame: u64,
    dispatch_count: u64,
    sequencer: FrameSequencer,
    prev_cam: CameraCapture,
    prev_static_flags: u32,
}

static DISPATCH: Mutex<DispatchState> = Mutex::new(DispatchState {
    last_frame: 0,
    dispatch_count: 0,
    sequencer: FrameSequencer::new(),
    prev_cam: CameraCapture {
        cam_a: [0.0; 4],
        cam_b: [0.0; 4],
        cam_c: [0.0; 4],
        world_pos: [0.0; 3],
        valid: false,
    },
    prev_static_flags: 0,
});

struct DirectDiHeapPins {
    host: Arc<crate::descriptor::host::HostHeap>,
    first: u32,
    count: u32,
    resources: Vec<ID3D12Resource>,
}

// SAFETY: `ID3D12Resource` is free-threaded; retained until command list completion.
unsafe impl Send for DirectDiHeapPins {}

impl Drop for DirectDiHeapPins {
    fn drop(&mut self) {
        self.host.release(self.first, self.count);
    }
}

fn raw_buffer_srv_desc(buf: Option<&RawBufferCapture>) -> (Option<&ID3D12Resource>, D3D12_SHADER_RESOURCE_VIEW_DESC) {
    let (res, first, num) = match buf {
        Some(b)
            if b.byte_offset.is_multiple_of(16)
                && b.byte_len >= 4
                && b.byte_len.is_multiple_of(4) =>
        {
            (Some(&b.resource), b.byte_offset / 4, (b.byte_len / 4) as u32)
        }
        _ => (None, 0, 1),
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: num,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    (res, desc)
}

fn null_tex2d_srv_desc(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    }
}

fn rtas_srv_desc(location: u64) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: location,
            },
        },
    }
}

/// Dispatches `PtDirectInitCS -> PtDirectTemporalCS -> PtDirectSpatialShadeCS` once per
/// frame right before `TL_PS`.
///
/// Returns `true` if compute root signature, PSO, and descriptor heap state on `list` were
/// modified (caller MUST call `self.after_foreign(list)` and `self.host_compute_lost()`).
pub(crate) fn dispatch_before_tlps(
    list: &HostList,
    frame: u64,
    first_ps_hash: &str,
    flags_tex_v: Option<crate::descriptor::View>,
    region_fade_tex_v: Option<crate::descriptor::View>,
    title_heap: Option<(&crate::descriptor::Heap, Arc<crate::descriptor::host::HostHeap>)>,
) -> bool {
    if !enabled() || super::pt_local_meter::enabled() || frame == 0 {
        return false;
    }
    let Some(h) = host() else {
        return false;
    };
    let Some(st) = ensure_host() else {
        return false;
    };

    // Quick once-per-frame gate before taking `CAPTURE` or resolving views.
    {
        let ds = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
        if ds.last_frame == frame {
            return false;
        }
    }

    // Snapshot captured frame inputs.
    let (
        depth_v,
        diff_norm_v,
        gb0_v,
        spec_f0_v,
        pl_records,
        pl_palette,
        near_title,
        far_title,
        far_tlas_frame,
        cam,
        sun,
        sun_power,
        sun_scale,
        env_scale_buf,
        sun_radius,
        sun_near_radius,
        proj_keys,
    ) = {
        let cap = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        if cap.frame != frame || !cap.camera.valid {
            return false;
        }
        (
            cap.depth.clone(),
            cap.diff_norm.clone(),
            cap.gb0.clone(),
            cap.spec_f0.clone(),
            cap.pl_records.clone(),
            cap.pl_palette.clone(),
            cap.near_tlas_title,
            cap.far_tlas_title,
            cap.far_tlas_frame,
            cap.camera,
            cap.sun,
            cap.sun_power,
            cap.sun_scale,
            cap.env_scale_buf.clone(),
            cap.sun_radius,
            cap.sun_near_radius,
            cap.proj_keys,
        )
    };

    let (Some(depth_v), Some(diff_norm_v), Some(gb0_v)) = (depth_v, diff_norm_v, gb0_v) else {
        return false;
    };
    let Some((depth_tex, depth_desc, depth_dim)) =
        crate::descriptor::host::resolve_texture_srv_desc(&depth_v)
    else {
        return false;
    };
    let Some((dn_tex, dn_desc, _)) =
        crate::descriptor::host::resolve_texture_srv_desc(&diff_norm_v)
    else {
        return false;
    };
    let Some((gb0_tex, gb0_desc, _)) = crate::descriptor::host::resolve_texture_srv_desc(&gb0_v)
    else {
        return false;
    };
    let spec_resolved = spec_f0_v
        .as_ref()
        .and_then(crate::descriptor::host::resolve_texture_srv_desc);
    let flags_resolved = flags_tex_v
        .as_ref()
        .and_then(crate::descriptor::host::resolve_texture_srv_desc);
    let region_fade_resolved = region_fade_tex_v
        .as_ref()
        .and_then(crate::descriptor::host::resolve_texture_srv_desc);
    let region_cnt =
        u32::from(flags_resolved.is_some()) + u32::from(region_fade_resolved.is_some());

    let effective_near = near_title.or_else(crate::pt::scene);
    let Some((near_tlas, _)) = super::pt_scene(list, effective_near) else {
        return false;
    };
    let far_fresh = far_title.is_some_and(|t| t != 0) && frame.saturating_sub(far_tlas_frame) <= 2;
    let Some((far_tlas, _)) = (if far_fresh {
        far_title.and_then(|t| super::pt_scene(list, Some(t)))
    } else {
        far_title.filter(|&t| t != 0).and_then(|t| super::pt_scene(list, Some(t)))
    })
    .or_else(|| super::pt_scene(list, None))
    else {
        return false;
    };

    // Resolve per-light projector keys (CPU-read if readable, else 1-frame GPU readback cache).
    let (active_proj_keys, proj_src, need_proj_rb) = if let Some(keys) = proj_keys {
        (Some(keys), "cpu", false)
    } else {
        let rb = PROJ_RB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if rb.valid && frame.saturating_sub(rb.frame) <= 4 {
            (Some(rb.keys), "rb", true)
        } else {
            (None, "none", true)
        }
    };

    // Resolve `pdEnvironmentScale` (`0/36` + 180 B): CPU-read if readable, else 1-frame GPU readback.
    let (sun_scale_rb, need_env_scale_rb) = if sun_scale.is_some() {
        (None, false)
    } else {
        let rb = ENV_SCALE_RB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let cached = (rb.valid && frame.saturating_sub(rb.frame) <= 4).then_some(rb.scale);
        (cached, true)
    };
    let active_sun_scale = sun_scale.or(sun_scale_rb);
    let sun_scale_src = if sun_scale.is_some() {
        "cpu"
    } else if sun_scale_rb.is_some() {
        "rb"
    } else {
        "none"
    };

    // Allocate descriptor slots from the title's bindless HostHeap (needed for ResourceDescriptorHeap
    // projector copies) when available; otherwise fall back to the private descriptor heap.
    let mut remap = [[0u32; 2]; PL_RECORDS as usize];
    let mut proj_bound = 0u32;
    let mut active_host_heap: Option<(Arc<crate::descriptor::host::HostHeap>, u32)> = None;
    let mut heap_pins: Option<DirectDiHeapPins> = None;

    if let Some((heap, host_heap)) = title_heap {
        let mut unique_keys: Vec<u32> = Vec::new();
        if let Some(ref keys) = active_proj_keys {
            for &k in keys {
                if k != 0 && !unique_keys.contains(&k) {
                    unique_keys.push(k);
                }
            }
        }
        let total = DESCS_PER_SLOT as u32 + unique_keys.len() as u32;
        if let Some(first) = host_heap.dynamic(total) {
            let mut pins = DirectDiHeapPins {
                host: host_heap.clone(),
                first,
                count: total,
                resources: Vec::with_capacity(unique_keys.len()),
            };
            let proj_first = first + DESCS_PER_SLOT as u32;
            let mut key_to_slot: Vec<(u32, u32)> = Vec::with_capacity(unique_keys.len());
            for (i, &key) in unique_keys.iter().enumerate() {
                let shape = key >> 24;
                let index = key & 0x00FF_FFFF;
                let slot = proj_first + i as u32;
                if let Ok((res, _fmt)) = host_heap.pt_projection_copy(heap, index, shape, slot) {
                    pins.resources.push(res);
                    key_to_slot.push((key, slot));
                }
            }
            proj_bound = key_to_slot.len() as u32;
            if let Some(ref keys) = active_proj_keys && proj_bound > 0 {
                for (i, &key) in keys.iter().enumerate() {
                    if key != 0
                        && let Some(&(_, slot)) = key_to_slot.iter().find(|&&(k, _)| k == key)
                    {
                        remap[i] = [key, slot];
                    }
                }
            }
            active_host_heap = Some((host_heap, first));
            heap_pins = Some(pins);
        }
    }

    // Claim this frame and advance the sequencer + history tracking.
    let (cb, want_telemetry, dispatch_idx, groups_w, groups_h) = {
        let mut ds = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
        if ds.last_frame == frame {
            return false;
        }
        let mut base_flags = configured_flags();
        if spec_resolved.is_some() {
            base_flags |= DIRECT_FLAG_F0_TEXTURE;
        }
        // Detect flag change or camera cut (> 20 m).
        let cut = if ds.prev_cam.valid {
            let dx = cam.world_pos[0] - ds.prev_cam.world_pos[0];
            let dy = cam.world_pos[1] - ds.prev_cam.world_pos[1];
            let dz = cam.world_pos[2] - ds.prev_cam.world_pos[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            !d.is_finite() || d > CAMERA_CUT_METERS
        } else {
            true
        };
        if cut || (ds.dispatch_count > 0 && ds.prev_static_flags != base_flags) {
            ds.sequencer.reset_history();
        }
        let start_states = abi::ResourceStates::suggested_initial();
        let Ok(plan) = ds.sequencer.plan_frame(&start_states, WIDTH, HEIGHT) else {
            return false;
        };
        let fp = plan.params;

        let next_count = ds.dispatch_count.saturating_add(1);
        let want_telemetry = next_count == 1 || next_count % STATS_INTERVAL == 0;
        let mut flags = base_flags;
        if fp.history_valid && ds.prev_cam.valid {
            flags |= DIRECT_FLAG_HISTORY_VALID;
        }
        if want_telemetry {
            flags |= DIRECT_FLAG_TELEMETRY;
        }
        if proj_bound > 0 {
            flags |= DIRECT_FLAG_PROJECTOR;
        }
        if region_cnt > 0 {
            flags |= DIRECT_FLAG_REGION_TABLE;
        }

        let prev_delta = if ds.prev_cam.valid {
            [
                ds.prev_cam.world_pos[0] - cam.world_pos[0],
                ds.prev_cam.world_pos[1] - cam.world_pos[1],
                ds.prev_cam.world_pos[2] - cam.world_pos[2],
                0.0,
            ]
        } else {
            [0.0; 4]
        };
        let prev_from_cur = if (flags & DIRECT_FLAG_HISTORY_VALID) != 0 {
            if let Some(m) = compute_prev_from_cur(&ds.prev_cam, [prev_delta[0], prev_delta[1], prev_delta[2]]) {
                m
            } else {
                flags &= !DIRECT_FLAG_HISTORY_VALID;
                [[0.0; 4]; 3]
            }
        } else {
            [[0.0; 4]; 3]
        };

        let w = depth_dim[0].clamp(1, WIDTH);
        let h_px = depth_dim[1].clamp(1, HEIGHT);

        // Sun irradiance & direction: `sun.toward` is unit TO sun; `rgb * power * scale`.
        // Note: if the first draw is a NoDir variant and sun isn't valid, irradiance stays 0.
        let (sun_dir, sun_irr) = if sun.valid
            && frame.saturating_sub(sun.frame) <= 1
            && (flags & DIRECT_FLAG_ENABLE_SUN) != 0
            && !is_nodir_hash(first_ps_hash)
        {
            let radius = sun_radius.unwrap_or(DEFAULT_SOLAR_RADIUS);
            let gain = sun_power.unwrap_or(1.0) * active_sun_scale.unwrap_or(1.0);
            let irr = [
                (sun.rgb[0] * gain).max(0.0),
                (sun.rgb[1] * gain).max(0.0),
                (sun.rgb[2] * gain).max(0.0),
            ];
            ([sun.toward[0], sun.toward[1], sun.toward[2], radius], [irr[0], irr[1], irr[2], 1.0])
        } else {
            // `w` is `regionFade` (1.0 = outdoor / `regionMask = 0.0`), independent of sun enablement.
            // Passing 0.0 here zeroes out all `INV_REGION_FADE` (bit 21) exterior local lights.
            ([0.0, 0.0, 1.0, DEFAULT_SOLAR_RADIUS], [0.0, 0.0, 0.0, 1.0])
        };

        let light_count = pl_records
            .as_ref()
            .filter(|b| b.byte_offset.is_multiple_of(16) && b.byte_len >= 512)
            .map_or(0, |b| b.count.min(PL_RECORDS));

        let default_cb = PtDirectDiCb::default();
        let sun_t_max_near = sun_near_radius
            .filter(|&r| r.is_finite() && r > 10.0 && r < 4000.0)
            .unwrap_or(1000.0)
            .min(default_cb.sun_t_max_far);

        let cb = PtDirectDiCb {
            cam_a: cam.cam_a,
            cam_b: cam.cam_b,
            cam_c: cam.cam_c,
            cam_d: [w as f32, h_px as f32, 1.0 / w as f32, 1.0 / h_px as f32],
            prev_cam_a: ds.prev_cam.cam_a,
            prev_cam_b: ds.prev_cam.cam_b,
            prev_cam_c: ds.prev_cam.cam_c,
            prev_cam_delta: prev_delta,
            prev_from_cur0: prev_from_cur[0],
            prev_from_cur1: prev_from_cur[1],
            prev_from_cur2: prev_from_cur[2],
            tlas_origin_offset: [0.0; 4], // Title TLAS is camera-relative.
            sun_dir_and_radius: sun_dir,
            sun_irradiance_and_fade: sun_irr,
            frame_index: fp.frame_index,
            flags,
            light_count,
            surface_cur_index: fp.surface_cur_index,
            surface_prev_index: fp.surface_prev_index,
            sun_t_max_near,
            near_mask_local: LOCAL_NEAR_MASK,
            region_count: region_cnt,
            ..default_cb
        };

        if let Err(err) = cb.validate() {
            static WARNED_CB: AtomicBool = AtomicBool::new(false);
            if !WARNED_CB.swap(true, Ordering::AcqRel) {
                tracing::warn!(?err, "PT_DIRECT_DI: CB validation failed; skipping dispatch (fail-closed)");
            }
            return false;
        }

        ds.last_frame = frame;
        ds.dispatch_count = next_count;
        ds.prev_cam = cam;
        ds.prev_static_flags = base_flags;
        (cb, want_telemetry, next_count, w, h_px)
    };

    if dispatch_idx == 1 || dispatch_idx == 1000 {
        tracing::info!(
            frame,
            dispatch_idx,
            sun_near_r = cb.sun_t_max_near,
            sun_rgb = ?sun.rgb,
            sun_power = ?sun_power,
            sun_scale = ?active_sun_scale,
            sun_scale_src,
            sun_irr = ?cb.sun_irradiance_and_fade,
            sun_dir = ?cb.sun_dir_and_radius,
            proj_bound,
            proj_src,
            region_cnt,
            near_mask_local = format_args!("{:#04x}", cb.near_mask_local),
            bindless_heap = active_host_heap.is_some(),
            flags = format_args!("{:#06x}", cb.flags),
            "PT_DIRECT_DI dispatch snapshot"
        );
    }

    // Upload CB and projector remap into their matching ring slots (64 slots each).
    let ring_slot = (st.cb_cursor.fetch_add(1, Ordering::Relaxed) as usize) % CB_SLOTS;
    let cb_off = ring_slot * CB_CBV_BYTES;
    let cb_bytes = cb.to_bytes();
    // SAFETY: `cb_data` is persistently mapped for `CB_RING_BYTES`; slot is disjoint.
    unsafe {
        std::ptr::copy_nonoverlapping(cb_bytes.as_ptr(), st.cb_data.add(cb_off), CB_BYTES);
    }
    let cb_va = st.cb_gpu + cb_off as u64;

    let proj_off = ring_slot * PROJ_SLOT_BYTES;
    // SAFETY: `proj_data` is persistently mapped for `PROJ_RING_BYTES`; `remap` is plain `[u32; 2]` POD.
    unsafe {
        std::ptr::copy_nonoverlapping(
            remap.as_ptr().cast::<u8>(),
            st.proj_data.add(proj_off),
            PROJ_REMAP_BYTES,
        );
    }

    // Build all 13 SRV descriptors (`t0..t12`) and 5 UAV descriptors (`u0..u4`).
    let (pl_rec_res, pl_rec_desc) = raw_buffer_srv_desc(pl_records.as_ref());
    let (pl_pal_res, pl_pal_desc) = raw_buffer_srv_desc(pl_palette.as_ref());
    let near_desc = rtas_srv_desc(near_tlas);
    let far_desc = rtas_srv_desc(far_tlas);
    let neighbor_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8_SNORM,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: NEIGHBOR_OFFSET_COUNT,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    };
    let null_mv_desc = null_tex2d_srv_desc(DXGI_FORMAT_R16G16_FLOAT);
    let null_rgba_desc = null_tex2d_srv_desc(DXGI_FORMAT_R8G8B8A8_UNORM);
    let null_uint_desc = null_tex2d_srv_desc(DXGI_FORMAT_R8G8B8A8_UINT);
    let proj_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: (proj_off / 4) as u64,
                NumElements: (PROJ_REMAP_BYTES / 4) as u32,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };

    let res_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: RESERVOIR_ARRAYS * RESERVOIR_ARRAY_PITCH,
                StructureByteStride: RESERVOIR_STRIDE,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    };
    let surf_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: SURFACE_ARRAYS * PIXELS,
                StructureByteStride: SURFACE_STRIDE,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    };
    let tex_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    let tm_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: TM_SLOTS,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };

    if let Some((ref f0_tex, _, _)) = spec_resolved {
        list.keep(f0_tex);
    }
    if let Some((ref ft_tex, _, _)) = flags_resolved {
        list.keep(ft_tex);
    }
    if let Some((ref rf_tex, _, _)) = region_fade_resolved {
        list.keep(rf_tex);
    }

    let populate = |write_srv: &mut dyn FnMut(usize, Option<&ID3D12Resource>, Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>),
                    write_uav: &mut dyn FnMut(usize, &ID3D12Resource, &D3D12_UNORDERED_ACCESS_VIEW_DESC)| {
        write_srv(0, Some(&depth_tex), depth_desc.as_ref());
        write_srv(1, Some(&dn_tex), dn_desc.as_ref());
        write_srv(2, Some(&gb0_tex), gb0_desc.as_ref());
        write_srv(3, pl_rec_res, Some(&pl_rec_desc));
        write_srv(4, pl_pal_res, Some(&pl_pal_desc));
        write_srv(5, None, Some(&near_desc));
        write_srv(6, None, Some(&far_desc));
        write_srv(7, Some(&st.neighbor_offsets), Some(&neighbor_srv));
        write_srv(8, None, Some(&null_mv_desc));
        if let Some((ref f0_tex, ref f0_desc, _)) = spec_resolved {
            write_srv(9, Some(f0_tex), f0_desc.as_ref());
        } else {
            write_srv(9, None, Some(&null_rgba_desc));
        }
        write_srv(10, Some(&st.proj_ring), Some(&proj_srv));
        if let Some((ref ft_tex, ref ft_desc, _)) = flags_resolved {
            write_srv(11, Some(ft_tex), ft_desc.as_ref());
        } else {
            write_srv(11, None, Some(&null_uint_desc));
        }
        if let Some((ref rf_tex, ref rf_desc, _)) = region_fade_resolved {
            write_srv(12, Some(rf_tex), rf_desc.as_ref());
        } else {
            write_srv(12, None, Some(&null_rgba_desc));
        }

        write_uav(13, &st.reservoirs, &res_uav);
        write_uav(14, &st.surfaces, &surf_uav);
        write_uav(15, &st.diffuse_tex, &tex_uav);
        write_uav(16, &st.specular_tex, &tex_uav);
        write_uav(17, &st.telemetry, &tm_uav);
    };

    let (bound_heap, srv_gpu, uav_gpu) = if let Some((ref host_heap, first)) = active_host_heap {
        let mut ws = |i: usize, res: Option<&ID3D12Resource>, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>| {
            host_heap.write_srv(first + i as u32, res, desc);
        };
        let mut wu = |i: usize, res: &ID3D12Resource, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC| {
            host_heap.write_uav(first + i as u32, Some(res), desc);
        };
        populate(&mut ws, &mut wu);
        if let Some(pins) = heap_pins {
            list.hold(Box::new(pins));
        }
        list.keep(&host_heap.heap);
        (
            host_heap.heap.clone(),
            host_heap.gpu_handle(first),
            host_heap.gpu_handle(first + abi::SRV_COUNT),
        )
    } else {
        let desc_slot = (st.desc_cursor.fetch_add(1, Ordering::Relaxed) as usize) % DESC_SLOTS;
        let base_idx = desc_slot * DESCS_PER_SLOT;
        // SAFETY: shader-visible heap holds `DESC_HEAP_TOTAL` descriptors; each slot is disjoint.
        let (cpu0, gpu0) = unsafe {
            (
                st.desc_heap.GetCPUDescriptorHandleForHeapStart().ptr,
                st.desc_heap.GetGPUDescriptorHandleForHeapStart().ptr,
            )
        };
        let mut ws = |i: usize, res: Option<&ID3D12Resource>, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>| {
            let dst = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0 + (base_idx + i) * st.desc_step };
            // SAFETY: caller-owned disjoint descriptor slot in `st.desc_heap`.
            unsafe { h.device.CreateShaderResourceView(res, desc.map(std::ptr::from_ref), dst) };
        };
        let mut wu = |i: usize, res: &ID3D12Resource, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC| {
            let dst = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0 + (base_idx + i) * st.desc_step };
            // SAFETY: caller-owned disjoint descriptor slot in `st.desc_heap`.
            unsafe { h.device.CreateUnorderedAccessView(res, None::<&ID3D12Resource>, Some(desc), dst) };
        };
        populate(&mut ws, &mut wu);
        list.keep(&st.desc_heap);
        (
            st.desc_heap.clone(),
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0 + (base_idx * st.desc_step) as u64 },
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0 + ((base_idx + abi::SRV_COUNT as usize) * st.desc_step) as u64 },
        )
    };

    // Retain all live resources on `list`.
    list.note_rt_read();
    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&depth_tex);
    list.keep(&dn_tex);
    list.keep(&gb0_tex);
    if let Some(ref b) = pl_records {
        list.keep(&b.resource);
    }
    if let Some(ref b) = pl_palette {
        list.keep(&b.resource);
    }
    list.keep(&st.root);
    list.keep(&st.init_pso);
    list.keep(&st.temporal_pso);
    list.keep(&st.spatial_pso);
    list.keep(&st.reservoirs);
    list.keep(&st.surfaces);
    list.keep(&st.diffuse_tex);
    list.keep(&st.specular_tex);
    list.keep(&st.neighbor_offsets);
    list.keep(&st.telemetry);
    list.keep(&st.cb_ring);
    list.keep(&st.proj_ring);

    let init_groups = [groups_w.div_ceil(8).min(DISPATCH_INIT[0]), groups_h.div_ceil(8).min(DISPATCH_INIT[1]), 1];
    let temp_groups = [groups_w.div_ceil(16).min(DISPATCH_TEMPORAL[0]), groups_h.div_ceil(16).min(DISPATCH_TEMPORAL[1]), 1];
    let spat_groups = [groups_w.div_ceil(8).min(DISPATCH_SPATIAL_SHADE[0]), groups_h.div_ceil(8).min(DISPATCH_SPATIAL_SHADE[1]), 1];

    // SAFETY: all bound resources, PSOs, root signature, and descriptor heap are retained on `list`.
    unsafe {
        let cmd = &list.list;
        // One-time upload of the neighbor offset buffer on the first dispatch.
        if !st.neighbor_uploaded.swap(true, Ordering::AcqRel) {
            list.keep(&st.neighbor_upload);
            cmd.CopyBufferRegion(
                &st.neighbor_offsets,
                0,
                &st.neighbor_upload,
                0,
                u64::from(NEIGHBOR_OFFSET_COUNT) * u64::from(NEIGHBOR_OFFSET_STRIDE),
            );
            cmd.ResourceBarrier(&[transition(
                &st.neighbor_offsets,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }

        if want_telemetry {
            list.keep(&st.telemetry_zero);
            cmd.ResourceBarrier(&[transition(
                &st.telemetry,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            cmd.CopyBufferRegion(&st.telemetry, 0, &st.telemetry_zero, 0, u64::from(TELEMETRY_BYTES));
            cmd.ResourceBarrier(&[transition(
                &st.telemetry,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }

        // Transition output textures from PIXEL_SHADER_RESOURCE -> UNORDERED_ACCESS.
        cmd.ResourceBarrier(&[
            transition(
                &st.diffuse_tex,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            transition(
                &st.specular_tex,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            resource_uav_barrier(&st.reservoirs),
            resource_uav_barrier(&st.surfaces),
        ]);

        cmd.SetDescriptorHeaps(&[Some(bound_heap)]);
        cmd.SetComputeRootSignature(&st.root);
        cmd.SetComputeRootConstantBufferView(0, cb_va);
        cmd.SetComputeRootDescriptorTable(1, srv_gpu);
        cmd.SetComputeRootDescriptorTable(2, uav_gpu);

        // Pass 1: PtDirectInitCS
        cmd.SetPipelineState(&st.init_pso);
        cmd.Dispatch(init_groups[0], init_groups[1], init_groups[2]);
        cmd.ResourceBarrier(&[
            resource_uav_barrier(&st.reservoirs),
            resource_uav_barrier(&st.surfaces),
        ]);

        // Pass 2: PtDirectTemporalCS
        cmd.SetPipelineState(&st.temporal_pso);
        cmd.Dispatch(temp_groups[0], temp_groups[1], temp_groups[2]);
        cmd.ResourceBarrier(&[resource_uav_barrier(&st.reservoirs)]);

        // Pass 3: PtDirectSpatialShadeCS
        cmd.SetPipelineState(&st.spatial_pso);
        cmd.Dispatch(spat_groups[0], spat_groups[1], spat_groups[2]);

        // Transition outputs back to PIXEL_SHADER_RESOURCE for TL_PS.
        cmd.ResourceBarrier(&[
            transition(
                &st.diffuse_tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            transition(
                &st.specular_tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            ),
            resource_uav_barrier(&st.reservoirs),
            resource_uav_barrier(&st.telemetry),
        ]);
    }

    if need_proj_rb
        && cb.light_count > 0
        && let Some(ref recs) = pl_records
    {
        record_proj_readback(list, h, st, recs, frame);
    }

    if need_env_scale_rb
        && let Some(ref buf) = env_scale_buf
    {
        record_env_scale_readback(list, h, st, buf, frame);
    }

    if want_telemetry {
        record_stats_readback(
            list,
            h,
            st,
            frame,
            dispatch_idx,
            cb.flags,
            cb.sun_t_max_near,
            proj_bound,
            proj_src,
            region_cnt,
            cb.near_mask_local,
        );
    }

    true
}

struct StatsTicket(&'static AtomicU64);

impl StatsTicket {
    fn reserve_with_cap(pending: &'static AtomicU64, cap: u64) -> Option<Self> {
        pending
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < cap).then(|| n + 1)
            })
            .ok()?;
        Some(Self(pending))
    }

    fn reserve(pending: &'static AtomicU64) -> Option<Self> {
        Self::reserve_with_cap(pending, STATS_PENDING_CAP)
    }
}

impl Drop for StatsTicket {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct ProjReadbackSample {
    readback: ID3D12Resource,
    frame: u64,
    bytes: usize,
    count: usize,
    submitted: AtomicBool,
    _ticket: StatsTicket,
}

// SAFETY: D3D12 readback buffers are free-threaded; mapped only in Drop after list completion.
unsafe impl Send for ProjReadbackSample {}

impl Drop for ProjReadbackSample {
    fn drop(&mut self) {
        if !self.submitted.load(Ordering::Acquire) {
            return;
        }
        let range = D3D12_RANGE { Begin: 0, End: self.bytes };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: list completion fence has passed before Drop.
        if unsafe { self.readback.Map(0, Some(&range), Some(&mut ptr)) }.is_err() || ptr.is_null() {
            return;
        }
        // SAFETY: readback buffer is mapped for at least `self.bytes` bytes.
        let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), self.bytes) };
        let keys = extract_proj_keys(slice, self.count);
        // SAFETY: matching Unmap for the Map above.
        unsafe { self.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        let mut cache = PROJ_RB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if self.frame >= cache.frame {
            cache.frame = self.frame;
            cache.keys = keys;
            cache.valid = true;
        }
    }
}

fn record_proj_readback(
    list: &HostList,
    h: &crate::host::Host,
    st: &'static DirectDiHost,
    recs: &RawBufferCapture,
    frame: u64,
) {
    let count = (recs.count.min(PL_RECORDS)) as usize;
    let bytes = count * PL_STRIDE as usize;
    if bytes == 0 || recs.byte_len < bytes as u64 {
        return;
    }
    // SAFETY: `recs.resource` is retained on `list`.
    let width = unsafe { recs.resource.GetDesc().Width };
    if recs.byte_offset.checked_add(bytes as u64).is_none_or(|end| end > width) {
        return;
    }
    let Some(ticket) = StatsTicket::reserve_with_cap(&st.pending_proj_readbacks, PROJ_RB_PENDING_CAP) else {
        return;
    };
    let Some(readback) = h.read_back_buffer(crate::hostmem::Pool::RayTracing, bytes as u64) else {
        return;
    };
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    // SAFETY: `recs.resource` is retained on `list`, range verified against `Width`; `readback` is
    // a READBACK buffer sized `bytes` bytes kept alive by `ProjReadbackSample` until completion.
    unsafe {
        list.list.CopyBufferRegion(&readback, 0, &recs.resource, recs.byte_offset, bytes as u64);
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    let sample = ProjReadbackSample {
        readback,
        frame,
        bytes,
        count,
        submitted: AtomicBool::new(false),
        _ticket: ticket,
    };
    list.defer_host(move || {
        sample.submitted.store(true, Ordering::Release);
    });
}

struct EnvScaleReadbackSample {
    readback: ID3D12Resource,
    frame: u64,
    submitted: AtomicBool,
    _ticket: StatsTicket,
}

// SAFETY: D3D12 readback buffers are free-threaded; mapped only in Drop after list completion.
unsafe impl Send for EnvScaleReadbackSample {}

impl Drop for EnvScaleReadbackSample {
    fn drop(&mut self) {
        if !self.submitted.load(Ordering::Acquire) {
            return;
        }
        let range = D3D12_RANGE { Begin: 0, End: ENV_SCALE_RB_BYTES };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: list completion fence has passed before Drop.
        if unsafe { self.readback.Map(0, Some(&range), Some(&mut ptr)) }.is_err() || ptr.is_null() {
            return;
        }
        // SAFETY: readback buffer is mapped for at least `ENV_SCALE_RB_BYTES` bytes.
        let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), ENV_SCALE_RB_BYTES) };
        let scale = decode_env_scale(slice);
        // SAFETY: matching Unmap for the Map above.
        unsafe { self.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        if let Some(scale) = scale {
            let mut cache = ENV_SCALE_RB_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            if self.frame >= cache.frame {
                cache.frame = self.frame;
                cache.scale = scale;
                cache.valid = true;
            }
        }
    }
}

fn record_env_scale_readback(
    list: &HostList,
    h: &crate::host::Host,
    st: &'static DirectDiHost,
    src: &RawBufferCapture,
    frame: u64,
) {
    let bytes = ENV_SCALE_RB_BYTES as u64;
    if src.byte_len < bytes {
        return;
    }
    // SAFETY: `src.resource` is a live D3D12 resource retained below via `list.keep`.
    let width = unsafe { src.resource.GetDesc().Width };
    if src.byte_offset.checked_add(bytes).is_none_or(|end| end > width) {
        return;
    }
    let Some(ticket) =
        StatsTicket::reserve_with_cap(&st.pending_env_scale_readbacks, ENV_SCALE_RB_PENDING_CAP)
    else {
        return;
    };
    let Some(readback) =
        h.read_back_buffer(crate::hostmem::Pool::RayTracing, ENV_SCALE_RB_ALLOC_BYTES)
    else {
        return;
    };
    list.keep(&src.resource);
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    // SAFETY: `src.resource` is retained on `list`, range verified against `Width`; `readback` is
    // a READBACK buffer sized `ENV_SCALE_RB_ALLOC_BYTES` (>= `bytes`) kept alive until completion.
    unsafe {
        list.list.CopyBufferRegion(&readback, 0, &src.resource, src.byte_offset, bytes);
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    let sample = EnvScaleReadbackSample {
        readback,
        frame,
        submitted: AtomicBool::new(false),
        _ticket: ticket,
    };
    list.defer_host(move || {
        sample.submitted.store(true, Ordering::Release);
    });
}

struct StatsSample {
    readback: ID3D12Resource,
    frame: u64,
    dispatch_idx: u64,
    flags: u32,
    sun_near_r: f32,
    proj_bound: u32,
    proj_src: &'static str,
    region_cnt: u32,
    near_mask_local: u32,
    submitted: AtomicBool,
    _ticket: StatsTicket,
}

// SAFETY: D3D12 readback buffers are free-threaded; mapped only in Drop after list completion.
unsafe impl Send for StatsSample {}

impl Drop for StatsSample {
    fn drop(&mut self) {
        if !self.submitted.load(Ordering::Acquire) {
            return;
        }
        let range = D3D12_RANGE { Begin: 0, End: TELEMETRY_BYTES as usize };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: list completion fence has passed before Drop.
        if unsafe { self.readback.Map(0, Some(&range), Some(&mut ptr)) }.is_err() || ptr.is_null() {
            return;
        }
        let mut bytes = [0u8; TELEMETRY_BYTES as usize];
        // SAFETY: readback buffer is `TELEMETRY_BYTES` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), bytes.as_mut_ptr(), TELEMETRY_BYTES as usize);
            self.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        match Telemetry::decode(&bytes) {
            Ok(tm) => {
                let s = |i| tm.slot(i).unwrap_or(0);
                tracing::info!(
                    frame = self.frame,
                    dispatch = self.dispatch_idx,
                    flags = format_args!("{:#06x}", self.flags),
                    sun_near_r = self.sun_near_r,
                    proj_bound = self.proj_bound,
                    proj_src = self.proj_src,
                    region_cnt = self.region_cnt,
                    near_mask_local = format_args!("{:#04x}", self.near_mask_local),
                    cb_frame = s(TM_FRAME),
                    valid_px = s(TM_VALID_PIXELS),
                    sun_px = s(TM_SUN_PIXELS),
                    sun_near = s(TM_SUN_RAYS_NEAR),
                    sun_far = s(TM_SUN_RAYS_FAR),
                    sun_near_hits = s(TM_SUN_NEAR_HITS),
                    sun_far_hits = s(TM_SUN_FAR_HITS),
                    sun_lit = s(TM_SUN_LIT),
                    local_elig = s(TM_LOCAL_CANDIDATES),
                    local_init = s(TM_LOCAL_INIT_VALID),
                    local_occ = s(TM_LOCAL_INIT_OCCLUDED),
                    temporal_reused = s(TM_TEMPORAL_REUSED),
                    spatial_valid = s(TM_SPATIAL_VALID),
                    shade_rays = s(TM_LOCAL_SHADE_RAYS),
                    shade_lit = s(TM_LOCAL_SHADE_LIT),
                    char_only_skipped = s(TM_CHAR_ONLY_SKIPPED),
                    nan_rejected = s(TM_NAN_REJECTED),
                    "PT_DIRECT_DI stats"
                );
            }
            Err(error) => {
                tracing::warn!(frame = self.frame, dispatch = self.dispatch_idx, %error, "PT_DIRECT_DI stats decode failed");
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_stats_readback(
    list: &HostList,
    h: &crate::host::Host,
    st: &'static DirectDiHost,
    frame: u64,
    dispatch_idx: u64,
    flags: u32,
    sun_near_r: f32,
    proj_bound: u32,
    proj_src: &'static str,
    region_cnt: u32,
    near_mask_local: u32,
) {
    let Some(ticket) = StatsTicket::reserve(&st.pending_readbacks) else {
        return;
    };
    let Some(readback) = h.read_back_buffer(crate::hostmem::Pool::RayTracing, u64::from(TELEMETRY_BYTES)) else {
        return;
    };
    // SAFETY: `st.telemetry` is retained on `list` and in `UNORDERED_ACCESS`.
    unsafe {
        list.list.ResourceBarrier(&[transition(
            &st.telemetry,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.list.CopyBufferRegion(&readback, 0, &st.telemetry, 0, u64::from(TELEMETRY_BYTES));
        list.list.ResourceBarrier(&[transition(
            &st.telemetry,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    let sample = StatsSample {
        readback,
        frame,
        dispatch_idx,
        flags,
        sun_near_r,
        proj_bound,
        proj_src,
        region_cnt,
        near_mask_local,
        submitted: AtomicBool::new(false),
        _ticket: ticket,
    };
    list.defer_host(move || {
        sample.submitted.store(true, Ordering::Release);
    });
}

#[cfg(test)]
mod host_tests {
    use super::*;

    #[test]
    fn embedded_dxil_and_rootsig_blobs_match_spec_pins() {
        assert!(verify_embedded_blob(
            "pt_direct_di_init.dxil",
            init_raw_bytes(),
            INIT_DXIL_BYTES,
            INIT_DXIL_SHA256,
            INIT_DXIL_BLAKE3,
        ).is_some());
        assert!(verify_embedded_blob(
            "pt_direct_di_temporal.dxil",
            temporal_raw_bytes(),
            TEMPORAL_DXIL_BYTES,
            TEMPORAL_DXIL_SHA256,
            TEMPORAL_DXIL_BLAKE3,
        ).is_some());
        assert!(verify_embedded_blob(
            "pt_direct_di_spatial_shade.dxil",
            spatial_shade_raw_bytes(),
            SPATIAL_DXIL_BYTES,
            SPATIAL_DXIL_SHA256,
            SPATIAL_DXIL_BLAKE3,
        ).is_some());
        let rs_b3 = blake3::hash(rootsig_raw_bytes()).to_hex().to_string();
        assert_eq!(
            rs_b3, ROOTSIG_BLAKE3,
            "pt_direct_di_rootsig.bin BLAKE3 pin mismatch"
        );
        assert!(verify_embedded_blob(
            "pt_direct_di_rootsig.bin",
            rootsig_raw_bytes(),
            ROOTSIG_BYTES,
            ROOTSIG_SHA256,
            ROOTSIG_BLAKE3,
        ).is_some());
    }

    #[test]
    fn prev_from_cur_reprojects_moved_camera_point() {
        let cam = CameraCapture {
            cam_a: [0.1, 0.0, 1.0, 0.0],
            cam_b: [0.0, 0.0, 1.0, 0.0],
            cam_c: [0.0, 0.0, 1.0, 0.0],
            world_pos: [0.0, 0.0, 0.0],
            valid: true,
        };
        // Previous camera was at (0,0,0), current camera is at (2,0,0) -> delta = prev - cur = (-2,0,0).
        // A world point (3, 4, 10) has curRel = (1, 4, 10) and prevRel = (3, 4, 10).
        let m = compute_prev_from_cur(&cam, [-2.0, 0.0, 0.0]).unwrap();
        let p = [1.0f32, 4.0, 10.0, 1.0];
        let c: [f32; 3] = std::array::from_fn(|r| {
            m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3] * p[3]
        });
        assert!((c[0] - 3.0).abs() < 1e-5);
        assert!((c[1] - 4.0).abs() < 1e-5);
        assert!((c[2] - 10.0).abs() < 1e-5);
    }

    #[test]
    fn overlay_from_dir_loads_dxbc_and_rejects_invalid() {
        let tmp = std::env::temp_dir().join(format!("larp-direct-di-ov-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let bad = tmp.join("1cd9bc634417a981.pixel.dxil");
        std::fs::write(&bad, b"NOT_DXBC_HEADER_12345678901234567890").unwrap();
        assert!(overlay_from_dir(&tmp, "1cd9bc634417a981").is_none());

        let mut good = vec![0u8; 64];
        good[..4].copy_from_slice(b"DXBC");
        std::fs::write(&bad, &good).unwrap();
        let loaded = overlay_from_dir(&tmp, "1cd9bc634417a981").expect("should load DXBC");
        assert_eq!(loaded.as_ref(), good.as_slice());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn target_hash_classification() {
        for h in TARGET_HASHES {
            assert!(is_target_hash(h));
        }
        assert!(!is_target_hash("deadbeefdeadbeef"));
        assert!(!is_nodir_hash("1cd9bc634417a981"));
        assert!(!is_nodir_hash("01999631eaafe981"));
        assert!(is_nodir_hash("48e74d16cbfa45e3"));
        assert!(is_nodir_hash("e3bcc5316b65b7b0"));
    }

    #[test]
    fn extract_proj_keys_maps_shapes_and_ignores_zero_or_invalid() {
        let mut raw = vec![0u8; (PL_STRIDE as usize) * 4];
        let set = |buf: &mut [u8], idx: usize, kind: u32, proj_id: u32, hi8: u32| {
            let base = idx * PL_STRIDE as usize;
            buf[base + 24..base + 28].copy_from_slice(&(kind << 30).to_le_bytes());
            buf[base + 48..base + 52].copy_from_slice(&((hi8 << 24) | (proj_id & 0x00FF_FFFF)).to_le_bytes());
        };
        set(&mut raw, 0, abi::PL_KIND_POINT, 0x1234, 0xAB);   // point -> shape 2 (Cube)
        set(&mut raw, 1, abi::PL_KIND_SPOT, 0x5678, 0x00);    // spot -> shape 1 (2D)
        set(&mut raw, 2, abi::PL_KIND_CAPSULE, 0x9ABC, 0xFF); // capsule -> shape 2 (Cube)
        set(&mut raw, 3, 3, 0xDEAD, 0x00);                    // kind 3 (rect) -> ignored
        let keys = extract_proj_keys(&raw, 4);
        assert_eq!(keys[0], (2 << 24) | 0x1234);
        assert_eq!(keys[1], (1 << 24) | 0x5678);
        assert_eq!(keys[2], (2 << 24) | 0x9ABC);
        assert_eq!(keys[3], 0);
        assert_eq!(keys[4], 0);
    }

    #[test]
    fn reset_capture_preserves_far_tlas_across_frames() {
        let mut cap = FrameCapture::default();
        cap.frame = 10;
        cap.near_tlas_title = Some(0x1000);
        cap.far_tlas_title = Some(0x2000);
        cap.far_tlas_frame = 10;
        cap.sun_near_radius = Some(250.0);
        reset_capture_for_frame(&mut cap, 11);
        assert_eq!(cap.frame, 11);
        assert_eq!(cap.near_tlas_title, None);
        assert_eq!(cap.sun_near_radius, None);
        assert_eq!(cap.far_tlas_title, Some(0x2000));
        assert_eq!(cap.far_tlas_frame, 10);
    }

    #[test]
    fn decode_env_scale_accepts_non_negative_finite_only() {
        assert_eq!(decode_env_scale(&0.0f32.to_le_bytes()), Some(0.0));
        assert_eq!(decode_env_scale(&37_695.0f32.to_le_bytes()), Some(37_695.0));
        assert_eq!(decode_env_scale(&(-1.0f32).to_le_bytes()), None);
        assert_eq!(decode_env_scale(&f32::NAN.to_le_bytes()), None);
        assert_eq!(decode_env_scale(&f32::INFINITY.to_le_bytes()), None);
        assert_eq!(decode_env_scale(&f32::NEG_INFINITY.to_le_bytes()), None);
        assert_eq!(decode_env_scale(&[0u8; 3]), None);
    }
}
