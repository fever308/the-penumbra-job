//! Opt-in, fail-closed primary local-light counterfactual meter (`u244 space1`).
//!
//! Strictly gated by `LARP_PT_LOCAL_METER=identity|active` and
//! `LARP_PT_LOCAL_METER_DIR=<staged-dir>`. When unset, zero GPU allocations,
//! zero file I/O, zero PSO changes, and zero per-frame work occur.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{HostList, host, transition};

/// Raw UAV register in `space1` (`u244, space1`).
pub(crate) const SLOT: u8 = 244;
/// 128 x 128 tiles of 64 bytes each = 1 MiB.
pub(crate) const TILES_X: usize = 128;
pub(crate) const TILES_Y: usize = 128;
pub(crate) const TILES: usize = TILES_X * TILES_Y;
pub(crate) const ROW_BYTES: usize = 64;
pub(crate) const BYTES: u64 = (TILES * ROW_BYTES) as u64;
/// Distinct packet magic `'LLP1'` (`0x31504c4c`).
pub(crate) const MAGIC: u32 = 0x3150_4C4C;

const DEFAULT_TARGET_FRAME: u64 = 3075;
const PERIODIC_INTERVAL: u64 = 240;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Identity,
    Active,
}

impl Mode {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "identity" => Some(Self::Identity),
            "active" => Some(Self::Active),
            _ => None,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Active => "active",
        }
    }

    /// `observe_local.py` `MODE_CODE` for `combined`: `1` = identity, `0` = active.
    pub(crate) const fn mode_word(self) -> u32 {
        match self {
            Self::Identity => 1,
            Self::Active => 0,
        }
    }
}

struct VariantSpec {
    hash: &'static str,
    pid: u64,
    input_bytes: usize,
    input_sha256: &'static str,
    input_blake3: &'static str,
    identity_bytes: usize,
    identity_sha256: &'static str,
    identity_blake3: &'static str,
    active_bytes: usize,
    active_sha256: &'static str,
    active_blake3: &'static str,
}

impl VariantSpec {
    const fn expected(&self, mode: Mode) -> (usize, &'static str, &'static str) {
        match mode {
            Mode::Identity => (self.identity_bytes, self.identity_sha256, self.identity_blake3),
            Mode::Active => (self.active_bytes, self.active_sha256, self.active_blake3),
        }
    }
}

/// Pinned SHA-256 and BLAKE3 digests for the 4 approved core `TL_PS` variants.
const SPECS: [VariantSpec; 4] = [
    VariantSpec {
        hash: "1cd9bc634417a981",
        pid: 0x1cd9_bc63_4417_a981,
        input_bytes: 56_374,
        input_sha256: "9137ec96e024531e30d822013c77945a316da6f7cb9f5a29ecaf57e410dd8815",
        input_blake3: "03444a5f3d36cdbdfb4024ebc579e1783a10744d51c5387e04c8106c23ed8d3c",
        identity_bytes: 56_862,
        identity_sha256: "e6b90cd383234d291c068edaf58bc9ab0665a7de1d87b9b551fb83ca5aa9821d",
        identity_blake3: "1e789c419b4dee5d9e87c0fe82560275fe55c2585e2f36472d33bc5ac8e69fd4",
        active_bytes: 56_870,
        active_sha256: "919ba94ac28fb9f4fe64313863dccb8c43e88c12af0d9be0f36e7c8e756ec4bc",
        active_blake3: "3fa4f86f1dc14e37ef0ab391ed38f38ef373445946b8d9cd58c68738d910771e",
    },
    VariantSpec {
        hash: "48e74d16cbfa45e3",
        pid: 0x48e7_4d16_cbfa_45e3,
        input_bytes: 48_166,
        input_sha256: "ebbe7949292a127e17b8213289e426fa494127fde0b19ab9216f0ab9c97797f4",
        input_blake3: "87741aac92a2f721842a1f92f072e269ac296fe83126a036bfd804c9846e5cbf",
        identity_bytes: 49_078,
        identity_sha256: "555b0ec4418f251552b713f1742b8758ee44046f481f887172084f5185e1d25b",
        identity_blake3: "1b6845bfb28a6d029c6f84b3158289741d8bc657cbbec0e7a0c9d7bc9b248fb7",
        active_bytes: 49_086,
        active_sha256: "a22ed66e2ca6d9b81f32abe8ab909c2e7b18d535108823f060feb19aa86eeba3",
        active_blake3: "f223355f10310989dee5b94e405d04723cc2f5fda7318999b2b51508dbc191bf",
    },
    VariantSpec {
        hash: "01999631eaafe981",
        pid: 0x0199_9631_eaaf_e981,
        input_bytes: 68_670,
        input_sha256: "3d8564a5b639ab15ff3b919137f63962ef6623062fe16b63a5f3c8db04dae34c",
        input_blake3: "c980869a90a4dd1d3d4012069fa48a4c3c809e6800557a4023eb657dcc2578b2",
        identity_bytes: 69_346,
        identity_sha256: "4ae533b772d9ed1618f3cef01420fa7aff7aa34f0bf66e8bb3893e33656cbb89",
        identity_blake3: "94598da3aedec01d7bb2802811d0900751658a7319ed2e1b271c2ba4b2bc7dd2",
        active_bytes: 69_354,
        active_sha256: "844d4dfa6851bbf5bfeebd8dfee1875b4345d5e90af883f484145d3c59ffe6af",
        active_blake3: "f3b6a618c62f668fb7d0fadf0acb8916f7d7b5ed130cc09f13bb61ec060d89e5",
    },
    VariantSpec {
        hash: "e3bcc5316b65b7b0",
        pid: 0xe3bc_c531_6b65_b7b0,
        input_bytes: 59_646,
        input_sha256: "e57f2026e6e0f5203e670c471e7774eb527064e133f37bc81af2067733291198",
        input_blake3: "f065e29baf72b64b7d834f91f9aa80d8e0fd17799fa05cb41be7a38e19ceb8b4",
        identity_bytes: 60_934,
        identity_sha256: "b771c4c160f665b81947efe6d3a5fa1cf78e9ba9eafe9ae3ba075504f23dd8a4",
        identity_blake3: "8181e10ac79c6adbfe1a357afac1003688c200f1e11266fbc80b21962494d57d",
        active_bytes: 60_942,
        active_sha256: "f262dbf991b6d1e2df9c6c08f6e2a6347040dae18cff8072417db59cdaf2340d",
        active_blake3: "4895fdc4f29441b05224e54372b665df955d2465f81e3a11df8bfedb3aaf5fc9",
    },
];

fn sha256_hex(data: &[u8]) -> String {
    crate::pt_config::hex32(&crate::pt_config::sha256(data))
}

struct Config {
    mode: Mode,
    target_frame: u64,
    blobs: [Arc<[u8]>; 4],
}

fn resolve_staged_file(dir: &Path, mode: Mode, hash: &str) -> PathBuf {
    let direct = dir.join(format!("{hash}.pixel.dxil"));
    if direct.is_file() {
        return direct;
    }
    dir.join(mode.as_str()).join(format!("{hash}.pixel.dxil"))
}

fn load_config_from(mode_raw: Option<&str>, dir: Option<&Path>, frame_raw: Option<&str>, conflict_picture: bool) -> Result<Option<Config>, String> {
    let Some(mode_raw) = mode_raw.filter(|s| !s.trim().is_empty()) else {
        return Ok(None);
    };
    let Some(mode) = Mode::parse(mode_raw) else {
        return Err(format!("invalid LARP_PT_LOCAL_METER={mode_raw:?}; expected \"identity\" or \"active\""));
    };
    if conflict_picture {
        return Err("LARP_PT_LOCAL_METER is mutually exclusive with LARP_PT_PICTURE".to_owned());
    }
    let Some(dir) = dir.filter(|p| !p.as_os_str().is_empty()) else {
        return Err("LARP_PT_LOCAL_METER requires LARP_PT_LOCAL_METER_DIR".to_owned());
    };
    let target_frame = match frame_raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_TARGET_FRAME,
        Some(raw) => raw
            .parse::<u64>()
            .ok()
            .filter(|&f| f <= 200_000)
            .ok_or_else(|| format!("invalid LARP_PT_LOCAL_METER_FRAME={raw:?}"))?,
    };
    let mut blobs: Vec<Arc<[u8]>> = Vec::with_capacity(SPECS.len());
    for spec in &SPECS {
        let path = resolve_staged_file(dir, mode, spec.hash);
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("failed to read staged overlay {}: {e}", path.display()))?;
        let (exp_len, exp_sha, exp_b3) = spec.expected(mode);
        if bytes.len() != exp_len || &bytes[..4] != b"DXBC" {
            return Err(format!(
                "staged overlay {} size/header mismatch (got {} B, expected {} B DXBC)",
                path.display(),
                bytes.len(),
                exp_len
            ));
        }
        let got_sha = sha256_hex(&bytes);
        if got_sha != exp_sha {
            return Err(format!(
                "staged overlay {} SHA-256 mismatch (got {got_sha}, expected {exp_sha})",
                path.display()
            ));
        }
        let got_b3 = blake3::hash(&bytes);
        let exp_b3_hash = blake3::Hash::from_hex(exp_b3).map_err(|e| format!("pinned blake3 error: {e}"))?;
        if got_b3 != exp_b3_hash {
            return Err(format!(
                "staged overlay {} BLAKE3 mismatch (got {}, expected {exp_b3})",
                path.display(),
                got_b3.to_hex()
            ));
        }
        blobs.push(Arc::from(bytes));
    }
    let blobs: [Arc<[u8]>; 4] = blobs
        .try_into()
        .map_err(|_| "internal staged blob count mismatch".to_owned())?;
    Ok(Some(Config { mode, target_frame, blobs }))
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let pt = crate::pt_config::get();
            let d = &pt.diagnostics;
            let mode_raw = d.local_meter.map(|m| match m {
                larp_pt_contract::config::LocalMeterMode::Identity => "identity",
                larp_pt_contract::config::LocalMeterMode::Active => "active",
            });
            let frame_raw = d.local_meter_frame.to_string();
            let conflict_picture = pt.live_window.picture.is_some();
            match load_config_from(mode_raw, d.local_meter_dir.as_deref(), Some(&frame_raw), conflict_picture) {
                Ok(Some(cfg)) => {
                    tracing::info!(
                        mode = cfg.mode.as_str(),
                        mode_word = cfg.mode.mode_word(),
                        target_frame = cfg.target_frame,
                        slot = SLOT,
                        bytes = BYTES,
                        variants = SPECS.len(),
                        "PT_LOCAL_METER armed (all 4 staged DXIL overlays verified)"
                    );
                    Some(cfg)
                }
                Ok(None) => None,
                Err(why) => {
                    tracing::warn!(%why, "PT_LOCAL_METER disabled (fail-closed)");
                    None
                }
            }
        })
        .as_ref()
}

/// Fast-path check: `false` with zero overhead when `LARP_PT_LOCAL_METER` is unset.
#[inline]
pub(crate) fn enabled() -> bool {
    config().is_some()
}

pub(crate) fn mode_name() -> &'static str {
    config().map_or("off", |c| c.mode.as_str())
}

struct MeterBuffer {
    resource: ID3D12Resource,
    zero_upload: ID3D12Resource,
    gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded; GPU VA is immutable for process lifetime.
unsafe impl Send for MeterBuffer {}
unsafe impl Sync for MeterBuffer {}

static METER: OnceLock<Option<MeterBuffer>> = OnceLock::new();
static DUMPED: AtomicBool = AtomicBool::new(false);

fn ensure_meter_buffer() -> Option<&'static MeterBuffer> {
    METER
        .get_or_init(|| {
            let h = host()?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: BYTES,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: committed 1 MiB default-heap buffer in UNORDERED_ACCESS, zeroed on creation by D3D12.
            if let Err(e) = unsafe {
                h.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut res,
                )
            } {
                tracing::warn!(error = %e, bytes = BYTES, "PT_LOCAL_METER: UAV buffer creation failed");
                return None;
            }
            let resource = res?;
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &resource);
            crate::host::note_buffer("PT local meter UAV", &resource, BYTES);
            crate::host::name(&resource, || "PT local meter UAV (u244 space1)".into());
            // SAFETY: live resource.
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            if gpu == 0 || !gpu.is_multiple_of(16) || gpu.checked_add(BYTES).is_none() {
                tracing::warn!(gpu, "PT_LOCAL_METER: invalid UAV GPU VA");
                return None;
            }
            let (zero_upload, data) = h.upload_buffer(crate::hostmem::Pool::RayTracing, BYTES)?;
            if data.is_null() {
                tracing::warn!("PT_LOCAL_METER: zero upload mapping unavailable");
                return None;
            }
            crate::host::name(&zero_upload, || "PT local meter zero source".into());
            // SAFETY: upload_buffer mapped BYTES bytes; unmap before GPU reads.
            unsafe {
                std::ptr::write_bytes(data, 0, BYTES as usize);
                zero_upload.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: BYTES as usize }));
            }
            tracing::info!(bytes = BYTES, slot = SLOT, gpu = format_args!("{gpu:#x}"), "PT_LOCAL_METER buffer ready");
            Some(MeterBuffer { resource, zero_upload, gpu })
        })
        .as_ref()
}

fn live_meter_buffer() -> Option<&'static MeterBuffer> {
    METER.get().and_then(Option::as_ref)
}

/// Validates `original` against the pinned input digest for `hash` and returns the
/// staged overlay DXIL if `PT_LOCAL_METER` is armed and ready.
pub(crate) fn overlay(hash: &str, original: &[u8]) -> Option<Arc<[u8]>> {
    let cfg = config()?;
    let idx = SPECS.iter().position(|s| s.hash == hash)?;
    let spec = &SPECS[idx];
    if original.len() != spec.input_bytes
        || sha256_hex(original) != spec.input_sha256
        || blake3::hash(original) != blake3::Hash::from_hex(spec.input_blake3).ok()?
    {
        tracing::warn!(
            hash,
            got_bytes = original.len(),
            expected_bytes = spec.input_bytes,
            "PT_LOCAL_METER input DXIL digest mismatch; leaving shader unmodified"
        );
        return None;
    }
    ensure_meter_buffer()?;
    Some(cfg.blobs[idx].clone())
}

/// Binds the private 1 MiB UAV onto `list` for an instrumented graphics `TL_PS` draw.
pub(crate) fn bind(list: &HostList) -> Option<u64> {
    let meter = live_meter_buffer()?;
    list.keep(&meter.resource);
    Some(meter.gpu)
}

/// Whether `Host::present` should wait synchronously on `frame`'s copy list to capture
/// and dump the target frame's raw 1 MiB meter buffer immediately.
pub(crate) fn wants_sync_readback(frame: u64) -> bool {
    let Some(cfg) = config() else { return false };
    live_meter_buffer().is_some()
        && cfg.target_frame != 0
        && frame == cfg.target_frame
        && !DUMPED.load(Ordering::Acquire)
}

struct DeferredReadback {
    readback: ID3D12Resource,
    frame: u64,
    mode: Mode,
    dump_file: bool,
    armed: Arc<AtomicBool>,
}

// SAFETY: D3D12 readback buffers are free-threaded; mapped only in Drop after list completion.
unsafe impl Send for DeferredReadback {}

impl Drop for DeferredReadback {
    fn drop(&mut self) {
        if !self.armed.load(Ordering::Acquire) {
            return;
        }
        process_readback(&self.readback, self.frame, self.mode, self.dump_file);
    }
}

pub(crate) enum PresentWork {
    Sync {
        readback: ID3D12Resource,
        frame: u64,
        mode: Mode,
        dump_file: bool,
    },
    Async(Arc<AtomicBool>),
}

// SAFETY: `ID3D12Resource` is free-threaded.
unsafe impl Send for PresentWork {}

impl PresentWork {
    /// Called immediately after the `Host::present` copy list has been submitted (or
    /// waited on synchronously when `flown == 0`).
    pub(crate) fn on_submitted(self, flown: u64) {
        match self {
            Self::Sync { readback, frame, mode, dump_file } => {
                process_readback(&readback, frame, mode, dump_file);
            }
            Self::Async(armed) => {
                if flown != 0 {
                    armed.store(true, Ordering::Release);
                }
            }
        }
    }
}

/// Records the per-frame clear (and optional fenced readback copy) of the 1 MiB `u244`
/// buffer onto `Host::present`'s graphics `copy` list.
pub(crate) fn record_present(
    h: &crate::host::Host,
    copy: &HostList,
    frame: u64,
    sync: bool,
) -> Option<PresentWork> {
    let cfg = config()?;
    let meter = live_meter_buffer()?;
    let dump_file = cfg.target_frame != 0 && frame == cfg.target_frame && !DUMPED.load(Ordering::Acquire);
    let periodic = frame > 0 && frame % PERIODIC_INTERVAL == 0;
    let want_readback = dump_file || periodic;

    copy.keep(&meter.resource);
    copy.keep(&meter.zero_upload);
    copy.note_gpu_work();

    let readback = if want_readback {
        let rb = h.read_back_buffer(crate::hostmem::Pool::RayTracing, BYTES);
        if rb.is_none() {
            tracing::warn!(frame, "PT_LOCAL_METER readback buffer unavailable");
        }
        rb
    } else {
        None
    };

    // SAFETY: `meter.resource` is kept alive by `copy` and stays in UNORDERED_ACCESS
    // across graphics draws; `meter.zero_upload` is permanently GENERIC_READ; `rb`
    // starts in COPY_DEST.
    unsafe {
        if let Some(ref rb) = readback {
            copy.list.ResourceBarrier(&[transition(
                &meter.resource,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            copy.list.CopyBufferRegion(rb, 0, &meter.resource, 0, BYTES);
            copy.list.ResourceBarrier(&[transition(
                &meter.resource,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        } else {
            copy.list.ResourceBarrier(&[transition(
                &meter.resource,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        copy.list.CopyBufferRegion(&meter.resource, 0, &meter.zero_upload, 0, BYTES);
        copy.list.ResourceBarrier(&[transition(
            &meter.resource,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }

    let rb = readback?;
    if sync {
        Some(PresentWork::Sync { readback: rb, frame, mode: cfg.mode, dump_file })
    } else {
        let armed = Arc::new(AtomicBool::new(false));
        let deferred = DeferredReadback {
            readback: rb,
            frame,
            mode: cfg.mode,
            dump_file,
            armed: armed.clone(),
        };
        copy.hold(Box::new(deferred));
        Some(PresentWork::Async(armed))
    }
}

/// Fallback present hook when DLSS Frame Generation returns early from `Host::present`.
pub(crate) fn present_standalone(h: &crate::host::Host, frame: u64) {
    if !enabled() || live_meter_buffer().is_none() {
        return;
    }
    let Ok(list) = h.new_list() else { return };
    let work = record_present(h, &list, frame, true);
    list.close();
    h.execute(&[&list]);
    if let Some(work) = work {
        work.on_submitted(0);
    }
}

/// Signed-magnitude IEEE-754 float32 ULP distance between two finite floats.
pub(crate) fn float_ulp_delta(a: f32, b: f32) -> u32 {
    if a == b {
        return 0; // Treats +0.0 and -0.0 as 0 ULP apart.
    }
    let ordered = |x: f32| -> i64 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            -((bits & 0x7fff_ffff) as i64)
        } else {
            bits as i64
        }
    };
    ordered(a).abs_diff(ordered(b)).min(u64::from(u32::MAX)) as u32
}

#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Summary {
    pub(crate) empty_tiles: u32,
    pub(crate) valid_tiles: u32,
    pub(crate) overdraw_tiles: u32,
    pub(crate) bad_magic: u32,
    pub(crate) bad_mode: u32,
    pub(crate) bad_xy: u32,
    pub(crate) bad_nonfinite: u32,
    pub(crate) bad_pid: u32,
    pub(crate) per_variant: [u32; 4],
    pub(crate) max_ulp_a: u32,
    pub(crate) max_ulp_b: u32,
    pub(crate) nonzero_delta_a: u32,
    pub(crate) nonzero_delta_b: u32,
    pub(crate) sum_y_orig: f64,
    pub(crate) sum_y_no_local: f64,
    pub(crate) sum_y_no_atlas_bypass: f64,
}

impl Summary {
    pub(crate) fn local_share(&self) -> f64 {
        if self.sum_y_orig > 0.0 {
            (self.sum_y_orig - self.sum_y_no_local) / self.sum_y_orig
        } else {
            0.0
        }
    }

    pub(crate) fn atlas_bypass_share(&self) -> f64 {
        if self.sum_y_orig > 0.0 {
            (self.sum_y_orig - self.sum_y_no_atlas_bypass) / self.sum_y_orig
        } else {
            0.0
        }
    }
}

fn linear_luma(rgb: [f32; 3]) -> f64 {
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

/// Decodes a raw 1 MiB `u244 space1` meter buffer into strict validation and luminance stats.
pub(crate) fn decode_buffer(raw: &[u8], expected_mode: Mode) -> Summary {
    let mut s = Summary::default();
    if raw.len() != BYTES as usize {
        return s;
    }
    let expected_word = expected_mode.mode_word();
    for (tile_idx, row) in raw.chunks_exact(ROW_BYTES).enumerate() {
        let mut w = [0u32; 16];
        for (dst, chunk) in w.iter_mut().zip(row.chunks_exact(4)) {
            *dst = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        let count = w[0];
        if count == 0 {
            s.empty_tiles += 1;
            continue;
        }
        if count > 1 {
            s.overdraw_tiles += 1;
            continue;
        }
        if w[1] != MAGIC {
            s.bad_magic += 1;
            continue;
        }
        let pid = u64::from(w[2]) | (u64::from(w[3]) << 32);
        let Some(var_idx) = SPECS.iter().position(|sp| sp.pid == pid) else {
            s.bad_pid += 1;
            continue;
        };
        if w[11] != expected_word {
            s.bad_mode += 1;
            continue;
        }
        let x = w[7] & 0xffff;
        let y = w[7] >> 16;
        let expected_tx = (tile_idx % TILES_X) as u32;
        let expected_ty = (tile_idx / TILES_X) as u32;
        if x >= 4096 || y >= 4096 || (x >> 5) != expected_tx || (y >> 5) != expected_ty {
            s.bad_xy += 1;
            continue;
        }
        let orig = [f32::from_bits(w[4]), f32::from_bits(w[5]), f32::from_bits(w[6])];
        let cfa = [f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10])];
        let cfb = [f32::from_bits(w[12]), f32::from_bits(w[13]), f32::from_bits(w[14])];
        if !orig.into_iter().chain(cfa).chain(cfb).all(f32::is_finite) {
            s.bad_nonfinite += 1;
            continue;
        }
        s.valid_tiles += 1;
        s.per_variant[var_idx] += 1;
        let mut tile_ulp_a = 0u32;
        let mut tile_ulp_b = 0u32;
        for c in 0..3 {
            tile_ulp_a = tile_ulp_a.max(float_ulp_delta(orig[c], cfa[c]));
            tile_ulp_b = tile_ulp_b.max(float_ulp_delta(orig[c], cfb[c]));
        }
        s.max_ulp_a = s.max_ulp_a.max(tile_ulp_a);
        s.max_ulp_b = s.max_ulp_b.max(tile_ulp_b);
        if tile_ulp_a != 0 {
            s.nonzero_delta_a += 1;
        }
        if tile_ulp_b != 0 {
            s.nonzero_delta_b += 1;
        }
        s.sum_y_orig += linear_luma(orig);
        s.sum_y_no_local += linear_luma(cfa);
        s.sum_y_no_atlas_bypass += linear_luma(cfb);
    }
    s
}

fn resolve_output_path_from(
    explicit: Option<&Path>,
    capture: Option<&Path>,
    data_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return Some(p.to_path_buf());
    }
    if let Some(cap) = capture.filter(|p| p.is_dir()) {
        return Some(cap.join("pt-local-meter.bin"));
    }
    if let Some(data) = data_dir
        && data.file_name().and_then(|n| n.to_str()) == Some("data")
        && let Some(parent) = data.parent()
        && parent.is_dir()
    {
        return Some(parent.join("pt-local-meter.bin"));
    }
    None
}

fn write_dump(raw: &[u8]) -> Option<std::io::Result<PathBuf>> {
    let explicit = crate::pt_config::get().diagnostics.local_meter_out.as_deref();
    let capture = std::env::var_os("LARP_CAPTURE").map(PathBuf::from);
    let data = std::env::var_os("LARP_DATA_DIR").map(PathBuf::from);
    let path = resolve_output_path_from(explicit, capture.as_deref(), data.as_deref())?;
    let res = (|| -> std::io::Result<PathBuf> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(&path)?;
        file.write_all(raw)?;
        file.flush()?;
        Ok(path)
    })();
    Some(res)
}

fn process_readback(readback: &ID3D12Resource, frame: u64, mode: Mode, dump_file: bool) {
    let range = D3D12_RANGE { Begin: 0, End: BYTES as usize };
    let mut ptr = std::ptr::null_mut();
    // SAFETY: caller guarantees the GPU copy fence has completed before mapping.
    let map_res = unsafe { readback.Map(0, Some(&range), Some(&mut ptr)) };
    if let Err(e) = map_res {
        tracing::warn!(frame, error = %e, "PT_LOCAL_METER readback map failed");
        return;
    }
    if !ptr.is_null() {
        // SAFETY: mapped readback buffer holds exactly `BYTES` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), BYTES as usize) };
        let s = decode_buffer(bytes, mode);
        let dumped = if dump_file && !DUMPED.swap(true, Ordering::AcqRel) {
            write_dump(bytes)
        } else {
            None
        };
        tracing::info!(
            frame,
            mode = mode.as_str(),
            valid_tiles = s.valid_tiles,
            empty_tiles = s.empty_tiles,
            overdraw_tiles = s.overdraw_tiles,
            bad_magic = s.bad_magic,
            bad_mode = s.bad_mode,
            bad_xy = s.bad_xy,
            bad_nonfinite = s.bad_nonfinite,
            bad_pid = s.bad_pid,
            per_variant = ?s.per_variant,
            max_ulp_a = s.max_ulp_a,
            max_ulp_b = s.max_ulp_b,
            nonzero_delta_a = s.nonzero_delta_a,
            nonzero_delta_b = s.nonzero_delta_b,
            sum_y_orig = format_args!("{:.6}", s.sum_y_orig),
            sum_y_no_local = format_args!("{:.6}", s.sum_y_no_local),
            sum_y_no_atlas_bypass = format_args!("{:.6}", s.sum_y_no_atlas_bypass),
            local_share = format_args!("{:.6}", s.local_share()),
            atlas_bypass_share = format_args!("{:.6}", s.atlas_bypass_share()),
            dumped = ?dumped,
            "PT_LOCAL_METER sample"
        );
    }
    // SAFETY: matched Unmap for the Map above (read-only range).
    unsafe {
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn staged_overlays_verify_fail_closed_and_cross_check_blake3() {
        let Some(staged_env) = std::env::var_os("PT_LOCAL_METER_STAGED_DIR") else {
            return;
        };
        let staged = Path::new(&staged_env);
        if !staged.is_dir() {
            return;
        }
        // Unset mode returns Ok(None) with zero error.
        assert!(load_config_from(None, None, None, false).unwrap().is_none());
        assert!(load_config_from(Some(""), None, None, false).unwrap().is_none());

        // Invalid mode or missing dir or conflict fails closed.
        assert!(load_config_from(Some("bogus"), Some(staged), None, false).is_err());
        assert!(load_config_from(Some("identity"), None, None, false).is_err());
        assert!(load_config_from(Some("identity"), Some(staged), None, true).is_err());
        assert!(load_config_from(Some("active"), Some(staged), Some("9999999"), false).is_err());

        // Both parent staged/ and mode-specific subdirs load and pass pinned SHA-256 + BLAKE3.
        let id_cfg = load_config_from(Some("identity"), Some(staged), Some("3075"), false)
            .unwrap()
            .expect("identity config");
        assert_eq!(id_cfg.mode, Mode::Identity);
        assert_eq!(id_cfg.target_frame, 3075);

        let id_sub = load_config_from(Some("identity"), Some(&staged.join("identity")), None, false)
            .unwrap()
            .expect("identity subdir config");
        assert_eq!(id_sub.mode, Mode::Identity);

        let act_cfg = load_config_from(Some("active"), Some(staged), Some("3075"), false)
            .unwrap()
            .expect("active config");
        assert_eq!(act_cfg.mode, Mode::Active);

        // Cross-mode dir mismatch MUST fail closed on pinned SHA-256/BLAKE3!
        assert!(load_config_from(Some("active"), Some(&staged.join("identity")), None, false).is_err());
        assert!(load_config_from(Some("identity"), Some(&staged.join("active")), None, false).is_err());
    }

    fn write_row(
        buf: &mut [u8],
        tx: usize,
        ty: usize,
        count: u32,
        magic: u32,
        pid: u64,
        orig: [f32; 3],
        xy: (u32, u32),
        cfa: [f32; 3],
        mode_word: u32,
        cfb: [f32; 3],
        scramble: u32,
    ) {
        let tile = ty * TILES_X + tx;
        let words: [u32; 16] = [
            count,
            magic,
            pid as u32,
            (pid >> 32) as u32,
            orig[0].to_bits(),
            orig[1].to_bits(),
            orig[2].to_bits(),
            (xy.1 << 16) | xy.0,
            cfa[0].to_bits(),
            cfa[1].to_bits(),
            cfa[2].to_bits(),
            mode_word,
            cfb[0].to_bits(),
            cfb[1].to_bits(),
            cfb[2].to_bits(),
            scramble,
        ];
        let base = tile * ROW_BYTES;
        for (i, w) in words.into_iter().enumerate() {
            buf[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    #[test]
    fn decoder_enforces_identity_zero_ulp_and_computes_active_shares() {
        let mut buf = vec![0u8; BYTES as usize];
        // Valid identity row on tile (2, 3) -> pixel (69, 100)
        write_row(
            &mut buf,
            2,
            3,
            1,
            MAGIC,
            SPECS[0].pid,
            [0.5, 1.0, 0.25],
            (69, 100),
            [0.5, 1.0, 0.25],
            1,
            [0.5, 1.0, 0.25],
            0xdead_beef,
        );
        // Overdraw row (atomic_count == 2) -> rejected as overdraw
        write_row(
            &mut buf,
            4,
            1,
            2,
            MAGIC,
            SPECS[1].pid,
            [1.0, 1.0, 1.0],
            (130, 35),
            [1.0, 1.0, 1.0],
            1,
            [1.0, 1.0, 1.0],
            0,
        );
        // Bad magic row
        write_row(
            &mut buf,
            5,
            1,
            1,
            0x3154_4d4c,
            SPECS[0].pid,
            [1.0, 1.0, 1.0],
            (165, 35),
            [1.0, 1.0, 1.0],
            1,
            [1.0, 1.0, 1.0],
            0,
        );
        // Out-of-tile xy row
        write_row(
            &mut buf,
            6,
            1,
            1,
            MAGIC,
            SPECS[2].pid,
            [1.0, 1.0, 1.0],
            (0, 0),
            [1.0, 1.0, 1.0],
            1,
            [1.0, 1.0, 1.0],
            0,
        );
        // Non-finite row
        write_row(
            &mut buf,
            7,
            1,
            1,
            MAGIC,
            SPECS[3].pid,
            [f32::NAN, 1.0, 1.0],
            (225, 35),
            [1.0, 1.0, 1.0],
            1,
            [1.0, 1.0, 1.0],
            0,
        );

        let s = decode_buffer(&buf, Mode::Identity);
        assert_eq!(s.valid_tiles, 1);
        assert_eq!(s.overdraw_tiles, 1);
        assert_eq!(s.bad_magic, 1);
        assert_eq!(s.bad_xy, 1);
        assert_eq!(s.bad_nonfinite, 1);
        assert_eq!(s.empty_tiles, (TILES - 5) as u32);
        assert_eq!(s.per_variant, [1, 0, 0, 0]);
        assert_eq!(s.max_ulp_a, 0);
        assert_eq!(s.max_ulp_b, 0);
        assert_eq!(s.nonzero_delta_a, 0);
        assert_eq!(s.nonzero_delta_b, 0);

        // Active buffer test: orig = 1.0 grey, no_local = 0.6 grey, no_atlas_bypass = 0.8 grey
        let mut active = vec![0u8; BYTES as usize];
        write_row(
            &mut active,
            1,
            1,
            1,
            MAGIC,
            SPECS[1].pid,
            [1.0, 1.0, 1.0],
            (33, 34),
            [0.6, 0.6, 0.6],
            0,
            [0.8, 0.8, 0.8],
            1234,
        );
        let sa = decode_buffer(&active, Mode::Active);
        assert_eq!(sa.valid_tiles, 1);
        assert_eq!(sa.per_variant, [0, 1, 0, 0]);
        assert!(sa.max_ulp_a > 0 && sa.max_ulp_b > 0);
        assert!((sa.local_share() - 0.4).abs() < 1e-6);
        assert!((sa.atlas_bypass_share() - 0.2).abs() < 1e-6);
    }

    #[test]
    fn ulp_distance_handles_zero_and_adjacent_floats() {
        assert_eq!(float_ulp_delta(0.0, -0.0), 0);
        assert_eq!(float_ulp_delta(1.0, 1.0), 0);
        assert_eq!(float_ulp_delta(1.0, f32::from_bits(1.0f32.to_bits() + 1)), 1);
        assert_eq!(float_ulp_delta(-1.0, f32::from_bits((-1.0f32).to_bits() + 1)), 1);
    }

    #[test]
    fn output_path_prefers_explicit_then_capture_then_data_parent() {
        let explicit = Path::new(r"C:\tmp\custom.bin");
        assert_eq!(
            resolve_output_path_from(Some(explicit), None, None).as_deref(),
            Some(explicit)
        );
        assert_eq!(resolve_output_path_from(None, None, None), None);
    }
}
