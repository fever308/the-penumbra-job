//! Live SHaRC (Spatial Hash Radiance Cache) host compute passes and telemetry
//! for both v1 (`splitreplaywsharc` / `splitreplaywsharcmeter`) and v2 emissive
//! (`splitreplaywemissive` / `splitreplaywemissivemeter` / `splitreplaywemissivenee`
//! / `splitreplaywemissiveneemeter`) profiles.
//!
//! v1 layout inside `u247` (`PtMaterial`) immediately after `SPLIT_BYTES` (`0x1404_0600`):
//! - `[0x1404_0600..0x1404_0700)` stats & control header (256 B, 64 x u32)
//! - `[0x1404_0700..0x1444_0700)` sample ring (4 MiB, 131,072 x 32 B)
//! - `[0x1444_0700..0x14C4_0700)` hash keys (8 MiB, 1,048,576 x u64)
//! - `[0x14C4_0700..0x15C4_0700)` accumulators (16 MiB, 1,048,576 x u32x4)
//! - `[0x15C4_0700..0x1644_0700)` resolved RGB9E5 + meta (8 MiB, 1,048,576 x 8 B)
//!
//! v2 layout inside `u247` (`PtMaterial`) immediately after `SPLIT_BYTES` (`0x1404_0600`):
//! - `[0x1404_0600..0x1404_0800)` stats & camera/exposure header (512 B, 128 x u32)
//! - `[0x1404_0800..0x1504_0800)` widened sample ring (16 MiB, 524,288 x 32 B)
//! - `[0x1504_0800..0x1584_0800)` hash keys (8 MiB, 1,048,576 x u64)
//! - `[0x1584_0800..0x1684_0800)` accumulators (16 MiB, 1,048,576 x u32x4)
//! - `[0x1684_0800..0x1704_0800)` resolved RGB9E5 + meta (8 MiB, 1,048,576 x 8 B)
//! - `[0x1704_0800..0x1704_8800)` compacted emissive NEE table (32 KiB, 1,024 x 32 B)
//! - `[0x1704_8800..0x1704_9800)` analytic `plRecords` dedup table (4 KiB, 248 x 16 B + 128 B pad)
//!
//! v2 frame schedule (race-free):
//! 1. Opaque G (`2dc364df`) & SSS G (`940c2635`) run with `hmArgs.y |= 0x4000u`
//!    (Stage 1) or `|= 0x6000u` (Stage 2 NEE): read-only `SharcQuery` + `EmissiveNEE`,
//!    append-only bounce samples to the 524K ring, and 512 B header camera/exposure publish.
//! 2. `H` (`34fb51b8`) -> deferred `TL_PS` -> `e6d8226a` (`CS_CacheScreenSpaceRadiance`).
//! 3. Immediately AFTER `e6d8226a`:
//!    `UAVBarrier(u247)` -> `SharcUpdateCS(8192, 1, 1)` -> `UAVBarrier(u247)` ->
//!    `SharcScreenSplatCS(w/16, h/16, 1)` -> `UAVBarrier(u247)` ->
//!    `SharcResolveCS(16384, 1, 1)` -> `UAVBarrier(u247)`.
//!    Caller calls `self.after_foreign(list)` because `SharcScreenSplatCS` binds its
//!    private shader-visible SRV descriptor heap.
//! 4. Fallback if `e6d8226a` does not fire on a frame (menu/loading): before the next
//!    frame's G or H, `dispatch_v2_fallback` runs `SharcUpdateCS` + `SharcResolveCS`
//!    without `SharcScreenSplatCS` and caller calls `self.host_compute_lost()`.

use std::sync::atomic::AtomicBool;

use super::*;

pub(crate) const SHARC_ARM_BIT: u32 = 1 << larp_pt_contract::layout::SHARC_ARM_BIT;
pub(crate) const SHARC_EMISSIVE_NEE_BIT: u32 = 1 << larp_pt_contract::layout::SHARC_EMISSIVE_NEE_BIT;
pub(crate) const SHARC_NO_PROBE_FALLBACK_BIT: u32 =
    1 << larp_pt_contract::layout::NO_PROBE_FALLBACK_BIT;

// ---- v1 memory layout ----
pub(super) const SHARC_STATS_OFFSET: u64 = 0x1404_0600;
pub(super) const SHARC_STATS_BYTES: u64 = 256;
pub(super) const SHARC_RING_OFFSET: u64 = 0x1404_0700;
pub(super) const SHARC_RING_CAPACITY: u32 = 131_072;
pub(super) const SHARC_RING_BYTES: u64 = (SHARC_RING_CAPACITY as u64) * 32;
pub(super) const SHARC_KEYS_OFFSET: u64 = 0x1444_0700;
pub(super) const SHARC_CAPACITY: u32 = 1_048_576;
pub(super) const SHARC_KEYS_BYTES: u64 = (SHARC_CAPACITY as u64) * 8;
pub(super) const SHARC_ACCUM_OFFSET: u64 = 0x14C4_0700;
pub(super) const SHARC_ACCUM_BYTES: u64 = (SHARC_CAPACITY as u64) * 16;
pub(super) const SHARC_RESOLVED_OFFSET: u64 = 0x15C4_0700;
pub(super) const SHARC_RESOLVED_BYTES: u64 = (SHARC_CAPACITY as u64) * 8;
pub(super) const SHARC_TOTAL_BYTES: u64 = 0x1644_0700;
pub(super) const SHARC_DELTA_BYTES: u64 = SHARC_TOTAL_BYTES - SHARC_STATS_OFFSET;

// ---- v2 memory layout ----
pub(super) const SHARC_V2_STATS_OFFSET: u64 = 0x1404_0600;
pub(super) const SHARC_V2_STATS_BYTES: u64 = 512;
pub(super) const SHARC_V2_RING_OFFSET: u64 = 0x1404_0800;
pub(super) const SHARC_V2_RING_CAPACITY: u32 = 524_288;
pub(super) const SHARC_V2_RING_BYTES: u64 = (SHARC_V2_RING_CAPACITY as u64) * 32;
pub(super) const SHARC_V2_KEYS_OFFSET: u64 = 0x1504_0800;
pub(super) const SHARC_V2_KEYS_BYTES: u64 = (SHARC_CAPACITY as u64) * 8;
pub(super) const SHARC_V2_ACCUM_OFFSET: u64 = 0x1584_0800;
pub(super) const SHARC_V2_ACCUM_BYTES: u64 = (SHARC_CAPACITY as u64) * 16;
pub(super) const SHARC_V2_RESOLVED_OFFSET: u64 = 0x1684_0800;
pub(super) const SHARC_V2_RESOLVED_BYTES: u64 = (SHARC_CAPACITY as u64) * 8;
pub(super) const SHARC_V2_EMISSIVE_TABLE_OFFSET: u64 = 0x1704_0800;
pub(super) const SHARC_V2_EMISSIVE_TABLE_CAP: u32 = 1024;
pub(super) const SHARC_V2_EMISSIVE_TABLE_BYTES: u64 = (SHARC_V2_EMISSIVE_TABLE_CAP as u64) * 32;
pub(super) const SHARC_V2_PL_TABLE_OFFSET: u64 = 0x1704_8800;
pub(super) const SHARC_V2_PL_TABLE_BYTES: u64 = 4096;
pub(super) const SHARC_V2_TOTAL_BYTES: u64 = 0x1704_9800;
pub(super) const SHARC_V2_DELTA_BYTES: u64 = SHARC_V2_TOTAL_BYTES - SHARC_V2_STATS_OFFSET;

#[allow(dead_code)]
const SHARC_MAGIC: u32 = 0x5348_5243;
const SHARC_BASE_VOXEL_SIZE: f32 = 0.125;
const SHARC_LEVEL_SCALE: f32 = 0.25;
const SHARC_MAX_ACCUM_FRAMES: u32 = 16;
const SHARC_MAX_STALE_FRAMES: u32 = 16;

const SHARC_CB_CLEAR_ALL: u32 = 0x4;
const SHARC_CB_DEDUP_PL_LIGHTS: u32 = 0x8;
const SHARC_CB_PL_CAPSULE_DEDUP: u32 = 0x10;
const SHARC_SPLAT_DISABLE: u32 = 0x1;
const SHARC_SPLAT_TRUE_EMISSIVE: u32 = 0x10;
const SHARC_SPLAT_HYBRID_EMISSIVE: u32 = 0x20;
const SHARC_SPLAT_FWD_NEEDS_SUN_BOUND: u32 = 0x40;
const SHARC_V2_EMISSIVE_MIN_DISP_LUMA: f32 = 0.08;
const SHARC_SPLAT_EMISSIVE_THRESHOLD: f32 = 1.5;
const SHARC_SPLAT_MAX_DISP_LUMA: f32 = 32.0;
const SHARC_SPLAT_MIN_ROUGHNESS: f32 = 0.35;
const SHARC_SPLAT_GLINT_MAX_ROUGHNESS: f32 = 0.20;
const SHARC_SPLAT_SMOOTH_EM_MIN_MAXC: f32 = 6.0;
const SHARC_SPLAT_SMOOTH_EM_MIN_SAT: f32 = 0.75;
const CAMERA_CUT_METERS: f32 = 20.0;

const UPDATE_GROUPS: u32 = 2048;
const UPDATE_V2_GROUPS: u32 = 8192;
const RESOLVE_GROUPS: u32 = 16_384;

const CB_SLOTS: usize = 64;
const CB_V2_SLOTS: usize = 128;
const CB_STRIDE: usize = 256;
const CB_RING_BYTES: u64 = (CB_SLOTS * CB_STRIDE) as u64;
const CB_V2_RING_BYTES: u64 = (CB_V2_SLOTS * CB_STRIDE) as u64;

const SPLAT_SLOTS: usize = 64;
const SPLAT_SRVS_PER_SLOT: u32 = 6;
const SPLAT_HEAP_DESCRIPTORS: u32 = (SPLAT_SLOTS as u32) * SPLAT_SRVS_PER_SLOT;

const STATS_INTERVAL: u64 = 240;
const STATS_V2_INTERVAL: u64 = 60;
const STATS_PENDING_CAP: u64 = 4;

// v1 layout asserts
const _: () = assert!(SHARC_STATS_OFFSET == pt_near::SPLIT_BYTES);
const _: () = assert!(SHARC_STATS_OFFSET + SHARC_STATS_BYTES == SHARC_RING_OFFSET);
const _: () = assert!(SHARC_RING_OFFSET + SHARC_RING_BYTES == SHARC_KEYS_OFFSET);
const _: () = assert!(SHARC_KEYS_OFFSET + SHARC_KEYS_BYTES == SHARC_ACCUM_OFFSET);
const _: () = assert!(SHARC_ACCUM_OFFSET + SHARC_ACCUM_BYTES == SHARC_RESOLVED_OFFSET);
const _: () = assert!(SHARC_RESOLVED_OFFSET + SHARC_RESOLVED_BYTES == SHARC_TOTAL_BYTES);
const _: () = assert!(SHARC_TOTAL_BYTES == 373_556_992);
const _: () = assert!(SHARC_TOTAL_BYTES == larp_pt_contract::layout::SHARC_V1_TOTAL_BYTES);
const _: () = assert!(SHARC_DELTA_BYTES == 37_748_992);
const _: () = assert!(SHARC_TOTAL_BYTES < u32::MAX as u64);
const _: () = assert!(SHARC_STATS_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_RING_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_KEYS_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_ACCUM_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_RESOLVED_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_TOTAL_BYTES.is_multiple_of(256));
const _: () = assert!(UPDATE_GROUPS * 64 == SHARC_RING_CAPACITY);
const _: () = assert!(RESOLVE_GROUPS * 64 == SHARC_CAPACITY);

// v2 layout asserts
const _: () = assert!(SHARC_V2_STATS_OFFSET == pt_near::SPLIT_BYTES);
const _: () = assert!(SHARC_V2_STATS_OFFSET + SHARC_V2_STATS_BYTES == SHARC_V2_RING_OFFSET);
const _: () = assert!(SHARC_V2_RING_OFFSET + SHARC_V2_RING_BYTES == SHARC_V2_KEYS_OFFSET);
const _: () = assert!(SHARC_V2_KEYS_OFFSET + SHARC_V2_KEYS_BYTES == SHARC_V2_ACCUM_OFFSET);
const _: () = assert!(SHARC_V2_ACCUM_OFFSET + SHARC_V2_ACCUM_BYTES == SHARC_V2_RESOLVED_OFFSET);
const _: () = assert!(
    SHARC_V2_RESOLVED_OFFSET + SHARC_V2_RESOLVED_BYTES == SHARC_V2_EMISSIVE_TABLE_OFFSET
);
const _: () = assert!(
    SHARC_V2_EMISSIVE_TABLE_OFFSET + SHARC_V2_EMISSIVE_TABLE_BYTES == SHARC_V2_PL_TABLE_OFFSET
);
const _: () = assert!(
    SHARC_V2_PL_TABLE_OFFSET + SHARC_V2_PL_TABLE_BYTES == SHARC_V2_TOTAL_BYTES
);
const _: () = assert!(SHARC_V2_TOTAL_BYTES == 386_177_024);
const _: () = assert!(SHARC_V2_TOTAL_BYTES == larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES);
const _: () = assert!(SHARC_V2_DELTA_BYTES == 50_369_024);
const _: () = assert!(SHARC_V2_TOTAL_BYTES < u32::MAX as u64);
const _: () = assert!(SHARC_V2_STATS_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_V2_RING_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_V2_KEYS_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_V2_ACCUM_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_V2_RESOLVED_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_V2_EMISSIVE_TABLE_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_V2_PL_TABLE_OFFSET.is_multiple_of(256));
const _: () = assert!(SHARC_V2_TOTAL_BYTES.is_multiple_of(256));
const _: () = assert!(UPDATE_V2_GROUPS * 64 == SHARC_V2_RING_CAPACITY);
const _: () = assert!(SPLAT_HEAP_DESCRIPTORS == 384);

/// Host-side v1 `cbuffer SharcCB : register(b0, space0)` matching `host_sharc_spec.json`
/// and `sharc_update_resolve.hlsl` byte-for-byte (80 bytes, uploaded into 256-byte slots).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct SharcCB {
    stats_offset: u32,          // +0x00
    ring_offset: u32,           // +0x04
    ring_capacity: u32,         // +0x08
    keys_offset: u32,           // +0x0C
    accum_offset: u32,          // +0x10
    resolved_offset: u32,       // +0x14
    capacity: u32,              // +0x18
    flags: u32,                 // +0x1C (0 => auto camera & exposure-adaptive fpScale from G header)
    base_voxel_size: f32,       // +0x20
    level_scale: f32,           // +0x24
    fp_scale: f32,              // +0x28
    max_accum_frames: u32,      // +0x2C
    camera_world_pos: [f32; 3], // +0x30..+0x3C
    max_stale_frames: u32,      // +0x3C
    epoch: u32,                 // +0x40
    _pad: [u32; 3],             // +0x44..+0x50
}

const _: () = assert!(std::mem::size_of::<SharcCB>() == 80);
const _: () = assert!(std::mem::size_of::<SharcCB>() <= CB_STRIDE);

impl SharcCB {
    fn for_epoch(epoch: u32) -> Self {
        Self {
            stats_offset: SHARC_STATS_OFFSET as u32,
            ring_offset: SHARC_RING_OFFSET as u32,
            ring_capacity: SHARC_RING_CAPACITY,
            keys_offset: SHARC_KEYS_OFFSET as u32,
            accum_offset: SHARC_ACCUM_OFFSET as u32,
            resolved_offset: SHARC_RESOLVED_OFFSET as u32,
            capacity: SHARC_CAPACITY,
            flags: 0,
            base_voxel_size: SHARC_BASE_VOXEL_SIZE,
            level_scale: SHARC_LEVEL_SCALE,
            fp_scale: 0.0,
            max_accum_frames: SHARC_MAX_ACCUM_FRAMES,
            camera_world_pos: [0.0, 0.0, 0.0],
            max_stale_frames: SHARC_MAX_STALE_FRAMES,
            epoch,
            _pad: [0, 0, 0],
        }
    }

    fn to_bytes(self) -> [u8; 80] {
        let words: [u32; 20] = [
            self.stats_offset,
            self.ring_offset,
            self.ring_capacity,
            self.keys_offset,
            self.accum_offset,
            self.resolved_offset,
            self.capacity,
            self.flags,
            self.base_voxel_size.to_bits(),
            self.level_scale.to_bits(),
            self.fp_scale.to_bits(),
            self.max_accum_frames,
            self.camera_world_pos[0].to_bits(),
            self.camera_world_pos[1].to_bits(),
            self.camera_world_pos[2].to_bits(),
            self.max_stale_frames,
            self.epoch,
            self._pad[0],
            self._pad[1],
            self._pad[2],
        ];
        let mut out = [0u8; 80];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Host-side v2/v3 `cbuffer SharcV2CB : register(b0, space0)` matching `host_emissive_spec.json`
/// and `host_emissive_v3_spec.json` (`update_resolve_cbv_b0_layout`) byte-for-byte (96 bytes,
/// uploaded into 256-byte slots).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct SharcV2CB {
    stats_offset: u32,          // +0x00
    ring_offset: u32,           // +0x04
    ring_capacity: u32,         // +0x08
    keys_offset: u32,           // +0x0C
    accum_offset: u32,          // +0x10
    resolved_offset: u32,       // +0x14
    capacity: u32,              // +0x18
    flags: u32,                 // +0x1C (bit0=useHostCam, bit1=useHostFpScale, bit2=clearAll, bit3=dedupPlLights, v3: bit4=plCapsuleDedup, bit5=legacyDispThresholds, bit6=noWaveEarlyOut)
    base_voxel_size: f32,       // +0x20
    level_scale: f32,           // +0x24
    fp_scale: f32,              // +0x28
    max_accum_frames: u32,      // +0x2C
    camera_world_pos: [f32; 3], // +0x30..+0x3C
    max_stale_frames: u32,      // +0x3C
    epoch: u32,                 // +0x40
    emissive_table_offset: u32, // +0x44
    emissive_table_cap: u32,    // +0x48
    emissive_min_disp_luma: f32, // +0x4C (v3: NEE enter threshold at ref exposure 0.10)
    pl_table_offset: u32,       // +0x50
    _pad: [u32; 3],             // +0x54 (v3: emissiveKeepRef, 0=default 0.05), +0x58..+0x60 pad
}

const _: () = assert!(std::mem::size_of::<SharcV2CB>() == 96);
const _: () = assert!(std::mem::size_of::<SharcV2CB>() <= CB_STRIDE);

impl SharcV2CB {
    fn for_epoch(epoch: u32, flags: u32) -> Self {
        Self {
            stats_offset: SHARC_V2_STATS_OFFSET as u32,
            ring_offset: SHARC_V2_RING_OFFSET as u32,
            ring_capacity: SHARC_V2_RING_CAPACITY,
            keys_offset: SHARC_V2_KEYS_OFFSET as u32,
            accum_offset: SHARC_V2_ACCUM_OFFSET as u32,
            resolved_offset: SHARC_V2_RESOLVED_OFFSET as u32,
            capacity: SHARC_CAPACITY,
            flags,
            base_voxel_size: SHARC_BASE_VOXEL_SIZE,
            level_scale: SHARC_LEVEL_SCALE,
            fp_scale: 0.0,
            max_accum_frames: SHARC_MAX_ACCUM_FRAMES,
            camera_world_pos: [0.0, 0.0, 0.0],
            max_stale_frames: SHARC_MAX_STALE_FRAMES,
            epoch,
            emissive_table_offset: SHARC_V2_EMISSIVE_TABLE_OFFSET as u32,
            emissive_table_cap: SHARC_V2_EMISSIVE_TABLE_CAP,
            emissive_min_disp_luma: SHARC_V2_EMISSIVE_MIN_DISP_LUMA,
            pl_table_offset: SHARC_V2_PL_TABLE_OFFSET as u32,
            _pad: [0; 3],
        }
    }

    fn to_bytes(self) -> [u8; 96] {
        let words: [u32; 24] = [
            self.stats_offset,
            self.ring_offset,
            self.ring_capacity,
            self.keys_offset,
            self.accum_offset,
            self.resolved_offset,
            self.capacity,
            self.flags,
            self.base_voxel_size.to_bits(),
            self.level_scale.to_bits(),
            self.fp_scale.to_bits(),
            self.max_accum_frames,
            self.camera_world_pos[0].to_bits(),
            self.camera_world_pos[1].to_bits(),
            self.camera_world_pos[2].to_bits(),
            self.max_stale_frames,
            self.epoch,
            self.emissive_table_offset,
            self.emissive_table_cap,
            self.emissive_min_disp_luma.to_bits(),
            self.pl_table_offset,
            self._pad[0],
            self._pad[1],
            self._pad[2],
        ];
        let mut out = [0u8; 96];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Host-side v2/v3 `cbuffer SharcSplatCB : register(b0, space0)` matching `host_emissive_spec.json`
/// and `host_emissive_v3_spec.json` (`screen_splat_cbv_b0_layout`) byte-for-byte (96 bytes,
/// uploaded into 256-byte slots).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct SharcSplatCB {
    stats_offset: u32,        // +0x00
    keys_offset: u32,         // +0x04
    accum_offset: u32,        // +0x08
    resolved_offset: u32,     // +0x0C
    capacity: u32,            // +0x10
    flags: u32,               // +0x14 (bit0=disable, bit1=emissiveOnly, bit2=useExpTex, bit3=noSpecGuard, bit4=trueEmissive, v3: bit5=hybridEmissive, bit6=fwdNeedsSunBound)
    base_voxel_size: f32,     // +0x18
    level_scale: f32,         // +0x1C
    emissive_threshold: f32,  // +0x20
    max_splat_disp_luma: f32, // +0x24
    min_roughness: f32,       // +0x28
    glint_max_roughness: f32, // +0x2C
    smooth_em_min_maxc: f32,  // +0x30
    smooth_em_min_sat: f32,   // +0x34
    fp_scale: f32,            // +0x38
    epoch: u32,               // +0x3C (0 = accept latest G-published header)
    _pad: [u32; 8],           // +0x40..+0x54 (v3 hybrid defaults when 0), +0x54..+0x60 pad
}

const _: () = assert!(std::mem::size_of::<SharcSplatCB>() == 96);
const _: () = assert!(std::mem::size_of::<SharcSplatCB>() <= CB_STRIDE);

impl SharcSplatCB {
    fn new(flags: u32) -> Self {
        Self {
            stats_offset: SHARC_V2_STATS_OFFSET as u32,
            keys_offset: SHARC_V2_KEYS_OFFSET as u32,
            accum_offset: SHARC_V2_ACCUM_OFFSET as u32,
            resolved_offset: SHARC_V2_RESOLVED_OFFSET as u32,
            capacity: SHARC_CAPACITY,
            flags,
            base_voxel_size: SHARC_BASE_VOXEL_SIZE,
            level_scale: SHARC_LEVEL_SCALE,
            emissive_threshold: SHARC_SPLAT_EMISSIVE_THRESHOLD,
            max_splat_disp_luma: SHARC_SPLAT_MAX_DISP_LUMA,
            min_roughness: SHARC_SPLAT_MIN_ROUGHNESS,
            glint_max_roughness: SHARC_SPLAT_GLINT_MAX_ROUGHNESS,
            smooth_em_min_maxc: SHARC_SPLAT_SMOOTH_EM_MIN_MAXC,
            smooth_em_min_sat: SHARC_SPLAT_SMOOTH_EM_MIN_SAT,
            fp_scale: 0.0,
            epoch: 0,
            _pad: [0; 8],
        }
    }

    fn to_bytes(self) -> [u8; 96] {
        let words: [u32; 24] = [
            self.stats_offset,
            self.keys_offset,
            self.accum_offset,
            self.resolved_offset,
            self.capacity,
            self.flags,
            self.base_voxel_size.to_bits(),
            self.level_scale.to_bits(),
            self.emissive_threshold.to_bits(),
            self.max_splat_disp_luma.to_bits(),
            self.min_roughness.to_bits(),
            self.glint_max_roughness.to_bits(),
            self.smooth_em_min_maxc.to_bits(),
            self.smooth_em_min_sat.to_bits(),
            self.fp_scale.to_bits(),
            self.epoch,
            self._pad[0],
            self._pad[1],
            self._pad[2],
            self._pad[3],
            self._pad[4],
            self._pad[5],
            self._pad[6],
            self._pad[7],
        ];
        let mut out = [0u8; 96];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

fn splat_flags_env() -> u32 {
    crate::pt_config::get().sharc.splat_flags
}

fn dedup_pl_enabled() -> bool {
    crate::pt_config::get().sharc.dedup_pl_enabled()
}

fn true_emissive_enabled() -> bool {
    crate::pt_config::get().emissive.true_emissive.is_on()
}

fn hybrid_emissive_enabled() -> bool {
    crate::pt_config::get().emissive.hybrid_enabled()
}

fn effective_splat_flags(
    env_flags: u32,
    true_emissive: bool,
    v3: bool,
    hybrid_emissive: bool,
) -> u32 {
    if !true_emissive {
        return env_flags;
    }
    let extra = if v3 && hybrid_emissive {
        SHARC_SPLAT_TRUE_EMISSIVE | SHARC_SPLAT_HYBRID_EMISSIVE | SHARC_SPLAT_FWD_NEEDS_SUN_BOUND
    } else {
        SHARC_SPLAT_TRUE_EMISSIVE
    };
    env_flags | extra
}

fn effective_v2_cb_flags(clear_all: bool, dedup_pl: bool, v3: bool) -> u32 {
    (if clear_all { SHARC_CB_CLEAR_ALL } else { 0 })
        | (if dedup_pl {
            SHARC_CB_DEDUP_PL_LIGHTS | if v3 { SHARC_CB_PL_CAPSULE_DEDUP } else { 0 }
        } else {
            0
        })
}

fn gbuf_dump_target() -> Option<u64> {
    crate::pt_config::get().diagnostics.dump_gbuf
}

#[inline]
fn gbuf_dump_enabled() -> bool {
    gbuf_dump_target().is_some()
}

pub(crate) fn update_v1_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_update.dxil")
}

pub(crate) fn resolve_v1_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_resolve.dxil")
}

pub(crate) fn screen_splat_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_screen_splat.dxil")
}

pub(crate) fn update_v2_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_update_v2.dxil")
}

pub(crate) fn resolve_v2_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_resolve_v2.dxil")
}

pub(crate) fn screen_splat_v3_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_screen_splat_v3.dxil")
}

pub(crate) fn update_v3_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_update_v3.dxil")
}

pub(crate) fn resolve_v3_raw_bytes() -> &'static [u8] {
    include_bytes!("sharc_resolve_v3.dxil")
}

fn update_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = update_v1_raw_bytes();
    let expected =
        blake3::Hash::from_hex("fe4d37fd483af43b41b7f43bdcf6fa325886b0742f61388119b62f4e6191dfc4")
            .ok()?;
    (data.len() == 4660 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

fn resolve_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = resolve_v1_raw_bytes();
    let expected =
        blake3::Hash::from_hex("66ce1ea8f80f5969be98b1c8c4de6cab7aeb44b383f46454c8d38cdf7a509f48")
            .ok()?;
    (data.len() == 6824 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

fn screen_splat_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = screen_splat_raw_bytes();
    let expected =
        blake3::Hash::from_hex("37e3ea3e0b0cde9110962f37d17080dec8c26dec853f989889a516710396a3f3")
            .ok()?;
    (data.len() == 22068 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

fn update_v2_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = update_v2_raw_bytes();
    let expected =
        blake3::Hash::from_hex("bb3fcb30762b3f8c3da8ee3d4253bf01a7a09f8a132abcafbbd99b66c9e9a9bf")
            .ok()?;
    (data.len() == 5224 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

fn resolve_v2_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = resolve_v2_raw_bytes();
    let expected =
        blake3::Hash::from_hex("5f94e7b80781237a1c1a50bf6ec20e5d00ee13062ceb194205f5bd0a55cf5dd8")
            .ok()?;
    (data.len() == 7768 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

fn screen_splat_v3_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = screen_splat_v3_raw_bytes();
    let expected =
        blake3::Hash::from_hex("66d0e7521c144d001b496c0687e530f1beeba71894fd6e12091a90840ace584e")
            .ok()?;
    (data.len() == 37188 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

fn update_v3_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = update_v3_raw_bytes();
    let expected =
        blake3::Hash::from_hex("6637ed041668538546a441b85f981a399fc362cde4155701260ad308bb6d8060")
            .ok()?;
    (data.len() == 5976 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

fn resolve_v3_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = resolve_v3_raw_bytes();
    let expected =
        blake3::Hash::from_hex("970bc324a6b8427b829cc51a8bbdda91e9adc2c7c45bb84772105a1de328ed15")
            .ok()?;
    (data.len() == 8860 && data.starts_with(b"DXBC") && blake3::hash(data) == expected)
        .then_some(data)
}

/// 2-parameter root signature (4 root DWORDs total):
/// - Param 0: Root CBV `b0, space0` (`SharcCB` / `SharcV2CB`)
/// - Param 1: Root UAV `u0, space0` (`sharcBuf`, `u247` GPU VA)
fn serialize_root_signature() -> windows::core::Result<ID3DBlob> {
    let view = |kind, reg| D3D12_ROOT_PARAMETER {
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
        view(D3D12_ROOT_PARAMETER_TYPE_CBV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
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

/// 3-parameter root signature (5 root DWORDs total) for `SharcScreenSplatCS`:
/// - Param 0: Root CBV `b0, space0` (`SharcSplatCB`)
/// - Param 1: Descriptor Table of 6 SRVs `t0..t5, space0` (`hdrColorTex`, `depthTex`, `diffNormTex`, `expTex`, `gb0Tex`, `gbExtTex`)
/// - Param 2: Root UAV `u0, space0` (`sharcBuf`, `u247` GPU VA)
fn serialize_splat_root_signature() -> windows::core::Result<ID3DBlob> {
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: SPLAT_SRVS_PER_SLOT,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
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
    // SAFETY: `range` and `params` stay alive across serialization; `blob` receives the output.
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
            tracing::warn!(label, %error, "PT_SHARC root signature serialization failed");
            return None;
        }
    };
    // SAFETY: `blob` is a valid serialized root signature blob owned for the call.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    match unsafe { device.CreateRootSignature::<ID3D12RootSignature>(0, bytes) } {
        Ok(root) => Some(root),
        Err(error) => {
            tracing::warn!(label, %error, "PT_SHARC root signature creation failed");
            None
        }
    }
}

fn create_root_signature(device: &ID3D12Device) -> Option<ID3D12RootSignature> {
    create_root_signature_from_blob(device, "update_resolve", serialize_root_signature())
}

fn create_splat_root_signature(device: &ID3D12Device) -> Option<ID3D12RootSignature> {
    create_root_signature_from_blob(device, "screen_splat", serialize_splat_root_signature())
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
            tracing::warn!(name, %error, "PT_SHARC compute PSO unavailable");
            None
        }
    }
}

struct SharcPasses {
    root: ID3D12RootSignature,
    update: ID3D12PipelineState,
    resolve: ID3D12PipelineState,
    cb_ring: ID3D12Resource,
    cb_gpu: u64,
    cb_data: *mut u8,
    cb_cursor: AtomicU64,
    pending_readbacks: AtomicU64,
}

// SAFETY: D3D12 interfaces are free-threaded; each resolve claims a distinct
// 256-byte slot in the persistently mapped 64-slot CB upload ring via `cb_cursor`.
unsafe impl Send for SharcPasses {}
unsafe impl Sync for SharcPasses {}

static PASSES: OnceLock<Option<SharcPasses>> = OnceLock::new();

fn make_passes() -> Option<SharcPasses> {
    let host = host()?;
    let update_dxil = update_code()?;
    let resolve_dxil = resolve_code()?;
    let root = create_root_signature(&host.device)?;
    let update = create_compute_pso(&host.device, &root, "SharcUpdateCS", update_dxil)?;
    let resolve = create_compute_pso(&host.device, &root, "SharcResolveCS", resolve_dxil)?;
    let (cb_ring, cb_data) =
        host.upload_buffer(crate::hostmem::Pool::RayTracing, CB_RING_BYTES)?;
    if cb_data.is_null() {
        tracing::warn!("PT_SHARC CB upload ring mapping unavailable");
        return None;
    }
    // SAFETY: live upload buffer owned by `SharcPasses` for the process lifetime.
    let cb_gpu = unsafe { cb_ring.GetGPUVirtualAddress() };
    if cb_gpu == 0 || !cb_gpu.is_multiple_of(256) || cb_gpu.checked_add(CB_RING_BYTES).is_none() {
        tracing::warn!(cb_gpu, "PT_SHARC CB upload ring address invalid");
        return None;
    }
    crate::host::name(&cb_ring, || "PT SHaRC CB ring".into());
    tracing::info!("PT_SHARC active v1 bytes={SHARC_TOTAL_BYTES}");
    Some(SharcPasses {
        root,
        update,
        resolve,
        cb_ring,
        cb_gpu,
        cb_data,
        cb_cursor: AtomicU64::new(0),
        pending_readbacks: AtomicU64::new(0),
    })
}

fn passes() -> Option<&'static SharcPasses> {
    PASSES
        .get_or_init(|| {
            let made = make_passes();
            if made.is_none() {
                tracing::warn!("PT_SHARC disabled: failed to initialize compute passes");
            }
            made
        })
        .as_ref()
}

struct SharcV2Passes {
    is_v3: bool,
    root: ID3D12RootSignature,
    update: ID3D12PipelineState,
    resolve: ID3D12PipelineState,
    splat_root: ID3D12RootSignature,
    splat: ID3D12PipelineState,
    splat_heap: ID3D12DescriptorHeap,
    srv_step: usize,
    splat_cursor: AtomicU64,
    cb_ring: ID3D12Resource,
    cb_gpu: u64,
    cb_data: *mut u8,
    cb_cursor: AtomicU64,
    pending_readbacks: AtomicU64,
}

// SAFETY: D3D12 interfaces are free-threaded; each dispatch claims disjoint
// 256-byte CB upload slots and disjoint 4-descriptor SRV slots via atomic cursors.
unsafe impl Send for SharcV2Passes {}
unsafe impl Sync for SharcV2Passes {}

static PASSES_V2: OnceLock<Option<SharcV2Passes>> = OnceLock::new();

fn make_passes_v2() -> Option<SharcV2Passes> {
    let host = host()?;
    let is_v3 = crate::pt_material::sharc_v3_profile();
    let (update_dxil, resolve_dxil, splat_dxil, upd_name, res_name, splat_name) = if is_v3 {
        (
            update_v3_code()?,
            resolve_v3_code()?,
            screen_splat_v3_code()?,
            "SharcUpdateV3CS",
            "SharcResolveV3CS",
            "SharcScreenSplatV3CS",
        )
    } else {
        (
            update_v2_code()?,
            resolve_v2_code()?,
            screen_splat_code()?,
            "SharcUpdateV2CS",
            "SharcResolveV2CS",
            "SharcScreenSplatCS",
        )
    };
    let root = create_root_signature(&host.device)?;
    let update = create_compute_pso(&host.device, &root, upd_name, update_dxil)?;
    let resolve = create_compute_pso(&host.device, &root, res_name, resolve_dxil)?;
    let splat_root = create_splat_root_signature(&host.device)?;
    let splat = create_compute_pso(&host.device, &splat_root, splat_name, splat_dxil)?;
    // SAFETY: plain creation of a 384-descriptor shader-visible SRV heap (64 x 6 slots).
    let splat_heap: ID3D12DescriptorHeap = match unsafe {
        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: SPLAT_HEAP_DESCRIPTORS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    } {
        Ok(heap) => heap,
        Err(error) => {
            tracing::warn!(%error, "PT_SHARC_V2 SRV descriptor heap creation failed");
            return None;
        }
    };
    // SAFETY: device is valid for the process lifetime.
    let srv_step = unsafe {
        host.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    if srv_step == 0 {
        tracing::warn!("PT_SHARC_V2 invalid SRV descriptor increment size");
        return None;
    }
    let (cb_ring, cb_data) =
        host.upload_buffer(crate::hostmem::Pool::RayTracing, CB_V2_RING_BYTES)?;
    if cb_data.is_null() {
        tracing::warn!("PT_SHARC_V2 CB upload ring mapping unavailable");
        return None;
    }
    // SAFETY: live upload buffer owned by `SharcV2Passes` for the process lifetime.
    let cb_gpu = unsafe { cb_ring.GetGPUVirtualAddress() };
    if cb_gpu == 0 || !cb_gpu.is_multiple_of(256) || cb_gpu.checked_add(CB_V2_RING_BYTES).is_none()
    {
        tracing::warn!(cb_gpu, "PT_SHARC_V2 CB upload ring address invalid");
        return None;
    }
    crate::host::name(&cb_ring, || {
        if is_v3 {
            "PT SHaRC v3 CB ring".into()
        } else {
            "PT SHaRC v2 CB ring".into()
        }
    });
    let cb_flags = effective_v2_cb_flags(false, dedup_pl_enabled(), is_v3);
    let splat_flags = effective_splat_flags(
        splat_flags_env(),
        true_emissive_enabled(),
        is_v3,
        hybrid_emissive_enabled(),
    );
    tracing::info!(
        bytes = SHARC_V2_TOTAL_BYTES,
        v3 = is_v3,
        nee = crate::pt_material::emissive_nee_profile(),
        true_em = true_emissive_enabled(),
        hybrid_em = hybrid_emissive_enabled(),
        dedup_pl = dedup_pl_enabled(),
        cb_flags = format_args!("0x{cb_flags:02x}"),
        splat_flags = format_args!("0x{splat_flags:02x}"),
        "{}",
        if is_v3 {
            "PT_SHARC_V3 active"
        } else {
            "PT_SHARC_V2 active"
        }
    );
    Some(SharcV2Passes {
        is_v3,
        root,
        update,
        resolve,
        splat_root,
        splat,
        splat_heap,
        srv_step,
        splat_cursor: AtomicU64::new(0),
        cb_ring,
        cb_gpu,
        cb_data,
        cb_cursor: AtomicU64::new(0),
        pending_readbacks: AtomicU64::new(0),
    })
}

fn passes_v2() -> Option<&'static SharcV2Passes> {
    PASSES_V2
        .get_or_init(|| {
            let made = make_passes_v2();
            if made.is_none() {
                tracing::warn!("PT_SHARC_V2 disabled: failed to initialize compute passes");
            }
            made
        })
        .as_ref()
}

fn cache_ready() -> Option<&'static PtMaterial> {
    let cache = made()?.material.as_ref()?;
    (cache.sharc && cache.bytes >= SHARC_TOTAL_BYTES && cache.gpu != 0).then_some(cache)
}

fn cache_v2_ready() -> Option<&'static PtMaterial> {
    let cache = made()?.material.as_ref()?;
    (cache.sharc_v2 && cache.bytes >= SHARC_V2_TOTAL_BYTES && cache.gpu != 0).then_some(cache)
}

/// Live 3-way PT mode toggled at runtime via F12:
/// - `2`: Custom PT + Live SHaRC (default)
/// - `1`: Custom PT only (SHaRC disabled)
/// - `0`: Stock game GI (custom PT bypassed in G via `hmEpoch = 0`)
static PT_LIVE_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
static TOAST_GEN: AtomicU64 = AtomicU64::new(0);
static CLEAR_PENDING: AtomicBool = AtomicBool::new(false);
static LAST_CAM_WORLD: Mutex<Option<[f32; 3]>> = Mutex::new(None);
static GBUFFER_TEXTURES: Mutex<Option<(usize, usize)>> = Mutex::new(None);
static GBUFFER_MAT_TEXTURES: Mutex<Option<(usize, usize)>> = Mutex::new(None);
static GBUF_DUMPED: AtomicBool = AtomicBool::new(false);

#[inline]
pub fn live_mode() -> u8 {
    PT_LIVE_MODE.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn gather_enabled() -> bool {
    live_mode() != 0
}

fn next_live_mode(current: u8, has_sharc: bool) -> u8 {
    if has_sharc {
        match current {
            2 => 1,
            1 => 0,
            _ => 2,
        }
    } else if current == 0 {
        1
    } else {
        0
    }
}

fn should_trigger_clear_on_mode_switch(prev: u8, next: u8, has_sharc: bool) -> bool {
    has_sharc && next == 2 && prev != 2
}

fn live_mode_label(mode: u8, has_sharc: bool) -> (&'static str, crate::overlay::Tone) {
    use crate::overlay::Tone;
    match (mode, has_sharc) {
        (2, true) => ("Custom PT + Live SHaRC", Tone::Now),
        (1, _) | (2, false) => ("Custom PT (no SHaRC)", Tone::Value),
        _ => ("Stock Game GI (PT off)", Tone::Dim),
    }
}

/// Cycles the live PT mode (`Custom PT + SHaRC` -> `Custom PT` -> `Stock GI`)
/// on F12 and displays a 3-second top-center HUD banner.
pub fn cycle_live_mode() -> bool {
    if !crate::pt::diffuse() {
        return false;
    }
    let has_sharc = crate::pt_material::sharc_profile();
    let mut cur = PT_LIVE_MODE.load(Ordering::Relaxed);
    let (prev, next) = loop {
        let cand = next_live_mode(cur, has_sharc);
        match PT_LIVE_MODE.compare_exchange_weak(cur, cand, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => break (cur, cand),
            Err(actual) => cur = actual,
        }
    };
    if should_trigger_clear_on_mode_switch(prev, next, has_sharc) {
        CLEAR_PENDING.store(true, Ordering::Release);
        tracing::info!(reason = "f12_reenter", "PT_SHARC clear_all triggered");
        super::pt_hybrid_shift::request_clear("f12_reenter");
    }
    let (label, tone) = live_mode_label(next, has_sharc);
    tracing::info!(mode = next, label, "PT live mode switched (F12)");
    let panel = crate::overlay::Panel {
        columns: 36,
        rows: vec![crate::overlay::Row {
            band: crate::overlay::Band::Title,
            spans: vec![
                crate::overlay::Span {
                    column: 1,
                    text: "F12  PT:".to_owned(),
                    tone: crate::overlay::Tone::Heading,
                },
                crate::overlay::Span {
                    column: 10,
                    text: label.to_owned(),
                    tone,
                },
            ],
        }],
    };
    crate::overlay::show_at_top(panel);
    let ticket = TOAST_GEN.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    let _ = std::thread::Builder::new()
        .name("pt-toggle-toast".into())
        .spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(3));
            if TOAST_GEN.load(Ordering::Acquire) == ticket {
                crate::overlay::hide_top();
            }
        });
    true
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

/// Observes the live camera world position each frame and requests a 1-frame
/// `SHARC_CB_CLEAR_ALL` whenever a camera cut/teleport (`> 20.0 m`) occurs.
pub(crate) fn note_camera_world_pos(pos: [f32; 3]) {
    if !crate::pt_material::sharc_v2_profile() {
        return;
    }
    let mut guard = LAST_CAM_WORLD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(dist) = check_camera_cut(&mut guard, pos) {
        CLEAR_PENDING.store(true, Ordering::Release);
        tracing::info!(
            dist,
            pos = ?pos,
            reason = "camera_cut",
            "PT_SHARC clear_all triggered"
        );
    }
}

/// Records the live `(depthTex, diffNormTex)` resource IDs observed on `H` (`34fb51b8`)
/// or `f0c91b4d2578f5bf` for `SharcScreenSplatCS`.
pub(crate) fn note_gbuffer_textures(depth: usize, diff_norm: usize) {
    if depth == 0 || diff_norm == 0 || !crate::pt_material::sharc_v2_profile() {
        return;
    }
    *GBUFFER_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()) = Some((depth, diff_norm));
}

/// Records the live `(gb0Tex, gbExtTex)` resource IDs observed on `f0c91b4d2578f5bf`
/// (`s0/73`, `s0/158`) or Gather fallback (`s0/70`, `s0/113`) for `SharcScreenSplatCS`
/// `t4..t5` and opt-in `LARP_PT_DUMP_GBUF`.
pub(crate) fn note_gbuffer_mat_textures(gb0: usize, gb_ext: usize) {
    if gb0 == 0
        || gb_ext == 0
        || !(crate::pt_material::sharc_v2_profile() || gbuf_dump_enabled())
    {
        return;
    }
    *GBUFFER_MAT_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()) = Some((gb0, gb_ext));
}

/// Sets the live PT mode directly from `LARP_INPUT_SCRIPT` (`pt_mode <0|1|2>`),
/// matching `F12` semantics (`SHARC_CB_CLEAR_ALL` triggered when entering mode 2).
pub fn set_live_mode(mode: u8, frame: u64) -> bool {
    if mode > 2 || !crate::pt::diffuse() {
        return false;
    }
    let has_sharc = crate::pt_material::sharc_profile();
    let target = if has_sharc { mode } else { mode.min(1) };
    let prev = PT_LIVE_MODE.swap(target, Ordering::AcqRel);
    if should_trigger_clear_on_mode_switch(prev, target, has_sharc) {
        CLEAR_PENDING.store(true, Ordering::Release);
        tracing::info!(reason = "script_reenter", "PT_SHARC clear_all triggered");
        super::pt_hybrid_shift::request_clear("script_reenter");
    }
    tracing::info!("PT_LIVE_MODE script set mode={target} frame={frame}");
    true
}

/// True iff `LARP_PT_NO_PROBE_FALLBACK=1` is active (Audit Item A5: sets
/// `hmArgs.y` bit 12 = `0x1000u` and forces SHaRC / Emissive NEE bits off).
pub(crate) fn no_probe_fallback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::pt_config::get().sharc.no_probe_fallback.is_on();
        if on {
            tracing::info!(
                "PT_NO_PROBE_FALLBACK active (hmArgs.y |= 0x1000, SHaRC/NEE forced off)"
            );
        }
        on
    })
}

/// Computes `hmArgs.y` SHaRC/NEE/NoProbeFallback arm bits for Gather dispatches.
pub(crate) fn apply_gather_arm_bits(
    mut bits: u32,
    sharc_armed: bool,
    nee_armed: bool,
    no_probe_fb: bool,
) -> u32 {
    if no_probe_fb {
        bits &= !(SHARC_ARM_BIT | SHARC_EMISSIVE_NEE_BIT);
        bits |= SHARC_NO_PROBE_FALLBACK_BIT;
    } else if sharc_armed {
        bits |= SHARC_ARM_BIT;
        if nee_armed {
            bits |= SHARC_EMISSIVE_NEE_BIT;
        }
    }
    bits
}

/// True iff SHaRC is authorized by profile + env (`LARP_PT_SHARC=1`), live mode
/// enables SHaRC (`PT_LIVE_MODE == 2`), `LARP_PT_NO_PROBE_FALLBACK != 1`,
/// `u247` is sized for the active version, and all compute PSOs + CB ring are
/// initialized. Fails closed cleanly.
pub(crate) fn armed() -> bool {
    if no_probe_fallback() || live_mode() < 2 || !crate::pt_material::sharc_profile() {
        return false;
    }
    let Some(plan) = crate::pt_material::verified_plan() else {
        return false;
    };
    if plan.feature_mask() & SHARC_ARM_BIT == 0 {
        return false;
    }
    if crate::pt_material::sharc_v2_profile() {
        cache_v2_ready().is_some() && passes_v2().is_some()
    } else {
        cache_ready().is_some() && passes().is_some()
    }
}

/// True iff Stage 2 Emissive NEE (`hmArgs.y |= 0x2000`) is authorized by profile,
/// env (`LARP_PT_SHARC=1`, `LARP_PT_EMISSIVE_NEE != "0"`), and live SHaRC v2 arming.
pub(crate) fn emissive_nee_armed() -> bool {
    crate::pt_material::emissive_nee_profile()
        && armed()
        && crate::pt_material::verified_plan()
            .is_some_and(|plan| plan.feature_mask() & SHARC_EMISSIVE_NEE_BIT != 0)
}

#[derive(Default)]
struct EpochState {
    pending: u32,
    pending_frame: u64,
    resolved: u32,
    resolved_count: u64,
}

impl EpochState {
    fn note_gather(&mut self, epoch: u32, frame: u64) {
        if epoch == 0 || epoch == self.resolved {
            return;
        }
        if self.pending != epoch {
            self.pending = epoch;
            self.pending_frame = frame;
        }
    }

    fn claim_resolve(&mut self) -> Option<(u32, u64)> {
        if self.pending == 0 || self.pending == self.resolved {
            return None;
        }
        let epoch = self.pending;
        self.resolved = epoch;
        self.pending = 0;
        self.pending_frame = 0;
        self.resolved_count = self.resolved_count.saturating_add(1);
        Some((epoch, self.resolved_count))
    }

    fn claim_stale_fallback(&mut self, current_frame: u64) -> Option<(u32, u64)> {
        if self.pending == 0 || self.pending == self.resolved || current_frame <= self.pending_frame
        {
            return None;
        }
        self.claim_resolve()
    }
}

static EPOCHS: Mutex<EpochState> = Mutex::new(EpochState {
    pending: 0,
    pending_frame: 0,
    resolved: 0,
    resolved_count: 0,
});

/// Record that Opaque G (`2dc364df`) or SSS G (`940c2635`) dispatched with
/// `hmArgs.y |= 0x4000u` for `epoch`.
pub(crate) fn note_gather(epoch: u32) {
    if epoch == 0 || !crate::pt_material::sharc_profile() {
        return;
    }
    let frame = crate::frame::current();
    EPOCHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_gather(epoch, frame);
}

fn should_readback(resolved_count: u64) -> bool {
    resolved_count == 1 || resolved_count.is_multiple_of(STATS_INTERVAL)
}

fn should_readback_v2(resolved_count: u64) -> bool {
    resolved_count == 1 || resolved_count.is_multiple_of(STATS_V2_INTERVAL)
}

/// v1 ONLY: dispatches `SharcUpdateCS` + `SharcResolveCS` once per epoch right before
/// `34fb51b8a0312e82` (H temporal diffuse resolve) runs on `list`.
///
/// Returns `true` if compute pipeline / root signature state on `list` was
/// modified (the caller MUST call `self.host_compute_lost()` before `bind()`).
pub(crate) fn dispatch_pending(list: &HostList) -> bool {
    if !crate::pt_material::sharc_profile() || crate::pt_material::sharc_v2_profile() {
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
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < SHARC_TOTAL_BYTES {
        return false;
    }
    let Some((epoch, resolved_count)) = EPOCHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .claim_resolve()
    else {
        return false;
    };

    let cb = SharcCB::for_epoch(epoch).to_bytes();
    let slot = (work.cb_cursor.fetch_add(1, Ordering::Relaxed) as usize) % CB_SLOTS;
    let cb_offset = slot * CB_STRIDE;
    let cb_va = work.cb_gpu + cb_offset as u64;
    // SAFETY: `cb_data` is persistently mapped for `CB_SLOTS * CB_STRIDE` bytes,
    // and each resolve writes to a distinct 256-byte slot.
    unsafe {
        std::ptr::copy_nonoverlapping(cb.as_ptr(), work.cb_data.add(cb_offset), cb.len());
    }

    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&cache.resource);
    list.keep(&work.root);
    list.keep(&work.update);
    list.keep(&work.resolve);
    list.keep(&work.cb_ring);

    // SAFETY: `u247` is in `UNORDERED_ACCESS`, sized `>= SHARC_TOTAL_BYTES`.
    // Both G passes finished before H; cross-list ordering is enforced by
    // `list.note_rt_write()`. UAV barriers separate G -> Update -> Resolve -> next user.
    unsafe {
        let cmd = &list.list;
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        cmd.SetComputeRootSignature(&work.root);
        cmd.SetComputeRootConstantBufferView(0, cb_va);
        cmd.SetComputeRootUnorderedAccessView(1, cache.gpu);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: SHaRC Update");
        }
        cmd.SetPipelineState(&work.update);
        cmd.Dispatch(UPDATE_GROUPS, 1, 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: SHaRC Resolve");
        }
        cmd.SetPipelineState(&work.resolve);
        cmd.Dispatch(RESOLVE_GROUPS, 1, 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: After SHaRC");
        }
    }

    if should_readback(resolved_count) {
        record_stats_readback(list, cache, work);
    }
    true
}

fn hdr_srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        }
        _ => None,
    }
}

fn depth_srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
        DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_FLOAT => {
            Some(DXGI_FORMAT_R32_FLOAT)
        }
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_UNORM => {
            Some(DXGI_FORMAT_R16_UNORM)
        }
        _ => None,
    }
}

fn diff_norm_srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_TYPELESS => {
            Some(DXGI_FORMAT_R8G8B8A8_UNORM)
        }
        _ => None,
    }
}

fn exp_srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32G32B32A32_FLOAT | DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            Some(DXGI_FORMAT_R32G32B32A32_FLOAT)
        }
        _ => None,
    }
}

fn gb0_srv_format(format: DXGI_FORMAT, casts: &[u32]) -> Option<DXGI_FORMAT> {
    if format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        || format == DXGI_FORMAT_R8G8B8A8_TYPELESS
        || casts.contains(&(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB.0 as u32))
    {
        Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
    } else if format == DXGI_FORMAT_R8G8B8A8_UNORM {
        Some(DXGI_FORMAT_R8G8B8A8_UNORM)
    } else {
        None
    }
}

fn gb_ext_srv_format(format: DXGI_FORMAT, casts: &[u32]) -> Option<DXGI_FORMAT> {
    if format == DXGI_FORMAT_R8G8B8A8_UNORM
        || format == DXGI_FORMAT_R8G8B8A8_TYPELESS
        || casts.contains(&(DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32))
    {
        Some(DXGI_FORMAT_R8G8B8A8_UNORM)
    } else {
        None
    }
}

const GBUF_MAGIC_GB0: u32 = 0x3042_4750; // "PGB0" little-endian
const GBUF_MAGIC_GBEXT: u32 = 0x4542_4750; // "PGBE" little-endian

fn build_gbuf_payload(
    magic: u32,
    width: u32,
    height: u32,
    frame: u64,
    src: &[u8],
    row_pitch: usize,
) -> Vec<u8> {
    let row_bytes = (width as usize) * 4;
    let mut out = vec![0u8; 16 + row_bytes * (height as usize)];
    let hdr = [
        magic,
        width,
        height,
        u32::try_from(frame).unwrap_or(u32::MAX),
    ];
    for (i, w) in hdr.into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    if row_pitch >= row_bytes {
        for y in 0..height as usize {
            let s_off = y * row_pitch;
            if s_off + row_bytes <= src.len() {
                let d_off = 16 + y * row_bytes;
                out[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
            }
        }
    }
    out
}

fn write_atomic_bytes(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("bin.tmp");
    std::fs::write(&tmp, data)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        if path.exists() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)?;
        } else {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
    }
    Ok(())
}

/// Opt-in 1-frame G-buffer albedo (`gb0`) + emission (`gbExt`) dumper controlled by
/// `LARP_PT_DUMP_GBUF=<frame>` and `LARP_PT_DUMP_GBUF_PREFIX=<prefix>` (default `pt-gbuf`).
/// Zero overhead when unset.
pub(crate) fn maybe_dump_gbuf_once(list: &HostList, gb0_res: usize, gb_ext_res: usize) {
    let Some(target) = gbuf_dump_target() else {
        return;
    };
    if gb0_res == 0 || gb_ext_res == 0 || GBUF_DUMPED.load(Ordering::Acquire) {
        return;
    }
    let disp_frame = crate::queue::presented().saturating_add(1);
    if disp_frame < target {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let Some(gb0_pin) = crate::resource::held_texture(gb0_res) else {
        return;
    };
    let Some(gb_ext_pin) = crate::resource::held_texture(gb_ext_res) else {
        return;
    };
    let Some(gb0) = crate::resource::host_copy_made(gb0_pin.get()) else {
        return;
    };
    let Some(gb_ext) = crate::resource::host_copy_made(gb_ext_pin.get()) else {
        return;
    };
    // SAFETY: `Arc<HostTexture>` retains each live `ID3D12Resource`.
    let (d0, de) = unsafe { (gb0.texture.GetDesc(), gb_ext.texture.GetDesc()) };
    if !tex2d_readable(&d0)
        || !tex2d_readable(&de)
        || d0.Width != de.Width
        || d0.Height != de.Height
        || gb0_srv_format(d0.Format, gb0.casts()).is_none()
        || gb_ext_srv_format(de.Format, gb_ext.casts()).is_none()
    {
        return;
    }
    let Ok(width) = u32::try_from(d0.Width) else {
        return;
    };
    let height = d0.Height;

    let mut fp0 = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut fpe = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total0 = 0u64;
    let mut totale = 0u64;
    // SAFETY: live Texture2D descriptions; subresource 0 layout queries.
    unsafe {
        host.device.GetCopyableFootprints(
            &d0,
            0,
            1,
            0,
            Some(&mut fp0),
            None,
            None,
            Some(&mut total0),
        );
    }
    let off1 = (total0 + 511) & !511;
    unsafe {
        host.device.GetCopyableFootprints(
            &de,
            0,
            1,
            off1,
            Some(&mut fpe),
            None,
            None,
            Some(&mut totale),
        );
    }
    let Some(total_bytes) = off1.checked_add(totale).filter(|&n| n > 0) else {
        return;
    };
    let Some(readback) = host.read_back_buffer(crate::hostmem::Pool::Diagnostics, total_bytes)
    else {
        tracing::warn!(total_bytes, "PT_DUMP_GBUF failed to allocate readback buffer");
        return;
    };
    if GBUF_DUMPED.swap(true, Ordering::AcqRel) {
        return;
    }
    let prefix = crate::pt_config::get().diagnostics.dump_gbuf_prefix.clone();

    list.note_gpu_work();
    list.keep(&gb0.texture);
    list.keep(&gb_ext.texture);
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    // SAFETY: `gb0.texture` and `gb_ext.texture` are in enhanced-barrier `LAYOUT_GENERIC_READ`
    // (which permits `ACCESS_COPY_SOURCE`) at `f0c91b4d2578f5bf` / Gather SRV bind; `readback`
    // is a `D3D12_HEAP_TYPE_READBACK` buffer in `COPY_DEST` of size `total_bytes`, kept alive by
    // `GbufDumpSample` until fence completion.
    unsafe {
        let to0 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: fp0,
            },
        };
        let from0 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&gb0.texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let toe = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&readback),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: fpe,
            },
        };
        let frome = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&gb_ext.texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.list.CopyTextureRegion(&to0, 0, 0, 0, &from0, None);
        list.list.CopyTextureRegion(&toe, 0, 0, 0, &frome, None);
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);

    struct GbufDumpSample {
        readback: ID3D12Resource,
        total_bytes: usize,
        width: u32,
        height: u32,
        disp_frame: u64,
        row_pitch0: usize,
        off1: usize,
        row_pitche: usize,
        prefix: String,
        submitted: AtomicU64,
    }
    impl GbufDumpSample {
        fn on_submit(&self) {
            self.submitted.fetch_add(1, Ordering::Release);
        }
    }
    impl Drop for GbufDumpSample {
        fn drop(&mut self) {
            if self.submitted.load(Ordering::Acquire) == 0 {
                return;
            }
            let range = D3D12_RANGE {
                Begin: 0,
                End: self.total_bytes,
            };
            let mut ptr = std::ptr::null_mut();
            let (gb0_bytes, gbext_bytes) = unsafe {
                if let Err(err) = self.readback.Map(0, Some(&range), Some(&mut ptr)) {
                    tracing::warn!(%err, "PT_DUMP_GBUF readback map failed");
                    return;
                }
                let built = if ptr.is_null() {
                    None
                } else {
                    let raw = std::slice::from_raw_parts(ptr.cast::<u8>(), self.total_bytes);
                    let b0 = build_gbuf_payload(
                        GBUF_MAGIC_GB0,
                        self.width,
                        self.height,
                        self.disp_frame,
                        &raw[..self.off1.min(raw.len())],
                        self.row_pitch0,
                    );
                    let be = build_gbuf_payload(
                        GBUF_MAGIC_GBEXT,
                        self.width,
                        self.height,
                        self.disp_frame,
                        &raw[self.off1.min(raw.len())..],
                        self.row_pitche,
                    );
                    Some((b0, be))
                };
                self.readback
                    .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                match built {
                    Some(pair) => pair,
                    None => {
                        tracing::warn!("PT_DUMP_GBUF readback mapping returned null");
                        return;
                    }
                }
            };
            let p0 = std::path::PathBuf::from(format!("{}-gb0.bin", self.prefix));
            let pe = std::path::PathBuf::from(format!("{}-gbext.bin", self.prefix));
            match write_atomic_bytes(&p0, &gb0_bytes).and_then(|()| write_atomic_bytes(&pe, &gbext_bytes)) {
                Ok(()) => tracing::info!(
                    "PT_DUMP_GBUF wrote {}-gb0.bin & -gbext.bin frame={} w={} h={}",
                    self.prefix,
                    self.disp_frame,
                    self.width,
                    self.height,
                ),
                Err(err) => tracing::warn!(
                    prefix = %self.prefix,
                    %err,
                    "PT_DUMP_GBUF failed to write output files"
                ),
            }
        }
    }
    let sample = GbufDumpSample {
        readback,
        total_bytes: total_bytes as usize,
        width,
        height,
        disp_frame,
        row_pitch0: fp0.Footprint.RowPitch as usize,
        off1: off1 as usize,
        row_pitche: fpe.Footprint.RowPitch as usize,
        prefix,
        submitted: AtomicU64::new(0),
    };
    list.defer_host(move || sample.on_submit());
}

fn tex2d_readable(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.DepthOrArraySize == 1
        && d.MipLevels >= 1
        && d.SampleDesc.Count == 1
        && !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        && d.Width > 0
        && d.Height > 0
        && d.Width <= 16384
        && d.Height <= 16384
}

struct SplatInputs {
    hdr: std::sync::Arc<crate::resource::HostTexture>,
    depth: std::sync::Arc<crate::resource::HostTexture>,
    diff_norm: std::sync::Arc<crate::resource::HostTexture>,
    exp: std::sync::Arc<crate::resource::HostTexture>,
    gb0: std::sync::Arc<crate::resource::HostTexture>,
    gb_ext: std::sync::Arc<crate::resource::HostTexture>,
    formats: [DXGI_FORMAT; 6],
    size: [u32; 2],
}

fn resolve_splat_inputs(hdr_res: usize, exp_res: usize) -> Option<SplatInputs> {
    if hdr_res == 0 || exp_res == 0 {
        return None;
    }
    let (depth_res, norm_res) = (*GBUFFER_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()))?;
    let (gb0_res, gb_ext_res) = (*GBUFFER_MAT_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()))?;
    let hdr_pin = crate::resource::held_texture(hdr_res)?;
    let depth_pin = crate::resource::held_texture(depth_res)?;
    let norm_pin = crate::resource::held_texture(norm_res)?;
    let exp_pin = crate::resource::held_texture(exp_res)?;
    let gb0_pin = crate::resource::held_texture(gb0_res)?;
    let gb_ext_pin = crate::resource::held_texture(gb_ext_res)?;

    let hdr = crate::resource::host_copy_made(hdr_pin.get())?;
    let depth = crate::resource::host_copy_made(depth_pin.get())?;
    let diff_norm = crate::resource::host_copy_made(norm_pin.get())?;
    let exp = crate::resource::host_copy_made(exp_pin.get())?;
    let gb0 = crate::resource::host_copy_made(gb0_pin.get())?;
    let gb_ext = crate::resource::host_copy_made(gb_ext_pin.get())?;

    // SAFETY: each `Arc<HostTexture>` retains its live `ID3D12Resource`.
    let (dh, dd, dn, de, dgb0, dgbext) = unsafe {
        (
            hdr.texture.GetDesc(),
            depth.texture.GetDesc(),
            diff_norm.texture.GetDesc(),
            exp.texture.GetDesc(),
            gb0.texture.GetDesc(),
            gb_ext.texture.GetDesc(),
        )
    };
    if !tex2d_readable(&dh)
        || !tex2d_readable(&dd)
        || !tex2d_readable(&dn)
        || !tex2d_readable(&de)
        || !tex2d_readable(&dgb0)
        || !tex2d_readable(&dgbext)
        || dh.Width != dd.Width
        || dh.Height != dd.Height
        || dh.Width != dn.Width
        || dh.Height != dn.Height
        || dh.Width != dgb0.Width
        || dh.Height != dgb0.Height
        || dh.Width != dgbext.Width
        || dh.Height != dgbext.Height
    {
        return None;
    }
    let formats = [
        hdr_srv_format(dh.Format)?,
        depth_srv_format(dd.Format)?,
        diff_norm_srv_format(dn.Format)?,
        exp_srv_format(de.Format)?,
        gb0_srv_format(dgb0.Format, gb0.casts())?,
        gb_ext_srv_format(dgbext.Format, gb_ext.casts())?,
    ];
    let size = [u32::try_from(dh.Width).ok()?, dh.Height];
    Some(SplatInputs {
        hdr,
        depth,
        diff_norm,
        exp,
        gb0,
        gb_ext,
        formats,
        size,
    })
}

fn upload_v2_cb(work: &SharcV2Passes, bytes: &[u8; 96]) -> u64 {
    let slot = (work.cb_cursor.fetch_add(1, Ordering::Relaxed) as usize) % CB_V2_SLOTS;
    let cb_offset = slot * CB_STRIDE;
    // SAFETY: `cb_data` is persistently mapped for `CB_V2_SLOTS * CB_STRIDE` bytes,
    // and each call claims a distinct 256-byte slot.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), work.cb_data.add(cb_offset), bytes.len());
    }
    work.cb_gpu + cb_offset as u64
}

fn write_splat_srvs(
    device: &ID3D12Device,
    work: &SharcV2Passes,
    inputs: &SplatInputs,
) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let srv_desc = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let slot = (work.splat_cursor.fetch_add(1, Ordering::Relaxed) as usize) % SPLAT_SLOTS;
    let byte_offset = slot * (SPLAT_SRVS_PER_SLOT as usize) * work.srv_step;
    // SAFETY: `splat_heap` holds `SPLAT_SLOTS * 6` shader-visible descriptors; each
    // `CreateShaderResourceView` targets a disjoint descriptor handle in `slot`.
    unsafe {
        let cpu_start = work.splat_heap.GetCPUDescriptorHandleForHeapStart().ptr + byte_offset;
        let gpu_start =
            work.splat_heap.GetGPUDescriptorHandleForHeapStart().ptr + byte_offset as u64;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu_start + i * work.srv_step,
        };
        device.CreateShaderResourceView(
            &inputs.hdr.texture,
            Some(&srv_desc(inputs.formats[0])),
            at(0),
        );
        device.CreateShaderResourceView(
            &inputs.depth.texture,
            Some(&srv_desc(inputs.formats[1])),
            at(1),
        );
        device.CreateShaderResourceView(
            &inputs.diff_norm.texture,
            Some(&srv_desc(inputs.formats[2])),
            at(2),
        );
        device.CreateShaderResourceView(
            &inputs.exp.texture,
            Some(&srv_desc(inputs.formats[3])),
            at(3),
        );
        device.CreateShaderResourceView(
            &inputs.gb0.texture,
            Some(&srv_desc(inputs.formats[4])),
            at(4),
        );
        device.CreateShaderResourceView(
            &inputs.gb_ext.texture,
            Some(&srv_desc(inputs.formats[5])),
            at(5),
        );
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_start }
    }
}

fn dispatch_v2_inner(
    list: &HostList,
    epoch: u32,
    resolved_count: u64,
    cache: &'static PtMaterial,
    work: &'static SharcV2Passes,
    splat_inputs: Option<SplatInputs>,
) -> bool {
    let clear_all = CLEAR_PENDING.swap(false, Ordering::AcqRel);
    let cb_flags = effective_v2_cb_flags(clear_all, dedup_pl_enabled(), work.is_v3);
    let cb_va = upload_v2_cb(work, &SharcV2CB::for_epoch(epoch, cb_flags).to_bytes());

    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&cache.resource);
    list.keep(&work.root);
    list.keep(&work.resolve);
    list.keep(&work.cb_ring);

    if clear_all {
        tracing::info!(epoch, "PT_SHARC clear_all dispatched");
        // SAFETY: `u247` is in `UNORDERED_ACCESS`, sized `>= SHARC_V2_TOTAL_BYTES`.
        // Skipping Update and ScreenSplat lets Resolve cleanly wipe all regions.
        unsafe {
            let cmd = &list.list;
            cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            cmd.SetComputeRootSignature(&work.root);
            cmd.SetComputeRootConstantBufferView(0, cb_va);
            cmd.SetComputeRootUnorderedAccessView(1, cache.gpu);
            if crate::cardzones::times() {
                crate::cardzones::own(list, "PT: SHaRC v2 ClearAll");
            }
            cmd.SetPipelineState(&work.resolve);
            cmd.Dispatch(RESOLVE_GROUPS, 1, 1);
            cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            if crate::cardzones::times() {
                crate::cardzones::own(list, "PT: After SHaRC v2");
            }
        }
        if should_readback_v2(resolved_count) {
            record_stats_readback_v2(list, cache, work);
        }
        return false;
    }

    list.keep(&work.update);

    let splat_flags = effective_splat_flags(
        splat_flags_env(),
        true_emissive_enabled(),
        work.is_v3,
        hybrid_emissive_enabled(),
    );
    let run_splat = if (splat_flags & SHARC_SPLAT_DISABLE) == 0 {
        splat_inputs.and_then(|inputs| host().map(|h| (h, inputs)))
    } else {
        None
    };

    let mut touched_heaps = false;

    // SAFETY: `u247` is in `UNORDERED_ACCESS`, sized `>= SHARC_V2_TOTAL_BYTES`.
    // Cross-list ordering is enforced by `list.note_rt_write()`. UAV barriers separate
    // G -> Update -> ScreenSplat -> Resolve -> next user.
    unsafe {
        let cmd = &list.list;
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        cmd.SetComputeRootSignature(&work.root);
        cmd.SetComputeRootConstantBufferView(0, cb_va);
        cmd.SetComputeRootUnorderedAccessView(1, cache.gpu);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: SHaRC v2 Update");
        }
        cmd.SetPipelineState(&work.update);
        cmd.Dispatch(UPDATE_V2_GROUPS, 1, 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);

        if let Some((host, inputs)) = run_splat {
            let splat_cb_va = upload_v2_cb(work, &SharcSplatCB::new(splat_flags).to_bytes());
            let table = write_splat_srvs(&host.device, work, &inputs);
            list.keep(&inputs.hdr.texture);
            list.keep(&inputs.depth.texture);
            list.keep(&inputs.diff_norm.texture);
            list.keep(&inputs.exp.texture);
            list.keep(&inputs.gb0.texture);
            list.keep(&inputs.gb_ext.texture);
            list.keep(&work.splat_heap);
            list.keep(&work.splat_root);
            list.keep(&work.splat);
            touched_heaps = true;
            if crate::cardzones::times() {
                crate::cardzones::own(list, "PT: SHaRC v2 ScreenSplat");
            }
            cmd.SetDescriptorHeaps(&[Some(work.splat_heap.clone())]);
            cmd.SetComputeRootSignature(&work.splat_root);
            cmd.SetComputeRootConstantBufferView(0, splat_cb_va);
            cmd.SetComputeRootDescriptorTable(1, table);
            cmd.SetComputeRootUnorderedAccessView(2, cache.gpu);
            cmd.SetPipelineState(&work.splat);
            cmd.Dispatch(inputs.size[0].div_ceil(16), inputs.size[1].div_ceil(16), 1);
            cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);

            // Restore 2-param root signature and bindings for Resolve.
            cmd.SetComputeRootSignature(&work.root);
            cmd.SetComputeRootConstantBufferView(0, cb_va);
            cmd.SetComputeRootUnorderedAccessView(1, cache.gpu);
        }

        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: SHaRC v2 Resolve");
        }
        cmd.SetPipelineState(&work.resolve);
        cmd.Dispatch(RESOLVE_GROUPS, 1, 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: After SHaRC v2");
        }
    }

    if should_readback_v2(resolved_count) {
        record_stats_readback_v2(list, cache, work);
    }
    touched_heaps
}

/// v2 primary hook: runs right AFTER `e6d8226a6870f577` (`CS_CacheScreenSpaceRadiance`)
/// dispatches on `list`, executing `SharcUpdateCS -> SharcScreenSplatCS -> SharcResolveCS`.
///
/// Returns `true` if compute state (and possibly descriptor heaps) on `list` was modified:
/// caller MUST call `self.after_foreign(list)` when `true` is returned!
pub(crate) fn dispatch_v2_after_screen_radiance(
    list: &HostList,
    hdr_res: usize,
    exp_res: usize,
) -> bool {
    if !crate::pt_material::sharc_v2_profile() {
        return false;
    }
    let Some(cache) = cache_v2_ready() else {
        return false;
    };
    let Some(work) = passes_v2() else {
        return false;
    };
    // SAFETY: `cache.resource` is owned by `Ready` for the process lifetime.
    let desc = unsafe { cache.resource.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < SHARC_V2_TOTAL_BYTES {
        return false;
    }
    let Some((epoch, resolved_count)) = EPOCHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .claim_resolve()
    else {
        return false;
    };

    let splat_inputs = resolve_splat_inputs(hdr_res, exp_res);
    if splat_inputs.is_none() && (splat_flags_env() & SHARC_SPLAT_DISABLE) == 0 {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                hdr_res,
                exp_res,
                "PT_SHARC_V2 ScreenSplat skipped: G-buffer/HDR SRVs unavailable (logged once)"
            );
        }
    }
    let _touched_heaps = dispatch_v2_inner(list, epoch, resolved_count, cache, work, splat_inputs);
    true
}

/// v2 fallback hook: if `e6d8226a6870f577` did not fire on a previous frame (menu/loading),
/// drains the pending epoch with `SharcUpdateCS -> SharcResolveCS` (without `SharcScreenSplatCS`)
/// before the next frame's G or H binds.
///
/// Returns `true` if compute root/PSO state on `list` was modified: caller MUST call
/// `self.host_compute_lost()`.
pub(crate) fn dispatch_v2_fallback(list: &HostList) -> bool {
    if !crate::pt_material::sharc_v2_profile() {
        return false;
    }
    let Some(cache) = cache_v2_ready() else {
        return false;
    };
    let Some(work) = passes_v2() else {
        return false;
    };
    // SAFETY: `cache.resource` is owned by `Ready` for the process lifetime.
    let desc = unsafe { cache.resource.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width < SHARC_V2_TOTAL_BYTES {
        return false;
    }
    let current_frame = crate::frame::current();
    let Some((epoch, resolved_count)) = EPOCHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .claim_stale_fallback(current_frame)
    else {
        return false;
    };
    let _ = dispatch_v2_inner(list, epoch, resolved_count, cache, work, None);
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

struct SharcStatsSample {
    readback: ID3D12Resource,
    submitted: AtomicU64,
    _ticket: StatsTicket,
}

impl SharcStatsSample {
    fn on_submit(&self) {
        self.submitted.fetch_add(1, Ordering::Release);
    }
}

fn format_stats_line(words: &[u32; 64]) -> String {
    let magic = words[0];
    let queries = words[2];
    let hits = words[3];
    let y_hits = words[4];
    let w_hits = words[5];
    let samples = words[6];
    let ring_ovf = words[7];
    let inserts = words[8];
    let drops = words[9];
    let overflows = words[10];
    let occupied = words[11];
    let evicted = words[12];
    let epoch = words[13];
    let fp_scale = f32::from_bits(words[14]);
    let evicted_last = words[19];
    let last_ring = words[21];
    format!(
        "PT_SHARC stats epoch={epoch} magic=0x{magic:08x} queries={queries} hits={hits} y_hits={y_hits} w_hits={w_hits} samples={samples} ring_ovf={ring_ovf} inserts={inserts} drops={drops} overflows={overflows} occupied={occupied} evicted={evicted} evicted_last={evicted_last} fp_scale={fp_scale:.2} last_ring={last_ring}"
    )
}

impl Drop for SharcStatsSample {
    fn drop(&mut self) {
        if self.submitted.load(Ordering::Acquire) == 0 {
            return;
        }
        let range = D3D12_RANGE {
            Begin: 0,
            End: SHARC_STATS_BYTES as usize,
        };
        let mut ptr = std::ptr::null_mut();
        let mut words = [0u32; 64];
        // SAFETY: `HostList::clear` drops deferred closures only after the
        // submission fence completes. Read-only copy of 256 bytes, then unmap.
        unsafe {
            if self.readback.Map(0, Some(&range), Some(&mut ptr)).is_err() {
                tracing::warn!("PT_SHARC stats readback map failed");
                return;
            }
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u8>(),
                    words.as_mut_ptr().cast::<u8>(),
                    SHARC_STATS_BYTES as usize,
                );
            }
            self.readback
                .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        if ptr.is_null() {
            tracing::warn!("PT_SHARC stats readback mapping unavailable");
            return;
        }
        tracing::info!("{}", format_stats_line(&words));
    }
}

fn record_stats_readback(list: &HostList, cache: &'static PtMaterial, work: &'static SharcPasses) {
    let Some(ticket) = StatsTicket::reserve(&work.pending_readbacks) else {
        return;
    };
    let Some(readback) = host()
        .and_then(|h| h.read_back_buffer(crate::hostmem::Pool::RayTracing, SHARC_STATS_BYTES))
    else {
        return;
    };
    list.note_gpu_work();
    // SAFETY: `readback` starts in `COPY_DEST`; `cache.resource` transitions
    // `UAV -> COPY_SOURCE -> UAV` around the 256-byte header copy.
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
            SHARC_STATS_OFFSET,
            SHARC_STATS_BYTES,
        );
        list.list.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    let sample = SharcStatsSample {
        readback,
        submitted: AtomicU64::new(0),
        _ticket: ticket,
    };
    list.defer_host(move || sample.on_submit());
}

fn ring_discard_pct(ring_written: u32, ring_ovf: u32, ring_throttled: u32) -> f64 {
    let dropped = u64::from(ring_ovf) + u64::from(ring_throttled);
    let total = u64::from(ring_written) + dropped;
    if total == 0 {
        0.0
    } else {
        (dropped as f64) * 100.0 / (total as f64)
    }
}

fn format_sharc_stats_lines(words: &[u32; 128], is_v3: bool) -> (String, String) {
    let queries = words[2];
    let hits = words[3];
    let y_hits = words[4];
    let w_hits = words[5];
    let ring_written = words[6];
    let ring_ovf = words[7];
    let inserts = words[8];
    let drops = words[9];
    let overflows = words[10];
    let occupied = words[11];
    let evicted = words[12];
    let epoch = words[13];
    let fp_scale = f32::from_bits(words[14]);
    let last_ring = words[21];

    let screen_splats = words[26];
    let em_splats = words[27];
    let em_voxels = words[28];
    let nee_table = words[29];
    let em_hits_g = words[30];
    let nee_att = (u64::from(words[53]) << 32) | u64::from(words[31]);
    let nee_hits = (u64::from(words[54]) << 32) | u64::from(words[32]);
    let nee_luma = (words[33] as f64) / 1024.0;
    let exp_tex_x = f32::from_bits(words[39]);
    let exp_tex_y = f32::from_bits(words[40]);
    let glint_rej = words[41];
    let ring_throttled = words[42];
    let own_exact_y = words[43];
    let own_temporal_t = words[44];
    let own_sharc_y = words[45];
    let own_sky = words[46];
    let own_fallback = words[47];
    let own_spatial = words[48];
    let own_screen_splat = words[49];
    let normal_refreshed = words[50];
    let pl_count = words[51];
    let dedup_pl = words[52];

    let exp_cur_x = f32::from_bits(words[88]);
    let exp_cur_y = f32::from_bits(words[89]);

    let discard_pct = ring_discard_pct(ring_written, ring_ovf, ring_throttled);

    let line1 = format!(
        "PT_SHARC_V2 stats epoch={epoch} queries={queries} hits={hits} y_hits={y_hits} w_hits={w_hits} ring_written={ring_written} ring_ovf={ring_ovf} ring_throttled={ring_throttled} ring_discard_pct={discard_pct:.2}% inserts={inserts} drops={drops} overflows={overflows} occupied={occupied} evicted={evicted} fp_scale={fp_scale:.2} last_ring={last_ring} normal_refreshed={normal_refreshed}"
    );
    let mut line2 = format!(
        "PT_SHARC_V2 emissive epoch={epoch} screen_splats={screen_splats} em_splats={em_splats} glint_rej={glint_rej} em_voxels={em_voxels} nee_table={nee_table} em_hits_g={em_hits_g} nee_att={nee_att} nee_hits={nee_hits} nee_luma={nee_luma:.2} exp_cur=[{exp_cur_x:.4},{exp_cur_y:.4}] exp_tex=[{exp_tex_x:.4},{exp_tex_y:.4}] own=[exact_y={own_exact_y},temporal_t={own_temporal_t},spatial={own_spatial},sharc_y={own_sharc_y},screen_splat={own_screen_splat},sky={own_sky},fallback={own_fallback}] pl_count={pl_count} dedup_pl={dedup_pl}"
    );
    let has_v3 = is_v3 || words[59] != 0 || words[53..=60].iter().any(|&w| w != 0);
    if has_v3 {
        let fwd_em = words[55];
        let skipped_waves = words[56];
        let pl_caps_raw = words[57];
        let pl_caps_packed = u32::from((pl_caps_raw >> 31) != 0);
        let pl_caps_count = pl_caps_raw & 0x7FFF_FFFF;
        let nee_ref_exp = f32::from_bits(words[58]);
        let v3_feat = words[59];
        let sun_bound = f32::from_bits(words[60]);
        use std::fmt::Write as _;
        let _ = write!(
            line2,
            " fwd_em={fwd_em} skipped_waves={skipped_waves} pl_caps={pl_caps_count}(packed={pl_caps_packed}) nee_ref_exp={nee_ref_exp:.4} v3_feat=0x{v3_feat:08x} sun_bound={sun_bound:.4}"
        );
    }
    (line1, line2)
}

#[cfg(test)]
fn format_v2_stats_lines(words: &[u32; 128]) -> (String, String) {
    format_sharc_stats_lines(words, false)
}

struct SharcStatsV2Sample {
    is_v3: bool,
    readback: ID3D12Resource,
    submitted: AtomicU64,
    _ticket: StatsTicket,
}

impl SharcStatsV2Sample {
    fn on_submit(&self) {
        self.submitted.fetch_add(1, Ordering::Release);
    }
}

impl Drop for SharcStatsV2Sample {
    fn drop(&mut self) {
        if self.submitted.load(Ordering::Acquire) == 0 {
            return;
        }
        let range = D3D12_RANGE {
            Begin: 0,
            End: SHARC_V2_STATS_BYTES as usize,
        };
        let mut ptr = std::ptr::null_mut();
        let mut words = [0u32; 128];
        // SAFETY: `HostList::clear` drops deferred closures only after the
        // submission fence completes. Read-only copy of 512 bytes, then unmap.
        unsafe {
            if self.readback.Map(0, Some(&range), Some(&mut ptr)).is_err() {
                tracing::warn!("PT_SHARC_V2 stats readback map failed");
                return;
            }
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u8>(),
                    words.as_mut_ptr().cast::<u8>(),
                    SHARC_V2_STATS_BYTES as usize,
                );
            }
            self.readback
                .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        if ptr.is_null() {
            tracing::warn!("PT_SHARC_V2 stats readback mapping unavailable");
            return;
        }
        let (stats_line, emissive_line) = format_sharc_stats_lines(&words, self.is_v3);
        tracing::info!("{stats_line}");
        tracing::info!("{emissive_line}");
    }
}

fn record_stats_readback_v2(
    list: &HostList,
    cache: &'static PtMaterial,
    work: &'static SharcV2Passes,
) {
    let Some(ticket) = StatsTicket::reserve(&work.pending_readbacks) else {
        return;
    };
    let Some(readback) = host()
        .and_then(|h| h.read_back_buffer(crate::hostmem::Pool::RayTracing, SHARC_V2_STATS_BYTES))
    else {
        return;
    };
    list.note_gpu_work();
    // SAFETY: `readback` starts in `COPY_DEST`; `cache.resource` transitions
    // `UAV -> COPY_SOURCE -> UAV` around the 512-byte header copy.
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
            SHARC_V2_STATS_OFFSET,
            SHARC_V2_STATS_BYTES,
        );
        list.list.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    let sample = SharcStatsV2Sample {
        is_v3: work.is_v3,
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
    fn sharc_memory_layout_matches_spec_exactly() {
        assert_eq!(SHARC_STATS_OFFSET, 0x1404_0600);
        assert_eq!(SHARC_RING_OFFSET, 0x1404_0700);
        assert_eq!(SHARC_KEYS_OFFSET, 0x1444_0700);
        assert_eq!(SHARC_ACCUM_OFFSET, 0x14C4_0700);
        assert_eq!(SHARC_RESOLVED_OFFSET, 0x15C4_0700);
        assert_eq!(SHARC_TOTAL_BYTES, 0x1644_0700);
        assert_eq!(SHARC_TOTAL_BYTES, 373_556_992);
        assert_eq!(SHARC_DELTA_BYTES, 37_748_992);
        assert_eq!(SHARC_DELTA_BYTES, (36 << 20) + 256);
        let zero_sum: u64 = material_zero_ranges(SHARC_TOTAL_BYTES)
            .map(|(_, len)| len)
            .sum();
        assert_eq!(zero_sum, SHARC_TOTAL_BYTES);
    }

    #[test]
    fn sharc_v2_memory_layout_matches_spec_exactly() {
        assert_eq!(SHARC_V2_STATS_OFFSET, 0x1404_0600);
        assert_eq!(SHARC_V2_STATS_BYTES, 512);
        assert_eq!(SHARC_V2_RING_OFFSET, 0x1404_0800);
        assert_eq!(SHARC_V2_RING_CAPACITY, 524_288);
        assert_eq!(SHARC_V2_KEYS_OFFSET, 0x1504_0800);
        assert_eq!(SHARC_V2_ACCUM_OFFSET, 0x1584_0800);
        assert_eq!(SHARC_V2_RESOLVED_OFFSET, 0x1684_0800);
        assert_eq!(SHARC_V2_EMISSIVE_TABLE_OFFSET, 0x1704_0800);
        assert_eq!(SHARC_V2_EMISSIVE_TABLE_CAP, 1024);
        assert_eq!(SHARC_V2_PL_TABLE_OFFSET, 0x1704_8800);
        assert_eq!(SHARC_V2_PL_TABLE_BYTES, 4096);
        assert_eq!(SHARC_V2_TOTAL_BYTES, 0x1704_9800);
        assert_eq!(SHARC_V2_TOTAL_BYTES, 386_177_024);
        assert_eq!(SHARC_V2_DELTA_BYTES, 50_369_024);
        assert_eq!(SHARC_V2_DELTA_BYTES, (48 << 20) + (36 << 10) + 512);
        let zero_sum: u64 = material_zero_ranges(SHARC_V2_TOTAL_BYTES)
            .map(|(_, len)| len)
            .sum();
        assert_eq!(zero_sum, SHARC_V2_TOTAL_BYTES);
    }

    #[test]
    fn sharc_cb_byte_layout_and_size_match_hlsl() {
        assert_eq!(std::mem::size_of::<SharcCB>(), 80);
        let cb = SharcCB::for_epoch(42);
        let bytes = cb.to_bytes();
        assert_eq!(bytes.len(), 80);
        let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let f32_at = |off: usize| f32::from_bits(u32_at(off));

        assert_eq!(u32_at(0x00), 0x1404_0600);
        assert_eq!(u32_at(0x04), 0x1404_0700);
        assert_eq!(u32_at(0x08), 131_072);
        assert_eq!(u32_at(0x0C), 0x1444_0700);
        assert_eq!(u32_at(0x10), 0x14C4_0700);
        assert_eq!(u32_at(0x14), 0x15C4_0700);
        assert_eq!(u32_at(0x18), 1_048_576);
        assert_eq!(u32_at(0x1C), 0);
        assert_eq!(f32_at(0x20), 0.125);
        assert_eq!(f32_at(0x24), 0.25);
        assert_eq!(f32_at(0x28), 0.0);
        assert_eq!(u32_at(0x2C), 16);
        assert_eq!(f32_at(0x30), 0.0);
        assert_eq!(f32_at(0x34), 0.0);
        assert_eq!(f32_at(0x38), 0.0);
        assert_eq!(u32_at(0x3C), 16);
        assert_eq!(u32_at(0x40), 42);
        assert_eq!(u32_at(0x44), 0);
        assert_eq!(u32_at(0x48), 0);
        assert_eq!(u32_at(0x4C), 0);
    }

    #[test]
    fn sharc_v2_cb_and_splat_cb_byte_layouts_match_spec() {
        assert_eq!(std::mem::size_of::<SharcV2CB>(), 96);
        let cb = SharcV2CB::for_epoch(77, SHARC_CB_CLEAR_ALL | SHARC_CB_DEDUP_PL_LIGHTS);
        let bytes = cb.to_bytes();
        assert_eq!(bytes.len(), 96);
        let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let f32_at = |off: usize| f32::from_bits(u32_at(off));

        assert_eq!(u32_at(0x00), 0x1404_0600);
        assert_eq!(u32_at(0x04), 0x1404_0800);
        assert_eq!(u32_at(0x08), 524_288);
        assert_eq!(u32_at(0x0C), 0x1504_0800);
        assert_eq!(u32_at(0x10), 0x1584_0800);
        assert_eq!(u32_at(0x14), 0x1684_0800);
        assert_eq!(u32_at(0x18), 1_048_576);
        assert_eq!(u32_at(0x1C), SHARC_CB_CLEAR_ALL | SHARC_CB_DEDUP_PL_LIGHTS);
        assert_eq!(f32_at(0x20), 0.125);
        assert_eq!(f32_at(0x24), 0.25);
        assert_eq!(f32_at(0x28), 0.0);
        assert_eq!(u32_at(0x2C), 16);
        assert_eq!(f32_at(0x30), 0.0);
        assert_eq!(f32_at(0x34), 0.0);
        assert_eq!(f32_at(0x38), 0.0);
        assert_eq!(u32_at(0x3C), 16);
        assert_eq!(u32_at(0x40), 77);
        assert_eq!(u32_at(0x44), 0x1704_0800);
        assert_eq!(u32_at(0x48), 1024);
        assert_eq!(f32_at(0x4C), 0.08);
        assert_eq!(u32_at(0x50), 0x1704_8800);
        for off in [0x54, 0x58, 0x5C] {
            assert_eq!(u32_at(off), 0);
        }

        assert_eq!(std::mem::size_of::<SharcSplatCB>(), 96);
        let splat = SharcSplatCB::new(2);
        let sb = splat.to_bytes();
        assert_eq!(sb.len(), 96);
        let su32 = |off: usize| u32::from_le_bytes(sb[off..off + 4].try_into().unwrap());
        let sf32 = |off: usize| f32::from_bits(su32(off));

        assert_eq!(su32(0x00), 0x1404_0600);
        assert_eq!(su32(0x04), 0x1504_0800);
        assert_eq!(su32(0x08), 0x1584_0800);
        assert_eq!(su32(0x0C), 0x1684_0800);
        assert_eq!(su32(0x10), 1_048_576);
        assert_eq!(su32(0x14), 2);
        assert_eq!(sf32(0x18), 0.125);
        assert_eq!(sf32(0x1C), 0.25);
        assert_eq!(sf32(0x20), 1.5);
        assert_eq!(sf32(0x24), 32.0);
        assert_eq!(sf32(0x28), 0.35);
        assert_eq!(sf32(0x2C), 0.20);
        assert_eq!(sf32(0x30), 6.0);
        assert_eq!(sf32(0x34), 0.75);
        assert_eq!(sf32(0x38), 0.0);
        assert_eq!(su32(0x3C), 0);
        for off in [0x40, 0x44, 0x48, 0x4C, 0x50, 0x54, 0x58, 0x5C] {
            assert_eq!(su32(off), 0);
        }
    }

    #[test]
    fn embedded_sharc_dxils_verify_integrity() {
        let upd = update_code().expect("sharc_update.dxil must match pinned hash");
        let res = resolve_code().expect("sharc_resolve.dxil must match pinned hash");
        assert_eq!(upd.len(), 4660);
        assert_eq!(res.len(), 6824);
        assert!(upd.starts_with(b"DXBC"));
        assert!(res.starts_with(b"DXBC"));

        let splat = screen_splat_code().expect("sharc_screen_splat.dxil must match pinned hash");
        let upd2 = update_v2_code().expect("sharc_update_v2.dxil must match pinned hash");
        let res2 = resolve_v2_code().expect("sharc_resolve_v2.dxil must match pinned hash");
        assert_eq!(splat.len(), 22068);
        assert_eq!(upd2.len(), 5224);
        assert_eq!(res2.len(), 7768);
        assert!(splat.starts_with(b"DXBC"));
        assert!(upd2.starts_with(b"DXBC"));
        assert!(res2.starts_with(b"DXBC"));

        let splat3 =
            screen_splat_v3_code().expect("sharc_screen_splat_v3.dxil must match pinned hash");
        let upd3 = update_v3_code().expect("sharc_update_v3.dxil must match pinned hash");
        let res3 = resolve_v3_code().expect("sharc_resolve_v3.dxil must match pinned hash");
        assert_eq!(splat3.len(), 37188);
        assert_eq!(upd3.len(), 5976);
        assert_eq!(res3.len(), 8860);
        assert!(splat3.starts_with(b"DXBC"));
        assert!(upd3.starts_with(b"DXBC"));
        assert!(res3.starts_with(b"DXBC"));
        assert_eq!(
            crate::pt_config::hex32(&crate::pt_config::sha256(splat3)),
            "06a696d7052d87f28377ccfac23fd19eefad2699d9b07f2565069783cb911c2e"
        );
        assert_eq!(
            crate::pt_config::hex32(&crate::pt_config::sha256(upd3)),
            "4c74bce05ae0aef7971e4fa0be0a8dae8051fd935b2519f4c2c91acefb599a12"
        );
        assert_eq!(
            crate::pt_config::hex32(&crate::pt_config::sha256(res3)),
            "54d4a9730035348c6fde811f82a5271141c5e198ec6fbba61c103efec5893ad5"
        );
    }

    #[test]
    fn root_signatures_serialize_with_versioned_api() {
        for (name, res) in [
            ("update_resolve", serialize_root_signature()),
            ("screen_splat", serialize_splat_root_signature()),
        ] {
            let blob = res.unwrap_or_else(|e| panic!("{name} root sig serialization failed: {e}"));
            // SAFETY: `blob` is a live `ID3DBlob` returned by D3D12.
            let size = unsafe { blob.GetBufferSize() };
            let ptr = unsafe { blob.GetBufferPointer() };
            assert!(!ptr.is_null());
            assert!(size >= 32);
            // SAFETY: serialized root signature starts with the DXBC container magic.
            let magic = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 4) };
            assert_eq!(magic, b"DXBC");
        }
    }

    #[test]
    fn epoch_state_runs_resolve_once_per_epoch_after_both_gathers() {
        let mut s = EpochState::default();
        assert_eq!(s.claim_resolve(), None);
        s.note_gather(0, 1);
        assert_eq!(s.claim_resolve(), None);

        // Opaque G + SSS G both report epoch 7 on frame 10; stale fallback must not trigger on frame 10.
        s.note_gather(7, 10);
        s.note_gather(7, 10);
        assert_eq!(s.claim_stale_fallback(10), None);
        assert_eq!(s.claim_resolve(), Some((7, 1)));
        // Repeated H or late duplicate G for epoch 7 must not re-run Resolve.
        assert_eq!(s.claim_resolve(), None);
        s.note_gather(7, 10);
        assert_eq!(s.claim_resolve(), None);

        // Next epoch 8 on frame 11: if e6d8226a didn't fire, frame 12 triggers stale fallback.
        s.note_gather(8, 11);
        assert_eq!(s.claim_stale_fallback(11), None);
        assert_eq!(s.claim_stale_fallback(12), Some((8, 2)));
        assert_eq!(s.claim_resolve(), None);
    }

    #[test]
    fn clear_all_triggers_on_f12_reentry_and_camera_teleport() {
        assert!(!should_trigger_clear_on_mode_switch(2, 1, true));
        assert!(!should_trigger_clear_on_mode_switch(1, 0, true));
        assert!(should_trigger_clear_on_mode_switch(0, 2, true));
        assert!(should_trigger_clear_on_mode_switch(1, 2, true));
        assert!(!should_trigger_clear_on_mode_switch(2, 2, true));
        assert!(!should_trigger_clear_on_mode_switch(0, 2, false));

        let mut prev = None;
        assert_eq!(check_camera_cut(&mut prev, [10.0, 20.0, 30.0]), None);
        assert_eq!(prev, Some([10.0, 20.0, 30.0]));
        // Fast driving movement <= 20.0m/frame does not trigger clear_all.
        assert_eq!(check_camera_cut(&mut prev, [25.0, 21.0, 30.0]), None);
        // Non-finite position is ignored without clobbering `prev`.
        assert_eq!(check_camera_cut(&mut prev, [f32::NAN, 0.0, 0.0]), None);
        assert_eq!(prev, Some([25.0, 21.0, 30.0]));
        // Teleport > 20.0m triggers clear_all.
        let dist = check_camera_cut(&mut prev, [46.0, 21.0, 30.0]).expect("21m cut must trigger");
        assert!((dist - 21.0).abs() < 1e-5);
        assert_eq!(prev, Some([46.0, 21.0, 30.0]));
    }

    #[test]
    fn stats_formatting_matches_spec_word_offsets() {
        let mut words = [0u32; 64];
        words[0] = SHARC_MAGIC;
        words[2] = 1000;
        words[3] = 750;
        words[4] = 500;
        words[5] = 250;
        words[6] = 4096;
        words[7] = 3;
        words[8] = 4090;
        words[9] = 2;
        words[10] = 1;
        words[11] = 12345;
        words[12] = 678;
        words[13] = 240;
        words[14] = 548.25f32.to_bits();
        words[19] = 12;
        words[21] = 2048;

        let line = format_stats_line(&words);
        assert_eq!(
            line,
            "PT_SHARC stats epoch=240 magic=0x53485243 queries=1000 hits=750 y_hits=500 w_hits=250 samples=4096 ring_ovf=3 inserts=4090 drops=2 overflows=1 occupied=12345 evicted=678 evicted_last=12 fp_scale=548.25 last_ring=2048"
        );
        assert!(should_readback(1));
        assert!(!should_readback(2));
        assert!(!should_readback(239));
        assert!(should_readback(240));
        assert!(should_readback(480));
    }

    #[test]
    fn v2_stats_formatting_and_ring_discard_pct_match_spec() {
        assert_eq!(ring_discard_pct(0, 0, 0), 0.0);
        assert!((ring_discard_pct(900, 25, 75) - 10.0).abs() < 1e-9);
        assert!(should_readback_v2(1));
        assert!(!should_readback_v2(2));
        assert!(!should_readback_v2(59));
        assert!(should_readback_v2(60));
        assert!(should_readback_v2(120));

        let mut w = [0u32; 128];
        w[0] = SHARC_MAGIC;
        w[2] = 10000;
        w[3] = 7200;
        w[4] = 5000;
        w[5] = 2200;
        w[6] = 9000;
        w[7] = 250;
        w[8] = 14000;
        w[9] = 4;
        w[10] = 2;
        w[11] = 84210;
        w[12] = 1234;
        w[13] = 60;
        w[14] = 512.50f32.to_bits();
        w[21] = 3500;
        w[25] = 2;
        w[26] = 52000;
        w[27] = 1800;
        w[28] = 640;
        w[29] = 412;
        w[30] = 9876;
        w[31] = 50000;
        w[32] = 12500;
        w[33] = 1024 * 15 + 512; // 15.50
        w[39] = 0.125f32.to_bits();
        w[40] = 8.0f32.to_bits();
        w[41] = 321;
        w[42] = 750;
        w[43] = 111;
        w[44] = 222;
        w[45] = 333;
        w[46] = 444;
        w[47] = 555;
        w[48] = 666;
        w[49] = 888;
        w[50] = 777;
        w[51] = 24;
        w[52] = 7;
        w[88] = 256.0f32.to_bits();
        w[89] = 0.00390625f32.to_bits();

        let (l1, l2) = format_v2_stats_lines(&w);
        assert_eq!(
            l1,
            "PT_SHARC_V2 stats epoch=60 queries=10000 hits=7200 y_hits=5000 w_hits=2200 ring_written=9000 ring_ovf=250 ring_throttled=750 ring_discard_pct=10.00% inserts=14000 drops=4 overflows=2 occupied=84210 evicted=1234 fp_scale=512.50 last_ring=3500 normal_refreshed=777"
        );
        assert_eq!(
            l2,
            "PT_SHARC_V2 emissive epoch=60 screen_splats=52000 em_splats=1800 glint_rej=321 em_voxels=640 nee_table=412 em_hits_g=9876 nee_att=50000 nee_hits=12500 nee_luma=15.50 exp_cur=[256.0000,0.0039] exp_tex=[0.1250,8.0000] own=[exact_y=111,temporal_t=222,spatial=666,sharc_y=333,screen_splat=888,sky=444,fallback=555] pl_count=24 dedup_pl=7"
        );

        // v3 header extensions [0xD4..0xF4): 64-bit NEE counters + forward/wave/capsule/ref_exp/features/sun_bound.
        assert!(SHARC_V2_STATS_BYTES >= 0xF4);
        w[53] = 2; // nee_attempts_hi -> (2 << 32) | 50000 = 8589984592
        w[54] = 1; // nee_hits_hi -> (1 << 32) | 12500 = 4294979796
        w[55] = 432; // forward_em_splats
        w[56] = 6144; // resolve_skipped_waves
        w[57] = 0x8000_0014; // pl_capsules_count: bit31 packed=1, count=20
        w[58] = 0.10f32.to_bits(); // nee_ref_exposure_y
        w[59] = 0x0003_000F; // v3_features (rev 3, all 4 bits set)
        w[60] = 12.75f32.to_bits(); // sun_e_over_pi
        let (_, l2_v3) = format_sharc_stats_lines(&w, true);
        assert!(l2_v3.contains("nee_att=8589984592 nee_hits=4294979796"), "{l2_v3}");
        assert!(
            l2_v3.ends_with(" fwd_em=432 skipped_waves=6144 pl_caps=20(packed=1) nee_ref_exp=0.1000 v3_feat=0x0003000f sun_bound=12.7500"),
            "{l2_v3}"
        );
    }

    #[test]
    fn srv_format_mappers_accept_typed_and_typeless_variants() {
        assert_eq!(
            hdr_srv_format(DXGI_FORMAT_R16G16B16A16_FLOAT),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(
            depth_srv_format(DXGI_FORMAT_R32G8X24_TYPELESS),
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        );
        assert_eq!(
            depth_srv_format(DXGI_FORMAT_D24_UNORM_S8_UINT),
            Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
        );
        assert_eq!(
            depth_srv_format(DXGI_FORMAT_D32_FLOAT),
            Some(DXGI_FORMAT_R32_FLOAT)
        );
        assert_eq!(
            diff_norm_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM)
        );
        assert_eq!(
            exp_srv_format(DXGI_FORMAT_R32G32B32A32_FLOAT),
            Some(DXGI_FORMAT_R32G32B32A32_FLOAT)
        );
        assert_eq!(
            gb0_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, &[]),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
        );
        assert_eq!(
            gb0_srv_format(DXGI_FORMAT_R8G8B8A8_TYPELESS, &[]),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
        );
        assert_eq!(
            gb0_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM, &[29]),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
        );
        assert_eq!(
            gb_ext_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM, &[]),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM)
        );
        assert_eq!(
            gb_ext_srv_format(DXGI_FORMAT_R8G8B8A8_TYPELESS, &[]),
            Some(DXGI_FORMAT_R8G8B8A8_UNORM)
        );
        assert_eq!(gb_ext_srv_format(DXGI_FORMAT_R16G16B16A16_FLOAT, &[]), None);
        assert_eq!(hdr_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
        assert_eq!(depth_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
    }

    #[test]
    fn true_emissive_flag_and_gbuf_dump_payload_match_spec() {
        // v2 splat flags remain exact (0x00 / 0x10) regardless of hybrid_emissive.
        assert_eq!(effective_splat_flags(0, false, false, true), 0);
        assert_eq!(effective_splat_flags(0, true, false, true), 0x10);
        assert_eq!(effective_splat_flags(0x2, true, false, true), 0x12);
        // v3 splat flags default to 0x70 (TRUE_EMISSIVE | HYBRID_EMISSIVE | FWD_NEEDS_SUN_BOUND),
        // and fall back to 0x10 when PT_HYBRID_EMISSIVE=0.
        assert_eq!(effective_splat_flags(0, true, true, true), 0x70);
        assert_eq!(effective_splat_flags(0, true, true, false), 0x10);
        assert_eq!(effective_splat_flags(0, false, true, true), 0x00);
        assert_eq!(effective_splat_flags(0x2, true, true, true), 0x72);
        // v2 vs v3 Update/Resolve CB flags (0x08 vs 0x18 when dedup_pl=1, 0x00 when dedup_pl=0).
        assert_eq!(effective_v2_cb_flags(false, true, false), 0x08);
        assert_eq!(effective_v2_cb_flags(false, false, false), 0x00);
        assert_eq!(effective_v2_cb_flags(true, true, false), 0x0C);
        assert_eq!(effective_v2_cb_flags(false, true, true), 0x18);
        assert_eq!(effective_v2_cb_flags(false, false, true), 0x00);
        assert_eq!(effective_v2_cb_flags(true, true, true), 0x1C);

        // 2x2 texture with 256-byte row pitch stripped cleanly to tight 16-byte header + 16-byte payload
        let mut src = vec![0u8; 512];
        src[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        src[256..264].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        let p0 = build_gbuf_payload(GBUF_MAGIC_GB0, 2, 2, 3075, &src, 256);
        assert_eq!(p0.len(), 16 + 16);
        assert_eq!(&p0[0..4], b"PGB0");
        let u32_at = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        assert_eq!(u32_at(&p0, 0), 0x3042_4750);
        assert_eq!(u32_at(&p0, 4), 2);
        assert_eq!(u32_at(&p0, 8), 2);
        assert_eq!(u32_at(&p0, 12), 3075);
        assert_eq!(&p0[16..], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);

        let pe = build_gbuf_payload(GBUF_MAGIC_GBEXT, 2, 2, 3075, &src, 256);
        assert_eq!(&pe[0..4], b"PGBE");
        assert_eq!(u32_at(&pe, 0), 0x4542_4750);
    }

    #[test]
    fn no_probe_fallback_sets_bit12_and_clears_sharc_and_nee_bits() {
        let base = 0x0003_0070u32; // arbitrary region/escape/light bits
        // Normal Stage 1 SHaRC arming
        assert_eq!(
            apply_gather_arm_bits(base, true, false, false),
            base | SHARC_ARM_BIT
        );
        // Normal Stage 2 SHaRC + Emissive NEE arming
        assert_eq!(
            apply_gather_arm_bits(base, true, true, false),
            base | SHARC_ARM_BIT | SHARC_EMISSIVE_NEE_BIT
        );
        // Neither armed
        assert_eq!(apply_gather_arm_bits(base, false, false, false), base);
        // PT_NO_PROBE_FALLBACK=1 forces 0x1000 on and clears 0x6000 even if armed or pre-set
        let pre_armed = base | SHARC_ARM_BIT | SHARC_EMISSIVE_NEE_BIT;
        let out = apply_gather_arm_bits(pre_armed, true, true, true);
        assert_eq!(out & SHARC_NO_PROBE_FALLBACK_BIT, SHARC_NO_PROBE_FALLBACK_BIT);
        assert_eq!(out & (SHARC_ARM_BIT | SHARC_EMISSIVE_NEE_BIT), 0);
        assert_eq!(out, base | SHARC_NO_PROBE_FALLBACK_BIT);
    }

    #[test]
    fn live_mode_three_way_cycle_with_and_without_sharc() {
        assert_eq!(next_live_mode(2, true), 1);
        assert_eq!(next_live_mode(1, true), 0);
        assert_eq!(next_live_mode(0, true), 2);
        assert_eq!(next_live_mode(2, false), 0);
        assert_eq!(next_live_mode(1, false), 0);
        assert_eq!(next_live_mode(0, false), 1);
        assert_eq!(live_mode_label(2, true).0, "Custom PT + Live SHaRC");
        assert_eq!(live_mode_label(1, true).0, "Custom PT (no SHaRC)");
        assert_eq!(live_mode_label(0, true).0, "Stock Game GI (PT off)");
    }
}
