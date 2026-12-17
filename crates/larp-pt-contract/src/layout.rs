//! The `u247` (`RWByteAddressBuffer hmCache`) layout contract and the
//! `hmArgs.y` feature-bit registry.
//!
//! [`BufferLayout::validate`] runs before any D3D12 allocation and enforces:
//! every region has `size > 0`; `align` is a power of two and at least 256
//! (only [`RegionAccess::SubHeader`] regions may be byte-aligned);
//! `offset % align == 0`; no two regions overlap; `offset + size <=
//! total_bytes`; and `total_bytes < u32::MAX` (4 GiB), a multiple of 4.
//!
//! # Canonical collision-free contract
//!
//! | `hmArgs.y` bit | mask     | name                 |
//! |---------------:|----------|----------------------|
//! | 0..=6          | `0x007F` | (reserved: G env/view flags; `draw.rs` / `2dc364df`) |
//! | 7..=9          | `0x0380` | (free for future `hmArgs.y` feature bits) |
//! | 10             | `0x0400` | `PT_SPECULAR_ARM`    |
//! | 11             | `0x0800` | `HS_ARM`             |
//! | 12             | `0x1000` | `NO_PROBE_FALLBACK`  |
//! | 13             | `0x2000` | `SHARC_EMISSIVE_NEE` |
//! | 14             | `0x4000` | `SHARC_ARM`          |
//! | 15             | `0x8000` | `PT_PICTURE`         |
//! | 16..=31        | `0xFFFF_0000` | (reserved: interior region count `n << 16`, `n in 1..=8192`, `draw.rs:8711` / `G:2112`) |
//!
//! HybridShift's offline spec put `HS_ARM_BIT` on bit 13 (`0x2000`, already
//! `SHARC_EMISSIVE_NEE`) and its buffer tail at `0x1644_0800`, inside SHaRC
//! v2's `0x1404_0600..0x1704_9800`. The canonical layout moves the arm bit to
//! bit 11 and rebases the tail to [`HS_BASE`] = `0x1704_9800`, directly after
//! SHaRC v2, keeping every HybridShift-relative offset unchanged.
use crate::error::{FeatureBitError, LayoutError};

/// Minimum placement alignment of a D3D12 UAV/CBV region.
pub const D3D12_REGION_ALIGN: u64 = 256;
/// `total_bytes` must stay strictly below this (4 GiB, `u32::MAX`).
pub const TOTAL_BYTES_LIMIT: u64 = u32::MAX as u64;

/// Who may touch a region. Stored in manifests by [`RegionAccess::as_str`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegionAccess {
    /// Read and written by shaders (the normal case).
    ReadWrite,
    /// Written by host/compute passes, only read by the gather shaders.
    ReadOnly,
    /// Never bound to a shader; host readback or bookkeeping only.
    HostOnly,
    /// Allocated but unused by this pack, so offsets stay identical across packs.
    Reserved,
    /// An explicit byte-aligned sub-header; the only kind allowed `align < 256`.
    SubHeader,
}

impl RegionAccess {
    pub const ALL: [Self; 5] = [Self::ReadWrite, Self::ReadOnly, Self::HostOnly, Self::Reserved, Self::SubHeader];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadWrite => "read_write",
            Self::ReadOnly => "read_only",
            Self::HostOnly => "host_only",
            Self::Reserved => "reserved",
            Self::SubHeader => "sub_header",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.as_str() == text)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferRegion {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub align: u64,
    pub access: RegionAccess,
}

impl BufferRegion {
    pub fn new(name: &str, offset: u64, size: u64, align: u64, access: RegionAccess) -> Self {
        Self { name: name.to_owned(), offset, size, align, access }
    }

    /// Exclusive end offset, or `None` on overflow.
    pub fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.size)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferLayout {
    pub total_bytes: u64,
    pub regions: Vec<BufferRegion>,
}

pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && name.bytes().all(|b| (0x21..0x7f).contains(&b))
}

impl BufferLayout {
    /// The pre-allocation validator. `Ok` means the layout may be allocated
    /// as exactly `total_bytes` bytes.
    pub fn validate(&self) -> Result<(), LayoutError> {
        let total = self.total_bytes;
        if total >= TOTAL_BYTES_LIMIT {
            return Err(LayoutError::TotalTooLarge { total });
        }
        if !total.is_multiple_of(4) {
            return Err(LayoutError::TotalNotWordMultiple { total });
        }
        if total == 0 && !self.regions.is_empty() {
            return Err(LayoutError::ZeroTotalWithRegions { regions: self.regions.len() });
        }
        for (i, r) in self.regions.iter().enumerate() {
            let name = || r.name.clone();
            if !valid_name(&r.name) {
                return Err(LayoutError::InvalidName);
            }
            if self.regions[..i].iter().any(|p| p.name == r.name) {
                return Err(LayoutError::DuplicateName { name: name() });
            }
            if r.size == 0 {
                return Err(LayoutError::EmptyRegion { name: name() });
            }
            if !r.align.is_power_of_two() {
                return Err(LayoutError::AlignNotPowerOfTwo { name: name(), align: r.align });
            }
            if r.align < D3D12_REGION_ALIGN && r.access != RegionAccess::SubHeader {
                return Err(LayoutError::AlignTooSmall { name: name(), align: r.align });
            }
            if !r.offset.is_multiple_of(r.align) {
                return Err(LayoutError::Misaligned { name: name(), offset: r.offset, align: r.align });
            }
            let Some(end) = r.end() else {
                return Err(LayoutError::OffsetOverflow { name: name(), offset: r.offset, size: r.size });
            };
            if end > total {
                return Err(LayoutError::OutOfBounds { name: name(), end, total });
            }
        }
        // Ends were proven not to overflow above.
        let mut sorted: Vec<&BufferRegion> = self.regions.iter().collect();
        sorted.sort_by_key(|r| (r.offset, r.offset + r.size));
        for pair in sorted.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if a.offset + a.size > b.offset {
                return Err(LayoutError::Overlap {
                    a: a.name.clone(),
                    a_start: a.offset,
                    a_end: a.offset + a.size,
                    b: b.name.clone(),
                    b_start: b.offset,
                    b_end: b.offset + b.size,
                });
            }
        }
        Ok(())
    }

    pub fn region(&self, name: &str) -> Option<&BufferRegion> {
        self.regions.iter().find(|r| r.name == name)
    }

    fn of(total_bytes: u64, parts: &[&[(&str, u64, u64, RegionAccess)]]) -> Self {
        let regions = parts
            .iter()
            .flat_map(|p| p.iter())
            .map(|&(name, offset, size, access)| BufferRegion::new(name, offset, size, D3D12_REGION_ALIGN, access))
            .collect();
        Self { total_bytes, regions }
    }

    /// Wide near queue only (`pt_near.rs` `SECOND`): every non-split profile.
    pub fn near() -> Self {
        Self::of(NEAR_TOTAL_BYTES, &[BASE])
    }
    /// Dual A/B split queues (`SPLIT_BYTES`).
    pub fn split() -> Self {
        Self::of(SPLIT_BYTES, &[BASE, SPLIT_B])
    }
    /// Split + SHaRC v1 (`splitreplaywsharc[meter]`).
    pub fn sharc_v1() -> Self {
        Self::of(SHARC_V1_TOTAL_BYTES, &[BASE, SPLIT_B, SHARC_V1])
    }
    /// Split + SHaRC v2 with the emissive NEE and `plRecords` tables.
    pub fn sharc_v2() -> Self {
        Self::of(SHARC_V2_TOTAL_BYTES, &[BASE, SPLIT_B, SHARC_V2])
    }
    /// The canonical collision-free layout: SHaRC v2 followed by the
    /// HybridShift tail rebased to [`HS_BASE`].
    pub fn sharc_v2_hybridshift() -> Self {
        let mut layout = Self::of(HS_END, &[BASE, SPLIT_B, SHARC_V2]);
        layout.regions.extend(hybridshift_regions(HS_BASE));
        layout
    }
    /// HybridShift exactly as its offline spec placed it (tail at
    /// `0x1644_0800`). Kept only so the collision stays reproducible: this
    /// layout must never validate.
    pub fn legacy_hybridshift_colliding() -> Self {
        let mut layout = Self::of(HS_LEGACY_BASE + HS_TOTAL_BYTES, &[BASE, SPLIT_B, SHARC_V2]);
        layout.regions.extend(hybridshift_regions(HS_LEGACY_BASE));
        layout
    }
}

use RegionAccess::{HostOnly, ReadOnly, ReadWrite};

/// Start of the first near replay queue (`PT_NEAR_BASE`).
pub const NEAR_BASE: u64 = 0x0d60_0600;
/// Bytes of one near replay queue.
pub const NEAR_QUEUE_BYTES: u64 = 0x0352_0000;
/// End of queue A; total of every non-split profile.
pub const NEAR_TOTAL_BYTES: u64 = 0x10b2_0600;
/// End of queue B; total of the split profiles and start of SHaRC.
pub const SPLIT_BYTES: u64 = 0x1404_0600;
pub const SHARC_V1_TOTAL_BYTES: u64 = 0x1644_0700;
pub const SHARC_V2_TOTAL_BYTES: u64 = 0x1704_9800;
/// Size of the HybridShift block (`HS_TOTAL_BYTES`).
pub const HS_TOTAL_BYTES: u64 = 0x0440_4E00;
/// HybridShift base in its offline spec; overlaps SHaRC v2.
pub const HS_LEGACY_BASE: u64 = 0x1644_0800;
/// Canonical rebased HybridShift base: immediately after SHaRC v2.
pub const HS_BASE: u64 = SHARC_V2_TOTAL_BYTES;
/// End of the canonical combined layout (`0x1B44_E600`).
pub const HS_END: u64 = HS_BASE + HS_TOTAL_BYTES;
/// HybridShift sub-region offsets relative to [`HS_BASE`].
pub const HS_OFF_STATS: u64 = 0x0000_0000;
pub const HS_OFF_MATCH_STATS: u64 = 0x0000_0100;
pub const HS_STATS_READBACK_BYTES: u64 = 0x0000_0200;
pub const HS_OFF_RESERVOIRS: u64 = 0x0044_4E00;

const BASE: &[(&str, u64, u64, RegionAccess)] = &[
    ("pt_material_base", 0, NEAR_BASE, ReadWrite),
    ("near_queue_a", NEAR_BASE, NEAR_QUEUE_BYTES, ReadWrite),
];
const SPLIT_B: &[(&str, u64, u64, RegionAccess)] = &[("near_queue_b", NEAR_TOTAL_BYTES, NEAR_QUEUE_BYTES, ReadWrite)];
const SHARC_V1: &[(&str, u64, u64, RegionAccess)] = &[
    ("sharc_stats_header", 0x1404_0600, 0x100, ReadWrite),
    ("sharc_sample_ring", 0x1404_0700, 0x0040_0000, ReadWrite),
    ("sharc_hash_keys", 0x1444_0700, 0x0080_0000, ReadWrite),
    ("sharc_accumulators", 0x14C4_0700, 0x0100_0000, ReadWrite),
    ("sharc_resolved", 0x15C4_0700, 0x0080_0000, ReadOnly),
];
const SHARC_V2: &[(&str, u64, u64, RegionAccess)] = &[
    ("sharc_v2_stats_header", 0x1404_0600, 0x200, ReadWrite),
    ("sharc_v2_sample_ring", 0x1404_0800, 0x0100_0000, ReadWrite),
    ("sharc_v2_hash_keys", 0x1504_0800, 0x0080_0000, ReadWrite),
    ("sharc_v2_accumulators", 0x1584_0800, 0x0100_0000, ReadWrite),
    ("sharc_v2_resolved", 0x1684_0800, 0x0080_0000, ReadOnly),
    ("sharc_v2_emissive_table", 0x1704_0800, 0x8000, ReadOnly),
    ("sharc_v2_pl_table", 0x1704_8800, 0x1000, ReadWrite),
];
/// HybridShift regions relative to its base (`hybrid_shift_layout.hlsli`).
const HS_RELATIVE: &[(&str, u64, u64, RegionAccess)] = &[
    ("hs_shift_stats_header", HS_OFF_STATS, 0x100, ReadWrite),
    ("hs_match_stats_header", HS_OFF_MATCH_STATS, 0x100, HostOnly),
    ("hs_cam_sun_ring", 0x0000_0200, 0x400, ReadWrite),
    ("hs_pl_raw_snapshots", 0x0000_0600, 0x0004_0000, HostOnly),
    ("hs_pl_fingerprints", 0x0004_0600, 0x8000, HostOnly),
    ("hs_pl_id_maps", 0x0004_8600, 0x800, HostOnly),
    ("hs_tile_meta_sideband", 0x0004_8E00, 0x003F_C000, ReadWrite),
    ("hs_pt_reservoir_buffers", HS_OFF_RESERVOIRS, 0x03FC_0000, ReadWrite),
];

/// The eight HybridShift regions placed at `base`.
pub fn hybridshift_regions(base: u64) -> Vec<BufferRegion> {
    HS_RELATIVE
        .iter()
        .map(|&(name, rel, size, access)| BufferRegion::new(name, base + rel, size, D3D12_REGION_ALIGN, access))
        .collect()
}

const _: () = assert!(NEAR_BASE + NEAR_QUEUE_BYTES == NEAR_TOTAL_BYTES);
const _: () = assert!(NEAR_TOTAL_BYTES + NEAR_QUEUE_BYTES == SPLIT_BYTES);
const _: () = assert!(HS_BASE == 0x1704_9800 && HS_BASE.is_multiple_of(D3D12_REGION_ALIGN));
const _: () = assert!(HS_END == 0x1B44_E600 && HS_END < TOTAL_BYTES_LIMIT);
const _: () = assert!(HS_LEGACY_BASE + HS_TOTAL_BYTES == 0x1A84_5600);

/// First bit of the `hmArgs.y` interior region count (`n << 16`, `n in 1..=8192`).
/// Verified in `draw.rs:8709-8711` and `2dc364df`/`940c2635` (`hmArgs.y >> 16u`).
/// No new `hmArgs.y` feature bit may be assigned at or above this bit.
pub const HM_ARGS_REGION_COUNT_SHIFT: u32 = 16;
/// Mask of `hmArgs.y` bits owned by the interior region count (`16..=31`).
pub const HM_ARGS_REGION_COUNT_MASK: u32 = 0xFFFF_0000;
/// Mask of `hmArgs.y` low bits (`0..=6`) owned by the `G` gather env/view flags:
/// `0..=1` (`db` stride index), `2` (sun valid), `3` (camera sky),
/// `4` (far TLAS), `5` (volume TLAS), `6` (local lights).
pub const HM_ARGS_G_ENV_LOW_MASK: u32 = 0x007F;
/// Remaining unassigned `hmArgs.y` feature bits (`7..=9`) below `PT_SPECULAR_ARM`.
pub const HM_ARGS_FREE_FEATURE_BITS_MASK: u32 = 0x0380;

/// Canonical `hmArgs.y` bit indices.
/// Reserved runtime feature bit to arm path-traced indirect specular (reflections).
/// Strictly below [`HM_ARGS_REGION_COUNT_SHIFT`] (16) and above [`HM_ARGS_G_ENV_LOW_MASK`] (0..=6).
pub const PT_SPECULAR_ARM_BIT: u32 = 10;
pub const HS_ARM_BIT: u32 = 11;
pub const NO_PROBE_FALLBACK_BIT: u32 = 12;
pub const SHARC_EMISSIVE_NEE_BIT: u32 = 13;
pub const SHARC_ARM_BIT: u32 = 14;
pub const PT_PICTURE_BIT: u32 = 15;
/// Legacy reservation for `CHAR_ONLY` (`plRecords +24 bit 17`) lights.
///
/// **WARNING (pre-existing collision):** bit 16 overlaps [`HM_ARGS_REGION_COUNT_MASK`]
/// (`draw.rs:8711`, `hmArgs.y >> 16u` in `G`). It is kept here only so existing
/// `direct01` ABI tests remain stable; `pt_direct_di` MUST NOT write this bit into
/// `hmArgs.y` and MUST use [`DIRECT_FLAG_CHAR_ONLY_LIGHTS_BIT`] in `PtDirectDiCB.flags`.
pub const DIRECT_CHAR_ONLY_LIGHTS_BIT: u32 = 16;
/// Bit HybridShift's offline spec used for `HS_ARM_BIT` (collides with NEE).
pub const HS_ARM_LEGACY_BIT: u32 = 13;

/// Canonical `PtDirectDiCB.flags` bit indices (dedicated direct-PT CBV, zero `u247` overlap).
pub const DIRECT_FLAG_ENABLE_SUN_BIT: u32 = 0;
pub const DIRECT_FLAG_ENABLE_LOCAL_BIT: u32 = 1;
/// Matches `DIRECT_CHAR_ONLY_LIGHTS` semantics: default ON (`1 << 2 = 0x0004`);
/// when `0`, skips `plRecords` with `(+24) & (1u << 17)`.
pub const DIRECT_FLAG_CHAR_ONLY_LIGHTS_BIT: u32 = 2;

/// Canonical `PtSpecularCB.flags` bit index (future standalone PT specular CBV).
pub const SPECULAR_FLAG_ARM_BIT: u32 = 0;

/// The canonical name/bit table, ascending by bit.
pub const CANONICAL_FEATURE_BITS: [(&str, u32); 7] = [
    ("PT_SPECULAR_ARM", PT_SPECULAR_ARM_BIT),
    ("HS_ARM", HS_ARM_BIT),
    ("NO_PROBE_FALLBACK", NO_PROBE_FALLBACK_BIT),
    ("SHARC_EMISSIVE_NEE", SHARC_EMISSIVE_NEE_BIT),
    ("SHARC_ARM", SHARC_ARM_BIT),
    ("PT_PICTURE", PT_PICTURE_BIT),
    ("DIRECT_CHAR_ONLY_LIGHTS", DIRECT_CHAR_ONLY_LIGHTS_BIT),
];

/// A set of named `hmArgs.y` bits with no bit and no name used twice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeatureBitRegistry {
    entries: Vec<(String, u32)>,
}

impl FeatureBitRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// The canonical collision-free assignment.
    pub fn canonical() -> Self {
        Self { entries: CANONICAL_FEATURE_BITS.iter().map(|&(n, b)| (n.to_owned(), b)).collect() }
    }

    /// SHaRC's bits plus `HS_ARM` on its offline-spec bit 13. Always fails
    /// with [`FeatureBitError::BitCollision`]; kept to reproduce the bug.
    pub fn legacy_hybridshift_colliding() -> Result<Self, FeatureBitError> {
        let mut reg = Self::new();
        reg.register("NO_PROBE_FALLBACK", NO_PROBE_FALLBACK_BIT)?;
        reg.register("SHARC_EMISSIVE_NEE", SHARC_EMISSIVE_NEE_BIT)?;
        reg.register("SHARC_ARM", SHARC_ARM_BIT)?;
        reg.register("HS_ARM", HS_ARM_LEGACY_BIT)?;
        Ok(reg)
    }

    pub fn register(&mut self, name: &str, bit: u32) -> Result<(), FeatureBitError> {
        let well_formed = !name.is_empty()
            && name.len() <= 64
            && name.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            && name.as_bytes()[0].is_ascii_uppercase();
        if !well_formed {
            return Err(FeatureBitError::InvalidName);
        }
        if bit >= 32 {
            return Err(FeatureBitError::BitOutOfRange { name: name.to_owned(), bit });
        }
        if let Some((existing, _)) = self.entries.iter().find(|(_, b)| *b == bit) {
            return Err(FeatureBitError::BitCollision {
                bit,
                mask: 1 << bit,
                existing: existing.clone(),
                new: name.to_owned(),
            });
        }
        if let Some((_, existing)) = self.entries.iter().find(|(n, _)| n == name) {
            return Err(FeatureBitError::DuplicateName { name: name.to_owned(), existing: *existing, new: bit });
        }
        self.entries.push((name.to_owned(), bit));
        Ok(())
    }

    /// Registers a new `hmArgs.y` feature bit, rejecting bits owned by the
    /// `G` env/view flags (`0..=6`) and the interior region count (`16..=31`).
    pub fn register_hm_args(&mut self, name: &str, bit: u32) -> Result<(), FeatureBitError> {
        if bit >= 32 {
            return Err(FeatureBitError::BitOutOfRange { name: name.to_owned(), bit });
        }
        let mask = 1u32 << bit;
        if bit >= HM_ARGS_REGION_COUNT_SHIFT {
            return Err(FeatureBitError::ReservedBit {
                name: name.to_owned(),
                bit,
                mask,
                reason: "hmArgs.y bits 16..=31 hold the interior region count (n << 16)",
            });
        }
        if (mask & HM_ARGS_G_ENV_LOW_MASK) != 0 {
            return Err(FeatureBitError::ReservedBit {
                name: name.to_owned(),
                bit,
                mask,
                reason: "hmArgs.y bits 0..=6 hold G gather env/view flags",
            });
        }
        self.register(name, bit)
    }

    pub fn entries(&self) -> &[(String, u32)] {
        &self.entries
    }

    pub fn bit_of(&self, name: &str) -> Option<u32> {
        self.entries.iter().find(|(n, _)| n == name).map(|(_, b)| *b)
    }

    pub fn name_of(&self, bit: u32) -> Option<&str> {
        self.entries.iter().find(|(_, b)| *b == bit).map(|(n, _)| n.as_str())
    }

    /// OR of every registered bit.
    pub fn mask(&self) -> u32 {
        self.entries.iter().fold(0, |m, (_, b)| m | (1 << b))
    }

    /// Checks a pack's declared `(name, bit)` list: no duplicates, and every
    /// entry is a canonical name on its canonical bit. Returns the mask.
    pub fn check_declared(declared: &[(String, u32)]) -> Result<u32, FeatureBitError> {
        let canonical = Self::canonical();
        let mut seen = Self::new();
        for (name, bit) in declared {
            seen.register(name, *bit)?;
            match canonical.bit_of(name) {
                None => return Err(FeatureBitError::UnknownFeature { name: name.clone() }),
                Some(expected) if expected != *bit => {
                    return Err(FeatureBitError::NonCanonicalBit { name: name.clone(), expected, found: *bit });
                }
                Some(_) => {}
            }
        }
        Ok(seen.mask())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_layouts_validate_and_match_the_snapshot_totals() {
        for (layout, total, regions) in [
            (BufferLayout::near(), 0x10b2_0600_u64, 2),
            (BufferLayout::split(), 0x1404_0600, 3),
            (BufferLayout::sharc_v1(), 373_556_992, 8),
            (BufferLayout::sharc_v2(), 386_177_024, 10),
            (BufferLayout::sharc_v2_hybridshift(), 0x1B44_E600, 18),
        ] {
            assert_eq!(layout.validate(), Ok(()));
            assert_eq!((layout.total_bytes, layout.regions.len()), (total, regions));
            // Canonical layouts are gap-free from 0 to total_bytes.
            let mut at = 0;
            for r in &layout.regions {
                assert_eq!(r.offset, at, "{}", r.name);
                at += r.size;
            }
            assert_eq!(at, total);
        }
        assert_eq!(HS_RELATIVE.iter().map(|r| r.2).sum::<u64>(), HS_TOTAL_BYTES);
    }

    #[test]
    fn canonical_feature_bits_are_collision_free() {
        let reg = FeatureBitRegistry::canonical();
        assert_eq!(reg.mask(), 0x1_FC00);
        assert_eq!(reg.bit_of("PT_SPECULAR_ARM"), Some(10));
        assert_eq!(reg.bit_of("HS_ARM"), Some(11));
        assert_eq!(reg.name_of(13), Some("SHARC_EMISSIVE_NEE"));
        assert_eq!(reg.bit_of("DIRECT_CHAR_ONLY_LIGHTS"), Some(16));
        assert_eq!(1u32 << DIRECT_FLAG_CHAR_ONLY_LIGHTS_BIT, 0x0004);
        assert_eq!(1u32 << SPECULAR_FLAG_ARM_BIT, 0x0001);
        let mut rebuilt = FeatureBitRegistry::new();
        for (name, bit) in CANONICAL_FEATURE_BITS {
            rebuilt.register(name, bit).unwrap();
        }
        assert_eq!(rebuilt, reg);
    }
}
