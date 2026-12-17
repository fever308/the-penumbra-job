//! Pre-allocation `u247` validation and the `hmArgs.y` feature-bit registry,
//! including the two HybridShift collisions and their canonical resolution.
use larp_pt_contract::error::{FeatureBitError, LayoutError};
use larp_pt_contract::layout::{
    self, BufferLayout, BufferRegion, FeatureBitRegistry, RegionAccess, hybridshift_regions,
};

fn region(name: &str, offset: u64, size: u64) -> BufferRegion {
    BufferRegion::new(name, offset, size, 256, RegionAccess::ReadWrite)
}

fn layout(total_bytes: u64, regions: Vec<BufferRegion>) -> BufferLayout {
    BufferLayout { total_bytes, regions }
}

#[test]
fn overlapping_regions_are_rejected() {
    let cases = [
        (region("a", 0, 0x300), region("b", 0x200, 0x100)), // partial
        (region("a", 0, 0x1000), region("b", 0x100, 0x100)), // contained
        (region("a", 0x100, 0x100), region("b", 0x100, 0x100)), // identical
        (region("a", 0x100, 0x200), region("b", 0x100, 0x100)), // same start
    ];
    for (a, b) in cases {
        for regions in [vec![a.clone(), b.clone()], vec![b.clone(), a.clone()]] {
            let result = layout(0x10000, regions).validate();
            assert!(matches!(result, Err(LayoutError::Overlap { .. })), "{result:?}");
        }
    }
    // Touching regions do not overlap.
    assert_eq!(layout(0x200, vec![region("a", 0, 0x100), region("b", 0x100, 0x100)]).validate(), Ok(()));
    // An overlap hidden between non-adjacent declarations is still found.
    let hidden = layout(0x10000, vec![region("a", 0, 0x100), region("c", 0x400, 0x100), region("b", 0x80 * 2, 0x400)]);
    assert!(matches!(hidden.validate(), Err(LayoutError::Overlap { a, b, .. }) if a == "b" && b == "c"));
}

#[test]
fn size_alignment_and_bounds_are_enforced() {
    let one = |r: BufferRegion| layout(0x1000_0000, vec![r]).validate();
    assert!(matches!(one(region("z", 0, 0)), Err(LayoutError::EmptyRegion { .. })));
    assert!(matches!(one(region("m", 0x180, 0x100)), Err(LayoutError::Misaligned { offset: 0x180, align: 256, .. })));
    for align in [0, 3, 255, 257, 768] {
        let r = BufferRegion::new("p", 0, 0x100, align, RegionAccess::ReadWrite);
        assert!(matches!(one(r), Err(LayoutError::AlignNotPowerOfTwo { .. })), "{align}");
    }
    for align in [1, 4, 16, 128] {
        let r = BufferRegion::new("s", 0x400, 0x40, align, RegionAccess::ReadWrite);
        assert!(matches!(one(r.clone()), Err(LayoutError::AlignTooSmall { .. })), "{align}");
        // Only an explicit sub-header may be byte-aligned.
        assert_eq!(one(BufferRegion { access: RegionAccess::SubHeader, ..r }), Ok(()), "{align}");
    }
    let sub = BufferRegion::new("s", 0x404, 0x10, 16, RegionAccess::SubHeader);
    assert!(matches!(one(sub), Err(LayoutError::Misaligned { .. })));
    assert_eq!(one(BufferRegion::new("big", 0x1000, 0x1000, 4096, RegionAccess::HostOnly)), Ok(()));

    assert!(matches!(layout(0x1ff, vec![]).validate(), Err(LayoutError::TotalNotWordMultiple { .. })));
    assert!(matches!(layout(0x200, vec![region("o", 0x100, 0x200)]).validate(), Err(LayoutError::OutOfBounds { end: 0x300, total: 0x200, .. })));
    assert!(matches!(layout(0, vec![region("o", 0, 0x100)]).validate(), Err(LayoutError::ZeroTotalWithRegions { regions: 1 })));
    assert_eq!(layout(0, vec![]).validate(), Ok(()));
    let overflow = BufferRegion::new("w", u64::MAX - 0xff, 0x200, 256, RegionAccess::ReadWrite);
    assert!(matches!(one(overflow), Err(LayoutError::OffsetOverflow { .. })));
    assert!(matches!(one(region("", 0, 0x100)), Err(LayoutError::InvalidName)));
    assert!(matches!(one(region("has space", 0, 0x100)), Err(LayoutError::InvalidName)));
    let dup = layout(0x1000, vec![region("d", 0, 0x100), region("d", 0x100, 0x100)]);
    assert!(matches!(dup.validate(), Err(LayoutError::DuplicateName { .. })));
}

#[test]
fn allocations_of_four_gib_or_more_are_rejected() {
    for total in [u32::MAX as u64, 1 << 32, (1 << 32) + 0x100, u64::MAX - 3] {
        assert!(matches!(layout(total, vec![]).validate(), Err(LayoutError::TotalTooLarge { .. })), "{total:#x}");
    }
    // The limit wins even when every region is otherwise fine.
    let five_gib = layout(5 << 30, vec![region("a", 0, 1 << 30), region("b", 4 << 30, 1 << 30)]);
    assert_eq!(five_gib.validate(), Err(LayoutError::TotalTooLarge { total: 5 << 30 }));
    // The largest acceptable total: below u32::MAX and a multiple of 4.
    assert_eq!(layout(0xFFFF_FFFC, vec![region("a", 0xFFFF_FE00, 0x100)]).validate(), Ok(()));
}

#[test]
fn hybridshift_offline_layout_collides_with_sharc_v2() {
    assert_eq!(layout::HS_LEGACY_BASE, 0x1644_0800);
    // 0x1644_0800 lies inside SHaRC v2's 0x1404_0600..0x1704_9800.
    assert!((layout::SPLIT_BYTES..layout::SHARC_V2_TOTAL_BYTES).contains(&layout::HS_LEGACY_BASE));
    let legacy = BufferLayout::legacy_hybridshift_colliding();
    assert_eq!(legacy.total_bytes, 0x1A84_5600, "the spec's u247_end_total");
    match legacy.validate() {
        Err(LayoutError::Overlap { a, a_end, b, b_start, .. }) => {
            assert_eq!((a.as_str(), a_end), ("sharc_v2_accumulators", 0x1684_0800));
            assert_eq!((b.as_str(), b_start), ("hs_shift_stats_header", 0x1644_0800));
        }
        other => panic!("the offline HybridShift layout must overlap SHaRC v2, got {other:?}"),
    }
    // Every HybridShift region placed at the legacy base overlaps a SHaRC v2 region.
    let sharc = BufferLayout::sharc_v2();
    for hs in hybridshift_regions(layout::HS_LEGACY_BASE) {
        let hits = sharc.regions.iter().filter(|s| s.offset < hs.offset + hs.size && hs.offset < s.offset + s.size).count();
        assert!(hits >= 1, "{}", hs.name);
    }
    // It did not even clear SHaRC v1 by more than one 256-byte slot.
    assert_eq!(layout::HS_LEGACY_BASE - layout::SHARC_V1_TOTAL_BYTES, 0x100);
}

#[test]
fn rebased_hybridshift_layout_is_collision_free() {
    let combined = BufferLayout::sharc_v2_hybridshift();
    assert_eq!(combined.validate(), Ok(()));
    assert_eq!(layout::HS_BASE, 0x1704_9800);
    assert_eq!(layout::HS_BASE, BufferLayout::sharc_v2().total_bytes, "immediately after SHaRC v2");
    assert_eq!(layout::HS_BASE % 256, 0);
    assert_eq!(combined.total_bytes, 0x1B44_E600);
    assert!(combined.total_bytes < u32::MAX as u64);
    let expected = [
        ("hs_shift_stats_header", 0x1704_9800_u64, 256_u64),
        ("hs_match_stats_header", 0x1704_9900, 256),
        ("hs_cam_sun_ring", 0x1704_9A00, 1024),
        ("hs_pl_raw_snapshots", 0x1704_9E00, 262_144),
        ("hs_pl_fingerprints", 0x1708_9E00, 32_768),
        ("hs_pl_id_maps", 0x1709_1E00, 2048),
        ("hs_tile_meta_sideband", 0x1709_2600, 4_177_920),
        ("hs_pt_reservoir_buffers", 0x1748_E600, 66_846_720),
    ];
    for (name, offset, size) in expected {
        let r = combined.region(name).unwrap();
        assert_eq!((r.offset, r.size, r.align), (offset, size, 256), "{name}");
        assert_eq!(r.offset % 256, 0);
        // Relative offsets are unchanged from the offline spec.
        let legacy = hybridshift_regions(layout::HS_LEGACY_BASE).into_iter().find(|l| l.name == name).unwrap();
        assert_eq!(r.offset - layout::HS_BASE, legacy.offset - layout::HS_LEGACY_BASE);
    }
    assert_eq!(expected.iter().map(|e| e.2).sum::<u64>(), layout::HS_TOTAL_BYTES);
    assert_eq!(layout::HS_TOTAL_BYTES, 71_323_136);
    // The SHaRC v2 prefix of the combined layout is byte-identical to SHaRC v2 alone.
    let sharc = BufferLayout::sharc_v2();
    assert_eq!(&combined.regions[..sharc.regions.len()], sharc.regions.as_slice());
}

#[test]
fn hybridshift_arm_bit_collision_is_reproduced_and_resolved() {
    // Offline spec: HS_ARM_BIT = 0x2000 = bit 13 = SHARC_EMISSIVE_NEE_BIT.
    assert_eq!(1u32 << layout::HS_ARM_LEGACY_BIT, 0x2000);
    assert_eq!(
        FeatureBitRegistry::legacy_hybridshift_colliding(),
        Err(FeatureBitError::BitCollision { bit: 13, mask: 0x2000, existing: "SHARC_EMISSIVE_NEE".into(), new: "HS_ARM".into() })
    );
    // Canonical: bit 11, disjoint from every other PT bit.
    let reg = FeatureBitRegistry::canonical();
    assert_eq!(1u32 << layout::HS_ARM_BIT, 0x0800);
    for (name, mask) in [
        ("PT_SPECULAR_ARM", 0x0400_u32),
        ("HS_ARM", 0x0800),
        ("NO_PROBE_FALLBACK", 0x1000),
        ("SHARC_EMISSIVE_NEE", 0x2000),
        ("SHARC_ARM", 0x4000),
        ("PT_PICTURE", 0x8000),
        ("DIRECT_CHAR_ONLY_LIGHTS", 0x0001_0000),
    ] {
        assert_eq!(reg.bit_of(name).map(|b| 1u32 << b), Some(mask), "{name}");
    }
    assert_eq!(reg.entries().len(), 7);
    assert_eq!(reg.mask().count_ones(), 7);
    assert_eq!(0x0400 & (0x0800 | 0x1000 | 0x2000 | 0x4000 | 0x8000 | 0x0001_0000), 0);
}

#[test]
fn feature_bit_registry_rejects_duplicates_and_bad_bits() {
    let mut reg = FeatureBitRegistry::new();
    reg.register("A_BIT", 0).unwrap();
    reg.register("B_BIT", 31).unwrap();
    assert_eq!(reg.mask(), 0x8000_0001);
    assert!(matches!(reg.register("C_BIT", 31), Err(FeatureBitError::BitCollision { bit: 31, mask: 0x8000_0000, .. })));
    assert!(matches!(reg.register("A_BIT", 5), Err(FeatureBitError::DuplicateName { existing: 0, new: 5, .. })));
    for bit in [32, 33, u32::MAX] {
        assert!(matches!(reg.register("D_BIT", bit), Err(FeatureBitError::BitOutOfRange { .. })), "{bit}");
    }
    for name in ["", "lower", "9LEAD", "SP ACE"] {
        assert_eq!(reg.register(name, 7), Err(FeatureBitError::InvalidName), "{name:?}");
    }
    assert_eq!(reg.entries().len(), 2, "failed registrations leave the registry unchanged");

    let declared = |list: &[(&str, u32)]| {
        FeatureBitRegistry::check_declared(&list.iter().map(|(n, b)| ((*n).to_owned(), *b)).collect::<Vec<_>>())
    };
    assert_eq!(declared(&[]), Ok(0));
    assert_eq!(declared(&[("NO_PROBE_FALLBACK", 12), ("SHARC_EMISSIVE_NEE", 13), ("SHARC_ARM", 14)]), Ok(0x7000));
    assert_eq!(declared(&[("HS_ARM", 11), ("SHARC_EMISSIVE_NEE", 13)]), Ok(0x2800));
    // A pack built against the offline HybridShift spec is refused twice over.
    assert!(matches!(declared(&[("SHARC_EMISSIVE_NEE", 13), ("HS_ARM", 13)]), Err(FeatureBitError::BitCollision { bit: 13, .. })));
    assert_eq!(declared(&[("HS_ARM", 13)]), Err(FeatureBitError::NonCanonicalBit { name: "HS_ARM".into(), expected: 11, found: 13 }));
    assert!(matches!(declared(&[("MYSTERY", 3)]), Err(FeatureBitError::UnknownFeature { .. })));
    assert!(matches!(declared(&[("SHARC_ARM", 14), ("SHARC_ARM", 14)]), Err(FeatureBitError::BitCollision { .. })));
    assert!(matches!(declared(&[("SHARC_ARM", 40)]), Err(FeatureBitError::BitOutOfRange { .. })));
}
