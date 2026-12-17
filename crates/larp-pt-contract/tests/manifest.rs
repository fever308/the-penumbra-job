//! `pack-manifest.v1`, the pinned registry and `verify_pack_before_alloc`:
//! nothing unpinned, tampered or merely "generic" is ever accepted.
use larp_pt_contract::error::{FeatureBitError, LayoutError, ManifestError};
use larp_pt_contract::layout::{BufferLayout, BufferRegion, RegionAccess};
use larp_pt_contract::manifest::{
    HelperDigest, PackFileDigest, PackManifest, RequiredHelper, ShaderFile, hex32, verify_pack_before_alloc,
};
use larp_pt_contract::registry::{ManifestRegistry, PINNED_PROFILES, PinnedManifest};
use std::path::Path;

fn unhex(text: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    out
}

fn shipped(profile: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("manifests").join(format!("{profile}.json"))).unwrap()
}

/// The digests a host would measure from files that match `manifest` exactly.
fn matching_digests(manifest: &PackManifest) -> (Vec<HelperDigest>, Vec<PackFileDigest>) {
    let helpers = manifest
        .required_helpers
        .iter()
        .map(|h| HelperDigest { name: h.name.clone(), bytes: h.bytes, blake3: h.blake3.as_deref().map(unhex), sha256: h.sha256.as_deref().map(unhex) })
        .collect();
    let files = manifest.shader_files.iter().map(|f| PackFileDigest { rel_path: f.rel_path.clone(), blake3: unhex(&f.blake3) }).collect();
    (helpers, files)
}

/// A registry pinning exactly `bytes` for `profile` (a leaked constant table).
fn pinning(bytes: &[u8], profile: &str) -> ManifestRegistry {
    let pin = PinnedManifest {
        profile_id: Box::leak(profile.to_owned().into_boxed_str()),
        manifest_blake3: Box::leak(hex32(blake3::hash(bytes).as_bytes()).into_boxed_str()),
    };
    ManifestRegistry::from_pins(Box::leak(vec![pin].into_boxed_slice()))
}

fn sample() -> PackManifest {
    let layout = BufferLayout::sharc_v2();
    PackManifest {
        profile_id: "unit-sample".into(),
        pack_name: "lab/unit/sample".into(),
        expected_file_count: 2,
        u247_total_bytes: layout.total_bytes,
        u247_regions: layout.regions,
        hm_args_feature_bits: vec![("NO_PROBE_FALLBACK".into(), 12), ("SHARC_ARM".into(), 14)],
        required_helpers: vec![
            RequiredHelper { name: "a.dxil".into(), role: "sharc_update".into(), bytes: 3, blake3: Some(hex32(blake3::hash(b"abc").as_bytes())), sha256: None },
            RequiredHelper { name: "b.dxil".into(), role: "sharc_resolve".into(), bytes: 4, blake3: Some(hex32(blake3::hash(b"abcd").as_bytes())), sha256: Some("11".repeat(32)) },
        ],
        shader_files: vec![
            ShaderFile { rel_path: "manifest.txt".into(), blake3: hex32(blake3::hash(b"m").as_bytes()) },
            ShaderFile { rel_path: "near/kernels.txt".into(), blake3: hex32(blake3::hash(b"k").as_bytes()) },
        ],
    }
}

/// Verifies `manifest` pinned under its own profile with the given digests.
fn verify_with(manifest: &PackManifest, helpers: &[HelperDigest], files: &[PackFileDigest]) -> Result<u64, ManifestError> {
    let bytes = manifest.to_canonical_json().into_bytes();
    verify_pack_before_alloc(&bytes, &pinning(&bytes, &manifest.profile_id), helpers, files).map(|plan| plan.allocation_bytes())
}

fn verify(manifest: &PackManifest) -> Result<u64, ManifestError> {
    let (helpers, files) = matching_digests(manifest);
    verify_with(manifest, &helpers, &files)
}

#[test]
fn registry_pins_are_well_formed_and_match_the_shipped_manifests() {
    let registry = ManifestRegistry::with_pinned_profiles();
    registry.check().unwrap();
    assert_eq!(registry.pins().len(), 57);
    assert_eq!(registry.pins(), PINNED_PROFILES);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("manifests");
    let mut on_disk: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    on_disk.sort();
    let mut pinned: Vec<String> = registry.pins().iter().map(|p| format!("{}.json", p.profile_id)).collect();
    pinned.sort();
    assert_eq!(on_disk, pinned, "manifests/ and the registry must list the same profiles");
    for pin in registry.pins() {
        let bytes = shipped(pin.profile_id);
        assert_eq!(registry.shipped_manifest(pin.profile_id), Some(bytes.as_slice()), "{}", pin.profile_id);
        assert_eq!(hex32(blake3::hash(&bytes).as_bytes()), pin.manifest_blake3, "{}", pin.profile_id);
        assert_eq!(registry.lookup(pin.manifest_blake3), Some(pin));
        assert_eq!(registry.profile(pin.profile_id), Some(pin));
    }
    for id in ["second-splitreplaywemissivenee", "second-splitreplaywemissiveneeintfix", "second-splitreplaywemissivev3intfix", "second-receipt", "second-receipt-single", "ref-accum", "live-pen-9q", "publication-v3", "sharc-v2-hybridshift-proposal"] {
        assert!(registry.profile(id).is_some(), "{id}");
    }
    assert!(registry.profile("generic").is_none() && registry.shipped_manifest("generic").is_none() && registry.lookup("").is_none());
    assert!(ManifestRegistry::from_pins(&[]).shipped_manifest("second-splitreplaywemissiveneeintfix").is_none());
}

#[test]
fn every_pinned_manifest_verifies_and_round_trips() {
    let registry = ManifestRegistry::with_pinned_profiles();
    for pin in registry.pins() {
        let bytes = shipped(pin.profile_id);
        let manifest = PackManifest::from_json(&bytes).unwrap();
        // Round trip: parse -> canonical serialise is the identity on bytes.
        assert_eq!(manifest.to_canonical_json().as_bytes(), bytes.as_slice(), "{}", pin.profile_id);
        assert_eq!(PackManifest::from_json(manifest.to_canonical_json().as_bytes()).unwrap(), manifest);

        let (helpers, files) = matching_digests(&manifest);
        let plan = verify_pack_before_alloc(&bytes, &registry, &helpers, &files).unwrap_or_else(|e| panic!("{}: {e}", pin.profile_id));
        assert_eq!(plan.profile_id(), pin.profile_id);
        assert_eq!(hex32(plan.manifest_blake3()), pin.manifest_blake3);
        assert_eq!((plan.helper_count(), plan.file_count()), (manifest.required_helpers.len(), manifest.shader_files.len()));
        assert_eq!(plan.pack_name(), manifest.pack_name);

        // The declared regions are exactly one of the canonical layouts.
        let canonical = match plan.allocation_bytes() {
            0 => BufferLayout { total_bytes: 0, regions: vec![] },
            0x10b2_0600 => BufferLayout::near(),
            0x1404_0600 => BufferLayout::split(),
            0x1644_0700 => BufferLayout::sharc_v1(),
            0x1704_9800 => BufferLayout::sharc_v2(),
            0x1B44_E600 => BufferLayout::sharc_v2_hybridshift(),
            other => panic!("{}: unexpected allocation {other:#x}", pin.profile_id),
        };
        assert_eq!(plan.regions(), canonical.regions.as_slice(), "{}", pin.profile_id);
        let bits: u32 = plan.feature_bits().iter().fold(0, |m, (_, b)| m | (1 << b));
        assert_eq!(plan.feature_mask(), bits);
    }
    let plan = |id: &str| {
        let bytes = shipped(id);
        let (helpers, files) = matching_digests(&PackManifest::from_json(&bytes).unwrap());
        verify_pack_before_alloc(&bytes, &registry, &helpers, &files).unwrap()
    };
    assert_eq!((plan("second-receipt").allocation_bytes(), plan("second-receipt").feature_mask()), (0x10b2_0600, 0));
    assert_eq!((plan("second-split").allocation_bytes(), plan("second-split").helper_count()), (0x1404_0600, 1));
    assert_eq!((plan("second-splitreplaywsharc").allocation_bytes(), plan("second-splitreplaywsharc").feature_mask()), (373_556_992, 0x4000));
    assert_eq!((plan("second-splitreplaywemissive").allocation_bytes(), plan("second-splitreplaywemissive").feature_mask()), (386_177_024, 0x5000));
    assert_eq!(plan("second-splitreplaywemissiveneemeter").feature_mask(), 0x7000);
    assert_eq!(plan("second-splitreplaywemissiveneemeter").helper_count(), 5);
    assert_eq!(plan("second-splitreplaywemissiveneeintfix").allocation_bytes(), 386_177_024);
    assert_eq!(plan("second-splitreplaywemissiveneeintfix").feature_mask(), 0x7000);
    assert_eq!(plan("second-splitreplaywemissiveneeintfix").helper_count(), 5);
    assert_eq!(plan("second-splitreplaywemissivev3intfix").allocation_bytes(), 386_177_024);
    assert_eq!(plan("second-splitreplaywemissivev3intfix").feature_mask(), 0x7000);
    assert_eq!(plan("second-splitreplaywemissivev3intfix").helper_count(), 5);
    assert_eq!((plan("ref-accum").allocation_bytes(), plan("ref-accum").helper_count(), plan("ref-accum").file_count()), (0, 1, 0));
    let hs = plan("sharc-v2-hybridshift-proposal");
    assert_eq!((hs.allocation_bytes(), hs.feature_mask(), hs.regions().len(), hs.helper_count()), (0x1B44_E600, 0x7800, 18, 6));
}

#[test]
fn unpinned_or_tampered_manifests_are_hard_rejected() {
    let registry = ManifestRegistry::with_pinned_profiles();
    let unpinned = |bytes: &[u8]| matches!(verify_pack_before_alloc(bytes, &registry, &[], &[]), Err(ManifestError::UnpinnedManifest { .. }));

    // A perfectly valid manifest that nobody pinned.
    let valid = sample().to_canonical_json().into_bytes();
    assert!(PackManifest::from_json(&valid).is_ok());
    assert!(unpinned(&valid));
    assert!(matches!(
        verify_pack_before_alloc(&valid, &ManifestRegistry::from_pins(&[]), &[], &[]),
        Err(ManifestError::UnpinnedManifest { blake3 }) if blake3 == hex32(blake3::hash(&valid).as_bytes())
    ));

    // Every single-byte change of a pinned manifest falls out of the registry.
    let original = shipped("second-splitreplaywemissivenee");
    let (helpers, files) = matching_digests(&PackManifest::from_json(&original).unwrap());
    assert!(verify_pack_before_alloc(&original, &registry, &helpers, &files).is_ok());
    for at in (0..original.len()).step_by(7) {
        let mut tampered = original.clone();
        tampered[at] ^= 0x01;
        let result = verify_pack_before_alloc(&tampered, &registry, &helpers, &files);
        assert!(matches!(result, Err(ManifestError::UnpinnedManifest { .. })), "byte {at}: {result:?}");
    }
    // Semantically identical but different bytes: still unpinned.
    let mut spaced = original.clone();
    spaced.push(b'\n');
    assert!(unpinned(&spaced));
    assert!(unpinned(&[b" ".as_slice(), &original].concat()));
    // Truncation, emptiness, junk and "generic" stand-ins.
    for junk in [&original[..original.len() - 1], b"".as_slice(), b"{}", b"null", b"generic", br#"{"allow_generic_fallback":true}"#, b"\xff\xfe"] {
        assert!(unpinned(junk), "{:?}", String::from_utf8_lossy(junk));
    }
    // Retargeting a pinned manifest's content to another layout changes its hash.
    let mut edited = PackManifest::from_json(&original).unwrap();
    edited.u247_total_bytes += 0x100;
    assert!(unpinned(edited.to_canonical_json().as_bytes()));
}

#[test]
fn generic_fallback_cannot_be_expressed_even_when_pinned() {
    // Even if someone pinned such bytes, the manifest itself is refused.
    let good = sample().to_canonical_json();
    let check = |text: String| {
        let bytes = text.into_bytes();
        verify_pack_before_alloc(&bytes, &pinning(&bytes, "unit-sample"), &[], &[]).unwrap_err()
    };
    assert_eq!(check(good.replace("\"allow_generic_fallback\":false", "\"allow_generic_fallback\":true")), ManifestError::GenericFallbackRequested);
    for stand_in in ["null", "0", "\"false\"", "[]"] {
        let text = good.replace("\"allow_generic_fallback\":false", &format!("\"allow_generic_fallback\":{stand_in}"));
        assert_eq!(check(text), ManifestError::GenericFallbackRequested, "{stand_in}");
    }
    assert_eq!(check(good.replace("\"allow_generic_fallback\":false,", "")), ManifestError::MissingField { field: "allow_generic_fallback" });
    assert_eq!(
        check(good.replace("\"expected_file_count\"", "\"allow_generic_pack\":true,\"expected_file_count\"")),
        ManifestError::UnknownField { field: "allow_generic_pack".into() }
    );
    assert!(matches!(check(good.replace("pack-manifest.v1", "pack-manifest.v0")), ManifestError::UnsupportedSchema { .. }));
    // A pin is for one profile only.
    let bytes = good.clone().into_bytes();
    assert_eq!(
        verify_pack_before_alloc(&bytes, &pinning(&bytes, "second-receipt"), &[], &[]).unwrap_err(),
        ManifestError::ProfileMismatch { pinned: "second-receipt".into(), found: "unit-sample".into() }
    );
    // Non-canonical encodings of an otherwise valid manifest are refused too.
    assert!(matches!(check(format!("{good} ")), ManifestError::NotCanonical { .. }));
    assert!(matches!(check(good.replace("\"pack_name\":", "\"pack_name\" :")), ManifestError::NotCanonical { .. }));
    assert!(matches!(check(good.replace("\"expected_file_count\":2", "\"expected_file_count\":02")), ManifestError::Json(_)));
    // The plan type has no public constructor: the only way to get one is the verifier.
    assert_eq!(verify(&sample()), Ok(386_177_024));
}

#[test]
fn helper_mismatches_are_hard_failures() {
    let m = sample();
    let (helpers, files) = matching_digests(&m);
    assert!(verify_with(&m, &helpers, &files).is_ok());

    assert_eq!(verify_with(&m, &helpers[..1], &files), Err(ManifestError::MissingHelper { name: "b.dxil".into() }));
    assert_eq!(verify_with(&m, &[], &files), Err(ManifestError::MissingHelper { name: "a.dxil".into() }));

    let mut wrong = helpers.clone();
    wrong[0].bytes = 4;
    assert_eq!(verify_with(&m, &wrong, &files), Err(ManifestError::HelperSizeMismatch { name: "a.dxil".into(), expected: 3, found: 4 }));

    let mut wrong = helpers.clone();
    wrong[0] = HelperDigest::from_bytes("a.dxil", b"abd");
    assert_eq!(verify_with(&m, &wrong, &files), Err(ManifestError::HelperHashMismatch { name: "a.dxil".into(), algorithm: "blake3" }));
    wrong[0] = HelperDigest::from_bytes("a.dxil", b"abc");
    assert!(verify_with(&m, &wrong, &files).is_ok(), "from_bytes measures the real blob");

    let mut wrong = helpers.clone();
    wrong[1].sha256 = Some([0x22; 32]);
    assert_eq!(verify_with(&m, &wrong, &files), Err(ManifestError::HelperHashMismatch { name: "b.dxil".into(), algorithm: "sha256" }));
    wrong[1].sha256 = None;
    assert_eq!(verify_with(&m, &wrong, &files), Err(ManifestError::HelperDigestUnavailable { name: "b.dxil".into(), algorithm: "sha256" }));
    wrong[1] = HelperDigest::from_bytes("b.dxil", b"abcd").with_sha256([0x11; 32]);
    assert!(verify_with(&m, &wrong, &files).is_ok());
    wrong[1].blake3 = None;
    assert_eq!(verify_with(&m, &wrong, &files), Err(ManifestError::HelperDigestUnavailable { name: "b.dxil".into(), algorithm: "blake3" }));

    let mut extra = helpers.clone();
    extra.push(HelperDigest::from_bytes("unlisted.dxil", b"x"));
    assert_eq!(verify_with(&m, &extra, &files), Err(ManifestError::UnexpectedHelper { name: "unlisted.dxil".into() }));
    let mut twice = helpers.clone();
    twice.push(helpers[0].clone());
    assert_eq!(verify_with(&m, &twice, &files), Err(ManifestError::DuplicateHelperDigest { name: "a.dxil".into() }));
}

#[test]
fn pack_file_mismatches_are_hard_failures() {
    let m = sample();
    let (helpers, files) = matching_digests(&m);
    assert_eq!(verify_with(&m, &helpers, &files[..1]), Err(ManifestError::MissingFile { rel_path: "near/kernels.txt".into() }));
    assert_eq!(verify_with(&m, &helpers, &[]), Err(ManifestError::MissingFile { rel_path: "manifest.txt".into() }));

    let mut extra = files.clone();
    extra.push(PackFileDigest::from_bytes("stray.dxil", b"s"));
    assert_eq!(verify_with(&m, &helpers, &extra), Err(ManifestError::ExtraFile { rel_path: "stray.dxil".into() }));

    let mut wrong = files.clone();
    wrong[1] = PackFileDigest::from_bytes("near/kernels.txt", b"K");
    assert_eq!(verify_with(&m, &helpers, &wrong), Err(ManifestError::FileHashMismatch { rel_path: "near/kernels.txt".into() }));
    wrong[1] = PackFileDigest::from_bytes("near/kernels.txt", b"k");
    assert!(verify_with(&m, &helpers, &wrong).is_ok());

    let mut twice = files.clone();
    twice.push(files[0].clone());
    assert_eq!(verify_with(&m, &helpers, &twice), Err(ManifestError::DuplicateFileDigest { rel_path: "manifest.txt".into() }));

    let mut count = sample();
    count.expected_file_count = 875;
    assert_eq!(verify(&count), Err(ManifestError::FileCountMismatch { declared: 875, listed: 2 }));
}

#[test]
fn layout_and_feature_bit_errors_surface_through_the_verifier() {
    // HybridShift tail at its offline-spec base, inside SHaRC v2.
    let mut m = sample();
    let legacy = BufferLayout::legacy_hybridshift_colliding();
    (m.u247_total_bytes, m.u247_regions) = (legacy.total_bytes, legacy.regions);
    m.u247_regions.sort_by_key(|r| r.offset);
    assert!(matches!(verify(&m), Err(ManifestError::Layout(LayoutError::Overlap { .. }))));

    // The rebased layout with the canonical bits is accepted.
    let mut m = sample();
    let rebased = BufferLayout::sharc_v2_hybridshift();
    (m.u247_total_bytes, m.u247_regions) = (rebased.total_bytes, rebased.regions);
    m.hm_args_feature_bits = vec![("HS_ARM".into(), 11), ("NO_PROBE_FALLBACK".into(), 12), ("SHARC_EMISSIVE_NEE".into(), 13), ("SHARC_ARM".into(), 14)];
    assert_eq!(verify(&m), Ok(0x1B44_E600));

    // HS_ARM on its offline-spec bit 13.
    m.hm_args_feature_bits = vec![("HS_ARM".into(), 13), ("SHARC_ARM".into(), 14)];
    assert_eq!(verify(&m), Err(ManifestError::FeatureBits(FeatureBitError::NonCanonicalBit { name: "HS_ARM".into(), expected: 11, found: 13 })));
    m.hm_args_feature_bits = vec![("SHARC_ARM".into(), 14), ("PT_PICTURE".into(), 14)];
    assert!(matches!(verify(&m), Err(ManifestError::Unsorted { field: "hm_args_feature_bits", index: 1 })));
    m.hm_args_feature_bits = vec![("SHARC_ARM".into(), 40)];
    assert!(matches!(verify(&m), Err(ManifestError::FeatureBits(FeatureBitError::BitOutOfRange { .. }))));
    m.hm_args_feature_bits = vec![("TURBO".into(), 3)];
    assert!(matches!(verify(&m), Err(ManifestError::FeatureBits(FeatureBitError::UnknownFeature { .. }))));

    let mut m = sample();
    m.u247_total_bytes = 5 << 30;
    assert_eq!(verify(&m), Err(ManifestError::Layout(LayoutError::TotalTooLarge { total: 5 << 30 })));
    let mut m = sample();
    m.u247_regions[1].align = 64;
    assert!(matches!(verify(&m), Err(ManifestError::Layout(LayoutError::AlignTooSmall { .. }))));
    let mut m = sample();
    m.u247_regions.push(BufferRegion::new("tail", m.u247_total_bytes, 0x100, 256, RegionAccess::Reserved));
    assert!(matches!(verify(&m), Err(ManifestError::Layout(LayoutError::OutOfBounds { .. }))));
    let mut m = sample();
    m.u247_regions.swap(0, 1);
    assert!(matches!(verify(&m), Err(ManifestError::Unsorted { field: "u247_regions", .. })));
}

#[test]
fn schema_violations_are_reported_precisely() {
    let edit = |f: &dyn Fn(&mut PackManifest)| {
        let mut m = sample();
        f(&mut m);
        verify(&m).unwrap_err()
    };
    assert!(matches!(edit(&|m| m.profile_id = "Upper".into()), ManifestError::Schema { field, .. } if field == "profile_id"));
    assert!(matches!(edit(&|m| m.pack_name = "has space".into()), ManifestError::Schema { field, .. } if field == "pack_name"));
    assert!(matches!(edit(&|m| m.shader_files[0].rel_path = "../escape.dxil".into()), ManifestError::Schema { .. }));
    assert!(matches!(edit(&|m| m.shader_files[0].rel_path = "C:/abs.dxil".into()), ManifestError::Schema { .. }));
    assert!(matches!(edit(&|m| m.shader_files[0].rel_path = "a\\b.dxil".into()), ManifestError::Schema { .. }));
    assert!(matches!(edit(&|m| m.shader_files[0].blake3 = "AB".repeat(32)), ManifestError::Schema { .. }));
    assert!(matches!(edit(&|m| m.shader_files.swap(0, 1)), ManifestError::Unsorted { field: "shader_files", .. }));
    assert!(matches!(edit(&|m| m.shader_files[1] = m.shader_files[0].clone()), ManifestError::Unsorted { field: "shader_files", index: 1 }));
    assert!(matches!(edit(&|m| m.required_helpers.swap(0, 1)), ManifestError::Unsorted { field: "required_helpers", .. }));
    assert!(matches!(edit(&|m| m.required_helpers[0].bytes = 0), ManifestError::Schema { .. }));
    assert!(matches!(edit(&|m| m.required_helpers[0].blake3 = None), ManifestError::Schema { field, .. } if field == "required_helpers[]"));
    assert!(matches!(edit(&|m| m.required_helpers[0].role = "Bad Role".into()), ManifestError::Schema { .. }));

    let good = sample().to_canonical_json();
    let parse = |text: String| PackManifest::from_json(text.as_bytes()).unwrap_err();
    assert!(matches!(parse(good.replace("\"access\":\"read_only\"", "\"access\":\"anything\"")), ManifestError::Schema { .. }));
    assert!(matches!(parse(good.replace("\"u247_total_bytes\":386177024", "\"u247_total_bytes\":\"386177024\"")), ManifestError::Schema { .. }));
    assert!(matches!(parse(good.replace("\"shader_files\":[", "\"shader_files\":[{\"blake3\":1,\"rel_path\":\"a\"},")), ManifestError::Schema { .. }));
    assert_eq!(parse("[]".into()), ManifestError::Schema { field: String::new(), problem: "must be an object" });
    assert_eq!(parse("{}".into()), ManifestError::MissingField { field: "schema_version" });
    assert!(matches!(parse("{\"a\":1,\"a\":2}".into()), ManifestError::Json(_)));
}
