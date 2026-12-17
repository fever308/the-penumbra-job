//! Cross-check driven by `tools/test_pt_manifest.py`: a manifest generated
//! and hashed by the Python tool must hash identically here, parse as
//! canonical `pack-manifest.v1` and verify against real files.
//!
//! Inputs (environment): `PT_CONTRACT_CROSS_MANIFEST`,
//! `PT_CONTRACT_CROSS_BLAKE3`, and optionally `PT_CONTRACT_CROSS_PACK_DIR`
//! and `PT_CONTRACT_CROSS_HELPER_DIR`. Without them the test only reports
//! that it was skipped.
use larp_pt_contract::error::ManifestError;
use larp_pt_contract::manifest::{HelperDigest, PackFileDigest, PackManifest, hex32, verify_pack_before_alloc};
use larp_pt_contract::registry::{ManifestRegistry, PinnedManifest};
use std::path::{Path, PathBuf};

fn walk(root: &Path, dir: &Path, out: &mut Vec<PackFileDigest>) {
    for entry in std::fs::read_dir(dir).unwrap().map(Result::unwrap) {
        let path = entry.path();
        if path.is_dir() {
            walk(root, &path, out);
        } else {
            let rel: Vec<String> = path.strip_prefix(root).unwrap().components().map(|c| c.as_os_str().to_str().unwrap().to_owned()).collect();
            out.push(PackFileDigest::from_bytes(&rel.join("/"), &std::fs::read(&path).unwrap()));
        }
    }
}

fn unhex(text: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    out
}

#[test]
fn python_generated_manifest_hashes_parses_and_verifies() {
    let (Some(path), Some(expected)) = (std::env::var_os("PT_CONTRACT_CROSS_MANIFEST"), std::env::var("PT_CONTRACT_CROSS_BLAKE3").ok()) else {
        println!("CROSS_SKIPPED: run through tools/test_pt_manifest.py");
        return;
    };
    let bytes = std::fs::read(PathBuf::from(path)).unwrap();
    let hash = hex32(blake3::hash(&bytes).as_bytes());
    assert_eq!(hash, expected, "Python and Rust disagree on the manifest BLAKE3");
    let manifest = PackManifest::from_json(&bytes).expect("Python output must be canonical pack-manifest.v1");
    assert_eq!(manifest.to_canonical_json().as_bytes(), bytes.as_slice());

    let mut files = Vec::new();
    if let Some(dir) = std::env::var_os("PT_CONTRACT_CROSS_PACK_DIR") {
        walk(Path::new(&dir), Path::new(&dir), &mut files);
    }
    let mut helpers = Vec::new();
    if let Some(dir) = std::env::var_os("PT_CONTRACT_CROSS_HELPER_DIR") {
        for helper in &manifest.required_helpers {
            let data = std::fs::read(Path::new(&dir).join(&helper.name)).unwrap();
            let mut digest = HelperDigest::from_bytes(&helper.name, &data);
            // SHA-256 is measured by the host (this crate ships none); the
            // BLAKE3 above is the independent check in this test.
            digest.sha256 = helper.sha256.as_deref().map(unhex);
            helpers.push(digest);
        }
    }

    // Unpinned: refused, whatever its content.
    let unpinned = verify_pack_before_alloc(&bytes, &ManifestRegistry::with_pinned_profiles(), &helpers, &files);
    assert_eq!(unpinned, Err(ManifestError::UnpinnedManifest { blake3: hash.clone() }));

    let pin = PinnedManifest {
        profile_id: Box::leak(manifest.profile_id.clone().into_boxed_str()),
        manifest_blake3: Box::leak(expected.into_boxed_str()),
    };
    let registry = ManifestRegistry::from_pins(Box::leak(vec![pin].into_boxed_slice()));
    let plan = verify_pack_before_alloc(&bytes, &registry, &helpers, &files).expect("pinned Python manifest must verify");
    if let Some(first) = files.first_mut() {
        first.blake3[0] ^= 1;
        assert!(matches!(verify_pack_before_alloc(&bytes, &registry, &helpers, &files), Err(ManifestError::FileHashMismatch { .. })));
    }
    println!(
        "CROSS_OK {hash} profile={} allocation_bytes={} feature_mask={:#06x} files={} helpers={}",
        plan.profile_id(),
        plan.allocation_bytes(),
        plan.feature_mask(),
        plan.file_count(),
        plan.helper_count()
    );
}
