//! Process-wide typed PT configuration (`larp_pt_contract::PtConfig`) and
//! fail-closed pack contract verification (`verify_pack_before_alloc`).
//!
//! All `LARP_PT_*` environment variables are parsed once via `OnceLock`.
//! If configuration parsing fails (unknown variable, malformed value, or
//! contradictory flags), the error is logged once and [`get`] returns a
//! fail-closed all-inactive [`PtConfig`] so no PT passes or buffers arm.

use std::path::Path;
use std::sync::OnceLock;

pub use larp_pt_contract::{
    BufferLayout, ConfigError, FeatureBitRegistry, HelperDigest, ManifestError, ManifestRegistry,
    PackFileDigest, PackManifest, PtConfig, VerifiedPackPlan, config::DirectDi, manifest::hex32,
    verify_pack_before_alloc,
};

/// Parses and caches the process environment's `LARP_PT_*` configuration once.
pub fn result() -> Result<&'static PtConfig, &'static ConfigError> {
    static CONFIG: OnceLock<Result<PtConfig, ConfigError>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let parsed = PtConfig::from_env();
            match &parsed {
                Ok(cfg) => {
                    for w in cfg.warnings() {
                        tracing::warn!(var = w.var, message = %w.message, "PT config warning");
                    }
                }
                Err(err) => {
                    tracing::error!(%err, "invalid LARP_PT_* configuration; PT mod disabled (fail-closed)");
                }
            }
            parsed
        })
        .as_ref()
}

/// Returns the validated [`PtConfig`], or a fail-closed inactive config if the
/// process environment contained invalid/unknown `LARP_PT_*` settings.
pub fn get() -> &'static PtConfig {
    static INACTIVE: OnceLock<PtConfig> = OnceLock::new();
    match result() {
        Ok(cfg) => cfg,
        Err(_) => INACTIVE.get_or_init(PtConfig::inactive),
    }
}

/// Opt-in HybridShift v2 pre-H diffuse display-apply (`LARP_PT_HYBRID_SHIFT_APPLY`, default `false`).
#[inline]
pub(crate) fn pt_hybrid_shift_apply() -> bool {
    get().sharc.hybrid_shift_apply.is_on()
}

/// Self-contained RFC 6234 SHA-256 (zero external crate dependencies).
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let compress = |h: &mut [u32; 8], block: &[u8]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    };
    let mut chunks = data.chunks_exact(64);
    for block in &mut chunks {
        compress(&mut h, block);
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let padded_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[padded_len - 8..padded_len].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail[..64]);
    if padded_len == 128 {
        compress(&mut h, &tail[64..128]);
    }
    let mut out = [0u8; 32];
    for (dst, word) in out.chunks_exact_mut(4).zip(h) {
        dst.copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Measures an embedded helper DXIL blob with both BLAKE3 and SHA-256.
pub(crate) fn helper_digest(name: &str, data: &[u8]) -> HelperDigest {
    HelperDigest::from_bytes(name, data).with_sha256(sha256(data))
}

/// Measures the exact compiled-in DXIL helper blobs required for a pinned profile.
pub(crate) fn helpers_for_profile(profile_id: &str) -> Vec<HelperDigest> {
    if profile_id == "ref-accum" {
        return vec![helper_digest(
            "pt_ref_accum.dxil",
            crate::rt::pt_ref::ref_accum_raw_bytes(),
        )];
    }
    let Some(second) = profile_id.strip_prefix("second-") else {
        return Vec::new();
    };
    if !second.starts_with("split") {
        return Vec::new();
    }
    let mut helpers = vec![helper_digest(
        "pt_split.dxil",
        crate::rt::pt_near::split_raw_bytes(),
    )];
    if second.starts_with("splitreplay") {
        let meter = second.ends_with("meter");
        let name = if meter {
            "pt_split_replay_meter.dxil"
        } else {
            "pt_split_replay.dxil"
        };
        helpers.push(helper_digest(
            name,
            crate::rt::pt_near::replay_raw_bytes(meter),
        ));
    }
    if matches!(second, "splitreplaywsharc" | "splitreplaywsharcmeter") {
        helpers.push(helper_digest(
            "sharc_update.dxil",
            crate::rt::pt_sharc::update_v1_raw_bytes(),
        ));
        helpers.push(helper_digest(
            "sharc_resolve.dxil",
            crate::rt::pt_sharc::resolve_v1_raw_bytes(),
        ));
    } else if larp_pt_contract::config::SecondProfile::parse(second)
        .is_some_and(larp_pt_contract::config::SecondProfile::is_sharc_v3)
    {
        helpers.push(helper_digest(
            "sharc_update_v3.dxil",
            crate::rt::pt_sharc::update_v3_raw_bytes(),
        ));
        helpers.push(helper_digest(
            "sharc_resolve_v3.dxil",
            crate::rt::pt_sharc::resolve_v3_raw_bytes(),
        ));
        helpers.push(helper_digest(
            "sharc_screen_splat_v3.dxil",
            crate::rt::pt_sharc::screen_splat_v3_raw_bytes(),
        ));
    } else if second.starts_with("splitreplaywemissive") {
        helpers.push(helper_digest(
            "sharc_update_v2.dxil",
            crate::rt::pt_sharc::update_v2_raw_bytes(),
        ));
        helpers.push(helper_digest(
            "sharc_resolve_v2.dxil",
            crate::rt::pt_sharc::resolve_v2_raw_bytes(),
        ));
        helpers.push(helper_digest(
            "sharc_screen_splat.dxil",
            crate::rt::pt_sharc::screen_splat_raw_bytes(),
        ));
    }
    if larp_pt_contract::config::SecondProfile::parse(second)
        .is_some_and(larp_pt_contract::config::SecondProfile::is_hybrid_shift_v2)
    {
        helpers.push(helper_digest(
            "pt_snapshot_lights_v2.dxil",
            crate::rt::pt_hybrid_shift::snapshot_lights_raw_bytes(),
        ));
        helpers.push(helper_digest(
            "pt_match_lights_v2.dxil",
            crate::rt::pt_hybrid_shift::match_lights_raw_bytes(),
        ));
        helpers.push(helper_digest(
            "pt_hybrid_shift_v2.dxil",
            crate::rt::pt_hybrid_shift::temporal_shift_raw_bytes(),
        ));
    }
    helpers
}

const DISK_MANIFEST_NAME: &str = "pt-pack.manifest.json";

fn walk_pack_files(
    root: &Path,
    dir: &Path,
    skip_name: &str,
    out: &mut Vec<PackFileDigest>,
) -> std::io::Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            walk_pack_files(root, &path, skip_name, out)?;
        } else if path.is_file() {
            if path.parent() == Some(root)
                && path.file_name().and_then(|n| n.to_str()) == Some(skip_name)
            {
                continue;
            }
            let rel: Vec<String> = path
                .strip_prefix(root)
                .map_err(std::io::Error::other)?
                .components()
                .map(|c| {
                    c.as_os_str()
                        .to_str()
                        .map(str::to_owned)
                        .ok_or_else(|| std::io::Error::other("non-UTF-8 pack path"))
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            let bytes = std::fs::read(&path)?;
            out.push(PackFileDigest::from_bytes(&rel.join("/"), &bytes));
        }
    }
    Ok(())
}

/// Fail-closed pack authorization via `larp_pt_contract::verify_pack_before_alloc`.
///
/// - If `pt-pack.manifest.json` exists in `pack_root` or `native_dir`, that exact
///   manifest is verified against [`ManifestRegistry::with_pinned_profiles`], the
///   measured embedded helpers, and every file beneath its directory. Any error is
///   a hard rejection (no fallback to built-in or generic).
/// - Otherwise (existing disk packs without a sidecar manifest), `profile_id` must
///   identify a compiled-in pinned profile; its canonical manifest bytes are loaded
///   from [`ManifestRegistry::shipped_manifest`], its listed core files are hashed
///   from `native_dir`, and `verify_pack_before_alloc` validates the pin, layout,
///   feature bits, helpers, and shader file digests. Unpinned/generic packs are
///   strictly rejected.
pub(crate) fn verify_pack_contract(
    pack_root: &Path,
    native_dir: &Path,
    profile_id: Option<&str>,
    manifest_txt_bytes: &[u8],
) -> Result<VerifiedPackPlan, ManifestError> {
    let registry = ManifestRegistry::with_pinned_profiles();

    // Case 1: explicit disk manifest (strict: never fall back on failure).
    for base in [pack_root, native_dir] {
        let manifest_path = base.join(DISK_MANIFEST_NAME);
        if manifest_path.is_file() {
            let bytes = std::fs::read(&manifest_path).map_err(|_| ManifestError::MissingFile {
                rel_path: DISK_MANIFEST_NAME.to_owned(),
            })?;
            let blake3_hex = hex32(blake3::hash(&bytes).as_bytes());
            let Some(pinned) = registry.lookup(&blake3_hex) else {
                return Err(ManifestError::UnpinnedManifest { blake3: blake3_hex });
            };
            let helpers = helpers_for_profile(pinned.profile_id);
            let mut files = Vec::new();
            walk_pack_files(base, base, DISK_MANIFEST_NAME, &mut files).map_err(|_| {
                ManifestError::MissingFile {
                    rel_path: DISK_MANIFEST_NAME.to_owned(),
                }
            })?;
            return verify_pack_before_alloc(&bytes, &registry, &helpers, &files);
        }
    }

    // Case 2: compiled-in pinned contract entry for existing disk packs.
    let Some(id) = profile_id else {
        return Err(ManifestError::UnpinnedManifest {
            blake3: hex32(blake3::hash(manifest_txt_bytes).as_bytes()),
        });
    };
    let Some(manifest_bytes) = registry.shipped_manifest(id) else {
        return Err(ManifestError::UnpinnedManifest {
            blake3: hex32(blake3::hash(manifest_txt_bytes).as_bytes()),
        });
    };
    let parsed = PackManifest::from_json(manifest_bytes)?;
    let mut files = Vec::with_capacity(parsed.shader_files.len());
    for listed in &parsed.shader_files {
        if listed.rel_path == "manifest.txt" {
            files.push(PackFileDigest::from_bytes("manifest.txt", manifest_txt_bytes));
        } else if let Ok(data) = std::fs::read(native_dir.join(&listed.rel_path)) {
            files.push(PackFileDigest::from_bytes(&listed.rel_path, &data));
        }
    }
    let helpers = helpers_for_profile(id);
    verify_pack_before_alloc(manifest_bytes, &registry, &helpers, &files)
}

/// Validates a requested `u247` allocation against the verified pack plan and
/// [`BufferLayout::validate`] before any D3D12 resource is created.
pub(crate) fn verify_u247_allocation(
    plan: &VerifiedPackPlan,
    bytes: u64,
    split: bool,
    sharc: bool,
    sharc_v2: bool,
    hybrid_shift_v2: bool,
) -> Result<(), String> {
    if bytes == 0 || plan.allocation_bytes() == 0 {
        return Err(format!(
            "refusing empty u247 allocation (requested={bytes}, plan={})",
            plan.allocation_bytes()
        ));
    }
    if bytes > plan.allocation_bytes() {
        return Err(format!(
            "requested u247 allocation {bytes:#x} exceeds verified plan {:#x} for profile {}",
            plan.allocation_bytes(),
            plan.profile_id()
        ));
    }
    let active_layout = if hybrid_shift_v2 {
        BufferLayout::sharc_v2_hybridshift()
    } else if sharc_v2 {
        BufferLayout::sharc_v2()
    } else if sharc {
        BufferLayout::sharc_v1()
    } else if split {
        BufferLayout::split()
    } else {
        BufferLayout::near()
    };
    active_layout
        .validate()
        .map_err(|e| format!("active u247 layout failed validation: {e}"))?;
    if active_layout.total_bytes != bytes {
        return Err(format!(
            "requested u247 bytes {bytes:#x} disagrees with validated layout {:#x}",
            active_layout.total_bytes
        ));
    }
    // Every region in the active layout must match a region declared in the verified plan.
    for region in &active_layout.regions {
        let Some(planned) = plan.regions().iter().find(|r| r.name == region.name) else {
            return Err(format!(
                "active u247 region {:?} is not declared in verified plan for {}",
                region.name,
                plan.profile_id()
            ));
        };
        if planned != region {
            return Err(format!(
                "active u247 region {:?} differs from verified plan for {}",
                region.name,
                plan.profile_id()
            ));
        }
    }
    // Validate the plan's own declared feature bits have no collision.
    let mask = FeatureBitRegistry::check_declared(plan.feature_bits())
        .map_err(|e| format!("verified plan feature bits failed check: {e}"))?;
    if mask != plan.feature_mask() {
        return Err("verified plan feature mask mismatch".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_shipped_pack_helpers_and_layouts_verify_against_embedded_dxil() {
        let registry = ManifestRegistry::with_pinned_profiles();
        for pin in registry.pins() {
            if pin.profile_id == "sharc-v2-hybridshift-proposal" {
                continue;
            }
            let manifest_bytes = registry.shipped_manifest(pin.profile_id).unwrap();
            let manifest = PackManifest::from_json(manifest_bytes).unwrap();
            let files: Vec<PackFileDigest> = manifest
                .shader_files
                .iter()
                .map(|f| {
                    let mut b = [0u8; 32];
                    for (i, byte) in b.iter_mut().enumerate() {
                        *byte = u8::from_str_radix(&f.blake3[2 * i..2 * i + 2], 16).unwrap();
                    }
                    PackFileDigest {
                        rel_path: f.rel_path.clone(),
                        blake3: b,
                    }
                })
                .collect();
            let helpers = helpers_for_profile(pin.profile_id);
            let plan = verify_pack_before_alloc(manifest_bytes, &registry, &helpers, &files)
                .unwrap_or_else(|e| panic!("profile {} failed contract check: {e}", pin.profile_id));
            assert_eq!(plan.profile_id(), pin.profile_id);
            if plan.allocation_bytes() > 0 {
                let hs2 = plan.allocation_bytes() == larp_pt_contract::layout::HS_END;
                let sharc_v2 = hs2
                    || plan.allocation_bytes() == larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES;
                let sharc = sharc_v2
                    || plan.allocation_bytes() == larp_pt_contract::layout::SHARC_V1_TOTAL_BYTES;
                let split = sharc || plan.allocation_bytes() == larp_pt_contract::layout::SPLIT_BYTES;
                verify_u247_allocation(&plan, plan.allocation_bytes(), split, sharc, sharc_v2, hs2)
                    .unwrap_or_else(|e| panic!("profile {} u247 check failed: {e}", pin.profile_id));
                // SHaRC packs also safely allow running with SHARC=0 on the validated split prefix.
                if sharc {
                    verify_u247_allocation(
                        &plan,
                        larp_pt_contract::layout::SPLIT_BYTES,
                        true,
                        false,
                        false,
                        false,
                    )
                    .unwrap();
                }
                // Requesting more than the verified plan is always rejected.
                assert!(verify_u247_allocation(
                    &plan,
                    plan.allocation_bytes() + 256,
                    split,
                    sharc,
                    sharc_v2,
                    hs2,
                )
                .is_err());
            }
        }
    }

    #[test]
    fn unpinned_or_generic_packs_are_strictly_rejected() {
        let tmp = std::env::temp_dir().join(format!(
            "larp-pt-contract-test-{}",
            std::process::id()
        ));
        let native = tmp.join("pt-native");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&native).unwrap();

        // Unknown / generic pack with no profile_id -> hard error, never generic fallback.
        let err = verify_pack_contract(&tmp, &native, None, b"generic-manifest").unwrap_err();
        assert!(matches!(err, ManifestError::UnpinnedManifest { .. }));

        // Unknown profile id -> hard error.
        let err = verify_pack_contract(&tmp, &native, Some("generic-pack"), b"x").unwrap_err();
        assert!(matches!(err, ManifestError::UnpinnedManifest { .. }));

        // Tampered disk pt-pack.manifest.json -> hard error even when profile_id is valid!
        std::fs::write(
            tmp.join(DISK_MANIFEST_NAME),
            br#"{"allow_generic_fallback":true}"#,
        )
        .unwrap();
        let err = verify_pack_contract(
            &tmp,
            &native,
            Some("second-splitreplaywemissiveneeintfix"),
            b"x",
        )
        .unwrap_err();
        assert!(matches!(err, ManifestError::UnpinnedManifest { .. }));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn real_lab_packs_verify_read_only_when_present() {
        let Some(packs_env) = std::env::var_os("PT_LAB_PACKS_DIR") else {
            return;
        };
        let packs_root = Path::new(&packs_env);
        if !packs_root.is_dir() {
            return;
        }
        for (dir_name, profile_id, expected_bytes, expected_mask) in [
            (
                "pen-8rq-second-splitreplayw-emissive-nee",
                "second-splitreplaywemissivenee",
                larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES,
                0x7000_u32,
            ),
            (
                "pen-8rq-second-splitreplayw-emissive-nee-intfix",
                "second-splitreplaywemissiveneeintfix",
                larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES,
                0x7000_u32,
            ),
            (
                "pen-8rq-second-splitreplayw-emissive-v3-intfix",
                "second-splitreplaywemissivev3intfix",
                larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES,
                0x7000_u32,
            ),
            (
                "pen-8rq-second-splitreplayw-emissive-v3-intfix2",
                "second-splitreplaywemissivev3intfix2",
                larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES,
                0x7000_u32,
            ),
            (
                "pen-8rq-second-splitreplayw-emissive-v3-hs2c",
                "second-splitreplaywemissivev3hs2",
                larp_pt_contract::layout::HS_END,
                0x7800_u32,
            ),
            (
                "pen-8rq-second-splitreplayw-emissive",
                "second-splitreplaywemissive",
                larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES,
                0x5000_u32,
            ),
            (
                "pen-8rq-second-splitreplayw-sharc",
                "second-splitreplaywsharc",
                larp_pt_contract::layout::SHARC_V1_TOTAL_BYTES,
                0x4000_u32,
            ),
        ] {
            let pack_root = packs_root.join(dir_name);
            let native_dir = pack_root.join("pt-native");
            let manifest_path = native_dir.join("manifest.txt");
            if !manifest_path.is_file() {
                continue;
            }
            let manifest_txt = std::fs::read(&manifest_path).unwrap();
            let plan =
                verify_pack_contract(&pack_root, &native_dir, Some(profile_id), &manifest_txt)
                    .unwrap_or_else(|e| panic!("real pack {dir_name} failed contract check: {e}"));
            assert_eq!(plan.profile_id(), profile_id);
            assert_eq!(plan.allocation_bytes(), expected_bytes);
            assert_eq!(plan.feature_mask(), expected_mask);
            let hs2 = expected_bytes == larp_pt_contract::layout::HS_END;
            let sharc_v2 = hs2 || expected_bytes == larp_pt_contract::layout::SHARC_V2_TOTAL_BYTES;
            let sharc = sharc_v2 || expected_bytes == larp_pt_contract::layout::SHARC_V1_TOTAL_BYTES;
            verify_u247_allocation(&plan, expected_bytes, true, sharc, sharc_v2, hs2).unwrap();
        }
    }

    #[test]
    fn hybrid_shift_v2_helpers_include_all_three_hs2_dxils() {
        let helpers = helpers_for_profile("second-splitreplaywemissivev3hs2");
        let names: Vec<&str> = helpers.iter().map(|h| h.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "pt_split.dxil",
                "pt_split_replay.dxil",
                "sharc_update_v3.dxil",
                "sharc_resolve_v3.dxil",
                "sharc_screen_splat_v3.dxil",
                "pt_snapshot_lights_v2.dxil",
                "pt_match_lights_v2.dxil",
                "pt_hybrid_shift_v2.dxil",
            ]
        );
    }

    #[test]
    fn sha256_matches_nist_vector() {
        assert_eq!(
            hex32(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
