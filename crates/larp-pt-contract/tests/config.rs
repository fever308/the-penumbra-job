//! `PtConfig`: inventory coverage against the legacy snapshot, strict value
//! parsing and cross-field validation.
use larp_pt_contract::config::{
    self, ConfigWarning, Flag, FrameRange, LiveRays, LocalMeterMode, LockedTime, NativeRays, PtConfig,
    ReflectRoughMax, RrAuto, SECOND_PROFILES,
};
use larp_pt_contract::error::{ConfigError, ConfigIssue};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The 75 `LARP_PT_*` names in the job snapshot (74 literal names plus
/// `HISTORY3`, which the legacy code only builds as `LARP_PT_{k}`).
const SNAPSHOT_NAMES: [&str; 75] = [
    "BOOTSTRAP_METER", "DEDUP_PL", "DIFFUSE", "DUMP_GBUF", "DUMP_GBUF_PREFIX", "EARLY_PRIVATE", "EMISSIVE_NEE",
    "EXACT_REPLAY", "FRESH", "HIDDEN", "HISTORY3", "LIVE_RAYS", "LOCAL", "LOCAL_METER", "LOCAL_METER_DIR",
    "LOCAL_METER_FRAME", "LOCAL_METER_OUT", "MATERIAL", "NEAR", "NO_PROBE_FALLBACK", "ORDERED_INPUTS", "PACKET_TAIL",
    "PACKET_TAIL_MATERIAL", "PACKET_TAIL_NEXT", "PICTURE", "PREDICT", "PROJECTION_PROOF", "PUBLICATION",
    "PUBLICATION_DENSE", "RECOVER_MATERIALS", "REF_ACCUM", "REF_MODE", "REF_OUT", "REPLAY", "RETRY", "REUSE_AUDIT",
    "RR_AUTO", "RR_AUTO_DIR", "RR_CAMERA", "RR_CAMERA_SIGN", "RR_DEPTH_AUDIT", "RR_EARLY_AUDIT", "RR_GUARD",
    "RR_GUIDE_AUDIT", "RR_HIT", "RR_LENS", "RR_LOG", "RR_MIRROR", "RR_MIRROR_STATS", "RR_NATIVE_RAYS", "RR_OWNERSHIP3",
    "RR_PACKET", "RR_PAIR_AUDIT", "RR_PASS_AUDIT", "RR_PREFIX_AUDIT", "RR_PRIMARY_MIRROR", "RR_RASTER",
    "RR_SCENE_AUDIT", "RR_VIEWPORT", "RR_XY_AUDIT", "SECOND", "SHARC", "SPLAT_FLAGS", "SPLIT", "STRATA", "SUN",
    "TEMPORAL_OFFER", "TEMPORAL_SHADE", "TRACE", "TRACK_UNPAIRED", "TRACK_WRITERS", "TRANSFER", "TRUE_EMISSIVE",
    "TWO_OFFER", "WIDE_QUEUE",
];
/// PT variables read by host files that are not part of the snapshot.
const HOST_NAMES: [&str; 21] = [
    "AO_AUDIT",
    "CHAR_ONLY_LIGHTS",
    "DIRECT_DI",
    "DIRECT_DI_BOILING",
    "DIRECT_DI_LOCAL",
    "DIRECT_DI_SPATIAL",
    "DIRECT_DI_SUN",
    "DIRECT_DI_TEMPORAL",
    "DUMP_LIGHTS",
    "DUMP_LIGHTS_OUT",
    "HYBRID_EMISSIVE",
    "HYBRID_SHIFT",
    "HYBRID_SHIFT_APPLY",
    "LOCK_TIME",
    "LOCK_WEATHER",
    "LOG_ENV",
    "REFLECTION_FULL",
    "REFLECT_ROUGH_MAX",
    "SUN_TILES",
    "TLPS_OVERRIDE_DIR",
    "VISIBLE",
];

fn cfg(pairs: &[(&str, &str)]) -> Result<PtConfig, ConfigError> {
    PtConfig::from_env_pairs(pairs.iter().map(|(k, v)| (format!("LARP_PT_{k}"), (*v).to_owned())))
}

fn issues(pairs: &[(&str, &str)]) -> Vec<ConfigIssue> {
    cfg(pairs).expect_err("configuration must be rejected").issues
}

fn invalid(pairs: &[(&str, &str)], var: &str) -> bool {
    issues(pairs).iter().any(|i| matches!(i, ConfigIssue::InvalidValue { var: v, .. } if v == &format!("LARP_PT_{var}")))
}

fn requires(pairs: &[(&str, &str)], var: &str, needle: &str) -> bool {
    issues(pairs).iter().any(|i| matches!(i, ConfigIssue::Requires { var: v, requires, .. } if *v == format!("LARP_PT_{var}") && requires.contains(needle)))
}

fn conflict(pairs: &[(&str, &str)], a: &str, b: &str) -> bool {
    issues(pairs).iter().any(|i| matches!(i, ConfigIssue::Conflict { a: x, b: y, .. } if *x == format!("LARP_PT_{a}") && *y == format!("LARP_PT_{b}")))
}

fn warned(config: &PtConfig, var: &str) -> bool {
    config.warnings().iter().any(|ConfigWarning { var: v, .. }| *v == format!("LARP_PT_{var}"))
}

/// A complete, self-consistent SHaRC v2 + emissive NEE lab configuration.
const NEE: [(&str, &str); 18] = [
    ("DIFFUSE", "1"), ("MATERIAL", "1"), ("REPLAY", "1"), ("NEAR", "1"), ("WIDE_QUEUE", "1"), ("HIDDEN", "1"),
    ("EXACT_REPLAY", "1"), ("RETRY", "1"), ("RR_GUARD", "1"), ("RR_LENS", "1"), ("RR_NATIVE_RAYS", "xy"),
    ("TWO_OFFER", "1"), ("SPLIT", "1"), ("SECOND", "splitreplaywemissivenee"), ("SHARC", "1"), ("EMISSIVE_NEE", "1"),
    ("TRUE_EMISSIVE", "1"), ("DEDUP_PL", "1"),
];

fn with<'a>(base: &[(&'a str, &'a str)], extra: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    let mut out: Vec<_> = base.iter().filter(|(k, _)| !extra.iter().any(|(e, _)| e == k)).copied().collect();
    out.extend(extra.iter().filter(|(_, v)| *v != "<unset>").copied());
    out
}

#[test]
fn inventory_documents_exactly_the_87_legacy_variables() {
    let inventory = PtConfig::env_inventory();
    assert_eq!(inventory.len(), 96);
    assert!(inventory.windows(2).all(|w| w[0].name < w[1].name), "inventory must be sorted and unique");
    let expected: BTreeSet<String> = SNAPSHOT_NAMES.iter().chain(&HOST_NAMES).map(|n| format!("LARP_PT_{n}")).collect();
    assert_eq!(expected.len(), 96);
    let documented: BTreeSet<String> = inventory.iter().map(|d| d.name.to_owned()).collect();
    assert_eq!(documented, expected);

    let mut fields = BTreeSet::new();
    for doc in inventory {
        assert!(!doc.values.is_empty() && !doc.default.is_empty() && !doc.source.is_empty(), "{}", doc.name);
        let (group, field) = doc.field.split_once('.').expect("field path is group.field");
        assert!(
            [
                "core",
                "material_queue",
                "sharc",
                "emissive",
                "ray_reconstruction",
                "diagnostics",
                "live_window",
                "reflections",
                "env_lock",
                "direct_di",
            ]
            .contains(&group),
            "{}",
            doc.field
        );
        assert!(!field.is_empty() && fields.insert(doc.field), "duplicate field path {}", doc.field);
    }
    for host in HOST_NAMES {
        let doc = inventory.iter().find(|d| d.name == format!("LARP_PT_{host}")).unwrap();
        assert!(doc.source.contains("outside snapshot"), "{host}");
    }
    // The base-fork variable is documented as non-mod and is not PT configuration.
    let non_mod = PtConfig::non_mod_env();
    assert_eq!(non_mod.len(), 1);
    assert_eq!(non_mod[0].name, "LARP_RT_REFLECT_ROUGH_MAX");
    assert!(non_mod[0].field.is_empty() && non_mod[0].source.contains("NOT PT mod"));
    assert!(!documented.contains("LARP_RT_REFLECT_ROUGH_MAX"));
    assert!(PtConfig::from_env_pairs([("LARP_RT_REFLECT_ROUGH_MAX", "not even a number")]).is_ok());
}

#[test]
fn parser_reads_every_documented_variable_and_nothing_else() {
    let mut asked = BTreeSet::new();
    PtConfig::from_env_map(|name| {
        asked.insert(name.to_owned());
        None
    })
    .unwrap();
    let mut documented = BTreeSet::new();
    for doc in PtConfig::env_inventory() {
        documented.insert(doc.name.to_owned());
        documented.extend(doc.aliases.iter().map(|a| (*a).to_owned()));
    }
    assert_eq!(asked, documented);
}

fn snapshot_root() -> Option<PathBuf> {
    let root = match std::env::var_os("PT_CONTRACT_SNAPSHOT_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(".."),
    };
    root.join("emissive-vodka").join("crates").join("larp-gpu").join("src").join("pt_material.rs").is_file().then_some(root)
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().map(Result::unwrap) {
        let path = entry.path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn upper_literals(line: &str) -> impl Iterator<Item = &str> {
    line.split('"').skip(1).step_by(2).filter(|s| {
        s.len() >= 3
            && !s.starts_with("LARP_")
            && s.as_bytes()[0].is_ascii_uppercase()
            && s.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    })
}

/// Every `LARP_PT_*` name in the snapshot: literal names, plus the keys of
/// each `format!("LARP_PT_{k}")` site (upper-case string literals within a
/// few lines of it).
fn scan_snapshot(root: &Path) -> BTreeSet<String> {
    let mut files = Vec::new();
    walk(&root.join("emissive-vodka"), &mut files);
    walk(&root.join("path-share"), &mut files);
    let mut names = BTreeSet::new();
    for file in files {
        let Ok(text) = std::fs::read_to_string(&file) else { continue };
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            for (at, _) in line.match_indices("LARP_PT_") {
                let rest = &line[at + 8..];
                let suffix: String = rest.chars().take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_').collect();
                if !suffix.is_empty() {
                    names.insert(suffix);
                } else if rest.starts_with('{') {
                    let window = &lines[i.saturating_sub(12)..(i + 7).min(lines.len())];
                    names.extend(window.iter().flat_map(|l| upper_literals(l)).map(str::to_owned));
                }
            }
        }
    }
    names
}

#[test]
fn snapshot_scan_is_fully_covered_by_the_inventory() {
    let Some(root) = snapshot_root() else {
        eprintln!("SKIPPED live snapshot scan: emissive-vodka/ not found (set PT_CONTRACT_SNAPSHOT_DIR); the frozen 80-name list is still enforced");
        return;
    };
    let scanned = scan_snapshot(&root);
    let frozen: BTreeSet<String> = SNAPSHOT_NAMES.iter().map(|n| (*n).to_owned()).collect();
    assert_eq!(scanned, frozen, "the snapshot and the frozen list disagree");
    let documented: BTreeSet<&str> = PtConfig::env_inventory().iter().map(|d| d.name).collect();
    for name in &scanned {
        assert!(documented.contains(format!("LARP_PT_{name}").as_str()), "LARP_PT_{name} is not migrated");
    }
    println!("snapshot scan: {} LARP_PT_* names, all migrated", scanned.len());

    // LARP_PT_SECOND identifiers: SECOND_ROWS plus HybridShift proposal and intfix.
    let material = std::fs::read_to_string(root.join("emissive-vodka/crates/larp-gpu/src/pt_material.rs")).unwrap();
    let rows = &material[material.find("const SECOND_ROWS").unwrap()..];
    let rows = &rows[..rows.find("\n];").unwrap()];
    let mut second: BTreeSet<&str> = rows.lines().filter_map(|l| l.trim().strip_prefix("(\"")?.split('"').next()).collect();
    second.insert("hybridshiftm1");
    second.insert("splitreplaywemissiveneeintfix");
    second.insert("splitreplaywemissivev3hs2");
    second.insert("splitreplaywemissivev3intfix");
    second.insert("splitreplaywemissivev3intfix2");
    assert_eq!(second, SECOND_PROFILES.iter().copied().collect());
}

#[test]
fn defaults_match_the_legacy_unset_behaviour() {
    let c = PtConfig::from_env_map(|_| None).unwrap();
    assert!(c.warnings().is_empty());
    assert_eq!((c.core.diffuse, c.core.sun_tiles), (Flag::Unset, 0));
    assert_eq!((c.live_window.visible, c.live_window.live_rays, c.live_window.picture.clone()), (Flag::Unset, None, None));
    assert_eq!((c.material_queue.split, c.material_queue.second), (Flag::Unset, None));
    assert!(c.sharc.dedup_pl_enabled() && c.sharc.splat_flags == 0 && !c.sharc.sharc.is_on());
    assert_eq!(c.sharc.hybrid_shift, Flag::Unset);
    assert!(c.sharc.hybrid_shift_requested());
    assert_eq!(c.sharc.hybrid_shift_apply, Flag::Unset);
    assert!(!c.sharc.hybrid_shift_apply.is_on());
    assert!(c.emissive.nee_requested() && c.emissive.hybrid_enabled() && !c.emissive.true_emissive.is_on());
    assert_eq!((c.ray_reconstruction.auto, c.ray_reconstruction.native_rays), (RrAuto::Off, NativeRays::Off));
    let d = &c.diagnostics;
    assert_eq!((d.ref_accum, d.ref_mode, d.ref_out.as_path()), (None, 0, Path::new("pt-ref-diffuse.bin")));
    assert_eq!((d.local_meter, d.local_meter_frame, d.dump_gbuf, d.dump_lights), (None, 3075, None, None));
    assert_eq!(d.dump_gbuf_prefix, "pt-gbuf");
    assert_eq!(config::DEFAULT_LOCAL_METER_FRAME, 3075);
}

#[test]
fn typed_values_parse() {
    let c = cfg(&with(&NEE, &[
        ("SUN_TILES", "4"), ("LIVE_RAYS", "<unset>"), ("SPLAT_FLAGS", "0x1F"), ("RR_AUTO", "apply-stats"), ("RR_HIT", "1"),
        ("RR_AUTO_DIR", "C:/auto"), ("REF_ACCUM", " 3000 , 64 "), ("REF_OUT", "out/ref.bin"), ("REF_MODE", "2"),
        ("DUMP_GBUF", "3100"), ("DUMP_GBUF_PREFIX", " shot "), ("DUMP_LIGHTS", "12"), ("DUMP_LIGHTS_OUT", "lights.bin"),
        ("LOCAL_METER", "identity"), ("LOCAL_METER_DIR", "staged"), ("LOCAL_METER_FRAME", "9"), ("TRACE", "0"), ("VISIBLE", "1"),
        ("AO_AUDIT", "1"), ("HISTORY3", "0"),
    ]))
    .unwrap();
    assert_eq!(c.core.sun_tiles, 4);
    assert_eq!(c.core.trace, Flag::Off);
    assert!(c.core.trace.is_present() && !c.core.trace.is_on());
    assert_eq!(c.sharc.splat_flags, 0x1F);
    assert_eq!((c.ray_reconstruction.auto, c.ray_reconstruction.auto.mode_word()), (RrAuto::ApplyStats, 3));
    assert_eq!(c.ray_reconstruction.native_rays, NativeRays::Xy);
    assert_eq!(c.ray_reconstruction.auto_dir.as_deref(), Some(Path::new("C:/auto")));
    let d = &c.diagnostics;
    assert_eq!(d.ref_accum, Some(FrameRange { start: 3000, count: 64 }));
    assert_eq!((d.ref_out.as_path(), d.ref_mode), (Path::new("out/ref.bin"), 2));
    assert_eq!((d.dump_gbuf, d.dump_gbuf_prefix.as_str(), d.dump_lights), (Some(3100), "shot", Some(12)));
    assert_eq!((d.local_meter, d.local_meter_frame), (Some(LocalMeterMode::Identity), 9));
    assert!(d.ao_audit.is_on() && c.live_window.visible.is_on());
    assert_eq!(c.material_queue.history3, Flag::Off);
    let second = c.material_queue.second.unwrap();
    assert_eq!(second.name(), "splitreplaywemissivenee");
    assert!(second.is_split() && second.is_sharc() && second.is_sharc_v2() && second.is_emissive_nee() && !second.is_sharc_v1());
    assert!(c.warnings().is_empty(), "{:?}", c.warnings());
    assert_eq!(cfg(&[("LIVE_RAYS", "zero")]).unwrap().live_window.live_rays, Some(LiveRays::Zero));
    for (text, word) in [("stats", 1), ("apply", 2), ("raw-stats", 5), ("raw-age", 9), ("raw-tiles", 13), ("raw-phase", 17)] {
        assert_eq!(cfg(&[("RR_AUTO", text), ("RR_HIT", "1")]).unwrap().ray_reconstruction.auto.mode_word(), word);
    }
    for name in SECOND_PROFILES {
        assert!(config::SecondProfile::parse(name).is_some());
    }
}

#[test]
fn malformed_values_are_errors_not_silent_defaults() {
    let flags: Vec<&str> = PtConfig::env_inventory().iter().filter(|d| d.values == "0 | 1").map(|d| &d.name[8..]).collect();
    assert_eq!(flags.len(), 70);
    for flag in &flags {
        for bad in ["", "true", "on", "2", " 1", "yes", "01"] {
            assert!(invalid(&[(flag, bad)], flag), "{flag}={bad:?}");
        }
    }
    for (var, bad) in [
        ("SUN_TILES", "5"), ("SUN_TILES", "-1"), ("REF_ACCUM", "10,0"), ("REF_ACCUM", "10"), ("REF_ACCUM", "a,b"),
        ("REF_ACCUM", "1,2,3"), ("REF_ACCUM", "1;2"), ("SECOND", "bogus"), ("SECOND", "Receipt"), ("LIVE_RAYS", "1"),
        ("RR_AUTO", "on"), ("RR_NATIVE_RAYS", "yes"), ("LOCAL_METER", "both"), ("LOCAL_METER_FRAME", "200001"),
        ("SPLAT_FLAGS", "0xZZ"), ("SPLAT_FLAGS", "4294967296"), ("REF_MODE", "-1"), ("DUMP_GBUF", "soon"),
        ("DUMP_LIGHTS", "4294967296"), ("SPLIT", "yes"),
    ] {
        assert!(invalid(&[(var, bad)], var), "{var}={bad:?}");
    }
    // Everything wrong is reported in one pass.
    let all = issues(&[("DIFFUSE", "maybe"), ("SUN_TILES", "9"), ("SECOND", "nope"), ("BOGUS", "1")]);
    assert_eq!(all.len(), 4, "{all:?}");
    let message = ConfigError { issues: all }.to_string();
    assert!(message.contains("4 issue(s)") && message.contains("LARP_PT_SUN_TILES") && message.contains("LARP_PT_BOGUS"));
}

#[test]
fn unknown_pt_variables_are_rejected() {
    assert_eq!(issues(&[("DIFUSE", "1")]), vec![ConfigIssue::UnknownVariable { var: "LARP_PT_DIFUSE".into() }]);
    assert!(matches!(issues(&[("", "1")]).as_slice(), [ConfigIssue::UnknownVariable { .. }]));
    // Other prefixes are not this crate's business.
    assert!(PtConfig::from_env_pairs([("LARP_RR_PRESET", "x"), ("LARP_SHADER_REPLACE", "y"), ("PATH", "z")]).is_ok());
}

#[test]
fn legacy_alias_is_read_only_when_the_canonical_name_is_unset() {
    let off = PtConfig::from_env_pairs([("PT_EMISSIVE_NEE", "0")]).unwrap();
    assert_eq!(off.emissive.emissive_nee, Flag::Off);
    assert!(!off.emissive.nee_requested());
    let both = PtConfig::from_env_pairs([("PT_EMISSIVE_NEE", "1"), ("LARP_PT_EMISSIVE_NEE", "0")]).unwrap();
    assert_eq!(both.emissive.emissive_nee, Flag::Off);
    let bad = PtConfig::from_env_pairs([("PT_EMISSIVE_NEE", "x")]).unwrap_err();
    assert!(matches!(&bad.issues[0], ConfigIssue::InvalidValue { var, .. } if var == "PT_EMISSIVE_NEE"));

    let hybrid_off = PtConfig::from_env_pairs([("PT_HYBRID_EMISSIVE", "0")]).unwrap();
    assert_eq!(hybrid_off.emissive.hybrid_emissive, Flag::Off);
    assert!(!hybrid_off.emissive.hybrid_enabled());
    let hybrid_both = PtConfig::from_env_pairs([("PT_HYBRID_EMISSIVE", "0"), ("LARP_PT_HYBRID_EMISSIVE", "1"), ("LARP_PT_DIFFUSE", "1"), ("LARP_PT_REPLAY", "1"), ("LARP_PT_NEAR", "1"), ("LARP_PT_HIDDEN", "1"), ("LARP_PT_EXACT_REPLAY", "1"), ("LARP_PT_RETRY", "1"), ("LARP_PT_RR_GUARD", "1"), ("LARP_PT_TWO_OFFER", "1"), ("LARP_PT_SPLIT", "1"), ("LARP_PT_SECOND", "splitreplaywemissivev3intfix"), ("LARP_PT_SHARC", "1")]).unwrap();
    assert_eq!(hybrid_both.emissive.hybrid_emissive, Flag::On);
    assert!(hybrid_both.emissive.hybrid_enabled());
    let hybrid_bad = PtConfig::from_env_pairs([("PT_HYBRID_EMISSIVE", "x")]).unwrap_err();
    assert!(matches!(&hybrid_bad.issues[0], ConfigIssue::InvalidValue { var, .. } if var == "PT_HYBRID_EMISSIVE"));

    let hs_off = PtConfig::from_env_pairs([("PT_HYBRID_SHIFT", "0")]).unwrap();
    assert_eq!(hs_off.sharc.hybrid_shift, Flag::Off);
    assert!(!hs_off.sharc.hybrid_shift_requested());
    assert!(warned(&hs_off, "HYBRID_SHIFT"));
    let hs_on = PtConfig::from_env_pairs([
        ("PT_HYBRID_SHIFT", "1"),
        ("LARP_PT_DIFFUSE", "1"),
        ("LARP_PT_REPLAY", "1"),
        ("LARP_PT_NEAR", "1"),
        ("LARP_PT_HIDDEN", "1"),
        ("LARP_PT_EXACT_REPLAY", "1"),
        ("LARP_PT_RETRY", "1"),
        ("LARP_PT_RR_GUARD", "1"),
        ("LARP_PT_TWO_OFFER", "1"),
        ("LARP_PT_SPLIT", "1"),
        ("LARP_PT_SECOND", "splitreplaywemissivev3hs2"),
        ("LARP_PT_SHARC", "1"),
    ])
    .unwrap();
    assert_eq!(hs_on.sharc.hybrid_shift, Flag::On);
    assert!(hs_on.sharc.hybrid_shift_requested());
    let hs_sec = hs_on.material_queue.second.unwrap();
    assert!(hs_sec.is_split() && hs_sec.is_sharc_v2() && hs_sec.is_sharc_v3() && hs_sec.is_emissive_nee() && hs_sec.is_hybrid_shift_v2());
    let hs_bad = PtConfig::from_env_pairs([("PT_HYBRID_SHIFT", "x")]).unwrap_err();
    assert!(matches!(&hs_bad.issues[0], ConfigIssue::InvalidValue { var, .. } if var == "PT_HYBRID_SHIFT"));
    assert!(requires(&[("HYBRID_SHIFT", "1")], "HYBRID_SHIFT", "LARP_PT_SHARC=1"));
    assert!(requires(&with(&NEE, &[("HYBRID_SHIFT", "1")]), "HYBRID_SHIFT", "splitreplaywemissivev3hs2"));
    assert!(requires(&[("HYBRID_SHIFT_APPLY", "1")], "HYBRID_SHIFT_APPLY", "LARP_PT_SHARC=1"));
    assert!(requires(&with(&NEE, &[("HYBRID_SHIFT_APPLY", "1")]), "HYBRID_SHIFT_APPLY", "splitreplaywemissivev3hs2"));
    let hsa_on = PtConfig::from_env_pairs([
        ("LARP_PT_HYBRID_SHIFT_APPLY", "1"),
        ("LARP_PT_DIFFUSE", "1"),
        ("LARP_PT_REPLAY", "1"),
        ("LARP_PT_NEAR", "1"),
        ("LARP_PT_HIDDEN", "1"),
        ("LARP_PT_EXACT_REPLAY", "1"),
        ("LARP_PT_RETRY", "1"),
        ("LARP_PT_RR_GUARD", "1"),
        ("LARP_PT_TWO_OFFER", "1"),
        ("LARP_PT_SPLIT", "1"),
        ("LARP_PT_SECOND", "splitreplaywemissivev3hs2"),
        ("LARP_PT_SHARC", "1"),
    ])
    .unwrap();
    assert!(hsa_on.sharc.hybrid_shift_apply.is_on());
    assert!(conflict(
        &with(&NEE, &[("SECOND", "splitreplaywemissivev3hs2"), ("EMISSIVE_NEE", "<unset>"), ("HYBRID_SHIFT", "0"), ("HYBRID_SHIFT_APPLY", "1")]),
        "HYBRID_SHIFT_APPLY",
        "HYBRID_SHIFT",
    ));
}

#[test]
fn sharc_dependents_require_sharc() {
    for var in ["TRUE_EMISSIVE", "EMISSIVE_NEE", "DEDUP_PL"] {
        assert!(requires(&[(var, "1")], var, "LARP_PT_SHARC=1"), "{var}");
        assert!(requires(&with(&NEE, &[("SHARC", "0")]), var, "LARP_PT_SHARC=1"), "{var}");
    }
    // Explicit "off" without SHaRC is only worth a warning.
    let c = cfg(&[("DEDUP_PL", "0"), ("EMISSIVE_NEE", "0")]).unwrap();
    assert!(warned(&c, "DEDUP_PL") && warned(&c, "EMISSIVE_NEE") && !c.sharc.dedup_pl_enabled());
    assert!(requires(&[("SHARC", "1")], "SHARC", "LARP_PT_DIFFUSE=1"));
    assert!(requires(&[("SHARC", "1"), ("DIFFUSE", "1")], "SHARC", "LARP_PT_SPLIT=1"));
    assert!(requires(&with(&NEE, &[("SECOND", "splitreplayw"), ("EMISSIVE_NEE", "<unset>")]), "SHARC", "LARP_PT_SECOND"));
    // NEE needs a NEE pack, not just any SHaRC pack.
    assert!(requires(&with(&NEE, &[("SECOND", "splitreplaywemissive")]), "EMISSIVE_NEE", "splitreplaywemissivenee"));
    assert!(cfg(&with(&NEE, &[("SECOND", "splitreplaywemissive"), ("EMISSIVE_NEE", "<unset>")])).is_ok());
    assert!(cfg(&with(&NEE, &[("SECOND", "splitreplaywsharcmeter"), ("EMISSIVE_NEE", "<unset>")])).is_ok());
}

#[test]
fn no_probe_fallback_rules() {
    assert!(requires(&[("NO_PROBE_FALLBACK", "1")], "NO_PROBE_FALLBACK", "LARP_PT_DIFFUSE=1"));
    assert!(conflict(&with(&NEE, &[("NO_PROBE_FALLBACK", "1")]), "NO_PROBE_FALLBACK", "EMISSIVE_NEE"));
    let c = cfg(&with(&NEE, &[("NO_PROBE_FALLBACK", "1"), ("EMISSIVE_NEE", "<unset>")])).unwrap();
    assert!(warned(&c, "NO_PROBE_FALLBACK"));
    assert_eq!(c.warnings().iter().filter(|w| w.var == "LARP_PT_NO_PROBE_FALLBACK").count(), 2);
    // The reference mode: bit 12 only, bits 13/14 cleared even when armed or pre-set.
    assert_eq!(c.gather_arm_bits(0x6005, true, true), 0x1005);
    let plain = cfg(&[("DIFFUSE", "1"), ("NO_PROBE_FALLBACK", "1")]).unwrap();
    assert!(plain.warnings().is_empty());
    assert_eq!(plain.gather_arm_bits(0, false, false), 0x1000);

    let nee = cfg(&NEE).unwrap();
    assert_eq!(nee.gather_arm_bits(0x3, false, false), 0x3);
    assert_eq!(nee.gather_arm_bits(0x3, true, false), 0x4003);
    assert_eq!(nee.gather_arm_bits(0x3, true, true), 0x6003);
    let nee_off = cfg(&with(&NEE, &[("EMISSIVE_NEE", "0")])).unwrap();
    assert_eq!(nee_off.gather_arm_bits(0, true, true), 0x4000);
}

#[test]
fn reference_accumulator_and_local_meter_rules() {
    assert!(requires(&[("LOCAL_METER", "identity")], "LOCAL_METER", "LARP_PT_LOCAL_METER_DIR"));
    let meter = [("LOCAL_METER", "active"), ("LOCAL_METER_DIR", "staged")];
    assert!(cfg(&meter).is_ok());
    assert!(conflict(&with(&meter, &[("PICTURE", "final")]), "LOCAL_METER", "PICTURE"));
    assert!(cfg(&with(&meter, &[("PICTURE", "  ")])).is_ok(), "a blank picture selector is unset, as in the legacy test");
    // The active counterfactual and the reference accumulator are incompatible.
    assert!(conflict(&with(&meter, &[("REF_ACCUM", "3000,64")]), "LOCAL_METER", "REF_ACCUM"));
    let identity = with(&meter, &[("LOCAL_METER", "identity"), ("REF_ACCUM", "3000,64")]);
    assert!(warned(&cfg(&with(&identity, &[("LOCAL_METER_FRAME", "3063")])).unwrap(), "LOCAL_METER_FRAME"));
    assert!(cfg(&with(&identity, &[("LOCAL_METER_FRAME", "3064")])).unwrap().warnings().is_empty());
    assert!(cfg(&identity).unwrap().warnings().is_empty(), "the default frame 3075 is outside 3000..3064");
}

#[test]
fn frame_range_bounds() {
    let range = FrameRange { start: 3000, count: 64 };
    assert!(range.contains(3000) && range.contains(3063) && !range.contains(3064) && !range.contains(2999));
    assert!(FrameRange { start: u64::MAX, count: 1 }.contains(u64::MAX));
    assert_eq!(cfg(&[("REF_ACCUM", "18446744073709551615,4294967295")]).unwrap().diagnostics.ref_accum.unwrap().count, u32::MAX);
}

#[test]
fn split_and_cohort_gates_reject_contradictions() {
    assert!(requires(&[("SPLIT", "0")], "SPLIT", "unset or 1"));
    for dep in ["REPLAY", "NEAR", "HIDDEN", "EXACT_REPLAY", "RETRY", "RR_GUARD", "TWO_OFFER"] {
        assert!(requires(&with(&NEE, &[(dep, "<unset>")]), "SPLIT", dep), "{dep}");
    }
    assert!(requires(&with(&NEE, &[("SECOND", "receipt"), ("SHARC", "<unset>"), ("EMISSIVE_NEE", "<unset>"), ("TRUE_EMISSIVE", "<unset>"), ("DEDUP_PL", "<unset>")]), "SPLIT", "split LARP_PT_SECOND"));
    assert!(requires(&[("SECOND", "splitreplay")], "SECOND", "LARP_PT_SPLIT=1"));
    for other in ["EARLY_PRIVATE", "PUBLICATION", "RECOVER_MATERIALS"] {
        assert!(conflict(&with(&NEE, &[(other, "0")]), "SPLIT", other), "{other}");
    }
    for cohort in ["TRANSFER", "TEMPORAL_OFFER", "TEMPORAL_SHADE", "STRATA", "PUBLICATION"] {
        assert!(requires(&[(cohort, "1")], cohort, "LARP_PT_TWO_OFFER=1"), "{cohort}");
        assert!(cfg(&[(cohort, "1"), ("TWO_OFFER", "1")]).is_ok(), "{cohort}");
    }
    let two = [("TWO_OFFER", "1")];
    for (a, b) in [
        ("TEMPORAL_OFFER", "TRANSFER"), ("TEMPORAL_SHADE", "TEMPORAL_OFFER"), ("TEMPORAL_SHADE", "TRANSFER"),
        ("STRATA", "TRANSFER"), ("STRATA", "TEMPORAL_OFFER"), ("STRATA", "TEMPORAL_SHADE"), ("PUBLICATION", "STRATA"),
        ("PUBLICATION", "TRANSFER"), ("PUBLICATION", "TEMPORAL_OFFER"), ("PUBLICATION", "TEMPORAL_SHADE"),
    ] {
        assert!(conflict(&with(&two, &[(a, "1"), (b, "1")]), a, b), "{a} vs {b}");
    }
    assert!(conflict(&with(&two, &[("PUBLICATION", "1"), ("TEMPORAL_SHADE", "0")]), "PUBLICATION", "TEMPORAL_SHADE"));
    assert!(conflict(&with(&two, &[("STRATA", "1"), ("SECOND", "receipt")]), "STRATA", "SECOND"));
    assert!(conflict(&with(&two, &[("PUBLICATION", "1"), ("SECOND", "receipt")]), "PUBLICATION", "SECOND"));
    assert!(conflict(&[("EARLY_PRIVATE", "1"), ("EXACT_REPLAY", "0")], "EARLY_PRIVATE", "EXACT_REPLAY"));
    assert!(conflict(&[("LIVE_RAYS", "on"), ("REUSE_AUDIT", "1")], "LIVE_RAYS", "REUSE_AUDIT"));
    assert!(conflict(&[("LIVE_RAYS", "zero"), ("TWO_OFFER", "1")], "LIVE_RAYS", "TWO_OFFER"));
}

#[test]
fn inert_and_orphaned_settings_only_warn() {
    let c = cfg(&[("SUN", "1"), ("LOCAL", "1"), ("PACKET_TAIL_NEXT", "1"), ("RR_GUARD", "1"), ("RR_AUTO", "stats"), ("RR_MIRROR", "1")]).unwrap();
    for var in ["SUN", "LOCAL", "PACKET_TAIL_NEXT", "RR_GUARD", "RR_AUTO"] {
        assert!(warned(&c, var), "{var}: {:?}", c.warnings());
    }
    assert!(c.warnings().iter().any(|w| w.message.contains("LARP_PT_RR_NATIVE_RAYS=xy")));
    let orphans = cfg(&[
        ("REF_OUT", "a.bin"), ("REF_MODE", "1"), ("LOCAL_METER_DIR", "d"), ("LOCAL_METER_FRAME", "5"), ("LOCAL_METER_OUT", "o"),
        ("DUMP_GBUF_PREFIX", "p"), ("DUMP_LIGHTS_OUT", "l"), ("RR_AUTO_DIR", "r"),
    ])
    .unwrap();
    for var in ["REF_OUT", "REF_MODE", "LOCAL_METER_DIR", "LOCAL_METER_FRAME", "LOCAL_METER_OUT", "DUMP_GBUF_PREFIX", "DUMP_LIGHTS_OUT", "RR_AUTO_DIR"] {
        assert!(warned(&orphans, var), "{var}");
    }
    assert_eq!(orphans.warnings().len(), 8);
    assert!(cfg(&[("DIFFUSE", "1"), ("SUN", "1"), ("LOCAL", "1")]).unwrap().warnings().is_empty());
}

#[test]
fn process_environment_entry_point_agrees_with_the_pair_entry_point() {
    let from_env = PtConfig::from_env();
    let pairs: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect();
    assert_eq!(from_env, PtConfig::from_env_pairs(pairs));
}

/// `cargo test --test config inventory_markdown -- --nocapture` prints the
/// legacy-variable mapping table for the environment-variable inventory.
#[test]
fn inventory_markdown_table_has_one_row_per_variable() {
    let cell = |text: &str| text.replace('|', "\\|");
    let mut table = String::from("| # | Variable | Values | When unset | `PtConfig` field | Legacy reader |\n|---|---|---|---|---|---|\n");
    for (i, d) in PtConfig::env_inventory().iter().enumerate() {
        let alias = if d.aliases.is_empty() { String::new() } else { format!(" (alias `{}`)", d.aliases.join("`, `")) };
        table += &format!(
            "| {} | `{}`{alias} | {} | {} | `{}` | {} |\n",
            i + 1,
            d.name,
            cell(d.values),
            cell(d.default),
            d.field,
            cell(d.source)
        );
    }
    assert_eq!(table.lines().count(), 2 + 96);
    println!("{table}");
}

#[test]
fn play_pt_mod_and_host_hook_env_vars_parse_cleanly() {
    let play_stack = [
        ("HIDDEN", "1"), ("VISIBLE", "1"), ("RR_LOG", "1"), ("RR_HIT", "1"), ("TRACE", "0"),
        ("DIFFUSE", "1"), ("RR_CAMERA", "1"), ("MATERIAL", "1"), ("REPLAY", "1"), ("SUN", "1"),
        ("LOCAL", "1"), ("NEAR", "1"), ("PREDICT", "1"), ("FRESH", "1"), ("RR_CAMERA_SIGN", "1"),
        ("RR_MIRROR", "1"), ("RR_PRIMARY_MIRROR", "1"), ("RR_NATIVE_RAYS", "xy"), ("RR_LENS", "1"),
        ("RR_RASTER", "1"), ("WIDE_QUEUE", "1"), ("RR_PACKET", "1"), ("RR_VIEWPORT", "1"),
        ("RR_GUARD", "1"), ("TWO_OFFER", "1"), ("RETRY", "1"),
        ("SECOND", "splitreplaywemissiveneeintfix"), ("EXACT_REPLAY", "1"), ("SPLIT", "1"),
        ("SHARC", "1"), ("DEDUP_PL", "1"), ("TRUE_EMISSIVE", "1"),
        ("REFLECTION_FULL", "1"), ("REFLECT_ROUGH_MAX", "0.800"),
        ("LOCK_TIME", "13:30:15"), ("LOCK_WEATHER", "extrasunny"), ("LOG_ENV", "1"),
    ];
    let c = cfg(&play_stack).unwrap();
    assert!(c.warnings().is_empty(), "{:?}", c.warnings());
    let second = c.material_queue.second.unwrap();
    assert_eq!(second.name(), "splitreplaywemissiveneeintfix");
    assert!(second.is_split() && second.is_sharc() && second.is_sharc_v2() && !second.is_sharc_v3() && second.is_emissive_nee());
    let v3 = cfg(&with(&play_stack, &[("SECOND", "splitreplaywemissivev3intfix")])).unwrap();
    assert!(v3.warnings().is_empty(), "{:?}", v3.warnings());
    let v3_second = v3.material_queue.second.unwrap();
    assert_eq!(v3_second.name(), "splitreplaywemissivev3intfix");
    assert!(v3_second.is_split() && v3_second.is_sharc() && v3_second.is_sharc_v2() && v3_second.is_sharc_v3() && v3_second.is_emissive_nee());
    assert!(v3.emissive.hybrid_enabled());
    assert_eq!(c.reflections.reflection_full, Some(true));
    assert_eq!(c.reflections.reflect_rough_max, ReflectRoughMax::from_f32(0.8));
    assert_eq!(c.env_lock.lock_time, Some(LockedTime { hour: 13, minute: 30, second: 15 }));
    assert_eq!(c.env_lock.lock_weather, Some(0));
    assert_eq!(c.env_lock.log_env, Flag::On);

    // Off / disable aliases and numeric weather indices.
    let off = cfg(&[
        ("REFLECTION_FULL", "auto"),
        ("REFLECT_ROUGH_MAX", "off"),
        ("LOCK_TIME", "off"),
        ("LOCK_WEATHER", "dynamic"),
        ("LOG_ENV", "false"),
    ])
    .unwrap();
    assert_eq!(off.reflections.reflection_full, Some(false));
    assert_eq!(off.reflections.reflect_rough_max, None);
    assert_eq!(off.env_lock.lock_time, None);
    assert_eq!(off.env_lock.lock_weather, None);
    assert_eq!(off.env_lock.log_env, Flag::Off);

    assert_eq!(cfg(&[("LOCK_WEATHER", "14")]).unwrap().env_lock.lock_weather, Some(14));
    assert_eq!(cfg(&[("LOCK_TIME", "23")]).unwrap().env_lock.lock_time, Some(LockedTime { hour: 23, minute: 0, second: 0 }));

    // Invalid values fail closed.
    for (var, bad) in [
        ("REFLECTION_FULL", "maybe"),
        ("REFLECT_ROUGH_MAX", "0.49"),
        ("REFLECT_ROUGH_MAX", "1.01"),
        ("LOCK_TIME", "24:00"),
        ("LOCK_TIME", "12:60"),
        ("LOCK_WEATHER", "256"),
        ("LOCK_WEATHER", "bogus"),
        ("LOG_ENV", "maybe"),
    ] {
        assert!(invalid(&[(var, bad)], var), "{var}={bad:?}");
    }
}
