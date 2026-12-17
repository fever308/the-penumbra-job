//! [`PtConfig`]: the single typed, immutable replacement for every
//! `LARP_PT_*` environment lookup of the legacy path tracer.
//!
//! Parsing is strict. A flag is unset, `0` or `1`; anything else is a
//! [`ConfigIssue::InvalidValue`] instead of a silent "off". All issues of one
//! environment are collected and returned together.
//!
//! Three severities come out of validation:
//! * **errors** ([`ConfigError`]): malformed values, unknown `LARP_PT_*`
//!   names, combinations the legacy gates reject outright, and the
//!   requirements listed in the job contract (for example `TRUE_EMISSIVE`,
//!   `EMISSIVE_NEE` and `DEDUP_PL` need `SHARC`);
//! * **warnings** ([`PtConfig::warnings`]): flags that are well-formed but
//!   inert because a prerequisite is off, orphaned output paths, and
//!   `NO_PROBE_FALLBACK` overriding SHaRC;
//! * everything else parses silently.
//!
//! Legacy presence semantics are preserved by [`Flag`]: several legacy gates
//! treat "set to anything" as a conflict, so `Flag::Off` (explicit `0`) is
//! distinct from `Flag::Unset`.
use crate::error::{ConfigError, ConfigIssue};
use crate::layout::{NO_PROBE_FALLBACK_BIT, SHARC_ARM_BIT, SHARC_EMISSIVE_NEE_BIT};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// A `0`/`1` environment switch that remembers whether it was set at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Flag {
    #[default]
    Unset,
    Off,
    On,
}

impl Flag {
    pub const fn is_on(self) -> bool {
        matches!(self, Self::On)
    }
    /// True for both `0` and `1`: the legacy "variable exists" test.
    pub const fn is_present(self) -> bool {
        !matches!(self, Self::Unset)
    }
}

/// `LARP_PT_LIVE_RAYS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveRays {
    Zero,
    On,
}

/// `LARP_PT_RR_NATIVE_RAYS`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeRays {
    #[default]
    Off,
    /// `check`: measure only.
    Check,
    /// `xy`: use native ray XY.
    Xy,
}

/// `LARP_PT_RR_AUTO`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RrAuto {
    #[default]
    Off,
    Stats,
    Apply,
    ApplyStats,
    RawStats,
    RawAge,
    RawTiles,
    RawPhase,
}

impl RrAuto {
    const NAMES: [(&'static str, Self); 7] = [
        ("stats", Self::Stats),
        ("apply", Self::Apply),
        ("apply-stats", Self::ApplyStats),
        ("raw-stats", Self::RawStats),
        ("raw-age", Self::RawAge),
        ("raw-tiles", Self::RawTiles),
        ("raw-phase", Self::RawPhase),
    ];
    /// The legacy numeric mode word (`rr/auto.rs`).
    pub const fn mode_word(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Stats => 1,
            Self::Apply => 2,
            Self::ApplyStats => 3,
            Self::RawStats => 5,
            Self::RawAge => 9,
            Self::RawTiles => 13,
            Self::RawPhase => 17,
        }
    }
}

/// `LARP_PT_LOCAL_METER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalMeterMode {
    Identity,
    Active,
}

/// `LARP_PT_REF_ACCUM=<start_frame>,<count>` with `count > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRange {
    pub start: u64,
    pub count: u32,
}

impl FrameRange {
    pub fn contains(self, frame: u64) -> bool {
        frame >= self.start && frame - self.start < u64::from(self.count)
    }
}

/// A validated `LARP_PT_SECOND` profile identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SecondProfile(&'static str);

/// `LARP_PT_REFLECT_ROUGH_MAX`: validated Tier-2 reflection roughness cutoff in `0.5..=1.0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReflectRoughMax(u32);

impl ReflectRoughMax {
    pub fn from_f32(v: f32) -> Option<Self> {
        (v.is_finite() && (0.5..=1.0).contains(&v)).then(|| Self(v.to_bits()))
    }
    pub fn value(self) -> f32 {
        f32::from_bits(self.0)
    }
    pub const fn to_bits(self) -> u32 {
        self.0
    }
}

/// `LARP_PT_LOCK_TIME`: deterministic clock lock (`00:00:00`..=`23:59:59`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LockedTime {
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

/// Every `LARP_PT_SECOND` identifier in `pt_material.rs` `SECOND_ROWS`, plus
/// `hybridshiftm1` and `splitreplaywemissivev3hs2` (HybridShift v1/v2 profiles).
pub const SECOND_PROFILES: [&str; 40] = [
    "core", "fold", "gate", "hybridshiftm1", "initial", "initialemitters", "pairedsky", "receipt", "receiptmeter",
    "receiptshare", "receiptwmeter", "receiptwquiet", "receiptzcamera", "receiptzmeter", "receiptzwitness",
    "reservoir", "split", "splitmeter", "splitreplay", "splitreplaymeter", "splitreplayw", "splitreplaywemissive",
    "splitreplaywemissivemeter", "splitreplaywemissivenee", "splitreplaywemissiveneeintfix",
    "splitreplaywemissiveneemeter", "splitreplaywemissivev3hs2", "splitreplaywemissivev3intfix",
    "splitreplaywemissivev3intfix2", "splitreplaywsharc", "splitreplaywsharcmeter",
    "splitshare", "splitwmeter", "splitwquiet", "splitzcamera", "splitzmeter", "splitzwitness", "visits", "writer",
    "writer-ticket",
];

impl SecondProfile {
    pub fn parse(text: &str) -> Option<Self> {
        SECOND_PROFILES.iter().copied().find(|name| *name == text).map(Self)
    }
    pub const fn name(self) -> &'static str {
        self.0
    }
    /// `split_name()` in `pt_material.rs`: profiles with dual A/B queues.
    pub fn is_split(self) -> bool {
        self.0.starts_with("split")
    }
    pub fn is_sharc_v1(self) -> bool {
        matches!(self.0, "splitreplaywsharc" | "splitreplaywsharcmeter")
    }
    pub fn is_sharc_v2(self) -> bool {
        self.0.starts_with("splitreplaywemissive")
    }
    pub fn is_sharc_v3(self) -> bool {
        matches!(
            self.0,
            "splitreplaywemissivev3intfix" | "splitreplaywemissivev3intfix2" | "splitreplaywemissivev3hs2"
        )
    }
    pub fn is_hybrid_shift_v2(self) -> bool {
        matches!(self.0, "splitreplaywemissivev3hs2")
    }
    pub fn is_sharc(self) -> bool {
        self.is_sharc_v1() || self.is_sharc_v2()
    }
    pub fn is_emissive_nee(self) -> bool {
        matches!(
            self.0,
            "splitreplaywemissivenee"
                | "splitreplaywemissiveneemeter"
                | "splitreplaywemissiveneeintfix"
                | "splitreplaywemissivev3intfix"
                | "splitreplaywemissivev3intfix2"
                | "splitreplaywemissivev3hs2"
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Core {
    pub diffuse: Flag,
    pub trace: Flag,
    pub sun: Flag,
    pub local: Flag,
    /// Sun tile mode `0..=4`.
    pub sun_tiles: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveWindow {
    pub visible: Flag,
    pub hidden: Flag,
    pub live_rays: Option<LiveRays>,
    /// Opaque picture selector; its consumer lives in a host file outside the
    /// snapshot. Only "set and non-empty" is known to matter.
    pub picture: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialQueue {
    pub material: Flag,
    pub replay: Flag,
    pub near: Flag,
    pub wide_queue: Flag,
    pub retry: Flag,
    pub predict: Flag,
    pub fresh: Flag,
    /// Unset or `1`; the legacy gate rejects every pack when it is set to anything else.
    pub split: Flag,
    pub second: Option<SecondProfile>,
    pub two_offer: Flag,
    pub transfer: Flag,
    pub temporal_offer: Flag,
    pub temporal_shade: Flag,
    pub strata: Flag,
    pub publication: Flag,
    pub publication_dense: Flag,
    pub early_private: Flag,
    pub exact_replay: Flag,
    pub recover_materials: Flag,
    pub history3: Flag,
    pub ordered_inputs: Flag,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sharc {
    pub sharc: Flag,
    pub no_probe_fallback: Flag,
    /// Analytic `plRecords` dedup; on unless explicitly `0`.
    pub dedup_pl: Flag,
    pub splat_flags: u32,
    /// HybridShift v2 temporal resampling (`LARP_PT_HYBRID_SHIFT` / `PT_HYBRID_SHIFT`);
    /// unset/off unless a HybridShift v2 profile is active, explicit `0` disables.
    pub hybrid_shift: Flag,
    /// Opt-in HybridShift v2 pre-H diffuse display-apply (`LARP_PT_HYBRID_SHIFT_APPLY` / `PT_HYBRID_SHIFT_APPLY`);
    /// default unset/off (`false`).
    pub hybrid_shift_apply: Flag,
}

impl Sharc {
    pub const fn dedup_pl_enabled(&self) -> bool {
        !matches!(self.dedup_pl, Flag::Off)
    }
    pub const fn hybrid_shift_requested(&self) -> bool {
        !matches!(self.hybrid_shift, Flag::Off)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Emissive {
    pub true_emissive: Flag,
    /// Stage 2 emissive NEE; requested unless explicitly `0`.
    pub emissive_nee: Flag,
    /// SHaRC v3 hybrid deferred + forward emissive gate (`0x70` vs `0x10`); on unless explicitly `0`.
    pub hybrid_emissive: Flag,
}

impl Emissive {
    pub const fn nee_requested(&self) -> bool {
        !matches!(self.emissive_nee, Flag::Off)
    }
    pub const fn hybrid_enabled(&self) -> bool {
        !matches!(self.hybrid_emissive, Flag::Off)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RayReconstruction {
    pub auto: RrAuto,
    pub auto_dir: Option<PathBuf>,
    pub camera: Flag,
    pub camera_sign: Flag,
    pub guard: Flag,
    pub hit: Flag,
    pub lens: Flag,
    pub log: Flag,
    pub mirror: Flag,
    pub mirror_stats: Flag,
    pub native_rays: NativeRays,
    pub ownership3: Flag,
    pub packet: Flag,
    pub primary_mirror: Flag,
    pub raster: Flag,
    pub viewport: Flag,
    pub packet_tail: Flag,
    pub packet_tail_material: Flag,
    pub packet_tail_next: Flag,
    pub bootstrap_meter: Flag,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostics {
    pub ao_audit: Flag,
    pub dump_lights: Option<u32>,
    pub dump_lights_out: Option<PathBuf>,
    pub dump_gbuf: Option<u64>,
    pub dump_gbuf_prefix: String,
    pub rr_depth_audit: Flag,
    pub rr_early_audit: Flag,
    pub rr_guide_audit: Flag,
    pub rr_pair_audit: Flag,
    pub rr_pass_audit: Flag,
    pub rr_prefix_audit: Flag,
    pub rr_scene_audit: Flag,
    pub rr_xy_audit: Flag,
    pub reuse_audit: Flag,
    pub projection_proof: Flag,
    pub track_writers: Flag,
    pub track_unpaired: Flag,
    pub ref_accum: Option<FrameRange>,
    pub ref_out: PathBuf,
    pub ref_mode: u32,
    pub local_meter: Option<LocalMeterMode>,
    pub local_meter_dir: Option<PathBuf>,
    pub local_meter_frame: u64,
    pub local_meter_out: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reflections {
    /// Explicit `LARP_PT_REFLECTION_FULL` override (`Some(true)` = full, `Some(false)` = auto, `None` = unset).
    pub reflection_full: Option<bool>,
    /// Optional Tier-2 reflection roughness cutoff (`LARP_PT_REFLECT_ROUGH_MAX` in `0.5..=1.0`).
    pub reflect_rough_max: Option<ReflectRoughMax>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvLock {
    /// `LARP_PT_LOCK_TIME` (`HH`, `HH:MM`, or `HH:MM:SS`).
    pub lock_time: Option<LockedTime>,
    /// `LARP_PT_LOCK_WEATHER` (`0..=255` or named weather alias).
    pub lock_weather: Option<u8>,
    /// `LARP_PT_LOG_ENV` (`0`/`1`/`true`/`false`/`on`/`off`).
    pub log_env: Flag,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectDi {
    /// `LARP_PT_DIRECT_DI`: opt-in unified primary direct lighting PT (default off).
    pub pt_direct_di: Flag,
    /// `LARP_PT_CHAR_ONLY_LIGHTS` (alias `PT_CHAR_ONLY_LIGHTS`): default on (shipped look).
    pub pt_char_only_lights: Flag,
    /// `LARP_PT_TLPS_OVERRIDE_DIR`: optional unpinned dev folder override for `<hash>.pixel.dxil`.
    pub pt_tlps_override_dir: Option<PathBuf>,
    /// `LARP_PT_DIRECT_DI_SUN`: direct sun evaluation (default on).
    pub sun: Flag,
    /// `LARP_PT_DIRECT_DI_LOCAL`: ReSTIR DI local lights (default on).
    pub local: Flag,
    /// `LARP_PT_DIRECT_DI_TEMPORAL`: temporal resampling (default on).
    pub temporal: Flag,
    /// `LARP_PT_DIRECT_DI_SPATIAL`: spatial resampling (default on).
    pub spatial: Flag,
    /// `LARP_PT_DIRECT_DI_BOILING`: ReSTIR DI boiling filter (default on).
    pub boiling: Flag,
}

impl DirectDi {
    pub const fn enabled(&self) -> bool {
        self.pt_direct_di.is_on()
    }
    pub const fn char_only_lights(&self) -> bool {
        !matches!(self.pt_char_only_lights, Flag::Off)
    }
    pub const fn sun_enabled(&self) -> bool {
        !matches!(self.sun, Flag::Off)
    }
    pub const fn local_enabled(&self) -> bool {
        !matches!(self.local, Flag::Off)
    }
    pub const fn temporal_enabled(&self) -> bool {
        !matches!(self.temporal, Flag::Off)
    }
    pub const fn spatial_enabled(&self) -> bool {
        !matches!(self.spatial, Flag::Off)
    }
    pub const fn boiling_enabled(&self) -> bool {
        !matches!(self.boiling, Flag::Off)
    }
}

/// A well-formed setting that will not do what its name suggests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigWarning {
    pub var: &'static str,
    pub message: String,
}

/// The complete PT configuration. Build it once at start-up and share it by
/// reference; there are no setters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtConfig {
    pub core: Core,
    pub material_queue: MaterialQueue,
    pub sharc: Sharc,
    pub emissive: Emissive,
    pub ray_reconstruction: RayReconstruction,
    pub diagnostics: Diagnostics,
    pub live_window: LiveWindow,
    pub reflections: Reflections,
    pub env_lock: EnvLock,
    pub direct_di: DirectDi,
    warnings: Vec<ConfigWarning>,
}

/// Documentation of one environment variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnvVarDoc {
    pub name: &'static str,
    /// Accepted values, as the user types them.
    pub values: &'static str,
    /// Behaviour when unset.
    pub default: &'static str,
    /// Typed field path inside [`PtConfig`] (empty: not part of the PT mod).
    pub field: &'static str,
    /// Legacy source file(s) that read it.
    pub source: &'static str,
    /// Other names that are read when `name` is unset.
    pub aliases: &'static [&'static str],
}

const fn doc(name: &'static str, values: &'static str, default: &'static str, field: &'static str, source: &'static str) -> EnvVarDoc {
    EnvVarDoc { name, values, default, field, source, aliases: &[] }
}

const FLAG: &str = "0 | 1";
pub const DEFAULT_REF_OUT: &str = "pt-ref-diffuse.bin";
pub const DEFAULT_DUMP_GBUF_PREFIX: &str = "pt-gbuf";
pub const DEFAULT_LOCAL_METER_FRAME: u64 = 3075;
pub const MAX_LOCAL_METER_FRAME: u64 = 200_000;

static INVENTORY: [EnvVarDoc; 96] = [
    doc("LARP_PT_AO_AUDIT", FLAG, "unset (off)", "diagnostics.ao_audit", "pipeline/draw.rs (host, outside snapshot)"),
    doc("LARP_PT_BOOTSTRAP_METER", FLAG, "unset (off)", "ray_reconstruction.bootstrap_meter", "rr/candidate/ledger/bootstrap.rs"),
    EnvVarDoc {
        name: "LARP_PT_CHAR_ONLY_LIGHTS",
        values: FLAG,
        default: "unset (on)",
        field: "direct_di.pt_char_only_lights",
        source: "rt/pt_direct_di.rs (host, outside snapshot)",
        aliases: &["PT_CHAR_ONLY_LIGHTS"],
    },
    doc("LARP_PT_DEDUP_PL", FLAG, "unset (on)", "sharc.dedup_pl", "rt/pt_sharc.rs"),
    doc("LARP_PT_DIFFUSE", FLAG, "unset (off)", "core.diffuse", "pt.rs, rt/pt_sharc.rs"),
    doc("LARP_PT_DIRECT_DI", FLAG, "unset (off)", "direct_di.pt_direct_di", "rt/pt_direct_di.rs (host, outside snapshot)"),
    doc("LARP_PT_DIRECT_DI_BOILING", FLAG, "unset (on)", "direct_di.boiling", "rt/pt_direct_di.rs (host, outside snapshot)"),
    doc("LARP_PT_DIRECT_DI_LOCAL", FLAG, "unset (on)", "direct_di.local", "rt/pt_direct_di.rs (host, outside snapshot)"),
    doc("LARP_PT_DIRECT_DI_SPATIAL", FLAG, "unset (on)", "direct_di.spatial", "rt/pt_direct_di.rs (host, outside snapshot)"),
    doc("LARP_PT_DIRECT_DI_SUN", FLAG, "unset (on)", "direct_di.sun", "rt/pt_direct_di.rs (host, outside snapshot)"),
    doc("LARP_PT_DIRECT_DI_TEMPORAL", FLAG, "unset (on)", "direct_di.temporal", "rt/pt_direct_di.rs (host, outside snapshot)"),
    doc("LARP_PT_DUMP_GBUF", "u64 capture frame", "unset (no dump)", "diagnostics.dump_gbuf", "rt/pt_sharc.rs"),
    doc("LARP_PT_DUMP_GBUF_PREFIX", "file name prefix", "pt-gbuf", "diagnostics.dump_gbuf_prefix", "rt/pt_sharc.rs"),
    doc("LARP_PT_DUMP_LIGHTS", "u32 capture frame", "unset (no dump)", "diagnostics.dump_lights", "pipeline/draw.rs (host, outside snapshot)"),
    doc("LARP_PT_DUMP_LIGHTS_OUT", "path", "unset", "diagnostics.dump_lights_out", "pipeline/draw.rs (host, outside snapshot)"),
    doc("LARP_PT_EARLY_PRIVATE", FLAG, "unset (off)", "material_queue.early_private", "conditional.rs, pt_material.rs"),
    EnvVarDoc {
        name: "LARP_PT_EMISSIVE_NEE",
        values: FLAG,
        default: "unset (requested when the profile allows it)",
        field: "emissive.emissive_nee",
        source: "pt_material.rs, rt/pt_sharc.rs",
        aliases: &["PT_EMISSIVE_NEE"],
    },
    doc("LARP_PT_EXACT_REPLAY", FLAG, "unset (off)", "material_queue.exact_replay", "conditional.rs"),
    doc("LARP_PT_FRESH", FLAG, "unset (off)", "material_queue.fresh", "pt_publication.rs, rt/pt_predict.rs"),
    doc("LARP_PT_HIDDEN", FLAG, "unset (off)", "live_window.hidden", "conditional.rs, pt_material.rs, rr/*, rt/pt_active.rs, rt/pt_predict.rs"),
    doc("LARP_PT_HISTORY3", FLAG, "unset (off)", "material_queue.history3", "conditional.rs (built as LARP_PT_{k})"),
    EnvVarDoc {
        name: "LARP_PT_HYBRID_EMISSIVE",
        values: FLAG,
        default: "unset (on for SHaRC v3 when TRUE_EMISSIVE=1)",
        field: "emissive.hybrid_emissive",
        source: "rt/pt_sharc.rs (v3 host, outside snapshot)",
        aliases: &["PT_HYBRID_EMISSIVE"],
    },
    EnvVarDoc {
        name: "LARP_PT_HYBRID_SHIFT",
        values: FLAG,
        default: "unset (off unless a HybridShift v2 profile is active)",
        field: "sharc.hybrid_shift",
        source: "pt_material.rs, rt/pt_hybrid_shift.rs (host, outside snapshot)",
        aliases: &["PT_HYBRID_SHIFT"],
    },
    EnvVarDoc {
        name: "LARP_PT_HYBRID_SHIFT_APPLY",
        values: FLAG,
        default: "unset (off)",
        field: "sharc.hybrid_shift_apply",
        source: "pt_config.rs, rt/pt_hybrid_shift.rs, draw.rs (host, outside snapshot)",
        aliases: &["PT_HYBRID_SHIFT_APPLY"],
    },
    doc("LARP_PT_LIVE_RAYS", "zero | on", "unset (off)", "live_window.live_rays", "pt_material.rs"),
    doc("LARP_PT_LOCAL", FLAG, "unset (off)", "core.local", "pt.rs"),
    doc("LARP_PT_LOCAL_METER", "identity | active", "unset (off)", "diagnostics.local_meter", "rt/pt_local_meter.rs"),
    doc("LARP_PT_LOCAL_METER_DIR", "path", "unset", "diagnostics.local_meter_dir", "rt/pt_local_meter.rs"),
    doc("LARP_PT_LOCAL_METER_FRAME", "u64 <= 200000", "3075", "diagnostics.local_meter_frame", "rt/pt_local_meter.rs"),
    doc("LARP_PT_LOCAL_METER_OUT", "path", "unset", "diagnostics.local_meter_out", "rt/pt_local_meter.rs"),
    doc("LARP_PT_LOCK_TIME", "HH | HH:MM | HH:MM:SS | off | none", "unset (dynamic clock)", "env_lock.lock_time", "apps/larp/src/pt_env_lock.rs (host, outside snapshot)"),
    doc("LARP_PT_LOCK_WEATHER", "0..=255 | extrasunny | clear | clouds | smog | foggy | overcast | drizzle | rain | thunder | hurricane | shower | off | none | dynamic", "unset (dynamic weather)", "env_lock.lock_weather", "apps/larp/src/pt_env_lock.rs (host, outside snapshot)"),
    doc("LARP_PT_LOG_ENV", "0 | 1 | true | false | on | off", "unset (off)", "env_lock.log_env", "apps/larp/src/pt_env_lock.rs (host, outside snapshot)"),
    doc("LARP_PT_MATERIAL", FLAG, "unset (off)", "material_queue.material", "pt_material.rs"),
    doc("LARP_PT_NEAR", FLAG, "unset (off)", "material_queue.near", "pt_material.rs, pt_publication.rs"),
    doc("LARP_PT_NO_PROBE_FALLBACK", FLAG, "unset (off)", "sharc.no_probe_fallback", "rt/pt_sharc.rs"),
    doc("LARP_PT_ORDERED_INPUTS", FLAG, "unset (off)", "material_queue.ordered_inputs", "rt/pt_predict.rs"),
    doc("LARP_PT_PACKET_TAIL", FLAG, "unset (off)", "ray_reconstruction.packet_tail", "rr/candidate.rs"),
    doc("LARP_PT_PACKET_TAIL_MATERIAL", FLAG, "unset (off)", "ray_reconstruction.packet_tail_material", "rr/candidate.rs"),
    doc("LARP_PT_PACKET_TAIL_NEXT", FLAG, "unset (off)", "ray_reconstruction.packet_tail_next", "rr/candidate.rs"),
    doc("LARP_PT_PICTURE", "non-empty selector", "unset", "live_window.picture", "rt/pt_local_meter.rs (conflict test only; consumer outside snapshot)"),
    doc("LARP_PT_PREDICT", FLAG, "unset (off)", "material_queue.predict", "pt_publication.rs, rt/pt_predict.rs"),
    doc("LARP_PT_PROJECTION_PROOF", FLAG, "unset (off)", "diagnostics.projection_proof", "pt_material/projection.rs"),
    doc("LARP_PT_PUBLICATION", FLAG, "unset (off)", "material_queue.publication", "conditional.rs, pt_material.rs"),
    doc("LARP_PT_PUBLICATION_DENSE", FLAG, "unset (off)", "material_queue.publication_dense", "pt_publication.rs"),
    doc("LARP_PT_RECOVER_MATERIALS", FLAG, "unset (off)", "material_queue.recover_materials", "pt_material.rs, rt/pt_active.rs"),
    doc("LARP_PT_REFLECTION_FULL", "1 | true | on | yes | full | 0 | false | off | no | auto", "unset (follows LARP_PT_DIFFUSE)", "reflections.reflection_full", "crates/larp-hle/src/pt_reflections.rs (host, outside snapshot)"),
    doc("LARP_PT_REFLECT_ROUGH_MAX", "0.5..=1.0 | 0 | off | false | no", "unset (stock cutoff)", "reflections.reflect_rough_max", "crates/larp-hle/src/pt_reflections.rs (host, outside snapshot)"),
    doc("LARP_PT_REF_ACCUM", "<start_frame>,<count> with count > 0", "unset (off)", "diagnostics.ref_accum", "rt/pt_ref.rs"),
    doc("LARP_PT_REF_MODE", "u32", "0", "diagnostics.ref_mode", "rt/pt_ref.rs"),
    doc("LARP_PT_REF_OUT", "path", "pt-ref-diffuse.bin", "diagnostics.ref_out", "rt/pt_ref.rs"),
    doc("LARP_PT_REPLAY", FLAG, "unset (off)", "material_queue.replay", "pt_material.rs"),
    doc("LARP_PT_RETRY", FLAG, "unset (off)", "material_queue.retry", "pt_material.rs"),
    doc("LARP_PT_REUSE_AUDIT", FLAG, "unset (off)", "diagnostics.reuse_audit", "pt_material.rs"),
    doc("LARP_PT_RR_AUTO", "stats | apply | apply-stats | raw-stats | raw-age | raw-tiles | raw-phase", "unset (off)", "ray_reconstruction.auto", "rr/auto.rs"),
    doc("LARP_PT_RR_AUTO_DIR", "path", "unset", "ray_reconstruction.auto_dir", "rr/auto.rs"),
    doc("LARP_PT_RR_CAMERA", FLAG, "unset (off)", "ray_reconstruction.camera", "rr.rs"),
    doc("LARP_PT_RR_CAMERA_SIGN", FLAG, "unset (off)", "ray_reconstruction.camera_sign", "rr.rs, rr/viewport.rs"),
    doc("LARP_PT_RR_DEPTH_AUDIT", FLAG, "unset (off)", "diagnostics.rr_depth_audit", "rr/candidate/early.rs, rr/convert/mirror.rs, rr/convert/mirror_scene.rs"),
    doc("LARP_PT_RR_EARLY_AUDIT", FLAG, "unset (off)", "diagnostics.rr_early_audit", "rr/candidate/early.rs"),
    doc("LARP_PT_RR_GUARD", FLAG, "unset (off)", "ray_reconstruction.guard", "conditional.rs, pt_publication.rs, rr.rs, rt/pt_predict.rs"),
    doc("LARP_PT_RR_GUIDE_AUDIT", FLAG, "unset (off)", "diagnostics.rr_guide_audit", "rr/guide_audit.rs"),
    doc("LARP_PT_RR_HIT", FLAG, "unset (off)", "ray_reconstruction.hit", "rr.rs"),
    doc("LARP_PT_RR_LENS", FLAG, "unset (off)", "ray_reconstruction.lens", "rr.rs"),
    doc("LARP_PT_RR_LOG", FLAG, "unset (off)", "ray_reconstruction.log", "rr.rs, rr/guide_audit.rs"),
    doc("LARP_PT_RR_MIRROR", FLAG, "unset (off)", "ray_reconstruction.mirror", "rr/convert/mirror.rs"),
    doc("LARP_PT_RR_MIRROR_STATS", FLAG, "unset (off)", "ray_reconstruction.mirror_stats", "rr/convert/mirror.rs"),
    doc("LARP_PT_RR_NATIVE_RAYS", "off | check | xy", "unset (off)", "ray_reconstruction.native_rays", "pt_material.rs, rr.rs, rr/rays.rs, rr/candidate/early.rs"),
    doc("LARP_PT_RR_OWNERSHIP3", FLAG, "unset (off)", "ray_reconstruction.ownership3", "rr/candidate/ledger/prefix/ownership.rs"),
    doc("LARP_PT_RR_PACKET", FLAG, "unset (off)", "ray_reconstruction.packet", "rr/candidate.rs, rr/guide_audit.rs, rt/pt_predict.rs"),
    doc("LARP_PT_RR_PAIR_AUDIT", FLAG, "unset (off)", "diagnostics.rr_pair_audit", "pt_material.rs"),
    doc("LARP_PT_RR_PASS_AUDIT", FLAG, "unset (off)", "diagnostics.rr_pass_audit", "pt_material.rs"),
    doc("LARP_PT_RR_PREFIX_AUDIT", FLAG, "unset (off)", "diagnostics.rr_prefix_audit", "rr/candidate/ledger/prefix.rs"),
    doc("LARP_PT_RR_PRIMARY_MIRROR", FLAG, "unset (off)", "ray_reconstruction.primary_mirror", "rr/convert/mirror.rs"),
    doc("LARP_PT_RR_RASTER", FLAG, "unset (off)", "ray_reconstruction.raster", "rr/convert/mirror.rs, rr/convert/mirror_scene.rs"),
    doc("LARP_PT_RR_SCENE_AUDIT", FLAG, "unset (off)", "diagnostics.rr_scene_audit", "rr/convert/mirror_scene.rs"),
    doc("LARP_PT_RR_VIEWPORT", FLAG, "unset (off)", "ray_reconstruction.viewport", "pt_material.rs, rr/viewport.rs, rr/convert/mirror_scene.rs"),
    doc("LARP_PT_RR_XY_AUDIT", FLAG, "unset (off)", "diagnostics.rr_xy_audit", "rr/rays.rs, rr/candidate/early.rs"),
    doc("LARP_PT_SECOND", "profile identifier (config::SECOND_PROFILES)", "unset", "material_queue.second", "pt_material.rs, rt/pt_near.rs"),
    doc("LARP_PT_SHARC", FLAG, "unset (off)", "sharc.sharc", "pt_material.rs, rt/pt_sharc.rs"),
    doc("LARP_PT_SPLAT_FLAGS", "u32, decimal or 0x hex", "0", "sharc.splat_flags", "rt/pt_sharc.rs"),
    doc("LARP_PT_SPLIT", "1", "unset (off)", "material_queue.split", "pt_material.rs, rt/pt_predict.rs"),
    doc("LARP_PT_STRATA", FLAG, "unset (off)", "material_queue.strata", "pt_material.rs"),
    doc("LARP_PT_SUN", FLAG, "unset (off)", "core.sun", "pt.rs"),
    doc("LARP_PT_SUN_TILES", "u32 mode 0..=4", "0", "core.sun_tiles", "rt.rs (host, outside snapshot)"),
    doc("LARP_PT_TEMPORAL_OFFER", FLAG, "unset (off)", "material_queue.temporal_offer", "pt_material.rs"),
    doc("LARP_PT_TEMPORAL_SHADE", FLAG, "unset (off)", "material_queue.temporal_shade", "pt_material.rs"),
    doc("LARP_PT_TLPS_OVERRIDE_DIR", "path", "unset", "direct_di.pt_tlps_override_dir", "rt/pt_direct_di.rs (host, outside snapshot)"),
    doc("LARP_PT_TRACE", FLAG, "unset (off)", "core.trace", "pt.rs"),
    doc("LARP_PT_TRACK_UNPAIRED", FLAG, "unset (off)", "diagnostics.track_unpaired", "unpaired.rs"),
    doc("LARP_PT_TRACK_WRITERS", FLAG, "unset (off)", "diagnostics.track_writers", "pt_publication.rs"),
    doc("LARP_PT_TRANSFER", FLAG, "unset (off)", "material_queue.transfer", "pt_material.rs"),
    doc("LARP_PT_TRUE_EMISSIVE", FLAG, "unset (off)", "emissive.true_emissive", "rt/pt_sharc.rs"),
    doc("LARP_PT_TWO_OFFER", FLAG, "unset (off)", "material_queue.two_offer", "pt_material.rs"),
    doc("LARP_PT_VISIBLE", FLAG, "unset (off)", "live_window.visible", "pipeline/host.rs, lifecycle.rs (host, outside snapshot)"),
    doc("LARP_PT_WIDE_QUEUE", FLAG, "unset (off)", "material_queue.wide_queue", "pt_material.rs"),
];

static NON_MOD: [EnvVarDoc; 1] = [doc(
    "LARP_RT_REFLECT_ROUGH_MAX",
    "base-fork ray-traced reflection roughness cut-off",
    "base-fork default",
    "",
    "base fork (NOT PT mod configuration; never read by PtConfig)",
)];

/// A flag that is on but does nothing unless every listed flag is also on.
const INERT_UNLESS: [(&str, &[&str]); 20] = [
    ("SUN", &["DIFFUSE"]),
    ("LOCAL", &["DIFFUSE"]),
    ("MATERIAL", &["DIFFUSE"]),
    ("REPLAY", &["MATERIAL"]),
    ("NEAR", &["REPLAY"]),
    ("WIDE_QUEUE", &["NEAR"]),
    ("PACKET_TAIL", &["HIDDEN", "RR_PACKET"]),
    ("PACKET_TAIL_MATERIAL", &["PACKET_TAIL"]),
    ("PACKET_TAIL_NEXT", &["PACKET_TAIL_MATERIAL"]),
    ("RR_OWNERSHIP3", &["HIDDEN", "RR_PREFIX_AUDIT"]),
    ("RR_PRIMARY_MIRROR", &["RR_MIRROR"]),
    ("RR_MIRROR_STATS", &["RR_MIRROR", "RR_LOG"]),
    ("RR_CAMERA_SIGN", &["RR_CAMERA"]),
    ("RR_GUARD", &["RR_LENS"]),
    ("RR_DEPTH_AUDIT", &["HIDDEN"]),
    ("TRACK_WRITERS", &["HIDDEN", "NEAR", "FRESH", "PREDICT", "RR_GUARD"]),
    ("PUBLICATION_DENSE", &["TRACK_WRITERS"]),
    ("ORDERED_INPUTS", &["HIDDEN", "RR_PACKET", "RR_GUARD", "FRESH"]),
    ("EARLY_PRIVATE", &["NEAR", "RETRY"]),
    ("RR_XY_AUDIT", &["RR_MIRROR"]),
];

struct Reader<F> {
    get: F,
    issues: Vec<ConfigIssue>,
    warnings: Vec<ConfigWarning>,
    flags: BTreeMap<&'static str, Flag>,
}

/// `"X"` -> `"LARP_PT_X"` without allocating: every suffix used below is a
/// suffix of an [`INVENTORY`] name.
fn full(suffix: &'static str) -> &'static str {
    INVENTORY
        .iter()
        .map(|d| d.name)
        .find(|n| n.strip_prefix("LARP_PT_") == Some(suffix))
        .unwrap_or_else(|| panic!("LARP_PT_{suffix} is missing from the inventory"))
}

impl<F: FnMut(&str) -> Option<String>> Reader<F> {
    fn raw(&mut self, suffix: &'static str) -> Option<(&'static str, String)> {
        let name = full(suffix);
        if let Some(value) = (self.get)(name) {
            return Some((name, value));
        }
        let entry = INVENTORY.iter().find(|d| d.name == name)?;
        entry.aliases.iter().find_map(|alias| (self.get)(alias).map(|value| (*alias, value)))
    }

    fn invalid(&mut self, var: &str, value: &str, expected: &'static str) {
        self.issues.push(ConfigIssue::InvalidValue { var: var.to_owned(), value: value.to_owned(), expected });
    }

    fn flag(&mut self, suffix: &'static str) -> Flag {
        let flag = match self.raw(suffix) {
            None => Flag::Unset,
            Some((_, v)) if v == "1" => Flag::On,
            Some((_, v)) if v == "0" => Flag::Off,
            Some((var, v)) => {
                self.invalid(var, &v, "0 or 1");
                Flag::Unset
            }
        };
        self.flags.insert(suffix, flag);
        flag
    }

    /// Trimmed, non-empty text. Empty and all-blank values count as unset,
    /// which is how the legacy readers of these variables behave.
    fn text(&mut self, suffix: &'static str) -> Option<(&'static str, String)> {
        let (var, value) = self.raw(suffix)?;
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| (var, trimmed.to_owned()))
    }

    fn path(&mut self, suffix: &'static str) -> Option<PathBuf> {
        self.text(suffix).map(|(_, v)| PathBuf::from(v))
    }

    fn parsed<T>(&mut self, suffix: &'static str, expected: &'static str, parse: impl Fn(&str) -> Option<T>) -> Option<T> {
        let (var, value) = self.text(suffix)?;
        let parsed = parse(&value);
        if parsed.is_none() {
            self.invalid(var, &value, expected);
        }
        parsed
    }

    fn on(&self, suffix: &str) -> bool {
        self.flags.get(suffix).is_some_and(|f| f.is_on())
    }
    fn present(&self, suffix: &str) -> bool {
        self.flags.get(suffix).is_some_and(|f| f.is_present())
    }
    fn requires(&mut self, when: bool, var: &'static str, requires: &'static str, reason: &'static str) {
        if when {
            self.issues.push(ConfigIssue::Requires { var: full(var), requires, reason });
        }
    }
    fn conflict(&mut self, when: bool, a: &'static str, b: &'static str, reason: &'static str) {
        if when {
            self.issues.push(ConfigIssue::Conflict { a: full(a), b: full(b), reason });
        }
    }
    fn warn(&mut self, when: bool, var: &'static str, message: impl Into<String>) {
        if when {
            self.warnings.push(ConfigWarning { var: full(var), message: message.into() });
        }
    }
}

fn parse_u32_any_radix(text: &str) -> Option<u32> {
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

fn parse_frame_range(text: &str) -> Option<FrameRange> {
    let (start, count) = text.split_once(',')?;
    let range = FrameRange { start: start.trim().parse().ok()?, count: count.trim().parse().ok()? };
    (range.count > 0).then_some(range)
}

fn parse_reflection_full(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "full" => Some(true),
        "0" | "false" | "off" | "no" | "auto" => Some(false),
        _ => None,
    }
}

fn parse_reflect_rough_max(text: &str) -> Option<Option<ReflectRoughMax>> {
    let s = text.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "0" | "off" | "false" | "no") {
        return Some(None);
    }
    let v: f32 = s.parse().ok()?;
    ReflectRoughMax::from_f32(v).map(Some)
}

fn parse_lock_time(text: &str) -> Option<Option<LockedTime>> {
    let s = text.trim();
    if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
        return Some(None);
    }
    let parts: Vec<&str> = s.split(':').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let hour: u8 = parts[0].parse().ok()?;
    let minute: u8 = if parts.len() >= 2 { parts[1].parse().ok()? } else { 0 };
    let second: u8 = if parts.len() == 3 { parts[2].parse().ok()? } else { 0 };
    (hour < 24 && minute < 60 && second < 60).then_some(Some(LockedTime { hour, minute, second }))
}

fn parse_lock_weather(text: &str) -> Option<Option<u8>> {
    let s = text.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "off" | "none" | "dynamic") {
        return Some(None);
    }
    if let Ok(n) = s.parse::<u8>() {
        return Some(Some(n));
    }
    let idx = match s.as_str() {
        "extrasunny" | "sunny" => 0,
        "clear" => 1,
        "clouds" | "cloudy" => 2,
        "smog" => 3,
        "foggy" | "fog" => 4,
        "overcast" => 5,
        "drizzle" => 7,
        "rain" => 8,
        "thunder" | "thunderstorm" => 10,
        "hurricane" | "tropicalstorm" => 11,
        "shower" | "showers" => 12,
        _ => return None,
    };
    Some(Some(idx))
}

fn parse_log_env_flag(text: &str) -> Option<Flag> {
    match text.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => Some(Flag::On),
        "0" | "false" | "off" => Some(Flag::Off),
        _ => None,
    }
}

impl PtConfig {
    /// Fail-closed all-unset configuration (every PT feature inactive).
    pub fn inactive() -> Self {
        Self::from_env_map(|_| None).expect("empty environment is always valid")
    }

    /// Documentation of all 88 migrated `LARP_PT_*` variables, sorted by name.
    pub fn env_inventory() -> &'static [EnvVarDoc] {
        &INVENTORY
    }

    /// Variables that look related but are base-fork configuration, not part
    /// of the PT mod. `PtConfig` never reads them.
    pub fn non_mod_env() -> &'static [EnvVarDoc] {
        &NON_MOD
    }

    /// Well-formed settings that are inert or overridden; see the module docs.
    pub fn warnings(&self) -> &[ConfigWarning] {
        &self.warnings
    }

    /// Reads the process environment, rejecting unknown `LARP_PT_*` names.
    pub fn from_env() -> Result<Self, ConfigError> {
        let mut issues = Vec::new();
        let mut pairs = Vec::new();
        for (key, value) in std::env::vars_os() {
            let Some(key) = key.to_str().map(str::to_owned) else { continue };
            if !is_pt_name(&key) {
                continue;
            }
            match value.into_string() {
                Ok(value) => pairs.push((key, value)),
                Err(_) => issues.push(ConfigIssue::NotUnicode { var: key }),
            }
        }
        Self::from_pairs_with(pairs, issues)
    }

    /// Like [`Self::from_env`] for an explicit list of variables. Names that
    /// do not start with `LARP_PT_` (and are not a documented alias) are
    /// ignored; unknown `LARP_PT_*` names are errors.
    pub fn from_env_pairs<I, K, V>(pairs: I) -> Result<Self, ConfigError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        Self::from_pairs_with(pairs.into_iter().map(|(k, v)| (k.into(), v.into())).collect(), Vec::new())
    }

    fn from_pairs_with(pairs: Vec<(String, String)>, mut issues: Vec<ConfigIssue>) -> Result<Self, ConfigError> {
        let mut map = BTreeMap::new();
        for (key, value) in pairs {
            if !is_pt_name(&key) {
                continue;
            }
            if !is_known_name(&key) {
                issues.push(ConfigIssue::UnknownVariable { var: key });
                continue;
            }
            map.insert(key, value);
        }
        Self::parse(|name| map.get(name).cloned(), issues)
    }

    /// Builds the configuration from any lookup function. Only documented
    /// names are requested, so this entry point cannot see unknown variables;
    /// use [`Self::from_env`] or [`Self::from_env_pairs`] for that check.
    pub fn from_env_map<F: FnMut(&str) -> Option<String>>(get: F) -> Result<Self, ConfigError> {
        Self::parse(get, Vec::new())
    }

    fn parse<F: FnMut(&str) -> Option<String>>(get: F, issues: Vec<ConfigIssue>) -> Result<Self, ConfigError> {
        let mut r = Reader { get, issues, warnings: Vec::new(), flags: BTreeMap::new() };

        let core = Core {
            diffuse: r.flag("DIFFUSE"),
            trace: r.flag("TRACE"),
            sun: r.flag("SUN"),
            local: r.flag("LOCAL"),
            sun_tiles: r.parsed("SUN_TILES", "an integer mode 0..=4", |t| t.parse().ok().filter(|m| *m <= 4)).unwrap_or(0),
        };
        let live_window = LiveWindow {
            visible: r.flag("VISIBLE"),
            hidden: r.flag("HIDDEN"),
            live_rays: r.parsed("LIVE_RAYS", "zero or on", |t| match t {
                "zero" => Some(LiveRays::Zero),
                "on" => Some(LiveRays::On),
                _ => None,
            }),
            picture: r.text("PICTURE").map(|(_, v)| v),
        };
        let material_queue = MaterialQueue {
            material: r.flag("MATERIAL"),
            replay: r.flag("REPLAY"),
            near: r.flag("NEAR"),
            wide_queue: r.flag("WIDE_QUEUE"),
            retry: r.flag("RETRY"),
            predict: r.flag("PREDICT"),
            fresh: r.flag("FRESH"),
            split: r.flag("SPLIT"),
            second: r.parsed("SECOND", "a known profile identifier (config::SECOND_PROFILES)", SecondProfile::parse),
            two_offer: r.flag("TWO_OFFER"),
            transfer: r.flag("TRANSFER"),
            temporal_offer: r.flag("TEMPORAL_OFFER"),
            temporal_shade: r.flag("TEMPORAL_SHADE"),
            strata: r.flag("STRATA"),
            publication: r.flag("PUBLICATION"),
            publication_dense: r.flag("PUBLICATION_DENSE"),
            early_private: r.flag("EARLY_PRIVATE"),
            exact_replay: r.flag("EXACT_REPLAY"),
            recover_materials: r.flag("RECOVER_MATERIALS"),
            history3: r.flag("HISTORY3"),
            ordered_inputs: r.flag("ORDERED_INPUTS"),
        };
        let sharc = Sharc {
            sharc: r.flag("SHARC"),
            no_probe_fallback: r.flag("NO_PROBE_FALLBACK"),
            dedup_pl: r.flag("DEDUP_PL"),
            splat_flags: r.parsed("SPLAT_FLAGS", "a u32 in decimal or 0x hex", parse_u32_any_radix).unwrap_or(0),
            hybrid_shift: r.flag("HYBRID_SHIFT"),
            hybrid_shift_apply: r.flag("HYBRID_SHIFT_APPLY"),
        };
        let emissive = Emissive {
            true_emissive: r.flag("TRUE_EMISSIVE"),
            emissive_nee: r.flag("EMISSIVE_NEE"),
            hybrid_emissive: r.flag("HYBRID_EMISSIVE"),
        };
        let ray_reconstruction = RayReconstruction {
            auto: r
                .parsed("RR_AUTO", "stats, apply, apply-stats, raw-stats, raw-age, raw-tiles or raw-phase", |t| {
                    RrAuto::NAMES.iter().find(|(name, _)| *name == t).map(|(_, mode)| *mode)
                })
                .unwrap_or_default(),
            auto_dir: r.path("RR_AUTO_DIR"),
            camera: r.flag("RR_CAMERA"),
            camera_sign: r.flag("RR_CAMERA_SIGN"),
            guard: r.flag("RR_GUARD"),
            hit: r.flag("RR_HIT"),
            lens: r.flag("RR_LENS"),
            log: r.flag("RR_LOG"),
            mirror: r.flag("RR_MIRROR"),
            mirror_stats: r.flag("RR_MIRROR_STATS"),
            native_rays: r
                .parsed("RR_NATIVE_RAYS", "off, check or xy", |t| match t {
                    "off" => Some(NativeRays::Off),
                    "check" => Some(NativeRays::Check),
                    "xy" => Some(NativeRays::Xy),
                    _ => None,
                })
                .unwrap_or_default(),
            ownership3: r.flag("RR_OWNERSHIP3"),
            packet: r.flag("RR_PACKET"),
            primary_mirror: r.flag("RR_PRIMARY_MIRROR"),
            raster: r.flag("RR_RASTER"),
            viewport: r.flag("RR_VIEWPORT"),
            packet_tail: r.flag("PACKET_TAIL"),
            packet_tail_material: r.flag("PACKET_TAIL_MATERIAL"),
            packet_tail_next: r.flag("PACKET_TAIL_NEXT"),
            bootstrap_meter: r.flag("BOOTSTRAP_METER"),
        };
        let diagnostics = Diagnostics {
            ao_audit: r.flag("AO_AUDIT"),
            dump_lights: r.parsed("DUMP_LIGHTS", "a u32 capture frame", |t| t.parse().ok()),
            dump_lights_out: r.path("DUMP_LIGHTS_OUT"),
            dump_gbuf: r.parsed("DUMP_GBUF", "a u64 capture frame", |t| t.parse().ok()),
            dump_gbuf_prefix: r.text("DUMP_GBUF_PREFIX").map_or_else(|| DEFAULT_DUMP_GBUF_PREFIX.to_owned(), |(_, v)| v),
            rr_depth_audit: r.flag("RR_DEPTH_AUDIT"),
            rr_early_audit: r.flag("RR_EARLY_AUDIT"),
            rr_guide_audit: r.flag("RR_GUIDE_AUDIT"),
            rr_pair_audit: r.flag("RR_PAIR_AUDIT"),
            rr_pass_audit: r.flag("RR_PASS_AUDIT"),
            rr_prefix_audit: r.flag("RR_PREFIX_AUDIT"),
            rr_scene_audit: r.flag("RR_SCENE_AUDIT"),
            rr_xy_audit: r.flag("RR_XY_AUDIT"),
            reuse_audit: r.flag("REUSE_AUDIT"),
            projection_proof: r.flag("PROJECTION_PROOF"),
            track_writers: r.flag("TRACK_WRITERS"),
            track_unpaired: r.flag("TRACK_UNPAIRED"),
            ref_accum: r.parsed("REF_ACCUM", "<start_frame>,<count> with count > 0", parse_frame_range),
            ref_out: r.path("REF_OUT").unwrap_or_else(|| PathBuf::from(DEFAULT_REF_OUT)),
            ref_mode: r.parsed("REF_MODE", "a u32", |t| t.parse().ok()).unwrap_or(0),
            local_meter: r.parsed("LOCAL_METER", "identity or active", |t| match t {
                "identity" => Some(LocalMeterMode::Identity),
                "active" => Some(LocalMeterMode::Active),
                _ => None,
            }),
            local_meter_dir: r.path("LOCAL_METER_DIR"),
            local_meter_frame: r
                .parsed("LOCAL_METER_FRAME", "a frame number 0..=200000", |t| t.parse().ok().filter(|f| *f <= MAX_LOCAL_METER_FRAME))
                .unwrap_or(DEFAULT_LOCAL_METER_FRAME),
            local_meter_out: r.path("LOCAL_METER_OUT"),
        };
        let reflections = Reflections {
            reflection_full: r.parsed(
                "REFLECTION_FULL",
                "1/true/on/yes/full or 0/false/off/no/auto",
                parse_reflection_full,
            ),
            reflect_rough_max: r
                .parsed(
                    "REFLECT_ROUGH_MAX",
                    "a float in 0.5..=1.0 or 0/off/false/no",
                    parse_reflect_rough_max,
                )
                .flatten(),
        };
        let env_lock = EnvLock {
            lock_time: r
                .parsed("LOCK_TIME", "HH, HH:MM, HH:MM:SS, off, or none", parse_lock_time)
                .flatten(),
            lock_weather: r
                .parsed(
                    "LOCK_WEATHER",
                    "0..=255, weather alias, off, none, or dynamic",
                    parse_lock_weather,
                )
                .flatten(),
            log_env: {
                let flag = match r.raw("LOG_ENV") {
                    None => Flag::Unset,
                    Some((var, v)) => match parse_log_env_flag(&v) {
                        Some(f) => f,
                        None => {
                            r.invalid(var, &v, "0, 1, true, false, on, or off");
                            Flag::Unset
                        }
                    },
                };
                r.flags.insert("LOG_ENV", flag);
                flag
            },
        };
        let direct_di = DirectDi {
            pt_direct_di: r.flag("DIRECT_DI"),
            pt_char_only_lights: r.flag("CHAR_ONLY_LIGHTS"),
            pt_tlps_override_dir: r.path("TLPS_OVERRIDE_DIR"),
            sun: r.flag("DIRECT_DI_SUN"),
            local: r.flag("DIRECT_DI_LOCAL"),
            temporal: r.flag("DIRECT_DI_TEMPORAL"),
            spatial: r.flag("DIRECT_DI_SPATIAL"),
            boiling: r.flag("DIRECT_DI_BOILING"),
        };
        // Presence of the raw output/aux variables, for the orphan warnings.
        let set = |r: &mut Reader<F>, suffix: &'static str| r.text(suffix).is_some();
        let (ref_out_set, ref_mode_set) = (set(&mut r, "REF_OUT"), set(&mut r, "REF_MODE"));
        let meter_frame_set = set(&mut r, "LOCAL_METER_FRAME");
        let gbuf_prefix_set = set(&mut r, "DUMP_GBUF_PREFIX");

        let config = Self {
            core,
            material_queue,
            sharc,
            emissive,
            ray_reconstruction,
            diagnostics,
            live_window,
            reflections,
            env_lock,
            direct_di,
            warnings: Vec::new(),
        };
        config.validate(&mut r, ref_out_set, ref_mode_set, meter_frame_set, gbuf_prefix_set);

        if r.issues.is_empty() {
            Ok(Self { warnings: r.warnings, ..config })
        } else {
            Err(ConfigError { issues: r.issues })
        }
    }

    fn validate<F: FnMut(&str) -> Option<String>>(
        &self,
        r: &mut Reader<F>,
        ref_out_set: bool,
        ref_mode_set: bool,
        meter_frame_set: bool,
        gbuf_prefix_set: bool,
    ) {
        let mq = &self.material_queue;
        let second = mq.second;
        let sharc_on = self.sharc.sharc.is_on();
        let split_on = mq.split.is_on();

        // --- SHaRC / emissive (job contract) ---
        r.requires(sharc_on && !self.core.diffuse.is_on(), "SHARC", "LARP_PT_DIFFUSE=1", "SHaRC only runs inside the custom diffuse path tracer");
        r.requires(sharc_on && !split_on, "SHARC", "LARP_PT_SPLIT=1", "the SHaRC ranges follow the split queues in u247");
        r.requires(
            sharc_on && !second.is_some_and(SecondProfile::is_sharc),
            "SHARC",
            "LARP_PT_SECOND=splitreplaywsharc[meter] or splitreplaywemissive[nee][meter]",
            "only those packs contain SHaRC gather programs",
        );
        r.requires(self.emissive.true_emissive.is_on() && !sharc_on, "TRUE_EMISSIVE", "LARP_PT_SHARC=1", "it is a SHaRC screen-splat flag");
        r.requires(self.emissive.hybrid_emissive.is_on() && !sharc_on, "HYBRID_EMISSIVE", "LARP_PT_SHARC=1", "it is a SHaRC v3 screen-splat flag");
        r.requires(self.emissive.emissive_nee.is_on() && !sharc_on, "EMISSIVE_NEE", "LARP_PT_SHARC=1", "Stage 2 NEE samples the SHaRC v2 emissive table");
        r.requires(self.sharc.dedup_pl.is_on() && !sharc_on, "DEDUP_PL", "LARP_PT_SHARC=1", "it is a SHaRC update/resolve flag");
        r.requires(
            self.emissive.emissive_nee.is_on() && sharc_on && !second.is_some_and(SecondProfile::is_emissive_nee),
            "EMISSIVE_NEE",
            "LARP_PT_SECOND=splitreplaywemissivenee[meter]",
            "only the NEE packs read hmArgs.y bit 13",
        );
        r.requires(
            self.sharc.hybrid_shift.is_on() && !sharc_on,
            "HYBRID_SHIFT",
            "LARP_PT_SHARC=1",
            "HybridShift v2 sits after SHaRC v2/v3 in u247",
        );
        r.requires(
            self.sharc.hybrid_shift.is_on() && sharc_on && !second.is_some_and(SecondProfile::is_hybrid_shift_v2),
            "HYBRID_SHIFT",
            "LARP_PT_SECOND=splitreplaywemissivev3hs2",
            "only HybridShift v2 packs read hmArgs.y bit 11",
        );
        r.requires(
            self.sharc.hybrid_shift_apply.is_on() && !sharc_on,
            "HYBRID_SHIFT_APPLY",
            "LARP_PT_SHARC=1",
            "HybridShift v2 display-apply requires SHaRC and HybridShift v2",
        );
        r.requires(
            self.sharc.hybrid_shift_apply.is_on() && sharc_on && !second.is_some_and(SecondProfile::is_hybrid_shift_v2),
            "HYBRID_SHIFT_APPLY",
            "LARP_PT_SECOND=splitreplaywemissivev3hs2",
            "HybridShift v2 display-apply requires a HybridShift v2 pack",
        );
        r.conflict(
            self.sharc.hybrid_shift_apply.is_on() && self.sharc.hybrid_shift == Flag::Off,
            "HYBRID_SHIFT_APPLY",
            "HYBRID_SHIFT",
            "cannot apply HybridShift v2 display delta when LARP_PT_HYBRID_SHIFT=0",
        );
        r.warn(self.sharc.dedup_pl == Flag::Off && !sharc_on, "DEDUP_PL", "ignored: SHaRC is off");
        r.warn(self.sharc.hybrid_shift == Flag::Off && !sharc_on, "HYBRID_SHIFT", "ignored: SHaRC is off");
        r.warn(self.emissive.emissive_nee == Flag::Off && !sharc_on, "EMISSIVE_NEE", "ignored: SHaRC is off");
        r.warn(self.emissive.hybrid_emissive == Flag::Off && !sharc_on, "HYBRID_EMISSIVE", "ignored: SHaRC is off");

        // --- NO_PROBE_FALLBACK ---
        let npf = self.sharc.no_probe_fallback.is_on();
        r.requires(npf && !self.core.diffuse.is_on(), "NO_PROBE_FALLBACK", "LARP_PT_DIFFUSE=1", "it changes the custom gather only");
        r.conflict(npf && self.emissive.emissive_nee.is_on(), "NO_PROBE_FALLBACK", "EMISSIVE_NEE", "no-probe-fallback clears hmArgs.y bit 13, so an explicit NEE request cannot be honoured");
        r.warn(npf && sharc_on, "NO_PROBE_FALLBACK", "sets hmArgs.y bit 12 and forces the SHaRC (bit 14) and emissive NEE (bit 13) arm bits off for every gather");
        r.warn(npf && self.emissive.true_emissive.is_on(), "NO_PROBE_FALLBACK", "LARP_PT_TRUE_EMISSIVE=1 has no visible effect while SHaRC queries are forced off");

        // --- split queues (pt_near.rs allocation(), pt_material.rs split_gate) ---
        r.requires(mq.split == Flag::Off, "SPLIT", "unset or 1", "the legacy gate rejects every pack when LARP_PT_SPLIT is set to anything but 1");
        for (dep, text) in [
            ("REPLAY", "LARP_PT_REPLAY=1"),
            ("NEAR", "LARP_PT_NEAR=1"),
            ("HIDDEN", "LARP_PT_HIDDEN=1"),
            ("EXACT_REPLAY", "LARP_PT_EXACT_REPLAY=1"),
            ("RETRY", "LARP_PT_RETRY=1"),
            ("RR_GUARD", "LARP_PT_RR_GUARD=1"),
            ("TWO_OFFER", "LARP_PT_TWO_OFFER=1"),
        ] {
            r.requires(split_on && !r.on(dep), "SPLIT", text, "the split allocation is refused without it");
        }
        r.requires(split_on && !second.is_some_and(SecondProfile::is_split), "SPLIT", "a split LARP_PT_SECOND profile", "only split packs carry the fresh-split4-v1 marker");
        r.requires(second.is_some_and(SecondProfile::is_split) && !split_on, "SECOND", "LARP_PT_SPLIT=1", "split profiles are refused without the split queue");
        for other in ["EARLY_PRIVATE", "PUBLICATION", "RECOVER_MATERIALS"] {
            r.conflict(split_on && r.present(other), "SPLIT", other, "its presence disables the exact split gate");
        }

        // --- two-offer cohorts (verify_two_offer) ---
        let two = mq.two_offer.is_on();
        for cohort in ["TRANSFER", "TEMPORAL_OFFER", "TEMPORAL_SHADE", "STRATA", "PUBLICATION"] {
            r.requires(r.on(cohort) && !two, cohort, "LARP_PT_TWO_OFFER=1", "the cohort is a two-offer pack");
        }
        r.conflict(mq.temporal_offer.is_on() && mq.transfer.is_on(), "TEMPORAL_OFFER", "TRANSFER", "mutually exclusive two-offer cohorts");
        r.conflict(mq.temporal_shade.is_on() && mq.temporal_offer.is_on(), "TEMPORAL_SHADE", "TEMPORAL_OFFER", "mutually exclusive two-offer cohorts");
        r.conflict(mq.temporal_shade.is_on() && mq.transfer.is_on(), "TEMPORAL_SHADE", "TRANSFER", "mutually exclusive two-offer cohorts");
        for other in ["TRANSFER", "TEMPORAL_OFFER", "TEMPORAL_SHADE"] {
            r.conflict(mq.strata.is_on() && r.on(other), "STRATA", other, "mutually exclusive two-offer cohorts");
            r.conflict(mq.publication.is_on() && r.on(other), "PUBLICATION", other, "mutually exclusive two-offer cohorts");
        }
        r.conflict(mq.strata.is_on() && second.is_some(), "STRATA", "SECOND", "strata packs are not second-profile packs");
        r.conflict(mq.publication.is_on() && second.is_some(), "PUBLICATION", "SECOND", "publication packs are not second-profile packs");
        r.conflict(mq.publication.is_on() && mq.strata.is_on(), "PUBLICATION", "STRATA", "mutually exclusive two-offer cohorts");
        r.conflict(mq.publication.is_on() && mq.temporal_shade == Flag::Off, "PUBLICATION", "TEMPORAL_SHADE", "publication requires LARP_PT_TEMPORAL_SHADE to be unset, not 0");
        r.conflict(mq.early_private.is_on() && mq.exact_replay.is_present(), "EARLY_PRIVATE", "EXACT_REPLAY", "the diagnostic and quiet replay gates do not accept one another");
        r.conflict(self.live_window.live_rays.is_some() && self.diagnostics.reuse_audit.is_on(), "LIVE_RAYS", "REUSE_AUDIT", "the reuse meter is refused while live rays are selected");
        r.conflict(self.live_window.live_rays.is_some() && two, "LIVE_RAYS", "TWO_OFFER", "two-offer packs are refused while live rays are selected");

        // --- direct DI ---
        let di = &self.direct_di;
        if !di.enabled() {
            r.warn(di.sun == Flag::Off, "DIRECT_DI_SUN", "ignored: LARP_PT_DIRECT_DI is unset");
            r.warn(di.local == Flag::Off, "DIRECT_DI_LOCAL", "ignored: LARP_PT_DIRECT_DI is unset");
            r.warn(di.temporal == Flag::Off, "DIRECT_DI_TEMPORAL", "ignored: LARP_PT_DIRECT_DI is unset");
            r.warn(di.spatial == Flag::Off, "DIRECT_DI_SPATIAL", "ignored: LARP_PT_DIRECT_DI is unset");
            r.warn(di.boiling == Flag::Off, "DIRECT_DI_BOILING", "ignored: LARP_PT_DIRECT_DI is unset");
        }

        // --- reference accumulator / local meter ---
        let d = &self.diagnostics;
        r.warn(d.ref_accum.is_none() && ref_out_set, "REF_OUT", "ignored: LARP_PT_REF_ACCUM is unset");
        r.warn(d.ref_accum.is_none() && ref_mode_set, "REF_MODE", "ignored: LARP_PT_REF_ACCUM is unset");
        match d.local_meter {
            Some(mode) => {
                r.requires(d.local_meter_dir.is_none(), "LOCAL_METER", "LARP_PT_LOCAL_METER_DIR", "the staged overlays are loaded from that directory");
                r.conflict(self.live_window.picture.is_some(), "LOCAL_METER", "PICTURE", "the local-light meter and picture mode are mutually exclusive");
                if let Some(range) = d.ref_accum {
                    r.conflict(
                        mode == LocalMeterMode::Active,
                        "LOCAL_METER",
                        "REF_ACCUM",
                        "the active counterfactual changes primary local lighting, so a reference accumulated at the same time is not a reference",
                    );
                    r.warn(
                        mode == LocalMeterMode::Identity && range.contains(d.local_meter_frame),
                        "LOCAL_METER_FRAME",
                        format!("meter frame {} falls inside the reference window {},{}", d.local_meter_frame, range.start, range.count),
                    );
                }
            }
            None => {
                r.warn(d.local_meter_dir.is_some(), "LOCAL_METER_DIR", "ignored: LARP_PT_LOCAL_METER is unset");
                r.warn(meter_frame_set, "LOCAL_METER_FRAME", "ignored: LARP_PT_LOCAL_METER is unset");
                r.warn(d.local_meter_out.is_some(), "LOCAL_METER_OUT", "ignored: LARP_PT_LOCAL_METER is unset");
            }
        }
        r.warn(d.dump_gbuf.is_none() && gbuf_prefix_set, "DUMP_GBUF_PREFIX", "ignored: LARP_PT_DUMP_GBUF is unset");
        r.warn(d.dump_lights.is_none() && d.dump_lights_out.is_some(), "DUMP_LIGHTS_OUT", "ignored: LARP_PT_DUMP_LIGHTS is unset");

        // --- ray reconstruction ---
        let rr = &self.ray_reconstruction;
        r.warn(rr.auto == RrAuto::Off && rr.auto_dir.is_some(), "RR_AUTO_DIR", "ignored: LARP_PT_RR_AUTO is unset");
        r.warn(rr.auto != RrAuto::Off && !rr.hit.is_on(), "RR_AUTO", "inert: requires LARP_PT_RR_HIT=1");
        r.warn(rr.auto != RrAuto::Off && rr.mirror.is_on(), "RR_AUTO", "inert: disabled while LARP_PT_RR_MIRROR=1");
        r.warn(rr.guard.is_on() && rr.native_rays != NativeRays::Xy, "RR_GUARD", "inert: requires LARP_PT_RR_NATIVE_RAYS=xy");
        for (var, deps) in INERT_UNLESS {
            if !r.on(var) {
                continue;
            }
            for dep in deps {
                r.warn(!r.on(dep), var, format!("inert: requires LARP_PT_{dep}=1"));
            }
        }
    }

    /// `hmArgs.y` arm bits for a gather dispatch, mirroring
    /// `pt_sharc::apply_gather_arm_bits`: no-probe-fallback sets bit 12 and
    /// clears bits 13/14; otherwise a live-armed SHaRC sets bit 14 and, when
    /// NEE is armed too, bit 13.
    pub fn gather_arm_bits(&self, mut bits: u32, sharc_armed: bool, nee_armed: bool) -> u32 {
        let (sharc, nee, npf) = (1 << SHARC_ARM_BIT, 1 << SHARC_EMISSIVE_NEE_BIT, 1 << NO_PROBE_FALLBACK_BIT);
        if self.sharc.no_probe_fallback.is_on() {
            bits &= !(sharc | nee);
            bits |= npf;
        } else if sharc_armed {
            bits |= sharc;
            if nee_armed && self.emissive.nee_requested() {
                bits |= nee;
            }
        }
        bits
    }
}

fn is_pt_name(name: &str) -> bool {
    name.starts_with("LARP_PT_") || INVENTORY.iter().any(|d| d.aliases.contains(&name))
}

fn is_known_name(name: &str) -> bool {
    INVENTORY.iter().any(|d| d.name == name || d.aliases.contains(&name))
}
