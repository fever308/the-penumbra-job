//! Structured error types. Every failure is a value; nothing is logged and
//! nothing falls back to a permissive default.
use thiserror::Error;

/// One problem found while reading the PT environment.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ConfigIssue {
    #[error("{var}={value:?} is not valid; expected {expected}")]
    InvalidValue { var: String, value: String, expected: &'static str },
    #[error("{var} is not a known LARP_PT_* variable")]
    UnknownVariable { var: String },
    #[error("{var} is not valid Unicode")]
    NotUnicode { var: String },
    #[error("{var} requires {requires}: {reason}")]
    Requires { var: &'static str, requires: &'static str, reason: &'static str },
    #[error("{a} conflicts with {b}: {reason}")]
    Conflict { a: &'static str, b: &'static str, reason: &'static str },
}

/// All problems found in one pass. Parsing never stops at the first issue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigError {
    pub issues: Vec<ConfigIssue>,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid PT configuration ({} issue(s))", self.issues.len())?;
        for issue in &self.issues {
            write!(f, "; {issue}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ConfigError {}

/// Strict JSON failures. `at` is a byte offset into the input.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum JsonError {
    #[error("JSON input is {len} bytes; limit is {limit}")]
    TooLarge { len: usize, limit: usize },
    #[error("JSON input is not valid UTF-8")]
    NotUtf8,
    #[error("unexpected end of JSON input")]
    UnexpectedEnd,
    #[error("unexpected byte 0x{byte:02x} at offset {at}")]
    UnexpectedByte { byte: u8, at: usize },
    #[error("invalid number at offset {at}: only unsigned 64-bit integers without leading zeros are allowed")]
    InvalidNumber { at: usize },
    #[error("invalid string escape at offset {at}")]
    InvalidEscape { at: usize },
    #[error("raw control character in string at offset {at}")]
    ControlCharacter { at: usize },
    #[error("duplicate object key {key:?}")]
    DuplicateKey { key: String },
    #[error("JSON nesting exceeds {limit} levels")]
    TooDeep { limit: usize },
    #[error("trailing data after JSON value at offset {at}")]
    TrailingData { at: usize },
}

/// `u247` layout failures, raised before any allocation is attempted.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LayoutError {
    #[error("region has an empty or non-printable name")]
    InvalidName,
    #[error("duplicate region name {name:?}")]
    DuplicateName { name: String },
    #[error("region {name:?} has size 0")]
    EmptyRegion { name: String },
    #[error("region {name:?} alignment {align} is not a power of two")]
    AlignNotPowerOfTwo { name: String, align: u64 },
    #[error("region {name:?} alignment {align} is below the 256-byte D3D12 minimum (only sub-header regions may be byte-aligned)")]
    AlignTooSmall { name: String, align: u64 },
    #[error("region {name:?} offset 0x{offset:x} is not a multiple of its alignment {align}")]
    Misaligned { name: String, offset: u64, align: u64 },
    #[error("region {name:?} offset 0x{offset:x} + size 0x{size:x} overflows")]
    OffsetOverflow { name: String, offset: u64, size: u64 },
    #[error("region {name:?} ends at 0x{end:x}, beyond total_bytes 0x{total:x}")]
    OutOfBounds { name: String, end: u64, total: u64 },
    #[error("regions {a:?} [0x{a_start:x}..0x{a_end:x}) and {b:?} [0x{b_start:x}..0x{b_end:x}) overlap")]
    Overlap { a: String, a_start: u64, a_end: u64, b: String, b_start: u64, b_end: u64 },
    #[error("total_bytes 0x{total:x} is not below the 4 GiB limit (u32::MAX)")]
    TotalTooLarge { total: u64 },
    #[error("total_bytes 0x{total:x} is not a multiple of 4 (raw buffer views address 32-bit words)")]
    TotalNotWordMultiple { total: u64 },
    #[error("total_bytes is 0 but {regions} region(s) are declared")]
    ZeroTotalWithRegions { regions: usize },
}

/// `hmArgs.y` feature-bit registry failures.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FeatureBitError {
    #[error("feature bit {bit} for {name:?} is outside 0..32")]
    BitOutOfRange { name: String, bit: u32 },
    #[error("feature bit {bit} (0x{mask:08x}) is claimed by both {existing:?} and {new:?}")]
    BitCollision { bit: u32, mask: u32, existing: String, new: String },
    #[error("feature name {name:?} is registered twice (bits {existing} and {new})")]
    DuplicateName { name: String, existing: u32, new: u32 },
    #[error("feature {name:?} is not part of the canonical hmArgs.y contract")]
    UnknownFeature { name: String },
    #[error("feature {name:?} must use canonical bit {expected}, not {found}")]
    NonCanonicalBit { name: String, expected: u32, found: u32 },
    #[error("feature name is empty or not an upper-case identifier")]
    InvalidName,
    #[error("feature bit {bit} (0x{mask:08x}) for {name:?} falls in a reserved hmArgs.y range: {reason}")]
    ReservedBit { name: String, bit: u32, mask: u32, reason: &'static str },
}

/// Every reason a pack can be refused. There is no variant that means
/// "accepted as a generic pack".
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ManifestError {
    #[error("manifest BLAKE3 {blake3} is not pinned in the registry")]
    UnpinnedManifest { blake3: String },
    #[error("manifest JSON: {0}")]
    Json(#[from] JsonError),
    #[error("manifest is not in canonical form (re-serialisation differs at byte {at})")]
    NotCanonical { at: usize },
    #[error("manifest field {field:?}: {problem}")]
    Schema { field: String, problem: &'static str },
    #[error("unknown manifest field {field:?}")]
    UnknownField { field: String },
    #[error("missing manifest field {field:?}")]
    MissingField { field: &'static str },
    #[error("schema_version {found:?} is not \"pack-manifest.v1\"")]
    UnsupportedSchema { found: String },
    #[error("allow_generic_fallback must be the literal false")]
    GenericFallbackRequested,
    #[error("manifest declares profile {found:?} but its hash is pinned for {pinned:?}")]
    ProfileMismatch { pinned: String, found: String },
    #[error("manifest array {field:?} is not in canonical order or has a duplicate at index {index}")]
    Unsorted { field: &'static str, index: usize },
    #[error("u247 layout: {0}")]
    Layout(#[from] LayoutError),
    #[error("hmArgs.y feature bits: {0}")]
    FeatureBits(#[from] FeatureBitError),
    #[error("expected_file_count {declared} does not match {listed} listed shader file(s)")]
    FileCountMismatch { declared: u64, listed: usize },
    #[error("required helper {name:?} was not supplied")]
    MissingHelper { name: String },
    #[error("helper {name:?} was supplied but is not pinned by the manifest")]
    UnexpectedHelper { name: String },
    #[error("helper {name:?} was supplied more than once")]
    DuplicateHelperDigest { name: String },
    #[error("helper {name:?} is {found} bytes; manifest requires {expected}")]
    HelperSizeMismatch { name: String, expected: u64, found: u64 },
    #[error("helper {name:?} {algorithm} digest does not match the manifest")]
    HelperHashMismatch { name: String, algorithm: &'static str },
    #[error("helper {name:?} was supplied without the {algorithm} digest the manifest pins")]
    HelperDigestUnavailable { name: String, algorithm: &'static str },
    #[error("pack file {rel_path:?} is missing")]
    MissingFile { rel_path: String },
    #[error("pack file {rel_path:?} is not listed in the manifest")]
    ExtraFile { rel_path: String },
    #[error("pack file {rel_path:?} was supplied more than once")]
    DuplicateFileDigest { rel_path: String },
    #[error("pack file {rel_path:?} BLAKE3 does not match the manifest")]
    FileHashMismatch { rel_path: String },
}
