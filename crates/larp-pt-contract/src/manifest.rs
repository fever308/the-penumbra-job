//! `pack-manifest.v1`: the data-driven description of one PT shader pack,
//! and [`verify_pack_before_alloc`], the only way to obtain a
//! [`VerifiedPackPlan`].
//!
//! ```json
//! {"allow_generic_fallback":false,
//!  "expected_file_count":4,
//!  "hm_args_feature_bits":[{"bit":12,"name":"NO_PROBE_FALLBACK"},{"bit":14,"name":"SHARC_ARM"}],
//!  "pack_name":"packs/pen-8rq-second-splitreplayw-emissive",
//!  "profile_id":"second-splitreplaywemissive",
//!  "required_helpers":[{"blake3":"<64 hex>","bytes":5224,"name":"sharc_update_v2.dxil","role":"sharc_update","sha256":"<64 hex>"}],
//!  "schema_version":"pack-manifest.v1",
//!  "shader_files":[{"blake3":"<64 hex>","rel_path":"manifest.txt"}],
//!  "u247_regions":[{"access":"read_write","align":256,"name":"pt_material_base","offset":0,"size":224396800}],
//!  "u247_total_bytes":386177024}
//! ```
//!
//! Rules beyond the JSON types: the document must already be in canonical
//! form (`json::to_canonical`); `allow_generic_fallback` must be the literal
//! `false`; arrays are ordered (regions by offset, feature bits by bit,
//! helpers by name, shader files by path) with no duplicates;
//! `expected_file_count` equals the number of `shader_files`; every helper
//! pins `blake3`, `sha256` or both. Unknown fields are errors.
use crate::error::ManifestError;
use crate::json::{self, Value};
use crate::layout::{BufferLayout, BufferRegion, FeatureBitRegistry, RegionAccess, valid_name};
use crate::registry::ManifestRegistry;

pub const SCHEMA_VERSION: &str = "pack-manifest.v1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequiredHelper {
    pub name: String,
    pub role: String,
    pub bytes: u64,
    pub blake3: Option<String>,
    pub sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderFile {
    pub rel_path: String,
    pub blake3: String,
}

/// A parsed manifest. There is deliberately no `allow_generic_fallback`
/// field: the only representable value is `false`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackManifest {
    pub profile_id: String,
    pub pack_name: String,
    pub expected_file_count: u64,
    pub u247_total_bytes: u64,
    pub u247_regions: Vec<BufferRegion>,
    pub hm_args_feature_bits: Vec<(String, u32)>,
    pub required_helpers: Vec<RequiredHelper>,
    pub shader_files: Vec<ShaderFile>,
}

const FIELDS: [&str; 10] = [
    "allow_generic_fallback",
    "expected_file_count",
    "hm_args_feature_bits",
    "pack_name",
    "profile_id",
    "required_helpers",
    "schema_version",
    "shader_files",
    "u247_regions",
    "u247_total_bytes",
];

fn schema(field: &str, problem: &'static str) -> ManifestError {
    ManifestError::Schema { field: field.to_owned(), problem }
}

fn is_hash(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_profile_id(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 64
        && text.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
        && text.as_bytes()[0].is_ascii_alphanumeric()
}

fn is_rel_path(text: &str) -> bool {
    valid_name(text)
        && text.len() <= 240
        && !text.contains(['\\', ':'])
        && text.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

/// A strict view of one JSON object: every access names an allowed key and
/// `finish` rejects anything that was not consumed.
struct Fields<'a> {
    context: &'a str,
    members: &'a [(String, Value)],
    allowed: &'a [&'static str],
}

impl<'a> Fields<'a> {
    fn new(context: &'a str, value: &'a Value, allowed: &'a [&'static str]) -> Result<Self, ManifestError> {
        let members = value.as_object().ok_or_else(|| schema(context, "must be an object"))?;
        for (key, _) in members {
            if !allowed.contains(&key.as_str()) {
                return Err(ManifestError::UnknownField { field: format!("{context}{key}") });
            }
        }
        Ok(Self { context, members, allowed })
    }
    fn opt(&self, key: &'static str) -> Option<&'a Value> {
        debug_assert!(self.allowed.contains(&key));
        self.members.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn req(&self, key: &'static str) -> Result<&'a Value, ManifestError> {
        self.opt(key).ok_or(ManifestError::MissingField { field: key })
    }
    fn path(&self, key: &str) -> String {
        format!("{}{key}", self.context)
    }
    fn string(&self, key: &'static str) -> Result<&'a str, ManifestError> {
        self.req(key)?.as_str().ok_or_else(|| schema(&self.path(key), "must be a string"))
    }
    fn number(&self, key: &'static str) -> Result<u64, ManifestError> {
        self.req(key)?.as_u64().ok_or_else(|| schema(&self.path(key), "must be an unsigned integer"))
    }
    fn array(&self, key: &'static str) -> Result<&'a [Value], ManifestError> {
        self.req(key)?.as_array().ok_or_else(|| schema(&self.path(key), "must be an array"))
    }
    fn hash(&self, key: &'static str) -> Result<Option<String>, ManifestError> {
        match self.opt(key) {
            None => Ok(None),
            Some(v) => match v.as_str() {
                Some(text) if is_hash(text) => Ok(Some(text.to_owned())),
                _ => Err(schema(&self.path(key), "must be 64 lower-case hex digits")),
            },
        }
    }
}

fn ordered<T, K: Ord>(field: &'static str, items: &[T], key: impl Fn(&T) -> K) -> Result<(), ManifestError> {
    match items.windows(2).position(|w| key(&w[0]) >= key(&w[1])) {
        Some(i) => Err(ManifestError::Unsorted { field, index: i + 1 }),
        None => Ok(()),
    }
}

impl PackManifest {
    /// Parses and schema-checks canonical manifest bytes. This does **not**
    /// make a pack usable; only [`verify_pack_before_alloc`] does.
    pub fn from_json(bytes: &[u8]) -> Result<Self, ManifestError> {
        let root = json::parse(bytes)?;
        let canonical = json::to_canonical(&root);
        if canonical.as_bytes() != bytes {
            let at = canonical.bytes().zip(bytes).position(|(a, b)| a != *b).unwrap_or(canonical.len().min(bytes.len()));
            return Err(ManifestError::NotCanonical { at });
        }
        let top = Fields::new("", &root, &FIELDS)?;
        let version = top.string("schema_version")?;
        if version != SCHEMA_VERSION {
            return Err(ManifestError::UnsupportedSchema { found: version.to_owned() });
        }
        if top.req("allow_generic_fallback")? != &Value::Bool(false) {
            return Err(ManifestError::GenericFallbackRequested);
        }
        let profile_id = top.string("profile_id")?;
        if !is_profile_id(profile_id) {
            return Err(schema("profile_id", "must match [a-z0-9][a-z0-9._-]{0,63}"));
        }
        let pack_name = top.string("pack_name")?;
        if !valid_name(pack_name) {
            return Err(schema("pack_name", "must be 1..=128 printable ASCII characters without spaces"));
        }

        let mut u247_regions = Vec::new();
        for item in top.array("u247_regions")? {
            let f = Fields::new("u247_regions[].", item, &["access", "align", "name", "offset", "size"])?;
            let access = RegionAccess::parse(f.string("access")?)
                .ok_or_else(|| schema("u247_regions[].access", "must be read_write, read_only, host_only, reserved or sub_header"))?;
            u247_regions.push(BufferRegion {
                name: f.string("name")?.to_owned(),
                offset: f.number("offset")?,
                size: f.number("size")?,
                align: f.number("align")?,
                access,
            });
        }
        ordered("u247_regions", &u247_regions, |r| r.offset)?;

        let mut hm_args_feature_bits = Vec::new();
        for item in top.array("hm_args_feature_bits")? {
            let f = Fields::new("hm_args_feature_bits[].", item, &["bit", "name"])?;
            let bit = u32::try_from(f.number("bit")?).map_err(|_| schema("hm_args_feature_bits[].bit", "must be below 32"))?;
            hm_args_feature_bits.push((f.string("name")?.to_owned(), bit));
        }
        ordered("hm_args_feature_bits", &hm_args_feature_bits, |b| b.1)?;

        let mut required_helpers = Vec::new();
        for item in top.array("required_helpers")? {
            let f = Fields::new("required_helpers[].", item, &["blake3", "bytes", "name", "role", "sha256"])?;
            let helper = RequiredHelper {
                name: f.string("name")?.to_owned(),
                role: f.string("role")?.to_owned(),
                bytes: f.number("bytes")?,
                blake3: f.hash("blake3")?,
                sha256: f.hash("sha256")?,
            };
            if !valid_name(&helper.name) {
                return Err(schema("required_helpers[].name", "must be printable ASCII without spaces"));
            }
            let role_ok = !helper.role.is_empty()
                && helper.role.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
            if !role_ok {
                return Err(schema("required_helpers[].role", "must match [a-z0-9_]+"));
            }
            if helper.bytes == 0 {
                return Err(schema("required_helpers[].bytes", "must be greater than 0"));
            }
            if helper.blake3.is_none() && helper.sha256.is_none() {
                return Err(schema("required_helpers[]", "must pin blake3, sha256 or both"));
            }
            required_helpers.push(helper);
        }
        ordered("required_helpers", &required_helpers, |h| h.name.clone())?;

        let mut shader_files = Vec::new();
        for item in top.array("shader_files")? {
            let f = Fields::new("shader_files[].", item, &["blake3", "rel_path"])?;
            let rel_path = f.string("rel_path")?;
            if !is_rel_path(rel_path) {
                return Err(schema("shader_files[].rel_path", "must be a relative '/'-separated path without '.', '..', ':' or '\\'"));
            }
            let blake3 = f.hash("blake3")?.ok_or(ManifestError::MissingField { field: "blake3" })?;
            shader_files.push(ShaderFile { rel_path: rel_path.to_owned(), blake3 });
        }
        ordered("shader_files", &shader_files, |s| s.rel_path.clone())?;

        Ok(Self {
            profile_id: profile_id.to_owned(),
            pack_name: pack_name.to_owned(),
            expected_file_count: top.number("expected_file_count")?,
            u247_total_bytes: top.number("u247_total_bytes")?,
            u247_regions,
            hm_args_feature_bits,
            required_helpers,
            shader_files,
        })
    }

    /// The canonical JSON bytes of this manifest (what gets hashed and pinned).
    pub fn to_canonical_json(&self) -> String {
        fn s(text: &str) -> Value {
            Value::String(text.to_owned())
        }
        fn obj(members: Vec<(&str, Value)>) -> Value {
            Value::Object(members.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
        }
        let regions = self.u247_regions.iter().map(|r| {
            obj(vec![
                ("access", s(r.access.as_str())),
                ("align", Value::Number(r.align)),
                ("name", s(&r.name)),
                ("offset", Value::Number(r.offset)),
                ("size", Value::Number(r.size)),
            ])
        });
        let bits = self
            .hm_args_feature_bits
            .iter()
            .map(|(name, bit)| obj(vec![("bit", Value::Number(u64::from(*bit))), ("name", s(name))]));
        let helpers = self.required_helpers.iter().map(|h| {
            let mut members = vec![("bytes", Value::Number(h.bytes)), ("name", s(&h.name)), ("role", s(&h.role))];
            if let Some(hash) = &h.blake3 {
                members.push(("blake3", s(hash)));
            }
            if let Some(hash) = &h.sha256 {
                members.push(("sha256", s(hash)));
            }
            obj(members)
        });
        let files = self.shader_files.iter().map(|f| obj(vec![("blake3", s(&f.blake3)), ("rel_path", s(&f.rel_path))]));
        json::to_canonical(&obj(vec![
            ("allow_generic_fallback", Value::Bool(false)),
            ("expected_file_count", Value::Number(self.expected_file_count)),
            ("hm_args_feature_bits", Value::Array(bits.collect())),
            ("pack_name", s(&self.pack_name)),
            ("profile_id", s(&self.profile_id)),
            ("required_helpers", Value::Array(helpers.collect())),
            ("schema_version", s(SCHEMA_VERSION)),
            ("shader_files", Value::Array(files.collect())),
            ("u247_regions", Value::Array(regions.collect())),
            ("u247_total_bytes", Value::Number(self.u247_total_bytes)),
        ]))
    }

    pub fn layout(&self) -> BufferLayout {
        BufferLayout { total_bytes: self.u247_total_bytes, regions: self.u247_regions.clone() }
    }
}

/// What the host measured for one helper blob it intends to load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HelperDigest {
    pub name: String,
    pub bytes: u64,
    pub blake3: Option<[u8; 32]>,
    pub sha256: Option<[u8; 32]>,
}

impl HelperDigest {
    /// Measures `data` with BLAKE3. Add a SHA-256 with [`Self::with_sha256`]
    /// when the manifest pins one (this crate ships no SHA-256).
    pub fn from_bytes(name: &str, data: &[u8]) -> Self {
        Self { name: name.to_owned(), bytes: data.len() as u64, blake3: Some(*blake3::hash(data).as_bytes()), sha256: None }
    }
    pub fn with_sha256(mut self, digest: [u8; 32]) -> Self {
        self.sha256 = Some(digest);
        self
    }
}

/// What the host measured for one file of the pack directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackFileDigest {
    pub rel_path: String,
    pub blake3: [u8; 32],
}

impl PackFileDigest {
    pub fn from_bytes(rel_path: &str, data: &[u8]) -> Self {
        Self { rel_path: rel_path.to_owned(), blake3: *blake3::hash(data).as_bytes() }
    }
}

/// Proof that a pinned manifest, its layout, feature bits, helpers and files
/// all checked out. Fields are private: the only constructor is
/// [`verify_pack_before_alloc`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedPackPlan {
    profile_id: String,
    pack_name: String,
    manifest_blake3: [u8; 32],
    allocation_bytes: u64,
    regions: Vec<BufferRegion>,
    feature_bits: Vec<(String, u32)>,
    feature_mask: u32,
    helper_count: usize,
    file_count: usize,
}

impl VerifiedPackPlan {
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }
    pub fn pack_name(&self) -> &str {
        &self.pack_name
    }
    pub fn manifest_blake3(&self) -> &[u8; 32] {
        &self.manifest_blake3
    }
    /// The exact `u247` allocation size in bytes (0: the profile owns no `u247` range).
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
    }
    /// The validated, offset-ordered regions.
    pub fn regions(&self) -> &[BufferRegion] {
        &self.regions
    }
    pub fn feature_bits(&self) -> &[(String, u32)] {
        &self.feature_bits
    }
    /// OR of every `hmArgs.y` bit the pack is allowed to see.
    pub fn feature_mask(&self) -> u32 {
        self.feature_mask
    }
    pub fn helper_count(&self) -> usize {
        self.helper_count
    }
    pub fn file_count(&self) -> usize {
        self.file_count
    }
}

/// Lower-case hex of a 32-byte digest.
pub fn hex32(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Verifies a pack before anything is allocated or bound.
///
/// Order of checks, each a hard failure:
/// 1. `BLAKE3(manifest_bytes)` must be pinned in `pinned_registry`. Nothing
///    is parsed before this passes.
/// 2. strict, canonical `pack-manifest.v1` parse; the declared profile must
///    be the pinned one;
/// 3. `u247` regions ([`BufferLayout::validate`]);
/// 4. `hmArgs.y` feature bits ([`FeatureBitRegistry::check_declared`]);
/// 5. `expected_file_count`;
/// 6. helpers: each required helper supplied exactly once with matching
///    size and every pinned digest; no unpinned helper supplied;
/// 7. pack files: exactly the listed set, each with a matching BLAKE3.
pub fn verify_pack_before_alloc(
    manifest_bytes: &[u8],
    pinned_registry: &ManifestRegistry,
    helper_digests: &[HelperDigest],
    pack_file_digests: &[PackFileDigest],
) -> Result<VerifiedPackPlan, ManifestError> {
    let manifest_blake3 = *blake3::hash(manifest_bytes).as_bytes();
    let hex = hex32(&manifest_blake3);
    let Some(pinned) = pinned_registry.lookup(&hex) else {
        return Err(ManifestError::UnpinnedManifest { blake3: hex });
    };
    let manifest = PackManifest::from_json(manifest_bytes)?;
    if manifest.profile_id != pinned.profile_id {
        return Err(ManifestError::ProfileMismatch { pinned: pinned.profile_id.to_owned(), found: manifest.profile_id });
    }
    manifest.layout().validate()?;
    let feature_mask = FeatureBitRegistry::check_declared(&manifest.hm_args_feature_bits)?;
    if usize::try_from(manifest.expected_file_count).ok() != Some(manifest.shader_files.len()) {
        return Err(ManifestError::FileCountMismatch {
            declared: manifest.expected_file_count,
            listed: manifest.shader_files.len(),
        });
    }

    for (i, supplied) in helper_digests.iter().enumerate() {
        if helper_digests[..i].iter().any(|d| d.name == supplied.name) {
            return Err(ManifestError::DuplicateHelperDigest { name: supplied.name.clone() });
        }
        if !manifest.required_helpers.iter().any(|h| h.name == supplied.name) {
            return Err(ManifestError::UnexpectedHelper { name: supplied.name.clone() });
        }
    }
    for helper in &manifest.required_helpers {
        let name = || helper.name.clone();
        let Some(supplied) = helper_digests.iter().find(|d| d.name == helper.name) else {
            return Err(ManifestError::MissingHelper { name: name() });
        };
        if supplied.bytes != helper.bytes {
            return Err(ManifestError::HelperSizeMismatch { name: name(), expected: helper.bytes, found: supplied.bytes });
        }
        for (algorithm, pinned_hex, measured) in
            [("blake3", &helper.blake3, &supplied.blake3), ("sha256", &helper.sha256, &supplied.sha256)]
        {
            let Some(pinned_hex) = pinned_hex else { continue };
            let Some(measured) = measured else {
                return Err(ManifestError::HelperDigestUnavailable { name: name(), algorithm });
            };
            if hex32(measured) != *pinned_hex {
                return Err(ManifestError::HelperHashMismatch { name: name(), algorithm });
            }
        }
    }

    for (i, supplied) in pack_file_digests.iter().enumerate() {
        if pack_file_digests[..i].iter().any(|d| d.rel_path == supplied.rel_path) {
            return Err(ManifestError::DuplicateFileDigest { rel_path: supplied.rel_path.clone() });
        }
        if !manifest.shader_files.iter().any(|f| f.rel_path == supplied.rel_path) {
            return Err(ManifestError::ExtraFile { rel_path: supplied.rel_path.clone() });
        }
    }
    for file in &manifest.shader_files {
        let Some(supplied) = pack_file_digests.iter().find(|d| d.rel_path == file.rel_path) else {
            return Err(ManifestError::MissingFile { rel_path: file.rel_path.clone() });
        };
        if hex32(&supplied.blake3) != file.blake3 {
            return Err(ManifestError::FileHashMismatch { rel_path: file.rel_path.clone() });
        }
    }

    Ok(VerifiedPackPlan {
        profile_id: manifest.profile_id,
        pack_name: manifest.pack_name,
        manifest_blake3,
        allocation_bytes: manifest.u247_total_bytes,
        regions: manifest.u247_regions,
        feature_bits: manifest.hm_args_feature_bits,
        feature_mask,
        helper_count: manifest.required_helpers.len(),
        file_count: manifest.shader_files.len(),
    })
}
