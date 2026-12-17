//! `larp-pt-contract`: the host-independent contract of the PT mod.
//!
//! * [`config`]: one typed, immutable [`config::PtConfig`] replacing every
//!   ad-hoc `LARP_PT_*` environment lookup.
//! * [`layout`]: the `u247` (`RWByteAddressBuffer hmCache`) region validator
//!   and the `hmArgs.y` feature-bit registry, including the collision-free
//!   SHaRC v2 + HybridShift layout.
//! * [`json`]: a strict, dependency-free JSON parser and canonical serializer.
//! * [`manifest`] / [`registry`]: `pack-manifest.v1` and the BLAKE3-pinned
//!   registry. A pack is accepted only when its manifest bytes hash to a
//!   compiled-in pin; there is no generic-pack fallback.
//!
//! The crate performs no GPU work, reads no game data and contains no
//! `unsafe` code.
#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod json;
pub mod layout;
pub mod manifest;
pub mod registry;
pub mod specular;

pub use config::{EnvVarDoc, PtConfig};
pub use error::{ConfigError, FeatureBitError, JsonError, LayoutError, ManifestError};
pub use layout::{BufferLayout, BufferRegion, FeatureBitRegistry, RegionAccess};
pub use manifest::{HelperDigest, PackFileDigest, PackManifest, VerifiedPackPlan, verify_pack_before_alloc};
pub use registry::{ManifestRegistry, PinnedManifest};
