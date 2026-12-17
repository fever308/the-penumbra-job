# larp-pt-contract

Host-independent contract crate for The Penumbra Job's path-tracing pipeline. The crate performs no GPU work, reads no
title data, and contains no `unsafe` code (`#![forbid(unsafe_code)]`). Its only dependencies are `blake3` and `thiserror`,
both locked in the workspace `Cargo.lock`; JSON parsing and canonical serialization are written in `std`.

| Module | What it owns |
|---|---|
| `config` | `PtConfig`: one typed configuration covering all 96 `LARP_PT_*` environment variables |
| `layout` | `BufferLayout` / `BufferRegion` validator for `u247` (`RWByteAddressBuffer hmCache`) and `FeatureBitRegistry` for `hmArgs.y` |
| `specular` | Reserved design-only contract for future standalone path-traced indirect specular (`PT_SPECULAR_ARM` bit 10, `t244..t247` `space1`) |
| `json` | Strict JSON parser and canonical serializer |
| `manifest` | `pack-manifest.v1`, `verify_pack_before_alloc`, `VerifiedPackPlan` |
| `registry` | `ManifestRegistry::with_pinned_profiles()`: 57 compile-time BLAKE3 manifest pins |
| `error` | `ConfigError`, `LayoutError`, `FeatureBitError`, `JsonError`, `ManifestError` |

## Workspace integration

This crate is integrated into the root Cargo workspace (`members = ["crates/*"]`) and depended on by `larp-gpu`.

## `PtConfig`

```rust
let config = larp_pt_contract::PtConfig::from_env()?;      // once, at start-up
for warning in config.warnings() { tracing::warn!("{}: {}", warning.var, warning.message); }
if config.sharc.sharc.is_on() { /* ... */ }
```

* `from_env()` and `from_env_pairs(..)` reject unknown `LARP_PT_*` names (a typo such as `LARP_PT_SHRAC=1` is an
  error). `from_env_map(get)` only asks `get` for documented names, so it cannot see unknown ones.
* Sub-structs: `core`, `material_queue`, `sharc`, `emissive`, `direct_di`, `ray_reconstruction`, `diagnostics`, `live_window`.
  There are no setters; share the value by reference.
* `Flag` is `Unset | Off | On`. The legacy code tests most switches with `== Ok("1")` and some with
  `var_os(..).is_some()`. `Flag::is_on()` is the first test and `Flag::is_present()` the second, so both survive.
  A switch accepts `0` or `1` only; any other text is an `InvalidValue` error instead of a silent "off".
* `PtConfig::env_inventory()` documents all 96 variables (name, accepted values, behaviour when unset, field path,
  legacy reader, aliases). `PtConfig::non_mod_env()` lists `LARP_RT_REFLECT_ROUGH_MAX`, which is base-fork
  configuration that this crate never reads.
* `config.gather_arm_bits(bits, sharc_armed, nee_armed)` mirrors `pt_sharc::apply_gather_arm_bits`.

Errors (`ConfigError { issues }`, every issue reported at once):

| Rule | Kind |
|---|---|
| Malformed value, unknown `LARP_PT_*` name, non-Unicode value | `InvalidValue`, `UnknownVariable`, `NotUnicode` |
| `SHARC=1` needs `DIFFUSE=1`, `SPLIT=1` and a SHaRC `SECOND` profile | `Requires` |
| `TRUE_EMISSIVE=1`, `EMISSIVE_NEE=1`, `DEDUP_PL=1` need `SHARC=1`; `EMISSIVE_NEE=1` needs an NEE profile | `Requires` |
| `NO_PROBE_FALLBACK=1` needs `DIFFUSE=1`; it conflicts with an explicit `EMISSIVE_NEE=1` | `Requires`, `Conflict` |
| `SPLIT=1` needs `REPLAY`, `NEAR`, `HIDDEN`, `EXACT_REPLAY`, `RETRY`, `RR_GUARD`, `TWO_OFFER` and a split profile; `SPLIT=0` is refused | `Requires` |
| `SPLIT=1` with `EARLY_PRIVATE`, `PUBLICATION` or `RECOVER_MATERIALS` present | `Conflict` |
| Two-offer cohorts (`TRANSFER`, `TEMPORAL_OFFER`, `TEMPORAL_SHADE`, `STRATA`, `PUBLICATION`) need `TWO_OFFER=1` and exclude one another as in `verify_two_offer` | `Requires`, `Conflict` |
| `LIVE_RAYS` with `TWO_OFFER=1` or `REUSE_AUDIT=1` | `Conflict` |
| `REF_ACCUM` must be `start,count` with `count > 0` | `InvalidValue` |
| `LOCAL_METER` needs `LOCAL_METER_DIR`, excludes `PICTURE`; `LOCAL_METER=active` excludes `REF_ACCUM` | `Requires`, `Conflict` |
| `SECOND` must be one of `config::SECOND_PROFILES` | `InvalidValue` |

Warnings (`config.warnings()`, the configuration is still returned): settings that are inert without another switch,
output paths whose feature is off, `NO_PROBE_FALLBACK=1` overriding an armed SHaRC, and `LOCAL_METER=identity` with
the meter frame inside the `REF_ACCUM` window.

## `u247` layout and `hmArgs.y` bits

`BufferLayout::validate()` runs before any allocation and requires: a unique region name (1..=128 printable ASCII characters, no spaces), `size > 0`,
`align` a power of two and at least 256 (smaller only for `RegionAccess::SubHeader`), `offset % align == 0`,
`offset + size <= total_bytes`, no two regions overlapping, `total_bytes` a multiple of 4 and below `u32::MAX`.

Constructors: `BufferLayout::{near, split, sharc_v1, sharc_v2, sharc_v2_hybridshift}` and
`legacy_hybridshift_colliding()` (the offline spec, kept only so tests can prove it is rejected).

| `hmArgs.y` bit | Mask | Name |
|---|---|---|
| 10 | `0x0400` | `PT_SPECULAR_ARM` (reserved, design-only) |
| 11 | `0x0800` | `HS_ARM` (the offline spec used 13 = `0x2000`) |
| 12 | `0x1000` | `NO_PROBE_FALLBACK` |
| 13 | `0x2000` | `SHARC_EMISSIVE_NEE` |
| 14 | `0x4000` | `SHARC_ARM` |
| 15 | `0x8000` | `PT_PICTURE` |

*(Bits `0..=6` hold gather environment/view flags and bits `16..=31` hold the interior region count `n << 16`. `DIRECT_CHAR_ONLY_LIGHTS` is kept only as a legacy compatibility constant at bit 16 and is not read or written in `hmArgs.y`; `direct01` uses `PtDirectDiCB.flags` bit 2 instead.)*

`FeatureBitRegistry::register` refuses a bit outside `0..32`, a second name on a taken bit and a duplicate name.
`FeatureBitRegistry::check_declared` additionally refuses a name that is not canonical or sits on a non-canonical
bit. The HybridShift tail starts at `HS_BASE = 0x1704_9800`, immediately after SHaRC v2
(`0x1404_0600..0x1704_9800`), and ends at `HS_END = 0x1B44_E600`.

## Pack manifests

```rust
let plan = larp_pt_contract::verify_pack_before_alloc(
    &manifest_bytes,                                   // <pack>/pack-manifest.v1.json, read as bytes
    &ManifestRegistry::with_pinned_profiles(),
    &[HelperDigest::from_bytes("pt_split.dxil", &helper_bytes)],
    &pack_files,                                       // PackFileDigest::from_bytes(rel_path, &bytes) for every file
)?;
allocate_u247(plan.allocation_bytes());                // only reachable with a verified plan
```

Order of checks: BLAKE3 of the manifest bytes against the pinned registry, then canonical JSON parse, then the
profile id against the pin, the `u247` layout, the feature bits, the file count, every helper (size and each pinned
digest; unexpected, duplicated or missing helpers fail) and every pack file (extra, duplicated, missing or changed
files fail). `VerifiedPackPlan` has private fields and no public constructor, so the allocation path cannot be
reached with an unverified pack. There is no generic-pack path: the manifest must contain the literal
`"allow_generic_fallback":false`, the parsed struct has no such field, unknown fields are errors, and a manifest
whose hash is not compiled in is `ManifestError::UnpinnedManifest`.

A helper pins `blake3`, `sha256` or both. The crate computes BLAKE3; a helper that pins `sha256` needs the host to
supply that digest with `HelperDigest::with_sha256` (the crate has no SHA-256 implementation), otherwise
verification fails with `HelperDigestUnavailable`.

Canonical JSON is UTF-8, keys sorted, no whitespace, no trailing newline, integers only (`u64`), arrays in their
canonical order (regions by offset, bits by bit, helpers by name, files by `rel_path`). A manifest that is not
byte-for-byte canonical is rejected, so one manifest has exactly one hash.

### Pinning a real pack

`manifests/*.json` holds the 57 canonical manifests behind `PINNED_PROFILES`. Each manifest lists the pack files and helper digests pinned for its profile; any extra, missing, or modified file fails verification before allocation.

```powershell
python tools/pt_manifest.py generate --profile-id second-splitreplaywemissivenee --pack-name lab/... --layout sharc_v2 --feature-bit NO_PROBE_FALLBACK --feature-bit SHARC_EMISSIVE_NEE --feature-bit SHARC_ARM --pack-dir <pack> --helper split:pt_split.dxil=<path> -o crates/larp-pt-contract/manifests/second-splitreplaywemissivenee.json
python tools/pt_manifest.py validate crates/larp-pt-contract/manifests/second-splitreplaywemissivenee.json --pack-dir <pack> --helper-dir <helpers>
python tools/pt_manifest.py rust-pin (Get-ChildItem crates/larp-pt-contract/manifests/*.json)
```

Paste the printed block between the `BEGIN PINNED PROFILES` / `END PINNED PROFILES` markers in `src/registry.rs`.
Other commands: `canonicalize`, `hash`, `diff` (exit code 1 when the manifests differ) and `seed` (rebuilds the 53
seed manifests from a snapshot). The tool needs only the Python standard library; it uses the `blake3` package when
installed and a built-in pure-Python BLAKE3 otherwise (slow on large packs, and it says so).

`sharc-v2-hybridshift-proposal` pins the combined layout, the four arm bits and the six helper programs. The
HybridShift G programs from the offline spec are not pinned: they were compiled with arm bit `0x2000` and base
`0x1644_0800` and must be rebuilt for bit 11 and base `0x1704_9800`.

## Checks

```powershell
cargo test --manifest-path crates/larp-pt-contract/Cargo.toml
cargo clippy --manifest-path crates/larp-pt-contract/Cargo.toml --all-targets -- -D warnings
python -m unittest discover -s tools -p "test_*.py" -v
```

The config test that scans the legacy sources looks for them in `PT_CONTRACT_SNAPSHOT_DIR`, or two directories
above the crate; without them it prints `SKIPPED` and the frozen 96-name list is still enforced. The Python suite
runs `cargo test --test cross_python` to have Rust verify a Python-generated manifest; extra cargo arguments go in
`PT_CONTRACT_CARGO_ARGS` (for example `--locked --offline`).
