<p align="center">
  <img src=".github/assets/penumbra-banner.png" alt="The Penumbra Job" width="760">
</p>

# The Penumbra Job

**The Penumbra Job** is an independently developed and maintained hardware-accelerated path-tracing implementation built on top of [Vodka](https://github.com/skuza-oss/vodka), an open-source Direct3D 12 translation and compatibility layer.

This repository focuses strictly on the rendering pipeline, shader integration, and supporting runtime infrastructure required to replace hybrid console lighting passes with ray-traced equivalents. It is currently based on upstream Vodka `v0.7.7`.

> **No game files or proprietary assets included.** This repository contains no original title files, title executables, game assets, saves, shader caches, or proprietary runtime binaries (such as Direct3D Agility SDK, DLSS, Streamline, FidelityFX, or SDL3). Users must supply their own legally obtained copy of the supported title and download optional third-party runtimes separately. This project is independent and is not affiliated with or endorsed by any game developer, publisher, or console vendor.

---

## Development Status

This project is under active technical development. Unverified or in-progress path-tracing stages are kept behind opt-in environment flags and default to off.

| Subsystem | Status | Notes |
| --- | --- | --- |
| Multi-bounce indirect diffuse path tracing | **Verified baseline** (`v0.7.7`) | 2–4 bounce hardware DXR gather using split material queues and temporal replay. |
| `SHaRC v3` world-space radiance cache | **Verified baseline** (`v0.7.7`) | Normal-keyed voxel hashing (prevents thin-wall and ceiling leaks), exposure-independent emissive compaction, hybrid emissive detection, and analytic-light capsule deduplication. |
| Emissive path tracing (NEE + diffuse bounce) | **Verified baseline** (`v0.7.7`) | Supports both deferred emissive materials and hybrid forward-emissive detection, with capsule-based deduplication against active analytic lights. |
| Full-resolution ray-traced reflections & Ray Reconstruction handoff | **Verified baseline** (`v0.7.7`) | Native full-resolution reflection path with mirror-pass G-buffer isolation to prevent Ray Reconstruction fallback drops. |
| `larp-pt-contract` & `tools/pt_manifest.py` | **Verified** | Typed configuration, fail-closed `u247` buffer layout and `hmArgs.y` feature-bit validation, and BLAKE3-pinned canonical pack manifests with no generic-pack fallback. |
| `HybridShift v2` temporal diffuse resampling | **Experimental** (opt-in, off by default) | Temporal reservoir resampling with a fused unbiased delta-apply pass prior to the native temporal diffuse filter, 64-bit sample-count telemetry, and clip/apply diagnostics. |
| `direct01` primary direct lighting (sun + local lights) | **Experimental** (opt-in, off by default) | Dual-TLAS directional sun shadows/shading and spatio-temporal local-light resampling into dedicated `R16G16B16A16_FLOAT` targets (`t244..t245`, `space1`). Currently targets 4 of 180 tiled-lighting pixel-shader variants. See [Known Limitations](#known-limitations). |
| Standalone indirect specular path tracing | **Design-only** (reserved, not implemented) | Contract reserved in `larp-pt-contract` (`PT_SPECULAR_ARM` bit 10; contiguous `t244..t247` `space1` SRV table). No runtime shader is implemented yet. |

---

## Architecture Overview

Because the project operates inside a Direct3D 12 translation layer rather than inside a native source engine, it intercepts live acceleration structures (TLAS), light tables, G-buffers, motion vectors, and upscaler/denoiser inputs to inject custom Shader Model 6.6 compute passes:

- **Indirect diffuse path tracing (`crates/larp-gpu/src/rt/`):** Uses a partitioned shared raw buffer (`u247`) validated at startup via `larp-pt-contract` before any GPU allocation occurs. Separate A/B material queues, temporal replay, and a bounce ring feed a multi-bounce indirect diffuse path.
- **World-space radiance cache (`SHaRC v3`):** Three compute passes (`sharc_screen_splat_v3`, `sharc_update_v3`, `sharc_resolve_v3`) maintain a 6-face normal-keyed hash table in `u247`, resolving emissive voxel tables independently of live auto-exposure.
- **Temporal diffuse resampling (`HybridShift v2`):** Enabled with `LARP_PT_HYBRID_SHIFT=1` (shadow mode) and `LARP_PT_HYBRID_SHIFT_APPLY=1` (display output). Runs prior to the native temporal diffuse filter, reusing previous-frame diffuse reservoirs across reverse-Z depth with visibility and Jacobian checks. When display-apply is active, a fused delta-apply updates the pre-filter diffuse buffer while preserving cached multi-bounce and emissive contributions.
- **Primary direct lighting (`direct01`):** Enabled with `LARP_PT_DIRECT_DI=1`. Allocates its own dedicated D3D12 resources (`~239 MB`, independent of `u247`) and dispatches three compute passes (`PtDirectInitCS`, `PtDirectTemporalCS`, `PtDirectSpatialShadeCS`) before tiled lighting. Supported tiled-lighting pixel shaders receive a single 1-DWORD descriptor table (`t244..t245`, `space1`), staying within the 64-DWORD root-signature limit (`58/64`). Character-only light preservation defaults to on (`LARP_PT_CHAR_ONLY_LIGHTS=1`).
- **Configuration & verification (`crates/larp-pt-contract/`):** Validates all 96 `LARP_PT_*` environment variables (rejecting unknown or malformed values) and enforces 57 compile-time BLAKE3-pinned pack manifests before allocating shared path-tracing memory. See [crates/larp-pt-contract/README.md](crates/larp-pt-contract/README.md).
- **Diagnostics & determinism:** Includes an opt-in pre-filter 64-frame reference accumulator (`PtRefAccumCS`) with Bessel-corrected standard error, a no-probe-fallback mode (`LARP_PT_NO_PROBE_FALLBACK=1`), and an opt-in deterministic time-of-day and weather lock for repeatable comparisons.

---

## Known Limitations

- **Direct-lighting variant coverage:** `direct01` currently replaces 4 of 180 tiled-lighting pixel-shader variants (standard and skin, directional and non-directional). Tiles using the remaining 176 variants continue to render native direct lighting, which can create visible tile-boundary seams when `LARP_PT_DIRECT_DI=1` is enabled.
- **Direct-lighting altitude tint & per-region ID matching:** `direct01` resolves directional sun scale via async GPU readback, per-pixel interior `regionFade` masking, and bindless projector-texture sampling with shadow-ray endpoint clearance, but does not yet sample the 1D altitude tint LUT (leaving a slight ~3-code warmth difference on sunlit surfaces) or apply per-region ID filtering beyond `regionFade` on primary pixels.
- **Still native / out of scope:** Rasterized primary visibility, multi-bounce glossy/specular reflections, bypassing the native temporal diffuse filter, volumetrics, water, glass, hair, and alpha-blended lighting remain native.
- **Unoptimized performance:** Redundant native ray-traced shadow passes are not yet disabled while replacements are still being verified, and path-tracing shaders are not yet optimized. Quality and correctness are prioritized ahead of performance tuning.

---

## Requirements

- **OS:** Windows 10 or Windows 11 (x64)
- **CPU:** `x86-64-v3` with AVX2
- **GPU:** Direct3D 12 GPU and driver supporting DXR hardware ray tracing, Shader Model 6.6, Resource Binding Tier 3 (direct descriptor indexing), enhanced barriers, and 32-lane waves. Development and testing are performed on **NVIDIA RTX** GPUs (8 GB VRAM minimum for the base layer; higher VRAM recommended for path tracing). AMD and Linux configurations are inherited from upstream Vodka and are **not** tested with the path-tracing pipeline.
- **External runtimes:** Microsoft Direct3D 12 Agility SDK and optional upscaling/denoising libraries (such as DLSS and Ray Reconstruction) are not bundled. Use `scripts/get-runtimes.ps1` to download them separately with upstream checksum and license verification.

---

## Building from Source

Install:

- Rust (toolchain pinned in `rust-toolchain.toml`)
- Visual Studio Build Tools (C++ x64 workload and Windows SDK)
- DirectX Shader Compiler (`dxc.exe`, x64; set `DXC` if not on `PATH`)
- Node.js 24, `pnpm` 11, and WebView2 *(only required if building the upstream GUI launcher)*

From the repository root in PowerShell (Windows PowerShell 5.1+):

```powershell
# Run workspace unit tests (no title files required)
cargo test --locked -p larp-pt-contract
cargo test --locked -p larp-gpu --lib

# Build the runtime executable
cargo build --release --locked -p larp --bin vodka
```

For upstream runtime and launcher checks:

```powershell
.\scripts\check.ps1 -Scope Runtime
```

When running the compiled binary directly, pass the path to your own copy of the supported title executable and configure `LARP_DATA_DIR` / `LARP_CACHE_DIR` outside the source tree:

```powershell
.\vodka.exe run '<path-to-title-executable>' --execute --console series-x
```

With no `LARP_PT_*` overrides set, experimental path-tracing passes remain off.

---

## Maintenance & Contributions

This project is **independently developed and maintained** by a single maintainer.

- **External pull requests are not currently accepted.** Unsolicited pull requests will be closed without review or merge.
- **Feedback is welcome.** Bug reports (with GPU, driver, build commit, active flags, and logs), technical feedback, and suggestions may be opened through the issue tracker.
- **Development direction** remains solely with the maintainer.

Please see [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue.

---

## Credits & Licensing

This repository is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE) for the full text.

### Upstream Credits

The Penumbra Job would not be possible without the upstream open-source compatibility-layer ecosystem (all upstream licenses and notices remain in [LICENSE](LICENSE), [CHANGELOG.md](CHANGELOG.md), and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)):

- **[Vodka](https://github.com/skuza-oss/vodka)** — by `skuza` and contributors (`GPL-3.0-or-later`), the direct base repository (currently rebased onto `v0.7.7`).
- **Original compatibility layer** — by `Marvisak` and contributors, with reference fixes from `ivall` and contributors (`XCL`).
- **`larpcity/larp`** (`GPL-3.0-or-later`) and its contributors, including the CNF source base (`roystonfernz21`) and Community Enhanced `larp` (`gamingwithhomie/larp`).
- **`recompdev/Tequila`** (`GPL`) — scheduling, pipeline retention, and long-frame diagnostics.
- **`Darner`** (`TrustNo1` and contributors) — mouse/keyboard bindings, 1:1 mouse look, and post-processing toggles.
- **Ultrawide support** (`outcome`, `crates/larp-ultrawide`) — see `crates/larp-ultrawide/CREDITS.txt`.
- **Universal MFG-Unlocker** (`dashdogy/MFG-Unlocker`) — optional frame-generation support downloaded separately.
- **`OceanDrive`** (`SpaYco` and contributors, `GPL-3.0`), **`GIMZZY`** (`GPL-3.0-or-later`), **`DropItLikeItsHot`** (`RicerBoy`, `GPL-3.0-or-later`), **`MiniXS`** (`Androtim`, `GPL-3.0-or-later`), and **`Boxon`** (`CaullenOmdahl`, `GPL-3.0-or-later`).
- **Individual upstream contributors** credited in Vodka: `nerofrizzy`, `oVolkra`, `wh0am-i`, `borxR`, `YCX81`, `CreativeNa`, `VGLALALA`, `geektechniquestudios`, `rinsrevenge`, `Night6767`, `CNF-Mouse-Keyboard`, `VIda`, and `ZiZc3`.
- **Bundled third-party libraries:** `D3D12MA`, `libdeflate`, `opus`, `mimalloc`, Archivo fonts (SIL OFL), and Rust crate dependencies listed in [Cargo.toml](Cargo.toml).
- **Resampling shaders:** All ReSTIR PT and ReSTIR DI shaders are clean-room `GPL-3.0-or-later` implementations derived from the published academic papers, with no proprietary external ray-tracing SDK headers bundled or required (see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)).

In accordance with GPLv3 Section 6, any future public binary release must be accompanied by complete corresponding source for that exact build (including all build scripts and shader sources) and must comply with all third-party license terms.
