# Third-Party Notices and Attribution

**The Penumbra Job** is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** (see [LICENSE](LICENSE)). It builds on upstream open-source work and incorporates third-party libraries that retain their original licenses and copyright notices.

## Upstream Project

- **Vodka** (`https://github.com/skuza-oss/vodka`) — GNU General Public License v3.0 or later (`GPL-3.0-or-later`).
  The Penumbra Job is a path-tracing-focused derivative based on upstream Vodka (`v0.7.7`). Upstream Vodka in turn builds on prior open-source compatibility-layer work, including `larpcity/larp`, `recompdev/tequila`, and numerous upstream contributors. Full upstream license terms and historical notices are retained in [LICENSE](LICENSE), [CHANGELOG.md](CHANGELOG.md), and the respective component files below.

## Bundled Third-Party Components (Inherited from Upstream)

- **D3D12 Memory Allocator (D3D12MA):** See `crates/larp-gpu/d3d12ma/LICENSE.txt` and `crates/larp-gpu/d3d12ma/NOTICES.txt`.
- **Ultrawide support (`crates/larp-ultrawide`):** See `crates/larp-ultrawide/CREDITS.txt`.
- **libdeflate (`1.27`):** See `third-party/libdeflate-1.27/COPYING`.
- **Opus (`1.5.2`):** See `third-party/opus-1.5.2/COPYING` and `third-party/opus-1.5.2/AUTHORS`.
- **Launcher fonts (Archivo):** SIL Open Font License; see `launcher/src/fonts/OFL.txt`.
- **Agent skill templates:** See `.agents/skills/TSTACK-LICENSE.txt`.
- **Rust crate dependencies:** Declared and pinned in [Cargo.toml](Cargo.toml) and `Cargo.lock` (including `mimalloc` [MIT], `iced-x86` [MIT], `fast-bcpack` [MIT OR Apache-2.0], `zlib-rs` [Zlib], `opus-pure` [BSD-3-Clause], `blake3`, `thiserror`, `windows`, and others). Each crate retains its own license.

## External SDKs (None Required)

No proprietary NVIDIA RTX SDK headers or binaries (including the NVIDIA RTXDI Library) are bundled with or required to compile the shaders in this repository. All path-tracing ReSTIR shaders (`pt_hybrid_shift_v2.dxil`, `pt_direct_di_init.dxil`, `pt_direct_di_temporal.dxil`, and `pt_direct_di_spatial_shade.dxil`) are compiled against clean-room `GPL-3.0-or-later` implementations (`crates/larp-gpu/src/rt/penumbra_restir_pt.hlsli` for ReSTIR PT and `crates/larp-gpu/src/rt/penumbra_restir_di.hlsli` for ReSTIR DI) derived strictly from the published ReSTIR papers.

## Optional Runtime Components (Not Bundled)

The following components are **not** included in or redistributed by this repository. They may be downloaded separately by the user (for example via `scripts/get-runtimes.ps1`) and remain subject to their respective upstream licenses:

- Microsoft Direct3D 12 Agility SDK
- NVIDIA DLSS / Ray Reconstruction / Streamline
- AMD FidelityFX Super Resolution (FSR)
- Intel XeSS
- SDL3
