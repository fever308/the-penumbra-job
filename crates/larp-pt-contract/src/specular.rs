//! Reserved interface contract for path-traced specular (reflections) and the
//! shared Lead/Worker radiometric convention.
//!
//! Design-only reservation: this module performs no GPU work and does not
//! implement path-traced reflections. It pins the target formats, `space1` SRV
//! register slots, DLSS Ray Reconstruction guide assignments, radiometric /
//! exposure domains, and root-signature DWORD budgets so adding PT specular
//! later does not force a rework on either PC.

use crate::layout::{
    HM_ARGS_G_ENV_LOW_MASK, HM_ARGS_REGION_COUNT_SHIFT, PT_SPECULAR_ARM_BIT,
};

/// Internal render width/height used for PT specular/direct targets.
pub const PT_RENDER_WIDTH: u32 = 1920;
pub const PT_RENDER_HEIGHT: u32 = 1088;

/// Hard D3D12 root-signature limit in 32-bit DWORDs.
pub const D3D12_ROOT_SIG_LIMIT_DWORDS: u32 = 64;

/// Register space shared by host-injected PT `TL_PS` SRV bindings.
pub const TL_PS_PT_SRV_SPACE: u32 = 1;
/// First `space1` SRV register of the single `TL_PS` PT descriptor table.
pub const TL_PS_PT_SRV_BASE: u32 = 244;

/// Reserved `space1` pixel-shader SRV slots (contiguous from `t244` so the
/// `TL_PS` root signature stays a single 1-DWORD descriptor table at 58/64 DW).
pub const SRV_PT_DIRECT_DIFFUSE: u32 = 244;
pub const SRV_PT_DIRECT_SPECULAR: u32 = 245;
pub const SRV_PT_INDIRECT_SPECULAR: u32 = 246;
pub const SRV_PT_SPECULAR_HIT_DISTANCE: u32 = 247;

/// DXGI format codes verified against the host/DXIL bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DxgiFormat {
    /// `DXGI_FORMAT_R16G16B16A16_FLOAT` (10), 8 bytes/pixel.
    R16G16B16A16Float = 10,
    /// `DXGI_FORMAT_R16G16_FLOAT` (34), 4 bytes/pixel.
    R16G16Float = 34,
    /// `DXGI_FORMAT_R32_UINT` (42), 4 bytes/pixel (UAV cast for `R9G9B9E5_SHAREDEXP` = 67).
    R32UintRgb9e5 = 42,
    /// `DXGI_FORMAT_R16_FLOAT` (54), 2 bytes/pixel.
    R16Float = 54,
}

impl DxgiFormat {
    pub const fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::R16G16B16A16Float => 8,
            Self::R16G16Float | Self::R32UintRgb9e5 => 4,
            Self::R16Float => 2,
        }
    }

    pub const fn dxgi_code(self) -> u32 {
        self as u32
    }
}

/// Whether a PT surface stores albedo-demodulated irradiance/throughput or full
/// BRDF-weighted radiance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RadiometricDomain {
    /// Not multiplied by primary surface diffuse albedo; `TL_PS` multiplies by albedo.
    AlbedoDemodulated,
    /// Full outgoing radiance (includes Fresnel + GGX or delta-mirror `F`).
    /// Not demodulated by `EnvBRDFApprox2` / specular albedo.
    Radiance,
    /// Linear ray hit distance from the primary surface to the first specular hit.
    LinearHitDistance,
    /// Screen-space specular motion vector (pixels, previous - current).
    MotionVectorPixels,
    /// World/view-space normal with linear roughness (`1 - gloss`) packed in `.a`.
    NormalsRoughnessPacked,
}

/// Whether a surface is pre-exposure (scene-linear) or multiplied by `expCur.y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExposureDomain {
    /// Scene-linear, pre-exposure (`direct01` convention, and internal `G` / `HybridShift` / `REF2`).
    SceneLinearPreExposure,
    /// Multiplied by the title's `expCur.y` (legacy `G -> pre_h_diff -> H -> t38` convention).
    DisplayScaledExpCurY,
    /// Not a radiometric quantity (hit distance, motion vectors, normals, albedo).
    Unitless,
}

/// Lifecycle state of a reserved PT surface or RR guide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetStatus {
    /// Produced live by the current PT pipeline.
    Active,
    /// Reserved for future PT specular implementation (no pass writes it yet).
    Reserved,
    /// Optional reservation (may remain unbound if hit distance + matrices suffice).
    ReservedOptional,
    /// Reused from the game's rasterized primary G-buffer via `rr::convert`
    /// (independent of the game's native reflection passes).
    PrimaryGBufferConverted,
}

/// One reserved surface in the shared PT direct/specular/RR interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtSurfaceReservation {
    pub name: &'static str,
    /// `t<N>` register in `TL_PS` `space1`, or `None` if host-only (passed straight to RR).
    pub tl_ps_srv_register: Option<u32>,
    pub format: DxgiFormat,
    pub width: u32,
    pub height: u32,
    pub radiometric: RadiometricDomain,
    pub exposure: ExposureDomain,
    pub status: TargetStatus,
    /// Matching NGX Ray Reconstruction parameter name verified in `nvngx_dlssd.dll`, if any.
    pub rr_param: Option<&'static str>,
}

impl PtSurfaceReservation {
    pub const fn byte_size(&self) -> u64 {
        (self.width as u64) * (self.height as u64) * self.format.bytes_per_pixel()
    }
}

/// Canonical shared surface reservations for `direct01` + future PT specular + RR guides.
pub const CANONICAL_PT_SURFACES: [PtSurfaceReservation; 7] = [
    PtSurfaceReservation {
        name: "ptDirectDiffuse",
        tl_ps_srv_register: Some(SRV_PT_DIRECT_DIFFUSE),
        format: DxgiFormat::R16G16B16A16Float,
        width: PT_RENDER_WIDTH,
        height: PT_RENDER_HEIGHT,
        radiometric: RadiometricDomain::AlbedoDemodulated,
        exposure: ExposureDomain::SceneLinearPreExposure,
        status: TargetStatus::Active,
        rr_param: None,
    },
    PtSurfaceReservation {
        name: "ptDirectSpecular",
        tl_ps_srv_register: Some(SRV_PT_DIRECT_SPECULAR),
        format: DxgiFormat::R16G16B16A16Float,
        width: PT_RENDER_WIDTH,
        height: PT_RENDER_HEIGHT,
        radiometric: RadiometricDomain::Radiance,
        exposure: ExposureDomain::SceneLinearPreExposure,
        status: TargetStatus::Active,
        rr_param: None,
    },
    PtSurfaceReservation {
        name: "ptIndirectSpecular",
        tl_ps_srv_register: Some(SRV_PT_INDIRECT_SPECULAR),
        format: DxgiFormat::R16G16B16A16Float,
        width: PT_RENDER_WIDTH,
        height: PT_RENDER_HEIGHT,
        radiometric: RadiometricDomain::Radiance,
        exposure: ExposureDomain::SceneLinearPreExposure,
        status: TargetStatus::Reserved,
        rr_param: None,
    },
    PtSurfaceReservation {
        name: "ptSpecularHitDistance",
        tl_ps_srv_register: Some(SRV_PT_SPECULAR_HIT_DISTANCE),
        format: DxgiFormat::R16Float,
        width: PT_RENDER_WIDTH,
        height: PT_RENDER_HEIGHT,
        radiometric: RadiometricDomain::LinearHitDistance,
        exposure: ExposureDomain::Unitless,
        status: TargetStatus::Reserved,
        rr_param: Some("DLSSD.SpecularHitDistance"),
    },
    PtSurfaceReservation {
        name: "ptSpecularMvec",
        tl_ps_srv_register: None,
        format: DxgiFormat::R16G16Float,
        width: PT_RENDER_WIDTH,
        height: PT_RENDER_HEIGHT,
        radiometric: RadiometricDomain::MotionVectorPixels,
        exposure: ExposureDomain::Unitless,
        status: TargetStatus::ReservedOptional,
        rr_param: Some("GBuffer.SpecularMvec"),
    },
    PtSurfaceReservation {
        name: "rrSpecularAlbedo",
        tl_ps_srv_register: None,
        format: DxgiFormat::R16G16B16A16Float,
        width: PT_RENDER_WIDTH,
        height: PT_RENDER_HEIGHT,
        radiometric: RadiometricDomain::Radiance,
        exposure: ExposureDomain::Unitless,
        status: TargetStatus::PrimaryGBufferConverted,
        rr_param: Some("DLSS.Input.SpecularAlbedo"),
    },
    PtSurfaceReservation {
        name: "rrNormalsRoughness",
        tl_ps_srv_register: None,
        format: DxgiFormat::R16G16B16A16Float,
        width: PT_RENDER_WIDTH,
        height: PT_RENDER_HEIGHT,
        radiometric: RadiometricDomain::NormalsRoughnessPacked,
        exposure: ExposureDomain::Unitless,
        status: TargetStatus::PrimaryGBufferConverted,
        rr_param: Some("GBuffer.Normals"),
    },
];

/// Verified root-signature DWORD budget for a stage affected by PT specular.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootSigBudget {
    pub stage_name: &'static str,
    pub dwords: u32,
    pub limit: u32,
}

impl RootSigBudget {
    pub const fn spare(&self) -> u32 {
        self.limit.saturating_sub(self.dwords)
    }
}

/// Verified root-signature budgets.
///
/// `940c2635` (SSS bounce) is completely full (`64/64 DW`), so PT indirect
/// specular MUST run as a standalone compute pass (`4/64 DW`, matching
/// `PtDirectDi*CS`) rather than adding bindings to `G`. `TL_PS` expands its
/// existing single 1-DWORD descriptor table from `t244..t245` to `t244..t247`
/// (`0` extra DWORDs; stays `58/64 DW`).
pub const CANONICAL_ROOT_SIG_BUDGETS: [RootSigBudget; 5] = [
    RootSigBudget { stage_name: "G_opaque_2dc364df", dwords: 60, limit: D3D12_ROOT_SIG_LIMIT_DWORDS },
    RootSigBudget { stage_name: "G_sss_940c2635", dwords: 64, limit: D3D12_ROOT_SIG_LIMIT_DWORDS },
    RootSigBudget { stage_name: "TL_PS_direct_and_specular", dwords: 58, limit: D3D12_ROOT_SIG_LIMIT_DWORDS },
    RootSigBudget { stage_name: "PtDirectDi_compute", dwords: 4, limit: D3D12_ROOT_SIG_LIMIT_DWORDS },
    RootSigBudget { stage_name: "PtSpecular_compute_reserved", dwords: 4, limit: D3D12_ROOT_SIG_LIMIT_DWORDS },
];

/// Validation failures for the specular interface contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecularContractError {
    ArmBitInReservedRange(u32),
    DuplicateSurfaceName(&'static str),
    DuplicateTlPsSrv(u32),
    NonContiguousTlPsTable { expected: u32, found: u32 },
    SpecularDomainMismatch(&'static str),
    SpecularExposureMismatch(&'static str),
    DiffuseDomainMismatch(&'static str),
    RootSigOverBudget { stage: &'static str, dwords: u32, limit: u32 },
}

/// Validates a specular interface table and root-signature budget list.
pub fn validate_specular_contract(
    arm_bit: u32,
    surfaces: &[PtSurfaceReservation],
    budgets: &[RootSigBudget],
) -> Result<(), SpecularContractError> {
    if arm_bit >= HM_ARGS_REGION_COUNT_SHIFT || ((1u32 << arm_bit) & HM_ARGS_G_ENV_LOW_MASK) != 0 {
        return Err(SpecularContractError::ArmBitInReservedRange(arm_bit));
    }

    let mut seen_names: Vec<&str> = Vec::with_capacity(surfaces.len());
    let mut tl_ps_srvs: Vec<u32> = Vec::new();
    for s in surfaces {
        if seen_names.contains(&s.name) {
            return Err(SpecularContractError::DuplicateSurfaceName(s.name));
        }
        seen_names.push(s.name);
        if let Some(reg) = s.tl_ps_srv_register {
            if tl_ps_srvs.contains(&reg) {
                return Err(SpecularContractError::DuplicateTlPsSrv(reg));
            }
            tl_ps_srvs.push(reg);
        }
        match s.name {
            "ptDirectSpecular" | "ptIndirectSpecular" => {
                if s.radiometric != RadiometricDomain::Radiance {
                    return Err(SpecularContractError::SpecularDomainMismatch(s.name));
                }
                if s.exposure != ExposureDomain::SceneLinearPreExposure {
                    return Err(SpecularContractError::SpecularExposureMismatch(s.name));
                }
            }
            "ptDirectDiffuse" => {
                if s.radiometric != RadiometricDomain::AlbedoDemodulated {
                    return Err(SpecularContractError::DiffuseDomainMismatch(s.name));
                }
            }
            _ => {}
        }
    }

    tl_ps_srvs.sort_unstable();
    for (idx, &reg) in tl_ps_srvs.iter().enumerate() {
        let expected = TL_PS_PT_SRV_BASE + idx as u32;
        if reg != expected {
            return Err(SpecularContractError::NonContiguousTlPsTable { expected, found: reg });
        }
    }

    for b in budgets {
        if b.dwords > b.limit || b.limit > D3D12_ROOT_SIG_LIMIT_DWORDS {
            return Err(SpecularContractError::RootSigOverBudget {
                stage: b.stage_name,
                dwords: b.dwords,
                limit: b.limit,
            });
        }
    }

    Ok(())
}

/// Validates the compiled-in canonical specular interface contract.
pub fn validate_canonical() -> Result<(), SpecularContractError> {
    validate_specular_contract(PT_SPECULAR_ARM_BIT, &CANONICAL_PT_SURFACES, &CANONICAL_ROOT_SIG_BUDGETS)
}
