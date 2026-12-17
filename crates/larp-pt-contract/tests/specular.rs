//! Unit tests guarding the reserved PT specular interface contract,
//! `hmArgs.y` bit bounds, `space1` SRV contiguity, radiometric convention,
//! and D3D12 root-signature DWORD budgets.

use larp_pt_contract::error::FeatureBitError;
use larp_pt_contract::layout::{
    self, FeatureBitRegistry, HM_ARGS_FREE_FEATURE_BITS_MASK, HM_ARGS_G_ENV_LOW_MASK,
    HM_ARGS_REGION_COUNT_MASK, HM_ARGS_REGION_COUNT_SHIFT, PT_SPECULAR_ARM_BIT,
};
use larp_pt_contract::specular::{
    self, CANONICAL_PT_SURFACES, CANONICAL_ROOT_SIG_BUDGETS, DxgiFormat, ExposureDomain,
    RadiometricDomain, RootSigBudget, SpecularContractError, TargetStatus,
};

#[test]
fn canonical_specular_contract_validates() {
    assert_eq!(specular::validate_canonical(), Ok(()));
    assert_eq!(PT_SPECULAR_ARM_BIT, 10);
    assert!(PT_SPECULAR_ARM_BIT < HM_ARGS_REGION_COUNT_SHIFT);
    assert_eq!((1u32 << PT_SPECULAR_ARM_BIT) & HM_ARGS_G_ENV_LOW_MASK, 0);
    assert_eq!((1u32 << PT_SPECULAR_ARM_BIT) & HM_ARGS_REGION_COUNT_MASK, 0);
    // Low bits (0..=6) + free (7..=9) + PT bits (10..=15) + region count (16..=31) partition all 32 bits.
    let low_pt_mask = 0xFC00_u32;
    assert_eq!(HM_ARGS_G_ENV_LOW_MASK | HM_ARGS_FREE_FEATURE_BITS_MASK | low_pt_mask | HM_ARGS_REGION_COUNT_MASK, u32::MAX);
}

#[test]
fn register_hm_args_rejects_region_count_and_low_env_bits() {
    let mut reg = FeatureBitRegistry::new();
    for bit in 0..=6 {
        assert!(
            matches!(reg.register_hm_args("BAD_LOW", bit), Err(FeatureBitError::ReservedBit { bit: b, .. }) if b == bit),
            "bit {bit}"
        );
    }
    for bit in 16..=31 {
        assert!(
            matches!(reg.register_hm_args("BAD_HIGH", bit), Err(FeatureBitError::ReservedBit { bit: b, .. }) if b == bit),
            "bit {bit}"
        );
    }
    // Pre-existing DIRECT_CHAR_ONLY_LIGHTS_BIT (16) is explicitly known to overlap the region-count field.
    assert_ne!((1u32 << layout::DIRECT_CHAR_ONLY_LIGHTS_BIT) & HM_ARGS_REGION_COUNT_MASK, 0);

    // Free bits 7..=9 and 10..=15 are accepted.
    reg.register_hm_args("PT_SPECULAR_ARM", PT_SPECULAR_ARM_BIT).unwrap();
    reg.register_hm_args("FUTURE_A", 7).unwrap();
    reg.register_hm_args("FUTURE_B", 8).unwrap();
    reg.register_hm_args("FUTURE_C", 9).unwrap();
}

#[test]
fn surface_sizes_formats_and_radiometric_domains_match_spec() {
    let by_name = |name: &str| CANONICAL_PT_SURFACES.iter().find(|s| s.name == name).unwrap();

    let dd = by_name("ptDirectDiffuse");
    let ds = by_name("ptDirectSpecular");
    let is = by_name("ptIndirectSpecular");
    let hd = by_name("ptSpecularHitDistance");
    let mv = by_name("ptSpecularMvec");

    assert_eq!((dd.tl_ps_srv_register, dd.format, dd.byte_size()), (Some(244), DxgiFormat::R16G16B16A16Float, 16_711_680));
    assert_eq!((ds.tl_ps_srv_register, ds.format, ds.byte_size()), (Some(245), DxgiFormat::R16G16B16A16Float, 16_711_680));
    assert_eq!((is.tl_ps_srv_register, is.format, is.byte_size()), (Some(246), DxgiFormat::R16G16B16A16Float, 16_711_680));
    assert_eq!((hd.tl_ps_srv_register, hd.format, hd.byte_size()), (Some(247), DxgiFormat::R16Float, 4_177_920));
    assert_eq!((mv.tl_ps_srv_register, mv.format, mv.byte_size()), (None, DxgiFormat::R16G16Float, 8_355_840));

    // Separate targets for diffuse vs specular, shared radiance + pre-exposure convention for specular.
    assert_ne!(dd.tl_ps_srv_register, ds.tl_ps_srv_register);
    assert_ne!(dd.tl_ps_srv_register, is.tl_ps_srv_register);
    assert_eq!(ds.radiometric, RadiometricDomain::Radiance);
    assert_eq!(is.radiometric, RadiometricDomain::Radiance);
    assert_eq!(ds.exposure, ExposureDomain::SceneLinearPreExposure);
    assert_eq!(is.exposure, ExposureDomain::SceneLinearPreExposure);
    assert_eq!(dd.radiometric, RadiometricDomain::AlbedoDemodulated);

    // RR primary G-buffer guides remain independent of native reflection passes.
    assert_eq!(by_name("rrSpecularAlbedo").status, TargetStatus::PrimaryGBufferConverted);
    assert_eq!(by_name("rrNormalsRoughness").status, TargetStatus::PrimaryGBufferConverted);
    assert_eq!(hd.rr_param, Some("DLSSD.SpecularHitDistance"));
    assert_eq!(mv.rr_param, Some("GBuffer.SpecularMvec"));
}

#[test]
fn validator_rejects_collisions_gaps_domain_drift_and_overbudget() {
    // Arm bit >= 16 rejected.
    assert_eq!(
        specular::validate_specular_contract(16, &CANONICAL_PT_SURFACES, &CANONICAL_ROOT_SIG_BUDGETS),
        Err(SpecularContractError::ArmBitInReservedRange(16))
    );
    // Duplicate TL_PS SRV slot rejected.
    let mut dup = CANONICAL_PT_SURFACES;
    dup[2].tl_ps_srv_register = Some(245);
    assert_eq!(
        specular::validate_specular_contract(PT_SPECULAR_ARM_BIT, &dup, &CANONICAL_ROOT_SIG_BUDGETS),
        Err(SpecularContractError::DuplicateTlPsSrv(245))
    );
    // Non-contiguous TL_PS SRV slot (would require a second root descriptor table) rejected.
    let mut gap = CANONICAL_PT_SURFACES;
    gap[2].tl_ps_srv_register = Some(248);
    assert_eq!(
        specular::validate_specular_contract(PT_SPECULAR_ARM_BIT, &gap, &CANONICAL_ROOT_SIG_BUDGETS),
        Err(SpecularContractError::NonContiguousTlPsTable { expected: 246, found: 247 })
    );
    // Mismatched specular radiometric/exposure domain rejected.
    let mut bad_dom = CANONICAL_PT_SURFACES;
    bad_dom[2].radiometric = RadiometricDomain::AlbedoDemodulated;
    assert_eq!(
        specular::validate_specular_contract(PT_SPECULAR_ARM_BIT, &bad_dom, &CANONICAL_ROOT_SIG_BUDGETS),
        Err(SpecularContractError::SpecularDomainMismatch("ptIndirectSpecular"))
    );
    let mut bad_exp = CANONICAL_PT_SURFACES;
    bad_exp[2].exposure = ExposureDomain::DisplayScaledExpCurY;
    assert_eq!(
        specular::validate_specular_contract(PT_SPECULAR_ARM_BIT, &bad_exp, &CANONICAL_ROOT_SIG_BUDGETS),
        Err(SpecularContractError::SpecularExposureMismatch("ptIndirectSpecular"))
    );
    // Root signature over 64 DW rejected (940c2635 has 0 spare DWORDs).
    let g_sss = CANONICAL_ROOT_SIG_BUDGETS.iter().find(|b| b.stage_name == "G_sss_940c2635").unwrap();
    assert_eq!(g_sss.spare(), 0);
    let over = [RootSigBudget { stage_name: "G_sss_940c2635", dwords: 65, limit: 64 }];
    assert_eq!(
        specular::validate_specular_contract(PT_SPECULAR_ARM_BIT, &CANONICAL_PT_SURFACES, &over),
        Err(SpecularContractError::RootSigOverBudget { stage: "G_sss_940c2635", dwords: 65, limit: 64 })
    );
}
