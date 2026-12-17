//! Opt-in bounded proof only. Bind in the live cb6a command list.
use super::*;

pub(crate) const COUNTERS: u64 = PT_NEAR_BASE + 0x0241_4200;
pub(crate) const READBACK: u64 = 512;
const LAST: u64 = COUNTERS + READBACK + 256 + 256 * 128;
const _: () = assert!(COUNTERS > PT_NEAR_STATS + 0x74 && LAST <= PT_NEAR_BASE + 0x0242_0000);
// Fresh mode fills one aligned 64-byte ticket per dispatched thread.
const FRESH_END: u64 = PT_NEAR_BASE + 0x0242_0000 + 4096 * 64 * 64;
const _: () = assert!(FRESH_END <= super::pt_total_bytes(true, true));
const MAGIC: u32 = 0x3152_504e;

fn fresh_mode() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        if !cfg.material_queue.fresh.is_on() {
            return 0;
        }
        let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE") else {
            return 0;
        };
        let dir = std::path::PathBuf::from(dir);
        if dir.join("pt-native/predict-v1").exists() {
            return 0;
        }
        let marker=std::fs::read(dir.join("pt-native/fresh-v1"));
        if crate::pt_material::split_profile() {
            return if marker.as_deref().ok()==Some(b"fresh-split4-v1".as_slice())
                && crate::pt_material::two_offer_profile() && crate::pt_material::two_offer_quiet()
                && crate::pt_material::retry_requested()
                && cfg.material_queue.split.is_on()
                && cfg.live_window.hidden.is_on()
            {7}else{0};
        }
        match marker.as_deref() {
            Ok(b"fresh-opaque-p0-v1") => 1,
            Ok(b"fresh-balanced-p0-v1") => 2,
            Ok(b"fresh-pan-p0-v1") => 3,
            Ok(b"fresh-need-p0-v1")
                if crate::pt_material::live_profile().is_none()
                    && !crate::pt_material::probe_profile()
                    && !crate::pt_material::reuse_profile()
                    && !crate::pt_material::two_offer_profile() =>
            {
                4
            }
            Ok(b"fresh-reuse4-need-v1") if crate::pt_material::reuse_profile() => 4,
            Ok(b"fresh-two-offer4-v1")
                if crate::pt_material::two_offer_profile() && !crate::pt_material::two_offer_quiet()
                    && !crate::pt_material::transfer_profile()
                    && !crate::pt_material::temporal_offer_profile()
                    && !crate::pt_material::temporal_shade_profile()
                    && !crate::pt_material::strata_profile()
                    && !crate::pt_material::publication_profile()
                    && !crate::pt_material::publication_v2_profile()
                    && !crate::pt_material::publication_v3_profile() => 7,
            Ok(b"fresh-publication4-v3") if crate::pt_material::publication_v3_profile() => 7,
            Ok(b"fresh-publication4-v2") if crate::pt_material::publication_v2_profile() => 7,
            Ok(b"fresh-publication4-v1") if crate::pt_material::publication_profile() => 7,
            Ok(b"fresh-strata4-v1") if crate::pt_material::strata_profile() => 7,
            Ok(b"fresh-temporal-shade4-v1") if crate::pt_material::temporal_shade_profile() => 7,
            Ok(b"fresh-temporal-offer4-v1") if crate::pt_material::temporal_offer_profile() => 7,
            Ok(b"fresh-exact-transfer4-v1") if crate::pt_material::transfer_profile() => 7,
            Ok(b"fresh-two-quiet4-v1") if crate::pt_material::two_offer_quiet() => 7,
            Ok(b"fresh-depth4-need-v1")
                if crate::pt_material::probe_profile() && !crate::pt_material::paired_profile() =>
            {
                6
            }
            Ok(b"fresh-depth4-scene-v1") if crate::pt_material::paired_profile() => 6,
            Ok(b"fresh-live20-need-v1") if crate::pt_material::live_profile().is_some() => 5,
            _ => 0,
        }
    })
}

// Called only after the regular pack and near profile have finished loading.
// The existing 8rq retry shader populates both staging rows in the first tail.
pub(super) fn split_ready()->bool {
    crate::pt_material::split_profile() && fresh_mode()==7 && enabled()
        && crate::pt_material::retry_requested() && two_offer_bytes(true).is_some()
}

pub(crate) fn fresh() -> bool {
    fresh_mode() != 0
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if (!fresh() && !crate::pt::trace())
            || !crate::pt_material::near()
            || !crate::pt_config::get().material_queue.predict.is_on()
        {
            return false;
        }
        let Some(dir) = std::env::var_os("LARP_SHADER_REPLACE") else {
            return false;
        };
        fresh()
            || std::fs::read(std::path::PathBuf::from(dir).join("pt-native/predict-v1"))
                .is_ok_and(|tag| tag == b"predict-cb6a-256-v1")
    })
}

#[path = "pt_predict/policy.rs"]
pub(crate) mod policy;
static ORDERED:std::sync::Mutex<policy::Claims>=std::sync::Mutex::new(policy::Claims::new());

pub(crate) fn ordered_inputs()->bool{
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        cfg.live_window.hidden.is_on()
            && cfg.material_queue.ordered_inputs.is_on()
            && cfg.ray_reconstruction.packet.is_on()
            && cfg.ray_reconstruction.guard.is_on()
            && cfg.material_queue.fresh.is_on()
    })
}
#[derive(Clone,Copy)]
pub(crate) struct OrderedInput{
    serial:u64, source:policy::Input, extra:bool,
}
fn input(gi:policy::Range,header:policy::Range)->policy::Input {
    policy::Input{gi,header,tag:crate::pt::short((gi,header))}
}
pub(crate) fn reserve_input(frame:u64,gi:policy::Range,header:policy::Range)->Option<OrderedInput>{
    let serial=crate::rr::candidate::serial();
    let source=input(gi,header);
    let previous=crate::rr::candidate::previous_input_receipt(serial)
        .map(|(stream,r)|policy::Seal{stream,serial:r.serial,dispatch:r.dispatch,
            issue:r.issue,token:r.token,render:r.render});
    let extra=ORDERED.try_lock().ok()?.push(frame,serial,source,previous)?;
    Some(OrderedInput{serial,source,extra})
}
pub(crate) fn confirm_input(frame:u64,id:OrderedInput){
    // Never carry a claim across an FFX dispatch. An incomplete claim still
    // limits further work but never permits an extra rollover in the witness.
    if crate::rr::candidate::serial()!=id.serial {return;}
    let Ok(mut bank)=ORDERED.try_lock() else{return;};
    bank.confirm(frame,id.serial,id.source);
    drop(bank);
    if id.extra && crate::rr::guide_audit::enabled(){
        tracing::info!(frame,serial=id.serial,source=id.source.tag,"PT_ORDERED capture");
    }
}
pub(crate) fn input_window(frame:u64,gi:policy::Range,header:policy::Range)->Option<policy::Pair>{
    if !ordered_inputs(){return None;}
    let serial=crate::rr::candidate::serial();
    ORDERED.try_lock().ok()?.window(frame,serial,input(gi,header))
}

pub(crate) fn claim(frame: u64) -> bool {
    static LAST_RECORDING: AtomicU64 = AtomicU64::new(0);
    frame > 0
        && LAST_RECORDING
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |prior| {
                (prior < frame).then_some(frame)
            })
            .is_ok()
}

const CAPTURE_B3: [&str; 2] = [
    "dcbba1a4f1aee48a25898e331ecc0ae8d7722ecc9f331df2acecf7a1d2d04441",
    "2b5f0e92e20e224c1da14dafef8ef54d202d033a8b7db9e3a56804924f793549",
];
const CAPTURE_BYTES: [&[u8]; 2] = [
    include_bytes!("pt_fresh_live_capture.dxil"),
    include_bytes!("pt_fresh_live_retry_capture.dxil"),
];
fn capture_bytes(retry: bool) -> Option<&'static [u8]> {
    let i = usize::from(retry);
    (blake3::hash(CAPTURE_BYTES[i]) == blake3::Hash::from_hex(CAPTURE_B3[i]).ok()?)
        .then_some(CAPTURE_BYTES[i])
}

// Hash the two embedded captures without querying either OnceLock.
// This function is also used by pt_material during pack initialization.
pub(crate) fn two_offer_bytes(retry:bool)->Option<&'static [u8]> {
    let (code,expected):(&'static [u8],&str)=if retry {
        (include_bytes!("pt_fresh_two_retry_capture.dxil"),"5a5b6002df2fc3f947f39d4f1104b9984dcf093fcead8fbb1b555202bced794c")
    } else {
        (include_bytes!("pt_fresh_two_capture.dxil"),"19cbf8bf05c1c51bb155e0151fc09321990e304a77c7583d96bac74e9d8cfff8")
    };
    (blake3::hash(code)==blake3::Hash::from_hex(expected).ok()?).then_some(code)
}

#[cfg(test)]
#[test]
fn two_offer_captures_have_distinct_four_word_preimages() {
    let a=two_offer_bytes(false).unwrap();
    let b=two_offer_bytes(true).unwrap();
    assert_ne!(a,b);
    for c in [a,b] {
        assert!(c.starts_with(b"DXBC"));
        assert_ne!(c,include_bytes!("pt_fresh_need_capture.dxil").as_slice());
        assert_ne!(c,include_bytes!("pt_fresh_need_retry_capture.dxil").as_slice());
        assert_ne!(c,probe_bytes().unwrap());
        assert_ne!(c,capture_bytes(false).unwrap());
    }
}

pub(crate) fn probe4() -> bool {
    fresh_mode() == 6
}
fn probe_bytes() -> Option<&'static [u8]> {
    let code = include_bytes!("pt_fresh_depth_capture.dxil");
    let expected =
        blake3::Hash::from_hex("82ea6ca64ceb42072a90d985f51477cd0a4270d8ff6af315bcb0d1cfa4022e8f")
            .ok()?;
    (blake3::hash(code) == expected).then_some(&code[..])
}
#[test]
fn verified_capture_depth_uses_legacy_constants() {
    let code = probe_bytes().unwrap();
    assert!(code.starts_with(b"DXBC"));
    assert_ne!(code, capture_bytes(false).unwrap());
    assert_eq!(capture_args(8, 16, 32, false, None).1, 4);
}

pub(crate) fn live20() -> bool {
    fresh_mode() == 5
}

fn capture_args(
    bias: u32,
    frame: u64,
    source: u32,
    live: bool,
    pose: Option<[u32; 16]>,
) -> ([u32; 20], u32) {
    let mut opts = [0u32; 20];
    opts[..4].copy_from_slice(&[bias, frame as u32, source, MAGIC]);
    if live && let Some(tag) = pose {
        opts[4..].copy_from_slice(&tag);
    }
    (opts, if live { 20 } else { 4 })
}

#[cfg(test)]
mod capture_abi_tests {
    use super::*;
    #[test]
    fn no_live_tag_in_legacy_or_zero_control_and_exact_binary_pairs() {
        assert_ne!(capture_bytes(false).unwrap(), capture_bytes(true).unwrap());
        let (a, n) = capture_args(8, 125, 3, false, Some([42; 16]));
        assert_eq!(n, 4);
        assert_eq!(&a[..4], &[8, 125, 3, MAGIC]);
        assert_eq!(&a[4..], &[0; 16]);
        assert_eq!(capture_args(8, 125, 3, true, None), (a, 20));
        let (b, n) = capture_args(8, 125, 3, true, Some([42; 16]));
        assert_eq!(n, 20);
        assert_eq!(&b[..4], &a[..4]);
        assert_eq!(&b[4..], &[42; 16]);
    }
}

struct Program {
    live: bool,
    retry: Option<&'static str>,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
static PROGRAM: OnceLock<Option<Program>> = OnceLock::new();
pub(crate) fn started_retry()->Option<&'static str>{PROGRAM.get()?.as_ref()?.retry}
fn create() -> Option<Program> {
    let dev = &host()?.device;
    let ranges = [3u32, 5, 6, 8].map(|reg| D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: reg,
        RegisterSpace: 2,
        OffsetInDescriptorsFromTableStart: 0,
    });
    let desc = |kind, reg| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: reg,
                RegisterSpace: 1,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let constants = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 247,
                RegisterSpace: 1,
                Num32BitValues: if live20() { 20 } else { 4 },
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let mut params = vec![
        constants,
        desc(D3D12_ROOT_PARAMETER_TYPE_SRV, 128),
        desc(D3D12_ROOT_PARAMETER_TYPE_CBV, 128),
        desc(D3D12_ROOT_PARAMETER_TYPE_CBV, 130),
        desc(D3D12_ROOT_PARAMETER_TYPE_UAV, 247),
    ];
    for range in &ranges {
        params.push(D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        });
    }
    let root = crate::host::root_signature_from_params(dev, &params).ok()?;
    let live = live20();
    let two_offer=fresh_mode()==7;
    let shader: &[u8] = if two_offer {
        two_offer_bytes(false)?
    } else if probe4() {
        probe_bytes()?
    } else if live {
        capture_bytes(false)?
    } else if fresh_mode() == 4 {
        include_bytes!("pt_fresh_need_capture.dxil")
    } else if fresh_mode() == 3 {
        include_bytes!("pt_fresh_pan_capture.dxil")
    } else if fresh_mode() == 2 {
        include_bytes!("pt_fresh_balanced_capture.dxil")
    } else if fresh() {
        include_bytes!("pt_fresh_capture.dxil")
    } else {
        include_bytes!("pt_predict_capture.dxil")
    };
    // SAFETY: embedded SDK-validated shader and root parameters live through creation.
    let make = |shader: &[u8]| unsafe {
        dev.CreateComputePipelineState::<ID3D12PipelineState>(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: shader.as_ptr().cast(),
                BytecodeLength: shader.len(),
            },
            ..Default::default()
        })
        .ok()
    };
    let mut retry = None;
    if crate::pt_material::retry_requested() {
        if two_offer {
            retry=Some(if crate::pt_material::split_profile() {"pen-8rq-split"}
                else if crate::pt_material::publication_v3_profile() {"pen-8rx3"}
                else if crate::pt_material::publication_v2_profile() {"pen-8rx2"}
                else if crate::pt_material::publication_profile() {"pen-8rx"}
                else if crate::pt_material::strata_profile() {"pen-8rw"}
                else if crate::pt_material::temporal_shade_profile() {"pen-8rv"}
                else if crate::pt_material::temporal_offer_profile() {"pen-8ru"}
                else if crate::pt_material::transfer_profile() {"pen-8rt"}
                else if crate::pt_material::two_offer_quiet() {"pen-8r"} else {"pen-8n"});
        } else if fresh_mode() == 4 || live {
            retry = crate::pt_material::retry_profile();
        }
        if retry.is_none() {
            tracing::warn!(
                "PT_RETRY unavailable for this mode or manifest, using original capture"
            );
        }
    }
    let pso = if retry.is_some() {
        if let Some(p) = make(if two_offer {
            two_offer_bytes(true)?
        } else if live {
            capture_bytes(true)?
        } else {
            include_bytes!("pt_fresh_need_retry_capture.dxil")
        }) {
            p
        } else {
            if crate::pt_material::split_profile() {
                tracing::warn!("PT_SPLIT requires the verified CaptureRetry PSO");
                return None;
            }
            tracing::warn!("PT_RETRY PSO rejected, using original capture");
            retry = None;
            make(shader)?
        }
    } else {
        make(shader)?
    };
    if two_offer {
        tracing::info!(?retry,"PT_TWO_OFFER Capture ready");
    }
    if crate::pt_material::reuse_profile() {
        tracing::info!("PT_REUSE Need Capture ready");
    }
    if probe4() {
        tracing::info!("PT_PASS depth Capture ready");
    }
    if live {
        tracing::info!(profile=?crate::pt_material::live_profile(),?retry,"PT_LIVE Capture PSO ready");
    }
    Some(Program {
        root,
        pso,
        retry,
        live,
    })
}

pub(crate) fn capture(
    list: &HostList,
    frame: u64,
    source: u32,
    camera: (u64, u32),
    main: u64,
    view: u64,
    tables: [u64; 4],
) -> Option<()> {
    let (raw, bias) = camera;
    if !enabled()
        || source == 0
        || frame == 0
        || bias > 12
        || bias % 4 != 0
        || raw % 16 != 0
        || main % 256 != 0
        || view % 256 != 0
        || tables.contains(&0)
    {
        return None;
    }
    let zero = crate::shadow::zeros().unwrap_or(0);
    if [raw, main, view]
        .iter()
        .any(|&addr| addr == 0 || addr == zero)
    {
        return None;
    }
    let program = PROGRAM.get_or_init(create).as_ref()?;
    let cache = made()?.material.as_ref()?;
    // SAFETY: the cache is retained by the renderer and the open list.
    let layout = unsafe { cache.resource.GetDesc() };
    let required = if fresh() { FRESH_END } else { LAST };
    if layout.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || layout.Width < required
        || cache.gpu == 0
        || cache.gpu.checked_add(required).is_none()
    {
        return None;
    }
    let gpu = pt_material_barrier(list)?;
    if gpu != cache.gpu {
        return None;
    }
    list.note_gpu_work();
    crate::rr::candidate::early::before_predict(frame, source);
    if crate::rr::early_view::enabled()
        && let Some(offer) = crate::rr::early_view::predict()
    {
        let row =
            crate::dlssfg::pt_viewport().and_then(|c| crate::rr::early_view::encode(c, offer));
        if crate::rr::candidate::early::enabled() && (3008..=3272).contains(&frame) {
            tracing::info!(
                serial = offer.key.serial,
                frame,
                source,
                ?row,
                "PT_PREDICT live axes"
            );
        }
    }
    let (opts, count) = capture_args(bias, frame, source, program.live, None);
    // SAFETY: all inputs are on this same list, after cb6a, using its active
    // descriptor heap. The caller restores the next guest compute binding.
    unsafe {
        let cmd = &list.list;
        if crate::cardzones::times() { crate::cardzones::own(list,"PT: Receiver capture"); }
        cmd.SetComputeRootSignature(&program.root);
        cmd.SetPipelineState(&program.pso);
        cmd.SetComputeRoot32BitConstants(0, count, opts.as_ptr().cast(), 0);
        cmd.SetComputeRootShaderResourceView(1, raw);
        cmd.SetComputeRootConstantBufferView(2, main);
        cmd.SetComputeRootConstantBufferView(3, view);
        cmd.SetComputeRootUnorderedAccessView(4, gpu);
        for (i, ptr) in tables.into_iter().enumerate() {
            cmd.SetComputeRootDescriptorTable(5 + i as u32, D3D12_GPU_DESCRIPTOR_HANDLE { ptr });
        }
        cmd.Dispatch(if fresh() { 4096 } else { 1 }, 1, 1);
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
    }
    if crate::cardzones::times() { crate::cardzones::own(list,"PT: After capture"); }
    if let Some(profile) = program.retry {
        static RECORDED: OnceLock<()> = OnceLock::new();
        RECORDED.get_or_init(|| {
            tracing::info!(profile, frame, "PT_RETRY Capture recorded");
        });
    }
    Some(())
}
