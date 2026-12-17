//! Private near-hit replay queue. Prepare once after the matching f22a
//! witness, before the first material PSO. The caller restores its guest
//! pipeline, all compute arguments and any cached root bindings afterwards.
//! No CPU wait or readback is used to decide which rays are dispatched.
use super::*;

const TAIL: u64 = 0x0d60_0600;
const BYTES: u64 = 0x0352_0000;
const CAP: u32 = 1 << 18;
const GROUPS: u32 = CAP / 64;
const ROWS: u32 = 1 << 14;
const BINS: u32 = 1024;
const STRIDE: u32 = 16;
const ARG_BYTES: u64 = (BINS * STRIDE) as u64;
const _: () = assert!(TAIL + BYTES == 0x10b2_0600 && ARG_BYTES == 0x4000 && GROUPS == 4096);


const SECOND: u64 = TAIL + BYTES;
pub(super) const SPLIT_BYTES: u64 = SECOND + BYTES;
const _: () = assert!(TAIL == PT_NEAR_BASE && SECOND == 0x10b2_0600 &&
    SPLIT_BYTES == 0x1404_0600 && SPLIT_BYTES < u32::MAX as u64 && STRIDE == 16);
const _: () = assert!(
    TAIL == larp_pt_contract::layout::NEAR_BASE
        && BYTES == larp_pt_contract::layout::NEAR_QUEUE_BYTES
        && SECOND == larp_pt_contract::layout::NEAR_TOTAL_BYTES
        && SPLIT_BYTES == larp_pt_contract::layout::SPLIT_BYTES
);

// An invalid request can only disable material access. It must not bind a
// split Gather to the shorter allocation, even on a driver/PSO failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn allocation(replay:bool, near:bool, split:bool, requested:bool, hidden:bool, sharc:bool, sharc_v2:bool, hybrid_shift_v2:bool)->Option<u64>{
    if requested!=split || (split && !(replay && near && hidden)) || (sharc && !split) || (sharc_v2 && !sharc) || (hybrid_shift_v2 && !sharc_v2) {return None;}
    Some(if hybrid_shift_v2 {larp_pt_contract::layout::HS_END} else if sharc_v2 {super::pt_sharc::SHARC_V2_TOTAL_BYTES} else if sharc {super::pt_sharc::SHARC_TOTAL_BYTES} else if split {SPLIT_BYTES} else {super::pt_total_bytes(replay,near)})
}

fn argument_bytes(split:bool)->u64 {if split {ARG_BYTES*2}else{ARG_BYTES}}

fn range_ok(gpu:u64, bytes:u64, split:bool, sharc:bool, sharc_v2:bool, hybrid_shift_v2:bool)->bool {
    let expected = if hybrid_shift_v2 {
        larp_pt_contract::layout::HS_END
    } else if sharc_v2 {
        super::pt_sharc::SHARC_V2_TOTAL_BYTES
    } else if sharc {
        super::pt_sharc::SHARC_TOTAL_BYTES
    } else if split {
        SPLIT_BYTES
    } else {
        SECOND
    };
    gpu!=0 && gpu.is_multiple_of(16) && (!sharc || split) && (!sharc_v2 || sharc) && (!hybrid_shift_v2 || sharc_v2) && bytes==expected
        && gpu.checked_add(bytes).is_some()
}

// Validate both offsets before issuing either command. Row 1023 is reserved.
fn commands(bin:u32,gpu:u64,bytes:u64,split:bool,sharc:bool,sharc_v2:bool,hybrid_shift_v2:bool)->Option<(u64,Option<(u64,u64)>)> {
    if bin>=BINS-1 || !range_ok(gpu,bytes,split,sharc,sharc_v2,hybrid_shift_v2) {return None;}
    let first=u64::from(bin)*u64::from(STRIDE);
    let b=if split {Some((gpu.checked_add(SECOND)?,first+ARG_BYTES))} else {None};
    Some((first,b))
}

pub(crate) fn split_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_split.dxil")
}

fn split_code()->Option<&'static [u8]> {
    let code:&[u8]=split_raw_bytes();
    let hash=blake3::Hash::from_hex("1386fcabe0cb6275c7ec985284e555e0913049bc9cb6d7a312a5fa78093662d0").ok()?;
    (code.len()==7408 && code.starts_with(b"DXBC") && blake3::hash(code)==hash).then_some(code)
}

// The sealed pack authorizes the helper. The process controls must agree,
// and may never select any helper for an unrelated or shorter allocation.
fn replay_choice(name:Option<&str>, request:Option<&str>, split:bool, hidden:bool,
                 exact:bool, conflict:bool) -> Option<Option<bool>> {
    if !split || !hidden || !exact || conflict {return None;}
    match (name,request) {
        (None,Some("split"|"splitmeter"|"splitshare"|"splitzcamera"|"splitzwitness"|"splitzmeter"|"splitwmeter"|"splitwquiet"))=>Some(None),
        (Some("splitreplay"),Some("splitreplay"))=>Some(Some(false)),
        (Some("splitreplaymeter"),Some("splitreplaymeter"))=>Some(Some(true)),
        (Some("splitreplayw"),Some("splitreplayw"))=>Some(Some(false)),
        (Some("splitreplaywsharc"),Some("splitreplaywsharc"))=>Some(Some(false)),
        (Some("splitreplaywsharcmeter"),Some("splitreplaywsharcmeter"))=>Some(Some(true)),
        (Some("splitreplaywemissive"),Some("splitreplaywemissive"))=>Some(Some(false)),
        (Some("splitreplaywemissivemeter"),Some("splitreplaywemissivemeter"))=>Some(Some(true)),
        (Some("splitreplaywemissivenee"),Some("splitreplaywemissivenee"))=>Some(Some(false)),
        (Some("splitreplaywemissiveneemeter"),Some("splitreplaywemissiveneemeter"))=>Some(Some(true)),
        (Some("splitreplaywemissiveneeintfix"),Some("splitreplaywemissiveneeintfix"))=>Some(Some(false)),
        (Some("splitreplaywemissivev3intfix"),Some("splitreplaywemissivev3intfix"))=>Some(Some(false)),
        (Some("splitreplaywemissivev3intfix2"),Some("splitreplaywemissivev3intfix2"))=>Some(Some(false)),
        (Some("splitreplaywemissivev3hs2"),Some("splitreplaywemissivev3hs2"))=>Some(Some(false)),
        _=>None,
    }
}
fn replay_mode()->Option<Option<bool>> {
    let cfg = crate::pt_config::get();
    let mq = &cfg.material_queue;
    let request = mq.second?.name();
    let exact = mq.exact_replay.is_on()
        && mq.retry.is_on()
        && cfg.ray_reconstruction.guard.is_on()
        && mq.two_offer.is_on();
    let conflict = mq.early_private.is_present()
        || mq.publication.is_present()
        || mq.recover_materials.is_present()
        || mq.temporal_offer.is_present()
        || mq.temporal_shade.is_present()
        || mq.transfer.is_present();
    replay_choice(
        crate::pt_material::split_replay_profile(),
        Some(request),
        mq.split.is_on() && crate::pt_material::split_profile(),
        cfg.live_window.hidden.is_on(),
        exact,
        conflict,
    )
}

pub(crate) fn replay_raw_bytes(meter: bool) -> &'static [u8] {
    if meter {
        include_bytes!("pt_split_replay_meter.dxil")
    } else {
        include_bytes!("pt_split_replay.dxil")
    }
}

fn replay_code(meter:bool)->Option<&'static [u8]> {
    let (data,n,expected):(&'static [u8],usize,&str)=if meter {
        (replay_raw_bytes(true),14344,"9428652ef79f113d22d6f13602760f5eb6527893854f803f18ff046942b8fa0f")
    } else {
        (replay_raw_bytes(false),13596,"86c271716ec71c0827baefe8ce9ca8a9310006e403d886f05cfd3a213b47e284")
    };
    (data.len()==n && data.starts_with(b"DXBC") &&
        blake3::hash(data)==blake3::Hash::from_hex(expected).ok()?).then_some(data)
}
#[cfg(test)]
#[test]
fn replay_only_on_fully_verified_split() {
    for name in ["split","splitmeter","splitshare","splitzcamera","splitzwitness","splitzmeter","splitwmeter","splitwquiet"] {
        assert_eq!(replay_choice(None,Some(name),true,true,true,false),Some(None));
    }
    for (s,meter) in [
        ("splitreplay",false),
        ("splitreplaymeter",true),
        ("splitreplayw",false),
        ("splitreplaywsharc",false),
        ("splitreplaywsharcmeter",true),
        ("splitreplaywemissive",false),
        ("splitreplaywemissivemeter",true),
        ("splitreplaywemissivenee",false),
        ("splitreplaywemissiveneemeter",true),
        ("splitreplaywemissiveneeintfix",false),
        ("splitreplaywemissivev3intfix",false),
        ("splitreplaywemissivev3intfix2",false),
        ("splitreplaywemissivev3hs2",false),
    ] {
        let k=Some(s);
        assert_eq!(replay_choice(k,k,true,true,true,false),Some(Some(meter)));
        assert_eq!(replay_choice(k,k,false,true,true,false),None);
        assert_eq!(replay_choice(k,k,true,false,true,false),None);
        assert_eq!(replay_choice(k,k,true,true,false,false),None);
        assert_eq!(replay_choice(k,k,true,true,true,true),None);
        assert_eq!(replay_choice(k,None,true,true,true,false),None);
        assert_eq!(replay_choice(None,k,true,true,true,false),None);
        for other in ["split","splitshare","splitmeter","receipt","splitreplay","splitreplaymeter","splitreplayw","splitreplaywsharc","splitreplaywsharcmeter","splitreplaywemissive","splitreplaywemissivemeter","splitreplaywemissivenee","splitreplaywemissiveneemeter","splitreplaywemissiveneeintfix","splitreplaywemissivev3intfix","splitreplaywemissivev3hs2","splitzcamera","splitzwitness","splitzmeter","splitwmeter","splitwquiet"] {
            if other!=s {assert_eq!(replay_choice(k,Some(other),true,true,true,false),None);}
        }
        assert!(replay_code(meter).is_some());
    }
    assert!(!range_ok(0x1000,SECOND,true,false,false,false));
    assert!(!range_ok(0x1000,SPLIT_BYTES-1,true,false,false,false));
    assert!(range_ok(0x1000,SPLIT_BYTES,true,false,false,false));
    assert!(!range_ok(0x1000,SPLIT_BYTES,true,true,false,false));
    assert!(range_ok(0x1000,super::pt_sharc::SHARC_TOTAL_BYTES,true,true,false,false));
    assert!(!range_ok(0x1000,super::pt_sharc::SHARC_TOTAL_BYTES,false,true,false,false));
    assert!(range_ok(0x1000,super::pt_sharc::SHARC_V2_TOTAL_BYTES,true,true,true,false));
    assert!(!range_ok(0x1000,super::pt_sharc::SHARC_V2_TOTAL_BYTES,true,false,true,false));
    assert!(!range_ok(0x1000,super::pt_sharc::SHARC_TOTAL_BYTES,true,true,true,false));
    assert!(range_ok(0x1000,larp_pt_contract::layout::HS_END,true,true,true,true));
    assert!(!range_ok(0x1000,larp_pt_contract::layout::HS_END,true,true,false,true));
    assert!(!range_ok(0x1000,super::pt_sharc::SHARC_V2_TOTAL_BYTES,true,true,true,true));
    assert_eq!(allocation(true,true,true,true,true,false,false,false),Some(SPLIT_BYTES));
    assert_eq!(allocation(true,true,true,true,true,true,false,false),Some(super::pt_sharc::SHARC_TOTAL_BYTES));
    assert_eq!(allocation(true,true,true,true,true,true,true,false),Some(super::pt_sharc::SHARC_V2_TOTAL_BYTES));
    assert_eq!(allocation(true,true,true,true,true,true,true,true),Some(larp_pt_contract::layout::HS_END));
    assert_eq!(allocation(true,true,true,true,true,true,false,true),None);
    assert_eq!(allocation(true,true,true,true,true,false,true,false),None);
    assert_eq!(allocation(true,true,false,false,true,true,false,false),None);
}

struct Helpers {
    root: ID3D12RootSignature,
    clear: ID3D12PipelineState,
    drop_pending: ID3D12PipelineState,
    revalidate: ID3D12PipelineState,
    classify: ID3D12PipelineState,
    temporal: Option<ID3D12PipelineState>,
    split: Option<ID3D12PipelineState>,
    split_replay: Option<(bool,ID3D12PipelineState)>,
    signature: ID3D12CommandSignature,
    args: ID3D12Resource,
}

static HELPERS: OnceLock<Option<Helpers>> = OnceLock::new();

fn root(device: &ID3D12Device) -> Option<ID3D12RootSignature> {
    let constants = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 247,
                RegisterSpace: 1,
                Num32BitValues: 4,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let view = |kind, reg| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: reg,
                RegisterSpace: 1,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    crate::host::root_signature_from_params(
        device,
        &[
            constants,
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, 246),
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, 249),
            view(D3D12_ROOT_PARAMETER_TYPE_UAV, 247),
        ],
    )
    .ok()
}

fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    key: &'static str,
) -> Option<ID3D12PipelineState> {
    let dxil = crate::pt_material::near_kernel(key)?;
    pipeline_bytes(device,root,key,dxil)
}
fn pipeline_bytes(device:&ID3D12Device,root:&ID3D12RootSignature,key:&'static str,dxil:&[u8])
    -> Option<ID3D12PipelineState> {
    if !dxil.starts_with(b"DXBC") || dxil.len() < 32 {
        return None;
    }
    // SAFETY: the borrowed root survives creation and ownership stays
    // with Helpers. The pack provides immutable checked shader bytes.
    let created = unsafe {
        device.CreateComputePipelineState::<ID3D12PipelineState>(
            &D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            },
        )
    };
    match created {
        Ok(pso) => Some(pso),
        Err(error) => {
            tracing::warn!(key, %error, "PT_NEAR helper pipeline unavailable");
            None
        }
    }
}

// Use a dedicated indirect-argument resource. Rebinding the material cache
// as both INDIRECT_ARGUMENT and an active UAV would be an invalid state.
fn argument_buffer(device: &ID3D12Device,split:bool) -> Option<ID3D12Resource> {
    let size=argument_bytes(split);
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a fresh committed buffer, no suballocation or shared alias.
    // The first valid prepare completely fills it before it is consumed.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                None,
                &mut buffer,
            )
            .ok()?;
    }
    let buffer = buffer?;
    crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &buffer);
    crate::host::note_buffer("PT near replay indirect", &buffer, size);
    crate::host::name(&buffer, || "PT near replay indirect".into());
    Some(buffer)
}

fn create(device:&ID3D12Device,split_code:Option<&[u8]>,replay:Option<bool>) -> Option<Helpers> {
    let root = root(device)?;
    let clear = pipeline(device, &root, "Clear")?;
    let drop_pending = pipeline(device, &root, "DropPending")?;
    let revalidate = pipeline(device, &root, "Revalidate")?;
    let classify = pipeline(device, &root, "Classify")?;
    let temporal = if crate::pt_material::temporal_offer_profile()
        || crate::pt_material::temporal_shade_profile()
        || crate::pt_material::publication_profile()
        || crate::pt_material::publication_v2_profile()
        || crate::pt_material::publication_v3_profile()
    {
        Some(pipeline(device, &root, "Temporal")?)
    } else {
        None
    };
    let split=if let Some(code)=split_code {
        if temporal.is_some(){return None;}
        Some(pipeline_bytes(device,&root,"Split",code)?)
    } else {None};
    let split_replay=if let Some(meter)=replay {
        if split.is_none() || temporal.is_some(){return None;}
        let pso=pipeline_bytes(device,&root,"SplitReplay",replay_code(meter)?)?;
        Some((meter,pso))
    } else {None};
    let arg = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: STRIDE,
        NumArgumentDescs: 1,
        pArgumentDescs: &arg,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: the argument is live for creation. A dispatch without
    // root arguments does not require a command-signature root binding.
    unsafe {
        device
            .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut signature)
            .ok()?
    };
    Some(Helpers {
        root,
        clear,
        drop_pending,
        revalidate,
        classify,
        temporal,
        split,
        split_replay,
        signature: signature?,
        args: argument_buffer(device,split_code.is_some())?,
    })
}


// Called only from initial material allocation after pack(), near() and
// CaptureRetry checks are complete. Never ask the RT singleton to build
// itself here. The ordinary profile keeps its existing lazy helper path.
pub(super) fn prepare_split(device:&ID3D12Device)->bool {
    // These are exactly the four 8rq first-phase queue programs. Do not
    // silently combine a different classifier with the fixed 334 P bodies.
    for (name,expected) in [
        ("Clear","d5ee0331abbeec41ce11ca1c61c06ebe6760519d6361d9e74e3a677a58b8cfd1"),
        ("DropPending","29d7ef85deaf24a2449ad918ad3a66c7091f6e2c61483c1125045004a97614d4"),
        ("Revalidate","f7789f7ac14c8de4235f417d2f64b5623532cbb89fbb406342e6e5b2b5989508"),
        ("Classify","4038f2e705ce9e75f021ab6fb3d6b4675dbbcec6fd120ce6ad6dda77a572158a"),
    ] {
        let Some(code)=crate::pt_material::near_kernel(name) else{return false;};
        if blake3::Hash::from_hex(expected).ok()!=Some(blake3::hash(code)) {return false;}
    }
    if crate::pt_material::near_kernel("Temporal").is_some(){return false;}
    let Some(code)=split_code() else{return false;};
    let Some(replay)=replay_mode() else{return false;};
    let ok=HELPERS.get_or_init(||create(device,Some(code),replay)).as_ref()
        .is_some_and(|h|h.split.is_some() && h.temporal.is_none() &&
             h.split_replay.as_ref().map(|x|x.0)==replay);
    if ok && let Some(meter)=replay {
        tracing::info!(meter,"PT_SPLIT_REPLAY helper ready");
    }
    ok
}

fn valid_inputs(near: u64, table: u64, records: u32, bias: u32, epoch: u32) -> bool {
    near != 0
        && near.is_multiple_of(256)
        && table != 0
        && table.is_multiple_of(16)
        && (1..=ROWS).contains(&records)
        && bias < 4
        && (1..0x8000_0000).contains(&epoch)
        && table
            .checked_add(u64::from(records) * 116 + u64::from(bias) * 4)
            .is_some()
}

/// The caller has retained the current nonempty near AS and the record
/// table in shader-readable state. Table is its 16-byte-aligned GPU base;
/// bias is the first record's offset in dwords, and records is the checked
/// count of complete 116-byte elements. Epoch is the exact f22a token.
/// All fallible setup precedes any pipeline or root-signature change.
pub(crate) fn prepare(
    list: &HostList,
    near: u64,
    table: u64,
    records: u32,
    bias: u32,
    epoch: u32,
) -> bool {
    if !crate::pt_material::near()
        || !valid_inputs(near, table, records, bias, epoch)
        || !pt_nonempty(near)
    {
        return false;
    }
    let Some(cache) = made().and_then(|ready| ready.material.as_ref()) else {
        return false;
    };
    // SAFETY: the material cache owns this buffer for the host lifetime.
    let desc = unsafe { cache.resource.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || desc.Width < cache.bytes
        || !range_ok(cache.gpu,cache.bytes,cache.split,cache.sharc,cache.sharc_v2,cache.hybrid_shift_v2)
    {
        return false;
    }
    let Some(work) = HELPERS
        .get_or_init(|| {
            // A split cache is published only after the helpers are ready.
            if cache.split {return None;}
            let h = create(&host()?.device,None,None);
            if h.is_none() {
                tracing::warn!("PT_NEAR disabled because a helper is missing");
            }
            h
        })
        .as_ref()
    else {
        return false;
    };
    if work.split.is_some()!=cache.split || (cache.split && work.temporal.is_some()) {return false;}
    let expected_split_bytes = if cache.hybrid_shift_v2 {
        larp_pt_contract::layout::HS_END
    } else if cache.sharc_v2 {
        super::pt_sharc::SHARC_V2_TOTAL_BYTES
    } else if cache.sharc {
        super::pt_sharc::SHARC_TOTAL_BYTES
    } else {
        SPLIT_BYTES
    };
    if work.split_replay.is_some() &&
        (!cache.split || cache.bytes!=expected_split_bytes || desc.Width<expected_split_bytes ||
         work.split.is_none() || work.temporal.is_some()) {return false;}
    let tail = cache.gpu + TAIL;
    let words = [CAP, bias, records, epoch];
    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&cache.resource);
    list.keep(&work.args);
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let indirect = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let dst = D3D12_RESOURCE_STATE_COPY_DEST;
    // SAFETY: the verified cache tail has room for every fixed-size view.
    // Captured W -> Clear -> Revalidate -> Classify are separated by UAV
    // barriers on this one backing resource. The host orders RT lists
    // across queues. AS build ordering is supplied by the witness caller.
    unsafe {
        let cmd = &list.list;
        cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        cmd.SetComputeRootSignature(&work.root);
        cmd.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
        cmd.SetComputeRootShaderResourceView(1, table);
        cmd.SetComputeRootShaderResourceView(2, near);
        cmd.SetComputeRootUnorderedAccessView(3, tail);
        // On a discontinuity the shader consumes/clears stale pending
        // claims while suppressing ray queries by its GPU epoch check.
        if epoch == 1 {
            cmd.SetPipelineState(&work.drop_pending);
            cmd.Dispatch(GROUPS, 1, 1);
            cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
        }
        if let Some(split)=&work.split {
            // W and Capture own A. Snapshot the unmodified B staging rows,
            // pre-clear camera pair and previous SSS bank before either
            // Clear consumes the camera or A overwrites its hit slots.
            if epoch==1 {
                cmd.SetComputeRootUnorderedAccessView(3,tail+BYTES);
                cmd.SetPipelineState(&work.drop_pending);
                cmd.Dispatch(GROUPS,1,1);
                cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
                cmd.SetComputeRootUnorderedAccessView(3,tail);
            }
            if crate::cardzones::times() {crate::cardzones::own(list,"PT: Split offers");}
            cmd.SetPipelineState(split);
            cmd.Dispatch(GROUPS,1,1);
            cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            // Both dispatches of each pass see CAP, never the legacy
            // NC_PAD / NC_SECOND mode bits. The P directories are disjoint.
            for (label,pso,base) in [
                ("PT: Clear",&work.clear,tail),
                ("PT: Clear B",&work.clear,tail+BYTES),
                ("PT: Revalidate A",&work.revalidate,tail),
                ("PT: Revalidate B",&work.revalidate,tail+BYTES),
                ("PT: Classify A",&work.classify,tail),
                ("PT: Classify B",&work.classify,tail+BYTES),
            ] {
                if crate::cardzones::times() {crate::cardzones::own(list,label);}
                cmd.SetComputeRootUnorderedAccessView(3,base);
                cmd.SetPipelineState(pso);
                cmd.Dispatch(GROUPS,1,1);
                cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            }
        } else {
            for (label,pso) in [("PT: Clear",&work.clear), ("PT: Revalidate A",&work.revalidate), ("PT: Classify A",&work.classify)] {
                if crate::cardzones::times() { crate::cardzones::own(list,label); }
                cmd.SetPipelineState(pso);
                cmd.Dispatch(GROUPS, 1, 1);
                cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            }
        }
        if !cache.split && crate::pt_material::two_offer_profile() {
            // A already finalized every admitted row. Give B new 32-lane
            // pages, with the same physical hit and pending buffers.
            for (label,pso,mode,count) in [
                ("PT: Align A",&work.classify,0x4004_0000u32,ROWS/64),
                ("PT: Revalidate B",&work.revalidate,0x8004_0000u32,GROUPS),
                ("PT: Classify B",&work.classify,0x8004_0000u32,GROUPS),
            ] {
                if crate::cardzones::times() { crate::cardzones::own(list,label); }
                cmd.SetComputeRoot32BitConstants(0,1,std::ptr::from_ref(&mode).cast(),0);
                cmd.SetPipelineState(pso);
                cmd.Dispatch(count,1,1);
                cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            }
        }
        if let Some((_,replay))=&work.split_replay {
            // Both Y rows use the same fixed full-cache base. In the helper
            // Y=0 uses A and Y=1 uses B. Both read only previous PJ lanes,
            // after all first-phase rows and before the indirect argument copy.
            cmd.SetComputeRootUnorderedAccessView(3,cache.gpu);
            cmd.SetPipelineState(replay);
            for (label,mode,count) in [
                ("PT: Align replay",0x5104_0000u32,ROWS/64),
                ("PT: Trace replay",0x5204_0000u32,GROUPS),
                ("PT: Classify replay",0x5304_0000u32,GROUPS),
            ] {
                if crate::cardzones::times() {crate::cardzones::own(list,label);}
                cmd.SetComputeRoot32BitConstants(0,1,std::ptr::from_ref(&mode).cast(),0);
                cmd.Dispatch(count,2,1);
                cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            }
            cmd.SetComputeRoot32BitConstants(0,1,std::ptr::from_ref(&CAP).cast(),0);
            cmd.SetComputeRootUnorderedAccessView(3,tail);
        }
        if let Some(temporal) = &work.temporal {
            // Only the pinned T program uses full-cache addresses. It needs
            // the previous PJ lane, earlier than the material queue tail.
            cmd.SetComputeRootUnorderedAccessView(3, cache.gpu);
            cmd.SetPipelineState(temporal);
            for (label, mode, count) in [
                ("PT: Align B", 0x1004_0000u32, ROWS / 64),
                ("PT: Temporal replay trace", 0x2004_0000u32, GROUPS),
                ("PT: Temporal replay classify", 0x3004_0000u32, GROUPS),
            ] {
                if crate::cardzones::times() { crate::cardzones::own(list, label); }
                cmd.SetComputeRoot32BitConstants(0, 1, std::ptr::from_ref(&mode).cast(), 0);
                cmd.Dispatch(count, 1, 1);
                cmd.ResourceBarrier(&[resource_uav_barrier(&cache.resource)]);
            }
            cmd.SetComputeRootUnorderedAccessView(3, tail);
        }
        if crate::cardzones::times() { crate::cardzones::own(list,"PT: Prepare dispatch"); }
        cmd.ResourceBarrier(&[
            transition(&cache.resource, uav, src),
            transition(&work.args, indirect, dst),
        ]);
        cmd.CopyBufferRegion(&work.args, 0, &cache.resource, TAIL, ARG_BYTES);
        if cache.split {
            cmd.CopyBufferRegion(&work.args,ARG_BYTES,&cache.resource,SECOND,ARG_BYTES);
        }
        cmd.ResourceBarrier(&[
            transition(&work.args, dst, indirect),
            transition(&cache.resource, src, uav),
        ]);
        if crate::cardzones::times() { crate::cardzones::own(list,"PT: After prepare"); }
    }
    true
}

/// Invoke once per admitted material bin with its full guest descriptor
/// state and secondary PSO already bound. The caller selects the matching
/// GPU cohort and restores the guest PSO and cache root afterwards.
pub(crate) fn replay(list:&HostList,bin:u32,gpu:u64,param:u32)->bool {
    if bin >= BINS - 1 || !crate::pt_material::near() {
        return false;
    }
    let Some(work) = HELPERS.get().and_then(Option::as_ref) else {
        return false;
    };
    let Some(cache)=made().and_then(|r|r.material.as_ref()) else{return false;};
    if gpu!=cache.gpu || cache.split!=work.split.is_some(){return false;}
    let Some((offset,second))=commands(bin,gpu,cache.bytes,cache.split,cache.sharc,cache.sharc_v2,cache.hybrid_shift_v2) else{return false;};
    list.note_rt_write();
    list.note_gpu_work();
    list.keep(&work.args);
    // SAFETY: bin is checked against 1,024 entries. Each 16-byte row
    // starts with one 12-byte dispatch command. The copy completed in
    // prepare. The globally owned resource stays in INDIRECT_ARGUMENT.
    unsafe {
        list.list
            .ExecuteIndirect(&work.signature, 1, &work.args, offset, None, 0);
        if let Some((base,offset_b))=second {
            // Same P, same table, same admitted epoch. The 334 verified
            // kernels read one queue only and write to that queue's results.
            // A and B are disjoint. Gather's cache barrier orders both.
            list.list.SetComputeRootUnorderedAccessView(param,base);
            list.list.ExecuteIndirect(&work.signature,1,&work.args,offset_b,None,0);
        }
    };
    true
}

#[cfg(test)]
mod tests {
    use super::valid_inputs;

    #[test]
    fn rejects_unsafe_queue_views() {
        assert!(valid_inputs(256, 16, 16_384, 3, 1));
        assert!(!valid_inputs(0, 16, 1, 0, 1));
        assert!(!valid_inputs(257, 16, 1, 0, 1));
        assert!(!valid_inputs(256, 17, 1, 0, 1));
        assert!(!valid_inputs(256, 16, 0, 0, 1));
        assert!(!valid_inputs(256, 16, 16_385, 0, 1));
        assert!(!valid_inputs(256, 16, 1, 4, 1));
        assert!(!valid_inputs(256, 16, 1, 0, 0));
        assert!(!valid_inputs(256, 16, 1, 0, 0x8000_0000));
        assert!(!valid_inputs(256, u64::MAX - 15, 1, 0, 1));
    }
}
