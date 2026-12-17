//! Private opt-in mirror-distance guide, a child of rr::convert.
//! Native specular motion takes priority. An explicit opt-in can replace
//! the identified Auto primary view-depth input with an independent trace.
use super::super::{Guides, View};
use super::{FORMAT, HIT_FORMAT, Made, create_texture, slot_offset, views_slot};
use crate::host::HostList;
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

const CODE: &[u8] = include_bytes!("mirror.dxil");
const STATS_CODE: &[u8] = include_bytes!("mirror_stats.dxil");
// A bounded, off-by-default test, selected only in the private hidden lab.
// A list that was not submitted leaves an all-zero sample. List retirement
// follows its last submission fence, so no GPU writer can race the copy.
#[path = "mirror_scene.rs"]
mod scene;
const DEPTH_CODE: &[u8] = include_bytes!("mirror_depth.dxil");
const ROWS:usize=27;
const COLS:usize=48;
const BYTES:usize=ROWS*COLS*32;
struct DepthTicket{
    _held:ID3D12Resource,
    ptr:usize,
    id:u32,
    path:std::path::PathBuf,
    header:[u32;48],
    audit:Option<scene::Audit>,
    paired:bool,
}
impl Drop for DepthTicket{
    fn drop(&mut self) {
        use std::io::Write;
        // SAFETY: the committed mapping is retained by _held for BYTES bytes.
        // No other recording is given this private buffer.
        let bytes=unsafe {std::slice::from_raw_parts(self.ptr as *const u8,BYTES)};
        if bytes[12..16]!=self.id.to_le_bytes(){return;}
        let res=(|| -> std::io::Result<()> {
            let mut f=std::fs::OpenOptions::new().create_new(true).write(true).open(&self.path)?;
            f.write_all(&self.header.map(u32::to_le_bytes).concat())?;
            f.write_all(bytes)?;
            if let Some(audit)=&self.audit {
                // SAFETY: audit is set only on an allocation of BYTES+SIZE.
                // Same held, retired allocation as the original depth data.
                let tail=unsafe {
                    std::slice::from_raw_parts((self.ptr as *const u8).add(BYTES),scene::SIZE)
                };
                audit.save(&self.path,&self.header,tail)?;
                if self.paired {
                    // SAFETY: paired tickets alone reserve PAIR_SIZE after
                    // the existing scene data. All bytes share its lifetime.
                    let rays=unsafe {
                        std::slice::from_raw_parts((self.ptr as *const u8).add(BYTES+scene::SIZE),scene::PAIR_SIZE)
                    };
                    audit.save_pair(&self.path,&self.header,rays)?;
                }
            }
            Ok(())
        })();
        if let Err(err)=res {tracing::warn!(id=self.id,%err,"PT raster audit write failed");}
    }
}
fn depth_dir()->Option<&'static std::path::Path> {
    static OUT:OnceLock<Option<std::path::PathBuf>>=OnceLock::new();
    OUT.get_or_init(||{
        let cfg = crate::pt_config::get();
        if !crate::rr::rays::audit() || !cfg.diagnostics.rr_depth_audit.is_on()
           || !cfg.live_window.hidden.is_on() || validation() {return None;}
        let p=std::path::PathBuf::from(std::env::var_os("LARP_CAPTURE")?);
        if !p.is_absolute() || p.file_name()?.to_str()? != "capture" {return None;}
        std::fs::create_dir_all(&p).ok()?;
        Some(p)
    }).as_deref()
}
fn depth_ticket(list:&HostList, g:&Guides, words:[u32;24],
    survey: Option<(&'static Made,u32)>,probe:&mut Option<[u32;48]>)
    ->Option<((u64,u32),Option<(&'static Made,[u32;16])>)> {
    use std::sync::atomic::{AtomicU32,Ordering};
    static N:AtomicU32=AtomicU32::new(0);
    let dir=depth_dir()?;
    let f=g.pt.frame;
    if !(3010..=3180).contains(&f) && !(3230..=3270).contains(&f) {return None;}
    let v=g.view?;
    let m=g.pt.ray_report.metrics?;
    if words[0]<192 || words[1]<108 || g.pt.ray_report.status!="xy" {return None;}
    let id=N.fetch_update(Ordering::Relaxed,Ordering::Relaxed,|v|(v<224).then_some(v+1)).ok()?+1;
    let current=survey.and_then(|_|crate::dlssfg::pt_viewport());
    let audit=survey.and_then(|(_,flags)|scene::prepare(g,words,current?,id,flags));
    let mode=audit.as_ref().zip(survey).map(|(a,(pso,_))|(pso,a.root()));
    let paired=audit.is_some() && scene::paired();
    let size=BYTES+if audit.is_some(){scene::SIZE}else{0}+if paired{scene::PAIR_SIZE}else{0};
    let (buffer,data)=crate::host::host()?.shared_buffer(crate::hostmem::Pool::RayTracing,size as u64)?;
    if data.is_null(){return None;}
    if audit.is_some() {
        // SAFETY: private new CPU write-back mapping, before giving it to the list.
        unsafe {std::ptr::write_bytes(data,0,size)};
    }
    // SAFETY: live private allocation held by the list through this dispatch.
    let gpu=unsafe{buffer.GetGPUVirtualAddress()};
    if audit.is_some() && (gpu==0 || gpu%16!=0 || gpu.checked_add(size as u64).is_none()) {return None;}
    let log_camera=if survey.is_some(){current}else{crate::dlssfg::pt_viewport()};
    if let Some(c)=log_camera {
        let axes=c.matrix.map(|r|[r[0],r[1],r[2]]);
        let planes=[c.near,c.far,c.fov_degrees,c.aspect];
        tracing::info!(id,frame=f,?axes,?planes,"PT_VIEW audit");
    }
    let mut header=[0u32;48];
    header[..4].copy_from_slice(&[0x31444c50,id,f as u32,g.pt.view_frame? as u32]);
    header[4..28].copy_from_slice(&words);
    header[28..39].copy_from_slice(&m.map(f32::to_bits));
    header[39..42].copy_from_slice(&v.position.map(f32::to_bits));
    header[42..44].copy_from_slice(&v.scale.map(f32::to_bits));
    header[44..48].copy_from_slice(&[ROWS as u32,COLS as u32,BYTES as u32,u32::from(g.pt.lens_applied)]);
    if crate::pt_material::probe_profile() { *probe=Some(header); }
    list.hold(Box::new(DepthTicket{_held:buffer,ptr:data as usize,id,
             path:dir.join(format!("depth-{id:03}.bin")),header,audit,paired}));
    if id==1 {tracing::info!(f,id,"PT raster audit collecting sparse depth");}
    Some(((gpu,id),mode))
}


// The reconstruction input is the actual FFX hardware depth. It carries
// the dispatch jitter, even when both secondary receivers agree on a
// different offset. Keep their basis for the identity audit, never apply
// its embedded center on top of raster jitter.
pub(crate) fn raster_enabled()->bool {
    static FLAG:OnceLock<bool>=OnceLock::new();
    *FLAG.get_or_init(||crate::rr::rays::enabled() && primary()
        && crate::pt_config::get().ray_reconstruction.raster.is_on())
}
fn raster_constants(enabled:bool, calibrated:bool, original:[u32;24], secondary:[u32;24])
    -> ([u32;24],bool) {
    if enabled && calibrated && original[4..6].iter().all(|&x| f32::from_bits(x).abs()<=0.5001) {
        (original,true)
    } else {(secondary,false)}
}

#[cfg(test)]
mod optical_tests {
    use super::*;
    #[test]
    fn opt_in_uses_raster_jitter_exactly_once_and_preserves_all_other_constants() {
        let mut original=std::array::from_fn(|i|i as u32);
        original[4]=0.499_f32.to_bits();original[5]=(-0.48_f32).to_bits();
        let secondary=[71;24];
        for (en,lens) in [(true,false),(false,true),(false,false)]{
            assert_eq!(raster_constants(en,lens,original,secondary),(secondary,false));
        }
        assert_eq!(raster_constants(true,true,original,secondary),(original,true));
        for b in [-0.75_f32,0.501,f32::NAN,f32::INFINITY]{
            for i in [4,5] {
                let mut bad=original;bad[i]=b.to_bits();
                assert_eq!(raster_constants(true,true,bad,secondary),(secondary,false));
            }
        }
    }
}

const MAX_HELD: usize = 6;
const MASK: u32 = 213;
type Why = &'static str;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::pt_config::get().ray_reconstruction.mirror.is_on()
            && !super::super::hit_off()
            && !super::super::camera_off()
            && !super::super::translation_off()
    })
}

fn prefer_mirror(flag: Option<&str>, active: bool, other_probe: bool) -> bool {
    flag == Some("1") && active && !other_probe
}

/// Requires a bound scene, both projection matrices and an active RR integration.
/// Auto's R32 input is view depth and is never a fallback in this mode.
pub(crate) fn primary() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let flag = crate::pt_config::get().ray_reconstruction.primary_mirror.is_on().then_some("1");
        let on = prefer_mirror(flag, enabled(), super::super::auto::enabled());
        if on {
            tracing::info!("PT RR primary mirror replaces Auto view-depth input");
        }
        on
    })
}

pub(crate) fn validation() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled()
            && super::super::pt::config().log
            && crate::pt_config::get().ray_reconstruction.mirror_stats.is_on()
    })
}

fn pipeline(device: &ID3D12Device, validate: bool, measure: bool) -> Result<&'static Made, Why> {
    pipeline_selected(device,validate,measure,false)
}
fn pipeline_selected(device:&ID3D12Device,validate:bool,measure:bool,survey:bool) -> Result<&'static Made,Why> {
    static SCENE_PSO: OnceLock<Result<Made,String>> = OnceLock::new();
    static PSO: OnceLock<Result<Made, String>> = OnceLock::new();
    static STATS_PSO: OnceLock<Result<Made, String>> = OnceLock::new();
    static DEPTH_PSO: OnceLock<Result<Made, String>> = OnceLock::new();
    let (cell, code) = if survey {
        (&SCENE_PSO, scene::selected_code().ok_or("scene_code")?)
    } else if measure {
        (&DEPTH_PSO, DEPTH_CODE)
    } else if validate {
        (&STATS_PSO, STATS_CODE)
    } else {
        (&PSO, CODE)
    };
    let made = cell.get_or_init(|| {
        // SAFETY: DXC-compiled cs_6_6 with its embedded root signature.
        let result = unsafe {
            let create = || -> windows::core::Result<Made> {
                let root: ID3D12RootSignature = device.CreateRootSignature(0, code)?;
                let pso: ID3D12PipelineState =
                    device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })?;
                Ok(Made { root, pso })
            };
            create()
        };
        result.map_err(|e| {
            tracing::warn!(error = %e, validate, "PT RR mirror pipeline unavailable");
            e.to_string()
        })
    });
    made.as_ref().map_err(|_| "pipeline")
}

struct Slot {
    size: [u32; 2],
    image: ID3D12Resource,
    token: Arc<()>,
}
// SAFETY: free-threaded D3D12 images, accessed via the pool lock. Each
// recording owns a token until that list has run and is reset.
unsafe impl Send for Slot {}
static TARGETS: Mutex<Vec<Slot>> = Mutex::new(Vec::new());

pub(crate) fn release() {
    TARGETS.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

fn target(list: &HostList, device: &ID3D12Device, size: [u32; 2]) -> Result<ID3D12Resource, Why> {
    let mut pool = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let free = |slot: &Slot| Arc::strong_count(&slot.token) == 1;
    let slot = if let Some(index) = pool.iter().position(|s| s.size == size && free(s)) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        &pool[index]
    } else {
        let reuse = pool.iter().position(free);
        if reuse.is_none() && pool.len() >= MAX_HELD {
            return Err("busy");
        }
        let image = create_texture(device, size, HIT_FORMAT).map_err(|_| "allocation")?;
        let slot = Slot {
            size,
            image,
            token: Arc::new(()),
        };
        if let Some(index) = reuse {
            pool[index] = slot;
            &pool[index]
        } else {
            pool.push(slot);
            pool.last().ok_or("allocation")?
        }
    };
    let token = slot.token.clone();
    let image = slot.image.clone();
    drop(pool);
    list.hold(Box::new(token));
    list.keep(&image);
    Ok(image)
}

fn recent(now: u64, frame: u64) -> bool {
    frame != 0 && now.checked_sub(frame).is_some_and(|age| age <= 1)
}

fn depth_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => Some(DXGI_FORMAT_R32_FLOAT),
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => {
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        }
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_R24_UNORM_X8_TYPELESS => {
            Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
        }
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => Some(DXGI_FORMAT_R16_UNORM),
        _ => None,
    }
}

fn readable(d: &D3D12_RESOURCE_DESC, size: [u32; 2]) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.DepthOrArraySize == 1
        && d.MipLevels >= 1
        && d.SampleDesc.Count == 1
        && !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        && d.Width == u64::from(size[0])
        && d.Height == size[1]
}

#[derive(Clone, Copy)]
pub(crate) struct Projection {
    pub render: [u32; 2],
    pub planes: [f32; 2],
    pub jitter: [f32; 2],
    pub inverted: bool,
    pub clip: Option<[[f32; 4]; 4]>,
    pub reset: bool,
}

fn constants(v: View, p: Projection) -> Result<[u32; 24], Why> {
    let clip = p.clip.ok_or("projection")?;
    let [w, h] = p.render;
    let [near, far] = [p.planes[0].min(p.planes[1]), p.planes[0].max(p.planes[1])];
    let [sx, sy, a, b] = [clip[0][0], clip[1][1], clip[2][2], clip[3][2]];
    if w == 0
        || h == 0
        || w > 16384
        || h > 16384
        || !p.planes.iter().all(|x| x.is_finite())
        || !(near > 0.0 && far > near && far <= 1.0e8)
        || clip[2][3] != -1.0
        || clip[3][3] != 0.0
        || !clip.iter().flatten().all(|x| x.is_finite())
        || sx <= 0.0
        || sy <= 0.0
        || p.jitter.iter().any(|j| !j.is_finite() || j.abs() > 1.0)
    {
        return Err("projection");
    }
    let z_near = b / near - a;
    let z_far = b / far - a;
    let expected = if p.inverted { [1.0, 0.0] } else { [0.0, 1.0] };
    if (z_near - expected[0]).abs() > 0.001 || (z_far - expected[1]).abs() > 0.001 {
        return Err("depth_direction");
    }
    // Avoid borrowing a plausible rotation from a differently framed view.
    if [sx, sy]
        .into_iter()
        .zip(v.scale)
        .any(|(projected, actual)| {
            !actual.is_finite() || actual <= 0.0 || (actual / projected - 1.0).abs() > 0.05
        })
    {
        return Err("projection_scale");
    }
    let [r, u, z, _] = v.view_to_world;
    let det = (r[1] * u[2] - r[2] * u[1]) * z[0]
        + (r[2] * u[0] - r[0] * u[2]) * z[1]
        + (r[0] * u[1] - r[1] * u[0]) * z[2];
    if !det.is_finite()
        || (det - 1.0).abs() > 0.005
        || !v
            .view_to_world
            .iter()
            .chain(&v.world_to_view)
            .flatten()
            .all(|x| x.is_finite())
    {
        return Err("orientation");
    }
    let mut words = [0u32; 24];
    words[..4].copy_from_slice(&[w, h, u32::from(p.inverted), MASK]);
    words[4..].copy_from_slice(
        &[
            p.jitter[0],
            p.jitter[1],
            near,
            far,
            r[0],
            r[1],
            r[2],
            sx.recip(),
            u[0],
            u[1],
            u[2],
            sy.recip(),
            z[0],
            z[1],
            z[2],
            a,
            b,
            far.min(65000.0),
            0.0005,
            0.001,
        ]
        .map(f32::to_bits),
    );
    Ok(words)
}

fn descriptors(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    slot: usize,
    depth: &ID3D12Resource,
    format: DXGI_FORMAT,
    normals: &ID3D12Resource,
    output: &ID3D12Resource,
) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let srv = |format| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: HIT_FORMAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV::default(),
        },
    };
    // SAFETY: a fresh leased conversion-ring slot has at least three views.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let offset = slot_offset(slot, step);
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr + offset;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * step,
        };
        device.CreateShaderResourceView(depth, Some(&srv(format)), at(0));
        device.CreateShaderResourceView(normals, Some(&srv(FORMAT)), at(1));
        device.CreateUnorderedAccessView(output, None, Some(&uav), at(2));
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64,
        }
    }
}

// The near TLAS origin is the current optical center. A and B still
// identify their own packet in their native basis. Only after those checks,
// reconstruct the *displayed primary receiver* from the raster camera.
// No world-space offset is added, and hardware jitter is applied once.
fn live_rays(
    current: Option<crate::rr::viewport::Current>,
    p: Projection,
    previous: [u32; 24],
    raster: bool,
) -> Result<([u32; 24], bool), Why> {
    let Some(c) = current.filter(|_| raster) else {
        return Ok((previous, false));
    };
    let clip = p.clip.ok_or("projection")?;
    if c.render != p.render || c.jitter != p.jitter ||
        c.guide.scale != [clip[0][0], clip[1][1]] {
        return Err("dispatch");
    }
    Ok((constants(c.guide, p)?, true))
}

fn record(
    list: &HostList,
    guides: &mut Guides,
    depth: &ID3D12Resource,
    title_depth: usize,
    p: Projection,
) -> Result<ID3D12Resource, Why> {
    if guides.hit.is_some() || guides.specular_mv.is_some() {
        return Err("native");
    }
    use crate::rr::guard::{self, Route};
    let route = guard::route(crate::rr::guard_enabled(),p.reset,crate::rr::active_for_lighting());
    crate::rr::guide_audit::note(match route {Route::Bootstrap=>"bootstrap",Route::Live=>"live",Route::Skip=>"skip"},guides.pt.frame,0,u64::from(p.reset));
    if route == Route::Skip {
        return Err("reset");
    }
    if !guides.packed || !guides.converted || super::super::camera_off() || super::super::hit_off()
    {
        return Err("unsupported");
    }
    // All guides are retained in this recording. Use their common gather
    // timestamp for camera age. A present can arrive during conversion.
    let now = guides.pt.frame;
    let presented=crate::queue::presented()+1;
    if !recent(presented,now) {
        crate::rr::guide_audit::note("late_conversion",now,0,presented);
        return Err("age");
    }
    crate::rr::guide_audit::note("conversion",now,0,presented);
    let ordinary_age=(recent(now,guides.pt.bound) ||
        guides.pt.material_frame.is_some_and(|f| recent(now,f))) &&
        guides.pt.view_frame.is_some_and(|f| recent(now,f));
    guides.pt.packet_flags[0]=guides.pt.packet.is_some();
    let known_early=guides.pt.packet.as_ref().map(|_|crate::pt::mirror_scene_at(now));
    let known=known_early.flatten();
    let mut revised=false;
    let proof=guides.pt.packet.take().and_then(|x|{
        let v=guides.view?;
        let m=x.check(now,v,depth,title_depth,p.render)?;
        if known.is_some_and(|t|!m.agrees_with(t)){return None;}
        if m.spanned {
            // Both title observations are provenance only. A live FFX
            // viewport, validated OM sources and a fresh trace are mandatory.
            if route!=Route::Live || !crate::rr::guard_enabled() || guides.pt.viewport.is_none() ||
                !guides.pt.lens_applied || !raster_enabled() ||
                !guides.pt.ray_pair.corroborates(m.pair,v) ||
                m.alternative(now,route).is_none() {return None;}
            revised=true;
            return Some(m);
        }
        if !recent(now,m.joint){return None;}
        match guides.pt.ray_pair.matched(now,v){
            Ok(existing) if m.pair.matched(now,v).ok()==Some(existing)=>{},
            Err("pair") if matches!(guides.pt.xy_source,"proof_conflict"|"independent")=>{
                guides.pt.ray_pair=m.pair;
                guides.pt.xy_source="confirmed_packet";
                revised=true;
            },
            _=>return None,
        }
        Some(m)
    });
    guides.pt.packet_flags[1]=proof.is_some();
    crate::rr::guide_audit::note("age_gate",now,0,u64::from(ordinary_age)+2*u64::from(proof.is_some()));
    if !ordinary_age && proof.is_none() && crate::rr::guide_audit::enabled() {
        // Counterfactual only. The existing decline below stays unconditional.
        let id=guides.view.and_then(|v|guides.pt.ray_pair.identity(v).ok());
        let live=guides.view.is_some_and(|v|guides.pt.ray_pair.matched(now,v).is_ok());
        let age=|f:Option<u64>|f.map_or(255,|t|now.checked_sub(t).map_or(254,|a|a.min(253)));
        let flags=u64::from(id.is_some()) | (u64::from(id.is_some_and(|(_,d)|d==title_depth))<<1)
            | (u64::from(live)<<2) | (u64::from(guides.pt.viewport.is_some())<<3)
            | (u64::from(guides.pt.lens_applied)<<4) | (u64::from(guides.pt.packet_flags[0])<<5)
            | (age(Some(guides.pt.bound))<<8) | (age(guides.pt.material_frame)<<16)
            | (age(guides.pt.view_frame)<<24);
        crate::rr::guide_audit::note("decline",now,0,flags);
    }
    if !ordinary_age && proof.is_none(){return Err("age");}
    let words = constants(guides.view.ok_or("camera")?, p)?;
    let unmodified = words;
    let interval=proof.is_some_and(|m|m.spanned);
    let words = if interval {
        guides.pt.ray_report=guides.pt.ray_pair.validate_record(
            guides.view.ok_or("camera")?,title_depth,words).map_err(|_|"packet_basis")?;
        words
    } else if crate::rr::rays::enabled() {
        crate::rr::rays::modify(now, guides, depth, title_depth, words)
    } else { words };
    let guarded = crate::rr::guard_enabled();
    let live = guarded && guides.pt.targets.as_ref().is_some_and(|om|om.depth(title_depth,depth,p.render));
    if !guard::targets_ok(guarded,live,guides.pt.ray_report.depth) {return Err("target_identity");}
    let (words,raster)=raster_constants(raster_enabled(),guides.pt.lens_applied,unmodified,words);
    let (words,current_mirror)=live_rays(guides.pt.viewport,p,words,raster)?;
    if interval && (!current_mirror || !live || !raster){ return Err("packet_basis"); }
    // SAFETY: both textures are held through this dispatch.
    let (d, n) = unsafe { (depth.GetDesc(), guides.normals.GetDesc()) };
    if !readable(&d, p.render)
        || !readable(&n, p.render)
        || n.Format != FORMAT
        || depth.as_raw() == guides.normals.as_raw()
    {
        return Err("layout");
    }
    let format = depth_format(d.Format).ok_or("depth_format")?;
    let known=known_early.unwrap_or_else(||crate::pt::mirror_scene_at(now));
    // SR -> RR never trusts a title-only carrier. A current W+A+B witness
    // must survive depth, generation, camera and carrier agreement checks.
    let title = if route == Route::Bootstrap {
        proof.and_then(|m|m.alternative(now,route)).ok_or("bootstrap")?
    } else {
        known.or_else(||proof.and_then(|m|m.alternative(now,route))).ok_or("no_scene")?
    };
    if (!ordinary_age || known.is_none()) && !interval && !matches!(guides.pt.ray_report.status,"xy"|"verified"){
        return Err("packet_basis");
    }
    let host = crate::host::host().ok_or("device")?;
    let survey=if raster && words==unmodified && scene::enabled() {
        let routes=u32::from(known.is_some()) | (u32::from(ordinary_age)<<1)
            | (u32::from(proof.is_some())<<2) | (u32::from(revised)<<3);
        pipeline_selected(&host.device,false,true,true).ok().map(|pso|(pso,routes))
    } else {None};
    let mut scene_words=None;
    let mut probe_header=None;
    let (made,counters) = if depth_dir().is_some()
        && let Ok(measure)=pipeline(&host.device,false,true)
        && let Some((ticket,special))=depth_ticket(list,guides,unmodified,survey,&mut probe_header)
    {
        if let Some((scene_pso,b1))=special {
            scene_words=Some(b1);
            (scene_pso,Some(ticket))
        } else {
            (measure,Some(ticket))
        }
    } else if validation()
        && let Ok(measure) = pipeline(&host.device, true,false)
        && let Some(gpu) = crate::rt::pt_mirror_counter_view(list)
    {
        (measure, Some((gpu,now as u32)))
    } else {
        (pipeline(&host.device, false,false)?, None)
    };
    let scene = crate::rt::pt_mirror_scene(list, title).ok_or("unbuilt")?;
    if route.requires_proof(ordinary_age,known.is_some(),revised){
        if proof.is_none_or(|m|!m.check_bound(scene)){return Err("packet_scene");}
        if crate::rr::rays::audit() {
            tracing::info!(frame=now,revised,age_recovered=!ordinary_age,scene_recovered=known.is_none(),
                "PT_RR packet verified");
        }
    }
    let image = target(list, &host.device, p.render)?;
    let (heap, slot) = views_slot(list, &host.device).map_err(|_| "heap")?;
    let table = descriptors(
        &host.device,
        &heap,
        slot,
        depth,
        format,
        &guides.normals,
        &image,
    );
    list.keep(depth);
    list.keep(&guides.normals);
    list.keep(&heap);
    let [write, read] = crate::barriers::srv_to_uav_around(&image);
    list.note_gpu_work();
    crate::barriers::record_textures(&list.list, &[write]);
    // SAFETY: all descriptors, current TLAS generation and targets are held by
    // this list. The same list transitions the output back before NGX reads it.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        if crate::cardzones::times() {crate::cardzones::own(list,"PT: Reflection distance");}
        list.list.SetPipelineState(&made.pso);
        list.list
            .SetComputeRoot32BitConstants(0, 24, words.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, table);
        list.list.SetComputeRootShaderResourceView(2, scene);
        if let Some((gpu,epoch)) = counters {
            list.list.SetComputeRootUnorderedAccessView(3, gpu);
            if let Some(b1)=scene_words {
                list.list.SetComputeRoot32BitConstants(4,16,b1.as_ptr().cast(),0);
            } else {
                list.list.SetComputeRoot32BitConstant(4, epoch, 0);
            }
        }
        list.list
            .Dispatch(p.render[0].div_ceil(8), p.render[1].div_ceil(8), 1);
    }
    crate::barriers::record_textures(&list.list, &[read]);
    if let Some(b1)=scene_words {
        static SAID:OnceLock<()>=OnceLock::new();
        SAID.get_or_init(||{
            tracing::info!(frame=now,id=b1[0],"PT scene sparse primary audit recorded");
        });
    }
    // Validation counters use a frame index, not a depth ticket.
    if let Some((_,id))=counters && !validation() && depth_dir().is_some() {
        crate::rr::candidate::early::report(proof,now,id,scene);
        if let (Some(header),Some(dir),Some(packet))=(probe_header,depth_dir(),proof)
            && header[1]==id && header[2] as u64==now
            && let Some(key)=crate::rr::candidate::early::probe_key(packet,scene)
            && crate::rt::pt_depth_probe::record(list,dir,header,key).is_some()
        {
            static STARTED:OnceLock<()>=OnceLock::new();
            STARTED.get_or_init(||tracing::info!(id,frame=now,serial=key.0,token=key.1,"PT_PASS sparse readback recorded"));
        }
    }
    guides.pt.raster_applied=raster;
    if crate::cardzones::times() {crate::cardzones::own(list,"PT: After distance");}
    guides.pt.current_mirror=current_mirror;
    if guarded && live && current_mirror {
        guides.pt.receipt=proof.filter(|m|m.check_bound(scene)).map(|m|m.receipt(now,p.render));
        if interval {
            static N:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);
            let count=N.fetch_add(1,std::sync::atomic::Ordering::Relaxed)+1;
            if count<=32 || count.is_power_of_two() {
                tracing::info!(frame=now,count,"PT RR crossed two presents with a new live trace");
            }
        }
    }
    Ok(image)
}

// Verify the same projection in a private observation. No guide writes.
pub(crate) fn bootstrap_meter_words(g:&Guides,p:Projection)->Result<[u32;24],Why>{
    let old=constants(g.view.ok_or("camera")?,p)?;
    let (_,raster)=raster_constants(raster_enabled(),g.pt.lens_applied,old,old);
    let (_,current)=live_rays(g.pt.viewport,p,old,raster)?;
    if !raster || !current {return Err("projection");}
    Ok(old)
}

pub(crate) fn attach(list: &HostList, g: &mut Guides, depth: &ID3D12Resource, title_depth: usize, p: Projection) {
    if !enabled() {
        return;
    }
    g.pt.mirror_status = match record(list, g, depth, title_depth, p) {
        Ok(image) => {
            g.hit = Some(image);
            "recorded"
        }
        Err(reason) => {
            if primary() && super::super::pt::config().log {
                static N:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);
                let count=N.fetch_add(1,std::sync::atomic::Ordering::Relaxed)+1;
                if count<=32 || count.is_power_of_two() {
                    tracing::info!(reason,count,frame=g.pt.frame, bound=g.pt.bound,
                         camera=?g.pt.view_frame,material=?g.pt.material_frame, "PT RR mirror skipped");
                    crate::rr::guide_audit::dump(reason,count,&g.pt);
                }
            }
            reason
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pt_rr_mirror_requires_explicit_opt_in_and_no_other_writer() {
        for flag in [None, Some("0"), Some(""), Some("true"), Some("1")] {
            for active in [false, true] {
                for competing in [false, true] {
                    let chosen = prefer_mirror(flag, active, competing);
                    assert_eq!(chosen, flag == Some("1") && active && !competing);
                }
            }
        }
    }

    fn sample(inverted: bool) -> (View, Projection) {
        let mut words = [0u32; 51];
        for b in [0, 16, 32] {
            for i in 0..4 {
                words[b + 5 * i] = 1.0f32.to_bits();
            }
        }
        let view = View::of_constants(&words).unwrap();
        let (near, far) = (0.1f32, 5000.0f32);
        let [a, b] = if inverted {
            [near / (far - near), near * far / (far - near)]
        } else {
            [far / (near - far), near * far / (near - far)]
        };
        let projection = Projection {
            render: [1001, 1001],
            planes: [near, far],
            jitter: [0.25, -0.5],
            inverted,
            reset: false,
            clip: Some([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, a, -1.0],
                [0.0, 0.0, b, 0.0],
            ]),
        };
        (view, projection)
    }

    #[test]
    fn pt_live_rays_rotate_in_current_camera_space_without_world_translation() {
        let (v,p)=sample(true);
        let old=constants(v,p).unwrap();
        let mut live=v;
        live.position=[-34.,-12.,61.];
        live.view_to_world[0]=[0.,1.,0.,0.];
        live.view_to_world[1]=[-1.,0.,0.,0.];
        live.world_to_view[0]=[0.,-1.,0.,0.];
        live.world_to_view[1]=[1.,0.,0.,0.];
        let curr=crate::rr::viewport::Current { guide:live,world_to_view:live.submission_matrix(true),jitter:p.jitter,render:p.render };
        let (ray,used)=live_rays(Some(curr),p,old,true).unwrap();
        assert!(used);
        assert_ne!(ray,old);
        assert_eq!(&ray[..8],&old[..8]);
        assert_eq!(&ray[8..11],&[0,1.0f32.to_bits(),0]);
        assert_eq!(&ray[12..15],&[(-1.0f32).to_bits(),0,0]);
        for i in [11usize,15,16,17,18,19,20,21,22,23] { assert_eq!(ray[i],old[i]); }
        for vp in [Some(curr),None] {
            assert_eq!(live_rays(vp,p,old,false),Ok((old,false)));
        }
        assert_eq!(live_rays(None,p,old,true),Ok((old,false)));
        let bad=crate::rr::viewport::Current{jitter:[0.,0.],..curr};
        assert_eq!(live_rays(Some(bad),p,old,true),Err("dispatch"));
        let bad=crate::rr::viewport::Current{render:[1024,1024],..curr};
        assert_eq!(live_rays(Some(bad),p,old,true),Err("dispatch"));
        let bad=crate::rr::viewport::Current{guide:View {scale:[1.01,1.],..live},..curr};
        assert_eq!(live_rays(Some(bad),p,old,true),Err("dispatch"));
    }

    #[test]
    fn pt_rr_mirror_unprojects_both_depth_conventions() {
        for inverted in [false, true] {
            let (v, p) = sample(inverted);
            let w = constants(v, p).unwrap();
            assert_eq!(&w[..4], &[1001, 1001, u32::from(inverted), 213]);
            let (a, b) = (f32::from_bits(w[19]), f32::from_bits(w[20]));
            for z in [0.125, 1.0, 10.0, 100.0] {
                let d = b / z - a;
                assert!((0.0..1.0).contains(&d));
                assert!((b / (d + a) / z - 1.0).abs() < 0.0001);
            }
            assert_eq!(
                constants(
                    v,
                    Projection {
                        inverted: !inverted,
                        ..p
                    }
                ),
                Err("depth_direction")
            );
        }
    }

    #[test]
    fn pt_rr_mirror_rejects_stale_or_inconsistent_inputs() {
        let (v, p) = sample(true);
        assert!(recent(9, 9) && recent(9, 8));
        assert!(!recent(9, 10) && !recent(9, 7) && !recent(1, 0));
        assert_eq!(
            constants(v, Projection { clip: None, ..p }),
            Err("projection")
        );
        assert_eq!(
            constants(
                v,
                Projection {
                    jitter: [f32::NAN, 0.0],
                    ..p
                }
            ),
            Err("projection")
        );
        assert_eq!(
            constants(
                View {
                    scale: [0.5, 1.0],
                    ..v
                },
                p
            ),
            Err("projection_scale")
        );
        let mut reflected = v;
        reflected.view_to_world[0][0] = -1.0;
        assert_eq!(constants(reflected, p), Err("orientation"));
        assert_eq!(
            depth_format(DXGI_FORMAT_R32G8X24_TYPELESS),
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        );
        assert_eq!(depth_format(DXGI_FORMAT_D32_FLOAT), None);
        assert_eq!(depth_format(DXGI_FORMAT_R16G16_FLOAT), None);
    }
}
