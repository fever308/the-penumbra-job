//! Counterfactual only. No rendering permit, no reused camera and no queued tail.
use super::{Material,Primary,Receipt,Snapshot,Target,Temporal,Witness,Words};
pub(crate) mod ownership;
use super::super::{Binding,Image,Pending,Proof,Stock,View,DELIVERED,OPEN};
use crate::rr::{self,Guides,gbuffer,mirror::Projection,rays::Basis};
use std::sync::{OnceLock,atomic::{AtomicU64,Ordering}};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) fn enabled()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(|| crate::pt_config::get().diagnostics.rr_prefix_audit.is_on() &&
        rr::guide_audit::enabled() && rr::guard_enabled() && super::super::enabled())
}
type Bank=Snapshot<Image,Basis>;
type Test<T>=Result<T,&'static str>;

// A dropped extra callback must never turn ambiguity into a positive observation.
// A missing serial while the recorder is contended disables this meter for the run.
static LOST:AtomicU64=AtomicU64::new(0);
pub(super) struct Mark {
    stream:u64,
    cb:Words,
    ray:[u32;11],
    temporal:u32,
    valid:bool,
}
fn lost(serial:u64) {
    LOST.fetch_max(if serial==0 {u64::MAX} else {serial},Ordering::AcqRel);
}
pub(crate) fn missing() {
    if !enabled(){return;}
    let serial=OPEN.try_lock().ok().map_or(0,|b|b.serial);
    lost(serial);
}
// Record W's actual CB0 first 51 words and the eleven consumed t1/5 words.
// This takes place before the ordinary W callback in the exact recording serial.
pub(crate) fn w(binding:Option<Binding>,cb:Option<Words>,ray:Option<[u32;11]>) {
    let Some(b)=binding else {missing();return;};
    let Ok(mut bank)=OPEN.try_lock() else{lost(b.serial);return;};
    if bank.serial!=b.serial || b.serial==0 || b.witness_tag==0 {lost(b.serial);return;}
    let (Some(words),Some(coeffs))=(cb,ray) else{lost(b.serial);return;};
    let stream=rr::early_view::active_stream();
    if stream==0 || View::of_constants(&words).is_none() {lost(b.serial);return;}
    if bank.order==1 && bank.prefix_mark.is_none() {
        bank.prefix_mark=Some(Box::new(Mark{stream,cb:words,ray:coeffs,temporal:0,valid:true}));
    } else if bank.order==0o12341 {
        if let Some(m)=bank.prefix_mark.as_mut(){m.valid &= m.stream==stream && m.temporal!=0;}
    } else {lost(b.serial);}
}
// T is a separate callback. A last-value Stock alone does not prove T's position.
pub(crate) fn temporal(serial:u64) {
    if !enabled(){return;}
    let Ok(mut bank)=OPEN.try_lock() else {lost(serial);return;};
    let stamp=bank.order;
    // One camera, either between W and A or after B, always before the
    // future material. A split primary or a second T poisons the meter.
    if bank.serial!=serial || !matches!(stamp,0o12|0o1234) {lost(serial);return;}
    if let Some(m)=bank.prefix_mark.as_mut() {
        m.valid &= m.temporal==0 && m.stream==rr::early_view::active_stream();
        m.temporal=stamp;
    }
}
pub(crate) fn primary(b:Binding,frame:u64) {
    if enabled() && b.frame!=frame {lost(b.serial);}
}
fn receipt(stream:u64,r:Receipt)->bool {
    let Ok(slot)=DELIVERED.try_lock() else {return false;};
    let Some((s,old))=*slot else{return false;};
    s==stream && stream!=0 && rr::early_view::active_stream()==stream &&
        old.serial==r.serial && old.dispatch==r.dispatch && old.issue==r.issue &&
        old.token==r.token && old.render==r.render
}

pub(crate) struct Audit {
    owners:Option<[[usize;2];6]>,
    serial:u64, now:u64, shape:&'static str,
    frozen:Test<Frame>,
}
struct Frame {
    prior:Receipt,stream:u64,dispatch:u64,
    m:Material<Image>, w:Witness, a:Primary<Image,Basis>, b:Primary<Image,Basis>,
    t:Temporal<Image>,om:Target<Image>,future:Image,next:Option<Witness>,
}
fn snapshot(p:&Pending,now:u64,t:&Temporal<Image>,om:&Target<Image>,view:(View,u64),bound:&gbuffer::Bound)->Test<Frame>{
    let bank=&p.0;
    let s=bank.serial;
    if bank.invalid || bank.tail.is_some() || bank.material_tail.is_some() || s<=LOST.load(Ordering::Acquire) {
        return Err("veto");
    }
    if !matches!(bank.order,0o12341|0o123412) {return Err("order");}
    let ([m,f],[a,b])=(bank.materials.as_slice(),bank.primaries.as_slice()) else{return Err("counts");};
    let (w,next)=match bank.witnesses.as_slice(){
        [w] if bank.order==0o12341=>(*w,None),
        [w,q] if bank.order==0o123412=>(*w,Some(*q)),
        _=>return Err("w_count"),
    };
    let mark=bank.prefix_mark.as_ref().ok_or("w_camera")?;
    if !mark.valid || !matches!(mark.temporal,0o12|0o1234) {return Err("t_order");}
    let (r,dispatch)=p.1.ok_or("no_prior")?;
    let stream=mark.stream;
    if !receipt(stream,r) || (p.2!=0 && p.2!=stream) || s==u64::MAX || now==u64::MAX ||
        dispatch==u64::MAX || !r.adjacent(now,om.size,s,dispatch,w.scene.token) {return Err("receipt");}
    if t.serial!=s || [m.frame,w.frame,a.frame,b.frame,t.frame,view.1].iter().any(|&x|x!=r.issue) ||
        f.frame!=now || om.frame!=now || bound.frame!=now {return Err("ticks");}
    if !w.scene.valid() || w.tag==0 || w.scene!=a.scene || w.scene!=b.scene {return Err("w_scene");}
    if let Some(q)=next {
        if q.frame!=now || !q.scene.valid() || q.tag==0 || q.tag==w.tag ||
           w.scene.token.checked_add(1)!=Some(q.scene.token) {return Err("next_w");}
    }
    if om.size.contains(&0) || om.size!=bound.size || om.depth.title!=bound.depth_resource ||
        bound.slots.get(..3)!=Some(&om.slots.each_ref().map(|i|i.title)[..]) ||
        t.pair[0]!=om.depth || m.pair!=t.pair || a.pair!=t.pair || b.pair!=t.pair ||
        m.slots!=om.slots || f.slots!=om.slots || f.pair[0]!=om.depth {return Err("identity");}
    if f.pair[1]==t.pair[1] || f.pair[1].title==t.pair[1].title {return Err("rotation");}
    let images=[&om.depth,&t.pair[1],&f.pair[1],&om.slots[0],&om.slots[1],&om.slots[2]];
    for (j,id) in images.iter().enumerate() {
        if id.size!=om.size || images[..j].iter().any(|x|x.title==id.title || x.copy.ptr_eq(&id.copy)) {
            return Err("alias");
        }
    }
    if a.albedo.is_some() || b.albedo.as_ref().is_none_or(|c|c[0]!=om.slots[0] || c[1]!=om.slots[2]) ||
        a.words!=t.words || b.words!=t.words || View::of_constants(&t.words)!=Some(view.0) ||
        !a.basis.prefix_bits(b.basis,mark.ray) {return Err("basis");}
    if mark.cb!=t.words {return Err("w_cb");}
    Ok(Frame{prior:r,stream,dispatch,m:m.clone(),w,a:a.clone(),b:b.clone(),t:t.clone(),om:om.clone(),
             future:f.pair[1].clone(),next})
}

// Attached to this observation only. There is no global lookup by presentation number.
pub(crate) fn observe(p:Option<&Pending>,t:Option<&Stock>,now:u64,view:(View,u64),bound:&gbuffer::Bound)->Option<Box<Audit>> {
    let p=p?;
    if view.1.checked_add(2)!=Some(now) {return None;}
    let shape=match (p.0.order,p.0.prefix_mark.as_ref().map_or(0,|m|m.temporal)) {
        (0o12341,0o1234)=>"MWABTM",(0o123412,0o12)=>"MWTABMW",
        (0o12341,0o12)=>"MWTABM",(0o123412,0o1234)=>"MWABTMW",
        (0o12341,_)=>"M_no_mark",(0o123412,_)=>"MW_no_mark",_=>"other",
    };
    let frozen=match (t,bound.packet.as_ref()) {
        (Some(t),Some(om))=>snapshot(p,now,&t.0,&om.0,view,bound),
        _=>Err("stock_or_om"),
    };
    Some(Box::new(Audit{owners:ownership::keys(p),serial:p.0.serial,now,shape,frozen}))
}

fn pre_native(f:&Frame,g:&Guides,v:View)->Option<rr::rays::Pair> {
    if g.pt.xy_source!="proof_conflict" {return None;}
    let previous=f.t.pair.each_ref().map(|x|x.title);
    let next=[previous[0],f.future.title];
    g.pt.prefix_native.as_ref()?.inspect(f.stream,f.prior.issue,g.pt.frame,v,previous,next,
        f.om.slots.each_ref().map(|x|x.title))
}
fn verify(f:&Frame,g:&Guides,depth:&ID3D12Resource,title_depth:usize,p:Projection,
          status:&mut [bool;6])->Test<()>{
    let now=g.pt.frame;
    let serial=f.t.serial;
    if !receipt(f.stream,f.prior) || serial<=LOST.load(Ordering::Acquire) ||
        !rr::active_for_lighting() || !rr::guard_enabled() || !rr::ready() ||
        crate::queue::presented().checked_add(1)!=Some(now) || p.reset || p.render!=f.om.size ||
        g.pt.bound!=now || g.pt.frame!=f.om.frame || g.pt.view_frame!=Some(f.t.frame) ||
        g.pt.packet_flags!=[false,false] || g.pt.receipt.is_some() || g.pt.mirror_status!="age" ||
        !g.packed || !g.converted || g.hit.is_some() || g.specular_mv.is_some() {return Err("route");}
    let v=g.view.ok_or("camera")?;
    if g.pt.camera_path!="temporal" || View::of_constants(&f.t.words)!=Some(v) {return Err("camera");}
    let targets=g.pt.targets.as_ref().ok_or("targets")?;
    if !targets.depth(title_depth,depth,p.render) || targets.0.frame!=now ||
        targets.0.depth!=f.om.depth || targets.0.slots!=f.om.slots {return Err("om_depth");}
    let images=[&f.om.depth,&f.t.pair[1],&f.future,&f.om.slots[0],&f.om.slots[1],&f.om.slots[2]];
    let mut seen=[std::ptr::null_mut();6];
    for (j,id) in images.iter().enumerate() {
        let ptr=id.current().ok_or("expired")?.texture.as_raw();
        if ptr.is_null() || seen[..j].contains(&ptr) {return Err("physical_alias");}
        seen[j]=ptr;
    }
    if seen[0]!=depth.as_raw() {return Err("depth");}
    status[0]=true;
    let words=rr::mirror::bootstrap_meter_words(g,p)?;
    if !g.pt.lens_applied || g.pt.viewport.is_none() {return Err("viewport");}
    status[1]=true;
    let scene=f.w.scene;
    if !crate::pt_material::packet_live(scene.token,scene.key) {return Err("packet_live");}
    if !crate::pt_material::pt_projection_witness(scene.token,f.w.tag,Some((scene.title,scene.key.1))) {
        return Err("old_w");
    }
    if let Some(w)=f.next {
        if !crate::pt_material::pt_projection_witness(w.scene.token,w.tag,Some((w.scene.title,w.scene.key.1))) {
            return Err("next_w_live");
        }
    }
    if crate::rt::pt_material_scene_key(scene.title,scene.key.1)!=Some(scene.key) ||
        !crate::pt::prefix_carrier(now,scene.title) {return Err("carrier");}
    status[2]=true;
    // Counterfactual copy of this exact prefix. Never published or restamped.
    let mut probe=Bank::new(serial);
    probe.material(serial,f.m.clone());
    probe.witness(serial,f.w);
    probe.primary(serial,f.a.clone());
    probe.primary(serial,f.b.clone());
    let x=probe.select(now,p.render,&f.t,&f.om,rr::fresh_frames(),Some((f.prior,f.dispatch)))
        .ok_or("selector")?;
    if !x.spanned || x.joint_age_stamp()!=f.prior.issue {return Err("age");}
    let packet=Proof(x).check(now,v,depth,title_depth,p.render).ok_or("live_proof")?;
    packet.pair.validate_record(v,title_depth,words).map_err(|_|"native_basis")?;
    status[3]=true;
    let independent=pre_native(f,g,v).ok_or("pre_future_native")?;
    if !independent.corroborates(packet.pair,v) {return Err("independent");}
    independent.validate_record(v,title_depth,words).map_err(|_|"cross_basis")?;
    status[4]=true;
    if !OPEN.try_lock().is_ok_and(|b|b.valid_after(serial) && !b.invalid && b.order==0 &&
            b.tail.is_none() && b.material_tail.is_none()) ||
        !receipt(f.stream,f.prior) || serial<=LOST.load(Ordering::Acquire) ||
        crate::queue::presented().checked_add(1)!=Some(now) {return Err("advanced");}
    status[5]=true;
    Ok(())
}

pub(crate) fn inspect(list:u64,stream:u64,dispatch:u64,serial:u64,g:&Guides,depth:&ID3D12Resource,
                      title_depth:usize,p:Projection) {
    let now=g.pt.frame;
    let Some(a)=g.pt.prefix.as_ref() else{return;};
    let ow_check=ownership::clock();
    let mut checks=[false;6];
    let verdict=match &a.frozen {
        Err(e)=>*e,
        Ok(f) if stream!=f.stream || dispatch!=f.dispatch || serial!=a.serial || now!=a.now=>"owner",
        Ok(f)=>verify(f,g,depth,title_depth,p,&mut checks).err().unwrap_or("metadata_only"),
    };
    let shape=a.shape;
    ownership::decline(a,ow_check,list,stream,dispatch,serial,verdict=="metadata_only");
    let independent=g.view.is_some_and(|v|g.pt.ray_pair.identity(v).is_ok_and(|(_,d)|d==title_depth));
    let pre_future=a.frozen.as_ref().is_ok_and(|f|g.view.is_some_and(|v|
        pre_native(f,g,v).is_some_and(|pair|pair.identity(v).is_ok_and(|(_,d)|d==title_depth))));
    tracing::info!(now,serial,dispatch,stream,shape,verdict,?checks,independent,pre_future,
        source=g.pt.xy_source,gpu_content_proven=false,"PT_PREFIX_CHECK");
}
