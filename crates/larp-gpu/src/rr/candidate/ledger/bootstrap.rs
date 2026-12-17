//! Passive diagnostic only. The renderer never reads these slots.
//! One new attempt consumes every preceding observation, even on failure.
use super::{Material, Primary, Snapshot, Target, Temporal, Witness};
use super::super::{Image, Proof};
use crate::rr::{self, Guides, mirror::Projection, rays::Basis};
use std::sync::{Mutex,OnceLock};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) fn enabled()->bool{
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||crate::pt_config::get().ray_reconstruction.bootstrap_meter.is_on() &&
        super::super::packet_material() && rr::guide_audit::enabled())
}

type Verdict<T> = Result<T,&'static str>;
type Bank = Snapshot<Image,Basis>;
struct Frame {
    t:Temporal<Image>,
    om:Target<Image>,
    a:Primary<Image,Basis>,
    b:Primary<Image,Basis>,
    m:Material<Image>,
    w:Witness,
}
#[derive(Clone,Copy,PartialEq,Eq)]
struct Id {stream:u64,dispatch:u64,serial:u64,issue:u64}
impl Id {
    fn valid(self)->bool {
        self.stream!=0 && self.dispatch!=0 && self.serial!=0 && self.issue!=0
    }
    fn follows(self,old:Self)->Verdict<()> {
        if !self.valid() || !old.valid() || old.stream!=self.stream {return Err("stream");}
        if old.dispatch.checked_add(1)!=Some(self.dispatch) {return Err("dispatch");}
        if old.serial.checked_add(1)!=Some(self.serial) {return Err("serial");}
        if old.issue.checked_add(1)!=Some(self.issue) {return Err("gap");}
        Ok(())
    }
}
// Created only in the diagnostic after an independently completed SR.
// Holds no prior primary, camera, live resource reference or lighting permit.
struct Seal {id:Id,size:[u32;2],m:Material<Image>,w:Witness,normal:Image}
struct InFlight {id:Id,offer:Verdict<Seal>,join:Verdict<()>}
struct State {
    high:u64,
    frozen:Option<Verdict<Frame>>,
    sealed:Option<Seal>,
    pending:Option<InFlight>,
}
static STATE:Mutex<State>=Mutex::new(State{high:0,frozen:None,sealed:None,pending:None});

fn snapshot(bank:&Bank,now:u64,t:&Temporal<Image>,om:&Target<Image>)->Verdict<Frame>{
    if bank.invalid || bank.tail.is_some() || bank.material_tail.is_some() {return Err("veto");}
    if bank.order!=0o3412 {return Err("order");}
    let ([a,b],[m],[w])=(bank.primaries.as_slice(),bank.materials.as_slice(),bank.witnesses.as_slice())
        else{return Err("count");};
    if bank.serial==0 || bank.serial!=t.serial || now<2 {return Err("serial");}
    if [a.frame,b.frame,t.frame].iter().any(|&f|f!=now-1) {return Err("abc_tick");}
    if m.frame!=now || w.frame!=now || om.frame!=now {return Err("mw_om_tick");}
    if !a.scene.valid() || a.scene!=b.scene || !w.scene.valid() || w.tag==0 ||
        a.scene.token.checked_add(1)!=Some(w.scene.token) {return Err("scene_order");}
    if a.pair!=t.pair || b.pair!=t.pair || a.words!=t.words || b.words!=t.words ||
        a.basis!=b.basis || a.albedo.is_some() ||
        b.albedo.as_ref().is_none_or(|v|v[0]!=om.slots[0] || v[1]!=om.slots[2]) {return Err("primary");}
    if om.size.contains(&0) || om.depth!=t.pair[0] || m.pair[0]!=om.depth ||
        m.slots!=om.slots || m.pair==t.pair {return Err("material");}
    let ids=[&t.pair[0],&t.pair[1],&m.pair[1],&om.slots[0],&om.slots[1],&om.slots[2]];
    if ids.iter().enumerate().any(|(i,id)|id.size!=om.size || ids[..i].contains(id)) {
        return Err("alias");
    }
    // Exactly the failed M identity bits and W/scene correspondence are missing.
    // With one distinct M the original selector cannot possibly choose a packet.
    let bits=bank.summary(now,Some(t),Some(om)).into_iter().enumerate()
        .fold(0u32,|n,(i,v)|n|(u32::from(v)<<i));
    if bits!=23807 {return Err("native_shape");}
    Ok(Frame{t:t.clone(),om:om.clone(),a:a.clone(),b:b.clone(),m:m.clone(),w:*w})
}

pub(in crate::rr::candidate) fn observe(bank:&Bank,now:u64,t:&Temporal<Image>,om:&Target<Image>){
    if rr::active_for_lighting() || !rr::ready() {return;}
    let sample=snapshot(bank,now,t,om);
    let Ok(mut state)=STATE.try_lock() else{return;};
    if bank.serial<=state.high {
        if bank.serial==state.high {state.frozen=None;state.sealed=None;state.pending=None;}
        return;
    }
    state.high=bank.serial;
    state.frozen=Some(sample);
    state.pending=None;
    if state.sealed.as_ref().is_some_and(|v|v.id.serial.checked_add(1)!=Some(bank.serial)) {
        state.sealed=None;
    }
}

fn verify(old:&Seal,id:Id,f:&Frame,g:&Guides,depth:&ID3D12Resource,title_depth:usize,
          p:Projection)->Verdict<()> {
    id.follows(old.id)?;
    if old.size!=p.render || old.m.frame!=old.id.issue || old.w.frame!=old.id.issue ||
        old.w.tag==0 || old.w.scene!=f.a.scene {return Err("cross_scene");}
    if old.m.pair!=f.t.pair || old.m.slots!=f.om.slots {return Err("cross_generation");}
    if f.m.pair[1]!=old.normal {return Err("normal_rotation");}
    // A local shadow copy, never installed in OPEN or any guide.
    let mut probe=Bank::new(id.serial);
    probe.material(id.serial,old.m.clone());
    probe.witness(id.serial,old.w);
    probe.primary(id.serial,f.a.clone());
    probe.primary(id.serial,f.b.clone());
    let choice=probe.select(id.issue,p.render,&f.t,&f.om,rr::fresh_frames().min(1),None)
        .ok_or("selector")?;
    if choice.spanned || choice.joint_age_stamp()!=old.id.issue {return Err("age");}
    let view=g.view.ok_or("camera")?;
    let scene=old.w.scene;
    if !crate::pt_material::packet_live(scene.token,scene.key) {return Err("packet_live");}
    if !crate::pt_material::pt_projection_witness(scene.token,old.w.tag,Some((scene.title,scene.key.1))) {
        return Err("witness");
    }
    if crate::rt::pt_material_scene_key(scene.title,scene.key.1)!=Some(scene.key) {return Err("scene_key");}
    let matched=Proof(choice).check(id.issue,view,depth,title_depth,p.render).ok_or("live_proof")?;
    if !crate::pt::bootstrap_meter_carrier(id.issue,scene.title) {return Err("carrier");}
    match g.pt.ray_pair.matched(id.issue,view) {
        Ok(existing) if matched.pair.matched(id.issue,view).ok()==Some(existing)=>{},
        Err("pair") if matches!(g.pt.xy_source,"proof_conflict"|"independent")=>{},
        _=>return Err("ray_pair"),
    }
    let words=rr::mirror::bootstrap_meter_words(g,p)?;
    matched.pair.validate_record(view,title_depth,words).map_err(|_|"native_basis")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inspect(stream:u64,dispatch:u64,serial:u64,g:&Guides,depth:&ID3D12Resource,
                      title_depth:usize,p:Projection){
    let id=Id{stream,dispatch,serial,issue:g.pt.frame};
    let (sample,old)={
        let Ok(mut state)=STATE.try_lock() else{return;};
        if state.high!=serial {return;}
        let Some(f)=state.frozen.take() else{return;};
        (f,state.sealed.take())
    };
    let sample=sample.and_then(|f|{
        if !id.valid() || id.serial!=f.t.serial || id.issue!=f.om.frame || id.issue!=g.pt.bound ||
           f.om.size!=p.render || p.reset || g.pt.mirror_status!="bootstrap" ||
           g.pt.packet_flags!=[false,false] || g.pt.receipt.is_some() ||
           !g.packed || !g.converted || g.pt.view_frame!=Some(f.t.frame) ||
           g.view.is_none() || super::super::View::of_constants(&f.t.words)!=g.view ||
           rr::active_for_lighting() || !rr::ready() {return Err("route");}
        if g.pt.targets.as_ref().is_none_or(|targets|!targets.depth(title_depth,depth,p.render) ||
           targets.0.slots!=f.om.slots || targets.0.frame!=f.om.frame || targets.0.depth!=f.om.depth) {
            return Err("depth");
        }
        if f.m.pair.iter().chain(f.om.slots.iter()).any(|im|im.current().is_none()){
            return Err("expired");
        }
        Ok(f)
    });
    let join=match (&sample,&old){
        (Err(e),_)=>Err(*e),(_,None)=>Err("no_seal"),
        (Ok(f),Some(old))=>verify(old,id,f,g,depth,title_depth,p),
    };
    let offer=sample.map(|f|Seal{id,size:f.om.size,m:f.m,w:f.w,normal:f.t.pair[1].clone()});
    if let Ok(mut state)=STATE.try_lock() && state.high==serial && state.pending.is_none() {
        state.pending=Some(InFlight{id,offer,join});
    }
}

// Called only from the SR evaluation branch. A missing callback, stale
// serial, reset or failed evaluation never produces a diagnostic seal.
pub(crate) fn finish(stream:u64,dispatch:u64,serial:u64,cut:bool,sr_reset:bool,result:Option<bool>){
    let adjacent=super::super::open().valid_after(serial);
    let Ok(mut state)=STATE.try_lock() else{return;};
    let Some(pending)=state.pending.take_if(|v|v.id.serial==serial) else{return;};
    let issue=pending.id.issue;
    let status=if stream==0 || stream!=pending.id.stream || dispatch!=pending.id.dispatch {"context"}
        else if cut || sr_reset || result==Some(true) {"reset"}
        else if result!=Some(false) {"sr_failed"}
        else if !adjacent || state.high!=serial {"overlap"}
        else {"sr"};
    let offer=pending.offer.as_ref().err().copied().unwrap_or("sealed");
    let reason=pending.join.err().unwrap_or("eligible");
    if status=="sr" {state.sealed=pending.offer.ok();}
    let sealed=state.sealed.is_some();
    drop(state);
    let offer=if status=="sr" {offer}else{"blocked"};
    let reason=if status=="sr" {reason}else{"blocked"};
    tracing::info!(stream,dispatch,serial,issue,status,offer,sealed,reason,"PT_BOOT_METER");
}
