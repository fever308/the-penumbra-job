//! Optional mirror-only join. All inputs are snapshots of successful bindings.
mod ledger;
pub(crate) mod early;
use ledger::*;
pub(crate) use ledger::bootstrap;
pub(crate) use ledger::prefix;
pub(crate) use ledger::Receipt;
// No resource is kept here. A gap in either the dispatch or recording serial
// invalidates the receipt even if a surface address is reused.
// NGX dispatch numbers are context-local. Use the existing nonpointer
// stream generation to keep different FFX contexts separate.
static DELIVERED: Mutex<Option<(u64,Receipt)>>=Mutex::new(None);
fn same_stream(prior:Option<(u64,Receipt)>,stream:u64)->Option<Receipt>{
    let (owner,r)=prior?;
    (stream!=0 && stream==owner).then_some(r)
}
#[cfg(test)]
#[test]
fn crossed_receipt_never_follows_a_different_context(){
    let r=Receipt{serial:6,dispatch:24,issue:89,token:11,render:[1120,624]};
    assert!(same_stream(Some((3,r)),3).is_some());
    assert!(same_stream(Some((3,r)),4).is_none());
    assert!(same_stream(Some((0,r)),0).is_none());
    assert!(same_stream(None,3).is_none());
}
// Diagnostic correlation only. A racing overwrite loses a marker, never
// authorizes a receipt. Packet serials do not repeat on overflow.
static METER:[std::sync::atomic::AtomicU64;4]=
    [const {std::sync::atomic::AtomicU64::new(0)};4];
fn meter_watch(serial:u64){
    if packet_material() && serial!=0 {
        METER[serial as usize & 3].store(serial,std::sync::atomic::Ordering::Relaxed);
    }
}
pub(crate) fn delivered(r:Option<Receipt>,stream:u64,dispatch:u64) {
    if let Ok(mut old)=DELIVERED.lock() {
        *old=r.map(|r|(stream,Receipt{dispatch,..r}));
    } else {return;}
    if packet_material() && let Some(done)=r && done.serial!=0 {
        use std::sync::atomic::Ordering::Relaxed;
        let serial=done.serial;
        if METER[serial as usize & 3].compare_exchange(serial,0,Relaxed,Relaxed).is_ok() {
            let issue=done.issue;
            tracing::info!(serial,stream,dispatch,issue,"PT_PACKET_CONFIRMED");
        }
    }
}
use super::{View, rays, gbuffer};
pub(crate) fn previous_input_receipt(serial:u64)->Option<(u64,Receipt)> {
    if !enabled() || !super::guard_enabled() || !super::active_for_lighting() || serial==0 {return None;}
    let stream=super::early_view::active_stream();
    let r=same_stream(*DELIVERED.try_lock().ok()?,stream)?;
    (r.serial.checked_add(1)==Some(serial)).then_some((stream,r))
}

use std::sync::{Arc,Weak,Mutex,OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{ID3D12Resource,D3D12_RESOURCE_DIMENSION_TEXTURE2D};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||crate::pt_config::get().ray_reconstruction.packet.is_on() &&
        super::pt::camera_enabled() && rays::enabled() && super::mirror::primary())
}

#[derive(Clone)]
pub(crate) struct Image {
    title:usize,
    copy:Weak<crate::resource::HostTexture>,
    size:[u32;2],
}
impl std::fmt::Debug for Image {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result { f.write_str("retained identity") }
}
impl PartialEq for Image {
    fn eq(&self,other:&Self)->bool {
        self.title==other.title && self.size==other.size && self.copy.ptr_eq(&other.copy)
    }
}
impl Image {
    fn new(title:usize,format:i32)->Option<Self>{
        if title==0{return None;}
        let hold=crate::resource::held_texture(title)?;
        let copy=crate::resource::host_copy_made(hold.get())?;
        // SAFETY: the strong copy keeps GetDesc's resource alive.
        let d=unsafe{copy.texture.GetDesc()};
        let size=[u32::try_from(d.Width).ok()?,d.Height];
        if d.Dimension!=D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.DepthOrArraySize!=1 ||
            d.SampleDesc.Count!=1 || d.Format.0!=format || size.contains(&0) ||
            size.iter().any(|&v|v>16384){return None;}
        Some(Self {title,copy:Arc::downgrade(&copy),size})
    }
    fn current(&self) -> Option<Arc<crate::resource::HostTexture>> {
        let old=self.copy.upgrade()?;
        let hold=crate::resource::held_texture(self.title)?;
        let current=crate::resource::host_copy_made(hold.get())?;
        Arc::ptr_eq(&old,&current).then_some(current)
    }
}
fn pair([d,s]:[usize;2])->Option<[Image;2]> {
    let p=[Image::new(d,19)?,Image::new(s,87)?];
    (p[0].size==p[1].size).then_some(p)
}
fn slots([a,b,c]:[usize;3])->Option<[Image;3]> {
    // The base resource is typeless, its OM view is sRGB in the built-in map.
    Some([Image::new(a,27)?,Image::new(b,28)?,Image::new(c,28)?])
}
#[derive(Clone,Debug)]
pub(crate) struct Om(Target<Image>);
impl Om {
    // The built-in conversion samples albedo=0, normals+roughness=1 and
    // specular=2. Require those actual copies, including their generation.
    pub(crate) fn sources(&self, bound:&gbuffer::Bound, images:[&ID3D12Resource;3])->bool {
        let t = &self.0;
        t.frame == bound.frame && t.size == bound.size && t.depth.title == bound.depth_resource
            && t.slots.iter().zip(images).enumerate().all(|(slot,(id,resource))| {
                bound.slots.get(slot) == Some(&id.title)
                    && id.current().is_some_and(|h| h.texture.as_raw() == resource.as_raw())
            })
    }

    pub(crate) fn depth(&self,title:usize,depth:&ID3D12Resource,size:[u32;2])->bool {
        self.0.size == size && self.0.depth.title == title
            && self.0.depth.current().is_some_and(|h|h.texture.as_raw() == depth.as_raw())
    }
}
pub(crate) fn om(frame:u64,size:[u32;2],depth:usize,ids:[usize;3])->Option<Om>{
    if !enabled(){return None;}
    let q=Target {frame,size,depth:Image::new(depth,19)?,slots:slots(ids)?};
    (q.depth.size==size && q.slots.iter().all(|s|s.size==size)).then_some(Om(q))
}

#[derive(Clone)]
pub(crate) struct Stock(Temporal<Image>);
pub(crate) struct Pending(Snapshot<Image,rays::Basis>,Option<(Receipt,u64)>,u64);
fn packet_tail() -> bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        cfg.ray_reconstruction.packet_tail.is_on()
            && cfg.live_window.hidden.is_on()
            && enabled()
            && super::guard_enabled()
    })
}
fn packet_material()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||crate::pt_config::get().ray_reconstruction.packet_tail_material.is_on() && packet_tail())
}
fn packet_next()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||crate::pt_config::get().ray_reconstruction.packet_tail_next.is_on() && packet_material())
}
impl Pending { pub(crate) fn serial(&self)->u64 {self.0.serial} }
pub(crate) struct Proof(Chosen<Image,rays::Basis>);
static OPEN: Mutex<Snapshot<Image,rays::Basis>>=Mutex::new(Snapshot::new(1));
fn open()->std::sync::MutexGuard<'static,Snapshot<Image,rays::Basis>> {
    OPEN.lock().unwrap_or_else(|e|e.into_inner())
}
pub(crate) fn serial()->u64 {if enabled(){open().serial}else{0}}
pub(crate) fn take(stream:u64,dispatch:u64,cut:bool)->Option<Pending>{
    if !enabled(){return None;}
    let bank=open().drain();
    prefix::ownership::poll(bank.serial);
    let prior=if super::guard_enabled() && !cut && super::active_for_lighting() {
        DELIVERED.lock().ok().and_then(|r|same_stream(*r,stream)).map(|r|(r,dispatch))
    } else {None};
    let owner=if prior.is_some() && packet_tail(){stream}else{0};
    Some(Pending(bank,prior,owner))
}
pub(crate) fn reset(){if enabled(){drop(open().drain());}}
pub(crate) fn trace_stock(serial:u64,frame:u64,words:&[u32],ids:Option<[usize;2]>)->Option<Stock>{
    if serial==0{return None;}
    Some(Stock(Temporal {serial,frame,pair:pair(ids?)?,words:words.get(..51)?.try_into().ok()?}))
}
pub(crate) fn temporal(serial:u64,frame:u64,words:&[u32],ids:Option<[usize;2]>)->Option<Stock>{
    if serial==0{return None;}
    prefix::temporal(serial);
    trace_stock(serial,frame,words,ids)
}
pub(crate) fn material(serial:u64,frame:u64,ids:[usize;2],inputs:[usize;3]){
    if serial==0{return;}
    let m=pair(ids).zip(slots(inputs));
    super::guide_audit::note("material",frame,serial,u64::from(m.is_some()));
    let mut gate=open();
    if let Some((pair,slots))=m {gate.material(serial,Material{frame,pair,slots});}
    else {gate.veto(serial);}
}
#[derive(Clone,Copy)]
pub(crate) struct Binding {
    serial:u64, frame:u64, scene:Scene, witness_tag:u32,
}
pub(crate) fn binding(serial:u64,frame:u64,token:u32,near:Option<(u64,u64)>,
                      key:Option<(u64,u64)>,witness_tag:u32)->Option<Binding>{
    if serial==0 || token==0{return None;}
    let (title,gpu)=near?;
    let scene=Scene{title,key:key?,token};
    (scene.valid() && scene.key.1==gpu).then_some(Binding{serial,frame,scene,witness_tag})
}
pub(crate) fn witness(b:Option<Binding>){
    if let Some(b)=b && b.witness_tag!=0{
        open().witness(b.serial,Witness{frame:b.frame,scene:b.scene,tag:b.witness_tag});
        super::guide_audit::note("w",b.frame,b.serial,0);
    }
}
pub(crate) fn primary(b:Option<Binding>,frame:u64,ids:[usize;2],source:u8,words:&[u32],
                      albedo:Option<[usize;2]>,basis:Option<rays::Basis>){
    if let Some(x)=b {prefix::primary(x,frame);}
    let Some(b)=b else{return};
    let sample=(||{
        if b.witness_tag!=0 || frame.checked_sub(b.frame)?>1{return None;}
        let albedo=match source{
            super::pt::PRIMARY_A=>None,
            super::pt::PRIMARY_B=>{
                let [base,spec]=albedo?;
                Some([Image::new(base,27)?,Image::new(spec,28)?])
            }
            _=>return None,
        };
        Some(Primary{frame:b.frame,scene:b.scene,pair:pair(ids)?,words:words.get(..51)?.try_into().ok()?,
            basis:basis?,albedo})
    })();
    let mut gate=open();
    super::guide_audit::note(if sample.is_none() {"invalid_g"} else if source==super::pt::PRIMARY_A {"a"} else {"b"},b.frame,b.serial,frame);
    if let Some(p)=sample {gate.primary(b.serial,p);}
    else{gate.veto(b.serial);}
}

pub(crate) fn freeze(pending:Option<Pending>,stock:Option<Stock>,now:u64,
                     view:(View,u64),bound:&gbuffer::Bound)->Option<Proof>{
    if super::guide_audit::enabled() && let Some(p)=pending.as_ref(){
        let f=p.0.summary(now,stock.as_ref().map(|s|&s.0),bound.packet.as_ref().map(|o|&o.0));
        let bits=f.into_iter().enumerate().fold(0u64,|a,(i,v)| a | (u64::from(v)<<i));
        super::guide_audit::note("snapshot",now,p.serial(),bits);
    }
    if rays::audit() && let Some(p)=pending.as_ref(){
        let flags=p.0.summary(now,stock.as_ref().map(|s|&s.0),bound.packet.as_ref().map(|o|&o.0));
        static S:Mutex<[u64;15]>=Mutex::new([0;15]);
        let mut seen=S.lock().unwrap_or_else(|e|e.into_inner());
        for (x,y) in seen.iter_mut().zip(flags){*x+=u64::from(y);}
        if seen[0]%240==0{tracing::info!(now, counts=?*seen,"PT_PACKET inputs");}
    }
    if packet_material() && let Some(p)=pending.as_ref() && let Some(shape)=p.0.material_shape() {
        let serial=p.serial();
        let pending_m=p.0.material_pending();
        tracing::info!(now,serial,shape,pending_m,"PT_PACKET_FLOW");
        if p.0.pair_pending() || pending_m || matches!(shape,"pair_offer" | "material_offer") {
            let ticks=p.0.tick_report(p.1,stock.as_ref().map(|s|&s.0),bound.packet.as_ref().map(|o|&o.0));
            let pair=p.0.pair_pending();
            tracing::info!(now,serial,pair,ticks=?ticks,"PT_PACKET_TICKS");
        }
    }
    let t=stock?.0;
    let om=&bound.packet.as_ref()?.0;
    if t.frame!=view.1 || View::of_constants(&t.words)!=Some(view.0) ||
        om.frame!=bound.frame || om.size!=bound.size || om.depth.title!=bound.depth_resource ||
        bound.slots.get(..3)!=Some(&om.slots.each_ref().map(|i|i.title)[..]) {return None;}
    let Pending(mut bank,prior,owner)=pending?;
    if super::guide_audit::enabled() {
        if let Some((prev,next))=prior {
            super::guide_audit::note("prior",prev.issue,prev.serial,prev.dispatch);
            super::guide_audit::note("expected",now,bank.serial,next);
        }
    }
    if owner==0 && prior.is_none() && bootstrap::enabled() {
        bootstrap::observe(&bank,now,&t,om);
    }
    let serial=bank.serial;
    let offer=(packet_material() && bank.material_shape()==Some("material_offer"))
        .then(||bank.offer_material(owner,now,&t,om,prior));
    let incoming=(packet_material() && bank.material_pending())
        .then(||bank.accept_material(owner,now,&t,om,prior));
    let outgoing=if owner!=0 {bank.split_tail(owner,now,&t,om,prior)} else {None};
    let join=(outgoing.is_none() && bank.pair_pending())
        .then(||bank.accept_pair(owner,now,&t,om,prior,packet_next()));
    let carried=join.is_some_and(|j|j.is_ok());
    let selection=bank.select(now,bound.size,&t,om,super::fresh_frames(),prior);
    if packet_material() && let Some(result)=join {
        let reason=match result {
            Err(e)=>e, Ok(_) if selection.is_none()=>"unselected", Ok(route)=>route,
        };
        tracing::info!(now,serial,reason,"PT_PACKET_PAIR join");
    }
    if let Some(result)=offer {
        let reason=match (result,selection.as_ref()) {
            (Err(e),_)=>e,
            (Ok(_),None)=>"unselected",
            (Ok(tail),Some(first))=>if open().park_material(tail,first) {"parked"} else {"late"},
        };
        tracing::info!(now,serial,reason,"PT_PACKET_M offer");
    }
    if let Some(result)=incoming {
        let reason=match result {
            Err(e)=>e, Ok(()) if selection.is_none()=>"unselected", Ok(())=>"selected",
        };
        if reason=="selected" {meter_watch(serial);}
        tracing::info!(now,serial,reason,"PT_PACKET_M join");
    }
    let chosen=selection?;
    if let Some(tail)=outgoing {
        // The open ledger has already advanced. A second drain (including
        // a rebuild) invalidates the transfer under the same mutex.
        let same_issue=tail.same_issue;
        let parked=(chosen.spanned!=same_issue) && open().park_tail(tail);
        tracing::info!(now,serial,parked,same_issue,"PT_PACKET_TAIL prefix");
    } else if carried {
        debug_assert!(!chosen.spanned);
        meter_watch(serial);
        tracing::info!(now,serial,"PT_PACKET_TAIL selected");
    }
    if chosen.spanned {super::guide_audit::note("spanned",now,chosen.serial,chosen.witness.scene.token as u64);}
    super::guide_audit::note("chosen",chosen.joint_age_stamp(),chosen.serial,now);
    Some(Proof(chosen))
}

#[derive(Clone,Copy)]
pub(crate) struct Matched {
    pub joint:u64,
    pub spanned:bool,
    pub pair:rays::Pair,
    source:Scene,
    tag:u32,
    early_key:(u64,[u64;3]),
}
impl Matched {
    pub(crate) fn receipt(self,issue:u64,render:[u32;2])->Receipt{
        Receipt{serial:self.early_key.0,dispatch:0,issue,token:self.source.token,render}
    }
    fn scene_live(&self)->bool{
        let s=self.source;
        crate::pt_material::packet_live(s.token,s.key) &&
            crate::pt_material::pt_projection_witness(s.token,self.tag,Some((s.title,s.key.1))) &&
            crate::rt::pt_material_scene_key(s.title,s.key.1)==Some(s.key)
    }
    pub(crate) fn agrees_with(&self,title:u64)->bool{
        self.source.title==title
    }
    pub(crate) fn alternative(&self,now:u64,route:super::guard::Route)->Option<u64>{
        (self.scene_live() && crate::pt::packet_uncontested(now,self.source.title,route,self.spanned)).then_some(self.source.title)
    }
    pub(crate) fn check_bound(&self,gpu:u64)->bool {gpu==self.source.key.1 && self.scene_live()}
}

impl Proof {
    pub(crate) fn check(self,now:u64,v:View,depth:&ID3D12Resource,title_depth:usize,render:[u32;2])->Option<Matched>{
        let x=self.0;
        if !open().valid_after(x.serial) || x.pair[0].title!=title_depth{return None;}
        let ids=x.pair.each_ref().map(|i|i.title);
        let all=[&x.pair[0],&x.pair[1],&x.slots[0],&x.slots[1],&x.slots[2]];
        let mut seen=[std::ptr::null_mut();5];
        for (j,i) in all.into_iter().enumerate(){
            let p=i.current()?.texture.as_raw();
            if i.size!=render || p.is_null() || seen[..j].contains(&p){return None;}
            seen[j]=p;
        }
        if seen[0]!=depth.as_raw(){return None;}
        let mut p=rays::Pair::default();
        p.note(x.frames[0],super::pt::PRIMARY_A,ids,Some(v),Some(x.basis));
        p.note(x.frames[1],super::pt::PRIMARY_B,ids,Some(v),Some(x.basis));
        let id=if x.spanned {p.identity(v)} else {p.matched(now,v)};
        if id.ok()?.1!=title_depth{return None;}
        let m=Matched{spanned:x.spanned,joint:x.joint_age_stamp(),pair:p,source:x.witness.scene,tag:x.witness.tag,
            early_key:(x.serial,[x.witness.frame,x.frames[0],x.frames[1]])};
        m.scene_live().then_some(m)
    }
}
