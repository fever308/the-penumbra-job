//! A bounded passive host tap. No D3D calls, barriers, waits or rendering decisions.
use super::{Image,Pending,Binding};
use std::sync::{Mutex,OnceLock,atomic::{AtomicU64,Ordering::Relaxed}};
use windows::core::Interface;
include!("evidence.rs");

static CLOCK:AtomicU64=AtomicU64::new(1);
static LOST:AtomicU64=AtomicU64::new(0);
pub(crate) fn enabled()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        cfg.ray_reconstruction.ownership3.is_on()
            && cfg.live_window.hidden.is_on()
            && super::enabled()
    })
}
pub(crate) fn tick()->u64{CLOCK.fetch_add(1,Relaxed)}
fn lost(){LOST.fetch_max(tick(),Relaxed);}
fn book(f:impl FnOnce(&mut Book)){
    static DATA:OnceLock<Mutex<Book>>=OnceLock::new();
    let m=DATA.get_or_init(||Mutex::new(Book{
        sent:VecDeque::with_capacity(KEEP),cmds:VecDeque::with_capacity(EVENTS),..Default::default()
    }));
    if let Ok(mut b)=m.try_lock(){f(&mut b);}else{lost();}
}
pub(crate) fn begin(dst:&mut Option<Stamp>,serial:u64,frame:u64,role:u8) {
    if !enabled(){return;}
    if serial==0||dst.is_some(){lost();return;}
    *dst=Some(Stamp{call:tick(),serial,frame,role,..Default::default()});
}
pub(crate) fn packet(dst:&mut Option<Stamp>,b:Option<Binding>,role:u8){
    if !enabled(){return;}
    if let Some(b)=b {begin(dst,b.serial,b.frame,role);}else{lost();}
}
pub(crate) fn recorded(s:Stamp,id:u64,kind:u8){
    let s=Stamp{post:tick(),id,kind,..s};
    book(|b|b.record(s));
}
pub(crate) fn submitted(i:Issue){book(|b|b.issue(i));}
pub(crate) fn sync_gap(){lost();}
pub(super) fn clock()->u64{ if enabled(){tick()}else{0} }
fn key(img:&Image)->Option<[usize;2]>{
    // Only borrow the already-known weak identity for the duration of this call.
    let c=img.copy.upgrade()?;
    Some([img.copy.as_ptr() as usize,c.texture.as_raw() as usize])
}
pub(super) fn keys(p:&Pending)->Option<Keys> {
    if !enabled(){return None;}
    let [m,f]=p.0.materials.as_slice() else{return None;};
    if m.pair[0]!=f.pair[0]||m.slots!=f.slots||m.pair[1]==f.pair[1]{return None;}
    Some([key(&m.pair[0])?,key(&m.pair[1])?,key(&f.pair[1])?,
          key(&m.slots[0])?,key(&m.slots[1])?,key(&m.slots[2])?])
}
pub(super) fn decline(a:&super::Audit,check:u64,list:u64,stream:u64,dispatch:u64,serial:u64,meta:bool) {
    if !enabled(){return;}
    let shape=matches!(a.shape,"MWABTM"|"MWTABM"|"MWABTMW"|"MWTABMW");
    let p=Probe{stream,dispatch,serial,list,check,now:a.now,
        prior:a.now.saturating_sub(2),suffix_w:a.shape.ends_with('W'),
        shape:shape&&serial==a.serial,keys:a.owners,meta,..Default::default()};
    book(|b|if b.pending.replace(p).is_some(){lost();});
    tracing::info!(stream,dispatch,serial,shape,meta,gpu_content_proven=false,"PT_OWN3_CHECK");
}
pub(crate) fn sr(list:u64,stream:u64,dispatch:u64,serial:u64) {
    if !enabled(){return;}
    let t=tick();
    book(|b|if let Some(p)=b.pending.as_mut() && p.serial==serial {
        if p.list==list&&p.stream==stream&&p.dispatch==dispatch&&p.sr==0{p.sr=t;}else{lost();}
    });
}
// Check at the third later packet drain. Never
// forcing a close or waiting. Missing receipts remain inconclusive.
pub(crate) fn poll(now:u64){
    if !enabled(){return;}
    let mut row=None;
    book(|b|if let Some(p)=b.pending && now.saturating_sub(p.serial)>=3 {
        b.pending=None;
        row=Some((p,b.report(p,LOST.load(Relaxed))));
    });
    if let Some((p,r))=row{
        tracing::info!(serial=p.serial,stream=p.stream,dispatch=p.dispatch,
            status=r.status,phase=r.phase,order=r.order,masks=?r.masks,
            interval=?r.interval,possible_as=r.accel,indirect=r.indirect,uncertain=r.uncertain,
            receipts=?r.receipts,gpu_content_proven=false,"PT_OWN3");
    }
}
