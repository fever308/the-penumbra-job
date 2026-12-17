//! Hidden, passive be6c only. No effect on stock W, G, or public profiles.
use super::HostList;
use std::sync::{Mutex,atomic::{AtomicBool,AtomicU64,Ordering}};

pub(crate) const PROGRAM:&str="be6ce5d849d51127";
pub(crate) const DIGEST:&str="2df2a3c86affce0c4c1385505e1273afc0925663707e49ec2d9cf846be6ac379";
pub(crate) const CONTROL:&str="7c7c18828daa7b7c88445c027e8b5f3a848e92160112a47b1c66ad34ebcca0f1";
pub(crate) const PILOT:&str="2a44b464e7510add9cb06b4d2fdb5dc9a5b4d04096d82d8fcfd6d47f0f0e80a6";
pub(crate) fn matches_kind(kind:&str,digest:&str)->bool{
    matches!((kind,digest),("far",DIGEST)|("far-control",CONTROL)|("far-pilot",PILOT))
}
const STAMP:u64=0x0D60_0500;
const _:()=assert!(STAMP.is_multiple_of(256) && STAMP+32<=super::PT_NEAR_BASE);
static ACTIVE:AtomicBool=AtomicBool::new(false);
static TOTAL:[AtomicU64;12]=[const {AtomicU64::new(0)};12];

pub(crate) fn profile(hash:&str,bytes:&[u8])->bool {
    if hash!=PROGRAM {return false;}
    let sig=blake3::hash(bytes);
    match bytes.len(){
        433928=>blake3::Hash::from_hex(DIGEST).ok()==Some(sig),
        434540=>[CONTROL,PILOT].iter().any(|k|blake3::Hash::from_hex(k).ok()==Some(sig)),
        _=>false,
    }
}
pub(crate) fn arm(bytes:&[u8]) {
    if !ACTIVE.swap(true,Ordering::AcqRel) {
        let h=blake3::hash(bytes);
        if blake3::Hash::from_hex(PILOT).ok()==Some(h){
            tracing::info!("PT_SOLAR_FAR active v1 pilot");
        }else if blake3::Hash::from_hex(CONTROL).ok()==Some(h){
            tracing::info!("PT_SOLAR_FAR active v1 control");
        }else{tracing::info!("PT_SOLAR_FAR active v1 passive");}
    }
}
pub(crate) fn observe(rr:u64){
    if !ACTIVE.load(Ordering::Acquire){return;}
    let words:[u64;12]=std::array::from_fn(|i|TOTAL[i].load(Ordering::Relaxed));
    tracing::info!(rr,?words,"PT_SOLAR_FAR sample");
}
fn count(i:usize){TOTAL[i].fetch_add(1,Ordering::Relaxed);}

#[derive(Clone,Copy,PartialEq,Eq)]
struct Part { title:u64, gpu:u64, allocation:u64 }
impl Part {
    fn from((title,gpu):(u64,u64))->Option<Self>{
        if title==0 || gpu==0 || !gpu.is_multiple_of(256) {return None;}
        let (allocation,current)=super::pt_material_scene_key(title,gpu)?;
        (allocation!=0 && current==gpu).then_some(Self{title,gpu,allocation})
    }
    fn valid(self)->bool{Self::from((self.title,self.gpu))==Some(self)}
}
#[derive(Clone,Copy,PartialEq,Eq)]
struct Evidence { frame:u64, epoch:u32, tag:u32, parts:[Part;3] }
impl Evidence {
    fn valid(&self)->bool{
        let [n,f,v]=self.parts;
        let distinct=|x:Part,y:Part|x.gpu!=y.gpu && x.title!=y.title && x.allocation!=y.allocation;
        self.frame!=0 && (1..0x8000_0000).contains(&self.epoch) && self.tag!=0 &&
            distinct(n,f) && distinct(n,v) && distinct(f,v)
    }
}
#[derive(Default)]
struct Slot { serial:u64, witness:Option<Evidence> }
impl Slot {
    fn add(&mut self,serial:u64,record:Option<Evidence>){
        // Identical duplicate binds are also ambiguous. A late recorder from
        // another issue cannot restore a poisoned or superseded serial.
        if serial==0 || serial<self.serial{return;}
        self.witness=if serial==self.serial {None} else {record.filter(Evidence::valid)};
        self.serial=serial;
    }
    fn current(&self,serial:u64,frame:u64)->Option<Evidence>{
        self.witness.filter(|w|serial!=0 && self.serial==serial && w.frame==frame)
    }
}
static SLOT:Mutex<Slot>=Mutex::new(Slot{serial:0,witness:None});

pub(crate) fn note(serial:u64,frame:u64,epoch:u32,tag:u32,bound:[Option<(u64,u64)>;3]){
    if !ACTIVE.load(Ordering::Acquire){return;}
    count(0);
    let record=(||{
        if serial==0 || !crate::pt_material::solar_current_pack(){return None;}
        let [Some(far),Some(near),Some(aux)]=bound else{return None;};
        let parts=[Part::from(near)?,Part::from(far)?,Part::from(aux)?];
        Some(Evidence{frame,epoch,tag,parts})
    })();
    if record.is_some_and(|r|r.valid()){count(1);}
    if let Ok(mut s)=SLOT.lock(){s.add(serial,record);}
}

fn packet(serial:u64,frame:u64)->Option<Evidence>{
    SLOT.try_lock().ok()?.current(serial,frame)
}
fn requested(list:&HostList)->Option<([u32;2],[u64;3],u64)>{
    let serial=crate::rr::candidate::serial();
    if serial==0 || !crate::rr::guard_enabled() || !crate::rr::active_for_lighting(){return None;}
    count(3);
    let frame=crate::queue::presented().checked_add(1)?;
    let w=packet(serial,frame)?;
    count(4);
    let [n,f,v]=w.parts;
    if !crate::pt::prefix_carrier(frame,n.title){return None;}
    count(5);
    let set=crate::pt_material::EscapeSet{near:(n.title,n.gpu),far:(f.title,f.gpu),volume:(v.title,v.gpu)};
    if !crate::pt_material::solar_exact(w.epoch,w.tag,set){return None;}
    count(6);
    for part in w.parts {
        if super::pt_scene(list,Some(part.title))?.0!=part.gpu || !part.valid(){return None;}
    }
    count(7);
    let cache=super::made()?.material.as_ref()?;
    if cache.bytes<STAMP+32 || cache.gpu==0 {return None;}
    let address=cache.gpu.checked_add(STAMP)?;
    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.keep(&cache.resource);
    // SAFETY: The list holds the actual cache. Order UAV reads of W's
    // existing 32-byte ring without changing regular readback scheduling.
    unsafe {list.list.ResourceBarrier(&[super::resource_uav_barrier(&cache.resource)])};
    count(8);
    if !w.parts.iter().all(|p|p.valid()) || packet(serial,frame)!=Some(w)
        || crate::queue::presented().checked_add(1)!=Some(frame)
        || crate::rr::candidate::serial()!=serial
        || !crate::pt_material::solar_exact(w.epoch,w.tag,set){return None;}
    count(9);
    Some(([w.epoch,w.tag],[n.gpu,f.gpu,v.gpu],address))
}
pub(crate) fn bind(list:&HostList)->Option<([u32;2],[u64;3],u64)>{
    count(2);
    if let Some(x)=requested(list){return Some(x);}
    count(10);
    // A fully bounded 32-byte fallback is always provided. b247={0,0}
    // bypasses both UAV reads and all ray queries. 0 is a null DXR SRV.
    let zero=super::counters().or_else(||super::pt_class_early(PROGRAM))?;
    count(11);
    Some(([0;2],[0;3],zero))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record()->Evidence {
        Evidence{frame:20,epoch:6,tag:5,parts:[1u64,2,3].map(|i|Part{title:i,gpu:i<<8,allocation:i+7})}
    }
    #[test]
    fn exact_or_zero(){
        let mut s=Slot::default();
        let w=record();
        s.add(17,Some(w));
        assert!(s.current(17,20)==Some(w));
        assert!(s.current(17,21).is_none() && s.current(18,20).is_none());
        s.add(17,Some(w));
        assert!(s.current(17,20).is_none());
        s.add(18,None);
        s.add(18,Some(w));
        assert!(s.current(18,20).is_none());
        s.add(19,Some(w));
        s.add(18,None);
        assert!(s.current(19,20)==Some(w));
        let mut invalid=w;
        invalid.parts[0].allocation=w.parts[2].allocation;
        assert!(!invalid.valid());
        for bad in [0,0x8000_0000,u32::MAX] {
            assert!(!Evidence{epoch:bad,..w}.valid());
        }
    }
}
