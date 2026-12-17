//! Private diagnostic flight recorder. No texture IDs, no replay, no data dependencies.
use std::sync::{Mutex,OnceLock,atomic::{AtomicU64,Ordering::Relaxed}};
use std::time::Instant;

const N:usize=96;
type Event=(u64,&'static str,u64,u64,u64);
static RING:Mutex<([Event;N],usize)>=Mutex::new(([(0,"",0,0,0);N],0));
static DROPS:AtomicU64=AtomicU64::new(0);
pub(crate) fn enabled()->bool {
    static YES:OnceLock<bool>=OnceLock::new();
    *YES.get_or_init(|| {
        let cfg = crate::pt_config::get();
        cfg.live_window.hidden.is_on()
            && cfg.ray_reconstruction.log.is_on()
            && cfg.ray_reconstruction.packet.is_on()
            && cfg.diagnostics.rr_guide_audit.is_on()
    })
}
// Time is microseconds since the first admitted observation. A contended
// diagnostic lock always drops its observation, never waits on a worker.
pub(crate) fn note(kind:&'static str,frame:u64,serial:u64,detail:u64) {
    if !enabled(){return;}
    static BASE:OnceLock<Instant>=OnceLock::new();
    let us=BASE.get_or_init(Instant::now).elapsed().as_micros() as u64;
    let Ok(mut s)=RING.try_lock() else{DROPS.fetch_add(1,Relaxed);return;};
    let i=s.1%N;
    s.0[i]=(us,kind,frame,serial,detail);
    s.1=s.1.wrapping_add(1);
}
pub(crate) fn dump(reason:&'static str,count:u64,pt:&super::pt::Observation) {
    if !enabled(){return;}
    let Ok(s)=RING.try_lock() else{DROPS.fetch_add(1,Relaxed);return;};
    let (mut a,n)=*s;
    drop(s);
    let len=n.min(N);
    if n>N {a.rotate_left(n%N);}
    tracing::info!(reason,count,frame=pt.frame,packet=?pt.packet_flags,source=pt.xy_source,
        dropped=DROPS.load(Relaxed),events=?&a[..len],"PT_GUIDE_SKIP");
}
