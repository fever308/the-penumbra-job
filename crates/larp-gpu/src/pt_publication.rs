//! Optional host-side explanation for missing material writes. A row describes
//! command recording only. It cannot admit work, change a token or prove the
//! GPU executed a bin. No resource handles, addresses or pointers are logged.
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64,Ordering};

pub(crate) fn enabled()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        cfg.live_window.hidden.is_on()
            && cfg.diagnostics.track_writers.is_on()
            && cfg.material_queue.near.is_on()
            && cfg.material_queue.fresh.is_on()
            && cfg.material_queue.predict.is_on()
            && cfg.ray_reconstruction.guard.is_on()
    })
}
pub(crate) const fn interval(default:u64,active:bool)->u64 {
    if active && default>7 {7} else {default}
}

pub(crate) fn sample_interval(default:u64) -> u64 {
    static REQUEST: OnceLock<bool> = OnceLock::new();
    let active = enabled();
    if active && *REQUEST.get_or_init(||
        crate::pt_config::get().material_queue.publication_dense.is_on() &&
        super::publication_v3_profile()
    ) {default.min(3)} else {interval(default,active)}
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
#[repr(usize)]
pub(crate) enum Event {
    Witness, Gather, Producer, Suppressed, Prepared, NotPrepared,
    Binned, NoBin, ClaimEpoch, ClaimTable, ClaimRepeat, ClaimOther, Recorded, NotRecorded,
    AwaitingGather, AwaitingWitness, OtherCamera, Conflict, Ambiguous, OtherGi, TooOld,
}

#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
struct Row {
    epoch:u32, count:[u32;Event::TooOld as usize+1], writer_bins:u32, bins:[u64;16],
}
#[derive(Default)]
struct Book { records:[Row;16], late:u64 }
impl Book {
    fn note(&mut self,epoch:u32,event:Event,bin:Option<u32>)->Option<Row>{
        if epoch==0 || epoch>=0x80000000{return None;}
        let r=&mut self.records[epoch as usize & 15];
        if r.epoch>epoch { self.late=self.late.saturating_add(1);return None; }
        let mut done=None;
        if r.epoch!=epoch {
            if r.epoch!=0 {done=Some(*r);}
            *r=Row{epoch,..Row::default()};
        }
        let n=&mut r.count[event as usize];
        *n=n.saturating_add(1);
        if event==Event::Recorded && let Some(i)=bin.filter(|&i|i<1023){
            let at=(i/64) as usize;let mask=1u64<<(i%64);
            if r.bins[at]&mask==0 {r.writer_bins+=1;r.bins[at]|=mask;}
        }
        done
    }
}
pub(crate) fn note(epoch:u32,event:Event,bin:Option<u32>){
    if !enabled() || epoch==0 {return;}
    static TABLE:OnceLock<Mutex<Book>>=OnceLock::new();
    static LOST:AtomicU64=AtomicU64::new(0);
    let Ok(mut b)=TABLE.get_or_init(||Mutex::new(Book::default())).try_lock() else {
        let offset=LOST.fetch_add(1,Ordering::Relaxed);
        #[cfg(not(test))]
        tracing::info!(epoch,offset,?event,"PT_WRITER_LOSS");
        #[cfg(test)]
        let _=offset;
        return;
    };
    let Some(r)=b.note(epoch,event,bin)else{return;};
    let late=b.late;
    drop(b);
    let lost=LOST.load(Ordering::Relaxed);
    #[cfg(not(test))]
    tracing::info!(epoch=r.epoch,bins=r.writer_bins,counts=?r.count,late,lost,"PT_WRITERS");
    #[cfg(test)]
    let _=(r,late,lost);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn event(b:&mut Book,t:u32,what:Event)->Option<Row> { b.note(t,what,Some(5)) }
    #[test]
    fn only_report_after_sixteen_episodes_and_never_overwrite_a_newer_record() {
        let mut book=Book::default();
        assert_eq!(event(&mut book,0,Event::Gather),None);
        for n in 5..21 {
            assert!(event(&mut book,n,Event::Witness).is_none());
            assert!(event(&mut book,n,Event::Recorded).is_none());
        }
        assert!(event(&mut book,5,Event::Recorded).is_none());
        let record=event(&mut book,21,Event::Gather).unwrap();
        assert_eq!((record.epoch,record.count[Event::Witness as usize],record.count[Event::Recorded as usize]),(5,1,2));
        assert_eq!(record.writer_bins,1);
        assert!(event(&mut book,5,Event::Recorded).is_none());
        assert_eq!(book.late,1);
        let record=event(&mut book,37,Event::Witness).unwrap();
        assert_eq!(record.epoch,21);
        assert_eq!(record.count[Event::Recorded as usize],0);
    }
    #[test]
    fn all_material_bins_and_unrecorded_paths_are_distinct() {
        let mut book=Book::default();
        for bin in 0..1023 {
            for what in [Event::Suppressed,Event::Recorded,Event::Recorded] {
                book.note(4,what,Some(bin));
            }
        }
        for what in [Event::ClaimEpoch, Event::ClaimTable, Event::ClaimRepeat,Event::ClaimOther] {
           book.note(4,what,None);
        }
        let r=event(&mut book,20,Event::Gather).unwrap();
        assert_eq!(r.writer_bins,1023);
        assert_eq!(r.count[Event::Recorded as usize],2046);
        assert_eq!(r.count[Event::Suppressed as usize],1023);
        assert_eq!(r.count[Event::ClaimEpoch as usize],1);
    }
    #[test]
    fn reduced_cadence_is_only_a_diagnostic() {
        assert_eq!(interval(240,false),240);
        assert_eq!(interval(240,true),7);
        assert_eq!(interval(3,true),3);
        assert_eq!(interval(3,false),3);
    }
}
