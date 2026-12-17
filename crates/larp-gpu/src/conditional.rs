//! Near replay only. Do not make the producer’s normal shader live until
//! the gather itself establishes its camera, as in the control.
use super::{Batches, Range, NearBatch, Key};
impl Batches {
    pub(super) fn inspect(&self,k:Key,vis:(Range,Range),table:Range,bin:u32,
                          ready:&NearBatch) -> Option<u32> {
        if k.frame==0 || k.frame!=self.last || k.frame==u64::MAX ||
            bin>=1023 || table.0%16!=0 || table.1<116 || table!=ready.table ||
            [k.camera,k.gi,k.header,vis.0,vis.1,table].into_iter()
                .any(|(base,n)|base==0 || n==0 || base.checked_add(n).is_none()) { return None; }
        let mut it=self.recent.iter().flatten().filter(|b|
            b.key.header==k.header && b.key.frame.abs_diff(k.frame)<=1 &&
                (b.visible.is_none() || b.visible==Some(vis)));
        let b=it.next()?;
        if it.next().is_some() || b.token==0 || b.token!=self.serial || b.token!=ready.epoch ||
            b.visible!=Some(vis) || b.camera.is_some() || b.material_gi.is_some() ||
            b.key.frame!=k.frame || b.conflict || b.scene.0==0 || b.scene.1==0 { return None; }
        let id=(k.camera,k.gi);
        // Preserve a conflicting observation for the actual command. Even a
        // duplicate bin may give evidence against an earlier provisional ID.
        if b.conditional.is_none_or(|previous|previous==id) &&
            (ready.bins[(bin/64) as usize] & (1u64<<(bin%64)))!=0 {return None;}
        Some(b.token)
    }
    pub(super) fn commit(&mut self,k:Key,vis:(Range,Range),table:Range,bin:u32,epoch:u32,
                         ready:&mut NearBatch) -> bool {
        if self.inspect(k,vis,table,bin,ready)!=Some(epoch){return false;}
        let Some(b)=self.recent[(epoch&1) as usize].as_mut() else{return false;};
        if b.token!=epoch {return false;}
        if b.conditional.is_some_and(|id|id!=(k.camera,k.gi)){
            b.conflict=true;
            return false;
        }
        if !ready.claim(epoch,table,bin){return false;}
        b.conditional=Some((k.camera,k.gi));
        true
    }
}
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(||{
        let mq = &crate::pt_config::get().material_queue;
        let ok=mq.early_private.is_on() &&
            !mq.exact_replay.is_present() &&
            super::publication::enabled() && super::publication_v3_profile() &&
            super::near() && super::retry_requested();
        if ok {tracing::info!("PT_EARLY_PRIVATE verified conditional replay");}
        ok
    })
}
// The only additional visible profile is the quiet exact-seed pair, and only
// on request. The same signed GPU tuple and retry PSO are still required.
#[cfg(test)]
fn permit(env: impl Fn(&str) -> Option<String>) -> bool {
    [("RECOVER_MATERIALS","1"), ("EXACT_REPLAY","1"), ("RR_GUARD","1"),
     ("RETRY","1"), ("SECOND","receipt"), ("TRACE","0")]
        .iter().all(|&(key, v)| env(key).as_deref()==Some(v)) &&
    matches!(env("HIDDEN").as_deref(), None | Some("1")) &&
    ["PUBLICATION","EARLY_PRIVATE","STRATA","TRANSFER","TEMPORAL_OFFER",
     "TEMPORAL_SHADE","HISTORY3","TRACK_WRITERS","TRACK_UNPAIRED","LIVE_RAYS",
     "RR_OWNERSHIP3","RR_PREFIX_AUDIT","RR_GUIDE_AUDIT"]
        .iter().all(|key|env(key).is_none())
}
pub(crate) fn play() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        let mq = &cfg.material_queue;
        let rr = &cfg.ray_reconstruction;
        let d = &cfg.diagnostics;
        use larp_pt_contract::config::Flag;
        mq.recover_materials.is_on()
            && mq.exact_replay.is_on()
            && rr.guard.is_on()
            && mq.retry.is_on()
            && mq.second.map(|s| s.name()) == Some("receipt")
            && cfg.core.trace == Flag::Off
            && matches!(cfg.live_window.hidden, Flag::Unset | Flag::On)
            && !mq.publication.is_present()
            && !mq.early_private.is_present()
            && !mq.strata.is_present()
            && !mq.transfer.is_present()
            && !mq.temporal_offer.is_present()
            && !mq.temporal_shade.is_present()
            && !mq.history3.is_present()
            && !d.track_writers.is_present()
            && !d.track_unpaired.is_present()
            && cfg.live_window.live_rays.is_none()
            && !rr.ownership3.is_present()
            && !d.rr_prefix_audit.is_present()
            && !d.rr_guide_audit.is_present()
    })
}
#[cfg(test)]
mod private_control_tests {
    use super::*;
    use std::collections::BTreeMap;
    fn admit(values: &BTreeMap<&str,&str>) -> bool {
        permit(|k| values.get(k).copied().map(String::from))
    }
    #[test]
    fn private_play_defaults_stay_inactive() {
        assert!(!admit(&BTreeMap::new()));
        assert!(!admit(&BTreeMap::from([("RECOVER_MATERIALS","1")])));
    }
    #[test]
    fn private_play_rejects_incomplete_and_mixed_inputs() {
        let mut v=BTreeMap::from([("RECOVER_MATERIALS","1"),("EXACT_REPLAY","1"),
            ("RR_GUARD","1"),("RETRY","1"),("SECOND","receipt"),("TRACE","0")]);
        assert!(admit(&v));
        for k in v.clone().into_keys() {
            let val=v.remove(k).unwrap();
            assert!(!admit(&v),"{k}");
            for x in ["","0","1","on","off","true","receipt","core","core-receipt"] {
                v.insert(k,x);
                assert_eq!(admit(&v),val==x,"{k} {x}");
            }
            v.insert(k,val);
        }
        for k in ["PUBLICATION","EARLY_PRIVATE","STRATA","TRANSFER","TEMPORAL_OFFER",
                   "TEMPORAL_SHADE","HISTORY3","TRACK_WRITERS","TRACK_UNPAIRED","LIVE_RAYS",
                   "RR_OWNERSHIP3","RR_PREFIX_AUDIT","RR_GUIDE_AUDIT"] {
            for val in ["","0","1"] {
                v.insert(k,val);
                assert!(!admit(&v),"{k} {val}");
                v.remove(k);
            }
        }
        v.insert("HIDDEN","1");
        assert!(admit(&v)); // allow the separate offscreen comparator
        v.insert("HIDDEN","0");
        assert!(!admit(&v));
    }
}

fn select_retry(name: &str, two: bool) -> Option<&'static str> {
    if two && super::split_name(name) { return Some("pen-8rq-split"); }
    if two && matches!(name,"receiptmeter"|"receiptshare"|"initial"|"initialemitters"|"pairedsky"|"receiptzcamera"|"receiptzwitness"|"receiptzmeter"|"receiptwmeter"|"receiptwquiet") {return Some("pen-8r");}
    if name != "receipt" {
        return None;
    }
    Some(if two { "pen-8r" } else { "pen-8q-second" })
}

// The diagnostic and quiet gates deliberately do not accept one another.
// Only use the approved signed manifest rows whose G programs compare the returned
// seed. Pack validation checks the full W/A/B and near-program identities.
fn exact_profile() -> Option<&'static str> {
    static EXPECTED: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *EXPECTED.get_or_init(|| {
        let cfg = crate::pt_config::get();
        let mq = &cfg.material_queue;
        if !mq.exact_replay.is_on()
            || !(cfg.live_window.hidden.is_on() || play())
            || !cfg.ray_reconstruction.guard.is_on()
            || mq.early_private.is_present()
            || mq.publication.is_present()
            || !super::retry_requested()
            || !super::near()
            || !super::near_pack()?.wide
        {
            return None;
        }
        let p = super::pack()?;
        let (name, two) = super::second_identity(p.retry_id?)?;
        let expected = select_retry(name, two)?;
        if two != p.two_offer {
            return None;
        }
        Some(expected)
    })
}

#[inline]
pub(crate) fn armed() -> bool {
    let expected = if enabled() { "pen-8rx3" } else if let Some(name) = exact_profile() {
        name
    } else {
        return false;
    };
    // PROGRAM is filled after the pack is loaded. An absent or fallback retry
    // cannot enable a reservation, and absence must not be cached.
    crate::rt::pt_predict::started_retry() == Some(expected)
}

pub(crate) fn recorded(epoch: u32, bin: u32, ok: bool) {
    if exact_profile().is_none() {
        return;
    }
    use std::sync::atomic::{AtomicU64, Ordering};
    static ACCEPTED: AtomicU64 = AtomicU64::new(0);
    static LOST: AtomicU64 = AtomicU64::new(0);
    let total = if ok { &ACCEPTED } else { &LOST }.fetch_add(1, Ordering::Relaxed) + 1;
    if total == 1 || total.is_multiple_of(512) {
        tracing::info!(epoch,bin,ok,total,"PT_EXACT_REPLAY recorded");
    }
}

#[cfg(test)]
#[test]
fn quiet_retry_must_belong_to_a_certified_receipt_pair() {
    let mut seen = [false; 2];
    for &(name, two, keys) in super::SECOND_ROWS {
        let id = blake3::Hash::from_hex(keys[0]).unwrap();
        let (tag, mode) = super::second_identity(id).unwrap();
        let retry = select_retry(tag, mode);
        if name == "receipt" {
            assert!(!seen[usize::from(two)]);
            seen[usize::from(two)] = true;
            assert_eq!(retry, Some(if two { "pen-8r" } else { "pen-8q-second" }));
        } else if matches!(name, "split"|"splitmeter"|"splitshare"|"splitreplay"|"splitreplaymeter"|"splitreplayw"|"splitreplaywsharc"|"splitreplaywsharcmeter"|"splitreplaywemissive"|"splitreplaywemissivemeter"|"splitreplaywemissivenee"|"splitreplaywemissiveneemeter"|"splitreplaywemissiveneeintfix"|"splitreplaywemissivev3intfix"|"splitreplaywemissivev3intfix2"|"splitreplaywemissivev3hs2"|"splitzcamera"|"splitzwitness"|"splitzmeter"|"splitwmeter"|"splitwquiet") {
            assert!(two);
            assert_eq!(retry,Some("pen-8rq-split"));
            assert_eq!(select_retry(name,false),None);
        } else if matches!(name, "receiptmeter"|"receiptshare"|"initial"|"initialemitters"|"pairedsky"|"receiptzcamera"|"receiptzwitness"|"receiptzmeter"|"receiptwmeter"|"receiptwquiet") {
            assert!(two);
            assert_eq!(retry,Some("pen-8r"));
            assert_eq!(select_retry(name,false),None);
        } else {
            assert_eq!(retry, None);
        }
    }
    assert_eq!(seen, [true, true]);
}

// All producer ranges are taken from the original observation. A plan
// is inert until claim() repeats the eligibility test under both locks.
#[derive(Clone,Copy)]
pub(crate) struct Plan{
    k:Key,vis:(Range,Range),
    pub(crate) table:Range,pub(crate) bin:u32,pub(crate) epoch:u32,pub(crate) param:u32,
}
pub(super) fn candidate(b:&Batches,k:Key,vis:Option<(Range,Range)>,
                        bin:u32,table:Range,param:u32)->Option<Plan>{
    let vis=vis?;
    let ready=super::near_batches();
    if crate::frame::current()!=k.frame{return None;}
    let epoch=b.inspect(k,vis,table,bin,&ready[(b.serial&3) as usize])?;
    Some(Plan{k,vis,epoch,param,table,bin})
}

impl Plan{
    pub(crate) fn claim(self,epoch:u32,table:Range,bin:u32)->bool{
        if epoch!=self.epoch || table!=self.table || bin!=self.bin ||
            !crate::rr::active_for_lighting() || !armed(){return false;}
        let Ok(mut b)=super::STATE.lock() else{return false;};
        let mut ready=super::near_batches();
        let ok=crate::frame::current()==self.k.frame &&
            b.commit(self.k,self.vis,table,bin,epoch,&mut ready[(epoch&3) as usize]);
        drop(ready);
        drop(b);
        if ok && enabled() {tracing::info!(epoch,bin,"PT_EARLY_PRIVATE reserved");}
        ok
    }
}
pub(crate) fn bound(epoch:u32,hash:&str) {
    if epoch==0 || !enabled(){return;}
    let live=super::STATE.lock().ok().is_some_and(|b|
        b.recent.iter().flatten().any(|s|s.token==epoch && s.conditional.is_some() &&
                                      s.camera.is_some() && !s.conflict));
    if live {tracing::info!(epoch,hash,"PT_EARLY_PRIVATE bound");}
}
