//! Private lab telemetry. Samples only already-validated compute bindings.
//! Observed on the recording CPU, not evidence of an indirect GPU work count.
use std::sync::{LazyLock, Mutex};
use std::hash::{BuildHasher,RandomState};
use std::collections::HashMap;

pub(crate) fn trace() -> bool {
    crate::pt_config::get().core.trace.is_on()
}

pub(crate) fn short<T: std::hash::Hash>(v: T) -> u32 {
    static SALT: LazyLock<RandomState> = LazyLock::new(RandomState::new);
    SALT.hash_one(v) as u32
}

pub(crate) fn should_log(hash: &str, frame: u64) -> bool {
    if !trace() { return false; }
    static SEEN: LazyLock<Mutex<HashMap<String, u64>>> = LazyLock::new(||Mutex::new(HashMap::new()));
    if frame%300 == 0 || frame%300 == 1 {return true;}
    if frame>300 && frame%60!=0 { return false; }
    let mut seen=SEEN.lock().unwrap_or_else(|e|e.into_inner());
    if !seen.contains_key(hash) {
        seen.insert(hash.to_owned(), frame);
        true
    } else {false}
}

pub(crate) fn describe(resource: usize) -> Option<String> {
    let pin = crate::resource::held_texture(resource)?;
    let copy = crate::resource::host_copy_made(pin.get())?;
    // SAFETY: the strong host copy retains the resource through GetDesc.
    let desc = unsafe { copy.texture.GetDesc() };
    Some(format!("{:08x}.{}x{}.{}", short(resource),desc.Width,desc.Height,desc.Format.0))
}

// Only the laboratory diffuse producers accept a host-supplied scene.
// The sentinel never addresses a title descriptor or changes the shader's raw shifts.
pub(crate) const HOST_SCENE: u8 = 255;
pub(crate) const PRODUCERS: [&str;2] = ["2dc364df5d3278b8","940c2635dc1312f4"];
pub(crate) fn diffuse() -> bool {
    crate::pt_config::get().core.diffuse.is_on()
}
pub(crate) fn observe_native(hash:&str)->bool {
    matches!(hash,"e6d8226a6870f577"|"75aa1158d1443760"|"6bb493a39685ddcc"|"8cb27ccf2d50c606"|
        "17e736204a05a105"|"4078fdca31351a73"|"93c42f4f7bda58eb"|"2fe078146e7045ff"|"4a1a6cda9de2974b"|
        "a53a7977fe762268"|"be14e72d86362031"|"d1644714f77a1cc1"|"655606bde02cfb00"|"0a5d4f9047b3dce4"|
        "b957ea3d24638c72"|"2fc5d11ece80c884"|"5053352ac4370ca1"|"2bed88a03a2f5558"|"cf76630573822d04"|
        "3b4f6eb5edb79848"|"71883e40620a567a"|"63381c3250b287fa"|"ff6fdf23ce0b9048"|"2cc4c197ee29e291"|
        "b48d48f8304e5bd3"|"81c535cf85fd9fd5"|"4031c6c05fa7ec48"|"3c9d23fa83d63d43"|"6547aeeef562cc81"|"0ffd3b911e35e7d0"|"381b0f5373ee35d4"|"d1dd30f425ea54d4")
}

#[derive(Default,Debug)]
struct Scene {
    // Keep only the guest identity, never a host acceleration structure pointer.
    last: Option<(u64,u64)>,
    conflict: Option<u64>,
}
impl Scene {
    fn note(&mut self, frame:u64, title:u64) {
        if title == 0 {return;}
        if let Some((last,addr))=self.last {
            if frame<last {return;}
            if frame==last && title!=addr {self.conflict=Some(frame);}
        }
        self.last=Some((frame,title));
    }
    fn get(&self,frame:u64)->Option<u64>{
        let (last,title)=self.last?;
        let age=frame.checked_sub(last)?;
        // CPU recording on two worker threads may straddle a present.
        // Require a confirmed recent carrier. Re-resolve and pin the CURRENT
        // generation at the consumer; fallback to an empty TLAS for a miss.
        (age<=1 && self.conflict!=Some(last)).then_some(title)
    }
}
static SCENE: Mutex<Scene> = Mutex::new(Scene{last:None,conflict:None});
pub(crate) fn carrier(hash:&str,k:u32,title:Option<u64>) {
    if !diffuse() && !crate::rr::mirror::enabled() {return;}
    let near=matches!((hash,k),
        ("f22a76fcb967ee59"|"6d7fe7745ab9c6d8"|"306e8053bb5c7b83",1)|
        ("41d9434155880e8a"|"3592426e3e9142d8"|"b58eb3ca6ee46427",0));
    if near && let Some(t)=title {
        SCENE.lock().unwrap_or_else(|e|e.into_inner()).note(crate::queue::presented()+1,t);
    }
}
// A verified compute receiver can bind the live TLAS to attest its camera
// during a denoiser transition. The shader's offer token remains zero.
pub(crate) fn warm_carrier()->Option<u64>{
    SCENE.lock().ok()?.get(crate::queue::presented()+1)
}
pub(crate) fn scene()->Option<u64>{
    if (!diffuse() && !crate::rr::mirror::enabled()) || !crate::rr::active_for_lighting() {return None;}
    SCENE.lock().unwrap_or_else(|e|e.into_inner()).get(crate::queue::presented()+1)
}

// Deliberately stricter than absence of disagreement. Require a live carrier
// and no contradicting observation across the entire two-issue interval.
pub(crate) fn prefix_carrier(now:u64,title:u64)->bool {
    title!=0 && crate::rr::guard_enabled() && crate::rr::active_for_lighting() &&
        SCENE.try_lock().is_ok_and(|s|s.get(now)==Some(title) && s.uncontested(now,title,true))
}
// Passive inspection only. Avoid emitting guide-audit notes in the probe.
pub(crate) fn bootstrap_meter_carrier(now:u64,title:u64)->bool {
    title!=0 && crate::rr::guard_enabled() && crate::rr::ready() &&
        SCENE.try_lock().is_ok_and(|s|s.uncontested(now,title,false))
}
// A separate W+A+B proof may bridge an absent duration. Never discard
// contradictory evidence from either of the two live presentation ticks.
pub(crate) fn packet_uncontested(now:u64,title:u64,route:crate::rr::guard::Route,spanned:bool)->bool {
    if title==0 || !route.may_check_packet() {return false;}
    if route == crate::rr::guard::Route::Bootstrap {
        if !crate::rr::guard_enabled() || !crate::rr::ready() {return false;}
    } else if !crate::rr::active_for_lighting(){return false;}
    let Ok(s)=SCENE.lock() else{return false;};
    if crate::rr::guide_audit::enabled() {
        let (f,known)=s.last.unwrap_or_default();
        crate::rr::guide_audit::note(if known==title {"packet_same"} else {"packet_other"},now,0,f);
        if let Some(c)=s.conflict {crate::rr::guide_audit::note("packet_conflict",c,0,now);}
    }
    s.uncontested(now,title,spanned)
}
impl Scene {
    // Include the oldest participating tick when looking for disqualifying
    // evidence. This never permits an older scene lookup or a longer lifetime.
    fn uncontested(&self,now:u64,title:u64,spanned:bool)->bool{
        let veto_from=now.saturating_sub(if spanned {2} else {1});
        self.conflict.is_none_or(|f|f<veto_from) &&
            self.last.is_none_or(|(f,t)|f<veto_from || t==title)
    }
}
#[cfg(test)]
#[test]
fn span_checks_its_first_tick_for_a_contradictory_carrier(){
    let mut s=Scene::default();
    s.note(7,500);
    assert!(s.uncontested(9,500,true));
    assert!(!s.uncontested(9,501,true));
    assert_eq!(s.get(9),None);
    s.note(7,501);
    s.note(8,500);
    assert!(s.uncontested(9,500,false));
    assert!(!s.uncontested(9,500,true));
    assert!(s.uncontested(10,500,true));
}
pub(crate) fn mirror_scene_at(frame:u64)->Option<u64>{
    if !crate::rr::mirror::enabled() || !crate::rr::active_for_lighting() {return None;}
    let state=SCENE.lock().unwrap_or_else(|e|e.into_inner());
    let title=state.get(frame);
    if crate::rr::guide_audit::enabled() {
        crate::rr::guide_audit::note(if title.is_some() {"scene_ok"} else {"scene_miss"},
            frame,0,state.last.map_or(0,|v|v.0));
        if let Some(c)=state.conflict {crate::rr::guide_audit::note("conflict",c,0,frame);}
    }
    if title.is_none() && crate::rr::rays::audit() {
        tracing::info!(frame,carrier=?state.last.map(|a|a.0),conflict=?state.conflict,
            present=crate::queue::presented()+1, "PT_LENS missing scene");
    }
    title
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pt_scene_only_same_or_adjacent() {
        let mut s=Scene::default(); assert_eq!(s.get(4),None);
        s.note(4,0); assert_eq!(s.get(4),None);
        s.note(4,101); assert_eq!(s.get(4),Some(101));assert_eq!(s.get(5),Some(101));
        assert_eq!(s.get(6),None);assert_eq!(s.get(3),None);
        s.note(4,102);assert_eq!(s.get(4),None);assert_eq!(s.get(5),None);
        s.note(5,102);s.note(4,200);assert_eq!(s.get(5),Some(102));
    }
}

#[cfg(test)]
mod controls {
    use super::*;
    #[test]
    fn pt_history_is_only_signalled_with_a_live_diffuse_scene() {
        let original=0x3fu32;
        assert_eq!(history_shift(RESOLVE,original,true,true), original|0x01000000);
        for selector in [(false,false),(true,false),(false,true)] {
            assert_eq!(history_shift(RESOLVE,original,selector.0,selector.1), original);
        }
        assert_eq!(history_shift(PRODUCERS[1],original,true,true),original);
        assert_eq!(history_shift(RESOLVE,0xface1234,true,true),0xface1234);
    }
}

pub(crate) const RESOLVE: &str = "34fb51b8a0312e82";
/// Only this variant's three promoted root SRVs consume bits 0..5. Its table
/// contains no raw SRVs. Other variants retain their full packed bias word.
pub(crate) fn history_shift(hash:&str, packed:u32, enabled:bool, live:bool)->u32 {
    if hash == RESOLVE && packed & !0x3f == 0 && enabled && live {
        packed | 0x0100_0000
    } else {
        packed
    }
}

pub(crate) const SUN:&str="191ecaed66eea3b1";
pub(crate) fn sun()->bool{
    let cfg = crate::pt_config::get();
    cfg.core.diffuse.is_on() && cfg.core.sun.is_on()
}

pub(crate) const LOCAL:&str="559d9f0184e15fe3";
pub(crate) fn local()->bool{
    let cfg = crate::pt_config::get();
    cfg.core.diffuse.is_on() && cfg.core.local.is_on()
}
