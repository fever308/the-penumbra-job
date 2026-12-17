//! Optional, validated PT shader overlays. Never written into the normal shader cache.
//! Matches the complete host program, including the original promoted-view layout.
//! Only matching programs can acquire the two additional root arguments.
use std::path::{Path, PathBuf};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};
#[path = "pt_publication.rs"]
pub(crate) mod publication;
#[path="conditional.rs"]
pub(crate) mod conditional;
const TRACE: &str = "f22a76fcb967ee59";
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Role {
    Witness,
    Producer { camera: u8, visibility: u8 },
    Gather,
}
impl Role {
    fn parse(id: &str, kind: &str, cam: u8, vis: u8) -> Option<Self> {
        if id.len() != 16
            || !id
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        {
            return None;
        }
        match kind {
            "W" if id == TRACE && cam == 0 && vis == 0 => Some(Self::Witness),
            "G" if crate::pt::PRODUCERS.contains(&id) && cam == 0 && vis == 0 => Some(Self::Gather),
            "P" if id != TRACE
                && !crate::pt::PRODUCERS.contains(&id)
                && (8..=15).contains(&cam)
                && (4..=9).contains(&vis) =>
            {
                Some(Self::Producer {
                    camera: cam,
                    visibility: vis,
                })
            }
            _ => None,
        }
    }
}
#[derive(Clone)]
struct Entry {
    role: Role,
    before: blake3::Hash,
    after: blake3::Hash,
    file: PathBuf,
}
struct Pack {
    two_offer:bool,
    reuse:bool,
    probe:bool,
    paired:bool,
    live: Option<&'static str>,
    retry_id: Option<blake3::Hash>,
    plan: Option<larp_pt_contract::VerifiedPackPlan>,
    shaders: HashMap<String, Entry>,
}
fn parse_manifest(dir: &Path, data: &str) -> Option<Pack> {
    let mut shaders = HashMap::new();
    for row in data.lines() {
        let mut it = row.split_ascii_whitespace();
        let (id, kind, cam, vis) = (
            it.next()?,
            it.next()?,
            it.next()?.parse().ok()?,
            it.next()?.parse().ok()?,
        );
        let before = blake3::Hash::from_hex(it.next()?).ok()?;
        let after = blake3::Hash::from_hex(it.next()?).ok()?;
        if it.next().is_some() || before == after {
            return None;
        }
        let role = Role::parse(id, kind, cam, vis)?;
        let file = dir.join(format!("{id}.dxil"));
        if shaders
            .insert(
                id.into(),
                Entry {
                    role,
                    before,
                    after,
                    file,
                },
            )
            .is_some()
        {
            return None;
        }
    }
    if !shaders.contains_key(TRACE)
        || !crate::pt::PRODUCERS
            .iter()
            .all(|h| shaders.contains_key(*h))
        || shaders.len() < 4
        || shaders.len() > 2048
    {
        return None;
    }
    // Hash the exact data parsed above, without reopening the manifest.
    let retry_id = Some(blake3::hash(data.as_bytes()));
    Some(Pack { shaders, retry_id, plan: None, live:None,two_offer:false,reuse:false,probe:false,paired:false })
}

fn pinned_profile_id(p: &Pack) -> Option<String> {
    if let Some(id) = p.retry_id
        && let Some((name, two)) = second_identity(id)
    {
        return Some(if two {
            format!("second-{name}")
        } else {
            format!("second-{name}-single")
        });
    }
    if let Some(name) = p.live {
        return Some(format!("live-{name}"));
    }
    if p.reuse {
        return Some("reuse-audit".to_owned());
    }
    if p.two_offer {
        return match two_offer_mark(p) {
            Some(m) if m == PUBLICATION_V3_MARK => Some("publication-v3".to_owned()),
            Some(m) if m == PUBLICATION_V2_MARK => Some("publication-v2".to_owned()),
            Some(m) if m == PUBLICATION_MARK => Some("publication-v1".to_owned()),
            Some(m) if m == STRATA_MARK => Some("strata".to_owned()),
            Some(m) if m == TEMPORAL_SHADE_MARK => Some("temporal-shade".to_owned()),
            Some(m) if m == TEMPORAL_OFFER_MARK => Some("temporal-offer".to_owned()),
            Some(m) if m == TRANSFER_MARK => Some("transfer".to_owned()),
            Some(m) if m == TWO_QUIET_MARK => Some("two-quiet".to_owned()),
            Some(m) if m == TWO_OFFER_MARK => Some("two-offer".to_owned()),
            _ => None,
        };
    }
    None
}

fn flag_str(flag: larp_pt_contract::config::Flag) -> Option<&'static str> {
    match flag {
        larp_pt_contract::config::Flag::On => Some("1"),
        larp_pt_contract::config::Flag::Off => Some("0"),
        larp_pt_contract::config::Flag::Unset => None,
    }
}

fn pack() -> Option<&'static Pack> {
    static PACK: OnceLock<Option<Pack>> = OnceLock::new();
    PACK.get_or_init(|| {
        let cfg = crate::pt_config::get();
        if !crate::pt::diffuse() || !cfg.material_queue.material.is_on() {
            return None;
        }
        let pack_root = PathBuf::from(std::env::var_os("LARP_SHADER_REPLACE")?);
        let dir = pack_root.join("pt-native");
        let data = std::fs::read_to_string(dir.join("manifest.txt")).ok()?;
        let result = parse_manifest(&dir, &data).and_then(|mut p| {
            p.live = verify_live(&p,&dir)?;
            (p.probe,p.paired) = verify_probe(&p,&dir)?;
            p.reuse = verify_reuse(&p,&dir)?;
            p.two_offer = verify_two_offer(&p,&dir)?;
            let profile_id = pinned_profile_id(&p);
            match crate::pt_config::verify_pack_contract(
                &pack_root,
                &dir,
                profile_id.as_deref(),
                data.as_bytes(),
            ) {
                Ok(plan) => {
                    tracing::info!(
                        profile = plan.profile_id(),
                        allocation_bytes = plan.allocation_bytes(),
                        feature_mask = format_args!("{:#06x}", plan.feature_mask()),
                        helpers = plan.helper_count(),
                        files = plan.file_count(),
                        "PT contract verified pack plan"
                    );
                    p.plan = Some(plan);
                }
                Err(err) => {
                    tracing::warn!(
                        profile = ?profile_id,
                        %err,
                        "PT pack rejected by contract (fail-closed, no generic fallback)"
                    );
                    return None;
                }
            }
            if p.two_offer {tracing::info!("PT_TWO_OFFER verified overlay");}
            if p.reuse {tracing::info!("PT_REUSE verified overlay");}
            if p.probe {tracing::info!("PT_PASS verified overlay");}
            if let Some(name)=p.live {tracing::info!(name,"PT_LIVE verified overlay");}
            Some(p)
        });
        tracing::info!(
            entries = result.as_ref().map_or(0, |p| p.shaders.len()),
            "PT_MATERIAL overlay index"
        );
        result
    })
    .as_ref()
}

pub(crate) fn verified_plan() -> Option<&'static larp_pt_contract::VerifiedPackPlan> {
    pack()?.plan.as_ref()
}
pub(crate) fn overlay(hash: &str, dxil: &[u8]) -> Option<(Role, Arc<[u8]>)> {
    let validated=pack()?;
    let entry = validated.shaders.get(hash)?;
    if (validated.reuse || validated.two_offer) && !crate::rt::pt_predict::enabled() {return None;}
    if validated.probe && (!crate::rt::pt_predict::enabled() || !crate::rt::pt_predict::probe4()) {return None;}
    if validated.live.is_some() && (!crate::rt::pt_predict::enabled() || !crate::rt::pt_predict::live20()) {return None;}
    if entry.file.with_file_name("near-v1").exists() && !near(){return None;}
    if entry.role==Role::Gather && !replay() && entry.file.with_file_name("replay-v1").exists(){
        return None;
    }
    if entry.role==Role::Gather && ((!environment() && entry.file.with_file_name("environment-v1").exists())
        || (!expanded() && entry.file.with_file_name("escape-v2").exists())){
        return None;
    }
    if (entry.role==Role::Gather || entry.role==Role::Witness) && !witnessed()
        && entry.file.with_file_name("witness-v3").exists(){return None;}
    if blake3::hash(dxil) != entry.before {
        tracing::warn!(hash, "PT_MATERIAL original changed; skipped");
        return None;
    }
    let data = std::fs::read(&entry.file).ok()?;
    if data.len() < 32 || &data[..4] != b"DXBC" || blake3::hash(&data) != entry.after {
        tracing::warn!(hash, "PT_MATERIAL output changed; skipped");
        return None;
    }
    tracing::info!(hash,role=?entry.role,"PT_MATERIAL program matched");
    Some((entry.role, data.into()))
}

type Range = (u64, u64);
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key {
    frame: u64,
    header: Range,
    gi: Range,
    camera: Range,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Batch {
    key: Key,
    token: u32,
    visible: Option<(Range, Range)>,
    scene: (u64, u64),
    // P and G bind the same view. W and G use the same probe constants.
    // P reads a distinct lighting block, common to its material variants.
    camera: Option<Range>,
    material_gi: Option<Range>,
    conditional: Option<(Range,Range)>,
    conflict: bool,
}
#[derive(Default)]
struct Batches {
    recent: [Option<Batch>;2],
    serial: u32,
    last: u64,
}

impl Batches {
    fn audit_writer(&self,k:Key,vis:Option<(Range,Range)>) -> Option<(u32,publication::Event)> {
        use publication::Event::*;
        let both=vis?;
        // Ambiguous addresses or observations too far away cannot be
        // assigned a diagnosis. Look only at the current two live batches.
        let mut it=self.recent.iter().flatten()
            .filter(|b|b.key.header==k.header && b.key.frame.abs_diff(k.frame)<=1);
        let a=it.next()?;
        let b=it.next();
        let r=match (a.visible==Some(both),b.is_some_and(|x|x.visible==Some(both))) {
            (true,false)=>a,
            (false,true)=>b?,
            (false,false) if b.is_none() && a.visible.is_none()=>a,
            _=>return None,
        };
        let outcome=if k.frame==0 || k.frame.saturating_add(1)<self.last {TooOld}
            else if r.conflict {Conflict}
            else if r.visible.is_none() {AwaitingWitness}
            else if r.camera.is_none() {AwaitingGather}
            else if r.camera!=Some(k.camera) {OtherCamera}
            else if r.material_gi.is_some_and(|g|g!=k.gi) {OtherGi}
            else {Ambiguous};
        Some((r.token,outcome))
    }
    /// Retire exactly the oldest fully delivered pair on a repeated presentation.
    /// An intervening, independently proven W + A + B must have used the other slot.
    /// No camera, material or previous token is attached to the next witness.
    fn retire_delivered(&mut self, k:Key, pair:crate::rt::pt_predict::policy::Pair)->bool {
        let token=pair.current.token;
        let Some(next)=pair.current.serial.checked_add(1) else {return false;};
        if self.serial!=token || token>=0x7fff_ffff || self.last!=k.frame ||
           !pair.eligible(k.frame,next) {return false;}
        let i=(pair.prior.token as usize)&1;
        let (Some(old),Some(new))=(self.recent[i],self.recent[1-i]) else {return false;};
        if old.token!=pair.prior.token || new.token!=token ||
           // Compare origins to origins. Either W may submit one tick later.
           old.key.frame.checked_add(1)!=Some(k.frame) || new.key.frame!=k.frame ||
           old.key.header!=k.header || old.key.gi!=k.gi ||
           new.key.header!=pair.earlier.header || new.key.gi!=pair.earlier.gi ||
           (new.key.header==old.key.header && new.key.gi==old.key.gi) ||
           [old,new].iter().any(|b|b.conflict || b.visible.is_none() || b.camera.is_none()) {return false;}
        self.recent[i]=None;
        true
    }
}
impl Batches {
    fn observe(
        &mut self,
        key: Key,
        role: Role,
        visible: Option<(Range, Range)>,
        scene: Option<(u64, u64)>,
    ) -> u32 {
        // Multiple command lists record asynchronously. Never identify rays
        // by CPU recording order or by frame number alone.
        if key.frame == 0 || key.frame.saturating_add(1)<self.last {
            return 0;
        }
        self.last=self.last.max(key.frame);
        let recent=|b:&Batch| b.key.header==key.header && b.key.frame.abs_diff(key.frame)<=1;
        if matches!(role,Role::Producer{..}) {
            if visible.is_none() {return 0;}
            let mut matches=self.recent.iter_mut().flatten().filter(|b|
                !b.conflict && recent(b) && b.visible == visible && b.camera==Some(key.camera));
            let Some(b)=matches.next() else{return 0;};
            if matches.next().is_some() || b.material_gi.is_some_and(|x|x!=key.gi) {return 0;}
            b.material_gi=Some(key.gi);
            return b.token;
        }
        let Some(scene)=scene else{return 0;};
        if role==Role::Witness && visible.is_none(){return 0;}
        let found=self.recent.iter().position(|b|b.as_ref().is_some_and(|b|
            recent(b) && b.key.gi==key.gi));
        let index=if let Some(i)=found {i} else {
            if self.serial==0x7fff_ffff {return 0;}
            self.serial+=1;
            let i=(self.serial as usize)&1;
            self.recent[i]=Some(Batch {key,token:self.serial,visible:None,scene,camera:None,
                                      material_gi:None,conditional:None,conflict:false});
            i
        };
        let Some(b)=self.recent[index].as_mut() else{return 0;};
        if b.conflict || b.scene!=scene ||
            (role==Role::Witness && b.visible.is_some()) ||
            (role==Role::Gather && b.camera.is_some_and(|x|x!=key.camera)) {
            b.conflict=true;
            return 0;
        }
        if role==Role::Gather && let Some((camera,gi))=b.conditional {
            if key.camera!=camera || b.material_gi.is_some_and(|v|v!=gi) {
                b.conflict=true;
                return 0;
            }
            b.material_gi=Some(gi);
        }
        b.key.frame=b.key.frame.min(key.frame);
        if role==Role::Witness { b.visible=visible; }
        else { b.camera=Some(key.camera); }
        b.token
    }
}
static STATE:Mutex<Batches>=Mutex::new(Batches{recent:[None;2],serial:0,last:0});
pub(crate) fn packet_live(token:u32,scene:(u64,u64))->bool {
    token!=0 && STATE.lock().ok().is_some_and(|b|b.recent.iter().flatten().any(|v|
        v.token==token && !v.conflict && v.scene==scene && v.visible.is_some() && v.camera.is_some()))
}
#[path = "unpaired.rs"]
mod unpaired;
pub(crate) fn token(
    hash: &str,
    role: Role,
    range: impl Fn(u8, u8) -> Option<Range>,
    scene: Option<(u64,u64)>,
    mut audit: Option<&mut u64>,
    plan:Option<(u32,u32,&mut Option<conditional::Plan>)>,
) -> u32 {
    let track=role==Role::Gather && conditional::enabled();
    let scan_unpaired = unpaired::enabled();
    let frame = crate::frame::current();
    let (h, g, c, v, dir) = match role {
        Role::Witness => (
            range(1, 7),
            range(0, 28),
            range(1, 5),
            range(1, 11),
            range(0, 7),
        ),
        Role::Producer { camera, visibility } => (
            range(0, 77),
            range(0, 49),
            range(1, camera),
            range(1, visibility),
            range(0, 12),
        ),
        Role::Gather => (range(0, 35), range(0, 28), range(1, 3), None, None),
    };
    let seen = scene;
    let visible = v.zip(dir);
    let table=if plan.is_some() && matches!(role,Role::Producer{..}) {range(0,36)} else {None};
    // DIAGNOSTIC. Fields are presence, exact predicates, and origin tick only.
    if let Some(out)=audit.as_deref_mut() {
        *out=(frame<<32) | u64::from(h.is_some()) | (u64::from(g.is_some())<<1)
          | (u64::from(c.is_some())<<2) | (u64::from(v.is_some())<<3)
          | (u64::from(dir.is_some())<<4) | (u64::from(seen.is_some())<<5);
    }
    let stamp = if let (Some(header), Some(gi), Some(camera)) = (h, g, c)
        && (visible.is_some() || role == Role::Gather)
        && (seen.is_some() || matches!(role, Role::Producer { .. }))
    {
        // Acquire the input snapshot before locking the batch table. A recording
        // observed twice has no proof unless the earlier two RR calls completed.
        let order=if role==Role::Witness {
            crate::rt::pt_predict::input_window(frame,gi,header)
        }else{None};
        let mut state=STATE.lock().unwrap_or_else(|e| e.into_inner());
        // Same lock and the same pre-observation state. Never call the diagnostic
        // ring while holding the material mutex. observe() remains authoritative.
        if let Some(out)=audit.as_deref_mut() {
            *out|=1u64<<6;
            *out|=u64::from(frame==0 || frame.saturating_add(1)<state.last)<<7;
            *out|=u64::from(state.serial==0x7fff_ffff)<<8;
            if let Some(b)=state.recent.iter().flatten().find(|b|
                b.key.header==header && b.key.gi==gi && b.key.frame.abs_diff(frame)<=1) {
                *out|=1u64<<9;
                *out|=u64::from(b.conflict)<<10;
                *out|=u64::from(Some(b.scene)!=seen)<<11;
                *out|=u64::from(role==Role::Witness && b.visible.is_some())<<12;
                *out|=u64::from(role==Role::Gather && b.camera.is_some_and(|x|x!=camera))<<13;
            }
        }
        let key=Key{frame,header,gi,camera};
        let retired=order.is_some_and(|p|state.retire_delivered(key,p));
        let reserved=if role==Role::Gather && track {
            state.recent.iter().flatten().find(|b|
                b.conditional.is_some() && b.key.header==key.header && b.key.gi==key.gi &&
                b.key.frame.abs_diff(key.frame)<=1).map(|b|b.token)
        }else{None};
        let result=state.observe(key,role,visible,seen);
        if result==0 && let Some((bin,param,out))=plan && let Some(table)=table {
            *out=conditional::candidate(&state,key,visible,bin,table,param);
        }
        let record=if publication::enabled(){
            use publication::Event;
            match role {
                Role::Witness=>Some((result,Event::Witness)),
                Role::Gather=>Some((result,Event::Gather)),
                Role::Producer{..} if result!=0=>Some((result,Event::Producer)),
                Role::Producer{..} => state.audit_writer(key,visible),
            }
        } else {None};
        // Record accepted W/G identity and only otherwise unassigned rejections.
        // A private nonblocking observer uses the existing STATE order. It can
        // neither issue a token nor change the original diagnostic or plan.
        let observation = if scan_unpaired {
            unpaired::note(&state, key, role, visible, result, record.is_none())
        } else { None };
        drop(state);
        if let Some(report) = observation { report.emit(); }
        if let Some(epoch)=reserved {
            tracing::info!(epoch,matched=(result==epoch),"PT_EARLY_PRIVATE consumer");
        }
        if let Some((epoch,event))=record {publication::note(epoch,event,None);}
        if retired && crate::rr::guide_audit::enabled() {
            tracing::info!(frame,token=result,"PT_ORDERED retired delivered pair");
        }
        result
    } else {
        if scan_unpaired && matches!(role, Role::Producer { .. }) {
            unpaired::missing(frame, [h.is_some(), g.is_some(), c.is_some(), v.is_some(), dir.is_some()]);
        }
        0
    };
    if crate::pt::trace() && (frame % 240 < 2 || frame < 3) {
        let code = |a: Option<Range>| a.map_or(0, crate::pt::short);
        tracing::info!(
            frame,
            hash,
            stamp,
            h = code(h),
            gi = code(g),
            cam = code(c),
            v = code(v),
            dir = code(dir),
            scene = code(seen),
            "PT_MATERIAL alias"
        );
    }
    stamp
}

#[cfg(test)]
mod conditional_tests {
    use super::*;
    const P:Role=Role::Producer{camera:9,visibility:5};
    const VIS:(Range,Range)=((400,72),(900,128));
    const T:Range=(4096,232);
    const SC:Option<(u64,u64)>=Some((700,201));
    fn key(f:u64)->Key {Key{frame:f,header:(70,6),gi:(1000,12),camera:(90,82)}}
    fn writer()->Key {Key{gi:(300,30),..key(12)}}
    fn begin()->Batches {
        let mut b=Batches::default();
        assert_eq!(b.observe(Key{camera:(80,52),..key(12)},Role::Witness,Some(VIS),SC),1);
        b
    }
    fn table()->NearBatch {NearBatch{epoch:1,table:T,..Default::default()}}
    #[test] fn normal_stays_closed_until_consumers_agree(){
        let mut b=begin();
        let mut n=table();
        assert_eq!(b.observe(writer(),P,Some(VIS),None),0);
        let before=b.recent;
        assert_eq!(b.inspect(writer(),VIS,T,6,&n),Some(1));
        assert_eq!(before,b.recent);
        assert!(b.commit(writer(),VIS,T,6,1,&mut n));
        assert!(b.recent[1].unwrap().camera.is_none());
        assert!(!n.claim(1,T,6));
        assert_eq!(b.inspect(writer(),VIS,T,6,&n),None);
        assert_eq!(b.inspect(writer(),VIS,T,7,&n),Some(1));
        assert_eq!(b.observe(writer(),P,Some(VIS),None),0);
        assert_eq!(b.observe(key(12),Role::Gather,None,SC),1);
        assert_eq!(b.observe(key(12),Role::Gather,None,SC),1);
        assert_eq!(b.inspect(writer(),VIS,T,8,&n),None);
        assert_eq!(b.observe(writer(),P,Some(VIS),None),1);
        assert_eq!(b.observe(Key{gi:(111,222),..writer()},P,Some(VIS),None),0);
    }
    #[test] fn late_camera_conflict_cannot_read_early_cache(){
        let mut b=begin();
        assert!(b.commit(writer(),VIS,T,4,1,&mut table()));
        assert_eq!(b.observe(Key{camera:(91,82),..key(12)},Role::Gather,None,SC),0);
        assert!(b.recent[1].unwrap().conflict);
        assert_eq!(b.observe(key(12),Role::Gather,None,SC),0);
        assert_eq!(b.observe(writer(),P,Some(VIS),None),0);
        assert_eq!(b.inspect(writer(),VIS,T,8,&table()),None);
    }
    #[test] fn unconfirmed_inputs_never_write(){
        let mut b=begin();
        let blank=b.recent;
        let q=writer();
        for other in [Key{frame:11,..q},Key{frame:13,..q},Key{header:(70,22),..q},Key{camera:(0,55),..q},Key{gi:(10,0),..q}]{
            assert_eq!(b.inspect(other,VIS,T,6,&table()),None);
        }
        assert_eq!(b.inspect(q,(VIS.1,VIS.0),T,6,&table()),None);
        assert_eq!(b.inspect(q,VIS,T,1023,&table()),None);
        assert_eq!(b.inspect(q,VIS,(4096,224),6,&table()),None);
        assert_eq!(b.inspect(q,VIS,T,6,&NearBatch::default()),None);
        assert_eq!(b.recent,blank);
        b.recent[0]=b.recent[1];
        b.recent[0].as_mut().unwrap().token=2;
        assert_eq!(b.inspect(q,VIS,T,6,&table()),None);
        b.recent[0]=None;
        assert!(b.commit(q,VIS,T,6,1,&mut table()));
        for other in [Key{camera:(91,82),..q},Key{gi:(305,30),..q}] {
            for bin in [6,9] {
                let mut clash=begin();let mut n=table();
                assert!(clash.commit(q,VIS,T,6,1,&mut n));
                let previous=n.bins;
                assert_eq!(clash.inspect(other,VIS,T,bin,&n),Some(1));
                assert!(!clash.commit(other,VIS,T,bin,1,&mut n));
                assert_eq!(n.bins,previous);
                assert!(clash.recent[1].unwrap().conflict);
                assert_eq!(clash.observe(key(12),Role::Gather,None,SC),0);
            }
        }
        assert_eq!(b.observe(key(12),Role::Gather,None,Some((200,201))),0);
        assert_eq!(b.inspect(q,VIS,T,8,&table()),None);
    }
    #[test] fn does_not_attach_to_the_previous_frame(){
        let mut b=begin();
        assert_eq!(b.observe(Key{header:(99,222),..key(13)},Role::Witness,Some(VIS),SC),2);
        assert_eq!(b.inspect(writer(),VIS,T,6,&table()),None);
        let mut b=begin();
        assert!(b.commit(writer(),VIS,T,6,1,&mut table()));
        assert_eq!(b.observe(Key{gi:(991,222),..key(12)},Role::Gather,None,SC),2);
        assert_eq!(b.observe(writer(),P,Some(VIS),None),0);
    }
    #[test] fn commit_rechecks_the_exact_ticket(){
        for bad in 0..8 {
            let mut b=begin(); let mut n=table(); let q=writer();
            assert_eq!(b.inspect(q,VIS,T,2,&n),Some(1));
            match bad{
                0=>assert_eq!(b.observe(key(12),Role::Gather,None,SC),1),
                1=>assert_eq!(b.observe(Key{camera:(91,82),..key(12)},Role::Gather,None,SC),1),
                2=>b.recent[1]=None,
                3=>n.epoch=5,
                4=>n.table.1+=16,
                5=>assert!(n.claim(1,T,2)),
                6=>b.recent[1].as_mut().unwrap().conflict=true,
                _=>{}
            }
            let prev=b.recent;let claimed=n.bins;
            assert!(!b.commit(q,VIS,T,2,if bad==7{2}else{1},&mut n));
            assert_eq!(prev,b.recent);
            assert_eq!(claimed,n.bins);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const WRITER: Role = Role::Producer {
        camera: 10,
        visibility: 6,
    };
    fn key(f: u64) -> Key {
        Key {
            frame: f,
            header: (20, 44),
            gi: (40, 66),
            camera: (90, 100),
        }
    }
    #[test]
    fn pt_material_only_admits_well_formed_complete_manifests() {
        let mut text = String::new();
        for (id, role) in [
            (TRACE, "W 0 0"),
            ("9f1e01df5796c330", "P 10 6"),
            ("2dc364df5d3278b8", "G 0 0"),
            ("940c2635dc1312f4", "G 0 0"),
        ] {
            text.push_str(&format!(
                "{id} {role} {} {}\n",
                "1".repeat(64),
                "a".repeat(64)
            ));
        }
        let dir = Path::new(".");
        assert_eq!(parse_manifest(dir, &text).unwrap().shaders.len(), 4);
        for changed in [
            text.replace("P 10 6", "P 10 47"),
            text.replace(TRACE, "../../../../oops"),
            text.replace("9f1e", "9g1e"),
            text.repeat(2),
            text.replace("W 0 0", "G 0 0"),
        ] {
            assert!(parse_manifest(dir, &changed).is_none());
        }
    }
    #[test]
    fn material_audit_does_not_approve_early_writers() {
        let mut b=Batches::default();
        let view=Some(((3,1),(4,6)));
        let scene=Some((91,94));
        let mut k=key(200);
        let mut w=k;
        w.camera=(127,65);
        assert_eq!(b.observe(w,Role::Witness,view,scene),1);
        let before=b.recent;
        assert_eq!(b.observe(k,WRITER,view,None),0);
        assert_eq!(b.audit_writer(k,view),Some((1,publication::Event::AwaitingGather)));
        assert_eq!(b.recent,before);
        assert_eq!(b.observe(k,Role::Gather,None,scene),1);
        assert_eq!(b.observe(k,WRITER,view,None),1);
        k.camera.0+=1;
        assert_eq!(b.audit_writer(k,view),Some((1,publication::Event::OtherCamera)));
        assert_eq!(b.audit_writer(k,None),None);
        assert_eq!(b.audit_writer(k,Some(((9,9),(6,6)))),None);
        k.camera.0-=1; k.gi.0+=1;
        assert_eq!(b.audit_writer(k,view),Some((1,publication::Event::OtherGi)));
        k.header.0+=1;
        assert_eq!(b.audit_writer(k,view),None);
    }
    #[test]
    fn pt_material_joins_exact_shared_views_across_async_recording() {
        let mut b = Batches::default();
        let vis = Some(((1, 2), (3, 4)));
        let sc = Some((800, 900));
        let mut w=key(10); w.camera=(930,100);
        let mut p=key(11); p.gi=(55,66);
        assert_eq!(b.observe(p,WRITER,vis,None),0);
        assert_eq!(b.observe(w,Role::Witness,vis,sc),1);
        assert_eq!(b.observe(p,WRITER,vis,None),0);
        assert_eq!(b.observe(key(10),Role::Gather,None,sc),1);
        assert_eq!(b.observe(key(10),Role::Gather,None,sc),1);
        let mut w2=w;w2.frame=11;w2.header=(33,44);w2.gi=(88,66);
        assert_eq!(b.observe(w2,Role::Gather,None,Some((800,901))),2);
        assert_eq!(b.observe(p,WRITER,vis,None),1);
        assert_eq!(b.observe(p,WRITER,vis,None),1);
        let mut other=p;other.camera.1+=1;
        assert_eq!(b.observe(other,WRITER,vis,None),0);
        other=p;other.gi.0+=1;
        assert_eq!(b.observe(other,WRITER,vis,None),0);
        assert_eq!(b.observe(p,WRITER,Some(((1,3),(3,4))),None),0);
        other=p;other.frame=12;
        assert_eq!(b.observe(other,WRITER,vis,None),0);
        assert_eq!(b.observe(key(9),Role::Gather,None,sc),0);
    }


    #[test]
    fn only_retire_a_recycled_and_proven_completed_slot(){
        use crate::rt::pt_predict::policy::{Input,Pair,Seal};
        fn setup()->(Batches,Pair,Key) {
            let mut b=Batches::default();
            let old=key(513);
            let mut new=key(514); new.gi=(100,66);
            let vis=Some(((1,2),(3,4)));
            let sc=Some((800,900));
            for (t,k) in [(1,old),(2,new)]{
                assert_eq!(b.observe(k,Role::Witness,vis,sc),t);
                assert_eq!(b.observe(k,Role::Gather,None,sc),t);
            }
            let prior=Seal{stream:2,serial:1,dispatch:1,token:1,issue:513,render:[1920,1088]};
            let current=Seal{serial:2,dispatch:2,token:2,issue:514,..prior};
            let earlier=Input{gi:new.gi,header:new.header,tag:59};
            (b,Pair{prior,current,earlier},key(514))
        }
        let (mut b,p,k)=setup();
        assert!(b.retire_delivered(k,p));
        assert!(!b.retire_delivered(k,p));
        assert_eq!(b.observe(k,Role::Witness,Some(((5,6),(7,8))),Some((800,900))),3);
        assert_eq!(b.observe(k,Role::Gather,None,Some((800,900))),3);
        assert!(b.recent[0].is_some_and(|v|v.token==2&&!v.conflict));
        // 3906 B then 3907 A + 3907 B. Previous and current FFX both
        // issued at 3907. Require actual older W at 3906, not an
        // unrelated witness with a recycled resource in the current frame.
        let (mut b,mut p,k)=setup();
        p.prior.issue=k.frame;
        assert!(b.retire_delivered(k,p));
        assert_eq!(b.observe(k,Role::Witness,Some(((5,6),(7,8))),Some((800,900))),3);
        for i in 0..20 {
            let (mut b,mut p,mut k)=setup();
            match i {
                0=>p.current.token+=2,
                1=>p.prior.token+=2,
                2=>k.gi.1+=8,
                3=>k.header.0+=1,
                4=>p.earlier.header.1+=1,
                5=>b.recent[0].as_mut().unwrap().camera=None,
                6=>b.recent[1].as_mut().unwrap().conflict=true,
                7=>b.last+=1,
                8=>p.prior.issue+=2,
                9=>b.recent[1].as_mut().unwrap().visible=None,
                10=>b.recent[0].as_mut().unwrap().key.frame-=1,
                11=>p.prior.issue-=1,
                12=>p.current.dispatch+=1,
                13=>p.current.serial+=1,
                14=>p.current.stream+=1,
                15=>p.current.render[1]=1080,
                16=>p.current.issue+=1,
                17=>{p.prior.issue=k.frame;b.recent[1].as_mut().unwrap().key.frame+=1;},
                18=>{p.prior.issue=k.frame;k.header.1+=1;},
                _=>{p.prior.issue=k.frame;b.recent[1].as_mut().unwrap().key.frame-=1;},
            }
            let before=b.recent;
            assert!(!b.retire_delivered(k,p));
            assert_eq!(b.recent,before);
        }
    }
    #[test]
    fn pt_material_conflicting_repeated_and_ambiguous_batches_are_closed() {
        let mut b = Batches::default();
        let vis = Some(((1, 2), (3, 4)));
        let sc = Some((800, 900));
        assert_eq!(b.observe(key(1),Role::Gather,None,sc),1);
        assert_eq!(b.observe(key(1),Role::Witness,vis,sc),1);
        assert_eq!(b.observe(key(1),Role::Witness,vis,sc),0);
        assert_eq!(b.observe(key(1),WRITER,vis,None),0);
        assert_eq!(b.observe(key(3),Role::Witness,vis,sc),2);
        assert_eq!(b.observe(key(3),Role::Gather,None,sc),2);
        assert_eq!(b.observe(key(3),Role::Gather,None,Some((800,901))),0);
        assert_eq!(b.observe(key(3),WRITER,vis,None),0);
        b.serial=0x7fff_ffff;
        assert_eq!(b.observe(key(6),Role::Witness,vis,sc),0);
    }

}

pub(crate) fn has(hash:&str)->bool{
    pack().is_some_and(|p|p.shaders.contains_key(hash))
}

// The history resource is optional. Require an exact pack version and size
// in addition to the lab option. Older and stock packs never reserve it.
pub(crate) fn replay()->bool {
    static ACTIVE:OnceLock<bool>=OnceLock::new();
    *ACTIVE.get_or_init(|| {
        if !crate::pt_config::get().material_queue.replay.is_on() || pack().is_none(){return false;}
        let Some(dir)=std::env::var_os("LARP_SHADER_REPLACE") else{return false;};
        std::fs::read(PathBuf::from(dir).join("pt-native/replay-v1"))
            .is_ok_and(|s|s==b"seed-replay-24-v1")
    })
}

// The irradiance-cache pass publishes the 340-byte directional light record.
// Its descriptor indices are not the same as FinalGather's. Join by exact
// texture identity and frame generation, never by a coincidental record size.
pub(crate) fn environment() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        if !replay() { return false; }
        let Some(dir)=std::env::var_os("LARP_SHADER_REPLACE") else { return false; };
        std::fs::read(PathBuf::from(dir).join("pt-native/environment-v1"))
            .is_ok_and(|s|s==b"directional-340-v1")
    })
}
pub(crate) type SunWitness = [usize; 7];
pub(crate) type SunData = [u32; 85];
#[derive(Copy, Clone)]
struct SunBatch {
    views: SunWitness,
    record: SunData,
    frame: u64,
    valid: bool,
}
#[derive(Default)]
struct SunBatches {
    recent: [Option<SunBatch>;4],
    next: usize,
}
fn usable_sun(r:&SunData) -> bool {
    let f=|i:usize| f32::from_bits(r[i]);
    let n=f(72)*f(72)+f(73)*f(73)+f(74)*f(74);
    (n-1.0).abs()<0.005 && (79..82).all(|i| f(i).is_finite() && f(i)>=0.0)
        && (82..85).all(|i|f(i).is_finite())
}
impl SunBatches {
    fn publish(&mut self, frame:u64,views:SunWitness,r:SunData) {
        if frame==0 || views.contains(&0) {return;}
        if let Some(x)=self.recent.iter_mut().flatten().find(|x| x.frame==frame && x.views==views) {
            if r[72..75]!=x.record[72..75] || r[79..]!=x.record[79..] { x.valid=false; }
            return;
        }
        self.recent[self.next]=Some(SunBatch { frame, views, record:r, valid:usable_sun(&r) });
        self.next=(self.next+1)%self.recent.len();
    }
    fn get(&self,frame:u64,views:SunWitness)->Option<SunData> {
        self.recent.iter().flatten().find(|x| x.valid && x.frame==frame && x.views==views)
            .map(|x| x.record)
    }
}
static SUN: Mutex<SunBatches>=Mutex::new(SunBatches{ recent:[None;4],next:0 });
pub(crate) fn publish_sun(frame:u64,views:SunWitness,r:SunData) {
    SUN.lock().unwrap_or_else(|p|p.into_inner()).publish(frame,views,r);
}
pub(crate) fn read_sun(frame:u64,views:SunWitness)->Option<SunData> {
    SUN.lock().unwrap_or_else(|p|p.into_inner()).get(frame,views)
}
#[cfg(test)]
mod pt_sun_witness_tests {
    use super::*;
    #[test]
    fn pt_sun_immutable_exact_match() {
        let mut t=SunBatches::default();
        let v=[1,2,3,4,5,6,7];
        let mut r=[0;85];r[74]=(-1f32).to_bits();r[79]=1f32.to_bits();
        t.publish(23,v,r); t.publish(23,v,r);
        assert_eq!(t.get(23,v),Some(r));
        assert_eq!(t.get(24,v),None);
        for i in 0..7 {
            let mut bad=v;bad[i]+=10;
            assert_eq!(t.get(23,bad),None);
        }
        let mut other=r;other[81]=2f32.to_bits();
        t.publish(23,v,other);assert_eq!(t.get(23,v),None);
        t.publish(24,v,other);assert_eq!(t.get(24,v),Some(other));
        other[79]=f32::NAN.to_bits();t.publish(25,v,other);assert_eq!(t.get(25,v),None);
        r[74]=0;t.publish(26,v,r);assert_eq!(t.get(26,v),None);
    }
}

pub(crate) fn expanded()->bool{
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        if !environment() {return false;}
        let Some(dir)=std::env::var_os("LARP_SHADER_REPLACE") else {return false;};
        std::fs::read(PathBuf::from(dir).join("pt-native/escape-v2"))
            .is_ok_and(|s|s==b"directional-cbv-340-v2")
    })
}
// All three addresses must belong to the same witness. Never guess the
// far structure from proximity to a non-empty near-level GPU address.
#[derive(Clone,Copy,PartialEq,Eq)]
pub(crate) struct EscapeSet {
    pub near: (u64,u64),
    pub far: (u64,u64),
    pub volume: (u64,u64),
}
pub(crate) fn witnessed()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(|| {
        if !expanded(){return false;}
        let Some(dir)=std::env::var_os("LARP_SHADER_REPLACE") else {return false;};
        std::fs::read(PathBuf::from(dir).join("pt-native/witness-v3"))
            .is_ok_and(|s|s==b"paired-tlas-v3")
    })
}
// The tag is an opaque, never-recycled index into a relation of three
// exact (guest identity,GPU VA) tuples. The consumer may be recorded before
// the producer. Even then its shader has to see the producer's same-epoch
// proof on the GPU. An address prediction on its own grants no lighting.
#[derive(Default)]
struct EscapeMap {
    cohorts:[Option<(u32,EscapeSet,u32)>;4],
    serial:u32,
}
impl EscapeMap {
    fn witness(&mut self,epoch:u32,scene:EscapeSet)->u32 {
        if epoch==0 {return 0;}
        let id=if let Some((_,_,id))=self.cohorts.iter().flatten().find(|(_,s,_)|*s==scene){
            *id
        }else{
            let Some(next)=self.serial.checked_add(1) else{return 0;};
            self.serial=next; next
        };
        self.cohorts[(epoch&3) as usize]=Some((epoch,scene,id));
        id
    }
    fn for_receiver(&self,epoch:u32,near:(u64,u64),predict:bool)->Option<(EscapeSet,u32)> {
        if epoch==0 {return None;}
        for step in 0..=u32::from(predict)*2 {
            let sample=epoch.checked_sub(step)?;
            if let Some((e,s,id))=self.cohorts[(sample&3) as usize] && e==sample {
                return (near==s.near).then_some((s,id));
            }
        }
        None
    }
}
static ESCAPES:Mutex<EscapeMap>=Mutex::new(EscapeMap{cohorts:[None;4],serial:0});
pub(crate) fn note_witness(epoch:u32,scene:EscapeSet)->u32 {
    ESCAPES.lock().unwrap_or_else(|e|e.into_inner()).witness(epoch,scene)
}
pub(crate) fn escape(epoch:u32,near:(u64,u64))->Option<(EscapeSet,u32)>{
    ESCAPES.lock().unwrap_or_else(|e|e.into_inner()).for_receiver(epoch,near,witnessed())
}
#[test]
fn pt_escape_honors_exact_resource_and_epoch() {
    let mut e=EscapeMap::default();
    let scene=EscapeSet{near:(5,50),far:(6,60),volume:(7,70)};
    assert_eq!(e.witness(0,scene),0);
    assert!(e.for_receiver(0,scene.near,true).is_none());
    let tag=e.witness(1,scene);
    assert!(e.for_receiver(1,scene.near,false)==Some((scene,tag)));
    assert!(e.for_receiver(1,(5,53),true).is_none());
    assert!(e.for_receiver(1,(8,50),true).is_none());
    assert!(e.for_receiver(2,scene.near,false).is_none());
    assert!(e.for_receiver(2,scene.near,true)==Some((scene,tag)));
    assert_eq!(e.witness(2,scene),tag);
    let moved=EscapeSet{far:(6,61),..scene};
    let other=e.witness(3,moved);
    assert_ne!(other,tag);
    assert!(e.for_receiver(3,scene.near,true)==Some((moved,other)));
    assert!(e.for_receiver(6,scene.near,true).is_none());
    e.witness(5,scene);assert!(e.for_receiver(1,scene.near,false).is_none());
    e.serial=u32::MAX;
    assert_eq!(e.witness(10,EscapeSet{far:(7,7),..scene}),0);
}

// Off-screen material replay uses a private second PSO. Never replace the
// native material pass with a slice, even if its digest and layout match.
const NEAR_KERNELS: [&str; 4] = ["Clear", "DropPending", "Revalidate", "Classify"];
struct NearPack {
    wide: bool,
    kernels: HashMap<String, Vec<u8>>,
    shaders: HashMap<String, Entry>,
}
fn near_entries(dir:&Path, data:&str, base:&Pack)->Option<HashMap<String, Entry>> {
    let mut out = HashMap::new();
    for line in data.lines() {
        let mut fields=line.split_ascii_whitespace();
        let id=fields.next()?;
        let host=base.shaders.get(id)?;
        let role=Role::parse(id, fields.next()?, fields.next()?.parse().ok()?, fields.next()?.parse().ok()?)?;
        let before=blake3::Hash::from_hex(fields.next()?).ok()?;
        let after=blake3::Hash::from_hex(fields.next()?).ok()?;
        if fields.next().is_some() || !matches!(role,Role::Producer{..}) || host.role!=role ||
            host.before!=before || before==after || host.after==after {
            return None;
        }
        let file=dir.join(format!("{id}.dxil"));
        if out.insert(id.into(),Entry{role,before,after,file}).is_some(){return None;}
    }
    (!out.is_empty()).then_some(out)
}
const WIDE_P:&str="d5017f0dd3031b6f1709c0ab1fdc4ee35226e917cef6df3f755f5114e00aacb1";
const WIDE_K:&str="2858616bf4029ebee7e6603dbd1f96b85fa37d53a011c0990ef43eddf23278ee";


// Capture b247 uses 20 DWORDs iff the entire overlay and both G programs
// agree. Never expose a mixed live/legacy ABI, even with a zero tag.
const LIVE_MARK: &[u8]=b"fresh-live20-need-v1";
const LIVE_IDS: [(&str,&str,&str,&str);2]=[
    ("pen-9q","c7370ba273b43946c4e0d900f2f6c73c0e16bf77ee653db6c92cec0f72c2ed9a",
     "28c2b215e061058394fa5adc13eeba2541d5a22bcb6f3994f88dff30d5069c23",
     "3f3d088d210227068589a4857e18ae2c001c0d6952efd42d866ffae5cab71cba"),
    ("pen-9b","5a729ec05cfb43454002c1ec81797a232366d67ad7cff1b4baea091e76a7662c",
     "89520279299879d72f06035e854c8c051fe70eea2b1238ffa1561c64aa647637",
     "6cc1758cf99db836bcf1ed1aeafd70c27803b7ebc0b76222d6659f44d71fbcb8"),
];
fn live_abi(id:blake3::Hash,g:[blake3::Hash;2],fresh:&[u8],armed:bool)
    ->Option<Option<&'static str>>
{
    let mut touched=armed || fresh==LIVE_MARK;
    for (name,h,a,b) in LIVE_IDS {
        let root=blake3::Hash::from_hex(h).ok()?;
        let pair=[blake3::Hash::from_hex(a).ok()?,blake3::Hash::from_hex(b).ok()?];
        if id==root && g==pair && fresh==LIVE_MARK && armed {return Some(Some(name));}
        touched |= id==root || g.iter().any(|x| pair.contains(x));
    }
    (!touched).then_some(None)
}

fn verify_live(p:&Pack,dir:&Path)->Option<Option<&'static str>> {
    let cfg = crate::pt_config::get();
    let after=|id:&str|p.shaders.get(id).map(|s|s.after);
    let marker=std::fs::read(dir.join("fresh-v1")).unwrap_or_default();
    let ok=live_abi(p.retry_id?,[after("2dc364df5d3278b8")?,after("940c2635dc1312f4")?],&marker,
        cfg.live_window.live_rays.is_some())?;
    if let Some(name)=ok {
        let mq = &cfg.material_queue;
        let rr = &cfg.ray_reconstruction;
        if !(mq.wide_queue.is_on() && mq.predict.is_on() && mq.fresh.is_on() && mq.replay.is_on()
            && mq.near.is_on() && cfg.core.sun.is_on() && cfg.core.local.is_on()
            && rr.camera.is_on() && rr.camera_sign.is_on() && rr.packet.is_on()
            && rr.lens.is_on() && rr.raster.is_on() && rr.viewport.is_on())
            || rr.native_rays != larp_pt_contract::config::NativeRays::Xy
            || (name=="pen-9b" && !cfg.live_window.hidden.is_on())
            || dir.join("predict-v1").exists(){return None;}
        for (id,s) in &p.shaders {
            if s.role==Role::Gather {
                let data=std::fs::read(&s.file).ok()?;
                if blake3::hash(&data)!=s.after {
                    tracing::warn!(id,"PT_LIVE inconsistent gather");
                    return None;
                }
            }
        }
    }
    Some(ok)
}
pub(crate) fn live_profile()->Option<&'static str>{
    pack()?.live
}

// This audit reuses the four-DWORD Need input unchanged. Only the hidden
// meter has two marked gathers and a distinct per-epoch counter clear.
const REUSE_MARK: &[u8] = b"fresh-reuse4-need-v1";
const REUSE_CAPTURE: &str = "f963be4777001b572e2c4df7190bd3ad98f5abb407bc23c8889576f94fe75617";
const REUSE_K: &str = "4ea02eff45e0a78450710f1225914c1ddbf6bc6d612635348b0849fed053c0e3";
const REUSE_KEYS: [&str;4] = [
    "22c9b8c58aa95fa4a6f663b6cf9cb3fdc6826d99ac5ef6312e8ee131d8fcb79d",
    "a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f",
    "de9ef273288996c0288f522d6df636a858eea66639650d50c591199c724f7a08",
    "2c3cd96a549a59076d09f071b825b6d0dd746451d5b9cc89e1bf712de0cc14f1",
];
fn reuse_abi(id:blake3::Hash, w:blake3::Hash, g:[blake3::Hash;2], fresh:&[u8], armed:bool) -> Option<bool> {
    let [Some(root),Some(witness),Some(a),Some(b)]=REUSE_KEYS.map(|s|blake3::Hash::from_hex(s).ok()) else {return None;};
    if armed && id==root && w==witness && g==[a,b] && fresh==REUSE_MARK { return Some(true); }
    if armed || id==root || fresh==REUSE_MARK || g.contains(&a) || g.contains(&b) {return None;}
    Some(false)
}
fn verify_reuse(p:&Pack,dir:&Path)->Option<bool> {
    let cfg = crate::pt_config::get();
    let after=|id:&str| p.shaders.get(id).map(|s|s.after);
    let fresh=std::fs::read(dir.join("fresh-v1")).unwrap_or_default();
    let armed=cfg.diagnostics.reuse_audit.is_on();
    let ok=reuse_abi(p.retry_id?,after(TRACE)?,[after("2dc364df5d3278b8")?,after("940c2635dc1312f4")?],&fresh,armed)?;
    if ok {
        let mq = &cfg.material_queue;
        let rr = &cfg.ray_reconstruction;
        if !(cfg.live_window.hidden.is_on() && mq.wide_queue.is_on() && mq.predict.is_on()
            && mq.fresh.is_on() && mq.replay.is_on() && mq.near.is_on()
            && cfg.core.sun.is_on() && cfg.core.local.is_on()
            && rr.camera.is_on() && rr.camera_sign.is_on() && rr.packet.is_on()
            && rr.lens.is_on() && rr.raster.is_on() && rr.viewport.is_on())
            || rr.native_rays != larp_pt_contract::config::NativeRays::Xy
            || cfg.live_window.live_rays.is_some()
            || p.probe || p.live.is_some() || retry_requested() || dir.join("predict-v1").exists()
            || blake3::hash(include_bytes!("rt/pt_fresh_need_capture.dxil"))!=blake3::Hash::from_hex(REUSE_CAPTURE).ok()?
            { return None; }
        for s in p.shaders.values().filter(|s|matches!(s.role,Role::Gather|Role::Witness)) {
            if blake3::hash(&std::fs::read(&s.file).ok()?)!=s.after{return None;}
        }
    }
    Some(ok)
}
pub(crate) fn reuse_profile()->bool { pack().is_some_and(|p|p.reuse) }

#[cfg(test)]
mod reuse_abi_tests {
    use super::*;
    #[test]
    fn ordinary_capture_is_pinned() {
        let bytes = include_bytes!("rt/pt_fresh_need_capture.dxil");
        assert_eq!(blake3::hash(bytes), blake3::Hash::from_hex(REUSE_CAPTURE).unwrap());
    }
    #[test]
    fn keep_reuse_meter_separate_from_live_and_other_diagnostics() {
        let [id,w,a,b]=REUSE_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
        let legacy = blake3::Hash::from_hex(RETRY_Q).unwrap();
        let wp=blake3::Hash::from_hex(WIDE_P).unwrap();
        let wk=blake3::Hash::from_hex(WIDE_K).unwrap();
        let rk=blake3::Hash::from_hex(REUSE_K).unwrap();
        let old=b"fresh-need-p0-v1";
        let wide=b"queue-262144-r3072-v2";
        assert_eq!(reuse_abi(legacy,w,[legacy,legacy],old,false),Some(false));
        for flags in 0u32..64 {
            let matched=reuse_abi(if flags&1==0{id}else{legacy}, if flags&2==0{w}else{legacy},
                [if flags&4==0{a}else{legacy},if flags&8==0{b}else{legacy}],
                if flags&16==0{REUSE_MARK}else{old}, flags&32==0);
            assert_eq!(matched==Some(true),flags==0);
            if flags & (1|4|8|16|32) != (1|4|8|16|32) && flags!=0 { assert_eq!(matched,None); }
        }
        assert_eq!(reuse_abi(id,w,[b,a],REUSE_MARK,true),None);
        assert_eq!(reuse_abi(legacy,w,[b,a],old,false),None);
        assert!(layout_matches(true,wide,REUSE_MARK,wp,rk));
        assert!(!layout_matches(true,wide,REUSE_MARK,wp,wk));
        assert!(!layout_matches(true,wide,old,wp,rk));
        assert!(!layout_matches(true,wide,REUSE_MARK,id,rk));
        assert!(!layout_matches(false,b"queue-262144-v1",old,id,rk));
        assert!(!layout_matches(false,b"queue-262144-v1",REUSE_MARK,id,legacy));
    }
}

// Private two-offer cohort. Keep all existing queue layouts separate.
const TWO_OFFER_MARK: &[u8] = b"fresh-two-offer4-v1";
const TWO_OFFER_K: &str = "21f21fe09453b42b806c7c6bc7fecbc87a0ced11b6bd6cea5361f7209b65c2d4";
const TWO_OFFER_KEYS: [&str;4] = ["08b60ed1c6821deec8a4b6f5592f18fa76e3fc31c84f9a2f2d0c1158d7ed015b", "a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f", "6f9f39c3111576867c66b54bffd62a6a24cdff90a4db9cb0712dda9225829637", "db284ced9903590bdd3954c12136bc1629f77d281dc670b4bb10879d38f72ec4"];
const TWO_QUIET_MARK: &[u8] = b"fresh-two-quiet4-v1";
pub(crate) const SPLIT_MARK: &[u8] = b"fresh-split4-v1";

fn split_name(name:&str) -> bool { matches!(name,"split"|"splitmeter"|"splitshare"|"splitreplay"|"splitreplaymeter"|"splitreplayw"|"splitreplaywsharc"|"splitreplaywsharcmeter"|"splitreplaywemissive"|"splitreplaywemissivemeter"|"splitreplaywemissivenee"|"splitreplaywemissiveneemeter"|"splitreplaywemissiveneeintfix"|"splitreplaywemissivev3intfix"|"splitreplaywemissivev3intfix2"|"splitreplaywemissivev3hs2"|"splitzcamera"|"splitzwitness"|"splitzmeter"|"splitwmeter"|"splitwquiet") }
fn split_gate(name:Option<&str>, flag:Option<&str>, fresh:&[u8], hidden:bool, playback:bool, exact:bool) -> bool {
    if name.is_some_and(split_name) {
        return hidden && !playback && exact && flag==Some("1") && fresh==SPLIT_MARK;
    }
    if matches!(name,Some("receiptshare"|"receiptmeter"|"initial"|"initialemitters"|"pairedsky"|"receiptzcamera"|"receiptzwitness"|"receiptzmeter"|"receiptwmeter"|"receiptwquiet")) && (!hidden || playback || !exact) {return false;}
    flag.is_none() && fresh!=SPLIT_MARK
}
// Only the fully validated pack may enlarge the cache. Do not depend on
// near_pack() or a later phase, which may not exist at allocation time.
pub(crate) fn split_replay_profile() -> Option<&'static str> {
    let p=pack()?;
    let (name,two)=second_identity(p.retry_id?)?;
    (p.two_offer && two && matches!(name,"splitreplay"|"splitreplaymeter"|"splitreplayw"|"splitreplaywsharc"|"splitreplaywsharcmeter"|"splitreplaywemissive"|"splitreplaywemissivemeter"|"splitreplaywemissivenee"|"splitreplaywemissiveneemeter"|"splitreplaywemissiveneeintfix"|"splitreplaywemissivev3intfix"|"splitreplaywemissivev3intfix2"|"splitreplaywemissivev3hs2")).then_some(name)
}
pub(crate) fn split_profile()->bool {
    pack().is_some_and(|p| p.two_offer && p.retry_id.and_then(second_identity)
        .is_some_and(|(name,two)| two && split_name(name)))
}
fn sharc_v2_gate(name: Option<&str>, split: bool, flag: Option<&str>) -> bool {
    split
        && flag == Some("1")
        && matches!(
            name,
            Some(
                "splitreplaywemissive"
                    | "splitreplaywemissivemeter"
                    | "splitreplaywemissivenee"
                    | "splitreplaywemissiveneemeter"
                    | "splitreplaywemissiveneeintfix"
                    | "splitreplaywemissivev3intfix"
                    | "splitreplaywemissivev3intfix2"
                    | "splitreplaywemissivev3hs2"
            )
        )
}
fn sharc_v3_gate(name: Option<&str>, split: bool, flag: Option<&str>) -> bool {
    split
        && flag == Some("1")
        && matches!(
            name,
            Some(
                "splitreplaywemissivev3intfix"
                    | "splitreplaywemissivev3intfix2"
                    | "splitreplaywemissivev3hs2"
            )
        )
}
fn sharc_gate(name: Option<&str>, split: bool, flag: Option<&str>) -> bool {
    (split && flag == Some("1") && matches!(name, Some("splitreplaywsharc" | "splitreplaywsharcmeter")))
        || sharc_v2_gate(name, split, flag)
}
fn emissive_nee_gate(
    name: Option<&str>,
    split: bool,
    sharc_flag: Option<&str>,
    nee_flag: Option<&str>,
) -> bool {
    split
        && sharc_flag == Some("1")
        && nee_flag != Some("0")
        && matches!(
            name,
            Some(
                "splitreplaywemissivenee"
                    | "splitreplaywemissiveneemeter"
                    | "splitreplaywemissiveneeintfix"
                    | "splitreplaywemissivev3intfix"
                    | "splitreplaywemissivev3intfix2"
                    | "splitreplaywemissivev3hs2"
            )
        )
}
fn hybrid_shift_v2_gate(
    name: Option<&str>,
    split: bool,
    sharc_flag: Option<&str>,
    hs_flag: Option<&str>,
) -> bool {
    split
        && sharc_flag == Some("1")
        && hs_flag != Some("0")
        && matches!(name, Some("splitreplaywemissivev3hs2"))
}
pub(crate) fn sharc_profile() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let cfg = crate::pt_config::get();
        sharc_gate(split_replay_profile(), split_profile(), flag_str(cfg.sharc.sharc))
    })
}
pub(crate) fn sharc_v2_profile() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let cfg = crate::pt_config::get();
        sharc_v2_gate(split_replay_profile(), split_profile(), flag_str(cfg.sharc.sharc))
    })
}
pub(crate) fn sharc_v3_profile() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let cfg = crate::pt_config::get();
        sharc_v3_gate(split_replay_profile(), split_profile(), flag_str(cfg.sharc.sharc))
    })
}
pub(crate) fn emissive_nee_profile() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let cfg = crate::pt_config::get();
        emissive_nee_gate(
            split_replay_profile(),
            split_profile(),
            flag_str(cfg.sharc.sharc),
            flag_str(cfg.emissive.emissive_nee),
        )
    })
}
/// Placeholder-free HybridShift v2 profile gate: returns `false` for all existing
/// profiles (and until `splitreplaywemissivev3hs2` is registered in `SECOND_ROWS`).
pub(crate) fn hybrid_shift_v2_profile() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let cfg = crate::pt_config::get();
        hybrid_shift_v2_gate(
            split_replay_profile(),
            split_profile(),
            flag_str(cfg.sharc.sharc),
            flag_str(cfg.sharc.hybrid_shift),
        )
    })
}
#[cfg(test)]
#[test]
fn split_profile_is_a_separate_lab_only_abi() {
    for tag in ["split","splitmeter","splitshare","splitreplay","splitreplaymeter","splitreplayw","splitreplaywsharc","splitreplaywsharcmeter","splitreplaywemissive","splitreplaywemissivemeter","splitreplaywemissivenee","splitreplaywemissiveneemeter","splitreplaywemissiveneeintfix","splitreplaywemissivev3intfix","splitzcamera","splitzwitness","splitzmeter","splitwmeter","splitwquiet"] {
        for mask in 0u32..32 {
            let enabled=|bit:u32|mask & (1u32<<bit)!=0;
            let flag=enabled(0).then_some("1");
            let fresh=if enabled(1){SPLIT_MARK}else{TWO_QUIET_MARK};
            assert_eq!(split_gate(Some(tag),flag,fresh,enabled(2),!enabled(3),enabled(4)),mask==31);
        }
        assert!(!split_gate(Some(tag),Some("0"),SPLIT_MARK,true,false,true));
    }
    for tag in ["receiptmeter","receiptshare","initial","initialemitters","pairedsky","receiptzcamera","receiptzwitness","receiptzmeter","receiptwmeter","receiptwquiet"] {
        assert!(split_gate(Some(tag),None,TWO_QUIET_MARK,true,false,true));
        assert!(!split_gate(Some(tag),None,TWO_QUIET_MARK,false,false,true));
        assert!(!split_gate(Some(tag),Some("1"),TWO_QUIET_MARK,true,false,true));
        assert!(!split_gate(Some(tag),None,SPLIT_MARK,true,false,true));
        assert!(!split_gate(Some(tag),None,TWO_QUIET_MARK,true,true,true));
    }
    assert!(split_gate(Some("receipt"),None,TWO_QUIET_MARK,false,true,true));
    assert!(!split_gate(None,Some("1"),SPLIT_MARK,true,false,true));
}
#[cfg(test)]
#[test]
fn sharc_profile_gating_is_strict_and_isolated() {
    for tag in ["splitreplaywsharc", "splitreplaywsharcmeter"] {
        assert!(sharc_gate(Some(tag), true, Some("1")));
        assert!(!sharc_v2_gate(Some(tag), true, Some("1")));
        assert!(!emissive_nee_gate(Some(tag), true, Some("1"), None));
        assert!(!sharc_gate(Some(tag), false, Some("1")));
        assert!(!sharc_gate(Some(tag), true, None));
        assert!(!sharc_gate(Some(tag), true, Some("0")));
        assert!(!sharc_gate(Some(tag), true, Some("true")));
    }
    for tag in ["splitreplaywemissive", "splitreplaywemissivemeter"] {
        assert!(sharc_gate(Some(tag), true, Some("1")));
        assert!(sharc_v2_gate(Some(tag), true, Some("1")));
        assert!(!sharc_v2_gate(Some(tag), false, Some("1")));
        assert!(!sharc_v2_gate(Some(tag), true, None));
        assert!(!sharc_v2_gate(Some(tag), true, Some("0")));
        assert!(!emissive_nee_gate(Some(tag), true, Some("1"), None));
        assert!(!emissive_nee_gate(Some(tag), true, Some("1"), Some("1")));
    }
    for tag in ["splitreplaywemissivenee", "splitreplaywemissiveneemeter", "splitreplaywemissiveneeintfix", "splitreplaywemissivev3intfix"] {
        assert!(sharc_gate(Some(tag), true, Some("1")));
        assert!(sharc_v2_gate(Some(tag), true, Some("1")));
        assert_eq!(sharc_v3_gate(Some(tag), true, Some("1")), tag == "splitreplaywemissivev3intfix");
        assert!(!sharc_v3_gate(Some(tag), false, Some("1")));
        assert!(!sharc_v3_gate(Some(tag), true, Some("0")));
        assert!(!sharc_v3_gate(Some(tag), true, None));
        assert!(emissive_nee_gate(Some(tag), true, Some("1"), None));
        assert!(emissive_nee_gate(Some(tag), true, Some("1"), Some("1")));
        assert!(!emissive_nee_gate(Some(tag), true, Some("1"), Some("0")));
        assert!(!emissive_nee_gate(Some(tag), false, Some("1"), None));
        assert!(!emissive_nee_gate(Some(tag), true, Some("0"), None));
        assert!(!emissive_nee_gate(Some(tag), true, None, None));
    }
    for other in [
        None,
        Some("splitreplayw"),
        Some("splitreplay"),
        Some("splitreplaymeter"),
        Some("pairedsky"),
        Some("split"),
        Some("receipt"),
    ] {
        assert!(!sharc_gate(other, true, Some("1")));
        assert!(!sharc_v2_gate(other, true, Some("1")));
        assert!(!emissive_nee_gate(other, true, Some("1"), None));
        assert!(!sharc_gate(other, false, Some("1")));
        assert!(!sharc_gate(other, true, None));
    }
    // Verify all v1 + v2 SHaRC SECOND_ROWS entries exist and resolve via second_identity.
    for (expected_name, expected_manifest) in [
        ("splitreplayw", "914f527136d9229f26a4839960f86d7fbf0776231f9131b7977b774dd5c5c7c4"),
        ("splitreplaywsharc", "0b94946f60443ef0b24a47496373d69deda6e8b9f775b80f8fdafc14b1516039"),
        ("splitreplaywsharcmeter", "3f49442dde677345a41261e20f17228fbb5a60035301006bd03e1c4f057bd054"),
        ("splitreplaywemissive", "3b253e90a63c2c602b0fa5603f3811b9ccad4b9e6f0fb4bdc581f4ff4368e5ed"),
        ("splitreplaywemissivemeter", "701cf997dbcfaf2ed865d72a41a9bd87a8f5d1c33afb2197029610aa42f6aa38"),
        ("splitreplaywemissivenee", "444f37f27e82599d06613dafae500140bd9ee1d7409733e38b213868a4153190"),
        ("splitreplaywemissiveneemeter", "7c2defd5349e8242bcf18fee3921c45be63a43bf07350ae0f418eb162e0f14fc"),
        ("splitreplaywemissiveneeintfix", "502cfc7b27dd92d58b16be416e0b20d37408beb9a47e00c80f6d836b3c0475fb"),
        ("splitreplaywemissivev3intfix", "a7dee43b7a5fba40f19dcdf23bbb6c9521322f30638461e8e511d8683f658f35"),
        ("pairedsky", "4e1289d90d739470d02ce9a1fd31e561444842da63575ec5731ca137ec01c86f"),
    ] {
        let id = blake3::Hash::from_hex(expected_manifest).unwrap();
        assert_eq!(second_identity(id), Some((expected_name, true)));
    }
    // HybridShift v2 profile gating is strict, isolated, and returns false for all existing profiles.
    assert!(hybrid_shift_v2_gate(Some("splitreplaywemissivev3hs2"), true, Some("1"), None));
    assert!(hybrid_shift_v2_gate(Some("splitreplaywemissivev3hs2"), true, Some("1"), Some("1")));
    assert!(!hybrid_shift_v2_gate(Some("splitreplaywemissivev3hs2"), true, Some("1"), Some("0")));
    assert!(!hybrid_shift_v2_gate(Some("splitreplaywemissivev3hs2"), false, Some("1"), Some("1")));
    assert!(!hybrid_shift_v2_gate(Some("splitreplaywemissivev3hs2"), true, Some("0"), Some("1")));
    assert!(!hybrid_shift_v2_gate(Some("splitreplaywemissivev3hs2"), true, None, Some("1")));
    for other in [None, Some("splitreplaywemissivev3intfix"), Some("splitreplaywemissivev3intfix2"), Some("splitreplaywemissivenee")] {
        assert!(!hybrid_shift_v2_gate(other, true, Some("1"), Some("1")));
        assert!(!hybrid_shift_v2_gate(other, true, Some("1"), None));
    }
}

const TWO_QUIET_K: &str = "a6d00c1afb1ea024bb113550ddec9e39230ed6ee9893aab93156f49ef5d831fc";
const TWO_QUIET_KEYS: [&str;4] = ["a8bdf2840a7830826377dc548983345b7fb10b9a3d399ad763e07a092f373571", "a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f", "be381053005fcd031647200c103debde1f9852cb31f826412bf2bb1557a8a2a5", "08f5471984edb2064a8c3d94d584e8d3c16ced5ac9574c1d71f88cc9decf9831"];

const PUBLICATION_V3_MARK:&[u8]=b"fresh-publication4-v3";
const PUBLICATION_V3_KEYS:[&str;4]=["58c844ad41727405525318d69cb4d4987cd0d607acee7d82376566351b76cf29","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","eb6f320cb4fae63de90d981500f09e00aa8ff8b7dc0769c4db8c9473895f4d9e","0def424d1383acf37b411cadeb031247329d5c767194fc77c0966d633ad66b1b"];
pub(crate) fn publication_v3_profile()->bool {
    pack().and_then(two_offer_mark)==Some(PUBLICATION_V3_MARK)
}
const PUBLICATION_V2_MARK:&[u8]=b"fresh-publication4-v2";
const PUBLICATION_V2_KEYS:[&str;4]=["169e3ea14475efa617a217e0f6b6f285f3037312cda0354c75dd5fe14c19082b","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","2ffdc28f684055acbd7503c28e8a595db641cb7c9ffa0e498adfbc07190e21a1","34a953729d45eb7ef59e107569ba5a54012d8a459824e355a03d0655968f7f88"];
pub(crate) fn publication_v2_profile()->bool {
    pack().and_then(two_offer_mark)==Some(PUBLICATION_V2_MARK)
}
const PUBLICATION_MARK:&[u8]=b"fresh-publication4-v1";
const PUBLICATION_KEYS:[&str;4]=["6404b6b4debde00fbc36bb35f4256a98541e01a3f76e79bf9889116075f58511","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","9252b0e2dcf772f218add42f74a72e19183d233e9466a40ce6818d4ef613d725","c45e78c54f2a2ef1cd90b6ebd524011730ef9db928257faceb7794f9e1f70dde"];
pub(crate) fn publication_profile()->bool {
    pack().and_then(two_offer_mark)==Some(PUBLICATION_MARK)
}
fn publication_request(mark:&[u8],armed:bool,requested:bool,conflict:bool)->bool {
    (mark==PUBLICATION_MARK || mark==PUBLICATION_V2_MARK || mark==PUBLICATION_V3_MARK)==requested && (!requested || (armed && !conflict))
}

const STRATA_MARK:&[u8]=b"fresh-strata4-v1";
const STRATA_K:&str="457bf51babec1b72802f5cbba06aa58e6bb48942ff7dc8316105050f9df50c32";
const STRATA_KEYS:[&str;4]=["12cf812e6177e7a39948618033584b833cd10d8e063776739334c8aee66038f0","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","6005c0b6b6eb7d8047a3699ebe138817fa340a4e370a6272707a02de9b49f906","2450883b608d3f81abc2dc73d4bc87c206203ff331767d22bca6d200eb581ac5"];
pub(crate) fn strata_profile()->bool {
    pack().and_then(two_offer_mark)==Some(STRATA_MARK)
}
fn strata_request(mark:&[u8],armed:bool,requested:bool,conflict:bool)->bool {
    (mark==STRATA_MARK)==requested && (!requested || (armed && !conflict))
}

const TEMPORAL_SHADE_MARK:&[u8]=b"fresh-temporal-shade4-v1";
const TEMPORAL_SHADE_KEYS:[&str;4]=["25854545b79de5d6df0a92d433d5494cc143ed0108b0996dbd200467b57a9602","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","8cd81625cb9404993274668d201cc466e28c45ba1370ccba3aa6c326972e1125","205dd388b169403c149223df9f3ba632b12613d68e32c30a8d05b2aa39cb2571"];
pub(crate) fn temporal_shade_profile()->bool {
    pack().and_then(two_offer_mark)==Some(TEMPORAL_SHADE_MARK)
}
fn temporal_shade_request(mark:&[u8],armed:bool,shade:bool,offer:bool,transfer:bool)->bool {
    (mark==TEMPORAL_SHADE_MARK)==shade && (!shade || (armed && !offer && !transfer))
}

const TEMPORAL_OFFER_MARK:&[u8]=b"fresh-temporal-offer4-v1";
const TEMPORAL_OFFER_K:&str="ef2716445cb89216687833290b2a301ab2a3437fe1ed348c74b5a094f84eb270";
const TEMPORAL_OFFER_KEYS:[&str;4]=["323e5fe4b5545aa4895b56edecbb5db946f053c3c4263795cf554cd9bd1feb63","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","f69fed07deb496f8153f7932d22d73c6ee12a61510dfb5768511bbde55b3a77e","10779b410075abf810b106d2dca07cdbd19ef6a9cb499c765b8c8d349a2eb48c"];
pub(crate) fn temporal_offer_profile()->bool {
    pack().and_then(two_offer_mark)==Some(TEMPORAL_OFFER_MARK)
}
fn temporal_offer_request(mark:&[u8],armed:bool,requested:bool,transfer:bool)->bool {
    (mark==TEMPORAL_OFFER_MARK)==requested && (!requested || (armed && !transfer))
}
fn temporal_offer_kernel(key:&str,temporal:bool)->bool {
    NEAR_KERNELS.contains(&key) || (temporal && key=="Temporal")
}

const TRANSFER_MARK:&[u8]=b"fresh-exact-transfer4-v1";
const TRANSFER_K:&str="b253e8c4c092e75b4ffa742cfb3fe5fd2fa1b4b55966b02c8e9f78266ee7a936";
const TRANSFER_KEYS:[&str;4]=["28ac76a318ebb007ee3e2a23f74cfb0b655058857df4a1479fa9f99482cafd6b","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","d21061c38487bb4f3bfd13686aef1b8cf47bb45e903a39277f78b2b2aff1f484","76a7510659fb53ebb9e7bb46ba46f5447dce924b089520e83dab70299abae3e7"];
pub(crate) fn transfer_profile()->bool {
    pack().and_then(two_offer_mark)==Some(TRANSFER_MARK)
}
fn transfer_request(mark:&[u8],armed:bool,transfer:bool)->bool {
    (mark==TRANSFER_MARK)==transfer && (!transfer || armed)
}

// The overlay manifest was hashed from the same bytes used to parse it.
// Recheck which marker belongs to that manifest in both later loader paths.
// Exact private timing controls. Every row names one manifest, its W
// witness and both native gather replacements, in that order.
const SECOND_ROWS:&[(&str,bool,[&str;4])]=&[
    ("splitreplay",true,["293b6d2559ebaf786f4ac9a3511df66eae6f09b2639523238eb2aa6e213d3e9b","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","13c95b694d885cc1ad96e0aaf7e5082ee8c6b6aac4e0a4a089f3495a800b8fae","a30b95e9c0e2227a970901801d2d482b0a7dda3e8babff1a37851cccfd5a2627"]),
    ("splitreplaymeter",true,["1c4234906e504515fc6e7c7d631b5967423f290008a672f38a623b9a2dbafd3b","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","707df7c2438dd352022186a3a8801c6d289ca068f21474654128e6c803ec6700","04b62c8a23436bff7a772c30461919c39c64570acd023936b32595bea50cbbad"]),
    ("splitreplayw",true,["914f527136d9229f26a4839960f86d7fbf0776231f9131b7977b774dd5c5c7c4","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","60daa6b420c4efef9c87a5be43f563126ddab3d9baa72c22180e20e617166f5d","12a894fc5a1c96828bab9a6448bd2d98c00525df3ebfcf1b8fee427d326a4130"]),
    ("splitreplaywsharc",true,["0b94946f60443ef0b24a47496373d69deda6e8b9f775b80f8fdafc14b1516039","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","32231ed85f7dd5819e5f84067fa01d9ce0a8b7b956313d67070afb73960630cd","c3ee6d7d8980a1fd39adefaee54c195dfda324ff139244d0b666904899924fca"]),
    ("splitreplaywsharcmeter",true,["3f49442dde677345a41261e20f17228fbb5a60035301006bd03e1c4f057bd054","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","786c6f1543fd88aee312a37657bc3884fe3549d01ec361871164d885ab62d781","eea75c94f7056a9e0cdf966c6005b7c61b7c34dd3837b7f1da57d6342809d816"]),
    ("splitreplaywemissive",true,["3b253e90a63c2c602b0fa5603f3811b9ccad4b9e6f0fb4bdc581f4ff4368e5ed","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","dd76b8a86a57e44f3007ef53e47e741073041bf4ee1e3b4a5ae1063be7acb20d","d40cfefb1130cf02a12fac9afdedd39b20eff46334d8076f9da8b2d252490d7a"]),
    ("splitreplaywemissivemeter",true,["701cf997dbcfaf2ed865d72a41a9bd87a8f5d1c33afb2197029610aa42f6aa38","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","335f1f1780b276ce0b9bd58f1102c3b96b1eb3b8e9d49ec2f8cb7c91a41d4909","44592c10d13e2b789a54fc7b78884a591368f57437f241481859cd4572862cbc"]),
    ("splitreplaywemissivenee",true,["444f37f27e82599d06613dafae500140bd9ee1d7409733e38b213868a4153190","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","8bbd8e2121c30d9f50165bf70ee59b7261e5a13be56e2809611d0699c971004d","32b9f99fc2c582f26fc22517b810507ede68f5dcfaaee7166e23e95479fb8424"]),
    ("splitreplaywemissiveneemeter",true,["7c2defd5349e8242bcf18fee3921c45be63a43bf07350ae0f418eb162e0f14fc","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","93e473078c447d9234d2edd05bff58d9894b0a507a598cb60222f7c4fb67b2a1","e204ac36dd23c4fabccd31b1e3a70883e0be35bf6215bb252a2701e8f94359f4"]),
    ("splitreplaywemissiveneeintfix",true,["502cfc7b27dd92d58b16be416e0b20d37408beb9a47e00c80f6d836b3c0475fb","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","64193ab44c9d07a21d8319defbc7be96d8040dcb38e7fe52835572a77d330212","c946c39af239327fb94ea5df0f9263d03f1ecda367ae10a78a090eb7119a4a1d"]),
    ("splitreplaywemissivev3intfix",true,["a7dee43b7a5fba40f19dcdf23bbb6c9521322f30638461e8e511d8683f658f35","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","c9b7e3accbadabbca86e97fd192a44cbbf12e78ce16c06d26e6863de3c27f3f2","800e039b15af0dfb9e1855e62c10a4ff5798604334b1beab25d82456b90de2f8"]),
    ("splitreplaywemissivev3intfix2",true,["9993fa0a3d62b4caf44fd8dff65c60f8b24d07fcae7c44c003fa8008c881c868","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","aa67f6687479d9b574078a4567a0ddb6d62bfc888bfc298a135fd5ca259aa920","08d353ddc4856a29453b68458fbe0b51635fcc1f9a3a698a7061d66662327f0d"]),
    ("splitreplaywemissivev3hs2",true,["5eb546b72398c1c114b6b69203d17fc9d4980f6d6500123e85d4f7030dd6ecd4","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","0d5d889a0c3cf534d0e1d35af6479d865fe82dc46d6149e4580598dec06533c9","e1ebef8eed73db629d994d17602e6b11344648773b21adad3e62d33027f47a6a"]),
    ("initial",true,["7972beabb27a1d7b91dc30017e63b462532df83636a6b0cada6d9e464bcd9360","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","a4d4cf614652d610a3202d62f23af00c1e1dcdd18e2a071bc6215c98c2f5b7b5","c55cdb17c456ba6d9a3bb323e663584e7e6ad21a96cca24a30923f89a8a74d09"]),
    ("initialemitters",true,["66adf9ee59d143bb769c798884c0c27496c265fabe3e054708c3900d721aa70d","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","735790fbad507fed800f34eea49cde11d09414f71131b69ea22c6cff22cd59a1","6d161e323ea9aaeafd4008afaf5d5af05b5e71f7649875e44a0bab92ed28257e"]),
    ("pairedsky",true,["4e1289d90d739470d02ce9a1fd31e561444842da63575ec5731ca137ec01c86f","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","5f07a93fb8e45beae0bb98bff2402bc54b4ed8cbbb4a84e3932ceb8e89d1e219","5b3d0e28828e751ceb9d8a6e8ddd76af715cdab7c43bb07c1b7fa51cff38e20f"]),
    ("splitzcamera",true,["b78e304323edde1e3fa8e9ad2447715677431980346b321c8492a90810e28ff9","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","fcd66c49fef2886035dfb81cff32fba0dbdfe3bce67b3ae7be70e111bbc8eac1","175fa385ca9e5bde992f36f78b80eb0e1d21899f11bb65cf07e5356c9b031629"]),
    ("splitzwitness",true,["e252790a97cc8acdc906a82d2fb55fa6513d1b3b4dc4732fa6b763d5f2ffb5d7","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","7de661e766f191858d3ff5dc3e5ccc1ec60997d093f3e0ff608f3f55815d7184","cacd58e55fd16392cc8cec4c353bdd288db2983194b949296a3f9989f51b0720"]),
    ("splitzmeter",true,["d99e312b67446baf0266fc69fe154c93c414adc94f9085cf81f470233e1b0dd4","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","ac5884e5bbea02ee7cb3754a01bb94b3bbe044cfbbe002620b1ce204d91bf53f","0768340340ae27163c86b36d18f1a183f4641865e43bf93c13f9d065dd9d19a0"]),
    ("splitwmeter",true,["e36de81db8f315660fcad36d3bc1842509cee1da6eeadf9195b2d5a699fc6e45","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","870663f337544f29e7008de999f3c84f3f98594f622d2778713ba40bf9d36da7","bfb6e5af508bec3fc624b42669ea5fe121772ec4d853179c6763039c7c126e82"]),
    ("splitwquiet",true,["2c193659e6821bfd6f74c93052c168687dc49a8e75a2039e936c89ebdb1d7433","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","db4863927f9690946cf54f1907a32961b2c3a1e9ac862c754192a1b3c263537d","605747982c18fe179b4110e72f988740672bd8830262041e33663c1e89cd355e"]),
    ("receiptzcamera",true,["fb7903d97fd992cafa03797e90cfed8105b415749a17a8ce2e73dc448bdf1039","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","9de993fa1d51d2f543dafb9093a9d428ee7e815e9b79853642ff7f7093e3ce13","a14af140f6b21f8469aad9bd33413961751964af6a5de44243aa0214ed6990bc"]),
    ("receiptzwitness",true,["99b80ab2d6f0d34d6ad4dc4e17f6c64657fabda5e8c67df0bd21eace412efaff","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","382091182bf5c05170eaf33d3340e2eb9180d1304d50928741c6252cd5fd043a","309467b5e78609e4c18411aa7863f71104da72d147b51f4da0e95a91ee12490e"]),
    ("receiptzmeter",true,["c5540e9a4f3a03abf273ac19994c24a8799a48162ef007b67b11f08f5e2b2d64","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","8fdc1d70910f7b30b34381e3da106f76055066e1342c9edeb216bf76676824f4","53daa9218741efc54fbd14152b77fc2d79cd8e244de8a7031028c6f28864a079"]),
    ("receiptwmeter",true,["c589c99ec5de146a7cd7f32b6227398f2df1d919bcff0b81c58452671fdf37e5","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","013ca9b4466420cd3f752fce7a70ee70d9d6f44df15b275f824fd03dd85f8e2c","43db3061622ed712b87d7c5723ebe6eb86e55378ca04c8540982a2dbac5ac55b"]),
    ("receiptwquiet",true,["ecaa140dc8799584eb08e2bbef20eb61cd3411d74d40ff5a33a0b663a326adb7","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","40bdd9d65c68421c20705c35460bcd915c8a27b61efaef75bb260329df5c2ef0","bc860a5ba99b8b2b118e440373ddd888b7a804eb073af3d34be35eb00ef209f9"]),
    ("split",true,["f767518d1cd91d249e0c74bba34a70e7aa6a188dd4401b435f8aa1f126eac298","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","b7682e04b35b9a2e2e408da84a204d6b25efc217bb8a5734dcb38ad2599ee176","4f03f8e24e6ba0069751dcfad2330e8bc0a0516ba00ad5d8510c4c8fb2d9bf68"]),
    ("splitmeter",true,["9d2fbd7a3a8a7283aa2bfa002afcbe7f58a826467d398219625bb58d2294ad2a","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","d6a46beb6d18501086ae111068b9bf9c979aa0507f91908cc17e55dfa8255add","20882cd1cb062256ac83160a25fa556dda0691df4479c2936e986d71a5707c70"]),
    ("receiptmeter",true,["f4e448c2fbf95ebd0f08826e5432e1b57aa2eca13f3a9e135e2b8059bbf95558","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","f92a18c614d5462324d5811dd7222c2d76218dc1bd8346e839b18f13edae512d","adcc48c7728c61f5326a706ad6ac81198af829ecd7425347f8cc229db8ece229"]),
    ("receiptshare",true,["7fc504120de134804053750d5ad0203d083c5797081737d06d16fb71e4d3c55c","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","0b9b607e8960df6c4b638cf7c8944faa56619bf93bc8ca5d0aae44de43587a2b","ce3f389583f1d8ff6bfdd7c1c82a74076da53026beea42f2d0c88ba476b3cc71"]),
    ("splitshare",true,["77061d68ee6239fb30036c1809e75931efd339456451a4ab0a111ec52105bc9f","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","79ff7a4f1b32ef55cd78dc5ed032e7b73d76140504932b5fa5b62ef3bce64d52","98745f33204e8fde41a5d109c4da2ea943afea83f60bf2608913ee3bc80c6bb4"]),
    ("receipt",true,["b2f23d61a41fcd8738844f026d218763c3f5751c57cf5583d3e24919140e5407","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","b1b314b9d5a76e53461e01c1e87829ed2fc069b982c47249364e5920d39aa564","d949e8a0ed228a0d264335ff7c8e88f7042fd3a5a40fee860a3d1fe19d6929d4"]),
    ("receipt",false,["013352cb5abebe819ba48a2d4bc849ef5a73e45f8524f2d143286e630b3b7030","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","d68153332880a91bd1b8d0ebcce216afc97e1eb507e24843e7d5b74a5d0fb2d0","50b20f3c47cd2000d8d06cd59b0663a74f6d0959d9adee1a08de46c0f1443b57"]),
    ("writer",true,["96c841484dee08f51585fab5aea160acde17d8c8088b6ef933084f64604981fd","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","b84201c9730ada91893bc0b05e0de0df716a7f40072c5a6150d298c361fa10f5","441b60d66de01465bc6d8823deda2979bacaaab6040d7491ee5787aaf986c305"]),
    ("visits",true,["4b02f35dd2760f52b65ecdaabaa850b2067e21d4a6c6f11a322c6f4a650a523c","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","3e5935d98650eb42f11cdce6dcbc51aeab7bd022fbf5a93cf9c26776b56bf0e3","47ccf57c7e419d4cd0cf66cd8f5e5053bbdc6613d424ff40dc658a38f9f7681f"]),
    ("writer-ticket",true,["b2910be8ad2b9606d47721d4fa48a77a5f915acc074cd4f3af2405dacbe993a6","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","e3bb9f5b098e9572da0cecadac5fa28e85c1baa77b62796df4c7cc75b4f62e41","49c77dc2322c120a0ddf82889cb88a102632a1b7e66b0588476891e770f49be4"]),
    ("reservoir",true,["5858925831e7d48ef45b71f3f17877ad4d2906b5a830ba79e749d5af01008536","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","8da7f350415c3f18af189dddcd628b19b75e5b9bccdafbbda7f8162329b0e0fb","e224e473294312d313b70a1db49fe4310c2e8f9a13bf77704b2e31bfe486553e"]),
    ("core",false,["6a0d82c687553dee78ceae76a8f27ea601d65022608c95a266058e0ad6cb295e","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","4524eada71faec8453e83e6b45d3272b95f9a66f576368a91dd93d896257eb1d","8620780259047bb4fb9c966b0a030acba407d7f9243c19dc6a722f30629e692a"]),
    ("fold",false,["9538ac6dd75e751aa48bf293a2d397e68f7023f20e39cfa0de9819d4b639b4ae","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","6df2aa3168019d29f46ec58d23eed377167996e9531702c245c0303508c26a08","5fcd99afbbec39e13e09af7853f75060f6f12faa4e44696409a63d19f75fab24"]),
    ("gate",false,["ced9038dbdd60f30d122b52bdb247adcf4d959ea9c32241366b63cec394a7ab5","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","8fd26bd65882fb61a2df73854b8125c8c2e890ba7e74079fdf3678d10ddc67e3","ca8be5257788328a1132b6b1eaab4cbf5730bbfd98ba871021f8510286f09107"]),
    ("core",true,["4fc0232d80bbec1cf2970809f1f8b98cdb25f9d46e91411138021f34af9b3780","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","19d7ca04cd8fb92d03fdd690fa915ab2a8719cd1ec9a31427852b6d3ef566c49","b29f04b2b86d35a1b23867e3e00cd426ee7b3c36019861f1ac5eef982c91fa8d"]),
    ("fold",true,["956b0196676e7e3b15890b7d7d90a40fe1bbb2e5999557f030ba2a3258660a20","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","8f4c37d8ed7ea3198fe01737de0730ccfa8b0077ac88f60928a537886e9f6c04","bee9019b2e915913131746f28c16dd2ef0bb98a39c87c7d8ca55582e2431a61b"]),
    ("gate",true,["6481f644f7609f808bb326365cd6f760168dcf41b5473ae89b374751b43bec40","a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f","65f6d6495d3857662ed9a2de54f328b414c3a9e796c3a7683b0a28c3a7c81920","fd058ff85d08d27ed414597a68bd11d2b4fbf5faa8db8a14c183db59b473dd43"]),
];
fn second_identity(id:blake3::Hash)->Option<(&'static str,bool)> {
    for &(name,two,keys) in SECOND_ROWS {
        if id==blake3::Hash::from_hex(keys[0]).ok()? {return Some((name,two));}
    }
    None
}
// Outer None rejects a mismatch. Inner None continues through the original
// gates. No standalone shader, marker or profile name can select an overlay.
fn second_abi(id:blake3::Hash,w:blake3::Hash,g:[blake3::Hash;2],fresh:&[u8],
              armed:bool,hidden:bool,request:Option<&str>)->Option<Option<bool>> {
    let mut partial=false;
    for &(name,two,keys) in SECOND_ROWS {
        let [Some(root),Some(witness),Some(a),Some(b)]=keys.map(|s|blake3::Hash::from_hex(s).ok()) else {return None;};
        if id==root {
            let marker:&[u8]=if split_name(name) {SPLIT_MARK} else if two {TWO_QUIET_MARK} else {b"fresh-need-p0-v1"};
            if request==Some(name) && hidden && two==armed && fresh==marker && w==witness && g==[a,b] {
                return Some(Some(two));
            }
            return None;
        }
        partial|=g.contains(&a)||g.contains(&b);
    }
    if partial || request.is_some() {None} else {Some(None)}
}
#[cfg(test)]
#[test]
fn private_second_only_for_reviewed_pairs() {
    let unrelated=blake3::hash(b"unrelated");
    assert_eq!(second_abi(unrelated,unrelated,[unrelated;2],b"",false,false,None),Some(None));
    assert_eq!(second_abi(unrelated,unrelated,[unrelated;2],b"",false,true,Some("core")),None);
    assert!(!SECOND_ROWS.is_empty());
    for &(name,two,keys) in SECOND_ROWS {
        let [id,w,a,b]=keys.map(|s|blake3::Hash::from_hex(s).unwrap());
        let m:&[u8]=if split_name(name) {SPLIT_MARK} else if two {TWO_QUIET_MARK} else {b"fresh-need-p0-v1"};
        assert_eq!(second_identity(id),Some((name,two)));
        assert_eq!(second_abi(id,w,[a,b],m,two,true,Some(name)),Some(Some(two)));
        assert_eq!(second_abi(id,w,[a,b],m,two,false,Some(name)),None);
        assert_eq!(second_abi(id,w,[a,b],m,!two,true,Some(name)),None);
        assert_eq!(second_abi(id,w,[a,b],m,two,true,None),None);
        assert_eq!(second_abi(id,w,[a,b],m,two,true,Some("other")),None);
        assert_eq!(second_abi(id,w,[a,b],TRANSFER_MARK,two,true,Some(name)),None);
        assert_eq!(second_abi(id,w,[b,a],m,two,true,Some(name)),None);
        assert_eq!(second_abi(id,w,[a,unrelated],m,two,true,Some(name)),None);
        assert_eq!(second_abi(id,unrelated,[a,b],m,two,true,Some(name)),None);
        assert_eq!(second_abi(unrelated,w,[a,b],m,two,true,None),None);
    }
}

fn two_offer_mark(p:&Pack)->Option<&'static [u8]> {
    if !p.two_offer {return None;}
    let id=p.retry_id?;
    if let Some((name,true))=second_identity(id) {return Some(if split_name(name) {SPLIT_MARK} else {TWO_QUIET_MARK});}
    if id==blake3::Hash::from_hex(PUBLICATION_V3_KEYS[0]).ok()? {return Some(PUBLICATION_V3_MARK);}
    if id==blake3::Hash::from_hex(PUBLICATION_V2_KEYS[0]).ok()? {return Some(PUBLICATION_V2_MARK);}
    if id==blake3::Hash::from_hex(PUBLICATION_KEYS[0]).ok()? {return Some(PUBLICATION_MARK);}
    if id==blake3::Hash::from_hex(STRATA_KEYS[0]).ok()? {return Some(STRATA_MARK);}
    if id==blake3::Hash::from_hex(TEMPORAL_SHADE_KEYS[0]).ok()? {return Some(TEMPORAL_SHADE_MARK);}
    if id==blake3::Hash::from_hex(TEMPORAL_OFFER_KEYS[0]).ok()? {return Some(TEMPORAL_OFFER_MARK);}
    if id==blake3::Hash::from_hex(TRANSFER_KEYS[0]).ok()? {return Some(TRANSFER_MARK);}
    if id==blake3::Hash::from_hex(TWO_QUIET_KEYS[0]).ok()? {return Some(TWO_QUIET_MARK);}
    if id==blake3::Hash::from_hex(TWO_OFFER_KEYS[0]).ok()? {return Some(TWO_OFFER_MARK);}
    None
}
pub(crate) fn two_offer_quiet()->bool {
    pack().and_then(two_offer_mark).is_some_and(|m|m==TWO_QUIET_MARK || m==SPLIT_MARK)
}
fn two_offer_visibility(mark:&[u8],hidden:bool)->bool {
    mark==TWO_QUIET_MARK || (hidden && (mark==SPLIT_MARK || mark==TWO_OFFER_MARK || mark==TRANSFER_MARK || mark==TEMPORAL_OFFER_MARK || mark==TEMPORAL_SHADE_MARK || mark==STRATA_MARK || mark==PUBLICATION_MARK || mark==PUBLICATION_V2_MARK || mark==PUBLICATION_V3_MARK))
}
fn two_offer_abi(id:blake3::Hash, w:blake3::Hash, g:[blake3::Hash;2],
                 fresh:&[u8], armed:bool) -> Option<bool> {
    for (keys,marker) in [(TWO_OFFER_KEYS,TWO_OFFER_MARK),(TWO_QUIET_KEYS,TWO_QUIET_MARK),(TRANSFER_KEYS,TRANSFER_MARK),(TEMPORAL_OFFER_KEYS,TEMPORAL_OFFER_MARK),(TEMPORAL_SHADE_KEYS,TEMPORAL_SHADE_MARK),(STRATA_KEYS,STRATA_MARK),(PUBLICATION_KEYS,PUBLICATION_MARK),(PUBLICATION_V2_KEYS,PUBLICATION_V2_MARK),(PUBLICATION_V3_KEYS,PUBLICATION_V3_MARK)] {
        let [Some(root),Some(witness),Some(a),Some(b)]=keys.map(|s|blake3::Hash::from_hex(s).ok()) else {return None;};
        if armed && id==root && w==witness && g==[a,b] && fresh==marker {return Some(true);}
        if id==root || fresh==marker || g.contains(&a) || g.contains(&b) {return None;}
    }
    (!armed).then_some(false)
}
fn verify_two_offer(p:&Pack,dir:&Path)->Option<bool> {
    let cfg = crate::pt_config::get();
    let mq = &cfg.material_queue;
    let rr = &cfg.ray_reconstruction;
    let after=|id:&str| p.shaders.get(id).map(|s|s.after);
    let fresh=std::fs::read(dir.join("fresh-v1")).unwrap_or_default();
    let armed=mq.two_offer.is_on();
    let transfer=mq.transfer.is_on();
    if !transfer_request(&fresh,armed,transfer) {return None;}
    let temporal=mq.temporal_offer.is_on();
    if !temporal_offer_request(&fresh,armed,temporal,transfer) {return None;}
    let shade=mq.temporal_shade.is_on();
    if !temporal_shade_request(&fresh,armed,shade,temporal,transfer) {return None;}
    let strata=mq.strata.is_on();
    let strata_conflict=transfer || temporal || shade || mq.second.is_some();
    if !strata_request(&fresh,armed,strata,strata_conflict) {return None;}
    let publication=mq.publication.is_on();
    let publication_conflict=strata || strata_conflict || mq.temporal_shade.is_present();
    if !publication_request(&fresh,armed,publication,publication_conflict) {return None;}
    let hidden=cfg.live_window.hidden.is_on();
    let request=mq.second.map(|s| s.name());
    let g=[after("2dc364df5d3278b8")?,after("940c2635dc1312f4")?];
    let playback=mq.recover_materials.is_present();
    let split_text=flag_str(mq.split);
    let exact=mq.exact_replay.is_on() && mq.retry.is_on() && rr.guard.is_on() && mq.two_offer.is_on()
        && !mq.early_private.is_present() && !mq.publication.is_present();
    if !split_gate(request,split_text,&fresh,hidden,playback,exact) {return None;}
    if playback && !conditional::play() {return None;}
    let permit=hidden || (playback && request==Some("receipt"));
    let test=second_abi(p.retry_id?,after(TRACE)?,g,&fresh,armed,permit,request)?;
    if playback && test.is_none(){return None;}
    let active=if let Some(two)=test {two} else {
        two_offer_abi(p.retry_id?,after(TRACE)?,g,&fresh,armed)?
    };
    if active || test.is_some() {
        if (active && !two_offer_visibility(&fresh,hidden))
            || !(mq.wide_queue.is_on() && mq.predict.is_on() && mq.fresh.is_on()
                 && mq.replay.is_on() && mq.near.is_on() && cfg.core.sun.is_on()
                 && cfg.core.local.is_on() && rr.camera.is_on() && rr.camera_sign.is_on()
                 && rr.packet.is_on() && rr.lens.is_on() && rr.raster.is_on()
                 && rr.viewport.is_on())
            || rr.native_rays != larp_pt_contract::config::NativeRays::Xy
            || cfg.live_window.live_rays.is_some()
            || p.reuse || p.probe || p.live.is_some() || dir.join("predict-v1").exists()
            || (active && (crate::rt::pt_predict::two_offer_bytes(false).is_none()
                      || crate::rt::pt_predict::two_offer_bytes(true).is_none()))
            {return None;}
        let marker=std::fs::read(dir.join("near-v1")).ok()?;
        let p_hash=blake3::hash(&std::fs::read(dir.join("near/manifest.txt")).ok()?);
        let k_hash=blake3::hash(&std::fs::read(dir.join("near/kernels.txt")).ok()?);
        if !layout_matches(true,&marker,&fresh,p_hash,k_hash) {return None;}
        for s in p.shaders.values().filter(|s|matches!(s.role,Role::Gather|Role::Witness)) {
            if blake3::hash(&std::fs::read(&s.file).ok()?)!=s.after {return None;}
        }
    }
    if let Some(two)=test {
        let profile=request?;
        tracing::info!(profile,two,"PT_SECOND verified overlay");
        if playback {tracing::info!(two,"PT_RECOVER_MATERIALS verified playback");}
    }
    Some(active)
}
pub(crate) fn two_offer_profile()->bool {pack().is_some_and(|p|p.two_offer)}

#[cfg(test)]
#[test]
fn publication_v3_requires_both_matched_gathers_and_hidden_request() {
    let [id,w,a,b]=PUBLICATION_V3_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [old,ow,oa,ob]=PUBLICATION_V2_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let p=blake3::Hash::from_hex(WIDE_P).unwrap();
    let k=blake3::Hash::from_hex(TEMPORAL_OFFER_K).unwrap();
    let wide=b"queue-262144-r3072-v2";
    let t=PUBLICATION_V3_MARK;
    assert_eq!(ow,w);
    assert!(!two_offer_visibility(t,false));
    assert!(two_offer_visibility(t,true));
    assert!(publication_request(t,true,true,false));
    assert!(!publication_request(t,false,true,false));
    assert!(!publication_request(t,true,false,false));
    assert!(!publication_request(t,true,true,true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,false),None);
    assert_eq!(two_offer_abi(old,w,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,old,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[oa,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,ob],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,b],PUBLICATION_V2_MARK,true),None);
    assert_eq!(two_offer_abi(old,w,[oa,ob],t,true),None);
    assert_eq!(two_offer_abi(old,w,[oa,ob],PUBLICATION_V2_MARK,true),Some(true));
    assert!(layout_matches(true,wide,t,p,k));
    assert!(!layout_matches(false,wide,t,p,k));
    for other in [STRATA_K,TWO_QUIET_K,TWO_OFFER_K,TRANSFER_K,WIDE_K] {
        assert!(!layout_matches(true,wide,t,p,blake3::Hash::from_hex(other).unwrap()));
    }
}

#[cfg(test)]
#[test]
fn publication_v2_requires_both_matched_gathers_and_hidden_request() {
    let [id,w,a,b]=PUBLICATION_V2_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [old,ow,oa,ob]=PUBLICATION_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let p=blake3::Hash::from_hex(WIDE_P).unwrap();
    let k=blake3::Hash::from_hex(TEMPORAL_OFFER_K).unwrap();
    let wide=b"queue-262144-r3072-v2";
    let t=PUBLICATION_V2_MARK;
    assert_eq!(ow,w);
    assert!(!two_offer_visibility(t,false));
    assert!(two_offer_visibility(t,true));
    assert!(publication_request(t,true,true,false));
    assert!(!publication_request(t,false,true,false));
    assert!(!publication_request(t,true,false,false));
    assert!(!publication_request(t,true,true,true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,false),None);
    assert_eq!(two_offer_abi(old,w,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,old,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[oa,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,ob],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,b],PUBLICATION_MARK,true),None);
    assert_eq!(two_offer_abi(old,w,[oa,ob],t,true),None);
    assert_eq!(two_offer_abi(old,w,[oa,ob],PUBLICATION_MARK,true),Some(true));
    assert!(layout_matches(true,wide,t,p,k));
    assert!(!layout_matches(false,wide,t,p,k));
    for other in [STRATA_K,TWO_QUIET_K,TWO_OFFER_K,TRANSFER_K,WIDE_K] {
        assert!(!layout_matches(true,wide,t,p,blake3::Hash::from_hex(other).unwrap()));
    }
}

#[cfg(test)]
#[test]
fn publication_rejects_mixed_activations_and_gathers() {
    let [id,w,a,b]=PUBLICATION_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [old,_,oa,ob]=TEMPORAL_SHADE_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let p=blake3::Hash::from_hex(WIDE_P).unwrap();
    let k=blake3::Hash::from_hex(TEMPORAL_OFFER_K).unwrap();
    let wide=b"queue-262144-r3072-v2";
    let t=PUBLICATION_MARK;
    assert!(!two_offer_visibility(t,false));
    assert!(two_offer_visibility(t,true));
    assert!(publication_request(t,true,true,false));
    assert!(!publication_request(t,false,true,false));
    assert!(!publication_request(t,true,false,false));
    assert!(!publication_request(t,true,true,true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,false),None);
    assert_eq!(two_offer_abi(old,w,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,old,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[oa,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,ob],t,true),None);
    assert_eq!(two_offer_abi(old,w,[oa,ob],TEMPORAL_SHADE_MARK,true),Some(true));
    assert!(layout_matches(true,wide,t,p,k));
    assert!(!layout_matches(false,wide,t,p,k));
    for other in [STRATA_K,TWO_QUIET_K,TWO_OFFER_K,TRANSFER_K,WIDE_K] {
        assert!(!layout_matches(true,wide,t,p,blake3::Hash::from_hex(other).unwrap()));
    }
    for other in [STRATA_MARK,TEMPORAL_SHADE_MARK,TEMPORAL_OFFER_MARK,TRANSFER_MARK,TWO_QUIET_MARK,TWO_OFFER_MARK] {
        assert!(!publication_request(other,true,true,false));
        assert_eq!(two_offer_abi(id,w,[a,b],other,true),None);
    }
}

#[cfg(test)]
#[test]
fn strata_requires_matched_gather_revalidate_and_hidden_arm() {
    let [id,w,a,b]=STRATA_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [q,_,qa,qb]=TWO_QUIET_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let p=blake3::Hash::from_hex(WIDE_P).unwrap();
    let k=blake3::Hash::from_hex(STRATA_K).unwrap();
    let wide=b"queue-262144-r3072-v2";
    let t=STRATA_MARK;
    assert!(!two_offer_visibility(t,false));
    assert!(two_offer_visibility(t,true));
    assert!(strata_request(t,true,true,false));
    assert!(!strata_request(t,false,true,false));
    assert!(!strata_request(t,true,false,false));
    assert!(!strata_request(t,true,true,true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,false),None);
    assert_eq!(two_offer_abi(q,w,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,q,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[qa,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,qb],t,true),None);
    assert_eq!(two_offer_abi(q,w,[qa,qb],t,true),None);
    assert_eq!(two_offer_abi(q,w,[qa,qb],TWO_QUIET_MARK,true),Some(true));
    assert!(layout_matches(true,wide,t,p,k));
    assert!(!layout_matches(false,wide,t,p,k));
    assert!(!layout_matches(true,wide,t,q,k));
    assert!(!layout_matches(true,b"queue-262144-v1",t,p,k));
    for other in [TWO_QUIET_K,TWO_OFFER_K,TRANSFER_K,TEMPORAL_OFFER_K,WIDE_K] {
        assert!(!layout_matches(true,wide,t,p,blake3::Hash::from_hex(other).unwrap()));
    }
    for m in [TWO_QUIET_MARK,TWO_OFFER_MARK,TRANSFER_MARK,TEMPORAL_OFFER_MARK,TEMPORAL_SHADE_MARK,REUSE_MARK,PAIR_MARK,LIVE_MARK] {
        assert!(!strata_request(m,true,true,false));
        assert_eq!(two_offer_abi(id,w,[a,b],m,true),None);
        assert!(!layout_matches(true,wide,m,p,k));
    }
}

#[cfg(test)]
#[test]
fn temporal_shade_rejects_meter_mix_and_requires_hidden_activation() {
    let [id,w,a,b]=TEMPORAL_SHADE_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [old,_,oa,ob]=TEMPORAL_OFFER_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let p=blake3::Hash::from_hex(WIDE_P).unwrap();
    let k=blake3::Hash::from_hex(TEMPORAL_OFFER_K).unwrap();
    let qk=blake3::Hash::from_hex(TWO_QUIET_K).unwrap();
    let wide=b"queue-262144-r3072-v2";
    let t=TEMPORAL_SHADE_MARK;
    assert!(!two_offer_visibility(t,false));
    assert!(two_offer_visibility(t,true));
    assert!(temporal_shade_request(t,true,true,false,false));
    assert!(!temporal_shade_request(t,false,true,false,false));
    assert!(!temporal_shade_request(t,true,false,false,false));
    assert!(!temporal_shade_request(t,true,true,true,false));
    assert!(!temporal_shade_request(t,true,true,false,true));
    assert!(temporal_offer_request(t,true,false,false));
    assert_eq!(two_offer_abi(id,w,[a,b],t,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,false),None);
    assert_eq!(two_offer_abi(old,w,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,old,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[oa,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,ob],t,true),None);
    assert_eq!(two_offer_abi(old,w,[oa,ob],t,true),None);
    assert_eq!(two_offer_abi(old,w,[oa,ob],TEMPORAL_OFFER_MARK,true),Some(true));
    assert!(layout_matches(true,wide,t,p,k));
    assert!(!layout_matches(true,wide,t,p,qk));
    assert!(!layout_matches(false,wide,t,p,k));
    for m in [TWO_QUIET_MARK,TWO_OFFER_MARK,TRANSFER_MARK,TEMPORAL_OFFER_MARK,REUSE_MARK,PAIR_MARK,LIVE_MARK] {
        assert!(!temporal_shade_request(m,true,true,false,false));
        assert_eq!(two_offer_abi(id,w,[a,b],m,true),None);
    }
}

#[cfg(test)]
#[test]
fn temporal_offer_requires_exact_parent_and_hidden_opt_in() {
    let [id,w,a,b]=TEMPORAL_OFFER_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [q,_,qa,qb]=TWO_QUIET_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let p=blake3::Hash::from_hex(WIDE_P).unwrap();
    let k=blake3::Hash::from_hex(TEMPORAL_OFFER_K).unwrap();
    let qk=blake3::Hash::from_hex(TWO_QUIET_K).unwrap();
    let xk=blake3::Hash::from_hex(TRANSFER_K).unwrap();
    let marker=b"queue-262144-r3072-v2";
    let t=TEMPORAL_OFFER_MARK;
    assert!(!two_offer_visibility(t,false));
    assert!(two_offer_visibility(t,true));
    assert!(!temporal_offer_request(t,true,true,true));
    assert!(!temporal_offer_request(t,true,false,false));
    assert!(!temporal_offer_request(t,false,true,false));
    assert!(temporal_offer_request(t,true,true,false));
    assert!(temporal_offer_kernel("Temporal",true));
    assert!(!temporal_offer_kernel("Temporal",false));
    assert!(!temporal_offer_kernel("Temporal.dxil",true));
    for kernel in NEAR_KERNELS {
        assert!(temporal_offer_kernel(kernel,true));
        assert!(temporal_offer_kernel(kernel,false));
    }
    assert_eq!(two_offer_abi(id,w,[a,b],t,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],t,false),None);
    assert_eq!(two_offer_abi(id,q,[a,b],t,true),None);
    assert_eq!(two_offer_abi(q,w,[a,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[qa,b],t,true),None);
    assert_eq!(two_offer_abi(id,w,[a,qb],t,true),None);
    assert!(layout_matches(true,marker,t,p,k));
    assert!(!layout_matches(true,marker,t,p,qk));
    assert!(!layout_matches(true,marker,t,p,xk));
    assert!(!layout_matches(false,marker,t,p,k));
    for m in [TWO_QUIET_MARK,TWO_OFFER_MARK,TRANSFER_MARK,REUSE_MARK,PAIR_MARK,LIVE_MARK] {
        assert!(!temporal_offer_request(m,true,true,false));
        assert_eq!(two_offer_abi(id,w,[a,b],m,true),None);
        assert!(!layout_matches(true,marker,m,p,k));
    }
}

#[cfg(test)]
#[test]
fn transfer_rejects_mixed_packs_and_visible_runs() {
    let [id,w,a,b]=TRANSFER_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [q,_,qa,qb]=TWO_QUIET_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let p=blake3::Hash::from_hex(WIDE_P).unwrap();
    let k=blake3::Hash::from_hex(TRANSFER_K).unwrap();
    let qk=blake3::Hash::from_hex(TWO_QUIET_K).unwrap();
    let marker=b"queue-262144-r3072-v2";
    assert!(two_offer_visibility(TRANSFER_MARK,true));
    assert!(!two_offer_visibility(TRANSFER_MARK,false));
    assert!(transfer_request(TRANSFER_MARK,true,true));
    assert!(!transfer_request(TRANSFER_MARK,false,true));
    assert!(!transfer_request(TRANSFER_MARK,true,false));
    assert!(!transfer_request(TWO_QUIET_MARK,true,true));
    assert_eq!(two_offer_abi(id,w,[a,b],TRANSFER_MARK,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],TRANSFER_MARK,false),None);
    assert_eq!(two_offer_abi(id,q,[a,b],TRANSFER_MARK,true),None);
    assert_eq!(two_offer_abi(q,w,[a,b],TRANSFER_MARK,true),None);
    assert_eq!(two_offer_abi(id,w,[a,qb],TRANSFER_MARK,true),None);
    assert_eq!(two_offer_abi(id,w,[qa,b],TRANSFER_MARK,true),None);
    assert!(layout_matches(true,marker,TRANSFER_MARK,p,k));
    for old in [TWO_OFFER_MARK,TWO_QUIET_MARK,REUSE_MARK,PAIR_MARK,LIVE_MARK] {
        assert_eq!(two_offer_abi(id,w,[a,b],old,true),None);
        assert!(!layout_matches(true,marker,old,p,k));
    }
    assert!(!layout_matches(true,marker,TRANSFER_MARK,p,qk));
    assert!(!layout_matches(true,marker,TRANSFER_MARK,q,k));
    assert!(!layout_matches(false,b"queue-262144-v1",b"",q,k));
}

#[cfg(test)]
#[test]
fn quiet_needs_complete_opt_in_and_cannot_mix_with_meter() {
    let [id,w,a,b]=TWO_QUIET_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let [other,nw,na,nb]=TWO_OFFER_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    assert_ne!(id,other);
    assert_eq!(w,nw);
    assert_ne!(a,na);
    assert_ne!(b,nb);
    let marker=b"queue-262144-r3072-v2";
    let wp=blake3::Hash::from_hex(WIDE_P).unwrap();
    let qk=blake3::Hash::from_hex(TWO_QUIET_K).unwrap();
    let tk=blake3::Hash::from_hex(TWO_OFFER_K).unwrap();
    assert!(two_offer_visibility(TWO_QUIET_MARK,false));
    assert!(two_offer_visibility(TWO_QUIET_MARK,true));
    assert!(two_offer_visibility(TWO_OFFER_MARK,true));
    assert!(!two_offer_visibility(TWO_OFFER_MARK,false));
    assert!(!two_offer_visibility(REUSE_MARK,true));
    for armed in [false,true] {
        for fresh in [TWO_QUIET_MARK,TWO_OFFER_MARK,REUSE_MARK] {
            for root in [id,other] {
                for pair in [[a,b],[na,nb],[na,b],[a,nb],[b,a],[a,a]] {
                    let accept=armed && ((root==id && pair==[a,b] && fresh==TWO_QUIET_MARK)
                        || (root==other && pair==[na,nb] && fresh==TWO_OFFER_MARK));
                    assert_eq!(two_offer_abi(root,w,pair,fresh,armed),accept.then_some(true));
                }
            }
        }
    }
    assert_eq!(two_offer_abi(id,other,[a,b],TWO_QUIET_MARK,true),None);
    assert_eq!(two_offer_abi(w,w,[w,w],b"",true),None);
    for fresh in [TWO_QUIET_MARK,TWO_OFFER_MARK,REUSE_MARK,LIVE_MARK,PROBE_MARK] {
        assert_eq!(layout_matches(true,marker,fresh,wp,qk),fresh==TWO_QUIET_MARK);
        assert_eq!(layout_matches(true,marker,fresh,wp,tk),fresh==TWO_OFFER_MARK);
    }
    assert!(!layout_matches(false,b"queue-262144-v1",b"",id,qk));
    assert!(!layout_matches(true,marker,TWO_QUIET_MARK,id,qk));
    assert!(!layout_matches(true,b"",TWO_QUIET_MARK,wp,qk));
}

#[cfg(test)]
#[test]
fn two_offer_disallows_partial_packs() {
    let [id,w,a,b]=TWO_OFFER_KEYS.map(|s|blake3::Hash::from_hex(s).unwrap());
    let wp=blake3::Hash::from_hex(WIDE_P).unwrap();
    let wk=blake3::Hash::from_hex(WIDE_K).unwrap();
    let tk=blake3::Hash::from_hex(TWO_OFFER_K).unwrap();
    let rk=blake3::Hash::from_hex(REUSE_K).unwrap();
    let wide=b"queue-262144-r3072-v2";
    assert_eq!(two_offer_abi(id,w,[a,b],TWO_OFFER_MARK,true),Some(true));
    assert_eq!(two_offer_abi(id,w,[a,b],TWO_OFFER_MARK,false),None);
    assert_eq!(two_offer_abi(id,w,[b,a],TWO_OFFER_MARK,true),None);
    assert_eq!(two_offer_abi(id,w,[a,b],REUSE_MARK,true),None);
    assert_eq!(two_offer_abi(id,a,[a,b],TWO_OFFER_MARK,true),None);
    assert_eq!(two_offer_abi(w,w,[a,w],REUSE_MARK,false),None);
    assert_eq!(two_offer_abi(w,w,[w,b],REUSE_MARK,false),None);
    assert_eq!(two_offer_abi(w,w,[w,w],REUSE_MARK,false),Some(false));
    assert!(layout_matches(true,wide,TWO_OFFER_MARK,wp,tk));
    for k in [wk,rk,w] {assert!(!layout_matches(true,wide,TWO_OFFER_MARK,wp,k));}
    for marker in [REUSE_MARK,LIVE_MARK,PROBE_MARK,PAIR_MARK,b"fresh-need-p0-v1".as_slice()] {
        assert!(!layout_matches(true,wide,marker,wp,tk));
    }
    assert!(!layout_matches(false,b"queue-262144-v1",b"",id,tk));
    assert!(!layout_matches(true,wide,TWO_OFFER_MARK,id,tk));
}

fn layout_matches(wide:bool, marker:&[u8], fresh:&[u8], p:blake3::Hash, k:blake3::Hash)->bool {
    let Ok(wp)=blake3::Hash::from_hex(WIDE_P) else {return false};
    let Ok(wk)=blake3::Hash::from_hex(WIDE_K) else {return false};
    let Ok(rk)=blake3::Hash::from_hex(REUSE_K) else {return false};
    let Ok(tk)=blake3::Hash::from_hex(TWO_OFFER_K) else {return false};
    let Ok(qk)=blake3::Hash::from_hex(TWO_QUIET_K) else {return false};
    let Ok(xt)=blake3::Hash::from_hex(TRANSFER_K) else {return false};
    let Ok(tt)=blake3::Hash::from_hex(TEMPORAL_OFFER_K) else {return false};
    let Ok(sk)=blake3::Hash::from_hex(STRATA_K) else {return false};
    if fresh==STRATA_MARK || k==sk {
        return wide && marker==b"queue-262144-r3072-v2" && fresh==STRATA_MARK && p==wp && k==sk;
    }
    let temporal=fresh==TEMPORAL_OFFER_MARK || fresh==TEMPORAL_SHADE_MARK || fresh==PUBLICATION_MARK || fresh==PUBLICATION_V2_MARK || fresh==PUBLICATION_V3_MARK;
    if temporal || k==tt {
        return wide && marker==b"queue-262144-r3072-v2" && temporal && p==wp && k==tt;
    }
    if fresh==TRANSFER_MARK || k==xt {
        return wide && marker==b"queue-262144-r3072-v2" && fresh==TRANSFER_MARK && p==wp && k==xt;
    }
    if fresh==TWO_QUIET_MARK || fresh==SPLIT_MARK || k==qk {
        return wide && marker==b"queue-262144-r3072-v2" && (fresh==TWO_QUIET_MARK || fresh==SPLIT_MARK) && p==wp && k==qk;
    }
    if fresh==TWO_OFFER_MARK || k==tk {
        return wide && marker==b"queue-262144-r3072-v2" && fresh==TWO_OFFER_MARK && p==wp && k==tk;
    }
    if fresh==REUSE_MARK || k==rk {
        return wide && marker==b"queue-262144-r3072-v2" && fresh==REUSE_MARK && p==wp && k==rk;
    }
    match (wide,marker) {
        // Keep earlier independent v1 diagnostics, never mix the new P and old K or vice versa.
        (false,b"queue-262144-v1") => p!=wp && k!=wk,
        (true,b"queue-262144-r3072-v2") => (fresh==b"fresh-need-p0-v1" || fresh==LIVE_MARK || fresh==PROBE_MARK || fresh==PAIR_MARK) && p==wp && k==wk,
        _=>false,
    }
}
#[cfg(test)]
#[test]
fn wide_layout_cannot_mix_p_and_k() {
    let wp=blake3::Hash::from_hex(WIDE_P).unwrap();
    let wk=blake3::Hash::from_hex(WIDE_K).unwrap();
    let old=blake3::hash(b"legacy");
    for flag in [false,true] {
        for v2 in [false,true] {
            for p in [old,wp] {
                for k in [old,wk] {
                    for fresh in [false,true] {
                        let marker:&[u8]=if v2 {b"queue-262144-r3072-v2"} else {b"queue-262144-v1"};
                        let fp:&[u8]=if fresh {b"fresh-need-p0-v1"} else {b"other"};
                        assert_eq!(layout_matches(flag,marker,fp,p,k),
                            flag==v2 && (p==wp)==v2 && (k==wk)==v2 && (fresh||!v2));
                    }
                }
            }
        }
    }
    assert!(!layout_matches(true,b"",b"fresh-need-p0-v1",wp,wk));
}




// The audit writes an exact 64 KiB within the wide layout only. Keep all
// stock, older PT and partially installed packs out of the probe path.

const PAIR_MARK:&[u8]=b"fresh-depth4-scene-v1";
const PAIR_MANIFEST:&str="37bc08a0bb5a2c0825d29adc1ca0b44baea7f55893eff24bb825479623dc11ad";
const PAIR_EARLY:&str="f6ba8f45ae0fb6ebee098f5a1d639f5b24c2dd6f7a660936e77d6bb47e5991f7";
fn paired_manifest(id:blake3::Hash,w:blake3::Hash,ab:[blake3::Hash;2],fresh:&[u8],armed:bool,paired:bool)
    ->Option<(bool,bool)>{
    let (root,shader)=(blake3::Hash::from_hex(PAIR_MANIFEST).ok()?,blake3::Hash::from_hex(PAIR_EARLY).ok()?);
    if id==root || paired || fresh==PAIR_MARK || w==shader {
        let [_,Some(a),Some(b)]=PROBE_KEYS.map(|x|blake3::Hash::from_hex(x).ok()) else{return None;};
        return (armed && paired && id==root && w==shader && fresh==PAIR_MARK && ab==[a,b]).then_some((true,true));
    }
    probe_abi(id,ab,fresh,armed).map(|x|(x,false))
}
pub(crate) fn paired_profile()->bool{pack().is_some_and(|p|p.paired)}
#[test]
fn scene_pair_requires_both_probes_and_matching_marker(){
    let [_,a,b]=PROBE_KEYS.map(|x|blake3::Hash::from_hex(x).unwrap());
    let x=blake3::hash(b"unknown");
    let root=blake3::Hash::from_hex(PAIR_MANIFEST).unwrap();
    let shader=blake3::Hash::from_hex(PAIR_EARLY).unwrap();
    assert_eq!(paired_manifest(root,shader,[a,b],PAIR_MARK,true,true),Some((true,true)));
    for mask in 0..64 {
        let r=paired_manifest(if mask&1==0{root}else{x},if mask&2==0{shader}else{x},
                             if mask&4==0{[a,b]}else{[b,a]},if mask&8==0{PAIR_MARK}else{PROBE_MARK},
                             mask&16==0,mask&32==0);
        assert_eq!(r.is_some(),mask==0);
    }
    let id=blake3::Hash::from_hex(PROBE_KEYS[0]).unwrap();
    assert_eq!(paired_manifest(id,x,[a,b],PROBE_MARK,true,false),Some((true,false)));
    assert_eq!(paired_manifest(x,x,[x,x],b"",false,false),Some((false,false)));
}

const PROBE_MARK:&[u8]=b"fresh-depth4-need-v1";
const PROBE_KEYS:[&str;3]=[
    "2d63b9c2c0ca4a360531a261092549857e9fa7c101eed7ae82d607c3c87f207f",
    "d0081a48cbc1e1b5f15c56b018e24d2353328bc066742af0800cdca751e43aa7",
    "3ac9c00fee9535b83104438fc8214caa64a832b53422607cbe8f850283ba994e",
];
fn probe_abi(id:blake3::Hash,g:[blake3::Hash;2],fresh:&[u8],armed:bool)->Option<bool>{
    let [Some(root),Some(a),Some(b)]=PROBE_KEYS.map(|s|blake3::Hash::from_hex(s).ok()) else{return None;};
    if armed && id==root && g==[a,b] && fresh==PROBE_MARK{return Some(true);}
    if armed || id==root || fresh==PROBE_MARK || g.contains(&a) || g.contains(&b) {return None;}
    Some(false)
}
fn verify_probe(p:&Pack,dir:&Path)->Option<(bool,bool)>{
    let cfg = crate::pt_config::get();
    let after=|id:&str| p.shaders.get(id).map(|s|s.after);
    let fresh=std::fs::read(dir.join("fresh-v1")).unwrap_or_default();
    let armed=cfg.diagnostics.rr_pass_audit.is_on();
    let requested=cfg.diagnostics.rr_pair_audit.is_on();
    let (ok,pair)=paired_manifest(p.retry_id?,after(TRACE)?,[after("2dc364df5d3278b8")?,after("940c2635dc1312f4")?],&fresh,armed,requested)?;
    if ok {
        let mq = &cfg.material_queue;
        let rr = &cfg.ray_reconstruction;
        let d = &cfg.diagnostics;
        if !(cfg.live_window.hidden.is_on() && mq.wide_queue.is_on() && mq.predict.is_on()
            && mq.fresh.is_on() && mq.replay.is_on() && mq.near.is_on()
            && cfg.core.sun.is_on() && cfg.core.local.is_on()
            && rr.camera.is_on() && rr.camera_sign.is_on() && rr.packet.is_on()
            && rr.lens.is_on() && rr.raster.is_on()
            && d.rr_early_audit.is_on() && d.rr_scene_audit.is_on()
            && d.rr_xy_audit.is_on() && d.rr_depth_audit.is_on())
            || rr.native_rays != larp_pt_contract::config::NativeRays::Xy
            || cfg.live_window.live_rays.is_some()
            || rr.viewport.is_on()
            || retry_requested() || dir.join("predict-v1").exists() {return None;}
        for s in p.shaders.values().filter(|s|matches!(s.role,Role::Gather|Role::Witness)) {
            if blake3::hash(&std::fs::read(&s.file).ok()?)!=s.after{return None;}
        }
    }
    Some((ok,pair))
}
pub(crate) fn probe_profile()->bool { pack().is_some_and(|p|p.probe) }

#[cfg(test)]
mod pass_abi_tests{
    use super::*;
    #[test]
    fn require_the_exact_hidden_shader_pair_when_collecting_depth(){
        let ids=PROBE_KEYS.map(|m|blake3::Hash::from_hex(m).unwrap());
        let [id,a,b]=ids;
        assert_eq!(probe_abi(id,[a,b],PROBE_MARK,true),Some(true));
        assert!(probe_abi(id,[a,b],PROBE_MARK,false).is_none());
        assert!(probe_abi(id,[a,b],b"fresh-need-p0-v1",false).is_none());
        assert!(probe_abi(id,[a,b],b"fresh-need-p0-v1",true).is_none());
        assert!(probe_abi(id,[b,a],PROBE_MARK,true).is_none());
        assert!(probe_abi(a,[a,b],PROBE_MARK,true).is_none());
        assert!(probe_abi(a,[a,b],b"",false).is_none());
        assert!(probe_abi(a,[a,a],b"",false).is_none());
        let old=blake3::hash(b"legacy");
        assert_eq!(probe_abi(old,[old,old],b"fresh-need-p0-v1",false),Some(false));
        assert!(probe_abi(old,[old,old],b"fresh-need-p0-v1",true).is_none());
    }
}

#[cfg(test)]
mod live_abi_tests {
    use super::*;
    fn key(x:&str)->blake3::Hash{blake3::Hash::from_hex(x).unwrap()}
    #[test]
    fn live_gathers_require_complete_manifest_marker_and_capture(){
        for (name,id,a,b) in LIVE_IDS {
            let ga=key(a);
            let gb=key(b);
            let valid=[ga,gb];
            let h=key(id);
            assert_eq!(live_abi(h,valid,LIVE_MARK,true),Some(Some(name)));
            for alt in [[gb,ga],[ga,ga],[gb,gb],[ga,blake3::hash(&[])]]{
                assert_eq!(live_abi(h,alt,LIVE_MARK,true),None);
            }
            assert_eq!(live_abi(h,valid,b"fresh-need-p0-v1",true),None);
            assert_eq!(live_abi(h,valid,LIVE_MARK,false),None);
            assert_eq!(live_abi(key(RETRY_Q),valid,LIVE_MARK,true),None);
            assert_eq!(live_abi(key(RETRY_Q),valid,b"fresh-need-p0-v1",true),None);
            assert_eq!(live_abi(key(RETRY_Q),[ga,h],b"",false),None);
        }
        let old=[blake3::hash(b"a"),blake3::hash(b"b")];
        assert_eq!(live_abi(key(RETRY_B),old,b"fresh-need-p0-v1",false),Some(None));
        assert_eq!(live_abi(key(RETRY_Q),old,LIVE_MARK,true),None);
        assert_eq!(live_abi(key(RETRY_Q),old,b"fresh-need-p0-v1",true),None);
    }
}

fn near_pack()->Option<&'static NearPack> {
    static N:OnceLock<Option<NearPack>>=OnceLock::new();
    N.get_or_init(|| {
        let cfg = crate::pt_config::get();
        if !witnessed() || !cfg.material_queue.near.is_on(){return None;}
        let dir=PathBuf::from(std::env::var_os("LARP_SHADER_REPLACE")?).join("pt-native");
        let wide=cfg.material_queue.wide_queue.is_on();
        let marker=std::fs::read(dir.join("near-v1")).ok()?;
        let fresh=if wide {std::fs::read(dir.join("fresh-v1")).ok()?} else {Vec::new()};
        let base=pack()?;
        if base.two_offer {
            if Some(fresh.as_slice())!=two_offer_mark(base) {return None;}
        } else if fresh==SPLIT_MARK || fresh==TWO_OFFER_MARK || fresh==TWO_QUIET_MARK || fresh==TRANSFER_MARK || fresh==TEMPORAL_OFFER_MARK || fresh==TEMPORAL_SHADE_MARK || fresh==STRATA_MARK || fresh==PUBLICATION_MARK || fresh==PUBLICATION_V2_MARK || fresh==PUBLICATION_V3_MARK {return None;}
        if (fresh==REUSE_MARK)!=pack()?.reuse {return None;}
        if (fresh==LIVE_MARK)!=pack()?.live.is_some() || (fresh==PROBE_MARK || fresh==PAIR_MARK)!=pack()?.probe || (fresh==PAIR_MARK)!=pack()?.paired {return None;}
        let dir=dir.join("near");
        let manifest=std::fs::read_to_string(dir.join("manifest.txt")).ok()?;
        let index=std::fs::read_to_string(dir.join("kernels.txt")).ok()?;
        if !layout_matches(wide,&marker,&fresh,blake3::hash(manifest.as_bytes()),blake3::hash(index.as_bytes())) {return None;}
        let shaders=near_entries(&dir,&manifest,pack()?)?;
        if wide && shaders.len()!=334{return None;}
        let shade=fresh==TEMPORAL_SHADE_MARK;
        let publication=fresh==PUBLICATION_MARK || fresh==PUBLICATION_V2_MARK || fresh==PUBLICATION_V3_MARK;
        let temporal=fresh==TEMPORAL_OFFER_MARK || shade || publication;
        let mut kernels=HashMap::new();
        for line in index.lines(){
            let mut fields=line.split_ascii_whitespace();
            let key=fields.next()?;
            let hash=blake3::Hash::from_hex(fields.next()?).ok()?;
            if fields.next().is_some() || !temporal_offer_kernel(key,temporal){return None;}
            let bytes=std::fs::read(dir.join(format!("{key}.dxil"))).ok()?;
            if !bytes.starts_with(b"DXBC") || !(32..=65536).contains(&bytes.len()) ||
               blake3::hash(&bytes)!=hash || kernels.insert(key.to_owned(),bytes).is_some() {
                return None;
            }
        }
        if kernels.len()!=NEAR_KERNELS.len()+usize::from(temporal){return None;}
        if fresh==STRATA_MARK {tracing::info!("PT_STRATA verified directional sampling pen-8rw");}
        if fresh==PUBLICATION_V3_MARK {tracing::info!("PT_PUBLICATION verified census pen-8rx3");}
        else if fresh==PUBLICATION_V2_MARK {tracing::info!("PT_PUBLICATION verified census pen-8rx2");}
        else if publication {tracing::info!("PT_PUBLICATION verified census pen-8rx");}
        else if shade {tracing::info!("PT_TEMPORAL_SHADE verified shading pen-8rv");}
        else if temporal {tracing::info!("PT_TEMPORAL_OFFER verified meter pen-8ru");}
        tracing::info!(count=shaders.len(), wide,"PT_NEAR verified secondary programs");
        Some(NearPack{kernels,shaders,wide})
    }).as_ref()
}
pub(crate) fn near()->bool { near_pack().is_some() }
// Capture only. Keep the original Need mode and its queue ABI.
pub(crate) fn retry_requested() -> bool {
    crate::pt_config::get().material_queue.retry.is_on()
}
const RETRY_B: &str = "a78085295763123c5adc8bff9a00ff96a98c8832c756f7164816f2af5df716be";
const RETRY_Q: &str = "e3523f2990d068c16d2fe58d2edab3c01e4dd5d09d3515d424f113b253a4906f";
fn retry_match(wide: bool, id: blake3::Hash) -> Option<&'static str> {
    if !wide {
        return None;
    }
    if matches!(second_identity(id),Some((_,false))) {return Some("pen-8q-second");}
    if id == blake3::Hash::from_hex(RETRY_B).ok()? {
        Some("pen-8b")
    } else if id == blake3::Hash::from_hex(RETRY_Q).ok()? {
        Some("pen-8q")
    } else {
        None
    }
}
pub(crate) fn retry_profile() -> Option<&'static str> {
    if near_pack()?.wide && let Some(name) = live_profile(){return Some(name);}
    retry_match(near_pack()?.wide, pack()?.retry_id?)
}
#[cfg(test)]
#[test]
fn retry_only_for_two_complete_wide_manifests() {
    for (id, name) in [(RETRY_B, "pen-8b"), (RETRY_Q, "pen-8q")] {
        let key = blake3::Hash::from_hex(id).unwrap();
        assert_eq!(retry_match(true, key), Some(name));
        assert_eq!(retry_match(false, key), None);
    }
    assert_eq!(retry_match(true, blake3::hash(b"mixed")), None);
}

pub(crate) fn near_kernel(key:&str)->Option<&'static [u8]> {
    Some(near_pack()?.kernels.get(key)?.as_slice())
}
// Called only for a positively matched original plus overlay. The host digest
// and data layout are checked again by near_entries when the index is read.
pub(crate) fn near_shader(id:&str)->Option<Vec<u8>> {
    let item=near_pack()?.shaders.get(id)?;
    let bytes=std::fs::read(&item.file).ok()?;
    if bytes.len()<32 || !bytes.starts_with(b"DXBC") || blake3::hash(&bytes)!=item.after {
        tracing::warn!(id,"PT_NEAR rejected mismatched replay code");
        return None;
    }
    Some(bytes)
}
#[cfg(test)]
#[test]
fn pt_near_rejects_changed_or_ambiguous_material_layouts() {
    let dir=Path::new("local");
    let a=blake3::hash(b"a");let b=blake3::hash(b"b");let c=blake3::hash(b"c");
    let id="0123456789abcdef";
    let role=Role::Producer{camera:9,visibility:5};
    let base=Pack{two_offer:false,reuse:false,probe:false,paired:false,live:None,retry_id:None,plan:None,shaders:HashMap::from([(id.into(),Entry{role,before:a,after:b,file:dir.join("1")})])};
    let row=format!("{id} P 9 5 {a} {c}");
    assert!(near_entries(dir,&row,&base).is_some());
    for bad in [String::new(),format!("{row}\n{row}"),format!("{row} x"),row.replace("9 5","8 5"),
              row.replace("9 5","9 4"),row.replace(" P "," W "),row.replace(id,"../other"),
              format!("{id} P 9 5 {b} {c}"),format!("{id} P 9 5 {a} {b}")] {
        assert!(near_entries(dir,&bad,&base).is_none());
    }
}

// CPU authorization narrows the set of bins. The GPU independently requires
// the current witness, epoch and classifier before its first descriptor load.
#[derive(Default)]
struct NearBatch {
    epoch:u32,
    table:Range,
    bins:[u64;16],
}
impl NearBatch {
    fn claim(&mut self, epoch:u32,table:Range,bin:u32)->bool {
        if epoch==0 || self.epoch!=epoch || self.table!=table || bin>=1023{return false;}
        let seen=&mut self.bins[(bin/64) as usize];
        let bit=1u64<<(bin%64);
        if *seen & bit != 0{return false;}
        *seen|=bit;
        true
    }
}
fn near_batches()->std::sync::MutexGuard<'static,[NearBatch;4]>{
    static B:OnceLock<Mutex<[NearBatch;4]>>=OnceLock::new();
    B.get_or_init(||Mutex::new(Default::default())).lock().unwrap_or_else(|e|e.into_inner())
}
pub(crate) fn near_ready(epoch:u32,table:Range) {
    let mut all=near_batches();
    let b=&mut all[(epoch & 3) as usize];
    if epoch>b.epoch && table.0!=0 && table.1>=116 {
        *b=NearBatch{epoch,table,..Default::default()};
    }
}
pub(crate) fn near_claim(epoch:u32,table:Range,bin:u32)->bool {
    let mut all=near_batches();
    let b=&mut all[(epoch&3) as usize];
    let ok=b.claim(epoch,table,bin);
    if !ok && publication::enabled() {
        use publication::Event;
        let reason=if epoch==0 || epoch!=b.epoch {Event::ClaimEpoch}
            else if table!=b.table {Event::ClaimTable}
            else if bin>=1023 {Event::ClaimOther}
            else {Event::ClaimRepeat};
        drop(all);
        publication::note(epoch,reason,Some(bin));
    }
    ok
}
#[cfg(test)]
#[test]
fn pt_near_batch_keeps_exact_tables_once_per_bin() {
    let view=(0x2000,116*20);
    let mut b=NearBatch{epoch:6,table:view,..Default::default()};
    assert!(!b.claim(0,view,7));
    assert!(!b.claim(2,view,7));
    assert!(!b.claim(6,(view.0+16,view.1),7));
    assert!(!b.claim(6,(view.0,view.1-4),7));
    for i in 0..1023 {
        assert!(b.claim(6,view,i));
        assert!(!b.claim(6,view,i));
    }
    assert!(!b.claim(6,view,1023));
    assert!(!b.claim(6,view,u32::MAX));
}

pub(crate) fn region()->bool {
    static ENABLED:OnceLock<bool>=OnceLock::new();
    *ENABLED.get_or_init(|| {
        if !witnessed(){return false;}
        let Some(dir)=std::env::var_os("LARP_SHADER_REPLACE") else{return false;};
        std::fs::read(PathBuf::from(dir).join("pt-native/regions-v1"))
            .is_ok_and(|v|v==b"local-region-68-v1")
    })
}

// A predicted near-scene match is useful to the stock replay path but it
// does not prove the exact current witness for projection diagnostics.
pub(crate) fn pt_projection_witness(epoch: u32, tag: u32, near: Option<(u64, u64)>) -> bool {
    let Some(near) = near else { return false; };
    epoch != 0 && tag != 0 && near.0 != 0 && near.1 != 0 &&
        ESCAPES.lock().ok().and_then(|m| m.for_receiver(epoch, near, false))
            .is_some_and(|(_, current)| current == tag)
}

pub(crate) mod projection;

// Passive solar v1. Authenticate the entire parsed 8rq manifest, including
// the exact W, G/G and producer identities. No profile is substituted.
pub(crate) fn solar_current_pack()->bool {
    static OK:OnceLock<bool>=OnceLock::new();
    *OK.get_or_init(||witnessed() && near() && pack().is_some_and(|p|
        p.two_offer && p.retry_id.is_some_and(|id|
            blake3::Hash::from_hex("a8bdf2840a7830826377dc548983345b7fb10b9a3d399ad763e07a092f373571").ok()==Some(id))
        && p.shaders.get(TRACE).is_some_and(|w|w.role==Role::Witness &&
            blake3::Hash::from_hex("a1dcdd63a421638ebd478630ddffb4668c6824631fa8d6c9fa53fd02810b5e0f").ok()==Some(w.after))))
}
pub(crate) fn solar_exact(epoch:u32,tag:u32,set:EscapeSet)->bool {
    epoch!=0 && tag!=0 && ESCAPES.try_lock().ok()
        .and_then(|s|s.for_receiver(epoch,set.near,false))==Some((set,tag))
}
