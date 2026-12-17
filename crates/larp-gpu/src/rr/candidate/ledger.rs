//! A consumed snapshot contains only one RR attempt's recording evidence.
//! No CPU clock conversion, generated frame ID, or nearest-camera selection.
pub(crate) mod bootstrap;
pub(crate) mod prefix;
pub(super) const LIMIT: usize = 4;
pub(super) type Words = [u32; 51];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Scene {
    pub token: u32,
    pub title: u64,
    pub key: (u64, u64),
}
impl Scene {
    pub fn valid(self) -> bool {
        self.token != 0 && self.token < 0x8000_0000 && self.title != 0 &&
            self.key.0 != 0 && self.key.1 != 0 && self.key.1.is_multiple_of(256)
    }
}

#[derive(Clone, PartialEq)]
pub(super) struct Material<I> {
    pub frame: u64,
    pub pair: [I; 2],
    pub slots: [I; 3],
}
#[derive(Clone, PartialEq)]
pub(super) struct Primary<I, B> {
    pub frame: u64,
    pub scene: Scene,
    pub pair: [I; 2],
    pub words: Words,
    pub basis: B,
    // Primary A has no material pair. B has the base and specular albedo.
    pub albedo: Option<[I; 2]>,
}
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Witness {
    pub frame: u64,
    pub scene: Scene,
    pub tag: u32,
}
#[derive(Clone)]
pub(super) struct Temporal<I> {
    pub serial: u64,
    pub frame: u64,
    pub pair: [I; 2],
    pub words: Words,
}
#[derive(Clone, Debug)]
pub(super) struct Target<I> {
    pub frame: u64,
    pub size: [u32; 2],
    pub depth: I,
    pub slots: [I; 3],
}
// Published only by a completed guarded RR evaluation. This is evidence of
// dispatch order, never a cached camera, depth or reflection.
#[derive(Debug,Clone,Copy)]
pub(crate) struct Receipt {
    pub serial:u64, pub dispatch:u64, pub issue:u64, pub token:u32, pub render:[u32;2],
}
impl Receipt {
    fn adjacent(self, now:u64, render:[u32;2], serial:u64, dispatch:u64, token:u32)->bool{
        self.serial!=0 && self.dispatch!=0 && self.issue!=0 && self.token!=0 &&
            self.serial.checked_add(1)==Some(serial) &&
            self.dispatch.checked_add(1)==Some(dispatch) &&
            self.token.checked_add(1)==Some(token) &&
            self.issue.checked_add(2)==Some(now) && self.render==render
    }
}
pub(super) struct Chosen<I,B> {
    pub spanned: bool,
    pub serial: u64,
    pub pair: [I; 2],
    pub slots: [I; 3],
    pub basis: B,
    pub frames: [u64; 2],
    pub material: u64,
    pub witness: Witness,
}
impl<I,B> Chosen<I,B> {
    pub fn joint_age_stamp(&self) -> u64 {
        self.frames[0].min(self.frames[1]).min(self.material).min(self.witness.frame)
    }
}

pub(super) struct Snapshot<I,B> {
    pub serial: u64,
    invalid: bool,
    order:u32,
    tail:Option<Box<Tail<I>>>,
    material_tail:Option<Box<MaterialTail<I>>>,
    prefix_mark:Option<Box<prefix::Mark>>,
    materials: Vec<Material<I>>,
    primaries: Vec<Primary<I,B>>,
    witnesses: Vec<Witness>,
}
fn within(now:u64, t:u64, n:u64) -> bool {
    t != 0 && now.checked_sub(t).is_some_and(|d|d<=n)
}
fn unique<T>(mut src:impl Iterator<Item=T>) -> Option<T> {
    let x=src.next()?;
    src.next().is_none().then_some(x)
}
fn add<T:PartialEq>(a:&mut Vec<T>, x:T, n:usize) -> bool {
    if a.contains(&x) {return true;}
    if a.len()>=n {return false;}
    a.push(x);
    true
}
impl<I:PartialEq+Clone,B:Copy+PartialEq> Snapshot<I,B> {
    pub const fn new(serial:u64) -> Self {
        Self {serial,invalid:false,order:0,tail:None,material_tail:None,prefix_mark:None,materials:Vec::new(),primaries:Vec::new(),witnesses:Vec::new()}
    }
    pub fn summary(&self, now:u64, t:Option<&Temporal<I>>, om:Option<&Target<I>>)->[bool;15] {
        let mut q=[false;15];
        q[0]=true;q[1]=t.is_some();q[2]=om.is_some();q[3]=!self.invalid;
        q[4]=!self.materials.is_empty();q[5]=self.primaries.len()>=2;q[6]=!self.witnesses.is_empty();
        if let (Some(t),Some(om))=(t,om) {
            q[7]=t.serial==self.serial && t.pair[0]==om.depth;
            q[8]=self.materials.iter().any(|m|m.pair==t.pair);
            q[9]=self.materials.iter().any(|m|m.pair==t.pair && m.slots==om.slots);
            q[10]=self.primaries.iter().filter(|p|p.pair==t.pair).count()==2;
            q[11]=self.primaries.iter().filter(|p|p.pair==t.pair && p.words==t.words).count()==2;
            q[12]=self.primaries.iter().any(|p|p.albedo.as_ref().is_some_and(|b|b[0]==om.slots[0] && b[1]==om.slots[2]));
            q[13]=self.primaries.iter().any(|p|self.witnesses.iter().any(|w|w.scene==p.scene));
            q[14]=self.primaries.iter().filter(|p|p.pair==t.pair && within(now,p.frame,1)).count()==2;
        }
        q
    }
    pub fn valid_after(&self, serial:u64) -> bool {
        serial!=0 && serial.checked_add(1)==Some(self.serial)
    }
    // Advance on every attempted RR dispatch, including failed inputs, cuts and release.
    pub fn drain(&mut self) -> Self {
        let next=self.serial.checked_add(1).unwrap_or(0);
        std::mem::replace(self,Self::new(if self.serial==0 {0}else{next}))
    }
    pub fn veto(&mut self, serial:u64) {
        if self.serial==serial { self.invalid=true; }
    }
    pub fn material(&mut self, serial:u64, x:Material<I>) {
        if serial==self.serial { self.observe_order(1); self.invalid |= !add(&mut self.materials,x,LIMIT); }
    }
    pub fn primary(&mut self, serial:u64, x:Primary<I,B>) {
        if serial==self.serial { self.observe_order(if x.albedo.is_none(){3}else{4}); self.invalid |= !add(&mut self.primaries,x,2*LIMIT); }
    }
    pub fn witness(&mut self, serial:u64, x:Witness) {
        if serial==self.serial { self.observe_order(2); self.invalid |= !add(&mut self.witnesses,x,LIMIT); }
    }
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn choose(self, now:u64, render:[u32;2], t:&Temporal<I>, om:&Target<I>, max_age:u64) -> Option<Chosen<I,B>> {
        self.select(now,render,t,om,max_age,None)
    }
    pub fn select(self, now:u64, render:[u32;2], t:&Temporal<I>, om:&Target<I>, max_age:u64,
                  delivery:Option<(Receipt,u64)>) -> Option<Chosen<I,B>> {
        // A slightly older stock stamp is an identity constraint ONLY. The
        // primary and material *observations* must themselves still be fresh.
        let bound_age=max_age.min(2);
        if self.serial==0 || self.invalid || t.serial!=self.serial || render.contains(&0) ||
            render!=om.size || !within(now,t.frame,bound_age) || !within(now,om.frame,bound_age) ||
            t.pair[0]!=om.depth || t.pair[0]==t.pair[1] {return None;}
        let [base,normal,spec]=&om.slots;
        if base==normal || base==spec || normal==spec ||
            om.slots.iter().any(|v|t.pair.contains(v)) {return None;}
        let m=unique(self.materials.iter().filter(|m|m.pair==t.pair))?;
        if m.slots!=om.slots {return None;}
        let candidates=||self.primaries.iter().filter(|p|p.pair==t.pair && p.words==t.words);
        let a=unique(candidates().filter(|p|p.albedo.is_none()))?;
        let b=unique(candidates().filter(|p|p.albedo.is_some()))?;
        let scene=a.scene;
        // Neither a second use of the token in a different view nor a duplicate
        // observation with changed payload may be hidden by lookup order.
        if !scene.valid() || scene!=b.scene || a.basis!=b.basis ||
            self.primaries.iter().filter(|p|p.scene.token==scene.token).count()!=2 ||
            b.albedo.as_ref().is_none_or(|v| v[0]!=*base || v[1]!=*spec) {return None;}
        let w=unique(self.witnesses.iter().filter(|w|w.scene.token==scene.token))?;
        if w.scene!=scene || w.tag==0 {return None;}
        let spanned=![a.frame,b.frame,w.frame,m.frame].iter().all(|&f|within(now,f,1));
        if spanned {
            // No old camera is authorized here. The packet serves solely as
            // corroboration for a new FFX camera and a new mirror dispatch.
            // Insist on one unambiguous recording between consecutive calls,
            // a new material epoch and proof that two presents were issued.
            let (prev,dispatch)=delivery?;
            if bound_age!=2 || self.primaries.len()!=2 || self.materials.len()!=1 ||
                self.witnesses.len()!=1 || !prev.adjacent(now,render,self.serial,dispatch,scene.token) ||
                ![t.frame,m.frame,w.frame,a.frame,b.frame].iter().all(|&f|
                    f>=prev.issue && f<now) { return None; }
        }
        Some(Chosen {spanned,serial:self.serial,pair:t.pair.clone(),slots:m.slots.clone(),basis:a.basis,
                     frames:[a.frame,b.frame],material:m.frame,witness:*w})
    }
}

// Quarantined until the immediate successor sees the actual successful
// guarded receipt. No image, basis, primary or temporal frame is restamped.
// Image holds weak generations. This is metadata only and cannot prolong GPU life.
pub(super) struct Tail<I> {
    pub same_issue:bool,
    owner:u64,
    prefix:Receipt,
    om:Target<I>,
    material:Material<I>,
    witness:Witness,
}
impl<I:PartialEq+Clone,B:Copy+PartialEq> Snapshot<I,B> {
    // Exact order of all observations, including duplicate callbacks.
    // 1=M, 2=W, 3=A, 4=B. The saturated state cannot impersonate a short prefix.
    fn observe_order(&mut self, code:u32) {
        self.order=self.order.saturating_mul(8).saturating_add(code);
    }

    // Both RR attempts issue on tick N. An ordinary, already self-sufficient
    // prefix ends on N-1, followed by exactly one incoming M/W at N.
    // Keep the original complete snapshot intact for ordinary select().
    fn same_issue_tail(&self, owner:u64, now:u64, t:&Temporal<I>, om:&Target<I>,
                       prev:Receipt, dispatch:u64)->Option<Box<Tail<I>>> {
        let [a,b]=self.primaries.as_slice() else{return None;};
        let [m,future]=self.materials.as_slice() else{return None;};
        let [w,next]=self.witnesses.as_slice() else{return None;};
        if now==0 || prev.issue==0 || prev.issue.checked_add(1)!=Some(now) ||
            prev.serial==0 || prev.serial.checked_add(1)!=Some(self.serial) ||
            prev.dispatch==0 || prev.dispatch.checked_add(1)!=Some(dispatch) ||
            prev.token==0 || prev.token.checked_add(1)!=Some(w.scene.token) ||
            prev.render!=om.size || t.frame!=prev.issue || om.frame!=now ||
            m.frame!=t.frame || w.frame!=t.frame || a.frame!=t.frame || b.frame!=t.frame ||
            a.scene!=w.scene || b.scene!=w.scene || a.pair!=t.pair || b.pair!=t.pair ||
            a.words!=t.words || b.words!=t.words || m.pair!=t.pair || m.slots!=om.slots ||
            future.frame!=now || next.frame!=now || !next.scene.valid() || next.tag==0 ||
            w.scene.token.checked_add(1)!=Some(next.scene.token) ||
            future.pair[0]!=om.depth || future.pair[1]==om.depth || future.pair==m.pair ||
            future.slots!=om.slots || om.slots.contains(&future.pair[1]) {return None;}
        let prefix=Receipt{serial:self.serial,dispatch,issue:now,token:w.scene.token,render:om.size};
        Some(Box::new(Tail{owner,prefix,om:om.clone(),material:future.clone(),witness:*next,same_issue:true}))
    }

    pub fn split_tail(&mut self, owner:u64, now:u64, t:&Temporal<I>, om:&Target<I>,
                      prior:Option<(Receipt,u64)>)->Option<Box<Tail<I>>> {
        if owner==0 || self.order!=0o123412 || self.invalid || self.tail.is_some() ||
           self.serial==u64::MAX || self.serial!=t.serial || self.materials.len()!=2 ||
           self.witnesses.len()!=2 || self.primaries.len()!=2 {return None;}
        let (prev,dispatch)=prior?;
        if prev.issue.checked_add(1)==Some(now) {
            return self.same_issue_tail(owner,now,t,om,prev,dispatch);
        }
        let [a,b]=self.primaries.as_slice() else{return None;};
        let [m,future]=self.materials.as_slice() else{return None;};
        let [w,next]=self.witnesses.as_slice() else{return None;};
        // Prefix M/W at the previous issue. Both primary observations, the
        // independent temporal View and OM end at precisely now - 1.
        if !prev.adjacent(now,om.size,self.serial,dispatch,w.scene.token) ||
            m.frame!=prev.issue || w.frame!=prev.issue || a.scene!=w.scene || b.scene!=w.scene ||
            t.frame.checked_add(1)!=Some(now) || om.frame!=t.frame ||
            a.frame!=t.frame || b.frame!=t.frame || m.pair!=t.pair || m.slots!=om.slots ||
            a.pair!=t.pair || b.pair!=t.pair || a.words!=t.words || b.words!=t.words ||
            future.frame!=now || next.frame!=now || !next.scene.valid() || next.tag==0 ||
            w.scene.token.checked_add(1)!=Some(next.scene.token) ||
            (future.pair==m.pair && future.slots!=m.slots) {return None;}
        let prefix=Receipt{serial:self.serial,dispatch,issue:now,token:w.scene.token,render:om.size};
        // Only remove the proved next-token entries. The remaining prefix
        // must pass the existing complete select(), Proof::check and delivery.
        let material=self.materials.pop()?;
        let witness=self.witnesses.pop()?;
        Some(Box::new(Tail{owner,prefix,om:om.clone(),material,witness,same_issue:false}))
    }

    pub fn park_tail(&mut self, tail:Box<Tail<I>>)->bool {
        if self.invalid || self.tail.is_some() || !self.valid_after(tail.prefix.serial) ||
            !matches!(self.order,0 | 0o3 | 0o34) {return false;}
        self.tail=Some(tail);
        true
    }

    #[cfg(test)]
    pub fn accept_tail(&mut self, owner:u64, now:u64, t:&Temporal<I>, om:&Target<I>,
                       prior:Option<(Receipt,u64)>)->bool {
        self.accept_pair(owner,now,t,om,prior,false).is_ok()
    }

    pub fn pair_pending(&self)->bool { self.tail.is_some() }

    // Indexes are previous issue, M W A B C OM, future M W, parked issue M W OM.
    // Times only, with zero denoting absence. Never copy pointers or texture data.
    pub fn tick_report(&self, prior:Option<(Receipt,u64)>, t:Option<&Temporal<I>>, om:Option<&Target<I>>)->[u64;13] {
        let mut report=[0;13];
        report[0]=prior.map_or(0,|p|p.0.issue);
        report[1]=self.materials.first().map_or(0,|m|m.frame);
        report[2]=self.witnesses.first().map_or(0,|w|w.frame);
        report[3]=self.primaries.iter().find(|a|a.albedo.is_none()).map_or(0,|a|a.frame);
        report[4]=self.primaries.iter().find(|b|b.albedo.is_some()).map_or(0,|b|b.frame);
        report[5]=t.map_or(0,|t|t.frame);
        report[6]=om.map_or(0,|o|o.frame);
        report[7]=self.materials.get(1).map_or(0,|m|m.frame);
        report[8]=self.witnesses.get(1).map_or(0,|w|w.frame);
        if let Some(tail)=self.tail.as_ref() {
            report[9..].copy_from_slice(&[tail.prefix.issue,tail.material.frame,tail.witness.frame,tail.om.frame]);
        } else if let Some(tail)=self.material_tail.as_ref() {
            report[9]=tail.prefix.issue;
            report[10]=tail.material.frame;
        }
        report
    }

    pub fn accept_pair(&mut self, owner:u64, now:u64, t:&Temporal<I>, om:&Target<I>,
                       prior:Option<(Receipt,u64)>, next:bool)->Result<&'static str,&'static str> {
        // Always consume on first attempt. A reset or missing gather expires the offer.
        let tail=self.tail.take().ok_or("empty")?;
        let (prev,dispatch)=prior.ok_or("prior")?;
        if owner==0 || owner!=tail.owner {return Err("owner");}
        if self.order!=0o34 || self.invalid || !self.materials.is_empty() || !self.witnesses.is_empty() {
            return Err("order");
        }
        let [a,b]=self.primaries.as_slice() else{return Err("count");};
        let p=tail.prefix;
        if !self.valid_after(p.serial) || self.serial!=t.serial {return Err("serial");}
        if prev.serial!=p.serial || prev.dispatch!=p.dispatch || prev.token!=p.token ||
            prev.issue!=p.issue || prev.render!=p.render || p.dispatch.checked_add(1)!=Some(dispatch) {
            return Err("receipt");
        }
        if p.token.checked_add(1)!=Some(tail.witness.scene.token) {return Err("token");}
        // The original span and same-issue cases keep their exact conditions.
        // Only the receiving issue may advance by one in the new path.
        // All observations including both copies of OM must remain at N.
        let route=if tail.same_issue {
            if om.frame!=p.issue || tail.om.frame!=p.issue {return Err("om_tick");}
            if now==p.issue {"same"}
            else if p.issue.checked_add(1)==Some(now) {"next"}
            else {return Err("issue");}
        } else {
            if p.issue.checked_add(1)!=Some(now) {return Err("issue");}
            if om.frame.checked_add(1)!=Some(p.issue) || tail.om.frame!=om.frame {return Err("om_tick");}
            "span"
        };
        if t.frame!=p.issue {return Err("c_tick");}
        if a.frame!=p.issue || b.frame!=p.issue {return Err("ab_tick");}
        if tail.material.frame!=p.issue || tail.witness.frame!=p.issue {return Err("mw_tick");}
        if p.render!=om.size || tail.om.depth!=om.depth || tail.om.slots!=om.slots {return Err("om_identity");}
        if a.scene!=tail.witness.scene || b.scene!=a.scene {return Err("scene");}
        if a.basis!=b.basis || a.words!=t.words || b.words!=t.words {return Err("view");}
        if a.pair!=t.pair || b.pair!=t.pair || tail.material.pair!=t.pair || tail.material.slots!=om.slots {
            return Err("identity");
        }
        if route=="next" && !next {return Err("next_disabled");}
        self.materials.push(tail.material);
        self.witnesses.push(tail.witness);
        Ok(route)
    }
}

// One material callback crossed the dispatch boundary, but W did not.
// Keep only its weak identities and the exact receipt we must see later.
pub(super) struct MaterialTail<I> {
    owner:u64,
    prefix:Receipt,
    material:Material<I>,
}
impl<I:PartialEq+Clone,B:Copy+PartialEq> Snapshot<I,B> {
    pub fn material_pending(&self)->bool { self.material_tail.is_some() }
    pub fn material_shape(&self)->Option<&'static str> {
        match self.order {
            0o12341=>Some("material_offer"), 0o234=>Some("material_receiver"),
            0o123412=>Some("pair_offer"), 0o34=>Some("pair_receiver"),
            0o12341234=>Some("double_group"), 0=>Some("empty"),
            _ if self.material_pending() || self.pair_pending()=>Some("other_receiver"),
            _=>None,
        }
    }

    // This is a read-only inspection. The original prefix must still pass
    // select() on the entire unmodified snapshot, then actually be delivered.
    pub fn offer_material(&self, owner:u64, now:u64, t:&Temporal<I>, om:&Target<I>,
                          prior:Option<(Receipt,u64)>)->Result<Box<MaterialTail<I>>,&'static str> {
        if owner==0 {return Err("owner");}
        if self.order!=0o12341 || self.invalid || self.tail.is_some() || self.material_pending() {
            return Err("order");
        }
        let ([m,future],[w],[a,b])=(self.materials.as_slice(),self.witnesses.as_slice(),self.primaries.as_slice())
            else{return Err("count");};
        let (prev,dispatch)=prior.ok_or("prior")?;
        if !self.valid_after(prev.serial) || self.serial==u64::MAX || t.serial!=self.serial ||
            prev.dispatch==0 || prev.dispatch.checked_add(1)!=Some(dispatch) || dispatch==u64::MAX ||
            prev.render!=om.size || om.size.contains(&0) {return Err("receipt");}
        if now==0 || now==u64::MAX || [prev.issue,m.frame,w.frame,a.frame,b.frame,t.frame,
            om.frame,future.frame].iter().any(|&f|f!=now) {return Err("tick");}
        if prev.token==0 || prev.token.checked_add(1)!=Some(w.scene.token) || !w.scene.valid() ||
            w.tag==0 || a.scene!=w.scene || b.scene!=w.scene {return Err("scene");}
        if m.pair!=t.pair || m.slots!=om.slots || a.pair!=t.pair || b.pair!=t.pair ||
            a.words!=t.words || b.words!=t.words || om.depth!=t.pair[0] {return Err("prefix");}
        // A different temporal normal, identical depth and all three OM copies.
        // A repeated M cannot serve both attempts even if its image is unchanged.
        if future.pair==m.pair || future.pair[0]!=om.depth || future.slots!=om.slots ||
            future.pair[1]==om.depth || om.slots.contains(&future.pair[1]) {return Err("identity");}
        let prefix=Receipt{serial:self.serial,dispatch,issue:now,token:w.scene.token,render:om.size};
        Ok(Box::new(MaterialTail{owner,prefix,material:future.clone()}))
    }

    pub fn park_material(&mut self, tail:Box<MaterialTail<I>>, first:&Chosen<I,B>)->bool {
        if first.spanned || first.serial!=tail.prefix.serial || first.witness.scene.token!=tail.prefix.token ||
            self.invalid || self.tail.is_some() || self.material_pending() || !self.valid_after(tail.prefix.serial) ||
            !matches!(self.order,0 | 0o2 | 0o23 | 0o234) {return false;}
        self.material_tail=Some(tail);
        true
    }

    pub fn accept_material(&mut self, owner:u64, now:u64, t:&Temporal<I>, om:&Target<I>,
                           prior:Option<(Receipt,u64)>)->Result<(),&'static str> {
        // Always consume, even when delivery failed or a cut cleared the receipt.
        let tail=self.material_tail.take().ok_or("empty")?;
        if owner==0 || owner!=tail.owner {return Err("owner");}
        let (prev,dispatch)=prior.ok_or("prior")?;
        let p=tail.prefix;
        if !self.valid_after(p.serial) || self.serial!=t.serial || prev.serial!=p.serial ||
            prev.dispatch!=p.dispatch || prev.token!=p.token || prev.issue!=p.issue ||
            prev.render!=p.render || om.size!=p.render || p.dispatch.checked_add(1)!=Some(dispatch) {
            return Err("receipt");
        }
        if self.order!=0o234 || self.invalid || self.tail.is_some() || !self.materials.is_empty() {
            return Err("order");
        }
        let ([w],[a,b])=(self.witnesses.as_slice(),self.primaries.as_slice()) else{return Err("count");};
        if p.issue.checked_add(1)!=Some(now) || tail.material.frame!=p.issue || w.frame!=p.issue ||
            a.frame!=now || b.frame!=now || t.frame!=now || om.frame!=now {return Err("tick");}
        if p.token.checked_add(1)!=Some(w.scene.token) || w.tag==0 || !w.scene.valid() ||
            a.scene!=w.scene || b.scene!=w.scene {return Err("scene");}
        if a.words!=t.words || b.words!=t.words || a.basis!=b.basis ||
            a.pair!=t.pair || b.pair!=t.pair || tail.material.pair!=t.pair ||
            om.depth!=t.pair[0] || tail.material.slots!=om.slots {return Err("identity");}
        // No borrowed W, pose or age. Normal selection, live resource and
        // witness checks remain mandatory before publishing another receipt.
        self.materials.push(tail.material);
        Ok(())
    }
}
