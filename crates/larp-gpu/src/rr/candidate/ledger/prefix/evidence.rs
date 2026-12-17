// Pure, bounded host-order evidence. No resource ownership or policy output.
use std::collections::VecDeque;
const KEEP:usize=4096;
const EVENTS:usize=128;
pub(crate) const M:u8=1;
pub(crate) const W:u8=2;
pub(crate) const A:u8=3;
pub(crate) const B:u8=4;
pub(crate) const DIRECT:u8=1;
pub(crate) const INDIRECT:u8=2;
const INPUTS:u8=0b111011; // Depth, old spec, base, normals, F0. Bit 2 is the new spec.
type Keys=[[usize;2];6];

// Any matching allocation or native resource is a possible write. Collisions
// only add vetoes. Never print these hashes or either underlying address.
#[derive(Clone,Copy,Default)]
pub(crate) struct Writes([u64;32]);
impl Writes {
    fn bits(p:usize)->[usize;2] {
        let x=(p as u64).wrapping_mul(0x9e3779b97f4a7c15);
        [(x>>53) as usize,((x>>25)&2047) as usize]
    }
    pub(crate) fn insert(&mut self,p:usize){
        for k in Self::bits(p){ self.0[k/64]|=1u64<<(k%64); }
    }
    fn mask(&self,keys:&Keys)->u8{
        let mut m=0;
        for (i,key) in keys.iter().enumerate(){
            if key.iter().any(|&p| Self::bits(p).into_iter().all(|k|self.0[k/64]&(1u64<<(k%64))!=0)){
                m|=1u8<<i;
            }
        }
        m
    }
}
#[derive(Clone,Copy,Default)]
pub(crate) struct Issue {
    pub id:u64,pub queue:usize,pub batch:u64,pub index:usize,pub fence:u64,
    pub close:u64,pub begin:u64,pub sent:u64,pub active:bool,pub repeated:bool,
    pub accel:bool,pub writes:Option<Writes>
}
#[derive(Clone,Copy,Default)]
pub(crate) struct Stamp {
    pub serial:u64,pub frame:u64,pub role:u8,pub id:u64,pub call:u64,pub post:u64,pub kind:u8,
}
#[derive(Clone,Copy,Default)]
struct Probe {
    serial:u64,stream:u64,dispatch:u64,list:u64,check:u64,sr:u64,
    prior:u64,now:u64,suffix_w:bool,shape:bool,keys:Option<Keys>,meta:bool,
}
#[derive(Default)]
struct Book{
    cmds:VecDeque<Stamp>, sent:VecDeque<Issue>, pending:Option<Probe>, dropped_cmd:u64,dropped_send:u64,
}
#[derive(Default,Debug)]
struct Report {
    status:&'static str, phase:&'static str, order:&'static str, masks:[u8;4],
    // Possible writes for first fence, middle, last fence and outside that interval.
    interval:[u8;4],
    // Per M W A B M [W] F. Host list generation, queue, submission, list index, fence, dispatch kind.
    receipts:[[u64;6];7], accel:u8, indirect:u8, uncertain:u8,
}
impl Book {
    fn record(&mut self,s:Stamp){
        if self.cmds.len()==EVENTS {self.dropped_cmd=self.dropped_cmd.max(self.cmds.pop_front().unwrap().serial);}
        self.cmds.push_back(s);
    }
    fn issue(&mut self,i:Issue){
        if self.sent.len()==KEEP {self.dropped_send=self.dropped_send.max(self.sent.pop_front().unwrap().sent);}
        self.sent.push_back(i);
    }
    fn report(&self,p:Probe,lost:u64)->Report {
        let mut r=Report{order:"unknown",phase:"unknown",..Default::default()};
        r.status=self.audit(p,lost,&mut r).unwrap_or_else(|e|e);
        r
    }
    fn audit(&self,p:Probe,lost:u64,r:&mut Report)->Result<&'static str,&'static str>{
        if !p.shape || p.serial==0 || p.list==0 || p.prior.checked_add(2)!=Some(p.now) || p.stream==0 || p.dispatch==0 {
            return Err("shape");
        }
        if self.dropped_cmd>=p.serial {return Err("events_expired");}
        let mut v:Vec<_>=self.cmds.iter().copied().filter(|c|c.serial==p.serial).collect();
        v.sort_unstable_by_key(|c|c.call);
        let want=[M,W,A,B,M,W];
        if v.len()!=5+usize::from(p.suffix_w) || v.iter().zip(want).any(|(s,k)|s.role!=k){return Err("record_count_or_order");}
        if p.sr<=p.check {return Err("sr_unrecorded");}
        if self.dropped_send>=v[0].call {return Err("lost_or_expired");}
        if lost>=v[0].call {r.uncertain|=32;}
        let mut idx=[0usize;7];
        for (j,c) in v.iter().enumerate(){
            if c.id==0 || c.frame!=if j<4{p.prior}else{p.now} || c.call==0 || c.call>=p.check || c.post<=c.call {
                return Err("callback_owner");
            }
            if c.kind==INDIRECT {r.indirect|=1<<j;} else if c.kind!=DIRECT{return Err("empty_dispatch");}
        }
        v.push(Stamp{id:p.list,call:p.check,post:p.sr,..Default::default()});
        let last=v.len()-1;
        for (j,c) in v.iter().enumerate(){
            let pos=if j==last{6}else{j};
            let mut matches=self.sent.iter().enumerate().filter(|(_,h)|h.id==c.id);
            let (i,h)=matches.next().ok_or("unsubmitted_or_reset")?;
            idx[j]=i;
            r.receipts[pos]=[h.id,h.queue as u64,h.batch,h.index as u64,h.fence,c.kind as u64];
            if matches.next().is_some() || h.repeated {return Err("replayed");}
            if !h.active || h.batch==0 || h.fence==0 || h.queue>1 {return Err("skipped");}
            if !(c.post<h.close && h.close<h.begin && h.begin<h.sent) {return Err("invalid_clock");}
            if j==4 {
                r.phase=if p.check<c.post {"callback_before_record"}
                   else if p.check<h.close {"recording_open"}
                   else if p.check<h.begin {"closed_not_sent"}
                   else if p.check<h.sent {"submit_overlap"}
                   else {"already_sent"};
            }
        }
        let first=&self.sent[idx[0]]; let future=&self.sent[idx[4]]; let ffx=&self.sent[idx[last]];
        r.order=if future.queue!=ffx.queue {"different_queues"}
            else if future.id==ffx.id {"same_recording"}
            else if future.fence==ffx.fence {"same_fence_group"}
            else if future.fence<ffx.fence {"future_sent_before_ffx"}
            else {"future_sent_after_ffx"};
        let mut end=idx[..=last].iter().copied().max().unwrap();
        let mut start=idx[..=last].iter().copied().min().unwrap();
        // Include other lists sharing the boundary fence groups, not just
        // the subset between the individual callbacks.
        while start>0 && self.sent[start-1].queue==self.sent[start].queue &&
              self.sent[start-1].fence==self.sent[start].fence {start-=1;}
        while end+1<self.sent.len() && self.sent[end+1].queue==self.sent[end].queue &&
              self.sent[end+1].fence==self.sent[end].fence {end+=1;}
        let ks=p.keys.ok_or("unverified_images")?;
        for j in 0..6 {
            if ks[j].contains(&0) || ks[..j].iter().any(|k|k[0]==ks[j][0]||k[1]==ks[j][1]){return Err("alias");}
        }
        let mut prev=None;
        for i in start..=end{
            let h=&self.sent[i];
            if h.queue!=first.queue { r.uncertain|=1; }
            if h.repeated || !h.active {r.uncertain|=2;}
            if let Some((b,pos,q,f))=prev && ((b,h.queue)==(h.batch,q) && h.index<=pos
                || b>h.batch || (q==h.queue && (f>h.fence || (b!=h.batch && f==h.fence)))) {r.uncertain|=4;}
            prev=Some((h.batch,h.index,h.queue,h.fence));
            // Whole-list evidence only. Include all other lists sharing either
            // boundary's fence scope when assigning uncertainty.
            let m=if let Some(w)=h.writes {w.mask(&ks)} else {r.uncertain|=8;0};
            let range=if i==idx[0] {0}else if i==idx[last]{2}else if i==idx[4]{3}else{1};
            r.masks[range]|=m;
            let bucket=if h.queue!=first.queue {3}
                else if h.fence==first.fence {0}
                else if h.fence==ffx.fence {2}
                else if h.fence>first.fence && h.fence<ffx.fence {1}
                else {3};
            r.interval[bucket]|=m;
            if h.accel {r.accel|=1<<bucket;}
            if h.queue==first.queue && h.fence>=first.fence && h.fence<=ffx.fence &&
                (m&INPUTS!=0 || h.accel){r.uncertain|=16;}
        }
        if r.uncertain&32!=0 {return Err("lost_observation");}
        if r.uncertain&1!=0 {return Err("cross_queue");}
        if r.uncertain&14!=0 {return Err("ambiguous_interval");}
        if idx[0]>idx[1] || idx[1]>idx[2] || idx[2]>idx[3] ||
            self.sent[idx[3]].fence>=ffx.fence {return Err("prefix_not_prior");}
        if future.fence<=ffx.fence || (p.suffix_w && self.sent[idx[5]].fence<=ffx.fence){return Err("suffix_not_later");}
        if r.masks[3]&4==0 {return Err("future_write_unseen");}
        if r.masks[0]&2==0 {return Err("first_write_unseen");}
        if !p.meta {return Err("metadata_veto");}
        // A same-list write before the first M is indistinguishable from one
        // after it. No inference of GPU execution or content is returned.
        if r.interval[1]&INPUTS!=0 || r.accel&2!=0 {return Err("possible_intervening_write");}
        // The expected old temporal-normal output alone at the first
        // boundary is not evidence that another write did not occur.
        if r.interval[0]&(INPUTS&!2)!=0 || r.interval[2]&INPUTS!=0 || r.accel&5!=0 {
            return Err("boundary_writes");
        }
        Ok("order_only")
    }
}
