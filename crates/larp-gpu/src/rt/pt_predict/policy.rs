//! Bounded duplicate-present admission. This is CPU permission to attempt
//! a ray only. The GPU witness still checks the same epoch, camera and
//! source, then the shader independently checks each material ticket.
pub(crate) type Range=(u64,u64);
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct Input{
    pub gi:Range,pub header:Range,pub tag:u32,
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct Seal{
    pub stream:u64,pub serial:u64,pub dispatch:u64,pub token:u32,pub issue:u64,pub render:[u32;2],
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct Pair{
    pub prior:Seal,pub current:Seal,pub earlier:Input,
}
impl Pair {
    pub(crate) fn eligible(self,frame:u64,serial:u64)->bool{
        let (a,b)=(self.prior,self.current);
        a.stream!=0 && a.stream==b.stream &&
        a.serial!=0 && a.serial.checked_add(1)==Some(b.serial) &&
        b.serial.checked_add(1)==Some(serial) &&
        a.dispatch!=0 && a.dispatch.checked_add(1)==Some(b.dispatch) &&
        // Prior W can arrive one tick before its FFX submission.
        // A frame stamp orders presentations, not the individual FFX calls.
        a.issue!=0 && (a.issue==frame || a.issue.checked_add(1)==Some(frame)) &&
        b.issue==frame &&
        a.token!=0 && a.token.checked_add(1)==Some(b.token) && b.token<0x7fff_ffff &&
        a.render==b.render && !a.render.contains(&0)
    }
}
#[derive(Debug,Clone,Copy)]
struct Slot{
    serial:u64,key:Input,prior:Option<Seal>,published:bool,
}
#[derive(Default)]
pub(crate) struct Claims{
    frame:u64,first:Option<Slot>,second:Option<Slot>,
}
impl Claims{
    pub(crate) const fn new()->Self{Self{frame:0,first:None,second:None}}
    fn pair(first:Slot,last:Slot,frame:u64)->Option<Pair>{
        if !first.published || first.serial==0 || first.serial.checked_add(1)!=Some(last.serial)
          || first.key.tag==last.key.tag ||
           (first.key.gi==last.key.gi && first.key.header==last.key.header) { return None; }
        let p=Pair{prior:first.prior?,current:last.prior?,earlier:first.key};
        p.eligible(frame,last.serial).then_some(p)
    }
    pub(crate) fn push(&mut self,frame:u64,serial:u64,key:Input,prior:Option<Seal>)->Option<bool>{
        if frame==0 || key.tag==0 || frame<self.frame {return None;}
        let record=Slot{serial,key,prior,published:false};
        if frame>self.frame {
            self.frame=frame;
            self.first=Some(record); self.second=None;
            return Some(false);
        }
        if self.second.is_some() {return None;}
        Self::pair(self.first?,record,frame)?;
        self.second=Some(record);
        Some(true)
    }
    pub(crate) fn confirm(&mut self,frame:u64,serial:u64,key:Input) {
        if self.frame!=frame {return;}
        for v in [&mut self.first,&mut self.second].into_iter().flatten(){
            if v.serial==serial && v.key==key{v.published=true;}
        }
    }
    pub(crate) fn window(&self,frame:u64,serial:u64,key:Input)->Option<Pair>{
        let s=self.second?;
        if self.frame!=frame || s.serial!=serial || s.key!=key || !s.published {return None;}
        Self::pair(self.first?,s,frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const A:Input=Input{gi:(1,4),header:(4,6),tag:11};
    const B:Input=Input{gi:(7,4),header:(9,6),tag:12};
    const R:Seal=Seal{stream:5,serial:28,dispatch:8,token:7,issue:513,render:[1920,1088]};
    const S:Seal=Seal{serial:29,dispatch:9,token:8,issue:514,..R};

    fn ready()->Claims{
        let mut c=Claims::new();
        assert!(c.push(514,29,A,Some(R)).is_some());
        c.confirm(514,29,A);
        c
    }
    #[test]
    fn extra_receiver_requires_delivered_predecessor() {
        let mut a=ready();
        assert_eq!(a.push(514,30,B,Some(S)),Some(true));
        assert_eq!(a.window(514,30,B),None);
        a.confirm(514,30,B);
        let pair=a.window(514,30,B).unwrap();
        assert_eq!(pair.current,S);
        assert_eq!(pair.prior,R);
        assert!(a.push(514,31,Input{tag:13,..B},Some(S)).is_none());
        assert!(a.window(514,29,B).is_none());
        assert!(a.window(513,30,B).is_none());
        assert!(a.window(514,30,A).is_none());
        assert_eq!(a.push(515,31,B,None),Some(false));
        assert!(a.window(514,30,B).is_none());
    }
    #[test]
    fn key_serial_and_stream_must_agree(){
        for r in [None,Some(Seal{issue:513,..S}),Some(Seal{stream:8,..S}),
             Some(Seal{serial:1,..S}),Some(Seal{token:10,..S}),Some(Seal{dispatch:11,..S}),
             Some(Seal{render:[1920,1080],..S})]{
            assert!(ready().push(514,30,B,r).is_none());
        }
        for k in [A,Input{tag:A.tag,..B},Input{tag:B.tag,..A},Input{tag:0,..B}]{
            assert!(ready().push(514,30,k,Some(S)).is_none());
        }
        assert!(ready().push(514,29,B,Some(S)).is_none());
        assert!(ready().push(513,30,B,Some(S)).is_none());
        let mut c=Claims::new();
        assert!(c.push(0,29,A,None).is_none());
        assert!(c.push(514,29,A,Some(R)).is_some());
        assert!(c.push(514,30,B,Some(S)).is_none());
        c.confirm(514,28,A);
        assert!(c.push(514,30,B,Some(S)).is_none());
    }

    #[test]
    fn two_distinct_deliveries_can_issue_in_one_present() {
        // Pattern from the 3907 rollover. Both previous dispatches presented
        // together. Their queue tokens and serials must still each advance.
        for from in [3905,3906,3907,3908] {
            let mut claims=Claims::new();
            let old=Seal{serial:1770,issue:from,..R};
            let new=Seal{serial:1771,issue:3907,..S};
            assert_eq!(claims.push(3907,1771,A,Some(old)),Some(false));
            claims.confirm(3907,1771,A);
            let result=claims.push(3907,1772,B,Some(new));
            if matches!(from,3906|3907) {
                assert_eq!(result,Some(true));
                claims.confirm(3907,1772,B);
                assert!(claims.window(3907,1772,B).is_some());
            } else {
                assert!(result.is_none());
            }
        }
        // A skipped receipt is never treated as an overlapping dispatch.
        let mut claims=Claims::new();
        assert_eq!(claims.push(3404,1252,A,Some(Seal{serial:1251,issue:3404,..R})),Some(false));
        claims.confirm(3404,1252,A);
        assert_eq!(claims.push(3404,1254,B,Some(Seal{serial:1253,issue:3404,..S})),None);
    }
}
