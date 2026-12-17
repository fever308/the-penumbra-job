//! Guarded PT evaluation, opt in for the private viewport profile.
#[derive(Copy,Clone,Debug,PartialEq,Eq)]
pub(crate) enum Route { Skip, Live, Bootstrap }
pub(crate) fn route(guarded:bool, reset:bool, active:bool)->Route {
    if reset { Route::Skip }
    else if active { Route::Live }
    else if guarded { Route::Bootstrap }
    else { Route::Skip }
}
impl Route {
    pub(crate) fn may_check_packet(self)->bool { self!=Route::Skip }
    pub(crate) fn requires_proof(self,ordinary:bool,known:bool,revised:bool)->bool {
        self==Route::Bootstrap || revised || !ordinary || !known
    }
}

#[derive(Default)]
pub(crate) struct Inputs {
    pub converted:bool, pub packed:bool, pub recorded:bool, pub hit:bool,
    pub viewport:bool, pub lens:bool, pub raster:bool, pub current:bool,
    pub world:bool, pub clip:bool,
}
impl Inputs {
    pub(crate) fn accept(&self,guarded:bool)->bool {
        !guarded || (self.converted && self.packed && self.recorded && self.hit &&
            self.viewport && self.lens && self.raster && self.current &&
            self.world && self.clip)
    }
}

// A missing optional XY report is distinct from an observed disagreement.
// The independent OM snapshot must prove the actual FFX depth in either case.
pub(crate) fn targets_ok(guarded:bool,live:bool,ray:&str)->bool {
    !guarded || (live && ray!="different")
}

pub(crate) fn warm_scene(guard:bool,gather:bool,diffuse:bool,ready:bool,active:bool)->bool {
    guard && gather && diffuse && ready && !active
}
pub(crate) fn visible_token(warm:bool,token:u32)->u32 {
    if warm {0} else {token}
}

// Renderer-independent admission policy. The tests also run standalone, without D3D12.
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_camera_bootstrap_is_not_a_shader_permit() {
        for bits in 0..32 {
            let flag=|b:u32| bits & (1u32<<b)!=0u32;
            let check=warm_scene(flag(0),flag(1),flag(2),flag(3),flag(4));
            assert_eq!(check,bits==15);
            assert_eq!(visible_token(check,77),if check{0}else{77});
            assert_eq!(visible_token(check,0),0);
        }
    }
    #[test]
    fn only_live_targets_with_no_conflicting_depth_pass_the_guard() {
        for retained in [true,false] {
            for ray in ["same","same_host","different",""] {
                assert!(targets_ok(false,retained,ray));
                assert_eq!(targets_ok(true,retained,ray),retained && ray!="different");
            }
        }
    }
    #[test]
    fn existing_profiles_keep_their_previous_policy() {
        for active in [true,false] {
            for reset in [true,false] {
                assert_eq!(route(false,reset,active),if active && !reset { Route::Live } else {Route::Skip});
                assert!(Inputs::default().accept(false));
            }
        }
    }
    #[test]
    fn true_camera_cuts_cannot_bootstrap_even_from_a_packet() {
        for active in [true,false] {
            assert_eq!(route(true,true,active),Route::Skip);
        }
    }
    #[test]
    fn sr_can_reenter_with_a_proven_live_packet_and_no_history() {
        let first = route(true,false,false);
        assert_eq!(first,Route::Bootstrap);
        assert!(first.requires_proof(true,true,false));
        assert!(first.requires_proof(false,false,true));
        assert!(first.may_check_packet());
        assert!(!Route::Skip.may_check_packet());
        // A valid dispatch has succeeded. Do not require another auxiliary
        // packet when the normal route is complete on the next dispatch.
        let next = route(true,false,true);
        assert_eq!(next,Route::Live);
        assert!(!next.requires_proof(true,true,false));
        assert!(next.requires_proof(false,true,false));
        assert!(next.requires_proof(true,false,false));
        assert!(next.requires_proof(true,true,true));
    }
    #[test]
    fn guarded_rr_demands_the_complete_live_mirror_and_both_transforms() {
        for mask in 0..1024u32 {
            let bit = |i| mask & (1u32 << i) != 0u32;
            let g = Inputs {
                converted: bit(0), packed: bit(1), recorded: bit(2), hit: bit(3),
                viewport: bit(4), lens: bit(5), raster: bit(6), current: bit(7),
                world: bit(8), clip: bit(9),
            };
            assert_eq!(g.accept(true), mask==1023,"mask {mask}");
            assert!(g.accept(false));
        }
    }
}
