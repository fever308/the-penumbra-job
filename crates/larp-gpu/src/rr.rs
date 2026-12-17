//! DLSS Ray Reconstruction (`NVSDK_NGX_Feature_SuperSamplingDenoising = 13`) in place of
//! DLSS Super Resolution when `LARP_RR=1` or `settings.ini` enables `ray_reconstruction`.
//!
//! Converts the title's G-buffer targets into linear diffuse albedo (`RGBA16F`),
//! integrated specular albedo (`RGBA16F`, `EnvBRDFApprox2`), and world-space normals + linear
//! roughness (`RGBA16F`, decoded from 24-bit octahedral normals and `1 - gloss`). Falls back to
//! DLSS Super Resolution transparently on any frame whose G-buffer or HDR input is absent.

mod convert;
pub(crate) mod auto;
pub(crate) mod rays;
pub(crate) mod candidate;
pub(crate) mod guide_audit;
pub(crate) mod viewport;
pub(crate) mod guard;

// Separate the permission to attest a fresh mirror from the permission to
// publish noisy scene lighting. Only a successful RR evaluation grants the latter.
pub(crate) fn guard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let rr = &crate::pt_config::get().ray_reconstruction;
        let on = rr.guard.is_on()
            && pt::config().enabled() && candidate::enabled() && viewport::enabled()
            && rr.native_rays == larp_pt_contract::config::NativeRays::Xy
            && rr.lens.is_on();
        if on {
            tracing::info!("PT RR guard armed for live mirror inputs");
        }
        on
    })
}
mod pt_phase;
pub(crate) mod early_view;
pub(crate) use convert::mirror;
pub(crate) mod gbuffer;

/// Process-local counters. These describe recorded bindings and successful
/// NGX evaluations separately. No GPU readback and no resource addresses.
pub(crate) mod pt {
    use super::{Guides, convert};
    use std::sync::{LazyLock, Mutex, OnceLock, atomic::Ordering::Relaxed};

    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    pub(crate) struct Config {
        pub log: bool,
        pub hit: bool,
    }

    impl Config {
        #[cfg(test)]
        fn parse(log: Option<&str>, hit: Option<&str>) -> Self {
            Self { log: log == Some("1"), hit: hit == Some("1") }
        }

        pub(crate) fn enabled(self) -> bool {
            self.log || self.hit
        }
    }

    pub(crate) fn config() -> Config {
        let rr = &crate::pt_config::get().ray_reconstruction;
        Config { log: rr.log.is_on(), hit: rr.hit.is_on() }
    }

    #[derive(Default)]
    pub(crate) struct Observation {
        pub frame: u64,
        pub bound: u64,
        pub hit_frame: Option<u64>,
        pub auto_status: &'static str,
        pub auto_stamp: u32,
        pub mirror_status: &'static str,
        pub ray_pair: super::rays::Pair,
        pub packet: Option<super::candidate::Proof>,
        pub(super) prefix_native: Option<PrefixNative>,
        pub prefix: Option<Box<super::candidate::prefix::Audit>>,
        pub targets: Option<super::candidate::Om>,
        pub ray_report: super::rays::Report,
        pub xy_source: &'static str,
        pub lens: Option<[f32; 6]>,
        pub lens_applied: bool,
        pub raster_applied: bool,
        pub current_mirror: bool,
        pub viewport: Option<super::viewport::Current>,
        pub packet_flags: [bool;2],
        pub receipt: Option<super::candidate::Receipt>,
        pub material_frame: Option<u64>,
        pub age_gap: Option<usize>,
        pub hit_input: Option<(u64, u32, i32)>,
        pub view_frame: Option<u64>,
        pub camera_path: &'static str,
        pub camera_sources: u8,
        pub opaque_status: &'static str,
    }

    /// Camera only. Never supply trace distances from an observed descriptor.
    pub(crate) fn camera_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| crate::pt_config::get().ray_reconstruction.camera.is_on() && !super::camera_off())
    }

    pub(crate) const TRACE: u8 = 1;
    pub(crate) const PRIMARY_A: u8 = 2;
    pub(crate) const PRIMARY_B: u8 = 4;
    pub(crate) const OPAQUE_STATS: u8 = 8;
    pub(crate) const OPAQUE: u8 = 16;
    pub(crate) const OPAQUE_2: u8 = 32;

    // Recording and evaluation can straddle one present. Keep the identity
    // join across that boundary, never extend the stock four-tick lifetime.
    fn recent(now: u64, frame: u64) -> bool {
        frame != 0 && now.checked_sub(frame).is_some_and(|lag| lag <= 1)
    }

    #[derive(Clone, Copy, Default)]
    struct Material {
        frame: u64,
        surface: [usize; 2],
        slots: [usize; 2],
    }

    #[derive(Clone, Copy)]
    struct PrimaryLink {
        frame: u64,
        surface: [usize; 2],
        base: usize,
        view: super::View,
    }

    // Independent witnesses from the current RR gathering interval only.
    // Never carry a partial pair into the next RR call or across a reset.
    #[derive(Clone, Copy, Default)]
    struct PrimaryProof {
        rays: super::rays::Pair,
        surface: Option<[usize; 2]>,
        view: Option<super::View>,
        frames: [u64; 2],
        base_specular: Option<[usize; 2]>,
        material: Option<[usize; 3]>,
        material_frame: u64,
        conflict: bool,
    }

    impl PrimaryProof {
        fn material(&mut self, frame: u64, surface: [usize; 2], inputs: [usize; 3]) {
            self.conflict |= !agree(&mut self.surface, surface) || !agree(&mut self.material, inputs);
            self.material_frame = frame;
        }

        fn observe(&mut self, frame: u64, surface: [usize; 2], source: u8,
                   view: Option<super::View>, inputs: Option<[usize; 2]>) {
            let Some(v) = view else { self.conflict = true; return };
            self.conflict |= !agree(&mut self.surface, surface) || !agree(&mut self.view, v);
            match source {
                PRIMARY_A => self.frames[0] = frame,
                PRIMARY_B => {
                    self.frames[1] = frame;
                    self.conflict |= !inputs.is_some_and(|i| agree(&mut self.base_specular, i));
                }
                _ => self.conflict = true,
            }
        }

        fn choose(&self, now: u64, native: &OpaqueHistory, bound: &super::gbuffer::Bound, max_age: u64)
            -> Option<(super::View, u64, Option<u64>)> {
            let view = self.view?;
            let surface = self.surface?;
            let slots: [usize; 3] = bound.slots.get(..3)?.try_into().ok()?;
            let [base, normal, specular] = slots;
            if self.conflict || surface.contains(&0) || surface[0] == surface[1] ||
                slots.contains(&0) || base == normal || base == specular || normal == specular ||
                bound.depth_resource != surface[0] || self.base_specular != Some([base, specular]) ||
                self.material.is_some_and(|m| m != slots) ||
                !self.frames.iter().all(|&f| recent(now, f)) {
                return None;
            }
            let current_native = native.source != 0 && recent(now, native.frame);
            if current_native && (native.conflict || native.view != Some(view) ||
                native.pair != Some((surface, bound.size))) {
                return None;
            }
            let material = if recent(now, bound.frame) {
                None
            } else {
                // The title rebound *all* inputs to the standard guide
                // conversion at F0C. Keep the true OM timestamp intact.
                if !current_native || native.closed || self.material != Some(slots) ||
                    !recent(now, self.material_frame) ||
                    !now.checked_sub(bound.frame).is_some_and(|age| age <= max_age) {
                    return None;
                }
                Some(self.material_frame)
            };
            Some((view, self.frames[0].min(self.frames[1]), material))
        }
    }

    // This companion is drained with the separate native proof. Its only
    // consumer is the prefix diagnostic. Never assign it to ray_pair.
    #[derive(Clone,Copy,Default)]
    struct PrefixTap {
        order:u32,
        stream:u64,
        before:Option<PrimaryProof>,
        last:Option<(u64,[usize;2],[usize;3])>,
    }
    impl PrefixTap {
        fn step(&mut self,code:u32) {
            let stream=super::early_view::active_stream();
            if self.order==0 {self.stream=stream;}
            self.order=if stream==0 || stream!=self.stream {u32::MAX} else {
                self.order.saturating_mul(8).saturating_add(code)
            };
        }
    }
    pub(super) struct PrefixNative {
        trace:PrefixTap,after:PrimaryProof,
        materials:[Material;3],
    }
    impl PrefixNative {
        pub(super) fn inspect(&self,stream:u64,first:u64,now:u64,view:super::View,
                original:[usize;2],future:[usize;2],slots:[usize;3])->Option<super::rays::Pair> {
            let old=self.trace.before?;
            let new=self.after;
            let input_slots=[slots[0],slots[1]];
            if self.trace.order!=0o1341 || self.trace.stream!=stream ||
                self.trace.last!=Some((now,future,slots)) || first.checked_add(2)!=Some(now) ||
                original[0]!=future[0] || original[1]==future[1] ||
                self.materials[0].surface!=future || self.materials[0].slots!=input_slots ||
                self.materials[0].frame!=now || self.materials[1].surface!=original ||
                self.materials[1].slots!=input_slots || self.materials[1].frame!=first ||
                old.conflict || old.frames!=[first;2] || old.material_frame!=first ||
                old.surface!=Some(original) || old.material!=Some(slots) || old.view!=Some(view) ||
                old.base_specular!=Some([slots[0],slots[2]]) {return None;}
            // Replay only the observed last material callback on a local copy.
            // A different temporal normal must be the sole new conflict.
            let mut expected=old;
            expected.material(now,future,slots);
            if !expected.conflict || !new.conflict || expected.material_frame!=new.material_frame ||
                expected.surface!=new.surface || expected.frames!=new.frames || expected.view!=new.view ||
                expected.base_specular!=new.base_specular || expected.material!=new.material ||
                !old.rays.corroborates(new.rays,view) {return None;}
            Some(old.rays)
        }
    }

    #[derive(Clone, Copy, Default)]
    struct OpaqueHistory {
        prefix_tap:PrefixTap,
        // Preserve the previous material when next frame's pass has
        // already begun. Specular normal targets alternate each frame.
        materials: [Material; 3],
        // Capture material identity when the opaque pass is recorded.
        // Its camera remains eligible across at most one present.
        linked: Option<Material>,
        primary: Option<PrimaryLink>,
        proof: PrimaryProof,
        // A second camera in this presentation tick is unambiguous when
        // the previous one was already sampled by an earlier RR gather.
        closed: bool,
        frame: u64,
        pair: Option<([usize; 2], [u32; 2])>,
        view: Option<super::View>,
        source: u8,
        conflict: bool,
        camera_conflict: bool,
    }

    static OPAQUE_HISTORY: LazyLock<Mutex<OpaqueHistory>> = LazyLock::new(Mutex::default);

    impl OpaqueHistory {
        fn at_gather(&mut self) -> Self {
            let snapshot = *self;
            self.proof = PrimaryProof::default();
            self.prefix_tap=PrefixTap::default();
            self.closed = true;
            snapshot
        }

        // On a present boundary both alternating normals can be in the opaque
        // pass's 3-entry ring. This does not invalidate a separate exact link
        // from the temporal view through both primaries and the current F0C.
        // Never use this to recover an opaque camera or a missing RR input.
        fn can_recover_xy(&self, now: u64, view: super::View, bound: &super::gbuffer::Bound) -> bool {
            let p = &self.proof;
            let Some([base, normal, specular]) = p.material else { return false };
            let Some(surface) = p.surface else { return false };
            self.conflict && !self.camera_conflict && !self.closed && !p.conflict
                && !surface.contains(&0) && surface[0] != surface[1]
                && bound.depth_resource == surface[0] && !bound.size.contains(&0)
                && self.pair == Some((surface,bound.size))
                && self.view == Some(view) && p.view == Some(view)
                && [base, normal, specular].iter().all(|&v| v != 0)
                && base != normal && base != specular && normal != specular
                && p.base_specular == Some([base, specular])
                && bound.slots.get(..3) == Some(&[base, normal, specular][..])
                && [self.frame,bound.frame,p.frames[0],p.frames[1],p.material_frame]
                    .iter().all(|&f| recent(now,f))
        }

        fn material(&mut self, m: Material) {
            self.materials.rotate_right(1);
            self.materials[0] = m;
            if !self.closed && self.pair.is_some_and(|(surface, _)| surface == m.surface) && recent(m.frame, self.frame) {
                self.link(m);
            }
        }

        fn link(&mut self, m: Material) {
            if m.slots.contains(&0) || m.slots[0] == m.slots[1] || m.surface.contains(&0) {
                return;
            }
            if self.linked.is_some_and(|old| old.slots != m.slots) {
                self.conflict = true;
            } else {
                self.linked.get_or_insert(m);
            }
        }

        fn record(&mut self, frame: u64, source: u8, pair: Option<([usize; 2], [u32; 2])>, view: Option<super::View>) {
            if self.frame > frame {
                return;
            }
            if self.frame == frame && self.source != 0 && !self.closed {
                self.camera_conflict |= self.pair != pair || self.view != view;
                self.conflict |= self.camera_conflict;
                self.source |= source;
            } else {
                self.closed = false;
                self.frame = frame;
                self.pair = pair;
                self.view = view;
                self.source = source;
                self.camera_conflict = false;
                self.conflict = false;
                self.linked = None;
                if let Some((surface, _)) = pair {
                    for m in self.materials {
                        if m.surface == surface && recent(frame, m.frame) {
                            self.link(m);
                        }
                    }
                }
            }
        }

        #[cfg(test)]
        fn select(&self, now: u64, bound: u64, render: [u32; 2], slots: [usize; 2]) -> Result<super::View, &'static str> {
            self.choose(now, bound, render, slots, 0).map(|(view, _)| view)
        }

        fn choose(&self, now: u64, bound: u64, render: [u32; 2], slots: [usize; 2], depth: usize)
            -> Result<(super::View, &'static str), &'static str> {
            if self.source == 0 {
                return Err("absent");
            }
            if !recent(now, self.frame) || !recent(now, bound) {
                return Err("age");
            }
            if self.conflict {
                return Err("conflict");
            }
            let (surface, size) = self.pair.ok_or("layout")?;
            if size != render || size.contains(&0) {
                return Err("grid");
            }
            let view = self.view.ok_or("invalid_view")?;
            if let Some(m) = self.linked {
                if m.surface != surface || m.slots != slots {
                    return Err("gbuffer");
                }
                return Ok((view, if recent(now, m.frame) { "matched" } else { "snapshot" }));
            }
            if let Some(p) = self.primary
                && recent(now, p.frame) && p.surface == surface && p.view == view
                && depth != 0 && p.surface[0] == depth && p.base != 0 && p.base == slots[0]
                && !slots.contains(&0) && slots[0] != slots[1]
            {
                return Ok((view, "primary_depth"));
            }
            Err("material")
        }

        fn reset(&mut self, keep: Option<u64>) {
            self.proof = PrimaryProof::default();
            self.prefix_tap=PrefixTap::default();
            if keep != Some(self.frame) {
                *self = Self { materials: self.materials, primary: self.primary, ..Default::default() };
            }
            if self.primary.is_some_and(|p| Some(p.frame) != keep) {
                self.primary = None;
            }
            if self.linked.is_some_and(|m| Some(m.frame) != keep) {
                self.linked = None;
            }
            for m in &mut self.materials {
                if keep != Some(m.frame) {
                    *m = Material::default();
                }
            }
        }
    }

    pub(crate) fn opaque_camera(frame: u64, source: u8, pair: Option<([usize; 2], [u32; 2])>, words: &[u32]) {
        // Match stock View validation. Projection comes independently from
        // the upscaler and convert.rs already gates projection scale usage.
        let view = super::View::of_constants(words).filter(|v|
            v.world_to_view.iter().chain(&v.view_to_world).flatten().all(|x| x.is_finite()));
        OPAQUE_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).record(frame, source, pair, view);
    }

    #[derive(Clone, Copy, Default)]
    struct CameraFrame {
        frame: u64,
        // Identities only, never dereferenced or logged.
        surface: Option<[usize; 2]>,
        gbuffer: Option<[usize; 2]>,
        trace_size: Option<[u32; 2]>,
        view: Option<super::View>,
        sources: u8,
        conflict: bool,
    }

    static CAMERA: LazyLock<Mutex<CameraFrame>> = LazyLock::new(Mutex::default);

    fn agree<T: Copy + PartialEq>(slot: &mut Option<T>, value: T) -> bool {
        *slot.get_or_insert(value) == value
    }

    impl CameraFrame {
        fn observe(&mut self, frame: u64, surface: [usize; 2]) -> bool {
            if self.frame > frame || surface.contains(&0) || surface[0] == surface[1] {
                return false;
            }
            if self.frame < frame {
                *self = Self { frame, ..Default::default() };
            }
            self.conflict |= !agree(&mut self.surface, surface);
            !self.conflict
        }

        fn select(&self, frame: u64, bound_frame: u64, render: [u32; 2], gbuffer: [usize; 2]) -> Result<super::View, &'static str> {
            if self.frame != frame || bound_frame != frame {
                return Err("tick");
            }
            if self.conflict {
                return Err("conflict");
            }
            if self.gbuffer != Some(gbuffer) || gbuffer.contains(&0) {
                return Err("gbuffer");
            }
            if self.trace_size.is_some_and(|s| !convert::trace_grid(s, render)) {
                return Err("grid");
            }
            // One primary plus a matching mixed trace, or the two primary
            // variants sharing the same camera and material producer.
            if self.sources.count_ones() < 2 {
                return Err("unpaired");
            }
            self.view.ok_or("invalid_camera")
        }
    }

    pub(crate) fn material(frame: u64, surface: [usize; 2], slots: [usize; 2], specular: Option<usize>) {
        {
            let mut h = OPAQUE_HISTORY.lock().unwrap_or_else(|e| e.into_inner());
            if super::candidate::prefix::enabled() {
                let old=h.proof;
                h.prefix_tap.step(1);
                if h.prefix_tap.order==0o1341 {
                    h.prefix_tap.before=Some(old);
                    h.prefix_tap.last=specular.map(|s|(frame,surface,[slots[0],slots[1],s]));
                }
            }
            h.material(Material { frame, surface, slots });
            if let Some(s) = specular {
                h.proof.material(frame, surface, [slots[0], slots[1], s]);
            } else {
                h.proof.conflict = true;
            }
        }
        let mut c = CAMERA.lock().unwrap_or_else(|e| e.into_inner());
        if c.observe(frame, surface) && !agree(&mut c.gbuffer, slots) {
            c.conflict = true;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn camera(frame: u64, surface: [usize; 2], source: u8, words: &[u32], grid: Option<[u32; 2]>, base: Option<usize>, specular: Option<usize>, rays: Option<super::rays::Basis>) {
        let view = super::View::of_constants(words).filter(|v| {
            v.scale.iter().all(|s| s.is_finite() && *s > 0.0) &&
                v.world_to_view.iter().flatten().all(|n| n.is_finite())
        });
        if source == PRIMARY_A && let Some(view) = view {
            let cam_world = [-view.position[0], -view.position[1], -view.position[2]];
            crate::rt::pt_sharc::note_camera_world_pos(cam_world);
            crate::rt::pt_hybrid_shift::note_camera_world_pos(cam_world);
        }
        if matches!(source, PRIMARY_A | PRIMARY_B) {
            let mut history = OPAQUE_HISTORY.lock().unwrap_or_else(|e| e.into_inner());
            if super::candidate::prefix::enabled() {
                history.prefix_tap.step(if source==PRIMARY_A {3} else {4});
            }
            history.proof.observe(frame, surface, source, view, base.zip(specular).map(|(a, s)| [a, s]));
            if super::rays::enabled() {
                history.proof.rays.note(frame, source, surface, view, rays);
            }
            if source == PRIMARY_B && history.primary.is_none_or(|p| p.frame <= frame) {
                history.primary = base.zip(view).map(|(base, view)| PrimaryLink { frame, surface, base, view });
            }
        }
        let mut c = CAMERA.lock().unwrap_or_else(|e| e.into_inner());
        if !c.observe(frame, surface) {
            return;
        }
        let Some(view) = view else { return };
        if !agree(&mut c.view, view) || grid.is_some_and(|size| !agree(&mut c.trace_size, size)) {
            c.conflict = true;
            return;
        }
        c.sources |= source;
    }

    pub(super) fn reset_camera(keep: Option<u64>) {
        OPAQUE_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).reset(keep);
        let mut c = CAMERA.lock().unwrap_or_else(|e| e.into_inner());
        if Some(c.frame) != keep {
            *c = CameraFrame::default();
        }
    }

    // A temporal camera normally bypasses fallback_camera. Close the proof
    // at this gather as well, so a later gather cannot reuse either witness.
    pub(super) fn take_mirror_pair(observation: &mut Observation, view: super::View, bound: &super::gbuffer::Bound) {
        if !camera_enabled() || !super::rays::enabled() {
            return;
        }
        let native = OPAQUE_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).at_gather();
        if super::candidate::prefix::enabled() && !native.closed && !native.conflict && !native.camera_conflict {
            observation.prefix_native=Some(PrefixNative{
                trace:native.prefix_tap,after:native.proof,materials:native.materials,
            });
        }
        observation.xy_source = if native.proof.conflict { "proof_conflict" }
            else if !native.conflict { "independent" }
            else if native.can_recover_xy(observation.frame, view, bound) { "material_link" }
            else { "opaque_conflict" };
        if matches!(observation.xy_source, "independent" | "material_link") {
            observation.ray_pair = native.proof.rays;
        } else if super::rays::audit() {
            let now=observation.frame;
            let verdict=native.proof.rays.matched(now,view);
            let primary=verdict.is_ok_and(|(_,d)| d!=0 && d==bound.depth_resource);
            static N:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);
            let nr=N.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
            if nr<300 {
                tracing::info!(now,nr,primary,frames=?native.proof.frames,base=?verdict.err(),
                    same_surface=native.proof.surface.is_some_and(|s|s[0]==bound.depth_resource),
                    same_view=native.proof.view==Some(view),
                    same_slots=native.proof.material.is_some_and(|m|bound.slots.get(..3)==Some(&m[..])),
                    "PT_LENS veto");
            }
        }
    }

    pub(super) fn fallback_camera(
        now: u64,
        bound: &super::gbuffer::Bound,
        render: [u32; 2],
        observation: &mut Observation,
    ) -> Option<(super::View, u64)> {
        if !camera_enabled() {
            return None;
        }
        let slots = [*bound.slots.first()?, *bound.slots.get(1)?];
        let native = OPAQUE_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).at_gather();
        if !native.proof.conflict {
            observation.ray_pair = native.proof.rays;
        }
        match native.choose(now, bound.frame, render, slots, bound.depth_resource) {
            Ok((mut view, status)) => {
                observation.opaque_status = status;
                observation.camera_sources = native.source | if status == "primary_depth" { PRIMARY_B } else { 0 };
                observation.camera_path = "native_opaque";
                if super::translation_off() {
                    view.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
                }
                return Some((view, native.frame));
            }
            Err(reason) => observation.opaque_status = reason,
        }
        if matches!(observation.opaque_status, "age" | "absent" | "material") {
            if observation.opaque_status == "age" {
                observation.age_gap = Some(match (recent(now, native.frame), recent(now, bound.frame)) {
                    (false, true) => 0,
                    (true, false) => 1,
                    _ => 2,
                });
            }
            if let Some(Ok(map)) = super::map()
                && map.pass.as_slice() == [29, 28, 28, 28, 34, 28]
                && (map.albedo, map.normals, map.specular, map.roughness_slot()) == (0, 1, 2, 1)
                && map.specular_motion.is_none()
                && let Some((mut view, frame, material)) = native.proof.choose(now, &native, bound, super::fresh_frames())
            {
                observation.material_frame = material;
                observation.camera_sources = PRIMARY_A | PRIMARY_B;
                observation.camera_path = "primary_confirmed";
                observation.opaque_status = if material.is_some() { "current_material" } else { "current_primaries" };
                if super::translation_off() {
                    view.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
                }
                return Some((view, frame));
            }
        }
        let c = *CAMERA.lock().unwrap_or_else(|e| e.into_inner());
        observation.camera_sources = c.sources;
        match c.select(now, bound.frame, render, slots) {
            Ok(mut view) => {
                if super::translation_off() {
                    view.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
                }
                observation.camera_path = if c.sources & TRACE != 0 { "trace_primary" } else { "primary_pair" };
                Some((view, now))
            }
            Err(reason) => {
                observation.camera_path = reason;
                None
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct Trace {
        frame: u64,
        shader: &'static str,
        indirect: bool,
        size: Option<[u32; 2]>,
    }

    impl Trace {
        fn matches(self, frame: u64, render: [u32; 2]) -> bool {
            self.frame == frame && self.size.is_some_and(|size| convert::trace_grid(size, render))
        }
    }

    #[derive(Clone, Copy, Default)]
    struct Stats {
        spatial: u64,
        alternate: u64,
        temporal: u64,
        traces: u64,
        validated: u64,
        latest: Option<Trace>,
        rr: u64,
        sr: u64,
        hit: u64,
        camera: u64,
        via_snapshot: u64,
        via_primary_depth: u64,
        via_current_primaries: u64,
        via_current_material: u64,
        age_gaps: [u64; 3],
        // absent, age, conflict, layout, grid, invalid_view, material, gbuffer, other
        camera_misses: [u64; 9],
        spec_mv: u64,
        fresh_grid_without_hit: u64,
        mirror_count: u64,
        xy_count: u64,
        xy_recovered: u64,
        packet_eval:[u64;3],
        raster_count:u64,
        viewport_count:u64,
        current_mirror_count:u64,
        // proof conflict, opaque conflict, unpaired, mismatch, unreadable, age, depth, other.
        xy_failures: [u64;8],
    }

    static STATS: LazyLock<Mutex<Stats>> = LazyLock::new(Mutex::default);

    fn stats() -> std::sync::MutexGuard<'static, Stats> {
        STATS.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn reset(keep: Option<u64>) {
        let _ = stats().latest.take_if(|t| Some(t.frame) != keep);
    }

    pub(crate) fn spatial(alternate: bool) {
        let mut s = stats();
        if alternate { s.alternate += 1 } else { s.spatial += 1 }
    }

    pub(crate) fn temporal() {
        stats().temporal += 1;
    }

    pub(crate) fn trace(shader: &'static str, indirect: bool, size: Option<[u32; 2]>) {
        let frame = crate::queue::presented() + 1;
        let mut s = stats();
        s.traces += 1;
        s.validated += u64::from(size.is_some());
        // Never carry a previous plausible shape across a rejected observation.
        s.latest = Some(Trace { frame, shader, indirect, size });
    }

    #[derive(Clone, Copy, Default)]
    struct Submitted {
        frame: u64,
        hit: bool,
        world_to_view: bool,
        view_to_clip: bool,
        spec_mv: bool,
    }

    impl Stats {
        fn count(&mut self, render: [u32; 2], rr: Option<Submitted>) -> bool {
            let count = if let Some(live) = rr {
                self.rr += 1;
                self.hit += u64::from(live.hit);
                self.spec_mv += u64::from(live.spec_mv);
                self.camera += u64::from(live.world_to_view && live.view_to_clip);
                self.fresh_grid_without_hit += u64::from(!live.hit && !live.spec_mv &&
                    self.latest.is_some_and(|trace| trace.matches(live.frame, render)));
                self.rr
            } else {
                self.sr += 1;
                self.sr
            };
            count == 1 || count.is_multiple_of(240)
        }
    }

    // Called only after a successful NGX evaluation. SR counts only when RR was requested.
    pub(crate) fn evaluated(render: [u32; 2], output: [u32; 2], epoch: [u64; 3], rr: Option<(&Guides, bool, bool)>) {
        let live = rr.map(|(g, world_to_view, view_to_clip)| Submitted {
            frame: g.pt.frame,
            hit: g.hit.is_some(),
            spec_mv: g.specular_mv.is_some(),
            world_to_view,
            view_to_clip,
        });
        let s = {
            let mut s = stats();
            if let Some((g, wtv, vtc)) = rr {
                if g.hit.is_some() && g.pt.mirror_status == "recorded" {
                    s.packet_eval[2]+=u64::from(g.pt.xy_source=="confirmed_packet");
                    s.raster_count+=u64::from(g.pt.raster_applied);
                    s.current_mirror_count+=u64::from(g.pt.current_mirror);
                    s.mirror_count += 1;
                    if g.pt.ray_report.status == "xy" {
                        s.xy_count += 1;
                        s.xy_recovered += u64::from(g.pt.xy_source=="material_link");
                    } else if super::rays::enabled() {
                        let bucket = match (g.pt.xy_source,g.pt.ray_report.status) {
                            ("proof_conflict",_) => 0, ("opaque_conflict",_) => 1,
                            (_, "pair") => 2, (_, "mismatch") => 3,
                            (_, "unreadable") => 4, (_, "age") => 5,
                            (_, "depth_identity") => 6, _ => 7,
                        };
                        s.xy_failures[bucket] += 1;
                    }
                }
                if wtv && vtc {
                    s.via_snapshot += u64::from(g.pt.opaque_status == "snapshot");
                    s.via_primary_depth += u64::from(g.pt.opaque_status == "primary_depth");
                    s.via_current_primaries += u64::from(g.pt.opaque_status == "current_primaries");
                    s.via_current_material += u64::from(g.pt.opaque_status == "current_material");
                } else {
                    if let Some(i) = g.pt.age_gap {
                        s.age_gaps[i] += 1;
                    }
                    let i = match g.pt.opaque_status {
                        "absent" => 0, "age" => 1, "conflict" => 2, "layout" => 3,
                        "grid" => 4, "invalid_view" => 5, "material" => 6, "gbuffer" => 7,
                        _ => 8,
                    };
                    s.camera_misses[i] += 1;
                }
            }
            if super::rays::enabled() && let Some((g,_,_))=rr {
                s.viewport_count += u64::from(g.pt.viewport.is_some() && g.pt.lens_applied);
                s.packet_eval[0] += u64::from(g.pt.packet_flags[0]);
                s.packet_eval[1] += u64::from(g.pt.packet_flags[1]);
                super::rays::log_lens(g,s.rr+1);
            }
            if !s.count(render, live) {
                return;
            }
            *s
        };
        if crate::pt::diffuse() && let Some(sampled)=crate::rt::pt_counts() {
            tracing::info!(rr=s.rr, sr=s.sr, ?sampled,"PT_GPU sparse counters");
            if crate::pt::sun() && let Some(sun)=crate::rt::pt_visibility_samples(false) {
                tracing::info!(rr=s.rr,?sun,"PT_SUN samples");
                crate::rt::pt_class_log(s.rr);
            }
            if crate::pt::local() && let Some(local)=crate::rt::pt_visibility_samples(true) {
                tracing::info!(rr=s.rr,?local,"PT_LOCAL samples");
            }
        }
        let path = if live.is_some() { "RR" } else { "SR" };
        let frame = live.map_or_else(|| crate::queue::presented() + 1, |a| a.frame);
        if config().log {
            if rr.is_some() && super::mirror::validation()
                && let Some(samples) = crate::rt::pt_mirror_samples()
            {
                tracing::info!(rr = s.rr, ?samples, "PT_MIRROR sampled outcomes");
            }
            let input = rr.map(|(g, _, _)| &g.pt);
            if super::rays::enabled() && let Some(p) = input {
                tracing::info!(rr = s.rr, status = p.ray_report.status, depth = p.ray_report.depth,
                    metrics = ?p.ray_report.metrics, source = p.xy_source, mirrors=s.mirror_count,
                    native_xy=s.xy_count, link_fixed=s.xy_recovered, failures=?s.xy_failures, lens=?p.lens,
                    "PT_RAYS camera comparison");
            }
            if super::auto::enabled() {
                super::auto::report(s.rr, input.map_or("no_rr", |p|p.auto_status), input.map_or(0, |p|p.auto_stamp));
            }
            let source = match rr {
                Some((g, _, _)) if super::auto::apply() && g.hit.is_some() && g.pt.auto_stamp!=0 => "spatial_signed_witness",
                Some((g, _, _)) if g.hit.is_some() && g.pt.mirror_status == "recorded" => "near_mirror",
                Some((g, _, _)) if g.hit.is_some() && g.converted => "spatial_std_converted",
                Some((g, _, _)) if g.hit.is_some() => "spatial_std_native",
                _ => "none",
            };
            let bound = live.unwrap_or_default();
            tracing::info!(
                path, frame, ?render, ?output,
                rr_success = s.rr, sr_success_while_requested = s.sr,
                rr_stream=epoch[0],rr_dispatch=epoch[1],rr_packet=epoch[2],
                fallback_requests = super::FELL_BACK.load(Relaxed),
                spatial_observed = s.spatial, other_spatial_observed = s.alternate,
                temporal_observed = s.temporal,
                gbuffer_age = ?input.and_then(|p| frame.checked_sub(p.bound)),
                hit_age = ?input.and_then(|p| p.hit_frame).and_then(|f| frame.checked_sub(f)),
                hit_input_wh_format = ?input.and_then(|p| p.hit_input),
                camera_age = ?input.and_then(|p| p.view_frame).and_then(|f| frame.checked_sub(f)),
                camera_path = input.map_or("sr", |p| p.camera_path),
                camera_sources = input.map_or(0, |p| p.camera_sources),
                opaque_status = input.map_or("", |p| p.opaque_status),
                via_snapshot = s.via_snapshot, via_primary_depth = s.via_primary_depth, camera_misses = ?s.camera_misses,
                via_current_primaries = s.via_current_primaries, via_current_material = s.via_current_material,
                age_gaps = ?s.age_gaps,
                material_age = ?input.and_then(|p| p.material_frame).and_then(|f| frame.checked_sub(f)),
                mirror_status = input.map_or("", |p| p.mirror_status),
                lens_applied = input.is_some_and(|p| p.lens_applied),
                packet_mode = super::candidate::enabled(), packet_eval = ?s.packet_eval,
                raster_applied=input.is_some_and(|p|p.raster_applied), raster_count=s.raster_count,
                current_mirror=input.is_some_and(|p|p.current_mirror), current_mirror_count=s.current_mirror_count,
                viewport_applied=input.is_some_and(|p|p.viewport.is_some() && p.lens_applied) && bound.world_to_view && bound.view_to_clip, viewport_count=s.viewport_count,
                hit_source = source, hit_bound = bound.hit, spec_mv_bound = bound.spec_mv,
                world_to_view = bound.world_to_view, view_to_clip = bound.view_to_clip,
                rr_with_hit = s.hit, rr_with_both_matrices = s.camera, rr_with_spec_mv = s.spec_mv,
                "PT RR: NGX evaluation succeeded"
            );
        }
        if config().hit {
            let t = s.latest;
            tracing::info!(
                path, frame, ?render, ?output, trace_observed = s.traces, rg16f_layouts = s.validated,
                shader = ?t.map(|x| x.shader), indirect = ?t.map(|x| x.indirect),
                candidate_size = ?t.and_then(|x| x.size),
                same_tick_grid = t.is_some_and(|x| x.matches(frame, render)),
                rr_missing_hit_with_grid = s.fresh_grid_without_hit,
                direct_hit_bound = false,
                "PT RR: trace candidate only, pixel coverage unknown"
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn pt_rr_controls_are_independent_and_strictly_opt_in() {
            assert_eq!(Config::parse(None, None), Config::default());
            assert!(!Config::parse(Some("true"), Some("0")).enabled());
            assert_eq!(Config::parse(Some("1"), None), Config { log: true, hit: false });
            assert_eq!(Config::parse(None, Some("1")), Config { log: false, hit: true });
        }

        #[test]
        fn pt_rr_xy_recover_only_conflicts_in_past_material_links() {
            let mut words = [0u32; 51];
            for b in [0,16,32] {
                for i in 0..4 { words[b + 5*i] = 1f32.to_bits(); }
            }
            let view = super::super::View::of_constants(&words).unwrap();
            let bound = super::super::gbuffer::Bound {
                packet: None,
                frame: 100, depth_resource: 7,
                slots: smallvec::smallvec![3,4,5], size: [1920,1088],
            };
            let surf = [7,8];
            let mut h = OpaqueHistory::default();
            h.material(Material { frame: 99, surface: surf, slots: [3,6] });
            h.material(Material { frame: 100, surface: surf, slots: [3,4] });
            h.record(100, OPAQUE, Some((surf,bound.size)), Some(view));
            h.proof.material(100, surf, [3,4,5]);
            h.proof.observe(100, surf, PRIMARY_A, Some(view), None);
            assert!(h.conflict);
            assert!(!h.can_recover_xy(100,view,&bound));
            h.proof.observe(100, surf, PRIMARY_B, Some(view), Some([3,5]));
            assert!(h.can_recover_xy(100, view, &bound));
            assert!(h.can_recover_xy(101, view, &bound));
            assert!(!h.can_recover_xy(102, view, &bound));
            assert!(!h.can_recover_xy(99, view, &bound));
            // The unrelated opaque fallback is still disabled by the conflict.
            assert_eq!(h.choose(100,100,bound.size,[3,4],7),Err("conflict"));
            for slot in 0..3 {
                let mut mismatch = bound.clone();
                mismatch.slots[slot] = 10;
                assert!(!h.can_recover_xy(100, view, &mismatch));
            }
            let mut mismatch = bound.clone();
            mismatch.depth_resource = 33;
            assert!(!h.can_recover_xy(100, view, &mismatch));
            mismatch = bound.clone();
            mismatch.size[0] = 1024;
            assert!(!h.can_recover_xy(100, view, &mismatch));
            let mut wrong = view;
            wrong.position[1] = 0.1;
            assert!(!h.can_recover_xy(100, wrong, &bound));
            let mut multiple = h;
            multiple.proof.observe(100,surf,PRIMARY_A,Some(wrong),None);
            assert!(!multiple.can_recover_xy(100, view, &bound));
            h.record(100, OPAQUE_2, Some((surf,bound.size)), Some(wrong));
            assert!(!h.can_recover_xy(100,view,&bound));
            let _ = h.at_gather();
            assert!(!h.can_recover_xy(100,view,&bound));
        }

        #[test]
        fn pt_rr_current_primary_pair_requires_identity_and_fresh_reads() {
            let mut words = [0u32; 51];
            for b in [0, 16, 32] {
                for i in 0..4 { words[b + 5 * i] = 1f32.to_bits(); }
            }
            let view = super::super::View::of_constants(&words).unwrap();
            let surface = [1, 2];
            let mut bound = super::super::gbuffer::Bound {
                packet: None,
                frame: 30, depth_resource: 1, slots: smallvec::smallvec![3, 4, 5], size: [1120, 624],
            };
            let mut h = OpaqueHistory::default();
            h.proof.observe(30, surface, PRIMARY_A, Some(view), None);
            assert!(h.proof.choose(31, &h, &bound, 4).is_none());
            h.proof.observe(31, surface, PRIMARY_B, Some(view), Some([3, 5]));
            assert_eq!(h.proof.choose(31, &h, &bound, 4), Some((view, 30, None)));
            assert!(h.proof.choose(32, &h, &bound, 4).is_none());
            bound.depth_resource = 9;
            assert!(h.proof.choose(31, &h, &bound, 4).is_none());
            bound.depth_resource = 1;
            bound.frame = 29;
            assert!(h.proof.choose(31, &h, &bound, 4).is_none());
            h.record(30, OPAQUE_STATS, Some((surface, bound.size)), Some(view));
            assert!(h.proof.choose(31, &h, &bound, 4).is_none());
            h.proof.material(31, surface, [3,4,5]);
            assert_eq!(h.proof.choose(31, &h, &bound, 4), Some((view, 30, Some(31))));
            assert!(h.proof.choose(31, &h, &bound, 1).is_none());
            for slot in 0..3 {
                let mut changed = bound.clone();
                changed.slots[slot] = 19;
                assert!(h.proof.choose(31, &h, &changed, 4).is_none());
            }
            let mut conflict = h;
            let mut changed = view;
            changed.position[0] = 2.0;
            conflict.proof.observe(31, surface, PRIMARY_A, Some(changed), None);
            assert!(conflict.proof.choose(31, &conflict, &bound, 4).is_none());
            let snapshot = h.at_gather();
            assert!(snapshot.proof.choose(31, &snapshot, &bound, 4).is_some());
            assert!(h.proof.choose(31, &h, &bound, 4).is_none());
            h.proof = snapshot.proof;
            h.reset(Some(30));
            assert!(h.proof.choose(31, &h, &bound, 4).is_none());
        }

        #[test]
        fn pt_rr_gather_splits_independent_opaque_passes_with_one_present_number() {
            let mut words = [0u32; 51];
            for block in [0, 16, 32] {
                for i in 0..4 {
                    words[block + i * 5] = 1f32.to_bits();
                }
            }
            let a = super::super::View::of_constants(&words).unwrap();
            words[48] = 42.0f32.to_bits();
            let b = super::super::View::of_constants(&words).unwrap();
            let size = [1120, 624];
            let slots = [3, 4];
            let mut h = OpaqueHistory::default();
            h.material(Material { frame: 77, surface: [1, 2], slots });
            h.record(77, OPAQUE_STATS, Some(([1, 2], size)), Some(a));
            let mut ambiguous = h;
            let one = h.at_gather();
            h.record(77, OPAQUE_STATS, Some(([1, 5], size)), Some(b));
            h.material(Material { frame: 77, surface: [1, 5], slots });
            let two = h.at_gather();
            assert_eq!(one.choose(77, 77, size, slots, 1), Ok((a, "matched")));
            assert_eq!(two.choose(77, 77, size, slots, 1), Ok((b, "matched")));
            ambiguous.record(77, OPAQUE_STATS, Some(([1, 5], size)), Some(b));
            assert_eq!(ambiguous.at_gather().choose(77, 77, size, slots, 1), Err("conflict"));
        }

        #[test]
        fn pt_rr_material_snapshot_respects_camera_age_and_depth() {
            let mut words = [0u32; 51];
            for block in [0, 16, 32] {
                for i in 0..4 {
                    words[block + i * 5] = 1f32.to_bits();
                }
            }
            let v = super::super::View::of_constants(&words).unwrap();
            let render = [1120, 624];
            let surface = [1, 2];
            let slots = [3, 4];
            let pair = Some((surface, render));
            let mut h = OpaqueHistory::default();
            h.material(Material { frame: 70, surface, slots });
            h.record(71, OPAQUE_STATS, pair, Some(v));
            for _ in 0..4 {
                h.material(Material { frame: 72, surface: [1, 5], slots });
            }
            assert_eq!(h.choose(72, 72, render, slots, 1), Ok((v, "snapshot")));
            assert_eq!(h.choose(72, 72, render, [4, 3], 1), Err("gbuffer"));
            assert_eq!(h.choose(73, 72, render, slots, 1), Err("age"));
            h.reset(Some(71));
            assert_eq!(h.choose(72, 72, render, slots, 1), Err("material"));
            h.primary = Some(PrimaryLink {frame: 71, surface, base: 3, view: v});
            assert_eq!(h.choose(72, 72, render, slots, 1), Ok((v, "primary_depth")));
            assert_eq!(h.choose(72, 72, render, slots, 8), Err("material"));
            assert_eq!(h.choose(72, 72, render, [4,3], 1), Err("material"));
            h.primary.as_mut().unwrap().view.position[0] = 5.0;
            assert_eq!(h.choose(72, 72, render, slots, 1), Err("material"));
            h.reset(None);
            assert!(h.linked.is_none() && h.primary.is_none());
        }

        #[test]
        fn pt_rr_native_opaque_joins_across_one_present_only() {
            let mut words = [0u32; 51];
            for block in [0, 16, 32] {
                for i in 0..4 {
                    words[block + i * 5] = 1f32.to_bits();
                }
            }
            let view = super::super::View::of_constants(&words);
            assert!(view.is_some());
            let render = [1120, 624];
            let slots = [3, 4];
            let surface = [1, 2];
            let pair = Some((surface, render));
            let mut native = OpaqueHistory::default();
            assert_eq!(native.select(8, 8, render, slots), Err("absent"));
            native.record(8, OPAQUE_STATS, pair, view);
            assert_eq!(native.select(8, 8, render, slots), Err("material"));
            native.material(Material { frame: 8, surface, slots });
            assert_eq!(native.select(8, 8, render, slots).ok(), view);
            native.material(Material { frame: 9, surface: [1, 5], slots });
            assert_eq!(native.select(9, 8, render, slots).ok(), view);
            assert_eq!(native.select(9, 9, render, slots).ok(), view);
            assert_eq!(native.select(9, 7, render, slots), Err("age"));
            assert_eq!(native.select(9, 9, [560, 312], slots), Err("grid"));
            assert_eq!(native.select(9, 9, render, [4, 3]), Err("gbuffer"));
            assert_eq!(native.select(10, 10, render, slots), Err("age"));
            assert_eq!(native.select(7, 7, render, slots), Err("age"));
            native.record(8, OPAQUE, Some(([1, 5], render)), view);
            assert_eq!(native.select(9, 8, render, slots), Err("conflict"));
            native.record(9, OPAQUE_2, Some(([1, 5], render)), view);
            native.reset(Some(9));
            assert_eq!(native.select(9, 9, render, slots).ok(), view);
            native.record(10, OPAQUE_STATS, None, view);
            assert_eq!(native.select(10, 10, render, slots), Err("layout"));
            native.record(11, OPAQUE_STATS, pair, None);
            assert_eq!(native.select(11, 11, render, slots), Err("invalid_view"));
            native.reset(None);
            assert_eq!(native.select(11, 11, render, slots), Err("absent"));
        }

        #[test]
        fn pt_rr_camera_pairs_only_current_matching_materials() {
            let mut words = [0u32; 51];
            for block in [0, 16, 32] {
                for i in 0..4 {
                    words[block + i * 5] = 1f32.to_bits();
                }
            }
            let mut c = CameraFrame {
                frame: 8, surface: Some([1, 2]), gbuffer: Some([3, 4]),
                view: super::super::View::of_constants(&words), sources: PRIMARY_A | TRACE,
                ..Default::default()
            };
            for size in [[1120, 624], [560, 312]] {
                c.trace_size = Some(size);
                assert!(c.select(8, 8, [1120, 624], [3, 4]).is_ok());
            }
            assert_eq!(c.select(9, 8, [1120, 624], [3, 4]), Err("tick"));
            assert_eq!(c.select(8, 7, [1120, 624], [3, 4]), Err("tick"));
            assert_eq!(c.select(8, 8, [1120, 624], [4, 3]), Err("gbuffer"));
            assert_eq!(c.select(8, 8, [1920, 1080], [3, 4]), Err("grid"));
            c.sources = TRACE;
            assert_eq!(c.select(8, 8, [1120, 624], [3, 4]), Err("unpaired"));
            c.sources = PRIMARY_A | PRIMARY_B;
            c.trace_size = None;
            assert!(c.select(8, 8, [1120, 624], [3, 4]).is_ok());
            assert!(!c.observe(8, [1, 5]));
            assert_eq!(c.select(8, 8, [1120, 624], [3, 4]), Err("conflict"));
            assert!(c.observe(9, [1, 5]));
            assert!(c.view.is_none() && c.gbuffer.is_none() && c.sources == 0);
            assert!(!c.observe(8, [1, 2]));
        }

        #[test]
        fn pt_rr_success_counts_exclude_sr_and_partial_camera_data() {
            let render = [1712, 960];
            let rr = Submitted { frame: 7, world_to_view: true, ..Default::default() };
            let mut stats = Stats::default();
            assert!(stats.count(render, None));
            assert!(stats.count(render, Some(rr)));
            assert!(!stats.count(render, None));
            for i in 2..=241 {
                assert_eq!(stats.count(render, Some(rr)), i == 240);
            }
            assert_eq!((stats.rr, stats.sr, stats.camera, stats.hit), (241, 2, 0, 0));
            let full = Submitted { hit: true, view_to_clip: true, ..rr };
            stats.count(render, Some(full));
            assert_eq!((stats.camera, stats.hit), (1, 1));
        }

        #[test]
        fn pt_rr_matching_trace_is_never_counted_as_bound() {
            let render = [1712, 960];
            let trace = Trace { frame: 4, shader: "test", indirect: true, size: Some([856, 480]) };
            let mut stats = Stats { latest: Some(trace), ..Default::default() };
            for frame in [3, 4, 5] {
                stats.count(render, Some(Submitted { frame, ..Default::default() }));
            }
            stats.count(render, Some(Submitted { frame: 4, spec_mv: true, ..Default::default() }));
            stats.count([1920, 1080], Some(Submitted { frame: 4, ..Default::default() }));
            assert_eq!((stats.fresh_grid_without_hit, stats.hit, stats.spec_mv), (1, 0, 1));
            assert!(!Trace { size: None, ..trace }.matches(4, render));
        }
    }
}

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::HostList;

pub const BUILT_IN: &str = "pass:29/28/28/28/34/28,albedo:0,specular:2f0sq,normals:1oct24,roughness:1gloss";

const FFX_HDR: u32 = 1 << 0;
const GIVE_UP_AFTER: u64 = 30;

// Tequila 94e3ef8 lets fades reuse guides for up to 600 frames. These
// caches hold title addresses, not resource identities. Allow a tighter
// window but never extend the existing four-frame lifetime.
const MAX_FRESH_FRAMES: u64 = 4;

fn guide_age_limit(value: &str) -> u64 {
    value.trim().parse::<u64>().unwrap_or(MAX_FRESH_FRAMES).clamp(1, MAX_FRESH_FRAMES)
}

fn fresh_frames() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| guide_age_limit(&std::env::var("LARP_RR_FRESH_FRAMES").unwrap_or_default()))
}

/// Override from `settings.rs`: 0 = unset (use env), 1 = off, 2 = on.
static ASKED_OVERRIDE: AtomicU8 = AtomicU8::new(0);
static GIVEN_UP: AtomicBool = AtomicBool::new(false);
static FAILED_IN_A_ROW: AtomicU64 = AtomicU64::new(0);
static USED: AtomicU64 = AtomicU64::new(0);
static FELL_BACK: AtomicU64 = AtomicU64::new(0);
static LAST_TAKEN: AtomicU8 = AtomicU8::new(0);
static SWITCHES: AtomicU64 = AtomicU64::new(0);
static HIT: Mutex<Option<(usize, u64)>> = Mutex::new(None);
static VIEW: Mutex<Option<(View, u64, Option<candidate::Stock>)>> = Mutex::new(None);
static TRACE_VIEW: Mutex<Option<(View, u64, Option<candidate::Stock>)>> = Mutex::new(None);

fn env_flag(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    let t = v.trim();
    if t.eq_ignore_ascii_case("1") || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("0") || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

pub fn ask(on: Option<bool>) {
    let code = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    ASKED_OVERRIDE.store(code, Relaxed);
    if !asked() {
        release_guides();
    }
}

pub fn asked() -> bool {
    match ASKED_OVERRIDE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ENV: OnceLock<bool> = OnceLock::new();
            *ENV.get_or_init(|| env_flag("LARP_RR").or_else(|| env_flag("DARNER_RR")).unwrap_or(false))
        }
    }
}

pub(crate) fn ready() -> bool {
    asked() && crate::dlss::rr_available() && !GIVEN_UP.load(Relaxed)
}

/// Raw lighting needs an actual successful Ray Reconstruction evaluation.
pub fn active_for_lighting() -> bool {
    ready() && LAST_TAKEN.load(Relaxed) == 2
}

pub fn status() -> String {
    if !crate::dlss::rr_available() {
        return "Unavailable (NGX SuperSamplingDenoising missing; check bin/dlss/nvngx_dlssd.dll).".to_owned();
    }
    if GIVEN_UP.load(Relaxed) {
        return "Fell back to DLSS SR after driver refusals.".to_owned();
    }
    if !asked() {
        return "Off (DLSS Super Resolution active).".to_owned();
    }
    let used = USED.load(Relaxed);
    let fell = FELL_BACK.load(Relaxed);
    if used > 0 {
        format!("Active ({used} upscalings, {fell} SR fallbacks).")
    } else {
        "On (waiting for G-buffer pass).".to_owned()
    }
}

pub(crate) fn preset() -> u32 {
    static PRESET: OnceLock<u32> = OnceLock::new();
    *PRESET.get_or_init(|| {
        let raw = std::env::var("LARP_RR_PRESET").unwrap_or_default();
        match raw.trim().to_ascii_lowercase().as_str() {
            "default" => 0,
            "a" => 1,
            "b" => 2,
            "c" => 3,
            "d" => 4,
            "e" => 5,
            "f" => 6,
            "g" => 7,
            "j" => 10,
            "k" => 11,
            "l" => 12,
            "m" => 13,
            _ => 6,
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Roughness {
    Packed,
    Slot(usize),
    Gloss(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Normals {
    Plain,
    Oct24,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Specular {
    Albedo,
    F0,
    F0Squared,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Map {
    pub pass: Vec<u32>,
    pub albedo: usize,
    pub specular: usize,
    pub specular_kind: Specular,
    pub normals: usize,
    pub normals_kind: Normals,
    pub roughness: Roughness,
    pub specular_motion: Option<usize>,
}

fn slot_and_suffix(key: &str, value: &str) -> Result<(usize, String), String> {
    let digits = value.chars().take_while(char::is_ascii_digit).count();
    let slot = value[..digits].parse::<usize>().map_err(|_| format!("{key}: `{value}` is not a slot number"))?;
    Ok((slot, value[digits..].trim().to_ascii_lowercase()))
}

impl Map {
    pub(crate) fn parse(spec: &str) -> Result<Map, String> {
        let mut pass = None;
        let (mut albedo, mut specular, mut normals, mut roughness, mut specular_motion) = (None, None, None, None, None);
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once(':').ok_or_else(|| format!("`{part}` is not key:value"))?;
            let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
            let plain = |v: &str| match slot_and_suffix(&key, v)? {
                (n, s) if s.is_empty() => Ok(n),
                (_, s) => Err(format!("{key}: `{s}` after the slot means nothing here")),
            };
            match key.as_str() {
                "pass" => {
                    let formats = value
                        .split('/')
                        .map(|f| match f.trim() {
                            "_" => Ok(0),
                            f => f.parse::<u32>().map_err(|_| format!("pass: `{f}` is not a format number")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    pass = Some(formats);
                }
                "albedo" => albedo = Some(plain(value)?),
                "specular" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Specular::Albedo,
                        "f0" => Specular::F0,
                        "f0sq" => Specular::F0Squared,
                        _ => return Err(format!("specular: `{s}` is not f0 or f0sq")),
                    };
                    specular = Some((n, kind));
                }
                "normals" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Normals::Plain,
                        "oct24" => Normals::Oct24,
                        _ => return Err(format!("normals: `{s}` is not oct24")),
                    };
                    normals = Some((n, kind));
                }
                "roughness" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    if !matches!(s.as_str(), "" | "a" | "gloss") {
                        return Err(format!("roughness: `{s}` is not a or gloss"));
                    }
                    roughness = Some((n, s));
                }
                "specmv" => specular_motion = Some(plain(value)?),
                _ => return Err(format!("unknown key `{key}`")),
            }
        }
        let missing = |name: &str| format!("no {name}");
        let pass = pass.ok_or_else(|| missing("pass"))?;
        let albedo = albedo.ok_or_else(|| missing("albedo"))?;
        let (specular, specular_kind) = specular.ok_or_else(|| missing("specular"))?;
        let (normals, normals_kind) = normals.ok_or_else(|| missing("normals"))?;
        let (rough_slot, how) = roughness.ok_or_else(|| missing("roughness"))?;
        let red_free = normals_kind == Normals::Oct24;
        let roughness = match (how.as_str(), rough_slot == normals) {
            ("a", true) if red_free => return Err(format!("roughness:{rough_slot}a conflicts with oct24 normals")),
            ("a", true) => Roughness::Packed,
            ("a", false) => return Err(format!("roughness:{rough_slot}a must match normals slot ({normals})")),
            (_, true) if !red_free => return Err(format!("roughness:{rough_slot} collides with plain normals")),
            ("gloss", _) => Roughness::Gloss(rough_slot),
            _ => Roughness::Slot(rough_slot),
        };
        let map = Map { pass, albedo, specular, specular_kind, normals, normals_kind, roughness, specular_motion };
        for (name, slot) in map.slots() {
            match map.pass.get(slot) {
                None => return Err(format!("{name}:{slot}: slot past pass length {}", map.pass.len())),
                Some(0) => return Err(format!("{name}:{slot}: null slot")),
                Some(_) => {}
            }
        }
        Ok(map)
    }

    fn slots(&self) -> impl Iterator<Item = (&'static str, usize)> {
        let roughness = match self.roughness {
            Roughness::Packed => None,
            Roughness::Slot(s) | Roughness::Gloss(s) => Some(("roughness", s)),
        };
        [("albedo", self.albedo), ("specular", self.specular), ("normals", self.normals)]
            .into_iter()
            .chain(roughness)
            .chain(self.specular_motion.map(|s| ("specmv", s)))
    }

    fn roughness_slot(&self) -> usize {
        match self.roughness {
            Roughness::Packed => self.normals,
            Roughness::Slot(s) | Roughness::Gloss(s) => s,
        }
    }

    pub(crate) fn converts(&self) -> bool {
        self.normals_kind != Normals::Plain
            || self.specular_kind != Specular::Albedo
            || matches!(self.roughness, Roughness::Gloss(_))
            || self.roughness_slot() == self.normals && self.roughness != Roughness::Packed
            || self.pass.get(self.albedo).is_some_and(|&f| srgb(f))
    }

    fn plain_normals_refused(&self, format: u32) -> Option<String> {
        (self.normals_kind == Normals::Plain && !matches!(format, 2 | 6 | 10))
            .then(|| format!("format {format} is not RGB16F, RGBA16F or RGBA32F"))
    }
}

fn map() -> Option<Result<&'static Map, &'static str>> {
    static MAP: OnceLock<Option<Result<Map, String>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let raw = std::env::var("LARP_RR_GBUFFER")
            .or_else(|_| std::env::var("DARNER_RR_GBUFFER"))
            .ok();
        let spec = raw.as_deref().unwrap_or(BUILT_IN).trim();
        if spec.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(Map::parse(spec))
        }
    })
    .as_ref()
    .map(|r| r.as_ref().map_err(String::as_str))
}

fn srgb(format: u32) -> bool {
    matches!(format, 29 | 72 | 75 | 78 | 91 | 93 | 99)
}

pub(crate) fn typeless(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 83 | 90 | 92 | 94 | 97)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View {
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_world: [[f32; 4]; 4],
    pub position: [f32; 3],
    pub scale: [f32; 2],
}

impl View {
    // The title reconstructs world = relative - CB0[12].xyz. The raw
    // position kept by View therefore has the opposite camera sign.
    // Leave camera joins, shader axes and guide conversion unchanged.
    fn submission_matrix(self, title_negative: bool) -> [[f32; 4]; 4] {
        let mut m = self.world_to_view;
        if title_negative {
            for t in &mut m[3][..3] {
                *t = -*t;
            }
        }
        m
    }

    pub(crate) fn ngx_world_to_view(self) -> [[f32; 4]; 4] {
        static USE_TITLE_NEGATIVE: OnceLock<bool> = OnceLock::new();
        let enabled = *USE_TITLE_NEGATIVE.get_or_init(|| {
            let enabled = pt::camera_enabled() && !translation_off()
                && crate::pt_config::get().ray_reconstruction.camera_sign.is_on();
            if enabled {
                tracing::info!("PT RR camera uses negative CB0 position for NGX translation");
            }
            enabled
        });
        self.submission_matrix(enabled)
    }

    pub(crate) fn of_constants(words: &[u32]) -> Option<View> {
        if words.len() < 51 {
            return None;
        }
        let w = |i: usize| f32::from_bits(words[i]);
        let block = |at: usize| -> [[f32; 4]; 4] { std::array::from_fn(|r| std::array::from_fn(|c| w(at + r * 4 + c))) };
        let (rotation, inverse) = (block(0), block(32));
        let dot = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let rotation_rows = (0..3).all(|i| {
            (0..3).all(|j| (dot(&rotation[i], &rotation[j]) - f32::from(u8::from(i == j))).abs() < 1e-3) && rotation[i][3] == 0.0
        });
        let no_translation = rotation[3] == [0.0, 0.0, 0.0, 1.0] && inverse[3] == [0.0, 0.0, 0.0, 1.0];
        let transposed = (0..3).all(|i| (0..3).all(|j| (rotation[i][j] - inverse[j][i]).abs() < 1e-4));
        let scale = [w(16), w(21)].map(|s| if s.is_finite() && s > 0.0 { s } else { 0.0 });
        if !(rotation_rows && no_translation && transposed) {
            return None;
        }
        let position = [w(48), w(49), w(50)];
        if !position.iter().all(|p| p.is_finite()) {
            return None;
        }
        let mut world_to_view = rotation;
        // Row-vector convention (`v_row * M`): row 3 holds `-pos * R` so `[pos, 1] * WTV == [0, 0, 0, 1]`.
        for j in 0..3 {
            world_to_view[3][j] = -(position[0] * rotation[0][j] + position[1] * rotation[1][j] + position[2] * rotation[2][j]);
        }
        world_to_view[3][3] = 1.0;
        Some(View { world_to_view, view_to_world: inverse, position, scale })
    }
}

pub(crate) fn note_view(words: &[u32], serial:u64, pair:Option<[usize;2]>) {
    if let Some(view) = View::of_constants(words) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(forward = ?view.view_to_world[2], position = ?view.position, "Ray Reconstruction: captured camera view");
        }
        let stamp=crate::queue::presented()+1;
        if rays::enabled() { rays::remember(view,stamp,words); }
        let proof=candidate::temporal(serial,stamp,words,pair);
        guide_audit::note("camera",stamp,serial,u64::from(proof.is_some()));
        *VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some((view, stamp, proof));
    }
}

pub(crate) fn note_trace_view(words: &[u32], serial: u64, pair: Option<[usize; 2]>) {
    if let Some(view) = View::of_constants(words) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(forward = ?view.view_to_world[2], position = ?view.position, "Ray Reconstruction: captured reflection trace camera view");
        }
        let stamp = crate::queue::presented() + 1;
        let proof = candidate::trace_stock(serial, stamp, words, pair);
        *TRACE_VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some((view, stamp, proof));
    }
}

pub(crate) fn note_hit_distance(resource: usize) {
    *HIT.lock().unwrap_or_else(|e| e.into_inner()) = Some((resource, crate::queue::presented() + 1));
}

/// Whether `LARP_RR_<name>` (or `DARNER_RR_<name>`) turns a part of the
/// guides off: read once, as the environment is the launch's.
fn turned_off(cell: &OnceLock<bool>, larp: &str, darner: Option<&str>) -> bool {
    *cell.get_or_init(|| env_flag(larp).or_else(|| darner.and_then(env_flag)) == Some(false))
}

fn camera_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_CAMERA", None)
}

fn translation_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_TRANSLATION", None)
}

fn hit_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_HIT", Some("DARNER_RR_HIT"))
}

fn read_view(
    slot: &Mutex<Option<(View, u64, Option<candidate::Stock>)>>,
    fresh: &std::ops::RangeInclusive<u64>,
) -> Option<(View, u64, Option<candidate::Stock>)> {
    if camera_off() {
        return None;
    }
    let (mut v, frame, proof) = slot.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    if !fresh.contains(&frame) {
        return None;
    }
    if translation_off() {
        v.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
    }
    Some((v, frame, proof))
}

fn view(fresh: &std::ops::RangeInclusive<u64>) -> Option<(View, u64, Option<candidate::Stock>)> {
    read_view(&VIEW, fresh)
}

fn trace_view(fresh: &std::ops::RangeInclusive<u64>) -> Option<(View, u64, Option<candidate::Stock>)> {
    read_view(&TRACE_VIEW, fresh)
}

// Both SR and RR call took() on success. This survives the periodic reset
// of the DLSS diagnostics counters, including during a G-buffer probe.
fn has_evaluated() -> bool {
    LAST_TAKEN.load(Relaxed) != 0
}

pub(crate) fn switching(by_rr: bool) -> bool {
    let want = if by_rr { 2 } else { 1 };
    let last = LAST_TAKEN.load(Relaxed);
    last != 0 && last != want
}

pub(crate) fn took(by_rr: bool) {
    let want = if by_rr { 2 } else { 1 };
    let before = LAST_TAKEN.swap(want, Relaxed);
    if before != 0 && before != want {
        let switches = SWITCHES.fetch_add(1, Relaxed) + 1;
        if switches <= 10 || switches.is_multiple_of(100) {
            tracing::info!(switches, to = if by_rr { "Ray Reconstruction" } else { "DLSS SR" }, "DLSS: switched denoiser");
        }
    }
}

pub(crate) fn eval_succeeded() {
    FAILED_IN_A_ROW.store(0, Relaxed);
    USED.fetch_add(1, Relaxed);
}

pub(crate) fn creation_failed() {
    let _ = fallback("NGX could not create the Ray Reconstruction feature");
}

// The dispatch reset arrives after this frame's bindings. Keep them on
// a camera cut, but discard every address before a target rebuild.
pub(crate) fn reset_guides(keep_frame: Option<u64>) {
    candidate::reset();
    gbuffer::reset(keep_frame);
    auto::reset(keep_frame);
    if pt::camera_enabled() {
        pt::reset_camera(keep_frame);
    }
    if pt::config().hit {
        pt::reset(keep_frame);
    }
    let _ = HIT.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame)| Some(*frame) != keep_frame);
    let _ = VIEW.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame, _)| Some(*frame) != keep_frame);
    let _ = TRACE_VIEW.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame, _)| Some(*frame) != keep_frame);
}

pub(crate) fn release_guides() {
    reset_guides(None);
    convert::release_targets();
}

pub(crate) fn eval_failed(code: u32) {
    let _ = fallback(&format!("NGX EvaluateFeature refused Ray Reconstruction ({code:#x})"));
    if FAILED_IN_A_ROW.fetch_add(1, Relaxed) + 1 >= GIVE_UP_AFTER && !GIVEN_UP.swap(true, Relaxed) {
        tracing::warn!("Ray Reconstruction: {GIVE_UP_AFTER} consecutive NGX refusals; falling back to DLSS SR for this run");
    }
}

pub(crate) struct Guides {
    pub albedo: ID3D12Resource,
    pub specular: ID3D12Resource,
    pub normals: ID3D12Resource,
    pub roughness: Option<ID3D12Resource>,
    pub hit: Option<ID3D12Resource>,
    pub reactive: Option<ID3D12Resource>,
    pub specular_mv: Option<ID3D12Resource>,
    pub packed: bool,
    pub converted: bool,
    pub view: Option<View>,
    pub pt: pt::Observation,
    _held: Vec<crate::resource::Held>,
}

fn fallback(why: &str) -> Option<Guides> {
    FELL_BACK.fetch_add(1, Relaxed);
    static LAST: Mutex<String> = Mutex::new(String::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        tracing::warn!(
            used = USED.load(Relaxed),
            fell_back = FELL_BACK.load(Relaxed),
            "Ray Reconstruction: {why}; DLSS SR upscales this frame"
        );
        why.clone_into(&mut last);
    }
    None
}

fn prepared_texture(
    list: &HostList,
    resource: usize,
    name: &str,
    held: &mut Vec<crate::resource::Held>,
    least: [u32; 2],
) -> Result<ID3D12Resource, String> {
    let Some(pinned) = crate::resource::held_texture(resource) else {
        return Err(format!("{name}: texture released"));
    };
    let this = pinned.get();
    held.push(pinned);
    let Some(tex) = crate::dlss::input_resource(list, this) else {
        return Err(format!("{name}: no host copy"));
    };
    // SAFETY: live D3D12 resource.
    let desc = unsafe { tex.GetDesc() };
    if desc.Width < u64::from(least[0]) || desc.Height < least[1] {
        return Err(format!("{name} is {}x{}, smaller than render {}x{}", desc.Width, desc.Height, least[0], least[1]));
    }
    list.keep(tex);
    Ok(tex.clone())
}

pub(crate) fn gather(
    list: &HostList,
    pending: Option<candidate::Pending>,
    viewport: Option<viewport::Current>,
    render: [u32; 2],
    title_depth: usize,
    flags: u32,
    color: Option<&ID3D12Resource>,
) -> Option<Guides> {
    if !ready() {
        return None;
    }
    let map = match map() {
        None => return fallback("LARP_RR_GBUFFER=none disables G-buffer detection"),
        Some(Err(why)) => return fallback(&format!("LARP_RR_GBUFFER invalid: {why}")),
        Some(Ok(map)) => map,
    };
    if flags & FFX_HDR == 0 {
        return fallback("colour input is not HDR");
    }
    let now = crate::queue::presented() + 1;
    if guide_audit::enabled() {
        guide_audit::note("gather",now,pending.as_ref().map_or(0,candidate::Pending::serial),0);
    }
    let bound = if let Some(bound) = gbuffer::latest_for(render, title_depth) {
        bound
    } else if let Some(other) = gbuffer::latest() {
        return fallback(&format!(
            "G-buffer size {}x{} != render {}x{}",
            other.size[0], other.size[1], render[0], render[1]
        ));
    } else {
        guide_audit::note("no_om",now,0,0);
        return fallback(&format!("G-buffer {} not yet seen", gbuffer::pass_key(&map.pass)));
    };
    let limit = fresh_frames();
    let fresh = now.saturating_sub(limit)..=now;
    if !fresh.contains(&bound.frame) {
        return fallback(&format!("G-buffer {} not bound in the last {limit} frames", gbuffer::pass_key(&map.pass)));
    }
    let mut held = Vec::new();
    let mut hit_tex = None;
    let trace_primary = mirror::primary() && map.specular_motion.is_none()
        && Map::parse(BUILT_IN).as_ref().ok() == Some(map);
    let mut pt = pt::Observation { frame: now, bound: bound.frame, ..Default::default() };
    guide_audit::note("om_chosen",bound.frame,0,now);
    if trace_primary { pt.viewport = viewport; }
    if !hit_off() {
        let noted = *HIT.lock().unwrap_or_else(|e| e.into_inner());
        pt.hit_frame = noted.map(|(_, frame)| frame);
        if !trace_primary && !auto::apply() && let Some((res, frame)) = noted
            && fresh.contains(&frame)
            && let Ok(tex) = prepared_texture(list, res, "specular hit distance", &mut held, [1, 1])
        {
            // SAFETY: prepared_texture holds the input across the dispatch.
            let desc = unsafe { tex.GetDesc() };
            pt.hit_input = Some((desc.Width, desc.Height, desc.Format.0));
            if matches!(desc.Format.0, 41 | 54) {
                hit_tex = Some(tex);
            }
        }
    }
    let mut slot_tex = |slot: usize, name: &str| -> Result<ID3D12Resource, String> {
        let &addr = bound.slots.get(slot).ok_or_else(|| format!("{name}: slot {slot} missing"))?;
        prepared_texture(list, addr, name, &mut held, render)
    };
    let selected = view(&fresh).or_else(|| trace_view(&fresh));
    let stock = selected.as_ref().map(|(v,f,_)|(*v,*f));
    pt.camera_path = if stock.is_some() { "temporal" } else { "none" };
    if trace_primary && let Some((v,_)) = stock {
        pt::take_mirror_pair(&mut pt, v, &bound);
        if let Some((_,f,anchor))=selected && pt.xy_source!="opaque_conflict" {
            if candidate::prefix::enabled() {
                pt.prefix=candidate::prefix::observe(pending.as_ref(),anchor.as_ref(),now,(v,f),&bound);
            }
            pt.packet=candidate::freeze(pending,anchor,now,(v,f),&bound);
        }
    }
    let view = stock.or_else(|| pt::fallback_camera(now, &bound, render, &mut pt)).map(|(v, frame)| {
        pt.view_frame = Some(frame);
        v
    });
    if map.converts() {
        let mut cache: Vec<(usize, ID3D12Resource)> = Vec::new();
        let mut get_slot = |slot: usize, name: &str| -> Result<ID3D12Resource, String> {
            if let Some((_, t)) = cache.iter().find(|(s, _)| *s == slot) {
                return Ok(t.clone());
            }
            let t = slot_tex(slot, name)?;
            cache.push((slot, t.clone()));
            Ok(t)
        };
        let albedo_in = match get_slot(map.albedo, "albedo") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let normals_in = match get_slot(map.normals, "normals") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let rough_in = match get_slot(map.roughness_slot(), "roughness") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let specular_in = match get_slot(map.specular, "specular") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let inputs = [
            convert::Input { texture: &albedo_in, view_format: map.pass[map.albedo] },
            convert::Input { texture: &normals_in, view_format: map.pass[map.normals] },
            convert::Input { texture: &rough_in, view_format: map.pass[map.roughness_slot()] },
            convert::Input { texture: &specular_in, view_format: map.pass[map.specular] },
        ];
        if let Some(why) = map.plain_normals_refused(convert::view_format(&inputs[1]).0 as u32) {
            return fallback(&format!("normals: {why}"));
        }
        let specular_mv = map
            .specular_motion
            .and_then(|slot| slot_tex(slot, "specular motion vectors").ok())
            .filter(|t| matches!(unsafe { t.GetDesc() }.Format.0, 16 | 34));
        if auto::enabled() && specular_mv.is_none() && Map::parse(BUILT_IN).as_ref().ok()==Some(map) {
            let source=*HIT.lock().unwrap_or_else(|e|e.into_inner());
            match auto::take(now,&bound,stock,source) {
                Ok(stamp) if auto::apply() || hit_tex.is_some() => {
                    pt.auto_stamp=stamp;
                    pt.auto_status="joined";
                    if auto::apply() {pt.hit_input=Some((u64::from(render[0]),render[1],10));}
                }
                Ok(_) => pt.auto_status="no_r32",
                Err(why) => pt.auto_status=why,
            }
        }
        if trace_primary && guard_enabled() {
            use windows::core::Interface;
            pt.targets = bound.packet.as_ref().filter(|om| {
                normals_in.as_raw() == rough_in.as_raw()
                    && om.sources(&bound,[&albedo_in,&normals_in,&specular_in])
            }).cloned();
        }
        let brdf_view = pt.viewport.map(|v|v.for_brdf()).or(view);
        let made = match convert::record(list, render, convert::Kinds::of(map), &inputs, hit_tex.as_ref(), color, brdf_view, &mut pt.auto_stamp) {
            Ok(m) => m,
            Err(why) => return fallback(&why),
        };
        // The hit distance and reactive mask are made only where their input is.
        let convert::Outputs { albedo, specular, normals, hit, reactive } = made;
        return Some(Guides {
            albedo,
            specular,
            normals,
            roughness: None,
            hit,
            reactive,
            specular_mv,
            packed: true,
            converted: true,
            view,
            pt,
            _held: held,
        });
    }
    let albedo = match slot_tex(map.albedo, "albedo") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let specular = match slot_tex(map.specular, "specular") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let normals = match slot_tex(map.normals, "normals") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let roughness = match map.roughness {
        Roughness::Packed => None,
        Roughness::Slot(s) | Roughness::Gloss(s) => match slot_tex(s, "roughness") {
            Ok(t) => Some(t),
            Err(why) => return fallback(&why),
        },
    };
    let specular_mv = map.specular_motion.and_then(|s| slot_tex(s, "specular motion vectors").ok());
    let hit = hit_tex.filter(|t| {
        // SAFETY: live texture.
        let desc = unsafe { t.GetDesc() };
        desc.Width >= u64::from(render[0]) && desc.Height >= render[1]
    });
    Some(Guides {
        albedo,
        specular,
        normals,
        roughness,
        hit,
        reactive: None,
        specular_mv,
        packed: map.roughness == Roughness::Packed,
        converted: false,
        view,
        pt,
        _held: held,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fade_override_can_only_shorten_the_guide_lifetime() {
        for value in ["", "invalid", "-1", "4", "30", "600"] {
            assert_eq!(guide_age_limit(value), 4);
        }
        assert_eq!(guide_age_limit(" 2 "), 2);
        assert_eq!(guide_age_limit("0"), 1);
    }

    #[test]
    fn built_in_map_matches_default_gbuffer() {
        let map = Map::parse(BUILT_IN).unwrap();
        assert_eq!(map.pass, vec![29, 28, 28, 28, 34, 28]);
        assert_eq!((map.albedo, map.specular, map.normals), (0, 2, 1));
        assert_eq!((map.normals_kind, map.specular_kind, map.roughness), (Normals::Oct24, Specular::F0Squared, Roughness::Gloss(1)));
        assert!(map.converts());
        assert_eq!(map.roughness_slot(), 1);
    }

    #[test]
    fn invalid_mapped_slots_are_rejected_including_optional_inputs() {
        for (suffix, expected) in [
            ("roughness:1", "roughness:1: null slot"),
            ("roughness:3gloss", "roughness:3: slot past pass length 3"),
            ("roughness:0a,specmv:1", "specmv:1: null slot"),
            ("roughness:0a,specmv:3", "specmv:3: slot past pass length 3"),
        ] {
            let spec = format!("pass:10/_/28,albedo:2,specular:2,normals:0,{suffix}");
            assert_eq!(Map::parse(&spec).unwrap_err(), expected);
        }
    }

    #[test]
    fn switching_triggers_reset_only_when_changing_mode() {
        LAST_TAKEN.store(0, Relaxed);
        assert!(!has_evaluated());
        assert!(!switching(true) && !switching(false));
        took(false);
        assert!(has_evaluated());
        assert!(!switching(false));
        assert!(switching(true));
        took(true);
        assert!(has_evaluated());
        assert!(!switching(true));
        assert!(switching(false));
        LAST_TAKEN.store(0, Relaxed);
    }

    #[test]
    fn default_rr_preset_is_f() {
        assert_eq!(preset(), 6);
    }

    #[test]
    fn title_negative_position_reprojects_relative_points_into_view() {
        let r = [[0.0f32, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let mut w = [0u32; 51];
        for i in 0..3 {
            for j in 0..3 {
                w[4 * i + j] = r[i][j].to_bits();
                w[32 + 4 * j + i] = r[i][j].to_bits();
            }
        }
        for i in [15, 16, 21, 47] {
            w[i] = 1.0f32.to_bits();
        }
        let raw = [12.5f32, -34.25, 7.75];
        for (i, v) in raw.iter().enumerate() {
            w[48 + i] = v.to_bits();
        }
        let v = View::of_constants(&w).unwrap();
        assert_eq!(v.submission_matrix(false), v.world_to_view);
        let m = v.submission_matrix(true);
        for rel in [[0.0f32; 3], [2.0, -1.0, -6.5]] {
            let world = std::array::from_fn::<_, 3, _>(|i| rel[i] - raw[i]);
            for j in 0..3 {
                let wanted = (0..3).map(|i| rel[i] * r[i][j]).sum::<f32>();
                let actual = m[3][j] + (0..3).map(|i| world[i] * m[i][j]).sum::<f32>();
                assert!((actual - wanted).abs() < 1e-5);
            }
        }
        assert_eq!(m[3][3], 1.0);
        assert_eq!(&m[..3], &v.world_to_view[..3]);
    }

    #[test]
    fn view_world_to_view_maps_camera_position_to_origin() {
        // 90-deg yaw rotation around Z: view_to_world rows, world_to_view = transpose.
        let r = [
            [0.0f32, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inv = [
            [0.0f32, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let pos = [12.5f32, -34.25, 7.75];
        let mut words = vec![0u32; 51];
        for row in 0..4 {
            for col in 0..4 {
                words[row * 4 + col] = r[row][col].to_bits();
                words[32 + row * 4 + col] = inv[row][col].to_bits();
            }
        }
        words[16] = 1.0f32.to_bits();
        words[21] = 1.0f32.to_bits();
        words[48] = pos[0].to_bits();
        words[49] = pos[1].to_bits();
        words[50] = pos[2].to_bits();

        let view = View::of_constants(&words).expect("valid camera constants");
        let p = [pos[0], pos[1], pos[2], 1.0f32];
        let mut transformed = [0.0f32; 4];
        for j in 0..4 {
            transformed[j] = (0..4).map(|i| p[i] * view.world_to_view[i][j]).sum();
        }
        for (actual, expected) in transformed.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
            assert!((actual - expected).abs() < 1e-5, "got {transformed:?}");
        }
    }

    #[test]
    fn temporal_layout_maps_all_six_hashes() {
        assert_eq!(crate::draw::temporal_layout("71883e40620a567a"), Some((152, 11)));
        for h in ["4031c6c05fa7ec48", "81c535cf85fd9fd5", "3c9d23fa83d63d43"] {
            assert_eq!(crate::draw::temporal_layout(h), Some((144, 12)), "{h}");
        }
        for h in ["6547aeeef562cc81", "0ffd3b911e35e7d0"] {
            assert_eq!(crate::draw::temporal_layout(h), Some((160, 12)), "{h}");
        }
        assert_eq!(crate::draw::temporal_layout("6d7fe7745ab9c6d8"), None);
        assert_eq!(crate::draw::temporal_layout("0000000000000000"), None);
    }

    #[test]
    fn trace_view_falls_back_when_view_absent_and_yields_when_present() {
        let make_words = |pos: [f32; 3]| {
            let mut w = [0u32; 51];
            for i in 0..4 {
                w[i * 4 + i] = 1.0f32.to_bits();
                w[32 + i * 4 + i] = 1.0f32.to_bits();
            }
            w[16] = 1.0f32.to_bits();
            w[21] = 1.0f32.to_bits();
            for (i, p) in pos.iter().enumerate() {
                w[48 + i] = p.to_bits();
            }
            w
        };
        let trace_words = make_words([1.0, 2.0, 3.0]);
        let temp_words = make_words([4.0, 5.0, 6.0]);
        let trace_v = View::of_constants(&trace_words).unwrap();
        let temp_v = View::of_constants(&temp_words).unwrap();

        reset_guides(None);
        let fresh = 0..=u64::MAX;
        assert!(view(&fresh).or_else(|| trace_view(&fresh)).is_none());

        note_trace_view(&trace_words, 0, None);
        let selected = view(&fresh).or_else(|| trace_view(&fresh)).expect("falls back to TRACE_VIEW");
        assert_eq!(selected.0, trace_v);

        note_view(&temp_words, 0, None);
        let selected = view(&fresh).or_else(|| trace_view(&fresh)).expect("yields to VIEW");
        assert_eq!(selected.0, temp_v);

        // Stale VIEW falls back to fresh TRACE_VIEW.
        let trace_frame = TRACE_VIEW.lock().unwrap().as_ref().unwrap().1;
        VIEW.lock().unwrap().as_mut().unwrap().1 = trace_frame.saturating_sub(10);
        let tight = trace_frame..=trace_frame;
        let selected = view(&tight).or_else(|| trace_view(&tight)).expect("stale VIEW falls back to TRACE_VIEW");
        assert_eq!(selected.0, trace_v);

        reset_guides(None);
        assert!(VIEW.lock().unwrap().is_none());
        assert!(TRACE_VIEW.lock().unwrap().is_none());
    }
}
