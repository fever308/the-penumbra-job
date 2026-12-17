//! Bounded native camera-ray comparison for the lab mirror guide.
use super::View;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Measure,
    XY,
}

fn mode() -> Mode {
    match crate::pt_config::get().ray_reconstruction.native_rays {
        larp_pt_contract::config::NativeRays::Xy => Mode::XY,
        larp_pt_contract::config::NativeRays::Check => Mode::Measure,
        larp_pt_contract::config::NativeRays::Off => Mode::Off,
    }
}

pub(crate) fn enabled() -> bool {
    mode() != Mode::Off && super::mirror::enabled()
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Basis {
    right: [f32; 3],
    up: [f32; 3],
    center: [f32; 3],
    z: [f32; 2],
    extent: [f32; 4],
}

impl Basis {
    // Exact A/B bits including signed zero. W consumes nine coefficients
    // and the final two reciprocal dimensions on a separate descriptor.
    pub(crate) fn prefix_bits(self,b:Self,w:[u32;11])->bool {
        let all=|x:Self|[x.right[0],x.up[0],x.center[0],x.right[1],x.up[1],x.center[1],
            x.right[2],x.up[2],x.center[2],x.extent[2],x.extent[3],x.z[0],x.z[1],x.extent[0],x.extent[1]];
        let a=all(self);
        a.iter().all(|q|q.is_finite()) && a.map(f32::to_bits)==all(b).map(f32::to_bits) &&
            a.map(f32::to_bits)[..11]==w[..]
    }
    pub(crate) fn read(bytes: &[u8; 84]) -> Self {
        let w = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        // t128 space1, logical SRV base plus bytes 8, 24, 40 and 68.
        Self {
            right: [w(4), w(7), w(10)],
            up: [w(5), w(8), w(11)],
            center: [w(6), w(9), w(12)],
            z: [w(2), w(3)],
            extent: [w(17), w(18), w(19), w(20)],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Pair {
    seen: u8,
    frames: [u64; 2],
    surface: Option<[usize; 2]>,
    view: Option<View>,
    basis: Option<Basis>,
    bad: bool,
}

impl Pair {
    pub(crate) fn note(
        &mut self,
        frame: u64,
        source: u8,
        surface: [usize; 2],
        view: Option<View>,
        basis: Option<Basis>,
    ) {
        let i = if source == super::pt::PRIMARY_A { 0 } else { 1 };
        self.frames[i] = frame;
        self.seen |= source;
        if let (Some(v), Some(b)) = (view, basis) {
            self.bad |= *self.surface.get_or_insert(surface) != surface
                || *self.view.get_or_insert(v) != v
                || *self.basis.get_or_insert(b) != b;
        } else {
            self.bad = true;
        }
    }

    // For identity corroboration only. This method does not authorize using
    // the recorded rays. The ordinary sampling path still requires matched().
    pub(super) fn identity(self, view: View) -> Result<(Basis, usize), &'static str> {
        if self.seen != (super::pt::PRIMARY_A | super::pt::PRIMARY_B) {
            return Err("pair");
        }
        if self.basis.is_none() {
            return Err("unreadable");
        }
        if self.bad || self.view != Some(view) {
            return Err("mismatch");
        }
        Ok((
            self.basis.ok_or("unreadable")?,
            self.surface.ok_or("surface")?[0],
        ))
    }

    pub(super) fn matched(self, now: u64, view: View) -> Result<(Basis, usize), &'static str> {
        let id=self.identity(view)?;
        if self
            .frames
            .iter()
            .any(|&f| f == 0 || !now.checked_sub(f).is_some_and(|a| a <= 1))
        {
            return Err("age");
        }
        Ok(id)
    }

    pub(super) fn corroborates(self, second:Self, view:View)->bool {
        self.surface==second.surface && self.frames==second.frames &&
            self.identity(view).is_ok_and(|v|second.identity(view)==Ok(v))
    }

    // Only an authenticated interval can reach this call. Validate the
    // geometry of the producer. Never return camera constants from it.
    pub(super) fn validate_record(self,view:View,depth:usize,old:[u32;24])->Result<Report,&'static str> {
        let (basis,source)=self.identity(view)?;
        if source==0 || source!=depth{return Err("depth_identity");}
        let mut report=Report{depth:"same",status:"dispatch",..Default::default()};
        native_words(view,basis,old,&mut report)?;
        Ok(report)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Report {
    pub status: &'static str,
    pub depth: &'static str,
    pub metrics: Option<[f32; 11]>,
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn native_words(
    v: View,
    b: Basis,
    old: [u32; 24],
    report: &mut Report,
) -> Result<[u32; 24], &'static str> {
    let [w, h] = [old[0] as f32, old[1] as f32];
    if !b
        .right
        .iter()
        .chain(&b.up)
        .chain(&b.center)
        .chain(&b.z)
        .chain(&b.extent)
        .all(|f| f.is_finite())
    {
        return Err("nonfinite");
    }
    if b.extent[0] != w
        || b.extent[1] != h
        || (b.extent[2] * w - 1.0).abs() > 1e-5
        || (b.extent[3] * h - 1.0).abs() > 1e-5
    {
        return Err("size");
    }
    let f = |i: usize| f32::from_bits(old[i]);
    let axis = |i: usize| {
        [
            v.view_to_world[i][0],
            v.view_to_world[i][1],
            v.view_to_world[i][2],
        ]
    };
    let (right, up, back) = (axis(0), axis(1), axis(2));
    let rx = dot(b.right, b.right).sqrt();
    let ry = dot(b.up, b.up).sqrt();
    if !(rx > 0.0 && ry > 0.0) {
        return Err("scale");
    }
    let axis_x = dot(right, b.right) / rx;
    let axis_y = dot(up, b.up) / ry;
    let axis_z = -dot(back, b.center);
    let projected = [rx / f(11), ry / f(15)];
    let effective = [
        -0.5 * w * dot(right, b.center) / rx,
        0.5 * h * dot(up, b.center) / ry,
    ];
    // Title linear Z = cam8.x / ((cam8.y + 1) - deviceDepth).
    let a = -(b.z[1] + 1.0);
    let coeff = -b.z[0];
    let reversed = old[2] != 0;
    let (dn, df) = if reversed { (1.0 + a, a) } else { (a, 1.0 + a) };
    let near = coeff / dn;
    let far = if df == 0.0 { f32::INFINITY } else { coeff / df };
    report.metrics = Some([
        axis_x,
        axis_y,
        axis_z,
        projected[0],
        projected[1],
        effective[0],
        effective[1],
        f(4),
        f(5),
        near / f(6),
        if df == 0.0 { 0.0 } else { far / f(7) },
    ]);
    if !(axis_x > 0.9999 && axis_y > 0.9999 && (axis_z - 1.0).abs() < 0.002) {
        return Err("orientation");
    }
    if projected
        .iter()
        .any(|r| !r.is_finite() || (*r - 1.0).abs() > 0.05)
        || effective.iter().any(|d| !d.is_finite() || d.abs() > 2.0)
    {
        return Err("extent");
    }
    if !near.is_finite()
        || near <= 0.0
        || !(far > near)
        || (near / f(6) - 1.0).abs() > 0.05
        || (df != 0.0 && !far.is_finite())
    {
        return Err("clip");
    }

    let mut out = old;
    // Jitter is already part of the center column. The native right and up
    // columns already include the inverse projection scales.
    out[4..21].copy_from_slice(
        &[
            0.0,
            0.0,
            near,
            far.min(1.0e8),
            b.right[0],
            b.right[1],
            b.right[2],
            1.0,
            b.up[0],
            b.up[1],
            b.up[2],
            1.0,
            -b.center[0],
            -b.center[1],
            -b.center[2],
            a,
            coeff,
        ]
        .map(f32::to_bits),
    );
    out[21] = far.min(f(21)).to_bits();
    Ok(out)
}

// Device-depth projection and range always come from RR. A title depth
// selector is neither required nor valid for this independent guide.
fn xy_only(mut hardware: [u32; 24], candidate: [u32; 24]) -> [u32; 24] {
    hardware[4..6].fill(0);
    hardware[8..19].copy_from_slice(&candidate[8..19]);
    hardware
}

pub(crate) fn audit() -> bool {
    static AUDIT: OnceLock<bool> = OnceLock::new();
    *AUDIT.get_or_init(|| enabled() && crate::pt_config::get().diagnostics.rr_xy_audit.is_on())
}

#[derive(Default, Clone, Copy)]
struct PairCheck {
    token: u32,
    views: [Option<Basis>;2],
    conflict: bool,
}

static CHECKS: std::sync::LazyLock<std::sync::Mutex<[PairCheck; 64]>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new([PairCheck::default(); 64]));

pub(crate) fn track(token: u32, id: &str, basis: Option<Basis>) {
    let i = match id {
        "2dc364df5d3278b8" => 0,
        "940c2635dc1312f4" => 1,
        _ => return,
    };
    let mut store=CHECKS.lock().unwrap_or_else(|e|e.into_inner());
    let pair = &mut store[token as usize & 63];
    if pair.token > token { return; }
    if pair.token != token { *pair = PairCheck { token, ..Default::default() }; }
    pair.conflict |= basis.is_none() || (pair.views[i].is_some() && pair.views[i] != basis);
    pair.views[i] = basis;
}

fn compare_gpu(c: PairCheck, v: &[u32]) -> &'static str {
    if v.len()!=32 || v[0]!=0 || v[1]==0 || v[1]>=0x80000000 || v[2]!=0 || v[3]!=v[1]-1 {
        return "no_gpu_metadata";
    }
    if c.token != v[1] { return "expired"; }
    if c.conflict { return "ambiguous"; }
    let [Some(a), Some(b)] = c.views else {return "incomplete";};
    if a!=b { return "diff_views"; }
    let same = |i:usize,f:f32| v[i] == f.to_bits() && f.is_finite();
    if !(0..4).all(|i|same(28+i,a.extent[i])) {return "size";}
    if !same(16,a.z[0]) || !same(17,a.z[1]) {return "coefficients";}
    if !(0..3).all(|i|same(18+i*3,a.right[i]) && same(19+i*3,a.up[i]) && same(20+i*3,a.center[i])) {
        return "basis";
    }
    "identical"
}

// The host receives these 128 bytes only from a completed GPU copy fence.
pub(crate) fn audit_gpu(frame:u64, v:&[u32]) {
    let token = v[1];
    let c = CHECKS.lock().unwrap_or_else(|e|e.into_inner())[token as usize & 63];
    tracing::info!(frame, token, status=compare_gpu(c,v), alt=v[6], "PT_RAYS readback");
}

pub(crate) fn modify(
    now: u64,
    g: &mut super::Guides,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    title_depth: usize,
    old: [u32; 24],
) -> [u32; 24] {
    use windows::core::Interface;
    let mut report = Report::default();
    let result = (|| -> Result<[u32; 24], &'static str> {
        let v = g.view.ok_or("view")?;
        let (b, source) = g.pt.ray_pair.matched(now, v)?;
        report.depth = if source != 0 && source == title_depth {
            "same"
        } else if source != 0
            && crate::resource::held_texture(source)
                .and_then(|pin| crate::resource::host_copy_made(pin.get()))
                .is_some_and(|copy| copy.texture.as_raw() == depth.as_raw())
        {
            "same_host"
        } else {
            "different"
        };
        let selected = native_words(v, b, old, &mut report)?;
        if report.depth == "different" {
            return Err("depth_identity");
        }
        Ok(selected)
    })();
    let out = match result {
        Ok(selected) if mode() == Mode::XY => {
            report.status = "xy";
            xy_only(old, selected)
        }
        Ok(_) => {
            report.status = "verified";
            old
        }
        Err(reason) => {
            report.status = reason;
            old
        }
    };
    g.pt.ray_report = report;
    out
}

// Private bounded audit. No value from this ring changes an NGX input.
// Join only on the exact temporal view, producer stamp and same CPU address
// epoch. Missing or ambiguous records are reported rather than substituted.
type AuditItem = (View, u64, [u32; 8]);
static AUDIT_VIEWS: std::sync::Mutex<[Option<AuditItem>; 4]> =
    std::sync::Mutex::new([None; 4]);

pub(crate) fn remember(v:View, stamp:u64, words:&[u32]) {
    if !audit() || words.len()<32 { return; }
    let q=[words[18],words[22],words[24],words[25],words[26],words[27],words[30],words[31]];
    let mut view=AUDIT_VIEWS.lock().unwrap_or_else(|e|e.into_inner());
    view.rotate_right(1);
    view[0]=Some((v,stamp,q));
}
pub(crate) fn log_lens(g:&super::Guides, rr:u64) {
    if !audit() || !(2900..=4420).contains(&g.pt.frame) {return;}
    if !(3030..=3189).contains(&g.pt.frame) &&
       !(3230..=3270).contains(&g.pt.frame) && g.pt.ray_report.status=="xy" {return;}
    let view=AUDIT_VIEWS.lock().unwrap_or_else(|e|e.into_inner());
    let mut matches=view.iter().flatten().filter(|(v,f,_)|Some(*v)==g.view && Some(*f)==g.pt.view_frame);
    let q=matches.next().map(|(_,_,q)|q.map(f32::from_bits));
    let q=if matches.next().is_none(){q}else{None};
    tracing::info!(rr,frame=g.pt.frame,cb=?q, pair=g.pt.ray_report.status, via=g.pt.xy_source,
                   basis=?g.pt.ray_report.metrics, lens=?g.pt.lens, "PT_LENS audit");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(reversed: bool, infinite: bool) -> (View, Basis, [u32; 24]) {
        let mut w = [0u32; 51];
        for b in [0, 16, 32] {
            for i in 0..4 {
                w[b + i * 5] = 1f32.to_bits();
            }
        }
        let v = View::of_constants(&w).unwrap();
        let (near, far) = (0.125f32, 2048.0f32);
        let (a, b) = match (reversed, infinite) {
            (false, false) => (far / (near - far), near * far / (near - far)),
            (true, false) => (near / (far - near), near * far / (far - near)),
            (false, true) => (-1., -near),
            (true, true) => (0., near),
        };
        let (width, height) = (1120.0f32, 624.0f32);
        let mut raw = [0.0f32; 21];
        raw[2] = -b;
        raw[3] = -a - 1.;
        raw[4] = 1.;
        raw[6] = -0.5 / width;
        raw[8] = 1.;
        raw[9] = -0.25 / height;
        raw[12] = -1.;
        raw[17..].copy_from_slice(&[width, height, 1. / width, 1. / height]);
        let bytes = std::array::from_fn(|i| raw[i / 4].to_le_bytes()[i % 4]);
        let basis = Basis::read(&bytes);
        let mut old = [0u32; 24];
        old[..4].copy_from_slice(&[1120, 624, u32::from(reversed), 213]);
        old[4..].copy_from_slice(
            &[
                0.25f32, -0.125, near, far, 1., 0., 0., 1., 0., 1., 0., 1., 0., 0., 1., a, b, far,
                0.0005, 0.001,
            ]
            .map(f32::to_bits),
        );
        (v, basis, old)
    }

    #[test]
    fn pt_rr_native_rays_agree_with_camera_buffer_for_finite_and_infinite_z() {
        for reversed in [true, false] {
            for infinite in [true, false] {
                let (v, b, original) = sample(reversed, infinite);
                let mut report = Report::default();
                let out = native_words(v, b, original, &mut report).unwrap();
                let metrics = report.metrics.unwrap();
                assert!((metrics[5] - 0.25).abs() < 1e-5 && (metrics[6] + 0.125).abs() < 1e-5);
                assert_eq!(metrics[10] == 0., infinite);
                assert_eq!(&out[4..6], &[0, 0]);
                assert_eq!(&out[22..], &original[22..]);
                let f = |i: usize| f32::from_bits(out[i]);
                for d in [0.0001f32, 0.1, 0.5, 0.9, 0.9999] {
                    let title = b.z[0] / ((b.z[1] + 1.) - d);
                    let mirror = f(20) / (d + f(19));
                    assert!((title / mirror - 1.).abs() < 1.0e-5);
                }
                for [x, y] in [[0., 0.], [112., 240.], [1119., 623.]] {
                    let nx = (x + 0.5) * b.extent[2] * 2. - 1.;
                    let ny = 1. - (y + 0.5) * b.extent[3] * 2.;
                    for i in 0..3 {
                        let title = b.right[i] * nx + b.up[i] * ny + b.center[i];
                        let mirror = f(8 + i) * nx * f(11) + f(12 + i) * ny * f(15) - f(16 + i);
                        assert!((title - mirror).abs() < 1.0e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn pt_rr_xy_uses_both_views_and_exact_basis() {
        let (_, b, mut old) = sample(true, true);
        let c = PairCheck { token: 41, views:[Some(b);2], conflict:false };
        let mut v = [0u32;32];
        v[1]=41; v[3]=40;
        v[28..].copy_from_slice(&b.extent.map(f32::to_bits));
        v[16..18].copy_from_slice(&b.z.map(f32::to_bits));
        for i in 0..3 {
            v[18+3*i]=b.right[i].to_bits();
            v[19+3*i]=b.up[i].to_bits();
            v[20+3*i]=b.center[i].to_bits();
        }
        for bit in 0..=1 {v[6]=bit;assert_eq!(compare_gpu(c,&v),"identical");}
        for i in [0usize,1,2,3,16,17,18,19,20,21,22,23,24,25,26,28,29,30,31] {
            let mut bad=v;
            bad[i]^=1;
            assert_ne!(compare_gpu(c,&bad),"identical");
        }
        assert_eq!(compare_gpu(PairCheck { token: 40, ..c },&v),"expired");
        assert_eq!(compare_gpu(PairCheck { conflict:true, ..c },&v),"ambiguous");
        assert_eq!(compare_gpu(PairCheck { views:[None,Some(b)], ..c },&v),"incomplete");
        let x = std::array::from_fn(|i| i as u32 + 10);
        old[19]=17; old[20]=39;
        let cut=xy_only(old,x);
        assert_eq!(&cut[..4], &old[..4]);
        assert_eq!(&cut[4..6], &[0,0]);
        assert_eq!(&cut[6..8], &old[6..8]);
        assert_eq!(&cut[8..19], &x[8..19]);
        assert_eq!(&cut[19..], &old[19..]);
    }

    #[test]
    fn pt_rr_native_rays_skip_cross_view_or_unusable_inputs() {
        let (v, b, old) = sample(true, true);
        let mut p = Pair::default();
        p.note(8, super::super::pt::PRIMARY_A, [1, 2], Some(v), Some(b));
        assert_eq!(p.matched(8, v), Err("pair"));
        p.note(9, super::super::pt::PRIMARY_B, [1, 2], Some(v), Some(b));
        assert_eq!(p.matched(9, v), Ok((b, 1)));
        assert_eq!(p.matched(10, v), Err("age"));
        let recorded=p;
        assert!(recorded.corroborates(p,v));
        assert!(recorded.validate_record(v,1,old).is_ok());
        assert!(recorded.validate_record(v,2,old).is_err());
        assert_eq!(p.matched(10, v), Err("age"));
        p.note(9, super::super::pt::PRIMARY_B, [1, 3], Some(v), Some(b));
        assert_eq!(p.matched(9, v), Err("mismatch"));
        assert!(!recorded.corroborates(p,v));
        let check = |b| native_words(v, b, old, &mut Report::default());
        let independent = xy_only(old, check(b).unwrap());
        assert_eq!(&independent[6..8], &old[6..8]);
        assert_eq!(&independent[19..24], &old[19..24]);
        assert_eq!(&independent[4..6], &[0, 0]);
        assert_eq!(
            check(Basis {
                right: [-1., 0., 0.],
                ..b
            }),
            Err("orientation")
        );
        assert_eq!(
            check(Basis {
                extent: [0.; 4],
                ..b
            }),
            Err("size")
        );
        assert_eq!(
            check(Basis {
                z: [f32::NAN, -1.],
                ..b
            }),
            Err("nonfinite")
        );
        assert_eq!(
            check(Basis {
                z: [-0.5, -1.],
                ..b
            }),
            Err("clip")
        );
    }
}
