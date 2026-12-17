//! Private regression harness for matching the actual GPU raster phase.
//! Keys are candidate recording intervals, never presentation stamps.
use super::pt_phase::{Offer, PhaseClock, Stamp, Verdict};
use std::sync::atomic::{AtomicU64, Ordering};

static PHASE: PhaseClock = PhaseClock::new();
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static NEXT: AtomicU64 = AtomicU64::new(1);

pub(crate) fn active_stream()->u64 {ACTIVE.load(Ordering::Acquire)}
pub(crate) fn start() -> u64 {
    let stream = NEXT.fetch_add(1, Ordering::Relaxed);
    PHASE.invalidate();
    ACTIVE.store(stream, Ordering::Release);
    stream
}
pub(crate) fn end() {
    PHASE.invalidate();
    ACTIVE.store(0, Ordering::Release);
}
pub(crate) fn enabled() -> bool {
    super::candidate::early::enabled()
}
pub(crate) fn predict() -> Option<Offer> {
    let stream = ACTIVE.load(Ordering::Acquire);
    let serial = super::candidate::serial();
    let [w, h, x, y] = crate::dlss::dispatch_sizes()?;
    let k = Stamp {
        stream,
        serial,
        render: [w, h],
        output: [x, y],
    };
    let offer = PHASE.offer(k)?;
    (super::candidate::serial() == serial && ACTIVE.load(Ordering::Acquire) == stream)
        .then_some(offer)
}
pub(crate) fn actual(
    stream: u64,
    serial: u64,
    render: [u32; 2],
    output: [u32; 2],
    jitter: [f32; 2],
    reset: bool,
) {
    if !enabled() {
        return;
    }
    if stream == 0 || stream != ACTIVE.load(Ordering::Acquire) {
        PHASE.invalidate();
        return;
    }
    let result = PHASE.observe(
        Stamp {
            stream,
            serial,
            render,
            output,
        },
        jitter,
        reset,
    );
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    static OK: AtomicU64 = AtomicU64::new(0);
    static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
    static BAD: AtomicU64 = AtomicU64::new(0);
    let failed = result.offered.is_some() && result.verdict != Verdict::Verified;
    let total = TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    let count = |v: &AtomicU64, b: bool| {
        if b {
            v.fetch_add(1, Ordering::Relaxed) + 1
        } else {
            v.load(Ordering::Relaxed)
        }
    };
    let offered = count(&ATTEMPTS, result.offered.is_some());
    let verified = count(&OK, result.verdict == Verdict::Verified);
    let rejected = count(&BAD, failed);
    if total.is_multiple_of(240)
        || failed
        || (super::candidate::early::enabled()
            && (3008..=3272).contains(&(crate::queue::presented() + 1)))
    {
        tracing::info!(total,stream,serial,?render,?output,offered,verified,rejected,
             verdict=?result.verdict,slot=?result.phase,early=?result.offered.map(|v|v.jitter),
             ?jitter,error=?result.max_error_px,"PT_PHASE observed");
    }
}

/// The first three columns feed reconstruct_ray at the destination pixel.
/// The final column is a world translation for history only. The near DXR
/// scene uses camera-relative positions, so adding it there is incorrect.
pub(crate) fn encode(c: crate::dlssfg::Camera, offer: Offer) -> Option<[u32; 16]> {
    let [w, h] = offer.key.render;
    let [x, y] = offer.jitter;
    let a = super::viewport::from_dispatch(
        c,
        [c.far, c.near],
        c.fov_degrees.to_radians(),
        true,
        [w, h],
        offer.key.output,
        [x, y],
    )?;
    let [sx, sy] = a.guide.scale;
    let [r, u, b, _] = a.guide.view_to_world;
    let mut words = [0u32; 16];
    words[..4].copy_from_slice(&[0x3156504c, w, h, 1]);
    for i in 0..3 {
        let right = r[i] / sx;
        let up = u[i] / sy;
        let center = -b[i] - (2. * x / w as f32) * right + (2. * y / h as f32) * up;
        let row = [right, up, center, a.guide.position[i]];
        if !row.iter().all(|v| v.is_finite()) {
            return None;
        }
        words[4 + i * 4..8 + i * 4].copy_from_slice(&row.map(f32::to_bits));
    }
    Some(words)
}

#[cfg(test)]
mod checks {
    use super::*;
    use crate::dlssfg::Camera;
    fn frame() -> (Camera, Offer) {
        let cam = Camera {
            matrix: [
                [0., 1., 0., 0.],
                [-1., 0., 0., 0.],
                [0., 0., 1., 0.],
                [231., -321., 0.5, 1.],
            ],
            near: 0.1,
            far: 2000.,
            fov_degrees: 90.,
            aspect: 16. / 9.,
        };
        let o = Offer {
            key: Stamp {
                stream: 1,
                serial: 67,
                render: [1920, 1088],
                output: [3840, 2160],
            },
            jitter: [0.25, -0.375],
            slot: 12,
        };
        (cam, o)
    }
    #[test]
    fn early_receiver_rays_use_the_same_pixel_as_the_validated_current_camera() {
        let (cam, o) = frame();
        let k = encode(cam, o).unwrap();
        assert_eq!(&k[..4], &[0x3156504c, 1920, 1088, 1]);
        let w = k.map(f32::from_bits);
        assert_eq!([w[7], w[11], w[15]], [-231., 321., -0.5]);
        for [u, v] in [[0_f32, 0.], [959., 543.], [775., 18.], [1919., 1087.]] {
            let [x, y] = [2. * (u + 0.5) / 1920. - 1., 1. - 2. * (v + 0.5) / 1088.];
            let unproject = |b: usize| w[b] * x + w[b + 1] * y + w[b + 2];
            let target = [
                -(1. - 2. * (v + 0.5 - o.jitter[1]) / 1088.),
                (2. * (u + 0.5 - o.jitter[0]) / 1920. - 1.) * cam.aspect,
                -1.,
            ];
            for i in 0..3 {
                assert!((unproject(i * 4 + 4) - target[i]).abs() < 0.000001);
            }
        }
    }
    #[test]
    fn early_receiver_rejects_mismatched_lens_and_invalid_values() {
        let (cam, o) = frame();
        for c in [
            Camera { aspect: 1., ..cam },
            Camera { near: 0., ..cam },
            Camera {
                far: f32::INFINITY,
                ..cam
            },
            Camera {
                fov_degrees: 0.,
                ..cam
            },
            Camera {
                matrix: [[0.; 4]; 4],
                ..cam
            },
        ] {
            assert!(encode(c, o).is_none());
        }
        for jitter in [[f32::NAN, 0.], [0., -0.7]] {
            assert!(encode(cam, Offer { jitter, ..o }).is_none());
        }
        let key = Stamp {
            render: [0, 1088],
            ..o.key
        };
        assert!(encode(cam, Offer { key, ..o }).is_none());
    }
}
