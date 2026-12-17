//! Private recording-time diagnostic. A complete consumed packet is required.
//! No camera data from this file ever feeds rendering.
use super::{Binding, Matched};
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        cfg.diagnostics.rr_early_audit.is_on()
            && cfg.live_window.hidden.is_on()
            && cfg.diagnostics.rr_depth_audit.is_on()
            && cfg.diagnostics.rr_xy_audit.is_on()
            && cfg.ray_reconstruction.native_rays == larp_pt_contract::config::NativeRays::Xy
            && crate::rr::rays::audit()
            && super::enabled()
            && !crate::rr::mirror::validation()
            && std::env::var_os("LARP_CAPTURE").is_some_and(|s| {
                let p = std::path::Path::new(&s);
                p.is_absolute() && p.file_name().and_then(|s| s.to_str()) == Some("capture")
            })
    })
}

// Depth tickets accept present 3010..3180 or 3230..3270. The packet
// ledger can legally consume observations one present earlier.
fn in_window(f: u64) -> bool {
    (3009..=3180).contains(&f) || (3229..=3270).contains(&f)
}

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    slot: usize,
    thread: ThreadId,
    worker: bool,
    camera: Option<[u32; 16]>,
    pub(crate) ray_basis: Option<[u32; 11]>,
}

fn compare_selectors(frame: u64, serial: u64, slot: usize) {
    if !enabled() || !in_window(frame) || serial == 0 {
        return;
    }
    let mut index = [u32::MAX; 2];
    let mut rows = [[0u32; 16]; 2];
    for i in 0..2 {
        if let Some((idx, c)) = crate::dlssfg::pt_selected(i) {
            let mut a = [0.0f32; 16];
            for (j, r) in c.matrix.iter().enumerate() {
                a[3 * j..3 * j + 3].copy_from_slice(&r[..3]);
            }
            a[12..].copy_from_slice(&[c.near, c.far, c.fov_degrees, c.aspect]);
            if a.iter().all(|v| v.is_finite()) {
                rows[i] = a.map(f32::to_bits);
                index[i] = idx;
            }
        }
    }
    tracing::info!(frame, serial, slot, ?index, ?rows, "PT_SELECT viewport");
}

pub(crate) fn sample(serial: u64, frame: u64, shader: &str) -> Option<Sample> {
    if serial == 0 || !in_window(frame) || !enabled() {
        return None;
    }
    let slot = match shader {
        "f22a76fcb967ee59" => 0,
        "2dc364df5d3278b8" => 1,
        "940c2635dc1312f4" => 2,
        "cb6adcc6da2613ff" => 3,
        _ => return None,
    };
    compare_selectors(frame, serial, slot);
    // Same registered viewport reader as the FFX-side control. A missing
    // source or an invalid TLS selection is represented as missing data.
    let camera = crate::dlssfg::pt_viewport().and_then(|c| {
        let mut a = [0.0f32; 16];
        for (i, row) in c.matrix.iter().enumerate() {
            a[3 * i..3 * i + 3].copy_from_slice(&row[..3]);
        }
        a[12..].copy_from_slice(&[c.near, c.far, c.fov_degrees, c.aspect]);
        a.iter().all(|x| x.is_finite()).then(|| a.map(f32::to_bits))
    });
    let t = std::thread::current();
    Some(Sample {
        slot,
        ray_basis: None,
        thread: t.id(),
        worker: t.name().is_some_and(|s| s.starts_with("larp-list-")),
        camera,
    })
}

#[derive(Clone, Copy)]
struct Slot {
    serial: u64,
    data: [Option<(Binding, Sample)>; 3],
    conflict: bool,
    capture: Option<(u64, u32)>,
    collision: bool,
}

impl Slot {
    const EMPTY: Self = Self {
        serial: 0,
        data: [None; 3],
        conflict: false,
        capture: None,
        collision: false,
    };
    fn put_capture(&mut self, serial: u64, frame: u64, source: u32) {
        if serial == 0 || serial < self.serial {
            return;
        }
        if serial > self.serial {
            *self = Self {
                serial,
                ..Self::EMPTY
            };
        }
        if self.capture.is_some() {
            self.collision = true;
        } else {
            self.capture = Some((frame, source));
        }
    }

    fn put(&mut self, b: Binding, s: Sample) {
        if b.serial < self.serial {
            return;
        }
        if b.serial > self.serial {
            *self = Self {
                serial: b.serial,
                ..Self::EMPTY
            };
        }
        let dst = &mut self.data[s.slot];
        if dst.is_some() {
            self.conflict = true;
        } else {
            *dst = Some((b, s));
        }
    }

    fn join(self, m: Matched, gpu: u64) -> Result<[Sample; 3], &'static str> {
        let (serial, frames) = m.early_key;
        if serial == 0 || self.serial != serial {
            return Err("serial");
        }
        if self.conflict {
            return Err("duplicate");
        }
        if m.source.key.1 != gpu {
            return Err("scene");
        }
        let [Some(w), Some(a), Some(b)] = self.data else {
            return Err("incomplete");
        };
        for (i, (bind, s)) in [w, a, b].into_iter().enumerate() {
            if bind.serial != serial
                || s.slot != i
                || bind.frame != frames[i]
                || bind.scene != m.source
                || bind.witness_tag != if i == 0 { m.tag } else { 0 }
            {
                return Err("binding");
            }
        }
        Ok([w.1, a.1, b.1])
    }
}

// At most four in-flight serials, never search by frame, pose or closest
// time. Ring eviction loses diagnostic coverage and cannot alter the packet.
const CAP: usize = 4;
static RING: Mutex<[Slot; CAP]> = Mutex::new([Slot::EMPTY; CAP]);

// Probe the preceding predictor as well as the witness and both gathers.
// This remains advisory only. No dispatch is authorized by this log.
pub(crate) fn before_predict(frame: u64, source: u32) {
    if !in_window(frame) || !enabled() {
        return;
    }
    let serial = super::serial();
    let t = std::thread::current();
    if let Some(s) = sample(serial, frame, "cb6adcc6da2613ff") {
        RING.lock().unwrap_or_else(|e| e.into_inner())[serial as usize % CAP]
            .put_capture(serial, frame, source);
        let camera = s.camera.unwrap_or([0; 16]);
        tracing::info!(serial,frame,source,worker=s.worker,thread=?t.id(),
                       present=s.camera.is_some(),?camera,"PT_BEFORE predict");
    }
}

// A CPU join can confirm provenance but never authorizes lighting. Replays,
// repeated captures on one serial and active-slot reuse lose the diagnostic.
pub(crate) fn probe_key(m: Matched, gpu: u64) -> Option<(u64, u32, u32, u32)> {
    if !enabled() || !m.check_bound(gpu) {
        return None;
    }
    let (serial, frames) = m.early_key;
    let s = RING.lock().unwrap_or_else(|e| e.into_inner())[serial as usize % CAP];
    s.join(m, gpu).ok()?;
    let (f, source) = s.capture?;
    if s.collision || f != frames[0] || source == 0 || frames.iter().any(|&k| k != f) {
        return None;
    }
    Some((serial, m.source.token, source, m.tag))
}

#[cfg(test)]
mod c_tests {
    use super::*;
    #[test]
    fn refuse_to_join_duplicate_capture_even_for_identical_tokens() {
        let mut a = Slot::EMPTY;
        a.put_capture(0, 8, 27);
        assert_eq!(a.capture, None);
        a.put_capture(6, 8, 27);
        assert_eq!(a.capture, Some((8, 27)));
        assert!(!a.collision);
        a.put_capture(6, 8, 27);
        assert!(a.collision);
        a.put_capture(7, 9, 27);
        assert!(!a.collision);
        a.put_capture(6, 8, 21);
        assert_eq!(a.capture, Some((9, 27)));
        assert!(!a.collision);
        a.put_capture(7, 10, 19);
        assert!(a.collision);
    }
}

pub(crate) fn bind(binding: Option<Binding>, sample: Option<Sample>) {
    if let (Some(b), Some(s)) = (binding, sample) {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        if s.slot < 3 {
            ring[b.serial as usize % CAP].put(b, s);
        }
    }
}

pub(crate) fn report(m: Option<Matched>, frame: u64, id: u32, gpu: u64) {
    if !enabled() || !(1..=224).contains(&id) {
        return;
    }
    let Some(m) = m else {
        tracing::info!(id, frame, status = "no_packet", "PT_EARLY audit");
        return;
    };
    let (serial, frames) = m.early_key;
    compare_selectors(frame, serial, 4);
    let token = m.source.token;
    let slot = RING.lock().unwrap_or_else(|e| e.into_inner())[serial as usize % CAP];
    let samples = match slot.join(m, gpu) {
        Ok(a) => a,
        Err(status) => {
            tracing::info!(id, frame, serial, token, ?frames, status, "PT_EARLY audit");
            return;
        }
    };
    let t = std::thread::current().id();
    let bits = |p: [bool; 3]| u32::from(p[0]) | (u32::from(p[1]) << 1) | (u32::from(p[2]) << 2);
    let present = bits(samples.map(|s| s.camera.is_some()));
    let worker = bits(samples.map(|s| s.worker));
    let same = bits(samples.map(|s| s.thread == t));
    let cameras = samples.map(|s| s.camera.unwrap_or([0; 16]));
    let readable = bits(samples.map(|s| s.ray_basis.is_some()));
    let basis = samples.map(|s| s.ray_basis.unwrap_or([0; 11]));
    tracing::info!(id, frame, serial, token, readable, ?basis, "PT_EARLY basis");
    tracing::info!(
        id,
        frame,
        serial,
        token,
        ?frames,
        status = "joined",
        present,
        worker,
        same,
        ?cameras,
        "PT_EARLY audit"
    );
}
