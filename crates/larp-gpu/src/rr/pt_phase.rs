//! Host-only hypothesis for early jitter. No renderer calls or global state.
//!
//! Keep one clock per FFX stream. Issue at most once per consumed candidate
//! serial, *before* the current FFX jitter exists. Share that Option across
//! all dependent stages. On None the caller keeps the original path intact.
//! Complete every attempted serial with the unmodified title request, or
//! reset on missing input, cut, context changes or a failed recording.
//! An offer is speculative. Only completion can verify its outcome.
//! A later reset cannot retroactively correct an early use of that offer.
use std::sync::{
    Mutex, MutexGuard,
    atomic::{AtomicBool, Ordering},
};

const CAP: usize = 32;
const R2_EPS: f64 = 0.00001;
const PHI: f64 = 1.324717957244746;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stamp {
    /// Closed-interval key, obtained from candidate::Pending before consumption.
    /// During recording use the active serial saved on the binding.
    pub serial: u64,
    /// Stable nonzero caller-owned context generation, never a pointer.
    pub stream: u64,
    pub render: [u32; 2],
    pub output: [u32; 2],
}

impl Stamp {
    fn period(self) -> Option<u8> {
        if self.serial == 0 || self.serial == u64::MAX || self.stream == 0 {
            return None;
        }
        // These are hypotheses, not sufficient authorization to predict.
        // Every layout must demonstrate one complete exact repeated cycle.
        match (self.render, self.output) {
            ([1920, 1088], [3840, 2160]) => Some(32),
            ([2224, 1248], [3840, 2160]) => Some(23),
            ([1120, 624], [1920, 1080]) => Some(23),
            _ => None,
        }
    }
    fn follows(self, prev: Self) -> bool {
        prev.serial.checked_add(1) == Some(self.serial)
            && self.stream == prev.stream
            && self.render == prev.render
            && self.output == prev.output
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Offer {
    pub key: Stamp,
    pub slot: u8,
    /// Exact previous title value for this slot, in internal pixels.
    pub jitter: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Busy,
    Stale,
    Reset,
    Unsupported,
    Invalid,
    Gap,
    Learning,
    Locked,
    Mismatch,
    Verified,
}

#[derive(Debug, Clone, Copy)]
pub struct Report {
    pub verdict: Verdict,
    /// An actual recorded offer for this serial, never a hindsight estimate.
    pub offered: Option<Offer>,
    pub phase: Option<u8>,
    pub max_error_px: Option<f32>,
}

fn ideals(i: u8) -> [f64; 2] {
    [1.0 - 1.0 / PHI, 1.0 - 1.0 / (PHI * PHI)].map(|step| {
        let f = step * f64::from(i);
        f - (f + 0.5).floor()
    })
}

fn decode(j: [f32; 2], period: u8) -> Option<u8> {
    if !j.iter().all(|x| x.is_finite() && x.abs() < 0.5) {
        return None;
    }
    let mut found = None;
    for i in 0..period {
        let ideal = ideals(i);
        if (0..2).all(|a| (f64::from(j[a]) - ideal[a]).abs() <= R2_EPS) {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

#[derive(Default)]
struct State {
    last: Option<(Stamp, u8)>,
    completed: u64,
    declined: u64,
    steps: u8,
    table: [[f32; 2]; CAP],
    offered: Option<Offer>,
}

impl State {
    fn discard(&mut self) {
        self.last = None;
        self.steps = 0;
        self.offered = None;
    }

    fn next(&mut self, k: Stamp) -> Option<Offer> {
        if k.serial <= self.completed || k.serial <= self.declined {
            return None;
        }
        if let Some(v) = self.offered {
            if v.key == k {
                return Some(v);
            }
            // A future overlapping request cannot borrow an earlier slot.
            // Conflicting metadata for the same ticket invalidates the holdout.
            if v.key.serial == k.serial {
                self.discard();
            }
            self.declined = k.serial.max(self.declined);
            return None;
        }
        if let (Some(n), Some((prev, i))) = (k.period(), self.last)
            && k.follows(prev)
            && self.steps > n
        {
            let slot = (i + 1) % n;
            let v = Offer {
                key: k,
                slot,
                jitter: self.table[usize::from(slot)],
            };
            self.offered = Some(v);
            return Some(v);
        }
        self.declined = self.declined.max(k.serial);
        None
    }

    fn accept(&mut self, k: Stamp, j: [f32; 2], reset: bool) -> Report {
        let offered = self.offered.filter(|p| p.key.serial == k.serial);
        let mut r = Report {
            verdict: Verdict::Stale,
            offered,
            phase: None,
            max_error_px: None,
        };
        if k.serial == 0 || k.serial <= self.completed {
            self.discard();
            return r;
        }
        self.completed = k.serial;
        self.offered = None;
        if reset {
            r.verdict = Verdict::Reset;
            self.discard();
            return r;
        }
        let Some(n) = k.period() else {
            r.verdict = Verdict::Unsupported;
            self.discard();
            return r;
        };
        let Some(i) = decode(j, n) else {
            r.verdict = Verdict::Invalid;
            self.discard();
            return r;
        };
        r.phase = Some(i);
        if let Some(offer) = offered {
            r.max_error_px = Some(
                (j[0] - offer.jitter[0])
                    .abs()
                    .max((j[1] - offer.jitter[1]).abs()),
            );
            if offer.key != k
                || offer.slot != i
                || offer.jitter.map(f32::to_bits) != j.map(f32::to_bits)
            {
                r.verdict = Verdict::Mismatch;
                self.discard();
                return r;
            }
        }
        let mut gap = false;
        if let Some((old, p)) = self.last {
            if !k.follows(old) {
                self.discard();
                gap = true;
            } else if i != (p + 1) % n
                || (self.steps >= n
                    && self.table[usize::from(i)].map(f32::to_bits) != j.map(f32::to_bits))
            {
                r.verdict = Verdict::Mismatch;
                self.discard();
                return r;
            }
        }
        self.table[usize::from(i)] = j;
        self.last = Some((k, i));
        self.steps = (self.steps + 1).min(n + 1);
        r.verdict = if gap {
            Verdict::Gap
        } else if offered.is_some() {
            Verdict::Verified
        } else if self.steps > n {
            Verdict::Locked
        } else {
            Verdict::Learning
        };
        r
    }
}

/// One bounded state. Never block a recording thread on this diagnostic.
/// Contentions lose observations and force a new full calibration.
pub struct PhaseClock {
    state: Mutex<State>,
    dirty: AtomicBool,
}
impl PhaseClock {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(State {
                last: None,
                completed: 0,
                declined: 0,
                steps: 0,
                table: [[0.0; 2]; CAP],
                offered: None,
            }),
            dirty: AtomicBool::new(false),
        }
    }
    fn enter(&self) -> Option<MutexGuard<'_, State>> {
        let Ok(mut s) = self.state.try_lock() else {
            self.invalidate();
            return None;
        };
        if self.dirty.swap(false, Ordering::AcqRel) {
            s.discard();
        }
        Some(s)
    }
    pub fn invalidate(&self) {
        self.dirty.store(true, Ordering::Release);
    }
    /// Read-only with respect to the renderer. None always means pass through.
    pub fn offer(&self, key: Stamp) -> Option<Offer> {
        let mut state = self.enter()?;
        let result = state.next(key);
        if self.dirty.load(Ordering::Acquire) {
            None
        } else {
            result
        }
    }
    /// Feed unmodified FFX inputs after requesting an offer. Pass reset=true
    /// for any attempt on which the survey or continuity cannot be trusted.
    pub fn observe(&self, key: Stamp, title_jitter: [f32; 2], reset: bool) -> Report {
        let busy = Report {
            verdict: Verdict::Busy,
            offered: None,
            phase: None,
            max_error_px: None,
        };
        let Some(mut state) = self.enter() else {
            return busy;
        };
        let result = state.accept(key, title_jitter, reset);
        if self.dirty.load(Ordering::Acquire) {
            busy
        } else {
            result
        }
    }
}
impl Default for PhaseClock {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod bounded_tests {
    use super::*;
    #[test]
    fn busy_clock_defers_and_discards_before_next_read() {
        let c = PhaseClock::new();
        let key = Stamp {
            serial: 101,
            stream: 1,
            render: [1920, 1088],
            output: [3840, 2160],
        };
        {
            let mut s = c.state.lock().unwrap();
            s.last = Some((Stamp { serial: 100, ..key }, 31));
            s.steps = 33;
            s.completed = 100;
            assert_eq!(c.offer(key), None);
            assert_eq!(c.observe(key, [0., 0.], false).verdict, Verdict::Busy);
        }
        assert_eq!(c.offer(key), None);
        assert_eq!(c.observe(key, [0., 0.], false).verdict, Verdict::Learning);
    }
}
