//! Private passive record of rejected, otherwise unassigned producers.
//! No descriptor loads. No decisions or identifiers leave this observer.
use super::{Batch, Batches, Key, Range, Role, publication};
use std::sync::{Mutex, OnceLock};

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| publication::enabled()
        && crate::pt_config::get().diagnostics.track_unpaired.is_on())
}

const GROUPS: usize = 16;
const TICKS: usize = 8;
const PAIRS: usize = 16;
type Views = (Range, Range);

#[derive(Clone, Copy)]
struct Pair {
    batch: Batch,
    // Observation numbers refer to successful W/G commands under STATE.
    w: Option<(u64, u64)>,
    g: Option<(u64, u64)>,
    latest: u64,
}
#[derive(Clone, Copy)]
struct Offer {
    key: Key,
    views: Views,
    order: u64,
    count: u32,
}
#[derive(Clone, Copy, Default)]
struct Missing {
    tick: u64,
    mask: u32,
    count: u32,
}
#[derive(Default)]
struct Book {
    order: u64,
    through: u64,
    pairs: [Option<Pair>; PAIRS],
    pending: [Option<Offer>; GROUPS],
    missing: [Missing; TICKS],
}

// Only redacted counters, classifications, origin ticks and proven epochs
// survive the private lock. All tracing takes place after both locks drop.
#[derive(Clone, Copy, Default)]
struct Line {
    frame: u64,
    epoch: u32,
    count: u32,
    reason: &'static str,
    mask: u32,
}
#[derive(Default)]
struct Closed {
    through: u64,
    used: usize,
    rows: [Line; GROUPS + TICKS],
}
impl Closed {
    fn add(&mut self, line: Line) {
        // Each pending group and missing-input bucket can emit at most once.
        self.rows[self.used] = line;
        self.used += 1;
    }
}
pub(super) struct Receipt(Result<Closed, &'static str>);

fn valid((base, width): Range) -> bool {
    base != 0 && width != 0 && base.checked_add(width).is_some()
}
fn classify(offer: Offer, pairs: &[Option<Pair>; PAIRS]) -> Line {
    let k = offer.key;
    let row = |reason, epoch| Line {
        frame: k.frame, count: offer.count, reason, epoch, mask: 0,
    };
    let mut same_header = false;
    let mut chosen = None;
    for pair in pairs.iter().flatten() {
        let b = &pair.batch;
        if b.key.header != k.header || b.key.frame > k.frame.saturating_add(1)
            || pair.latest.saturating_add(1) < k.frame { continue; }
        same_header = true;
        // An incomplete compatible candidate blocks attribution. W's camera
        // and the producer lighting block are distinct from G's probe block.
        if b.visible.is_some_and(|v| v != offer.views)
            || b.camera.is_some_and(|c| c != k.camera) { continue; }
        if chosen.is_some() { return row("ambiguous", 0); }
        chosen = Some(pair);
    }
    let Some(p) = chosen else {
        return row(if same_header { "header_only" } else { "no_match" }, 0);
    };
    let b = &p.batch;
    if b.conflict || b.material_gi.is_some_and(|v| v != k.gi)
        || b.conditional.is_some_and(|id| id != (k.camera, k.gi)) {
        return row("conflict", 0);
    }
    let (Some((wt, wo)), Some((gt, go))) = (p.w, p.g) else { return row("partial", 0); };
    if b.visible != Some(offer.views) || b.camera != Some(k.camera)
        || !valid(b.key.gi) || b.scene.0 == 0 || b.scene.1 == 0
        || [wt, gt, b.key.frame, p.latest].iter().any(|v| v.abs_diff(k.frame) > 1)
        || p.latest.abs_diff(b.key.frame) > 1 || wt.abs_diff(gt) > 1 {
        return row("inconsistent", 0);
    }
    if wo.min(go) > offer.order { row("before", b.token) }
    else if wo.max(go) > offer.order { row("between", b.token) }
    else { row("prior", 0) }
}

impl Book {
    fn missing(&mut self, tick: u64, mask: u32) -> Result<(), &'static str> {
        if tick == 0 || tick <= self.through { return Err("late_input"); }
        let m = &mut self.missing[tick as usize % TICKS];
        if m.count != 0 && m.tick != tick { return Err("input_slots"); }
        m.tick = tick;
        m.mask |= mask;
        m.count = m.count.checked_add(1).ok_or("input_count")?;
        Ok(())
    }
    fn offer(&mut self, key: Key, views: Views) -> Result<(), &'static str> {
        let fields = [key.header, key.gi, key.camera, views.0, views.1];
        let invalid = fields.iter().enumerate().fold(0u32, |s, (i, &v)|
            s | (u32::from(!valid(v)) << i));
        if invalid != 0 { return self.missing(key.frame, invalid); }
        let slot = self.pending.iter().position(|v| v.is_some_and(|x|
            x.key == key && x.views == views && x.order == self.order))
            .or_else(|| self.pending.iter().position(Option::is_none)).ok_or("offer_slots")?;
        let p = self.pending[slot].get_or_insert(Offer { key, views, order: self.order, count: 0 });
        p.count = p.count.checked_add(1).ok_or("offer_count")?;
        Ok(())
    }
    fn refresh(&mut self, state: &Batches, key: Key, role: Role, stamp: u32)
        -> Result<(), &'static str>
    {
        // Refresh conflicts even when the current W/G was rejected.
        for b in state.recent.iter().flatten() {
            if let Some(p) = &mut self.pairs[b.token as usize % PAIRS]
                && p.batch.token == b.token { p.batch = *b; }
        }
        if stamp == 0 { return Ok(()); }
        let b = *state.recent.iter().flatten().find(|b| b.token == stamp).ok_or("missing_epoch")?;
        let slot = &mut self.pairs[stamp as usize % PAIRS];
        if let Some(old) = *slot && old.batch.token != stamp {
            if old.latest.saturating_add(4) >= state.last { return Err("pair_slots"); }
            *slot = None;
        }
        self.order = self.order.checked_add(1).ok_or("order")?;
        let p = slot.get_or_insert(Pair { batch: b, w: None, g: None, latest: key.frame });
        p.latest = p.latest.max(key.frame);
        let first = if role == Role::Witness { &mut p.w } else { &mut p.g };
        first.get_or_insert((key.frame, self.order));
        Ok(())
    }
    fn close(&mut self, high: u64) -> Option<Closed> {
        // A call from tick t+1 can still succeed when high=t+2. At t+3 no
        // new neighbor of t can be accepted by Batches::observe.
        let through = high.saturating_sub(3);
        if through <= self.through { return None; }
        self.through = through;
        let mut out = Closed { through, ..Closed::default() };
        for slot in &mut self.pending {
            if let Some(p) = *slot && p.key.frame <= through {
                out.add(classify(p, &self.pairs));
                *slot = None;
            }
        }
        for m in &mut self.missing {
            if m.count > 0 && m.tick <= through {
                out.add(Line { frame: m.tick, epoch: 0, count: m.count, reason: "missing", mask: m.mask });
                *m = Missing::default();
            }
        }
        Some(out)
    }
    fn event(&mut self, state: &Batches, key: Key, role: Role, visible: Option<Views>,
             stamp: u32) -> Result<Option<Closed>, &'static str> {
        self.refresh(state, key, role, stamp)?;
        if matches!(role, Role::Producer { .. }) {
            if key.frame == 0 || key.frame.saturating_add(1) < state.last
                || key.frame <= self.through { return Err("stale_offer"); }
            self.offer(key, visible.ok_or("no_views")?)?;
        }
        Ok(self.close(state.last))
    }
}

fn capture(f: impl FnOnce(&mut Book) -> Result<Option<Closed>, &'static str>) -> Option<Receipt> {
    static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
    let Ok(mut book) = BOOK.get_or_init(|| Mutex::new(Book::default())).try_lock() else {
        return Some(Receipt(Err("busy")));
    };
    match f(&mut book) {
        Ok(None) => None,
        Ok(Some(out)) => Some(Receipt(Ok(out))),
        Err(why) => Some(Receipt(Err(why))),
    }
}
pub(super) fn note(state: &Batches, key: Key, role: Role, visible: Option<Views>,
                   stamp: u32, unassigned: bool) -> Option<Receipt> {
    if matches!(role, Role::Producer { .. }) && (stamp != 0 || !unassigned) { return None; }
    capture(|b| b.event(state, key, role, visible, stamp))
}
pub(super) fn missing(frame: u64, present: [bool; 5]) {
    let mask = present.iter().enumerate().fold(0u32, |s, (i, &v)|
        s | (u32::from(!v) << i));
    if mask != 0 && let Some(receipt) = capture(|b| b.missing(frame, mask).map(|_| None)) {
        receipt.emit();
    }
}
impl Receipt {
    pub(super) fn emit(self) {
        match self.0 {
            Ok(rows) => {
                for r in &rows.rows[..rows.used] {
                    tracing::info!(frame=r.frame, epoch=r.epoch, count=r.count,
                        reason=r.reason, mask=r.mask, "PT_UNPAIRED");
                }
                tracing::info!(through=rows.through, rows=rows.used, "PT_UNPAIRED_CLOSE");
            }
            Err(reason) => { tracing::info!(reason, "PT_UNPAIRED_LOSS"); }
        }
    }
}
