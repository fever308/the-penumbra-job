//! Full-resolution (`1920x1088`) RT reflection grid and double-free guard for the
//! PT mod.
//!
//! By default on GI Medium and High, the title traces specular reflections at
//! half resolution (`960x544`, tier shift triplet `[1, 1, 1]`) and runs a half-res
//! upscaler (`sr_upscale_mode = 1`). When the PT mod is active (`LARP_PT_DIFFUSE=1`,
//! unless explicitly disabled with `LARP_PT_REFLECTION_FULL=0` or
//! `LARP_REFLECTION_RESOLUTION=auto`), this module unlocks the title's native
//! full-resolution direct reflection grid (`[0, 0, 0]` on GI Medium & High, `4x`
//! reflection ray density), keeps `sr_upscale_mode` and indirect dispatch splitting
//! (`larp_gpu::set_full_reflections_indirect_split`) synced across resets and
//! per-frame updates, optionally raises the Tier-2 roughness cutoff
//! (`LARP_PT_REFLECT_ROUGH_MAX` in `0.5..=1.0`), and clears aliased tile pointers
//! before `sr_destroy` frees both arrays to prevent double-free crashes on reset
//! or exit.
//!
//! Safety invariants:
//! - Full-resolution mode is armed ONLY when all three detours (`sr_init_reset`,
//!   `sr_frame_update`, `sr_destroy`) are installed cleanly.
//! - Before writing any table row, all four tier shift triplets (`[[1;3],[1;3],[1;3],[0;3]]`),
//!   `sr_active_gi_tier` (`0..=3`), and `sr_upscale_mode` (`0` or `1`) are verified.
//! - Stock Vodka runs without `LARP_PT_DIFFUSE=1` (and without an explicit opt-in)
//!   install zero hooks and leave all reflection state untouched.

use std::sync::Mutex;
use std::sync::TryLockError;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use larp_game::hooks::PtReflections;

const ROW: usize = 0x100;
const SHIFT_OFF: usize = 0x20;
const STOCK_SHIFTS: [[u32; 3]; 4] = [[1; 3], [1; 3], [1; 3], [0; 3]];
const STOCK_Q2_ROUGH: [f32; 2] = [0.5, 0.75];
const SAFE_FULL_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    Auto,
    Pending,
    Full,
    Refused,
}

static REQUESTED_FULL: AtomicBool = AtomicBool::new(false);
static ROUGH_MAX_BITS: AtomicU32 = AtomicU32::new(0);
static DESTROY_GUARD_READY: AtomicBool = AtomicBool::new(false);
static FRAME_BASE: AtomicUsize = AtomicUsize::new(0);
static FRAME_TABLE: AtomicPtr<PtReflections> = AtomicPtr::new(std::ptr::null_mut());

struct Installed {
    base: usize,
    table: &'static PtReflections,
    checked: bool,
    table_ok: bool,
    q2_rough_ok: bool,
    state: State,
    rough_applied: Option<[f32; 4]>,
    said_tier_odd: bool,
    upscale_logged: Option<i32>,
}

static INSTALLED: Mutex<Option<Installed>> = Mutex::new(None);

fn installed() -> std::sync::MutexGuard<'static, Option<Installed>> {
    INSTALLED.lock().unwrap_or_else(|e| e.into_inner())
}

fn parse_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "full" => Some(true),
        "0" | "false" | "off" | "no" | "auto" => Some(false),
        _ => None,
    }
}

fn parse_rough_max(raw: &str) -> Option<Option<f32>> {
    let s = raw.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "" | "0" | "off" | "false" | "no") {
        return Some(None);
    }
    let v: f32 = s.parse().ok()?;
    (v.is_finite() && (0.5..=1.0).contains(&v)).then_some(Some(v))
}

fn rough_vec(max: f32) -> [f32; 4] {
    if max >= 0.999 {
        SAFE_FULL_ROUGH
    } else {
        [max, (max + 0.25).min(2.0), max, max]
    }
}

#[cfg(test)]
fn resolve_requested_full(
    pt_flag: Option<&str>,
    grid_flag: Option<&str>,
    pt_diffuse_on: bool,
) -> bool {
    if let Some(raw) = pt_flag {
        if let Some(v) = parse_bool_flag(raw) {
            return v;
        }
    }
    if let Some(raw) = grid_flag {
        if let Some(v) = parse_bool_flag(raw) {
            return v;
        }
    }
    pt_diffuse_on
}

/// Reads environment configuration once before hooks are installed.
///
/// Precedence for full-resolution (`1920x1088`) reflections:
/// 1. `LARP_PT_REFLECTION_FULL` (`1`/`full`/`on` vs `0`/`auto`/`off`)
/// 2. `LARP_REFLECTION_RESOLUTION` (`full` vs `auto`)
/// 3. Default: **enabled** whenever `LARP_PT_DIFFUSE=1`, disabled otherwise.
///
/// Optional Tier-2 (High) roughness cutoff override (`0.5..=1.0`, off by default):
/// `LARP_PT_REFLECT_ROUGH_MAX` (or `LARP_RT_REFLECT_ROUGH_MAX`).
pub fn read_env() {
    let pt = larp_gpu::pt_config::get();
    let grid_flag = std::env::var("LARP_REFLECTION_RESOLUTION").ok();
    let full = pt
        .reflections
        .reflection_full
        .or_else(|| grid_flag.as_deref().and_then(parse_bool_flag))
        .unwrap_or_else(|| pt.core.diffuse.is_on());
    REQUESTED_FULL.store(full, Ordering::Release);

    let rough_bits = if let Some(max) = pt.reflections.reflect_rough_max {
        max.to_bits()
    } else if let Ok(raw) = std::env::var("LARP_RT_REFLECT_ROUGH_MAX") {
        match parse_rough_max(&raw) {
            Some(Some(v)) => v.to_bits(),
            Some(None) => 0,
            None => {
                tracing::warn!(
                    value = %raw,
                    "pt reflections: ignoring invalid LARP_RT_REFLECT_ROUGH_MAX (expected 0.5..=1.0 or off)"
                );
                0
            }
        }
    } else {
        0
    };
    ROUGH_MAX_BITS.store(rough_bits, Ordering::Release);
}

/// Whether full-resolution reflections were requested for this session.
pub fn requested() -> bool {
    REQUESTED_FULL.load(Ordering::Acquire)
}

/// Optional Tier-2 roughness cutoff (`0.5..=1.0`) requested for full-res reflections.
pub fn reflect_rough_max() -> Option<f32> {
    let bits = ROUGH_MAX_BITS.load(Ordering::Acquire);
    (bits != 0).then(|| f32::from_bits(bits))
}

/// Registers the title image and hook table once `sr_init_reset` is detoured.
///
/// # Safety
/// `base` must be the mapped title image matching `table`.
pub unsafe fn hooked(base: usize, table: &'static PtReflections, update_ok: bool, destroy_ok: bool) {
    DESTROY_GUARD_READY.store(false, Ordering::Release);
    FRAME_TABLE.store(std::ptr::from_ref(table).cast_mut(), Ordering::Release);
    FRAME_BASE.store(base, Ordering::Release);
    let state = if !requested() {
        State::Auto
    } else if update_ok && destroy_ok {
        State::Pending
    } else {
        tracing::warn!(
            update_ok,
            destroy_ok,
            "pt reflections: full-resolution grid requires both sr_frame_update and sr_destroy hooks; staying on auto"
        );
        State::Refused
    };
    *installed() = Some(Installed {
        base,
        table,
        checked: false,
        table_ok: false,
        q2_rough_ok: false,
        state,
        rough_applied: None,
        said_tier_odd: false,
        upscale_logged: None,
    });
}

/// Called before the title's `sr_init_reset`.
pub fn before_sr_reset() {
    if let Some(inst) = installed().as_mut() {
        // SAFETY: `inst.base` and `inst.table` belong to the mapped title image.
        unsafe {
            if !inst.checked {
                inst.check_and_enable();
            }
            inst.apply_reflect_rough_max();
        }
    }
}

/// Called after the title's `sr_init_reset`.
pub fn after_sr_reset() {
    if let Some(inst) = installed().as_mut() {
        // SAFETY: `inst.base` and `inst.table` belong to the mapped title image.
        unsafe {
            inst.sync_direct_mode();
        }
    }
}

/// Called at the entry of `sr_frame_update` (once per frame on the render thread).
pub fn on_sr_frame_update() {
    let mut guard = match INSTALLED.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return,
    };
    let Some(inst) = guard.as_mut() else { return };
    if !inst.checked || !inst.table_ok {
        return;
    }
    // SAFETY: `inst.base` and `inst.table` belong to the mapped title image and were verified.
    unsafe {
        inst.sync_direct_mode();
    }
}

/// Called at the entry of `sr_destroy`: clears aliased full-res reflection tile
/// buffer and view pointers (`buf_a[i] == buf_b[i]`, `view_a[i] == view_b[i]`)
/// before the title frees both arrays, preventing a double-free on reset/exit.
pub fn before_sr_destroy() {
    if !DESTROY_GUARD_READY.load(Ordering::Acquire) {
        return;
    }
    let base = FRAME_BASE.load(Ordering::Acquire);
    let table = FRAME_TABLE.load(Ordering::Acquire);
    if base == 0 || table.is_null() {
        return;
    }
    // SAFETY: `base` and `table` belong to the live mapped title image on the teardown thread.
    unsafe {
        clear_aliased_tile_ptrs(base, &*table);
    }
}

unsafe fn clear_aliased_tile_ptrs(base: usize, t: &PtReflections) {
    // SAFETY: caller guarantees `base` is the mapped title image matching `t`.
    unsafe {
        let buf_a = (base + t.sr_tile_buf_a) as *mut u64;
        let view_a = (base + t.sr_tile_view_a) as *mut u64;
        let buf_b = (base + t.sr_tile_buf_b) as *const u64;
        let view_b = (base + t.sr_tile_view_b) as *const u64;
        let mut cleared = 0u32;
        for i in 0..3 {
            let a = buf_a.add(i).read_unaligned();
            if a != 0 && a == buf_b.add(i).read_unaligned() {
                buf_a.add(i).write_unaligned(0);
                cleared += 1;
            }
            let va = view_a.add(i).read_unaligned();
            if va != 0 && va == view_b.add(i).read_unaligned() {
                view_a.add(i).write_unaligned(0);
                cleared += 1;
            }
        }
        if cleared > 0 {
            tracing::info!(
                cleared,
                "pt reflections: cleared aliased reflection tile pointers before sr_destroy"
            );
        }
    }
}

impl Installed {
    unsafe fn get<T: Copy>(&self, rva: usize) -> T {
        unsafe { ((self.base + rva) as *const T).read_unaligned() }
    }

    unsafe fn put<T>(&self, rva: usize, v: T) {
        unsafe { ((self.base + rva) as *mut T).write_unaligned(v) }
    }

    unsafe fn check_and_enable(&mut self) {
        self.checked = true;
        let t = self.table;
        let shift_at = |tier: usize| t.tier_table + tier * ROW + SHIFT_OFF;
        // SAFETY: verified retail table RVAs in the mapped title image.
        let (shifts, tier, upscale, q2_rough) = unsafe {
            let shifts: [[u32; 3]; 4] = std::array::from_fn(|i| self.get(shift_at(i)));
            let tier = self.get::<i32>(t.sr_active_gi_tier);
            let upscale = self.get::<u8>(t.sr_upscale_mode);
            let q2_rough = self.get::<[f32; 2]>(t.q2_rough);
            (shifts, tier, upscale, q2_rough)
        };
        let tier_ok = (0..=3).contains(&tier);
        let upscale_ok = upscale <= 1;
        let shifts_ok = shifts == STOCK_SHIFTS;
        self.table_ok = tier_ok && upscale_ok && shifts_ok;
        self.q2_rough_ok = q2_rough == STOCK_Q2_ROUGH;

        if !self.table_ok {
            self.state = State::Refused;
            tracing::warn!(
                ?shifts,
                tier,
                upscale,
                "pt reflections: unexpected reflection table layout at first reset; staying on auto"
            );
            return;
        }
        DESTROY_GUARD_READY.store(true, Ordering::Release);

        if self.state != State::Pending {
            return;
        }
        // SAFETY: verified stock shifts above; write [0, 0, 0] to GI Medium (1) and High (2)
        // before the title allocates reflection targets. Low (0) and Ultra (3) keep their stock grid.
        unsafe {
            self.put(shift_at(1), [0u32; 3]);
            self.put(shift_at(2), [0u32; 3]);
        }
        self.state = State::Full;
        tracing::info!(
            "pt reflections: full-resolution (1920x1088) reflection grid enabled for GI Medium and High"
        );
    }

    unsafe fn apply_reflect_rough_max(&mut self) {
        let Some(max) = reflect_rough_max() else {
            return;
        };
        if self.state != State::Full || !self.q2_rough_ok {
            return;
        }
        let vec = rough_vec(max);
        // SAFETY: `q2_rough` was verified to hold stock `[0.5, 0.75]` at first reset.
        unsafe {
            self.put(self.table.q2_rough, vec);
        }
        if self.rough_applied != Some(vec) {
            self.rough_applied = Some(vec);
            tracing::info!(
                max,
                rough = ?vec,
                "pt reflections: Tier-2 roughness cutoff updated (LARP_PT_REFLECT_ROUGH_MAX)"
            );
        }
    }

    unsafe fn sync_direct_mode(&mut self) {
        if !self.table_ok {
            return;
        }
        let t = self.table;
        let tier_at = self.base + t.sr_active_gi_tier;
        if !tier_at.is_multiple_of(4) {
            return;
        }
        // SAFETY: verified aligned i32 and u8 globals in the mapped title image.
        let (tier_atom, upscale_atom) = unsafe {
            (
                AtomicI32::from_ptr(tier_at as *mut i32),
                AtomicU8::from_ptr((self.base + t.sr_upscale_mode) as *mut u8),
            )
        };
        let active_gi = tier_atom.load(Ordering::Relaxed);
        if !(0..=3).contains(&active_gi) {
            if !self.said_tier_odd {
                self.said_tier_odd = true;
                tracing::warn!(
                    active_gi,
                    "pt reflections: unexpected sr_active_gi_tier; leaving sr_upscale_mode untouched"
                );
            }
            return;
        }
        let direct = active_gi == 3 || (self.state == State::Full && matches!(active_gi, 1 | 2));
        let want = u8::from(!direct);
        let now = upscale_atom.load(Ordering::Relaxed);
        if now != want {
            if now <= 1 {
                upscale_atom.store(want, Ordering::Relaxed);
                if self.upscale_logged != Some(active_gi) {
                    self.upscale_logged = Some(active_gi);
                    tracing::info!(
                        active_gi,
                        upscale_mode = want,
                        "pt reflections: sr_upscale_mode synced (0 = full-res direct, 1 = half-res upscaler)"
                    );
                }
            } else if !self.said_tier_odd {
                self.said_tier_odd = true;
                tracing::warn!(
                    now,
                    "pt reflections: sr_upscale_mode is not 0 or 1; leaving untouched"
                );
            }
        }
        larp_gpu::set_full_reflections_indirect_split(direct);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_game::hooks::Function;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[repr(align(16))]
    struct FakeImage {
        mem: [u8; 0x600],
    }

    const FAKE_TABLE: PtReflections = PtReflections {
        sr_init_reset: Function { rva: 0, entry: &[], rip_relative: &[] },
        sr_frame_update: Function { rva: 0, entry: &[], rip_relative: &[] },
        sr_destroy: Function { rva: 0, entry: &[], rip_relative: &[] },
        tier_table: 0x000,
        q2_rough: 0x270,
        sr_active_gi_tier: 0x400,
        sr_upscale_mode: 0x408,
        sr_tile_buf_a: 0x420,
        sr_tile_view_a: 0x440,
        sr_tile_buf_b: 0x460,
        sr_tile_view_b: 0x480,
    };

    impl FakeImage {
        fn stock() -> Self {
            let mut img = Self { mem: [0u8; 0x600] };
            for (tier, shifts) in STOCK_SHIFTS.iter().enumerate() {
                img.put(tier * ROW + SHIFT_OFF, *shifts);
            }
            img.put(FAKE_TABLE.q2_rough, [0.5f32, 0.75, 0.5, 0.5]);
            img.put(FAKE_TABLE.sr_active_gi_tier, 2i32);
            img.put(FAKE_TABLE.sr_upscale_mode, 1u8);
            img
        }

        fn base(&mut self) -> usize {
            self.mem.as_mut_ptr() as usize
        }

        fn get<T: Copy>(&self, off: usize) -> T {
            unsafe { self.mem.as_ptr().add(off).cast::<T>().read_unaligned() }
        }

        fn put<T>(&mut self, off: usize, v: T) {
            unsafe { self.mem.as_mut_ptr().add(off).cast::<T>().write_unaligned(v) }
        }
    }

    fn reset_globals() {
        *installed() = None;
        REQUESTED_FULL.store(false, Ordering::Release);
        ROUGH_MAX_BITS.store(0, Ordering::Release);
        DESTROY_GUARD_READY.store(false, Ordering::Release);
        FRAME_BASE.store(0, Ordering::Release);
        FRAME_TABLE.store(std::ptr::null_mut(), Ordering::Release);
        larp_gpu::set_full_reflections_indirect_split(false);
    }

    #[test]
    fn default_full_res_follows_pt_diffuse_unless_overridden() {
        assert!(!resolve_requested_full(None, None, false));
        assert!(resolve_requested_full(None, None, true));
        assert!(!resolve_requested_full(Some("0"), None, true));
        assert!(!resolve_requested_full(Some("auto"), None, true));
        assert!(resolve_requested_full(Some("1"), None, false));
        assert!(resolve_requested_full(None, Some("full"), false));
        assert!(!resolve_requested_full(None, Some("auto"), true));
        assert!(resolve_requested_full(Some("1"), Some("auto"), false));
    }

    #[test]
    fn rough_max_parsing_and_non_degenerate_vectors() {
        assert_eq!(parse_rough_max("off"), Some(None));
        assert_eq!(parse_rough_max("0"), Some(None));
        assert_eq!(parse_rough_max("0.49"), None);
        assert_eq!(parse_rough_max("1.01"), None);
        assert_eq!(parse_rough_max("0.75"), Some(Some(0.75)));
        assert_eq!(parse_rough_max("1.0"), Some(Some(1.0)));

        let v1 = rough_vec(1.0);
        assert_eq!(v1, [1.0, 2.0, 1.0, 1.0]);
        assert!((v1[1] - v1[0]) >= 0.25);

        let v75 = rough_vec(0.75);
        assert_eq!(v75, [0.75, 1.0, 0.75, 0.75]);
        assert!((v75[1] - v75[0]) >= 0.25);
    }

    #[test]
    fn full_res_updates_medium_and_high_syncs_upscale_and_guards_destroy() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_globals();

        let mut img = FakeImage::stock();
        let base = img.base();
        REQUESTED_FULL.store(true, Ordering::Release);
        ROUGH_MAX_BITS.store(1.0f32.to_bits(), Ordering::Release);
        unsafe { hooked(base, &FAKE_TABLE, true, true) };

        before_sr_reset();
        assert_eq!(img.get::<[u32; 3]>(0 * ROW + SHIFT_OFF), [1, 1, 1], "Low stays half-res");
        assert_eq!(img.get::<[u32; 3]>(1 * ROW + SHIFT_OFF), [0, 0, 0], "Medium becomes full-res");
        assert_eq!(img.get::<[u32; 3]>(2 * ROW + SHIFT_OFF), [0, 0, 0], "High becomes full-res");
        assert_eq!(img.get::<[u32; 3]>(3 * ROW + SHIFT_OFF), [0, 0, 0], "Ultra stays full-res");
        assert_eq!(img.get::<[f32; 4]>(FAKE_TABLE.q2_rough), [1.0, 2.0, 1.0, 1.0]);

        after_sr_reset();
        assert_eq!(img.get::<u8>(FAKE_TABLE.sr_upscale_mode), 0, "High tier uses direct path");

        // Simulate a title timecycle tick resetting upscale_mode back to 1.
        img.put(FAKE_TABLE.sr_upscale_mode, 1u8);
        on_sr_frame_update();
        assert_eq!(img.get::<u8>(FAKE_TABLE.sr_upscale_mode), 0, "Frame update restores direct path");

        // Switching to Low (tier 0) puts half-res upscaler back.
        img.put(FAKE_TABLE.sr_active_gi_tier, 0i32);
        on_sr_frame_update();
        assert_eq!(img.get::<u8>(FAKE_TABLE.sr_upscale_mode), 1, "Low tier uses half-res upscaler");

        // Aliased tile pointers are cleared before sr_destroy frees both arrays; distinct ones stay.
        img.put(FAKE_TABLE.sr_tile_buf_a, [0x1111u64, 0x2222, 0]);
        img.put(FAKE_TABLE.sr_tile_buf_b, [0x1111u64, 0x3333, 0]);
        img.put(FAKE_TABLE.sr_tile_view_a, [0xAAAAu64, 0xBBBB, 0xCCCC]);
        img.put(FAKE_TABLE.sr_tile_view_b, [0xAAAAu64, 0xDDDD, 0xCCCC]);
        before_sr_destroy();
        assert_eq!(img.get::<[u64; 3]>(FAKE_TABLE.sr_tile_buf_a), [0, 0x2222, 0]);
        assert_eq!(img.get::<[u64; 3]>(FAKE_TABLE.sr_tile_view_a), [0, 0xBBBB, 0]);

        reset_globals();
    }

    #[test]
    fn missing_destroy_hook_refuses_full_resolution() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_globals();

        let mut img = FakeImage::stock();
        let base = img.base();
        REQUESTED_FULL.store(true, Ordering::Release);
        unsafe { hooked(base, &FAKE_TABLE, true, false) };

        before_sr_reset();
        assert_eq!(img.get::<[u32; 3]>(1 * ROW + SHIFT_OFF), [1, 1, 1]);
        assert_eq!(img.get::<[u32; 3]>(2 * ROW + SHIFT_OFF), [1, 1, 1]);
        after_sr_reset();
        assert_eq!(img.get::<u8>(FAKE_TABLE.sr_upscale_mode), 1);

        reset_globals();
    }
}
