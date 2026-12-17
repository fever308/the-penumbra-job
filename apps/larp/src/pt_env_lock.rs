//! Strictly opt-in deterministic Time-of-Day and Weather lock for PT lab runs
//! and reproducible A/B captures.
//!
//! When neither `LARP_PT_LOCK_TIME`, `LARP_PT_LOCK_WEATHER`, nor `LARP_PT_LOG_ENV`
//! is set, this module stays completely inert (zero title writes).
//!
//! Environment variables:
//! - `LARP_PT_LOCK_TIME`: `HH`, `HH:MM`, or `HH:MM:SS` (`00:00:00`..`23:59:59`).
//!   Locks the title's `DateTime` clock and sets `clock_paused_flag = 1`.
//! - `LARP_PT_LOCK_WEATHER`: weather type index (`0..=255`) or named base alias
//!   (`extrasunny`=0, `clear`=1, `clouds`=2, `smog`=3, `foggy`=4, `overcast`=5,
//!   `drizzle`=7, `rain`=8, `thunder`=10, `hurricane`=11, `shower`=12).
//!   Locks `force_type_idx`, `override_type_idx`, `freeze_weather = 1`, and
//!   clears any active overtime transition (`over_type_idx = -1`).
//! - `LARP_PT_LOG_ENV=1`: logs the observed clock and active weather blend once
//!   gameplay starts (plus base weather type kind hashes `0..17`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use larp_game::hooks::{Weather, WeatherGlobals};

const IMAGE: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const WEATHER_TYPE_COUNT: usize = 0x0AB4_5E80;
const WEATHER_TYPES_PTR: usize = 0x0AB4_5EB8;
const PREV_TYPE_IDX: usize = 0x0AB4_6190;
const NEXT_TYPE_IDX: usize = 0x0AB4_6194;
const INTERP: usize = 0x0AB4_6198;
const TYPE_STRIDE: usize = 0x38;
const TYPE_KIND: usize = 0x30;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct DateTime {
    weekday: i32,
    day: i32,
    month: i32,
    year: i32,
    hour: i32,
    minute: i32,
    second: i32,
    ms: i32,
}

const _: () = assert!(std::mem::size_of::<DateTime>() == 32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LockedTime {
    hour: i32,
    minute: i32,
    second: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Config {
    time: Option<LockedTime>,
    weather: Option<i32>,
    log_env: bool,
}

impl Config {
    fn active(self) -> bool {
        self.time.is_some() || self.weather.is_some() || self.log_env
    }
}

struct Site {
    base: usize,
    globals: WeatherGlobals,
    lock_mutex: usize,
    unlock_mutex: usize,
    cfg: Config,
}

static SITE: OnceLock<Site> = OnceLock::new();
static LOGGED_ONCE: AtomicBool = AtomicBool::new(false);
static LOGGED_LOCK: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
fn parse_time(raw: &str) -> Option<LockedTime> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
        return None;
    }
    let parts: Vec<&str> = s.split(':').collect();
    if parts.is_empty() || parts.len() > 3 {
        return None;
    }
    let hour: i32 = parts[0].parse().ok()?;
    let minute: i32 = if parts.len() >= 2 { parts[1].parse().ok()? } else { 0 };
    let second: i32 = if parts.len() == 3 { parts[2].parse().ok()? } else { 0 };
    if (0..24).contains(&hour) && (0..60).contains(&minute) && (0..60).contains(&second) {
        Some(LockedTime { hour, minute, second })
    } else {
        None
    }
}

#[cfg(test)]
fn parse_weather(raw: &str) -> Option<i32> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || matches!(s.as_str(), "off" | "none" | "dynamic") {
        return None;
    }
    if let Ok(n) = s.parse::<i32>() {
        return (0..=255).contains(&n).then_some(n);
    }
    match s.as_str() {
        "extrasunny" | "sunny" => Some(0),
        "clear" => Some(1),
        "clouds" | "cloudy" => Some(2),
        "smog" => Some(3),
        "foggy" | "fog" => Some(4),
        "overcast" => Some(5),
        "drizzle" => Some(7),
        "rain" => Some(8),
        "thunder" | "thunderstorm" => Some(10),
        "hurricane" | "tropicalstorm" => Some(11),
        "shower" | "showers" => Some(12),
        _ => None,
    }
}

fn read_config() -> Config {
    let env_lock = &larp_gpu::pt_config::get().env_lock;
    Config {
        time: env_lock.lock_time.map(|t| LockedTime {
            hour: i32::from(t.hour),
            minute: i32::from(t.minute),
            second: i32::from(t.second),
        }),
        weather: env_lock.lock_weather.map(i32::from),
        log_env: env_lock.log_env.is_on(),
    }
}

fn clock_is_valid(c: &DateTime) -> bool {
    c.year >= 1970
        && (0..12).contains(&c.month)
        && (1..=31).contains(&c.day)
        && (0..24).contains(&c.hour)
        && (0..60).contains(&c.minute)
        && (0..60).contains(&c.second)
}

unsafe fn get<T: Copy>(addr: usize) -> T {
    unsafe { (addr as *const T).read_unaligned() }
}

unsafe fn put<T>(addr: usize, v: T) {
    unsafe { (addr as *mut T).write_unaligned(v) }
}

/// Configures the opt-in PT time-of-day / weather lock before title threads start.
pub(crate) fn install(hash: &str, base: usize, size: usize) {
    let cfg = read_config();
    if !cfg.active() {
        return;
    }
    if hash != IMAGE {
        tracing::warn!("pt env lock: unsupported title build; ignoring lock");
        return;
    }
    let Some(w): Option<Weather> = larp_game::hooks::hooks(hash).and_then(|h| h.weather) else {
        tracing::warn!("pt env lock: missing weather hook table; ignoring lock");
        return;
    };
    let g = w.globals;
    let bounds_ok = [
        (g.clock, 32),
        (g.clock_paused_flag, 1),
        (g.force_type_idx, 4),
        (g.override_type_idx, 4),
        (g.over_type_idx, 4),
        (g.freeze_weather, 1),
        (g.script_mutex, 8),
        (WEATHER_TYPE_COUNT, 4),
        (WEATHER_TYPES_PTR, 8),
        (PREV_TYPE_IDX, 4),
        (NEXT_TYPE_IDX, 4),
        (INTERP, 4),
    ]
    .into_iter()
    .all(|(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size));
    if !bounds_ok {
        tracing::warn!("pt env lock: global RVAs out of mapped image bounds; ignoring lock");
        return;
    }
    let _ = SITE.set(Site {
        base,
        globals: g,
        lock_mutex: w.calls.lock_mutex,
        unlock_mutex: w.calls.unlock_mutex,
        cfg,
    });
    tracing::info!(
        time = ?cfg.time,
        weather = ?cfg.weather,
        log_env = cfg.log_env,
        "pt env lock: armed on weather update thread"
    );
}

/// Runs synchronously on the title weather thread from `rain::tick()`.
///
/// # Safety
/// Must be called only on the title's weather update thread while the mapped image
/// is live.
pub(crate) unsafe fn tick() {
    let Some(site) = SITE.get() else { return };
    let base = site.base;
    let g = &site.globals;
    // SAFETY: bounds checked at `install()`, running synchronously on the weather thread.
    unsafe {
        let mut clk = get::<DateTime>(base + g.clock);
        if !clock_is_valid(&clk) {
            return;
        }
        let type_count = get::<u32>(base + WEATHER_TYPE_COUNT);
        if (site.cfg.log_env || site.cfg.weather.is_some() || site.cfg.time.is_some())
            && !LOGGED_ONCE.swap(true, Ordering::AcqRel)
        {
            let prev = get::<i32>(base + PREV_TYPE_IDX);
            let next = get::<i32>(base + NEXT_TYPE_IDX);
            let interp = get::<f32>(base + INTERP);
            let force = get::<i32>(base + g.force_type_idx);
            let ov = get::<i32>(base + g.override_type_idx);
            let mut kinds = String::new();
            let table_ptr = get::<usize>(base + WEATHER_TYPES_PTR);
            if table_ptr >= 0x10000 && type_count > 0 && type_count <= 512 {
                let n = type_count.min(17) as usize;
                for i in 0..n {
                    let kind = get::<u32>(table_ptr + i * TYPE_STRIDE + TYPE_KIND);
                    if !kinds.is_empty() {
                        kinds.push(',');
                    }
                    use std::fmt::Write;
                    let _ = write!(&mut kinds, "{i}:0x{kind:08x}");
                }
            }
            tracing::info!(
                time = %format!("{:02}:{:02}:{:02}", clk.hour, clk.minute, clk.second),
                prev,
                next,
                interp,
                force,
                override_idx = ov,
                type_count,
                base_kinds = %kinds,
                "pt env lock: initial world environment observed"
            );
        }

        let mut applied_time = false;
        if let Some(t) = site.cfg.time {
            if clk.hour != t.hour || clk.minute != t.minute || clk.second != t.second || clk.ms != 0 {
                clk.hour = t.hour;
                clk.minute = t.minute;
                clk.second = t.second;
                clk.ms = 0;
                put(base + g.clock, clk);
            }
            put::<u8>(base + g.clock_paused_flag, 1);
            applied_time = true;
        }

        let mut applied_weather = false;
        if let Some(w_idx) = site.cfg.weather {
            if type_count > 0 && (w_idx as u32) < type_count {
                let lock_fn: extern "system" fn(usize) = std::mem::transmute(base + site.lock_mutex);
                let unlock_fn: extern "system" fn(usize) = std::mem::transmute(base + site.unlock_mutex);
                lock_fn(base + g.script_mutex);
                put::<i32>(base + g.over_type_idx, -1);
                put::<u8>(base + g.persist_after_over, 0);
                put::<u8>(base + g.release_pending, 0);
                put::<i32>(base + g.force_type_idx, w_idx);
                put::<i32>(base + g.override_type_idx, w_idx);
                put::<u8>(base + g.freeze_weather, 1);
                put::<i32>(base + PREV_TYPE_IDX, w_idx);
                put::<i32>(base + NEXT_TYPE_IDX, w_idx);
                put::<f32>(base + INTERP, 0.0);
                unlock_fn(base + g.script_mutex);
                applied_weather = true;
            }
        }

        if (applied_time || applied_weather) && !LOGGED_LOCK.swap(true, Ordering::AcqRel) {
            tracing::info!(
                time = ?site.cfg.time,
                weather = ?site.cfg.weather,
                type_count,
                "pt env lock: locked deterministic time/weather"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_time_and_weather_specs_cleanly() {
        assert_eq!(parse_time("13"), Some(LockedTime { hour: 13, minute: 0, second: 0 }));
        assert_eq!(parse_time("13:30"), Some(LockedTime { hour: 13, minute: 30, second: 0 }));
        assert_eq!(parse_time("23:45:12"), Some(LockedTime { hour: 23, minute: 45, second: 12 }));
        assert_eq!(parse_time("00:00"), Some(LockedTime { hour: 0, minute: 0, second: 0 }));
        assert_eq!(parse_time("24:00"), None);
        assert_eq!(parse_time("12:60"), None);
        assert_eq!(parse_time("off"), None);
        assert_eq!(parse_time(""), None);

        assert_eq!(parse_weather("extrasunny"), Some(0));
        assert_eq!(parse_weather("clear"), Some(1));
        assert_eq!(parse_weather("CLOUDS"), Some(2));
        assert_eq!(parse_weather("overcast"), Some(5));
        assert_eq!(parse_weather("rain"), Some(8));
        assert_eq!(parse_weather("thunder"), Some(10));
        assert_eq!(parse_weather("14"), Some(14));
        assert_eq!(parse_weather("256"), None);
        assert_eq!(parse_weather("-1"), None);
        assert_eq!(parse_weather("dynamic"), None);
        assert_eq!(parse_weather("bogus"), None);
    }

    #[test]
    fn validates_datetime_ranges() {
        let ok = DateTime { weekday: 1, day: 15, month: 5, year: 2026, hour: 13, minute: 0, second: 0, ms: 0 };
        assert!(clock_is_valid(&ok));
        assert!(!clock_is_valid(&DateTime::default()));
        assert!(!clock_is_valid(&DateTime { hour: 24, ..ok }));
    }
}
