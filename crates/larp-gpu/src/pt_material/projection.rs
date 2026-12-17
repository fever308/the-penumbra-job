//! Projection requests are lookup hints from fence-completed GPU snapshots.
//! They never authorize a sample. Each hinted slot must be rechecked against
//! this recording's heap, current epoch, exact type, shape and sampler.
#[derive(Clone, Copy, Default)]
pub(crate) struct Requests {
    serial: u64,
    len: usize,
    entries: [(u32, u32, u32); 10],
}
impl Requests {
    pub(crate) fn hints(&self) -> &[(u32, u32, u32)] {
        &self.entries[..self.len]
    }
    fn decode(&mut self, words: &[u32]) -> bool {
        if words.len() != 256 {
            return false;
        }
        for ping in words.chunks_exact(128) {
            if ping[41..47].iter().copied().fold(0u32, u32::wrapping_add) != ping[33]
                || ping[34] > ping[33]
            {
                return false;
            }
            for j in 0..5 {
                let v = ping[35 + j];
                if v == 0 && ping[41 + j] == 0 {
                    continue;
                }
                let id = v & 0x00ff_ffff;
                let shape = (v >> 29) & 3;
                let kind = (v >> 24) & 3;
                let second = (v >> 26) & 1;
                if v >> 31 != 1 || id == 0 || kind >= 3 || shape != (if kind == 1 { 1 } else { 2 })
                {
                    return false;
                }
                let code = if kind == 1 { 2 - second } else { 3 + second };
                if let Some((_, other, codes)) =
                    self.entries[..self.len].iter_mut().find(|d| d.0 == id)
                {
                    if *other != shape {
                        return false;
                    }
                    *codes |= 1u32 << code;
                } else {
                    self.entries[self.len] = (id, shape, 1u32 << code);
                    self.len += 1;
                }
            }
        }
        true
    }
    pub(crate) fn update(&mut self, serial: u64, words: &[u32]) -> bool {
        if serial <= self.serial {
            return false;
        }
        self.serial = serial;
        self.len = 0;
        if !self.decode(words) {
            self.len = 0;
            return false;
        }
        true
    }
}

static REQUESTS: std::sync::Mutex<Requests> = std::sync::Mutex::new(Requests {
    serial: 0,
    len: 0,
    entries: [(0, 0, 0); 10],
});
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::pt_config::get().diagnostics.projection_proof.is_on()
            || !super::region()
            || super::near()
        {
            return false;
        }
        let Some(root) = std::env::var_os("LARP_SHADER_REPLACE") else {
            return false;
        };
        std::fs::read(std::path::PathBuf::from(root).join("pt-native/projected-v1"))
            .is_ok_and(|v| v == b"fenced-request-v1")
    })
}
pub(crate) fn current() -> Option<Requests> {
    if !enabled() {
        return None;
    }
    REQUESTS.lock().ok().map(|x| *x)
}
pub(crate) fn observe(serial: u64, words: &[u32]) {
    if !enabled() {
        return;
    }
    if let Ok(mut r) = REQUESTS.lock() {
        let valid = r.update(serial, words);
        if crate::pt::trace() {
            tracing::info!(serial,valid,entries=?r.hints(),"PT_PROJECTION fenced");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pt_projection_capability_requires_pack_and_observed_identity() {
        let mut state = Requests::default();
        let mut input = [0u32; 256];
        input[33] = 3;
        input[35] = 0xB1000042;
        input[41] = 1;
        input[36] = 0xBD000042;
        input[42] = 1;
        input[37] = 0xC2000051;
        input[43] = 1;
        assert!(state.update(1, &input));
        assert_eq!(state.hints(), &[(66, 1, 6), (81, 2, 8)]);
        assert!(!state.update(0, &[0; 256]));
        assert!(!state.update(1, &[0; 256]));
        assert_eq!(state.hints().len(), 2);
        assert!(state.update(2, &[0; 256]));
        assert!(state.hints().is_empty());
    }
    #[test]
    fn pt_projection_reject_foreign_counter_layout() {
        for invalid in [
            0, 0x21000001, 0xA1000000, 0xC1000001, 0xA3000001, 0xE1000042,
        ] {
            let mut s = Requests::default();
            let mut a = [0u32; 256];
            a[33] = 1;
            a[35] = invalid;
            a[41] = 1;
            assert!(!s.update(1, &a));
            assert!(s.hints().is_empty());
        }
        let mut s = Requests::default();
        let mut a = [0u32; 256];
        a[33] = 1;
        a[35] = 0xA1000042;
        a[41] = 1;
        assert!(s.update(1, &a));
        a[161] = 11; // partial or unrelated second bank
        assert!(!s.update(2, &a));
        assert!(s.hints().is_empty());
    }
    #[test]
    fn pt_projection_collect_both_banks_and_dedupe() {
        let mut s = Requests::default();
        let mut a = [0u32; 256];
        for i in 0..10usize {
            let base = (i / 5) * 128;
            let slot = i % 5;
            a[base + 35 + slot] = 0xB1000100 + i as u32;
            a[base + 41 + slot] = 6;
            a[base + 33] += 6;
        }
        assert!(s.update(1, &a));
        assert_eq!(s.hints().len(), 10);
        assert_eq!(s.hints()[9], (265, 1, 4));
        a[128 + 35] = 0xA1000100;
        assert!(s.update(2, &a));
        assert_eq!(s.hints().len(), 9);
        a[128 + 35] = 0xC0000100; // incompatible shape sharing a slot
        assert!(!s.update(3, &a));
        assert!(s.hints().is_empty());
    }
}
