//! Optional exact-bytecode overlay for the three high-work directional classes.
//! No lookup by render size or camera position.
use std::sync::Arc;

const ACTIVE: [&str; 3] = ["be6ce5d849d51127", "922e1d0ee1e19a85", "804b342cb4b9d1e9"];
const SOLAR_OFFSET: u32 = 33280 / 4;
const _: () = assert!(
    SOLAR_OFFSET >= super::SUN_CLASS_FIRST + 128
        && SOLAR_OFFSET + 128 <= super::POSITION_COUNTS_AT
        && SOLAR_OFFSET + 128 <= super::COUNTS_DWORDS
);

pub(super) fn is_active(hash: &str) -> bool {
    ACTIVE.contains(&hash)
}

fn proof(text: &str, hash: &str, mode: u8, before: &str) -> Option<(bool, blake3::Hash)> {
    if !(3..=4).contains(&mode) || !ACTIVE.contains(&hash) || text.len() > 2048 {
        return None;
    }
    let mut found = None;
    let mut seen = 0u8;
    for line in text.lines() {
        let mut t = line.split_ascii_whitespace();
        let key = t.next()?;
        let kind = t.next()?;
        let from = t.next()?;
        let to = t.next()?;
        if t.next().is_some() {
            return None;
        }
        let bit = 1u8 << ACTIVE.iter().position(|&k| key == k)?;
        if seen & bit != 0 {
            return None;
        }
        seen |= bit;
        let ray = match kind {
            "probe" => false,
            "dxr" if mode == 4 => true,
            k if mode==4 && key==super::pt_solar_far::PROGRAM
                && super::pt_solar_far::matches_kind(k,to) && text.lines().count()==1 => true,
            _ => return None,
        };
        let dest = blake3::Hash::from_hex(to).ok()?;
        if key == hash && from == before {
            found = Some((ray, dest));
        }
    }
    found
}

pub(super) fn shader(
    dir: &std::path::Path,
    hash: &str,
    before: &str,
    mode: u8,
) -> Option<(Arc<[u8]>, bool)> {
    let dir = dir.join("sun-active");
    let text = std::fs::read_to_string(dir.join("manifest.txt")).ok()?;
    let (ray, expected) = proof(&text, hash, mode, before)?;
    let bytes = std::fs::read(dir.join(format!("{hash}.dxil"))).ok()?;
    if bytes.len() < 32
        || bytes.len() > 4 * 1024 * 1024
        || !bytes.starts_with(b"DXBC")
        || blake3::hash(&bytes) != expected
    {
        return None;
    }
    let declared=matches!(text.split_ascii_whitespace().nth(1),Some("far"|"far-control"|"far-pilot"));
    if declared!=super::pt_solar_far::profile(hash,&bytes) { return None; }
    let cfg = crate::pt_config::get();
    if declared && (!cfg.live_window.hidden.is_on() ||
        cfg.material_queue.recover_materials.is_present() ||
        !crate::pt_material::solar_current_pack()){return None;}
    Some((bytes.into(), ray))
}

pub(super) fn read(rr: u64, ready: &super::Ready) {
    // SAFETY: 128 aligned words beyond the tile counters, within the live
    // host count allocation. Approximate monitoring only, never a sync point.
    let words: [u32; 128] = std::array::from_fn(|i| unsafe {
        std::ptr::read_volatile((ready.counts_data as *const u32).add(SOLAR_OFFSET as usize + i))
    });
    tracing::info!(rr, ?words, "PT_SOLAR sample");
    super::pt_solar_far::observe(rr);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pt_solar_identity_and_abi_fail_closed() {
        let before = blake3::hash(b"source").to_string();
        let after = blake3::hash(b"dest");
        let k = ACTIVE[0];
        let row = format!("{k} probe {before} {after}");
        assert_eq!(proof(&row, k, 3, &before), Some((false, after)));
        assert_eq!(proof(&row, k, 4, &before), Some((false, after)));
        assert!(proof(&row, k, 2, &before).is_none());
        let ray = row.replace("probe", "dxr");
        assert_eq!(proof(&ray, k, 4, &before), Some((true, after)));
        for bad in [
            ray,
            format!("{row}\n{row}"),
            format!("{row} x"),
            row.replace("probe", "bad"),
            row.replace(k, "1234"),
            row.replace(&after.to_string(), "bad"),
        ] {
            assert!(proof(&bad, k, 3, &before).is_none());
        }
        assert!(proof(&row, ACTIVE[1], 3, &before).is_none());
        assert!(proof(&row, k, 3, "mismatch").is_none());
    }
}
