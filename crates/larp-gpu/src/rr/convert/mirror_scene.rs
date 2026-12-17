//! Only the optional private scene audit uses this data. The original 48-word
//! depth header and its payload are preserved in their own file.
use super::{Guides, OnceLock};
use crate::dlssfg::Camera;

pub(super) const DXIL: &[u8] = include_bytes!("mirror_scene.dxil");
const MAGIC: u32 = 0x314e4353;
const GRID: [usize; 2] = [24, 14];
const N: usize = GRID[0] * GRID[1];
const STRIDE: usize = 224;
pub(super) const SIZE: usize = STRIDE * N;
const _: () = assert!(super::BYTES == 41472 && super::BYTES + SIZE == 116736);

// A second hidden observation compares exactly the same directions at the
// early witness and at the late distance pass. Both sides use zero origin.
// A paired shader is never bound to a base-size scene UAV.
pub(super) const PAIR_SIZE: usize = 128 + 96 * 16;
const _: () = assert!(PAIR_SIZE == 1664);
pub(super) fn paired() -> bool {
    enabled() && crate::pt_material::paired_profile()
}
pub(super) fn selected_code() -> Option<&'static [u8]> {
    if !paired() {
        return Some(DXIL);
    }
    let bytes = include_bytes!("mirror_scene_paired.dxil");
    let ref_hash =
        blake3::Hash::from_hex("b7f56e298274cd4255eda40fc5a350f38a566e0db70dcf477a9abe0bf7f6cb7d")
            .ok()?;
    (blake3::hash(bytes) == ref_hash).then_some(bytes)
}
fn valid_pair(id: u32, frame: u32, bytes: &[u8]) -> bool {
    if bytes.len() != PAIR_SIZE || id == 0 || id > 224 || frame == 0 {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    let keys = [
        0x31535052,
        id,
        frame,
        MAGIC,
        1,
        96,
        16,
        128,
        0xc0,
        0x201,
        0.125f32.to_bits(),
        63.875f32.to_bits(),
        0x31425543,
    ];
    keys.iter().enumerate().all(|(i, &v)| word(i) == v)
        && (13..31).all(|i| word(i) == 0)
        && word(31) == id
        && (0..96).all(|i| word(32 + 4 * i) == id && ((word(33 + 4 * i) >> 24) & 127) == i as u32)
}
impl Audit {
    pub(super) fn save_pair(
        &self,
        path: &std::path::Path,
        header: &[u32; 48],
        bytes: &[u8],
    ) -> std::io::Result<()> {
        use std::io::Write;
        let id = self.data[0];
        if header[1] != id
            || self.data[1] != MAGIC
            || header[2] != self.data[2]
            || !valid_pair(id, header[2], bytes)
        {
            tracing::warn!(id, "PT_PAIR invalid or incomplete scene stamps");
            return Ok(());
        }
        let mut out = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path.with_file_name(format!("paired-{id:03}.bin")))?;
        out.write_all(&header.map(u32::to_le_bytes).concat())?;
        out.write_all(&self.data.map(u32::to_le_bytes).concat())?;
        out.write_all(bytes)
    }
}

#[test]
fn require_all_96_stamps_no_collisions_or_partial_scene() {
    let mut v = [0u32; 416];
    v[..13].copy_from_slice(&[
        0x31535052,
        56,
        3050,
        MAGIC,
        1,
        96,
        16,
        128,
        0xc0,
        0x201,
        0.125f32.to_bits(),
        63.875f32.to_bits(),
        0x31425543,
    ]);
    v[31] = 56;
    for i in 0..96 {
        v[32 + 4 * i] = 56;
        v[33 + 4 * i] = (i as u32) << 24 | (i as u32 & 1) << 31;
    }
    let bytes = v.map(u32::to_le_bytes).concat();
    assert!(valid_pair(56, 3050, &bytes));
    assert!(!valid_pair(56, 3050, &bytes[..PAIR_SIZE - 4]));
    assert!(!valid_pair(56, 3051, &bytes));
    assert!(!valid_pair(57, 3050, &bytes));
    for i in (0..32)
        .chain((32..416).step_by(4))
        .chain((33..416).step_by(4))
    {
        let mut bad = bytes.clone();
        bad[4 * i + 3] ^= if i == 31 { 0x80 } else { 1 };
        assert!(!valid_pair(56, 3050, &bad), "{i}");
    }
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let cfg = crate::pt_config::get();
        cfg.diagnostics.rr_scene_audit.is_on()
            && cfg.diagnostics.rr_depth_audit.is_on()
            && cfg.ray_reconstruction.raster.is_on()
            && cfg.live_window.hidden.is_on()
            && !cfg.ray_reconstruction.viewport.is_on()
            && super::raster_enabled()
            && super::depth_dir().is_some()
    })
}

// Four scalar stamp values and three float4 records fit in a 16-word b1.
// The final 16 words stay on the host. The camera and derived translation
// come from the very same viewport read as the existing PT_VIEW log.
pub(super) struct Audit {
    pub(super) data: [u32; 32],
}
impl Audit {
    pub(super) fn root(&self) -> [u32; 16] {
        std::array::from_fn(|i| self.data[i])
    }
    pub(super) fn save(
        &self,
        path: &std::path::Path,
        header: &[u32; 48],
        bytes: &[u8],
    ) -> std::io::Result<()> {
        use std::io::Write;
        let id = self.data[0];
        if bytes.len() != SIZE || header[1] != id || header[2] != self.data[2] {
            return Ok(());
        }
        // A list may have been dropped without submission. Require every
        // lane and every ray to carry the exact allocation serial.
        for (i, slot) in bytes.chunks_exact(STRIDE).enumerate() {
            if slot[..4] != id.to_le_bytes()
                || slot[4..8] != (i as u32).to_le_bytes()
                || slot[8..12] != header[2].to_le_bytes()
                || slot[12..16] != MAGIC.to_le_bytes()
                || (0..6).any(|j| slot[60 + j * 32..64 + j * 32] != id.to_le_bytes())
            {
                tracing::warn!(id, i, "PT scene incomplete frame discarded");
                return Ok(());
            }
        }
        let out = path.with_file_name(format!("scene-{id:03}.bin"));
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(out)?;
        f.write_all(&header.map(u32::to_le_bytes).concat())?;
        f.write_all(&self.data.map(u32::to_le_bytes).concat())?;
        f.write_all(bytes)
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn prepare(
    g: &Guides,
    raw: [u32; 24],
    cam: Camera,
    id: u32,
    routes: u32,
) -> Option<Audit> {
    let f = g.pt.frame;
    let v = g.view?;
    if !enabled()
        || !g.pt.lens_applied
        || g.pt.ray_report.status != "xy"
        || g.pt.ray_report.depth != "same"
        || !(1..=224).contains(&id)
        || f == 0
        || f > u64::from(u32::MAX)
        || raw[3] != 213
        || raw[0] < 192
        || raw[1] < 108
        || raw[0] > 16384
        || raw[1] > 16384
        || !cam.matrix.iter().flatten().all(|x| x.is_finite())
        || ![cam.near, cam.far, cam.fov_degrees, cam.aspect]
            .iter()
            .all(|x| x.is_finite())
        || !(0.0 < cam.near
            && cam.near < cam.far
            && (1.0..177.0).contains(&cam.fov_degrees)
            && (0.1..10.0).contains(&cam.aspect))
    {
        return None;
    }
    let q = raw.map(f32::from_bits);
    let tan = (cam.fov_degrees.to_radians() * 0.5).tan();
    let close = |a: f32, b: f32| (a / b - 1.0).abs() <= 0.001;
    if !close(q[6], cam.near)
        || !close(q[7], cam.far)
        || !close(q[11], tan * cam.aspect)
        || !close(q[15], tan)
        || !(q[4].abs() <= 0.5001 && q[5].abs() <= 0.5001)
    {
        return None;
    }
    let [r, u, b, p] = cam.matrix.map(|a| [a[0], a[1], a[2]]);
    let old = [
        [q[8], q[9], q[10]],
        [q[12], q[13], q[14]],
        [q[16], q[17], q[18]],
    ];
    let det = dot(
        [
            r[1] * u[2] - r[2] * u[1],
            r[2] * u[0] - r[0] * u[2],
            r[0] * u[1] - r[1] * u[0],
        ],
        b,
    );
    if (det - 1.0).abs() > 0.001
        || [r, u, b]
            .into_iter()
            .enumerate()
            .any(|(i, a)| (dot(a, a) - 1.0).abs() > 0.001 || dot(a, old[i]) < 0.95)
        || [dot(r, u), dot(u, b), dot(b, r)]
            .iter()
            .any(|x| x.abs() > 0.001)
    {
        return None;
    }
    // View.position is title CB0[12], i.e. MINUS the old world camera.
    let delta: [f32; 3] = std::array::from_fn(|i| p[i] + v.position[i]);
    if !dot(delta, delta).is_finite() || dot(delta, delta) > 16.0 {
        return None;
    }
    let mut data = [0u32; 32];
    data[..4].copy_from_slice(&[id, MAGIC, f as u32, N as u32]);
    for (i, axis) in [r, u, b].into_iter().enumerate() {
        data[4 + 4 * i..8 + 4 * i]
            .copy_from_slice(&[axis[0], axis[1], axis[2], delta[i]].map(f32::to_bits));
    }
    data[16..20].copy_from_slice(&[GRID[0] as u32, GRID[1] as u32, STRIDE as u32, 6]);
    data[20..24].copy_from_slice(&[p[0], p[1], p[2], 1.0].map(f32::to_bits));
    data[24..28]
        .copy_from_slice(&[cam.near, cam.far, cam.fov_degrees, cam.aspect].map(f32::to_bits));
    data[28..32].copy_from_slice(&[
        routes,
        g.pt.bound as u32,
        g.pt.material_frame.unwrap_or(0) as u32,
        SIZE as u32,
    ]);
    Some(Audit { data })
}
