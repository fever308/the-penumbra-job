//! Pass ownership diagnostic for the hidden lab. The shader records C, A, B
//! samples in a private hole of the verified wide-queue layout. No readback
//! buffer can be reused by another list. Replayed commands retire only once.
use super::*;
use std::sync::atomic::AtomicU32;
const SIZE: usize = 0x1_0000;
const BASE: u64 = PT_NEAR_BASE + 0x003f_4000;
const _: () = assert!(0x0030_4000 + 24576 * 10 * 4 == 0x003f_4000);
const _: () = assert!(BASE + SIZE as u64 == PT_NEAR_BASE + 0x0040_4000);
const _: () = assert!(0x5400 * 2 + 128 + 1296 * 16 <= SIZE);
struct Sample {
    buf: ID3D12Resource,
    path: std::path::PathBuf,
    head: [u32; 48],
    proof: [u32; 8],
    paired: Option<u32>,
    writes: AtomicU32,
}
impl Sample {
    fn submit(&self) {
        self.writes.fetch_add(1, Ordering::AcqRel);
    }
    fn save(&self) -> std::io::Result<()> {
        use std::io::Write;
        let mut ptr = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: SIZE,
        };
        let mut bytes = vec![0u8; SIZE];
        // SAFETY: a dedicated readback, after the last submission fence.
        // Read only the range for this packet, unmap before file I/O.
        unsafe {
            self.buf
                .Map(0, Some(&range), Some(&mut ptr))
                .map_err(std::io::Error::other)?;
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), bytes.as_mut_ptr(), SIZE);
            }
            self.buf.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        if ptr.is_null() {
            return Err(std::io::Error::other("empty mapping"));
        }
        let mut path = self.path.clone();
        if let Some(expected) = self.paired {
            let serial = self.proof[4] as u64 | (self.proof[5] as u64) << 32;
            tracing::info!(id=self.head[1], frame=self.head[2], serial, expected_tag=expected,
                token=self.proof[3], source=self.proof[6], "PT_PAIR ownership");
            let Some(tail) = bytes.get(0xf980..) else {
                return Ok(());
            };
            if !valid_witness(tail, self.proof[3], self.proof[6], expected) {
                // The GPU may have advanced past this CPU snapshot. These
                // bytes may only be used for offline, exact-owner joins.
                if !complete_witness(tail) {
                    tracing::warn!(id = self.head[1], "PT_PAIR corrupt or incomplete witness");
                    return Ok(());
                }
                path.set_file_name(format!("quarantine-{:03}.bin", self.head[1]));
                tracing::debug!(id = self.head[1], "PT_PAIR quarantined");
            }
        }
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        f.write_all(&self.head.map(u32::to_le_bytes).concat())?;
        f.write_all(&self.proof.map(u32::to_le_bytes).concat())?;
        f.write_all(&bytes)
    }
}
impl Drop for Sample {
    fn drop(&mut self) {
        if self.writes.load(Ordering::Acquire) != 1 {
            return;
        }
        if let Err(e) = self.save() {
            tracing::warn!(id=self.head[1],%e,"PT_PASS readback dropped");
        }
    }
}
fn valid_witness(block: &[u8], token: u32, source: u32, w: u32) -> bool {
    if block.len() != 1664 || token == 0 || source == 0 || w == 0 {
        return false;
    }
    let read = |i: usize| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
    read(0) == 0x31535057
        && read(1) == token
        && read(2) == source
        && read(3) == w
        && read(31) == token
        && (0..96).all(|i| read(32 + 4 * i) == token && (read(33 + 4 * i) >> 24) & 127 == i as u32)
}
fn complete_witness(block: &[u8]) -> bool {
    if block.len() != 1664 { return false; }
    let word = |i: usize| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
    valid_witness(block, word(1), word(2), word(3))
}
#[test]
fn require_one_unambiguous_witness_for_each_epoch() {
    let mut words = [0u32; 416];
    words[..4].copy_from_slice(&[0x31535057, 71, 98, 44]);
    words[31] = 71;
    for j in 0..96 {
        words[32 + j * 4] = 71;
        words[33 + j * 4] = (j as u32) << 24;
    }
    let bytes = words.map(u32::to_le_bytes).concat();
    assert!(valid_witness(&bytes, 71, 98, 44));
    for (a, b, c) in [(72, 98, 44), (71, 99, 44), (71, 98, 45), (0, 98, 44)] {
        assert!(!valid_witness(&bytes, a, b, c));
    }
    assert!(complete_witness(&bytes));
    assert!(!complete_witness(&bytes[1..]));
    let mut zero = words;
    zero[3] = 0;
    assert!(!complete_witness(&zero.map(u32::to_le_bytes).concat()));
    words[31] |= 1 << 31;
    assert!(!complete_witness(&words.map(u32::to_le_bytes).concat()));
    assert!(!valid_witness(
        &words.map(u32::to_le_bytes).concat(),
        71,
        98,
        44
    ));
}

fn tag(head: &[u32; 48], info: (u64, u32, u32)) -> Option<[u32; 8]> {
    let (s, t, c) = info;
    (head[0] == 0x31444c50
        && (1..=224).contains(&head[1])
        && head[2] > 0
        && s > 0
        && t > 0
        && c > 0)
        .then_some([
            0x31544450,
            head[1],
            head[2],
            t,
            s as u32,
            (s >> 32) as u32,
            c,
            SIZE as u32,
        ])
}
pub(crate) fn record(
    list: &HostList,
    path: &std::path::Path,
    head: [u32; 48],
    key: (u64, u32, u32, u32),
) -> Option<()> {
    if !crate::pt_material::probe_profile() || !pt_predict::enabled() || !pt_predict::probe4() {
        return None;
    }
    let proof = tag(&head, (key.0, key.1, key.2))?;
    let paired = crate::pt_material::paired_profile().then_some(key.3);
    if paired == Some(0) {
        return None;
    }
    let cache = made()?.material.as_ref()?;
    // SAFETY: a retained private cache created on this device.
    let d = unsafe { cache.resource.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || d.Width < BASE + SIZE as u64
        || cache.gpu == 0
    {
        return None;
    }
    let buf = host()?.read_back_buffer(crate::hostmem::Pool::RayTracing, SIZE as u64)?;
    if pt_material_barrier(list)? != cache.gpu {
        return None;
    }
    list.note_gpu_work();
    // SAFETY: the cache is retained by the barrier and both resources live
    // until list retirement. Readbacks stay in COPY_DEST. This command list
    // participates in the same ordered cross-queue chain as the PT writers.
    unsafe {
        list.list.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.list
            .CopyBufferRegion(&buf, 0, &cache.resource, BASE, SIZE as u64);
        list.list.ResourceBarrier(&[transition(
            &cache.resource,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    let ticket = Sample {
        buf,
        path: path.join(format!("pt-depth-{:03}.bin", head[1])),
        head,
        proof,
        paired,
        writes: AtomicU32::new(0),
    };
    list.defer_host(move || ticket.submit());
    Some(())
}

#[test]
fn depth_tag_never_joins_by_present_alone() {
    let mut head = [0u32; 48];
    let key = (0x8000_0000_faaa_2134, 7, 9);
    assert!(tag(&head, key).is_none());
    head[..3].copy_from_slice(&[0x31444c50, 51, 3210]);
    assert_eq!(
        tag(&head, key),
        Some([0x31544450, 51, 3210, 7, 0xfaaa_2134, 0x8000_0000, 9, 65536])
    );
    for bad in [(0, 7, 9), (1, 0, 9), (1, 7, 0)] {
        assert!(tag(&head, bad).is_none());
    }
    head[1] = 225;
    assert!(tag(&head, key).is_none());
}
