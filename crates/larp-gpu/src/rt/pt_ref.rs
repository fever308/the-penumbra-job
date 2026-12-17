//! Opt-in pre-`H` multi-frame reference diffuse accumulator (Audit Item 10).
//!
//! Zero overhead and zero allocations unless `LARP_PT_REF_ACCUM=<start_frame>,<count>`
//! is set in the process environment.
//!
//! When enabled, intercepts right BEFORE `34fb51b8a0312e82` (`H`, temporal diffuse
//! resolve) executes, reads G's raw pre-H `R9G9B9E5_SHAREDEXP` diffuse output
//! (`s1/15`, e.g. `66198d56.1920x1088.42`) — which is already in shader-readable
//! enhanced-barrier layout for `H`'s `s1/15` SRV read — accumulates `count` frames
//! in FP32 `32 B/px` (`float4(sumR, sumG, sumB, count)` + `float4(sumSqR, sumSqG,
//! sumSqB, sumSqLuma)`) into a private `RWByteAddressBuffer`, schedules one fenced
//! async readback after frame `count`, and atomically writes the 64-byte `REF2`
//! header + `width * height * 32` byte payload to `LARP_PT_REF_OUT` (default
//! `pt-ref-diffuse.bin`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use super::*;

const REF_MAGIC: u32 = 0x3246_4552; // 'REF2' little-endian
const REF_HEADER_BYTES: usize = 64;
const REF_ACCUM_STRIDE: u64 = 32;
const REF_ACCUM_FLAG_RESET: u32 = 1;
const REF_HEADER_FLAG_RESET_FIRST: u32 = 1;

const CB_SLOTS: usize = 64;
const CB_STRIDE: usize = 256;
const CB_RING_BYTES: u64 = (CB_SLOTS * CB_STRIDE) as u64;
const SRV_SLOTS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
struct RefConfig {
    start_frame: u64,
    count: u32,
    out_path: PathBuf,
    mode: u32,
}

#[cfg(test)]
fn parse_accum_spec(spec: &str) -> Option<(u64, u32)> {
    let mut parts = spec.split(',');
    let start = parts.next()?.trim().parse::<u64>().ok()?;
    let count = parts.next()?.trim().parse::<u32>().ok()?;
    if parts.next().is_some() || count == 0 {
        return None;
    }
    Some((start, count))
}

#[cfg(test)]
fn parse_config(
    accum: Option<&str>,
    out: Option<&str>,
    mode: Option<&str>,
) -> Option<RefConfig> {
    let (start_frame, count) = parse_accum_spec(accum?)?;
    let out_path = out
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("pt-ref-diffuse.bin"));
    let mode = mode
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    Some(RefConfig {
        start_frame,
        count,
        out_path,
        mode,
    })
}

fn config() -> Option<&'static RefConfig> {
    static CFG: OnceLock<Option<RefConfig>> = OnceLock::new();
    CFG.get_or_init(|| {
        let d = &crate::pt_config::get().diagnostics;
        let range = d.ref_accum?;
        let c = RefConfig {
            start_frame: range.start,
            count: range.count,
            out_path: d.ref_out.clone(),
            mode: d.ref_mode,
        };
        tracing::info!(
            start = c.start_frame,
            count = c.count,
            mode = c.mode,
            out = %c.out_path.display(),
            "PT_REF_ACCUM configured"
        );
        Some(c)
    })
    .as_ref()
}

/// Zero-overhead gate checked on `H` (`34fb51b8`). Returns `false` whenever
/// `LARP_PT_REF_ACCUM` is unset or invalid.
#[inline]
pub(crate) fn enabled() -> bool {
    config().is_some()
}

/// Host-side `cbuffer RefAccumCB : register(b0, space0)` matching `host_ref_spec.json`
/// (`cbv_b0_layout`) byte-for-byte (32 bytes, uploaded into 256-byte slots).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct RefAccumCB {
    width: u32,    // +0x00
    height: u32,   // +0x04
    flags: u32,    // +0x08 (bit0 = reset)
    _pad0: u32,    // +0x0C
    exp_scale: f32, // +0x10
    _pad1: f32,    // +0x14
    _pad2: f32,    // +0x18
    _pad3: f32,    // +0x1C
}

const _: () = assert!(std::mem::size_of::<RefAccumCB>() == 32);
const _: () = assert!(std::mem::size_of::<RefAccumCB>() <= CB_STRIDE);

impl RefAccumCB {
    fn new(width: u32, height: u32, reset: bool) -> Self {
        Self {
            width,
            height,
            flags: if reset { REF_ACCUM_FLAG_RESET } else { 0 },
            _pad0: 0,
            exp_scale: 1.0,
            _pad1: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
        }
    }

    fn to_bytes(self) -> [u8; 32] {
        let words: [u32; 8] = [
            self.width,
            self.height,
            self.flags,
            self._pad0,
            self.exp_scale.to_bits(),
            self._pad1.to_bits(),
            self._pad2.to_bits(),
            self._pad3.to_bits(),
        ];
        let mut out = [0u8; 32];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// 64-byte `REF2` binary file header matching `host_ref_spec.json` (`binary_header_layout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefHeader {
    width: u32,
    height: u32,
    frames_accum: u32,
    first_frame: u32,
    last_frame: u32,
    mode: u32,
    flags: u32,
}

impl RefHeader {
    fn to_bytes(self) -> [u8; REF_HEADER_BYTES] {
        let words: [u32; 16] = [
            REF_MAGIC,
            self.width,
            self.height,
            self.frames_accum,
            self.first_frame,
            self.last_frame,
            self.mode,
            self.flags,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let mut out = [0u8; REF_HEADER_BYTES];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

fn dispatch_dims(width: u32, height: u32) -> [u32; 3] {
    [width.div_ceil(8), height.div_ceil(8), 1]
}

fn accum_buffer_bytes(width: u32, height: u32) -> Option<u64> {
    u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(REF_ACCUM_STRIDE)
}

pub(crate) fn ref_accum_raw_bytes() -> &'static [u8] {
    include_bytes!("pt_ref_accum.dxil")
}

fn ref_accum_code() -> Option<&'static [u8]> {
    let data: &'static [u8] = ref_accum_raw_bytes();
    if !data.starts_with(b"DXBC") {
        return None;
    }
    let registry = crate::pt_config::ManifestRegistry::with_pinned_profiles();
    let manifest = registry.shipped_manifest("ref-accum")?;
    let helper = crate::pt_config::helper_digest("pt_ref_accum.dxil", data);
    crate::pt_config::verify_pack_before_alloc(manifest, &registry, &[helper], &[])
        .ok()
        .map(|_| data)
}

/// 3-parameter root signature (5 root DWORDs total; 0 static samplers):
/// - Param 0: Root CBV `b0, space0` (`RefAccumCB`)
/// - Param 1: Descriptor Table of 1 SRV `t0, space0` (`preHDiffTex` as `R9G9B9E5_SHAREDEXP`)
/// - Param 2: Root UAV `u0, space0` (`accumBuf`)
fn serialize_ref_root_signature() -> windows::core::Result<ID3DBlob> {
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_0: D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: `range` and `params` stay alive across serialization; `blob` receives the output.
    unsafe { D3D12SerializeVersionedRootSignature(&versioned, &mut blob, None)? };
    blob.ok_or_else(windows::core::Error::empty)
}

struct RefPasses {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    srv_heap: ID3D12DescriptorHeap,
    srv_step: usize,
    srv_cursor: AtomicU64,
    cb_ring: ID3D12Resource,
    cb_gpu: u64,
    cb_data: *mut u8,
    cb_cursor: AtomicU64,
}

// SAFETY: D3D12 interfaces are free-threaded; each dispatch claims a distinct
// 256-byte CB upload slot and a distinct SRV descriptor slot via atomic cursors.
unsafe impl Send for RefPasses {}
unsafe impl Sync for RefPasses {}

static PASSES: OnceLock<Option<RefPasses>> = OnceLock::new();

fn make_passes() -> Option<RefPasses> {
    let host = host()?;
    let dxil = ref_accum_code()?;
    let blob = match serialize_ref_root_signature() {
        Ok(b) => b,
        Err(error) => {
            tracing::warn!(%error, "PT_REF_ACCUM root signature serialization failed");
            return None;
        }
    };
    // SAFETY: `blob` is a live serialized root signature blob.
    let root_bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    let root = match unsafe { host.device.CreateRootSignature::<ID3D12RootSignature>(0, root_bytes) }
    {
        Ok(r) => r,
        Err(error) => {
            tracing::warn!(%error, "PT_REF_ACCUM root signature creation failed");
            return None;
        }
    };
    // SAFETY: borrowed root survives creation; static DXIL bytes are integrity-verified.
    let pso = match unsafe {
        host.device.CreateComputePipelineState::<ID3D12PipelineState>(
            &D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            },
        )
    } {
        Ok(p) => p,
        Err(error) => {
            tracing::warn!(%error, "PT_REF_ACCUM compute PSO creation failed");
            return None;
        }
    };
    // SAFETY: plain creation of a 64-descriptor shader-visible SRV heap.
    let srv_heap: ID3D12DescriptorHeap = match unsafe {
        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: SRV_SLOTS as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    } {
        Ok(h) => h,
        Err(error) => {
            tracing::warn!(%error, "PT_REF_ACCUM SRV descriptor heap creation failed");
            return None;
        }
    };
    // SAFETY: live device for the process lifetime.
    let srv_step = unsafe {
        host.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    } as usize;
    if srv_step == 0 {
        return None;
    }
    let (cb_ring, cb_data) =
        host.upload_buffer(crate::hostmem::Pool::RayTracing, CB_RING_BYTES)?;
    if cb_data.is_null() {
        return None;
    }
    // SAFETY: live upload buffer owned by `RefPasses`.
    let cb_gpu = unsafe { cb_ring.GetGPUVirtualAddress() };
    if cb_gpu == 0 || !cb_gpu.is_multiple_of(256) || cb_gpu.checked_add(CB_RING_BYTES).is_none() {
        return None;
    }
    crate::host::name(&cb_ring, || "PT RefAccum CB ring".into());
    Some(RefPasses {
        root,
        pso,
        srv_heap,
        srv_step,
        srv_cursor: AtomicU64::new(0),
        cb_ring,
        cb_gpu,
        cb_data,
        cb_cursor: AtomicU64::new(0),
    })
}

fn passes() -> Option<&'static RefPasses> {
    PASSES
        .get_or_init(|| {
            let made = make_passes();
            if made.is_none() {
                tracing::warn!("PT_REF_ACCUM disabled: failed to initialize compute pass");
            }
            made
        })
        .as_ref()
}

struct AccumBuffer {
    resource: ID3D12Resource,
    gpu: u64,
    bytes: u64,
    size: [u32; 2],
}

struct AccumState {
    buf: Option<AccumBuffer>,
    frames_accum: u32,
    first_frame: u64,
    last_frame: u64,
    done: bool,
}

// SAFETY: `ID3D12Resource` is free-threaded and guarded by `STATE`.
unsafe impl Send for AccumState {}

static STATE: Mutex<AccumState> = Mutex::new(AccumState {
    buf: None,
    frames_accum: 0,
    first_frame: 0,
    last_frame: 0,
    done: false,
});

fn can_view_as_rgb9e5(format: DXGI_FORMAT, casts: &[u32]) -> bool {
    format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        || casts.contains(&(DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32))
}

fn tex2d_readable(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.DepthOrArraySize == 1
        && d.MipLevels >= 1
        && d.SampleDesc.Count == 1
        && !d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        && d.Width > 0
        && d.Height > 0
        && d.Width <= 16384
        && d.Height <= 16384
}

fn allocate_accum_buffer(width: u32, height: u32) -> Option<AccumBuffer> {
    let bytes = accum_buffer_bytes(width, height)?;
    let resource = buffer(
        bytes,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "PT reference diffuse accumulator",
    )?;
    crate::host::name(&resource, || "PT RefAccum buffer".into());
    // SAFETY: live default-heap UAV buffer.
    let gpu = unsafe { resource.GetGPUVirtualAddress() };
    if gpu == 0 || !gpu.is_multiple_of(16) || gpu.checked_add(bytes).is_none() {
        return None;
    }
    Some(AccumBuffer {
        resource,
        gpu,
        bytes,
        size: [width, height],
    })
}

fn write_atomic_ref_file(path: &Path, header: RefHeader, payload: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("bin.tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&header.to_bytes())?;
        f.write_all(payload)?;
        f.sync_all()?;
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        // On Windows `rename` fails if destination already exists; replace cleanly.
        if path.exists() {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path)?;
        } else {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
    }
    Ok(())
}

struct RefReadbackSample {
    readback: ID3D12Resource,
    payload_bytes: usize,
    header: RefHeader,
    out_path: PathBuf,
    submitted: AtomicU64,
}

impl RefReadbackSample {
    fn on_submit(&self) {
        self.submitted.fetch_add(1, Ordering::Release);
    }
}

impl Drop for RefReadbackSample {
    fn drop(&mut self) {
        if self.submitted.load(Ordering::Acquire) == 0 {
            return;
        }
        let range = D3D12_RANGE {
            Begin: 0,
            End: self.payload_bytes,
        };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: `HostList::clear` drops deferred closures only after the
        // submission fence completes. Read-only slice of `payload_bytes`, then unmap.
        let write_res = unsafe {
            if let Err(err) = self.readback.Map(0, Some(&range), Some(&mut ptr)) {
                tracing::warn!(%err, "PT_REF_ACCUM readback map failed");
                return;
            }
            let res = if ptr.is_null() {
                Err(std::io::Error::other("readback mapping returned null"))
            } else {
                let slice = std::slice::from_raw_parts(ptr.cast::<u8>(), self.payload_bytes);
                write_atomic_ref_file(&self.out_path, self.header, slice)
            };
            self.readback
                .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            res
        };
        match write_res {
            Ok(()) => {
                tracing::info!(
                    "PT_REF_ACCUM wrote {} frames={} first={} last={} w={} h={}",
                    self.out_path.display(),
                    self.header.frames_accum,
                    self.header.first_frame,
                    self.header.last_frame,
                    self.header.width,
                    self.header.height,
                );
            }
            Err(err) => {
                tracing::warn!(
                    path = %self.out_path.display(),
                    %err,
                    "PT_REF_ACCUM failed to write output file"
                );
            }
        }
    }
}

/// Runs `PtRefAccumCS` right BEFORE `H` (`34fb51b8a0312e82`) dispatches on `list`,
/// reading G's pre-H `R9G9B9E5_SHAREDEXP` diffuse texture (`s1/15`).
///
/// Returns `true` if compute root/PSO/descriptor heap state on `list` was modified
/// (caller MUST call `self.after_foreign(list)` before `self.bind()`).
pub(crate) fn dispatch_before_h(list: &HostList, pre_h_diff_res: usize) -> bool {
    let Some(cfg) = config() else {
        return false;
    };
    if pre_h_diff_res == 0 {
        return false;
    }
    let frame = crate::queue::presented().saturating_add(1);
    if frame < cfg.start_frame {
        return false;
    }
    // Fast-path check before pinning texture if accumulation already finished.
    {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if st.done {
            return false;
        }
    }
    let Some(work) = passes() else {
        return false;
    };
    let Some(host) = host() else {
        return false;
    };
    let Some(pin) = crate::resource::held_texture(pre_h_diff_res) else {
        return false;
    };
    let Some(copy) = crate::resource::host_copy_made(pin.get()) else {
        return false;
    };
    // SAFETY: `Arc<HostTexture>` retains `copy.texture`.
    let desc = unsafe { copy.texture.GetDesc() };
    if !tex2d_readable(&desc) || !can_view_as_rgb9e5(desc.Format, copy.casts()) {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                w = desc.Width,
                h = desc.Height,
                casts = ?copy.casts(),
                "PT_REF_ACCUM skipped: pre-H diffuse texture not R9G9B9E5-viewable (logged once)"
            );
        }
        return false;
    }
    let Ok(width) = u32::try_from(desc.Width) else {
        return false;
    };
    let height = desc.Height;

    let (accum_res, accum_gpu, accum_bytes, reset, finalize_header) = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if st.done {
            return false;
        }
        let size_changed = st.buf.as_ref().is_none_or(|b| b.size != [width, height]);
        if size_changed {
            let Some(new_buf) = allocate_accum_buffer(width, height) else {
                tracing::warn!(width, height, "PT_REF_ACCUM failed to allocate accumBuf");
                return false;
            };
            if st.frames_accum > 0 {
                tracing::warn!(
                    prev_frames = st.frames_accum,
                    width,
                    height,
                    "PT_REF_ACCUM resolution changed mid-capture; resetting accumulation"
                );
            }
            st.buf = Some(new_buf);
            st.frames_accum = 0;
            st.first_frame = 0;
            st.last_frame = 0;
        }
        let reset = st.frames_accum == 0;
        if reset {
            st.first_frame = frame;
        }
        st.last_frame = frame;
        st.frames_accum = st.frames_accum.saturating_add(1);
        let finalize = if st.frames_accum >= cfg.count {
            st.done = true;
            Some(RefHeader {
                width,
                height,
                frames_accum: st.frames_accum,
                first_frame: u32::try_from(st.first_frame).unwrap_or(u32::MAX),
                last_frame: u32::try_from(st.last_frame).unwrap_or(u32::MAX),
                mode: cfg.mode,
                flags: REF_HEADER_FLAG_RESET_FIRST,
            })
        } else {
            None
        };
        let buf = st.buf.as_ref().expect("accum buffer initialized above");
        (buf.resource.clone(), buf.gpu, buf.bytes, reset, finalize)
    };

    // Upload 32-byte RefAccumCB into a 256-byte aligned ring slot.
    let cb = RefAccumCB::new(width, height, reset).to_bytes();
    let cb_slot = (work.cb_cursor.fetch_add(1, Ordering::Relaxed) as usize) % CB_SLOTS;
    let cb_offset = cb_slot * CB_STRIDE;
    let cb_va = work.cb_gpu + cb_offset as u64;
    // SAFETY: persistently mapped ring of `CB_SLOTS * CB_STRIDE` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(cb.as_ptr(), work.cb_data.add(cb_offset), cb.len());
    }

    // Write 1 Texture2D SRV (`DXGI_FORMAT_R9G9B9E5_SHAREDEXP`) into a disjoint SRV ring slot.
    let srv_slot = (work.srv_cursor.fetch_add(1, Ordering::Relaxed) as usize) % SRV_SLOTS;
    let srv_offset = srv_slot * work.srv_step;
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: `srv_heap` holds `SRV_SLOTS` shader-visible descriptors; `copy.texture` is
    // validated as `R9G9B9E5_SHAREDEXP`-viewable and kept alive by `list`.
    let srv_gpu = unsafe {
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: work.srv_heap.GetCPUDescriptorHandleForHeapStart().ptr + srv_offset,
        };
        host.device
            .CreateShaderResourceView(&copy.texture, Some(&srv_desc), cpu);
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: work.srv_heap.GetGPUDescriptorHandleForHeapStart().ptr + srv_offset as u64,
        }
    };

    let [gx, gy, gz] = dispatch_dims(width, height);
    list.note_rt_write();
    list.note_gpu_barrier_work();
    list.note_gpu_work();
    list.keep(&copy.texture);
    list.keep(&accum_res);
    list.keep(&work.root);
    list.keep(&work.pso);
    list.keep(&work.srv_heap);
    list.keep(&work.cb_ring);

    // SAFETY: `copy.texture` (`s1/15` of `H`) is already in shader-readable enhanced-barrier
    // layout (`LAYOUT_GENERIC_READ`) placed by the title before `H`; never emit a legacy
    // `ResourceBarrier` on a title texture. `accum_res` stays in `UNORDERED_ACCESS`,
    // serialized across frames by `list.note_rt_write()` and UAV barriers.
    unsafe {
        let cmd = &list.list;
        cmd.ResourceBarrier(&[resource_uav_barrier(&accum_res)]);
        cmd.SetDescriptorHeaps(&[Some(work.srv_heap.clone())]);
        cmd.SetComputeRootSignature(&work.root);
        cmd.SetComputeRootConstantBufferView(0, cb_va);
        cmd.SetComputeRootDescriptorTable(1, srv_gpu);
        cmd.SetComputeRootUnorderedAccessView(2, accum_gpu);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: RefAccum");
        }
        cmd.SetPipelineState(&work.pso);
        cmd.Dispatch(gx, gy, gz);
        cmd.ResourceBarrier(&[resource_uav_barrier(&accum_res)]);
        if crate::cardzones::times() {
            crate::cardzones::own(list, "PT: After RefAccum");
        }
    }

    if let Some(header) = finalize_header {
        if let Some(readback) =
            host.read_back_buffer(crate::hostmem::Pool::RayTracing, accum_bytes)
        {
            // SAFETY: `readback` starts in `COPY_DEST`; `accum_res` transitions
            // `UAV -> COPY_SOURCE -> UAV` around the full-buffer copy.
            unsafe {
                let cmd = &list.list;
                cmd.ResourceBarrier(&[transition(
                    &accum_res,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                cmd.CopyBufferRegion(&readback, 0, &accum_res, 0, accum_bytes);
                cmd.ResourceBarrier(&[transition(
                    &accum_res,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            let sample = RefReadbackSample {
                readback,
                payload_bytes: accum_bytes as usize,
                header,
                out_path: cfg.out_path.clone(),
                submitted: AtomicU64::new(0),
            };
            list.defer_host(move || sample.on_submit());
        } else {
            tracing::warn!(
                bytes = accum_bytes,
                "PT_REF_ACCUM failed to allocate readback buffer"
            );
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal pure-Rust SHA-256 (FIPS 180-4) for offline DXIL digest pinning without new crate deps.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut padded = Vec::with_capacity(data.len() + 72);
        padded.extend_from_slice(data);
        padded.push(0x80);
        while (padded.len() % 64) != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in padded.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, slot) in w.iter_mut().take(16).enumerate() {
                *slot = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *slot = slot.wrapping_add(delta);
            }
        }
        let mut hex = String::with_capacity(64);
        for word in h {
            use std::fmt::Write as _;
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }

    #[test]
    fn config_parsing_is_strict_and_defaults_cleanly() {
        assert_eq!(parse_config(None, None, None), None);
        assert_eq!(parse_config(Some(""), None, None), None);
        assert_eq!(parse_config(Some("3050"), None, None), None);
        assert_eq!(parse_config(Some("3050,0"), None, None), None);
        assert_eq!(parse_config(Some("3050,64,1"), None, None), None);
        assert_eq!(parse_config(Some("abc,64"), None, None), None);

        let def = parse_config(Some("3050,64"), None, None).unwrap();
        assert_eq!(def.start_frame, 3050);
        assert_eq!(def.count, 64);
        assert_eq!(def.out_path, PathBuf::from("pt-ref-diffuse.bin"));
        assert_eq!(def.mode, 0);

        let custom = parse_config(
            Some(" 3100 , 128 "),
            Some("E:\\tmp\\ref.bin"),
            Some("2"),
        )
        .unwrap();
        assert_eq!(custom.start_frame, 3100);
        assert_eq!(custom.count, 128);
        assert_eq!(custom.out_path, PathBuf::from("E:\\tmp\\ref.bin"));
        assert_eq!(custom.mode, 2);
    }

    #[test]
    fn ref2_header_and_cb_layouts_match_spec_exactly() {
        let h = RefHeader {
            width: 1920,
            height: 1088,
            frames_accum: 64,
            first_frame: 3050,
            last_frame: 3113,
            mode: 3,
            flags: REF_HEADER_FLAG_RESET_FIRST,
        };
        let bytes = h.to_bytes();
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[0..4], b"REF2");
        let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        assert_eq!(u32_at(0x00), 0x3246_4552);
        assert_eq!(u32_at(0x04), 1920);
        assert_eq!(u32_at(0x08), 1088);
        assert_eq!(u32_at(0x0C), 64);
        assert_eq!(u32_at(0x10), 3050);
        assert_eq!(u32_at(0x14), 3113);
        assert_eq!(u32_at(0x18), 3);
        assert_eq!(u32_at(0x1C), 1);
        for off in (0x20..0x40).step_by(4) {
            assert_eq!(u32_at(off), 0);
        }

        let cb = RefAccumCB::new(1920, 1088, true).to_bytes();
        assert_eq!(cb.len(), 32);
        let c32 = |off: usize| u32::from_le_bytes(cb[off..off + 4].try_into().unwrap());
        assert_eq!(c32(0x00), 1920);
        assert_eq!(c32(0x04), 1088);
        assert_eq!(c32(0x08), 1);
        assert_eq!(c32(0x0C), 0);
        assert_eq!(f32::from_bits(c32(0x10)), 1.0);
        assert_eq!(c32(0x14), 0);
        assert_eq!(c32(0x18), 0);
        assert_eq!(c32(0x1C), 0);
    }

    #[test]
    fn dispatch_dims_buffer_size_and_root_sig_match_spec() {
        assert_eq!(dispatch_dims(1920, 1088), [240, 136, 1]);
        assert_eq!(dispatch_dims(1120, 624), [140, 78, 1]);
        assert_eq!(dispatch_dims(1921, 1081), [241, 136, 1]);
        assert_eq!(accum_buffer_bytes(1920, 1088), Some(66_846_720));
        assert_eq!(accum_buffer_bytes(1920, 1088), Some(0x03FC_0000));
        assert!(can_view_as_rgb9e5(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, &[]));
        assert!(can_view_as_rgb9e5(DXGI_FORMAT_R32_UINT, &[67]));
        assert!(!can_view_as_rgb9e5(DXGI_FORMAT_R32_UINT, &[41]));

        let blob = serialize_ref_root_signature()
            .expect("D3D12SerializeVersionedRootSignature must succeed for 3-param RefAccum root sig");
        // SAFETY: live ID3DBlob returned by D3D12.
        let size = unsafe { blob.GetBufferSize() };
        let ptr = unsafe { blob.GetBufferPointer() };
        assert!(!ptr.is_null());
        assert!(size >= 32);
        // SAFETY: serialized root signature begins with DXBC magic.
        let magic = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 4) };
        assert_eq!(magic, b"DXBC");
    }

    #[test]
    fn embedded_ref_accum_dxil_matches_blake3_and_sha256() {
        let dxil = ref_accum_code().expect("pt_ref_accum.dxil must match pinned BLAKE3 hash");
        assert_eq!(dxil.len(), 3316);
        assert!(dxil.starts_with(b"DXBC"));
        assert_eq!(
            sha256_hex(dxil),
            "36ea5410929c31e2f3bedb6aafd59548c0b74c481e5d0d3e80edce212f00031b"
        );
    }
}
