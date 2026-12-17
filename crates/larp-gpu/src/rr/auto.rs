//! Private lab. A limited mirror of the two active spatial stores. No title
//! image is sampled here. Native dispatches only publish after a real store.
use crate::host::HostList;
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

const SIZE: [u32; 2] = [4096, 2304];
const BYTES: u64 = 4096 * 2304 * 8;
const WORDS: usize = 40;
pub(crate) const STD: &str = "63381c3250b287fa";
pub(crate) const OTHER: &str = "ff6fdf23ce0b9048";

fn mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| {
        let n = crate::pt_config::get().ray_reconstruction.auto.mode_word();
        if n == 0 {
            return 0;
        }
        if !super::pt::config().hit || super::hit_off() || super::mirror::enabled() {
            tracing::warn!("PT_RR_AUTO requires PT_RR_HIT, enabled hit input and mirror off");
            return 0;
        }
        tracing::info!(mode=n,"PT_RR_AUTO requested");
        n
    })
}
pub(crate) fn enabled() -> bool { mode() != 0 }
pub(super) fn apply() -> bool { mode() & 2 != 0 }
pub(super) fn stats() -> bool { mode() & 1 != 0 }

struct Gpu {
    data: ID3D12Resource,
    counts: ID3D12Resource,
    address: u64,
    counters: u64,
    read: usize,
}
// SAFETY: D3D12 resources are free-threaded, allocated and pinned for
// the process. CPU access after publication is restricted to telemetry.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}
static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
fn allocate() -> Option<Gpu> {
    let host = crate::host::host()?;
    let pool = crate::hostmem::Pool::RayReconstruction;
    let (data, ptr) = host.card_mapped_buffer_as(pool, BYTES, true)?;
    let (counts, ctr) = host.shared_buffer(pool, (WORDS*4) as u64)?;
    if ptr.is_null() || ctr.is_null() { return None; }
    // SAFETY: both mappings are private. Explicitly invalidate every old ticket
    // before publishing the OnceLock. No further CPU stores or GPU clears.
    let (address,counters) = unsafe {
        std::ptr::write_bytes(ptr, 0, BYTES as usize);
        std::ptr::write_bytes(ctr, 0, WORDS*4);
        data.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: BYTES as usize }));
        (data.GetGPUVirtualAddress(),counts.GetGPUVirtualAddress())
    };
    if address == 0 || counters == 0 || (address|counters)&15!=0 || address.checked_add(BYTES).is_none() {
        return None;
    }
    tracing::info!(bytes=BYTES, words=WORDS, "PT_RR_AUTO initialized");
    Some(Gpu { data, counts, address, counters, read:ctr as usize })
}
fn gpu() -> Option<&'static Gpu> { GPU.get()?.as_ref() }

pub(crate) fn overlay(id:&str, dx:&[u8]) -> Option<Arc<[u8]>> {
    if !enabled() {return None;}
    let (src,dst) = match id {
        MIX if phase() => ("c3f2322044dc849078f998d8890e909d9f1a3ad08dbdaff630ace003e4641290","3c24cf29f5ea32bb9068e8f024d1779b137738136060aefdf0e06635d32fe31b"),
        PRE if phase() => ("f4de310303703a1390d38f08c5eee5d1eb6a1f44841a9cf5e5b80c91ce1c7e13","f0394fcc05f7b1d23bb22b8e097e9aaf3a6a8aa8be739f61dc66c7b482c129e6"),
        MIX if tiles() => ("c3f2322044dc849078f998d8890e909d9f1a3ad08dbdaff630ace003e4641290","cbd086c0293635516147788e3704fdbd554e7995e66b6f497ec1be123479bbc3"),
        PRE if tiles() => ("f4de310303703a1390d38f08c5eee5d1eb6a1f44841a9cf5e5b80c91ce1c7e13","97696bea3f3b86b675ca049e6418bcedbd5503321fc4464ae1dc544cd8b149ea"),
        TILE if tiles() => ("634872993438128d245ce1cd632d0c61d63e101bd7d4274c5b7ad76fb78601f8","9c7d302ca1f1d5a0e15f426d925927b9ff47e34d1fac494814caa132e2382a6d"),
        MIX if age() => ("c3f2322044dc849078f998d8890e909d9f1a3ad08dbdaff630ace003e4641290","cbd086c0293635516147788e3704fdbd554e7995e66b6f497ec1be123479bbc3"),
        MIX if raw() => ("c3f2322044dc849078f998d8890e909d9f1a3ad08dbdaff630ace003e4641290","de9d3630eecf75e39257405253cd508e504aa4206191bf0a7a255710ddf2e129"),
        PRE if age() => ("f4de310303703a1390d38f08c5eee5d1eb6a1f44841a9cf5e5b80c91ce1c7e13","1c2fdd02e231cf4ffc6af0f3b78a56246d971ce5f1797cbe807c523905d4ec2e"),
        PRE if raw() => ("f4de310303703a1390d38f08c5eee5d1eb6a1f44841a9cf5e5b80c91ce1c7e13","17d5fb27f2a38ad7e333042e3ca14cacf1255696d40e61a1ccba32aaca6d5542"),
        STD => ("6c4b109cb6e780ae600ae82efcf2a0bd6686f7bf95605b91890580acff2f3078","ac4b0226c04637748b26a5896b8af1ea2fbebf13a1a92e17813cb3adabd8d23c"),
        OTHER => ("62faa9fcecc1e8a1f4d4c73d5a8f64bd74019e5f03f3ad8b556e0187487abde7","113bd9087b967b5058158d13f49a70e408d39662c7ba51c57b2f3cf64b2ed23f"),
        _ => return None,
    };
    let load = || -> Option<Arc<[u8]>> {
        if blake3::hash(dx) != blake3::Hash::from_hex(src).ok()? { return None; }
        let dir = crate::pt_config::get().ray_reconstruction.auto_dir.as_ref()?;
        let bytes = std::fs::read(dir.join(format!("{id}.dxil"))).ok()?;
        if blake3::hash(&bytes) != blake3::Hash::from_hex(dst).ok()? { return None; }
        GPU.get_or_init(allocate).as_ref()?;
        Some(bytes.into())
    };
    let result = load();
    if result.is_none() { tracing::warn!(id, "PT_RR_AUTO rejected source, package or device"); }
    result
}

fn order(list:&HostList, resource:&ID3D12Resource) {
    list.keep(resource);
    list.note_gpu_barrier_work();
    list.note_rt_write();
    // SAFETY: same private UAV, kept for this list. The RT marker covers
    // cross-queue write ordering. The scoped barrier covers this queue.
    unsafe {
        list.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(std::mem::transmute_copy(resource))
                })
            },
        }]);
    }
}

// Host identity survives release and address recycling. No source is sampled
// after its native dispatch. The depth and normals come from the same view.
#[derive(Clone)]
struct Image {
    id: usize, copy: Arc<crate::resource::HostTexture>, dim: [u32;2],
}
impl Image {
    fn new(id:usize, fmt:i32) -> Option<Self> {
        let hold = crate::resource::held_texture(id)?;
        let copy = crate::resource::host_copy_made(hold.get())?;
        // SAFETY: copy holds the texture.
        let desc = unsafe {copy.texture.GetDesc()};
        let dim = [u32::try_from(desc.Width).ok()?,desc.Height];
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize!=1
            || desc.SampleDesc.Count!=1 || desc.Format.0!=fmt || dim.contains(&0)
            || dim[0]>SIZE[0] || dim[1]>SIZE[1] {return None;}
        Some(Self {id,copy,dim})
    }
}
impl PartialEq for Image {
    fn eq(&self,other:&Self)->bool {self.id==other.id && Arc::ptr_eq(&self.copy,&other.copy)}
}
#[derive(PartialEq)]
struct Key {
    depth:Image, aux:Image, mask:Image, spatial:Image, radiance:Image,
}
impl Key {
    fn new(read:&impl Fn(u8,u32,bool)->Option<usize>, temporal:bool)->Option<Self> {
        let key=Self {
            depth:Image::new(read(0,94,false)?,19)?,
            aux:Image::new(read(1,if temporal {7} else {5},false)?,44)?,
            mask:Image::new(read(1,if temporal {6} else {4},false)?,42)?,
            spatial:Image::new(read(1,if temporal {2} else {10},!temporal)?,10)?,
            radiance:Image::new(read(1,if temporal {13} else {9},!temporal)?,26)?,
        };
        let dim=key.depth.dim;
        (key.aux.dim==dim && key.radiance.dim==dim && key.spatial.dim==dim
            && key.mask.dim.map(|d| d*2)==dim).then_some(key)
    }
}
struct Packet {
    key:Key, raw:Image, primary:Image, normals:Image, stamp:u32,
    frame:u64, sibling:bool, camera:Option<super::View>,
}
static PENDING: Mutex<Option<Packet>> = Mutex::new(None);
static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
fn next() -> Option<u32> {
    use std::sync::atomic::Ordering::Relaxed;
    NEXT.fetch_update(Relaxed,Relaxed,|v|v.checked_add(1)).ok()
}
fn fresh(now:u64,then:u64)->bool {now.checked_sub(then).is_some_and(|d| d<=1)}

pub(crate) fn writer(list:&HostList, id:&str, read:impl Fn(u8,u32,bool)->Option<usize>,words:&[u32]) -> (u32,u64) {
    // A writer stage can only be installed after successful allocation.
    let device=gpu().expect("validated PT_RR_AUTO stage always owns a UAV");
    order(list,&device.data);
    let stamp=if raw() {ticket(id,read,words).unwrap_or(0)} else {observe_spatial(id,read)};
    (stamp,device.address)
}
pub(crate) fn observe_spatial(id:&str,read:impl Fn(u8,u32,bool)->Option<usize>)->u32 {
    let frame=crate::queue::presented()+1;
    let make = || -> Option<(Key,Image,Image)> {
        let key=Key::new(&read,false)?;
        let raw=Image::new(read(1,2,false)?,34)?;
        let primary=Image::new(read(1,7,false)?,41)?;
        (raw.dim==key.mask.dim && primary.dim==key.mask.dim).then_some((key,raw,primary))
    };
    let mut pending=PENDING.lock().unwrap_or_else(|e|e.into_inner());
    let old=pending.take();
    let packet = (|| -> Option<Packet> {
        let (key,raw,primary)=make()?;
        if id==STD {
            let normals=Image::new(read(1,6,false)?,87)?;
            if normals.dim!=key.depth.dim {return None;}
            return Some(Packet {key,raw,primary,normals,stamp:if self::raw(){1}else{next()?},frame,sibling:false,camera:None});
        }
        let mut p=old?;
        if id!=OTHER || p.sibling || p.camera.is_some() || p.frame!=frame
            || p.key!=key || p.raw!=raw || p.primary!=primary {return None;}
        p.sibling=true;
        Some(p)
    })();
    let stamp=packet.as_ref().map_or(0,|p| p.stamp);
    *pending=packet;
    stamp
}

pub(crate) fn temporal(read:impl Fn(u8,u32,bool)->Option<usize>, words:&[u32]) {
    let frame=crate::queue::presented()+1;
    let mut pending=PENDING.lock().unwrap_or_else(|e|e.into_inner());
    let old=pending.take();
    *pending=(|| -> Option<Packet> {
        let mut p=old?;
        if !p.sibling || p.camera.is_some() || frame!=p.frame || p.key!=Key::new(&read,true)?
            || p.normals!=Image::new(read(1,11,false)?,87)? {return None;}
        p.camera=Some(super::View::of_constants(words)?);
        Some(p)
    })();
}

pub(crate) fn reset(keep:Option<u64>) {
    if tiles(){let _=TILING.lock().unwrap_or_else(|e|e.into_inner()).take_if(|q|Some(q.frame)!=keep);}
    if raw() {
        let _=PREPARED.lock().unwrap_or_else(|e|e.into_inner()).take_if(|p|Some(p.frame)!=keep);
    }
    if enabled() {
        let _=PENDING.lock().unwrap_or_else(|e|e.into_inner()).take_if(|p|Some(p.frame)!=keep);
    }
}

pub(super) fn take(now:u64,bound:&super::gbuffer::Bound,stock:Option<(super::View,u64)>,
    hit:Option<(usize,u64)>) -> Result<u32,&'static str> {
    let p=PENDING.lock().unwrap_or_else(|e|e.into_inner()).take().ok_or("no_pair")?;
    if !p.sibling || p.camera.is_none() {return Err("incomplete");}
    if !fresh(now,p.frame) || !fresh(now,bound.frame) {return Err("age");}
    if stock!=p.camera.map(|v|(v,p.frame)) {return Err("camera");}
    if hit!=Some((p.primary.id,p.frame)) {return Err("source");}
    if p.key.depth.dim!=bound.size {return Err("grid");}
    if p.key.depth.id!=bound.depth_resource && p.key.aux.id!=bound.depth_resource {return Err("depth");}
    let expected=if p.key.depth.id==bound.depth_resource {&p.key.depth}else{&p.key.aux};
    let held=crate::resource::held_texture(bound.depth_resource).ok_or("retired")?;
    let current=crate::resource::host_copy_made(held.get()).ok_or("retired")?;
    if !Arc::ptr_eq(&expected.copy,&current) {return Err("recycled");}
    if raw(){return verify_raw(&p);}
    Ok(p.stamp)
}

pub(super) fn bind(list:&HostList,stamp:u32) {
    let device=gpu().expect("PT_RR_AUTO camera accepted only after writer allocation");
    order(list,&device.data);
    order(list,&device.counts);
    // SAFETY: the specialized converter appends two root UAVs and one constant.
    unsafe {
        list.list.SetComputeRootUnorderedAccessView(2,device.address);
        list.list.SetComputeRootUnorderedAccessView(3,device.counters);
        list.list.SetComputeRoot32BitConstant(4,stamp,0);
    }
}

pub(super) fn report(rr:u64,why:&str,stamp:u32) {
    let Some(device)=gpu() else {return;};
    if stats() {
        // SAFETY: permanently mapped, bounded aligned dwords. The sampled
        // histogram races GPU increments. Never use it for synchronization.
        let counts:[u32;WORDS]=std::array::from_fn(|i|unsafe {
            std::ptr::read_volatile((device.read as *const u32).add(i))
        });
        if phase() { tracing::info!(rr,why,stamp,?counts,"PT_RR_PHASE samples"); }
        else if tiles() { tracing::info!(rr,why,stamp,?counts,"PT_RR_TILES samples"); }
        else if age() { tracing::info!(rr,why,stamp,?counts,"PT_RR_AGE samples"); }
        else if raw() { tracing::info!(rr,why,stamp,?counts,"PT_RR_RAW samples"); }
        else { tracing::info!(rr,why,stamp,?counts,"PT_RR_AUTO samples"); }
    } else {
        tracing::info!(rr,why,stamp,"PT_RR_AUTO status");
    }
}

pub(crate) const PRE: &str="7168dd781ca7efb9";
pub(crate) const MIX: &str="6d7fe7745ab9c6d8";
pub(crate) fn age() -> bool {mode()==9}
pub(crate) fn tiles() -> bool {mode()==13}
pub(crate) fn phase() -> bool {mode()==17}
pub(crate) fn raw() -> bool {mode()==5 || age() || tiles() || phase()}
pub(crate) fn accepts(id:&str,replaced:bool)->bool {
    match id {
        STD|OTHER=>!replaced && !raw(),
        TILE=>!replaced && tiles(),
        PRE=>!replaced && raw(),
        MIX=>replaced && raw(),
        _=>false,
    }
}
struct RawPacket {
    depth:Image,primary:Image,normals:Image,aux:Image,mask:Image,ray:Image,
    raw:Image,frame:u64,stamp:u32,camera:Option<super::View>,conflict:bool,
}
static PREPARED: Mutex<Option<RawPacket>>=Mutex::new(None);
fn ticket(id:&str,read:impl Fn(u8,u32,bool)->Option<usize>,words:&[u32])->Option<u32> {
    let frame=crate::queue::presented()+1;
    if id==TILE && tiles() {return tile_start(frame,read);}
    if id==PRE {
        let mut pending=PREPARED.lock().unwrap_or_else(|e|e.into_inner());
        let overlap=pending.take().is_some_and(|v|v.frame==frame);
        let p=RawPacket {
            depth:Image::new(read(0,94,false)?,19)?,
            primary:Image::new(read(1,14,true)?,41)?,
            normals:Image::new(read(1,8,false)?,87)?,
            aux:Image::new(read(1,6,false)?,44)?,
            mask:Image::new(read(1,17,true)?,42)?,
            ray:Image::new(read(1,13,true)?,42)?,
            raw:Image::new(read(1,15,true)?,34)?,
            frame,stamp:if tiles(){tile_join(frame,&read)?}else{next()?},camera:None,conflict:overlap,
        };
        if p.depth.dim!=p.normals.dim || p.depth.dim!=p.aux.dim
            || p.raw.dim.map(|v|2*v)!=p.depth.dim || p.raw.dim!=p.ray.dim
            || p.raw.dim!=p.mask.dim || p.raw.dim!=p.primary.dim {return None;}
        let stamp=p.stamp;
        *pending=Some(p);
        return Some(stamp);
    }
    // Mixed WithFar also runs for water and alpha. They have a dummy 1x1
    // UAV 17 and no matching 1/9. They must never clobber the opaque packet.
    if id!=MIX {return None;}
    let normals=Image::new(read(1,9,false)?,87)?;
    let ray=Image::new(read(1,17,true)?,42)?;
    if ray.dim.map(|v|v*2)!=normals.dim {return None;}
    let mut pending=PREPARED.lock().unwrap_or_else(|e|e.into_inner());
    let p=pending.as_mut()?;
    if p.camera.is_some() || p.frame!=frame || p.ray!=ray || p.normals!=normals
        || p.depth!=Image::new(read(0,94,false)?,19)?
        || p.primary!=Image::new(read(1,10,false)?,41)?
        || p.raw!=Image::new(read(1,18,true)?,34)?
        || p.mask!=Image::new(read(1,20,true)?,42)? {
        p.conflict=true;
        return None;
    }
    p.camera=Some(super::View::of_constants(words)?);
    Some(p.stamp)
}

fn verify_raw(p:&Packet)->Result<u32,&'static str>{
    let q=PREPARED.lock().unwrap_or_else(|e|e.into_inner()).take().ok_or("raw_absent")?;
    if q.conflict {return Err("raw_conflict");}
    if q.frame!=p.frame {return Err("raw_tick");}
    if q.camera.is_none() {return Err("raw_no_trace");}
    if q.camera!=p.camera {return Err("raw_camera");}
    if q.depth!=p.key.depth || q.primary!=p.primary || q.raw!=p.raw
        || q.mask!=p.key.mask || q.normals!=p.normals || q.aux!=p.key.aux {return Err("raw_surface");}
    Ok(q.stamp)
}

pub(crate) const TILE:&str="2cc4c197ee29e291";
struct TilePacket {
    frame:u64,
    stamp:u32,
    mask:Image,
    stencil:Image,
    conflict:bool,
}
static TILING: Mutex<Option<TilePacket>>=Mutex::new(None);
fn tile_start(frame:u64,read:impl Fn(u8,u32,bool)->Option<usize>)->Option<u32> {
    let mut tile=TILING.lock().unwrap_or_else(|e|e.into_inner());
    let overlap=tile.take().is_some_and(|q|q.frame==frame);
    let mask=Image::new(read(1,14,true)?,42)?;
    let stencil=Image::new(read(1,1,false)?,44)?;
    if mask.dim.map(|v|v*2)!=stencil.dim {return None;}
    let stamp=next()?;
    *tile=Some(TilePacket {frame,stamp,mask,stencil,conflict:overlap});
    Some(stamp)
}
fn tile_join(frame:u64,read:&impl Fn(u8,u32,bool)->Option<usize>)->Option<u32> {
    let q=TILING.lock().unwrap_or_else(|e|e.into_inner()).take()?;
    if q.conflict || q.frame!=frame || q.mask!=Image::new(read(1,17,true)?,42)?
        || q.stencil!=Image::new(read(1,6,false)?,44)? {return None;}
    Some(q.stamp)
}
