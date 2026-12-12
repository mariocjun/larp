//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_HEAP_TIER_2, ID3D12Heap,
    ID3D12Resource,
};

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    layouts: Vec<Layout>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const COUNTS: usize = 8;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).members.insert(address, Member { object, end, desc, casts });
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if s.members.get(&address).is_some_and(|m| m.object == object) {
        s.members.remove(&address);
    }
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
    const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one go, and of reservations
        // the title freed: their heaps stay with what is still placed in
        // them.
        let live = crate::regions::pool_ranges();
        s.layouts.retain(|l| l.placement == placement && live.contains(&l.range));
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return None;
        }
        match lay_out(&s.members, range, placement) {
            Ok(layout) => s.layouts.push(layout),
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
    };
    struct One {
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of the size given.
    let one_heap = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        // One the title gave no pages has no memory of the pool's.
        let mut any = false;
        for page in under(address, m.end) {
            by_page.entry(page).or_default().push(ones.len());
            any = true;
        }
        if !any {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&i| i != ones.len()));
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        ones.push(One { address, desc: m.desc, size, alignment, heap: if one_heap { 0 } else { kind(&m.desc) } });
    }
    let mut shares = BitMatrix::new(ones.len());
    for there in by_page.values() {
        for &i in there {
            for &j in there {
                if i != j {
                    shares.set(i, j);
                }
            }
        }
    }
    let heaps_n = if one_heap { 1 } else { 3 };
    let mut offsets = vec![0u64; ones.len()];
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    for h in 0..heaps_n {
        let group: Vec<usize> = (0..ones.len()).filter(|&i| ones[i].heap == h).collect();
        if group.is_empty() {
            continue;
        }
        let items: Vec<PackItem> = group
            .iter()
            .map(|&i| PackItem {
                id: i,
                size: ones[i].size,
                alignment: ones[i].alignment,
                tie_key: ones[i].address,
            })
            .collect();
        let group_offsets = pack_heap(&items, &shares);
        for (&idx, &at) in group.iter().zip(&group_offsets) {
            offsets[idx] = at;
            placed[h].push((at, at + ones[idx].size, idx));
        }
    }
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: flags[n],
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        // The pool's members are the title's render targets and depth
        // buffers; with a host copy each they are committed and tagged by
        // `crate::resource` (`residency::for_texture_flags`), placed here
        // they take their heap's priority, which is theirs (high) unless
        // turned off (`residency::alias_pool`, LARP_RESIDENCY_ALIAS_POOL=0).
        if crate::residency::alias_pool() {
            crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Critical);
        }
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    tracing::debug!(
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s), members overlapping only where the title has them share a page",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
    );
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| (o.address, Place { heap: o.heap, offset: offsets[i], desc: o.desc }))
        .collect();
    Ok(Layout { range, placement, heaps, places })
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
pub(crate) fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
    );
}

/// Flat row-major bitset matrix (`n x n`) storing the symmetric page-sharing
/// relation (`shares(i, j) == true` iff `i` and `j` share at least one physical
/// console page and may overlap in host heap offsets).
struct BitMatrix {
    words: usize,
    bits: Vec<u64>,
}

impl BitMatrix {
    fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        Self {
            words,
            bits: vec![0u64; n * words],
        }
    }

    #[inline]
    fn set(&mut self, i: usize, j: usize) {
        self.bits[i * self.words + (j >> 6)] |= 1u64 << (j & 63);
    }

    #[inline]
    fn get(&self, i: usize, j: usize) -> bool {
        (self.bits[i * self.words + (j >> 6)] & (1u64 << (j & 63))) != 0
    }
}

#[derive(Clone, Copy)]
struct PackItem {
    id: usize,
    size: u64,
    alignment: u64,
    tie_key: usize,
}

#[derive(Clone, Copy)]
enum FitMode {
    FirstFit,
    BestFitGap,
}

/// Packs one heap's alias-pool members into non-overlapping aligned offsets
/// (for every pair not sharing a console page) using conflict-graph heuristics:
///
/// 1. Replaces the naive `O(n^3)` scan with an exact `O(n^2)` single-sweep
///    interval placement over sorted intervals.
/// 2. Evaluates a deterministic portfolio over the weighted conflict graph
///    (edges where `!shares(i, j)`):
///    - baseline `Reverse(size)` First-Fit (guarantees result is never worse
///      than before),
///    - `Reverse(size)` Best-Fit-Gap,
///    - weighted conflict degree (`sum_{j conflicts i} size[j]`, Chaitin/Briggs),
///    - `size + weighted conflict degree`,
///    - heavy weighted clique core first (greedy clique lower bound),
///    - dynamic weighted DSATUR (Brélaz 1979 adapted to byte-weighted conflicts).
/// 3. Runs bounded critical-path promotion iterations on the best permutation,
///    terminating early if makespan reaches the weighted clique lower bound.
fn pack_heap(items: &[PackItem], shares: &BitMatrix) -> Vec<u64> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    // Build local conflict adjacency bitmatrix (m x m, where conflict(a, b) = a != b && !shares(id[a], id[b])).
    let mut conflict = BitMatrix::new(n);
    let mut wdeg = vec![0u64; n];
    for a in 0..n {
        let ia = items[a].id;
        for b in (a + 1)..n {
            let ib = items[b].id;
            if !shares.get(ia, ib) {
                conflict.set(a, b);
                conflict.set(b, a);
                wdeg[a] = wdeg[a].saturating_add(items[b].size);
                wdeg[b] = wdeg[b].saturating_add(items[a].size);
            }
        }
    }

    let mut placed_buf: Vec<(u64, u64, usize)> = Vec::with_capacity(n);
    let mut trial_offsets = vec![0u64; n];

    // 1. Baseline ordering: Reverse(size), First-Fit (guarantees monotonicity vs previous code).
    let mut by_size: Vec<usize> = (0..n).collect();
    by_size.sort_by_key(|&i| (std::cmp::Reverse(items[i].size), items[i].tie_key));
    let mut best_top = eval_order(items, &conflict, &by_size, FitMode::FirstFit, &mut placed_buf, &mut trial_offsets);
    let mut best_offsets = trial_offsets.clone();
    let mut best_order = by_size.clone();
    let mut best_mode = FitMode::FirstFit;

    // Lower bound: greedy heavy weighted clique (no valid packing can beat `clique_lb`).
    let (clique, clique_lb) = greedy_weighted_clique(items, &conflict, &wdeg);
    if best_top <= clique_lb {
        return best_offsets;
    }

    let mut consider = |order: &[usize], mode: FitMode| -> bool {
        let top = eval_order(items, &conflict, order, mode, &mut placed_buf, &mut trial_offsets);
        if top < best_top {
            best_top = top;
            best_offsets.copy_from_slice(&trial_offsets);
            best_order.clear();
            best_order.extend_from_slice(order);
            best_mode = mode;
        }
        best_top <= clique_lb
    };

    // 2. Reverse(size) with Best-Fit-Gap.
    if consider(&by_size, FitMode::BestFitGap) {
        return best_offsets;
    }

    // 3. Alignment-first (eliminates 4 MiB MSAA alignment holes mid-heap).
    let mut by_align: Vec<usize> = (0..n).collect();
    by_align.sort_by_key(|&i| {
        (
            std::cmp::Reverse(items[i].alignment),
            std::cmp::Reverse(items[i].size),
            items[i].tie_key,
        )
    });
    if consider(&by_align, FitMode::FirstFit) || consider(&by_align, FitMode::BestFitGap) {
        return best_offsets;
    }

    // 4. Weighted conflict degree (Chaitin/Briggs interference weight).
    let mut by_wdeg: Vec<usize> = (0..n).collect();
    by_wdeg.sort_by_key(|&i| (std::cmp::Reverse(wdeg[i]), std::cmp::Reverse(items[i].size), items[i].tie_key));
    if consider(&by_wdeg, FitMode::FirstFit) || consider(&by_wdeg, FitMode::BestFitGap) {
        return best_offsets;
    }

    // 5. Size + weighted conflict degree (proxy for heaviest clique neighborhood).
    let mut by_total: Vec<usize> = (0..n).collect();
    by_total.sort_by_key(|&i| {
        (
            std::cmp::Reverse(items[i].size.saturating_add(wdeg[i])),
            std::cmp::Reverse(items[i].size),
            items[i].tie_key,
        )
    });
    if consider(&by_total, FitMode::FirstFit) || consider(&by_total, FitMode::BestFitGap) {
        return best_offsets;
    }

    // 6. Heavy weighted clique core first, followed by remaining items by Reverse(size).
    let mut in_clique = vec![false; n];
    let mut clique_first = Vec::with_capacity(n);
    for &u in &clique {
        in_clique[u] = true;
        clique_first.push(u);
    }
    clique_first.sort_by_key(|&i| (std::cmp::Reverse(items[i].alignment), std::cmp::Reverse(items[i].size), items[i].tie_key));
    for &u in &by_size {
        if !in_clique[u] {
            clique_first.push(u);
        }
    }
    if consider(&clique_first, FitMode::FirstFit) || consider(&clique_first, FitMode::BestFitGap) {
        return best_offsets;
    }

    // 7. Dynamic Weighted-DSATUR (Brélaz 1979 adapted to DSA byte saturation).
    let dsatur = weighted_dsatur_order(items, &conflict, &wdeg);
    if consider(&dsatur, FitMode::FirstFit) || consider(&dsatur, FitMode::BestFitGap) {
        return best_offsets;
    }
    drop(consider);

    // 8. Critical-path promotion: test promoting the highest-ending vertex and
    // its blocking chain to the front (up to 8 single-vertex + 4 chain rounds,
    // stopping early on clique optimality).
    let mut run_critical = |full_chain: bool, rounds: usize| {
        let mut cur_order = best_order.clone();
        let mut cur_offsets = best_offsets.clone();
        let mut cur_top = best_top;
        let mut cur_mode = best_mode;
        let mut in_chain = vec![false; n];
        for _ in 0..rounds {
            if best_top <= clique_lb {
                break;
            }
            let Some(mut cur_v) = (0..n)
                .filter(|&u| cur_offsets[u] + items[u].size == cur_top)
                .max_by_key(|&u| (items[u].size, items[u].alignment))
            else {
                break;
            };
            in_chain.fill(false);
            let mut chain = vec![cur_v];
            in_chain[cur_v] = true;
            if full_chain {
                while cur_offsets[cur_v] > 0 {
                    let target_start = cur_offsets[cur_v];
                    let blocker = (0..n)
                        .filter(|&j| {
                            !in_chain[j]
                                && conflict.get(cur_v, j)
                                && cur_offsets[j] + items[j].size <= target_start
                        })
                        .max_by_key(|&j| (cur_offsets[j] + items[j].size, items[j].size));
                    let Some(prev) = blocker else {
                        break;
                    };
                    in_chain[prev] = true;
                    chain.push(prev);
                    cur_v = prev;
                }
                chain.reverse();
            }
            let mut next_order = Vec::with_capacity(n);
            next_order.extend_from_slice(&chain);
            for &u in &cur_order {
                if !in_chain[u] {
                    next_order.push(u);
                }
            }
            if next_order == cur_order {
                break;
            }
            cur_order = next_order;
            let alt_mode = match cur_mode {
                FitMode::FirstFit => FitMode::BestFitGap,
                FitMode::BestFitGap => FitMode::FirstFit,
            };
            let top_a = eval_order(items, &conflict, &cur_order, cur_mode, &mut placed_buf, &mut trial_offsets);
            if top_a < best_top {
                best_top = top_a;
                best_offsets.copy_from_slice(&trial_offsets);
                best_order.clear();
                best_order.extend_from_slice(&cur_order);
                best_mode = cur_mode;
                cur_offsets.copy_from_slice(&trial_offsets);
                cur_top = top_a;
                continue;
            }
            let top_b = eval_order(items, &conflict, &cur_order, alt_mode, &mut placed_buf, &mut trial_offsets);
            if top_b < best_top {
                best_top = top_b;
                best_offsets.copy_from_slice(&trial_offsets);
                best_order.clear();
                best_order.extend_from_slice(&cur_order);
                best_mode = alt_mode;
                cur_offsets.copy_from_slice(&trial_offsets);
                cur_top = top_b;
                cur_mode = alt_mode;
                continue;
            }
            if top_b < top_a {
                cur_offsets.copy_from_slice(&trial_offsets);
                cur_top = top_b;
                cur_mode = alt_mode;
            } else {
                // Re-populate cur_offsets for top_a only if continuing.
                let _ = eval_order(items, &conflict, &cur_order, cur_mode, &mut placed_buf, &mut cur_offsets);
                cur_top = top_a;
            }
        }
    };
    run_critical(false, 8);
    run_critical(true, 4);

    best_offsets
}

/// Evaluates one placement permutation in exact `O(n^2)` time by keeping
/// `placed` sorted by interval start (`from`).
fn eval_order(
    items: &[PackItem],
    conflict: &BitMatrix,
    order: &[usize],
    mode: FitMode,
    placed: &mut Vec<(u64, u64, usize)>,
    offsets: &mut [u64],
) -> u64 {
    placed.clear();
    let mut top = 0u64;
    for &i in order {
        let size = items[i].size;
        let align = items[i].alignment;
        let at = match mode {
            FitMode::FirstFit => {
                let mut at = 0u64;
                for &(from, to, j) in placed.iter() {
                    if !conflict.get(i, j) || to <= at {
                        continue;
                    }
                    if from >= at.saturating_add(size) {
                        break;
                    }
                    at = to.next_multiple_of(align);
                }
                at
            }
            FitMode::BestFitGap => {
                let mut at = 0u64;
                let mut best_gap: Option<(u64, u64)> = None; // (slack, offset)
                for &(from, to, j) in placed.iter() {
                    if !conflict.get(i, j) || to <= at {
                        continue;
                    }
                    let end = at.saturating_add(size);
                    if from >= end {
                        let slack = from - end;
                        if best_gap.is_none_or(|(bs, _)| slack < bs) {
                            best_gap = Some((slack, at));
                            if slack == 0 {
                                break;
                            }
                        }
                    }
                    let next_at = to.next_multiple_of(align);
                    if next_at > at {
                        at = next_at;
                    }
                }
                match best_gap {
                    Some((_, gap_at)) => gap_at,
                    None => at,
                }
            }
        };
        let end = at + size;
        offsets[i] = at;
        if end > top {
            top = end;
        }
        let pos = placed.partition_point(|&(from, _, _)| from <= at);
        placed.insert(pos, (at, end, i));
    }
    top
}

/// Greedy heavy weighted clique in the conflict graph in `O(seeds * n^2)` via
/// incremental candidate-neighborhood weights. Every valid packing has makespan
/// `>= sum_of_sizes`.
fn greedy_weighted_clique(items: &[PackItem], conflict: &BitMatrix, wdeg: &[u64]) -> (Vec<usize>, u64) {
    let n = items.len();
    let mut best_clique = Vec::new();
    let mut best_weight = 0u64;

    let mut seeds: Vec<usize> = (0..n).collect();
    seeds.sort_by_key(|&i| (std::cmp::Reverse(items[i].size.saturating_add(wdeg[i])), items[i].tie_key));
    seeds.truncate(6);

    let mut cand = Vec::with_capacity(n);
    let mut clique = Vec::with_capacity(n);
    let mut cand_wdeg = vec![0u64; n];
    let mut removed = Vec::with_capacity(n);
    for &seed in &seeds {
        clique.clear();
        clique.push(seed);
        let mut weight = items[seed].size;
        cand.clear();
        for v in 0..n {
            if conflict.get(seed, v) {
                cand.push(v);
            }
        }
        // Compute initial intra-candidate weighted degrees once per seed: O(|cand|^2).
        for &v in &cand {
            let mut s = 0u64;
            for &u in &cand {
                if conflict.get(v, u) {
                    s = s.saturating_add(items[u].size);
                }
            }
            cand_wdeg[v] = s;
        }
        while !cand.is_empty() {
            let mut pick_idx = 0usize;
            let mut pick_score = (0u64, 0u64, std::cmp::Reverse(usize::MAX));
            for (ci, &v) in cand.iter().enumerate() {
                let score = (
                    items[v].size.saturating_add(cand_wdeg[v]),
                    items[v].size,
                    std::cmp::Reverse(items[v].tie_key),
                );
                if score > pick_score {
                    pick_score = score;
                    pick_idx = ci;
                }
            }
            let chosen = cand.swap_remove(pick_idx);
            clique.push(chosen);
            weight = weight.saturating_add(items[chosen].size);
            removed.clear();
            removed.push(chosen);
            let mut k = 0usize;
            while k < cand.len() {
                let u = cand[k];
                if conflict.get(chosen, u) {
                    k += 1;
                } else {
                    removed.push(cand.swap_remove(k));
                }
            }
            // Incrementally subtract removed vertices from remaining candidates' degrees.
            for &r in &removed {
                let rw = items[r].size;
                for &v in &cand {
                    if conflict.get(v, r) {
                        cand_wdeg[v] = cand_wdeg[v].saturating_sub(rw);
                    }
                }
            }
        }
        if weight > best_weight {
            best_weight = weight;
            best_clique.clear();
            best_clique.extend_from_slice(&clique);
        }
    }
    (best_clique, best_weight)
}

/// Dynamic weighted DSATUR ordering (Brélaz 1979 adapted to byte-weighted DSA):
/// at each step picks the unplaced vertex with highest conflicting already-placed
/// bytes + own size, breaking ties by static weighted degree and own size.
fn weighted_dsatur_order(items: &[PackItem], conflict: &BitMatrix, wdeg: &[u64]) -> Vec<usize> {
    let n = items.len();
    let mut used = vec![false; n];
    let mut sat_bytes = vec![0u64; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let mut best = 0usize;
        let mut best_key = (0u64, 0u64, 0u64, std::cmp::Reverse(usize::MAX));
        let mut found = false;
        for i in 0..n {
            if used[i] {
                continue;
            }
            let key = (
                sat_bytes[i].saturating_add(items[i].size),
                wdeg[i],
                items[i].size,
                std::cmp::Reverse(items[i].tie_key),
            );
            if !found || key > best_key {
                found = true;
                best_key = key;
                best = i;
            }
        }
        used[best] = true;
        order.push(best);
        let w = items[best].size;
        for j in 0..n {
            if !used[j] && conflict.get(best, j) {
                sat_bytes[j] = sat_bytes[j].saturating_add(w);
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline_pack(items: &[PackItem], shares: &BitMatrix) -> Vec<u64> {
        let mut order: Vec<usize> = (0..items.len()).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(items[i].size), items[i].tie_key));
        let mut placed: Vec<(u64, u64, usize)> = Vec::new();
        let mut ends: Vec<u64> = vec![0];
        let mut offsets = vec![0u64; items.len()];
        for &i in &order {
            let one = &items[i];
            let at = ends
                .iter()
                .map(|&end| end.next_multiple_of(one.alignment))
                .find(|&at| {
                    placed
                        .iter()
                        .all(|&(from, to, j)| to <= at || from >= at + one.size || shares.get(one.id, items[j].id))
                })
                .unwrap_or(0);
            offsets[i] = at;
            placed.push((at, at + one.size, i));
            let end = at + one.size;
            if let Err(spot) = ends.binary_search(&end) {
                ends.insert(spot, end);
            }
        }
        offsets
    }

    fn verify_valid(items: &[PackItem], shares: &BitMatrix, offsets: &[u64]) -> u64 {
        assert_eq!(items.len(), offsets.len());
        let mut top = 0u64;
        for i in 0..items.len() {
            assert_eq!(offsets[i] % items[i].alignment, 0, "unaligned offset for item {i}");
            let end_i = offsets[i] + items[i].size;
            if end_i > top {
                top = end_i;
            }
            for j in (i + 1)..items.len() {
                if !shares.get(items[i].id, items[j].id) {
                    let end_j = offsets[j] + items[j].size;
                    assert!(
                        end_i <= offsets[j] || end_j <= offsets[i],
                        "conflicting items {i} [{}, {}) and {j} [{}, {}) overlap!",
                        offsets[i],
                        end_i,
                        offsets[j],
                        end_j
                    );
                }
            }
        }
        top
    }

    /// Counterexample where `Reverse(size)` First-Fit fragments the heap above
    /// the 30 MiB weighted clique lower bound, whereas conflict-graph packing
    /// hits the exact 30 MiB optimum.
    #[test]
    fn conflict_graph_packing_beats_reverse_size_on_fragmented_alias_graph() {
        const MB: u64 = 1 << 20;
        // Clique {X(10), Y(10), Z(10)} = 30 MiB; W(16) shares with X and Z (conflicts Y, U);
        // U(14) shares with Y and Z (conflicts W, X). Reverse(size) puts W@0..16, U@16..30,
        // forcing Z to 26..36 (36 MiB). Clique-first puts Y@0..10, X@10..20, Z@20..30,
        // fitting W@10..26 and U@0..14 inside 30 MiB.
        let items = vec![
            PackItem { id: 0, size: 16 * MB, alignment: 64 << 10, tie_key: 0 },
            PackItem { id: 1, size: 14 * MB, alignment: 64 << 10, tie_key: 1 },
            PackItem { id: 2, size: 10 * MB, alignment: 64 << 10, tie_key: 2 },
            PackItem { id: 3, size: 10 * MB, alignment: 64 << 10, tie_key: 3 },
            PackItem { id: 4, size: 10 * MB, alignment: 64 << 10, tie_key: 4 },
        ];
        let mut shares = BitMatrix::new(5);
        for (a, b) in [(0, 2), (0, 4), (1, 3), (1, 4)] {
            shares.set(a, b);
            shares.set(b, a);
        }
        let base_off = baseline_pack(&items, &shares);
        let base_top = verify_valid(&items, &shares, &base_off);
        let opt_off = pack_heap(&items, &shares);
        let opt_top = verify_valid(&items, &shares, &opt_off);
        assert!(
            opt_top < base_top,
            "expected conflict-graph packing ({} MB) to beat Reverse(size) baseline ({} MB)",
            opt_top >> 20,
            base_top >> 20
        );
        assert_eq!(opt_top, 30 * MB, "should hit exact 30 MB weighted clique lower bound");
    }

    #[test]
    fn pack_heap_matches_invariants_and_never_regresses_on_random_render_graphs() {
        const PAGE_U64: u64 = 64 << 10;
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut total_base = 0u64;
        let mut total_opt = 0u64;
        let mut improved_cases = 0usize;
        for seed in 0..20usize {
            let n = 64 + (seed % 5) * 32;
            let passes = 24usize;
            let mut items = Vec::with_capacity(n);
            let mut life = Vec::with_capacity(n);
            for i in 0..n {
                let start = (next() as usize) % passes;
                let span = 1 + ((next() as usize) % 7);
                let end = (start + span).min(passes);
                life.push((start, end));
                let mb_pages = 1 + (next() % 192); // 64 KiB .. 12 MiB
                let align = if next() % 16 == 0 { 4 << 20 } else { PAGE_U64 };
                items.push(PackItem {
                    id: i,
                    size: (mb_pages * PAGE_U64).next_multiple_of(PAGE_U64),
                    alignment: align,
                    tie_key: i * 0x10000,
                });
            }
            // Non-overlapping pass lifetimes share pages on the console; add sparse extra
            // conflict edges (simulating non-contiguous console pages that don't overlap).
            let mut shares = BitMatrix::new(n);
            for i in 0..n {
                for j in (i + 1)..n {
                    let disjoint_time = life[i].1 <= life[j].0 || life[j].1 <= life[i].0;
                    if disjoint_time && (next() % 100) < 75 {
                        shares.set(i, j);
                        shares.set(j, i);
                    }
                }
            }
            let base_off = baseline_pack(&items, &shares);
            let base_top = verify_valid(&items, &shares, &base_off);
            let opt_off = pack_heap(&items, &shares);
            let opt_top = verify_valid(&items, &shares, &opt_off);
            assert!(opt_top <= base_top, "seed {seed}: pack_heap regressed ({opt_top} > {base_top})");
            total_base += base_top;
            total_opt += opt_top;
            if opt_top < base_top {
                improved_cases += 1;
            }
        }
        assert!(improved_cases > 0, "expected pack_heap to improve over Reverse(size) on render-graph instances");
        eprintln!(
            "20 render-graph instances: base={} MiB -> opt={} MiB (saved {} MiB, improved {}/20)",
            total_base >> 20,
            total_opt >> 20,
            (total_base - total_opt) >> 20,
            improved_cases
        );
    }

    #[test]
    #[ignore = "release benchmark over 640-member Xbox-scale alias-pool graphs"]
    fn benchmark_640_member_alias_pool_packing() {
        const PAGE_U64: u64 = 64 << 10;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut sum_base = 0u64;
        let mut sum_opt = 0u64;
        let mut sum_lb = 0u64;
        let mut t_base_ms = 0.0f64;
        let mut t_opt_ms = 0.0f64;
        for trial in 0..10 {
            let n = 641usize;
            let passes = 48usize;
            let mut items = Vec::with_capacity(n);
            let mut life = Vec::with_capacity(n);
            for i in 0..n {
                let is_persistent = i < 40;
                let (s, e) = if is_persistent {
                    (0, passes)
                } else {
                    let s = (next() as usize) % passes;
                    let span = 1 + ((next() as usize) % 10);
                    (s, (s + span).min(passes))
                };
                life.push((s, e));
                let pages = match next() % 10 {
                    0 => 64 + (next() % 320),  // 4..24 MiB RT/depth
                    1..=3 => 16 + (next() % 96), // 1..7 MiB
                    _ => 1 + (next() % 24),      // 64 KiB..1.5 MiB
                };
                let align = if pages >= 64 && next() % 6 == 0 { 4 << 20 } else { PAGE_U64 };
                items.push(PackItem {
                    id: i,
                    size: pages * PAGE_U64,
                    alignment: align,
                    tie_key: i * 0x10000,
                });
            }
            let mut shares = BitMatrix::new(n);
            for i in 0..n {
                for j in (i + 1)..n {
                    let disjoint = life[i].1 <= life[j].0 || life[j].1 <= life[i].0;
                    if disjoint && (next() % 100) < 70 {
                        shares.set(i, j);
                        shares.set(j, i);
                    }
                }
            }
            let tb = std::time::Instant::now();
            let base_off = baseline_pack(&items, &shares);
            t_base_ms += tb.elapsed().as_secs_f64() * 1000.0;
            let base_top = verify_valid(&items, &shares, &base_off);

            let to = std::time::Instant::now();
            let opt_off = pack_heap(&items, &shares);
            t_opt_ms += to.elapsed().as_secs_f64() * 1000.0;
            let opt_top = verify_valid(&items, &shares, &opt_off);

            // Compute greedy clique lower bound for distance-to-optimal report.
            let mut conflict = BitMatrix::new(n);
            let mut wdeg = vec![0u64; n];
            for a in 0..n {
                for b in (a + 1)..n {
                    if !shares.get(a, b) {
                        conflict.set(a, b);
                        conflict.set(b, a);
                        wdeg[a] += items[b].size;
                        wdeg[b] += items[a].size;
                    }
                }
            }
            let (_, lb) = greedy_weighted_clique(&items, &conflict, &wdeg);
            sum_base += base_top;
            sum_opt += opt_top;
            sum_lb += lb;
            eprintln!(
                "trial {trial}: unshared={} MiB | clique_LB={} MiB | base={} MiB | opt={} MiB (delta={:+} MiB)",
                items.iter().map(|x| x.size).sum::<u64>() >> 20,
                lb >> 20,
                base_top >> 20,
                opt_top >> 20,
                (opt_top as i64 - base_top as i64) >> 20
            );
        }
        eprintln!(
            "MEAN (10 x 641-member pools): clique_LB={:.1} MiB | base={:.1} MiB ({:.2} ms) | opt={:.1} MiB ({:.2} ms) | avg_saved={:.1} MiB ({:.2}%)",
            (sum_lb as f64) / (10.0 * 1048576.0),
            (sum_base as f64) / (10.0 * 1048576.0),
            t_base_ms / 10.0,
            (sum_opt as f64) / (10.0 * 1048576.0),
            t_opt_ms / 10.0,
            ((sum_base - sum_opt) as f64) / (10.0 * 1048576.0),
            100.0 * (sum_base - sum_opt) as f64 / sum_base as f64
        );
    }
}
