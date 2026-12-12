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
//! **Tiled.** A placed resource is one range of its heap, so the packing
//! above held 476-499 MB for 272 MB of the title's pages. Where the host
//! has one heap for any resource and tiled resources of the second tier,
//! the copies are reserved instead and their 64 KiB tiles mapped to the
//! heap's tiles as the title maps its pages ([`tile_layout`], [`map`]):
//! a heap tile for each of the title's pages, each copy's tiles over its
//! pages in address order. The restriction holds tile by tile: a heap tile
//! holds only members that share a page with each other. A copy larger
//! than the title's (a depth and stencil format of 8 bytes for the
//! console's 5) takes tiles past its pages wherever every member there
//! shares with it; what the host refuses to reserve (depth and stencil) is
//! placed whole in the same heap, over the pages of its own. The mappings
//! go to the graphics queue ahead of the next submission's lists
//! ([`send`]). A drive as a Series S: 389 MB for the 644 resources.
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
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_HEAP_TIER_2, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, D3D12_TILE_MAPPING_FLAG_NONE,
    D3D12_TILE_REGION_SIZE, D3D12_TILED_RESOURCE_COORDINATE, D3D12_TILED_RESOURCES_TIER_2, D3D12_TILED_RESOURCES_TIER_3,
    ID3D12Heap, ID3D12Resource,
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
    /// In a layout of tiles: the heap tile of each of its tiles.
    tiles: Option<Arc<[u32]>>,
}

/// Where a host copy goes ([`texture`], [`buffer`]): placed in a heap at an
/// offset, or reserved with its tiles mapped to the heap's tiles named
/// ([`map`]).
pub(crate) enum Where {
    Placed(ID3D12Heap, u64),
    Tiled(ID3D12Heap, Arc<[u32]>),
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
/// A reserved copy with more tiles than laid out (or that could not hold
/// its heap): made on its own.
const MORE_TILES: usize = 8;
const COUNTS: usize = 9;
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
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<Where> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<Where> {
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

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<Where> {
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
    let heap = layout.heaps[place.heap].clone();
    Some(match &place.tiles {
        Some(tiles) => Where::Tiled(heap, tiles.clone()),
        None => Where::Placed(heap, place.offset),
    })
}

/// The bytes a reserved texture of `desc` takes in tiles (as the host lays
/// it out in 64 KiB tiles of undefined swizzle).
fn tiled_size(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    let desc = reserved_desc(desc);
    // SAFETY: a plain query on a live device.
    let info = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some(info.SizeInBytes)
}

/// `desc` as a reserved resource is made: a texture in 64 KiB tiles.
pub(crate) fn reserved_desc(desc: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    let mut desc = *desc;
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    }
    desc.Alignment = 0;
    desc
}

/// Mappings to send ahead of the next submission's lists ([`send`]): each
/// resource, its heap, the heap's tile ranges (first, count) its tiles go
/// to in order, and its tiles.
struct Mapping {
    resource: ID3D12Resource,
    heap: ID3D12Heap,
    ranges: Vec<(u32, u32)>,
    tiles: u32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Mapping {}

static MAPPINGS: Mutex<Vec<Mapping>> = Mutex::new(Vec::new());
static MAPPINGS_DUE: AtomicBool = AtomicBool::new(false);

/// The heap tiles `tiles` names, as ranges of tiles next to each other.
fn ranges(tiles: &[u32]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &t in tiles {
        match out.last_mut() {
            Some((first, count)) if *first + *count == t => *count += 1,
            _ => out.push((t, 1)),
        }
    }
    out
}

/// Reserved `resource` ([`Where::Tiled`]) gets its tiles mapped to `heap`'s
/// tiles `tiles` names, on the graphics queue ahead of the next
/// submission's lists ([`send`]), and holds the heap ([`hold`]). `false`
/// where it has more tiles than laid out, or cannot hold the heap: the
/// caller lets it go and makes the copy on its own.
pub(crate) fn map(resource: &ID3D12Resource, heap: &ID3D12Heap, tiles: &[u32]) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let mut count = 0u32;
    // SAFETY: a plain query on a live reserved resource; only the count is
    // asked for.
    unsafe { host.device.GetResourceTiling(resource, Some(&mut count), None, None, None, 0, std::ptr::null_mut()) };
    if count == 0 || count as usize > tiles.len() || !hold(resource, heap) {
        COUNT[MORE_TILES].fetch_add(1, Relaxed);
        return false;
    }
    let mapping = Mapping { resource: resource.clone(), heap: heap.clone(), ranges: ranges(&tiles[..count as usize]), tiles: count };
    MAPPINGS.lock().unwrap_or_else(|e| e.into_inner()).push(mapping);
    MAPPINGS_DUE.store(true, Release);
    true
}

/// The mappings made since the last submission ([`map`]), on the graphics
/// queue ahead of this one's lists (`Host::submit`, as `crate::sparse`'s):
/// new mappings, which nothing sent before reaches.
pub(crate) fn send(host: &crate::host::Host) {
    if !MAPPINGS_DUE.swap(false, Acquire) {
        return;
    }
    let mappings = std::mem::take(&mut *MAPPINGS.lock().unwrap_or_else(|e| e.into_inner()));
    if mappings.is_empty() {
        return;
    }
    host.tiles_send(false, |queue| {
        for m in &mappings {
            let first = [D3D12_TILED_RESOURCE_COORDINATE::default()];
            let size = [D3D12_TILE_REGION_SIZE { NumTiles: m.tiles, UseBox: false.into(), ..Default::default() }];
            let starts: Vec<u32> = m.ranges.iter().map(|r| r.0).collect();
            let counts: Vec<u32> = m.ranges.iter().map(|r| r.1).collect();
            // SAFETY: our queue, a live reserved resource and heap; one
            // region of every tile of the resource, from its first, in the
            // resource's tile order; ranges as many as their arrays, inside
            // the heap (laid out so).
            unsafe {
                queue.UpdateTileMappings(
                    &m.resource,
                    1,
                    Some(first.as_ptr()),
                    Some(size.as_ptr()),
                    &m.heap,
                    starts.len() as u32,
                    None,
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        }
    });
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
    // Tiles (module comment, "Tiled"): one heap of any resource, every tile
    // of a reserved texture mapped (3D textures need the third tier).
    let tier = options.TiledResourcesTier.0;
    // (Measured on Windows NVIDIA only: AMD and Wine keep the placed layout
    // until they are tried, CONTRIBUTING.md Rule 2.)
    let tiled = one_heap && tier >= D3D12_TILED_RESOURCES_TIER_2.0 && !host.is_amd() && !crate::host::on_wine();
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    // Each member's pages, in address order, each once.
    let mut pages_of: Vec<Vec<[usize; 2]>> = Vec::new();
    for (&address, m) in members.range(range.0..range.1) {
        // One the title gave no pages has no memory of the pool's.
        let mut its: Vec<[usize; 2]> = Vec::new();
        for page in under(address, m.end) {
            if !its.contains(&page) {
                its.push(page);
            }
        }
        if its.is_empty() {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that; and laid out in tiles, where tiles are used.
            let castable = castable_info(host, &m.desc, &m.casts);
            let in_tiles = tiled.then(|| tiled_size(host, &m.desc)).flatten();
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)).max(in_tiles.unwrap_or(0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        for &page in &its {
            by_page.entry(page).or_default().push(ones.len());
        }
        pages_of.push(its);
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
    let mut tile_maps: Vec<Option<std::sync::Arc<[u32]>>> = vec![None; ones.len()];
    let (offsets, placed) = if tiled {
        // Tiles (module comment, "Tiled"): what cannot be reserved (depth
        // and stencil, which the host refuses in tiles; a 3D texture under
        // the third tier) is placed whole in the same heap.
        let whole: Vec<bool> = ones
            .iter()
            .map(|o| {
                (o.desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 != 0
                    || (o.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && tier < D3D12_TILED_RESOURCES_TIER_3.0)
            })
            .collect();
        let sizes: Vec<(u64, u64)> = ones.iter().map(|o| (o.size, o.alignment)).collect();
        let (offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
        let mut placed: Vec<(u64, u64, usize)> =
            (0..ones.len()).filter(|&i| whole[i]).map(|i| (offsets[i], offsets[i] + ones[i].size, i)).collect();
        for (i, map) in maps.into_iter().enumerate() {
            tile_maps[i] = map.map(Into::into);
        }
        placed.push((0, top * PAGE as u64, usize::MAX));
        (offsets, vec![placed])
    } else {
        let packed: Vec<Packed> = ones
            .iter()
            .map(|o| Packed { size: o.size, alignment: o.alignment, heap: o.heap, address: o.address })
            .collect();
        pack(&packed, &shares, heaps_n)
    };
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment =
            there.iter().map(|p| ones.get(p.2).map_or(PAGE as u64, |o| o.alignment)).max().unwrap_or(PAGE as u64);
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
    // Once a layout (a few a run): at info, as the card memory summary.
    tracing::info!(
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s) of {} (the title's pages: {} MB), members overlapping only where the title has \
         them share a page",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
        if tiled { "tiles" } else { "placed resources" },
        (by_page.len() * PAGE) >> 20,
    );
    let places = ones
        .iter()
        .zip(tile_maps)
        .enumerate()
        .map(|(i, (o, tiles))| (o.address, Place { heap: o.heap, offset: offsets[i], desc: o.desc, tiles }))
        .collect();
    Ok(Layout { range, placement, heaps, places })
}

/// The layout of a heap of tiles for members of `sizes` (bytes, alignment),
/// the title's pages under each (`pages_of`, in address order, each once)
/// and which share a page (`shares`): each member's offset (of one placed
/// `whole`, else 0), each other one's heap tile for each of its tiles, and
/// the heap's tiles.
///
/// Every heap tile has the members on it, and a member goes on a tile only
/// if it shares a page with every member there: so two members overlap
/// only where the title has them share a page, as placed members do
/// ([`pack`]), tile by tile. A heap tile stands for each of the title's
/// pages, ordered first by the pages of the whole members, in address
/// order, so that one finds its own pages next to each other; a member in
/// tiles maps its tiles to its pages in address order. Then the whole
/// members, largest first, each at the lowest offset on its alignment
/// where every tile takes it; then the tiles a member has past its pages
/// (the host's copy larger than the title's), each at the first tile that
/// takes it, new tiles past the end where none does.
fn tile_layout(
    sizes: &[(u64, u64)],
    whole: &[bool],
    pages_of: &[Vec<[usize; 2]>],
    shares: &BitMatrix,
) -> (Vec<u64>, Vec<Option<Vec<u32>>>, u64) {
    let tile = PAGE as u64;
    let n = sizes.len();
    let tiles_of = |i: usize| sizes[i].0.div_ceil(tile) as usize;
    // The members in tiles over each page (a member's pages past its tiles
    // are not its).
    let mut over: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for i in (0..n).filter(|&i| !whole[i]) {
        for &page in pages_of[i].iter().take(tiles_of(i)) {
            over.entry(page).or_default().push(i);
        }
    }
    let mut index: HashMap<[usize; 2], u32> = HashMap::new();
    let mut on: Vec<Vec<usize>> = Vec::new();
    let fits = |there: &[usize], i: usize| there.iter().all(|&j| j == i || shares.get(i, j));
    // The whole members first, largest first, each at the lowest offset on
    // its alignment where every tile takes it; a page of its not given a
    // tile yet goes on the tile it lies on there (with the members over
    // it), so the members over its pages share its tiles.
    let mut offsets = vec![0u64; n];
    let mut wholes: Vec<usize> = (0..n).filter(|&i| whole[i]).collect();
    wholes.sort_by_key(|&i| (std::cmp::Reverse(sizes[i].0), i));
    let empty = Vec::new();
    for i in wholes {
        let (count, step) = (tiles_of(i), (sizes[i].1 / tile).max(1) as usize);
        let pages = &pages_of[i];
        let takes = |at: usize| {
            (0..count).all(|k| {
                let there = on.get(at + k).unwrap_or(&empty);
                let fresh = pages.get(k).filter(|p| !index.contains_key(*p));
                fits(there, i)
                    && fresh.is_none_or(|p| {
                        over.get(p).unwrap_or(&empty).iter().all(|&m| !there.contains(&m) && fits(there, m))
                    })
            })
        };
        let mut at = 0;
        while !takes(at) {
            at += step;
        }
        if on.len() < at + count {
            on.resize(at + count, Vec::new());
        }
        for k in 0..count {
            on[at + k].push(i);
            if let Some(&page) = pages.get(k)
                && !index.contains_key(&page)
            {
                index.insert(page, (at + k) as u32);
                on[at + k].extend(over.get(&page).unwrap_or(&empty));
            }
        }
        offsets[i] = at as u64 * tile;
    }
    // Every other page, in the order of their names, on the first tile
    // whose members all share a page with every member over it (a whole
    // one's past its own pages, mostly), else on a new tile.
    let mut rest: Vec<[usize; 2]> = over.keys().filter(|p| !index.contains_key(*p)).copied().collect();
    rest.sort_unstable();
    let whole_tiles = on.len();
    for page in rest {
        let members = &over[&page];
        // (Never a tile a member over it is on already: two of its own
        // tiles would be one.)
        let at = (0..whole_tiles).find(|&t| members.iter().all(|&m| !on[t].contains(&m) && fits(&on[t], m)));
        let at = at.unwrap_or_else(|| {
            on.push(Vec::new());
            on.len() - 1
        });
        index.insert(page, at as u32);
        on[at].extend(members);
    }
    // The tiles of members in tiles over their pages.
    let mut maps: Vec<Option<Vec<u32>>> = vec![None; n];
    for i in (0..n).filter(|&i| !whole[i]) {
        maps[i] = Some(pages_of[i].iter().take(tiles_of(i)).map(|p| index[p]).collect());
    }
    let takes = |on: &[Vec<usize>], t: usize, i: usize| on.get(t).is_none_or(|there| fits(there, i));
    for i in 0..n {
        let Some(map) = maps[i].as_mut() else { continue };
        let mut t = 0;
        while map.len() < tiles_of(i) {
            if t == on.len() {
                on.push(Vec::new());
            }
            if !on[t].contains(&i) && takes(&on, t, i) {
                on[t].push(i);
                map.push(t as u32);
            }
            t += 1;
        }
    }
    (offsets, maps, on.len() as u64)
}

/// A member (or its tiles of its own) as [`pack`] lays it out.
struct Packed {
    size: u64,
    alignment: u64,
    heap: usize,
    address: usize,
}

/// The offsets of `ones` in `heaps_n` heaps, and each heap's members (from,
/// to, member), packed via the conflict-graph DSATUR/clique portfolio
/// ([`pack_heap`]) so members overlap only where `shares` holds and makespan is
/// never worse than `Reverse(size)` First-Fit. Those of no bytes are left at 0,
/// in no heap.
fn pack(ones: &[Packed], shares: &BitMatrix, heaps_n: usize) -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>) {
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
    let mut offsets = vec![0u64; ones.len()];
    for h in 0..heaps_n {
        let group: Vec<usize> = (0..ones.len()).filter(|&i| ones[i].size > 0 && ones[i].heap == h).collect();
        if group.is_empty() {
            continue;
        }
        let items: Vec<PackItem> = group
            .iter()
            .map(|&i| PackItem {
                id: i,
                size: ones[i].size,
                alignment: ones[i].alignment.max(1),
                tie_key: ones[i].address,
            })
            .collect();
        let group_offsets = pack_heap(&items, shares);
        for (&idx, &at) in group.iter().zip(&group_offsets) {
            offsets[idx] = at;
            placed[h].push((at, at + ones[idx].size, idx));
        }
    }
    (offsets, placed)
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

fn pack_heap(items: &[PackItem], shares: &BitMatrix) -> Vec<u64> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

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

    let mut by_size: Vec<usize> = (0..n).collect();
    by_size.sort_by_key(|&i| (std::cmp::Reverse(items[i].size), items[i].tie_key));
    let mut best_top = eval_order(items, &conflict, &by_size, FitMode::FirstFit, &mut placed_buf, &mut trial_offsets);
    let mut best_offsets = trial_offsets.clone();
    let mut best_order = by_size.clone();
    let mut best_mode = FitMode::FirstFit;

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

    if consider(&by_size, FitMode::BestFitGap) {
        return best_offsets;
    }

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

    let mut by_wdeg: Vec<usize> = (0..n).collect();
    by_wdeg.sort_by_key(|&i| (std::cmp::Reverse(wdeg[i]), std::cmp::Reverse(items[i].size), items[i].tie_key));
    if consider(&by_wdeg, FitMode::FirstFit) || consider(&by_wdeg, FitMode::BestFitGap) {
        return best_offsets;
    }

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

    let dsatur = weighted_dsatur_order(items, &conflict, &wdeg);
    if consider(&dsatur, FitMode::FirstFit) || consider(&dsatur, FitMode::BestFitGap) {
        return best_offsets;
    }
    drop(consider);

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
                let _ = eval_order(items, &conflict, &cur_order, cur_mode, &mut placed_buf, &mut cur_offsets);
                cur_top = top_a;
            }
        }
    };
    run_critical(false, 8);
    run_critical(true, 4);

    best_offsets
}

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
                let mut best_gap: Option<(u64, u64)> = None;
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
         description than laid out, {} whose placement the host refused, {} with more tiles than laid out (each \
         expected 0); layouts put off because the pages' table was busy {}, heaps refused {}",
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
        c[MORE_TILES],
        c[BUSY],
        c[NO_HEAP],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resources_tiles_go_to_the_heap_in_runs() {
        assert_eq!(ranges(&[4, 5, 6, 0, 1, 9]), vec![(4, 3), (0, 2), (9, 1)]);
        assert_eq!(ranges(&[]), vec![]);
        assert_eq!(ranges(&[7, 7]), vec![(7, 1), (7, 1)]);
    }

    #[test]
    fn members_overlap_only_where_they_share_a_page() {
        let one = |size: u64, address: usize| Packed { size, alignment: 1, heap: 0, address };
        // A (8) shares with C (4); B (6) with none; D has no bytes.
        let ones = [one(8, 0), one(6, 1), one(4, 2), one(0, 3)];
        let mut shares = BitMatrix::new(4);
        shares.set(0, 2);
        shares.set(2, 0);
        let (offsets, placed) = pack(&ones, &shares, 1);
        assert_eq!(offsets[0], offsets[2]);
        assert!(offsets[1] >= offsets[0] + 8 || offsets[0] >= offsets[1] + 6);
        assert_eq!(placed[0].iter().map(|p| p.1).max(), Some(14));
        assert_eq!(placed[0].len(), 3);
    }

    #[test]
    fn conflict_graph_packing_beats_reverse_size_on_fragmented_alias_graph() {
        const MB: u64 = 1 << 20;
        let one = |size: u64, address: usize| Packed { size, alignment: 64 << 10, heap: 0, address };
        let ones = [
            one(16 * MB, 0),
            one(14 * MB, 1),
            one(10 * MB, 2),
            one(10 * MB, 3),
            one(10 * MB, 4),
        ];
        let mut shares = BitMatrix::new(5);
        for (a, b) in [(0, 2), (0, 4), (1, 3), (1, 4)] {
            shares.set(a, b);
            shares.set(b, a);
        }
        let (_offsets, placed) = pack(&ones, &shares, 1);
        let top = placed[0].iter().map(|p| p.1).max().unwrap_or(0);
        assert_eq!(top, 30 * MB, "should hit exact 30 MB weighted clique lower bound");
    }

    #[test]
    fn a_heap_tile_holds_only_members_that_share_a_page() {
        const T: u64 = PAGE as u64;
        let page = |n: usize| [1, n];
        // 0: placed whole (depth), two tiles over pages 1 and 2. 1: three
        // tiles over page 1 alone; shares with 0. 2: one tile over page 3.
        let sizes = [(2 * T, T), (3 * T, T), (T, T)];
        let whole = [true, false, false];
        let pages_of = vec![vec![page(1), page(2)], vec![page(1)], vec![page(3)]];
        let mut shares = BitMatrix::new(3);
        shares.set(0, 1);
        shares.set(1, 0);
        let (offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
        // The whole one on its own pages; 1 over its page, then on 0's
        // second tile (they share), then a new tile (not 2's).
        assert_eq!(offsets[0], 0);
        assert!(maps[0].is_none());
        assert_eq!(maps[1].as_deref(), Some(&[0, 1, 3][..]));
        assert_eq!(maps[2].as_deref(), Some(&[2][..]));
        assert_eq!(top, 4);
        // Sound: no tile holds two members that do not share.
        let mut on = vec![Vec::new(); top as usize];
        for t in 0..2 {
            on[t].push(0);
        }
        for (i, map) in maps.iter().enumerate() {
            for &t in map.iter().flatten() {
                on[t as usize].push(i);
            }
        }
        assert!(on.iter().all(|there| there.iter().all(|&i| there.iter().all(|&j| i == j || shares.get(i, j)))));
    }

    #[test]
    fn random_pools_never_put_members_that_share_nothing_on_one_tile() {
        const T: u64 = PAGE as u64;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..200 {
            let n = 2 + rnd(30) as usize;
            let pool = 4 + rnd(60) as usize;
            let mut sizes = Vec::new();
            let mut whole = Vec::new();
            let mut pages_of: Vec<Vec<[usize; 2]>> = Vec::new();
            for _ in 0..n {
                let count = 1 + rnd(8) as usize;
                let mut its: Vec<[usize; 2]> = Vec::new();
                for _ in 0..count {
                    let page = [0, rnd(pool as u64) as usize];
                    if !its.contains(&page) {
                        its.push(page);
                    }
                }
                // Host copies larger or smaller than the title's pages.
                let tiles = (its.len() as u64 + rnd(4)).saturating_sub(1).max(1);
                sizes.push((tiles * T, T << rnd(2)));
                whole.push(rnd(4) == 0);
                pages_of.push(its);
            }
            let mut shares = BitMatrix::new(n);
            for i in 0..n {
                for j in 0..n {
                    if i != j && pages_of[i].iter().any(|p| pages_of[j].contains(p)) {
                        shares.set(i, j);
                    }
                }
            }
            let (offsets, maps, top) = tile_layout(&sizes, &whole, &pages_of, &shares);
            let mut on: Vec<Vec<usize>> = vec![Vec::new(); top as usize];
            for i in 0..n {
                if whole[i] {
                    assert!(maps[i].is_none());
                    assert_eq!(offsets[i] % sizes[i].1, 0, "a whole one keeps its alignment");
                    for t in offsets[i] / T..(offsets[i] + sizes[i].0).div_ceil(T) {
                        on[t as usize].push(i);
                    }
                } else {
                    let map = maps[i].as_ref().unwrap();
                    assert_eq!(map.len() as u64, sizes[i].0 / T, "every tile mapped");
                    let mut seen = map.clone();
                    seen.sort_unstable();
                    seen.dedup();
                    assert_eq!(seen.len(), map.len(), "no two of a member's tiles on one heap tile");
                    for &t in map {
                        on[t as usize].push(i);
                    }
                }
            }
            for there in &on {
                for &i in there {
                    for &j in there {
                        assert!(i == j || shares.get(i, j), "members {i} and {j} share no page but a tile");
                    }
                }
            }
        }
    }

    #[test]
    fn a_reserved_texture_is_made_in_tiles_and_a_buffer_as_it_is() {
        let texture = D3D12_RESOURCE_DESC {
            Dimension: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 65536,
            ..Default::default()
        };
        assert_eq!(reserved_desc(&texture).Layout, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE);
        assert_eq!(reserved_desc(&texture).Alignment, 0);
        let buffer = buffer_desc(1 << 16);
        assert_eq!(reserved_desc(&buffer).Layout, buffer.Layout);
    }
}
