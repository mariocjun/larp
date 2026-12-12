//! Copies of small taken buffers (`crate::wcheap`: buffers of the title's
//! write-combined heap the GPU owns), each a slot of a buffer shared with
//! others in card memory the CPU maps.
//!
//! Each such copy was a buffer of its own there, and a buffer takes 64 KiB
//! at least: on a 6 GB laptop 3,285 copies of 27.7 MB of title buffers
//! (most of them 4,096 and 1,040 bytes) held 220 MB of the card's memory.
//! A copy of [`MOST`] bytes or less now takes a slot of its length on
//! [`ALIGN`] bytes in a buffer of [`CHUNK`] bytes; the copy names the slot's
//! place in it (`crate::shadow::Shadow`'s base), so its views, copies and
//! addresses lie in the slot. Buffer objects' copies (`crate::bufobj`,
//! which the CPU writes and the GPU only reads) take slots the same way.
//!
//! **Slots.** A slot is cut from the end of the last buffer, or a new one is
//! made when it does not fit. A slot let go (with its copy, which the
//! lists that use it hold until the card is done with them) goes to a free
//! list of its width, and the next copy of that width takes it, its bytes
//! zeroed first: a buffer is made zeroed, as a committed buffer of its own
//! was. The buffers are kept for the run: they hold at most the most bytes
//! of such copies alive at once, by width.
//!
//! **Alignment.** [`ALIGN`] is a multiple of 256 (a constant view's
//! offset) and of 12 and 16 (typed views of three and four 32-bit
//! components, whose first element is the offset over the element's
//! bytes).

use std::collections::BTreeMap;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The largest copy given a slot.
pub(crate) const MOST: u64 = 32 << 10;
/// A slot's place and width are multiples of this.
pub(crate) const ALIGN: u64 = 768;
/// The bytes of a shared buffer.
const CHUNK: u64 = 4 << 20;

/// A slot's width for a copy of `len` bytes.
pub(crate) fn width(len: u64) -> u64 {
    len.max(1).next_multiple_of(ALIGN)
}

struct Chunk {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// The first byte not cut yet.
    next: u64,
}

#[derive(Default)]
struct Slots {
    chunks: Vec<Chunk>,
    /// Slots let go, by width: the buffer's index and the slot's place.
    free: BTreeMap<u64, Vec<(usize, u64)>>,
}

// SAFETY: the mappings live for the run (the buffers are never let go);
// a slot's bytes are written by its copy's holder only.
unsafe impl Send for Slots {}

static SLOTS: Mutex<Option<Slots>> = Mutex::new(None);

/// A copy's slot: given back when it goes.
pub(crate) struct Slot {
    chunk: usize,
    at: u64,
    width: u64,
}

impl Slot {
    /// The slot's place in its buffer.
    pub(crate) fn at(&self) -> u64 {
        self.at
    }

    /// The slot's bytes.
    pub(crate) fn width(&self) -> u64 {
        self.width
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = slots.as_mut() {
            s.free.entry(self.width).or_default().push((self.chunk, self.at));
        }
    }
}

/// A slot for a copy of `len` bytes ([`MOST`] at most): the slot, its
/// buffer, and the slot's first byte mapped. `None` where no buffer of card
/// memory the CPU maps can be made (`make`, given the bytes to make).
pub(crate) fn take(
    len: u64,
    make: impl FnOnce(u64) -> Option<(ID3D12Resource, *mut u8)>,
) -> Option<(Slot, ID3D12Resource, *mut u8)> {
    if len > MOST {
        return None;
    }
    let width = width(len);
    let mut guard = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let slots = guard.get_or_insert_with(Slots::default);
    if let Some((chunk, at)) = slots.free.get_mut(&width).and_then(Vec::pop) {
        let c = &slots.chunks[chunk];
        // SAFETY: the slot lies in the buffer's mapping; no list uses it
        // any more (its last copy went after them).
        let data = unsafe { c.data.add(at as usize) };
        unsafe { std::ptr::write_bytes(data, 0, width as usize) };
        return Some((Slot { chunk, at, width }, c.buffer.clone(), data));
    }
    let fits = slots.chunks.last().is_some_and(|c| c.next + width <= CHUNK);
    if !fits {
        let (buffer, data) = make(CHUNK)?;
        if data.is_null() {
            return None;
        }
        slots.chunks.push(Chunk { buffer, data, next: 0 });
    }
    let chunk = slots.chunks.len() - 1;
    let c = &mut slots.chunks[chunk];
    let at = c.next;
    c.next += width;
    // SAFETY: inside the buffer's mapping.
    let data = unsafe { c.data.add(at as usize) };
    Some((Slot { chunk, at, width }, c.buffer.clone(), data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slots_width_is_on_constant_and_typed_view_offsets() {
        for len in [1, 4, 32, 324, 1040, 4096, MOST] {
            let w = width(len);
            assert!(w >= len);
            assert!(w.is_multiple_of(256) && w.is_multiple_of(12) && w.is_multiple_of(16), "{len}: {w}");
        }
        assert_eq!(width(4096), 4608);
        assert_eq!(width(1040), 1536);
        assert_eq!(width(0), ALIGN);
        // Copies past the most are not given a slot.
        assert!(take(MOST + 1, |_| None).is_none());
    }
}
