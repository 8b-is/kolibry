//! Lock-free `#![no_std]` bump arena over caller-provided byte storage (`Sync` + resettable).

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicUsize, Ordering};

/// Fixed-capacity aligned bump allocator backed by a mutable byte buffer.
pub struct EpochBumpArena<'a> {
    buf: UnsafeCell<&'a mut [u8]>,
    cursor: AtomicUsize,
}

// SAFETY: Concurrent callers advance `cursor` exclusively via `fetch_update` and receive
// strictly disjoint sub-slices; `buf` length is immutable across shared borrows.
unsafe impl Sync for EpochBumpArena<'_> {}
unsafe impl Send for EpochBumpArena<'_> {}

impl<'a> EpochBumpArena<'a> {
    /// Wrap a backing slice with cursor initialized to 0.
    #[inline]
    pub const fn new(storage: &'a mut [u8]) -> Self {
        Self {
            buf: UnsafeCell::new(storage),
            cursor: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        // SAFETY: Slice metadata length is immutable while `&self` is borrowed.
        unsafe { (&*self.buf.get()).len() }
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.cursor.load(Ordering::Acquire)
    }

    #[inline]
    pub fn reset(&mut self) {
        self.cursor.store(0, Ordering::Release);
    }

    /// Allocate `count` zero-initialized elements of `T` if sufficient aligned space remains.
    ///
    /// # Safety & Concurrency
    /// Concurrent callers advance `cursor` atomically via `try_update` and receive strictly disjoint mutable sub-slices.
    #[allow(clippy::mut_from_ref)]
    pub fn alloc_slice_zeroed<T: Copy>(&self, count: usize) -> Option<&mut [T]> {
        let align = core::mem::align_of::<T>().max(1);
        let size = core::mem::size_of::<T>().checked_mul(count)?;
        // SAFETY: Slice base pointer & len remain fixed for `'a`.
        let base_slice = unsafe { &mut *self.buf.get() };
        let base_addr = base_slice.as_ptr() as usize;
        let cap = base_slice.len();

        let mut start_off = 0usize;
        let res = self
            .cursor
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let abs = base_addr.checked_add(cur)?;
                let rem = abs % align;
                let pad = if rem == 0 { 0 } else { align - rem };
                let s = cur.checked_add(pad)?;
                let e = s.checked_add(size)?;
                if e > cap {
                    return None;
                }
                start_off = s;
                Some(e)
            });

        if res.is_err() {
            return None;
        }
        // SAFETY: `[start_off .. start_off + size]` is exclusively owned, properly aligned for `T`,
        // zeroed before handing out `&mut [T]`.
        unsafe {
            let ptr = base_slice.as_mut_ptr().add(start_off);
            core::ptr::write_bytes(ptr, 0, size);
            Some(core::slice::from_raw_parts_mut(ptr.cast::<T>(), count))
        }
    }
}
