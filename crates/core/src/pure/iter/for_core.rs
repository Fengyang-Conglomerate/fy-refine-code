//! Pure byte-stream and byte-split source protocol implementations for `core` type `CStr` (excluding the trailing NUL byte; automatically covers `CString` / `Box<CStr>` / `Rc<CStr>` / `Arc<CStr>` / `Cow<CStr>` and arbitrary `Subset` layers).

use core::ffi::CStr;

use super::{BaseIterBytes, BaseSplitByte, SliceElemIter, SplitByteIter};

// SAFETY: `CStr::to_bytes` returns the immutable valid byte slice excluding the trailing NUL; finite, deterministic, total, and side-effect-free.
unsafe impl<'a> BaseIterBytes<&'a CStr> for CStr {
    type Iter = SliceElemIter<'a, u8>;

    #[inline]
    fn iter_bytes(input: &'a CStr) -> Self::Iter {
        SliceElemIter::new(input.to_bytes())
    }
}

// SAFETY: `CStr::to_bytes` splits finitely and deterministically into `&'a SliceView<u8>` on a compile-time single byte delimiter (excluding the trailing NUL).
unsafe impl<'a> BaseSplitByte<&'a CStr> for CStr {
    type Iter = SplitByteIter<'a>;

    #[inline]
    fn split_byte(input: &'a CStr, sep: u8) -> Self::Iter {
        SplitByteIter::new(input.to_bytes(), sep)
    }
}
