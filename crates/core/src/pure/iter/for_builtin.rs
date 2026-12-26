//! Pure iterator and root-view source protocol implementations for built-in view carriers (`SliceView<T>`, `ArrayView<T, N>`, `str`).

use core::fmt;

use crate::pure::ty::{PureClone, PureDrop};
use crate::pure::view::{ArrayView, HasView, SliceView};

use super::{
    BaseIterBytes, BaseIterChars, BaseIterElems, BaseSplitByte, BaseSplitChar, PureIter,
    PureIterClone,
};

// ============================================================================
// 1. `SliceElemIter<'a, T>` (shared cursor for slices, arrays, and string bytes)
// ============================================================================

/// Finite pure observation iterator over slice and array elements: yields `&'a T::View` via [`HasView::view`].
pub struct SliceElemIter<'a, T> {
    inner: core::slice::Iter<'a, T>,
}

impl<'a, T> SliceElemIter<'a, T> {
    #[inline]
    pub(crate) fn new(slice: &'a [T]) -> Self {
        Self {
            inner: slice.iter(),
        }
    }
}

impl<T> fmt::Debug for SliceElemIter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceElemIter")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl<T> Clone for SliceElemIter<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

// SAFETY: `core::slice::Iter` is a read-only pointer cursor with no drop logic.
unsafe impl<T> PureDrop for SliceElemIter<'_, T> {}
// SAFETY: Copies internal read-only start/end pointers with no side effects and identical pure observation.
unsafe impl<T> PureClone for SliceElemIter<'_, T> {}

// SAFETY: Underlying slice length is finite; exposes only canonical views via `HasView::view`; total, deterministic, and upholds the view firewall.
unsafe impl<'a, T: HasView> PureIter for SliceElemIter<'a, T> {
    type Item = &'a T::View;

    #[inline]
    fn next(&mut self) -> Option<&'a T::View> {
        self.inner.next().map(HasView::view)
    }
}

// SAFETY: Cloning the start/end pointers traverses the exact same remaining subslice.
unsafe impl<T: HasView> PureIterClone for SliceElemIter<'_, T> {}

// ============================================================================
// 2. `StrCharIter<'a>` (UTF-8 scalar-value cursor)
// ============================================================================

/// Finite pure iterator over Unicode scalar values (`char`) of a `str`.
#[derive(Clone)]
pub struct StrCharIter<'a> {
    inner: core::str::Chars<'a>,
}

impl<'a> StrCharIter<'a> {
    #[inline]
    pub(crate) fn new(s: &'a str) -> Self {
        Self { inner: s.chars() }
    }
}

impl fmt::Debug for StrCharIter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StrCharIter")
            .field("remaining_bytes", &self.inner.as_str().len())
            .finish()
    }
}

// SAFETY: `core::str::Chars` is a read-only pointer cursor with no drop logic.
unsafe impl PureDrop for StrCharIter<'_> {}
// SAFETY: Pure read-only cursor copy.
unsafe impl PureClone for StrCharIter<'_> {}

// SAFETY: UTF-8 string byte length is finite and decoded deterministically in scalar-value order.
unsafe impl PureIter for StrCharIter<'_> {
    type Item = char;

    #[inline]
    fn next(&mut self) -> Option<char> {
        self.inner.next()
    }
}

// SAFETY: Cloning yields the exact same remaining character sequence.
unsafe impl PureIterClone for StrCharIter<'_> {}

// ============================================================================
// 3. `SplitByteIter<'a>` (single-byte split cursor yielding `&'a SliceView<u8>`)
// ============================================================================

/// Finite pure iterator splitting a byte slice on a single byte delimiter, strictly matching `slice::split(|&b| b == sep)`
/// (empty input yields one empty `&SliceView<u8>`; never empty).
#[derive(Clone)]
pub struct SplitByteIter<'a> {
    remaining: &'a [u8],
    sep: u8,
    finished: bool,
}

impl<'a> SplitByteIter<'a> {
    #[inline]
    pub(crate) const fn new(bytes: &'a [u8], sep: u8) -> Self {
        Self {
            remaining: bytes,
            sep,
            finished: false,
        }
    }
}

impl fmt::Debug for SplitByteIter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplitByteIter")
            .field("remaining_len", &self.remaining.len())
            .field("sep", &self.sep)
            .field("finished", &self.finished)
            .finish()
    }
}

// SAFETY: Contains only a slice reference, byte constant, and boolean flag; no drop side effects.
unsafe impl PureDrop for SplitByteIter<'_> {}
// SAFETY: Pure value copy with identical state.
unsafe impl PureClone for SplitByteIter<'_> {}

// SAFETY: Each advancement either consumes at least 1 byte (the delimiter) or sets `finished = true`, terminating in finite steps and deterministically yielding `&SliceView<u8>`.
unsafe impl<'a> PureIter for SplitByteIter<'a> {
    type Item = &'a SliceView<u8>;

    #[inline]
    fn next(&mut self) -> Option<&'a SliceView<u8>> {
        if self.finished {
            return None;
        }
        if let Some(idx) = self.remaining.iter().position(|&b| b == self.sep) {
            let (head, tail) = self.remaining.split_at(idx);
            // `tail[0] == self.sep`; skip the 1-byte delimiter.
            self.remaining = &tail[1..];
            return Some(SliceView::from_slice(head));
        }
        self.finished = true;
        let last = self.remaining;
        self.remaining = &[];
        Some(SliceView::from_slice(last))
    }
}

// SAFETY: Copies remaining slice, delimiter, and completion flag; subsequent segments match identically.
unsafe impl PureIterClone for SplitByteIter<'_> {}

// ============================================================================
// 4. `SplitCharIter<'a>` (single-char split cursor yielding `&'a str`)
// ============================================================================

/// Finite pure iterator splitting a string on a single character delimiter, strictly matching `str::split(sep)`
/// (empty string yields one empty `&str`; never empty).
#[derive(Clone)]
pub struct SplitCharIter<'a> {
    inner: core::str::Split<'a, char>,
}

impl<'a> SplitCharIter<'a> {
    #[inline]
    pub(crate) fn new(s: &'a str, sep: char) -> Self {
        Self {
            inner: s.split(sep),
        }
    }
}

impl fmt::Debug for SplitCharIter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SplitCharIter")
    }
}

// SAFETY: `core::str::Split<'a, char>` is a read-only cursor with no drop side effects.
unsafe impl PureDrop for SplitCharIter<'_> {}
// SAFETY: Pure read-only cursor copy.
unsafe impl PureClone for SplitCharIter<'_> {}

// SAFETY: Deterministically splits a finite UTF-8 string on a fixed `char` delimiter.
unsafe impl<'a> PureIter for SplitCharIter<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        self.inner.next()
    }
}

// SAFETY: Cloning yields the exact same remaining segment sequence.
unsafe impl PureIterClone for SplitCharIter<'_> {}

// ============================================================================
// 5. Built-in root-view source protocol implementations
// ============================================================================

// SAFETY: `SliceView<T>` yields `&'a T::View` in logical order via `HasView::view`.
unsafe impl<'a, T: HasView> BaseIterElems<&'a SliceView<T>> for SliceView<T> {
    type Iter = SliceElemIter<'a, T>;

    #[inline]
    fn iter_elems(input: &'a SliceView<T>) -> Self::Iter {
        SliceElemIter::new(input.as_raw_slice())
    }
}

// SAFETY: `ArrayView<T, N>` yields `&'a T::View` in logical order via `HasView::view`.
unsafe impl<'a, T: HasView, const N: usize> BaseIterElems<&'a ArrayView<T, N>> for ArrayView<T, N> {
    type Iter = SliceElemIter<'a, T>;

    #[inline]
    fn iter_elems(input: &'a ArrayView<T, N>) -> Self::Iter {
        SliceElemIter::new(input.as_raw_array())
    }
}

// SAFETY: `SliceView<u8>` yields `&'a u8` in byte order.
unsafe impl<'a> BaseIterBytes<&'a SliceView<u8>> for SliceView<u8> {
    type Iter = SliceElemIter<'a, u8>;

    #[inline]
    fn iter_bytes(input: &'a SliceView<u8>) -> Self::Iter {
        SliceElemIter::new(input.as_raw_slice())
    }
}

// SAFETY: `ArrayView<u8, N>` yields `&'a u8` in byte order.
unsafe impl<'a, const N: usize> BaseIterBytes<&'a ArrayView<u8, N>> for ArrayView<u8, N> {
    type Iter = SliceElemIter<'a, u8>;

    #[inline]
    fn iter_bytes(input: &'a ArrayView<u8, N>) -> Self::Iter {
        SliceElemIter::new(input.as_raw_array())
    }
}

// SAFETY: `str::as_bytes` returns the underlying immutable UTF-8 byte slice, yielding `&'a u8` in order.
unsafe impl<'a> BaseIterBytes<&'a str> for str {
    type Iter = SliceElemIter<'a, u8>;

    #[inline]
    fn iter_bytes(input: &'a str) -> Self::Iter {
        SliceElemIter::new(input.as_bytes())
    }
}

// SAFETY: `str` iterates finitely in Unicode scalar-value order.
unsafe impl<'a> BaseIterChars<&'a str> for str {
    type Iter = StrCharIter<'a>;

    #[inline]
    fn iter_chars(input: &'a str) -> Self::Iter {
        StrCharIter::new(input)
    }
}

// SAFETY: `SliceView<u8>` splits finitely and deterministically on a single byte delimiter.
unsafe impl<'a> BaseSplitByte<&'a SliceView<u8>> for SliceView<u8> {
    type Iter = SplitByteIter<'a>;

    #[inline]
    fn split_byte(input: &'a SliceView<u8>, sep: u8) -> Self::Iter {
        SplitByteIter::new(input.as_raw_slice(), sep)
    }
}

// SAFETY: `ArrayView<u8, N>` splits finitely and deterministically on a single byte delimiter.
unsafe impl<'a, const N: usize> BaseSplitByte<&'a ArrayView<u8, N>> for ArrayView<u8, N> {
    type Iter = SplitByteIter<'a>;

    #[inline]
    fn split_byte(input: &'a ArrayView<u8, N>, sep: u8) -> Self::Iter {
        SplitByteIter::new(input.as_raw_array(), sep)
    }
}

// SAFETY: `str::as_bytes` splits finitely and deterministically into `&'a SliceView<u8>` on a single byte delimiter.
unsafe impl<'a> BaseSplitByte<&'a str> for str {
    type Iter = SplitByteIter<'a>;

    #[inline]
    fn split_byte(input: &'a str, sep: u8) -> Self::Iter {
        SplitByteIter::new(input.as_bytes(), sep)
    }
}

// SAFETY: `str` splits finitely and deterministically into `&'a str` on a single character delimiter.
unsafe impl<'a> BaseSplitChar<&'a str> for str {
    type Iter = SplitCharIter<'a>;

    #[inline]
    fn split_char(input: &'a str, sep: char) -> Self::Iter {
        SplitCharIter::new(input, sep)
    }
}
