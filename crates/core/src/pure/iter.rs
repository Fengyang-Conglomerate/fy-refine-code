//! Finite pure iterator protocol and zero-allocation lazy adapters:
//! defines [`PureIter`], [`PureIterClone`], root-view-anchored source protocols
//! ([`BaseIterElems`] / [`BaseIterBytes`] / [`BaseIterChars`] / [`BaseSplitByte`] / [`BaseSplitChar`]),
//! and a complete set of `no_std` zero-allocation lazy stream adapters ([`MapIter`], [`FilterIter`], [`TakeIter`], [`SkipIter`],
//! [`TakeWhileIter`], [`SkipWhileIter`], [`EnumerateIter`], [`Windows2Iter`], [`PairsIter`], [`ZipIter`],
//! [`SplitBeforeIter`], and [`SplitBeforeChunkIter`]).
//!
//! # Core Safety Defenses
//!
//! 1. **Never trust standard library `Iterator` directly**: external custom `Iterator` implementations can loop infinitely, panic, mutate external state, or expose `&Cell<T>`;
//!    all stream operators accept only certified finite pure cursors implementing `unsafe trait PureIter`.
//! 2. **View Firewall & Determinism**:
//!    - Container element iteration goes through the root-view [`HasView`](crate::pure::view::HasView) firewall to yield canonical views (e.g., `&'a T::View`), statically rejecting interior-mutable elements such as `Vec<Cell<u8>>`;
//!    - `HashSetView` / `HashMapView` / `HeapView` intentionally omit [`BaseIterElems`] because hash traversal order and heap layout order are not uniquely determined by logical semantics.
//!
//! ```compile_fail,E0277
//! use core::cell::Cell;
//! use fy_refine_core::func::iter::Elems;
//! use fy_refine_core::pure::func::PureFunc;
//!
//! // Elements of `&[Cell<u8>]` do not implement `HasView`; element-view iteration is statically rejected.
//! fn reject_cell_slice_iter(s: &[Cell<u8>]) {
//!     let _ = Elems::call(s);
//! }
//! ```
#![cfg_attr(
    feature = "std",
    doc = r"

```compile_fail,E0277
use std::collections::HashSet;
use fy_refine_core::func::iter::Elems;
use fy_refine_core::pure::func::PureFunc;

// HashSet iteration order is nondeterministic; statically excluded from pure element streams.
fn reject_hashset_iter(s: &HashSet<i32>) {
    let _ = Elems::call(s);
}
```

```compile_fail,E0277
use std::collections::HashMap;
use fy_refine_core::func::iter::Elems;
use fy_refine_core::pure::func::PureFunc;

// HashMap iteration order is nondeterministic; statically excluded from pure element streams.
fn reject_hashmap_iter(m: &HashMap<i32, i32>) {
    let _ = Elems::call(m);
}
```
"
)]
#![cfg_attr(
    feature = "alloc",
    doc = r"

```compile_fail,E0277
extern crate alloc;
use alloc::collections::BinaryHeap;
use fy_refine_core::func::iter::Elems;
use fy_refine_core::pure::func::PureFunc;

// BinaryHeap internal tree order depends on insertion history; statically excluded from pure element streams.
fn reject_binary_heap_iter(h: &BinaryHeap<i32>) {
    let _ = Elems::call(h);
}
```

```compile_fail,E0277
extern crate alloc;
use alloc::collections::BTreeMap;
use core::cell::Cell;
use fy_refine_core::func::iter::Elems;
use fy_refine_core::pure::func::PureFunc;

// BTreeMap with Cell values is statically rejected from pure element streams.
fn reject_cell_btreemap_iter(m: &BTreeMap<u8, Cell<u8>>) {
    let _ = Elems::call(m);
}
```
"
)]
//!
//! 3. **Short-Circuit Drop Safety**: [`PureIter`] extends [`PureDrop`], ensuring that when short-circuiting operators such as [`IterAll`](crate::func::iter::IterAll) /
//!    [`IterAny`](crate::func::iter::IterAny) / [`IterFirst`](crate::func::iter::IterFirst) return early,
//!    dropping the unexhausted iterator is total and side-effect-free.

use core::fmt;
use core::marker::PhantomData;

use crate::Invariant;
use crate::pure::func::PureFunc;
use crate::pure::ty::{IsBase, PureClone, PureDrop};

/// Finite pure iterator safety contract: certifies that an iterator terminates in finite steps, never panics, has no external side effects, evaluates deterministically,
/// and yields only borrowed items that have passed through the pure observation view firewall (exposing neither `UnsafeCell` nor hidden physical metadata).
///
/// Extends [`PureDrop`] to guarantee zero side effects when short-circuiting operators exit early and drop the remaining cursor.
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. **Finiteness and termination**: repeated calls to [`Self::next`] must return `None` within finite steps, never looping infinitely or panicking;
/// 2. **Purity and determinism**: `next` reads and writes only cursor-local state, without accessing global/thread-local state, external I/O, or nondeterministic hash-seed ordering;
/// 3. **View firewall**: borrowed items produced by source iteration protocols (`BaseIter*` / `BaseSplit*`) must already be reduced to idempotent canonical pure views (`&'a T::View` or immutable scalars);
///    generic combinator iterators (such as [`MapIter`]) must never introduce underlying interior-mutability or physical-metadata leaks (consumers reading item values should still go through [`HasView`](crate::pure::view::HasView) / [`PureFunc`]);
/// 4. **Consistency with [`PureDrop`]**: dropping the iterator at any stage of advancement is total and side-effect-free;
/// 5. **Fused**: once [`Self::next`] returns `None`, all subsequent calls must continue to return `None` (never reviving after exhaustion).
pub unsafe trait PureIter: PureDrop {
    /// Pure observation item type yielded on each step.
    type Item;

    /// Advances the cursor and returns the next item, or `None` once exhausted.
    fn next(&mut self) -> Option<Self::Item>;
}

/// Purely cloneable cursor contract: certifies that a cloned pure iterator yields an observationally equivalent remaining sequence to the original cursor (used by [`PairsIter`] for zero-allocation pairwise iteration).
///
/// # Safety
///
/// Implementors must guarantee that advancing `self.clone()` and `self` independently yields equivalent remaining sequences under all valid pure observations.
pub unsafe trait PureIterClone: PureIter + PureClone {}

// ============================================================================
// 1. Root-view source iteration protocols (`RefSelf` in trait head for native non-`'static` and `for<'a>` support)
// ============================================================================

/// Root-view element-stream source protocol: constructs a deterministic finite pure element iterator from a shared root-view reference `RefSelf` (`&'a Self`).
///
/// # Safety
///
/// Implementors must guarantee that the returned [`Iter`](Self::Iter) strictly upholds [`PureIter`], with iteration order uniquely determined by pure observation semantics,
/// and exposes canonical view references only when elements satisfy [`HasView`](crate::pure::view::HasView).
pub unsafe trait BaseIterElems<RefSelf>: IsBase {
    /// Pure element iterator type produced.
    type Iter: PureIter;

    /// Constructs a pure element iterator from a shared root-view reference.
    #[must_use]
    fn iter_elems(input: RefSelf) -> Self::Iter;
}

/// Root-view byte-stream source protocol: constructs a finite pure byte iterator yielding `&'a u8` from a string or byte-sequence root view (uniform with [`BaseIterElems`]).
///
/// # Safety
///
/// Implementors must guarantee that the returned [`Iter`](Self::Iter) traverses bytes finitely and deterministically in logical byte order, totally and without side effects.
pub unsafe trait BaseIterBytes<RefSelf>: IsBase {
    /// Pure byte iterator type produced (yielding `&'a u8`).
    type Iter: PureIter;

    /// Constructs a pure byte iterator from a shared root-view reference.
    #[must_use]
    fn iter_bytes(input: RefSelf) -> Self::Iter;
}

/// Root-view character-stream source protocol: constructs a finite pure character iterator yielding `char` from a UTF-8 text root view.
///
/// # Safety
///
/// Implementors must guarantee that the returned [`Iter`](Self::Iter) traverses Unicode scalar values finitely and deterministically in order.
pub unsafe trait BaseIterChars<RefSelf>: IsBase {
    /// Pure character iterator type produced (yielding `char`).
    type Iter: PureIter<Item = char>;

    /// Constructs a pure character iterator from a shared root-view reference.
    #[must_use]
    fn iter_chars(input: RefSelf) -> Self::Iter;
}

/// Root-view single-byte delimiter split source protocol: matches standard library `slice::split(|&b| b == sep)` exactly
/// (empty input yields one empty slice; leading, trailing, and consecutive delimiters yield empty slices; never empty).
///
/// # Safety
///
/// Implementors must guarantee that the returned [`Iter`](Self::Iter) finitely and deterministically splits the canonical read-only byte view on `sep`.
pub unsafe trait BaseSplitByte<RefSelf>: IsBase {
    /// Pure segment iterator type produced (yielding `&'a SliceView<u8>`).
    type Iter: PureIter;

    /// Constructs a pure segment iterator splitting on single byte delimiter `sep`.
    #[must_use]
    fn split_byte(input: RefSelf, sep: u8) -> Self::Iter;
}

/// Root-view single-character delimiter split source protocol: matches standard library `str::split(sep)` exactly
/// (empty string yields one empty `""`; leading, trailing, and consecutive delimiters yield empty strings; never empty).
///
/// # Safety
///
/// Implementors must guarantee that the returned [`Iter`](Self::Iter) finitely and deterministically splits the read-only string slice on `sep`.
pub unsafe trait BaseSplitChar<RefSelf>: IsBase {
    /// Pure segment iterator type produced (yielding `&'a str`).
    type Iter: PureIter;

    /// Constructs a pure segment iterator splitting on single character delimiter `sep`.
    #[must_use]
    fn split_char(input: RefSelf, sep: char) -> Self::Iter;
}

// ============================================================================
// 2. Zero-allocation lazy pure iterator combinator adapters
// ============================================================================

/// Pure map adapter iterator: applies `F: PureFunc<It::Item>` to each element of the underlying stream `It`.
pub struct MapIter<It, F> {
    inner: It,
    _func: Invariant<F>,
}

impl<It, F> MapIter<It, F> {
    #[inline]
    pub(crate) const fn new(inner: It) -> Self {
        Self {
            inner,
            _func: PhantomData,
        }
    }
}

impl<It: fmt::Debug, F> fmt::Debug for MapIter<It, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MapIter")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl<It: Clone, F> Clone for MapIter<It, F> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _func: PhantomData,
        }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator and a zero-sized marker.
unsafe impl<It: PureDrop, F> PureDrop for MapIter<It, F> {}
// SAFETY: Clones only the inner `PureClone` iterator and a zero-sized marker.
unsafe impl<It: PureClone, F> PureClone for MapIter<It, F> {}

// SAFETY: Inner `It` is finite and terminating, `F` is a total side-effect-free pure function, and mapping adds no steps.
unsafe impl<It, F> PureIter for MapIter<It, F>
where
    It: PureIter,
    F: PureFunc<It::Item>,
{
    type Item = F::Output;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(F::call)
    }
}

// SAFETY: `It: PureIterClone` guarantees equivalent remaining sequences after cloning, preserved by deterministic `F`.
unsafe impl<It, F> PureIterClone for MapIter<It, F>
where
    It: PureIterClone,
    F: PureFunc<It::Item>,
{
}

/// Pure filter adapter iterator: retains only elements satisfying `P: PureFunc<It::Item, Output = bool>` (without requiring `HasNot`), dropping rejected elements safely via `PureDrop`.
pub struct FilterIter<It, P> {
    inner: It,
    _pred: Invariant<P>,
}

impl<It, P> FilterIter<It, P> {
    #[inline]
    pub(crate) const fn new(inner: It) -> Self {
        Self {
            inner,
            _pred: PhantomData,
        }
    }
}

impl<It: fmt::Debug, P> fmt::Debug for FilterIter<It, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FilterIter")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl<It: Clone, P> Clone for FilterIter<It, P> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _pred: PhantomData,
        }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator.
unsafe impl<It: PureDrop, P> PureDrop for FilterIter<It, P> {}
// SAFETY: Clones only the inner `PureClone` iterator.
unsafe impl<It: PureClone, P> PureClone for FilterIter<It, P> {}

// SAFETY: Inner `It` is finite; each iteration clones an element via `PureClone` to test `P` and safely drops non-matching elements via `PureDrop`.
unsafe impl<It, P> PureIter for FilterIter<It, P>
where
    It: PureIter,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Item = It::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while let Some(item) = self.inner.next() {
            if P::call(item.clone()) {
                return Some(item);
            }
        }
        None
    }
}

// SAFETY: `It: PureIterClone` combined with deterministic pure boolean function `P` yields strictly equivalent filtered sequences after cloning.
unsafe impl<It, P> PureIterClone for FilterIter<It, P>
where
    It: PureIterClone,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
}

/// Bounded-prefix adapter iterator: yields at most the first `remaining` elements of the underlying stream `It`.
#[derive(Debug, Clone)]
pub struct TakeIter<It> {
    inner: It,
    remaining: usize,
}

impl<It> TakeIter<It> {
    #[inline]
    pub(crate) const fn new(inner: It, remaining: usize) -> Self {
        Self { inner, remaining }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator and a scalar count.
unsafe impl<It: PureDrop> PureDrop for TakeIter<It> {}
// SAFETY: Clones only the inner `PureClone` iterator and a scalar count.
unsafe impl<It: PureClone> PureClone for TakeIter<It> {}

// SAFETY: Each step strictly decrements `remaining`, terminating within at most `min(len(It), remaining)` steps.
unsafe impl<It: PureIter> PureIter for TakeIter<It> {
    type Item = It::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let next_rem = self.remaining.checked_sub(1)?;
        self.remaining = next_rem;
        self.inner.next()
    }
}

// SAFETY: Cloning `It: PureIterClone` along with the scalar counter yields strictly equivalent remaining sequences.
unsafe impl<It: PureIterClone> PureIterClone for TakeIter<It> {}

/// Bounded-skip adapter iterator: skips and safely drops the first `to_skip` elements on first advancement, then forwards all remaining elements.
#[derive(Debug, Clone)]
pub struct SkipIter<It> {
    inner: It,
    to_skip: usize,
}

impl<It> SkipIter<It> {
    #[inline]
    pub(crate) const fn new(inner: It, to_skip: usize) -> Self {
        Self { inner, to_skip }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator and a scalar count.
unsafe impl<It: PureDrop> PureDrop for SkipIter<It> {}
// SAFETY: Clones only the inner `PureClone` iterator and a scalar count.
unsafe impl<It: PureClone> PureClone for SkipIter<It> {}

// SAFETY: The skip loop is bounded by `to_skip` and finite `It`, dropping skipped elements side-effect-freely via `PureDrop`.
unsafe impl<It> PureIter for SkipIter<It>
where
    It: PureIter,
    It::Item: PureDrop,
{
    type Item = It::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while let Some(next_skip) = self.to_skip.checked_sub(1) {
            if self.inner.next().is_none() {
                self.to_skip = 0;
                return None;
            }
            self.to_skip = next_skip;
        }
        self.inner.next()
    }
}

// SAFETY: Cloning both the cursor and remaining skip count yields strictly equivalent remaining sequences.
unsafe impl<It> PureIterClone for SkipIter<It>
where
    It: PureIterClone,
    It::Item: PureDrop,
{
}

/// Conditional prefix-take adapter iterator: yields leading elements satisfying `P` and permanently fuses upon encountering the first element where `P` is `false`.
pub struct TakeWhileIter<It, P> {
    inner: It,
    done: bool,
    _pred: Invariant<P>,
}

impl<It, P> TakeWhileIter<It, P> {
    #[inline]
    pub(crate) const fn new(inner: It) -> Self {
        Self {
            inner,
            done: false,
            _pred: PhantomData,
        }
    }
}

impl<It: fmt::Debug, P> fmt::Debug for TakeWhileIter<It, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TakeWhileIter")
            .field("inner", &self.inner)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<It: Clone, P> Clone for TakeWhileIter<It, P> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            done: self.done,
            _pred: PhantomData,
        }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator and a boolean flag.
unsafe impl<It: PureDrop, P> PureDrop for TakeWhileIter<It, P> {}
// SAFETY: Clones only the inner `PureClone` iterator and a boolean flag.
unsafe impl<It: PureClone, P> PureClone for TakeWhileIter<It, P> {}

// SAFETY: Inner iterator is finite; permanently fuses on the first `P == false` and drops the rejected element safely via `PureDrop`.
unsafe impl<It, P> PureIter for TakeWhileIter<It, P>
where
    It: PureIter,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Item = It::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let item = self.inner.next()?;
        if P::call(item.clone()) {
            Some(item)
        } else {
            self.done = true;
            None
        }
    }
}

// SAFETY: Cloning both the inner cursor and fused flag yields strictly equivalent deterministic results.
unsafe impl<It, P> PureIterClone for TakeWhileIter<It, P>
where
    It: PureIterClone,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
}

/// Conditional prefix-skip adapter iterator: skips leading elements satisfying `P`, then forwards from the first element where `P` is `false` onward.
pub struct SkipWhileIter<It, P> {
    inner: It,
    skipping: bool,
    _pred: Invariant<P>,
}

impl<It, P> SkipWhileIter<It, P> {
    #[inline]
    pub(crate) const fn new(inner: It) -> Self {
        Self {
            inner,
            skipping: true,
            _pred: PhantomData,
        }
    }
}

impl<It: fmt::Debug, P> fmt::Debug for SkipWhileIter<It, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SkipWhileIter")
            .field("inner", &self.inner)
            .field("skipping", &self.skipping)
            .finish_non_exhaustive()
    }
}

impl<It: Clone, P> Clone for SkipWhileIter<It, P> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            skipping: self.skipping,
            _pred: PhantomData,
        }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator and a boolean flag.
unsafe impl<It: PureDrop, P> PureDrop for SkipWhileIter<It, P> {}
// SAFETY: Clones only the inner `PureClone` iterator and a boolean flag.
unsafe impl<It: PureClone, P> PureClone for SkipWhileIter<It, P> {}

// SAFETY: Inner iterator is finite; skipped elements satisfy `PureDrop`, and once in passthrough mode elements are forwarded directly.
unsafe impl<It, P> PureIter for SkipWhileIter<It, P>
where
    It: PureIter,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Item = It::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if !self.skipping {
            return self.inner.next();
        }
        while let Some(item) = self.inner.next() {
            if !P::call(item.clone()) {
                self.skipping = false;
                return Some(item);
            }
        }
        self.skipping = false;
        None
    }
}

// SAFETY: Cloning both the inner cursor and state flag yields strictly equivalent deterministic results.
unsafe impl<It, P> PureIterClone for SkipWhileIter<It, P>
where
    It: PureIterClone,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
}

/// Index-enumeration adapter iterator: pairs each element of `It` with a zero-based index `(usize, It::Item)`.
///
/// **Saturating index note**: if stream length exceeds `usize::MAX` (e.g., on 16/32-bit targets or ZST slices combined with [`PairsIter`]),
/// the index saturates at `usize::MAX` via `saturating_add(1)` instead of panicking on overflow.
#[derive(Debug, Clone)]
pub struct EnumerateIter<It> {
    inner: It,
    index: usize,
}

impl<It> EnumerateIter<It> {
    #[inline]
    pub(crate) const fn new(inner: It) -> Self {
        Self { inner, index: 0 }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator and a scalar index.
unsafe impl<It: PureDrop> PureDrop for EnumerateIter<It> {}
// SAFETY: Clones only the inner `PureClone` iterator and a scalar index.
unsafe impl<It: PureClone> PureClone for EnumerateIter<It> {}

// SAFETY: Step count matches finite `It`; saturating increment prevents overflow panics.
unsafe impl<It: PureIter> PureIter for EnumerateIter<It> {
    type Item = (usize, It::Item);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let item = self.inner.next()?;
        let idx = self.index;
        self.index = idx.saturating_add(1);
        Some((idx, item))
    }
}

// SAFETY: Cloning both the inner cursor and current index yields strictly equivalent remaining sequences.
unsafe impl<It: PureIterClone> PureIterClone for EnumerateIter<It> {}

/// Adjacent-pair sliding window iterator: yields `(e_0, e_1), (e_1, e_2), ...` (empty when length `< 2`).
///
/// Pairs naturally with [`IterAll`](crate::func::iter::IterAll) to express monotonicity or adjacent inequality in one line.
#[derive(Debug, Clone)]
pub struct Windows2Iter<It: PureIter> {
    inner: It,
    prev: Option<It::Item>,
}

impl<It: PureIter> Windows2Iter<It> {
    #[inline]
    pub(crate) const fn new(inner: It) -> Self {
        Self { inner, prev: None }
    }
}

// SAFETY: Drops only the inner `PureDrop` iterator and the cached previous `PureDrop` element.
unsafe impl<It: PureIter> PureDrop for Windows2Iter<It> where It::Item: PureDrop {}
// SAFETY: Clones the inner `PureClone` iterator and the cached previous `PureClone` element.
unsafe impl<It: PureIter + PureClone> PureClone for Windows2Iter<It> where It::Item: PureClone {}

// SAFETY: Inner iterator is finite; caches at most one element, executes no more steps than the underlying length, and has no side effects.
unsafe impl<It> PureIter for Windows2Iter<It>
where
    It: PureIter,
    It::Item: PureClone,
{
    type Item = (It::Item, It::Item);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let prev = match self.prev.take() {
            Some(p) => p,
            None => self.inner.next()?,
        };
        let cur = self.inner.next()?;
        self.prev = Some(cur.clone());
        Some((prev, cur))
    }
}

// SAFETY: Cloning both the inner cursor and `prev` yields strictly equivalent remaining adjacent pairs.
unsafe impl<It> PureIterClone for Windows2Iter<It>
where
    It: PureIterClone,
    It::Item: PureClone,
{
}

/// Zero-allocation ordered pair iterator: enumerates all element pairs `(e_i, e_j)` with `i < j` in lexicographical index order (empty when length `< 2`).
///
/// Combined with [`IterAll`](crate::func::iter::IterAll) and a custom equivalence predicate (such as case-insensitive equality),
/// expresses pairwise distinctness (no duplicates) over arbitrary collections in pure zero-allocation `no_std`.
#[derive(Debug, Clone)]
pub struct PairsIter<It: PureIter> {
    outer: It,
    state: Option<(It::Item, It)>,
}

impl<It: PureIterClone> PairsIter<It> {
    #[inline]
    pub(crate) const fn new(outer: It) -> Self {
        Self { outer, state: None }
    }
}

// SAFETY: Drops only the outer cursor and optional `(left, inner)` state (all satisfying `PureDrop`).
unsafe impl<It: PureIter> PureDrop for PairsIter<It> where It::Item: PureDrop {}
// SAFETY: Faithfully clones the outer cursor and optional `(left, inner)` state.
unsafe impl<It: PureIter + PureClone> PureClone for PairsIter<It> where It::Item: PureClone {}

// SAFETY: For a finite stream of length `n`, yields exactly `n * (n - 1) / 2` pairs and terminates with zero heap allocation and strict determinism;
// resets `state = None` immediately when `inner` exhausts, avoiding eager cloning or retaining stale anchor elements.
unsafe impl<It> PureIter for PairsIter<It>
where
    It: PureIterClone,
    It::Item: PureClone,
{
    type Item = (It::Item, It::Item);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some((left, inner)) = &mut self.state {
                if let Some(right) = inner.next() {
                    return Some((left.clone(), right));
                }
                self.state = None;
            }
            let next_left = self.outer.next()?;
            let inner = self.outer.clone();
            self.state = Some((next_left, inner));
        }
    }
}

// SAFETY: Clones both cursors and the current anchor, producing strictly equivalent remaining `(e_i, e_j)` pairs.
unsafe impl<It> PureIterClone for PairsIter<It>
where
    It: PureIterClone,
    It::Item: PureClone,
{
}

/// Lockstep dual-stream zipping iterator: advances `left` and `right` together yielding `(L::Item, R::Item)`, permanently fusing once either side exhausts.
#[derive(Debug, Clone)]
pub struct ZipIter<L, R> {
    left: L,
    right: R,
    done: bool,
}

impl<L, R> ZipIter<L, R> {
    #[inline]
    pub(crate) const fn new(left: L, right: R) -> Self {
        Self {
            left,
            right,
            done: false,
        }
    }
}

// SAFETY: Drops only both `PureDrop` iterators and a boolean flag.
unsafe impl<L: PureDrop, R: PureDrop> PureDrop for ZipIter<L, R> {}
// SAFETY: Clones only both `PureClone` iterators and a boolean flag.
unsafe impl<L: PureClone, R: PureClone> PureClone for ZipIter<L, R> {}

// SAFETY: Both sides are finite so total steps are at most `min(len(L), len(R))`; sets `done = true` upon either side exhausting to fuse permanently without repulling the other side;
// if `left` yields while `right` is exhausted, `L::Item: PureDrop` safely drops `l`.
unsafe impl<L, R> PureIter for ZipIter<L, R>
where
    L: PureIter,
    L::Item: PureDrop,
    R: PureIter,
{
    type Item = (L::Item, R::Item);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let Some(l) = self.left.next() else {
            self.done = true;
            return None;
        };
        let Some(r) = self.right.next() else {
            self.done = true;
            return None;
        };
        Some((l, r))
    }
}

// SAFETY: Both sides are `PureIterClone`, so cloning yields strictly equivalent zipped sequences.
unsafe impl<L, R> PureIterClone for ZipIter<L, R>
where
    L: PureIterClone,
    L::Item: PureDrop,
    R: PureIterClone,
{
}

/// A single non-empty chunk sub-iterator yielded by [`SplitBeforeIter`]: unconditionally yields the chunk's first element `head`,
/// then continues yielding subsequent elements not satisfying `P`, permanently fusing upon encountering the next element satisfying `P` or the end of the underlying stream (without yielding the next chunk's triggering head element).
pub struct SplitBeforeChunkIter<It: PureIter, P> {
    head: Option<It::Item>,
    rest: It,
    done: bool,
    _pred: Invariant<P>,
}

impl<It: PureIter, P> SplitBeforeChunkIter<It, P> {
    #[inline]
    pub(crate) const fn new(head: It::Item, rest: It) -> Self {
        Self {
            head: Some(head),
            rest,
            done: false,
            _pred: PhantomData,
        }
    }
}

impl<It, P> fmt::Debug for SplitBeforeChunkIter<It, P>
where
    It: PureIter + fmt::Debug,
    It::Item: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplitBeforeChunkIter")
            .field("head", &self.head)
            .field("rest", &self.rest)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<It, P> Clone for SplitBeforeChunkIter<It, P>
where
    It: PureIter + Clone,
    It::Item: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self {
            head: self.head.clone(),
            rest: self.rest.clone(),
            done: self.done,
            _pred: PhantomData,
        }
    }
}

// SAFETY: Drops only the cached head element and the inner `PureDrop` cursor.
unsafe impl<It: PureIter, P> PureDrop for SplitBeforeChunkIter<It, P> where It::Item: PureDrop {}
// SAFETY: Faithfully clones the cached head element, inner cursor, and fused flag.
unsafe impl<It: PureIter + PureClone, P> PureClone for SplitBeforeChunkIter<It, P> where
    It::Item: PureClone
{
}

// SAFETY: Inner `rest` is finite and terminating; yields `head` first, then safely drops any boundary element matching `P` via `PureDrop` and sets `done = true` to fuse permanently.
unsafe impl<It, P> PureIter for SplitBeforeChunkIter<It, P>
where
    It: PureIter,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Item = It::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        if let Some(first) = self.head.take() {
            return Some(first);
        }
        let Some(item) = self.rest.next() else {
            self.done = true;
            return None;
        };
        if P::call(item.clone()) {
            self.done = true;
            return None;
        }
        Some(item)
    }
}

// SAFETY: Faithfully cloning the head element, inner `PureIterClone` cursor, and fused flag yields strictly equivalent remaining chunk sequences.
unsafe impl<It, P> PureIterClone for SplitBeforeChunkIter<It, P>
where
    It: PureIterClone,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
}

/// Zero-allocation lookahead grouping chunk iterator: splits **before** every element satisfying predicate `P` (that element becomes the head of the new chunk),
/// partitioning the input stream into non-empty [`SplitBeforeChunkIter<It, P>`] sub-streams.
///
/// - An empty input stream yields an empty stream (`0` chunks);
/// - Any non-empty prefix before the first element satisfying `P` is preserved as the first chunk;
/// - Consecutive elements satisfying `P` each form an independent chunk of length `1`;
/// - Complexity note: to remain pure `no_std` with zero heap allocation, each non-matching element is tested by `P` once during outer lookahead scanning and once during chunk consumption, keeping overall complexity `O(n)` linear time.
pub struct SplitBeforeIter<It: PureIter, P> {
    inner: It,
    next_head: Option<It::Item>,
    done: bool,
    _pred: Invariant<P>,
}

impl<It: PureIterClone, P> SplitBeforeIter<It, P> {
    #[inline]
    pub(crate) const fn new(inner: It) -> Self {
        Self {
            inner,
            next_head: None,
            done: false,
            _pred: PhantomData,
        }
    }
}

impl<It, P> fmt::Debug for SplitBeforeIter<It, P>
where
    It: PureIter + fmt::Debug,
    It::Item: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplitBeforeIter")
            .field("inner", &self.inner)
            .field("next_head", &self.next_head)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl<It, P> Clone for SplitBeforeIter<It, P>
where
    It: PureIter + Clone,
    It::Item: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            next_head: self.next_head.clone(),
            done: self.done,
            _pred: PhantomData,
        }
    }
}

// SAFETY: Drops only the inner `PureDrop` cursor, lookahead head element, and boolean flag.
unsafe impl<It: PureIter, P> PureDrop for SplitBeforeIter<It, P> where It::Item: PureDrop {}
// SAFETY: Faithfully clones the inner `PureClone` cursor, lookahead head element, and boolean flag.
unsafe impl<It: PureIter + PureClone, P> PureClone for SplitBeforeIter<It, P> where
    It::Item: PureClone
{
}

// SAFETY: Each call consumes at least 1 element from the finite inner stream `inner` or immediately sets `done = true` to fuse;
// the total number of chunks never exceeds the underlying element count, using zero heap allocation and dropping skipped intermediate elements side-effect-freely via `PureDrop`.
unsafe impl<It, P> PureIter for SplitBeforeIter<It, P>
where
    It: PureIterClone,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Item = SplitBeforeChunkIter<It, P>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let head = if let Some(h) = self.next_head.take() {
            h
        } else if let Some(first) = self.inner.next() {
            first
        } else {
            self.done = true;
            return None;
        };
        let chunk_rest = self.inner.clone();
        loop {
            if let Some(item) = self.inner.next() {
                if P::call(item.clone()) {
                    self.next_head = Some(item);
                    break;
                }
            } else {
                self.done = true;
                break;
            }
        }
        Some(SplitBeforeChunkIter::new(head, chunk_rest))
    }
}

// SAFETY: Cloning the inner `PureIterClone` cursor, lookahead head element, and fused flag yields strictly equivalent remaining chunk sequences.
unsafe impl<It, P> PureIterClone for SplitBeforeIter<It, P>
where
    It: PureIterClone,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
}

mod for_builtin;
mod for_core;
pub use for_builtin::{SliceElemIter, SplitByteIter, SplitCharIter, StrCharIter};

#[cfg(feature = "alloc")]
mod for_alloc;
#[cfg(feature = "alloc")]
pub use for_alloc::{BTreeMapElemIter, BTreeSetElemIter, DequeElemIter, ListElemIter};

#[cfg(test)]
mod tests {
    use super::{PureDrop, PureIter, SkipIter, ZipIter};

    struct CountedIter {
        rem: usize,
        pulls: usize,
    }
    // SAFETY: Contains only scalar counters; dropping has no side effects.
    unsafe impl PureDrop for CountedIter {}
    // SAFETY: Finite decrementing counter; total and fused.
    unsafe impl PureIter for CountedIter {
        type Item = usize;
        fn next(&mut self) -> Option<usize> {
            self.pulls = self.pulls.saturating_add(1);
            let next_rem = self.rem.checked_sub(1)?;
            self.rem = next_rem;
            Some(next_rem)
        }
    }

    #[test]
    fn zip_iter_fuses_without_repulling_left_and_skip_iter_clears_to_skip() {
        let mut z = ZipIter::new(
            CountedIter { rem: 5, pulls: 0 },
            CountedIter { rem: 1, pulls: 0 },
        );
        assert!(z.next().is_some());
        assert!(z.next().is_none());
        let pulls_after_eof = z.left.pulls;
        // Subsequent `next()` calls must not pull `left` again.
        assert!(z.next().is_none());
        assert!(z.next().is_none());
        assert_eq!(z.left.pulls, pulls_after_eof);

        let mut s = SkipIter::new(CountedIter { rem: 1, pulls: 0 }, 10);
        assert!(s.next().is_none());
        assert_eq!(s.to_skip, 0);
        assert!(s.next().is_none());
    }
}
