//! Pure iterators and [`BaseIterElems`] implementations for deterministic ordered `alloc` container views (`DequeView<T>`, `ListView<T>`, `BTreeSetView<T>`, `BTreeMapView<K, V>`).

use core::fmt;

use alloc::collections::{btree_map, btree_set, linked_list, vec_deque};

use crate::pure::cmp::PureOrd;
use crate::pure::ty::{PureClone, PureDrop};
use crate::pure::view::{BTreeMapView, BTreeSetView, DequeView, HasView, ListView};

use super::{BaseIterBytes, BaseIterElems, PureIter, PureIterClone};

// ============================================================================
// 1. `DequeElemIter<'a, T>`
// ============================================================================

/// Logical-order finite pure element iterator over [`DequeView<T>`].
pub struct DequeElemIter<'a, T> {
    inner: vec_deque::Iter<'a, T>,
}

impl<T> fmt::Debug for DequeElemIter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DequeElemIter")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl<T> Clone for DequeElemIter<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

// SAFETY: `vec_deque::Iter` holds only read-only cursors over two slices with no drop side effects.
unsafe impl<T> PureDrop for DequeElemIter<'_, T> {}
// SAFETY: Pure read-only cursor copy.
unsafe impl<T> PureClone for DequeElemIter<'_, T> {}

// SAFETY: Traverses finitely in logical deque order, reducing each element via `HasView::view` to uphold the view firewall.
unsafe impl<'a, T: HasView> PureIter for DequeElemIter<'a, T> {
    type Item = &'a T::View;

    #[inline]
    fn next(&mut self) -> Option<&'a T::View> {
        self.inner.next().map(HasView::view)
    }
}

// SAFETY: Cloning traverses the exact same remaining logical segments.
unsafe impl<T: HasView> PureIterClone for DequeElemIter<'_, T> {}

// SAFETY: `DequeView<T>` exposes element canonical pure views in logical order only (hiding ring-buffer head offset and capacity).
unsafe impl<'a, T: HasView> BaseIterElems<&'a DequeView<T>> for DequeView<T> {
    type Iter = DequeElemIter<'a, T>;

    #[inline]
    fn iter_elems(input: &'a DequeView<T>) -> Self::Iter {
        DequeElemIter {
            inner: input.as_raw().iter(),
        }
    }
}

// SAFETY: `DequeView<u8>` yields `&'a u8` in logical byte order.
unsafe impl<'a> BaseIterBytes<&'a DequeView<u8>> for DequeView<u8> {
    type Iter = DequeElemIter<'a, u8>;

    #[inline]
    fn iter_bytes(input: &'a DequeView<u8>) -> Self::Iter {
        DequeElemIter {
            inner: input.as_raw().iter(),
        }
    }
}

// ============================================================================
// 2. `ListElemIter<'a, T>`
// ============================================================================

/// Logical-order finite pure element iterator over [`ListView<T>`].
#[allow(clippy::linkedlist)]
pub struct ListElemIter<'a, T> {
    inner: linked_list::Iter<'a, T>,
}

impl<T> fmt::Debug for ListElemIter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ListElemIter")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl<T> Clone for ListElemIter<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

// SAFETY: `linked_list::Iter` holds only read-only node pointer cursors with no drop side effects.
unsafe impl<T> PureDrop for ListElemIter<'_, T> {}
// SAFETY: Pure read-only cursor copy.
unsafe impl<T> PureClone for ListElemIter<'_, T> {}

// SAFETY: Traverses finitely in logical list order, reducing each element via `HasView::view` to uphold the view firewall.
unsafe impl<'a, T: HasView> PureIter for ListElemIter<'a, T> {
    type Item = &'a T::View;

    #[inline]
    fn next(&mut self) -> Option<&'a T::View> {
        self.inner.next().map(HasView::view)
    }
}

// SAFETY: Cloning yields the exact same remaining node sequence.
unsafe impl<T: HasView> PureIterClone for ListElemIter<'_, T> {}

// SAFETY: `ListView<T>` traverses deterministically in logical list order while upholding the view firewall.
unsafe impl<'a, T: HasView> BaseIterElems<&'a ListView<T>> for ListView<T> {
    type Iter = ListElemIter<'a, T>;

    #[inline]
    fn iter_elems(input: &'a ListView<T>) -> Self::Iter {
        ListElemIter {
            inner: input.as_raw().iter(),
        }
    }
}

// ============================================================================
// 3. `BTreeSetElemIter<'a, T>` (requires `T: PureOrd` for unique single-representation total ordering)
// ============================================================================

/// Strictly ascending finite pure element iterator over [`BTreeSetView<T>`] (requires `T: PureOrd` so traversal order is independent of insertion history).
pub struct BTreeSetElemIter<'a, T> {
    inner: btree_set::Iter<'a, T>,
}

impl<T> fmt::Debug for BTreeSetElemIter<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BTreeSetElemIter")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl<T> Clone for BTreeSetElemIter<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

// SAFETY: `btree_set::Iter` holds only read-only tree-node cursors with no drop side effects.
unsafe impl<T> PureDrop for BTreeSetElemIter<'_, T> {}
// SAFETY: Pure read-only cursor copy.
unsafe impl<T> PureClone for BTreeSetElemIter<'_, T> {}

// SAFETY: `T: Ord + PureOrd` guarantees a unique single-representation total order; each element passes through `HasView::view` to uphold the view firewall.
unsafe impl<'a, T: Ord + PureOrd> PureIter for BTreeSetElemIter<'a, T> {
    type Item = &'a T::View;

    #[inline]
    fn next(&mut self) -> Option<&'a T::View> {
        self.inner.next().map(HasView::view)
    }
}

// SAFETY: Cloning yields the exact same remaining ordered sequence.
unsafe impl<T: Ord + PureOrd> PureIterClone for BTreeSetElemIter<'_, T> {}

// SAFETY: Under `T: Ord + PureOrd`, `BTreeSetView<T>` traversal order is uniquely determined while hiding physical tree structure.
unsafe impl<'a, T: Ord + PureOrd> BaseIterElems<&'a BTreeSetView<T>> for BTreeSetView<T> {
    type Iter = BTreeSetElemIter<'a, T>;

    #[inline]
    fn iter_elems(input: &'a BTreeSetView<T>) -> Self::Iter {
        BTreeSetElemIter {
            inner: input.as_raw().iter(),
        }
    }
}

// ============================================================================
// 4. `BTreeMapElemIter<'a, K, V>` (requires `K: PureOrd` and `V: HasView`)
// ============================================================================

/// Key-ascending finite pure key-value iterator over [`BTreeMapView<K, V>`] (yielding `(&'a K::View, &'a V::View)`).
pub struct BTreeMapElemIter<'a, K, V> {
    inner: btree_map::Iter<'a, K, V>,
}

impl<K, V> fmt::Debug for BTreeMapElemIter<'_, K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BTreeMapElemIter")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl<K, V> Clone for BTreeMapElemIter<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

// SAFETY: `btree_map::Iter` holds only read-only tree-node cursors with no drop side effects.
unsafe impl<K, V> PureDrop for BTreeMapElemIter<'_, K, V> {}
// SAFETY: Pure read-only cursor copy.
unsafe impl<K, V> PureClone for BTreeMapElemIter<'_, K, V> {}

// SAFETY: `K: Ord + PureOrd` guarantees a uniquely determined key order; both key and value pass through `HasView::view` to uphold the view firewall.
unsafe impl<'a, K: Ord + PureOrd, V: HasView> PureIter for BTreeMapElemIter<'a, K, V> {
    type Item = (&'a K::View, &'a V::View);

    #[inline]
    fn next(&mut self) -> Option<(&'a K::View, &'a V::View)> {
        self.inner.next().map(|(k, v)| (k.view(), v.view()))
    }
}

// SAFETY: Cloning yields the exact same remaining ordered key-value sequence.
unsafe impl<K: Ord + PureOrd, V: HasView> PureIterClone for BTreeMapElemIter<'_, K, V> {}

// SAFETY: Under `K: Ord + PureOrd, V: HasView`, `BTreeMapView<K, V>` traversal order is uniquely determined with both sides protected by the view firewall.
unsafe impl<'a, K: Ord + PureOrd, V: HasView> BaseIterElems<&'a BTreeMapView<K, V>>
    for BTreeMapView<K, V>
{
    type Iter = BTreeMapElemIter<'a, K, V>;

    #[inline]
    fn iter_elems(input: &'a BTreeMapView<K, V>) -> Self::Iter {
        BTreeMapElemIter {
            inner: input.as_raw().iter(),
        }
    }
}
