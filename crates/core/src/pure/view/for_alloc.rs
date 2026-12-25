//! Canonical pure observation view types and [`HasView`] implementations for `alloc` types (`Box`, `Rc`/`Arc`, `String`, `Vec`, `Cow`, `VecDeque`/`LinkedList`/`BinaryHeap`/`BTree*`).

use alloc::borrow::{Cow, ToOwned};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap, LinkedList, VecDeque};
use alloc::ffi::CString;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ffi::CStr;
use core::pin::Pin;

use crate::pure::cmp::PureOrd;
use crate::pure::ty::PureBorrow;

use super::{HasView, SliceView};

/// Read-only pure observation view of [`VecDeque<T>`]: physically hides `capacity()` and ring-buffer splits `as_slices()`, exposing only logical-order read-only operations.
#[repr(transparent)]
pub struct DequeView<T>(VecDeque<T>);

impl<T> DequeView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &VecDeque<T>) -> &Self {
        // SAFETY: `DequeView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &VecDeque<T> {
        &self.0
    }

    /// Returns the number of elements in the deque (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the deque is empty (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the canonical pure view of the element at logical `index` (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.get(index).map(HasView::view)
    }

    /// Returns the canonical pure view of the front element.
    #[must_use]
    #[inline]
    pub fn front(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.front().map(HasView::view)
    }

    /// Returns the canonical pure view of the back element.
    #[must_use]
    #[inline]
    pub fn back(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.back().map(HasView::view)
    }

    /// Iterates over element canonical pure views in logical order (hiding ring-buffer physical splits).
    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T::View> + ExactSizeIterator
    where
        T: HasView,
    {
        self.0.iter().map(HasView::view)
    }
}

impl_view_wrapper_boilerplate!(DequeView<T>: VecDeque<T>);

/// Read-only pure observation view of [`LinkedList<T>`].
#[allow(clippy::linkedlist)]
#[repr(transparent)]
pub struct ListView<T>(LinkedList<T>);

#[allow(clippy::linkedlist)]
impl<T> ListView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &LinkedList<T>) -> &Self {
        // SAFETY: `ListView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &LinkedList<T> {
        &self.0
    }

    /// Returns the number of elements in the list.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the list is empty.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the canonical pure view of the front element.
    #[must_use]
    #[inline]
    pub fn front(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.front().map(HasView::view)
    }

    /// Returns the canonical pure view of the back element.
    #[must_use]
    #[inline]
    pub fn back(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.back().map(HasView::view)
    }

    /// Iterates over element canonical pure views in logical order.
    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T::View> + ExactSizeIterator
    where
        T: HasView,
    {
        self.0.iter().map(HasView::view)
    }
}

impl_view_wrapper_boilerplate!(ListView<T>: LinkedList<T>);

/// Read-only pure observation view of [`BinaryHeap<T>`]: physically hides `capacity()`, `as_slice()`, and internal heap array order.
#[repr(transparent)]
pub struct HeapView<T>(BinaryHeap<T>);

impl<T> HeapView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &BinaryHeap<T>) -> &Self {
        // SAFETY: `HeapView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    /// Returns the number of elements in the heap.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the heap is empty.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the canonical pure view of the unique greatest element when elements satisfy standard-consistent strict total ordering `Ord + PureOrd`.
    #[must_use]
    #[inline]
    pub fn peek(&self) -> Option<&T::View>
    where
        T: Ord + PureOrd,
    {
        self.0.peek().map(HasView::view)
    }
}

impl_view_wrapper_boilerplate!(HeapView<T>: BinaryHeap<T>);

/// Read-only pure observation view of [`BTreeSet<T>`]: length is open to arbitrary `T`, while ordered traversal requires `T: PureOrd` to guarantee unique single-representation total ordering.
#[repr(transparent)]
pub struct BTreeSetView<T>(BTreeSet<T>);

impl<T> BTreeSetView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &BTreeSet<T>) -> &Self {
        // SAFETY: `BTreeSetView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &BTreeSet<T> {
        &self.0
    }

    /// Returns the number of elements in the ordered set.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the ordered set is empty.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterates over element canonical pure views in strictly ascending order (requires `T: Ord + PureOrd`).
    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T::View> + ExactSizeIterator
    where
        T: Ord + PureOrd,
    {
        self.0.iter().map(HasView::view)
    }

    /// Returns the canonical pure view of the strictly smallest element (requires `T: Ord + PureOrd`).
    #[must_use]
    #[inline]
    pub fn first(&self) -> Option<&T::View>
    where
        T: Ord + PureOrd,
    {
        self.0.first().map(HasView::view)
    }

    /// Returns the canonical pure view of the strictly greatest element (requires `T: Ord + PureOrd`).
    #[must_use]
    #[inline]
    pub fn last(&self) -> Option<&T::View>
    where
        T: Ord + PureOrd,
    {
        self.0.last().map(HasView::view)
    }

    /// Checks membership in O(log n) time (requires elements and lookup key to satisfy `Ord + PureOrd`, with heterogeneous borrows certified by [`PureBorrow`]).
    #[must_use]
    #[inline]
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        T: Ord + PureOrd + PureBorrow<Q>,
        Q: ?Sized + Ord + PureOrd,
    {
        self.0.contains(value)
    }
}

impl_view_wrapper_boilerplate!(BTreeSetView<T>: BTreeSet<T>);

/// Read-only pure observation view of [`BTreeMap<K, V>`]: length is open to arbitrary `K, V`, while traversal requires `K: PureOrd` and `V: HasView`.
#[repr(transparent)]
pub struct BTreeMapView<K, V>(BTreeMap<K, V>);

impl<K, V> BTreeMapView<K, V> {
    #[inline]
    pub(crate) const fn from_ref(raw: &BTreeMap<K, V>) -> &Self {
        // SAFETY: `BTreeMapView<K, V>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &BTreeMap<K, V> {
        &self.0
    }

    /// Returns the number of key-value pairs in the ordered map (allows `V` with interior mutability).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the ordered map is empty (allows `V` with interior mutability).
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterates over key-value canonical pure views in strictly ascending key order (requires `K: Ord + PureOrd` and `V: HasView`).
    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&K::View, &V::View)> + ExactSizeIterator
    where
        K: Ord + PureOrd,
        V: HasView,
    {
        self.0.iter().map(|(k, v)| (k.view(), v.view()))
    }

    /// Returns the canonical pure views of the smallest key and its value (requires `K: Ord + PureOrd` and `V: HasView`).
    #[must_use]
    #[inline]
    pub fn first_key_value(&self) -> Option<(&K::View, &V::View)>
    where
        K: Ord + PureOrd,
        V: HasView,
    {
        self.0.first_key_value().map(|(k, v)| (k.view(), v.view()))
    }

    /// Returns the canonical pure views of the greatest key and its value (requires `K: Ord + PureOrd` and `V: HasView`).
    #[must_use]
    #[inline]
    pub fn last_key_value(&self) -> Option<(&K::View, &V::View)>
    where
        K: Ord + PureOrd,
        V: HasView,
    {
        self.0.last_key_value().map(|(k, v)| (k.view(), v.view()))
    }

    /// Checks whether the map contains `key` in O(log n) time (does not touch `V`, allowing interior-mutable values; heterogeneous borrows require [`PureBorrow`]).
    #[must_use]
    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Ord + PureOrd + PureBorrow<Q>,
        Q: ?Sized + Ord + PureOrd,
    {
        self.0.contains_key(key)
    }

    /// Looks up the canonical pure view of the value associated with `key` in O(log n) time (requires `Ord + PureOrd` keys, [`PureBorrow`] for heterogeneous lookups, and `V: HasView`).
    #[must_use]
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V::View>
    where
        K: Ord + PureOrd + PureBorrow<Q>,
        Q: ?Sized + Ord + PureOrd,
        V: HasView,
    {
        self.0.get(key).map(HasView::view)
    }
}

impl_view_wrapper_boilerplate!(BTreeMapView<K, V>: BTreeMap<K, V>);

macro_rules! impl_smart_ptr_view {
    ($($Ptr:ident),+ $(,)?) => {
        $(
            // SAFETY: Dereferencing `Box`/`Rc`/`Arc` is a pure pointer read that peels heap addresses and reference counts while statically excluding `&mut T` during the shared borrow.
            unsafe impl<T: ?Sized + HasView> HasView for $Ptr<T> {
                type View = T::View;

                #[inline]
                fn view(&self) -> &T::View {
                    (**self).view()
                }
            }

            // SAFETY: `Pin<$Ptr<T>>` transparently dereferences to the inner `&T::View`.
            unsafe impl<T: ?Sized + HasView> HasView for Pin<$Ptr<T>> {
                type View = T::View;

                #[inline]
                fn view(&self) -> &T::View {
                    (**self).view()
                }
            }
        )+
    };
}

impl_smart_ptr_view!(Box, Rc, Arc);

// SAFETY: `Cow<'_, B>` reduces via dereferencing to `B::View` (invoking `B::Owned::borrow` only on the `Owned` branch without triggering `to_owned`),
// physically hiding the `Borrowed`/`Owned` discriminant and capacity; `B::Owned: PureBorrow<B>` guarantees borrow purity and canonical view consistency.
unsafe impl<B: ?Sized + ToOwned + HasView> HasView for Cow<'_, B>
where
    B::Owned: PureBorrow<B>,
{
    type View = B::View;

    #[inline]
    fn view(&self) -> &B::View {
        (**self).view()
    }
}

// SAFETY: `String` reduces to `str`, physically hiding `capacity()` and matching standard `Eq`/`Ord`/`Hash`.
unsafe impl HasView for String {
    type View = str;

    #[inline]
    fn view(&self) -> &str {
        self.as_str()
    }
}

// SAFETY: `CString` reduces to `CStr`, physically hiding internal allocation details.
unsafe impl HasView for CString {
    type View = CStr;

    #[inline]
    fn view(&self) -> &CStr {
        self.as_c_str()
    }
}

// SAFETY: `Vec<T>` reduces to `SliceView<T>`, physically hiding `capacity()`.
unsafe impl<T> HasView for Vec<T> {
    type View = SliceView<T>;

    #[inline]
    fn view(&self) -> &SliceView<T> {
        SliceView::from_slice(self.as_slice())
    }
}

// SAFETY: `VecDeque<T>` reduces to `DequeView<T>`, physically hiding `capacity()` and ring-buffer splits `as_slices()`.
unsafe impl<T> HasView for VecDeque<T> {
    type View = DequeView<T>;

    #[inline]
    fn view(&self) -> &DequeView<T> {
        DequeView::from_ref(self)
    }
}

// SAFETY: `LinkedList<T>` reduces to `ListView<T>`.
unsafe impl<T> HasView for LinkedList<T> {
    type View = ListView<T>;

    #[inline]
    fn view(&self) -> &ListView<T> {
        ListView::from_ref(self)
    }
}

// SAFETY: `BinaryHeap<T>` reduces to `HeapView<T>`, physically hiding internal heap array order and capacity.
unsafe impl<T> HasView for BinaryHeap<T> {
    type View = HeapView<T>;

    #[inline]
    fn view(&self) -> &HeapView<T> {
        HeapView::from_ref(self)
    }
}

// SAFETY: `BTreeSet<T>` reduces to `BTreeSetView<T>`.
unsafe impl<T> HasView for BTreeSet<T> {
    type View = BTreeSetView<T>;

    #[inline]
    fn view(&self) -> &BTreeSetView<T> {
        BTreeSetView::from_ref(self)
    }
}

// SAFETY: `BTreeMap<K, V>` reduces to `BTreeMapView<K, V>`.
unsafe impl<K, V> HasView for BTreeMap<K, V> {
    type View = BTreeMapView<K, V>;

    #[inline]
    fn view(&self) -> &BTreeMapView<K, V> {
        BTreeMapView::from_ref(self)
    }
}
