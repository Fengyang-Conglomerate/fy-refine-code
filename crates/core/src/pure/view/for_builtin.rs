//! Canonical pure observation view types and [`HasView`] implementations for Rust built-in types (scalars, slices, arrays, shared references, and tuples).

use core::fmt;

use crate::pure::ty::{IsBase, PureDrop};

use super::HasView;

/// Read-only pure observation view of contiguous sequences (covering `[T]`, `Vec<T>`, `Box<[T]>`, `Rc<[T]>`, `Arc<[T]>`, `Cow<'_, [T]>`):
/// hides `Vec::capacity()`; element access requires `T: HasView` and recursively returns `&T::View`.
#[repr(transparent)]
pub struct SliceView<T>([T]);

impl<T> SliceView<T> {
    /// Reinterprets a slice reference as `&SliceView<T>` internally at zero cost.
    #[inline]
    pub(crate) const fn from_slice(raw: &[T]) -> &Self {
        // SAFETY: `SliceView<T>` is `#[repr(transparent)]`, matching `[T]` in layout and wide-pointer metadata.
        unsafe { &*(core::ptr::from_ref(raw) as *const Self) }
    }

    /// Exposes the underlying slice for crate-internal comparison, hashing, and length implementations.
    #[inline]
    pub(crate) const fn as_raw_slice(&self) -> &[T] {
        &self.0
    }

    /// Returns the number of elements in the sequence (constant without `&mut`; allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the sequence is empty (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns the canonical pure view of the element at `index` (statically requires `T: HasView`, blocking interior-mutable elements at compile time):
    ///
    /// ```compile_fail,E0599
    /// use core::cell::Cell;
    /// use fy_refine_core::pure::view::{HasView, SliceView};
    ///
    /// fn reject_cell_elem(s: &[Cell<u8>]) {
    ///     let v: &SliceView<Cell<u8>> = s.view();
    ///     let _ = v.get(0);
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.get(index).map(HasView::view)
    }

    /// Extracts a read-only subslice view at zero cost without reading elements (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub fn get_slice<I>(&self, index: I) -> Option<&Self>
    where
        I: core::slice::SliceIndex<[T], Output = [T]>,
    {
        self.0.get(index).map(Self::from_slice)
    }

    /// Returns the canonical pure view of the first element (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn first(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.first().map(HasView::view)
    }

    /// Returns the canonical pure view of the last element (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn last(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.last().map(HasView::view)
    }

    /// Splits the view into the canonical pure view of the first element and the trailing subslice view (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn split_first(&self) -> Option<(&T::View, &Self)>
    where
        T: HasView,
    {
        self.0
            .split_first()
            .map(|(head, tail)| (head.view(), Self::from_slice(tail)))
    }

    /// Splits the view into the canonical pure view of the last element and the leading subslice view (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn split_last(&self) -> Option<(&T::View, &Self)>
    where
        T: HasView,
    {
        self.0
            .split_last()
            .map(|(last, init)| (last.view(), Self::from_slice(init)))
    }

    /// Borrows the contiguous read-only slice `&[T]` at zero cost when the element type is its own canonical pure observation view
    /// (`T: HasView<View = T>`, such as `u8`, `u16`, `u32`, or `char`), enabling downstream SIMD/SWAR fast paths (such as `core::str::from_utf8`).
    ///
    /// Interior-mutable types (such as `Cell<u8>`) and containers with storage metadata (such as `Vec<u8>`) are statically rejected at compile time:
    ///
    /// ```compile_fail,E0277
    /// use core::cell::Cell;
    /// use fy_refine_core::pure::view::{HasView, SliceView};
    ///
    /// fn reject_cell_slice(s: &[Cell<u8>]) -> &[Cell<u8>] {
    ///     let v: &SliceView<Cell<u8>> = s.view();
    ///     v.as_slice()
    /// }
    /// ```
    ///
    /// ```compile_fail,E0271
    /// use fy_refine_core::pure::view::{HasView, SliceView};
    ///
    /// fn reject_vec_slice(s: &[Vec<u8>]) -> &[Vec<u8>] {
    ///     let v: &SliceView<Vec<u8>> = s.view();
    ///     v.as_slice()
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub const fn as_slice(&self) -> &[T]
    where
        T: HasView<View = T>,
    {
        &self.0
    }

    /// Iterates over element canonical pure views in logical order (statically requires `T: HasView`).
    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T::View> + ExactSizeIterator
    where
        T: HasView,
    {
        self.0.iter().map(HasView::view)
    }
}

impl<T> IsBase for SliceView<T> {}

// SAFETY: `SliceView<T>` is its own idempotent canonical pure observation view.
unsafe impl<T> HasView for SliceView<T> {
    type View = Self;

    #[inline]
    fn view(&self) -> &Self {
        self
    }
}

// SAFETY: `SliceView<T>` is a transparent wrapper around `[T]` with identical drop behavior.
unsafe impl<T: PureDrop> PureDrop for SliceView<T> {}

impl<T> fmt::Debug for SliceView<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceView")
            .field("len", &self.len())
            .finish()
    }
}

/// Read-only pure observation view of fixed-length arrays `[T; N]`: preserves the compile-time length `N` for statically bounds-checked indexing [`Index`](crate::func::index::Index),
/// while maintaining the same interior-mutability element-access firewall as [`SliceView<T>`] (length and subslice metadata are open to arbitrary `T`; element access requires `T: HasView`).
#[repr(transparent)]
pub struct ArrayView<T, const N: usize>([T; N]);

impl<T, const N: usize> ArrayView<T, N> {
    /// Reinterprets an array reference as `&ArrayView<T, N>` internally at zero cost.
    #[inline]
    pub(crate) const fn from_array(raw: &[T; N]) -> &Self {
        // SAFETY: `ArrayView<T, N>` is `#[repr(transparent)]`, matching `[T; N]` in layout and alignment.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    /// Exposes the underlying array reference for crate-internal comparison, hashing, and indexing implementations.
    #[inline]
    pub(crate) const fn as_raw_array(&self) -> &[T; N] {
        &self.0
    }

    /// Converts to `&SliceView<T>` over the same elements at zero cost.
    #[must_use]
    #[inline]
    pub const fn as_slice_view(&self) -> &SliceView<T> {
        SliceView::from_slice(self.0.as_slice())
    }

    /// Borrows the underlying fixed-size array `&[T; N]` at zero cost when the element type is its own canonical pure observation view (`T: HasView<View = T>`).
    #[must_use]
    #[inline]
    pub const fn as_array(&self) -> &[T; N]
    where
        T: HasView<View = T>,
    {
        &self.0
    }

    /// Borrows the underlying contiguous slice `&[T]` at zero cost when the element type is its own canonical pure observation view (`T: HasView<View = T>`).
    #[must_use]
    #[inline]
    pub const fn as_slice(&self) -> &[T]
    where
        T: HasView<View = T>,
    {
        self.0.as_slice()
    }

    /// Returns the compile-time length `N` of the fixed-length array (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        N
    }

    /// Returns `true` if the fixed-length array is empty (`N == 0`; allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        N == 0
    }

    /// Returns the canonical pure view of the element at `index`, or `None` if out of bounds (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.get(index).map(HasView::view)
    }

    /// Extracts a read-only subslice view at zero cost without reading elements (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub fn get_slice<I>(&self, index: I) -> Option<&SliceView<T>>
    where
        I: core::slice::SliceIndex<[T], Output = [T]>,
    {
        self.0.get(index).map(SliceView::from_slice)
    }

    /// Returns the canonical pure view of the first element (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn first(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.first().map(HasView::view)
    }

    /// Returns the canonical pure view of the last element (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn last(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.last().map(HasView::view)
    }

    /// Splits the view into the canonical pure view of the first element and the trailing subslice view (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn split_first(&self) -> Option<(&T::View, &SliceView<T>)>
    where
        T: HasView,
    {
        self.as_slice_view().split_first()
    }

    /// Splits the view into the canonical pure view of the last element and the leading subslice view (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn split_last(&self) -> Option<(&T::View, &SliceView<T>)>
    where
        T: HasView,
    {
        self.as_slice_view().split_last()
    }

    /// Iterates over element canonical pure views in logical order (statically requires `T: HasView`).
    #[inline]
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T::View> + ExactSizeIterator
    where
        T: HasView,
    {
        self.0.iter().map(HasView::view)
    }
}

impl<T, const N: usize> IsBase for ArrayView<T, N> {}

// SAFETY: `ArrayView<T, N>` is its own idempotent canonical pure observation view.
unsafe impl<T, const N: usize> HasView for ArrayView<T, N> {
    type View = Self;

    #[inline]
    fn view(&self) -> &Self {
        self
    }
}

// SAFETY: `ArrayView<T, N>` is a transparent wrapper around `[T; N]` with identical drop behavior.
unsafe impl<T: PureDrop, const N: usize> PureDrop for ArrayView<T, N> {}

impl<T, const N: usize> fmt::Debug for ArrayView<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArrayView").field("len", &N).finish()
    }
}

/// Read-only pure observation view of tuples (matching Rust standard library tuple arity `1..=12`, uniformly accessed via `f0`..`f11`):
/// supports tuples mixing non-purely-observable fields (e.g., `(u8, RefCell<bool>)`), requiring [`HasView`] only on the accessed component:
///
/// ```compile_fail,E0599
/// use core::cell::RefCell;
/// use fy_refine_core::pure::view::{HasView, TupleView};
///
/// fn reject_refcell_field(p: &(u8, RefCell<bool>)) {
///     let v: &TupleView<(u8, RefCell<bool>)> = p.view();
///     let _ = v.f1();
/// }
/// ```
#[repr(transparent)]
pub struct TupleView<T: ?Sized>(T);

impl<T: ?Sized> TupleView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &T) -> &Self {
        // SAFETY: `TupleView<T>` is `#[repr(transparent)]`.
        unsafe { &*(core::ptr::from_ref(raw) as *const Self) }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &T {
        &self.0
    }
}

macro_rules! impl_tuple_view_accessors {
    ($( ( [ $(($T:ident, $fn_name:ident, $idx:tt)),* ], ($Last:ident, $last_fn:ident, $last_idx:tt) ) ),+ $(,)?) => {
        $(
            impl<$($T,)* $Last: ?Sized> TupleView<($($T,)* $Last,)> {
                $(
                    /// Returns the canonical pure view of the corresponding tuple field (requires [`HasView`] only on this field, unaffected by interior mutability in other fields).
                    #[must_use]
                    #[inline]
                    pub fn $fn_name(&self) -> &$T::View
                    where
                        $T: HasView,
                    {
                        self.0.$idx.view()
                    }
                )*

                /// Returns the canonical pure view of the trailing field (supports unsized `?Sized` trailing fields; requires [`HasView`] only on this field).
                #[must_use]
                #[inline]
                pub fn $last_fn(&self) -> &$Last::View
                where
                    $Last: HasView,
                {
                    self.0.$last_idx.view()
                }

                /// Extracts a tuple of canonical pure views for all fields at once (requires all fields to satisfy [`HasView`]; supports unsized `?Sized` trailing fields).
                #[must_use]
                #[inline]
                pub fn as_views(&self) -> ($(&$T::View,)* &$Last::View,)
                where
                    $($T: HasView,)*
                    $Last: HasView,
                {
                    ($(self.0.$idx.view(),)* self.0.$last_idx.view(),)
                }
            }
        )+
    };
}

impl_tuple_view_accessors!(
    ([], (T0, f0, 0)),
    ([(T0, f0, 0)], (T1, f1, 1)),
    ([(T0, f0, 0), (T1, f1, 1)], (T2, f2, 2)),
    ([(T0, f0, 0), (T1, f1, 1), (T2, f2, 2)], (T3, f3, 3)),
    (
        [(T0, f0, 0), (T1, f1, 1), (T2, f2, 2), (T3, f3, 3)],
        (T4, f4, 4)
    ),
    (
        [
            (T0, f0, 0),
            (T1, f1, 1),
            (T2, f2, 2),
            (T3, f3, 3),
            (T4, f4, 4)
        ],
        (T5, f5, 5)
    ),
    (
        [
            (T0, f0, 0),
            (T1, f1, 1),
            (T2, f2, 2),
            (T3, f3, 3),
            (T4, f4, 4),
            (T5, f5, 5)
        ],
        (T6, f6, 6)
    ),
    (
        [
            (T0, f0, 0),
            (T1, f1, 1),
            (T2, f2, 2),
            (T3, f3, 3),
            (T4, f4, 4),
            (T5, f5, 5),
            (T6, f6, 6)
        ],
        (T7, f7, 7)
    ),
    (
        [
            (T0, f0, 0),
            (T1, f1, 1),
            (T2, f2, 2),
            (T3, f3, 3),
            (T4, f4, 4),
            (T5, f5, 5),
            (T6, f6, 6),
            (T7, f7, 7)
        ],
        (T8, f8, 8)
    ),
    (
        [
            (T0, f0, 0),
            (T1, f1, 1),
            (T2, f2, 2),
            (T3, f3, 3),
            (T4, f4, 4),
            (T5, f5, 5),
            (T6, f6, 6),
            (T7, f7, 7),
            (T8, f8, 8)
        ],
        (T9, f9, 9)
    ),
    (
        [
            (T0, f0, 0),
            (T1, f1, 1),
            (T2, f2, 2),
            (T3, f3, 3),
            (T4, f4, 4),
            (T5, f5, 5),
            (T6, f6, 6),
            (T7, f7, 7),
            (T8, f8, 8),
            (T9, f9, 9)
        ],
        (T10, f10, 10)
    ),
    (
        [
            (T0, f0, 0),
            (T1, f1, 1),
            (T2, f2, 2),
            (T3, f3, 3),
            (T4, f4, 4),
            (T5, f5, 5),
            (T6, f6, 6),
            (T7, f7, 7),
            (T8, f8, 8),
            (T9, f9, 9),
            (T10, f10, 10)
        ],
        (T11, f11, 11)
    ),
);

impl<T: ?Sized> IsBase for TupleView<T> {}

// SAFETY: `TupleView<T>` is its own idempotent canonical pure observation view.
unsafe impl<T: ?Sized> HasView for TupleView<T> {
    type View = Self;

    #[inline]
    fn view(&self) -> &Self {
        self
    }
}

// SAFETY: `TupleView<T>` is a transparent wrapper with identical drop behavior to `T`.
unsafe impl<T: ?Sized + PureDrop> PureDrop for TupleView<T> {}

impl<T: ?Sized> fmt::Debug for TupleView<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TupleView")
    }
}

macro_rules! impl_prim_int_view {
    ($($Ty:ty),+ $(,)?) => {
        $(
            // SAFETY: Primitive integers have no interior mutability or padding bytes; they are their own idempotent views, and standard `Hash::hash_slice` writes the whole padding-free byte sequence directly.
            unsafe impl HasView for $Ty {
                type View = Self;
                const HASH_SLICE_AS_RAW_BYTES: bool = true;

                #[inline]
                fn view(&self) -> &Self {
                    self
                }
            }
        )+
    };
}

impl_self_view!((), bool, char, f32, f64, str);
impl_prim_int_view!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

// SAFETY: Shared references `&T` statically exclude `&mut T` during the borrow; dereferencing peels the reference layer and forwards the inner idempotent canonical view `T::View`.
unsafe impl<T: ?Sized + HasView> HasView for &T {
    type View = T::View;

    #[inline]
    fn view(&self) -> &T::View {
        (**self).view()
    }
}

// SAFETY: Slices reduce to `SliceView<T>` with stable length and element access gated by `T: HasView`.
unsafe impl<T> HasView for [T] {
    type View = SliceView<T>;

    #[inline]
    fn view(&self) -> &SliceView<T> {
        SliceView::from_slice(self)
    }
}

// SAFETY: Fixed-length arrays reduce to `ArrayView<T, N>`, preserving compile-time length `N` and gating element access by `T: HasView`.
unsafe impl<T, const N: usize> HasView for [T; N] {
    type View = ArrayView<T, N>;

    #[inline]
    fn view(&self) -> &ArrayView<T, N> {
        ArrayView::from_array(self)
    }
}

macro_rules! impl_tuple_views {
    ($( ( [$($T:ident),*], $Last:ident ) ),+ $(,)?) => {
        $(
            // SAFETY: Tuples reduce to `TupleView` (supporting unsized `?Sized` trailing fields), with each field's access independently requiring `HasView`.
            unsafe impl<$($T,)* $Last: ?Sized> HasView for ($($T,)* $Last,) {
                type View = TupleView<($($T,)* $Last,)>;

                #[inline]
                fn view(&self) -> &Self::View {
                    TupleView::from_ref(self)
                }
            }
        )+
    };
}

impl_tuple_views!(
    ([], T0),
    ([T0], T1),
    ([T0, T1], T2),
    ([T0, T1, T2], T3),
    ([T0, T1, T2, T3], T4),
    ([T0, T1, T2, T3, T4], T5),
    ([T0, T1, T2, T3, T4, T5], T6),
    ([T0, T1, T2, T3, T4, T5, T6], T7),
    ([T0, T1, T2, T3, T4, T5, T6, T7], T8),
    ([T0, T1, T2, T3, T4, T5, T6, T7, T8], T9),
    ([T0, T1, T2, T3, T4, T5, T6, T7, T8, T9], T10),
    ([T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10], T11),
);
