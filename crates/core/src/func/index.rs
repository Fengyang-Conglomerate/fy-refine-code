//! Homogeneous sequence indexing operators: provides statically bounds-safe forward indexing [`Index<const I: usize>`], reverse indexing [`IndexFromEnd<const I: usize>`] (with last-element alias [`IndexLast`]),
//! fallible runtime indexing [`TryIndex<const I: usize>`], and branchless native head/tail access methods for non-empty contiguous slice carriers ([`Subset::first_inner`] / [`Subset::last_inner`] / [`Subset::split_first_inner`] / [`Subset::split_last_inner`]).
//!
//! # Division of Responsibilities
//!
//! - **[`Index<I>`] / [`IndexFromEnd<I>`] / [`IndexLast`] (statically bounds-safe, returns `&Elem::View` directly without dropping other elements)**:
//!   - Fixed-length arrays `[T; N]` of any length (including large and generic `[T; N]`) are uniformly implemented via [`ArrayView`] with a compile-time `const { assert!(I < N) }` guard (zero runtime overhead; seamlessly upgradable once Rust stabilizes `generic_const_exprs`);
//!   - Subsets of slices/deques proven non-empty ([`HasNonEmptySlice`] / `HasNonEmptyDeque`) monotonically unlock `Index<0>` and `IndexFromEnd<0>` ([`IndexLast`]), allowing the exact same predicates to be reused across `[i32; N]`, `Subset<IsNonEmpty, [i32]>`, `Subset<IsNonEmpty, Vec<i32>>`, and `Subset<IsNonEmpty, VecDeque<i32>>`.
//! - **[`TryIndex<I>`] (safe runtime indexing, returns `Option<&Elem::View>`, never panics)**:
//!   - Covers `[T; N]` of any length, `[T]`, `Vec<T>`, `VecDeque<T>`, and arbitrary nested [`Subset`] layers.
//! - **Branchless head/tail access on transparent contiguous slice carriers ([`RawSliceCarrier`] × [`HasNonEmptyRawSlice`])**:
//!   - Sealed exclusively to standard public contiguous slice and fixed-length array carriers (`[T]`, `[T; N]`, `Vec<T>`, `Box<[T]>`, `Rc<[T]>`, `Arc<[T]>`, `Cow<[T]>`, plus references and nested `Subset` layers); does not require `Elem: HasView`, while strictly preserving field privacy boundaries of custom wrapper structs.

use core::marker::PhantomData;

use crate::func::len::IsNonEmpty;
use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::pred::PredOnView;
use crate::pure::ty::HasBase;
#[cfg(feature = "alloc")]
use crate::pure::view::DequeView;
use crate::pure::view::{ArrayView, HasView, SliceView};
use crate::subset::Subset;

mod sealed {
    use core::pin::Pin;

    use crate::func::len::IsNonEmpty;
    use crate::pure::pred::PredOnView;
    #[cfg(feature = "alloc")]
    use crate::pure::ty::PureBorrow;
    #[cfg(feature = "alloc")]
    use crate::pure::view::DequeView;
    use crate::pure::view::{ArrayView, HasView, SliceView};
    use crate::subset::Subset;

    pub trait HasNonEmptySliceSealed {}
    impl<T> HasNonEmptySliceSealed for Subset<IsNonEmpty, SliceView<T>> {}
    impl<P: PredOnView<C>, C: ?Sized + HasView + HasNonEmptySliceSealed> HasNonEmptySliceSealed
        for Subset<P, C>
    {
    }

    pub trait HasNonEmptyRawSliceSealed {}
    impl<T> HasNonEmptyRawSliceSealed for Subset<IsNonEmpty, SliceView<T>> {}
    impl<T, const N: usize> HasNonEmptyRawSliceSealed for Subset<IsNonEmpty, ArrayView<T, N>> {}
    impl<P: PredOnView<C>, C: ?Sized + HasView + HasNonEmptyRawSliceSealed>
        HasNonEmptyRawSliceSealed for Subset<P, C>
    {
    }

    #[cfg(feature = "alloc")]
    pub trait HasNonEmptyDequeSealed {}
    #[cfg(feature = "alloc")]
    impl<T> HasNonEmptyDequeSealed for Subset<IsNonEmpty, DequeView<T>> {}
    #[cfg(feature = "alloc")]
    impl<P: PredOnView<C>, C: ?Sized + HasView + HasNonEmptyDequeSealed> HasNonEmptyDequeSealed
        for Subset<P, C>
    {
    }

    pub trait RawSliceCarrierSealed {}
    impl<T> RawSliceCarrierSealed for [T] {}
    impl<T, const N: usize> RawSliceCarrierSealed for [T; N] {}
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for &C {}
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for Pin<&C> {}
    impl<P: PredOnView<C>, C: ?Sized + HasView + RawSliceCarrierSealed> RawSliceCarrierSealed
        for Subset<P, C>
    {
    }
    #[cfg(feature = "alloc")]
    impl<T> RawSliceCarrierSealed for alloc::vec::Vec<T> {}
    #[cfg(feature = "alloc")]
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for alloc::boxed::Box<C> {}
    #[cfg(feature = "alloc")]
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for alloc::rc::Rc<C> {}
    #[cfg(feature = "alloc")]
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for alloc::sync::Arc<C> {}
    #[cfg(feature = "alloc")]
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for Pin<alloc::boxed::Box<C>> {}
    #[cfg(feature = "alloc")]
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for Pin<alloc::rc::Rc<C>> {}
    #[cfg(feature = "alloc")]
    impl<C: ?Sized + RawSliceCarrierSealed> RawSliceCarrierSealed for Pin<alloc::sync::Arc<C>> {}
    #[cfg(feature = "alloc")]
    impl<B: ?Sized + alloc::borrow::ToOwned + RawSliceCarrierSealed> RawSliceCarrierSealed
        for alloc::borrow::Cow<'_, B>
    where
        B::Owned: PureBorrow<B>,
    {
    }
}

/// Monotonic inheritance marker covering `Subset<IsNonEmpty, SliceView<T>>` and any outer [`Subset`] layers, statically unlocking [`Index<0>`] and [`IndexFromEnd<0>`] ([`IndexLast`]).
///
/// External safe code cannot forge this marker for an unrefined `Subset` to bypass bounds safety:
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::func::index::HasNonEmptySlice;
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::wire::single::Always;
/// use fy_refine_core::pure::view::SliceView;
/// use fy_refine_core::subset::Subset;
///
/// struct Local(u8);
/// impl HasNonEmptySlice<Local> for Subset<Always<True>, SliceView<Local>> {}
/// ```
pub trait HasNonEmptySlice<T>:
    sealed::HasNonEmptySliceSealed + HasBase<Base = SliceView<T>> + HasView
{
}

impl<T> HasNonEmptySlice<T> for Subset<IsNonEmpty, SliceView<T>> {}
impl<T, P: PredOnView<C>, C: ?Sized + HasNonEmptySlice<T>> HasNonEmptySlice<T> for Subset<P, C> {}

/// Monotonic inheritance marker uniformly covering `Subset<IsNonEmpty, SliceView<T>>`, `Subset<IsNonEmpty, ArrayView<T, N>>`,
/// and any outer [`Subset`] layers, enabling [`Subset::first_inner`] / [`Subset::last_inner`] / [`Subset::split_first_inner`] / [`Subset::split_last_inner`] (does not require `T: HasView`).
pub trait HasNonEmptyRawSlice<T>: sealed::HasNonEmptyRawSliceSealed + HasView {}

impl<T> HasNonEmptyRawSlice<T> for Subset<IsNonEmpty, SliceView<T>> {}
impl<T, const N: usize> HasNonEmptyRawSlice<T> for Subset<IsNonEmpty, ArrayView<T, N>> {}
impl<T, P: PredOnView<C>, C: ?Sized + HasNonEmptyRawSlice<T>> HasNonEmptyRawSlice<T>
    for Subset<P, C>
{
}

/// Monotonic inheritance marker covering `Subset<IsNonEmpty, DequeView<T>>` and any outer [`Subset`] layers, statically unlocking [`Index<0>`] and [`IndexFromEnd<0>`] ([`IndexLast`]).
///
/// External safe code cannot forge this marker for an unrefined `Subset` to bypass bounds safety:
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::func::index::HasNonEmptyDeque;
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::wire::single::Always;
/// use fy_refine_core::pure::view::DequeView;
/// use fy_refine_core::subset::Subset;
///
/// struct Local(u8);
/// impl HasNonEmptyDeque<Local> for Subset<Always<True>, DequeView<Local>> {}
/// ```
#[cfg(feature = "alloc")]
pub trait HasNonEmptyDeque<T>:
    sealed::HasNonEmptyDequeSealed + HasBase<Base = DequeView<T>> + HasView
{
}

#[cfg(feature = "alloc")]
impl<T> HasNonEmptyDeque<T> for Subset<IsNonEmpty, DequeView<T>> {}
#[cfg(feature = "alloc")]
impl<T, P: PredOnView<C>, C: ?Sized + HasNonEmptyDeque<T>> HasNonEmptyDeque<T> for Subset<P, C> {}

/// Statically bounds-safe sequence indexing operator: `(&'a T) -> &'a Elem::View` (borrows a single element without dropping the rest).
///
/// Out-of-bounds indices on fixed-length arrays (e.g., `Index<11>` on `[u8; 11]`) are rejected at compile time by an inline `const { assert!(I < N) }` guard (`E0080`):
///
/// ```compile_fail,E0080
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::index::Index;
/// use fy_refine_core::func::wire::single::Then;
/// use fy_refine_core::subset::Subset;
///
/// // Indexing position 11 on `[u8; 11]` fails the compile-time `const` assertion.
/// let _ = Subset::<Then<Index<11>, Gt0>, [u8; 11]>::try_from_val([1_u8; 11]);
/// ```
///
/// Invoking `Index<0>` on an unrefined slice fails at compile time with `E0277`:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::index::Index;
/// use fy_refine_core::pure::func::PureFunc;
///
/// fn reject_unrefined_slice_index(s: &[u8]) -> &u8 {
///     Index::<0>::call(s)
/// }
/// ```
///
/// Invoking `Index<0>` on an array containing interior-mutable elements is blocked by the view firewall:
///
/// ```compile_fail,E0277
/// use core::cell::Cell;
/// use fy_refine_core::func::index::Index;
/// use fy_refine_core::pure::func::PureFunc;
///
/// fn reject_cell_array_index(a: &[Cell<u8>; 3]) {
///     let _ = Index::<0>::call(a);
/// }
/// ```
#[derive(Debug)]
pub struct Index<const I: usize>(());

// SAFETY: Reduces via `HasView` and passes `(&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>)` to the base carrier's `BaseFunc`:
// component 1 directly carries any outer `Subset` refinement proof (such as `HasNonEmptySlice`/`HasNonEmptyDeque`) as the sole data source (preventing witness detachment),
// while the zero-sized component 2 supplies implied outlives bounds in the trait header to support non-`'static` lifetimes and `PredOnView` HRTB.
unsafe impl<'a, const I: usize, T: ?Sized + HasView> PureFunc<&'a T> for Index<I>
where
    T::View: HasBase,
    <T::View as HasBase>::Base:
        BaseFunc<Index<I>, (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>)>,
{
    type Output = <<T::View as HasBase>::Base as BaseFunc<
        Index<I>,
        (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>),
    >>::Output;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseFunc<
            Index<I>,
            (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>),
        >>::call((input.view(), PhantomData))
    }
}

/// Statically bounds-safe reverse sequence indexing operator: `(&'a T) -> &'a Elem::View` (`I = 0` is the last element, `I = 1` is second-to-last, and so on).
///
/// Out-of-bounds reverse indices on fixed-length arrays (e.g., `IndexFromEnd<4>` on `[u8; 4]`) are rejected at compile time by an inline `const { assert!(I < N) }` guard (`E0080`):
///
/// ```compile_fail,E0080
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::index::IndexFromEnd;
/// use fy_refine_core::func::wire::single::Then;
/// use fy_refine_core::subset::Subset;
///
/// let _ = Subset::<Then<IndexFromEnd<4>, Gt0>, [u8; 4]>::try_from_val([1_u8; 4]);
/// ```
///
/// Invoking `IndexLast` (`IndexFromEnd<0>`) on an unrefined slice fails at compile time with `E0277`:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::index::IndexLast;
/// use fy_refine_core::pure::func::PureFunc;
///
/// fn reject_unrefined_slice_last(s: &[u8]) -> &u8 {
///     IndexLast::call(s)
/// }
/// ```
#[derive(Debug)]
pub struct IndexFromEnd<const I: usize>(());

/// Statically bounds-safe last-element indexing operator alias (equivalent to [`IndexFromEnd<0>`]):
/// covers any non-empty fixed-length array `[T; N]` and non-empty slice/deque subset towers ([`HasNonEmptySlice`] / `HasNonEmptyDeque`).
pub type IndexLast = IndexFromEnd<0>;

// SAFETY: Same as `Index<I>`: reduces via `HasView` and passes `(&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>)` to the base carrier's `BaseFunc`.
unsafe impl<'a, const I: usize, T: ?Sized + HasView> PureFunc<&'a T> for IndexFromEnd<I>
where
    T::View: HasBase,
    <T::View as HasBase>::Base:
        BaseFunc<IndexFromEnd<I>, (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>)>,
{
    type Output = <<T::View as HasBase>::Base as BaseFunc<
        IndexFromEnd<I>,
        (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>),
    >>::Output;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseFunc<
            IndexFromEnd<I>,
            (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>),
        >>::call((input.view(), PhantomData))
    }
}

/// Sealed marker for transparent contiguous slice carriers: covers only standard carriers that publicly expose a contiguous slice (`[T]`, `[T; N]`, `Vec<T>`, `Box<[T]>`, `Rc<[T]>`, `Arc<[T]>`, `Cow<[T]>`, shared references, `Pin`, and nested [`Subset`] layers),
/// safely driving [`Subset::first_inner`] / [`Subset::last_inner`] / [`Subset::split_first_inner`] / [`Subset::split_last_inner`].
///
/// Deliberately closed to external custom wrapper structs implementing `HasView<View = SliceView<T>>`, preventing circumvention of private field boundaries to expose internal slice elements (such as `Cell<u8>`):
///
/// ```compile_fail,E0277
/// use core::cell::Cell;
/// use fy_refine_core::func::len::IsNonEmpty;
/// use fy_refine_core::pure::ty::IsBase;
/// use fy_refine_core::pure::view::{HasView, SliceView};
/// use fy_refine_core::subset::Subset;
///
/// struct SecretCells([Cell<u8>; 2]);
/// impl IsBase for SecretCells {}
/// unsafe impl HasView for SecretCells {
///     type View = SliceView<Cell<u8>>;
///     fn view(&self) -> &SliceView<Cell<u8>> {
///         self.0.as_slice().view()
///     }
/// }
///
/// let s = Subset::<IsNonEmpty, SecretCells>::try_from_val(SecretCells([Cell::new(1), Cell::new(2)])).unwrap();
/// // `SecretCells` is not a sealed transparent contiguous slice carrier; calling `first_inner` to leak private `Cell` is rejected at compile time.
/// let _ = s.first_inner();
/// ```
pub trait RawSliceCarrier: sealed::RawSliceCarrierSealed + HasView {
    /// Element type of the contiguous slice (does not require [`HasView`]).
    type Elem;

    /// Internal zero-cost access to the underlying shared contiguous slice reference.
    #[doc(hidden)]
    fn as_raw_slice_carrier(&self) -> &[Self::Elem];
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Subset<P, T> {
    /// Branchlessly borrows the first native element `&T::Elem` from a transparent contiguous slice or fixed-length array carrier statically proven non-empty (does not require `T::Elem: HasView`).
    ///
    /// - Ideal for non-empty slices/vectors/arrays containing native floats, interior-mutable fields, or domain structs without `HasView` (e.g., `Subset<IsNonEmpty, Vec<DailyPoint>>`, `Subset<IsNonEmpty, [DailyPoint; N]>`), eliminating redundant `.first().expect(...)` branches;
    /// - For discontiguous ring-buffer `VecDeque<T>` (when `T: HasView`), use [`Index<0>`] / [`IndexLast`];
    /// - When holding a flat conjunction predicate (such as `Subset<AndFork<IsNonEmpty, Q>, Vec<T>>` or `Subset<AndThen<IsNonEmpty, Q>, Vec<T>>`), first call `promise_as_nest_first_inner()` or `promise_as_drop_second()` (or construct a nested subset tower `Subset<Q, Subset<IsNonEmpty, Vec<T>>>`).
    #[must_use]
    #[inline]
    pub fn first_inner(&self) -> &T::Elem
    where
        T: RawSliceCarrier,
        <Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>,
    {
        let slice = self.as_inner().as_raw_slice_carrier();
        debug_assert!(
            !slice.is_empty(),
            "first_inner invariant violated: HasNonEmptyRawSlice witness on empty slice"
        );
        // SAFETY: `<Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>` and sealed `RawSliceCarrier` together guarantee
        // that `slice` and `self.as_view().as_base()` refer to the same non-empty contiguous slice (`slice.len() >= 1`).
        unsafe { slice.get_unchecked(0) }
    }

    /// Branchlessly borrows the last native element `&T::Elem` from a transparent contiguous slice or fixed-length array carrier statically proven non-empty (does not require `T::Elem: HasView`).
    ///
    /// See [`Subset::first_inner`] for supported carriers and flat-conjunction conversion notes.
    #[must_use]
    #[inline]
    pub fn last_inner(&self) -> &T::Elem
    where
        T: RawSliceCarrier,
        <Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>,
    {
        let slice = self.as_inner().as_raw_slice_carrier();
        debug_assert!(
            !slice.is_empty(),
            "last_inner invariant violated: HasNonEmptyRawSlice witness on empty slice"
        );
        let last_idx = slice.len().saturating_sub(1);
        // SAFETY: `<Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>` guarantees `slice.len() >= 1`, so `last_idx < slice.len()`.
        unsafe { slice.get_unchecked(last_idx) }
    }

    /// Branchlessly splits a statically non-empty transparent contiguous slice or fixed-length array carrier into the first native element and the remaining tail slice `(&T::Elem, &[T::Elem])` (does not require `T::Elem: HasView`).
    ///
    /// See [`Subset::first_inner`] for supported carriers and flat-conjunction conversion notes.
    #[must_use]
    #[inline]
    pub fn split_first_inner(&self) -> (&T::Elem, &[T::Elem])
    where
        T: RawSliceCarrier,
        <Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>,
    {
        let slice = self.as_inner().as_raw_slice_carrier();
        if let Some(pair) = slice.split_first() {
            pair
        } else {
            debug_assert!(
                false,
                "split_first_inner invariant violated: HasNonEmptyRawSlice witness on empty slice"
            );
            // SAFETY: `<Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>` guarantees `slice.len() >= 1`.
            unsafe { core::hint::unreachable_unchecked() }
        }
    }

    /// Branchlessly splits a statically non-empty transparent contiguous slice or fixed-length array carrier into the last native element and the preceding slice `(&T::Elem, &[T::Elem])` (does not require `T::Elem: HasView`).
    ///
    /// See [`Subset::first_inner`] for supported carriers and flat-conjunction conversion notes.
    #[must_use]
    #[inline]
    pub fn split_last_inner(&self) -> (&T::Elem, &[T::Elem])
    where
        T: RawSliceCarrier,
        <Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>,
    {
        let slice = self.as_inner().as_raw_slice_carrier();
        if let Some(pair) = slice.split_last() {
            pair
        } else {
            debug_assert!(
                false,
                "split_last_inner invariant violated: HasNonEmptyRawSlice witness on empty slice"
            );
            // SAFETY: `<Self as HasView>::View: HasNonEmptyRawSlice<T::Elem>` guarantees `slice.len() >= 1`.
            unsafe { core::hint::unreachable_unchecked() }
        }
    }
}

/// Safe fallible sequence indexing operator: `(&'a T) -> Option<&'a Elem::View>` (returns `None` when out of bounds, never panics).
///
/// Slices with interior-mutable elements remain statically blocked by the view firewall:
///
/// ```compile_fail,E0277
/// use core::cell::Cell;
/// use fy_refine_core::func::index::TryIndex;
/// use fy_refine_core::pure::func::PureFunc;
///
/// fn reject_cell_slice_try_index(s: &[Cell<u8>]) {
///     let _ = TryIndex::<0>::call(s);
/// }
/// ```
#[derive(Debug)]
pub struct TryIndex<const I: usize>(());

// SAFETY: Same as `Index<I>`: reduces via `HasView` and passes `(&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>)` to the base carrier's `BaseFunc`,
// combining `Subset`-layer specialization, tight proof-to-data binding, and `PredOnView` HRTB compatibility for non-`'static` lifetimes.
unsafe impl<'a, const I: usize, T: ?Sized + HasView> PureFunc<&'a T> for TryIndex<I>
where
    T::View: HasBase,
    <T::View as HasBase>::Base:
        BaseFunc<TryIndex<I>, (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>)>,
{
    type Output = <<T::View as HasBase>::Base as BaseFunc<
        TryIndex<I>,
        (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>),
    >>::Output;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseFunc<
            TryIndex<I>,
            (&'a T::View, PhantomData<&'a <T::View as HasBase>::Base>),
        >>::call((input.view(), PhantomData))
    }
}

#[cfg(feature = "alloc")]
mod for_alloc;
mod for_builtin;
