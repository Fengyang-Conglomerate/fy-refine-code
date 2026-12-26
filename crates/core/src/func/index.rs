//! Homogeneous sequence indexing operators: provides statically bounds-safe indexing [`Index<const I: usize>`] and fallible runtime indexing [`TryIndex<const I: usize>`].
//!
//! # Division of Responsibilities
//!
//! - **[`Index<I>`] (statically bounds-safe, returns `&Elem::View` directly without dropping other elements)**:
//!   - Fixed-length arrays `[T; N]` of any length (including large and generic `[T; N]`) are uniformly implemented via [`ArrayView`](crate::pure::view::ArrayView) with a compile-time `const { assert!(I < N) }` guard (zero runtime overhead; seamlessly upgradable once Rust stabilizes `generic_const_exprs`);
//!   - Subsets of slices/deques proven non-empty ([`HasNonEmptySlice`] / `HasNonEmptyDeque`) monotonically unlock `Index<0>`, allowing the exact same predicate `Then<Index<0>, Gt0>` to be reused across `[i32; N]`, `Subset<IsNonEmpty, [i32]>`, `Subset<IsNonEmpty, Vec<i32>>`, and `Subset<IsNonEmpty, VecDeque<i32>>`.
//! - **[`TryIndex<I>`] (safe runtime indexing, returns `Option<&Elem::View>`, never panics)**:
//!   - Covers `[T; N]` of any length, `[T]`, `Vec<T>`, `VecDeque<T>`, and arbitrary nested [`Subset`] layers.

use core::marker::PhantomData;

use crate::func::len::IsNonEmpty;
use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::pred::PredOnView;
use crate::pure::ty::HasBase;
#[cfg(feature = "alloc")]
use crate::pure::view::DequeView;
use crate::pure::view::{HasView, SliceView};
use crate::subset::Subset;

mod sealed {
    use crate::func::len::IsNonEmpty;
    use crate::pure::pred::PredOnView;
    #[cfg(feature = "alloc")]
    use crate::pure::view::DequeView;
    use crate::pure::view::{HasView, SliceView};
    use crate::subset::Subset;

    pub trait HasNonEmptySliceSealed {}
    impl<T> HasNonEmptySliceSealed for Subset<IsNonEmpty, SliceView<T>> {}
    impl<P: PredOnView<C>, C: ?Sized + HasView + HasNonEmptySliceSealed> HasNonEmptySliceSealed
        for Subset<P, C>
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
}

/// Monotonic inheritance marker covering `Subset<IsNonEmpty, SliceView<T>>` and any outer [`Subset`] layers, statically unlocking [`Index<0>`].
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

/// Monotonic inheritance marker covering `Subset<IsNonEmpty, DequeView<T>>` and any outer [`Subset`] layers, statically unlocking [`Index<0>`].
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
