//! Container length and emptiness operators: provides the length-extraction pure function [`Len`] and the complementary empty/non-empty predicates [`IsEmpty`] and [`IsNonEmpty`].
//!
//! # Design Highlights
//!
//! 1. **Unified convergence via [`HasView`] with full-layer monotonic inheritance**:
//!    `String`/`Box<str>`/`Rc<str>`/`Arc<str>`/`Cow<str>`/`&&str` all reduce via [`HasView`] to `str`;
//!    `Vec<T>`/`[T]`/`Cow<[T]>` reduce to [`SliceView<T>`](crate::pure::view::SliceView) (while fixed-length `[T; N]` reduces to [`ArrayView<T, N>`](crate::pure::view::ArrayView), preserving compile-time length).
//!    Implementing [`BaseFunc`] once on the canonical view base carrier automatically covers all smart pointers, reference layers, and arbitrary nesting depths of [`Subset`](crate::subset::Subset).
//! 2. **Decoupled length extraction and emptiness checks**:
//!    [`Len`] and [`IsEmpty`] / [`IsNonEmpty`] attach independently via [`BaseFunc`], supporting custom containers that only offer `O(1)` emptiness checks.
//! 3. **Static rejection of outer interior mutability**:
//!
//! ```compile_fail,E0277
//! use core::cell::RefCell;
//! use fy_refine_core::func::len::IsNonEmpty;
//! use fy_refine_core::subset::Subset;
//!
//! // Outer RefCell does not implement HasView, statically forbidding emptiness refinement.
//! fn reject_outer_interior_mutability(c: RefCell<&'static [u8]>) {
//!     let _ = Subset::<IsNonEmpty, _>::try_from_val(c);
//! }
//! ```

use crate::func::cmp::{
    EqConst, GeConst, GtConst, InRangeClosedClosed, InRangeClosedOpen, InRangeOpenClosed,
    InRangeOpenOpen, LeConst, LtConst, NeConst,
};
use crate::func::constant::{Const, Usize};
use crate::func::wire::single::{ByRef, Then};
use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::pred::HasNot;
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;

/// Length-extraction operator for containers, slices, and strings: `(&T) -> usize` (returns element count for collections/slices, UTF-8 byte count for `str`, and byte count excluding the trailing NUL for `CStr`).
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::len::{IsEmpty, IsNonEmpty, Len};
/// use fy_refine_core::pure::func::{BaseFunc, PureFunc};
/// use fy_refine_core::pure::ty::IsBase;
/// use fy_refine_core::pure::view::HasView;
///
/// struct HeadOnlyList { has_head: bool }
/// impl IsBase for HeadOnlyList {}
/// unsafe impl HasView for HeadOnlyList {
///     type View = Self;
///     fn view(&self) -> &Self { self }
/// }
/// unsafe impl<'a> BaseFunc<IsNonEmpty, &'a HeadOnlyList> for HeadOnlyList {
///     type Output = bool;
///     fn call(l: &'a HeadOnlyList) -> bool { l.has_head }
/// }
/// unsafe impl<'a> BaseFunc<IsEmpty, &'a HeadOnlyList> for HeadOnlyList {
///     type Output = bool;
///     fn call(l: &'a HeadOnlyList) -> bool { !l.has_head }
/// }
///
/// // HeadOnlyList only implements emptiness predicates and not Len, so Len::call is statically rejected.
/// fn reject_unimplemented_len(l: &HeadOnlyList) -> usize {
///     Len::call(l)
/// }
/// ```
#[derive(Debug)]
pub struct Len(());

// SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc` impl; terminating, side-effect free, reads only stable length, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for Len
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<Len, &'a T::View, Output = usize>,
{
    type Output = usize;

    #[inline]
    fn call(input: &'a T) -> usize {
        <<T::View as HasBase>::Base as BaseFunc<Len, &'a T::View>>::call(input.view())
    }
}

/// Container/sequence emptiness predicate: `(&T) -> bool` (negation: [`IsNonEmpty`]).
#[derive(Debug)]
pub struct IsEmpty(());

/// Container/sequence non-emptiness predicate: `(&T) -> bool` (negation: [`IsEmpty`]).
#[derive(Debug)]
pub struct IsNonEmpty(());

// SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc` impl; terminating, side-effect free, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for IsEmpty
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<IsEmpty, &'a T::View, Output = bool>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<IsEmpty, &'a T::View>>::call(input.view())
    }
}

// SAFETY: Same as above.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for IsNonEmpty
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<IsNonEmpty, &'a T::View, Output = bool>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<IsNonEmpty, &'a T::View>>::call(input.view())
    }
}

// SAFETY: The `BaseFunc` contract and symmetric `Pred` bounds guarantee `IsEmpty` and `IsNonEmpty` partition the exact same domain with strictly complementary boolean outputs.
unsafe impl HasNot for IsEmpty {
    type Not = IsNonEmpty;
}

// SAFETY: Strictly involutive inverse of the forward `HasNot` impl.
unsafe impl HasNot for IsNonEmpty {
    type Not = IsEmpty;
}

// ============================================================================
// Constant length comparison and symmetric four-way range aliases (transparent white-box aliases with zero duplicated logic)
// ============================================================================

/// Predicate alias checking `len == N` for compile-time constant `N` (negation: `LenNe<N>`).
pub type LenEq<const N: usize> = Then<Len, ByRef<EqConst<Const<Usize<N>>>>>;
/// Predicate alias checking `len != N` for compile-time constant `N` (negation: `LenEq<N>`).
pub type LenNe<const N: usize> = Then<Len, ByRef<NeConst<Const<Usize<N>>>>>;
/// Predicate alias checking `len < N` for compile-time constant `N` (negation: `LenGe<N>`).
pub type LenLt<const N: usize> = Then<Len, ByRef<LtConst<Const<Usize<N>>>>>;
/// Predicate alias checking `len <= N` for compile-time constant `N` (negation: `LenGt<N>`).
pub type LenLe<const N: usize> = Then<Len, ByRef<LeConst<Const<Usize<N>>>>>;
/// Predicate alias checking `len > N` for compile-time constant `N` (negation: `LenLe<N>`).
pub type LenGt<const N: usize> = Then<Len, ByRef<GtConst<Const<Usize<N>>>>>;
/// Predicate alias checking `len >= N` for compile-time constant `N` (negation: `LenLt<N>`).
pub type LenGe<const N: usize> = Then<Len, ByRef<GeConst<Const<Usize<N>>>>>;

/// Length closed-closed range predicate alias: `LO <= len <= HI` (`[LO, HI]`; logically always `false` if `LO > HI`).
pub type LenInRangeClosedClosed<const LO: usize, const HI: usize> =
    Then<Len, ByRef<InRangeClosedClosed<Const<Usize<LO>>, Const<Usize<HI>>>>>;
/// Length open-open range predicate alias: `LO < len < HI` (`(LO, HI)`; always `false` if `LO + 1 >= HI` since no integer length fits).
pub type LenInRangeOpenOpen<const LO: usize, const HI: usize> =
    Then<Len, ByRef<InRangeOpenOpen<Const<Usize<LO>>, Const<Usize<HI>>>>>;
/// Length closed-open range predicate alias: `LO <= len < HI` (`[LO, HI)`; always `false` if `LO >= HI`).
pub type LenInRangeClosedOpen<const LO: usize, const HI: usize> =
    Then<Len, ByRef<InRangeClosedOpen<Const<Usize<LO>>, Const<Usize<HI>>>>>;
/// Length open-closed range predicate alias: `LO < len <= HI` (`(LO, HI]`; always `false` if `LO >= HI`).
pub type LenInRangeOpenClosed<const LO: usize, const HI: usize> =
    Then<Len, ByRef<InRangeOpenClosed<Const<Usize<LO>>, Const<Usize<HI>>>>>;

#[cfg(feature = "alloc")]
mod for_alloc;
mod for_builtin;
mod for_core;
#[cfg(feature = "std")]
mod for_std;
