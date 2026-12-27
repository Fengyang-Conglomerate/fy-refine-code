//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for Rust built-in types compared against [`Subset`],
//! plus [`Borrow`] / [`PureBorrow`] forwarding from built-in and custom carriers (including arbitrarily nested [`Subset`]) to `str`, `[Elem]`, and refined DST slices.

use core::borrow::Borrow;

use crate::pure::cmp::PureEq;
use crate::pure::pred::PredOnView;
use crate::pure::ty::{HasBase, IsBase, PureBorrow};
use crate::pure::view::{ArrayView, HasView, SliceView};
use crate::subset::Subset;

mod sealed {
    use super::{ArrayView, IsBase, SliceView};

    /// Sealed marker for slice-equivalent root views: covers only `SliceView<Elem>` and `ArrayView<Elem, N>`, which share canonical `Eq`/`Ord`/`Hash` with `[Elem]`,
    /// preventing non-slice root carriers that unlock custom `BaseOrd`/`BaseHash` on a refined subset from violating the `Borrow<[Elem]>` congruence contract.
    pub trait SliceCompatBase<Elem>: IsBase {}
    impl<Elem> SliceCompatBase<Elem> for SliceView<Elem> {}
    impl<Elem, const N: usize> SliceCompatBase<Elem> for ArrayView<Elem, N> {}
}

impl_rhs_subset_ord!(
    (),
    bool,
    char,
    str,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize
);

impl_rhs_subset_generic_ord!([T][T]);
impl_rhs_subset_generic_ord!([T, const N: usize] [T; N]);

// Note: `&T` is `#[fundamental]`, so a generic LHS impl for `&T` violates orphan rules (`E0210`); add symmetric forwarding for common concrete reference forms (such as `"lit" == sub_string` and `&[u8] == sub_vec`).
impl_rhs_subset_generic_ord!(['a] &'a str);
impl_rhs_subset_generic_ord!(['a, T] &'a [T]);
impl_rhs_subset_generic_ord!(['a, T, const N: usize] &'a [T; N]);

macro_rules! impl_ref_prim_rhs_subset_ord {
    ($($T:ty),+ $(,)?) => {
        $(
            impl_rhs_subset_generic_ord!(['a] &'a $T);
        )+
    };
}

impl_ref_prim_rhs_subset_ord!(
    (),
    bool,
    char,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize
);

// Generic sized text carriers (`String`, `Box<str>`, `Rc<str>`, `Arc<str>`, `Cow<str>`, `&str`, custom stack strings, and arbitrarily nested `Subset`) uniformly borrow `&str` with zero allocation.
impl<P: PredOnView<T>, T: HasView> Borrow<str> for Subset<P, T>
where
    T::View: HasBase<Base = str>,
{
    #[inline]
    fn borrow(&self) -> &str {
        self.inner.view().as_base()
    }
}

// SAFETY: `T::View: HasBase<Base = str>` guarantees `Subset<P, T>` matches the canonical root view `&str` in `Eq`/`Ord`/`Hash` with zero side effects.
unsafe impl<P: PredOnView<T>, T: HasView> PureBorrow<str> for Subset<P, T> where
    T::View: HasBase<Base = str>
{
}

// Single-layer text carriers borrow refined `&Subset<P, str>` (covering both standard library and custom `no_std` string carriers).
impl<P: PredOnView<T>, T: HasView<View = str>> Borrow<Subset<P, str>> for Subset<P, T> {
    #[inline]
    fn borrow(&self) -> &Subset<P, str> {
        self.as_view()
    }
}

// SAFETY: `self.as_view()` shares the exact canonical pure observation view `Subset<P, str>` with `self`, matching `Eq`/`Ord`/`Hash` strictly.
unsafe impl<P: PredOnView<T>, T: HasView<View = str>> PureBorrow<Subset<P, str>> for Subset<P, T> {}

// Arbitrarily nested outer subsets transitively borrow an inner `&Subset<Q, str>`.
impl<P, InnerP, InnerT, Q> Borrow<Subset<Q, str>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<str>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, str>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q, str> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q, str>>`, preserving `Eq`/`Ord`/`Hash` strictly.
unsafe impl<P, InnerP, InnerT, Q> PureBorrow<Subset<Q, str>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<str>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, str>>,
{
}

// Two-layer nested text carriers directly borrow the two-layer refined view `&Subset<P2, Subset<P1, str>>`.
impl<P2, P1, T> Borrow<Subset<P2, Subset<P1, str>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = str>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<P2, Subset<P1, str>> {
        self.as_view()
    }
}

// SAFETY: `self.as_view()` preserves both refinement layers and the canonical `str` view identically.
unsafe impl<P2, P1, T> PureBorrow<Subset<P2, Subset<P1, str>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = str>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
}

// Three-or-more-layer nested text carriers transitively borrow a two-layer refined view `&Subset<Q2, Subset<Q1, str>>`.
impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> Borrow<Subset<Q2, Subset<Q1, str>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<str>,
    Q2: PredOnView<Subset<Q1, str>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, str>>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q2, Subset<Q1, str>> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q2, Subset<Q1, str>>>`, preserving semantics identically.
unsafe impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> PureBorrow<Subset<Q2, Subset<Q1, str>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<str>,
    Q2: PredOnView<Subset<Q1, str>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, str>>>,
{
}

// Generic sized contiguous slice carriers (`Vec<Elem>`, `[Elem; N]`, `&[Elem]`, `Box<[Elem]>`, `Rc<[Elem]>`, `Arc<[Elem]>`, `Cow<[Elem]>`, custom slice carriers, and arbitrarily nested `Subset`) uniformly borrow `&[Elem]` with zero allocation.
impl<P: PredOnView<T>, T: HasView + PureBorrow<[Elem]>, Elem: Eq + PureEq> Borrow<[Elem]>
    for Subset<P, T>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: sealed::SliceCompatBase<Elem>,
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[Elem] {
        self.inner.borrow()
    }
}

// SAFETY: `T::View` is anchored to `SliceView<Elem>` / `ArrayView<Elem, N>`, ensuring `Subset<P, T>` matches `&[Elem]` in `Eq`/`Ord`/`Hash`,
// and borrows without side effects via certified `PureBorrow<[Elem]>`.
unsafe impl<P: PredOnView<T>, T: HasView + PureBorrow<[Elem]>, Elem: Eq + PureEq> PureBorrow<[Elem]>
    for Subset<P, T>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: sealed::SliceCompatBase<Elem>,
    Self: PureEq,
{
}

// Single-layer contiguous slice carriers borrow refined `&Subset<P, [Elem]>` (without requiring `Elem: PureEq` or `Elem: HasView`, fully supporting `ToOwned` / `Cow` on non-`Eq` domain structs and `Cell` slices).
impl<P: PredOnView<T>, T: HasView<View = SliceView<Elem>> + PureBorrow<[Elem]>, Elem>
    Borrow<Subset<P, [Elem]>> for Subset<P, T>
{
    #[inline]
    fn borrow(&self) -> &Subset<P, [Elem]> {
        // SAFETY: `T: HasView<View = SliceView<Elem>> + PureBorrow<[Elem]>` guarantees `self.inner.borrow().view()` is logically identical to `self.inner.view()`,
        // so predicate `P` witnessed by `self` continues to hold on the borrowed slice's `SliceView<Elem>`.
        unsafe { Subset::from_ref_unchecked(self.inner.borrow()) }
    }
}

// SAFETY: Both sides share the exact same pure observation view `Subset<P, SliceView<Elem>>`, remaining strictly consistent regardless of whether `Eq`/`Ord`/`Hash` are implemented.
unsafe impl<P: PredOnView<T>, T: HasView<View = SliceView<Elem>> + PureBorrow<[Elem]>, Elem>
    PureBorrow<Subset<P, [Elem]>> for Subset<P, T>
{
}

// Arbitrarily nested outer subsets transitively borrow an inner `&Subset<Q, [Elem]>`.
impl<P, InnerP, InnerT, Q, Elem> Borrow<Subset<Q, [Elem]>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<[Elem]>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, [Elem]>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q, [Elem]> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q, [Elem]>>`, preserving `Eq`/`Ord`/`Hash` and view semantics strictly.
unsafe impl<P, InnerP, InnerT, Q, Elem> PureBorrow<Subset<Q, [Elem]>>
    for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<[Elem]>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, [Elem]>>,
{
}

// Two-layer nested contiguous slice carriers borrow the two-layer refined view `&Subset<P2, Subset<P1, [Elem]>>`.
impl<P2, P1, T, Elem> Borrow<Subset<P2, Subset<P1, [Elem]>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = SliceView<Elem>> + PureBorrow<[Elem]>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<P2, Subset<P1, [Elem]>> {
        let inner_ref: &Subset<P1, [Elem]> = self.inner.borrow();
        // SAFETY: `inner_ref.view()` and `self.inner.view()` are both the same `Subset<P1, SliceView<Elem>>`, so the outer predicate `P2` continues to hold.
        unsafe { Subset::from_ref_unchecked(inner_ref) }
    }
}

// SAFETY: Both sides share the exact same pure observation view `Subset<P2, Subset<P1, SliceView<Elem>>>`, preserving semantics strictly.
unsafe impl<P2, P1, T, Elem> PureBorrow<Subset<P2, Subset<P1, [Elem]>>>
    for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = SliceView<Elem>> + PureBorrow<[Elem]>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
}

// Three-or-more-layer nested contiguous slice carriers transitively borrow a two-layer refined view `&Subset<Q2, Subset<Q1, [Elem]>>`.
impl<P, InnerP2, InnerP1, InnerT, Q2, Q1, Elem> Borrow<Subset<Q2, Subset<Q1, [Elem]>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<[Elem]>,
    Q2: PredOnView<Subset<Q1, [Elem]>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, [Elem]>>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q2, Subset<Q1, [Elem]>> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q2, Subset<Q1, [Elem]>>>`, preserving view and `Eq`/`Ord`/`Hash` semantics strictly.
unsafe impl<P, InnerP2, InnerP1, InnerT, Q2, Q1, Elem> PureBorrow<Subset<Q2, Subset<Q1, [Elem]>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<[Elem]>,
    Q2: PredOnView<Subset<Q1, [Elem]>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, [Elem]>>>,
{
}

macro_rules! impl_tuple_rhs_subset_ord {
    ($( ( [$($L:ident),*], $Last:ident ) ),+ $(,)?) => {
        $(
            impl_rhs_subset_generic_ord!([$($L,)* $Last: ?Sized] ($($L,)* $Last,));
        )+
    };
}

impl_tuple_rhs_subset_ord!(
    ([], L0),
    ([L0], L1),
    ([L0, L1], L2),
    ([L0, L1, L2], L3),
    ([L0, L1, L2, L3], L4),
    ([L0, L1, L2, L3, L4], L5),
    ([L0, L1, L2, L3, L4, L5], L6),
    ([L0, L1, L2, L3, L4, L5, L6], L7),
    ([L0, L1, L2, L3, L4, L5, L6, L7], L8),
    ([L0, L1, L2, L3, L4, L5, L6, L7, L8], L9),
    ([L0, L1, L2, L3, L4, L5, L6, L7, L8, L9], L10),
    ([L0, L1, L2, L3, L4, L5, L6, L7, L8, L9, L10], L11),
);
