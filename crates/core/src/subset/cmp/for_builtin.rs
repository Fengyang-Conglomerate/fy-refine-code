//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for Rust built-in types compared against [`Subset`],
//! plus [`Borrow<str>`] / [`Borrow<[T]>`] forwarding for built-in carriers and multi-layer nested [`Subset`].

use core::borrow::Borrow;

use crate::pure::cmp::PureEq;
use crate::pure::pred::PredOnView;
use crate::pure::ty::PureBorrow;
use crate::pure::view::HasView;
use crate::subset::Subset;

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

impl<P: PredOnView<[T; N]>, T: Eq + PureEq, const N: usize> Borrow<[T]> for Subset<P, [T; N]>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[T] {
        self.inner.as_slice()
    }
}

// SAFETY: Borrowing `&[T]` from `[T; N]` always terminates without side effects and matches `Subset<P, [T; N]>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<[T; N]>, T: Eq + PureEq, const N: usize> PureBorrow<[T]>
    for Subset<P, [T; N]>
where
    Self: PureEq,
{
}

impl<'a, P: PredOnView<&'a str>> Borrow<str> for Subset<P, &'a str>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &str {
        self.inner
    }
}

// SAFETY: Borrowing `&str` from `&str` always terminates without side effects and matches `Subset<P, &str>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<&'a str>> PureBorrow<str> for Subset<P, &'a str> where Self: PureEq {}

impl<'a, P: PredOnView<&'a [T]>, T: Eq + PureEq> Borrow<[T]> for Subset<P, &'a [T]>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[T] {
        self.inner
    }
}

// SAFETY: Borrowing `&[T]` from `&[T]` always terminates without side effects and matches `Subset<P, &[T]>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<&'a [T]>, T: Eq + PureEq> PureBorrow<[T]> for Subset<P, &'a [T]> where
    Self: PureEq
{
}

// Recursively forwards `Borrow<str>` / `Borrow<[Elem]>` through nested `Subset<P, Subset<Q, T>>`, allowing direct `&str` / `&[Elem]` lookups at any depth.
impl<P, Q, T> Borrow<str> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Subset<Q, T>: PureBorrow<str>,
{
    #[inline]
    fn borrow(&self) -> &str {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates to inner certified `PureBorrow<str>`, staying strictly consistent with nested `Subset`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P, Q, T> PureBorrow<str> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Subset<Q, T>: PureBorrow<str>,
{
}

impl<P, Q, T, Elem> Borrow<[Elem]> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Elem: Eq + PureEq,
    Subset<Q, T>: PureBorrow<[Elem]>,
{
    #[inline]
    fn borrow(&self) -> &[Elem] {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates to inner certified `PureBorrow<[Elem]>`, staying strictly consistent with nested `Subset`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P, Q, T, Elem> PureBorrow<[Elem]> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Elem: Eq + PureEq,
    Subset<Q, T>: PureBorrow<[Elem]>,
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
