//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for `core` types compared against [`Subset`],
//! plus [`Borrow`] / [`PureBorrow`] forwarding from generic sized `CStr` carriers and multi-layer nested [`Subset`] to `CStr` and 1- or 2-layer refined `CStr` views.

use core::borrow::Borrow;
use core::cmp::{Ordering, Reverse};
use core::convert::Infallible;
use core::ffi::CStr;
use core::marker::{PhantomData, PhantomPinned};
use core::mem::ManuallyDrop;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use core::num::{
    FpCategory, NonZeroI8, NonZeroI16, NonZeroI32, NonZeroI64, NonZeroI128, NonZeroIsize,
    NonZeroU8, NonZeroU16, NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize, Saturating, Wrapping,
};
use core::ops::{
    Bound, ControlFlow, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
};
use core::pin::Pin;
use core::task::Poll;
use core::time::Duration;

use crate::pure::pred::PredOnView;
use crate::pure::ty::{HasBase, PureBorrow};
use crate::pure::variant::IfBranch;
use crate::pure::view::HasView;
use crate::subset::Subset;

impl_rhs_subset_ord!(
    CStr,
    Ordering,
    Infallible,
    Duration,
    PhantomPinned,
    IpAddr,
    Ipv4Addr,
    Ipv6Addr,
    SocketAddr,
    SocketAddrV4,
    SocketAddrV6,
    NonZeroU8,
    NonZeroU16,
    NonZeroU32,
    NonZeroU64,
    NonZeroU128,
    NonZeroUsize,
    NonZeroI8,
    NonZeroI16,
    NonZeroI32,
    NonZeroI64,
    NonZeroI128,
    NonZeroIsize
);

impl_rhs_subset_eq!(RangeFull, FpCategory);

impl_rhs_subset_generic_ord!([T: ?Sized] PhantomData<T>);
impl_rhs_subset_generic_ord!([T: ?Sized] ManuallyDrop<T>);
impl_rhs_subset_generic_ord!([T] Option<T>);
impl_rhs_subset_generic_ord!([T] Poll<T>);
impl_rhs_subset_generic_ord!([T, E] Result<T, E>);
impl_rhs_subset_generic_ord!([T, E] IfBranch<T, E>);
impl_rhs_subset_generic_ord!([T] Reverse<T>);
impl_rhs_subset_generic_ord!([T] Wrapping<T>);
impl_rhs_subset_generic_ord!([T] Saturating<T>);

impl_rhs_subset_generic_eq!([B, C] ControlFlow<B, C>);
impl_rhs_subset_generic_eq!([T] Bound<T>);
impl_rhs_subset_generic_eq!([T] Range<T>);
impl_rhs_subset_generic_eq!([T] RangeInclusive<T>);
impl_rhs_subset_generic_eq!([T] RangeFrom<T>);
impl_rhs_subset_generic_eq!([T] RangeTo<T>);
impl_rhs_subset_generic_eq!([T] RangeToInclusive<T>);

// Note: both `Pin<P>` and `&T` are `#[fundamental]`, so generic LHS impls violate orphan rules (`E0210`); provide forwarding for common concrete pointer forms.
impl_rhs_subset_generic_ord!(['a] &'a CStr);
impl_rhs_subset_generic_ord!(['a] Pin<&'a str>);
impl_rhs_subset_generic_ord!(['a] Pin<&'a CStr>);
impl_rhs_subset_generic_ord!(['a, T] Pin<&'a [T]>);

// Generic sized `CStr` carriers (`CString`, `Box<CStr>`, `Rc<CStr>`, `Arc<CStr>`, `Cow<CStr>`, `&CStr`, custom carriers, and arbitrarily nested `Subset`) uniformly borrow `&CStr` with zero allocation.
impl<P: PredOnView<T>, T: HasView> Borrow<CStr> for Subset<P, T>
where
    T::View: HasBase<Base = CStr>,
{
    #[inline]
    fn borrow(&self) -> &CStr {
        self.inner.view().as_base()
    }
}

// SAFETY: `T::View: HasBase<Base = CStr>` guarantees `Subset<P, T>` matches the canonical root view `&CStr` in `Eq`/`Ord`/`Hash` with zero side effects.
unsafe impl<P: PredOnView<T>, T: HasView> PureBorrow<CStr> for Subset<P, T> where
    T::View: HasBase<Base = CStr>
{
}

// Single-layer `CStr` carriers borrow refined `&Subset<P, CStr>`.
impl<P: PredOnView<T>, T: HasView<View = CStr>> Borrow<Subset<P, CStr>> for Subset<P, T> {
    #[inline]
    fn borrow(&self) -> &Subset<P, CStr> {
        self.as_view()
    }
}

// SAFETY: `self.as_view()` shares the exact canonical view `Subset<P, CStr>` with `self`.
unsafe impl<P: PredOnView<T>, T: HasView<View = CStr>> PureBorrow<Subset<P, CStr>>
    for Subset<P, T>
{
}

// Arbitrarily nested outer subsets transitively borrow an inner `&Subset<Q, CStr>`.
impl<P, InnerP, InnerT, Q> Borrow<Subset<Q, CStr>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<CStr>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, CStr>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q, CStr> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q, CStr>>`, preserving `Eq`/`Ord`/`Hash` strictly.
unsafe impl<P, InnerP, InnerT, Q> PureBorrow<Subset<Q, CStr>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<CStr>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, CStr>>,
{
}

// Two-layer nested `CStr` carriers directly borrow the two-layer refined view `&Subset<P2, Subset<P1, CStr>>`.
impl<P2, P1, T> Borrow<Subset<P2, Subset<P1, CStr>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = CStr>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<P2, Subset<P1, CStr>> {
        self.as_view()
    }
}

// SAFETY: `self.as_view()` preserves both refinement layers and the canonical `CStr` view identically.
unsafe impl<P2, P1, T> PureBorrow<Subset<P2, Subset<P1, CStr>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = CStr>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
}

// Three-or-more-layer nested `CStr` carriers transitively borrow a two-layer refined view `&Subset<Q2, Subset<Q1, CStr>>`.
impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> Borrow<Subset<Q2, Subset<Q1, CStr>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<CStr>,
    Q2: PredOnView<Subset<Q1, CStr>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, CStr>>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q2, Subset<Q1, CStr>> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q2, Subset<Q1, CStr>>>`, preserving `Eq`/`Ord`/`Hash` strictly.
unsafe impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> PureBorrow<Subset<Q2, Subset<Q1, CStr>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<CStr>,
    Q2: PredOnView<Subset<Q1, CStr>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, CStr>>>,
{
}

macro_rules! impl_pin_ref_prim_subset_ord {
    ($($T:ty),+ $(,)?) => {
        $(
            impl_rhs_subset_generic_ord!(['a] Pin<&'a $T>);
        )+
    };
}

impl_pin_ref_prim_subset_ord!(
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
