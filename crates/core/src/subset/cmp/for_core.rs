//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for `core` types compared against [`Subset`],
//! plus [`Borrow<CStr>`] forwarding for `&CStr` and multi-layer nested [`Subset`].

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

use crate::pure::cmp::PureEq;
use crate::pure::pred::PredOnView;
use crate::pure::ty::PureBorrow;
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

impl<'a, P: PredOnView<&'a CStr>> Borrow<CStr> for Subset<P, &'a CStr>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &CStr {
        self.inner
    }
}

// SAFETY: Borrowing `&CStr` from `&CStr` always terminates without side effects and matches `Subset<P, &CStr>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<&'a CStr>> PureBorrow<CStr> for Subset<P, &'a CStr> where Self: PureEq {}

// Recursively forwards `Borrow<CStr>` through nested `Subset<P, Subset<Q, T>>`.
impl<P, Q, T> Borrow<CStr> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Subset<Q, T>: PureBorrow<CStr>,
{
    #[inline]
    fn borrow(&self) -> &CStr {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates to inner certified `PureBorrow<CStr>`, staying strictly consistent with nested `Subset`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P, Q, T> PureBorrow<CStr> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Subset<Q, T>: PureBorrow<CStr>,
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
