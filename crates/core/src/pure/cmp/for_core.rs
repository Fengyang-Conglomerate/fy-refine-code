//! [`BaseEq`] / [`BaseOrd`] implementations for `core` types and their pure observation views.

use core::cmp::Ordering;
use core::convert::Infallible;
use core::ffi::CStr;
use core::marker::{PhantomData, PhantomPinned};
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use core::num::{FpCategory, NonZero};
use core::ops::{Bound, ControlFlow, RangeFull};
use core::task::Poll;
use core::time::Duration;

use crate::pure::ty::HasBase;
use crate::pure::view::{
    BoundView, ControlFlowView, OptionView, PollView, RangeFromView, RangeInclusiveView,
    RangeToInclusiveView, RangeToView, RangeView, ResultView, ReverseView, SaturatingView,
    WrappingView,
};

use super::{BaseEq, BaseOrd, PureEq, PureOrd};

impl_same_base_ord!(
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
);

// SAFETY: `FpCategory` is a 5-variant pure enum whose standard `PartialEq`/`Eq` compares discriminants only, satisfying Leibniz strong equality.
unsafe impl<L, R> BaseEq<FpCategory, L, R> for FpCategory
where
    L: ?Sized + HasBase<Base = FpCategory>,
    R: ?Sized + HasBase<Base = FpCategory>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        lhs.as_base() == rhs.as_base()
    }
}

// Exact cross-type comparisons in the integer domain between `NonZero<T>`, all 12 primitive integers, and `NonZero<U>` (reusing the native 12×12 register-optimal matrix).
macro_rules! impl_nonzero_cross_row {
    ($T:ty => $($U:ty),+ $(,)?) => {
        $(
            // SAFETY: `NonZero<$T>::get` extracts the exact non-zero integer value and delegates to primitive `$T vs $U` value-preserving isomorphic equality.
            unsafe impl<L, R> BaseEq<$U, L, R> for NonZero<$T>
            where
                L: ?Sized + HasBase<Base = NonZero<$T>>,
                R: ?Sized + HasBase<Base = $U>,
            {
                #[inline]
                fn eq(lhs: &L, rhs: &R) -> bool {
                    lhs.as_base().get().pure_eq(rhs.as_base())
                }
            }

            // SAFETY: Strictly consistent with `BaseEq`, forming an order-preserving comparison in `Z`.
            unsafe impl<L, R> BaseOrd<$U, L, R> for NonZero<$T>
            where
                L: ?Sized + HasBase<Base = NonZero<$T>>,
                R: ?Sized + HasBase<Base = $U>,
            {
                #[inline]
                fn cmp(lhs: &L, rhs: &R) -> Ordering {
                    lhs.as_base().get().pure_cmp(rhs.as_base())
                }
            }

            // SAFETY: Strictly symmetric to `NonZero<$T> vs $U`.
            unsafe impl<L, R> BaseEq<NonZero<$T>, L, R> for $U
            where
                L: ?Sized + HasBase<Base = $U>,
                R: ?Sized + HasBase<Base = NonZero<$T>>,
            {
                #[inline]
                fn eq(lhs: &L, rhs: &R) -> bool {
                    lhs.as_base().pure_eq(&rhs.as_base().get())
                }
            }

            // SAFETY: Strictly reverse-symmetric to `NonZero<$T> vs $U`.
            unsafe impl<L, R> BaseOrd<NonZero<$T>, L, R> for $U
            where
                L: ?Sized + HasBase<Base = $U>,
                R: ?Sized + HasBase<Base = NonZero<$T>>,
            {
                #[inline]
                fn cmp(lhs: &L, rhs: &R) -> Ordering {
                    lhs.as_base().pure_cmp(&rhs.as_base().get())
                }
            }

            // SAFETY: Both `NonZero` values delegate to primitive integer `PureEq` for exact value-preserving equality in `Z`.
            unsafe impl<L, R> BaseEq<NonZero<$U>, L, R> for NonZero<$T>
            where
                L: ?Sized + HasBase<Base = NonZero<$T>>,
                R: ?Sized + HasBase<Base = NonZero<$U>>,
            {
                #[inline]
                fn eq(lhs: &L, rhs: &R) -> bool {
                    lhs.as_base().get().pure_eq(&rhs.as_base().get())
                }
            }

            // SAFETY: Strictly consistent with `BaseEq`, forming a strict total order.
            unsafe impl<L, R> BaseOrd<NonZero<$U>, L, R> for NonZero<$T>
            where
                L: ?Sized + HasBase<Base = NonZero<$T>>,
                R: ?Sized + HasBase<Base = NonZero<$U>>,
            {
                #[inline]
                fn cmp(lhs: &L, rhs: &R) -> Ordering {
                    lhs.as_base().get().pure_cmp(&rhs.as_base().get())
                }
            }
        )+
    };
}

macro_rules! impl_nonzero_cross_matrix {
    ($($T:ty),+ $(,)?) => {
        $(
            impl_nonzero_cross_row!($T => u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);
        )+
    };
}

impl_nonzero_cross_matrix!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

// SAFETY: `RangeFull` is a singleton zero-sized struct; equality is identically `true`.
unsafe impl<L, R> BaseEq<RangeFull, L, R> for RangeFull
where
    L: ?Sized + HasBase<Base = RangeFull>,
    R: ?Sized + HasBase<Base = RangeFull>,
{
    #[inline]
    fn eq(_lhs: &L, _rhs: &R) -> bool {
        true
    }
}

// SAFETY: `PhantomData<T>` is a singleton zero-sized marker; equality is identically `true`.
unsafe impl<T: ?Sized, L, R> BaseEq<PhantomData<T>, L, R> for PhantomData<T>
where
    L: ?Sized + HasBase<Base = PhantomData<T>>,
    R: ?Sized + HasBase<Base = PhantomData<T>>,
{
    #[inline]
    fn eq(_lhs: &L, _rhs: &R) -> bool {
        true
    }
}

// SAFETY: Trivial singleton total order on `PhantomData<T>`, always returning `Ordering::Equal`.
unsafe impl<T: ?Sized, L, R> BaseOrd<PhantomData<T>, L, R> for PhantomData<T>
where
    L: ?Sized + HasBase<Base = PhantomData<T>>,
    R: ?Sized + HasBase<Base = PhantomData<T>>,
{
    #[inline]
    fn cmp(_lhs: &L, _rhs: &R) -> Ordering {
        Ordering::Equal
    }
}

// SAFETY: `OptionView` compares by variant discriminant and inner `PureEq`.
unsafe impl<T, U, L, R> BaseEq<OptionView<U>, L, R> for OptionView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = OptionView<T>>,
    R: ?Sized + HasBase<Base = OptionView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (Some(a), Some(b)) => a.pure_eq(b),
            (None, None) => true,
            _ => false,
        }
    }
}

// SAFETY: `OptionView` compares lexicographically by `None < Some` and inner `PureOrd`.
unsafe impl<T, U, L, R> BaseOrd<OptionView<U>, L, R> for OptionView<T>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = OptionView<T>>,
    R: ?Sized + HasBase<Base = OptionView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (Some(a), Some(b)) => a.pure_cmp(b),
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
        }
    }
}

// SAFETY: `PollView` compares by `Ready`/`Pending` discriminant and inner `PureEq`.
unsafe impl<T, U, L, R> BaseEq<PollView<U>, L, R> for PollView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = PollView<T>>,
    R: ?Sized + HasBase<Base = PollView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (Poll::Ready(a), Poll::Ready(b)) => a.pure_eq(b),
            (Poll::Pending, Poll::Pending) => true,
            _ => false,
        }
    }
}

// SAFETY: `PollView` compares lexicographically by `Ready < Pending` (matching `core::task::Poll`'s variant declaration order) and inner `PureOrd`.
unsafe impl<T, U, L, R> BaseOrd<PollView<U>, L, R> for PollView<T>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = PollView<T>>,
    R: ?Sized + HasBase<Base = PollView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (Poll::Ready(a), Poll::Ready(b)) => a.pure_cmp(b),
            (Poll::Pending, Poll::Pending) => Ordering::Equal,
            (Poll::Ready(_), Poll::Pending) => Ordering::Less,
            (Poll::Pending, Poll::Ready(_)) => Ordering::Greater,
        }
    }
}

// SAFETY: `ResultView` compares by `Ok`/`Err` discriminant and the corresponding branch's `PureEq`.
unsafe impl<T1, E1, T2, E2, L, R> BaseEq<ResultView<T2, E2>, L, R> for ResultView<T1, E1>
where
    T1: PureEq<T2>,
    T2: PureEq<T1>,
    E1: PureEq<E2>,
    E2: PureEq<E1>,
    L: ?Sized + HasBase<Base = ResultView<T1, E1>>,
    R: ?Sized + HasBase<Base = ResultView<T2, E2>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (Ok(a), Ok(b)) => a.pure_eq(b),
            (Err(a), Err(b)) => a.pure_eq(b),
            _ => false,
        }
    }
}

// SAFETY: `ResultView` compares lexicographically by `Ok < Err` and the corresponding branch's `PureOrd`.
unsafe impl<T1, E1, T2, E2, L, R> BaseOrd<ResultView<T2, E2>, L, R> for ResultView<T1, E1>
where
    T1: PureOrd<T2>,
    T2: PureOrd<T1>,
    E1: PureOrd<E2>,
    E2: PureOrd<E1>,
    L: ?Sized + HasBase<Base = ResultView<T1, E1>>,
    R: ?Sized + HasBase<Base = ResultView<T2, E2>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (Ok(a), Ok(b)) => a.pure_cmp(b),
            (Err(a), Err(b)) => a.pure_cmp(b),
            (Ok(_), Err(_)) => Ordering::Less,
            (Err(_), Ok(_)) => Ordering::Greater,
        }
    }
}

// SAFETY: `ControlFlowView` compares by `Continue`/`Break` discriminant and the corresponding branch's `PureEq`.
unsafe impl<B1, C1, B2, C2, L, R> BaseEq<ControlFlowView<B2, C2>, L, R> for ControlFlowView<B1, C1>
where
    B1: PureEq<B2>,
    B2: PureEq<B1>,
    C1: PureEq<C2>,
    C2: PureEq<C1>,
    L: ?Sized + HasBase<Base = ControlFlowView<B1, C1>>,
    R: ?Sized + HasBase<Base = ControlFlowView<B2, C2>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (ControlFlow::Continue(a), ControlFlow::Continue(b)) => a.pure_eq(b),
            (ControlFlow::Break(a), ControlFlow::Break(b)) => a.pure_eq(b),
            _ => false,
        }
    }
}

// SAFETY: `ReverseView` transparently delegates to the inner `PureEq`.
unsafe impl<T, U, L, R> BaseEq<ReverseView<U>, L, R> for ReverseView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = ReverseView<T>>,
    R: ?Sized + HasBase<Base = ReverseView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        lhs.as_base().as_raw().0.pure_eq(&rhs.as_base().as_raw().0)
    }
}

// SAFETY: `ReverseView` reverses the inner `PureOrd` ordering, strictly consistent with `core::cmp::Reverse`.
unsafe impl<T, U, L, R> BaseOrd<ReverseView<U>, L, R> for ReverseView<T>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = ReverseView<T>>,
    R: ?Sized + HasBase<Base = ReverseView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        lhs.as_base()
            .as_raw()
            .0
            .pure_cmp(&rhs.as_base().as_raw().0)
            .reverse()
    }
}

macro_rules! impl_arith_wrapper_cmp {
    ($View:ident) => {
        // SAFETY: Transparently delegates to the inner `PureEq`.
        unsafe impl<T, U, L, R> BaseEq<$View<U>, L, R> for $View<T>
        where
            T: PureEq<U>,
            U: PureEq<T>,
            L: ?Sized + HasBase<Base = $View<T>>,
            R: ?Sized + HasBase<Base = $View<U>>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                lhs.as_base().as_raw().0.pure_eq(&rhs.as_base().as_raw().0)
            }
        }

        // SAFETY: Transparently delegates to the inner `PureOrd`.
        unsafe impl<T, U, L, R> BaseOrd<$View<U>, L, R> for $View<T>
        where
            T: PureOrd<U>,
            U: PureOrd<T>,
            L: ?Sized + HasBase<Base = $View<T>>,
            R: ?Sized + HasBase<Base = $View<U>>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                lhs.as_base().as_raw().0.pure_cmp(&rhs.as_base().as_raw().0)
            }
        }
    };
}

impl_arith_wrapper_cmp!(WrappingView);
impl_arith_wrapper_cmp!(SaturatingView);

// SAFETY: `BoundView` compares by variant discriminant and bound value `PureEq`.
unsafe impl<T, U, L, R> BaseEq<BoundView<U>, L, R> for BoundView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = BoundView<T>>,
    R: ?Sized + HasBase<Base = BoundView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (Bound::Included(a), Bound::Included(b)) | (Bound::Excluded(a), Bound::Excluded(b)) => {
                a.pure_eq(b)
            }
            (Bound::Unbounded, Bound::Unbounded) => true,
            _ => false,
        }
    }
}

// SAFETY: `RangeView` delegates endpoint-by-endpoint to `PureEq`.
unsafe impl<T, U, L, R> BaseEq<RangeView<U>, L, R> for RangeView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = RangeView<T>>,
    R: ?Sized + HasBase<Base = RangeView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        a.start.pure_eq(&b.start) && a.end.pure_eq(&b.end)
    }
}

// SAFETY: `RangeInclusiveView` compares `is_exhausted()` together with endpoint `PureEq` (matching standard `RangeInclusive::eq` without delegating to `PartialEq`, and natively supporting cross-type comparison).
unsafe impl<T, U, L, R> BaseEq<RangeInclusiveView<U>, L, R> for RangeInclusiveView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = RangeInclusiveView<T>>,
    R: ?Sized + HasBase<Base = RangeInclusiveView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base();
        let b = rhs.as_base();
        a.is_exhausted() == b.is_exhausted()
            && a.as_raw().start().pure_eq(b.as_raw().start())
            && a.as_raw().end().pure_eq(b.as_raw().end())
    }
}

// SAFETY: `RangeFromView` delegates start-endpoint comparison to `PureEq`.
unsafe impl<T, U, L, R> BaseEq<RangeFromView<U>, L, R> for RangeFromView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = RangeFromView<T>>,
    R: ?Sized + HasBase<Base = RangeFromView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        lhs.as_base()
            .as_raw()
            .start
            .pure_eq(&rhs.as_base().as_raw().start)
    }
}

// SAFETY: `RangeToView` delegates end-endpoint comparison to `PureEq`.
unsafe impl<T, U, L, R> BaseEq<RangeToView<U>, L, R> for RangeToView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = RangeToView<T>>,
    R: ?Sized + HasBase<Base = RangeToView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        lhs.as_base()
            .as_raw()
            .end
            .pure_eq(&rhs.as_base().as_raw().end)
    }
}

// SAFETY: `RangeToInclusiveView` delegates end-endpoint comparison to `PureEq`.
unsafe impl<T, U, L, R> BaseEq<RangeToInclusiveView<U>, L, R> for RangeToInclusiveView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = RangeToInclusiveView<T>>,
    R: ?Sized + HasBase<Base = RangeToInclusiveView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        lhs.as_base()
            .as_raw()
            .end
            .pure_eq(&rhs.as_base().as_raw().end)
    }
}
