//! [`BaseHash`] implementations for `core` types and their pure observation views.

use core::cmp::Ordering;
use core::convert::Infallible;
use core::ffi::CStr;
use core::hash::{Hash, Hasher};
use core::marker::{PhantomData, PhantomPinned};
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use core::num::{
    FpCategory, NonZeroI8, NonZeroI16, NonZeroI32, NonZeroI64, NonZeroI128, NonZeroIsize,
    NonZeroU8, NonZeroU16, NonZeroU32, NonZeroU64, NonZeroU128, NonZeroUsize,
};
use core::ops::{Bound, ControlFlow, RangeFull};
use core::task::Poll;
use core::time::Duration;

use crate::pure::ty::HasBase;
use crate::pure::view::{
    BoundView, ControlFlowView, OptionView, PollView, RangeFromView, RangeInclusiveView,
    RangeToInclusiveView, RangeToView, RangeView, ResultView, ReverseView, SaturatingView,
    WrappingView,
};

use super::{BaseHash, PureHash};

impl_scalar_base_hash!(
    CStr,
    Ordering,
    Infallible,
    Duration,
    RangeFull,
    PhantomPinned,
    IpAddr,
    Ipv4Addr,
    Ipv6Addr,
    SocketAddr,
    SocketAddrV4,
    SocketAddrV6,
);

// SAFETY: `FpCategory` is a 5-variant pure enum (not deriving `Hash` in std); deterministically hashing its discriminant is strictly congruent with `BaseEq`.
unsafe impl<C: ?Sized + HasBase<Base = FpCategory>> BaseHash<C> for FpCategory {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        core::mem::discriminant(input.as_base()).hash(state);
    }
}
impl_scalar_base_hash!(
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

// SAFETY: `PhantomData<T>` is a singleton zero-sized marker; hashing is a no-op, strictly congruent with constant `BaseEq`.
unsafe impl<T: ?Sized, C: ?Sized + HasBase<Base = PhantomData<T>>> BaseHash<C> for PhantomData<T> {
    #[inline]
    fn hash<H: Hasher>(_input: &C, _state: &mut H) {}
}

// SAFETY: Matches `core::option::Option`'s derived `Hash` sequence (writes `core::mem::discriminant` first, then `v` for `Some(v)`).
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = OptionView<T>>> BaseHash<C> for OptionView<T> {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let opt = input.as_base().as_raw();
        core::mem::discriminant(opt).hash(state);
        if let Some(v) = opt {
            v.pure_hash(state);
        }
    }
}

// SAFETY: Matches `core::task::Poll`'s derived `Hash` discriminant and `Ready` payload sequence.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = PollView<T>>> BaseHash<C> for PollView<T> {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let poll = input.as_base().as_raw();
        core::mem::discriminant(poll).hash(state);
        if let Poll::Ready(v) = poll {
            v.pure_hash(state);
        }
    }
}

// SAFETY: Matches `core::result::Result`'s derived `Hash` discriminant and branch write sequence.
unsafe impl<T: PureHash, E: PureHash, C: ?Sized + HasBase<Base = ResultView<T, E>>> BaseHash<C>
    for ResultView<T, E>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let res = input.as_base().as_raw();
        core::mem::discriminant(res).hash(state);
        match res {
            Ok(v) => v.pure_hash(state),
            Err(e) => e.pure_hash(state),
        }
    }
}

// SAFETY: Matches `core::ops::ControlFlow`'s derived `Hash` discriminant and branch write sequence.
unsafe impl<B: PureHash, C: PureHash, Holder: ?Sized + HasBase<Base = ControlFlowView<B, C>>>
    BaseHash<Holder> for ControlFlowView<B, C>
{
    #[inline]
    fn hash<H: Hasher>(input: &Holder, state: &mut H) {
        let cf = input.as_base().as_raw();
        core::mem::discriminant(cf).hash(state);
        match cf {
            ControlFlow::Continue(c) => c.pure_hash(state),
            ControlFlow::Break(b) => b.pure_hash(state),
        }
    }
}

macro_rules! impl_single_field_view_hash {
    ($($View:ident),+ $(,)?) => {
        $(
            // SAFETY: Single-field transparent wrapper forwarding directly to inner `PureHash`, matching the corresponding standard wrapper's derived `Hash`.
            unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = $View<T>>> BaseHash<C> for $View<T> {
                #[inline]
                fn hash<H: Hasher>(input: &C, state: &mut H) {
                    input.as_base().as_raw().0.pure_hash(state);
                }
            }
        )+
    };
}

impl_single_field_view_hash!(ReverseView, WrappingView, SaturatingView);

// SAFETY: Matches `core::ops::Bound`'s derived `Hash` write sequence.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = BoundView<T>>> BaseHash<C> for BoundView<T> {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let bound = input.as_base().as_raw();
        core::mem::discriminant(bound).hash(state);
        match bound {
            Bound::Included(v) | Bound::Excluded(v) => v.pure_hash(state),
            Bound::Unbounded => {}
        }
    }
}

// SAFETY: Matches `core::ops::Range`'s derived `Hash` write order (`start`, then `end`).
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = RangeView<T>>> BaseHash<C> for RangeView<T> {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let r = input.as_base().as_raw();
        r.start.pure_hash(state);
        r.end.pure_hash(state);
    }
}

// SAFETY: Writes fields in `core::ops::RangeInclusive`'s derived `Hash` order (`start`, `end`, `exhausted`),
// relying solely on `PureHash` and `bool::hash` without delegating to `T: Hash`, byte-for-byte consistent with `RangeInclusive::hash`.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = RangeInclusiveView<T>>> BaseHash<C>
    for RangeInclusiveView<T>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let view = input.as_base();
        let r = view.as_raw();
        r.start().pure_hash(state);
        r.end().pure_hash(state);
        view.is_exhausted().hash(state);
    }
}

// SAFETY: Matches `core::ops::RangeFrom`'s derived `Hash`.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = RangeFromView<T>>> BaseHash<C>
    for RangeFromView<T>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        input.as_base().as_raw().start.pure_hash(state);
    }
}

// SAFETY: Matches `core::ops::RangeTo`'s derived `Hash`.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = RangeToView<T>>> BaseHash<C>
    for RangeToView<T>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        input.as_base().as_raw().end.pure_hash(state);
    }
}

// SAFETY: Matches `core::ops::RangeToInclusive`'s derived `Hash`.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = RangeToInclusiveView<T>>> BaseHash<C>
    for RangeToInclusiveView<T>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        input.as_base().as_raw().end.pure_hash(state);
    }
}

#[cfg(test)]
mod tests {
    use core::hash::{Hash, Hasher};
    use core::marker::PhantomPinned;
    use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
    use core::num::FpCategory;
    use core::ops::ControlFlow;

    use crate::pure::hash::PureHash;

    /// Simple FNV-1a deterministic test hasher (pure `no_std` call-order comparison between standard `Hash` and `PureHash`).
    #[derive(Default)]
    struct TraceHasher(u64);

    impl Hasher for TraceHasher {
        fn finish(&self) -> u64 {
            self.0
        }

        fn write(&mut self, bytes: &[u8]) {
            let mut h = self.0 ^ 0xcbf2_9ce4_8422_2325;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            self.0 = h;
        }
    }

    fn assert_hash_matches_std<T: Hash + PureHash>(val: &T) {
        let mut h_std = TraceHasher::default();
        let mut h_pure = TraceHasher::default();
        val.hash(&mut h_std);
        val.pure_hash(&mut h_pure);
        assert_eq!(h_std.finish(), h_pure.finish());
    }

    #[test]
    fn control_flow_net_fp_category_and_phantom_pinned_hashes_match_std() {
        assert_hash_matches_std(&ControlFlow::<u16, i32>::Continue(42));
        assert_hash_matches_std(&ControlFlow::<u16, i32>::Break(7));
        assert_hash_matches_std(&core::task::Poll::Ready(42_u32));
        assert_hash_matches_std(&core::task::Poll::<u32>::Pending);
        assert_hash_matches_std(&PhantomPinned);

        let mut h_norm = TraceHasher::default();
        let mut h_nan = TraceHasher::default();
        FpCategory::Normal.pure_hash(&mut h_norm);
        FpCategory::Nan.pure_hash(&mut h_nan);
        assert_ne!(h_norm.finish(), h_nan.finish());

        let v4 = Ipv4Addr::LOCALHOST;
        let v6 = Ipv6Addr::LOCALHOST;
        assert_hash_matches_std(&v4);
        assert_hash_matches_std(&v6);
        assert_hash_matches_std(&IpAddr::V4(v4));
        assert_hash_matches_std(&IpAddr::V6(v6));
        let sa4 = SocketAddrV4::new(v4, 8080);
        let sa6 = SocketAddrV6::new(v6, 443, 1, 2);
        assert_hash_matches_std(&sa4);
        assert_hash_matches_std(&sa6);
        assert_hash_matches_std(&SocketAddr::V4(sa4));
        assert_hash_matches_std(&SocketAddr::V6(sa6));
    }
}
