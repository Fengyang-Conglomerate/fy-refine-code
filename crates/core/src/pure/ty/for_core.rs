//! [`IsBase`], [`PureDrop`], and [`PureClone`] implementations for `core` types.

use core::cell::{Cell, OnceCell, RefCell, UnsafeCell};
use core::cmp::{Ordering, Reverse};
use core::convert::Infallible;
use core::ffi::CStr;
use core::hash::BuildHasherDefault;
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
use core::ptr::NonNull;
use core::task::Poll;
use core::time::Duration;

use super::{IsBase, PureClone, PureDrop};

impl_pure_leaves!(
    Ordering,
    Infallible,
    Duration,
    RangeFull,
    PhantomPinned,
    FpCategory,
    IpAddr,
    Ipv4Addr,
    Ipv6Addr,
    SocketAddr,
    SocketAddrV4,
    SocketAddrV6,
);
impl_pure_leaves!(
    NonZeroU8,
    NonZeroU16,
    NonZeroU32,
    NonZeroU64,
    NonZeroU128,
    NonZeroUsize
);
impl_pure_leaves!(
    NonZeroI8,
    NonZeroI16,
    NonZeroI32,
    NonZeroI64,
    NonZeroI128,
    NonZeroIsize
);
impl_drop_only_unsized_leaves!(CStr);

impl<T: ?Sized> IsBase for NonNull<T> {}
// SAFETY: Dropping a non-null raw pointer is a no-op and never drops the pointee.
unsafe impl<T: ?Sized> PureDrop for NonNull<T> {}
// SAFETY: `NonNull<T>` is `Copy`; bitwise-copying the pointer is total and side-effect-free, and valid `PureFunc` cannot read physical addresses.
unsafe impl<T: ?Sized> PureClone for NonNull<T> {}

impl<T: ?Sized> IsBase for PhantomData<T> {}
// SAFETY: `PhantomData<T>` is a zero-sized marker with no drop logic.
unsafe impl<T: ?Sized> PureDrop for PhantomData<T> {}
// SAFETY: `PhantomData<T>` is a singleton zero-sized marker; cloning is a no-op.
unsafe impl<T: ?Sized> PureClone for PhantomData<T> {}

impl<H> IsBase for BuildHasherDefault<H> {}
// SAFETY: `BuildHasherDefault<H>` is a zero-sized marker (holding no `H` instance); dropping is a no-op.
unsafe impl<H> PureDrop for BuildHasherDefault<H> {}
// SAFETY: `BuildHasherDefault<H>` is a singleton zero-sized `Clone` marker; cloning is a no-op.
unsafe impl<H> PureClone for BuildHasherDefault<H> {}

// Atomic types: all have interior mutability, so they intentionally omit `HasView` and `PureClone` and only receive by-value exclusive-drop `IsBase + PureDrop` (gated precisely by target atomic widths).
macro_rules! impl_atomic_drop_only {
    ($($Ty:ty),+ $(,)?) => {
        $(
            impl IsBase for $Ty {}
            // SAFETY: Dropping an atomic scalar by value is a no-op with no side effects.
            unsafe impl PureDrop for $Ty {}
        )+
    };
}

#[cfg(target_has_atomic = "8")]
impl_atomic_drop_only!(
    core::sync::atomic::AtomicBool,
    core::sync::atomic::AtomicI8,
    core::sync::atomic::AtomicU8,
);
#[cfg(target_has_atomic = "16")]
impl_atomic_drop_only!(core::sync::atomic::AtomicI16, core::sync::atomic::AtomicU16);
#[cfg(target_has_atomic = "32")]
impl_atomic_drop_only!(core::sync::atomic::AtomicI32, core::sync::atomic::AtomicU32);
// Note: `AtomicI128`/`AtomicU128` are not yet stable on the current MSRV (Rust 1.88); add under `target_has_atomic = "128"` once stabilized upstream.
#[cfg(target_has_atomic = "64")]
impl_atomic_drop_only!(core::sync::atomic::AtomicI64, core::sync::atomic::AtomicU64);
#[cfg(target_has_atomic = "ptr")]
impl_atomic_drop_only!(
    core::sync::atomic::AtomicIsize,
    core::sync::atomic::AtomicUsize,
);
#[cfg(target_has_atomic = "ptr")]
impl<T> IsBase for core::sync::atomic::AtomicPtr<T> {}
#[cfg(target_has_atomic = "ptr")]
// SAFETY: Dropping `AtomicPtr<T>` by value is a no-op and never drops the pointee.
unsafe impl<T> PureDrop for core::sync::atomic::AtomicPtr<T> {}

impl<T: ?Sized> IsBase for ManuallyDrop<T> {}
// SAFETY: `ManuallyDrop<T>` statically suppresses dropping the inner `T`, so dropping itself is always a no-op regardless of `T: PureDrop`.
unsafe impl<T: ?Sized> PureDrop for ManuallyDrop<T> {}
// SAFETY: `ManuallyDrop<T>::clone` delegates directly to `T::clone`; when `T: PureClone`, total, side-effect-free, and observationally faithful.
unsafe impl<T: PureClone> PureClone for ManuallyDrop<T> {}

// Note: interior-mutable containers legitimately implement `IsBase` and exclusive-drop `PureDrop`, while intentionally omitting `HasView`.
// `RefCell::clone` panics if an active `borrow_mut` exists, so it never implements `PureClone`.
// `Cell<T: Copy>::clone` performs a bitwise copy without calling `T::clone`, and `OnceCell<T: PureClone>::clone` safely clones the inner value; neither panics nor exposes a pure view, so both implement `PureClone`.
impl_unsized_drop_wrappers!(UnsafeCell, Cell, RefCell);
// SAFETY: `Cell<T>::clone` is `Cell::new(self.get())`, a panic-free, side-effect-free bitwise copy;
// `T: PureDrop` ensures `Cell<T>: PureDrop` (covering `clone_from` drop), and `Cell` exposes no `HasView` surface.
unsafe impl<T: Copy + PureDrop> PureClone for Cell<T> {}

impl<T> IsBase for OnceCell<T> {}
// SAFETY: Dropping by value drops the inner `Option<T>`; total and side-effect-free when `T: PureDrop`.
unsafe impl<T: PureDrop> PureDrop for OnceCell<T> {}
// SAFETY: `OnceCell<T>::clone` calls `T::clone` only if initialized; single-threaded with no borrow conflicts, never panics, and exposes no `HasView` surface.
unsafe impl<T: PureClone> PureClone for OnceCell<T> {}

impl_pure_single_wrappers!(Reverse, Wrapping, Saturating, Option, Poll, Bound, Pin);
impl_pure_single_wrappers!(Range, RangeInclusive, RangeFrom, RangeTo, RangeToInclusive);

impl<T, E> IsBase for Result<T, E> {}
// SAFETY: `Result<T, E>` drops either `T: PureDrop` or `E: PureDrop` per variant; total and side-effect-free.
unsafe impl<T: PureDrop, E: PureDrop> PureDrop for Result<T, E> {}
// SAFETY: `Result<T, E>::clone` preserves the discriminant and delegates to `T::clone` or `E::clone`, faithfully preserving pure-observation semantics.
unsafe impl<T: PureClone, E: PureClone> PureClone for Result<T, E> {}

impl<B, C> IsBase for ControlFlow<B, C> {}
// SAFETY: `ControlFlow<B, C>` drops either `B: PureDrop` or `C: PureDrop` per variant; total and side-effect-free.
unsafe impl<B: PureDrop, C: PureDrop> PureDrop for ControlFlow<B, C> {}
// SAFETY: `ControlFlow<B, C>::clone` preserves the discriminant and delegates to `B::clone` or `C::clone`, faithfully preserving pure-observation semantics.
unsafe impl<B: PureClone, C: PureClone> PureClone for ControlFlow<B, C> {}

#[cfg(test)]
mod tests {
    use core::cell::{Cell, OnceCell, RefCell, UnsafeCell};
    use core::cmp::{Ordering, Reverse};
    use core::ffi::CStr;
    use core::mem::ManuallyDrop;
    use core::num::{Saturating, Wrapping};
    use core::ops::{
        Bound, ControlFlow, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
    };
    use core::pin::Pin;
    use core::ptr::NonNull;
    use core::time::Duration;

    use crate::func::logic::True;
    use crate::func::wire::single::Always;
    use crate::pure::cmp::{PureEq, PureOrd};
    use crate::pure::hash::PureHash;
    use crate::pure::ty::{HasBase, PureClone, PureDrop};
    use crate::subset::Subset;

    type AlwaysOk = Always<True>;

    const fn assert_full_value<T: HasBase + PureDrop + PureClone + PureOrd + PureHash>() {}
    const fn assert_eq_hash_value<T: HasBase + PureDrop + PureClone + PureEq + PureHash>() {}
    const fn assert_unsized_ord_hash<T: ?Sized + HasBase + PureDrop + PureOrd + PureHash>() {}
    const fn assert_drop_base<T: ?Sized + HasBase + PureDrop>() {}
    const fn assert_clone_drop_base<T: HasBase + PureDrop + PureClone>() {}

    #[test]
    fn core_compound_wrappers_ranges_and_cells_satisfy_expected_contracts() {
        assert_full_value::<Ordering>();
        assert_full_value::<Duration>();
        assert_full_value::<core::marker::PhantomPinned>();
        assert_full_value::<core::net::IpAddr>();
        assert_full_value::<core::net::Ipv4Addr>();
        assert_full_value::<core::net::Ipv6Addr>();
        assert_full_value::<core::net::SocketAddr>();
        assert_full_value::<core::net::SocketAddrV4>();
        assert_full_value::<core::net::SocketAddrV6>();
        assert_eq_hash_value::<core::num::FpCategory>();
        assert_full_value::<Reverse<u16>>();
        assert_full_value::<Wrapping<i32>>();
        assert_full_value::<Saturating<u8>>();
        assert_full_value::<Option<u64>>();
        assert_full_value::<core::task::Poll<u32>>();
        assert_full_value::<Result<u32, i16>>();
        assert_eq_hash_value::<ControlFlow<u16, u32>>();
        assert_full_value::<ManuallyDrop<u32>>();
        assert_clone_drop_base::<core::hash::BuildHasherDefault<()>>();
        #[cfg(target_has_atomic = "8")]
        assert_drop_base::<core::sync::atomic::AtomicBool>();
        #[cfg(target_has_atomic = "ptr")]
        assert_drop_base::<core::sync::atomic::AtomicUsize>();
        #[cfg(target_has_atomic = "ptr")]
        assert_drop_base::<core::sync::atomic::AtomicPtr<u8>>();

        assert_eq_hash_value::<RangeFull>();
        assert_eq_hash_value::<Bound<u8>>();
        assert_eq_hash_value::<Range<usize>>();
        assert_eq_hash_value::<RangeInclusive<i32>>();
        assert_eq_hash_value::<RangeFrom<u16>>();
        assert_eq_hash_value::<RangeTo<u16>>();
        assert_eq_hash_value::<RangeToInclusive<u16>>();

        assert_unsized_ord_hash::<CStr>();
        assert_unsized_ord_hash::<ManuallyDrop<str>>();

        assert_drop_base::<UnsafeCell<[u8]>>();
        assert_drop_base::<Cell<str>>();
        assert_drop_base::<RefCell<[i32]>>();
        assert_clone_drop_base::<Cell<u8>>();
        assert_clone_drop_base::<OnceCell<u64>>();
        assert_drop_base::<NonNull<str>>();
        assert_drop_base::<Pin<&str>>();

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_opt: Subset<AlwaysOk, Option<u32>> =
            unsafe { Subset::from_val_unchecked(Some(42)) };
        let cloned_opt = sub_opt;
        assert_eq!(cloned_opt, Some(42));
        assert_eq!(Some(42), cloned_opt);
        assert!(None::<u32> < cloned_opt);
        assert_eq!(*cloned_opt.as_base(), Some(42));

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_dur: Subset<AlwaysOk, Duration> =
            unsafe { Subset::from_val_unchecked(Duration::from_millis(500)) };
        assert!(Duration::from_millis(100) < sub_dur);
        assert_eq!(sub_dur, Duration::from_millis(500));

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_cstr: &Subset<AlwaysOk, CStr> = unsafe { Subset::from_ref_unchecked(c"fy-refine") };
        assert_eq!(sub_cstr, c"fy-refine");
        assert_eq!(c"fy-refine", sub_cstr);
        assert!(c"alpha" < sub_cstr);

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_range: Subset<AlwaysOk, Range<u8>> = unsafe { Subset::from_val_unchecked(1..10) };
        assert_eq!(sub_range.clone(), 1..10);
        assert_eq!(1..10, sub_range);
    }
}
