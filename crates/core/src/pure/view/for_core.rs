//! Canonical pure observation view types and [`HasView`] implementations for `core` types.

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
    Bound, ControlFlow, Range, RangeBounds, RangeFrom, RangeFull, RangeInclusive, RangeTo,
    RangeToInclusive,
};
use core::pin::Pin;
use core::task::Poll;
use core::time::Duration;

use crate::pure::cmp::PureOrd;

use super::HasView;

/// Read-only pure observation view of [`Option<T>`]: discriminants `is_some` / `is_none` are open to arbitrary `T`, while payload access requires `T: HasView` and returns `&T::View`.
#[repr(transparent)]
pub struct OptionView<T>(Option<T>);

impl<T> OptionView<T> {
    #[allow(clippy::ref_option)]
    #[inline]
    pub(crate) const fn from_ref(raw: &Option<T>) -> &Self {
        // SAFETY: `OptionView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[allow(clippy::ref_option)]
    #[inline]
    pub(crate) const fn as_raw(&self) -> &Option<T> {
        &self.0
    }

    /// Returns `true` if `Some` (does not inspect the payload; allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_some(&self) -> bool {
        self.0.is_some()
    }

    /// Returns `true` if `None` (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_none(&self) -> bool {
        self.0.is_none()
    }

    /// Borrows the inner payload as a canonical pure view (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn as_view(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.as_ref().map(HasView::view)
    }
}

impl_view_wrapper_boilerplate!(OptionView<T>: Option<T>);

/// Read-only pure observation view of [`Poll<T>`]: discriminants `is_ready` / `is_pending` are open to arbitrary `T`, while payload access requires `T: HasView` and returns `&T::View`.
#[repr(transparent)]
pub struct PollView<T>(Poll<T>);

impl<T> PollView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &Poll<T>) -> &Self {
        // SAFETY: `PollView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &Poll<T> {
        &self.0
    }

    /// Returns `true` if `Poll::Ready` (does not inspect the payload; allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_ready(&self) -> bool {
        self.0.is_ready()
    }

    /// Returns `true` if `Poll::Pending` (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_pending(&self) -> bool {
        self.0.is_pending()
    }

    /// Extracts the canonical pure view of the `Ready` payload (statically requires `T: HasView`).
    #[must_use]
    #[inline]
    pub fn ready_view(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        match &self.0 {
            Poll::Ready(v) => Some(v.view()),
            Poll::Pending => None,
        }
    }

    /// Borrows the state and payload as a canonical pure view (statically requires `T: HasView`).
    #[inline]
    pub fn as_view(&self) -> Poll<&T::View>
    where
        T: HasView,
    {
        match &self.0 {
            Poll::Ready(v) => Poll::Ready(v.view()),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl_view_wrapper_boilerplate!(PollView<T>: Poll<T>);

/// Read-only pure observation view of [`Result<T, E>`]: variant discriminants are open to arbitrary `T, E`, while each branch's payload access independently requires [`HasView`].
#[repr(transparent)]
pub struct ResultView<T, E>(Result<T, E>);

impl<T, E> ResultView<T, E> {
    #[inline]
    pub(crate) const fn from_ref(raw: &Result<T, E>) -> &Self {
        // SAFETY: `ResultView<T, E>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &Result<T, E> {
        &self.0
    }

    /// Returns `true` if `Ok`.
    #[must_use]
    #[inline]
    pub const fn is_ok(&self) -> bool {
        self.0.is_ok()
    }

    /// Returns `true` if `Err`.
    #[must_use]
    #[inline]
    pub const fn is_err(&self) -> bool {
        self.0.is_err()
    }

    /// Extracts the canonical pure view of the `Ok` payload (requires only `T: HasView`).
    #[must_use]
    #[inline]
    pub fn ok_view(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        self.0.as_ref().ok().map(HasView::view)
    }

    /// Extracts the canonical pure view of the `Err` payload (requires only `E: HasView`).
    #[must_use]
    #[inline]
    pub fn err_view(&self) -> Option<&E::View>
    where
        E: HasView,
    {
        self.0.as_ref().err().map(HasView::view)
    }

    /// Borrows either the `Ok` or `Err` payload as a canonical pure view.
    ///
    /// # Errors
    ///
    /// Returns `Err(e.view())` when the underlying result is `Err(e)`.
    #[inline]
    pub fn as_view(&self) -> Result<&T::View, &E::View>
    where
        T: HasView,
        E: HasView,
    {
        match &self.0 {
            Ok(v) => Ok(v.view()),
            Err(e) => Err(e.view()),
        }
    }
}

impl_view_wrapper_boilerplate!(ResultView<T, E>: Result<T, E>);

/// Read-only pure observation view of [`ControlFlow<B, C>`]: variant discriminants are open to arbitrary `B, C`, while each branch's payload access independently requires [`HasView`].
#[repr(transparent)]
pub struct ControlFlowView<B, C>(ControlFlow<B, C>);

impl<B, C> ControlFlowView<B, C> {
    #[inline]
    pub(crate) const fn from_ref(raw: &ControlFlow<B, C>) -> &Self {
        // SAFETY: `ControlFlowView<B, C>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &ControlFlow<B, C> {
        &self.0
    }

    /// Returns `true` if `ControlFlow::Continue`.
    #[must_use]
    #[inline]
    pub const fn is_continue(&self) -> bool {
        matches!(self.0, ControlFlow::Continue(_))
    }

    /// Returns `true` if `ControlFlow::Break`.
    #[must_use]
    #[inline]
    pub const fn is_break(&self) -> bool {
        matches!(self.0, ControlFlow::Break(_))
    }

    /// Extracts the canonical pure view of the `Continue` payload (requires only `C: HasView`).
    #[must_use]
    #[inline]
    pub fn continue_view(&self) -> Option<&C::View>
    where
        C: HasView,
    {
        match &self.0 {
            ControlFlow::Continue(c) => Some(c.view()),
            ControlFlow::Break(_) => None,
        }
    }

    /// Extracts the canonical pure view of the `Break` payload (requires only `B: HasView`).
    #[must_use]
    #[inline]
    pub fn break_view(&self) -> Option<&B::View>
    where
        B: HasView,
    {
        match &self.0 {
            ControlFlow::Break(b) => Some(b.view()),
            ControlFlow::Continue(_) => None,
        }
    }

    /// Borrows either the `Continue` or `Break` payload as a canonical pure view.
    #[inline]
    pub fn as_view(&self) -> ControlFlow<&B::View, &C::View>
    where
        B: HasView,
        C: HasView,
    {
        match &self.0 {
            ControlFlow::Continue(c) => ControlFlow::Continue(c.view()),
            ControlFlow::Break(b) => ControlFlow::Break(b.view()),
        }
    }
}

impl_view_wrapper_boilerplate!(ControlFlowView<B, C>: ControlFlow<B, C>);

/// Read-only pure observation view of [`Reverse<T>`] (preserves reversed total ordering while reducing the inner value to `&T::View`).
#[repr(transparent)]
pub struct ReverseView<T>(Reverse<T>);

impl<T> ReverseView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &Reverse<T>) -> &Self {
        // SAFETY: `ReverseView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &Reverse<T> {
        &self.0
    }

    /// Returns the canonical pure view of the inner value.
    #[must_use]
    #[inline]
    pub fn inner(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.0.view()
    }
}

impl_view_wrapper_boilerplate!(ReverseView<T>: Reverse<T>);

/// Read-only pure observation view of [`Wrapping<T>`].
#[repr(transparent)]
pub struct WrappingView<T>(Wrapping<T>);

impl<T> WrappingView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &Wrapping<T>) -> &Self {
        // SAFETY: `WrappingView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &Wrapping<T> {
        &self.0
    }

    /// Returns the canonical pure view of the inner value.
    #[must_use]
    #[inline]
    pub fn inner(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.0.view()
    }
}

impl_view_wrapper_boilerplate!(WrappingView<T>: Wrapping<T>);

/// Read-only pure observation view of [`Saturating<T>`].
#[repr(transparent)]
pub struct SaturatingView<T>(Saturating<T>);

impl<T> SaturatingView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &Saturating<T>) -> &Self {
        // SAFETY: `SaturatingView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &Saturating<T> {
        &self.0
    }

    /// Returns the canonical pure view of the inner value.
    #[must_use]
    #[inline]
    pub fn inner(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.0.view()
    }
}

impl_view_wrapper_boilerplate!(SaturatingView<T>: Saturating<T>);

/// Read-only pure observation view of [`Bound<T>`].
#[repr(transparent)]
pub struct BoundView<T>(Bound<T>);

impl<T> BoundView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &Bound<T>) -> &Self {
        // SAFETY: `BoundView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &Bound<T> {
        &self.0
    }

    /// Returns `true` if `Bound::Included` (does not inspect the inner value; allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_included(&self) -> bool {
        matches!(self.0, Bound::Included(_))
    }

    /// Returns `true` if `Bound::Excluded` (does not inspect the inner value; allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_excluded(&self) -> bool {
        matches!(self.0, Bound::Excluded(_))
    }

    /// Returns `true` if `Bound::Unbounded` (allows `T` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_unbounded(&self) -> bool {
        matches!(self.0, Bound::Unbounded)
    }

    /// Borrows the bound value as a canonical pure view.
    #[must_use]
    #[inline]
    pub fn as_view(&self) -> Bound<&T::View>
    where
        T: HasView,
    {
        match &self.0 {
            Bound::Included(v) => Bound::Included(v.view()),
            Bound::Excluded(v) => Bound::Excluded(v.view()),
            Bound::Unbounded => Bound::Unbounded,
        }
    }
}

impl_view_wrapper_boilerplate!(BoundView<T>: Bound<T>);

/// Read-only pure observation view of [`Range<T>`].
#[repr(transparent)]
pub struct RangeView<T>(Range<T>);

impl<T> RangeView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &Range<T>) -> &Self {
        // SAFETY: `RangeView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &Range<T> {
        &self.0
    }

    /// Returns the canonical pure view of the start bound.
    #[must_use]
    #[inline]
    pub fn start(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.start.view()
    }

    /// Returns the canonical pure view of the end bound.
    #[must_use]
    #[inline]
    pub fn end(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.end.view()
    }

    /// Returns `true` if the half-open range `[start, end)` is empty (requires `T: PureOrd`).
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool
    where
        T: PureOrd,
    {
        self.0.start.pure_ge(&self.0.end)
    }

    /// Returns `true` if `item` lies within `[start, end)` (supports cross-type compatible total orders).
    #[must_use]
    #[inline]
    pub fn contains<U>(&self, item: &U) -> bool
    where
        T: PureOrd<U>,
        U: ?Sized + PureOrd<T>,
    {
        self.0.start.pure_le(item) && item.pure_lt(&self.0.end)
    }
}

impl_view_wrapper_boilerplate!(RangeView<T>: Range<T>);

/// Read-only pure observation view of [`RangeInclusive<T>`].
#[repr(transparent)]
pub struct RangeInclusiveView<T>(RangeInclusive<T>);

impl<T> RangeInclusiveView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &RangeInclusive<T>) -> &Self {
        // SAFETY: `RangeInclusiveView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &RangeInclusive<T> {
        &self.0
    }

    #[inline]
    pub(crate) fn is_exhausted(&self) -> bool {
        matches!(RangeBounds::end_bound(&self.0), Bound::Excluded(_))
    }

    /// Returns the canonical pure view of the inclusive start bound.
    ///
    /// Note: matching [`RangeInclusive::start`], this still returns the stored start sentinel even if the range is exhausted;
    /// use [`Self::is_empty`] or [`Self::contains`] to check non-emptiness or membership.
    #[must_use]
    #[inline]
    pub fn start(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.start().view()
    }

    /// Returns the canonical pure view of the inclusive end bound.
    ///
    /// Note: matching [`RangeInclusive::end`], this still returns the stored end sentinel even if the range is exhausted;
    /// use [`Self::is_empty`] or [`Self::contains`] to check non-emptiness or membership.
    #[must_use]
    #[inline]
    pub fn end(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.end().view()
    }

    /// Returns `true` if the inclusive range is empty (accounting for standard `exhausted` state; requires only `T: PureOrd` without delegating to `Ord`).
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool
    where
        T: PureOrd,
    {
        self.is_exhausted() || self.0.start().pure_gt(self.0.end())
    }

    /// Returns `true` if `item` lies within the inclusive range (accounting for standard `exhausted` state; supports cross-type compatible total orders without delegating to `Ord`).
    #[must_use]
    #[inline]
    pub fn contains<U>(&self, item: &U) -> bool
    where
        T: PureOrd<U>,
        U: ?Sized + PureOrd<T>,
    {
        !self.is_exhausted() && self.0.start().pure_le(item) && item.pure_le(self.0.end())
    }
}

impl_view_wrapper_boilerplate!(RangeInclusiveView<T>: RangeInclusive<T>);

/// Read-only pure observation view of [`RangeFrom<T>`].
#[repr(transparent)]
pub struct RangeFromView<T>(RangeFrom<T>);

impl<T> RangeFromView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &RangeFrom<T>) -> &Self {
        // SAFETY: `RangeFromView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &RangeFrom<T> {
        &self.0
    }

    /// Returns the canonical pure view of the start bound.
    #[must_use]
    #[inline]
    pub fn start(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.start.view()
    }

    /// Returns `true` if `item` lies within the right-unbounded range `[start, +∞)`.
    #[must_use]
    #[inline]
    pub fn contains<U>(&self, item: &U) -> bool
    where
        T: PureOrd<U>,
        U: ?Sized + PureOrd<T>,
    {
        self.0.start.pure_le(item)
    }
}

impl_view_wrapper_boilerplate!(RangeFromView<T>: RangeFrom<T>);

/// Read-only pure observation view of [`RangeTo<T>`].
#[repr(transparent)]
pub struct RangeToView<T>(RangeTo<T>);

impl<T> RangeToView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &RangeTo<T>) -> &Self {
        // SAFETY: `RangeToView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &RangeTo<T> {
        &self.0
    }

    /// Returns the canonical pure view of the end bound.
    #[must_use]
    #[inline]
    pub fn end(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.end.view()
    }

    /// Returns `true` if `item` lies within the left-unbounded open range `(-∞, end)`.
    #[must_use]
    #[inline]
    pub fn contains<U>(&self, item: &U) -> bool
    where
        T: PureOrd<U>,
        U: ?Sized + PureOrd<T>,
    {
        item.pure_lt(&self.0.end)
    }
}

impl_view_wrapper_boilerplate!(RangeToView<T>: RangeTo<T>);

/// Read-only pure observation view of [`RangeToInclusive<T>`].
#[repr(transparent)]
pub struct RangeToInclusiveView<T>(RangeToInclusive<T>);

impl<T> RangeToInclusiveView<T> {
    #[inline]
    pub(crate) const fn from_ref(raw: &RangeToInclusive<T>) -> &Self {
        // SAFETY: `RangeToInclusiveView<T>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &RangeToInclusive<T> {
        &self.0
    }

    /// Returns the canonical pure view of the end bound.
    #[must_use]
    #[inline]
    pub fn end(&self) -> &T::View
    where
        T: HasView,
    {
        self.0.end.view()
    }

    /// Returns `true` if `item` lies within the left-unbounded inclusive range `(-∞, end]`.
    #[must_use]
    #[inline]
    pub fn contains<U>(&self, item: &U) -> bool
    where
        T: PureOrd<U>,
        U: ?Sized + PureOrd<T>,
    {
        item.pure_le(&self.0.end)
    }
}

impl_view_wrapper_boilerplate!(RangeToInclusiveView<T>: RangeToInclusive<T>);

impl_self_view!(
    Ordering,
    Infallible,
    Duration,
    RangeFull,
    CStr,
    PhantomPinned,
    FpCategory,
    IpAddr,
    Ipv4Addr,
    Ipv6Addr,
    SocketAddr,
    SocketAddrV4,
    SocketAddrV6,
);
impl_self_view!(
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

// SAFETY: `PhantomData<T>` is a stateless zero-sized marker and is its own idempotent view.
unsafe impl<T: ?Sized> HasView for PhantomData<T> {
    type View = Self;

    #[inline]
    fn view(&self) -> &Self {
        self
    }
}

// SAFETY: `ManuallyDrop<T>` is `#[repr(transparent)]` with identical read-only view semantics to `T`.
// Note: standard `ManuallyDrop<T>` does not override `Hash::hash_slice` (hashing element by element rather than bulk bytes), so keep the default `HASH_SLICE_AS_RAW_BYTES = false` to align strictly with std.
unsafe impl<T: ?Sized + HasView> HasView for ManuallyDrop<T> {
    type View = T::View;

    #[inline]
    fn view(&self) -> &T::View {
        (**self).view()
    }
}

// SAFETY: `Pin<&T>` wraps only a shared reference `&T`; dereferencing to `&T::View` is total and side-effect-free.
unsafe impl<T: ?Sized + HasView> HasView for Pin<&T> {
    type View = T::View;

    #[inline]
    fn view(&self) -> &T::View {
        self.get_ref().view()
    }
}

macro_rules! impl_wrapped_view {
    ($($Raw:ident => $View:ident),+ $(,)?) => {
        $(
            // SAFETY: Reduces to the corresponding transparent semantic view wrapper, gating inner field access on `T: HasView` to prevent capacity or `UnsafeCell` leaks.
            unsafe impl<T> HasView for $Raw<T> {
                type View = $View<T>;

                #[inline]
                fn view(&self) -> &$View<T> {
                    $View::from_ref(self)
                }
            }
        )+
    };
}

impl_wrapped_view!(
    Option => OptionView,
    Poll => PollView,
    Reverse => ReverseView,
    Wrapping => WrappingView,
    Saturating => SaturatingView,
    Bound => BoundView,
    Range => RangeView,
    RangeInclusive => RangeInclusiveView,
    RangeFrom => RangeFromView,
    RangeTo => RangeToView,
    RangeToInclusive => RangeToInclusiveView,
);

// SAFETY: `Result<T, E>` reduces to `ResultView<T, E>`, requiring `HasView` independently per accessed branch.
unsafe impl<T, E> HasView for Result<T, E> {
    type View = ResultView<T, E>;

    #[inline]
    fn view(&self) -> &ResultView<T, E> {
        ResultView::from_ref(self)
    }
}

// SAFETY: `ControlFlow<B, C>` reduces to `ControlFlowView<B, C>`, requiring `HasView` independently per accessed branch.
unsafe impl<B, C> HasView for ControlFlow<B, C> {
    type View = ControlFlowView<B, C>;

    #[inline]
    fn view(&self) -> &ControlFlowView<B, C> {
        ControlFlowView::from_ref(self)
    }
}
