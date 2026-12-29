//! Refinement subset carrier module: defines the zero-runtime-overhead transparent proof wrapper [`Subset<P, T>`], wires it into the multi-layer unwrapping protocol [`HasBase`] and pure observation view [`HasView`], and forwards standard-library capabilities (the root identity marker [`IsBase`](crate::pure::ty::IsBase) and [`HasBase`] live in [`crate::pure::ty`]).
//!
//! # Core Design Principles
//!
//! 1. **Well-formedness by construction**: [`Subset<P, T>`] constrains `T: ?Sized + HasView` and `P: PredOnView<T>` directly in the struct definition,
//!    statically ruling out invalid predicates (such as `Subset<u8, u8>`) and non-purely-observable carriers (such as `Subset<P, RefCell<u8>>`) at compile time.
//! 2. **Dual-axis orthogonal unwrapping**:
//!    - [`HasBase`] (defined in [`crate::pure::ty`]) strips arbitrary layers of [`Subset`] refinement proof wrappers, providing zero-overhead [`as_base`](Subset::as_base) and [`into_base`](Subset::into_base);
//!    - [`HasView`] strips storage and indirection layers while **preserving outer `Subset` refinement wrappers** (`Subset<P, T>::View = Subset<P, T::View>`).
//! 3. **Selective capability forwarding, exact proofs, zero-copy layout casts, and built-in refinement subsets**: [`Clone`] / [`Copy`] are forwarded only when `T: PureClone`; comparisons and hashing forward along [`PureEq`](crate::pure::cmp::PureEq) /
//!    [`PureOrd`](crate::pure::cmp::PureOrd) / [`PureHash`](crate::pure::hash::PureHash); the optional `serde` feature provides transparent serialization and checked deserialization for [`Subset`]; [`cast`] provides layout-transparent zero-copy container/slice casts via [`TransparentCast`](cast::TransparentCast) / [`TransparentBiject`](cast::TransparentBiject) and element-level `AllElems`/`AllBytes` isomorphisms; [`exact`] provides lossless bidirectional exact proofs ([`Proof`](exact::Proof) × [`CheckErr`](exact::CheckErr)); and [`float`] provides three-tier canonical float refinement subsets with monotonic inheritance markers.

use core::fmt;
use core::marker::PhantomData;
use core::mem::ManuallyDrop;

use crate::Invariant;
use crate::pure::pred::PredOnView;
use crate::pure::ty::{HasBase, PureClone, PureDrop, sealed};
use crate::pure::view::HasView;

/// Zero-runtime-overhead transparent refinement subset carrier: statically witnesses that the canonical pure observation view of `inner: T` satisfies predicate `P` for the lifetime of the instance.
///
/// # Type-Level Firewall and Memory Layout
///
/// This type uses `#[repr(transparent)]`, matching the size, alignment, and ABI of the underlying type `T`,
/// and directly constrains `T: ?Sized + HasView` and `P: PredOnView<T>` in the struct definition:
/// - Statically rejects invalid predicates and non-purely-observable carriers:
///
/// ```compile_fail,E0277
/// use fy_refine_core::subset::Subset;
///
/// // `u8` does not implement `PureFunc<&u8, Output = bool>`, so `Subset<u8, u8>` cannot be formed.
/// fn reject_invalid_pred(_s: Subset<u8, u8>) {}
/// ```
///
/// ```compile_fail,E0277
/// use core::cell::RefCell;
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::wire::single::Always;
/// use fy_refine_core::subset::Subset;
///
/// // `RefCell` does not implement `HasView` and cannot be used directly as a `Subset` carrier.
/// fn reject_refcell_subset(_s: Subset<Always<True>, RefCell<u8>>) {}
/// ```
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::wire::single::Always;
/// use fy_refine_core::subset::Subset;
///
/// // Exclusive mutable references `&mut T` do not implement `HasView` and are statically rejected.
/// fn reject_mut_ref_subset(_s: Subset<Always<True>, &mut u8>) {}
/// ```
///
/// ```compile_fail,E0277
/// use core::cell::RefCell;
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::wire::single::Always;
/// use fy_refine_core::subset::Subset;
///
/// // `&RefCell<u8>` still points to an interior-mutable container without `HasView` and is rejected.
/// fn reject_ref_refcell_subset(_s: Subset<Always<True>, &RefCell<u8>>) {}
/// ```
///
/// - Statically blocks implicit `CoerceUnsized` degradation and predicate covariance:
///
/// ```compile_fail,E0308
/// use fy_refine_core::func::len::IsNonEmpty;
/// use fy_refine_core::subset::Subset;
///
/// // Automatic `Unsize` is blocked: a refined fixed-size array ref cannot coerce to a refined slice ref.
/// fn reject_unsize(s: &Subset<IsNonEmpty, [u8; 4]>) -> &Subset<IsNonEmpty, [u8]> {
///     s
/// }
/// ```
///
/// ```compile_fail
/// use core::marker::PhantomData;
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::pred::AutoNot;
/// use fy_refine_core::subset::Subset;
///
/// struct ScopedPred<'a>(PhantomData<&'a str>);
/// impl AutoNot for ScopedPred<'_> {}
/// unsafe impl<'a, 'b> PureFunc<&'b u8> for ScopedPred<'a> {
///     type Output = bool;
///     fn call(_: &'b u8) -> bool { true }
/// }
///
/// // Predicate parameter `P` is strictly invariant: even though `'static` outlives `'a`, covariance across `P` is rejected.
/// fn reject_pred_variance<'a>(s: Subset<ScopedPred<'static>, u8>) -> Subset<ScopedPred<'a>, u8> {
///     s
/// }
/// ```
///
/// - Does not implement `Deref` or `DerefMut`, statically preventing unverified `Clone` from degrading to a bare `T`:
///
/// ```compile_fail,E0599
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::wire::single::Always;
/// use fy_refine_core::pure::view::HasView;
/// use fy_refine_core::subset::Subset;
///
/// #[derive(Clone)]
/// struct ImpureClone(u8);
/// unsafe impl HasView for ImpureClone {
///     type View = Self;
///     fn view(&self) -> &Self { self }
/// }
///
/// // Types without `PureClone` cannot clone `Subset`, nor silently degrade to bare `T` via `Deref`.
/// fn reject_impure_clone(s: Subset<Always<True>, ImpureClone>) {
///     let _ = s.clone();
/// }
/// ```
#[repr(transparent)]
pub struct Subset<P: PredOnView<T>, T: ?Sized + HasView> {
    /// Strictly invariant zero-sized truth promise marker witnessing that `inner.view()` satisfies `P`.
    promise: Invariant<P>,
    /// Zero-sized marker blocking implicit `Unsize` coercion while preserving covariance in `T` and auto-trait transparency.
    _no_unsize: PhantomData<fn() -> *const T>,
    /// Underlying carrier value constrained by the refinement predicate.
    inner: T,
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Subset<P, T> {
    /// Returns a zero-overhead reference to the canonical pure observation view `&Subset<P, T::View>` (stripping inner storage/indirection while preserving the outer refinement proof wrapper `P`).
    #[must_use]
    #[inline]
    pub fn as_view(&self) -> &Subset<P, T::View> {
        // SAFETY: `self` witnesses that `P` holds on `self.inner.view()`, and `Subset<P, T::View>` has the same transparent layout as `T::View`.
        unsafe { Subset::from_ref_unchecked(self.inner.view()) }
    }

    /// Returns a zero-overhead shared reference `&T` to the immediate inner carrier (for nested subsets, strips only the outermost [`Subset`]; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn as_inner(&self) -> &T {
        &self.inner
    }

    /// Returns an exclusive mutable reference `&mut T` to the immediate inner carrier (supports `T: ?Sized`).
    ///
    /// # Safety
    ///
    /// The caller must ensure that before the returned `&mut T` borrow ends (**including on `panic!` unwind paths**), the inner value's pure observation view still satisfies the current refinement predicate `P`.
    #[must_use]
    #[inline]
    pub const unsafe fn as_inner_mut(&mut self) -> &mut T {
        &mut self.inner
    }

    /// Consumes the outermost [`Subset`] wrapper at zero cost and returns the immediate inner value `T`.
    #[must_use]
    #[inline]
    pub const fn into_inner(self) -> T
    where
        T: Sized,
    {
        let this = ManuallyDrop::new(self);
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]` with no `Drop` impl, so `ManuallyDrop<Self>`
        // and `T` have identical layout; `this` suppresses double drop and `ptr::read` moves ownership bitwise.
        unsafe { core::ptr::read((&raw const this).cast::<T>()) }
    }

    /// Constructs a [`Subset<P, T>`] by value without runtime checks, given that `val.view()` satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(val.view()) == true` and continues to hold for the lifetime of the returned instance (absent mutation via [`Self::as_inner_mut`]).
    #[must_use]
    #[inline]
    pub const unsafe fn from_val_unchecked(val: T) -> Self
    where
        T: Sized,
    {
        Self {
            promise: PhantomData,
            _no_unsize: PhantomData,
            inner: val,
        }
    }

    /// Reinterprets `&T` as `&Subset<P, T>` at zero cost without runtime checks (supports `T: ?Sized`).
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(val.view()) == true` holds throughout the lifetime of the returned borrow.
    #[must_use]
    #[inline]
    pub const unsafe fn from_ref_unchecked(val: &T) -> &Self {
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]`, matching `T`'s address and wide-pointer metadata; the caller guarantees `P` holds for the borrow lifetime.
        unsafe { &*(core::ptr::from_ref(val) as *const Self) }
    }

    /// Reinterprets `&mut T` as `&mut Subset<P, T>` at zero cost without runtime checks (supports `T: ?Sized`).
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(val.view()) == true` holds throughout the lifetime of the returned exclusive borrow.
    #[must_use]
    #[inline]
    pub const unsafe fn from_mut_unchecked(val: &mut T) -> &mut Self {
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]`, matching `T`'s layout and wide-pointer metadata while preserving the exclusive lifetime.
        unsafe { &mut *(core::ptr::from_mut(val) as *mut Self) }
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView + HasBase> Subset<P, T> {
    /// Strips all outer [`Subset`] layers in one zero-cost step, returning a shared reference [`&T::Base`](HasBase::Base) to the root carrier (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn as_base(&self) -> &T::Base {
        <T as HasBase>::as_base(&self.inner)
    }

    /// Strips all outer [`Subset`] layers in one zero-cost step, returning an exclusive mutable reference [`&mut T::Base`](HasBase::Base) to the root carrier (supports `T: ?Sized`).
    ///
    /// # Safety
    ///
    /// The caller must ensure that before the returned `&mut T::Base` borrow ends (**including on `panic!` unwind paths**), the underlying value continues to satisfy **every outer [`Subset`] refinement predicate** via its pure observation view.
    #[must_use]
    #[inline]
    pub unsafe fn as_base_mut(&mut self) -> &mut T::Base {
        // SAFETY: The caller guarantees all outer `Subset` invariants hold before the borrow ends.
        unsafe { <T as HasBase>::as_base_mut(&mut self.inner) }
    }

    /// Consumes all outer [`Subset`] layers in one zero-cost step, returning the underlying root value [`T::Base`](HasBase::Base).
    #[must_use]
    #[inline]
    pub const fn into_base(self) -> T::Base
    where
        Self: Sized,
        T::Base: Sized,
    {
        let this = ManuallyDrop::new(self);
        // SAFETY: `HasBase` is sealed; `Subset<P, T>` and `T::Base` differ only by finitely many `#[repr(transparent)]`
        // `Subset` wrappers with no `Drop` impl, so layout, size, alignment, and ownership semantics are identical;
        // `ManuallyDrop` prevents double drop and `ptr::read` transfers unique ownership bitwise.
        unsafe { core::ptr::read((&raw const this).cast::<T::Base>()) }
    }
}

// SAFETY: `Subset<P, T>` adds no custom `Drop` logic and only zero-sized `PhantomData` markers, so drop behavior matches `T`.
unsafe impl<P: PredOnView<T>, T: ?Sized + HasView + PureDrop> PureDrop for Subset<P, T> {}

impl<P: PredOnView<T>, T: ?Sized + HasView + HasBase> sealed::Sealed for Subset<P, T> {
    type RawBase = T::Base;

    #[inline]
    fn raw_ptr_to_base(ptr: *const Self) -> *const Self::RawBase {
        <T as sealed::Sealed>::raw_ptr_to_base(ptr as *const T)
    }

    #[inline]
    fn raw_mut_ptr_to_base(ptr: *mut Self) -> *mut Self::RawBase {
        <T as sealed::Sealed>::raw_mut_ptr_to_base(ptr as *mut T)
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView + HasBase> HasBase for Subset<P, T> {
    type Base = T::Base;

    #[inline]
    fn as_base(&self) -> &T::Base {
        Subset::as_base(self)
    }

    #[inline]
    unsafe fn as_base_mut(&mut self) -> &mut T::Base {
        // SAFETY: Forwards the all-outer-invariants guarantee of `HasBase::as_base_mut`.
        unsafe { Subset::as_base_mut(self) }
    }

    #[inline]
    fn into_base(self) -> T::Base
    where
        Self: Sized,
        T::Base: Sized,
    {
        Subset::into_base(self)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn into_base_box(self: alloc::boxed::Box<Self>) -> alloc::boxed::Box<T::Base> {
        Subset::into_base_box(self)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn into_base_rc(self: alloc::rc::Rc<Self>) -> alloc::rc::Rc<T::Base> {
        Subset::into_base_rc(self)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn into_base_arc(self: alloc::sync::Arc<Self>) -> alloc::sync::Arc<T::Base> {
        Subset::into_base_arc(self)
    }
}

// SAFETY: On the storage-unwrapping axis, `Subset<P, T>` preserves the outer refinement proof wrapper `P`
// and reduces only the inner `T` to its idempotent pure observation view `T::View`;
// given `T::View: HasView<View = T::View>`, this is strictly idempotent, and because `Subset` is `#[repr(transparent)]`,
// the raw-byte slice-hashing flag is inherited directly from `T`.
unsafe impl<P: PredOnView<T>, T: ?Sized + HasView> HasView for Subset<P, T> {
    type View = Subset<P, T::View>;
    const HASH_SLICE_AS_RAW_BYTES: bool = T::HASH_SLICE_AS_RAW_BYTES;

    #[inline]
    fn view(&self) -> &Self::View {
        self.as_view()
    }
}

impl<P: PredOnView<T>, T: HasView + PureClone> Clone for Subset<P, T> {
    #[inline]
    fn clone(&self) -> Self {
        // SAFETY: `self.inner` satisfies `P`, and `T: PureClone` guarantees the clone has an identical pure observation view.
        unsafe { Self::from_val_unchecked(self.inner.clone()) }
    }
}

impl<P: PredOnView<T>, T: HasView + PureClone + Copy> Copy for Subset<P, T> {}

// SAFETY: `Subset::clone` delegates directly to `T::clone` (which satisfies `PureClone`), and zero-sized markers have no observable effect.
unsafe impl<P: PredOnView<T>, T: HasView + PureClone> PureClone for Subset<P, T> {}

impl<P: PredOnView<T>, T: ?Sized + HasView + AsRef<U>, U: ?Sized> AsRef<U> for Subset<P, T> {
    #[inline]
    fn as_ref(&self) -> &U {
        self.inner.as_ref()
    }
}

macro_rules! forward_fmt_traits {
    ($($Trait:ident),+ $(,)?) => {
        $(
            impl<P: PredOnView<T>, T: ?Sized + HasView + fmt::$Trait> fmt::$Trait for Subset<P, T> {
                #[inline]
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    fmt::$Trait::fmt(&self.inner, f)
                }
            }
        )+
    };
}

// `Subset<P, T>` is a caller-facing transparent holding wrapper (callers can already access `&T` via `as_inner()`),
// so `Debug`/`Display`/radix formatting traits are transparently forwarded for ergonomic diagnostics and assertions;
// the pure-observation firewall lives at `HasView::View` (where all `*View` `Debug` impls remain opaque),
// and `fmt::Pointer` is deliberately not forwarded to avoid exposing raw pointer addresses.
forward_fmt_traits!(
    Debug, Display, Binary, Octal, LowerHex, UpperHex, LowerExp, UpperExp
);

#[cfg(feature = "alloc")]
mod alloc_ptr;
pub mod cast;
mod check;
mod cmp;
pub mod exact;
pub mod float;
mod hash;
mod logic;
#[cfg(feature = "serde")]
mod serde;
mod slice;
mod variant;

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::format;
    use core::cell::Cell;
    use core::mem::{align_of, size_of};

    use crate::func::len::IsNonEmpty;
    use crate::func::logic::True;
    use crate::func::wire::single::Always;
    use crate::pure::func::PureFunc;
    use crate::pure::pred::AutoNot;
    use crate::pure::ty::{HasBase, IsBase, PureClone, PureDrop};
    use crate::pure::view::HasView;

    use super::Subset;

    type P1 = Always<True>;
    type P2 = Always<True>;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Num(u32);
    impl IsBase for Num {}
    // SAFETY: Immutable scalar wrapper; its own idempotent view.
    unsafe impl HasView for Num {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: No custom drop logic.
    unsafe impl PureDrop for Num {}
    // SAFETY: Bitwise equivalent copy.
    unsafe impl PureClone for Num {}

    // Domain carrier with partially interior-mutable fields: physically hides `cache` behind opaque `AccountView`, exposing only immutable `id`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Account {
        id: u64,
        cache: Cell<i64>,
    }
    #[repr(transparent)]
    struct AccountView(Account);
    impl core::fmt::Debug for AccountView {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("AccountView")
        }
    }
    impl AccountView {
        fn id(&self) -> u64 {
            self.0.id
        }
    }
    impl IsBase for Account {}
    impl IsBase for AccountView {}
    // SAFETY: `AccountView` exposes only immutable field `id`, physically shielding `Cell` cache.
    unsafe impl HasView for AccountView {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Transparently reinterprets as the idempotent view `AccountView` that shields interior-mutable fields.
    unsafe impl HasView for Account {
        type View = AccountView;
        fn view(&self) -> &AccountView {
            // SAFETY: `AccountView` is `#[repr(transparent)]`.
            unsafe { &*(core::ptr::from_ref(self).cast::<AccountView>()) }
        }
    }
    // SAFETY: Contains only scalar and `Cell<i64>` fields with no custom `Drop`; drop always terminates without side effects.
    unsafe impl PureDrop for Account {}
    // SAFETY: Derived `Clone` always terminates and preserves `AccountView::id()`.
    unsafe impl PureClone for Account {}

    struct IdNonZero;
    impl AutoNot for IdNonZero {}
    // SAFETY: Reads only the immutable `AccountView::id()` field and cannot physically access `cache`.
    unsafe impl<'a> PureFunc<&'a AccountView> for IdNonZero {
        type Output = bool;
        fn call(v: &'a AccountView) -> bool {
            v.id() != 0
        }
    }

    #[derive(Debug)]
    struct DropTracker<'a>(&'a Cell<usize>, u32);
    impl Drop for DropTracker<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get().saturating_add(1));
        }
    }
    #[repr(transparent)]
    #[derive(Debug)]
    struct DropTrackerView<'a>(DropTracker<'a>);
    impl IsBase for DropTracker<'_> {}
    impl IsBase for DropTrackerView<'_> {}
    // SAFETY: `DropTrackerView` does not expose the inner `Cell` pointer and serves only as an opaque view.
    unsafe impl HasView for DropTrackerView<'_> {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Transparently maps to `DropTrackerView`, shielding the mutable counter.
    unsafe impl<'a> HasView for DropTracker<'a> {
        type View = DropTrackerView<'a>;
        fn view(&self) -> &DropTrackerView<'a> {
            // SAFETY: `DropTrackerView` is `#[repr(transparent)]`.
            unsafe { &*(core::ptr::from_ref(self).cast::<DropTrackerView<'a>>()) }
        }
    }

    // Verify lifetime covariance in `T` (e.g., `&'static str` narrows naturally to `&'a str`).
    const fn _covariant_in_carrier<'a>(
        s: &'a Subset<IsNonEmpty, &'static str>,
    ) -> &'a Subset<IsNonEmpty, &'a str> {
        s
    }

    const CONST_BASE: Num = {
        // SAFETY: `P1` is always true.
        let s1: Subset<P1, Num> = unsafe { Subset::from_val_unchecked(Num(42)) };
        // SAFETY: `P2` is always true.
        let s2: Subset<P2, Subset<P1, Num>> = unsafe { Subset::from_val_unchecked(s1) };
        s2.into_base()
    };

    #[test]
    fn transparent_layout_and_fat_pointers() {
        assert_eq!(CONST_BASE, Num(42));
        assert_eq!(size_of::<Subset<P1, u8>>(), size_of::<u8>());
        assert_eq!(align_of::<Subset<P1, u64>>(), align_of::<u64>());
        assert_eq!(size_of::<&Subset<IsNonEmpty, str>>(), size_of::<&str>());
        assert_eq!(
            size_of::<&Subset<IsNonEmpty, [Cell<u16>]>>(),
            size_of::<&[Cell<u16>]>()
        );
    }

    #[test]
    fn partial_interior_mutability_via_opaque_views_works() {
        // 1. Partially mutable `Account`: `AccountView` shields `cache`, so mutating `cache` preserves `IdNonZero`.
        let acc = Account {
            id: 1001,
            cache: Cell::new(0),
        };
        let sub_acc: Subset<IdNonZero, Account> = Subset::try_from_val(acc).expect("id != 0");
        sub_acc.as_inner().cache.set(888);

        let cloned_acc = sub_acc.clone();
        assert_eq!(cloned_acc.as_base().id, 1001);
        assert_eq!(cloned_acc.as_base().cache.get(), 888);

        // 2. Unsized slice of interior-mutable elements `&[Cell<u8>]`: `SliceView` hides element access and exposes only stable `len`/`is_empty`.
        let cells = [Cell::new(1_u8), Cell::new(2_u8)];
        let sub_slice: &Subset<IsNonEmpty, [Cell<u8>]> =
            Subset::try_from_ref(cells.as_slice()).expect("non-empty");
        sub_slice.as_base()[0].set(42);
        assert_eq!(sub_slice.as_base().len(), 2);
        assert_eq!(sub_slice.as_base()[0].get(), 42);
    }

    #[test]
    fn nested_unwrapping_copy_and_drop_once() {
        // SAFETY: `P1` is always true.
        let s1: Subset<P1, Num> = unsafe { Subset::from_val_unchecked(Num(7)) };
        // SAFETY: `P2` is always true.
        let mut s2: Subset<P2, Subset<P1, Num>> = unsafe { Subset::from_val_unchecked(s1) };

        let copied = s2;
        assert_eq!(*copied.as_base(), Num(7));
        assert_eq!(
            *<Subset<P2, Subset<P1, Num>> as HasBase>::as_base(&s2),
            Num(7)
        );

        // SAFETY: `P1`/`P2` are always true.
        let inner_mut = unsafe { s2.as_inner_mut() };
        // SAFETY: `P1` is always true.
        let raw_mut = unsafe { inner_mut.as_inner_mut() };
        raw_mut.0 = 9;
        // SAFETY: `P1`/`P2` are always true; verifies one-step `as_base_mut` and `as_view`.
        unsafe { s2.as_base_mut() }.0 = 11;
        assert_eq!(s2.as_view().as_base(), &Num(11));
        assert_eq!(s2.into_inner().into_inner(), Num(11));

        let drops = Cell::new(0);
        {
            // SAFETY: `P1` is always true.
            let d1: Subset<P1, DropTracker<'_>> =
                unsafe { Subset::from_val_unchecked(DropTracker(&drops, 99)) };
            // SAFETY: `P2` is always true.
            let d2: Subset<P2, Subset<P1, DropTracker<'_>>> =
                unsafe { Subset::from_val_unchecked(d1) };
            let raw = d2.into_base();
            assert_eq!(raw.1, 99);
            assert_eq!(drops.get(), 0);
        }
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn dst_ref_as_ref_and_fmt_forwarding() {
        let s1: &Subset<IsNonEmpty, str> = Subset::try_from_ref("fy-refine").expect("non-empty");
        let s2: &Subset<P2, Subset<IsNonEmpty, str>> = Subset::try_from_ref(s1).expect("always ok");
        assert_eq!(s2.as_base(), "fy-refine");

        let as_str: &str = s2.as_ref();
        let as_bytes: &[u8] = s2.as_ref();
        assert_eq!(as_str, "fy-refine");
        assert_eq!(as_bytes, b"fy-refine");
        assert_eq!(s2.as_view().as_base(), "fy-refine");
        assert_eq!(format!("{s2:?}"), "\"fy-refine\"");

        // One-step `as_base_mut` on unsized `&mut Subset<P, Subset<Q, [u8]>>`.
        let mut buf = [1_u8, 2_u8];
        let sub_buf1: &mut Subset<IsNonEmpty, [u8]> =
            Subset::try_from_mut(buf.as_mut_slice()).expect("non-empty");
        let sub_buf2: &mut Subset<P2, Subset<IsNonEmpty, [u8]>> =
            Subset::try_from_mut(sub_buf1).expect("always ok");
        // SAFETY: Only mutating element bytes in place; slice length is unchanged, so both `IsNonEmpty` and `P2` remain satisfied.
        let raw_buf = unsafe { sub_buf2.as_base_mut() };
        raw_buf[0] = 9;
        assert_eq!((*sub_buf2).as_base(), &[9_u8, 2_u8][..]);
    }
}
