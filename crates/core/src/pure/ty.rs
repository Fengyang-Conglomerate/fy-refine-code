//! Base carrier identity, multi-layer proof peeling, and operational purity contracts: defines the unrefined root base carrier marker [`IsBase`] (safe), the sealed multi-layer proof-peeling protocol [`HasBase`],
//! and on-demand operational purity contracts [`PureDrop`], [`PureClone`], [`PureBorrow`], and `PureToOwned` (`unsafe`, available with the `alloc` feature).
//!
//! # Layering & On-Demand Adoption Principles
//!
//! - **[`IsBase`] (safe, zero purity threshold)**: merely declares that a type is not a [`Subset`](crate::subset::Subset) wrapper and is a root base carrier at the bottom of the peeling axis,
//!   automatically deriving [`HasBase<Base = Self>`]; imposes no restrictions on interior mutability or drop side effects;
//! - **[`HasBase`] (sealed)**: uniformly covers all [`IsBase`] root types and arbitrarily nested [`Subset`](crate::subset::Subset) layers, providing zero-cost one-step peeling via [`HasBase::as_base`] and [`HasBase::into_base`];
//! - **[`PureDrop`] (`unsafe`, on-demand)**: required only when combinators (such as `Discard`, `ByRef`, or by-value [`Proj`](crate::func::proj::Proj)) drop owned values during evaluation, preventing `Drop::drop` from panicking, looping infinitely, or performing external side effects;
//! - **[`PureClone`] (`unsafe`, on-demand, extends [`PureDrop`])**: required only when calling [`Clone::clone`] on [`Subset<P, T>`](crate::subset::Subset) or duplicating forked inputs via `Dup` / `Cloned`,
//!   guaranteeing that the cloned copy evaluates identically to the original under all valid pure observations and [`PureFunc`](crate::pure::func::PureFunc), while [`PureDrop`] ensures [`Clone::clone_from`] drops old values purely as well;
//! - **[`PureBorrow`] (`unsafe`, on-demand)**: certifies the purity and equality/order/hash consistency of standard library [`core::borrow::Borrow<Borrowed>`], enabling safe zero-allocation heterogeneous lookups on `BTreeSetView`, `BTreeMapView`, `HashSetView`, and `HashMapView` and driving [`HasView`](crate::pure::view::HasView) and [`PureBorrow<B>`] for generic `alloc::borrow::Cow<'_, B>`, statically rejecting malicious `Borrow` implementations;
//! - **`PureToOwned` (`unsafe`, available with the `alloc` feature)**: certifies the purity of `alloc::borrow::ToOwned` with supertrait bounds `Self::Owned: PureDrop + PureBorrow<Self> + HasView<View = Self::View>`, uniformly driving [`PureClone`] for generic `alloc::borrow::Cow<'_, B>`.

/// Marker trait for unrefined root base carriers that are not [`Subset`](crate::subset::Subset) wrappers (no `unsafe` required).
///
/// Types implementing this trait automatically receive [`HasBase<Base = Self>`] via a blanket impl, allowing arbitrarily nested `Subset<..., Self>`
/// to peel back to `Self` in one step via [`Subset::as_base`](crate::subset::Subset::as_base) and [`Subset::into_base`](crate::subset::Subset::into_base).
/// Rust's orphan rules also prevent external crates from implementing this trait for [`Subset`](crate::subset::Subset).
pub trait IsBase {}

pub(crate) mod sealed {
    //! Internal sealing protocol for [`super::HasBase`].

    /// Sealed supertrait restricting [`super::HasBase`] to the root-type blanket impl in this module and the recursive `Subset` impl,
    /// while providing internal raw-pointer peeling hooks for zero-copy casts (supporting `?Sized`).
    pub trait Sealed {
        /// Bottom-most root type after peeling all outer `Subset` wrappers (identical to [`super::HasBase::Base`]).
        type RawBase: ?Sized;

        /// Reinterprets an immutable raw pointer across finitely many transparent `Subset` shells to the root type (preserving address, provenance, and fat-pointer metadata).
        fn raw_ptr_to_base(ptr: *const Self) -> *const Self::RawBase;

        /// Reinterprets a mutable raw pointer across finitely many transparent `Subset` shells to the root type (preserving address, provenance, and fat-pointer metadata).
        fn raw_mut_ptr_to_base(ptr: *mut Self) -> *mut Self::RawBase;
    }
}

/// Multi-layer proof-peeling protocol: automatically covers all [`IsBase`] root types and arbitrarily nested [`Subset`](crate::subset::Subset) wrappers.
///
/// Sealed inside the crate; external crates cannot implement it directly (implement the safe [`IsBase`] marker for custom types instead):
///
/// ```compile_fail,E0277
/// #[cfg(feature = "alloc")]
/// extern crate alloc;
/// use fy_refine_core::pure::ty::{HasBase, IsBase};
///
/// struct Root;
/// struct Fake;
/// impl IsBase for Root {}
///
/// // External types cannot bypass IsBase to implement the sealed HasBase directly (preventing forging a Base with a different memory layout).
/// impl HasBase for Fake {
///     type Base = Root;
///     fn as_base(&self) -> &Root { &Root }
///     unsafe fn as_base_mut(&mut self) -> &mut Root { unreachable!() }
///     fn into_base(self) -> Root { Root }
///     #[cfg(feature = "alloc")]
///     fn into_base_box(self: alloc::boxed::Box<Self>) -> alloc::boxed::Box<Root> { unreachable!() }
///     #[cfg(feature = "alloc")]
///     fn into_base_rc(self: alloc::rc::Rc<Self>) -> alloc::rc::Rc<Root> { unreachable!() }
///     #[cfg(feature = "alloc")]
///     fn into_base_arc(self: alloc::sync::Arc<Self>) -> alloc::sync::Arc<Root> { unreachable!() }
/// }
/// ```
pub trait HasBase: sealed::Sealed<RawBase = Self::Base> {
    /// Bottom-most non-[`Subset`](crate::subset::Subset) root base carrier obtained after peeling all outer [`Subset`](crate::subset::Subset) shells (always `Self` for root types).
    type Base: ?Sized + IsBase + HasBase<Base = Self::Base>;

    /// Obtains a shared reference to the root base carrier at zero cost (supports `?Sized`).
    #[must_use]
    fn as_base(&self) -> &Self::Base;

    /// Obtains an exclusive mutable reference to the root base carrier at zero cost (supports `?Sized`).
    ///
    /// # Safety
    ///
    /// If `Self` wraps any outer [`Subset`](crate::subset::Subset) refinement shells, the caller must guarantee that before the returned `&mut Self::Base`
    /// borrow ends (**including on panic unwind paths**), the underlying value continuously satisfies **all outer refinement predicates** through its canonical pure view.
    #[must_use]
    unsafe fn as_base_mut(&mut self) -> &mut Self::Base;

    /// Consumes all outer [`Subset`](crate::subset::Subset) wrappers at zero cost and returns the root base carrier by value.
    #[must_use]
    fn into_base(self) -> Self::Base
    where
        Self: Sized,
        Self::Base: Sized;

    /// Consumes all outer [`Subset`](crate::subset::Subset) wrappers without copying, converting `Box<Self>` into `Box<Self::Base>` (supports `?Sized`).
    #[cfg(feature = "alloc")]
    #[must_use]
    fn into_base_box(self: alloc::boxed::Box<Self>) -> alloc::boxed::Box<Self::Base>;

    /// Consumes all outer [`Subset`](crate::subset::Subset) wrappers without copying, converting `Rc<Self>` into `Rc<Self::Base>` (supports `?Sized`).
    #[cfg(feature = "alloc")]
    #[must_use]
    fn into_base_rc(self: alloc::rc::Rc<Self>) -> alloc::rc::Rc<Self::Base>;

    /// Consumes all outer [`Subset`](crate::subset::Subset) wrappers without copying, converting `Arc<Self>` into `Arc<Self::Base>` (supports `?Sized`).
    #[cfg(feature = "alloc")]
    #[must_use]
    fn into_base_arc(self: alloc::sync::Arc<Self>) -> alloc::sync::Arc<Self::Base>;
}

impl<B: ?Sized + IsBase> sealed::Sealed for B {
    type RawBase = B;

    #[inline]
    fn raw_ptr_to_base(ptr: *const Self) -> *const Self::RawBase {
        ptr
    }

    #[inline]
    fn raw_mut_ptr_to_base(ptr: *mut Self) -> *mut Self::RawBase {
        ptr
    }
}

impl<B: ?Sized + IsBase> HasBase for B {
    type Base = B;

    #[inline]
    fn as_base(&self) -> &B {
        self
    }

    #[inline]
    unsafe fn as_base_mut(&mut self) -> &mut B {
        self
    }

    #[inline]
    fn into_base(self) -> B
    where
        Self: Sized,
    {
        self
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn into_base_box(self: alloc::boxed::Box<Self>) -> alloc::boxed::Box<B> {
        self
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn into_base_rc(self: alloc::rc::Rc<Self>) -> alloc::rc::Rc<B> {
        self
    }

    #[cfg(feature = "alloc")]
    #[inline]
    fn into_base_arc(self: alloc::sync::Arc<Self>) -> alloc::sync::Arc<B> {
        self
    }
}

/// Destructor purity contract: guarantees that dropping a value and all of its recursive fields is total, panic-free, and free of externally observable side effects.
///
/// # Safety
///
/// Implementors must guarantee that dropping `Self` (including all recursively contained fields):
///
/// 1. **Total and panic-free**: completes normally in finite steps, never panicking, aborting, or looping infinitely;
/// 2. **No externally observable side effects**: does not modify global or thread-local state, perform external I/O, or mutate the stable portion of other live objects through retained shared handles
///    (excluding low-level resource reclamation such as freeing heap memory or decrementing `Rc` / `Arc` reference counts).
pub unsafe trait PureDrop {}

/// Faithful cloning contract (extends [`PureDrop`]): guarantees that both [`Clone::clone`] and [`Clone::clone_from`] are total and free of externally observable side effects
/// (including dropping the old value in `clone_from`), and that the cloned copy evaluates identically to the source under all valid pure observations and pure functions.
///
/// [`Subset<P, T>`](crate::subset::Subset) implements [`Clone`] only when `T: PureClone` (and never implements `Deref`), statically rejecting unfaithful, potentially panicking, or impure-drop clones
/// (for instance, [`RefCell<T>`](core::cell::RefCell) panics on `clone` if an active `borrow_mut` exists, so it does not implement this contract):
///
/// ```compile_fail,E0277
/// use core::cell::RefCell;
/// use fy_refine_core::pure::ty::PureClone;
///
/// fn require_pure_clone<T: PureClone>() {}
/// // RefCell::clone panics if an active mutable borrow exists; statically excluded from PureClone.
/// require_pure_clone::<RefCell<u8>>();
/// ```
///
/// # Safety
///
/// Implementors must guarantee for both `<Self as Clone>::clone(&self)` and `<Self as Clone>::clone_from(&mut self, source)`:
///
/// 1. **Total and panic-free**: returns normally in finite steps without panicking or looping infinitely (excluding low-level runtime aborts such as OOM or reference-count overflow);
/// 2. **No externally observable side effects**: does not modify global or thread-local state or perform external I/O (excluding low-level resource management such as heap allocation/reuse or reference-count updates; via [`PureDrop`], dropping old values must also be side-effect-free);
/// 3. **Pure-observation fidelity (stable-portion equivalence)**: the copy returned by `clone` (and `*self` after `clone_from`) preserves the canonical view and stable portion of the source—for every valid
///    [`PureFunc`](crate::pure::func::PureFunc), evaluation on the copy (or its view/borrow) and on the source (or its view/borrow) must yield identical results.
///    (Note: opaque interior-mutable auxiliary slots that do not implement [`HasView`](crate::pure::view::HasView), such as `Cell<T: Copy + PureDrop>` / `OnceCell<T>` / `OnceLock<T>`,
///    may implement this contract when satisfying 1–2 so that `Subset<P, T>` containing `#[refine(opaque)]` cache fields can derive `Clone`;
///    the shared-reference cloning operator [`Cloned`](crate::func::wire::single::Cloned) additionally requires `HasView<View = Self>`, preventing `PureFunc<&T>` from reading those slots through shared references.)
pub unsafe trait PureClone: Clone + PureDrop {}

/// Pure borrowing consistency contract: certifies that [`core::borrow::Borrow<Borrowed>`] is total, side-effect-free, and strictly consistent in equality, ordering, and hashing semantics.
///
/// Heterogeneous lookup methods on ordered and hashed container pure views (`BTreeSetView`, `BTreeMapView`, `HashSetView`, `HashMapView`) require `PureBorrow<Q>`,
/// statically blocking uncertified or potentially panicking standard [`Borrow`](core::borrow::Borrow) implementations:
///
/// ```compile_fail,E0277
/// use core::borrow::Borrow;
/// use fy_refine_core::pure::ty::PureBorrow;
///
/// struct BadBorrow(u8);
/// impl Borrow<u8> for BadBorrow {
///     fn borrow(&self) -> &u8 {
///         panic!("impure borrow")
///     }
/// }
///
/// fn require_pure_borrow<T: PureBorrow<u8>>() {}
/// // Implementing standard Borrow<u8> alone without signing PureBorrow<u8> is rejected at compile time.
/// require_pure_borrow::<BadBorrow>();
/// ```
///
/// # Safety
///
/// Implementors must guarantee that `<Self as Borrow<Borrowed>>::borrow(&self)`:
///
/// 1. **Total and side-effect-free**: returns in finite steps without panicking, looping infinitely, modifying global/thread-local state, or reading non-exclusive mutable data sources;
/// 2. **Equality, ordering, and hash consistency**: whenever `Self` and `Borrowed` implement `Eq` / `Ord` / `Hash` or [`PureEq`](crate::pure::cmp::PureEq) /
///    [`PureOrd`](crate::pure::cmp::PureOrd) / [`PureHash`](crate::pure::hash::PureHash), the borrowed `&Borrowed`
///    and `&Self` must exhibit strictly consistent equality, total ordering, and hash call sequences;
/// 3. **Canonical view compatibility**: if both implement [`HasView`](crate::pure::view::HasView), `self.borrow().view()` must reflect the exact same logical content as `self.view()`.
pub unsafe trait PureBorrow<Borrowed: ?Sized>: core::borrow::Borrow<Borrowed> {}

// SAFETY: Standard reflexive `Borrow<T> for T` directly returns `self`; total, side-effect-free, and semantically identical.
unsafe impl<T: ?Sized> PureBorrow<T> for T {}

/// Pure owned-conversion contract (`alloc` feature): certifies that [`alloc::borrow::ToOwned`] is total, side-effect-free, and reduces both borrowed `Self` and owned `Self::Owned`
/// to the exact same idempotent canonical pure view [`HasView::View`](crate::pure::view::HasView::View).
///
/// This contract uniformly drives [`PureClone`] for generic [`alloc::borrow::Cow<'_, B>`] (whereas `Cow`'s [`HasView`](crate::pure::view::HasView) and [`PureBorrow<B>`]
/// require only the lighter `B::Owned: PureBorrow<B>`, preserving read-only metadata views for non-pure-clone slices such as `Cow<'_, [RefCell<u8>]>`),
/// and provides a blanket implementation for all sized `T: PureClone + HasView` (reusing standard `ToOwned<Owned = T>`),
/// allowing custom borrowed/owned pairs (e.g., `MyStr` / `MyString`) to integrate seamlessly with `Cow`.
///
/// # Safety
///
/// Implementors must guarantee for `<Self as ToOwned>::to_owned(&self)`, `<Self as ToOwned>::clone_into(&self, target)`, and `Self::Owned::borrow(&owned)`:
///
/// 1. **Total and side-effect-free**: returns normally in finite steps without panicking or looping infinitely (excluding low-level runtime aborts like OOM), and without modifying global or thread-local state;
/// 2. **Strict view fidelity**: `self.to_owned().view()` (and `target.view()` after `self.clone_into(target)`) yields strictly identical results to `self.view()` under all valid pure observations and [`PureFunc`](crate::pure::func::PureFunc);
/// 3. **Bidirectional borrow consistency**: `Self::Owned`'s [`Borrow`](core::borrow::Borrow) for `Self` satisfies [`PureBorrow`] (panic-free, side-effect-free, and equality/order/hash consistent with `Self`).
#[cfg(feature = "alloc")]
pub unsafe trait PureToOwned:
    alloc::borrow::ToOwned<
        Owned: PureDrop + PureBorrow<Self> + crate::pure::view::HasView<View = Self::View>,
    > + crate::pure::view::HasView
{
}

// SAFETY: Standard blanket `impl<T: Clone> ToOwned for T { type Owned = T; }` delegates directly to `T::clone`;
// when `T: PureClone + HasView`, it is total, side-effect-free, view-preserving, and reflexively consistent with `Borrow<T> for T`.
#[cfg(feature = "alloc")]
unsafe impl<T: PureClone + crate::pure::view::HasView> PureToOwned for T {}

macro_rules! impl_pure_leaves {
    ($($Ty:ty),+ $(,)?) => {
        $(
            impl $crate::pure::ty::IsBase for $Ty {}

            // SAFETY: No custom side-effecting destructor (either a trivial value type or only reclaims its own buffer memory); drop is total and side-effect-free.
            unsafe impl $crate::pure::ty::PureDrop for $Ty {}

            // SAFETY: Contains no `UnsafeCell`; `Clone::clone` copies the value or allocates a fresh buffer copying all bytes/scalars; total, side-effect-free, and observationally faithful.
            unsafe impl $crate::pure::ty::PureClone for $Ty {}
        )+
    };
}

macro_rules! impl_drop_only_unsized_leaves {
    ($($Ty:ty),+ $(,)?) => {
        $(
            impl $crate::pure::ty::IsBase for $Ty {}

            // SAFETY: Unsized slice wrapper with no custom drop logic; dropping is a no-op.
            unsafe impl $crate::pure::ty::PureDrop for $Ty {}
        )+
    };
}

macro_rules! impl_unsized_drop_wrappers {
    ($($Wrap:ident),+ $(,)?) => {
        $(
            impl<T: ?Sized> $crate::pure::ty::IsBase for $Wrap<T> {}
            // SAFETY: Dropping by value holds exclusive ownership (or decrements a shared refcount), dropping only inner `T: ?Sized + PureDrop` and the control block with no externally observable side effects.
            unsafe impl<T: ?Sized + $crate::pure::ty::PureDrop> $crate::pure::ty::PureDrop for $Wrap<T> {}
        )+
    };
}

macro_rules! impl_pure_single_wrappers {
    ($($Wrap:ident),+ $(,)?) => {
        $(
            impl<T> $crate::pure::ty::IsBase for $Wrap<T> {}

            // SAFETY: No extra side-effecting drop logic; drops inner `T: PureDrop` values in field/element order.
            unsafe impl<T: $crate::pure::ty::PureDrop> $crate::pure::ty::PureDrop for $Wrap<T> {}

            // SAFETY: Standard `Clone` delegates field-by-field and variant-by-variant to `T::clone`; when `T: PureClone`, it is total, side-effect-free, and preserves the canonical pure view.
            unsafe impl<T: $crate::pure::ty::PureClone> $crate::pure::ty::PureClone for $Wrap<T> {}
        )+
    };
}

#[cfg(feature = "alloc")]
mod for_alloc;
mod for_builtin;
mod for_core;
#[cfg(feature = "std")]
mod for_std;
