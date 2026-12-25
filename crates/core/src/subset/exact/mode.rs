//! Three-state ownership mode protocol ([`OwnershipMode`], [`WrapSubset`]) and mode markers ([`Val`], [`Ref`], [`Mut`]).
//!
//! Splits "holding the inner carrier ([`OwnershipMode`])" from "wrapping into the target subset ([`WrapSubset`])" into two sealed traits,
//! avoiding polluting GATs with unnecessary `P: 'static` or `T: PureDrop` bounds.

use core::marker::PhantomData;

use crate::pure::pred::PredOnView;
use crate::pure::view::HasView;
use crate::subset::Subset;

pub(crate) mod sealed {
    use crate::pure::view::HasView;

    pub trait ModeSealed<T: ?Sized + HasView> {}
}

/// By-value ownership mode marker: `Inner = T`, wrapped result `Subset = Subset<P, T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Val;

/// Shared-reference ownership mode marker: `Inner = &'a T`, wrapped result `Subset = &'a Subset<P, T>` (natively supports `T: ?Sized`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ref<'a>(PhantomData<&'a ()>);

/// Exclusive mutable-reference ownership mode marker: `Inner = &'a mut T`, wrapped result `Subset = &'a mut Subset<P, T>` (natively supports `T: ?Sized`).
#[derive(Debug)]
pub struct Mut<'a>(PhantomData<&'a ()>);

impl<T: HasView> sealed::ModeSealed<T> for Val {}
impl<T: ?Sized + HasView> sealed::ModeSealed<T> for Ref<'_> {}
impl<T: ?Sized + HasView> sealed::ModeSealed<T> for Mut<'_> {}

/// Three-state ownership mode protocol (sealed): describes the inner carrier held inside a proof handle and how to borrow it read-only.
///
/// Downstream crates cannot forge a `Val` `OwnershipMode` implementation for a local `?Sized` type:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::view::HasView;
/// use fy_refine_core::subset::exact::{OwnershipMode, Val};
///
/// #[repr(transparent)]
/// struct LocalDst([u8]);
/// unsafe impl HasView for LocalDst {
///     type View = Self;
///     fn view(&self) -> &Self { self }
/// }
///
/// unsafe impl OwnershipMode<LocalDst> for Val {
///     type Inner = ();
///     fn borrow_inner(_: &()) -> &LocalDst { loop {} }
/// }
/// ```
///
/// # Safety
///
/// Implementors must guarantee that [`Self::borrow_inner`] always terminates without side effects and returns `&T` pointing to the same underlying instance as [`Self::Inner`].
pub unsafe trait OwnershipMode<T: ?Sized + HasView>: sealed::ModeSealed<T> {
    /// Unwrapped inner carrier type held in the handle (`T`, `&'a T`, or `&'a mut T`).
    type Inner;

    /// Borrows `&T` read-only from the held inner carrier.
    fn borrow_inner(inner: &Self::Inner) -> &T;
}

/// Subset wrapping protocol (sealed): wraps `inner` into the mode-appropriate [`Subset`] at zero cost once predicate `P` is proven.
///
/// # Safety
///
/// Implementors must guarantee that [`Self::wrap_subset`] preserves the logical value and lifetime of the underlying instance and is only called when `P` holds.
pub unsafe trait WrapSubset<P: PredOnView<T>, T: ?Sized + HasView>:
    OwnershipMode<T>
{
    /// Wrapped subset type (`Subset<P, T>`, `&'a Subset<P, T>`, or `&'a mut Subset<P, T>`).
    type Subset;

    /// Wraps the inner carrier into the mode-appropriate [`Subset`] at zero cost given that `P` holds.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `Self::borrow_inner(&inner).view()` continues to satisfy `P` for the lifetime of the returned value.
    unsafe fn wrap_subset(inner: Self::Inner) -> Self::Subset;
}

// SAFETY: `Val` holds `T` directly by value; `borrow_inner` is a zero-cost identity borrow.
unsafe impl<T: HasView> OwnershipMode<T> for Val {
    type Inner = T;

    #[inline]
    fn borrow_inner(inner: &T) -> &T {
        inner
    }
}

// SAFETY: Delegates to `Subset::from_val_unchecked` for zero-cost transparent wrapping.
unsafe impl<P: PredOnView<T>, T: HasView> WrapSubset<P, T> for Val {
    type Subset = Subset<P, T>;

    #[inline]
    unsafe fn wrap_subset(inner: T) -> Subset<P, T> {
        // SAFETY: Caller guarantees `inner.view()` satisfies `P`.
        unsafe { Subset::from_val_unchecked(inner) }
    }
}

// SAFETY: `Ref<'a>` holds `&'a T`; `borrow_inner` simply reborrows.
unsafe impl<'a, T: ?Sized + HasView + 'a> OwnershipMode<T> for Ref<'a> {
    type Inner = &'a T;

    #[inline]
    fn borrow_inner<'r>(inner: &'r &'a T) -> &'r T {
        inner
    }
}

// SAFETY: Delegates to `Subset::from_ref_unchecked` for zero-cost transparent reference reinterpretation preserving `'a`.
unsafe impl<'a, P: PredOnView<T> + 'a, T: ?Sized + HasView + 'a> WrapSubset<P, T> for Ref<'a> {
    type Subset = &'a Subset<P, T>;

    #[inline]
    unsafe fn wrap_subset(inner: &'a T) -> &'a Subset<P, T> {
        // SAFETY: Caller guarantees `inner.view()` satisfies `P` for `'a`.
        unsafe { Subset::from_ref_unchecked(inner) }
    }
}

// SAFETY: `Mut<'a>` holds `&'a mut T`; `borrow_inner` borrows it read-only.
unsafe impl<'a, T: ?Sized + HasView + 'a> OwnershipMode<T> for Mut<'a> {
    type Inner = &'a mut T;

    #[inline]
    fn borrow_inner<'r>(inner: &'r &'a mut T) -> &'r T {
        inner
    }
}

// SAFETY: Delegates to `Subset::from_mut_unchecked` for zero-cost exclusive reference reinterpretation preserving `'a`.
unsafe impl<'a, P: PredOnView<T> + 'a, T: ?Sized + HasView + 'a> WrapSubset<P, T> for Mut<'a> {
    type Subset = &'a mut Subset<P, T>;

    #[inline]
    unsafe fn wrap_subset(inner: &'a mut T) -> &'a mut Subset<P, T> {
        // SAFETY: Caller guarantees `inner.view()` satisfies `P`, and the exclusive borrow prevents external mutation.
        unsafe { Subset::from_mut_unchecked(inner) }
    }
}
