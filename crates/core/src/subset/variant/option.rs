//! Proof-preserving destructuring and zero-cost lifting for `Option<T>` refinement subsets.

use crate::func::branch::{IsNone, IsNoneOr, IsSome, IsSomeAnd};
use crate::pure::pred::PredOnView;
use crate::pure::view::HasView;
use crate::subset::Subset;

impl<T> Subset<IsNone, Option<T>> {
    /// Unchecked lifting: constructs a statically proven `None` `Subset<IsNone, Option<T>>` at zero cost.
    #[must_use]
    #[inline]
    pub const fn from_none() -> Self {
        // SAFETY: `None` always satisfies `IsNone`.
        unsafe { Self::from_val_unchecked(None) }
    }
}

impl<T> Subset<IsSome, Option<T>> {
    /// Unchecked lifting: wraps any `val: T` into `Subset<IsSome, Option<T>>` at zero cost.
    #[must_use]
    #[inline]
    pub const fn from_some(val: T) -> Self {
        // SAFETY: `Some(val)` always satisfies `IsSome`.
        unsafe { Self::from_val_unchecked(Some(val)) }
    }

    /// Branchless consuming unwrap: extracts the statically guaranteed inner value `T`.
    #[must_use]
    #[inline]
    pub fn into_some(self) -> T {
        let Some(v) = self.into_inner() else {
            debug_assert!(
                false,
                "Subset<IsSome, Option<T>> unexpectedly contained None"
            );
            // SAFETY: `Subset<IsSome, Option<T>>` statically witnesses that the inner value is `Some`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        v
    }

    /// Branchless shared borrow of the inner payload `&T`.
    #[must_use]
    #[inline]
    pub const fn as_some(&self) -> &T {
        let Some(v) = self.as_inner() else {
            debug_assert!(
                false,
                "Subset<IsSome, Option<T>> unexpectedly contained None"
            );
            // SAFETY: `Subset<IsSome, Option<T>>` statically witnesses that the inner value is `Some`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        v
    }

    /// Branchless exclusive mutable borrow of the inner payload `&mut T` (mutating the payload cannot change the `Option` discriminant, preserving `IsSome`).
    #[must_use]
    #[inline]
    pub const fn as_some_mut(&mut self) -> &mut T {
        // SAFETY: Only borrowing the `Some` payload; the outer variant cannot be overwritten with `None`, so `IsSome` always holds.
        let Some(v) = (unsafe { self.as_inner_mut() }) else {
            debug_assert!(
                false,
                "Subset<IsSome, Option<T>> unexpectedly contained None"
            );
            // SAFETY: `Subset<IsSome, Option<T>>` statically witnesses that the inner value is `Some`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        v
    }
}

impl<P, T> Subset<IsSomeAnd<P>, Option<T>>
where
    T: HasView,
    IsSomeAnd<P>: PredOnView<Option<T>>,
{
    /// Zero-cost equivalent lifting: `Subset<P, T> -> Subset<IsSomeAnd<P>, Option<T>>`.
    #[must_use]
    #[inline]
    pub const fn from_some_and(val: Subset<P, T>) -> Self
    where
        P: PredOnView<T>,
    {
        // SAFETY: `Some(val)` is `Some` and its payload view satisfies `P`.
        unsafe { Self::from_val_unchecked(Some(val.into_inner())) }
    }

    /// Branchless proof-preserving consuming unwrap: `Subset<IsSomeAnd<P>, Option<T>> -> Subset<P, T>`.
    #[must_use]
    #[inline]
    pub fn into_some(self) -> Subset<P, T>
    where
        P: PredOnView<T>,
    {
        let Some(v) = self.into_inner() else {
            debug_assert!(
                false,
                "Subset<IsSomeAnd<P>, Option<T>> unexpectedly contained None"
            );
            // SAFETY: `IsSomeAnd<P>` statically witnesses that the inner value is `Some`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsSomeAnd<P>` witnesses that the payload view satisfies `P`.
        unsafe { Subset::from_val_unchecked(v) }
    }

    /// Branchless proof-preserving shared borrow: `&Subset<IsSomeAnd<P>, Option<T>> -> &Subset<P, T>`.
    #[must_use]
    #[inline]
    pub const fn as_some(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        let Some(v) = self.as_inner() else {
            debug_assert!(
                false,
                "Subset<IsSomeAnd<P>, Option<T>> unexpectedly contained None"
            );
            // SAFETY: `IsSomeAnd<P>` statically witnesses that the inner value is `Some`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsSomeAnd<P>` witnesses that the payload view satisfies `P`.
        unsafe { Subset::from_ref_unchecked(v) }
    }

    /// Branchless proof-preserving exclusive mutable borrow: `&mut Subset<IsSomeAnd<P>, Option<T>> -> &mut Subset<P, T>`.
    #[must_use]
    #[inline]
    pub const fn as_some_mut(&mut self) -> &mut Subset<P, T>
    where
        P: PredOnView<T>,
    {
        // SAFETY: Any valid write through `&mut Subset<P, T>` continues to satisfy `P` while keeping the outer variant `Some`.
        let Some(v) = (unsafe { self.as_inner_mut() }) else {
            debug_assert!(
                false,
                "Subset<IsSomeAnd<P>, Option<T>> unexpectedly contained None"
            );
            // SAFETY: `IsSomeAnd<P>` statically witnesses that the inner value is `Some`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsSomeAnd<P>` witnesses that the payload view satisfies `P`.
        unsafe { Subset::from_mut_unchecked(v) }
    }
}

impl<P, T> From<Subset<P, T>> for Subset<IsSomeAnd<P>, Option<T>>
where
    T: HasView,
    P: PredOnView<T>,
    IsSomeAnd<P>: PredOnView<Option<T>>,
{
    #[inline]
    fn from(val: Subset<P, T>) -> Self {
        Self::from_some_and(val)
    }
}

impl<P, T> Subset<IsNoneOr<P>, Option<T>>
where
    T: HasView,
    IsNoneOr<P>: PredOnView<Option<T>>,
{
    /// Zero-cost equivalent lifting: `Option<Subset<P, T>> -> Subset<IsNoneOr<P>, Option<T>>`.
    #[must_use]
    #[inline]
    pub fn from_option(opt: Option<Subset<P, T>>) -> Self
    where
        P: PredOnView<T>,
    {
        let raw = opt.map(Subset::into_inner);
        // SAFETY: `None` always satisfies `IsNoneOr<P>`, and any `Some(v)` payload witnesses `P`.
        unsafe { Self::from_val_unchecked(raw) }
    }

    /// Proof-preserving consuming destructuring: `Subset<IsNoneOr<P>, Option<T>> -> Option<Subset<P, T>>`.
    #[must_use]
    #[inline]
    pub fn into_option(self) -> Option<Subset<P, T>>
    where
        P: PredOnView<T>,
    {
        self.into_inner().map(|v| {
            // SAFETY: `IsNoneOr<P>` witnesses that whenever `Some(v)`, `v.view()` satisfies `P`.
            unsafe { Subset::from_val_unchecked(v) }
        })
    }

    /// Proof-preserving shared destructuring: `&Subset<IsNoneOr<P>, Option<T>> -> Option<&Subset<P, T>>`.
    #[must_use]
    #[inline]
    pub const fn as_option(&self) -> Option<&Subset<P, T>>
    where
        P: PredOnView<T>,
    {
        match self.as_inner() {
            // SAFETY: `IsNoneOr<P>` witnesses that whenever `Some(v)`, `v.view()` satisfies `P`.
            Some(v) => Some(unsafe { Subset::from_ref_unchecked(v) }),
            None => None,
        }
    }

    /// Proof-preserving exclusive mutable destructuring: `&mut Subset<IsNoneOr<P>, Option<T>> -> Option<&mut Subset<P, T>>`.
    #[must_use]
    #[inline]
    pub const fn as_option_mut(&mut self) -> Option<&mut Subset<P, T>>
    where
        P: PredOnView<T>,
    {
        // SAFETY: In the `Some(v)` branch, any value written through `&mut Subset<P, T>` satisfies `P`, preserving `IsNoneOr<P>`.
        match unsafe { self.as_inner_mut() } {
            // SAFETY: `IsNoneOr<P>` witnesses that whenever `Some(v)`, `v.view()` satisfies `P`.
            Some(v) => Some(unsafe { Subset::from_mut_unchecked(v) }),
            None => None,
        }
    }
}

impl<P, T> From<Option<Subset<P, T>>> for Subset<IsNoneOr<P>, Option<T>>
where
    T: HasView,
    P: PredOnView<T>,
    IsNoneOr<P>: PredOnView<Option<T>>,
{
    #[inline]
    fn from(opt: Option<Subset<P, T>>) -> Self {
        Self::from_option(opt)
    }
}
