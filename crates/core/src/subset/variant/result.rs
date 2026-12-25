//! Proof-preserving destructuring and zero-cost lifting for `Result<T, E>` refinement subsets.

use crate::func::branch::{IsErr, IsErrAnd, IsErrOr, IsOk, IsOkAnd, IsOkOr, MatchResOnly};
use crate::pure::pred::PredOnView;
use crate::pure::view::HasView;
use crate::subset::Subset;

impl<T, E> Subset<IsOk, Result<T, E>> {
    /// Unchecked lifting: wraps `val: T` into `Subset<IsOk, Result<T, E>>` at zero cost.
    #[must_use]
    #[inline]
    pub const fn from_ok(val: T) -> Self {
        // SAFETY: `Ok(val)` always satisfies `IsOk`.
        unsafe { Self::from_val_unchecked(Ok(val)) }
    }

    /// Branchless consuming unwrap: extracts the statically guaranteed `Ok` payload `T`.
    #[must_use]
    #[inline]
    pub fn into_ok(self) -> T {
        let Ok(v) = self.into_inner() else {
            debug_assert!(
                false,
                "Subset<IsOk, Result<T, E>> unexpectedly contained Err"
            );
            // SAFETY: `Subset<IsOk, Result<T, E>>` statically witnesses that the inner value is `Ok`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        v
    }

    /// Branchless shared borrow of the `Ok` payload `&T`.
    #[must_use]
    #[inline]
    pub const fn as_ok(&self) -> &T {
        let Ok(v) = self.as_inner() else {
            debug_assert!(
                false,
                "Subset<IsOk, Result<T, E>> unexpectedly contained Err"
            );
            // SAFETY: `Subset<IsOk, Result<T, E>>` statically witnesses that the inner value is `Ok`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        v
    }

    /// Branchless exclusive mutable borrow of the `Ok` payload `&mut T` (always preserves `IsOk`).
    #[must_use]
    #[inline]
    pub const fn as_ok_mut(&mut self) -> &mut T {
        // SAFETY: Only borrowing the `Ok` payload; the outer discriminant cannot change.
        let Ok(v) = (unsafe { self.as_inner_mut() }) else {
            debug_assert!(
                false,
                "Subset<IsOk, Result<T, E>> unexpectedly contained Err"
            );
            // SAFETY: `Subset<IsOk, Result<T, E>>` statically witnesses that the inner value is `Ok`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        v
    }
}

impl<T, E> Subset<IsErr, Result<T, E>> {
    /// Unchecked lifting: wraps `err: E` into `Subset<IsErr, Result<T, E>>` at zero cost.
    #[must_use]
    #[inline]
    pub const fn from_err(err: E) -> Self {
        // SAFETY: `Err(err)` always satisfies `IsErr`.
        unsafe { Self::from_val_unchecked(Err(err)) }
    }

    /// Branchless consuming unwrap: extracts the statically guaranteed `Err` payload `E`.
    #[must_use]
    #[inline]
    pub fn into_err(self) -> E {
        let Err(e) = self.into_inner() else {
            debug_assert!(
                false,
                "Subset<IsErr, Result<T, E>> unexpectedly contained Ok"
            );
            // SAFETY: `Subset<IsErr, Result<T, E>>` statically witnesses that the inner value is `Err`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        e
    }

    /// Branchless shared borrow of the `Err` payload `&E`.
    #[must_use]
    #[inline]
    pub const fn as_err(&self) -> &E {
        let Err(e) = self.as_inner() else {
            debug_assert!(
                false,
                "Subset<IsErr, Result<T, E>> unexpectedly contained Ok"
            );
            // SAFETY: `Subset<IsErr, Result<T, E>>` statically witnesses that the inner value is `Err`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        e
    }

    /// Branchless exclusive mutable borrow of the `Err` payload `&mut E` (always preserves `IsErr`).
    #[must_use]
    #[inline]
    pub const fn as_err_mut(&mut self) -> &mut E {
        // SAFETY: Only borrowing the `Err` payload; the outer discriminant cannot change.
        let Err(e) = (unsafe { self.as_inner_mut() }) else {
            debug_assert!(
                false,
                "Subset<IsErr, Result<T, E>> unexpectedly contained Ok"
            );
            // SAFETY: `Subset<IsErr, Result<T, E>>` statically witnesses that the inner value is `Err`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        e
    }
}

impl<P, T, E> Subset<IsOkAnd<P>, Result<T, E>>
where
    T: HasView,
    IsOkAnd<P>: PredOnView<Result<T, E>>,
{
    /// Zero-cost equivalent lifting: `Subset<P, T> -> Subset<IsOkAnd<P>, Result<T, E>>`.
    #[must_use]
    #[inline]
    pub const fn from_ok_and(val: Subset<P, T>) -> Self
    where
        P: PredOnView<T>,
    {
        // SAFETY: `Ok(val)` is `Ok` and its payload view satisfies `P`.
        unsafe { Self::from_val_unchecked(Ok(val.into_inner())) }
    }

    /// Branchless proof-preserving consuming unwrap: `Subset<IsOkAnd<P>, Result<T, E>> -> Subset<P, T>`.
    #[must_use]
    #[inline]
    pub fn into_ok(self) -> Subset<P, T>
    where
        P: PredOnView<T>,
    {
        let Ok(v) = self.into_inner() else {
            debug_assert!(
                false,
                "Subset<IsOkAnd<P>, Result<T, E>> unexpectedly contained Err"
            );
            // SAFETY: `IsOkAnd<P>` statically witnesses that the inner value is `Ok`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsOkAnd<P>` witnesses that the `Ok` payload view satisfies `P`.
        unsafe { Subset::from_val_unchecked(v) }
    }

    /// Branchless proof-preserving shared borrow: `&Subset<IsOkAnd<P>, Result<T, E>> -> &Subset<P, T>`.
    #[must_use]
    #[inline]
    pub const fn as_ok(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        let Ok(v) = self.as_inner() else {
            debug_assert!(
                false,
                "Subset<IsOkAnd<P>, Result<T, E>> unexpectedly contained Err"
            );
            // SAFETY: `IsOkAnd<P>` statically witnesses that the inner value is `Ok`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsOkAnd<P>` witnesses that the `Ok` payload view satisfies `P`.
        unsafe { Subset::from_ref_unchecked(v) }
    }

    /// Branchless proof-preserving exclusive mutable borrow: `&mut Subset<IsOkAnd<P>, Result<T, E>> -> &mut Subset<P, T>`.
    #[must_use]
    #[inline]
    pub const fn as_ok_mut(&mut self) -> &mut Subset<P, T>
    where
        P: PredOnView<T>,
    {
        // SAFETY: Any value written through `&mut Subset<P, T>` satisfies `P` while keeping the outer variant `Ok`.
        let Ok(v) = (unsafe { self.as_inner_mut() }) else {
            debug_assert!(
                false,
                "Subset<IsOkAnd<P>, Result<T, E>> unexpectedly contained Err"
            );
            // SAFETY: `IsOkAnd<P>` statically witnesses that the inner value is `Ok`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsOkAnd<P>` witnesses that the `Ok` payload view satisfies `P`.
        unsafe { Subset::from_mut_unchecked(v) }
    }
}

impl<P, T, E> From<Subset<P, T>> for Subset<IsOkAnd<P>, Result<T, E>>
where
    T: HasView,
    P: PredOnView<T>,
    IsOkAnd<P>: PredOnView<Result<T, E>>,
{
    #[inline]
    fn from(val: Subset<P, T>) -> Self {
        Self::from_ok_and(val)
    }
}

impl<Q, T, E> Subset<IsErrAnd<Q>, Result<T, E>>
where
    E: HasView,
    IsErrAnd<Q>: PredOnView<Result<T, E>>,
{
    /// Zero-cost equivalent lifting: `Subset<Q, E> -> Subset<IsErrAnd<Q>, Result<T, E>>`.
    #[must_use]
    #[inline]
    pub const fn from_err_and(err: Subset<Q, E>) -> Self
    where
        Q: PredOnView<E>,
    {
        // SAFETY: `Err(err)` is `Err` and its payload view satisfies `Q`.
        unsafe { Self::from_val_unchecked(Err(err.into_inner())) }
    }

    /// Branchless proof-preserving consuming unwrap: `Subset<IsErrAnd<Q>, Result<T, E>> -> Subset<Q, E>`.
    #[must_use]
    #[inline]
    pub fn into_err(self) -> Subset<Q, E>
    where
        Q: PredOnView<E>,
    {
        let Err(e) = self.into_inner() else {
            debug_assert!(
                false,
                "Subset<IsErrAnd<Q>, Result<T, E>> unexpectedly contained Ok"
            );
            // SAFETY: `IsErrAnd<Q>` statically witnesses that the inner value is `Err`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsErrAnd<Q>` witnesses that the `Err` payload view satisfies `Q`.
        unsafe { Subset::from_val_unchecked(e) }
    }

    /// Branchless proof-preserving shared borrow: `&Subset<IsErrAnd<Q>, Result<T, E>> -> &Subset<Q, E>`.
    #[must_use]
    #[inline]
    pub const fn as_err(&self) -> &Subset<Q, E>
    where
        Q: PredOnView<E>,
    {
        let Err(e) = self.as_inner() else {
            debug_assert!(
                false,
                "Subset<IsErrAnd<Q>, Result<T, E>> unexpectedly contained Ok"
            );
            // SAFETY: `IsErrAnd<Q>` statically witnesses that the inner value is `Err`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsErrAnd<Q>` witnesses that the `Err` payload view satisfies `Q`.
        unsafe { Subset::from_ref_unchecked(e) }
    }

    /// Branchless proof-preserving exclusive mutable borrow: `&mut Subset<IsErrAnd<Q>, Result<T, E>> -> &mut Subset<Q, E>`.
    #[must_use]
    #[inline]
    pub const fn as_err_mut(&mut self) -> &mut Subset<Q, E>
    where
        Q: PredOnView<E>,
    {
        // SAFETY: Any value written through `&mut Subset<Q, E>` satisfies `Q` while keeping the outer variant `Err`.
        let Err(e) = (unsafe { self.as_inner_mut() }) else {
            debug_assert!(
                false,
                "Subset<IsErrAnd<Q>, Result<T, E>> unexpectedly contained Ok"
            );
            // SAFETY: `IsErrAnd<Q>` statically witnesses that the inner value is `Err`.
            unsafe { core::hint::unreachable_unchecked() }
        };
        // SAFETY: `IsErrAnd<Q>` witnesses that the `Err` payload view satisfies `Q`.
        unsafe { Subset::from_mut_unchecked(e) }
    }
}

impl<Q, T, E> From<Subset<Q, E>> for Subset<IsErrAnd<Q>, Result<T, E>>
where
    E: HasView,
    Q: PredOnView<E>,
    IsErrAnd<Q>: PredOnView<Result<T, E>>,
{
    #[inline]
    fn from(err: Subset<Q, E>) -> Self {
        Self::from_err_and(err)
    }
}

impl<P, T, E> Subset<IsErrOr<P>, Result<T, E>>
where
    T: HasView,
    IsErrOr<P>: PredOnView<Result<T, E>>,
{
    /// Zero-cost equivalent lifting: `Result<Subset<P, T>, E> -> Subset<IsErrOr<P>, Result<T, E>>`.
    #[must_use]
    #[inline]
    pub fn from_result_ok(res: Result<Subset<P, T>, E>) -> Self
    where
        P: PredOnView<T>,
    {
        let raw = res.map(Subset::into_inner);
        // SAFETY: `Err` always satisfies `IsErrOr<P>`, and any `Ok(v)` payload witnesses `P`.
        unsafe { Self::from_val_unchecked(raw) }
    }

    /// Proof-preserving consuming destructuring: `Subset<IsErrOr<P>, Result<T, E>> -> Result<Subset<P, T>, E>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(e)` intact when the underlying result is `Err(e)`.
    #[inline]
    pub fn into_result(self) -> Result<Subset<P, T>, E>
    where
        P: PredOnView<T>,
    {
        self.into_inner().map(|v| {
            // SAFETY: `IsErrOr<P>` witnesses that whenever `Ok(v)`, `v.view()` satisfies `P`.
            unsafe { Subset::from_val_unchecked(v) }
        })
    }

    /// Proof-preserving shared destructuring: `&Subset<IsErrOr<P>, Result<T, E>> -> Result<&Subset<P, T>, &E>`.
    ///
    /// # Errors
    ///
    /// Borrows `Err(e)` intact when the underlying result is `Err(e)`.
    #[inline]
    pub const fn as_result(&self) -> Result<&Subset<P, T>, &E>
    where
        P: PredOnView<T>,
    {
        match self.as_inner() {
            // SAFETY: `IsErrOr<P>` witnesses that whenever `Ok(v)`, `v.view()` satisfies `P`.
            Ok(v) => Ok(unsafe { Subset::from_ref_unchecked(v) }),
            Err(e) => Err(e),
        }
    }

    /// Proof-preserving exclusive mutable destructuring: `&mut Subset<IsErrOr<P>, Result<T, E>> -> Result<&mut Subset<P, T>, &mut E>`.
    ///
    /// # Errors
    ///
    /// Borrows `Err(&mut E)` when the underlying result is `Err(e)` (mutating the error payload preserves `IsErrOr<P>`).
    #[inline]
    pub const fn as_result_mut(&mut self) -> Result<&mut Subset<P, T>, &mut E>
    where
        P: PredOnView<T>,
    {
        // SAFETY: The `Ok` branch is guarded by `Subset<P, T>` and the `Err` branch always satisfies `IsErrOr<P>`.
        match unsafe { self.as_inner_mut() } {
            // SAFETY: `IsErrOr<P>` witnesses that whenever `Ok(v)`, `v.view()` satisfies `P`.
            Ok(v) => Ok(unsafe { Subset::from_mut_unchecked(v) }),
            Err(e) => Err(e),
        }
    }
}

impl<P, T, E> From<Result<Subset<P, T>, E>> for Subset<IsErrOr<P>, Result<T, E>>
where
    T: HasView,
    P: PredOnView<T>,
    IsErrOr<P>: PredOnView<Result<T, E>>,
{
    #[inline]
    fn from(res: Result<Subset<P, T>, E>) -> Self {
        Self::from_result_ok(res)
    }
}

impl<Q, T, E> Subset<IsOkOr<Q>, Result<T, E>>
where
    E: HasView,
    IsOkOr<Q>: PredOnView<Result<T, E>>,
{
    /// Zero-cost equivalent lifting: `Result<T, Subset<Q, E>> -> Subset<IsOkOr<Q>, Result<T, E>>`.
    #[must_use]
    #[inline]
    pub fn from_result_err(res: Result<T, Subset<Q, E>>) -> Self
    where
        Q: PredOnView<E>,
    {
        let raw = res.map_err(Subset::into_inner);
        // SAFETY: `Ok` always satisfies `IsOkOr<Q>`, and any `Err(e)` payload witnesses `Q`.
        unsafe { Self::from_val_unchecked(raw) }
    }

    /// Proof-preserving consuming destructuring: `Subset<IsOkOr<Q>, Result<T, E>> -> Result<T, Subset<Q, E>>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(Subset<Q, E>)` carrying the exact promise `Q` when the underlying result is `Err(e)`.
    #[inline]
    pub fn into_result(self) -> Result<T, Subset<Q, E>>
    where
        Q: PredOnView<E>,
    {
        self.into_inner().map_err(|e| {
            // SAFETY: `IsOkOr<Q>` witnesses that whenever `Err(e)`, `e.view()` satisfies `Q`.
            unsafe { Subset::from_val_unchecked(e) }
        })
    }

    /// Proof-preserving shared destructuring: `&Subset<IsOkOr<Q>, Result<T, E>> -> Result<&T, &Subset<Q, E>>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(&Subset<Q, E>)` carrying the exact promise `Q` when the underlying result is `Err(e)`.
    #[inline]
    pub const fn as_result(&self) -> Result<&T, &Subset<Q, E>>
    where
        Q: PredOnView<E>,
    {
        match self.as_inner() {
            Ok(v) => Ok(v),
            // SAFETY: `IsOkOr<Q>` witnesses that whenever `Err(e)`, `e.view()` satisfies `Q`.
            Err(e) => Err(unsafe { Subset::from_ref_unchecked(e) }),
        }
    }

    /// Proof-preserving exclusive mutable destructuring: `&mut Subset<IsOkOr<Q>, Result<T, E>> -> Result<&mut T, &mut Subset<Q, E>>`.
    ///
    /// # Errors
    ///
    /// Borrows `Err(&mut Subset<Q, E>)` guarded by `Subset<Q, E>` when the underlying result is `Err(e)`.
    #[inline]
    pub const fn as_result_mut(&mut self) -> Result<&mut T, &mut Subset<Q, E>>
    where
        Q: PredOnView<E>,
    {
        // SAFETY: The `Ok` branch always satisfies `IsOkOr<Q>` and the `Err` branch is guarded by `Subset<Q, E>`.
        match unsafe { self.as_inner_mut() } {
            Ok(v) => Ok(v),
            // SAFETY: `IsOkOr<Q>` witnesses that whenever `Err(e)`, `e.view()` satisfies `Q`.
            Err(e) => Err(unsafe { Subset::from_mut_unchecked(e) }),
        }
    }
}

impl<Q, T, E> From<Result<T, Subset<Q, E>>> for Subset<IsOkOr<Q>, Result<T, E>>
where
    E: HasView,
    Q: PredOnView<E>,
    IsOkOr<Q>: PredOnView<Result<T, E>>,
{
    #[inline]
    fn from(res: Result<T, Subset<Q, E>>) -> Self {
        Self::from_result_err(res)
    }
}

impl<P, Q, T, E> Subset<MatchResOnly<P, Q>, Result<T, E>>
where
    T: HasView,
    E: HasView,
    MatchResOnly<P, Q>: PredOnView<Result<T, E>>,
{
    /// Zero-cost equivalent lifting: `Result<Subset<P, T>, Subset<Q, E>> -> Subset<MatchResOnly<P, Q>, Result<T, E>>`.
    #[must_use]
    #[inline]
    pub fn from_result(res: Result<Subset<P, T>, Subset<Q, E>>) -> Self
    where
        P: PredOnView<T>,
        Q: PredOnView<E>,
    {
        let raw = match res {
            Ok(v) => Ok(v.into_inner()),
            Err(e) => Err(e.into_inner()),
        };
        // SAFETY: Each variant payload satisfies its corresponding predicate `P` / `Q`.
        unsafe { Self::from_val_unchecked(raw) }
    }

    /// Two-sided proof-preserving consuming destructuring: `Subset<MatchResOnly<P, Q>, Result<T, E>> -> Result<Subset<P, T>, Subset<Q, E>>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(Subset<Q, E>)` carrying promise `Q` when the underlying result is `Err(e)`.
    #[inline]
    pub fn into_result(self) -> Result<Subset<P, T>, Subset<Q, E>>
    where
        P: PredOnView<T>,
        Q: PredOnView<E>,
    {
        match self.into_inner() {
            // SAFETY: `MatchResOnly<P, Q>` witnesses that the `Ok` branch satisfies `P`.
            Ok(v) => Ok(unsafe { Subset::from_val_unchecked(v) }),
            // SAFETY: `MatchResOnly<P, Q>` witnesses that the `Err` branch satisfies `Q`.
            Err(e) => Err(unsafe { Subset::from_val_unchecked(e) }),
        }
    }

    /// Two-sided proof-preserving shared destructuring: `&Subset<MatchResOnly<P, Q>, Result<T, E>> -> Result<&Subset<P, T>, &Subset<Q, E>>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(&Subset<Q, E>)` when the underlying result is `Err(e)`.
    #[inline]
    pub const fn as_result(&self) -> Result<&Subset<P, T>, &Subset<Q, E>>
    where
        P: PredOnView<T>,
        Q: PredOnView<E>,
    {
        match self.as_inner() {
            // SAFETY: `MatchResOnly<P, Q>` witnesses that the `Ok` branch satisfies `P`.
            Ok(v) => Ok(unsafe { Subset::from_ref_unchecked(v) }),
            // SAFETY: `MatchResOnly<P, Q>` witnesses that the `Err` branch satisfies `Q`.
            Err(e) => Err(unsafe { Subset::from_ref_unchecked(e) }),
        }
    }

    /// Two-sided proof-preserving exclusive mutable destructuring: `&mut Subset<MatchResOnly<P, Q>, Result<T, E>> -> Result<&mut Subset<P, T>, &mut Subset<Q, E>>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(&mut Subset<Q, E>)` when the underlying result is `Err(e)`.
    #[inline]
    pub const fn as_result_mut(&mut self) -> Result<&mut Subset<P, T>, &mut Subset<Q, E>>
    where
        P: PredOnView<T>,
        Q: PredOnView<E>,
    {
        // SAFETY: Both branches are guarded by their respective `Subset`, so payload mutations preserve `MatchResOnly<P, Q>`.
        match unsafe { self.as_inner_mut() } {
            // SAFETY: `MatchResOnly<P, Q>` witnesses that the `Ok` branch satisfies `P`.
            Ok(v) => Ok(unsafe { Subset::from_mut_unchecked(v) }),
            // SAFETY: `MatchResOnly<P, Q>` witnesses that the `Err` branch satisfies `Q`.
            Err(e) => Err(unsafe { Subset::from_mut_unchecked(e) }),
        }
    }
}

impl<P, Q, T, E> From<Result<Subset<P, T>, Subset<Q, E>>>
    for Subset<MatchResOnly<P, Q>, Result<T, E>>
where
    T: HasView,
    E: HasView,
    P: PredOnView<T>,
    Q: PredOnView<E>,
    MatchResOnly<P, Q>: PredOnView<Result<T, E>>,
{
    #[inline]
    fn from(res: Result<Subset<P, T>, Subset<Q, E>>) -> Self {
        Self::from_result(res)
    }
}
