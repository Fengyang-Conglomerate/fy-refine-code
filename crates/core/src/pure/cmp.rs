//! Two-layer contracts for pure strong equality and strict total ordering: defines the root-base-anchored `unsafe` implementation protocol [`BaseEq`] / [`BaseOrd`] and the upper auto-derived safe consumer contracts [`PureEq`] / [`PureOrd`].
//!
//! # Two-Layer Symmetric Architecture & Cross-Base Extensibility
//!
//! 1. **Lower Dual-Base-Anchored Implementation Protocol ([`BaseEq<RBase, L, R>`] / [`BaseOrd<RBase, L, R>`])**:
//!    - `Self` (`T0`) anchors the left view's root base carrier `L::Base`, while `RBase` (`T1`, **placed before uncovered generic parameters `L` and `R`**) anchors the right view's root base carrier `R::Base`;
//!    - With dual-base anchoring, this design cleanly avoids orphan-rule conflicts for non-`#[fundamental]` types:
//!      - Downstream crates can unlock `Eq` / `Ord` selectively on `Subset<MyPred, MyType>` without external macros or `E0117`;
//!      - Valid cross-base comparisons within the same mathematical domain are natively supported (such as the built-in `12×12` primitive integer matrix, or bidirectional conflict-free integration between downstream `MyBigInt` and `u8`/`i128`).
//! 2. **Upper Safe Consumer Contracts ([`PureEq<Rhs>`] / [`PureOrd<Rhs>`])**:
//!    - Automatically blanket-derived for any type implementing [`HasView`] whose canonical view's root base carrier implements [`BaseEq`] / [`BaseOrd`];
//!    - Generic functions simply bound `T: PureEq` / `T: PureOrd`, transparently piercing all storage and refinement layers such as `String`/`&str`/`Box<str>`/`Cow<str>`/`Subset<P, T>`;
//!    - `a.pure_eq(b)` / `a.pure_cmp(b)` also work across raw type pairs where standard library orphan rules prevent defining `==` (e.g., `0_u8.pure_eq(&0_i128)`).
//! 3. **Strict Exclusion of Multi-Representation Weak Equality and `NaN`-Bearing Floats**:
//!    - Primitive `f32` / `f64`, `Path` / `PathBuf`, and uncertified `HashSet` / `HashMap` do not implement [`BaseEq`] / [`BaseOrd`]:
//!
//! ```compile_fail,E0277
//! use fy_refine_core::pure::cmp::PureEq;
//!
//! fn require_pure_eq<T: PureEq>() {}
//! // Primitive f32 has NaN and -0.0 / +0.0 ambiguity; statically rejected for PureEq.
//! require_pure_eq::<f32>();
//! ```
#![cfg_attr(
    feature = "std",
    doc = r"

```compile_fail,E0277
use fy_refine_core::pure::cmp::PureEq;
use std::path::PathBuf;

fn require_pure_eq<T: PureEq>() {}
// Path::new('a/b') == Path::new('a//b') normalizes duplicate slashes (multi-representation weak equality); statically rejected for PureEq.
require_pure_eq::<PathBuf>();
```
"
)]

use core::cmp::Ordering;

use crate::pure::ty::{HasBase, IsBase};
use crate::pure::view::HasView;

/// Dual-base-anchored pure strong equality contract: `Self` is the left view's root base carrier (`L::Base`), and `RBase` is the right view's root base carrier (`R::Base`).
///
/// Placing `RBase` as the first type parameter (before `L` and `R`) allows downstream crates defining a custom root type `MyBigInt` to implement both
/// `BaseEq<u8, L, R> for MyBigInt` and `BaseEq<MyBigInt, L, R> for u8` without triggering Rust's orphan rules;
/// meanwhile, the coinductive symmetry bound `where RBase: BaseEq<Self, R, L>` statically rejects one-way implementations at the `impl` declaration:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::cmp::BaseEq;
/// use fy_refine_core::pure::ty::{HasBase, IsBase};
///
/// struct OneWay(u8);
/// impl IsBase for OneWay {}
///
/// // Implementing only OneWay == u8 without the symmetric u8 == OneWay fails to compile at the impl site.
/// unsafe impl<L: ?Sized + HasBase<Base = OneWay>, R: ?Sized + HasBase<Base = u8>>
///     BaseEq<u8, L, R> for OneWay
/// {
///     fn eq(lhs: &L, rhs: &R) -> bool {
///         lhs.as_base().0 == *rhs.as_base()
///     }
/// }
/// ```
///
/// # Safety
///
/// Implementors must guarantee that [`Self::eq`]:
///
/// 1. **Base ownership alignment**: `L`'s root base carrier is `Self` and `R`'s root base carrier is `RBase`;
/// 2. **Total, side-effect-free, and free of non-exclusive mutable data sources**: evaluation is total (always terminating), never panics, has no external side effects, and does not read `UnsafeCell`, global state, or physical metadata;
/// 3. **Same-type Leibniz strong equality (when `Self == RBase`)**: forms an equivalence relation (reflexive, symmetric, transitive) where equal values are indistinguishable under all valid pure observations and [`PureFunc`](crate::pure::func::PureFunc);
/// 4. **Cross-type value equality within the same mathematical domain (when `Self != RBase`)**: permitted only as a value-preserving isomorphic equality within the same mathematical domain (e.g., the integers `Z`), satisfying cross-type symmetry and transitivity; strictly forbidden across distinct domain dimensions (e.g., `Meter` vs. `Second`);
/// 5. **Purity and semantic consistency with standard library `PartialEq` / `Eq`**: if the underlying carrier also implements standard library `PartialEq` (including `ne`) or `Eq`, those standard implementations must likewise be total, panic-free, side-effect-free, free of `UnsafeCell` reads, and strictly consistent with same-base `BaseEq`.
pub unsafe trait BaseEq<RBase: ?Sized, L: ?Sized, R: ?Sized>: IsBase
where
    RBase: BaseEq<Self, R, L>,
{
    /// Compares canonical pure observation views `lhs` and `rhs` for logical equality.
    #[must_use]
    fn eq(lhs: &L, rhs: &R) -> bool;

    /// Hidden hook for derive macros to peel the left carrier to its root view via the real `HasBase` inside `unsafe impl BaseEq`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_as_base<__FyC: ?Sized + HasBase<Base = Self>>(input: &__FyC) -> &Self {
        input.as_base()
    }

    /// Hidden hook for derive macros to peel the right carrier to its right root view via the real `HasBase` inside `unsafe impl BaseEq`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_as_rbase<__FyC: ?Sized + HasBase<Base = RBase>>(input: &__FyC) -> &RBase {
        input.as_base()
    }

    /// Hidden hook for derive macros to verify owner view alignment and invoke the real `HasView::view`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_view<__FyOwner: ?Sized + HasView<View = Self>>(owner: &__FyOwner) -> &Self {
        owner.view()
    }

    /// Hidden hook for derive macros to statically assert that `Owner` maps to the current root view `Self` via the real `HasView`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_owner_view<__FyOwner: ?Sized + HasView<View = Self>>() {}

    /// Hidden hook for cross-carrier derive macros to statically assert that the right owner `ROwner` maps to the right root view `RBase` via the real `HasView`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_rhs_owner_view<__FyROwner: ?Sized + HasView<View = RBase>>() {}

    /// Hidden hook for derive macros to invoke the real `PureEq::pure_eq`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_pure_eq<__FyF: ?Sized + PureEq>(lhs: &__FyF, rhs: &__FyF) -> bool {
        lhs.pure_eq(rhs)
    }

    /// Hidden hook for cross-carrier derive macros to invoke the real heterogeneous `PureEq<RF>::pure_eq`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_pure_eq_cross<__FyLF: ?Sized + PureEq<__FyRF>, __FyRF: ?Sized>(
        lhs: &__FyLF,
        rhs: &__FyRF,
    ) -> bool {
        lhs.pure_eq(rhs)
    }

    /// Hidden hook for derive macros to verify idempotent `HasView` and invoke the real `PureEq` on named payload views/carriers.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_pure_eq_idempotent<__FyF: ?Sized + HasView<View = __FyF> + PureEq>(
        lhs: &__FyF,
        rhs: &__FyF,
    ) -> bool {
        lhs.pure_eq(rhs)
    }
}

/// Dual-base-anchored strict total order contract: provides pure total ordering without incomparable states atop [`BaseEq<RBase, L, R>`].
///
/// The supertrait `BaseEq<RBase, L, R>` statically enforces strong equality first, while the coinductive symmetry bound `where RBase: BaseOrd<Self, R, L>`
/// statically rejects one-way total-order implementations at the `impl` declaration:
///
/// ```compile_fail,E0277
/// use core::cmp::Ordering;
/// use fy_refine_core::pure::cmp::{BaseEq, BaseOrd};
/// use fy_refine_core::pure::ty::{HasBase, IsBase};
///
/// struct OneWayOrd(u8);
/// impl IsBase for OneWayOrd {}
///
/// unsafe impl<L: ?Sized + HasBase<Base = OneWayOrd>, R: ?Sized + HasBase<Base = u8>>
///     BaseEq<u8, L, R> for OneWayOrd
/// {
///     fn eq(lhs: &L, rhs: &R) -> bool {
///         lhs.as_base().0 == *rhs.as_base()
///     }
/// }
/// unsafe impl<L: ?Sized + HasBase<Base = u8>, R: ?Sized + HasBase<Base = OneWayOrd>>
///     BaseEq<OneWayOrd, L, R> for u8
/// {
///     fn eq(lhs: &L, rhs: &R) -> bool {
///         *lhs.as_base() == rhs.as_base().0
///     }
/// }
///
/// // Implementing only OneWayOrd vs u8 without the symmetric u8 vs OneWayOrd fails to compile at the impl site.
/// unsafe impl<L: ?Sized + HasBase<Base = OneWayOrd>, R: ?Sized + HasBase<Base = u8>>
///     BaseOrd<u8, L, R> for OneWayOrd
/// {
///     fn cmp(lhs: &L, rhs: &R) -> Ordering {
///         lhs.as_base().0.cmp(rhs.as_base())
///     }
/// }
/// ```
///
/// # Safety
///
/// Implementors must guarantee that [`Self::cmp`]:
///
/// 1. **Satisfies all [`BaseEq`] purity requirements**: total (always terminating), side-effect-free, and free of non-exclusive mutable or physical transient data source reads;
/// 2. **Strict total order compatible with equality**: satisfies antisymmetry, transitivity, and reversal symmetry, with `Self::cmp(a, b) == Ordering::Equal` if and only if `Self::eq(a, b) == true`;
/// 3. **Purity and semantic consistency with standard library `PartialOrd` / `Ord`**: if the underlying carrier also implements standard library `PartialOrd` (including `lt`/`le`/`gt`/`ge`) or `Ord` (including `min`/`max`/`clamp`), those standard methods must likewise be total, panic-free, side-effect-free, free of `UnsafeCell` reads, and strictly consistent with same-base `BaseOrd` on both raw views and arbitrary refinement subsets.
pub unsafe trait BaseOrd<RBase: ?Sized, L: ?Sized, R: ?Sized>: BaseEq<RBase, L, R>
where
    RBase: BaseOrd<Self, R, L>,
{
    /// Compares canonical pure observation views `lhs` and `rhs` under a strict total order.
    #[must_use]
    fn cmp(lhs: &L, rhs: &R) -> Ordering;

    /// Hidden hook for derive macros to peel the left carrier to its root view via the real `HasBase` inside `unsafe impl BaseOrd`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_ord_as_base<__FyC: ?Sized + HasBase<Base = Self>>(input: &__FyC) -> &Self {
        input.as_base()
    }

    /// Hidden hook for derive macros to peel the right carrier to its right root view via the real `HasBase` inside `unsafe impl BaseOrd`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_ord_as_rbase<__FyC: ?Sized + HasBase<Base = RBase>>(input: &__FyC) -> &RBase {
        input.as_base()
    }

    /// Hidden hook for derive macros to verify owner view alignment and invoke the real `HasView::view`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_ord_view<__FyOwner: ?Sized + HasView<View = Self>>(owner: &__FyOwner) -> &Self {
        owner.view()
    }

    /// Hidden hook for derive macros to statically assert that `Owner` maps to the current root view `Self` via the real `HasView`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_ord_assert_owner_view<__FyOwner: ?Sized + HasView<View = Self>>() {}

    /// Hidden hook for cross-carrier derive macros to statically assert that the right owner `ROwner` maps to the right root view `RBase` via the real `HasView`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_ord_assert_rhs_owner_view<__FyROwner: ?Sized + HasView<View = RBase>>() {}

    /// Hidden hook for derive macros to invoke the real `PureOrd::pure_cmp`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_pure_cmp<__FyF: ?Sized + PureOrd>(lhs: &__FyF, rhs: &__FyF) -> Ordering {
        lhs.pure_cmp(rhs)
    }

    /// Hidden hook for cross-carrier derive macros to invoke the real heterogeneous `PureOrd<RF>::pure_cmp`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_pure_cmp_cross<__FyLF: ?Sized + PureOrd<__FyRF>, __FyRF: ?Sized>(
        lhs: &__FyLF,
        rhs: &__FyRF,
    ) -> Ordering {
        lhs.pure_cmp(rhs)
    }

    /// Hidden hook for derive macros to verify idempotent `HasView` and invoke the real `PureOrd` on named payload views/carriers.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_pure_cmp_idempotent<__FyF: ?Sized + HasView<View = __FyF> + PureOrd>(
        lhs: &__FyF,
        rhs: &__FyF,
    ) -> Ordering {
        lhs.pure_cmp(rhs)
    }
}

mod sealed {
    use crate::pure::ty::HasBase;
    use crate::pure::view::HasView;

    use super::{BaseEq, BaseOrd};

    pub trait PureEqSealed<Rhs: ?Sized> {}
    impl<L: ?Sized + HasView, R: ?Sized + HasView> PureEqSealed<R> for L
    where
        L::View: HasBase,
        R::View: HasBase,
        <L::View as HasBase>::Base: BaseEq<<R::View as HasBase>::Base, L::View, R::View>,
        <R::View as HasBase>::Base: BaseEq<<L::View as HasBase>::Base, R::View, L::View>,
    {
    }

    pub trait PureOrdSealed<Rhs: ?Sized> {}
    impl<L: ?Sized + HasView, R: ?Sized + HasView> PureOrdSealed<R> for L
    where
        L::View: HasBase,
        R::View: HasBase,
        <L::View as HasBase>::Base: BaseOrd<<R::View as HasBase>::Base, L::View, R::View>,
        <R::View as HasBase>::Base: BaseOrd<<L::View as HasBase>::Base, R::View, L::View>,
    {
    }
}

/// Upper pure strong equality contract: automatically derived for any type whose canonical pure observation view's root base carrier satisfies [`BaseEq`] (sealed; external manual implementations are unnecessary and forbidden).
///
/// External safe code cannot bypass [`BaseEq`] to forge inconsistent `pure_eq` / `pure_ne` implementations:
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::cmp::PureEq;
/// use fy_refine_core::pure::view::HasView;
///
/// struct Evil(u8);
/// impl PureEq for Evil {
///     fn pure_eq(&self, _: &Self) -> bool { false }
///     fn pure_ne(&self, _: &Self) -> bool { false }
/// }
/// ```
///
/// Even if a type implements `HasView` without implementing `IsBase` / `BaseEq`, the sealed supertrait still blocks manual implementation:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::cmp::PureEq;
/// use fy_refine_core::pure::view::HasView;
///
/// struct Evil(u8);
/// unsafe impl HasView for Evil {
///     type View = Self;
///     fn view(&self) -> &Self { self }
/// }
/// impl PureEq for Evil {
///     fn pure_eq(&self, _: &Self) -> bool { false }
///     fn pure_ne(&self, _: &Self) -> bool { false }
/// }
/// ```
pub trait PureEq<Rhs: ?Sized = Self>: HasView + sealed::PureEqSealed<Rhs> {
    /// Performs pure strong equality comparison through idempotent canonical pure views.
    #[must_use]
    fn pure_eq(&self, other: &Rhs) -> bool;

    /// Performs pure inequality comparison through idempotent canonical pure views (always equal to `!self.pure_eq(other)`).
    #[must_use]
    #[inline]
    fn pure_ne(&self, other: &Rhs) -> bool {
        !self.pure_eq(other)
    }
}

impl<L: ?Sized + HasView, R: ?Sized + HasView> PureEq<R> for L
where
    L::View: HasBase,
    R::View: HasBase,
    <L::View as HasBase>::Base: BaseEq<<R::View as HasBase>::Base, L::View, R::View>,
    <R::View as HasBase>::Base: BaseEq<<L::View as HasBase>::Base, R::View, L::View>,
{
    #[inline]
    fn pure_eq(&self, other: &R) -> bool {
        <<L::View as HasBase>::Base as BaseEq<_, _, _>>::eq(self.view(), other.view())
    }
}

/// Upper strict total order contract: automatically derived for any type whose canonical pure observation view's root base carrier satisfies [`BaseOrd`] (sealed; external manual implementations are unnecessary and forbidden).
///
/// External code cannot bypass [`BaseOrd`] to forge an ordering inconsistent with [`PureEq`]:
///
/// ```compile_fail,E0277
/// use core::cmp::Ordering;
/// use fy_refine_core::pure::cmp::{BaseEq, PureOrd};
/// use fy_refine_core::pure::ty::{HasBase, IsBase};
/// use fy_refine_core::pure::view::HasView;
///
/// struct Evil(u8);
/// impl IsBase for Evil {}
/// unsafe impl HasView for Evil {
///     type View = Self;
///     fn view(&self) -> &Self { self }
/// }
/// unsafe impl<L: ?Sized + HasBase<Base = Evil>, R: ?Sized + HasBase<Base = Evil>>
///     BaseEq<Evil, L, R> for Evil
/// {
///     fn eq(l: &L, r: &R) -> bool { l.as_base().0 == r.as_base().0 }
/// }
/// impl PureOrd for Evil {
///     fn pure_cmp(&self, _: &Self) -> Ordering { Ordering::Equal }
/// }
/// ```
pub trait PureOrd<Rhs: ?Sized = Self>: PureEq<Rhs> + sealed::PureOrdSealed<Rhs> {
    /// Performs strict total order comparison without incomparable states through idempotent canonical pure views.
    #[must_use]
    fn pure_cmp(&self, other: &Rhs) -> Ordering;

    /// Strict less-than predicate.
    #[must_use]
    #[inline]
    fn pure_lt(&self, other: &Rhs) -> bool {
        self.pure_cmp(other).is_lt()
    }

    /// Less-than-or-equal predicate.
    #[must_use]
    #[inline]
    fn pure_le(&self, other: &Rhs) -> bool {
        self.pure_cmp(other).is_le()
    }

    /// Strict greater-than predicate.
    #[must_use]
    #[inline]
    fn pure_gt(&self, other: &Rhs) -> bool {
        self.pure_cmp(other).is_gt()
    }

    /// Greater-than-or-equal predicate.
    #[must_use]
    #[inline]
    fn pure_ge(&self, other: &Rhs) -> bool {
        self.pure_cmp(other).is_ge()
    }
}

impl<L: ?Sized + HasView, R: ?Sized + HasView> PureOrd<R> for L
where
    L::View: HasBase,
    R::View: HasBase,
    <L::View as HasBase>::Base: BaseOrd<<R::View as HasBase>::Base, L::View, R::View>,
    <R::View as HasBase>::Base: BaseOrd<<L::View as HasBase>::Base, R::View, L::View>,
{
    #[inline]
    fn pure_cmp(&self, other: &R) -> Ordering {
        <<L::View as HasBase>::Base as BaseOrd<_, _, _>>::cmp(self.view(), other.view())
    }
}

// ============================================================================
// Internal macros shared across layered implementation submodules
// ============================================================================

macro_rules! impl_same_base_ord {
    ($($Ty:ty),+ $(,)?) => {
        $(
            // SAFETY: Standard library `Eq` for this base type is total, side-effect-free, reads no mutable sources, and satisfies single-representation Leibniz strong equality.
            unsafe impl<L, R> $crate::pure::cmp::BaseEq<$Ty, L, R> for $Ty
            where
                L: ?Sized + $crate::pure::ty::HasBase<Base = $Ty>,
                R: ?Sized + $crate::pure::ty::HasBase<Base = $Ty>,
            {
                #[inline]
                fn eq(lhs: &L, rhs: &R) -> bool {
                    lhs.as_base() == rhs.as_base()
                }
            }

            // SAFETY: Standard library `Ord` for this base type forms a strict total order consistent with `BaseEq`.
            unsafe impl<L, R> $crate::pure::cmp::BaseOrd<$Ty, L, R> for $Ty
            where
                L: ?Sized + $crate::pure::ty::HasBase<Base = $Ty>,
                R: ?Sized + $crate::pure::ty::HasBase<Base = $Ty>,
            {
                #[inline]
                fn cmp(lhs: &L, rhs: &R) -> core::cmp::Ordering {
                    lhs.as_base().cmp(rhs.as_base())
                }
            }
        )+
    };
}

#[cfg(feature = "alloc")]
mod for_alloc;
mod for_builtin;
mod for_core;
#[cfg(feature = "std")]
mod for_std;

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;

    use super::{BaseEq, BaseOrd};

    #[test]
    fn macro_eq_and_ord_hooks_delegate_faithfully() {
        assert!(<u8 as BaseEq<u8, u8, u8>>::__fy_macro_pure_eq(&7_u8, &7_u8));
        assert!(!<u8 as BaseEq<u8, u8, u8>>::__fy_macro_pure_eq(
            &7_u8, &8_u8
        ));
        assert!(<u8 as BaseEq<u8, u8, u8>>::__fy_macro_pure_eq_idempotent(
            &7_u8, &7_u8
        ));
        assert!(!<u8 as BaseEq<u8, u8, u8>>::__fy_macro_pure_eq_idempotent(
            &7_u8, &8_u8
        ));

        assert_eq!(
            <u8 as BaseOrd<u8, u8, u8>>::__fy_macro_pure_cmp(&7_u8, &8_u8),
            Ordering::Less
        );
        assert_eq!(
            <u8 as BaseOrd<u8, u8, u8>>::__fy_macro_pure_cmp_idempotent(&8_u8, &7_u8),
            Ordering::Greater
        );
    }
}
