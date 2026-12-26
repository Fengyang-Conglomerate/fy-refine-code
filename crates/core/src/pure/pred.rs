//! Predicate and involutive logical negation contracts: defines pure boolean predicates [`Pred`], view predicates [`PredOnView`], excluded-middle involutive negation [`HasNot`] (and [`Not`]), and default negation [`AutoNot`] (and [`RawNot`]).
//!
//! # Overview
//!
//! 1. **Excluded-Middle Invertible Pure Boolean Predicate [`Pred<Input>`] (zero extra `unsafe`, blanket-synthesized)**:
//!    A refinement condition is a [`HasNot`] operator where both itself and its negation [`Not<Self>`](Not) implement boolean [`PureFunc`] on `Input`.
//!    The supertrait bound `HasNot<Not: PureFunc<Input, Output = bool>>` statically catches one-sided implementations of paired predicates at compile time,
//!    and `P: Pred<Input>` automatically implies `Not<P>: Pred<Input>` in generic contexts.
//! 2. **View-Level Boolean Predicate Bound [`PredOnView<T>`]**:
//!    Automatically granted to any excluded-middle invertible predicate satisfying `for<'a> Pred<&'a T::View>`, and used directly as the struct bound on [`Subset<P, T>`](crate::subset::Subset),
//!    ensuring every well-formed `Subset<P, T>` type guarantees before construction that `P` is a boolean pure function with an involutive negation over `T`'s canonical pure observation view.
//! 3. **Safe Default Negation for One-Sided Predicates ([`AutoNot`] + [`RawNot<P>`])**:
//!    Custom predicates without a separately named negation simply declare the safe marker `impl AutoNot for MyPred {}` to automatically obtain `Not<MyPred> = RawNot<MyPred>` and `Not<RawNot<MyPred>> = MyPred`;
//!    this marker is statically mutually exclusive with manual [`HasNot`] implementations (implementing both triggers `E0119`).

use core::fmt;

use crate::Invariant;
use crate::pure::func::PureFunc;
use crate::pure::view::HasView;

/// Pure boolean predicate trait: automatically granted to any [`HasNot`] operator where both itself and its negation [`Not<Self>`](Not) implement boolean [`PureFunc`] on `Input`.
///
/// Using the supertrait associated-type bound `HasNot<Not: PureFunc<Input, Output = bool>>` (without cyclic recursion) statically locks bidirectional domain symmetry at the predicate layer:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::pred::{HasNot, Pred};
///
/// struct IsOdd;
/// struct IsEven;
/// unsafe impl HasNot for IsOdd { type Not = IsEven; }
/// unsafe impl HasNot for IsEven { type Not = IsOdd; }
///
/// struct BadFloat(f64);
/// unsafe impl<'a> PureFunc<&'a BadFloat> for IsOdd {
///     type Output = bool;
///     fn call(x: &'a BadFloat) -> bool { x.0 == 1.0 }
/// }
///
/// fn require_pred<P: for<'a> Pred<&'a BadFloat>>() {}
/// // Pred statically requires the negated predicate Not<IsOdd> (IsEven) to also implement boolean PureFunc, failing to compile here.
/// require_pred::<IsOdd>();
/// ```
pub trait Pred<Input>:
    PureFunc<Input, Output = bool> + HasNot<Not: PureFunc<Input, Output = bool>>
{
}

impl<Input, P> Pred<Input> for P where
    P: PureFunc<Input, Output = bool> + HasNot<Not: PureFunc<Input, Output = bool>>
{
}

/// View-level boolean predicate trait: automatically granted to any type `P` satisfying the excluded-middle invertible predicate [`Pred`] over `T`'s canonical pure view `&'a T::View`.
///
/// Used directly as the struct bound on [`Subset<P, T>`](crate::subset::Subset), statically ruling out invalid predicates (e.g., `Subset<u8, u8>`),
/// one-sided predicates missing their negation, and non-purely-observable carriers. Because [`HasView::View`] is idempotent (`View<View = Self::View>`),
/// any `P: PredOnView<T>` automatically satisfies `P: PredOnView<T::View>` and `Not<P>: PredOnView<T>`:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::subset::Subset;
///
/// struct HalfPred;
/// unsafe impl<'a> PureFunc<&'a u8> for HalfPred {
///     type Output = bool;
///     fn call(x: &'a u8) -> bool { *x > 0 }
/// }
///
/// // A one-sided function without AutoNot / HasNot does not satisfy PredOnView, statically rejecting Subset construction.
/// fn reject_half_pred(_s: Subset<HalfPred, u8>) {}
/// ```
pub trait PredOnView<T: ?Sized + HasView>: for<'a> Pred<&'a T::View> {}

impl<T: ?Sized + HasView, P> PredOnView<T> for P where P: for<'a> Pred<&'a T::View> {}

/// Involutive logical negation contract: maps a predicate to its strictly complementary negated predicate type such that double negation returns `Self` (`Not<Not<P>> == P`).
///
/// If a custom predicate has no separately named negation type, implement the safe marker [`AutoNot`] instead to opt into [`RawNot`]-based negation without writing `unsafe impl HasNot`.
/// Prefer the type alias [`Not<P>`] when expressing logical negation in type signatures.
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. **Symmetric input domains**: for every input type `Input`, `Self: PureFunc<Input, Output = bool>` and `Self::Not: PureFunc<Input, Output = bool>` must either both hold or both not hold;
/// 2. **Strict boolean complementarity**: on every input domain where `Self: Pred<Input>`, evaluating `Self::Not::call` and `Self::call` on the same valid input
///    must always produce strictly opposite boolean values (identically equal to `!Self::call`).
pub unsafe trait HasNot: Sized {
    /// Negated predicate type obtained by logically negating `Self` (double negation must return `Self`).
    type Not: HasNot<Not = Self>;
}

/// Type alias for logical predicate negation: maps directly to `P`'s negated predicate type at compile time and automatically eliminates double negation.
pub type Not<P> = <P as HasNot>::Not;

/// Safe automatic-negation marker for one-sided predicates: automatically provides a [`RawNot`]-based [`HasNot`] implementation for predicates without a separately named negation type.
///
/// Statically mutually exclusive with manual [`HasNot`] implementations; implementing both triggers compiler error `E0119`:
///
/// ```compile_fail,E0119
/// use fy_refine_core::pure::pred::{AutoNot, HasNot};
///
/// struct DualPred;
/// struct DualNeg;
/// unsafe impl HasNot for DualPred { type Not = DualNeg; }
/// unsafe impl HasNot for DualNeg { type Not = DualPred; }
///
/// // A predicate with a manually specified negation cannot also implement AutoNot.
/// impl AutoNot for DualPred {}
/// ```
pub trait AutoNot: Sized {}

/// Generic logical-negation wrapper operator for one-sided predicates: returns `!P::call(input)` upon evaluation.
///
/// Implements [`HasNot`] only when `P: AutoNot`, statically preventing accidental wrapping of predicates that already have a dedicated negation type:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::pred::{HasNot, RawNot};
///
/// struct Eq0;
/// struct Ne0;
/// unsafe impl HasNot for Eq0 { type Not = Ne0; }
/// unsafe impl HasNot for Ne0 { type Not = Eq0; }
///
/// fn require_has_not<P: HasNot>() {}
/// // Eq0 does not implement AutoNot; RawNot<Eq0> is statically rejected as an invertible negated predicate.
/// require_has_not::<RawNot<Eq0>>();
/// ```
pub struct RawNot<P>(Invariant<P>);

impl<P> fmt::Debug for RawNot<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RawNot")
    }
}

// SAFETY: `P` satisfies `PureFunc<Input, Output = bool>` (total, side-effect-free, free of non-exclusive mutable reads, and subset-consistent); applying `!` to its boolean output preserves all purity guarantees.
unsafe impl<Input, P: AutoNot + PureFunc<Input, Output = bool>> PureFunc<Input> for RawNot<P> {
    type Output = bool;

    #[inline]
    fn call(input: Input) -> bool {
        !P::call(input)
    }
}

// SAFETY: `RawNot<P>` implements `PureFunc<Input, Output = bool>` if and only if `P` does (strictly symmetric input domains),
// and `RawNot<P>::call(input)` is defined directly as `!P::call(input)` (strictly complementary boolean values on the same input).
unsafe impl<P: AutoNot> HasNot for P {
    type Not = RawNot<P>;
}

// SAFETY: Exact inverse of `unsafe impl<P: AutoNot> HasNot for P`, with identical input domain and `!(!P::call(input)) == P::call(input)`.
unsafe impl<P: AutoNot> HasNot for RawNot<P> {
    type Not = P;
}

#[cfg(test)]
mod tests {
    use crate::pure::func::PureFunc;

    use super::{AutoNot, Not, Pred, RawNot};

    struct IsAnswer;
    impl AutoNot for IsAnswer {}
    // SAFETY: Deterministic comparison on a primitive scalar.
    unsafe impl<'a> PureFunc<&'a u8> for IsAnswer {
        type Output = bool;

        fn call(x: &'a u8) -> bool {
            *x == 42
        }
    }

    const fn require_ref_pred<P: for<'a> Pred<&'a T>, T: ?Sized>() {}

    const fn assert_implied_negated_pred<P: for<'a> Pred<&'a T>, T: ?Sized>() {
        require_ref_pred::<Not<P>, T>();
    }

    #[test]
    fn auto_not_involution_and_complement() {
        assert_implied_negated_pred::<IsAnswer, u8>();
        assert_implied_negated_pred::<RawNot<IsAnswer>, u8>();
        assert!(IsAnswer::call(&42));
        assert!(!<Not<IsAnswer>>::call(&42));
        assert!(<Not<Not<IsAnswer>>>::call(&42));
        assert!(!IsAnswer::call(&7));
        assert!(<Not<IsAnswer>>::call(&7));
    }
}
