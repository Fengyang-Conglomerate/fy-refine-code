//! Conditional branching and dependent refinement control-flow operators ([`IfElse`] / [`RefineIf`] / [`AndThen`] / [`ImpliesThen`] / [`OrElse`]).

use core::fmt;

use crate::Invariant;
use crate::pure::func::PureFunc;
use crate::pure::pred::{HasNot, Not, Pred, PredOnView};
use crate::pure::ty::PureClone;
use crate::pure::view::HasView;
use crate::subset::Subset;

/// Non-dependent two-way conditional control-flow operator: `x -> if Cond(x.clone()) { ThenFn(x) } else { ElseFn(x) }` (requires `I: PureClone`).
///
/// Both branches receive the exact same input type `I` as the condition (under `PredOnView<T>` this is `&'a T::View`, which is naturally `Copy + PureClone`).
/// When `ThenFn` and `ElseFn` are involutive predicates, [`Not<IfElse<Cond, ThenFn, ElseFn>>`](Not) folds directly to `IfElse<Cond, Not<ThenFn>, Not<ElseFn>>`.
pub struct IfElse<Cond, ThenFn, ElseFn>(Invariant<(Cond, ThenFn, ElseFn)>);

// SAFETY: `I: PureClone` guarantees the cloned copy is observationally identical to the original; the original is moved into the sole taken branch with zero implicit drops, guaranteed termination, and no side effects.
unsafe impl<I, Out, Cond, ThenFn, ElseFn> PureFunc<I> for IfElse<Cond, ThenFn, ElseFn>
where
    I: PureClone,
    Cond: Pred<I>,
    ThenFn: PureFunc<I, Output = Out>,
    ElseFn: PureFunc<I, Output = Out>,
{
    type Output = Out;

    #[inline]
    fn call(input: I) -> Out {
        if Cond::call(input.clone()) {
            ThenFn::call(input)
        } else {
            ElseFn::call(input)
        }
    }
}

// SAFETY: Keeps `Cond` unchanged and applies involutive negation to both output branches; domains are symmetric and truth values are strictly complementary on all valid inputs.
unsafe impl<Cond, ThenFn: HasNot, ElseFn: HasNot> HasNot for IfElse<Cond, ThenFn, ElseFn> {
    type Not = IfElse<Cond, Not<ThenFn>, Not<ElseFn>>;
}

/// Dependent refinement conditional branching operator: `&'a T -> if P(x.view()) { ThenFn(&'a Subset<P, T>) } else { ElseFn(&'a Subset<Not<P>, T>) }` (supports `T: ?Sized`).
///
/// Automatically refines the shared borrow with zero cost into `&'a Subset<P, T>` or `&'a Subset<Not<P>, T>` by the law of excluded middle,
/// allowing `ThenFn` / `ElseFn` to safely invoke operators unlocked only on refined subsets (such as [`Index<0>`](crate::func::index::Index), [`UnwrapSome`](super::UnwrapSome), or canonical float comparisons).
/// Holding `&'a T` directly in the trait header (without requiring explicit `T: 'a`) makes it natively compatible with `for<'a>` bounds on non-`'static` borrowed carriers; only `P: 'a` and `Not<P>: 'a` are needed (automatically satisfied by all built-in and standard ZST predicates).
pub struct RefineIf<P, ThenFn, ElseFn>(Invariant<(P, ThenFn, ElseFn)>);

// SAFETY: Evaluates `P` once on the canonical read-only view; reinterprets at zero cost as `&'a Subset<P, T>` for `ThenFn` if true,
// or as `&'a Subset<Not<P>, T>` for `ElseFn` if false by the `HasNot` complementarity contract; `&'a T` in the header preserves non-`'static` compatibility.
unsafe impl<'a, T, Out, P, ThenFn, ElseFn> PureFunc<&'a T> for RefineIf<P, ThenFn, ElseFn>
where
    T: ?Sized + HasView,
    P: 'a + PredOnView<T>,
    Not<P>: 'a,
    ThenFn: PureFunc<&'a Subset<P, T>, Output = Out>,
    ElseFn: PureFunc<&'a Subset<Not<P>, T>, Output = Out>,
{
    type Output = Out;

    #[inline]
    fn call(input: &'a T) -> Out {
        if P::call(input.view()) {
            // SAFETY: Just verified `P::call(input.view()) == true`, which holds for the entire borrow lifetime.
            ThenFn::call(unsafe { Subset::from_ref_unchecked(input) })
        } else {
            // SAFETY: `P::call(input.view()) == false` implies `Not<P>` holds for the entire borrow lifetime by the `HasNot` complementarity contract.
            ElseFn::call(unsafe { Subset::from_ref_unchecked(input) })
        }
    }
}

// SAFETY: Keeps condition `P` unchanged and applies involutive negation to both dependent branches; domains are symmetric and truth values are strictly complementary on the same `&'a T`.
unsafe impl<P, ThenFn: HasNot, ElseFn: HasNot> HasNot for RefineIf<P, ThenFn, ElseFn> {
    type Not = RefineIf<P, Not<ThenFn>, Not<ElseFn>>;
}

/// Dependent refinement short-circuiting conjunction predicate: `&'a T -> P(x.view()) && Q(&'a Subset<P, T>)` (supports `T: ?Sized`; negation: [`ImpliesThen<P, Not<Q>>`]).
///
/// Only constructs `&'a Subset<P, T>` (at zero cost) and evaluates the dependent predicate `Q` when `P` holds.
/// Typical examples: `AndThen<IsNonEmpty, Then<Index<0>, Gt0>>`, `AndThen<IsSome, Then<UnwrapSome, Gt0>>`.
/// Requires no explicit `T: 'a`, natively supporting `for<'a>` predicate composition on non-`'static` borrowed carriers (only `P: 'a` is needed).
pub struct AndThen<P, Q>(Invariant<(P, Q)>);

/// Dependent refinement short-circuiting material implication predicate: `&'a T -> (!P(x.view())) || Q(&'a Subset<P, T>)` (supports `T: ?Sized`; negation: [`AndThen<P, Not<Q>>`]).
///
/// Short-circuits to `true` (vacuously true) when `P` is false; when `P` holds, constructs `&'a Subset<P, T>` at zero cost and evaluates `Q`.
pub struct ImpliesThen<P, Q>(Invariant<(P, Q)>);

/// Dependent refinement short-circuiting disjunction alias: `&'a T -> P(x.view()) || Q(&'a Subset<Not<P>, T>)` (defined as `ImpliesThen<Not<P>, Q>`).
///
/// Automatically folds under negation to `AndThen<Not<P>, Not<Q>>`.
pub type OrElse<P, Q> = ImpliesThen<Not<P>, Q>;

// SAFETY: Short-circuits on `P(input.view())`; only reinterprets as `&'a Subset<P, T>` and calls `Q` when `true`; terminating and side-effect free.
unsafe impl<'a, T, P, Q> PureFunc<&'a T> for AndThen<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + PredOnView<T>,
    Q: Pred<&'a Subset<P, T>>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        if P::call(input.view()) {
            // SAFETY: Just verified `P::call(input.view()) == true`, which holds for the entire borrow lifetime.
            Q::call(unsafe { Subset::from_ref_unchecked(input) })
        } else {
            false
        }
    }
}

// SAFETY: Short-circuits on `P(input.view())`; returns `true` (vacuously) when `false`, otherwise reinterprets as `&'a Subset<P, T>` and calls `Q`.
unsafe impl<'a, T, P, Q> PureFunc<&'a T> for ImpliesThen<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + PredOnView<T>,
    Q: Pred<&'a Subset<P, T>>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        if P::call(input.view()) {
            // SAFETY: Just verified `P::call(input.view()) == true`, which holds for the entire borrow lifetime.
            Q::call(unsafe { Subset::from_ref_unchecked(input) })
        } else {
            true
        }
    }
}

// SAFETY: `!(p && q(sub_p)) == (!p || !q(sub_p))`; both sides share identical input-domain constraints and strictly complementary truth values.
unsafe impl<P, Q: HasNot> HasNot for AndThen<P, Q> {
    type Not = ImpliesThen<P, Not<Q>>;
}

// SAFETY: Strict symmetric inverse of `HasNot for AndThen<P, Q>`.
unsafe impl<P, Q: HasNot> HasNot for ImpliesThen<P, Q> {
    type Not = AndThen<P, Not<Q>>;
}

/// Nominal-precondition dependent short-circuiting conjunction predicate: `&'a T -> P(x.view()) && Q(&'a Subset<P, T>)` (supports `T: ?Sized`; negation: [`ImpliesThenHeld<P, Not<Q>>`]).
///
/// **Intended role**: This type and [`ImpliesThenHeld`] primarily serve as intermediate predicates during exact proof decomposition (use [`AndThen`] / [`ImpliesThen`] for everyday dependent conjunctions).
/// If [`AndThenHeld`] is used directly as a top-level checked predicate, the exact error for its dual [`ImpliesThenHeld`] degrades to a leaf error without splitting the failure path of antecedent `P`.
///
/// Evaluation semantics are identical to [`AndThen<P, Q>`], but its exact proof trace **tracks only the dependent consequent `Q`** (omitting any branch trace for antecedent `P`).
/// When an `AndThen<P, Q>` with a branching antecedent (e.g., `AndThen<IsCanonical, Gt0>`) is expanded via `BranchSplit`, it produces `AndFork<P::FirstPred, AndThenHeld<P, Q>>`:
/// the left arm losslessly preserves `P`'s exact branch, while the right arm retains the nominal antecedent subset `&'a Subset<P, T>` (keeping monotonic markers like `HasCanonicalF32` active) without re-expanding `P`.
pub struct AndThenHeld<P, Q>(Invariant<(P, Q)>);

/// Strict logical dual of [`AndThenHeld<P, Q>`]: `&'a T -> (!P(x.view())) || Q(&'a Subset<P, T>)` (negation: [`AndThenHeld<P, Not<Q>>`]; primarily an intermediate decomposition state—use [`ImpliesThen`] for everyday use).
pub struct ImpliesThenHeld<P, Q>(Invariant<(P, Q)>);

// SAFETY: Short-circuits on `P(input.view())`; only reinterprets as `&'a Subset<P, T>` and calls `Q` when `true`; terminating and side-effect free.
unsafe impl<'a, T, P, Q> PureFunc<&'a T> for AndThenHeld<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + PredOnView<T>,
    Q: Pred<&'a Subset<P, T>>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        if P::call(input.view()) {
            // SAFETY: Just verified `P::call(input.view()) == true`, which holds for the entire borrow lifetime.
            Q::call(unsafe { Subset::from_ref_unchecked(input) })
        } else {
            false
        }
    }
}

// SAFETY: Strict dual of `AndThenHeld`: returns `true` vacuously when `P` is false, otherwise evaluates `Q(&'a Subset<P, T>)`.
unsafe impl<'a, T, P, Q> PureFunc<&'a T> for ImpliesThenHeld<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + PredOnView<T>,
    Q: Pred<&'a Subset<P, T>>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        if P::call(input.view()) {
            // SAFETY: Just verified `P::call(input.view()) == true`, which holds for the entire borrow lifetime.
            Q::call(unsafe { Subset::from_ref_unchecked(input) })
        } else {
            true
        }
    }
}

// SAFETY: `!(p && q(sub_p)) == (!p || !q(sub_p))`; both sides share identical input-domain constraints and strictly complementary truth values.
unsafe impl<P, Q: HasNot> HasNot for AndThenHeld<P, Q> {
    type Not = ImpliesThenHeld<P, Not<Q>>;
}

// SAFETY: Strict symmetric inverse of `HasNot for AndThenHeld<P, Q>`.
unsafe impl<P, Q: HasNot> HasNot for ImpliesThenHeld<P, Q> {
    type Not = AndThenHeld<P, Not<Q>>;
}

impl<Cond, ThenFn, ElseFn> fmt::Debug for IfElse<Cond, ThenFn, ElseFn> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IfElse")
    }
}

impl<P, ThenFn, ElseFn> fmt::Debug for RefineIf<P, ThenFn, ElseFn> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RefineIf")
    }
}

impl<P, Q> fmt::Debug for AndThen<P, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AndThen")
    }
}

impl<P, Q> fmt::Debug for ImpliesThen<P, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ImpliesThen")
    }
}

impl<P, Q> fmt::Debug for AndThenHeld<P, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("AndThenHeld")
    }
}

impl<P, Q> fmt::Debug for ImpliesThenHeld<P, Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ImpliesThenHeld")
    }
}
