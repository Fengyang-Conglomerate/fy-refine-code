//! Single-pass short-circuiting exact decision engine ([`DecideByKind`]) and view-level checked predicate protocol ([`CheckPredOnView`]):
//! evaluates predicates once in their original logical order while producing either an exact positive or exact negative trace.

use crate::func::branch::{
    AndThen, AndThenHeld, BaseOptView, BaseResErrView, BaseResOkView, IfElse, ImpliesThen,
    ImpliesThenHeld, IsErrAnd, IsErrOr, IsNoneOr, IsOkAnd, IsOkOr, IsSomeAnd, Match, MatchExcept,
    NotVariantOrCheck, NotVariantOrOn, OnCheckOnly, OnOnly, RefineIf, SkippedOrMatch,
};
use crate::func::logic::{AndFork, AndPair, IffFork, IffPair, OrFork, OrPair, XorFork, XorPair};
use crate::func::wire::pair::{WithLeftRef, WithRightRef};
use crate::func::wire::single::{ByRef, Then};
use crate::pure::func::PureFunc;
use crate::pure::pred::{HasNot, Not, Pred, PredOnView};
use crate::pure::ty::{HasBase, PureClone, PureDrop};
use crate::pure::variant::{
    AllHandled, Cons, HasVariants, IntoCons, MatchVariants, NegateArm, NegateArms, Nil, On,
    OnCheck, SkipVariants, TakeVariantAt, Variant, VariantCheck, VariantExtract, Wild,
};
use crate::pure::view::HasView;
use crate::subset::Subset;

use super::trace::{
    AndTrace, CompositeKind, HasPredKind, HasTrace, LeafKind, LeafTrace, MatchArmsTrace, OrTrace,
    PredKind, TraceByKind, TraceOf,
};

/// Single-pass short-circuiting exact decision protocol: evaluates `Self` on read-only `Input`, returning either the positive [`TraceByKind::Trace`] or the negative [`TraceOf<Not<Self>>`].
///
/// # Safety
///
/// Implementors must guarantee that:
/// 1. `Ok(t)` is returned iff `Self::call(input) == true`, with `t` accurately recording the satisfied sub-path;
/// 2. `Err(e)` is returned iff `Self::call(input) == false`, with `e` accurately recording the satisfied counter-path (`Not<Self>`);
/// 3. Short-circuit and single-evaluation semantics are strictly preserved with no extra side effects.
pub unsafe trait DecideByKind<Kind: PredKind, Input>: HasNot + TraceByKind<Kind>
where
    Not<Self>: HasTrace,
{
    /// Performs single-pass short-circuit evaluation and returns the exact execution trace.
    ///
    /// # Errors
    ///
    /// Returns `Err(TraceOf<Not<Self>>)` recording the exact failing path when `Self::call(input) == false`.
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>>;
}

/// Summary protocol for checked view predicates (extending [`PredOnView`] with bidirectional exact trace decisions):
/// automatically implemented for every predicate supporting single-pass short-circuit exact decisions on **both sides** over `T`'s canonical pure observation view.
///
/// Automatically covers all built-in predicates, logical combinators, and downstream custom predicates implementing [`AutoNot`](crate::pure::pred::AutoNot),
/// and is closed under duality (`P: CheckPredOnView<T>` implies `Not<P>: CheckPredOnView<T>`),
/// supplying a single concise bound for checked entry points like [`Subset::try_from_val`](crate::subset::Subset::try_from_val) and [`Subset::try_prove_val`](crate::subset::Subset::try_prove_val).
pub trait CheckPredOnView<T: ?Sized + HasView>:
    PredOnView<T>
    + HasTrace
    + HasNot<
        Not: HasTrace
                 + for<'a> DecideByKind<<<Self as HasNot>::Not as HasPredKind>::Kind, &'a T::View>,
    > + for<'a> DecideByKind<<Self as HasPredKind>::Kind, &'a T::View>
{
}

impl<T: ?Sized + HasView, P> CheckPredOnView<T> for P where
    P: PredOnView<T>
        + HasTrace
        + HasNot<
            Not: HasTrace
                     + for<'a> DecideByKind<<<P as HasNot>::Not as HasPredKind>::Kind, &'a T::View>,
        > + for<'a> DecideByKind<<P as HasPredKind>::Kind, &'a T::View>
{
}

mod sealed {
    use crate::pure::pred::Not;
    use crate::pure::variant::{
        AllHandled, Cons, HasVariants, NegateArm, NegateArms, Nil, On, OnCheck, TakeVariantAt,
        Variant, VariantCheck, VariantExtract, Wild,
    };

    use super::{DecideByKind, HasPredKind, HasTrace, MatchArmsDecide, MatchArmsTrace};

    pub trait MatchArmsDecideSealed<E: HasVariants, Rem, C> {}

    impl<E, Rem, C, F> MatchArmsDecideSealed<E, Rem, C> for Cons<Wild<F>, Nil>
    where
        E: HasVariants,
        F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
        Not<F>: HasTrace,
    {
    }

    impl<E, Rem, C, V, F> MatchArmsDecideSealed<E, Rem, C> for Cons<On<V, F>, Nil>
    where
        E: VariantExtract<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        Rem::Rest: AllHandled,
        F: HasPredKind + DecideByKind<F::Kind, (E::Payload, C)>,
        Not<F>: HasTrace,
    {
    }

    impl<E, Rem, C, V, F, H2, T2> MatchArmsDecideSealed<E, Rem, C> for Cons<On<V, F>, Cons<H2, T2>>
    where
        E: VariantExtract<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        F: HasPredKind + DecideByKind<F::Kind, (E::Payload, C)>,
        Not<F>: HasTrace,
        H2: NegateArm,
        T2: NegateArms,
        Cons<H2, T2>: MatchArmsDecide<E, Rem::Rest, C>,
        Cons<H2::Not, T2::Not>: MatchArmsTrace,
    {
    }

    impl<E, Rem, C, V, F> MatchArmsDecideSealed<E, Rem, C> for Cons<OnCheck<V, F>, Nil>
    where
        E: VariantCheck<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        Rem::Rest: AllHandled,
        F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
        Not<F>: HasTrace,
    {
    }

    impl<E, Rem, C, V, F, H2, T2> MatchArmsDecideSealed<E, Rem, C> for Cons<OnCheck<V, F>, Cons<H2, T2>>
    where
        E: VariantCheck<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
        Not<F>: HasTrace,
        H2: NegateArm,
        T2: NegateArms,
        Cons<H2, T2>: MatchArmsDecide<E, Rem::Rest, C>,
        Cons<H2::Not, T2::Not>: MatchArmsTrace,
    {
    }
}

// SAFETY: Leaf predicates evaluate `Self::call(input)` once; `Not<Self>` is the dual leaf predicate whose trace is also `LeafTrace`.
unsafe impl<P, Input> DecideByKind<LeafKind, Input> for P
where
    P: Pred<Input>,
    Not<P>: HasPredKind<Kind = LeafKind> + TraceByKind<LeafKind, Trace = LeafTrace>,
{
    #[inline]
    fn decide(input: Input) -> Result<LeafTrace, TraceOf<Not<P>>> {
        if P::call(input) {
            Ok(LeafTrace::NEW)
        } else {
            Err(LeafTrace::NEW)
        }
    }
}

// SAFETY: Short-circuits on `F` first: if `F` is false, returns `OrTrace::first(f_err)` (dropping `input` via `PureClone: PureDrop`);
// if `F` is true, evaluates `S` and builds `AndTrace(f_ok, s_ok)` or `OrTrace::second(AndTrace(f_ok, s_err))`.
unsafe impl<F, S, Input> DecideByKind<CompositeKind, Input> for AndFork<F, S>
where
    Input: PureClone,
    F: HasPredKind + DecideByKind<F::Kind, Input>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, Input>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match F::decide(input.clone()) {
            Err(f_err) => Err(OrTrace::first(f_err)),
            Ok(f_ok) => match S::decide(input) {
                Ok(s_ok) => Ok(AndTrace(f_ok, s_ok)),
                Err(s_err) => Err(OrTrace::second(AndTrace(f_ok, s_err))),
            },
        }
    }
}

// SAFETY: Strictly dual to `AndFork`: evaluates `F` first, short-circuits `OrTrace::first(f_ok)` when true, else evaluates `S`.
unsafe impl<F, S, Input> DecideByKind<CompositeKind, Input> for OrFork<F, S>
where
    Input: PureClone,
    F: HasPredKind + DecideByKind<F::Kind, Input>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, Input>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match F::decide(input.clone()) {
            Ok(f_ok) => Ok(OrTrace::first(f_ok)),
            Err(f_err) => match S::decide(input) {
                Ok(s_ok) => Ok(OrTrace::second(AndTrace(f_err, s_ok))),
                Err(s_err) => Err(AndTrace(f_err, s_err)),
            },
        }
    }
}

// SAFETY: Evaluates `F` and `S` once each; the 4 truth-table cases map cleanly into `XorFork` (T/F or F/T) or `IffFork` (T/T or F/F).
unsafe impl<F, S, Input> DecideByKind<CompositeKind, Input> for XorFork<F, S>
where
    Input: PureClone,
    F: HasPredKind + DecideByKind<F::Kind, Input>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, Input>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match (F::decide(input.clone()), S::decide(input)) {
            (Ok(f_ok), Err(s_err)) => Ok(OrTrace::first(AndTrace(f_ok, s_err))),
            (Err(f_err), Ok(s_ok)) => Ok(OrTrace::second(AndTrace(f_err, s_ok))),
            (Ok(f_ok), Ok(s_ok)) => Err(OrTrace::first(AndTrace(f_ok, s_ok))),
            (Err(f_err), Err(s_err)) => Err(OrTrace::second(AndTrace(f_err, s_err))),
        }
    }
}

// SAFETY: Strictly complementary to `XorFork`; the 4 truth-table cases map cleanly into `IffFork` or `XorFork`.
unsafe impl<F, S, Input> DecideByKind<CompositeKind, Input> for IffFork<F, S>
where
    Input: PureClone,
    F: HasPredKind + DecideByKind<F::Kind, Input>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, Input>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match (F::decide(input.clone()), S::decide(input)) {
            (Ok(f_ok), Ok(s_ok)) => Ok(OrTrace::first(AndTrace(f_ok, s_ok))),
            (Err(f_err), Err(s_err)) => Ok(OrTrace::second(AndTrace(f_err, s_err))),
            (Ok(f_ok), Err(s_err)) => Err(OrTrace::first(AndTrace(f_ok, s_err))),
            (Err(f_err), Ok(s_ok)) => Err(OrTrace::second(AndTrace(f_err, s_ok))),
        }
    }
}

// SAFETY: Short-circuiting pair conjunction; requires only `B: PureDrop` (when `F` fails and drops `b`).
unsafe impl<F, S, A, B> DecideByKind<CompositeKind, (A, B)> for AndPair<F, S>
where
    B: PureDrop,
    F: HasPredKind + DecideByKind<F::Kind, A>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, B>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide((a, b): (A, B)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match F::decide(a) {
            Err(f_err) => Err(OrTrace::first(f_err)),
            Ok(f_ok) => match S::decide(b) {
                Ok(s_ok) => Ok(AndTrace(f_ok, s_ok)),
                Err(s_err) => Err(OrTrace::second(AndTrace(f_ok, s_err))),
            },
        }
    }
}

// SAFETY: Short-circuiting pair disjunction; requires only `B: PureDrop` (when `F` succeeds and drops `b`).
unsafe impl<F, S, A, B> DecideByKind<CompositeKind, (A, B)> for OrPair<F, S>
where
    B: PureDrop,
    F: HasPredKind + DecideByKind<F::Kind, A>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, B>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide((a, b): (A, B)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match F::decide(a) {
            Ok(f_ok) => Ok(OrTrace::first(f_ok)),
            Err(f_err) => match S::decide(b) {
                Ok(s_ok) => Ok(OrTrace::second(AndTrace(f_err, s_ok))),
                Err(s_err) => Err(AndTrace(f_err, s_err)),
            },
        }
    }
}

// SAFETY: Pairwise XOR consumes both `a` and `b` directly (no `PureDrop` needed).
unsafe impl<F, S, A, B> DecideByKind<CompositeKind, (A, B)> for XorPair<F, S>
where
    F: HasPredKind + DecideByKind<F::Kind, A>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, B>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide((a, b): (A, B)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match (F::decide(a), S::decide(b)) {
            (Ok(f_ok), Err(s_err)) => Ok(OrTrace::first(AndTrace(f_ok, s_err))),
            (Err(f_err), Ok(s_ok)) => Ok(OrTrace::second(AndTrace(f_err, s_ok))),
            (Ok(f_ok), Ok(s_ok)) => Err(OrTrace::first(AndTrace(f_ok, s_ok))),
            (Err(f_err), Err(s_err)) => Err(OrTrace::second(AndTrace(f_err, s_err))),
        }
    }
}

// SAFETY: Pairwise logical equivalence consumes both `a` and `b` directly (no `PureDrop` needed).
unsafe impl<F, S, A, B> DecideByKind<CompositeKind, (A, B)> for IffPair<F, S>
where
    F: HasPredKind + DecideByKind<F::Kind, A>,
    Not<F>: HasTrace,
    S: HasPredKind + DecideByKind<S::Kind, B>,
    Not<S>: HasTrace,
{
    #[inline]
    fn decide((a, b): (A, B)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match (F::decide(a), S::decide(b)) {
            (Ok(f_ok), Ok(s_ok)) => Ok(OrTrace::first(AndTrace(f_ok, s_ok))),
            (Err(f_err), Err(s_err)) => Ok(OrTrace::second(AndTrace(f_err, s_err))),
            (Ok(f_ok), Err(s_err)) => Err(OrTrace::first(AndTrace(f_ok, s_err))),
            (Err(f_err), Ok(s_ok)) => Err(OrTrace::second(AndTrace(f_err, s_ok))),
        }
    }
}

// SAFETY: Evaluates the leading pure function `F::call(input)` once and passes the result to inner `P::decide`, never recomputing `F`.
unsafe impl<F, P, Input> DecideByKind<CompositeKind, Input> for Then<F, P>
where
    F: PureFunc<Input>,
    P: HasPredKind + DecideByKind<P::Kind, F::Output>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        P::decide(F::call(input))
    }
}

// SAFETY: Borrows `&input` in the current stack frame for `P::decide` to produce a lifetime-free pure-tag trace, then safely drops `input` via `Input: PureDrop`.
unsafe impl<P, Input> DecideByKind<CompositeKind, Input> for ByRef<P>
where
    Input: PureDrop,
    P: HasPredKind + for<'a> DecideByKind<P::Kind, &'a Input>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        P::decide(&input)
    }
}

// SAFETY: Borrows `&left` in the current stack frame alongside `right` for single-pass `P::decide`, then safely drops `left` via `A: PureDrop`.
unsafe impl<P, A, B> DecideByKind<CompositeKind, (A, B)> for WithLeftRef<P>
where
    A: PureDrop,
    P: HasPredKind + for<'a> DecideByKind<P::Kind, (&'a A, B)>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide((left, right): (A, B)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        P::decide((&left, right))
    }
}

// SAFETY: Borrows `&right` in the current stack frame alongside `left` for single-pass `P::decide`, then safely drops `right` via `B: PureDrop`.
unsafe impl<P, A, B> DecideByKind<CompositeKind, (A, B)> for WithRightRef<P>
where
    B: PureDrop,
    P: HasPredKind + for<'b> DecideByKind<P::Kind, (A, &'b B)>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide((left, right): (A, B)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        P::decide((left, &right))
    }
}

/// Sealed single-pass exact decision engine for match-arm lists, isomorphic to [`MatchVariants`]:
/// follows the same variant-discharge path, evaluating once to produce either a positive or negative trace.
///
/// Downstream crates cannot forge an implementation via local types to bypass parameterized sealing:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::pred::AutoNot;
/// use fy_refine_core::pure::variant::{Cons, Nil, Wild};
/// use fy_refine_core::subset::exact::{LeafTrace, MatchArmsDecide};
///
/// struct LocalPred;
/// impl AutoNot for LocalPred {}
/// struct LocalRem;
///
/// unsafe impl MatchArmsDecide<Option<u8>, LocalRem, ()> for Cons<Wild<LocalPred>, Nil> {
///     unsafe fn decide_arms(_: Option<u8>, _: ()) -> Result<LeafTrace, LeafTrace> {
///         Ok(unsafe { core::mem::zeroed() })
///     }
/// }
/// ```
///
/// # Safety
///
/// Implementors must guarantee that whenever `val` belongs to the remaining undischarged reachable variants in `Rem`,
/// `decide_arms` dispatches once on `val` and performs one exact decision on the matching arm,
/// returning a pure-tag trace matching either positive `Self::Trace` or negative `<Self::Not as MatchArmsTrace>::Trace`.
pub unsafe trait MatchArmsDecide<E: HasVariants, Rem, C>:
    MatchArmsTrace + NegateArms<Not: MatchArmsTrace> + sealed::MatchArmsDecideSealed<E, Rem, C>
{
    /// Performs a single-pass exact decision on `(val, ctx)` over the remaining variant list `Rem`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `val`'s runtime variant is among the undischarged (`!Handled`) reachable variants in `Rem`.
    ///
    /// # Errors
    ///
    /// Returns the exact trace for the negated match-arm list when the matched arm evaluates to `false`.
    unsafe fn decide_arms(
        val: E,
        ctx: C,
    ) -> Result<Self::Trace, <Self::Not as MatchArmsTrace>::Trace>;
}

// SAFETY: Trailing wildcard arm delegates directly to `F::decide((val, ctx))`, preserving single evaluation and symmetric traces.
unsafe impl<E, Rem, C, F> MatchArmsDecide<E, Rem, C> for Cons<Wild<F>, Nil>
where
    E: HasVariants,
    F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
    Not<F>: HasTrace,
{
    #[inline]
    unsafe fn decide_arms(
        val: E,
        ctx: C,
    ) -> Result<Self::Trace, <Self::Not as MatchArmsTrace>::Trace> {
        F::decide((val, ctx))
    }
}

// SAFETY: For the final `On<V, F>` arm, the caller precondition plus `Rem::Rest: AllHandled` guarantee `extract` yields `Ok(payload)`, delegating directly to `F::decide`.
unsafe impl<E, Rem, C, V, F> MatchArmsDecide<E, Rem, C> for Cons<On<V, F>, Nil>
where
    E: VariantExtract<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    Rem::Rest: AllHandled,
    F: HasPredKind + DecideByKind<F::Kind, (E::Payload, C)>,
    Not<F>: HasTrace,
{
    #[inline]
    unsafe fn decide_arms(
        val: E,
        ctx: C,
    ) -> Result<Self::Trace, <Self::Not as MatchArmsTrace>::Trace> {
        let Ok(payload) = val.extract() else {
            debug_assert!(
                false,
                "MatchArmsDecide last On arm reached unmatched variant"
            );
            // SAFETY: As in `MatchVariants`, prior variant discharge and `Rem::Rest: AllHandled` make this branch unreachable.
            unsafe { core::hint::unreachable_unchecked() }
        };
        F::decide((payload, ctx))
    }
}

// SAFETY: Returns `OrTrace::first(ok/err)` when the leading arm matches, or recurses on `Rem::Rest` wrapping in `OrTrace::second` otherwise.
unsafe impl<E, Rem, C, V, F, H2, T2> MatchArmsDecide<E, Rem, C> for Cons<On<V, F>, Cons<H2, T2>>
where
    E: VariantExtract<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    F: HasPredKind + DecideByKind<F::Kind, (E::Payload, C)>,
    Not<F>: HasTrace,
    H2: NegateArm,
    T2: NegateArms,
    Cons<H2, T2>: MatchArmsDecide<E, Rem::Rest, C>,
    Cons<H2::Not, T2::Not>: MatchArmsTrace,
{
    #[inline]
    unsafe fn decide_arms(
        val: E,
        ctx: C,
    ) -> Result<Self::Trace, <Self::Not as MatchArmsTrace>::Trace> {
        match val.extract() {
            Ok(payload) => match F::decide((payload, ctx)) {
                Ok(ok) => Ok(OrTrace::first(ok)),
                Err(err) => Err(OrTrace::first(err)),
            },
            Err(rest_val) => {
                // SAFETY: `val` was among the undischarged reachable variants in `Rem` and is not `V`, so `rest_val` belongs to `Rem::Rest`.
                match unsafe {
                    <Cons<H2, T2> as MatchArmsDecide<E, Rem::Rest, C>>::decide_arms(rest_val, ctx)
                } {
                    Ok(ok) => Ok(OrTrace::second(ok)),
                    Err(err) => Err(OrTrace::second(err)),
                }
            }
        }
    }
}

// SAFETY: For the final `OnCheck<V, F>` arm, the caller precondition plus `Rem::Rest: AllHandled` statically guarantee `val` is variant `V`, delegating directly to `F::decide`.
unsafe impl<E, Rem, C, V, F> MatchArmsDecide<E, Rem, C> for Cons<OnCheck<V, F>, Nil>
where
    E: VariantCheck<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    Rem::Rest: AllHandled,
    F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
    Not<F>: HasTrace,
{
    #[inline]
    unsafe fn decide_arms(
        val: E,
        ctx: C,
    ) -> Result<Self::Trace, <Self::Not as MatchArmsTrace>::Trace> {
        F::decide((val, ctx))
    }
}

// SAFETY: Checks only the discriminant via `VariantCheck<V>`: returns `OrTrace::first` on match, or recurses on `Rem::Rest` with `OrTrace::second` otherwise.
unsafe impl<E, Rem, C, V, F, H2, T2> MatchArmsDecide<E, Rem, C>
    for Cons<OnCheck<V, F>, Cons<H2, T2>>
where
    E: VariantCheck<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
    Not<F>: HasTrace,
    H2: NegateArm,
    T2: NegateArms,
    Cons<H2, T2>: MatchArmsDecide<E, Rem::Rest, C>,
    Cons<H2::Not, T2::Not>: MatchArmsTrace,
{
    #[inline]
    unsafe fn decide_arms(
        val: E,
        ctx: C,
    ) -> Result<Self::Trace, <Self::Not as MatchArmsTrace>::Trace> {
        if val.is_variant() {
            match F::decide((val, ctx)) {
                Ok(ok) => Ok(OrTrace::first(ok)),
                Err(err) => Err(OrTrace::first(err)),
            }
        } else {
            // SAFETY: `val` was among the undischarged reachable variants in `Rem` and failed `is_variant`, so it belongs to `Rem::Rest`.
            match unsafe {
                <Cons<H2, T2> as MatchArmsDecide<E, Rem::Rest, C>>::decide_arms(val, ctx)
            } {
                Ok(ok) => Ok(OrTrace::second(ok)),
                Err(err) => Err(OrTrace::second(err)),
            }
        }
    }
}

// SAFETY: Starts with `Rem = E::Variants`, satisfying `MatchArmsDecide::decide_arms` by `HasVariants` exhaustiveness; evaluates once to produce exact positive/negative traces.
unsafe impl<Arms, E, C> DecideByKind<CompositeKind, (E, C)> for Match<Arms>
where
    E: HasVariants,
    Arms: NegateArms,
    Arms::Cons: MatchVariants<E, E::Variants, C, Output = bool>
        + NegateArms<Not = <Arms::Not as IntoCons>::Cons>
        + MatchArmsDecide<E, E::Variants, C>,
    <Arms::Not as IntoCons>::Cons: MatchVariants<E, E::Variants, C, Output = bool> + MatchArmsTrace,
{
    #[inline]
    fn decide((val, ctx): (E, C)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        // SAFETY: Initial remaining list is the complete `E::Variants`, so every reachable runtime variant is undischarged.
        unsafe { <Arms::Cons as MatchArmsDecide<E, E::Variants, C>>::decide_arms(val, ctx) }
    }
}

// SAFETY: Single attempt to extract `V`: returns `Err(OrTrace::first(LeafTrace::NEW))` (witnessing not `V`) on mismatch, or delegates to `F::decide` on match.
unsafe impl<V, F, E, C> DecideByKind<CompositeKind, (E, C)> for OnOnly<V, F>
where
    E: VariantExtract<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: HasPredKind + DecideByKind<F::Kind, (E::Payload, C)>,
    Not<F>: HasTrace,
{
    #[inline]
    fn decide((val, ctx): (E, C)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match val.extract() {
            Ok(payload) => match F::decide((payload, ctx)) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::second(err)),
            },
            Err(_) => Err(OrTrace::first(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to `OnOnly`: returns `Ok(OrTrace::first(LeafTrace::NEW))` on mismatch, or delegates to `F::decide` on match.
unsafe impl<V, F, E, C> DecideByKind<CompositeKind, (E, C)> for NotVariantOrOn<V, F>
where
    E: VariantExtract<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: HasPredKind + DecideByKind<F::Kind, (E::Payload, C)>,
    Not<F>: HasTrace,
{
    #[inline]
    fn decide((val, ctx): (E, C)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match val.extract() {
            Ok(payload) => match F::decide((payload, ctx)) {
                Ok(ok) => Ok(OrTrace::second(ok)),
                Err(err) => Err(err),
            },
            Err(_) => Ok(OrTrace::first(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Single discriminant-only check for `V`: returns `Err(OrTrace::first(LeafTrace::NEW))` on mismatch, or delegates to `F::decide((val, ctx))` on match.
unsafe impl<V, F, E, C> DecideByKind<CompositeKind, (E, C)> for OnCheckOnly<V, F>
where
    E: VariantCheck<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
    Not<F>: HasTrace,
{
    #[inline]
    fn decide((val, ctx): (E, C)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        if val.is_variant() {
            match F::decide((val, ctx)) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::second(err)),
            }
        } else {
            Err(OrTrace::first(LeafTrace::NEW))
        }
    }
}

// SAFETY: Strictly dual to `OnCheckOnly`: returns `Ok(OrTrace::first(LeafTrace::NEW))` on mismatch, or delegates to `F::decide((val, ctx))` on match.
unsafe impl<V, F, E, C> DecideByKind<CompositeKind, (E, C)> for NotVariantOrCheck<V, F>
where
    E: VariantCheck<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: HasPredKind + DecideByKind<F::Kind, (E, C)>,
    Not<F>: HasTrace,
{
    #[inline]
    fn decide((val, ctx): (E, C)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        if val.is_variant() {
            match F::decide((val, ctx)) {
                Ok(ok) => Ok(OrTrace::second(ok)),
                Err(err) => Err(err),
            }
        } else {
            Ok(OrTrace::first(LeafTrace::NEW))
        }
    }
}

// SAFETY: Filters skipped variants via `Skipped::Cons::skip` first; if not skipped, satisfies `MatchArmsDecide` precondition and delegates to the remaining arms.
unsafe impl<Skipped, Rest, E, C> DecideByKind<CompositeKind, (E, C)> for MatchExcept<Skipped, Rest>
where
    E: HasVariants,
    C: PureDrop,
    Skipped: IntoCons,
    Skipped::Cons: SkipVariants<E, E::Variants>,
    Rest: NegateArms,
    Rest::Cons: MatchVariants<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C, Output = bool>
        + NegateArms<Not = <Rest::Not as IntoCons>::Cons>
        + MatchArmsDecide<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C>,
    <Rest::Not as IntoCons>::Cons: MatchVariants<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C, Output = bool>
        + MatchArmsTrace,
{
    #[inline]
    fn decide((val, ctx): (E, C)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <Skipped::Cons as SkipVariants<E, E::Variants>>::skip(val) {
            Some(remaining) => {
                // SAFETY: `skip` returning `Some(remaining)` guarantees `remaining` is among the undischarged reachable variants.
                match unsafe {
                    <Rest::Cons as MatchArmsDecide<
                        E,
                        <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest,
                        C,
                    >>::decide_arms(remaining, ctx)
                } {
                    Ok(ok) => Ok(ok),
                    Err(err) => Err(OrTrace::second(err)),
                }
            }
            None => Err(OrTrace::first(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to `MatchExcept`: returns `Ok(OrTrace::first(LeafTrace::NEW))` when in `Skipped`, else delegates to the remaining arms.
unsafe impl<Skipped, Rest, E, C> DecideByKind<CompositeKind, (E, C)>
    for SkippedOrMatch<Skipped, Rest>
where
    E: HasVariants,
    C: PureDrop,
    Skipped: IntoCons,
    Skipped::Cons: SkipVariants<E, E::Variants>,
    Rest: NegateArms,
    Rest::Cons: MatchVariants<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C, Output = bool>
        + NegateArms<Not = <Rest::Not as IntoCons>::Cons>
        + MatchArmsDecide<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C>,
    <Rest::Not as IntoCons>::Cons: MatchVariants<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C, Output = bool>
        + MatchArmsTrace,
{
    #[inline]
    fn decide((val, ctx): (E, C)) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <Skipped::Cons as SkipVariants<E, E::Variants>>::skip(val) {
            Some(remaining) => {
                // SAFETY: `skip` returning `Some(remaining)` guarantees `remaining` is among the undischarged reachable variants.
                match unsafe {
                    <Rest::Cons as MatchArmsDecide<
                        E,
                        <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest,
                        C,
                    >>::decide_arms(remaining, ctx)
                } {
                    Ok(ok) => Ok(OrTrace::second(ok)),
                    Err(err) => Err(err),
                }
            }
            None => Ok(OrTrace::first(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Evaluates `Cond(input.clone())` once, then evaluates only the selected `ThenFn` or `ElseFn`, losslessly preserving both condition and branch traces on both outcomes.
unsafe impl<Cond, ThenFn, ElseFn, Input> DecideByKind<CompositeKind, Input>
    for IfElse<Cond, ThenFn, ElseFn>
where
    Input: PureClone,
    Cond: HasPredKind + DecideByKind<Cond::Kind, Input>,
    Not<Cond>: HasTrace,
    ThenFn: HasPredKind + DecideByKind<ThenFn::Kind, Input>,
    Not<ThenFn>: HasTrace,
    ElseFn: HasPredKind + DecideByKind<ElseFn::Kind, Input>,
    Not<ElseFn>: HasTrace,
{
    #[inline]
    fn decide(input: Input) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match Cond::decide(input.clone()) {
            Ok(c_ok) => match ThenFn::decide(input) {
                Ok(t_ok) => Ok(OrTrace::first(AndTrace(c_ok, t_ok))),
                Err(t_err) => Err(OrTrace::first(AndTrace(c_ok, t_err))),
            },
            Err(c_err) => match ElseFn::decide(input) {
                Ok(e_ok) => Ok(OrTrace::second(AndTrace(c_err, e_ok))),
                Err(e_err) => Err(OrTrace::second(AndTrace(c_err, e_err))),
            },
        }
    }
}

// SAFETY: Evaluates `P::decide(input.view())` once on the canonical view, then promotes to `&'a Subset<P, T>` or `&'a Subset<Not<P>, T>` at zero cost to evaluate the corresponding branch.
unsafe impl<'a, T, P, ThenFn, ElseFn> DecideByKind<CompositeKind, &'a T>
    for RefineIf<P, ThenFn, ElseFn>
where
    T: ?Sized + HasView,
    P: 'a + CheckPredOnView<T>,
    Not<P>: 'a + HasTrace,
    ThenFn: HasPredKind + DecideByKind<ThenFn::Kind, &'a Subset<P, T>>,
    Not<ThenFn>: HasTrace,
    ElseFn: HasPredKind + DecideByKind<ElseFn::Kind, &'a Subset<Not<P>, T>>,
    Not<ElseFn>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match P::decide(input.view()) {
            Ok(p_ok) => {
                // SAFETY: Just verified `P` holds on `input.view()`.
                let sub_p = unsafe { Subset::<P, T>::from_ref_unchecked(input) };
                match ThenFn::decide(sub_p) {
                    Ok(t_ok) => Ok(OrTrace::first(AndTrace(p_ok, t_ok))),
                    Err(t_err) => Err(OrTrace::first(AndTrace(p_ok, t_err))),
                }
            }
            Err(p_err) => {
                // SAFETY: Just verified `Not<P>` holds on `input.view()`.
                let sub_not = unsafe { Subset::<Not<P>, T>::from_ref_unchecked(input) };
                match ElseFn::decide(sub_not) {
                    Ok(e_ok) => Ok(OrTrace::second(AndTrace(p_err, e_ok))),
                    Err(e_err) => Err(OrTrace::second(AndTrace(p_err, e_err))),
                }
            }
        }
    }
}

// SAFETY: Short-circuits on `P::decide(input.view())`: returns `Err(OrTrace::first(p_err))` on failure, else promotes to `&'a Subset<P, T>` at zero cost and evaluates `Q`.
unsafe impl<'a, T, P, Q> DecideByKind<CompositeKind, &'a T> for AndThen<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + CheckPredOnView<T>,
    Not<P>: HasTrace,
    Q: HasPredKind + DecideByKind<Q::Kind, &'a Subset<P, T>>,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match P::decide(input.view()) {
            Err(p_err) => Err(OrTrace::first(p_err)),
            Ok(p_ok) => {
                // SAFETY: Just verified `P` holds on `input.view()`.
                let sub_p = unsafe { Subset::<P, T>::from_ref_unchecked(input) };
                match Q::decide(sub_p) {
                    Ok(q_ok) => Ok(AndTrace(p_ok, q_ok)),
                    Err(q_err) => Err(OrTrace::second(AndTrace(p_ok, q_err))),
                }
            }
        }
    }
}

// SAFETY: Short-circuits on `P::call(input.view())`: returns atomic `LeafTrace` on premise failure, else promotes to `&'a Subset<P, T>` at zero cost and evaluates `Q::decide`, keeping only `Q`'s trace.
unsafe impl<'a, T, P, Q> DecideByKind<CompositeKind, &'a T> for AndThenHeld<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + PredOnView<T>,
    Q: HasPredKind + DecideByKind<Q::Kind, &'a Subset<P, T>>,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        if P::call(input.view()) {
            // SAFETY: Just verified `P` holds on `input.view()`.
            let sub_p = unsafe { Subset::<P, T>::from_ref_unchecked(input) };
            match Q::decide(sub_p) {
                Ok(q_ok) => Ok(q_ok),
                Err(_) => Err(LeafTrace::NEW),
            }
        } else {
            Err(LeafTrace::NEW)
        }
    }
}

// SAFETY: Strictly dual to `AndThenHeld`: returns `Ok(LeafTrace)` when premise `P` is false, else evaluates `Q::decide` (losslessly preserving `Not<Q>`'s trace on failure).
unsafe impl<'a, T, P, Q> DecideByKind<CompositeKind, &'a T> for ImpliesThenHeld<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + PredOnView<T>,
    Q: HasPredKind + DecideByKind<Q::Kind, &'a Subset<P, T>>,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        if P::call(input.view()) {
            // SAFETY: Just verified `P` holds on `input.view()`.
            let sub_p = unsafe { Subset::<P, T>::from_ref_unchecked(input) };
            match Q::decide(sub_p) {
                Ok(_) => Ok(LeafTrace::NEW),
                Err(q_err) => Err(q_err),
            }
        } else {
            Ok(LeafTrace::NEW)
        }
    }
}

// SAFETY: Strictly dual to `AndThen`: vacuously returns `Ok(OrTrace::first(p_err))` when premise `P` is false, else evaluates dependent predicate `Q`.
unsafe impl<'a, T, P, Q> DecideByKind<CompositeKind, &'a T> for ImpliesThen<P, Q>
where
    T: ?Sized + HasView,
    P: 'a + CheckPredOnView<T>,
    Not<P>: HasTrace,
    Q: HasPredKind + DecideByKind<Q::Kind, &'a Subset<P, T>>,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match P::decide(input.view()) {
            Err(p_err) => Ok(OrTrace::first(p_err)),
            Ok(p_ok) => {
                // SAFETY: Just verified `P` holds on `input.view()`.
                let sub_p = unsafe { Subset::<P, T>::from_ref_unchecked(input) };
                match Q::decide(sub_p) {
                    Ok(q_ok) => Ok(OrTrace::second(AndTrace(p_ok, q_ok))),
                    Err(q_err) => Err(AndTrace(p_ok, q_err)),
                }
            }
        }
    }
}

// SAFETY: Matches `Some`/`None` once on by-value `Option<V>`; `None` records `OrTrace::second(LeafTrace::NEW)`, `Some` delegates to `P::decide`.
unsafe impl<V, P> DecideByKind<CompositeKind, Option<V>> for IsSomeAnd<P>
where
    P: HasPredKind + DecideByKind<P::Kind, V>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: Option<V>) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match input {
            Some(v) => match P::decide(v) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::first(err)),
            },
            None => Err(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to by-value `IsSomeAnd`.
unsafe impl<V, P> DecideByKind<CompositeKind, Option<V>> for IsNoneOr<P>
where
    P: HasPredKind + DecideByKind<P::Kind, V>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: Option<V>) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match input {
            Some(v) => match P::decide(v) {
                Ok(ok) => Ok(OrTrace::first(ok)),
                Err(err) => Err(err),
            },
            None => Ok(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Shared-ref drilling path reduces via `BaseOptView` to `Option<&'a V::View>`, natively supporting non-`'static` lifetimes and multi-layer `Subset`.
unsafe impl<'a, T, P> DecideByKind<CompositeKind, &'a T> for IsSomeAnd<P>
where
    T: ?Sized + HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseOptView<&'a <T::View as HasBase>::Base>,
    P: HasPredKind
        + DecideByKind<
            P::Kind,
            <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::SomeRef,
        >,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::some_view(
            input.view().as_base(),
        ) {
            Some(v) => match P::decide(v) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::first(err)),
            },
            None => Err(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to shared-ref `IsSomeAnd`.
unsafe impl<'a, T, P> DecideByKind<CompositeKind, &'a T> for IsNoneOr<P>
where
    T: ?Sized + HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseOptView<&'a <T::View as HasBase>::Base>,
    P: HasPredKind
        + DecideByKind<
            P::Kind,
            <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::SomeRef,
        >,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::some_view(
            input.view().as_base(),
        ) {
            Some(v) => match P::decide(v) {
                Ok(ok) => Ok(OrTrace::first(ok)),
                Err(err) => Err(err),
            },
            None => Ok(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Matches `Ok`/`Err` once on by-value `Result<V, E>`; `Err` records `OrTrace::second(LeafTrace::NEW)` (requiring `E: PureDrop`), `Ok` delegates to `P::decide`.
unsafe impl<V, E: PureDrop, P> DecideByKind<CompositeKind, Result<V, E>> for IsOkAnd<P>
where
    P: HasPredKind + DecideByKind<P::Kind, V>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: Result<V, E>) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match input {
            Ok(v) => match P::decide(v) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::first(err)),
            },
            Err(_) => Err(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to by-value `IsOkAnd`.
unsafe impl<V, E: PureDrop, P> DecideByKind<CompositeKind, Result<V, E>> for IsErrOr<P>
where
    P: HasPredKind + DecideByKind<P::Kind, V>,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: Result<V, E>) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match input {
            Ok(v) => match P::decide(v) {
                Ok(ok) => Ok(OrTrace::first(ok)),
                Err(err) => Err(err),
            },
            Err(_) => Ok(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Shared-ref drilling path touches only the `Ok` view via `BaseResOkView`, allowing interior mutability in `Err` and supporting non-`'static` lifetimes.
unsafe impl<'a, T, P> DecideByKind<CompositeKind, &'a T> for IsOkAnd<P>
where
    T: ?Sized + HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResOkView<&'a <T::View as HasBase>::Base>,
    P: HasPredKind
        + DecideByKind<
            P::Kind,
            <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::OkRef,
        >,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::ok_view(
            input.view().as_base(),
        ) {
            Some(v) => match P::decide(v) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::first(err)),
            },
            None => Err(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to shared-ref `IsOkAnd`.
unsafe impl<'a, T, P> DecideByKind<CompositeKind, &'a T> for IsErrOr<P>
where
    T: ?Sized + HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResOkView<&'a <T::View as HasBase>::Base>,
    P: HasPredKind
        + DecideByKind<
            P::Kind,
            <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::OkRef,
        >,
    Not<P>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::ok_view(
            input.view().as_base(),
        ) {
            Some(v) => match P::decide(v) {
                Ok(ok) => Ok(OrTrace::first(ok)),
                Err(err) => Err(err),
            },
            None => Ok(OrTrace::second(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Matches `Ok`/`Err` once on by-value `Result<V, E>`; `Ok` records `OrTrace::first(LeafTrace::NEW)` (requiring `V: PureDrop`), `Err` delegates to `Q::decide`.
unsafe impl<V: PureDrop, E, Q> DecideByKind<CompositeKind, Result<V, E>> for IsErrAnd<Q>
where
    Q: HasPredKind + DecideByKind<Q::Kind, E>,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: Result<V, E>) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match input {
            Err(e) => match Q::decide(e) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::second(err)),
            },
            Ok(_) => Err(OrTrace::first(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to by-value `IsErrAnd`.
unsafe impl<V: PureDrop, E, Q> DecideByKind<CompositeKind, Result<V, E>> for IsOkOr<Q>
where
    Q: HasPredKind + DecideByKind<Q::Kind, E>,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: Result<V, E>) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match input {
            Err(e) => match Q::decide(e) {
                Ok(ok) => Ok(OrTrace::second(ok)),
                Err(err) => Err(err),
            },
            Ok(_) => Ok(OrTrace::first(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Shared-ref drilling path touches only the `Err` view via `BaseResErrView`, allowing interior mutability in `Ok` and supporting non-`'static` lifetimes.
unsafe impl<'a, T, Q> DecideByKind<CompositeKind, &'a T> for IsErrAnd<Q>
where
    T: ?Sized + HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResErrView<&'a <T::View as HasBase>::Base>,
    Q: HasPredKind
        + DecideByKind<
            Q::Kind,
            <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::ErrRef,
        >,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::err_view(
            input.view().as_base(),
        ) {
            Some(e) => match Q::decide(e) {
                Ok(ok) => Ok(ok),
                Err(err) => Err(OrTrace::second(err)),
            },
            None => Err(OrTrace::first(LeafTrace::NEW)),
        }
    }
}

// SAFETY: Strictly dual to shared-ref `IsErrAnd`.
unsafe impl<'a, T, Q> DecideByKind<CompositeKind, &'a T> for IsOkOr<Q>
where
    T: ?Sized + HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResErrView<&'a <T::View as HasBase>::Base>,
    Q: HasPredKind
        + DecideByKind<
            Q::Kind,
            <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::ErrRef,
        >,
    Not<Q>: HasTrace,
{
    #[inline]
    fn decide(input: &'a T) -> Result<Self::Trace, TraceOf<Not<Self>>> {
        match <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::err_view(
            input.view().as_base(),
        ) {
            Some(e) => match Q::decide(e) {
                Ok(ok) => Ok(OrTrace::second(ok)),
                Err(err) => Err(err),
            },
            None => Ok(OrTrace::first(LeafTrace::NEW)),
        }
    }
}
