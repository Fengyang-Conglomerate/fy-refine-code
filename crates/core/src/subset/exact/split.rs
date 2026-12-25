//! Exact branch-expansion enums ([`OrBranch`], [`XorBranch`], [`IffBranch`], [`IfBranch`], [`ArmBranch`], [`OptBranch`], [`ResBranch`]) and structural splitting protocols ([`BranchSplit`], [`AndSplit`](super::and_split::AndSplit)).
//!
//! - All splitting protocols bind directly to concrete combinator structs without extra `Kind` generic parameters;
//! - [`BranchSplit`] natively drills losslessly in linear short-circuit order through arbitrary depths of [`AndFork`], [`AndPair`], [`AndThen`], [`Then`], [`ByRef`], [`WithLeftRef`], [`WithRightRef`], [`OnOnly`], and `Is*And`,
//!   automatically preserving all established conjunctive promises while expanding the first unexpanded runtime branch (supporting chains of arbitrary depth and two-sided branching conjunctions).

use crate::func::branch::{
    AndThen, AndThenHeld, IfElse, ImpliesThen, IsErr, IsErrAnd, IsErrOr, IsNone, IsNoneOr, IsOk,
    IsOkAnd, IsOkOr, IsSkippedVariant, IsSomeAnd, Match, MatchExcept, NotVariant,
    NotVariantOrCheck, NotVariantOrOn, OnCheckOnly, OnOnly, RefineIf, SkippedOrMatch,
};
use crate::func::logic::{AndFork, AndPair, IffFork, IffPair, OrFork, OrPair, XorFork, XorPair};
use crate::func::proj::Proj;
use crate::func::wire::pair::{WithLeftRef, WithRightRef};
use crate::func::wire::single::{ByRef, Then};
use crate::pure::pred::Not;
use crate::pure::variant::{Cons, IfBranch, IntoCons, NegateArms, Nil, On, OnCheck, Wild};

use super::trace::{
    AndTrace, HasBranch, HasTrace, MatchArmsTrace, NoBranch, OrTrace, OrTraceInner,
    TraceBranchState, TraceOf,
};

pub(crate) mod sealed {
    use super::HasTrace;

    pub trait BranchWrapSealed {}
    pub trait BranchSplitSealed {}
    pub trait AndForkStepSealed<F: HasTrace, S: HasTrace> {}
    pub trait AndPairStepSealed<F: HasTrace, S: HasTrace> {}
    pub trait AndThenStepSealed<P: HasTrace, Q: HasTrace> {}
    pub trait MatchTailPredSealed<NewSkipped> {}
    pub trait MatchArmsBranchSealed<Skipped> {}
}

/// Binary branch enum for disjunctions ([`OrFork`] / [`OrPair`], including the failure side of [`AndFork`] / [`AndPair`]) split in linear short-circuit order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrBranch<F, S> {
    /// Step 1 decided the outcome directly via short-circuiting (step 2 was not evaluated).
    First(F),
    /// Step 1 did not short-circuit; step 2 decided the outcome while carrying the negative evidence from step 1.
    Second(S),
}

/// Exact truth-table branch enum for exclusive OR ([`XorFork`] / [`XorPair`]), strictly dual to [`IffBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XorBranch<TF, FT> {
    /// First predicate held and second failed (`F ∧ Not<S>`).
    TrueFalse(TF),
    /// First predicate failed and second held (`Not<F> ∧ S`).
    FalseTrue(FT),
}

/// Exact truth-table branch enum for logical equivalence ([`IffFork`] / [`IffPair`]), strictly dual to [`XorBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IffBranch<T, F> {
    /// Both predicates held (`F ∧ S`).
    BothTrue(T),
    /// Both predicates failed (`Not<F> ∧ Not<S>`).
    BothFalse(F),
}

/// Exact arm-by-arm branch enum for multi-arm enum matches ([`Match`] / [`MatchExcept`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArmBranch<H, R> {
    /// Matched the leading `On<V, F>` arm (carrying the exact proof for that variant and its sub-predicate).
    Hit(H),
    /// Did not match the leading arm; fell through to remaining arms (collapsing to [`OnOnly`] for a single arm, or [`MatchExcept`] for multiple arms / [`Wild`]).
    Rest(R),
}

/// Exact branch enum for `Option` single-arm disjunctions ([`IsNoneOr`], including the failure side of [`IsSomeAnd`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptBranch<S, N> {
    /// Value is `Some(v)` and its payload satisfies the sub-predicate ([`IsSomeAnd`]).
    Some(S),
    /// Value is `None` ([`IsNone`]).
    None(N),
}

/// Exact branch enum for `Result` single-arm disjunctions ([`IsErrOr`] / [`IsOkOr`], including the failure sides of [`IsOkAnd`] / [`IsErrAnd`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResBranch<O, E> {
    /// Value is `Ok(v)` (carrying [`IsOkAnd`] or [`IsOk`]).
    Ok(O),
    /// Value is `Err(e)` (carrying [`IsErr`] or [`IsErrAnd`]).
    Err(E),
}

/// Branch enum wrapper mapping to [`OrBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrBranchWrap;

/// Branch enum wrapper mapping to [`XorBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XorBranchWrap;

/// Branch enum wrapper mapping to [`IffBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IffBranchWrap;

/// Branch enum wrapper mapping to [`IfBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfBranchWrap;

/// Branch enum wrapper mapping to [`ArmBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArmBranchWrap;

/// Branch enum wrapper mapping to [`OptBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptBranchWrap;

/// Branch enum wrapper mapping to [`ResBranch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResBranchWrap;

impl sealed::BranchWrapSealed for OrBranchWrap {}
impl sealed::BranchWrapSealed for XorBranchWrap {}
impl sealed::BranchWrapSealed for IffBranchWrap {}
impl sealed::BranchWrapSealed for IfBranchWrap {}
impl sealed::BranchWrapSealed for ArmBranchWrap {}
impl sealed::BranchWrapSealed for OptBranchWrap {}
impl sealed::BranchWrapSealed for ResBranchWrap {}

/// Sealed branch-enum wrapper protocol mapping a binary split into its corresponding semantic public enum.
pub trait BranchWrap: sealed::BranchWrapSealed {
    /// Corresponding public binary enum type.
    type Enum<F, S>;

    /// Wraps the first branch.
    fn wrap_first<F, S>(first: F) -> Self::Enum<F, S>;

    /// Wraps the second branch.
    fn wrap_second<F, S>(second: S) -> Self::Enum<F, S>;
}

impl BranchWrap for OrBranchWrap {
    type Enum<F, S> = OrBranch<F, S>;

    #[inline]
    fn wrap_first<F, S>(first: F) -> OrBranch<F, S> {
        OrBranch::First(first)
    }

    #[inline]
    fn wrap_second<F, S>(second: S) -> OrBranch<F, S> {
        OrBranch::Second(second)
    }
}

impl BranchWrap for XorBranchWrap {
    type Enum<F, S> = XorBranch<F, S>;

    #[inline]
    fn wrap_first<F, S>(first: F) -> XorBranch<F, S> {
        XorBranch::TrueFalse(first)
    }

    #[inline]
    fn wrap_second<F, S>(second: S) -> XorBranch<F, S> {
        XorBranch::FalseTrue(second)
    }
}

impl BranchWrap for IffBranchWrap {
    type Enum<F, S> = IffBranch<F, S>;

    #[inline]
    fn wrap_first<F, S>(first: F) -> IffBranch<F, S> {
        IffBranch::BothTrue(first)
    }

    #[inline]
    fn wrap_second<F, S>(second: S) -> IffBranch<F, S> {
        IffBranch::BothFalse(second)
    }
}

impl BranchWrap for IfBranchWrap {
    type Enum<F, S> = IfBranch<F, S>;

    #[inline]
    fn wrap_first<F, S>(first: F) -> IfBranch<F, S> {
        IfBranch::Then(first)
    }

    #[inline]
    fn wrap_second<F, S>(second: S) -> IfBranch<F, S> {
        IfBranch::Else(second)
    }
}

impl BranchWrap for ArmBranchWrap {
    type Enum<F, S> = ArmBranch<F, S>;

    #[inline]
    fn wrap_first<F, S>(first: F) -> ArmBranch<F, S> {
        ArmBranch::Hit(first)
    }

    #[inline]
    fn wrap_second<F, S>(second: S) -> ArmBranch<F, S> {
        ArmBranch::Rest(second)
    }
}

impl BranchWrap for OptBranchWrap {
    type Enum<F, S> = OptBranch<F, S>;

    #[inline]
    fn wrap_first<F, S>(first: F) -> OptBranch<F, S> {
        OptBranch::Some(first)
    }

    #[inline]
    fn wrap_second<F, S>(second: S) -> OptBranch<F, S> {
        OptBranch::None(second)
    }
}

impl BranchWrap for ResBranchWrap {
    type Enum<F, S> = ResBranch<F, S>;

    #[inline]
    fn wrap_first<F, S>(first: F) -> ResBranch<F, S> {
        ResBranch::Ok(first)
    }

    #[inline]
    fn wrap_second<F, S>(second: S) -> ResBranch<F, S> {
        ResBranch::Err(second)
    }
}

/// Sealed unified lossless binary branch-splitting protocol: applies to all built-in branching combinators and automatically drills in linear short-circuit order through arbitrary layers of
/// [`AndFork`] / [`AndPair`] / [`AndThen`] / [`Then`] / [`ByRef`] / [`WithLeftRef`] / [`WithRightRef`] / [`OnOnly`] / `Is*And`.
///
/// Sealed inside the crate so downstream code cannot implement it on custom predicates to forge branch proofs:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::branch::{IsNone, IsSome};
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::pred::AutoNot;
/// use fy_refine_core::pure::view::HasView;
/// use fy_refine_core::subset::exact::{BranchSplit, LeafTrace, OrBranchWrap, OrTrace};
///
/// struct AlwaysTrue;
/// impl AutoNot for AlwaysTrue {}
/// unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for AlwaysTrue {
///     type Output = bool;
///     fn call(_: &'a T) -> bool { true }
/// }
///
/// impl BranchSplit for AlwaysTrue {
///     type Wrap = OrBranchWrap;
///     type FirstPred = IsSome;
///     type SecondPred = IsNone;
///     fn split_trace(_: LeafTrace) -> OrTrace<LeafTrace, LeafTrace> {
///         unreachable!()
///     }
/// }
/// ```
pub trait BranchSplit: HasTrace + sealed::BranchSplitSealed {
    /// Semantic enum wrapper for the expanded branch.
    type Wrap: BranchWrap;
    /// Exact predicate type when branch 1 holds.
    type FirstPred: HasTrace;
    /// Exact predicate type when branch 2 holds.
    type SecondPred: HasTrace;

    /// Splits the execution trace into the corresponding sub-branch trace.
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>>;
}

impl<F, S> sealed::BranchSplitSealed for OrFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
}

impl<F, S> BranchSplit for OrFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
    type Wrap = OrBranchWrap;
    type FirstPred = F;
    type SecondPred = AndFork<Not<F>, S>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<F, S> sealed::BranchSplitSealed for XorFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}

impl<F, S> BranchSplit for XorFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Wrap = XorBranchWrap;
    type FirstPred = AndFork<F, Not<S>>;
    type SecondPred = AndFork<Not<F>, S>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<F, S> sealed::BranchSplitSealed for IffFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}

impl<F, S> BranchSplit for IffFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Wrap = IffBranchWrap;
    type FirstPred = AndFork<F, S>;
    type SecondPred = AndFork<Not<F>, Not<S>>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<F, S> sealed::BranchSplitSealed for OrPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
}

impl<F, S> BranchSplit for OrPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
    type Wrap = OrBranchWrap;
    type FirstPred = Then<Proj<0>, F>;
    type SecondPred = AndPair<Not<F>, S>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<F, S> sealed::BranchSplitSealed for XorPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}

impl<F, S> BranchSplit for XorPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Wrap = XorBranchWrap;
    type FirstPred = AndPair<F, Not<S>>;
    type SecondPred = AndPair<Not<F>, S>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<F, S> sealed::BranchSplitSealed for IffPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}

impl<F, S> BranchSplit for IffPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Wrap = IffBranchWrap;
    type FirstPred = AndPair<F, S>;
    type SecondPred = AndPair<Not<F>, Not<S>>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

/// Sealed helper protocol dispatching on the branch state ([`HasBranch`] vs [`NoBranch`]) of `F` to losslessly expand the first unexpanded branch in [`AndFork<F, S>`] in linear evaluation order.
pub trait AndForkStep<F: HasTrace, S: HasTrace>: sealed::AndForkStepSealed<F, S> {
    /// Semantic enum wrapper for the expanded branch.
    type Wrap: BranchWrap;
    /// Exact predicate for expanded branch 1.
    type FirstPred: HasTrace;
    /// Exact predicate for expanded branch 2.
    type SecondPred: HasTrace;

    /// Splits the first unexpanded branch trace while preserving the remaining conjunctive evidence.
    fn split_and_fork(
        first: TraceOf<F>,
        second: TraceOf<S>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>>;
}

impl<F: BranchSplit, S: HasTrace> sealed::AndForkStepSealed<F, S> for HasBranch {}

impl<F: BranchSplit, S: HasTrace> AndForkStep<F, S> for HasBranch {
    type Wrap = F::Wrap;
    type FirstPred = AndFork<F::FirstPred, S>;
    type SecondPred = AndFork<F::SecondPred, S>;

    #[inline]
    fn split_and_fork(
        first: TraceOf<F>,
        second: TraceOf<S>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        match F::split_trace(first).into_inner() {
            OrTraceInner::First(f1) => OrTrace::first(AndTrace(f1, second)),
            OrTraceInner::Second(f2) => OrTrace::second(AndTrace(f2, second)),
        }
    }
}

impl<F: HasTrace, S: BranchSplit> sealed::AndForkStepSealed<F, S> for NoBranch {}

impl<F: HasTrace, S: BranchSplit> AndForkStep<F, S> for NoBranch {
    type Wrap = S::Wrap;
    type FirstPred = AndFork<F, S::FirstPred>;
    type SecondPred = AndFork<F, S::SecondPred>;

    #[inline]
    fn split_and_fork(
        first: TraceOf<F>,
        second: TraceOf<S>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        match S::split_trace(second).into_inner() {
            OrTraceInner::First(s1) => OrTrace::first(AndTrace(first, s1)),
            OrTraceInner::Second(s2) => OrTrace::second(AndTrace(first, s2)),
        }
    }
}

impl<F, S> sealed::BranchSplitSealed for AndFork<F, S>
where
    F: HasTrace,
    S: HasTrace,
    <TraceOf<F> as TraceBranchState>::BranchState: AndForkStep<F, S>,
{
}

impl<F, S> BranchSplit for AndFork<F, S>
where
    F: HasTrace,
    S: HasTrace,
    <TraceOf<F> as TraceBranchState>::BranchState: AndForkStep<F, S>,
{
    type Wrap = <<TraceOf<F> as TraceBranchState>::BranchState as AndForkStep<F, S>>::Wrap;
    type FirstPred =
        <<TraceOf<F> as TraceBranchState>::BranchState as AndForkStep<F, S>>::FirstPred;
    type SecondPred =
        <<TraceOf<F> as TraceBranchState>::BranchState as AndForkStep<F, S>>::SecondPred;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        let AndTrace(f, s) = trace;
        <<TraceOf<F> as TraceBranchState>::BranchState as AndForkStep<F, S>>::split_and_fork(f, s)
    }
}

/// Sealed helper protocol dispatching on the branch state ([`HasBranch`] vs [`NoBranch`]) of `F` to losslessly expand the first unexpanded branch in [`AndPair<F, S>`] in linear evaluation order.
pub trait AndPairStep<F: HasTrace, S: HasTrace>: sealed::AndPairStepSealed<F, S> {
    /// Semantic enum wrapper for the expanded branch.
    type Wrap: BranchWrap;
    /// Exact predicate for expanded branch 1.
    type FirstPred: HasTrace;
    /// Exact predicate for expanded branch 2.
    type SecondPred: HasTrace;

    /// Splits the first unexpanded branch trace while preserving the remaining conjunctive evidence.
    fn split_and_pair(
        first: TraceOf<F>,
        second: TraceOf<S>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>>;
}

impl<F: BranchSplit, S: HasTrace> sealed::AndPairStepSealed<F, S> for HasBranch {}

impl<F: BranchSplit, S: HasTrace> AndPairStep<F, S> for HasBranch {
    type Wrap = F::Wrap;
    type FirstPred = AndPair<F::FirstPred, S>;
    type SecondPred = AndPair<F::SecondPred, S>;

    #[inline]
    fn split_and_pair(
        first: TraceOf<F>,
        second: TraceOf<S>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        match F::split_trace(first).into_inner() {
            OrTraceInner::First(f1) => OrTrace::first(AndTrace(f1, second)),
            OrTraceInner::Second(f2) => OrTrace::second(AndTrace(f2, second)),
        }
    }
}

impl<F: HasTrace, S: BranchSplit> sealed::AndPairStepSealed<F, S> for NoBranch {}

impl<F: HasTrace, S: BranchSplit> AndPairStep<F, S> for NoBranch {
    type Wrap = S::Wrap;
    type FirstPred = AndPair<F, S::FirstPred>;
    type SecondPred = AndPair<F, S::SecondPred>;

    #[inline]
    fn split_and_pair(
        first: TraceOf<F>,
        second: TraceOf<S>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        match S::split_trace(second).into_inner() {
            OrTraceInner::First(s1) => OrTrace::first(AndTrace(first, s1)),
            OrTraceInner::Second(s2) => OrTrace::second(AndTrace(first, s2)),
        }
    }
}

impl<F, S> sealed::BranchSplitSealed for AndPair<F, S>
where
    F: HasTrace,
    S: HasTrace,
    <TraceOf<F> as TraceBranchState>::BranchState: AndPairStep<F, S>,
{
}

impl<F, S> BranchSplit for AndPair<F, S>
where
    F: HasTrace,
    S: HasTrace,
    <TraceOf<F> as TraceBranchState>::BranchState: AndPairStep<F, S>,
{
    type Wrap = <<TraceOf<F> as TraceBranchState>::BranchState as AndPairStep<F, S>>::Wrap;
    type FirstPred =
        <<TraceOf<F> as TraceBranchState>::BranchState as AndPairStep<F, S>>::FirstPred;
    type SecondPred =
        <<TraceOf<F> as TraceBranchState>::BranchState as AndPairStep<F, S>>::SecondPred;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        let AndTrace(f, s) = trace;
        <<TraceOf<F> as TraceBranchState>::BranchState as AndPairStep<F, S>>::split_and_pair(f, s)
    }
}

/// Sealed helper protocol dispatching on the branch state ([`HasBranch`] vs [`NoBranch`]) of `P` to losslessly expand the first unexpanded branch in [`AndThen<P, Q>`] in linear evaluation order.
///
/// When `P` has branches, expands `P` first and forms `AndFork<P::FirstPred, AndThenHeld<P, Q>>` / `AndFork<P::SecondPred, AndThenHeld<P, Q>>`:
/// the left conjunct losslessly preserves `P`'s exact sub-branch, while [`AndThenHeld<P, Q>`] on the right retains the original nominal premise `Subset<P, T>` (avoiding breaking monotonic inheritance markers such as `HasCanonicalF32`) without carrying `P`'s branch trace (preventing re-expansion loops);
/// when `P` is branchless, drills into `Q`.
pub trait AndThenStep<P: HasTrace, Q: HasTrace>: sealed::AndThenStepSealed<P, Q> {
    /// Semantic enum wrapper for the expanded branch.
    type Wrap: BranchWrap;
    /// Exact predicate for expanded branch 1.
    type FirstPred: HasTrace;
    /// Exact predicate for expanded branch 2.
    type SecondPred: HasTrace;

    /// Splits the first unexpanded branch trace while preserving the dependent conjunction.
    fn split_and_then(
        first: TraceOf<P>,
        second: TraceOf<Q>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>>;
}

impl<P: BranchSplit, Q: HasTrace> sealed::AndThenStepSealed<P, Q> for HasBranch {}

impl<P: BranchSplit, Q: HasTrace> AndThenStep<P, Q> for HasBranch {
    type Wrap = P::Wrap;
    type FirstPred = AndFork<P::FirstPred, AndThenHeld<P, Q>>;
    type SecondPred = AndFork<P::SecondPred, AndThenHeld<P, Q>>;

    #[inline]
    fn split_and_then(
        first: TraceOf<P>,
        second: TraceOf<Q>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        match P::split_trace(first).into_inner() {
            OrTraceInner::First(p1) => OrTrace::first(AndTrace(p1, second)),
            OrTraceInner::Second(p2) => OrTrace::second(AndTrace(p2, second)),
        }
    }
}

impl<P: HasTrace, Q: BranchSplit> sealed::AndThenStepSealed<P, Q> for NoBranch {}

impl<P: HasTrace, Q: BranchSplit> AndThenStep<P, Q> for NoBranch {
    type Wrap = Q::Wrap;
    type FirstPred = AndThen<P, Q::FirstPred>;
    type SecondPred = AndThen<P, Q::SecondPred>;

    #[inline]
    fn split_and_then(
        first: TraceOf<P>,
        second: TraceOf<Q>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        match Q::split_trace(second).into_inner() {
            OrTraceInner::First(q1) => OrTrace::first(AndTrace(first, q1)),
            OrTraceInner::Second(q2) => OrTrace::second(AndTrace(first, q2)),
        }
    }
}

impl<P, Q> sealed::BranchSplitSealed for AndThen<P, Q>
where
    P: HasTrace,
    Q: HasTrace,
    <TraceOf<P> as TraceBranchState>::BranchState: AndThenStep<P, Q>,
{
}

impl<P, Q> BranchSplit for AndThen<P, Q>
where
    P: HasTrace,
    Q: HasTrace,
    <TraceOf<P> as TraceBranchState>::BranchState: AndThenStep<P, Q>,
{
    type Wrap = <<TraceOf<P> as TraceBranchState>::BranchState as AndThenStep<P, Q>>::Wrap;
    type FirstPred =
        <<TraceOf<P> as TraceBranchState>::BranchState as AndThenStep<P, Q>>::FirstPred;
    type SecondPred =
        <<TraceOf<P> as TraceBranchState>::BranchState as AndThenStep<P, Q>>::SecondPred;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        let AndTrace(p, q) = trace;
        <<TraceOf<P> as TraceBranchState>::BranchState as AndThenStep<P, Q>>::split_and_then(p, q)
    }
}

impl<P, Q: BranchSplit> sealed::BranchSplitSealed for AndThenHeld<P, Q> {}

impl<P, Q: BranchSplit> BranchSplit for AndThenHeld<P, Q> {
    type Wrap = Q::Wrap;
    type FirstPred = AndThenHeld<P, Q::FirstPred>;
    type SecondPred = AndThenHeld<P, Q::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        Q::split_trace(trace)
    }
}

impl<F, Q: BranchSplit> sealed::BranchSplitSealed for Then<F, Q> {}

impl<F, Q: BranchSplit> BranchSplit for Then<F, Q> {
    type Wrap = Q::Wrap;
    type FirstPred = Then<F, Q::FirstPred>;
    type SecondPred = Then<F, Q::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        Q::split_trace(trace)
    }
}

impl<Q: BranchSplit> sealed::BranchSplitSealed for ByRef<Q> {}

impl<Q: BranchSplit> BranchSplit for ByRef<Q> {
    type Wrap = Q::Wrap;
    type FirstPred = ByRef<Q::FirstPred>;
    type SecondPred = ByRef<Q::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        Q::split_trace(trace)
    }
}

impl<Q: BranchSplit> sealed::BranchSplitSealed for WithLeftRef<Q> {}

impl<Q: BranchSplit> BranchSplit for WithLeftRef<Q> {
    type Wrap = Q::Wrap;
    type FirstPred = WithLeftRef<Q::FirstPred>;
    type SecondPred = WithLeftRef<Q::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        Q::split_trace(trace)
    }
}

impl<Q: BranchSplit> sealed::BranchSplitSealed for WithRightRef<Q> {}

impl<Q: BranchSplit> BranchSplit for WithRightRef<Q> {
    type Wrap = Q::Wrap;
    type FirstPred = WithRightRef<Q::FirstPred>;
    type SecondPred = WithRightRef<Q::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        Q::split_trace(trace)
    }
}

/// Sealed helper protocol deciding whether the tail `Self` after splitting off the leading named arm collapses to [`OnOnly`] / [`OnCheckOnly`] or remains [`MatchExcept`] (for wildcards or multiple remaining arms).
pub trait MatchTailPred<NewSkipped>:
    MatchArmsTrace + sealed::MatchTailPredSealed<NewSkipped>
{
    /// Exact predicate type for the tail (with `Trace` identical to `Self::Trace`).
    type Pred: HasTrace<Trace = Self::Trace>;
}

impl<NewSkipped, V, F: HasTrace> sealed::MatchTailPredSealed<NewSkipped> for Cons<On<V, F>, Nil> {}
impl<NewSkipped, V, F: HasTrace> MatchTailPred<NewSkipped> for Cons<On<V, F>, Nil> {
    type Pred = OnOnly<V, F>;
}

impl<NewSkipped, V, F: HasTrace> sealed::MatchTailPredSealed<NewSkipped>
    for Cons<OnCheck<V, F>, Nil>
{
}
impl<NewSkipped, V, F: HasTrace> MatchTailPred<NewSkipped> for Cons<OnCheck<V, F>, Nil> {
    type Pred = OnCheckOnly<V, F>;
}

impl<NewSkipped, F: HasTrace> sealed::MatchTailPredSealed<NewSkipped> for Cons<Wild<F>, Nil> {}
impl<NewSkipped, F: HasTrace> MatchTailPred<NewSkipped> for Cons<Wild<F>, Nil> {
    type Pred = MatchExcept<NewSkipped, Cons<Wild<F>, Nil>>;
}

impl<NewSkipped, V, F, H3, T3> sealed::MatchTailPredSealed<NewSkipped>
    for Cons<On<V, F>, Cons<H3, T3>>
where
    F: HasTrace,
    Cons<H3, T3>: NegateArms + MatchArmsTrace,
{
}
impl<NewSkipped, V, F, H3, T3> MatchTailPred<NewSkipped> for Cons<On<V, F>, Cons<H3, T3>>
where
    F: HasTrace,
    Cons<H3, T3>: NegateArms + MatchArmsTrace,
{
    type Pred = MatchExcept<NewSkipped, Cons<On<V, F>, Cons<H3, T3>>>;
}

impl<NewSkipped, V, F, H3, T3> sealed::MatchTailPredSealed<NewSkipped>
    for Cons<OnCheck<V, F>, Cons<H3, T3>>
where
    F: HasTrace,
    Cons<H3, T3>: NegateArms + MatchArmsTrace,
{
}
impl<NewSkipped, V, F, H3, T3> MatchTailPred<NewSkipped> for Cons<OnCheck<V, F>, Cons<H3, T3>>
where
    F: HasTrace,
    Cons<H3, T3>: NegateArms + MatchArmsTrace,
{
    type Pred = MatchExcept<NewSkipped, Cons<OnCheck<V, F>, Cons<H3, T3>>>;
}

/// Sealed helper protocol performing cycle-free exact branch expansion on [`Cons`]-normalized match-arm lists.
pub trait MatchArmsBranch<Skipped>:
    MatchArmsTrace + sealed::MatchArmsBranchSealed<Skipped>
{
    /// Corresponding semantic enum wrapper.
    type Wrap: BranchWrap;
    /// Exact predicate type for branch 1.
    type FirstPred: HasTrace;
    /// Exact predicate type for branch 2.
    type SecondPred: HasTrace;

    /// Splits the match-arm trace into the two sub-path traces.
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>>;
}

impl<Skipped, V, F, H2, T2> sealed::MatchArmsBranchSealed<Skipped> for Cons<On<V, F>, Cons<H2, T2>>
where
    F: HasTrace,
    Cons<H2, T2>: MatchTailPred<Cons<V, Skipped>>,
{
}
impl<Skipped, V, F, H2, T2> MatchArmsBranch<Skipped> for Cons<On<V, F>, Cons<H2, T2>>
where
    F: HasTrace,
    Cons<H2, T2>: MatchTailPred<Cons<V, Skipped>>,
{
    type Wrap = ArmBranchWrap;
    type FirstPred = OnOnly<V, F>;
    type SecondPred = <Cons<H2, T2> as MatchTailPred<Cons<V, Skipped>>>::Pred;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<Skipped, V, F, H2, T2> sealed::MatchArmsBranchSealed<Skipped>
    for Cons<OnCheck<V, F>, Cons<H2, T2>>
where
    F: HasTrace,
    Cons<H2, T2>: MatchTailPred<Cons<V, Skipped>>,
{
}
impl<Skipped, V, F, H2, T2> MatchArmsBranch<Skipped> for Cons<OnCheck<V, F>, Cons<H2, T2>>
where
    F: HasTrace,
    Cons<H2, T2>: MatchTailPred<Cons<V, Skipped>>,
{
    type Wrap = ArmBranchWrap;
    type FirstPred = OnCheckOnly<V, F>;
    type SecondPred = <Cons<H2, T2> as MatchTailPred<Cons<V, Skipped>>>::Pred;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<V, F: BranchSplit> sealed::MatchArmsBranchSealed<Nil> for Cons<On<V, F>, Nil> {}
impl<V, F: BranchSplit> MatchArmsBranch<Nil> for Cons<On<V, F>, Nil> {
    type Wrap = F::Wrap;
    type FirstPred = Match<Cons<On<V, F::FirstPred>, Nil>>;
    type SecondPred = Match<Cons<On<V, F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<SHead, STail, V, F: BranchSplit> sealed::MatchArmsBranchSealed<Cons<SHead, STail>>
    for Cons<On<V, F>, Nil>
{
}
impl<SHead, STail, V, F: BranchSplit> MatchArmsBranch<Cons<SHead, STail>> for Cons<On<V, F>, Nil> {
    type Wrap = F::Wrap;
    type FirstPred = OnOnly<V, F::FirstPred>;
    type SecondPred = OnOnly<V, F::SecondPred>;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<V, F: BranchSplit> sealed::MatchArmsBranchSealed<Nil> for Cons<OnCheck<V, F>, Nil> {}
impl<V, F: BranchSplit> MatchArmsBranch<Nil> for Cons<OnCheck<V, F>, Nil> {
    type Wrap = F::Wrap;
    type FirstPred = Match<Cons<OnCheck<V, F::FirstPred>, Nil>>;
    type SecondPred = Match<Cons<OnCheck<V, F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<SHead, STail, V, F: BranchSplit> sealed::MatchArmsBranchSealed<Cons<SHead, STail>>
    for Cons<OnCheck<V, F>, Nil>
{
}
impl<SHead, STail, V, F: BranchSplit> MatchArmsBranch<Cons<SHead, STail>>
    for Cons<OnCheck<V, F>, Nil>
{
    type Wrap = F::Wrap;
    type FirstPred = OnCheckOnly<V, F::FirstPred>;
    type SecondPred = OnCheckOnly<V, F::SecondPred>;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<F: BranchSplit> sealed::MatchArmsBranchSealed<Nil> for Cons<Wild<F>, Nil> {}
impl<F: BranchSplit> MatchArmsBranch<Nil> for Cons<Wild<F>, Nil> {
    type Wrap = F::Wrap;
    type FirstPred = Match<Cons<Wild<F::FirstPred>, Nil>>;
    type SecondPred = Match<Cons<Wild<F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<SHead, STail, F: BranchSplit> sealed::MatchArmsBranchSealed<Cons<SHead, STail>>
    for Cons<Wild<F>, Nil>
{
}
impl<SHead, STail, F: BranchSplit> MatchArmsBranch<Cons<SHead, STail>> for Cons<Wild<F>, Nil> {
    type Wrap = F::Wrap;
    type FirstPred = MatchExcept<Cons<SHead, STail>, Cons<Wild<F::FirstPred>, Nil>>;
    type SecondPred = MatchExcept<Cons<SHead, STail>, Cons<Wild<F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_trace(
        trace: Self::Trace,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<Arms> sealed::BranchSplitSealed for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsBranch<Nil>,
{
}
impl<Arms> BranchSplit for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsBranch<Nil>,
{
    type Wrap = <Arms::Cons as MatchArmsBranch<Nil>>::Wrap;
    type FirstPred = <Arms::Cons as MatchArmsBranch<Nil>>::FirstPred;
    type SecondPred = <Arms::Cons as MatchArmsBranch<Nil>>::SecondPred;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        <Arms::Cons as MatchArmsBranch<Nil>>::split_arms_trace(trace)
    }
}

impl<Skipped, Rest> sealed::BranchSplitSealed for MatchExcept<Skipped, Rest>
where
    Skipped: IntoCons,
    Rest: NegateArms,
    Rest::Cons: MatchArmsBranch<Skipped::Cons>,
{
}
impl<Skipped, Rest> BranchSplit for MatchExcept<Skipped, Rest>
where
    Skipped: IntoCons,
    Rest: NegateArms,
    Rest::Cons: MatchArmsBranch<Skipped::Cons>,
{
    type Wrap = <Rest::Cons as MatchArmsBranch<Skipped::Cons>>::Wrap;
    type FirstPred = <Rest::Cons as MatchArmsBranch<Skipped::Cons>>::FirstPred;
    type SecondPred = <Rest::Cons as MatchArmsBranch<Skipped::Cons>>::SecondPred;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        <Rest::Cons as MatchArmsBranch<Skipped::Cons>>::split_arms_trace(trace)
    }
}

impl<V, F: BranchSplit> sealed::BranchSplitSealed for OnOnly<V, F> {}
impl<V, F: BranchSplit> BranchSplit for OnOnly<V, F> {
    type Wrap = F::Wrap;
    type FirstPred = OnOnly<V, F::FirstPred>;
    type SecondPred = OnOnly<V, F::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<V, F: HasTrace> sealed::BranchSplitSealed for NotVariantOrOn<V, F> {}
impl<V, F: HasTrace> BranchSplit for NotVariantOrOn<V, F> {
    type Wrap = OrBranchWrap;
    type FirstPred = Then<Proj<0>, NotVariant<V>>;
    type SecondPred = OnOnly<V, F>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<V, F: BranchSplit> sealed::BranchSplitSealed for OnCheckOnly<V, F> {}
impl<V, F: BranchSplit> BranchSplit for OnCheckOnly<V, F> {
    type Wrap = F::Wrap;
    type FirstPred = OnCheckOnly<V, F::FirstPred>;
    type SecondPred = OnCheckOnly<V, F::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        F::split_trace(trace)
    }
}

impl<V, F: HasTrace> sealed::BranchSplitSealed for NotVariantOrCheck<V, F> {}
impl<V, F: HasTrace> BranchSplit for NotVariantOrCheck<V, F> {
    type Wrap = OrBranchWrap;
    type FirstPred = Then<Proj<0>, NotVariant<V>>;
    type SecondPred = OnCheckOnly<V, F>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<Skipped, Rest> sealed::BranchSplitSealed for SkippedOrMatch<Skipped, Rest>
where
    Rest: NegateArms,
    Rest::Cons: MatchArmsTrace,
{
}
impl<Skipped, Rest> BranchSplit for SkippedOrMatch<Skipped, Rest>
where
    Rest: NegateArms,
    Rest::Cons: MatchArmsTrace,
{
    type Wrap = OrBranchWrap;
    type FirstPred = IsSkippedVariant<Skipped>;
    type SecondPred = MatchExcept<Skipped, Rest>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<Cond, ThenFn, ElseFn> sealed::BranchSplitSealed for IfElse<Cond, ThenFn, ElseFn>
where
    Cond: HasTrace,
    Not<Cond>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
}
impl<Cond, ThenFn, ElseFn> BranchSplit for IfElse<Cond, ThenFn, ElseFn>
where
    Cond: HasTrace,
    Not<Cond>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
    type Wrap = IfBranchWrap;
    type FirstPred = AndFork<Cond, ThenFn>;
    type SecondPred = AndFork<Not<Cond>, ElseFn>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<P, ThenFn, ElseFn> sealed::BranchSplitSealed for RefineIf<P, ThenFn, ElseFn>
where
    P: HasTrace,
    Not<P>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
}
impl<P, ThenFn, ElseFn> BranchSplit for RefineIf<P, ThenFn, ElseFn>
where
    P: HasTrace,
    Not<P>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
    type Wrap = IfBranchWrap;
    type FirstPred = AndThen<P, ThenFn>;
    type SecondPred = AndThen<Not<P>, ElseFn>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<P, Q> sealed::BranchSplitSealed for ImpliesThen<P, Q>
where
    P: HasTrace,
    Not<P>: HasTrace,
    Q: HasTrace,
{
}
impl<P, Q> BranchSplit for ImpliesThen<P, Q>
where
    P: HasTrace,
    Not<P>: HasTrace,
    Q: HasTrace,
{
    type Wrap = OrBranchWrap;
    type FirstPred = Not<P>;
    type SecondPred = AndThen<P, Q>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<P: BranchSplit> sealed::BranchSplitSealed for IsSomeAnd<P> {}
impl<P: BranchSplit> BranchSplit for IsSomeAnd<P> {
    type Wrap = P::Wrap;
    type FirstPred = IsSomeAnd<P::FirstPred>;
    type SecondPred = IsSomeAnd<P::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        P::split_trace(trace)
    }
}

impl<P: HasTrace> sealed::BranchSplitSealed for IsNoneOr<P> {}
impl<P: HasTrace> BranchSplit for IsNoneOr<P> {
    type Wrap = OptBranchWrap;
    type FirstPred = IsSomeAnd<P>;
    type SecondPred = IsNone;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<P: BranchSplit> sealed::BranchSplitSealed for IsOkAnd<P> {}
impl<P: BranchSplit> BranchSplit for IsOkAnd<P> {
    type Wrap = P::Wrap;
    type FirstPred = IsOkAnd<P::FirstPred>;
    type SecondPred = IsOkAnd<P::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        P::split_trace(trace)
    }
}

impl<P: HasTrace> sealed::BranchSplitSealed for IsErrOr<P> {}
impl<P: HasTrace> BranchSplit for IsErrOr<P> {
    type Wrap = ResBranchWrap;
    type FirstPred = IsOkAnd<P>;
    type SecondPred = IsErr;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}

impl<Q: BranchSplit> sealed::BranchSplitSealed for IsErrAnd<Q> {}
impl<Q: BranchSplit> BranchSplit for IsErrAnd<Q> {
    type Wrap = Q::Wrap;
    type FirstPred = IsErrAnd<Q::FirstPred>;
    type SecondPred = IsErrAnd<Q::SecondPred>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        Q::split_trace(trace)
    }
}

impl<Q: HasTrace> sealed::BranchSplitSealed for IsOkOr<Q> {}
impl<Q: HasTrace> BranchSplit for IsOkOr<Q> {
    type Wrap = ResBranchWrap;
    type FirstPred = IsOk;
    type SecondPred = IsErrAnd<Q>;

    #[inline]
    fn split_trace(
        trace: TraceOf<Self>,
    ) -> OrTrace<TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>> {
        trace
    }
}
