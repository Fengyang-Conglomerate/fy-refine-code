//! Protocols for explicitly dropping one side of a conjunctive promise ([`AndFirstSplit`], [`AndSplit`], and single-arm match-drilling helpers).

use crate::func::branch::{
    AndThen, AndThenHeld, IsErrAnd, IsOkAnd, IsSomeAnd, Match, MatchExcept, OnCheckOnly, OnOnly,
};
use crate::func::logic::{AndFork, AndPair};
use crate::func::proj::Proj;
use crate::func::wire::pair::{WithLeftRef, WithRightRef};
use crate::func::wire::single::{ByRef, Then};
use crate::pure::variant::{Cons, IntoCons, NegateArms, Nil, On, OnCheck, Wild};

use super::trace::{HasTrace, MatchArmsTrace, TraceOf};

pub(crate) mod sealed {
    pub trait AndFirstSplitSealed {}
    pub trait AndSplitSealed {}
    pub trait MatchArmsAndFirstSplitSealed<Skipped> {}
    pub trait MatchArmsAndSplitSealed<Skipped> {}
}

/// Sealed protocol for losslessly extracting the first component of a conjunction (dropping the second component while retaining the first exact promise):
/// applies to [`AndFork`] / [`AndPair`] / [`AndThen`] (unconditionally safe even when the second component depends on the first),
/// and automatically drills through outer [`Then`] / [`ByRef`] / [`WithLeftRef`] / [`WithRightRef`] / single-arm [`Match`] / single-arm [`MatchExcept`] / [`OnOnly`] / [`OnCheckOnly`] / `Is*And`.
pub trait AndFirstSplit: HasTrace + sealed::AndFirstSplitSealed {
    /// Exact predicate type for the first component.
    type FirstPred: HasTrace;

    /// Extracts the first component's trace from a conjunctive trace (discarding the second).
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred>;
}

/// Sealed protocol for two-sided conjunctive projection (explicitly dropping either the first or second promise):
/// applies to [`AndFork`] / [`AndPair`], automatically drilling through outer [`Then`] / [`ByRef`] / [`WithLeftRef`] / [`WithRightRef`] / single-arm [`Match`] / single-arm [`MatchExcept`] / [`OnOnly`] / [`OnCheckOnly`] / `Is*And`.
///
/// Sealed inside the crate so downstream code cannot implement it on custom predicates to forge sub-conjunct proofs:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::branch::{IsNone, IsSome};
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::pred::AutoNot;
/// use fy_refine_core::pure::view::HasView;
/// use fy_refine_core::subset::exact::{AndSplit, LeafTrace};
///
/// struct AlwaysTrue;
/// impl AutoNot for AlwaysTrue {}
/// unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for AlwaysTrue {
///     type Output = bool;
///     fn call(_: &'a T) -> bool { true }
/// }
///
/// impl AndSplit for AlwaysTrue {
///     type SecondPred = IsNone;
///     fn split_trace(t: LeafTrace) -> (LeafTrace, LeafTrace) {
///         (t, t)
///     }
/// }
/// ```
pub trait AndSplit: AndFirstSplit + sealed::AndSplitSealed {
    /// Exact predicate type for the second component.
    type SecondPred: HasTrace;

    /// Splits a conjunctive trace into the traces for its first and second components.
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>);
}

impl<F: HasTrace, S: HasTrace> sealed::AndFirstSplitSealed for AndFork<F, S> {}
impl<F: HasTrace, S: HasTrace> AndFirstSplit for AndFork<F, S> {
    type FirstPred = F;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        trace.0
    }
}

impl<F: HasTrace, S: HasTrace> sealed::AndSplitSealed for AndFork<F, S> {}
impl<F: HasTrace, S: HasTrace> AndSplit for AndFork<F, S> {
    type SecondPred = S;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        (trace.0, trace.1)
    }
}

impl<F: HasTrace, S: HasTrace> sealed::AndFirstSplitSealed for AndPair<F, S> {}
impl<F: HasTrace, S: HasTrace> AndFirstSplit for AndPair<F, S> {
    type FirstPred = Then<Proj<0>, F>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        trace.0
    }
}

impl<F: HasTrace, S: HasTrace> sealed::AndSplitSealed for AndPair<F, S> {}
impl<F: HasTrace, S: HasTrace> AndSplit for AndPair<F, S> {
    type SecondPred = Then<Proj<1>, S>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        (trace.0, trace.1)
    }
}

impl<P: HasTrace, Q: HasTrace> sealed::AndFirstSplitSealed for AndThen<P, Q> {}
impl<P: HasTrace, Q: HasTrace> AndFirstSplit for AndThen<P, Q> {
    type FirstPred = P;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        trace.0
    }
}

impl<P, Q: AndFirstSplit> sealed::AndFirstSplitSealed for AndThenHeld<P, Q> {}
impl<P, Q: AndFirstSplit> AndFirstSplit for AndThenHeld<P, Q> {
    type FirstPred = AndThenHeld<P, Q::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        Q::split_first_trace(trace)
    }
}

impl<P, Q: AndSplit> sealed::AndSplitSealed for AndThenHeld<P, Q> {}
impl<P, Q: AndSplit> AndSplit for AndThenHeld<P, Q> {
    type SecondPred = AndThenHeld<P, Q::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        Q::split_trace(trace)
    }
}

impl<F, Q: AndFirstSplit> sealed::AndFirstSplitSealed for Then<F, Q> {}
impl<F, Q: AndFirstSplit> AndFirstSplit for Then<F, Q> {
    type FirstPred = Then<F, Q::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        Q::split_first_trace(trace)
    }
}

impl<F, Q: AndSplit> sealed::AndSplitSealed for Then<F, Q> {}
impl<F, Q: AndSplit> AndSplit for Then<F, Q> {
    type SecondPred = Then<F, Q::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        Q::split_trace(trace)
    }
}

impl<Q: AndFirstSplit> sealed::AndFirstSplitSealed for ByRef<Q> {}
impl<Q: AndFirstSplit> AndFirstSplit for ByRef<Q> {
    type FirstPred = ByRef<Q::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        Q::split_first_trace(trace)
    }
}

impl<Q: AndSplit> sealed::AndSplitSealed for ByRef<Q> {}
impl<Q: AndSplit> AndSplit for ByRef<Q> {
    type SecondPred = ByRef<Q::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        Q::split_trace(trace)
    }
}

impl<Q: AndFirstSplit> sealed::AndFirstSplitSealed for WithLeftRef<Q> {}
impl<Q: AndFirstSplit> AndFirstSplit for WithLeftRef<Q> {
    type FirstPred = WithLeftRef<Q::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        Q::split_first_trace(trace)
    }
}

impl<Q: AndSplit> sealed::AndSplitSealed for WithLeftRef<Q> {}
impl<Q: AndSplit> AndSplit for WithLeftRef<Q> {
    type SecondPred = WithLeftRef<Q::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        Q::split_trace(trace)
    }
}

impl<Q: AndFirstSplit> sealed::AndFirstSplitSealed for WithRightRef<Q> {}
impl<Q: AndFirstSplit> AndFirstSplit for WithRightRef<Q> {
    type FirstPred = WithRightRef<Q::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        Q::split_first_trace(trace)
    }
}

impl<Q: AndSplit> sealed::AndSplitSealed for WithRightRef<Q> {}
impl<Q: AndSplit> AndSplit for WithRightRef<Q> {
    type SecondPred = WithRightRef<Q::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        Q::split_trace(trace)
    }
}

/// Sealed helper protocol: transparently extracts the first conjunct when a match-arm list has narrowed to a single arm (`On` / `OnCheck` or trailing `Wild`) whose body supports [`AndFirstSplit`].
pub trait MatchArmsAndFirstSplit<Skipped>:
    MatchArmsTrace + sealed::MatchArmsAndFirstSplitSealed<Skipped>
{
    /// Exact predicate for the first component.
    type FirstPred: HasTrace;

    /// Extracts the trace for the first conjunct.
    fn split_arms_first(trace: Self::Trace) -> TraceOf<Self::FirstPred>;
}

impl<V, F: AndFirstSplit> sealed::MatchArmsAndFirstSplitSealed<Nil> for Cons<On<V, F>, Nil> {}
impl<V, F: AndFirstSplit> MatchArmsAndFirstSplit<Nil> for Cons<On<V, F>, Nil> {
    type FirstPred = Match<Cons<On<V, F::FirstPred>, Nil>>;

    #[inline]
    fn split_arms_first(trace: Self::Trace) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

impl<SHead, STail, V, F: AndFirstSplit> sealed::MatchArmsAndFirstSplitSealed<Cons<SHead, STail>>
    for Cons<On<V, F>, Nil>
{
}
impl<SHead, STail, V, F: AndFirstSplit> MatchArmsAndFirstSplit<Cons<SHead, STail>>
    for Cons<On<V, F>, Nil>
{
    type FirstPred = OnOnly<V, F::FirstPred>;

    #[inline]
    fn split_arms_first(trace: Self::Trace) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

impl<V, F: AndFirstSplit> sealed::MatchArmsAndFirstSplitSealed<Nil> for Cons<OnCheck<V, F>, Nil> {}
impl<V, F: AndFirstSplit> MatchArmsAndFirstSplit<Nil> for Cons<OnCheck<V, F>, Nil> {
    type FirstPred = Match<Cons<OnCheck<V, F::FirstPred>, Nil>>;

    #[inline]
    fn split_arms_first(trace: Self::Trace) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

impl<SHead, STail, V, F: AndFirstSplit> sealed::MatchArmsAndFirstSplitSealed<Cons<SHead, STail>>
    for Cons<OnCheck<V, F>, Nil>
{
}
impl<SHead, STail, V, F: AndFirstSplit> MatchArmsAndFirstSplit<Cons<SHead, STail>>
    for Cons<OnCheck<V, F>, Nil>
{
    type FirstPred = OnCheckOnly<V, F::FirstPred>;

    #[inline]
    fn split_arms_first(trace: Self::Trace) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

impl<F: AndFirstSplit> sealed::MatchArmsAndFirstSplitSealed<Nil> for Cons<Wild<F>, Nil> {}
impl<F: AndFirstSplit> MatchArmsAndFirstSplit<Nil> for Cons<Wild<F>, Nil> {
    type FirstPred = Match<Cons<Wild<F::FirstPred>, Nil>>;

    #[inline]
    fn split_arms_first(trace: Self::Trace) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

impl<SHead, STail, F: AndFirstSplit> sealed::MatchArmsAndFirstSplitSealed<Cons<SHead, STail>>
    for Cons<Wild<F>, Nil>
{
}
impl<SHead, STail, F: AndFirstSplit> MatchArmsAndFirstSplit<Cons<SHead, STail>>
    for Cons<Wild<F>, Nil>
{
    type FirstPred = MatchExcept<Cons<SHead, STail>, Cons<Wild<F::FirstPred>, Nil>>;

    #[inline]
    fn split_arms_first(trace: Self::Trace) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

/// Sealed helper protocol: transparently performs conjunctive splitting when a match-arm list has narrowed to a single arm (`On` / `OnCheck` or trailing `Wild`) whose body is a conjunction.
pub trait MatchArmsAndSplit<Skipped>:
    MatchArmsAndFirstSplit<Skipped> + sealed::MatchArmsAndSplitSealed<Skipped>
{
    /// Exact predicate for the second component.
    type SecondPred: HasTrace;

    /// Splits the conjunctive trace into first and second component traces.
    fn split_arms_and(trace: Self::Trace) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>);
}

impl<V, F: AndSplit> sealed::MatchArmsAndSplitSealed<Nil> for Cons<On<V, F>, Nil> {}
impl<V, F: AndSplit> MatchArmsAndSplit<Nil> for Cons<On<V, F>, Nil> {
    type SecondPred = Match<Cons<On<V, F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_and(trace: Self::Trace) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<SHead, STail, V, F: AndSplit> sealed::MatchArmsAndSplitSealed<Cons<SHead, STail>>
    for Cons<On<V, F>, Nil>
{
}
impl<SHead, STail, V, F: AndSplit> MatchArmsAndSplit<Cons<SHead, STail>> for Cons<On<V, F>, Nil> {
    type SecondPred = OnOnly<V, F::SecondPred>;

    #[inline]
    fn split_arms_and(trace: Self::Trace) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<V, F: AndSplit> sealed::MatchArmsAndSplitSealed<Nil> for Cons<OnCheck<V, F>, Nil> {}
impl<V, F: AndSplit> MatchArmsAndSplit<Nil> for Cons<OnCheck<V, F>, Nil> {
    type SecondPred = Match<Cons<OnCheck<V, F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_and(trace: Self::Trace) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<SHead, STail, V, F: AndSplit> sealed::MatchArmsAndSplitSealed<Cons<SHead, STail>>
    for Cons<OnCheck<V, F>, Nil>
{
}
impl<SHead, STail, V, F: AndSplit> MatchArmsAndSplit<Cons<SHead, STail>>
    for Cons<OnCheck<V, F>, Nil>
{
    type SecondPred = OnCheckOnly<V, F::SecondPred>;

    #[inline]
    fn split_arms_and(trace: Self::Trace) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<F: AndSplit> sealed::MatchArmsAndSplitSealed<Nil> for Cons<Wild<F>, Nil> {}
impl<F: AndSplit> MatchArmsAndSplit<Nil> for Cons<Wild<F>, Nil> {
    type SecondPred = Match<Cons<Wild<F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_and(trace: Self::Trace) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<SHead, STail, F: AndSplit> sealed::MatchArmsAndSplitSealed<Cons<SHead, STail>>
    for Cons<Wild<F>, Nil>
{
}
impl<SHead, STail, F: AndSplit> MatchArmsAndSplit<Cons<SHead, STail>> for Cons<Wild<F>, Nil> {
    type SecondPred = MatchExcept<Cons<SHead, STail>, Cons<Wild<F::SecondPred>, Nil>>;

    #[inline]
    fn split_arms_and(trace: Self::Trace) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<Arms> sealed::AndFirstSplitSealed for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsAndFirstSplit<Nil>,
{
}
impl<Arms> AndFirstSplit for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsAndFirstSplit<Nil>,
{
    type FirstPred = <Arms::Cons as MatchArmsAndFirstSplit<Nil>>::FirstPred;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        <Arms::Cons as MatchArmsAndFirstSplit<Nil>>::split_arms_first(trace)
    }
}

impl<Arms> sealed::AndSplitSealed for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsAndSplit<Nil>,
{
}
impl<Arms> AndSplit for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsAndSplit<Nil>,
{
    type SecondPred = <Arms::Cons as MatchArmsAndSplit<Nil>>::SecondPred;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        <Arms::Cons as MatchArmsAndSplit<Nil>>::split_arms_and(trace)
    }
}

impl<Skipped, Rest> sealed::AndFirstSplitSealed for MatchExcept<Skipped, Rest>
where
    Skipped: IntoCons,
    Rest: NegateArms,
    Rest::Cons: MatchArmsAndFirstSplit<Skipped::Cons>,
{
}
impl<Skipped, Rest> AndFirstSplit for MatchExcept<Skipped, Rest>
where
    Skipped: IntoCons,
    Rest: NegateArms,
    Rest::Cons: MatchArmsAndFirstSplit<Skipped::Cons>,
{
    type FirstPred = <Rest::Cons as MatchArmsAndFirstSplit<Skipped::Cons>>::FirstPred;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        <Rest::Cons as MatchArmsAndFirstSplit<Skipped::Cons>>::split_arms_first(trace)
    }
}

impl<Skipped, Rest> sealed::AndSplitSealed for MatchExcept<Skipped, Rest>
where
    Skipped: IntoCons,
    Rest: NegateArms,
    Rest::Cons: MatchArmsAndSplit<Skipped::Cons>,
{
}
impl<Skipped, Rest> AndSplit for MatchExcept<Skipped, Rest>
where
    Skipped: IntoCons,
    Rest: NegateArms,
    Rest::Cons: MatchArmsAndSplit<Skipped::Cons>,
{
    type SecondPred = <Rest::Cons as MatchArmsAndSplit<Skipped::Cons>>::SecondPred;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        <Rest::Cons as MatchArmsAndSplit<Skipped::Cons>>::split_arms_and(trace)
    }
}

impl<V, F: AndFirstSplit> sealed::AndFirstSplitSealed for OnOnly<V, F> {}
impl<V, F: AndFirstSplit> AndFirstSplit for OnOnly<V, F> {
    type FirstPred = OnOnly<V, F::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

impl<V, F: AndSplit> sealed::AndSplitSealed for OnOnly<V, F> {}
impl<V, F: AndSplit> AndSplit for OnOnly<V, F> {
    type SecondPred = OnOnly<V, F::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<V, F: AndFirstSplit> sealed::AndFirstSplitSealed for OnCheckOnly<V, F> {}
impl<V, F: AndFirstSplit> AndFirstSplit for OnCheckOnly<V, F> {
    type FirstPred = OnCheckOnly<V, F::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        F::split_first_trace(trace)
    }
}

impl<V, F: AndSplit> sealed::AndSplitSealed for OnCheckOnly<V, F> {}
impl<V, F: AndSplit> AndSplit for OnCheckOnly<V, F> {
    type SecondPred = OnCheckOnly<V, F::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        F::split_trace(trace)
    }
}

impl<P: AndFirstSplit> sealed::AndFirstSplitSealed for IsSomeAnd<P> {}
impl<P: AndFirstSplit> AndFirstSplit for IsSomeAnd<P> {
    type FirstPred = IsSomeAnd<P::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        P::split_first_trace(trace)
    }
}

impl<P: AndSplit> sealed::AndSplitSealed for IsSomeAnd<P> {}
impl<P: AndSplit> AndSplit for IsSomeAnd<P> {
    type SecondPred = IsSomeAnd<P::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        P::split_trace(trace)
    }
}

impl<P: AndFirstSplit> sealed::AndFirstSplitSealed for IsOkAnd<P> {}
impl<P: AndFirstSplit> AndFirstSplit for IsOkAnd<P> {
    type FirstPred = IsOkAnd<P::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        P::split_first_trace(trace)
    }
}

impl<P: AndSplit> sealed::AndSplitSealed for IsOkAnd<P> {}
impl<P: AndSplit> AndSplit for IsOkAnd<P> {
    type SecondPred = IsOkAnd<P::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        P::split_trace(trace)
    }
}

impl<Q: AndFirstSplit> sealed::AndFirstSplitSealed for IsErrAnd<Q> {}
impl<Q: AndFirstSplit> AndFirstSplit for IsErrAnd<Q> {
    type FirstPred = IsErrAnd<Q::FirstPred>;

    #[inline]
    fn split_first_trace(trace: TraceOf<Self>) -> TraceOf<Self::FirstPred> {
        Q::split_first_trace(trace)
    }
}

impl<Q: AndSplit> sealed::AndSplitSealed for IsErrAnd<Q> {}
impl<Q: AndSplit> AndSplit for IsErrAnd<Q> {
    type SecondPred = IsErrAnd<Q::SecondPred>;

    #[inline]
    fn split_trace(trace: TraceOf<Self>) -> (TraceOf<Self::FirstPred>, TraceOf<Self::SecondPred>) {
        Q::split_trace(trace)
    }
}
