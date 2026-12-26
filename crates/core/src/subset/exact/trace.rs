//! Exact proof execution traces ([`LeafTrace`], [`AndTrace`], [`OrTrace`]), branch-state markers ([`NoBranch`] / [`HasBranch`]),
//! two-kind predicate dispatch ([`HasPredKind`] / [`LeafKind`] / [`CompositeKind`]), and trace type mapping ([`TraceByKind`]).

use crate::func::ascii::{EqIgnoreAsciiCaseRef, NeIgnoreAsciiCaseRef};
use crate::func::branch::{
    AndThen, AndThenHeld, IfElse, ImpliesThen, ImpliesThenHeld, IsErr, IsErrAnd, IsErrOr, IsNone,
    IsNoneOr, IsOk, IsOkAnd, IsOkOr, IsSkippedVariant, IsSome, IsSomeAnd, IsVariant, Match,
    MatchExcept, NotSkippedVariant, NotVariant, NotVariantOrCheck, NotVariantOrOn, OnCheckOnly,
    OnOnly, RefineIf, SkippedOrMatch,
};
use crate::func::char::{
    IsUnicodeAlphabetic, IsUnicodeAlphanumeric, IsUnicodeControl, IsUnicodeLowercase,
    IsUnicodeNumeric, IsUnicodeUppercase, IsUnicodeWhitespace, NotUnicodeAlphabetic,
    NotUnicodeAlphanumeric, NotUnicodeControl, NotUnicodeLowercase, NotUnicodeNumeric,
    NotUnicodeUppercase, NotUnicodeWhitespace,
};
use crate::func::cmp::{Eq0, EqRef, Ge0, GeRef, Gt0, GtRef, Le0, LeRef, Lt0, LtRef, Ne0, NeRef};
use crate::func::collection::{ContainsKeyRef, NotContainsKeyRef};
use crate::func::constant::{Bool, Const};
use crate::func::float::{IsSignBitNeg, IsSignBitPos};
use crate::func::int::{IsEven, IsMultipleOf, IsOdd, IsPowerOfTwo, NotMultipleOf, NotPowerOfTwo};
use crate::func::iter::{IterAll, IterAny, IterIsEmpty, IterIsNonEmpty};
use crate::func::len::{IsEmpty, IsNonEmpty};
use crate::func::logic::{
    AndFork, AndPair, IffFork, IffPair, NotVal, OrFork, OrPair, XorFork, XorPair,
};
use crate::func::wire::pair::{WithLeftRef, WithRightRef};
use crate::func::wire::single::{ByRef, Id, Then};
use crate::pure::pred::{AutoNot, HasNot, Not, RawNot};
use crate::pure::variant::{Cons, NegateArms, Nil, On, OnCheck, Wild};

pub(crate) mod sealed {
    use crate::pure::pred::HasNot;
    use crate::pure::variant::{Cons, Nil, On, OnCheck, Wild};

    use super::{AndTrace, HasBranch, LeafTrace, NoBranch, OrTrace, PredKind};

    pub trait KindSealed {}

    pub trait BranchStateSealed {}
    impl BranchStateSealed for NoBranch {}
    impl BranchStateSealed for HasBranch {}

    pub trait TraceSealed {}
    impl TraceSealed for LeafTrace {}
    impl<F, S> TraceSealed for AndTrace<F, S> {}
    impl<F, S> TraceSealed for OrTrace<F, S> {}

    /// Internal sealed protocol for synthesizing branchless traces: hides [`Self::unit`] inside `pub(crate)`
    /// so downstream safe code cannot forge trace instances via `LeafTrace::unit()`.
    pub trait NoBranchTraceSealed: TraceSealed {
        fn unit() -> Self;
    }

    impl NoBranchTraceSealed for LeafTrace {
        #[inline]
        fn unit() -> Self {
            Self::NEW
        }
    }

    impl<F: NoBranchTraceSealed, S: NoBranchTraceSealed> NoBranchTraceSealed for AndTrace<F, S> {
        #[inline]
        fn unit() -> Self {
            Self(F::unit(), S::unit())
        }
    }

    pub trait MatchArmsSealed {}
    impl<F: super::HasTrace> MatchArmsSealed for Cons<Wild<F>, Nil> {}
    impl<V, F: super::HasTrace> MatchArmsSealed for Cons<On<V, F>, Nil> {}
    impl<V, F: super::HasTrace, Tail: super::MatchArmsTrace> MatchArmsSealed for Cons<On<V, F>, Tail> {}
    impl<V, F: super::HasTrace> MatchArmsSealed for Cons<OnCheck<V, F>, Nil> {}
    impl<V, F: super::HasTrace, Tail: super::MatchArmsTrace> MatchArmsSealed
        for Cons<OnCheck<V, F>, Tail>
    {
    }

    /// Seals [`super::HasPredKind`] to prevent external types from forging [`super::CompositeKind`] and bypassing `DecideByKind`.
    pub trait HasPredKindSealed {}

    /// Seals [`super::TraceByKind`] to prevent external types from forging mismatched `Trace` types (e.g., claiming `NoBranchTrace` illegitimately).
    pub trait TraceByKindSealed<Kind: PredKind> {}

    impl<P: HasNot> TraceByKindSealed<super::LeafKind> for P {}
}

/// Atomic leaf-node execution trace (0 bytes, crate-sealed constructor): branchless witness that the leaf predicate held.
///
/// Downstream code cannot directly construct a trace to forge an exact proof:
///
/// ```compile_fail,E0423
/// use fy_refine_core::subset::exact::LeafTrace;
///
/// let _ = LeafTrace;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafTrace(pub(crate) ());

impl LeafTrace {
    /// Crate-internal zero-sized atomic leaf trace instance.
    pub(crate) const NEW: Self = Self(());
}

/// Conjunctive execution trace (crate-sealed constructor): holds the first trace `F` and second trace `S` in evaluation order (remains 0 bytes when both `F` and `S` are zero-sized).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AndTrace<F, S>(pub(crate) F, pub(crate) S);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrTraceInner<F, S> {
    First(F),
    Second(S),
}

/// Binary-branch execution trace (crate-sealed constructor): records whether the first or second branch was taken in linear short-circuit order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrTrace<F, S>(pub(crate) OrTraceInner<F, S>);

impl<F, S> OrTrace<F, S> {
    #[inline]
    pub(crate) const fn first(first: F) -> Self {
        Self(OrTraceInner::First(first))
    }

    #[inline]
    pub(crate) const fn second(second: S) -> Self {
        Self(OrTraceInner::Second(second))
    }

    #[inline]
    pub(crate) fn into_inner(self) -> OrTraceInner<F, S> {
        self.0
    }
}

/// Compile-time branch-state marker indicating that a trace contains no runtime branches (always a unique 0-byte value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoBranch;

/// Compile-time branch-state marker indicating that a trace contains at least one runtime branch ([`OrTrace`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HasBranch;

/// Sealed compile-time branch-presence algebra used to propagate branch state through conjunctive traces.
pub trait BranchState: sealed::BranchStateSealed {
    /// Logical OR of two branch states: yields [`NoBranch`] only when both sides are [`NoBranch`], otherwise [`HasBranch`].
    type Or<Rhs: BranchState>: BranchState;
}

impl BranchState for NoBranch {
    type Or<Rhs: BranchState> = Rhs;
}

impl BranchState for HasBranch {
    type Or<Rhs: BranchState> = Self;
}

/// Sealed trace branch-state protocol: statically classifies any trace as [`NoBranch`] or [`HasBranch`].
pub trait TraceBranchState: Copy + sealed::TraceSealed {
    /// Whether this trace contains a runtime branch ([`NoBranch`] or [`HasBranch`]).
    type BranchState: BranchState;
}

impl TraceBranchState for LeafTrace {
    type BranchState = NoBranch;
}

impl<F: Copy, S: Copy> TraceBranchState for OrTrace<F, S> {
    type BranchState = HasBranch;
}

impl<F: TraceBranchState, S: TraceBranchState> TraceBranchState for AndTrace<F, S> {
    type BranchState = <F::BranchState as BranchState>::Or<S::BranchState>;
}

/// Sealed marker trait for branchless zero-byte traces with a unique canonical value:
/// implemented only for branch-free 0-byte traces ([`LeafTrace`] and purely branchless [`AndTrace`]),
/// enabling zero-cost synthesis of the canonical trace inside the crate without re-evaluating existing promises.
/// Its constructor is sealed inside the crate and inaccessible to downstream code:
///
/// ```compile_fail,E0599
/// use fy_refine_core::subset::exact::{LeafTrace, NoBranchTrace};
///
/// fn reject_forge_unit<T: NoBranchTrace>() {
///     let _ = LeafTrace::unit();
/// }
/// ```
pub trait NoBranchTrace:
    TraceBranchState<BranchState = NoBranch> + sealed::NoBranchTraceSealed
{
}

impl NoBranchTrace for LeafTrace {}

impl<F: NoBranchTrace, S: NoBranchTrace> NoBranchTrace for AndTrace<F, S> {}

/// Synthesizes the unique canonical branchless trace at zero cost within the crate.
#[inline]
pub(crate) fn unit_trace<T: NoBranchTrace>() -> T {
    <T as sealed::NoBranchTraceSealed>::unit()
}

/// Sealed two-kind predicate dispatch marker trait separating blanket leaf-predicate impls (`for P`) from concrete crate-local combinators on stable Rust.
pub trait PredKind: sealed::KindSealed {}

/// Atomic leaf-predicate kind marker (covering all [`AutoNot`] custom predicates, [`RawNot`], built-in leaf predicates, and manual paired `HasNot` leaf predicates implementing [`LeafPred`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafKind(());

/// Crate-local composite-combinator kind marker (shared by all disjoint local combinator structs; cannot be claimed externally).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeKind(());

impl sealed::KindSealed for LeafKind {}
impl PredKind for LeafKind {}

impl sealed::KindSealed for CompositeKind {}
impl PredKind for CompositeKind {}

/// Safe opt-in marker for custom leaf predicates: grants [`LeafKind`], [`LeafTrace`], and exact decision support to manually paired `unsafe impl HasNot` leaf predicates.
///
/// - Custom predicates implementing [`AutoNot`] (and their [`RawNot`]) receive this marker automatically;
/// - Manually paired `unsafe impl HasNot` leaf predicates only need a single safe line `impl LeafPred for MyPred {}` to integrate with all exact-proof and checked-construction entry points without being able to forge [`CompositeKind`].
pub trait LeafPred: HasNot {}

impl<P: AutoNot> LeafPred for P {}

impl<P: AutoNot> LeafPred for RawNot<P> {}

/// Sealed two-kind predicate dispatch trait (aligned with the crate's `Has*` family), providing compile-time dispatch tags for exact decisions and trace mapping.
///
/// Sealed inside the crate so downstream types cannot implement it directly or claim [`CompositeKind`] (custom leaf predicates should implement safe [`AutoNot`] or [`LeafPred`] instead):
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::pred::HasNot;
/// use fy_refine_core::subset::exact::{CompositeKind, HasPredKind};
///
/// struct FakeComposite;
/// unsafe impl HasNot for FakeComposite { type Not = Self; }
///
/// // Downstream types cannot implement sealed `HasPredKind` to forge `CompositeKind`.
/// impl HasPredKind for FakeComposite {
///     type Kind = CompositeKind;
/// }
/// ```
pub trait HasPredKind: HasNot + sealed::HasPredKindSealed {
    /// Sealed kind tag for this predicate ([`LeafKind`] or [`CompositeKind`]).
    type Kind: PredKind;
}

impl<P: LeafPred> sealed::HasPredKindSealed for P {}

impl<P: LeafPred> HasPredKind for P {
    type Kind = LeafKind;
}

macro_rules! impl_leaf_pred_kind {
    ($($Ty:ty),+ $(,)?) => {
        $(
            impl LeafPred for $Ty {}
        )+
    };
}

impl_leaf_pred_kind!(
    Const<Bool<true>>,
    Const<Bool<false>>,
    NotVal,
    Id,
    EqRef,
    NeRef,
    LtRef,
    LeRef,
    GtRef,
    GeRef,
    Eq0,
    Ne0,
    Lt0,
    Le0,
    Gt0,
    Ge0,
    IsEmpty,
    IsNonEmpty,
    IsSignBitNeg,
    IsSignBitPos,
    IsEven,
    IsOdd,
    IsPowerOfTwo,
    NotPowerOfTwo,
    EqIgnoreAsciiCaseRef,
    NeIgnoreAsciiCaseRef,
    IsUnicodeAlphabetic,
    NotUnicodeAlphabetic,
    IsUnicodeLowercase,
    NotUnicodeLowercase,
    IsUnicodeUppercase,
    NotUnicodeUppercase,
    IsUnicodeNumeric,
    NotUnicodeNumeric,
    IsUnicodeAlphanumeric,
    NotUnicodeAlphanumeric,
    IsUnicodeWhitespace,
    NotUnicodeWhitespace,
    IsUnicodeControl,
    NotUnicodeControl,
    ContainsKeyRef,
    NotContainsKeyRef,
    IterIsEmpty,
    IterIsNonEmpty,
    IsSome,
    IsNone,
    IsOk,
    IsErr,
);

impl<const N: u128> LeafPred for IsMultipleOf<N> {}
impl<const N: u128> LeafPred for NotMultipleOf<N> {}

impl<P: HasNot> LeafPred for IterAll<P> {}
impl<P: HasNot> LeafPred for IterAny<P> {}

impl<V> LeafPred for IsVariant<V> {}
impl<V> LeafPred for NotVariant<V> {}

impl<Skipped> LeafPred for IsSkippedVariant<Skipped> {}
impl<Skipped> LeafPred for NotSkippedVariant<Skipped> {}

macro_rules! impl_composite_pred_kind {
    ($([$($gen:tt)*] $Ty:ty),+ $(,)?) => {
        $(
            impl<$($gen)*> sealed::HasPredKindSealed for $Ty {}
            impl<$($gen)*> HasPredKind for $Ty {
                type Kind = CompositeKind;
            }
        )+
    };
}

impl_composite_pred_kind!(
    [Arms: NegateArms] Match<Arms>,
    [V, F: HasNot] OnOnly<V, F>,
    [V, F: HasNot] NotVariantOrOn<V, F>,
    [V, F: HasNot] OnCheckOnly<V, F>,
    [V, F: HasNot] NotVariantOrCheck<V, F>,
    [Skipped, Rest: NegateArms] MatchExcept<Skipped, Rest>,
    [Skipped, Rest: NegateArms] SkippedOrMatch<Skipped, Rest>,
    [Cond, ThenFn: HasNot, ElseFn: HasNot] IfElse<Cond, ThenFn, ElseFn>,
    [P, ThenFn: HasNot, ElseFn: HasNot] RefineIf<P, ThenFn, ElseFn>,
    [P, Q: HasNot] AndThen<P, Q>,
    [P, Q: HasNot] AndThenHeld<P, Q>,
    [P, Q: HasNot] ImpliesThen<P, Q>,
    [P, Q: HasNot] ImpliesThenHeld<P, Q>,
    [P: HasNot] IsSomeAnd<P>,
    [P: HasNot] IsNoneOr<P>,
    [P: HasNot] IsOkAnd<P>,
    [P: HasNot] IsErrOr<P>,
    [Q: HasNot] IsErrAnd<Q>,
    [Q: HasNot] IsOkOr<Q>,
    [P: HasPredKind] WithLeftRef<P>,
    [P: HasPredKind] WithRightRef<P>,
    [F: HasPredKind, S: HasPredKind] AndFork<F, S>,
    [F: HasPredKind, S: HasPredKind] OrFork<F, S>,
    [F: HasPredKind, S: HasPredKind] XorFork<F, S>,
    [F: HasPredKind, S: HasPredKind] IffFork<F, S>,
    [F: HasPredKind, S: HasPredKind] AndPair<F, S>,
    [F: HasPredKind, S: HasPredKind] OrPair<F, S>,
    [F: HasPredKind, S: HasPredKind] XorPair<F, S>,
    [F: HasPredKind, S: HasPredKind] IffPair<F, S>,
    [F, P: HasPredKind] Then<F, P>,
    [P: HasPredKind] ByRef<P>,
);

/// Sealed execution-trace type-mapping protocol: maps predicate `Self` (dispatched by `Kind`) to the trace type [`Self::Trace`] stored when `Self` holds.
///
/// Downstream code cannot implement this trait directly to forge a mismatched `Trace` type:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::pred::HasNot;
/// use fy_refine_core::subset::exact::{CompositeKind, LeafTrace, TraceByKind};
///
/// struct FakeTrace;
/// unsafe impl HasNot for FakeTrace { type Not = Self; }
///
/// impl TraceByKind<CompositeKind> for FakeTrace {
///     type Trace = LeafTrace;
/// }
/// ```
pub trait TraceByKind<Kind: PredKind>: HasNot + sealed::TraceByKindSealed<Kind> {
    /// Pure-tag execution trace when the predicate holds (always `Copy`, lifetime-free, and carrying compile-time [`TraceBranchState`]).
    type Trace: TraceBranchState;
}

/// Convenience alias extracting the canonical execution trace type when predicate `P` holds.
pub type TraceOf<P> = <P as TraceByKind<<P as HasPredKind>::Kind>>::Trace;

/// Summary trait for predicates with a unique execution trace type, automatically implemented for all predicates satisfying [`HasPredKind`] and [`TraceByKind`].
pub trait HasTrace: HasPredKind + TraceByKind<<Self as HasPredKind>::Kind> {}

impl<P: HasPredKind + TraceByKind<<P as HasPredKind>::Kind>> HasTrace for P {}

impl<P: HasNot> TraceByKind<LeafKind> for P {
    type Trace = LeafTrace;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for AndFork<F, S>
where
    F: HasTrace,
    S: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for AndFork<F, S>
where
    F: HasTrace,
    S: HasTrace,
{
    type Trace = AndTrace<TraceOf<F>, TraceOf<S>>;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for OrFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for OrFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
    type Trace = OrTrace<TraceOf<F>, AndTrace<TraceOf<Not<F>>, TraceOf<S>>>;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for XorFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for XorFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Trace =
        OrTrace<AndTrace<TraceOf<F>, TraceOf<Not<S>>>, AndTrace<TraceOf<Not<F>>, TraceOf<S>>>;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for IffFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for IffFork<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Trace =
        OrTrace<AndTrace<TraceOf<F>, TraceOf<S>>, AndTrace<TraceOf<Not<F>>, TraceOf<Not<S>>>>;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for AndPair<F, S>
where
    F: HasTrace,
    S: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for AndPair<F, S>
where
    F: HasTrace,
    S: HasTrace,
{
    type Trace = AndTrace<TraceOf<F>, TraceOf<S>>;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for OrPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for OrPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
{
    type Trace = OrTrace<TraceOf<F>, AndTrace<TraceOf<Not<F>>, TraceOf<S>>>;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for XorPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for XorPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Trace =
        OrTrace<AndTrace<TraceOf<F>, TraceOf<Not<S>>>, AndTrace<TraceOf<Not<F>>, TraceOf<S>>>;
}

impl<F, S> sealed::TraceByKindSealed<CompositeKind> for IffPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
}
impl<F, S> TraceByKind<CompositeKind> for IffPair<F, S>
where
    F: HasTrace,
    Not<F>: HasTrace,
    S: HasTrace,
    Not<S>: HasTrace,
{
    type Trace =
        OrTrace<AndTrace<TraceOf<F>, TraceOf<S>>, AndTrace<TraceOf<Not<F>>, TraceOf<Not<S>>>>;
}

impl<F, P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for Then<F, P> {}
impl<F, P: HasTrace> TraceByKind<CompositeKind> for Then<F, P> {
    type Trace = TraceOf<P>;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for ByRef<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for ByRef<P> {
    type Trace = TraceOf<P>;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for WithLeftRef<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for WithLeftRef<P> {
    type Trace = TraceOf<P>;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for WithRightRef<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for WithRightRef<P> {
    type Trace = TraceOf<P>;
}

/// Sealed match-arm trace mapping protocol: recursively synthesizes compact trace types for [`Cons`]-normalized match arm lists.
pub trait MatchArmsTrace: sealed::MatchArmsSealed {
    /// Pure-tag execution trace when this match-arm list evaluates to `true`.
    type Trace: TraceBranchState;
}

impl<F: HasTrace> MatchArmsTrace for Cons<Wild<F>, Nil> {
    type Trace = TraceOf<F>;
}

impl<V, F: HasTrace> MatchArmsTrace for Cons<On<V, F>, Nil> {
    type Trace = TraceOf<F>;
}

impl<V, F: HasTrace, Tail: MatchArmsTrace> MatchArmsTrace for Cons<On<V, F>, Tail> {
    type Trace = OrTrace<TraceOf<F>, Tail::Trace>;
}

impl<V, F: HasTrace> MatchArmsTrace for Cons<OnCheck<V, F>, Nil> {
    type Trace = TraceOf<F>;
}

impl<V, F: HasTrace, Tail: MatchArmsTrace> MatchArmsTrace for Cons<OnCheck<V, F>, Tail> {
    type Trace = OrTrace<TraceOf<F>, Tail::Trace>;
}

impl<Arms> sealed::TraceByKindSealed<CompositeKind> for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsTrace,
{
}
impl<Arms> TraceByKind<CompositeKind> for Match<Arms>
where
    Arms: NegateArms,
    Arms::Cons: MatchArmsTrace,
{
    type Trace = <Arms::Cons as MatchArmsTrace>::Trace;
}

impl<V, F: HasTrace> sealed::TraceByKindSealed<CompositeKind> for OnOnly<V, F> {}
impl<V, F: HasTrace> TraceByKind<CompositeKind> for OnOnly<V, F> {
    type Trace = TraceOf<F>;
}

impl<V, F: HasTrace> sealed::TraceByKindSealed<CompositeKind> for NotVariantOrOn<V, F> {}
impl<V, F: HasTrace> TraceByKind<CompositeKind> for NotVariantOrOn<V, F> {
    type Trace = OrTrace<LeafTrace, TraceOf<F>>;
}

impl<V, F: HasTrace> sealed::TraceByKindSealed<CompositeKind> for OnCheckOnly<V, F> {}
impl<V, F: HasTrace> TraceByKind<CompositeKind> for OnCheckOnly<V, F> {
    type Trace = TraceOf<F>;
}

impl<V, F: HasTrace> sealed::TraceByKindSealed<CompositeKind> for NotVariantOrCheck<V, F> {}
impl<V, F: HasTrace> TraceByKind<CompositeKind> for NotVariantOrCheck<V, F> {
    type Trace = OrTrace<LeafTrace, TraceOf<F>>;
}

impl<Skipped, Rest> sealed::TraceByKindSealed<CompositeKind> for MatchExcept<Skipped, Rest>
where
    Rest: NegateArms,
    Rest::Cons: MatchArmsTrace,
{
}
impl<Skipped, Rest> TraceByKind<CompositeKind> for MatchExcept<Skipped, Rest>
where
    Rest: NegateArms,
    Rest::Cons: MatchArmsTrace,
{
    type Trace = <Rest::Cons as MatchArmsTrace>::Trace;
}

impl<Skipped, Rest> sealed::TraceByKindSealed<CompositeKind> for SkippedOrMatch<Skipped, Rest>
where
    Rest: NegateArms,
    Rest::Cons: MatchArmsTrace,
{
}
impl<Skipped, Rest> TraceByKind<CompositeKind> for SkippedOrMatch<Skipped, Rest>
where
    Rest: NegateArms,
    Rest::Cons: MatchArmsTrace,
{
    type Trace = OrTrace<LeafTrace, <Rest::Cons as MatchArmsTrace>::Trace>;
}

impl<Cond, ThenFn, ElseFn> sealed::TraceByKindSealed<CompositeKind> for IfElse<Cond, ThenFn, ElseFn>
where
    Cond: HasTrace,
    Not<Cond>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
}
impl<Cond, ThenFn, ElseFn> TraceByKind<CompositeKind> for IfElse<Cond, ThenFn, ElseFn>
where
    Cond: HasTrace,
    Not<Cond>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
    type Trace = OrTrace<
        AndTrace<TraceOf<Cond>, TraceOf<ThenFn>>,
        AndTrace<TraceOf<Not<Cond>>, TraceOf<ElseFn>>,
    >;
}

impl<P, ThenFn, ElseFn> sealed::TraceByKindSealed<CompositeKind> for RefineIf<P, ThenFn, ElseFn>
where
    P: HasTrace,
    Not<P>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
}
impl<P, ThenFn, ElseFn> TraceByKind<CompositeKind> for RefineIf<P, ThenFn, ElseFn>
where
    P: HasTrace,
    Not<P>: HasTrace,
    ThenFn: HasTrace,
    ElseFn: HasTrace,
{
    type Trace =
        OrTrace<AndTrace<TraceOf<P>, TraceOf<ThenFn>>, AndTrace<TraceOf<Not<P>>, TraceOf<ElseFn>>>;
}

impl<P: HasTrace, Q: HasTrace> sealed::TraceByKindSealed<CompositeKind> for AndThen<P, Q> {}
impl<P: HasTrace, Q: HasTrace> TraceByKind<CompositeKind> for AndThen<P, Q> {
    type Trace = AndTrace<TraceOf<P>, TraceOf<Q>>;
}

impl<P, Q: HasTrace> sealed::TraceByKindSealed<CompositeKind> for AndThenHeld<P, Q> {}
impl<P, Q: HasTrace> TraceByKind<CompositeKind> for AndThenHeld<P, Q> {
    type Trace = TraceOf<Q>;
}

impl<P, Q: HasNot> sealed::TraceByKindSealed<CompositeKind> for ImpliesThenHeld<P, Q> {}
impl<P, Q: HasNot> TraceByKind<CompositeKind> for ImpliesThenHeld<P, Q> {
    type Trace = LeafTrace;
}

impl<P, Q> sealed::TraceByKindSealed<CompositeKind> for ImpliesThen<P, Q>
where
    P: HasTrace,
    Not<P>: HasTrace,
    Q: HasTrace,
{
}
impl<P, Q> TraceByKind<CompositeKind> for ImpliesThen<P, Q>
where
    P: HasTrace,
    Not<P>: HasTrace,
    Q: HasTrace,
{
    type Trace = OrTrace<TraceOf<Not<P>>, AndTrace<TraceOf<P>, TraceOf<Q>>>;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for IsSomeAnd<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for IsSomeAnd<P> {
    type Trace = TraceOf<P>;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for IsNoneOr<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for IsNoneOr<P> {
    type Trace = OrTrace<TraceOf<P>, LeafTrace>;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for IsOkAnd<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for IsOkAnd<P> {
    type Trace = TraceOf<P>;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for IsErrOr<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for IsErrOr<P> {
    type Trace = OrTrace<TraceOf<P>, LeafTrace>;
}

impl<Q: HasTrace> sealed::TraceByKindSealed<CompositeKind> for IsErrAnd<Q> {}
impl<Q: HasTrace> TraceByKind<CompositeKind> for IsErrAnd<Q> {
    type Trace = TraceOf<Q>;
}

impl<Q: HasTrace> sealed::TraceByKindSealed<CompositeKind> for IsOkOr<Q> {}
impl<Q: HasTrace> TraceByKind<CompositeKind> for IsOkOr<Q> {
    type Trace = OrTrace<LeafTrace, TraceOf<Q>>;
}
