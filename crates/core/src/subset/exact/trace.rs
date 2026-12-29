//! Exact proof execution traces ([`LeafTrace`], [`EvidenceTrace`], [`ElemWitness`], [`AndTrace`], [`OrTrace`]),
//! branch-state markers ([`NoBranch`] / [`HasBranch`]), unique zero-byte synthesis marker ([`UnitTrace`]),
//! predicate-kind dispatch ([`HasPredKind`] / [`LeafKind`] / [`CompositeKind`] / [`BoolLeaf`] / [`EvidenceLeaf`]),
//! and trace type mapping ([`TraceByKind`]).

use core::fmt;

use crate::Invariant;
use crate::func::branch::{
    AndThen, AndThenHeld, IfElse, ImpliesThen, ImpliesThenHeld, IsErr, IsErrAnd, IsErrOr, IsNone,
    IsNoneOr, IsOk, IsOkAnd, IsOkOr, IsSkippedVariant, IsSome, IsSomeAnd, IsVariant, Match,
    MatchExcept, NotSkippedVariant, NotVariant, NotVariantOrCheck, NotVariantOrOn, OnCheckOnly,
    OnOnly, RefineIf, SkippedOrMatch,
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
use crate::pure::ty::{PureClone, PureDrop};
use crate::pure::variant::{Cons, NegateArms, Nil, On, OnCheck, Wild};

use super::split::OrBranch;

pub(crate) mod sealed {
    use crate::pure::pred::HasNot;
    use crate::pure::ty::PureDrop;
    use crate::pure::variant::{Cons, Nil, On, OnCheck, Wild};

    use super::{
        AndTrace, ElemWitness, EvidenceTrace, HasBranch, LeafMode, LeafTrace, NoBranch, OrTrace,
        PredKind,
    };

    pub trait KindSealed {}
    pub trait LeafModeSealed {}
    pub trait EvidenceLeafModeSealed: super::LeafMode {
        fn wrap_evidence(evidence: Self::Evidence) -> Self::Trace;
    }

    pub trait BranchStateSealed {}
    impl BranchStateSealed for NoBranch {}
    impl BranchStateSealed for HasBranch {}

    pub trait TraceSealed {}
    impl TraceSealed for LeafTrace {}
    impl<E: PureDrop + 'static> TraceSealed for EvidenceTrace<E> {}
    impl<T> TraceSealed for ElemWitness<T> {}
    impl<F, S> TraceSealed for AndTrace<F, S> {}
    impl<F, S> TraceSealed for OrTrace<F, S> {}

    /// Internal sealed protocol for synthesizing unique zero-byte traces: hides [`Self::unit`] inside `pub(crate)`
    /// so downstream safe code cannot forge traces directly; implemented only for branchless, non-evidential 0-byte traces.
    pub trait UnitTraceSealed: TraceSealed {
        fn unit() -> Self;
    }

    impl UnitTraceSealed for LeafTrace {
        #[inline]
        fn unit() -> Self {
            Self::NEW
        }
    }

    impl UnitTraceSealed for EvidenceTrace<()> {
        #[inline]
        fn unit() -> Self {
            Self(())
        }
    }

    impl<F: UnitTraceSealed, S: UnitTraceSealed> UnitTraceSealed for AndTrace<F, S> {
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

    /// Seals [`super::TraceByKind`] to prevent external types from forging mismatched `Trace` types (e.g., claiming `UnitTrace` illegitimately).
    pub trait TraceByKindSealed<Kind: PredKind> {}

    impl<M: LeafMode, P: HasNot> TraceByKindSealed<super::LeafKind<M>> for P {}
}

/// Atomic boolean leaf-node execution trace (0 bytes, crate-sealed constructor): branchless payload-free witness that the leaf predicate held.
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

// SAFETY: `LeafTrace` is a zero-sized value type with no custom `Drop`.
unsafe impl PureDrop for LeafTrace {}

// SAFETY: `LeafTrace` is a `Copy` zero-sized value type.
unsafe impl PureClone for LeafTrace {}

/// Evidential leaf-node execution trace (transparently wraps diagnostic or witness value `E`, crate-sealed constructor):
///
/// - When `E = ()`, occupies 0 bytes and satisfies [`UnitTrace`] (can reconstruct an exact handle from a bare `Subset` at zero cost);
/// - When `E` carries runtime payload (such as a decode error or span), does not satisfy [`UnitTrace`], statically preventing fabricating evidence from a bare `Subset`.
///
/// Downstream code cannot construct `EvidenceTrace` directly to forge an evidential proof:
///
/// ```compile_fail,E0423
/// use fy_refine_core::subset::exact::EvidenceTrace;
///
/// let _ = EvidenceTrace(42_u8);
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvidenceTrace<E>(pub(crate) E);

impl<E> EvidenceTrace<E> {
    /// Wraps leaf evidence inside trusted crate-internal decision paths.
    #[inline]
    pub(crate) const fn new(evidence: E) -> Self {
        Self(evidence)
    }

    /// Borrows the underlying evidence `&E` at zero cost.
    #[must_use]
    #[inline]
    pub const fn as_evidence(&self) -> &E {
        &self.0
    }

    /// Consumes the wrapper and returns the underlying evidence `E`.
    #[must_use]
    #[inline]
    pub fn into_evidence(self) -> E {
        self.0
    }
}

// SAFETY: `EvidenceTrace<E>` holds a single `E: PureDrop` field with no extra drop side effects.
unsafe impl<E: PureDrop> PureDrop for EvidenceTrace<E> {}

// SAFETY: Cloning `EvidenceTrace<E>` delegates solely to `E: PureClone`.
unsafe impl<E: PureClone> PureClone for EvidenceTrace<E> {}

/// Existential quantifier witness trace (produced by [`IterAny<P>`] on success or [`IterAll<P>`] on failure, crate-sealed constructor):
/// records the 0-based index [`Self::index`] of the first matching element (or first counterexample) alongside its exact sub-trace [`Self::trace`].
///
/// Downstream code cannot construct `ElemWitness` directly to forge a quantifier witness:
///
/// ```compile_fail,E0423
/// use fy_refine_core::subset::exact::{ElemWitness, LeafTrace};
///
/// let _ = ElemWitness { index: 0, trace: LeafTrace };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElemWitness<T> {
    index: usize,
    trace: T,
}

impl<T> ElemWitness<T> {
    /// Wraps the first matching/failing index and sub-trace inside the crate's quantifier engine.
    #[inline]
    pub(crate) const fn new(index: usize, trace: T) -> Self {
        Self { index, trace }
    }

    /// Returns the 0-based stream index of the first hit (or first counterexample for `IterAll`).
    #[must_use]
    #[inline]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Borrows the element's exact sub-trace at zero cost.
    #[must_use]
    #[inline]
    pub const fn trace(&self) -> &T {
        &self.trace
    }

    /// Consumes the witness and returns the element's sub-trace.
    #[must_use]
    #[inline]
    pub fn into_trace(self) -> T {
        self.trace
    }

    /// Consumes the witness and splits it into `(index, trace)`.
    #[must_use]
    #[inline]
    pub fn into_parts(self) -> (usize, T) {
        (self.index, self.trace)
    }
}

// SAFETY: `usize` has no custom `Drop`, and `T: PureDrop` ensures terminating, side-effect-free destruction.
unsafe impl<T: PureDrop> PureDrop for ElemWitness<T> {}

// SAFETY: `usize` is `Copy`, and `T: PureClone` ensures terminating, faithful, side-effect-free cloning.
unsafe impl<T: PureClone> PureClone for ElemWitness<T> {}

/// Conjunctive execution trace (crate-sealed constructor): holds the first trace `F` and second trace `S` in evaluation order (remains 0 bytes when both `F` and `S` are zero-sized).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AndTrace<F, S>(pub(crate) F, pub(crate) S);

impl<F, S> AndTrace<F, S> {
    /// Borrows both conjunctive sub-traces `(&F, &S)` read-only.
    #[must_use]
    #[inline]
    pub const fn as_parts(&self) -> (&F, &S) {
        (&self.0, &self.1)
    }

    /// Consumes the conjunctive trace and splits it into `(F, S)`.
    #[must_use]
    #[inline]
    pub fn into_parts(self) -> (F, S) {
        (self.0, self.1)
    }
}

// SAFETY: Drops only `F: PureDrop` and `S: PureDrop`.
unsafe impl<F: PureDrop, S: PureDrop> PureDrop for AndTrace<F, S> {}

// SAFETY: Delegates cloning solely to `F: PureClone` and `S: PureClone`.
unsafe impl<F: PureClone, S: PureClone> PureClone for AndTrace<F, S> {}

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

    /// Inspects the taken branch by shared borrow (`OrBranch::First(&F)` or `OrBranch::Second(&S)`).
    #[must_use]
    #[inline]
    pub const fn as_branch(&self) -> OrBranch<&F, &S> {
        match &self.0 {
            OrTraceInner::First(first) => OrBranch::First(first),
            OrTraceInner::Second(second) => OrBranch::Second(second),
        }
    }

    /// Consumes the trace and splits into the taken branch (`OrBranch::First(F)` or `OrBranch::Second(S)`).
    #[must_use]
    #[inline]
    pub fn into_branch(self) -> OrBranch<F, S> {
        match self.0 {
            OrTraceInner::First(first) => OrBranch::First(first),
            OrTraceInner::Second(second) => OrBranch::Second(second),
        }
    }
}

// SAFETY: Drops only the active branch `F: PureDrop` or `S: PureDrop`.
unsafe impl<F: PureDrop, S: PureDrop> PureDrop for OrTrace<F, S> {}

// SAFETY: Delegates cloning solely to the active branch `F: PureClone` or `S: PureClone`.
unsafe impl<F: PureClone, S: PureClone> PureClone for OrTrace<F, S> {}

/// Compile-time branch-state marker indicating that a trace contains no runtime branches ([`OrTrace`]).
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

/// Sealed trace branch-state protocol: requires `PureDrop + 'static` and statically classifies whether a trace contains a runtime [`OrTrace`] branch.
pub trait TraceBranchState: PureDrop + 'static + sealed::TraceSealed {
    /// Whether this trace contains a runtime branch ([`NoBranch`] or [`HasBranch`]).
    type BranchState: BranchState;
}

impl TraceBranchState for LeafTrace {
    type BranchState = NoBranch;
}

impl<E: PureDrop + 'static> TraceBranchState for EvidenceTrace<E> {
    type BranchState = NoBranch;
}

impl<T: TraceBranchState> TraceBranchState for ElemWitness<T> {
    type BranchState = NoBranch;
}

impl<F: PureDrop + 'static, S: PureDrop + 'static> TraceBranchState for OrTrace<F, S> {
    type BranchState = HasBranch;
}

impl<F: TraceBranchState, S: TraceBranchState> TraceBranchState for AndTrace<F, S> {
    type BranchState = <F::BranchState as BranchState>::Or<S::BranchState>;
}

/// Sealed marker trait for unique zero-byte traces:
/// implemented only for traces carrying neither runtime branches nor non-unit runtime evidence ([`LeafTrace`], `EvidenceTrace<()>`, and pure [`AndTrace`] conjunctions thereof),
/// enabling zero-cost synthesis inside the crate without re-evaluating existing promises.
/// Traces carrying non-`()` evidence ([`EvidenceTrace<E>`]) or quantifier witnesses ([`ElemWitness<T>`]) do not implement this trait,
/// preventing fabrication of diagnostics or indices from a bare [`Subset`](crate::subset::Subset).
///
/// Its constructor is sealed inside the crate and inaccessible to downstream code:
///
/// ```compile_fail,E0599
/// use fy_refine_core::subset::exact::{LeafTrace, UnitTrace};
///
/// fn reject_forge_unit<T: UnitTrace>() {
///     let _ = LeafTrace::unit();
/// }
/// ```
///
/// Traces carrying non-`()` evidence or existential quantifier witnesses do not satisfy [`UnitTrace`],
/// statically preventing fabrication of evidence or indices from a bare `Subset`:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::iter::AnyElem;
/// use fy_refine_core::subset::Subset;
///
/// fn reject_forge_witness(s: &Subset<AnyElem<Gt0>, [i32]>) {
///     let _ = s.as_proof();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::pred::HasNot;
/// use fy_refine_core::subset::Subset;
/// use fy_refine_core::subset::exact::{EvidenceLeaf, LeafPred};
///
/// struct HasCode;
/// struct NoCode;
/// unsafe impl HasNot for HasCode { type Not = NoCode; }
/// unsafe impl HasNot for NoCode { type Not = HasCode; }
/// impl LeafPred for HasCode { type Mode = EvidenceLeaf<u32>; }
/// impl LeafPred for NoCode { type Mode = EvidenceLeaf<()>; }
/// unsafe impl<'a> PureFunc<&'a u8> for HasCode {
///     type Output = bool;
///     fn call(x: &'a u8) -> bool { *x != 0 }
/// }
/// unsafe impl<'a> PureFunc<&'a u8> for NoCode {
///     type Output = bool;
///     fn call(x: &'a u8) -> bool { *x == 0 }
/// }
///
/// fn reject_forge_evidence(s: Subset<HasCode, u8>) {
///     let _ = s.into_proof();
/// }
/// ```
pub trait UnitTrace: TraceBranchState<BranchState = NoBranch> + sealed::UnitTraceSealed {}

impl UnitTrace for LeafTrace {}

impl UnitTrace for EvidenceTrace<()> {}

impl<F: UnitTrace, S: UnitTrace> UnitTrace for AndTrace<F, S> {}

/// Synthesizes the unique canonical zero-byte trace at zero cost within the crate.
#[inline]
pub(crate) fn unit_trace<T: UnitTrace>() -> T {
    <T as sealed::UnitTraceSealed>::unit()
}

/// Sealed leaf-predicate decision mode protocol: statically distinguishes pure boolean leaves ([`BoolLeaf`]) from custom evidential leaves ([`EvidenceLeaf<E>`]).
pub trait LeafMode: sealed::LeafModeSealed {
    /// Evidence type carried when a leaf predicate in this mode holds (`()` for [`BoolLeaf`]).
    type Evidence: PureDrop + 'static;

    /// Corresponding trace wrapper type ([`LeafTrace`] or [`EvidenceTrace<Self::Evidence>`]).
    type Trace: TraceBranchState<BranchState = NoBranch>;
}

/// Pure boolean leaf mode: carries no runtime evidence (trace is always 0-byte [`LeafTrace`]) and delegates evaluation to [`PureFunc::call`](crate::pure::func::PureFunc::call).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoolLeaf(());

/// Evidential leaf mode: carries evidence `E: PureDrop + 'static` when satisfied (trace is [`EvidenceTrace<E>`])
/// and delegates single-pass decision to custom [`DecideLeaf::decide_leaf`](super::DecideLeaf::decide_leaf).
pub struct EvidenceLeaf<E: PureDrop + 'static>(Invariant<E>);

impl<E: PureDrop + 'static> fmt::Debug for EvidenceLeaf<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EvidenceLeaf")
    }
}

impl sealed::LeafModeSealed for BoolLeaf {}
impl LeafMode for BoolLeaf {
    type Evidence = ();
    type Trace = LeafTrace;
}

/// Sealed constraint trait for evidential leaf modes: implemented solely for [`EvidenceLeaf<E>`] to reject implementing [`DecideLeaf`](super::DecideLeaf) on [`BoolLeaf`].
pub trait EvidenceLeafMode: LeafMode + sealed::EvidenceLeafModeSealed {}

impl<E: PureDrop + 'static> sealed::LeafModeSealed for EvidenceLeaf<E> {}
impl<E: PureDrop + 'static> LeafMode for EvidenceLeaf<E> {
    type Evidence = E;
    type Trace = EvidenceTrace<E>;
}
impl<E: PureDrop + 'static> sealed::EvidenceLeafModeSealed for EvidenceLeaf<E> {
    #[inline]
    fn wrap_evidence(evidence: E) -> EvidenceTrace<E> {
        EvidenceTrace::new(evidence)
    }
}
impl<E: PureDrop + 'static> EvidenceLeafMode for EvidenceLeaf<E> {}

/// Sealed predicate-kind dispatch marker separating leaf predicates ([`LeafKind<M>`]) from concrete crate-local combinators ([`CompositeKind`]) on stable Rust.
pub trait PredKind: sealed::KindSealed {}

/// Atomic leaf-predicate kind marker (parameterized by [`LeafMode`] into `LeafKind<BoolLeaf>` vs `LeafKind<EvidenceLeaf<E>>`).
pub struct LeafKind<M: LeafMode = BoolLeaf>(Invariant<M>);

impl<M: LeafMode> fmt::Debug for LeafKind<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LeafKind")
    }
}

/// Crate-local composite-combinator kind marker (shared by all disjoint local combinator structs; cannot be claimed externally).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompositeKind(());

impl<M: LeafMode> sealed::KindSealed for LeafKind<M> {}
impl<M: LeafMode> PredKind for LeafKind<M> {}

impl sealed::KindSealed for CompositeKind {}
impl PredKind for CompositeKind {}

/// Safe opt-in protocol for custom leaf predicates: declares the decision mode [`Self::Mode`] for manually paired `unsafe impl HasNot` leaf predicates.
///
/// - One-sided pure boolean predicates implementing [`AutoNot`] (and their [`RawNot`]) receive `Mode = BoolLeaf` automatically;
/// - Manually paired pure boolean leaf predicates set `type Mode = BoolLeaf;` to integrate with all exact-proof and checked-construction entry points;
/// - Leaf predicates carrying diagnostic or witness evidence set `type Mode = EvidenceLeaf<MyEvidence>;` (or `EvidenceLeaf<()>` on the payload-free side) and implement [`DecideLeaf`](super::DecideLeaf).
pub trait LeafPred: HasNot {
    /// Decision mode of this leaf predicate ([`BoolLeaf`] or [`EvidenceLeaf<E>`]).
    type Mode: LeafMode;
}

impl<P: AutoNot> LeafPred for P {
    type Mode = BoolLeaf;
}

impl<P: AutoNot> LeafPred for RawNot<P> {
    type Mode = BoolLeaf;
}

/// Sealed predicate-kind dispatch trait (aligned with the crate's `Has*` family), providing compile-time dispatch tags for exact decisions and trace mapping.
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
    /// Sealed kind tag for this predicate ([`LeafKind<M>`] or [`CompositeKind`]).
    type Kind: PredKind;
}

impl<P: LeafPred> sealed::HasPredKindSealed for P {}

impl<P: LeafPred> HasPredKind for P {
    type Kind = LeafKind<P::Mode>;
}

macro_rules! impl_leaf_pred_kind {
    ($($Ty:ty),+ $(,)?) => {
        $(
            impl LeafPred for $Ty {
                type Mode = BoolLeaf;
            }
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
    ContainsKeyRef,
    NotContainsKeyRef,
    IterIsEmpty,
    IterIsNonEmpty,
    IsSome,
    IsNone,
    IsOk,
    IsErr,
);

impl<const N: u128> LeafPred for IsMultipleOf<N> {
    type Mode = BoolLeaf;
}
impl<const N: u128> LeafPred for NotMultipleOf<N> {
    type Mode = BoolLeaf;
}

impl<V> LeafPred for IsVariant<V> {
    type Mode = BoolLeaf;
}
impl<V> LeafPred for NotVariant<V> {
    type Mode = BoolLeaf;
}

impl<Skipped> LeafPred for IsSkippedVariant<Skipped> {
    type Mode = BoolLeaf;
}
impl<Skipped> LeafPred for NotSkippedVariant<Skipped> {
    type Mode = BoolLeaf;
}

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
    [P: HasPredKind] IterAll<P>,
    [P: HasPredKind] IterAny<P>,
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
    /// Execution and evidence trace when the predicate holds (`PureDrop + 'static` and carrying compile-time [`TraceBranchState`]).
    type Trace: TraceBranchState;
}

/// Convenience alias extracting the canonical execution trace type when predicate `P` holds.
pub type TraceOf<P> = <P as TraceByKind<<P as HasPredKind>::Kind>>::Trace;

/// Summary trait for predicates with a unique execution trace type, automatically implemented for all predicates satisfying [`HasPredKind`] and [`TraceByKind`].
pub trait HasTrace: HasPredKind + TraceByKind<<Self as HasPredKind>::Kind> {}

impl<P: HasPredKind + TraceByKind<<P as HasPredKind>::Kind>> HasTrace for P {}

impl<M: LeafMode, P: HasNot> TraceByKind<LeafKind<M>> for P {
    type Trace = M::Trace;
}

impl<P: HasPredKind> sealed::TraceByKindSealed<CompositeKind> for IterAll<P> {}
impl<P: HasPredKind> TraceByKind<CompositeKind> for IterAll<P> {
    type Trace = LeafTrace;
}

impl<P: HasTrace> sealed::TraceByKindSealed<CompositeKind> for IterAny<P> {}
impl<P: HasTrace> TraceByKind<CompositeKind> for IterAny<P> {
    type Trace = ElemWitness<TraceOf<P>>;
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
