//! Top-level lossless bidirectional exact proof handles: [`Proof<P, T, M>`] (exact success) and [`CheckErr<P, T, M>`] (exact failure).
//!
//! Both share the same underlying representation (one inner carrier `M::Inner` plus one execution/evidence trace `TraceOf<P>`) and a unified method surface:
//! - One-step conversions: `as_subset` / `into_subset`, `as_inner` / `into_inner` / `as_base`;
//! - Evidence and quantifier witness access: `as_trace` / `into_trace` / `into_inner_and_trace` / `into_subset_and_trace`,
//!   `as_evidence` / `into_evidence` / `into_inner_and_evidence` / `into_subset_and_evidence`,
//!   `as_witness` / `into_witness` / `into_inner_and_witness` / `into_subset_and_witness` / `witness_index` (all zero-`Clone`);
//! - Lossless linear branch expansion: `into_branch` (zero `Clone`) and `as_branch` (requiring `TraceOf<P>: Clone`);
//! - Explicit conjunctive dropping: `promise_into_drop_{first,second}` (zero `Clone`) and `promise_as_drop_{first,second}` (requiring `TraceOf<P>: Clone`).

use core::error::Error;
use core::fmt;

use crate::pure::pred::PredOnView;
use crate::pure::ty::{HasBase, PureClone, PureDrop};
use crate::pure::view::HasView;
use crate::subset::Subset;

use super::and_split::{AndFirstSplit, AndSplit};
use super::mode::{Mut, OwnershipMode, Ref, Val, WrapSubset};
use super::split::{BranchSplit, BranchWrap};
use super::trace::{ElemWitness, EvidenceTrace, HasTrace, OrTraceInner, TraceBranchState, TraceOf};

/// Exact positive proof handle (produced by [`Subset::try_prove_val`] / [`Subset::try_prove_ref`] / [`Subset::try_prove_mut`] or `promise_*_try_add_*_proof`):
/// stores a single inner carrier `M::Inner` (defaulting to by-value [`Val`]) alongside the complete execution trace [`TraceOf<P>`] witnessing that predicate `P` held.
///
/// This is an intermediate handle for losslessly inspecting positive branches (similar to `HashMap::entry`),
/// converting to [`Subset<P, T>`] at zero cost via [`Self::into_subset`] or `From`;
/// it exposes no public constructor and deliberately does not implement [`core::error::Error`]:
///
/// ```compile_fail,E0277
/// use core::error::Error;
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::subset::exact::Proof;
///
/// fn require_error<E: Error>() {}
/// require_error::<Proof<Gt0, i32>>();
/// ```
///
/// Calling conjunctive drop `promise_into_drop_second` on an atomic leaf predicate fails at compile time:
///
/// ```compile_fail,E0599
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::subset::Subset;
///
/// fn reject_leaf_drop_second(x: i32) {
///     if let Ok(ok) = Subset::<Gt0, i32>::try_prove_val(x) {
///         let _ = ok.promise_into_drop_second();
///     }
/// }
/// ```
///
/// Calling `into_branch` on a branchless predicate fails at compile time:
///
/// ```compile_fail,E0599
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::subset::Subset;
///
/// fn reject_leaf_into_branch(x: i32) {
///     if let Ok(ok) = Subset::<Gt0, i32>::try_prove_val(x) {
///         let _ = ok.into_branch();
///     }
/// }
/// ```
///
/// Cloning in by-value [`Val`] mode is guarded by [`PureClone`]:
///
/// ```compile_fail,E0599
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::wire::single::Always;
/// use fy_refine_core::pure::view::HasView;
/// use fy_refine_core::subset::Subset;
///
/// #[derive(Clone)]
/// struct ImpureClone(u8);
/// unsafe impl HasView for ImpureClone {
///     type View = Self;
///     fn view(&self) -> &Self { self }
/// }
///
/// fn reject_impure_clone_proof(x: ImpureClone) {
///     if let Ok(ok) = Subset::<Always<True>, ImpureClone>::try_prove_val(x) {
///         let _ = ok.clone();
///     }
/// }
/// ```
#[must_use = "precision proof handle; call `.into_subset()`, `.into_branch()`, or `.into_inner()`"]
pub struct Proof<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T> = Val> {
    trace: TraceOf<P>,
    inner: M::Inner,
}

impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> Proof<P, T, M> {
    /// Constructs a proof handle without runtime checks after exact verification (for trusted crate-internal callers only).
    #[inline]
    pub(crate) const unsafe fn from_parts_unchecked(trace: TraceOf<P>, inner: M::Inner) -> Self {
        Self { trace, inner }
    }

    /// Returns the static type name of the established predicate `P` (for diagnostics).
    #[must_use]
    #[inline]
    pub fn pred_name(&self) -> &'static str {
        core::any::type_name::<P>()
    }

    /// Borrows the immediate inner carrier `&T` read-only (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn as_inner(&self) -> &T {
        M::borrow_inner(&self.inner)
    }

    /// Consumes the proof handle and losslessly returns the inner carrier `M::Inner` (`T`, `&'a T`, or `&'a mut T`).
    #[must_use]
    #[inline]
    pub fn into_inner(self) -> M::Inner {
        self.inner
    }

    /// Borrows the underlying execution and evidence trace `&TraceOf<P>` at zero cost.
    #[must_use]
    #[inline]
    pub const fn as_trace(&self) -> &TraceOf<P> {
        &self.trace
    }

    /// Consumes the proof handle and returns the underlying execution/evidence trace `TraceOf<P>` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_trace(self) -> TraceOf<P> {
        self.trace
    }

    /// Consumes the proof handle and returns both the inner carrier and trace `(M::Inner, TraceOf<P>)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_inner_and_trace(self) -> (M::Inner, TraceOf<P>) {
        (self.inner, self.trace)
    }

    /// Strips all outer [`Subset`] layers in one step and borrows the root carrier `&T::Base` (requires `T: HasBase`).
    #[must_use]
    #[inline]
    pub fn as_base(&self) -> &T::Base
    where
        T: HasBase,
    {
        M::borrow_inner(&self.inner).as_base()
    }

    /// Borrows the full refinement subset `&Subset<P, T>` at zero cost (dropping trace details while retaining predicate promise `P`).
    ///
    /// Note: the returned borrow lifetime is tied to `&self` (reborrowing even when `M = Ref<'a>` or `M = Mut<'a>`);
    /// to preserve the full original lifetime `'a` (or obtain `&'a mut Subset<P, T>`), consume via [`Self::into_subset`].
    #[must_use]
    #[inline]
    pub fn as_subset(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        // SAFETY: `self` witnesses that `M::borrow_inner(&self.inner).view()` satisfies `P`.
        unsafe { Subset::from_ref_unchecked(M::borrow_inner(&self.inner)) }
    }

    /// Consumes the proof handle at zero cost and converts it to the mode-appropriate full refinement subset (`Subset<P, T>`, `&'a Subset<P, T>`, or `&'a mut Subset<P, T>`).
    #[must_use]
    #[inline]
    pub fn into_subset(self) -> M::Subset
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        // SAFETY: `self` witnesses that `M::borrow_inner(&self.inner).view()` satisfies `P`.
        unsafe { M::wrap_subset(self.inner) }
    }

    /// Consumes the proof handle at zero cost and returns both the full refinement subset and trace `(M::Subset, TraceOf<P>)` (zero `Clone`).
    ///
    /// When a composite conjunction (such as a multi-way `AndFork`) carries non-`Clone` positive evidence, this keeps
    /// both the refined `Subset<P, T>` and ownership of every sub-evidence in one step.
    #[must_use]
    #[inline]
    pub fn into_subset_and_trace(self) -> (M::Subset, TraceOf<P>)
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        // SAFETY: `self` witnesses that `M::borrow_inner(&self.inner).view()` satisfies `P`.
        let subset = unsafe { M::wrap_subset(self.inner) };
        (subset, self.trace)
    }

    /// Losslessly expands the next runtime branch by shared borrow without consuming `self` (automatically drilling in linear evaluation order through `AndFork` / `AndPair` / `AndThen` / `Then` / `ByRef` / `Match` / `MatchExcept` / `OnOnly` / `OnCheckOnly`, etc.).
    ///
    /// Note: the expanded sub-proof uses `Ref<'_>` tied to `&self` (a temporary shared reborrow when `M = Mut<'a>`),
    /// and requires only standard [`Clone`] on the trace (not `PureClone`); for non-`Clone` evidence, use the zero-clone [`Self::into_branch`]:
    ///
    /// ```compile_fail,E0277
    /// use fy_refine_core::func::cmp::Gt0;
    /// use fy_refine_core::func::logic::OrFork;
    /// use fy_refine_core::pure::func::PureFunc;
    /// use fy_refine_core::pure::pred::HasNot;
    /// use fy_refine_core::pure::ty::PureDrop;
    /// use fy_refine_core::subset::Subset;
    /// use fy_refine_core::subset::exact::{DecideLeaf, EvidenceLeaf, LeafPred, flip_evidence};
    ///
    /// struct NonCloneEv(u8);
    /// unsafe impl PureDrop for NonCloneEv {}
    ///
    /// struct EvOk;
    /// struct EvErr;
    /// unsafe impl HasNot for EvOk { type Not = EvErr; }
    /// unsafe impl HasNot for EvErr { type Not = EvOk; }
    /// impl LeafPred for EvOk { type Mode = EvidenceLeaf<NonCloneEv>; }
    /// impl LeafPred for EvErr { type Mode = EvidenceLeaf<()>; }
    /// unsafe impl<'a> PureFunc<&'a i32> for EvOk {
    ///     type Output = bool;
    ///     fn call(x: &'a i32) -> bool { *x > 0 }
    /// }
    /// unsafe impl<'a> PureFunc<&'a i32> for EvErr {
    ///     type Output = bool;
    ///     fn call(x: &'a i32) -> bool { *x <= 0 }
    /// }
    /// unsafe impl<'a> DecideLeaf<&'a i32> for EvOk {
    ///     fn decide_leaf(x: &'a i32) -> Result<NonCloneEv, ()> {
    ///         if *x > 0 { Ok(NonCloneEv(1)) } else { Err(()) }
    ///     }
    /// }
    /// unsafe impl<'a> DecideLeaf<&'a i32> for EvErr {
    ///     fn decide_leaf(x: &'a i32) -> Result<(), NonCloneEv> {
    ///         flip_evidence(EvOk::decide_leaf(x))
    ///     }
    /// }
    ///
    /// fn reject_as_branch_non_clone(x: i32) {
    ///     if let Ok(p) = Subset::<OrFork<EvOk, Gt0>, i32>::try_prove_val(x) {
    ///         let _ = p.as_branch();
    ///     }
    /// }
    /// ```
    #[allow(clippy::type_complexity)]
    #[must_use]
    #[inline]
    pub fn as_branch(
        &self,
    ) -> <P::Wrap as BranchWrap>::Enum<
        Proof<P::FirstPred, T, Ref<'_>>,
        Proof<P::SecondPred, T, Ref<'_>>,
    >
    where
        P: BranchSplit,
        TraceOf<P>: Clone,
    {
        let target = M::borrow_inner(&self.inner);
        match P::split_trace(self.trace.clone()).into_inner() {
            OrTraceInner::First(ft) => {
                // SAFETY: `self.trace` witnesses that branch 1 held and `ft` is its exact sub-trace.
                P::Wrap::wrap_first(unsafe { Proof::from_parts_unchecked(ft, target) })
            }
            OrTraceInner::Second(st) => {
                // SAFETY: `self.trace` witnesses that branch 2 held and `st` is its exact sub-trace.
                P::Wrap::wrap_second(unsafe { Proof::from_parts_unchecked(st, target) })
            }
        }
    }

    /// Consumes `self` and losslessly expands the next runtime branch while preserving ownership mode `M` (zero `Clone`, automatically drilling in linear evaluation order through `AndFork` / `AndPair` / `AndThen` / `Then` / `ByRef`, etc.).
    #[allow(clippy::type_complexity)]
    #[must_use]
    #[inline]
    pub fn into_branch(
        self,
    ) -> <P::Wrap as BranchWrap>::Enum<Proof<P::FirstPred, T, M>, Proof<P::SecondPred, T, M>>
    where
        P: BranchSplit,
    {
        match P::split_trace(self.trace).into_inner() {
            OrTraceInner::First(ft) => {
                // SAFETY: `self.trace` witnesses that branch 1 held and `ft` is its exact sub-trace.
                P::Wrap::wrap_first(unsafe { Proof::from_parts_unchecked(ft, self.inner) })
            }
            OrTraceInner::Second(st) => {
                // SAFETY: `self.trace` witnesses that branch 2 held and `st` is its exact sub-trace.
                P::Wrap::wrap_second(unsafe { Proof::from_parts_unchecked(st, self.inner) })
            }
        }
    }

    /// Drops the first conjunctive promise by shared borrow without consuming `self` (requiring `TraceOf<P>: Clone`), retaining the proof for the second promise (automatically drilling through outer `Then` / `ByRef` / `OnOnly`, etc.).
    #[inline]
    pub fn promise_as_drop_first(&self) -> Proof<P::SecondPred, T, Ref<'_>>
    where
        P: AndSplit,
        TraceOf<P>: Clone,
    {
        let (_, st) = P::split_trace(self.trace.clone());
        // SAFETY: Conjunction entails the second component and `st` is its exact sub-trace.
        unsafe { Proof::from_parts_unchecked(st, M::borrow_inner(&self.inner)) }
    }

    /// Consumes `self` and drops the first conjunctive promise, retaining the proof for the second promise in ownership mode `M` (zero `Clone`).
    #[inline]
    pub fn promise_into_drop_first(self) -> Proof<P::SecondPred, T, M>
    where
        P: AndSplit,
    {
        let (_, st) = P::split_trace(self.trace);
        // SAFETY: Conjunction entails the second component and `st` is its exact sub-trace.
        unsafe { Proof::from_parts_unchecked(st, self.inner) }
    }

    /// Drops the second conjunctive promise by shared borrow without consuming `self` (requiring `TraceOf<P>: Clone`), retaining the proof for the first promise (supports [`AndFork`](crate::func::logic::AndFork) / [`AndPair`](crate::func::logic::AndPair) / [`AndThen`](crate::func::branch::AndThen) and drills through outer `Then` / `ByRef` / `OnOnly`, etc.).
    ///
    /// **Note**: On intermediate [`Proof<AndThenHeld<P, Q>, T, M>`], because the trace tracks only the consequent `Q`, this drills into `Q` to yield
    /// `Proof<AndThenHeld<P, Q::FirstPred>, T, Ref<'_>>`; to recover the premise subset `&Subset<P, T>` directly, call [`Self::promise_as_premise_subset`].
    #[inline]
    pub fn promise_as_drop_second(&self) -> Proof<P::FirstPred, T, Ref<'_>>
    where
        P: AndFirstSplit,
        TraceOf<P>: Clone,
    {
        let ft = P::split_first_trace(self.trace.clone());
        // SAFETY: Conjunction entails the first component and `ft` is its exact sub-trace.
        unsafe { Proof::from_parts_unchecked(ft, M::borrow_inner(&self.inner)) }
    }

    /// Consumes `self` and drops the second conjunctive promise, retaining the proof for the first promise in ownership mode `M` (zero `Clone`, supports dependent conjunctions such as [`AndThen`](crate::func::branch::AndThen)).
    ///
    /// **Note**: On intermediate [`Proof<AndThenHeld<P, Q>, T, M>`], this drills into consequent `Q`; to recover the premise subset directly, call [`Self::promise_into_premise_subset`].
    #[inline]
    pub fn promise_into_drop_second(self) -> Proof<P::FirstPred, T, M>
    where
        P: AndFirstSplit,
    {
        let ft = P::split_first_trace(self.trace);
        // SAFETY: Conjunction entails the first component and `ft` is its exact sub-trace.
        unsafe { Proof::from_parts_unchecked(ft, self.inner) }
    }
}

impl<E, P, T, M> Proof<P, T, M>
where
    E: PureDrop + 'static,
    P: HasTrace<Trace = EvidenceTrace<E>>,
    T: ?Sized + HasView,
    M: OwnershipMode<T>,
{
    /// Borrows the leaf evidence `&E` at zero cost (automatically drilling through `Then` / `ByRef` / `OnOnly`, zero `Clone`).
    #[must_use]
    #[inline]
    pub const fn as_evidence(&self) -> &E {
        self.trace.as_evidence()
    }

    /// Consumes the proof handle and returns the leaf evidence `E` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_evidence(self) -> E {
        self.trace.into_evidence()
    }

    /// Consumes the proof handle and returns both the inner carrier and leaf evidence `(M::Inner, E)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_inner_and_evidence(self) -> (M::Inner, E) {
        (self.inner, self.trace.into_evidence())
    }

    /// Consumes the proof handle at zero cost and returns both the full refinement subset and leaf evidence `(M::Subset, E)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_subset_and_evidence(self) -> (M::Subset, E)
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        // SAFETY: `self` witnesses that `M::borrow_inner(&self.inner).view()` satisfies `P`.
        let subset = unsafe { M::wrap_subset(self.inner) };
        (subset, self.trace.into_evidence())
    }
}

impl<Inner, P, T, M> Proof<P, T, M>
where
    Inner: TraceBranchState,
    P: HasTrace<Trace = ElemWitness<Inner>>,
    T: ?Sized + HasView,
    M: OwnershipMode<T>,
{
    /// Borrows the existential quantifier witness [`ElemWitness<Inner>`] at zero cost (drilling through `AllBytes` / `AnyByte` / `AllElems` / `AnyElem` / `Then`, zero `Clone`).
    #[must_use]
    #[inline]
    pub const fn as_witness(&self) -> &ElemWitness<Inner> {
        &self.trace
    }

    /// Returns the 0-based index of the first matching element (or first failing counterexample for universal quantifiers).
    #[must_use]
    #[inline]
    pub const fn witness_index(&self) -> usize {
        self.trace.index()
    }

    /// Consumes the proof handle and returns the quantifier witness [`ElemWitness<Inner>`] (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_witness(self) -> ElemWitness<Inner> {
        self.trace
    }

    /// Consumes the proof handle and returns both the inner carrier and quantifier witness `(M::Inner, ElemWitness<Inner>)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_inner_and_witness(self) -> (M::Inner, ElemWitness<Inner>) {
        (self.inner, self.trace)
    }

    /// Consumes the proof handle at zero cost and returns both the full refinement subset and quantifier witness `(M::Subset, ElemWitness<Inner>)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_subset_and_witness(self) -> (M::Subset, ElemWitness<Inner>)
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        // SAFETY: `self` witnesses that `M::borrow_inner(&self.inner).view()` satisfies `P`.
        let subset = unsafe { M::wrap_subset(self.inner) };
        (subset, self.trace)
    }
}

impl<P, Q, T, M> Proof<crate::func::branch::AndThenHeld<P, Q>, T, M>
where
    T: ?Sized + HasView,
    crate::func::branch::AndThenHeld<P, Q>: HasTrace,
    M: OwnershipMode<T>,
{
    /// Recovers the premise subset `&Subset<P, T>` directly by shared borrow from an intermediate dependent conjunction [`AndThenHeld<P, Q>`](crate::func::branch::AndThenHeld)
    /// (safe zero-cost weakening even when premise `P` contains branches).
    #[must_use]
    #[inline]
    pub fn promise_as_premise_subset(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        // SAFETY: `Proof<AndThenHeld<P, Q>, T, M>` statically witnesses that premise `P` holds on `T::View`.
        unsafe { Subset::from_ref_unchecked(self.as_inner()) }
    }

    /// Consumes `self` and directly recovers the premise subset `M::Subset` from an intermediate dependent conjunction [`AndThenHeld<P, Q>`](crate::func::branch::AndThenHeld)
    /// (`Subset<P, T>`, `&'a Subset<P, T>`, or `&'a mut Subset<P, T>`; valid even when premise `P` contains branches).
    #[must_use]
    #[inline]
    pub fn promise_into_premise_subset(self) -> M::Subset
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        // SAFETY: `Proof<AndThenHeld<P, Q>, T, M>` statically witnesses that premise `P` holds on `T::View`.
        unsafe { M::wrap_subset(self.into_inner()) }
    }
}

impl<P: HasTrace, T: HasView + PureClone> Clone for Proof<P, T, Val>
where
    TraceOf<P>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self {
            trace: self.trace.clone(),
            inner: self.inner.clone(),
        }
    }
}

impl<P: HasTrace, T: HasView + PureClone + Copy> Copy for Proof<P, T, Val> where TraceOf<P>: Copy {}

impl<'a, P: HasTrace, T: ?Sized + HasView + 'a> Clone for Proof<P, T, Ref<'a>>
where
    TraceOf<P>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self {
            trace: self.trace.clone(),
            inner: self.inner,
        }
    }
}

impl<'a, P: HasTrace, T: ?Sized + HasView + 'a> Copy for Proof<P, T, Ref<'a>> where TraceOf<P>: Copy {}

#[allow(clippy::missing_fields_in_debug)]
impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> fmt::Debug for Proof<P, T, M>
where
    M::Inner: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Proof")
            .field("pred", &core::any::type_name::<P>())
            .field("inner", &self.inner)
            .finish()
    }
}

/// Exact error proof handle: transparently wraps [`Proof<P, T, M>`] for the negated predicate (`P = Not<OrigP>`),
/// implementing [`fmt::Display`] without requiring `T: Debug` and `no_std`-native [`core::error::Error`] for `?` error propagation.
#[repr(transparent)]
pub struct CheckErr<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T> = Val>(Proof<P, T, M>);

impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> CheckErr<P, T, M> {
    /// Constructs an error proof handle without runtime checks after exact verification (for trusted crate-internal callers only).
    #[inline]
    pub(crate) const unsafe fn from_parts_unchecked(trace: TraceOf<P>, inner: M::Inner) -> Self {
        // SAFETY: Caller guarantees `inner.view()` satisfies negated predicate `P` and `trace` is valid.
        Self(unsafe { Proof::from_parts_unchecked(trace, inner) })
    }

    /// Borrows the underlying [`Proof<P, T, M>`] at zero cost.
    #[must_use]
    #[inline]
    pub const fn as_proof(&self) -> &Proof<P, T, M> {
        &self.0
    }

    /// Strips the error wrapper at zero cost and returns the underlying [`Proof<P, T, M>`].
    #[inline]
    pub fn into_proof(self) -> Proof<P, T, M> {
        self.0
    }

    /// Returns the static type name of the satisfied negated predicate `P`.
    #[must_use]
    #[inline]
    pub fn pred_name(&self) -> &'static str {
        self.0.pred_name()
    }

    /// Borrows the immediate inner carrier `&T` read-only (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn as_inner(&self) -> &T {
        self.0.as_inner()
    }

    /// Consumes the error handle and losslessly returns the inner carrier `M::Inner` (`T`, `&'a T`, or `&'a mut T`).
    #[must_use]
    #[inline]
    pub fn into_inner(self) -> M::Inner {
        self.0.into_inner()
    }

    /// Borrows the underlying execution and evidence trace `&TraceOf<P>` at zero cost.
    #[must_use]
    #[inline]
    pub const fn as_trace(&self) -> &TraceOf<P> {
        self.0.as_trace()
    }

    /// Consumes the error handle and returns the underlying execution/evidence trace `TraceOf<P>` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_trace(self) -> TraceOf<P> {
        self.0.into_trace()
    }

    /// Consumes the error handle and returns both the inner carrier and trace `(M::Inner, TraceOf<P>)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_inner_and_trace(self) -> (M::Inner, TraceOf<P>) {
        self.0.into_inner_and_trace()
    }

    /// Strips all outer [`Subset`] layers in one step and borrows the root carrier `&T::Base` (requires `T: HasBase`).
    #[must_use]
    #[inline]
    pub fn as_base(&self) -> &T::Base
    where
        T: HasBase,
    {
        self.0.as_base()
    }

    /// Borrows the full negated refinement subset `&Subset<P, T>` at zero cost.
    #[must_use]
    #[inline]
    pub fn as_subset(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        self.0.as_subset()
    }

    /// Consumes the error handle at zero cost and converts it to the full negated refinement subset (`Subset<P, T>`, `&'a Subset<P, T>`, or `&'a mut Subset<P, T>`).
    #[must_use]
    #[inline]
    pub fn into_subset(self) -> M::Subset
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        self.0.into_subset()
    }

    /// Consumes the error handle at zero cost and returns both the full negated refinement subset and trace `(M::Subset, TraceOf<P>)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_subset_and_trace(self) -> (M::Subset, TraceOf<P>)
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        self.0.into_subset_and_trace()
    }

    /// Losslessly expands the next runtime error branch by shared borrow without consuming `self` (requiring `TraceOf<P>: Clone`, automatically drilling in linear evaluation order through `AndFork` / `AndPair` / `AndThen` / `Then` / `ByRef`, etc.).
    #[allow(clippy::type_complexity)]
    #[must_use]
    #[inline]
    pub fn as_branch(
        &self,
    ) -> <P::Wrap as BranchWrap>::Enum<
        CheckErr<P::FirstPred, T, Ref<'_>>,
        CheckErr<P::SecondPred, T, Ref<'_>>,
    >
    where
        P: BranchSplit,
        TraceOf<P>: Clone,
    {
        let target = M::borrow_inner(&self.0.inner);
        match P::split_trace(self.0.trace.clone()).into_inner() {
            OrTraceInner::First(ft) => {
                // SAFETY: `self.0.trace` witnesses that branch 1 held.
                P::Wrap::wrap_first(unsafe { CheckErr::from_parts_unchecked(ft, target) })
            }
            OrTraceInner::Second(st) => {
                // SAFETY: `self.0.trace` witnesses that branch 2 held.
                P::Wrap::wrap_second(unsafe { CheckErr::from_parts_unchecked(st, target) })
            }
        }
    }

    /// Consumes `self` and losslessly expands the next runtime error branch while preserving ownership mode `M` (zero `Clone`, automatically drilling in linear evaluation order through `AndFork` / `AndPair` / `AndThen` / `Then` / `ByRef`, etc.).
    #[allow(clippy::type_complexity)]
    #[must_use]
    #[inline]
    pub fn into_branch(
        self,
    ) -> <P::Wrap as BranchWrap>::Enum<CheckErr<P::FirstPred, T, M>, CheckErr<P::SecondPred, T, M>>
    where
        P: BranchSplit,
    {
        match P::split_trace(self.0.trace).into_inner() {
            OrTraceInner::First(ft) => {
                // SAFETY: `self.0.trace` witnesses that branch 1 held.
                P::Wrap::wrap_first(unsafe { CheckErr::from_parts_unchecked(ft, self.0.inner) })
            }
            OrTraceInner::Second(st) => {
                // SAFETY: `self.0.trace` witnesses that branch 2 held.
                P::Wrap::wrap_second(unsafe { CheckErr::from_parts_unchecked(st, self.0.inner) })
            }
        }
    }

    /// Drops the first conjunctive promise by shared borrow without consuming `self` (requiring `TraceOf<P>: Clone`), retaining the error proof for the second promise.
    #[must_use]
    #[inline]
    pub fn promise_as_drop_first(&self) -> CheckErr<P::SecondPred, T, Ref<'_>>
    where
        P: AndSplit,
        TraceOf<P>: Clone,
    {
        CheckErr(self.0.promise_as_drop_first())
    }

    /// Consumes `self` and drops the first conjunctive promise, retaining the error proof for the second promise in ownership mode `M` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn promise_into_drop_first(self) -> CheckErr<P::SecondPred, T, M>
    where
        P: AndSplit,
    {
        CheckErr(self.0.promise_into_drop_first())
    }

    /// Drops the second conjunctive promise by shared borrow without consuming `self` (requiring `TraceOf<P>: Clone`), retaining the error proof for the first promise (supports dependent conjunctions such as [`AndThen`](crate::func::branch::AndThen)).
    #[must_use]
    #[inline]
    pub fn promise_as_drop_second(&self) -> CheckErr<P::FirstPred, T, Ref<'_>>
    where
        P: AndFirstSplit,
        TraceOf<P>: Clone,
    {
        CheckErr(self.0.promise_as_drop_second())
    }

    /// Consumes `self` and drops the second conjunctive promise, retaining the error proof for the first promise in ownership mode `M` (zero `Clone`, supports dependent conjunctions such as [`AndThen`](crate::func::branch::AndThen)).
    #[must_use]
    #[inline]
    pub fn promise_into_drop_second(self) -> CheckErr<P::FirstPred, T, M>
    where
        P: AndFirstSplit,
    {
        CheckErr(self.0.promise_into_drop_second())
    }
}

impl<E, P, T, M> CheckErr<P, T, M>
where
    E: PureDrop + 'static,
    P: HasTrace<Trace = EvidenceTrace<E>>,
    T: ?Sized + HasView,
    M: OwnershipMode<T>,
{
    /// Borrows the diagnostic evidence `&E` of the failing leaf at zero cost (drilling through `Then` / `ByRef` / `OnOnly`, zero `Clone`).
    #[must_use]
    #[inline]
    pub const fn as_evidence(&self) -> &E {
        self.0.as_evidence()
    }

    /// Consumes the error handle and returns the diagnostic evidence `E` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_evidence(self) -> E {
        self.0.into_evidence()
    }

    /// Consumes the error handle and returns both the inner carrier and diagnostic evidence `(M::Inner, E)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_inner_and_evidence(self) -> (M::Inner, E) {
        self.0.into_inner_and_evidence()
    }

    /// Consumes the error handle at zero cost and returns both the full negated refinement subset and diagnostic evidence `(M::Subset, E)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_subset_and_evidence(self) -> (M::Subset, E)
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        self.0.into_subset_and_evidence()
    }
}

impl<Inner, P, T, M> CheckErr<P, T, M>
where
    Inner: TraceBranchState,
    P: HasTrace<Trace = ElemWitness<Inner>>,
    T: ?Sized + HasView,
    M: OwnershipMode<T>,
{
    /// Borrows the universal-quantifier counterexample witness [`ElemWitness<Inner>`] at zero cost (drilling through `AllBytes` / `AllElems` / `AllChars` / `Then`, zero `Clone`).
    #[must_use]
    #[inline]
    pub const fn as_witness(&self) -> &ElemWitness<Inner> {
        self.0.as_witness()
    }

    /// Returns the 0-based index of the first failing counterexample in the iterator stream.
    #[must_use]
    #[inline]
    pub const fn witness_index(&self) -> usize {
        self.0.witness_index()
    }

    /// Consumes the error handle and returns the counterexample witness [`ElemWitness<Inner>`] (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_witness(self) -> ElemWitness<Inner> {
        self.0.into_witness()
    }

    /// Consumes the error handle and returns both the inner carrier and counterexample witness `(M::Inner, ElemWitness<Inner>)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_inner_and_witness(self) -> (M::Inner, ElemWitness<Inner>) {
        self.0.into_inner_and_witness()
    }

    /// Consumes the error handle at zero cost and returns both the full negated refinement subset and counterexample witness `(M::Subset, ElemWitness<Inner>)` (zero `Clone`).
    #[must_use]
    #[inline]
    pub fn into_subset_and_witness(self) -> (M::Subset, ElemWitness<Inner>)
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        self.0.into_subset_and_witness()
    }
}

impl<P, Q, T, M> CheckErr<crate::func::branch::AndThenHeld<P, Q>, T, M>
where
    T: ?Sized + HasView,
    crate::func::branch::AndThenHeld<P, Q>: HasTrace,
    M: OwnershipMode<T>,
{
    /// Recovers the premise subset `&Subset<P, T>` directly by shared borrow from a failing intermediate dependent conjunction [`AndThenHeld<P, Q>`](crate::func::branch::AndThenHeld)
    /// (safe zero-cost weakening even when premise `P` contains branches).
    #[must_use]
    #[inline]
    pub fn promise_as_premise_subset(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        self.0.promise_as_premise_subset()
    }

    /// Consumes `self` and directly recovers the premise subset `M::Subset` from a failing intermediate dependent conjunction [`AndThenHeld<P, Q>`](crate::func::branch::AndThenHeld)
    /// (`Subset<P, T>`, `&'a Subset<P, T>`, or `&'a mut Subset<P, T>`; valid even when premise `P` contains branches).
    #[must_use]
    #[inline]
    pub fn promise_into_premise_subset(self) -> M::Subset
    where
        P: PredOnView<T>,
        M: WrapSubset<P, T>,
    {
        self.0.promise_into_premise_subset()
    }
}

impl<P: HasTrace, T: HasView + PureClone> Clone for CheckErr<P, T, Val>
where
    TraceOf<P>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<P: HasTrace, T: HasView + PureClone + Copy> Copy for CheckErr<P, T, Val> where TraceOf<P>: Copy {}

impl<'a, P: HasTrace, T: ?Sized + HasView + 'a> Clone for CheckErr<P, T, Ref<'a>>
where
    TraceOf<P>: Clone,
{
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<'a, P: HasTrace, T: ?Sized + HasView + 'a> Copy for CheckErr<P, T, Ref<'a>> where
    TraceOf<P>: Copy
{
}

impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> fmt::Debug for CheckErr<P, T, M>
where
    M::Inner: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CheckErr")
            .field("pred", &core::any::type_name::<P>())
            .field("inner", &self.0.inner)
            .finish()
    }
}

impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> fmt::Display for CheckErr<P, T, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "refinement check failed (negated predicate satisfied: {})",
            core::any::type_name::<P>()
        )
    }
}

impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> Error for CheckErr<P, T, M> where
    M::Inner: fmt::Debug
{
}

impl<P: PredOnView<T> + HasTrace, T: HasView> From<Proof<P, T, Val>> for Subset<P, T> {
    #[inline]
    fn from(proof: Proof<P, T, Val>) -> Self {
        proof.into_subset()
    }
}

impl<'a, P: PredOnView<T> + HasTrace, T: ?Sized + HasView + 'a> From<Proof<P, T, Ref<'a>>>
    for &'a Subset<P, T>
{
    #[inline]
    fn from(proof: Proof<P, T, Ref<'a>>) -> Self {
        proof.into_subset()
    }
}

impl<'a, P: PredOnView<T> + HasTrace, T: ?Sized + HasView + 'a> From<Proof<P, T, Mut<'a>>>
    for &'a mut Subset<P, T>
{
    #[inline]
    fn from(proof: Proof<P, T, Mut<'a>>) -> Self {
        proof.into_subset()
    }
}

impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> From<CheckErr<P, T, M>>
    for Proof<P, T, M>
{
    #[inline]
    fn from(err: CheckErr<P, T, M>) -> Self {
        err.into_proof()
    }
}

impl<P: PredOnView<T> + HasTrace, T: HasView> From<CheckErr<P, T, Val>> for Subset<P, T> {
    #[inline]
    fn from(err: CheckErr<P, T, Val>) -> Self {
        err.into_subset()
    }
}

impl<'a, P: PredOnView<T> + HasTrace, T: ?Sized + HasView + 'a> From<CheckErr<P, T, Ref<'a>>>
    for &'a Subset<P, T>
{
    #[inline]
    fn from(err: CheckErr<P, T, Ref<'a>>) -> Self {
        err.into_subset()
    }
}

impl<'a, P: PredOnView<T> + HasTrace, T: ?Sized + HasView + 'a> From<CheckErr<P, T, Mut<'a>>>
    for &'a mut Subset<P, T>
{
    #[inline]
    fn from(err: CheckErr<P, T, Mut<'a>>) -> Self {
        err.into_subset()
    }
}

// SAFETY: `TraceOf<P>: TraceBranchState` guarantees `PureDrop` on the trace, so dropping only drops `TraceOf<P>` and `M::Inner: PureDrop`.
unsafe impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> PureDrop for Proof<P, T, M> where
    M::Inner: PureDrop
{
}

// SAFETY: `CheckErr` is a transparent newtype around `Proof`, so dropping only drops the inner `Proof` (`TraceOf<P>: PureDrop` and `M::Inner: PureDrop`).
unsafe impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> PureDrop for CheckErr<P, T, M> where
    M::Inner: PureDrop
{
}

// SAFETY: `Proof::clone` (by value) delegates to `TraceOf<P>: PureClone` and `T: PureClone`, terminating without side effects while preserving the pure view.
unsafe impl<P: HasTrace, T: HasView + PureClone> PureClone for Proof<P, T, Val> where
    TraceOf<P>: PureClone
{
}

// SAFETY: `Proof::clone` (shared ref) delegates to `TraceOf<P>: PureClone` and shallow-copies `&'a T`.
unsafe impl<'a, P: HasTrace, T: ?Sized + HasView + 'a> PureClone for Proof<P, T, Ref<'a>> where
    TraceOf<P>: PureClone
{
}

// SAFETY: `CheckErr::clone` (by value) delegates directly to `Proof::clone`, preserving `PureClone`.
unsafe impl<P: HasTrace, T: HasView + PureClone> PureClone for CheckErr<P, T, Val> where
    TraceOf<P>: PureClone
{
}

// SAFETY: `CheckErr::clone` (shared ref) delegates directly to `Proof::clone`.
unsafe impl<'a, P: HasTrace, T: ?Sized + HasView + 'a> PureClone for CheckErr<P, T, Ref<'a>> where
    TraceOf<P>: PureClone
{
}
