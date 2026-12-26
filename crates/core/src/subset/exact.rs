//! Lossless bidirectional exact proofs ([`Proof`] × [`CheckErr`]):
//! evaluates predicates once in their original short-circuiting order while preserving 100% of both positive and negative execution-path records without information loss.
//!
//! [`Subset`](crate::subset::Subset) is the sole entry point across the crate ([`Proof`] has no public constructor, acting as an intermediate handle similar to `HashMap::entry`):
//! - Everyday checked construction: [`Subset::try_from_val`](crate::subset::Subset::try_from_val) / `try_from_ref` / `try_from_mut` returns `Subset` (or `&Subset` / `&mut Subset`) directly, or [`CheckErr`] on failure;
//! - Lossless bidirectional splitting: [`Subset::try_prove_val`](crate::subset::Subset::try_prove_val) / `try_prove_ref` / `try_prove_mut` returns `Result<Proof<P, T, M>, CheckErr<Not<P>, T, M>>`.
//!
//! # Core Mechanism
//!
//! 1. **Orthogonal separation of execution trace (`Trace`) and carrier**:
//!    - Decision phase ([`DecideByKind::decide`]) performs single-pass short-circuit evaluation on the read-only view `&T::View`, producing a pure `Copy`, lifetime-free execution trace ([`LeafTrace`] / [`AndTrace`] / [`OrTrace`]);
//!    - Packaging phase combines the single original carrier ([`Val`] / [`Ref`] / [`Mut`]) with the trace into [`Proof<P, T, M>`] (exact success) or [`CheckErr<Not<P>, T, M>`] (exact failure).
//! 2. **One-step ergonomic conversions × lossless branch destructuring**:
//!    - Match-free conversions: `as_subset` / `into_subset`, `as_inner` / `into_inner` / `as_base`;
//!    - Lossless linear branch splitting: `as_branch` / `into_branch` ([`OrBranch`] / [`XorBranch`] / [`IffBranch`] / [`IfBranch`](crate::pure::variant::IfBranch) / [`ArmBranch`] / [`OptBranch`] / [`ResBranch`]), natively drilling in evaluation order through arbitrarily nested [`AndFork`](crate::func::logic::AndFork), [`AndPair`](crate::func::logic::AndPair), [`AndThen`](crate::func::branch::AndThen), [`AndThenHeld`](crate::func::branch::AndThenHeld), [`Then`](crate::func::wire::single::Then), [`ByRef`](crate::func::wire::single::ByRef), [`WithLeftRef`](crate::func::wire::pair::WithLeftRef), [`WithRightRef`](crate::func::wire::pair::WithRightRef), [`Match`](crate::func::branch::Match), [`MatchExcept`](crate::func::branch::MatchExcept), [`OnOnly`](crate::func::branch::OnOnly), [`OnCheckOnly`](crate::func::branch::OnCheckOnly), and `Is*And`;
//!    - Explicit one-sided dropping: `promise_as_drop_first` / `promise_into_drop_first`, `promise_as_drop_second` / `promise_into_drop_second`.

mod and_split;
mod decide;
mod mode;
mod proof;
mod split;
mod trace;

pub use and_split::{AndFirstSplit, AndSplit, MatchArmsAndFirstSplit, MatchArmsAndSplit};
pub use decide::{CheckPredOnView, DecideByKind, MatchArmsDecide};
pub use mode::{Mut, OwnershipMode, Ref, Val, WrapSubset};
pub use proof::{CheckErr, Proof};
pub use split::{
    AndForkStep, AndPairStep, AndThenStep, ArmBranch, ArmBranchWrap, BranchSplit, BranchWrap,
    IfBranchWrap, IffBranch, IffBranchWrap, MatchArmsBranch, MatchTailPred, OptBranch,
    OptBranchWrap, OrBranch, OrBranchWrap, ResBranch, ResBranchWrap, XorBranch, XorBranchWrap,
};
pub(crate) use trace::unit_trace;
pub use trace::{
    AndTrace, BranchState, CompositeKind, HasBranch, HasPredKind, HasTrace, LeafKind, LeafPred,
    LeafTrace, MatchArmsTrace, NoBranch, NoBranchTrace, OrTrace, PredKind, TraceBranchState,
    TraceByKind, TraceOf,
};
