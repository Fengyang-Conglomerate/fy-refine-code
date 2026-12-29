//! Lossless bidirectional exact proofs ([`Proof`] × [`CheckErr`]):
//! evaluates predicates once in their original short-circuiting order while preserving 100% of both positive and negative execution-path records, structured leaf evidence, and quantifier counterexample/witness indices.
//!
//! [`Subset`](crate::subset::Subset) is the sole entry point across the crate ([`Proof`] has no public constructor, acting as an intermediate handle similar to `HashMap::entry`):
//! - Everyday checked construction: [`Subset::try_from_val`](crate::subset::Subset::try_from_val) / `try_from_ref` / `try_from_mut` returns `Subset` (or `&Subset` / `&mut Subset`) directly, or [`CheckErr`] on failure;
//! - Lossless bidirectional splitting: [`Subset::try_prove_val`](crate::subset::Subset::try_prove_val) / `try_prove_ref` / `try_prove_mut` returns `Result<Proof<P, T, M>, CheckErr<Not<P>, T, M>>`.
//!
//! # Core Mechanism
//!
//! 1. **Orthogonal separation of execution trace (`Trace`) and carrier**:
//!    - Decision phase ([`DecideByKind::decide`]) performs single-pass short-circuit evaluation on the read-only view `&T::View`, producing a `PureDrop + 'static` execution and evidence trace ([`LeafTrace`] / [`EvidenceTrace`] / [`ElemWitness`] / [`AndTrace`] / [`OrTrace`]);
//!    - Packaging phase combines the single original carrier ([`Val`] / [`Ref`] / [`Mut`]) with the trace into [`Proof<P, T, M>`] (exact success) or [`CheckErr<Not<P>, T, M>`] (exact failure);
//!    - Converting into [`Subset<P, T>`](crate::subset::Subset) drops the trace at zero cost, preserving strict `#[repr(transparent)]` layout with 0 bytes of overhead.
//! 2. **One-step ergonomic conversions, evidence/witness extraction & lossless branch destructuring**:
//!    - Match-free conversions: `as_subset` / `into_subset`, `as_inner` / `into_inner` / `as_base`;
//!    - Zero-`Clone` evidence and quantifier witness access: `as_trace` / `into_trace` / `into_inner_and_trace` / `into_subset_and_trace`,
//!      `as_evidence` / `into_evidence` / `into_inner_and_evidence` / `into_subset_and_evidence`,
//!      `as_witness` / `into_witness` / `into_inner_and_witness` / `into_subset_and_witness` / `witness_index`;
//!    - Lossless linear branch splitting: `into_branch` (zero `Clone`) and `as_branch` (requiring `TraceOf<P>: Clone`), natively drilling in evaluation order through arbitrarily nested combinators;
//!    - Explicit one-sided dropping: `promise_into_drop_{first,second}` (zero `Clone`) and `promise_as_drop_{first,second}` (requiring `TraceOf<P>: Clone`).

mod and_split;
mod decide;
mod mode;
mod proof;
mod split;
mod trace;

pub use and_split::{AndFirstSplit, AndSplit, MatchArmsAndFirstSplit, MatchArmsAndSplit};
pub use decide::{CheckPredOnView, DecideByKind, DecideLeaf, MatchArmsDecide, flip_evidence};
pub use mode::{Mut, OwnershipMode, Ref, Val, WrapSubset};
pub use proof::{CheckErr, Proof};
pub use split::{
    AndForkStep, AndPairStep, AndThenStep, ArmBranch, ArmBranchWrap, BranchSplit, BranchWrap,
    IfBranchWrap, IffBranch, IffBranchWrap, MatchArmsBranch, MatchTailPred, OptBranch,
    OptBranchWrap, OrBranch, OrBranchWrap, ResBranch, ResBranchWrap, XorBranch, XorBranchWrap,
};
pub(crate) use trace::unit_trace;
pub use trace::{
    AndTrace, BoolLeaf, BranchState, CompositeKind, ElemWitness, EvidenceLeaf, EvidenceLeafMode,
    EvidenceTrace, HasBranch, HasPredKind, HasTrace, LeafKind, LeafMode, LeafPred, LeafTrace,
    MatchArmsTrace, NoBranch, OrTrace, PredKind, TraceBranchState, TraceByKind, TraceOf, UnitTrace,
};
