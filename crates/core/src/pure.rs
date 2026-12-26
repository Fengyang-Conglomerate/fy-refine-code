//! Purity safety contracts and canonical pure observation views: defines crate-wide carrier identity, canonical pure views, pure functions, invertible predicates, and two-layer comparison/hashing protocols, with implementations for standard library built-in types.
//!
//! # Core Purity Model: Physical View Firewall × Stable Partial Constraints
//!
//! 1. **Pure Observation View Firewall ([`view`])**:
//!    All refinement predicates operate over a carrier's idempotent canonical read-only view [`&T::View`](view::HasView::View).
//!    `String`/`Box<str>`/`Cow<str>`/`&str` uniformly reduce to `str`, `Vec<T>`/`[T]`/`Cow<[T]>` uniformly reduce to [`SliceView<T>`](view::SliceView),
//!    fixed-length arrays `[T; N]` reduce to [`ArrayView<T, N>`](view::ArrayView) preserving their compile-time length, and
//!    `VecDeque<T>` reduces to `DequeView<T>` (available with the `alloc` feature), physically blocking `capacity()`, `as_slices()`, hash bucket order, reference counts, `Cow` variant discriminants, and `UnsafeCell` at the type and API level.
//! 2. **Two-Layer Symmetric Purity Protocol (`Base*` × `Pure*`)**:
//!    - The lower `unsafe` implementation protocol is anchored on root base carriers [`IsBase`](ty::IsBase) ([`BaseFunc`](func::BaseFunc), [`BaseEq`](cmp::BaseEq), [`BaseOrd`](cmp::BaseOrd), [`BaseHash`](hash::BaseHash)),
//!      supporting monotonic inheritance across arbitrary [`Subset`](crate::subset::Subset) nesting depths, subset unlocking, and cross-base comparison;
//!    - The upper layer targets callers and generic bounds ([`PureFunc`](func::PureFunc), [`PureEq`](cmp::PureEq), [`PureOrd`](cmp::PureOrd), [`PureHash`](hash::PureHash), [`PureDrop`](ty::PureDrop), [`PureClone`](ty::PureClone)).
//!
//! # Submodule Organization
//!
//! - [`ty`]: Unrefined root base carrier marker [`IsBase`](ty::IsBase), multi-layer proof-peeling protocol [`HasBase`](ty::HasBase), and on-demand operational purity ([`PureDrop`](ty::PureDrop), [`PureClone`](ty::PureClone), [`PureBorrow`](ty::PureBorrow), and `PureToOwned` under `alloc`);
//! - [`view`]: Idempotent canonical pure view protocol [`HasView`](view::HasView) and semantic view wrappers for standard containers;
//! - [`func`]: Stateless pure function protocol [`PureFunc`](func::PureFunc) and root base carrier operator hook [`BaseFunc`](func::BaseFunc);
//! - [`pred`]: Pure boolean predicates [`Pred`](pred::Pred), view predicates [`PredOnView`](pred::PredOnView), involutive negation [`HasNot`](pred::HasNot) (and [`Not`](pred::Not)), and default negation [`AutoNot`](pred::AutoNot) (and [`RawNot`](pred::RawNot));
//! - [`cmp`]: Dual-base-anchored comparison protocol [`BaseEq`](cmp::BaseEq) / [`BaseOrd`](cmp::BaseOrd) and upper auto-derived contracts [`PureEq`](cmp::PureEq) / [`PureOrd`](cmp::PureOrd);
//! - [`hash`]: Root-base pure hashing protocol [`BaseHash`](hash::BaseHash), upper auto-derived contract [`PureHash`](hash::PureHash), and pure hash builder contract [`PureBuildHasher`](hash::PureBuildHasher);
//! - [`iter`]: Finite pure iterator safety protocol [`PureIter`](iter::PureIter) / [`PureIterClone`](iter::PureIterClone), root view stream source protocol, and zero-allocation lazy stream adapters;
//! - [`variant`]: Compile-time enum variant discharge table, pure discriminant checking / payload extraction / injection, and monotonic variant inheritance protocol [`BaseEnum`](variant::BaseEnum) / [`BaseVariantCheck`](variant::BaseVariantCheck) / [`BaseVariantExtract`](variant::BaseVariantExtract) / [`BaseHasVariant`](variant::BaseHasVariant) / [`HasVariant`](variant::HasVariant) / [`HasVariants`](variant::HasVariants) / [`VariantCheck`](variant::VariantCheck) / [`VariantExtract`](variant::VariantExtract) / [`VariantInject`](variant::VariantInject), plus the neutral two-branch enum [`IfBranch`](variant::IfBranch).

pub mod cmp;
pub mod func;
pub mod hash;
pub mod iter;
pub mod pred;
pub mod ty;
pub mod variant;
pub mod view;
