//! `fy-refine`: Rust refinement types built on pure observation view firewalls,
//! lossless bidirectional exact proofs, and white-box pure function combinators.
//!
//! # Core Features
//!
//! - **Zero-overhead refinement subsets & layout-transparent zero-copy casts** ([`subset::Subset`],
//!   [`subset::cast`]): `#[repr(transparent)]` memory layout enforcing carrier observability and
//!   predicate validity statically at the struct definition; zero-copy promise widening,
//!   unwrapping, and `AllElems`/`AllBytes` bidirectional isomorphisms via [`subset::cast::Cast`]
//!   across slices, arrays, `Vec`, `Cow`, and `Box`/`Rc`/`Arc` (including `?Sized` DSTs);
//! - **Physically pure observation view firewall** ([`pure::view`]): completely isolates
//!   `UnsafeCell`, container capacities, hash bucket order, and other physically transient metadata;
//! - **Lossless bidirectional exact proofs & structured evidence** ([`subset::exact`]):
//!   [`Proof`](subset::exact::Proof) × [`CheckErr`](subset::exact::CheckErr) preserve the complete
//!   short-circuit branch path, non-`Clone` leaf evidence
//!   ([`DecideLeaf`](subset::exact::DecideLeaf) / [`EvidenceLeaf`](subset::exact::EvidenceLeaf)),
//!   and quantifier counterexample/witness indices ([`ElemWitness`](subset::exact::ElemWitness));
//! - **White-box function and stream combinators** ([`func`]): symmetric four-state open/closed
//!   intervals, compile-time exhaustive enum `Match`, dependent refinement (`RefineIf`/`AndThen`),
//!   and `no_std` zero-allocation pure stream operators;
//! - **Root-level purity contracts and derive macros**: unconditionally re-exports the five core
//!   purity traits ([`PureDrop`], [`PureClone`], [`PureEq`], [`PureOrd`], [`PureHash`]) at the
//!   crate root, and when the `macros` feature is enabled provides `PureView` alongside those five
//!   zero-`unsafe` derive macros in the orthogonal macro namespace;
//! - **Flat combinator and constant marker macros**: [`and_fork!`], [`or_fork!`], [`then!`], and
//!   [`and_then!`] expand to existing core white-box types (zero wrapper types, native exact-proof
//!   support); declarative macros [`define_const_str!`] and [`define_const_val!`] define
//!   zero-sized [`ConstVal`](func::constant::ConstVal) compile-time constant marker structs in one
//!   line.
//!
//! # Quick Start
//!
//! ```
//! use fy_refine::prelude::*;
//!
//! type NonEmptyPosHead = and_then!(IsNonEmpty, then!(Index<0>, Gt0));
//!
//! let nums = [42_i32, -1];
//! let refined = Subset::<NonEmptyPosHead, [i32]>::try_from_ref(&nums[..]).expect("valid");
//! assert_eq!(refined.as_inner()[0], 42);
//! ```
//!
//! # Engineering Patterns & Idioms
//!
//! - **Two-layer monotonic inheritance (`Has*View` + `Has*`)**: define `HasMyView` on the view
//!   side (recursively covering `Subset<P, C>`) so `BaseFunc` combinators inherit monotonically,
//!   and define `HasMy` on the carrier side to expose domain methods so outer refined subsets
//!   automatically inherit all inner capabilities;
//! - **Paired derives for `Copy` and `#[refine(opaque)]`**: `#[derive(PureClone)]` also generates
//!   standard `Clone`, so write `#[derive(Copy, PureDrop, PureClone)]` on `Copy` types; when a
//!   type has `#[refine(opaque)]` fields, derive `PureEq` / `PureOrd` / `PureHash` together and
//!   never mix in standard `PartialOrd` / `Hash`;
//! - **`PureView` default namespace and `OptionView::as_view()`**: `PureView` converts the type
//!   name to `snake_case` for its module name by default (override via `#[refine(module = ...)]`
//!   on conflicts), and optional field projections can forward inner pure observation views via
//!   [`pure::view::OptionView::as_view`];
//! - **Compile-time `const` validation with dual checking**: for compile-time literals, validate
//!   with a `const fn`, construct at zero cost via
//!   [`Subset::from_ref_unchecked`](subset::Subset::from_ref_unchecked), and cross-check
//!   equivalence with [`Subset::try_from_ref`](subset::Subset::try_from_ref) in tests;
//! - **User-friendly deserialization diagnostics**: for domain-specific error messages, call
//!   `try_prove_*` inside `#[serde(deserialize_with = "...")]` and map
//!   [`CheckErr::into_branch`](subset::exact::CheckErr::into_branch) into structured domain
//!   errors.

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub use fy_refine_core::pure::cmp::{PureEq, PureOrd};
pub use fy_refine_core::pure::hash::PureHash;
pub use fy_refine_core::pure::ty::{PureClone, PureDrop};
pub use fy_refine_core::{define_const_str, define_const_val, func, pure, subset};

#[cfg(feature = "macros")]
pub use fy_refine_macro::{PureClone, PureDrop, PureEq, PureHash, PureOrd, PureView};

/// Flat multi-way short-circuit conjunction type macro: expands `and_fork!(P1, P2, P3, ...)`
/// right-associatively into `AndFork<P1, AndFork<P2, P3>>` (matching the right-associative
/// structure of [`and_then!`], so calling
/// [`CheckErr::into_branch`](crate::subset::exact::CheckErr::into_branch) on failure peels step 1,
/// 2, and 3 failure branches from left to right in evaluation order).
///
/// ```
/// use fy_refine::prelude::*;
///
/// type Rule = and_fork!(Gt0, IsEven, IsMultipleOf<4>);
/// assert!(Subset::<Rule, i32>::try_from_val(8).is_ok());
/// // 6 > 0 and even, failing at step 3 (`IsMultipleOf<4>`): peel left-to-right
/// let err = Subset::<Rule, i32>::try_from_val(6).expect_err("not multiple of 4");
/// match err.into_branch() {
///     OrBranch::Second(gt0_and_rest) => match gt0_and_rest.into_branch() {
///         OrBranch::Second(gt0_even_not_mul4) => assert_eq!(*gt0_even_not_mul4.as_inner(), 6),
///         OrBranch::First(_) => panic!("expected step 3 failure"),
///     },
///     OrBranch::First(_) => panic!("expected > 0"),
/// }
/// ```
/// Calling with no arguments produces a compile-time error:
///
/// ```compile_fail
/// type Empty = fy_refine::and_fork!();
/// ```
#[macro_export]
macro_rules! and_fork {
    () => {
        ::core::compile_error!("and_fork! requires at least one predicate type")
    };
    ($single:ty $(,)?) => {
        $single
    };
    ($first:ty, $second:ty $(,)?) => {
        $crate::func::logic::AndFork<$first, $second>
    };
    ($first:ty, $($rest:ty),+ $(,)?) => {
        $crate::func::logic::AndFork<$first, $crate::and_fork!($($rest),+)>
    };
}

/// Flat multi-way short-circuit disjunction type macro: expands `or_fork!(P1, P2, P3, ...)`
/// right-associatively into `OrFork<P1, OrFork<P2, P3>>` (matching the right-associative
/// structure of [`and_fork!`] / [`and_then!`], so calling
/// [`Proof::into_branch`](crate::subset::exact::Proof::into_branch) on success matches the
/// satisfied branch from left to right in short-circuit order).
///
/// ```
/// use fy_refine::prelude::*;
///
/// type Rule = or_fork!(LenEq<2>, LenEq<3>, LenInRangeClosedClosed<5, 8>);
/// assert!(Subset::<Rule, str>::try_from_ref("zh").is_ok());
/// assert!(Subset::<Rule, str>::try_from_ref("abcd").is_err());
/// let ok = Subset::<Rule, str>::try_prove_ref("fonipa").expect("len 6 in 5..=8");
/// match ok.into_branch() {
///     OrBranch::Second(not2_and_rest) => match not2_and_rest.into_branch() {
///         OrBranch::Second(leaf) => assert_eq!(leaf.as_inner(), "fonipa"),
///         OrBranch::First(_) => panic!("expected third branch"),
///     },
///     OrBranch::First(_) => panic!("expected len != 2"),
/// }
/// ```
/// Calling with no arguments produces a compile-time error:
///
/// ```compile_fail
/// type Empty = fy_refine::or_fork!();
/// ```
#[macro_export]
macro_rules! or_fork {
    () => {
        ::core::compile_error!("or_fork! requires at least one predicate type")
    };
    ($single:ty $(,)?) => {
        $single
    };
    ($first:ty, $second:ty $(,)?) => {
        $crate::func::logic::OrFork<$first, $second>
    };
    ($first:ty, $($rest:ty),+ $(,)?) => {
        $crate::func::logic::OrFork<$first, $crate::or_fork!($($rest),+)>
    };
}

/// Flat multi-step pipeline composition type macro: expands `then!(F1, F2, F3, ...)`
/// left-associatively into `Then<Then<F1, F2>, F3>` (matching data-flow evaluation order with
/// zero wrapper types).
///
/// ```
/// use fy_refine::prelude::*;
///
/// type FirstSegNonEmpty = then!(SplitByte<b'-'>, IterFirst, IsSomeAnd<IsNonEmpty>);
/// assert!(Subset::<FirstSegNonEmpty, str>::try_from_ref("zh-CN").is_ok());
/// ```
/// Calling with no arguments produces a compile-time error:
///
/// ```compile_fail
/// type Empty = fy_refine::then!();
/// ```
#[macro_export]
macro_rules! then {
    () => {
        ::core::compile_error!("then! requires at least one function type")
    };
    ($single:ty $(,)?) => {
        $single
    };
    ($first:ty, $second:ty $(,)?) => {
        $crate::func::wire::single::Then<$first, $second>
    };
    ($first:ty, $second:ty, $($rest:ty),+ $(,)?) => {
        $crate::then!($crate::func::wire::single::Then<$first, $second>, $($rest),+)
    };
}

/// Flat dependent-refinement conjunction chain type macro: expands `and_then!(P1, P2, P3, ...)`
/// right-associatively into `AndThen<P1, AndThen<P2, P3>>`, so each subsequent step runs on top of
/// the stacked dependent subset tower `&Subset<P2, Subset<P1, T>>` and inherits all previously
/// unlocked capabilities (such as `Index<0>` and `UnwrapVariant`).
///
/// ```
/// use fy_refine::prelude::*;
///
/// type Rule = and_then!(IsNonEmpty, then!(Index<0>, Gt0), then!(Index<0>, IsEven));
/// assert!(Subset::<Rule, [i32]>::try_from_ref(&[8, 1][..]).is_ok());
/// assert!(Subset::<Rule, [i32]>::try_from_ref(&[7, 1][..]).is_err());
/// assert!(Subset::<Rule, [i32]>::try_from_ref(&[][..]).is_err());
/// ```
/// Calling with no arguments produces a compile-time error:
///
/// ```compile_fail
/// type Empty = fy_refine::and_then!();
/// ```
#[macro_export]
macro_rules! and_then {
    () => {
        ::core::compile_error!("and_then! requires at least one predicate type")
    };
    ($single:ty $(,)?) => {
        $single
    };
    ($first:ty, $second:ty $(,)?) => {
        $crate::func::branch::AndThen<$first, $second>
    };
    ($first:ty, $($rest:ty),+ $(,)?) => {
        $crate::func::branch::AndThen<$first, $crate::and_then!($($rest),+)>
    };
}

pub mod prelude;

#[cfg(feature = "macros")]
#[doc(hidden)]
pub mod __compile_fail_tests;
