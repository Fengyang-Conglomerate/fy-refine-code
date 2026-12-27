//! Procedural derive macros for `fy-refine`: automatically wire custom structs and enums into
//! pure observation views, field projections, compile-time exhaustive enum matching, and
//! purity/comparison/hashing contracts with zero handwritten `unsafe`.
//!
//! By default, generated code resolves paths through the facade crate `::fy_refine`. If you
//! depend on `fy-refine-core` standalone without `fy-refine`, explicitly annotate target types
//! with `#[refine(crate = ::fy_refine_core)]`.
//!
//! # Derive Macros
//!
//! - [`PureView`]: primary derive supporting structs (named, tuple, and unit) and enums (arbitrary
//!   variant counts, including named-field variants). Generates the transparent read-only view
//!   `<Name>View`, `IsBase`, `HasView`, named-field projection module (or `Proj<I>` for tuple
//!   structs), and the full enum variant namespace plus `BaseEnum`, `BaseVariantCheck`,
//!   `BaseVariantExtract`, `BaseHasVariant`, `HasVariants`, and `Variant*` implementations;
//! - [`PureDrop`]: statically rejects any custom `impl Drop` and recursively certifies `PureDrop`
//!   across all fields;
//! - [`PureClone`]: generates field-by-field `Clone` and `PureClone` together (statically
//!   preventing handwritten impure `Clone` implementations);
//! - [`PureEq`]: ignores `#[refine(opaque)]` fields and generates `BaseEq` together with
//!   consistent `PartialEq` + `Eq`;
//! - [`PureOrd`]: ignores `#[refine(opaque)]` fields and generates `BaseOrd` together with
//!   consistent `PartialOrd` + `Ord`;
//! - [`PureHash`]: ignores `#[refine(opaque)]` fields and generates `BaseHash` together with
//!   consistent `Hash`.
//!
//! # `#[refine(...)]` Attributes
//!
//! - Container-level: `crate = path::to::fy_refine`, `view = CustomView`, `module = custom_mod`,
//!   `no_by_val` (enums only), `cross_carrier` (enables cross-carrier heterogeneous generic
//!   comparison for `PureEq`/`PureOrd`);
//! - Variant-level / field-level: `opaque` (isolates interior-mutable fields or variant payloads).
//!
//! # Quick Example
//!
//! ```
//! # extern crate fy_refine_core as fy_refine;
//! use core::cell::Cell;
//! use fy_refine::func::cmp::Gt0;
//! use fy_refine::func::wire::single::Then;
//! use fy_refine::pure::func::PureFunc;
//! use fy_refine::subset::Subset;
//! use fy_refine_macro::{PureClone, PureDrop, PureEq, PureHash, PureOrd, PureView};
//!
//! #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
//! struct Port {
//!     number: u16,
//!     #[refine(opaque)]
//!     hits: Cell<u32>,
//! }
//!
//! let p = Subset::<Then<port::Number, Gt0>, Port>::try_from_val(Port {
//!     number: 443,
//!     hits: Cell::new(0),
//! })
//! .expect("valid port");
//! p.as_inner().hits.set(1);
//! assert_eq!(*port::Number::call(&p), 443);
//! ```

use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

mod attr;
mod pure_traits;
mod pure_view;
#[cfg(test)]
mod tests;
mod util;

/// Derives the transparent pure observation view `<Name>View`, `IsBase`, `HasView`, and either
/// field projection operators (for structs) or the full compile-time exhaustive variant protocol
/// (for enums).
///
/// # Semantics and Boundary Constraints
///
/// - **Field visibility isolation**: named-struct field projection operators take the intersection
///   of container and field visibility so private fields never leak publicly; tuple structs
///   automatically skip `Proj<I>` for slots strictly more private than the container;
/// - **Module-level encapsulation boundary**: the transparent view `<Name>View` lives in the same
///   module as its host type to support function-local types and local `where` bounds, following
///   Rust's standard module privacy boundary (same-module and descendant modules are not isolated,
///   while external non-descendant modules cannot access `.0`);
/// - **`#[refine(opaque)]` enum variant boundary**: marking a variant `opaque` suppresses
///   read-only `BaseVariantExtract` and by-value `VariantExtract`, while still providing
///   discriminant checks (`BaseVariantCheck`/`VariantCheck`) and by-value construction
///   (`VariantInject`) unless `#[refine(no_by_val)]` is set;
/// - **`#[non_exhaustive]` enum `SemVer` note**: `PureView` exposes every variant in the public
///   associated type `BaseEnum::Variants`, allowing downstream exhaustive `Match` without a
///   wildcard; deriving this macro on a public `#[non_exhaustive]` enum makes adding variants a
///   breaking change;
/// - **Generic recursive types**: `PureDrop` / `PureClone` / `PureEq` / `PureOrd` / `PureHash`
///   emit exact `where` bounds on field types rather than bare type parameters (supporting
///   `PhantomData<T>`, `opaque` generic fields, and conditional `const` generic bounds); generic
///   self-recursive containers with fields like `Box<Self>` may hit Rust's trait solver recursion
///   limit (non-generic self-recursive types are fully supported);
/// - **`#[repr(packed)]` and `union`**: rejected with a clear diagnostic during macro expansion
///   because pure observation borrows fields by reference.
///
/// Unannotated interior-mutable concrete fields (such as `Cell<u8>` or lifetime-only
/// `Cell<&'a u8>`) are immediately rejected by the view firewall at compile time:
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use core::cell::Cell;
/// use fy_refine_macro::PureView;
///
/// #[derive(PureView)]
/// struct BadUser {
///     id: u8,
///     cache: Cell<u8>,
/// }
/// ```
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use core::cell::Cell;
/// use fy_refine_macro::PureView;
///
/// #[derive(PureView)]
/// struct BadBorrowed<'a> {
///     cache: Cell<&'a u8>,
/// }
/// ```
///
/// Enum variants marked `#[refine(opaque)]` cannot extract payloads via `On` (though `OnCheck`
/// and `IsVariant` remain available to test the discriminant):
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use core::cell::Cell;
/// use fy_refine::func::branch::MatchOnly;
/// use fy_refine::func::cmp::Gt0;
/// use fy_refine::func::logic::False;
/// use fy_refine::func::proj::Proj;
/// use fy_refine::func::wire::single::{Always, Then};
/// use fy_refine::pure::variant::On;
/// use fy_refine::subset::Subset;
/// use fy_refine_macro::PureView;
///
/// #[derive(PureView)]
/// enum Packet {
///     Ok(u8),
///     #[refine(opaque)]
///     Dirty(Cell<u8>),
/// }
///
/// type BadRule = MatchOnly<(
///     On<packet::Ok, Then<Proj<0>, Gt0>>,
///     On<packet::Dirty, Always<False>>,
/// )>;
///
/// let _ = Subset::<BadRule, Packet>::try_from_val(Packet::Ok(1));
/// ```
///
/// The inner field of the transparent view wrapper is strictly private, preventing external
/// non-descendant modules from bypassing the view firewall to read an internal `Cell`:
///
/// ```compile_fail,E0616
/// # extern crate fy_refine_core as fy_refine;
/// mod inner {
///     use core::cell::Cell;
///     use fy_refine_macro::PureView;
///
///     #[derive(PureView)]
///     pub struct User {
///         pub id: u8,
///         #[refine(opaque)]
///         pub cache: Cell<u8>,
///     }
/// }
///
/// use fy_refine::pure::view::HasView;
/// let u = inner::User { id: 1, cache: core::cell::Cell::new(0) };
/// let view = u.view();
/// let _ = &view.0;
/// ```
#[proc_macro_derive(PureView, attributes(refine))]
pub fn derive_pure_view(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    pure_view::expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Safely derives `PureDrop` for a custom struct or enum: statically forbids any custom
/// `impl Drop` and recursively verifies that every field implements `PureDrop`.
///
/// Types with a custom `Drop` implementation are rejected at compile time even if all fields are
/// `Copy`:
///
/// ```compile_fail,E0119
/// # extern crate fy_refine_core as fy_refine;
/// use fy_refine_macro::PureDrop;
///
/// #[derive(PureDrop)]
/// struct BadDrop(u8);
///
/// impl Drop for BadDrop {
///     fn drop(&mut self) {}
/// }
/// ```
///
/// Types containing any field not certified as `PureDrop` are rejected at compile time:
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use fy_refine_macro::PureDrop;
///
/// struct CustomLinear(u8);
/// impl Drop for CustomLinear {
///     fn drop(&mut self) {}
/// }
///
/// #[derive(PureDrop)]
/// struct BadWrap {
///     inner: CustomLinear,
/// }
/// ```
#[proc_macro_derive(PureDrop, attributes(refine))]
pub fn derive_pure_drop(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    pure_traits::expand_pure_drop(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives both standard library [`Clone`] and the purity contract `PureClone` for a custom struct
/// or enum (requires `PureDrop` to guarantee the purity of `clone_from` drops).
///
/// Types without `PureDrop` (for example, those with a custom `impl Drop`) are rejected at compile
/// time:
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// # extern crate fy_refine_core as fy_refine;
/// use fy_refine_macro::{PureClone, PureView};
///
/// #[derive(PureView, PureClone)]
/// struct Bomb(u8);
///
/// impl Drop for Bomb {
///     fn drop(&mut self) {
///         panic!("impure drop");
///     }
/// }
/// ```
///
/// Statically prevents also writing a custom `impl Clone` that could perform side effects:
///
/// ```compile_fail,E0119
/// # extern crate fy_refine_core as fy_refine;
/// use fy_refine_macro::{PureClone, PureDrop};
///
/// #[derive(PureDrop, PureClone)]
/// struct DupClone(u8);
///
/// impl Clone for DupClone {
///     fn clone(&self) -> Self {
///         Self(self.0.wrapping_add(1))
///     }
/// }
/// ```
#[proc_macro_derive(PureClone, attributes(refine))]
pub fn derive_pure_clone(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    pure_traits::expand_pure_clone(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives `BaseEq` together with consistent standard library [`PartialEq`] and [`Eq`] for a
/// custom struct or enum paired with [`PureView`] (automatically ignoring `#[refine(opaque)]`
/// fields).
///
/// **Important contract warning**:
/// - If a type has `#[refine(opaque)]` fields or variants, **never mix `#[derive(PureEq)]` with
///   standard library `#[derive(PartialOrd, Ord, Hash)]`** — the standard derives do not ignore
///   `opaque` fields, which can cause `a == b` while `a < b` or `hash(a) != hash(b)`, silently
///   breaking `BTreeSet` / `HashSet` / `PureBorrow` invariants. Always pair it with [`PureOrd`]
///   and [`PureHash`] when ordering or hashing is needed;
/// - When container-level `#[refine(cross_carrier)]` is enabled (requiring at least one type or
///   `const` generic parameter), the macro keeps lifetime parameters shared and generates
///   cross-carrier `BaseEq<View<R>, L, R>` and `PartialEq<Self<R>>` across type and `const`
///   generic parameters:
///   - **Never** enable `cross_carrier` on types whose generic parameters (including `opaque`
///     phantom markers such as `PhantomData<Unit>` or `const SCALE: u32`) encode **distinct domain
///     dimensions or unit semantics** (e.g., `Quantity<Meter>` vs. `Quantity<Second>`), as
///     comparing across distinct semantic domains breaks the `BaseEq` contract;
///   - Cross-carrier `S<C1> == S<C2>` does **not automatically guarantee** identical cross-carrier
///     `Hash` byte streams (for example, `u8` and `i32` produce different hash streams despite
///     cross-base equality); pairing with [`PureHash`] yields cross-carrier hash consistency only
///     when every carrier field itself satisfies `Hash` congruence (such as `String` and `&str`,
///     or `Vec<T>` and `&[T]`; multi-variant enums hash by declaration index to eliminate
///     discriminant differences across monomorphizations).
///
/// Non-`opaque` fields not certified as `PureEq` (such as primitive `f32` or lifetime-only
/// `Cell<&'a u8>`) are rejected at compile time:
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use fy_refine_macro::{PureEq, PureView};
///
/// #[derive(PureView, PureEq)]
/// struct BadFloat {
///     val: f32,
/// }
/// ```
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use core::cell::Cell;
/// use fy_refine_macro::{PureEq, PureView};
///
/// #[derive(PureView, PureEq)]
/// struct BadBorrowedEq<'a> {
///     cache: Cell<&'a u8>,
/// }
/// ```
#[proc_macro_derive(PureEq, attributes(refine))]
pub fn derive_pure_eq(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    pure_traits::expand_pure_eq(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives `BaseOrd` together with consistent standard library [`PartialOrd`] and [`Ord`] for a
/// custom struct or enum paired with [`PureView`] (automatically ignoring `#[refine(opaque)]`
/// fields).
///
/// **Notes**:
/// - Enums are always ordered by variant **declaration order** (not explicit discriminant values),
///   strictly matching the generated standard library `Ord`;
/// - Types with `#[refine(opaque)]` fields should pair this with [`PureEq`] (and [`PureHash`] if
///   needed), never standard library `#[derive(PartialOrd, Ord, Hash)]`;
/// - For domain dimension and cross-carrier hashing contract boundaries when
///   `#[refine(cross_carrier)]` is enabled, see the [`PureEq`] documentation.
///
/// Missing `PureEq` (no `BaseEq`) is rejected at compile time:
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use fy_refine_macro::{PureOrd, PureView};
///
/// #[derive(PureView, PureOrd)]
/// struct MissingEq(u8);
/// ```
#[proc_macro_derive(PureOrd, attributes(refine))]
pub fn derive_pure_ord(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    pure_traits::expand_pure_ord(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derives `BaseHash` together with a byte-for-byte consistent standard library
/// [`Hash`](core::hash::Hash) for a custom struct or enum paired with [`PureView`] (automatically
/// ignoring `#[refine(opaque)]` fields).
///
/// **Important contract warning**:
/// - Types with `#[refine(opaque)]` fields that use [`PureEq`] must derive `Hash` via this macro
///   rather than standard library `#[derive(Hash)]` when used in `HashMap` / `HashSet`, so that
///   `Eq`/`Hash` congruence is preserved;
/// - Multi-variant enums hash their variant **declaration index** (`usize`, aligned with the
///   declaration order in [`PureOrd`]), ensuring heterogeneous monomorphizations with the same
///   logical payload (such as `Entry<String>` and `Entry<&str>`, when the carriers themselves are
///   hash-congruent) produce identical hash byte streams;
/// - However, some field pairs allowed by `#[refine(cross_carrier)]` (such as `u8` and `i32`) do
///   not produce identical hash streams; before using cross-carrier types in `HashMap` /
///   `HashSet`, verify that all compared fields satisfy `Borrow` / `PureBorrow` hash congruence.
///
/// Missing `PureEq` (no `BaseEq`) is rejected at compile time:
///
/// ```compile_fail,E0277
/// # extern crate fy_refine_core as fy_refine;
/// use fy_refine_macro::{PureHash, PureView};
///
/// #[derive(PureView, PureHash)]
/// struct MissingEq(u8);
/// ```
#[proc_macro_derive(PureHash, attributes(refine))]
pub fn derive_pure_hash(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    pure_traits::expand_pure_hash(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
