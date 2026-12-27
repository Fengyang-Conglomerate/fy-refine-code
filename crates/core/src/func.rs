//! White-box pure functions and predicate combinators: provides point-free operator types and combinator aliases implementing [`PureFunc`](crate::pure::func::PureFunc) (including boolean predicates [`Pred`](crate::pure::pred::Pred)).
//!
//! # Architecture and Module Organization
//!
//! 1. **Compile-time white-box markers**: Every operator struct defined in this module uses private fields to prevent runtime value construction; the complete computation pipeline and logical structure are encoded directly in the Rust type AST for static white-box inspection and simplification.
//! 2. **Layered contracts and operators**: Cross-domain safety contracts live in [`crate::pure`] (implement [`PureFunc`](crate::pure::func::PureFunc) to define new operators, or [`BaseFunc`](crate::pure::func::BaseFunc) / [`BaseEnum`](crate::pure::variant::BaseEnum) / [`BaseHasVariant`](crate::pure::variant::BaseHasVariant) to integrate custom base carriers with generic domain operators or enum protocols); this module collects operator marker types, combinator aliases, and single-domain helper hooks (such as `BaseOptView`, `BaseContainsKey` / `BaseGetByKey`, `BaseSubslice`, etc.).
//! 3. **Generic dataflow wiring, compile-time constants, and cohesive domain modules**:
//!    - [`wire`]: **Generic dataflow wiring combinators** — partitioned by top-level input arity into unary [`single`](wire::single) and binary pair [`pair`](wire::pair);
//!    - [`constant`]: **Nullary compile-time constant injection and primitive literal carriers** — defines the constant protocol [`ConstVal`](constant::ConstVal), nullary constant operator [`Const<V>`](constant::Const), shorthand declarative macros [`define_const_str!`](crate::define_const_str) / [`define_const_val!`](crate::define_const_val), and built-in scalar/`NonZero*` literal carriers;
//!    - Concrete carrier and domain submodules:
//!      - [`ascii`]: Fully transparent white-box range ASCII byte classification predicates ([`IsAsciiByte`](ascii::IsAsciiByte)..[`IsAsciiWhitespace`](ascii::IsAsciiWhitespace)), [`EqByte`](ascii::EqByte)/[`NeByte`](ascii::NeByte), [`IsAsciiTrimmed`](ascii::IsAsciiTrimmed), case conversion, [`AsBytes`](ascii::AsBytes), and case-insensitive comparison ([`EqIgnoreAsciiCaseRef`](ascii::EqIgnoreAsciiCaseRef));
//!      - [`branch`]: Generic compile-time exhaustive enum matching ([`Match`](branch::Match)), conditional and dependent refinement control flow ([`IfElse`](branch::IfElse) / [`RefineIf`](branch::RefineIf) / [`AndThen`](branch::AndThen) / [`ImpliesThen`](branch::ImpliesThen) / [`OrElse`](branch::OrElse)), and common `Option` / `Result` specialized operators;
//!      - [`mod@char`]: Value- and reference-compatible white-box range ASCII `char` classification aliases, [`EqChar`](char::EqChar)/[`NeChar`](char::NeChar), [`IsTrimmed`](char::IsTrimmed), and Unicode `char` classification leaf predicates;
//!      - [`cmp`]: Three-way total ordering functions ([`CmpRef`](cmp::CmpRef), [`Cmp0`](cmp::Cmp0), etc.), involutive boolean comparison predicates, and symmetric four-way open/closed range aliases ([`InRangeClosedClosed`](cmp::InRangeClosedClosed) / [`InRangeOpenOpen`](cmp::InRangeOpenOpen) / [`InRangeClosedOpen`](cmp::InRangeClosedOpen) / [`InRangeOpenClosed`](cmp::InRangeOpenClosed));
//!      - [`collection`]: Pure membership testing ([`ContainsKeyRef`](collection::ContainsKeyRef)) and key lookup ([`GetByKeyRef`](collection::GetByKeyRef)) for ordered and hashed sets/maps;
//!      - [`float`]: IEEE 754 floating-point bit-field classification predicates ([`IsNaN`](float::IsNaN), [`IsInfinite`](float::IsInfinite), [`IsSignBitNeg`](float::IsSignBitNeg)/[`IsSignBitPos`](float::IsSignBitPos), [`IsNegZero`](float::IsNegZero)/[`IsPosZero`](float::IsPosZero), [`IsCanonical`](float::IsCanonical), [`IsRat`](float::IsRat), [`IsInt`](float::IsInt));
//!      - [`index`]: Statically bounds-safe forward/reverse indexing [`Index<I>`](index::Index) / [`IndexFromEnd<I>`](index::IndexFromEnd) / [`IndexLast`](index::IndexLast), fallible indexing [`TryIndex<I>`](index::TryIndex), and transparent non-empty slice carrier markers [`RawSliceCarrier`](index::RawSliceCarrier) / [`HasNonEmptyRawSlice`](index::HasNonEmptyRawSlice) for homogeneous sequences;
//!      - [`int`]: Integer parity ([`IsEven`](int::IsEven)/[`IsOdd`](int::IsOdd)), divisibility ([`IsMultipleOf`](int::IsMultipleOf)), power-of-two checks ([`IsPowerOfTwo`](int::IsPowerOfTwo)), bit counts, and overflow-free absolute difference;
//!      - [`iter`]: Point-free finite pure stream / pure iterator combinators ([`Elems`](iter::Elems) / [`Bytes`](iter::Bytes) / [`Chars`](iter::Chars) / [`SplitByte`](iter::SplitByte) / [`SplitChar`](iter::SplitChar) / [`IterSplitBefore`](iter::IterSplitBefore) / [`IterAll`](iter::IterAll) / [`IterAny`](iter::IterAny) / [`IterCountEq`](iter::IterCountEq) / [`IterWindows2`](iter::IterWindows2) / [`IterPairs`](iter::IterPairs) / [`IterFold`](iter::IterFold), etc.);
//!      - [`len`]: Length extraction [`Len`](len::Len) for sequences, strings, and collections, empty/non-empty predicates, and symmetric length-range shortcut aliases;
//!      - [`logic`]: Boolean logic operations and short-circuiting De Morgan combinators ([`NotVal`](logic::NotVal), [`AndFork`](logic::AndFork), [`OrFork`](logic::OrFork), [`ImpliesFork`](logic::ImpliesFork), [`XorFork`](logic::XorFork), [`IffFork`](logic::IffFork), etc.);
//!      - `path` (available when the `std` feature is enabled): Pure lexical path inspection and classification operators built on `PathView` (isolated from filesystem I/O);
//!      - [`proj`]: Heterogeneous positional field projection operator [`Proj<I>`](proj::Proj) (covering `1..=12`-tuples and downstream tuple structs);
//!      - [`mod@slice`]: Sequence head/tail access ([`First`](slice::First)/[`Last`](slice::Last)/[`FirstByte`](slice::FirstByte)/[`LastByte`](slice::LastByte)/[`FirstChar`](slice::FirstChar)/[`LastChar`](slice::LastChar)), splitting ([`SplitFirst`](slice::SplitFirst)/[`SplitLast`](slice::SplitLast)/[`SplitOnceByte`](slice::SplitOnceByte)/[`SplitOnceChar`](slice::SplitOnceChar)), and infallible subslicing ([`Subslice`](slice::Subslice));
//!      - [`subset`]: Zero-cost unwrapping, unchecked widening, and equivalence-transform operators around [`Subset`](crate::subset::Subset) and [`HasBase`](crate::pure::ty::HasBase).

/// Crate-internal helper: implements `Debug` for generic ZST operator structs by printing the type name without requiring generic parameters to implement `Debug`.
macro_rules! impl_op_debug {
    ($($Name:ident < $($Param:ident),+ >),+ $(,)?) => {
        $(
            impl<$($Param),+> core::fmt::Debug for $Name<$($Param),+> {
                fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    f.write_str(stringify!($Name))
                }
            }
        )+
    };
}

pub mod ascii;
pub mod branch;
pub mod char;
pub mod cmp;
pub mod collection;
pub mod constant;
pub mod float;
pub mod index;
pub mod int;
pub mod iter;
pub mod len;
pub mod logic;
#[cfg(feature = "std")]
pub mod path;
pub mod proj;
pub mod slice;
pub mod subset;
pub mod wire;
