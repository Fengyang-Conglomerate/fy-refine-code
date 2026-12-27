//! White-box range ASCII byte classification predicates, case conversion, byte-slice projection, and ASCII case-insensitive comparison operators.
//!
//! # Design Highlight: Fully Transparent White-Box Range Definitions
//!
//! All 11 ASCII byte classification predicates ([`IsAsciiByte`], [`IsAsciiDigit`], [`IsAsciiUppercase`],
//! [`IsAsciiLowercase`], [`IsAsciiAlphabetic`], [`IsAsciiAlphanumeric`], [`IsAsciiHexdigit`],
//! [`IsAsciiControl`], [`IsAsciiGraphic`], [`IsAsciiPunctuation`], [`IsAsciiWhitespace`])
//! are **fully transparent `type` aliases** built from [`InRangeClosedClosed`], [`EqConst`], and [`OrFork`]:
//! - Zero proliferation of `unsafe` atomic leaf predicates; seamlessly participates in lossless exact decomposition ([`crate::subset::exact`]) and automatic De Morgan negation;
//! - Exposes full set-inclusion structure to future static solvers (e.g., `IsAsciiLowercase ⊂ IsAsciiAlphabetic ⊂ IsAsciiAlphanumeric ⊂ IsAsciiGraphic ⊂ IsAsciiByte`).

use crate::func::branch::IsNoneOr;
use crate::func::cmp::{EqConst, InRangeClosedClosed, NeConst};
use crate::func::constant::{Const, U8};
use crate::func::iter::AllBytes;
use crate::func::logic::{AndFork, OrFork};
use crate::func::slice::{FirstByte, LastByte};
use crate::func::wire::pair::{Fork, MapPair, UnitRight, WithRightRef};
use crate::func::wire::single::{ByRef, Id, Then};
use crate::pure::func::PureFunc;
use crate::pure::pred::{HasNot, Not};
use crate::pure::ty::{HasBase, IsBase};
use crate::pure::view::{ArrayView, HasView, SliceView};

// ============================================================================
// 1. ASCII byte constant comparisons and white-box range classification predicates (supports both by-value `u8` and `&u8` / `&Subset<P, u8>`)
// ============================================================================

/// Predicate alias checking that a byte equals compile-time constant `B` (supports by-value `u8`, shared `&u8`, and any refinement subset projecting to a `u8` view; negation: [`NeByte<B>`]).
pub type EqByte<const B: u8> = ByRef<EqConst<Const<U8<B>>>>;

/// Predicate alias checking that a byte does not equal compile-time constant `B` (supports by-value `u8`, shared `&u8`, and any refinement subset projecting to a `u8` view; negation: [`EqByte<B>`]).
pub type NeByte<const B: u8> = ByRef<NeConst<Const<U8<B>>>>;

/// 7-bit ASCII byte predicate alias: `0x00..=0x7F` (strictly equivalent to `u8::is_ascii`, supports both by-value `u8` and `&u8`).
pub type IsAsciiByte = ByRef<InRangeClosedClosed<Const<U8<0x00>>, Const<U8<0x7F>>>>;

/// ASCII decimal digit byte predicate alias: `'0'..='9'` (strictly equivalent to `u8::is_ascii_digit`, supports both by-value `u8` and `&u8`).
pub type IsAsciiDigit = ByRef<InRangeClosedClosed<Const<U8<b'0'>>, Const<U8<b'9'>>>>;

/// ASCII uppercase letter byte predicate alias: `'A'..='Z'` (strictly equivalent to `u8::is_ascii_uppercase`, supports both by-value `u8` and `&u8`).
///
/// Note: uppercase and lowercase are mutually exclusive, not complementary (digits, punctuation, hyphens, etc. return `false` for both).
/// To verify that an entire string is normalized to lowercase while still allowing digits/symbols, use [`NoAsciiUppercase`] (`AllBytes<Not<IsAsciiUppercase>>`) rather than `AllBytes<IsAsciiLowercase>`.
pub type IsAsciiUppercase = ByRef<InRangeClosedClosed<Const<U8<b'A'>>, Const<U8<b'Z'>>>>;

/// ASCII lowercase letter byte predicate alias: `'a'..='z'` (strictly equivalent to `u8::is_ascii_lowercase`, supports both by-value `u8` and `&u8`).
///
/// Note: uppercase and lowercase are mutually exclusive, not complementary. To verify that an entire string is normalized to uppercase while allowing digits/symbols, use [`NoAsciiLowercase`] (`AllBytes<Not<IsAsciiLowercase>>`).
pub type IsAsciiLowercase = ByRef<InRangeClosedClosed<Const<U8<b'a'>>, Const<U8<b'z'>>>>;

/// ASCII alphabetic byte predicate alias: `'A'..='Z' | 'a'..='z'` (strictly equivalent to `u8::is_ascii_alphabetic`, supports both by-value `u8` and `&u8`).
pub type IsAsciiAlphabetic = OrFork<IsAsciiUppercase, IsAsciiLowercase>;

/// ASCII alphanumeric byte predicate alias: `'A'..='Z' | 'a'..='z' | '0'..='9'` (strictly equivalent to `u8::is_ascii_alphanumeric`, supports both by-value `u8` and `&u8`).
pub type IsAsciiAlphanumeric = OrFork<IsAsciiAlphabetic, IsAsciiDigit>;

/// ASCII hexadecimal digit byte predicate alias: `'0'..='9' | 'A'..='F' | 'a'..='f'` (strictly equivalent to `u8::is_ascii_hexdigit`, supports both by-value `u8` and `&u8`).
pub type IsAsciiHexdigit = OrFork<
    IsAsciiDigit,
    OrFork<
        ByRef<InRangeClosedClosed<Const<U8<b'A'>>, Const<U8<b'F'>>>>,
        ByRef<InRangeClosedClosed<Const<U8<b'a'>>, Const<U8<b'f'>>>>,
    >,
>;

/// ASCII control byte predicate alias: `0x00..=0x1F | 0x7F` (strictly equivalent to `u8::is_ascii_control`, supports both by-value `u8` and `&u8`).
pub type IsAsciiControl =
    OrFork<ByRef<InRangeClosedClosed<Const<U8<0x00>>, Const<U8<0x1F>>>>, EqByte<0x7F>>;

/// ASCII graphic byte predicate alias: `0x21..=0x7E` (strictly equivalent to `u8::is_ascii_graphic`, supports both by-value `u8` and `&u8`).
pub type IsAsciiGraphic = ByRef<InRangeClosedClosed<Const<U8<0x21>>, Const<U8<0x7E>>>>;

/// ASCII punctuation byte predicate alias: `0x21..=0x2F | 0x3A..=0x40 | 0x5B..=0x60 | 0x7B..=0x7E` (strictly equivalent to `u8::is_ascii_punctuation`, supports both by-value `u8` and `&u8`).
pub type IsAsciiPunctuation = OrFork<
    OrFork<
        ByRef<InRangeClosedClosed<Const<U8<0x21>>, Const<U8<0x2F>>>>,
        ByRef<InRangeClosedClosed<Const<U8<0x3A>>, Const<U8<0x40>>>>,
    >,
    OrFork<
        ByRef<InRangeClosedClosed<Const<U8<0x5B>>, Const<U8<0x60>>>>,
        ByRef<InRangeClosedClosed<Const<U8<0x7B>>, Const<U8<0x7E>>>>,
    >,
>;

/// ASCII whitespace byte predicate alias: `'\t' | '\n' | 0x0C | '\r' | ' '` (strictly equivalent to `u8::is_ascii_whitespace`, supports both by-value `u8` and `&u8`).
pub type IsAsciiWhitespace = OrFork<
    OrFork<EqByte<b'\t'>, EqByte<b'\n'>>,
    OrFork<EqByte<0x0C>, OrFork<EqByte<b'\r'>, EqByte<b' '>>>,
>;

/// Predicate alias checking that an entire text or byte sequence consists solely of 7-bit ASCII bytes (vacuously `true` for empty sequences).
pub type IsAsciiStr = AllBytes<IsAsciiByte>;

/// Predicate alias checking that a text or byte sequence has no leading or trailing ASCII whitespace (`O(1)`, inspects at most the first and last bytes; strictly equivalent to `str::trim_ascii() == s`; `true` for empty sequences).
///
/// Covers `str`, `String`, `[u8]`, `[u8; N]`, `Vec<u8>`, `CStr`, and arbitrary nested `Subset` layers;
/// on short-circuit failure, [`CheckErr::into_branch`](crate::subset::exact::CheckErr::into_branch) distinguishes leading whitespace (`OrBranch::First`) from trailing whitespace (`OrBranch::Second`).
pub type IsAsciiTrimmed = AndFork<
    Then<FirstByte, IsNoneOr<Not<IsAsciiWhitespace>>>,
    Then<LastByte, IsNoneOr<Not<IsAsciiWhitespace>>>,
>;

/// Predicate alias checking that an entire text or byte sequence contains no ASCII uppercase letters (`AllBytes<Not<IsAsciiUppercase>>`; vacuously `true` for empty sequences).
///
/// Suitable for validating lowercase-normalized identifiers or language tags (allows caseless characters like digits `0-9` and hyphens `'-'`, without falsely rejecting `"1996"` or `"ca-1"`).
pub type NoAsciiUppercase = AllBytes<Not<IsAsciiUppercase>>;

/// Predicate alias checking that an entire text or byte sequence contains no ASCII lowercase letters (`AllBytes<Not<IsAsciiLowercase>>`; vacuously `true` for empty sequences).
///
/// Suitable for validating uppercase-normalized region codes or constants (allows caseless characters like digits `0-9`, without falsely rejecting `"419"`).
pub type NoAsciiLowercase = AllBytes<Not<IsAsciiLowercase>>;

// ============================================================================
// 2. Pure ASCII case-conversion operators (by-value `u8`/`char` and `&T` via `HasView` + `HasBase`)
// ============================================================================

/// Base-carrier pure ASCII case-conversion protocol (built-in for `u8` and `char`; automatically penetrates `&&T`, `Box`, and arbitrary nested `Subset` layers).
///
/// # Safety
///
/// Implementors must guarantee that conversions always terminate, are deterministic, and have no side effects.
pub unsafe trait BaseToAsciiCase: IsBase {
    /// Output scalar type of the conversion.
    type Output;

    /// Converts to ASCII lowercase.
    #[must_use]
    fn to_ascii_lowercase_base(&self) -> Self::Output;

    /// Converts to ASCII uppercase.
    #[must_use]
    fn to_ascii_uppercase_base(&self) -> Self::Output;
}

// SAFETY: `u8::to_ascii_lowercase` / `to_ascii_uppercase` are pure scalar bitwise operations.
unsafe impl BaseToAsciiCase for u8 {
    type Output = Self;

    #[inline]
    fn to_ascii_lowercase_base(&self) -> Self {
        self.to_ascii_lowercase()
    }

    #[inline]
    fn to_ascii_uppercase_base(&self) -> Self {
        self.to_ascii_uppercase()
    }
}

// SAFETY: `char::to_ascii_lowercase` / `to_ascii_uppercase` are pure scalar conversions.
unsafe impl BaseToAsciiCase for char {
    type Output = Self;

    #[inline]
    fn to_ascii_lowercase_base(&self) -> Self {
        self.to_ascii_lowercase()
    }

    #[inline]
    fn to_ascii_uppercase_base(&self) -> Self {
        self.to_ascii_uppercase()
    }
}

/// Pure ASCII-to-lowercase operator: accepts by-value `u8`/`char` and any shared reference `&T` projecting to a `u8`/`char` base view (including nested `Subset` / `Box` / `&&T`).
#[derive(Debug)]
pub struct ToAsciiLowercase(());

/// Pure ASCII-to-uppercase operator: accepts by-value `u8`/`char` and any shared reference `&T` projecting to a `u8`/`char` base view (including nested `Subset` / `Box` / `&&T`).
#[derive(Debug)]
pub struct ToAsciiUppercase(());

// SAFETY: `u8::to_ascii_lowercase` is a pure scalar bitwise operation, terminating and side-effect free.
unsafe impl PureFunc<u8> for ToAsciiLowercase {
    type Output = u8;

    #[inline]
    fn call(input: u8) -> u8 {
        input.to_ascii_lowercase()
    }
}

// SAFETY: `char::to_ascii_lowercase` is a pure scalar conversion, terminating and side-effect free.
unsafe impl PureFunc<char> for ToAsciiLowercase {
    type Output = char;

    #[inline]
    fn call(input: char) -> char {
        input.to_ascii_lowercase()
    }
}

// SAFETY: Reduces via `HasView` and `HasBase` to a `BaseToAsciiCase` base carrier before performing pure scalar conversion.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for ToAsciiLowercase
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseToAsciiCase,
{
    type Output = <<T::View as HasBase>::Base as BaseToAsciiCase>::Output;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseToAsciiCase>::to_ascii_lowercase_base(
            input.view().as_base(),
        )
    }
}

// SAFETY: `u8::to_ascii_uppercase` is a pure scalar bitwise operation, terminating and side-effect free.
unsafe impl PureFunc<u8> for ToAsciiUppercase {
    type Output = u8;

    #[inline]
    fn call(input: u8) -> u8 {
        input.to_ascii_uppercase()
    }
}

// SAFETY: `char::to_ascii_uppercase` is a pure scalar conversion, terminating and side-effect free.
unsafe impl PureFunc<char> for ToAsciiUppercase {
    type Output = char;

    #[inline]
    fn call(input: char) -> char {
        input.to_ascii_uppercase()
    }
}

// SAFETY: Reduces via `HasView` and `HasBase` to a `BaseToAsciiCase` base carrier before performing pure scalar conversion.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for ToAsciiUppercase
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseToAsciiCase,
{
    type Output = <<T::View as HasBase>::Base as BaseToAsciiCase>::Output;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseToAsciiCase>::to_ascii_uppercase_base(
            input.view().as_base(),
        )
    }
}

// ============================================================================
// 3. Pure byte-slice projection `AsBytes` (`&str` / `&CStr` / `&SliceView<u8>` / `&ArrayView<u8, N>` -> `&SliceView<u8>`)
// ============================================================================

/// Zero-copy base-view byte-slice projection protocol: uniformly reduces `str` / [`CStr`](core::ffi::CStr) / `SliceView<u8>` / `ArrayView<u8, N>` to `&'a SliceView<u8>`.
///
/// # Safety
///
/// Implementors must guarantee that the returned slice exposes only a stable, immutable logical byte view, always terminates, and has no side effects.
pub unsafe trait BaseAsBytes: IsBase {
    /// Zero-copy projection to a canonical byte-slice view.
    #[must_use]
    fn as_byte_slice_view(&self) -> &SliceView<u8>;
}

// SAFETY: `str::as_bytes` exposes the underlying immutable UTF-8 byte view.
unsafe impl BaseAsBytes for str {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        SliceView::from_slice(self.as_bytes())
    }
}

// SAFETY: `CStr::to_bytes` exposes the immutable valid byte view excluding the trailing NUL (matching `Len`, `BaseIterBytes`, and `BaseSplitByte`).
unsafe impl BaseAsBytes for core::ffi::CStr {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        SliceView::from_slice(self.to_bytes())
    }
}

// SAFETY: Idempotent identity return.
unsafe impl BaseAsBytes for SliceView<u8> {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        self
    }
}

// SAFETY: Zero-copy projection from a fixed-length byte array to a canonical byte-slice view.
unsafe impl<const N: usize> BaseAsBytes for ArrayView<u8, N> {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        self.as_slice_view()
    }
}

/// Pure byte-slice projection operator: `&'a T -> &'a SliceView<u8>` (automatically penetrates `str` / `String` / `[u8]` / `[u8; N]` / `Vec<u8>` and arbitrary nested `Subset` layers).
#[derive(Debug)]
pub struct AsBytes(());

// SAFETY: Reduces to the base view via `HasView` and `HasBase`, then delegates to `BaseAsBytes`; terminating, allocation-free, and respects the view firewall.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for AsBytes
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseAsBytes,
{
    type Output = &'a SliceView<u8>;

    #[inline]
    fn call(input: &'a T) -> &'a SliceView<u8> {
        <<T::View as HasBase>::Base as BaseAsBytes>::as_byte_slice_view(input.view().as_base())
    }
}

// ============================================================================
// 4. ASCII case-insensitive equivalence (`EqIgnoreAsciiCaseRef` <=> `NeIgnoreAsciiCaseRef`)
// ============================================================================

/// Dual-base ASCII case-insensitive equivalence protocol: covers `u8`, `char`, and cross-comparison across any byte-slice/string base views;
/// enforces bidirectional symmetric implementations at compile time via the coinductive supertrait bound `where RBase: BaseEqIgnoreAsciiCase<Self>`.
///
/// # Safety
///
/// Implementors must guarantee termination, absence of side effects, no reading of non-exclusive mutable state, and equivalence relation laws (reflexive, symmetric, transitive).
pub unsafe trait BaseEqIgnoreAsciiCase<RBase: ?Sized>: IsBase
where
    RBase: BaseEqIgnoreAsciiCase<Self>,
{
    /// Compares two base views for equivalence ignoring ASCII case.
    #[must_use]
    fn eq_ignore_ascii_case(&self, other: &RBase) -> bool;
}

// SAFETY: `u8::eq_ignore_ascii_case` is a pure scalar equivalence relation.
unsafe impl BaseEqIgnoreAsciiCase<u8> for u8 {
    #[inline]
    fn eq_ignore_ascii_case(&self, other: &u8) -> bool {
        self.eq_ignore_ascii_case(other)
    }
}

// SAFETY: `char::eq_ignore_ascii_case` is a pure scalar equivalence relation.
unsafe impl BaseEqIgnoreAsciiCase<char> for char {
    #[inline]
    fn eq_ignore_ascii_case(&self, other: &char) -> bool {
        self.eq_ignore_ascii_case(other)
    }
}

// SAFETY: Byte-by-byte `eq_ignore_ascii_case` on byte slices is reflexive, symmetric, transitive, terminating, and side-effect free.
unsafe impl<L: ?Sized + BaseAsBytes, R: ?Sized + BaseAsBytes> BaseEqIgnoreAsciiCase<R> for L {
    #[inline]
    fn eq_ignore_ascii_case(&self, other: &R) -> bool {
        self.as_byte_slice_view()
            .as_raw_slice()
            .eq_ignore_ascii_case(other.as_byte_slice_view().as_raw_slice())
    }
}

/// ASCII case-insensitive equality leaf predicate: `((a, b): (&'a L, &'b R)) -> bool` (negation: [`NeIgnoreAsciiCaseRef`]).
///
/// Automatically penetrates `&T` / `String` / `Vec<u8>` / `[u8; N]` / `SliceView<u8>` / `str` / nested `Subset` layers;
/// pairs with [`IterAllDistinct`](crate::func::iter::IterAllDistinct) for zero-`unsafe` case-insensitive uniqueness checks.
#[derive(Debug)]
pub struct EqIgnoreAsciiCaseRef(());

/// ASCII case-insensitive inequality leaf predicate: `((a, b): (&'a L, &'b R)) -> bool` (negation: [`EqIgnoreAsciiCaseRef`]).
#[derive(Debug)]
pub struct NeIgnoreAsciiCaseRef(());

// SAFETY: Reduces both sides to base views via `HasView` and `HasBase`, then delegates to `BaseEqIgnoreAsciiCase`; terminating and side-effect free.
unsafe impl<'a, 'b, L: ?Sized + HasView, R: ?Sized + HasView> PureFunc<(&'a L, &'b R)>
    for EqIgnoreAsciiCaseRef
where
    L::View: HasBase,
    R::View: HasBase,
    <L::View as HasBase>::Base: BaseEqIgnoreAsciiCase<<R::View as HasBase>::Base>,
    <R::View as HasBase>::Base: BaseEqIgnoreAsciiCase<<L::View as HasBase>::Base>,
{
    type Output = bool;

    #[inline]
    fn call((lhs, rhs): (&'a L, &'b R)) -> bool {
        <<L::View as HasBase>::Base as BaseEqIgnoreAsciiCase<<R::View as HasBase>::Base>>::eq_ignore_ascii_case(
            lhs.view().as_base(),
            rhs.view().as_base(),
        )
    }
}

// SAFETY: Shares the exact input domain of `EqIgnoreAsciiCaseRef` with strictly complementary truth values.
unsafe impl<'a, 'b, L: ?Sized + HasView, R: ?Sized + HasView> PureFunc<(&'a L, &'b R)>
    for NeIgnoreAsciiCaseRef
where
    L::View: HasBase,
    R::View: HasBase,
    <L::View as HasBase>::Base: BaseEqIgnoreAsciiCase<<R::View as HasBase>::Base>,
    <R::View as HasBase>::Base: BaseEqIgnoreAsciiCase<<L::View as HasBase>::Base>,
{
    type Output = bool;

    #[inline]
    fn call((lhs, rhs): (&'a L, &'b R)) -> bool {
        !<<L::View as HasBase>::Base as BaseEqIgnoreAsciiCase<<R::View as HasBase>::Base>>::eq_ignore_ascii_case(
            lhs.view().as_base(),
            rhs.view().as_base(),
        )
    }
}

// SAFETY: Strictly involutive complement.
unsafe impl HasNot for EqIgnoreAsciiCaseRef {
    type Not = NeIgnoreAsciiCaseRef;
}

// SAFETY: Strictly involutive complement.
unsafe impl HasNot for NeIgnoreAsciiCaseRef {
    type Not = EqIgnoreAsciiCaseRef;
}

/// Pair reference-projection ASCII case-insensitive equality alias (aligned with `func::cmp::EqRefPair`).
pub type EqIgnoreAsciiCaseRefPair<F, G> = Then<MapPair<F, G>, EqIgnoreAsciiCaseRef>;
/// Pair reference-projection ASCII case-insensitive inequality alias (aligned with `func::cmp::NeRefPair`).
pub type NeIgnoreAsciiCaseRefPair<F, G> = Then<MapPair<F, G>, NeIgnoreAsciiCaseRef>;
/// Single-input forked reference-projection ASCII case-insensitive equality alias (aligned with `func::cmp::EqRefFork`).
pub type EqIgnoreAsciiCaseRefFork<F, G> = Then<Fork<F, G>, EqIgnoreAsciiCaseRef>;
/// Single-input forked reference-projection ASCII case-insensitive inequality alias (aligned with `func::cmp::NeRefFork`).
pub type NeIgnoreAsciiCaseRefFork<F, G> = Then<Fork<F, G>, NeIgnoreAsciiCaseRef>;
/// ASCII case-insensitive equality alias against a nullary constant operator `C`.
pub type EqIgnoreAsciiCaseConst<C> =
    Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<EqIgnoreAsciiCaseRef>>>;
/// ASCII case-insensitive inequality alias against a nullary constant operator `C`.
pub type NeIgnoreAsciiCaseConst<C> =
    Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<NeIgnoreAsciiCaseRef>>>;

#[cfg(test)]
mod tests {
    use crate::func::constant::{Const, U8};
    use crate::func::iter::{IterAllDistinct, SplitByte};
    use crate::func::wire::single::Then;
    use crate::pure::func::PureFunc;
    use crate::pure::pred::Not;

    use super::{
        AsBytes, EqByte, EqIgnoreAsciiCaseConst, EqIgnoreAsciiCaseRef, IsAsciiAlphabetic,
        IsAsciiAlphanumeric, IsAsciiByte, IsAsciiControl, IsAsciiDigit, IsAsciiGraphic,
        IsAsciiHexdigit, IsAsciiLowercase, IsAsciiPunctuation, IsAsciiStr, IsAsciiTrimmed,
        IsAsciiUppercase, IsAsciiWhitespace, NeByte, NeIgnoreAsciiCaseConst, NeIgnoreAsciiCaseRef,
        NoAsciiLowercase, NoAsciiUppercase, ToAsciiLowercase, ToAsciiUppercase,
    };

    #[test]
    fn all_11_ascii_range_aliases_match_std_u8_on_all_256_bytes() {
        for b in 0_u8..=255_u8 {
            assert_eq!(IsAsciiByte::call(&b), b.is_ascii(), "byte {b}");
            assert_eq!(IsAsciiByte::call(b), b.is_ascii(), "val byte {b}");
            assert_eq!(IsAsciiDigit::call(&b), b.is_ascii_digit(), "byte {b}");
            assert_eq!(IsAsciiDigit::call(b), b.is_ascii_digit(), "val byte {b}");
            assert_eq!(
                IsAsciiUppercase::call(&b),
                b.is_ascii_uppercase(),
                "byte {b}"
            );
            assert_eq!(
                IsAsciiUppercase::call(b),
                b.is_ascii_uppercase(),
                "val byte {b}"
            );
            assert_eq!(
                IsAsciiLowercase::call(&b),
                b.is_ascii_lowercase(),
                "byte {b}"
            );
            assert_eq!(
                IsAsciiLowercase::call(b),
                b.is_ascii_lowercase(),
                "val byte {b}"
            );
            assert_eq!(
                IsAsciiAlphabetic::call(&b),
                b.is_ascii_alphabetic(),
                "byte {b}"
            );
            assert_eq!(
                IsAsciiAlphabetic::call(b),
                b.is_ascii_alphabetic(),
                "val byte {b}"
            );
            assert_eq!(
                IsAsciiAlphanumeric::call(&b),
                b.is_ascii_alphanumeric(),
                "byte {b}"
            );
            assert_eq!(
                IsAsciiAlphanumeric::call(b),
                b.is_ascii_alphanumeric(),
                "val byte {b}"
            );
            assert_eq!(IsAsciiHexdigit::call(&b), b.is_ascii_hexdigit(), "byte {b}");
            assert_eq!(
                IsAsciiHexdigit::call(b),
                b.is_ascii_hexdigit(),
                "val byte {b}"
            );
            assert_eq!(IsAsciiControl::call(&b), b.is_ascii_control(), "byte {b}");
            assert_eq!(
                IsAsciiControl::call(b),
                b.is_ascii_control(),
                "val byte {b}"
            );
            assert_eq!(IsAsciiGraphic::call(&b), b.is_ascii_graphic(), "byte {b}");
            assert_eq!(
                IsAsciiGraphic::call(b),
                b.is_ascii_graphic(),
                "val byte {b}"
            );
            assert_eq!(
                IsAsciiPunctuation::call(&b),
                b.is_ascii_punctuation(),
                "byte {b}"
            );
            assert_eq!(
                IsAsciiPunctuation::call(b),
                b.is_ascii_punctuation(),
                "val byte {b}"
            );
            assert_eq!(
                IsAsciiWhitespace::call(&b),
                b.is_ascii_whitespace(),
                "byte {b}"
            );
            assert_eq!(
                IsAsciiWhitespace::call(b),
                b.is_ascii_whitespace(),
                "val byte {b}"
            );
        }
        // Directly chain by-value `IsAsciiLowercase` after case conversion (without manual `ByRef`) and decompose exact proof
        assert!(Then::<ToAsciiLowercase, IsAsciiLowercase>::call(&b'A'));
        assert!(!Then::<ToAsciiLowercase, IsAsciiLowercase>::call(&b'9'));
        let proof = crate::subset::Subset::<IsAsciiAlphabetic, u8>::try_prove_val(b'z')
            .expect("lowercase ascii byte");
        assert!(matches!(
            proof.into_branch(),
            crate::subset::exact::OrBranch::Second(_)
        ));
    }

    #[test]
    fn ascii_conversion_as_bytes_and_eq_ignore_case_work() {
        type DistinctIgnoreCase = Then<SplitByte<b'-'>, IterAllDistinct<EqIgnoreAsciiCaseRef>>;

        let _: fn(Not<EqIgnoreAsciiCaseRef>) -> NeIgnoreAsciiCaseRef = |x| x;
        let _: fn(Not<NeIgnoreAsciiCaseRef>) -> EqIgnoreAsciiCaseRef = |x| x;

        assert_eq!(ToAsciiLowercase::call(&b'Z'), b'z');
        assert_eq!(ToAsciiLowercase::call(b'A'), b'a');
        assert_eq!(ToAsciiUppercase::call(&b'm'), b'M');
        assert_eq!(ToAsciiLowercase::call('X'), 'x');
        assert_eq!(ToAsciiUppercase::call(&'y'), 'Y');
        let sub_b = crate::subset::Subset::<IsAsciiUppercase, u8>::try_from_val(b'K').expect("K");
        assert_eq!(ToAsciiLowercase::call(&sub_b), b'k');
        assert_eq!(ToAsciiUppercase::call(&&b'q'), b'Q');

        assert!(IsAsciiStr::call("zh-Hans-CN"));
        assert!(!IsAsciiStr::call("中文"));
        assert!(NoAsciiUppercase::call("ca-gregory-1996"));
        assert!(!NoAsciiUppercase::call("ca-Gregory-1996"));
        assert!(NoAsciiLowercase::call("US-419"));
        assert!(!NoAsciiLowercase::call("Us-419"));
        assert_eq!(AsBytes::call("abc").len(), 3);
        assert_eq!(AsBytes::call(c"abc").len(), 3);
        assert!(EqIgnoreAsciiCaseRef::call((c"En-Us", "en-us")));

        assert!(EqIgnoreAsciiCaseRef::call((&b'x', &b'X')));
        assert!(NeIgnoreAsciiCaseRef::call((&b'x', &b'y')));
        assert!(EqIgnoreAsciiCaseConst::<Const<U8<b'x'>>>::call(&b'X'));
        assert!(NeIgnoreAsciiCaseConst::<Const<U8<b'x'>>>::call(&b'u'));
        assert!(EqIgnoreAsciiCaseRef::call(("En-Us", &b"en-us"[..])));

        assert!(DistinctIgnoreCase::call("en-fonipa-nedis"));
        assert!(!DistinctIgnoreCase::call("en-FonIPA-nedis-fonipa"));

        // `EqByte` / `NeByte` support both by-value `u8` and shared `&u8` and are strict complements
        let _: fn(Not<EqByte<b'-'>>) -> NeByte<b'-'> = |x| x;
        let _: fn(Not<NeByte<b'-'>>) -> EqByte<b'-'> = |x| x;
        assert!(EqByte::<b'-'>::call(b'-'));
        assert!(EqByte::<b'-'>::call(&b'-'));
        assert!(NeByte::<b'-'>::call(b'_'));
        assert!(NeByte::<b'-'>::call(&b'_'));
        assert!(crate::subset::Subset::<EqByte<b'A'>, u8>::try_from_val(b'A').is_ok());

        // `IsAsciiTrimmed` O(1) validation (distinguishes leading vs trailing ASCII whitespace, supports `str` and `[u8]`, does not misclassify non-ASCII Unicode whitespace)
        assert!(IsAsciiTrimmed::call(""));
        assert!(IsAsciiTrimmed::call("a b"));
        assert!(IsAsciiTrimmed::call("\u{3000}abc"));
        assert!(IsAsciiTrimmed::call(&b"ok"[..]));
        assert!(!IsAsciiTrimmed::call(" abc"));
        assert!(!IsAsciiTrimmed::call("abc\n"));
        assert!(!IsAsciiTrimmed::call(&b"\tabc"[..]));
        let err_lead = crate::subset::Subset::<IsAsciiTrimmed, str>::try_from_ref(" abc")
            .expect_err("leading ascii ws");
        assert!(matches!(
            err_lead.into_branch(),
            crate::subset::exact::OrBranch::First(_)
        ));
        let err_trail = crate::subset::Subset::<IsAsciiTrimmed, str>::try_from_ref("abc ")
            .expect_err("trailing ascii ws");
        assert!(matches!(
            err_trail.into_branch(),
            crate::subset::exact::OrBranch::Second(_)
        ));
    }
}
