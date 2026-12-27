//! `char` classification and text whitespace-boundary predicates:
//! - All 11 ASCII `char` classification predicates, [`EqChar<C>`] / [`NeChar<C>`], and the `O(1)` leading/trailing whitespace check [`IsTrimmed`] are **fully transparent white-box aliases**,
//!   compatible with both by-value `char` (directly usable in `AllChars<IsAsciiDigitChar>` / `Then<FirstChar, IsSomeAnd<IsAsciiDigitChar>>`) and shared `&char` / `&Subset<P, char>`;
//! - All 7 Unicode character classification predicates (backed by Unicode code-point tables) are provided as paired [`HasNot`] leaf predicates, likewise supporting both by-value `char` and shared `&T`.

use crate::func::branch::IsNoneOr;
use crate::func::cmp::{EqConst, InRangeClosedClosed, NeConst};
use crate::func::constant::{Char, Const};
use crate::func::iter::AllChars;
use crate::func::logic::{AndFork, OrFork};
use crate::func::slice::{FirstChar, LastChar};
use crate::func::wire::single::{ByRef, Then};
use crate::pure::func::PureFunc;
use crate::pure::pred::HasNot;
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;

// ============================================================================
// 1. Character constant equality and white-box range ASCII `char` classification predicates (supports both by-value `char` and `&char`)
// ============================================================================

/// Predicate alias checking that a character equals compile-time constant `C` (supports by-value `char`, shared `&char`, and any refinement subset projecting to a `char` view; negation: [`NeChar<C>`]).
pub type EqChar<const C: char> = ByRef<EqConst<Const<Char<C>>>>;

/// Predicate alias checking that a character does not equal compile-time constant `C` (supports by-value `char`, shared `&char`, and any refinement subset projecting to a `char` view; negation: [`EqChar<C>`]).
pub type NeChar<const C: char> = ByRef<NeConst<Const<Char<C>>>>;

/// ASCII character predicate alias: `'\x00'..='\x7F'` (strictly equivalent to `char::is_ascii`, supports both by-value `char` and `&char`).
pub type IsAsciiChar = ByRef<InRangeClosedClosed<Const<Char<'\x00'>>, Const<Char<'\x7F'>>>>;

/// ASCII decimal digit character predicate alias: `'0'..='9'` (strictly equivalent to `char::is_ascii_digit`, supports both by-value `char` and `&char`).
pub type IsAsciiDigitChar = ByRef<InRangeClosedClosed<Const<Char<'0'>>, Const<Char<'9'>>>>;

/// ASCII uppercase letter character predicate alias: `'A'..='Z'` (strictly equivalent to `char::is_ascii_uppercase`, supports both by-value `char` and `&char`).
pub type IsAsciiUppercaseChar = ByRef<InRangeClosedClosed<Const<Char<'A'>>, Const<Char<'Z'>>>>;

/// ASCII lowercase letter character predicate alias: `'a'..='z'` (strictly equivalent to `char::is_ascii_lowercase`, supports both by-value `char` and `&char`).
pub type IsAsciiLowercaseChar = ByRef<InRangeClosedClosed<Const<Char<'a'>>, Const<Char<'z'>>>>;

/// ASCII alphabetic character predicate alias: `'A'..='Z' | 'a'..='z'` (strictly equivalent to `char::is_ascii_alphabetic`, supports both by-value `char` and `&char`).
pub type IsAsciiAlphabeticChar = OrFork<IsAsciiUppercaseChar, IsAsciiLowercaseChar>;

/// ASCII alphanumeric character predicate alias: `'A'..='Z' | 'a'..='z' | '0'..='9'` (strictly equivalent to `char::is_ascii_alphanumeric`, supports both by-value `char` and `&char`).
pub type IsAsciiAlphanumericChar = OrFork<IsAsciiAlphabeticChar, IsAsciiDigitChar>;

/// ASCII hexadecimal digit character predicate alias: `'0'..='9' | 'A'..='F' | 'a'..='f'` (strictly equivalent to `char::is_ascii_hexdigit`, supports both by-value `char` and `&char`).
pub type IsAsciiHexdigitChar = OrFork<
    IsAsciiDigitChar,
    OrFork<
        ByRef<InRangeClosedClosed<Const<Char<'A'>>, Const<Char<'F'>>>>,
        ByRef<InRangeClosedClosed<Const<Char<'a'>>, Const<Char<'f'>>>>,
    >,
>;

/// ASCII control character predicate alias: `'\x00'..='\x1F' | '\x7F'` (strictly equivalent to `char::is_ascii_control`, supports both by-value `char` and `&char`).
pub type IsAsciiControlChar =
    OrFork<ByRef<InRangeClosedClosed<Const<Char<'\x00'>>, Const<Char<'\x1F'>>>>, EqChar<'\x7F'>>;

/// ASCII graphic character predicate alias: `'\x21'..='\x7E'` (strictly equivalent to `char::is_ascii_graphic`, supports both by-value `char` and `&char`).
pub type IsAsciiGraphicChar = ByRef<InRangeClosedClosed<Const<Char<'\x21'>>, Const<Char<'\x7E'>>>>;

/// ASCII punctuation character predicate alias (strictly equivalent to `char::is_ascii_punctuation`, supports both by-value `char` and `&char`).
pub type IsAsciiPunctuationChar = OrFork<
    OrFork<
        ByRef<InRangeClosedClosed<Const<Char<'\x21'>>, Const<Char<'\x2F'>>>>,
        ByRef<InRangeClosedClosed<Const<Char<'\x3A'>>, Const<Char<'\x40'>>>>,
    >,
    OrFork<
        ByRef<InRangeClosedClosed<Const<Char<'\x5B'>>, Const<Char<'\x60'>>>>,
        ByRef<InRangeClosedClosed<Const<Char<'\x7B'>>, Const<Char<'\x7E'>>>>,
    >,
>;

/// ASCII whitespace character predicate alias: `'\t' | '\n' | '\x0C' | '\r' | ' '` (strictly equivalent to `char::is_ascii_whitespace`, supports both by-value `char` and `&char`).
pub type IsAsciiWhitespaceChar = OrFork<
    OrFork<EqChar<'\t'>, EqChar<'\n'>>,
    OrFork<EqChar<'\x0C'>, OrFork<EqChar<'\r'>, EqChar<' '>>>,
>;

// ============================================================================
// 2. Paired Unicode `char` classification leaf predicates (supports both `&char` and by-value `char`)
// ============================================================================

macro_rules! define_unicode_char_pred_pair {
    ($(
        $(#[$pos_meta:meta])* $Pos:ident <=> $(#[$neg_meta:meta])* $Neg:ident : $method:ident
    ),+ $(,)?) => {
        $(
            $(#[$pos_meta])*
            #[derive(Debug)]
            pub struct $Pos(());

            $(#[$neg_meta])*
            #[derive(Debug)]
            pub struct $Neg(());

            // SAFETY: `char::$method` is a pure static Unicode code-point table lookup: terminating, deterministic, and side-effect free.
            unsafe impl PureFunc<char> for $Pos {
                type Output = bool;
                #[inline]
                fn call(c: char) -> bool {
                    c.$method()
                }
            }

            // SAFETY: Reduces via `HasView` and `HasBase` to a `char` base view, automatically penetrating `&&char`, `Box<char>`, and arbitrary nested `Subset` layers.
            unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for $Pos
            where
                T::View: HasBase<Base = char>,
            {
                type Output = bool;
                #[inline]
                fn call(c: &'a T) -> bool {
                    (*c.view().as_base()).$method()
                }
            }

            // SAFETY: Shares the exact input domain of `$Pos` with strictly complementary boolean outputs.
            unsafe impl PureFunc<char> for $Neg {
                type Output = bool;
                #[inline]
                fn call(c: char) -> bool {
                    !c.$method()
                }
            }

            // SAFETY: Strictly complementary to the shared-reference penetration impl of `$Pos`.
            unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for $Neg
            where
                T::View: HasBase<Base = char>,
            {
                type Output = bool;
                #[inline]
                fn call(c: &'a T) -> bool {
                    !(*c.view().as_base()).$method()
                }
            }

            // SAFETY: Strictly involutive complement.
            unsafe impl HasNot for $Pos {
                type Not = $Neg;
            }

            // SAFETY: Strictly involutive complement.
            unsafe impl HasNot for $Neg {
                type Not = $Pos;
            }
        )+
    };
}

define_unicode_char_pred_pair!(
    /// Unicode alphabetic character predicate (`char::is_alphabetic`; negation: [`NotUnicodeAlphabetic`]).
    IsUnicodeAlphabetic <=>
    /// Non-Unicode-alphabetic character predicate (negation: [`IsUnicodeAlphabetic`]).
    NotUnicodeAlphabetic : is_alphabetic,

    /// Unicode lowercase letter predicate (`char::is_lowercase`; negation: [`NotUnicodeLowercase`]).
    ///
    /// Follows Unicode `DerivedCoreProperties::Lowercase` (covering bicameral scripts such as Latin, Cyrillic, and Greek);
    /// digits, CJK ideographs, punctuation, and unicameral scripts return `false`. Mutually exclusive with, rather than complementary to, [`IsUnicodeUppercase`].
    IsUnicodeLowercase <=>
    /// Non-Unicode-lowercase character predicate (negation: [`IsUnicodeLowercase`]).
    NotUnicodeLowercase : is_lowercase,

    /// Unicode uppercase letter predicate (`char::is_uppercase`; negation: [`NotUnicodeUppercase`]).
    ///
    /// Follows Unicode `DerivedCoreProperties::Uppercase` (covering bicameral scripts such as Latin, Cyrillic, and Greek);
    /// digits, CJK ideographs (including Chinese financial numerals), punctuation, and unicameral scripts return `false`. Mutually exclusive with, rather than complementary to, [`IsUnicodeLowercase`].
    IsUnicodeUppercase <=>
    /// Non-Unicode-uppercase character predicate (negation: [`IsUnicodeUppercase`]).
    NotUnicodeUppercase : is_uppercase,

    /// Unicode numeric character predicate (`char::is_numeric`; negation: [`NotUnicodeNumeric`]).
    IsUnicodeNumeric <=>
    /// Non-Unicode-numeric character predicate (negation: [`IsUnicodeNumeric`]).
    NotUnicodeNumeric : is_numeric,

    /// Unicode alphanumeric character predicate (`char::is_alphanumeric`; negation: [`NotUnicodeAlphanumeric`]).
    IsUnicodeAlphanumeric <=>
    /// Non-Unicode-alphanumeric character predicate (negation: [`IsUnicodeAlphanumeric`]).
    NotUnicodeAlphanumeric : is_alphanumeric,

    /// Unicode whitespace character predicate (`char::is_whitespace`; negation: [`NotUnicodeWhitespace`]).
    IsUnicodeWhitespace <=>
    /// Non-Unicode-whitespace character predicate (negation: [`IsUnicodeWhitespace`]).
    NotUnicodeWhitespace : is_whitespace,

    /// Unicode control character predicate (`char::is_control`; negation: [`NotUnicodeControl`]).
    IsUnicodeControl <=>
    /// Non-Unicode-control character predicate (negation: [`IsUnicodeControl`]).
    NotUnicodeControl : is_control,
);

/// Predicate alias checking that an entire text contains no Unicode uppercase characters (`AllChars<NotUnicodeUppercase>`; vacuously `true` for empty strings).
///
/// Allows lowercase letters, digits, CJK ideographs, punctuation, and other caseless characters, accurately expressing "no uppercase letter occurs in the text".
///
/// **Unicode Titlecase (`Lt`) note**: A few Unicode titlecase digraphs (such as `'ǅ'`, `U+01C5`) belong to neither `Uppercase` nor `Lowercase`,
/// so they satisfy both `NoUnicodeUppercase` and `NoUnicodeLowercase` (do not equate this directly with being a fixed point of `to_lowercase()`).
pub type NoUnicodeUppercase = AllChars<NotUnicodeUppercase>;

/// Predicate alias checking that an entire text contains no Unicode lowercase characters (`AllChars<NotUnicodeLowercase>`; vacuously `true` for empty strings).
///
/// Allows uppercase letters, digits, CJK ideographs, punctuation, and other caseless characters, accurately expressing "no lowercase letter occurs in the text";
/// as with [`NoUnicodeUppercase`], Unicode titlecase characters (`Lt`, e.g., `'ǅ'`) are not classified as lowercase either.
pub type NoUnicodeLowercase = AllChars<NotUnicodeLowercase>;

/// Predicate alias checking that a UTF-8 text has no leading or trailing Unicode whitespace (`O(1)`, decodes at most the first and last code points; strictly equivalent to `str::trim() == s`; `true` for empty strings).
///
/// On short-circuit failure, [`CheckErr::into_branch`](crate::subset::exact::CheckErr::into_branch) distinguishes leading whitespace (`OrBranch::First`) from trailing whitespace (`OrBranch::Second`);
/// if you only need ASCII whitespace boundary checks and also want `[u8]` byte-slice support, use [`IsAsciiTrimmed`](crate::func::ascii::IsAsciiTrimmed).
pub type IsTrimmed = AndFork<
    Then<FirstChar, IsNoneOr<NotUnicodeWhitespace>>,
    Then<LastChar, IsNoneOr<NotUnicodeWhitespace>>,
>;

#[cfg(test)]
mod tests {
    use crate::func::iter::AllChars;
    use crate::func::wire::single::ByRef;
    use crate::pure::func::PureFunc;
    use crate::pure::pred::Not;

    use super::{
        EqChar, IsAsciiAlphabeticChar, IsAsciiAlphanumericChar, IsAsciiChar, IsAsciiControlChar,
        IsAsciiDigitChar, IsAsciiGraphicChar, IsAsciiHexdigitChar, IsAsciiLowercaseChar,
        IsAsciiPunctuationChar, IsAsciiUppercaseChar, IsAsciiWhitespaceChar, IsTrimmed,
        IsUnicodeAlphabetic, IsUnicodeAlphanumeric, IsUnicodeControl, IsUnicodeLowercase,
        IsUnicodeNumeric, IsUnicodeUppercase, IsUnicodeWhitespace, NeChar, NoUnicodeLowercase,
        NoUnicodeUppercase, NotUnicodeAlphabetic, NotUnicodeLowercase, NotUnicodeUppercase,
    };

    #[test]
    fn ascii_char_range_aliases_match_std_char() {
        let _: fn(Not<EqChar<'a'>>) -> NeChar<'a'> = |x| x;
        let _: fn(Not<NeChar<'a'>>) -> EqChar<'a'> = |x| x;

        for b in 0_u8..=127_u8 {
            let c = char::from(b);
            // Verify bidirectional symmetry across shared `&char` and by-value `char`
            assert_eq!(IsAsciiChar::call(&c), c.is_ascii());
            assert_eq!(IsAsciiChar::call(c), c.is_ascii());
            assert_eq!(IsAsciiDigitChar::call(&c), c.is_ascii_digit());
            assert_eq!(IsAsciiDigitChar::call(c), c.is_ascii_digit());
            assert_eq!(IsAsciiUppercaseChar::call(&c), c.is_ascii_uppercase());
            assert_eq!(IsAsciiUppercaseChar::call(c), c.is_ascii_uppercase());
            assert_eq!(IsAsciiLowercaseChar::call(&c), c.is_ascii_lowercase());
            assert_eq!(IsAsciiLowercaseChar::call(c), c.is_ascii_lowercase());
            assert_eq!(IsAsciiAlphabeticChar::call(&c), c.is_ascii_alphabetic());
            assert_eq!(IsAsciiAlphabeticChar::call(c), c.is_ascii_alphabetic());
            assert_eq!(IsAsciiAlphanumericChar::call(&c), c.is_ascii_alphanumeric());
            assert_eq!(IsAsciiAlphanumericChar::call(c), c.is_ascii_alphanumeric());
            assert_eq!(IsAsciiHexdigitChar::call(&c), c.is_ascii_hexdigit());
            assert_eq!(IsAsciiHexdigitChar::call(c), c.is_ascii_hexdigit());
            assert_eq!(IsAsciiControlChar::call(&c), c.is_ascii_control());
            assert_eq!(IsAsciiControlChar::call(c), c.is_ascii_control());
            assert_eq!(IsAsciiGraphicChar::call(&c), c.is_ascii_graphic());
            assert_eq!(IsAsciiGraphicChar::call(c), c.is_ascii_graphic());
            assert_eq!(IsAsciiPunctuationChar::call(&c), c.is_ascii_punctuation());
            assert_eq!(IsAsciiPunctuationChar::call(c), c.is_ascii_punctuation());
            assert_eq!(IsAsciiWhitespaceChar::call(&c), c.is_ascii_whitespace());
            assert_eq!(IsAsciiWhitespaceChar::call(c), c.is_ascii_whitespace());
        }
        assert!(!IsAsciiChar::call(&'中'));
        assert!(!IsAsciiChar::call('中'));
        assert!(EqChar::<'中'>::call('中'));
        assert!(EqChar::<'中'>::call(&'中'));
        assert!(NeChar::<'中'>::call('文'));
        // Directly usable in `AllChars<IsAsciiAlphanumericChar>` (no manual `ByRef` wrapper), while double `ByRef` remains compatible
        assert!(AllChars::<IsAsciiAlphanumericChar>::call("Abc123"));
        assert!(!AllChars::<IsAsciiAlphanumericChar>::call("Abc-123"));
        assert!(AllChars::<ByRef<IsAsciiAlphanumericChar>>::call("Abc123"));
        // Exact proof and branch decomposition work losslessly
        let proof = crate::subset::Subset::<IsAsciiAlphabeticChar, char>::try_prove_val('z')
            .expect("lowercase ascii");
        assert!(matches!(
            proof.into_branch(),
            crate::subset::exact::OrBranch::Second(_)
        ));
    }

    #[test]
    fn unicode_char_preds_and_negations_work() {
        let _: fn(Not<IsUnicodeAlphabetic>) -> NotUnicodeAlphabetic = |x| x;
        assert!(IsUnicodeAlphabetic::call('中'));
        assert!(IsUnicodeAlphabetic::call(&'é'));
        assert!(!NotUnicodeAlphabetic::call('é'));
        assert!(IsUnicodeLowercase::call('ß'));
        assert!(IsUnicodeUppercase::call('Ω'));
        // Cyrillic letters have distinct uppercase and lowercase properties
        assert!(IsUnicodeUppercase::call('Д'));
        assert!(IsUnicodeLowercase::call('д'));
        // Digits and CJK ideographs (including Chinese financial numerals) are neither uppercase nor lowercase
        assert!(!IsUnicodeUppercase::call('壹'));
        assert!(!IsUnicodeLowercase::call('壹'));
        assert!(!IsUnicodeUppercase::call('5'));
        assert!(!IsUnicodeLowercase::call('5'));
        assert!(NotUnicodeUppercase::call('5'));
        assert!(NotUnicodeLowercase::call('5'));
        // Whole-string no-uppercase / no-lowercase checks (compatible with digits and CJK ideographs)
        assert!(NoUnicodeUppercase::call("中文123дabc"));
        assert!(!NoUnicodeUppercase::call("中文123Дabc"));
        assert!(NoUnicodeLowercase::call("中文123ДABC"));
        assert!(!NoUnicodeLowercase::call("中文123дABC"));
        assert!(IsUnicodeNumeric::call('٣'));
        assert!(IsUnicodeAlphanumeric::call('漢'));
        assert!(IsUnicodeWhitespace::call('\u{3000}'));
        assert!(IsUnicodeControl::call('\u{0085}'));
        assert!(AllChars::<IsUnicodeAlphabetic>::call("中文Abc"));

        // Penetrates nested `Subset` layers and double references
        let ascii_ch = crate::subset::Subset::<IsAsciiChar, char>::try_from_val('A').expect("A");
        assert!(IsUnicodeUppercase::call(&ascii_ch));
        assert!(!NotUnicodeUppercase::call(&&ascii_ch));

        // `IsTrimmed` O(1) Unicode leading/trailing whitespace check + exact leading/trailing failure branch decomposition
        assert!(IsTrimmed::call(""));
        assert!(IsTrimmed::call("hello world"));
        assert!(IsTrimmed::call("中文"));
        assert!(!IsTrimmed::call("\u{3000}中文"));
        assert!(!IsTrimmed::call("中文\u{3000}"));
        let err_lead = crate::subset::Subset::<IsTrimmed, str>::try_from_ref("\u{3000}a")
            .expect_err("leading unicode ws");
        assert!(matches!(
            err_lead.into_branch(),
            crate::subset::exact::OrBranch::First(_)
        ));
        let err_trail = crate::subset::Subset::<IsTrimmed, str>::try_from_ref("a\t")
            .expect_err("trailing unicode ws");
        assert!(matches!(
            err_trail.into_branch(),
            crate::subset::exact::OrBranch::Second(_)
        ));
    }
}
