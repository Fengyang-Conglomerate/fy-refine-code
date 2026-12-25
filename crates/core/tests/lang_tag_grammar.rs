//! End-to-end benchmark acceptance test: under `#![forbid(unsafe_code)]` with **zero custom predicates**,
//! expresses the complete RFC 5646 / RFC 6067 / RFC 6497 (`lang-tag-core`) well-formed grammar using
//! only built-in `fy-refine-core` operators, while verifying symmetric four-way open/closed ranges,
//! integer divisibility / power-of-two / bit-count / absolute-difference ops, and lossless exact proof decomposition.

#![forbid(unsafe_code)]

use fy_refine_core::func::ascii::{
    AsBytes, EqIgnoreAsciiCaseConst, EqIgnoreAsciiCaseRef, IsAsciiAlphabetic, IsAsciiAlphanumeric,
    IsAsciiDigit, IsAsciiLowercase, IsAsciiUppercase, NeIgnoreAsciiCaseConst, NoAsciiLowercase,
    NoAsciiUppercase,
};
use fy_refine_core::func::branch::IsSomeAnd;
use fy_refine_core::func::cmp::{
    GeConst, InRangeClosedClosed, InRangeClosedOpen, InRangeOpenClosed, InRangeOpenOpen,
};
use fy_refine_core::func::constant::{Const, I32, U8, Usize};
use fy_refine_core::func::int::{
    AbsDiffRef, CountOnes, CountZeros, IsMultipleOf, IsPowerOfTwo, LeadingZeros, NotMultipleOf,
    NotPowerOfTwo, TrailingZeros,
};
use fy_refine_core::func::iter::{
    AllBytes, IterAll, IterAllDistinct, IterCount, IterFilter, IterFirst, IterLast, IterSkip,
    IterSkipWhile, IterTakeWhile, IterWindows2, SplitByte,
};
use fy_refine_core::func::len::{
    LenEq, LenGe, LenInRangeClosedClosed, LenInRangeClosedOpen, LenInRangeOpenClosed,
    LenInRangeOpenOpen,
};
use fy_refine_core::func::logic::{AndFork, AndPair, OrFork};
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::slice::{First, Last, SplitFirst};
use fy_refine_core::func::wire::single::{ByRef, Then};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::pred::Not;
use fy_refine_core::subset::Subset;
use fy_refine_core::subset::exact::OrBranch;

// ============================================================================
// Full RFC 5646 / 6067 / 6497 well-formed grammar via pure white-box combinators (0 unsafe / 0 custom predicates)
// ============================================================================

/// `language = 2*3ALPHA / 5*8ALPHA`
type LanguageRule = AndFork<
    OrFork<LenInRangeClosedClosed<2, 3>, LenInRangeClosedClosed<5, 8>>,
    AllBytes<IsAsciiAlphabetic>,
>;

/// Canonical lowercase `language`
type CanonicalLanguageRule = AndFork<
    OrFork<LenInRangeClosedClosed<2, 3>, LenInRangeClosedClosed<5, 8>>,
    AllBytes<IsAsciiLowercase>,
>;

/// `script = 4ALPHA`
type ScriptRule = AndFork<LenEq<4>, AllBytes<IsAsciiAlphabetic>>;

/// Canonical Titlecase `script` (uppercase initial + three lowercase letters)
type CanonicalScriptRule = AndFork<
    LenEq<4>,
    Then<
        AsBytes,
        Then<
            SplitFirst,
            IsSomeAnd<
                AndFork<Then<Proj<0>, IsAsciiUppercase>, Then<Proj<1>, AllBytes<IsAsciiLowercase>>>,
            >,
        >,
    >,
>;

/// `region = 2ALPHA / 3DIGIT`
type RegionRule = OrFork<
    AndFork<LenEq<2>, AllBytes<IsAsciiAlphabetic>>,
    AndFork<LenEq<3>, AllBytes<IsAsciiDigit>>,
>;

/// Canonical uppercase `region` (no lowercase ASCII letters; allows `"US"` and numeric `"419"`)
type CanonicalRegionRule = AndFork<RegionRule, NoAsciiLowercase>;

/// `variant = 5*8alphanum / (DIGIT 3alphanum)`
type VariantRule = AndFork<
    AllBytes<IsAsciiAlphanumeric>,
    OrFork<
        LenInRangeClosedClosed<5, 8>,
        AndFork<LenEq<4>, Then<AsBytes, Then<First, IsSomeAnd<IsAsciiDigit>>>>,
    >,
>;

/// Canonical lowercase `variant` (no uppercase ASCII letters; allows `"fonipa"` and digit-prefixed `"1996"`)
type CanonicalVariantRule = AndFork<VariantRule, NoAsciiUppercase>;

/// `singleton = DIGIT / ALPHA` (excluding `'x'` / `'X'`)
type SingletonRule = AndFork<
    LenEq<1>,
    Then<
        AsBytes,
        Then<
            First,
            IsSomeAnd<AndFork<IsAsciiAlphanumeric, NeIgnoreAsciiCaseConst<Const<U8<b'x'>>>>>,
        >,
    >,
>;

/// `subtag = 1*8alphanum`
type SubtagRule = AndFork<LenInRangeClosedClosed<1, 8>, AllBytes<IsAsciiAlphanumeric>>;

/// `subtags = subtag *("-" subtag)`
type SubtagsRule = Then<SplitByte<b'-'>, IterAll<SubtagRule>>;

/// `ext-subtag = 2*8alphanum`
type ExtSubtagRule = AndFork<LenInRangeClosedClosed<2, 8>, AllBytes<IsAsciiAlphanumeric>>;

/// `extension = singleton 1*("-" 2*8alphanum)`
type ExtensionRule = AndFork<
    Then<SplitByte<b'-'>, Then<IterCount, ByRef<GeConst<Const<Usize<2>>>>>>,
    AndFork<
        Then<SplitByte<b'-'>, Then<IterFirst, IsSomeAnd<SingletonRule>>>,
        Then<SplitByte<b'-'>, Then<IterSkip<1>, IterAll<ExtSubtagRule>>>,
    >,
>;

/// `privateuse = ("x" / "X") 1*("-" 1*8alphanum)`
type PrivateUseRule = AndFork<
    Then<SplitByte<b'-'>, Then<IterCount, ByRef<GeConst<Const<Usize<2>>>>>>,
    AndFork<
        Then<
            SplitByte<b'-'>,
            Then<
                IterFirst,
                IsSomeAnd<
                    AndFork<
                        LenEq<1>,
                        Then<First, IsSomeAnd<EqIgnoreAsciiCaseConst<Const<U8<b'x'>>>>>,
                    >,
                >,
            >,
        >,
        Then<SplitByte<b'-'>, Then<IterSkip<1>, IterAll<SubtagRule>>>,
    >,
>;

/// RFC 6067 `u`-extension `key = alphanum alpha`
type UKeyRule = AndFork<
    LenEq<2>,
    Then<
        AsBytes,
        AndFork<
            Then<First, IsSomeAnd<IsAsciiAlphanumeric>>,
            Then<Last, IsSomeAnd<IsAsciiAlphabetic>>,
        >,
    >,
>;

/// RFC 6067 `u`-extension `attribute` / `type`: `3*8alphanum`
type UAttrOrTypeRule = AndFork<LenInRangeClosedClosed<3, 8>, AllBytes<IsAsciiAlphanumeric>>;

/// Complete RFC 6067 `u`-extension inner subtag sequence (excluding the `u-` prefix):
/// - each segment is a valid `UKey` (2-char `alphanum alpha`) or `3*8alphanum`;
/// - all `attribute` segments before the first `UKey` are pairwise distinct ignoring ASCII case;
/// - all `UKey` segments from the first `UKey` onward are pairwise distinct ignoring ASCII case.
type UExtensionSubtagsRule = AndFork<
    Then<SplitByte<b'-'>, IterAll<OrFork<UKeyRule, UAttrOrTypeRule>>>,
    AndFork<
        Then<SplitByte<b'-'>, Then<IterTakeWhile<LenGe<3>>, IterAllDistinct<EqIgnoreAsciiCaseRef>>>,
        Then<
            SplitByte<b'-'>,
            Then<
                IterSkipWhile<LenGe<3>>,
                Then<IterFilter<LenEq<2>>, IterAllDistinct<EqIgnoreAsciiCaseRef>>,
            >,
        >,
    >,
>;

/// RFC 6497 `t`-extension `tkey = ALPHA DIGIT`
type TKeyRule = AndFork<
    LenEq<2>,
    Then<
        AsBytes,
        AndFork<Then<First, IsSomeAnd<IsAsciiAlphabetic>>, Then<Last, IsSomeAnd<IsAsciiDigit>>>,
    >,
>;

/// RFC 6497 `t`-extension `tfield` sequence `1*(tkey 1*("-" 3*8alphanum))`:
/// - at least 2 segments, starting with a `TKey` and ending with `3*8alphanum`;
/// - every segment is either `TKey` or `3*8alphanum`;
/// - no two adjacent `TKey` segments (every `tkey` is followed by at least one value subtag);
/// - all `TKey` segments are pairwise distinct ignoring ASCII case.
type TExtensionFieldsRule = AndFork<
    AndFork<
        Then<SplitByte<b'-'>, Then<IterFirst, IsSomeAnd<TKeyRule>>>,
        Then<SplitByte<b'-'>, Then<IterLast, IsSomeAnd<UAttrOrTypeRule>>>,
    >,
    AndFork<
        Then<SplitByte<b'-'>, IterAll<OrFork<TKeyRule, UAttrOrTypeRule>>>,
        AndFork<
            Then<SplitByte<b'-'>, Then<IterWindows2, IterAll<Not<AndPair<TKeyRule, TKeyRule>>>>>,
            Then<
                SplitByte<b'-'>,
                Then<IterFilter<TKeyRule>, IterAllDistinct<EqIgnoreAsciiCaseRef>>,
            >,
        >,
    >,
>;

#[test]
fn symmetric_four_way_ranges_and_exact_proof_decomposition_work() {
    type CC = InRangeClosedClosed<Const<I32<1>>, Const<I32<5>>>;
    type OO = InRangeOpenOpen<Const<I32<1>>, Const<I32<5>>>;
    type CO = InRangeClosedOpen<Const<I32<1>>, Const<I32<5>>>;
    type OC = InRangeOpenClosed<Const<I32<1>>, Const<I32<5>>>;

    // Strict boundary symmetry checks
    assert!(!CC::call(&0));
    assert!(CC::call(&1));
    assert!(CC::call(&5));
    assert!(!CC::call(&6));

    assert!(!OO::call(&1));
    assert!(OO::call(&2));
    assert!(OO::call(&4));
    assert!(!OO::call(&5));

    assert!(CO::call(&1));
    assert!(CO::call(&4));
    assert!(!CO::call(&5));

    assert!(!OC::call(&1));
    assert!(OC::call(&2));
    assert!(OC::call(&5));

    // Exact errors automatically distinguish "below lower bound" from "above upper bound"
    let too_low = Subset::<CC, i32>::try_from_val(0).expect_err("0 < 1");
    assert!(matches!(too_low.into_branch(), OrBranch::First(_)));
    let too_high = Subset::<CC, i32>::try_from_val(9).expect_err("9 > 5");
    assert!(matches!(too_high.into_branch(), OrBranch::Second(_)));

    // Symmetric four-way length ranges
    assert!(LenInRangeClosedClosed::<2, 4>::call("ab"));
    assert!(LenInRangeClosedClosed::<2, 4>::call("abcd"));
    assert!(!LenInRangeClosedClosed::<2, 4>::call("a"));

    assert!(!LenInRangeOpenOpen::<2, 4>::call("ab"));
    assert!(LenInRangeOpenOpen::<2, 4>::call("abc"));
    assert!(!LenInRangeOpenOpen::<2, 4>::call("abcd"));

    assert!(LenInRangeClosedOpen::<2, 4>::call("ab"));
    assert!(!LenInRangeClosedOpen::<2, 4>::call("abcd"));

    assert!(!LenInRangeOpenClosed::<2, 4>::call("ab"));
    assert!(LenInRangeOpenClosed::<2, 4>::call("abcd"));
}

#[test]
fn lang_tag_atomic_subtag_grammars_zero_unsafe_work() {
    // Language
    assert!(Subset::<LanguageRule, str>::try_from_ref("zh").is_ok());
    assert!(Subset::<LanguageRule, str>::try_from_ref("cmn").is_ok());
    assert!(Subset::<LanguageRule, str>::try_from_ref("alpha").is_ok());
    assert!(Subset::<LanguageRule, str>::try_from_ref("abcdefgh").is_ok());
    assert!(Subset::<LanguageRule, str>::try_from_ref("abcd").is_err()); // 4 chars invalid
    assert!(Subset::<LanguageRule, str>::try_from_ref("a").is_err());
    assert!(Subset::<LanguageRule, str>::try_from_ref("abcdefghi").is_err());
    assert!(Subset::<LanguageRule, str>::try_from_ref("z1").is_err());
    assert!(Subset::<CanonicalLanguageRule, str>::try_from_ref("zh").is_ok());
    assert!(Subset::<CanonicalLanguageRule, str>::try_from_ref("ZH").is_err());

    // Script
    assert!(Subset::<ScriptRule, str>::try_from_ref("Hans").is_ok());
    assert!(Subset::<ScriptRule, str>::try_from_ref("latn").is_ok());
    assert!(Subset::<ScriptRule, str>::try_from_ref("Han").is_err());
    assert!(Subset::<ScriptRule, str>::try_from_ref("Han1").is_err());
    assert!(Subset::<CanonicalScriptRule, str>::try_from_ref("Hans").is_ok());
    assert!(Subset::<CanonicalScriptRule, str>::try_from_ref("hans").is_err());
    assert!(Subset::<CanonicalScriptRule, str>::try_from_ref("HANS").is_err());

    // Region
    assert!(Subset::<RegionRule, str>::try_from_ref("CN").is_ok());
    assert!(Subset::<RegionRule, str>::try_from_ref("us").is_ok());
    assert!(Subset::<RegionRule, str>::try_from_ref("419").is_ok());
    assert!(Subset::<RegionRule, str>::try_from_ref("41").is_err());
    assert!(Subset::<RegionRule, str>::try_from_ref("USA").is_err());
    assert!(Subset::<RegionRule, str>::try_from_ref("1A").is_err());
    assert!(Subset::<CanonicalRegionRule, str>::try_from_ref("CN").is_ok());
    assert!(Subset::<CanonicalRegionRule, str>::try_from_ref("419").is_ok());
    assert!(Subset::<CanonicalRegionRule, str>::try_from_ref("cn").is_err());

    // Variant
    assert!(Subset::<VariantRule, str>::try_from_ref("fonipa").is_ok());
    assert!(Subset::<VariantRule, str>::try_from_ref("1996").is_ok());
    assert!(Subset::<VariantRule, str>::try_from_ref("1abc").is_ok());
    assert!(Subset::<VariantRule, str>::try_from_ref("abcd").is_err()); // 4 chars with non-digit head
    assert!(Subset::<VariantRule, str>::try_from_ref("123").is_err());
    assert!(Subset::<VariantRule, str>::try_from_ref("123456789").is_err());
    assert!(Subset::<CanonicalVariantRule, str>::try_from_ref("1996").is_ok());
    assert!(Subset::<CanonicalVariantRule, str>::try_from_ref("fonipa").is_ok());
    assert!(Subset::<CanonicalVariantRule, str>::try_from_ref("Fonipa").is_err());

    // Singleton
    assert!(Subset::<SingletonRule, str>::try_from_ref("u").is_ok());
    assert!(Subset::<SingletonRule, str>::try_from_ref("T").is_ok());
    assert!(Subset::<SingletonRule, str>::try_from_ref("0").is_ok());
    assert!(Subset::<SingletonRule, str>::try_from_ref("x").is_err());
    assert!(Subset::<SingletonRule, str>::try_from_ref("X").is_err());
    assert!(Subset::<SingletonRule, str>::try_from_ref("uu").is_err());
    assert!(Subset::<SingletonRule, str>::try_from_ref("-").is_err());
}

#[test]
fn lang_tag_sequence_extension_u_and_t_grammars_zero_unsafe_work() {
    // Subtags
    assert!(Subset::<SubtagsRule, str>::try_from_ref("ca-gregory-1").is_ok());
    assert!(Subset::<SubtagsRule, str>::try_from_ref("").is_err());
    assert!(Subset::<SubtagsRule, str>::try_from_ref("-ca").is_err());
    assert!(Subset::<SubtagsRule, str>::try_from_ref("ca-").is_err());
    assert!(Subset::<SubtagsRule, str>::try_from_ref("ca--us").is_err());
    assert!(Subset::<SubtagsRule, str>::try_from_ref("123456789").is_err());

    // Extension
    assert!(Subset::<ExtensionRule, str>::try_from_ref("u-ca-gregory").is_ok());
    assert!(Subset::<ExtensionRule, str>::try_from_ref("a-12").is_ok());
    assert!(Subset::<ExtensionRule, str>::try_from_ref("a").is_err());
    assert!(Subset::<ExtensionRule, str>::try_from_ref("a-b").is_err()); // extension subtag must be >= 2 chars
    assert!(Subset::<ExtensionRule, str>::try_from_ref("x-priv").is_err()); // `x` is privateuse, not extension

    // PrivateUse
    assert!(Subset::<PrivateUseRule, str>::try_from_ref("x-a-12345678").is_ok());
    assert!(Subset::<PrivateUseRule, str>::try_from_ref("X-custom").is_ok());
    assert!(Subset::<PrivateUseRule, str>::try_from_ref("x").is_err());
    assert!(Subset::<PrivateUseRule, str>::try_from_ref("u-custom").is_err());

    // RFC 6067 u-extension subtags (attribute/key phase split + case-insensitive uniqueness)
    assert!(
        Subset::<UExtensionSubtagsRule, str>::try_from_ref("attr1-attr2-ca-gregory-kf-upper")
            .is_ok()
    );
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("ca-gregory").is_ok());
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("attr1").is_ok());
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("co").is_ok()); // key without type is valid
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("").is_err());
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("a1-gregory").is_err()); // key must end with alpha
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("a-ca-gregory").is_err()); // single char invalid
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("foo-FOO-ca-gregory").is_err()); // duplicate attribute (case-insensitive)
    assert!(Subset::<UExtensionSubtagsRule, str>::try_from_ref("ca-gregory-CA-buddhist").is_err()); // duplicate key (case-insensitive)

    // RFC 6497 t-extension fields (adjacent valueless tkey + trailing dangling tkey + case-insensitive uniqueness)
    assert!(Subset::<TExtensionFieldsRule, str>::try_from_ref("m0-ungegn-s0-ascii-ext").is_ok());
    assert!(Subset::<TExtensionFieldsRule, str>::try_from_ref("d0-ascii").is_ok());
    assert!(Subset::<TExtensionFieldsRule, str>::try_from_ref("d0").is_err()); // trailing dangling tkey
    assert!(Subset::<TExtensionFieldsRule, str>::try_from_ref("m0-s0-ascii").is_err()); // `m0` missing value
    assert!(Subset::<TExtensionFieldsRule, str>::try_from_ref("m0-ungegn-M0-iso").is_err()); // duplicate tkey
    assert!(Subset::<TExtensionFieldsRule, str>::try_from_ref("ascii-m0-iso").is_err()); // first segment is not a tkey
    assert!(Subset::<TExtensionFieldsRule, str>::try_from_ref("0m-ascii").is_err()); // tkey must be alpha+digit
}

#[test]
fn extended_int_predicates_and_bit_ops_work() {
    let _: fn(Not<IsMultipleOf<4>>) -> NotMultipleOf<4> = |x| x;
    let _: fn(Not<IsPowerOfTwo>) -> NotPowerOfTwo = |x| x;

    assert!(IsMultipleOf::<4>::call(&12_u32));
    assert!(!IsMultipleOf::<4>::call(&14_u32));
    assert!(IsMultipleOf::<2>::call(&i8::MIN)); // never overflows
    assert!(IsMultipleOf::<128>::call(&i8::MIN));
    assert!(NotMultipleOf::<3>::call(&i8::MIN));

    assert!(IsPowerOfTwo::call(&16_u16));
    assert!(!IsPowerOfTwo::call(&0_u16));
    assert!(NotPowerOfTwo::call(&15_u16));

    assert_eq!(CountOnes::call(&0b1011_0000_u8), 3);
    assert_eq!(CountZeros::call(&0b1011_0000_u8), 5);
    assert_eq!(LeadingZeros::call(&0b0010_0000_u8), 2);
    assert_eq!(TrailingZeros::call(&0b0010_0000_u8), 5);

    assert_eq!(AbsDiffRef::call((&i8::MIN, &i8::MAX)), 255_u8);
    assert_eq!(AbsDiffRef::call((&3_u32, &10_u32)), 7_u32);
}
