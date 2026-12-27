//! High-frequency, conflict-free prelude re-exporting the core items used when writing
//! refinement types, white-box predicates, and derive macros.

// 1. Refinement subset, lossless exact proofs, and three-tier canonical float subsets
pub use crate::subset::Subset;
pub use crate::subset::exact::{
    AndFirstSplit, AndSplit, ArmBranch, BranchSplit, CheckErr, CheckPredOnView, IffBranch,
    LeafPred, Mut, OptBranch, OrBranch, OwnershipMode, Proof, Ref, ResBranch, Val, XorBranch,
};
pub use crate::subset::float::{
    CanonicalF32, CanonicalF32Bits, CanonicalF64, CanonicalF64Bits, HasCanonicalF32,
    HasCanonicalF64, HasIntegerF32, HasIntegerF64, HasRationalF32, HasRationalF64, IntegerF32,
    IntegerF64, RationalF32, RationalF64,
};

// 2. Core purity, iteration, variant, and view contracts
pub use crate::pure::cmp::{PureEq, PureOrd};
pub use crate::pure::func::{BaseFunc, PureFunc};
pub use crate::pure::hash::{PureBuildHasher, PureHash};
pub use crate::pure::iter::{PureIter, PureIterClone};
pub use crate::pure::pred::{AutoNot, HasNot, Not, Pred, PredOnView, RawNot};
#[cfg(feature = "alloc")]
pub use crate::pure::ty::PureToOwned;
pub use crate::pure::ty::{HasBase, IsBase, PureBorrow, PureClone, PureDrop};
pub use crate::pure::variant::{
    BaseEnum, BaseHasVariant, BaseVariantCheck, BaseVariantExtract, Cons, HasVariant, HasVariants,
    IfBranch, IfBranchView, Nil, On, OnCheck, Variant, VariantCheck, VariantExtract, VariantInject,
    Wild, boolean, bound, control_flow, eval_match, eval_match_except, fp_category, if_branch,
    ip_addr, option, ordering, poll, result, socket_addr,
};
pub use crate::pure::view::{
    ArrayView, BoundView, ControlFlowView, HasView, OptionView, PollView, RangeFromView,
    RangeInclusiveView, RangeToInclusiveView, RangeToView, RangeView, ResultView, ReverseView,
    SaturatingView, SliceView, TupleView, WrappingView,
};
#[cfg(feature = "alloc")]
pub use crate::pure::view::{BTreeMapView, BTreeSetView, DequeView, HeapView, ListView};
#[cfg(feature = "std")]
pub use crate::pure::view::{HashMapView, HashSetView, PathView};

// 3. General wiring and compile-time constant carriers
pub use crate::func::constant::{
    Bool, Char, Const, ConstVal, I8, I16, I32, I64, I128, Isize, U8, U16, U32, U64, U128, Usize,
};
pub use crate::func::wire::pair::{
    AssocLeft, AssocRight, BorrowLeft, BorrowRight, Fork, MapLeft, MapPair, MapRight, PipeLeft,
    PipeRight, SplitPairRef, Swap, UnitLeft, UnitRight, WithLeftRef, WithRightRef,
};
pub use crate::func::wire::single::{
    Absurd, Always, AsView, ByRef, Cloned, Discard, Dup, Id, Then,
};

// 4. Logic combinators
pub use crate::func::logic::{
    AndFork, AndPair, AndVal, False, IffFork, IffPair, IffVal, ImpliesFork, ImpliesPair,
    ImpliesVal, NotVal, OrFork, OrPair, OrVal, True, XorFork, XorPair, XorVal,
};

// 5. Enum matching, dependent refinement control flow, and `Subset` promise-rewriting combinators
pub use crate::func::branch::{
    AndThen, AndThenHeld, IfElse, IfOk, IfSome, ImpliesThen, ImpliesThenHeld, Inject, IsErr,
    IsErrAnd, IsErrOr, IsNone, IsNoneOr, IsOk, IsOkAnd, IsOkOr, IsSkippedVariant, IsSome,
    IsSomeAnd, IsVariant, MapOpt, MapRes, Match, MatchControlFlow, MatchExcept, MatchIfBranch,
    MatchOnly, MatchOpt, MatchRes, MatchResOnly, NotSkippedVariant, NotVariant, NotVariantOrCheck,
    NotVariantOrOn, OnCheckOnly, OnOnly, OptAsView, OrElse, RefineIf, ResAsView, ResErrView,
    ResOkView, SkippedOrMatch, UnwrapErr, UnwrapOk, UnwrapSome, UnwrapVariant, ZipOpt, ZipRes,
};
pub use crate::func::subset::{
    AsBase, AsInner, AsProof, AsSubset, ClassifyRef, ClassifyVal, IntoBase, IntoInner, IntoProof,
    IntoSubset, PromiseDropFirst, PromiseDropInner, PromiseDropSecond, PromiseFlattenInnerFirst,
    PromiseFlattenOuterFirst, PromiseFlattenThenInnerFirst, PromiseFlattenThenOuterFirst,
    PromiseNestFirstInner, PromiseNestSecondInner, PromiseRelaxOrFirst, PromiseRelaxOrSecond,
    PromiseSwapAnd, PromiseSwapNested, PromiseSwapOr, PromiseToAndThen, TryFromRef, TryFromVal,
    TryProveRef, TryProveVal,
};

// 6. Comparison, symmetric four-state range, length, indexing, projection, slice, integer, float, ASCII/char, and collection combinators
pub use crate::func::ascii::{
    AsBytes, EqByte, EqIgnoreAsciiCaseConst, EqIgnoreAsciiCaseRef, EqIgnoreAsciiCaseRefFork,
    EqIgnoreAsciiCaseRefPair, IsAsciiAlphabetic, IsAsciiAlphanumeric, IsAsciiByte, IsAsciiControl,
    IsAsciiDigit, IsAsciiGraphic, IsAsciiHexdigit, IsAsciiLowercase, IsAsciiPunctuation,
    IsAsciiStr, IsAsciiTrimmed, IsAsciiUppercase, IsAsciiWhitespace, NeByte,
    NeIgnoreAsciiCaseConst, NeIgnoreAsciiCaseRef, NeIgnoreAsciiCaseRefFork,
    NeIgnoreAsciiCaseRefPair, NoAsciiLowercase, NoAsciiUppercase, ToAsciiLowercase,
    ToAsciiUppercase,
};
pub use crate::func::char::{
    EqChar, IsAsciiAlphabeticChar, IsAsciiAlphanumericChar, IsAsciiChar, IsAsciiControlChar,
    IsAsciiDigitChar, IsAsciiGraphicChar, IsAsciiHexdigitChar, IsAsciiLowercaseChar,
    IsAsciiPunctuationChar, IsAsciiUppercaseChar, IsAsciiWhitespaceChar, IsTrimmed,
    IsUnicodeAlphabetic, IsUnicodeAlphanumeric, IsUnicodeControl, IsUnicodeLowercase,
    IsUnicodeNumeric, IsUnicodeUppercase, IsUnicodeWhitespace, NeChar, NoUnicodeLowercase,
    NoUnicodeUppercase, NotUnicodeAlphabetic, NotUnicodeAlphanumeric, NotUnicodeControl,
    NotUnicodeLowercase, NotUnicodeNumeric, NotUnicodeUppercase, NotUnicodeWhitespace,
};
pub use crate::func::cmp::{
    Cmp0, CmpConst, CmpFork, CmpPair, CmpRef, CmpRefFork, CmpRefPair, CmpVal, Eq0, EqConst, EqFork,
    EqPair, EqRef, EqRefFork, EqRefPair, EqVal, Ge0, GeConst, GeFork, GePair, GeRef, GeRefFork,
    GeRefPair, GeVal, Gt0, GtConst, GtFork, GtPair, GtRef, GtRefFork, GtRefPair, GtVal,
    InRangeClosedClosed, InRangeClosedOpen, InRangeOpenClosed, InRangeOpenOpen, Le0, LeConst,
    LeFork, LePair, LeRef, LeRefFork, LeRefPair, LeVal, Lt0, LtConst, LtFork, LtPair, LtRef,
    LtRefFork, LtRefPair, LtVal, Ne0, NeConst, NeFork, NePair, NeRef, NeRefFork, NeRefPair, NeVal,
};
pub use crate::func::collection::{
    ContainsKey, ContainsKeyBorrowed, ContainsKeyRef, GetByKey, GetByKeyBorrowed, GetByKeyRef,
    NotContainsKey, NotContainsKeyBorrowed, NotContainsKeyRef,
};
pub use crate::func::float::{
    IsCanonical, IsInfinite, IsInt, IsNaN, IsNegZero, IsPosZero, IsRat, IsSignBitNeg, IsSignBitPos,
};
#[cfg(feature = "alloc")]
pub use crate::func::index::HasNonEmptyDeque;
pub use crate::func::index::{
    HasNonEmptyRawSlice, HasNonEmptySlice, Index, IndexFromEnd, IndexLast, RawSliceCarrier,
    TryIndex,
};
pub use crate::func::int::{
    AbsDiffRef, CountOnes, CountZeros, IsEven, IsMultipleOf, IsOdd, IsPowerOfTwo, LeadingZeros,
    NotMultipleOf, NotPowerOfTwo, TrailingZeros,
};
pub use crate::func::iter::{
    AllBytes, AllChars, AllElems, AllElemsDistinct, AnyByte, AnyChar, AnyElem, Bytes, Chars, Elems,
    IsElemsSortedBy, IterAll, IterAllDistinct, IterAny, IterCount, IterCountEq, IterCountGe,
    IterCountGt, IterCountInRangeClosedClosed, IterCountInRangeClosedOpen,
    IterCountInRangeOpenClosed, IterCountInRangeOpenOpen, IterCountLe, IterCountLt, IterCountNe,
    IterEnumerate, IterFilter, IterFirst, IterFold, IterIsEmpty, IterIsNonEmpty, IterIsSortedBy,
    IterLast, IterMap, IterNth, IterPairs, IterSkip, IterSkipWhile, IterSplitBefore, IterTake,
    IterTakeWhile, IterWindows2, IterZip, SplitByte, SplitChar,
};
pub use crate::func::len::{
    IsEmpty, IsNonEmpty, Len, LenEq, LenGe, LenGt, LenInRangeClosedClosed, LenInRangeClosedOpen,
    LenInRangeOpenClosed, LenInRangeOpenOpen, LenLe, LenLt, LenNe,
};
#[cfg(feature = "std")]
pub use crate::func::path::{
    HasPathRoot, IsAbsolutePath, IsRelativePath, PathAsOsStr, PathExtension, PathFileName,
    PathFileStem, PathParent, PathToStr,
};
pub use crate::func::proj::Proj;
pub use crate::func::slice::{
    ContainsElem, EndsWithByte, EndsWithChar, First, FirstByte, FirstChar, Last, LastByte,
    LastChar, RSplitOnceByte, RSplitOnceChar, SplitFirst, SplitLast, SplitOnceByte, SplitOnceChar,
    StartsWithByte, StartsWithChar, Subslice, SubsliceFrom, SubsliceTo,
};

// 7. Flat declarative combinator macros, constant-definition macros, and optional derive macros
pub use crate::{and_fork, and_then, define_const_str, define_const_val, or_fork, then};

#[cfg(feature = "macros")]
pub use fy_refine_macro::{PureClone, PureDrop, PureEq, PureHash, PureOrd, PureView};
