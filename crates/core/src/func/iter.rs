//! Point-free pure stream / pure iterator combinators: built on [`crate::pure::iter`] to provide zero-heap-allocation three-stage stream pipelines and common transparent aliases.
//!
//! # Three-Stage Pipeline Architecture and Vacuous Truth / Falsehood
//!
//! 1. **Sources (container / text -> pure iterator)**:
//!    - [`Elems`] (any carrier implementing [`BaseIterElems`], yielding canonical element views);
//!    - [`Bytes`] (`&str` / `&[u8]` / `&[u8; N]` / `&Vec<u8>` / `&String`, etc., uniformly yielding `&'a u8`);
//!    - [`Chars`] (`&str` / `&String`, yielding `char`);
//!    - [`SplitByte<const SEP: u8>`] (splits on a single byte into `&'a SliceView<u8>`; empty input yields 1 empty slice — never an empty stream);
//!    - [`SplitChar<const SEP: char>`] (splits on a single `char` into `&'a str`; empty string yields 1 empty string — never an empty stream).
//! 2. **Zero-allocation intermediate adapters (pure iterator -> pure iterator)**:
//!    - [`IterMap<F>`], [`IterFilter<P>`], [`IterTake<N>`], [`IterSkip<N>`], [`IterTakeWhile<P>`], [`IterSkipWhile<P>`], [`IterEnumerate`];
//!    - [`IterWindows2`] (adjacent pairs `(e_i, e_{i+1})`; empty stream when length `< 2`);
//!    - [`IterPairs`] (all ordered pairs `(e_i, e_j)` for `i < j`; zero-allocation `no_std` uniqueness checks; empty stream when length `< 2`);
//!    - [`IterZip`] (lockstep pairing of two streams `(L, R) -> ZipIter<L, R>`);
//!    - [`IterSplitBefore<P>`] (lookahead chunking before boundary elements satisfying `P`, yielding non-empty sub-streams with zero heap allocation).
//! 3. **Terminal consumers (pure iterator -> value / boolean predicate)**:
//!    - **[`IterAll<P>`] ↔ [`IterAny<Not<P>>`]**: strict De Morgan dual (`!(∀x. P(x)) == ∃x. !P(x)`).
//!      - **Be mindful of vacuous truth / falsehood**: on an empty stream, [`IterAll<P>`] always returns `true` (vacuously true, no counterexample) and [`IterAny<P>`] always returns `false` (vacuously false, no witness);
//!      - Even when `P = Always<False>`, `IterAll<Always<False>>` still returns `true` on an empty stream (equivalent to [`IterIsEmpty`]);
//!      - To require "non-empty AND every element satisfies `P`", explicitly conjoin with [`IsNonEmpty`](crate::func::len::IsNonEmpty) or [`IterIsNonEmpty`].
//!    - **[`IterIsEmpty`] ↔ [`IterIsNonEmpty`]**: strict duals.
//!    - [`IterCount`], [`IterFirst`], [`IterLast`], [`IterNth<N>`], [`IterFold<Init, Step>`].
//! 4. **Common transparent combinator aliases (zero duplicated logic)**:
//!    - [`AllElems<P>`] / [`AnyElem<P>`], [`AllBytes<P>`] / [`AnyByte<P>`], [`AllChars<P>`] / [`AnyChar<P>`];
//!    - [`IterCountEq<N>`]..[`IterCountGe<N>`] and symmetric four-way count ranges [`IterCountInRangeClosedClosed<LO, HI>`]..[`IterCountInRangeOpenClosed<LO, HI>`];
//!    - [`IterAllDistinct<EqPred>`], [`IterIsSortedBy<OrdPred>`], [`AllElemsDistinct<EqPred>`], [`IsElemsSortedBy<OrdPred>`].

use core::fmt;

use crate::Invariant;
use crate::func::cmp::{
    EqConst, GeConst, GtConst, InRangeClosedClosed, InRangeClosedOpen, InRangeOpenClosed,
    InRangeOpenOpen, LeConst, LtConst, NeConst,
};
use crate::func::constant::{Const, Usize};
use crate::func::wire::single::{ByRef, Then};
use crate::pure::func::PureFunc;
use crate::pure::iter::{
    BaseIterBytes, BaseIterChars, BaseIterElems, BaseSplitByte, BaseSplitChar, EnumerateIter,
    FilterIter, MapIter, PairsIter, PureIter, PureIterClone, SkipIter, SkipWhileIter,
    SplitBeforeIter, TakeIter, TakeWhileIter, Windows2Iter, ZipIter,
};
use crate::pure::pred::{HasNot, Not, Pred};
use crate::pure::ty::{HasBase, PureClone, PureDrop};
use crate::pure::view::HasView;

// ============================================================================
// 1. Source operators (`Elems` / `Bytes` / `Chars` / `SplitByte` / `SplitChar`)
// ============================================================================

/// Element-stream source operator: `&'a T -> Base::Iter` (reduces to the base view via `HasView` and `HasBase`, then delegates to [`BaseIterElems`], automatically penetrating `&T` / `Box` / `Rc` / `Arc` / `Cow` / nested `Subset` layers).
#[derive(Debug)]
pub struct Elems(());

// SAFETY: Reduces via view projection and peeling, then delegates to `BaseIterElems::iter_elems`, producing a finite deterministic pure iterator guarded by the view firewall.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for Elems
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseIterElems<&'a <T::View as HasBase>::Base>,
{
    type Output =
        <<T::View as HasBase>::Base as BaseIterElems<&'a <T::View as HasBase>::Base>>::Iter;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseIterElems<&'a <T::View as HasBase>::Base>>::iter_elems(
            input.view().as_base(),
        )
    }
}

/// Byte-stream source operator: `&'a T -> Base::Iter` (uniformly yields `&'a u8`; covers `str` / `String` / `[u8]` / `[u8; N]` / `Vec<u8>` / `VecDeque<u8>` and nested `Subset` layers).
#[derive(Debug)]
pub struct Bytes(());

// SAFETY: Reduces via view projection and peeling, then delegates to `BaseIterBytes::iter_bytes` for finite deterministic traversal of a read-only byte view.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for Bytes
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseIterBytes<&'a <T::View as HasBase>::Base>,
{
    type Output =
        <<T::View as HasBase>::Base as BaseIterBytes<&'a <T::View as HasBase>::Base>>::Iter;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseIterBytes<&'a <T::View as HasBase>::Base>>::iter_bytes(
            input.view().as_base(),
        )
    }
}

/// Unicode scalar character-stream source operator: `&'a T -> Base::Iter` (yields `char`; covers `str` / `String` / `Box<str>` / `Cow<str>` and nested `Subset` layers).
#[derive(Debug)]
pub struct Chars(());

// SAFETY: Reduces via view projection and peeling, then delegates to `BaseIterChars::iter_chars` for finite deterministic traversal in UTF-8 scalar order.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for Chars
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseIterChars<&'a <T::View as HasBase>::Base>,
{
    type Output =
        <<T::View as HasBase>::Base as BaseIterChars<&'a <T::View as HasBase>::Base>>::Iter;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseIterChars<&'a <T::View as HasBase>::Base>>::iter_chars(
            input.view().as_base(),
        )
    }
}

/// Single-byte delimiter splitting source operator: `&'a T -> Base::Iter` (yields `&'a SliceView<u8>`; matches std `slice::split` semantics — empty input yields 1 empty slice and is never an empty stream).
#[derive(Debug)]
pub struct SplitByte<const SEP: u8>(());

// SAFETY: Reduces via view projection and peeling, then delegates to `BaseSplitByte::split_byte` for finite deterministic splitting on compile-time byte `SEP`.
unsafe impl<'a, const SEP: u8, T: ?Sized + HasView> PureFunc<&'a T> for SplitByte<SEP>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseSplitByte<&'a <T::View as HasBase>::Base>,
{
    type Output =
        <<T::View as HasBase>::Base as BaseSplitByte<&'a <T::View as HasBase>::Base>>::Iter;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseSplitByte<&'a <T::View as HasBase>::Base>>::split_byte(
            input.view().as_base(),
            SEP,
        )
    }
}

/// Single-character delimiter splitting source operator: `&'a T -> Base::Iter` (yields `&'a str`; matches std `str::split` semantics — empty string yields 1 empty string and is never an empty stream).
#[derive(Debug)]
pub struct SplitChar<const SEP: char>(());

// SAFETY: Reduces via view projection and peeling, then delegates to `BaseSplitChar::split_char` for finite deterministic splitting on compile-time character `SEP`.
unsafe impl<'a, const SEP: char, T: ?Sized + HasView> PureFunc<&'a T> for SplitChar<SEP>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseSplitChar<&'a <T::View as HasBase>::Base>,
{
    type Output =
        <<T::View as HasBase>::Base as BaseSplitChar<&'a <T::View as HasBase>::Base>>::Iter;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseSplitChar<&'a <T::View as HasBase>::Base>>::split_char(
            input.view().as_base(),
            SEP,
        )
    }
}

// ============================================================================
// 2. Intermediate stream adapter operators (zero heap allocation, lazy evaluation)
// ============================================================================

/// Stream element-mapping adapter operator: `It -> MapIter<It, F>`.
pub struct IterMap<F>(Invariant<F>);

impl<F> fmt::Debug for IterMap<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterMap")
    }
}

// SAFETY: Only constructs the lazy zero-allocation wrapper `MapIter`, producing a valid `PureIter` with no side effects.
unsafe impl<It, F> PureFunc<It> for IterMap<F>
where
    It: PureIter,
    F: PureFunc<It::Item>,
{
    type Output = MapIter<It, F>;

    #[inline]
    fn call(input: It) -> Self::Output {
        MapIter::new(input)
    }
}

/// Stream element-filtering adapter operator: `It -> FilterIter<It, P>` (retains elements satisfying `P`; requires `It::Item: PureClone`).
pub struct IterFilter<P>(Invariant<P>);

impl<P> fmt::Debug for IterFilter<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterFilter")
    }
}

// SAFETY: Only constructs the lazy zero-allocation wrapper `FilterIter`, producing a valid `PureIter`.
unsafe impl<It, P> PureFunc<It> for IterFilter<P>
where
    It: PureIter,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Output = FilterIter<It, P>;

    #[inline]
    fn call(input: It) -> Self::Output {
        FilterIter::new(input)
    }
}

/// Fixed-count truncation adapter operator: `It -> TakeIter<It>` (retains at most the first `N` elements).
#[derive(Debug)]
pub struct IterTake<const N: usize>(());

// SAFETY: Only constructs the lazy zero-allocation wrapper `TakeIter`, producing a valid `PureIter`.
unsafe impl<const N: usize, It: PureIter> PureFunc<It> for IterTake<N> {
    type Output = TakeIter<It>;

    #[inline]
    fn call(input: It) -> Self::Output {
        TakeIter::new(input, N)
    }
}

/// Fixed-count skipping adapter operator: `It -> SkipIter<It>` (skips the first `N` elements; requires `It::Item: PureDrop`).
#[derive(Debug)]
pub struct IterSkip<const N: usize>(());

// SAFETY: Only constructs the lazy zero-allocation wrapper `SkipIter`, producing a valid `PureIter`.
unsafe impl<const N: usize, It> PureFunc<It> for IterSkip<N>
where
    It: PureIter,
    It::Item: PureDrop,
{
    type Output = SkipIter<It>;

    #[inline]
    fn call(input: It) -> Self::Output {
        SkipIter::new(input, N)
    }
}

/// Conditional prefix-truncation adapter operator: `It -> TakeWhileIter<It, P>` (permanently fuses upon the first element failing `P`).
pub struct IterTakeWhile<P>(Invariant<P>);

impl<P> fmt::Debug for IterTakeWhile<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterTakeWhile")
    }
}

// SAFETY: Only constructs the lazy zero-allocation wrapper `TakeWhileIter`, producing a valid `PureIter`.
unsafe impl<It, P> PureFunc<It> for IterTakeWhile<P>
where
    It: PureIter,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Output = TakeWhileIter<It, P>;

    #[inline]
    fn call(input: It) -> Self::Output {
        TakeWhileIter::new(input)
    }
}

/// Conditional prefix-skipping adapter operator: `It -> SkipWhileIter<It, P>` (skips the leading prefix satisfying `P`, then yields all remaining elements).
pub struct IterSkipWhile<P>(Invariant<P>);

impl<P> fmt::Debug for IterSkipWhile<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterSkipWhile")
    }
}

// SAFETY: Only constructs the lazy zero-allocation wrapper `SkipWhileIter`, producing a valid `PureIter`.
unsafe impl<It, P> PureFunc<It> for IterSkipWhile<P>
where
    It: PureIter,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Output = SkipWhileIter<It, P>;

    #[inline]
    fn call(input: It) -> Self::Output {
        SkipWhileIter::new(input)
    }
}

/// Zero-based index enumeration adapter operator: `It -> EnumerateIter<It>` (yields `(usize, It::Item)`; saturates at `usize::MAX` instead of overflowing/panicking).
#[derive(Debug)]
pub struct IterEnumerate(());

// SAFETY: Only constructs the lazy zero-allocation wrapper `EnumerateIter`, producing a valid `PureIter`.
unsafe impl<It: PureIter> PureFunc<It> for IterEnumerate {
    type Output = EnumerateIter<It>;

    #[inline]
    fn call(input: It) -> Self::Output {
        EnumerateIter::new(input)
    }
}

/// Adjacent-pair sliding-window adapter operator: `It -> Windows2Iter<It>` (yields an empty stream when length `< 2`).
#[derive(Debug)]
pub struct IterWindows2(());

// SAFETY: Only constructs the lazy zero-allocation wrapper `Windows2Iter`, producing a valid `PureIter`.
unsafe impl<It> PureFunc<It> for IterWindows2
where
    It: PureIter,
    It::Item: PureClone,
{
    type Output = Windows2Iter<It>;

    #[inline]
    fn call(input: It) -> Self::Output {
        Windows2Iter::new(input)
    }
}

/// Ordered all-pairs adapter operator: `It -> PairsIter<It>` (enumerates all `(e_i, e_j)` with `i < j` using zero heap allocation; yields an empty stream when length `< 2`).
#[derive(Debug)]
pub struct IterPairs(());

// SAFETY: `It: PureIterClone` guarantees safe cursor cloning, producing a finite zero-allocation `PairsIter`.
unsafe impl<It> PureFunc<It> for IterPairs
where
    It: PureIterClone,
    It::Item: PureClone,
{
    type Output = PairsIter<It>;

    #[inline]
    fn call(input: It) -> Self::Output {
        PairsIter::new(input)
    }
}

/// Dual-stream lockstep zipping operator: `(L, R) -> ZipIter<L, R>`.
#[derive(Debug)]
pub struct IterZip(());

// SAFETY: Only constructs the lazy zero-allocation wrapper `ZipIter`, producing a valid `PureIter`.
unsafe impl<L, R> PureFunc<(L, R)> for IterZip
where
    L: PureIter,
    L::Item: PureDrop,
    R: PureIter,
{
    type Output = ZipIter<L, R>;

    #[inline]
    fn call((left, right): (L, R)) -> Self::Output {
        ZipIter::new(left, right)
    }
}

/// Lookahead chunking adapter operator: `It -> SplitBeforeIter<It, P>` (starts a new non-empty sub-stream before each element satisfying `P`; empty input yields an empty stream).
///
/// Ideal for zero-allocation `no_std` validation of structured subtag sequences grouped by key headers (e.g., splitting key-value runs on 2-byte keys before validating each chunk's length and values).
pub struct IterSplitBefore<P>(Invariant<P>);

impl<P> fmt::Debug for IterSplitBefore<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterSplitBefore")
    }
}

// SAFETY: `It: PureIterClone` and `It::Item: PureClone` guarantee finite, deterministic, zero-allocation lazy chunking.
unsafe impl<It, P> PureFunc<It> for IterSplitBefore<P>
where
    It: PureIterClone,
    It::Item: PureClone,
    P: PureFunc<It::Item, Output = bool>,
{
    type Output = SplitBeforeIter<It, P>;

    #[inline]
    fn call(input: It) -> Self::Output {
        SplitBeforeIter::new(input)
    }
}

// ============================================================================
// 3. Terminal consumer operators (vacuous truth of `IterAll`, vacuous falsehood of `IterAny`, and De Morgan duality)
// ============================================================================

/// Universal quantifier predicate over a pure stream: `It -> ∀x ∈ It. P(x)` (negation: [`IterAny<Not<P>>`]).
///
/// # Vacuous Truth
///
/// When the input stream is empty, no counterexample exists, so this predicate strictly returns **`true`** (matching std `Iterator::all` and first-order logic);
/// upon encountering the first element where `P(x) == false`, it short-circuits to `false` and safely drops the remaining cursor via `PureIter: PureDrop`.
/// To require "non-empty AND all elements satisfy `P`", explicitly combine `AndFork<IsNonEmpty, AllElems<P>>` or `AndFork<IterIsNonEmpty, IterAll<P>>`.
pub struct IterAll<P>(Invariant<P>);

/// Existential quantifier predicate over a pure stream: `It -> ∃x ∈ It. P(x)` (negation: [`IterAll<Not<P>>`]).
///
/// # Vacuous Falsehood
///
/// When the input stream is empty, no witness exists, so this predicate strictly returns **`false`** (matching std `Iterator::any` and first-order logic);
/// upon encountering the first element where `P(x) == true`, it short-circuits to `true` and safely drops the remaining cursor via `PureIter: PureDrop`.
pub struct IterAny<P>(Invariant<P>);

impl<P> fmt::Debug for IterAll<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterAll")
    }
}

impl<P> fmt::Debug for IterAny<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterAny")
    }
}

// SAFETY: `It: PureIter` guarantees finite termination and side-effect-free `PureDrop` on short-circuit; returns `true` on empty streams and short-circuits on the first `false`.
unsafe impl<It, P> PureFunc<It> for IterAll<P>
where
    It: PureIter,
    P: Pred<It::Item>,
{
    type Output = bool;

    #[inline]
    fn call(mut input: It) -> bool {
        while let Some(item) = input.next() {
            if !P::call(item) {
                return false;
            }
        }
        true
    }
}

// SAFETY: `It: PureIter` guarantees finite termination and side-effect-free `PureDrop` on short-circuit; returns `false` on empty streams and short-circuits on the first `true`.
unsafe impl<It, P> PureFunc<It> for IterAny<P>
where
    It: PureIter,
    P: Pred<It::Item>,
{
    type Output = bool;

    #[inline]
    fn call(mut input: It) -> bool {
        while let Some(item) = input.next() {
            if P::call(item) {
                return true;
            }
        }
        false
    }
}

// SAFETY: De Morgan quantifier duality `!(∀x. P(x)) == ∃x. !P(x)` holds strictly on both empty streams (`!true == false`) and arbitrary finite non-empty streams over identical domains.
unsafe impl<P: HasNot> HasNot for IterAll<P> {
    type Not = IterAny<Not<P>>;
}

// SAFETY: Strict symmetric inverse of `HasNot for IterAll<P>` (`!false == true` also holds on empty streams).
unsafe impl<P: HasNot> HasNot for IterAny<P> {
    type Not = IterAll<Not<P>>;
}

/// Empty-stream predicate: `It -> bool` (negation: [`IterIsNonEmpty`]; returns `true` on empty streams and inspects at most one element before returning `false`).
#[derive(Debug)]
pub struct IterIsEmpty(());

/// Non-empty-stream predicate: `It -> bool` (negation: [`IterIsEmpty`]; inspects at most one element before returning `true`, and returns `false` on empty streams).
#[derive(Debug)]
pub struct IterIsNonEmpty(());

// SAFETY: Advances at most 1 step; drops any pulled first item via `It::Item: PureDrop` and the remaining cursor via `It: PureDrop`.
unsafe impl<It> PureFunc<It> for IterIsEmpty
where
    It: PureIter,
    It::Item: PureDrop,
{
    type Output = bool;

    #[inline]
    fn call(mut input: It) -> bool {
        input.next().is_none()
    }
}

// SAFETY: Shares the exact input domain of `IterIsEmpty` with strictly complementary truth values.
unsafe impl<It> PureFunc<It> for IterIsNonEmpty
where
    It: PureIter,
    It::Item: PureDrop,
{
    type Output = bool;

    #[inline]
    fn call(mut input: It) -> bool {
        input.next().is_some()
    }
}

// SAFETY: Strictly complementary duals.
unsafe impl HasNot for IterIsEmpty {
    type Not = IterIsNonEmpty;
}

// SAFETY: Strictly complementary duals.
unsafe impl HasNot for IterIsNonEmpty {
    type Not = IterIsEmpty;
}

/// Stream element-counting operator: `It -> usize` (traverses a finite stream with saturating count; requires `It::Item: PureDrop`).
#[derive(Debug)]
pub struct IterCount(());

// SAFETY: Finite stream always terminates; dropped elements are side-effect free via `PureDrop`, and saturating addition prevents overflow panics.
unsafe impl<It> PureFunc<It> for IterCount
where
    It: PureIter,
    It::Item: PureDrop,
{
    type Output = usize;

    #[inline]
    fn call(mut input: It) -> usize {
        let mut count = 0_usize;
        while input.next().is_some() {
            count = count.saturating_add(1);
        }
        count
    }
}

/// Stream first-element consumer: `It -> Option<It::Item>` (advances at most 1 step; does not require `It::Item: PureDrop`).
#[derive(Debug)]
pub struct IterFirst(());

// SAFETY: Advances at most 1 step, safely drops the remaining cursor via `It: PureDrop`, and returns ownership of the first item unchanged.
unsafe impl<It: PureIter> PureFunc<It> for IterFirst {
    type Output = Option<It::Item>;

    #[inline]
    fn call(mut input: It) -> Option<It::Item> {
        input.next()
    }
}

/// Stream last-element consumer: `It -> Option<It::Item>` (requires `It::Item: PureDrop` to drop preceding items safely).
#[derive(Debug)]
pub struct IterLast(());

// SAFETY: Finite stream always terminates; overwritten earlier items are dropped side-effect free via `PureDrop`.
unsafe impl<It> PureFunc<It> for IterLast
where
    It: PureIter,
    It::Item: PureDrop,
{
    type Output = Option<It::Item>;

    #[inline]
    fn call(mut input: It) -> Option<It::Item> {
        let mut last = None;
        while let Some(item) = input.next() {
            last = Some(item);
        }
        last
    }
}

/// Zero-based `N`-th stream element consumer: `It -> Option<It::Item>` (skips the first `N` items; requires `It::Item: PureDrop`).
#[derive(Debug)]
pub struct IterNth<const N: usize>(());

// SAFETY: Advances at most `N + 1` steps; skipped items are dropped side-effect free via `PureDrop`, and the target item is returned unchanged.
unsafe impl<const N: usize, It> PureFunc<It> for IterNth<N>
where
    It: PureIter,
    It::Item: PureDrop,
{
    type Output = Option<It::Item>;

    #[inline]
    fn call(mut input: It) -> Option<It::Item> {
        let mut remaining = N;
        while let Some(next_rem) = remaining.checked_sub(1) {
            input.next()?;
            remaining = next_rem;
        }
        input.next()
    }
}

/// Finite stream left-fold reduction operator: `It -> Acc` (initializes state via `Init::call(())`, then updates via `Step::call((acc, item))` until exhaustion).
///
/// Well suited for expressing finite-state-machine validators with zero `unsafe` in point-free pipelines (e.g., phased grammars such as RFC 6067 `u`-extensions and RFC 6497 `t`-extensions).
pub struct IterFold<Init, Step>(Invariant<(Init, Step)>);

impl<Init, Step> fmt::Debug for IterFold<Init, Step> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IterFold")
    }
}

// SAFETY: `Init` and `Step` are terminating, side-effect-free `PureFunc`s and `It` is finite, so the fold deterministically returns a final state in finitely many steps.
unsafe impl<It, Init, Step> PureFunc<It> for IterFold<Init, Step>
where
    It: PureIter,
    Init: PureFunc<()>,
    Step: PureFunc<(Init::Output, It::Item), Output = Init::Output>,
{
    type Output = Init::Output;

    #[inline]
    fn call(mut input: It) -> Self::Output {
        let mut acc = Init::call(());
        while let Some(item) = input.next() {
            acc = Step::call((acc, item));
        }
        acc
    }
}

// ============================================================================
// 4. Common transparent combinator aliases (zero duplicated logic; reuses core operators and De Morgan folding)
// ============================================================================

/// Container universal quantifier alias: `&'a T -> ∀e ∈ Elems(x). P(e)` (`true` on empty containers; negates to `Then<Elems, IterAny<Not<P>>>`).
pub type AllElems<P> = Then<Elems, IterAll<P>>;

/// Container existential quantifier alias: `&'a T -> ∃e ∈ Elems(x). P(e)` (`false` on empty containers; negates to `Then<Elems, IterAll<Not<P>>>`).
pub type AnyElem<P> = Then<Elems, IterAny<P>>;

/// Byte-sequence universal quantifier alias: `&'a T -> ∀b ∈ Bytes(x). P(b)` (`true` on empty sequences; items are `&'a u8`).
pub type AllBytes<P> = Then<Bytes, IterAll<P>>;

/// Byte-sequence existential quantifier alias: `&'a T -> ∃b ∈ Bytes(x). P(b)` (`false` on empty sequences; items are `&'a u8`).
pub type AnyByte<P> = Then<Bytes, IterAny<P>>;

/// Character-sequence universal quantifier alias: `&'a T -> ∀c ∈ Chars(x). P(c)` (`true` on empty strings; items are `char`).
pub type AllChars<P> = Then<Chars, IterAll<P>>;

/// Character-sequence existential quantifier alias: `&'a T -> ∃c ∈ Chars(x). P(c)` (`false` on empty strings; items are `char`).
pub type AnyChar<P> = Then<Chars, IterAny<P>>;

/// Stream pairwise-distinctness alias: requires `!EqPred((e_i, e_j))` for all `i < j` (vacuously `true` when length `< 2`).
///
/// **Complexity note**: Built on zero-allocation [`IterPairs`] with `O(n²)` worst-case time complexity;
/// for untrusted large inputs, prepend an upper length bound (e.g., `AndFork<LenLe<...>, ...>`) to guard against CPU `DoS`.
pub type IterAllDistinct<EqPred> = Then<IterPairs, IterAll<Not<EqPred>>>;

/// Stream adjacent-order predicate alias: requires `OrdPred((e_i, e_{i+1}))` for every adjacent pair (vacuously `true` when length `< 2`).
pub type IterIsSortedBy<OrdPred> = Then<IterWindows2, IterAll<OrdPred>>;

/// Container global pairwise-distinctness alias (vacuously `true` when length `< 2`; zero-allocation via [`IterPairs`] with `O(n²)` worst-case time — prepend a length cap for untrusted large inputs).
pub type AllElemsDistinct<EqPred> = Then<Elems, IterAllDistinct<EqPred>>;

/// Container ordering predicate alias under a binary relation `OrdPred` (vacuously `true` when length `< 2`).
pub type IsElemsSortedBy<OrdPred> = Then<Elems, IterIsSortedBy<OrdPred>>;

/// Stream element-count equality predicate alias: `count == N` (negation: [`IterCountNe<N>`]).
pub type IterCountEq<const N: usize> = Then<IterCount, ByRef<EqConst<Const<Usize<N>>>>>;
/// Stream element-count inequality predicate alias: `count != N` (negation: [`IterCountEq<N>`]).
pub type IterCountNe<const N: usize> = Then<IterCount, ByRef<NeConst<Const<Usize<N>>>>>;
/// Stream element-count strict less-than predicate alias: `count < N` (negation: [`IterCountGe<N>`]).
pub type IterCountLt<const N: usize> = Then<IterCount, ByRef<LtConst<Const<Usize<N>>>>>;
/// Stream element-count less-than-or-equal predicate alias: `count <= N` (negation: [`IterCountGt<N>`]).
pub type IterCountLe<const N: usize> = Then<IterCount, ByRef<LeConst<Const<Usize<N>>>>>;
/// Stream element-count strict greater-than predicate alias: `count > N` (negation: [`IterCountLe<N>`]).
pub type IterCountGt<const N: usize> = Then<IterCount, ByRef<GtConst<Const<Usize<N>>>>>;
/// Stream element-count greater-than-or-equal predicate alias: `count >= N` (negation: [`IterCountLt<N>`]).
pub type IterCountGe<const N: usize> = Then<IterCount, ByRef<GeConst<Const<Usize<N>>>>>;

/// Stream element-count closed-interval predicate alias: `LO <= count <= HI` (`[LO, HI]`; degenerate empty ranges such as `LO > HI` always return `false`; underlying [`IterCount`] saturates at `usize::MAX` on extremely long streams).
pub type IterCountInRangeClosedClosed<const LO: usize, const HI: usize> =
    Then<IterCount, ByRef<InRangeClosedClosed<Const<Usize<LO>>, Const<Usize<HI>>>>>;
/// Stream element-count open-interval predicate alias: `LO < count < HI` (`(LO, HI)`; degenerate empty ranges such as `LO + 1 >= HI` always return `false`).
pub type IterCountInRangeOpenOpen<const LO: usize, const HI: usize> =
    Then<IterCount, ByRef<InRangeOpenOpen<Const<Usize<LO>>, Const<Usize<HI>>>>>;
/// Stream element-count half-open `[LO, HI)` predicate alias: `LO <= count < HI` (degenerate empty ranges such as `LO >= HI` always return `false`).
pub type IterCountInRangeClosedOpen<const LO: usize, const HI: usize> =
    Then<IterCount, ByRef<InRangeClosedOpen<Const<Usize<LO>>, Const<Usize<HI>>>>>;
/// Stream element-count half-open `(LO, HI]` predicate alias: `LO < count <= HI` (degenerate empty ranges such as `LO >= HI` always return `false`).
pub type IterCountInRangeOpenClosed<const LO: usize, const HI: usize> =
    Then<IterCount, ByRef<InRangeOpenClosed<Const<Usize<LO>>, Const<Usize<HI>>>>>;

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use crate::func::branch::IsSomeAnd;
    use crate::func::cmp::{EqConst, EqRef, Ge0, Gt0, Le0, LeRef, LtRef, NeRef};
    use crate::func::constant::{Const, U8, Usize};
    use crate::func::int::IsEven;
    use crate::func::len::{IsNonEmpty, Len};
    use crate::func::logic::{AndFork, False, True};
    use crate::func::proj::Proj;
    use crate::func::wire::single::{Always, ByRef, Then};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::Not;
    use crate::subset::Subset;
    use crate::subset::exact::OrBranch;

    use super::{
        AllBytes, AllChars, AllElems, AllElemsDistinct, AnyByte, AnyChar, AnyElem, Bytes, Elems,
        IsElemsSortedBy, IterAll, IterAllDistinct, IterAny, IterCount, IterEnumerate, IterFilter,
        IterFirst, IterFold, IterIsEmpty, IterIsNonEmpty, IterIsSortedBy, IterLast, IterMap,
        IterNth, IterPairs, IterSkip, IterSkipWhile, IterTake, IterTakeWhile, IterWindows2,
        IterZip, SplitByte, SplitChar,
    };

    struct IsCharLowerAscii;
    impl crate::pure::pred::AutoNot for IsCharLowerAscii {}
    // SAFETY: Pure read-only character classification.
    unsafe impl PureFunc<char> for IsCharLowerAscii {
        type Output = bool;
        fn call(c: char) -> bool {
            c.is_ascii_lowercase()
        }
    }

    struct SumStep;
    // SAFETY: Pure saturating addition.
    unsafe impl<'a> PureFunc<(usize, &'a u8)> for SumStep {
        type Output = usize;
        fn call((acc, b): (usize, &'a u8)) -> usize {
            acc.saturating_add(usize::from(*b))
        }
    }

    struct AddOneU8;
    // SAFETY: Pure saturating increment.
    unsafe impl<'a> PureFunc<&'a u8> for AddOneU8 {
        type Output = u8;
        fn call(b: &'a u8) -> u8 {
            b.saturating_add(1)
        }
    }

    #[test]
    fn iter_all_vacuous_truth_and_any_vacuous_falsehood_and_duality_work() {
        type NonEmptyAllPos = AndFork<IsNonEmpty, AllElems<Gt0>>;

        // 1. Strict involutive De Morgan folding checks
        let _: fn(Not<IterAll<Gt0>>) -> IterAny<Le0> = |x| x;
        let _: fn(Not<IterAny<Gt0>>) -> IterAll<Le0> = |x| x;
        let _: fn(Not<AllElems<Gt0>>) -> AnyElem<Le0> = |x| x;
        let _: fn(Not<AnyElem<Gt0>>) -> AllElems<Le0> = |x| x;
        let _: fn(Not<IterIsEmpty>) -> IterIsNonEmpty = |x| x;
        let _: fn(Not<IterIsNonEmpty>) -> IterIsEmpty = |x| x;

        // 2. Vacuous truth (`IterAll => true`) and vacuous falsehood (`IterAny => false`) on empty slices and arrays
        let empty: &[i32] = &[];
        assert!(AllElems::<Gt0>::call(empty));
        assert!(AllElems::<Always<False>>::call(empty));
        assert!(!AnyElem::<Gt0>::call(empty));
        assert!(!AnyElem::<Always<True>>::call(empty));
        assert!(Then::<Elems, IterIsEmpty>::call(empty));
        assert!(!Then::<Elems, IterIsNonEmpty>::call(empty));

        let empty_arr: [i32; 0] = [];
        assert!(AllElems::<Always<False>>::call(&empty_arr));
        assert!(!AnyElem::<Always<True>>::call(&empty_arr));

        // 3. Non-empty + universal conjunction (explicitly ruling out vacuous truth) + lossless exact proof decomposition
        let err_empty = Subset::<NonEmptyAllPos, [i32]>::try_from_ref(empty)
            .expect_err("empty must fail NonEmptyAllPos");
        assert!(matches!(err_empty.into_branch(), OrBranch::First(_)));

        let bad_neg: &[i32] = &[1, -2, 3];
        let err_neg =
            Subset::<NonEmptyAllPos, [i32]>::try_from_ref(bad_neg).expect_err("contains negative");
        assert!(matches!(err_neg.into_branch(), OrBranch::Second(_)));

        let good: &[i32] = &[1, 2, 3];
        assert!(Subset::<NonEmptyAllPos, [i32]>::try_from_ref(good).is_ok());

        // 4. Vacuous truth/falsehood boundary cases for `Bytes` and `Chars`
        assert!(AllBytes::<Always<False>>::call(""));
        assert!(!AnyByte::<Always<True>>::call(""));
        assert!(AllChars::<Always<False>>::call(""));
        assert!(!AnyChar::<Always<True>>::call(""));
        assert!(AllChars::<IsCharLowerAscii>::call("abc"));
        assert!(!AllChars::<IsCharLowerAscii>::call("abC"));
        assert!(AnyChar::<IsCharLowerAscii>::call("12a3"));
        assert!(AnyByte::<EqConst<Const<U8<b'-'>>>>::call("en-US"));
        assert!(!AnyByte::<EqConst<Const<U8<b'-'>>>>::call("en"));
    }

    #[test]
    fn split_byte_split_char_windows_pairs_and_adapters_work() {
        type NonEmptyDashSegs = Then<SplitByte<b'-'>, IterAll<IsNonEmpty>>;
        type NonEmptyCommaStrs = Then<SplitChar<','>, IterAll<IsNonEmpty>>;
        type DistinctSegs = Then<SplitByte<b'-'>, IterAllDistinct<EqRef>>;
        type TakeWhileEvenCount = Then<Elems, Then<IterTakeWhile<IsEven>, IterCount>>;
        type SkipWhileEvenFirst = Then<Elems, Then<IterSkipWhile<IsEven>, IterFirst>>;
        type FilterGt0Skip1Take2Last =
            Then<Elems, Then<IterFilter<Gt0>, Then<IterSkip<1>, Then<IterTake<2>, IterLast>>>>;
        type Nth3Is5 = Then<Elems, Then<IterNth<3>, IsSomeAnd<Gt0>>>;
        type EnumerateLastIdx =
            Then<Elems, Then<IterEnumerate, Then<IterLast, IsSomeAnd<Then<Proj<0>, ByRef<Ge0>>>>>>;
        type SumBytes = Then<Bytes, IterFold<Const<Usize<0>>, SumStep>>;
        type MapFirst = Then<Bytes, Then<IterMap<AddOneU8>, IterFirst>>;
        type FirstSegLen2 = Then<
            SplitByte<b'-'>,
            Then<IterFirst, IsSomeAnd<Then<Len, ByRef<EqConst<Const<Usize<2>>>>>>>,
        >;

        // 1. `SplitByte` / `SplitChar` never yield empty streams: empty strings, leading/trailing/consecutive delimiters produce empty segments and are rejected by `IsNonEmpty`
        assert!(!NonEmptyDashSegs::call(""));
        assert!(!NonEmptyDashSegs::call("-en"));
        assert!(!NonEmptyDashSegs::call("en-"));
        assert!(!NonEmptyDashSegs::call("en--us"));
        assert!(NonEmptyDashSegs::call("en"));
        assert!(NonEmptyDashSegs::call("en-Latn-US"));
        assert_eq!(Then::<SplitByte<b'-'>, IterCount>::call(""), 1);
        assert_eq!(Then::<SplitByte<b'-'>, IterCount>::call("a-b-c"), 3);

        assert!(!NonEmptyCommaStrs::call(""));
        assert!(!NonEmptyCommaStrs::call("a,,b"));
        assert!(NonEmptyCommaStrs::call("a,b,c"));

        // 2. Vacuous truth and exact checks for `IterWindows2` and `IterPairs` on 0 / 1 / multiple elements
        let s0: &[i32] = &[];
        let s1: &[i32] = &[42];
        let sorted: &[i32] = &[1, 2, 2, 5];
        let strict_sorted: &[i32] = &[1, 2, 5];
        let unsorted: &[i32] = &[1, 3, 2];

        assert!(IsElemsSortedBy::<LeRef>::call(s0));
        assert!(IsElemsSortedBy::<LeRef>::call(s1));
        assert!(IsElemsSortedBy::<LeRef>::call(sorted));
        assert!(!IsElemsSortedBy::<LtRef>::call(sorted));
        assert!(IsElemsSortedBy::<LtRef>::call(strict_sorted));
        assert!(!IsElemsSortedBy::<LeRef>::call(unsorted));

        assert!(AllElemsDistinct::<EqRef>::call(s0));
        assert!(AllElemsDistinct::<EqRef>::call(s1));
        assert!(AllElemsDistinct::<EqRef>::call(strict_sorted));
        assert!(!AllElemsDistinct::<EqRef>::call(sorted));
        assert!(!AllElemsDistinct::<EqRef>::call(&[1_i32, 2, 3, 1][..]));

        // Deduplication after splitting (modeling BCP 47 duplicate subtag checks)
        assert!(DistinctSegs::call("en-fonipa-nedis"));
        assert!(!DistinctSegs::call("en-fonipa-nedis-fonipa"));

        // 3. Full suite of intermediate adapters and terminal consumers
        let nums: [i32; 6] = [0, 2, 4, 5, 6, 8];
        assert_eq!(TakeWhileEvenCount::call(&nums), 3);
        assert_eq!(SkipWhileEvenFirst::call(&nums), Some(&5));
        assert_eq!(FilterGt0Skip1Take2Last::call(&nums), Some(&5));
        assert!(Nth3Is5::call(&nums));
        assert_eq!(Then::<Elems, IterNth<99>>::call(&nums), None);
        assert!(EnumerateLastIdx::call(&nums));

        // Map + Fold (zero-unsafe byte summation)
        assert_eq!(SumBytes::call(&[10_u8, 20, 30]), 60);
        assert_eq!(SumBytes::call(&[0_u8; 0]), 0);
        assert_eq!(MapFirst::call(&[9_u8, 2]), Some(10));

        // Zip dual-stream pairing
        let a = [1_u8, 2, 3];
        let b = [1_u8, 2, 4];
        let zipped = IterZip::call((Elems::call(&a), Elems::call(&b)));
        assert!(!IterAll::<EqRef>::call(zipped));
        let zipped_ne = IterZip::call((Elems::call(&a), Elems::call(&b)));
        assert!(IterAny::<NeRef>::call(zipped_ne));

        // Combinator alias checks: Windows2/Pairs/IsSorted/Distinct applied directly to streams
        assert!(IterIsSortedBy::<LtRef>::call(Elems::call(&[1_i32, 2, 3])));
        assert_eq!(
            Then::<IterWindows2, IterCount>::call(Elems::call(&[1_i32, 2, 3])),
            2
        );
        assert_eq!(
            Then::<IterPairs, IterCount>::call(Elems::call(&[1_i32, 2, 3, 4])),
            6
        );

        // Arrays containing `Cell` cannot pass through `Elems`, while string/slice byte views remain unaffected
        let _cell_arr = [Cell::new(1_u8)];
        assert!(FirstSegLen2::call("zh-CN"));

        // 4. Boundary cases: `IterTake<0>`, `IterSkip<0>`, oversized `IterSkip<99>`, and fused behavior after `PairsIter` exhaustion
        assert_eq!(Then::<Elems, Then<IterTake<0>, IterCount>>::call(&nums), 0);
        assert_eq!(Then::<Elems, Then<IterSkip<0>, IterCount>>::call(&nums), 6);
        assert_eq!(Then::<Elems, Then<IterSkip<99>, IterCount>>::call(&nums), 0);
        assert_eq!(
            Then::<Elems, Then<IterTake<0>, IterFirst>>::call(&nums),
            None
        );

        let mut pairs = IterPairs::call(Elems::call(&[10_i32, 20]));
        assert_eq!(
            crate::pure::iter::PureIter::next(&mut pairs),
            Some((&10, &20))
        );
        assert_eq!(crate::pure::iter::PureIter::next(&mut pairs), None);
        // Advance again to verify fused behavior
        assert_eq!(crate::pure::iter::PureIter::next(&mut pairs), None);
    }

    #[test]
    fn filter_take_while_skip_while_accept_plain_pure_bool_funcs_without_has_not() {
        struct OnlyPurePositive;
        // SAFETY: Pure scalar comparison.
        unsafe impl<'a> PureFunc<&'a i32> for OnlyPurePositive {
            type Output = bool;
            fn call(x: &'a i32) -> bool {
                *x > 0
            }
        }

        let mixed = [3_i32, 1, -2, 4, 0, 5];
        assert_eq!(
            Then::<Elems, Then<IterFilter<OnlyPurePositive>, IterCount>>::call(&mixed),
            4
        );
        assert_eq!(
            Then::<Elems, Then<IterTakeWhile<OnlyPurePositive>, IterCount>>::call(&mixed),
            2
        );
        assert_eq!(
            Then::<Elems, Then<IterSkipWhile<OnlyPurePositive>, IterFirst>>::call(&mixed),
            Some(&-2)
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn alloc_ordered_containers_pure_iter_work() {
        use alloc::collections::{BTreeMap, BTreeSet, LinkedList, VecDeque};
        use alloc::string::String;
        use alloc::vec;

        type KeysPosValsNonEmpty = AllElems<AndFork<Then<Proj<0>, Gt0>, Then<Proj<1>, IsNonEmpty>>>;

        let v = vec![2_i32, 4, 6];
        assert!(
            Subset::<AllElems<AndFork<Gt0, IsEven>>, alloc::vec::Vec<i32>>::try_from_val(v).is_ok()
        );

        // Force a wrapped-around `VecDeque` (both `as_slices()` halves non-empty) to verify `DequeElemIter` iterates strictly in logical order
        let mut dq = VecDeque::with_capacity(4);
        dq.push_back(b'a');
        dq.push_back(b'b');
        dq.push_front(b'z');
        dq.push_back(b'd');
        assert!(!dq.as_slices().0.is_empty() && !dq.as_slices().1.is_empty());
        assert_eq!(Then::<Bytes, IterCount>::call(&dq), 4);
        assert!(AllElems::<Gt0>::call(&dq));
        assert_eq!(Then::<Bytes, IterFirst>::call(&dq).copied(), Some(b'z'));
        assert_eq!(Then::<Bytes, IterLast>::call(&dq).copied(), Some(b'd'));

        let mut ll = LinkedList::new();
        ll.push_back(1_i32);
        ll.push_back(3);
        ll.push_back(5);
        assert!(IsElemsSortedBy::<LtRef>::call(&ll));

        let mut bset = BTreeSet::new();
        bset.insert(10_i32);
        bset.insert(20);
        bset.insert(30);
        assert!(AllElems::<Gt0>::call(&bset));
        assert!(IsElemsSortedBy::<LtRef>::call(&bset));

        let mut bmap = BTreeMap::new();
        bmap.insert(1_i32, String::from("a"));
        bmap.insert(2, String::from("bc"));
        assert!(Subset::<KeysPosValsNonEmpty, BTreeMap<i32, String>>::try_from_val(bmap).is_ok());

        // Cover `Clone` (driven by `IterPairs`), `Debug`, and empty-container edge cases for all 4 ordered container pure iterators
        let dq_nums: VecDeque<i32> = [1, 2, 3].into_iter().collect();
        let dq_it = Elems::call(&dq_nums);
        assert!(alloc::format!("{dq_it:?}").contains("DequeElemIter"));
        assert_eq!(Then::<Elems, Then<IterPairs, IterCount>>::call(&dq_nums), 3);
        assert!(AllElems::<Gt0>::call(&VecDeque::<i32>::new()));

        let ll_it = Elems::call(&ll);
        assert!(alloc::format!("{ll_it:?}").contains("ListElemIter"));
        assert_eq!(Then::<Elems, Then<IterPairs, IterCount>>::call(&ll), 3);
        assert!(AllElems::<Gt0>::call(&LinkedList::<i32>::new()));

        let bset_it = Elems::call(&bset);
        assert!(alloc::format!("{bset_it:?}").contains("BTreeSetElemIter"));
        assert_eq!(Then::<Elems, Then<IterPairs, IterCount>>::call(&bset), 3);
        assert!(AllElems::<Gt0>::call(&BTreeSet::<i32>::new()));

        let bmap2: BTreeMap<i32, i32> = [(1, 10), (2, 20), (3, 30)].into_iter().collect();
        let bmap_it = Elems::call(&bmap2);
        assert!(alloc::format!("{bmap_it:?}").contains("BTreeMapElemIter"));
        assert_eq!(Then::<Elems, Then<IterPairs, IterCount>>::call(&bmap2), 3);
        assert!(AllElems::<Then<Proj<0>, Gt0>>::call(
            &BTreeMap::<i32, i32>::new()
        ));
    }

    #[test]
    fn iter_split_before_and_iter_count_aliases_express_grouped_segments_whitebox() {
        use crate::func::cmp::InRangeClosedClosed;
        use crate::func::constant::{Const, ConstVal, U8};
        use crate::func::len::LenEq;
        use crate::func::logic::OrFork;
        use crate::func::slice::SplitFirst;
        use crate::func::wire::single::ByRef;

        use super::{
            IterCountEq, IterCountGe, IterCountGt, IterCountInRangeClosedClosed,
            IterCountInRangeClosedOpen, IterCountInRangeOpenClosed, IterCountInRangeOpenOpen,
            IterCountLe, IterCountLt, IterCountNe, IterSplitBefore,
        };

        struct BytesTrue;
        impl ConstVal for BytesTrue {
            type Value = &'static [u8];
            const VAL: &'static [u8] = b"true";
        }
        type ByteLower = ByRef<InRangeClosedClosed<Const<U8<b'a'>>, Const<U8<b'z'>>>>;
        type ByteDigit = ByRef<InRangeClosedClosed<Const<U8<b'0'>>, Const<U8<b'9'>>>>;
        type ByteLowerAlnum = OrFork<ByteLower, ByteDigit>;
        type IsKeySeg = AndFork<
            LenEq<2>,
            Then<
                SplitFirst,
                IsSomeAnd<
                    AndFork<Then<Proj<0>, ByteLowerAlnum>, Then<Proj<1>, AllBytes<ByteLower>>>,
                >,
            >,
        >;
        type ChunkNotRedundantTrue =
            OrFork<IterCountNe<2>, Then<IterNth<1>, IsSomeAnd<Not<EqConst<Const<BytesTrue>>>>>>;
        type ValidGroupedSegments = Then<
            SplitByte<b'-'>,
            Then<
                IterSkip<1>,
                Then<
                    IterSkipWhile<Not<IsKeySeg>>,
                    Then<IterSplitBefore<IsKeySeg>, IterAll<ChunkNotRedundantTrue>>,
                >,
            >,
        >;

        // 1. `IterCount*` comparison and four-way range aliases + dual negation checks
        let _: fn(Not<IterCountEq<2>>) -> IterCountNe<2> = |x| x;
        let _: fn(Not<IterCountLt<2>>) -> IterCountGe<2> = |x| x;
        let _: fn(Not<IterCountLe<2>>) -> IterCountGt<2> = |x| x;

        let arr3 = [1_u8, 2, 3];
        assert!(Then::<Elems, IterCountEq<3>>::call(&arr3));
        assert!(Then::<Elems, IterCountNe<2>>::call(&arr3));
        assert!(Then::<Elems, IterCountLt<4>>::call(&arr3));
        assert!(Then::<Elems, IterCountLe<3>>::call(&arr3));
        assert!(Then::<Elems, IterCountGt<2>>::call(&arr3));
        assert!(Then::<Elems, IterCountGe<3>>::call(&arr3));
        assert!(Then::<Elems, IterCountInRangeClosedClosed<2, 3>>::call(
            &arr3
        ));
        assert!(!Then::<Elems, IterCountInRangeOpenOpen<2, 3>>::call(&arr3));
        assert!(Then::<Elems, IterCountInRangeOpenOpen<2, 4>>::call(&arr3));
        assert!(Then::<Elems, IterCountInRangeClosedOpen<3, 4>>::call(&arr3));
        assert!(!Then::<Elems, IterCountInRangeClosedOpen<2, 3>>::call(
            &arr3
        ));
        assert!(Then::<Elems, IterCountInRangeOpenClosed<2, 3>>::call(&arr3));
        assert!(!Then::<Elems, IterCountInRangeOpenClosed<3, 4>>::call(
            &arr3
        ));

        // 2. Chunked segment validation by 2-byte key header: skip leading attribute segments,
        //    reject redundant 2-segment pairs ending in `"true"`, while accepting 3-segment
        //    `["kn", "true", "foo"]` and valueless single keys `["kb"]`
        assert!(Subset::<ValidGroupedSegments, str>::try_from_ref("u-attr1-ca-gregory-kb").is_ok());
        assert!(Subset::<ValidGroupedSegments, str>::try_from_ref("u-kn-true-foo").is_ok());
        assert!(Subset::<ValidGroupedSegments, str>::try_from_ref("u-attr1-attr2").is_ok());
        assert!(Subset::<ValidGroupedSegments, str>::try_from_ref("u-kf-true").is_err());
        assert!(Subset::<ValidGroupedSegments, str>::try_from_ref("u-ca-gregory-kf-true").is_err());
    }

    #[test]
    fn iter_split_before_boundary_clone_and_debug_cases_work() {
        use crate::pure::iter::PureIter;

        use super::{IterCountEq, IterSplitBefore};

        let empty_slice: &[i32] = &[];
        let mut empty_chunks = IterSplitBefore::<IsEven>::call(Elems::call(empty_slice));
        assert!(empty_chunks.next().is_none());
        assert!(empty_chunks.next().is_none());

        assert_eq!(
            Then::<Elems, Then<IterSplitBefore<IsEven>, IterCount>>::call(&[1_i32]),
            1
        );
        assert_eq!(
            Then::<Elems, Then<IterSplitBefore<IsEven>, IterCount>>::call(&[2_i32]),
            1
        );
        // When the first element already matches `P`, never yield a leading empty chunk: `[2, 1, 4, 3]` -> `[2, 1]`, `[4, 3]`
        assert_eq!(
            Then::<Elems, Then<IterSplitBefore<IsEven>, IterCount>>::call(&[2_i32, 1, 4, 3]),
            2
        );
        // All-matching stream: `[2, 4, 6]` -> 3 singleton chunks
        assert_eq!(
            Then::<Elems, Then<IterSplitBefore<IsEven>, IterCount>>::call(&[2_i32, 4, 6]),
            3
        );
        assert!(Then::<
            Elems,
            Then<IterSplitBefore<IsEven>, IterAll<IterCountEq<1>>>,
        >::call(&[2_i32, 4, 6]));

        let no_match = [1_i32, 3, 5];
        assert_eq!(
            Then::<Elems, Then<IterSplitBefore<IsEven>, IterCount>>::call(&no_match),
            1
        );

        let mixed = [1_i32, 3, 2, 5, 4, 6, 7];
        let mut chunks_mid = IterSplitBefore::<IsEven>::call(Elems::call(&mixed));
        let mut first_ch = chunks_mid.next().expect("chunk 0");
        assert_eq!(first_ch.next(), Some(&1));
        let mut first_ch_clone = first_ch.clone();
        assert_eq!(first_ch.next(), Some(&3));
        assert_eq!(first_ch.next(), None);
        assert_eq!(first_ch_clone.next(), Some(&3));
        assert_eq!(first_ch_clone.next(), None);

        let mut chunks_after_one = chunks_mid.clone();
        let mut rem_lens_a = [0_usize; 3];
        let mut rem_lens_b = [0_usize; 3];
        for i in 0..3 {
            let ch_a = chunks_mid.next().expect("chunk a");
            let ch_b = chunks_after_one.next().expect("chunk b");
            rem_lens_a[i] = IterCount::call(ch_a);
            rem_lens_b[i] = IterCount::call(ch_b);
        }
        assert!(chunks_mid.next().is_none());
        assert!(chunks_after_one.next().is_none());
        assert_eq!(rem_lens_a, [2, 1, 2]);
        assert_eq!(rem_lens_b, [2, 1, 2]);

        assert!(Then::<
            Elems,
            Then<IterSplitBefore<IsEven>, IterAll<IterAllDistinct<EqRef>>>,
        >::call(&mixed));
        assert!(Then::<
            Elems,
            Then<IterSplitBefore<IsEven>, IterAll<IterIsSortedBy<LtRef>>>,
        >::call(&[1_i32, 3, 2, 5, 6, 7]));
        #[cfg(feature = "alloc")]
        {
            let dbg_outer = alloc::format!(
                "{:?}",
                IterSplitBefore::<IsEven>::call(Elems::call(&[2_i32, 3]))
            );
            assert!(dbg_outer.contains("SplitBeforeIter"));
            let mut it_dbg = IterSplitBefore::<IsEven>::call(Elems::call(&[2_i32, 3]));
            let ch_dbg = it_dbg.next().expect("chunk");
            assert!(alloc::format!("{ch_dbg:?}").contains("SplitBeforeChunkIter"));
        }
    }
}
