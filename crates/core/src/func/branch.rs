//! Enum pattern matching and conditional control-flow operators: built on [`crate::pure::variant`] to provide compile-time exhaustive enum matching
//! ([`Match`] / [`MatchOnly`]) with arbitrary variant counts and arm ordering, dependent refinement control flow ([`IfElse`] / [`RefineIf`] / [`AndThen`] / [`ImpliesThen`] / [`OrElse`]),
//! variant injection / variant checks / branchless unwrapping ([`Inject`] / [`IsVariant`] / [`NotVariant`] / [`UnwrapVariant`]),
//! and lightweight specialized operators and transparent syntactic sugar for `Option` and `Result`.
//!
//! # Layer Overview
//!
//! 1. **Generic enum matching and single-arm operators**:
//!    - [`Match<Arms>`] (takes `(val, ctx)`, supporting `1..=16`-tuples and arbitrary-length [`Cons`](crate::pure::variant::Cons) lists) and the context-free alias [`MatchOnly<Arms>`];
//!    - [`OnOnly<V, F>`] ↔ [`NotVariantOrOn<V, Not<F>>`], [`OnCheckOnly<V, F>`] ↔ [`NotVariantOrCheck<V, Not<F>>`], [`MatchExcept<Skipped, Rest>`] ↔ [`SkippedOrMatch<Skipped, Rest::Not>`], and [`IsSkippedVariant<Skipped>`] ↔ [`NotSkippedVariant<Skipped>`] (also serving as exact branch predicates for lossless decomposition in [`crate::subset::exact`]);
//!    - [`Inject<V, Target>`], [`IsVariant<V>`] ↔ [`NotVariant<V>`] (checks only the discriminant, supporting variants with interior-mutable payloads), [`HasVariant`], and branchless [`UnwrapVariant<V>`].
//! 2. **Conditional and dependent refinement control-flow operators**:
//!    - Non-dependent two-way branch [`IfElse<Cond, ThenFn, ElseFn>`];
//!    - Dependent refinement two-way branch [`RefineIf<P, ThenFn, ElseFn>`] (upgrades the input at zero cost to `&Subset<P, T>` or `&Subset<Not<P>, T>`);
//!    - Dependent refinement short-circuiting conjunction [`AndThen<P, Q>`] ↔ dependent implication [`ImpliesThen<P, Not<Q>>`], plus the dependent disjunction alias [`OrElse<P, Q>`].
//! 3. **Specialized `Option` / `Result` operators and transparent sugar**:
//!    - Discriminant leaf predicates: [`IsSome`] ↔ [`IsNone`], [`IsOk`] ↔ [`IsErr`] (covering both by-value `Option`/`Result` and shared-reference `&T` view penetration, permitting interior-mutable payloads);
//!    - Lightweight single-arm dual predicates: [`IsSomeAnd<P>`] ↔ [`IsNoneOr<Not<P>>`], [`IsOkAnd<P>`] ↔ [`IsErrOr<Not<P>>`], [`IsErrAnd<Q>`] ↔ [`IsOkOr<Not<Q>>`]
//!      (covering both by-value `Option`/`Result` — e.g., chained directly after [`TryIndex`](crate::func::index::TryIndex) — and shared-reference `&T` view penetration);
//!    - View projections and functor helpers: [`OptAsView`], [`ResAsView`], [`ResOkView`], [`ResErrView`], [`MapOpt`], [`MapRes`], [`ZipOpt`], [`ZipRes`];
//!    - Transparent combinator aliases: [`MatchOpt`], [`MatchRes`], [`MatchResOnly`], [`MatchIfBranch`], [`MatchControlFlow`], [`IfSome`], [`IfOk`], [`UnwrapSome`], [`UnwrapOk`], [`UnwrapErr`].

use core::cmp::Ordering;
use core::net::{IpAddr, SocketAddr};
use core::num::FpCategory;

use crate::Invariant;
use crate::func::proj::Proj;
use crate::func::wire::pair::{PipeLeft, UnitRight};
use crate::func::wire::single::Then;
use crate::pure::func::PureFunc;
use crate::pure::pred::{HasNot, Not, Pred, PredOnView};
use crate::pure::ty::{HasBase, PureDrop};
use crate::pure::variant::{
    BaseEnum, BaseHasVariant, BaseVariantExtract, HasVariant, HasVariants, IfBranchView, IntoCons,
    MatchVariants, NegateArms, On, SkipVariants, Variant, VariantCheck, VariantExtract,
    VariantInject, boolean, bound, control_flow, eval_match, eval_match_except, fp_category,
    if_branch, ip_addr, option, ordering, poll, result, socket_addr,
};
use crate::pure::view::{BoundView, HasView, OptionView, PollView, ResultView};
use crate::subset::Subset;

// ============================================================================
// 1. Generic compile-time exhaustive enum matching and single-arm / residual matching operators
// ============================================================================

/// Generic compile-time exhaustive enum matching operator: `((val, ctx): (E, C)) -> Output`.
///
/// As type-level sugar for arm lists, `Arms` accepts `1..=16`-tuples (e.g., `(On<VarA, F>, On<VarB, G>)` or `(On<VarA, F>, Wild<H>)`) and arbitrary-length [`Cons`](crate::pure::variant::Cons) lists
/// (note: runtime data tuple carriers themselves match std's `1..=12` limit).
/// Variant arms may appear in any order; exhaustiveness and absence of duplicates are verified statically at compile time. When all arms implement [`NegateArms`], [`Not<Match<Arms>>`](Not) folds directly to `Match<Arms::Not>`.
///
/// ```
/// use fy_refine_core::func::branch::MatchOnly;
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::logic::True;
/// use fy_refine_core::func::proj::Proj;
/// use fy_refine_core::func::wire::single::{Always, Then};
/// use fy_refine_core::pure::variant::{On, option};
/// use fy_refine_core::subset::Subset;
///
/// // `None` always passes; `Some(v)` requires `v > 0` (arm order is arbitrary).
/// type NoneOrPos = MatchOnly<(
///     On<option::None, Always<True>>,
///     On<option::Some, Then<Proj<0>, Gt0>>,
/// )>;
/// assert!(Subset::<NoneOrPos, Option<i32>>::try_from_val(None).is_ok());
/// assert!(Subset::<NoneOrPos, Option<i32>>::try_from_val(Some(7)).is_ok());
/// assert!(Subset::<NoneOrPos, Option<i32>>::try_from_val(Some(-3)).is_err());
/// ```
///
/// Omitting a reachable variant is rejected at compile time (`E0277`):
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::branch::MatchOnly;
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::proj::Proj;
/// use fy_refine_core::func::wire::single::Then;
/// use fy_refine_core::pure::variant::{On, option};
/// use fy_refine_core::subset::Subset;
///
/// // Missing the `option::None` arm prevents constructing the refinement subset.
/// type MissingNone = MatchOnly<(On<option::Some, Then<Proj<0>, Gt0>>,)>;
/// let _ = Subset::<MissingNone, Option<u8>>::try_from_val(Some(1_u8));
/// ```
pub struct Match<Arms>(Invariant<Arms>);

/// Context-free exhaustive enum matching alias: `val -> Match<Arms>((val, ()))`.
pub type MatchOnly<Arms> = Then<UnitRight, Match<Arms>>;

// SAFETY: Delegates to `pure::variant::eval_match`; every arm satisfies `PureFunc`, and variant extraction respects the view firewall and zero-drop contract.
unsafe impl<Arms, E, C> PureFunc<(E, C)> for Match<Arms>
where
    E: HasVariants,
    Arms: IntoCons,
    Arms::Cons: MatchVariants<E, E::Variants, C>,
{
    type Output = <Arms::Cons as MatchVariants<E, E::Variants, C>>::Output;

    #[inline]
    fn call((val, ctx): (E, C)) -> Self::Output {
        eval_match::<Arms, E, C>(val, ctx)
    }
}

// SAFETY: `NegateArms` preserves arm order, variant markers, and wildcard position while applying involutive negation arm-by-arm;
// for any valid `(val, ctx)`, the unique matched arm yields the exact opposite boolean value.
unsafe impl<Arms: NegateArms> HasNot for Match<Arms> {
    type Not = Match<Arms::Not>;
}

/// Single-variant hit-and-check operator: `((val, ctx): (E, C)) -> (val is V(p)) && F((p, ctx))`.
///
/// Returns `false` directly when `val` is not variant `V` (requires `E: PureDrop, C: PureDrop`);
/// forms a strict [`HasNot`] dual with [`NotVariantOrOn<V, Not<F>>`], and serves as the exact single-arm predicate after decomposing [`Match`].
pub struct OnOnly<V, F>(Invariant<(V, F)>);

/// Non-target-variant or single-variant check operator: `((val, ctx): (E, C)) -> (val is not V) || F((p, ctx))`.
///
/// Returns `true` directly when `val` is not variant `V` (requires `E: PureDrop, C: PureDrop`);
/// forms a strict [`HasNot`] dual with [`OnOnly<V, Not<F>>`].
pub struct NotVariantOrOn<V, F>(Invariant<(V, F)>);

// SAFETY: Attempts to extract variant `V` via `VariantExtract<V>`: delegates to pure predicate `F` on hit, or safely drops `PureDrop` `(other, ctx)` and returns `false` on miss.
unsafe impl<V, F, E, C> PureFunc<(E, C)> for OnOnly<V, F>
where
    E: VariantExtract<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: Pred<(E::Payload, C)>,
{
    type Output = bool;

    #[inline]
    fn call((val, ctx): (E, C)) -> bool {
        match val.extract() {
            Ok(payload) => F::call((payload, ctx)),
            Err(_) => false,
        }
    }
}

// SAFETY: Attempts to extract variant `V` via `VariantExtract<V>`: delegates to pure predicate `F` on hit, or safely drops `PureDrop` `(other, ctx)` and returns `true` on miss.
unsafe impl<V, F, E, C> PureFunc<(E, C)> for NotVariantOrOn<V, F>
where
    E: VariantExtract<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: Pred<(E::Payload, C)>,
{
    type Output = bool;

    #[inline]
    fn call((val, ctx): (E, C)) -> bool {
        match val.extract() {
            Ok(payload) => F::call((payload, ctx)),
            Err(_) => true,
        }
    }
}

// SAFETY: `OnOnly<V, F>` and `NotVariantOrOn<V, Not<F>>` share symmetric input domains, are complementary via `F: HasNot` on hitting `V`, and return `false`/`true` on miss.
unsafe impl<V, F: HasNot> HasNot for OnOnly<V, F> {
    type Not = NotVariantOrOn<V, Not<F>>;
}

// SAFETY: Strict symmetric inverse of `HasNot for OnOnly<V, F>`.
unsafe impl<V, F: HasNot> HasNot for NotVariantOrOn<V, F> {
    type Not = OnOnly<V, Not<F>>;
}

/// Discriminant-only single-variant hit-and-check operator (without extracting payload): `((val, ctx): (E, C)) -> (val is V) && F((val, ctx))`.
///
/// Relies only on [`VariantCheck<V>`] without touching payloads, supporting variants containing `Cell`/`RefCell`;
/// forms a strict [`HasNot`] dual with [`NotVariantOrCheck<V, Not<F>>`], and serves as the exact single-arm predicate when decomposing [`Match`] with [`OnCheck`](crate::pure::variant::OnCheck).
pub struct OnCheckOnly<V, F>(Invariant<(V, F)>);

/// Discriminant-only non-target-variant or check operator (without extracting payload): `((val, ctx): (E, C)) -> (val is not V) || F((val, ctx))`.
///
/// Forms a strict [`HasNot`] dual with [`OnCheckOnly<V, Not<F>>`].
pub struct NotVariantOrCheck<V, F>(Invariant<(V, F)>);

// SAFETY: Checks the discriminant via `VariantCheck<V>`: passes `(val, ctx)` directly to `F` on hit, or safely drops `PureDrop` `(val, ctx)` and returns `false` on miss.
unsafe impl<V, F, E, C> PureFunc<(E, C)> for OnCheckOnly<V, F>
where
    E: VariantCheck<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: Pred<(E, C)>,
{
    type Output = bool;

    #[inline]
    fn call((val, ctx): (E, C)) -> bool {
        val.is_variant() && F::call((val, ctx))
    }
}

// SAFETY: Strictly complementary to `OnCheckOnly<V, F>`: passes `(val, ctx)` to `F` on hit and returns `true` on miss.
unsafe impl<V, F, E, C> PureFunc<(E, C)> for NotVariantOrCheck<V, F>
where
    E: VariantCheck<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    C: PureDrop,
    F: Pred<(E, C)>,
{
    type Output = bool;

    #[inline]
    fn call((val, ctx): (E, C)) -> bool {
        if val.is_variant() {
            F::call((val, ctx))
        } else {
            true
        }
    }
}

// SAFETY: `OnCheckOnly<V, F>` and `NotVariantOrCheck<V, Not<F>>` share symmetric input domains with strictly complementary truth values.
unsafe impl<V, F: HasNot> HasNot for OnCheckOnly<V, F> {
    type Not = NotVariantOrCheck<V, Not<F>>;
}

// SAFETY: Strict symmetric inverse of `HasNot for OnCheckOnly<V, F>`.
unsafe impl<V, F: HasNot> HasNot for NotVariantOrCheck<V, F> {
    type Not = OnCheckOnly<V, Not<F>>;
}

/// Residual enum matching operator after excluding a list of skipped variants `Skipped`:
/// returns `false` if `val` matches any variant in `Skipped`; otherwise evaluates `Rest` over the remaining variant list `Skipped::Rest`.
///
/// Forms a strict [`HasNot`] dual with [`SkippedOrMatch<Skipped, Rest::Not>`], and serves as the residual branch predicate during stepwise exact decomposition of multi-variant [`Match`].
pub struct MatchExcept<Skipped, Rest>(Invariant<(Skipped, Rest)>);

/// Disjunctive residual enum matching operator returning `true` on any variant in `Skipped` or evaluating `Rest` on the remaining variants:
/// forms a strict [`HasNot`] dual with [`MatchExcept<Skipped, Rest::Not>`].
pub struct SkippedOrMatch<Skipped, Rest>(Invariant<(Skipped, Rest)>);

// SAFETY: Delegates to `pure::variant::eval_match_except` to skip excluded variants and evaluate the residual arms; safely drops `ctx: PureDrop` and returns `false` on skipped variants.
unsafe impl<Skipped, Rest, E, C> PureFunc<(E, C)> for MatchExcept<Skipped, Rest>
where
    E: HasVariants,
    C: PureDrop,
    Skipped: IntoCons,
    Skipped::Cons: SkipVariants<E, E::Variants>,
    Rest: IntoCons,
    Rest::Cons:
        MatchVariants<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C, Output = bool>,
{
    type Output = bool;

    #[inline]
    fn call((val, ctx): (E, C)) -> bool {
        eval_match_except::<Skipped, Rest, E, C>(val, ctx).unwrap_or(false)
    }
}

// SAFETY: Delegates to `pure::variant::eval_match_except` to skip excluded variants and evaluate the residual arms; safely drops `ctx: PureDrop` and returns `true` on skipped variants.
unsafe impl<Skipped, Rest, E, C> PureFunc<(E, C)> for SkippedOrMatch<Skipped, Rest>
where
    E: HasVariants,
    C: PureDrop,
    Skipped: IntoCons,
    Skipped::Cons: SkipVariants<E, E::Variants>,
    Rest: IntoCons,
    Rest::Cons:
        MatchVariants<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C, Output = bool>,
{
    type Output = bool;

    #[inline]
    fn call((val, ctx): (E, C)) -> bool {
        eval_match_except::<Skipped, Rest, E, C>(val, ctx).unwrap_or(true)
    }
}

// SAFETY: `MatchExcept` and `SkippedOrMatch` share symmetric input domains, return `false`/`true` on `Skipped`, and are strictly complementary on remaining variants via `NegateArms`.
unsafe impl<Skipped, Rest: NegateArms> HasNot for MatchExcept<Skipped, Rest> {
    type Not = SkippedOrMatch<Skipped, Rest::Not>;
}

// SAFETY: Strict symmetric inverse of `HasNot for MatchExcept`.
unsafe impl<Skipped, Rest: NegateArms> HasNot for SkippedOrMatch<Skipped, Rest> {
    type Not = MatchExcept<Skipped, Rest::Not>;
}

/// Leaf predicate testing membership in a skipped-variant list: `((val, ctx): (E, C)) -> bool`, returning `true` iff `val` matches any variant in `Skipped`.
///
/// Serves as the terminal leaf branch predicate (`BranchState = NoBranch`) when decomposing [`SkippedOrMatch`], avoiding recursive re-expansion or polluting outer conjunctions;
/// forms a strict [`HasNot`] dual with [`NotSkippedVariant<Skipped>`].
pub struct IsSkippedVariant<Skipped>(Invariant<Skipped>);

/// Leaf predicate testing non-membership in a skipped-variant list: `((val, ctx): (E, C)) -> bool`, returning `true` iff `val` matches none of the variants in `Skipped`.
///
/// Forms a strict [`HasNot`] dual with [`IsSkippedVariant<Skipped>`].
pub struct NotSkippedVariant<Skipped>(Invariant<Skipped>);

// SAFETY: Delegates to `Skipped::Cons::skip(val)` to check whether `val` matches any variant in `Skipped` (returning `None` on hit), safely dropping `PureDrop` carriers.
unsafe impl<Skipped, E, C> PureFunc<(E, C)> for IsSkippedVariant<Skipped>
where
    E: HasVariants + PureDrop,
    C: PureDrop,
    Skipped: IntoCons,
    Skipped::Cons: SkipVariants<E, E::Variants>,
{
    type Output = bool;

    #[inline]
    fn call((val, _ctx): (E, C)) -> bool {
        <Skipped::Cons as SkipVariants<E, E::Variants>>::skip(val).is_none()
    }
}

// SAFETY: Strictly complementary to `IsSkippedVariant<Skipped>`.
unsafe impl<Skipped, E, C> PureFunc<(E, C)> for NotSkippedVariant<Skipped>
where
    E: HasVariants + PureDrop,
    C: PureDrop,
    Skipped: IntoCons,
    Skipped::Cons: SkipVariants<E, E::Variants>,
{
    type Output = bool;

    #[inline]
    fn call((val, _ctx): (E, C)) -> bool {
        <Skipped::Cons as SkipVariants<E, E::Variants>>::skip(val).is_some()
    }
}

// SAFETY: `IsSkippedVariant` and `NotSkippedVariant` share symmetric input domains with strictly complementary truth values.
unsafe impl<Skipped> HasNot for IsSkippedVariant<Skipped> {
    type Not = NotSkippedVariant<Skipped>;
}

// SAFETY: Strict symmetric inverse of `HasNot for IsSkippedVariant`.
unsafe impl<Skipped> HasNot for NotSkippedVariant<Skipped> {
    type Not = IsSkippedVariant<Skipped>;
}

// ============================================================================
// 2. Generic variant injection (`Inject`), checks (`IsVariant` / `NotVariant`), and monotonic branchless unwrapping (`HasVariant` / `UnwrapVariant`)
// ============================================================================

/// Pure single-variant injection operator: `Target::Payload -> Target` (requires `Target: VariantInject<V>`).
pub struct Inject<V, Target>(Invariant<(V, Target)>);

// SAFETY: Delegates to `VariantInject::inject`; terminating, side-effect free, and drop-free.
unsafe impl<V, Target> PureFunc<Target::Payload> for Inject<V, Target>
where
    Target: VariantInject<V>,
    V: Variant<Enum = Target::Enum>,
{
    type Output = Target;

    #[inline]
    fn call(payload: Target::Payload) -> Target {
        Target::inject(payload)
    }
}

/// Generic enum discriminant-only predicate: `E -> bool` (returns `true` iff currently in variant `V`; negation: [`NotVariant<V>`]).
///
/// Uses [`VariantCheck<V>`] to inspect only the immutable discriminant without touching payloads; supports both by-value enums and shared-reference penetration (`&MyEnum`, `&Subset<P, MyEnum>`, etc.),
/// natively accepting variants carrying `Cell`/`RefCell` or other interior-mutable payloads.
pub struct IsVariant<V>(Invariant<V>);

/// Generic enum negated discriminant predicate: `E -> bool` (returns `true` iff NOT currently in variant `V`; negation: [`IsVariant<V>`]).
pub struct NotVariant<V>(Invariant<V>);

// SAFETY: Inspects only the immutable discriminant via `VariantCheck<V>` and safely drops `PureDrop` `input` without touching payloads; terminating and side-effect free.
unsafe impl<V, E> PureFunc<E> for IsVariant<V>
where
    E: VariantCheck<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
{
    type Output = bool;

    #[inline]
    fn call(input: E) -> bool {
        input.is_variant()
    }
}

// SAFETY: Strictly complementary to `IsVariant<V>`.
unsafe impl<V, E> PureFunc<E> for NotVariant<V>
where
    E: VariantCheck<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
{
    type Output = bool;

    #[inline]
    fn call(input: E) -> bool {
        !input.is_variant()
    }
}

// SAFETY: Identical input-domain constraints with `!is_variant()` strictly complementary to `is_variant()`.
unsafe impl<V> HasNot for IsVariant<V> {
    type Not = NotVariant<V>;
}

// SAFETY: Strict symmetric inverse of `HasNot for IsVariant<V>`.
unsafe impl<V> HasNot for NotVariant<V> {
    type Not = IsVariant<V>;
}

// Monotonic variant inheritance for `OptionView<T>` (supports `IsSome` / `IsNone` / `IsSomeAnd<P>` / `IsVariant` / complementary `NotVariant` and arbitrary outer `Subset` layers)
// SAFETY: `Subset<IsSome, OptionView<T>>` statically witnesses the `Some` variant.
unsafe impl<T> BaseHasVariant<option::Some, Subset<IsSome, OptionView<T>>> for OptionView<T> {}
// SAFETY: `Subset<IsNone, OptionView<T>>` statically witnesses the `None` variant.
unsafe impl<T> BaseHasVariant<option::None, Subset<IsNone, OptionView<T>>> for OptionView<T> {}
// SAFETY: `Subset<IsSomeAnd<P>, OptionView<T>>` statically witnesses the `Some` variant.
unsafe impl<P, T> BaseHasVariant<option::Some, Subset<IsSomeAnd<P>, OptionView<T>>>
    for OptionView<T>
where
    IsSomeAnd<P>: PredOnView<OptionView<T>>,
{
}
// SAFETY: `Subset<IsVariant<option::Some>, OptionView<T>>` statically witnesses the `Some` variant.
unsafe impl<T> BaseHasVariant<option::Some, Subset<IsVariant<option::Some>, OptionView<T>>>
    for OptionView<T>
{
}
// SAFETY: `Subset<IsVariant<option::None>, OptionView<T>>` statically witnesses the `None` variant.
unsafe impl<T> BaseHasVariant<option::None, Subset<IsVariant<option::None>, OptionView<T>>>
    for OptionView<T>
{
}
// SAFETY: `Option` is a strict 2-variant enum, so not `None` necessarily implies `Some`.
unsafe impl<T> BaseHasVariant<option::Some, Subset<NotVariant<option::None>, OptionView<T>>>
    for OptionView<T>
{
}
// SAFETY: `Option` is a strict 2-variant enum, so not `Some` necessarily implies `None`.
unsafe impl<T> BaseHasVariant<option::None, Subset<NotVariant<option::Some>, OptionView<T>>>
    for OptionView<T>
{
}
// SAFETY: Inner `C` already witnesses variant `V`; stacking an outer `Subset<P, C>` preserves variant identity.
unsafe impl<V, P, C, T> BaseHasVariant<V, Subset<P, C>> for OptionView<T>
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    C: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, C>,
    P: PredOnView<C>,
{
}

// Monotonic variant inheritance for `ResultView<T, E>`
// SAFETY: `Subset<IsOk, ResultView<T, E>>` statically witnesses the `Ok` variant.
unsafe impl<T, E> BaseHasVariant<result::Ok, Subset<IsOk, ResultView<T, E>>> for ResultView<T, E> {}
// SAFETY: `Subset<IsErr, ResultView<T, E>>` statically witnesses the `Err` variant.
unsafe impl<T, E> BaseHasVariant<result::Err, Subset<IsErr, ResultView<T, E>>>
    for ResultView<T, E>
{
}
// SAFETY: `Subset<IsOkAnd<P>, ResultView<T, E>>` statically witnesses the `Ok` variant.
unsafe impl<P, T, E> BaseHasVariant<result::Ok, Subset<IsOkAnd<P>, ResultView<T, E>>>
    for ResultView<T, E>
where
    IsOkAnd<P>: PredOnView<ResultView<T, E>>,
{
}
// SAFETY: `Subset<IsErrAnd<Q>, ResultView<T, E>>` statically witnesses the `Err` variant.
unsafe impl<Q, T, E> BaseHasVariant<result::Err, Subset<IsErrAnd<Q>, ResultView<T, E>>>
    for ResultView<T, E>
where
    IsErrAnd<Q>: PredOnView<ResultView<T, E>>,
{
}
// SAFETY: `Subset<IsVariant<result::Ok>, ResultView<T, E>>` statically witnesses the `Ok` variant.
unsafe impl<T, E> BaseHasVariant<result::Ok, Subset<IsVariant<result::Ok>, ResultView<T, E>>>
    for ResultView<T, E>
{
}
// SAFETY: `Subset<IsVariant<result::Err>, ResultView<T, E>>` statically witnesses the `Err` variant.
unsafe impl<T, E> BaseHasVariant<result::Err, Subset<IsVariant<result::Err>, ResultView<T, E>>>
    for ResultView<T, E>
{
}
// SAFETY: `Result` is a strict 2-variant enum, so not `Err` necessarily implies `Ok`.
unsafe impl<T, E> BaseHasVariant<result::Ok, Subset<NotVariant<result::Err>, ResultView<T, E>>>
    for ResultView<T, E>
{
}
// SAFETY: `Result` is a strict 2-variant enum, so not `Ok` necessarily implies `Err`.
unsafe impl<T, E> BaseHasVariant<result::Err, Subset<NotVariant<result::Ok>, ResultView<T, E>>>
    for ResultView<T, E>
{
}
// SAFETY: Inner `C` already witnesses variant `V`; outer `Subset` inherits monotonically.
unsafe impl<V, P, C, T, E> BaseHasVariant<V, Subset<P, C>> for ResultView<T, E>
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    C: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, C>,
    P: PredOnView<C>,
{
}

// Monotonic variant inheritance for `ControlFlowView<B, C>`
// SAFETY: `Subset<IsVariant<control_flow::Continue>, ControlFlowView<B, C>>` statically witnesses `Continue`.
unsafe impl<B, C>
    BaseHasVariant<
        control_flow::Continue,
        Subset<IsVariant<control_flow::Continue>, crate::pure::view::ControlFlowView<B, C>>,
    > for crate::pure::view::ControlFlowView<B, C>
{
}
// SAFETY: `Subset<IsVariant<control_flow::Break>, ControlFlowView<B, C>>` statically witnesses `Break`.
unsafe impl<B, C>
    BaseHasVariant<
        control_flow::Break,
        Subset<IsVariant<control_flow::Break>, crate::pure::view::ControlFlowView<B, C>>,
    > for crate::pure::view::ControlFlowView<B, C>
{
}
// SAFETY: `ControlFlow` is a strict 2-variant enum, so not `Break` necessarily implies `Continue`.
unsafe impl<B, C>
    BaseHasVariant<
        control_flow::Continue,
        Subset<NotVariant<control_flow::Break>, crate::pure::view::ControlFlowView<B, C>>,
    > for crate::pure::view::ControlFlowView<B, C>
{
}
// SAFETY: `ControlFlow` is a strict 2-variant enum, so not `Continue` necessarily implies `Break`.
unsafe impl<B, C>
    BaseHasVariant<
        control_flow::Break,
        Subset<NotVariant<control_flow::Continue>, crate::pure::view::ControlFlowView<B, C>>,
    > for crate::pure::view::ControlFlowView<B, C>
{
}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner, B, C> BaseHasVariant<V, Subset<P, Inner>>
    for crate::pure::view::ControlFlowView<B, C>
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `IfBranchView<T, E>`
// SAFETY: `Subset<IsVariant<if_branch::Then>, IfBranchView<T, E>>` statically witnesses `Then`.
unsafe impl<T, E>
    BaseHasVariant<if_branch::Then, Subset<IsVariant<if_branch::Then>, IfBranchView<T, E>>>
    for IfBranchView<T, E>
{
}
// SAFETY: `Subset<IsVariant<if_branch::Else>, IfBranchView<T, E>>` statically witnesses `Else`.
unsafe impl<T, E>
    BaseHasVariant<if_branch::Else, Subset<IsVariant<if_branch::Else>, IfBranchView<T, E>>>
    for IfBranchView<T, E>
{
}
// SAFETY: `IfBranch` is a strict 2-variant enum, so not `Else` necessarily implies `Then`.
unsafe impl<T, E>
    BaseHasVariant<if_branch::Then, Subset<NotVariant<if_branch::Else>, IfBranchView<T, E>>>
    for IfBranchView<T, E>
{
}
// SAFETY: `IfBranch` is a strict 2-variant enum, so not `Then` necessarily implies `Else`.
unsafe impl<T, E>
    BaseHasVariant<if_branch::Else, Subset<NotVariant<if_branch::Then>, IfBranchView<T, E>>>
    for IfBranchView<T, E>
{
}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner, T, E> BaseHasVariant<V, Subset<P, Inner>> for IfBranchView<T, E>
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `bool`
// SAFETY: `Subset<IsVariant<boolean::True>, bool>` statically witnesses `true`.
unsafe impl BaseHasVariant<boolean::True, Subset<IsVariant<boolean::True>, bool>> for bool {}
// SAFETY: `Subset<IsVariant<boolean::False>, bool>` statically witnesses `false`.
unsafe impl BaseHasVariant<boolean::False, Subset<IsVariant<boolean::False>, bool>> for bool {}
// SAFETY: `bool` is a strict 2-variant enum, so not `False` necessarily implies `True`.
unsafe impl BaseHasVariant<boolean::True, Subset<NotVariant<boolean::False>, bool>> for bool {}
// SAFETY: `bool` is a strict 2-variant enum, so not `True` necessarily implies `False`.
unsafe impl BaseHasVariant<boolean::False, Subset<NotVariant<boolean::True>, bool>> for bool {}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner> BaseHasVariant<V, Subset<P, Inner>> for bool
where
    V: Variant<Enum = boolean::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `PollView<T>`
// SAFETY: `Subset<IsVariant<poll::Ready>, PollView<T>>` statically witnesses `Ready`.
unsafe impl<T> BaseHasVariant<poll::Ready, Subset<IsVariant<poll::Ready>, PollView<T>>>
    for PollView<T>
{
}
// SAFETY: `Subset<IsVariant<poll::Pending>, PollView<T>>` statically witnesses `Pending`.
unsafe impl<T> BaseHasVariant<poll::Pending, Subset<IsVariant<poll::Pending>, PollView<T>>>
    for PollView<T>
{
}
// SAFETY: `Poll` is a strict 2-variant enum, so not `Pending` necessarily implies `Ready`.
unsafe impl<T> BaseHasVariant<poll::Ready, Subset<NotVariant<poll::Pending>, PollView<T>>>
    for PollView<T>
{
}
// SAFETY: `Poll` is a strict 2-variant enum, so not `Ready` necessarily implies `Pending`.
unsafe impl<T> BaseHasVariant<poll::Pending, Subset<NotVariant<poll::Ready>, PollView<T>>>
    for PollView<T>
{
}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner, T> BaseHasVariant<V, Subset<P, Inner>> for PollView<T>
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `IpAddr`
// SAFETY: `Subset<IsVariant<ip_addr::V4>, IpAddr>` statically witnesses `V4`.
unsafe impl BaseHasVariant<ip_addr::V4, Subset<IsVariant<ip_addr::V4>, IpAddr>> for IpAddr {}
// SAFETY: `Subset<IsVariant<ip_addr::V6>, IpAddr>` statically witnesses `V6`.
unsafe impl BaseHasVariant<ip_addr::V6, Subset<IsVariant<ip_addr::V6>, IpAddr>> for IpAddr {}
// SAFETY: `IpAddr` is a strict 2-variant enum, so not `V6` necessarily implies `V4`.
unsafe impl BaseHasVariant<ip_addr::V4, Subset<NotVariant<ip_addr::V6>, IpAddr>> for IpAddr {}
// SAFETY: `IpAddr` is a strict 2-variant enum, so not `V4` necessarily implies `V6`.
unsafe impl BaseHasVariant<ip_addr::V6, Subset<NotVariant<ip_addr::V4>, IpAddr>> for IpAddr {}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner> BaseHasVariant<V, Subset<P, Inner>> for IpAddr
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `SocketAddr`
// SAFETY: `Subset<IsVariant<socket_addr::V4>, SocketAddr>` statically witnesses `V4`.
unsafe impl BaseHasVariant<socket_addr::V4, Subset<IsVariant<socket_addr::V4>, SocketAddr>>
    for SocketAddr
{
}
// SAFETY: `Subset<IsVariant<socket_addr::V6>, SocketAddr>` statically witnesses `V6`.
unsafe impl BaseHasVariant<socket_addr::V6, Subset<IsVariant<socket_addr::V6>, SocketAddr>>
    for SocketAddr
{
}
// SAFETY: `SocketAddr` is a strict 2-variant enum, so not `V6` necessarily implies `V4`.
unsafe impl BaseHasVariant<socket_addr::V4, Subset<NotVariant<socket_addr::V6>, SocketAddr>>
    for SocketAddr
{
}
// SAFETY: `SocketAddr` is a strict 2-variant enum, so not `V4` necessarily implies `V6`.
unsafe impl BaseHasVariant<socket_addr::V6, Subset<NotVariant<socket_addr::V4>, SocketAddr>>
    for SocketAddr
{
}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner> BaseHasVariant<V, Subset<P, Inner>> for SocketAddr
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `BoundView<T>` (3-variant enum: granted only for positive `IsVariant` and outer `Subset`, not `NotVariant`)
// SAFETY: `Subset<IsVariant<bound::Included>, BoundView<T>>` statically witnesses `Included`.
unsafe impl<T> BaseHasVariant<bound::Included, Subset<IsVariant<bound::Included>, BoundView<T>>>
    for BoundView<T>
{
}
// SAFETY: `Subset<IsVariant<bound::Excluded>, BoundView<T>>` statically witnesses `Excluded`.
unsafe impl<T> BaseHasVariant<bound::Excluded, Subset<IsVariant<bound::Excluded>, BoundView<T>>>
    for BoundView<T>
{
}
// SAFETY: `Subset<IsVariant<bound::Unbounded>, BoundView<T>>` statically witnesses `Unbounded`.
unsafe impl<T> BaseHasVariant<bound::Unbounded, Subset<IsVariant<bound::Unbounded>, BoundView<T>>>
    for BoundView<T>
{
}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner, T> BaseHasVariant<V, Subset<P, Inner>> for BoundView<T>
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `Ordering` (3-variant enum: granted only for positive `IsVariant` and outer `Subset`)
// SAFETY: `Subset<IsVariant<ordering::Less>, Ordering>` statically witnesses `Less`.
unsafe impl BaseHasVariant<ordering::Less, Subset<IsVariant<ordering::Less>, Ordering>>
    for Ordering
{
}
// SAFETY: `Subset<IsVariant<ordering::Equal>, Ordering>` statically witnesses `Equal`.
unsafe impl BaseHasVariant<ordering::Equal, Subset<IsVariant<ordering::Equal>, Ordering>>
    for Ordering
{
}
// SAFETY: `Subset<IsVariant<ordering::Greater>, Ordering>` statically witnesses `Greater`.
unsafe impl BaseHasVariant<ordering::Greater, Subset<IsVariant<ordering::Greater>, Ordering>>
    for Ordering
{
}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner> BaseHasVariant<V, Subset<P, Inner>> for Ordering
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

// Monotonic variant inheritance for `FpCategory` (5-variant enum: granted only for positive `IsVariant` and outer `Subset`)
// SAFETY: `Subset<IsVariant<fp_category::Nan>, FpCategory>` statically witnesses `Nan`.
unsafe impl BaseHasVariant<fp_category::Nan, Subset<IsVariant<fp_category::Nan>, FpCategory>>
    for FpCategory
{
}
// SAFETY: `Subset<IsVariant<fp_category::Infinite>, FpCategory>` statically witnesses `Infinite`.
unsafe impl
    BaseHasVariant<fp_category::Infinite, Subset<IsVariant<fp_category::Infinite>, FpCategory>>
    for FpCategory
{
}
// SAFETY: `Subset<IsVariant<fp_category::Zero>, FpCategory>` statically witnesses `Zero`.
unsafe impl BaseHasVariant<fp_category::Zero, Subset<IsVariant<fp_category::Zero>, FpCategory>>
    for FpCategory
{
}
// SAFETY: `Subset<IsVariant<fp_category::Subnormal>, FpCategory>` statically witnesses `Subnormal`.
unsafe impl
    BaseHasVariant<fp_category::Subnormal, Subset<IsVariant<fp_category::Subnormal>, FpCategory>>
    for FpCategory
{
}
// SAFETY: `Subset<IsVariant<fp_category::Normal>, FpCategory>` statically witnesses `Normal`.
unsafe impl BaseHasVariant<fp_category::Normal, Subset<IsVariant<fp_category::Normal>, FpCategory>>
    for FpCategory
{
}
// SAFETY: Outer `Subset` inherits monotonically.
unsafe impl<V, P, Inner> BaseHasVariant<V, Subset<P, Inner>> for FpCategory
where
    V: Variant<Enum = <Self as BaseEnum>::Enum>,
    Inner: ?Sized + HasView + HasBase<Base = Self>,
    Self: BaseHasVariant<V, Inner>,
    P: PredOnView<Inner>,
{
}

/// Branchless pure payload-unwrapping operator for a statically proven variant: `&'a T -> &'a Payload` (requires `T::View: HasVariant<V>`, supporting arbitrary outer [`Subset`] nesting).
///
/// > **Nesting order note**: Monotonic capability markers anchor at the inner unlocking subset (e.g., `Subset<IsVariant<V>, RootView>`) and inherit recursively to every outer `Subset`.
/// > If a carrier already has an outer refinement shell (e.g., `Subset<R, Option<T>>`), place the unlocking predicate on the inside (or swap layers via `promise_*_swap_nested`) before calling this operator.
///
/// Unproven raw enums and variants containing interior-mutable payloads are both rejected at compile time (`E0277`):
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::branch::UnwrapSome;
/// use fy_refine_core::pure::func::PureFunc;
///
/// // Raw `&Option<u8>` has not proven `IsSome`; branchless unwrapping is statically forbidden.
/// fn reject_unproven_unwrap(opt: &Option<u8>) -> &u8 {
///     UnwrapSome::call(opt)
/// }
/// ```
///
/// ```compile_fail,E0277
/// use core::cell::Cell;
/// use fy_refine_core::func::branch::{IsSome, UnwrapSome};
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::subset::Subset;
///
/// // Even after proving `IsSome`, the payload of `Option<Cell<u8>>` is still blocked by the view firewall.
/// fn reject_cell_unwrap(opt: &Subset<IsSome, Option<Cell<u8>>>) {
///     let _ = UnwrapSome::call(opt);
/// }
/// ```
pub struct UnwrapVariant<V>(Invariant<V>);

// SAFETY: `T::View: HasVariant<V>` statically proves the underlying base view is in variant `V`, so `BaseVariantExtract::extract_base` always returns `Some(payload)`;
// passing `&'a <T::View as HasBase>::Base` in the trait header natively supports non-`'static` lifetimes and `PredOnView` HRTB.
unsafe impl<'a, V, T: ?Sized + HasView> PureFunc<&'a T> for UnwrapVariant<V>
where
    T::View: HasBase + HasVariant<V>,
    <T::View as HasBase>::Base: BaseEnum + BaseVariantExtract<V, &'a <T::View as HasBase>::Base>,
    V: Variant<Enum = <<T::View as HasBase>::Base as BaseEnum>::Enum>,
{
    type Output = <<T::View as HasBase>::Base as BaseVariantExtract<
        V,
        &'a <T::View as HasBase>::Base,
    >>::Payload;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        if let Some(payload) = <<T::View as HasBase>::Base as BaseVariantExtract<
            V,
            &'a <T::View as HasBase>::Base,
        >>::extract_base(input.view().as_base())
        {
            payload
        } else {
            debug_assert!(
                false,
                "UnwrapVariant invariant violated: HasVariant<V> witness mismatched actual variant"
            );
            // SAFETY: `T::View: HasVariant<V>` together with the `Subset` and `BaseEnum` contracts guarantees the underlying enum is in variant `V`.
            unsafe { core::hint::unreachable_unchecked() }
        }
    }
}

mod cond;
mod opt_res;

pub use cond::{AndThen, AndThenHeld, IfElse, ImpliesThen, ImpliesThenHeld, OrElse, RefineIf};
pub use opt_res::{
    BaseOptView, BaseResErrView, BaseResOkView, BaseResView, IsErr, IsErrAnd, IsErrOr, IsNone,
    IsNoneOr, IsOk, IsOkAnd, IsOkOr, IsSome, IsSomeAnd, MapOpt, MapRes, OptAsView, ResAsView,
    ResErrView, ResOkView, ZipOpt, ZipRes,
};

impl_op_debug!(
    Match<Arms>,
    OnOnly<V, F>,
    NotVariantOrOn<V, F>,
    OnCheckOnly<V, F>,
    NotVariantOrCheck<V, F>,
    MatchExcept<Skipped, Rest>,
    SkippedOrMatch<Skipped, Rest>,
    IsSkippedVariant<Skipped>,
    NotSkippedVariant<Skipped>,
    Inject<V, Target>,
    IsVariant<V>,
    NotVariant<V>,
    UnwrapVariant<V>,
);

// ============================================================================
// 3. Transparent syntactic-sugar combinator aliases (zero duplicated logic; expands directly to core operators)
// ============================================================================

/// Exhaustive `Option` matching alias with shared context: `((opt, ctx)) -> SomeFn((val, ctx)) | NoneFn(((), ctx))`.
pub type MatchOpt<SomeFn, NoneFn> = Match<(On<option::Some, SomeFn>, On<option::None, NoneFn>)>;

/// Exhaustive `Result` matching alias with shared context: `((res, ctx)) -> OkFn((ok, ctx)) | ErrFn((err, ctx))`.
pub type MatchRes<OkFn, ErrFn> = Match<(On<result::Ok, OkFn>, On<result::Err, ErrFn>)>;

/// Context-free two-arm `Result` predicate matching alias: `res -> Ok(v) => OkPred(v) | Err(e) => ErrPred(e)`.
pub type MatchResOnly<OkPred, ErrPred> = MatchOnly<(
    On<result::Ok, Then<Proj<0>, OkPred>>,
    On<result::Err, Then<Proj<0>, ErrPred>>,
)>;

/// Exhaustive [`IfBranch`](crate::pure::variant::IfBranch) matching alias with shared context.
pub type MatchIfBranch<ThenFn, ElseFn> =
    Match<(On<if_branch::Then, ThenFn>, On<if_branch::Else, ElseFn>)>;

/// Exhaustive [`ControlFlow`](core::ops::ControlFlow) matching alias with shared context.
pub type MatchControlFlow<ContinueFn, BreakFn> = Match<(
    On<control_flow::Continue, ContinueFn>,
    On<control_flow::Break, BreakFn>,
)>;

/// `Option` field branching alias retaining the original input as shared context:
/// `x -> match Target(x) { Some(v) => SomeFn((v, x)), None => NoneFn(((), x)) }`.
///
/// Example cross-field rule for `struct Foo { a: Option<u8>, b: u8 }` requiring "`a` is either `None` or equals `b`":
/// `type FooRule = IfSome<GetA, EqRefPair<Id, GetB>, Always<True>>;`.
pub type IfSome<Target, SomeFn, NoneFn> = PipeLeft<Target, MatchOpt<SomeFn, NoneFn>>;

/// `Result` field branching alias retaining the original input as shared context:
/// `x -> match Target(x) { Ok(v) => OkFn((v, x)), Err(e) => ErrFn((e, x)) }`.
pub type IfOk<Target, OkFn, ErrFn> = PipeLeft<Target, MatchRes<OkFn, ErrFn>>;

/// Branchless unwrapping alias when `IsSome` / `IsSomeAnd<P>` / `IsVariant<option::Some>` is proven ([`UnwrapVariant<option::Some>`]).
pub type UnwrapSome = UnwrapVariant<option::Some>;

/// Branchless unwrapping alias when `IsOk` / `IsOkAnd<P>` / `IsVariant<result::Ok>` is proven ([`UnwrapVariant<result::Ok>`]).
pub type UnwrapOk = UnwrapVariant<result::Ok>;

/// Branchless unwrapping alias when `IsErr` / `IsErrAnd<Q>` / `IsVariant<result::Err>` is proven ([`UnwrapVariant<result::Err>`]).
pub type UnwrapErr = UnwrapVariant<result::Err>;

#[cfg(test)]
mod tests {
    use core::cell::{Cell, RefCell};
    use core::ops::ControlFlow;

    use crate::func::cmp::{EqRefPair, Gt0, Le0, NeRefPair};
    use crate::func::index::{Index, TryIndex};
    use crate::func::int::{IsEven, IsOdd};
    use crate::func::len::{IsEmpty, IsNonEmpty};
    use crate::func::logic::{False, True};
    use crate::func::proj::Proj;
    use crate::func::wire::single::{Always, Id, Then};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::{Not, PredOnView};
    use crate::pure::ty::IsBase;
    use crate::pure::variant::{IfBranch, On, OnCheck, control_flow, if_branch, option, result};
    use crate::pure::view::{HasView, OptionView};
    use crate::subset::Subset;

    use super::{
        AndThen, IfElse, IfOk, IfSome, ImpliesThen, Inject, IsErr, IsErrAnd, IsErrOr, IsNone,
        IsNoneOr, IsOk, IsOkAnd, IsOkOr, IsSome, IsSomeAnd, IsVariant, MapOpt, MapRes,
        MatchControlFlow, MatchIfBranch, MatchOnly, MatchResOnly, NotVariant, NotVariantOrCheck,
        NotVariantOrOn, OnCheckOnly, OnOnly, OptAsView, OrElse, RefineIf, ResAsView, ResErrView,
        ResOkView, UnwrapErr, UnwrapOk, UnwrapSome, ZipOpt, ZipRes,
    };

    #[derive(Debug)]
    struct Foo {
        a: Option<u8>,
        b: u8,
        dirty: Cell<bool>,
    }
    #[repr(transparent)]
    struct FooView(Foo);
    impl IsBase for Foo {}
    impl IsBase for FooView {}
    // SAFETY: Masks `dirty: Cell<bool>` and serves as its own idempotent read-only view.
    unsafe impl HasView for FooView {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: `FooView` is `#[repr(transparent)]`.
    unsafe impl HasView for Foo {
        type View = FooView;
        fn view(&self) -> &FooView {
            // SAFETY: `FooView` is `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<FooView>() }
        }
    }

    struct GetA;
    struct GetB;
    // SAFETY: Projects the canonical view of immutable field `a`.
    unsafe impl<'a> PureFunc<&'a FooView> for GetA {
        type Output = &'a OptionView<u8>;
        fn call(v: &'a FooView) -> &'a OptionView<u8> {
            v.0.a.view()
        }
    }
    // SAFETY: Projects immutable field `b`.
    unsafe impl<'a> PureFunc<&'a FooView> for GetB {
        type Output = &'a u8;
        fn call(v: &'a FooView) -> &'a u8 {
            &v.0.b
        }
    }

    struct Add10;
    // SAFETY: Pure saturating addition.
    unsafe impl PureFunc<u8> for Add10 {
        type Output = u8;
        fn call(x: u8) -> u8 {
            x.saturating_add(10)
        }
    }

    struct NegI16;
    // SAFETY: Pure saturating negation.
    unsafe impl PureFunc<i16> for NegI16 {
        type Output = i16;
        fn call(x: i16) -> i16 {
            x.saturating_neg()
        }
    }

    const fn assert_pred_on_view<P: PredOnView<T>, T: ?Sized + HasView>() {}

    #[test]
    fn foo_cross_field_if_some_and_match_negation_work() {
        type FooRule = IfSome<GetA, EqRefPair<Id, GetB>, Always<True>>;
        type NegFooRule = IfSome<GetA, NeRefPair<Id, GetB>, Always<False>>;
        type FooOptRule = IfSome<Then<GetA, OptAsView>, EqRefPair<Id, GetB>, Always<True>>;

        let _: fn(Not<FooRule>) -> NegFooRule = |x| x;
        assert_pred_on_view::<FooRule, Foo>();
        assert_pred_on_view::<FooOptRule, Foo>();
        assert_pred_on_view::<Then<Then<GetA, OptAsView>, IsSome>, Foo>();

        let f_none = Foo {
            a: None,
            b: 7,
            dirty: Cell::new(false),
        };
        let f_eq = Foo {
            a: Some(7),
            b: 7,
            dirty: Cell::new(false),
        };
        let f_ne = Foo {
            a: Some(3),
            b: 7,
            dirty: Cell::new(false),
        };

        assert!(FooRule::call(f_none.view()));
        assert!(!<Not<FooRule>>::call(f_none.view()));
        assert!(FooRule::call(f_eq.view()));
        assert!(!FooRule::call(f_ne.view()));
        assert!(<Not<FooRule>>::call(f_ne.view()));

        assert!(FooOptRule::call(f_eq.view()));
        assert!(!FooOptRule::call(f_ne.view()));
        assert!(<Then<Then<GetA, OptAsView>, IsSome>>::call(f_eq.view()));
        assert!(!<Then<Then<GetA, OptAsView>, IsSome>>::call(f_none.view()));

        f_eq.dirty.set(true);
        assert!(f_eq.dirty.get());
        assert!(FooRule::call(f_eq.view()));
    }

    #[test]
    fn option_result_specialized_predicates_views_and_functors_work() {
        type ThirdGt0 = Then<TryIndex<2>, IsSomeAnd<Gt0>>;
        type ThirdNoneOrGt0 = Then<TryIndex<2>, IsNoneOr<Gt0>>;
        type ResDual = MatchResOnly<Gt0, IsNonEmpty>;
        type CfRule = MatchControlFlow<Then<Proj<0>, Gt0>, Then<Proj<0>, IsEven>>;
        type IfBranchRule = MatchIfBranch<Then<Proj<0>, Gt0>, Then<Proj<0>, IsOdd>>;

        #[allow(clippy::ref_option_ref)]
        fn check_non_static_opt<'x>(opt: &'x Option<&'x str>) -> bool {
            assert_pred_on_view::<IsSomeAnd<IsNonEmpty>, Option<&'x str>>();
            assert_pred_on_view::<IsNoneOr<IsEmpty>, Option<&'x str>>();
            IsSomeAnd::<IsNonEmpty>::call(opt)
        }

        // 1. `IsSome` / `IsNone` / `IsOk` / `IsErr` and generic `IsVariant` cover interior-mutable payloads and by-value inputs
        let cell_opt: Option<Cell<u8>> = Some(Cell::new(1));
        assert!(IsSome::call(&cell_opt));
        assert!(IsVariant::<option::Some>::call(&cell_opt));
        assert!(!IsNone::call(&cell_opt));
        assert!(IsSome::call(Some(1_u8)));
        assert!(IsNone::call(None::<u8>));

        let cell_res: Result<u8, RefCell<bool>> = Ok(5);
        assert!(IsOk::call(&cell_res));
        assert!(!IsErr::call(&cell_res));
        assert!(!IsVariant::<result::Err>::call(&cell_res));
        assert!(IsOkAnd::<Gt0>::call(&cell_res));
        assert!(!IsErrOr::<Le0>::call(&cell_res));
        assert_eq!(ResOkView::call(&cell_res), Some(&5));

        let err_refcell: Result<u8, RefCell<bool>> = Err(RefCell::new(true));
        assert!(IsVariant::<result::Err>::call(&err_refcell));
        assert!(OnCheckOnly::<result::Err, Always<True>>::call((
            &err_refcell,
            ()
        )));
        assert!(NotVariantOrCheck::<result::Err, Always<False>>::call((
            &cell_res,
            ()
        )));
        assert!(MatchOnly::<(
            On<result::Ok, Then<Proj<0>, Gt0>>,
            OnCheck<result::Err, Always<False>>,
        )>::call(&cell_res));
        assert!(!MatchOnly::<(
            On<result::Ok, Then<Proj<0>, Gt0>>,
            OnCheck<result::Err, Always<False>>,
        )>::call(&err_refcell));

        let err_cell_res: Result<RefCell<bool>, &str> = Err("oops");
        assert!(IsErrAnd::<IsNonEmpty>::call(&err_cell_res));
        assert!(!IsOkOr::<IsEmpty>::call(&err_cell_res));
        assert_eq!(ResErrView::call(&err_cell_res), Some("oops"));

        // 2. Direct chaining of `TryIndex<2>` + `IsSomeAnd` / `IsNoneOr`
        let arr_ok = [0_i32, 0, 9];
        let arr_neg = [0_i32, 0, -2];
        let arr_short = [5_i32];
        assert!(ThirdGt0::call(&arr_ok));
        assert!(!ThirdGt0::call(&arr_neg));
        assert!(!ThirdGt0::call(&arr_short));
        assert!(ThirdNoneOrGt0::call(&arr_ok));
        assert!(!ThirdNoneOrGt0::call(&arr_neg));
        assert!(ThirdNoneOrGt0::call(&arr_short));

        // 3. `ResAsView` / `MatchResOnly` / `MapOpt` / `MapRes` / `ZipOpt` / `ZipRes` / `Inject`
        let r_ok: Result<i32, &str> = Ok(4);
        let r_err: Result<i32, &str> = Err("bad");
        assert_eq!(ResAsView::call(&r_ok), Ok(&4));
        assert_eq!(ResAsView::call(&r_err), Err("bad"));
        assert!(ResDual::call(&r_ok));
        assert!(ResDual::call(&r_err));
        assert!(!ResDual::call(&Err::<i32, &str>("")));

        assert_eq!(MapOpt::<Add10>::call(Some(5)), Some(15));
        assert_eq!(MapOpt::<Add10>::call(None), None);
        assert_eq!(MapRes::<Add10, NegI16>::call(Ok(5)), Ok(15));
        assert_eq!(MapRes::<Add10, NegI16>::call(Err(7)), Err(-7));
        assert_eq!(ZipOpt::call((Some(1_u8), Some(2_u8))), Some((1, 2)));
        assert_eq!(ZipOpt::call((Some(1_u8), None::<u8>)), None);
        assert_eq!(ZipRes::call((Ok::<u8, i8>(1), Ok::<u8, i8>(2))), Ok((1, 2)));
        assert_eq!(ZipRes::call((Err::<u8, i8>(-1), Ok::<u8, i8>(2))), Err(-1));
        assert_eq!(Inject::<option::Some, Option<u8>>::call(9), Some(9));

        // 4. `MatchControlFlow` / `MatchIfBranch` / `IfOk`
        assert!(CfRule::call((&ControlFlow::<i32, i32>::Continue(3), ())));
        assert!(CfRule::call((&ControlFlow::<i32, i32>::Break(4), ())));
        assert!(!CfRule::call((&ControlFlow::<i32, i32>::Break(3), ())));

        assert!(IfBranchRule::call((&IfBranch::<i32, i32>::Then(2), ())));
        assert!(IfBranchRule::call((&IfBranch::<i32, i32>::Else(3), ())));

        let local_buf = *b"hi";
        let local_s = core::str::from_utf8(&local_buf).expect("utf8");
        assert!(check_non_static_opt(&Some(local_s)));
        assert!(!check_non_static_opt(&None));
        let _ = core::any::TypeId::of::<IfOk<ResAsView, Always<True>, Always<False>>>();
    }

    #[test]
    fn dependent_control_flow_and_unwrap_variant_work_with_non_static_lifetimes() {
        type EvenIfPosElseOdd = IfElse<Gt0, IsEven, IsOdd>;
        type NonEmptyHeadGt0 = AndThen<IsNonEmpty, Then<Index<0>, Gt0>>;
        type ExpectedNegNonEmptyHead = ImpliesThen<IsNonEmpty, Then<Index<0>, Le0>>;
        type IfNonEmptyHeadGt0 = ImpliesThen<IsNonEmpty, Then<Index<0>, Gt0>>;
        type EmptyOrHeadGt0 = OrElse<IsEmpty, Then<Index<0>, Gt0>>;
        type RefineHead = RefineIf<IsNonEmpty, Then<Index<0>, Gt0>, Always<True>>;
        type SomeAndGt0 = AndThen<IsSome, Then<UnwrapSome, Gt0>>;
        type OkAndEven = AndThen<IsOk, Then<UnwrapOk, IsEven>>;
        type ErrAndNonEmpty = AndThen<IsErr, Then<UnwrapErr, IsNonEmpty>>;
        type VariantSomeGt0 = AndThen<IsVariant<option::Some>, Then<UnwrapSome, Gt0>>;
        type SingleOn = MatchOnly<(
            On<option::Some, Then<Proj<0>, Gt0>>,
            On<option::None, Always<False>>,
        )>;

        fn check_non_static_slice<'x>(items: &'x [&'x str]) -> bool {
            type NonEmptyFirstNonEmpty = AndThen<IsNonEmpty, Then<Index<0>, IsNonEmpty>>;
            assert_pred_on_view::<NonEmptyFirstNonEmpty, [&'x str]>();
            NonEmptyFirstNonEmpty::call(items)
        }

        // 1. `IfElse` and involutive negation
        assert!(EvenIfPosElseOdd::call(&4_i32));
        assert!(!EvenIfPosElseOdd::call(&3_i32));
        assert!(EvenIfPosElseOdd::call(&-3_i32));
        assert!(!EvenIfPosElseOdd::call(&-4_i32));
        assert!(<Not<EvenIfPosElseOdd>>::call(&3_i32));

        // 2. `AndThen` / `ImpliesThen` / `OrElse` / `RefineIf` depending on slice `Index<0>`
        let empty_i32: &[i32] = &[];
        let _: fn(Not<NonEmptyHeadGt0>) -> ExpectedNegNonEmptyHead = |x| x;
        assert!(NonEmptyHeadGt0::call(&[5_i32, -1][..]));
        assert!(!NonEmptyHeadGt0::call(&[-5_i32][..]));
        assert!(!NonEmptyHeadGt0::call(empty_i32));

        assert!(IfNonEmptyHeadGt0::call(empty_i32));
        assert!(IfNonEmptyHeadGt0::call(&[5_i32][..]));
        assert!(!IfNonEmptyHeadGt0::call(&[-5_i32][..]));

        assert!(EmptyOrHeadGt0::call(empty_i32));
        assert!(EmptyOrHeadGt0::call(&[5_i32][..]));
        assert!(!EmptyOrHeadGt0::call(&[-5_i32][..]));

        assert!(RefineHead::call(empty_i32));
        assert!(RefineHead::call(&[5_i32][..]));
        assert!(!RefineHead::call(&[-5_i32][..]));
        assert!(<Not<RefineHead>>::call(&[-5_i32][..]));

        // 3. `UnwrapSome` / `UnwrapOk` / `UnwrapErr` / `IsVariant` / `NotVariant` / `OnOnly` / `NotVariantOrOn`
        assert!(SomeAndGt0::call(&Some(9_i32)));
        assert!(!SomeAndGt0::call(&Some(-1_i32)));
        assert!(!SomeAndGt0::call(&None::<i32>));
        assert!(VariantSomeGt0::call(&Some(9_i32)));
        assert!(NotVariant::<option::Some>::call(&None::<i32>));
        assert!(OkAndEven::call(&Ok::<i32, &str>(6)));
        assert!(!OkAndEven::call(&Ok::<i32, &str>(5)));
        assert!(ErrAndNonEmpty::call(&Err::<i32, &str>("err")));
        assert!(!ErrAndNonEmpty::call(&Err::<i32, &str>("")));
        assert!(SingleOn::call(&Some(3_i32)));
        assert!(OnOnly::<option::Some, Then<Proj<0>, Gt0>>::call((
            &Some(3_i32),
            ()
        )));
        assert!(NotVariantOrOn::<option::Some, Then<Proj<0>, Le0>>::call((
            &None::<i32>,
            ()
        )));

        // Outer `Subset` layers monotonically inherit `HasVariant` to unlock `UnwrapSome`
        let s1: Subset<IsSome, Option<i32>> = Subset::try_from_val(Some(12)).expect("some");
        let s2: Subset<Always<True>, Subset<IsSome, Option<i32>>> =
            Subset::try_from_val(s1).expect("always true");
        assert_eq!(*UnwrapSome::call(&s2), 12);

        // Non-`'static` borrowed slice verification
        let b1 = *b"ok";
        let s_ref = core::str::from_utf8(&b1).expect("utf8");
        let arr = [s_ref];
        assert!(check_non_static_slice(&arr));
        assert!(!check_non_static_slice(&[]));

        let _ = (
            core::any::TypeId::of::<control_flow::Continue>(),
            core::any::TypeId::of::<control_flow::Break>(),
            core::any::TypeId::of::<if_branch::Then>(),
        );
    }

    #[test]
    fn match_except_accepts_tuple_skipped_and_single_arm_match_needs_no_pure_drop() {
        use crate::func::logic::AndFork;
        use crate::pure::variant::{
            BaseEnum, BaseVariantCheck, BaseVariantExtract, Nil, On, Variant, VariantList, Zero,
            eval_match_except,
        };

        use super::MatchExcept;

        #[derive(Debug)]
        struct Single(u8);
        impl Drop for Single {
            fn drop(&mut self) {}
        }
        impl IsBase for Single {}
        // SAFETY: Single-variant type with no interior-mutable fields; serves as its own view.
        unsafe impl HasView for Single {
            type View = Self;
            fn view(&self) -> &Self {
                self
            }
        }
        struct OnlyVar;
        impl Variant for OnlyVar {
            type Enum = Single;
            type Index = Zero;
        }
        // SAFETY: `Single` has only the single variant `OnlyVar`.
        unsafe impl BaseEnum for Single {
            type Enum = Single;
            type Variants = VariantList<OnlyVar, u8, Nil>;
        }
        // SAFETY: Single variant always matches.
        unsafe impl BaseVariantCheck<OnlyVar> for Single {
            fn is_variant_base(&self) -> bool {
                true
            }
        }
        // SAFETY: Borrows the sole field at zero cost.
        unsafe impl<'a> BaseVariantExtract<OnlyVar, &'a Self> for Single {
            type Payload = &'a u8;
            fn extract_base(input: &'a Self) -> Option<&'a u8> {
                Some(&input.0)
            }
        }

        type SingleRule = MatchOnly<(On<OnlyVar, Then<Proj<0>, AndFork<Gt0, IsEven>>>,)>;
        type SkipNoneCheckSome =
            MatchExcept<(option::None,), (On<option::Some, Then<Proj<0>, Gt0>>,)>;

        // 1. Exact decomposition of single-arm exhaustive `MatchOnly` (`AndFirstSplit` / `AndSplit` retains `Match<Cons<On<...>, Nil>>` without degrading to `OnOnly`, requiring no `PureDrop`)
        let Ok(p_ok) = Subset::<SingleRule, Single>::try_prove_val(Single(6)) else {
            panic!("6 > 0 && even");
        };
        let s_first = p_ok.promise_into_drop_second().into_subset();
        assert_eq!(s_first.as_inner().0, 6);
        assert!(Subset::<SingleRule, Single>::try_from_val(Single(0)).is_err());

        // 2. `eval_match_except` and `MatchExcept` directly accept tuple-form `Skipped` (automatically folded via `IntoCons`)
        let matched = eval_match_except::<
            (option::None,),
            (On<option::Some, Then<Proj<0>, Gt0>>,),
            &Option<u8>,
            (),
        >(&Some(3), ());
        assert_eq!(matched, Ok(true));
        let skipped = eval_match_except::<
            (option::None,),
            (On<option::Some, Then<Proj<0>, Gt0>>,),
            &Option<u8>,
            (),
        >(&None, ());
        assert!(skipped.is_err());

        assert!(SkipNoneCheckSome::call((&Some(4_u8), ())));
        assert!(!SkipNoneCheckSome::call((&Some(0_u8), ())));
        assert!(!SkipNoneCheckSome::call((&None::<u8>, ())));
        assert!(<Not<SkipNoneCheckSome>>::call((&None::<u8>, ())));
    }

    #[test]
    fn match_except_tuple_skipped_splits_into_valid_subset() {
        use crate::func::logic::AndFork;
        use crate::func::wire::pair::UnitRight;
        use crate::pure::variant::{Wild, ordering};
        use crate::subset::exact::ArmBranch;

        use super::MatchExcept;

        type SkipLessOrd = Then<
            UnitRight,
            MatchExcept<
                (ordering::Less,),
                (
                    On<ordering::Equal, Always<True>>,
                    On<ordering::Greater, Always<True>>,
                ),
            >,
        >;
        type SkipNoneWildAnd = Then<
            UnitRight,
            MatchExcept<(option::None,), (Wild<AndFork<Always<True>, Always<True>>>,)>,
        >;

        let p_ord =
            Subset::<SkipLessOrd, core::cmp::Ordering>::try_prove_val(core::cmp::Ordering::Greater)
                .expect("Greater");
        match p_ord.into_branch() {
            ArmBranch::Hit(_) => panic!("expected Greater"),
            ArmBranch::Rest(rest) => {
                assert_eq!(*rest.into_subset().as_inner(), core::cmp::Ordering::Greater);
            }
        }
        let p_wild_and =
            Subset::<SkipNoneWildAnd, Option<u8>>::try_prove_val(Some(1)).expect("some");
        assert_eq!(
            *p_wild_and
                .promise_into_drop_second()
                .into_subset()
                .as_inner(),
            Some(1)
        );
    }

    #[test]
    fn single_arm_match_branch_and_wild_and_split_need_no_pure_drop() {
        use crate::func::logic::{AndFork, OrFork};
        use crate::pure::ty::IsBase;
        use crate::pure::variant::{
            BaseEnum, BaseVariantCheck, BaseVariantExtract, Nil, Variant, VariantList, Wild, Zero,
        };
        use crate::pure::view::HasView;
        use crate::subset::exact::OrBranch;

        #[derive(Debug)]
        struct LinearSingle(u8);
        impl Drop for LinearSingle {
            fn drop(&mut self) {}
        }
        impl IsBase for LinearSingle {}
        // SAFETY: Single-variant type with no interior-mutable fields; serves as its own view.
        unsafe impl HasView for LinearSingle {
            type View = Self;
            fn view(&self) -> &Self {
                self
            }
        }
        struct OnlyVar;
        impl Variant for OnlyVar {
            type Enum = LinearSingle;
            type Index = Zero;
        }
        // SAFETY: Has only the single variant `OnlyVar`.
        unsafe impl BaseEnum for LinearSingle {
            type Enum = LinearSingle;
            type Variants = VariantList<OnlyVar, u8, Nil>;
        }
        // SAFETY: Single variant always matches.
        unsafe impl BaseVariantCheck<OnlyVar> for LinearSingle {
            fn is_variant_base(&self) -> bool {
                true
            }
        }
        // SAFETY: Borrows the sole field at zero cost.
        unsafe impl<'a> BaseVariantExtract<OnlyVar, &'a Self> for LinearSingle {
            type Payload = &'a u8;
            fn extract_base(input: &'a Self) -> Option<&'a u8> {
                Some(&input.0)
            }
        }

        type SingleOnOr = MatchOnly<(On<OnlyVar, Then<Proj<0>, OrFork<Gt0, IsEven>>>,)>;
        type SingleCheckOr = MatchOnly<(OnCheck<OnlyVar, OrFork<Always<False>, Always<True>>>,)>;
        type SingleWildOr = MatchOnly<(Wild<OrFork<Always<False>, Always<True>>>,)>;
        type SingleWildAnd = MatchOnly<(Wild<AndFork<Always<True>, Always<True>>>,)>;

        let p_on_or =
            Subset::<SingleOnOr, LinearSingle>::try_prove_val(LinearSingle(0)).expect("0 is even");
        match p_on_or.into_branch() {
            OrBranch::First(_) => panic!("expected even"),
            OrBranch::Second(sec) => assert_eq!(sec.into_subset().as_inner().0, 0),
        }
        let p_chk_or =
            Subset::<SingleCheckOr, LinearSingle>::try_prove_val(LinearSingle(9)).expect("true");
        match p_chk_or.into_branch() {
            OrBranch::First(_) => panic!("expected second"),
            OrBranch::Second(sec) => assert_eq!(sec.into_subset().as_inner().0, 9),
        }
        let p_wild_or =
            Subset::<SingleWildOr, LinearSingle>::try_prove_val(LinearSingle(5)).expect("true");
        match p_wild_or.into_branch() {
            OrBranch::First(_) => panic!("expected second"),
            OrBranch::Second(sec) => assert_eq!(sec.into_subset().as_inner().0, 5),
        }
        let p_single_wa =
            Subset::<SingleWildAnd, LinearSingle>::try_prove_val(LinearSingle(3)).expect("true");
        assert_eq!(
            p_single_wa
                .promise_into_drop_first()
                .into_subset()
                .as_inner()
                .0,
            3
        );
    }

    #[test]
    fn bound_ordering_fp_category_unwrap_and_and_then_held_helpers_work() {
        use core::ops::Bound;

        use crate::func::logic::OrFork;
        use crate::func::subset::PromiseNestSecondInner;
        use crate::pure::variant::{bound, fp_category, ordering};
        use crate::subset::exact::OrBranch;

        use super::{AndThen, AndThenHeld, UnwrapVariant};

        type OrPremiseThenEven = AndThen<OrFork<Gt0, IsEven>, IsEven>;

        // Positive `IsVariant` and outer `Subset` monotonically unlock `UnwrapVariant` for `Bound`/`Ordering`/`FpCategory`
        let sub_inc =
            Subset::<IsVariant<bound::Included>, Bound<i32>>::try_from_val(Bound::Included(42))
                .expect("included");
        assert_eq!(*UnwrapVariant::<bound::Included>::call(&sub_inc), 42);
        let nested_inc = Subset::<Always<True>, _>::try_from_val(sub_inc).expect("nested");
        assert_eq!(*UnwrapVariant::<bound::Included>::call(&nested_inc), 42);

        let sub_eq = Subset::<IsVariant<ordering::Equal>, core::cmp::Ordering>::try_from_val(
            core::cmp::Ordering::Equal,
        )
        .expect("eq");
        assert_eq!(UnwrapVariant::<ordering::Equal>::call(&sub_eq), ());

        let sub_norm =
            Subset::<IsVariant<fp_category::Normal>, core::num::FpCategory>::try_from_val(
                core::num::FpCategory::Normal,
            )
            .expect("normal");
        assert_eq!(UnwrapVariant::<fp_category::Normal>::call(&sub_norm), ());

        // `AndThenHeld` supports `nest_second_inner` and symmetric `promise_*_premise_subset` on `Proof`/`CheckErr`
        let p = Subset::<OrPremiseThenEven, i32>::try_prove_val(8).expect("8 > 0 && even");
        match p.into_branch() {
            OrBranch::First(branch_and) => {
                let held = branch_and.promise_into_drop_first();
                assert_eq!(*held.promise_as_premise_subset().as_inner(), 8);
                let prem = held.promise_into_premise_subset();
                assert_eq!(*prem.as_inner(), 8);
            }
            OrBranch::Second(_) => panic!("expected first branch"),
        }

        // `CheckErr<AndThenHeld<...>>` symmetrically recovers the premise subset after splitting the step-2 failure branch of an `AndThen` with a branching premise
        let err = Subset::<OrPremiseThenEven, i32>::try_from_val(7).expect_err("7 > 0 but odd");
        match err.into_branch() {
            OrBranch::Second(and_then_err) => match and_then_err.into_branch() {
                OrBranch::First(branch_and_err) => {
                    let held_err = branch_and_err.promise_into_drop_first();
                    assert_eq!(*held_err.promise_as_premise_subset().as_inner(), 7);
                    let prem = held_err.promise_into_premise_subset();
                    assert_eq!(*prem.as_inner(), 7);
                }
                OrBranch::Second(_) => panic!("expected first branch of premise"),
            },
            OrBranch::First(_) => panic!("expected second branch"),
        }

        let mut held_sub =
            Subset::<AndThenHeld<Gt0, IsEven>, i32>::try_from_val(6).expect("6 > 0 && even");
        assert_eq!(*held_sub.promise_as_nest_second_inner().as_base(), 6);
        assert_eq!(*held_sub.promise_as_mut_nest_second_inner().as_base(), 6);
        let nested_by_op = PromiseNestSecondInner::call(&held_sub);
        assert_eq!(*nested_by_op.as_base(), 6);
        let nested_owned = PromiseNestSecondInner::call(held_sub);
        assert_eq!(*nested_owned.as_base(), 6);
    }
}
