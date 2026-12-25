//! Enum match-arm descriptors ([`On`] / [`OnCheck`] / [`Wild`]), per-arm negation ([`NegateArm`] / [`NegateArms`]), and the matching/skipping evaluation engine.

use core::fmt;

use crate::Invariant;
use crate::pure::func::PureFunc;
use crate::pure::pred::{HasNot, Not};
use crate::pure::ty::PureDrop;

use super::{
    AllHandled, Cons, HasVariants, IntoCons, Nil, TakeVariantAt, Variant, VariantCheck,
    VariantExtract,
};

mod engine_sealed {
    use crate::pure::func::PureFunc;
    use crate::pure::ty::PureDrop;

    use super::{
        AllHandled, Cons, HasVariants, MatchVariants, Nil, On, OnCheck, SkipVariants,
        TakeVariantAt, Variant, VariantCheck, VariantExtract, Wild,
    };

    pub trait MatchVariantsSealed<E: HasVariants, Rem, C> {}

    impl<E, Rem, C, F> MatchVariantsSealed<E, Rem, C> for Cons<Wild<F>, Nil>
    where
        E: HasVariants,
        F: PureFunc<(E, C)>,
    {
    }

    impl<E, Rem, C, V, F> MatchVariantsSealed<E, Rem, C> for Cons<On<V, F>, Nil>
    where
        E: VariantExtract<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        Rem::Rest: AllHandled,
        F: PureFunc<(E::Payload, C)>,
    {
    }

    impl<E, Rem, C, V, F, NextHead, NextTail> MatchVariantsSealed<E, Rem, C>
        for Cons<On<V, F>, Cons<NextHead, NextTail>>
    where
        E: VariantExtract<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        F: PureFunc<(E::Payload, C)>,
        Cons<NextHead, NextTail>: MatchVariants<E, Rem::Rest, C, Output = F::Output>,
    {
    }

    impl<E, Rem, C, V, F> MatchVariantsSealed<E, Rem, C> for Cons<OnCheck<V, F>, Nil>
    where
        E: VariantCheck<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        Rem::Rest: AllHandled,
        F: PureFunc<(E, C)>,
    {
    }

    impl<E, Rem, C, V, F, NextHead, NextTail> MatchVariantsSealed<E, Rem, C>
        for Cons<OnCheck<V, F>, Cons<NextHead, NextTail>>
    where
        E: VariantCheck<V>,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        F: PureFunc<(E, C)>,
        Cons<NextHead, NextTail>: MatchVariants<E, Rem::Rest, C, Output = F::Output>,
    {
    }

    pub trait SkipVariantsSealed<E: HasVariants, Rem> {}

    impl<E: HasVariants, Rem> SkipVariantsSealed<E, Rem> for Nil {}

    impl<E, Rem, V, Tail> SkipVariantsSealed<E, Rem> for Cons<V, Tail>
    where
        E: VariantCheck<V> + PureDrop,
        V: Variant<Enum = E::Enum>,
        Rem: TakeVariantAt<V::Index, V>,
        Tail: SkipVariants<E, Rem::Rest>,
    {
    }
}

/// Named-variant payload match-arm descriptor: extracts the payload via [`VariantExtract<V>`] when matching `V` and evaluates pure function `F` on `(payload, ctx)`.
pub struct On<V, F>(Invariant<(V, F)>);

impl<V, F> fmt::Debug for On<V, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("On")
    }
}

/// Named-variant discriminant match-arm descriptor (no payload unpacking): checks only via [`VariantCheck<V>`] that the value is variant `V`,
/// then evaluates pure function `F` on `(val, ctx)` directly (useful when payloads contain non-purely-observable types such as `Cell`/`RefCell` and only variant identity is needed).
pub struct OnCheck<V, F>(Invariant<(V, F)>);

impl<V, F> fmt::Debug for OnCheck<V, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OnCheck")
    }
}

/// Wildcard catch-all match-arm descriptor: must appear last in an arm list, receiving any `(val, ctx)` unmatched by earlier arms and evaluating pure function `F`.
pub struct Wild<F>(Invariant<F>);

impl<F> fmt::Debug for Wild<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Wild")
    }
}

/// Involutive single-arm negation contract:
/// `On<V, F>` -> `On<V, Not<F>>`, `OnCheck<V, F>` -> `OnCheck<V, Not<F>>`, `Wild<F>` -> `Wild<Not<F>>`.
///
/// # Safety
///
/// Implementors must guarantee that negation preserves the variant/wildcard structure and that the arm handler functions form a strictly complementary [`HasNot`] pair.
pub unsafe trait NegateArm: Sized {
    /// Negated single-arm descriptor (double negation restores `Self` identically).
    type Not: NegateArm<Not = Self>;
}

// SAFETY: Preserves `V` and applies involutive negation `Not<F>` to handler `F`; double negation restores `Self`.
unsafe impl<V, F: HasNot> NegateArm for On<V, F> {
    type Not = On<V, Not<F>>;
}

// SAFETY: Preserves `V` and discriminant-only form, applying involutive negation `Not<F>` to handler `F`; double negation restores `Self`.
unsafe impl<V, F: HasNot> NegateArm for OnCheck<V, F> {
    type Not = OnCheck<V, Not<F>>;
}

// SAFETY: Preserves wildcard identity and applies involutive negation `Not<F>` to handler `F`; double negation restores `Self`.
unsafe impl<F: HasNot> NegateArm for Wild<F> {
    type Not = Wild<Not<F>>;
}

/// Per-arm involutive negation contract for match-arm lists: negates every [`NegateArm`] in the list while preserving tuple or [`Cons`] outer shape.
///
/// Defined separately instead of implementing [`HasNot`] on raw Rust tuples to avoid polluting the general predicate space.
///
/// # Safety
///
/// Implementors must guarantee that negation preserves arm count, order, and variant markers, and that each arm's handler functions form a valid [`HasNot`] complementary pair.
pub unsafe trait NegateArms: IntoCons + Sized {
    /// Per-arm negated arm-list type (double negation restores `Self` identically).
    type Not: NegateArms<Not = Self>;
}

// SAFETY: Empty list is self-involutive.
unsafe impl NegateArms for Nil {
    type Not = Self;
}

// SAFETY: Preserves list order node by node, applying involutive negation to both head arm and tail list.
unsafe impl<Head: NegateArm, Tail: NegateArms> NegateArms for Cons<Head, Tail> {
    type Not = Cons<Head::Not, Tail::Not>;
}

// SAFETY: Empty tuple is self-involutive.
unsafe impl NegateArms for () {
    type Not = Self;
}

macro_rules! impl_negate_arms_tuple {
    ($($Elem:ident),+ $(,)?) => {
        // SAFETY: Preserves tuple length and arm order, invoking `NegateArm::Not` per element for strict involution and boolean complementarity.
        unsafe impl<$($Elem: NegateArm),+> NegateArms for ($($Elem,)+) {
            type Not = ($($Elem::Not,)+);
        }
    };
}

impl_negate_arms_tuple!(A0);
impl_negate_arms_tuple!(A0, A1);
impl_negate_arms_tuple!(A0, A1, A2);
impl_negate_arms_tuple!(A0, A1, A2, A3);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6, A7);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12);
impl_negate_arms_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13);
impl_negate_arms_tuple!(
    A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14
);
impl_negate_arms_tuple!(
    A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15
);

/// Sealed enum match evaluation protocol: discharges remaining variant roster `Rem` arm by arm and evaluates the matching handler.
///
/// To prevent external crates from forging impure implementations or bypassing exhaustiveness discharge, this trait is both `unsafe trait` and parameterized-sealed by `(E, Rem, C)`,
/// and [`Self::eval`] itself is `unsafe fn`; safe callers should always enter through [`eval_match`] or [`eval_match_except`].
///
/// # Safety
///
/// Implementors must guarantee:
/// 1. `eval` is total, deterministic, and side-effect-free, invoking the matching pure arm handler only when `Rem` is validly discharged across all reachable variants;
/// 2. Never forge discharged state or enter unreachable paths for undischarged reachable variants.
pub unsafe trait MatchVariants<E: HasVariants, Rem, C>:
    engine_sealed::MatchVariantsSealed<E, Rem, C>
{
    /// Unified output type produced by all arms.
    type Output;

    /// Evaluates the match arms.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `val`'s runtime variant is one of the reachable variants in `Rem` not yet marked [`Handled`](super::Handled)
    /// (e.g., entering with `Rem = E::Variants` initially, or stepping with `Rem::Rest` after each non-matching arm).
    #[must_use]
    unsafe fn eval(val: E, ctx: C) -> Self::Output;
}

// SAFETY: Trailing wildcard arm delegates directly to pure function `F::call((val, ctx))`, covering all remaining variants.
unsafe impl<E, Rem, C, F> MatchVariants<E, Rem, C> for Cons<Wild<F>, Nil>
where
    E: HasVariants,
    F: PureFunc<(E, C)>,
{
    type Output = F::Output;

    #[inline]
    unsafe fn eval(val: E, ctx: C) -> Self::Output {
        F::call((val, ctx))
    }
}

// SAFETY: Caller's precondition, valid `TakeVariantAt` discharge, and `Rem::Rest: AllHandled` statically guarantee `val` is in `V`, so extracting and delegating to `F` is exhaustive.
unsafe impl<E, Rem, C, V, F> MatchVariants<E, Rem, C> for Cons<On<V, F>, Nil>
where
    E: VariantExtract<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    Rem::Rest: AllHandled,
    F: PureFunc<(E::Payload, C)>,
{
    type Output = F::Output;

    #[inline]
    unsafe fn eval(val: E, ctx: C) -> Self::Output {
        if let Ok(payload) = val.extract() {
            F::call((payload, ctx))
        } else {
            debug_assert!(
                false,
                "MatchVariants invariant violated: unhandled reachable variant"
            );
            // SAFETY: By the caller's precondition, `val` belongs to an undischarged reachable variant in `Rem`;
            // after discharging `V`, `Rem::Rest: AllHandled` statically proves every remaining slot is `Handled` or `Uninhabited`.
            // Combined with the exhaustiveness and mutual-exclusion contracts of `HasVariants` and `VariantExtract`, this branch is unreachable.
            unsafe { core::hint::unreachable_unchecked() }
        }
    }
}

// SAFETY: Delegates to `F` when `V` matches; otherwise discharges `V` and recurses with `Rem::Rest` on the remaining valid `MatchVariants`.
unsafe impl<E, Rem, C, V, F, NextHead, NextTail> MatchVariants<E, Rem, C>
    for Cons<On<V, F>, Cons<NextHead, NextTail>>
where
    E: VariantExtract<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    F: PureFunc<(E::Payload, C)>,
    Cons<NextHead, NextTail>: MatchVariants<E, Rem::Rest, C, Output = F::Output>,
{
    type Output = F::Output;

    #[inline]
    unsafe fn eval(val: E, ctx: C) -> Self::Output {
        match val.extract() {
            Ok(payload) => F::call((payload, ctx)),
            Err(rest_val) => {
                // SAFETY: `val` belonged to an undischarged reachable variant in `Rem` and `extract` proved it is not `V`,
                // so `rest_val` necessarily belongs to an undischarged reachable variant in `Rem::Rest`.
                unsafe {
                    <Cons<NextHead, NextTail> as MatchVariants<E, Rem::Rest, C>>::eval(
                        rest_val, ctx,
                    )
                }
            }
        }
    }
}

// SAFETY: After discharging `V`, `Rem::Rest: AllHandled` statically guarantees `val` is in `V`, delegating directly to pure function `F`.
unsafe impl<E, Rem, C, V, F> MatchVariants<E, Rem, C> for Cons<OnCheck<V, F>, Nil>
where
    E: VariantCheck<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    Rem::Rest: AllHandled,
    F: PureFunc<(E, C)>,
{
    type Output = F::Output;

    #[inline]
    unsafe fn eval(val: E, ctx: C) -> Self::Output {
        // After discharging `V`, `Rem::Rest: AllHandled` statically proves `val` is in `V`; no redundant runtime discriminant check is needed.
        F::call((val, ctx))
    }
}

// SAFETY: Checks discriminant via `VariantCheck<V>`, delegating to `F` on match or recursing with `Rem::Rest` on mismatch.
unsafe impl<E, Rem, C, V, F, NextHead, NextTail> MatchVariants<E, Rem, C>
    for Cons<OnCheck<V, F>, Cons<NextHead, NextTail>>
where
    E: VariantCheck<V>,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    F: PureFunc<(E, C)>,
    Cons<NextHead, NextTail>: MatchVariants<E, Rem::Rest, C, Output = F::Output>,
{
    type Output = F::Output;

    #[inline]
    unsafe fn eval(val: E, ctx: C) -> Self::Output {
        if val.is_variant() {
            F::call((val, ctx))
        } else {
            // SAFETY: `val` belonged to an undischarged reachable variant in `Rem` and `is_variant` proved it is not `V`,
            // so `val` necessarily belongs to an undischarged reachable variant in `Rem::Rest`.
            unsafe { <Cons<NextHead, NextTail> as MatchVariants<E, Rem::Rest, C>>::eval(val, ctx) }
        }
    }
}

/// Sealed skipped-variant filter protocol: excludes variants listed in `Self` (`Cons<V, ...>` / `Nil`) via [`VariantCheck<V>`]
/// while discharging them from `Rem` at compile time, guaranteeing that `Some(val)` lies in the remaining undischarged reachable variants of [`Rest`](Self::Rest).
///
/// Depends only on discriminant checks without reading payloads, so variants holding `Cell`/`RefCell` can be skipped directly.
/// Downstream crates cannot implement this trait in safe code or bypass its parameterized seal via `unsafe impl` to tamper with `Rest`:
///
/// ```compile_fail
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::variant::{Cons, Nil, SkipVariants};
///
/// struct Marker;
/// struct LocalRem;
/// impl SkipVariants<Option<u8>, LocalRem> for Cons<Marker, Nil> {
///     type Rest = Nil;
///     fn skip(val: Option<u8>) -> Option<Option<u8>> { Some(val) }
/// }
/// ```
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::variant::{Cons, Nil, SkipVariants};
///
/// struct Marker;
/// struct LocalRem;
/// unsafe impl SkipVariants<Option<u8>, LocalRem> for Cons<Marker, Nil> {
///     type Rest = Nil;
///     fn skip(val: Option<u8>) -> Option<Option<u8>> { Some(val) }
/// }
/// ```
///
/// # Safety
///
/// Implementors must guarantee that `Some(val)` is returned if and only if `val` belongs to an undischarged reachable variant in `Self::Rest`,
/// otherwise dropping `val` purely and returning `None`; the entire process must be total, deterministic, and side-effect-free.
pub unsafe trait SkipVariants<E: HasVariants, Rem>:
    engine_sealed::SkipVariantsSealed<E, Rem>
{
    /// Remaining variant roster after excluding all variants in `Self`.
    type Rest;

    /// Returns `Some(val)` if `val` is not any variant in `Self`; otherwise drops `val` safely and returns `None`.
    #[must_use]
    fn skip(val: E) -> Option<E>;
}

// SAFETY: Empty skip list discharges no variants, returning `Some(val)` intact with `Rest = Rem`.
unsafe impl<E: HasVariants, Rem> SkipVariants<E, Rem> for Nil {
    type Rest = Rem;

    #[inline]
    fn skip(val: E) -> Option<E> {
        Some(val)
    }
}

// SAFETY: Drops `val` safely via `PureDrop` and returns `None` when `V` matches; otherwise `val` belongs to `Rem::Rest` and delegates recursively to `Tail::skip`.
unsafe impl<E, Rem, V, Tail> SkipVariants<E, Rem> for Cons<V, Tail>
where
    E: VariantCheck<V> + PureDrop,
    V: Variant<Enum = E::Enum>,
    Rem: TakeVariantAt<V::Index, V>,
    Tail: SkipVariants<E, Rem::Rest>,
{
    type Rest = Tail::Rest;

    #[inline]
    fn skip(val: E) -> Option<E> {
        if val.is_variant() {
            None
        } else {
            Tail::skip(val)
        }
    }
}

/// Performs compile-time exhaustiveness-checked variant matching on `val` with shared context `ctx` (the sole safe top-level entry point to [`MatchVariants`]).
///
/// Missing a reachable variant is rejected at compile time (`E0277`):
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::variant::{On, eval_match, option};
///
/// struct GetU8;
/// unsafe impl PureFunc<(u8, ())> for GetU8 {
///     type Output = u8;
///     fn call((x, ()): (u8, ())) -> u8 { x }
/// }
///
/// // Missing `option::None` (with no trailing `Wild`), statically rejected at compile time.
/// let _ = eval_match::<(On<option::Some, GetU8>,), _, _>(Some(1_u8), ());
/// ```
///
/// Duplicating a variant arm is rejected at compile time (`E0277`):
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::variant::{On, eval_match, option};
///
/// struct GetU8;
/// unsafe impl PureFunc<(u8, ())> for GetU8 {
///     type Output = u8;
///     fn call((x, ()): (u8, ())) -> u8 { x }
/// }
/// struct ZeroU8;
/// unsafe impl PureFunc<((), ())> for ZeroU8 {
///     type Output = u8;
///     fn call(_: ((), ())) -> u8 { 0 }
/// }
///
/// // Duplicate match on `option::Some`, statically rejected at compile time.
/// let _ = eval_match::<(On<option::Some, GetU8>, On<option::Some, GetU8>, On<option::None, ZeroU8>), _, _>(
///     Some(1_u8),
///     (),
/// );
/// ```
///
/// Placing `Wild` before the last arm is rejected at compile time (`E0277`):
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::variant::{On, Wild, eval_match, option};
///
/// struct AnyZero;
/// unsafe impl PureFunc<(Option<u8>, ())> for AnyZero {
///     type Output = u8;
///     fn call(_: (Option<u8>, ())) -> u8 { 0 }
/// }
/// struct UnitZero;
/// unsafe impl PureFunc<((), ())> for UnitZero {
///     type Output = u8;
///     fn call(_: ((), ())) -> u8 { 0 }
/// }
///
/// // No `On` arm may follow `Wild`; statically rejected at compile time.
/// let _ = eval_match::<(Wild<AnyZero>, On<option::None, UnitZero>), _, _>(Some(1_u8), ());
/// ```
///
/// Mixing variant markers from another enum family (e.g., `result::Ok` on `Option`) is statically rejected due to `Enum` family mismatch:
///
/// ```compile_fail
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::variant::{On, eval_match, option, result};
///
/// struct GetU8;
/// unsafe impl PureFunc<(u8, ())> for GetU8 {
///     type Output = u8;
///     fn call((x, ()): (u8, ())) -> u8 { x }
/// }
/// struct ZeroU8;
/// unsafe impl PureFunc<((), ())> for ZeroU8 {
///     type Output = u8;
///     fn call(_: ((), ())) -> u8 { 0 }
/// }
///
/// // `Option<u8>` belongs to `option::Enum`, whereas `result::Ok` belongs to `result::Enum`; statically rejected.
/// let _ = eval_match::<(On<result::Ok, GetU8>, On<option::None, ZeroU8>), _, _>(Some(1_u8), ());
/// ```
///
/// Even for unreachable (`Infallible`) variants, duplicate arms are rejected at compile time (`E0277`):
///
/// ```compile_fail,E0277
/// use core::convert::Infallible;
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::variant::{On, eval_match, result};
///
/// struct GetU8;
/// unsafe impl PureFunc<(u8, ())> for GetU8 {
///     type Output = u8;
///     fn call((x, ()): (u8, ())) -> u8 { x }
/// }
/// struct Absurd;
/// unsafe impl PureFunc<(Infallible, ())> for Absurd {
///     type Output = u8;
///     fn call((never, ()): (Infallible, ())) -> u8 { match never {} }
/// }
///
/// // Duplicate match on `result::Err`, statically rejected at compile time.
/// let _ = eval_match::<(On<result::Ok, GetU8>, On<result::Err, Absurd>, On<result::Err, Absurd>), _, _>(
///     Ok::<u8, Infallible>(1_u8),
///     (),
/// );
/// ```
///
/// Shared-reference penetration strictly upholds the view firewall: using `On<result::Err, ...>` on `&Result<u8, RefCell<bool>>` triggers `E0277`
/// (use [`OnCheck<result::Err, ...>`] when only checking `Err` without reading its payload):
///
/// ```compile_fail,E0277
/// use core::cell::RefCell;
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::variant::{On, eval_match, result};
///
/// struct IsPos;
/// unsafe impl<'a> PureFunc<(&'a u8, ())> for IsPos {
///     type Output = bool;
///     fn call((x, ()): (&'a u8, ())) -> bool { *x > 0 }
/// }
/// struct AlwaysFalse;
/// unsafe impl<I> PureFunc<I> for AlwaysFalse {
///     type Output = bool;
///     fn call(_: I) -> bool { false }
/// }
///
/// fn reject_refcell_err(r: &Result<u8, RefCell<bool>>) -> bool {
///     eval_match::<(On<result::Ok, IsPos>, On<result::Err, AlwaysFalse>), _, _>(r, ())
/// }
/// ```
#[must_use]
#[inline]
pub fn eval_match<Arms, E, C>(
    val: E,
    ctx: C,
) -> <Arms::Cons as MatchVariants<E, E::Variants, C>>::Output
where
    E: HasVariants,
    Arms: IntoCons,
    Arms::Cons: MatchVariants<E, E::Variants, C>,
{
    // SAFETY: The initial remaining roster `Rem` equals `E::Variants`; by the unsafe exhaustiveness contracts of `HasVariants` and `VariantCheck`/`VariantExtract`,
    // `val`'s runtime variant necessarily belongs to a reachable variant in `E::Variants`.
    unsafe { <Arms::Cons as MatchVariants<E, E::Variants, C>>::eval(val, ctx) }
}

/// First excludes all variants in `Skipped` (accepting both `Cons`/`Nil` and `0..=16` tuple sugar), then performs exhaustive matching on the remaining variants with `Rest`.
///
/// If `val` matches any variant in `Skipped`, `val` is safely dropped via `PureDrop` per [`SkipVariants`] and context `ctx` is returned intact as `Err(ctx)`;
/// otherwise returns `Ok(output)`.
///
/// # Errors
///
/// Returns `Err(ctx)` intact when `val` is one of the excluded variants in `Skipped`.
#[allow(clippy::type_complexity)]
#[inline]
pub fn eval_match_except<Skipped, Rest, E, C>(
    val: E,
    ctx: C,
) -> Result<
    <Rest::Cons as MatchVariants<
        E,
        <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest,
        C,
    >>::Output,
    C,
>
where
    E: HasVariants,
    Skipped: IntoCons,
    Skipped::Cons: SkipVariants<E, E::Variants>,
    Rest: IntoCons,
    Rest::Cons: MatchVariants<E, <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest, C>,
{
    match <Skipped::Cons as SkipVariants<E, E::Variants>>::skip(val) {
        Some(remaining) => {
            // SAFETY: `skip` returning `Some(remaining)` dynamically verified that `remaining` is none of the variants in `Skipped`;
            // combined with `HasVariants`'s exhaustiveness contract, its runtime variant necessarily belongs to an undischarged reachable variant.
            Ok(unsafe {
                <Rest::Cons as MatchVariants<
                    E,
                    <Skipped::Cons as SkipVariants<E, E::Variants>>::Rest,
                    C,
                >>::eval(remaining, ctx)
            })
        }
        None => Err(ctx),
    }
}
