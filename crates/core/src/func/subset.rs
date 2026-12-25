//! Refinement subset carrier operators: provides unwrapping/peeling, exact handle conversions, checked construction, lightweight classification, unchecked promise dropping/relaxation, and unchecked equivalence-transform [`PureFunc`] operators for [`Subset`], [`Proof`], [`CheckErr`], and [`HasBase`] (the generic pure observation view projection [`AsView`](crate::func::wire::single::AsView) lives in [`crate::func::wire::single`]).
//!
//! # Operator Categories
//!
//! 1. **Carrier unwrapping/peeling operators ([`AsInner`] / [`IntoInner`], [`AsBase`] / [`IntoBase`])**:
//!    - [`AsInner`] / [`IntoInner`] peels a single [`Subset`] layer and also supports [`Proof`] and [`CheckErr`] handles;
//!    - [`AsBase`] peels all [`Subset`] layers in one step (also supporting [`Proof`] and [`CheckErr`]); [`IntoBase`] consumes all [`Subset`] layers to recover the base carrier.
//! 2. **Exact handle conversion operators ([`AsSubset`] / [`IntoSubset`], [`AsProof`] / [`IntoProof`])**:
//!    - Borrows or consumes a [`Proof`] or [`CheckErr`] at zero cost into a full [`Subset`], or converts a [`CheckErr`] into its underlying [`Proof`].
//! 3. **Checked construction, exact proving, and lightweight classification operators**:
//!    - Checked construction: [`TryFromVal<P>`] / [`TryFromRef<P>`] (preserves exact [`CheckErr`]; stacks an outer checked layer directly onto existing [`Subset`] inputs);
//!    - Bidirectional exact proving: [`TryProveVal<P>`] / [`TryProveRef<P>`] (returns `Result<Proof, CheckErr>`);
//!    - Lightweight excluded-middle classification: [`ClassifyVal<P>`] / [`ClassifyRef<P>`] (requires only [`PredOnView`] with zero `Trace` construction; [`ClassifyRef`] natively supports `for<'a>` bounds on non-`'static` borrows).
//! 4. **Unchecked promise transformation operators ([`PromiseDropInner`], [`PromiseDropFirst`], [`PromiseDropSecond`], [`PromiseRelaxOrFirst<P>`], [`PromiseRelaxOrSecond<P>`], [`PromiseNestFirstInner`], [`PromiseNestSecondInner`], [`PromiseFlattenInnerFirst`], [`PromiseFlattenOuterFirst`], [`PromiseFlattenThenInnerFirst`], [`PromiseFlattenThenOuterFirst`], [`PromiseToAndThen`], [`PromiseSwapNested`], [`PromiseSwapAnd`], [`PromiseSwapOr`])**:
//!    - Support both by-value and shared-reference conversions (including `T: ?Sized`); [`PromiseDropSecond`], [`PromiseNestFirstInner`], and [`PromiseNestSecondInner`] support both [`AndFork`] and dependent refinement [`AndThen`] (as well as [`AndThenHeld`]).

use core::fmt;

use crate::Invariant;
use crate::func::branch::{AndThen, AndThenHeld};
use crate::func::logic::{AndFork, OrFork};
use crate::pure::func::PureFunc;
use crate::pure::pred::{Not, PredOnView};
use crate::pure::ty::HasBase;
use crate::pure::variant::IfBranch;
use crate::pure::view::HasView;
use crate::subset::Subset;
use crate::subset::exact::{
    CheckErr, CheckPredOnView, HasTrace, OwnershipMode, Proof, Ref, Val, WrapSubset,
};

// ============================================================================
// 1. Carrier peeling/unwrapping operators (`AsInner` / `IntoInner` / `AsBase` / `IntoBase`)
// ============================================================================

/// Single-layer subset and exact-handle shared-reference peeling operator: `(&'a Subset<P, T> | &'a Proof<P, T, M> | &'a CheckErr<P, T, M>) -> &'a T` (supports `T: ?Sized`).
#[derive(Debug)]
pub struct AsInner(());

// SAFETY: `Subset::as_inner` is a zero-cost shared-reference projection to the inner field; terminating, side-effect free, drop-free, and consistent across layers.
unsafe impl<'a, P: PredOnView<T>, T: ?Sized + HasView> PureFunc<&'a Subset<P, T>> for AsInner {
    type Output = &'a T;

    #[inline]
    fn call(input: &'a Subset<P, T>) -> &'a T {
        input.as_inner()
    }
}

// SAFETY: `Proof::as_inner` borrows the underlying carrier `&T` at zero cost; terminating and side-effect free.
unsafe impl<'a, P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> PureFunc<&'a Proof<P, T, M>>
    for AsInner
{
    type Output = &'a T;

    #[inline]
    fn call(input: &'a Proof<P, T, M>) -> &'a T {
        input.as_inner()
    }
}

// SAFETY: `CheckErr::as_inner` borrows the underlying carrier `&T` at zero cost; terminating and side-effect free.
unsafe impl<'a, P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>>
    PureFunc<&'a CheckErr<P, T, M>> for AsInner
{
    type Output = &'a T;

    #[inline]
    fn call(input: &'a CheckErr<P, T, M>) -> &'a T {
        input.as_inner()
    }
}

/// Single-layer subset and exact-handle owned unwrapping operator: `Subset<P, T> -> T`, and `Proof<P, T, M> | CheckErr<P, T, M> -> M::Inner`.
#[derive(Debug)]
pub struct IntoInner(());

// SAFETY: `Subset::into_inner` moves exclusive ownership of the inner value at zero cost without running any `Drop` or reading mutable state.
unsafe impl<P: PredOnView<T>, T: HasView> PureFunc<Subset<P, T>> for IntoInner {
    type Output = T;

    #[inline]
    fn call(input: Subset<P, T>) -> T {
        input.into_inner()
    }
}

// SAFETY: `Proof::into_inner` returns the original carrier `M::Inner` and discards only the `Copy` side-effect-free trace tag; terminating and side-effect free.
unsafe impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> PureFunc<Proof<P, T, M>>
    for IntoInner
{
    type Output = M::Inner;

    #[inline]
    fn call(input: Proof<P, T, M>) -> M::Inner {
        input.into_inner()
    }
}

// SAFETY: `CheckErr::into_inner` returns the original carrier `M::Inner` and discards only the `Copy` side-effect-free trace tag; terminating and side-effect free.
unsafe impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> PureFunc<CheckErr<P, T, M>>
    for IntoInner
{
    type Output = M::Inner;

    #[inline]
    fn call(input: CheckErr<P, T, M>) -> M::Inner {
        input.into_inner()
    }
}

/// Multi-layer full shared-reference peeling operator: `(&'a C) -> &'a C::Base` (covers `C: ?Sized + HasBase`, `&'a Proof<P, T, M>`, and `&'a CheckErr<P, T, M>`).
#[derive(Debug)]
pub struct AsBase(());

// SAFETY: `HasBase` is sealed; `HasBase::as_base` peels finitely many transparent `Subset` wrappers to return a shared reference to the base carrier.
unsafe impl<'a, C: ?Sized + HasBase> PureFunc<&'a C> for AsBase {
    type Output = &'a C::Base;

    #[inline]
    fn call(input: &'a C) -> &'a C::Base {
        input.as_base()
    }
}

// SAFETY: `Proof::as_base` borrows the innermost base carrier reference via `HasBase::as_base`; terminating and side-effect free.
unsafe impl<'a, P: HasTrace, T: ?Sized + HasView + HasBase, M: OwnershipMode<T>>
    PureFunc<&'a Proof<P, T, M>> for AsBase
{
    type Output = &'a T::Base;

    #[inline]
    fn call(input: &'a Proof<P, T, M>) -> &'a T::Base {
        input.as_base()
    }
}

// SAFETY: `CheckErr::as_base` borrows the innermost base carrier reference via `HasBase::as_base`; terminating and side-effect free.
unsafe impl<'a, P: HasTrace, T: ?Sized + HasView + HasBase, M: OwnershipMode<T>>
    PureFunc<&'a CheckErr<P, T, M>> for AsBase
{
    type Output = &'a T::Base;

    #[inline]
    fn call(input: &'a CheckErr<P, T, M>) -> &'a T::Base {
        input.as_base()
    }
}

/// Multi-layer full owned unwrapping operator: `C -> C::Base` (requires `C: HasBase` and `C::Base: Sized`).
#[derive(Debug)]
pub struct IntoBase(());

// SAFETY: `HasBase` is sealed; `HasBase::into_base` peels finitely many drop-free transparent `Subset` wrappers to recover the base value bitwise.
unsafe impl<C: HasBase> PureFunc<C> for IntoBase
where
    C::Base: Sized,
{
    type Output = C::Base;

    #[inline]
    fn call(input: C) -> C::Base {
        input.into_base()
    }
}

// ============================================================================
// 2. Exact handle conversion operators (`AsSubset` / `IntoSubset` / `AsProof` / `IntoProof`)
// ============================================================================

/// Read-only handle-to-subset borrowing operator: `(&'a Proof<P, T, M> | &'a CheckErr<P, T, M>) -> &'a Subset<P, T>`.
#[derive(Debug)]
pub struct AsSubset(());

// SAFETY: Delegates to `Proof::as_subset` to transparently reinterpret the target reference at zero cost; terminating and side-effect free.
unsafe impl<'a, P: PredOnView<T> + HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>>
    PureFunc<&'a Proof<P, T, M>> for AsSubset
{
    type Output = &'a Subset<P, T>;

    #[inline]
    fn call(input: &'a Proof<P, T, M>) -> &'a Subset<P, T> {
        input.as_subset()
    }
}

// SAFETY: Delegates to `CheckErr::as_subset` to transparently reinterpret the target reference at zero cost; terminating and side-effect free.
unsafe impl<'a, P: PredOnView<T> + HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>>
    PureFunc<&'a CheckErr<P, T, M>> for AsSubset
{
    type Output = &'a Subset<P, T>;

    #[inline]
    fn call(input: &'a CheckErr<P, T, M>) -> &'a Subset<P, T> {
        input.as_subset()
    }
}

/// Consuming handle-to-subset conversion operator: `(Proof<P, T, M> | CheckErr<P, T, M>) -> M::Subset` (`Subset<P, T>`, `&'a Subset<P, T>`, or `&'a mut Subset<P, T>`).
#[derive(Debug)]
pub struct IntoSubset(());

// SAFETY: Delegates to `Proof::into_subset`, transparently wrapping the carrier at zero cost and discarding the `Copy` trace tag; terminating and side-effect free.
unsafe impl<P: PredOnView<T> + HasTrace, T: ?Sized + HasView, M: WrapSubset<P, T>>
    PureFunc<Proof<P, T, M>> for IntoSubset
{
    type Output = M::Subset;

    #[inline]
    fn call(input: Proof<P, T, M>) -> M::Subset {
        input.into_subset()
    }
}

// SAFETY: Delegates to `CheckErr::into_subset`, transparently wrapping the carrier at zero cost and discarding the `Copy` trace tag; terminating and side-effect free.
unsafe impl<P: PredOnView<T> + HasTrace, T: ?Sized + HasView, M: WrapSubset<P, T>>
    PureFunc<CheckErr<P, T, M>> for IntoSubset
{
    type Output = M::Subset;

    #[inline]
    fn call(input: CheckErr<P, T, M>) -> M::Subset {
        input.into_subset()
    }
}

/// Read-only error-handle-to-proof borrowing operator: `(&'a CheckErr<P, T, M>) -> &'a Proof<P, T, M>`.
#[derive(Debug)]
pub struct AsProof(());

// SAFETY: `CheckErr` transparently wraps `Proof`; `as_proof` returns the inner reference at zero cost, terminating and side-effect free.
unsafe impl<'a, P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>>
    PureFunc<&'a CheckErr<P, T, M>> for AsProof
{
    type Output = &'a Proof<P, T, M>;

    #[inline]
    fn call(input: &'a CheckErr<P, T, M>) -> &'a Proof<P, T, M> {
        input.as_proof()
    }
}

/// Consuming error-handle-to-proof conversion operator: `CheckErr<P, T, M> -> Proof<P, T, M>`.
#[derive(Debug)]
pub struct IntoProof(());

// SAFETY: `CheckErr` transparently wraps `Proof`; `into_proof` moves ownership at zero cost with no drops or side effects.
unsafe impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>> PureFunc<CheckErr<P, T, M>>
    for IntoProof
{
    type Output = Proof<P, T, M>;

    #[inline]
    fn call(input: CheckErr<P, T, M>) -> Proof<P, T, M> {
        input.into_proof()
    }
}

// ============================================================================
// 3. Checked construction, bidirectional exact proving, and lightweight classification operators
// ============================================================================

/// Owned checked-construction operator: `T -> Result<Subset<P, T>, CheckErr<Not<P>, T, Val>>` (corresponds to [`Subset::try_from_val`]; directly stacks an outer checked layer on existing [`Subset`] inputs).
pub struct TryFromVal<P>(Invariant<P>);

/// Shared-reference checked-construction operator: `&'a T -> Result<&'a Subset<P, T>, CheckErr<Not<P>, T, Ref<'a>>>` (corresponds to [`Subset::try_from_ref`]; supports `T: ?Sized`).
///
/// # Lifetime Bound Note
///
/// Because [`Ref<'a>`] in the return type requires an explicit `T: 'a` bound via [`OwnershipMode<T>`] (and `&'a Subset<P, T>` requires `P: 'a`),
/// when building higher-ranked (`for<'a>`) predicate pipelines over non-`'static` borrowed carriers,
/// prefer [`ClassifyRef<P>`] or [`RefineIf`](crate::func::branch::RefineIf), neither of which requires an explicit `T: 'a` bound.
pub struct TryFromRef<P>(Invariant<P>);

/// Owned bidirectional lossless exact-proving operator: `T -> Result<Proof<P, T, Val>, CheckErr<Not<P>, T, Val>>` (corresponds to [`Subset::try_prove_val`]).
pub struct TryProveVal<P>(Invariant<P>);

/// Shared-reference bidirectional lossless exact-proving operator: `&'a T -> Result<Proof<P, T, Ref<'a>>, CheckErr<Not<P>, T, Ref<'a>>>` (corresponds to [`Subset::try_prove_ref`]; supports `T: ?Sized`).
///
/// Like [`TryFromRef`], [`Ref<'a>`] requires `T: 'a`; prefer [`ClassifyRef<P>`] for `for<'a>` predicate pipelines over non-`'static` borrowed carriers.
pub struct TryProveRef<P>(Invariant<P>);

/// Owned lightweight excluded-middle classification operator: `T -> IfBranch<Subset<P, T>, Subset<Not<P>, T>>` (requires only [`PredOnView`] with zero `Trace` construction).
pub struct ClassifyVal<P>(Invariant<P>);

/// Shared-reference lightweight excluded-middle classification operator: `&'a T -> IfBranch<&'a Subset<P, T>, &'a Subset<Not<P>, T>>` (requires only [`PredOnView`] with zero `Trace` construction; supports `T: ?Sized` and `for<'a>` bounds on non-`'static` borrows).
pub struct ClassifyRef<P>(Invariant<P>);

impl_op_debug!(
    TryFromVal<P>,
    TryFromRef<P>,
    TryProveVal<P>,
    TryProveRef<P>,
    ClassifyVal<P>,
    ClassifyRef<P>,
);

// SAFETY: Delegates to `Subset::try_from_val`, performing a single short-circuiting pure check on the canonical read-only view; terminating, side-effect free, and reads no non-exclusive mutable state.
unsafe impl<P: CheckPredOnView<T>, T: HasView> PureFunc<T> for TryFromVal<P> {
    type Output = Result<Subset<P, T>, CheckErr<Not<P>, T, Val>>;

    #[inline]
    fn call(input: T) -> Self::Output {
        Subset::<P, T>::try_from_val(input)
    }
}

// SAFETY: Delegates to `Subset::try_from_ref`, performing a single short-circuiting pure check on the canonical read-only view while preserving the full borrow lifetime `'a`.
unsafe impl<'a, P: 'a + CheckPredOnView<T>, T: ?Sized + HasView + 'a> PureFunc<&'a T>
    for TryFromRef<P>
{
    type Output = Result<&'a Subset<P, T>, CheckErr<Not<P>, T, Ref<'a>>>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        Subset::<P, T>::try_from_ref(input)
    }
}

// SAFETY: Delegates to `Subset::try_prove_val`, performing a single short-circuiting pure check on the canonical read-only view; terminating and side-effect free.
unsafe impl<P: CheckPredOnView<T>, T: HasView> PureFunc<T> for TryProveVal<P> {
    type Output = Result<Proof<P, T, Val>, CheckErr<Not<P>, T, Val>>;

    #[inline]
    fn call(input: T) -> Self::Output {
        Subset::<P, T>::try_prove_val(input)
    }
}

// SAFETY: Delegates to `Subset::try_prove_ref`, performing a single short-circuiting pure check on the canonical read-only view while preserving the full borrow lifetime `'a`.
unsafe impl<'a, P: CheckPredOnView<T>, T: ?Sized + HasView + 'a> PureFunc<&'a T>
    for TryProveRef<P>
{
    type Output = Result<Proof<P, T, Ref<'a>>, CheckErr<Not<P>, T, Ref<'a>>>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        Subset::<P, T>::try_prove_ref(input)
    }
}

// SAFETY: Evaluates `P::call` once on the canonical read-only view and wraps the owned value at zero cost into neutral `IfBranch` under `P` or `Not<P>` (by `HasNot` complementarity); terminating and side-effect free.
unsafe impl<P: PredOnView<T>, T: HasView> PureFunc<T> for ClassifyVal<P> {
    type Output = IfBranch<Subset<P, T>, Subset<Not<P>, T>>;

    #[inline]
    fn call(input: T) -> Self::Output {
        if P::call(input.view()) {
            // SAFETY: Just verified `P::call(input.view()) == true`.
            IfBranch::Then(unsafe { Subset::from_val_unchecked(input) })
        } else {
            // SAFETY: `P::call(input.view()) == false` implies `Not<P>` holds by the `HasNot` complementarity contract.
            IfBranch::Else(unsafe { Subset::from_val_unchecked(input) })
        }
    }
}

// SAFETY: Evaluates `P::call` once on the canonical read-only view and reinterprets the shared reference at zero cost into neutral `IfBranch`; `&'a T` in the header avoids an explicit `T: 'a` bound for `for<'a>` compatibility on non-`'static` borrows.
unsafe impl<'a, P: 'a + PredOnView<T>, T: ?Sized + HasView> PureFunc<&'a T> for ClassifyRef<P>
where
    Not<P>: 'a,
{
    type Output = IfBranch<&'a Subset<P, T>, &'a Subset<Not<P>, T>>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        if P::call(input.view()) {
            // SAFETY: Just verified `P::call(input.view()) == true`, which holds for the entire borrow lifetime.
            IfBranch::Then(unsafe { Subset::from_ref_unchecked(input) })
        } else {
            // SAFETY: `P::call(input.view()) == false` implies `Not<P>` holds for the entire borrow lifetime by the `HasNot` complementarity contract.
            IfBranch::Else(unsafe { Subset::from_ref_unchecked(input) })
        }
    }
}

// ============================================================================
// 4. Unchecked promise dropping, relaxation, and equivalence-transform operators (both by-value and by-ref)
// ============================================================================

macro_rules! impl_subset_rewrite_op {
    (
        $(#[$meta:meta])* $Op:ident :
        [$($g:ident),+] $In:ty => $Out:ty
        | $val_method:ident, $ref_method:ident
        where $($bounds:tt)+
    ) => {
        $(#[$meta])*
        #[derive(Debug)]
        pub struct $Op(());

        // SAFETY: Delegates to `Subset::$val_method` for a zero-runtime-check transparent owned wrapper retagging; drop-free, reads no mutable state, and leaves the underlying value untouched.
        unsafe impl<$($g,)+ T: HasView> PureFunc<$In> for $Op
        where
            $($bounds)+
        {
            type Output = $Out;

            #[inline]
            fn call(input: $In) -> $Out {
                input.$val_method()
            }
        }

        // SAFETY: Delegates to `Subset::$ref_method` for a zero-runtime-check transparent shared-reference retagging (supports `T: ?Sized`); terminating and side-effect free.
        unsafe impl<'a, $($g,)+ T: ?Sized + HasView> PureFunc<&'a $In> for $Op
        where
            $($bounds)+
        {
            type Output = &'a $Out;

            #[inline]
            fn call(input: &'a $In) -> &'a $Out {
                input.$ref_method()
            }
        }
    };
}

impl_subset_rewrite_op!(
    /// Unchecked inner-promise drop operator: `Subset<Q, Subset<P, T>> -> Subset<Q, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_drop_inner`]).
    PromiseDropInner : [Q, P] Subset<Q, Subset<P, T>> => Subset<Q, T>
    | promise_into_drop_inner, promise_as_drop_inner
    where P: PredOnView<T>, Q: PredOnView<Subset<P, T>> + PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked first-conjunct drop operator: `Subset<AndFork<F, S>, T> -> Subset<S, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_drop_first`]).
    PromiseDropFirst : [F, S] Subset<AndFork<F, S>, T> => Subset<S, T>
    | promise_into_drop_first, promise_as_drop_first
    where F: PredOnView<T>, S: PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked second-conjunct drop operator: `Subset<AndFork<F, S>, T> -> Subset<F, T>`,
    /// `Subset<AndThen<P, Q>, T> -> Subset<P, T>`, and `Subset<AndThenHeld<P, Q>, T> -> Subset<P, T>` (with `&'a` ref variants; corresponds to [`Subset::promise_into_drop_second`]).
    PromiseDropSecond : [F, S] Subset<AndFork<F, S>, T> => Subset<F, T>
    | promise_into_drop_second, promise_as_drop_second
    where F: PredOnView<T>, S: PredOnView<T>
);

// SAFETY: Delegates to `Subset::<AndThen<P, Q>, T>::promise_into_drop_second` for a zero-runtime-check transparent owned wrapper retagging.
unsafe impl<P, Q, T> PureFunc<Subset<AndThen<P, Q>, T>> for PromiseDropSecond
where
    T: HasView,
    P: PredOnView<T>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Output = Subset<P, T>;

    #[inline]
    fn call(input: Subset<AndThen<P, Q>, T>) -> Subset<P, T> {
        input.promise_into_drop_second()
    }
}

// SAFETY: Delegates to `Subset::<AndThen<P, Q>, T>::promise_as_drop_second` for a zero-runtime-check transparent shared-reference retagging.
unsafe impl<'a, P, Q, T> PureFunc<&'a Subset<AndThen<P, Q>, T>> for PromiseDropSecond
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Output = &'a Subset<P, T>;

    #[inline]
    fn call(input: &'a Subset<AndThen<P, Q>, T>) -> &'a Subset<P, T> {
        input.promise_as_drop_second()
    }
}

// SAFETY: Delegates to `Subset::<AndThenHeld<P, Q>, T>::promise_into_drop_second` for a zero-runtime-check transparent owned wrapper retagging.
unsafe impl<P, Q, T> PureFunc<Subset<AndThenHeld<P, Q>, T>> for PromiseDropSecond
where
    T: HasView,
    P: PredOnView<T>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Output = Subset<P, T>;

    #[inline]
    fn call(input: Subset<AndThenHeld<P, Q>, T>) -> Subset<P, T> {
        input.promise_into_drop_second()
    }
}

// SAFETY: Delegates to `Subset::<AndThenHeld<P, Q>, T>::promise_as_drop_second` for a zero-runtime-check transparent shared-reference retagging.
unsafe impl<'a, P, Q, T> PureFunc<&'a Subset<AndThenHeld<P, Q>, T>> for PromiseDropSecond
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Output = &'a Subset<P, T>;

    #[inline]
    fn call(input: &'a Subset<AndThenHeld<P, Q>, T>) -> &'a Subset<P, T> {
        input.promise_as_drop_second()
    }
}

impl_subset_rewrite_op!(
    /// Unchecked conjunction-to-nested operator (first conjunct inner): `Subset<AndFork<F, S>, T> -> Subset<S, Subset<F, T>>`,
    /// `Subset<AndThen<P, Q>, T> -> Subset<Q, Subset<P, T>>`, and `Subset<AndThenHeld<P, Q>, T> -> Subset<Q, Subset<P, T>>` (with `&'a` ref variants; corresponds to [`Subset::promise_into_nest_first_inner`]).
    PromiseNestFirstInner : [F, S] Subset<AndFork<F, S>, T> => Subset<S, Subset<F, T>>
    | promise_into_nest_first_inner, promise_as_nest_first_inner
    where F: PredOnView<T>, S: PredOnView<T> + PredOnView<Subset<F, T>>
);

// SAFETY: Delegates to `Subset::<AndThen<P, Q>, T>::promise_into_nest_first_inner` for a zero-runtime-check transparent equivalence nesting.
unsafe impl<P, Q, T> PureFunc<Subset<AndThen<P, Q>, T>> for PromiseNestFirstInner
where
    T: HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Output = Subset<Q, Subset<P, T>>;

    #[inline]
    fn call(input: Subset<AndThen<P, Q>, T>) -> Subset<Q, Subset<P, T>> {
        input.promise_into_nest_first_inner()
    }
}

// SAFETY: Delegates to `Subset::<AndThen<P, Q>, T>::promise_as_nest_first_inner` for a zero-runtime-check transparent shared-reference equivalence nesting.
unsafe impl<'a, P, Q, T> PureFunc<&'a Subset<AndThen<P, Q>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Output = &'a Subset<Q, Subset<P, T>>;

    #[inline]
    fn call(input: &'a Subset<AndThen<P, Q>, T>) -> &'a Subset<Q, Subset<P, T>> {
        input.promise_as_nest_first_inner()
    }
}

// SAFETY: Delegates to `Subset::<AndThenHeld<P, Q>, T>::promise_into_nest_first_inner` for a zero-runtime-check transparent equivalence nesting.
unsafe impl<P, Q, T> PureFunc<Subset<AndThenHeld<P, Q>, T>> for PromiseNestFirstInner
where
    T: HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Output = Subset<Q, Subset<P, T>>;

    #[inline]
    fn call(input: Subset<AndThenHeld<P, Q>, T>) -> Subset<Q, Subset<P, T>> {
        input.promise_into_nest_first_inner()
    }
}

// SAFETY: Delegates to `Subset::<AndThenHeld<P, Q>, T>::promise_as_nest_first_inner` for a zero-runtime-check transparent shared-reference equivalence nesting.
unsafe impl<'a, P, Q, T> PureFunc<&'a Subset<AndThenHeld<P, Q>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Output = &'a Subset<Q, Subset<P, T>>;

    #[inline]
    fn call(input: &'a Subset<AndThenHeld<P, Q>, T>) -> &'a Subset<Q, Subset<P, T>> {
        input.promise_as_nest_first_inner()
    }
}

impl_subset_rewrite_op!(
    /// Unchecked conjunction-to-nested operator (second conjunct inner): `Subset<AndFork<F, S>, T> -> Subset<F, Subset<S, T>>`
    /// and `Subset<AndThen<P, Q>, T> -> Subset<P, Subset<Q, T>>` (with `&'a` ref variants; corresponds to [`Subset::promise_into_nest_second_inner`]).
    PromiseNestSecondInner : [F, S] Subset<AndFork<F, S>, T> => Subset<F, Subset<S, T>>
    | promise_into_nest_second_inner, promise_as_nest_second_inner
    where S: PredOnView<T>, F: PredOnView<T> + PredOnView<Subset<S, T>>
);

// SAFETY: Delegates to `Subset::<AndThen<P, Q>, T>::promise_into_nest_second_inner` for a zero-runtime-check transparent equivalence nesting.
unsafe impl<P, Q, T> PureFunc<Subset<AndThen<P, Q>, T>> for PromiseNestSecondInner
where
    T: HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Output = Subset<P, Subset<Q, T>>;

    #[inline]
    fn call(input: Subset<AndThen<P, Q>, T>) -> Subset<P, Subset<Q, T>> {
        input.promise_into_nest_second_inner()
    }
}

// SAFETY: Delegates to `Subset::<AndThen<P, Q>, T>::promise_as_nest_second_inner` for a zero-runtime-check transparent shared-reference equivalence nesting.
unsafe impl<'a, P, Q, T> PureFunc<&'a Subset<AndThen<P, Q>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Output = &'a Subset<P, Subset<Q, T>>;

    #[inline]
    fn call(input: &'a Subset<AndThen<P, Q>, T>) -> &'a Subset<P, Subset<Q, T>> {
        input.promise_as_nest_second_inner()
    }
}

// SAFETY: Delegates to `Subset::<AndThenHeld<P, Q>, T>::promise_into_nest_second_inner` for a zero-runtime-check transparent equivalence nesting.
unsafe impl<P, Q, T> PureFunc<Subset<AndThenHeld<P, Q>, T>> for PromiseNestSecondInner
where
    T: HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Output = Subset<P, Subset<Q, T>>;

    #[inline]
    fn call(input: Subset<AndThenHeld<P, Q>, T>) -> Subset<P, Subset<Q, T>> {
        input.promise_into_nest_second_inner()
    }
}

// SAFETY: Delegates to `Subset::<AndThenHeld<P, Q>, T>::promise_as_nest_second_inner` for a zero-runtime-check transparent shared-reference equivalence nesting.
unsafe impl<'a, P, Q, T> PureFunc<&'a Subset<AndThenHeld<P, Q>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Output = &'a Subset<P, Subset<Q, T>>;

    #[inline]
    fn call(input: &'a Subset<AndThenHeld<P, Q>, T>) -> &'a Subset<P, Subset<Q, T>> {
        input.promise_as_nest_second_inner()
    }
}

impl_subset_rewrite_op!(
    /// Unchecked nested-to-flat conjunction operator (inner predicate first): `Subset<Q, Subset<P, T>> -> Subset<AndFork<P, Q>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_flatten_inner_first`]).
    PromiseFlattenInnerFirst : [Q, P] Subset<Q, Subset<P, T>> => Subset<AndFork<P, Q>, T>
    | promise_into_flatten_inner_first, promise_as_flatten_inner_first
    where P: PredOnView<T>, Q: PredOnView<Subset<P, T>> + PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked nested-to-flat conjunction operator (outer predicate first): `Subset<Q, Subset<P, T>> -> Subset<AndFork<Q, P>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_flatten_outer_first`]).
    PromiseFlattenOuterFirst : [Q, P] Subset<Q, Subset<P, T>> => Subset<AndFork<Q, P>, T>
    | promise_into_flatten_outer_first, promise_as_flatten_outer_first
    where P: PredOnView<T>, Q: PredOnView<Subset<P, T>> + PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked nested-to-flat dependent conjunction operator (inner `P` first): `Subset<Q, Subset<P, T>> -> Subset<AndThen<P, Q>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_flatten_then_inner_first`]).
    PromiseFlattenThenInnerFirst : [Q, P] Subset<Q, Subset<P, T>> => Subset<AndThen<P, Q>, T>
    | promise_into_flatten_then_inner_first, promise_as_flatten_then_inner_first
    where P: PredOnView<T>, Q: PredOnView<Subset<P, T>>, AndThen<P, Q>: PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked nested-to-flat dependent conjunction operator (outer `Q` first): `Subset<Q, Subset<P, T>> -> Subset<AndThen<Q, P>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_flatten_then_outer_first`]).
    PromiseFlattenThenOuterFirst : [Q, P] Subset<Q, Subset<P, T>> => Subset<AndThen<Q, P>, T>
    | promise_into_flatten_then_outer_first, promise_as_flatten_then_outer_first
    where P: PredOnView<T> + PredOnView<Subset<Q, T>>, Q: PredOnView<Subset<P, T>> + PredOnView<T>, AndThen<Q, P>: PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked nominal-to-standard dependent conjunction operator: `Subset<AndThenHeld<P, Q>, T> -> Subset<AndThen<P, Q>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_to_and_then`]).
    PromiseToAndThen : [P, Q] Subset<AndThenHeld<P, Q>, T> => Subset<AndThen<P, Q>, T>
    | promise_into_to_and_then, promise_as_to_and_then
    where AndThenHeld<P, Q>: PredOnView<T>, AndThen<P, Q>: PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked nested-layer swap operator: `Subset<Q, Subset<P, T>> -> Subset<P, Subset<Q, T>>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_swap_nested`]).
    PromiseSwapNested : [Q, P] Subset<Q, Subset<P, T>> => Subset<P, Subset<Q, T>>
    | promise_into_swap_nested, promise_as_swap_nested
    where P: PredOnView<T> + PredOnView<Subset<Q, T>>, Q: PredOnView<Subset<P, T>> + PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked conjunction-order swap operator: `Subset<AndFork<F, S>, T> -> Subset<AndFork<S, F>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_swap_and`]).
    PromiseSwapAnd : [F, S] Subset<AndFork<F, S>, T> => Subset<AndFork<S, F>, T>
    | promise_into_swap_and, promise_as_swap_and
    where F: PredOnView<T>, S: PredOnView<T>
);

impl_subset_rewrite_op!(
    /// Unchecked disjunction-order swap operator: `Subset<OrFork<F, S>, T> -> Subset<OrFork<S, F>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_swap_or`]).
    PromiseSwapOr : [F, S] Subset<OrFork<F, S>, T> => Subset<OrFork<S, F>, T>
    | promise_into_swap_or, promise_as_swap_or
    where F: PredOnView<T>, S: PredOnView<T>
);

macro_rules! impl_relax_or_op {
    ($(#[$meta:meta])* $Op:ident => $OutP:ty | $val_method:ident, $ref_method:ident) => {
        $(#[$meta])*
        pub struct $Op<P>(Invariant<P>);

        impl<P> fmt::Debug for $Op<P> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(stringify!($Op))
            }
        }

        // SAFETY: Delegates to `Subset::$val_method` for zero-runtime-check transparent disjunctive widening; drop-free, reads no mutable state, and leaves the underlying value untouched.
        unsafe impl<P: PredOnView<T>, Q: PredOnView<T>, T: HasView> PureFunc<Subset<Q, T>> for $Op<P> {
            type Output = Subset<$OutP, T>;

            #[inline]
            fn call(input: Subset<Q, T>) -> Self::Output {
                input.$val_method::<P>()
            }
        }

        // SAFETY: Delegates to `Subset::$ref_method` for zero-runtime-check transparent borrowed disjunctive widening (supports `T: ?Sized`); terminating and side-effect free.
        unsafe impl<'a, P: 'a + PredOnView<T>, Q: PredOnView<T>, T: ?Sized + HasView>
            PureFunc<&'a Subset<Q, T>> for $Op<P>
        {
            type Output = &'a Subset<$OutP, T>;

            #[inline]
            fn call(input: &'a Subset<Q, T>) -> Self::Output {
                input.$ref_method::<P>()
            }
        }
    };
}

impl_relax_or_op!(
    /// Unchecked disjunctive widening operator prepending alternative `P`: `Subset<Q, T> -> Subset<OrFork<P, Q>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_relax_or_first`]).
    PromiseRelaxOrFirst => OrFork<P, Q> | promise_into_relax_or_first, promise_as_relax_or_first
);

impl_relax_or_op!(
    /// Unchecked disjunctive widening operator appending alternative `P`: `Subset<Q, T> -> Subset<OrFork<Q, P>, T>` (and `&'a` ref variant; corresponds to [`Subset::promise_into_relax_or_second`]).
    PromiseRelaxOrSecond => OrFork<Q, P> | promise_into_relax_or_second, promise_as_relax_or_second
);

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use crate::func::cmp::{GeConst, Gt0, Le0, LtConst};
    use crate::func::constant::{Const, U8};
    use crate::func::int::{IsEven, IsOdd};
    use crate::func::len::{IsEmpty, IsNonEmpty};
    use crate::func::logic::{AndFork, OrFork};
    use crate::func::wire::single::{AsView, Then};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::{AutoNot, Not, PredOnView, RawNot};
    use crate::pure::ty::IsBase;
    use crate::pure::variant::IfBranch;
    use crate::pure::view::{HasView, SliceView};
    use crate::subset::Subset;
    use crate::subset::exact::{CheckErr, OrBranch, Proof, Ref, Val};

    use super::{
        AsBase, AsInner, AsProof, AsSubset, ClassifyRef, ClassifyVal, IntoBase, IntoInner,
        IntoProof, IntoSubset, PromiseDropFirst, PromiseDropInner, PromiseDropSecond,
        PromiseFlattenInnerFirst, PromiseFlattenOuterFirst, PromiseFlattenThenInnerFirst,
        PromiseFlattenThenOuterFirst, PromiseNestFirstInner, PromiseNestSecondInner,
        PromiseRelaxOrFirst, PromiseRelaxOrSecond, PromiseSwapAnd, PromiseSwapNested,
        PromiseSwapOr, PromiseToAndThen, TryFromRef, TryFromVal, TryProveRef, TryProveVal,
    };

    #[derive(Debug, PartialEq, Eq)]
    struct Account {
        id: u64,
        cache: Cell<i64>,
    }
    #[repr(transparent)]
    struct AccountView(Account);
    impl core::fmt::Debug for AccountView {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("AccountView")
        }
    }
    impl AccountView {
        fn id(&self) -> u64 {
            self.0.id
        }
    }
    impl IsBase for Account {}
    impl IsBase for AccountView {}
    // SAFETY: `AccountView` exposes only immutable `id`, physically shielding the `Cell` cache.
    unsafe impl HasView for AccountView {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Transparently reinterprets as `AccountView`.
    unsafe impl HasView for Account {
        type View = AccountView;
        fn view(&self) -> &AccountView {
            // SAFETY: `AccountView` is `#[repr(transparent)]`.
            unsafe { &*(core::ptr::from_ref(self).cast::<AccountView>()) }
        }
    }

    struct IdNonZero;
    impl AutoNot for IdNonZero {}
    // SAFETY: Reads the immutable `id` field.
    unsafe impl<'a> PureFunc<&'a AccountView> for IdNonZero {
        type Output = bool;

        fn call(acc: &'a AccountView) -> bool {
            acc.id() != 0
        }
    }

    struct IdGt100;
    impl AutoNot for IdGt100 {}
    // SAFETY: Reads the immutable `id` field.
    unsafe impl<'a> PureFunc<&'a AccountView> for IdGt100 {
        type Output = bool;

        fn call(acc: &'a AccountView) -> bool {
            acc.id() > 100
        }
    }

    struct ShortBytes;
    impl AutoNot for ShortBytes {}
    // SAFETY: Slice length is immutable without `&mut`.
    unsafe impl<'a> PureFunc<&'a SliceView<u8>> for ShortBytes {
        type Output = bool;
        fn call(s: &'a SliceView<u8>) -> bool {
            s.len() <= 8
        }
    }

    struct FirstByteEq7;
    impl AutoNot for FirstByteEq7 {}
    // SAFETY: Defined only on non-empty slice-view subset `&Subset<IsNonEmpty, SliceView<u8>>`, never out of bounds.
    unsafe impl<'a> PureFunc<&'a Subset<IsNonEmpty, SliceView<u8>>> for FirstByteEq7 {
        type Output = bool;
        fn call(s: &'a Subset<IsNonEmpty, SliceView<u8>>) -> bool {
            s.as_inner().first() == Some(&7)
        }
    }

    const fn assert_pred_on_view<P: PredOnView<T>, T: ?Sized + HasView>() {}

    #[test]
    fn peel_funcs_bridge_nested_subsets_without_deref_or_pure_drop() {
        type L1 = Subset<IdNonZero, Account>;
        type L2PredViaInner = Then<AsInner, IdGt100>;
        type L2 = Subset<L2PredViaInner, L1>;
        type L3PredViaBase = Then<AsBase, IdGt100>;

        assert_pred_on_view::<L2PredViaInner, L1>();
        assert_pred_on_view::<L3PredViaBase, L2>();
        assert_pred_on_view::<Not<L3PredViaBase>, L2>();

        let acc = Account {
            id: 256,
            cache: Cell::new(1),
        };
        let s1: L1 = Subset::try_from_val(acc).expect("256 != 0");
        assert!(L2PredViaInner::call(s1.view()));

        let s2: L2 = Subset::try_from_val(s1).expect("256 > 100");
        s2.as_base().cache.set(999);
        assert!(L3PredViaBase::call(s2.view()));
        assert!(!<Then<AsBase, RawNot<IdGt100>>>::call(s2.view()));
        assert_eq!(AsInner::call(&s2).as_inner().id, 256);
        assert_eq!(AsBase::call(&s2).cache.get(), 999);
        assert_eq!(AsView::call(&s2).as_base().id(), 256);

        let back_s1: L1 = IntoInner::call(s2);
        let raw_acc: Account = IntoBase::call(back_s1);
        assert_eq!(raw_acc.id, 256);
        assert_eq!(raw_acc.cache.get(), 999);
    }

    #[test]
    fn promise_rewrite_operators_work_by_val_by_ref_and_in_pipelines() {
        type Lt50 = LtConst<Const<U8<50>>>;
        type Ge50 = GeConst<Const<U8<50>>>;
        type DepPredOnFlatAnd = Then<PromiseDropSecond, FirstByteEq7>;

        assert_pred_on_view::<DepPredOnFlatAnd, Subset<AndFork<IsNonEmpty, ShortBytes>, [u8]>>();
        let flat_bytes: &Subset<AndFork<IsNonEmpty, ShortBytes>, [u8]> =
            Subset::try_from_ref(&[7_u8, 1_u8][..]).expect("valid");
        assert!(DepPredOnFlatAnd::call(flat_bytes.view()));
        assert!(!<Not<DepPredOnFlatAnd>>::call(flat_bytes.view()));
        let checked_first7: &Subset<DepPredOnFlatAnd, _> =
            Subset::try_from_ref(flat_bytes).expect("first == 7");
        assert_eq!(checked_first7.as_base(), &[7_u8, 1_u8][..]);

        let s: Subset<AndFork<Gt0, Lt50>, u8> = Subset::try_from_val(20_u8).expect("in (0, 50)");

        let r_swapped: &Subset<AndFork<Lt50, Gt0>, u8> = PromiseSwapAnd::call(&s);
        let r_nested_f: &Subset<Gt0, Subset<Lt50, u8>> = PromiseNestFirstInner::call(r_swapped);
        let r_nested_s: &Subset<Lt50, Subset<Gt0, u8>> = PromiseNestSecondInner::call(r_swapped);
        let r_swap_nest: &Subset<Lt50, Subset<Gt0, u8>> = PromiseSwapNested::call(r_nested_f);
        let r_drop_in: &Subset<Lt50, u8> = PromiseDropInner::call(r_swap_nest);
        let r_back_inner: &Subset<AndFork<Lt50, Gt0>, u8> =
            PromiseFlattenInnerFirst::call(r_nested_f);
        let r_back_outer: &Subset<AndFork<Lt50, Gt0>, u8> =
            PromiseFlattenOuterFirst::call(r_nested_s);
        let r_first: &Subset<Lt50, u8> = PromiseDropSecond::call(r_back_inner);
        let r_second: &Subset<Gt0, u8> = PromiseDropFirst::call(r_back_outer);
        let r_or_second: &Subset<OrFork<Gt0, Ge50>, u8> =
            PromiseRelaxOrSecond::<Ge50>::call(r_second);
        let r_or_first: &Subset<OrFork<Ge50, Gt0>, u8> =
            PromiseRelaxOrFirst::<Ge50>::call(r_second);
        let r_or_swapped: &Subset<OrFork<Gt0, Ge50>, u8> = PromiseSwapOr::call(r_or_first);
        assert_eq!(*r_drop_in, *r_first);
        assert_eq!(*r_or_second, *r_or_swapped);

        let v_swapped = PromiseSwapAnd::call(s);
        let v_nested_s = PromiseNestSecondInner::call(v_swapped);
        let v_flat_o = PromiseFlattenOuterFirst::call(v_nested_s);
        let v_nested_f = PromiseNestFirstInner::call(v_flat_o);
        let v_swap_nest = PromiseSwapNested::call(v_nested_f);
        let v_flat_i = PromiseFlattenInnerFirst::call(v_swap_nest);
        let v_first = PromiseDropSecond::call(v_flat_i);
        let v_or_first = PromiseRelaxOrFirst::<Ge50>::call(v_first);
        let v_or_second = PromiseSwapOr::call(v_or_first);
        assert_eq!(v_or_second, 20_u8);

        let inner_gt0: Subset<Gt0, u8> = Subset::try_from_val(15_u8).expect("> 0");
        let n2: Subset<Lt50, Subset<Gt0, u8>> = Subset::try_from_val(inner_gt0).expect("< 50");
        let w2: Subset<Lt50, u8> = PromiseDropInner::call(n2);
        let w2_or = PromiseRelaxOrSecond::<Ge50>::call(w2);
        let s2: Subset<AndFork<Gt0, Lt50>, u8> = Subset::try_from_val(15_u8).expect("in (0, 50)");
        let second2: Subset<Lt50, u8> = PromiseDropFirst::call(s2);
        assert_eq!(w2_or, second2.into_inner());
    }

    #[test]
    fn try_from_try_prove_handle_converters_and_classify_work() {
        use crate::func::branch::IsOk;
        use crate::func::wire::single::Discard;

        type Gt0AndEven = AndFork<Gt0, IsEven>;

        fn assert_hrtb_classify_ref<T: ?Sized + HasView, P: 'static + PredOnView<T>>()
        where
            Not<P>: 'static,
            for<'a> ClassifyRef<P>:
                PureFunc<&'a T, Output = IfBranch<&'a Subset<P, T>, &'a Subset<Not<P>, T>>>,
        {
        }

        fn check_non_static_classify<'x>(items: &'x [&'x str]) {
            assert_hrtb_classify_ref::<[&'x str], IsNonEmpty>();
            match ClassifyRef::<IsNonEmpty>::call(items) {
                IfBranch::Then(ok_ref) => assert_eq!(ok_ref.as_inner().len(), items.len()),
                IfBranch::Else(empty_ref) => {
                    let _: &Subset<IsEmpty, [&'x str]> = empty_ref;
                    assert_eq!(empty_ref.as_inner(), <&[&str]>::default());
                }
            }
        }

        // 1. `TryFromVal` / `TryFromRef` strictly distinguish `Subset<P, &i32>` vs `&Subset<P, i32>`, and directly stack outer layers onto existing `Subset`s
        let raw = 12_i32;
        let sub_owned_ref: Subset<Gt0, &i32> = TryFromVal::<Gt0>::call(&raw).expect("12 > 0");
        assert_eq!(**AsInner::call(&sub_owned_ref), 12);

        let sub_borrowed: &Subset<Gt0, i32> = TryFromRef::<Gt0>::call(&raw).expect("12 > 0");
        let sub_outer_ref: &Subset<IsEven, Subset<Gt0, i32>> =
            TryFromRef::<IsEven>::call(sub_borrowed).expect("12 is even");
        assert_eq!(*AsBase::call(sub_outer_ref), 12);

        let sub_val: Subset<Gt0, i32> = TryFromVal::<Gt0>::call(12_i32).expect("12 > 0");
        let sub_outer_val: Subset<IsEven, Subset<Gt0, i32>> =
            TryFromVal::<IsEven>::call(sub_val).expect("12 is even");
        assert_eq!(IntoBase::call(sub_outer_val), 12);

        // 2. `TryProveVal` / `TryProveRef` + `AsSubset` / `IntoSubset` / `AsProof` / `IntoProof` / `AsInner` / `IntoInner` / `AsBase`
        let ok_proof: Proof<Gt0AndEven, i32, Val> =
            TryProveVal::<Gt0AndEven>::call(8_i32).expect("8 > 0 && even");
        assert_eq!(*AsInner::call(&ok_proof), 8);
        assert_eq!(*AsBase::call(&ok_proof), 8);
        assert_eq!(*AsSubset::call(&ok_proof).as_inner(), 8);
        let ok_sub: Subset<Gt0AndEven, i32> = IntoSubset::call(ok_proof);
        assert_eq!(IntoInner::call(ok_sub), 8);

        let err_val: CheckErr<OrFork<Le0, IsOdd>, i32, Val> =
            TryProveVal::<Gt0AndEven>::call(7_i32).expect_err("7 is odd");
        assert_eq!(*AsInner::call(&err_val), 7);
        assert_eq!(*AsBase::call(&err_val), 7);
        assert_eq!(*AsSubset::call(&err_val).as_inner(), 7);
        assert_eq!(*AsInner::call(AsProof::call(&err_val)), 7);
        let err_proof: Proof<OrFork<Le0, IsOdd>, i32, Val> = IntoProof::call(err_val);
        match err_proof.into_branch() {
            OrBranch::Second(gt0_and_odd) => {
                assert_eq!(IntoInner::call(gt0_and_odd), 7);
            }
            OrBranch::First(_) => panic!("expected Second(Gt0 && IsOdd)"),
        }

        // Exact proving and `IntoSubset` / `IntoInner` on `?Sized` shared references
        let err_str: CheckErr<IsEmpty, str, Ref<'_>> =
            TryProveRef::<IsNonEmpty>::call("").expect_err("empty str");
        let empty_sub_ref: &Subset<IsEmpty, str> = IntoSubset::call(err_str);
        assert_eq!(AsInner::call(empty_sub_ref), "");

        let ok_str: Proof<IsNonEmpty, str, Ref<'_>> =
            TryProveRef::<IsNonEmpty>::call("fy").expect("non-empty str");
        let raw_str_ref: &str = IntoInner::call(ok_str);
        assert_eq!(raw_str_ref, "fy");

        // 3. `ClassifyVal` / `ClassifyRef` lightweight classification (neutral `IfBranch`, including `?Sized`, partial interior mutability, and non-`'static` HRTB)
        let c_then: Subset<Gt0, i32> = ClassifyVal::<Gt0>::call(5_i32).into_then().expect("5 > 0");
        assert_eq!(IntoInner::call(c_then), 5);
        let c_else: Subset<Le0, i32> = ClassifyVal::<Gt0>::call(-3_i32)
            .into_else()
            .expect("-3 <= 0");
        assert_eq!(IntoInner::call(c_else), -3);

        let acc = Account {
            id: 0,
            cache: Cell::new(11),
        };
        let acc_else: &Subset<RawNot<IdNonZero>, Account> = ClassifyRef::<IdNonZero>::call(&acc)
            .into_else()
            .expect("id == 0");
        acc_else.as_inner().cache.set(22);
        assert_eq!(AsBase::call(acc_else).cache.get(), 22);

        let local = ["fy", "refine"];
        check_non_static_classify(&local);
        check_non_static_classify(&[]);

        // 4. `Proof` / `CheckErr` implement `PureDrop` / `PureClone`, allowing `TryFrom*` / `TryProve*` to chain directly into `IsOk` / `Discard`
        assert!(Then::<TryFromVal<Gt0>, IsOk>::call(5_i32));
        assert!(!Then::<TryFromVal<Gt0>, IsOk>::call(-1_i32));
        assert!(Then::<TryFromRef<IsNonEmpty>, IsOk>::call("fy"));
        assert!(!Then::<TryFromRef<IsNonEmpty>, IsOk>::call(""));
        let (): () = Then::<TryProveVal<Gt0>, Discard>::call(5_i32);
        let (): () = Then::<TryProveRef<IsNonEmpty>, Discard>::call("fy");
        let err_as_sub: Subset<Le0, i32> = Subset::<Gt0, i32>::try_from_val(-9_i32)
            .expect_err("-9 <= 0")
            .into();
        assert_eq!(*err_as_sub.as_inner(), -9);
    }

    #[test]
    fn and_then_and_held_promise_rewrite_ops_work() {
        use crate::func::branch::{AndThen, AndThenHeld};
        use crate::func::index::Index;

        type DepHeadGt0 = AndThen<IsNonEmpty, Then<Index<0>, Gt0>>;
        type HeldHeadGt0 = AndThenHeld<IsNonEmpty, Then<Index<0>, Gt0>>;
        type IndepThen = AndThen<Gt0, IsEven>;

        // Round-trip rewrites for dependent conjunction (including `?Sized` slices and `AndThenHeld`) by ref and by value
        let slice_ref: &Subset<DepHeadGt0, [i32]> =
            Subset::try_from_ref(&[9_i32, -2][..]).expect("head 9 > 0");
        let nested_ref: &Subset<Then<Index<0>, Gt0>, Subset<IsNonEmpty, [i32]>> =
            PromiseNestFirstInner::call(slice_ref);
        let back_ref: &Subset<DepHeadGt0, [i32]> = PromiseFlattenThenInnerFirst::call(nested_ref);
        let non_empty_ref: &Subset<IsNonEmpty, [i32]> = PromiseDropSecond::call(back_ref);
        assert_eq!(non_empty_ref.as_inner(), &[9, -2][..]);

        let held_ref: &Subset<HeldHeadGt0, [i32]> =
            Subset::try_from_ref(&[9_i32, -2][..]).expect("held ok");
        let held_nested: &Subset<Then<Index<0>, Gt0>, Subset<IsNonEmpty, [i32]>> =
            PromiseNestFirstInner::call(held_ref);
        assert_eq!(held_nested.as_base(), &[9, -2][..]);
        let held_to_then: &Subset<DepHeadGt0, [i32]> = PromiseToAndThen::call(held_ref);
        let held_dropped: &Subset<IsNonEmpty, [i32]> = PromiseDropSecond::call(held_ref);
        assert_eq!(held_to_then.as_inner(), held_dropped.as_inner());

        // Full by-value + by-ref rewrites for non-dependent `AndThen<Gt0, IsEven>`
        let indep_val: Subset<IndepThen, i32> = Subset::try_from_val(8_i32).expect("8 > 0 even");
        let nested_second: Subset<Gt0, Subset<IsEven, i32>> =
            PromiseNestSecondInner::call(indep_val);
        let flat_outer: Subset<AndThen<Gt0, IsEven>, i32> =
            PromiseFlattenThenOuterFirst::call(nested_second);
        let nested_first: Subset<IsEven, Subset<Gt0, i32>> =
            PromiseNestFirstInner::call(flat_outer);
        let flat_inner: Subset<AndThen<Gt0, IsEven>, i32> =
            PromiseFlattenThenInnerFirst::call(nested_first);
        let only_gt0: Subset<Gt0, i32> = PromiseDropSecond::call(flat_inner);
        assert_eq!(*only_gt0.as_inner(), 8);

        let held_val: Subset<AndThenHeld<Gt0, IsEven>, i32> =
            Subset::try_from_val(10_i32).expect("10 > 0 even");
        let back_val: Subset<AndThen<Gt0, IsEven>, i32> = PromiseToAndThen::call(held_val);
        let nested_r: &Subset<Gt0, Subset<IsEven, i32>> = PromiseNestSecondInner::call(&back_val);
        let flat_o_r: &Subset<AndThen<Gt0, IsEven>, i32> =
            PromiseFlattenThenOuterFirst::call(nested_r);
        assert_eq!(*flat_o_r.as_inner(), 10);
    }
}
