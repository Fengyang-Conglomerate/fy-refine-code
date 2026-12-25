//! Specialized leaf predicates, lightweight single-arm dual predicates, view projections, and functor helper operators for `Option` and `Result`.

use crate::Invariant;
use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::pred::{HasNot, Not, Pred};
use crate::pure::ty::{HasBase, IsBase, PureDrop};
use crate::pure::view::{HasView, OptionView, ResultView};

mod sealed {
    use crate::pure::view::{HasView, OptionView, ResultView};

    pub trait BaseOptViewSealed<RefSelf> {}
    impl<V: HasView> BaseOptViewSealed<&OptionView<V>> for OptionView<V> {}

    pub trait BaseResOkViewSealed<RefSelf> {}
    impl<V: HasView, E> BaseResOkViewSealed<&ResultView<V, E>> for ResultView<V, E> {}

    pub trait BaseResErrViewSealed<RefSelf> {}
    impl<V, E: HasView> BaseResErrViewSealed<&ResultView<V, E>> for ResultView<V, E> {}

    pub trait BaseResViewSealed<RefSelf> {}
    impl<V: HasView, E: HasView> BaseResViewSealed<&ResultView<V, E>> for ResultView<V, E> {}
}

/// Internally sealed `OptionView` base-view projection protocol: takes `&'a OptionView<V>` directly in the trait header to preserve implied outlives bounds,
/// allowing [`OptAsView`], [`IsSomeAnd`], [`IsNoneOr`], and exact checkers to work natively with `for<'a>` bounds on non-`'static` lifetimes.
pub trait BaseOptView<RefSelf>: sealed::BaseOptViewSealed<RefSelf> + IsBase {
    /// Canonical read-only view reference type for the `Some` arm (`&'a V::View`).
    type SomeRef;

    /// Extracts `Option<Self::SomeRef>` from a shared reference to the base view.
    #[must_use]
    fn some_view(input: RefSelf) -> Option<Self::SomeRef>;
}

impl<'a, V: HasView> BaseOptView<&'a OptionView<V>> for OptionView<V> {
    type SomeRef = &'a V::View;

    #[inline]
    fn some_view(input: &'a OptionView<V>) -> Option<&'a V::View> {
        input.as_view()
    }
}

/// Internally sealed `ResultView` `Ok`-arm base-view projection protocol (requires only `V: HasView`, allowing interior mutability in `E`).
pub trait BaseResOkView<RefSelf>: sealed::BaseResOkViewSealed<RefSelf> + IsBase {
    /// Canonical read-only view reference type for the `Ok` arm (`&'a V::View`).
    type OkRef;

    /// Extracts `Option<Self::OkRef>` from a shared reference to the base view.
    #[must_use]
    fn ok_view(input: RefSelf) -> Option<Self::OkRef>;
}

impl<'a, V: HasView, E> BaseResOkView<&'a ResultView<V, E>> for ResultView<V, E> {
    type OkRef = &'a V::View;

    #[inline]
    fn ok_view(input: &'a ResultView<V, E>) -> Option<&'a V::View> {
        input.ok_view()
    }
}

/// Internally sealed `ResultView` `Err`-arm base-view projection protocol (requires only `E: HasView`, allowing interior mutability in `V`).
pub trait BaseResErrView<RefSelf>: sealed::BaseResErrViewSealed<RefSelf> + IsBase {
    /// Canonical read-only view reference type for the `Err` arm (`&'a E::View`).
    type ErrRef;

    /// Extracts `Option<Self::ErrRef>` from a shared reference to the base view.
    #[must_use]
    fn err_view(input: RefSelf) -> Option<Self::ErrRef>;
}

impl<'a, V, E: HasView> BaseResErrView<&'a ResultView<V, E>> for ResultView<V, E> {
    type ErrRef = &'a E::View;

    #[inline]
    fn err_view(input: &'a ResultView<V, E>) -> Option<&'a E::View> {
        input.err_view()
    }
}

/// Internally sealed `ResultView` two-arm base-view projection protocol (used by [`ResAsView`]).
pub trait BaseResView<RefSelf>: sealed::BaseResViewSealed<RefSelf> + IsBase {
    /// Canonical read-only view reference type for the `Ok` arm (`&'a V::View`).
    type OkRef;
    /// Canonical read-only view reference type for the `Err` arm (`&'a E::View`).
    type ErrRef;

    /// Extracts `Result<Self::OkRef, Self::ErrRef>` from a shared reference to the base view.
    ///
    /// # Errors
    ///
    /// Returns `Err(e.view())` when the underlying result is `Err(e)`.
    fn as_view(input: RefSelf) -> Result<Self::OkRef, Self::ErrRef>;
}

impl<'a, V: HasView, E: HasView> BaseResView<&'a ResultView<V, E>> for ResultView<V, E> {
    type OkRef = &'a V::View;
    type ErrRef = &'a E::View;

    #[inline]
    fn as_view(input: &'a ResultView<V, E>) -> Result<&'a V::View, &'a E::View> {
        input.as_view()
    }
}

/// `Some` discriminant leaf predicate for `Option` (negation: [`IsNone`]):
/// supports both shared-reference penetration (allowing interior-mutable payloads like `Option<Cell<u8>>` without touching the payload) and by-value `Option<V>` (requires `V: PureDrop`, e.g., chained directly after [`TryIndex`](crate::func::index::TryIndex)).
#[derive(Debug)]
pub struct IsSome(());

/// `None` discriminant leaf predicate for `Option` (negation: [`IsSome`]).
#[derive(Debug)]
pub struct IsNone(());

/// `Ok` discriminant leaf predicate for `Result` (negation: [`IsErr`]):
/// supports both shared-reference penetration (allowing `Result<Cell<u8>, RefCell<bool>>`) and by-value `Result<V, E>` (requires `V: PureDrop, E: PureDrop`).
#[derive(Debug)]
pub struct IsOk(());

/// `Err` discriminant leaf predicate for `Result` (negation: [`IsOk`]).
#[derive(Debug)]
pub struct IsErr(());

// SAFETY: `IsSome` and `IsNone` share identical input domains on both by-value `Option<V>` and shared references `&T`, with strictly complementary outputs.
unsafe impl HasNot for IsSome {
    type Not = IsNone;
}
// SAFETY: Strict symmetric inverse of `IsSome`.
unsafe impl HasNot for IsNone {
    type Not = IsSome;
}
// SAFETY: `IsOk` and `IsErr` share identical input domains on both by-value `Result<V, E>` and shared references `&T`, with strictly complementary outputs.
unsafe impl HasNot for IsOk {
    type Not = IsErr;
}
// SAFETY: Strict symmetric inverse of `IsOk`.
unsafe impl HasNot for IsErr {
    type Not = IsOk;
}

macro_rules! impl_discriminant_dispatch {
    ($Op:ident, $BaseTy:ident < $($G:ident),+ >, $method:ident) => {
        // SAFETY: Reads only the enum discriminant of the transparent view wrapper without ever touching the payload; terminating, side-effect free, and consistent across layers.
        unsafe impl<'a, $($G),+> BaseFunc<$Op, &'a $BaseTy<$($G),+>> for $BaseTy<$($G),+> {
            type Output = bool;

            #[inline]
            fn call(input: &'a $BaseTy<$($G),+>) -> bool {
                input.$method()
            }
        }

        // SAFETY: Reduces to the base view via `HasView` and `HasBase`, then forwards to `BaseFunc`, automatically penetrating `&T` / `Box` / `Rc` / `Arc` / `Cow` and nested `Subset` layers.
        unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for $Op
        where
            T::View: HasBase,
            <T::View as HasBase>::Base:
                BaseFunc<$Op, &'a <T::View as HasBase>::Base, Output = bool>,
        {
            type Output = bool;

            #[inline]
            fn call(input: &'a T) -> bool {
                <<T::View as HasBase>::Base as BaseFunc<$Op, &'a <T::View as HasBase>::Base>>::call(
                    input.view().as_base(),
                )
            }
        }
    };
}

impl_discriminant_dispatch!(IsSome, OptionView<V>, is_some);
impl_discriminant_dispatch!(IsNone, OptionView<V>, is_none);
impl_discriminant_dispatch!(IsOk, ResultView<V, E>, is_ok);
impl_discriminant_dispatch!(IsErr, ResultView<V, E>, is_err);

// SAFETY: Reads only the discriminant and safely drops `Option<V>` before returning via `V: PureDrop`; terminating and side-effect free.
unsafe impl<V: PureDrop> PureFunc<Option<V>> for IsSome {
    type Output = bool;

    #[inline]
    fn call(input: Option<V>) -> bool {
        input.is_some()
    }
}

// SAFETY: Strictly complementary to `IsSome`.
unsafe impl<V: PureDrop> PureFunc<Option<V>> for IsNone {
    type Output = bool;

    #[inline]
    fn call(input: Option<V>) -> bool {
        input.is_none()
    }
}

// SAFETY: Reads only the discriminant and safely drops `Result<V, E>` before returning via `PureDrop`; terminating and side-effect free.
unsafe impl<V: PureDrop, E: PureDrop> PureFunc<Result<V, E>> for IsOk {
    type Output = bool;

    #[inline]
    fn call(input: Result<V, E>) -> bool {
        input.is_ok()
    }
}

// SAFETY: Strictly complementary to `IsOk`.
unsafe impl<V: PureDrop, E: PureDrop> PureFunc<Result<V, E>> for IsErr {
    type Output = bool;

    #[inline]
    fn call(input: Result<V, E>) -> bool {
        input.is_err()
    }
}

/// Single-arm conjunctive predicate for `Option`: `Some(v) => P(v)`, `None => false` (negation: [`IsNoneOr<Not<P>>`]).
///
/// Supports both:
/// - **By-value `Option<V>`** (e.g., `Then<TryIndex<2>, IsSomeAnd<Gt0>>`, requiring no `PureDrop`);
/// - **Shared-reference `&'a T` penetration** (e.g., `Subset<IsSomeAnd<Gt0>, Option<i32>>`, automatically projecting the payload to `&'a V::View` via `OptionView`).
pub struct IsSomeAnd<P>(Invariant<P>);

/// Single-arm disjunctive predicate for `Option`: `None => true`, `Some(v) => P(v)` (negation: [`IsSomeAnd<Not<P>>`]).
///
/// Supports both by-value `Option<V>` and shared-reference `&'a T` penetration.
pub struct IsNoneOr<P>(Invariant<P>);

/// Single-arm conjunctive `Ok` predicate for `Result`: `Ok(v) => P(v)`, `Err(_) => false` (negation: [`IsErrOr<Not<P>>`]).
///
/// On the shared-reference path, requires only `V: HasView`, allowing interior mutability in `E` (e.g., `Result<i32, RefCell<bool>>`);
/// on the by-value `Result<V, E>` path, requires only `E: PureDrop` for the unused error arm.
pub struct IsOkAnd<P>(Invariant<P>);

/// Single-arm `Err`-accepting predicate for `Result`: `Err(_) => true`, `Ok(v) => P(v)` (negation: [`IsOkAnd<Not<P>>`]).
///
/// Symmetric with [`IsOkAnd`]: shared-reference penetration requires only `V: HasView`, allowing interior mutability in `E`.
pub struct IsErrOr<P>(Invariant<P>);

/// Single-arm conjunctive `Err` predicate for `Result`: `Err(e) => Q(e)`, `Ok(_) => false` (negation: [`IsOkOr<Not<Q>>`]).
///
/// On the shared-reference path, requires only `E: HasView`, allowing interior mutability in `V` (e.g., `Result<RefCell<bool>, String>`);
/// on the by-value `Result<V, E>` path, requires only `V: PureDrop` for the unused value arm.
pub struct IsErrAnd<Q>(Invariant<Q>);

/// Single-arm `Ok`-accepting predicate for `Result`: `Ok(_) => true`, `Err(e) => Q(e)` (negation: [`IsErrAnd<Not<Q>>`]).
///
/// Symmetric with [`IsErrAnd`]: shared-reference penetration requires only `E: HasView`, allowing interior mutability in `V`.
pub struct IsOkOr<Q>(Invariant<Q>);

// SAFETY: `IsSomeAnd<P>` and `IsNoneOr<Not<P>>` share symmetric input domains, are complementary on `Some` via `P: HasNot`, and return `false`/`true` on `None`.
unsafe impl<P: HasNot> HasNot for IsSomeAnd<P> {
    type Not = IsNoneOr<Not<P>>;
}
// SAFETY: Strict symmetric inverse of `IsSomeAnd<P>`.
unsafe impl<P: HasNot> HasNot for IsNoneOr<P> {
    type Not = IsSomeAnd<Not<P>>;
}
// SAFETY: `IsOkAnd<P>` and `IsErrOr<Not<P>>` share symmetric input domains, are complementary on `Ok` via `P: HasNot`, and return `false`/`true` on `Err`.
unsafe impl<P: HasNot> HasNot for IsOkAnd<P> {
    type Not = IsErrOr<Not<P>>;
}
// SAFETY: Strict symmetric inverse of `IsOkAnd<P>`.
unsafe impl<P: HasNot> HasNot for IsErrOr<P> {
    type Not = IsOkAnd<Not<P>>;
}
// SAFETY: `IsErrAnd<Q>` and `IsOkOr<Not<Q>>` share symmetric input domains, are complementary on `Err` via `Q: HasNot`, and return `false`/`true` on `Ok`.
unsafe impl<Q: HasNot> HasNot for IsErrAnd<Q> {
    type Not = IsOkOr<Not<Q>>;
}
// SAFETY: Strict symmetric inverse of `IsErrAnd<Q>`.
unsafe impl<Q: HasNot> HasNot for IsOkOr<Q> {
    type Not = IsErrAnd<Not<Q>>;
}

// SAFETY: On by-value `Option<V>`, moves `v` into pure predicate `P` on `Some(v)`, and returns `false` with zero drops on `None`.
unsafe impl<V, P: Pred<V>> PureFunc<Option<V>> for IsSomeAnd<P> {
    type Output = bool;

    #[inline]
    fn call(input: Option<V>) -> bool {
        match input {
            Some(v) => P::call(v),
            None => false,
        }
    }
}

// SAFETY: On by-value `Option<V>`, moves `v` into pure predicate `P` on `Some(v)`, and returns `true` with zero drops on `None`.
unsafe impl<V, P: Pred<V>> PureFunc<Option<V>> for IsNoneOr<P> {
    type Output = bool;

    #[inline]
    fn call(input: Option<V>) -> bool {
        match input {
            Some(v) => P::call(v),
            None => true,
        }
    }
}

// SAFETY: Projects `OptionView` to `Option<&'a V::View>` via `BaseOptView` and evaluates `P`; natively supports non-`'static` lifetimes and nested `Subset` layers.
unsafe impl<'a, T: ?Sized + HasView, P> PureFunc<&'a T> for IsSomeAnd<P>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseOptView<&'a <T::View as HasBase>::Base>,
    P: Pred<<<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::SomeRef>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        match <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::some_view(
            input.view().as_base(),
        ) {
            Some(v) => P::call(v),
            None => false,
        }
    }
}

// SAFETY: Strictly complementary to the shared-reference penetration impl of `IsSomeAnd<P>`.
unsafe impl<'a, T: ?Sized + HasView, P> PureFunc<&'a T> for IsNoneOr<P>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseOptView<&'a <T::View as HasBase>::Base>,
    P: Pred<<<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::SomeRef>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        match <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::some_view(
            input.view().as_base(),
        ) {
            Some(v) => P::call(v),
            None => true,
        }
    }
}

// SAFETY: On by-value `Result<V, E>`, moves `v` into `P` on `Ok(v)`, and safely drops `e` via `E: PureDrop` returning `false` on `Err(e)`.
unsafe impl<V, E: PureDrop, P: Pred<V>> PureFunc<Result<V, E>> for IsOkAnd<P> {
    type Output = bool;

    #[inline]
    fn call(input: Result<V, E>) -> bool {
        match input {
            Ok(v) => P::call(v),
            Err(_) => false,
        }
    }
}

// SAFETY: Strictly complementary to `IsOkAnd<P>`.
unsafe impl<V, E: PureDrop, P: Pred<V>> PureFunc<Result<V, E>> for IsErrOr<P> {
    type Output = bool;

    #[inline]
    fn call(input: Result<V, E>) -> bool {
        match input {
            Ok(v) => P::call(v),
            Err(_) => true,
        }
    }
}

// SAFETY: Touches only the `Ok` payload view via `BaseResOkView`, allowing interior mutability in `Err`, and natively supporting non-`'static` lifetimes and nested `Subset` layers.
unsafe impl<'a, T: ?Sized + HasView, P> PureFunc<&'a T> for IsOkAnd<P>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResOkView<&'a <T::View as HasBase>::Base>,
    P: Pred<<<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::OkRef>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        match <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::ok_view(
            input.view().as_base(),
        ) {
            Some(v) => P::call(v),
            None => false,
        }
    }
}

// SAFETY: Strictly complementary to the shared-reference penetration impl of `IsOkAnd<P>`.
unsafe impl<'a, T: ?Sized + HasView, P> PureFunc<&'a T> for IsErrOr<P>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResOkView<&'a <T::View as HasBase>::Base>,
    P: Pred<<<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::OkRef>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        match <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::ok_view(
            input.view().as_base(),
        ) {
            Some(v) => P::call(v),
            None => true,
        }
    }
}

// SAFETY: On by-value `Result<V, E>`, moves `e` into `Q` on `Err(e)`, and safely drops `v` via `V: PureDrop` returning `false` on `Ok(v)`.
unsafe impl<V: PureDrop, E, Q: Pred<E>> PureFunc<Result<V, E>> for IsErrAnd<Q> {
    type Output = bool;

    #[inline]
    fn call(input: Result<V, E>) -> bool {
        match input {
            Err(e) => Q::call(e),
            Ok(_) => false,
        }
    }
}

// SAFETY: Strictly complementary to `IsErrAnd<Q>`.
unsafe impl<V: PureDrop, E, Q: Pred<E>> PureFunc<Result<V, E>> for IsOkOr<Q> {
    type Output = bool;

    #[inline]
    fn call(input: Result<V, E>) -> bool {
        match input {
            Err(e) => Q::call(e),
            Ok(_) => true,
        }
    }
}

// SAFETY: Touches only the `Err` payload view via `BaseResErrView`, allowing interior mutability in `Ok`, and natively supporting non-`'static` lifetimes and nested `Subset` layers.
unsafe impl<'a, T: ?Sized + HasView, Q> PureFunc<&'a T> for IsErrAnd<Q>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResErrView<&'a <T::View as HasBase>::Base>,
    Q: Pred<<<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::ErrRef>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        match <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::err_view(
            input.view().as_base(),
        ) {
            Some(e) => Q::call(e),
            None => false,
        }
    }
}

// SAFETY: Strictly complementary to the shared-reference penetration impl of `IsErrAnd<Q>`.
unsafe impl<'a, T: ?Sized + HasView, Q> PureFunc<&'a T> for IsOkOr<Q>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResErrView<&'a <T::View as HasBase>::Base>,
    Q: Pred<<<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::ErrRef>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        match <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::err_view(
            input.view().as_base(),
        ) {
            Some(e) => Q::call(e),
            None => true,
        }
    }
}

/// Pure function projecting `&'a Option<V>` / `&'a OptionView<V>` / `&'a Subset<..., Option<V>>` to `Option<&'a V::View>`.
#[derive(Debug)]
pub struct OptAsView(());

// SAFETY: Projects to `Option<&'a V::View>` via `BaseOptView::some_view`, respecting the view firewall and natively supporting non-`'static` lifetimes.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for OptAsView
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseOptView<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<
        <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::SomeRef,
    >;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseOptView<&'a <T::View as HasBase>::Base>>::some_view(
            input.view().as_base(),
        )
    }
}

/// Pure function projecting `&'a Result<V, E>` / `&'a ResultView<V, E>` to `Result<&'a V::View, &'a E::View>`.
#[derive(Debug)]
pub struct ResAsView(());

// SAFETY: Projects both arms' payloads to pure observation view references via `BaseResView::as_view`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for ResAsView
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResView<&'a <T::View as HasBase>::Base>,
{
    type Output = Result<
        <<T::View as HasBase>::Base as BaseResView<&'a <T::View as HasBase>::Base>>::OkRef,
        <<T::View as HasBase>::Base as BaseResView<&'a <T::View as HasBase>::Base>>::ErrRef,
    >;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseResView<&'a <T::View as HasBase>::Base>>::as_view(
            input.view().as_base(),
        )
    }
}

/// View projection extracting only the `Ok` arm of `&'a Result<V, E>`: `&'a T -> Option<&'a V::View>` (allows interior mutability in `E`).
#[derive(Debug)]
pub struct ResOkView(());

// SAFETY: Observes only the `Ok` payload view via `BaseResOkView::ok_view`, never touching `Err`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for ResOkView
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResOkView<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<
        <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::OkRef,
    >;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseResOkView<&'a <T::View as HasBase>::Base>>::ok_view(
            input.view().as_base(),
        )
    }
}

/// View projection extracting only the `Err` arm of `&'a Result<V, E>`: `&'a T -> Option<&'a E::View>` (allows interior mutability in `V`).
#[derive(Debug)]
pub struct ResErrView(());

// SAFETY: Observes only the `Err` payload view via `BaseResErrView::err_view`, never touching `Ok`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for ResErrView
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseResErrView<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<
        <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::ErrRef,
    >;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseResErrView<&'a <T::View as HasBase>::Base>>::err_view(
            input.view().as_base(),
        )
    }
}

/// Pure `Option` payload mapping operator: `Option<A> -> Option<F::Output>` (no extra `PureDrop` requirement).
pub struct MapOpt<F>(Invariant<F>);

// SAFETY: `F: PureFunc<A>` transforms the payload only on `Some(a)`, returning `None` unchanged.
unsafe impl<A, F: PureFunc<A>> PureFunc<Option<A>> for MapOpt<F> {
    type Output = Option<F::Output>;

    #[inline]
    fn call(input: Option<A>) -> Option<F::Output> {
        input.map(F::call)
    }
}

/// Pure two-arm `Result` mapping operator: `Result<A, E> -> Result<F::Output, G::Output>` (no extra `PureDrop` requirement).
pub struct MapRes<F, G>(Invariant<(F, G)>);

// SAFETY: `F: PureFunc<A>` and `G: PureFunc<E>` transform their respective arm payloads with no extra side effects.
unsafe impl<A, E, F: PureFunc<A>, G: PureFunc<E>> PureFunc<Result<A, E>> for MapRes<F, G> {
    type Output = Result<F::Output, G::Output>;

    #[inline]
    fn call(input: Result<A, E>) -> Result<F::Output, G::Output> {
        match input {
            Ok(v) => Ok(F::call(v)),
            Err(e) => Err(G::call(e)),
        }
    }
}

/// Two-`Option` zipping operator: `(Option<A>, Option<B>) -> Option<(A, B)>` (safely drops the other `PureDrop` value when one side is `None`).
#[derive(Debug)]
pub struct ZipOpt(());

// SAFETY: Pairs both payloads when both are `Some`; when one side is `None`, dropping the other is terminating and side-effect free by `A: PureDrop, B: PureDrop`.
unsafe impl<A: PureDrop, B: PureDrop> PureFunc<(Option<A>, Option<B>)> for ZipOpt {
    type Output = Option<(A, B)>;

    #[inline]
    fn call((left, right): (Option<A>, Option<B>)) -> Option<(A, B)> {
        left.zip(right)
    }
}

/// Left-biased short-circuiting two-`Result` zipping operator: `(Result<A, E>, Result<B, E>) -> Result<(A, B), E>` (requires `A, B, E: PureDrop`).
#[derive(Debug)]
pub struct ZipRes(());

// SAFETY: Pairs both payloads when both are `Ok`; when either side is `Err`, returns the left-biased error and safely drops the other side via `PureDrop`.
unsafe impl<A: PureDrop, B: PureDrop, E: PureDrop> PureFunc<(Result<A, E>, Result<B, E>)>
    for ZipRes
{
    type Output = Result<(A, B), E>;

    #[inline]
    fn call((left, right): (Result<A, E>, Result<B, E>)) -> Result<(A, B), E> {
        match (left, right) {
            (Ok(a), Ok(b)) => Ok((a, b)),
            (Err(e), _) | (_, Err(e)) => Err(e),
        }
    }
}

impl_op_debug!(
    IsSomeAnd<P>,
    IsNoneOr<P>,
    IsOkAnd<P>,
    IsErrOr<P>,
    IsErrAnd<Q>,
    IsOkOr<Q>,
    MapOpt<F>,
    MapRes<F, G>,
);
