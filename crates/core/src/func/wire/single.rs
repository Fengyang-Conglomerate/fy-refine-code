//! Single-slot (1-ary) control and borrow-conversion operators: provides basic dataflow glue primitives that treat the input as an indivisible unit.
//!
//! # Operator Overview
//!
//! - [`Id`]: identity pass-through `x -> x`;
//! - [`Then<F, G>`]: sequential composition `x -> G(F(x))`;
//! - [`Discard`]: safely drops the input `x -> ()` (constrains the input to [`PureDrop`] on demand);
//! - [`Always<C>`]: constant-lifting alias `Then<Discard, C>` that drops the input and evaluates a nullary operator `C` (`() -> Output`);
//! - [`Absurd<Output>`]: unreachable empty-type elimination (covers [`Infallible`] and `&Infallible`);
//! - [`Dup`]: faithful duplication into a pair `x -> (x.clone(), x)` (constrains the input to [`PureClone`] on demand);
//! - [`Cloned`]: faithful cloning from shared reference to owned value `&T -> T` (constrains `T: PureClone` on demand);
//! - [`ByRef<F>`]: receives an owned input `x`, evaluates `F(&x)` on a temporary stack borrow, and drops `x` (constrains the input to [`PureDrop`] on demand);
//! - [`AsView`]: projects along the pure observation view axis to the idempotent canonical read-only view `&T -> &T::View` (requires `T: ?Sized + HasView`).
//!
//! # Logical Negation Pushdown
//!
//! When [`Then<F, P>`] or [`ByRef<P>`] ends with a boolean predicate `P` implementing [`HasNot`], logical negation [`Not`](crate::pure::pred::Not)
//! pushes directly past the leading transform onto `P` (`Not<Then<F, P>>` simplifies to `Then<F, Not<P>>`, and `Not<ByRef<P>>` simplifies to `ByRef<Not<P>>`);
//! consequently, `Not<Always<P>>` folds automatically at compile time to `Always<Not<P>>`.

use core::convert::Infallible;
use core::fmt;

use crate::Invariant;
use crate::pure::func::PureFunc;
use crate::pure::pred::HasNot;
use crate::pure::ty::{PureClone, PureDrop};
use crate::pure::view::HasView;

/// Identity pure function operator: returns the input unchanged (`x -> x`).
#[derive(Debug)]
pub struct Id(());

// SAFETY: Returns the input unchanged; terminates without panicking, side effects, or drops, and preserves input state completely.
unsafe impl<I> PureFunc<I> for Id {
    type Output = I;

    #[inline]
    fn call(input: I) -> I {
        input
    }
}

/// Sequential composition pure function operator: applies `F` to the input, then passes the intermediate result to `G` (`x -> G(F(x))`).
///
/// When `G` is a predicate implementing [`HasNot`], `Not<Then<F, G>>` automatically simplifies to `Then<F, Not<G>>`.
/// Whenever an uncertified interior-mutable wrapper appears in the middle of a pipeline, the type checker statically rejects composition:
///
/// ```compile_fail,E0277
/// use core::cell::RefCell;
/// use fy_refine_core::func::wire::single::Then;
/// use fy_refine_core::pure::func::PureFunc;
/// use fy_refine_core::pure::pred::{AutoNot, Pred};
///
/// struct Fst;
/// unsafe impl<'a, A, B> PureFunc<&'a (A, B)> for Fst {
///     type Output = &'a A;
///     fn call(p: &'a (A, B)) -> &'a A { &p.0 }
/// }
///
/// struct Eq0;
/// impl AutoNot for Eq0 {}
/// unsafe impl<'a> PureFunc<&'a u8> for Eq0 { type Output = bool; fn call(x: &'a u8) -> bool { *x == 0 } }
///
/// fn require_ref_pred<P: for<'a> Pred<&'a T>, T: ?Sized>() {}
///
/// // Field 0 is wrapped in RefCell<u8>, so Fst yields &RefCell<u8>, which cannot feed Eq0 (expecting &u8), statically blocking interior mutability leakage.
/// require_ref_pred::<Then<Fst, Eq0>, (RefCell<u8>, bool)>();
/// ```
pub struct Then<F, G>(Invariant<(F, G)>);

impl<F, G> fmt::Debug for Then<F, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Then")
    }
}

// SAFETY: Both `F` and `G` satisfy the full `PureFunc` contract; sequential evaluation terminates, has no external side effects, and reads no non-exclusive mutable or transient state.
unsafe impl<I, F, G> PureFunc<I> for Then<F, G>
where
    F: PureFunc<I>,
    G: PureFunc<F::Output>,
{
    type Output = G::Output;

    #[inline]
    fn call(input: I) -> Self::Output {
        G::call(F::call(input))
    }
}

// SAFETY:
// 1. Domain symmetry: `Then<F, P>: Pred<I>` iff `F: PureFunc<I>` and `P: Pred<F::Output>`;
//    by `P: HasNot`, `P: Pred<F::Output>` and `P::Not: Pred<F::Output>` hold simultaneously.
// 2. Truth complementarity: the same input yields a deterministic intermediate `y = F::call(x)`, and `P: HasNot` guarantees `P::Not::call(y) == !P::call(y)`.
unsafe impl<F, P: HasNot> HasNot for Then<F, P> {
    type Not = Then<F, P::Not>;
}

/// Input-discarding pure function operator: drops an owned input and returns `()` (`x -> ()`, requires `I: PureDrop`).
#[derive(Debug)]
pub struct Discard(());

// SAFETY: `I: PureDrop` guarantees dropping `_input` terminates without panicking or observable side effects; the return value is always `()`.
unsafe impl<I: PureDrop> PureFunc<I> for Discard {
    type Output = ();

    #[inline]
    fn call(_input: I) {}
}

/// Constant-lifting combinator alias: safely discards the input and evaluates a nullary constant operator `C` (`x -> C(())`).
///
/// Because it expands to `Then<Discard, C>`, whenever `C` is a nullary boolean operator implementing [`HasNot`], `Not<Always<C>>` automatically folds to `Always<Not<C>>`.
pub type Always<C> = Then<Discard, C>;

/// Empty-type elimination pure function operator: maps uninhabited [`Infallible`] (or `&Infallible`) to any target type `Output`.
pub struct Absurd<Output>(Invariant<Output>);

impl<Output> fmt::Debug for Absurd<Output> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Absurd")
    }
}

// SAFETY: `Infallible` is uninhabited and unreachable at runtime, vacuously satisfying all `PureFunc` safety contracts.
unsafe impl<Output> PureFunc<Infallible> for Absurd<Output> {
    type Output = Output;

    #[inline]
    fn call(input: Infallible) -> Output {
        match input {}
    }
}

// SAFETY: `&Infallible` points to an uninhabited type and is unreachable at runtime, vacuously satisfying all `PureFunc` safety contracts.
unsafe impl<Output> PureFunc<&Infallible> for Absurd<Output> {
    type Output = Output;

    #[inline]
    fn call(input: &Infallible) -> Output {
        match *input {}
    }
}

/// Duplication pure function operator: faithfully clones a single input into a pair via [`PureClone`] (`x -> (x.clone(), x)`).
#[derive(Debug)]
pub struct Dup(());

// SAFETY: `I: PureClone` guarantees `Clone::clone` terminates without external side effects and yields a copy indistinguishable under all valid `PureFunc`s.
unsafe impl<I: PureClone> PureFunc<I> for Dup {
    type Output = (I, I);

    #[inline]
    fn call(input: I) -> (I, I) {
        let cloned = input.clone();
        (cloned, input)
    }
}

/// Reference-cloning pure function operator: faithfully clones a shared reference to an **idempotent self-view pure value** into an owned value (`&T -> T`, requires `T: PureClone + HasView<View = T>`).
///
/// The additional `HasView<View = T>` bound ensures at the type level that `T` contains no `opaque` interior-mutable slots masked by the view firewall,
/// statically rejecting `Cloned` on shared references to raw `Cell` / `OnceCell` / `OnceLock` or structs with interior-mutable caches:
///
/// ```compile_fail,E0277
/// use core::cell::Cell;
/// use fy_refine_core::func::wire::single::Cloned;
/// use fy_refine_core::pure::func::PureFunc;
///
/// fn reject_cell_cloned(c: &Cell<u8>) -> Cell<u8> {
///     Cloned::call(c)
/// }
/// ```
#[derive(Debug)]
pub struct Cloned(());

// SAFETY: `T: PureClone + HasView<View = T>` guarantees `T` itself is a canonical pure view free of interior mutability and transient state,
// so `Clone::clone` terminates without side effects, reads no `UnsafeCell`, and matches the original strictly.
unsafe impl<T: PureClone + HasView<View = T>> PureFunc<&T> for Cloned {
    type Output = T;

    #[inline]
    fn call(input: &T) -> T {
        input.clone()
    }
}

/// Owned-to-temporary-borrow evaluation operator: takes `I` by value, calls inner function `F` with a temporary stack borrow `&I`, and safely drops `I` before returning (`x -> F(&x)`).
///
/// Commonly used to chain a producer returning an owned intermediate value into a downstream predicate expecting a shared reference (e.g., `Then<Len, ByRef<Ne0>>`).
/// When `F` is a predicate implementing [`HasNot`], `Not<ByRef<F>>` automatically simplifies to `ByRef<Not<F>>`.
pub struct ByRef<F>(Invariant<F>);

impl<F> fmt::Debug for ByRef<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ByRef")
    }
}

// SAFETY: `input` is an exclusive local value on the current stack frame; calling pure `F` on `&input` terminates deterministically,
// and dropping `input` afterward is terminating, panic-free, and side-effect free by `I: PureDrop`.
unsafe impl<I, Out, F> PureFunc<I> for ByRef<F>
where
    I: PureDrop,
    F: for<'a> PureFunc<&'a I, Output = Out>,
{
    type Output = Out;

    #[inline]
    fn call(input: I) -> Out {
        F::call(&input)
    }
}

// SAFETY:
// 1. Domain symmetry: `ByRef<P>: Pred<I>` iff `I: PureDrop` and `P: for<'a> Pred<&'a I>`;
//    by `P: HasNot`, `P: Pred<&'a I>` and `P::Not: Pred<&'a I>` hold simultaneously for all `'a`.
// 2. Truth complementarity: on the same local borrow `&input`, `P::Not::call(&input) == !P::call(&input)`.
unsafe impl<P: HasNot> HasNot for ByRef<P> {
    type Not = ByRef<P::Not>;
}

/// Canonical pure observation view projection operator: `(&'a T) -> &'a T::View` (requires `T: ?Sized + HasView`).
#[derive(Debug)]
pub struct AsView(());

// SAFETY: `HasView::view` always terminates without side effects, projecting only the idempotent canonical read-only observation view.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for AsView {
    type Output = &'a T::View;

    #[inline]
    fn call(input: &'a T) -> &'a T::View {
        input.view()
    }
}

#[cfg(test)]
mod tests {
    use core::any::TypeId;
    use core::cell::RefCell;
    use core::convert::Infallible;

    use crate::pure::func::PureFunc;
    use crate::pure::pred::{AutoNot, HasNot, Not, Pred, RawNot};
    use crate::pure::ty::{PureClone, PureDrop};

    use super::{Absurd, Always, ByRef, Cloned, Discard, Dup, Id, Then};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct ByteVal(u8);
    // SAFETY: Test-local scalar wrapper has no interior mutability and is its own idempotent canonical observation view.
    unsafe impl crate::pure::view::HasView for ByteVal {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Test-local scalar wrapper has no drop side effects.
    unsafe impl PureDrop for ByteVal {}
    // SAFETY: Test-local scalar wrapper clones identically by bits.
    unsafe impl PureClone for ByteVal {}

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct LenVal(usize);
    // SAFETY: Test-local scalar wrapper has no drop side effects.
    unsafe impl PureDrop for LenVal {}

    struct Fst;
    // SAFETY: Projects only a shared reference to field 0 of the pair; terminating and never touches field 1.
    unsafe impl<'a, A, B> PureFunc<&'a (A, B)> for Fst {
        type Output = &'a A;

        fn call(pair: &'a (A, B)) -> &'a A {
            &pair.0
        }
    }

    struct SliceLen;
    // SAFETY: Slice fat-pointer length is immutable without `&mut` and does not inspect elements.
    unsafe impl<'a, T> PureFunc<&'a [T]> for SliceLen {
        type Output = LenVal;

        fn call(slice: &'a [T]) -> LenVal {
            LenVal(slice.len())
        }
    }

    struct ConstTrue;
    struct ConstFalse;
    // SAFETY: Always returns `true`.
    unsafe impl PureFunc<()> for ConstTrue {
        type Output = bool;
        fn call((): ()) -> bool {
            true
        }
    }
    // SAFETY: Always returns `false`.
    unsafe impl PureFunc<()> for ConstFalse {
        type Output = bool;
        fn call((): ()) -> bool {
            false
        }
    }
    // SAFETY: Both are defined only on `()`, returning constant `true` and `false` respectively.
    unsafe impl HasNot for ConstTrue {
        type Not = ConstFalse;
    }
    // SAFETY: Strict inverse of `ConstTrue`.
    unsafe impl HasNot for ConstFalse {
        type Not = ConstTrue;
    }

    struct Eq0;
    struct Ne0;

    // SAFETY: `Eq0` and `Ne0` are defined in pairs on the same test scalar types with strictly complementary truth values.
    unsafe impl HasNot for Eq0 {
        type Not = Ne0;
    }
    // SAFETY: Strict inverse of `Eq0`.
    unsafe impl HasNot for Ne0 {
        type Not = Eq0;
    }

    // SAFETY: Scalar zero check.
    unsafe impl<'a> PureFunc<&'a ByteVal> for Eq0 {
        type Output = bool;
        fn call(x: &'a ByteVal) -> bool {
            x.0 == 0
        }
    }
    // SAFETY: Scalar non-zero check.
    unsafe impl<'a> PureFunc<&'a ByteVal> for Ne0 {
        type Output = bool;
        fn call(x: &'a ByteVal) -> bool {
            x.0 != 0
        }
    }
    // SAFETY: Length zero check.
    unsafe impl<'a> PureFunc<&'a LenVal> for Eq0 {
        type Output = bool;
        fn call(x: &'a LenVal) -> bool {
            x.0 == 0
        }
    }
    // SAFETY: Length non-zero check.
    unsafe impl<'a> PureFunc<&'a LenVal> for Ne0 {
        type Output = bool;
        fn call(x: &'a LenVal) -> bool {
            x.0 != 0
        }
    }

    struct Eq42;
    impl AutoNot for Eq42 {}
    // SAFETY: Deterministic pure comparison.
    unsafe impl<'a> PureFunc<&'a ByteVal> for Eq42 {
        type Output = bool;

        fn call(x: &'a ByteVal) -> bool {
            x.0 == 42
        }
    }

    const fn assert_ref_pred<P, T: ?Sized>()
    where
        P: HasNot + for<'a> Pred<&'a T>,
        Not<P>: for<'a> Pred<&'a T>,
    {
    }
    const fn assert_pure_func<F: PureFunc<In, Output = Out>, In, Out>() {}
    const fn assert_same_type<A, B>()
    where
        A: IntoType<Is = B>,
    {
    }
    trait IntoType {
        type Is;
    }
    impl<T> IntoType for T {
        type Is = T;
    }

    #[test]
    fn pipeline_pred_negation_pushdown_and_partial_interior_mutability() {
        type FirstIsZero = Then<Fst, Eq0>;
        type SliceNonEmpty = Then<SliceLen, ByRef<Ne0>>;

        assert_ref_pred::<FirstIsZero, (ByteVal, RefCell<bool>)>();
        assert_same_type::<Not<FirstIsZero>, Then<Fst, Ne0>>();
        assert_same_type::<Not<Not<FirstIsZero>>, FirstIsZero>();
        assert_eq!(
            TypeId::of::<Not<FirstIsZero>>(),
            TypeId::of::<Then<Fst, Ne0>>()
        );

        let pair = (ByteVal(0), RefCell::new(false));
        assert!(FirstIsZero::call(&pair));
        assert!(!<Not<FirstIsZero>>::call(&pair));
        *pair.1.borrow_mut() = true;
        assert!(FirstIsZero::call(&pair));

        assert_ref_pred::<SliceNonEmpty, [RefCell<u8>]>();
        assert_same_type::<Not<SliceNonEmpty>, Then<SliceLen, ByRef<Eq0>>>();
        assert_same_type::<Not<Not<SliceNonEmpty>>, SliceNonEmpty>();

        let cells = [RefCell::new(1_u8), RefCell::new(2_u8)];
        assert!(SliceNonEmpty::call(cells.as_slice()));
        assert!(!<Not<SliceNonEmpty>>::call(cells.as_slice()));
        *cells[0].borrow_mut() = 99;
        assert!(SliceNonEmpty::call(cells.as_slice()));
    }

    #[test]
    fn single_wiring_primitives_work() {
        type FirstIs42 = Then<Id, Then<Fst, Eq42>>;
        type AlwaysTrueOnByte = Always<ConstTrue>;

        assert_ref_pred::<FirstIs42, (ByteVal, RefCell<bool>)>();
        assert_same_type::<Not<FirstIs42>, Then<Id, Then<Fst, RawNot<Eq42>>>>();
        assert_same_type::<Not<Not<FirstIs42>>, FirstIs42>();

        assert_same_type::<Not<AlwaysTrueOnByte>, Always<ConstFalse>>();
        assert!(AlwaysTrueOnByte::call(ByteVal(7)));
        assert!(!<Not<AlwaysTrueOnByte>>::call(ByteVal(7)));
        let (): () = Discard::call(LenVal(9));

        assert_eq!(Dup::call(ByteVal(5)), (ByteVal(5), ByteVal(5)));
        assert_eq!(Cloned::call(&ByteVal(8)), ByteVal(8));
        assert_pure_func::<Absurd<u64>, Infallible, u64>();
        assert_pure_func::<Absurd<u64>, &Infallible, u64>();

        let hit = (ByteVal(42), RefCell::new(true));
        let miss = (ByteVal(7), RefCell::new(true));
        assert!(FirstIs42::call(&hit));
        assert!(!<Not<FirstIs42>>::call(&hit));
        assert!(!FirstIs42::call(&miss));
        assert!(<Not<FirstIs42>>::call(&miss));
    }
}
