//! Binary pair structural rearrangement, parallel mapping, and partial-borrow combinators: provides point-free dataflow primitives for binary product types `(A, B)` (general positional projection [`Proj`] lives in [`crate::func::proj`]).
//!
//! # Operator Categories
//!
//! 1. **Symmetric monoidal structural isomorphisms ([`Swap`], [`UnitLeft`], [`UnitRight`], [`AssocLeft`], [`AssocRight`])**:
//!    - Only rearrange ownership positions, imposing zero purity preconditions on element types.
//! 2. **Parallel mapping and fork pipelines ([`MapPair`] and combinator aliases [`MapLeft`], [`MapRight`], [`Fork`], [`SplitPairRef`], [`PipeLeft`], [`PipeRight`])**.
//! 3. **Single-side partial borrows on pairs ([`WithLeftRef`], [`WithRightRef`], [`BorrowLeft`], [`BorrowRight`])**.

use crate::Invariant;
use crate::func::proj::Proj;
use crate::func::wire::single::{Dup, Id, Then};
use crate::pure::func::PureFunc;
use crate::pure::pred::HasNot;
use crate::pure::ty::PureDrop;

/// Binary pair swap operator: `((a, b): (A, B)) -> (b, a)`.
#[derive(Debug)]
pub struct Swap(());

// SAFETY: Only swaps ownership positions of the two components without dropping or reading state; terminating and side-effect free.
unsafe impl<A, B> PureFunc<(A, B)> for Swap {
    type Output = (B, A);

    #[inline]
    fn call((left, right): (A, B)) -> (B, A) {
        (right, left)
    }
}

/// Left unit introduction operator: `a -> ((), a)`.
#[derive(Debug)]
pub struct UnitLeft(());

// SAFETY: Only pairs the input with the zero-sized unit value `()` without dropping; terminating and side-effect free.
unsafe impl<A> PureFunc<A> for UnitLeft {
    type Output = ((), A);

    #[inline]
    fn call(input: A) -> ((), A) {
        ((), input)
    }
}

/// Right unit introduction operator: `a -> (a, ())`.
#[derive(Debug)]
pub struct UnitRight(());

// SAFETY: Only pairs the input with the zero-sized unit value `()` without dropping; terminating and side-effect free.
unsafe impl<A> PureFunc<A> for UnitRight {
    type Output = (A, ());

    #[inline]
    fn call(input: A) -> (A, ()) {
        (input, ())
    }
}

/// Nested pair left-associativity operator (product associativity): `((a, (b, c)): (A, (B, C))) -> ((a, b), c)`.
#[derive(Debug)]
pub struct AssocLeft(());

// SAFETY: Only reassociates nested pair structure without dropping or inspecting inner state; terminating and side-effect free.
unsafe impl<A, B, C> PureFunc<(A, (B, C))> for AssocLeft {
    type Output = ((A, B), C);

    #[inline]
    fn call((a, (b, c)): (A, (B, C))) -> ((A, B), C) {
        ((a, b), c)
    }
}

/// Nested pair right-associativity operator (product associativity): `(((a, b), c): ((A, B), C)) -> (a, (b, c))`.
#[derive(Debug)]
pub struct AssocRight(());

// SAFETY: Only reassociates nested pair structure without dropping or inspecting inner state; terminating and side-effect free.
unsafe impl<A, B, C> PureFunc<((A, B), C)> for AssocRight {
    type Output = (A, (B, C));

    #[inline]
    fn call(((a, b), c): ((A, B), C)) -> (A, (B, C)) {
        (a, (b, c))
    }
}

/// Binary pair parallel mapping operator: `((a, b): (A, B)) -> (F(a), G(b))`.
pub struct MapPair<F, G>(Invariant<(F, G)>);

// SAFETY: Both `F: PureFunc<A>` and `G: PureFunc<B>` satisfy the pure-function contract; sequentially evaluating and recombining preserves all purity properties.
unsafe impl<A, B, F: PureFunc<A>, G: PureFunc<B>> PureFunc<(A, B)> for MapPair<F, G> {
    type Output = (F::Output, G::Output);

    #[inline]
    fn call((left, right): (A, B)) -> Self::Output {
        (F::call(left), G::call(right))
    }
}

/// Operator that temporarily borrows the left component for evaluation and then drops it: `((a, b): (A, B)) -> F((&a, b))` (requires `A: PureDrop`).
///
/// When `F` is a predicate implementing [`HasNot`], `Not<WithLeftRef<F>>` simplifies directly to `WithLeftRef<Not<F>>`.
pub struct WithLeftRef<F>(Invariant<F>);

// SAFETY: `F` is pure on `(&'a A, B)` for any local borrow lifetime `'a`; dropping `left: A` after evaluation is terminating and side-effect free by `A: PureDrop`.
unsafe impl<A: PureDrop, B, Out, F> PureFunc<(A, B)> for WithLeftRef<F>
where
    F: for<'a> PureFunc<(&'a A, B), Output = Out>,
{
    type Output = Out;

    #[inline]
    fn call((left, right): (A, B)) -> Out {
        F::call((&left, right))
    }
}

// SAFETY: Domain constraints `A: PureDrop` and `for<'a> P: Pred<(&'a A, B)>` remain symmetric under `P: HasNot`, with complementary truth values on `(&left, right)`.
unsafe impl<P: HasNot> HasNot for WithLeftRef<P> {
    type Not = WithLeftRef<P::Not>;
}

/// Operator that temporarily borrows the right component for evaluation and then drops it: `((a, b): (A, B)) -> F((a, &b))` (requires `B: PureDrop`).
///
/// When `F` is a predicate implementing [`HasNot`], `Not<WithRightRef<F>>` simplifies directly to `WithRightRef<Not<F>>`.
pub struct WithRightRef<F>(Invariant<F>);

// SAFETY: `F` is pure on `(A, &'b B)` for any local borrow lifetime `'b`; dropping `right: B` after evaluation is terminating and side-effect free by `B: PureDrop`.
unsafe impl<A, B: PureDrop, Out, F> PureFunc<(A, B)> for WithRightRef<F>
where
    F: for<'b> PureFunc<(A, &'b B), Output = Out>,
{
    type Output = Out;

    #[inline]
    fn call((left, right): (A, B)) -> Out {
        F::call((left, &right))
    }
}

// SAFETY: Domain constraints `B: PureDrop` and `for<'b> P: Pred<(A, &'b B)>` remain symmetric under `P: HasNot`, with complementary truth values on `(left, &right)`.
unsafe impl<P: HasNot> HasNot for WithRightRef<P> {
    type Not = WithRightRef<P::Not>;
}

/// Operator that temporarily borrows the left component for observation while retaining ownership: `((a, b): (A, B)) -> (a, F((&a, b)))`.
pub struct BorrowLeft<F>(Invariant<F>);

// SAFETY: `F` evaluates deterministically on `(&left, right)` and releases its borrow before returning; `left` is moved to output without being dropped here (no `A: PureDrop` needed).
unsafe impl<A, B, Out, F> PureFunc<(A, B)> for BorrowLeft<F>
where
    F: for<'a> PureFunc<(&'a A, B), Output = Out>,
{
    type Output = (A, Out);

    #[inline]
    fn call((left, right): (A, B)) -> (A, Out) {
        let out = F::call((&left, right));
        (left, out)
    }
}

/// Operator that temporarily borrows the right component for observation while retaining ownership: `((a, b): (A, B)) -> (F((a, &b)), b)`.
pub struct BorrowRight<F>(Invariant<F>);

// SAFETY: `F` evaluates deterministically on `(left, &right)` and releases its borrow before returning; `right` is moved to output without being dropped here (no `B: PureDrop` needed).
unsafe impl<A, B, Out, F> PureFunc<(A, B)> for BorrowRight<F>
where
    F: for<'b> PureFunc<(A, &'b B), Output = Out>,
{
    type Output = (Out, B);

    #[inline]
    fn call((left, right): (A, B)) -> (Out, B) {
        let out = F::call((left, &right));
        (out, right)
    }
}

impl_op_debug!(
    MapPair<F, G>,
    WithLeftRef<F>,
    WithRightRef<F>,
    BorrowLeft<F>,
    BorrowRight<F>,
);

/// Combinator alias mapping only the left component of a pair: `((a, b): (A, B)) -> (F(a), b)`.
pub type MapLeft<F> = MapPair<F, Id>;

/// Combinator alias mapping only the right component of a pair: `((a, b): (A, B)) -> (a, G(b))`.
pub type MapRight<G> = MapPair<Id, G>;

/// Single-input fork-and-pair combinator alias: `x -> (F(x), G(x))` (requires the input to satisfy [`PureClone`](crate::pure::ty::PureClone)).
pub type Fork<F, G> = Then<Dup, MapPair<F, G>>;

/// Combinator alias splitting a shared pair reference into component view references: `&(A, B) -> (&A::View, &B::View)` (also works on `&TupleView<(A, B)>` and arbitrary nested `Subset` layers).
pub type SplitPairRef = Fork<Proj<0>, Proj<1>>;

/// Combinator alias placing a derived result on the left alongside the original input: `x -> G((F(x), x))`.
pub type PipeLeft<F, G> = Then<Fork<F, Id>, G>;

/// Combinator alias keeping the original input on the left and placing a derived result on the right: `x -> G((x, F(x)))`.
pub type PipeRight<F, G> = Then<Fork<Id, F>, G>;

#[cfg(test)]
mod tests {
    use core::cell::RefCell;

    use crate::func::proj::Proj;
    use crate::func::wire::single::{Id, Then};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::{HasNot, Not};
    use crate::pure::ty::{PureClone, PureDrop};
    use crate::pure::view::HasView;

    use super::{
        AssocLeft, AssocRight, BorrowLeft, BorrowRight, Fork, MapLeft, MapPair, MapRight, PipeLeft,
        PipeRight, SplitPairRef, Swap, UnitLeft, UnitRight, WithLeftRef, WithRightRef,
    };

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Val(u16);
    // SAFETY: Test-local scalar wrapper has no drop side effects.
    unsafe impl PureDrop for Val {}
    // SAFETY: Test-local scalar wrapper clones identically by bits.
    unsafe impl PureClone for Val {}
    // SAFETY: Scalar wrapper has no interior mutability.
    unsafe impl HasView for Val {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct LinearToken(u16);

    #[derive(Debug)]
    struct MixedPair(Val, RefCell<bool>);

    struct MixedFirst;
    // SAFETY: Projects only a reference to the immutable first field.
    unsafe impl<'a> PureFunc<&'a MixedPair> for MixedFirst {
        type Output = &'a Val;

        fn call(p: &'a MixedPair) -> &'a Val {
            &p.0
        }
    }

    struct AddOne;
    // SAFETY: Saturating increment is terminating and deterministic.
    unsafe impl PureFunc<Val> for AddOne {
        type Output = Val;

        fn call(v: Val) -> Val {
            Val(v.0.saturating_add(1))
        }
    }

    struct Const10;
    // SAFETY: Nullary constant function.
    unsafe impl PureFunc<()> for Const10 {
        type Output = Val;

        fn call((): ()) -> Val {
            Val(10)
        }
    }

    struct ReadTokenMatches;
    // SAFETY: Read-only comparison between the linear token's immutable field and the right value.
    unsafe impl PureFunc<(&LinearToken, Val)> for ReadTokenMatches {
        type Output = bool;

        fn call((tok, v): (&LinearToken, Val)) -> bool {
            tok.0 == v.0
        }
    }

    struct ReadRightMatches;
    // SAFETY: Read-only comparison between the left value and the right linear token's immutable field.
    unsafe impl PureFunc<(Val, &LinearToken)> for ReadRightMatches {
        type Output = bool;

        fn call((v, tok): (Val, &LinearToken)) -> bool {
            v.0 == tok.0
        }
    }

    struct LtRefTest;
    struct GeRefTest;
    // SAFETY: Scalar reference ordering comparison.
    unsafe impl PureFunc<(&Val, &Val)> for LtRefTest {
        type Output = bool;
        fn call((a, b): (&Val, &Val)) -> bool {
            a.0 < b.0
        }
    }
    // SAFETY: Scalar reference ordering comparison.
    unsafe impl PureFunc<(&Val, &Val)> for GeRefTest {
        type Output = bool;
        fn call((a, b): (&Val, &Val)) -> bool {
            a.0 >= b.0
        }
    }
    // SAFETY: `<` and `>=` are strictly complementary under a total order.
    unsafe impl HasNot for LtRefTest {
        type Not = GeRefTest;
    }
    // SAFETY: Strict inverse of `LtRefTest`.
    unsafe impl HasNot for GeRefTest {
        type Not = LtRefTest;
    }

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
    fn pair_projections_rearrangements_and_parallel_maps() {
        let pair_with_cell = (Val(3), RefCell::new(false));
        assert_eq!(*Proj::<0>::call(&pair_with_cell), Val(3));
        assert_eq!(*Proj::<0>::call(pair_with_cell.view()), Val(3));
        *pair_with_cell.1.borrow_mut() = true;
        assert!(*pair_with_cell.1.borrow());

        assert_eq!(Proj::<0>::call((LinearToken(7), Val(0))), LinearToken(7));
        assert_eq!(Proj::<1>::call((Val(0), LinearToken(8))), LinearToken(8));

        assert_eq!(
            Swap::call((LinearToken(1), LinearToken(2))),
            (LinearToken(2), LinearToken(1))
        );
        assert_eq!(UnitLeft::call(LinearToken(5)), ((), LinearToken(5)));
        assert_eq!(UnitRight::call(LinearToken(5)), (LinearToken(5), ()));
        assert_eq!(
            AssocLeft::call((LinearToken(1), (LinearToken(2), LinearToken(3)))),
            ((LinearToken(1), LinearToken(2)), LinearToken(3))
        );
        assert_eq!(
            AssocRight::call(((LinearToken(1), LinearToken(2)), LinearToken(3))),
            (LinearToken(1), (LinearToken(2), LinearToken(3)))
        );

        assert_eq!(
            MapPair::<AddOne, AddOne>::call((Val(1), Val(2))),
            (Val(2), Val(3))
        );
        assert_eq!(
            MapLeft::<AddOne>::call((Val(1), LinearToken(9))),
            (Val(2), LinearToken(9))
        );
        assert_eq!(
            MapRight::<AddOne>::call((LinearToken(9), Val(2))),
            (LinearToken(9), Val(3))
        );
        assert_eq!(Fork::<Id, AddOne>::call(Val(4)), (Val(4), Val(5)));
        assert_eq!(PipeLeft::<AddOne, Swap>::call(Val(4)), (Val(4), Val(5)));
        assert_eq!(PipeRight::<AddOne, Swap>::call(Val(4)), (Val(5), Val(4)));

        let mixed = MixedPair(Val(12), RefCell::new(false));
        assert_eq!(*MixedFirst::call(&mixed), Val(12));
        *mixed.1.borrow_mut() = true;
        assert!(*mixed.1.borrow());
        let _ = core::any::TypeId::of::<SplitPairRef>();
    }

    #[test]
    fn partial_borrows_and_const_comparison_wiring_negation() {
        type Lt10 = Then<UnitRight, Then<MapPair<Id, Const10>, WithRightRef<LtRefTest>>>;
        type Ge10 = Then<UnitRight, Then<MapPair<Id, Const10>, WithRightRef<GeRefTest>>>;
        type Gt10ViaLeft = Then<UnitLeft, Then<MapPair<Const10, Id>, WithLeftRef<LtRefTest>>>;
        type Le10ViaLeft = Then<UnitLeft, Then<MapPair<Const10, Id>, WithLeftRef<GeRefTest>>>;

        let (tok_l, ok_l) = BorrowLeft::<ReadTokenMatches>::call((LinearToken(42), Val(42)));
        assert_eq!(tok_l, LinearToken(42));
        assert!(ok_l);

        let (ok_r, tok_r) = BorrowRight::<ReadRightMatches>::call((Val(42), LinearToken(42)));
        assert!(ok_r);
        assert_eq!(tok_r, LinearToken(42));

        assert_same_type::<Not<Lt10>, Ge10>();
        assert_same_type::<Not<Not<Lt10>>, Lt10>();
        assert_same_type::<Not<Gt10ViaLeft>, Le10ViaLeft>();

        assert!(Lt10::call(&Val(5)));
        assert!(!<Not<Lt10>>::call(&Val(5)));
        assert!(!Lt10::call(&Val(10)));
        assert!(<Not<Lt10>>::call(&Val(10)));
        assert!(Gt10ViaLeft::call(&Val(15)));
        assert!(!<Not<Gt10ViaLeft>>::call(&Val(15)));
    }
}
