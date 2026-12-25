//! Boolean logic combinators: provides nullary boolean constants ([`True`], [`False`]), unary boolean negation [`NotVal`], and AND / OR / implication / XOR / equivalence operators organized uniformly into pair-component (`*Pair`), value-level (`*Val`), and single-input fork (`*Fork`) tiers (the involutive negation protocol [`HasNot`], [`Not`], and [`RawNot`](crate::pure::pred::RawNot) live in [`crate::pure::pred`]).
//!
//! # Involutive Negation Normal Form and Uniform Tiering
//!
//! This module provides:
//! - **Nullary/unary base tier**: [`True`], [`False`], and unary boolean NOT [`NotVal`];
//! - **Pair-component tier (`*Pair<P, Q>`)**: [`AndPair`], [`OrPair`], [`XorPair`], [`IffPair`], and [`ImpliesPair`];
//! - **Boolean-value tier (`*Val`)**: uniformly defined as `*Pair<Id, Id>`;
//! - **Single-input fork tier (`*Fork<P, Q>`)**: dedicated ZST structs [`AndFork`], [`OrFork`], [`XorFork`], [`IffFork`], and [`ImpliesFork`] (enabling conflict-free dispatch for the exact proof engine and `Then` pipelines).
//!
//! Every operator struct is closed under paired [`HasNot`], so any logical composition under [`Not<...>`](Not) simplifies directly at compile time into Negation Normal Form (NNF) with no residual [`RawNot`](crate::pure::pred::RawNot).

use crate::Invariant;
use crate::func::constant::{Bool, Const};
use crate::func::wire::single::Id;
use crate::pure::func::PureFunc;
use crate::pure::pred::{HasNot, Not, Pred};
use crate::pure::ty::{PureClone, PureDrop};

// ============================================================================
// 1. Nullary boolean constants (`True` / `False`) and unary boolean NOT (`NotVal <-> Id`)
// ============================================================================

/// Nullary boolean true constant pure-function alias: `() -> true` ([`Not<True>`](Not) simplifies directly to [`False`]).
pub type True = Const<Bool<true>>;

/// Nullary boolean false constant pure-function alias: `() -> false` ([`Not<False>`](Not) simplifies directly to [`True`]).
pub type False = Const<Bool<false>>;

/// Unary evaluated-boolean logical NOT leaf primitive: `(b: bool) -> !b` (forms a [`HasNot`] dual with [`Id`] when used as a predicate).
#[derive(Debug)]
pub struct NotVal(());

// SAFETY: Primitive `bool` logical negation `!` always terminates, has no side effects, and is uniquely determined by the input boolean.
unsafe impl PureFunc<bool> for NotVal {
    type Output = bool;

    #[inline]
    fn call(b: bool) -> bool {
        !b
    }
}

// SAFETY: `Id: Pred<Input>` holds iff `Input == bool`, matching `NotVal: Pred<Input>` exactly;
// on `bool`, `NotVal::call(b) == !Id::call(b)` always holds.
unsafe impl HasNot for NotVal {
    type Not = Id;
}

// SAFETY: Strict inverse of `HasNot for NotVal`; both have predicate domain `bool` and `Id::call(b) == !NotVal::call(b)`.
unsafe impl HasNot for Id {
    type Not = NotVal;
}

// ============================================================================
// 2. Binary pair logic primitives (`*Pair<P, Q>`)
// ============================================================================

/// Pair-component short-circuiting conjunction operator: `((a, b): (A, B)) -> P(a) && Q(b)` (requires only `B: PureDrop`).
pub struct AndPair<P, Q>(Invariant<(P, Q)>);

/// Pair-component short-circuiting disjunction operator: `((a, b): (A, B)) -> P(a) || Q(b)` (requires only `B: PureDrop`).
pub struct OrPair<P, Q>(Invariant<(P, Q)>);

/// Pair-component logical XOR operator: `((a, b): (A, B)) -> P(a) ^ Q(b)` (negation: [`IffPair<P, Q>`](IffPair)).
///
/// Statically restricts `P` and `Q` to boolean predicates (`Output = bool`), rejecting non-boolean projections:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::logic::XorPair;
/// use fy_refine_core::func::proj::Proj;
/// use fy_refine_core::pure::pred::Pred;
///
/// fn require_pred<P: for<'a> Pred<(&'a (u8, u8), &'a (u8, u8))>>() {}
/// // Proj<0> / Proj<1> produce &u8 rather than bool on &(u8, u8), statically rejected by XorPair's Pred bound.
/// require_pred::<XorPair<Proj<0>, Proj<1>>>();
/// ```
pub struct XorPair<P, Q>(Invariant<(P, Q)>);

/// Pair-component logical equivalence (biconditional) operator: `((a, b): (A, B)) -> P(a) == Q(b)` (negation: [`XorPair<P, Q>`](XorPair)).
pub struct IffPair<P, Q>(Invariant<(P, Q)>);

impl_op_debug!(AndPair<P, Q>, OrPair<P, Q>, XorPair<P, Q>, IffPair<P, Q>);

// SAFETY: Both `P: Pred<A>` and `Q: Pred<B>` uphold the pure-function contract; when the left branch short-circuits on `false`, dropping `right: B` is pure by `B: PureDrop`.
unsafe impl<A, B: PureDrop, P: Pred<A>, Q: Pred<B>> PureFunc<(A, B)> for AndPair<P, Q> {
    type Output = bool;

    #[inline]
    fn call((left, right): (A, B)) -> bool {
        P::call(left) && Q::call(right)
    }
}

// SAFETY: By De Morgan's law `!(p && q) == (!p || !q)`, input domains are symmetric and truth values are strictly complementary.
unsafe impl<P: HasNot, Q: HasNot> HasNot for AndPair<P, Q> {
    type Not = OrPair<P::Not, Q::Not>;
}

// SAFETY: Both `P: Pred<A>` and `Q: Pred<B>` uphold the pure-function contract; when the left branch short-circuits on `true`, dropping `right: B` is pure by `B: PureDrop`.
unsafe impl<A, B: PureDrop, P: Pred<A>, Q: Pred<B>> PureFunc<(A, B)> for OrPair<P, Q> {
    type Output = bool;

    #[inline]
    fn call((left, right): (A, B)) -> bool {
        P::call(left) || Q::call(right)
    }
}

// SAFETY: Strict symmetric inverse of `HasNot for AndPair<P, Q>`.
unsafe impl<P: HasNot, Q: HasNot> HasNot for OrPair<P, Q> {
    type Not = AndPair<P::Not, Q::Not>;
}

// SAFETY: `P: Pred<A>` and `Q: Pred<B>` consume `left` and `right` respectively (no direct drop, so no `PureDrop` needed); primitive `bool` XOR terminates without side effects.
unsafe impl<A, B, P: Pred<A>, Q: Pred<B>> PureFunc<(A, B)> for XorPair<P, Q> {
    type Output = bool;

    #[inline]
    fn call((left, right): (A, B)) -> bool {
        P::call(left) ^ Q::call(right)
    }
}

// SAFETY: `P: Pred<A>` and `Q: Pred<B>` consume `left` and `right` respectively; primitive `bool` equality terminates without side effects.
unsafe impl<A, B, P: Pred<A>, Q: Pred<B>> PureFunc<(A, B)> for IffPair<P, Q> {
    type Output = bool;

    #[inline]
    fn call((left, right): (A, B)) -> bool {
        P::call(left) == Q::call(right)
    }
}

// SAFETY: `XorPair<P, Q>` and `IffPair<P, Q>` share identical input-domain bounds and `!(p ^ q) == (p == q)` always holds.
unsafe impl<P, Q> HasNot for XorPair<P, Q> {
    type Not = IffPair<P, Q>;
}

// SAFETY: Strict symmetric inverse of `HasNot for XorPair<P, Q>`.
unsafe impl<P, Q> HasNot for IffPair<P, Q> {
    type Not = XorPair<P, Q>;
}

/// Pair-component short-circuiting material implication alias: `((a, b): (A, B)) -> (!P(a)) || Q(b)`.
pub type ImpliesPair<P, Q> = OrPair<Not<P>, Q>;

// ============================================================================
// 3. Binary evaluated-boolean specializations (`*Val = *Pair<Id, Id>`)
// ============================================================================

/// Evaluated boolean-pair logical AND alias: `((a, b): (bool, bool)) -> a && b`.
pub type AndVal = AndPair<Id, Id>;

/// Evaluated boolean-pair logical OR alias: `((a, b): (bool, bool)) -> a || b`.
pub type OrVal = OrPair<Id, Id>;

/// Evaluated boolean-pair material implication alias: `((a, b): (bool, bool)) -> (!a) || b`.
pub type ImpliesVal = ImpliesPair<Id, Id>;

/// Evaluated boolean-pair logical XOR alias: `((a, b): (bool, bool)) -> a ^ b`.
pub type XorVal = XorPair<Id, Id>;

/// Evaluated boolean-pair logical equivalence (iff) alias: `((a, b): (bool, bool)) -> a == b`.
pub type IffVal = IffPair<Id, Id>;

// ============================================================================
// 4. Single-input forked logic primitives (`*Fork<P, Q>`)
// ============================================================================

/// Single-input forked short-circuiting conjunction operator: `x -> P(x) && Q(x)` (requires `I: PureClone`; negation: [`OrFork<Not<P>, Not<Q>>`]).
pub struct AndFork<P, Q>(Invariant<(P, Q)>);

/// Single-input forked short-circuiting disjunction operator: `x -> P(x) || Q(x)` (requires `I: PureClone`; negation: [`AndFork<Not<P>, Not<Q>>`]).
pub struct OrFork<P, Q>(Invariant<(P, Q)>);

/// Single-input forked short-circuiting material implication alias: `x -> (!P(x)) || Q(x)`.
pub type ImpliesFork<P, Q> = OrFork<Not<P>, Q>;

/// Single-input forked logical XOR operator: `x -> P(x) ^ Q(x)` (requires `I: PureClone`; negation: [`IffFork<P, Q>`]).
pub struct XorFork<P, Q>(Invariant<(P, Q)>);

/// Single-input forked logical equivalence (iff) operator: `x -> P(x) == Q(x)` (requires `I: PureClone`; negation: [`XorFork<P, Q>`]).
pub struct IffFork<P, Q>(Invariant<(P, Q)>);

impl_op_debug!(AndFork<P, Q>, OrFork<P, Q>, XorFork<P, Q>, IffFork<P, Q>);

// SAFETY: `I: PureClone` (supertrait `PureDrop`) guarantees faithful cloning and pure dropping of the original input when the left branch short-circuits on `false`.
unsafe impl<I: PureClone, P: Pred<I>, Q: Pred<I>> PureFunc<I> for AndFork<P, Q> {
    type Output = bool;

    #[inline]
    fn call(input: I) -> bool {
        P::call(input.clone()) && Q::call(input)
    }
}

// SAFETY: By De Morgan's law `!(p && q) == (!p || !q)`, input domains are symmetric and truth values are strictly complementary.
unsafe impl<P: HasNot, Q: HasNot> HasNot for AndFork<P, Q> {
    type Not = OrFork<P::Not, Q::Not>;
}

// SAFETY: `I: PureClone` (supertrait `PureDrop`) guarantees faithful cloning and pure dropping of the original input when the left branch short-circuits on `true`.
unsafe impl<I: PureClone, P: Pred<I>, Q: Pred<I>> PureFunc<I> for OrFork<P, Q> {
    type Output = bool;

    #[inline]
    fn call(input: I) -> bool {
        P::call(input.clone()) || Q::call(input)
    }
}

// SAFETY: Strict symmetric inverse of `HasNot for AndFork<P, Q>`.
unsafe impl<P: HasNot, Q: HasNot> HasNot for OrFork<P, Q> {
    type Not = AndFork<P::Not, Q::Not>;
}

// SAFETY: `I: PureClone` guarantees faithful cloning; both branches consume their copies (no short-circuit drop), and primitive `bool` XOR terminates without side effects.
unsafe impl<I: PureClone, P: Pred<I>, Q: Pred<I>> PureFunc<I> for XorFork<P, Q> {
    type Output = bool;

    #[inline]
    fn call(input: I) -> bool {
        P::call(input.clone()) ^ Q::call(input)
    }
}

// SAFETY: Same as above; primitive `bool` equality terminates without side effects.
unsafe impl<I: PureClone, P: Pred<I>, Q: Pred<I>> PureFunc<I> for IffFork<P, Q> {
    type Output = bool;

    #[inline]
    fn call(input: I) -> bool {
        P::call(input.clone()) == Q::call(input)
    }
}

// SAFETY: `XorFork<P, Q>` and `IffFork<P, Q>` share identical input-domain bounds and `!(p ^ q) == (p == q)` always holds.
unsafe impl<P, Q> HasNot for XorFork<P, Q> {
    type Not = IffFork<P, Q>;
}

// SAFETY: Strict symmetric inverse of `HasNot for XorFork<P, Q>`.
unsafe impl<P, Q> HasNot for IffFork<P, Q> {
    type Not = XorFork<P, Q>;
}

#[cfg(test)]
mod tests {
    use core::cell::RefCell;

    use crate::func::cmp::{GeConst, GtConst, LeConst, LtConst};
    use crate::func::constant::{Const, U8};
    use crate::func::proj::Proj;
    use crate::func::wire::single::{Always, Cloned, Id, Then};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::{AutoNot, HasNot, Not, Pred};
    use crate::subset::Subset;

    use super::{
        AndFork, AndPair, AndVal, False, IffFork, IffPair, IffVal, ImpliesFork, ImpliesPair,
        ImpliesVal, NotVal, OrFork, OrPair, OrVal, True, XorFork, XorPair, XorVal,
    };

    struct LinearToken(u8);
    impl Drop for LinearToken {
        fn drop(&mut self) {}
    }

    struct ConsumeTokenNonZero;
    impl AutoNot for ConsumeTokenNonZero {}
    // SAFETY: Extracts `u8` and calls `core::mem::forget` to bypass external `Drop`; terminating and side-effect free.
    unsafe impl PureFunc<LinearToken> for ConsumeTokenNonZero {
        type Output = bool;

        fn call(tok: LinearToken) -> bool {
            let v = tok.0;
            core::mem::forget(tok);
            v != 0
        }
    }

    struct SingleSidedEven;
    impl AutoNot for SingleSidedEven {}
    // SAFETY: Integer parity check is deterministic and side-effect free.
    unsafe impl<'a> PureFunc<&'a u8> for SingleSidedEven {
        type Output = bool;

        fn call(x: &'a u8) -> bool {
            *x % 2 == 0
        }
    }

    const fn assert_ref_pred<P: HasNot + for<'a> Pred<&'a T>, T: ?Sized>()
    where
        Not<P>: for<'a> Pred<&'a T>,
    {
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
    fn bool_consts_not_val_id_and_uniform_val_specializations_work() {
        type AlwaysTrue = Always<True>;
        type IsTrueRef = Then<Cloned, Id>;
        type IsFalseRef = Then<Cloned, NotVal>;

        assert_same_type::<Not<True>, False>();
        assert_same_type::<Not<False>, True>();
        assert_same_type::<Not<AlwaysTrue>, Always<False>>();
        assert!(True::call(()));
        assert!(!False::call(()));
        assert!(AlwaysTrue::call([1_u8, 2_u8]));
        assert!(!<Not<AlwaysTrue>>::call([1_u8, 2_u8]));

        assert_same_type::<Not<NotVal>, Id>();
        assert_same_type::<Not<Id>, NotVal>();
        assert_same_type::<Not<IsTrueRef>, IsFalseRef>();
        assert_same_type::<Not<IsFalseRef>, IsTrueRef>();
        assert_ref_pred::<IsTrueRef, bool>();

        assert!(!NotVal::call(true));
        assert!(NotVal::call(false));
        assert!(IsTrueRef::call(&true));
        assert!(!IsFalseRef::call(&true));
        assert!(IsFalseRef::call(&false));

        assert_same_type::<Not<AndVal>, OrPair<NotVal, NotVal>>();
        assert_same_type::<Not<Not<AndVal>>, AndVal>();
        assert_same_type::<Not<OrVal>, AndPair<NotVal, NotVal>>();
        assert_same_type::<Not<Not<OrVal>>, OrVal>();
        assert_same_type::<Not<XorVal>, IffVal>();
        assert_same_type::<Not<IffVal>, XorVal>();

        assert!(AndVal::call((true, true)));
        assert!(!AndVal::call((true, false)));
        assert!(!<Not<AndVal>>::call((true, true)));
        assert!(<Not<AndVal>>::call((true, false)));
        assert!(OrVal::call((false, true)));
        assert!(!OrVal::call((false, false)));
        assert!(<Not<OrVal>>::call((false, false)));
        assert!(!<Not<OrVal>>::call((false, true)));
        assert!(XorVal::call((true, false)));
        assert!(!XorVal::call((true, true)));
        assert!(IffVal::call((true, true)));
        assert!(IffVal::call((false, false)));
        assert!(ImpliesVal::call((false, false)));
        assert!(!ImpliesVal::call((true, false)));
        assert!(ImpliesVal::call((true, true)));

        assert!(
            !AndPair::<ConsumeTokenNonZero, GtConst<Const<U8<10>>>>::call((LinearToken(0), &5_u8,))
        );
        assert!(
            AndPair::<ConsumeTokenNonZero, GtConst<Const<U8<10>>>>::call((LinearToken(1), &20_u8,))
        );
        assert!(OrPair::<ConsumeTokenNonZero, GtConst<Const<U8<10>>>>::call(
            (LinearToken(1), &5_u8,)
        ));
        assert!(
            !OrPair::<ConsumeTokenNonZero, GtConst<Const<U8<10>>>>::call((LinearToken(0), &5_u8,))
        );
        assert!(XorPair::<ConsumeTokenNonZero, ConsumeTokenNonZero>::call((
            LinearToken(1),
            LinearToken(0),
        )));
        assert!(IffPair::<ConsumeTokenNonZero, ConsumeTokenNonZero>::call((
            LinearToken(1),
            LinearToken(2),
        )));
    }

    #[test]
    fn de_morgan_folding_implies_xor_iff_and_partial_interior_mutability_work() {
        type Gt10 = GtConst<Const<U8<10>>>;
        type Lt20 = LtConst<Const<U8<20>>>;
        type Le10 = LeConst<Const<U8<10>>>;
        type Ge20 = GeConst<Const<U8<20>>>;
        type InOpenRange = AndFork<Gt10, Lt20>;
        type IfGt20ThenGt10 = ImpliesFork<GtConst<Const<U8<20>>>, Gt10>;
        type MixedRange = AndFork<Then<Proj<0>, Gt10>, Then<Proj<0>, Lt20>>;

        assert_ref_pred::<InOpenRange, u8>();
        assert_same_type::<Not<InOpenRange>, OrFork<Le10, Ge20>>();
        assert_same_type::<Not<Not<InOpenRange>>, InOpenRange>();

        assert_same_type::<Not<ImpliesPair<Gt10, Lt20>>, AndPair<Gt10, Ge20>>();
        assert_same_type::<Not<IfGt20ThenGt10>, AndFork<GtConst<Const<U8<20>>>, Le10>>();

        assert!(InOpenRange::call(&15_u8));
        assert!(!InOpenRange::call(&10_u8));
        assert!(<Not<InOpenRange>>::call(&10_u8));
        assert!(<Not<InOpenRange>>::call(&25_u8));

        assert!(IfGt20ThenGt10::call(&5_u8));
        assert!(IfGt20ThenGt10::call(&25_u8));
        assert!(!<Not<IfGt20ThenGt10>>::call(&25_u8));
        assert!(ImpliesPair::<Gt10, Lt20>::call((&5_u8, &99_u8)));
        assert!(!ImpliesPair::<Gt10, Lt20>::call((&15_u8, &25_u8)));

        assert_same_type::<Not<Then<SingleSidedEven, NotVal>>, Then<SingleSidedEven, Id>>();
        assert_same_type::<Not<XorPair<SingleSidedEven, Gt10>>, IffPair<SingleSidedEven, Gt10>>();
        assert_same_type::<Not<IffFork<SingleSidedEven, Gt10>>, XorFork<SingleSidedEven, Gt10>>();
        assert!(!XorFork::<SingleSidedEven, Gt10>::call(&12_u8));
        assert!(IffFork::<SingleSidedEven, Gt10>::call(&12_u8));
        assert!(XorFork::<SingleSidedEven, Gt10>::call(&8_u8));
        assert!(XorPair::<SingleSidedEven, Gt10>::call((&2_u8, &5_u8)));
        assert!(IffPair::<SingleSidedEven, Gt10>::call((&3_u8, &5_u8)));

        // Construct `Subset<MixedRange, (u8, RefCell<bool>)>` directly via `TupleView` on a composite carrier with partial interior mutability!
        assert_ref_pred::<MixedRange, (u8, RefCell<bool>)>();
        let mixed: Subset<MixedRange, (u8, RefCell<bool>)> =
            Subset::try_from_val((15_u8, RefCell::new(false))).expect("15 in (10, 20)");
        *mixed.as_inner().1.borrow_mut() = true;
        assert!(MixedRange::call(mixed.as_inner()));
    }
}
