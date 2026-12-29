//! Pure comparison functions and predicates: provides general binary and constant comparison operators built on [`PureEq`] and [`PureOrd`], as well as polymorphic zero-threshold comparison operators ([`Cmp0`], [`Eq0`]..[`Ge0`]) dispatched via [`HasView`] + [`BaseFunc`].
//!
//! # Primitive Reduction and Naming Tiers
//!
//! - The first five general comparison tiers reduce completely to **7 binary reference-comparing leaf structs** ([`CmpRef`] and [`EqRef`]..[`GeRef`]), calling [`PureEq::pure_eq`] / [`PureOrd::pure_cmp`] directly (natively supporting cross-layer `Subset`, cross-container, and cross-width integer comparisons);
//! - The **`*0` polymorphic zero-threshold tier** provides **7 unary operator structs** ([`Cmp0`] and [`Eq0`]..[`Ge0`]), dispatched via [`HasView::view`] and `<T::View as HasBase>::Base: BaseFunc`.

use core::cmp::Ordering;

use crate::func::constant::{Char, Const, U8};
use crate::func::logic::AndFork;
use crate::func::wire::pair::{Fork, MapPair, SplitPairRef, UnitRight, WithRightRef};
use crate::func::wire::single::{ByRef, Id, Then};
use crate::pure::cmp::{PureEq, PureOrd};
use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::pred::HasNot;
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;

// ============================================================================
// 1. Direct reference-pair comparison leaf primitives (`*Ref`)
// ============================================================================

/// Reference-pair three-way total-order comparison leaf primitive: `((a, b): (&'a L, &'b R)) -> Ordering` (supports cross-`Subset`, cross-wrapper, and cross-integer comparisons).
#[derive(Debug)]
pub struct CmpRef(());

// SAFETY: `L: PureOrd<R>` certifies via `HasView` and `BaseOrd` that evaluation terminates without external side effects and forms a global strict total order.
unsafe impl<'a, 'b, L: ?Sized + PureOrd<R>, R: ?Sized> PureFunc<(&'a L, &'b R)> for CmpRef {
    type Output = Ordering;

    #[inline]
    fn call((lhs, rhs): (&'a L, &'b R)) -> Ordering {
        lhs.pure_cmp(rhs)
    }
}

/// Reference-pair strong-equality leaf predicate: `((a, b): (&'a L, &'b R)) -> a.pure_eq(b)` (negation: [`NeRef`]).
#[derive(Debug)]
pub struct EqRef(());

/// Reference-pair inequality leaf predicate: `((a, b): (&'a L, &'b R)) -> a.pure_ne(b)` (negation: [`EqRef`]).
#[derive(Debug)]
pub struct NeRef(());

/// Reference-pair strict less-than leaf predicate: `((a, b): (&'a L, &'b R)) -> a.pure_lt(b)` (negation: [`GeRef`]).
#[derive(Debug)]
pub struct LtRef(());

/// Reference-pair less-than-or-equal leaf predicate: `((a, b): (&'a L, &'b R)) -> a.pure_le(b)` (negation: [`GtRef`]).
#[derive(Debug)]
pub struct LeRef(());

/// Reference-pair strict greater-than leaf predicate: `((a, b): (&'a L, &'b R)) -> a.pure_gt(b)` (negation: [`LeRef`]).
#[derive(Debug)]
pub struct GtRef(());

/// Reference-pair greater-than-or-equal leaf predicate: `((a, b): (&'a L, &'b R)) -> a.pure_ge(b)` (negation: [`LtRef`]).
#[derive(Debug)]
pub struct GeRef(());

macro_rules! impl_cmp_ref_leaf {
    ($Name:ident : $Bound:ident, $method:ident <=> $Opposite:ident) => {
        // SAFETY: `L: $Bound<R>` certifies termination, absence of external side effects, and no reading of non-exclusive mutable sources; dropping shared references has no destructor.
        unsafe impl<'a, 'b, L: ?Sized + $Bound<R>, R: ?Sized> PureFunc<(&'a L, &'b R)> for $Name {
            type Output = bool;

            #[inline]
            fn call((lhs, rhs): (&'a L, &'b R)) -> bool {
                $Bound::$method(lhs, rhs)
            }
        }

        // SAFETY: Dual operators share identical `(&'a L, &'b R)` input-domain bounds, and strong-equivalence / strict total-order axioms guarantee strictly complementary truth values.
        unsafe impl HasNot for $Name {
            type Not = $Opposite;
        }
    };
}

impl_cmp_ref_leaf!(EqRef: PureEq, pure_eq <=> NeRef);
impl_cmp_ref_leaf!(NeRef: PureEq, pure_ne <=> EqRef);
impl_cmp_ref_leaf!(LtRef: PureOrd, pure_lt <=> GeRef);
impl_cmp_ref_leaf!(GeRef: PureOrd, pure_ge <=> LtRef);
impl_cmp_ref_leaf!(LeRef: PureOrd, pure_le <=> GtRef);
impl_cmp_ref_leaf!(GtRef: PureOrd, pure_gt <=> LeRef);

// ============================================================================
// 2. Direct owned-value pair comparison aliases (`*Val`)
// ============================================================================

/// Owned-pair three-way total-order comparison alias.
pub type CmpVal = ByRef<Then<SplitPairRef, CmpRef>>;
/// Owned-pair equality predicate alias.
pub type EqVal = ByRef<Then<SplitPairRef, EqRef>>;
/// Owned-pair inequality predicate alias.
pub type NeVal = ByRef<Then<SplitPairRef, NeRef>>;
/// Owned-pair strict less-than predicate alias.
pub type LtVal = ByRef<Then<SplitPairRef, LtRef>>;
/// Owned-pair less-than-or-equal predicate alias.
pub type LeVal = ByRef<Then<SplitPairRef, LeRef>>;
/// Owned-pair strict greater-than predicate alias.
pub type GtVal = ByRef<Then<SplitPairRef, GtRef>>;
/// Owned-pair greater-than-or-equal predicate alias.
pub type GeVal = ByRef<Then<SplitPairRef, GeRef>>;

// ============================================================================
// 3. Pair-mapped (`*Pair`) and forked (`*Fork`) comparison aliases for value-returning functions
// ============================================================================

/// Pair-mapped owned-value three-way total-order comparison alias.
pub type CmpPair<F, G> = Then<MapPair<F, G>, CmpVal>;
/// Pair-mapped owned-value equality comparison alias.
pub type EqPair<F, G> = Then<MapPair<F, G>, EqVal>;
/// Pair-mapped owned-value inequality comparison alias.
pub type NePair<F, G> = Then<MapPair<F, G>, NeVal>;
/// Pair-mapped owned-value strict less-than comparison alias.
pub type LtPair<F, G> = Then<MapPair<F, G>, LtVal>;
/// Pair-mapped owned-value less-than-or-equal comparison alias.
pub type LePair<F, G> = Then<MapPair<F, G>, LeVal>;
/// Pair-mapped owned-value strict greater-than comparison alias.
pub type GtPair<F, G> = Then<MapPair<F, G>, GtVal>;
/// Pair-mapped owned-value greater-than-or-equal comparison alias.
pub type GePair<F, G> = Then<MapPair<F, G>, GeVal>;

/// Single-input forked owned-value three-way total-order comparison alias.
pub type CmpFork<F, G> = Then<Fork<F, G>, CmpVal>;
/// Single-input forked owned-value equality comparison alias.
pub type EqFork<F, G> = Then<Fork<F, G>, EqVal>;
/// Single-input forked owned-value inequality comparison alias.
pub type NeFork<F, G> = Then<Fork<F, G>, NeVal>;
/// Single-input forked owned-value strict less-than comparison alias.
pub type LtFork<F, G> = Then<Fork<F, G>, LtVal>;
/// Single-input forked owned-value less-than-or-equal comparison alias.
pub type LeFork<F, G> = Then<Fork<F, G>, LeVal>;
/// Single-input forked owned-value strict greater-than comparison alias.
pub type GtFork<F, G> = Then<Fork<F, G>, GtVal>;
/// Single-input forked owned-value greater-than-or-equal comparison alias.
pub type GeFork<F, G> = Then<Fork<F, G>, GeVal>;

// ============================================================================
// 4. Reference-projection pair-mapped (`*RefPair`) and forked (`*RefFork`) comparison aliases
// ============================================================================

/// Pair-mapped reference-target three-way total-order comparison alias.
pub type CmpRefPair<F, G> = Then<MapPair<F, G>, CmpRef>;
/// Pair-mapped reference-target equality comparison alias.
pub type EqRefPair<F, G> = Then<MapPair<F, G>, EqRef>;
/// Pair-mapped reference-target inequality comparison alias.
pub type NeRefPair<F, G> = Then<MapPair<F, G>, NeRef>;
/// Pair-mapped reference-target strict less-than comparison alias.
pub type LtRefPair<F, G> = Then<MapPair<F, G>, LtRef>;
/// Pair-mapped reference-target less-than-or-equal comparison alias.
pub type LeRefPair<F, G> = Then<MapPair<F, G>, LeRef>;
/// Pair-mapped reference-target strict greater-than comparison alias.
pub type GtRefPair<F, G> = Then<MapPair<F, G>, GtRef>;
/// Pair-mapped reference-target greater-than-or-equal comparison alias.
pub type GeRefPair<F, G> = Then<MapPair<F, G>, GeRef>;

/// Single-input forked reference-target three-way total-order comparison alias.
pub type CmpRefFork<F, G> = Then<Fork<F, G>, CmpRef>;
/// Single-input forked reference-target equality comparison alias.
pub type EqRefFork<F, G> = Then<Fork<F, G>, EqRef>;
/// Single-input forked reference-target inequality comparison alias.
pub type NeRefFork<F, G> = Then<Fork<F, G>, NeRef>;
/// Single-input forked reference-target strict less-than comparison alias.
pub type LtRefFork<F, G> = Then<Fork<F, G>, LtRef>;
/// Single-input forked reference-target less-than-or-equal comparison alias.
pub type LeRefFork<F, G> = Then<Fork<F, G>, LeRef>;
/// Single-input forked reference-target strict greater-than comparison alias.
pub type GtRefFork<F, G> = Then<Fork<F, G>, GtRef>;
/// Single-input forked reference-target greater-than-or-equal comparison alias.
pub type GeRefFork<F, G> = Then<Fork<F, G>, GeRef>;

// ============================================================================
// 5. Comparison aliases against a nullary constant operator `C: PureFunc<(), Output = T>` (`*Const<C>`)
// ============================================================================

/// Three-way total-order comparison alias against nullary constant operator `C`.
pub type CmpConst<C> = Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<CmpRef>>>;
/// Equality comparison alias against nullary constant operator `C`.
pub type EqConst<C> = Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<EqRef>>>;
/// Inequality comparison alias against nullary constant operator `C`.
pub type NeConst<C> = Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<NeRef>>>;
/// Strict less-than comparison alias against nullary constant operator `C`.
pub type LtConst<C> = Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<LtRef>>>;
/// Less-than-or-equal comparison alias against nullary constant operator `C`.
pub type LeConst<C> = Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<LeRef>>>;
/// Strict greater-than comparison alias against nullary constant operator `C`.
pub type GtConst<C> = Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<GtRef>>>;
/// Greater-than-or-equal comparison alias against nullary constant operator `C`.
pub type GeConst<C> = Then<UnitRight, Then<MapPair<Id, C>, WithRightRef<GeRef>>>;

/// Predicate alias testing byte equality against compile-time constant `B` (supports by-value `u8`, `&u8`, and any refined subset viewing as `u8`; negation: [`NeByte<B>`]).
pub type EqByte<const B: u8> = ByRef<EqConst<Const<U8<B>>>>;

/// Predicate alias testing byte inequality against compile-time constant `B` (supports by-value `u8`, `&u8`, and any refined subset viewing as `u8`; negation: [`EqByte<B>`]).
pub type NeByte<const B: u8> = ByRef<NeConst<Const<U8<B>>>>;

/// Predicate alias testing `char` equality against compile-time constant `C` (supports by-value `char`, `&char`, and any refined subset viewing as `char`; negation: [`NeChar<C>`]).
pub type EqChar<const C: char> = ByRef<EqConst<Const<Char<C>>>>;

/// Predicate alias testing `char` inequality against compile-time constant `C` (supports by-value `char`, `&char`, and any refined subset viewing as `char`; negation: [`EqChar<C>`]).
pub type NeChar<const C: char> = ByRef<NeConst<Const<Char<C>>>>;

// ============================================================================
// 6. Symmetric four-way open/closed range aliases (`InRange{Closed,Open}{Closed,Open}<Lo, Hi>`)
// ============================================================================
// Note: when bounds are inverted or collapse to an empty range (e.g., `Lo > Hi`, or `Lo == Hi` for open/half-open ranges), the composite predicate is logically always `false` (valid and safe to negate).

/// Closed-closed range predicate alias: `Lo <= x <= Hi` (`[Lo, Hi]`; negates via De Morgan to `OrFork<LtConst<Lo>, GtConst<Hi>>`; always `false` if `Lo > Hi`).
pub type InRangeClosedClosed<Lo, Hi> = AndFork<GeConst<Lo>, LeConst<Hi>>;
/// Open-open range predicate alias: `Lo < x < Hi` (`(Lo, Hi)`; negates via De Morgan to `OrFork<LeConst<Lo>, GeConst<Hi>>`; always `false` if `Lo >= Hi`).
pub type InRangeOpenOpen<Lo, Hi> = AndFork<GtConst<Lo>, LtConst<Hi>>;
/// Closed-open range predicate alias: `Lo <= x < Hi` (`[Lo, Hi)`; negates via De Morgan to `OrFork<LtConst<Lo>, GeConst<Hi>>`; always `false` if `Lo >= Hi`).
pub type InRangeClosedOpen<Lo, Hi> = AndFork<GeConst<Lo>, LtConst<Hi>>;
/// Open-closed range predicate alias: `Lo < x <= Hi` (`(Lo, Hi]`; negates via De Morgan to `OrFork<LeConst<Lo>, GtConst<Hi>>`; always `false` if `Lo >= Hi`).
pub type InRangeOpenClosed<Lo, Hi> = AndFork<GtConst<Lo>, LeConst<Hi>>;

// ============================================================================
// 7. Polymorphic unary zero-threshold comparison operators (`*0`)
// ============================================================================

/// Three-way total-order comparison operator against zero: `(&T) -> Ordering` (statically rejects raw `f32`/`f64` due to incomparable `NaN`).
#[derive(Debug)]
pub struct Cmp0(());

// SAFETY: Reduces to the canonical pure observation view via `HasView`, then delegates to the base carrier's `BaseFunc` impl, preserving purity and cross-layer consistency.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for Cmp0
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<Cmp0, &'a T::View, Output = Ordering>,
{
    type Output = Ordering;

    #[inline]
    fn call(input: &'a T) -> Ordering {
        <<T::View as HasBase>::Base as BaseFunc<Cmp0, &'a T::View>>::call(input.view())
    }
}

/// Equal-to-zero predicate: `x == 0` (negation: [`Ne0`]; matches both `+0.0` and `-0.0` on raw `f32`/`f64`).
#[derive(Debug)]
pub struct Eq0(());

/// Not-equal-to-zero predicate: `x != 0` (negation: [`Eq0`]).
#[derive(Debug)]
pub struct Ne0(());

/// Strictly-less-than-zero predicate: `x < 0` (negation: [`Ge0`]).
#[derive(Debug)]
pub struct Lt0(());

/// Less-than-or-equal-to-zero predicate: `x <= 0` (negation: [`Gt0`]).
#[derive(Debug)]
pub struct Le0(());

/// Strictly-greater-than-zero predicate: `x > 0` (negation: [`Le0`]; statically rejects raw `f32`/`f64` due to incomparable `NaN`).
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::subset::Subset;
///
/// fn reject_raw_f32_gt0(x: f32) {
///     let _ = Subset::<Gt0, f32>::try_from_val(x);
/// }
/// ```
#[derive(Debug)]
pub struct Gt0(());

/// Greater-than-or-equal-to-zero predicate: `x >= 0` (negation: [`Lt0`]).
#[derive(Debug)]
pub struct Ge0(());

macro_rules! impl_cmp0_pred_pair {
    ($($A:ident <=> $B:ident),+ $(,)?) => {
        $(
            // SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc` impl, preserving purity, complementarity, and cross-layer consistency.
            unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for $A
            where
                T::View: HasBase,
                <T::View as HasBase>::Base: BaseFunc<$A, &'a T::View, Output = bool>,
            {
                type Output = bool;

                #[inline]
                fn call(input: &'a T) -> bool {
                    <<T::View as HasBase>::Base as BaseFunc<$A, &'a T::View>>::call(input.view())
                }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for $B
            where
                T::View: HasBase,
                <T::View as HasBase>::Base: BaseFunc<$B, &'a T::View, Output = bool>,
            {
                type Output = bool;

                #[inline]
                fn call(input: &'a T) -> bool {
                    <<T::View as HasBase>::Base as BaseFunc<$B, &'a T::View>>::call(input.view())
                }
            }

            // SAFETY: The `BaseFunc` contract and symmetric `Pred` bounds guarantee dual predicates partition the exact same domain with strictly complementary boolean outputs.
            unsafe impl HasNot for $A {
                type Not = $B;
            }

            // SAFETY: Strictly involutive inverse of the forward `HasNot` impl.
            unsafe impl HasNot for $B {
                type Not = $A;
            }
        )+
    };
}

impl_cmp0_pred_pair!(Eq0 <=> Ne0, Lt0 <=> Ge0, Le0 <=> Gt0);

mod for_builtin;
mod for_core;

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;

    use crate::func::constant::{Const, ConstVal, U8};
    use crate::func::proj::Proj;
    use crate::func::subset::AsBase;
    use crate::func::wire::single::{Always, Id, Then};
    use crate::pure::cmp::{BaseEq, BaseOrd};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::{HasNot, Not, Pred};
    use crate::pure::ty::{HasBase, IsBase, PureClone, PureDrop};
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    use super::{
        CmpConst, CmpFork, CmpPair, CmpRef, CmpRefFork, CmpRefPair, CmpVal, EqConst, EqFork,
        EqPair, EqRef, EqRefFork, EqRefPair, EqVal, GeConst, GeFork, GePair, GeRef, GeRefFork,
        GeRefPair, GeVal, GtConst, GtFork, GtPair, GtRef, GtRefFork, GtRefPair, GtVal, LeConst,
        LeFork, LePair, LeRef, LeRefFork, LeRefPair, LeVal, LtConst, LtFork, LtPair, LtRef,
        LtRefFork, LtRefPair, LtVal, NeConst, NeFork, NePair, NeRef, NeRefFork, NeRefPair, NeVal,
    };

    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct NonCloneOrd(u32);
    impl IsBase for NonCloneOrd {}
    // SAFETY: Scalar wrapper has no interior mutability.
    unsafe impl HasView for NonCloneOrd {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: No custom destructor.
    unsafe impl PureDrop for NonCloneOrd {}
    // SAFETY: Derived `Eq` is single-representation strong equivalence.
    unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>>
        BaseEq<Self, L, R> for NonCloneOrd
    {
        fn eq(l: &L, r: &R) -> bool {
            l.as_base().0 == r.as_base().0
        }
    }
    // SAFETY: Derived `Ord` is a strict total order.
    unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>>
        BaseOrd<Self, L, R> for NonCloneOrd
    {
        fn cmp(l: &L, r: &R) -> Ordering {
            l.as_base().0.cmp(&r.as_base().0)
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct Score(u8);
    impl IsBase for Score {}
    // SAFETY: Scalar wrapper has no interior mutability.
    unsafe impl HasView for Score {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: `Copy` value type with no custom destructor.
    unsafe impl PureDrop for Score {}
    // SAFETY: Bitwise copy is completely faithful.
    unsafe impl PureClone for Score {}
    // SAFETY: Derived `Eq` is single-representation strong equivalence.
    unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>>
        BaseEq<Self, L, R> for Score
    {
        fn eq(l: &L, r: &R) -> bool {
            l.as_base().0 == r.as_base().0
        }
    }
    // SAFETY: Derived `Ord` is a strict total order.
    unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>>
        BaseOrd<Self, L, R> for Score
    {
        fn cmp(l: &L, r: &R) -> Ordering {
            l.as_base().0.cmp(&r.as_base().0)
        }
    }

    #[derive(Debug)]
    struct ScoreConst<const N: u8>(());
    impl<const N: u8> ConstVal for ScoreConst<N> {
        type Value = Score;
        const VAL: Score = Score(N);
    }

    #[derive(Debug)]
    struct FyPrefix(());
    impl ConstVal for FyPrefix {
        type Value = &'static str;
        const VAL: &'static str = "fy";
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
    fn leaf_ref_and_non_clone_val_comparisons_and_negations_work() {
        type IsFyStr = EqRefFork<Id, Always<Const<FyPrefix>>>;

        assert_same_type::<Not<EqRef>, NeRef>();
        assert_same_type::<Not<NeRef>, EqRef>();
        assert_same_type::<Not<LtRef>, GeRef>();
        assert_same_type::<Not<GeRef>, LtRef>();
        assert_same_type::<Not<LeRef>, GtRef>();
        assert_same_type::<Not<GtRef>, LeRef>();

        assert_ref_pred::<IsFyStr, str>();
        assert_same_type::<Not<IsFyStr>, NeRefFork<Id, Always<Const<FyPrefix>>>>();

        let static_s: &'static str = "fy";
        {
            let local_arr = *b"gz";
            let local_s = core::str::from_utf8(&local_arr).unwrap_or("");
            assert_eq!(CmpRef::call((static_s, local_s)), Ordering::Less);
            assert!(LtRef::call((static_s, local_s)));
            assert!(LeRef::call((static_s, local_s)));
            assert!(NeRef::call((static_s, local_s)));
            assert!(!EqRef::call((static_s, local_s)));
            assert!(!GtRef::call((static_s, local_s)));
            assert!(!GeRef::call((static_s, local_s)));
            assert!(!IsFyStr::call(local_s));
            assert!(<Not<IsFyStr>>::call(local_s));
        }
        assert!(IsFyStr::call(static_s));

        // Native zero-cost cross-integer pure reference comparison (does not rely on std `u8 == i128`)
        assert!(EqRef::call((&0_u8, &0_i128)));
        assert!(LtRef::call((&-1_i8, &0_u8)));
        assert_eq!(CmpRef::call((&u128::MAX, &i128::MAX)), Ordering::Greater);

        assert_same_type::<Not<EqVal>, NeVal>();
        assert_same_type::<Not<LtVal>, GeVal>();
        assert_same_type::<Not<GtVal>, LeVal>();

        assert_eq!(
            CmpVal::call((NonCloneOrd(3), NonCloneOrd(5))),
            Ordering::Less
        );
        assert!(LtVal::call((NonCloneOrd(3), NonCloneOrd(5))));
        assert!(GeVal::call((NonCloneOrd(5), NonCloneOrd(5))));
        assert!(EqVal::call((NonCloneOrd(7), NonCloneOrd(7))));
        assert!(NeVal::call((NonCloneOrd(7), NonCloneOrd(8))));
        assert!(LeVal::call((NonCloneOrd(4), NonCloneOrd(4))));
        assert!(GtVal::call((NonCloneOrd(9), NonCloneOrd(4))));
    }

    #[test]
    fn pair_fork_and_const_comparisons_with_nested_subsets_work() {
        type StrictlyIncreasingPair = LtRefFork<Proj<0>, Proj<1>>;
        type Gt10 = GtConst<Const<U8<10>>>;
        type Le10 = LeConst<Const<U8<10>>>;
        type PosScore = Subset<GtConst<Const<ScoreConst<0>>>, Score>;
        type DirectNestedLt100 = LtConst<Const<ScoreConst<100>>>;
        type ExplicitPeelLt100 = Then<AsBase, DirectNestedLt100>;

        assert_ref_pred::<StrictlyIncreasingPair, (u32, u32)>();
        assert_same_type::<Not<StrictlyIncreasingPair>, GeRefFork<Proj<0>, Proj<1>>>();
        assert!(StrictlyIncreasingPair::call(&(10_u32, 20_u32)));
        assert!(!StrictlyIncreasingPair::call(&(20_u32, 20_u32)));
        assert!(<Not<StrictlyIncreasingPair>>::call(&(20_u32, 20_u32)));
        assert_eq!(
            CmpRefFork::<Proj<0>, Proj<1>>::call(&(5_u8, 5_u8)),
            Ordering::Equal
        );

        assert_same_type::<Not<EqPair<Proj<0>, Proj<1>>>, NePair<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<LtPair<Proj<0>, Proj<1>>>, GePair<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<LePair<Proj<0>, Proj<1>>>, GtPair<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<EqFork<Proj<0>, Proj<1>>>, NeFork<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<LtFork<Proj<0>, Proj<1>>>, GeFork<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<LeFork<Proj<0>, Proj<1>>>, GtFork<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<EqRefPair<Proj<0>, Proj<1>>>, NeRefPair<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<LtRefPair<Proj<0>, Proj<1>>>, GeRefPair<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<LeRefPair<Proj<0>, Proj<1>>>, GtRefPair<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<EqRefFork<Proj<0>, Proj<1>>>, NeRefFork<Proj<0>, Proj<1>>>();
        assert_same_type::<Not<LeRefFork<Proj<0>, Proj<1>>>, GtRefFork<Proj<0>, Proj<1>>>();

        assert!(LtFork::<Proj<0>, Proj<1>>::call((1_u8, 2_u8)));
        assert_eq!(
            CmpFork::<Proj<0>, Proj<1>>::call((2_u8, 1_u8)),
            Ordering::Greater
        );
        assert_eq!(
            CmpPair::<Proj<0>, Proj<0>>::call(((1_u8, 9_u8), (2_u8, 0_u8))),
            Ordering::Less
        );
        assert_eq!(
            CmpRefPair::<Proj<0>, Proj<0>>::call((&(3_u8, 0_u8), &(3_u8, 9_u8))),
            Ordering::Equal
        );

        assert_ref_pred::<Gt10, u8>();
        assert_same_type::<Not<Gt10>, Le10>();
        assert_same_type::<Not<EqConst<Const<U8<0>>>>, NeConst<Const<U8<0>>>>();
        assert_same_type::<Not<LtConst<Const<U8<5>>>>, GeConst<Const<U8<5>>>>();
        assert_same_type::<Not<DirectNestedLt100>, GeConst<Const<ScoreConst<100>>>>();
        assert_same_type::<Not<ExplicitPeelLt100>, Then<AsBase, GeConst<Const<ScoreConst<100>>>>>();

        assert!(Gt10::call(&15_u8));
        assert!(!Gt10::call(&10_u8));
        assert!(<Not<Gt10>>::call(&10_u8));
        assert_eq!(CmpConst::<Const<U8<10>>>::call(&10_u8), Ordering::Equal);

        // With zero unwrapping macros, both DirectNestedLt100 and ExplicitPeelLt100 support nested PosScore directly!
        assert_ref_pred::<DirectNestedLt100, PosScore>();
        assert_ref_pred::<ExplicitPeelLt100, PosScore>();
        let pos: PosScore = Subset::try_from_val(Score(42)).expect("42 > 0");
        assert!(DirectNestedLt100::call(&pos));
        assert!(!<Not<DirectNestedLt100>>::call(&pos));
        assert!(ExplicitPeelLt100::call(&pos));
        assert_eq!(CmpRef::call((&pos, &Score(42))), Ordering::Equal);
        assert_eq!(CmpRef::call((&Score(100), &pos)), Ordering::Greater);
    }
}
