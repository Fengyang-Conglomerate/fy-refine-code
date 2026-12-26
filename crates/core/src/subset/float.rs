//! Progressive IEEE 754 floating-point refinement subsets: canonical totally ordered floats ([`CanonicalF32`] / [`CanonicalF64`]), finite rational floats ([`RationalF32`] / [`RationalF64`]), exact mathematical integer floats ([`IntegerF32`] / [`IntegerF64`]), monotonic inheritance marker traits, and compile-time canonical float literal carriers ([`CanonicalF32Bits`] / [`CanonicalF64Bits`]).
//!
//! # Three-Tier Canonical Float Subsets with Unbounded Monotonic Inheritance
//!
//! Primitive `f32` / `f64` do not implement [`BaseEq`] / [`BaseOrd`] / [`BaseHash`] due to `NaN` and the dual zero representations `+0.0 == -0.0`.
//! This module defines recursive monotonic inheritance marker traits ([`HasCanonicalF32`] / [`HasRationalF32`] / [`HasIntegerF32`] and their `F64` counterparts)
//! that cover **nested three-tier subsets**, **flattened `Subset<IsRat, f*>` / `Subset<IsInt, f*>`**, and **arbitrarily deep outer `Subset` layers with custom predicates**,
//! ensuring that any further outer refinement (e.g. `Subset::<Gt0, _>::try_from_val(odd_int_f32)`) losslessly retains float comparison and parity capabilities:
//!
//! | Tier Alias | Refinement Definition | Monotonic Marker | Core Capabilities Unlocked (Inherited by All Outer `Subset` Layers) |
//! | :--- | :--- | :--- | :--- |
//! | [`CanonicalF32`] / [`CanonicalF64`] | `Subset<IsCanonical, f32/f64>` | [`HasCanonicalF32`] / [`HasCanonicalF64`] | [`BaseEq`]/[`PureEq`](crate::pure::cmp::PureEq), [`BaseOrd`]/[`PureOrd`](crate::pure::cmp::PureOrd), [`BaseHash`]/[`PureHash`](crate::pure::hash::PureHash), [`Cmp0`], [`Lt0`]..[`Gt0`] |
//! | [`RationalF32`] / [`RationalF64`] | `Subset<Not<IsInfinite>, CanonicalF*>` | [`HasRationalF32`] / [`HasRationalF64`] | Finite dyadic rational proof (also covers flattened `Subset<IsRat, f*>`) |
//! | [`IntegerF32`] / [`IntegerF64`] | `Subset<IsInt, RationalF*>` | [`HasIntegerF32`] / [`HasIntegerF64`] | Canonical mathematical integer proof (also covers flattened `Subset<IsInt, f*>`), unlocking [`IsEven`] `<->` [`IsOdd`] |
//!
//! > **Nominal trait boundary note**: Flattened `Subset<IsRat, f*>` directly implements [`HasRationalF32`] / [`HasRationalF64`]; however, calling `promise_into_swap_and()` on it
//! > produces `Subset<AndFork<Not<IsInfinite>, IsCanonical>, f*>`, which is a distinct nominal type and does not automatically match that marker.
//! > Before composing further logical refinements, convert to the nested [`RationalF32`] / [`RationalF64`] via `promise_into_nest_first_inner()`.

use core::cmp::Ordering;
use core::hash::{Hash, Hasher};

use crate::func::cmp::{Cmp0, Ge0, Gt0, Le0, Lt0};
use crate::func::constant::ConstVal;
use crate::func::float::{IsCanonical, IsInfinite, IsInt, IsRat};
use crate::func::int::{IsEven, IsOdd};
use crate::pure::cmp::{BaseEq, BaseOrd};
use crate::pure::func::BaseFunc;
use crate::pure::hash::BaseHash;
use crate::pure::pred::{Not, PredOnView};
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;
use crate::subset::Subset;

/// Canonical totally ordered single-precision float subset: excludes all `NaN` values and `-0.0` (retaining unique `+0.0`, finite numbers, and `±inf`).
///
/// ```
/// use fy_refine_core::subset::float::{CanonicalF32, IntegerF32, RationalF32};
/// use fy_refine_core::func::int::IsOdd;
/// use fy_refine_core::subset::Subset;
///
/// assert!(CanonicalF32::try_from_val(f32::NAN).is_err());
/// assert!(CanonicalF32::try_from_val(-0.0_f32).is_err());
/// let c = CanonicalF32::try_from_val(3.0_f32).expect("canonical");
/// let r = RationalF32::try_from_val(c).expect("finite rational");
/// let i = IntegerF32::try_from_val(r).expect("exact integer");
/// let odd: Subset<IsOdd, IntegerF32> = Subset::try_from_val(i).expect("3 is odd");
/// assert_eq!(odd, c);
/// ```
pub type CanonicalF32 = Subset<IsCanonical, f32>;

/// Canonical totally ordered double-precision float subset: excludes all `NaN` values and `-0.0` (retaining unique `+0.0`, finite numbers, and `±inf`).
pub type CanonicalF64 = Subset<IsCanonical, f64>;

/// Canonical finite rational single-precision float subset: extends [`CanonicalF32`] by excluding `±inf`.
pub type RationalF32 = Subset<Not<IsInfinite>, CanonicalF32>;

/// Canonical finite rational double-precision float subset: extends [`CanonicalF64`] by excluding `±inf`.
pub type RationalF64 = Subset<Not<IsInfinite>, CanonicalF64>;

/// Canonical mathematical integer single-precision float subset: extends [`RationalF32`] by excluding nonzero fractional parts (retaining `+0.0`, `±1.0`, `±2.0`, ...).
///
/// **Precision note**: IEEE 754 `f32` values above `2^24` (16,777,216) have ULP ≥ 2, so they are all exact even integers mathematically, though adding or subtracting `1.0` will round.
pub type IntegerF32 = Subset<IsInt, RationalF32>;

/// Canonical mathematical integer double-precision float subset: extends [`RationalF64`] by excluding nonzero fractional parts (retaining `+0.0`, `±1.0`, `±2.0`, ...).
///
/// **Precision note**: IEEE 754 `f64` values above `2^53` (9,007,199,254,740,992) have ULP ≥ 2, so they are all exact even integers mathematically, though adding or subtracting `1.0` will round.
pub type IntegerF64 = Subset<IsInt, RationalF64>;

mod sealed {
    use crate::pure::pred::PredOnView;
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    pub trait Sealed {}
    impl<P: PredOnView<C>, C: ?Sized + HasView> Sealed for Subset<P, C> {}
}

macro_rules! impl_canonical_float {
    ($(
        $Canon:ident, $Rat:ident, $IntF:ident ($Raw:ty),
        $HasCanon:ident, $HasRat:ident, $HasInt:ident,
        $(#[$lit_meta:meta])* $BitsCarrier:ident : $BitsTy:ty => ($abs_mask:expr, $inf_bits:expr, $sign_mask:expr, $mbits:expr, $bias:expr, $mmask:expr)
    ),+ $(,)?) => {
        $(
            /// Monotonic inheritance marker covering all canonical float subsets excluding `NaN` and `-0.0`, plus any outer [`Subset`] layers.
            ///
            /// # Safety
            ///
            /// Implementors must guarantee that the underlying float value strictly excludes all `NaN` and `-0.0` bit patterns in its pure observation view.
            pub unsafe trait $HasCanon: sealed::Sealed + HasBase<Base = $Raw> + HasView {}

            /// Monotonic inheritance marker covering all finite rational float subsets excluding `NaN`, `-0.0`, and `±inf`, plus any outer [`Subset`] layers.
            ///
            /// # Safety
            ///
            /// Implementors must guarantee that the underlying float value further excludes `±inf` beyond canonical float invariants.
            pub unsafe trait $HasRat: $HasCanon {}

            /// Monotonic inheritance marker covering all canonical mathematical integer float subsets, plus any outer [`Subset`] layers.
            ///
            /// # Safety
            ///
            /// Implementors must guarantee that the underlying float value is a finite canonical mathematical integer (zero fractional part).
            pub unsafe trait $HasInt: $HasRat {}

            // SAFETY: Base case 1: nested tier-1 `CanonicalF*` excludes `NaN` and `-0.0` via `IsCanonical`.
            unsafe impl $HasCanon for $Canon {}

            // SAFETY: Base case 2: flattened `Subset<IsRat, f*>` excludes `NaN`, `-0.0`, and `±inf`.
            unsafe impl $HasCanon for Subset<IsRat, $Raw> {}
            // SAFETY: Same as above.
            unsafe impl $HasRat for Subset<IsRat, $Raw> {}

            // SAFETY: Base case 3: flattened `Subset<IsInt, f*>` excludes `NaN`, `-0.0`, `±inf`, and nonzero fractional parts.
            unsafe impl $HasCanon for Subset<IsInt, $Raw> {}
            // SAFETY: Same as above.
            unsafe impl $HasRat for Subset<IsInt, $Raw> {}
            // SAFETY: Same as above.
            unsafe impl $HasInt for Subset<IsInt, $Raw> {}

            // SAFETY: Base case 4: `Subset<IsInt, CanonicalF*>` further excludes `±inf` and nonzero fractional parts via `IsInt`.
            unsafe impl $HasRat for Subset<IsInt, $Canon> {}
            // SAFETY: Same as above.
            unsafe impl $HasInt for Subset<IsInt, $Canon> {}

            // SAFETY: Inductive step: wrapping in any outer `Subset<P, C>` only narrows the domain, monotonically preserving canonical/rational/integer float invariants.
            unsafe impl<P: PredOnView<C>, C: ?Sized + $HasCanon> $HasCanon for Subset<P, C> {}

            // SAFETY: `RationalF*` further excludes `±inf` beyond `CanonicalF*`.
            unsafe impl $HasRat for $Rat {}
            // SAFETY: Outer `Subset` layers monotonically inherit the rational float invariant.
            unsafe impl<P: PredOnView<C>, C: ?Sized + $HasRat> $HasRat for Subset<P, C> {}

            // SAFETY: `IntegerF*` further excludes nonzero fractional parts beyond `RationalF*`.
            unsafe impl $HasInt for $IntF {}
            // SAFETY: Outer `Subset` layers monotonically inherit the integer float invariant.
            unsafe impl<P: PredOnView<C>, C: ?Sized + $HasInt> $HasInt for Subset<P, C> {}

            // SAFETY: `$HasCanon` statically excludes all `NaN` and `-0.0`, so every value has a unique IEEE 754 bit pattern and bitwise equality satisfies single-representation Leibniz equivalence.
            unsafe impl<L, R> BaseEq<$Raw, L, R> for $Raw
            where
                L: ?Sized + $HasCanon,
                R: ?Sized + $HasCanon,
            {
                #[inline]
                fn eq(lhs: &L, rhs: &R) -> bool {
                    lhs.as_base().to_bits() == rhs.as_base().to_bits()
                }
            }

            // SAFETY: Without `NaN` or `-0.0`, `total_cmp` matches the real number order as a strict total order, with `Equal` iff bit patterns match.
            unsafe impl<L, R> BaseOrd<$Raw, L, R> for $Raw
            where
                L: ?Sized + $HasCanon,
                R: ?Sized + $HasCanon,
            {
                #[inline]
                fn cmp(lhs: &L, rhs: &R) -> Ordering {
                    lhs.as_base().total_cmp(rhs.as_base())
                }
            }

            // SAFETY: `to_bits().hash(state)` always terminates with no side effects and is strictly congruent with bitwise equality.
            unsafe impl<C: ?Sized + $HasCanon> BaseHash<C> for $Raw {
                #[inline]
                fn hash<H: Hasher>(input: &C, state: &mut H) {
                    input.as_base().to_bits().hash(state);
                }
            }

            // SAFETY: With `NaN` and `-0.0` excluded, `+0.0` has unique bit pattern `0`, and signed two's-complement comparison of IEEE 754 bits against `0` matches the real order against zero.
            unsafe impl<'a, C: ?Sized + $HasCanon> BaseFunc<Cmp0, &'a C> for $Raw {
                type Output = Ordering;
                #[inline]
                fn call(x: &'a C) -> Ordering {
                    x.as_base().to_bits().cast_signed().cmp(&0)
                }
            }

            // SAFETY: With `NaN` and `-0.0` excluded, `cast_signed() < 0` iff the value is strictly less than `+0.0`, strictly complementary to `Ge0`.
            unsafe impl<'a, C: ?Sized + $HasCanon> BaseFunc<Lt0, &'a C> for $Raw {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().to_bits().cast_signed() < 0
                }
            }

            // SAFETY: Strictly complementary to `Lt0`.
            unsafe impl<'a, C: ?Sized + $HasCanon> BaseFunc<Ge0, &'a C> for $Raw {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().to_bits().cast_signed() >= 0
                }
            }

            // SAFETY: With `NaN` and `-0.0` excluded, `cast_signed() <= 0` iff the value is less than or equal to `+0.0`, strictly complementary to `Gt0`.
            unsafe impl<'a, C: ?Sized + $HasCanon> BaseFunc<Le0, &'a C> for $Raw {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().to_bits().cast_signed() <= 0
                }
            }

            // SAFETY: Strictly complementary to `Le0`.
            unsafe impl<'a, C: ?Sized + $HasCanon> BaseFunc<Gt0, &'a C> for $Raw {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().to_bits().cast_signed() > 0
                }
            }

            // SAFETY: Every `$HasInt` value is a canonical mathematical integer (`+0.0`, `±1.0`, `±2.0`, ...); testing the least significant integer bit from the IEEE 754 exponent and implicit leading mantissa bit always terminates without side effects and partitions cleanly with `IsOdd`.
            unsafe impl<'a, C: ?Sized + $HasInt> BaseFunc<IsEven, &'a C> for $Raw {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const {
                        assert!(($abs_mask as u64 >> $mbits) <= (u32::MAX as u64));
                    }
                    let bits = x.as_base().to_bits();
                    let abs = bits & $abs_mask;
                    debug_assert!(
                        bits == 0
                            || (abs < $inf_bits
                                && bits != $sign_mask
                                && (abs >> $mbits) >= ($bias as $BitsTy)),
                        "HasInteger float invariant violated: value is not a canonical integer"
                    );
                    #[allow(clippy::cast_possible_truncation)]
                    let exp = ((abs >> $mbits) as u32).wrapping_sub($bias);
                    let sig = (abs & $mmask) | (1 << $mbits);
                    bits == 0 || exp > $mbits || (sig.wrapping_shr($mbits.wrapping_sub(exp)) & 1) == 0
                }
            }

            // SAFETY: Strictly complementary to `IsEven` over the canonical mathematical integer domain `$HasInt`.
            unsafe impl<'a, C: ?Sized + $HasInt> BaseFunc<IsOdd, &'a C> for $Raw {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    !<$Raw as BaseFunc<IsEven, &'a C>>::call(x)
                }
            }

            $(#[$lit_meta])*
            #[derive(Debug)]
            pub struct $BitsCarrier<const BITS: $BitsTy>(());

            impl<const BITS: $BitsTy> ConstVal for $BitsCarrier<BITS> {
                type Value = $Canon;

                const VAL: $Canon = {
                    assert!(
                        (BITS & $abs_mask) <= $inf_bits && BITS != $sign_mask,
                        "canonical float literal bits must not represent NaN or -0.0"
                    );
                    // SAFETY: The compile-time assertion above excludes all `NaN` bit patterns (`abs > inf`) and `-0.0` (`BITS == sign_mask`),
                    // matching `IsCanonical` exactly, and primitive float scalars have no interior mutability.
                    unsafe { Subset::from_val_unchecked(<$Raw>::from_bits(BITS)) }
                };
            }
        )+
    };
}

impl_canonical_float!(
    CanonicalF32, RationalF32, IntegerF32(f32),
    HasCanonicalF32, HasRationalF32, HasIntegerF32,
    /// Compile-time IEEE 754 bit-pattern literal carrier for [`CanonicalF32`] (prefer `CanonicalF32Bits<{ 1.0_f32.to_bits() }>`; `NaN` or `-0.0` bit patterns fail at compile time with `E0080`).
    ///
    /// ```compile_fail,E0080
    /// use fy_refine_core::func::constant::ConstVal;
    /// use fy_refine_core::subset::float::{CanonicalF32, CanonicalF32Bits};
    ///
    /// const _: CanonicalF32 = <CanonicalF32Bits<{ (-0.0_f32).to_bits() }> as ConstVal>::VAL;
    /// ```
    ///
    /// ```compile_fail,E0080
    /// use fy_refine_core::func::constant::ConstVal;
    /// use fy_refine_core::subset::float::{CanonicalF32, CanonicalF32Bits};
    ///
    /// const _: CanonicalF32 = <CanonicalF32Bits<{ f32::NAN.to_bits() }> as ConstVal>::VAL;
    /// ```
    CanonicalF32Bits: u32 => (0x7FFF_FFFF_u32, 0x7F80_0000_u32, 0x8000_0000_u32, 23_u32, 127_u32, 0x007F_FFFF_u32),
    CanonicalF64, RationalF64, IntegerF64(f64),
    HasCanonicalF64, HasRationalF64, HasIntegerF64,
    /// Compile-time IEEE 754 bit-pattern literal carrier for [`CanonicalF64`] (prefer `CanonicalF64Bits<{ 1.0_f64.to_bits() }>`; `NaN` or `-0.0` bit patterns fail at compile time with `E0080`).
    CanonicalF64Bits: u64 => (
        0x7FFF_FFFF_FFFF_FFFF_u64,
        0x7FF0_0000_0000_0000_u64,
        0x8000_0000_0000_0000_u64,
        52_u32,
        1023_u32,
        0x000F_FFFF_FFFF_FFFF_u64
    ),
);

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::collections::BTreeSet;
    use core::cmp::Ordering;

    use crate::func::cmp::{Cmp0, Eq0, Ge0, GeConst, Gt0, GtConst, Le0, LeConst, Lt0, Ne0};
    use crate::func::constant::Const;
    use crate::func::float::{
        IsInfinite, IsInt, IsNaN, IsNegZero, IsRat, IsSignBitNeg, IsSignBitPos,
    };
    use crate::func::int::{IsEven, IsOdd};
    use crate::func::logic::{AndFork, OrFork};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::Not;
    use crate::subset::Subset;

    use super::{
        CanonicalF32, CanonicalF32Bits, CanonicalF64, CanonicalF64Bits, IntegerF32, IntegerF64,
        RationalF32, RationalF64,
    };

    #[test]
    fn canonical_rational_integer_hierarchy_flat_subsets_and_deep_nesting_work() {
        let neg_zero_err: Subset<OrFork<IsNegZero, IsNaN>, f32> =
            CanonicalF32::try_from_val(-0.0_f32)
                .expect_err("-0.0 must be rejected")
                .into_subset();
        assert!(neg_zero_err.as_inner().is_sign_negative());

        let nan_err = CanonicalF32::try_from_val(f32::NAN).expect_err("NaN must be rejected");
        assert!(nan_err.as_inner().is_nan());

        let pos_inf: CanonicalF32 =
            CanonicalF32::try_from_val(f32::INFINITY).expect("+inf is canonical");
        let inf_rejected: Subset<IsInfinite, CanonicalF32> =
            Subset::<Not<IsInfinite>, _>::try_from_val(pos_inf)
                .expect_err("+inf is not rational")
                .into_subset();
        assert_eq!(*inf_rejected.as_base(), f32::INFINITY);

        // Flattened `Subset<IsRat, f32>`, `Subset<IsInt, f32>`, and skipped-tier `Subset<IsInt, CanonicalF32>` directly unlock Ord/Eq/Hash/Gt0/IsEven/IsOdd.
        let flat_rat: Subset<IsRat, f32> = Subset::try_from_val(0.5_f32).expect("0.5 is rational");
        assert!(Gt0::call(&flat_rat));
        let flat_int: Subset<IsInt, f32> = Subset::try_from_val(-3.0_f32).expect("-3.0 is int");
        assert!(IsOdd::call(&flat_int));
        assert!(!IsEven::call(&flat_int));
        assert!(flat_int < flat_rat);

        let direct_int_from_canon: Subset<IsInt, CanonicalF32> =
            Subset::try_from_val(CanonicalF32::try_from_val(6.0_f32).expect("6.0"))
                .expect("6.0 is int");
        assert!(IsEven::call(&direct_int_from_canon));
        assert!(Gt0::call(&direct_int_from_canon));

        let rat_half: RationalF32 = flat_rat.promise_into_nest_first_inner();
        let non_int_err =
            Subset::<IsInt, _>::try_from_val(rat_half).expect_err("0.5 is not integer");
        assert_eq!(*non_int_err.as_base(), 0.5_f32);

        let pos_zero_canon: CanonicalF32 =
            CanonicalF32::try_from_val(0.0_f32).expect("+0.0 is canonical");
        let rat_two: RationalF32 = Subset::<IsRat, f32>::try_from_val(2.0_f32)
            .expect("2.0 is rational")
            .promise_into_nest_first_inner();
        let int_two: IntegerF32 = Subset::try_from_val(rat_two).expect("2.0 is integer");
        let rat_neg_three: RationalF32 = Subset::<IsRat, f32>::try_from_val(-3.0_f32)
            .expect("-3.0 is rational")
            .promise_into_nest_first_inner();
        let int_neg_three: IntegerF32 =
            Subset::try_from_val(rat_neg_three).expect("-3.0 is integer");
        assert!(!IsNaN::call(&pos_zero_canon));
        assert!(!IsInfinite::call(&rat_half));
        assert!(IsInt::call(&int_two));
        assert!(IsSignBitPos::call(&int_two));
        assert!(IsSignBitNeg::call(&int_neg_three));

        // Cross-layer total ordering comparison (including 4-layer and flattened subsets).
        assert!(int_neg_three < pos_zero_canon);
        assert!(pos_zero_canon < rat_half);
        assert!(rat_half < int_two);
        assert!(int_two < inf_rejected);
        assert_eq!(int_two, CanonicalF32::try_from_val(2.0_f32).expect("2.0"));

        // Monotonic inheritance through 4th and 5th nested layers: `IntegerF32 -> Subset<IsOdd, IntegerF32> -> Subset<Gt0, ...>`.
        let rat_three: RationalF32 = Subset::<IsRat, f32>::try_from_val(3.0_f32)
            .expect("rat")
            .promise_into_nest_first_inner();
        let int_three: IntegerF32 = Subset::try_from_val(rat_three).expect("int");
        let odd_three: Subset<IsOdd, IntegerF32> =
            Subset::try_from_val(int_three).expect("3.0 is odd");
        let pos_odd_three: Subset<Gt0, Subset<IsOdd, IntegerF32>> =
            Subset::try_from_val(odd_three).expect("3.0 > 0");
        assert_eq!(Cmp0::call(&pos_odd_three), Ordering::Greater);
        assert!(IsOdd::call(&pos_odd_three));
        assert_eq!(*pos_odd_three.as_base(), 3.0_f32);

        let flat_rat_again: Subset<IsRat, f32> = rat_half.promise_into_flatten_inner_first();
        let nested_rat_back: RationalF32 = flat_rat_again.promise_into_nest_first_inner();
        assert_eq!(nested_rat_back, rat_half);

        let mut rat_btree = BTreeSet::new();
        rat_btree.insert(rat_two);
        let lookup_canon: CanonicalF32 = CanonicalF32::try_from_val(2.0_f32).expect("2.0");
        assert!(rat_btree.contains(&lookup_canon));

        let mut int_btree = BTreeSet::new();
        int_btree.insert(int_two);
        int_btree.insert(int_neg_three);
        assert!(int_btree.contains(&rat_two));

        let rat64_four: RationalF64 = Subset::<IsRat, f64>::try_from_val(4.0_f64)
            .expect("4.0 is rational")
            .promise_into_nest_first_inner();
        let int64_four: IntegerF64 = Subset::try_from_val(rat64_four).expect("4.0 is integer");
        assert_eq!(
            int64_four,
            CanonicalF64::try_from_val(4.0_f64).expect("4.0")
        );
    }

    #[test]
    fn canonical_float_const_literals_enable_interval_and_sign_refinements() {
        type PosOddF32 = Subset<
            GtConst<Const<CanonicalF32Bits<{ 0.0_f32.to_bits() }>>>,
            Subset<IsOdd, IntegerF32>,
        >;
        type UnitIntervalF64 = Subset<
            AndFork<
                GeConst<Const<CanonicalF64Bits<{ 0.0_f64.to_bits() }>>>,
                LeConst<Const<CanonicalF64Bits<{ 1.0_f64.to_bits() }>>>,
            >,
            RationalF64,
        >;

        let rat_three: RationalF32 = Subset::<IsRat, f32>::try_from_val(3.0_f32)
            .expect("rat")
            .promise_into_nest_first_inner();
        let three: IntegerF32 = Subset::try_from_val(rat_three).expect("int");
        let odd_three: Subset<IsOdd, IntegerF32> = Subset::try_from_val(three).expect("3.0 is odd");
        let pos_odd_three: PosOddF32 = Subset::try_from_val(odd_three).expect("3.0 > +0.0");
        assert_eq!(*pos_odd_three.as_base(), 3.0_f32);

        let rat_zero: RationalF32 = Subset::<IsRat, f32>::try_from_val(0.0_f32)
            .expect("rat")
            .promise_into_nest_first_inner();
        let zero_f32: IntegerF32 = Subset::try_from_val(rat_zero).expect("int");
        assert!(
            Subset::<GtConst<Const<CanonicalF32Bits<{ 0.0_f32.to_bits() }>>>, _>::try_from_val(
                zero_f32
            )
            .is_err()
        );

        let p: RationalF64 = Subset::<IsRat, f64>::try_from_val(0.75_f64)
            .expect("rat")
            .promise_into_nest_first_inner();
        let prob: UnitIntervalF64 = Subset::try_from_val(p).expect("0.75 in [0.0, 1.0]");
        let canon_075: CanonicalF64 = CanonicalF64::try_from_val(0.75_f64).expect("canon");
        assert_eq!(prob, canon_075);

        let out_of_range: RationalF64 = Subset::<IsRat, f64>::try_from_val(1.25_f64)
            .expect("rat")
            .promise_into_nest_first_inner();
        assert!(UnitIntervalF64::try_from_val(out_of_range).is_err());

        #[cfg(feature = "std")]
        {
            use std::collections::HashSet;
            let mut set = HashSet::new();
            set.insert(prob);
            let p_dup: RationalF64 = Subset::<IsRat, f64>::try_from_val(0.75_f64)
                .expect("rat")
                .promise_into_nest_first_inner();
            let prob_dup: UnitIntervalF64 = Subset::try_from_val(p_dup).expect("in [0, 1]");
            assert!(set.contains(&prob_dup));
        }

        let canon_samples = [
            (f32::NEG_INFINITY, Ordering::Less),
            (-2.5_f32, Ordering::Less),
            (-1.0e-40_f32, Ordering::Less),
            (0.0_f32, Ordering::Equal),
            (1.0e-40_f32, Ordering::Greater),
            (2.5_f32, Ordering::Greater),
            (f32::INFINITY, Ordering::Greater),
        ];
        for (raw, expected) in canon_samples {
            let c: CanonicalF32 = CanonicalF32::try_from_val(raw).expect("canonical");
            assert_eq!(Cmp0::call(&c), expected);
            assert_eq!(Eq0::call(&c), expected == Ordering::Equal);
            assert_eq!(Ne0::call(&c), expected != Ordering::Equal);
            assert_eq!(Lt0::call(&c), expected == Ordering::Less);
            assert_eq!(Ge0::call(&c), expected != Ordering::Less);
            assert_eq!(Le0::call(&c), expected != Ordering::Greater);
            assert_eq!(Gt0::call(&c), expected == Ordering::Greater);
        }

        let rat_neg_quarter: RationalF32 = Subset::<IsRat, f32>::try_from_val(-0.25_f32)
            .expect("rat")
            .promise_into_nest_first_inner();
        let nz_divisor: Subset<Ne0, RationalF32> =
            Subset::try_from_val(rat_neg_quarter).expect("non-zero divisor");
        assert_eq!(1.0_f32 / *nz_divisor.as_base(), -4.0_f32);

        let pos_int_f32: Subset<Gt0, IntegerF32> = Subset::try_from_val(three).expect("3.0 > 0");
        assert_eq!(*pos_int_f32.as_base(), 3.0_f32);
        let zero_le0: Subset<Le0, IntegerF32> = Subset::<Gt0, _>::try_from_val(zero_f32)
            .expect_err("+0.0 <= 0")
            .into_subset();
        assert_eq!(*zero_le0.as_base(), 0.0_f32);
    }

    #[test]
    fn float_mantissa_boundary_parity_works() {
        // Mantissa precision-boundary parity regression for `2^23` (`f32`) and `2^52` (`f64`):
        // `2^23 - 1` is odd, `2^23` is even, `2^23 + 1` (`exp == 23`, LSB still 1) is odd, and `2^24` (`exp == 24 > 23`) is always even.
        for (raw, expect_even) in [
            (8_388_607.0_f32, false),  // 2^23 - 1
            (8_388_608.0_f32, true),   // 2^23
            (8_388_609.0_f32, false),  // 2^23 + 1
            (16_777_216.0_f32, true),  // 2^24
            (-8_388_609.0_f32, false), // -(2^23 + 1)
        ] {
            let sub_i: Subset<IsInt, f32> = Subset::try_from_val(raw).expect("exact int f32");
            assert_eq!(IsEven::call(&sub_i), expect_even);
            assert_eq!(IsOdd::call(&sub_i), !expect_even);
        }
        for (raw, expect_even) in [
            (4_503_599_627_370_495.0_f64, false), // 2^52 - 1
            (4_503_599_627_370_496.0_f64, true),  // 2^52
            (4_503_599_627_370_497.0_f64, false), // 2^52 + 1
            (9_007_199_254_740_992.0_f64, true),  // 2^53
        ] {
            let sub_i: Subset<IsInt, f64> = Subset::try_from_val(raw).expect("exact int f64");
            assert_eq!(IsEven::call(&sub_i), expect_even);
            assert_eq!(IsOdd::call(&sub_i), !expect_even);
        }
    }
}
