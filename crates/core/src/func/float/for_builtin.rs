//! IEEE 754 bit-field classification predicate implementations for Rust built-in floating-point types (`f32` / `f64`).

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;

use super::{IsInfinite, IsInt, IsNaN, IsSignBitNeg, IsSignBitPos};

macro_rules! impl_raw_float_preds {
    ($($F:ty : $abs:expr, $inf:expr, $sign:expr, $mbits:expr, $bias:expr, $max_exp:expr, $mmask:expr),+ $(,)?) => {
        $(
            // SAFETY: Bitwise `NaN` check on primitive floats terminates without side effects and automatically covers raw floats and arbitrary `Subset` layers via `HasBase`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $F>> BaseFunc<IsNaN, &'a C> for $F {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().to_bits() & $abs) > $inf
                }
            }

            // SAFETY: Bitwise `±inf` check on primitive floats terminates without side effects and automatically covers arbitrary `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $F>> BaseFunc<IsInfinite, &'a C> for $F {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().to_bits() & $abs) == $inf
                }
            }

            // SAFETY: Reading the top sign bit terminates without side effects, is strictly complementary to `IsSignBitPos`, and automatically covers arbitrary `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $F>> BaseFunc<IsSignBitNeg, &'a C> for $F {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().to_bits() & $sign) != 0
                }
            }

            // SAFETY: Strictly complementary to `IsSignBitNeg` across all IEEE 754 bit patterns and `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $F>> BaseFunc<IsSignBitPos, &'a C> for $F {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().to_bits() & $sign) == 0
                }
            }

            // SAFETY: Checking canonical mathematical integrality via exponent and mantissa bitmasks terminates without side effects and automatically covers arbitrary `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $F>> BaseFunc<IsInt, &'a C> for $F {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const {
                        assert!(($abs as u64 >> $mbits) <= (u32::MAX as u64));
                    }
                    let bits = x.as_base().to_bits();
                    let abs = bits & $abs;
                    #[allow(clippy::cast_possible_truncation)]
                    let exp_bits = (abs >> $mbits) as u32;
                    bits == 0 || (($bias..$max_exp).contains(&exp_bits) && {
                        let exp = exp_bits.wrapping_sub($bias);
                        exp >= $mbits || (abs & $mmask.wrapping_shr(exp)) == 0
                    })
                }
            }
        )+
    };
}

impl_raw_float_preds!(
    f32: 0x7FFF_FFFF_u32, 0x7F80_0000_u32, 0x8000_0000_u32, 23_u32, 127_u32, 255_u32, 0x007F_FFFF_u32,
    f64: 0x7FFF_FFFF_FFFF_FFFF_u64, 0x7FF0_0000_0000_0000_u64, 0x8000_0000_0000_0000_u64, 52_u32, 1023_u32, 2047_u32, 0x000F_FFFF_FFFF_FFFF_u64,
);

#[cfg(test)]
mod tests {
    use crate::func::cmp::{Eq0, Ne0};
    use crate::func::float::{
        IsCanonical, IsInfinite, IsInt, IsNaN, IsNegZero, IsPosZero, IsRat, IsSignBitNeg,
        IsSignBitPos,
    };
    use crate::func::logic::OrFork;
    use crate::pure::func::PureFunc;
    use crate::pure::pred::Not;
    use crate::subset::float::CanonicalF32;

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
    fn float_four_way_partition_and_de_morgan_negations_work() {
        assert_same_type::<Not<IsSignBitNeg>, IsSignBitPos>();
        assert_same_type::<Not<IsNegZero>, OrFork<Ne0, IsSignBitPos>>();
        assert_same_type::<Not<IsPosZero>, OrFork<Ne0, IsSignBitNeg>>();
        assert_same_type::<Not<IsCanonical>, OrFork<IsNegZero, IsNaN>>();
        assert_same_type::<Not<IsRat>, OrFork<OrFork<IsNegZero, IsNaN>, IsInfinite>>();

        let samples_f32 = [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -2.5,
            f32::MIN_POSITIVE,
            1.0e-40,
            16_777_216.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
        ];

        for &x in &samples_f32 {
            let count = usize::from(IsRat::call(&x))
                + usize::from(IsNaN::call(&x))
                + usize::from(IsInfinite::call(&x))
                + usize::from(IsNegZero::call(&x));
            assert_eq!(count, 1);
            assert_eq!(Eq0::call(&x), x == 0.0);
            assert_eq!(IsNaN::call(&x), x.is_nan());
            assert_eq!(IsInfinite::call(&x), x.is_infinite());
            assert_eq!(IsSignBitNeg::call(&x), x.is_sign_negative());
            assert_eq!(
                IsCanonical::call(&x),
                IsRat::call(&x) || IsInfinite::call(&x)
            );
            assert_eq!(<Not<IsCanonical>>::call(&x), !IsCanonical::call(&x));
            assert_eq!(<Not<IsRat>>::call(&x), !IsRat::call(&x));
        }

        assert!(IsPosZero::call(&0.0_f64));
        assert!(!IsPosZero::call(&(-0.0_f64)));
        assert!(IsNegZero::call(&(-0.0_f64)));
        assert!(IsInt::call(&0.0_f64));
        assert!(!IsInt::call(&(-0.0_f64)));
        assert!(IsInt::call(&(-42.0_f64)));
        assert!(!IsInt::call(&0.25_f64));
        assert!(!IsInt::call(&1.5_f64));
        assert!(!IsInt::call(&f64::INFINITY));
        assert!(!IsInt::call(&f64::NAN));

        let canon_inf: CanonicalF32 =
            CanonicalF32::try_from_val(f32::INFINITY).expect("+inf is canonical");
        assert!(IsInfinite::call(&canon_inf));

        // Boundary bit patterns: signaling NaN (quiet bit = 0), smallest subnormal (ULP LSB = 1), and `2^23` / `2^52` mantissa integer precision boundaries
        let snan_f32 = f32::from_bits(0x7F80_0001);
        let min_sub_f32 = f32::from_bits(1);
        assert!(IsNaN::call(&snan_f32));
        assert!(!IsCanonical::call(&snan_f32));
        assert!(!IsInt::call(&snan_f32));
        assert!(IsRat::call(&min_sub_f32));
        assert!(!IsInt::call(&min_sub_f32));
        assert!(IsInt::call(&8_388_607.0_f32)); // 2^23 - 1
        assert!(IsInt::call(&8_388_608.0_f32)); // 2^23
        assert!(!IsInt::call(&8_388_607.5_f32)); // 2^23 - 0.5 (still has fractional part)

        let snan_f64 = f64::from_bits(0x7FF0_0000_0000_0001);
        let min_sub_f64 = f64::from_bits(1);
        assert!(IsNaN::call(&snan_f64));
        assert!(!IsCanonical::call(&snan_f64));
        assert!(IsRat::call(&min_sub_f64));
        assert!(!IsInt::call(&min_sub_f64));
        assert!(IsInt::call(&4_503_599_627_370_495.0_f64)); // 2^52 - 1
        assert!(IsInt::call(&4_503_599_627_370_496.0_f64)); // 2^52
        assert!(!IsInt::call(&4_503_599_627_370_495.5_f64)); // 2^52 - 0.5
    }
}
