//! Polymorphic zero-threshold comparison operator implementations for Rust built-in numeric types (primitive integers and raw floats).

use core::cmp::Ordering;

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;

use super::{Cmp0, Eq0, Ge0, Gt0, Le0, Lt0, Ne0};

macro_rules! impl_uint_zero_cmp {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Primitive unsigned integers have no interior mutability; comparing against `0` terminates without side effects and automatically covers arbitrary `Subset` layers via `HasBase`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Cmp0, &'a C> for $T {
                type Output = Ordering;
                #[inline]
                fn call(x: &'a C) -> Ordering {
                    x.as_base().cmp(&0)
                }
            }

            // SAFETY: Unsigned integer zero check terminates without side effects and is strictly complementary to `Ne0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Eq0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() == 0
                }
            }

            // SAFETY: Strictly complementary to `Eq0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Ne0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() != 0
                }
            }

            // SAFETY: Unsigned integers are never less than `0`, strictly complementary to always-`true` `Ge0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Lt0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    false
                }
            }

            // SAFETY: Unsigned integers are always `>= 0`, strictly complementary to `Lt0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Ge0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    true
                }
            }

            // SAFETY: For unsigned integers `<= 0` is equivalent to `== 0`, strictly complementary to `Gt0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Le0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() == 0
                }
            }

            // SAFETY: For unsigned integers `> 0` is equivalent to `!= 0`, strictly complementary to `Le0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Gt0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() != 0
                }
            }
        )+
    };
}

macro_rules! impl_sint_zero_cmp {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Primitive signed integers have no interior mutability; comparing against `0` terminates without side effects and automatically covers arbitrary `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Cmp0, &'a C> for $T {
                type Output = Ordering;
                #[inline]
                fn call(x: &'a C) -> Ordering {
                    x.as_base().cmp(&0)
                }
            }

            // SAFETY: Signed integer zero check terminates without side effects and is strictly complementary to `Ne0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Eq0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() == 0
                }
            }

            // SAFETY: Strictly complementary to `Eq0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Ne0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() != 0
                }
            }

            // SAFETY: Signed integer `< 0` terminates without side effects and is strictly complementary to `Ge0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Lt0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() < 0
                }
            }

            // SAFETY: Strictly complementary to `Lt0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Ge0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() >= 0
                }
            }

            // SAFETY: Signed integer `<= 0` terminates without side effects and is strictly complementary to `Gt0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Le0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() <= 0
                }
            }

            // SAFETY: Strictly complementary to `Le0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<Gt0, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    *x.as_base() > 0
                }
            }
        )+
    };
}

macro_rules! impl_raw_float_zero_eq {
    ($($F:ty => $abs_mask:expr),+ $(,)?) => {
        $(
            // SAFETY: Masking out the sign bit and checking for zero matches both `+0.0` and `-0.0` (automatically covering `+0.0` on canonical subsets), partitioning all bit patterns and `Subset` layers with `Ne0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $F>> BaseFunc<Eq0, &'a C> for $F {
                type Output = bool;
                #[allow(clippy::verbose_bit_mask)]
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().to_bits() & $abs_mask) == 0
                }
            }

            // SAFETY: Strictly complementary to `Eq0` across all IEEE 754 bit patterns and `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $F>> BaseFunc<Ne0, &'a C> for $F {
                type Output = bool;
                #[allow(clippy::verbose_bit_mask)]
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().to_bits() & $abs_mask) != 0
                }
            }
        )+
    };
}

impl_uint_zero_cmp!(u8, u16, u32, u64, u128, usize);
impl_sint_zero_cmp!(i8, i16, i32, i64, i128, isize);
impl_raw_float_zero_eq!(
    f32 => 0x7FFF_FFFF_u32,
    f64 => 0x7FFF_FFFF_FFFF_FFFF_u64,
);

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;

    use crate::func::cmp::{Cmp0, Eq0, Ge0, Gt0, Le0, Lt0, Ne0};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::Not;
    use crate::subset::Subset;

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
    fn uint_sint_and_raw_float_zero_comparisons_work() {
        assert_same_type::<Not<Eq0>, Ne0>();
        assert_same_type::<Not<Ne0>, Eq0>();
        assert_same_type::<Not<Lt0>, Ge0>();
        assert_same_type::<Not<Ge0>, Lt0>();
        assert_same_type::<Not<Le0>, Gt0>();
        assert_same_type::<Not<Gt0>, Le0>();

        assert_eq!(Cmp0::call(&0_u8), Ordering::Equal);
        assert_eq!(Cmp0::call(&7_u128), Ordering::Greater);
        assert!(Eq0::call(&0_usize));
        assert!(!Ne0::call(&0_usize));
        assert!(!Lt0::call(&0_u32));
        assert!(Ge0::call(&0_u32));
        assert!(Le0::call(&0_u32));
        assert!(!Gt0::call(&0_u32));

        let pos_u8: Subset<Gt0, u8> = Subset::try_from_val(9_u8).expect("9 > 0");
        assert_eq!(*pos_u8.as_inner(), 9);
        assert!(Gt0::call(&pos_u8));
        let zero_le0: Subset<Le0, u8> = Subset::<Gt0, u8>::try_from_val(0_u8)
            .expect_err("0 <= 0")
            .into_subset();
        assert_eq!(*zero_le0.as_inner(), 0);

        for &val in &[i64::MIN, -1, 0, 1, i64::MAX] {
            let ord = val.cmp(&0);
            assert_eq!(Cmp0::call(&val), ord);
            assert_eq!(Eq0::call(&val), ord == Ordering::Equal);
            assert_eq!(Ne0::call(&val), ord != Ordering::Equal);
            assert_eq!(Lt0::call(&val), ord == Ordering::Less);
            assert_eq!(Ge0::call(&val), ord != Ordering::Less);
            assert_eq!(Le0::call(&val), ord != Ordering::Greater);
            assert_eq!(Gt0::call(&val), ord == Ordering::Greater);
        }

        let neg_lt0: Subset<Lt0, i32> = Subset::<Ge0, i32>::try_from_val(-42_i32)
            .expect_err("-42 < 0")
            .into_subset();
        assert_eq!(*neg_lt0.as_inner(), -42);

        assert!(Eq0::call(&0.0_f32));
        assert!(Eq0::call(&(-0.0_f32)));
        assert!(!Ne0::call(&(-0.0_f64)));
        assert!(Ne0::call(&1.5_f64));
        assert!(Ne0::call(&f32::INFINITY));
        assert!(Ne0::call(&f32::NAN));

        let neg_zero_eq0: Subset<Eq0, f32> = Subset::try_from_val(-0.0_f32).expect("-0.0 == 0");
        assert!(neg_zero_eq0.as_inner().is_sign_negative());
        let nan_ne0: Subset<Ne0, f32> = Subset::<Eq0, f32>::try_from_val(f32::NAN)
            .expect_err("NaN != 0")
            .into_subset();
        assert!(nan_ne0.as_inner().is_nan());
    }
}
