//! Parity, divisibility, power-of-two, bit-count, and overflow-free absolute difference implementations for all 12 Rust primitive integers.

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;

use super::{
    BaseAbsDiff, CountOnes, CountZeros, IsEven, IsMultipleOf, IsOdd, IsPowerOfTwo, LeadingZeros,
    NotMultipleOf, NotPowerOfTwo, TrailingZeros,
};

macro_rules! impl_prim_int_parity {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Least-significant-bit parity check on primitive integers terminates without side effects, is strictly complementary to `IsOdd`, and covers arbitrary `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<IsEven, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (*x.as_base() & 1) == 0
                }
            }

            // SAFETY: Strictly complementary to `IsEven`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<IsOdd, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (*x.as_base() & 1) != 0
                }
            }
        )+
    };
}

impl_prim_int_parity!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

macro_rules! impl_unsigned_int_ops {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Compile-time assertion `N != 0` prevents division by zero; widening to `u128` and taking remainder terminate without overflow.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = $T>>
                BaseFunc<IsMultipleOf<N>, &'a C> for $T
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for IsMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (*x.as_base() as u128) % N == 0 }
                }
            }

            // SAFETY: Strictly complementary to `IsMultipleOf<N>`.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = $T>>
                BaseFunc<NotMultipleOf<N>, &'a C> for $T
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for NotMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (*x.as_base() as u128) % N != 0 }
                }
            }

            // SAFETY: Unsigned `is_power_of_two` is a pure bitwise check, strictly complementary to `NotPowerOfTwo`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<IsPowerOfTwo, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().is_power_of_two()
                }
            }

            // SAFETY: Strictly complementary to `IsPowerOfTwo`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<NotPowerOfTwo, &'a C> for $T {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    !x.as_base().is_power_of_two()
                }
            }

            // SAFETY: Pure scalar bit count; never overflows and has no side effects.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<CountOnes, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().count_ones() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<CountZeros, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().count_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<LeadingZeros, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().leading_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<TrailingZeros, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().trailing_zeros() }
            }

            // SAFETY: Unsigned `abs_diff` never overflows and has no side effects.
            unsafe impl BaseAbsDiff for $T {
                type Output = $T;
                #[inline]
                fn abs_diff_base(&self, other: &Self) -> $T {
                    self.abs_diff(*other)
                }
            }
        )+
    };
}

macro_rules! impl_signed_int_ops {
    ($($T:ty => $U:ty),+ $(,)?) => {
        $(
            // SAFETY: Compile-time assertion `N != 0` prevents division by zero; using `unsigned_abs()` avoids signed overflow such as `T::MIN % -1`.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = $T>>
                BaseFunc<IsMultipleOf<N>, &'a C> for $T
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for IsMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (x.as_base().unsigned_abs() as u128) % N == 0 }
                }
            }

            // SAFETY: Strictly complementary to `IsMultipleOf<N>`.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = $T>>
                BaseFunc<NotMultipleOf<N>, &'a C> for $T
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for NotMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (x.as_base().unsigned_abs() as u128) % N != 0 }
                }
            }

            // SAFETY: Pure scalar bit count; never overflows and has no side effects.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<CountOnes, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().count_ones() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<CountZeros, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().count_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<LeadingZeros, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().leading_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = $T>> BaseFunc<TrailingZeros, &'a C> for $T {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().trailing_zeros() }
            }

            // SAFETY: Signed `abs_diff` returns the same-width unsigned type, never overflows, and has no side effects.
            unsafe impl BaseAbsDiff for $T {
                type Output = $U;
                #[inline]
                fn abs_diff_base(&self, other: &Self) -> $U {
                    self.abs_diff(*other)
                }
            }
        )+
    };
}

impl_unsigned_int_ops!(u8, u16, u32, u64, u128, usize);
impl_signed_int_ops!(
    i8 => u8,
    i16 => u16,
    i32 => u32,
    i64 => u64,
    i128 => u128,
    isize => usize,
);

#[cfg(test)]
mod tests {
    use crate::func::cmp::Gt0;
    use crate::func::float::IsRat;
    use crate::func::int::{IsEven, IsOdd};
    use crate::func::logic::AndFork;
    use crate::pure::func::{BaseFunc, PureFunc};
    use crate::pure::pred::{AutoNot, Not};
    use crate::pure::ty::IsBase;
    use crate::pure::view::HasView;
    use crate::subset::Subset;
    use crate::subset::float::{IntegerF32, IntegerF64, RationalF32, RationalF64};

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
    fn integer_and_integer_float_parity_and_subset_specialization_work() {
        #[derive(Debug)]
        struct CustomNum(i32);
        impl IsBase for CustomNum {}
        // SAFETY: Scalar wrapper has no interior mutability.
        unsafe impl HasView for CustomNum {
            type View = Self;
            fn view(&self) -> &Self {
                self
            }
        }

        struct PosOddGuard;
        impl AutoNot for PosOddGuard {}
        // SAFETY: Purely reads the immutable scalar field to check positive oddness; terminating, deterministic, and side-effect free.
        unsafe impl<'a> PureFunc<&'a CustomNum> for PosOddGuard {
            type Output = bool;
            fn call(x: &'a CustomNum) -> bool {
                x.0 > 0 && x.0 % 2 != 0
            }
        }

        // SAFETY: `Subset<PosOddGuard, CustomNum>` already certifies `x.0 > 0 && x.0 % 2 != 0`, so it is always odd.
        unsafe impl<'a> BaseFunc<IsOdd, &'a Subset<PosOddGuard, CustomNum>> for CustomNum {
            type Output = bool;
            fn call(_: &'a Subset<PosOddGuard, CustomNum>) -> bool {
                true
            }
        }
        // SAFETY: Strictly complementary to `IsOdd` on `Subset<PosOddGuard, CustomNum>`, always returning `false`.
        unsafe impl<'a> BaseFunc<IsEven, &'a Subset<PosOddGuard, CustomNum>> for CustomNum {
            type Output = bool;
            fn call(_: &'a Subset<PosOddGuard, CustomNum>) -> bool {
                false
            }
        }

        assert_same_type::<Not<IsEven>, IsOdd>();
        assert!(IsEven::call(&0_u32));
        assert!(!IsOdd::call(&0_u32));
        assert!(IsEven::call(&i8::MIN));
        assert!(IsOdd::call(&(-3_i64)));

        let pos: Subset<Gt0, i32> = Subset::try_from_val(14_i32).expect("14 > 0");
        let pos_even: Subset<AndFork<Gt0, IsEven>, i32> = pos
            .promise_into_try_add_second::<IsEven>()
            .expect("14 is even");
        assert_eq!(*pos_even.as_inner(), 14);

        assert!(Subset::<PosOddGuard, CustomNum>::try_from_val(CustomNum(4)).is_err());
        assert!(Subset::<PosOddGuard, CustomNum>::try_from_val(CustomNum(-3)).is_err());
        let pos_odd_foo: Subset<PosOddGuard, CustomNum> =
            Subset::try_from_val(CustomNum(5)).expect("5 is positive odd");
        assert!(!IsEven::call(&pos_odd_foo));
        let odd_pos_foo: Subset<IsOdd, Subset<PosOddGuard, CustomNum>> =
            Subset::try_from_val(pos_odd_foo).expect("guaranteed odd");
        assert_eq!(odd_pos_foo.as_base().0, 5);

        let check_int_f32 = |v: f32| -> IntegerF32 {
            let rat: RationalF32 = Subset::<IsRat, f32>::try_from_val(v)
                .expect("rational")
                .promise_into_nest_first_inner();
            Subset::try_from_val(rat).expect("integer f32")
        };
        let check_int_f64 = |v: f64| -> IntegerF64 {
            let rat: RationalF64 = Subset::<IsRat, f64>::try_from_val(v)
                .expect("rational")
                .promise_into_nest_first_inner();
            Subset::try_from_val(rat).expect("integer f64")
        };

        assert!(IsEven::call(&check_int_f32(0.0)));
        assert!(IsOdd::call(&check_int_f32(1.0)));
        assert!(IsOdd::call(&check_int_f32(-1.0)));
        assert!(IsEven::call(&check_int_f32(2.0)));
        assert!(IsOdd::call(&check_int_f32(-3.0)));
        assert!(IsEven::call(&check_int_f32(16_777_214.0)));
        assert!(IsOdd::call(&check_int_f32(16_777_215.0)));
        assert!(IsEven::call(&check_int_f32(16_777_216.0)));
        assert!(IsEven::call(&check_int_f32(f32::MAX)));

        assert!(IsOdd::call(&check_int_f64(9_007_199_254_740_991.0)));
        assert!(IsEven::call(&check_int_f64(9_007_199_254_740_992.0)));

        let odd_f32: Subset<IsOdd, IntegerF32> =
            Subset::try_from_val(check_int_f32(7.0)).expect("7.0 is odd");
        assert_eq!(*odd_f32.as_base(), 7.0_f32);
    }
}
