//! Integer-domain properties, bit-count statistics, and overflow-free absolute difference implementations for `core` integer wrappers (`NonZero<T>`, `WrappingView`, `SaturatingView`).

use core::num::NonZero;

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;
use crate::pure::view::{HasView, SaturatingView, WrappingView};

use super::{
    BaseAbsDiff, CountOnes, CountZeros, IsEven, IsMultipleOf, IsOdd, IsPowerOfTwo, LeadingZeros,
    NotMultipleOf, NotPowerOfTwo, TrailingZeros,
};

macro_rules! impl_nonzero_parity {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Least-significant-bit parity check on `NonZero` terminates without side effects, is strictly complementary to `IsOdd`, and covers arbitrary `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<IsEven, &'a C>
                for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().get() & 1) == 0
                }
            }

            // SAFETY: Strictly complementary to `IsEven`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<IsOdd, &'a C>
                for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    (x.as_base().get() & 1) != 0
                }
            }
        )+
    };
}

impl_nonzero_parity!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

macro_rules! impl_int_pred_wrappers {
    ($($Op:ty => $Out:ty),+ $(,)?) => {
        $(
            // SAFETY: `WrappingView<T>` transparently forwards the inner pure observation view's `BaseFunc` impl, using higher-ranked `for<'b>` to avoid an explicit `T: 'a` bound.
            unsafe impl<'a, T, C> BaseFunc<$Op, &'a C> for WrappingView<T>
            where
                T: HasView,
                T::View: HasBase,
                <T::View as HasBase>::Base: for<'b> BaseFunc<$Op, &'b T::View, Output = $Out>,
                C: ?Sized + HasBase<Base = WrappingView<T>>,
            {
                type Output = $Out;
                #[inline]
                fn call(x: &'a C) -> $Out {
                    <<T::View as HasBase>::Base as BaseFunc<$Op, &T::View>>::call(
                        x.as_base().inner(),
                    )
                }
            }

            // SAFETY: `SaturatingView<T>` transparently forwards the inner pure observation view's `BaseFunc` impl, natively supporting non-`'static` borrowed inner types.
            unsafe impl<'a, T, C> BaseFunc<$Op, &'a C> for SaturatingView<T>
            where
                T: HasView,
                T::View: HasBase,
                <T::View as HasBase>::Base: for<'b> BaseFunc<$Op, &'b T::View, Output = $Out>,
                C: ?Sized + HasBase<Base = SaturatingView<T>>,
            {
                type Output = $Out;
                #[inline]
                fn call(x: &'a C) -> $Out {
                    <<T::View as HasBase>::Base as BaseFunc<$Op, &T::View>>::call(
                        x.as_base().inner(),
                    )
                }
            }
        )+
    };
}

impl_int_pred_wrappers!(
    IsEven => bool,
    IsOdd => bool,
    IsPowerOfTwo => bool,
    NotPowerOfTwo => bool,
    CountOnes => u32,
    CountZeros => u32,
    LeadingZeros => u32,
    TrailingZeros => u32,
);

// SAFETY: `WrappingView<T>` transparently forwards `IsMultipleOf<N>` (natively supporting non-`'static` inner types via `for<'b>`).
unsafe impl<'a, const N: u128, T, C> BaseFunc<IsMultipleOf<N>, &'a C> for WrappingView<T>
where
    T: HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: for<'b> BaseFunc<IsMultipleOf<N>, &'b T::View, Output = bool>,
    C: ?Sized + HasBase<Base = WrappingView<T>>,
{
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<IsMultipleOf<N>, &T::View>>::call(
            x.as_base().inner(),
        )
    }
}

// SAFETY: `WrappingView<T>` transparently forwards `NotMultipleOf<N>`.
unsafe impl<'a, const N: u128, T, C> BaseFunc<NotMultipleOf<N>, &'a C> for WrappingView<T>
where
    T: HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: for<'b> BaseFunc<NotMultipleOf<N>, &'b T::View, Output = bool>,
    C: ?Sized + HasBase<Base = WrappingView<T>>,
{
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<NotMultipleOf<N>, &T::View>>::call(
            x.as_base().inner(),
        )
    }
}

// SAFETY: `SaturatingView<T>` transparently forwards `IsMultipleOf<N>`.
unsafe impl<'a, const N: u128, T, C> BaseFunc<IsMultipleOf<N>, &'a C> for SaturatingView<T>
where
    T: HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: for<'b> BaseFunc<IsMultipleOf<N>, &'b T::View, Output = bool>,
    C: ?Sized + HasBase<Base = SaturatingView<T>>,
{
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<IsMultipleOf<N>, &T::View>>::call(
            x.as_base().inner(),
        )
    }
}

// SAFETY: `SaturatingView<T>` transparently forwards `NotMultipleOf<N>`.
unsafe impl<'a, const N: u128, T, C> BaseFunc<NotMultipleOf<N>, &'a C> for SaturatingView<T>
where
    T: HasView,
    T::View: HasBase,
    <T::View as HasBase>::Base: for<'b> BaseFunc<NotMultipleOf<N>, &'b T::View, Output = bool>,
    C: ?Sized + HasBase<Base = SaturatingView<T>>,
{
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<NotMultipleOf<N>, &T::View>>::call(
            x.as_base().inner(),
        )
    }
}

// SAFETY: `WrappingView<T>` transparently forwards the inner base's `BaseAbsDiff`.
unsafe impl<T: HasView> BaseAbsDiff for WrappingView<T>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseAbsDiff,
{
    type Output = <<T::View as HasBase>::Base as BaseAbsDiff>::Output;

    #[inline]
    fn abs_diff_base(&self, other: &Self) -> Self::Output {
        self.inner()
            .as_base()
            .abs_diff_base(other.inner().as_base())
    }
}

// SAFETY: `SaturatingView<T>` transparently forwards the inner base's `BaseAbsDiff`.
unsafe impl<T: HasView> BaseAbsDiff for SaturatingView<T>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseAbsDiff,
{
    type Output = <<T::View as HasBase>::Base as BaseAbsDiff>::Output;

    #[inline]
    fn abs_diff_base(&self, other: &Self) -> Self::Output {
        self.inner()
            .as_base()
            .abs_diff_base(other.inner().as_base())
    }
}

macro_rules! impl_nonzero_unsigned_ext {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: `NonZero` delegates `IsMultipleOf<N>` to the inner unsigned integer.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = NonZero<$T>>>
                BaseFunc<IsMultipleOf<N>, &'a C> for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for IsMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (x.as_base().get() as u128) % N == 0 }
                }
            }

            // SAFETY: Strictly complementary to `IsMultipleOf<N>`.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = NonZero<$T>>>
                BaseFunc<NotMultipleOf<N>, &'a C> for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for NotMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (x.as_base().get() as u128) % N != 0 }
                }
            }

            // SAFETY: Unsigned `NonZero::is_power_of_two` is a pure bitwise check.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<IsPowerOfTwo, &'a C>
                for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().is_power_of_two()
                }
            }

            // SAFETY: Strictly complementary to `IsPowerOfTwo`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<NotPowerOfTwo, &'a C>
                for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    !x.as_base().is_power_of_two()
                }
            }

            // SAFETY: Pure scalar bit count.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<CountOnes, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().count_ones().get() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<CountZeros, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().get().count_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<LeadingZeros, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().leading_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<TrailingZeros, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().trailing_zeros() }
            }
        )+
    };
}

macro_rules! impl_nonzero_signed_ext {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Signed `NonZero` uses `unsigned_abs()` to avoid `MIN` overflow.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = NonZero<$T>>>
                BaseFunc<IsMultipleOf<N>, &'a C> for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for IsMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (x.as_base().get().unsigned_abs() as u128) % N == 0 }
                }
            }

            // SAFETY: Strictly complementary to `IsMultipleOf<N>`.
            unsafe impl<'a, const N: u128, C: ?Sized + HasBase<Base = NonZero<$T>>>
                BaseFunc<NotMultipleOf<N>, &'a C> for NonZero<$T>
            {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    const { assert!(N != 0, "divisor N for NotMultipleOf must not be zero"); }
                    #[allow(clippy::arithmetic_side_effects, clippy::cast_lossless)]
                    { (x.as_base().get().unsigned_abs() as u128) % N != 0 }
                }
            }

            // SAFETY: Pure scalar bit count.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<CountOnes, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().count_ones().get() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<CountZeros, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().get().count_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<LeadingZeros, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().leading_zeros() }
            }

            // SAFETY: Same as above.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<TrailingZeros, &'a C>
                for NonZero<$T>
            {
                type Output = u32;
                #[inline]
                fn call(x: &'a C) -> u32 { x.as_base().trailing_zeros() }
            }
        )+
    };
}

impl_nonzero_unsigned_ext!(u8, u16, u32, u64, u128, usize);
impl_nonzero_signed_ext!(i8, i16, i32, i64, i128, isize);

macro_rules! impl_nonzero_abs_diff {
    ($($T:ty => $Out:ty),+ $(,)?) => {
        $(
            // SAFETY: `abs_diff` never overflows, terminates, and has no side effects.
            unsafe impl BaseAbsDiff for NonZero<$T> {
                type Output = $Out;

                #[inline]
                fn abs_diff_base(&self, other: &Self) -> $Out {
                    self.get().abs_diff(other.get())
                }
            }
        )+
    };
}

impl_nonzero_abs_diff!(
    u8 => u8,
    u16 => u16,
    u32 => u32,
    u64 => u64,
    u128 => u128,
    usize => usize,
    i8 => u8,
    i16 => u16,
    i32 => u32,
    i64 => u64,
    i128 => u128,
    isize => usize,
);

#[cfg(test)]
mod tests {
    use core::num::{NonZeroI16, NonZeroU8, Saturating, Wrapping};

    use crate::func::int::{
        AbsDiffRef, CountOnes, CountZeros, IsEven, IsMultipleOf, IsOdd, IsPowerOfTwo, LeadingZeros,
        TrailingZeros,
    };
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    #[test]
    fn core_nonzero_and_arith_wrappers_parity_preds_work() {
        // Non-`'static` borrowed `Wrapping<&'x i128>` natively supports HRTB integer predicates
        fn check_non_static<'x>(v: &'x i128) {
            let w = Subset::<IsEven, Wrapping<&'x i128>>::try_from_val(Wrapping(v)).expect("even");
            assert_eq!(*w.as_inner().0, *v);
        }

        let nz_u8 = NonZeroU8::new(8).expect("8");
        let nz_i16 = NonZeroI16::new(-6).expect("-6");

        assert!(IsOdd::call(&NonZeroU8::MIN));
        assert!(IsEven::call(&NonZeroI16::MIN));
        assert!(IsOdd::call(&Wrapping(9_i32)));
        assert!(IsEven::call(&Saturating(4_u16)));
        assert!(IsPowerOfTwo::call(&nz_u8));
        assert!(IsMultipleOf::<3>::call(&nz_i16));
        assert_eq!(CountOnes::call(&nz_u8), 1);
        assert_eq!(CountZeros::call(&nz_u8), 7);
        assert_eq!(LeadingZeros::call(&nz_u8), 4);
        assert_eq!(TrailingZeros::call(&nz_u8), 3);

        // `BaseAbsDiff` covers `NonZero`, `Wrapping`, and `Saturating`
        assert_eq!(AbsDiffRef::call((&NonZeroU8::MIN, &nz_u8)), 7);
        assert_eq!(
            AbsDiffRef::call((&NonZeroI16::MIN, &NonZeroI16::MAX)),
            u16::MAX
        );
        assert_eq!(AbsDiffRef::call((&Wrapping(-3_i8), &Wrapping(4_i8))), 7_u8);
        assert_eq!(
            AbsDiffRef::call((&Saturating(2_u16), &Saturating(9_u16))),
            7_u16
        );

        let local = 12_i128;
        check_non_static(&local);
    }
}
