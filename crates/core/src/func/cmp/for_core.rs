//! Polymorphic zero-threshold comparison operator implementations for `core` numeric and time types (`NonZero<T>`, `Duration`, `WrappingView`, `SaturatingView`).

use core::cmp::Ordering;
use core::num::NonZero;
use core::time::Duration;

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;
use crate::pure::view::{HasView, SaturatingView, WrappingView};

use super::{Cmp0, Eq0, Ge0, Gt0, Le0, Lt0, Ne0};

macro_rules! impl_nonzero_eq0_ne0 {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: `NonZero` statically excludes `0`, always returning `false` across arbitrary `Subset` layers.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Eq0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    false
                }
            }

            // SAFETY: Strictly complementary to `Eq0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Ne0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    true
                }
            }
        )+
    };
}

macro_rules! impl_nonzero_uint_ord0 {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Unsigned non-zero integers are always strictly greater than `0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Cmp0, &'a C> for NonZero<$T> {
                type Output = Ordering;
                #[inline]
                fn call(_x: &'a C) -> Ordering {
                    Ordering::Greater
                }
            }

            // SAFETY: Unsigned non-zero integers are never less than `0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Lt0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    false
                }
            }

            // SAFETY: Strictly complementary to `Lt0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Ge0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    true
                }
            }

            // SAFETY: Unsigned non-zero integers are always `> 0`, so `<= 0` is always `false`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Le0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    false
                }
            }

            // SAFETY: Strictly complementary to `Le0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Gt0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(_x: &'a C) -> bool {
                    true
                }
            }
        )+
    };
}

macro_rules! impl_nonzero_sint_ord0 {
    ($($T:ty),+ $(,)?) => {
        $(
            // SAFETY: Signed non-zero integers exclude `0`, leaving only positive and negative states.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Cmp0, &'a C> for NonZero<$T> {
                type Output = Ordering;
                #[inline]
                fn call(x: &'a C) -> Ordering {
                    if x.as_base().get() > 0 {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                }
            }

            // SAFETY: For signed non-zero integers, `< 0` and `>= 0` are strictly complementary.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Lt0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().get() < 0
                }
            }

            // SAFETY: Strictly complementary to `Lt0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Ge0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().get() > 0
                }
            }

            // SAFETY: Signed non-zero integers exclude `0`, so `<= 0` is equivalent to `< 0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Le0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().get() < 0
                }
            }

            // SAFETY: Strictly complementary to `Le0`.
            unsafe impl<'a, C: ?Sized + HasBase<Base = NonZero<$T>>> BaseFunc<Gt0, &'a C> for NonZero<$T> {
                type Output = bool;
                #[inline]
                fn call(x: &'a C) -> bool {
                    x.as_base().get() > 0
                }
            }
        )+
    };
}

impl_nonzero_eq0_ne0!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);
impl_nonzero_uint_ord0!(u8, u16, u32, u64, u128, usize);
impl_nonzero_sint_ord0!(i8, i16, i32, i64, i128, isize);

// SAFETY: `Duration` is a non-negative time span; comparing against `Duration::ZERO` terminates without side effects and covers arbitrary `Subset` layers.
unsafe impl<'a, C: ?Sized + HasBase<Base = Duration>> BaseFunc<Cmp0, &'a C> for Duration {
    type Output = Ordering;
    #[inline]
    fn call(x: &'a C) -> Ordering {
        if x.as_base().is_zero() {
            Ordering::Equal
        } else {
            Ordering::Greater
        }
    }
}

// SAFETY: `Duration::is_zero` terminates without side effects and is strictly complementary to `Ne0`.
unsafe impl<'a, C: ?Sized + HasBase<Base = Duration>> BaseFunc<Eq0, &'a C> for Duration {
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        x.as_base().is_zero()
    }
}

// SAFETY: Strictly complementary to `Eq0`.
unsafe impl<'a, C: ?Sized + HasBase<Base = Duration>> BaseFunc<Ne0, &'a C> for Duration {
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        !x.as_base().is_zero()
    }
}

// SAFETY: `Duration` is never less than zero.
unsafe impl<'a, C: ?Sized + HasBase<Base = Duration>> BaseFunc<Lt0, &'a C> for Duration {
    type Output = bool;
    #[inline]
    fn call(_x: &'a C) -> bool {
        false
    }
}

// SAFETY: `Duration` is always greater than or equal to zero.
unsafe impl<'a, C: ?Sized + HasBase<Base = Duration>> BaseFunc<Ge0, &'a C> for Duration {
    type Output = bool;
    #[inline]
    fn call(_x: &'a C) -> bool {
        true
    }
}

// SAFETY: `Duration` is non-negative, so `<= 0` is equivalent to `is_zero()`.
unsafe impl<'a, C: ?Sized + HasBase<Base = Duration>> BaseFunc<Le0, &'a C> for Duration {
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        x.as_base().is_zero()
    }
}

// SAFETY: `Duration > 0` is equivalent to `!is_zero()`.
unsafe impl<'a, C: ?Sized + HasBase<Base = Duration>> BaseFunc<Gt0, &'a C> for Duration {
    type Output = bool;
    #[inline]
    fn call(x: &'a C) -> bool {
        !x.as_base().is_zero()
    }
}

macro_rules! impl_zero_cmp_wrappers {
    ($($Op:ty => $Out:ty),+ $(,)?) => {
        $(
            // SAFETY: `WrappingView<T>` transparently forwards the inner pure observation view's `BaseFunc` impl, preserving all purity and complementarity contracts;
            // the higher-ranked `for<'b>` bound avoids an explicit `T: 'a` bound, natively supporting non-`'static` borrowed inner types.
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

            // SAFETY: `SaturatingView<T>` transparently forwards the inner pure observation view's `BaseFunc` impl, preserving all purity and complementarity contracts,
            // and natively supporting non-`'static` borrowed inner types.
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

impl_zero_cmp_wrappers!(
    Cmp0 => Ordering,
    Eq0 => bool,
    Ne0 => bool,
    Lt0 => bool,
    Ge0 => bool,
    Le0 => bool,
    Gt0 => bool,
);

#[cfg(test)]
mod tests {
    use core::cmp::Ordering;
    use core::num::{NonZeroI16, NonZeroU8, Saturating, Wrapping};
    use core::time::Duration;

    use crate::func::cmp::{Cmp0, Eq0, Ge0, Gt0, Le0, Lt0, Ne0};
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    #[test]
    fn duration_and_wrappers_zero_comparisons_work() {
        // `Wrapping<&'x i128>` / `Saturating<&'x i128>` with non-`'static` borrowed inner types natively support HRTB `Subset` construction!
        fn check_non_static_wrapper<'x>(v: &'x i128) {
            let w = Subset::<Gt0, Wrapping<&'x i128>>::try_from_val(Wrapping(v)).expect("> 0");
            assert_eq!(*w.as_inner().0, *v);
            let s = Subset::<Gt0, Saturating<&'x i128>>::try_from_val(Saturating(v)).expect("> 0");
            assert_eq!(*s.as_inner().0, *v);
        }

        assert_eq!(Cmp0::call(&Duration::ZERO), Ordering::Equal);
        assert!(Eq0::call(&Duration::ZERO));
        assert!(Le0::call(&Duration::ZERO));
        assert!(Ge0::call(&Duration::ZERO));
        assert!(!Lt0::call(&Duration::ZERO));
        assert!(!Gt0::call(&Duration::ZERO));

        let d_pos = Duration::from_nanos(1);
        assert_eq!(Cmp0::call(&d_pos), Ordering::Greater);
        assert!(Ne0::call(&d_pos));
        assert!(Gt0::call(&d_pos));
        let checked_dur: Subset<Gt0, Duration> = Subset::try_from_val(d_pos).expect("1ns > 0");
        assert_eq!(*checked_dur.as_inner(), d_pos);

        assert_eq!(Cmp0::call(&Wrapping(-9_i32)), Ordering::Less);
        assert!(Lt0::call(&Wrapping(-9_i32)));
        assert!(Eq0::call(&Saturating(0_u16)));
        assert!(Eq0::call(&Wrapping(-0.0_f32)));

        let local = 17_i128;
        check_non_static_wrapper(&local);
    }

    #[test]
    fn nonzero_uint_and_sint_zero_comparisons_work() {
        let nzu = NonZeroU8::MIN;
        assert_eq!(Cmp0::call(&nzu), Ordering::Greater);
        assert!(!Eq0::call(&nzu));
        assert!(Ne0::call(&nzu));
        assert!(!Lt0::call(&nzu));
        assert!(Ge0::call(&nzu));
        assert!(!Le0::call(&nzu));
        assert!(Gt0::call(&nzu));

        let nzi_neg = NonZeroI16::new(-7).expect("nz");
        let nzi_pos = NonZeroI16::new(7).expect("nz");
        assert_eq!(Cmp0::call(&nzi_neg), Ordering::Less);
        assert!(!Eq0::call(&nzi_neg));
        assert!(Ne0::call(&nzi_neg));
        assert!(Lt0::call(&nzi_neg));
        assert!(Le0::call(&nzi_neg));
        assert!(!Gt0::call(&nzi_neg));
        assert!(!Ge0::call(&nzi_neg));

        let pos_nzi: Subset<Gt0, NonZeroI16> = Subset::try_from_val(nzi_pos).expect("7 > 0");
        assert_eq!(pos_nzi.as_inner().get(), 7);
        let neg_nzi: Subset<Le0, NonZeroI16> = Subset::<Gt0, NonZeroI16>::try_from_val(nzi_neg)
            .expect_err("-7 < 0")
            .into_subset();
        assert_eq!(neg_nzi.as_inner().get(), -7);
    }
}
