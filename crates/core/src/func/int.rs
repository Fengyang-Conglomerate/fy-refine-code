//! Integer-domain properties, pure bitwise statistics, and overflow-free arithmetic:
//! - Parity dual predicates: [`IsEven`] ↔ [`IsOdd`] (covers primitive integers, `NonZero`, `Wrapping`/`Saturating`, and canonical mathematical integer floats `IntegerF32`/`IntegerF64`);
//! - Divisibility dual predicates: [`IsMultipleOf<const N: u128>`] ↔ [`NotMultipleOf<const N: u128>`] (statically rejects division by zero via `const { assert!(N != 0) }`; covers all 12 primitive integers, `NonZero`, and arithmetic wrappers);
//! - Power-of-two dual predicates: [`IsPowerOfTwo`] ↔ [`NotPowerOfTwo`] (covers all 6 unsigned integers, `NonZeroU*`, and arithmetic wrappers);
//! - Bit-count pure functions: [`CountOnes`], [`CountZeros`], [`LeadingZeros`], [`TrailingZeros`] (`-> u32`);
//! - Overflow-free absolute difference operator: [`AbsDiffRef`] (`(&T, &T) -> Unsigned`).

use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::pred::HasNot;
use crate::pure::ty::{HasBase, IsBase};
use crate::pure::view::HasView;

/// Integer evenness predicate: covers primitive integers, `NonZero<T>`, arithmetic wrappers, and [`IntegerF32`](crate::subset::float::IntegerF32) / [`IntegerF64`](crate::subset::float::IntegerF64) (negation: [`IsOdd`]).
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::int::IsEven;
/// use fy_refine_core::subset::Subset;
/// use fy_refine_core::subset::float::RationalF32;
///
/// fn reject_non_int_parity(x: RationalF32) {
///     let _ = Subset::<IsEven, RationalF32>::try_from_val(x);
/// }
/// ```
#[derive(Debug)]
pub struct IsEven(());

/// Integer oddness predicate (negation: [`IsEven`]).
#[derive(Debug)]
pub struct IsOdd(());

/// Integer divisibility-by-`N` predicate: `x % N == 0` (negation: [`NotMultipleOf<N>`]; passing `N = 0` is rejected at compile time by `const { assert!(N != 0) }`).
///
/// **Monomorphization note**: Until Rust stabilizes `generic_const_exprs`, `IsMultipleOf<0>` triggers `E0080` whenever its body is monomorphized (including in short-circuited dead branches); never pass `0` inside a composite predicate.
///
/// ```compile_fail,E0080
/// use fy_refine_core::func::int::IsMultipleOf;
/// use fy_refine_core::pure::func::PureFunc;
///
/// let _ = IsMultipleOf::<0>::call(&1_u32);
/// ```
#[derive(Debug)]
pub struct IsMultipleOf<const N: u128>(());

/// Integer non-divisibility-by-`N` predicate: `x % N != 0` (negation: [`IsMultipleOf<N>`]).
#[derive(Debug)]
pub struct NotMultipleOf<const N: u128>(());

/// Unsigned integer power-of-two predicate: `x.is_power_of_two()` (negation: [`NotPowerOfTwo`]).
#[derive(Debug)]
pub struct IsPowerOfTwo(());

/// Unsigned integer non-power-of-two predicate: `!x.is_power_of_two()` (negation: [`IsPowerOfTwo`]).
#[derive(Debug)]
pub struct NotPowerOfTwo(());

/// Pure bit-count operator returning the number of `1` bits: `(&T) -> u32`.
#[derive(Debug)]
pub struct CountOnes(());

/// Pure bit-count operator returning the number of `0` bits: `(&T) -> u32`.
#[derive(Debug)]
pub struct CountZeros(());

/// Pure bit-count operator returning the number of leading `0` bits: `(&T) -> u32`.
#[derive(Debug)]
pub struct LeadingZeros(());

/// Pure bit-count operator returning the number of trailing `0` bits: `(&T) -> u32`.
#[derive(Debug)]
pub struct TrailingZeros(());

/// Same-base overflow-free absolute difference protocol (used by [`AbsDiffRef`] to uniformly penetrate arbitrary nested `Subset` layers via a single blanket impl).
///
/// # Safety
///
/// Implementors must guarantee [`Self::abs_diff_base`] terminates, never overflows, has no side effects, and depends solely on pure observation semantics.
pub unsafe trait BaseAbsDiff: IsBase {
    /// Output type of the absolute difference (same-width unsigned integer).
    type Output;

    /// Computes `|self - other|` without overflow.
    #[must_use]
    fn abs_diff_base(&self, other: &Self) -> Self::Output;
}

/// Same-type integer overflow-free absolute difference operator: `((&T, &T)) -> Base::Output` (delegates directly to [`BaseAbsDiff`], never overflows, and penetrates `Subset` layers).
#[derive(Debug)]
pub struct AbsDiffRef(());

// SAFETY: Reduces to a shared base view via `HasView` and `HasBase`, then delegates to `BaseAbsDiff::abs_diff_base`; never overflows and has no side effects.
unsafe impl<'a, 'b, L, R> PureFunc<(&'a L, &'b R)> for AbsDiffRef
where
    L: ?Sized + HasView,
    R: ?Sized + HasView,
    L::View: HasBase,
    R::View: HasBase<Base = <L::View as HasBase>::Base>,
    <L::View as HasBase>::Base: BaseAbsDiff,
{
    type Output = <<L::View as HasBase>::Base as BaseAbsDiff>::Output;

    #[inline]
    fn call((lhs, rhs): (&'a L, &'b R)) -> Self::Output {
        <<L::View as HasBase>::Base as BaseAbsDiff>::abs_diff_base(
            lhs.view().as_base(),
            rhs.view().as_base(),
        )
    }
}

macro_rules! impl_unary_int_base_dispatch {
    ($($Op:ident => $Out:ty),+ $(,)?) => {
        $(
            // SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc` impl; terminating, side-effect free, and consistent across layers.
            unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for $Op
            where
                T::View: HasBase,
                <T::View as HasBase>::Base: BaseFunc<$Op, &'a T::View, Output = $Out>,
            {
                type Output = $Out;

                #[inline]
                fn call(input: &'a T) -> $Out {
                    <<T::View as HasBase>::Base as BaseFunc<$Op, &'a T::View>>::call(input.view())
                }
            }
        )+
    };
}

impl_unary_int_base_dispatch!(
    IsEven => bool,
    IsOdd => bool,
    IsPowerOfTwo => bool,
    NotPowerOfTwo => bool,
    CountOnes => u32,
    CountZeros => u32,
    LeadingZeros => u32,
    TrailingZeros => u32,
);

// SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc<IsMultipleOf<N>, ...>` impl.
unsafe impl<'a, const N: u128, T: ?Sized + HasView> PureFunc<&'a T> for IsMultipleOf<N>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<IsMultipleOf<N>, &'a T::View, Output = bool>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<IsMultipleOf<N>, &'a T::View>>::call(input.view())
    }
}

// SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc<NotMultipleOf<N>, ...>` impl.
unsafe impl<'a, const N: u128, T: ?Sized + HasView> PureFunc<&'a T> for NotMultipleOf<N>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<NotMultipleOf<N>, &'a T::View, Output = bool>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<NotMultipleOf<N>, &'a T::View>>::call(input.view())
    }
}

// SAFETY: `IsEven` and `IsOdd` are strictly complementary duals.
unsafe impl HasNot for IsEven {
    type Not = IsOdd;
}
// SAFETY: Strictly involutive inverse of the forward `HasNot` impl.
unsafe impl HasNot for IsOdd {
    type Not = IsEven;
}

// SAFETY: `IsMultipleOf<N>` and `NotMultipleOf<N>` share identical input domains with strictly complementary truth values.
unsafe impl<const N: u128> HasNot for IsMultipleOf<N> {
    type Not = NotMultipleOf<N>;
}
// SAFETY: Strictly involutive inverse of the forward `HasNot` impl.
unsafe impl<const N: u128> HasNot for NotMultipleOf<N> {
    type Not = IsMultipleOf<N>;
}

// SAFETY: `IsPowerOfTwo` and `NotPowerOfTwo` share identical input domains with strictly complementary truth values.
unsafe impl HasNot for IsPowerOfTwo {
    type Not = NotPowerOfTwo;
}
// SAFETY: Strictly involutive inverse of the forward `HasNot` impl.
unsafe impl HasNot for NotPowerOfTwo {
    type Not = IsPowerOfTwo;
}

mod for_builtin;
mod for_core;
