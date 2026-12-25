//! IEEE 754 floating-point classification and bit-field predicates: provides [`IsNaN`], [`IsInfinite`], [`IsSignBitNeg`] / [`IsSignBitPos`], [`IsNegZero`], [`IsPosZero`], [`IsCanonical`], [`IsRat`], and [`IsInt`] (see [`crate::subset::float`] for companion refinement subsets and monotonic capability unlocking).

use crate::func::cmp::Eq0;
use crate::func::logic::AndFork;
use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::pred::{AutoNot, HasNot, Not};
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;

macro_rules! define_float_ref_preds {
    ($( $(#[$meta:meta])* $Name:ident ),+ $(,)?) => {
        $(
            $(#[$meta])*
            #[derive(Debug)]
            pub struct $Name(());
            impl AutoNot for $Name {}

            // SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc` impl; terminating, side-effect free, reads no non-exclusive mutable sources, and consistent across layers.
            unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for $Name
            where
                T::View: HasBase,
                <T::View as HasBase>::Base: BaseFunc<$Name, &'a T::View, Output = bool>,
            {
                type Output = bool;
                #[inline]
                fn call(input: &'a T) -> bool {
                    <<T::View as HasBase>::Base as BaseFunc<$Name, &'a T::View>>::call(input.view())
                }
            }
        )+
    };
}

define_float_ref_preds!(
    /// IEEE 754 Not-a-Number (`NaN`) predicate (automatically covers raw floats and arbitrary `Subset` layers via `HasBase`).
    IsNaN,
    /// IEEE 754 positive/negative infinity (`±inf`) predicate (automatically covers raw floats and arbitrary `Subset` layers).
    IsInfinite,
    /// IEEE 754 canonical mathematical integer predicate (`+0.0`, `±1.0`, `±2.0`, ...; excludes `-0.0`, `NaN`, `±inf`, and fractional values).
    IsInt,
);

/// IEEE 754 hardware negative sign-bit predicate: returns `true` for `-0.0`, negative finite numbers, `-inf`, and negative-sign `NaN` (negation: [`IsSignBitPos`]).
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::float::IsSignBitNeg;
/// use fy_refine_core::subset::Subset;
///
/// fn reject_int_sign_bit(x: i32) {
///     let _ = Subset::<IsSignBitNeg, i32>::try_from_val(x);
/// }
/// ```
#[derive(Debug)]
pub struct IsSignBitNeg(());

/// IEEE 754 hardware positive sign-bit predicate: returns `true` for `+0.0`, positive finite numbers, `+inf`, and positive-sign `NaN` (negation: [`IsSignBitNeg`]).
#[derive(Debug)]
pub struct IsSignBitPos(());

// SAFETY: Reduces via `HasView` and delegates to the base carrier's `BaseFunc` impl.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for IsSignBitNeg
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<IsSignBitNeg, &'a T::View, Output = bool>,
{
    type Output = bool;
    #[inline]
    fn call(input: &'a T) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<IsSignBitNeg, &'a T::View>>::call(input.view())
    }
}

// SAFETY: Same as above.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for IsSignBitPos
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<IsSignBitPos, &'a T::View, Output = bool>,
{
    type Output = bool;
    #[inline]
    fn call(input: &'a T) -> bool {
        <<T::View as HasBase>::Base as BaseFunc<IsSignBitPos, &'a T::View>>::call(input.view())
    }
}

// SAFETY: The `BaseFunc` contract and symmetric `Pred` bounds guarantee hardware sign-bit predicates partition the exact same domain with strictly complementary boolean outputs.
unsafe impl HasNot for IsSignBitNeg {
    type Not = IsSignBitPos;
}

// SAFETY: Strictly involutive inverse of the forward `HasNot` impl.
unsafe impl HasNot for IsSignBitPos {
    type Not = IsSignBitNeg;
}

/// IEEE 754 hardware negative zero (`-0.0`) predicate alias (`Not<IsNegZero>` folds to `OrFork<Ne0, IsSignBitPos>`).
pub type IsNegZero = AndFork<Eq0, IsSignBitNeg>;

/// IEEE 754 unique positive zero (`+0.0`) predicate alias (`Not<IsPosZero>` folds to `OrFork<Ne0, IsSignBitNeg>`).
pub type IsPosZero = AndFork<Eq0, IsSignBitPos>;

/// Canonical totally ordered float predicate alias: excludes `-0.0` and `NaN`, retaining all finite canonical floats (with unique zero `+0.0`) and `±inf`.
pub type IsCanonical = AndFork<Not<IsNegZero>, Not<IsNaN>>;

/// Canonical finite rational float predicate alias: excludes `-0.0`, `NaN`, and `±inf`.
pub type IsRat = AndFork<IsCanonical, Not<IsInfinite>>;

mod for_builtin;
