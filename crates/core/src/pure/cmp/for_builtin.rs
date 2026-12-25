//! [`BaseEq`] / [`BaseOrd`] implementations for Rust built-in types (scalars, `12×12` primitive integer matrix, slice/array views, and tuple views).

use core::cmp::Ordering;

use crate::pure::ty::HasBase;
use crate::pure::view::{ArrayView, SliceView, TupleView};

use super::{BaseEq, BaseOrd, PureEq, PureOrd};

impl_same_base_ord!((), bool, char, str);

// ============================================================================
// 1. `12×12` primitive integer matrix: register-width optimal cross-type comparison without intermediates
// ============================================================================

macro_rules! impl_int_pair_exact {
    // 1. Same-type direct primitive comparison
    (@same $T:ty) => {
        // SAFETY: Same-type primitive integers compare directly by value, satisfying single-representation Leibniz strong equality.
        unsafe impl<L, R> BaseEq<$T, L, R> for $T
        where
            L: ?Sized + HasBase<Base = $T>,
            R: ?Sized + HasBase<Base = $T>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                *lhs.as_base() == *rhs.as_base()
            }
        }

        // SAFETY: Same-type primitive integers use direct primitive total ordering, strictly consistent with `BaseEq`.
        unsafe impl<L, R> BaseOrd<$T, L, R> for $T
        where
            L: ?Sized + HasBase<Base = $T>,
            R: ?Sized + HasBase<Base = $T>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                lhs.as_base().cmp(rhs.as_base())
            }
        }
    };

    // 2. Lossless `From` widening from narrower to wider type (unsigned->wider unsigned, signed->wider signed, unsigned->strictly wider signed)
    (@widen $Narrow:ty, $Wide:ty) => {
        // SAFETY: `$Wide::from` is a lossless injective embedding in the integer domain `Z`; cross-type value equality is symmetric and transitive.
        unsafe impl<L, R> BaseEq<$Wide, L, R> for $Narrow
        where
            L: ?Sized + HasBase<Base = $Narrow>,
            R: ?Sized + HasBase<Base = $Wide>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                <$Wide>::from(*lhs.as_base()) == *rhs.as_base()
            }
        }

        // SAFETY: Strictly consistent with `BaseEq`, forming an order-preserving embedding in `Z`.
        unsafe impl<L, R> BaseOrd<$Wide, L, R> for $Narrow
        where
            L: ?Sized + HasBase<Base = $Narrow>,
            R: ?Sized + HasBase<Base = $Wide>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                <$Wide>::from(*lhs.as_base()).cmp(rhs.as_base())
            }
        }

        // SAFETY: Strictly symmetric to `$Narrow vs $Wide`.
        unsafe impl<L, R> BaseEq<$Narrow, L, R> for $Wide
        where
            L: ?Sized + HasBase<Base = $Wide>,
            R: ?Sized + HasBase<Base = $Narrow>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                *lhs.as_base() == <$Wide>::from(*rhs.as_base())
            }
        }

        // SAFETY: Strictly reverse-symmetric to `$Narrow vs $Wide`.
        unsafe impl<L, R> BaseOrd<$Narrow, L, R> for $Wide
        where
            L: ?Sized + HasBase<Base = $Wide>,
            R: ?Sized + HasBase<Base = $Narrow>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                lhs.as_base().cmp(&<$Wide>::from(*rhs.as_base()))
            }
        }
    };

    // 3. Unsigned `$U` vs signed `$S` of equal or narrower width (`$U` width >= `$S`): check `$S < 0` first, then losslessly widen non-negative `cast_unsigned()` into `$U`
    (@u_ge_s $U:ty, $S:ty) => {
        // SAFETY: When `s < 0`, every non-negative integer `u` is strictly greater than `s`; when `s >= 0`, `s.cast_unsigned()` equals `s` and embeds losslessly into `$U`.
        unsafe impl<L, R> BaseEq<$S, L, R> for $U
        where
            L: ?Sized + HasBase<Base = $U>,
            R: ?Sized + HasBase<Base = $S>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                let s = *rhs.as_base();
                s >= 0 && *lhs.as_base() == <$U>::from(s.cast_unsigned())
            }
        }

        // SAFETY: Strictly consistent with `BaseEq`, forming an order-preserving comparison in `Z`.
        unsafe impl<L, R> BaseOrd<$S, L, R> for $U
        where
            L: ?Sized + HasBase<Base = $U>,
            R: ?Sized + HasBase<Base = $S>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                let s = *rhs.as_base();
                if s < 0 {
                    Ordering::Greater
                } else {
                    lhs.as_base().cmp(&<$U>::from(s.cast_unsigned()))
                }
            }
        }

        // SAFETY: Strictly symmetric to `$U vs $S`.
        unsafe impl<L, R> BaseEq<$U, L, R> for $S
        where
            L: ?Sized + HasBase<Base = $S>,
            R: ?Sized + HasBase<Base = $U>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                let s = *lhs.as_base();
                s >= 0 && <$U>::from(s.cast_unsigned()) == *rhs.as_base()
            }
        }

        // SAFETY: Strictly reverse-symmetric to `$U vs $S`.
        unsafe impl<L, R> BaseOrd<$U, L, R> for $S
        where
            L: ?Sized + HasBase<Base = $S>,
            R: ?Sized + HasBase<Base = $U>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                let s = *lhs.as_base();
                if s < 0 {
                    Ordering::Less
                } else {
                    <$U>::from(s.cast_unsigned()).cmp(rhs.as_base())
                }
            }
        }
    };

    // 4. Platform-independent exact lossless comparisons involving `usize`/`isize` (compiled to native register comparisons via `TryFrom` without overflow)
    (@try_cmp $A:ty, $B:ty => $cmp_fn:expr) => {
        // SAFETY: `$cmp_fn` is exact and lossless in `Z` for all pointer widths, total, and side-effect-free.
        unsafe impl<L, R> BaseEq<$B, L, R> for $A
        where
            L: ?Sized + HasBase<Base = $A>,
            R: ?Sized + HasBase<Base = $B>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                ($cmp_fn)(*lhs.as_base(), *rhs.as_base()).is_eq()
            }
        }

        // SAFETY: Strictly consistent with `BaseEq`, forming a strict total order across `Z`.
        unsafe impl<L, R> BaseOrd<$B, L, R> for $A
        where
            L: ?Sized + HasBase<Base = $A>,
            R: ?Sized + HasBase<Base = $B>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                ($cmp_fn)(*lhs.as_base(), *rhs.as_base())
            }
        }

        // SAFETY: Strictly symmetric to the forward direction.
        unsafe impl<L, R> BaseEq<$A, L, R> for $B
        where
            L: ?Sized + HasBase<Base = $B>,
            R: ?Sized + HasBase<Base = $A>,
        {
            #[inline]
            fn eq(lhs: &L, rhs: &R) -> bool {
                ($cmp_fn)(*rhs.as_base(), *lhs.as_base()).is_eq()
            }
        }

        // SAFETY: Strictly reverse-symmetric to the forward direction.
        unsafe impl<L, R> BaseOrd<$A, L, R> for $B
        where
            L: ?Sized + HasBase<Base = $B>,
            R: ?Sized + HasBase<Base = $A>,
        {
            #[inline]
            fn cmp(lhs: &L, rhs: &R) -> Ordering {
                ($cmp_fn)(*rhs.as_base(), *lhs.as_base()).reverse()
            }
        }
    };
}

// 12 diagonal pairs (same-type native instructions)
impl_int_pair_exact!(@same u8);
impl_int_pair_exact!(@same u16);
impl_int_pair_exact!(@same u32);
impl_int_pair_exact!(@same u64);
impl_int_pair_exact!(@same u128);
impl_int_pair_exact!(@same usize);
impl_int_pair_exact!(@same i8);
impl_int_pair_exact!(@same i16);
impl_int_pair_exact!(@same i32);
impl_int_pair_exact!(@same i64);
impl_int_pair_exact!(@same i128);
impl_int_pair_exact!(@same isize);

// Unsigned × unsigned (10 fixed-width pairs + 2 pairs of u8/u16 vs usize)
impl_int_pair_exact!(@widen u8, u16);
impl_int_pair_exact!(@widen u8, u32);
impl_int_pair_exact!(@widen u8, u64);
impl_int_pair_exact!(@widen u8, u128);
impl_int_pair_exact!(@widen u8, usize);
impl_int_pair_exact!(@widen u16, u32);
impl_int_pair_exact!(@widen u16, u64);
impl_int_pair_exact!(@widen u16, u128);
impl_int_pair_exact!(@widen u16, usize);
impl_int_pair_exact!(@widen u32, u64);
impl_int_pair_exact!(@widen u32, u128);
impl_int_pair_exact!(@widen u64, u128);

// Signed × signed (10 fixed-width pairs + 2 pairs of i8/i16 vs isize)
impl_int_pair_exact!(@widen i8, i16);
impl_int_pair_exact!(@widen i8, i32);
impl_int_pair_exact!(@widen i8, i64);
impl_int_pair_exact!(@widen i8, i128);
impl_int_pair_exact!(@widen i8, isize);
impl_int_pair_exact!(@widen i16, i32);
impl_int_pair_exact!(@widen i16, i64);
impl_int_pair_exact!(@widen i16, i128);
impl_int_pair_exact!(@widen i16, isize);
impl_int_pair_exact!(@widen i32, i64);
impl_int_pair_exact!(@widen i32, i128);
impl_int_pair_exact!(@widen i64, i128);

// Unsigned × strictly wider signed (10 pairs, single branchless instruction)
impl_int_pair_exact!(@widen u8, i16);
impl_int_pair_exact!(@widen u8, i32);
impl_int_pair_exact!(@widen u8, i64);
impl_int_pair_exact!(@widen u8, i128);
impl_int_pair_exact!(@widen u16, i32);
impl_int_pair_exact!(@widen u16, i64);
impl_int_pair_exact!(@widen u16, i128);
impl_int_pair_exact!(@widen u32, i64);
impl_int_pair_exact!(@widen u32, i128);
impl_int_pair_exact!(@widen u64, i128);

// Unsigned × equal-or-narrower signed (15 fixed-width pairs + 3 pairs of usize vs i8/i16/isize)
impl_int_pair_exact!(@u_ge_s u8, i8);
impl_int_pair_exact!(@u_ge_s u16, i8);
impl_int_pair_exact!(@u_ge_s u16, i16);
impl_int_pair_exact!(@u_ge_s u32, i8);
impl_int_pair_exact!(@u_ge_s u32, i16);
impl_int_pair_exact!(@u_ge_s u32, i32);
impl_int_pair_exact!(@u_ge_s u64, i8);
impl_int_pair_exact!(@u_ge_s u64, i16);
impl_int_pair_exact!(@u_ge_s u64, i32);
impl_int_pair_exact!(@u_ge_s u64, i64);
impl_int_pair_exact!(@u_ge_s u128, i8);
impl_int_pair_exact!(@u_ge_s u128, i16);
impl_int_pair_exact!(@u_ge_s u128, i32);
impl_int_pair_exact!(@u_ge_s u128, i64);
impl_int_pair_exact!(@u_ge_s u128, i128);
impl_int_pair_exact!(@u_ge_s usize, i8);
impl_int_pair_exact!(@u_ge_s usize, i16);
impl_int_pair_exact!(@u_ge_s usize, isize);

// Remaining 14 platform-independent lossless pairs involving `usize`/`isize` vs 32/64/128-bit types or `u8`/`u16` vs `isize`
#[inline]
fn cmp_usize_u32(a: usize, b: u32) -> Ordering {
    usize::try_from(b).map_or(Ordering::Less, |b_us| a.cmp(&b_us))
}
#[inline]
fn cmp_usize_u64(a: usize, b: u64) -> Ordering {
    u64::try_from(a).map_or(Ordering::Greater, |a_u64| a_u64.cmp(&b))
}
#[inline]
fn cmp_usize_u128(a: usize, b: u128) -> Ordering {
    u128::try_from(a).map_or(Ordering::Greater, |a_u128| a_u128.cmp(&b))
}
#[inline]
fn cmp_isize_i32(a: isize, b: i32) -> Ordering {
    isize::try_from(b).map_or(
        if b < 0 {
            Ordering::Greater
        } else {
            Ordering::Less
        },
        |b_is| a.cmp(&b_is),
    )
}
#[inline]
fn cmp_isize_i64(a: isize, b: i64) -> Ordering {
    i64::try_from(a).map_or(
        if a < 0 {
            Ordering::Less
        } else {
            Ordering::Greater
        },
        |a_i64| a_i64.cmp(&b),
    )
}
#[inline]
fn cmp_isize_i128(a: isize, b: i128) -> Ordering {
    i128::try_from(a).map_or(
        if a < 0 {
            Ordering::Less
        } else {
            Ordering::Greater
        },
        |a_i128| a_i128.cmp(&b),
    )
}
#[inline]
fn cmp_usize_i32(a: usize, b: i32) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        cmp_usize_u32(a, b.cast_unsigned())
    }
}
#[inline]
fn cmp_usize_i64(a: usize, b: i64) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        cmp_usize_u64(a, b.cast_unsigned())
    }
}
#[inline]
fn cmp_usize_i128(a: usize, b: i128) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        cmp_usize_u128(a, b.cast_unsigned())
    }
}
#[inline]
fn cmp_u8_isize(a: u8, b: isize) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        usize::from(a).cmp(&b.cast_unsigned())
    }
}
#[inline]
fn cmp_u16_isize(a: u16, b: isize) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        usize::from(a).cmp(&b.cast_unsigned())
    }
}
#[inline]
fn cmp_u32_isize(a: u32, b: isize) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        cmp_usize_u32(b.cast_unsigned(), a).reverse()
    }
}
#[inline]
fn cmp_u64_isize(a: u64, b: isize) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        cmp_usize_u64(b.cast_unsigned(), a).reverse()
    }
}
#[inline]
fn cmp_u128_isize(a: u128, b: isize) -> Ordering {
    if b < 0 {
        Ordering::Greater
    } else {
        cmp_usize_u128(b.cast_unsigned(), a).reverse()
    }
}

impl_int_pair_exact!(@try_cmp usize, u32 => cmp_usize_u32);
impl_int_pair_exact!(@try_cmp usize, u64 => cmp_usize_u64);
impl_int_pair_exact!(@try_cmp usize, u128 => cmp_usize_u128);
impl_int_pair_exact!(@try_cmp isize, i32 => cmp_isize_i32);
impl_int_pair_exact!(@try_cmp isize, i64 => cmp_isize_i64);
impl_int_pair_exact!(@try_cmp isize, i128 => cmp_isize_i128);
impl_int_pair_exact!(@try_cmp usize, i32 => cmp_usize_i32);
impl_int_pair_exact!(@try_cmp usize, i64 => cmp_usize_i64);
impl_int_pair_exact!(@try_cmp usize, i128 => cmp_usize_i128);
impl_int_pair_exact!(@try_cmp u8, isize => cmp_u8_isize);
impl_int_pair_exact!(@try_cmp u16, isize => cmp_u16_isize);
impl_int_pair_exact!(@try_cmp u32, isize => cmp_u32_isize);
impl_int_pair_exact!(@try_cmp u64, isize => cmp_u64_isize);
impl_int_pair_exact!(@try_cmp u128, isize => cmp_u128_isize);

// ============================================================================
// 2. `BaseEq` / `BaseOrd` for slice, array, and tuple views
// ============================================================================

// SAFETY: `SliceView<T>` vs `SliceView<U>` compares length and elements via `PureEq<U>`; total and reads no physical metadata such as capacity.
unsafe impl<T, U, L, R> BaseEq<SliceView<U>, L, R> for SliceView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = SliceView<T>>,
    R: ?Sized + HasBase<Base = SliceView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw_slice();
        let b = rhs.as_base().as_raw_slice();
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.pure_eq(y))
    }
}

// SAFETY: Element-wise lexicographical comparison via `PureOrd<U>`, strictly consistent with `BaseEq`.
unsafe impl<T, U, L, R> BaseOrd<SliceView<U>, L, R> for SliceView<T>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = SliceView<T>>,
    R: ?Sized + HasBase<Base = SliceView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw_slice();
        let b = rhs.as_base().as_raw_slice();
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.pure_cmp(y);
            if ord.is_ne() {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }
}

// SAFETY: `ArrayView<T, N>` vs `ArrayView<U, M>` compares lengths and elements via `PureEq<U>`; total and consistent with slice semantics.
unsafe impl<T, U, const N: usize, const M: usize, L, R> BaseEq<ArrayView<U, M>, L, R>
    for ArrayView<T, N>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = ArrayView<T, N>>,
    R: ?Sized + HasBase<Base = ArrayView<U, M>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        N == M
            && lhs
                .as_base()
                .as_raw_array()
                .iter()
                .zip(rhs.as_base().as_raw_array().iter())
                .all(|(x, y)| x.pure_eq(y))
    }
}

// SAFETY: Element-wise lexicographical comparison via `PureOrd<U>`, strictly consistent with `BaseEq`.
unsafe impl<T, U, const N: usize, const M: usize, L, R> BaseOrd<ArrayView<U, M>, L, R>
    for ArrayView<T, N>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = ArrayView<T, N>>,
    R: ?Sized + HasBase<Base = ArrayView<U, M>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw_array().as_slice();
        let b = rhs.as_base().as_raw_array().as_slice();
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.pure_cmp(y);
            if ord.is_ne() {
                return ord;
            }
        }
        N.cmp(&M)
    }
}

// SAFETY: Cross-view element-wise `PureEq<U>` comparison between `ArrayView<T, N>` and `SliceView<U>`, strictly symmetric to `SliceView` vs `ArrayView`.
unsafe impl<T, U, const N: usize, L, R> BaseEq<SliceView<U>, L, R> for ArrayView<T, N>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = ArrayView<T, N>>,
    R: ?Sized + HasBase<Base = SliceView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw_array().as_slice();
        let b = rhs.as_base().as_raw_slice();
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.pure_eq(y))
    }
}

// SAFETY: Lexicographical comparison strictly consistent with `BaseEq`.
unsafe impl<T, U, const N: usize, L, R> BaseOrd<SliceView<U>, L, R> for ArrayView<T, N>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = ArrayView<T, N>>,
    R: ?Sized + HasBase<Base = SliceView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw_array().as_slice();
        let b = rhs.as_base().as_raw_slice();
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.pure_cmp(y);
            if ord.is_ne() {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }
}

// SAFETY: Reverse equality implementation strictly symmetric to `ArrayView` vs `SliceView`.
unsafe impl<T, U, const N: usize, L, R> BaseEq<ArrayView<U, N>, L, R> for SliceView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = SliceView<T>>,
    R: ?Sized + HasBase<Base = ArrayView<U, N>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw_slice();
        let b = rhs.as_base().as_raw_array().as_slice();
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.pure_eq(y))
    }
}

// SAFETY: Reverse lexicographical comparison strictly antisymmetric to `ArrayView` vs `SliceView`.
unsafe impl<T, U, const N: usize, L, R> BaseOrd<ArrayView<U, N>, L, R> for SliceView<T>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = SliceView<T>>,
    R: ?Sized + HasBase<Base = ArrayView<U, N>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw_slice();
        let b = rhs.as_base().as_raw_array().as_slice();
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.pure_cmp(y);
            if ord.is_ne() {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }
}

macro_rules! impl_tuple_view_cmp {
    ($( ( [ $(($L:ident, $R:ident, $idx:tt)),* ], ($LastL:ident, $LastR:ident, $last_idx:tt) ) ),+ $(,)?) => {
        $(
            // SAFETY: Tuple views delegate field-by-field to `PureEq` (supporting unsized `?Sized` trailing fields); total, side-effect-free, and consistent with standard tuple equality.
            unsafe impl<$($L, $R,)* $LastL: ?Sized, $LastR: ?Sized, Lhs, Rhs>
                BaseEq<TupleView<($($R,)* $LastR,)>, Lhs, Rhs>
                for TupleView<($($L,)* $LastL,)>
            where
                $($L: PureEq<$R>, $R: PureEq<$L>,)*
                $LastL: PureEq<$LastR>,
                $LastR: PureEq<$LastL>,
                Lhs: ?Sized + HasBase<Base = TupleView<($($L,)* $LastL,)>>,
                Rhs: ?Sized + HasBase<Base = TupleView<($($R,)* $LastR,)>>,
            {
                #[inline]
                fn eq(lhs: &Lhs, rhs: &Rhs) -> bool {
                    let a = lhs.as_base().as_raw();
                    let b = rhs.as_base().as_raw();
                    $(a.$idx.pure_eq(&b.$idx) &&)* a.$last_idx.pure_eq(&b.$last_idx)
                }
            }

            // SAFETY: Tuple views compare left-to-right lexicographically via `PureOrd` (supporting unsized `?Sized` trailing fields), strictly consistent with `BaseEq`.
            unsafe impl<$($L, $R,)* $LastL: ?Sized, $LastR: ?Sized, Lhs, Rhs>
                BaseOrd<TupleView<($($R,)* $LastR,)>, Lhs, Rhs>
                for TupleView<($($L,)* $LastL,)>
            where
                $($L: PureOrd<$R>, $R: PureOrd<$L>,)*
                $LastL: PureOrd<$LastR>,
                $LastR: PureOrd<$LastL>,
                Lhs: ?Sized + HasBase<Base = TupleView<($($L,)* $LastL,)>>,
                Rhs: ?Sized + HasBase<Base = TupleView<($($R,)* $LastR,)>>,
            {
                #[inline]
                fn cmp(lhs: &Lhs, rhs: &Rhs) -> Ordering {
                    let a = lhs.as_base().as_raw();
                    let b = rhs.as_base().as_raw();
                    $(
                        let ord = a.$idx.pure_cmp(&b.$idx);
                        if ord.is_ne() {
                            return ord;
                        }
                    )*
                    a.$last_idx.pure_cmp(&b.$last_idx)
                }
            }
        )+
    };
}

impl_tuple_view_cmp!(
    ([], (L0, R0, 0)),
    ([(L0, R0, 0)], (L1, R1, 1)),
    ([(L0, R0, 0), (L1, R1, 1)], (L2, R2, 2)),
    ([(L0, R0, 0), (L1, R1, 1), (L2, R2, 2)], (L3, R3, 3)),
    (
        [(L0, R0, 0), (L1, R1, 1), (L2, R2, 2), (L3, R3, 3)],
        (L4, R4, 4)
    ),
    (
        [
            (L0, R0, 0),
            (L1, R1, 1),
            (L2, R2, 2),
            (L3, R3, 3),
            (L4, R4, 4)
        ],
        (L5, R5, 5)
    ),
    (
        [
            (L0, R0, 0),
            (L1, R1, 1),
            (L2, R2, 2),
            (L3, R3, 3),
            (L4, R4, 4),
            (L5, R5, 5)
        ],
        (L6, R6, 6)
    ),
    (
        [
            (L0, R0, 0),
            (L1, R1, 1),
            (L2, R2, 2),
            (L3, R3, 3),
            (L4, R4, 4),
            (L5, R5, 5),
            (L6, R6, 6)
        ],
        (L7, R7, 7)
    ),
    (
        [
            (L0, R0, 0),
            (L1, R1, 1),
            (L2, R2, 2),
            (L3, R3, 3),
            (L4, R4, 4),
            (L5, R5, 5),
            (L6, R6, 6),
            (L7, R7, 7)
        ],
        (L8, R8, 8)
    ),
    (
        [
            (L0, R0, 0),
            (L1, R1, 1),
            (L2, R2, 2),
            (L3, R3, 3),
            (L4, R4, 4),
            (L5, R5, 5),
            (L6, R6, 6),
            (L7, R7, 7),
            (L8, R8, 8)
        ],
        (L9, R9, 9)
    ),
    (
        [
            (L0, R0, 0),
            (L1, R1, 1),
            (L2, R2, 2),
            (L3, R3, 3),
            (L4, R4, 4),
            (L5, R5, 5),
            (L6, R6, 6),
            (L7, R7, 7),
            (L8, R8, 8),
            (L9, R9, 9)
        ],
        (L10, R10, 10)
    ),
    (
        [
            (L0, R0, 0),
            (L1, R1, 1),
            (L2, R2, 2),
            (L3, R3, 3),
            (L4, R4, 4),
            (L5, R5, 5),
            (L6, R6, 6),
            (L7, R7, 7),
            (L8, R8, 8),
            (L9, R9, 9),
            (L10, R10, 10)
        ],
        (L11, R11, 11)
    ),
);
