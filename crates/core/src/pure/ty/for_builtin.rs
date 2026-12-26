//! [`IsBase`], [`PureDrop`], [`PureClone`], and [`PureBorrow`] implementations for Rust built-in types (scalars, slices, arrays, references, raw pointers, tuples, and function pointers).

use super::{IsBase, PureBorrow, PureClone, PureDrop};

impl_pure_leaves!((), bool, char, f32, f64);
impl_pure_leaves!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);
impl_drop_only_unsized_leaves!(str);

impl<T: ?Sized> IsBase for &T {}
impl<T: ?Sized> IsBase for &mut T {}

// SAFETY: Dropping a shared reference `&T` only ends the borrow and never runs the destructor of `T`.
unsafe impl<T: ?Sized> PureDrop for &T {}

// SAFETY: Dropping an exclusive reference `&mut T` only ends the borrow and never runs the destructor of `T`.
unsafe impl<T: ?Sized> PureDrop for &mut T {}

// SAFETY: Copying a shared reference `&T` bitwise-copies the pointer (and fat-pointer metadata); total and side-effect-free. Both references point to the same underlying object,
// so every valid `PureFunc` (whose contract already forbids reading non-exclusive mutable sources or pointer addresses) produces identical results regardless of interior mutability in `T`.
unsafe impl<T: ?Sized> PureClone for &T {}

// SAFETY: Standard `impl<T: ?Sized> Borrow<T> for &T` forwards the shared reference directly; total, side-effect-free, and semantically identical.
unsafe impl<T: ?Sized> PureBorrow<T> for &T {}

// SAFETY: Standard `impl<T: ?Sized> Borrow<T> for &mut T` reborrows as a shared reference; total, side-effect-free, and consistent with underlying equality/ordering/hashing.
unsafe impl<T: ?Sized> PureBorrow<T> for &mut T {}

macro_rules! impl_pure_raw_ptrs {
    ($($Ptr:ty),+ $(,)?) => {
        $(
            impl<T: ?Sized> IsBase for $Ptr {}

            // SAFETY: Dropping a raw pointer is a no-op and never drops the pointee.
            unsafe impl<T: ?Sized> PureDrop for $Ptr {}

            // SAFETY: Raw pointers are `Copy`; bitwise-copying the pointer is total and side-effect-free, and valid `PureFunc` cannot read physical addresses.
            unsafe impl<T: ?Sized> PureClone for $Ptr {}
        )+
    };
}

impl_pure_raw_ptrs!(*const T, *mut T);

impl<T> IsBase for [T] {}
// SAFETY: Dropping a slice drops elements in order; when `T: PureDrop`, total and free of externally observable side effects.
unsafe impl<T: PureDrop> PureDrop for [T] {}

impl<T, const N: usize> IsBase for [T; N] {}
// SAFETY: Dropping a fixed-size array drops elements in order; when `T: PureDrop`, total and free of externally observable side effects.
unsafe impl<T: PureDrop, const N: usize> PureDrop for [T; N] {}
// SAFETY: Standard `[T; N]::clone` calls `T::clone` per element; when `T: PureClone`, total, side-effect-free, and element-wise faithful.
unsafe impl<T: PureClone, const N: usize> PureClone for [T; N] {}

// SAFETY: Standard `impl<T, const N: usize> Borrow<[T]> for [T; N]` converts at zero cost to a slice reference with identical `Eq`/`Ord`/`Hash`.
unsafe impl<T, const N: usize> PureBorrow<[T]> for [T; N] {}

macro_rules! impl_pure_tuples {
    ($( ( [$($T:ident),*], $Last:ident ) ),+ $(,)?) => {
        $(
            impl<$($T,)* $Last: ?Sized> IsBase for ($($T,)* $Last,) {}

            // SAFETY: Tuples drop fields in order; when all fields satisfy `PureDrop`, total and free of externally observable side effects.
            unsafe impl<$($T: PureDrop,)* $Last: ?Sized + PureDrop> PureDrop for ($($T,)* $Last,) {}

            // SAFETY: Standard tuple `Clone` calls `Clone::clone` per field; when all fields satisfy `PureClone`, total, side-effect-free, and faithful.
            unsafe impl<$($T: PureClone,)* $Last: PureClone> PureClone for ($($T,)* $Last,) {}
        )+
    };
}

impl_pure_tuples!(
    ([], T0),
    ([T0], T1),
    ([T0, T1], T2),
    ([T0, T1, T2], T3),
    ([T0, T1, T2, T3], T4),
    ([T0, T1, T2, T3, T4], T5),
    ([T0, T1, T2, T3, T4, T5], T6),
    ([T0, T1, T2, T3, T4, T5, T6], T7),
    ([T0, T1, T2, T3, T4, T5, T6, T7], T8),
    ([T0, T1, T2, T3, T4, T5, T6, T7, T8], T9),
    ([T0, T1, T2, T3, T4, T5, T6, T7, T8, T9], T10),
    ([T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10], T11),
);

// Rust function pointers (0..=12 arguments): granted `IsBase + PureDrop + PureClone` only (intentionally omitting `HasView`/`PureEq`/`PureHash` to avoid exposing non-canonical cross-CGU code addresses).
macro_rules! impl_pure_fn_ptrs {
    ($( ( $($A:ident),* ) ),+ $(,)?) => {
        $(
            impl<R, $($A),*> IsBase for fn($($A),*) -> R {}
            // SAFETY: Dropping a function pointer is a no-op with no side effects.
            unsafe impl<R, $($A),*> PureDrop for fn($($A),*) -> R {}
            // SAFETY: Function pointers are `Copy`; bitwise copying is total and side-effect-free, and exposes no `HasView` surface.
            unsafe impl<R, $($A),*> PureClone for fn($($A),*) -> R {}
        )+
    };
}

impl_pure_fn_ptrs!(
    (),
    (A0),
    (A0, A1),
    (A0, A1, A2),
    (A0, A1, A2, A3),
    (A0, A1, A2, A3, A4),
    (A0, A1, A2, A3, A4, A5),
    (A0, A1, A2, A3, A4, A5, A6),
    (A0, A1, A2, A3, A4, A5, A6, A7),
    (A0, A1, A2, A3, A4, A5, A6, A7, A8),
    (A0, A1, A2, A3, A4, A5, A6, A7, A8, A9),
    (A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10),
    (A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11),
);
