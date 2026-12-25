//! Nullary (0-ary) compile-time constant protocol [`ConstVal`], constant pure function operator [`Const<V>`], and primitive scalar literal carriers.
//!
//! # Two-Layer Orthogonal Design
//!
//! 1. **Type-level constant protocol ([`ConstVal`], safe trait)**:
//!    Binds a compile-time associated constant [`ConstVal::VAL`] to a type marker with `type Value: PureClone`:
//!    - `const VAL` is evaluated by the compiler at compile time, so it cannot perform I/O or read runtime entropy; any evaluation failure or `panic!` is rejected at const-evaluation or monomorphization time (`E0080`);
//!    - `Value: PureClone` ensures every constant value instantiated by [`Const<V>`] produces identical results under every valid [`PureFunc`];
//!    - For types not yet directly supported as stable `const` generics (such as `f32`/`f64`, `&'static str`, fixed-length arrays, or custom immutable structs), downstream crates need zero `unsafe` code: simply implement [`ConstVal`] to plug into nullary constant pipelines.
//! 2. **Nullary pure function operator ([`Const<V>`])**:
//!    Uniformly lifts any `V: ConstVal` into a `PureFunc<()>` (`() -> V::Value`); combine with [`Always<Const<V>>`](crate::func::wire::single::Always)
//!    or [`UnitRight`](crate::func::wire::pair::UnitRight) + [`MapPair`](crate::func::wire::pair::MapPair) to inject constants into any pipeline.
//!
//! # Built-in Literal Carriers
//!
//! - **Primitive scalar literals**: [`Bool<V>`] (see [`func::logic`](crate::func::logic) for nullary boolean predicate aliases [`True`](crate::func::logic::True) / [`False`](crate::func::logic::False) and their negation), [`Char<V>`],
//!   [`U8<V>`]..[`Usize<V>`], and [`I8<V>`]..[`Isize<V>`];
//! - **Standard non-zero integer literals**: [`NonZeroU8<V>`]..[`NonZeroUsize<V>`] and [`NonZeroI8<V>`]..[`NonZeroIsize<V>`]
//!   (parameterized by the underlying primitive `const V`; passing `0` triggers a compile-time `E0080` error when [`ConstVal::VAL`] is evaluated or when a function invoking [`Const::call`] is monomorphized);
//! - **Composite tuple constants**: `()` and `1..=12`-tuples automatically implement [`ConstVal`] whenever each element implements [`ConstVal`] (e.g., `Const<(U8<10>, Bool<true>)>`);
//! - **Refinement-specific literal carriers**: defined alongside their respective refinement modules (e.g., canonical floating-point bit-pattern carriers [`CanonicalF32Bits`](crate::subset::float::CanonicalF32Bits) / [`CanonicalF64Bits`](crate::subset::float::CanonicalF64Bits) in [`crate::subset::float`]).

use core::fmt;
use core::num;

use crate::Invariant;
use crate::pure::func::PureFunc;
use crate::pure::pred::HasNot;
use crate::pure::ty::PureClone;

/// Compile-time constant value protocol: lifts a compile-time associated constant [`Self::VAL`] satisfying [`PureClone`] to the type level (safe to implement).
pub trait ConstVal {
    /// Runtime type of the constant value (must satisfy [`PureClone`]).
    type Value: PureClone;

    /// Compile-time evaluated constant instance.
    const VAL: Self::Value;
}

/// Nullary constant pure function operator: lifts [`V: ConstVal`](ConstVal) into `PureFunc<()>` (`() -> V::Value`).
pub struct Const<V>(Invariant<V>);

impl<V> fmt::Debug for Const<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Const")
    }
}

// SAFETY: `V::VAL` is a compile-time associated constant (evaluation errors are rejected at compile/monomorphization time with `E0080`),
// and `V::Value: PureClone` guarantees each instantiated constant terminates, has no side effects, and evaluates identically under all valid `PureFunc`s.
unsafe impl<V: ConstVal> PureFunc<()> for Const<V> {
    type Output = V::Value;

    #[inline]
    fn call((): ()) -> V::Value {
        V::VAL
    }
}

macro_rules! define_scalar_literals {
    ($( $(#[$meta:meta])* $Name:ident : $Ty:ty ),+ $(,)?) => {
        $(
            $(#[$meta])*
            #[derive(Debug)]
            pub struct $Name<const V: $Ty>(());

            impl<const V: $Ty> ConstVal for $Name<V> {
                type Value = $Ty;
                const VAL: $Ty = V;
            }
        )+
    };
}

define_scalar_literals!(
    /// Compile-time `bool` literal carrier.
    Bool: bool,
    /// Compile-time `char` literal carrier.
    Char: char,
    /// Compile-time `u8` literal carrier.
    U8: u8,
    /// Compile-time `u16` literal carrier.
    U16: u16,
    /// Compile-time `u32` literal carrier.
    U32: u32,
    /// Compile-time `u64` literal carrier.
    U64: u64,
    /// Compile-time `u128` literal carrier.
    U128: u128,
    /// Compile-time `usize` literal carrier.
    Usize: usize,
    /// Compile-time `i8` literal carrier.
    I8: i8,
    /// Compile-time `i16` literal carrier.
    I16: i16,
    /// Compile-time `i32` literal carrier.
    I32: i32,
    /// Compile-time `i64` literal carrier.
    I64: i64,
    /// Compile-time `i128` literal carrier.
    I128: i128,
    /// Compile-time `isize` literal carrier.
    Isize: isize,
);

// SAFETY: `Const<Bool<true>>` and `Const<Bool<false>>` both implement `Pred<()>` only, returning constant `true` and `false` respectively (strictly complementary).
unsafe impl HasNot for Const<Bool<true>> {
    type Not = Const<Bool<false>>;
}

// SAFETY: Strictly symmetric inverse of `Const<Bool<true>>`.
unsafe impl HasNot for Const<Bool<false>> {
    type Not = Const<Bool<true>>;
}

macro_rules! define_nonzero_literals {
    ($( $(#[$meta:meta])* $Name:ident : $Raw:ty => $Nz:ty ),+ $(,)?) => {
        $(
            $(#[$meta])*
            #[derive(Debug)]
            pub struct $Name<const V: $Raw>(());

            impl<const V: $Raw> ConstVal for $Name<V> {
                type Value = $Nz;
                const VAL: $Nz = match <$Nz>::new(V) {
                    Some(nz) => nz,
                    None => panic!("non-zero integer literal parameter must not be zero"),
                };
            }
        )+
    };
}

define_nonzero_literals!(
    /// Compile-time [`core::num::NonZeroU8`] literal carrier.
    ///
    /// ```compile_fail,E0080
    /// use fy_refine_core::func::constant::{ConstVal, NonZeroU8};
    ///
    /// // Passing 0 is rejected directly at compile time when evaluating the associated constant VAL.
    /// const _: core::num::NonZeroU8 = <NonZeroU8<0> as ConstVal>::VAL;
    /// ```
    NonZeroU8: u8 => num::NonZeroU8,
    /// Compile-time [`core::num::NonZeroU16`] literal carrier.
    NonZeroU16: u16 => num::NonZeroU16,
    /// Compile-time [`core::num::NonZeroU32`] literal carrier.
    NonZeroU32: u32 => num::NonZeroU32,
    /// Compile-time [`core::num::NonZeroU64`] literal carrier.
    NonZeroU64: u64 => num::NonZeroU64,
    /// Compile-time [`core::num::NonZeroU128`] literal carrier.
    NonZeroU128: u128 => num::NonZeroU128,
    /// Compile-time [`core::num::NonZeroUsize`] literal carrier.
    NonZeroUsize: usize => num::NonZeroUsize,
    /// Compile-time [`core::num::NonZeroI8`] literal carrier.
    NonZeroI8: i8 => num::NonZeroI8,
    /// Compile-time [`core::num::NonZeroI16`] literal carrier.
    NonZeroI16: i16 => num::NonZeroI16,
    /// Compile-time [`core::num::NonZeroI32`] literal carrier.
    NonZeroI32: i32 => num::NonZeroI32,
    /// Compile-time [`core::num::NonZeroI64`] literal carrier.
    NonZeroI64: i64 => num::NonZeroI64,
    /// Compile-time [`core::num::NonZeroI128`] literal carrier.
    NonZeroI128: i128 => num::NonZeroI128,
    /// Compile-time [`core::num::NonZeroIsize`] literal carrier.
    NonZeroIsize: isize => num::NonZeroIsize,
);

impl ConstVal for () {
    type Value = ();
    const VAL: () = ();
}

macro_rules! impl_tuple_const_val {
    ($( ($($T:ident),+) ),+ $(,)?) => {
        $(
            impl<$($T: ConstVal),+> ConstVal for ($($T,)+) {
                type Value = ($($T::Value,)+);
                const VAL: Self::Value = ($($T::VAL,)+);
            }
        )+
    };
}

impl_tuple_const_val!(
    (T0),
    (T0, T1),
    (T0, T1, T2),
    (T0, T1, T2, T3),
    (T0, T1, T2, T3, T4)
);
impl_tuple_const_val!((T0, T1, T2, T3, T4, T5), (T0, T1, T2, T3, T4, T5, T6));
impl_tuple_const_val!(
    (T0, T1, T2, T3, T4, T5, T6, T7),
    (T0, T1, T2, T3, T4, T5, T6, T7, T8)
);
impl_tuple_const_val!((T0, T1, T2, T3, T4, T5, T6, T7, T8, T9));
impl_tuple_const_val!((T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10));
impl_tuple_const_val!((T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11));

#[cfg(test)]
mod tests {
    use core::cell::RefCell;

    use crate::func::proj::Proj;
    use crate::func::wire::pair::{Fork, MapPair, SplitPairRef, UnitRight};
    use crate::func::wire::single::{Id, Then};
    use crate::pure::func::PureFunc;

    use super::{Bool, Char, Const, ConstVal, I32, NonZeroU16, U8};

    struct StrGreeting;
    impl ConstVal for StrGreeting {
        type Value = &'static str;
        const VAL: &'static str = "fy-refine";
    }

    #[test]
    fn scalar_nonzero_tuple_and_custom_const_vals_work() {
        type TupleConst = Const<(U8<7>, I32<-9>, NonZeroU16<42>, Char<'R'>, Bool<true>)>;
        type AttachConst = Then<UnitRight, MapPair<Id, Const<U8<99>>>>;

        let (a, b, nz, ch, flag) = TupleConst::call(());
        assert_eq!(a, 7);
        assert_eq!(b, -9);
        assert_eq!(nz.get(), 42);
        assert_eq!(ch, 'R');
        assert!(flag);
        assert_eq!(Const::<StrGreeting>::call(()), "fy-refine");
        assert_eq!(Const::<()>::call(()), ());
        assert_eq!(AttachConst::call(5_u16), (5_u16, 99_u8));
    }

    #[test]
    fn unconstrained_ref_clone_and_split_pair_work() {
        // 1. Verify that unconstrained `PureClone for &T` lets a mixed pair containing `RefCell` safely project its pure field multiple times via `Fork<Proj<0>, Proj<0>>` without leaking `&RefCell`
        let mixed = (10_u8, RefCell::new(false));
        let (a, b) = Fork::<Proj<0>, Proj<0>>::call(&mixed);
        assert_eq!((*a, *b), (10, 10));
        *mixed.1.borrow_mut() = true;
        assert!(*mixed.1.borrow());

        // 2. A pure pair splits into component view references with zero copy via `SplitPairRef` (`Fork<Proj<0>, Proj<1>>`)
        let pure_pair = (10_u8, "fy");
        let (left_ref, right_ref) = SplitPairRef::call(&pure_pair);
        assert_eq!(*left_ref, 10);
        assert_eq!(right_ref, "fy");
    }
}
