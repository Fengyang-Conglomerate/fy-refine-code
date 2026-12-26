//! Variant namespace [`boolean`] and [`BaseEnum`] / [`BaseVariantCheck`] / [`BaseVariantExtract`] / [`HasVariants`] / [`VariantCheck`] / [`VariantExtract`] / [`VariantInject`] implementations for Rust's built-in `bool`.

use super::{
    BaseEnum, BaseVariantCheck, BaseVariantExtract, HasVariants, Next, Nil, Variant, VariantCheck,
    VariantExtract, VariantInject, VariantList, Zero,
};

/// Enum family and variant marker namespace for `bool` ([`boolean::Enum`], [`boolean::True`], [`boolean::False`]).
pub mod boolean {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for `bool`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for `true` (slot 0: `Zero`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct True;

    /// Variant marker for `false` (slot 1: `Next<Zero>`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct False;

    impl Variant for True {
        type Enum = Enum;
        type Index = Zero;
    }

    impl Variant for False {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

// SAFETY: `bool` has exactly two mutually exclusive exhaustive variants: `true` (slot 0) and `false` (slot 1).
unsafe impl HasVariants for bool {
    type Enum = boolean::Enum;
    type Variants = VariantList<boolean::True, (), VariantList<boolean::False, (), Nil>>;
}

// SAFETY: Read-only check `*self == true`.
unsafe impl VariantCheck<boolean::True> for bool {
    #[inline]
    fn is_variant(&self) -> bool {
        *self
    }
}

// SAFETY: Read-only check `*self == false`.
unsafe impl VariantCheck<boolean::False> for bool {
    #[inline]
    fn is_variant(&self) -> bool {
        !*self
    }
}

// SAFETY: Returns `Ok(())` for `true` or returns `Err(false)` intact.
unsafe impl VariantExtract<boolean::True> for bool {
    type Payload = ();

    #[inline]
    fn extract(self) -> Result<(), Self> {
        if self { Ok(()) } else { Err(false) }
    }
}

// SAFETY: Returns `Ok(())` for `false` or returns `Err(true)` intact.
unsafe impl VariantExtract<boolean::False> for bool {
    type Payload = ();

    #[inline]
    fn extract(self) -> Result<(), Self> {
        if self { Err(true) } else { Ok(()) }
    }
}

// SAFETY: Constructs `true` with no side effects.
unsafe impl VariantInject<boolean::True> for bool {
    type Payload = ();

    #[inline]
    fn inject((): ()) -> Self {
        true
    }
}

// SAFETY: Constructs `false` with no side effects.
unsafe impl VariantInject<boolean::False> for bool {
    type Payload = ();

    #[inline]
    fn inject((): ()) -> Self {
        false
    }
}

// SAFETY: `bool` is its own `IsBase` root view with exactly two mutually exclusive exhaustive variants `true` and `false`.
unsafe impl BaseEnum for bool {
    type Enum = boolean::Enum;
    type Variants = VariantList<boolean::True, (), VariantList<boolean::False, (), Nil>>;
}

// SAFETY: Read-only check `*self == true`; total and side-effect-free.
unsafe impl BaseVariantCheck<boolean::True> for bool {
    #[inline]
    fn is_variant_base(&self) -> bool {
        *self
    }
}

// SAFETY: Read-only check `*self == false`; total and side-effect-free.
unsafe impl BaseVariantCheck<boolean::False> for bool {
    #[inline]
    fn is_variant_base(&self) -> bool {
        !*self
    }
}

// SAFETY: Read-only check `*input == true`; total and side-effect-free.
unsafe impl<'a> BaseVariantExtract<boolean::True, &'a bool> for bool {
    type Payload = ();

    #[inline]
    fn extract_base(input: &'a bool) -> Option<()> {
        (*input).then_some(())
    }
}

// SAFETY: Read-only check `*input == false`; total and side-effect-free.
unsafe impl<'a> BaseVariantExtract<boolean::False, &'a bool> for bool {
    type Payload = ();

    #[inline]
    fn extract_base(input: &'a bool) -> Option<()> {
        (!*input).then_some(())
    }
}
