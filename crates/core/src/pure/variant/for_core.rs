//! Variant namespaces and enum protocol implementations for `core` enums (`Infallible`, `Option`, `Poll`, `Result`, `ControlFlow`, `Ordering`, `Bound`, `FpCategory`, `IpAddr`, `SocketAddr`, and their pure observation views).

use core::cmp::Ordering;
use core::convert::Infallible;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use core::num::FpCategory;
use core::ops::{Bound, ControlFlow};
use core::task::Poll;

use crate::pure::view::{BoundView, ControlFlowView, HasView, OptionView, PollView, ResultView};

use super::{
    BaseEnum, BaseVariantCheck, BaseVariantExtract, HasVariants, Next, Nil, Variant, VariantCheck,
    VariantExtract, VariantInject, VariantList, Zero,
};

// ============================================================================
// 1. `Infallible` (zero-variant empty enum)
// ============================================================================

// SAFETY: `Infallible` has no reachable variants; its variant roster is strictly `Nil`.
unsafe impl HasVariants for Infallible {
    type Enum = Self;
    type Variants = Nil;
}

// SAFETY: `Infallible` is its own root view with no reachable variants.
unsafe impl BaseEnum for Infallible {
    type Enum = Self;
    type Variants = Nil;
}

// ============================================================================
// 2. `Option<T>` and `OptionView<T>` (namespace `option`)
// ============================================================================

/// Enum family and variant marker namespace for [`Option<T>`] ([`option::Enum`], [`option::Some`], [`option::None`]).
pub mod option {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`Option`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`Option::Some`] (slot 0: `Zero`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Some;

    /// Variant marker for [`Option::None`] (slot 1: `Next<Zero>`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct None;

    impl Variant for Some {
        type Enum = Enum;
        type Index = Zero;
    }

    impl Variant for None {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

// SAFETY: `Option<T>` has exactly two mutually exclusive exhaustive variants: `Some` (slot 0, raw payload `T`) and `None` (slot 1, raw payload `()`).
unsafe impl<T> HasVariants for Option<T> {
    type Enum = option::Enum;
    type Variants = VariantList<option::Some, T, VariantList<option::None, (), Nil>>;
}

// SAFETY: Checks discriminant only without touching inner payload.
unsafe impl<T> VariantCheck<option::Some> for Option<T> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_some()
    }
}

// SAFETY: Checks discriminant only without touching inner payload.
unsafe impl<T> VariantCheck<option::None> for Option<T> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_none()
    }
}

// SAFETY: Moves out payload `v` for `Some(v)`, or returns `None` intact.
unsafe impl<T> VariantExtract<option::Some> for Option<T> {
    type Payload = T;

    #[inline]
    fn extract(self) -> Result<T, Self> {
        match self {
            Self::Some(v) => Ok(v),
            Self::None => Err(Self::None),
        }
    }
}

// SAFETY: Returns `Ok(())` for `None`, or returns `Some(v)` intact.
unsafe impl<T> VariantExtract<option::None> for Option<T> {
    type Payload = ();

    #[inline]
    fn extract(self) -> Result<(), Self> {
        match self {
            Self::None => Ok(()),
            other @ Self::Some(_) => Err(other),
        }
    }
}

// SAFETY: Purely constructs `Some(payload)`.
unsafe impl<T> VariantInject<option::Some> for Option<T> {
    type Payload = T;

    #[inline]
    fn inject(payload: T) -> Self {
        Self::Some(payload)
    }
}

// SAFETY: Purely constructs `None`.
unsafe impl<T> VariantInject<option::None> for Option<T> {
    type Payload = ();

    #[inline]
    fn inject((): ()) -> Self {
        Self::None
    }
}

// SAFETY: `OptionView<T>` transparently wraps `Option<T>` with two mutually exclusive exhaustive variants `Some` and `None`.
unsafe impl<T> BaseEnum for OptionView<T> {
    type Enum = option::Enum;
    type Variants = VariantList<option::Some, T, VariantList<option::None, (), Nil>>;
}

// SAFETY: Checks `is_some()` discriminant only without reading inner payload (allowing `Option<Cell<u8>>`).
unsafe impl<T> BaseVariantCheck<option::Some> for OptionView<T> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_some()
    }
}

// SAFETY: Checks `is_none()` discriminant only without reading inner payload.
unsafe impl<T> BaseVariantCheck<option::None> for OptionView<T> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_none()
    }
}

// SAFETY: Reduces `Some` payload to `&'a T::View` via `OptionView::as_view`, upholding the view firewall and implicit lifetime.
unsafe impl<'a, T: HasView> BaseVariantExtract<option::Some, &'a OptionView<T>> for OptionView<T> {
    type Payload = &'a T::View;

    #[inline]
    fn extract_base(input: &'a OptionView<T>) -> Option<&'a T::View> {
        input.as_view()
    }
}

// SAFETY: Reads discriminant only without touching inner payload (allowing interior-mutable carriers like `Option<Cell<u8>>`).
unsafe impl<'a, T> BaseVariantExtract<option::None, &'a OptionView<T>> for OptionView<T> {
    type Payload = ();

    #[inline]
    fn extract_base(input: &'a OptionView<T>) -> Option<()> {
        input.is_none().then_some(())
    }
}

// ============================================================================
// 3. `Result<T, E>` and `ResultView<T, E>` (namespace `result`)
// ============================================================================

/// Enum family and variant marker namespace for [`Result<T, E>`] ([`result::Enum`], [`result::Ok`], [`result::Err`]).
pub mod result {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`Result`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`Result::Ok`] (slot 0: `Zero`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Ok;

    /// Variant marker for [`Result::Err`] (slot 1: `Next<Zero>`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Err;

    impl Variant for Ok {
        type Enum = Enum;
        type Index = Zero;
    }

    impl Variant for Err {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

// SAFETY: `Result<T, E>` has exactly two mutually exclusive exhaustive variants: `Ok` (slot 0, payload `T`) and `Err` (slot 1, payload `E`).
unsafe impl<T, E> HasVariants for Result<T, E> {
    type Enum = result::Enum;
    type Variants = VariantList<result::Ok, T, VariantList<result::Err, E, Nil>>;
}

// SAFETY: Checks `is_ok()` discriminant only without touching payloads.
unsafe impl<T, E> VariantCheck<result::Ok> for Result<T, E> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_ok()
    }
}

// SAFETY: Checks `is_err()` discriminant only without touching payloads.
unsafe impl<T, E> VariantCheck<result::Err> for Result<T, E> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_err()
    }
}

// SAFETY: Moves out payload `v` for `Ok(v)`, or returns `Err(e)` intact.
unsafe impl<T, E> VariantExtract<result::Ok> for Result<T, E> {
    type Payload = T;

    #[inline]
    fn extract(self) -> Result<T, Self> {
        match self {
            Self::Ok(v) => Ok(v),
            other @ Self::Err(_) => Err(other),
        }
    }
}

// SAFETY: Moves out payload `e` for `Err(e)`, or returns `Ok(v)` intact.
unsafe impl<T, E> VariantExtract<result::Err> for Result<T, E> {
    type Payload = E;

    #[inline]
    fn extract(self) -> Result<E, Self> {
        match self {
            Self::Err(e) => Ok(e),
            other @ Self::Ok(_) => Err(other),
        }
    }
}

// SAFETY: Purely constructs `Ok(payload)`.
unsafe impl<T, E> VariantInject<result::Ok> for Result<T, E> {
    type Payload = T;

    #[inline]
    fn inject(payload: T) -> Self {
        Self::Ok(payload)
    }
}

// SAFETY: Purely constructs `Err(payload)`.
unsafe impl<T, E> VariantInject<result::Err> for Result<T, E> {
    type Payload = E;

    #[inline]
    fn inject(payload: E) -> Self {
        Self::Err(payload)
    }
}

// SAFETY: `ResultView<T, E>` transparently wraps `Result<T, E>` with two mutually exclusive exhaustive variants `Ok` and `Err`.
unsafe impl<T, E> BaseEnum for ResultView<T, E> {
    type Enum = result::Enum;
    type Variants = VariantList<result::Ok, T, VariantList<result::Err, E, Nil>>;
}

// SAFETY: Checks `is_ok()` discriminant only without touching payloads (allowing `T`/`E` with interior mutability).
unsafe impl<T, E> BaseVariantCheck<result::Ok> for ResultView<T, E> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_ok()
    }
}

// SAFETY: Checks `is_err()` discriminant only without touching payloads (allowing `T`/`E` with interior mutability).
unsafe impl<T, E> BaseVariantCheck<result::Err> for ResultView<T, E> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_err()
    }
}

// SAFETY: Reduces to `&'a T::View` via `ResultView::ok_view` (requires `HasView` only on `T`, allowing interior-mutable `E`).
unsafe impl<'a, T: HasView, E> BaseVariantExtract<result::Ok, &'a ResultView<T, E>>
    for ResultView<T, E>
{
    type Payload = &'a T::View;

    #[inline]
    fn extract_base(input: &'a ResultView<T, E>) -> Option<&'a T::View> {
        input.ok_view()
    }
}

// SAFETY: Reduces to `&'a E::View` via `ResultView::err_view` (requires `HasView` only on `E`, allowing interior-mutable `T`).
unsafe impl<'a, T, E: HasView> BaseVariantExtract<result::Err, &'a ResultView<T, E>>
    for ResultView<T, E>
{
    type Payload = &'a E::View;

    #[inline]
    fn extract_base(input: &'a ResultView<T, E>) -> Option<&'a E::View> {
        input.err_view()
    }
}

// ============================================================================
// 4. `ControlFlow<B, C>` and `ControlFlowView<B, C>` (namespace `control_flow`)
// ============================================================================

/// Enum family and variant marker namespace for [`ControlFlow<B, C>`] ([`control_flow::Enum`], [`control_flow::Continue`], [`control_flow::Break`]).
pub mod control_flow {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`ControlFlow`](core::ops::ControlFlow).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`ControlFlow::Continue`](core::ops::ControlFlow::Continue) (slot 0: `Zero`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Continue;

    /// Variant marker for [`ControlFlow::Break`](core::ops::ControlFlow::Break) (slot 1: `Next<Zero>`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Break;

    impl Variant for Continue {
        type Enum = Enum;
        type Index = Zero;
    }

    impl Variant for Break {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

// SAFETY: `ControlFlow<B, C>` has exactly two mutually exclusive exhaustive variants: `Continue` (slot 0, payload `C`) and `Break` (slot 1, payload `B`).
unsafe impl<B, C> HasVariants for ControlFlow<B, C> {
    type Enum = control_flow::Enum;
    type Variants =
        VariantList<control_flow::Continue, C, VariantList<control_flow::Break, B, Nil>>;
}

// SAFETY: Checks `is_continue()` discriminant only without touching payloads.
unsafe impl<B, C> VariantCheck<control_flow::Continue> for ControlFlow<B, C> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_continue()
    }
}

// SAFETY: Checks `is_break()` discriminant only without touching payloads.
unsafe impl<B, C> VariantCheck<control_flow::Break> for ControlFlow<B, C> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_break()
    }
}

// SAFETY: Moves out payload `c` for `Continue(c)`, or returns `Break(b)` intact.
unsafe impl<B, C> VariantExtract<control_flow::Continue> for ControlFlow<B, C> {
    type Payload = C;

    #[inline]
    fn extract(self) -> Result<C, Self> {
        match self {
            Self::Continue(c) => Ok(c),
            other @ Self::Break(_) => Err(other),
        }
    }
}

// SAFETY: Moves out payload `b` for `Break(b)`, or returns `Continue(c)` intact.
unsafe impl<B, C> VariantExtract<control_flow::Break> for ControlFlow<B, C> {
    type Payload = B;

    #[inline]
    fn extract(self) -> Result<B, Self> {
        match self {
            Self::Break(b) => Ok(b),
            other @ Self::Continue(_) => Err(other),
        }
    }
}

// SAFETY: Purely constructs `ControlFlow::Continue(payload)`.
unsafe impl<B, C> VariantInject<control_flow::Continue> for ControlFlow<B, C> {
    type Payload = C;

    #[inline]
    fn inject(payload: C) -> Self {
        Self::Continue(payload)
    }
}

// SAFETY: Purely constructs `ControlFlow::Break(payload)`.
unsafe impl<B, C> VariantInject<control_flow::Break> for ControlFlow<B, C> {
    type Payload = B;

    #[inline]
    fn inject(payload: B) -> Self {
        Self::Break(payload)
    }
}

// SAFETY: `ControlFlowView<B, C>` transparently wraps `ControlFlow<B, C>` with two mutually exclusive exhaustive variants `Continue` and `Break`.
unsafe impl<B, C> BaseEnum for ControlFlowView<B, C> {
    type Enum = control_flow::Enum;
    type Variants =
        VariantList<control_flow::Continue, C, VariantList<control_flow::Break, B, Nil>>;
}

// SAFETY: Checks `is_continue()` discriminant only without touching payloads.
unsafe impl<B, C> BaseVariantCheck<control_flow::Continue> for ControlFlowView<B, C> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_continue()
    }
}

// SAFETY: Checks `is_break()` discriminant only without touching payloads.
unsafe impl<B, C> BaseVariantCheck<control_flow::Break> for ControlFlowView<B, C> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_break()
    }
}

// SAFETY: Reduces to `&'a C::View` via `ControlFlowView::continue_view` (requires `HasView` only on `C`).
unsafe impl<'a, B, C: HasView> BaseVariantExtract<control_flow::Continue, &'a ControlFlowView<B, C>>
    for ControlFlowView<B, C>
{
    type Payload = &'a C::View;

    #[inline]
    fn extract_base(input: &'a ControlFlowView<B, C>) -> Option<&'a C::View> {
        input.continue_view()
    }
}

// SAFETY: Reduces to `&'a B::View` via `ControlFlowView::break_view` (requires `HasView` only on `B`).
unsafe impl<'a, B: HasView, C> BaseVariantExtract<control_flow::Break, &'a ControlFlowView<B, C>>
    for ControlFlowView<B, C>
{
    type Payload = &'a B::View;

    #[inline]
    fn extract_base(input: &'a ControlFlowView<B, C>) -> Option<&'a B::View> {
        input.break_view()
    }
}

// ============================================================================
// 5. `Poll<T>` and `PollView<T>` (namespace `poll`)
// ============================================================================

/// Enum family and variant marker namespace for [`Poll<T>`] ([`poll::Enum`], [`poll::Ready`], [`poll::Pending`]).
pub mod poll {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`Poll`](core::task::Poll).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`Poll::Ready`](core::task::Poll::Ready) (slot 0: `Zero`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Ready;

    /// Variant marker for [`Poll::Pending`](core::task::Poll::Pending) (slot 1: `Next<Zero>`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Pending;

    impl Variant for Ready {
        type Enum = Enum;
        type Index = Zero;
    }

    impl Variant for Pending {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

// SAFETY: `Poll<T>` has exactly two mutually exclusive exhaustive variants: `Ready` (slot 0, payload `T`) and `Pending` (slot 1, payload `()`).
unsafe impl<T> HasVariants for Poll<T> {
    type Enum = poll::Enum;
    type Variants = VariantList<poll::Ready, T, VariantList<poll::Pending, (), Nil>>;
}

// SAFETY: Checks `is_ready()` discriminant only without touching payloads.
unsafe impl<T> VariantCheck<poll::Ready> for Poll<T> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_ready()
    }
}

// SAFETY: Checks `is_pending()` discriminant only without touching payloads.
unsafe impl<T> VariantCheck<poll::Pending> for Poll<T> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_pending()
    }
}

// SAFETY: Moves out payload `v` for `Ready(v)`, or returns `Pending` intact.
unsafe impl<T> VariantExtract<poll::Ready> for Poll<T> {
    type Payload = T;

    #[inline]
    fn extract(self) -> Result<T, Self> {
        match self {
            Self::Ready(v) => Ok(v),
            Self::Pending => Err(Self::Pending),
        }
    }
}

// SAFETY: Returns `Ok(())` for `Pending`, or returns `Ready(v)` intact.
unsafe impl<T> VariantExtract<poll::Pending> for Poll<T> {
    type Payload = ();

    #[inline]
    fn extract(self) -> Result<(), Self> {
        match self {
            Self::Pending => Ok(()),
            other @ Self::Ready(_) => Err(other),
        }
    }
}

// SAFETY: Purely constructs `Poll::Ready(payload)`.
unsafe impl<T> VariantInject<poll::Ready> for Poll<T> {
    type Payload = T;

    #[inline]
    fn inject(payload: T) -> Self {
        Self::Ready(payload)
    }
}

// SAFETY: Purely constructs `Poll::Pending`.
unsafe impl<T> VariantInject<poll::Pending> for Poll<T> {
    type Payload = ();

    #[inline]
    fn inject((): ()) -> Self {
        Self::Pending
    }
}

// SAFETY: `PollView<T>` transparently wraps `Poll<T>` with two mutually exclusive exhaustive variants `Ready` and `Pending`.
unsafe impl<T> BaseEnum for PollView<T> {
    type Enum = poll::Enum;
    type Variants = VariantList<poll::Ready, T, VariantList<poll::Pending, (), Nil>>;
}

// SAFETY: Checks `is_ready()` discriminant only without touching payloads.
unsafe impl<T> BaseVariantCheck<poll::Ready> for PollView<T> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_ready()
    }
}

// SAFETY: Checks `is_pending()` discriminant only without touching payloads.
unsafe impl<T> BaseVariantCheck<poll::Pending> for PollView<T> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_pending()
    }
}

// SAFETY: Reduces to `&'a T::View` via `PollView::ready_view`, upholding the view firewall.
unsafe impl<'a, T: HasView> BaseVariantExtract<poll::Ready, &'a PollView<T>> for PollView<T> {
    type Payload = &'a T::View;

    #[inline]
    fn extract_base(input: &'a PollView<T>) -> Option<&'a T::View> {
        input.ready_view()
    }
}

// SAFETY: Reads discriminant only, allowing `T` with interior mutability.
unsafe impl<'a, T> BaseVariantExtract<poll::Pending, &'a PollView<T>> for PollView<T> {
    type Payload = ();

    #[inline]
    fn extract_base(input: &'a PollView<T>) -> Option<()> {
        input.is_pending().then_some(())
    }
}

// ============================================================================
// 6. `Ordering` (namespace `ordering`)
// ============================================================================

/// Enum family and variant marker namespace for [`Ordering`] ([`ordering::Enum`], [`ordering::Less`], [`ordering::Equal`], [`ordering::Greater`]).
pub mod ordering {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`Ordering`](core::cmp::Ordering).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`Ordering::Less`](core::cmp::Ordering::Less) (slot 0).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Less;

    /// Variant marker for [`Ordering::Equal`](core::cmp::Ordering::Equal) (slot 1).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Equal;

    /// Variant marker for [`Ordering::Greater`](core::cmp::Ordering::Greater) (slot 2).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Greater;

    impl Variant for Less {
        type Enum = Enum;
        type Index = Zero;
    }
    impl Variant for Equal {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
    impl Variant for Greater {
        type Enum = Enum;
        type Index = Next<Next<Zero>>;
    }
}

macro_rules! impl_unit_enum_variants {
    ($Ty:ty, $mod_name:ident, [ $($Var:ident),+ $(,)? ]) => {
        $(
            // SAFETY: Compares pure unit-enum discriminant only; total and side-effect-free.
            unsafe impl VariantCheck<$mod_name::$Var> for $Ty {
                #[inline]
                fn is_variant(&self) -> bool {
                    matches!(self, Self::$Var)
                }
            }

            // SAFETY: Returns `Ok(())` on match, or returns the original value intact.
            unsafe impl VariantExtract<$mod_name::$Var> for $Ty {
                type Payload = ();

                #[inline]
                fn extract(self) -> Result<(), Self> {
                    if matches!(self, Self::$Var) {
                        Ok(())
                    } else {
                        Err(self)
                    }
                }
            }

            // SAFETY: Purely constructs the corresponding unit-enum variant.
            unsafe impl VariantInject<$mod_name::$Var> for $Ty {
                type Payload = ();

                #[inline]
                fn inject((): ()) -> Self {
                    Self::$Var
                }
            }

            // SAFETY: Root view is `Self`; reads discriminant only.
            unsafe impl BaseVariantCheck<$mod_name::$Var> for $Ty {
                #[inline]
                fn is_variant_base(&self) -> bool {
                    matches!(self, Self::$Var)
                }
            }

            // SAFETY: Pure unit-variant discriminant extraction.
            unsafe impl<'a> BaseVariantExtract<$mod_name::$Var, &'a Self> for $Ty {
                type Payload = ();

                #[inline]
                fn extract_base(input: &'a Self) -> Option<()> {
                    matches!(input, Self::$Var).then_some(())
                }
            }
        )+
    };
}

// SAFETY: `Ordering` has exactly three mutually exclusive exhaustive variants: `Less`, `Equal`, and `Greater`.
unsafe impl HasVariants for Ordering {
    type Enum = ordering::Enum;
    type Variants = VariantList<
        ordering::Less,
        (),
        VariantList<ordering::Equal, (), VariantList<ordering::Greater, (), Nil>>,
    >;
}

// SAFETY: `Ordering` is its own idempotent root view.
unsafe impl BaseEnum for Ordering {
    type Enum = ordering::Enum;
    type Variants = VariantList<
        ordering::Less,
        (),
        VariantList<ordering::Equal, (), VariantList<ordering::Greater, (), Nil>>,
    >;
}

impl_unit_enum_variants!(Ordering, ordering, [Less, Equal, Greater]);

// ============================================================================
// 7. `Bound<T>` and `BoundView<T>` (namespace `bound`)
// ============================================================================

/// Enum family and variant marker namespace for [`Bound<T>`] ([`bound::Enum`], [`bound::Included`], [`bound::Excluded`], [`bound::Unbounded`]).
pub mod bound {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`Bound`](core::ops::Bound).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`Bound::Included`](core::ops::Bound::Included) (slot 0).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Included;

    /// Variant marker for [`Bound::Excluded`](core::ops::Bound::Excluded) (slot 1).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Excluded;

    /// Variant marker for [`Bound::Unbounded`](core::ops::Bound::Unbounded) (slot 2).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Unbounded;

    impl Variant for Included {
        type Enum = Enum;
        type Index = Zero;
    }
    impl Variant for Excluded {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
    impl Variant for Unbounded {
        type Enum = Enum;
        type Index = Next<Next<Zero>>;
    }
}

// SAFETY: `Bound<T>` has exactly three mutually exclusive exhaustive variants: `Included(T)`, `Excluded(T)`, and `Unbounded`.
unsafe impl<T> HasVariants for Bound<T> {
    type Enum = bound::Enum;
    type Variants = VariantList<
        bound::Included,
        T,
        VariantList<bound::Excluded, T, VariantList<bound::Unbounded, (), Nil>>,
    >;
}

// SAFETY: Checks discriminant only.
unsafe impl<T> VariantCheck<bound::Included> for Bound<T> {
    #[inline]
    fn is_variant(&self) -> bool {
        matches!(self, Self::Included(_))
    }
}

// SAFETY: Checks discriminant only.
unsafe impl<T> VariantCheck<bound::Excluded> for Bound<T> {
    #[inline]
    fn is_variant(&self) -> bool {
        matches!(self, Self::Excluded(_))
    }
}

// SAFETY: Checks discriminant only.
unsafe impl<T> VariantCheck<bound::Unbounded> for Bound<T> {
    #[inline]
    fn is_variant(&self) -> bool {
        matches!(self, Self::Unbounded)
    }
}

// SAFETY: Moves out payload for `Included(v)`, or returns `self` intact.
unsafe impl<T> VariantExtract<bound::Included> for Bound<T> {
    type Payload = T;

    #[inline]
    fn extract(self) -> Result<T, Self> {
        match self {
            Self::Included(v) => Ok(v),
            other => Err(other),
        }
    }
}

// SAFETY: Moves out payload for `Excluded(v)`, or returns `self` intact.
unsafe impl<T> VariantExtract<bound::Excluded> for Bound<T> {
    type Payload = T;

    #[inline]
    fn extract(self) -> Result<T, Self> {
        match self {
            Self::Excluded(v) => Ok(v),
            other => Err(other),
        }
    }
}

// SAFETY: Returns `Ok(())` for `Unbounded`, or returns `self` intact.
unsafe impl<T> VariantExtract<bound::Unbounded> for Bound<T> {
    type Payload = ();

    #[inline]
    fn extract(self) -> Result<(), Self> {
        match self {
            Self::Unbounded => Ok(()),
            other => Err(other),
        }
    }
}

// SAFETY: Purely constructs `Bound::Included`.
unsafe impl<T> VariantInject<bound::Included> for Bound<T> {
    type Payload = T;

    #[inline]
    fn inject(payload: T) -> Self {
        Self::Included(payload)
    }
}

// SAFETY: Purely constructs `Bound::Excluded`.
unsafe impl<T> VariantInject<bound::Excluded> for Bound<T> {
    type Payload = T;

    #[inline]
    fn inject(payload: T) -> Self {
        Self::Excluded(payload)
    }
}

// SAFETY: Purely constructs `Bound::Unbounded`.
unsafe impl<T> VariantInject<bound::Unbounded> for Bound<T> {
    type Payload = ();

    #[inline]
    fn inject((): ()) -> Self {
        Self::Unbounded
    }
}

// SAFETY: `BoundView<T>` transparently wraps `Bound<T>`.
unsafe impl<T> BaseEnum for BoundView<T> {
    type Enum = bound::Enum;
    type Variants = VariantList<
        bound::Included,
        T,
        VariantList<bound::Excluded, T, VariantList<bound::Unbounded, (), Nil>>,
    >;
}

// SAFETY: Checks discriminant only without touching payloads.
unsafe impl<T> BaseVariantCheck<bound::Included> for BoundView<T> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_included()
    }
}

// SAFETY: Checks discriminant only without touching payloads.
unsafe impl<T> BaseVariantCheck<bound::Excluded> for BoundView<T> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_excluded()
    }
}

// SAFETY: Checks discriminant only without touching payloads.
unsafe impl<T> BaseVariantCheck<bound::Unbounded> for BoundView<T> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_unbounded()
    }
}

// SAFETY: Reduces to `&'a T::View` via `BoundView::as_view`, upholding the view firewall.
unsafe impl<'a, T: HasView> BaseVariantExtract<bound::Included, &'a BoundView<T>> for BoundView<T> {
    type Payload = &'a T::View;

    #[inline]
    fn extract_base(input: &'a BoundView<T>) -> Option<&'a T::View> {
        match input.as_view() {
            Bound::Included(v) => Some(v),
            _ => None,
        }
    }
}

// SAFETY: Reduces to `&'a T::View` via `BoundView::as_view`, upholding the view firewall.
unsafe impl<'a, T: HasView> BaseVariantExtract<bound::Excluded, &'a BoundView<T>> for BoundView<T> {
    type Payload = &'a T::View;

    #[inline]
    fn extract_base(input: &'a BoundView<T>) -> Option<&'a T::View> {
        match input.as_view() {
            Bound::Excluded(v) => Some(v),
            _ => None,
        }
    }
}

// SAFETY: Reads discriminant only, allowing `T` with interior mutability.
unsafe impl<'a, T> BaseVariantExtract<bound::Unbounded, &'a BoundView<T>> for BoundView<T> {
    type Payload = ();

    #[inline]
    fn extract_base(input: &'a BoundView<T>) -> Option<()> {
        input.is_unbounded().then_some(())
    }
}

// ============================================================================
// 8. `FpCategory` (namespace `fp_category`)
// ============================================================================

/// Enum family and variant marker namespace for [`FpCategory`] (`Nan` / `Infinite` / `Zero` / `Subnormal` / `Normal`).
pub mod fp_category {
    use super::{Next, Variant, Zero as SlotZero};

    /// Enum-family marker for [`FpCategory`](core::num::FpCategory).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`FpCategory::Nan`](core::num::FpCategory::Nan) (slot 0).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Nan;

    /// Variant marker for [`FpCategory::Infinite`](core::num::FpCategory::Infinite) (slot 1).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Infinite;

    /// Variant marker for [`FpCategory::Zero`](core::num::FpCategory::Zero) (slot 2).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Zero;

    /// Variant marker for [`FpCategory::Subnormal`](core::num::FpCategory::Subnormal) (slot 3).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Subnormal;

    /// Variant marker for [`FpCategory::Normal`](core::num::FpCategory::Normal) (slot 4).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Normal;

    impl Variant for Nan {
        type Enum = Enum;
        type Index = SlotZero;
    }
    impl Variant for Infinite {
        type Enum = Enum;
        type Index = Next<SlotZero>;
    }
    impl Variant for Zero {
        type Enum = Enum;
        type Index = Next<Next<SlotZero>>;
    }
    impl Variant for Subnormal {
        type Enum = Enum;
        type Index = Next<Next<Next<SlotZero>>>;
    }
    impl Variant for Normal {
        type Enum = Enum;
        type Index = Next<Next<Next<Next<SlotZero>>>>;
    }
}

// SAFETY: `FpCategory` has exactly 5 mutually exclusive exhaustive unit variants.
unsafe impl HasVariants for FpCategory {
    type Enum = fp_category::Enum;
    type Variants = VariantList<
        fp_category::Nan,
        (),
        VariantList<
            fp_category::Infinite,
            (),
            VariantList<
                fp_category::Zero,
                (),
                VariantList<fp_category::Subnormal, (), VariantList<fp_category::Normal, (), Nil>>,
            >,
        >,
    >;
}

// SAFETY: `FpCategory` is its own idempotent root view.
unsafe impl BaseEnum for FpCategory {
    type Enum = fp_category::Enum;
    type Variants = <Self as HasVariants>::Variants;
}

impl_unit_enum_variants!(
    FpCategory,
    fp_category,
    [Nan, Infinite, Zero, Subnormal, Normal]
);

// ============================================================================
// 9. `IpAddr` and `SocketAddr` (namespaces `ip_addr` / `socket_addr`)
// ============================================================================

/// Enum family and variant marker namespace for [`IpAddr`] ([`ip_addr::Enum`], [`ip_addr::V4`], [`ip_addr::V6`]).
pub mod ip_addr {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`IpAddr`](core::net::IpAddr).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`IpAddr::V4`](core::net::IpAddr::V4) (slot 0).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct V4;

    /// Variant marker for [`IpAddr::V6`](core::net::IpAddr::V6) (slot 1).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct V6;

    impl Variant for V4 {
        type Enum = Enum;
        type Index = Zero;
    }
    impl Variant for V6 {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

/// Enum family and variant marker namespace for [`SocketAddr`] ([`socket_addr::Enum`], [`socket_addr::V4`], [`socket_addr::V6`]).
pub mod socket_addr {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`SocketAddr`](core::net::SocketAddr).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`SocketAddr::V4`](core::net::SocketAddr::V4) (slot 0).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct V4;

    /// Variant marker for [`SocketAddr::V6`](core::net::SocketAddr::V6) (slot 1).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct V6;

    impl Variant for V4 {
        type Enum = Enum;
        type Index = Zero;
    }
    impl Variant for V6 {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

macro_rules! impl_v4_v6_enum {
    ($Ty:ty, $mod_name:ident, $V4Ty:ty, $V6Ty:ty) => {
        // SAFETY: Has exactly two mutually exclusive exhaustive variants: `V4` (slot 0) and `V6` (slot 1).
        unsafe impl HasVariants for $Ty {
            type Enum = $mod_name::Enum;
            type Variants =
                VariantList<$mod_name::V4, $V4Ty, VariantList<$mod_name::V6, $V6Ty, Nil>>;
        }

        // SAFETY: Checks discriminant only.
        unsafe impl VariantCheck<$mod_name::V4> for $Ty {
            #[inline]
            fn is_variant(&self) -> bool {
                self.is_ipv4()
            }
        }

        // SAFETY: Checks discriminant only.
        unsafe impl VariantCheck<$mod_name::V6> for $Ty {
            #[inline]
            fn is_variant(&self) -> bool {
                self.is_ipv6()
            }
        }

        // SAFETY: Moves out payload for `V4(v)`, or returns `self` intact.
        unsafe impl VariantExtract<$mod_name::V4> for $Ty {
            type Payload = $V4Ty;

            #[inline]
            fn extract(self) -> Result<$V4Ty, Self> {
                match self {
                    Self::V4(v) => Ok(v),
                    other @ Self::V6(_) => Err(other),
                }
            }
        }

        // SAFETY: Moves out payload for `V6(v)`, or returns `self` intact.
        unsafe impl VariantExtract<$mod_name::V6> for $Ty {
            type Payload = $V6Ty;

            #[inline]
            fn extract(self) -> Result<$V6Ty, Self> {
                match self {
                    Self::V6(v) => Ok(v),
                    other @ Self::V4(_) => Err(other),
                }
            }
        }

        // SAFETY: Purely constructs `V4`.
        unsafe impl VariantInject<$mod_name::V4> for $Ty {
            type Payload = $V4Ty;

            #[inline]
            fn inject(payload: $V4Ty) -> Self {
                Self::V4(payload)
            }
        }

        // SAFETY: Purely constructs `V6`.
        unsafe impl VariantInject<$mod_name::V6> for $Ty {
            type Payload = $V6Ty;

            #[inline]
            fn inject(payload: $V6Ty) -> Self {
                Self::V6(payload)
            }
        }

        // SAFETY: `Self` is its own idempotent root view.
        unsafe impl BaseEnum for $Ty {
            type Enum = $mod_name::Enum;
            type Variants =
                VariantList<$mod_name::V4, $V4Ty, VariantList<$mod_name::V6, $V6Ty, Nil>>;
        }

        // SAFETY: Checks discriminant only.
        unsafe impl BaseVariantCheck<$mod_name::V4> for $Ty {
            #[inline]
            fn is_variant_base(&self) -> bool {
                self.is_ipv4()
            }
        }

        // SAFETY: Checks discriminant only.
        unsafe impl BaseVariantCheck<$mod_name::V6> for $Ty {
            #[inline]
            fn is_variant_base(&self) -> bool {
                self.is_ipv6()
            }
        }

        // SAFETY: Borrows the immutable `V4` payload view reference at zero cost.
        unsafe impl<'a> BaseVariantExtract<$mod_name::V4, &'a Self> for $Ty {
            type Payload = &'a $V4Ty;

            #[inline]
            fn extract_base(input: &'a Self) -> Option<&'a $V4Ty> {
                match input {
                    Self::V4(v) => Some(v),
                    Self::V6(_) => None,
                }
            }
        }

        // SAFETY: Borrows the immutable `V6` payload view reference at zero cost.
        unsafe impl<'a> BaseVariantExtract<$mod_name::V6, &'a Self> for $Ty {
            type Payload = &'a $V6Ty;

            #[inline]
            fn extract_base(input: &'a Self) -> Option<&'a $V6Ty> {
                match input {
                    Self::V6(v) => Some(v),
                    Self::V4(_) => None,
                }
            }
        }
    };
}

impl_v4_v6_enum!(IpAddr, ip_addr, Ipv4Addr, Ipv6Addr);
impl_v4_v6_enum!(SocketAddr, socket_addr, SocketAddrV4, SocketAddrV6);
