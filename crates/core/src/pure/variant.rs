//! Compile-time exhaustive enum-variant matching protocol and neutral two-branch enum: defines type-level linked lists [`Cons`] / [`Nil`], Peano slot indices [`Zero`] / [`Next`],
//! the compile-time variant discharge table [`VariantList`] / [`TakeVariantAt`] / [`AllHandled`], enum-family membership and two-layer discriminant/payload protocols
//! ([`Variant`] / [`BaseEnum`] / [`BaseVariantCheck`] / [`BaseVariantExtract`] / [`BaseHasVariant`] / [`HasVariant`] / [`HasVariants`] / [`VariantCheck`] / [`VariantExtract`] / [`VariantInject`]),
//! match-arm descriptors ([`On`] / [`OnCheck`] / [`Wild`] / [`NegateArm`] / [`NegateArms`] / [`MatchVariants`] / [`SkipVariants`]),
//! built-in per-enum variant namespaces ([`boolean`] / [`option`] / [`poll`] / [`result`] / [`control_flow`] / [`ordering`] / [`bound`] / [`fp_category`] / [`ip_addr`] / [`socket_addr`] / [`if_branch`]),
//! and the neutral two-branch enum [`IfBranch`] (with its canonical pure view [`IfBranchView`]).
//!
//! # Core Mechanism: Enum Membership × Arbitrary Order × Static Exhaustiveness × Decoupled Discriminant/Payload Firewall × Single Shared Context
//!
//! 1. **Explicit Enum-Family Membership**: each variant binds via [`Variant::Enum`] to its enum-family marker (carrying no type parameters for polymorphic reuse across generic instantiations)
//!    and via [`Variant::Index`] to a fixed slot (`Zero`, `Next<Zero>`, ...). All check/extract/inject protocols statically require `V: Variant<Enum = Self::Enum>`.
//! 2. **Fixed Ascending Roster + In-Place Discharge in Any Order**: [`VariantList`] lists slots in fixed ascending order `0, 1, 2, ...` from outside to inside.
//!    For each `On<V, F>` or `OnCheck<V, F>` arm, [`TakeVariantAt`] walks from slot 0 using remaining steps (`Next<RestSteps>` -> `Zero`) and replaces the target slot in place with
//!    `VariantList<Handled, Infallible, Tail>`—all remaining slot indices stay fixed, so arm order is arbitrary and duplicate arms fail to compile.
//! 3. **Wildcard-Free Exhaustiveness Proof & Automatic Uninhabited Exemption**: when an arm list ends with `On` / `OnCheck`, [`AllHandled`] requires every remaining slot to be either discharged as [`Handled`]
//!    or have a raw payload satisfying the sealed [`Uninhabited`] trait (e.g., `Err` in `Result<T, Infallible>` or `Some` in `Option<Infallible>`);
//!    ending with `Wild<G>` covers all remaining variants, while placing `Wild` in any non-final position is statically rejected.
//! 4. **Decoupled Discriminant & Payload Firewall**:
//!    - [`BaseVariantCheck`] / [`VariantCheck`] inspect only the enum discriminant (never touching payloads, allowing interior-mutable payloads such as `Cell`/`RefCell`);
//!      paired with [`OnCheck<V, F>`] (passing `(val, ctx)` intact without unpacking payloads), multiple variants carrying `Cell` can be precisely distinguished without reading any `Cell`;
//!    - [`BaseVariantExtract`] / [`VariantExtract`] impose [`HasView`] independently per variant and yield canonical view payloads;
//!      paired with [`On<V, F>`] (passing `(payload, ctx)`), any arm attempting to read an interior-mutable payload is rejected at compile time;
//!    - Shared references transparently pierce `&T`, `Box`, `Rc`, `Arc`, `Cow`, and arbitrarily nested [`Subset`] via a single blanket impl (`&'a T` -> [`HasView::view`] -> [`HasBase::as_base`]).

use core::cmp::Reverse;
use core::convert::Infallible;
use core::fmt;
use core::mem::ManuallyDrop;
use core::num::{Saturating, Wrapping};
use core::ops::ControlFlow;
use core::pin::Pin;

use crate::Invariant;
use crate::pure::pred::PredOnView;
use crate::pure::ty::{HasBase, IsBase};
use crate::pure::view::HasView;
use crate::subset::Subset;

mod sealed {
    use core::cmp::Reverse;
    use core::convert::Infallible;
    use core::mem::ManuallyDrop;
    use core::num::{Saturating, Wrapping};
    use core::ops::ControlFlow;
    use core::pin::Pin;

    use crate::pure::pred::PredOnView;
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    use crate::pure::ty::HasBase;

    use super::{
        AllHandled, BaseEnum, BaseHasVariant, Cons, IfBranch, Next, Nil, SlotIndex, TakeVariantAt,
        Uninhabited, Variant, VariantList, Zero,
    };

    pub trait IntoConsSealed {}
    impl IntoConsSealed for Nil {}
    impl<Head, Tail> IntoConsSealed for Cons<Head, Tail> {}
    impl IntoConsSealed for () {}

    pub trait SlotIndexSealed {}
    impl SlotIndexSealed for Zero {}
    impl<N> SlotIndexSealed for Next<N> {}

    pub trait UninhabitedSealed {}
    impl UninhabitedSealed for Infallible {}
    impl<T: ?Sized + Uninhabited> UninhabitedSealed for &T {}
    impl<T: ?Sized + Uninhabited> UninhabitedSealed for &mut T {}
    impl<T: ?Sized + Uninhabited> UninhabitedSealed for (T,) {}
    impl<T: ?Sized + Uninhabited> UninhabitedSealed for ManuallyDrop<T> {}
    impl<T: Uninhabited> UninhabitedSealed for Reverse<T> {}
    impl<T: Uninhabited> UninhabitedSealed for Wrapping<T> {}
    impl<T: Uninhabited> UninhabitedSealed for Saturating<T> {}
    impl<P: Uninhabited> UninhabitedSealed for Pin<P> {}
    impl<P: PredOnView<T>, T: ?Sized + HasView + Uninhabited> UninhabitedSealed for Subset<P, T> {}
    impl<T: Uninhabited, E: Uninhabited> UninhabitedSealed for Result<T, E> {}
    impl<B: Uninhabited, C: Uninhabited> UninhabitedSealed for ControlFlow<B, C> {}
    impl<T: Uninhabited, E: Uninhabited> UninhabitedSealed for IfBranch<T, E> {}
    #[cfg(feature = "alloc")]
    impl<T: ?Sized + Uninhabited> UninhabitedSealed for alloc::boxed::Box<T> {}
    #[cfg(feature = "alloc")]
    impl<T: ?Sized + Uninhabited> UninhabitedSealed for alloc::rc::Rc<T> {}
    #[cfg(feature = "alloc")]
    impl<T: ?Sized + Uninhabited> UninhabitedSealed for alloc::sync::Arc<T> {}

    pub trait TakeVariantAtSealed<Steps: SlotIndex, V: Variant> {}
    impl<V: Variant, RawPayload, Tail> TakeVariantAtSealed<Zero, V>
        for VariantList<V, RawPayload, Tail>
    {
    }
    impl<RestSteps: SlotIndex, V: Variant, HeadV, HeadPayload, Tail>
        TakeVariantAtSealed<Next<RestSteps>, V> for VariantList<HeadV, HeadPayload, Tail>
    where
        Tail: TakeVariantAt<RestSteps, V>,
    {
    }

    pub trait AllHandledSealed {}
    impl AllHandledSealed for Nil {}
    impl<V, RawPayload: Uninhabited, Tail: AllHandled> AllHandledSealed
        for VariantList<V, RawPayload, Tail>
    {
    }

    pub trait HasVariantSealed<V: Variant> {}
    impl<V, C> HasVariantSealed<V> for C
    where
        C: ?Sized + HasView + HasBase,
        C::Base: BaseHasVariant<V, C>,
        V: Variant<Enum = <C::Base as BaseEnum>::Enum>,
    {
    }
}

// ============================================================================
// 1. Type-level linked lists (`Nil` / `Cons` / `IntoCons`)
// ============================================================================

/// Empty tail sentinel of a type-level linked list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Nil;

/// Type-level linked list node (`Head` and `Tail`), representing arm lists or skipped-variant lists of arbitrary length.
pub struct Cons<Head, Tail>(Invariant<(Head, Tail)>);

impl<Head, Tail> fmt::Debug for Cons<Head, Tail> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Cons")
    }
}

/// Sealed protocol normalizing tuple syntax (supporting `0..=16` tuples as type-level syntax sugar for arm/variant lists; runtime data tuples follow std at `1..=12`) or [`Cons`] / [`Nil`] lists into [`Cons`] / [`Nil`] form.
///
/// For enums with up to 16 variants, arms can be written directly as `(On<option::Some, F>, On<option::None, G>)`; beyond 16 variants, write nested `Cons<..., Nil>` directly.
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::variant::{IntoCons, Nil};
///
/// struct FakeList;
/// impl IntoCons for FakeList {
///     type Cons = Nil;
/// }
/// ```
pub trait IntoCons: sealed::IntoConsSealed {
    /// Normalized type-level linked list representation.
    type Cons;
}

impl IntoCons for Nil {
    type Cons = Self;
}

impl<Head, Tail> IntoCons for Cons<Head, Tail> {
    type Cons = Self;
}

impl IntoCons for () {
    type Cons = Nil;
}

macro_rules! impl_into_cons_tuple {
    (@build $Last:ident) => {
        Cons<$Last, Nil>
    };
    (@build $Head:ident, $($Tail:ident),+) => {
        Cons<$Head, impl_into_cons_tuple!(@build $($Tail),+)>
    };
    ($($Elem:ident),+ $(,)?) => {
        impl<$($Elem),+> sealed::IntoConsSealed for ($($Elem,)+) {}
        impl<$($Elem),+> IntoCons for ($($Elem,)+) {
            type Cons = impl_into_cons_tuple!(@build $($Elem),+);
        }
    };
}

impl_into_cons_tuple!(A0);
impl_into_cons_tuple!(A0, A1);
impl_into_cons_tuple!(A0, A1, A2);
impl_into_cons_tuple!(A0, A1, A2, A3);
impl_into_cons_tuple!(A0, A1, A2, A3, A4);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6, A7);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12);
impl_into_cons_tuple!(A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13);
impl_into_cons_tuple!(
    A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14
);
impl_into_cons_tuple!(
    A0, A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15
);

// ============================================================================
// 2. Peano type-level slot indices (`Zero` / `Next` / `SlotIndex`)
// ============================================================================

/// Peano natural number `0`: denotes slot 0 in an enum's fixed variant roster (or zero remaining steps).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Zero;

/// Peano successor `N + 1`: denotes the slot immediately following `N` (or `1 + N` remaining steps).
pub struct Next<N>(Invariant<N>);

impl<N> fmt::Debug for Next<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Next")
    }
}

/// Sealed type-level slot index protocol implemented solely by [`Zero`] and recursive [`Next<N>`].
pub trait SlotIndex: sealed::SlotIndexSealed {
    /// Zero-based constant index value (`Zero => 0`, `Next<N> => N::VALUE + 1`).
    const VALUE: usize;
}

impl SlotIndex for Zero {
    const VALUE: usize = 0;
}

impl<N: SlotIndex> SlotIndex for Next<N> {
    const VALUE: usize = N::VALUE + 1;
}

// ============================================================================
// 3. Compile-time variant discharge table (`Handled` / `Variant` / `VariantList` / `Uninhabited` / `TakeVariantAt` / `AllHandled`)
// ============================================================================

/// Placeholder marker for a discharged variant: replaces a variant slot in place inside [`VariantList`] once matched by an arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Handled;

/// Enum variant marker protocol: explicitly binds a named variant to its enum family [`Enum`](Self::Enum) and fixed zero-based slot index [`Index`](Self::Index).
///
/// - All variants of an enum share the same [`Enum`](Self::Enum) marker type (zero-sized and carrying no enum generic parameters, enabling polymorphic reuse such as `option::Some` across all `Option<T>`);
/// - Each variant's [`Index`](Self::Index) must strictly ascend as `Zero`, `Next<Zero>`, `Next<Next<Zero>>`, ..., matching its slot in [`BaseEnum::Variants`] / [`HasVariants::Variants`].
pub trait Variant {
    /// Enum-family marker (e.g., [`option::Enum`], [`result::Enum`], or a non-generic custom enum itself).
    type Enum;

    /// Zero-based slot index of this variant in the enum's fixed variant roster.
    type Index: SlotIndex;
}

/// Compile-time fixed ascending variant roster node: records each slot's variant marker `V`, raw payload type `RawPayload`, and remaining sublist `Tail` in fixed `0, 1, 2, ...` order from outside to inside.
///
/// Even along the shared-reference penetration path, `RawPayload` remains the underlying raw payload type (rather than `&'a T::View`),
/// avoiding higher-ranked lifetime parameters on [`BaseEnum`] and cleanly decoupling uninhabited-type exemption ([`AllHandled`]) from the payload firewall ([`BaseVariantExtract`]).
pub struct VariantList<V, RawPayload, Tail>(Invariant<(V, RawPayload, Tail)>);

impl<V, RawPayload, Tail> fmt::Debug for VariantList<V, RawPayload, Tail> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VariantList")
    }
}

/// Sealed compile-time uninhabited (empty) type marker: implemented only for types proven impossible to construct at runtime,
/// enabling [`AllHandled`] to statically exempt unreachable variant arms (such as omitting `result::Err` for `Result<T, Infallible>` or `option::Some` for `Option<Infallible>`).
///
/// **Coverage boundary**: due to Rust's orphan/overlap rules, tuples cover only 1-tuples `(T,)` (not multi-element tuples like `(Infallible, u8)`),
/// and non-empty fixed arrays `[Infallible; N]` are not yet covered; for those payload shapes, write the arm explicitly or use a trailing `Wild`.
///
/// Downstream crates cannot forge implementations to skip reachable variants (including fundamental wrappers such as `&Local`, `&mut Local`, or `Box<Local>`):
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::variant::Uninhabited;
///
/// struct Reachable(u8);
/// impl Uninhabited for Reachable {}
/// ```
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::variant::Uninhabited;
///
/// struct Reachable(u8);
/// impl Uninhabited for &Reachable {}
/// ```
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::variant::Uninhabited;
///
/// struct Reachable(u8);
/// impl Uninhabited for &mut Reachable {}
/// ```
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// extern crate alloc;
/// use alloc::boxed::Box;
/// use fy_refine_core::pure::variant::Uninhabited;
///
/// struct Reachable(u8);
/// impl Uninhabited for Box<Reachable> {}
/// ```
pub trait Uninhabited: sealed::UninhabitedSealed {}

impl Uninhabited for Infallible {}
impl<T: ?Sized + Uninhabited> Uninhabited for &T {}
impl<T: ?Sized + Uninhabited> Uninhabited for &mut T {}
impl<T: ?Sized + Uninhabited> Uninhabited for (T,) {}
impl<T: ?Sized + Uninhabited> Uninhabited for ManuallyDrop<T> {}
impl<T: Uninhabited> Uninhabited for Reverse<T> {}
impl<T: Uninhabited> Uninhabited for Wrapping<T> {}
impl<T: Uninhabited> Uninhabited for Saturating<T> {}
impl<P: Uninhabited> Uninhabited for Pin<P> {}
impl<P: PredOnView<T>, T: ?Sized + HasView + Uninhabited> Uninhabited for Subset<P, T> {}
impl<T: Uninhabited, E: Uninhabited> Uninhabited for Result<T, E> {}
impl<B: Uninhabited, C: Uninhabited> Uninhabited for ControlFlow<B, C> {}
impl<T: Uninhabited, E: Uninhabited> Uninhabited for IfBranch<T, E> {}
#[cfg(feature = "alloc")]
impl<T: ?Sized + Uninhabited> Uninhabited for alloc::boxed::Box<T> {}
#[cfg(feature = "alloc")]
impl<T: ?Sized + Uninhabited> Uninhabited for alloc::rc::Rc<T> {}
#[cfg(feature = "alloc")]
impl<T: ?Sized + Uninhabited> Uninhabited for alloc::sync::Arc<T> {}

/// Sealed compile-time single-slot in-place discharge protocol:
/// walks the fixed ascending [`VariantList`] by remaining step count `Steps` (decrementing `Next<RestSteps>` to `RestSteps` at each skipped head)
/// until reaching the target slot (`Steps = Zero`), verifies the slot marker equals `V`, replaces it in place with `VariantList<Handled, Infallible, Tail>`
/// without shifting any other slot indices, and emits the updated roster via [`Rest`](Self::Rest) for subsequent arms.
///
/// Downstream crates cannot forge `TakeVariantAt::Rest` via local variant markers to erase reachable slots:
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::variant::{Nil, TakeVariantAt, Variant, VariantList, Zero};
///
/// struct MyEnum;
/// struct TagA;
/// struct TagB;
/// impl Variant for TagA { type Enum = MyEnum; type Index = Zero; }
/// impl Variant for TagB { type Enum = MyEnum; type Index = Zero; }
///
/// impl TakeVariantAt<Zero, TagA> for VariantList<TagB, u8, Nil> {
///     type Rest = Nil;
/// }
/// ```
pub trait TakeVariantAt<Steps: SlotIndex, V: Variant>:
    sealed::TakeVariantAtSealed<Steps, V>
{
    /// Updated remaining variant roster after discharging variant `V` (all other slot indices unchanged).
    type Rest;
}

impl<V: Variant, RawPayload, Tail> TakeVariantAt<Zero, V> for VariantList<V, RawPayload, Tail> {
    type Rest = VariantList<Handled, Infallible, Tail>;
}

impl<RestSteps: SlotIndex, V: Variant, HeadV, HeadPayload, Tail> TakeVariantAt<Next<RestSteps>, V>
    for VariantList<HeadV, HeadPayload, Tail>
where
    Tail: TakeVariantAt<RestSteps, V>,
{
    type Rest = VariantList<HeadV, HeadPayload, Tail::Rest>;
}

/// Sealed compile-time exhaustiveness proof trait: satisfied if and only if every slot in the remaining variant roster has been discharged (payload replaced with `Infallible`) or has an [`Uninhabited`] raw payload.
///
/// Downstream crates cannot forge implementations to bypass exhaustiveness checking:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::variant::AllHandled;
///
/// struct FakeList;
/// impl AllHandled for FakeList {}
/// ```
pub trait AllHandled: sealed::AllHandledSealed {}

impl AllHandled for Nil {}

impl<V, RawPayload: Uninhabited, Tail: AllHandled> AllHandled for VariantList<V, RawPayload, Tail> {}

// ============================================================================
// 4. Two-layer enum variant protocols (`BaseEnum` / `BaseVariantCheck` / `BaseVariantExtract` / `HasVariants` / `VariantCheck` / `VariantExtract` / `VariantInject`)
// ============================================================================

/// Root-carrier enum protocol: declares the enum family [`Enum`](Self::Enum) and complete compile-time variant roster [`Variants`](Self::Variants) for an [`IsBase`] canonical view root carrier.
///
/// Once a downstream custom enum implements this trait, [`BaseVariantCheck`] for each variant (pure discriminant check, no payload `HasView` required),
/// and [`BaseVariantExtract`] for observable variants (payload view extraction) on its canonical pure view,
/// the crate's single blanket impl automatically penetrates `&T`, `Box`, `Rc`, `Arc`, `Cow`, and arbitrary [`Subset`] layers with zero orphan-rule conflicts.
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. **Complete and truthful roster**: [`Self::Variants`] lists all reachable variants of `Self` without omission and never misreports a reachable variant's `RawPayload` as [`Uninhabited`];
/// 2. **Strict family & slot alignment**: every variant `V` in the roster satisfies `V::Enum == Self::Enum` with [`Variant::Index`] strictly ascending as `Zero`, `Next<Zero>`, ...;
/// 3. **Mutual exclusion & exhaustiveness**: for every valid `&Self`, exactly one reachable variant in the roster returns `true` from [`BaseVariantCheck::is_variant_base`].
pub unsafe trait BaseEnum: IsBase {
    /// Enum-family marker (carrying no type parameters; all variant markers of this enum must share the same [`Variant::Enum`]).
    type Enum;

    /// Complete compile-time variant roster ([`Nil`] or a [`Nil`]-terminated fixed ascending [`VariantList`]).
    type Variants;

    /// Hidden hook for derive macros to trigger compile-time verification inside `unsafe impl BaseEnum`.
    #[doc(hidden)]
    fn __fy_macro_verify() {}

    /// Hidden hook for derive macros to construct a real `Nil` tail node.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_nil() -> core::marker::PhantomData<Nil> {
        core::marker::PhantomData
    }

    /// Hidden hook for derive macros to assemble `VariantList` nodes slot by slot while verifying `Variant` membership.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_cons<__FyV, __FyRaw, __FyTail>(
        _tail: core::marker::PhantomData<__FyTail>,
    ) -> core::marker::PhantomData<VariantList<__FyV, __FyRaw, __FyTail>>
    where
        __FyV: Variant<Enum = Self::Enum>,
    {
        core::marker::PhantomData
    }

    /// Hidden hook for derive macros to assert that `Self::Variants` matches the assembled variant roster identically.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_finish_variants(_list: core::marker::PhantomData<Self::Variants>) {}

    /// Hidden hook for derive macros to assert that slot 0's variant marker has `Index == Zero`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_slot_zero<__FyV>()
    where
        __FyV: Variant<Enum = Self::Enum, Index = Zero>,
    {
    }

    /// Hidden hook for derive macros to assert that adjacent variant slots strictly increment (`Curr::Index == Next<Prev::Index>`).
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_slot_next<__FyPrev, __FyCurr>()
    where
        __FyPrev: Variant<Enum = Self::Enum>,
        __FyCurr: Variant<Enum = Self::Enum, Index = Next<__FyPrev::Index>>,
    {
    }
}

/// Root-carrier single-variant pure discriminant check protocol: checks only whether `&Self` is currently variant `V`, **without reading any payload** (allowing interior-mutable payloads like `Cell`/`RefCell`).
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. **Total, side-effect-free, and deterministic**: [`Self::is_variant_base`] checks only the immutable enum discriminant, never reading `UnsafeCell` or hidden physical metadata;
/// 2. **Mutually exclusive and exhaustive**: checks across all reachable variants of the enum are mutually exclusive and cover every valid runtime value;
/// 3. **Consistent with extraction**: whenever [`BaseVariantExtract`] is also implemented for `V`, `is_variant_base(x)` is identically equal to `extract_base(x).is_some()`.
pub unsafe trait BaseVariantCheck<V: Variant<Enum = Self::Enum>>: BaseEnum {
    /// Returns `true` if `self` is currently variant `V`, and `false` otherwise.
    #[must_use]
    fn is_variant_base(&self) -> bool;
}

/// Root-carrier single-variant pure payload view extraction protocol: attempts to extract the canonical pure view payload of variant `V` from a shared root-carrier reference `RefSelf` (`&'a Self`).
///
/// Placing the borrowed carrier `&'a Self` directly in the trait head (rather than using a GAT with `where Self: 'a`) allows Rust to infer payload lifetime well-formedness implicitly from `&'a Self`,
/// natively supporting non-`'static` borrowed carriers under higher-ranked `for<'a>` predicates ([`PredOnView`]).
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. **Purity and view firewall**: [`Self::extract_base`] is total, side-effect-free, reads no `UnsafeCell` or hidden physical metadata,
///    and reduces any extracted field borrows to their idempotent canonical pure observation view (`&'a Field::View`);
/// 2. **Consistent with discriminant check**: `extract_base(x).is_some()` is identically equal to [`BaseVariantCheck::is_variant_base`].
pub unsafe trait BaseVariantExtract<V: Variant<Enum = Self::Enum>, RefSelf>:
    BaseVariantCheck<V>
{
    /// Canonical pure view payload type returned when matching variant `V` (e.g., `&'a Field::View` or `()`).
    type Payload;

    /// Returns `Some(payload)` if `input` is currently variant `V`, or `None` otherwise.
    #[must_use]
    fn extract_base(input: RefSelf) -> Option<Self::Payload>;

    /// Hidden hook for derive macros inside `unsafe impl BaseVariantExtract` to invoke the real `HasView::view`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_view<__FyF: ?Sized + HasView>(field: &__FyF) -> &__FyF::View {
        field.view()
    }
}

/// Root-view-side monotonic variant-identity inheritance protocol: declares for a root view `Self: BaseEnum` which refined view carriers `C` are statically proven to be in variant `V`.
///
/// Uses the same root-carrier primary-anchor pattern as [`BaseFunc`](crate::pure::func::BaseFunc):
/// - Built-in enum views (`OptionView`, `ResultView`, `ControlFlowView`, `IfBranchView`, `bool`) already provide complete positive/negative monotonic inheritance impls in [`crate::func::branch`];
/// - Pure views of downstream custom enums (including code generated by `#[derive(PureView)]`) simply implement this trait on their local root view to integrate with [`HasVariant`] and branchless [`UnwrapVariant`](crate::func::branch::UnwrapVariant) without orphan-rule conflicts.
///
/// # Safety
///
/// Implementors must guarantee that for every valid value `c: &C`, its underlying root view obtained via [`HasBase::as_base`] is guaranteed to be in variant `V`,
/// so [`BaseVariantExtract::extract_base`] never returns `None`.
pub unsafe trait BaseHasVariant<V: Variant<Enum = Self::Enum>, C: ?Sized>: BaseEnum {
    /// Hidden hook for derive macros to trigger compile-time verification inside `unsafe impl BaseHasVariant`.
    #[doc(hidden)]
    fn __fy_macro_verify() {}

    /// Hidden hook for derive macros to statically assert `C == Subset<IsVariant<V>, Self>`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_is_variant()
    where
        Self: HasView<View = Self>,
        crate::func::branch::IsVariant<V>: PredOnView<Self>,
        C: crate::__MacroSameType<Subset<crate::func::branch::IsVariant<V>, Self>>,
    {
    }

    /// Hidden hook for derive macros in two-variant complementary inheritance to statically assert `C == Subset<NotVariant<Excl>, Self>`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_not_variant<__FyExcl>()
    where
        Self: HasView<View = Self>,
        __FyExcl: Variant<Enum = Self::Enum>,
        crate::func::branch::NotVariant<__FyExcl>: PredOnView<Self>,
        C: crate::__MacroSameType<Subset<crate::func::branch::NotVariant<__FyExcl>, Self>>,
    {
    }

    /// Hidden hook for derive macros in outer `Subset` monotonic inheritance to statically assert `C == Subset<P, Inner>` and the inner precondition.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_outer_subset<__FyP, __FyInner>()
    where
        __FyInner: ?Sized + HasView + HasBase<Base = Self>,
        Self: BaseHasVariant<V, __FyInner>,
        __FyP: PredOnView<__FyInner>,
        C: crate::__MacroSameType<Subset<__FyP, __FyInner>>,
    {
    }
}

/// Summary trait for monotonic variant inheritance: automatically granted to any refined view carrier whose root view implements [`BaseHasVariant<V, Self>`] (sealed),
/// statically unlocking branchless variant payload unwrapping (such as [`UnwrapVariant`](crate::func::branch::UnwrapVariant)).
///
/// External safe code cannot bypass [`BaseHasVariant`] to forge a variant presence witness:
///
/// ```compile_fail,E0277
/// #![forbid(unsafe_code)]
/// use fy_refine_core::pure::variant::{HasVariant, option};
///
/// struct FakeOpt;
/// impl HasVariant<option::Some> for FakeOpt {}
/// ```
///
/// Even when a local enum implements [`BaseEnum`], `HasVariant` cannot be forged without [`BaseHasVariant`]:
///
/// ```compile_fail,E0277
/// use fy_refine_core::pure::ty::IsBase;
/// use fy_refine_core::pure::variant::{BaseEnum, HasVariant, Next, Nil, Variant, VariantList, Zero};
/// use fy_refine_core::pure::view::HasView;
///
/// enum E { A(u8), B }
/// struct ETag;
/// struct VA;
/// struct VB;
/// impl Variant for VA { type Enum = ETag; type Index = Zero; }
/// impl Variant for VB { type Enum = ETag; type Index = Next<Zero>; }
/// impl IsBase for E {}
/// unsafe impl HasView for E { type View = Self; fn view(&self) -> &Self { self } }
/// unsafe impl BaseEnum for E {
///     type Enum = ETag;
///     type Variants = VariantList<VA, u8, VariantList<VB, (), Nil>>;
/// }
/// impl HasVariant<VA> for E {}
/// ```
pub trait HasVariant<V: Variant>: HasBase + HasView + sealed::HasVariantSealed<V>
where
    Self::Base: BaseEnum<Enum = V::Enum>,
{
}

impl<V, C> HasVariant<V> for C
where
    C: ?Sized + HasView + HasBase,
    C::Base: BaseHasVariant<V, C>,
    V: Variant<Enum = <C::Base as BaseEnum>::Enum>,
{
}

/// Unified enum variant identity protocol: declares the enum family [`Enum`](Self::Enum) and fixed variant roster [`Variants`](Self::Variants) for owned enums or shared references penetrating [`HasView`] / [`HasBase`].
///
/// # Safety
///
/// Implementors must guarantee that [`Self::Variants`] completely and truthfully describes all runtime-reachable variants of `Self`, with each `V::Enum == Self::Enum` and strictly ascending slots,
/// forming a mutually exclusive exhaustive cover together with [`VariantCheck`] / [`VariantExtract`].
pub unsafe trait HasVariants {
    /// Enum-family marker.
    type Enum;

    /// Complete compile-time variant roster ([`Nil`] or a [`Nil`]-terminated fixed ascending [`VariantList`]).
    type Variants;

    /// Hidden hook for derive macros to trigger compile-time verification inside `unsafe impl HasVariants`.
    #[doc(hidden)]
    fn __fy_macro_verify() {}

    /// Hidden hook for derive macros to construct a real `Nil` tail node.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_nil() -> core::marker::PhantomData<Nil> {
        core::marker::PhantomData
    }

    /// Hidden hook for derive macros to assemble `VariantList` nodes slot by slot while verifying `Variant` membership.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_cons<__FyV, __FyRaw, __FyTail>(
        _tail: core::marker::PhantomData<__FyTail>,
    ) -> core::marker::PhantomData<VariantList<__FyV, __FyRaw, __FyTail>>
    where
        __FyV: Variant<Enum = Self::Enum>,
    {
        core::marker::PhantomData
    }

    /// Hidden hook for derive macros to assert that `Self::Variants` matches the assembled variant roster identically.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_finish_variants(_list: core::marker::PhantomData<Self::Variants>) {}

    /// Hidden hook for derive macros to assert that slot 0's variant marker has `Index == Zero`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_slot_zero<__FyV>()
    where
        __FyV: Variant<Enum = Self::Enum, Index = Zero>,
    {
    }

    /// Hidden hook for derive macros to assert that adjacent variant slots strictly increment (`Curr::Index == Next<Prev::Index>`).
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_slot_next<__FyPrev, __FyCurr>()
    where
        __FyPrev: Variant<Enum = Self::Enum>,
        __FyCurr: Variant<Enum = Self::Enum, Index = Next<__FyPrev::Index>>,
    {
    }
}

// SAFETY: Reduces via `HasView::view` and `HasBase::as_base` to the root view and forwards its `BaseEnum::Enum` and `BaseEnum::Variants`;
// peeling storage/view and `Subset` shells does not alter the underlying enum family or variant structure.
unsafe impl<T: ?Sized + HasView> HasVariants for &T
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseEnum,
{
    type Enum = <<T::View as HasBase>::Base as BaseEnum>::Enum;
    type Variants = <<T::View as HasBase>::Base as BaseEnum>::Variants;
}

/// Unified single-variant pure discriminant check protocol: checks only whether `&self` is currently variant `V` (no move, no drop, no payload access; allows interior-mutable or non-[`PureDrop`](crate::pure::ty::PureDrop) payloads).
///
/// # Safety
///
/// Implementors must guarantee totality, side-effect freedom, no `UnsafeCell` reads, mutual exclusion and exhaustiveness across all reachable variants, and strict consistency with [`VariantExtract<V>`].
pub unsafe trait VariantCheck<V: Variant<Enum = Self::Enum>>: HasVariants {
    /// Returns `true` if `self` is currently variant `V`, and `false` otherwise.
    #[must_use]
    fn is_variant(&self) -> bool;
}

// SAFETY: Reduces via `HasView::view` and `HasBase::as_base` to the root view and delegates to `BaseVariantCheck::is_variant_base`;
// inspects only the immutable discriminant without touching payloads, transparently penetrating `&T` / `Box` / `Rc` / `Arc` / `Cow` / nested `Subset`.
unsafe impl<V, T: ?Sized + HasView> VariantCheck<V> for &T
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseEnum + BaseVariantCheck<V>,
    V: Variant<Enum = <<T::View as HasBase>::Base as BaseEnum>::Enum>,
{
    #[inline]
    fn is_variant(&self) -> bool {
        <<T::View as HasBase>::Base as BaseVariantCheck<V>>::is_variant_base(self.view().as_base())
    }
}

/// Unified single-variant lossless payload extraction protocol: returns `Ok(payload)` when matching variant `V`, or returns `Err(self)` intact on mismatch (never implicitly dropping).
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. **Purity and zero drops**: [`Self::extract`] is total, side-effect-free, triggers no destructors, and reads no `UnsafeCell` or hidden physical metadata;
/// 2. **Lossless return on mismatch**: `Err(e)` returns a value strictly equivalent to the original input;
/// 3. **Strict consistency with [`HasVariants::Variants`] and [`VariantCheck<V>`]**.
pub unsafe trait VariantExtract<V: Variant<Enum = Self::Enum>>:
    VariantCheck<V> + Sized
{
    /// Payload type extracted when matching variant `V`.
    type Payload;

    /// Attempts to extract variant `V`'s payload; returns `Err(self)` intact if not currently in `V`.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)` intact when `self` is not in variant `V`, so subsequent arms can continue matching.
    fn extract(self) -> Result<Self::Payload, Self>;
}

// SAFETY: Reduces via `HasView::view` and `HasBase::as_base` to the root view and delegates to `BaseVariantExtract::extract_base`;
// returns the pure observation payload on match or the shared reference `self` on mismatch; total, side-effect-free, drop-free, and satisfies the view firewall and exhaustiveness contract.
unsafe impl<'a, V, T: ?Sized + HasView> VariantExtract<V> for &'a T
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseEnum + BaseVariantExtract<V, &'a <T::View as HasBase>::Base>,
    V: Variant<Enum = <<T::View as HasBase>::Base as BaseEnum>::Enum>,
{
    type Payload = <<T::View as HasBase>::Base as BaseVariantExtract<
        V,
        &'a <T::View as HasBase>::Base,
    >>::Payload;

    #[inline]
    fn extract(self) -> Result<Self::Payload, Self> {
        match <<T::View as HasBase>::Base as BaseVariantExtract<
            V,
            &'a <T::View as HasBase>::Base,
        >>::extract_base(self.view().as_base())
        {
            Some(payload) => Ok(payload),
            None => Err(self),
        }
    }
}

/// Single-variant pure construction/injection protocol: constructs the target enum `Self` from variant `V`'s [`Payload`](Self::Payload) without side effects.
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. [`Self::inject`] is total, side-effect-free, and triggers no destructors;
/// 2. The constructed value is guaranteed to be in variant `V`, and if `Self: VariantExtract<V>`, immediate extraction succeeds and recovers an equivalent payload.
pub unsafe trait VariantInject<V: Variant<Enum = Self::Enum>>: HasVariants + Sized {
    /// Raw payload type required to construct variant `V`.
    type Payload;

    /// Injects `payload` to construct the target enum in variant `V`.
    #[must_use]
    fn inject(payload: Self::Payload) -> Self;
}

mod engine;
mod for_builtin;
mod for_core;
mod if_branch_impl;

pub use engine::{
    MatchVariants, NegateArm, NegateArms, On, OnCheck, SkipVariants, Wild, eval_match,
    eval_match_except,
};
pub use for_builtin::boolean;
pub use for_core::{
    bound, control_flow, fp_category, ip_addr, option, ordering, poll, result, socket_addr,
};
pub use if_branch_impl::{IfBranch, IfBranchView, if_branch};

#[cfg(test)]
mod tests {
    use core::cell::{Cell, RefCell};
    use core::convert::Infallible;
    use core::hash::{Hash, Hasher};
    use core::ops::ControlFlow;

    use crate::func::cmp::Gt0;
    use crate::pure::cmp::{PureEq, PureOrd};
    use crate::pure::func::PureFunc;
    use crate::pure::hash::PureHash;
    use crate::pure::pred::{AutoNot, RawNot};
    use crate::pure::ty::IsBase;
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    use super::{
        BaseEnum, BaseVariantCheck, BaseVariantExtract, Cons, IfBranch, IntoCons, NegateArms, Next,
        Nil, On, OnCheck, SlotIndex, Variant, VariantCheck, VariantInject, VariantList, Wild, Zero,
        boolean, control_flow, eval_match, eval_match_except, if_branch, option, result,
    };

    #[derive(Default)]
    struct TestHasher(u64);
    impl Hasher for TestHasher {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(1_099_511_628_211) ^ u64::from(b);
            }
        }
    }

    // Custom 4-variant enum (with a non-`'static` borrow and a local `Cell` variant) testing arbitrary arm order, the view firewall, and non-`'static` lifetime compatibility.
    #[derive(Debug)]
    enum Packet<'x> {
        Data(u8),
        Empty,
        Label(&'x str),
        Mutable(Cell<u8>),
    }

    #[repr(transparent)]
    struct PacketView<'x>(Packet<'x>);

    impl core::fmt::Debug for PacketView<'_> {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("PacketView")
        }
    }

    impl IsBase for Packet<'_> {}
    impl IsBase for PacketView<'_> {}

    // SAFETY: `PacketView` is its own idempotent read-only view (variant extraction hides the `Mutable` variant).
    unsafe impl HasView for PacketView<'_> {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }

    // SAFETY: `PacketView` is a `#[repr(transparent)]` view wrapper.
    unsafe impl<'x> HasView for Packet<'x> {
        type View = PacketView<'x>;
        fn view(&self) -> &PacketView<'x> {
            // SAFETY: `PacketView` is `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<PacketView<'x>>() }
        }
    }

    mod packet {
        use super::{Next, Variant, Zero};

        pub(super) struct Enum;
        pub(super) struct Data;
        pub(super) struct Empty;
        pub(super) struct Label;
        pub(super) struct Mutable;

        impl Variant for Data {
            type Enum = Enum;
            type Index = Zero;
        }
        impl Variant for Empty {
            type Enum = Enum;
            type Index = Next<Zero>;
        }
        impl Variant for Label {
            type Enum = Enum;
            type Index = Next<Next<Zero>>;
        }
        impl Variant for Mutable {
            type Enum = Enum;
            type Index = Next<Next<Next<Zero>>>;
        }
    }

    // SAFETY: Covers all 4 mutually exclusive variants of `Packet`.
    unsafe impl<'x> BaseEnum for PacketView<'x> {
        type Enum = packet::Enum;
        type Variants = VariantList<
            packet::Data,
            u8,
            VariantList<
                packet::Empty,
                (),
                VariantList<packet::Label, &'x str, VariantList<packet::Mutable, Cell<u8>, Nil>>,
            >,
        >;
    }

    // SAFETY: Checks discriminant only without touching payloads.
    unsafe impl BaseVariantCheck<packet::Data> for PacketView<'_> {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Packet::Data(_))
        }
    }
    // SAFETY: Checks discriminant only without touching payloads.
    unsafe impl BaseVariantCheck<packet::Empty> for PacketView<'_> {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Packet::Empty)
        }
    }
    // SAFETY: Checks discriminant only without touching payloads.
    unsafe impl BaseVariantCheck<packet::Label> for PacketView<'_> {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Packet::Label(_))
        }
    }
    // SAFETY: Checks discriminant only without touching `Cell<u8>`.
    unsafe impl BaseVariantCheck<packet::Mutable> for PacketView<'_> {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Packet::Mutable(_))
        }
    }

    // SAFETY: Extracts immutable `u8` view.
    unsafe impl<'a, 'x> BaseVariantExtract<packet::Data, &'a PacketView<'x>> for PacketView<'x> {
        type Payload = &'a u8;
        fn extract_base(input: &'a PacketView<'x>) -> Option<&'a u8> {
            match &input.0 {
                Packet::Data(n) => Some(n),
                _ => None,
            }
        }
    }

    // SAFETY: Checks discriminant only.
    unsafe impl<'a, 'x> BaseVariantExtract<packet::Empty, &'a PacketView<'x>> for PacketView<'x> {
        type Payload = ();
        fn extract_base(input: &'a PacketView<'x>) -> Option<()> {
            matches!(&input.0, Packet::Empty).then_some(())
        }
    }

    // SAFETY: Extracts immutable `&str` view without explicit `'x: 'a` or `'static` bounds.
    unsafe impl<'a, 'x> BaseVariantExtract<packet::Label, &'a PacketView<'x>> for PacketView<'x> {
        type Payload = &'a str;
        fn extract_base(input: &'a PacketView<'x>) -> Option<&'a str> {
            match &input.0 {
                Packet::Label(s) => Some(s),
                _ => None,
            }
        }
    }
    // Note: intentionally omits `BaseVariantExtract` for `packet::Mutable` to prevent reading `Cell<u8>` via shared views.

    // Enum with multiple `Cell`-bearing variants: verifies `BaseVariantCheck` + `OnCheck` distinguishes `B` and `C` while hiding `Cell`.
    enum Abc {
        A(u8),
        B(Cell<u8>),
        C(Cell<u8>),
    }
    #[repr(transparent)]
    struct AbcView(Abc);
    impl IsBase for Abc {}
    impl IsBase for AbcView {}
    // SAFETY: Opaque read-only view.
    unsafe impl HasView for AbcView {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: `AbcView` is `#[repr(transparent)]`.
    unsafe impl HasView for Abc {
        type View = AbcView;
        fn view(&self) -> &AbcView {
            // SAFETY: `AbcView` is `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<AbcView>() }
        }
    }
    mod abc {
        use super::{Next, Variant, Zero};

        pub(super) struct Enum;
        pub(super) struct A;
        pub(super) struct B;
        pub(super) struct C;

        impl Variant for A {
            type Enum = Enum;
            type Index = Zero;
        }
        impl Variant for B {
            type Enum = Enum;
            type Index = Next<Zero>;
        }
        impl Variant for C {
            type Enum = Enum;
            type Index = Next<Next<Zero>>;
        }
    }
    // SAFETY: Lists all 3 mutually exclusive variants of `Abc`.
    unsafe impl BaseEnum for AbcView {
        type Enum = abc::Enum;
        type Variants = VariantList<
            abc::A,
            u8,
            VariantList<abc::B, Cell<u8>, VariantList<abc::C, Cell<u8>, Nil>>,
        >;
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<abc::A> for AbcView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Abc::A(_))
        }
    }
    // SAFETY: Checks discriminant only without reading `Cell<u8>`.
    unsafe impl BaseVariantCheck<abc::B> for AbcView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Abc::B(_))
        }
    }
    // SAFETY: Checks discriminant only without reading `Cell<u8>`.
    unsafe impl BaseVariantCheck<abc::C> for AbcView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Abc::C(_))
        }
    }
    // SAFETY: Implements payload extraction only for immutable `A(u8)`; intentionally omits `BaseVariantExtract` for `B`/`C`.
    unsafe impl<'a> BaseVariantExtract<abc::A, &'a AbcView> for AbcView {
        type Payload = &'a u8;
        fn extract_base(input: &'a AbcView) -> Option<&'a u8> {
            match &input.0 {
                Abc::A(x) => Some(x),
                _ => None,
            }
        }
    }

    struct AddPosU8;
    // SAFETY: Reads the immutable value of `Subset<Gt0, u8>` and performs saturating addition.
    unsafe impl<'a> PureFunc<(&'a Subset<Gt0, u8>, u8)> for AddPosU8 {
        type Output = usize;
        fn call((x, ctx): (&'a Subset<Gt0, u8>, u8)) -> usize {
            usize::from(x.as_inner().saturating_add(ctx))
        }
    }

    struct AddCtxU8;
    // SAFETY: Pure saturating addition; total and side-effect-free.
    unsafe impl<'a> PureFunc<(&'a u8, u8)> for AddCtxU8 {
        type Output = usize;
        fn call((x, ctx): (&'a u8, u8)) -> usize {
            usize::from(x.saturating_add(ctx))
        }
    }

    struct CtxAsUsize;
    // SAFETY: Pure type conversion.
    unsafe impl PureFunc<((), u8)> for CtxAsUsize {
        type Output = usize;
        fn call(((), ctx): ((), u8)) -> usize {
            usize::from(ctx)
        }
    }

    struct LabelLenPlusCtx;
    // SAFETY: Read-only access to `&str` length.
    unsafe impl<'a> PureFunc<(&'a str, u8)> for LabelLenPlusCtx {
        type Output = usize;
        fn call((s, ctx): (&'a str, u8)) -> usize {
            s.len().saturating_add(usize::from(ctx))
        }
    }

    struct WildConst999;
    // SAFETY: Ignores input and returns constant `999` (for `Copy` reference inputs only).
    unsafe impl<'a, T: ?Sized, C: Copy> PureFunc<(&'a T, C)> for WildConst999 {
        type Output = usize;
        fn call(_: (&'a T, C)) -> usize {
            999
        }
    }

    struct ConstCode<const K: usize>;
    // SAFETY: Ignores `Copy` reference inputs and returns compile-time constant `K`.
    unsafe impl<'a, T: ?Sized, C: Copy, const K: usize> PureFunc<(&'a T, C)> for ConstCode<K> {
        type Output = usize;
        fn call(_: (&'a T, C)) -> usize {
            K
        }
    }

    struct LinearToken(u8);
    impl Drop for LinearToken {
        fn drop(&mut self) {}
    }

    struct ConsumeLinear;
    // SAFETY: Extracts the inner value with zero implicit drops when consuming the linear token by value.
    unsafe impl PureFunc<(LinearToken, u8)> for ConsumeLinear {
        type Output = u8;
        fn call((tok, ctx): (LinearToken, u8)) -> u8 {
            let v = tok.0.wrapping_add(ctx);
            core::mem::forget(tok);
            v
        }
    }

    struct OwnedU8Add;
    // SAFETY: Pure wrapping addition.
    unsafe impl PureFunc<(u8, u8)> for OwnedU8Add {
        type Output = u8;
        fn call((x, ctx): (u8, u8)) -> u8 {
            x.wrapping_add(ctx)
        }
    }

    struct IsGtCtx;
    impl AutoNot for IsGtCtx {}
    // SAFETY: Pure integer comparison.
    unsafe impl<'a> PureFunc<(&'a u8, u8)> for IsGtCtx {
        type Output = bool;
        fn call((x, ctx): (&'a u8, u8)) -> bool {
            *x > ctx
        }
    }

    struct ConstTrue;
    struct ConstFalse;
    // SAFETY: Constant true/false are strictly complementary.
    unsafe impl crate::pure::pred::HasNot for ConstTrue {
        type Not = ConstFalse;
    }
    // SAFETY: Constant false/true are strictly complementary.
    unsafe impl crate::pure::pred::HasNot for ConstFalse {
        type Not = ConstTrue;
    }
    // SAFETY: Returns `true` with no side effects.
    unsafe impl<I: Copy> PureFunc<I> for ConstTrue {
        type Output = bool;
        fn call(_: I) -> bool {
            true
        }
    }
    // SAFETY: Returns `false` with no side effects.
    unsafe impl<I: Copy> PureFunc<I> for ConstFalse {
        type Output = bool;
        fn call(_: I) -> bool {
            false
        }
    }

    #[test]
    fn slot_index_and_negate_arms_involution() {
        type Arms = (On<option::Some, IsGtCtx>, OnCheck<option::None, ConstTrue>);
        type NegArms = <Arms as NegateArms>::Not;
        type DoubleNeg = <NegArms as NegateArms>::Not;
        type ExpectedNegCons =
            Cons<On<option::Some, RawNot<IsGtCtx>>, Cons<OnCheck<option::None, ConstFalse>, Nil>>;

        assert_eq!(Zero::VALUE, 0);
        assert_eq!(Next::<Zero>::VALUE, 1);
        assert_eq!(Next::<Next<Zero>>::VALUE, 2);

        let _: fn(DoubleNeg) -> Arms = |x| x;
        let _: fn(<NegArms as IntoCons>::Cons) -> ExpectedNegCons = |x| x;

        let some_10 = Some(10_u8);
        assert!(eval_match::<Arms, _, _>(&some_10, 5_u8));
        assert!(!eval_match::<NegArms, _, _>(&some_10, 5_u8));
        assert!(eval_match::<Arms, _, _>(&None::<u8>, 5_u8));
        assert!(!eval_match::<NegArms, _, _>(&None::<u8>, 5_u8));
    }

    #[test]
    fn builtin_core_and_if_branch_variant_matching_and_inject() {
        type BoolRev = (On<boolean::False, ConstFalse>, On<boolean::True, ConstTrue>);
        type ResLinear = (On<result::Err, ConsumeLinear>, On<result::Ok, OwnedU8Add>);
        type ResPartial = (On<result::Ok, AddCtxU8>, OnCheck<result::Err, WildConst999>);
        type OptPartial = (On<option::None, CtxAsUsize>, Wild<WildConst999>);
        type CfRev = (
            On<control_flow::Break, AddCtxU8>,
            On<control_flow::Continue, AddCtxU8>,
        );
        type BranchRev = (On<if_branch::Else, AddCtxU8>, On<if_branch::Then, AddCtxU8>);

        // 1. Arbitrary-order matching and injection for `bool`
        assert!(<bool as VariantInject<boolean::True>>::inject(()));
        assert!(!<bool as VariantInject<boolean::False>>::inject(()));

        assert!(eval_match::<BoolRev, _, _>(true, ()));
        assert!(!eval_match::<BoolRev, _, _>(false, ()));
        assert!(eval_match::<BoolRev, _, _>(&true, ()));
        assert!(!eval_match::<BoolRev, _, _>(&false, ()));

        // 2. By-value, by-ref, and uninhabited exemption for `Option` / `Result` / `ControlFlow` / `IfBranch`
        assert_eq!(
            <Option<u8> as VariantInject<option::Some>>::inject(7),
            Some(7)
        );
        assert_eq!(
            <Option<u8> as VariantInject<option::None>>::inject(()),
            None
        );

        let ok_never: Result<u8, Infallible> =
            <Result<u8, Infallible> as VariantInject<result::Ok>>::inject(40);
        assert_eq!(
            eval_match::<(On<result::Ok, OwnedU8Add>,), _, _>(ok_never, 2_u8),
            42
        );
        assert_eq!(
            eval_match::<(On<result::Ok, AddCtxU8>,), _, _>(&ok_never, 2_u8),
            42
        );

        let none_never: Option<Infallible> = None;
        assert_eq!(
            eval_match::<(On<option::None, CtxAsUsize>,), _, _>(&none_never, 9_u8),
            9
        );

        // 3. Zero-drop exhaustive by-value matching on `Result<u8, LinearToken>` (non-`PureDrop` linear payload)
        assert_eq!(
            eval_match::<ResLinear, _, _>(Ok::<u8, LinearToken>(10), 5),
            15
        );
        assert_eq!(
            eval_match::<ResLinear, _, _>(Err::<u8, LinearToken>(LinearToken(20)), 5),
            25
        );

        // 4. Wildcard-free exact matching on `Result<u8, RefCell<bool>>` via `OnCheck<result::Err, ...>` without requiring `RefCell: HasView`
        let ok_cell: Result<u8, RefCell<bool>> = Ok(12);
        let err_cell: Result<u8, RefCell<bool>> = Err(RefCell::new(true));
        assert_eq!(eval_match::<ResPartial, _, _>(&ok_cell, 3_u8), 15);
        assert_eq!(eval_match::<ResPartial, _, _>(&err_cell, 3_u8), 999);

        // 5. `Option<Cell<u8>>` matching only `option::None` + `Wild`
        let opt_cell: Option<Cell<u8>> = Some(Cell::new(4));
        let opt_cell_none: Option<Cell<u8>> = None;
        assert_eq!(eval_match::<OptPartial, _, _>(&opt_cell, 7_u8), 999);
        assert_eq!(eval_match::<OptPartial, _, _>(&opt_cell_none, 7_u8), 7);

        // 6. Reverse-order matching and injection for `ControlFlow`
        let cf_c: ControlFlow<u8, u8> =
            <ControlFlow<u8, u8> as VariantInject<control_flow::Continue>>::inject(3);
        let cf_b: ControlFlow<u8, u8> =
            <ControlFlow<u8, u8> as VariantInject<control_flow::Break>>::inject(8);
        assert_eq!(eval_match::<CfRev, _, _>(&cf_c, 1_u8), 4);
        assert_eq!(eval_match::<CfRev, _, _>(&cf_b, 1_u8), 9);

        // 7. Reverse-order matching, helper methods, and std-consistent `BaseEq`/`BaseOrd`/`BaseHash` for `IfBranch`
        let b_then: IfBranch<u8, u8> =
            <IfBranch<u8, u8> as VariantInject<if_branch::Then>>::inject(6);
        let b_else: IfBranch<u8, u8> =
            <IfBranch<u8, u8> as VariantInject<if_branch::Else>>::inject(9);
        assert_eq!(eval_match::<BranchRev, _, _>(&b_then, 10_u8), 16);
        assert_eq!(eval_match::<BranchRev, _, _>(&b_else, 10_u8), 19);
        assert!(b_then.is_then() && !b_then.is_else());
        assert_eq!((b_then.as_then(), b_else.as_else()), (Some(&6), Some(&9)));
        assert_eq!(b_then.flip(), IfBranch::Else(6));
        assert_eq!(b_else.into_common(), 9);
        assert!(b_then.pure_lt(&b_else));
        assert!(b_then.pure_eq(&IfBranch::<u16, u16>::Then(6_u16)));

        for sample in [IfBranch::Then(42_u8), IfBranch::Else(7_u8)] {
            let (mut h_std, mut h_pure) = (TestHasher::default(), TestHasher::default());
            sample.hash(&mut h_std);
            sample.pure_hash(&mut h_pure);
            assert_eq!(h_std.finish(), h_pure.finish());
        }
    }

    #[test]
    fn subset_transparent_penetration_and_eval_match_except_work() {
        let outer_sub: Subset<
            crate::func::wire::single::Always<crate::func::logic::True>,
            Option<u8>,
        > = Subset::try_from_val(Some(5_u8)).expect("always true");
        assert_eq!(
            eval_match::<(On<option::Some, AddCtxU8>, On<option::None, CtxAsUsize>), _, _>(
                &outer_sub, 1_u8
            ),
            6
        );
        assert_eq!(
            eval_match_except::<Cons<option::None, Nil>, (On<option::Some, AddCtxU8>,), _, _>(
                &outer_sub, 2_u8
            ),
            Ok(7)
        );
        assert_eq!(
            eval_match_except::<Cons<option::None, Nil>, (On<option::Some, AddCtxU8>,), _, _>(
                &None::<u8>,
                2_u8
            ),
            Err(2_u8)
        );

        let inner_sub_opt: Option<Subset<Gt0, u8>> =
            Some(Subset::try_from_val(5_u8).expect("5 > 0"));
        assert_eq!(
            eval_match::<(On<option::Some, AddPosU8>, On<option::None, CtxAsUsize>), _, _>(
                &inner_sub_opt,
                3_u8
            ),
            8
        );
    }

    #[test]
    fn custom_enum_multiple_cell_variants_distinguished_via_variant_check_and_on_check() {
        // Mix `On` (extracting immutable payload `A`) and `OnCheck` (distinguishing `Cell`-bearing `B`/`C` without unpacking) in arbitrary order.
        type AbcArms = (
            OnCheck<abc::C, ConstCode<300>>,
            On<abc::A, AddCtxU8>,
            OnCheck<abc::B, ConstCode<200>>,
        );

        let va = Abc::A(7);
        let vb = Abc::B(Cell::new(1));
        let vc = Abc::C(Cell::new(2));

        assert!(VariantCheck::<abc::A>::is_variant(&&va));
        assert!(VariantCheck::<abc::B>::is_variant(&&vb));
        assert!(!VariantCheck::<abc::C>::is_variant(&&vb));
        assert!(VariantCheck::<abc::C>::is_variant(&&vc));

        assert_eq!(eval_match::<AbcArms, _, _>(&va, 3_u8), 10);
        assert_eq!(eval_match::<AbcArms, _, _>(&vb, 3_u8), 200);
        assert_eq!(eval_match::<AbcArms, _, _>(&vc, 3_u8), 300);

        // Mutating the inner `Cell<u8>` of `B`/`C` behind a shared borrow never affects the enum discriminant result.
        if let Abc::B(ref c) = vb {
            c.set(11);
            assert_eq!(c.get(), 11);
        }
        if let Abc::C(ref c) = vc {
            c.set(22);
            assert_eq!(c.get(), 22);
        }
        assert_eq!(eval_match::<AbcArms, _, _>(&vb, 3_u8), 200);
        assert_eq!(eval_match::<AbcArms, _, _>(&vc, 3_u8), 300);

        // `SkipVariants` relies only on `VariantCheck`, so it can skip `Cell`-bearing variant `B` directly.
        assert_eq!(
            eval_match_except::<
                Cons<abc::B, Nil>,
                (On<abc::A, AddCtxU8>, OnCheck<abc::C, ConstCode<300>>),
                _,
                _,
            >(&vc, 1_u8),
            Ok(300)
        );
        assert_eq!(
            eval_match_except::<
                Cons<abc::B, Nil>,
                (On<abc::A, AddCtxU8>, OnCheck<abc::C, ConstCode<300>>),
                _,
                _,
            >(&vb, 1_u8),
            Err(1_u8)
        );
    }

    #[test]
    fn custom_four_variant_enum_non_static_arbitrary_order_and_firewall() {
        fn inspect_local<'x>(pkt: &'x Packet<'x>) -> usize {
            // Shuffled order: Label -> Empty -> Data -> OnCheck(Mutable)
            type CustomArms = (
                On<packet::Label, LabelLenPlusCtx>,
                On<packet::Empty, CtxAsUsize>,
                On<packet::Data, AddCtxU8>,
                OnCheck<packet::Mutable, WildConst999>,
            );
            eval_match::<CustomArms, _, _>(pkt, 10_u8)
        }

        let buf = *b"fy!";
        let text = core::str::from_utf8(&buf).expect("valid utf8");
        assert_eq!(inspect_local(&Packet::Label(text)), 13);
        assert_eq!(inspect_local(&Packet::Empty), 10);
        assert_eq!(inspect_local(&Packet::Data(5)), 15);
        let mut_pkt = Packet::Mutable(Cell::new(1));
        assert_eq!(inspect_local(&mut_pkt), 999);
        if let Packet::Mutable(cell) = mut_pkt {
            cell.set(77);
            assert_eq!(cell.get(), 77);
        }
    }
}
