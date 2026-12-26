//! Neutral two-branch enum [`IfBranch<T, E>`], its canonical pure observation view [`IfBranchView<T, E>`], and variant namespace [`if_branch`].

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};

use crate::pure::cmp::{BaseEq, BaseOrd, PureEq, PureOrd};
use crate::pure::hash::{BaseHash, PureHash};
use crate::pure::ty::{HasBase, IsBase, PureClone, PureDrop};
use crate::pure::view::HasView;

use super::{
    BaseEnum, BaseVariantCheck, BaseVariantExtract, HasVariants, Next, Nil, Variant, VariantCheck,
    VariantExtract, VariantInject, VariantList, Zero,
};

/// Neutral two-branch enum representing an unbiased binary logical choice (named alongside exact-decomposition enums `OrBranch` / `XorBranch` / `IffBranch`).
///
/// Suitable for excluded-middle partitioning (values satisfying `P` fall into [`Then`](Self::Then); values satisfying `Not<P>` fall into [`Else`](Self::Else)) and exact conditional branch splitting,
/// avoiding the misleading "error" connotation of `Result::Err` for a neutral logical complement branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IfBranch<T, E> {
    /// Positive (`true` / satisfies `P`) branch.
    Then(T),
    /// Negative (`false` / satisfies `Not<P>`) branch.
    Else(E),
}

impl<T, E> IfBranch<T, E> {
    /// Returns `true` if [`IfBranch::Then`].
    #[must_use]
    #[inline]
    pub const fn is_then(&self) -> bool {
        matches!(self, Self::Then(_))
    }

    /// Returns `true` if [`IfBranch::Else`].
    #[must_use]
    #[inline]
    pub const fn is_else(&self) -> bool {
        matches!(self, Self::Else(_))
    }

    /// Converts `&IfBranch<T, E>` into `IfBranch<&T, &E>`.
    #[must_use]
    #[inline]
    pub const fn as_ref(&self) -> IfBranch<&T, &E> {
        match self {
            Self::Then(v) => IfBranch::Then(v),
            Self::Else(e) => IfBranch::Else(e),
        }
    }

    /// Converts `&mut IfBranch<T, E>` into `IfBranch<&mut T, &mut E>`.
    #[must_use]
    #[inline]
    pub fn as_mut(&mut self) -> IfBranch<&mut T, &mut E> {
        match self {
            Self::Then(v) => IfBranch::Then(v),
            Self::Else(e) => IfBranch::Else(e),
        }
    }

    /// Borrows the payload if [`Then`](Self::Then), or returns `None`.
    #[must_use]
    #[inline]
    pub const fn as_then(&self) -> Option<&T> {
        match self {
            Self::Then(v) => Some(v),
            Self::Else(_) => None,
        }
    }

    /// Borrows the payload if [`Else`](Self::Else), or returns `None`.
    #[must_use]
    #[inline]
    pub const fn as_else(&self) -> Option<&E> {
        match self {
            Self::Then(_) => None,
            Self::Else(e) => Some(e),
        }
    }

    /// Consumes `self`, returning `Some(t)` if [`Then`](Self::Then) or `None` otherwise.
    #[must_use]
    #[inline]
    pub fn into_then(self) -> Option<T> {
        match self {
            Self::Then(v) => Some(v),
            Self::Else(_) => None,
        }
    }

    /// Consumes `self`, returning `Some(e)` if [`Else`](Self::Else) or `None` otherwise.
    #[must_use]
    #[inline]
    pub fn into_else(self) -> Option<E> {
        match self {
            Self::Then(_) => None,
            Self::Else(e) => Some(e),
        }
    }

    /// Maps only the [`Then`](Self::Then) payload, leaving [`Else`](Self::Else) unchanged.
    #[must_use]
    #[inline]
    pub fn map_then<U>(self, f: impl FnOnce(T) -> U) -> IfBranch<U, E> {
        match self {
            Self::Then(v) => IfBranch::Then(f(v)),
            Self::Else(e) => IfBranch::Else(e),
        }
    }

    /// Maps only the [`Else`](Self::Else) payload, leaving [`Then`](Self::Then) unchanged.
    #[must_use]
    #[inline]
    pub fn map_else<U>(self, f: impl FnOnce(E) -> U) -> IfBranch<T, U> {
        match self {
            Self::Then(v) => IfBranch::Then(v),
            Self::Else(e) => IfBranch::Else(f(e)),
        }
    }

    /// Swaps [`Then`](Self::Then) and [`Else`](Self::Else).
    #[must_use]
    #[inline]
    pub fn flip(self) -> IfBranch<E, T> {
        match self {
            Self::Then(v) => IfBranch::Else(v),
            Self::Else(e) => IfBranch::Then(e),
        }
    }
}

impl<V> IfBranch<V, V> {
    /// Unconditionally extracts the common payload when both branches hold the same type.
    #[must_use]
    #[inline]
    pub fn into_common(self) -> V {
        match self {
            Self::Then(v) | Self::Else(v) => v,
        }
    }
}

impl<T, E> IsBase for IfBranch<T, E> {}
// SAFETY: `IfBranch<T, E>` drops either `T: PureDrop` or `E: PureDrop` per variant; total and side-effect-free.
unsafe impl<T: PureDrop, E: PureDrop> PureDrop for IfBranch<T, E> {}
// SAFETY: `IfBranch<T, E>::clone` preserves the discriminant and delegates to `T::clone` or `E::clone`, faithfully preserving pure-observation semantics.
unsafe impl<T: PureClone, E: PureClone> PureClone for IfBranch<T, E> {}

/// Read-only pure observation view of [`IfBranch<T, E>`]: discriminants are open to arbitrary `T, E`, while each branch's payload access independently requires [`HasView`].
#[repr(transparent)]
pub struct IfBranchView<T, E>(IfBranch<T, E>);

impl<T, E> IfBranchView<T, E> {
    #[inline]
    pub(crate) const fn from_ref(raw: &IfBranch<T, E>) -> &Self {
        // SAFETY: `IfBranchView<T, E>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &IfBranch<T, E> {
        &self.0
    }

    /// Returns `true` if `IfBranch::Then` (does not touch payloads; allows `T`/`E` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_then(&self) -> bool {
        self.0.is_then()
    }

    /// Returns `true` if `IfBranch::Else` (does not touch payloads; allows `T`/`E` with interior mutability).
    #[must_use]
    #[inline]
    pub const fn is_else(&self) -> bool {
        self.0.is_else()
    }

    /// Extracts the canonical pure view of the `Then` payload (requires only `T: HasView`).
    #[must_use]
    #[inline]
    pub fn then_view(&self) -> Option<&T::View>
    where
        T: HasView,
    {
        match &self.0 {
            IfBranch::Then(v) => Some(v.view()),
            IfBranch::Else(_) => None,
        }
    }

    /// Extracts the canonical pure view of the `Else` payload (requires only `E: HasView`).
    #[must_use]
    #[inline]
    pub fn else_view(&self) -> Option<&E::View>
    where
        E: HasView,
    {
        match &self.0 {
            IfBranch::Else(e) => Some(e.view()),
            IfBranch::Then(_) => None,
        }
    }

    /// Borrows either the `Then` or `Else` payload as a canonical pure view.
    #[must_use]
    #[inline]
    pub fn as_view(&self) -> IfBranch<&T::View, &E::View>
    where
        T: HasView,
        E: HasView,
    {
        match &self.0 {
            IfBranch::Then(v) => IfBranch::Then(v.view()),
            IfBranch::Else(e) => IfBranch::Else(e.view()),
        }
    }
}

impl<T, E> IsBase for IfBranchView<T, E> {}

// SAFETY: `IfBranchView<T, E>` is its own idempotent canonical pure observation view.
unsafe impl<T, E> HasView for IfBranchView<T, E> {
    type View = Self;

    #[inline]
    fn view(&self) -> &Self {
        self
    }
}

// SAFETY: Transparent wrapper delegating drop purely to inner `IfBranch<T, E>`.
unsafe impl<T: PureDrop, E: PureDrop> PureDrop for IfBranchView<T, E> {}

impl<T, E> fmt::Debug for IfBranchView<T, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IfBranchView")
            .field("is_then", &self.is_then())
            .finish()
    }
}

// SAFETY: `IfBranch<T, E>` reduces to `IfBranchView<T, E>`, requiring `HasView` independently per accessed branch.
unsafe impl<T, E> HasView for IfBranch<T, E> {
    type View = IfBranchView<T, E>;

    #[inline]
    fn view(&self) -> &IfBranchView<T, E> {
        IfBranchView::from_ref(self)
    }
}

// SAFETY: `IfBranchView` compares by `Then`/`Else` discriminant and matching-branch `PureEq`, strictly consistent with `#[derive(PartialEq, Eq)]`.
unsafe impl<T1, E1, T2, E2, L, R> BaseEq<IfBranchView<T2, E2>, L, R> for IfBranchView<T1, E1>
where
    T1: PureEq<T2>,
    T2: PureEq<T1>,
    E1: PureEq<E2>,
    E2: PureEq<E1>,
    L: ?Sized + HasBase<Base = IfBranchView<T1, E1>>,
    R: ?Sized + HasBase<Base = IfBranchView<T2, E2>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (IfBranch::Then(a), IfBranch::Then(b)) => a.pure_eq(b),
            (IfBranch::Else(a), IfBranch::Else(b)) => a.pure_eq(b),
            _ => false,
        }
    }
}

// SAFETY: `IfBranchView` compares lexicographically by `Then < Else` and matching-branch `PureOrd`, strictly consistent with `#[derive(PartialOrd, Ord)]`.
unsafe impl<T1, E1, T2, E2, L, R> BaseOrd<IfBranchView<T2, E2>, L, R> for IfBranchView<T1, E1>
where
    T1: PureOrd<T2>,
    T2: PureOrd<T1>,
    E1: PureOrd<E2>,
    E2: PureOrd<E1>,
    L: ?Sized + HasBase<Base = IfBranchView<T1, E1>>,
    R: ?Sized + HasBase<Base = IfBranchView<T2, E2>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        match (lhs.as_base().as_raw(), rhs.as_base().as_raw()) {
            (IfBranch::Then(a), IfBranch::Then(b)) => a.pure_cmp(b),
            (IfBranch::Else(a), IfBranch::Else(b)) => a.pure_cmp(b),
            (IfBranch::Then(_), IfBranch::Else(_)) => Ordering::Less,
            (IfBranch::Else(_), IfBranch::Then(_)) => Ordering::Greater,
        }
    }
}

// SAFETY: Strictly matches `IfBranch<T, E>`'s `#[derive(Hash)]` discriminant and branch-payload write sequence.
unsafe impl<T: PureHash, E: PureHash, C: ?Sized + HasBase<Base = IfBranchView<T, E>>> BaseHash<C>
    for IfBranchView<T, E>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let branch = input.as_base().as_raw();
        core::mem::discriminant(branch).hash(state);
        match branch {
            IfBranch::Then(v) => v.pure_hash(state),
            IfBranch::Else(e) => e.pure_hash(state),
        }
    }
}

/// Enum family and variant marker namespace for [`IfBranch<T, E>`] ([`if_branch::Enum`], [`if_branch::Then`], [`if_branch::Else`]).
pub mod if_branch {
    use super::{Next, Variant, Zero};

    /// Enum-family marker for [`IfBranch`](super::IfBranch).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Enum;

    /// Variant marker for [`IfBranch::Then`](super::IfBranch::Then) (slot 0: `Zero`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Then;

    /// Variant marker for [`IfBranch::Else`](super::IfBranch::Else) (slot 1: `Next<Zero>`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub struct Else;

    impl Variant for Then {
        type Enum = Enum;
        type Index = Zero;
    }

    impl Variant for Else {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
}

// SAFETY: `IfBranch<T, E>` has exactly two mutually exclusive exhaustive variants: `Then` (slot 0, payload `T`) and `Else` (slot 1, payload `E`).
unsafe impl<T, E> HasVariants for IfBranch<T, E> {
    type Enum = if_branch::Enum;
    type Variants = VariantList<if_branch::Then, T, VariantList<if_branch::Else, E, Nil>>;
}

// SAFETY: Checks `Then` discriminant only without touching payloads.
unsafe impl<T, E> VariantCheck<if_branch::Then> for IfBranch<T, E> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_then()
    }
}

// SAFETY: Checks `Else` discriminant only without touching payloads.
unsafe impl<T, E> VariantCheck<if_branch::Else> for IfBranch<T, E> {
    #[inline]
    fn is_variant(&self) -> bool {
        self.is_else()
    }
}

// SAFETY: Losslessly extracts `Then` payload or returns `Else` intact.
unsafe impl<T, E> VariantExtract<if_branch::Then> for IfBranch<T, E> {
    type Payload = T;

    #[inline]
    fn extract(self) -> Result<T, Self> {
        match self {
            Self::Then(v) => Ok(v),
            other @ Self::Else(_) => Err(other),
        }
    }
}

// SAFETY: Losslessly extracts `Else` payload or returns `Then` intact.
unsafe impl<T, E> VariantExtract<if_branch::Else> for IfBranch<T, E> {
    type Payload = E;

    #[inline]
    fn extract(self) -> Result<E, Self> {
        match self {
            Self::Else(e) => Ok(e),
            other @ Self::Then(_) => Err(other),
        }
    }
}

// SAFETY: Purely constructs `IfBranch::Then(payload)`.
unsafe impl<T, E> VariantInject<if_branch::Then> for IfBranch<T, E> {
    type Payload = T;

    #[inline]
    fn inject(payload: T) -> Self {
        Self::Then(payload)
    }
}

// SAFETY: Purely constructs `IfBranch::Else(payload)`.
unsafe impl<T, E> VariantInject<if_branch::Else> for IfBranch<T, E> {
    type Payload = E;

    #[inline]
    fn inject(payload: E) -> Self {
        Self::Else(payload)
    }
}

// SAFETY: `IfBranchView<T, E>` transparently wraps `IfBranch<T, E>` with two mutually exclusive exhaustive variants `Then` and `Else`.
unsafe impl<T, E> BaseEnum for IfBranchView<T, E> {
    type Enum = if_branch::Enum;
    type Variants = VariantList<if_branch::Then, T, VariantList<if_branch::Else, E, Nil>>;
}

// SAFETY: Checks `Then` discriminant only without touching payloads.
unsafe impl<T, E> BaseVariantCheck<if_branch::Then> for IfBranchView<T, E> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_then()
    }
}

// SAFETY: Checks `Else` discriminant only without touching payloads.
unsafe impl<T, E> BaseVariantCheck<if_branch::Else> for IfBranchView<T, E> {
    #[inline]
    fn is_variant_base(&self) -> bool {
        self.is_else()
    }
}

// SAFETY: Reduces via `IfBranchView::then_view` to `&'a T::View`, upholding the view firewall and implicit lifetime.
unsafe impl<'a, T: HasView, E> BaseVariantExtract<if_branch::Then, &'a IfBranchView<T, E>>
    for IfBranchView<T, E>
{
    type Payload = &'a T::View;

    #[inline]
    fn extract_base(input: &'a IfBranchView<T, E>) -> Option<&'a T::View> {
        input.then_view()
    }
}

// SAFETY: Reduces via `IfBranchView::else_view` to `&'a E::View`, upholding the view firewall and implicit lifetime.
unsafe impl<'a, T, E: HasView> BaseVariantExtract<if_branch::Else, &'a IfBranchView<T, E>>
    for IfBranchView<T, E>
{
    type Payload = &'a E::View;

    #[inline]
    fn extract_base(input: &'a IfBranchView<T, E>) -> Option<&'a E::View> {
        input.else_view()
    }
}
