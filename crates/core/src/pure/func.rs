//! Pure function safety contracts: defines the crate-wide stateless pure function protocol [`PureFunc`] and [`BaseFunc`] for root base carriers integrating built-in domain operators.
//!
//! # Design Principles
//!
//! 1. **Two-Layer Symmetric Extension Protocol**:
//!    - **Implement [`PureFunc<Input>`] to define new operators**: all nullary constants, unary transformations, n-ary operations, and boolean predicates are uniformly expressed via [`PureFunc<Input>`].
//!      [`PureFunc`] intentionally avoids forcing a [`HasView`](crate::pure::view::HasView) bound on `Input`, preventing call-site type inference ambiguity and allowing generic dataflow wiring operators to move locally mutable carriers losslessly.
//!    - **Implement [`BaseFunc<Op, Input>`] to attach a new carrier to built-in operators**: built-in domain operators (e.g., `Len`, `Gt0`, `IsEven`) first reduce the input to its idempotent canonical pure view via [`HasView::view`](crate::pure::view::HasView::view)
//!      (preserving outer [`Subset`](crate::subset::Subset) refinement shells), then dispatch along [`HasBase::Base`](crate::pure::ty::HasBase::Base)
//!      to the root base carrier's [`BaseFunc<Op, Input>`]. Downstream crates can cover arbitrarily deep `Subset` layers via monotonic inheritance markers or provide specialized implementations for specific refinement layers.
//! 2. **Interior-Mutability Read Firewall**:
//!    Any operation reading `UnsafeCell` interior-mutable slots, external global state, or physical allocation metadata is forbidden from implementing these contracts, ensuring that refinement predicate truth values remain invariant from the source.

use crate::pure::ty::IsBase;

/// Stateless pure function contract: guarantees evaluation is total (always terminating), side-effect-free, and free of non-exclusive mutable or physical-metadata reads.
///
/// # Safety
///
/// Implementors must guarantee that for every valid input `input: Input`:
///
/// 1. **Total and panic-free**: [`Self::call`] must return normally in finite steps, never panicking, aborting, or looping infinitely;
///    if evaluation drops `input` or any of its fields by value, the dropped types' destructors must satisfy the safety requirements of [`PureDrop`](crate::pure::ty::PureDrop);
/// 2. **No externally observable side effects**: evaluation must not mutate global or thread-local state, modify any interior-mutable container, or perform external I/O;
/// 3. **No reads of non-exclusive mutable or physically transient data sources**: evaluation may read only the stable portion that cannot be mutated by safe code without exclusive `&mut` access, and must never read or project into observable outputs:
///    - Interior-mutable data governed by `UnsafeCell` (such as `Cell::get`, `RefCell::borrow`, `Atomic*::load`, `Mutex::lock`, etc.; note that while [`PureClone`](crate::pure::ty::PureClone) acting on hidden opaque auxiliary slots without `HasView` preserves view strong equality for [`Subset::clone`](crate::subset::Subset), [`Cloned`](crate::func::wire::single::Cloned) requires `HasView<View = Self>` to statically block cloning bare `Cell` / `OnceCell` / `OnceLock` or composite carriers containing `opaque` fields via shared references);
///    - Global or thread-local mutable state, system clocks, randomness, or external environment inputs;
///    - Physical metadata such as memory addresses, container preallocated `capacity`, ring-buffer physical splits `as_slices`, hash-table physical bucket order, or smart-pointer reference counts;
/// 4. **Subset evaluation consistency**: the output must not depend on [`Subset`](crate::subset::Subset) nesting depth or type-reflection identities (`TypeId`/`type_name`);
///    if an operator covers both a superset and a refined subset input, both must produce identical underlying results after peeling the `Subset` shell.
pub unsafe trait PureFunc<Input> {
    /// Result type produced by evaluating the pure function.
    type Output;

    /// Evaluates the stateless pure function on `input`.
    #[must_use]
    fn call(input: Input) -> Self::Output;

    /// Hidden hook for derive macros inside `unsafe impl PureFunc` to forward through the real core `HasView`/`HasBase`/`BaseFunc`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_forward_base_func<'__fy_a, __FyT, __FyOp>(
        input: &'__fy_a __FyT,
    ) -> <<__FyT::View as crate::pure::ty::HasBase>::Base as BaseFunc<
        __FyOp,
        &'__fy_a <__FyT::View as crate::pure::ty::HasBase>::Base,
    >>::Output
    where
        __FyT: ?Sized + crate::pure::view::HasView,
        __FyT::View: crate::pure::ty::HasBase,
        <__FyT::View as crate::pure::ty::HasBase>::Base:
            BaseFunc<__FyOp, &'__fy_a <__FyT::View as crate::pure::ty::HasBase>::Base>,
    {
        <<__FyT::View as crate::pure::ty::HasBase>::Base as BaseFunc<
            __FyOp,
            &'__fy_a <__FyT::View as crate::pure::ty::HasBase>::Base,
        >>::call(crate::pure::ty::HasBase::as_base(
            crate::pure::view::HasView::view(input),
        ))
    }

    /// Hidden hook for derive macros inside `unsafe impl PureFunc` to invoke the real `HasView::view` and verify the view type.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_view<__FyF: ?Sized + crate::pure::view::HasView>(field: &__FyF) -> &__FyF::View {
        crate::pure::view::HasView::view(field)
    }
}

/// Root-base-carrier contract for built-in domain operators: allows an [`IsBase`] root carrier `Self` to implement operator `Op` for itself or specific [`Subset`](crate::subset::Subset) refinement layers.
///
/// Because `Self` occupies the orphan-rule primary anchor (`T0`), a downstream crate implementing [`IsBase`] for a local root carrier `Foo` can either cover the bare type and all `Subset` nesting depths at once via `C: ?Sized + HasBase<Base = Foo>`,
/// or use a custom monotonic inheritance marker to unlock domain operators selectively on a specific refinement subset and all further refinements of it.
///
/// # Safety
///
/// Implementors must guarantee that for every valid input `input: Input`:
///
/// 1. **Root base carrier alignment**: peeling the top-level reference and outer [`Subset`](crate::subset::Subset) layers from `Input` must yield `Self`;
/// 2. **Full pure-function compliance**: [`Self::call`] must satisfy requirements 1–4 of [`PureFunc`];
/// 3. **Domain contract and [`HasNot`](crate::pure::pred::HasNot) complementarity**: evaluation semantics must faithfully match `Op`'s mathematical or domain definition;
///    if `Op` is a paired boolean predicate implementing [`HasNot`](crate::pure::pred::HasNot), it may be implemented only when the input domain is exhaustively partitioned by `Op` and `Not<Op>`,
///    and both sides must be implemented with strictly complementary boolean outputs on the same valid input.
pub unsafe trait BaseFunc<Op, Input>: IsBase {
    /// Result type produced by operator `Op` on `Input`.
    type Output;

    /// Evaluates operator `Op` as a stateless pure function on `input`.
    #[must_use]
    fn call(input: Input) -> Self::Output;

    /// Hidden hook for derive macros inside `unsafe impl BaseFunc` to invoke the real `HasView::view`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_view<__FyF: ?Sized + crate::pure::view::HasView>(field: &__FyF) -> &__FyF::View {
        crate::pure::view::HasView::view(field)
    }

    /// Hidden hook for derive macros in tuple-struct projections to statically anchor `Op == Proj<I>`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_assert_proj<const __FY_I: usize>()
    where
        Op: crate::__MacroSameType<crate::func::proj::Proj<__FY_I>>,
    {
    }
}

#[cfg(test)]
mod tests {
    use crate::pure::pred::AutoNot;
    use crate::pure::ty::{HasBase, IsBase};
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    use super::{BaseFunc, PureFunc};

    struct NonEmptyPair;
    impl AutoNot for NonEmptyPair {}

    struct FirstElem;
    // SAFETY: Reduces via `HasView` and delegates to the root carrier's `BaseFunc`, preserving purity and forwarding borrow lifetime `'a`.
    unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for FirstElem
    where
        T::View: HasBase,
        <T::View as HasBase>::Base: BaseFunc<FirstElem, &'a T::View>,
    {
        type Output = <<T::View as HasBase>::Base as BaseFunc<FirstElem, &'a T::View>>::Output;

        fn call(input: &'a T) -> Self::Output {
            <<T::View as HasBase>::Base as BaseFunc<FirstElem, &'a T::View>>::call(input.view())
        }
    }

    #[derive(Debug)]
    struct SmallPair([u8; 2], usize);
    impl IsBase for SmallPair {}
    // SAFETY: All fields lack interior mutability and hidden physical metadata; `Self` is its own idempotent canonical pure view.
    unsafe impl HasView for SmallPair {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }

    // SAFETY: Reads an immutable length field; total and side-effect-free.
    unsafe impl<'a> PureFunc<&'a SmallPair> for NonEmptyPair {
        type Output = bool;

        fn call(x: &'a SmallPair) -> bool {
            x.1 > 0
        }
    }

    // SAFETY: Projects a shared reference to the first element only on a verified non-empty `Subset<NonEmptyPair, SmallPair>`; never out of bounds and reads no mutable source.
    unsafe impl<'a> BaseFunc<FirstElem, &'a Subset<NonEmptyPair, SmallPair>> for SmallPair {
        type Output = &'a u8;

        fn call(s: &'a Subset<NonEmptyPair, SmallPair>) -> &'a u8 {
            &s.as_inner().0[0]
        }
    }

    #[test]
    fn base_func_bridges_subset_specialization_and_borrowed_lifetime_output() {
        let sp = SmallPair([42, 7], 1);
        let non_empty: Subset<NonEmptyPair, SmallPair> =
            Subset::try_from_val(sp).expect("len == 1");
        assert_eq!(*FirstElem::call(&non_empty), 42_u8);
    }
}
