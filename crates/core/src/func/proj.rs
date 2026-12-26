//! Heterogeneous positional field projection operator: provides statically bounds-safe positional projection [`Proj<const I: usize>`].
//!
//! # Scope and Boundaries
//!
//! - **Dedicated to tuples and tuple structs**: [`Proj<I>`] targets heterogeneous product types accessed by position `.0`, `.1`, ... in Rust (built-in `1..=12`-tuples, as well as downstream tuple structs hooked up via `#[derive(PureView)]` or manual [`BaseFunc`] impls);
//! - **Orthogonal to sequence indexing**: for homogeneous element indexing on fixed-length arrays and refined slices/collections, use [`crate::func::index::Index`] and [`crate::func::index::TryIndex`]; for named structs, use named field-access operators;
//! - **Unified `BaseFunc` bridging**: shared references reduce via [`HasView`] and [`HasBase::as_base`] to the base view before delegating to [`BaseFunc`], so downstream tuple structs only need to implement `BaseFunc<Proj<I>, &MyView>` on their local view type to automatically penetrate `&T`, `Box`, `Rc`, `Arc`, `Cow`, and arbitrary nested [`Subset`](crate::subset::Subset) layers with zero orphan issues and full non-`'static` lifetime support.

use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;

/// Heterogeneous positional field projection operator (supports `0..12` tuple positions and downstream tuple structs wired via [`BaseFunc`]):
/// shared references yield `&Field::View` (requiring [`HasView`] only on the projected field while allowing interior mutability in other fields);
/// owned tuples return ownership of the target component (requiring [`PureDrop`](crate::pure::ty::PureDrop) only on the dropped sibling components).
///
/// Out-of-bounds positional projections fail at compile time with `E0277`:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::proj::Proj;
/// use fy_refine_core::func::wire::single::Then;
/// use fy_refine_core::subset::Subset;
///
/// // A 2-tuple has no position 2; constructing this type is statically rejected.
/// fn reject_oob_tuple_proj(_s: Subset<Then<Proj<2>, Gt0>, (u8, u8)>) {}
/// ```
///
/// Projecting an interior-mutable field (such as `RefCell`) is blocked at compile time by the view firewall:
///
/// ```compile_fail,E0277
/// use core::cell::RefCell;
/// use fy_refine_core::func::proj::Proj;
/// use fy_refine_core::pure::func::PureFunc;
///
/// fn reject_interior_mut_tuple_proj(p: &(u8, RefCell<bool>)) {
///     let _ = Proj::<1>::call(p);
/// }
/// ```
///
/// By-value projection that would drop a non-`PureDrop` sibling component is statically rejected:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::proj::Proj;
/// use fy_refine_core::pure::func::PureFunc;
///
/// struct Linear(u8);
/// impl Drop for Linear { fn drop(&mut self) {} }
///
/// fn reject_impure_drop_proj(p: (u8, Linear)) -> u8 {
///     Proj::<0>::call(p)
/// }
/// ```
#[derive(Debug)]
pub struct Proj<const I: usize>(());

// SAFETY: Reduces via `HasView` and peels `Subset` wrappers to the base view before delegating to `BaseFunc`; terminating, side-effect free, reads no non-exclusive mutable sources, and consistent across layers.
// Passing `&'a <T::View as HasBase>::Base` directly in the trait header leverages Rust's implied outlives bounds for native non-`'static` lifetime and `PredOnView` `for<'a>` compatibility.
unsafe impl<'a, const I: usize, T: ?Sized + HasView> PureFunc<&'a T> for Proj<I>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFunc<Proj<I>, &'a <T::View as HasBase>::Base>,
{
    type Output =
        <<T::View as HasBase>::Base as BaseFunc<Proj<I>, &'a <T::View as HasBase>::Base>>::Output;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseFunc<Proj<I>, &'a <T::View as HasBase>::Base>>::call(
            input.view().as_base(),
        )
    }
}

mod for_builtin;
