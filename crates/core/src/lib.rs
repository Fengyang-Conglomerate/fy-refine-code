//! `fy-refine-core`: zero-runtime-overhead refinement subset carriers, dual-axis pure observation views, fine-grained purity contracts, and white-box function operators.
//!
//! # Core Design Highlights
//!
//! 1. **Dual-Axis Orthogonal Unwrapping ([`HasBase`](pure::ty::HasBase) × [`HasView`](pure::view::HasView))**:
//!    - **Proof-unwrapping axis ([`IsBase`](pure::ty::IsBase) / [`HasBase`](pure::ty::HasBase))**: strips arbitrary layers of [`Subset`](subset::Subset) refinement wrappers down to the underlying root carrier;
//!    - **Storage & pure-observation unwrapping axis ([`HasView`](pure::view::HasView))**: strips storage/indirection wrappers such as `&T`, `Box`, `Rc`, `Arc`, `String`, `Vec`, and `Cow`, reducing to idempotent canonical pure observation views (`str`, `SliceView<T>`, `DequeView<T>`, etc.),
//!      physically hiding `capacity()`, `as_slices()`, hash bucket ordering, reference counts, `Cow` variant discriminants, and `UnsafeCell`, while preserving outer [`Subset`](subset::Subset) refinement proof wrappers.
//! 2. **Two-Tier Symmetric Purity Protocol (`Base*` × `Pure*`)**:
//!    - The low-level `unsafe` implementation protocol is anchored on root carriers [`IsBase`](pure::ty::IsBase) ([`BaseFunc`](pure::func::BaseFunc), [`BaseEq`](pure::cmp::BaseEq), [`BaseOrd`](pure::cmp::BaseOrd), [`BaseHash`](pure::hash::BaseHash)),
//!      bypassing orphan-rule limits for non-`#[fundamental]` types and enabling monotonic inheritance across all layers, downstream subset unlocking, and cross-base comparisons;
//!    - The high-level safe consumer contract ([`PureFunc`](pure::func::PureFunc), [`PureEq`](pure::cmp::PureEq), [`PureOrd`](pure::cmp::PureOrd), [`PureHash`](pure::hash::PureHash), plus [`PureDrop`](pure::ty::PureDrop) and [`PureClone`](pure::ty::PureClone)) provides minimal bounds for generic code.
//! 3. **Type-Level Well-Formedness Guarantee ([`Subset<P, T>`](subset::Subset))**:
//!    The struct definition itself constrains `T: ?Sized + HasView` and `P: PredOnView<T>`, statically preventing invalid predicates and non-purely-observable carriers at compile time.
//!
//! # Top-Level Three-Module Architecture
//!
//! - [`pure`]: **Carrier identity, pure observation views, and purity contracts** — includes [`ty`](pure::ty) (with [`IsBase`](pure::ty::IsBase) / [`HasBase`](pure::ty::HasBase)), [`view`](pure::view), [`func`](pure::func), [`pred`](pure::pred), [`cmp`](pure::cmp), [`hash`](pure::hash), [`iter`](pure::iter), and [`variant`](pure::variant);
//! - [`subset`]: **Refinement subset carriers** — defines the `#[repr(transparent)]` wrapper [`Subset<P, T>`](subset::Subset), layout-transparent zero-copy casts in [`subset::cast`] (plus element-wise slice/array/container unwrapping and `AllElems`/`AllBytes` bidirectional isomorphisms), lossless bidirectional exact proof handles in [`subset::exact`] (including evidential leaves [`DecideLeaf`](subset::exact::DecideLeaf) and quantifier witnesses [`ElemWitness`](subset::exact::ElemWitness)), and three-tier canonical float subsets in [`subset::float`];
//! - [`func`]: **White-box point-free operators** — includes general wiring [`wire`](func::wire), compile-time constants [`constant`](func::constant) (including shorthand declarative macros [`define_const_str!`] / [`define_const_val!`]), and domain operators [`branch`](func::branch), [`cmp`](func::cmp), [`collection`](func::collection), [`float`](func::float), [`index`](func::index), [`int`](func::int), [`iter`](func::iter), [`len`](func::len), [`logic`](func::logic), `path` (`std` feature), [`proj`](func::proj), [`slice`](func::slice), and [`subset`](func::subset).
//!
//! # Quick Example
//!
//! ```
//! use fy_refine_core::func::cmp::Gt0;
//! use fy_refine_core::func::int::IsEven;
//! use fy_refine_core::func::logic::AndFork;
//! use fy_refine_core::subset::Subset;
//! use fy_refine_core::subset::exact::OrBranch;
//!
//! type PosEven = AndFork<Gt0, IsEven>;
//!
//! let ok = Subset::<PosEven, i32>::try_from_val(8).expect("8 > 0 && even");
//! assert_eq!(*ok.as_inner(), 8);
//!
//! // On failure, carries an exact counter-path proof: 7 > 0, but odd.
//! let err = Subset::<PosEven, i32>::try_from_val(7).expect_err("7 is odd");
//! assert!(matches!(err.into_branch(), OrBranch::Second(_)));
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod func;
pub mod pure;
pub mod subset;

mod sealed {
    pub trait SameTypeSealed<T: ?Sized> {}
    impl<T: ?Sized> SameTypeSealed<T> for T {}
}

/// Hidden type-equality trait used by derive macros to statically verify helper-type equivalence inside `unsafe trait` impls.
#[doc(hidden)]
pub trait __MacroSameType<T: ?Sized>: sealed::SameTypeSealed<T> {}

impl<T: ?Sized> __MacroSameType<T> for T {}

/// Internal zero-sized strictly invariant marker alias.
///
/// Places the generic parameter `T` (including `?Sized` types) in a mutable raw pointer `*mut T`
/// parameter position of a function pointer to enforce strict invariance, while relying on `fn(...)`
/// unconditionally implementing `Send + Sync + Copy + Unpin + Sized` without adding extra drop-check
/// constraints to the host struct.
pub(crate) type Invariant<T> = core::marker::PhantomData<fn(*mut T)>;

#[cfg(test)]
mod tests {
    use super::Invariant;

    const fn assert_auto_traits<T: Send + Sync + Copy + Unpin + Sized + 'static>() {}

    #[test]
    fn invariant_marker_properties() {
        assert_auto_traits::<Invariant<*mut u8>>();
        assert_auto_traits::<Invariant<str>>();
        assert_auto_traits::<Invariant<[u8]>>();
        assert_eq!(core::mem::size_of::<Invariant<str>>(), 0);
    }
}
