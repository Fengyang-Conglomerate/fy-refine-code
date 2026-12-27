//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for `std` types compared against [`Subset`],
//! plus zero-allocation [`Borrow`] / [`PureBorrow`] forwarding for sized `OsStr` / `Path` carriers and multi-layer nested [`Subset`].

use core::borrow::Borrow;
use core::pin::Pin;
use std::boxed::Box;
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::path::Path;

use crate::pure::pred::PredOnView;
use crate::pure::ty::{HasBase, PureBorrow};
use crate::pure::view::{HasView, PathView};
use crate::subset::Subset;

impl_rhs_subset_ord!(
    OsStr,
    OsString,
    Box<OsStr>,
    Box<OsString>,
    Pin<Box<OsStr>>,
    Pin<Box<OsString>>,
);
impl_rhs_subset_generic_ord!(['a] &'a OsStr);
impl_rhs_subset_generic_ord!(['a] Pin<&'a OsStr>);
impl_rhs_subset_generic_eq!([K, S] HashSet<K, S>);
impl_rhs_subset_generic_eq!([K, V, S] HashMap<K, V, S>);

// Generic sized `OsStr` carriers (`OsString`, `Box<OsStr>`, `Rc<OsStr>`, `Arc<OsStr>`, `Cow<OsStr>`, `&OsStr`, custom carriers, and arbitrarily nested `Subset`) uniformly borrow `&OsStr` with zero allocation.
impl<P: PredOnView<T>, T: HasView> Borrow<OsStr> for Subset<P, T>
where
    T::View: HasBase<Base = OsStr>,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner.view().as_base()
    }
}

// SAFETY: `T::View: HasBase<Base = OsStr>` guarantees `Subset<P, T>` matches the canonical root view `&OsStr` in `Eq`/`Ord`/`Hash` with zero side effects.
unsafe impl<P: PredOnView<T>, T: HasView> PureBorrow<OsStr> for Subset<P, T> where
    T::View: HasBase<Base = OsStr>
{
}

// Single-layer `OsStr` carriers borrow refined `&Subset<P, OsStr>`.
impl<P: PredOnView<T>, T: HasView<View = OsStr>> Borrow<Subset<P, OsStr>> for Subset<P, T> {
    #[inline]
    fn borrow(&self) -> &Subset<P, OsStr> {
        self.as_view()
    }
}

// SAFETY: `self.as_view()` shares the exact canonical view `Subset<P, OsStr>` with `self`.
unsafe impl<P: PredOnView<T>, T: HasView<View = OsStr>> PureBorrow<Subset<P, OsStr>>
    for Subset<P, T>
{
}

// Arbitrarily nested outer subsets transitively borrow an inner `&Subset<Q, OsStr>`.
impl<P, InnerP, InnerT, Q> Borrow<Subset<Q, OsStr>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<OsStr>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, OsStr>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q, OsStr> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q, OsStr>>`, preserving `Eq`/`Ord`/`Hash` strictly.
unsafe impl<P, InnerP, InnerT, Q> PureBorrow<Subset<Q, OsStr>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<OsStr>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, OsStr>>,
{
}

// Two-layer nested `OsStr` carriers directly borrow the two-layer refined view `&Subset<P2, Subset<P1, OsStr>>`.
impl<P2, P1, T> Borrow<Subset<P2, Subset<P1, OsStr>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = OsStr>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<P2, Subset<P1, OsStr>> {
        self.as_view()
    }
}

// SAFETY: `self.as_view()` preserves both refinement layers and the canonical `OsStr` view identically.
unsafe impl<P2, P1, T> PureBorrow<Subset<P2, Subset<P1, OsStr>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = OsStr>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
}

// Three-or-more-layer nested `OsStr` carriers transitively borrow a two-layer refined view `&Subset<Q2, Subset<Q1, OsStr>>`.
impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> Borrow<Subset<Q2, Subset<Q1, OsStr>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<OsStr>,
    Q2: PredOnView<Subset<Q1, OsStr>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, OsStr>>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q2, Subset<Q1, OsStr>> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q2, Subset<Q1, OsStr>>>`, preserving `Eq`/`Ord`/`Hash` strictly.
unsafe impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> PureBorrow<Subset<Q2, Subset<Q1, OsStr>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<OsStr>,
    Q2: PredOnView<Subset<Q1, OsStr>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, OsStr>>>,
{
}

// Generic sized `Path` carriers (`PathBuf`, `Box<Path>`, `Rc<Path>`, `Arc<Path>`, `Cow<Path>`, `&Path`, and arbitrarily nested `Subset`) borrow `&Path` with zero allocation.
impl<P: PredOnView<T>, T: HasView + PureBorrow<Path>> Borrow<Path> for Subset<P, T>
where
    T::View: HasBase<Base = PathView>,
{
    #[inline]
    fn borrow(&self) -> &Path {
        self.inner.borrow()
    }
}

// SAFETY: `T::View` is anchored to `PathView` and borrows without side effects via certified `PureBorrow<Path>`;
// by the `BaseEq`/`BaseOrd`/`BaseHash` safety contracts, any downstream comparison/hashing unlocked on a `PathView` subset must be strictly consistent with the underlying `Path`.
unsafe impl<P: PredOnView<T>, T: HasView + PureBorrow<Path>> PureBorrow<Path> for Subset<P, T> where
    T::View: HasBase<Base = PathView>
{
}

// Single-layer `Path` carriers borrow refined `&Subset<P, Path>` (supporting `Subset<P, Path>::ToOwned` and `Cow<'_, Subset<P, Path>>`).
impl<P: PredOnView<T>, T: HasView<View = PathView> + PureBorrow<Path>> Borrow<Subset<P, Path>>
    for Subset<P, T>
{
    #[inline]
    fn borrow(&self) -> &Subset<P, Path> {
        // SAFETY: `T: HasView<View = PathView> + PureBorrow<Path>` guarantees `self.inner.borrow().view()` is logically identical to `self.inner.view()`,
        // so `P` continues to hold on the borrowed path's `PathView`.
        unsafe { Subset::from_ref_unchecked(self.inner.borrow()) }
    }
}

// SAFETY: Both sides share the exact canonical pure observation view `Subset<P, PathView>`.
unsafe impl<P: PredOnView<T>, T: HasView<View = PathView> + PureBorrow<Path>>
    PureBorrow<Subset<P, Path>> for Subset<P, T>
{
}

// Arbitrarily nested outer subsets transitively borrow an inner `&Subset<Q, Path>`.
impl<P, InnerP, InnerT, Q> Borrow<Subset<Q, Path>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<Path>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, Path>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q, Path> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q, Path>>`, preserving view semantics strictly.
unsafe impl<P, InnerP, InnerT, Q> PureBorrow<Subset<Q, Path>> for Subset<P, Subset<InnerP, InnerT>>
where
    InnerT: HasView,
    InnerP: PredOnView<InnerT>,
    P: PredOnView<Subset<InnerP, InnerT>>,
    Q: PredOnView<Path>,
    Subset<InnerP, InnerT>: PureBorrow<Subset<Q, Path>>,
{
}

// Two-layer nested `Path` carriers borrow the two-layer refined view `&Subset<P2, Subset<P1, Path>>`.
impl<P2, P1, T> Borrow<Subset<P2, Subset<P1, Path>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = PathView> + PureBorrow<Path>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<P2, Subset<P1, Path>> {
        let inner_ref: &Subset<P1, Path> = self.inner.borrow();
        // SAFETY: `inner_ref.view()` and `self.inner.view()` are both the same `Subset<P1, PathView>`, so the outer predicate `P2` continues to hold.
        unsafe { Subset::from_ref_unchecked(inner_ref) }
    }
}

// SAFETY: Both sides share the exact canonical pure observation view `Subset<P2, Subset<P1, PathView>>`.
unsafe impl<P2, P1, T> PureBorrow<Subset<P2, Subset<P1, Path>>> for Subset<P2, Subset<P1, T>>
where
    T: HasView<View = PathView> + PureBorrow<Path>,
    P1: PredOnView<T>,
    P2: PredOnView<Subset<P1, T>>,
{
}

// Three-or-more-layer nested `Path` carriers transitively borrow a two-layer refined view `&Subset<Q2, Subset<Q1, Path>>`.
impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> Borrow<Subset<Q2, Subset<Q1, Path>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<Path>,
    Q2: PredOnView<Subset<Q1, Path>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, Path>>>,
{
    #[inline]
    fn borrow(&self) -> &Subset<Q2, Subset<Q1, Path>> {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates via inner certified `PureBorrow<Subset<Q2, Subset<Q1, Path>>>`, preserving view semantics strictly.
unsafe impl<P, InnerP2, InnerP1, InnerT, Q2, Q1> PureBorrow<Subset<Q2, Subset<Q1, Path>>>
    for Subset<P, Subset<InnerP2, Subset<InnerP1, InnerT>>>
where
    InnerT: HasView,
    InnerP1: PredOnView<InnerT>,
    InnerP2: PredOnView<Subset<InnerP1, InnerT>>,
    P: PredOnView<Subset<InnerP2, Subset<InnerP1, InnerT>>>,
    Q1: PredOnView<Path>,
    Q2: PredOnView<Subset<Q1, Path>>,
    Subset<InnerP2, Subset<InnerP1, InnerT>>: PureBorrow<Subset<Q2, Subset<Q1, Path>>>,
{
}
