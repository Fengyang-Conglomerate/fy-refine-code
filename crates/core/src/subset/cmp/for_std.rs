//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for `std` types compared against [`Subset`], plus zero-allocation [`Borrow<OsStr>`] forwarding for `Subset`.

use core::borrow::Borrow;
use core::pin::Pin;
use std::borrow::Cow;
use std::boxed::Box;
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::rc::Rc;
use std::sync::Arc;

use crate::pure::cmp::PureEq;
use crate::pure::pred::PredOnView;
use crate::pure::ty::PureBorrow;
use crate::pure::view::HasView;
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

impl<'a, P: PredOnView<&'a OsStr>> Borrow<OsStr> for Subset<P, &'a OsStr>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner
    }
}

// SAFETY: Borrowing `&OsStr` from `&OsStr` matches `Subset<P, &OsStr>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<&'a OsStr>> PureBorrow<OsStr> for Subset<P, &'a OsStr> where
    Self: PureEq
{
}

// Recursively forwards `Borrow<OsStr>` through nested `Subset<P, Subset<Q, T>>`.
impl<P, Q, T> Borrow<OsStr> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Subset<Q, T>: PureBorrow<OsStr>,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner.borrow()
    }
}

// SAFETY: Recursively delegates to inner certified `PureBorrow<OsStr>`, staying strictly consistent with nested `Subset`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P, Q, T> PureBorrow<OsStr> for Subset<P, Subset<Q, T>>
where
    T: ?Sized + HasView,
    Q: PredOnView<T>,
    P: PredOnView<Subset<Q, T>>,
    Self: PureEq,
    Subset<Q, T>: PureBorrow<OsStr>,
{
}

impl<P: PredOnView<OsString>> Borrow<OsStr> for Subset<P, OsString>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner.as_os_str()
    }
}

// SAFETY: Borrowing `&OsStr` from `OsString` matches `Subset<P, OsString>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<OsString>> PureBorrow<OsStr> for Subset<P, OsString> where Self: PureEq {}

impl<P: PredOnView<Box<OsStr>>> Borrow<OsStr> for Subset<P, Box<OsStr>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner.as_ref()
    }
}

// SAFETY: Borrowing `&OsStr` from `Box<OsStr>` matches `Subset<P, Box<OsStr>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<Box<OsStr>>> PureBorrow<OsStr> for Subset<P, Box<OsStr>> where Self: PureEq
{}

impl<P: PredOnView<Rc<OsStr>>> Borrow<OsStr> for Subset<P, Rc<OsStr>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner.as_ref()
    }
}

// SAFETY: Borrowing `&OsStr` from `Rc<OsStr>` matches `Subset<P, Rc<OsStr>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<Rc<OsStr>>> PureBorrow<OsStr> for Subset<P, Rc<OsStr>> where Self: PureEq {}

impl<P: PredOnView<Arc<OsStr>>> Borrow<OsStr> for Subset<P, Arc<OsStr>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner.as_ref()
    }
}

// SAFETY: Borrowing `&OsStr` from `Arc<OsStr>` matches `Subset<P, Arc<OsStr>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<Arc<OsStr>>> PureBorrow<OsStr> for Subset<P, Arc<OsStr>> where Self: PureEq
{}

impl<'a, P: PredOnView<Cow<'a, OsStr>>> Borrow<OsStr> for Subset<P, Cow<'a, OsStr>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &OsStr {
        self.inner.as_ref()
    }
}

// SAFETY: Borrowing `&OsStr` from `Cow<'_, OsStr>` matches `Subset<P, Cow<'_, OsStr>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<Cow<'a, OsStr>>> PureBorrow<OsStr> for Subset<P, Cow<'a, OsStr>> where
    Self: PureEq
{
}
