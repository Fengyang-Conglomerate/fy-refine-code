//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for `alloc` heap types compared against [`Subset`], plus zero-allocation [`Borrow`] forwarding for `Subset`.

use alloc::borrow::{Cow, ToOwned};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, LinkedList, VecDeque};
use alloc::ffi::CString;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::ffi::CStr;
use core::pin::Pin;

use crate::pure::cmp::PureEq;
use crate::pure::pred::PredOnView;
use crate::pure::ty::PureBorrow;
use crate::subset::Subset;

impl_rhs_subset_ord!(
    String,
    CString,
    Box<str>,
    Box<CStr>,
    Box<String>,
    Box<CString>,
    Box<()>,
    Box<bool>,
    Box<char>,
    Box<u8>,
    Box<u16>,
    Box<u32>,
    Box<u64>,
    Box<u128>,
    Box<usize>,
    Box<i8>,
    Box<i16>,
    Box<i32>,
    Box<i64>,
    Box<i128>,
    Box<isize>,
);

// Note: both `Box<T>` and `Pin<P>` are `#[fundamental]`, so generic `Box<T>` LHS forwarding violates orphan rules (`E0210`); cover common concrete and non-fundamental wrapper forms.
impl_rhs_subset_ord!(
    Pin<Box<str>>,
    Pin<Box<CStr>>,
    Pin<Box<String>>,
    Pin<Box<CString>>,
);
impl_rhs_subset_generic_ord!([T] Box<[T]>);
impl_rhs_subset_generic_ord!([T] Box<Vec<T>>);
impl_rhs_subset_generic_ord!([T] Pin<Box<[T]>>);
impl_rhs_subset_generic_ord!([T] Pin<Box<Vec<T>>>);
impl_rhs_subset_generic_ord!([T: ?Sized] Rc<T>);
impl_rhs_subset_generic_ord!([T: ?Sized] Arc<T>);
impl_rhs_subset_generic_ord!([T: ?Sized] Pin<Rc<T>>);
impl_rhs_subset_generic_ord!([T: ?Sized] Pin<Arc<T>>);
impl_rhs_subset_generic_ord!([T] Vec<T>);
impl_rhs_subset_generic_ord!([T] VecDeque<T>);
impl_rhs_subset_generic_ord!([T] LinkedList<T>);
impl_rhs_subset_generic_ord!([T] BTreeSet<T>);
impl_rhs_subset_generic_ord!([K, V] BTreeMap<K, V>);
impl_rhs_subset_generic_ord!(['a, B: ?Sized + ToOwned] Cow<'a, B>);

macro_rules! impl_borrow_slice_view {
    ($($Owned:ty => $Borrowed:ty),+ $(,)?) => {
        $(
            impl<P: PredOnView<$Owned>> Borrow<$Borrowed> for Subset<P, $Owned>
            where
                Self: PureEq,
            {
                #[inline]
                fn borrow(&self) -> &$Borrowed {
                    self.inner.as_ref()
                }
            }

            // SAFETY: Audited stdlib slice borrow; always terminates without side effects and matches the underlying `Eq`/`Ord`/`Hash`.
            unsafe impl<P: PredOnView<$Owned>> PureBorrow<$Borrowed> for Subset<P, $Owned> where
                Self: PureEq
            {
            }
        )+
    };
}

impl_borrow_slice_view!(
    String => str,
    Box<str> => str,
    Rc<str> => str,
    Arc<str> => str,
    CString => CStr,
    Box<CStr> => CStr,
    Rc<CStr> => CStr,
    Arc<CStr> => CStr,
);

impl<'a, P: PredOnView<Cow<'a, str>>> Borrow<str> for Subset<P, Cow<'a, str>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &str {
        self.inner.as_ref()
    }
}

// SAFETY: Borrowing `&str` from `Cow<'_, str>` matches `Subset<P, Cow<'_, str>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<Cow<'a, str>>> PureBorrow<str> for Subset<P, Cow<'a, str>> where
    Self: PureEq
{
}

impl<'a, P: PredOnView<Cow<'a, CStr>>> Borrow<CStr> for Subset<P, Cow<'a, CStr>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &CStr {
        self.inner.as_ref()
    }
}

// SAFETY: Borrowing `&CStr` from `Cow<'_, CStr>` matches `Subset<P, Cow<'_, CStr>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<Cow<'a, CStr>>> PureBorrow<CStr> for Subset<P, Cow<'a, CStr>> where
    Self: PureEq
{
}

impl<P: PredOnView<Vec<T>>, T: Eq + PureEq> Borrow<[T]> for Subset<P, Vec<T>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[T] {
        self.inner.as_slice()
    }
}

// SAFETY: Borrowing `&[T]` from `Vec<T>` matches `Subset<P, Vec<T>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<Vec<T>>, T: Eq + PureEq> PureBorrow<[T]> for Subset<P, Vec<T>> where
    Self: PureEq
{
}

impl<P: PredOnView<Box<[T]>>, T: Eq + PureEq> Borrow<[T]> for Subset<P, Box<[T]>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[T] {
        &self.inner
    }
}

// SAFETY: Borrowing `&[T]` from `Box<[T]>` matches `Subset<P, Box<[T]>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<Box<[T]>>, T: Eq + PureEq> PureBorrow<[T]> for Subset<P, Box<[T]>> where
    Self: PureEq
{
}

impl<P: PredOnView<Rc<[T]>>, T: Eq + PureEq> Borrow<[T]> for Subset<P, Rc<[T]>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[T] {
        &self.inner
    }
}

// SAFETY: Borrowing `&[T]` from `Rc<[T]>` matches `Subset<P, Rc<[T]>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<Rc<[T]>>, T: Eq + PureEq> PureBorrow<[T]> for Subset<P, Rc<[T]>> where
    Self: PureEq
{
}

impl<P: PredOnView<Arc<[T]>>, T: Eq + PureEq> Borrow<[T]> for Subset<P, Arc<[T]>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[T] {
        &self.inner
    }
}

// SAFETY: Borrowing `&[T]` from `Arc<[T]>` matches `Subset<P, Arc<[T]>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<P: PredOnView<Arc<[T]>>, T: Eq + PureEq> PureBorrow<[T]> for Subset<P, Arc<[T]>> where
    Self: PureEq
{
}

impl<'a, P: PredOnView<Cow<'a, [T]>>, T: Clone + Eq + PureEq> Borrow<[T]>
    for Subset<P, Cow<'a, [T]>>
where
    Self: PureEq,
{
    #[inline]
    fn borrow(&self) -> &[T] {
        self.inner.as_ref()
    }
}

// SAFETY: Borrowing `&[T]` from `Cow<'_, [T]>` matches `Subset<P, Cow<'_, [T]>>`'s `Eq`/`Ord`/`Hash`.
unsafe impl<'a, P: PredOnView<Cow<'a, [T]>>, T: Clone + Eq + PureEq> PureBorrow<[T]>
    for Subset<P, Cow<'a, [T]>>
where
    Self: PureEq,
{
}
