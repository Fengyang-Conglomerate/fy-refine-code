//! Symmetric LHS `PartialEq` / `PartialOrd` forwarding for `alloc` heap types compared against [`Subset`](crate::subset::Subset).
//! ([`core::borrow::Borrow`] forwarding from sized carriers such as `String`, `CString`, `Vec<T>`, `Box`, `Rc`, `Arc`, and `Cow` to `str`, `CStr`, `[T]`, and refined DSTs is covered generically by `for_builtin` and `for_core`.)

use alloc::borrow::{Cow, ToOwned};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, LinkedList, VecDeque};
use alloc::ffi::CString;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ffi::CStr;
use core::pin::Pin;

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
