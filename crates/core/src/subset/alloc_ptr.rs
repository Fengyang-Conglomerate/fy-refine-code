//! Zero-copy checked construction, unchecked construction, and unwrapping of [`Subset<P, T>`] inside `alloc` smart pointers ([`Box`], [`Rc`], [`Arc`]), natively supporting `T: ?Sized`,
//! as well as [`Subset::to_owned_subset`] and zero-recheck [`ToOwned`] / [`PureToOwned`] implementations for 1- and 2-layer refined DSTs (`str`, `CStr`, `[T]`, `OsStr`, `Path`).
//!
//! Leveraging the `#[repr(transparent)]` layout of `Subset<P, T>` and the standard library `into_raw` / `from_raw` data-pointer round-trip contract for `Box` / `Rc` / `Arc`,
//! existing heap pointers (such as `Box<str>`, `Rc<[u8]>`, and `Arc<str>`) can be refined and unwrapped in place with zero reallocation.

use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::ffi::CString;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ffi::CStr;

use crate::pure::pred::{Not, PredOnView};
use crate::pure::ty::{HasBase, PureClone, PureToOwned};
use crate::pure::view::HasView;

use super::Subset;
use super::exact::{CheckErr, CheckPredOnView, Proof, Val};

impl<P: PredOnView<T>, T: ?Sized + HasView> Subset<P, T> {
    /// Zero-copy reinterpretation of `Box<T>` as `Box<Subset<P, T>>` without runtime checks (supports `T: ?Sized`).
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(val.view()) == true` and continues to hold for the lifetime of the returned instance (absent mutation via mutable escape hatches).
    #[must_use]
    #[inline]
    pub unsafe fn from_box_unchecked(val: Box<T>) -> Box<Self> {
        let raw: *mut T = Box::into_raw(val);
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]` with identical layout, alignment, and wide-pointer metadata to `T`;
        // `raw` came from `Box::into_raw` and unique ownership transfers here.
        unsafe { Box::from_raw(raw as *mut Self) }
    }

    /// Zero-copy reinterpretation of `Rc<T>` as `Rc<Subset<P, T>>` without runtime checks (supports `T: ?Sized`).
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(val.view()) == true` holds for the lifetime of the returned shared pointer.
    #[must_use]
    #[inline]
    pub unsafe fn from_rc_unchecked(val: Rc<T>) -> Rc<Self> {
        let raw: *const T = Rc::into_raw(val);
        // SAFETY: `Rc::into_raw` returns a pointer to the heap data field and `Rc::from_raw` reconstructs `Rc` from that same pointer preserving reference counts;
        // `Subset<P, T>` is `#[repr(transparent)]` with no custom `Drop`, so casting `*const T` to `*const Self` preserves address, alignment, and wide-pointer metadata.
        unsafe { Rc::from_raw(raw as *const Self) }
    }

    /// Zero-copy reinterpretation of `Arc<T>` as `Arc<Subset<P, T>>` without runtime checks (supports `T: ?Sized`).
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(val.view()) == true` holds for the lifetime of the returned shared pointer.
    #[must_use]
    #[inline]
    pub unsafe fn from_arc_unchecked(val: Arc<T>) -> Arc<Self> {
        let raw: *const T = Arc::into_raw(val);
        // SAFETY: `Arc::into_raw` returns a pointer to the heap data field and `Arc::from_raw` reconstructs `Arc` from that same pointer preserving atomic reference counts;
        // `Subset<P, T>` is `#[repr(transparent)]` with no custom `Drop`, so casting `*const T` to `*const Self` preserves address, alignment, and wide-pointer metadata.
        unsafe { Arc::from_raw(raw as *const Self) }
    }

    /// Consumes the outermost [`Subset`] wrapper at zero copy, converting `Box<Subset<P, T>>` back to `Box<T>` (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_inner_box(self: Box<Self>) -> Box<T> {
        let raw: *mut Self = Box::into_raw(self);
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]` with no custom `Drop`, matching `T` in layout, alignment, and wide-pointer metadata.
        unsafe { Box::from_raw(raw as *mut T) }
    }

    /// Consumes the outermost [`Subset`] wrapper at zero copy, converting `Rc<Subset<P, T>>` back to `Rc<T>` (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_inner_rc(self: Rc<Self>) -> Rc<T> {
        let raw: *const Self = Rc::into_raw(self);
        // SAFETY: `Rc::into_raw` / `Rc::from_raw` round-trip via the data pointer preserving reference counts;
        // `Subset<P, T>` is `#[repr(transparent)]` with no custom `Drop`, so casting `*const Self` to `*const T` preserves address, alignment, and wide-pointer metadata.
        unsafe { Rc::from_raw(raw as *const T) }
    }

    /// Consumes the outermost [`Subset`] wrapper at zero copy, converting `Arc<Subset<P, T>>` back to `Arc<T>` (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_inner_arc(self: Arc<Self>) -> Arc<T> {
        let raw: *const Self = Arc::into_raw(self);
        // SAFETY: `Arc::into_raw` / `Arc::from_raw` round-trip via the data pointer preserving atomic reference counts;
        // `Subset<P, T>` is `#[repr(transparent)]` with no custom `Drop`, so casting `*const Self` to `*const T` preserves address, alignment, and wide-pointer metadata.
        unsafe { Arc::from_raw(raw as *const T) }
    }

    /// Zero-copy transpose: `Box<Subset<P, T>>` → `Subset<P, Box<T>>` (natively supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_subset_box(self: Box<Self>) -> Subset<P, Box<T>> {
        let raw_box = self.into_inner_box();
        // SAFETY: `Box<T>::View == T::View`, and `Box<Subset<P, T>>` statically witnesses `P` on `T::View`.
        unsafe { Subset::from_val_unchecked(raw_box) }
    }

    /// Zero-copy transpose: `Rc<Subset<P, T>>` → `Subset<P, Rc<T>>` (natively supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_subset_rc(self: Rc<Self>) -> Subset<P, Rc<T>> {
        let raw_rc = self.into_inner_rc();
        // SAFETY: `Rc<T>::View == T::View`, and `Rc<Subset<P, T>>` statically witnesses `P` on `T::View`.
        unsafe { Subset::from_val_unchecked(raw_rc) }
    }

    /// Zero-copy transpose: `Arc<Subset<P, T>>` → `Subset<P, Arc<T>>` (natively supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_subset_arc(self: Arc<Self>) -> Subset<P, Arc<T>> {
        let raw_arc = self.into_inner_arc();
        // SAFETY: `Arc<T>::View == T::View`, and `Arc<Subset<P, T>>` statically witnesses `P` on `T::View`.
        unsafe { Subset::from_val_unchecked(raw_arc) }
    }

    /// Clones into an owned refined subset `Subset<P, T::Owned>` without rechecking (supports `?Sized` borrowed slices and custom [`PureToOwned`] carrier pairs).
    #[must_use]
    #[inline]
    pub fn to_owned_subset(&self) -> Subset<P, T::Owned>
    where
        T: PureToOwned,
    {
        // SAFETY: `T: PureToOwned` statically guarantees `T::Owned: HasView<View = T::View>` and that `to_owned()` preserves the pure observation view identically,
        // so predicate `P` witnessed by `self` necessarily holds on the newly constructed owned instance.
        unsafe { Subset::from_val_unchecked(self.inner.to_owned()) }
    }
}

macro_rules! impl_dst_subset_to_owned {
    ($Borrowed:ty => $Owned:ty; |$src:ident, $target:ident| $clone_body:block) => {
        impl<P: PredOnView<$Borrowed>> ToOwned for Subset<P, $Borrowed> {
            type Owned = Subset<P, $Owned>;

            #[inline]
            fn to_owned(&self) -> Self::Owned {
                self.to_owned_subset()
            }

            #[inline]
            fn clone_into(&self, target: &mut Self::Owned) {
                let $src = self;
                let $target = target;
                $clone_body
            }
        }

        // SAFETY: Delegates to certified `PureToOwned` for side-effect-free faithful copying, with `Owned::View == Self::View` and `Owned: PureBorrow<Self>`.
        unsafe impl<P: PredOnView<$Borrowed>> PureToOwned for Subset<P, $Borrowed> {}

        impl<P2, P1> ToOwned for Subset<P2, Subset<P1, $Borrowed>>
        where
            P1: PredOnView<$Borrowed>,
            P2: PredOnView<Subset<P1, $Borrowed>>,
        {
            type Owned = Subset<P2, Subset<P1, $Owned>>;

            #[inline]
            fn to_owned(&self) -> Self::Owned {
                self.to_owned_subset()
            }

            #[inline]
            fn clone_into(&self, target: &mut Self::Owned) {
                let $src = self;
                let $target = target;
                $clone_body
            }
        }

        // SAFETY: Delegates two-layer faithful copying with `Owned::View == Self::View` and `Owned: PureBorrow<Self>`.
        unsafe impl<P2, P1> PureToOwned for Subset<P2, Subset<P1, $Borrowed>>
        where
            P1: PredOnView<$Borrowed>,
            P2: PredOnView<Subset<P1, $Borrowed>>,
        {
        }
    };
}

impl_dst_subset_to_owned!(str => String; |src, target| {
    let raw = src.as_base();
    if Subset::as_base(target).capacity() >= raw.len() {
        // SAFETY: `target` has existing capacity `>= raw.len()`, so `clear()` + `push_str(raw)` overwrites the existing heap buffer in place
        // without touching the allocator or capacity-overflow paths, eliminating any unwind risk to the refinement invariant; the resulting view matches `src` byte-for-byte.
        let dst = unsafe { Subset::as_base_mut(target) };
        dst.clear();
        dst.push_str(raw);
    } else {
        *target = src.to_owned();
    }
});

impl_dst_subset_to_owned!(CStr => CString; |src, target| {
    // `CString` is backed by a fixed-length `Box<[u8]>` with no spare capacity; construct a new owned value and replace atomically for strong exception safety with zero `unsafe`.
    *target = src.to_owned();
});

#[cfg(feature = "std")]
impl_dst_subset_to_owned!(std::ffi::OsStr => std::ffi::OsString; |src, target| {
    let raw = src.as_base();
    if Subset::as_base(target).capacity() >= raw.as_encoded_bytes().len() {
        // SAFETY: `target` has existing capacity `>= raw.as_encoded_bytes().len()`, so `clear()` + `push(raw)` overwrites the existing buffer in place
        // without entering reallocation or panic unwind paths; the resulting view matches `src` byte-for-byte.
        let dst = unsafe { Subset::as_base_mut(target) };
        dst.clear();
        dst.push(raw);
    } else {
        *target = src.to_owned();
    }
});

#[cfg(feature = "std")]
impl_dst_subset_to_owned!(std::path::Path => std::path::PathBuf; |src, target| {
    let raw = src.as_base().as_os_str();
    if Subset::as_base(target).capacity() >= raw.as_encoded_bytes().len() {
        // SAFETY: `target` has existing capacity `>= raw.as_encoded_bytes().len()`, so clearing and pushing raw encoded bytes via `as_mut_os_string()`
        // never triggers reallocation or panic unwind; the resulting path matches `src` byte-for-byte.
        let dst = unsafe { Subset::as_base_mut(target) }.as_mut_os_string();
        dst.clear();
        dst.push(raw);
    } else {
        *target = src.to_owned();
    }
});

impl<P: PredOnView<[T]>, T: PureClone> ToOwned for Subset<P, [T]> {
    type Owned = Subset<P, Vec<T>>;

    #[inline]
    fn to_owned(&self) -> Self::Owned {
        self.to_owned_subset()
    }

    #[inline]
    fn clone_into(&self, target: &mut Self::Owned) {
        let raw = self.as_base();
        if Subset::as_base(target).capacity() >= raw.len() {
            // SAFETY: `target` has existing capacity `>= raw.len()`, and `T: PureClone` statically guarantees `clone`, `clone_from`, and `drop`
            // always terminate and never panic; in-place overwrite avoids reallocation and overflow paths with zero unwind risk to the refinement invariant.
            raw.clone_into(unsafe { Subset::as_base_mut(target) });
        } else {
            *target = self.to_owned();
        }
    }
}

// SAFETY: `T: PureClone` guarantees `[T]::to_owned` / `clone_into` always terminate, are side-effect-free, and preserve views identically, with `Subset<P, Vec<T>>: PureBorrow<Self>`.
unsafe impl<P: PredOnView<[T]>, T: PureClone> PureToOwned for Subset<P, [T]> {}

impl<P2, P1, T: PureClone> ToOwned for Subset<P2, Subset<P1, [T]>>
where
    P1: PredOnView<[T]>,
    P2: PredOnView<Subset<P1, [T]>>,
{
    type Owned = Subset<P2, Subset<P1, Vec<T>>>;

    #[inline]
    fn to_owned(&self) -> Self::Owned {
        self.to_owned_subset()
    }

    #[inline]
    fn clone_into(&self, target: &mut Self::Owned) {
        let raw = self.as_base();
        if Subset::as_base(target).capacity() >= raw.len() {
            // SAFETY: `target` has existing capacity `>= raw.len()`, and `T: PureClone` statically guarantees element-wise cloning and dropping existing elements never panic;
            // in-place overwrite avoids reallocation, leaving the target view identical to `self` so both refinement predicates `P1` and `P2` continue to hold.
            raw.clone_into(unsafe { Subset::as_base_mut(target) });
        } else {
            *target = self.to_owned();
        }
    }
}

// SAFETY: `T: PureClone` guarantees faithful copying with `Owned::View == Self::View` and `Owned: PureBorrow<Self>`.
unsafe impl<P2, P1, T: PureClone> PureToOwned for Subset<P2, Subset<P1, [T]>>
where
    P1: PredOnView<[T]>,
    P2: PredOnView<Subset<P1, [T]>>,
{
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Subset<P, Box<T>> {
    /// Zero-copy transpose: `Subset<P, Box<T>>` → `Box<Subset<P, T>>` (natively supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_box_subset(self) -> Box<Subset<P, T>> {
        // SAFETY: `Box<T>::View == T::View`, and `self` statically witnesses `P` on `T::View`.
        unsafe { Subset::from_box_unchecked(self.into_inner()) }
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Subset<P, Rc<T>> {
    /// Zero-copy transpose: `Subset<P, Rc<T>>` → `Rc<Subset<P, T>>` (natively supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_rc_subset(self) -> Rc<Subset<P, T>> {
        // SAFETY: `Rc<T>::View == T::View`, and `self` statically witnesses `P` on `T::View`.
        unsafe { Subset::from_rc_unchecked(self.into_inner()) }
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Subset<P, Arc<T>> {
    /// Zero-copy transpose: `Subset<P, Arc<T>>` → `Arc<Subset<P, T>>` (natively supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_arc_subset(self) -> Arc<Subset<P, T>> {
        // SAFETY: `Arc<T>::View == T::View`, and `self` statically witnesses `P` on `T::View`.
        unsafe { Subset::from_arc_unchecked(self.into_inner()) }
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> From<Box<Subset<P, T>>> for Subset<P, Box<T>> {
    #[inline]
    fn from(val: Box<Subset<P, T>>) -> Self {
        val.into_subset_box()
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> From<Subset<P, Box<T>>> for Box<Subset<P, T>> {
    #[inline]
    fn from(val: Subset<P, Box<T>>) -> Self {
        val.into_box_subset()
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> From<Rc<Subset<P, T>>> for Subset<P, Rc<T>> {
    #[inline]
    fn from(val: Rc<Subset<P, T>>) -> Self {
        val.into_subset_rc()
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> From<Subset<P, Rc<T>>> for Rc<Subset<P, T>> {
    #[inline]
    fn from(val: Subset<P, Rc<T>>) -> Self {
        val.into_rc_subset()
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> From<Arc<Subset<P, T>>> for Subset<P, Arc<T>> {
    #[inline]
    fn from(val: Arc<Subset<P, T>>) -> Self {
        val.into_subset_arc()
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> From<Subset<P, Arc<T>>> for Arc<Subset<P, T>> {
    #[inline]
    fn from(val: Subset<P, Arc<T>>) -> Self {
        val.into_arc_subset()
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView + HasBase> Subset<P, T> {
    /// Consumes all outer [`Subset`] wrappers at zero copy, converting `Box<Subset<P, T>>` to `Box<T::Base>` (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_base_box(self: Box<Self>) -> Box<T::Base> {
        <T as HasBase>::into_base_box(self.into_inner_box())
    }

    /// Consumes all outer [`Subset`] wrappers at zero copy, converting `Rc<Subset<P, T>>` to `Rc<T::Base>` (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_base_rc(self: Rc<Self>) -> Rc<T::Base> {
        <T as HasBase>::into_base_rc(self.into_inner_rc())
    }

    /// Consumes all outer [`Subset`] wrappers at zero copy, converting `Arc<Subset<P, T>>` to `Arc<T::Base>` (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub fn into_base_arc(self: Arc<Self>) -> Arc<T::Base> {
        <T as HasBase>::into_base_arc(self.into_inner_arc())
    }
}

impl<P: CheckPredOnView<T>, T: ?Sized + HasView> Subset<P, T> {
    /// Performs a single-pass short-circuiting zero-copy checked construction on `Box<T>` (natively supports `T: ?Sized` such as `Box<str>` and `Box<[u8]>`):
    /// returns `Box<Subset<P, T>>` on success, or [`CheckErr<Not<P>, Box<T>, Val>`] losslessly preserving the original `Box<T>` and exact counter-path on failure.
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, Box<T>, Val>`] carrying the full counter-proof and original `Box<T>` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_from_box(val: Box<T>) -> Result<Box<Self>, CheckErr<Not<P>, Box<T>, Val>> {
        match P::decide(val.view()) {
            // SAFETY: `P::decide` returning `Ok` guarantees `P` holds on `val.view()`, and `Box` owns its heap allocation exclusively.
            Ok(_) => Ok(unsafe { Self::from_box_unchecked(val) }),
            // SAFETY: `Box<T>::View == T::View`, and `P::decide` returning `Err(trace)` guarantees `Not<P>` holds on `val.view()`.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }

    /// Performs a single-pass short-circuiting zero-copy checked construction on `Rc<T>` (natively supports `T: ?Sized` such as `Rc<str>` and `Rc<[u8]>`):
    /// returns `Rc<Subset<P, T>>` on success (blocking external `Rc::get_mut` mutation for the pointer's lifetime),
    /// or [`CheckErr<Not<P>, Rc<T>, Val>`] losslessly preserving the original `Rc<T>` and exact counter-path on failure.
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, Rc<T>, Val>`] carrying the full counter-proof and original `Rc<T>` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_from_rc(val: Rc<T>) -> Result<Rc<Self>, CheckErr<Not<P>, Rc<T>, Val>> {
        match P::decide(val.view()) {
            // SAFETY: `P::decide` returning `Ok` guarantees `P` holds; while the `Rc` lives, no external `&mut T` can be obtained, and interior mutability is shielded by `HasView`.
            Ok(_) => Ok(unsafe { Self::from_rc_unchecked(val) }),
            // SAFETY: `Rc<T>::View == T::View`, and `P::decide` returning `Err(trace)` guarantees `Not<P>` holds on `val.view()`.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }

    /// Performs a single-pass short-circuiting zero-copy checked construction on `Arc<T>` (natively supports `T: ?Sized` such as `Arc<str>` and `Arc<[u8]>`):
    /// returns `Arc<Subset<P, T>>` on success, or [`CheckErr<Not<P>, Arc<T>, Val>`] losslessly preserving the original `Arc<T>` and exact counter-path on failure.
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, Arc<T>, Val>`] carrying the full counter-proof and original `Arc<T>` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_from_arc(val: Arc<T>) -> Result<Arc<Self>, CheckErr<Not<P>, Arc<T>, Val>> {
        match P::decide(val.view()) {
            // SAFETY: `P::decide` returning `Ok` guarantees `P` holds; while the `Arc` lives, no external `&mut T` can be obtained, and interior mutability is shielded by `HasView`.
            Ok(_) => Ok(unsafe { Self::from_arc_unchecked(val) }),
            // SAFETY: `Arc<T>::View == T::View`, and `P::decide` returning `Err(trace)` guarantees `Not<P>` holds on `val.view()`.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }

    /// Performs zero-copy lossless bidirectional exact proof construction on `Box<T>` (supports `T: ?Sized`):
    /// returns [`Proof<P, Box<T>, Val>`] on success (which can transpose at zero cost to `Box<Subset<P, T>>` via `into_subset().into_box_subset()`),
    /// or [`CheckErr<Not<P>, Box<T>, Val>`] on failure.
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, Box<T>, Val>`] carrying the full counter-proof and original `Box<T>` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_prove_box(
        val: Box<T>,
    ) -> Result<Proof<P, Box<T>, Val>, CheckErr<Not<P>, Box<T>, Val>> {
        match P::decide(val.view()) {
            // SAFETY: `Box<T>::View == T::View`, and `P::decide` produces the exact positive trace.
            Ok(trace) => Ok(unsafe { Proof::from_parts_unchecked(trace, val) }),
            // SAFETY: `Box<T>::View == T::View`, and `P::decide` produces the exact negative trace.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }

    /// Performs zero-copy lossless bidirectional exact proof construction on `Rc<T>` (supports `T: ?Sized`):
    /// returns [`Proof<P, Rc<T>, Val>`] on success (zero-copy transposable to `Rc<Subset<P, T>>`), or [`CheckErr<Not<P>, Rc<T>, Val>`] on failure.
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, Rc<T>, Val>`] carrying the full counter-proof and original `Rc<T>` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_prove_rc(val: Rc<T>) -> Result<Proof<P, Rc<T>, Val>, CheckErr<Not<P>, Rc<T>, Val>> {
        match P::decide(val.view()) {
            // SAFETY: `Rc<T>::View == T::View`, and `P::decide` produces the exact positive trace.
            Ok(trace) => Ok(unsafe { Proof::from_parts_unchecked(trace, val) }),
            // SAFETY: `Rc<T>::View == T::View`, and `P::decide` produces the exact negative trace.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }

    /// Performs zero-copy lossless bidirectional exact proof construction on `Arc<T>` (supports `T: ?Sized`):
    /// returns [`Proof<P, Arc<T>, Val>`] on success (zero-copy transposable to `Arc<Subset<P, T>>`), or [`CheckErr<Not<P>, Arc<T>, Val>`] on failure.
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, Arc<T>, Val>`] carrying the full counter-proof and original `Arc<T>` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_prove_arc(
        val: Arc<T>,
    ) -> Result<Proof<P, Arc<T>, Val>, CheckErr<Not<P>, Arc<T>, Val>> {
        match P::decide(val.view()) {
            // SAFETY: `Arc<T>::View == T::View`, and `P::decide` produces the exact positive trace.
            Ok(trace) => Ok(unsafe { Proof::from_parts_unchecked(trace, val) }),
            // SAFETY: `Arc<T>::View == T::View`, and `P::decide` produces the exact negative trace.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::boxed::Box;
    use alloc::rc::Rc;
    use alloc::sync::Arc;
    use alloc::vec;

    use crate::func::cmp::Gt0;
    use crate::func::int::IsEven;
    use crate::func::len::IsNonEmpty;
    use crate::subset::Subset;

    #[test]
    fn box_rc_arc_zero_copy_checked_construction_and_peeling_work_for_dst_and_nested() {
        // 1. Zero-copy conversion `Box<str>` -> `Box<Subset<IsNonEmpty, str>>` and back (verify identical raw pointer address).
        let raw_box: Box<str> = Box::from("fy-box");
        let orig_ptr = raw_box.as_ptr();
        let sub_box: Box<Subset<IsNonEmpty, str>> =
            Subset::try_from_box(raw_box).expect("non-empty Box<str>");
        assert_eq!(sub_box.as_base().as_ptr(), orig_ptr);
        assert_eq!(sub_box.as_view().as_base(), "fy-box");
        let back_box: Box<str> = sub_box.into_inner_box();
        assert_eq!(back_box.as_ptr(), orig_ptr);

        // On failure, returns the original `Box<str>` intact with zero reallocation.
        let empty_box: Box<str> = Box::from("");
        let empty_ptr = empty_box.as_ptr();
        let err_box = Subset::<IsNonEmpty, str>::try_from_box(empty_box).expect_err("empty");
        let recovered_box: Box<str> = err_box.into_inner();
        assert_eq!(recovered_box.as_ptr(), empty_ptr);

        // 2. Multi-layer nested `Box<Subset<IsEven, Subset<Gt0, i32>>>` and `into_base_box`.
        let b0: Box<i32> = Box::new(12);
        let b1: Box<Subset<Gt0, i32>> = Subset::try_from_box(b0).expect("12 > 0");
        let b2: Box<Subset<IsEven, Subset<Gt0, i32>>> = Subset::try_from_box(b1).expect("even");
        assert_eq!(*b2.as_base(), 12);
        assert_eq!(*b2.into_base_box(), 12);

        // 3. Zero-copy conversion `Rc<[u8]>` -> `Rc<Subset<IsNonEmpty, [u8]>>` (address and strong count preserved).
        {
            let raw_rc: Rc<[u8]> = Rc::from(vec![1_u8, 2, 3]);
            let rc_ptr = raw_rc.as_ptr();
            let outside_rc = Rc::clone(&raw_rc);
            let sub_rc: Rc<Subset<IsNonEmpty, [u8]>> =
                Subset::try_from_rc(raw_rc).expect("non-empty Rc<[u8]>");
            assert_eq!(sub_rc.as_base().as_ptr(), rc_ptr);
            assert_eq!(Rc::strong_count(&sub_rc), 2);
            assert_eq!(outside_rc.as_ptr(), rc_ptr);
            let back_rc: Rc<[u8]> = sub_rc.into_base_rc();
            assert_eq!(back_rc.as_ptr(), rc_ptr);
            assert_eq!(Rc::strong_count(&back_rc), 2);

            let empty_rc: Rc<str> = Rc::from("");
            let err_rc = Subset::<IsNonEmpty, str>::try_from_rc(empty_rc).expect_err("empty");
            assert_eq!(&*err_rc.into_inner(), "");
        }

        // 4. Zero-copy conversion `Arc<str>` -> `Arc<Subset<IsNonEmpty, str>>` and error recovery.
        {
            let raw_arc: Arc<str> = Arc::from("fy-arc");
            let arc_ptr = raw_arc.as_ptr();
            let sub_arc: Arc<Subset<IsNonEmpty, str>> =
                Subset::try_from_arc(raw_arc).expect("non-empty Arc<str>");
            assert_eq!(sub_arc.as_base().as_ptr(), arc_ptr);
            let back_arc: Arc<str> = sub_arc.into_base_arc();
            assert_eq!(back_arc.as_ptr(), arc_ptr);

            let empty_arc: Arc<[u8]> = Arc::from([]);
            let err_arc = Subset::<IsNonEmpty, [u8]>::try_from_arc(empty_arc).expect_err("empty");
            assert!(err_arc.into_inner().is_empty());
        }
    }

    #[test]
    fn zero_copy_transpose_weak_rc_nested_dst_and_drop_counts_work_under_miri() {
        use core::cell::Cell;

        use crate::func::cmp::GtConst;
        use crate::func::constant::{Const, Usize};
        use crate::func::len::Len;
        use crate::func::logic::OrFork;
        use crate::func::wire::single::{ByRef, Then};
        use crate::pure::ty::IsBase;
        use crate::pure::view::HasView;
        use crate::subset::exact::OrBranch;

        type LenGt2 = Then<Len, ByRef<GtConst<Const<Usize<2>>>>>;
        type OrRule = OrFork<Gt0, IsEven>;

        #[derive(Debug)]
        struct Tracked<'a> {
            val: i32,
            drops: &'a Cell<usize>,
        }
        impl Drop for Tracked<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get().saturating_add(1));
            }
        }
        impl IsBase for Tracked<'_> {}
        // SAFETY: Exposes only the immutable scalar `val` view, shielding the external test drop counter.
        unsafe impl HasView for Tracked<'_> {
            type View = i32;
            fn view(&self) -> &i32 {
                &self.val
            }
        }

        // 1. Zero-copy bidirectional transpose `Subset<P, Box/Rc/Arc<str>> <-> Box/Rc/Arc<Subset<P, str>>` and `try_prove_*`.
        let b: Box<str> = Box::from("hello");
        let b_ptr = b.as_ptr();
        let sb: Subset<IsNonEmpty, Box<str>> = Subset::try_prove_box(b).expect("ok").into_subset();
        let bs: Box<Subset<IsNonEmpty, str>> = sb.into();
        assert_eq!(bs.as_base().as_ptr(), b_ptr);
        let sb2: Subset<IsNonEmpty, Box<str>> = bs.into();
        assert_eq!(sb2.as_inner().as_ptr(), b_ptr);

        // Branch splitting + transposing with `try_prove_rc` / `try_prove_arc`.
        let r_proof = Subset::<OrRule, i32>::try_prove_rc(Rc::new(-4_i32)).expect("-4 is even");
        match r_proof.into_branch() {
            OrBranch::Second(le0_even) => {
                let rc_sub: Rc<Subset<_, i32>> = le0_even.into_subset().into_rc_subset();
                assert_eq!(*rc_sub.as_base(), -4);
                let back_sub: Subset<_, Rc<i32>> = rc_sub.into_subset_rc();
                assert_eq!(**back_sub.as_inner(), -4);
            }
            OrBranch::First(_) => panic!("expected Second"),
        }

        let a_proof = Subset::<OrRule, i32>::try_prove_arc(Arc::new(7_i32)).expect("7 > 0");
        match a_proof.into_branch() {
            OrBranch::First(gt0) => {
                let arc_sub: Arc<Subset<Gt0, i32>> = gt0.into_subset().into_arc_subset();
                assert_eq!(*arc_sub.as_base(), 7);
                let back_sub: Subset<Gt0, Arc<i32>> = arc_sub.into_subset_arc();
                assert_eq!(**back_sub.as_inner(), 7);
            }
            OrBranch::Second(_) => panic!("expected First"),
        }

        // 2. Control block and weak count stay intact when `Rc` + `Weak` coexist (key Miri check).
        let raw_rc: Rc<str> = Rc::from("weak-test");
        let weak = Rc::downgrade(&raw_rc);
        let sub_rc: Rc<Subset<IsNonEmpty, str>> = Subset::try_from_rc(raw_rc).expect("non-empty");
        assert_eq!(Rc::weak_count(&sub_rc), 1);
        let upgraded = weak.upgrade().expect("still alive");
        assert_eq!(&*upgraded, "weak-test");
        assert_eq!(Rc::strong_count(&sub_rc), 2);
        drop(upgraded);
        let raw_back = sub_rc.into_base_rc();
        assert_eq!(Rc::weak_count(&raw_back), 1);
        drop(raw_back);
        assert!(weak.upgrade().is_none());

        // 3. Multi-layer nested DST `into_base_{box,rc,arc}`.
        let d_box: Box<Subset<IsNonEmpty, str>> =
            Subset::try_from_box(Box::<str>::from("abcd")).expect("ne");
        let d_box2: Box<Subset<LenGt2, Subset<IsNonEmpty, str>>> =
            Subset::try_from_box(d_box).expect("len > 2");
        assert_eq!(&*d_box2.into_base_box(), "abcd");

        let nested_rc: Rc<Subset<IsNonEmpty, str>> =
            Subset::try_from_rc(Rc::<str>::from("efgh")).expect("ne");
        let nested_rc2: Rc<Subset<LenGt2, Subset<IsNonEmpty, str>>> =
            Subset::try_from_rc(nested_rc).expect("len > 2");
        assert_eq!(&*nested_rc2.into_base_rc(), "efgh");

        let atomic_rc: Arc<Subset<IsNonEmpty, str>> =
            Subset::try_from_arc(Arc::<str>::from("ijkl")).expect("ne");
        let atomic_rc2: Arc<Subset<LenGt2, Subset<IsNonEmpty, str>>> =
            Subset::try_from_arc(atomic_rc).expect("len > 2");
        assert_eq!(&*atomic_rc2.into_base_arc(), "ijkl");

        // 4. `Tracked` drop count is strictly 1 (no double drop, no leak).
        let drops = Cell::new(0_usize);
        {
            let tb = Box::new(Tracked {
                val: 5,
                drops: &drops,
            });
            let sub_tb = Subset::<Gt0, Tracked<'_>>::try_from_box(tb).expect("> 0");
            let transposed: Subset<Gt0, Box<Tracked<'_>>> = sub_tb.into();
            let back: Box<Subset<Gt0, Tracked<'_>>> = transposed.into();
            assert_eq!(back.as_inner().val, 5);
        }
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn dst_subset_to_owned_clone_into_to_owned_subset_and_cow_work() {
        use alloc::borrow::{Cow, ToOwned};
        use alloc::ffi::CString;
        use alloc::string::String;
        use alloc::vec::Vec;
        use core::ffi::CStr;

        use crate::func::logic::True;
        use crate::func::wire::single::Always;
        use crate::pure::ty::{PureClone, PureDrop};
        use crate::pure::view::HasView;

        #[derive(Debug, Clone, PartialEq)]
        struct Point(f64, u32);
        // SAFETY: Contains only scalar fields with no drop side effects.
        unsafe impl PureDrop for Point {}
        // SAFETY: Derived `Clone` copies scalar fields by value.
        unsafe impl PureClone for Point {}

        type P2 = Always<True>;

        // 1. Single- and two-layer zero-recheck `to_owned` / `clone_into` (buffer reuse) / `Cow` on `Subset<P, str>`.
        let s1: &Subset<IsNonEmpty, str> = Subset::try_from_ref("alpha").expect("non-empty");
        let mut owned1: Subset<IsNonEmpty, String> = s1.to_owned();
        assert_eq!(owned1.as_base(), "alpha");
        let s1_short: &Subset<IsNonEmpty, str> = Subset::try_from_ref("hi").expect("non-empty");
        let cap_before = owned1.as_base().capacity();
        s1_short.clone_into(&mut owned1);
        assert_eq!(owned1.as_base(), "hi");
        assert_eq!(owned1.as_base().capacity(), cap_before);
        // Growing from a shorter string to a longer string takes the strongly exception-safe reallocation branch.
        let s1_long: &Subset<IsNonEmpty, str> =
            Subset::try_from_ref("a-much-longer-refined-string-payload").expect("non-empty");
        s1_long.clone_into(&mut owned1);
        assert_eq!(owned1.as_base(), "a-much-longer-refined-string-payload");

        let cow_str: Cow<'_, Subset<IsNonEmpty, str>> = Cow::Borrowed(s1);
        assert_eq!(cow_str.view().as_base(), "alpha");
        let cow_owned = cow_str.into_owned();
        assert_eq!(cow_owned.as_base(), "alpha");

        let s2: &Subset<P2, Subset<IsNonEmpty, str>> = Subset::try_from_ref(s1).expect("p2");
        let mut owned2: Subset<P2, Subset<IsNonEmpty, String>> = s2.to_owned();
        assert_eq!(owned2.as_base(), "alpha");
        let s2_short: &Subset<P2, Subset<IsNonEmpty, str>> =
            Subset::try_from_ref(s1_short).expect("p2");
        s2_short.clone_into(&mut owned2);
        assert_eq!(owned2.as_base(), "hi");
        let s2_long: &Subset<P2, Subset<IsNonEmpty, str>> =
            Subset::try_from_ref(s1_long).expect("p2");
        s2_long.clone_into(&mut owned2);
        assert_eq!(owned2.as_base(), "a-much-longer-refined-string-payload");
        let cow_s2: Cow<'_, Subset<P2, Subset<IsNonEmpty, str>>> = Cow::Owned(owned2);
        assert_eq!(
            cow_s2.clone().view().as_base(),
            "a-much-longer-refined-string-payload"
        );

        // 2. Single- and two-layer `ToOwned` + `clone_into` + `to_owned_subset` on `CStr`.
        let c1: &Subset<IsNonEmpty, CStr> = Subset::try_from_ref(c"hello").expect("non-empty");
        let mut c_owned: Subset<IsNonEmpty, CString> = c1.to_owned();
        assert_eq!(c_owned.as_base().as_c_str(), c"hello");
        let c1_b: &Subset<IsNonEmpty, CStr> = Subset::try_from_ref(c"ok").expect("non-empty");
        c1_b.clone_into(&mut c_owned);
        assert_eq!(c_owned.as_base().as_c_str(), c"ok");

        let c2: &Subset<P2, Subset<IsNonEmpty, CStr>> = Subset::try_from_ref(c1).expect("p2");
        let mut nested_c_owned: Subset<P2, Subset<IsNonEmpty, CString>> = c2.to_owned_subset();
        assert_eq!(nested_c_owned.as_base().as_c_str(), c"hello");
        let c2_b: &Subset<P2, Subset<IsNonEmpty, CStr>> = Subset::try_from_ref(c1_b).expect("p2");
        c2_b.clone_into(&mut nested_c_owned);
        assert_eq!(nested_c_owned.as_base().as_c_str(), c"ok");

        // 3. Single- and two-layer zero-recheck `ToOwned` / `clone_into` / `Cow` on `[Point]` slices whose elements lack `PureEq` and `HasView`.
        let pts_a = [Point(1.0, 10), Point(2.0, 20), Point(3.0, 30)];
        let pts_b = [Point(9.0, 99)];
        let p_slice_a: &Subset<IsNonEmpty, [Point]> =
            Subset::try_from_ref(&pts_a[..]).expect("non-empty");
        let p_slice_b: &Subset<IsNonEmpty, [Point]> =
            Subset::try_from_ref(&pts_b[..]).expect("non-empty");
        let mut p_vec: Subset<IsNonEmpty, Vec<Point>> = p_slice_a.to_owned();
        let vec_cap = p_vec.as_base().capacity();
        p_slice_b.clone_into(&mut p_vec);
        assert_eq!(p_vec.as_base(), &pts_b[..]);
        assert_eq!(p_vec.as_base().capacity(), vec_cap);
        // Growing from a shorter vector to a longer vector takes the strongly exception-safe reallocation branch.
        let pts_long = [
            Point(1.0, 1),
            Point(2.0, 2),
            Point(3.0, 3),
            Point(4.0, 4),
            Point(5.0, 5),
        ];
        let p_slice_long: &Subset<IsNonEmpty, [Point]> =
            Subset::try_from_ref(&pts_long[..]).expect("non-empty");
        p_slice_long.clone_into(&mut p_vec);
        assert_eq!(p_vec.as_base(), &pts_long[..]);

        let cow_pts: Cow<'_, Subset<IsNonEmpty, [Point]>> = Cow::Borrowed(p_slice_a);
        assert_eq!(cow_pts.clone().into_owned().as_base(), &pts_a[..]);

        let nested_pts_a: &Subset<P2, Subset<IsNonEmpty, [Point]>> =
            Subset::try_from_ref(p_slice_a).expect("p2");
        let nested_pts_b: &Subset<P2, Subset<IsNonEmpty, [Point]>> =
            Subset::try_from_ref(p_slice_b).expect("p2");
        let nested_pts_long: &Subset<P2, Subset<IsNonEmpty, [Point]>> =
            Subset::try_from_ref(p_slice_long).expect("p2");
        let mut nested_pts_vec: Subset<P2, Subset<IsNonEmpty, Vec<Point>>> =
            nested_pts_a.to_owned();
        nested_pts_b.clone_into(&mut nested_pts_vec);
        assert_eq!(nested_pts_vec.as_base(), &pts_b[..]);
        nested_pts_long.clone_into(&mut nested_pts_vec);
        assert_eq!(nested_pts_vec.as_base(), &pts_long[..]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn std_dst_subset_osstr_and_path_to_owned_and_clone_into_work() {
        use alloc::borrow::{Cow, ToOwned};
        use std::ffi::{OsStr, OsString};
        use std::path::{Path, PathBuf};

        use crate::func::logic::True;
        use crate::func::wire::single::Always;

        type P2 = Always<True>;

        let os1: &Subset<IsNonEmpty, OsStr> =
            Subset::try_from_ref(OsStr::new("os-val")).expect("non-empty");
        let mut os_owned: Subset<IsNonEmpty, OsString> = os1.to_owned();
        let os1_b: &Subset<IsNonEmpty, OsStr> =
            Subset::try_from_ref(OsStr::new("x")).expect("non-empty");
        os1_b.clone_into(&mut os_owned);
        assert_eq!(os_owned.as_base(), OsStr::new("x"));
        let os1_long: &Subset<IsNonEmpty, OsStr> =
            Subset::try_from_ref(OsStr::new("much-longer-os-string-for-realloc"))
                .expect("non-empty");
        os1_long.clone_into(&mut os_owned);
        assert_eq!(
            os_owned.as_base(),
            OsStr::new("much-longer-os-string-for-realloc")
        );
        let cow_os: Cow<'_, Subset<IsNonEmpty, OsStr>> = Cow::Borrowed(os1);
        assert_eq!(cow_os.clone().into_owned().as_base(), OsStr::new("os-val"));

        let os2: &Subset<P2, Subset<IsNonEmpty, OsStr>> = Subset::try_from_ref(os1).expect("p2");
        let mut nested_os_owned: Subset<P2, Subset<IsNonEmpty, OsString>> = os2.to_owned();
        let os2_long: &Subset<P2, Subset<IsNonEmpty, OsStr>> =
            Subset::try_from_ref(os1_long).expect("p2");
        os2_long.clone_into(&mut nested_os_owned);
        assert_eq!(
            nested_os_owned.as_base(),
            OsStr::new("much-longer-os-string-for-realloc")
        );

        let path1: &Subset<P2, Path> = Subset::try_from_ref(Path::new("/a/b/c")).expect("p2");
        let mut path_owned: Subset<P2, PathBuf> = path1.to_owned();
        let path1_b: &Subset<P2, Path> = Subset::try_from_ref(Path::new("/x")).expect("p2");
        path1_b.clone_into(&mut path_owned);
        assert_eq!(path_owned.as_base(), Path::new("/x"));
        let path1_long: &Subset<P2, Path> =
            Subset::try_from_ref(Path::new("/very/long/path/requiring/reallocation")).expect("p2");
        path1_long.clone_into(&mut path_owned);
        assert_eq!(
            path_owned.as_base(),
            Path::new("/very/long/path/requiring/reallocation")
        );
        let cow_path: Cow<'_, Subset<P2, Path>> = Cow::Borrowed(path1);
        assert_eq!(cow_path.clone().into_owned().as_base(), Path::new("/a/b/c"));

        let path2: &Subset<P2, Subset<P2, Path>> = Subset::try_from_ref(path1).expect("p2");
        let mut path2_owned: Subset<P2, Subset<P2, PathBuf>> = path2.to_owned();
        let path2_b: &Subset<P2, Subset<P2, Path>> = Subset::try_from_ref(path1_b).expect("p2");
        path2_b.clone_into(&mut path2_owned);
        assert_eq!(path2_owned.as_base(), Path::new("/x"));
        let path2_long: &Subset<P2, Subset<P2, Path>> =
            Subset::try_from_ref(path1_long).expect("p2");
        path2_long.clone_into(&mut path2_owned);
        assert_eq!(
            path2_owned.as_base(),
            Path::new("/very/long/path/requiring/reallocation")
        );
    }
}
