//! Zero-copy unwrapping and unchecked construction for element-refined slices, fixed-size arrays, and `alloc` containers,
//! plus bidirectional zero-copy isomorphisms between universal quantifiers ([`AllElems<P>`] / [`AllBytes<P>`]) and element-level containers.
//!
//! Because [`Subset<P, T>`] is strictly `#[repr(transparent)]` with no custom `Drop`,
//! `[Subset<P, T>]` and `[T]`, `[Subset<P, T>; N]` and `[T; N]` (as well as `[T::Base]` / `[T::Base; N]` after stripping all outer refinement layers)
//! share identical size, alignment, element stride, heap allocation layout, and drop semantics:
//!
//! - **Read-only & consuming unwrapping (100% safe, zero copy / zero reallocation)**:
//!   - Slices & fixed-size arrays: `Subset::slice_as_inner` / `slice_as_base`, `Subset::array_as_inner` / `array_as_base` /
//!     `array_into_inner` / `array_into_base` (all `const fn`);
//!   - `alloc` containers: `Subset::vec_into_inner` / `vec_into_base`,
//!     `Subset::{boxed,rc,arc}_slice_into_inner` / `{boxed,rc,arc}_slice_into_base`.
//! - **Mutable unwrapping & unchecked constructors (explicit `unsafe` boundary)**:
//!   - `Subset::slice_as_inner_mut` / `slice_as_base_mut`, `Subset::array_as_inner_mut` / `array_as_base_mut`;
//!   - `Subset::from_slice_{ref,mut}_unchecked`, `Subset::from_array{,_ref,_mut}_unchecked`,
//!     `Subset::from_{vec,boxed_slice,rc_slice,arc_slice}_unchecked`.
//! - **Universal quantifier bidirectional zero-copy isomorphisms (100% safe)**:
//!   - `Subset<AllElems<P>, [T] / [T; N] / Vec<T> / Box<[T]> / Rc<[T]> / Arc<[T]>>` ↔
//!     `[Subset<P, T>] / [Subset<P, T>; N] / Vec<Subset<P, T>> / Box<[Subset<P, T>]> / Rc<[Subset<P, T>]> / Arc<[Subset<P, T>]>` ;
//!   - `Subset<AllBytes<P>, [u8] / [u8; N] / Vec<u8> / Box<[u8]> / Rc<[u8]> / Arc<[u8]>>` ↔ corresponding `Subset<P, u8>` containers;
//!   - `Subset<AllBytes<P>, str / String / CStr / CString>` expose read-only / consuming byte extraction only, strictly preserving UTF-8 and interior-NUL invariants.

#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::ffi::CString;
#[cfg(feature = "alloc")]
use alloc::rc::Rc;
#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "alloc")]
use alloc::sync::Arc;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::ffi::CStr;
use core::mem::ManuallyDrop;

use crate::func::iter::{AllBytes, AllElems};
use crate::func::subset::{IntoBase, IntoInner};
use crate::pure::pred::PredOnView;
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;

use super::Subset;
use super::cast::{Cast, UnwrapByteArray, UnwrapElemArray, WrapByteArray, WrapElemArray};
#[cfg(feature = "alloc")]
use super::cast::{UnwrapByteSlice, UnwrapElemSlice, WrapByteSlice, WrapElemSlice};

// ============================================================================
// 1. Element-refined slices & fixed-size arrays: zero-copy unwrapping and unchecked construction (`no_std`)
// ============================================================================

impl<P: PredOnView<T>, T: HasView> Subset<P, T> {
    /// Strips the outermost refinement wrapper from `&[Subset<P, T>]` to `&[T]` at zero cost.
    ///
    /// The mutable counterpart [`Self::slice_as_inner_mut`] is `unsafe`, statically preventing writes through
    /// `&mut [T]` that would violate element promises:
    ///
    /// ```compile_fail,E0133
    /// use fy_refine_core::func::cmp::Gt0;
    /// use fy_refine_core::subset::Subset;
    ///
    /// fn reject_safe_mut_strip(s: &mut [Subset<Gt0, i32>]) -> &mut [i32] {
    ///     Subset::slice_as_inner_mut(s)
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub const fn slice_as_inner(slice: &[Self]) -> &[T] {
        Cast::<IntoInner>::slice(slice)
    }

    /// Strips all outer [`Subset`] layers in one step from `&[Subset<P, T>]` to `&[T::Base]` at zero cost.
    #[must_use]
    #[inline]
    pub const fn slice_as_base(slice: &[Self]) -> &[T::Base]
    where
        T: HasBase,
        T::Base: Sized,
    {
        Cast::<IntoBase>::slice(slice)
    }

    /// Strips the outermost refinement wrapper from `&mut [Subset<P, T>]` to `&mut [T]`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that before the returned `&mut [T]` borrow ends (**including on unwinding paths**),
    /// every element's pure observation view still satisfies the current predicate `P`.
    #[must_use]
    #[inline]
    pub const unsafe fn slice_as_inner_mut(slice: &mut [Self]) -> &mut [T] {
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]` with the same layout as `T`; the caller upholds `P` on every element.
        unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T>(), slice.len()) }
    }

    /// Strips all outer [`Subset`] layers in one step from `&mut [Subset<P, T>]` to `&mut [T::Base]`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that before the returned `&mut [T::Base]` borrow ends (**including on unwinding paths**),
    /// every element still satisfies **all outer [`Subset`] refinement predicates**.
    #[must_use]
    #[inline]
    pub const unsafe fn slice_as_base_mut(slice: &mut [Self]) -> &mut [T::Base]
    where
        T: HasBase,
        T::Base: Sized,
    {
        // SAFETY: Sealed `HasBase` ensures identical layout between `Self` and `T::Base`; the caller upholds all outer predicates.
        unsafe {
            core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T::Base>(), slice.len())
        }
    }

    /// Reinterprets `&[T]` as `&[Subset<P, T>]` at zero cost without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that for every element `elem` in `slice`, `P::call(elem.view()) == true` holds for
    /// the entire duration of the returned borrow.
    ///
    /// Calling this without an `unsafe` block is rejected at compile time:
    ///
    /// ```compile_fail,E0133
    /// use fy_refine_core::func::cmp::Gt0;
    /// use fy_refine_core::subset::Subset;
    ///
    /// fn reject_safe_slice_cast(raw: &[i32]) -> &[Subset<Gt0, i32>] {
    ///     Subset::from_slice_ref_unchecked(raw)
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub const unsafe fn from_slice_ref_unchecked(slice: &[T]) -> &[Self] {
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]` with layout identical to `T`; the caller guarantees `P` for every element.
        unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<Self>(), slice.len()) }
    }

    /// Reinterprets `&mut [T]` as `&mut [Subset<P, T>]` at zero cost without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that for every element `elem` in `slice`, `P::call(elem.view()) == true` holds for
    /// the duration of the returned exclusive borrow.
    #[must_use]
    #[inline]
    pub const unsafe fn from_slice_mut_unchecked(slice: &mut [T]) -> &mut [Self] {
        // SAFETY: `Subset<P, T>` is `#[repr(transparent)]` with layout identical to `T`; the caller guarantees `P` for every element.
        unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<Self>(), slice.len()) }
    }

    /// Strips the outermost refinement wrapper from `&[Subset<P, T>; N]` to `&[T; N]` at zero cost.
    #[must_use]
    #[inline]
    pub const fn array_as_inner<const N: usize>(arr: &[Self; N]) -> &[T; N] {
        Cast::<IntoInner>::array_ref(arr)
    }

    /// Strips all outer [`Subset`] layers in one step from `&[Subset<P, T>; N]` to `&[T::Base; N]` at zero cost.
    #[must_use]
    #[inline]
    pub const fn array_as_base<const N: usize>(arr: &[Self; N]) -> &[T::Base; N]
    where
        T: HasBase,
        T::Base: Sized,
    {
        Cast::<IntoBase>::array_ref(arr)
    }

    /// Consumes `[Subset<P, T>; N]` and strips the outermost refinement wrapper to `[T; N]` at zero cost.
    #[must_use]
    #[inline]
    pub const fn array_into_inner<const N: usize>(arr: [Self; N]) -> [T; N] {
        Cast::<IntoInner>::array(arr)
    }

    /// Consumes `[Subset<P, T>; N]` and strips all outer [`Subset`] layers in one step to `[T::Base; N]` at zero cost.
    #[must_use]
    #[inline]
    pub const fn array_into_base<const N: usize>(arr: [Self; N]) -> [T::Base; N]
    where
        T: HasBase,
        T::Base: Sized,
    {
        Cast::<IntoBase>::array(arr)
    }

    /// Strips the outermost refinement wrapper from `&mut [Subset<P, T>; N]` to `&mut [T; N]`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that before the returned `&mut [T; N]` borrow ends (**including on unwinding paths**),
    /// every element's pure observation view still satisfies the current predicate `P`.
    #[must_use]
    #[inline]
    pub const unsafe fn array_as_inner_mut<const N: usize>(arr: &mut [Self; N]) -> &mut [T; N] {
        // SAFETY: `[Self; N]` and `[T; N]` share identical layout; the caller upholds `P` on every element.
        unsafe { &mut *core::ptr::from_mut(arr).cast::<[T; N]>() }
    }

    /// Strips all outer [`Subset`] layers in one step from `&mut [Subset<P, T>; N]` to `&mut [T::Base; N]`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that before the returned `&mut [T::Base; N]` borrow ends (**including on unwinding paths**),
    /// every element still satisfies **all outer [`Subset`] refinement predicates**.
    #[must_use]
    #[inline]
    pub const unsafe fn array_as_base_mut<const N: usize>(arr: &mut [Self; N]) -> &mut [T::Base; N]
    where
        T: HasBase,
        T::Base: Sized,
    {
        // SAFETY: Sealed `HasBase` ensures identical layout between `[Self; N]` and `[T::Base; N]`; the caller upholds all outer predicates.
        unsafe { &mut *core::ptr::from_mut(arr).cast::<[T::Base; N]>() }
    }

    /// Converts `[T; N]` to `[Subset<P, T>; N]` by value without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(elem.view()) == true` holds for every element `elem` in `arr`.
    #[must_use]
    #[inline]
    pub const unsafe fn from_array_unchecked<const N: usize>(arr: [T; N]) -> [Self; N] {
        let arr = ManuallyDrop::new(arr);
        // SAFETY: `[T; N]` and `[Self; N]` share identical layout; `ManuallyDrop` prevents double drop and `ptr::read` moves ownership.
        unsafe { core::ptr::read((&raw const arr).cast::<[Self; N]>()) }
    }

    /// Reinterprets `&[T; N]` as `&[Subset<P, T>; N]` at zero cost without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(elem.view()) == true` holds for every element `elem` in `arr` for the
    /// duration of the returned borrow.
    #[must_use]
    #[inline]
    pub const unsafe fn from_array_ref_unchecked<const N: usize>(arr: &[T; N]) -> &[Self; N] {
        // SAFETY: `[T; N]` and `[Self; N]` share identical layout; the caller guarantees `P` for every element.
        unsafe { &*core::ptr::from_ref(arr).cast::<[Self; N]>() }
    }

    /// Reinterprets `&mut [T; N]` as `&mut [Subset<P, T>; N]` at zero cost without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(elem.view()) == true` holds for every element `elem` in `arr` for the
    /// duration of the returned exclusive borrow.
    #[must_use]
    #[inline]
    pub const unsafe fn from_array_mut_unchecked<const N: usize>(
        arr: &mut [T; N],
    ) -> &mut [Self; N] {
        // SAFETY: `[T; N]` and `[Self; N]` share identical layout; the caller guarantees `P` for every element.
        unsafe { &mut *core::ptr::from_mut(arr).cast::<[Self; N]>() }
    }
}

// ============================================================================
// 2. `alloc` element-level containers: zero-reallocation unwrapping and unchecked construction
// ============================================================================

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> Subset<P, T> {
    /// Consumes `Vec<Subset<P, T>>` and strips the outermost refinement wrapper to `Vec<T>` with zero reallocation.
    #[must_use]
    #[inline]
    pub fn vec_into_inner(vec: Vec<Self>) -> Vec<T> {
        Cast::<IntoInner>::vec(vec)
    }

    /// Consumes `Vec<Subset<P, T>>` and strips all outer [`Subset`] layers in one step to `Vec<T::Base>` with zero reallocation.
    #[must_use]
    #[inline]
    pub fn vec_into_base(vec: Vec<Self>) -> Vec<T::Base>
    where
        T: HasBase,
        T::Base: Sized,
    {
        Cast::<IntoBase>::vec(vec)
    }

    /// Converts `Vec<T>` to `Vec<Subset<P, T>>` with zero reallocation and without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(elem.view()) == true` holds for every element `elem` in `vec`.
    #[must_use]
    #[inline]
    pub unsafe fn from_vec_unchecked(vec: Vec<T>) -> Vec<Self> {
        let mut vec = ManuallyDrop::new(vec);
        let len = vec.len();
        let cap = vec.capacity();
        let ptr = vec.as_mut_ptr().cast::<Self>();
        // SAFETY: `Self` and `T` share layout, alignment, and drop semantics; reading `len`/`cap` before `as_mut_ptr()` preserves provenance, and `ManuallyDrop` prevents double free.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }

    /// Consumes `Box<[Subset<P, T>]>` and strips the outermost refinement wrapper to `Box<[T]>` with zero reallocation.
    #[must_use]
    #[inline]
    pub fn boxed_slice_into_inner(slice: Box<[Self]>) -> Box<[T]> {
        Cast::<IntoInner>::boxed_slice(slice)
    }

    /// Consumes `Box<[Subset<P, T>]>` and strips all outer [`Subset`] layers in one step to `Box<[T::Base]>` with zero reallocation.
    #[must_use]
    #[inline]
    pub fn boxed_slice_into_base(slice: Box<[Self]>) -> Box<[T::Base]>
    where
        T: HasBase,
        T::Base: Sized,
    {
        Cast::<IntoBase>::boxed_slice(slice)
    }

    /// Converts `Box<[T]>` to `Box<[Subset<P, T>]>` with zero reallocation and without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(elem.view()) == true` holds for every element `elem` in `slice`.
    #[must_use]
    #[inline]
    pub unsafe fn from_boxed_slice_unchecked(slice: Box<[T]>) -> Box<[Self]> {
        let raw: *mut [T] = Box::into_raw(slice);
        // SAFETY: `[T]` and `[Self]` share layout and slice length metadata; the caller guarantees `P` for every element.
        unsafe { Box::from_raw(raw as *mut [Self]) }
    }

    /// Consumes `Rc<[Subset<P, T>]>` and strips the outermost refinement wrapper to `Rc<[T]>` with zero reallocation (preserving reference counts).
    #[must_use]
    #[inline]
    pub fn rc_slice_into_inner(slice: Rc<[Self]>) -> Rc<[T]> {
        Cast::<IntoInner>::rc_slice(slice)
    }

    /// Consumes `Rc<[Subset<P, T>]>` and strips all outer [`Subset`] layers in one step to `Rc<[T::Base]>` with zero reallocation.
    #[must_use]
    #[inline]
    pub fn rc_slice_into_base(slice: Rc<[Self]>) -> Rc<[T::Base]>
    where
        T: HasBase,
        T::Base: Sized,
    {
        Cast::<IntoBase>::rc_slice(slice)
    }

    /// Converts `Rc<[T]>` to `Rc<[Subset<P, T>]>` with zero reallocation and without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(elem.view()) == true` holds for every element `elem` in `slice`.
    #[must_use]
    #[inline]
    pub unsafe fn from_rc_slice_unchecked(slice: Rc<[T]>) -> Rc<[Self]> {
        let raw: *const [T] = Rc::into_raw(slice);
        // SAFETY: `[T]` and `[Self]` share layout and length metadata; the caller guarantees `P` for every element.
        unsafe { Rc::from_raw(raw as *const [Self]) }
    }

    /// Consumes `Arc<[Subset<P, T>]>` and strips the outermost refinement wrapper to `Arc<[T]>` with zero reallocation (preserving atomic reference counts).
    #[must_use]
    #[inline]
    pub fn arc_slice_into_inner(slice: Arc<[Self]>) -> Arc<[T]> {
        Cast::<IntoInner>::arc_slice(slice)
    }

    /// Consumes `Arc<[Subset<P, T>]>` and strips all outer [`Subset`] layers in one step to `Arc<[T::Base]>` with zero reallocation.
    #[must_use]
    #[inline]
    pub fn arc_slice_into_base(slice: Arc<[Self]>) -> Arc<[T::Base]>
    where
        T: HasBase,
        T::Base: Sized,
    {
        Cast::<IntoBase>::arc_slice(slice)
    }

    /// Converts `Arc<[T]>` to `Arc<[Subset<P, T>]>` with zero reallocation and without checking, assuming every element satisfies `P`.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that `P::call(elem.view()) == true` holds for every element `elem` in `slice`.
    #[must_use]
    #[inline]
    pub unsafe fn from_arc_slice_unchecked(slice: Arc<[T]>) -> Arc<[Self]> {
        let raw: *const [T] = Arc::into_raw(slice);
        // SAFETY: `[T]` and `[Self]` share layout and length metadata; the caller guarantees `P` for every element.
        unsafe { Arc::from_raw(raw as *const [Self]) }
    }
}

// ============================================================================
// 3. `AllElems<P>` bidirectional zero-copy isomorphisms (100% safe)
// ============================================================================

impl<P, T> Subset<AllElems<P>, [T]>
where
    T: HasView,
    P: PredOnView<T>,
{
    /// Zero-copy lossless shared cast: `&Subset<AllElems<P>, [T]>` → `&[Subset<P, T>]`.
    #[must_use]
    #[inline]
    pub const fn as_elem_slice(&self) -> &[Subset<P, T>] {
        // SAFETY: `AllElems<P>` statically witnesses that every element `elem` satisfies `P::call(elem.view()) == true`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-copy lossless mutable cast: `&mut Subset<AllElems<P>, [T]>` → `&mut [Subset<P, T>]`.
    ///
    /// Through `&mut [Subset<P, T>]`, callers can only permute elements or overwrite with already-validated
    /// `Subset<P, T>` values, so `AllElems<P>` can never be violated.
    #[must_use]
    #[inline]
    pub const fn as_elem_slice_mut(&mut self) -> &mut [Subset<P, T>] {
        // SAFETY: Exposed only via the transparent `&mut [Subset<P, T>]` reinterpretation below; all permutations and writes preserve `AllElems<P>`.
        let raw = unsafe { self.as_inner_mut() };
        // SAFETY: `AllElems<P>` statically witnesses that every element satisfies `P`.
        unsafe { Subset::from_slice_mut_unchecked(raw) }
    }

    /// Zero-copy equivalent promotion: `&[Subset<P, T>]` → `&Subset<AllElems<P>, [T]>`.
    #[must_use]
    #[inline]
    pub const fn from_elem_slice(slice: &[Subset<P, T>]) -> &Self {
        // SAFETY: Every `Subset<P, T>` already witnesses `P`, so the underlying `[T]` satisfies `AllElems<P>`.
        unsafe { Self::from_ref_unchecked(Subset::slice_as_inner(slice)) }
    }

    /// Zero-copy equivalent mutable promotion: `&mut [Subset<P, T>]` → `&mut Subset<AllElems<P>, [T]>`.
    #[must_use]
    #[inline]
    pub const fn from_elem_slice_mut(slice: &mut [Subset<P, T>]) -> &mut Self {
        // SAFETY: Reinterpreted immediately as `&mut Subset<AllElems<P>, [T]>`; every element still satisfies `P` when the borrow ends.
        let raw = unsafe { Subset::slice_as_inner_mut(slice) };
        // SAFETY: Every element already witnesses `P`, so the underlying `[T]` satisfies `AllElems<P>`.
        unsafe { Self::from_mut_unchecked(raw) }
    }

    /// Zero-reallocation bidirectional transpose: `Box<Subset<AllElems<P>, [T]>>` → `Box<[Subset<P, T>]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn into_elem_boxed_slice(self: Box<Self>) -> Box<[Subset<P, T>]> {
        Cast::<UnwrapElemSlice>::boxed(self)
    }

    /// Zero-reallocation bidirectional transpose: `Box<[Subset<P, T>]>` → `Box<Subset<AllElems<P>, [T]>>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn from_elem_boxed_slice(slice: Box<[Subset<P, T>]>) -> Box<Self> {
        Cast::<WrapElemSlice>::boxed(slice)
    }

    /// Zero-reallocation bidirectional transpose: `Rc<Subset<AllElems<P>, [T]>>` → `Rc<[Subset<P, T>]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn into_elem_rc_slice(self: Rc<Self>) -> Rc<[Subset<P, T>]> {
        Cast::<UnwrapElemSlice>::rc(self)
    }

    /// Zero-reallocation bidirectional transpose: `Rc<[Subset<P, T>]>` → `Rc<Subset<AllElems<P>, [T]>>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn from_elem_rc_slice(slice: Rc<[Subset<P, T>]>) -> Rc<Self> {
        Cast::<WrapElemSlice>::rc(slice)
    }

    /// Zero-reallocation bidirectional transpose: `Arc<Subset<AllElems<P>, [T]>>` → `Arc<[Subset<P, T>]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn into_elem_arc_slice(self: Arc<Self>) -> Arc<[Subset<P, T>]> {
        Cast::<UnwrapElemSlice>::arc(self)
    }

    /// Zero-reallocation bidirectional transpose: `Arc<[Subset<P, T>]>` → `Arc<Subset<AllElems<P>, [T]>>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn from_elem_arc_slice(slice: Arc<[Subset<P, T>]>) -> Arc<Self> {
        Cast::<WrapElemSlice>::arc(slice)
    }
}

impl<P, T, const N: usize> Subset<AllElems<P>, [T; N]>
where
    T: HasView,
    P: PredOnView<T>,
{
    /// Zero-copy lossless shared cast: `&Subset<AllElems<P>, [T; N]>` → `&[Subset<P, T>; N]`.
    #[must_use]
    #[inline]
    pub const fn as_elem_array(&self) -> &[Subset<P, T>; N] {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the array satisfies `P`.
        unsafe { Subset::from_array_ref_unchecked(self.as_inner()) }
    }

    /// Zero-copy lossless mutable cast: `&mut Subset<AllElems<P>, [T; N]>` → `&mut [Subset<P, T>; N]`.
    #[must_use]
    #[inline]
    pub const fn as_elem_array_mut(&mut self) -> &mut [Subset<P, T>; N] {
        // SAFETY: Exposed only via the transparent `&mut [Subset<P, T>; N]` reinterpretation below; `AllElems<P>` holds when the borrow ends.
        let raw = unsafe { self.as_inner_mut() };
        // SAFETY: `AllElems<P>` statically witnesses that every element in the array satisfies `P`.
        unsafe { Subset::from_array_mut_unchecked(raw) }
    }

    /// Zero-copy by-value unwrapping: `Subset<AllElems<P>, [T; N]>` → `[Subset<P, T>; N]`.
    #[must_use]
    #[inline]
    pub const fn into_elem_array(self) -> [Subset<P, T>; N] {
        Cast::<UnwrapElemArray>::val(self)
    }

    /// Zero-copy by-value equivalent promotion: `[Subset<P, T>; N]` → `Subset<AllElems<P>, [T; N]>`.
    #[must_use]
    #[inline]
    pub const fn from_elem_array(arr: [Subset<P, T>; N]) -> Self {
        Cast::<WrapElemArray>::val(arr)
    }

    /// Zero-copy shared equivalent promotion: `&[Subset<P, T>; N]` → `&Subset<AllElems<P>, [T; N]>`.
    #[must_use]
    #[inline]
    pub const fn from_elem_array_ref(arr: &[Subset<P, T>; N]) -> &Self {
        // SAFETY: Every element satisfies `P`, so the underlying `[T; N]` satisfies `AllElems<P>`.
        unsafe { Self::from_ref_unchecked(Subset::array_as_inner(arr)) }
    }

    /// Zero-copy mutable equivalent promotion: `&mut [Subset<P, T>; N]` → `&mut Subset<AllElems<P>, [T; N]>`.
    #[must_use]
    #[inline]
    pub const fn from_elem_array_mut(arr: &mut [Subset<P, T>; N]) -> &mut Self {
        // SAFETY: Reinterpreted immediately as `&mut Subset<AllElems<P>, [T; N]>`; any safe replacement keeps all elements satisfying `P`.
        let raw = unsafe { Subset::array_as_inner_mut(arr) };
        // SAFETY: Every element satisfies `P`, so the underlying `[T; N]` satisfies `AllElems<P>`.
        unsafe { Self::from_mut_unchecked(raw) }
    }
}

#[cfg(feature = "alloc")]
impl<P, T> Subset<AllElems<P>, Vec<T>>
where
    T: HasView,
    P: PredOnView<T>,
{
    /// Zero-copy lossless shared slice view: `&Subset<AllElems<P>, Vec<T>>` → `&[Subset<P, T>]`.
    #[must_use]
    #[inline]
    pub fn as_elem_slice(&self) -> &[Subset<P, T>] {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the vector satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner().as_slice()) }
    }

    /// Zero-copy lossless mutable slice view: `&mut Subset<AllElems<P>, Vec<T>>` → `&mut [Subset<P, T>]`.
    #[must_use]
    #[inline]
    pub fn as_elem_slice_mut(&mut self) -> &mut [Subset<P, T>] {
        // SAFETY: Exposed only as a fixed-length `&mut [Subset<P, T>]`; permutations and overwrites preserve `AllElems<P>`.
        let raw = unsafe { self.as_inner_mut() }.as_mut_slice();
        // SAFETY: `AllElems<P>` statically witnesses that every element in the vector satisfies `P`.
        unsafe { Subset::from_slice_mut_unchecked(raw) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllElems<P>, Vec<T>>` → `Vec<Subset<P, T>>`.
    #[must_use]
    #[inline]
    pub fn into_elem_vec(self) -> Vec<Subset<P, T>> {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the vector satisfies `P`.
        unsafe { Subset::from_vec_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Vec<Subset<P, T>>` → `Subset<AllElems<P>, Vec<T>>`.
    #[must_use]
    #[inline]
    pub fn from_elem_vec(vec: Vec<Subset<P, T>>) -> Self {
        // SAFETY: Every element satisfies `P`, so the underlying `Vec<T>` satisfies `AllElems<P>`.
        unsafe { Self::from_val_unchecked(Subset::vec_into_inner(vec)) }
    }
}

#[cfg(feature = "alloc")]
impl<P, T> Subset<AllElems<P>, Box<[T]>>
where
    T: HasView,
    P: PredOnView<T>,
{
    /// Zero-copy lossless shared slice view: `&Subset<AllElems<P>, Box<[T]>>` → `&[Subset<P, T>]`.
    #[must_use]
    #[inline]
    pub fn as_elem_slice(&self) -> &[Subset<P, T>] {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the boxed slice satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-copy lossless mutable slice view: `&mut Subset<AllElems<P>, Box<[T]>>` → `&mut [Subset<P, T>]`.
    #[must_use]
    #[inline]
    pub fn as_elem_slice_mut(&mut self) -> &mut [Subset<P, T>] {
        // SAFETY: Exposed only via transparent `&mut [Subset<P, T>]`; `AllElems<P>` holds throughout.
        let raw: &mut [T] = unsafe { self.as_inner_mut() };
        // SAFETY: `AllElems<P>` statically witnesses that every element in the boxed slice satisfies `P`.
        unsafe { Subset::from_slice_mut_unchecked(raw) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllElems<P>, Box<[T]>>` → `Box<[Subset<P, T>]>`.
    #[must_use]
    #[inline]
    pub fn into_elem_boxed_slice(self) -> Box<[Subset<P, T>]> {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the boxed slice satisfies `P`.
        unsafe { Subset::from_boxed_slice_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Box<[Subset<P, T>]>` → `Subset<AllElems<P>, Box<[T]>>`.
    #[must_use]
    #[inline]
    pub fn from_boxed_elem_slice(slice: Box<[Subset<P, T>]>) -> Self {
        // SAFETY: Every element satisfies `P`, so the underlying `Box<[T]>` satisfies `AllElems<P>`.
        unsafe { Self::from_val_unchecked(Subset::boxed_slice_into_inner(slice)) }
    }
}

#[cfg(feature = "alloc")]
impl<P, T> Subset<AllElems<P>, Rc<[T]>>
where
    T: HasView,
    P: PredOnView<T>,
{
    /// Zero-copy lossless shared slice view: `&Subset<AllElems<P>, Rc<[T]>>` → `&[Subset<P, T>]`.
    #[must_use]
    #[inline]
    pub fn as_elem_slice(&self) -> &[Subset<P, T>] {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the shared slice satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllElems<P>, Rc<[T]>>` → `Rc<[Subset<P, T>]>`.
    #[must_use]
    #[inline]
    pub fn into_elem_rc_slice(self) -> Rc<[Subset<P, T>]> {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the shared slice satisfies `P`.
        unsafe { Subset::from_rc_slice_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Rc<[Subset<P, T>]>` → `Subset<AllElems<P>, Rc<[T]>>`.
    #[must_use]
    #[inline]
    pub fn from_rc_elem_slice(slice: Rc<[Subset<P, T>]>) -> Self {
        // SAFETY: Every element satisfies `P`, so the underlying `Rc<[T]>` satisfies `AllElems<P>`.
        unsafe { Self::from_val_unchecked(Subset::rc_slice_into_inner(slice)) }
    }
}

#[cfg(feature = "alloc")]
impl<P, T> Subset<AllElems<P>, Arc<[T]>>
where
    T: HasView,
    P: PredOnView<T>,
{
    /// Zero-copy lossless shared slice view: `&Subset<AllElems<P>, Arc<[T]>>` → `&[Subset<P, T>]`.
    #[must_use]
    #[inline]
    pub fn as_elem_slice(&self) -> &[Subset<P, T>] {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the atomic shared slice satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllElems<P>, Arc<[T]>>` → `Arc<[Subset<P, T>]>`.
    #[must_use]
    #[inline]
    pub fn into_elem_arc_slice(self) -> Arc<[Subset<P, T>]> {
        // SAFETY: `AllElems<P>` statically witnesses that every element in the atomic shared slice satisfies `P`.
        unsafe { Subset::from_arc_slice_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Arc<[Subset<P, T>]>` → `Subset<AllElems<P>, Arc<[T]>>`.
    #[must_use]
    #[inline]
    pub fn from_arc_elem_slice(slice: Arc<[Subset<P, T>]>) -> Self {
        // SAFETY: Every element satisfies `P`, so the underlying `Arc<[T]>` satisfies `AllElems<P>`.
        unsafe { Self::from_val_unchecked(Subset::arc_slice_into_inner(slice)) }
    }
}

// ============================================================================
// 4. `AllBytes<P>` zero-copy conversions (100% safe; read-only / consuming extraction only for `str`/`String`/`CStr`/`CString`)
// ============================================================================

impl<P: PredOnView<u8>> Subset<AllBytes<P>, [u8]> {
    /// Zero-copy lossless shared cast: `&Subset<AllBytes<P>, [u8]>` → `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub const fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the slice satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-copy lossless mutable cast: `&mut Subset<AllBytes<P>, [u8]>` → `&mut [Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub const fn as_byte_slice_mut(&mut self) -> &mut [Subset<P, u8>] {
        // SAFETY: Exposed only via transparent `&mut [Subset<P, u8>]`; `AllBytes<P>` holds throughout.
        let raw = unsafe { self.as_inner_mut() };
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the slice satisfies `P`.
        unsafe { Subset::from_slice_mut_unchecked(raw) }
    }

    /// Zero-copy equivalent promotion: `&[Subset<P, u8>]` → `&Subset<AllBytes<P>, [u8]>`.
    #[must_use]
    #[inline]
    pub const fn from_byte_slice(slice: &[Subset<P, u8>]) -> &Self {
        // SAFETY: Every byte already witnesses `P`, so the underlying `[u8]` satisfies `AllBytes<P>`.
        unsafe { Self::from_ref_unchecked(Subset::slice_as_inner(slice)) }
    }

    /// Zero-copy equivalent mutable promotion: `&mut [Subset<P, u8>]` → `&mut Subset<AllBytes<P>, [u8]>`.
    #[must_use]
    #[inline]
    pub const fn from_byte_slice_mut(slice: &mut [Subset<P, u8>]) -> &mut Self {
        // SAFETY: Reinterpreted immediately as `&mut Subset<AllBytes<P>, [u8]>`; every byte still satisfies `P` when the borrow ends.
        let raw = unsafe { Subset::slice_as_inner_mut(slice) };
        // SAFETY: Every byte already witnesses `P`, so the underlying `[u8]` satisfies `AllBytes<P>`.
        unsafe { Self::from_mut_unchecked(raw) }
    }

    /// Zero-reallocation bidirectional transpose: `Box<Subset<AllBytes<P>, [u8]>>` → `Box<[Subset<P, u8>]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn into_byte_boxed_slice(self: Box<Self>) -> Box<[Subset<P, u8>]> {
        Cast::<UnwrapByteSlice>::boxed(self)
    }

    /// Zero-reallocation bidirectional transpose: `Box<[Subset<P, u8>]>` → `Box<Subset<AllBytes<P>, [u8]>>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn from_byte_boxed_slice(slice: Box<[Subset<P, u8>]>) -> Box<Self> {
        Cast::<WrapByteSlice>::boxed(slice)
    }

    /// Zero-reallocation bidirectional transpose: `Rc<Subset<AllBytes<P>, [u8]>>` → `Rc<[Subset<P, u8>]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn into_byte_rc_slice(self: Rc<Self>) -> Rc<[Subset<P, u8>]> {
        Cast::<UnwrapByteSlice>::rc(self)
    }

    /// Zero-reallocation bidirectional transpose: `Rc<[Subset<P, u8>]>` → `Rc<Subset<AllBytes<P>, [u8]>>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn from_byte_rc_slice(slice: Rc<[Subset<P, u8>]>) -> Rc<Self> {
        Cast::<WrapByteSlice>::rc(slice)
    }

    /// Zero-reallocation bidirectional transpose: `Arc<Subset<AllBytes<P>, [u8]>>` → `Arc<[Subset<P, u8>]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn into_byte_arc_slice(self: Arc<Self>) -> Arc<[Subset<P, u8>]> {
        Cast::<UnwrapByteSlice>::arc(self)
    }

    /// Zero-reallocation bidirectional transpose: `Arc<[Subset<P, u8>]>` → `Arc<Subset<AllBytes<P>, [u8]>>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn from_byte_arc_slice(slice: Arc<[Subset<P, u8>]>) -> Arc<Self> {
        Cast::<WrapByteSlice>::arc(slice)
    }
}

impl<P: PredOnView<u8>, const N: usize> Subset<AllBytes<P>, [u8; N]> {
    /// Zero-copy lossless shared cast: `&Subset<AllBytes<P>, [u8; N]>` → `&[Subset<P, u8>; N]`.
    #[must_use]
    #[inline]
    pub const fn as_byte_array(&self) -> &[Subset<P, u8>; N] {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the array satisfies `P`.
        unsafe { Subset::from_array_ref_unchecked(self.as_inner()) }
    }

    /// Zero-copy lossless mutable cast: `&mut Subset<AllBytes<P>, [u8; N]>` → `&mut [Subset<P, u8>; N]`.
    #[must_use]
    #[inline]
    pub const fn as_byte_array_mut(&mut self) -> &mut [Subset<P, u8>; N] {
        // SAFETY: Exposed only via transparent `&mut [Subset<P, u8>; N]`; `AllBytes<P>` holds throughout.
        let raw = unsafe { self.as_inner_mut() };
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the array satisfies `P`.
        unsafe { Subset::from_array_mut_unchecked(raw) }
    }

    /// Zero-copy by-value unwrapping: `Subset<AllBytes<P>, [u8; N]>` → `[Subset<P, u8>; N]`.
    #[must_use]
    #[inline]
    pub const fn into_byte_array(self) -> [Subset<P, u8>; N] {
        Cast::<UnwrapByteArray>::val(self)
    }

    /// Zero-copy by-value equivalent promotion: `[Subset<P, u8>; N]` → `Subset<AllBytes<P>, [u8; N]>`.
    #[must_use]
    #[inline]
    pub const fn from_byte_array(arr: [Subset<P, u8>; N]) -> Self {
        Cast::<WrapByteArray>::val(arr)
    }

    /// Zero-copy shared equivalent promotion: `&[Subset<P, u8>; N]` → `&Subset<AllBytes<P>, [u8; N]>`.
    #[must_use]
    #[inline]
    pub const fn from_byte_array_ref(arr: &[Subset<P, u8>; N]) -> &Self {
        // SAFETY: Every byte satisfies `P`, so the underlying `[u8; N]` satisfies `AllBytes<P>`.
        unsafe { Self::from_ref_unchecked(Subset::array_as_inner(arr)) }
    }

    /// Zero-copy mutable equivalent promotion: `&mut [Subset<P, u8>; N]` → `&mut Subset<AllBytes<P>, [u8; N]>`.
    #[must_use]
    #[inline]
    pub const fn from_byte_array_mut(arr: &mut [Subset<P, u8>; N]) -> &mut Self {
        // SAFETY: Reinterpreted immediately as `&mut Subset<AllBytes<P>, [u8; N]>`; every byte still satisfies `P` when the borrow ends.
        let raw = unsafe { Subset::array_as_inner_mut(arr) };
        // SAFETY: Every byte satisfies `P`, so the underlying `[u8; N]` satisfies `AllBytes<P>`.
        unsafe { Self::from_mut_unchecked(raw) }
    }
}

impl<P: PredOnView<u8>> Subset<AllBytes<P>, str> {
    /// Zero-copy read-only extraction of UTF-8 bytes satisfying `P` as `&[Subset<P, u8>]`.
    ///
    /// Note: to strictly preserve UTF-8 validity of `str`, this type deliberately **does not** provide a mutable byte
    /// slice or reverse `from_byte_slice`:
    ///
    /// ```compile_fail,E0599
    /// use fy_refine_core::func::cmp::Gt0;
    /// use fy_refine_core::func::iter::AllBytes;
    /// use fy_refine_core::subset::Subset;
    ///
    /// fn reject_str_mut_bytes(s: &mut Subset<AllBytes<Gt0>, str>) {
    ///     let _ = s.as_byte_slice_mut();
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub const fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` validates every byte of `str::as_bytes()` against `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner().as_bytes()) }
    }
}

impl<P: PredOnView<u8>> Subset<AllBytes<P>, CStr> {
    /// Zero-copy read-only extraction of `CStr` bytes (excluding trailing NUL) satisfying `P` as `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub const fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` validates every byte of `CStr::to_bytes()` (excluding trailing NUL) against `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner().to_bytes()) }
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> Subset<AllBytes<P>, Vec<u8>> {
    /// Zero-copy lossless shared slice view: `&Subset<AllBytes<P>, Vec<u8>>` → `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the vector satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner().as_slice()) }
    }

    /// Zero-copy lossless mutable slice view: `&mut Subset<AllBytes<P>, Vec<u8>>` → `&mut [Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice_mut(&mut self) -> &mut [Subset<P, u8>] {
        // SAFETY: Exposed only as a fixed-length `&mut [Subset<P, u8>]`; `AllBytes<P>` holds throughout.
        let raw = unsafe { self.as_inner_mut() }.as_mut_slice();
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the vector satisfies `P`.
        unsafe { Subset::from_slice_mut_unchecked(raw) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllBytes<P>, Vec<u8>>` → `Vec<Subset<P, u8>>`.
    #[must_use]
    #[inline]
    pub fn into_byte_vec(self) -> Vec<Subset<P, u8>> {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the vector satisfies `P`.
        unsafe { Subset::from_vec_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Vec<Subset<P, u8>>` → `Subset<AllBytes<P>, Vec<u8>>`.
    #[must_use]
    #[inline]
    pub fn from_byte_vec(vec: Vec<Subset<P, u8>>) -> Self {
        // SAFETY: Every byte satisfies `P`, so the underlying `Vec<u8>` satisfies `AllBytes<P>`.
        unsafe { Self::from_val_unchecked(Subset::vec_into_inner(vec)) }
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> Subset<AllBytes<P>, Box<[u8]>> {
    /// Zero-copy lossless shared slice view: `&Subset<AllBytes<P>, Box<[u8]>>` → `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the boxed slice satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-copy lossless mutable slice view: `&mut Subset<AllBytes<P>, Box<[u8]>>` → `&mut [Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice_mut(&mut self) -> &mut [Subset<P, u8>] {
        // SAFETY: Exposed only via transparent `&mut [Subset<P, u8>]`; `AllBytes<P>` holds throughout.
        let raw: &mut [u8] = unsafe { self.as_inner_mut() };
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the boxed slice satisfies `P`.
        unsafe { Subset::from_slice_mut_unchecked(raw) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllBytes<P>, Box<[u8]>>` → `Box<[Subset<P, u8>]>`.
    #[must_use]
    #[inline]
    pub fn into_byte_boxed_slice(self) -> Box<[Subset<P, u8>]> {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the boxed slice satisfies `P`.
        unsafe { Subset::from_boxed_slice_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Box<[Subset<P, u8>]>` → `Subset<AllBytes<P>, Box<[u8]>>`.
    #[must_use]
    #[inline]
    pub fn from_boxed_byte_slice(slice: Box<[Subset<P, u8>]>) -> Self {
        // SAFETY: Every byte satisfies `P`, so the underlying `Box<[u8]>` satisfies `AllBytes<P>`.
        unsafe { Self::from_val_unchecked(Subset::boxed_slice_into_inner(slice)) }
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> Subset<AllBytes<P>, Rc<[u8]>> {
    /// Zero-copy lossless shared slice view: `&Subset<AllBytes<P>, Rc<[u8]>>` → `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the shared slice satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllBytes<P>, Rc<[u8]>>` → `Rc<[Subset<P, u8>]>`.
    #[must_use]
    #[inline]
    pub fn into_byte_rc_slice(self) -> Rc<[Subset<P, u8>]> {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the shared slice satisfies `P`.
        unsafe { Subset::from_rc_slice_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Rc<[Subset<P, u8>]>` → `Subset<AllBytes<P>, Rc<[u8]>>`.
    #[must_use]
    #[inline]
    pub fn from_rc_byte_slice(slice: Rc<[Subset<P, u8>]>) -> Self {
        // SAFETY: Every byte satisfies `P`, so the underlying `Rc<[u8]>` satisfies `AllBytes<P>`.
        unsafe { Self::from_val_unchecked(Subset::rc_slice_into_inner(slice)) }
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> Subset<AllBytes<P>, Arc<[u8]>> {
    /// Zero-copy lossless shared slice view: `&Subset<AllBytes<P>, Arc<[u8]>>` → `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the atomic shared slice satisfies `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner()) }
    }

    /// Zero-reallocation by-value unwrapping: `Subset<AllBytes<P>, Arc<[u8]>>` → `Arc<[Subset<P, u8>]>`.
    #[must_use]
    #[inline]
    pub fn into_byte_arc_slice(self) -> Arc<[Subset<P, u8>]> {
        // SAFETY: `AllBytes<P>` statically witnesses that every byte in the atomic shared slice satisfies `P`.
        unsafe { Subset::from_arc_slice_unchecked(self.into_inner()) }
    }

    /// Zero-reallocation by-value equivalent promotion: `Arc<[Subset<P, u8>]>` → `Subset<AllBytes<P>, Arc<[u8]>>`.
    #[must_use]
    #[inline]
    pub fn from_arc_byte_slice(slice: Arc<[Subset<P, u8>]>) -> Self {
        // SAFETY: Every byte satisfies `P`, so the underlying `Arc<[u8]>` satisfies `AllBytes<P>`.
        unsafe { Self::from_val_unchecked(Subset::arc_slice_into_inner(slice)) }
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> Subset<AllBytes<P>, String> {
    /// Zero-copy read-only extraction of bytes satisfying `P` as `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` validates every byte of `str::as_bytes()` against `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner().as_bytes()) }
    }

    /// Consumes `Subset<AllBytes<P>, String>` into `Vec<Subset<P, u8>>` with zero reallocation.
    #[must_use]
    #[inline]
    pub fn into_byte_vec(self) -> Vec<Subset<P, u8>> {
        // SAFETY: `AllBytes<P>` statically witnesses that every underlying byte of `String` satisfies `P`.
        unsafe { Subset::from_vec_unchecked(self.into_inner().into_bytes()) }
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> Subset<AllBytes<P>, CString> {
    /// Zero-copy read-only extraction of `CString` bytes (excluding trailing NUL) satisfying `P` as `&[Subset<P, u8>]`.
    #[must_use]
    #[inline]
    pub fn as_byte_slice(&self) -> &[Subset<P, u8>] {
        // SAFETY: `AllBytes<P>` validates every byte of `CStr::to_bytes()` against `P`.
        unsafe { Subset::from_slice_ref_unchecked(self.as_inner().as_bytes()) }
    }
}

// ============================================================================
// 5. Bidirectional `From` implementations (`AllElems<P>` / `AllBytes<P>`)
// ============================================================================

impl<'a, P: PredOnView<T>, T: HasView> From<&'a [Subset<P, T>]> for &'a Subset<AllElems<P>, [T]> {
    #[inline]
    fn from(slice: &'a [Subset<P, T>]) -> Self {
        Subset::from_elem_slice(slice)
    }
}

impl<'a, P: PredOnView<T>, T: HasView> From<&'a Subset<AllElems<P>, [T]>> for &'a [Subset<P, T>] {
    #[inline]
    fn from(sub: &'a Subset<AllElems<P>, [T]>) -> Self {
        sub.as_elem_slice()
    }
}

impl<'a, P: PredOnView<T>, T: HasView> From<&'a mut [Subset<P, T>]>
    for &'a mut Subset<AllElems<P>, [T]>
{
    #[inline]
    fn from(slice: &'a mut [Subset<P, T>]) -> Self {
        Subset::from_elem_slice_mut(slice)
    }
}

impl<'a, P: PredOnView<T>, T: HasView> From<&'a mut Subset<AllElems<P>, [T]>>
    for &'a mut [Subset<P, T>]
{
    #[inline]
    fn from(sub: &'a mut Subset<AllElems<P>, [T]>) -> Self {
        sub.as_elem_slice_mut()
    }
}

impl<P: PredOnView<T>, T: HasView, const N: usize> From<[Subset<P, T>; N]>
    for Subset<AllElems<P>, [T; N]>
{
    #[inline]
    fn from(arr: [Subset<P, T>; N]) -> Self {
        Self::from_elem_array(arr)
    }
}

impl<P: PredOnView<T>, T: HasView, const N: usize> From<Subset<AllElems<P>, [T; N]>>
    for [Subset<P, T>; N]
{
    #[inline]
    fn from(sub: Subset<AllElems<P>, [T; N]>) -> Self {
        sub.into_elem_array()
    }
}

impl<'a, P: PredOnView<T>, T: HasView, const N: usize> From<&'a [Subset<P, T>; N]>
    for &'a Subset<AllElems<P>, [T; N]>
{
    #[inline]
    fn from(arr: &'a [Subset<P, T>; N]) -> Self {
        Subset::from_elem_array_ref(arr)
    }
}

impl<'a, P: PredOnView<T>, T: HasView, const N: usize> From<&'a Subset<AllElems<P>, [T; N]>>
    for &'a [Subset<P, T>; N]
{
    #[inline]
    fn from(sub: &'a Subset<AllElems<P>, [T; N]>) -> Self {
        sub.as_elem_array()
    }
}

impl<'a, P: PredOnView<T>, T: HasView, const N: usize> From<&'a mut [Subset<P, T>; N]>
    for &'a mut Subset<AllElems<P>, [T; N]>
{
    #[inline]
    fn from(arr: &'a mut [Subset<P, T>; N]) -> Self {
        Subset::from_elem_array_mut(arr)
    }
}

impl<'a, P: PredOnView<T>, T: HasView, const N: usize> From<&'a mut Subset<AllElems<P>, [T; N]>>
    for &'a mut [Subset<P, T>; N]
{
    #[inline]
    fn from(sub: &'a mut Subset<AllElems<P>, [T; N]>) -> Self {
        sub.as_elem_array_mut()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Vec<Subset<P, T>>> for Subset<AllElems<P>, Vec<T>> {
    #[inline]
    fn from(vec: Vec<Subset<P, T>>) -> Self {
        Self::from_elem_vec(vec)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Subset<AllElems<P>, Vec<T>>> for Vec<Subset<P, T>> {
    #[inline]
    fn from(sub: Subset<AllElems<P>, Vec<T>>) -> Self {
        sub.into_elem_vec()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Box<[Subset<P, T>]>> for Box<Subset<AllElems<P>, [T]>> {
    #[inline]
    fn from(slice: Box<[Subset<P, T>]>) -> Self {
        Subset::from_elem_boxed_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Box<Subset<AllElems<P>, [T]>>> for Box<[Subset<P, T>]> {
    #[inline]
    fn from(sub: Box<Subset<AllElems<P>, [T]>>) -> Self {
        sub.into_elem_boxed_slice()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Box<[Subset<P, T>]>> for Subset<AllElems<P>, Box<[T]>> {
    #[inline]
    fn from(slice: Box<[Subset<P, T>]>) -> Self {
        Self::from_boxed_elem_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Subset<AllElems<P>, Box<[T]>>> for Box<[Subset<P, T>]> {
    #[inline]
    fn from(sub: Subset<AllElems<P>, Box<[T]>>) -> Self {
        sub.into_elem_boxed_slice()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Rc<[Subset<P, T>]>> for Subset<AllElems<P>, Rc<[T]>> {
    #[inline]
    fn from(slice: Rc<[Subset<P, T>]>) -> Self {
        Self::from_rc_elem_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Subset<AllElems<P>, Rc<[T]>>> for Rc<[Subset<P, T>]> {
    #[inline]
    fn from(sub: Subset<AllElems<P>, Rc<[T]>>) -> Self {
        sub.into_elem_rc_slice()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Arc<[Subset<P, T>]>> for Subset<AllElems<P>, Arc<[T]>> {
    #[inline]
    fn from(slice: Arc<[Subset<P, T>]>) -> Self {
        Self::from_arc_elem_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<T>, T: HasView> From<Subset<AllElems<P>, Arc<[T]>>> for Arc<[Subset<P, T>]> {
    #[inline]
    fn from(sub: Subset<AllElems<P>, Arc<[T]>>) -> Self {
        sub.into_elem_arc_slice()
    }
}

impl<'a, P: PredOnView<u8>> From<&'a [Subset<P, u8>]> for &'a Subset<AllBytes<P>, [u8]> {
    #[inline]
    fn from(slice: &'a [Subset<P, u8>]) -> Self {
        Subset::from_byte_slice(slice)
    }
}

impl<'a, P: PredOnView<u8>> From<&'a Subset<AllBytes<P>, [u8]>> for &'a [Subset<P, u8>] {
    #[inline]
    fn from(sub: &'a Subset<AllBytes<P>, [u8]>) -> Self {
        sub.as_byte_slice()
    }
}

impl<'a, P: PredOnView<u8>> From<&'a mut [Subset<P, u8>]> for &'a mut Subset<AllBytes<P>, [u8]> {
    #[inline]
    fn from(slice: &'a mut [Subset<P, u8>]) -> Self {
        Subset::from_byte_slice_mut(slice)
    }
}

impl<'a, P: PredOnView<u8>> From<&'a mut Subset<AllBytes<P>, [u8]>> for &'a mut [Subset<P, u8>] {
    #[inline]
    fn from(sub: &'a mut Subset<AllBytes<P>, [u8]>) -> Self {
        sub.as_byte_slice_mut()
    }
}

impl<P: PredOnView<u8>, const N: usize> From<[Subset<P, u8>; N]> for Subset<AllBytes<P>, [u8; N]> {
    #[inline]
    fn from(arr: [Subset<P, u8>; N]) -> Self {
        Self::from_byte_array(arr)
    }
}

impl<P: PredOnView<u8>, const N: usize> From<Subset<AllBytes<P>, [u8; N]>> for [Subset<P, u8>; N] {
    #[inline]
    fn from(sub: Subset<AllBytes<P>, [u8; N]>) -> Self {
        sub.into_byte_array()
    }
}

impl<'a, P: PredOnView<u8>, const N: usize> From<&'a [Subset<P, u8>; N]>
    for &'a Subset<AllBytes<P>, [u8; N]>
{
    #[inline]
    fn from(arr: &'a [Subset<P, u8>; N]) -> Self {
        Subset::from_byte_array_ref(arr)
    }
}

impl<'a, P: PredOnView<u8>, const N: usize> From<&'a Subset<AllBytes<P>, [u8; N]>>
    for &'a [Subset<P, u8>; N]
{
    #[inline]
    fn from(sub: &'a Subset<AllBytes<P>, [u8; N]>) -> Self {
        sub.as_byte_array()
    }
}

impl<'a, P: PredOnView<u8>, const N: usize> From<&'a mut [Subset<P, u8>; N]>
    for &'a mut Subset<AllBytes<P>, [u8; N]>
{
    #[inline]
    fn from(arr: &'a mut [Subset<P, u8>; N]) -> Self {
        Subset::from_byte_array_mut(arr)
    }
}

impl<'a, P: PredOnView<u8>, const N: usize> From<&'a mut Subset<AllBytes<P>, [u8; N]>>
    for &'a mut [Subset<P, u8>; N]
{
    #[inline]
    fn from(sub: &'a mut Subset<AllBytes<P>, [u8; N]>) -> Self {
        sub.as_byte_array_mut()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Vec<Subset<P, u8>>> for Subset<AllBytes<P>, Vec<u8>> {
    #[inline]
    fn from(vec: Vec<Subset<P, u8>>) -> Self {
        Self::from_byte_vec(vec)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Subset<AllBytes<P>, Vec<u8>>> for Vec<Subset<P, u8>> {
    #[inline]
    fn from(sub: Subset<AllBytes<P>, Vec<u8>>) -> Self {
        sub.into_byte_vec()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Box<[Subset<P, u8>]>> for Box<Subset<AllBytes<P>, [u8]>> {
    #[inline]
    fn from(slice: Box<[Subset<P, u8>]>) -> Self {
        Subset::from_byte_boxed_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Box<Subset<AllBytes<P>, [u8]>>> for Box<[Subset<P, u8>]> {
    #[inline]
    fn from(sub: Box<Subset<AllBytes<P>, [u8]>>) -> Self {
        sub.into_byte_boxed_slice()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Box<[Subset<P, u8>]>> for Subset<AllBytes<P>, Box<[u8]>> {
    #[inline]
    fn from(slice: Box<[Subset<P, u8>]>) -> Self {
        Self::from_boxed_byte_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Subset<AllBytes<P>, Box<[u8]>>> for Box<[Subset<P, u8>]> {
    #[inline]
    fn from(sub: Subset<AllBytes<P>, Box<[u8]>>) -> Self {
        sub.into_byte_boxed_slice()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Rc<[Subset<P, u8>]>> for Subset<AllBytes<P>, Rc<[u8]>> {
    #[inline]
    fn from(slice: Rc<[Subset<P, u8>]>) -> Self {
        Self::from_rc_byte_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Subset<AllBytes<P>, Rc<[u8]>>> for Rc<[Subset<P, u8>]> {
    #[inline]
    fn from(sub: Subset<AllBytes<P>, Rc<[u8]>>) -> Self {
        sub.into_byte_rc_slice()
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Arc<[Subset<P, u8>]>> for Subset<AllBytes<P>, Arc<[u8]>> {
    #[inline]
    fn from(slice: Arc<[Subset<P, u8>]>) -> Self {
        Self::from_arc_byte_slice(slice)
    }
}

#[cfg(feature = "alloc")]
impl<P: PredOnView<u8>> From<Subset<AllBytes<P>, Arc<[u8]>>> for Arc<[Subset<P, u8>]> {
    #[inline]
    fn from(sub: Subset<AllBytes<P>, Arc<[u8]>>) -> Self {
        sub.into_byte_arc_slice()
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;
    use core::ffi::CStr;

    use crate::func::cmp::{Gt0, InRangeClosedClosed};
    use crate::func::constant::{Const, U8};
    use crate::func::int::IsEven;
    use crate::func::iter::{AllBytes, AllElems};
    use crate::func::logic::True;
    use crate::func::wire::single::{Always, ByRef};
    use crate::pure::ty::IsBase;
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    type AsciiByte = ByRef<InRangeClosedClosed<Const<U8<0>>, Const<U8<127>>>>;

    #[derive(Debug)]
    struct DropCounter<'a>(&'a Cell<usize>, i32);
    impl Drop for DropCounter<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get().saturating_add(1));
        }
    }
    #[repr(transparent)]
    #[derive(Debug)]
    struct DropCounterView<'a>(DropCounter<'a>);
    impl IsBase for DropCounter<'_> {}
    impl IsBase for DropCounterView<'_> {}
    // SAFETY: View exposes only immutable value semantics without exposing the `Cell` counter.
    unsafe impl HasView for DropCounterView<'_> {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: `DropCounterView` is a transparent wrapper.
    unsafe impl<'a> HasView for DropCounter<'a> {
        type View = DropCounterView<'a>;
        fn view(&self) -> &DropCounterView<'a> {
            // SAFETY: `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<DropCounterView<'a>>() }
        }
    }

    #[test]
    fn slice_and_array_zero_copy_stripping_nested_const_zst_and_drop_work() {
        // 1. Compile-time `const fn` unwrapping and unchecked construction
        const RAW_ARR: [i32; 3] = [2, 4, 6];
        const SUB_ARR: [Subset<Gt0, i32>; 3] = {
            // SAFETY: 2, 4, and 6 are all > 0.
            unsafe { Subset::from_array_unchecked(RAW_ARR) }
        };
        const BACK_SLICE: &[i32] = Subset::slice_as_inner(&SUB_ARR);
        const BACK_ARR_REF: &[i32; 3] = Subset::array_as_inner(&SUB_ARR);
        const BACK_ARR: [i32; 3] = Subset::array_into_inner(SUB_ARR);
        assert_eq!(BACK_SLICE, &[2, 4, 6]);
        assert_eq!(BACK_ARR_REF, &[2, 4, 6]);
        assert_eq!(BACK_ARR, [2, 4, 6]);

        // 2. Two-layer nested subset slice: `slice_as_inner` peels one layer, `slice_as_base` peels directly to `i32`
        let s1: Subset<Gt0, Subset<IsEven, i32>> = Subset::<Gt0, i32>::try_from_val(4)
            .expect("4 > 0")
            .promise_into_try_add_inner::<IsEven>()
            .expect("4 even");
        let s2: Subset<Gt0, Subset<IsEven, i32>> = Subset::<Gt0, i32>::try_from_val(8)
            .expect("8 > 0")
            .promise_into_try_add_inner::<IsEven>()
            .expect("8 even");
        let mut nested_arr = [s1, s2];
        let one_layer: &[Subset<IsEven, i32>] = Subset::slice_as_inner(&nested_arr);
        assert_eq!(Subset::slice_as_inner(one_layer), &[4, 8]);
        assert_eq!(Subset::slice_as_base(&nested_arr), &[4, 8]);
        assert_eq!(Subset::array_as_base(&nested_arr), &[4, 8]);

        // Mutable unwrapping preserving invariants
        // SAFETY: 10 still satisfies both `Gt0` and `IsEven`.
        let mut_base = unsafe { Subset::slice_as_base_mut(&mut nested_arr) };
        mut_base[0] = 10;
        // SAFETY: 12 still satisfies both `Gt0` and `IsEven`.
        let mut_arr_base = unsafe { Subset::array_as_base_mut(&mut nested_arr) };
        mut_arr_base[1] = 12;
        assert_eq!(Subset::array_into_base(nested_arr), [10, 12]);

        // 3. Empty slice, empty array, and ZST `()` boundaries (verified under Miri)
        let empty: &[Subset<Gt0, i32>] = &[];
        assert_eq!(Subset::slice_as_inner(empty), []);
        assert_eq!(Subset::slice_as_base(empty), []);
        let empty_arr: [Subset<Gt0, i32>; 0] = [];
        assert_eq!(Subset::array_into_inner(empty_arr), []);

        let zst_arr: [Subset<Always<True>, ()>; 4] = [
            Subset::try_from_val(()).expect("ok"),
            Subset::try_from_val(()).expect("ok"),
            Subset::try_from_val(()).expect("ok"),
            Subset::try_from_val(()).expect("ok"),
        ];
        assert_eq!(Subset::slice_as_inner(&zst_arr).len(), 4);
        assert_eq!(Subset::array_into_inner(zst_arr).len(), 4);

        // 4. Custom `Drop` elements unwrapped by value: drop count matches element count (no leak, no double drop)
        let drops = Cell::new(0_usize);
        {
            let tracked = [
                Subset::<Always<True>, DropCounter<'_>>::try_from_val(DropCounter(&drops, 1))
                    .expect("ok"),
                Subset::<Always<True>, DropCounter<'_>>::try_from_val(DropCounter(&drops, 2))
                    .expect("ok"),
            ];
            let raw_tracked = Subset::array_into_inner(tracked);
            assert_eq!(drops.get(), 0);
            assert_eq!(raw_tracked[0].1 + raw_tracked[1].1, 3);
        }
        assert_eq!(drops.get(), 2);
    }

    #[test]
    fn all_elems_and_all_bytes_no_std_isomorphisms_work() {
        // 1. `AllElems<Gt0>` slice and fixed-size array bidirectional isomorphisms (including mutable permutations and `From`)
        let mut raw_nums = [3_i32, 1, 2];
        let sub_slice_mut: &mut Subset<AllElems<Gt0>, [i32]> =
            Subset::try_from_mut(&mut raw_nums[..]).expect("all > 0");
        let elems_mut: &mut [Subset<Gt0, i32>] = sub_slice_mut.into();
        elems_mut.reverse();
        assert_eq!(Subset::slice_as_inner(elems_mut), &[2, 1, 3]);
        let back_sub_mut: &mut Subset<AllElems<Gt0>, [i32]> = elems_mut.into();
        assert_eq!(back_sub_mut.as_inner(), &[2, 1, 3]);

        let elems_ref: &[Subset<Gt0, i32>] = (&*back_sub_mut).into();
        let back_sub_ref: &Subset<AllElems<Gt0>, [i32]> = elems_ref.into();
        assert_eq!(back_sub_ref.as_inner(), &[2, 1, 3]);

        let mut arr_sub: Subset<AllElems<Gt0>, [i32; 3]> =
            Subset::try_from_val([9, 5, 7]).expect("all > 0");
        let arr_ref: &[Subset<Gt0, i32>; 3] = (&arr_sub).into();
        let arr_sub_ref_back: &Subset<AllElems<Gt0>, [i32; 3]> = arr_ref.into();
        assert_eq!(arr_sub_ref_back.as_inner(), &[9, 5, 7]);
        assert_eq!(Subset::array_as_inner(arr_ref), &[9, 5, 7]);
        let arr_mut: &mut [Subset<Gt0, i32>; 3] = (&mut arr_sub).into();
        arr_mut[1] = Subset::try_from_val(11).expect("11 > 0");
        let back_arr_mut: &mut Subset<AllElems<Gt0>, [i32; 3]> = arr_mut.into();
        assert_eq!(back_arr_mut.as_inner(), &[9, 11, 7]);
        let owned_arr: [Subset<Gt0, i32>; 3] = arr_sub.into();
        let back_owned: Subset<AllElems<Gt0>, [i32; 3]> = owned_arr.into();
        assert_eq!(back_owned.as_inner(), &[9, 11, 7]);

        // 2. `AllBytes<AsciiByte>` on `[u8]`, `[u8; N]`, `str`, `CStr` (full shared/mutable `From` round-trips)
        let mut buf = *b"rust";
        let bytes_mut: &mut Subset<AllBytes<AsciiByte>, [u8]> =
            Subset::try_from_mut(&mut buf[..]).expect("ascii");
        let elem_bytes_mut: &mut [Subset<AsciiByte, u8>] = bytes_mut.into();
        elem_bytes_mut.swap(0, 3);
        let back_bytes_mut: &mut Subset<AllBytes<AsciiByte>, [u8]> = elem_bytes_mut.into();
        let elem_bytes_ref: &[Subset<AsciiByte, u8>] = (&*back_bytes_mut).into();
        let back_bytes_ref: &Subset<AllBytes<AsciiByte>, [u8]> = elem_bytes_ref.into();
        assert_eq!(back_bytes_ref.as_inner(), b"tusr");

        let mut byte_arr_sub =
            Subset::<AllBytes<AsciiByte>, [u8; 3]>::try_from_val(*b"abc").expect("ok");
        let byte_arr_ref: &[Subset<AsciiByte, u8>; 3] = (&byte_arr_sub).into();
        let byte_arr_ref_back: &Subset<AllBytes<AsciiByte>, [u8; 3]> = byte_arr_ref.into();
        assert_eq!(byte_arr_ref_back.as_inner(), b"abc");
        let byte_arr_mut: &mut [Subset<AsciiByte, u8>; 3] = (&mut byte_arr_sub).into();
        byte_arr_mut.reverse();
        let byte_arr_mut_back: &mut Subset<AllBytes<AsciiByte>, [u8; 3]> = byte_arr_mut.into();
        assert_eq!(byte_arr_mut_back.as_inner(), b"cba");
        let byte_arr: [Subset<AsciiByte, u8>; 3] = byte_arr_sub.into();
        assert_eq!(Subset::array_as_inner(&byte_arr), b"cba");
        let byte_arr_back: Subset<AllBytes<AsciiByte>, [u8; 3]> = byte_arr.into();
        assert_eq!(byte_arr_back.as_inner(), b"cba");

        let str_sub: &Subset<AllBytes<AsciiByte>, str> =
            Subset::try_from_ref("hello").expect("ascii str");
        assert_eq!(Subset::slice_as_inner(str_sub.as_byte_slice()), b"hello");

        let cstr_sub: &Subset<AllBytes<AsciiByte>, CStr> =
            Subset::try_from_ref(c"abc").expect("ascii cstr");
        assert_eq!(Subset::slice_as_inner(cstr_sub.as_byte_slice()), b"abc");
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn alloc_vec_and_smart_ptr_elem_stripping_and_isomorphisms_work() {
        use alloc::boxed::Box;
        use alloc::rc::Rc;
        use alloc::string::String;
        use alloc::sync::Arc;
        use alloc::vec;
        use alloc::vec::Vec;

        // 1. `Vec<Subset<...>>` zero-reallocation unwrapping (address-preserving, nested `vec_into_base`, ZST, custom `Drop`)
        let raw_v = vec![2_i32, 4, 6];
        let orig_ptr = raw_v.as_ptr();
        let mut sub_v: Subset<AllElems<Gt0>, Vec<i32>> =
            Subset::try_from_val(raw_v).expect("all > 0");
        sub_v.as_elem_slice_mut().reverse();
        assert_eq!(Subset::slice_as_inner(sub_v.as_elem_slice()), &[6, 4, 2]);
        let elem_v: Vec<Subset<Gt0, i32>> = sub_v.into();
        assert_eq!(elem_v.as_ptr().cast::<i32>(), orig_ptr);
        let back_sub_v: Subset<AllElems<Gt0>, Vec<i32>> = elem_v.into();
        let back_raw_v = Subset::vec_into_inner(back_sub_v.into_elem_vec());
        assert_eq!(back_raw_v.as_ptr(), orig_ptr);
        assert_eq!(back_raw_v, vec![6, 4, 2]);

        let nested_v: Vec<Subset<Gt0, Subset<IsEven, i32>>> = vec![
            Subset::<Gt0, i32>::try_from_val(2)
                .expect("ok")
                .promise_into_try_add_inner::<IsEven>()
                .expect("ok"),
            Subset::<Gt0, i32>::try_from_val(8)
                .expect("ok")
                .promise_into_try_add_inner::<IsEven>()
                .expect("ok"),
        ];
        assert_eq!(Subset::vec_into_base(nested_v), vec![2, 8]);

        // ZST `Vec` and heap-allocated `String` unwrapping (zero leaks / no double frees under Miri)
        let zst_v: Vec<Subset<Always<True>, ()>> = vec![Subset::try_from_val(()).expect("ok"); 5];
        assert_eq!(Subset::vec_into_inner(zst_v).len(), 5);

        let str_v = vec![String::from("a"), String::from("bb")];
        let str_sub_v: Subset<AllElems<crate::func::len::IsNonEmpty>, Vec<String>> =
            Subset::try_from_val(str_v).expect("non-empty");
        let elem_str_v: Vec<Subset<crate::func::len::IsNonEmpty, String>> = str_sub_v.into();
        assert_eq!(
            Subset::vec_into_inner(elem_str_v),
            vec![String::from("a"), String::from("bb")]
        );

        // 2. `Box<[T]>` / `Rc<[T]>` / `Arc<[T]>` bidirectional zero-reallocation transposes and `*_into_base`
        let boxed: Box<[i32]> = vec![10, 20].into_boxed_slice();
        let boxed_ptr = boxed.as_ptr();
        let sub_box: Box<Subset<AllElems<Gt0>, [i32]>> =
            Subset::try_from_box(boxed).expect("all > 0");
        let elem_box: Box<[Subset<Gt0, i32>]> = sub_box.into();
        let sub_box_again: Box<Subset<AllElems<Gt0>, [i32]>> = elem_box.into();
        let elem_box_again: Box<[Subset<Gt0, i32>]> = sub_box_again.into();
        assert_eq!(elem_box_again.as_ptr().cast::<i32>(), boxed_ptr);
        let mut wrapped_box: Subset<AllElems<Gt0>, Box<[i32]>> = elem_box_again.into();
        wrapped_box.as_elem_slice_mut().reverse();
        assert_eq!(
            Subset::slice_as_inner(wrapped_box.as_elem_slice()),
            &[20, 10]
        );
        let elem_box2: Box<[Subset<Gt0, i32>]> = wrapped_box.into();
        let back_box: Box<[i32]> = Subset::boxed_slice_into_base(elem_box2);
        assert_eq!(back_box.as_ptr(), boxed_ptr);
        assert_eq!(&*back_box, &[20, 10]);

        let rc_raw: Rc<[i32]> = Rc::from([3, 5]);
        let rc_ptr = rc_raw.as_ptr();
        let sub_rc: Rc<Subset<AllElems<Gt0>, [i32]>> = Subset::try_from_rc(rc_raw).expect("ok");
        let elem_rc: Rc<[Subset<Gt0, i32>]> = sub_rc.into_elem_rc_slice();
        let sub_rc_again: Rc<Subset<AllElems<Gt0>, [i32]>> = Subset::from_elem_rc_slice(elem_rc);
        let elem_rc_again: Rc<[Subset<Gt0, i32>]> = sub_rc_again.into_elem_rc_slice();
        let elem_rc_clone = Rc::clone(&elem_rc_again);
        assert_eq!(Rc::strong_count(&elem_rc_again), 2);
        let wrapped_rc: Subset<AllElems<Gt0>, Rc<[i32]>> = elem_rc_again.into();
        assert_eq!(Subset::slice_as_inner(wrapped_rc.as_elem_slice()), &[3, 5]);
        let elem_rc_back: Rc<[Subset<Gt0, i32>]> = wrapped_rc.into();
        let back_rc_raw = Subset::rc_slice_into_base(elem_rc_back);
        assert_eq!(back_rc_raw.as_ptr(), rc_ptr);
        assert_eq!(Rc::strong_count(&back_rc_raw), 2);
        drop(elem_rc_clone);
        assert_eq!(Rc::strong_count(&back_rc_raw), 1);

        let atomic_raw: Arc<[i32]> = Arc::from([7, 9]);
        let atomic_ptr = atomic_raw.as_ptr();
        let atomic_sub: Arc<Subset<AllElems<Gt0>, [i32]>> =
            Subset::try_from_arc(atomic_raw).expect("ok");
        let atomic_elems: Arc<[Subset<Gt0, i32>]> = atomic_sub.into_elem_arc_slice();
        let atomic_sub_again: Arc<Subset<AllElems<Gt0>, [i32]>> =
            Subset::from_elem_arc_slice(atomic_elems);
        let atomic_elems_again: Arc<[Subset<Gt0, i32>]> = atomic_sub_again.into_elem_arc_slice();
        let atomic_wrapped: Subset<AllElems<Gt0>, Arc<[i32]>> = atomic_elems_again.into();
        assert_eq!(
            Subset::slice_as_inner(atomic_wrapped.as_elem_slice()),
            &[7, 9]
        );
        let atomic_elems_back: Arc<[Subset<Gt0, i32>]> = atomic_wrapped.into();
        let atomic_back = Subset::arc_slice_into_base(atomic_elems_back);
        assert_eq!(atomic_back.as_ptr(), atomic_ptr);
        assert_eq!(&*atomic_back, &[7, 9]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn alloc_all_bytes_containers_isomorphisms_work() {
        use alloc::boxed::Box;
        use alloc::ffi::CString;
        use alloc::rc::Rc;
        use alloc::string::String;
        use alloc::sync::Arc;
        use alloc::vec::Vec;

        let mut bvec =
            Subset::<AllBytes<AsciiByte>, Vec<u8>>::try_from_val(b"hi".to_vec()).expect("ok");
        bvec.as_byte_slice_mut().reverse();
        assert_eq!(Subset::slice_as_inner(bvec.as_byte_slice()), b"ih");
        let bvec_elems: Vec<Subset<AsciiByte, u8>> = bvec.into();
        let bvec_back: Subset<AllBytes<AsciiByte>, Vec<u8>> = bvec_elems.into();
        assert_eq!(bvec_back.as_inner(), b"ih");

        let bbox: Box<Subset<AllBytes<AsciiByte>, [u8]>> =
            Subset::try_from_box(b"ab".to_vec().into_boxed_slice()).expect("ok");
        let bbox_elems: Box<[Subset<AsciiByte, u8>]> = bbox.into();
        let bbox_again: Box<Subset<AllBytes<AsciiByte>, [u8]>> = bbox_elems.into();
        let bbox_elems2: Box<[Subset<AsciiByte, u8>]> = bbox_again.into();
        let mut bbox_wrap: Subset<AllBytes<AsciiByte>, Box<[u8]>> = bbox_elems2.into();
        bbox_wrap.as_byte_slice_mut().reverse();
        assert_eq!(Subset::slice_as_inner(bbox_wrap.as_byte_slice()), b"ba");
        let bbox_elems_back: Box<[Subset<AsciiByte, u8>]> = bbox_wrap.into();
        assert_eq!(&*Subset::boxed_slice_into_inner(bbox_elems_back), b"ba");

        let brc: Rc<Subset<AllBytes<AsciiByte>, [u8]>> =
            Subset::try_from_rc(Rc::<[u8]>::from(&b"cd"[..])).expect("ok");
        let brc_elems: Rc<[Subset<AsciiByte, u8>]> = brc.into_byte_rc_slice();
        let brc_again: Rc<Subset<AllBytes<AsciiByte>, [u8]>> =
            Subset::from_byte_rc_slice(brc_elems);
        let brc_elems2: Rc<[Subset<AsciiByte, u8>]> = brc_again.into_byte_rc_slice();
        let brc_wrap: Subset<AllBytes<AsciiByte>, Rc<[u8]>> = brc_elems2.into();
        assert_eq!(Subset::slice_as_inner(brc_wrap.as_byte_slice()), b"cd");
        let brc_elems_back: Rc<[Subset<AsciiByte, u8>]> = brc_wrap.into();
        assert_eq!(&*Subset::rc_slice_into_inner(brc_elems_back), b"cd");

        let atomic_bytes: Arc<Subset<AllBytes<AsciiByte>, [u8]>> =
            Subset::try_from_arc(Arc::<[u8]>::from(&b"ef"[..])).expect("ok");
        let atomic_byte_elems: Arc<[Subset<AsciiByte, u8>]> = atomic_bytes.into_byte_arc_slice();
        let atomic_bytes_again: Arc<Subset<AllBytes<AsciiByte>, [u8]>> =
            Subset::from_byte_arc_slice(atomic_byte_elems);
        let atomic_byte_elems2: Arc<[Subset<AsciiByte, u8>]> =
            atomic_bytes_again.into_byte_arc_slice();
        let atomic_byte_wrap: Subset<AllBytes<AsciiByte>, Arc<[u8]>> = atomic_byte_elems2.into();
        assert_eq!(
            Subset::slice_as_inner(atomic_byte_wrap.as_byte_slice()),
            b"ef"
        );
        let atomic_elems_back: Arc<[Subset<AsciiByte, u8>]> = atomic_byte_wrap.into();
        assert_eq!(&*Subset::arc_slice_into_inner(atomic_elems_back), b"ef");

        let s_ascii =
            Subset::<AllBytes<AsciiByte>, String>::try_from_val(String::from("ok")).expect("ok");
        assert_eq!(Subset::slice_as_inner(s_ascii.as_byte_slice()), b"ok");
        assert_eq!(Subset::vec_into_inner(s_ascii.into_byte_vec()), b"ok");

        let cs_ascii =
            Subset::<AllBytes<AsciiByte>, CString>::try_from_val(CString::new("zz").expect("cstr"))
                .expect("ok");
        assert_eq!(Subset::slice_as_inner(cs_ascii.as_byte_slice()), b"zz");

        // 4. `from_*_slice_unchecked` round-trips on `alloc` containers (zero leaks under Miri)
        // SAFETY: 1 and 2 are both > 0.
        let unchecked_box =
            unsafe { Subset::<Gt0, i32>::from_boxed_slice_unchecked(Box::from([1, 2])) };
        assert_eq!(&*Subset::boxed_slice_into_inner(unchecked_box), &[1, 2]);
        // SAFETY: 3 and 4 are both > 0.
        let unchecked_rc = unsafe { Subset::<Gt0, i32>::from_rc_slice_unchecked(Rc::from([3, 4])) };
        assert_eq!(&*Subset::rc_slice_into_inner(unchecked_rc), &[3, 4]);
        // SAFETY: 5 and 6 are both > 0.
        let unchecked_atomic =
            unsafe { Subset::<Gt0, i32>::from_arc_slice_unchecked(Arc::from([5, 6])) };
        assert_eq!(&*Subset::arc_slice_into_inner(unchecked_atomic), &[5, 6]);
    }
}
