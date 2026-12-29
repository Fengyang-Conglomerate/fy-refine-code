//! Layout-transparent zero-copy type cast abstraction ([`TransparentCast`] × [`TransparentBiject`] × [`Cast`], with native `?Sized` carrier support).
//!
//! Whenever a source type `Src` and target type `Dst` share **identical memory layout and fat-pointer metadata**,
//! **bit-exact domain inclusion (zero bit modification)**, and **equivalent drop semantics**,
//! the unified dispatcher [`Cast<C>`] converts values, shared references (including `?Sized`), slices, fixed-size arrays,
//! and `alloc` containers (`Vec` / `Cow<[_]>` / `Box` / `Rc` / `Arc`, with `?Sized` support for smart pointers) safely with zero copies and zero reallocations:
//!
//! - **One-way safe casts ([`TransparentCast<Src>`])**: e.g., `[Subset<P, T>] -> [T]` ([`IntoInner`]),
//!   `[Subset<P2, Subset<P1, T>>] -> [T]` ([`IntoBase`]),
//!   `[Subset<AndFork<P, Q>, T>] -> [Subset<P, T>]` / `Vec<Subset<AndFork<P, Q>, T>> -> Vec<Subset<P, T>>` /
//!   `Box<Subset<AndFork<P, Q>, str>> -> Box<Subset<P, str>>` ([`PromiseDropSecond`]),
//!   `Vec<Subset<P, T>> -> Vec<Subset<OrFork<P, Q>, T>>` ([`PromiseRelaxOrSecond`]),
//!   as well as arbitrary multi-step chains via [`Then`] (`then!`) and lifted slices / multidimensional arrays via [`MapSlice`] / [`MapArray`];
//! - **Bidirectional isomorphisms ([`TransparentBiject<Src>`])**: additionally unlock `&mut` / `&mut [T]` / `&mut [T; N]` statically,
//!   such as [`PromiseSwapAnd`], [`PromiseSwapOr`], [`PromiseSwapNested`], [`PromiseNestFirstInner`],
//!   [`PromiseFlattenInnerFirst`], [`UnwrapElemSlice`] / [`WrapElemSlice`], and [`UnwrapElemArray`] / [`WrapElemArray`];
//! - **Compile-time layout firewall**: every `Sized` path in [`Cast<C>`] enforces an inline `const` assertion
//!   verifying `size_of::<Src>() == size_of::<C::Dst>()` and `align_of::<Src>() == align_of::<C::Dst>()`,
//!   catching erroneous downstream `unsafe impl TransparentCast` implementations at monomorphization time.

#[cfg(feature = "alloc")]
use alloc::borrow::Cow;
#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::rc::Rc;
#[cfg(feature = "alloc")]
use alloc::sync::Arc;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use core::mem::ManuallyDrop;

use crate::func::branch::{AndThen, AndThenHeld};
use crate::func::iter::{AllBytes, AllElems};
use crate::func::logic::{AndFork, OrFork};
use crate::func::subset::{
    IntoBase, IntoInner, IntoProof, PromiseDropFirst, PromiseDropInner, PromiseDropSecond,
    PromiseFlattenInnerFirst, PromiseFlattenOuterFirst, PromiseFlattenThenInnerFirst,
    PromiseFlattenThenOuterFirst, PromiseNestFirstInner, PromiseNestSecondInner,
    PromiseRelaxOrFirst, PromiseRelaxOrSecond, PromiseSwapAnd, PromiseSwapNested, PromiseSwapOr,
    PromiseToAndThen,
};
use crate::func::wire::single::{Id, Then};
use crate::pure::pred::PredOnView;
use crate::pure::ty::{HasBase, sealed};
use crate::pure::view::HasView;
use crate::subset::Subset;
use crate::subset::exact::{CheckErr, HasTrace, OwnershipMode, Proof};

/// Layout-transparent one-way zero-copy safe cast contract (`Src -> Self::Dst`, supporting `?Sized`).
///
/// Uses the **operator type as `Self`** (matching [`PureFunc`](crate::pure::func::PureFunc)) to avoid Rust trait
/// coherence conflicts on multi-path widening (e.g., dropping the first vs. second conjunct of `AndFork<P, P>`)
/// and transitive composition ([`Then`]), while allowing downstream `#[repr(transparent)]` newtypes to gain full
/// slice, array, and heap-container zero-copy conversions from a single implementation.
///
/// # Safety
///
/// Implementors must uphold all five invariants:
/// 1. **Identical layout and metadata**: `Src` and `Self::Dst` have identical memory layout (`size_of` and `align_of`
///    match for `Sized` types; dynamic size, alignment, and fat-pointer metadata match for `?Sized` types). In
///    particular, when both are `Sized`, `[Src]` and `[Self::Dst]`, as well as `[Src; N]` and `[Self::Dst; N]`, have
///    identical layout.
/// 2. **Strict domain inclusion (bit-exact validity)**: every valid value of `Src`, when bit-reinterpreted as
///    `Self::Dst` without modifying any bits, satisfies all language-level validity invariants and type-level
///    safety/refinement invariants of `Self::Dst`.
/// 3. **Equivalent drop semantics**: dropping a value as `Self::Dst` has the exact same memory-safety and
///    resource-release semantics as dropping it as `Src` (no leaks, no double frees, no violated drop preconditions).
/// 4. **Faithful raw pointer reinterpretation**: [`Self::cast_ptr`] and [`Self::cast_ptr_mut`] must not dereference
///    their input pointer, must not panic or perform side effects, and must preserve address, provenance, and
///    fat-pointer metadata identically, changing only the pointee type.
/// 5. **One-way boundary**: this trait guarantees only `Src -> Self::Dst`, not the reverse; implement
///    [`TransparentBiject<Src>`] only when the reverse direction holds as well.
pub unsafe trait TransparentCast<Src: ?Sized> {
    /// Target type after zero-copy reinterpretation.
    type Dst: ?Sized;

    /// Reinterprets an immutable raw pointer to the target type with identical layout and metadata (without dereferencing).
    #[must_use]
    fn cast_ptr(ptr: *const Src) -> *const Self::Dst;

    /// Reinterprets a mutable raw pointer to the target type with identical layout and metadata (without dereferencing).
    #[must_use]
    fn cast_ptr_mut(ptr: *mut Src) -> *mut Self::Dst;
}

/// Layout-transparent bidirectional isomorphism contract (`Src <-> Self::Dst`, supporting `?Sized`), statically unlocking `&mut` / `&mut [T]` / `&mut [T; N]` zero-copy casts.
///
/// # Safety
///
/// In addition to all requirements of [`TransparentCast<Src>`], implementors must guarantee that **reverse domain
/// inclusion also holds**: every valid value of `Self::Dst`, when bit-reinterpreted back to `Src`, satisfies all
/// validity, safety, and refinement invariants of `Src`. Consequently, any safe writes or permutations performed
/// through `&mut Self::Dst` / `&mut [Self::Dst]` / `&mut [Self::Dst; N]` preserve the invariants of `Src` when the
/// borrow ends.
///
/// Calling `slice_mut` or `as_mut` with a one-way [`TransparentCast`] operator (such as [`PromiseDropSecond`] or
/// [`IntoInner`]) is rejected at compile time:
///
/// ```compile_fail,E0277
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::int::IsEven;
/// use fy_refine_core::func::logic::AndFork;
/// use fy_refine_core::func::subset::PromiseDropSecond;
/// use fy_refine_core::subset::Subset;
/// use fy_refine_core::subset::cast::Cast;
///
/// fn reject_one_way_slice_mut(
///     s: &mut [Subset<AndFork<Gt0, IsEven>, i32>],
/// ) -> &mut [Subset<Gt0, i32>] {
///     Cast::<PromiseDropSecond>::slice_mut(s)
/// }
/// ```
pub unsafe trait TransparentBiject<Src: ?Sized>: TransparentCast<Src> {}

/// Compile-time layout firewall asserting `size_of` and `align_of` equality at monomorphization time.
#[inline]
const fn assert_same_layout<Src, Dst>() {
    const {
        assert!(
            core::mem::size_of::<Src>() == core::mem::size_of::<Dst>(),
            "TransparentCast violated size_of equality"
        );
        assert!(
            core::mem::align_of::<Src>() == core::mem::align_of::<Dst>(),
            "TransparentCast violated align_of equality"
        );
    }
}

/// Unified zero-copy layout cast dispatcher (parameterized by operator `C`; all `no_std` `Sized` methods are `const fn`, and `as_ref`/`as_mut`/`boxed`/`rc`/`arc` natively support `?Sized`).
///
/// ```
/// use fy_refine_core::func::cmp::Gt0;
/// use fy_refine_core::func::int::IsEven;
/// use fy_refine_core::func::logic::AndFork;
/// use fy_refine_core::func::subset::{IntoInner, PromiseDropSecond, PromiseSwapAnd};
/// use fy_refine_core::func::wire::single::Then;
/// use fy_refine_core::subset::Subset;
/// use fy_refine_core::subset::cast::Cast;
///
/// let mut items = [
///     Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(4).expect("ok"),
///     Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(8).expect("ok"),
/// ];
/// let gt0_slice: &[Subset<Gt0, i32>] = Cast::<PromiseDropSecond>::slice(&items);
/// assert_eq!(Cast::<IntoInner>::slice(gt0_slice), &[4, 8]);
///
/// // Multi-step chains reuse `Then` directly (or `then!` via the facade crate)
/// let raw_slice: &[i32] = Cast::<Then<PromiseDropSecond, IntoInner>>::slice(&items);
/// assert_eq!(raw_slice, &[4, 8]);
///
/// // Bidirectional isomorphisms unlock mutable slice zero-copy casts
/// let swapped_mut: &mut [Subset<AndFork<IsEven, Gt0>, i32>] =
///     Cast::<PromiseSwapAnd>::slice_mut(&mut items);
/// swapped_mut.reverse();
/// assert_eq!(Cast::<IntoInner>::slice(&items), &[8, 4]);
/// ```
///
/// An unsound `unsafe impl TransparentCast` that violates size or alignment equality is rejected at compile time by
/// the inline `const` assertion:
///
/// ```compile_fail
/// use fy_refine_core::subset::cast::{Cast, TransparentCast};
///
/// struct BadSizeCast;
/// unsafe impl TransparentCast<u8> for BadSizeCast {
///     type Dst = u16;
///     fn cast_ptr(ptr: *const u8) -> *const u16 { ptr.cast() }
///     fn cast_ptr_mut(ptr: *mut u8) -> *mut u16 { ptr.cast() }
/// }
///
/// const _: u16 = Cast::<BadSizeCast>::val(1_u8);
/// ```
pub struct Cast<C>(PhantomData<fn() -> C>);

impl<C> fmt::Debug for Cast<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Cast")
            .field(&core::any::type_name::<C>())
            .finish()
    }
}

impl<C> Cast<C> {
    /// Zero-copy by-value cast: `Src -> C::Dst` (`const fn`).
    #[must_use]
    #[inline]
    pub const fn val<Src>(src: Src) -> C::Dst
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        let src = ManuallyDrop::new(src);
        assert_same_layout::<Src, C::Dst>();
        // SAFETY: `C: TransparentCast<Src>` guarantees identical layout, domain inclusion, and drop equivalence;
        // `ManuallyDrop` suppresses dropping `src`, while `ptr::read` moves unique ownership bitwise.
        unsafe { core::ptr::read((&raw const src).cast::<C::Dst>()) }
    }

    /// Zero-copy shared-reference cast: `&Src -> &C::Dst` (supports `Src: ?Sized` and `C::Dst: ?Sized`).
    #[must_use]
    #[inline]
    pub fn as_ref<Src: ?Sized>(src: &Src) -> &C::Dst
    where
        C: TransparentCast<Src>,
    {
        // SAFETY: `C: TransparentCast<Src>` guarantees layout, fat-pointer metadata, and domain inclusion,
        // and `cast_ptr` preserves address, provenance, and metadata.
        unsafe { &*C::cast_ptr(core::ptr::from_ref(src)) }
    }

    /// Zero-copy mutable-reference isomorphic cast: `&mut Src -> &mut C::Dst` (requires [`TransparentBiject`], supports `?Sized`).
    #[must_use]
    #[inline]
    pub fn as_mut<Src: ?Sized>(src: &mut Src) -> &mut C::Dst
    where
        C: TransparentBiject<Src>,
    {
        // SAFETY: `C: TransparentBiject<Src>` guarantees bidirectional domain equivalence, so any safe write during the borrow preserves `Src`'s invariants.
        unsafe { &mut *C::cast_ptr_mut(core::ptr::from_mut(src)) }
    }

    /// Zero-copy shared-slice cast: `&[Src] -> &[C::Dst]` (`const fn`).
    #[must_use]
    #[inline]
    pub const fn slice<Src>(src: &[Src]) -> &[C::Dst]
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<Src, C::Dst>();
        // SAFETY: `C: TransparentCast<Src>` guarantees `[Src]` and `[C::Dst]` share layout and every element is bit-valid.
        unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<C::Dst>(), src.len()) }
    }

    /// Zero-copy mutable-slice isomorphic cast: `&mut [Src] -> &mut [C::Dst]` (requires [`TransparentBiject`], `const fn`).
    #[must_use]
    #[inline]
    pub const fn slice_mut<Src>(src: &mut [Src]) -> &mut [C::Dst]
    where
        C: TransparentBiject<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<Src, C::Dst>();
        // SAFETY: `C: TransparentBiject<Src>` guarantees bidirectional equivalence, so element permutations and safe overwrites preserve `Src`'s invariants.
        unsafe { core::slice::from_raw_parts_mut(src.as_mut_ptr().cast::<C::Dst>(), src.len()) }
    }

    /// Zero-copy by-value fixed-size array cast: `[Src; N] -> [C::Dst; N]` (`const fn`).
    #[must_use]
    #[inline]
    pub const fn array<Src, const N: usize>(src: [Src; N]) -> [C::Dst; N]
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        let src = ManuallyDrop::new(src);
        assert_same_layout::<[Src; N], [C::Dst; N]>();
        // SAFETY: `[Src; N]` and `[C::Dst; N]` share layout and drop semantics with valid elements; `ManuallyDrop` prevents double drop.
        unsafe { core::ptr::read((&raw const src).cast::<[C::Dst; N]>()) }
    }

    /// Zero-copy shared fixed-size array reference cast: `&[Src; N] -> &[C::Dst; N]` (`const fn`).
    #[must_use]
    #[inline]
    pub const fn array_ref<Src, const N: usize>(src: &[Src; N]) -> &[C::Dst; N]
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<[Src; N], [C::Dst; N]>();
        // SAFETY: `[Src; N]` and `[C::Dst; N]` share identical layout and every element is bit-valid.
        unsafe { &*core::ptr::from_ref(src).cast::<[C::Dst; N]>() }
    }

    /// Zero-copy mutable fixed-size array reference isomorphic cast: `&mut [Src; N] -> &mut [C::Dst; N]` (requires [`TransparentBiject`], `const fn`).
    #[must_use]
    #[inline]
    pub const fn array_mut<Src, const N: usize>(src: &mut [Src; N]) -> &mut [C::Dst; N]
    where
        C: TransparentBiject<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<[Src; N], [C::Dst; N]>();
        // SAFETY: `C: TransparentBiject<Src>` guarantees element-wise bidirectional equivalence, preserving `Src`'s invariants across safe mutations.
        unsafe { &mut *core::ptr::from_mut(src).cast::<[C::Dst; N]>() }
    }

    /// Zero-reallocation `Box` cast: `Box<Src> -> Box<C::Dst>` (natively supports `Src: ?Sized` and `C::Dst: ?Sized`, e.g., `Box<Subset<AndFork<P, Q>, str>> -> Box<Subset<P, str>>`).
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn boxed<Src: ?Sized>(src: Box<Src>) -> Box<C::Dst>
    where
        C: TransparentCast<Src>,
    {
        let raw: *mut Src = Box::into_raw(src);
        // SAFETY: `Src` and `C::Dst` share layout, fat-pointer metadata, and drop semantics; `cast_ptr_mut` preserves provenance and metadata.
        unsafe { Box::from_raw(C::cast_ptr_mut(raw)) }
    }

    /// Zero-reallocation `Rc` cast: `Rc<Src> -> Rc<C::Dst>` (preserves reference counts; natively supports `?Sized`).
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn rc<Src: ?Sized>(src: Rc<Src>) -> Rc<C::Dst>
    where
        C: TransparentCast<Src>,
    {
        let raw: *const Src = Rc::into_raw(src);
        // SAFETY: `Rc::into_raw` / `Rc::from_raw` round-trip data pointers preserving reference counts; `Src` and `C::Dst` share layout, metadata, and drop semantics.
        unsafe { Rc::from_raw(C::cast_ptr(raw)) }
    }

    /// Zero-reallocation `Arc` cast: `Arc<Src> -> Arc<C::Dst>` (preserves atomic reference counts; natively supports `?Sized`).
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn arc<Src: ?Sized>(src: Arc<Src>) -> Arc<C::Dst>
    where
        C: TransparentCast<Src>,
    {
        let raw: *const Src = Arc::into_raw(src);
        // SAFETY: `Arc::into_raw` / `Arc::from_raw` round-trip data pointers preserving atomic reference counts; `Src` and `C::Dst` share layout, metadata, and drop semantics.
        unsafe { Arc::from_raw(C::cast_ptr(raw)) }
    }

    /// Zero-reallocation `Vec` cast: `Vec<Src> -> Vec<C::Dst>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn vec<Src>(src: Vec<Src>) -> Vec<C::Dst>
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<Src, C::Dst>();
        let mut src = ManuallyDrop::new(src);
        let len = src.len();
        let cap = src.capacity();
        let ptr = src.as_mut_ptr().cast::<C::Dst>();
        // SAFETY: `Src` and `C::Dst` have identical size, alignment, allocator layout, and drop semantics;
        // reading `len`/`cap` before `as_mut_ptr()` preserves unique mutable provenance, and `ManuallyDrop` prevents double free.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }

    /// Zero-copy / zero-reallocation `Cow` slice cast: `Cow<'a, [Src]> -> Cow<'a, [C::Dst]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn cow_slice<Src>(src: Cow<'_, [Src]>) -> Cow<'_, [C::Dst]>
    where
        C: TransparentCast<Src>,
        Src: Clone,
        C::Dst: Sized + Clone,
    {
        match src {
            Cow::Borrowed(s) => Cow::Borrowed(Self::slice(s)),
            Cow::Owned(v) => Cow::Owned(Self::vec(v)),
        }
    }

    /// Zero-reallocation boxed-slice cast: `Box<[Src]> -> Box<[C::Dst]>`.
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn boxed_slice<Src>(src: Box<[Src]>) -> Box<[C::Dst]>
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<Src, C::Dst>();
        let raw: *mut [Src] = Box::into_raw(src);
        // SAFETY: `[Src]` and `[C::Dst]` share element layout and slice length metadata; unique ownership transfers to the new `Box`.
        unsafe { Box::from_raw(raw as *mut [C::Dst]) }
    }

    /// Zero-reallocation `Rc` slice cast: `Rc<[Src]> -> Rc<[C::Dst]>` (preserves reference counts).
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn rc_slice<Src>(src: Rc<[Src]>) -> Rc<[C::Dst]>
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<Src, C::Dst>();
        let raw: *const [Src] = Rc::into_raw(src);
        // SAFETY: `[Src]` and `[C::Dst]` share element layout and slice length metadata; reference counts are preserved.
        unsafe { Rc::from_raw(raw as *const [C::Dst]) }
    }

    /// Zero-reallocation `Arc` slice cast: `Arc<[Src]> -> Arc<[C::Dst]>` (preserves atomic reference counts).
    #[cfg(feature = "alloc")]
    #[must_use]
    #[inline]
    pub fn arc_slice<Src>(src: Arc<[Src]>) -> Arc<[C::Dst]>
    where
        C: TransparentCast<Src>,
        C::Dst: Sized,
    {
        assert_same_layout::<Src, C::Dst>();
        let raw: *const [Src] = Arc::into_raw(src);
        // SAFETY: `[Src]` and `[C::Dst]` share element layout and slice length metadata; atomic reference counts are preserved.
        unsafe { Arc::from_raw(raw as *const [C::Dst]) }
    }
}

// ============================================================================
// 1. Generic combinators: `Id`, `Then<F, G>`, `MapSlice<C>`, `MapArray<C>`, and quantifier slice/array operators
// ============================================================================

// SAFETY: The identity map `Src -> Src` trivially preserves layout, metadata, domain, and drop semantics.
unsafe impl<Src: ?Sized> TransparentCast<Src> for Id {
    type Dst = Src;

    #[inline]
    fn cast_ptr(ptr: *const Src) -> *const Src {
        ptr
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Src) -> *mut Src {
        ptr
    }
}

// SAFETY: Identity is trivially bidirectional.
unsafe impl<Src: ?Sized> TransparentBiject<Src> for Id {}

// SAFETY: Layout identity, metadata preservation, domain inclusion, and drop equivalence are strictly transitive under composition.
unsafe impl<F, G, Src: ?Sized> TransparentCast<Src> for Then<F, G>
where
    F: TransparentCast<Src>,
    G: TransparentCast<F::Dst>,
{
    type Dst = G::Dst;

    #[inline]
    fn cast_ptr(ptr: *const Src) -> *const G::Dst {
        G::cast_ptr(F::cast_ptr(ptr))
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Src) -> *mut G::Dst {
        G::cast_ptr_mut(F::cast_ptr_mut(ptr))
    }
}

// SAFETY: Composing two bidirectional isomorphisms yields a bidirectional isomorphism.
unsafe impl<F, G, Src: ?Sized> TransparentBiject<Src> for Then<F, G>
where
    F: TransparentBiject<Src>,
    G: TransparentBiject<F::Dst>,
{
}

/// Slice-element lifting operator: lifts an element cast `C: Src -> Dst` to DST slices `[Src] -> [Dst]` (composable with `Then` / `UnwrapElemSlice` / `Box` / `Rc` / `Arc`).
pub struct MapSlice<C>(PhantomData<fn() -> C>);

impl<C> fmt::Debug for MapSlice<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MapSlice")
            .field(&core::any::type_name::<C>())
            .finish()
    }
}

// SAFETY: `[Src]` and `[C::Dst]` have identical element stride and slice length metadata; the `as` cast does not dereference and preserves address, provenance, and length.
unsafe impl<C, Src> TransparentCast<[Src]> for MapSlice<C>
where
    C: TransparentCast<Src>,
    C::Dst: Sized,
{
    type Dst = [C::Dst];

    #[inline]
    fn cast_ptr(ptr: *const [Src]) -> *const [C::Dst] {
        assert_same_layout::<Src, C::Dst>();
        ptr as *const [C::Dst]
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut [Src]) -> *mut [C::Dst] {
        assert_same_layout::<Src, C::Dst>();
        ptr as *mut [C::Dst]
    }
}

// SAFETY: Element-wise bidirectional isomorphism implies slice-level bidirectional isomorphism.
unsafe impl<C, Src> TransparentBiject<[Src]> for MapSlice<C>
where
    C: TransparentBiject<Src>,
    C::Dst: Sized,
{
}

/// Fixed-size array element lifting operator: lifts an element cast `C: Src -> Dst` to `[Src; N] -> [Dst; N]` (supports nested arrays and `Vec<[Src; N]>`).
pub struct MapArray<C>(PhantomData<fn() -> C>);

impl<C> fmt::Debug for MapArray<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MapArray")
            .field(&core::any::type_name::<C>())
            .finish()
    }
}

// SAFETY: Array layout is determined solely by element size, alignment, and length `N`; element-wise `TransparentCast` implies array-level `TransparentCast`.
unsafe impl<C, Src, const N: usize> TransparentCast<[Src; N]> for MapArray<C>
where
    C: TransparentCast<Src>,
    C::Dst: Sized,
{
    type Dst = [C::Dst; N];

    #[inline]
    fn cast_ptr(ptr: *const [Src; N]) -> *const [C::Dst; N] {
        assert_same_layout::<[Src; N], [C::Dst; N]>();
        ptr.cast()
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut [Src; N]) -> *mut [C::Dst; N] {
        assert_same_layout::<[Src; N], [C::Dst; N]>();
        ptr.cast()
    }
}

// SAFETY: Element-wise bidirectional isomorphism implies array-level bidirectional isomorphism.
unsafe impl<C, Src, const N: usize> TransparentBiject<[Src; N]> for MapArray<C>
where
    C: TransparentBiject<Src>,
    C::Dst: Sized,
{
}

/// Universal element-slice unwrapping operator: `Subset<AllElems<P>, [T]> <-> [Subset<P, T>]` (bidirectional isomorphism supporting `?Sized` `&` / `&mut` / `Box` / `Rc` / `Arc`).
#[derive(Debug)]
pub struct UnwrapElemSlice(());

// SAFETY: `Subset` is `#[repr(transparent)]` with no custom `Drop`; `AllElems<P>` is logically bi-equivalent to every slice element satisfying `P`.
unsafe impl<P: PredOnView<T>, T: HasView> TransparentCast<Subset<AllElems<P>, [T]>>
    for UnwrapElemSlice
{
    type Dst = [Subset<P, T>];

    #[inline]
    fn cast_ptr(ptr: *const Subset<AllElems<P>, [T]>) -> *const [Subset<P, T>] {
        ptr as *const [T] as *const [Subset<P, T>]
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AllElems<P>, [T]>) -> *mut [Subset<P, T>] {
        ptr as *mut [T] as *mut [Subset<P, T>]
    }
}

// SAFETY: Reverse direction `[Subset<P, T>] -> Subset<AllElems<P>, [T]>` holds identically.
unsafe impl<P: PredOnView<T>, T: HasView> TransparentBiject<Subset<AllElems<P>, [T]>>
    for UnwrapElemSlice
{
}

/// Universal element-slice wrapping operator: `[Subset<P, T>] <-> Subset<AllElems<P>, [T]>` (bidirectional isomorphism).
#[derive(Debug)]
pub struct WrapElemSlice(());

// SAFETY: Exact inverse of `UnwrapElemSlice` with identical layout, slice metadata, and domain.
unsafe impl<P: PredOnView<T>, T: HasView> TransparentCast<[Subset<P, T>]> for WrapElemSlice {
    type Dst = Subset<AllElems<P>, [T]>;

    #[inline]
    fn cast_ptr(ptr: *const [Subset<P, T>]) -> *const Subset<AllElems<P>, [T]> {
        ptr as *const [T] as *const Subset<AllElems<P>, [T]>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut [Subset<P, T>]) -> *mut Subset<AllElems<P>, [T]> {
        ptr as *mut [T] as *mut Subset<AllElems<P>, [T]>
    }
}

// SAFETY: Reverse direction holds identically.
unsafe impl<P: PredOnView<T>, T: HasView> TransparentBiject<[Subset<P, T>]> for WrapElemSlice {}

/// Universal byte-slice unwrapping operator: `Subset<AllBytes<P>, [u8]> <-> [Subset<P, u8>]` (bidirectional isomorphism).
#[derive(Debug)]
pub struct UnwrapByteSlice(());

// SAFETY: `Subset` is `#[repr(transparent)]`; `AllBytes<P>` on `[u8]` is strictly equivalent to every byte satisfying `P`.
unsafe impl<P: PredOnView<u8>> TransparentCast<Subset<AllBytes<P>, [u8]>> for UnwrapByteSlice {
    type Dst = [Subset<P, u8>];

    #[inline]
    fn cast_ptr(ptr: *const Subset<AllBytes<P>, [u8]>) -> *const [Subset<P, u8>] {
        ptr as *const [u8] as *const [Subset<P, u8>]
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AllBytes<P>, [u8]>) -> *mut [Subset<P, u8>] {
        ptr as *mut [u8] as *mut [Subset<P, u8>]
    }
}

// SAFETY: Reverse direction holds identically.
unsafe impl<P: PredOnView<u8>> TransparentBiject<Subset<AllBytes<P>, [u8]>> for UnwrapByteSlice {}

/// Universal byte-slice wrapping operator: `[Subset<P, u8>] <-> Subset<AllBytes<P>, [u8]>` (bidirectional isomorphism).
#[derive(Debug)]
pub struct WrapByteSlice(());

// SAFETY: Exact inverse of `UnwrapByteSlice` with identical layout, slice metadata, and domain.
unsafe impl<P: PredOnView<u8>> TransparentCast<[Subset<P, u8>]> for WrapByteSlice {
    type Dst = Subset<AllBytes<P>, [u8]>;

    #[inline]
    fn cast_ptr(ptr: *const [Subset<P, u8>]) -> *const Subset<AllBytes<P>, [u8]> {
        ptr as *const [u8] as *const Subset<AllBytes<P>, [u8]>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut [Subset<P, u8>]) -> *mut Subset<AllBytes<P>, [u8]> {
        ptr as *mut [u8] as *mut Subset<AllBytes<P>, [u8]>
    }
}

// SAFETY: Reverse direction holds identically.
unsafe impl<P: PredOnView<u8>> TransparentBiject<[Subset<P, u8>]> for WrapByteSlice {}

/// Universal fixed-size element-array unwrapping operator: `Subset<AllElems<P>, [T; N]> <-> [Subset<P, T>; N]` (bidirectional isomorphism).
#[derive(Debug)]
pub struct UnwrapElemArray(());

// SAFETY: `Subset` is `#[repr(transparent)]` with no custom `Drop`; `AllElems<P>` is bi-equivalent to every array element satisfying `P`.
unsafe impl<P: PredOnView<T>, T: HasView, const N: usize>
    TransparentCast<Subset<AllElems<P>, [T; N]>> for UnwrapElemArray
{
    type Dst = [Subset<P, T>; N];

    #[inline]
    fn cast_ptr(ptr: *const Subset<AllElems<P>, [T; N]>) -> *const [Subset<P, T>; N] {
        ptr.cast()
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AllElems<P>, [T; N]>) -> *mut [Subset<P, T>; N] {
        ptr.cast()
    }
}

// SAFETY: Reverse direction `[Subset<P, T>; N] -> Subset<AllElems<P>, [T; N]>` holds identically.
unsafe impl<P: PredOnView<T>, T: HasView, const N: usize>
    TransparentBiject<Subset<AllElems<P>, [T; N]>> for UnwrapElemArray
{
}

/// Universal fixed-size element-array wrapping operator: `[Subset<P, T>; N] <-> Subset<AllElems<P>, [T; N]>` (bidirectional isomorphism).
#[derive(Debug)]
pub struct WrapElemArray(());

// SAFETY: Exact inverse of `UnwrapElemArray` with identical layout and domain.
unsafe impl<P: PredOnView<T>, T: HasView, const N: usize> TransparentCast<[Subset<P, T>; N]>
    for WrapElemArray
{
    type Dst = Subset<AllElems<P>, [T; N]>;

    #[inline]
    fn cast_ptr(ptr: *const [Subset<P, T>; N]) -> *const Subset<AllElems<P>, [T; N]> {
        ptr.cast()
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut [Subset<P, T>; N]) -> *mut Subset<AllElems<P>, [T; N]> {
        ptr.cast()
    }
}

// SAFETY: Reverse direction holds identically.
unsafe impl<P: PredOnView<T>, T: HasView, const N: usize> TransparentBiject<[Subset<P, T>; N]>
    for WrapElemArray
{
}

/// Universal fixed-size byte-array unwrapping operator: `Subset<AllBytes<P>, [u8; N]> <-> [Subset<P, u8>; N]` (bidirectional isomorphism).
#[derive(Debug)]
pub struct UnwrapByteArray(());

// SAFETY: `Subset` is `#[repr(transparent)]`; `AllBytes<P>` on `[u8; N]` is strictly equivalent to every byte satisfying `P`.
unsafe impl<P: PredOnView<u8>, const N: usize> TransparentCast<Subset<AllBytes<P>, [u8; N]>>
    for UnwrapByteArray
{
    type Dst = [Subset<P, u8>; N];

    #[inline]
    fn cast_ptr(ptr: *const Subset<AllBytes<P>, [u8; N]>) -> *const [Subset<P, u8>; N] {
        ptr.cast()
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AllBytes<P>, [u8; N]>) -> *mut [Subset<P, u8>; N] {
        ptr.cast()
    }
}

// SAFETY: Reverse direction holds identically.
unsafe impl<P: PredOnView<u8>, const N: usize> TransparentBiject<Subset<AllBytes<P>, [u8; N]>>
    for UnwrapByteArray
{
}

/// Universal fixed-size byte-array wrapping operator: `[Subset<P, u8>; N] <-> Subset<AllBytes<P>, [u8; N]>` (bidirectional isomorphism).
#[derive(Debug)]
pub struct WrapByteArray(());

// SAFETY: Exact inverse of `UnwrapByteArray` with identical layout and domain.
unsafe impl<P: PredOnView<u8>, const N: usize> TransparentCast<[Subset<P, u8>; N]>
    for WrapByteArray
{
    type Dst = Subset<AllBytes<P>, [u8; N]>;

    #[inline]
    fn cast_ptr(ptr: *const [Subset<P, u8>; N]) -> *const Subset<AllBytes<P>, [u8; N]> {
        ptr.cast()
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut [Subset<P, u8>; N]) -> *mut Subset<AllBytes<P>, [u8; N]> {
        ptr.cast()
    }
}

// SAFETY: Reverse direction holds identically.
unsafe impl<P: PredOnView<u8>, const N: usize> TransparentBiject<[Subset<P, u8>; N]>
    for WrapByteArray
{
}

// ============================================================================
// 2. Zero-copy contracts for existing `func::subset` peeling and promise operators (all natively `?Sized`)
// ============================================================================

// SAFETY: `Subset<P, T>` is `#[repr(transparent)]` with no custom `Drop`; layout and fat-pointer metadata match `T`.
unsafe impl<P: PredOnView<T>, T: ?Sized + HasView> TransparentCast<Subset<P, T>> for IntoInner {
    type Dst = T;

    #[inline]
    fn cast_ptr(ptr: *const Subset<P, T>) -> *const T {
        ptr as *const T
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<P, T>) -> *mut T {
        ptr as *mut T
    }
}

// SAFETY: `HasBase` is sealed; `C` and `C::Base` differ only by finitely many transparent `Subset` wrappers with no custom `Drop`, supporting `?Sized`.
unsafe impl<C: ?Sized + HasBase> TransparentCast<C> for IntoBase {
    type Dst = C::Base;

    #[inline]
    fn cast_ptr(ptr: *const C) -> *const C::Base {
        <C as sealed::Sealed>::raw_ptr_to_base(ptr)
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut C) -> *mut C::Base {
        <C as sealed::Sealed>::raw_mut_ptr_to_base(ptr)
    }
}

// SAFETY: `CheckErr<P, T, M>` is a `#[repr(transparent)]` newtype wrapper around `Proof<P, T, M>` with no custom `Drop`.
unsafe impl<P: HasTrace, T: ?Sized + HasView, M: OwnershipMode<T>>
    TransparentCast<CheckErr<P, T, M>> for IntoProof
{
    type Dst = Proof<P, T, M>;

    #[inline]
    fn cast_ptr(ptr: *const CheckErr<P, T, M>) -> *const Proof<P, T, M> {
        ptr.cast()
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut CheckErr<P, T, M>) -> *mut Proof<P, T, M> {
        ptr.cast()
    }
}

// SAFETY: Subset evaluation consistency implies `Q` holds on `T::View`; both layers are transparent wrappers supporting `?Sized`.
unsafe impl<Q, P, T> TransparentCast<Subset<Q, Subset<P, T>>> for PromiseDropInner
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>> + PredOnView<T>,
{
    type Dst = Subset<Q, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, Subset<P, T>>) -> *const Subset<Q, T> {
        ptr as *const Subset<P, T> as *const T as *const Subset<Q, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, Subset<P, T>>) -> *mut Subset<Q, T> {
        ptr as *mut Subset<P, T> as *mut T as *mut Subset<Q, T>
    }
}

// SAFETY: `AndFork<F, S>` implies `S`; single-layer transparent layout and fat-pointer metadata match.
unsafe impl<F, S, T> TransparentCast<Subset<AndFork<F, S>, T>> for PromiseDropFirst
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T>,
    AndFork<F, S>: PredOnView<T>,
{
    type Dst = Subset<S, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndFork<F, S>, T>) -> *const Subset<S, T> {
        ptr as *const T as *const Subset<S, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndFork<F, S>, T>) -> *mut Subset<S, T> {
        ptr as *mut T as *mut Subset<S, T>
    }
}

// SAFETY: `AndFork<F, S>` implies `F`; single-layer transparent layout and fat-pointer metadata match.
unsafe impl<F, S, T> TransparentCast<Subset<AndFork<F, S>, T>> for PromiseDropSecond
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T>,
    AndFork<F, S>: PredOnView<T>,
{
    type Dst = Subset<F, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndFork<F, S>, T>) -> *const Subset<F, T> {
        ptr as *const T as *const Subset<F, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndFork<F, S>, T>) -> *mut Subset<F, T> {
        ptr as *mut T as *mut Subset<F, T>
    }
}

// SAFETY: Dependent conjunction `AndThen<P, Q>` implies the prerequisite promise `P` holds on `T::View`.
unsafe impl<P, Q, T> TransparentCast<Subset<AndThen<P, Q>, T>> for PromiseDropSecond
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Dst = Subset<P, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndThen<P, Q>, T>) -> *const Subset<P, T> {
        ptr as *const T as *const Subset<P, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndThen<P, Q>, T>) -> *mut Subset<P, T> {
        ptr as *mut T as *mut Subset<P, T>
    }
}

// SAFETY: `AndThenHeld<P, Q>` implies the prerequisite promise `P` holds on `T::View`.
unsafe impl<P, Q, T> TransparentCast<Subset<AndThenHeld<P, Q>, T>> for PromiseDropSecond
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Dst = Subset<P, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndThenHeld<P, Q>, T>) -> *const Subset<P, T> {
        ptr as *const T as *const Subset<P, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndThenHeld<P, Q>, T>) -> *mut Subset<P, T> {
        ptr as *mut T as *mut Subset<P, T>
    }
}

// SAFETY: `Q` implies `OrFork<P, Q>`; single-layer transparent layout and fat-pointer metadata match.
unsafe impl<P, Q, T> TransparentCast<Subset<Q, T>> for PromiseRelaxOrFirst<P>
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<T>,
{
    type Dst = Subset<OrFork<P, Q>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, T>) -> *const Subset<OrFork<P, Q>, T> {
        ptr as *const T as *const Subset<OrFork<P, Q>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, T>) -> *mut Subset<OrFork<P, Q>, T> {
        ptr as *mut T as *mut Subset<OrFork<P, Q>, T>
    }
}

// SAFETY: `Q` implies `OrFork<Q, P>`; single-layer transparent layout and fat-pointer metadata match.
unsafe impl<P, Q, T> TransparentCast<Subset<Q, T>> for PromiseRelaxOrSecond<P>
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<T>,
{
    type Dst = Subset<OrFork<Q, P>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, T>) -> *const Subset<OrFork<Q, P>, T> {
        ptr as *const T as *const Subset<OrFork<Q, P>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, T>) -> *mut Subset<OrFork<Q, P>, T> {
        ptr as *mut T as *mut Subset<OrFork<Q, P>, T>
    }
}

// SAFETY: `AndFork<F, S>` and `AndFork<S, F>` are strictly bi-equivalent for pure predicates, with identical transparent layout and metadata.
unsafe impl<F, S, T> TransparentCast<Subset<AndFork<F, S>, T>> for PromiseSwapAnd
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T>,
    AndFork<F, S>: PredOnView<T>,
{
    type Dst = Subset<AndFork<S, F>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndFork<F, S>, T>) -> *const Subset<AndFork<S, F>, T> {
        ptr as *const T as *const Subset<AndFork<S, F>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndFork<F, S>, T>) -> *mut Subset<AndFork<S, F>, T> {
        ptr as *mut T as *mut Subset<AndFork<S, F>, T>
    }
}

// SAFETY: Conjunction swap is a bidirectional logical equivalence.
unsafe impl<F, S, T> TransparentBiject<Subset<AndFork<F, S>, T>> for PromiseSwapAnd
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T>,
    AndFork<F, S>: PredOnView<T>,
{
}

// SAFETY: `OrFork<F, S>` and `OrFork<S, F>` are strictly bi-equivalent for pure predicates.
unsafe impl<F, S, T> TransparentCast<Subset<OrFork<F, S>, T>> for PromiseSwapOr
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T>,
    OrFork<F, S>: PredOnView<T>,
{
    type Dst = Subset<OrFork<S, F>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<OrFork<F, S>, T>) -> *const Subset<OrFork<S, F>, T> {
        ptr as *const T as *const Subset<OrFork<S, F>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<OrFork<F, S>, T>) -> *mut Subset<OrFork<S, F>, T> {
        ptr as *mut T as *mut Subset<OrFork<S, F>, T>
    }
}

// SAFETY: Disjunction swap is a bidirectional logical equivalence.
unsafe impl<F, S, T> TransparentBiject<Subset<OrFork<F, S>, T>> for PromiseSwapOr
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T>,
    OrFork<F, S>: PredOnView<T>,
{
}

// SAFETY: Swapping two independent nested layers is strictly bi-equivalent under subset evaluation consistency.
unsafe impl<Q, P, T> TransparentCast<Subset<Q, Subset<P, T>>> for PromiseSwapNested
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
{
    type Dst = Subset<P, Subset<Q, T>>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, Subset<P, T>>) -> *const Subset<P, Subset<Q, T>> {
        ptr as *const Subset<P, T> as *const T as *const Subset<Q, T>
            as *const Subset<P, Subset<Q, T>>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, Subset<P, T>>) -> *mut Subset<P, Subset<Q, T>> {
        ptr as *mut Subset<P, T> as *mut T as *mut Subset<Q, T> as *mut Subset<P, Subset<Q, T>>
    }
}

// SAFETY: Swapping two independent nested layers is bidirectionally equivalent.
unsafe impl<Q, P, T> TransparentBiject<Subset<Q, Subset<P, T>>> for PromiseSwapNested
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
{
}

// SAFETY: `AndFork<F, S>` and `Subset<S, Subset<F, T>>` are strictly bi-equivalent under subset evaluation consistency.
unsafe impl<F, S, T> TransparentCast<Subset<AndFork<F, S>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T> + PredOnView<Subset<F, T>>,
    AndFork<F, S>: PredOnView<T>,
{
    type Dst = Subset<S, Subset<F, T>>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndFork<F, S>, T>) -> *const Subset<S, Subset<F, T>> {
        ptr as *const T as *const Subset<F, T> as *const Subset<S, Subset<F, T>>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndFork<F, S>, T>) -> *mut Subset<S, Subset<F, T>> {
        ptr as *mut T as *mut Subset<F, T> as *mut Subset<S, Subset<F, T>>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<F, S, T> TransparentBiject<Subset<AndFork<F, S>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    F: PredOnView<T>,
    S: PredOnView<T> + PredOnView<Subset<F, T>>,
    AndFork<F, S>: PredOnView<T>,
{
}

// SAFETY: Dependent conjunction `AndThen<P, Q>` and `Subset<Q, Subset<P, T>>` are strictly bi-equivalent.
unsafe impl<P, Q, T> TransparentCast<Subset<AndThen<P, Q>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Dst = Subset<Q, Subset<P, T>>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndThen<P, Q>, T>) -> *const Subset<Q, Subset<P, T>> {
        ptr as *const T as *const Subset<P, T> as *const Subset<Q, Subset<P, T>>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndThen<P, Q>, T>) -> *mut Subset<Q, Subset<P, T>> {
        ptr as *mut T as *mut Subset<P, T> as *mut Subset<Q, Subset<P, T>>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<P, Q, T> TransparentBiject<Subset<AndThen<P, Q>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
}

// SAFETY: `AndThenHeld<P, Q>` and `Subset<Q, Subset<P, T>>` are strictly bi-equivalent.
unsafe impl<P, Q, T> TransparentCast<Subset<AndThenHeld<P, Q>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Dst = Subset<Q, Subset<P, T>>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndThenHeld<P, Q>, T>) -> *const Subset<Q, Subset<P, T>> {
        ptr as *const T as *const Subset<P, T> as *const Subset<Q, Subset<P, T>>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndThenHeld<P, Q>, T>) -> *mut Subset<Q, Subset<P, T>> {
        ptr as *mut T as *mut Subset<P, T> as *mut Subset<Q, Subset<P, T>>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<P, Q, T> TransparentBiject<Subset<AndThenHeld<P, Q>, T>> for PromiseNestFirstInner
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
}

// SAFETY: `AndFork<F, S>` and `Subset<F, Subset<S, T>>` are strictly bi-equivalent under subset evaluation consistency.
unsafe impl<F, S, T> TransparentCast<Subset<AndFork<F, S>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    S: PredOnView<T>,
    F: PredOnView<T> + PredOnView<Subset<S, T>>,
    AndFork<F, S>: PredOnView<T>,
{
    type Dst = Subset<F, Subset<S, T>>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndFork<F, S>, T>) -> *const Subset<F, Subset<S, T>> {
        ptr as *const T as *const Subset<S, T> as *const Subset<F, Subset<S, T>>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndFork<F, S>, T>) -> *mut Subset<F, Subset<S, T>> {
        ptr as *mut T as *mut Subset<S, T> as *mut Subset<F, Subset<S, T>>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<F, S, T> TransparentBiject<Subset<AndFork<F, S>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    S: PredOnView<T>,
    F: PredOnView<T> + PredOnView<Subset<S, T>>,
    AndFork<F, S>: PredOnView<T>,
{
}

// SAFETY: When `P` and `Q` are consistent across subsets, `AndThen<P, Q>` and `Subset<P, Subset<Q, T>>` are strictly bi-equivalent.
unsafe impl<P, Q, T> TransparentCast<Subset<AndThen<P, Q>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Dst = Subset<P, Subset<Q, T>>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndThen<P, Q>, T>) -> *const Subset<P, Subset<Q, T>> {
        ptr as *const T as *const Subset<Q, T> as *const Subset<P, Subset<Q, T>>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndThen<P, Q>, T>) -> *mut Subset<P, Subset<Q, T>> {
        ptr as *mut T as *mut Subset<Q, T> as *mut Subset<P, Subset<Q, T>>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<P, Q, T> TransparentBiject<Subset<AndThen<P, Q>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
}

// SAFETY: When `P` and `Q` are consistent across subsets, `AndThenHeld<P, Q>` and `Subset<P, Subset<Q, T>>` are strictly bi-equivalent.
unsafe impl<P, Q, T> TransparentCast<Subset<AndThenHeld<P, Q>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    type Dst = Subset<P, Subset<Q, T>>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndThenHeld<P, Q>, T>) -> *const Subset<P, Subset<Q, T>> {
        ptr as *const T as *const Subset<Q, T> as *const Subset<P, Subset<Q, T>>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndThenHeld<P, Q>, T>) -> *mut Subset<P, Subset<Q, T>> {
        ptr as *mut T as *mut Subset<Q, T> as *mut Subset<P, Subset<Q, T>>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<P, Q, T> TransparentBiject<Subset<AndThenHeld<P, Q>, T>> for PromiseNestSecondInner
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    AndThenHeld<P, Q>: PredOnView<T>,
{
}

// SAFETY: Independent two-layer nesting `Subset<Q, Subset<P, T>>` and `Subset<AndFork<P, Q>, T>` are strictly bi-equivalent.
unsafe impl<Q, P, T> TransparentCast<Subset<Q, Subset<P, T>>> for PromiseFlattenInnerFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>> + PredOnView<T>,
{
    type Dst = Subset<AndFork<P, Q>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, Subset<P, T>>) -> *const Subset<AndFork<P, Q>, T> {
        ptr as *const Subset<P, T> as *const T as *const Subset<AndFork<P, Q>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, Subset<P, T>>) -> *mut Subset<AndFork<P, Q>, T> {
        ptr as *mut Subset<P, T> as *mut T as *mut Subset<AndFork<P, Q>, T>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<Q, P, T> TransparentBiject<Subset<Q, Subset<P, T>>> for PromiseFlattenInnerFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>> + PredOnView<T>,
{
}

// SAFETY: Independent two-layer nesting `Subset<Q, Subset<P, T>>` and `Subset<AndFork<Q, P>, T>` are strictly bi-equivalent.
unsafe impl<Q, P, T> TransparentCast<Subset<Q, Subset<P, T>>> for PromiseFlattenOuterFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>> + PredOnView<T>,
{
    type Dst = Subset<AndFork<Q, P>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, Subset<P, T>>) -> *const Subset<AndFork<Q, P>, T> {
        ptr as *const Subset<P, T> as *const T as *const Subset<AndFork<Q, P>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, Subset<P, T>>) -> *mut Subset<AndFork<Q, P>, T> {
        ptr as *mut Subset<P, T> as *mut T as *mut Subset<AndFork<Q, P>, T>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<Q, P, T> TransparentBiject<Subset<Q, Subset<P, T>>> for PromiseFlattenOuterFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>> + PredOnView<T>,
{
}

// SAFETY: Dependent two-layer nesting `Subset<Q, Subset<P, T>>` and `Subset<AndThen<P, Q>, T>` are strictly bi-equivalent.
unsafe impl<Q, P, T> TransparentCast<Subset<Q, Subset<P, T>>> for PromiseFlattenThenInnerFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Dst = Subset<AndThen<P, Q>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, Subset<P, T>>) -> *const Subset<AndThen<P, Q>, T> {
        ptr as *const Subset<P, T> as *const T as *const Subset<AndThen<P, Q>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, Subset<P, T>>) -> *mut Subset<AndThen<P, Q>, T> {
        ptr as *mut Subset<P, T> as *mut T as *mut Subset<AndThen<P, Q>, T>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<Q, P, T> TransparentBiject<Subset<Q, Subset<P, T>>> for PromiseFlattenThenInnerFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
    AndThen<P, Q>: PredOnView<T>,
{
}

// SAFETY: When `P` and `Q` are consistent across subsets, `Subset<Q, Subset<P, T>>` and `Subset<AndThen<Q, P>, T>` are strictly bi-equivalent.
unsafe impl<Q, P, T> TransparentCast<Subset<Q, Subset<P, T>>> for PromiseFlattenThenOuterFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<Subset<P, T>> + PredOnView<T>,
    AndThen<Q, P>: PredOnView<T>,
{
    type Dst = Subset<AndThen<Q, P>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<Q, Subset<P, T>>) -> *const Subset<AndThen<Q, P>, T> {
        ptr as *const Subset<P, T> as *const T as *const Subset<AndThen<Q, P>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<Q, Subset<P, T>>) -> *mut Subset<AndThen<Q, P>, T> {
        ptr as *mut Subset<P, T> as *mut T as *mut Subset<AndThen<Q, P>, T>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<Q, P, T> TransparentBiject<Subset<Q, Subset<P, T>>> for PromiseFlattenThenOuterFirst
where
    T: ?Sized + HasView,
    P: PredOnView<T> + PredOnView<Subset<Q, T>>,
    Q: PredOnView<Subset<P, T>> + PredOnView<T>,
    AndThen<Q, P>: PredOnView<T>,
{
}

// SAFETY: `AndThenHeld<P, Q>` and `AndThen<P, Q>` have identical logical semantics.
unsafe impl<P, Q, T> TransparentCast<Subset<AndThenHeld<P, Q>, T>> for PromiseToAndThen
where
    T: ?Sized + HasView,
    AndThenHeld<P, Q>: PredOnView<T>,
    AndThen<P, Q>: PredOnView<T>,
{
    type Dst = Subset<AndThen<P, Q>, T>;

    #[inline]
    fn cast_ptr(ptr: *const Subset<AndThenHeld<P, Q>, T>) -> *const Subset<AndThen<P, Q>, T> {
        ptr as *const T as *const Subset<AndThen<P, Q>, T>
    }

    #[inline]
    fn cast_ptr_mut(ptr: *mut Subset<AndThenHeld<P, Q>, T>) -> *mut Subset<AndThen<P, Q>, T> {
        ptr as *mut T as *mut Subset<AndThen<P, Q>, T>
    }
}

// SAFETY: Bidirectionally equivalent as above.
unsafe impl<P, Q, T> TransparentBiject<Subset<AndThenHeld<P, Q>, T>> for PromiseToAndThen
where
    T: ?Sized + HasView,
    AndThenHeld<P, Q>: PredOnView<T>,
    AndThen<P, Q>: PredOnView<T>,
{
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use crate::func::branch::AndThen;
    use crate::func::cmp::{Ge0, Gt0, InRangeClosedClosed, Lt0};
    use crate::func::constant::{Const, U8};
    use crate::func::index::Index;
    use crate::func::int::IsEven;
    use crate::func::iter::{AllBytes, AllElems};
    use crate::func::len::{IsNonEmpty, LenLe};
    use crate::func::logic::{AndFork, OrFork};
    use crate::func::subset::{
        IntoBase, IntoInner, IntoProof, PromiseDropFirst, PromiseDropInner, PromiseDropSecond,
        PromiseFlattenInnerFirst, PromiseFlattenOuterFirst, PromiseFlattenThenInnerFirst,
        PromiseFlattenThenOuterFirst, PromiseNestFirstInner, PromiseNestSecondInner,
        PromiseRelaxOrFirst, PromiseRelaxOrSecond, PromiseSwapAnd, PromiseSwapNested,
        PromiseSwapOr, PromiseToAndThen,
    };
    use crate::func::wire::single::{ByRef, Id, Then};
    use crate::pure::view::HasView;
    use crate::subset::Subset;
    use crate::subset::exact::{CheckErr, Proof, Val};
    use crate::subset::float::{CanonicalF32, IntegerF32, RationalF32};

    use super::{
        Cast, MapArray, MapSlice, TransparentBiject, TransparentCast, UnwrapByteArray,
        UnwrapByteSlice, UnwrapElemArray, UnwrapElemSlice, WrapByteArray, WrapByteSlice,
        WrapElemArray, WrapElemSlice,
    };

    type AsciiByte = ByRef<InRangeClosedClosed<Const<U8<0>>, Const<U8<127>>>>;
    type DepHeadGt0 = AndThen<IsNonEmpty, Then<Index<0>, Gt0>>;
    type DepHeadNested = Subset<Then<Index<0>, Gt0>, Subset<IsNonEmpty, [i32; 2]>>;
    type WidenAllElems = Then<UnwrapElemSlice, Then<MapSlice<PromiseDropSecond>, WrapElemSlice>>;
    type SwapAllElems = Then<UnwrapElemSlice, Then<MapSlice<PromiseSwapAnd>, WrapElemSlice>>;
    type AllPosEvenSlice = Subset<AllElems<AndFork<Gt0, IsEven>>, [i32]>;

    #[repr(transparent)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct PosNum(Subset<Gt0, i32>);
    struct UnwrapPosNum;
    // SAFETY: `PosNum` is a `#[repr(transparent)]` newtype with no custom `Drop`, strictly bijective to `Subset<Gt0, i32>`.
    unsafe impl TransparentCast<PosNum> for UnwrapPosNum {
        type Dst = Subset<Gt0, i32>;
        fn cast_ptr(ptr: *const PosNum) -> *const Subset<Gt0, i32> {
            ptr.cast()
        }
        fn cast_ptr_mut(ptr: *mut PosNum) -> *mut Subset<Gt0, i32> {
            ptr.cast()
        }
    }
    // SAFETY: Bidirectional isomorphism.
    unsafe impl TransparentBiject<PosNum> for UnwrapPosNum {}

    #[derive(Debug)]
    struct DropWatch<'a>(&'a Cell<usize>);
    impl Drop for DropWatch<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get().saturating_add(1));
        }
    }
    #[repr(transparent)]
    #[derive(Debug)]
    struct DropWatchView<'a>(DropWatch<'a>);
    // SAFETY: Immutable opaque view exposing no interior mutability.
    unsafe impl HasView for DropWatchView<'_> {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Transparent wrapper.
    unsafe impl<'a> HasView for DropWatch<'a> {
        type View = DropWatchView<'a>;
        fn view(&self) -> &DropWatchView<'a> {
            // SAFETY: `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<DropWatchView<'a>>() }
        }
    }

    #[test]
    fn cast_slice_array_logic_and_float_lattice_work() {
        // 1. `[Subset<AndFork<P, Q>, T>] -> [Subset<P, T>] / [Subset<Q, T>]` and multi-step `Then` (all `const fn`)
        type Three = AndFork<Gt0, AndFork<IsEven, Ge0>>;
        const THREE_ARR: [Subset<Three, i32>; 2] = {
            // SAFETY: 4 and 8 are > 0, even, and >= 0.
            unsafe { Subset::from_array_unchecked([4, 8]) }
        };
        const EVEN_SLICE: &[Subset<IsEven, i32>] =
            Cast::<Then<PromiseDropFirst, PromiseDropSecond>>::slice(&THREE_ARR);
        const RAW_FROM_THREE: &[i32] =
            Cast::<Then<PromiseDropFirst, Then<PromiseDropSecond, IntoInner>>>::slice(&THREE_ARR);
        assert_eq!(Cast::<IntoInner>::slice(EVEN_SLICE), &[4, 8]);
        assert_eq!(RAW_FROM_THREE, &[4, 8]);

        // 2. Three-tier float lattice zero-copy slice unwrapping: `&[IntegerF32]` -> `&[RationalF32]` -> `&[CanonicalF32]` -> `&[f32]`
        let ints: [IntegerF32; 2] = [
            IntegerF32::try_from_val(
                RationalF32::try_from_val(CanonicalF32::try_from_val(2.0).expect("c")).expect("r"),
            )
            .expect("i"),
            IntegerF32::try_from_val(
                RationalF32::try_from_val(CanonicalF32::try_from_val(6.0).expect("c")).expect("r"),
            )
            .expect("i"),
        ];
        let rats: &[RationalF32] = Cast::<IntoInner>::slice(&ints);
        let cans: &[CanonicalF32] = Cast::<Then<IntoInner, IntoInner>>::slice(&ints);
        let raw_f32: &[f32] = Cast::<IntoBase>::slice(&ints);
        assert_eq!(rats.len(), 2);
        assert_eq!(cans.len(), 2);
        assert_eq!(raw_f32, &[2.0, 6.0]);

        // 3. Disjunction relaxation, inner dropping, bidirectional swapping, and nesting/flattening (`slice_mut` / `array_mut` / `as_mut`)
        let mut pairs = [
            Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(4).expect("ok"),
            Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(10).expect("ok"),
        ];
        let relaxed_first: &[Subset<OrFork<Lt0, Gt0>, i32>] =
            Cast::<Then<PromiseDropSecond, PromiseRelaxOrFirst<Lt0>>>::slice(&pairs);
        let relaxed_second: &[Subset<OrFork<Gt0, Lt0>, i32>] =
            Cast::<Then<PromiseDropSecond, PromiseRelaxOrSecond<Lt0>>>::slice(&pairs);
        assert_eq!(Cast::<IntoInner>::slice(relaxed_first), &[4, 10]);
        assert_eq!(Cast::<IntoInner>::slice(relaxed_second), &[4, 10]);

        {
            let nested_mut: &mut [Subset<IsEven, Subset<Gt0, i32>>; 2] =
                Cast::<PromiseNestFirstInner>::array_mut(&mut pairs);
            let swapped_nested: &mut [Subset<Gt0, Subset<IsEven, i32>>; 2] =
                Cast::<PromiseSwapNested>::array_mut(nested_mut);
            let flat_outer: &mut [Subset<AndFork<Gt0, IsEven>, i32>; 2] =
                Cast::<PromiseFlattenOuterFirst>::array_mut(swapped_nested);
            flat_outer.reverse();
            let swapped_and: &mut [Subset<AndFork<IsEven, Gt0>, i32>] =
                Cast::<PromiseSwapAnd>::slice_mut(flat_outer);
            let back_and: &mut Subset<AndFork<Gt0, IsEven>, i32> =
                Cast::<PromiseSwapAnd>::as_mut(&mut swapped_and[0]);
            *back_and = Subset::try_from_val(12).expect("12");
        }
        assert_eq!(Cast::<IntoInner>::slice(&pairs), &[12, 4]);

        let nested_vals: [Subset<IsEven, Subset<Gt0, i32>>; 2] =
            Cast::<PromiseNestFirstInner>::array(pairs);
        let drop_inner_ref: &[Subset<IsEven, i32>] = Cast::<PromiseDropInner>::slice(&nested_vals);
        assert_eq!(Cast::<IntoInner>::slice(drop_inner_ref), &[12, 4]);
        let flat_inner: [Subset<AndFork<Gt0, IsEven>, i32>; 2] =
            Cast::<PromiseFlattenInnerFirst>::array(nested_vals);
        let nest_second: [Subset<Gt0, Subset<IsEven, i32>>; 2] =
            Cast::<PromiseNestSecondInner>::array(flat_inner);
        assert_eq!(Cast::<IntoBase>::array_ref(&nest_second), &[12, 4]);
    }

    #[test]
    fn cast_or_and_then_dst_and_quantifier_arrays_work() {
        // 1. `OrFork` swap, `AndThen` / `AndThenHeld`, `CheckErr -> Proof`, `Id`
        let mut ors = [
            Subset::<OrFork<Lt0, Gt0>, i32>::try_from_val(-3).expect("ok"),
            Subset::<OrFork<Lt0, Gt0>, i32>::try_from_val(5).expect("ok"),
        ];
        let ors_swapped: &mut [Subset<OrFork<Gt0, Lt0>, i32>] =
            Cast::<PromiseSwapOr>::slice_mut(&mut ors);
        assert_eq!(Cast::<IntoInner>::slice(ors_swapped), &[-3, 5]);
        assert_eq!(
            Cast::<Id>::slice(Cast::<IntoInner>::slice(ors_swapped)),
            &[-3, 5]
        );

        let mut deps = [
            Subset::<DepHeadGt0, [i32; 2]>::try_from_val([3, -1]).expect("ok"),
            Subset::<DepHeadGt0, [i32; 2]>::try_from_val([7, -2]).expect("ok"),
        ];
        let dep_first: &[Subset<IsNonEmpty, [i32; 2]>] = Cast::<PromiseDropSecond>::slice(&deps);
        assert_eq!(dep_first[0].as_inner()[0], 3);
        let dep_nested: &mut [DepHeadNested] = Cast::<PromiseNestFirstInner>::slice_mut(&mut deps);
        let dep_back: &mut [Subset<DepHeadGt0, [i32; 2]>] =
            Cast::<PromiseFlattenThenInnerFirst>::slice_mut(dep_nested);
        assert_eq!(dep_back[1].as_inner()[0], 7);

        let indep_then = [Subset::<AndThen<Gt0, IsEven>, i32>::try_from_val(6).expect("ok")];
        let indep_nest2 = Cast::<PromiseNestSecondInner>::array(indep_then);
        let indep_flat_o = Cast::<PromiseFlattenThenOuterFirst>::array(indep_nest2);
        assert_eq!(Cast::<IntoInner>::array(indep_flat_o), [6]);

        let held_proof = Subset::<AndThen<OrFork<Lt0, Gt0>, IsEven>, i32>::try_prove_val(8)
            .expect("ok")
            .into_branch();
        if let crate::subset::exact::OrBranch::Second(s) = held_proof {
            let held_arr = [s.promise_into_drop_first().into_subset()];
            let as_and_then = Cast::<PromiseToAndThen>::array(held_arr);
            assert_eq!(Cast::<IntoInner>::array(as_and_then), [8]);
        } else {
            panic!("expected Gt0 branch");
        }

        let errs: [CheckErr<_, i32, Val>; 2] = [
            Subset::<Gt0, i32>::try_from_val(-1).expect_err("err"),
            Subset::<Gt0, i32>::try_from_val(-2).expect_err("err"),
        ];
        let proofs: &[Proof<_, i32, Val>] = Cast::<IntoProof>::slice(&errs);
        assert_eq!((*proofs[0].as_inner(), *proofs[1].as_inner()), (-1, -2));

        // 2. `?Sized` DST shared and mutable zero-copy casts: widening `AllElems<AndFork<Gt0, IsEven>>` via 3-step chain
        let mut raw_evens = [4_i32, 8, 12];
        let all_pe: &mut AllPosEvenSlice = Subset::try_from_mut(&mut raw_evens[..]).expect("ok");
        let all_gt0: &Subset<AllElems<Gt0>, [i32]> = Cast::<WidenAllElems>::as_ref(&*all_pe);
        assert_eq!(all_gt0.as_inner(), &[4, 8, 12]);

        let all_ep_mut: &mut Subset<AllElems<AndFork<IsEven, Gt0>>, [i32]> =
            Cast::<SwapAllElems>::as_mut(all_pe);
        all_ep_mut.as_elem_slice_mut().reverse();
        assert_eq!(all_pe.as_inner(), &[12, 8, 4]);

        let mut raw_bytes = *b"ab";
        let all_b_mut: &mut Subset<AllBytes<AsciiByte>, [u8]> =
            Subset::try_from_mut(&mut raw_bytes[..]).expect("ok");
        let b_elems: &mut [Subset<AsciiByte, u8>] = Cast::<UnwrapByteSlice>::as_mut(all_b_mut);
        b_elems.swap(0, 1);
        let b_back: &mut Subset<AllBytes<AsciiByte>, [u8]> = Cast::<WrapByteSlice>::as_mut(b_elems);
        assert_eq!(Cast::<IntoBase>::as_ref(&*b_back), b"ba");

        let s_both: &Subset<AndFork<IsNonEmpty, LenLe<8>>, str> =
            Subset::try_from_ref("rust").expect("ok");
        let s_ne: &Subset<IsNonEmpty, str> = Cast::<PromiseDropSecond>::as_ref(s_both);
        assert_eq!(Cast::<IntoInner>::as_ref(s_ne), "rust");
    }

    #[test]
    fn cast_nested_arrays_downstream_newtype_and_drop_watch_work() {
        // 1. 2D nested arrays `MapArray` and `UnwrapElemArray` / `WrapElemArray` / `UnwrapByteArray` / `WrapByteArray`
        let mut grid: [[Subset<AndFork<Gt0, IsEven>, i32>; 2]; 2] = [
            [
                Subset::try_from_val(2).expect("ok"),
                Subset::try_from_val(4).expect("ok"),
            ],
            [
                Subset::try_from_val(6).expect("ok"),
                Subset::try_from_val(8).expect("ok"),
            ],
        ];
        let grid_gt0: &[[Subset<Gt0, i32>; 2]] = Cast::<MapArray<PromiseDropSecond>>::slice(&grid);
        assert_eq!(
            Cast::<MapArray<IntoInner>>::slice(grid_gt0),
            &[[2, 4], [6, 8]]
        );
        let grid_swapped: &mut [[Subset<AndFork<IsEven, Gt0>, i32>; 2]; 2] =
            Cast::<MapArray<PromiseSwapAnd>>::array_mut(&mut grid);
        grid_swapped[0].reverse();
        assert_eq!(
            Cast::<MapArray<IntoInner>>::array_ref(&grid),
            &[[4, 2], [6, 8]]
        );

        let all_arrs = [
            Subset::<AllElems<Gt0>, [i32; 2]>::try_from_val([1, 2]).expect("ok"),
            Subset::<AllElems<Gt0>, [i32; 2]>::try_from_val([3, 4]).expect("ok"),
        ];
        let unwrapped_elems: [[Subset<Gt0, i32>; 2]; 2] = Cast::<UnwrapElemArray>::array(all_arrs);
        let rewrapped_elems: [Subset<AllElems<Gt0>, [i32; 2]>; 2] =
            Cast::<WrapElemArray>::array(unwrapped_elems);
        assert_eq!(Cast::<IntoInner>::array(rewrapped_elems), [[1, 2], [3, 4]]);

        let mut byte_arrs = [
            Subset::<AllBytes<AsciiByte>, [u8; 2]>::try_from_val(*b"ab").expect("ok"),
            Subset::<AllBytes<AsciiByte>, [u8; 2]>::try_from_val(*b"cd").expect("ok"),
        ];
        let byte_mut: &mut [[Subset<AsciiByte, u8>; 2]] =
            Cast::<UnwrapByteArray>::slice_mut(&mut byte_arrs);
        byte_mut[0].reverse();
        let byte_back: &mut [Subset<AllBytes<AsciiByte>, [u8; 2]>] =
            Cast::<WrapByteArray>::slice_mut(byte_mut);
        assert_eq!(Cast::<IntoInner>::slice(byte_back), &[*b"ba", *b"cd"]);

        // 2. Downstream `#[repr(transparent)]` newtype gains full zero-copy casts from a single impl
        let mut nums = [
            PosNum(Subset::try_from_val(5).expect("ok")),
            PosNum(Subset::try_from_val(9).expect("ok")),
        ];
        assert_eq!(Cast::<Then<UnwrapPosNum, IntoInner>>::slice(&nums), &[5, 9]);
        let sub_mut: &mut [Subset<Gt0, i32>] = Cast::<UnwrapPosNum>::slice_mut(&mut nums);
        sub_mut.swap(0, 1);
        assert_eq!(Cast::<Then<UnwrapPosNum, IntoInner>>::val(nums[0]), 9);

        // 3. Custom `Drop` type via `Cast::val` has zero leaks and no double drops
        let drops = Cell::new(0_usize);
        {
            let sub = Subset::<
                crate::func::wire::single::Always<crate::func::logic::True>,
                DropWatch<'_>,
            >::try_from_val(DropWatch(&drops))
            .expect("ok");
            let raw: DropWatch<'_> = Cast::<IntoInner>::val(sub);
            assert_eq!(drops.get(), 0);
            drop(raw);
        }
        assert_eq!(drops.get(), 1);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn cast_alloc_containers_including_dst_box_rc_arc_and_cow_work() {
        use alloc::borrow::Cow;
        use alloc::boxed::Box;
        use alloc::rc::Rc;
        use alloc::sync::Arc;
        use alloc::vec;
        use alloc::vec::Vec;

        // 1. `Vec<Subset<AndFork<P, Q>, T>> -> Vec<Subset<P, T>> -> Vec<T>` (address-preserving, zero reallocation)
        let v: Vec<Subset<AndFork<Gt0, IsEven>, i32>> = vec![
            Subset::try_from_val(4).expect("ok"),
            Subset::try_from_val(8).expect("ok"),
        ];
        let v_ptr = v.as_ptr().cast::<i32>();
        let v_gt0: Vec<Subset<Gt0, i32>> = Cast::<PromiseDropSecond>::vec(v);
        assert_eq!(v_gt0.as_ptr().cast::<i32>(), v_ptr);
        let v_raw: Vec<i32> = Cast::<IntoInner>::vec(v_gt0);
        assert_eq!(v_raw.as_ptr(), v_ptr);
        assert_eq!(v_raw, vec![4, 8]);

        // 2. `Cow<[Subset<AndFork<P, Q>, T>]>` (zero-copy / zero-reallocation across both Borrowed and Owned)
        let sample = [Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(6).expect("ok")];
        let cow_b: Cow<'_, [Subset<Gt0, i32>]> =
            Cast::<PromiseDropSecond>::cow_slice(Cow::Borrowed(&sample[..]));
        assert!(matches!(cow_b, Cow::Borrowed(_)));
        assert_eq!(Cast::<IntoInner>::slice(&cow_b), &[6]);

        let owned_src = vec![Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(10).expect("ok")];
        let owned_ptr = owned_src.as_ptr().cast::<i32>();
        let cow_o: Cow<'_, [Subset<Gt0, i32>]> =
            Cast::<PromiseDropSecond>::cow_slice(Cow::Owned(owned_src));
        assert!(matches!(cow_o, Cow::Owned(_)));
        assert_eq!(cow_o.as_ptr().cast::<i32>(), owned_ptr);

        // 3. `Box` / `Rc` / `Arc` for sized values and `?Sized` DSTs (`str`, `[i32]`)
        let b_val = Box::new(Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(6).expect("ok"));
        let b_val_ptr = (&raw const *b_val).cast::<i32>();
        let b_gt0: Box<Subset<Gt0, i32>> = Cast::<PromiseDropSecond>::boxed(b_val);
        assert_eq!((&raw const *b_gt0).cast::<i32>(), b_val_ptr);
        assert_eq!(*b_gt0.as_inner(), 6);

        let b_str: Box<Subset<AndFork<IsNonEmpty, LenLe<8>>, str>> =
            Subset::try_from_box(Box::<str>::from("hello")).expect("ok");
        let b_str_ptr = b_str.as_inner().as_ptr();
        let b_str_ne: Box<Subset<IsNonEmpty, str>> = Cast::<PromiseDropSecond>::boxed(b_str);
        assert_eq!(b_str_ne.as_inner().as_ptr(), b_str_ptr);
        let b_str_raw: Box<str> = Cast::<IntoBase>::boxed(b_str_ne);
        assert_eq!(b_str_raw.as_ptr(), b_str_ptr);
        assert_eq!(&*b_str_raw, "hello");

        let rc_str: Rc<Subset<AndFork<IsNonEmpty, LenLe<8>>, str>> =
            Subset::try_from_rc(Rc::<str>::from("rc-hi")).expect("ok");
        let rc_str_clone = Rc::clone(&rc_str);
        let rc_str_le: Rc<Subset<LenLe<8>, str>> = Cast::<PromiseDropFirst>::rc(rc_str);
        assert_eq!(Rc::strong_count(&rc_str_le), 2);
        drop(rc_str_clone);
        assert_eq!(Rc::strong_count(&rc_str_le), 1);
        assert_eq!(rc_str_le.as_inner(), "rc-hi");

        let arc_str: Arc<Subset<AndFork<IsNonEmpty, LenLe<8>>, str>> =
            Subset::try_from_arc(Arc::<str>::from("arc-hi")).expect("ok");
        let arc_str_ne: Arc<Subset<IsNonEmpty, str>> = Cast::<PromiseDropSecond>::arc(arc_str);
        assert_eq!(arc_str_ne.as_inner(), "arc-hi");

        // 4. `Box<Subset<AllElems<AndFork<Gt0, IsEven>>, [i32]>> -> Box<Subset<AllElems<Gt0>, [i32]>>`
        let box_all: Box<AllPosEvenSlice> =
            Subset::try_from_box(vec![2, 4, 6].into_boxed_slice()).expect("ok");
        let box_all_ptr = box_all.as_inner().as_ptr();
        let box_gt0: Box<Subset<AllElems<Gt0>, [i32]>> = Cast::<WidenAllElems>::boxed(box_all);
        assert_eq!(box_gt0.as_inner().as_ptr(), box_all_ptr);
        assert_eq!(box_gt0.as_inner(), &[2, 4, 6]);

        // 5. `Box<[T]>` / `Rc<[T]>` / `Arc<[T]>` and 2D array `Vec<[T; 2]>`
        let bs: Box<[Subset<AndFork<Gt0, IsEven>, i32>]> = vec![
            Subset::try_from_val(2).expect("ok"),
            Subset::try_from_val(4).expect("ok"),
        ]
        .into_boxed_slice();
        let bs_ptr = bs.as_ptr().cast::<i32>();
        let boxed_slice_gt0: Box<[Subset<Gt0, i32>]> = Cast::<PromiseDropSecond>::boxed_slice(bs);
        assert_eq!(boxed_slice_gt0.as_ptr().cast::<i32>(), bs_ptr);

        let rcs: Rc<[Subset<AndFork<Gt0, IsEven>, i32>]> =
            Rc::from([Subset::try_from_val(6).expect("ok")]);
        let rcs_gt0: Rc<[Subset<Gt0, i32>]> = Cast::<PromiseDropSecond>::rc_slice(rcs);
        assert_eq!(Cast::<IntoInner>::slice(&rcs_gt0), &[6]);

        let arcs: Arc<[Subset<AndFork<Gt0, IsEven>, i32>]> =
            Arc::from([Subset::try_from_val(8).expect("ok")]);
        let arcs_gt0: Arc<[Subset<Gt0, i32>]> = Cast::<PromiseDropSecond>::arc_slice(arcs);
        assert_eq!(Cast::<IntoInner>::slice(&arcs_gt0), &[8]);

        let vec_arr: Vec<[Subset<AndFork<Gt0, IsEven>, i32>; 2]> = vec![[
            Subset::try_from_val(2).expect("ok"),
            Subset::try_from_val(4).expect("ok"),
        ]];
        let vec_raw: Vec<[i32; 2]> = Cast::<MapArray<IntoInner>>::vec(vec_arr);
        assert_eq!(vec_raw, vec![[2, 4]]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn cast_ptr_and_ptr_mut_cover_all_operators_under_miri() {
        use alloc::boxed::Box;
        use alloc::format;

        type PosEven = AndFork<Gt0, IsEven>;

        // 1. Generic combinators `Id` / `MapArray` / `Unwrap*Array` / `Wrap*Array` / `IntoProof` via `as_ref` / `as_mut` / `boxed`
        let mut num = 6_i32;
        assert_eq!(*Cast::<Id>::as_ref(&num), 6);
        *Cast::<Id>::as_mut(&mut num) = 8;
        assert_eq!(num, 8);

        let mut arr2 = [
            Subset::<PosEven, i32>::try_from_val(2).expect("ok"),
            Subset::<PosEven, i32>::try_from_val(4).expect("ok"),
        ];
        assert_eq!(Cast::<MapArray<IntoInner>>::as_ref(&arr2), &[2, 4]);
        Cast::<MapArray<PromiseSwapAnd>>::as_mut(&mut arr2).reverse();
        assert_eq!(Cast::<IntoInner>::slice(&arr2), &[4, 2]);

        let mut all_arr = Subset::<AllElems<Gt0>, [i32; 2]>::try_from_val([3, 5]).expect("ok");
        assert_eq!(
            Cast::<IntoInner>::slice(Cast::<UnwrapElemArray>::as_ref(&all_arr)),
            &[3, 5]
        );
        let arr_elems_mut = Cast::<UnwrapElemArray>::as_mut(&mut all_arr);
        arr_elems_mut.reverse();
        assert_eq!(
            Cast::<WrapElemArray>::as_ref(&*arr_elems_mut).as_inner(),
            &[5, 3]
        );
        assert_eq!(
            Cast::<WrapElemArray>::as_mut(arr_elems_mut).as_inner(),
            &[5, 3]
        );

        let mut byte_arr =
            Subset::<AllBytes<AsciiByte>, [u8; 2]>::try_from_val(*b"xy").expect("ok");
        assert_eq!(
            Cast::<IntoInner>::slice(Cast::<UnwrapByteArray>::as_ref(&byte_arr)),
            b"xy"
        );
        let byte_elems_mut = Cast::<UnwrapByteArray>::as_mut(&mut byte_arr);
        byte_elems_mut.reverse();
        assert_eq!(
            Cast::<WrapByteArray>::as_ref(&*byte_elems_mut).as_inner(),
            b"yx"
        );
        assert_eq!(
            Cast::<WrapByteArray>::as_mut(byte_elems_mut).as_inner(),
            b"yx"
        );

        let err_val = Subset::<Gt0, i32>::try_from_val(-9).expect_err("err");
        assert_eq!(*Cast::<IntoProof>::as_ref(&err_val).as_inner(), -9);
        assert_eq!(*Cast::<IntoProof>::boxed(Box::new(err_val)).as_inner(), -9);

        // `IntoInner` `cast_ptr_mut` (`Box<Subset<P, str>> -> Box<str>`) and `Debug` formatting
        let box_s: Box<Subset<IsNonEmpty, str>> =
            Subset::try_from_box(Box::<str>::from("cast")).expect("ok");
        assert_eq!(&*Cast::<IntoInner>::boxed(box_s), "cast");
        assert!(format!("{:?}", Cast::<IntoInner>(core::marker::PhantomData)).contains("Cast"));
        assert!(
            format!("{:?}", MapSlice::<IntoInner>(core::marker::PhantomData)).contains("MapSlice")
        );
        assert!(
            format!("{:?}", MapArray::<IntoInner>(core::marker::PhantomData)).contains("MapArray")
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn cast_ptr_and_ptr_mut_cover_promise_operators_under_miri() {
        use alloc::boxed::Box;

        type PosEven = AndFork<Gt0, IsEven>;

        let mut pe = Subset::<PosEven, i32>::try_from_val(10).expect("ok");
        assert_eq!(*Cast::<PromiseDropFirst>::as_ref(&pe).as_inner(), 10);
        assert_eq!(
            *Cast::<PromiseDropFirst>::boxed(Box::new(pe)).as_inner(),
            10
        );
        assert_eq!(*Cast::<PromiseDropSecond>::as_ref(&pe).as_inner(), 10);
        assert_eq!(
            *Cast::<PromiseDropSecond>::boxed(Box::new(pe)).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseRelaxOrFirst<Lt0>>::as_ref(&pe).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseRelaxOrFirst<Lt0>>::boxed(Box::new(pe)).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseRelaxOrSecond<Lt0>>::as_ref(&pe).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseRelaxOrSecond<Lt0>>::boxed(Box::new(pe)).as_inner(),
            10
        );
        assert_eq!(*Cast::<PromiseSwapAnd>::as_ref(&pe).as_inner(), 10);
        assert_eq!(*Cast::<PromiseSwapAnd>::as_mut(&mut pe).as_inner(), 10);

        let mut nested = Cast::<PromiseNestFirstInner>::val(pe);
        assert_eq!(*Cast::<PromiseDropInner>::as_ref(&nested).as_inner(), 10);
        assert_eq!(
            *Cast::<PromiseDropInner>::boxed(Box::new(nested)).as_inner(),
            10
        );
        assert_eq!(*Cast::<PromiseSwapNested>::as_ref(&nested).as_base(), 10);
        assert_eq!(
            *Cast::<PromiseSwapNested>::as_mut(&mut nested).as_base(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenInnerFirst>::as_ref(&nested).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenInnerFirst>::as_mut(&mut nested).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenOuterFirst>::as_ref(&nested).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenOuterFirst>::as_mut(&mut nested).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenThenInnerFirst>::as_ref(&nested).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenThenInnerFirst>::as_mut(&mut nested).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenThenOuterFirst>::as_ref(&nested).as_inner(),
            10
        );
        assert_eq!(
            *Cast::<PromiseFlattenThenOuterFirst>::as_mut(&mut nested).as_inner(),
            10
        );

        assert_eq!(*Cast::<PromiseNestFirstInner>::as_ref(&pe).as_base(), 10);
        assert_eq!(
            *Cast::<PromiseNestFirstInner>::as_mut(&mut pe).as_base(),
            10
        );
        assert_eq!(*Cast::<PromiseNestSecondInner>::as_ref(&pe).as_base(), 10);
        assert_eq!(
            *Cast::<PromiseNestSecondInner>::as_mut(&mut pe).as_base(),
            10
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn cast_ptr_and_ptr_mut_cover_or_and_then_operators_under_miri() {
        use alloc::boxed::Box;

        type EvenOrLt0 = OrFork<IsEven, Lt0>;
        type DepPos = AndThen<IsNonEmpty, Then<Index<0>, Gt0>>;
        type IndepThen = AndThen<Gt0, IsEven>;

        let mut or_sub = Subset::<EvenOrLt0, i32>::try_from_val(-1).expect("ok");
        assert_eq!(*Cast::<PromiseSwapOr>::as_ref(&or_sub).as_inner(), -1);
        assert_eq!(*Cast::<PromiseSwapOr>::as_mut(&mut or_sub).as_inner(), -1);

        let mut dep_sub = Subset::<DepPos, [i32; 2]>::try_from_val([7, -1]).expect("ok");
        assert_eq!(
            Cast::<PromiseDropSecond>::as_ref(&dep_sub).as_inner(),
            &[7, -1]
        );
        assert_eq!(
            Cast::<PromiseDropSecond>::boxed(Box::new(dep_sub)).as_inner(),
            &[7, -1]
        );
        assert_eq!(
            Cast::<PromiseNestFirstInner>::as_ref(&dep_sub).as_base(),
            &[7, -1]
        );
        assert_eq!(
            Cast::<PromiseNestFirstInner>::as_mut(&mut dep_sub).as_base(),
            &[7, -1]
        );

        let mut indep_sub = Subset::<IndepThen, i32>::try_from_val(14).expect("ok");
        assert_eq!(
            *Cast::<PromiseNestSecondInner>::as_ref(&indep_sub).as_base(),
            14
        );
        assert_eq!(
            *Cast::<PromiseNestSecondInner>::as_mut(&mut indep_sub).as_base(),
            14
        );

        if let crate::subset::exact::OrBranch::Second(s) =
            Subset::<AndThen<OrFork<Lt0, Gt0>, IsEven>, i32>::try_prove_val(16)
                .expect("ok")
                .into_branch()
        {
            let mut held = s.promise_into_drop_first().into_subset();
            assert_eq!(*Cast::<PromiseDropSecond>::as_ref(&held).as_inner(), 16);
            assert_eq!(
                *Cast::<PromiseDropSecond>::boxed(Box::new(held)).as_inner(),
                16
            );
            assert_eq!(*Cast::<PromiseNestFirstInner>::as_ref(&held).as_base(), 16);
            assert_eq!(
                *Cast::<PromiseNestFirstInner>::as_mut(&mut held).as_base(),
                16
            );
            assert_eq!(*Cast::<PromiseNestSecondInner>::as_ref(&held).as_base(), 16);
            assert_eq!(
                *Cast::<PromiseNestSecondInner>::as_mut(&mut held).as_base(),
                16
            );
            assert_eq!(*Cast::<PromiseToAndThen>::as_ref(&held).as_inner(), 16);
            assert_eq!(*Cast::<PromiseToAndThen>::as_mut(&mut held).as_inner(), 16);
        } else {
            panic!("expected Gt0 branch");
        }
    }
}
