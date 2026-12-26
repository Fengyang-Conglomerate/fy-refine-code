//! Two-layer contracts for pure deterministic hashing: defines the root-base-anchored `unsafe` implementation protocol [`BaseHash`], the upper auto-derived safe consumer contract [`PureHash`],
//! and the pure deterministic hash builder contract [`PureBuildHasher`].
//!
//! # Design Highlights
//!
//! 1. **Supertrait-Enforced Congruence & Cross-Type Boundary**: [`BaseHash<Input>`] has same-base strong equality `BaseEq<Self, Input, Input>` as a supertrait,
//!    statically enforcing at compile time that any pure hash implementation already satisfies same-base pure strong equality. Hash congruence is guaranteed only between **identical types or borrow pairs satisfying [`PureBorrow`](crate::pure::ty::PureBorrow)**
//!    (cross-width integers such as `u8`/`i32` or differently wrapped slices such as `[u8]` and `[&u8]` support cross-type `PureEq`, but do not promise cross-type hash congruence, preserving optimal bulk byte hashing for primitive integers).
//! 2. **Method-Level Static Dispatch**: `fn hash<H: Hasher>` keeps method-level generics `H: Hasher` directly, incurring zero vtable overhead and remaining compatible with standard library `Hash::hash_slice` bulk-byte optimizations.
//! 3. **Static Rejection of Uncertified `Hash`**: even if a custom type implements standard library `Hash`, it does not obtain [`PureHash`] until `unsafe impl BaseHash` is signed, nor does its [`Subset`](crate::subset::Subset) expose `Hash`:
//!
//! ```compile_fail,E0277
//! use core::hash::{Hash, Hasher};
//! use fy_refine_core::pure::cmp::BaseEq;
//! use fy_refine_core::pure::hash::PureHash;
//! use fy_refine_core::pure::ty::{HasBase, IsBase};
//! use fy_refine_core::pure::view::HasView;
//!
//! #[derive(PartialEq, Eq)]
//! struct UnverifiedHash(u32);
//! impl IsBase for UnverifiedHash {}
//! unsafe impl HasView for UnverifiedHash {
//!     type View = Self;
//!     fn view(&self) -> &Self { self }
//! }
//! unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>> BaseEq<Self, L, R>
//!     for UnverifiedHash
//! {
//!     fn eq(l: &L, r: &R) -> bool { l.as_base().0 == r.as_base().0 }
//! }
//! impl Hash for UnverifiedHash {
//!     fn hash<H: Hasher>(&self, state: &mut H) { self.0.hash(state); }
//! }
//!
//! fn require_pure_hash<T: PureHash>() {}
//! require_pure_hash::<UnverifiedHash>();
//! ```

use core::hash::{BuildHasher, Hasher};

use crate::pure::cmp::{BaseEq, PureEq};
use crate::pure::ty::HasBase;
use crate::pure::view::HasView;

/// Pure deterministic hash builder contract: certifies that a [`BuildHasher`] constructs hashers and computes hashes totally, without external side effects, and deterministically per builder instance.
///
/// `HashSetView::contains` and `HashMapView::contains_key` / `get` (available with the `std` feature) require the hash builder to satisfy this contract,
/// statically blocking uncertified custom builders that might panic or behave nondeterministically in `build_hasher()` / `Hasher::finish()`:
///
/// ```compile_fail,E0277
/// use core::hash::{BuildHasher, Hasher};
/// use fy_refine_core::pure::hash::PureBuildHasher;
///
/// struct UnverifiedHasher;
/// impl Hasher for UnverifiedHasher {
///     fn finish(&self) -> u64 { 0 }
///     fn write(&mut self, _bytes: &[u8]) {}
/// }
/// struct UnverifiedBuildHasher;
/// impl BuildHasher for UnverifiedBuildHasher {
///     type Hasher = UnverifiedHasher;
///     fn build_hasher(&self) -> UnverifiedHasher { UnverifiedHasher }
/// }
///
/// fn require_pure_build_hasher<S: PureBuildHasher>() {}
/// require_pure_build_hasher::<UnverifiedBuildHasher>();
/// ```
///
/// Even when manually writing `unsafe impl PureBuildHasher`, the supertrait statically rejects any associated `Hasher` that does not implement [`PureDrop`](crate::pure::ty::PureDrop):
///
/// ```compile_fail,E0277
/// use core::hash::{BuildHasher, Hasher};
/// use fy_refine_core::pure::hash::PureBuildHasher;
///
/// struct ImpureDropHasher;
/// impl Drop for ImpureDropHasher {
///     fn drop(&mut self) {}
/// }
/// impl Hasher for ImpureDropHasher {
///     fn finish(&self) -> u64 { 0 }
///     fn write(&mut self, _bytes: &[u8]) {}
/// }
/// struct ImpureBuildHasher;
/// impl BuildHasher for ImpureBuildHasher {
///     type Hasher = ImpureDropHasher;
///     fn build_hasher(&self) -> ImpureDropHasher { ImpureDropHasher }
/// }
/// unsafe impl PureBuildHasher for ImpureBuildHasher {}
/// ```
///
/// # Safety
///
/// Implementors must guarantee (with `Self::Hasher: PureDrop` already statically enforced by the supertrait):
///
/// 1. **Total and side-effect-free**: `self.build_hasher()`, `self.hash_one(x)` (for pure-hashable `x`), and the produced `Self::Hasher`'s `write*`, `finish`, and drop all complete in finite steps without panicking, looping infinitely, mutating global/thread-local state, or performing external I/O;
/// 2. **Deterministic per instance and consistent with `build_hasher`**: for the same constructed builder instance without intervening `&mut self` mutation, repeated calls to `build_hasher()` fed identical byte sequences always yield identical hash values, and `self.hash_one(x)` produces the exact same result as calling `build_hasher()`, feeding `Hash::hash(&x, &mut h)`, and calling `h.finish()`.
pub unsafe trait PureBuildHasher: BuildHasher<Hasher: crate::pure::ty::PureDrop> {}

/// Root-base pure deterministic hashing implementation contract: provides deterministic hashing atop same-base [`BaseEq<Self, Input, Input>`].
///
/// # Safety
///
/// Implementors must guarantee that [`Self::hash`]:
///
/// 1. **Strong-equality foundation**: satisfies all safety requirements of [`BaseEq<Self, Input, Input>`];
/// 2. **Total, side-effect-free, and free of non-exclusive mutable or physical-metadata reads**: returns in finite steps without panicking, and the sequence of calls emitted to `Hasher` is uniquely determined by the canonical pure observation view;
/// 3. **Strictly congruent with same-base [`BaseEq`]**: for any same-base instances `a, b: &Input` with `Self::eq(a, b) == true`, the sequence of `Hasher` method calls and byte payloads emitted to `state` must be identical;
/// 4. **Purity and call-sequence consistency with standard library `Hash`**: if the underlying carrier also implements standard library `Hash` (including `hash_slice`), that standard implementation must likewise be total, panic-free, side-effect-free, and free of `UnsafeCell` reads; furthermore, `BaseHash` on both raw views and arbitrary refinement subsets must emit the exact same call sequence as standard `Hash` (forbidding subset specializations from omitting constant-field hashes), ensuring soundness for `Subset<P, T>: Borrow<T>` and hash-container view lookups. When [`HasView::HASH_SLICE_AS_RAW_BYTES`] is `false`, standard `Hash::hash_slice` must also be equivalent to calling `Hash::hash` element by element.
pub unsafe trait BaseHash<Input: ?Sized>: BaseEq<Self, Input, Input> {
    /// Deterministically feeds the canonical pure observation view `input` into `state`.
    fn hash<H: Hasher>(input: &Input, state: &mut H);

    /// Hidden hook for derive macros inside `unsafe impl BaseHash` to peel input to its root view via the real `HasBase`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_hash_as_base<__FyC: ?Sized + HasBase<Base = Self>>(input: &__FyC) -> &Self {
        input.as_base()
    }

    /// Hidden hook for derive macros to verify owner view alignment and invoke the real `HasView::view`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    fn __fy_macro_hash_view<__FyOwner: ?Sized + HasView<View = Self>>(owner: &__FyOwner) -> &Self {
        owner.view()
    }

    /// Hidden hook for derive macros to statically assert that `Owner` maps to the current root view `Self` via the real `HasView`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_hash_assert_owner_view<__FyOwner: ?Sized + HasView<View = Self>>() {}

    /// Hidden hook for derive macros to invoke the real `PureHash::pure_hash`.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_pure_hash<__FyF: ?Sized + PureHash, __FyH: Hasher>(
        val: &__FyF,
        state: &mut __FyH,
    ) {
        val.pure_hash(state);
    }

    /// Hidden hook for derive macros to verify idempotent `HasView` and invoke the real `PureHash` on named payload views/carriers.
    #[doc(hidden)]
    #[inline]
    fn __fy_macro_pure_hash_idempotent<
        __FyF: ?Sized + HasView<View = __FyF> + PureHash,
        __FyH: Hasher,
    >(
        val: &__FyF,
        state: &mut __FyH,
    ) {
        val.pure_hash(state);
    }
}

mod sealed {
    use crate::pure::ty::HasBase;
    use crate::pure::view::HasView;

    use super::BaseHash;

    pub trait PureHashSealed {}
    impl<T: ?Sized + HasView> PureHashSealed for T
    where
        T::View: HasBase,
        <T::View as HasBase>::Base: BaseHash<T::View>,
    {
    }
}

/// Upper pure deterministic hashing contract: automatically derived for any type whose canonical pure observation view's root base carrier satisfies [`BaseHash`] (sealed; external manual implementations are unnecessary and forbidden).
///
/// External code cannot bypass [`BaseHash`] to manually write a `PureHash` implementation that violates congruence with `PureEq`:
///
/// ```compile_fail,E0277
/// use core::hash::Hasher;
/// use fy_refine_core::pure::cmp::BaseEq;
/// use fy_refine_core::pure::hash::PureHash;
/// use fy_refine_core::pure::ty::{HasBase, IsBase};
/// use fy_refine_core::pure::view::HasView;
///
/// struct Evil(u8);
/// impl IsBase for Evil {}
/// unsafe impl HasView for Evil {
///     type View = Self;
///     fn view(&self) -> &Self { self }
/// }
/// unsafe impl<L: ?Sized + HasBase<Base = Evil>, R: ?Sized + HasBase<Base = Evil>>
///     BaseEq<Evil, L, R> for Evil
/// {
///     fn eq(l: &L, r: &R) -> bool { l.as_base().0 == r.as_base().0 }
/// }
/// impl PureHash for Evil {
///     fn pure_hash<H: Hasher>(&self, _state: &mut H) {}
/// }
/// ```
pub trait PureHash: PureEq + sealed::PureHashSealed {
    /// Deterministically hashes `self` through its idempotent canonical pure view.
    fn pure_hash<H: Hasher>(&self, state: &mut H);
}

impl<T: ?Sized + HasView> PureHash for T
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseHash<T::View>,
{
    #[inline]
    fn pure_hash<H: Hasher>(&self, state: &mut H) {
        <<T::View as HasBase>::Base as BaseHash<_>>::hash(self.view(), state);
    }
}

macro_rules! impl_scalar_base_hash {
    ($($Ty:ty),+ $(,)?) => {
        $(
            // SAFETY: Standard library `Hash::hash` for this base type is total, side-effect-free, reads no mutable sources, and is strictly congruent with single-representation `BaseEq`.
            unsafe impl<C: ?Sized + $crate::pure::ty::HasBase<Base = $Ty>>
                $crate::pure::hash::BaseHash<C> for $Ty
            {
                #[inline]
                fn hash<H: core::hash::Hasher>(input: &C, state: &mut H) {
                    core::hash::Hash::hash(input.as_base(), state);
                }
            }
        )+
    };
}

#[cfg(feature = "alloc")]
mod for_alloc;
mod for_builtin;
mod for_core;
#[cfg(feature = "std")]
mod for_std;

#[cfg(test)]
mod hook_tests {
    use core::hash::Hasher;

    use super::{BaseHash, PureHash};

    #[derive(Default)]
    struct FnvProbe(u64);

    impl Hasher for FnvProbe {
        fn finish(&self) -> u64 {
            self.0
        }

        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(16_777_619) ^ u64::from(b);
            }
        }
    }

    #[test]
    fn macro_hash_hooks_delegate_faithfully() {
        let mut h_direct = FnvProbe::default();
        7_u8.pure_hash(&mut h_direct);

        let mut h_hook = FnvProbe::default();
        <u8 as BaseHash<u8>>::__fy_macro_pure_hash(&7_u8, &mut h_hook);
        assert_eq!(h_hook.finish(), h_direct.finish());

        let mut h_other = FnvProbe::default();
        <u8 as BaseHash<u8>>::__fy_macro_pure_hash(&8_u8, &mut h_other);
        assert_ne!(h_hook.finish(), h_other.finish());

        let mut h_idem = FnvProbe::default();
        <u8 as BaseHash<u8>>::__fy_macro_pure_hash_idempotent(&7_u8, &mut h_idem);
        assert_eq!(h_idem.finish(), h_direct.finish());

        let mut h_idem_other = FnvProbe::default();
        <u8 as BaseHash<u8>>::__fy_macro_pure_hash_idempotent(&8_u8, &mut h_idem_other);
        assert_ne!(h_idem.finish(), h_idem_other.finish());
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    extern crate alloc;

    use alloc::collections::{BTreeMap, BTreeSet, LinkedList, VecDeque};
    use alloc::vec::Vec;
    use core::hash::{Hash, Hasher};

    use crate::func::len::IsNonEmpty;
    use crate::subset::Subset;

    use super::PureHash;

    /// Probe recording each `Hasher` method call kind to verify that `write_length_prefix` and `write_usize` sequences strictly match the standard library call-for-call.
    #[derive(Default, PartialEq, Eq, Debug)]
    struct TraceHasher {
        events: Vec<(u8, Vec<u8>)>,
    }

    impl Hasher for TraceHasher {
        fn finish(&self) -> u64 {
            0
        }
        fn write(&mut self, bytes: &[u8]) {
            self.events.push((1, bytes.to_vec()));
        }
        fn write_usize(&mut self, i: usize) {
            self.events.push((2, i.to_ne_bytes().to_vec()));
        }
    }

    fn record_std<T: Hash>(v: &T) -> TraceHasher {
        let mut h = TraceHasher::default();
        v.hash(&mut h);
        h
    }

    fn record_pure<T: PureHash>(v: &T) -> TraceHasher {
        let mut h = TraceHasher::default();
        v.pure_hash(&mut h);
        h
    }

    #[test]
    fn alloc_containers_pure_hash_matches_std_length_prefix_sequence() {
        let mut dq = VecDeque::with_capacity(4);
        dq.push_back(10_u32);
        dq.push_back(20);
        dq.push_front(5);
        let sub_dq: &Subset<IsNonEmpty, VecDeque<u32>> = Subset::try_from_ref(&dq).expect("ok");
        assert_eq!(record_std(&dq), record_pure(sub_dq));
        assert_eq!(record_std(&dq), record_std(sub_dq));

        let mut ll = LinkedList::new();
        ll.push_back(1_u32);
        ll.push_back(2);
        let sub_ll: &Subset<IsNonEmpty, LinkedList<u32>> = Subset::try_from_ref(&ll).expect("ok");
        assert_eq!(record_std(&ll), record_pure(sub_ll));

        let mut bs = BTreeSet::new();
        bs.insert(3_u32);
        bs.insert(1);
        let sub_set: &Subset<IsNonEmpty, BTreeSet<u32>> = Subset::try_from_ref(&bs).expect("ok");
        assert_eq!(record_std(&bs), record_pure(sub_set));

        let mut bm = BTreeMap::new();
        bm.insert(1_u32, 9_u8);
        bm.insert(2, 8);
        let sub_map: &Subset<IsNonEmpty, BTreeMap<u32, u8>> =
            Subset::try_from_ref(&bm).expect("ok");
        assert_eq!(record_std(&bm), record_pure(sub_map));
    }
}
