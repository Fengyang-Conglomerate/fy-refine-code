//! Canonical pure observation views: defines the storage-peeling and interior-mutability physical view firewall protocol [`HasView`], along with opaque read-only view wrappers grouped by container semantics.
//!
//! # Two Orthogonal Axes
//!
//! - [`HasBase`](crate::pure::ty::HasBase) peels [`Subset`](crate::subset::Subset) refinement proof shells while preserving the original storage carrier;
//! - [`HasView`] peels storage/indirection layers (`&T`, `Box`, `Rc`, `Arc`, `String`, `Vec`, `Cow`, etc.) and reduces to an idempotent canonical read-only view (`View<View = Self::View>`),
//!   while **preserving outer [`Subset`](crate::subset::Subset) refinement proof shells** (`Subset<P, T>::View = Subset<P, T::View>`).
//!
//! # Semantic View Wrapper Design
//!
//! To prevent predicates from observing container `capacity()`, ring-buffer physical splits `as_slices()`, hash bucket order, heap array layout, or inner `UnsafeCell`,
//! standard containers map to dedicated `#[repr(transparent)]` opaque read-only views according to their semantics:
//! - Built-in sequence and tuple views: [`SliceView<T>`] (covering `[T]`, `Vec<T>`, `Cow<'_, [T]>`), [`ArrayView<T, N>`] (covering `[T; N]`, preserving compile-time length), [`TupleView<T>`];
//! - `core` structural and range views: [`OptionView<T>`], [`PollView<T>`], [`ResultView<T, E>`], [`ControlFlowView<B, C>`], [`ReverseView<T>`], [`WrappingView<T>`], [`SaturatingView<T>`], [`BoundView<T>`],
//!   [`RangeView<T>`], [`RangeInclusiveView<T>`], [`RangeFromView<T>`], [`RangeToView<T>`], [`RangeToInclusiveView<T>`];
//! - `alloc` container views: `DequeView<T>`, `ListView<T>`, `HeapView<T>`, `BTreeSetView<T>`, `BTreeMapView<K, V>`;
//! - `std` path and hash container views: `PathView` (exposing only pure lexical methods, physically blocking filesystem I/O), `HashSetView<K, S>`, `HashMapView<K, V, S>`.
//!
//! All **structural metadata methods** on views (e.g., `len()`, `is_empty()`, `is_some()`, `is_ok()`) are open to arbitrary element types (allowing containers holding interior-mutable elements like `Vec<Cell<u8>>`);
//! **element access methods** require elements to satisfy [`HasView`] (or [`PureOrd`](crate::pure::cmp::PureOrd) for ordered containers) and recursively yield `&Elem::View`,
//! statically blocking leaks of `Cell`, `RefCell`, or nested `String::capacity()`.

/// Idempotent canonical pure observation view contract: reduces a carrier behind a shared borrow at zero cost to a read-only canonical view hiding physical metadata and non-exclusive mutability.
///
/// The associated-type bound `type View: ?Sized + HasView<View = Self::View>` statically enforces **idempotence** at the type level
/// (taking the view of a view always yields itself), forming the foundation for placing [`PredOnView`](crate::pure::pred::PredOnView) directly on the [`Subset<P, T>`](crate::subset::Subset) struct definition.
///
/// Interior-mutable containers, uninitialized wrappers, and raw pointers (`Cell`, `RefCell`, `UnsafeCell`, `OnceCell`, `Atomic*`, `MaybeUninit`, `NonNull`, `*const T`/`*mut T`, `Mutex`, `RwLock`, `OnceLock`) intentionally do not implement this trait:
///
/// ```compile_fail,E0277
/// use core::cell::RefCell;
/// use fy_refine_core::pure::view::HasView;
///
/// fn require_view<T: HasView>() {}
/// // RefCell provides no pure observation view; statically rejected at the entry point.
/// require_view::<RefCell<u8>>();
/// ```
///
/// ```compile_fail,E0277
/// use core::cell::UnsafeCell;
/// use fy_refine_core::pure::view::HasView;
///
/// fn require_view<T: HasView>() {}
/// require_view::<UnsafeCell<u8>>();
/// ```
///
/// ```compile_fail,E0277
/// use core::cell::OnceCell;
/// use fy_refine_core::pure::view::HasView;
///
/// fn require_view<T: HasView>() {}
/// require_view::<OnceCell<u8>>();
/// ```
///
/// ```compile_fail,E0277
/// use core::sync::atomic::AtomicU8;
/// use fy_refine_core::pure::view::HasView;
///
/// fn require_view<T: HasView>() {}
/// require_view::<AtomicU8>();
/// ```
///
/// ```compile_fail,E0277
/// use core::mem::MaybeUninit;
/// use fy_refine_core::pure::view::HasView;
///
/// fn require_view<T: HasView>() {}
/// require_view::<MaybeUninit<u8>>();
/// ```
///
/// # Safety
///
/// Implementors must guarantee:
///
/// 1. **Total, side-effect-free, and deterministic**: [`Self::view`] returns in finite steps, never panicking or mutating any state;
/// 2. **Hides non-exclusive mutability, external I/O, and physically transient metadata**: every safe method exposed on `&Self::View` (including standard trait impls such as [`core::fmt::Debug`]) must never read `UnsafeCell`, global mutable state, external I/O such as the filesystem, memory addresses, container `capacity`, ring-buffer splits `as_slices`, hash bucket order, heap array order, smart-pointer reference counts, or `Cow` variant discriminants (`RangeInclusive`'s standard `exhausted` flag aligns with its standard `Eq`/`Hash` and is explicit logical state rather than physical metadata);
/// 3. **Idempotence**: for any `x: &Self`, `x.view().view()` refers to the exact same pure observation state as `x.view()`;
/// 4. **On-demand compatibility with corresponding standard library comparison/hashing traits**: whenever `Self::View` (or some refinement subset `Subset<..., Self::View>`) implements [`BaseEq`](crate::pure::cmp::BaseEq), [`BaseOrd`](crate::pure::cmp::BaseOrd), or [`BaseHash`](crate::pure::hash::BaseHash), and `Self` also implements the corresponding standard library `PartialEq` (including `ne`)/`Eq`, `PartialOrd` (including `lt`/`le`/`gt`/`ge`)/`Ord` (including `min`/`max`/`clamp`), or `Hash` (including `hash_slice`) on the same valid subdomain, those standard methods must likewise be total, panic-free, side-effect-free, free of `UnsafeCell` reads, and strictly consistent with the corresponding `Base*` equality, ordering, and hash call sequence (ensuring soundness for `Subset<P, Self>: Borrow<Self>` and ordered/hash container view lookups; if `Self` only exposes element-comparison-independent metadata views such as `Vec<Cell<u8>>` / `Option<RefCell<u8>>` without unlocking `Base*`, unconnected standard traits are unconstrained);
/// 5. **Honesty of bulk byte hashing flag**: [`Self::HASH_SLICE_AS_RAW_BYTES`] may be overridden to `true` only when `Self: Sized` is transparently isomorphic to a padding-free primitive integer whose standard `Hash::hash_slice` writes the entire contiguous slice directly to `Hasher::write`; when left at the default `false`, any standard `Hash` impl on `Self` must have `Hash::hash_slice` equivalent to calling `Hash::hash` element by element.
pub unsafe trait HasView {
    /// Reduced idempotent canonical pure observation view type (always satisfies `View = Self` for views themselves).
    type View: ?Sized + HasView<View = Self::View>;

    /// `true` if `Self` is a padding-free primitive integer (or zero-cost transparent wrapper) whose standard `Hash::hash_slice` writes the whole contiguous byte slice to `Hasher::write`.
    const HASH_SLICE_AS_RAW_BYTES: bool = false;

    /// Returns a reference to the carrier's canonical read-only pure observation view at zero cost.
    #[must_use]
    fn view(&self) -> &Self::View;
}

macro_rules! impl_self_view {
    ($($Ty:ty),+ $(,)?) => {
        $(
            // SAFETY: Immutable primitive value/slice with no interior mutability or hidden physical metadata; `Self` is its own idempotent canonical pure view.
            unsafe impl $crate::pure::view::HasView for $Ty {
                type View = Self;

                #[inline]
                fn view(&self) -> &Self {
                    self
                }
            }
        )+
    };
}

macro_rules! impl_view_wrapper_boilerplate {
    ($Name:ident < $($Param:ident),+ > : $Inner:ty) => {
        impl<$($Param),+> $crate::pure::ty::IsBase for $Name<$($Param),+> {}

        // SAFETY: View wrapper is itself an idempotent canonical pure observation view, returning `&self`.
        unsafe impl<$($Param),+> $crate::pure::view::HasView for $Name<$($Param),+> {
            type View = Self;

            #[inline]
            fn view(&self) -> &Self {
                self
            }
        }

        // SAFETY: Transparent wrapper adds no custom drop logic, delegating purely to the inner type.
        unsafe impl<$($Param: $crate::pure::ty::PureDrop),+> $crate::pure::ty::PureDrop for $Name<$($Param),+> {}

        impl<$($Param),+> core::fmt::Debug for $Name<$($Param),+> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str(stringify!($Name))
            }
        }
    };
}

#[cfg(feature = "alloc")]
mod for_alloc;
mod for_builtin;
mod for_core;
#[cfg(feature = "std")]
mod for_std;

#[cfg(feature = "alloc")]
pub use for_alloc::{BTreeMapView, BTreeSetView, DequeView, HeapView, ListView};
pub use for_builtin::{ArrayView, SliceView, TupleView};
pub use for_core::{
    BoundView, ControlFlowView, OptionView, PollView, RangeFromView, RangeInclusiveView,
    RangeToInclusiveView, RangeToView, RangeView, ResultView, ReverseView, SaturatingView,
    WrappingView,
};
#[cfg(feature = "std")]
pub use for_std::{HashMapView, HashSetView, PathView};

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::format;
    use core::cell::{Cell, RefCell};

    use crate::pure::cmp::PureEq;
    use crate::pure::variant::IfBranch;

    use super::HasView;

    #[test]
    fn view_debug_never_leaks_interior_mutability_or_physical_order() {
        struct NonDebug;

        // 1. View Debug stays constant for slices, arrays, tuples, Option, and IfBranch containing Cell/RefCell/non-Debug elements.
        let cells = [Cell::new(1_u8), Cell::new(2_u8)];
        let slice_v = cells.as_slice().view();
        let arr_v = cells.view();
        let before_s = format!("{slice_v:?}");
        let before_a = format!("{arr_v:?}");
        cells[0].set(99);
        assert_eq!(before_s, format!("{slice_v:?}"));
        assert_eq!(before_a, format!("{arr_v:?}"));

        let opt = Some(RefCell::new(1_u8));
        let opt_v = opt.view();
        let before_opt = format!("{opt_v:?}");
        *opt.as_ref().expect("some").borrow_mut() = 77;
        assert_eq!(before_opt, format!("{opt_v:?}"));

        let tup = (1_u8, Cell::new(10_u8));
        let tup_v = tup.view();
        let before_tup = format!("{tup_v:?}");
        tup.1.set(20);
        assert_eq!(before_tup, format!("{tup_v:?}"));

        let br: IfBranch<Cell<u8>, NonDebug> = IfBranch::Then(Cell::new(3));
        let br_v = br.view();
        let before_br = format!("{br_v:?}");
        if let IfBranch::Then(c) = &br {
            c.set(9);
        }
        assert_eq!(before_br, format!("{br_v:?}"));

        // Non-Debug elements also format safely through views.
        let non_dbg = [NonDebug];
        assert_eq!(
            format!("{:?}", non_dbg.as_slice().view()),
            "SliceView { len: 1 }"
        );

        #[cfg(feature = "alloc")]
        {
            use alloc::collections::BinaryHeap;

            // 2. HeapView Debug output is identical regardless of BinaryHeap's internal array order.
            let h1 = BinaryHeap::from([3_u8, 1, 2]);
            let h2 = BinaryHeap::from([3_u8, 2, 1]);
            assert_eq!(format!("{:?}", h1.view()), format!("{:?}", h2.view()));
        }

        #[cfg(feature = "std")]
        {
            use std::collections::HashSet;

            // 3. HashSetView does not leak randomized bucket traversal order.
            let mut s1 = HashSet::new();
            let mut s2 = HashSet::new();
            for x in 0_u8..16 {
                s1.insert(x);
                s2.insert(15 - x);
            }
            assert_eq!(format!("{:?}", s1.view()), format!("{:?}", s2.view()));
        }
    }

    #[test]
    fn range_inclusive_view_pure_exhausted_and_cross_type_work() {
        let fresh = 1_u8..=5_u8;
        assert!(!fresh.view().is_empty());
        assert!(fresh.view().contains(&3_i32));
        assert!(fresh.view().contains(&5_u16));
        assert!(!fresh.view().contains(&6_i32));
        assert!(fresh.pure_eq(&(1_i32..=5_i32)));
        assert!(!fresh.pure_eq(&(1_i32..=6_i32)));

        let mut exhausted = 1_u8..=2_u8;
        assert_eq!(exhausted.next(), Some(1));
        assert_eq!(exhausted.next(), Some(2));
        assert_eq!(exhausted.next(), None);
        assert!(exhausted.view().is_empty());
        assert!(!exhausted.view().contains(&1_i32));
        assert!(!exhausted.view().contains(&2_i32));
        assert!(!exhausted.pure_eq(&(2_u8..=2_u8)));

        let mut full_u8 = 0_u8..=255_u8;
        while full_u8.next().is_some() {}
        assert!(full_u8.view().is_empty());
        assert!(!full_u8.view().contains(&0_u8));
        assert!(!full_u8.pure_eq(&(0_u8..=255_u8)));
    }

    #[cfg(feature = "std")]
    #[test]
    fn path_view_exposes_only_pure_lexical_operations() {
        use std::ffi::OsStr;
        use std::path::{Path, PathBuf};

        #[cfg(windows)]
        let (full, prefix, other_prefix, parent, stripped) = (
            r"C:\var\log\app.log",
            r"C:\var",
            r"C:\etc",
            r"C:\var\log",
            r"log\app.log",
        );
        #[cfg(not(windows))]
        let (full, prefix, other_prefix, parent, stripped) = (
            "/var/log/app.log",
            "/var",
            "/etc",
            "/var/log",
            "log/app.log",
        );

        let pb = PathBuf::from(full);
        let pv = pb.view();
        assert_eq!(pv.as_os_str(), OsStr::new(full));
        assert_eq!(pv.to_str(), Some(full));
        assert!(pv.is_absolute());
        assert!(!pv.is_relative());
        assert!(pv.has_root());
        #[cfg(windows)]
        {
            // On Windows, a drive-less rooted path has a root but is not absolute.
            let rooted_only = Path::new("/var/log/app.log").view();
            assert!(rooted_only.has_root());
            assert!(!rooted_only.is_absolute());
            assert!(rooted_only.is_relative());
        }
        assert_eq!(pv.parent().and_then(|p| p.to_str()), Some(parent));
        assert_eq!(pv.file_name(), Some(OsStr::new("app.log")));
        assert_eq!(pv.file_stem(), Some(OsStr::new("app")));
        assert_eq!(pv.extension(), Some(OsStr::new("log")));
        assert!(pv.starts_with(Path::new(prefix).view()));
        assert!(!pv.starts_with(Path::new(other_prefix).view()));
        assert!(pv.ends_with(Path::new("app.log").view()));
        assert!(!pv.ends_with(Path::new("other.log").view()));
        assert_eq!(
            pv.strip_prefix(Path::new(prefix).view())
                .and_then(|p| p.to_str()),
            Some(stripped)
        );
        // Accepts arbitrarily refined `Subset<..., PathBuf/Path/PathView>` arguments.
        let sub_prefix =
            crate::subset::Subset::<crate::func::path::IsAbsolutePath, PathBuf>::try_from_val(
                PathBuf::from(prefix),
            )
            .expect("absolute");
        let sub_other_prefix =
            crate::subset::Subset::<crate::func::path::IsAbsolutePath, PathBuf>::try_from_val(
                PathBuf::from(other_prefix),
            )
            .expect("absolute");
        let sub_suffix =
            crate::subset::Subset::<crate::func::path::IsRelativePath, PathBuf>::try_from_val(
                PathBuf::from("app.log"),
            )
            .expect("relative");
        let sub_other_suffix =
            crate::subset::Subset::<crate::func::path::IsRelativePath, PathBuf>::try_from_val(
                PathBuf::from("other.log"),
            )
            .expect("relative");
        assert!(pv.starts_with(&sub_prefix));
        assert!(!pv.starts_with(&sub_other_prefix));
        assert!(pv.ends_with(&sub_suffix));
        assert!(!pv.ends_with(&sub_other_suffix));
        assert_eq!(
            pv.strip_prefix(&sub_prefix).and_then(|p| p.to_str()),
            Some(stripped)
        );
        assert_eq!(format!("{pv:?}"), "PathView");
    }
}
