//! [`IsBase`], [`PureDrop`], [`PureClone`], [`PureBorrow`], and [`PureToOwned`] implementations for `alloc` types (`Box`, `String`, `Vec`, `Cow`, `Rc`/`Arc`, `BTree*`, etc.).

use alloc::borrow::{Cow, ToOwned};
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap, LinkedList, VecDeque};
use alloc::ffi::CString;
use alloc::rc::{self, Rc};
use alloc::string::String;
use alloc::sync::{self, Arc};
use alloc::vec::Vec;
use core::ffi::CStr;

use super::{IsBase, PureBorrow, PureClone, PureDrop, PureToOwned};

impl_pure_leaves!(String, CString);
impl_unsized_drop_wrappers!(Box, Rc, Arc);

// SAFETY: `Borrow<T>` for `Box`/`Rc`/`Arc` transparently dereferences to `&T`; total, side-effect-free, and strictly consistent in equality/ordering/hashing.
unsafe impl<T: ?Sized> PureBorrow<T> for Box<T> {}
// SAFETY: Same as above.
unsafe impl<T: ?Sized> PureBorrow<T> for Rc<T> {}
// SAFETY: Same as above.
unsafe impl<T: ?Sized> PureBorrow<T> for Arc<T> {}
// SAFETY: `String::borrow` returns `&str`; total, side-effect-free, and strictly consistent with `str` in `Eq`/`Ord`/`Hash`/view.
unsafe impl PureBorrow<str> for String {}
// SAFETY: `CString::borrow` returns `&CStr`; total, side-effect-free, and strictly consistent with `CStr` in `Eq`/`Ord`/`Hash`/view.
unsafe impl PureBorrow<CStr> for CString {}
// SAFETY: `Vec<T>::borrow` returns `&[T]`; total, side-effect-free, and strictly consistent with `[T]` in `Eq`/`Ord`/`Hash`/view.
unsafe impl<T> PureBorrow<[T]> for Vec<T> {}

// SAFETY: `str::to_owned` allocates and copies UTF-8 bytes into `String`; `String::View == str == str::View`, completely faithful.
unsafe impl PureToOwned for str {}
// SAFETY: `CStr::to_owned` allocates and copies C-string bytes into `CString`; `CString::View == CStr == CStr::View`, completely faithful.
unsafe impl PureToOwned for CStr {}
// SAFETY: `[T]::to_owned` clones elements via `T::clone` into `Vec<T>`; when `T: PureClone`, it is total, side-effect-free, and `Vec<T>::View == SliceView<T> == [T]::View`.
unsafe impl<T: PureClone> PureToOwned for [T] {}

impl<B: ?Sized + ToOwned> IsBase for Cow<'_, B> {}
// SAFETY: Dropping `Cow::Borrowed` is a no-op; dropping `Cow::Owned` delegates to `B::Owned: PureDrop`.
unsafe impl<B: ?Sized + ToOwned> PureDrop for Cow<'_, B> where B::Owned: PureDrop {}
// SAFETY: `Cow<'_, B>::clone` copies the reference for `Borrowed` and delegates to `B::to_owned` for `Owned`;
// `B: PureToOwned` guarantees `to_owned()` is total, side-effect-free, and satisfies `B::Owned::View == B::View`,
// which combined with `Cow<'_, B>::HasView` reducing to `B::View` (hiding the `Borrowed`/`Owned` discriminant) strictly preserves pure-observation semantics.
unsafe impl<B: ?Sized + PureToOwned> PureClone for Cow<'_, B> {}
// SAFETY: `Cow<'_, B>::borrow` returns the reference for `Borrowed` and delegates to `B::Owned::borrow` for `Owned`;
// when `B::Owned: PureBorrow<B>`, it is total, side-effect-free, and strictly consistent with `B`.
unsafe impl<B: ?Sized + ToOwned> PureBorrow<B> for Cow<'_, B> where B::Owned: PureBorrow<B> {}

// SAFETY: Cloning allocates a fresh heap block and copies bytes or elements, fully preserving pure-observation semantics.
unsafe impl PureClone for Box<str> {}
// SAFETY: Same as above.
unsafe impl PureClone for Box<CStr> {}
// SAFETY: Same as above.
unsafe impl<T: PureClone> PureClone for Box<T> {}
// SAFETY: Same as above.
unsafe impl<T: PureClone> PureClone for Box<[T]> {}
// SAFETY: `Rc`/`Arc` `clone` only increments the reference count without calling `T::clone`; both handles point to the same object and `HasView` hides the refcount;
// `T: ?Sized + PureDrop` also ensures `clone_from` drops purely if the old handle's strong count reaches zero.
unsafe impl<T: ?Sized + PureDrop> PureClone for Rc<T> {}
// SAFETY: Same as above.
unsafe impl<T: ?Sized + PureDrop> PureClone for Arc<T> {}

// `rc::Weak` / `sync::Weak` hold interior-mutable weak counts and can observe strong-reference release, so they intentionally omit `HasView`
// and only receive `IsBase + PureDrop + PureClone` (dropping only decrements the weak count and frees raw control-block memory, never calling `T::drop`).
impl<T: ?Sized> IsBase for rc::Weak<T> {}
// SAFETY: Dropping `rc::Weak<T>` only decrements the weak count and at most frees raw control-block memory, never running `T::drop`; total and side-effect-free.
unsafe impl<T: ?Sized> PureDrop for rc::Weak<T> {}
// SAFETY: Cloning `rc::Weak<T>` only increments the weak count without calling `T::clone`, and exposes no `HasView` surface.
unsafe impl<T: ?Sized> PureClone for rc::Weak<T> {}

impl<T: ?Sized> IsBase for sync::Weak<T> {}
// SAFETY: Dropping `sync::Weak<T>` only atomically decrements the weak count and at most frees raw control-block memory, never running `T::drop`; total and side-effect-free.
unsafe impl<T: ?Sized> PureDrop for sync::Weak<T> {}
// SAFETY: Cloning `sync::Weak<T>` only atomically increments the weak count without calling `T::clone`, and exposes no `HasView` surface.
unsafe impl<T: ?Sized> PureClone for sync::Weak<T> {}

impl_pure_single_wrappers!(Vec, VecDeque, LinkedList, BTreeSet, BinaryHeap);

impl<K, V> IsBase for BTreeMap<K, V> {}
// SAFETY: Dropping `BTreeMap` drops each `K: PureDrop` and `V: PureDrop` pair and frees node heap memory.
unsafe impl<K: PureDrop, V: PureDrop> PureDrop for BTreeMap<K, V> {}
// SAFETY: `BTreeMap::clone` copies the ordered tree by calling `K::clone` and `V::clone` per entry, faithfully preserving pure-observation semantics.
unsafe impl<K: PureClone, V: PureClone> PureClone for BTreeMap<K, V> {}

#[cfg(test)]
mod tests {
    use alloc::borrow::{Borrow, Cow, ToOwned};
    use alloc::boxed::Box;
    use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap, LinkedList, VecDeque};
    use alloc::ffi::CString;
    use alloc::rc::Rc;
    use alloc::string::String;
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::{Cell, RefCell};
    use core::ffi::CStr;

    use crate::func::len::IsNonEmpty;
    use crate::func::logic::True;
    use crate::func::wire::single::Always;
    use crate::pure::cmp::{PureEq, PureOrd};
    use crate::pure::hash::PureHash;
    use crate::pure::ty::{HasBase, IsBase, PureBorrow, PureClone, PureDrop, PureToOwned};
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    type AlwaysOk = Always<True>;

    const fn assert_full_value<T: HasBase + PureDrop + PureClone + PureOrd + PureHash>() {}
    const fn assert_clone_drop_base<T: HasBase + PureDrop + PureClone>() {}
    const fn assert_pure_borrow<T: ?Sized + PureBorrow<Q>, Q: ?Sized>() {}

    #[test]
    fn alloc_containers_smart_ptrs_and_cow_satisfy_expected_contracts() {
        assert_full_value::<String>();
        assert_full_value::<CString>();
        assert_full_value::<Box<u32>>();
        assert_full_value::<Box<str>>();
        assert_full_value::<Box<CStr>>();
        assert_full_value::<Box<[u8]>>();
        assert_full_value::<Cow<'static, str>>();
        assert_full_value::<Cow<'static, CStr>>();
        assert_full_value::<Cow<'static, [u8]>>();
        assert_full_value::<Cow<'static, u32>>();
        assert_full_value::<Rc<str>>();
        assert_full_value::<Arc<[i32]>>();
        assert_full_value::<Vec<u16>>();
        assert_full_value::<VecDeque<u8>>();
        assert_full_value::<LinkedList<i32>>();
        assert_full_value::<BTreeSet<u32>>();
        assert_full_value::<BTreeMap<String, u32>>();

        assert_clone_drop_base::<Rc<RefCell<u8>>>();
        assert_clone_drop_base::<Arc<Cell<i32>>>();
        assert_clone_drop_base::<alloc::rc::Weak<str>>();
        assert_clone_drop_base::<alloc::sync::Weak<[u8]>>();
        assert_clone_drop_base::<Vec<Cell<u8>>>();
        assert_clone_drop_base::<Cow<'static, [Cell<u8>]>>();
        assert_clone_drop_base::<BinaryHeap<u32>>();

        assert_pure_borrow::<String, str>();
        assert_pure_borrow::<Vec<u8>, [u8]>();
        assert_pure_borrow::<Cow<'static, str>, str>();
        assert_pure_borrow::<Subset<IsNonEmpty, String>, str>();
        assert_pure_borrow::<Subset<IsNonEmpty, Vec<u8>>, [u8]>();

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_str: Subset<AlwaysOk, String> =
            unsafe { Subset::from_val_unchecked(String::from("fy-refine")) };
        assert_eq!(sub_str.clone(), String::from("fy-refine"));
        assert!(String::from("fy-refine").pure_eq(&sub_str));

        // `Vec<Cell<u8>>` implements `PureClone` and `HasView`, so its refinement subset clones without rechecking.
        let sub_cell_vec: Subset<IsNonEmpty, Vec<Cell<u8>>> =
            Subset::try_from_val(vec![Cell::new(1), Cell::new(2)]).expect("non-empty");
        let cloned_cell_vec = sub_cell_vec.clone();
        assert_eq!(cloned_cell_vec.view().as_base().len(), 2);

        // Scalar `Cow<'_, u32>` automatically gets `HasView` and `PureClone` via `PureToOwned`.
        let sub_cow_u32: Subset<AlwaysOk, Cow<'static, u32>> =
            Subset::try_from_val(Cow::Owned(42)).expect("ok");
        assert_eq!(*sub_cow_u32.clone().view().as_base(), 42);

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_elem: Subset<AlwaysOk, u8> = unsafe { Subset::from_val_unchecked(7) };
        let v_sub: Vec<Subset<AlwaysOk, u8>> = vec![sub_elem];
        assert_eq!(v_sub, vec![7_u8]);

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_rc: Subset<AlwaysOk, Rc<str>> =
            unsafe { Subset::from_val_unchecked(Rc::from("shared")) };
        assert_eq!(sub_rc.clone(), Rc::<str>::from("shared"));

        // `BTreeSetView` / `BTreeMapView` support same-type and zero-allocation `&str` heterogeneous lookup via `PureBorrow`.
        let mut bset: BTreeSet<Subset<IsNonEmpty, String>> = BTreeSet::new();
        bset.insert(Subset::try_from_val(String::from("alpha")).expect("non-empty"));
        assert!(bset.view().contains("alpha"));
        assert!(!bset.view().contains("beta"));

        let mut bmap: BTreeMap<String, Cell<u8>> = BTreeMap::new();
        bmap.insert(String::from("k"), Cell::new(9));
        assert!(bmap.view().contains_key("k"));
        assert!(!bmap.view().contains_key("missing"));
    }

    #[test]
    fn custom_pure_to_owned_pair_automatically_enables_cow_view_and_clone() {
        #[derive(Debug)]
        #[repr(transparent)]
        struct Label(str);

        #[derive(Debug, Clone)]
        struct LabelBuf(String);

        impl Label {
            fn new(s: &str) -> &Self {
                // SAFETY: `Label` is a `#[repr(transparent)]` wrapper around `str`.
                unsafe { &*(core::ptr::from_ref(s) as *const Self) }
            }
        }

        impl Borrow<Label> for LabelBuf {
            fn borrow(&self) -> &Label {
                Label::new(&self.0)
            }
        }

        impl ToOwned for Label {
            type Owned = LabelBuf;

            fn to_owned(&self) -> LabelBuf {
                LabelBuf(self.0.to_owned())
            }
        }

        impl IsBase for Label {}
        impl IsBase for LabelBuf {}
        // SAFETY: No custom drop side effects.
        unsafe impl PureDrop for LabelBuf {}
        // SAFETY: Reduces to the idempotent `str` view.
        unsafe impl HasView for Label {
            type View = str;
            fn view(&self) -> &str {
                &self.0
            }
        }
        // SAFETY: Shares the same `str` canonical view as `Label`.
        unsafe impl HasView for LabelBuf {
            type View = str;
            fn view(&self) -> &str {
                self.0.as_str()
            }
        }
        // SAFETY: `LabelBuf::borrow` simply reinterprets the inner `String`'s `&str`; total, side-effect-free, and semantically consistent.
        unsafe impl PureBorrow<Label> for LabelBuf {}
        // SAFETY: `to_owned()` copies UTF-8 bytes faithfully and `LabelBuf::View == str == Label::View`.
        unsafe impl PureToOwned for Label {}

        let borrowed: Subset<IsNonEmpty, Cow<'_, Label>> =
            Subset::try_from_val(Cow::Borrowed(Label::new("fy"))).expect("non-empty");
        let owned: Subset<IsNonEmpty, Cow<'_, Label>> =
            Subset::try_from_val(Cow::Owned(LabelBuf(String::from("fy")))).expect("non-empty");
        assert_eq!(borrowed.clone().view().as_base(), "fy");
        assert_eq!(owned.clone().view().as_base(), "fy");
        assert_eq!(borrowed, owned);
    }
}
