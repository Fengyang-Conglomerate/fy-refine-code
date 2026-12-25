//! [`Len`], [`IsEmpty`], and [`IsNonEmpty`] implementations for `alloc` container views (`DequeView`, `ListView`, `HeapView`, `BTreeSetView`, `BTreeMapView`).

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;
use crate::pure::view::{BTreeMapView, BTreeSetView, DequeView, HeapView, ListView};

use super::{IsEmpty, IsNonEmpty, Len};

macro_rules! impl_single_param_view_len {
    ($($View:ident),+ $(,)?) => {
        $(
            // SAFETY: Standard collection views have constant element counts without `&mut` (imposing no purity requirement on element `T`), covering arbitrary `Subset` layers.
            unsafe impl<'a, T, C: ?Sized + HasBase<Base = $View<T>>> BaseFunc<Len, &'a C>
                for $View<T>
            {
                type Output = usize;
                #[inline]
                fn call(v: &'a C) -> usize {
                    v.as_base().len()
                }
            }

            // SAFETY: Strictly complementary to `IsNonEmpty`.
            unsafe impl<'a, T, C: ?Sized + HasBase<Base = $View<T>>> BaseFunc<IsEmpty, &'a C>
                for $View<T>
            {
                type Output = bool;
                #[inline]
                fn call(v: &'a C) -> bool {
                    v.as_base().is_empty()
                }
            }

            // SAFETY: Strictly complementary to `IsEmpty`.
            unsafe impl<'a, T, C: ?Sized + HasBase<Base = $View<T>>> BaseFunc<IsNonEmpty, &'a C>
                for $View<T>
            {
                type Output = bool;
                #[inline]
                fn call(v: &'a C) -> bool {
                    !v.as_base().is_empty()
                }
            }
        )+
    };
}

impl_single_param_view_len!(DequeView, ListView, HeapView, BTreeSetView);

// SAFETY: `BTreeMapView<K, V>` has a constant entry count without `&mut`, covering arbitrary `Subset` layers.
unsafe impl<'a, K, V, C: ?Sized + HasBase<Base = BTreeMapView<K, V>>> BaseFunc<Len, &'a C>
    for BTreeMapView<K, V>
{
    type Output = usize;
    #[inline]
    fn call(m: &'a C) -> usize {
        m.as_base().len()
    }
}

// SAFETY: Strictly complementary to `IsNonEmpty`.
unsafe impl<'a, K, V, C: ?Sized + HasBase<Base = BTreeMapView<K, V>>> BaseFunc<IsEmpty, &'a C>
    for BTreeMapView<K, V>
{
    type Output = bool;
    #[inline]
    fn call(m: &'a C) -> bool {
        m.as_base().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, K, V, C: ?Sized + HasBase<Base = BTreeMapView<K, V>>> BaseFunc<IsNonEmpty, &'a C>
    for BTreeMapView<K, V>
{
    type Output = bool;
    #[inline]
    fn call(m: &'a C) -> bool {
        !m.as_base().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use alloc::borrow::Cow;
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

    use crate::func::cmp::GtConst;
    use crate::func::constant::{Const, Usize};
    use crate::func::len::{IsEmpty, IsNonEmpty, Len};
    use crate::func::logic::AndPair;
    use crate::func::wire::pair::SplitPairRef;
    use crate::func::wire::single::{ByRef, Then};
    use crate::pure::func::{BaseFunc, PureFunc};
    use crate::pure::pred::AutoNot;
    use crate::pure::ty::IsBase;
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    #[test]
    fn alloc_owned_strings_and_collections_with_interior_mutable_elements_work() {
        type LenGt1 = Then<Len, ByRef<GtConst<Const<Usize<1>>>>>;

        let checked_str: Subset<IsNonEmpty, String> =
            Subset::try_from_val(String::from("fy")).expect("non-empty String");
        assert_eq!(Len::call(&checked_str), 2);
        let longer_str: Subset<LenGt1, Subset<IsNonEmpty, String>> =
            Subset::try_from_val(checked_str).expect("len 2 > 1");
        assert_eq!(Len::call(&longer_str), 2);

        let empty_s: Subset<IsEmpty, String> =
            Subset::<IsNonEmpty, String>::try_from_val(String::new())
                .expect_err("empty String")
                .into_subset();
        assert_eq!(Len::call(&empty_s), 0);

        let cs: Subset<IsNonEmpty, CString> =
            Subset::try_from_val(CString::new("abc").expect("valid cstr"))
                .expect("non-empty CString");
        assert_eq!(Len::call(&cs), 3);

        let cell_vec: Subset<LenGt1, Vec<Cell<u8>>> =
            Subset::try_from_val(vec![Cell::new(10), Cell::new(20)]).expect("len 2 > 1");
        cell_vec.as_inner()[0].set(77);
        assert_eq!(Len::call(&cell_vec), 2);

        let mut deque: VecDeque<RefCell<u8>> = VecDeque::new();
        assert!(IsEmpty::call(&deque));
        deque.push_back(RefCell::new(1));
        let checked_deque: Subset<IsNonEmpty, VecDeque<RefCell<u8>>> =
            Subset::try_from_val(deque).expect("non-empty VecDeque");
        *checked_deque.as_inner()[0].borrow_mut() = 42;
        assert_eq!(Len::call(&checked_deque), 1);

        let mut list: LinkedList<Cell<i32>> = LinkedList::new();
        list.push_back(Cell::new(-5));
        assert_eq!(Len::call(&list), 1);
        assert!(IsNonEmpty::call(&list));

        let mut bset: BTreeSet<u32> = BTreeSet::new();
        assert!(IsEmpty::call(&bset));
        bset.insert(9);
        assert_eq!(Len::call(&bset), 1);

        let mut bmap: BTreeMap<u8, RefCell<String>> = BTreeMap::new();
        bmap.insert(1, RefCell::new(String::from("v1")));
        let checked_bmap: Subset<IsNonEmpty, BTreeMap<u8, RefCell<String>>> =
            Subset::try_from_val(bmap).expect("non-empty BTreeMap");
        checked_bmap
            .as_inner()
            .get(&1)
            .expect("key 1")
            .borrow_mut()
            .push_str("+mut");
        assert_eq!(Len::call(&checked_bmap), 1);

        let mut heap: BinaryHeap<i32> = BinaryHeap::new();
        assert!(IsEmpty::call(&heap));
        heap.push(3);
        heap.push(8);
        assert_eq!(Len::call(&heap), 2);
        assert!(IsNonEmpty::call(&heap));
    }

    #[test]
    fn shared_refs_smart_ptrs_and_cow_slices_work() {
        type BothNonEmpty = Then<SplitPairRef, AndPair<IsNonEmpty, IsNonEmpty>>;

        let owned_str_ref: Subset<IsNonEmpty, &str> =
            Subset::try_from_val("borrowed").expect("non-empty &str");
        assert_eq!(Len::call(&owned_str_ref), 8);

        let pair_ok: Subset<BothNonEmpty, (&str, &[u8])> =
            Subset::try_from_val(("tag", &[1_u8, 2_u8][..])).expect("both non-empty");
        assert_eq!(pair_ok.as_inner().0, "tag");

        let boxed_str: Subset<IsNonEmpty, Box<str>> =
            Subset::try_from_val(Box::<str>::from("box")).expect("non-empty Box<str>");
        assert_eq!(Len::call(&boxed_str), 3);

        let rc_cells: Rc<[Cell<u8>]> = Rc::from([Cell::new(1_u8), Cell::new(2_u8)]);
        let checked_rc: Subset<IsNonEmpty, Rc<[Cell<u8>]>> =
            Subset::try_from_val(rc_cells).expect("non-empty Rc<[Cell<u8>]>");
        checked_rc.as_inner()[1].set(88);
        assert_eq!(Len::call(&checked_rc), 2);

        let shared_vec: Rc<Vec<u8>> = Rc::new(vec![10, 20]);
        let mut outside_clone: Rc<Vec<u8>> = Rc::clone(&shared_vec);
        let guarded_rc: Subset<IsNonEmpty, Rc<Vec<u8>>> =
            Subset::try_from_val(shared_vec).expect("non-empty Rc<Vec<u8>>");
        Rc::make_mut(&mut outside_clone).clear();
        assert!(outside_clone.is_empty());
        assert_eq!(Len::call(&guarded_rc), 2);

        let arc_cstr: Subset<IsNonEmpty, Arc<CStr>> =
            Subset::try_from_val(Arc::<CStr>::from(c"arc")).expect("non-empty Arc<CStr>");
        assert_eq!(Len::call(&arc_cstr), 3);

        let cow_str: Subset<IsNonEmpty, Cow<'_, str>> =
            Subset::try_from_val(Cow::Owned(String::from("cow"))).expect("non-empty Cow<str>");
        assert_eq!(Len::call(&cow_str), 3);

        let ffi_cow: Subset<IsNonEmpty, Cow<'_, CStr>> =
            Subset::try_from_val(Cow::Owned(CString::new("hi").expect("cstr")))
                .expect("non-empty Cow<CStr>");
        assert_eq!(Len::call(&ffi_cow), 2);

        let raw_refcells = [RefCell::new(5_u8)];
        let cow_slice: Cow<'_, [RefCell<u8>]> = Cow::Borrowed(&raw_refcells);
        let checked_cow: Subset<IsNonEmpty, Cow<'_, [RefCell<u8>]>> =
            Subset::try_from_val(cow_slice).expect("non-empty Cow<[RefCell<u8>]>");
        assert_eq!(Len::call(&checked_cow), 1);
    }

    #[test]
    fn custom_subset_specialization_has_no_conflict_and_dispatches_behind_ptrs() {
        #[derive(Debug)]
        struct MyStruct {
            a: u8,
            b: Vec<u8>,
        }
        impl IsBase for MyStruct {}
        // SAFETY: This test only observes `a` and `b.is_empty()`.
        unsafe impl HasView for MyStruct {
            type View = Self;
            fn view(&self) -> &Self {
                self
            }
        }

        #[derive(Debug)]
        struct AEq2AndNonEmpty;
        impl AutoNot for AEq2AndNonEmpty {}
        // SAFETY: Reads immutable fields `a == 2 && !b.is_empty()`, logically entailing `!b.is_empty()`.
        unsafe impl<'a> PureFunc<&'a MyStruct> for AEq2AndNonEmpty {
            type Output = bool;
            fn call(x: &'a MyStruct) -> bool {
                x.a == 2 && !x.b.is_empty()
            }
        }

        // SAFETY: Reads `b.is_empty()` on raw `MyStruct`, complementary to `IsNonEmpty`.
        unsafe impl<'a> BaseFunc<IsEmpty, &'a MyStruct> for MyStruct {
            type Output = bool;
            fn call(x: &'a MyStruct) -> bool {
                x.b.is_empty()
            }
        }
        // SAFETY: Strictly complementary to `IsEmpty`.
        unsafe impl<'a> BaseFunc<IsNonEmpty, &'a MyStruct> for MyStruct {
            type Output = bool;
            fn call(x: &'a MyStruct) -> bool {
                !x.b.is_empty()
            }
        }
        // SAFETY: `AEq2AndNonEmpty` statically certifies `!x.b.is_empty()`, so `IsEmpty` agrees with the base carrier and specializes to constant `false`.
        unsafe impl<'a> BaseFunc<IsEmpty, &'a Subset<AEq2AndNonEmpty, MyStruct>> for MyStruct {
            type Output = bool;
            fn call(_: &'a Subset<AEq2AndNonEmpty, MyStruct>) -> bool {
                false
            }
        }
        // SAFETY: Strictly complementary to the subset-specialized `IsEmpty`, always returning `true`.
        unsafe impl<'a> BaseFunc<IsNonEmpty, &'a Subset<AEq2AndNonEmpty, MyStruct>> for MyStruct {
            type Output = bool;
            fn call(_: &'a Subset<AEq2AndNonEmpty, MyStruct>) -> bool {
                true
            }
        }

        #[derive(Debug)]
        struct SubOnly(u8);
        impl IsBase for SubOnly {}
        // SAFETY: Scalar wrapper has no interior mutability.
        unsafe impl HasView for SubOnly {
            type View = Self;
            fn view(&self) -> &Self {
                self
            }
        }

        #[derive(Debug)]
        struct TagOk;
        impl AutoNot for TagOk {}
        // SAFETY: Reads immutable scalar field.
        unsafe impl<'a> PureFunc<&'a SubOnly> for TagOk {
            type Output = bool;
            fn call(x: &'a SubOnly) -> bool {
                x.0 == 2
            }
        }
        // SAFETY: Subset-specific emptiness implementation.
        unsafe impl<'a> BaseFunc<IsEmpty, &'a Subset<TagOk, SubOnly>> for SubOnly {
            type Output = bool;
            fn call(_: &'a Subset<TagOk, SubOnly>) -> bool {
                false
            }
        }
        // SAFETY: Strictly complementary to `IsEmpty`.
        unsafe impl<'a> BaseFunc<IsNonEmpty, &'a Subset<TagOk, SubOnly>> for SubOnly {
            type Output = bool;
            fn call(_: &'a Subset<TagOk, SubOnly>) -> bool {
                true
            }
        }

        let raw_item = MyStruct {
            a: 2,
            b: vec![9_u8],
        };
        assert!(IsNonEmpty::call(&raw_item));
        let refined_item: Subset<AEq2AndNonEmpty, MyStruct> =
            Subset::try_from_val(raw_item).expect("a == 2 && !b.is_empty()");
        assert!(!IsEmpty::call(&refined_item));
        assert!(IsNonEmpty::call(&refined_item));

        let sub_only: Subset<TagOk, SubOnly> = Subset::try_from_val(SubOnly(2)).expect("tag == 2");
        let sub_only_ref: &Subset<TagOk, SubOnly> = &sub_only;
        assert!(IsNonEmpty::call(&sub_only_ref));
        let boxed_sub_only: Box<Subset<TagOk, SubOnly>> = Box::new(sub_only);
        assert!(IsNonEmpty::call(&boxed_sub_only));
    }
}
