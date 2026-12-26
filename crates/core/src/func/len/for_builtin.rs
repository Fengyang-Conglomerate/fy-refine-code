//! [`Len`], [`IsEmpty`], and [`IsNonEmpty`] implementations for Rust built-in canonical sequence views (`str`, `SliceView<T>`, `ArrayView<T, N>`).

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;
use crate::pure::view::{ArrayView, SliceView};

use super::{IsEmpty, IsNonEmpty, Len};

// SAFETY: `str` length is immutable without `&mut`, automatically covering `str`/`String`/`Box<str>`/`Rc<str>`/`Arc<str>`/`Cow<str>`/`&str` and arbitrary `Subset` layers.
unsafe impl<'a, C: ?Sized + HasBase<Base = str>> BaseFunc<Len, &'a C> for str {
    type Output = usize;
    #[inline]
    fn call(s: &'a C) -> usize {
        s.as_base().len()
    }
}

// SAFETY: Strictly complementary to `IsNonEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = str>> BaseFunc<IsEmpty, &'a C> for str {
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        s.as_base().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = str>> BaseFunc<IsNonEmpty, &'a C> for str {
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        !s.as_base().is_empty()
    }
}

// SAFETY: `SliceView<T>` covers `[T]`/`Vec<T>`/`Box<[T]>`/`Rc<[T]>`/`Arc<[T]>`/`Cow<[T]>` and arbitrary `Subset` layers, with no purity requirement on element `T`.
unsafe impl<'a, T, C: ?Sized + HasBase<Base = SliceView<T>>> BaseFunc<Len, &'a C> for SliceView<T> {
    type Output = usize;
    #[inline]
    fn call(s: &'a C) -> usize {
        s.as_base().len()
    }
}

// SAFETY: Strictly complementary to `IsNonEmpty`.
unsafe impl<'a, T, C: ?Sized + HasBase<Base = SliceView<T>>> BaseFunc<IsEmpty, &'a C>
    for SliceView<T>
{
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        s.as_base().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, T, C: ?Sized + HasBase<Base = SliceView<T>>> BaseFunc<IsNonEmpty, &'a C>
    for SliceView<T>
{
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        !s.as_base().is_empty()
    }
}

// SAFETY: `ArrayView<T, N>` always has compile-time constant length `N`, imposing no purity requirement on `T` and covering arbitrary `Subset` layers.
unsafe impl<'a, T, const N: usize, C: ?Sized + HasBase<Base = ArrayView<T, N>>> BaseFunc<Len, &'a C>
    for ArrayView<T, N>
{
    type Output = usize;
    #[inline]
    fn call(_: &'a C) -> usize {
        N
    }
}

// SAFETY: Compile-time constant emptiness check `N == 0`, strictly complementary to `IsNonEmpty`.
unsafe impl<'a, T, const N: usize, C: ?Sized + HasBase<Base = ArrayView<T, N>>>
    BaseFunc<IsEmpty, &'a C> for ArrayView<T, N>
{
    type Output = bool;
    #[inline]
    fn call(_: &'a C) -> bool {
        N == 0
    }
}

// SAFETY: Compile-time constant non-emptiness check `N != 0`, strictly complementary to `IsEmpty`.
unsafe impl<'a, T, const N: usize, C: ?Sized + HasBase<Base = ArrayView<T, N>>>
    BaseFunc<IsNonEmpty, &'a C> for ArrayView<T, N>
{
    type Output = bool;
    #[inline]
    fn call(_: &'a C) -> bool {
        N != 0
    }
}

#[cfg(test)]
mod tests {
    use core::cell::{Cell, RefCell};

    use crate::func::cmp::GtConst;
    use crate::func::constant::{Const, Usize};
    use crate::func::len::{IsEmpty, IsNonEmpty, Len};
    use crate::func::wire::single::{ByRef, Then};
    use crate::pure::func::{BaseFunc, PureFunc};
    use crate::pure::pred::Not;
    use crate::pure::ty::IsBase;
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    const fn assert_same_type<A, B>()
    where
        A: IntoType<Is = B>,
    {
    }
    trait IntoType {
        type Is;
    }
    impl<T> IntoType for T {
        type Is = T;
    }

    #[derive(Debug)]
    struct HeadOnlyList {
        has_head: bool,
    }
    impl IsBase for HeadOnlyList {}
    // SAFETY: Immutable boolean field; serves as its own idempotent view.
    unsafe impl HasView for HeadOnlyList {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }

    // SAFETY: Directly reads the immutable `has_head` field, complementary to `IsEmpty`.
    unsafe impl<'a> BaseFunc<IsNonEmpty, &'a HeadOnlyList> for HeadOnlyList {
        type Output = bool;
        fn call(list: &'a HeadOnlyList) -> bool {
            list.has_head
        }
    }

    // SAFETY: Negation of `has_head`, strictly complementary to `IsNonEmpty`.
    unsafe impl<'a> BaseFunc<IsEmpty, &'a HeadOnlyList> for HeadOnlyList {
        type Output = bool;
        fn call(list: &'a HeadOnlyList) -> bool {
            !list.has_head
        }
    }

    #[test]
    fn builtin_slices_arrays_str_and_len_less_custom_list_work() {
        type LenGt2 = Then<Len, ByRef<GtConst<Const<Usize<2>>>>>;

        assert_same_type::<Not<IsEmpty>, IsNonEmpty>();
        assert_same_type::<Not<IsNonEmpty>, IsEmpty>();

        assert_eq!(Len::call("fy"), 2);
        assert!(IsEmpty::call(""));
        assert!(!IsNonEmpty::call(""));
        let non_empty_str: &Subset<IsNonEmpty, str> =
            Subset::try_from_ref("hello").expect("non-empty str");
        assert_eq!(Len::call(non_empty_str), 5);
        let long_str: &Subset<LenGt2, Subset<IsNonEmpty, str>> =
            Subset::try_from_ref(non_empty_str).expect("5 > 2");
        assert_eq!(long_str.as_base(), "hello");

        let empty_str: &Subset<IsEmpty, str> = Subset::<IsNonEmpty, str>::try_from_ref("")
            .expect_err("empty str")
            .into_subset();
        assert_eq!(empty_str.as_inner(), "");

        let cells: &[Cell<u8>] = &[Cell::new(1), Cell::new(2), Cell::new(3)];
        let checked_cells: &Subset<IsNonEmpty, [Cell<u8>]> =
            Subset::try_from_ref(cells).expect("non-empty cell slice");
        checked_cells.as_inner()[0].set(99);
        assert_eq!(Len::call(checked_cells), 3);

        let gt2_cells: &Subset<LenGt2, [Cell<u8>]> =
            Subset::try_from_ref(cells).expect("len 3 > 2");
        assert_eq!(gt2_cells.as_inner()[0].get(), 99);

        let arr_empty: [RefCell<u8>; 0] = [];
        let arr_two: [RefCell<u8>; 2] = [RefCell::new(5), RefCell::new(6)];
        assert_eq!(Len::call(&arr_empty), 0);
        assert!(IsEmpty::call(&arr_empty));
        assert_eq!(Len::call(&arr_two), 2);
        assert!(IsNonEmpty::call(&arr_two));

        let ok_list: Subset<IsNonEmpty, HeadOnlyList> =
            Subset::try_from_val(HeadOnlyList { has_head: true }).expect("has head");
        assert!(ok_list.as_inner().has_head);
    }
}
