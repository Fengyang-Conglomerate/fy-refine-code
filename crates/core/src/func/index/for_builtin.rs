//! [`Index<I>`] and [`TryIndex<I>`] implementations for Rust built-in fixed-length array views [`ArrayView`] and slice views [`SliceView`].

use core::marker::PhantomData;

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;
use crate::pure::view::{ArrayView, HasView, SliceView};

use super::{HasNonEmptySlice, Index, TryIndex};

// SAFETY: The inline `const { assert!(I < N) }` statically rejects out-of-bounds indices at compile time (zero runtime checks, zero drops),
// borrowing element `I` read-only on `ArrayView<T, N>` of any length (including large/generic `[T; N]`) across arbitrary `Subset` layers.
// Note: until Rust stabilizes `generic_const_exprs`, monomorphizing a dead branch containing `Index<0>` on an empty array `[T; 0]`
// (e.g., `AndThen<IsNonEmpty, Then<Index<0>, ...>>`) triggers `E0080` at compile time; for variable-length or empty arrays, prefer slice views `&[T]` or `TryIndex<I>`.
unsafe impl<
    'a,
    const I: usize,
    const N: usize,
    T: HasView,
    C: ?Sized + HasBase<Base = ArrayView<T, N>>,
> BaseFunc<Index<I>, (&'a C, PhantomData<&'a ArrayView<T, N>>)> for ArrayView<T, N>
{
    type Output = &'a T::View;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a ArrayView<T, N>>)) -> &'a T::View {
        const {
            assert!(I < N, "Index<I> out of bounds for ArrayView<T, N>");
        }
        view.as_base().as_raw_array()[I].view()
    }
}

// SAFETY: `ArrayView::get` safely returns `None` when out of bounds for any `I` and `N`, and element access is guarded by the `T: HasView` firewall.
unsafe impl<
    'a,
    const I: usize,
    const N: usize,
    T: HasView,
    C: ?Sized + HasBase<Base = ArrayView<T, N>>,
> BaseFunc<TryIndex<I>, (&'a C, PhantomData<&'a ArrayView<T, N>>)> for ArrayView<T, N>
{
    type Output = Option<&'a T::View>;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a ArrayView<T, N>>)) -> Option<&'a T::View> {
        view.as_base().get(I)
    }
}

// SAFETY: `SliceView::get` safely returns `None` when out of bounds, covering `[T]`, `Vec<T>`, `Box<[T]>`, `Cow<[T]>`, and arbitrary `Subset` layers.
unsafe impl<'a, const I: usize, T: HasView, C: ?Sized + HasBase<Base = SliceView<T>>>
    BaseFunc<TryIndex<I>, (&'a C, PhantomData<&'a SliceView<T>>)> for SliceView<T>
{
    type Output = Option<&'a T::View>;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a SliceView<T>>)) -> Option<&'a T::View> {
        view.as_base().get(I)
    }
}

// SAFETY: The sealed monotonic marker `HasNonEmptySlice<T>` statically guarantees `view.as_base()` has length `>= 1`, so index 0 is never out of bounds and accesses only a read-only view.
unsafe impl<'a, T: HasView, C: ?Sized + HasNonEmptySlice<T>>
    BaseFunc<Index<0>, (&'a C, PhantomData<&'a SliceView<T>>)> for SliceView<T>
{
    type Output = &'a T::View;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a SliceView<T>>)) -> &'a T::View {
        let slice = view.as_base().as_raw_slice();
        debug_assert!(
            !slice.is_empty(),
            "Index<0> invariant violated: HasNonEmptySlice witness on empty slice"
        );
        // SAFETY: `view` carries `HasNonEmptySlice<T>`, statically guaranteeing `slice.len() >= 1`.
        unsafe { slice.get_unchecked(0) }.view()
    }
}

#[cfg(test)]
mod tests {
    use crate::func::cmp::Gt0;
    use crate::func::int::IsEven;
    use crate::func::len::IsNonEmpty;
    use crate::func::logic::AndFork;
    use crate::func::wire::single::Then;
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    use super::{Index, TryIndex};

    #[test]
    fn array_index_try_index_and_non_empty_slice_index0_work() {
        use crate::func::proj::Proj;

        type HeadGt0 = Then<Index<0>, Gt0>;
        type HeadEven = Then<Index<0>, IsEven>;
        type HeadAndTailGt0 = AndFork<Then<Index<0>, Gt0>, Then<Index<11>, Gt0>>;
        type HeadAnd63Gt0 = AndFork<Then<Index<0>, Gt0>, Then<Index<63>, Gt0>>;
        type NestedHeadNonEmpty = Then<Index<0>, Then<Proj<0>, IsNonEmpty>>;

        fn check_generic_head<const N: usize>(arr: [i32; N]) -> i32 {
            let sub: Subset<HeadGt0, [i32; N]> = Subset::try_from_val(arr).expect("head > 0");
            *Index::<0>::call(&sub)
        }

        fn check_borrowed_seq<'x>(arr: [&'x str; 2], pairs: [(&'x str, u8); 2]) {
            let sub_arr: Subset<Then<Index<0>, IsNonEmpty>, [&'x str; 2]> =
                Subset::try_from_val(arr).expect("head str non-empty");
            assert_eq!(Index::<0>::call(&sub_arr), arr[0]);
            assert_eq!(TryIndex::<1>::call(&sub_arr), Some(arr[1]));

            let non_empty_slice: &Subset<IsNonEmpty, [&'x str]> =
                Subset::try_from_ref(arr.as_slice()).expect("slice non-empty");
            let head_non_empty: &Subset<Then<Index<0>, IsNonEmpty>, Subset<IsNonEmpty, [&'x str]>> =
                Subset::try_from_ref(non_empty_slice).expect("slice head non-empty");
            assert_eq!(Index::<0>::call(head_non_empty), arr[0]);

            let sub_pairs: Subset<NestedHeadNonEmpty, [(&'x str, u8); 2]> =
                Subset::try_from_val(pairs).expect("nested pair head non-empty");
            assert_eq!(Proj::<0>::call(Index::<0>::call(&sub_pairs)), pairs[0].0);
        }

        // 1. Statically bounds-safe indexing `Index<0>`..`Index<11>` on fixed-length array `[i32; 12]` (never drops other elements)
        let arr12 = [4_i32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9];
        let sub_arr12: Subset<HeadAndTailGt0, [i32; 12]> =
            Subset::try_from_val(arr12).expect("0 and 11 both > 0");
        assert_eq!(*Index::<0>::call(&sub_arr12), 4);
        assert_eq!(*Index::<11>::call(&sub_arr12), 9);
        assert_eq!(TryIndex::<11>::call(&sub_arr12), Some(&9));
        assert_eq!(TryIndex::<12>::call(&sub_arr12), None);

        // Empty arrays support `TryIndex`; arbitrarily large and generic `[T; N]` natively support `Index<I>` (no need for `TryIndex` handling impossible `None`)
        let empty_arr: [u8; 0] = [];
        assert_eq!(TryIndex::<0>::call(&empty_arr), None);
        let mut big_arr = [0_i32; 64];
        big_arr[0] = 7;
        big_arr[63] = 99;
        let sub_big: Subset<HeadAnd63Gt0, [i32; 64]> =
            Subset::try_from_val(big_arr).expect("0 and 63 both > 0");
        assert_eq!(*Index::<0>::call(&sub_big), 7);
        assert_eq!(*Index::<63>::call(&sub_big), 99);
        assert_eq!(TryIndex::<63>::call(&sub_big), Some(&99));
        assert_eq!(TryIndex::<64>::call(&sub_big), None);
        assert_eq!(check_generic_head([5_i32; 32]), 5);

        // 2. The exact same `HeadGt0` predicate reuses directly on non-empty slices, and monotonic inheritance allows stacking `HeadEven` on top!
        let slice: &[i32] = &[6, -1, 5];
        assert_eq!(TryIndex::<0>::call(slice), Some(&6));
        assert_eq!(TryIndex::<5>::call(slice), None);

        let non_empty: &Subset<IsNonEmpty, [i32]> =
            Subset::try_from_ref(slice).expect("non-empty slice");
        let head_pos: &Subset<HeadGt0, Subset<IsNonEmpty, [i32]>> =
            Subset::try_from_ref(non_empty).expect("6 > 0");
        let head_pos_even: &Subset<HeadEven, Subset<HeadGt0, Subset<IsNonEmpty, [i32]>>> =
            Subset::try_from_ref(head_pos).expect("6 is even");
        assert_eq!(*Index::<0>::call(head_pos_even), 6);

        // 3. Non-`'static` lifetime arrays and slices (including tuple arrays whose element `View` carries `'x`) verifying `PredOnView` HRTB compatibility
        let local_a = "fy";
        let local_b = "refine";
        check_borrowed_seq([local_a, local_b], [(local_a, 1), (local_b, 2)]);
    }
}
