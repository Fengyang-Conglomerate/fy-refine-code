//! [`Index<I>`], [`IndexFromEnd<I>`], and [`TryIndex<I>`] implementations for Rust built-in fixed-length array views [`ArrayView`] and slice views [`SliceView`],
//! plus [`RawSliceCarrier`] implementations for built-in contiguous slice/array carriers.

use core::marker::PhantomData;
use core::pin::Pin;

use crate::pure::func::BaseFunc;
use crate::pure::pred::PredOnView;
use crate::pure::ty::HasBase;
use crate::pure::view::{ArrayView, HasView, SliceView};
use crate::subset::Subset;

use super::{HasNonEmptySlice, Index, IndexFromEnd, RawSliceCarrier, TryIndex};

impl<T> RawSliceCarrier for [T] {
    type Elem = T;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[T] {
        self
    }
}

impl<T, const N: usize> RawSliceCarrier for [T; N] {
    type Elem = T;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[T] {
        self.as_slice()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for &C {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for Pin<&C> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<P: PredOnView<C>, C: ?Sized + RawSliceCarrier> RawSliceCarrier for Subset<P, C> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        self.as_inner().as_raw_slice_carrier()
    }
}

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

// SAFETY: The inline `const { assert!(I < N) }` statically rejects out-of-bounds reverse indices at compile time, borrowing the `I`-th element from the end on `ArrayView<T, N>` read-only.
unsafe impl<
    'a,
    const I: usize,
    const N: usize,
    T: HasView,
    C: ?Sized + HasBase<Base = ArrayView<T, N>>,
> BaseFunc<IndexFromEnd<I>, (&'a C, PhantomData<&'a ArrayView<T, N>>)> for ArrayView<T, N>
{
    type Output = &'a T::View;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a ArrayView<T, N>>)) -> &'a T::View {
        let idx = const {
            assert!(I < N, "IndexFromEnd<I> out of bounds for ArrayView<T, N>");
            N.saturating_sub(1).saturating_sub(I)
        };
        view.as_base().as_raw_array()[idx].view()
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

// SAFETY: The sealed monotonic marker `HasNonEmptySlice<T>` statically guarantees `slice.len() >= 1`, so the last index `len - 1` is never out of bounds and accesses only a read-only view.
unsafe impl<'a, T: HasView, C: ?Sized + HasNonEmptySlice<T>>
    BaseFunc<IndexFromEnd<0>, (&'a C, PhantomData<&'a SliceView<T>>)> for SliceView<T>
{
    type Output = &'a T::View;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a SliceView<T>>)) -> &'a T::View {
        let slice = view.as_base().as_raw_slice();
        debug_assert!(
            !slice.is_empty(),
            "IndexFromEnd<0> invariant violated: HasNonEmptySlice witness on empty slice"
        );
        let last_idx = slice.len().saturating_sub(1);
        // SAFETY: `view` carries `HasNonEmptySlice<T>`, statically guaranteeing `slice.len() >= 1`, so `last_idx < slice.len()`.
        unsafe { slice.get_unchecked(last_idx) }.view()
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

    use super::{Index, IndexFromEnd, TryIndex};
    use crate::func::index::IndexLast;

    #[test]
    fn array_index_try_index_and_non_empty_slice_index0_work() {
        use crate::func::proj::Proj;

        #[derive(Debug, PartialEq)]
        struct DailyPoint(f64, u32);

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

        // 4. `IndexFromEnd<I>` / `IndexLast` (reverse array indexing and monotonic last-element access on non-empty slices)
        assert_eq!(*IndexLast::call(&sub_arr12), 9);
        assert_eq!(*IndexFromEnd::<0>::call(&sub_arr12), 9);
        assert_eq!(*IndexFromEnd::<11>::call(&sub_arr12), 4);
        assert_eq!(*IndexLast::call(non_empty), 5);
        assert_eq!(*IndexLast::call(head_pos_even), 5);
        let tail_gt0: &Subset<Then<IndexLast, Gt0>, Subset<IsNonEmpty, [i32]>> =
            Subset::try_from_ref(non_empty).expect("5 > 0");
        assert_eq!(*IndexLast::call(tail_gt0), 5);

        // 5. `Subset::{first_inner, last_inner, split_first_inner, split_last_inner}` (no `Elem: HasView` required)
        let pts = [
            DailyPoint(1.0, 10),
            DailyPoint(2.5, 25),
            DailyPoint(4.0, 40),
        ];
        let ne_pts: &Subset<IsNonEmpty, [DailyPoint]> =
            Subset::try_from_ref(pts.as_slice()).expect("non-empty");
        assert_eq!(ne_pts.first_inner(), &DailyPoint(1.0, 10));
        assert_eq!(ne_pts.last_inner(), &DailyPoint(4.0, 40));
        let (head, tail) = ne_pts.split_first_inner();
        assert_eq!(head, &DailyPoint(1.0, 10));
        assert_eq!(tail.len(), 2);
        let (last, init) = ne_pts.split_last_inner();
        assert_eq!(last, &DailyPoint(4.0, 40));
        assert_eq!(init.len(), 2);
    }

    #[test]
    fn raw_slice_carrier_handles_nested_pin_single_and_generic_arrays() {
        #[derive(Debug, PartialEq)]
        struct DailyPoint(f64, u32);

        fn generic_array_ends<const N: usize>(
            arr: &Subset<IsNonEmpty, [DailyPoint; N]>,
        ) -> (u32, u32) {
            (arr.first_inner().1, arr.last_inner().1)
        }

        let pts = [
            DailyPoint(1.0, 10),
            DailyPoint(2.5, 25),
            DailyPoint(4.0, 40),
        ];
        // Nested `Subset` + references + `Pin<&[DailyPoint]>` likewise work branchlessly
        let ne_pts_ref: Subset<IsNonEmpty, &[DailyPoint]> =
            Subset::try_from_val(pts.as_slice()).expect("non-empty");
        let ne_pts_nested: Subset<crate::func::wire::single::Always<crate::func::logic::True>, _> =
            Subset::try_from_val(ne_pts_ref).expect("always ok");
        assert_eq!(ne_pts_nested.first_inner().1, 10);
        assert_eq!(ne_pts_nested.last_inner().1, 40);

        let pin_slice = core::pin::Pin::new(pts.as_slice());
        let ne_pin: Subset<IsNonEmpty, core::pin::Pin<&[DailyPoint]>> =
            Subset::try_from_val(pin_slice).expect("non-empty");
        assert_eq!(ne_pin.first_inner().1, 10);

        // Single-element slice (empty remainder) and non-empty fixed-length array `[DailyPoint; N]` (generic const `N` with `T: !HasView`)
        let single_pt = [DailyPoint(7.0, 77)];
        let ne_single: &Subset<IsNonEmpty, [DailyPoint]> =
            Subset::try_from_ref(single_pt.as_slice()).expect("single non-empty");
        assert_eq!(
            ne_single.split_first_inner(),
            (&DailyPoint(7.0, 77), &[][..])
        );
        assert_eq!(
            ne_single.split_last_inner(),
            (&DailyPoint(7.0, 77), &[][..])
        );

        let ne_arr =
            Subset::<IsNonEmpty, [DailyPoint; 3]>::try_from_val(pts).expect("non-empty arr");
        assert_eq!(generic_array_ends(&ne_arr), (10, 40));
    }
}
