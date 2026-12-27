//! [`Index<0>`], [`IndexFromEnd<0>`], and [`TryIndex<I>`] implementations for `alloc` sequence views ([`DequeView`]),
//! plus [`RawSliceCarrier`] implementations for heap-allocated contiguous slice carriers (`Vec` / `Box` / `Rc` / `Arc` / `Cow` / `Pin`).

use alloc::borrow::{Cow, ToOwned};
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::pin::Pin;

use crate::pure::func::BaseFunc;
use crate::pure::ty::{HasBase, PureBorrow};
use crate::pure::view::{DequeView, HasView};

use super::{HasNonEmptyDeque, Index, IndexFromEnd, RawSliceCarrier, TryIndex};

impl<T> RawSliceCarrier for Vec<T> {
    type Elem = T;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[T] {
        self.as_slice()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for Box<C> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for Rc<C> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for Arc<C> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for Pin<Box<C>> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for Pin<Rc<C>> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<C: ?Sized + RawSliceCarrier> RawSliceCarrier for Pin<Arc<C>> {
    type Elem = C::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[C::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

impl<B: ?Sized + ToOwned + RawSliceCarrier> RawSliceCarrier for Cow<'_, B>
where
    B::Owned: PureBorrow<B>,
{
    type Elem = B::Elem;

    #[inline]
    fn as_raw_slice_carrier(&self) -> &[B::Elem] {
        (**self).as_raw_slice_carrier()
    }
}

// SAFETY: `DequeView::get` safely accesses by logical index and returns `None` when out of bounds, completely hiding ring-buffer segmentation.
unsafe impl<'a, const I: usize, T: HasView, C: ?Sized + HasBase<Base = DequeView<T>>>
    BaseFunc<TryIndex<I>, (&'a C, PhantomData<&'a DequeView<T>>)> for DequeView<T>
{
    type Output = Option<&'a T::View>;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a DequeView<T>>)) -> Option<&'a T::View> {
        view.as_base().get(I)
    }
}

// SAFETY: The sealed monotonic marker `HasNonEmptyDeque<T>` statically guarantees that the underlying deque of `view.as_base()` is non-empty, so `front()` always returns `Some`.
unsafe impl<'a, T: HasView, C: ?Sized + HasNonEmptyDeque<T>>
    BaseFunc<Index<0>, (&'a C, PhantomData<&'a DequeView<T>>)> for DequeView<T>
{
    type Output = &'a T::View;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a DequeView<T>>)) -> &'a T::View {
        if let Some(head) = view.as_base().front() {
            head
        } else {
            debug_assert!(
                false,
                "Index<0> invariant violated: HasNonEmptyDeque witness on empty deque"
            );
            // SAFETY: `view` carries `HasNonEmptyDeque<T>`, statically guaranteeing `view.as_base()` has length `>= 1`.
            unsafe { core::hint::unreachable_unchecked() }
        }
    }
}

// SAFETY: The sealed monotonic marker `HasNonEmptyDeque<T>` statically guarantees that the underlying deque of `view.as_base()` is non-empty, so `back()` always returns `Some`.
unsafe impl<'a, T: HasView, C: ?Sized + HasNonEmptyDeque<T>>
    BaseFunc<IndexFromEnd<0>, (&'a C, PhantomData<&'a DequeView<T>>)> for DequeView<T>
{
    type Output = &'a T::View;

    #[inline]
    fn call((view, _): (&'a C, PhantomData<&'a DequeView<T>>)) -> &'a T::View {
        if let Some(tail) = view.as_base().back() {
            tail
        } else {
            debug_assert!(
                false,
                "IndexFromEnd<0> invariant violated: HasNonEmptyDeque witness on empty deque"
            );
            // SAFETY: `view` carries `HasNonEmptyDeque<T>`, statically guaranteeing `view.as_base()` has length `>= 1`.
            unsafe { core::hint::unreachable_unchecked() }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::collections::VecDeque;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::func::cmp::Gt0;
    use crate::func::int::IsEven;
    use crate::func::len::IsNonEmpty;
    use crate::func::wire::single::Then;
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    use super::{Index, TryIndex};
    use crate::func::index::IndexLast;

    #[test]
    fn vec_and_vecdeque_try_index_and_non_empty_index0_monotonic_work() {
        #[derive(Debug, Clone, PartialEq)]
        struct Sample(f64, u8);

        type HeadGt0 = Then<Index<0>, Gt0>;
        type HeadEven = Then<Index<0>, IsEven>;

        // 1. `Vec<i32>` automatically shares `TryIndex` and `HasNonEmptySlice -> Index<0>` via `SliceView`
        let v: Vec<i32> = vec![10, -3];
        assert_eq!(TryIndex::<0>::call(&v), Some(&10));
        assert_eq!(TryIndex::<2>::call(&v), None);
        let v_non_empty: Subset<IsNonEmpty, Vec<i32>> = Subset::try_from_val(v).expect("non-empty");
        let v_head_pos: Subset<HeadGt0, _> = Subset::try_from_val(v_non_empty).expect("10 > 0");
        let v_head_pos_even: Subset<HeadEven, _> =
            Subset::try_from_val(v_head_pos).expect("10 is even");
        assert_eq!(*Index::<0>::call(&v_head_pos_even), 10);

        // 2. A wrapped-around `VecDeque<i32>` likewise shares the same `HeadGt0` / `HeadEven` and `TryIndex`
        let mut dq = VecDeque::with_capacity(4);
        dq.push_back(-9);
        dq.push_back(8);
        let _ = dq.pop_front();
        dq.push_back(11);
        dq.push_back(12);
        assert_eq!(TryIndex::<0>::call(&dq), Some(&8));
        assert_eq!(TryIndex::<2>::call(&dq), Some(&12));
        assert_eq!(TryIndex::<3>::call(&dq), None);

        let dq_non_empty: Subset<IsNonEmpty, VecDeque<i32>> =
            Subset::try_from_val(dq).expect("non-empty");
        let dq_head_pos: Subset<HeadGt0, _> = Subset::try_from_val(dq_non_empty).expect("8 > 0");
        let dq_head_pos_even: Subset<HeadEven, _> =
            Subset::try_from_val(dq_head_pos).expect("8 is even");
        assert_eq!(*Index::<0>::call(&dq_head_pos_even), 8);
        assert_eq!(*IndexLast::call(&dq_head_pos_even), 12);

        // 3. Branchless `first_inner` / `last_inner` / `split_*_inner` on `Vec` / `Box` / `Rc` / `Arc` / `Cow` / `Pin<Box/Rc/Arc>`
        let sv: Subset<IsNonEmpty, Vec<Sample>> =
            Subset::try_from_val(vec![Sample(0.5, 1), Sample(1.5, 2)]).expect("non-empty");
        assert_eq!(sv.first_inner().1, 1);
        assert_eq!(sv.last_inner().1, 2);
        assert_eq!(sv.split_first_inner().0.1, 1);
        assert_eq!(sv.split_last_inner().0.1, 2);

        let sb: Subset<IsNonEmpty, alloc::boxed::Box<[Sample]>> =
            Subset::try_from_val(vec![Sample(1.0, 3), Sample(2.0, 4)].into_boxed_slice())
                .expect("non-empty");
        assert_eq!(sb.first_inner().1, 3);
        assert_eq!(sb.last_inner().1, 4);

        let sr: Subset<IsNonEmpty, alloc::rc::Rc<[Sample]>> =
            Subset::try_from_val(alloc::rc::Rc::from([Sample(3.0, 5)])).expect("non-empty");
        assert_eq!(sr.last_inner().1, 5);

        let sa: Subset<IsNonEmpty, alloc::sync::Arc<[Sample]>> =
            Subset::try_from_val(alloc::sync::Arc::from([Sample(4.0, 6)])).expect("non-empty");
        assert_eq!(sa.first_inner().1, 6);

        let sc: Subset<IsNonEmpty, alloc::borrow::Cow<'_, [Sample]>> =
            Subset::try_from_val(alloc::borrow::Cow::Owned(vec![Sample(5.0, 7)])).expect("ne");
        assert_eq!(sc.first_inner().1, 7);

        let spb: Subset<IsNonEmpty, core::pin::Pin<alloc::boxed::Box<[Sample]>>> =
            Subset::try_from_val(core::pin::Pin::new(vec![Sample(6.0, 8)].into_boxed_slice()))
                .expect("ne");
        assert_eq!(spb.first_inner().1, 8);
        let spr: Subset<IsNonEmpty, core::pin::Pin<alloc::rc::Rc<[Sample]>>> =
            Subset::try_from_val(core::pin::Pin::new(alloc::rc::Rc::from([Sample(7.0, 9)])))
                .expect("ne");
        assert_eq!(spr.first_inner().1, 9);
        let spa: Subset<IsNonEmpty, core::pin::Pin<alloc::sync::Arc<[Sample]>>> =
            Subset::try_from_val(core::pin::Pin::new(alloc::sync::Arc::from([Sample(
                8.0, 10,
            )])))
            .expect("ne");
        assert_eq!(spa.first_inner().1, 10);

        // `Vec<Cell<u8>>` (elements have interior mutability and do not implement `HasView`) can safely use `first_inner`/`last_inner`
        let cell_vec = Subset::<IsNonEmpty, Vec<core::cell::Cell<u8>>>::try_from_val(vec![
            core::cell::Cell::new(11),
            core::cell::Cell::new(22),
        ])
        .expect("non-empty cell vec");
        assert_eq!(cell_vec.first_inner().get(), 11);
        assert_eq!(cell_vec.last_inner().get(), 22);

        // Single-element wrapped-around `VecDeque`: `Index<0>` and `IndexLast` return the same element
        let mut single_dq = VecDeque::with_capacity(4);
        single_dq.push_back(1_i32);
        single_dq.push_back(2);
        let _ = single_dq.pop_front();
        let _ = single_dq.pop_front();
        single_dq.push_back(42);
        let ne_single_dq =
            Subset::<IsNonEmpty, VecDeque<i32>>::try_from_val(single_dq).expect("ne");
        assert_eq!(*Index::<0>::call(&ne_single_dq), 42);
        assert_eq!(*IndexLast::call(&ne_single_dq), 42);
    }
}
