//! [`Index<0>`] and [`TryIndex<I>`] implementations for `alloc` sequence views ([`DequeView`]; `Vec<T>`, `Box<[T]>`, and `Cow<[T]>` are already covered via [`SliceView`](crate::pure::view::SliceView)).

use core::marker::PhantomData;

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;
use crate::pure::view::{DequeView, HasView};

use super::{HasNonEmptyDeque, Index, TryIndex};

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

    #[test]
    fn vec_and_vecdeque_try_index_and_non_empty_index0_monotonic_work() {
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
    }
}
