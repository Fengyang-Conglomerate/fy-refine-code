//! [`BaseFunc`] (by reference via [`TupleView`]) and [`PureFunc`] (by value) implementations of [`Proj<I>`] for Rust built-in `1..=12`-tuples.

use crate::pure::func::{BaseFunc, PureFunc};
use crate::pure::ty::PureDrop;
use crate::pure::view::{HasView, TupleView};

use super::Proj;

macro_rules! impl_tuple_proj {
    // Trailing-element arm (shared reference side supports `$LastT: ?Sized`)
    (
        @walk
        [ $( ($PreT:ident, $pre_var:ident) ),* ],
        [],
        ($LastT:ident, $last_fn:ident, $last_idx:literal, $last_var:ident)
    ) => {
        // SAFETY: `TupleView::$last_fn` calls `HasView::view` only on the trailing component (supporting `?Sized`) without touching any other component; terminating and side-effect free.
        unsafe impl<'a, $($PreT,)* $LastT: ?Sized + HasView>
            BaseFunc<Proj<$last_idx>, &'a TupleView<($($PreT,)* $LastT,)>>
            for TupleView<($($PreT,)* $LastT,)>
        {
            type Output = &'a $LastT::View;

            #[inline]
            fn call(input: &'a TupleView<($($PreT,)* $LastT,)>) -> &'a $LastT::View {
                input.$last_fn()
            }
        }

        // SAFETY: Returns ownership of the trailing component while all dropped sibling components satisfy `PureDrop`, so dropping terminates without side effects.
        unsafe impl<$($PreT: PureDrop,)* $LastT>
            PureFunc<($($PreT,)* $LastT,)> for Proj<$last_idx>
        {
            type Output = $LastT;

            #[inline]
            fn call(($($pre_var,)* val,): ($($PreT,)* $LastT,)) -> $LastT {
                val
            }
        }
    };
    // Non-trailing-element arm (shared reference side allows trailing `$LastT: ?Sized`)
    (
        @walk
        [ $( ($PreT:ident, $pre_var:ident) ),* ],
        [ ($CurT:ident, $cur_fn:ident, $cur_idx:literal, $cur_var:ident) $(, ($RestT:ident, $rest_fn:ident, $rest_idx:literal, $rest_var:ident) )* ],
        ($LastT:ident, $last_fn:ident, $last_idx:literal, $last_var:ident)
    ) => {
        // SAFETY: `TupleView::$cur_fn` calls `HasView::view` only on component `$cur_idx` without touching any other component (including a `?Sized` tail);
        // terminating and side-effect free, with `&'a TupleView<...>` in the trait header supplying implied lifetime bounds.
        unsafe impl<'a, $($PreT,)* $CurT: HasView, $($RestT,)* $LastT: ?Sized>
            BaseFunc<Proj<$cur_idx>, &'a TupleView<($($PreT,)* $CurT, $($RestT,)* $LastT,)>>
            for TupleView<($($PreT,)* $CurT, $($RestT,)* $LastT,)>
        {
            type Output = &'a $CurT::View;

            #[inline]
            fn call(input: &'a TupleView<($($PreT,)* $CurT, $($RestT,)* $LastT,)>) -> &'a $CurT::View {
                input.$cur_fn()
            }
        }

        // SAFETY: Returns ownership of component `$cur_idx` while all dropped sibling components satisfy `PureDrop`, so dropping terminates without panicking or external side effects.
        unsafe impl<$($PreT: PureDrop,)* $CurT, $($RestT: PureDrop,)* $LastT: PureDrop>
            PureFunc<($($PreT,)* $CurT, $($RestT,)* $LastT,)> for Proj<$cur_idx>
        {
            type Output = $CurT;

            #[inline]
            fn call(($($pre_var,)* val, $($rest_var,)* $last_var,): ($($PreT,)* $CurT, $($RestT,)* $LastT,)) -> $CurT {
                val
            }
        }

        impl_tuple_proj!(
            @walk
            [ $( ($PreT, $pre_var), )* ($CurT, $cur_var) ],
            [ $( ($RestT, $rest_fn, $rest_idx, $rest_var) ),* ],
            ($LastT, $last_fn, $last_idx, $last_var)
        );
    };
    ($( ( [ $( ($T:ident, $fn_name:ident, $idx:literal, $var:ident) ),* ], ($LastT:ident, $last_fn:ident, $last_idx:literal, $last_var:ident) ) ),+ $(,)?) => {
        $(
            impl_tuple_proj!(
                @walk
                [],
                [ $( ($T, $fn_name, $idx, $var) ),* ],
                ($LastT, $last_fn, $last_idx, $last_var)
            );
        )+
    };
}

impl_tuple_proj!(
    ([], (T0, f0, 0, _v0)),
    ([(T0, f0, 0, _v0)], (T1, f1, 1, _v1)),
    ([(T0, f0, 0, _v0), (T1, f1, 1, _v1)], (T2, f2, 2, _v2)),
    (
        [(T0, f0, 0, _v0), (T1, f1, 1, _v1), (T2, f2, 2, _v2)],
        (T3, f3, 3, _v3)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3)
        ],
        (T4, f4, 4, _v4)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3),
            (T4, f4, 4, _v4)
        ],
        (T5, f5, 5, _v5)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3),
            (T4, f4, 4, _v4),
            (T5, f5, 5, _v5)
        ],
        (T6, f6, 6, _v6)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3),
            (T4, f4, 4, _v4),
            (T5, f5, 5, _v5),
            (T6, f6, 6, _v6)
        ],
        (T7, f7, 7, _v7)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3),
            (T4, f4, 4, _v4),
            (T5, f5, 5, _v5),
            (T6, f6, 6, _v6),
            (T7, f7, 7, _v7)
        ],
        (T8, f8, 8, _v8)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3),
            (T4, f4, 4, _v4),
            (T5, f5, 5, _v5),
            (T6, f6, 6, _v6),
            (T7, f7, 7, _v7),
            (T8, f8, 8, _v8)
        ],
        (T9, f9, 9, _v9)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3),
            (T4, f4, 4, _v4),
            (T5, f5, 5, _v5),
            (T6, f6, 6, _v6),
            (T7, f7, 7, _v7),
            (T8, f8, 8, _v8),
            (T9, f9, 9, _v9)
        ],
        (T10, f10, 10, _v10)
    ),
    (
        [
            (T0, f0, 0, _v0),
            (T1, f1, 1, _v1),
            (T2, f2, 2, _v2),
            (T3, f3, 3, _v3),
            (T4, f4, 4, _v4),
            (T5, f5, 5, _v5),
            (T6, f6, 6, _v6),
            (T7, f7, 7, _v7),
            (T8, f8, 8, _v8),
            (T9, f9, 9, _v9),
            (T10, f10, 10, _v10)
        ],
        (T11, f11, 11, _v11)
    ),
);

#[cfg(test)]
mod tests {
    use core::cell::RefCell;

    use crate::func::cmp::Gt0;
    use crate::func::len::IsNonEmpty;
    use crate::func::logic::AndFork;
    use crate::func::wire::single::Then;
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    use super::Proj;

    #[test]
    fn tuple_1_to_12_proj_by_ref_by_val_and_nested_subset_work() {
        type Rule3 = AndFork<Then<Proj<0>, Gt0>, Then<Proj<2>, IsNonEmpty>>;
        type BothNonEmpty = AndFork<Then<Proj<0>, IsNonEmpty>, Then<Proj<1>, IsNonEmpty>>;
        type NestedHeadNonEmpty = Then<Proj<0>, Then<Proj<0>, IsNonEmpty>>;

        struct Linear(u8);
        impl Drop for Linear {
            fn drop(&mut self) {}
        }

        fn check_borrowed_tuple<'x, 'y>(a: &'x str, b: &'y [u8]) {
            let sub: Subset<BothNonEmpty, (&'x str, &'y [u8])> =
                Subset::try_from_val((a, b)).expect("both non-empty");
            assert_eq!(Proj::<0>::call(&sub), a);
            assert_eq!(Proj::<1>::call(&sub).len(), b.len());

            let nested: Subset<NestedHeadNonEmpty, ((&'x str, u8), &'y [u8])> =
                Subset::try_from_val(((a, 1_u8), b)).expect("nested head non-empty");
            assert_eq!(Proj::<0>::call(Proj::<0>::call(&nested)), a);
        }

        // 1-tuple (by value needs no `PureDrop`; by reference penetrates the view)
        assert_eq!(Proj::<0>::call((Linear(9),)).0, 9);
        assert_eq!(*Proj::<0>::call(&(42_u16,)), 42_u16);

        // Mixed interior-mutable 3-tuple: requires `HasView` only on the projected fields 0 and 2
        let t3 = (7_i32, RefCell::new(false), "fy");
        let sub3: Subset<Rule3, (i32, RefCell<bool>, &str)> =
            Subset::try_from_val(t3).expect("7 > 0 && non-empty");
        *sub3.as_inner().1.borrow_mut() = true;
        assert_eq!(*Proj::<0>::call(&sub3), 7);
        assert_eq!(Proj::<2>::call(&sub3), "fy");

        // Full 0..=11 projection on 12-tuples (including nested `Subset` penetration) and 4..=11 arities by ref and by value
        let t12 = (
            1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8, 9_u8, 10_u8, 11_u8, 12_u8,
        );
        let sub12: Subset<Then<Proj<11>, Gt0>, _> = Subset::try_from_val(t12).expect("12 > 0");
        assert_eq!(*Proj::<0>::call(&sub12), 1);
        assert_eq!(*Proj::<1>::call(&sub12), 2);
        assert_eq!(*Proj::<2>::call(&sub12), 3);
        assert_eq!(*Proj::<3>::call(&sub12), 4);
        assert_eq!(*Proj::<4>::call(&sub12), 5);
        assert_eq!(*Proj::<5>::call(&sub12), 6);
        assert_eq!(*Proj::<6>::call(&sub12), 7);
        assert_eq!(*Proj::<7>::call(&sub12), 8);
        assert_eq!(*Proj::<8>::call(&sub12), 9);
        assert_eq!(*Proj::<9>::call(&sub12), 10);
        assert_eq!(*Proj::<10>::call(&sub12), 11);
        assert_eq!(*Proj::<11>::call(&sub12), 12);
        assert_eq!(Proj::<11>::call(sub12.into_inner()), 12);

        assert_eq!(*Proj::<3>::call(&(1_u8, 2, 3, 4)), 4);
        assert_eq!(Proj::<3>::call((1_u8, 2, 3, 4)), 4);
        assert_eq!(*Proj::<4>::call(&(1_u8, 2, 3, 4, 5)), 5);
        assert_eq!(Proj::<4>::call((1_u8, 2, 3, 4, 5)), 5);
        assert_eq!(*Proj::<5>::call(&(1_u8, 2, 3, 4, 5, 6)), 6);
        assert_eq!(Proj::<5>::call((1_u8, 2, 3, 4, 5, 6)), 6);
        assert_eq!(*Proj::<6>::call(&(1_u8, 2, 3, 4, 5, 6, 7)), 7);
        assert_eq!(Proj::<6>::call((1_u8, 2, 3, 4, 5, 6, 7)), 7);
        assert_eq!(*Proj::<7>::call(&(1_u8, 2, 3, 4, 5, 6, 7, 8)), 8);
        assert_eq!(Proj::<7>::call((1_u8, 2, 3, 4, 5, 6, 7, 8)), 8);
        assert_eq!(*Proj::<8>::call(&(1_u8, 2, 3, 4, 5, 6, 7, 8, 9)), 9);
        assert_eq!(Proj::<8>::call((1_u8, 2, 3, 4, 5, 6, 7, 8, 9)), 9);
        assert_eq!(*Proj::<9>::call(&(1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10)), 10);
        assert_eq!(Proj::<9>::call((1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10)), 10);
        assert_eq!(
            *Proj::<10>::call(&(1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)),
            11
        );
        assert_eq!(Proj::<10>::call((1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)), 11);

        // Non-`'static` lifetimes (including nested two-level tuples whose inner view carries `'x`) verifying `PredOnView` HRTB compatibility
        let local_s = "hello";
        let local_bytes = [1_u8, 2, 3];
        check_borrowed_tuple(local_s, &local_bytes);
    }

    #[test]
    fn unsized_tail_tuple_view_proj_cmp_and_hash_chain_compiles() {
        use crate::pure::cmp::{PureEq, PureOrd};
        use crate::pure::hash::PureHash;
        use crate::pure::view::{HasView, TupleView};

        fn require_hash<T: ?Sized + PureHash>() {}
        fn check_unsized_tuple(unsized_a: &(u8, [i32]), unsized_b: &(u8, [i32])) {
            let view: &TupleView<(u8, [i32])> = unsized_a.view();
            let _ = view.as_views();
            assert!(unsized_a.pure_eq(unsized_a));
            let _ = unsized_a.pure_cmp(unsized_b);

            if let Ok(sub_unsized) = Subset::<
                AndFork<Then<Proj<0>, Gt0>, Then<Proj<1>, IsNonEmpty>>,
                (u8, [i32]),
            >::try_from_ref(unsized_a)
            {
                assert!(*Proj::<0>::call(sub_unsized) > 0);
                assert!(!Proj::<1>::call(sub_unsized).is_empty());
                assert!(unsized_a.pure_eq(sub_unsized));
                assert!(sub_unsized == unsized_a);
                let _ = sub_unsized.partial_cmp(unsized_b);
                let _ = unsized_b.pure_cmp(sub_unsized);
            }
        }

        require_hash::<(u8, [i32])>();
        let _ = check_unsized_tuple as fn(&(u8, [i32]), &(u8, [i32]));
    }
}
