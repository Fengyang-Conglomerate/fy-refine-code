//! Functor-layer boundary and symmetry integration tests:
//! - `func::int`: divisibility, power-of-two, and bit-count boundaries on `Wrapping`/`Saturating`/`NonZero`/primitive integers;
//! - `func::ascii`: `u8`/`char` case conversion, `ArrayView` byte view, and case-insensitive `char` comparison;
//! - `func::slice`: `SliceView` subslicing, out-of-bounds edges, and first/last splitting;
//! - `func::branch`: `IsSkippedVariant`/`NotSkippedVariant` and by-value `Option`/`Result` predicate evaluation consistency;
//! - `func::proj`: high-arity (12-tuple) and nested `Subset` projection;
//! - `func::subset`: `CheckErr` unwrapping and `AndThenHeld` functors.

use core::cmp::Ordering;
use core::num::{NonZeroI32, NonZeroU8, NonZeroU32, Saturating, Wrapping};

use fy_refine_core::func::ascii::{
    AsBytes, EqIgnoreAsciiCaseRef, NeIgnoreAsciiCaseRef, ToAsciiLowercase, ToAsciiUppercase,
};
use fy_refine_core::func::branch::{
    AndThenHeld, IsErr, IsErrAnd, IsErrOr, IsOkAnd, IsOkOr, IsSkippedVariant, NotSkippedVariant,
};
use fy_refine_core::func::cmp::Gt0;
use fy_refine_core::func::int::{
    CountOnes, CountZeros, IsEven, IsMultipleOf, IsPowerOfTwo, LeadingZeros, NotMultipleOf,
    NotPowerOfTwo, TrailingZeros,
};
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::slice::{SplitFirst, SplitLast, Subslice, SubsliceFrom, SubsliceTo};
use fy_refine_core::func::subset::{IntoInner, PromiseDropSecond, PromiseNestFirstInner};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::variant::{Cons, Nil, ordering};
use fy_refine_core::pure::view::{HasView, SliceView};
use fy_refine_core::subset::Subset;

#[test]
fn int_multiple_power_of_two_and_bit_counts_across_builtins_and_core_wrappers() {
    // Primitive integer bit counts and extreme-value divisibility
    assert_eq!(CountOnes::call(&0b1011_0010_u8), 4);
    assert_eq!(CountZeros::call(&0b1011_0010_u8), 4);
    assert_eq!(LeadingZeros::call(&0b0001_0000_u8), 3);
    assert_eq!(TrailingZeros::call(&0b0001_0000_u8), 4);
    assert!(IsMultipleOf::<4>::call(&i8::MIN));
    assert!(NotMultipleOf::<3>::call(&i8::MIN));
    assert!(IsMultipleOf::<7>::call(&0_i32));
    assert!(!NotMultipleOf::<7>::call(&0_i32));
    assert!(NotMultipleOf::<4>::call(&(-5_i32)));
    assert!(IsPowerOfTwo::call(&16_u32));
    assert!(NotPowerOfTwo::call(&0_u32));
    assert!(NotPowerOfTwo::call(&15_u32));

    // `Wrapping` and `Saturating` divisibility / non-divisibility boundaries (including extremes)
    let w_even = Wrapping(12_i32);
    let w_odd = Wrapping(-7_i32);
    assert!(IsMultipleOf::<3>::call(&w_even));
    assert!(!NotMultipleOf::<3>::call(&w_even));
    assert!(!IsMultipleOf::<3>::call(&w_odd));
    assert!(NotMultipleOf::<3>::call(&w_odd));

    let s_mul = Saturating(25_u32);
    let s_non = Saturating(26_u32);
    assert!(IsMultipleOf::<5>::call(&s_mul));
    assert!(!NotMultipleOf::<5>::call(&s_mul));
    assert!(!IsMultipleOf::<5>::call(&s_non));
    assert!(NotMultipleOf::<5>::call(&s_non));

    // Unsigned and signed `NonZero`: divisibility, power-of-two, and all 4 bit-count ops
    let nz_u8 = NonZeroU8::new(0b0001_0000).expect("16");
    assert!(IsMultipleOf::<4>::call(&nz_u8));
    assert!(!NotMultipleOf::<4>::call(&nz_u8));
    assert!(IsPowerOfTwo::call(&nz_u8));
    assert!(!NotPowerOfTwo::call(&nz_u8));
    assert_eq!(CountOnes::call(&nz_u8), 1);
    assert_eq!(CountZeros::call(&nz_u8), 7);
    assert_eq!(LeadingZeros::call(&nz_u8), 3);
    assert_eq!(TrailingZeros::call(&nz_u8), 4);

    let nz_u32 = NonZeroU32::new(6).expect("6");
    assert!(NotPowerOfTwo::call(&nz_u32));
    assert!(NotMultipleOf::<4>::call(&nz_u32));

    let signed_nz = NonZeroI32::new(-12).expect("-12");
    assert!(IsMultipleOf::<3>::call(&signed_nz));
    assert!(!NotMultipleOf::<3>::call(&signed_nz));
    assert!(NotMultipleOf::<5>::call(&signed_nz));
    assert_eq!(CountOnes::call(&signed_nz), (-12_i32).count_ones());
    assert_eq!(CountZeros::call(&signed_nz), (-12_i32).count_zeros());
    assert_eq!(LeadingZeros::call(&signed_nz), (-12_i32).leading_zeros());
    assert_eq!(TrailingZeros::call(&signed_nz), (-12_i32).trailing_zeros());
}

#[test]
fn ascii_case_conversion_array_as_bytes_and_char_eq_ignore_case_work() {
    // `u8` / `char` ASCII case conversion (non-ASCII characters remain unchanged)
    assert_eq!(ToAsciiUppercase::call(b'a'), b'A');
    assert_eq!(ToAsciiUppercase::call(b'9'), b'9');
    assert_eq!(ToAsciiUppercase::call(0xFF_u8), 0xFF_u8);
    assert_eq!(ToAsciiLowercase::call(b'Z'), b'z');

    assert_eq!(ToAsciiUppercase::call('m'), 'M');
    assert_eq!(ToAsciiUppercase::call('中'), '中');
    assert_eq!(ToAsciiLowercase::call('M'), 'm');
    assert_eq!(ToAsciiLowercase::call('中'), '中');

    // ArrayView<u8, N> BaseAsBytes
    let arr: [u8; 4] = *b"rust";
    assert_eq!(AsBytes::call(arr.view()).len(), 4);
    assert_eq!(AsBytes::call(arr.view()).get(0), Some(&b'r'));

    // `char` vs. `char` ASCII case-insensitive equality and inequality
    assert!(EqIgnoreAsciiCaseRef::call((&'a', &'A')));
    assert!(!NeIgnoreAsciiCaseRef::call((&'a', &'A')));
    assert!(!EqIgnoreAsciiCaseRef::call((&'a', &'b')));
    assert!(NeIgnoreAsciiCaseRef::call((&'a', &'b')));
    assert!(EqIgnoreAsciiCaseRef::call((&'中', &'中')));
}

#[test]
fn slice_subslice_and_split_ends_cover_in_bounds_empty_and_out_of_bounds() {
    let data: &[i32] = &[10, 20, 30, 40];
    let empty: &[i32] = &[];

    // SliceView Subslice / SubsliceFrom / SubsliceTo
    assert_eq!(
        Subslice::<1, 3>::call(data.view()).map(SliceView::len),
        Some(2)
    );
    assert_eq!(
        Subslice::<1, 3>::call(data.view()).and_then(|s| s.get(0)),
        Some(&20)
    );
    assert!(Subslice::<3, 2>::call(data.view()).is_none());
    assert!(Subslice::<0, 5>::call(data.view()).is_none());

    assert_eq!(
        SubsliceFrom::<2>::call(data.view()).map(SliceView::len),
        Some(2)
    );
    assert_eq!(
        SubsliceFrom::<4>::call(data.view()).map(SliceView::len),
        Some(0)
    );
    assert!(SubsliceFrom::<5>::call(data.view()).is_none());

    assert_eq!(
        SubsliceTo::<2>::call(data.view()).map(SliceView::len),
        Some(2)
    );
    assert!(SubsliceTo::<5>::call(data.view()).is_none());

    // SplitFirst / SplitLast
    let (head, tail) = SplitFirst::call(data.view()).expect("non-empty");
    assert_eq!(*head, 10);
    assert_eq!(tail.len(), 3);
    assert!(SplitFirst::call(empty.view()).is_none());

    let (last, init) = SplitLast::call(data.view()).expect("non-empty");
    assert_eq!(*last, 40);
    assert_eq!(init.len(), 3);
    assert!(SplitLast::call(empty.view()).is_none());
}

#[test]
fn branch_skipped_variant_and_by_val_result_preds_match_semantics() {
    // `IsSkippedVariant` / `NotSkippedVariant` complementarity
    type SkipLess = Cons<ordering::Less, Nil>;
    assert!(IsSkippedVariant::<SkipLess>::call((Ordering::Less, ())));
    assert!(!NotSkippedVariant::<SkipLess>::call((Ordering::Less, ())));
    assert!(!IsSkippedVariant::<SkipLess>::call((Ordering::Equal, ())));
    assert!(NotSkippedVariant::<SkipLess>::call((Ordering::Equal, ())));

    // Direct `PureFunc::call` on by-value `Result` predicates
    assert!(IsErr::call(Result::<i32, i32>::Err(1)));
    assert!(!IsErr::call(Result::<i32, i32>::Ok(1)));

    assert!(IsOkAnd::<Gt0>::call(Result::<&i32, i32>::Ok(&5)));
    assert!(!IsOkAnd::<Gt0>::call(Result::<&i32, i32>::Ok(&-1)));
    assert!(!IsOkAnd::<Gt0>::call(Result::<&i32, i32>::Err(1)));

    assert!(IsErrOr::<Gt0>::call(Result::<&i32, i32>::Err(1)));
    assert!(IsErrOr::<Gt0>::call(Result::<&i32, i32>::Ok(&5)));
    assert!(!IsErrOr::<Gt0>::call(Result::<&i32, i32>::Ok(&-1)));

    assert!(IsErrAnd::<Gt0>::call(Result::<i32, &i32>::Err(&5)));
    assert!(!IsErrAnd::<Gt0>::call(Result::<i32, &i32>::Err(&-1)));
    assert!(!IsErrAnd::<Gt0>::call(Result::<i32, &i32>::Ok(1)));

    assert!(IsOkOr::<Gt0>::call(Result::<i32, &i32>::Ok(1)));
    assert!(IsOkOr::<Gt0>::call(Result::<i32, &i32>::Err(&5)));
    assert!(!IsOkOr::<Gt0>::call(Result::<i32, &i32>::Err(&-1)));
}

#[test]
fn high_arity_tuple_proj_and_subset_check_err_and_then_held_ops_work() {
    // Full-slot projection on a 12-tuple (verifying mid/trailing slots have no index offset bugs)
    let tup12 = (
        0_u8, 1_u8, 2_u8, 3_u8, 4_u8, 5_u8, 6_u8, 7_u8, 8_u8, 9_u8, 10_u8, 11_u8,
    );
    assert_eq!(*Proj::<0>::call(tup12.view()), 0);
    assert_eq!(*Proj::<5>::call(tup12.view()), 5);
    assert_eq!(*Proj::<10>::call(tup12.view()), 10);
    assert_eq!(*Proj::<11>::call(tup12.view()), 11);
    assert_eq!(Proj::<11>::call(tup12), 11);

    // `IntoInner` functor on `CheckErr`
    let err = Subset::<Gt0, i32>::try_from_val(-9).expect_err("-9 <= 0");
    assert_eq!(IntoInner::call(err), -9);

    // `PromiseDropSecond` and `PromiseNestFirstInner` functors on `Subset<AndThenHeld<Gt0, IsEven>, i32>`
    let held1 = Subset::<AndThenHeld<Gt0, IsEven>, i32>::try_from_val(8).expect("8");
    let dropped: Subset<Gt0, i32> = PromiseDropSecond::call(held1);
    assert_eq!(*dropped.as_inner(), 8);

    let held2 = Subset::<AndThenHeld<Gt0, IsEven>, i32>::try_from_val(8).expect("8");
    let nested: Subset<IsEven, Subset<Gt0, i32>> = PromiseNestFirstInner::call(held2);
    assert_eq!(*nested.as_base(), 8);
}
