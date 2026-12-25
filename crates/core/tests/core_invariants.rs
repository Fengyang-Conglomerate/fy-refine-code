//! Core layer invariants and boundary-behavior integration tests:
//! - mutual exclusion and exhaustiveness of all built-in/core enum variant protocols
//!   (`VariantInject` / `VariantCheck` / `VariantExtract` / `BaseVariantCheck` / `BaseVariantExtract`);
//! - `BaseEq`/`BaseOrd`/`BaseHash` consistency for `IfBranch` combinators and `IfBranchView`;
//! - conversion methods on `Subset<..., Result<T, E>>` and `Subset<AndThenHeld<P, Q>, T>`;
//! - exact cross-width and cross-signedness integer comparisons (including `usize`/`isize`/128-bit extremes),
//!   composite view comparisons, and heterogeneous `Borrow` container lookup consistency;
//! - core view queries and `PureIter` (`AllElemsDistinct` / `BaseSplitByte` / `TakeWhileIter` fused semantics).

use core::cmp::{Ordering, Reverse};
use core::marker::PhantomData;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
use core::num::{
    FpCategory, NonZeroI8, NonZeroI16, NonZeroI32, NonZeroU8, NonZeroU16, NonZeroU32, Saturating,
    Wrapping,
};
use core::ops::{Bound, ControlFlow};
use core::task::Poll;

use fy_refine_core::func::branch::{
    AndThen, AndThenHeld, IsErr, IsErrAnd, IsErrOr, IsOk, IsOkAnd, IsOkOr, MatchResOnly,
};
use fy_refine_core::func::cmp::Gt0;
use fy_refine_core::func::int::IsEven;
#[cfg(feature = "alloc")]
use fy_refine_core::func::len::IsNonEmpty;
use fy_refine_core::pure::cmp::{PureEq, PureOrd};
use fy_refine_core::pure::variant::{
    BaseEnum, BaseVariantCheck, BaseVariantExtract, HasVariants, IfBranch, Variant, VariantCheck,
    VariantExtract, VariantInject, boolean, bound, control_flow, fp_category, if_branch, ip_addr,
    option, ordering, poll, result, socket_addr,
};
use fy_refine_core::pure::view::HasView;
use fy_refine_core::subset::Subset;

fn assert_variant_roundtrip<E, V, Other>(payload: &<E as VariantInject<V>>::Payload, other: &E)
where
    E: HasVariants
        + VariantInject<V>
        + VariantExtract<V, Payload = <E as VariantInject<V>>::Payload>
        + VariantCheck<V>
        + VariantCheck<Other>
        + VariantExtract<Other>
        + HasView
        + PartialEq
        + core::fmt::Debug
        + Clone,
    <E as VariantInject<V>>::Payload: PartialEq + core::fmt::Debug + Clone,
    <E as VariantExtract<Other>>::Payload: core::fmt::Debug,
    V: Variant<Enum = <E as HasVariants>::Enum>,
    Other: Variant<Enum = <E as HasVariants>::Enum>,
    E::View:
        BaseEnum<Enum = <E as HasVariants>::Enum> + BaseVariantCheck<V> + BaseVariantCheck<Other>,
{
    let val = <E as VariantInject<V>>::inject(payload.clone());
    assert!(<E as VariantCheck<V>>::is_variant(&val));
    assert!(!<E as VariantCheck<Other>>::is_variant(&val));
    assert!(<E::View as BaseVariantCheck<V>>::is_variant_base(
        val.view()
    ));
    assert!(!<E::View as BaseVariantCheck<Other>>::is_variant_base(
        val.view()
    ));

    // Calling `extract` for another variant must losslessly return the original value.
    let returned = <E as VariantExtract<Other>>::extract(val.clone())
        .expect_err("extracting wrong variant must return Err(self)");
    assert_eq!(returned, val);

    // Extracting its own variant must faithfully recover the payload.
    let got = <E as VariantExtract<V>>::extract(val).expect("extracting own variant must succeed");
    assert_eq!(&got, payload);

    // Confirm `other` is not `V` and is returned losslessly.
    assert!(!<E as VariantCheck<V>>::is_variant(other));
    assert!(!<E::View as BaseVariantCheck<V>>::is_variant_base(
        other.view()
    ));
    let other_back = <E as VariantExtract<V>>::extract(other.clone()).expect_err("other is not V");
    assert_eq!(&other_back, other);
}

#[test]
fn builtin_and_core_control_enum_variant_protocols_work() {
    // bool
    assert_variant_roundtrip::<bool, boolean::True, boolean::False>(&(), &false);
    assert_variant_roundtrip::<bool, boolean::False, boolean::True>(&(), &true);
    assert_eq!(
        <bool as BaseVariantExtract<boolean::True, &bool>>::extract_base(&true),
        Some(())
    );
    assert_eq!(
        <bool as BaseVariantExtract<boolean::True, &bool>>::extract_base(&false),
        None
    );
    assert_eq!(
        <bool as BaseVariantExtract<boolean::False, &bool>>::extract_base(&false),
        Some(())
    );
    assert_eq!(
        <bool as BaseVariantExtract<boolean::False, &bool>>::extract_base(&true),
        None
    );

    // Option
    assert_variant_roundtrip::<Option<i32>, option::Some, option::None>(&7, &None);
    assert_variant_roundtrip::<Option<i32>, option::None, option::Some>(&(), &Some(7));

    // Result
    assert_variant_roundtrip::<Result<i32, u8>, result::Ok, result::Err>(&9, &Err(1));
    assert_variant_roundtrip::<Result<i32, u8>, result::Err, result::Ok>(&2, &Ok(9));

    // ControlFlow
    assert_variant_roundtrip::<ControlFlow<u8, i32>, control_flow::Continue, control_flow::Break>(
        &10,
        &ControlFlow::Break(3),
    );
    assert_variant_roundtrip::<ControlFlow<u8, i32>, control_flow::Break, control_flow::Continue>(
        &3,
        &ControlFlow::Continue(10),
    );
    let cf_c: ControlFlow<u8, i32> = ControlFlow::Continue(10);
    let cf_b: ControlFlow<u8, i32> = ControlFlow::Break(3);
    assert_eq!(cf_c.view().as_view(), ControlFlow::Continue(&10));
    assert_eq!(cf_b.view().as_view(), ControlFlow::Break(&3));
    assert!(cf_c.view().is_continue() && !cf_c.view().is_break());
    assert!(cf_b.view().is_break() && !cf_b.view().is_continue());

    // Poll
    assert_variant_roundtrip::<Poll<i32>, poll::Ready, poll::Pending>(&5, &Poll::Pending);
    assert_variant_roundtrip::<Poll<i32>, poll::Pending, poll::Ready>(&(), &Poll::Ready(5));
    let p_r: Poll<i32> = Poll::Ready(5);
    let p_p: Poll<i32> = Poll::Pending;
    assert_eq!(p_r.view().as_view(), Poll::Ready(&5));
    assert_eq!(p_p.view().as_view(), Poll::Pending);
    assert_eq!(p_r.view().ready_view(), Some(&5));
    assert_eq!(p_p.view().ready_view(), None);
    assert!(p_r.view().is_ready() && !p_r.view().is_pending());
}

#[test]
fn ordering_bound_fp_and_net_enum_variant_protocols_work() {
    // Ordering
    assert_variant_roundtrip::<Ordering, ordering::Less, ordering::Equal>(&(), &Ordering::Equal);
    assert_variant_roundtrip::<Ordering, ordering::Equal, ordering::Greater>(
        &(),
        &Ordering::Greater,
    );
    assert_variant_roundtrip::<Ordering, ordering::Greater, ordering::Less>(&(), &Ordering::Less);
    assert_eq!(
        <Ordering as BaseVariantExtract<ordering::Less, &Ordering>>::extract_base(&Ordering::Less),
        Some(())
    );
    assert_eq!(
        <Ordering as BaseVariantExtract<ordering::Equal, &Ordering>>::extract_base(
            &Ordering::Equal
        ),
        Some(())
    );
    assert_eq!(
        <Ordering as BaseVariantExtract<ordering::Greater, &Ordering>>::extract_base(
            &Ordering::Greater
        ),
        Some(())
    );

    // Bound
    assert_variant_roundtrip::<Bound<i32>, bound::Included, bound::Excluded>(
        &1,
        &Bound::Excluded(2),
    );
    assert_variant_roundtrip::<Bound<i32>, bound::Excluded, bound::Unbounded>(
        &2,
        &Bound::Unbounded,
    );
    assert_variant_roundtrip::<Bound<i32>, bound::Unbounded, bound::Included>(
        &(),
        &Bound::Included(1),
    );
    let b_inc = Bound::Included(1_i32);
    let b_exc = Bound::Excluded(2_i32);
    let b_unb: Bound<i32> = Bound::Unbounded;
    assert!(b_inc.view().is_included() && !b_inc.view().is_excluded());
    assert!(b_exc.view().is_excluded() && !b_exc.view().is_unbounded());
    assert!(b_unb.view().is_unbounded() && !b_unb.view().is_included());

    // FpCategory
    assert_variant_roundtrip::<FpCategory, fp_category::Nan, fp_category::Infinite>(
        &(),
        &FpCategory::Infinite,
    );
    assert_variant_roundtrip::<FpCategory, fp_category::Infinite, fp_category::Zero>(
        &(),
        &FpCategory::Zero,
    );
    assert_variant_roundtrip::<FpCategory, fp_category::Zero, fp_category::Subnormal>(
        &(),
        &FpCategory::Subnormal,
    );
    assert_variant_roundtrip::<FpCategory, fp_category::Subnormal, fp_category::Normal>(
        &(),
        &FpCategory::Normal,
    );
    assert_variant_roundtrip::<FpCategory, fp_category::Normal, fp_category::Nan>(
        &(),
        &FpCategory::Nan,
    );

    // IpAddr & SocketAddr
    let v4 = Ipv4Addr::LOCALHOST;
    let v6 = Ipv6Addr::LOCALHOST;
    assert_variant_roundtrip::<IpAddr, ip_addr::V4, ip_addr::V6>(&v4, &IpAddr::V6(v6));
    assert_variant_roundtrip::<IpAddr, ip_addr::V6, ip_addr::V4>(&v6, &IpAddr::V4(v4));
    assert_eq!(
        <IpAddr as BaseVariantExtract<ip_addr::V4, &IpAddr>>::extract_base(&IpAddr::V4(v4)),
        Some(&v4)
    );
    assert_eq!(
        <IpAddr as BaseVariantExtract<ip_addr::V6, &IpAddr>>::extract_base(&IpAddr::V6(v6)),
        Some(&v6)
    );

    let sv4 = SocketAddrV4::new(v4, 80);
    let sv6 = SocketAddrV6::new(v6, 443, 0, 0);
    assert_variant_roundtrip::<SocketAddr, socket_addr::V4, socket_addr::V6>(
        &sv4,
        &SocketAddr::V6(sv6),
    );
    assert_variant_roundtrip::<SocketAddr, socket_addr::V6, socket_addr::V4>(
        &sv6,
        &SocketAddr::V4(sv4),
    );
    assert_eq!(
        <SocketAddr as BaseVariantExtract<socket_addr::V4, &SocketAddr>>::extract_base(
            &SocketAddr::V4(sv4)
        ),
        Some(&sv4)
    );
    assert_eq!(
        <SocketAddr as BaseVariantExtract<socket_addr::V6, &SocketAddr>>::extract_base(
            &SocketAddr::V6(sv6)
        ),
        Some(&sv6)
    );
}

#[test]
fn if_branch_combinators_view_and_pure_traits_are_consistent() {
    let mut b_then: IfBranch<i32, &str> = IfBranch::Then(10);
    let mut b_else: IfBranch<i32, &str> = IfBranch::Else("no");

    assert!(b_then.is_then() && !b_then.is_else());
    assert!(b_else.is_else() && !b_else.is_then());
    assert_eq!(b_then.as_ref(), IfBranch::Then(&10));
    assert_eq!(b_else.as_ref(), IfBranch::Else(&"no"));
    if let IfBranch::Then(v) = b_then.as_mut() {
        *v = 12;
    }
    if let IfBranch::Else(s) = b_else.as_mut() {
        *s = "err";
    }
    assert_eq!(b_then.as_then(), Some(&12));
    assert_eq!(b_then.as_else(), None);
    assert_eq!(b_else.as_then(), None);
    assert_eq!(b_else.as_else(), Some(&"err"));

    assert_eq!(b_then.into_then(), Some(12));
    assert_eq!(b_then.into_else(), None);
    assert_eq!(b_else.into_then(), None);
    assert_eq!(b_else.into_else(), Some("err"));

    assert_eq!(b_then.map_then(|n| n + 1), IfBranch::Then(13));
    assert_eq!(b_else.map_then(|n| n + 1), IfBranch::Else("err"));
    assert_eq!(b_then.map_else(str::len), IfBranch::Then(12));
    assert_eq!(b_else.map_else(str::len), IfBranch::Else(3));
    assert_eq!(b_then.flip(), IfBranch::Else(12));
    assert_eq!(b_else.flip(), IfBranch::Then("err"));

    assert_eq!(IfBranch::<i32, i32>::Then(5).into_common(), 5);
    assert_eq!(IfBranch::<i32, i32>::Else(9).into_common(), 9);

    // View methods + `PureEq` / `PureOrd` / `PureHash` match standard derives.
    let v_t = b_then.view();
    let v_e = b_else.view();
    assert!(v_t.is_then() && !v_t.is_else());
    assert!(v_e.is_else() && !v_e.is_then());
    assert_eq!(v_t.then_view(), Some(&12));
    assert_eq!(v_t.else_view(), None);
    assert_eq!(v_e.then_view(), None);
    assert_eq!(v_e.else_view(), Some("err"));
    assert_eq!(v_t.as_view(), IfBranch::Then(&12));
    assert_eq!(v_e.as_view(), IfBranch::Else("err"));

    assert!(b_then.pure_eq(&IfBranch::<i32, &str>::Then(12)));
    assert!(!b_then.pure_eq(&b_else));
    assert_eq!(b_then.pure_cmp(&b_else), b_then.cmp(&b_else));
    assert_eq!(b_else.pure_cmp(&b_then), b_else.cmp(&b_then));
    assert_eq!(
        IfBranch::<i32, i32>::Then(1).pure_cmp(&IfBranch::<i32, i32>::Then(2)),
        Ordering::Less
    );
    assert_eq!(
        IfBranch::<i32, i32>::Else(3).pure_cmp(&IfBranch::<i32, i32>::Else(1)),
        Ordering::Greater
    );

    // Variant protocol roundtrip
    assert_variant_roundtrip::<IfBranch<i32, i32>, if_branch::Then, if_branch::Else>(
        &1,
        &IfBranch::Else(2),
    );
    assert_variant_roundtrip::<IfBranch<i32, i32>, if_branch::Else, if_branch::Then>(
        &2,
        &IfBranch::Then(1),
    );

    #[cfg(feature = "std")]
    {
        use core::hash::{Hash, Hasher};
        use std::hash::DefaultHasher;

        use fy_refine_core::pure::hash::PureHash;

        let mut h1 = DefaultHasher::new();
        b_then.hash(&mut h1);
        let mut h2 = DefaultHasher::new();
        b_then.pure_hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());

        let mut h3 = DefaultHasher::new();
        b_else.hash(&mut h3);
        let mut h4 = DefaultHasher::new();
        b_else.pure_hash(&mut h4);
        assert_eq!(h3.finish(), h4.finish());
    }
}

#[test]
fn subset_result_and_and_then_held_conversion_methods_work() {
    // IsOk / IsErr
    let mut sub_ok = Subset::<IsOk, Result<i32, &str>>::from_ok(10);
    assert_eq!(*sub_ok.as_ok(), 10);
    *sub_ok.as_ok_mut() = 11;
    assert_eq!(sub_ok.into_ok(), 11);

    let mut sub_err = Subset::<IsErr, Result<i32, i32>>::from_err(-3);
    assert_eq!(*sub_err.as_err(), -3);
    *sub_err.as_err_mut() = -4;
    assert_eq!(sub_err.into_err(), -4);

    // IsOkAnd / IsErrAnd
    let pos = Subset::<Gt0, i32>::try_from_val(5).expect("5 > 0");
    let mut sub_ok_and = Subset::<IsOkAnd<Gt0>, Result<i32, &str>>::from_ok_and(pos);
    assert_eq!(*sub_ok_and.as_ok().as_inner(), 5);
    *sub_ok_and.as_ok_mut() = Subset::try_from_val(6).expect("6 > 0");
    assert_eq!(*sub_ok_and.into_ok().as_inner(), 6);

    let pos_e = Subset::<Gt0, i32>::try_from_val(7).expect("7 > 0");
    let mut sub_err_and = Subset::<IsErrAnd<Gt0>, Result<&str, i32>>::from_err_and(pos_e);
    assert_eq!(*sub_err_and.as_err().as_inner(), 7);
    *sub_err_and.as_err_mut() = Subset::try_from_val(8).expect("8 > 0");
    assert_eq!(*sub_err_and.into_err().as_inner(), 8);

    // `as_result` / `as_result_mut` / `into_result` for `IsErrOr` / `IsOkOr` / `MatchResOnly`
    let mut sub_err_or_ok =
        Subset::<IsErrOr<Gt0>, Result<i32, &str>>::try_from_val(Ok(3)).expect("ok 3");
    assert_eq!(*sub_err_or_ok.as_result().expect("ok").as_inner(), 3);
    *sub_err_or_ok.as_result_mut().expect("ok") = Subset::try_from_val(4).expect("4 > 0");
    assert_eq!(*sub_err_or_ok.into_result().expect("ok").as_inner(), 4);

    let mut sub_err_or_err =
        Subset::<IsErrOr<Gt0>, Result<i32, i32>>::try_from_val(Err(-1)).expect("err -1");
    assert_eq!(*sub_err_or_err.as_result().expect_err("err"), -1);
    *sub_err_or_err.as_result_mut().expect_err("err") = -2;
    assert_eq!(sub_err_or_err.into_result().expect_err("err"), -2);

    let mut sub_ok_or_ok =
        Subset::<IsOkOr<Gt0>, Result<i32, i32>>::try_from_val(Ok(-9)).expect("ok");
    assert_eq!(*sub_ok_or_ok.as_result().expect("ok"), -9);
    *sub_ok_or_ok.as_result_mut().expect("ok") = -8;
    assert_eq!(sub_ok_or_ok.into_result().expect("ok"), -8);

    let mut sub_ok_or_err =
        Subset::<IsOkOr<Gt0>, Result<i32, i32>>::try_from_val(Err(2)).expect("err 2");
    assert_eq!(*sub_ok_or_err.as_result().expect_err("err").as_inner(), 2);
    *sub_ok_or_err.as_result_mut().expect_err("err") = Subset::try_from_val(3).expect("3 > 0");
    assert_eq!(*sub_ok_or_err.into_result().expect_err("err").as_inner(), 3);

    let mut sub_match_ok =
        Subset::<MatchResOnly<Gt0, IsEven>, Result<i32, i32>>::try_from_val(Ok(5)).expect("ok 5");
    assert_eq!(*sub_match_ok.as_result().expect("ok").as_inner(), 5);
    *sub_match_ok.as_result_mut().expect("ok") = Subset::try_from_val(9).expect("9 > 0");
    assert_eq!(*sub_match_ok.into_result().expect("ok").as_inner(), 9);

    let mut sub_match_err =
        Subset::<MatchResOnly<Gt0, IsEven>, Result<i32, i32>>::try_from_val(Err(4)).expect("err 4");
    assert_eq!(*sub_match_err.as_result().expect_err("err").as_inner(), 4);
    *sub_match_err.as_result_mut().expect_err("err") = Subset::try_from_val(6).expect("6 even");
    assert_eq!(*sub_match_err.into_result().expect_err("err").as_inner(), 6);

    // Complete conversion methods on `AndThenHeld`
    let mut held = Subset::<AndThenHeld<Gt0, IsEven>, i32>::try_from_val(8).expect("8 > 0 && even");
    let as_at: &Subset<AndThen<Gt0, IsEven>, i32> = held.promise_as_to_and_then();
    assert_eq!(*as_at.as_inner(), 8);
    let as_at_mut: &mut Subset<AndThen<Gt0, IsEven>, i32> = held.promise_as_mut_to_and_then();
    assert_eq!(*as_at_mut.as_inner(), 8);
    let as_nest_mut: &mut Subset<IsEven, Subset<Gt0, i32>> = held.promise_as_mut_nest_first_inner();
    assert_eq!(*as_nest_mut.as_base(), 8);
    let dropped: Subset<Gt0, i32> = held.promise_into_drop_second();
    assert_eq!(*dropped.as_inner(), 8);
}

fn check_cross_int<A, B>(a: A, b: B, expected: Ordering)
where
    A: PureOrd<B> + PureEq<B> + Copy,
    B: PureOrd<A> + PureEq<A> + Copy,
{
    assert_eq!(a.pure_cmp(&b), expected);
    assert_eq!(b.pure_cmp(&a), expected.reverse());
    assert_eq!(a.pure_eq(&b), expected == Ordering::Equal);
    assert_eq!(b.pure_eq(&a), expected == Ordering::Equal);
}

#[test]
fn cross_width_and_signed_unsigned_pure_cmp_is_exact_at_extremes() {
    // Unsigned vs. signed same-width/narrower boundaries (covers all key `u_ge_s` edges)
    check_cross_int(0_u8, -1_i8, Ordering::Greater);
    check_cross_int(0_u8, 0_i8, Ordering::Equal);
    check_cross_int(127_u8, i8::MAX, Ordering::Equal);
    check_cross_int(128_u8, i8::MAX, Ordering::Greater);
    check_cross_int(0_u128, i128::MIN, Ordering::Greater);
    check_cross_int(u128::MAX, i128::MAX, Ordering::Greater);
    check_cross_int(0_usize, -1_isize, Ordering::Greater);
    check_cross_int(0_usize, 0_isize, Ordering::Equal);
    check_cross_int(usize::MAX, isize::MAX, Ordering::Greater);

    // All 14 cross-width / cross-signedness exact comparison pairs involving `usize` / `isize`
    check_cross_int(0_usize, 0_u32, Ordering::Equal);
    check_cross_int(5_usize, 10_u32, Ordering::Less);
    check_cross_int(
        usize::MAX,
        u32::MAX,
        if usize::BITS > 32 {
            Ordering::Greater
        } else {
            Ordering::Equal
        },
    );

    check_cross_int(0_usize, 0_u64, Ordering::Equal);
    check_cross_int(5_usize, 10_u64, Ordering::Less);
    check_cross_int(
        usize::MAX,
        u64::MAX,
        if usize::BITS < 64 {
            Ordering::Less
        } else {
            Ordering::Equal
        },
    );

    check_cross_int(0_usize, 0_u128, Ordering::Equal);
    check_cross_int(usize::MAX, u128::MAX, Ordering::Less);
    check_cross_int(42_usize, 42_u128, Ordering::Equal);

    check_cross_int(-10_isize, -10_i32, Ordering::Equal);
    check_cross_int(
        isize::MIN,
        i32::MIN,
        if usize::BITS > 32 {
            Ordering::Less
        } else {
            Ordering::Equal
        },
    );
    check_cross_int(
        isize::MAX,
        i32::MAX,
        if usize::BITS > 32 {
            Ordering::Greater
        } else {
            Ordering::Equal
        },
    );

    check_cross_int(-10_isize, -10_i64, Ordering::Equal);
    check_cross_int(
        isize::MIN,
        i64::MIN,
        if usize::BITS < 64 {
            Ordering::Greater
        } else {
            Ordering::Equal
        },
    );
    check_cross_int(
        isize::MAX,
        i64::MAX,
        if usize::BITS < 64 {
            Ordering::Less
        } else {
            Ordering::Equal
        },
    );

    check_cross_int(-10_isize, -10_i128, Ordering::Equal);
    check_cross_int(isize::MIN, i128::MIN, Ordering::Greater);
    check_cross_int(isize::MAX, i128::MAX, Ordering::Less);

    check_cross_int(0_usize, -1_i32, Ordering::Greater);
    check_cross_int(10_usize, 10_i32, Ordering::Equal);
    check_cross_int(0_usize, -1_i64, Ordering::Greater);
    check_cross_int(10_usize, 10_i64, Ordering::Equal);
    check_cross_int(0_usize, -1_i128, Ordering::Greater);
    check_cross_int(10_usize, 10_i128, Ordering::Equal);
    check_cross_int(usize::MAX, i128::MAX, Ordering::Less);

    check_cross_int(0_u8, -1_isize, Ordering::Greater);
    check_cross_int(5_u8, 5_isize, Ordering::Equal);
    check_cross_int(0_u16, -1_isize, Ordering::Greater);
    check_cross_int(5_u16, 5_isize, Ordering::Equal);
    check_cross_int(0_u32, -1_isize, Ordering::Greater);
    check_cross_int(5_u32, 5_isize, Ordering::Equal);
    check_cross_int(0_u64, -1_isize, Ordering::Greater);
    check_cross_int(5_u64, 5_isize, Ordering::Equal);
    check_cross_int(0_u128, -1_isize, Ordering::Greater);
    check_cross_int(u128::MAX, isize::MAX, Ordering::Greater);
    check_cross_int(5_u128, 5_isize, Ordering::Equal);
}

#[test]
fn core_composite_views_and_slice_array_tuple_pure_cmp_match_std() {
    // Cross-width `NonZero` comparisons
    let u8_five = NonZeroU8::new(5).expect("5");
    let u16_five = NonZeroU16::new(5).expect("5");
    let u32_six = NonZeroU32::new(6).expect("6");
    let i8_neg = NonZeroI8::new(-1).expect("-1");
    let i16_five = NonZeroI16::new(5).expect("5");
    let i32_five = NonZeroI32::new(5).expect("5");
    assert!(u8_five.pure_eq(&u16_five));
    assert_eq!(u8_five.pure_cmp(&u32_six), Ordering::Less);
    assert_eq!(u8_five.pure_cmp(&i8_neg), Ordering::Greater);
    assert!(i16_five.pure_eq(&i32_five));
    assert!(u8_five.pure_eq(&i32_five));

    // RangeFull / PhantomData / Result / Reverse / Wrapping / Saturating / Bound / Range*
    assert!((..).pure_eq(&(..)));
    assert!(PhantomData::<i32>.pure_eq(&PhantomData::<i32>));
    assert_eq!(
        PhantomData::<i32>.pure_cmp(&PhantomData::<i32>),
        Ordering::Equal
    );

    let r_ok1: Result<u8, i8> = Ok(3);
    let r_ok2: Result<u16, i16> = Ok(4);
    let r_err: Result<u8, i8> = Err(-1);
    assert!(!r_ok1.pure_eq(&r_ok2));
    assert!(!r_ok1.pure_eq(&r_err));
    assert_eq!(r_ok1.pure_cmp(&r_ok2), Ordering::Less);
    assert_eq!(r_ok1.pure_cmp(&r_err), Ordering::Less);
    assert_eq!(r_err.pure_cmp(&r_ok1), Ordering::Greater);
    assert!(r_err.pure_eq(&Result::<u16, i16>::Err(-1)));

    assert!(Reverse(5_u8).pure_eq(&Reverse(5_u16)));
    assert_eq!(Reverse(5_u8).pure_cmp(&Reverse(6_u16)), Ordering::Greater);
    assert_eq!(*Reverse(5_u8).view().inner(), 5);
    assert!(Wrapping(5_u8).pure_eq(&Wrapping(5_u16)));
    assert_eq!(Wrapping(5_u8).pure_cmp(&Wrapping(6_u16)), Ordering::Less);
    assert!(Saturating(5_u8).pure_eq(&Saturating(5_u16)));
    assert_eq!(
        Saturating(5_u8).pure_cmp(&Saturating(6_u16)),
        Ordering::Less
    );

    assert!(Bound::Included(5_u8).pure_eq(&Bound::Included(5_u16)));
    assert!(!Bound::Included(5_u8).pure_eq(&Bound::Excluded(5_u16)));
    assert!(Bound::<u8>::Unbounded.pure_eq(&Bound::<u16>::Unbounded));

    assert!((1_u8..5_u8).pure_eq(&(1_u16..5_u16)));
    assert!((1_u8..).pure_eq(&(1_u16..)));
    assert!((..5_u8).pure_eq(&(..5_u16)));
    assert!((..=5_u8).pure_eq(&(..=5_u16)));
    assert_eq!(*(1_u8..5_u8).view().start(), 1);
    assert_eq!(*(1_u8..5_u8).view().end(), 5);
    assert_eq!(*(1_u8..=5_u8).view().start(), 1);
    assert_eq!(*(1_u8..=5_u8).view().end(), 5);
    assert_eq!(*(1_u8..).view().start(), 1);
    assert_eq!(*(..5_u8).view().end(), 5);
    assert_eq!(*(..=5_u8).view().end(), 5);

    // Bidirectional `SliceView` / `ArrayView` comparisons and view iteration/splitting
    let s1: &[u8] = &[1, 2, 3];
    let s2: &[u16] = &[1, 2, 4];
    let arr: [u8; 3] = [1, 2, 3];
    assert_eq!(s1.pure_cmp(s2), Ordering::Less);
    assert_eq!(arr.pure_cmp(s2), Ordering::Less);
    assert_eq!(s2.pure_cmp(&arr), Ordering::Greater);
    assert_eq!(arr.view().len(), 3);
    assert_eq!(arr.view().last(), Some(&3));
    assert_eq!(
        arr.view().split_first().map(|(h, t)| (*h, t.len())),
        Some((1, 2))
    );
    assert_eq!(
        arr.view().split_last().map(|(l, init)| (*l, init.len())),
        Some((3, 2))
    );
    assert_eq!(arr.view().iter().copied().sum::<u8>(), 6);
    assert_eq!(s1.view().iter().copied().sum::<u8>(), 6);
    assert_eq!(
        s1.view().split_last().map(|(l, init)| (*l, init.len())),
        Some((3, 2))
    );

    // Tuple view comparisons and field accessors
    let t1 = (1_u8, 2_u8, 3_u8);
    let t2 = (1_u16, 2_u16, 4_u16);
    assert!(!t1.pure_eq(&t2));
    assert_eq!(t1.pure_cmp(&t2), Ordering::Less);
    assert_eq!(*t1.view().f2(), 3);
}

#[cfg(feature = "alloc")]
#[test]
fn alloc_deque_list_views_cmp_borrow_and_distinct_iter_work() {
    extern crate alloc;
    use alloc::borrow::Cow;
    use alloc::boxed::Box;
    use alloc::collections::{BTreeMap, BTreeSet, BinaryHeap, LinkedList, VecDeque};
    use alloc::ffi::CString;
    use alloc::rc::Rc;
    use alloc::sync::Arc;
    use core::ffi::CStr;

    use fy_refine_core::func::cmp::EqRef;
    use fy_refine_core::func::iter::{AllElemsDistinct, Elems, IterAll, IterTakeWhile, SplitByte};
    use fy_refine_core::func::proj::Proj;
    use fy_refine_core::func::wire::pair::MapPair;
    use fy_refine_core::func::wire::single::Then;
    use fy_refine_core::pure::func::PureFunc;
    use fy_refine_core::pure::iter::PureIter;

    type AllSplitNonEmpty = Then<SplitByte<b'-'>, IterAll<IsNonEmpty>>;

    // 1. `DequeView::pure_cmp` / `pure_eq` on a wrapped `VecDeque` ring buffer strictly match `std`
    let mut dq1 = VecDeque::with_capacity(4);
    dq1.push_back(99_u8);
    dq1.push_back(1_u8);
    dq1.push_back(2_u8);
    dq1.pop_front();
    dq1.push_back(3_u8); // Wraps across two internal ring segments
    let dq2: VecDeque<u16> = VecDeque::from([1, 2, 4]);
    assert_eq!(dq1.pure_cmp(&dq2), Ordering::Less);
    assert!(dq1.pure_eq(&VecDeque::from([1_u16, 2, 3])));
    assert_eq!(dq1.view().back(), Some(&3));
    assert_eq!(dq1.view().iter().copied().sum::<u8>(), 6);

    // 2. `LinkedList` comparisons and views
    let ll1: LinkedList<u8> = LinkedList::from([1, 2, 3]);
    let ll2: LinkedList<u16> = LinkedList::from([1, 2, 4]);
    assert!(!ll1.pure_eq(&ll2));
    assert_eq!(ll1.pure_cmp(&ll2), Ordering::Less);
    assert_eq!(ll1.view().back(), Some(&3));
    assert_eq!(ll1.view().iter().copied().sum::<u8>(), 6);

    // 3. `BinaryHeapView` / `BTreeSetView` / `BTreeMapView` query methods
    let mut bh = BinaryHeap::new();
    assert!(bh.view().is_empty() && bh.view().peek().is_none());
    bh.push(10_i32);
    assert_eq!(bh.view().peek(), Some(&10));

    let bs: BTreeSet<i32> = BTreeSet::from([1, 2, 3]);
    assert!(!bs.view().is_empty());
    assert_eq!(bs.view().iter().copied().sum::<i32>(), 6);

    let bm: BTreeMap<i32, i32> = BTreeMap::from([(1, 10), (2, 20)]);
    assert!(!bm.view().is_empty());
    assert_eq!(bm.view().iter().map(|(&k, &v)| k + v).sum::<i32>(), 33);

    // 4. `AllElemsDistinct` exercises `PureIter::Clone` on ordered containers
    assert!(AllElemsDistinct::<EqRef>::call(dq1.view()));
    assert!(AllElemsDistinct::<EqRef>::call(ll1.view()));
    assert!(AllElemsDistinct::<EqRef>::call(bs.view()));
    assert!(AllElemsDistinct::<Then<MapPair<Proj<1>, Proj<1>>, EqRef>>::call(bm.view()));

    // 5. `BaseSplitByte` works on `&[u8]` and `[u8; N]`
    let raw_bytes: &[u8] = b"ab-cd";
    let arr_bytes: [u8; 5] = *b"ab-cd";
    assert!(AllSplitNonEmpty::call(raw_bytes.view()));
    assert!(AllSplitNonEmpty::call(arr_bytes.view()));
    assert!(!AllSplitNonEmpty::call(b"ab--cd".as_slice().view()));

    // 6. `TakeWhileIter` keeps returning `None` after early stop (fused semantics)
    let mut tw = IterTakeWhile::<Gt0>::call(Elems::call([2_i32, 1, -1, 5].as_slice().view()));
    assert_eq!(tw.next(), Some(&2));
    assert_eq!(tw.next(), Some(&1));
    assert_eq!(tw.next(), None);
    assert_eq!(tw.next(), None);

    // 7. Heterogeneous `BTreeSet` lookup consistency via `Subset::Borrow` (array / &[T] / &str / Box / Rc / Arc / Cow / CStr)
    let mut set_arr: BTreeSet<Subset<IsNonEmpty, [u8; 2]>> = BTreeSet::new();
    set_arr.insert(Subset::try_from_val([1_u8, 2]).expect("non-empty"));
    assert!(set_arr.contains([1_u8, 2].as_slice()));

    let mut set_slice_ref: BTreeSet<Subset<IsNonEmpty, &[u8]>> = BTreeSet::new();
    set_slice_ref.insert(Subset::try_from_val([3_u8, 4].as_slice()).expect("non-empty"));
    assert!(set_slice_ref.contains([3_u8, 4].as_slice()));

    let mut set_str_ref: BTreeSet<Subset<IsNonEmpty, &str>> = BTreeSet::new();
    set_str_ref.insert(Subset::try_from_val("hi").expect("non-empty"));
    assert!(set_str_ref.contains("hi"));

    let mut set_box_slice: BTreeSet<Subset<IsNonEmpty, Box<[u8]>>> = BTreeSet::new();
    set_box_slice.insert(Subset::try_from_val(Box::<[u8]>::from([5_u8])).expect("non-empty"));
    assert!(set_box_slice.contains([5_u8].as_slice()));

    let mut set_rc_slice: BTreeSet<Subset<IsNonEmpty, Rc<[u8]>>> = BTreeSet::new();
    set_rc_slice.insert(Subset::try_from_val(Rc::<[u8]>::from([6_u8])).expect("non-empty"));
    assert!(set_rc_slice.contains([6_u8].as_slice()));

    let mut set_arc_slice: BTreeSet<Subset<IsNonEmpty, Arc<[u8]>>> = BTreeSet::new();
    set_arc_slice.insert(Subset::try_from_val(Arc::<[u8]>::from([7_u8])).expect("non-empty"));
    assert!(set_arc_slice.contains([7_u8].as_slice()));

    let mut set_cow_slice: BTreeSet<Subset<IsNonEmpty, Cow<'_, [u8]>>> = BTreeSet::new();
    set_cow_slice
        .insert(Subset::try_from_val(Cow::Borrowed([8_u8].as_slice())).expect("non-empty"));
    assert!(set_cow_slice.contains([8_u8].as_slice()));

    let cs = CString::new("cstr").expect("cstr");
    let mut set_cow_cstr: BTreeSet<Subset<IsNonEmpty, Cow<'_, CStr>>> = BTreeSet::new();
    set_cow_cstr.insert(Subset::try_from_val(Cow::Borrowed(cs.as_c_str())).expect("non-empty"));
    assert!(set_cow_cstr.contains(cs.as_c_str()));
}

#[cfg(feature = "std")]
#[test]
fn std_os_str_subset_borrow_heterogeneous_lookup_works() {
    use std::borrow::Cow;
    use std::collections::HashSet;
    use std::ffi::OsStr;
    use std::rc::Rc;
    use std::sync::Arc;

    let key = OsStr::new("fy-os");

    let mut ref_set: HashSet<Subset<IsNonEmpty, &OsStr>> = HashSet::new();
    ref_set.insert(Subset::try_from_val(key).expect("non-empty"));
    assert!(ref_set.contains(key));

    let mut box_set: HashSet<Subset<IsNonEmpty, Box<OsStr>>> = HashSet::new();
    box_set.insert(Subset::try_from_val(Box::<OsStr>::from(key)).expect("non-empty"));
    assert!(box_set.contains(key));

    let mut rc_set: HashSet<Subset<IsNonEmpty, Rc<OsStr>>> = HashSet::new();
    rc_set.insert(Subset::try_from_val(Rc::<OsStr>::from(key)).expect("non-empty"));
    assert!(rc_set.contains(key));

    let mut arc_set: HashSet<Subset<IsNonEmpty, Arc<OsStr>>> = HashSet::new();
    arc_set.insert(Subset::try_from_val(Arc::<OsStr>::from(key)).expect("non-empty"));
    assert!(arc_set.contains(key));

    let mut cow_set: HashSet<Subset<IsNonEmpty, Cow<'_, OsStr>>> = HashSet::new();
    cow_set.insert(Subset::try_from_val(Cow::Borrowed(key)).expect("non-empty"));
    assert!(cow_set.contains(key));
}
