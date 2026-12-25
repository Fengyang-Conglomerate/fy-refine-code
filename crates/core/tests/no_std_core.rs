//! Pure `#![no_std]` integration tests for `fy-refine-core`.
//!
//! This test crate links neither `std` nor `alloc` (and enforces `#![forbid(unsafe_code)]`).
//! Together with `cargo test -p fy-refine-core --no-default-features` and bare-metal cross-checking
//! `cargo check -p fy-refine-core --no-default-features --target thumbv7m-none-eabi`,
//! it verifies pure `no_std` compilation and runtime behavior, covering:
//! - checked `Subset` construction and adding/dropping conjunctive promises;
//! - lossless branch decomposition and `Copy` for exact proofs (`Proof` / `CheckErr`);
//! - enum control flow via `MatchOnly` / `IfSome` / `NotVariant` / `UnwrapSome` / `Uninhabited`;
//! - stateless `PureIter` combinators (including vacuous empty-slice boundaries and `CStr` byte streams/splitting);
//! - `InRange*` range aliases and ASCII character combinators;
//! - total order and parity on `CanonicalF32` / `IntegerF32`;
//! - variant protocols and cross-layer subset comparisons for `Poll`, `Ordering`, `Bound`, `core::net`,
//!   `ControlFlow`, `IfBranch`, `FpCategory`, and `PhantomPinned`.

#![no_std]
#![forbid(unsafe_code)]

use core::marker::PhantomPinned;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4};
use core::num::FpCategory;
use core::ops::ControlFlow;

use fy_refine_core::func::ascii::{IsAsciiAlphanumeric, NoAsciiUppercase};
use fy_refine_core::func::branch::{AndThen, IfSome, IsNone, MatchOnly, NotVariant, UnwrapSome};
use fy_refine_core::func::cmp::{
    EqRef, EqRefPair, Gt0, InRangeClosedClosed, InRangeClosedOpen, InRangeOpenClosed,
    InRangeOpenOpen, Lt0, LtRef,
};
use fy_refine_core::func::constant::{Const, U8};
use fy_refine_core::func::float::IsInt;
use fy_refine_core::func::int::{IsEven, IsOdd};
use fy_refine_core::func::iter::{
    AllBytes, AllElems, AnyElem, Elems, IterAll, IterAny, IterPairs, IterWindows2, SplitByte,
};
use fy_refine_core::func::len::IsNonEmpty;
use fy_refine_core::func::logic::{AndFork, OrFork, True};
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::wire::single::{Always, Id, Then};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::variant::{IfBranch, On, option};
use fy_refine_core::subset::Subset;
use fy_refine_core::subset::exact::{ArmBranch, OrBranch};
use fy_refine_core::subset::float::{CanonicalF32, IntegerF32};

#[test]
fn no_std_core_subset_exact_proof_and_ranges_work() {
    type CC = InRangeClosedClosed<Const<U8<10>>, Const<U8<20>>>;
    type CO = InRangeClosedOpen<Const<U8<10>>, Const<U8<20>>>;
    type OC = InRangeOpenClosed<Const<U8<10>>, Const<U8<20>>>;
    type OO = InRangeOpenOpen<Const<U8<10>>, Const<U8<20>>>;
    type NonZeroInt = OrFork<Lt0, Gt0>;

    assert!(Subset::<CC, u8>::try_from_val(10).is_ok());
    assert!(Subset::<CC, u8>::try_from_val(20).is_ok());
    assert!(Subset::<CO, u8>::try_from_val(10).is_ok());
    assert!(Subset::<CO, u8>::try_from_val(20).is_err());
    assert!(Subset::<OC, u8>::try_from_val(10).is_err());
    assert!(Subset::<OC, u8>::try_from_val(20).is_ok());
    assert!(Subset::<OO, u8>::try_from_val(11).is_ok());
    assert!(Subset::<OO, u8>::try_from_val(10).is_err());
    assert!(Subset::<OO, u8>::try_from_val(20).is_err());

    let proof = Subset::<NonZeroInt, i32>::try_prove_val(42).expect("42 > 0");
    let proof_copy = proof;
    match proof_copy.as_branch() {
        OrBranch::Second(pos) => assert_eq!(*pos.as_inner(), 42),
        OrBranch::First(_) => panic!("expected Gt0"),
    }
    let sub: Subset<NonZeroInt, i32> = proof.into_subset();
    assert_eq!(sub, 42_i32);
    assert_eq!(42_i32, sub);

    let err = Subset::<NonZeroInt, i32>::try_from_val(0).expect_err("0 == 0");
    let err_copy = err;
    assert_eq!(*err_copy.promise_as_drop_second().as_inner(), 0);
    assert_eq!(err.promise_into_drop_first().into_inner(), 0);
}

#[test]
fn no_std_core_match_and_then_and_iter_work() {
    type NotNoneThenPos = AndThen<NotVariant<option::None>, Then<UnwrapSome, Gt0>>;
    type OptRule = MatchOnly<(
        On<option::Some, Then<Proj<0>, Gt0>>,
        On<option::None, Always<True>>,
    )>;
    type CrossOpt = IfSome<Proj<0>, EqRefPair<Id, Proj<1>>, Always<True>>;
    type AllPos = AllElems<Gt0>;
    type AnyPos = AnyElem<Gt0>;
    type AllLabelsLowerAlnum = Then<
        SplitByte<b'-'>,
        IterAll<AndFork<IsNonEmpty, AndFork<AllBytes<IsAsciiAlphanumeric>, NoAsciiUppercase>>>,
    >;
    type StrictAsc = Then<Elems, Then<IterWindows2, IterAll<LtRef>>>;
    type AnyEqualPair = Then<Elems, Then<IterPairs, IterAny<EqRef>>>;

    let proof = Subset::<NotNoneThenPos, Option<i32>>::try_prove_val(Some(9)).expect("Some(9)");
    let not_none: Subset<NotVariant<option::None>, Option<i32>> =
        proof.promise_into_drop_second().into_subset();
    assert_eq!(*UnwrapSome::call(&not_none), 9);

    let none_sub: Subset<IsNone, Option<i32>> = Subset::from_none();
    assert!(none_sub.as_inner().is_none());

    match Subset::<OptRule, Option<i32>>::try_prove_val(None)
        .expect("None ok")
        .into_branch()
    {
        ArmBranch::Rest(none_proof) => assert!(none_proof.as_inner().is_none()),
        ArmBranch::Hit(_) => panic!("expected None branch"),
    }

    assert!(Subset::<CrossOpt, (Option<u8>, u8)>::try_from_val((Some(7), 7)).is_ok());
    assert!(Subset::<CrossOpt, (Option<u8>, u8)>::try_from_val((None, 7)).is_ok());
    assert!(Subset::<CrossOpt, (Option<u8>, u8)>::try_from_val((Some(3), 7)).is_err());

    // `PureIter` vacuous truth/falsity on empty slices, splitting, windows, and pairs work in pure `no_std`
    let empty: &[i32] = &[];
    assert!(Subset::<AllPos, [i32]>::try_from_ref(empty).is_ok());
    assert!(Subset::<AnyPos, [i32]>::try_from_ref(empty).is_err());

    assert!(Subset::<AllLabelsLowerAlnum, str>::try_from_ref("zh-hans-cn").is_ok());
    assert!(Subset::<AllLabelsLowerAlnum, str>::try_from_ref("zh-Hans-cn").is_err());
    assert!(Subset::<AllLabelsLowerAlnum, str>::try_from_ref("zh--cn").is_err());

    assert!(Subset::<StrictAsc, [u8]>::try_from_ref(&[1_u8, 2, 3][..]).is_ok());
    assert!(Subset::<StrictAsc, [u8]>::try_from_ref(&[1_u8, 2, 2][..]).is_err());

    assert!(Subset::<AnyEqualPair, [u8]>::try_from_ref(&[1_u8, 2, 1][..]).is_ok());
    assert!(Subset::<AnyEqualPair, [u8]>::try_from_ref(&[1_u8, 2, 3][..]).is_err());
}

#[test]
fn no_std_core_canonical_float_and_core_comparisons_work() {
    let cf = CanonicalF32::try_from_val(4.0_f32).expect("canonical");
    let int_f: Subset<IsInt, CanonicalF32> = Subset::try_from_val(cf).expect("integer float");
    let even_f: Subset<IsEven, Subset<IsInt, CanonicalF32>> =
        Subset::try_from_val(int_f).expect("even");
    assert!(Subset::<IsOdd, Subset<IsInt, CanonicalF32>>::try_from_val(int_f).is_err());
    assert_eq!(even_f, cf);
    assert!(IntegerF32::try_from_val(Subset::try_from_val(cf).expect("rational")).is_ok());

    let cf_val = ControlFlow::<u8, i32>::Break(5);
    let cf_sub: Subset<Always<True>, ControlFlow<u8, i32>> =
        Subset::try_from_val(cf_val).expect("ok");
    assert_eq!(cf_sub, cf_val);
    assert_eq!(cf_val, cf_sub);

    let branch_val = IfBranch::<u8, i32>::Then(3);
    let branch_sub: Subset<Always<True>, IfBranch<u8, i32>> =
        Subset::try_from_val(branch_val).expect("ok");
    assert_eq!(branch_sub, branch_val);
    assert_eq!(branch_val, branch_sub);

    let v4 = Ipv4Addr::LOCALHOST;
    let v4_sub: Subset<Always<True>, Ipv4Addr> = Subset::try_from_val(v4).expect("ok");
    assert_eq!(v4_sub, v4);
    assert_eq!(v4, v4_sub);

    let ip = IpAddr::V6(Ipv6Addr::LOCALHOST);
    let ip_sub: Subset<Always<True>, IpAddr> = Subset::try_from_val(ip).expect("ok");
    assert_eq!(ip_sub, ip);
    assert_eq!(ip, ip_sub);

    let sock = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 8080));
    let sock_sub: Subset<Always<True>, SocketAddr> = Subset::try_from_val(sock).expect("ok");
    assert_eq!(sock_sub, sock);
    assert_eq!(sock, sock_sub);

    let cat = FpCategory::Normal;
    let cat_sub: Subset<Always<True>, FpCategory> = Subset::try_from_val(cat).expect("ok");
    assert_eq!(cat_sub, cat);
    assert_eq!(cat, cat_sub);

    let pin_sub: Subset<Always<True>, PhantomPinned> =
        Subset::try_from_val(PhantomPinned).expect("ok");
    assert_eq!(pin_sub, PhantomPinned);
    assert_eq!(PhantomPinned, pin_sub);
}

#[test]
fn no_std_core_poll_cstr_iter_extra_enum_variants_and_uninhabited_work() {
    use core::cmp::Ordering;
    use core::convert::Infallible;
    use core::ffi::CStr;
    use core::mem::ManuallyDrop;
    use core::ops::Bound;
    use core::task::Poll;

    use fy_refine_core::func::branch::{IsVariant, UnwrapVariant};
    use fy_refine_core::func::cmp::EqConst;
    use fy_refine_core::func::constant::{Const, U8};
    use fy_refine_core::func::iter::{Bytes, IterCount};
    use fy_refine_core::func::logic::False;
    use fy_refine_core::pure::variant::{
        bound, fp_category, ip_addr, ordering, poll, result, socket_addr,
    };

    type ReadyPos = AndThen<NotVariant<poll::Pending>, Then<UnwrapVariant<poll::Ready>, Gt0>>;
    type IsNotLess = MatchOnly<(
        On<ordering::Less, Always<False>>,
        On<ordering::Equal, Always<True>>,
        On<ordering::Greater, Always<True>>,
    )>;
    type PosBound = MatchOnly<(
        On<bound::Included, Then<Proj<0>, Gt0>>,
        On<bound::Excluded, Then<Proj<0>, Gt0>>,
        On<bound::Unbounded, Always<True>>,
    )>;
    type FiniteCat = MatchOnly<(
        On<fp_category::Zero, Always<True>>,
        On<fp_category::Subnormal, Always<True>>,
        On<fp_category::Normal, Always<True>>,
        On<fp_category::Infinite, Always<False>>,
        On<fp_category::Nan, Always<False>>,
    )>;
    type CStrSegsNonEmpty = Then<SplitByte<b':'>, IterAll<IsNonEmpty>>;
    type OnlyOkTuple = MatchOnly<(On<result::Ok, Then<Proj<0>, Gt0>>,)>;

    // 1. `Poll<T>` comparison, variant matching, and monotonic `UnwrapVariant<Ready>` via `NotVariant<Pending>`
    let poll_ok = Subset::<ReadyPos, Poll<i32>>::try_from_val(Poll::Ready(9)).expect("Ready(9)");
    assert_eq!(poll_ok, Poll::Ready(9));
    assert_eq!(Poll::Ready(9), poll_ok);
    assert!(poll_ok < Poll::<i32>::Pending);
    assert!(Poll::<i32>::Pending > poll_ok);
    assert!(Subset::<ReadyPos, Poll<i32>>::try_from_val(Poll::Pending).is_err());

    // 2. Exhaustive variant matching and unwrapping for `Ordering` / `Bound` / `FpCategory` / `IpAddr` / `SocketAddr`
    assert!(Subset::<IsNotLess, Ordering>::try_from_val(Ordering::Equal).is_ok());
    assert!(Subset::<IsNotLess, Ordering>::try_from_val(Ordering::Less).is_err());

    assert!(Subset::<PosBound, Bound<i32>>::try_from_val(Bound::Included(1)).is_ok());
    assert!(Subset::<PosBound, Bound<i32>>::try_from_val(Bound::Excluded(0)).is_err());
    assert!(Subset::<PosBound, Bound<i32>>::try_from_val(Bound::Unbounded).is_ok());

    assert!(Subset::<FiniteCat, FpCategory>::try_from_val(FpCategory::Normal).is_ok());
    assert!(Subset::<FiniteCat, FpCategory>::try_from_val(FpCategory::Nan).is_err());

    let ip_v4_sub =
        Subset::<IsVariant<ip_addr::V4>, IpAddr>::try_from_val(IpAddr::V4(Ipv4Addr::LOCALHOST))
            .expect("v4");
    assert_eq!(
        *UnwrapVariant::<ip_addr::V4>::call(&ip_v4_sub),
        Ipv4Addr::LOCALHOST
    );

    let sock_v4 = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 80));
    let sock_v4_sub =
        Subset::<NotVariant<socket_addr::V6>, SocketAddr>::try_from_val(sock_v4).expect("v4");
    assert_eq!(
        UnwrapVariant::<socket_addr::V4>::call(&sock_v4_sub).port(),
        80
    );

    // 3. `CStr` pure byte stream and byte splitting (excluding trailing NUL)
    assert_eq!(Then::<Bytes, IterCount>::call(c"abc"), 3);
    assert!(AllBytes::<EqConst<Const<U8<b'a'>>>>::call(c"aaa"));
    assert!(Subset::<CStrSegsNonEmpty, CStr>::try_from_ref(c"a:b:c").is_ok());
    assert!(Subset::<CStrSegsNonEmpty, CStr>::try_from_ref(c"a::c").is_err());

    // 4. Extended `Uninhabited` empty-type branch exemption (1-tuple, `ManuallyDrop`, `Subset<_, Infallible>`)
    assert!(Subset::<OnlyOkTuple, Result<i32, (Infallible,)>>::try_from_val(Ok(3)).is_ok());
    assert!(
        Subset::<OnlyOkTuple, Result<i32, ManuallyDrop<Infallible>>>::try_from_val(Ok(3)).is_ok()
    );
    assert!(
        Subset::<OnlyOkTuple, Result<i32, Subset<Always<True>, Infallible>>>::try_from_val(Ok(3))
            .is_ok()
    );
}
