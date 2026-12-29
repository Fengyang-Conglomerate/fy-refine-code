//! Source-level `#![no_std]` integration tests for `fy-refine`.
//!
//! This test crate does not import `std` or `alloc` directly (and enables `#![forbid(unsafe_code)]`).
//! Note: the host `#[test]` harness links `libtest`, and `toml` in `dev-dependencies` unifies
//! `serde/std` during test builds; true zero-`std` verification for `no_std` and `no_std + serde`
//! is enforced via bare-metal cross-compilation:
//! `cargo check -p fy-refine --no-default-features --features "macros,serde" --target thumbv7m-none-eabi`.

#![no_std]
#![forbid(unsafe_code)]

use fy_refine::prelude::*;

#[test]
fn no_std_facade_prelude_and_macros_work() {
    type ByteUpper = ByRef<InRangeClosedClosed<Const<U8<b'A'>>, Const<U8<b'Z'>>>>;
    type ByteLower = ByRef<InRangeClosedClosed<Const<U8<b'a'>>, Const<U8<b'z'>>>>;
    type ByteAlpha = or_fork!(ByteUpper, ByteLower);
    type Label = and_fork!(
        or_fork!(LenInRangeClosedClosed<2, 3>, LenInRangeClosedClosed<5, 8>),
        AllBytes<ByteAlpha>,
        AllBytes<Not<ByteUpper>>,
    );
    type DepRule = and_then!(IsNonEmpty, then!(Index<0>, Gt0), then!(Index<0>, IsEven));

    assert!(Subset::<Label, str>::try_from_ref("zh").is_ok());
    assert!(Subset::<Label, str>::try_from_ref("ZH").is_err());
    assert!(Subset::<Label, str>::try_from_ref("abcd").is_err());

    // Left-to-right exact error peeling for right-associative `and_fork!` under pure `no_std`:
    // confirm step 1 matched the `2..=3` length branch, then peel into the step 3 `AllBytes<Not<ByteUpper>>` failure
    match Subset::<Label, str>::try_from_ref("ZH")
        .expect_err("uppercase")
        .into_branch()
    {
        OrBranch::Second(len_ok) => match len_ok.into_branch() {
            OrBranch::First(len_2_to_3) => match len_2_to_3.into_branch() {
                OrBranch::Second(alpha_ok_has_upper) => {
                    assert_eq!(alpha_ok_has_upper.as_inner(), "ZH");
                }
                OrBranch::First(_) => panic!("expected all alpha"),
            },
            OrBranch::Second(_) => panic!("expected len in 2..=3"),
        },
        OrBranch::First(_) => panic!("expected valid len"),
    }

    // Verify `and_then!` dependent refinement tower under pure `no_std` with `promise_as_drop_second`
    let ok = Subset::<DepRule, [i32]>::try_prove_ref(&[8_i32, 1][..]).expect("ok");
    let ne: &Subset<IsNonEmpty, [i32]> = ok.promise_as_drop_second().into_subset();
    assert_eq!(ne.as_inner()[0], 8);
    assert!(Subset::<DepRule, [i32]>::try_from_ref(&[7_i32][..]).is_err());
}

#[test]
fn no_std_facade_four_arg_macros_work() {
    type FourAnd = and_fork!(Gt0, IsEven, IsMultipleOf<4>, LtConst<Const<I32<100>>>);
    type FourOr = or_fork!(LenEq<1>, LenEq<2>, LenEq<3>, LenEq<4>);
    type FourThen = then!(
        SplitByte<b'-'>,
        IterSkip<1>,
        IterFirst,
        IsSomeAnd<IsNonEmpty>
    );
    type FourDep = and_then!(
        IsNonEmpty,
        then!(Index<0>, Gt0),
        then!(Index<0>, IsEven),
        then!(Index<0>, IsMultipleOf<4>)
    );

    assert!(Subset::<FourAnd, i32>::try_from_val(16).is_ok());
    assert!(Subset::<FourAnd, i32>::try_from_val(104).is_err());
    assert!(Subset::<FourOr, str>::try_from_ref("abcd").is_ok());
    assert!(Subset::<FourOr, str>::try_from_ref("abcde").is_err());
    assert!(Subset::<FourThen, str>::try_from_ref("a-b").is_ok());
    assert!(Subset::<FourThen, str>::try_from_ref("a-").is_err());
    assert!(Subset::<FourDep, [i32]>::try_from_ref(&[12_i32][..]).is_ok());
    assert!(Subset::<FourDep, [i32]>::try_from_ref(&[6_i32][..]).is_err());
}

#[cfg(feature = "serde")]
#[test]
fn no_std_facade_serde_trait_bounds_hold() {
    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    fn assert_borrowed_de<'de, T: serde::Deserialize<'de>>() {}

    assert_serde::<Subset<Gt0, i32>>();
    assert_serde::<CanonicalF32>();
    assert_borrowed_de::<&Subset<IsNonEmpty, str>>();
}

#[cfg(feature = "macros")]
#[test]
fn no_std_facade_derives_work() {
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    struct Point {
        x: i32,
        y: i32,
    }

    type FirstQuadrant = and_fork!(then!(point::X, Gt0), then!(point::Y, Gt0));
    let pt = Subset::<FirstQuadrant, Point>::try_from_val(Point { x: 3, y: 4 }).expect("ok");
    assert_eq!(*point::X::call(&pt), 3);
    assert_eq!(*point::Y::call(&pt), 4);
}
