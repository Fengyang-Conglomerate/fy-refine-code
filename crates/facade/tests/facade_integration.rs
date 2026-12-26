//! End-to-end integration tests for the `fy-refine` facade crate: depending solely on `fy_refine`
//! (without importing `fy_refine_core` or `fy_refine_macro`), verifying `prelude`, flat declarative
//! macros (`and_fork!` / `or_fork!` / `then!` / `and_then!`), out-of-the-box derive macros, and
//! exact proofs.

#![forbid(unsafe_code)]

use fy_refine::prelude::*;

#[test]
fn facade_macros_and_lang_tag_rules_work_via_single_prelude() {
    type UKey = and_fork!(
        LenEq<2>,
        then!(
            AsBytes,
            and_fork!(
                then!(First, IsSomeAnd<IsAsciiAlphanumeric>),
                then!(Last, IsSomeAnd<IsAsciiAlphabetic>),
            )
        ),
    );
    type UAttrOrType = and_fork!(LenInRangeClosedClosed<3, 8>, AllBytes<IsAsciiAlphanumeric>);
    type UExt = and_fork!(
        then!(SplitByte<b'-'>, IterAll<or_fork!(UKey, UAttrOrType)>),
        then!(
            SplitByte<b'-'>,
            IterTakeWhile<LenGe<3>>,
            IterAllDistinct<EqIgnoreAsciiCaseRef>
        ),
        then!(
            SplitByte<b'-'>,
            IterSkipWhile<LenGe<3>>,
            IterFilter<LenEq<2>>,
            IterAllDistinct<EqIgnoreAsciiCaseRef>
        ),
    );
    type CanonicalVariant = and_fork!(
        AllBytes<IsAsciiAlphanumeric>,
        or_fork!(
            LenInRangeClosedClosed<5, 8>,
            and_fork!(LenEq<4>, then!(AsBytes, First, IsSomeAnd<IsAsciiDigit>)),
        ),
        NoAsciiUppercase,
    );
    type RightAnd3 = and_fork!(Gt0, IsEven, IsMultipleOf<4>);
    type RightOr3 = or_fork!(Lt0, Eq0, IsEven);

    assert!(Subset::<UExt, str>::try_from_ref("attr1-ca-gregory-kf-upper").is_ok());
    assert!(Subset::<UExt, str>::try_from_ref("attr1-ATTR1-ca-gregory").is_err());
    assert!(Subset::<UExt, str>::try_from_ref("ca-gregory-CA-iso").is_err());

    assert!(Subset::<CanonicalVariant, str>::try_from_ref("1996").is_ok());
    assert!(Subset::<CanonicalVariant, str>::try_from_ref("fonipa").is_ok());
    assert!(Subset::<CanonicalVariant, str>::try_from_ref("Fonipa").is_err());

    // Verify right-associativity of `and_fork!` and `or_fork!` so exact proofs/errors peel left-to-right in evaluation order
    let _: fn(RightAnd3) -> AndFork<Gt0, AndFork<IsEven, IsMultipleOf<4>>> = |x| x;
    match Subset::<RightAnd3, i32>::try_from_val(6)
        .expect_err("step 3 fail")
        .into_branch()
    {
        OrBranch::Second(after_gt0) => match after_gt0.into_branch() {
            OrBranch::Second(step3_err) => {
                let sub: Subset<AndFork<Gt0, AndFork<IsEven, NotMultipleOf<4>>>, i32> =
                    step3_err.into_subset();
                assert_eq!(*sub.as_inner(), 6);
            }
            OrBranch::First(_) => panic!("expected step 3 failure"),
        },
        OrBranch::First(_) => panic!("expected > 0"),
    }

    let _: fn(RightOr3) -> OrFork<Lt0, OrFork<Eq0, IsEven>> = |x| x;
    match Subset::<RightOr3, i32>::try_prove_val(4)
        .expect("step 3 ok")
        .into_branch()
    {
        OrBranch::Second(after_lt0) => match after_lt0.into_branch() {
            OrBranch::Second(step3_ok) => assert_eq!(*step3_ok.as_inner(), 4),
            OrBranch::First(_) => panic!("expected step 3 ok"),
        },
        OrBranch::First(_) => panic!("expected >= 0"),
    }
}

#[test]
fn and_then_right_associative_dependent_tower_works() {
    type Rule = and_then!(IsNonEmpty, then!(Index<0>, Gt0), then!(Index<0>, IsEven));

    assert!(Subset::<Rule, [i32]>::try_from_ref(&[8, -1][..]).is_ok());

    let err_empty = Subset::<Rule, [i32]>::try_from_ref(&[][..]).expect_err("empty");
    assert!(matches!(err_empty.into_branch(), OrBranch::First(_)));

    let err_odd = Subset::<Rule, [i32]>::try_from_ref(&[7, -1][..]).expect_err("odd");
    match err_odd.into_branch() {
        OrBranch::Second(after_non_empty) => match after_non_empty.into_branch() {
            OrBranch::Second(gt0_and_odd) => {
                assert_eq!(gt0_and_odd.as_inner()[0], 7);
            }
            OrBranch::First(_) => panic!("expected > 0 but odd"),
        },
        OrBranch::First(_) => panic!("expected non-empty"),
    }
}

#[cfg(feature = "macros")]
#[test]
fn facade_derives_work_out_of_the_box_without_crate_attr() {
    use core::cell::Cell;

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    struct Config {
        port: u16,
        host: &'static str,
        #[refine(opaque)]
        hits: Cell<u32>,
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    enum Action {
        Ping,
        Send {
            bytes: u32,
            #[refine(opaque)]
            trace_id: Cell<u64>,
        },
    }

    type ValidConfig = and_fork!(
        then!(
            config::Port,
            InRangeClosedClosed<Const<U16<1>>, Const<U16<65535>>>
        ),
        then!(config::Host, and_fork!(IsNonEmpty, NoAsciiUppercase)),
    );
    type ValidAction = MatchOnly<(
        On<action::Ping, Always<True>>,
        On<action::Send, then!(Proj<0>, action::send_view::Bytes, Gt0)>,
    )>;

    let cfg = Config {
        port: 8080,
        host: "api.example.com",
        hits: Cell::new(0),
    };
    let sub_cfg = Subset::<ValidConfig, Config>::try_from_val(cfg).expect("valid config");
    sub_cfg.as_inner().hits.set(42);
    assert_eq!(*config::Port::call(&sub_cfg), 8080);

    let act = Action::Send {
        bytes: 128,
        trace_id: Cell::new(7),
    };
    let sub_act = Subset::<ValidAction, Action>::try_from_val(act).expect("valid action");
    assert!(IsVariant::<action::Send>::call(&sub_act));
}

#[cfg(all(feature = "std", feature = "serde", feature = "macros"))]
#[test]
fn facade_serde_roundtrip_with_derived_struct_works() {
    #[derive(Debug, serde::Serialize, serde::Deserialize, PureView, PureEq)]
    struct PortCfg {
        port: u16,
    }

    type NonZeroPort = then!(port_cfg::Port, Gt0);
    let sub = Subset::<NonZeroPort, PortCfg>::try_from_val(PortCfg { port: 443 }).expect("ok");
    let text = toml::to_string(&sub).expect("serialize");
    let decoded: Subset<NonZeroPort, PortCfg> = toml::from_str(&text).expect("deserialize");
    assert_eq!(decoded, sub);
    assert!(toml::from_str::<Subset<NonZeroPort, PortCfg>>("port = 0").is_err());
}
