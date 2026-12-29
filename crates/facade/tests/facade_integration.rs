//! End-to-end integration tests for the `fy-refine` facade crate: depending solely on `fy_refine`
//! (without importing `fy_refine_core` or `fy_refine_macro`), verifying `prelude`, flat declarative
//! macros (`and_fork!` / `or_fork!` / `then!` / `and_then!`), out-of-the-box derive macros, and
//! exact proofs.

#![forbid(unsafe_code)]

use fy_refine::prelude::*;

#[test]
fn facade_macros_and_structural_rules_work_via_single_prelude() {
    type ByteDigit = ByRef<InRangeClosedClosed<Const<U8<b'0'>>, Const<U8<b'9'>>>>;
    type ByteLower = ByRef<InRangeClosedClosed<Const<U8<b'a'>>, Const<U8<b'z'>>>>;
    type ByteLowerAlnum = or_fork!(ByteLower, ByteDigit);
    type SegKey = and_fork!(
        LenEq<2>,
        then!(
            AsBytes,
            and_fork!(
                then!(First, IsSomeAnd<ByteLowerAlnum>),
                then!(Last, IsSomeAnd<ByteLower>),
            )
        ),
    );
    type SegVal = and_fork!(LenInRangeClosedClosed<3, 8>, AllBytes<ByteLowerAlnum>);
    type GroupedExt = and_fork!(
        then!(SplitByte<b'-'>, IterAll<or_fork!(SegKey, SegVal)>),
        then!(
            SplitByte<b'-'>,
            IterTakeWhile<LenGe<3>>,
            IterAllDistinct<EqRef>
        ),
        then!(
            SplitByte<b'-'>,
            IterSkipWhile<LenGe<3>>,
            IterFilter<LenEq<2>>,
            IterAllDistinct<EqRef>
        ),
    );
    type LowerVariant = and_fork!(
        AllBytes<ByteLowerAlnum>,
        or_fork!(
            LenInRangeClosedClosed<5, 8>,
            and_fork!(LenEq<4>, then!(AsBytes, First, IsSomeAnd<ByteDigit>)),
        ),
    );
    type RightAnd3 = and_fork!(Gt0, IsEven, IsMultipleOf<4>);
    type RightOr3 = or_fork!(Lt0, Eq0, IsEven);

    assert!(Subset::<GroupedExt, str>::try_from_ref("attr1-ca-gregory-kf-upper").is_ok());
    assert!(Subset::<GroupedExt, str>::try_from_ref("attr1-attr1-ca-gregory").is_err());
    assert!(Subset::<GroupedExt, str>::try_from_ref("ca-gregory-ca-iso").is_err());

    assert!(Subset::<LowerVariant, str>::try_from_ref("1996").is_ok());
    assert!(Subset::<LowerVariant, str>::try_from_ref("fonipa").is_ok());
    assert!(Subset::<LowerVariant, str>::try_from_ref("Fonipa").is_err());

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
        then!(config::Host, and_fork!(IsNonEmpty, LenLe<253>)),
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

#[test]
fn facade_root_reexports_traits_and_const_macros_work() {
    // Verify the facade root re-exports both purity traits and derive macros in orthogonal
    // namespaces (without requiring extra `pure::*` imports)
    use fy_refine::{
        PureClone, PureDrop, PureEq, PureHash, PureOrd, define_const_str, define_const_val,
    };

    const fn assert_all_pure<T: PureDrop + PureClone + PureEq + PureOrd + PureHash>() {}
    assert_all_pure::<u32>();

    define_const_str! {
        /// Example canonical string constant.
        StrTrue = "true";
        StrRoot = "root";
    }
    define_const_val! {
        /// Example byte-slice constant.
        Magic: &'static [u8] = b"FY";
        Answer: u16 = 42;
    }

    assert!(EqConst::<Const<StrTrue>>::call("true"));
    assert_eq!(Const::<StrRoot>::call(()), "root");
    assert!(EqConst::<Const<Magic>>::call(&b"FY"[..]));
    assert_eq!(Const::<Answer>::call(()), 42);
}

#[cfg(all(feature = "std", feature = "macros"))]
#[test]
fn cross_carrier_pure_eq_and_ord_work_for_generic_structs() {
    use core::cell::Cell;
    use std::collections::BTreeSet;

    // 1. Model `ResolvedLanguageTag<C>`: generic string carrier + `#[refine(opaque)]` cache field
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(cross_carrier)]
    struct ResolvedTag<C: HasView<View = str>> {
        tag: Subset<IsNonEmpty, C>,
        #[refine(opaque)]
        cached_len: Cell<usize>,
    }

    // 2. Cross-carrier struct combining lifetime, type, and `const` generic parameters
    #[derive(Debug, PureView, PureEq, PureOrd)]
    #[refine(cross_carrier)]
    struct Tagged<'a, C, const N: usize> {
        key: C,
        note: &'a str,
        #[refine(opaque)]
        scratch: [u8; N],
    }

    let owned = ResolvedTag {
        tag: Subset::<IsNonEmpty, String>::try_from_val(String::from("zh-Hans-CN")).expect("ne"),
        cached_len: Cell::new(10),
    };
    let borrowed = ResolvedTag {
        tag: Subset::<IsNonEmpty, &str>::try_from_val("zh-Hans-CN").expect("ne"),
        cached_len: Cell::new(0),
    };
    let smaller = ResolvedTag {
        tag: Subset::<IsNonEmpty, &str>::try_from_val("en-US").expect("ne"),
        cached_len: Cell::new(999),
    };

    // Direct heterogeneous carrier comparison (ignoring the `opaque` cache)
    assert_eq!(owned, borrowed);
    assert_eq!(borrowed, owned);
    assert!(smaller < owned);
    assert!(owned > smaller);
    assert!(owned.pure_eq(&borrowed));
    assert_eq!(smaller.pure_cmp(&owned), core::cmp::Ordering::Less);

    // Same-carrier `Eq` / `Ord` integrates with `BTreeSet` (`cached_len` is masked by `#[refine(opaque)]`)
    #[allow(clippy::mutable_key_type)]
    let mut set = BTreeSet::new();
    set.insert(owned.clone());
    assert!(set.contains(&owned));

    // Direct cross-carrier comparison through `Subset` wrappers
    let sub_owned: Subset<Always<True>, ResolvedTag<String>> =
        Subset::try_from_val(owned).expect("ok");
    let sub_borrowed: Subset<Always<True>, ResolvedTag<&str>> =
        Subset::try_from_val(borrowed).expect("ok");
    assert_eq!(sub_owned, sub_borrowed);
    assert!(smaller.pure_lt(&sub_owned));
    assert!(sub_owned > smaller);

    let t1 = Tagged {
        key: String::from("k"),
        note: "v",
        scratch: [1_u8; 4],
    };
    let t2 = Tagged {
        key: "k",
        note: "v",
        scratch: [9_u8; 8],
    };
    assert_eq!(t1, t2);
    assert_eq!(t1.partial_cmp(&t2), Some(core::cmp::Ordering::Equal));
    assert_eq!(t1.scratch[0], 1);
    assert_eq!(t2.scratch[0], 9);
}

#[cfg(all(feature = "std", feature = "macros"))]
#[test]
fn cross_carrier_enum_eq_ord_and_stable_hash_work() {
    use core::cell::Cell;

    fn hash_of<T: core::hash::Hash>(val: &T) -> u64 {
        use core::hash::Hasher as _;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        val.hash(&mut h);
        h.finish()
    }

    #[derive(Debug, PureView, PureEq, PureOrd, PureHash)]
    #[refine(cross_carrier)]
    enum Entry<C> {
        Text(C),
        Named {
            label: C,
            #[refine(opaque)]
            seq: Cell<u32>,
        },
        #[refine(opaque)]
        Hidden(u8),
    }

    let e_owned = Entry::Named {
        label: String::from("beta"),
        seq: Cell::new(1),
    };
    let e_borrowed = Entry::Named {
        label: "beta",
        seq: Cell::new(99),
    };
    let e_text = Entry::Text("alpha");
    assert_eq!(e_owned, e_borrowed);
    assert!(e_text < e_owned);
    if let Entry::Named { seq, .. } = &e_owned {
        assert_eq!(seq.get(), 1);
    }
    let h1 = Entry::<String>::Hidden(1);
    let h2 = Entry::<&str>::Hidden(2);
    assert_eq!(h1, h2);
    if let Entry::Hidden(v) = h1 {
        assert_eq!(v, 1);
    }
    assert_eq!(hash_of(&e_owned), hash_of(&e_borrowed));
    assert_eq!(
        hash_of(&Entry::Text(String::from("alpha"))),
        hash_of(&e_text)
    );
    assert_eq!(hash_of(&Entry::<String>::Hidden(1)), hash_of(&h2));
}

#[cfg(all(feature = "std", feature = "macros"))]
#[test]
fn cross_carrier_edge_cases_cover_lifetimes_defaults_raw_idents_assoc_and_enums() {
    use core::marker::PhantomData;

    // 1. Default generic parameter `C = String`
    #[derive(Debug, PureView, PureEq, PureOrd)]
    #[refine(cross_carrier)]
    struct DefaultCarrier<C = String>(C);

    // 2. Raw-keyword generic parameter `r#type` (zero warnings with `#[allow(non_camel_case_types)]`)
    #[allow(non_camel_case_types)]
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(cross_carrier)]
    struct RawParam<r#type>(r#type);

    // 3. Cross-carrier outer struct containing a non-`cross_carrier` inner struct and an invariant lifetime field
    #[derive(Debug, PureView, PureEq, PureOrd)]
    struct InnerNonCross<'a>(&'a str);

    #[derive(Debug, PureView, PureEq, PureOrd)]
    #[refine(cross_carrier)]
    struct OuterWithInvariant<'a, C> {
        inner: InnerNonCross<'a>,
        inv: PhantomData<fn(&'a u8) -> &'a u8>,
        data: C,
    }

    // 4. Associated type projection field `S::Item`
    trait CarrierSpec {
        type Item;
    }
    #[derive(Debug)]
    struct OwnedSpec;
    impl CarrierSpec for OwnedSpec {
        type Item = String;
    }
    #[derive(Debug)]
    struct RefSpec;
    impl CarrierSpec for RefSpec {
        type Item = &'static str;
    }
    #[derive(Debug, PureView, PureEq, PureOrd)]
    #[refine(cross_carrier)]
    struct AssocCarrier<S: CarrierSpec>(S::Item);

    // 5. Mixed non-`opaque` and `opaque` generic parameters, concrete/all-`opaque` generic struct, and `PureEq` without `PureOrd`
    #[derive(Debug, PureView, PureEq)]
    #[refine(cross_carrier)]
    struct EqOnlyMixed<C, O> {
        val: C,
        #[refine(opaque)]
        extra: O,
    }

    #[derive(Debug, PureView, PureEq, PureOrd)]
    #[refine(cross_carrier)]
    struct AllConcreteGeneric<O> {
        id: u32,
        #[refine(opaque)]
        marker: PhantomData<O>,
    }

    // 6. Single-variant enum and uninhabited `const`-generic enum
    #[derive(Debug, PureView, PureEq, PureOrd, PureHash)]
    #[refine(cross_carrier)]
    enum SingleVariant<C> {
        Only(C),
    }

    #[allow(dead_code)]
    #[derive(Debug, PureView, PureEq, PureOrd, PureHash)]
    #[refine(cross_carrier)]
    enum VoidConst<const N: usize> {}

    assert_eq!(DefaultCarrier(String::from("ok")), DefaultCarrier("ok"));
    assert_eq!(RawParam(String::from("r")), RawParam("r"));

    let local = String::from("same");
    let o1 = OuterWithInvariant {
        inner: InnerNonCross(local.as_str()),
        inv: PhantomData,
        data: String::from("abc"),
    };
    let o2 = OuterWithInvariant {
        inner: InnerNonCross(local.as_str()),
        inv: PhantomData,
        data: "abc",
    };
    assert_eq!(o1, o2);
    assert_eq!(o1.partial_cmp(&o2), Some(core::cmp::Ordering::Equal));

    assert_eq!(
        AssocCarrier::<OwnedSpec>(String::from("x")),
        AssocCarrier::<RefSpec>("x")
    );
    let m1 = EqOnlyMixed {
        val: String::from("m"),
        extra: 1_u8,
    };
    let m2 = EqOnlyMixed {
        val: "m",
        extra: "ignored",
    };
    assert_eq!(m1, m2);
    assert_eq!(m1.extra, 1);
    assert_eq!(m2.extra, "ignored");

    let ac1 = AllConcreteGeneric::<u8> {
        id: 7,
        marker: PhantomData,
    };
    let ac2 = AllConcreteGeneric::<u64> {
        id: 7,
        marker: PhantomData,
    };
    assert_eq!(ac1, ac2);
    assert_eq!(
        SingleVariant::Only(String::from("s")),
        SingleVariant::Only("s")
    );
}

#[test]
fn facade_prelude_quantifier_witness_and_unit_trace_work() {
    use fy_refine::subset::exact::{HasTrace, TraceOf};

    fn assert_unit<P: HasTrace>()
    where
        TraceOf<P>: UnitTrace,
    {
    }

    type AllPosEven = AllElems<and_fork!(Gt0, IsEven)>;

    let err = Subset::<AllPosEven, [i32]>::try_from_ref(&[2, 4, 7, 8][..]).expect_err("7 is odd");
    assert_eq!(err.witness_index(), 2);
    assert!(matches!(
        err.into_witness().into_trace().into_branch(),
        OrBranch::Second(_)
    ));

    let hyphen =
        Subset::<AnyByte<EqByte<b'-'>>, str>::try_prove_ref("zh-Hans").expect("hyphen at 2");
    assert_eq!(hyphen.witness_index(), 2);

    assert_unit::<AllPosEven>();
}

#[test]
fn facade_prelude_transparent_cast_and_slice_isomorphisms_work() {
    type Three = and_fork!(Gt0, IsEven, Ge0);
    type DropToEven = then!(PromiseDropFirst, PromiseDropSecond);

    let arr = [
        Subset::<Three, i32>::try_from_val(4).expect("ok"),
        Subset::<Three, i32>::try_from_val(8).expect("ok"),
    ];
    let even_slice: &[Subset<IsEven, i32>] = Cast::<DropToEven>::slice(&arr);
    assert_eq!(Subset::slice_as_inner(even_slice), &[4, 8]);

    #[cfg(feature = "alloc")]
    {
        let items = vec![
            Subset::<Three, i32>::try_from_val(4).expect("ok"),
            Subset::<Three, i32>::try_from_val(8).expect("ok"),
        ];
        let even_vec: Vec<Subset<IsEven, i32>> = Cast::<DropToEven>::vec(items);
        let all_even: Subset<AllElems<IsEven>, Vec<i32>> = even_vec.into();
        assert_eq!(all_even.as_inner(), &[4, 8]);

        let boxed_str: Box<Subset<and_fork!(IsNonEmpty, LenLe<8>), str>> =
            Subset::try_from_box(Box::<str>::from("fy")).expect("ok");
        let boxed_ne: Box<Subset<IsNonEmpty, str>> = Cast::<PromiseDropSecond>::boxed(boxed_str);
        assert_eq!(boxed_ne.as_inner(), "fy");
    }
}
