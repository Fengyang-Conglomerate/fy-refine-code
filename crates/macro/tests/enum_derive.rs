//! Integration tests for `#[derive(PureView)]` on enums:
//! covers 0-variant, 1-variant, unit/empty-paren/empty-brace/single-tuple/multi-tuple/named
//! mixed enums, variant-level and field-level `#[refine(opaque)]`, non-`'static` lifetimes,
//! generics and `Infallible` uninhabited-variant exemption, arbitrary-order exhaustive matching
//! with `On` / `OnCheck` / `Wild`, `BaseHasVariant` monotonic inheritance unlocking
//! `UnwrapVariant`, by-value `VariantExtract` / `VariantInject`, `#[refine(no_by_val)]` enums
//! with custom `Drop`, and exact proof decomposition.

extern crate fy_refine_core as fy_refine;

use core::cell::Cell;
use core::cmp::Ordering;
use core::convert::Infallible;
use core::hash::{Hash, Hasher};

use fy_refine_core::func::branch::{IsVariant, MatchOnly, OnCheckOnly, RefineIf, UnwrapVariant};
use fy_refine_core::func::cmp::Gt0;
use fy_refine_core::func::int::IsEven;
use fy_refine_core::func::len::IsNonEmpty;
use fy_refine_core::func::logic::{AndFork, False, True};
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::wire::pair::UnitRight;
use fy_refine_core::func::wire::single::{Always, Then};
use fy_refine_core::pure::cmp::{PureEq, PureOrd};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::hash::PureHash;
use fy_refine_core::pure::variant::{On, OnCheck, VariantExtract, VariantInject, Wild, eval_match};
use fy_refine_core::subset::Subset;
use fy_refine_core::subset::exact::ArmBranch;
use fy_refine_macro::PureView;

#[derive(Default)]
struct FnvHasher(u64);

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(1_099_511_628_211) ^ u64::from(b);
        }
    }
}

fn hash_with_std<T: Hash>(v: &T) -> u64 {
    let mut h = FnvHasher::default();
    v.hash(&mut h);
    h.finish()
}

fn hash_with_pure<T: PureHash>(v: &T) -> u64 {
    let mut h = FnvHasher::default();
    v.pure_hash(&mut h);
    h.finish()
}

/// 0-variant uninhabited enum.
#[derive(Debug, PureView)]
pub enum Never {}

/// Single-variant enum.
#[derive(Debug, PureView)]
pub enum Single {
    /// Sole variant.
    Only(i32),
}

/// Mixed generic enum (non-`'static`, multi-field tuple, partially `opaque` named fields, and
/// multiple `opaque` variants).
#[derive(Debug, PureView)]
pub enum Event<'s, T> {
    /// Unit variant.
    Empty,
    /// Single-field tuple variant.
    Code(i32),
    /// Multi-field tuple variant.
    Pair(i32, T),
    /// Named-field variant with an `opaque` interior-mutable field.
    Move {
        /// X coordinate.
        x: i32,
        /// Borrowed label.
        label: &'s str,
        /// Shielded interior-mutable counter.
        #[refine(opaque)]
        hits: Cell<u8>,
    },
    /// First `opaque` variant holding a `Cell`.
    #[refine(opaque)]
    DirtyA(Cell<u8>),
    /// Second `opaque` variant holding a `Cell` (distinguishable from `DirtyA` via `OnCheck` /
    /// `IsVariant`).
    #[refine(opaque)]
    DirtyB(Cell<u8>),
}

/// Two-variant generic enum for testing uninhabited-variant exemption.
#[derive(Debug, PureView)]
pub enum Outcome<T, E> {
    /// Success state.
    Good(T),
    /// Error state.
    Bad(E),
}

/// Edge-case enum with empty-brace, empty-paren, and all-`opaque` named variants.
#[derive(Debug, PureView)]
pub enum EdgeVariants {
    /// Empty-brace variant.
    EmptyBrace {},
    /// Empty-paren variant.
    EmptyParen(),
    /// Named variant whose fields are all `opaque`.
    AllOpaque {
        /// Interior-mutable field.
        #[refine(opaque)]
        flag: Cell<bool>,
    },
}

/// Enum with custom `Drop`: uses `#[refine(no_by_val)]` to skip by-value extraction while keeping
/// full shared-reference forwarding and `UnwrapVariant`.
#[derive(Debug, PureView)]
#[refine(no_by_val, module = drop_enum)]
pub enum DropEnum {
    /// Positive value variant.
    Val(i32),
    /// Empty variant.
    None,
}

impl Drop for DropEnum {
    fn drop(&mut self) {}
}

#[test]
fn mixed_enum_arbitrary_order_named_payload_on_check_and_exact_proof_work() {
    // Cover all 6 variants in arbitrary order:
    // - `Move` uses the generated named-view operators `event::move_view::X` / `Label` for
    //   cross-field constraints;
    // - `DirtyA` / `DirtyB` are distinguished via `OnCheck` without reading `Cell` (`DirtyA`
    //   accepted, `DirtyB` rejected).
    type EventRule = MatchOnly<(
        On<
            event::Move,
            Then<
                Proj<0>,
                AndFork<Then<event::move_view::X, Gt0>, Then<event::move_view::Label, IsNonEmpty>>,
            >,
        >,
        OnCheck<event::DirtyA, Always<True>>,
        On<event::Code, Then<Proj<0>, AndFork<Gt0, IsEven>>>,
        OnCheck<event::DirtyB, Always<False>>,
        On<event::Pair, Then<Proj<0>, AndFork<Then<Proj<0>, Gt0>, Then<Proj<1>, IsNonEmpty>>>>,
        On<event::Empty, Always<True>>,
    )>;
    type DirtyBCheckTrue = Then<UnitRight, OnCheckOnly<event::DirtyB, Always<True>>>;
    type CodeOnlyOrFalse = MatchOnly<(On<event::Code, Then<Proj<0>, Gt0>>, Wild<Always<False>>)>;

    let owned = String::from("go");
    let mv: Event<'_, String> = Event::Move {
        x: 5,
        label: owned.as_str(),
        hits: Cell::new(0),
    };
    let proof_mv = Subset::<EventRule, Event<'_, String>>::try_prove_val(mv).expect("Move valid");
    match proof_mv.into_branch() {
        ArmBranch::Hit(hit_mv) => {
            let sub_mv = hit_mv.into_subset();
            if let Event::Move { hits, .. } = sub_mv.as_inner() {
                hits.set(7);
            }
            assert!(IsVariant::<event::Move>::call(&sub_mv));
        }
        ArmBranch::Rest(_) => panic!("expected Hit(Move)"),
    }

    // `DirtyA` passes via `OnCheck`, while `DirtyB` is rejected (with the exact failure landing on
    // `OnCheckOnly<event::DirtyB>`)
    let da: Event<'_, String> = Event::DirtyA(Cell::new(1));
    let sub_da = Subset::<EventRule, Event<'_, String>>::try_from_val(da).expect("DirtyA valid");
    if let Event::DirtyA(c) = sub_da.as_inner() {
        c.set(99);
    }
    assert!(IsVariant::<event::DirtyA>::call(&sub_da));
    assert!(!IsVariant::<event::DirtyB>::call(&sub_da));

    let db: Event<'_, String> = Event::DirtyB(Cell::new(2));
    let err_db =
        Subset::<EventRule, Event<'_, String>>::try_from_val(db).expect_err("DirtyB rejected");
    match err_db.into_branch() {
        ArmBranch::Rest(r1) => match r1.into_branch() {
            ArmBranch::Rest(r2) => match r2.into_branch() {
                ArmBranch::Rest(r3) => match r3.into_branch() {
                    ArmBranch::Hit(hit_db) => {
                        let s: Subset<DirtyBCheckTrue, Event<'_, String>> = hit_db.into_subset();
                        assert!(IsVariant::<event::DirtyB>::call(&s));
                    }
                    ArmBranch::Rest(_) => panic!("expected Hit(DirtyB)"),
                },
                ArmBranch::Hit(_) => panic!("expected Rest"),
            },
            ArmBranch::Hit(_) => panic!("expected Rest"),
        },
        ArmBranch::Hit(_) => panic!("expected Rest"),
    }

    // Multi-field tuple variant `Pair` forwarding through `Box`
    let pair_box = Box::new(Event::Pair(12, String::from("ok")));
    let sub_pair =
        Subset::<EventRule, Box<Event<'static, String>>>::try_from_val(pair_box).expect("ok");
    assert!(IsVariant::<event::Pair>::call(&sub_pair));

    // Wildcard fallback
    assert!(
        Subset::<CodeOnlyOrFalse, Event<'static, Cell<u8>>>::try_from_val(Event::Code(3)).is_ok()
    );
    assert!(
        Subset::<CodeOnlyOrFalse, Event<'static, Cell<u8>>>::try_from_val(Event::Pair(
            3,
            Cell::new(0)
        ))
        .is_err()
    );
}

#[test]
fn enum_base_has_variant_unwrap_and_by_val_inject_extract_work() {
    #[derive(Debug, PureView)]
    enum PlainNamed {
        Point { x: i32, y: i32 },
        Empty,
    }
    #[derive(Debug, PureView)]
    enum AllOpaqueNoCollide {
        Foo {
            #[refine(opaque)]
            a: Cell<u8>,
        },
        FooView,
    }
    type CodeGt0OrFalse =
        RefineIf<IsVariant<event::Code>, Then<UnwrapVariant<event::Code>, Gt0>, Always<False>>;
    struct DoubleI32;
    // SAFETY: Pure saturating integer doubling.
    unsafe impl PureFunc<(i32, ())> for DoubleI32 {
        type Output = i32;
        fn call((x, ()): (i32, ())) -> i32 {
            x.saturating_mul(2)
        }
    }

    // `BaseHasVariant` monotonic inheritance automatically unlocks `UnwrapVariant<event::Code>`
    // and `UnwrapVariant<event::Move>` (including through nested `Subset` layers)
    let sub_code: Subset<IsVariant<event::Code>, Event<'static, u8>> =
        Subset::try_from_val(Event::Code(42)).expect("is Code");
    assert_eq!(*UnwrapVariant::<event::Code>::call(&sub_code), 42);

    // Wrapping another `Subset<Always<True>, ...>` layer inherits `HasVariant` monotonically
    let nested_code: Subset<Always<True>, Subset<IsVariant<event::Code>, Event<'static, u8>>> =
        Subset::try_from_val(sub_code).expect("nested");
    assert_eq!(*UnwrapVariant::<event::Code>::call(&nested_code), 42);

    // Works with `RefineIf` dependent refinement control flow with zero handwritten `unsafe`
    assert!(Subset::<CodeGt0OrFalse, Event<'static, u8>>::try_from_val(Event::Code(7)).is_ok());
    assert!(Subset::<CodeGt0OrFalse, Event<'static, u8>>::try_from_val(Event::Code(-1)).is_err());

    // `UnwrapVariant` on a named-field variant returns `MoveView<'a, i32, str>` (supporting both
    // by-value and by-reference forwarding)
    let sub_mv: Subset<IsVariant<event::Move>, Event<'static, u8>> =
        Subset::try_from_val(Event::Move {
            x: 19,
            label: "hi",
            hits: Cell::new(0),
        })
        .expect("is Move");
    let mv_view: event::MoveView<'_, i32, str> = UnwrapVariant::<event::Move>::call(&sub_mv);
    assert_eq!(*event::move_view::X::call(&mv_view), 19);
    assert_eq!(event::move_view::Label::call(&mv_view), "hi");
    assert_eq!(*event::move_view::X::call(mv_view), 19);
    assert_eq!(event::move_view::Label::call(mv_view), "hi");

    // By-value `VariantInject` (`Event::Move` has a field-level `opaque` field, so by-value
    // construction is allowed while by-value `VariantExtract` is disabled to preserve strong
    // `PureEq` equivalence)
    let constructed: Event<'static, u8> = VariantInject::<event::Move>::inject(event::MoveFields {
        x: 77,
        label: "hello",
        hits: Cell::new(3),
    });
    assert!(matches!(
        constructed,
        Event::Move {
            x: 77,
            label: "hello",
            ..
        }
    ));

    // Variants without `opaque` fields support by-value `VariantExtract`
    let extracted_code =
        VariantExtract::<event::Code>::extract(Event::<u8>::Code(77)).expect("extract Code");
    assert_eq!(extracted_code, 77);

    // Independent check: named variants without `opaque` fields support both by-value
    // `VariantInject` and `VariantExtract`
    let pt: PlainNamed =
        VariantInject::<plain_named::Point>::inject(plain_named::PointFields { x: 3, y: 4 });
    let pt_fields = VariantExtract::<plain_named::Point>::extract(pt).expect("extract Point");
    assert_eq!((pt_fields.x, pt_fields.y), (3, 4));
    assert!(IsVariant::<plain_named::Empty>::call(&PlainNamed::Empty));

    // All-`opaque` named variants omit `<Variant>View`, avoiding spurious name collisions with a
    // sibling `FooView` variant
    let foo = AllOpaqueNoCollide::Foo { a: Cell::new(0) };
    assert!(matches!(foo, AllOpaqueNoCollide::Foo { a } if a.get() == 0));
    assert!(IsVariant::<all_opaque_no_collide::FooView>::call(
        &AllOpaqueNoCollide::FooView
    ));

    // By-value `eval_match` (single-variant `Single` enum)
    let doubled = eval_match::<(On<single::Only, DoubleI32>,), _, _>(Single::Only(21), ());
    assert_eq!(doubled, 42);
}

#[test]
fn named_payload_view_and_fields_support_pure_eq_ord_hash() {
    #[derive(Debug, PureView)]
    enum PlainNamed {
        Point { x: i32, y: i32 },
    }

    let sub_mv: Subset<IsVariant<event::Move>, Event<'static, u8>> =
        Subset::try_from_val(Event::Move {
            x: 19,
            label: "hi",
            hits: Cell::new(0),
        })
        .expect("is Move");
    let mv_view = UnwrapVariant::<event::Move>::call(&sub_mv);
    {
        let local_label = String::from("hi");
        let sub_mv_local: Subset<IsVariant<event::Move>, Event<'_, u8>> =
            Subset::try_from_val(Event::Move {
                x: 19,
                label: local_label.as_str(),
                hits: Cell::new(99),
            })
            .expect("is local Move");
        let mv_view_local = UnwrapVariant::<event::Move>::call(&sub_mv_local);
        assert_eq!(mv_view, mv_view_local);
        assert!(mv_view.pure_eq(&mv_view_local));
        assert_eq!(mv_view.pure_cmp(&mv_view_local), Ordering::Equal);
    }

    let sub_mv2: Subset<IsVariant<event::Move>, Event<'static, u8>> =
        Subset::try_from_val(Event::Move {
            x: 20,
            label: "aa",
            hits: Cell::new(0),
        })
        .expect("is Move2");
    let mv_view2 = UnwrapVariant::<event::Move>::call(&sub_mv2);
    assert_ne!(mv_view, mv_view2);
    assert!(!mv_view.pure_eq(&mv_view2));
    assert!(mv_view < mv_view2);
    assert_eq!(mv_view.pure_cmp(&mv_view2), Ordering::Less);
    assert_eq!(
        hash_with_std(&mv_view),
        hash_with_pure(&mv_view),
        "MoveView std Hash and PureHash must match byte-for-byte"
    );
    assert_ne!(hash_with_pure(&mv_view), hash_with_pure(&mv_view2));

    let pt: PlainNamed =
        VariantInject::<plain_named::Point>::inject(plain_named::PointFields { x: 3, y: 4 });
    let pt_fields = VariantExtract::<plain_named::Point>::extract(pt).expect("extract Point");
    let pt_fields_b = plain_named::PointFields { x: 3, y: 5 };
    assert!(pt_fields.pure_eq(&plain_named::PointFields { x: 3, y: 4 }));
    assert!(!pt_fields.pure_eq(&pt_fields_b));
    assert_eq!(pt_fields.pure_cmp(&pt_fields_b), Ordering::Less);
    assert_eq!(hash_with_std(&pt_fields), hash_with_pure(&pt_fields));
    assert_ne!(hash_with_pure(&pt_fields), hash_with_pure(&pt_fields_b));
}

#[test]
fn uninhabited_exemption_edge_variants_and_no_by_val_drop_enum_work() {
    type OnlyGoodGt0 = MatchOnly<(On<outcome::Good, Then<Proj<0>, Gt0>>,)>;
    type EdgeRule = MatchOnly<(
        On<edge_variants::EmptyBrace, Always<True>>,
        On<edge_variants::EmptyParen, Always<True>>,
        On<edge_variants::AllOpaque, Always<False>>,
    )>;
    type DropRule =
        RefineIf<IsVariant<drop_enum::Val>, Then<UnwrapVariant<drop_enum::Val>, Gt0>, Always<True>>;
    #[derive(PureView)]
    enum LocalFlag {
        On,
        Off,
    }
    type LocalRule = MatchOnly<(
        On<local_flag::On, Always<True>>,
        On<local_flag::Off, Always<False>>,
    )>;

    // `Outcome<i32, Infallible>` omits `outcome::Bad` and still satisfies compile-time
    // exhaustiveness
    let ok = Subset::<OnlyGoodGt0, Outcome<i32, Infallible>>::try_prove_val(Outcome::Good(9))
        .expect("good > 0");
    let exact_sub: Subset<OnlyGoodGt0, Outcome<i32, Infallible>> = ok.into_subset();
    assert!(IsVariant::<outcome::Good>::call(&exact_sub));

    // Empty-brace, empty-paren, and all-`opaque` named variants
    assert!(Subset::<EdgeRule, EdgeVariants>::try_from_val(EdgeVariants::EmptyBrace {}).is_ok());
    assert!(Subset::<EdgeRule, EdgeVariants>::try_from_val(EdgeVariants::EmptyParen()).is_ok());
    assert!(
        Subset::<EdgeRule, EdgeVariants>::try_from_val(EdgeVariants::AllOpaque {
            flag: Cell::new(true)
        })
        .is_err()
    );

    // Custom `Drop` + `#[refine(no_by_val)]` enum: shared-reference forwarding and `UnwrapVariant`
    // both work
    let dv = Subset::<DropRule, DropEnum>::try_from_val(DropEnum::Val(5)).expect("ok");
    let dn = Subset::<DropRule, DropEnum>::try_from_val(DropEnum::None).expect("ok");
    assert!(IsVariant::<drop_enum::Val>::call(&dv));
    assert!(IsVariant::<drop_enum::None>::call(&dn));

    // Function-local private enum (verifying zero `unreachable_pub` warnings)
    assert!(Subset::<LocalRule, LocalFlag>::try_from_val(LocalFlag::On).is_ok());
    assert!(Subset::<LocalRule, LocalFlag>::try_from_val(LocalFlag::Off).is_err());

    // Type-level bound check for 0-variant uninhabited enum
    assert_never_has_variants::<Never>();
}

fn assert_never_has_variants<T: fy_refine_core::pure::variant::HasVariants>() {}

#[deny(warnings)]
mod uninhabited_deny_warnings {
    use core::convert::Infallible;

    use fy_refine_core::func::branch::IsVariant;
    use fy_refine_core::pure::cmp::{PureEq, PureOrd};
    use fy_refine_core::pure::func::PureFunc;
    use fy_refine_core::pure::hash::PureHash;
    use fy_refine_core::pure::ty::{PureClone, PureDrop};
    use fy_refine_core::pure::view::HasView;
    use fy_refine_macro::{PureClone, PureDrop, PureEq, PureHash, PureOrd, PureView};

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    enum MixedUninhabited {
        Alive(u8),
        DeadSingle(Infallible),
        DeadMulti(Infallible, u8),
        DeadNamed { x: Infallible, y: u8 },
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct UninhabitedStruct {
        x: Infallible,
        y: u8,
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    enum UnderscoreVariant {
        Self_ { a: u8 },
    }

    #[allow(non_camel_case_types)]
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct Foo__Bar {
        x: u8,
    }

    fn assert_all_pure<T: HasView + PureDrop + PureClone + PureEq + PureOrd + PureHash>() {}

    #[test]
    fn uninhabited_variants_and_struct_compile_clean_under_deny_warnings() {
        assert_all_pure::<MixedUninhabited>();
        assert_all_pure::<UninhabitedStruct>();
        assert_all_pure::<UnderscoreVariant>();
        assert_all_pure::<Foo__Bar>();

        let v = MixedUninhabited::Alive(7);
        assert!(IsVariant::<mixed_uninhabited::Alive>::call(&v));
        assert_eq!(v.clone(), MixedUninhabited::Alive(7));

        let uv = UnderscoreVariant::Self_ { a: 42 };
        let sub_uv =
            fy_refine_core::subset::Subset::<IsVariant<underscore_variant::Self_>, _>::try_from_val(
                uv,
            )
            .expect("is Self_");
        let uv_view =
            fy_refine_core::func::branch::UnwrapVariant::<underscore_variant::Self_>::call(&sub_uv);
        // Verify second-level projection preserves the original payload view lifetime (the
        // returned `&u8` outlives the temporary `&uv_view` borrow)
        let long_ref: &u8 = {
            let short_borrow: &underscore_variant::Self_View<'_, u8> = &uv_view;
            underscore_variant::self_view::A::call(short_borrow)
        };
        assert_eq!(*long_ref, 42);

        let fb = Foo__Bar { x: 9 };
        assert_eq!(*foo__bar::X::call(&fb), 9);
    }
}
