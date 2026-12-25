//! Integration tests for `#[derive(PureView)]` on structs:
//! covers named structs, tuple structs, unit structs, `opaque` shielding, generics, non-`'static`
//! lifetimes, `const` generics, default generic parameters, `?Sized` DST tail fields, custom
//! `module`/`view`/`crate` attributes, keyword fields, custom `Drop`, nested `Subset` forwarding,
//! and lossless exact proof decomposition.

extern crate fy_refine_core as fy_refine;

use core::cell::Cell;

use fy_refine_core::func::branch::IfSome;
use fy_refine_core::func::cmp::{EqRefPair, Gt0, LtRefFork};
use fy_refine_core::func::index::Index;
use fy_refine_core::func::int::IsEven;
use fy_refine_core::func::len::IsNonEmpty;
use fy_refine_core::func::logic::{AndFork, True};
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::wire::single::{Always, Id, Then};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::view::HasView;
use fy_refine_core::subset::Subset;
use fy_refine_core::subset::exact::ArmBranch;
use fy_refine_macro::PureView;

/// Cross-field refinement struct with an interior-mutable cache (zero handwritten `unsafe`).
#[derive(Debug, PureView)]
pub struct Foo {
    /// Optional numeric field.
    pub a: Option<u8>,
    /// Baseline numeric field.
    pub b: u8,
    /// Interior-mutable cache (shielded from the pure observation view).
    #[refine(opaque)]
    pub dirty: Cell<bool>,
}

/// Generic struct with a non-`'static` lifetime and a `const` generic parameter.
#[derive(Debug, PureView)]
pub struct Packet<'s, A, B, const N: usize> {
    /// Borrowed header label.
    pub head: &'s str,
    /// First generic payload.
    pub first: A,
    /// Second generic payload.
    pub second: B,
    /// Fixed-size byte buffer.
    pub buf: [u8; N],
}

/// Struct with a default generic parameter and custom `module`/`view`/`crate` attributes.
#[derive(Debug, PureView)]
#[refine(crate = ::fy_refine_core, view = CustomBoxView, module = custom_box)]
pub struct WithDefault<T = u8> {
    /// Inner value.
    pub val: T,
}

/// DST transparent-view struct with a `?Sized` tail field.
#[derive(Debug, PureView)]
pub struct TaggedSlice<T: ?Sized> {
    /// Tag byte.
    pub tag: u8,
    /// Trailing slice payload.
    pub data: T,
}

/// Generic tuple struct with an `opaque` field.
#[derive(Debug, PureView)]
pub struct TupleRec<T>(pub i32, #[refine(opaque)] pub Cell<u8>, pub T);

/// Unit struct.
#[derive(Debug, PureView)]
pub struct UnitMarker;

/// Struct with raw-keyword field names and a custom `Drop`.
#[derive(Debug, PureView)]
pub struct KeywordWithDrop {
    /// Raw keyword field `type`.
    pub r#type: i32,
    /// Raw keyword field `match`.
    pub r#match: i32,
}

impl Drop for KeywordWithDrop {
    fn drop(&mut self) {}
}

#[test]
fn named_struct_cross_field_exact_proof_and_opaque_shield_work() {
    type FooRule = IfSome<foo::A, EqRefPair<Id, foo::B>, Always<True>>;

    let ok_some = Foo {
        a: Some(9),
        b: 9,
        dirty: Cell::new(false),
    };
    let ok_none = Foo {
        a: None,
        b: 3,
        dirty: Cell::new(true),
    };
    let bad = Foo {
        a: Some(4),
        b: 9,
        dirty: Cell::new(false),
    };

    let proof_some = Subset::<FooRule, Foo>::try_prove_val(ok_some).expect("a == b");
    match proof_some.into_branch() {
        ArmBranch::Hit(hit) => {
            let sub = hit.into_subset();
            // Mutating the `opaque` cache never invalidates the predicate
            sub.as_inner().dirty.set(true);
            assert_eq!(sub.as_inner().a, Some(9));
            assert_eq!(*foo::B::call(&sub), 9);
            assert_eq!(foo::A::call(&sub).as_view(), Some(&9));
        }
        ArmBranch::Rest(_) => panic!("expected Hit(Some)"),
    }

    let sub_none = Subset::<FooRule, Foo>::try_from_val(ok_none).expect("None is valid");
    assert!(foo::A::call(&sub_none).is_none());

    assert!(Subset::<FooRule, Foo>::try_from_val(bad).is_err());

    // Forwarding through `Box` / `Rc` / nested `Subset` layers
    let boxed = Box::new(Foo {
        a: Some(6),
        b: 6,
        dirty: Cell::new(false),
    });
    let sub_box = Subset::<FooRule, Box<Foo>>::try_from_val(boxed).expect("box valid");
    assert_eq!(*foo::B::call(&sub_box), 6);
    assert_eq!(format!("{:?}", sub_box.as_inner().view()), "FooView");
}

#[test]
fn generic_non_static_const_default_and_dst_structs_work() {
    type PktRule = AndFork<
        Then<packet::Head, IsNonEmpty>,
        AndFork<Then<packet::First, AndFork<Gt0, IsEven>>, Then<packet::Buf, Then<Index<0>, Gt0>>>,
    >;
    type DstRule = AndFork<Then<tagged_slice::Tag, Gt0>, Then<tagged_slice::Data, IsNonEmpty>>;

    // Non-`'static` lifetime + one generic field instantiated as `Cell<bool>` (the remaining
    // fields remain observable)
    let head_owned = String::from("hdr");
    let pkt = Packet {
        head: head_owned.as_str(),
        first: 8_i32,
        second: Cell::new(false),
        buf: [1_u8, 2, 3, 4],
    };
    let sub_pkt =
        Subset::<PktRule, Packet<'_, i32, Cell<bool>, 4>>::try_from_val(pkt).expect("packet valid");
    sub_pkt.as_inner().second.set(true);
    assert_eq!(packet::Head::call(&sub_pkt), "hdr");
    assert_eq!(*packet::First::call(&sub_pkt), 8);
    assert_eq!(*Index::<3>::call(packet::Buf::call(&sub_pkt)), 4);

    // Default generic parameter + custom view and module names
    let wd: WithDefault = WithDefault { val: 7 };
    let view: &CustomBoxView<u8> = wd.view();
    assert_eq!(*custom_box::Val::call(view), 7);
    let sub_wd = Subset::<Then<custom_box::Val, Gt0>, WithDefault>::try_from_val(wd).expect("ok");
    assert_eq!(*custom_box::Val::call(&sub_wd), 7);

    // DST `?Sized` tail-field struct
    let arr = TaggedSlice {
        tag: 5,
        data: [10_u8, 20, 30],
    };
    let dst_ref: &TaggedSlice<[u8]> = &arr;
    let sub_dst: &Subset<DstRule, TaggedSlice<[u8]>> =
        Subset::try_from_ref(dst_ref).expect("dst valid");
    assert_eq!(*tagged_slice::Tag::call(sub_dst), 5);
    assert_eq!(tagged_slice::Data::call(sub_dst).len(), 3);
}

#[test]
fn tuple_unit_keyword_and_private_local_structs_work() {
    type TupleRule = AndFork<Then<Proj<0>, Gt0>, Then<Proj<2>, IsNonEmpty>>;
    type KwRule = AndFork<
        Then<keyword_with_drop::Type, Gt0>,
        LtRefFork<keyword_with_drop::Type, keyword_with_drop::Match>,
    >;
    #[derive(PureView)]
    struct LocalPrivate {
        score: i32,
    }

    // Tuple struct wired to `Proj<0>` and `Proj<2>` (skipping `opaque` index 1)
    let rec = TupleRec(42, Cell::new(0), String::from("ok"));
    let sub = Subset::<TupleRule, TupleRec<String>>::try_from_val(rec).expect("tuple valid");
    sub.as_inner().1.set(99);
    assert_eq!(*Proj::<0>::call(&sub), 42);
    assert_eq!(Proj::<2>::call(&sub), "ok");

    // Unit struct
    let unit = UnitMarker;
    assert_eq!(format!("{:?}", unit.view()), "UnitMarkerView");

    // Keyword fields + custom `Drop` struct
    let kw = KeywordWithDrop {
        r#type: 3,
        r#match: 9,
    };
    let sub_kw = Subset::<KwRule, KeywordWithDrop>::try_from_val(kw).expect("kw valid");
    assert_eq!(*keyword_with_drop::Type::call(&sub_kw), 3);
    assert_eq!(*keyword_with_drop::Match::call(&sub_kw), 9);

    // Function-local private struct without `Debug` (verifying zero `unreachable_pub` warnings and
    // no `Debug` requirement)
    let lp = LocalPrivate { score: 11 };
    let sub_lp = Subset::<Then<local_private::Score, Gt0>, LocalPrivate>::try_from_val(lp)
        .ok()
        .expect("local valid");
    assert_eq!(*local_private::Score::call(&sub_lp), 11);
}
