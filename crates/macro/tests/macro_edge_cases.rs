//! Regression tests for procedural macro edge cases and complex Rust syntax:
//! covers trailing commas in generics, `_0`/`_1st` field names, concrete DST tail-field structs,
//! recursive `Self` fields, `where Self: ...`, relative `#[refine(crate = alias)]` paths, private
//! field visibility isolation, conditional `const` generic bounds, `PureDrop`/`PureClone` on
//! `<Variant>Fields`, `#[deprecated]` suppression, and enums with explicit discriminants.

extern crate fy_refine_core as fy_refine;

use core::cell::Cell;

use fy_refine_core::func::branch::MatchOnly;
use fy_refine_core::func::cmp::Gt0;
use fy_refine_core::func::len::IsNonEmpty;
use fy_refine_core::func::logic::True;
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::wire::single::{Always, Then};
use fy_refine_core::pure::cmp::{PureEq, PureOrd};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::ty::{HasBase, PureClone, PureDrop};
use fy_refine_core::pure::variant::On;
use fy_refine_core::pure::view::HasView;
use fy_refine_core::subset::Subset;
use fy_refine_macro::{PureClone, PureDrop, PureEq, PureHash, PureOrd, PureView};

#[test]
fn trailing_comma_generics_and_underscore_digit_fields_work() {
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    struct TrailingStruct<T> {
        _0: T,
        _1st: u8,
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    enum TrailingEnum<T> {
        Item { _0: T },
        Empty,
    }

    type Rule = MatchOnly<(
        On<trailing_enum::Item, Then<Proj<0>, Then<trailing_enum::item_view::Field0, Gt0>>>,
        On<trailing_enum::Empty, Always<True>>,
    )>;

    let s = TrailingStruct { _0: 9_i32, _1st: 3 };
    assert_eq!(*trailing_struct::Field0::call(&s), 9);
    assert_eq!(*trailing_struct::Field1st::call(&s), 3);

    let e = TrailingEnum::Item { _0: 7_i32 };
    assert!(Subset::<Rule, TrailingEnum<i32>>::try_from_val(e).is_ok());
}

#[test]
fn concrete_dst_structs_work_with_pure_view_and_pure_traits() {
    #[derive(PureView, PureDrop, PureEq, PureOrd, PureHash)]
    #[repr(C)]
    struct Packet {
        tag: u8,
        body: [u8],
    }

    #[derive(PureView, PureDrop, PureEq, PureOrd, PureHash)]
    #[repr(transparent)]
    struct MyStr(str);

    trait StrHelper {
        fn to_owned_check(&self) -> &str;
    }
    impl StrHelper for MyStrView {
        fn to_owned_check(&self) -> &str {
            Proj::<0>::call(self)
        }
    }

    // Confirm field projections and `PureEq` compile for concrete DST struct `Packet`
    fn check_packet(p: &Packet) -> (u8, usize) {
        (*packet::Tag::call(p), packet::Body::call(p).len())
    }

    let raw_bytes: &[u8] = b"hello";
    // SAFETY: `MyStr` is a `#[repr(transparent)]` wrapper around `str`.
    let my_str: &MyStr = unsafe { &*(core::ptr::from_ref("hello") as *const MyStr) };
    assert_eq!(Proj::<0>::call(my_str), "hello");
    assert_eq!(my_str.view().as_base().view().to_owned_check(), "hello");
    assert_eq!(raw_bytes.len(), 5);
    let _ = check_packet as fn(&Packet) -> (u8, usize);
}

#[test]
fn recursive_self_fields_and_where_self_clause_work() {
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    struct Node {
        val: i32,
        next: Option<Box<Self>>,
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    enum Expr {
        Lit(i32),
        Neg(Box<Self>),
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq)]
    struct BoundedSelf(u8)
    where
        Self: Send;

    let tree = Node {
        val: 1,
        next: Some(Box::new(Node { val: 2, next: None })),
    };
    assert_eq!(*node::Val::call(&tree), 1);
    assert!(node::Next::call(&tree).is_some());
    assert!(tree.pure_eq(&tree.clone()));

    let expr = Expr::Neg(Box::new(Expr::Lit(5)));
    assert!(expr.pure_eq(&expr.clone()));

    let bs = BoundedSelf(4);
    assert_eq!(*Proj::<0>::call(&bs), 4);
}

#[allow(unreachable_pub)]
mod rel_scope {
    use fy_refine_core as my_refine;
    use fy_refine_macro::{PureClone, PureDrop, PureEq, PureView};

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq)]
    #[refine(crate = my_refine)]
    pub struct RelStruct {
        pub x: u8,
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq)]
    #[refine(crate = my_refine)]
    pub enum RelEnum {
        Named { a: i32, b: u8 },
        Unit,
    }
}

#[test]
fn relative_crate_alias_and_named_variant_fields_pure_drop_clone_work() {
    // `<Variant>Fields` automatically implements `PureDrop` and `PureClone`, enabling by-value
    // `Match` to drop payloads directly
    fn assert_fields_pure<T: PureDrop + PureClone>() {}
    type ByValMatch = MatchOnly<(
        On<rel_scope::rel_enum::Named, Always<True>>,
        On<rel_scope::rel_enum::Unit, Always<True>>,
    )>;

    let rs = rel_scope::RelStruct { x: 11 };
    assert_eq!(*rel_scope::rel_struct::X::call(&rs), 11);
    assert_fields_pure::<rel_scope::rel_enum::NamedFields<i32, u8>>();
    assert!(ByValMatch::call(rel_scope::RelEnum::Named { a: 1, b: 2 }));
    assert!(ByValMatch::call(rel_scope::RelEnum::Unit));
}

#[allow(unreachable_pub)]
mod api {
    use fy_refine_core::pure::func::PureFunc;
    use fy_refine_macro::PureView;

    #[derive(PureView)]
    struct PrivInner(u8);

    #[derive(PureView)]
    pub struct PublicApi {
        pub id: u32,
        secret: PrivInner,
    }

    #[derive(PureView)]
    pub struct PublicTuple(pub u32, u8);

    pub fn read_secret_inside(a: &PublicApi) -> u8 {
        *fy_refine_core::func::proj::Proj::<0>::call(public_api::Secret::call(a))
    }

    pub fn read_tuple_priv(t: &PublicTuple) -> u8 {
        t.1
    }

    pub fn make_api() -> PublicApi {
        PublicApi {
            id: 7,
            secret: PrivInner(42),
        }
    }

    pub fn make_tuple() -> PublicTuple {
        PublicTuple(99, 1)
    }
}

#[test]
fn private_field_visibility_and_const_generic_bounds_and_deprecated_work() {
    // Conditional `const` generic bound: only `N = 4` implements `PureDrop`
    struct OnlyFour<const N: usize>;
    // SAFETY: Zero-sized type with no drop side effects.
    unsafe impl PureDrop for OnlyFour<4> {}

    #[derive(PureDrop)]
    struct ConstWrap<const N: usize>(OnlyFour<N>);

    fn require_pure_drop<T: PureDrop>() {}

    // Deriving on `#[deprecated]` types produces no warnings
    #[deprecated(since = "0.1.0", note = "legacy test type")]
    #[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    struct Legacy {
        x: u8,
        #[refine(opaque)]
        c: Cell<u8>,
    }

    // Enums with non-monotonic explicit discriminants sort by declaration order, with `PureOrd`
    // strictly matching `Ord`
    #[repr(u8)]
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    enum Priority {
        First = 10,
        Second = 1,
    }

    // Custom `view` name paired with `PureEq`/`PureOrd`/`PureHash` + `IsNonEmpty`
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(view = CustomTagView, module = custom_tag_ops)]
    struct CustomTag {
        name: String,
    }

    let a = api::make_api();
    assert_eq!(*api::public_api::Id::call(&a), 7);
    assert_eq!(api::read_secret_inside(&a), 42);

    let tup = api::make_tuple();
    assert_eq!(*Proj::<0>::call(&tup), 99);
    assert_eq!(api::read_tuple_priv(&tup), 1);

    require_pure_drop::<ConstWrap<4>>();

    #[allow(deprecated)]
    let leg_ok = {
        let leg = Legacy {
            x: 3,
            c: Cell::new(0),
        };
        Subset::<Then<legacy::X, Gt0>, Legacy>::try_from_val(leg).is_ok()
    };
    assert!(leg_ok);

    assert!(Priority::First < Priority::Second);
    assert!(Priority::First.pure_lt(&Priority::Second));
    // `PureHash` and std `Hash` match byte-for-byte on enums with explicit discriminants
    {
        use core::hash::{Hash, Hasher};
        use fy_refine_core::pure::hash::PureHash;
        use std::hash::DefaultHasher;

        let mut h_std = DefaultHasher::new();
        let mut h_pure = DefaultHasher::new();
        Priority::First.hash(&mut h_std);
        Priority::First.pure_hash(&mut h_pure);
        assert_eq!(h_std.finish(), h_pure.finish());
    }

    let tag =
        Subset::<Then<custom_tag_ops::Name, IsNonEmpty>, CustomTag>::try_from_val(CustomTag {
            name: String::from("ok"),
        })
        .expect("non-empty");
    assert_eq!(custom_tag_ops::Name::call(&tag), "ok");
}

#[test]
fn self_where_assoc_const_and_binary_not_variant_work() {
    use fy_refine_core::func::branch::{AndThen, NotVariant, UnwrapVariant};
    use fy_refine_core::pure::cmp::PureEq;

    trait LocalOnly {}
    trait HasInner {
        type Inner;
    }

    // 1. Non-auto trait `where Self: LocalOnly` + `<Self as HasInner>::Inner` + `[u8; Self::LEN]`
    //    associated const + unprefixed external crate path (no leading `::`)
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct SelfWhereNamed
    where
        Self: LocalOnly,
    {
        x: u8,
    }
    impl LocalOnly for SelfWhereNamed {}

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    enum SelfWhereEnum
    where
        Self: LocalOnly,
    {
        Left(u8),
        Right(u16),
    }
    impl LocalOnly for SelfWhereEnum {}

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct AssocField(<Self as HasInner>::Inner)
    where
        Self: HasInner;
    impl HasInner for AssocField {
        type Inner = u32;
    }

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct ConstSelfBuf {
        buf: [u8; Self::LEN],
    }
    impl ConstSelfBuf {
        const LEN: usize = 3;
    }

    type NotRightThenPos = AndThen<
        NotVariant<self_where_enum::Right>,
        Then<UnwrapVariant<self_where_enum::Left>, Gt0>,
    >;

    assert_eq!(*self_where_named::X::call(&SelfWhereNamed { x: 5 }), 5);
    assert!(SelfWhereNamed { x: 5 }.pure_eq(&SelfWhereNamed { x: 5 }));

    // Two-variant derived enum monotonically unlocks `UnwrapVariant<Left>` via `NotVariant<Right>`
    let sub_left = Subset::<NotRightThenPos, SelfWhereEnum>::try_from_val(SelfWhereEnum::Left(9))
        .expect("Left(9)");
    let not_right: Subset<NotVariant<self_where_enum::Right>, SelfWhereEnum> =
        sub_left.promise_into_drop_second();
    assert_eq!(*UnwrapVariant::<self_where_enum::Left>::call(&not_right), 9);
    assert!(
        Subset::<NotRightThenPos, SelfWhereEnum>::try_from_val(SelfWhereEnum::Right(1)).is_err()
    );

    let af = AssocField(42);
    assert_eq!(*Proj::<0>::call(&af), 42);
    let cb = ConstSelfBuf { buf: [1, 2, 3] };
    assert_eq!(const_self_buf::Buf::call(&cb).len(), 3);
}

#[test]
fn raw_generic_macro_local_alias_and_restricted_vis_work() {
    use fy_refine_core as local_ref;
    use fy_refine_core::func::branch::UnwrapVariant;
    use fy_refine_core::pure::ty::PureDrop;

    macro_rules! id_ty {
        ($t:ty) => {
            $t
        };
    }

    // 1. Raw generic identifier `r#T` vs `T` + macro-wrapped type `id_ty!(T)` + const block
    //    `OnlyFour<{ N }>`
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = local_ref)]
    struct RawGen<r#T>(T);

    #[derive(PureDrop)]
    #[refine(crate = local_ref)]
    struct MacroGen<T>(id_ty!(T));

    struct OnlyFour<const N: usize>;
    // SAFETY: Zero-sized type with no drop side effects.
    unsafe impl PureDrop for OnlyFour<4> {}
    #[derive(PureDrop)]
    #[refine(crate = local_ref)]
    struct ConstBlockWrap<const N: usize>(OnlyFour<{ N }>);

    // 2. Function-local alias `#[refine(crate = local_ref)]` on named structs, enums (named
    //    variants, raw variant name `r#type`, `#[non_exhaustive]`), and `#[repr(C, align(4))]`
    #[repr(C, align(4))]
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = local_ref)]
    struct LocalNamed {
        val: i32,
    }

    #[non_exhaustive]
    #[allow(non_camel_case_types)]
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = local_ref)]
    enum LocalEnum {
        r#type { n: i32 },
        Other(i32),
    }

    // 3. Lowercase type name expands cleanly with explicit `#[refine(module = ...)]`
    #[allow(non_camel_case_types)]
    #[derive(Debug, PureView, PureEq)]
    #[refine(crate = local_ref, module = sock_ops)]
    struct sockaddr_in {
        port: u16,
    }

    // 4. Restricted visibility intersection (`pub(crate)` and `pub(super)`)
    mod vis_outer {
        pub(super) mod vis_inner {
            use fy_refine_macro::PureView;

            #[derive(PureView)]
            #[refine(crate = fy_refine_core)]
            pub(super) struct NarrowContainer {
                pub(crate) wider_field: u8,
                pub(super) same_field: u8,
            }

            #[derive(PureView)]
            #[refine(crate = fy_refine_core)]
            pub(super) struct NarrowTuple(pub(crate) u8, pub(super) u16);

            pub(super) fn check_inside() {
                use fy_refine_core::func::proj::Proj;
                use fy_refine_core::pure::func::PureFunc;

                let s = NarrowContainer {
                    wider_field: 1,
                    same_field: 2,
                };
                assert_eq!(*narrow_container::WiderField::call(&s), 1);
                assert_eq!(*narrow_container::SameField::call(&s), 2);
                let t = NarrowTuple(3, 4);
                assert_eq!(*Proj::<0>::call(&t), 3);
                assert_eq!(*Proj::<1>::call(&t), 4);
            }
        }

        pub(super) fn run() {
            vis_inner::check_inside();
        }
    }

    fn require_pure_drop<T: PureDrop>() {}

    let rg = RawGen(11_u8);
    assert_eq!(*Proj::<0>::call(&rg), 11);
    require_pure_drop::<MacroGen<u8>>();
    require_pure_drop::<ConstBlockWrap<4>>();

    let ln = LocalNamed { val: 7 };
    assert_eq!(*local_named::Val::call(&ln), 7);
    let le = LocalEnum::r#type { n: 12 };
    let sub_t = Subset::<
        fy_refine_core::func::branch::IsVariant<local_enum::r#type>,
        LocalEnum,
    >::try_from_val(le)
    .expect("is r#type");
    let view_t = UnwrapVariant::<local_enum::r#type>::call(&sub_t);
    assert_eq!(*local_enum::type_view::N::call(&view_t), 12);

    let sa = sockaddr_in { port: 8080 };
    assert_eq!(*sock_ops::Port::call(&sa), 8080);

    vis_outer::run();
}

#[test]
fn generic_enum_with_lifetime_const_and_multi_tuple_variant_derives_all_pure_traits() {
    use core::cmp::Ordering;
    use core::hash::{Hash, Hasher};
    use fy_refine_core::func::branch::MatchOnly;
    use fy_refine_core::func::len::IsNonEmpty;
    use fy_refine_core::func::logic::{AndFork, True};
    use fy_refine_core::pure::cmp::{PureEq, PureOrd};
    use fy_refine_core::pure::hash::PureHash;
    use fy_refine_core::pure::variant::On;
    use std::hash::DefaultHasher;

    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    enum GenericFrame<'a, T, const N: usize> {
        Empty,
        Multi(&'a str, [T; N], u16),
    }

    type ValidFrame = MatchOnly<(
        On<generic_frame::Empty, fy_refine_core::func::wire::single::Always<True>>,
        On<
            generic_frame::Multi,
            Then<Proj<0>, AndFork<Then<Proj<0>, IsNonEmpty>, Then<Proj<2>, Gt0>>>,
        >,
    )>;

    let f1: GenericFrame<'_, u8, 2> = GenericFrame::Multi("hdr", [1, 2], 42);
    let f2: GenericFrame<'_, u8, 2> = GenericFrame::Multi("hdr", [1, 3], 42);
    let f_empty: GenericFrame<'_, u8, 2> = GenericFrame::Empty;

    let sub1 = Subset::<ValidFrame, _>::try_from_val(f1.clone()).expect("valid frame");
    assert_eq!(sub1, f1);
    assert!(f_empty.pure_lt(&f1));
    assert_eq!(f1.pure_cmp(&f2), Ordering::Less);
    assert!(f1.pure_eq(&f1));

    let mut h_std = DefaultHasher::new();
    let mut h_pure = DefaultHasher::new();
    f1.hash(&mut h_std);
    f1.pure_hash(&mut h_pure);
    assert_eq!(h_std.finish(), h_pure.finish());
}

#[test]
fn self_replacement_and_verbatim_const_work() {
    use core::fmt::Debug;
    use fy_refine_core::pure::cmp::{PureEq, PureOrd};
    use fy_refine_core::pure::hash::PureHash;
    use fy_refine_core::pure::ty::{PureClone, PureDrop};
    use fy_refine_core::pure::view::HasView;

    // Cyclic bound `where Self: CyclicTrait<<Self as CyclicTrait<u8>>::Other>` expands cleanly
    // without stack overflow
    trait CyclicTrait<X> {
        type Other;
    }
    #[derive(PureView)]
    #[refine(crate = fy_refine_core)]
    struct CyclicWrap
    where
        Self: CyclicTrait<<Self as CyclicTrait<u8>>::Other>,
    {
        pub val: <Self as CyclicTrait<u8>>::Other,
    }
    impl CyclicTrait<u8> for CyclicWrap {
        type Other = u8;
    }

    // Standard bound (`Debug`), associated-type equality binding (`Extra = u8`), and trait
    // associated const (`Self::LEN`) together
    trait HasItemAndLen {
        type Item;
        type Extra;
        const LEN: usize;
    }
    #[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct QualifiedSelf
    where
        Self: Debug + HasItemAndLen<Extra = u8>,
        <Self as HasItemAndLen>::Item: Copy,
    {
        pub item: <Self as HasItemAndLen>::Item,
        pub bytes: [u8; Self::LEN],
    }
    impl Debug for QualifiedSelf {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str("QualifiedSelf")
        }
    }
    impl HasItemAndLen for QualifiedSelf {
        type Item = u16;
        type Extra = u8;
        const LEN: usize = 3;
    }

    // Trait argument containing bare `Self` (`where Self: SelfArgTrait<Self>` + associated const
    // `Self::N`)
    trait SelfArgTrait<S> {
        type Out;
        const N: usize;
    }
    #[derive(PureView)]
    #[refine(crate = fy_refine_core)]
    struct SelfArgBox
    where
        Self: SelfArgTrait<Self>,
        <Self as SelfArgTrait<Self>>::Out: Copy,
    {
        pub out: <Self as SelfArgTrait<Self>>::Out,
        pub data: [u8; Self::N],
    }
    impl SelfArgTrait<Self> for SelfArgBox {
        type Out = u32;
        const N: usize = 2;
    }

    // `len_for::<Self>()` inside an `Expr::Verbatim` const generic block expands to
    // `len_for::<ConstBlockSelf>()`
    #[allow(clippy::extra_unused_type_parameters)]
    const fn len_for<T: ?Sized>() -> usize {
        2
    }
    #[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct ConstLenTag<const N: usize> {
        pub arr: [u8; N],
    }
    #[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct ConstBlockSelf {
        pub buf: ConstLenTag<{ len_for::<Self>() }>,
    }

    fn assert_all_pure<T: HasView + PureDrop + PureClone + PureEq + PureOrd + PureHash>() {}

    let cw = CyclicWrap { val: 7 };
    assert_eq!(*cyclic_wrap::Val::call(&cw), 7);

    let qs = QualifiedSelf {
        item: 99,
        bytes: [1, 2, 3],
    };
    assert_eq!(*qualified_self::Item::call(&qs), 99);
    assert_all_pure::<QualifiedSelf>();

    let sab = SelfArgBox {
        out: 123,
        data: [1, 2],
    };
    assert_eq!(*self_arg_box::Out::call(&sab), 123);
    assert_eq!(self_arg_box::Data::call(&sab).len(), 2);

    let cbs = ConstBlockSelf {
        buf: ConstLenTag { arr: [4, 5] },
    };
    assert_eq!(
        const_len_tag::Arr::call(const_block_self::Buf::call(&cbs)).len(),
        2
    );
    assert_all_pure::<ConstBlockSelf>();
}

#[test]
fn inline_self_bounds_and_colliding_generics_work() {
    use fy_refine_core::pure::cmp::{PureEq, PureOrd};
    use fy_refine_core::pure::hash::PureHash;
    use fy_refine_core::pure::ty::{PureClone, PureDrop};
    use fy_refine_core::pure::view::HasView;

    // Inline generic bound containing `Self` (all 6 derive macros working together)
    trait Marker<S> {}
    #[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct InlineSelfBound<T: Marker<Self>> {
        pub val: T,
        pub tag: u8,
    }
    impl Marker<InlineSelfBound<u8>> for u8 {}

    // User-declared generic parameters colliding with internal macro names (`'__fy_a`,
    // `__FyL`/`__FyR`/`__FyC`/`__FyH`/`__FyV`/`__FyP`/`__FyInner`)
    #[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct CollidingStruct<'__fy_a, __FyL, __FyR, __FyC, __FyH> {
        pub s: &'__fy_a str,
        pub a: __FyL,
        pub b: __FyR,
        pub c: __FyC,
        pub d: __FyH,
    }
    #[derive(PureView)]
    #[refine(crate = fy_refine_core)]
    enum CollidingEnum<'__fy_a, __FyV, __FyP, __FyInner> {
        A(&'__fy_a str, __FyV),
        B(__FyP, __FyInner),
    }

    fn assert_all_pure<T: HasView + PureDrop + PureClone + PureEq + PureOrd + PureHash>() {}

    let isb = InlineSelfBound { val: 8_u8, tag: 1 };
    assert_eq!(*inline_self_bound::Val::call(&isb), 8);
    assert_all_pure::<InlineSelfBound<u8>>();

    let cs = CollidingStruct {
        s: "ok",
        a: 1_u8,
        b: 2_u8,
        c: 3_u8,
        d: 4_u8,
    };
    assert_eq!(colliding_struct::S::call(&cs), "ok");
    assert_all_pure::<CollidingStruct<'static, u8, u8, u8, u8>>();

    let ce: CollidingEnum<'_, u8, u16, u32> = CollidingEnum::A("hi", 5);
    assert!(fy_refine_core::func::branch::IsVariant::<colliding_enum::A>::call(&ce));
}

#[test]
fn macro_wrapped_self_and_borrowed_opaque_fields_work() {
    use fy_refine_core::pure::cmp::{PureEq, PureOrd};
    use fy_refine_core::pure::hash::PureHash;
    use fy_refine_core::pure::ty::{PureClone, PureDrop};
    use fy_refine_core::pure::view::HasView;

    macro_rules! id_ty {
        ($t:ty) => {
            $t
        };
    }

    // 1. `Self` wrapped inside `Type::Macro` is recursively substituted with the concrete
    //    container type (all 6 derive macros compile without `E0411`/`E0308`)
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct MacroSelf {
        pub val: u8,
        pub next: id_ty!(Option<Box<Self>>),
    }

    // 2. Lifetime-parameterized container with an observable `&'a str` field and an
    //    `#[refine(opaque)]` `Cell<&'a u8>` field passes directly
    #[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
    #[refine(crate = fy_refine_core)]
    struct GoodBorrowed<'a> {
        pub label: &'a str,
        #[refine(opaque)]
        pub cache: Cell<&'a u8>,
    }

    fn assert_all_pure<T: HasView + PureDrop + PureClone + PureEq + PureOrd + PureHash>() {}

    let leaf = MacroSelf { val: 2, next: None };
    let head = MacroSelf {
        val: 1,
        next: Some(Box::new(leaf.clone())),
    };
    assert_eq!(*macro_self::Val::call(&head), 1);
    assert!(macro_self::Next::call(&head).is_some());
    assert!(head.pure_eq(&head.clone()));
    assert!(!head.pure_eq(&leaf));
    assert_all_pure::<MacroSelf>();

    let a = 10_u8;
    let b = 20_u8;
    let gb1 = GoodBorrowed {
        label: "ok",
        cache: Cell::new(&a),
    };
    let gb2 = GoodBorrowed {
        label: "ok",
        cache: Cell::new(&b),
    };
    assert_eq!(good_borrowed::Label::call(&gb1), "ok");
    assert_eq!(gb1, gb2);
    assert!(gb1.pure_eq(&gb2));
    assert_all_pure::<GoodBorrowed<'_>>();
}
