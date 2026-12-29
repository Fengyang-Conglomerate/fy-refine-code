//! Standalone downstream crate integration tests: end-to-end verification of all core `fy-refine-core v0.2` capabilities under real Rust orphan-rule (`E0117` / `E0210`) constraints.

use core::cell::{Cell, RefCell};
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};
use core::num::{NonZeroI16, NonZeroU8};
use core::pin::Pin;

use fy_refine_core::func::cmp::{Cmp0, CmpRef, EqRef, Gt0, GtConst, Le0, LtConst, LtRef};
#[cfg(feature = "std")]
use fy_refine_core::func::constant::Usize;
use fy_refine_core::func::constant::{Const, U8};
use fy_refine_core::func::float::{IsInt, IsRat};
use fy_refine_core::func::index::{Index, TryIndex};
use fy_refine_core::func::int::{IsEven, IsOdd};
use fy_refine_core::func::len::IsNonEmpty;
#[cfg(feature = "std")]
use fy_refine_core::func::len::{IsEmpty, Len};
use fy_refine_core::func::logic::AndFork;
use fy_refine_core::func::proj::Proj;
#[cfg(feature = "std")]
use fy_refine_core::func::wire::single::ByRef;
use fy_refine_core::func::wire::single::Then;
use fy_refine_core::pure::cmp::{BaseEq, BaseOrd, PureEq, PureOrd};
use fy_refine_core::pure::func::{BaseFunc, PureFunc};
use fy_refine_core::pure::hash::BaseHash;
use fy_refine_core::pure::pred::{AutoNot, PredOnView};
use fy_refine_core::pure::ty::{HasBase, IsBase};
use fy_refine_core::pure::view::{HasView, SliceView};
use fy_refine_core::subset::Subset;
use fy_refine_core::subset::float::{CanonicalF32, IntegerF32, RationalF32};

// ============================================================================
// 1. Downstream subset unlocking: `MyComplex -> RealSub` (unlocks Ord + Gt0) and `RawFloat -> CanonFloat` (unlocks Eq + Ord + Hash)
// ============================================================================

#[derive(Debug, PartialEq, Eq)]
struct MyComplex {
    re: i64,
    im: i64,
}
impl IsBase for MyComplex {}
// SAFETY: All fields are immutable scalars; `Self` is an idempotent pure observation view.
unsafe impl HasView for MyComplex {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}
// SAFETY: Exact equality on both integer fields satisfies single-representation Leibniz equivalence.
unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>> BaseEq<Self, L, R>
    for MyComplex
{
    fn eq(l: &L, r: &R) -> bool {
        l.as_base() == r.as_base()
    }
}

struct ImZero;
impl AutoNot for ImZero {}
// SAFETY: Reads the immutable imaginary field.
unsafe impl<'a, C: ?Sized + HasBase<Base = MyComplex>> PureFunc<&'a C> for ImZero {
    type Output = bool;
    fn call(c: &'a C) -> bool {
        c.as_base().im == 0
    }
}

type RealSub = Subset<ImZero, MyComplex>;

#[allow(dead_code)] // Work around Rust 1.88 false positive on private marker traits used only in foreign trait impl bounds
trait HasReal: HasBase<Base = MyComplex> + HasView {}
impl HasReal for RealSub {}
impl<P: PredOnView<C>, C: ?Sized + HasReal> HasReal for Subset<P, C> {}

// SAFETY: On the `im == 0` subset, comparing by `re` forms a strict total order consistent with `BaseEq`.
unsafe impl<L: ?Sized + HasReal, R: ?Sized + HasReal> BaseOrd<MyComplex, L, R> for MyComplex {
    fn cmp(l: &L, r: &R) -> Ordering {
        l.as_base().re.cmp(&r.as_base().re)
    }
}
// SAFETY: Unlocks `Gt0` <-> `Le0` on the real subset and any outer subset over it.
unsafe impl<'a, C: ?Sized + HasReal> BaseFunc<Gt0, &'a C> for MyComplex {
    type Output = bool;
    fn call(c: &'a C) -> bool {
        c.as_base().re > 0
    }
}
// SAFETY: Strictly logically complementary to `Gt0`.
unsafe impl<'a, C: ?Sized + HasReal> BaseFunc<Le0, &'a C> for MyComplex {
    type Output = bool;
    fn call(c: &'a C) -> bool {
        c.as_base().re <= 0
    }
}

#[derive(Debug)]
struct RawFloat(f32);
impl IsBase for RawFloat {}
// SAFETY: Scalar wrapper with no interior mutability.
unsafe impl HasView for RawFloat {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}
struct IsCanon;
impl AutoNot for IsCanon {}
// SAFETY: Excludes NaN and -0.0 bitwise.
unsafe impl<'a> PureFunc<&'a RawFloat> for IsCanon {
    type Output = bool;
    fn call(x: &'a RawFloat) -> bool {
        !x.0.is_nan() && x.0.to_bits() != (-0.0_f32).to_bits()
    }
}
type CanonFloat = Subset<IsCanon, RawFloat>;

#[allow(dead_code)] // Work around Rust 1.88 false positive on private marker traits used only in foreign trait impl bounds
trait HasCanon: HasBase<Base = RawFloat> + HasView {}
impl HasCanon for CanonFloat {}
impl<P: PredOnView<C>, C: ?Sized + HasCanon> HasCanon for Subset<P, C> {}

// SAFETY: The canonical subset excludes NaN and -0.0, so bitwise equality satisfies single-representation strong equivalence.
unsafe impl<L: ?Sized + HasCanon, R: ?Sized + HasCanon> BaseEq<RawFloat, L, R> for RawFloat {
    fn eq(l: &L, r: &R) -> bool {
        l.as_base().0.to_bits() == r.as_base().0.to_bits()
    }
}
// SAFETY: `total_cmp` forms a strict total order consistent with bitwise equality.
unsafe impl<L: ?Sized + HasCanon, R: ?Sized + HasCanon> BaseOrd<RawFloat, L, R> for RawFloat {
    fn cmp(l: &L, r: &R) -> Ordering {
        l.as_base().0.total_cmp(&r.as_base().0)
    }
}
// SAFETY: Bit-pattern hashing is strictly congruent with bitwise equality.
unsafe impl<C: ?Sized + HasCanon> BaseHash<C> for RawFloat {
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        input.as_base().0.to_bits().hash(state);
    }
}
// SAFETY: `Gt0` and `Le0` exhaustively partition the canonical float domain.
unsafe impl<'a, C: ?Sized + HasCanon> BaseFunc<Gt0, &'a C> for RawFloat {
    type Output = bool;
    fn call(c: &'a C) -> bool {
        c.as_base().0.to_bits().cast_signed() > 0
    }
}
// SAFETY: Strictly logically complementary to `Gt0`.
unsafe impl<'a, C: ?Sized + HasCanon> BaseFunc<Le0, &'a C> for RawFloat {
    type Output = bool;
    fn call(c: &'a C) -> bool {
        c.as_base().0.to_bits().cast_signed() <= 0
    }
}

#[test]
fn downstream_subset_unlocking_compiles_without_orphan_errors() {
    let r1: RealSub = RealSub::try_from_val(MyComplex { re: 2, im: 0 }).expect("im == 0");
    let r2_inner: RealSub = RealSub::try_from_val(MyComplex { re: 9, im: 0 }).expect("im == 0");
    let r2: Subset<Gt0, RealSub> = Subset::try_from_val(r2_inner).expect("re > 0");
    assert!(r1 < r2);
    assert_eq!(r2, MyComplex { re: 9, im: 0 });
    assert_ne!(r1, MyComplex { re: 2, im: 1 });

    let c1: CanonFloat = CanonFloat::try_from_val(RawFloat(1.5)).expect("canon");
    let c2_inner: CanonFloat = CanonFloat::try_from_val(RawFloat(4.5)).expect("canon");
    let c2: Subset<Gt0, CanonFloat> = Subset::try_from_val(c2_inner).expect("> 0");
    assert!(c1 < c2);
    assert_eq!(c2, CanonFloat::try_from_val(RawFloat(4.5)).expect("canon"));
}

// ============================================================================
// 2. Downstream cross-type `MyBigInt` bidirectional comparisons + built-in 12x12 primitive integer boundary matrix
// ============================================================================

#[derive(Debug, PartialEq, Eq)]
struct MyBigInt(i128);
impl IsBase for MyBigInt {}
// SAFETY: Scalar wrapper with no interior mutability.
unsafe impl HasView for MyBigInt {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}
// SAFETY: Homogeneous equality.
unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>> BaseEq<Self, L, R>
    for MyBigInt
{
    fn eq(l: &L, r: &R) -> bool {
        l.as_base().0 == r.as_base().0
    }
}
// SAFETY: Homogeneous total order.
unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>> BaseOrd<Self, L, R>
    for MyBigInt
{
    fn cmp(l: &L, r: &R) -> Ordering {
        l.as_base().0.cmp(&r.as_base().0)
    }
}
// SAFETY: Value-preserving bidirectional isomorphism between `MyBigInt` and `u8` over mathematical integers `Z`.
unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = u8>> BaseEq<u8, L, R>
    for MyBigInt
{
    fn eq(l: &L, r: &R) -> bool {
        l.as_base().0 == i128::from(*r.as_base())
    }
}
// SAFETY: Strictly consistent with `BaseEq`.
unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = u8>> BaseOrd<u8, L, R>
    for MyBigInt
{
    fn cmp(l: &L, r: &R) -> Ordering {
        l.as_base().0.cmp(&i128::from(*r.as_base()))
    }
}
// SAFETY: Reverse `u8` vs. `MyBigInt` comparison; passes orphan-rule checks via the leading `RBase` anchor.
unsafe impl<L: ?Sized + HasBase<Base = u8>, R: ?Sized + HasBase<Base = MyBigInt>>
    BaseEq<MyBigInt, L, R> for u8
{
    fn eq(l: &L, r: &R) -> bool {
        i128::from(*l.as_base()) == r.as_base().0
    }
}
// SAFETY: Strictly antisymmetric with the forward `BaseOrd`.
unsafe impl<L: ?Sized + HasBase<Base = u8>, R: ?Sized + HasBase<Base = MyBigInt>>
    BaseOrd<MyBigInt, L, R> for u8
{
    fn cmp(l: &L, r: &R) -> Ordering {
        i128::from(*l.as_base()).cmp(&r.as_base().0)
    }
}
// SAFETY: Zero-threshold comparison on `MyBigInt`.
unsafe impl<'a, C: ?Sized + HasBase<Base = MyBigInt>> BaseFunc<Gt0, &'a C> for MyBigInt {
    type Output = bool;
    fn call(c: &'a C) -> bool {
        c.as_base().0 > 0
    }
}
// SAFETY: Strictly complementary to `Gt0`.
unsafe impl<'a, C: ?Sized + HasBase<Base = MyBigInt>> BaseFunc<Le0, &'a C> for MyBigInt {
    type Output = bool;
    fn call(c: &'a C) -> bool {
        c.as_base().0 <= 0
    }
}

#[test]
fn downstream_cross_type_bigint_and_builtin_12x12_integer_extremes_work() {
    let big5: Subset<Gt0, MyBigInt> = Subset::try_from_val(MyBigInt(5)).expect("5 > 0");
    let small5: Subset<Gt0, u8> = Subset::try_from_val(5_u8).expect("5 > 0");
    let small7: Subset<Gt0, u8> = Subset::try_from_val(7_u8).expect("7 > 0");

    // Bidirectional `==` / `<` plus `PureEq` / `PureOrd` all work seamlessly.
    assert_eq!(big5, small5);
    assert_eq!(small5, big5);
    assert_eq!(big5, 5_u8);
    assert_eq!(small5, MyBigInt(5));
    assert!(big5 < small7);
    assert!(small7 > big5);
    assert!(MyBigInt(-1).pure_lt(&0_u8));
    assert!(0_u8.pure_gt(&MyBigInt(-1)));

    // 12x12 built-in primitive integer extremes and symmetry checks
    assert!(0_u8.pure_eq(&0_i128));
    assert!(0_i128.pure_eq(&0_u8));
    assert!(0_usize.pure_eq(&0_isize));
    assert!(u8::MAX.pure_eq(&255_i16));
    assert!(u8::MAX.pure_gt(&i8::MAX));
    assert!(i8::MIN.pure_lt(&0_u8));
    assert!(u64::MAX.pure_gt(&i64::MAX));
    assert!(i64::MAX.pure_lt(&u64::MAX));
    assert!(u128::MAX.pure_gt(&i128::MAX));
    assert!(i128::MIN.pure_lt(&0_u128));
    assert!(isize::MIN.pure_lt(&0_usize));
    assert!(usize::MAX.pure_gt(&isize::MAX));
    assert!(u128::MAX.pure_ge(&usize::MAX));
    assert!(i128::MIN.pure_le(&isize::MIN));
    assert!(EqRef::call((&42_u16, &42_i64)));
    assert!(LtRef::call((&-1_i16, &0_usize)));
    assert_eq!(CmpRef::call((&small5, &5_i128)), Ordering::Equal);
    assert_eq!(small5, 5);
    assert_ne!(small5, 300);
    assert_ne!(small5, -1);

    // Forward and pure symmetric cross-integer comparisons for `Pin<&u8>` and `NonZero*`
    let five_raw = 5_u8;
    assert_eq!(small5, Pin::new(&five_raw));
    assert!(small7 > Pin::new(&five_raw));
    assert!(Pin::new(&five_raw).pure_eq(&small5));
    assert!(Pin::new(&five_raw).pure_lt(&small7));

    let nz5 = NonZeroU8::new(5).expect("nz");
    let nz_neg = NonZeroI16::new(-5).expect("nz");
    assert_eq!(small5, nz5);
    assert!(nz5.pure_eq(&small5));
    assert!(nz_neg.pure_lt(&small5));
    assert!(small5 > nz_neg);
    assert!(nz5.pure_gt(&nz_neg));
    assert!(nz5.pure_eq(&5_i128));
    assert!(5_i128.pure_eq(&nz5));
}

// ============================================================================
// 3. Deep monotonic inheritance, flat float subsets, and composite carrier view firewalls
// ============================================================================

#[test]
fn deep_monotonic_inheritance_and_view_firewalls_work() {
    type Gt10 = GtConst<Const<U8<10>>>;
    type LeftGt10 = Then<Proj<0>, Gt10>;

    #[derive(Debug)]
    struct Account {
        id: u64,
        cache: Cell<i64>,
    }
    #[repr(transparent)]
    struct AccountView(Account);
    impl IsBase for Account {}
    impl IsBase for AccountView {}
    // SAFETY: Exposes only immutable `id`, physically hiding `cache`.
    unsafe impl HasView for AccountView {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Transparent reinterpretation as `AccountView`.
    unsafe impl HasView for Account {
        type View = AccountView;
        fn view(&self) -> &AccountView {
            // SAFETY: `AccountView` is `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<AccountView>() }
        }
    }
    struct IdValid;
    impl AutoNot for IdValid {}
    // SAFETY: Reads the immutable `id` field.
    unsafe impl<'a> PureFunc<&'a AccountView> for IdValid {
        type Output = bool;
        fn call(v: &'a AccountView) -> bool {
            v.0.id != 0
        }
    }

    type Lt100 = LtConst<Const<U8<100>>>;
    type LeftLt100 = Then<Proj<0>, Lt100>;

    // 1. 4/5-level nested floats + flat `IsRat` / `IsInt` interoperability
    let rat_f32: RationalF32 = Subset::<IsRat, f32>::try_from_val(9.0_f32)
        .expect("rat")
        .promise_into_nest_first_inner();
    let int_f32: IntegerF32 = Subset::try_from_val(rat_f32).expect("int");
    let odd_f32: Subset<IsOdd, IntegerF32> = Subset::try_from_val(int_f32).expect("odd");
    let pos_odd_f32: Subset<Gt0, Subset<IsOdd, IntegerF32>> =
        Subset::try_from_val(odd_f32).expect("> 0");
    assert_eq!(Cmp0::call(&pos_odd_f32), Ordering::Greater);
    assert!(IsOdd::call(&pos_odd_f32));

    let flat_int: Subset<IsInt, f32> = Subset::try_from_val(9.0_f32).expect("9.0 is int");
    assert_eq!(flat_int, pos_odd_f32);
    assert!(IsOdd::call(&flat_int));

    let canon: CanonicalF32 = CanonicalF32::try_from_val(1.0_f32).expect("canon");
    let rat: RationalF32 = Subset::<IsRat, f32>::try_from_val(2.0_f32)
        .expect("rat")
        .promise_into_nest_first_inner();
    assert!(canon < rat);
    assert!(rat < pos_odd_f32);

    // 2. Integer `AndFork<Gt0, IsEven>` <-> nested conversions and swapping
    let pos_even: Subset<AndFork<Gt0, IsEven>, i32> =
        Subset::try_from_val(12_i32).expect("12 > 0 && even");
    let nested_pe: Subset<IsEven, Subset<Gt0, i32>> = pos_even.promise_into_nest_first_inner();
    let swapped_pe: Subset<Gt0, Subset<IsEven, i32>> = nested_pe.promise_into_swap_nested();
    assert!(Gt0::call(&swapped_pe));
    assert!(IsEven::call(&swapped_pe));

    // 3. Mixed interior-mutable tuple `(u8, RefCell<bool>)` refined safely via `TupleView`, supporting direct multi-layer `Subset::try_from_val`
    let pair: Subset<LeftGt10, (u8, RefCell<bool>)> =
        Subset::try_from_val((42_u8, RefCell::new(false))).expect("42 > 10");
    let pair_nested: Subset<LeftLt100, Subset<LeftGt10, (u8, RefCell<bool>)>> =
        Subset::try_from_val(pair).expect("42 < 100");
    *pair_nested.as_base().1.borrow_mut() = true;
    assert_eq!(pair_nested.as_base().0, 42);

    // 1/3-tuple field accessors on `TupleView` and extended read-only methods on `SliceView`/`Range*View`
    let t1 = (99_u16,);
    assert_eq!(*t1.view().f0(), 99_u16);
    let t3 = (7_u8, "fy", RefCell::new(false));
    assert_eq!(*t3.view().f0(), 7_u8);
    assert_eq!(t3.view().f1(), "fy");
    let t3_pure = (7_u8, "fy", -3_i16);
    assert_eq!(t3_pure.view().as_views(), (&7_u8, "fy", &-3_i16));

    let sv = [10_u8, 20, 30].as_slice().view();
    assert_eq!(sv.get_slice(1..).map(SliceView::len), Some(2));
    assert_eq!(sv.split_first().map(|(h, t)| (*h, t.len())), Some((10, 2)));
    assert_eq!(sv.split_last().map(|(l, i)| (*l, i.len())), Some((30, 2)));
    let av = [10_u8, 20, 30].view();
    assert_eq!(av.len(), 3);
    assert_eq!(av.as_slice_view().len(), 3);

    assert!(!(1_u8..5).view().is_empty());
    assert!((5_u8..5).view().is_empty());
    assert!((1_u8..5).view().contains(&3_i32));
    assert!(!(1_u8..5).view().contains(&5_i32));
    let mut ri = 1_u8..=1;
    assert!(!ri.view().is_empty());
    assert!(ri.view().contains(&1_u8));
    let _ = ri.next();
    assert!(ri.view().is_empty());
    assert!(!ri.view().contains(&1_u8));
    assert!((10_u8..).view().contains(&10_i16));
    assert!((..10_u8).view().contains(&-1_i8));
    assert!((..=10_u8).view().contains(&10_u16));

    // 4. Partially interior-mutable downstream struct `Account` physically hides `Cell` behind opaque `AccountView`
    let acc: Subset<IdValid, Account> = Subset::try_from_val(Account {
        id: 7,
        cache: Cell::new(0),
    })
    .expect("id != 0");
    acc.as_inner().cache.set(123);
    assert_eq!(acc.as_base().id, 7);
}

#[cfg(feature = "std")]
#[test]
fn std_fundamental_cow_vecdeque_and_collections_integration() {
    use std::borrow::Cow;
    use std::boxed::Box;
    use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
    use std::ffi::{OsStr, OsString};
    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    type LenGt2 = Then<Len, ByRef<GtConst<Const<Usize<2>>>>>;

    // 1. Unified cross-carrier `==` / `<` / `Hash` / chained refinement across `String`, `Box<str>`, `&str`, `Cow<str>` (including `Box` on LHS)
    let s1: Subset<IsNonEmpty, String> = Subset::try_from_val(String::from("hello")).expect("ok");
    let s2: Subset<LenGt2, Subset<IsNonEmpty, String>> =
        Subset::try_from_val(s1).expect("len 5 > 2");
    let b1: Subset<IsNonEmpty, Box<str>> =
        Subset::try_from_val(Box::<str>::from("hello")).expect("ok");
    let c1: Subset<IsNonEmpty, Cow<'_, str>> =
        Subset::try_from_val(Cow::Borrowed("hello")).expect("ok");
    let r1: Subset<IsNonEmpty, &str> = Subset::try_from_val("hello").expect("ok");

    assert_eq!(s2, b1);
    assert_eq!(b1, c1);
    assert_eq!(c1, r1);
    assert_eq!(b1, "hello");
    assert_eq!(b1, Box::<str>::from("hello"));
    assert_eq!(s2, Box::new(String::from("hello")));
    assert_eq!(Len::call(&s2), 5);
    assert!(!IsEmpty::call(&s2));

    let mut btree = BTreeSet::new();
    btree.insert(b1);
    assert!(btree.contains(&Box::<str>::from("hello")));
    assert!(btree.contains("hello"));

    let mut hset = HashSet::new();
    hset.insert(c1);
    assert!(hset.contains(&Cow::Owned(String::from("hello"))));
    assert!(hset.contains("hello"));

    let os_sub: Subset<IsNonEmpty, OsString> =
        Subset::try_from_val(OsString::from("bin")).expect("ok");
    let mut os_set = HashSet::new();
    os_set.insert(os_sub);
    assert!(os_set.contains(OsStr::new("bin")));

    // O(log n) read-only lookups on `BTreeSetView` and `BTreeMapView`
    let bset_raw: BTreeSet<u16> = [10, 20, 30].into_iter().collect();
    assert_eq!(bset_raw.view().first(), Some(&10));
    assert_eq!(bset_raw.view().last(), Some(&30));
    assert!(bset_raw.view().contains(&20));
    assert!(!bset_raw.view().contains(&99));

    let mut bmap_raw: BTreeMap<u8, RefCell<String>> = BTreeMap::new();
    bmap_raw.insert(1, RefCell::new(String::from("a")));
    bmap_raw.insert(2, RefCell::new(String::from("b")));
    assert!(bmap_raw.view().contains_key(&1));
    assert!(!bmap_raw.view().contains_key(&9));

    let bmap_pure: BTreeMap<u8, String> = [(1, String::from("one")), (5, String::from("five"))]
        .into_iter()
        .collect();
    assert_eq!(bmap_pure.view().first_key_value(), Some((&1, "one")));
    assert_eq!(bmap_pure.view().last_key_value(), Some((&5, "five")));
    assert_eq!(bmap_pure.view().get(&5), Some("five"));

    // 2. `VecDeque` ring-split shielding: logically equal queues with different `as_slices()` layouts are equal and hash identically under `Subset`
    let mut wrapped: VecDeque<u8> = VecDeque::with_capacity(6);
    for v in 0..5_u8 {
        wrapped.push_back(v);
    }
    for _ in 0..3 {
        let _ = wrapped.pop_front();
    }
    wrapped.push_back(5);
    wrapped.push_back(6);
    assert_ne!(wrapped.as_slices().1, [0_u8; 0]);

    let linear: VecDeque<u8> = VecDeque::from([3_u8, 4, 5, 6]);
    assert_eq!(linear.as_slices().1, [0_u8; 0]);

    let sub_wrapped: Subset<IsNonEmpty, VecDeque<u8>> =
        Subset::try_from_val(wrapped).expect("non-empty");
    let sub_linear: Subset<IsNonEmpty, VecDeque<u8>> =
        Subset::try_from_val(linear).expect("non-empty");
    assert_eq!(sub_wrapped, sub_linear);

    let mut dq_set = HashSet::new();
    dq_set.insert(sub_wrapped);
    assert!(dq_set.contains(&sub_linear));

    // 3. `Vec<Cell<u8>>` validly refines by length, and `Vec<Subset<Gt0, u8>>` supports cross-integer comparison
    let cell_vec: Subset<IsNonEmpty, Vec<Cell<u8>>> =
        Subset::try_from_val(vec![Cell::new(1), Cell::new(2)]).expect("non-empty");
    cell_vec.as_inner()[0].set(99);
    assert_eq!(Len::call(&cell_vec), 2);

    let sub_vec: Subset<IsNonEmpty, Vec<Subset<Gt0, u8>>> =
        Subset::try_from_val(vec![Subset::try_from_val(7_u8).expect("7 > 0")]).expect("non-empty");
    assert_eq!(sub_vec, [7_i32]);
    assert_eq!(sub_vec, vec![7_u128]);
}

#[derive(Debug, PartialEq, Eq)]
struct OrderedTriple {
    first: i32,
    second: i32,
    third: i32,
}
impl IsBase for OrderedTriple {}
// SAFETY: Immutable pure-value struct.
unsafe impl HasView for OrderedTriple {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}

struct First;
struct Second;
struct Third;
// SAFETY: Immutable field projection.
unsafe impl<'a> PureFunc<&'a OrderedTriple> for First {
    type Output = &'a i32;
    fn call(t: &'a OrderedTriple) -> &'a i32 {
        &t.first
    }
}
// SAFETY: Immutable field projection.
unsafe impl<'a> PureFunc<&'a OrderedTriple> for Second {
    type Output = &'a i32;
    fn call(t: &'a OrderedTriple) -> &'a i32 {
        &t.second
    }
}
// SAFETY: Immutable field projection.
unsafe impl<'a> PureFunc<&'a OrderedTriple> for Third {
    type Output = &'a i32;
    fn call(t: &'a OrderedTriple) -> &'a i32 {
        &t.third
    }
}

#[test]
fn downstream_exact_bidirectional_proofs_and_error_propagation() {
    use core::error::Error;
    use fy_refine_core::func::cmp::{GtRefFork, GtRefPair, LeRefPair, LtRefFork};
    use fy_refine_core::func::logic::OrFork;
    use fy_refine_core::func::wire::pair::PipeLeft;
    use fy_refine_core::func::wire::single::Id;
    use fy_refine_core::pure::pred::Not;
    use fy_refine_core::subset::exact::{CheckErr, CheckPredOnView, OrBranch};

    type FirstGtBoth = PipeLeft<First, AndFork<GtRefPair<Id, Second>, GtRefPair<Id, Third>>>;
    type FirstGtSecondLeThird =
        PipeLeft<First, AndFork<GtRefPair<Id, Second>, LeRefPair<Id, Third>>>;
    type SecondLtThird = LtRefFork<Second, Third>;
    type Rule = AndFork<FirstGtBoth, SecondLtThird>;
    type AnyOrder = OrFork<GtRefFork<First, Second>, LtRefFork<Second, Third>>;

    fn parse_any(
        t: OrderedTriple,
    ) -> Result<Subset<AnyOrder, OrderedTriple>, CheckErr<Not<AnyOrder>, OrderedTriple>> {
        Subset::try_from_val(t)
    }

    // A generic function only needs a single `CheckPredOnView<T>` bound for checked construction.
    fn parse_generic<P: CheckPredOnView<T>, T: HasView>(
        val: T,
    ) -> Result<Subset<P, T>, CheckErr<Not<P>, T>> {
        Subset::try_from_val(val)
    }

    let valid: Subset<Rule, OrderedTriple> = parse_generic(OrderedTriple {
        first: 100,
        second: 10,
        third: 50,
    })
    .expect("100 > 10 && 100 > 50 && 10 < 50");
    assert_eq!(valid.as_inner().first, 100);

    // Call `Subset::try_prove_val` when lossless decomposition of positive `OrFork` branches is needed.
    match Subset::<AnyOrder, OrderedTriple>::try_prove_val(OrderedTriple {
        first: 1,
        second: 2,
        third: 3,
    })
    .expect("2 < 3")
    .into_branch()
    {
        OrBranch::Second(le_second_and_second_lt_third) => {
            let sub: Subset<_, OrderedTriple> = le_second_and_second_lt_third.into();
            assert_eq!(sub.as_inner().third, 3);
        }
        OrBranch::First(_) => panic!("expected Second(first <= second && second < third)"),
    }

    let err = Subset::<Rule, OrderedTriple>::try_from_val(OrderedTriple {
        first: 20,
        second: 10,
        third: 50,
    })
    .expect_err("20 <= 50");
    let _: &dyn Error = &err;
    match err.into_branch() {
        OrBranch::First(first_err) => match first_err.into_branch() {
            OrBranch::Second(gt_second_le_third) => {
                let s: Subset<FirstGtSecondLeThird, OrderedTriple> =
                    gt_second_le_third.into_subset();
                assert_eq!(s.as_inner().first, 20);
            }
            OrBranch::First(_) => panic!("expected first > second && first <= third"),
        },
        OrBranch::Second(_) => panic!("expected First(FirstGtBoth failed)"),
    }

    // Exact positive path: lossless `OrFork` branch distinction + `?` error propagation
    assert!(
        parse_any(OrderedTriple {
            first: 1,
            second: 2,
            third: 3
        })
        .is_ok()
    );
    assert!(
        parse_any(OrderedTriple {
            first: 1,
            second: 5,
            third: 3
        })
        .is_err()
    );
}

// ============================================================================
// 4. Downstream tuple-struct `Proj<I>` (zero orphan errors) and `Index<0>` / `TryIndex` reuse across arrays, non-empty slices, `Vec`, and `VecDeque`
// ============================================================================

#[derive(Debug)]
struct Point2D(i32, i32, Cell<usize>);
#[repr(transparent)]
struct Point2DView(Point2D);
impl IsBase for Point2D {}
impl IsBase for Point2DView {}
// SAFETY: `Point2DView` exposes only immutable coordinates 0 and 1, physically hiding interior-mutable counter slot 2.
unsafe impl HasView for Point2DView {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}
// SAFETY: `Point2DView` is `#[repr(transparent)]`.
unsafe impl HasView for Point2D {
    type View = Point2DView;
    fn view(&self) -> &Point2DView {
        // SAFETY: `Point2DView` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(self).cast::<Point2DView>() }
    }
}
// SAFETY: Downstream opts into positional projection via `BaseFunc<Proj<0>, &Point2DView>` with zero orphan errors and automatic `Subset` penetration.
unsafe impl<'a> BaseFunc<Proj<0>, &'a Point2DView> for Point2DView {
    type Output = &'a i32;
    fn call(input: &'a Point2DView) -> &'a i32 {
        &input.0.0
    }
}
// SAFETY: Same as above; projects coordinate 1 while skipping non-observable slot 2.
unsafe impl<'a> BaseFunc<Proj<1>, &'a Point2DView> for Point2DView {
    type Output = &'a i32;
    fn call(input: &'a Point2DView) -> &'a i32 {
        &input.0.1
    }
}

#[test]
fn downstream_tuple_struct_proj_and_cross_sequence_index_reuse_work() {
    type FirstQuadrant = AndFork<Then<Proj<0>, Gt0>, Then<Proj<1>, Gt0>>;
    type HeadGt0 = Then<Index<0>, Gt0>;
    type HeadEven = Then<Index<0>, IsEven>;

    // 1. Downstream tuple struct `Point2D` automatically penetrates arbitrary `Subset` layers via `BaseFunc` while allowing interior mutation of slot 2
    let pt: Subset<FirstQuadrant, Point2D> =
        Subset::try_from_val(Point2D(4, 9, Cell::new(0))).expect("first quadrant");
    let pt_even_x: Subset<Then<Proj<0>, IsEven>, Subset<FirstQuadrant, Point2D>> =
        Subset::try_from_val(pt).expect("x == 4 is even");
    pt_even_x.as_base().2.set(77);
    assert_eq!(*Proj::<0>::call(&pt_even_x), 4);
    assert_eq!(*Proj::<1>::call(&pt_even_x), 9);
    assert_eq!(pt_even_x.as_base().2.get(), 77);

    // 2. The same `HeadGt0` predicate is reused seamlessly across `[i32; 3]`, non-empty `&[i32]`, and `std` `Vec`/`VecDeque`.
    let arr_sub: Subset<HeadGt0, [i32; 3]> = Subset::try_from_val([8, -1, 5]).expect("8 > 0");
    let arr_even: Subset<HeadEven, _> = Subset::try_from_val(arr_sub).expect("8 is even");
    assert_eq!(*Index::<0>::call(&arr_even), 8);
    assert_eq!(*Index::<2>::call(&arr_even), 5);
    assert_eq!(TryIndex::<2>::call(&arr_even), Some(&5));
    assert_eq!(TryIndex::<3>::call(&arr_even), None);

    let slice: &[i32] = &[6, -2];
    let slice_non_empty: &Subset<IsNonEmpty, [i32]> = Subset::try_from_ref(slice).expect("ok");
    let slice_head_pos: &Subset<HeadGt0, _> = Subset::try_from_ref(slice_non_empty).expect("6 > 0");
    let slice_head_even: &Subset<HeadEven, _> = Subset::try_from_ref(slice_head_pos).expect("even");
    assert_eq!(*Index::<0>::call(slice_head_even), 6);

    #[cfg(feature = "std")]
    {
        use std::collections::VecDeque;
        use std::vec;
        use std::vec::Vec;

        let vec_ne: Subset<IsNonEmpty, Vec<i32>> =
            Subset::try_from_val(vec![12, -5]).expect("non-empty");
        let vec_sub: Subset<HeadGt0, Subset<IsNonEmpty, Vec<i32>>> =
            Subset::try_from_val(vec_ne).expect("12 > 0");
        assert_eq!(*Index::<0>::call(&vec_sub), 12);
        assert_eq!(TryIndex::<1>::call(&vec_sub), Some(&-5));

        let dq_ne: Subset<IsNonEmpty, VecDeque<i32>> =
            Subset::try_from_val(VecDeque::from([14, 3])).expect("non-empty");
        let dq_sub: Subset<HeadGt0, Subset<IsNonEmpty, VecDeque<i32>>> =
            Subset::try_from_val(dq_ne).expect("14 > 0");
        assert_eq!(*Index::<0>::call(&dq_sub), 14);
        assert_eq!(TryIndex::<2>::call(&dq_sub), None);
    }
}

// ============================================================================
// 5. Optional serde support + end-to-end TOML roundtrip and invalid input rejection
// ============================================================================

#[cfg(all(feature = "std", feature = "serde"))]
mod toml_serde_tests {
    use core::fmt;
    use std::string::String;
    use std::vec;
    use std::vec::Vec;

    use fy_refine_core::func::cmp::{Gt0, GtConst};
    use fy_refine_core::func::constant::{Const, Usize};
    use fy_refine_core::func::float::IsRat;
    use fy_refine_core::func::len::{IsNonEmpty, Len};
    use fy_refine_core::func::wire::single::{ByRef, Then};
    use fy_refine_core::subset::Subset;
    use fy_refine_core::subset::float::{CanonicalF32, IntegerF32, RationalF32};
    use serde::de::{self, MapAccess, Visitor};
    use serde::ser::SerializeStruct;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    type LenGt2 = Then<Len, ByRef<GtConst<Const<Usize<2>>>>>;
    type NonEmptyString = Subset<IsNonEmpty, String>;
    type LongName = Subset<LenGt2, NonEmptyString>;
    type NonEmptyTags = Subset<IsNonEmpty, Vec<NonEmptyString>>;

    #[derive(Debug, PartialEq, Eq)]
    struct ServiceConfig {
        port: Subset<Gt0, u16>,
        name: NonEmptyString,
        long_name: LongName,
        canon_limit: CanonicalF32,
        ratio: RationalF32,
        retries: IntegerF32,
        tags: NonEmptyTags,
    }

    impl Serialize for ServiceConfig {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut s = serializer.serialize_struct("ServiceConfig", 7)?;
            s.serialize_field("port", &self.port)?;
            s.serialize_field("name", &self.name)?;
            s.serialize_field("long_name", &self.long_name)?;
            s.serialize_field("canon_limit", &self.canon_limit)?;
            s.serialize_field("ratio", &self.ratio)?;
            s.serialize_field("retries", &self.retries)?;
            s.serialize_field("tags", &self.tags)?;
            s.end()
        }
    }

    impl<'de> Deserialize<'de> for ServiceConfig {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct CfgVisitor;
            impl<'de> Visitor<'de> for CfgVisitor {
                type Value = ServiceConfig;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a ServiceConfig TOML table")
                }
                fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                    let mut port = None;
                    let mut name = None;
                    let mut long_name = None;
                    let mut canon_limit = None;
                    let mut ratio = None;
                    let mut retries = None;
                    let mut tags = None;
                    while let Some(key) = map.next_key::<String>()? {
                        match key.as_str() {
                            "port" => port = Some(map.next_value()?),
                            "name" => name = Some(map.next_value()?),
                            "long_name" => long_name = Some(map.next_value()?),
                            "canon_limit" => canon_limit = Some(map.next_value()?),
                            "ratio" => ratio = Some(map.next_value()?),
                            "retries" => retries = Some(map.next_value()?),
                            "tags" => tags = Some(map.next_value()?),
                            other => return Err(de::Error::unknown_field(other, &[])),
                        }
                    }
                    Ok(ServiceConfig {
                        port: port.ok_or_else(|| de::Error::missing_field("port"))?,
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                        long_name: long_name
                            .ok_or_else(|| de::Error::missing_field("long_name"))?,
                        canon_limit: canon_limit
                            .ok_or_else(|| de::Error::missing_field("canon_limit"))?,
                        ratio: ratio.ok_or_else(|| de::Error::missing_field("ratio"))?,
                        retries: retries.ok_or_else(|| de::Error::missing_field("retries"))?,
                        tags: tags.ok_or_else(|| de::Error::missing_field("tags"))?,
                    })
                }
            }
            deserializer.deserialize_struct(
                "ServiceConfig",
                &[
                    "port",
                    "name",
                    "long_name",
                    "canon_limit",
                    "ratio",
                    "retries",
                    "tags",
                ],
                CfgVisitor,
            )
        }
    }

    #[test]
    fn std_serde_toml_roundtrip_and_refinement_rejection_work() {
        let valid_toml = r#"
port = 8080
name = "fy"
long_name = "refine"
canon_limit = inf
ratio = 0.75
retries = 3.0
tags = ["core", "serde"]
"#;

        let parsed: ServiceConfig = toml::from_str(valid_toml).expect("valid TOML config");
        assert_eq!(*parsed.port.as_base(), 8080);
        assert_eq!(parsed.name.as_base(), "fy");
        assert_eq!(parsed.long_name.as_base(), "refine");
        assert_eq!(*parsed.canon_limit.as_base(), f32::INFINITY);
        assert_eq!(*parsed.ratio.as_base(), 0.75_f32);
        assert_eq!(*parsed.retries.as_base(), 3.0_f32);
        assert_eq!(parsed.tags.as_inner().len(), 2);

        // Transparent wire-format roundtrip: serializes without extra wrapper layers and deserializes losslessly to an identical struct.
        let encoded = toml::to_string(&parsed).expect("serialize to TOML");
        assert!(encoded.contains("port = 8080"));
        assert!(encoded.contains("name = \"fy\""));
        assert!(encoded.contains("long_name = \"refine\""));
        assert!(encoded.contains("canon_limit = inf"));
        let roundtrip: ServiceConfig = toml::from_str(&encoded).expect("roundtrip TOML");
        assert_eq!(roundtrip, parsed);

        // Construct an identical value manually to confirm full equivalence with TOML deserialization.
        let long_name_inner: NonEmptyString =
            Subset::try_from_val(String::from("refine")).expect("non-empty");
        let retries_rat: RationalF32 = Subset::<IsRat, f32>::try_from_val(3.0_f32)
            .expect("rat")
            .promise_into_nest_first_inner();
        let expected = ServiceConfig {
            port: Subset::try_from_val(8080_u16).expect("port > 0"),
            name: Subset::try_from_val(String::from("fy")).expect("non-empty"),
            long_name: Subset::try_from_val(long_name_inner).expect("len > 2"),
            canon_limit: CanonicalF32::try_from_val(f32::INFINITY).expect("canon inf"),
            ratio: Subset::<IsRat, f32>::try_from_val(0.75_f32)
                .expect("rat")
                .promise_into_nest_first_inner(),
            retries: Subset::try_from_val(retries_rat).expect("int"),
            tags: Subset::try_from_val(vec![
                Subset::try_from_val(String::from("core")).expect("non-empty"),
                Subset::try_from_val(String::from("serde")).expect("non-empty"),
            ])
            .expect("non-empty tags"),
        };
        assert_eq!(parsed, expected);

        // All 9 invalid TOML field categories are accurately rejected at the deserialization boundary.
        let invalid_cases = [
            ("port = 8080", "port = 0", "Le0"),
            ("name = \"fy\"", "name = \"\"", "IsEmpty"),
            ("long_name = \"refine\"", "long_name = \"ab\"", "LeRef"),
            ("canon_limit = inf", "canon_limit = -0.0", "IsSignBitNeg"),
            ("canon_limit = inf", "canon_limit = nan", "IsNaN"),
            ("ratio = 0.75", "ratio = inf", "IsInfinite"),
            ("retries = 3.0", "retries = 2.5", "IsInt"),
            ("tags = [\"core\", \"serde\"]", "tags = []", "IsEmpty"),
            (
                "tags = [\"core\", \"serde\"]",
                "tags = [\"ok\", \"\"]",
                "IsEmpty",
            ),
        ];
        for (from, to, expected_err_fragment) in invalid_cases {
            let broken = valid_toml.replace(from, to);
            let err = toml::from_str::<ServiceConfig>(&broken)
                .expect_err("invalid TOML field must be rejected");
            assert!(
                err.to_string().contains(expected_err_fragment),
                "expected `{expected_err_fragment}` in error `{err}` for replacement `{from}` -> `{to}`"
            );
        }
    }
}

// ============================================================================
// 6. Downstream custom 10-variant enum (out-of-order exhaustive Match + monotonic UnwrapVariant + local Cell firewall) and cross-field Foo scenario
// ============================================================================

#[derive(Debug)]
enum Opcode {
    V0(u8),
    V1,
    V2(i32),
    V3,
    V4(u16),
    V5,
    V6(i8),
    V7,
    V8(u8),
    V9(Cell<u8>),
}
#[repr(transparent)]
#[derive(Debug)]
struct OpcodeView(Opcode);

impl IsBase for Opcode {}
impl IsBase for OpcodeView {}
// SAFETY: `OpcodeView` shields the `V9(Cell<u8>)` payload and is an idempotent read-only view.
unsafe impl HasView for OpcodeView {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}
// SAFETY: Transparent wrapper.
unsafe impl HasView for Opcode {
    type View = OpcodeView;
    fn view(&self) -> &OpcodeView {
        // SAFETY: `OpcodeView` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(self).cast::<OpcodeView>() }
    }
}

mod opcode {
    use core::cell::Cell;
    use fy_refine_core::func::branch::IsVariant;
    use fy_refine_core::pure::pred::PredOnView;
    use fy_refine_core::pure::ty::HasBase;
    use fy_refine_core::pure::variant::{
        BaseEnum, BaseHasVariant, BaseVariantCheck, BaseVariantExtract, Next, Nil, Variant,
        VariantList, Zero,
    };
    use fy_refine_core::pure::view::HasView;
    use fy_refine_core::subset::Subset;

    use super::{Opcode, OpcodeView};

    pub(super) struct Enum;
    pub(super) struct V0;
    pub(super) struct V1;
    pub(super) struct V2;
    pub(super) struct V3;
    pub(super) struct V4;
    pub(super) struct V5;
    pub(super) struct V6;
    pub(super) struct V7;
    pub(super) struct V8;
    pub(super) struct V9;

    type N0 = Zero;
    type N1 = Next<N0>;
    type N2 = Next<N1>;
    type N3 = Next<N2>;
    type N4 = Next<N3>;
    type N5 = Next<N4>;
    type N6 = Next<N5>;
    type N7 = Next<N6>;
    type N8 = Next<N7>;
    type N9 = Next<N8>;

    impl Variant for V0 {
        type Enum = Enum;
        type Index = N0;
    }
    impl Variant for V1 {
        type Enum = Enum;
        type Index = N1;
    }
    impl Variant for V2 {
        type Enum = Enum;
        type Index = N2;
    }
    impl Variant for V3 {
        type Enum = Enum;
        type Index = N3;
    }
    impl Variant for V4 {
        type Enum = Enum;
        type Index = N4;
    }
    impl Variant for V5 {
        type Enum = Enum;
        type Index = N5;
    }
    impl Variant for V6 {
        type Enum = Enum;
        type Index = N6;
    }
    impl Variant for V7 {
        type Enum = Enum;
        type Index = N7;
    }
    impl Variant for V8 {
        type Enum = Enum;
        type Index = N8;
    }
    impl Variant for V9 {
        type Enum = Enum;
        type Index = N9;
    }

    // SAFETY: Exhaustively declares all 10 mutually exclusive variants of `Opcode` in order 0..=9.
    unsafe impl BaseEnum for OpcodeView {
        type Enum = Enum;
        type Variants = VariantList<
            V0,
            u8,
            VariantList<
                V1,
                (),
                VariantList<
                    V2,
                    i32,
                    VariantList<
                        V3,
                        (),
                        VariantList<
                            V4,
                            u16,
                            VariantList<
                                V5,
                                (),
                                VariantList<
                                    V6,
                                    i8,
                                    VariantList<
                                        V7,
                                        (),
                                        VariantList<V8, u8, VariantList<V9, Cell<u8>, Nil>>,
                                    >,
                                >,
                            >,
                        >,
                    >,
                >,
            >,
        >;
    }

    // SAFETY: Checks discriminant only (never reads payload, even for `V9(Cell<u8>)`).
    unsafe impl BaseVariantCheck<V0> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V0(_))
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V1> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V1)
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V2> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V2(_))
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V3> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V3)
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V4> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V4(_))
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V5> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V5)
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V6> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V6(_))
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V7> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V7)
        }
    }
    // SAFETY: Checks discriminant only.
    unsafe impl BaseVariantCheck<V8> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V8(_))
        }
    }
    // SAFETY: Checks discriminant only; does not read `Cell<u8>`.
    unsafe impl BaseVariantCheck<V9> for OpcodeView {
        fn is_variant_base(&self) -> bool {
            matches!(&self.0, Opcode::V9(_))
        }
    }

    // SAFETY: Read-only extraction of `V0` payload.
    unsafe impl<'a> BaseVariantExtract<V0, &'a OpcodeView> for OpcodeView {
        type Payload = &'a u8;
        fn extract_base(input: &'a OpcodeView) -> Option<&'a u8> {
            match &input.0 {
                Opcode::V0(x) => Some(x),
                _ => None,
            }
        }
    }
    // SAFETY: Read-only extraction of `V1` discriminant.
    unsafe impl<'a> BaseVariantExtract<V1, &'a OpcodeView> for OpcodeView {
        type Payload = ();
        fn extract_base(input: &'a OpcodeView) -> Option<()> {
            matches!(&input.0, Opcode::V1).then_some(())
        }
    }
    // SAFETY: Read-only extraction of `V2` payload.
    unsafe impl<'a> BaseVariantExtract<V2, &'a OpcodeView> for OpcodeView {
        type Payload = &'a i32;
        fn extract_base(input: &'a OpcodeView) -> Option<&'a i32> {
            match &input.0 {
                Opcode::V2(x) => Some(x),
                _ => None,
            }
        }
    }
    // SAFETY: Read-only extraction of `V3` discriminant.
    unsafe impl<'a> BaseVariantExtract<V3, &'a OpcodeView> for OpcodeView {
        type Payload = ();
        fn extract_base(input: &'a OpcodeView) -> Option<()> {
            matches!(&input.0, Opcode::V3).then_some(())
        }
    }
    // SAFETY: Read-only extraction of `V4` payload.
    unsafe impl<'a> BaseVariantExtract<V4, &'a OpcodeView> for OpcodeView {
        type Payload = &'a u16;
        fn extract_base(input: &'a OpcodeView) -> Option<&'a u16> {
            match &input.0 {
                Opcode::V4(x) => Some(x),
                _ => None,
            }
        }
    }
    // SAFETY: Read-only extraction of `V5` discriminant.
    unsafe impl<'a> BaseVariantExtract<V5, &'a OpcodeView> for OpcodeView {
        type Payload = ();
        fn extract_base(input: &'a OpcodeView) -> Option<()> {
            matches!(&input.0, Opcode::V5).then_some(())
        }
    }
    // SAFETY: Read-only extraction of `V6` payload.
    unsafe impl<'a> BaseVariantExtract<V6, &'a OpcodeView> for OpcodeView {
        type Payload = &'a i8;
        fn extract_base(input: &'a OpcodeView) -> Option<&'a i8> {
            match &input.0 {
                Opcode::V6(x) => Some(x),
                _ => None,
            }
        }
    }
    // SAFETY: Read-only extraction of `V7` discriminant.
    unsafe impl<'a> BaseVariantExtract<V7, &'a OpcodeView> for OpcodeView {
        type Payload = ();
        fn extract_base(input: &'a OpcodeView) -> Option<()> {
            matches!(&input.0, Opcode::V7).then_some(())
        }
    }
    // SAFETY: Read-only extraction of `V8` payload (extraction is deliberately omitted for `V9(Cell<u8>)`).
    unsafe impl<'a> BaseVariantExtract<V8, &'a OpcodeView> for OpcodeView {
        type Payload = &'a u8;
        fn extract_base(input: &'a OpcodeView) -> Option<&'a u8> {
            match &input.0 {
                Opcode::V8(x) => Some(x),
                _ => None,
            }
        }
    }

    // SAFETY: Downstream opts into monotonic `BaseHasVariant<V0, _>` with zero orphan errors to unlock branchless `UnwrapVariant<V0>`.
    unsafe impl BaseHasVariant<V0, Subset<IsVariant<V0>, OpcodeView>> for OpcodeView {}
    // SAFETY: Monotonic inheritance across outer `Subset` layers.
    unsafe impl<V, P, C> BaseHasVariant<V, Subset<P, C>> for OpcodeView
    where
        V: Variant<Enum = Enum>,
        C: ?Sized + HasView + HasBase<Base = Self>,
        Self: BaseHasVariant<V, C>,
        P: PredOnView<C>,
    {
    }
}

#[test]
fn downstream_ten_variant_enum_match_and_unwrap_work() {
    use fy_refine_core::func::branch::{AndThen, IsVariant, MatchOnly, UnwrapVariant};
    use fy_refine_core::func::logic::{False, True};
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{On, OnCheck};
    use fy_refine_core::subset::exact::ArmBranch;

    // Out-of-order exhaustive 10-variant match (including wildcard-free `OnCheck<opcode::V9, ...>` for interior-mutable `V9`).
    type ShuffledOpcodeRule = MatchOnly<(
        On<opcode::V8, Then<Proj<0>, IsEven>>,
        On<opcode::V2, Then<Proj<0>, Gt0>>,
        On<opcode::V0, Then<Proj<0>, Gt0>>,
        On<opcode::V6, Then<Proj<0>, Gt0>>,
        On<opcode::V4, Then<Proj<0>, Gt0>>,
        On<opcode::V7, Always<True>>,
        On<opcode::V5, Always<True>>,
        On<opcode::V3, Always<True>>,
        On<opcode::V1, Always<True>>,
        OnCheck<opcode::V9, Always<False>>,
    )>;
    type V0Pos = AndThen<IsVariant<opcode::V0>, Then<UnwrapVariant<opcode::V0>, Gt0>>;

    let op_v8 = Subset::<ShuffledOpcodeRule, Opcode>::try_prove_val(Opcode::V8(10)).expect("even");
    assert!(matches!(op_v8.into_branch(), ArmBranch::Hit(_)));

    let op_v2 = Subset::<ShuffledOpcodeRule, Opcode>::try_prove_val(Opcode::V2(42)).expect("> 0");
    match op_v2.into_branch() {
        ArmBranch::Rest(r1) => assert!(matches!(r1.into_branch(), ArmBranch::Hit(_))),
        ArmBranch::Hit(_) => panic!("expected Rest then Hit(V2)"),
    }

    for ok_case in [
        Opcode::V1,
        Opcode::V3,
        Opcode::V4(3),
        Opcode::V5,
        Opcode::V6(5),
        Opcode::V7,
    ] {
        assert!(Subset::<ShuffledOpcodeRule, Opcode>::try_from_val(ok_case).is_ok());
    }
    assert!(Subset::<ShuffledOpcodeRule, Opcode>::try_from_val(Opcode::V6(-1)).is_err());

    let op_v9 = Opcode::V9(Cell::new(7));
    assert!(IsVariant::<opcode::V9>::call(&op_v9));
    let err_v9 =
        Subset::<ShuffledOpcodeRule, Opcode>::try_from_val(op_v9).expect_err("V9 OnCheck false");
    if let Opcode::V9(c) = err_v9.into_inner() {
        c.set(88);
        assert_eq!(c.get(), 88);
    } else {
        panic!("expected V9");
    }

    // Downstream custom enum unlocks monotonic `UnwrapVariant<opcode::V0>` via `BaseHasVariant` and supports `AndThen` <-> nested conversion.
    let v0_sub: Subset<V0Pos, Opcode> = Subset::try_from_val(Opcode::V0(19)).expect("V0(19) > 0");
    let v0_nested: Subset<
        Then<UnwrapVariant<opcode::V0>, Gt0>,
        Subset<IsVariant<opcode::V0>, Opcode>,
    > = v0_sub.promise_into_nest_first_inner();
    assert_eq!(*UnwrapVariant::<opcode::V0>::call(&v0_nested), 19);
}

#[test]
fn downstream_foo_cross_field_and_try_index_option_sugar_work() {
    use fy_refine_core::func::branch::{IfSome, IsNone, IsSomeAnd};
    use fy_refine_core::func::cmp::EqRefPair;
    use fy_refine_core::func::logic::True;
    use fy_refine_core::func::wire::single::{Always, Id};
    use fy_refine_core::pure::view::OptionView;
    use fy_refine_core::subset::exact::{OptBranch, OrBranch};

    type FooRule = IfSome<GetA, EqRefPair<Id, GetB>, Always<True>>;
    type ThirdGt0Even = Then<TryIndex<2>, IsSomeAnd<AndFork<Gt0, IsEven>>>;

    struct Foo {
        a: Option<u8>,
        b: u8,
    }
    #[repr(transparent)]
    struct FooView(Foo);
    impl IsBase for Foo {}
    impl IsBase for FooView {}
    // SAFETY: Immutable pure observation view.
    unsafe impl HasView for FooView {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Transparent wrapper.
    unsafe impl HasView for Foo {
        type View = FooView;
        fn view(&self) -> &FooView {
            // SAFETY: `FooView` is `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<FooView>() }
        }
    }
    struct GetA;
    struct GetB;
    // SAFETY: Projects `OptionView` of `a`.
    unsafe impl<'a> PureFunc<&'a FooView> for GetA {
        type Output = &'a OptionView<u8>;
        fn call(v: &'a FooView) -> &'a OptionView<u8> {
            v.0.a.view()
        }
    }
    // SAFETY: Projects `b`.
    unsafe impl<'a> PureFunc<&'a FooView> for GetB {
        type Output = &'a u8;
        fn call(v: &'a FooView) -> &'a u8 {
            &v.0.b
        }
    }

    assert!(Subset::<FooRule, Foo>::try_from_val(Foo { a: None, b: 9 }).is_ok());
    assert!(Subset::<FooRule, Foo>::try_from_val(Foo { a: Some(9), b: 9 }).is_ok());
    assert!(Subset::<FooRule, Foo>::try_from_val(Foo { a: Some(4), b: 9 }).is_err());

    assert!(Subset::<ThirdGt0Even, [i32]>::try_from_ref(&[0, 0, 12][..]).is_ok());
    match Subset::<ThirdGt0Even, [i32]>::try_from_ref(&[0, 0, 11][..])
        .expect_err("11 odd")
        .into_branch()
    {
        OptBranch::Some(bad) => assert!(matches!(bad.into_branch(), OrBranch::Second(_))),
        OptBranch::None(_) => panic!("expected OptBranch::Some"),
    }
    match Subset::<ThirdGt0Even, [i32]>::try_from_ref(&[0][..])
        .expect_err("oob")
        .into_branch()
    {
        OptBranch::None(n) => {
            let _: &Subset<Then<TryIndex<2>, IsNone>, [i32]> = n.into_subset();
        }
        OptBranch::Some(_) => panic!("expected OptBranch::None"),
    }
}

#[test]
fn downstream_manual_has_not_leaf_pred_and_index0_base_func_binding() {
    use core::marker::PhantomData;
    use fy_refine_core::func::index::Index;
    use fy_refine_core::func::len::IsNonEmpty;
    use fy_refine_core::pure::func::{BaseFunc, PureFunc};
    use fy_refine_core::pure::pred::HasNot;
    use fy_refine_core::pure::view::{HasView, SliceView};
    use fy_refine_core::subset::Subset;
    use fy_refine_core::subset::exact::{BoolLeaf, LeafPred};

    // 1. Downstream custom leaf predicates with manual `HasNot` pairs only need a safe `impl LeafPred` to join exact proofs with zero E0119 conflicts.
    struct IsTen;
    struct NotTen;
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for IsTen {
        type Not = NotTen;
    }
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for NotTen {
        type Not = IsTen;
    }
    impl LeafPred for IsTen {
        type Mode = BoolLeaf;
    }
    impl LeafPred for NotTen {
        type Mode = BoolLeaf;
    }
    // SAFETY: Pure scalar comparison.
    unsafe impl<'a> PureFunc<&'a u8> for IsTen {
        type Output = bool;
        fn call(x: &'a u8) -> bool {
            *x == 10
        }
    }
    // SAFETY: Strictly complementary to `IsTen`.
    unsafe impl<'a> PureFunc<&'a u8> for NotTen {
        type Output = bool;
        fn call(x: &'a u8) -> bool {
            *x != 10
        }
    }

    let ok = Subset::<IsTen, u8>::try_prove_val(10).expect("10 == 10");
    assert_eq!(*ok.as_inner(), 10);
    let err: Subset<NotTen, u8> = Subset::<IsTen, u8>::try_from_val(7)
        .expect_err("7 != 10")
        .into_subset();
    assert_eq!(*err.as_inner(), 7);

    // 2. Direct `BaseFunc` invocation of `Index<0>` accepts only a single proof view plus zero-sized `PhantomData`, preventing proof/data decoupling.
    let non_empty: &Subset<IsNonEmpty, [u8]> =
        Subset::try_from_ref(&[42_u8, 7][..]).expect("non-empty");
    let head: &u8 = <SliceView<u8> as BaseFunc<
        Index<0>,
        (
            &Subset<IsNonEmpty, SliceView<u8>>,
            PhantomData<&SliceView<u8>>,
        ),
    >>::call((non_empty.view(), PhantomData));
    assert_eq!(*head, 42);
}
