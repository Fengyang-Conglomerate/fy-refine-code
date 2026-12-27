//! Forwarding implementations of standard-library comparisons ([`PartialEq`] / [`Eq`] / [`PartialOrd`] / [`Ord`]) and read-only key borrowing [`Borrow<T>`] for [`Subset<P, T>`].

use core::borrow::Borrow;
use core::cmp::Ordering;

use crate::pure::cmp::{PureEq, PureOrd};
use crate::pure::pred::PredOnView;
use crate::pure::ty::PureBorrow;
use crate::pure::view::HasView;

use super::Subset;

impl<P: PredOnView<T>, T: ?Sized + HasView, Rhs: ?Sized> PartialEq<Rhs> for Subset<P, T>
where
    Self: PureEq<Rhs>,
{
    #[inline]
    fn eq(&self, other: &Rhs) -> bool {
        self.pure_eq(other)
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Eq for Subset<P, T> where Self: PureEq {}

impl<P: PredOnView<T>, T: ?Sized + HasView, Rhs: ?Sized> PartialOrd<Rhs> for Subset<P, T>
where
    Self: PureOrd<Rhs>,
{
    #[inline]
    fn partial_cmp(&self, other: &Rhs) -> Option<Ordering> {
        Some(self.pure_cmp(other))
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Ord for Subset<P, T>
where
    Self: PureOrd,
{
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.pure_cmp(other)
    }
}

impl<P: PredOnView<T>, T: ?Sized + HasView> Borrow<T> for Subset<P, T>
where
    Self: PureEq,
    T: Eq + PureEq,
{
    #[inline]
    fn borrow(&self) -> &T {
        &self.inner
    }
}

// SAFETY: `Borrow<T>` for `Subset<P, T>` returns `&self.inner` at zero cost, and the `HasView`/`BaseEq`/`BaseOrd`/`BaseHash` contracts guarantee full consistency with `T`.
unsafe impl<P: PredOnView<T>, T: ?Sized + HasView> PureBorrow<T> for Subset<P, T>
where
    Self: PureEq,
    T: Eq + PureEq,
{
}

macro_rules! impl_rhs_subset_eq {
    ($($Ty:ty),+ $(,)?) => {
        $(
            impl<P: $crate::pure::pred::PredOnView<R>, R: ?Sized + $crate::pure::view::HasView>
                PartialEq<$crate::subset::Subset<P, R>> for $Ty
            where
                $Ty: $crate::pure::cmp::PureEq<$crate::subset::Subset<P, R>>,
            {
                #[inline]
                fn eq(&self, other: &$crate::subset::Subset<P, R>) -> bool {
                    $crate::pure::cmp::PureEq::pure_eq(self, other)
                }
            }
        )+
    };
}

macro_rules! impl_rhs_subset_ord {
    ($($Ty:ty),+ $(,)?) => {
        impl_rhs_subset_eq!($($Ty),+);
        $(
            impl<P: $crate::pure::pred::PredOnView<R>, R: ?Sized + $crate::pure::view::HasView>
                PartialOrd<$crate::subset::Subset<P, R>> for $Ty
            where
                $Ty: $crate::pure::cmp::PureOrd<$crate::subset::Subset<P, R>>,
            {
                #[inline]
                fn partial_cmp(
                    &self,
                    other: &$crate::subset::Subset<P, R>,
                ) -> Option<core::cmp::Ordering> {
                    Some($crate::pure::cmp::PureOrd::pure_cmp(self, other))
                }
            }
        )+
    };
}

macro_rules! impl_rhs_subset_generic_eq {
    ([ $($gen:tt)+ ] $Ty:ty) => {
        impl<
            $($gen)+,
            FyPred: $crate::pure::pred::PredOnView<FyRhs>,
            FyRhs: ?Sized + $crate::pure::view::HasView,
        > PartialEq<$crate::subset::Subset<FyPred, FyRhs>> for $Ty
        where
            $Ty: $crate::pure::cmp::PureEq<$crate::subset::Subset<FyPred, FyRhs>>,
        {
            #[inline]
            fn eq(&self, other: &$crate::subset::Subset<FyPred, FyRhs>) -> bool {
                $crate::pure::cmp::PureEq::pure_eq(self, other)
            }
        }
    };
}

macro_rules! impl_rhs_subset_generic_ord {
    ([ $($gen:tt)+ ] $Ty:ty) => {
        impl_rhs_subset_generic_eq!([$($gen)+] $Ty);
        impl<
            $($gen)+,
            FyPred: $crate::pure::pred::PredOnView<FyRhs>,
            FyRhs: ?Sized + $crate::pure::view::HasView,
        > PartialOrd<$crate::subset::Subset<FyPred, FyRhs>> for $Ty
        where
            $Ty: $crate::pure::cmp::PureOrd<$crate::subset::Subset<FyPred, FyRhs>>,
        {
            #[inline]
            fn partial_cmp(
                &self,
                other: &$crate::subset::Subset<FyPred, FyRhs>,
            ) -> Option<core::cmp::Ordering> {
                Some($crate::pure::cmp::PureOrd::pure_cmp(self, other))
            }
        }
    };
}

#[cfg(feature = "alloc")]
mod for_alloc;
mod for_builtin;
mod for_core;
#[cfg(feature = "std")]
mod for_std;

#[cfg(test)]
mod tests {
    extern crate alloc;

    #[cfg(feature = "alloc")]
    use alloc::borrow::Cow;
    #[cfg(feature = "alloc")]
    use alloc::boxed::Box;
    use alloc::collections::BTreeSet;
    #[cfg(feature = "alloc")]
    use alloc::string::String;
    use alloc::vec;
    use core::cmp::{Ordering, Reverse};
    use core::marker::PhantomData;
    use core::num::NonZeroU8;

    use crate::func::cmp::Gt0;
    use crate::func::len::IsNonEmpty;
    use crate::func::logic::True;
    use crate::func::wire::single::Always;
    use crate::pure::cmp::{BaseEq, BaseOrd, PureOrd};
    use crate::pure::func::PureFunc;
    use crate::pure::pred::{AutoNot, PredOnView};
    use crate::pure::ty::{HasBase, IsBase};
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    type P1 = Always<True>;
    type P2 = Always<True>;
    type P3 = Always<True>;

    // Simulate primitive floats: no underlying `Eq`/`Ord`; monotonically unlocks `Eq` + `Ord` on `CanonFloat` and all outer subsets without macros.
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
    // SAFETY: Bitwise check excluding `NaN` and `-0.0`.
    unsafe impl<'a> PureFunc<&'a RawFloat> for IsCanon {
        type Output = bool;
        fn call(x: &'a RawFloat) -> bool {
            !x.0.is_nan() && x.0.to_bits() != (-0.0_f32).to_bits()
        }
    }

    struct IsPos;
    impl AutoNot for IsPos {}
    // SAFETY: Checks positivity only over canonical subsets.
    unsafe impl<'a, C: ?Sized + HasCanonFloat> PureFunc<&'a C> for IsPos {
        type Output = bool;
        fn call(x: &'a C) -> bool {
            x.as_base().0 > 0.0
        }
    }

    type CanonFloat = Subset<IsCanon, RawFloat>;
    type PosCanonFloat = Subset<IsPos, CanonFloat>;

    trait HasCanonFloat: HasBase<Base = RawFloat> + HasView {}
    impl HasCanonFloat for CanonFloat {}
    impl<P: PredOnView<C>, C: ?Sized + HasCanonFloat> HasCanonFloat for Subset<P, C> {}

    // SAFETY: With `NaN` and `-0.0` excluded, bitwise equality satisfies single-representation strong equivalence.
    unsafe impl<L, R> BaseEq<RawFloat, L, R> for RawFloat
    where
        L: ?Sized + HasCanonFloat,
        R: ?Sized + HasCanonFloat,
    {
        fn eq(l: &L, r: &R) -> bool {
            l.as_base().0.to_bits() == r.as_base().0.to_bits()
        }
    }
    // SAFETY: `total_cmp` forms a strict total order on the domain excluding `NaN` and `-0.0`.
    unsafe impl<L, R> BaseOrd<RawFloat, L, R> for RawFloat
    where
        L: ?Sized + HasCanonFloat,
        R: ?Sized + HasCanonFloat,
    {
        fn cmp(l: &L, r: &R) -> Ordering {
            l.as_base().0.total_cmp(&r.as_base().0)
        }
    }

    // Simulate unordered complex numbers: full domain has only `BaseEq`, while zero-imaginary subset `RealSub` and all outer subsets unlock `BaseOrd` without macros.
    #[derive(Debug, PartialEq, Eq)]
    struct Complex(i32, i32);
    impl IsBase for Complex {}
    // SAFETY: Two integer fields with no interior mutability.
    unsafe impl HasView for Complex {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Value equality over the two integer fields.
    unsafe impl<L: ?Sized + HasBase<Base = Self>, R: ?Sized + HasBase<Base = Self>>
        BaseEq<Self, L, R> for Complex
    {
        fn eq(l: &L, r: &R) -> bool {
            l.as_base() == r.as_base()
        }
    }

    struct ImZero;
    impl AutoNot for ImZero {}
    // SAFETY: Reads the immutable imaginary field.
    unsafe impl<'a> PureFunc<&'a Complex> for ImZero {
        type Output = bool;
        fn call(c: &'a Complex) -> bool {
            c.1 == 0
        }
    }

    struct RealPos;
    impl AutoNot for RealPos {}
    // SAFETY: Reads the immutable real field over the real subset.
    unsafe impl<'a, C: ?Sized + HasReal> PureFunc<&'a C> for RealPos {
        type Output = bool;
        fn call(c: &'a C) -> bool {
            c.as_base().0 > 0
        }
    }

    type RealSub = Subset<ImZero, Complex>;
    type PosRealSub = Subset<RealPos, RealSub>;

    trait HasReal: HasBase<Base = Complex> + HasView {}
    impl HasReal for RealSub {}
    impl<P: PredOnView<C>, C: ?Sized + HasReal> HasReal for Subset<P, C> {}

    // SAFETY: On the subset where the imaginary part is identically 0, comparing by real part forms a strict total order consistent with `BaseEq`.
    unsafe impl<L, R> BaseOrd<Complex, L, R> for Complex
    where
        L: ?Sized + HasReal,
        R: ?Sized + HasReal,
    {
        fn cmp(l: &L, r: &R) -> Ordering {
            l.as_base().0.cmp(&r.as_base().0)
        }
    }

    const fn assert_pure_ord<T: ?Sized + PureOrd>() {}
    const fn assert_pure_ord_pair<L: ?Sized + PureOrd<R>, R: ?Sized>() {}

    #[test]
    fn cross_layer_cross_int_fundamental_and_btreeset_borrow_work() {
        assert_pure_ord::<u8>();
        assert_pure_ord::<str>();
        assert_pure_ord::<[i32]>();
        assert_pure_ord::<[NonZeroU8; 3]>();
        assert_pure_ord::<&str>();
        #[cfg(feature = "alloc")]
        {
            assert_pure_ord::<Box<str>>();
            assert_pure_ord::<Cow<'static, str>>();
        }
        assert_pure_ord::<Reverse<u64>>();
        assert_pure_ord::<(u8, &str, Reverse<i16>)>();
        assert_pure_ord::<PhantomData<*const u8>>();

        let s1: Subset<Gt0, u32> = Subset::try_from_val(10_u32).expect("10 > 0");
        let s2_other_pred: Subset<P2, u32> = Subset::try_from_val(20_u32).expect("ok");
        let s1_copy_for_nest: Subset<Gt0, u32> = Subset::try_from_val(20_u32).expect("20 > 0");
        let nested: Subset<P3, Subset<Gt0, u32>> =
            Subset::try_from_val(s1_copy_for_nest).expect("ok");

        // 1. Same-root and cross-width integer comparisons (including unsuffixed literals `s1 == 10` and `u8`/`i16`/`i128`/`usize`).
        assert_eq!(s1, 10);
        assert_eq!(s1, 10_u8);
        assert_eq!(s1, 10_i128);
        assert_eq!(10_u32, s1);
        assert_eq!(10_u8, s1);
        assert!(s1 < 20_i16);
        assert!(20_u64 > s1);
        assert!(s1 < s2_other_pred);
        assert!(s2_other_pred > s1);
        assert_eq!(nested, 20_u32);
        assert_eq!(20_u32, nested);
        assert_eq!(nested, s2_other_pred);
        assert_eq!(s2_other_pred, nested);
        assert!(s1 < nested);
        assert_pure_ord_pair::<&Subset<Gt0, u32>, &Subset<P3, Subset<Gt0, u32>>>();

        // 2. Cross-subset and cross-integer container comparisons for slices, fixed-size arrays, and `Vec`.
        let sub_slice: &[Subset<Gt0, u32>] = &[s1];
        assert_eq!(sub_slice, &[10_u32][..]);
        assert_eq!(&[10_u32][..], sub_slice);
        assert_eq!([s1], [10_u32]);
        assert_eq!(vec![nested], vec![s2_other_pred]);
        assert_eq!(vec![s1], vec![10_u32]);

        // 3. Std `BTreeSet` integration with zero-cost `Borrow<u32>` lookup.
        let mut set = BTreeSet::new();
        set.insert(s1);
        assert!(set.contains(&10_u32));
        assert!(!set.contains(&99_u32));

        // 4. Cross-carrier comparison among `#[fundamental]` `Box<str>`, `&str`, and `Cow<str>`, plus `BTreeSet` insertion.
        #[cfg(feature = "alloc")]
        {
            let sub_box: Subset<IsNonEmpty, Box<str>> =
                Subset::try_from_val(Box::<str>::from("alpha")).expect("non-empty");
            let sub_ref: Subset<IsNonEmpty, &str> =
                Subset::try_from_val("alpha").expect("non-empty");
            let sub_cow: Subset<IsNonEmpty, Cow<'_, str>> =
                Subset::try_from_val(Cow::Owned(String::from("alpha"))).expect("non-empty");
            assert_eq!(sub_box, sub_ref);
            assert_eq!(sub_box, sub_cow);
            assert_eq!(sub_cow, "alpha");
            let mut box_set = BTreeSet::new();
            box_set.insert(sub_box);
            assert!(box_set.contains(&Box::<str>::from("alpha")));
        }

        // 5. Bidirectional cross-layer comparison for composite `Reverse` and DST `str`.
        let rev1: Subset<P1, Reverse<u8>> = Subset::try_from_val(Reverse(20)).expect("ok");
        assert!(rev1 < Reverse(10_u8));
        assert!(Reverse(10_u8) > rev1);

        let sub_a: &Subset<IsNonEmpty, str> = Subset::try_from_ref("alpha").expect("ok");
        let sub_b: &Subset<P2, str> = Subset::try_from_ref("beta").expect("ok");
        assert_eq!(sub_a, "alpha");
        assert_eq!("alpha", sub_a);
        assert!(sub_a < sub_b);
        assert!(sub_a < "beta");
    }

    #[test]
    fn subset_unlocks_eq_and_ord_without_peel_macros() {
        let c1: CanonFloat = CanonFloat::try_from_val(RawFloat(1.5)).expect("canon");
        let c2_base: CanonFloat = CanonFloat::try_from_val(RawFloat(3.0)).expect("canon");
        let p2: PosCanonFloat = Subset::try_from_val(c2_base).expect("pos");
        let lookup_key: CanonFloat = CanonFloat::try_from_val(RawFloat(3.0)).expect("canon");

        assert!(c1 < p2);
        assert!(p2 > c1);
        assert_eq!(p2, lookup_key);
        assert_eq!(lookup_key, p2);
        let mut float_set = BTreeSet::new();
        float_set.insert(p2);
        assert!(float_set.contains(&lookup_key));

        let any_complex = Complex(5, 0);
        let r1: RealSub = RealSub::try_from_val(Complex(2, 0)).expect("im == 0");
        let r2_base: RealSub = RealSub::try_from_val(Complex(5, 0)).expect("im == 0");
        let pr2: PosRealSub = Subset::try_from_val(r2_base).expect("re > 0");

        assert!(r1 < pr2);
        assert!(pr2 > r1);
        assert_eq!(pr2, any_complex);
        assert_ne!(r1, any_complex);
    }

    #[test]
    fn core_types_subset_comparison_matrix_works() {
        use core::marker::PhantomPinned;
        use core::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};
        use core::num::FpCategory;
        use core::ops::ControlFlow;

        use crate::pure::variant::IfBranch;

        // `ControlFlow`: bidirectional cross-subset equality (matches std: `Eq` only, no `Ord`).
        let cf_a = ControlFlow::<u8, i16>::Continue(10);
        let cf_b = ControlFlow::<u8, i16>::Break(1);
        let cf_sub: Subset<P1, ControlFlow<u8, i16>> = Subset::try_from_val(cf_a).expect("ok");
        assert_eq!(cf_sub, cf_a);
        assert_eq!(cf_a, cf_sub);
        assert_ne!(cf_sub, cf_b);
        assert_ne!(cf_b, cf_sub);

        // `IfBranch`: bidirectional cross-subset equality and total ordering.
        let branch_then = IfBranch::<u8, i16>::Then(1);
        let branch_else = IfBranch::<u8, i16>::Else(0);
        let branch_sub: Subset<P1, IfBranch<u8, i16>> =
            Subset::try_from_val(branch_then).expect("ok");
        assert_eq!(branch_sub, branch_then);
        assert_eq!(branch_then, branch_sub);
        assert!(branch_sub < branch_else);
        assert!(branch_else > branch_sub);

        // `PhantomPinned` and `FpCategory`.
        let pin_sub: Subset<P1, PhantomPinned> = Subset::try_from_val(PhantomPinned).expect("ok");
        assert_eq!(pin_sub, PhantomPinned);
        assert_eq!(PhantomPinned, pin_sub);
        assert_eq!(pin_sub.partial_cmp(&PhantomPinned), Some(Ordering::Equal));
        assert_eq!(PhantomPinned.partial_cmp(&pin_sub), Some(Ordering::Equal));

        let cat_sub: Subset<P1, FpCategory> = Subset::try_from_val(FpCategory::Normal).expect("ok");
        assert_eq!(cat_sub, FpCategory::Normal);
        assert_eq!(FpCategory::Normal, cat_sub);
        assert_ne!(cat_sub, FpCategory::Zero);
        assert_ne!(FpCategory::Zero, cat_sub);

        // Bidirectional comparisons across the six `core::net::*` address types.
        let v4_lo = Ipv4Addr::LOCALHOST;
        let v4_hi = Ipv4Addr::new(192, 168, 0, 1);
        let v4_sub: Subset<P1, Ipv4Addr> = Subset::try_from_val(v4_lo).expect("ok");
        assert_eq!(v4_sub, v4_lo);
        assert_eq!(v4_lo, v4_sub);
        assert!(v4_sub < v4_hi);
        assert!(v4_hi > v4_sub);

        let v6_lo = Ipv6Addr::LOCALHOST;
        let v6_hi = Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1);
        let v6_sub: Subset<P1, Ipv6Addr> = Subset::try_from_val(v6_lo).expect("ok");
        assert_eq!(v6_sub, v6_lo);
        assert_eq!(v6_lo, v6_sub);
        assert!(v6_sub < v6_hi);
        assert!(v6_hi > v6_sub);

        let ip_v4 = IpAddr::V4(v4_lo);
        let ip_v6 = IpAddr::V6(v6_lo);
        let ip_sub: Subset<P1, IpAddr> = Subset::try_from_val(ip_v4).expect("ok");
        assert_eq!(ip_sub, ip_v4);
        assert_eq!(ip_v4, ip_sub);
        assert!(ip_sub < ip_v6);
        assert!(ip_v6 > ip_sub);

        let sv4_lo = SocketAddrV4::new(v4_lo, 80);
        let sv4_hi = SocketAddrV4::new(v4_lo, 443);
        let sv4_sub: Subset<P1, SocketAddrV4> = Subset::try_from_val(sv4_lo).expect("ok");
        assert_eq!(sv4_sub, sv4_lo);
        assert_eq!(sv4_lo, sv4_sub);
        assert!(sv4_sub < sv4_hi);
        assert!(sv4_hi > sv4_sub);

        let sv6_lo = SocketAddrV6::new(v6_lo, 80, 0, 0);
        let sv6_hi = SocketAddrV6::new(v6_lo, 443, 0, 0);
        let sv6_sub: Subset<P1, SocketAddrV6> = Subset::try_from_val(sv6_lo).expect("ok");
        assert_eq!(sv6_sub, sv6_lo);
        assert_eq!(sv6_lo, sv6_sub);
        assert!(sv6_sub < sv6_hi);
        assert!(sv6_hi > sv6_sub);

        let sa_v4 = SocketAddr::V4(sv4_lo);
        let sa_v6 = SocketAddr::V6(sv6_lo);
        let sa_sub: Subset<P1, SocketAddr> = Subset::try_from_val(sa_v4).expect("ok");
        assert_eq!(sa_sub, sa_v4);
        assert_eq!(sa_v4, sa_sub);
        assert!(sa_sub < sa_v6);
        assert!(sa_v6 > sa_sub);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn alloc_btree_cross_layer_comparison_works() {
        use alloc::collections::BTreeMap;

        use crate::func::int::IsEven;
        use crate::pure::cmp::{PureEq, PureOrd};

        type SubBTreeMap = BTreeMap<Subset<Gt0, u8>, Subset<IsEven, i16>>;

        let mut set_sub: BTreeSet<Subset<Gt0, u8>> = BTreeSet::new();
        set_sub.insert(Subset::try_from_val(2_u8).expect("2 > 0"));
        set_sub.insert(Subset::try_from_val(5_u8).expect("5 > 0"));

        let mut set_raw: BTreeSet<u8> = BTreeSet::new();
        set_raw.insert(2_u8);
        set_raw.insert(5_u8);

        let mut set_bigger: BTreeSet<u8> = BTreeSet::new();
        set_bigger.insert(2_u8);
        set_bigger.insert(9_u8);

        assert!(set_sub.pure_eq(&set_raw));
        assert!(set_raw.pure_eq(&set_sub));
        assert_eq!(set_sub.pure_cmp(&set_bigger), Ordering::Less);
        assert_eq!(set_bigger.pure_cmp(&set_sub), Ordering::Greater);

        let ne_set: Subset<IsNonEmpty, BTreeSet<Subset<Gt0, u8>>> =
            Subset::try_from_val(set_sub).expect("non-empty");
        assert_eq!(ne_set, set_raw);
        assert_eq!(set_raw, ne_set);
        assert!(ne_set < set_bigger);
        assert!(set_bigger > ne_set);

        let mut map_sub: SubBTreeMap = BTreeMap::new();
        map_sub.insert(
            Subset::try_from_val(1_u8).expect("1 > 0"),
            Subset::try_from_val(10_i16).expect("even"),
        );
        map_sub.insert(
            Subset::try_from_val(3_u8).expect("3 > 0"),
            Subset::try_from_val(-4_i16).expect("even"),
        );

        let mut map_raw: BTreeMap<u8, i16> = BTreeMap::new();
        map_raw.insert(1_u8, 10_i16);
        map_raw.insert(3_u8, -4_i16);

        let mut map_bigger: BTreeMap<u8, i16> = BTreeMap::new();
        map_bigger.insert(1_u8, 10_i16);
        map_bigger.insert(3_u8, 20_i16);

        let ne_map: Subset<IsNonEmpty, SubBTreeMap> =
            Subset::try_from_val(map_sub).expect("non-empty");
        assert_eq!(ne_map, map_raw);
        assert_eq!(map_raw, ne_map);
        assert!(ne_map < map_bigger);
        assert!(map_bigger > ne_map);
    }

    #[cfg(feature = "std")]
    #[test]
    fn std_hash_collections_order_and_hasher_independent_eq_works() {
        use core::hash::BuildHasherDefault;
        use std::collections::{HashMap, HashSet};
        use std::hash::{DefaultHasher, RandomState};

        use crate::pure::cmp::PureEq;

        type DetHashMap = HashMap<u8, Subset<Gt0, i32>, BuildHasherDefault<DefaultHasher>>;

        // Different insertion orders + different `PureBuildHasher` (`BuildHasherDefault<DefaultHasher>` vs `RandomState`).
        let mut set_det: HashSet<u8, BuildHasherDefault<DefaultHasher>> = HashSet::default();
        set_det.insert(3);
        set_det.insert(1);
        set_det.insert(2);

        let mut set_rand: HashSet<u8, RandomState> = HashSet::new();
        set_rand.insert(2);
        set_rand.insert(3);
        set_rand.insert(1);

        let mut set_diff: HashSet<u8, RandomState> = HashSet::new();
        set_diff.insert(1);
        set_diff.insert(2);
        set_diff.insert(9);

        assert!(set_det.pure_eq(&set_rand));
        assert!(set_rand.pure_eq(&set_det));
        assert!(!set_det.pure_eq(&set_diff));

        let set_sub: Subset<IsNonEmpty, HashSet<u8, BuildHasherDefault<DefaultHasher>>> =
            Subset::try_from_val(set_det).expect("non-empty");
        assert_eq!(set_sub, set_rand);
        assert_eq!(set_rand, set_sub);
        assert_ne!(set_sub, set_diff);
        assert_ne!(set_diff, set_sub);

        // `HashMap` equality across different hashers, insertion orders, and refined value layers.
        let mut map_det: DetHashMap = HashMap::default();
        map_det.insert(10, Subset::try_from_val(100_i32).expect("100 > 0"));
        map_det.insert(20, Subset::try_from_val(200_i32).expect("200 > 0"));

        let mut map_rand: HashMap<u8, i32, RandomState> = HashMap::new();
        map_rand.insert(20, 200_i32);
        map_rand.insert(10, 100_i32);

        let mut map_diff_val: HashMap<u8, i32, RandomState> = HashMap::new();
        map_diff_val.insert(10, 100_i32);
        map_diff_val.insert(20, 999_i32);

        let map_sub: Subset<IsNonEmpty, DetHashMap> =
            Subset::try_from_val(map_det).expect("non-empty");
        assert_eq!(map_sub, map_rand);
        assert_eq!(map_rand, map_sub);
        assert_ne!(map_sub, map_diff_val);
        assert_ne!(map_diff_val, map_sub);
    }

    #[test]
    fn left_hand_ref_cow_pin_box_and_recursive_multi_layer_borrow_work() {
        use core::ffi::CStr;

        // 1. Built-in/core references on the LHS compared bidirectionally against owned `Subset`.
        let sub_u8: Subset<Gt0, u8> = Subset::try_from_val(42_u8).expect("42 > 0");
        let r42: &u8 = &42_u8;
        let r41: &u8 = &41_u8;
        let r50: &u8 = &50_u8;
        assert_eq!(r42, sub_u8);
        assert!(r41 < sub_u8);
        assert!(r50 > sub_u8);

        let sub_arr: Subset<IsNonEmpty, [u8; 2]> = Subset::try_from_val([1, 2]).expect("ok");
        let raw_slice: &[u8] = &[1, 2];
        assert_eq!(raw_slice, sub_arr);
        assert_eq!(&[1_u8, 2], sub_arr);

        let sub_cstr_ref: Subset<IsNonEmpty, &CStr> =
            Subset::try_from_val(c"hello").expect("non-empty");
        assert_eq!(c"hello", sub_cstr_ref);
        let mut cstr_set = BTreeSet::new();
        cstr_set.insert(sub_cstr_ref);
        assert!(cstr_set.contains(c"hello"));

        #[cfg(feature = "alloc")]
        {
            use alloc::ffi::CString;
            use core::pin::Pin;

            let sub_str: Subset<IsNonEmpty, String> =
                Subset::try_from_val(String::from("hello")).expect("ok");
            assert_eq!("hello", sub_str);
            assert!("alpha" < sub_str);

            let pin_box_str: Pin<Box<str>> = Pin::new(Box::<str>::from("hello"));
            assert_eq!(pin_box_str, sub_str);

            let cow_str: Cow<'_, str> = Cow::Borrowed("hello");
            assert_eq!(cow_str, sub_str);

            let sub_vec: Subset<IsNonEmpty, alloc::vec::Vec<u8>> =
                Subset::try_from_val(vec![1, 2]).expect("ok");
            assert_eq!(raw_slice, sub_vec);
            assert_eq!(&[1_u8, 2], sub_vec);
            assert_eq!(Cow::Borrowed(raw_slice), sub_vec);

            // Recursive zero-allocation `Borrow<str/[u8]/CStr>` lookup through multi-layer nested `Subset<P2, Subset<P1, String>>` / `Vec` / `CString`.
            let nested_str: Subset<P1, Subset<IsNonEmpty, String>> =
                Subset::try_from_val(sub_str).expect("ok");
            let deep_str: Subset<P2, Subset<P1, Subset<IsNonEmpty, String>>> =
                Subset::try_from_val(nested_str).expect("ok");
            let mut str_set = BTreeSet::new();
            str_set.insert(deep_str);
            assert!(str_set.contains("hello"));
            assert!(!str_set.contains("world"));

            let nested_vec: Subset<P1, Subset<IsNonEmpty, alloc::vec::Vec<u8>>> =
                Subset::try_from_val(sub_vec).expect("ok");
            let mut vec_set = BTreeSet::new();
            vec_set.insert(nested_vec);
            assert!(vec_set.contains(raw_slice));

            let sub_c_string: Subset<IsNonEmpty, CString> =
                Subset::try_from_val(CString::new("hi").expect("cstr")).expect("ok");
            assert_eq!(c"hi", sub_c_string);
            let nested_c_string: Subset<P1, Subset<IsNonEmpty, CString>> =
                Subset::try_from_val(sub_c_string).expect("ok");
            let mut c_set = BTreeSet::new();
            c_set.insert(nested_c_string);
            assert!(c_set.contains(c"hi"));
        }

        #[cfg(feature = "std")]
        {
            use core::pin::Pin;
            use std::collections::HashSet;
            use std::ffi::{OsStr, OsString};

            let sub_os: Subset<IsNonEmpty, OsString> =
                Subset::try_from_val(OsString::from("fy")).expect("ok");
            let os_ref = OsStr::new("fy");
            assert_eq!(os_ref, sub_os);
            assert_eq!(Cow::Borrowed(os_ref), sub_os);
            let pin_box_os: Pin<Box<OsStr>> = Pin::new(Box::<OsStr>::from(os_ref));
            assert_eq!(pin_box_os, sub_os);

            let nested_os: Subset<P1, Subset<IsNonEmpty, OsString>> =
                Subset::try_from_val(sub_os).expect("ok");
            let mut os_hash_set = HashSet::new();
            os_hash_set.insert(nested_os);
            assert!(os_hash_set.contains(os_ref));

            let nested_utf8: Subset<P1, Subset<IsNonEmpty, String>> = Subset::try_from_val(
                Subset::try_from_val(String::from("lookup")).expect("non-empty"),
            )
            .expect("ok");
            let mut s_hash_set = HashSet::new();
            s_hash_set.insert(nested_utf8);
            assert!(s_hash_set.contains("lookup"));
        }
    }

    #[test]
    fn custom_no_std_carrier_and_nested_dst_subset_borrow_work() {
        use core::borrow::Borrow;
        use core::ffi::CStr;

        #[derive(Debug, Clone, PartialEq)]
        struct RawPoint(f64, u32);

        // Simulate a pure `no_std` stack-allocated fixed-capacity string carrier (without any manual `Borrow` impls for `Subset`).
        #[derive(Debug, Clone, Copy)]
        struct FixedStr<const N: usize> {
            buf: [u8; N],
            len: usize,
        }
        impl<const N: usize> FixedStr<N> {
            fn from_ascii(s: &str) -> Self {
                let bytes = s.as_bytes();
                let mut buf = [0_u8; N];
                buf[..bytes.len()].copy_from_slice(bytes);
                Self {
                    buf,
                    len: bytes.len(),
                }
            }
            fn as_str(&self) -> &str {
                core::str::from_utf8(&self.buf[..self.len]).expect("valid utf-8")
            }
        }
        impl<const N: usize> IsBase for FixedStr<N> {}
        // SAFETY: Stack array and length scalar reduce to the idempotent `str` view with no interior mutability.
        unsafe impl<const N: usize> HasView for FixedStr<N> {
            type View = str;
            fn view(&self) -> &str {
                self.as_str()
            }
        }

        // 1-, 2-, and 3-layer nested custom carriers automatically support `Borrow<str>`, `Borrow<Subset<P1, str>>`, and `Borrow<Subset<P2, Subset<P1, str>>>`.
        let f1: Subset<IsNonEmpty, FixedStr<16>> =
            Subset::try_from_val(FixedStr::from_ascii("en-US")).expect("non-empty");
        let f2: Subset<P1, Subset<IsNonEmpty, FixedStr<16>>> =
            Subset::try_from_val(f1).expect("p1");
        let f3: Subset<P2, Subset<P1, Subset<IsNonEmpty, FixedStr<16>>>> =
            Subset::try_from_val(f2).expect("p2");

        let ref_l1: &Subset<IsNonEmpty, str> = Subset::try_from_ref("en-US").expect("non-empty");
        let ref_l2: &Subset<P1, Subset<IsNonEmpty, str>> =
            Subset::try_from_ref(ref_l1).expect("p1");

        let b_str: &str = f3.borrow();
        let b_l1: &Subset<IsNonEmpty, str> = f3.borrow();
        let b_l2: &Subset<P1, Subset<IsNonEmpty, str>> = f3.borrow();
        assert_eq!(b_str, "en-US");
        assert_eq!(b_l1.as_base(), "en-US");
        assert_eq!(b_l2.as_base(), "en-US");

        // Zero-allocation heterogeneous lookup in std `BTreeSet` and pure observation view `BTreeSetView::contains`.
        let mut set3 = BTreeSet::new();
        set3.insert(f3);
        assert!(set3.contains("en-US"));
        assert!(set3.contains(ref_l1));
        assert!(set3.contains(ref_l2));
        #[cfg(feature = "alloc")]
        {
            assert!(set3.view().contains("en-US"));
            assert!(set3.view().contains(ref_l1));
            assert!(set3.view().contains(ref_l2));
        }

        // Two-layer nested refined borrowing for `CStr`.
        let c1: Subset<IsNonEmpty, &CStr> = Subset::try_from_val(c"tag").expect("non-empty");
        let c2: Subset<P1, Subset<IsNonEmpty, &CStr>> = Subset::try_from_val(c1).expect("p1");
        let c_ref1: &Subset<IsNonEmpty, CStr> = Subset::try_from_ref(c"tag").expect("non-empty");
        let c_ref2: &Subset<P1, Subset<IsNonEmpty, CStr>> =
            Subset::try_from_ref(c_ref1).expect("p1");
        let c_b1: &Subset<IsNonEmpty, CStr> = c2.borrow();
        let c_b2: &Subset<P1, Subset<IsNonEmpty, CStr>> = c2.borrow();
        assert_eq!(c_b1.as_base(), c"tag");
        assert_eq!(c_b2.as_base(), c"tag");
        let mut cset = BTreeSet::new();
        cset.insert(c2);
        assert!(cset.contains(c_ref1));
        assert!(cset.contains(c_ref2));

        // Slices of elements lacking `PureEq` and `HasView` (e.g., domain structs containing floats) still borrow `&Subset<P, [Point]>` at zero cost.
        let pts = [RawPoint(1.5, 10), RawPoint(2.5, 20)];
        let sub_pts_ref: Subset<IsNonEmpty, &[RawPoint]> =
            Subset::try_from_val(&pts[..]).expect("non-empty");
        let borrowed_sub_slice: &Subset<IsNonEmpty, [RawPoint]> = sub_pts_ref.borrow();
        assert_eq!(borrowed_sub_slice.as_base().len(), 2);
        assert_eq!(borrowed_sub_slice.as_base()[1].1, 20);
    }

    #[cfg(feature = "std")]
    #[test]
    fn std_os_str_and_path_nested_dst_subset_borrow_work() {
        use core::borrow::Borrow;
        use std::collections::HashSet;
        use std::ffi::OsStr;
        use std::path::{Path, PathBuf};

        let mut hset = HashSet::new();
        let h1: Subset<IsNonEmpty, String> =
            Subset::try_from_val(String::from("zh-CN")).expect("non-empty");
        hset.insert(h1);
        let zh_ref: &Subset<IsNonEmpty, str> = Subset::try_from_ref("zh-CN").expect("ne");
        assert!(hset.contains("zh-CN"));
        assert!(hset.contains(zh_ref));
        assert!(hset.view().contains(zh_ref));

        let os1: Subset<IsNonEmpty, &OsStr> =
            Subset::try_from_val(OsStr::new("ok")).expect("non-empty");
        let os2: Subset<P1, Subset<IsNonEmpty, &OsStr>> = Subset::try_from_val(os1).expect("p1");
        let os_ref1: &Subset<IsNonEmpty, OsStr> =
            Subset::try_from_ref(OsStr::new("ok")).expect("ne");
        let os_ref2: &Subset<P1, Subset<IsNonEmpty, OsStr>> =
            Subset::try_from_ref(os_ref1).expect("p1");
        let os_b1: &Subset<IsNonEmpty, OsStr> = os2.borrow();
        let os_b2: &Subset<P1, Subset<IsNonEmpty, OsStr>> = os2.borrow();
        assert_eq!(os_b1.as_base(), OsStr::new("ok"));
        assert_eq!(os_b2.as_base(), OsStr::new("ok"));
        let mut os_hset = HashSet::new();
        os_hset.insert(os2);
        assert!(os_hset.contains(os_ref1));
        assert!(os_hset.contains(os_ref2));

        // Single- and two-layer refined `Borrow<Path>` / `Borrow<Subset<..., Path>>` for `Path` (weak equality, without `PureEq`).
        let p1: Subset<P1, PathBuf> = Subset::try_from_val(PathBuf::from("/tmp/fy")).expect("ok");
        let p2: Subset<P2, Subset<P1, PathBuf>> = Subset::try_from_val(p1).expect("ok");
        let raw_p: &Path = p2.borrow();
        let sub_p1: &Subset<P1, Path> = p2.borrow();
        let sub_p2: &Subset<P2, Subset<P1, Path>> = p2.borrow();
        assert_eq!(raw_p, Path::new("/tmp/fy"));
        assert_eq!(sub_p1.as_base(), Path::new("/tmp/fy"));
        assert_eq!(sub_p2.as_base(), Path::new("/tmp/fy"));
    }
}
