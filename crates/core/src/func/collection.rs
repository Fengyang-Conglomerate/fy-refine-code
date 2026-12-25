//! Pure set and map query operators: wraps queries certified by `PureOrd` / `PureHash` / `PureBorrow` / `PureBuildHasher` on `BTreeSetView` and `BTreeMapView` (when `alloc` is enabled) and `HashSetView` and `HashMapView` (when `std` is enabled) into white-box [`PureFunc`] / [`Pred`](crate::pure::pred::Pred) operators.

use crate::func::wire::pair::{MapPair, UnitRight, WithRightRef};
use crate::func::wire::single::{Id, Then};
use crate::pure::func::PureFunc;
use crate::pure::pred::HasNot;
use crate::pure::ty::{HasBase, IsBase};
use crate::pure::view::HasView;

/// Base-view pure membership / key-existence query protocol supporting heterogeneous borrowed keys `Q` (certified via `PureBorrow`).
///
/// # Safety
///
/// Implementors must guarantee that queries terminate, have no side effects, do not depend on non-deterministic random seeds or memory layout, and do not read any interior mutability inside mapped values.
pub unsafe trait BaseContainsKey<Q: ?Sized>: IsBase {
    /// Checks whether the set or map contains an element/key equivalent to `key`.
    #[must_use]
    fn contains_key_base(&self, key: &Q) -> bool;
}

/// Base-view read-only lookup-by-key protocol: `RefSelf` (`&'a Self`) and lookup key `&Q` -> `Option<Self::Val>`.
///
/// # Safety
///
/// Implementors must guarantee that lookups terminate, have no side effects, depend solely on the logical key-value mapping, and strictly respect the [`HasView`] firewall on returned values.
pub unsafe trait BaseGetByKey<RefSelf, Q: ?Sized>: IsBase {
    /// Pure observation view type of the looked-up value (`&'a V::View`).
    type Val;

    /// Looks up the pure observation view of the value associated with `key`; returns `None` if absent.
    #[must_use]
    fn get_by_key_base(input: RefSelf, key: &Q) -> Option<Self::Val>;
}

/// Set/map key-membership leaf predicate: `((&Container, &Key)) -> bool` (negation: [`NotContainsKeyRef`]).
///
/// Supports `BTreeSet` / `BTreeMap` (`alloc`), `HashSet` / `HashMap` (`std`), and arbitrary nested `Subset` and smart-pointer wrappers.
#[derive(Debug)]
pub struct ContainsKeyRef(());

/// Set/map key-absence leaf predicate: `((&Container, &Key)) -> bool` (negation: [`ContainsKeyRef`]).
#[derive(Debug)]
pub struct NotContainsKeyRef(());

// SAFETY: Reduces the container to its base view via `HasView` and `HasBase`, then delegates to `BaseContainsKey`; terminating and side-effect free.
unsafe impl<'a, 'b, C: ?Sized + HasView, Q: ?Sized> PureFunc<(&'a C, &'b Q)> for ContainsKeyRef
where
    C::View: HasBase,
    <C::View as HasBase>::Base: BaseContainsKey<Q>,
{
    type Output = bool;

    #[inline]
    fn call((container, key): (&'a C, &'b Q)) -> bool {
        <<C::View as HasBase>::Base as BaseContainsKey<Q>>::contains_key_base(
            container.view().as_base(),
            key,
        )
    }
}

// SAFETY: Shares the exact input domain of `ContainsKeyRef` with strictly complementary truth values.
unsafe impl<'a, 'b, C: ?Sized + HasView, Q: ?Sized> PureFunc<(&'a C, &'b Q)> for NotContainsKeyRef
where
    C::View: HasBase,
    <C::View as HasBase>::Base: BaseContainsKey<Q>,
{
    type Output = bool;

    #[inline]
    fn call((container, key): (&'a C, &'b Q)) -> bool {
        !<<C::View as HasBase>::Base as BaseContainsKey<Q>>::contains_key_base(
            container.view().as_base(),
            key,
        )
    }
}

// SAFETY: Strictly involutive complement.
unsafe impl HasNot for ContainsKeyRef {
    type Not = NotContainsKeyRef;
}

// SAFETY: Strictly involutive complement.
unsafe impl HasNot for NotContainsKeyRef {
    type Not = ContainsKeyRef;
}

/// Map lookup-by-key pure function operator: `((&'a Map, &'b Key)) -> Option<Base::Val>` (enforces the `V: HasView` view firewall on values).
#[cfg_attr(
    feature = "alloc",
    doc = r"

Maps whose values contain interior mutability (such as `Cell<u8>`) statically forbid key lookup (`E0277`), while still permitting [`ContainsKeyRef`]:

```compile_fail,E0277
extern crate alloc;
use alloc::collections::BTreeMap;
use core::cell::Cell;
use fy_refine_core::func::collection::GetByKeyRef;
use fy_refine_core::pure::func::PureFunc;

fn reject_cell_value_get(map: &BTreeMap<u8, Cell<u8>>) {
    let _ = GetByKeyRef::call((map, &1_u8));
}
```
"
)]
#[cfg_attr(
    feature = "std",
    doc = r"

Custom impure hash builders that do not implement `PureBuildHasher` statically forbid collection queries (`E0277`):

```compile_fail,E0277
use core::hash::{BuildHasher, Hasher};
use std::collections::HashMap;
use fy_refine_core::func::collection::GetByKeyRef;
use fy_refine_core::pure::func::PureFunc;

struct ImpureBuildHasher;
struct DummyHasher;
impl Hasher for DummyHasher {
    fn finish(&self) -> u64 { 0 }
    fn write(&mut self, _: &[u8]) {}
}
impl BuildHasher for ImpureBuildHasher {
    type Hasher = DummyHasher;
    fn build_hasher(&self) -> DummyHasher { DummyHasher }
}

fn reject_impure_hasher(map: &HashMap<u8, u8, ImpureBuildHasher>) {
    let _ = GetByKeyRef::call((map, &1_u8));
}
```
"
)]
#[derive(Debug)]
pub struct GetByKeyRef(());

// SAFETY: Reduces the map to its base view via `HasView` and `HasBase`, then delegates to `BaseGetByKey`; terminating, side-effect free, and enforces the view firewall.
unsafe impl<'a, 'b, C: ?Sized + HasView, Q: ?Sized> PureFunc<(&'a C, &'b Q)> for GetByKeyRef
where
    C::View: HasBase,
    <C::View as HasBase>::Base: BaseGetByKey<&'a <C::View as HasBase>::Base, Q>,
{
    type Output = Option<
        <<C::View as HasBase>::Base as BaseGetByKey<&'a <C::View as HasBase>::Base, Q>>::Val,
    >;

    #[inline]
    fn call((container, key): (&'a C, &'b Q)) -> Self::Output {
        <<C::View as HasBase>::Base as BaseGetByKey<&'a <C::View as HasBase>::Base, Q>>::get_by_key_base(
            container.view().as_base(),
            key,
        )
    }
}

/// Combinator alias testing whether a set/map contains a nullary **by-value** constant key `K` (e.g., `Const<U8<1>>`, automatically borrowed as `&K::Output`; negation: [`NotContainsKey<K>`]).
///
/// If `K` already produces a borrowed key (e.g., `Const<StrKey>` returning `&'static str` or `&'static [u8]`), use [`ContainsKeyBorrowed<K>`].
pub type ContainsKey<K> = Then<UnitRight, Then<MapPair<Id, K>, WithRightRef<ContainsKeyRef>>>;

/// Combinator alias testing whether a set/map does not contain a nullary **by-value** constant key `K` (negation: [`ContainsKey<K>`]).
pub type NotContainsKey<K> = Then<UnitRight, Then<MapPair<Id, K>, WithRightRef<NotContainsKeyRef>>>;

/// Combinator alias looking up a map value's pure observation view by a nullary **by-value** constant key `K`.
///
/// If `K` directly produces a borrowed key (e.g., `&'static str` / `&'static [u8]`), use [`GetByKeyBorrowed<K>`].
pub type GetByKey<K> = Then<UnitRight, Then<MapPair<Id, K>, WithRightRef<GetByKeyRef>>>;

/// Combinator alias testing whether a set/map contains a nullary **borrowed** constant key `K` (e.g., `K::Output = &'static str` / `&'static [u8]` / `&'static CStr`, without adding an extra `&`; negation: [`NotContainsKeyBorrowed<K>`]).
///
/// Typical usage: zero-allocation lookup on `BTreeMap<String, V>` / `HashMap<String, V>` with `ConstVal<Value = &'static str>`, or on `BTreeMap<Vec<u8>, V>` with `ConstVal<Value = &'static [u8]>`.
pub type ContainsKeyBorrowed<K> = Then<UnitRight, Then<MapPair<Id, K>, ContainsKeyRef>>;

/// Combinator alias testing whether a set/map does not contain a nullary **borrowed** constant key `K` (negation: [`ContainsKeyBorrowed<K>`]).
pub type NotContainsKeyBorrowed<K> = Then<UnitRight, Then<MapPair<Id, K>, NotContainsKeyRef>>;

/// Combinator alias looking up a map value's pure observation view by a nullary **borrowed** constant key `K` (e.g., `K::Output = &'static str` / `&'static [u8]`).
pub type GetByKeyBorrowed<K> = Then<UnitRight, Then<MapPair<Id, K>, GetByKeyRef>>;

#[cfg(feature = "alloc")]
mod for_alloc {
    use crate::pure::cmp::PureOrd;
    use crate::pure::ty::PureBorrow;
    use crate::pure::view::{BTreeMapView, BTreeSetView, HasView};

    use super::{BaseContainsKey, BaseGetByKey};

    // SAFETY: Delegates to `BTreeSetView::contains`, guarded by `Ord + PureOrd + PureBorrow`.
    unsafe impl<T, Q> BaseContainsKey<Q> for BTreeSetView<T>
    where
        T: Ord + PureOrd + PureBorrow<Q>,
        Q: ?Sized + Ord + PureOrd,
    {
        #[inline]
        fn contains_key_base(&self, key: &Q) -> bool {
            self.contains(key)
        }
    }

    // SAFETY: Delegates to `BTreeMapView::contains_key` without touching value `V` (allowing interior mutability in `V`).
    unsafe impl<K, V, Q> BaseContainsKey<Q> for BTreeMapView<K, V>
    where
        K: Ord + PureOrd + PureBorrow<Q>,
        Q: ?Sized + Ord + PureOrd,
    {
        #[inline]
        fn contains_key_base(&self, key: &Q) -> bool {
            self.contains_key(key)
        }
    }

    // SAFETY: Delegates to `BTreeMapView::get`, strictly requiring `V: HasView` to uphold the view firewall.
    unsafe impl<'a, K, V, Q> BaseGetByKey<&'a BTreeMapView<K, V>, Q> for BTreeMapView<K, V>
    where
        K: Ord + PureOrd + PureBorrow<Q>,
        Q: ?Sized + Ord + PureOrd,
        V: HasView,
    {
        type Val = &'a V::View;

        #[inline]
        fn get_by_key_base(input: &'a BTreeMapView<K, V>, key: &Q) -> Option<&'a V::View> {
            input.get(key)
        }
    }
}

#[cfg(feature = "std")]
mod for_std {
    use core::hash::Hash;

    use crate::pure::hash::{PureBuildHasher, PureHash};
    use crate::pure::ty::PureBorrow;
    use crate::pure::view::{HasView, HashMapView, HashSetView};

    use super::{BaseContainsKey, BaseGetByKey};

    // SAFETY: Delegates to `HashSetView::contains`, guarded by `PureHash + PureBorrow + PureBuildHasher`.
    unsafe impl<K, S, Q> BaseContainsKey<Q> for HashSetView<K, S>
    where
        K: Eq + Hash + PureHash + PureBorrow<Q>,
        Q: ?Sized + Eq + Hash + PureHash,
        S: PureBuildHasher,
    {
        #[inline]
        fn contains_key_base(&self, key: &Q) -> bool {
            self.contains(key)
        }
    }

    // SAFETY: Delegates to `HashMapView::contains_key` without touching value `V` (allowing interior mutability in `V`).
    unsafe impl<K, V, S, Q> BaseContainsKey<Q> for HashMapView<K, V, S>
    where
        K: Eq + Hash + PureHash + PureBorrow<Q>,
        Q: ?Sized + Eq + Hash + PureHash,
        S: PureBuildHasher,
    {
        #[inline]
        fn contains_key_base(&self, key: &Q) -> bool {
            self.contains_key(key)
        }
    }

    // SAFETY: Delegates to `HashMapView::get`, strictly requiring `V: HasView` to uphold the view firewall.
    unsafe impl<'a, K, V, S, Q> BaseGetByKey<&'a HashMapView<K, V, S>, Q> for HashMapView<K, V, S>
    where
        K: Eq + Hash + PureHash + PureBorrow<Q>,
        Q: ?Sized + Eq + Hash + PureHash,
        S: PureBuildHasher,
        V: HasView,
    {
        type Val = &'a V::View;

        #[inline]
        fn get_by_key_base(input: &'a HashMapView<K, V, S>, key: &Q) -> Option<&'a V::View> {
            input.get(key)
        }
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use alloc::collections::{BTreeMap, BTreeSet};
    use alloc::string::String;
    use alloc::vec;
    use core::cell::Cell;

    use crate::func::branch::IsSomeAnd;
    use crate::func::cmp::Gt0;
    use crate::func::constant::{Const, ConstVal, U8};
    use crate::func::len::IsNonEmpty;
    use crate::func::subset::AsBase;
    use crate::func::wire::pair::MapPair;
    use crate::func::wire::single::{Id, Then};
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    use super::{
        ContainsKey, ContainsKeyBorrowed, ContainsKeyRef, GetByKey, GetByKeyBorrowed, GetByKeyRef,
        NotContainsKey, NotContainsKeyBorrowed,
    };

    struct HostKey;
    impl ConstVal for HostKey {
        type Value = &'static str;
        const VAL: &'static str = "host";
    }

    struct BytesKey;
    impl ConstVal for BytesKey {
        type Value = &'static [u8];
        const VAL: &'static [u8] = b"id";
    }

    #[test]
    fn btree_collection_query_ops_work() {
        type Key1Gt0 = Then<GetByKey<Const<U8<1>>>, IsSomeAnd<Gt0>>;
        type HostGt0 = Then<GetByKeyBorrowed<Const<HostKey>>, IsSomeAnd<Gt0>>;

        let mut set = BTreeSet::new();
        set.insert(1_u8);
        set.insert(3_u8);
        assert!(ContainsKeyRef::call((&set, &1_u8)));
        assert!(ContainsKey::<Const<U8<3>>>::call(&set));
        assert!(NotContainsKey::<Const<U8<2>>>::call(&set));

        let mut map = BTreeMap::new();
        map.insert(1_u8, 42_i32);
        assert_eq!(GetByKeyRef::call((&map, &1_u8)), Some(&42_i32));
        assert!(Subset::<Key1Gt0, BTreeMap<u8, i32>>::try_from_val(map).is_ok());

        // `String` key with `&'static str` constant lookup (`ContainsKeyBorrowed` / `GetByKeyBorrowed`) and `Subset<P, String>` key
        let mut smap = BTreeMap::new();
        smap.insert(String::from("host"), 8080_i32);
        assert!(ContainsKeyBorrowed::<Const<HostKey>>::call(&smap));
        assert!(!NotContainsKeyBorrowed::<Const<HostKey>>::call(&smap));
        assert_eq!(GetByKeyBorrowed::<Const<HostKey>>::call(&smap), Some(&8080));
        let sub_key: Subset<IsNonEmpty, String> =
            Subset::try_from_val(String::from("host")).expect("non-empty");
        assert!(Then::<MapPair<Id, AsBase>, ContainsKeyRef>::call((
            &smap, &sub_key
        )));
        assert!(Subset::<HostGt0, BTreeMap<String, i32>>::try_from_val(smap).is_ok());

        // `Vec<u8>` key with `&'static [u8]` constant lookup
        let mut bmap = BTreeMap::new();
        bmap.insert(vec![b'i', b'd'], 7_i32);
        assert!(ContainsKeyBorrowed::<Const<BytesKey>>::call(&bmap));
        assert_eq!(GetByKeyBorrowed::<Const<BytesKey>>::call(&bmap), Some(&7));

        // `contains_key` remains valid even when values contain `Cell`
        let mut cell_map = BTreeMap::new();
        cell_map.insert(7_u8, Cell::new(0_u8));
        assert!(ContainsKey::<Const<U8<7>>>::call(&cell_map));
    }

    #[cfg(feature = "std")]
    #[test]
    fn std_hash_collection_query_ops_work() {
        use std::collections::{HashMap, HashSet};

        type Key5Gt0 = Then<GetByKey<Const<U8<5>>>, IsSomeAnd<Gt0>>;
        type HostGt0 = Then<GetByKeyBorrowed<Const<HostKey>>, IsSomeAnd<Gt0>>;

        let mut hset = HashSet::new();
        hset.insert(9_u8);
        assert!(ContainsKey::<Const<U8<9>>>::call(&hset));
        assert!(NotContainsKey::<Const<U8<8>>>::call(&hset));

        let mut hmap = HashMap::new();
        hmap.insert(5_u8, 100_i32);
        assert!(Subset::<Key5Gt0, HashMap<u8, i32>>::try_from_val(hmap).is_ok());

        let mut shmap = HashMap::new();
        shmap.insert(String::from("host"), 443_i32);
        assert!(ContainsKeyBorrowed::<Const<HostKey>>::call(&shmap));
        assert!(Subset::<HostGt0, HashMap<String, i32>>::try_from_val(shmap).is_ok());
    }
}
