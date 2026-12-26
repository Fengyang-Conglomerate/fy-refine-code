//! [`BaseEq`] / [`BaseOrd`] implementations for `alloc` container pure views (`DequeView`, `ListView`, `BTreeSetView`, `BTreeMapView`).

use core::cmp::Ordering;

use crate::pure::ty::HasBase;
use crate::pure::view::{BTreeMapView, BTreeSetView, DequeView, ListView};

use super::{BaseEq, BaseOrd, PureEq, PureOrd};

// SAFETY: `DequeView` compares elements in logical order (ignoring ring-buffer capacity and physical segments `as_slices()`); total and satisfies strong equality.
unsafe impl<T, U, L, R> BaseEq<DequeView<U>, L, R> for DequeView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = DequeView<T>>,
    R: ?Sized + HasBase<Base = DequeView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.pure_eq(y))
    }
}

// SAFETY: Lexicographical comparison in logical order, strictly consistent with `BaseEq`.
unsafe impl<T, U, L, R> BaseOrd<DequeView<U>, L, R> for DequeView<T>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = DequeView<T>>,
    R: ?Sized + HasBase<Base = DequeView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.pure_cmp(y);
            if ord.is_ne() {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }
}

// SAFETY: `ListView` compares elements in logical node order; total and side-effect-free.
unsafe impl<T, U, L, R> BaseEq<ListView<U>, L, R> for ListView<T>
where
    T: PureEq<U>,
    U: PureEq<T>,
    L: ?Sized + HasBase<Base = ListView<T>>,
    R: ?Sized + HasBase<Base = ListView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.pure_eq(y))
    }
}

// SAFETY: Lexicographical comparison in logical node order, strictly consistent with `BaseEq`.
unsafe impl<T, U, L, R> BaseOrd<ListView<U>, L, R> for ListView<T>
where
    T: PureOrd<U>,
    U: PureOrd<T>,
    L: ?Sized + HasBase<Base = ListView<T>>,
    R: ?Sized + HasBase<Base = ListView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.pure_cmp(y);
            if ord.is_ne() {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }
}

// SAFETY: When `T`/`U` both satisfy `Ord + PureOrd` and bidirectional order-preserving `PureOrd`, both ordered sets are sorted in aligned strictly ascending order without multi-representation collapsing;
// element-wise comparison satisfies both same-type single-representation strong equality and cross-type value-preserving equality such as `BTreeSet<Subset<P, T>>` vs. `BTreeSet<T>`.
unsafe impl<T, U, L, R> BaseEq<BTreeSetView<U>, L, R> for BTreeSetView<T>
where
    T: Ord + PureOrd + PureOrd<U>,
    U: Ord + PureOrd + PureOrd<T>,
    L: ?Sized + HasBase<Base = BTreeSetView<T>>,
    R: ?Sized + HasBase<Base = BTreeSetView<U>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.pure_eq(y))
    }
}

// SAFETY: Cross-type lexicographical comparison over strictly ascending element sequences is strictly consistent with `BaseEq`.
unsafe impl<T, U, L, R> BaseOrd<BTreeSetView<U>, L, R> for BTreeSetView<T>
where
    T: Ord + PureOrd + PureOrd<U>,
    U: Ord + PureOrd + PureOrd<T>,
    L: ?Sized + HasBase<Base = BTreeSetView<T>>,
    R: ?Sized + HasBase<Base = BTreeSetView<U>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        for (x, y) in a.iter().zip(b.iter()) {
            let ord = x.pure_cmp(y);
            if ord.is_ne() {
                return ord;
            }
        }
        a.len().cmp(&b.len())
    }
}

// SAFETY: When `K1` and `K2` satisfy `Ord + PureOrd` with order-preserving bidirectional `PureOrd` and `V1`/`V2` satisfy bidirectional `PureEq`, both ordered maps are sorted in key-aligned ascending order;
// entry-wise comparison satisfies both same-type strong equality and cross-type value-preserving isomorphic equality.
unsafe impl<K1, V1, K2, V2, L, R> BaseEq<BTreeMapView<K2, V2>, L, R> for BTreeMapView<K1, V1>
where
    K1: Ord + PureOrd + PureOrd<K2>,
    K2: Ord + PureOrd + PureOrd<K1>,
    V1: PureEq<V2>,
    V2: PureEq<V1>,
    L: ?Sized + HasBase<Base = BTreeMapView<K1, V1>>,
    R: ?Sized + HasBase<Base = BTreeMapView<K2, V2>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|((k1, v1), (k2, v2))| k1.pure_eq(k2) && v1.pure_eq(v2))
    }
}

// SAFETY: When `K1`/`K2` satisfy `Ord + PureOrd` and both keys and `V1`/`V2` satisfy bidirectional `PureOrd`, cross-type lexicographical comparison over sorted key-value sequences is strictly consistent with `BaseEq`.
unsafe impl<K1, V1, K2, V2, L, R> BaseOrd<BTreeMapView<K2, V2>, L, R> for BTreeMapView<K1, V1>
where
    K1: Ord + PureOrd + PureOrd<K2>,
    K2: Ord + PureOrd + PureOrd<K1>,
    V1: PureOrd<V2>,
    V2: PureOrd<V1>,
    L: ?Sized + HasBase<Base = BTreeMapView<K1, V1>>,
    R: ?Sized + HasBase<Base = BTreeMapView<K2, V2>>,
{
    #[inline]
    fn cmp(lhs: &L, rhs: &R) -> Ordering {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        for ((k1, v1), (k2, v2)) in a.iter().zip(b.iter()) {
            let k_ord = k1.pure_cmp(k2);
            if k_ord.is_ne() {
                return k_ord;
            }
            let v_ord = v1.pure_cmp(v2);
            if v_ord.is_ne() {
                return v_ord;
            }
        }
        a.len().cmp(&b.len())
    }
}
