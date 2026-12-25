//! [`BaseEq`] / [`BaseOrd`](super::BaseOrd) implementations for `std` types (`OsStr`, `HashSetView`, `HashMapView`).

use core::hash::Hash;
use std::ffi::OsStr;

use crate::pure::hash::{PureBuildHasher, PureHash};
use crate::pure::ty::HasBase;
use crate::pure::view::{HashMapView, HashSetView};

use super::{BaseEq, PureEq};

impl_same_base_ord!(OsStr);

// SAFETY: Certified by `K: Eq + Hash + PureHash` and `PureBuildHasher` on both sides, logical set equality depends only on element membership
// (the universal quantifier is completely symmetric and independent of bucket traversal order); total, side-effect-free, satisfies view strong equality, and strictly matches standard `HashSet::eq`.
unsafe impl<K, S1, S2, L, R> BaseEq<HashSetView<K, S2>, L, R> for HashSetView<K, S1>
where
    K: Eq + Hash + PureHash,
    S1: PureBuildHasher,
    S2: PureBuildHasher,
    L: ?Sized + HasBase<Base = HashSetView<K, S1>>,
    R: ?Sized + HasBase<Base = HashSetView<K, S2>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        a.len() == b.len() && a.iter().all(|k| b.contains(k))
    }
}

// SAFETY: Certified by `K: Eq + Hash + PureHash`, `PureBuildHasher` on both sides, and bidirectional `PureEq` on values, logical map equality depends only on the set of key-value pairs
// (completely independent of bucket traversal order, capacity, and random seed); total, side-effect-free, and strictly matches standard `HashMap::eq`.
unsafe impl<K, V1, V2, S1, S2, L, R> BaseEq<HashMapView<K, V2, S2>, L, R> for HashMapView<K, V1, S1>
where
    K: Eq + Hash + PureHash,
    V1: PureEq<V2>,
    V2: PureEq<V1>,
    S1: PureBuildHasher,
    S2: PureBuildHasher,
    L: ?Sized + HasBase<Base = HashMapView<K, V1, S1>>,
    R: ?Sized + HasBase<Base = HashMapView<K, V2, S2>>,
{
    #[inline]
    fn eq(lhs: &L, rhs: &R) -> bool {
        let a = lhs.as_base().as_raw();
        let b = rhs.as_base().as_raw();
        a.len() == b.len()
            && a.iter()
                .all(|(k, v1)| b.get(k).is_some_and(|v2| v1.pure_eq(v2)))
    }
}
