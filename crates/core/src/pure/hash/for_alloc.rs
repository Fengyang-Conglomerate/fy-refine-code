//! [`BaseHash`] implementations for `alloc` container views (`DequeView`, `ListView`, `BTreeSetView`, `BTreeMapView`).
//!
//! Forwards standard library `Hasher::write_length_prefix(len)` (Tracking Issue `#96762`) with zero loop overhead via `<[T] as Hash>::hash` on a zero-sized no-op slice `&[EmptyPrefixElem]`,
//! matching the standard library at zero cost on stable Rust and staying 100% call-for-call consistent even when a custom prefix-free `Hasher` overrides `write_length_prefix`.

use core::hash::{Hash, Hasher};
use core::ptr::NonNull;

use crate::pure::cmp::PureOrd;
use crate::pure::ty::HasBase;
use crate::pure::view::{BTreeMapView, BTreeSetView, DequeView, ListView};

use super::{BaseHash, PureHash};

/// Zero-sized no-op hashing helper element: `hash_slice` is a no-op, so `<[EmptyPrefixElem] as Hash>::hash`
/// invokes `state.write_length_prefix(len)` once with the loop completely eliminated at compile time.
struct EmptyPrefixElem;

impl Hash for EmptyPrefixElem {
    #[inline]
    fn hash<H: Hasher>(&self, _state: &mut H) {}

    #[inline]
    fn hash_slice<H: Hasher>(_data: &[Self], _state: &mut H) {}
}

#[inline]
fn write_len_prefix<H: Hasher>(len: usize, state: &mut H) {
    // SAFETY: `EmptyPrefixElem` is zero-sized (`size_of == 0`, `align_of == 1`), so its total byte span is `0 <= isize::MAX` for any `len: usize`;
    // combined with a non-null aligned `NonNull::dangling()` pointer, all preconditions of `core::slice::from_raw_parts` are satisfied.
    let slice: &[EmptyPrefixElem] = unsafe {
        core::slice::from_raw_parts(NonNull::<EmptyPrefixElem>::dangling().as_ptr(), len)
    };
    Hash::hash(slice, state);
}

// SAFETY: Forwards `Hasher::write_length_prefix(len)` via `write_len_prefix` and hashes elements in logical order via `pure_hash`,
// strictly matching `alloc::collections::VecDeque::hash` call-for-call while hiding ring-buffer splits (`as_slices()`).
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = DequeView<T>>> BaseHash<C> for DequeView<T> {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let d = input.as_base().as_raw();
        write_len_prefix(d.len(), state);
        for elem in d {
            elem.pure_hash(state);
        }
    }
}

// SAFETY: Forwards `write_length_prefix(len)` and hashes elements in logical list order via `pure_hash`, matching `alloc::collections::LinkedList::hash` call-for-call.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = ListView<T>>> BaseHash<C> for ListView<T> {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let list = input.as_base().as_raw();
        write_len_prefix(list.len(), state);
        for elem in list {
            elem.pure_hash(state);
        }
    }
}

// SAFETY: When `T: Ord + PureOrd + PureHash`, the `BTreeSet` tree order is uniquely determined by the certified strict total order;
// the emitted call sequence matches `alloc::collections::BTreeSet::hash` call-for-call.
unsafe impl<T: Ord + PureOrd + PureHash, C: ?Sized + HasBase<Base = BTreeSetView<T>>> BaseHash<C>
    for BTreeSetView<T>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let set = input.as_base().as_raw();
        write_len_prefix(set.len(), state);
        for elem in set {
            elem.pure_hash(state);
        }
    }
}

// SAFETY: When `K: Ord + PureOrd + PureHash` and `V: PureHash` (`PureHash` already implies `PureEq`), the `BTreeMap` key order is uniquely determined;
// the emitted call sequence matches `alloc::collections::BTreeMap::hash` call-for-call.
unsafe impl<
    K: Ord + PureOrd + PureHash,
    V: PureHash,
    C: ?Sized + HasBase<Base = BTreeMapView<K, V>>,
> BaseHash<C> for BTreeMapView<K, V>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        let map = input.as_base().as_raw();
        write_len_prefix(map.len(), state);
        for (k, v) in map {
            k.pure_hash(state);
            v.pure_hash(state);
        }
    }
}
