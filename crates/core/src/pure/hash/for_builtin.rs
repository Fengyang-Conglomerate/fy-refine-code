//! [`BaseHash`] implementations for Rust built-in types (scalars, slice/array views, and tuple views).

use core::hash::{Hash, Hasher};

use crate::pure::ty::HasBase;
use crate::pure::view::{ArrayView, SliceView, TupleView};

use super::{BaseHash, PureHash};

/// Internal transparent element hash adapter allowing `SliceView<T>` to reuse standard library `<[T] as Hash>::hash`'s length prefix and bulk-byte write path.
#[repr(transparent)]
struct PureHashElem<T>(T);

impl<T: PureHash> Hash for PureHashElem<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.pure_hash(state);
    }

    #[inline]
    fn hash_slice<H: Hasher>(data: &[Self], state: &mut H) {
        // SAFETY: `PureHashElem<T>` is `#[repr(transparent)]`, matching `T` in layout and alignment.
        let raw: &[T] =
            unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<T>(), data.len()) };
        if T::HASH_SLICE_AS_RAW_BYTES {
            let byte_len = core::mem::size_of_val(raw);
            // SAFETY: `HASH_SLICE_AS_RAW_BYTES` is `true` only for padding-free primitive integers and their transparent wrappers, so bulk byte hashing is sound.
            let bytes = unsafe { core::slice::from_raw_parts(raw.as_ptr().cast::<u8>(), byte_len) };
            state.write(bytes);
        } else {
            for item in raw {
                item.pure_hash(state);
            }
        }
    }
}

impl_scalar_base_hash!((), bool, char, str);
impl_scalar_base_hash!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);

#[inline]
fn hash_pure_slice<T: PureHash, H: Hasher>(raw: &[T], state: &mut H) {
    // SAFETY: `PureHashElem<T>` is `#[repr(transparent)]`, so slice layout and metadata match `[T]` identically.
    let wrapped: &[PureHashElem<T>] =
        unsafe { &*(core::ptr::from_ref(raw) as *const [PureHashElem<T>]) };
    wrapped.hash(state);
}

// SAFETY: Transparently reuses standard `<[T] as Hash>::hash` (including length prefix and primitive-integer bulk `write` path) via `PureHashElem<T>`;
// total, side-effect-free, and strictly call-for-call identical to standard slice/`Vec` hashing.
unsafe impl<T: PureHash, C: ?Sized + HasBase<Base = SliceView<T>>> BaseHash<C> for SliceView<T> {
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        hash_pure_slice(input.as_base().as_raw_slice(), state);
    }
}

// SAFETY: Standard `<[T; N] as Hash>::hash` delegates to `<[T] as Hash>::hash`; `hash_pure_slice` guarantees call-for-call identical sequences.
unsafe impl<T: PureHash, const N: usize, C: ?Sized + HasBase<Base = ArrayView<T, N>>> BaseHash<C>
    for ArrayView<T, N>
{
    #[inline]
    fn hash<H: Hasher>(input: &C, state: &mut H) {
        hash_pure_slice(input.as_base().as_raw_array().as_slice(), state);
    }
}

macro_rules! impl_tuple_view_hash {
    ($( ( [ $(($T:ident, $idx:tt)),* ], ($Last:ident, $last_idx:tt) ) ),+ $(,)?) => {
        $(
            // SAFETY: Calls `PureHash` on fields from left to right (supporting unsized `?Sized` trailing fields), strictly consistent with standard tuple `Hash`.
            unsafe impl<$($T: PureHash,)* $Last: ?Sized + PureHash, C: ?Sized + HasBase<Base = TupleView<($($T,)* $Last,)>>>
                BaseHash<C> for TupleView<($($T,)* $Last,)>
            {
                #[inline]
                fn hash<H: Hasher>(input: &C, state: &mut H) {
                    let raw = input.as_base().as_raw();
                    $(raw.$idx.pure_hash(state);)*
                    raw.$last_idx.pure_hash(state);
                }
            }
        )+
    };
}

impl_tuple_view_hash!(
    ([], (T0, 0)),
    ([(T0, 0)], (T1, 1)),
    ([(T0, 0), (T1, 1)], (T2, 2)),
    ([(T0, 0), (T1, 1), (T2, 2)], (T3, 3)),
    ([(T0, 0), (T1, 1), (T2, 2), (T3, 3)], (T4, 4)),
    ([(T0, 0), (T1, 1), (T2, 2), (T3, 3), (T4, 4)], (T5, 5)),
    (
        [(T0, 0), (T1, 1), (T2, 2), (T3, 3), (T4, 4), (T5, 5)],
        (T6, 6)
    ),
    (
        [
            (T0, 0),
            (T1, 1),
            (T2, 2),
            (T3, 3),
            (T4, 4),
            (T5, 5),
            (T6, 6)
        ],
        (T7, 7)
    ),
    (
        [
            (T0, 0),
            (T1, 1),
            (T2, 2),
            (T3, 3),
            (T4, 4),
            (T5, 5),
            (T6, 6),
            (T7, 7)
        ],
        (T8, 8)
    ),
    (
        [
            (T0, 0),
            (T1, 1),
            (T2, 2),
            (T3, 3),
            (T4, 4),
            (T5, 5),
            (T6, 6),
            (T7, 7),
            (T8, 8)
        ],
        (T9, 9)
    ),
    (
        [
            (T0, 0),
            (T1, 1),
            (T2, 2),
            (T3, 3),
            (T4, 4),
            (T5, 5),
            (T6, 6),
            (T7, 7),
            (T8, 8),
            (T9, 9)
        ],
        (T10, 10)
    ),
    (
        [
            (T0, 0),
            (T1, 1),
            (T2, 2),
            (T3, 3),
            (T4, 4),
            (T5, 5),
            (T6, 6),
            (T7, 7),
            (T8, 8),
            (T9, 9),
            (T10, 10)
        ],
        (T11, 11)
    ),
);
