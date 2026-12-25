//! Transparent forwarding of standard-library [`Hash`] for [`Subset<P, T>`], including bulk raw-byte `hash_slice` alignment for primitive integer slices.

use core::hash::{Hash, Hasher};

use crate::pure::hash::PureHash;
use crate::pure::pred::PredOnView;
use crate::pure::view::HasView;

use super::Subset;

impl<P: PredOnView<T>, T: ?Sized + HasView> Hash for Subset<P, T>
where
    Self: PureHash,
{
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.pure_hash(state);
    }

    #[inline]
    fn hash_slice<H: Hasher>(data: &[Self], state: &mut H)
    where
        Self: Sized,
    {
        if Self::HASH_SLICE_AS_RAW_BYTES {
            let byte_len = core::mem::size_of_val(data);
            // SAFETY: `HASH_SLICE_AS_RAW_BYTES` is `true` only for padding-free primitive integers and their transparent wrappers, so the total byte length matches the raw slice.
            let bytes =
                unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
            state.write(bytes);
        } else {
            for item in data {
                item.pure_hash(state);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::vec::Vec;
    use core::cmp::Reverse;
    use core::hash::{Hash, Hasher};
    use core::marker::PhantomData;
    use core::num::NonZeroU16;

    use crate::func::cmp::Gt0;
    use crate::func::len::IsNonEmpty;
    use crate::func::logic::True;
    use crate::func::wire::single::Always;
    use crate::pure::cmp::BaseEq;
    use crate::pure::func::PureFunc;
    use crate::pure::hash::{BaseHash, PureHash};
    use crate::pure::pred::{AutoNot, PredOnView};
    use crate::pure::ty::{HasBase, IsBase};
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    type P1 = Always<True>;
    type P2 = Always<True>;
    type P3 = Always<True>;

    #[derive(Default, PartialEq, Eq, Debug)]
    struct CallLogHasher {
        calls: Vec<Vec<u8>>,
    }

    impl Hasher for CallLogHasher {
        fn finish(&self) -> u64 {
            0
        }

        fn write(&mut self, bytes: &[u8]) {
            self.calls.push(bytes.to_vec());
        }
    }

    fn record_hash<T: ?Sized + Hash>(val: &T) -> Vec<Vec<u8>> {
        let mut h = CallLogHasher::default();
        val.hash(&mut h);
        h.calls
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
    // SAFETY: Bitwise check excluding `NaN` and `-0.0`.
    unsafe impl<'a> PureFunc<&'a RawFloat> for IsCanon {
        type Output = bool;
        fn call(x: &'a RawFloat) -> bool {
            !x.0.is_nan() && x.0.to_bits() != (-0.0_f32).to_bits()
        }
    }

    struct IsPos;
    impl AutoNot for IsPos {}
    // SAFETY: Checks positivity only over canonical float subsets.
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

    // SAFETY: `to_bits().hash(state)` always terminates with no side effects and is strictly congruent with bitwise equality.
    unsafe impl<C: ?Sized + HasCanonFloat> BaseHash<C> for RawFloat {
        fn hash<H: Hasher>(input: &C, state: &mut H) {
            input.as_base().0.to_bits().hash(state);
        }
    }

    const fn assert_pure_hash<T: ?Sized + PureHash>() {}

    #[test]
    fn builtins_cross_layer_hash_call_sequence_and_subset_unlock_work() {
        assert_pure_hash::<u8>();
        assert_pure_hash::<str>();
        assert_pure_hash::<[u8]>();
        assert_pure_hash::<[NonZeroU16; 4]>();
        assert_pure_hash::<&str>();
        assert_pure_hash::<Reverse<i64>>();
        assert_pure_hash::<(u32, &str, Reverse<u8>)>();
        assert_pure_hash::<PhantomData<*mut u8>>();

        let s1: Subset<Gt0, u32> = Subset::try_from_val(42_u32).expect("42 > 0");
        let s2: Subset<P2, u32> = Subset::try_from_val(42_u32).expect("ok");
        let s1_for_nest: Subset<Gt0, u32> = Subset::try_from_val(42_u32).expect("42 > 0");
        let nested: Subset<P3, Subset<Gt0, u32>> = Subset::try_from_val(s1_for_nest).expect("ok");

        let expected_u32 = record_hash(&42_u32);
        assert_eq!(record_hash(&s1), expected_u32);
        assert_eq!(record_hash(&s2), expected_u32);
        assert_eq!(record_hash(&nested), expected_u32);

        // DST `str` and `[u8]` (including bulk `u8::hash_slice`) produce the exact same call sequence as raw references.
        let sub_str: &Subset<IsNonEmpty, str> =
            Subset::try_from_ref("fy-refine").expect("non-empty");
        assert_eq!(record_hash(sub_str), record_hash("fy-refine"));

        let raw_bytes: &[u8] = b"batch-hash-slice";
        let sub_bytes: &Subset<IsNonEmpty, [u8]> =
            Subset::try_from_ref(raw_bytes).expect("non-empty");
        assert_eq!(record_hash(sub_bytes), record_hash(raw_bytes));

        let sub_u8_arr: [Subset<P1, u8>; 4] = [
            Subset::try_from_val(1_u8).expect("ok"),
            Subset::try_from_val(2_u8).expect("ok"),
            Subset::try_from_val(3_u8).expect("ok"),
            Subset::try_from_val(4_u8).expect("ok"),
        ];
        assert_eq!(
            record_hash(&sub_u8_arr[..]),
            record_hash(&[1_u8, 2, 3, 4][..])
        );

        // Once tier-1 `CanonFloat` unlocks `BaseHash`, tier-2 `PosCanonFloat` inherits it with identical hash call sequence.
        assert_pure_hash::<CanonFloat>();
        assert_pure_hash::<PosCanonFloat>();
        let cf: CanonFloat = CanonFloat::try_from_val(RawFloat(2.5)).expect("canon");
        let cf_inner: CanonFloat = CanonFloat::try_from_val(RawFloat(2.5)).expect("canon");
        let pcf: PosCanonFloat = Subset::try_from_val(cf_inner).expect("pos");
        assert_eq!(record_hash(&cf), record_hash(&pcf));
    }

    #[test]
    fn all_view_wrappers_and_manually_drop_match_std_hash_call_sequence() {
        use core::mem::ManuallyDrop;
        use core::num::{Saturating, Wrapping};
        use core::ops::Bound;

        fn assert_std_hash_matches<T: ?Sized + Hash + HasView>(val: &T)
        where
            Subset<P1, T>: PureHash,
        {
            let Ok(sub) = Subset::<P1, T>::try_from_ref(val) else {
                unreachable!("Always<True> always succeeds");
            };
            assert_eq!(record_hash(sub), record_hash(val));
        }

        // Standard library hashes `[ManuallyDrop<u32>]` element-by-element; must not take the raw-byte bulk path.
        let md_arr = [ManuallyDrop::new(1_u32), ManuallyDrop::new(2_u32)];
        assert_std_hash_matches(md_arr.as_slice());
        assert_std_hash_matches(&md_arr);

        assert_std_hash_matches(&Some(42_u32));
        assert_std_hash_matches(&None::<u32>);
        assert_std_hash_matches(&Ok::<u32, i16>(7));
        assert_std_hash_matches(&Err::<u32, i16>(-3));
        assert_std_hash_matches(&Bound::Included(5_u8));
        assert_std_hash_matches(&Bound::Excluded(5_u8));
        assert_std_hash_matches(&Bound::<u8>::Unbounded);
        assert_std_hash_matches(&(1_u16..10));
        assert_std_hash_matches(&(1_u16..=10));
        let mut exhausted = 1_u16..=1;
        let _ = exhausted.next();
        assert_std_hash_matches(&exhausted);
        assert_std_hash_matches(&(5_u16..));
        assert_std_hash_matches(&(..5_u16));
        assert_std_hash_matches(&(..=5_u16));
        assert_std_hash_matches(&Reverse(99_u32));
        assert_std_hash_matches(&Wrapping(-7_i32));
        assert_std_hash_matches(&Saturating(13_u16));
        assert_std_hash_matches(&(1_u8, -2_i32, "fy"));

        #[cfg(feature = "alloc")]
        {
            use alloc::collections::{BTreeMap, BTreeSet, LinkedList, VecDeque};

            let mut dq_wrap: VecDeque<u32> = VecDeque::with_capacity(4);
            dq_wrap.push_back(9);
            dq_wrap.push_back(9);
            dq_wrap.push_back(1);
            let _ = dq_wrap.pop_front();
            let _ = dq_wrap.pop_front();
            dq_wrap.push_back(2);
            dq_wrap.push_back(3);
            assert_std_hash_matches(&dq_wrap);

            let list: LinkedList<u32> = [10, 20, 30].into_iter().collect();
            assert_std_hash_matches(&list);

            let bset: BTreeSet<u32> = [3, 1, 2].into_iter().collect();
            assert_std_hash_matches(&bset);

            let bmap: BTreeMap<u32, i16> = [(1, -1), (2, 4)].into_iter().collect();
            assert_std_hash_matches(&bmap);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn std_hashset_integration_and_borrow_lookup_work() {
        use core::mem::ManuallyDrop;
        use std::boxed::Box;
        use std::collections::HashSet;
        use std::string::String;

        let s1: Subset<Gt0, u32> = Subset::try_from_val(10_u32).expect("10 > 0");
        let s2: Subset<Gt0, u32> = Subset::try_from_val(20_u32).expect("20 > 0");
        let mut int_set = HashSet::new();
        int_set.insert(s1);
        int_set.insert(s2);
        assert!(int_set.contains(&10_u32));
        assert!(!int_set.contains(&99_u32));

        // `#[fundamental]` `Box<str>` and `String` support zero-allocation `Borrow<str>` lookup directly with `"fy"`.
        let sub_box: Subset<IsNonEmpty, Box<str>> =
            Subset::try_from_val(Box::<str>::from("fy")).expect("non-empty");
        let mut box_set = HashSet::new();
        box_set.insert(sub_box);
        assert!(box_set.contains(&Box::<str>::from("fy")));
        assert!(box_set.contains("fy"));

        let sub_string: Subset<IsNonEmpty, String> =
            Subset::try_from_val(String::from("zero-alloc")).expect("non-empty");
        let mut str_set = HashSet::new();
        str_set.insert(sub_string);
        assert!(str_set.contains("zero-alloc"));

        // `Vec<u32>` bulk-hashes identically to std `Vec<u32>` via `SliceView<u32>` and supports zero-allocation `Borrow<[u32]>` lookup.
        let sub_vec: Subset<IsNonEmpty, Vec<u32>> =
            Subset::try_from_val(alloc::vec![10_u32, 20, 30]).expect("non-empty");
        let mut vec_set = HashSet::new();
        vec_set.insert(sub_vec);
        assert!(vec_set.contains(&alloc::vec![10_u32, 20, 30]));
        assert!(vec_set.contains(&[10_u32, 20, 30][..]));

        // `Vec<ManuallyDrop<u32>>` matches bare `Vec` / slice lookup inside `HashSet`.
        let sub_md_vec: Subset<IsNonEmpty, Vec<ManuallyDrop<u32>>> =
            Subset::try_from_val(alloc::vec![ManuallyDrop::new(7), ManuallyDrop::new(8)])
                .expect("non-empty");
        let mut md_set = HashSet::new();
        md_set.insert(sub_md_vec);
        assert!(md_set.contains(&alloc::vec![ManuallyDrop::new(7), ManuallyDrop::new(8)]));
        assert!(md_set.contains(&[ManuallyDrop::new(7), ManuallyDrop::new(8)][..]));

        // Tier-2 unlocked float subset works in std `HashSet` with `Borrow<CanonFloat>` lookup.
        let c_inner: CanonFloat = CanonFloat::try_from_val(RawFloat(3.5)).expect("canon");
        let p_elem: PosCanonFloat = Subset::try_from_val(c_inner).expect("pos");
        let lookup: CanonFloat = CanonFloat::try_from_val(RawFloat(3.5)).expect("canon");

        let mut float_set = HashSet::new();
        float_set.insert(p_elem);
        assert!(float_set.contains(&lookup));
    }
}
