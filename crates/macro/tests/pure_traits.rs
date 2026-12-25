//! Integration tests for `#[derive(PureDrop, PureClone, PureEq, PureOrd, PureHash)]`:
//! verifies strict consistency between transparent views and standard library
//! `Clone`/`Eq`/`Ord`/`Hash`, consistent skipping of `opaque` fields, automatic unlocking of
//! `Clone`/`Eq`/`Ord`/`Hash` on `Subset` with `BTreeSet`/`HashSet` lookup compatibility, and
//! conditional generic propagation.

extern crate fy_refine_core as fy_refine;

use core::cell::Cell;
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};
use std::collections::{BTreeSet, HashSet};

use fy_refine_core::func::branch::MatchOnly;
use fy_refine_core::func::cmp::Gt0;
use fy_refine_core::func::logic::True;
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::wire::single::{Always, Then};
use fy_refine_core::pure::cmp::{PureEq, PureOrd};
use fy_refine_core::pure::hash::PureHash;
use fy_refine_core::pure::ty::{PureClone, PureDrop};
use fy_refine_core::pure::variant::{On, OnCheck};
use fy_refine_core::subset::Subset;
use fy_refine_macro::{PureClone, PureDrop, PureEq, PureHash, PureOrd, PureView};

/// Hash writer recorder: logs every written byte slice to verify that `T::hash` and
/// `Subset<P, T>::hash` match byte-for-byte.
#[derive(Default)]
struct RecordingHasher {
    log: Vec<Vec<u8>>,
}

impl Hasher for RecordingHasher {
    fn finish(&self) -> u64 {
        0
    }

    fn write(&mut self, bytes: &[u8]) {
        self.log.push(bytes.to_vec());
    }
}

fn hash_seq<T: Hash>(v: &T) -> Vec<Vec<u8>> {
    let mut h = RecordingHasher::default();
    v.hash(&mut h);
    h.log
}

/// Named struct with an `opaque` `Cell` cache, automatically deriving consistent
/// `PureDrop`/`PureClone`/`PureEq`/`PureOrd`/`PureHash`.
#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub struct Account {
    /// Account ID.
    pub id: i32,
    /// Account name.
    pub name: String,
    /// Local lookup hit counter (excluded from view, equality, ordering, and hashing, while still
    /// participating in `PureDrop` / `PureClone`).
    #[refine(opaque)]
    pub hits: Cell<u32>,
}

/// Tuple struct with an `opaque` field.
#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub struct Score(pub i32, #[refine(opaque)] pub Cell<u8>);

/// Unit struct.
#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub struct UnitKey;

/// Generic wrapper struct (verifying separation of conditional `Clone` vs. `PureClone` bounds).
#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub struct GenericBox<T>(pub T);

/// Mixed multi-variant enum (with a whole-variant `opaque` variant and a named variant with an
/// `opaque` field).
#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub enum Item {
    /// Empty item.
    Empty,
    /// Numeric item.
    Num(i32),
    /// Named item (shielding the `cache` field).
    Named {
        /// Key.
        key: String,
        /// Shielded cache.
        #[refine(opaque)]
        cache: Cell<u8>,
    },
    /// Whole-variant `opaque` item (participates in eq/ord/hash by discriminant only).
    #[refine(opaque)]
    OpaqueTag(Cell<u8>),
}

/// Single-variant enum for full purity-contract testing.
#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub enum SingleItem {
    /// Sole variant.
    One(u8),
}

/// 0-variant uninhabited enum.
#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub enum EmptyEnum {}

#[test]
fn struct_pure_traits_opaque_consistency_and_collections_work() {
    type PosId = Then<account::Id, Gt0>;

    let a1 = Account {
        id: 10,
        name: String::from("alice"),
        hits: Cell::new(1),
    };
    let a2 = Account {
        id: 10,
        name: String::from("alice"),
        hits: Cell::new(999),
    };
    let a3 = Account {
        id: 20,
        name: String::from("bob"),
        hits: Cell::new(0),
    };

    // Differing `opaque` fields still compare equal, order identically, and produce identical hash
    // streams; differing non-`opaque` fields compare unequal and hash differently
    assert_eq!(a1, a2);
    assert!(a1.pure_eq(&a2));
    assert_ne!(a1, a3);
    assert!(!a1.pure_eq(&a3));
    assert_eq!(a1.cmp(&a2), Ordering::Equal);
    assert_eq!(a1.pure_cmp(&a2), Ordering::Equal);
    assert_eq!(hash_seq(&a1), hash_seq(&a2));
    assert_ne!(hash_seq(&a1), hash_seq(&a3));
    assert_eq!(a1.cmp(&a3), Ordering::Less);

    // `Subset` automatically unlocks `Clone` / `Eq` / `Ord` / `Hash` and supports zero-allocation
    // `BTreeSet` / `HashSet` lookups via `Borrow<Account>`
    let sub1 = Subset::<PosId, Account>::try_from_val(a1.clone()).expect("id > 0");
    let sub1_clone = sub1.clone();
    assert_eq!(sub1, sub1_clone);
    assert_eq!(hash_seq(&sub1), hash_seq(&a2));

    let sub3 = Subset::<PosId, Account>::try_from_val(a3).expect("id > 0");
    // `hits: Cell<u32>` is excluded from `PureEq`/`PureOrd`/`PureHash` via `#[refine(opaque)]`, so
    // key ordering and hashing are strictly immutable.
    #[allow(clippy::mutable_key_type)]
    let mut btree: BTreeSet<Subset<PosId, Account>> = BTreeSet::new();
    btree.insert(sub1.clone());
    btree.insert(sub3);
    assert!(btree.contains(&a2));

    #[allow(clippy::mutable_key_type)]
    let mut hset: HashSet<Subset<PosId, Account>> = HashSet::new();
    hset.insert(sub1);
    assert!(hset.contains(&a2));

    // Tuple struct and unit struct
    let s1 = Subset::<Then<Proj<0>, Gt0>, Score>::try_from_val(Score(5, Cell::new(1))).expect("ok");
    let s2 = Score(5, Cell::new(2));
    let s3 = Score(6, Cell::new(1));
    assert_eq!(s1, s2);
    assert!(s1.pure_eq(&s2));
    assert_ne!(s1, s3);
    assert!(!s1.pure_eq(&s3));
    assert_eq!(hash_seq(&s1), hash_seq(&s2));
    assert_ne!(hash_seq(&s1), hash_seq(&s3));

    let u1 = UnitKey;
    let u2 = u1.clone();
    assert_eq!(u1, u2);
    assert_eq!(u1.cmp(&u2), Ordering::Equal);
}

#[test]
fn enum_pure_traits_ordering_hash_and_subset_unlock_work() {
    type ItemRule = MatchOnly<(
        On<item::Empty, Always<True>>,
        On<item::Num, Then<Proj<0>, Gt0>>,
        On<item::Named, Always<True>>,
        OnCheck<item::OpaqueTag, Always<True>>,
    )>;

    let e0 = Item::Empty;
    let e1 = Item::Num(1);
    let e2 = Item::Num(5);
    let e3_a = Item::Named {
        key: String::from("k"),
        cache: Cell::new(1),
    };
    let e3_b = Item::Named {
        key: String::from("k"),
        cache: Cell::new(9),
    };
    let e3_c = Item::Named {
        key: String::from("m"),
        cache: Cell::new(1),
    };
    let e4_a = Item::OpaqueTag(Cell::new(10));
    let e4_b = Item::OpaqueTag(Cell::new(20));

    // Strictly increasing variant declaration order:
    // `Empty < Num(1) < Num(5) < Named("k") < Named("m") < OpaqueTag`
    assert!(e0 < e1);
    assert!(e1 < e2);
    assert!(e2 < e3_a);
    assert!(e3_a < e3_c);
    assert!(e3_c < e4_a);

    // Differing non-`opaque` fields within a variant compare unequal and hash differently;
    // distinct variants are likewise distinguished
    assert_ne!(e1, e2);
    assert!(!e1.pure_eq(&e2));
    assert_ne!(hash_seq(&e1), hash_seq(&e2));
    assert_ne!(e3_a, e3_c);
    assert!(!e3_a.pure_eq(&e3_c));
    assert_ne!(hash_seq(&e3_a), hash_seq(&e3_c));
    assert_ne!(hash_seq(&e0), hash_seq(&e1));

    // `Named` ignores `cache`; `OpaqueTag` ignores the entire `Cell` payload
    assert_eq!(e3_a, e3_b);
    assert!(e3_a.pure_eq(&e3_b));
    assert_eq!(e3_a.cmp(&e3_b), Ordering::Equal);
    assert_eq!(hash_seq(&e3_a), hash_seq(&e3_b));

    assert_eq!(e4_a, e4_b);
    assert!(e4_a.pure_eq(&e4_b));
    assert_eq!(e4_a.cmp(&e4_b), Ordering::Equal);
    assert_eq!(hash_seq(&e4_a), hash_seq(&e4_b));

    // `Subset` unlocks `Clone` / `Eq` / `Ord` / `Hash` and `HashSet` lookups
    let sub_named = Subset::<ItemRule, Item>::try_from_val(e3_a).expect("ok");
    let sub_opaque = Subset::<ItemRule, Item>::try_from_val(e4_a).expect("ok");
    // All interior-mutable fields/variants are excluded from equality and hashing via
    // `#[refine(opaque)]`.
    #[allow(clippy::mutable_key_type)]
    let mut set: HashSet<Subset<ItemRule, Item>> = HashSet::new();
    set.insert(sub_named.clone());
    set.insert(sub_opaque);
    assert!(set.contains(&e3_b));
    assert!(set.contains(&e4_b));

    // Purity contract checks for single-variant and 0-variant enums
    let o1 = SingleItem::One(3);
    let o2 = SingleItem::One(7);
    assert!(o1 < o2);
    assert_ne!(o1, o2);
    assert!(!o1.pure_eq(&o2));
    assert_ne!(hash_seq(&o1), hash_seq(&o2));
    assert_eq!(o1.clone(), SingleItem::One(3));

    assert_all_pure::<EmptyEnum>();
    assert_all_pure::<SingleItem>();
    assert_all_pure::<GenericBox<i32>>();
}

fn assert_all_pure<T: PureDrop + PureClone + PureEq + PureOrd + PureHash>() {}

#[test]
fn generic_clone_works_even_when_inner_is_not_pure_clone() {
    #[derive(Clone, PartialEq, Eq, Debug)]
    struct OrdinaryClone(u8);

    // `GenericBox<OrdinaryClone>` still supports `Clone` safely (without implementing `PureClone`)
    let b = GenericBox(OrdinaryClone(7));
    assert_eq!(b.clone().0, OrdinaryClone(7));
}
