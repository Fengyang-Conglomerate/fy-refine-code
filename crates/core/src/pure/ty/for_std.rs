//! [`IsBase`], [`PureDrop`], [`PureClone`], [`PureBorrow`], and [`PureToOwned`] implementations for `std` types (`OsStr`/`Path`, `HashSet`/`HashMap`, `Mutex`/`RwLock`/`OnceLock`, etc.).

use std::boxed::Box;
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};

use super::{IsBase, PureBorrow, PureClone, PureDrop, PureToOwned};

impl_drop_only_unsized_leaves!(OsStr, Path);
impl_pure_leaves!(
    OsString,
    PathBuf,
    std::hash::RandomState,
    std::hash::DefaultHasher
);
impl_unsized_drop_wrappers!(Mutex, RwLock);

// SAFETY: Both `OsString::borrow` and `PathBuf::borrow` return the corresponding slice reference directly; total, side-effect-free, and semantically consistent.
unsafe impl PureBorrow<OsStr> for OsString {}
// SAFETY: Same as above.
unsafe impl PureBorrow<Path> for PathBuf {}

// SAFETY: `OsStr::to_owned` / `Path::to_owned` copy the underlying `OsStr` buffer verbatim into `OsString` / `PathBuf` (without case or slash normalization);
// `OsString::View == OsStr` and `PathBuf::View == PathView == Path::View`, faithfully deriving `HasView` and `PureClone` for `Cow<'_, OsStr>` / `Cow<'_, Path>`.
unsafe impl PureToOwned for OsStr {}
// SAFETY: Same as above.
unsafe impl PureToOwned for Path {}

// SAFETY: Cloning allocates a fresh heap block and copies the byte slice; total, side-effect-free, and observationally faithful.
unsafe impl PureClone for Box<OsStr> {}
// SAFETY: Same as above.
unsafe impl PureClone for Box<Path> {}

impl<T> IsBase for OnceLock<T> {}
// SAFETY: Dropping by value drops the initialized `T: PureDrop`.
unsafe impl<T: PureDrop> PureDrop for OnceLock<T> {}
// SAFETY: `OnceLock<T>::clone` reads the initialized value and calls `T::clone` without deadlock or panic risk, and exposes no `HasView` surface.
unsafe impl<T: PureClone> PureClone for OnceLock<T> {}

impl<K, S> IsBase for HashSet<K, S> {}
impl<K, V, S> IsBase for HashMap<K, V, S> {}
// SAFETY: Dropping hash sets/maps drops all keys/values and `S` and frees bucket memory; cloning faithfully copies all elements and `S` (`HashSetView`/`HashMapView` physically hide bucket order and capacity).
unsafe impl<K: PureDrop, S: PureDrop> PureDrop for HashSet<K, S> {}
// SAFETY: Same as above.
unsafe impl<K: PureClone, S: PureClone> PureClone for HashSet<K, S> {}
// SAFETY: Same as above.
unsafe impl<K: PureDrop, V: PureDrop, S: PureDrop> PureDrop for HashMap<K, V, S> {}
// SAFETY: Same as above.
unsafe impl<K: PureClone, V: PureClone, S: PureClone> PureClone for HashMap<K, V, S> {}

#[cfg(test)]
mod tests {
    use core::cell::Cell;
    use core::hash::BuildHasherDefault;
    use std::borrow::Cow;
    use std::boxed::Box;
    use std::collections::{HashMap, HashSet};
    use std::ffi::{OsStr, OsString};
    use std::hash::{DefaultHasher, RandomState};
    use std::path::{Path, PathBuf};
    use std::string::String;
    use std::sync::{Mutex, OnceLock, RwLock};

    use crate::func::len::IsNonEmpty;
    use crate::func::logic::True;
    use crate::func::wire::single::Always;
    use crate::pure::cmp::PureOrd;
    use crate::pure::hash::PureHash;
    use crate::pure::ty::{HasBase, PureClone, PureDrop};
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    type AlwaysOk = Always<True>;

    const fn assert_full_value<T: HasBase + PureDrop + PureClone + PureOrd + PureHash>() {}
    const fn assert_unsized_ord_hash<T: ?Sized + HasBase + PureDrop + PureOrd + PureHash>() {}
    const fn assert_clone_drop_base<T: HasBase + PureDrop + PureClone>() {}
    const fn assert_drop_base<T: ?Sized + HasBase + PureDrop>() {}

    #[test]
    fn std_collections_paths_os_strings_and_locks_satisfy_expected_contracts() {
        assert_full_value::<OsString>();
        assert_full_value::<Box<OsStr>>();
        assert_full_value::<Cow<'static, OsStr>>();
        assert_unsized_ord_hash::<OsStr>();

        assert_clone_drop_base::<PathBuf>();
        assert_clone_drop_base::<Box<Path>>();
        assert_clone_drop_base::<Cow<'static, Path>>();
        assert_clone_drop_base::<RandomState>();
        assert_clone_drop_base::<DefaultHasher>();
        assert_clone_drop_base::<HashSet<u32>>();
        assert_clone_drop_base::<HashMap<String, i32>>();
        assert_clone_drop_base::<OnceLock<u64>>();

        assert_drop_base::<Path>();
        assert_drop_base::<Mutex<[u8]>>();
        assert_drop_base::<RwLock<str>>();

        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_os: Subset<AlwaysOk, OsString> =
            unsafe { Subset::from_val_unchecked(OsString::from("fy-os")) };
        assert_eq!(OsString::from("fy-os"), sub_os.clone());

        let mut map = HashMap::new();
        map.insert(1_u8, 10_u32);
        // SAFETY: `AlwaysOk` always returns `true`.
        let sub_map: Subset<AlwaysOk, HashMap<u8, u32>> =
            unsafe { Subset::from_val_unchecked(map) };
        assert_eq!(sub_map.clone().into_base().len(), 1);
    }

    #[test]
    fn hash_set_and_map_views_support_pure_contains_and_get() {
        let mut set: HashSet<Subset<IsNonEmpty, String>> = HashSet::new();
        set.insert(Subset::try_from_val(String::from("alice")).expect("non-empty"));
        assert!(set.view().contains("alice"));
        assert!(!set.view().contains("bob"));

        let mut det_set: HashSet<u32, BuildHasherDefault<DefaultHasher>> = HashSet::default();
        det_set.insert(7);
        assert!(det_set.view().contains(&7));
        assert!(!det_set.view().contains(&8));

        let mut map: HashMap<String, String> = HashMap::new();
        map.insert(String::from("k1"), String::from("v1"));
        assert!(map.view().contains_key("k1"));
        assert_eq!(map.view().get("k1"), Some("v1"));
        assert_eq!(map.view().get("missing"), None);

        // `HashMapView::contains_key` does not touch values `V`, supporting interior-mutable value types like `Cell`.
        let mut cell_map: HashMap<String, Cell<u8>> = HashMap::new();
        cell_map.insert(String::from("counter"), Cell::new(42));
        assert!(cell_map.view().contains_key("counter"));
        assert!(!cell_map.view().contains_key("absent"));
    }
}
