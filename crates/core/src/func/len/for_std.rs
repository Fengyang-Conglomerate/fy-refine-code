//! [`Len`], [`IsEmpty`], and [`IsNonEmpty`] implementations for `std` types (`OsStr`, `PathView`, `HashSetView`, `HashMapView`).

use std::ffi::OsStr;

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;
use crate::pure::view::{HashMapView, HashSetView, PathView};

use super::{IsEmpty, IsNonEmpty, Len};

// SAFETY: `OsStr` length is constant, automatically covering `OsStr`/`OsString`/`Box<OsStr>`/`Rc<OsStr>`/`Arc<OsStr>`/`Cow<OsStr>` and arbitrary `Subset` layers.
unsafe impl<'a, C: ?Sized + HasBase<Base = OsStr>> BaseFunc<Len, &'a C> for OsStr {
    type Output = usize;
    #[inline]
    fn call(s: &'a C) -> usize {
        s.as_base().len()
    }
}

// SAFETY: Strictly complementary to `IsNonEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = OsStr>> BaseFunc<IsEmpty, &'a C> for OsStr {
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        s.as_base().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = OsStr>> BaseFunc<IsNonEmpty, &'a C> for OsStr {
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        !s.as_base().is_empty()
    }
}

// SAFETY: `PathView::as_os_str().len()` returns the pure lexical byte length (zero filesystem I/O), automatically covering `Path`/`PathBuf`/`Box<Path>`/`Cow<Path>` and arbitrary `Subset` layers.
unsafe impl<'a, C: ?Sized + HasBase<Base = PathView>> BaseFunc<Len, &'a C> for PathView {
    type Output = usize;
    #[inline]
    fn call(p: &'a C) -> usize {
        p.as_base().as_os_str().len()
    }
}

// SAFETY: Strictly complementary to `IsNonEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = PathView>> BaseFunc<IsEmpty, &'a C> for PathView {
    type Output = bool;
    #[inline]
    fn call(p: &'a C) -> bool {
        p.as_base().as_os_str().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = PathView>> BaseFunc<IsNonEmpty, &'a C> for PathView {
    type Output = bool;
    #[inline]
    fn call(p: &'a C) -> bool {
        !p.as_base().as_os_str().is_empty()
    }
}

// SAFETY: `HashSetView<K, S>` reads only the stable element count, covering arbitrary `Subset` layers.
unsafe impl<'a, K, S, C: ?Sized + HasBase<Base = HashSetView<K, S>>> BaseFunc<Len, &'a C>
    for HashSetView<K, S>
{
    type Output = usize;
    #[inline]
    fn call(s: &'a C) -> usize {
        s.as_base().len()
    }
}

// SAFETY: Strictly complementary to `IsNonEmpty`.
unsafe impl<'a, K, S, C: ?Sized + HasBase<Base = HashSetView<K, S>>> BaseFunc<IsEmpty, &'a C>
    for HashSetView<K, S>
{
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        s.as_base().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, K, S, C: ?Sized + HasBase<Base = HashSetView<K, S>>> BaseFunc<IsNonEmpty, &'a C>
    for HashSetView<K, S>
{
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        !s.as_base().is_empty()
    }
}

// SAFETY: `HashMapView<K, V, S>` reads only the stable entry count, covering arbitrary `Subset` layers.
unsafe impl<'a, K, V, S, C: ?Sized + HasBase<Base = HashMapView<K, V, S>>> BaseFunc<Len, &'a C>
    for HashMapView<K, V, S>
{
    type Output = usize;
    #[inline]
    fn call(m: &'a C) -> usize {
        m.as_base().len()
    }
}

// SAFETY: Strictly complementary to `IsNonEmpty`.
unsafe impl<'a, K, V, S, C: ?Sized + HasBase<Base = HashMapView<K, V, S>>> BaseFunc<IsEmpty, &'a C>
    for HashMapView<K, V, S>
{
    type Output = bool;
    #[inline]
    fn call(m: &'a C) -> bool {
        m.as_base().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, K, V, S, C: ?Sized + HasBase<Base = HashMapView<K, V, S>>>
    BaseFunc<IsNonEmpty, &'a C> for HashMapView<K, V, S>
{
    type Output = bool;
    #[inline]
    fn call(m: &'a C) -> bool {
        !m.as_base().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use core::cell::RefCell;
    use std::borrow::Cow;
    use std::boxed::Box;
    use std::collections::{HashMap, HashSet};
    use std::ffi::{OsStr, OsString};
    use std::rc::Rc;
    use std::string::String;
    use std::sync::Arc;

    use crate::func::len::{IsEmpty, IsNonEmpty, Len};
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    #[test]
    fn std_os_strings_and_hash_collections_with_interior_mutable_values_work() {
        struct NoHashKey;

        let os_ref: &OsStr = OsStr::new("fy-os");
        let checked_os_ref: &Subset<IsNonEmpty, OsStr> =
            Subset::try_from_ref(os_ref).expect("non-empty OsStr");
        assert_eq!(Len::call(checked_os_ref), 5);

        let owned_os_slice: Subset<IsNonEmpty, &OsStr> =
            Subset::try_from_val(os_ref).expect("non-empty &OsStr");
        assert_eq!(Len::call(&owned_os_slice), 5);

        let os_string: Subset<IsNonEmpty, OsString> =
            Subset::try_from_val(OsString::from("bin")).expect("non-empty OsString");
        assert_eq!(Len::call(&os_string), 3);

        let boxed_os: Subset<IsNonEmpty, Box<OsStr>> =
            Subset::try_from_val(Box::<OsStr>::from(os_ref)).expect("non-empty Box<OsStr>");
        assert_eq!(Len::call(&boxed_os), 5);

        let rc_os: Subset<IsNonEmpty, Rc<OsStr>> =
            Subset::try_from_val(Rc::<OsStr>::from(os_ref)).expect("non-empty Rc<OsStr>");
        assert_eq!(Len::call(&rc_os), 5);

        let arc_os: Subset<IsNonEmpty, Arc<OsStr>> =
            Subset::try_from_val(Arc::<OsStr>::from(os_ref)).expect("non-empty Arc<OsStr>");
        assert_eq!(Len::call(&arc_os), 5);

        let cow_os: Subset<IsNonEmpty, Cow<'_, OsStr>> =
            Subset::try_from_val(Cow::Borrowed(os_ref)).expect("non-empty Cow<OsStr>");
        assert_eq!(Len::call(&cow_os), 5);

        let empty_unhashed_set: HashSet<NoHashKey> = HashSet::new();
        assert_eq!(Len::call(&empty_unhashed_set), 0);
        assert!(IsEmpty::call(&empty_unhashed_set));

        let mut hset: HashSet<u32> = HashSet::new();
        hset.insert(42);
        let checked_hset: Subset<IsNonEmpty, HashSet<u32>> =
            Subset::try_from_val(hset).expect("non-empty HashSet");
        assert_eq!(Len::call(&checked_hset), 1);

        let mut hmap: HashMap<u8, RefCell<String>> = HashMap::new();
        hmap.insert(7, RefCell::new(String::from("init")));
        let checked_hmap: Subset<IsNonEmpty, HashMap<u8, RefCell<String>>> =
            Subset::try_from_val(hmap).expect("non-empty HashMap");
        checked_hmap
            .as_inner()
            .get(&7)
            .expect("key 7")
            .borrow_mut()
            .push_str("-updated");
        assert_eq!(Len::call(&checked_hmap), 1);
    }
}
