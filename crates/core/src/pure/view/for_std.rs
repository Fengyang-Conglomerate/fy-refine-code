//! Canonical pure observation view types and [`HasView`] implementations for `std` types (`OsStr`/`OsString`, `Path`/`PathBuf`, `HashSet`/`HashMap`).

use core::fmt;
use core::hash::Hash;
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use crate::pure::hash::{PureBuildHasher, PureHash};
use crate::pure::ty::{HasBase, IsBase, PureBorrow, PureDrop};

use super::HasView;

/// Pure lexical read-only observation view of [`Path`] / [`PathBuf`]: physically blocks filesystem I/O syscalls such as `exists()`, `is_file()`, `metadata()`, `canonicalize()`, and `read_dir()`, exposing only deterministic pure lexical queries.
///
/// Attempting to invoke filesystem queries on the path pure view fails to compile:
///
/// ```compile_fail,E0599
/// use std::path::PathBuf;
/// use fy_refine_core::pure::view::HasView;
///
/// fn reject_path_fs_io(p: &PathBuf) -> bool {
///     p.view().exists()
/// }
/// ```
#[repr(transparent)]
pub struct PathView(Path);

impl PathView {
    /// Reinterprets `&Path` as `&PathView` internally at zero cost.
    #[inline]
    pub(crate) const fn from_path(raw: &Path) -> &Self {
        // SAFETY: `PathView` is `#[repr(transparent)]`, matching `Path` in layout and wide-pointer metadata.
        unsafe { &*(core::ptr::from_ref(raw) as *const Self) }
    }

    /// Returns the underlying OS string slice (pure lexical zero-copy, without normalization).
    #[must_use]
    #[inline]
    pub fn as_os_str(&self) -> &OsStr {
        self.0.as_os_str()
    }

    /// Attempts to view the path as a UTF-8 string slice (pure lexical validation).
    #[must_use]
    #[inline]
    pub fn to_str(&self) -> Option<&str> {
        self.0.to_str()
    }

    /// Returns `true` if the path is lexically absolute.
    #[must_use]
    #[inline]
    pub fn is_absolute(&self) -> bool {
        self.0.is_absolute()
    }

    /// Returns `true` if the path is lexically relative.
    #[must_use]
    #[inline]
    pub fn is_relative(&self) -> bool {
        self.0.is_relative()
    }

    /// Returns `true` if the path lexically has a root prefix.
    #[must_use]
    #[inline]
    pub fn has_root(&self) -> bool {
        self.0.has_root()
    }

    /// Returns the lexical parent path view with the trailing component removed (no filesystem access).
    #[must_use]
    #[inline]
    pub fn parent(&self) -> Option<&Self> {
        self.0.parent().map(Self::from_path)
    }

    /// Returns the lexically split file name component.
    #[must_use]
    #[inline]
    pub fn file_name(&self) -> Option<&OsStr> {
        self.0.file_name()
    }

    /// Returns the lexically split file stem without its extension.
    #[must_use]
    #[inline]
    pub fn file_stem(&self) -> Option<&OsStr> {
        self.0.file_stem()
    }

    /// Returns the lexically split file extension.
    #[must_use]
    #[inline]
    pub fn extension(&self) -> Option<&OsStr> {
        self.0.extension()
    }

    /// Checks lexically by path components whether `self` starts with `base` (accepts `Path`, `PathBuf`, `PathView`, and any refinement subset thereof).
    #[must_use]
    #[inline]
    pub fn starts_with<P: ?Sized + HasView>(&self, base: &P) -> bool
    where
        P::View: HasBase<Base = Self>,
    {
        self.0.starts_with(&base.view().as_base().0)
    }

    /// Checks lexically by path components whether `self` ends with `child` (accepts `Path`, `PathBuf`, `PathView`, and any refinement subset thereof).
    #[must_use]
    #[inline]
    pub fn ends_with<P: ?Sized + HasView>(&self, child: &P) -> bool
    where
        P::View: HasBase<Base = Self>,
    {
        self.0.ends_with(&child.view().as_base().0)
    }

    /// Strips lexical component prefix `base` and returns the remaining relative path view, or `None` if mismatched (accepts `Path`, `PathBuf`, `PathView`, and any refinement subset thereof).
    #[must_use]
    #[inline]
    pub fn strip_prefix<P: ?Sized + HasView>(&self, base: &P) -> Option<&Self>
    where
        P::View: HasBase<Base = Self>,
    {
        self.0
            .strip_prefix(&base.view().as_base().0)
            .ok()
            .map(Self::from_path)
    }
}

impl IsBase for PathView {}

// SAFETY: `PathView` exposes only pure lexical observation methods, blocking all OS filesystem I/O, and is its own idempotent canonical view.
unsafe impl HasView for PathView {
    type View = Self;

    #[inline]
    fn view(&self) -> &Self {
        self
    }
}

// SAFETY: `PathView` is a transparent drop-free slice wrapper around `Path`.
unsafe impl PureDrop for PathView {}

impl fmt::Debug for PathView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PathView")
    }
}

/// Read-only pure observation view of [`HashSet<K, S>`]: physically hides `capacity()`, hash bucket traversal order, and `hasher()`;
/// length and emptiness are open to arbitrary `K, S`, while [`Self::contains`] requires pure key hashing, [`PureBorrow`], and [`PureBuildHasher`].
#[repr(transparent)]
pub struct HashSetView<K, S>(HashSet<K, S>);

impl<K, S> HashSetView<K, S> {
    #[inline]
    pub(crate) const fn from_ref(raw: &HashSet<K, S>) -> &Self {
        // SAFETY: `HashSetView<K, S>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &HashSet<K, S> {
        &self.0
    }

    /// Returns the number of elements in the hash set (zero purity bounds on `K, S`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the hash set is empty.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Checks whether the hash set contains an equivalent element (requires `Eq + Hash + PureHash` on keys and lookup keys, [`PureBorrow`] for heterogeneous lookups, and [`PureBuildHasher`] on the builder).
    ///
    /// Lookup results depend solely on logical set membership, completely independent of random seeds and bucket order; uncertified custom `BuildHasher` types are rejected at compile time:
    ///
    /// ```compile_fail,E0277
    /// use core::hash::{BuildHasher, Hasher};
    /// use std::collections::HashSet;
    /// use fy_refine_core::pure::view::HasView;
    ///
    /// struct DummyHasher;
    /// impl Hasher for DummyHasher {
    ///     fn finish(&self) -> u64 { 0 }
    ///     fn write(&mut self, _bytes: &[u8]) {}
    /// }
    /// struct UnverifiedBuilder;
    /// impl BuildHasher for UnverifiedBuilder {
    ///     type Hasher = DummyHasher;
    ///     fn build_hasher(&self) -> DummyHasher { DummyHasher }
    /// }
    ///
    /// fn reject_unverified_hasher(set: &HashSet<u8, UnverifiedBuilder>) -> bool {
    ///     set.view().contains(&1_u8)
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Eq + Hash + PureHash + PureBorrow<Q>,
        Q: ?Sized + Eq + Hash + PureHash,
        S: PureBuildHasher,
    {
        self.0.contains(value)
    }
}

impl_view_wrapper_boilerplate!(HashSetView<K, S>: HashSet<K, S>);

/// Read-only pure observation view of [`HashMap<K, V, S>`]: physically hides `capacity()`, hash bucket traversal order, and `hasher()`;
/// length and emptiness are open to arbitrary `K, V, S`, [`Self::contains_key`] does not touch `V` (allowing interior-mutable values), and [`Self::get`] requires `V: HasView` on demand.
#[repr(transparent)]
pub struct HashMapView<K, V, S>(HashMap<K, V, S>);

impl<K, V, S> HashMapView<K, V, S> {
    #[inline]
    pub(crate) const fn from_ref(raw: &HashMap<K, V, S>) -> &Self {
        // SAFETY: `HashMapView<K, V, S>` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(raw).cast::<Self>() }
    }

    #[inline]
    pub(crate) const fn as_raw(&self) -> &HashMap<K, V, S> {
        &self.0
    }

    /// Returns the number of key-value pairs in the hash map (zero purity bounds on `K, V, S`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the hash map is empty.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Checks whether the hash map contains `key` (does not touch `V`, allowing interior-mutable values).
    #[must_use]
    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Eq + Hash + PureHash + PureBorrow<Q>,
        Q: ?Sized + Eq + Hash + PureHash,
        S: PureBuildHasher,
    {
        self.0.contains_key(key)
    }

    /// Looks up the canonical pure view of the value associated with `key` (statically requires `V: HasView`, blocking interior-mutable values at compile time).
    ///
    /// ```compile_fail,E0599
    /// use core::cell::Cell;
    /// use std::collections::HashMap;
    /// use fy_refine_core::pure::view::HasView;
    ///
    /// fn reject_cell_value(map: &HashMap<u8, Cell<u8>>) {
    ///     let _ = map.view().get(&1_u8);
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V::View>
    where
        K: Eq + Hash + PureHash + PureBorrow<Q>,
        Q: ?Sized + Eq + Hash + PureHash,
        S: PureBuildHasher,
        V: HasView,
    {
        self.0.get(key).map(HasView::view)
    }
}

impl_view_wrapper_boilerplate!(HashMapView<K, V, S>: HashMap<K, V, S>);

impl_self_view!(OsStr);

// SAFETY: `Path` reduces to pure lexical view `PathView`, physically blocking external filesystem I/O such as `exists()`/`metadata()`.
unsafe impl HasView for Path {
    type View = PathView;

    #[inline]
    fn view(&self) -> &PathView {
        PathView::from_path(self)
    }
}

// SAFETY: `OsString` reduces to `OsStr`, physically hiding capacity (`Cow<'_, OsStr>` is covered uniformly by the generic `PureBorrow` rule in `for_alloc`).
unsafe impl HasView for OsString {
    type View = OsStr;

    #[inline]
    fn view(&self) -> &OsStr {
        self.as_os_str()
    }
}

// SAFETY: `PathBuf` reduces to `PathView`, physically hiding capacity and isolating filesystem I/O (note that `Path` omits `BaseEq` due to weak-equality normalization; `Cow<'_, Path>` is covered uniformly by `for_alloc`).
unsafe impl HasView for PathBuf {
    type View = PathView;

    #[inline]
    fn view(&self) -> &PathView {
        PathView::from_path(self.as_path())
    }
}

// SAFETY: `HashSet<K, S>` reduces to `HashSetView<K, S>`, physically hiding bucket order, capacity, and `Hasher`.
unsafe impl<K, S> HasView for HashSet<K, S> {
    type View = HashSetView<K, S>;

    #[inline]
    fn view(&self) -> &HashSetView<K, S> {
        HashSetView::from_ref(self)
    }
}

// SAFETY: `HashMap<K, V, S>` reduces to `HashMapView<K, V, S>`, physically hiding bucket order, capacity, and `Hasher`.
unsafe impl<K, V, S> HasView for HashMap<K, V, S> {
    type View = HashMapView<K, V, S>;

    #[inline]
    fn view(&self) -> &HashMapView<K, V, S> {
        HashMapView::from_ref(self)
    }
}
