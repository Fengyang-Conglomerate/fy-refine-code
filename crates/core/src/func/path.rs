//! Pure lexical path inspection operators for `std` (available when the `std` feature is enabled):
//! built on [`PathView`] to provide pure lexical path projections and classification predicates completely isolated from filesystem I/O,
//! automatically covering `Path`, `PathBuf`, `Box<Path>`, `Rc<Path>`, `Arc<Path>`, `Cow<Path>`, and arbitrary nested [`Subset`](crate::subset::Subset) layers.

use std::ffi::OsStr;

use crate::pure::func::PureFunc;
use crate::pure::pred::{AutoNot, HasNot};
use crate::pure::ty::HasBase;
use crate::pure::view::{HasView, PathView};
use crate::subset::exact::{BoolLeaf, LeafPred};

/// Pure lexical path-to-`OsStr` slice operator: `&'a T -> &'a OsStr`.
#[derive(Debug)]
pub struct PathAsOsStr(());

// SAFETY: Reduces to `PathView` via `HasView` and `HasBase`, then calls pure lexical `as_os_str()`; terminating, zero I/O, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for PathAsOsStr
where
    T::View: HasBase<Base = PathView>,
{
    type Output = &'a OsStr;

    #[inline]
    fn call(input: &'a T) -> &'a OsStr {
        input.view().as_base().as_os_str()
    }
}

/// Pure lexical fallible UTF-8 string slice conversion operator: `&'a T -> Option<&'a str>`.
#[derive(Debug)]
pub struct PathToStr(());

// SAFETY: `PathView::to_str` is a pure lexical UTF-8 check; terminating, zero I/O, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for PathToStr
where
    T::View: HasBase<Base = PathView>,
{
    type Output = Option<&'a str>;

    #[inline]
    fn call(input: &'a T) -> Option<&'a str> {
        input.view().as_base().to_str()
    }
}

/// Pure lexical parent path operator stripping the final component: `&'a T -> Option<&'a PathView>`.
#[derive(Debug)]
pub struct PathParent(());

// SAFETY: `PathView::parent` is pure lexical splitting with no filesystem access; terminating and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for PathParent
where
    T::View: HasBase<Base = PathView>,
{
    type Output = Option<&'a PathView>;

    #[inline]
    fn call(input: &'a T) -> Option<&'a PathView> {
        input.view().as_base().parent()
    }
}

/// Pure lexical file-name extraction operator: `&'a T -> Option<&'a OsStr>`.
#[derive(Debug)]
pub struct PathFileName(());

// SAFETY: `PathView::file_name` is pure lexical splitting; terminating, zero I/O, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for PathFileName
where
    T::View: HasBase<Base = PathView>,
{
    type Output = Option<&'a OsStr>;

    #[inline]
    fn call(input: &'a T) -> Option<&'a OsStr> {
        input.view().as_base().file_name()
    }
}

/// Pure lexical file-stem extraction operator (without extension): `&'a T -> Option<&'a OsStr>`.
#[derive(Debug)]
pub struct PathFileStem(());

// SAFETY: `PathView::file_stem` is pure lexical splitting; terminating, zero I/O, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for PathFileStem
where
    T::View: HasBase<Base = PathView>,
{
    type Output = Option<&'a OsStr>;

    #[inline]
    fn call(input: &'a T) -> Option<&'a OsStr> {
        input.view().as_base().file_stem()
    }
}

/// Pure lexical file-extension extraction operator: `&'a T -> Option<&'a OsStr>`.
#[derive(Debug)]
pub struct PathExtension(());

// SAFETY: `PathView::extension` is pure lexical splitting; terminating, zero I/O, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for PathExtension
where
    T::View: HasBase<Base = PathView>,
{
    type Output = Option<&'a OsStr>;

    #[inline]
    fn call(input: &'a T) -> Option<&'a OsStr> {
        input.view().as_base().extension()
    }
}

/// Pure lexical absolute-path predicate (negation: [`IsRelativePath`]).
#[derive(Debug)]
pub struct IsAbsolutePath(());

/// Pure lexical relative-path predicate (negation: [`IsAbsolutePath`]).
#[derive(Debug)]
pub struct IsRelativePath(());

// SAFETY: `PathView::is_absolute` is a pure lexical check, terminating with zero I/O, and std defines `is_relative() == !is_absolute()`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for IsAbsolutePath
where
    T::View: HasBase<Base = PathView>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        input.view().as_base().is_absolute()
    }
}

// SAFETY: Shares the exact input domain of `IsAbsolutePath` with strictly complementary truth values on all platforms.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for IsRelativePath
where
    T::View: HasBase<Base = PathView>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        input.view().as_base().is_relative()
    }
}

// SAFETY: `Path::is_relative` is defined in std as `!Path::is_absolute`; input domains are symmetric and truth values are complementary.
unsafe impl HasNot for IsAbsolutePath {
    type Not = IsRelativePath;
}

// SAFETY: Strict inverse of the forward `HasNot` impl.
unsafe impl HasNot for IsRelativePath {
    type Not = IsAbsolutePath;
}

impl LeafPred for IsAbsolutePath {
    type Mode = BoolLeaf;
}
impl LeafPred for IsRelativePath {
    type Mode = BoolLeaf;
}

/// Pure lexical root-prefix predicate (implements [`AutoNot`], negating to `RawNot<HasPathRoot>`).
#[derive(Debug)]
pub struct HasPathRoot(());

impl AutoNot for HasPathRoot {}

// SAFETY: `PathView::has_root` is a pure lexical check; terminating, zero I/O, and consistent across layers.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for HasPathRoot
where
    T::View: HasBase<Base = PathView>,
{
    type Output = bool;

    #[inline]
    fn call(input: &'a T) -> bool {
        input.view().as_base().has_root()
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    use crate::func::branch::IsSomeAnd;
    use crate::func::len::{IsEmpty, IsNonEmpty, Len};
    use crate::func::logic::AndFork;
    use crate::func::wire::single::Then;
    use crate::pure::func::PureFunc;
    use crate::pure::view::HasView;
    use crate::subset::Subset;

    use super::{
        HasPathRoot, IsAbsolutePath, IsRelativePath, PathAsOsStr, PathExtension, PathFileName,
        PathFileStem, PathParent, PathToStr,
    };

    #[test]
    fn path_lexical_operators_and_len_work_across_path_and_pathbuf() {
        type NonEmptyAbsWithExt = AndFork<
            AndFork<IsNonEmpty, IsAbsolutePath>,
            Then<PathExtension, IsSomeAnd<IsNonEmpty>>,
        >;

        #[cfg(windows)]
        let (abs_str, parent_str, other_prefix) = (r"C:\src\lib.rs", r"C:\src", r"C:\bin");
        #[cfg(not(windows))]
        let (abs_str, parent_str, other_prefix) = ("/src/lib.rs", "/src", "/bin");

        let abs_rs = PathBuf::from(abs_str);
        let rel_rs = Path::new("src/lib.rs");
        let empty = Path::new("");

        assert!(IsEmpty::call(empty));
        assert_eq!(Len::call(empty), 0);
        assert!(IsNonEmpty::call(&abs_rs));
        assert_eq!(Len::call(&abs_rs), abs_str.len());

        let checked: Subset<NonEmptyAbsWithExt, PathBuf> =
            Subset::try_from_val(abs_rs).expect("absolute path with extension");
        assert!(Subset::<NonEmptyAbsWithExt, Path>::try_from_ref(rel_rs).is_err());
        assert!(IsRelativePath::call(rel_rs));
        assert!(HasPathRoot::call(&checked));
        assert_eq!(PathAsOsStr::call(&checked), OsStr::new(abs_str));
        assert_eq!(PathToStr::call(&checked), Some(abs_str));
        assert_eq!(
            PathParent::call(&checked).and_then(|p| p.to_str()),
            Some(parent_str)
        );
        assert_eq!(PathFileName::call(&checked), Some(OsStr::new("lib.rs")));
        assert_eq!(PathFileStem::call(&checked), Some(OsStr::new("lib")));
        assert_eq!(PathExtension::call(&checked), Some(OsStr::new("rs")));

        // `PathView::starts_with` / `ends_with` / `strip_prefix` directly accept `Path` / `PathBuf` / `Subset`
        let pv = checked.view().as_base();
        assert!(pv.starts_with(Path::new(parent_str)));
        assert!(!pv.starts_with(Path::new(other_prefix)));
        assert!(pv.ends_with(Path::new("lib.rs")));
        assert!(!pv.ends_with(Path::new("main.rs")));
        assert_eq!(
            pv.strip_prefix(Path::new(parent_str))
                .and_then(|p| p.to_str()),
            Some("lib.rs")
        );
    }
}
