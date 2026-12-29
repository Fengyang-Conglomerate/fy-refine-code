//! Common slice, ordered-sequence, and string boundary/splitting operators: provides byte-slice projection ([`AsBytes`] / [`BaseAsBytes`]), head/tail access ([`First`] / [`Last`] / [`FirstByte`] / [`LastByte`] / [`FirstChar`] / [`LastChar`]),
//! head/tail splitting ([`SplitFirst`] / [`SplitLast`]), single-delimiter splitting ([`SplitOnceByte<SEP>`] / [`RSplitOnceByte<SEP>`] / [`SplitOnceChar<SEP>`] / [`RSplitOnceChar<SEP>`]),
//! infallible subslicing ([`Subslice<START, END>`] / [`SubsliceFrom<START>`] / [`SubsliceTo<END>`]),
//! and transparent aliases for leading/trailing byte/char and element membership checks ([`StartsWithByte<B>`] / [`EndsWithByte<B>`] / [`StartsWithChar<C>`] / [`EndsWithChar<C>`] / [`ContainsElem<C>`]).

use crate::func::branch::IsSomeAnd;
use crate::func::cmp::{EqByte, EqChar, EqConst};
use crate::func::iter::AnyElem;
use crate::func::wire::single::Then;
use crate::pure::func::PureFunc;
use crate::pure::ty::{HasBase, IsBase};
use crate::pure::view::{ArrayView, HasView, SliceView};

// ============================================================================
// 0. Byte-slice pure observation projection `AsBytes` (`&str` / `&CStr` / `&SliceView<u8>` / `&ArrayView<u8, N>` -> `&SliceView<u8>`)
// ============================================================================

/// Base-view zero-copy byte-slice projection protocol: reduces `str`, [`CStr`](core::ffi::CStr), `SliceView<u8>`, and `ArrayView<u8, N>` uniformly to `&'a SliceView<u8>`.
///
/// # Safety
///
/// Implementors must expose only a stable, immutable logical byte slice view, terminate, and perform no side effects.
pub unsafe trait BaseAsBytes: IsBase {
    /// Zero-copy projection to a canonical byte-slice view.
    #[must_use]
    fn as_byte_slice_view(&self) -> &SliceView<u8>;
}

// SAFETY: `str::as_bytes` exposes the underlying immutable UTF-8 byte view.
unsafe impl BaseAsBytes for str {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        SliceView::from_slice(self.as_bytes())
    }
}

// SAFETY: `CStr::to_bytes` exposes the immutable non-NUL byte view (matching `Len`, `BaseIterBytes`, and `BaseSplitByte`).
unsafe impl BaseAsBytes for core::ffi::CStr {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        SliceView::from_slice(self.to_bytes())
    }
}

// SAFETY: Idempotent identity projection.
unsafe impl BaseAsBytes for SliceView<u8> {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        self
    }
}

// SAFETY: Zero-copy projection from fixed-size byte array view to canonical byte-slice view.
unsafe impl<const N: usize> BaseAsBytes for ArrayView<u8, N> {
    #[inline]
    fn as_byte_slice_view(&self) -> &SliceView<u8> {
        self.as_slice_view()
    }
}

/// Byte-slice pure observation projection operator: `&'a T -> &'a SliceView<u8>` (automatically traverses `str`, `String`, `[u8]`, `[u8; N]`, `Vec<u8>`, and arbitrary nested `Subset` layers).
#[derive(Debug)]
pub struct AsBytes(());

// SAFETY: Reduces to the root view via `HasView` and `HasBase`, then delegates to `BaseAsBytes`; terminating, zero allocation, and view-firewall compliant.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for AsBytes
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseAsBytes,
{
    type Output = &'a SliceView<u8>;

    #[inline]
    fn call(input: &'a T) -> &'a SliceView<u8> {
        <<T::View as HasBase>::Base as BaseAsBytes>::as_byte_slice_view(input.view().as_base())
    }
}

// ============================================================================
// 1. Base-view first/last/split/subslice protocols (`RefSelf` in trait header for native non-`'static` support)
// ============================================================================

/// Base-view pure first-element observation protocol: `RefSelf` (`&'a Self`) -> `Option<Self::Elem>`.
///
/// # Safety
///
/// Implementors must expose canonical view references only when the target element satisfies [`HasView`], terminate without side effects, and avoid touching other elements.
pub unsafe trait BaseFirst<RefSelf>: IsBase {
    /// Pure observation view type of the first element (e.g., `&'a T::View`).
    type Elem;

    /// Returns the pure observation view of the first element, or `None` if empty.
    #[must_use]
    fn first_view(input: RefSelf) -> Option<Self::Elem>;
}

/// Base-view pure last-element observation protocol: `RefSelf` (`&'a Self`) -> `Option<Self::Elem>`.
///
/// # Safety
///
/// Implementors must expose canonical view references only when the target element satisfies [`HasView`], terminate without side effects, and avoid touching other elements.
pub unsafe trait BaseLast<RefSelf>: IsBase {
    /// Pure observation view type of the last element (e.g., `&'a T::View`).
    type Elem;

    /// Returns the pure observation view of the last element, or `None` if empty.
    #[must_use]
    fn last_view(input: RefSelf) -> Option<Self::Elem>;
}

/// Base-view contiguous subslicing protocol: covers [`SliceView<T>`] and [`ArrayView<T, N>`] (does not require `T: HasView`, allowing subslicing and length checks on interior-mutable slices like `&[Cell<u8>]`).
///
/// # Safety
///
/// Implementors must guarantee all subslice operations never panic, have no side effects, and expose no element references bypassing the view firewall.
pub unsafe trait BaseSubslice<RefSelf>: IsBase {
    /// Pure observation view type of the subslice (`&'a SliceView<T>`).
    type SubSlice;

    /// Slices `[start..end)` as a subslice view; returns `None` if out of bounds or `start > end`.
    #[must_use]
    fn subslice_range(input: RefSelf, start: usize, end: usize) -> Option<Self::SubSlice>;

    /// Slices `[start..)` as a subslice view; returns `None` if `start > len`.
    #[must_use]
    fn subslice_from(input: RefSelf, start: usize) -> Option<Self::SubSlice>;

    /// Slices `[..end)` as a subslice view; returns `None` if `end > len`.
    #[must_use]
    fn subslice_to(input: RefSelf, end: usize) -> Option<Self::SubSlice>;
}

/// Base-view contiguous head/tail splitting protocol: covers [`SliceView<T>`] and [`ArrayView<T, N>`] (exposes head/tail element views, requiring `T: HasView`).
///
/// # Safety
///
/// Implementors must guarantee all splitting operations never panic, have no side effects, and strictly enforce the [`HasView`] firewall on yielded element views.
pub unsafe trait BaseSplitEnds<RefSelf>: BaseSubslice<RefSelf> {
    /// Pure observation view type of a single element (`&'a T::View`).
    type Elem;

    /// Splits off the first element view and the remaining tail subslice view.
    #[must_use]
    fn split_first_view(input: RefSelf) -> Option<(Self::Elem, Self::SubSlice)>;

    /// Splits off the last element view and the preceding subslice view.
    #[must_use]
    fn split_last_view(input: RefSelf) -> Option<(Self::Elem, Self::SubSlice)>;
}

// ============================================================================
// 2. Built-in and `alloc` base-view implementations
// ============================================================================

// SAFETY: `SliceView::first` upholds the `T: HasView` view firewall.
unsafe impl<'a, T: HasView> BaseFirst<&'a SliceView<T>> for SliceView<T> {
    type Elem = &'a T::View;

    #[inline]
    fn first_view(input: &'a SliceView<T>) -> Option<&'a T::View> {
        input.first()
    }
}

// SAFETY: `SliceView::last` upholds the `T: HasView` view firewall.
unsafe impl<'a, T: HasView> BaseLast<&'a SliceView<T>> for SliceView<T> {
    type Elem = &'a T::View;

    #[inline]
    fn last_view(input: &'a SliceView<T>) -> Option<&'a T::View> {
        input.last()
    }
}

// SAFETY: `ArrayView::first` upholds the `T: HasView` view firewall.
unsafe impl<'a, T: HasView, const N: usize> BaseFirst<&'a ArrayView<T, N>> for ArrayView<T, N> {
    type Elem = &'a T::View;

    #[inline]
    fn first_view(input: &'a ArrayView<T, N>) -> Option<&'a T::View> {
        input.first()
    }
}

// SAFETY: `ArrayView::last` upholds the `T: HasView` view firewall.
unsafe impl<'a, T: HasView, const N: usize> BaseLast<&'a ArrayView<T, N>> for ArrayView<T, N> {
    type Elem = &'a T::View;

    #[inline]
    fn last_view(input: &'a ArrayView<T, N>) -> Option<&'a T::View> {
        input.last()
    }
}

// SAFETY: Subslicing only adjusts fat-pointer length/offset without exposing element references, so `T: HasView` is unnecessary (safe for `&[Cell<u8>]`).
unsafe impl<'a, T> BaseSubslice<&'a SliceView<T>> for SliceView<T> {
    type SubSlice = &'a SliceView<T>;

    #[inline]
    fn subslice_range(
        input: &'a SliceView<T>,
        start: usize,
        end: usize,
    ) -> Option<&'a SliceView<T>> {
        input.get_slice(start..end)
    }

    #[inline]
    fn subslice_from(input: &'a SliceView<T>, start: usize) -> Option<&'a SliceView<T>> {
        input.get_slice(start..)
    }

    #[inline]
    fn subslice_to(input: &'a SliceView<T>, end: usize) -> Option<&'a SliceView<T>> {
        input.get_slice(..end)
    }
}

// SAFETY: Delegates to `SliceView`'s panic-free splitting with elements projected via `HasView`.
unsafe impl<'a, T: HasView> BaseSplitEnds<&'a SliceView<T>> for SliceView<T> {
    type Elem = &'a T::View;

    #[inline]
    fn split_first_view(input: &'a SliceView<T>) -> Option<(&'a T::View, &'a SliceView<T>)> {
        input.split_first()
    }

    #[inline]
    fn split_last_view(input: &'a SliceView<T>) -> Option<(&'a T::View, &'a SliceView<T>)> {
        input.split_last()
    }
}

// SAFETY: Performs subslicing via `ArrayView::get_slice` without inspecting element internals, requiring no `T: HasView`.
unsafe impl<'a, T, const N: usize> BaseSubslice<&'a ArrayView<T, N>> for ArrayView<T, N> {
    type SubSlice = &'a SliceView<T>;

    #[inline]
    fn subslice_range(
        input: &'a ArrayView<T, N>,
        start: usize,
        end: usize,
    ) -> Option<&'a SliceView<T>> {
        input.get_slice(start..end)
    }

    #[inline]
    fn subslice_from(input: &'a ArrayView<T, N>, start: usize) -> Option<&'a SliceView<T>> {
        input.get_slice(start..)
    }

    #[inline]
    fn subslice_to(input: &'a ArrayView<T, N>, end: usize) -> Option<&'a SliceView<T>> {
        input.get_slice(..end)
    }
}

// SAFETY: Delegates via `ArrayView::as_slice_view` to `SliceView`'s safe splitting with elements projected via `HasView`.
unsafe impl<'a, T: HasView, const N: usize> BaseSplitEnds<&'a ArrayView<T, N>> for ArrayView<T, N> {
    type Elem = &'a T::View;

    #[inline]
    fn split_first_view(input: &'a ArrayView<T, N>) -> Option<(&'a T::View, &'a SliceView<T>)> {
        input.as_slice_view().split_first()
    }

    #[inline]
    fn split_last_view(input: &'a ArrayView<T, N>) -> Option<(&'a T::View, &'a SliceView<T>)> {
        input.as_slice_view().split_last()
    }
}

#[cfg(feature = "alloc")]
mod for_alloc {
    use crate::pure::cmp::PureOrd;
    use crate::pure::view::{BTreeMapView, BTreeSetView, DequeView, HasView, ListView};

    use super::{BaseFirst, BaseLast};

    // SAFETY: `DequeView::front` returns the canonical view of the logical front element.
    unsafe impl<'a, T: HasView> BaseFirst<&'a DequeView<T>> for DequeView<T> {
        type Elem = &'a T::View;

        #[inline]
        fn first_view(input: &'a DequeView<T>) -> Option<&'a T::View> {
            input.front()
        }
    }

    // SAFETY: `DequeView::back` returns the canonical view of the logical back element.
    unsafe impl<'a, T: HasView> BaseLast<&'a DequeView<T>> for DequeView<T> {
        type Elem = &'a T::View;

        #[inline]
        fn last_view(input: &'a DequeView<T>) -> Option<&'a T::View> {
            input.back()
        }
    }

    // SAFETY: `ListView::front` returns the canonical view of the list head.
    unsafe impl<'a, T: HasView> BaseFirst<&'a ListView<T>> for ListView<T> {
        type Elem = &'a T::View;

        #[inline]
        fn first_view(input: &'a ListView<T>) -> Option<&'a T::View> {
            input.front()
        }
    }

    // SAFETY: `ListView::back` returns the canonical view of the list tail.
    unsafe impl<'a, T: HasView> BaseLast<&'a ListView<T>> for ListView<T> {
        type Elem = &'a T::View;

        #[inline]
        fn last_view(input: &'a ListView<T>) -> Option<&'a T::View> {
            input.back()
        }
    }

    // SAFETY: `BTreeSetView::first` requires `T: Ord + PureOrd`, ensuring a uniquely determined minimum element.
    unsafe impl<'a, T: Ord + PureOrd> BaseFirst<&'a BTreeSetView<T>> for BTreeSetView<T> {
        type Elem = &'a T::View;

        #[inline]
        fn first_view(input: &'a BTreeSetView<T>) -> Option<&'a T::View> {
            input.first()
        }
    }

    // SAFETY: `BTreeSetView::last` requires `T: Ord + PureOrd`, ensuring a uniquely determined maximum element.
    unsafe impl<'a, T: Ord + PureOrd> BaseLast<&'a BTreeSetView<T>> for BTreeSetView<T> {
        type Elem = &'a T::View;

        #[inline]
        fn last_view(input: &'a BTreeSetView<T>) -> Option<&'a T::View> {
            input.last()
        }
    }

    // SAFETY: `BTreeMapView::first_key_value` requires `K: Ord + PureOrd` and `V: HasView`, upholding total-order uniqueness and the view firewall.
    unsafe impl<'a, K: Ord + PureOrd, V: HasView> BaseFirst<&'a BTreeMapView<K, V>>
        for BTreeMapView<K, V>
    {
        type Elem = (&'a K::View, &'a V::View);

        #[inline]
        fn first_view(input: &'a BTreeMapView<K, V>) -> Option<(&'a K::View, &'a V::View)> {
            input.first_key_value()
        }
    }

    // SAFETY: `BTreeMapView::last_key_value` requires `K: Ord + PureOrd` and `V: HasView`, upholding total-order uniqueness and the view firewall.
    unsafe impl<'a, K: Ord + PureOrd, V: HasView> BaseLast<&'a BTreeMapView<K, V>>
        for BTreeMapView<K, V>
    {
        type Elem = (&'a K::View, &'a V::View);

        #[inline]
        fn last_view(input: &'a BTreeMapView<K, V>) -> Option<(&'a K::View, &'a V::View)> {
            input.last_key_value()
        }
    }
}

// ============================================================================
// 3. Public pure function operators and transparent combinator aliases
// ============================================================================

/// Pure first-element view operator: `&'a T -> Option<Base::Elem>` (covers slices, arrays, `Vec`, `VecDeque`, `LinkedList`, `BTreeSet`, `BTreeMap`, and nested `Subset` layers; `BTreeMap` yields the minimum key-value view `(&'a K::View, &'a V::View)`).
#[derive(Debug)]
pub struct First(());

// SAFETY: Reduces to the base view via `HasView` and `HasBase`, then delegates to `BaseFirst::first_view`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for First
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseFirst<&'a <T::View as HasBase>::Base>,
{
    type Output =
        Option<<<T::View as HasBase>::Base as BaseFirst<&'a <T::View as HasBase>::Base>>::Elem>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseFirst<&'a <T::View as HasBase>::Base>>::first_view(
            input.view().as_base(),
        )
    }
}

/// Pure last-element view operator: `&'a T -> Option<Base::Elem>` (covers slices, arrays, `Vec`, `VecDeque`, `LinkedList`, `BTreeSet`, `BTreeMap`, and nested `Subset` layers; `BTreeMap` yields the maximum key-value view `(&'a K::View, &'a V::View)`).
#[derive(Debug)]
pub struct Last(());

// SAFETY: Reduces to the base view via `HasView` and `HasBase`, then delegates to `BaseLast::last_view`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for Last
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseLast<&'a <T::View as HasBase>::Base>,
{
    type Output =
        Option<<<T::View as HasBase>::Base as BaseLast<&'a <T::View as HasBase>::Base>>::Elem>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseLast<&'a <T::View as HasBase>::Base>>::last_view(
            input.view().as_base(),
        )
    }
}

/// First-element and tail-subslice splitting operator: `&'a T -> Option<(Elem, SubSlice)>`.
#[derive(Debug)]
pub struct SplitFirst(());

// SAFETY: Reduces via `HasView` and `HasBase`, then delegates to `BaseSplitEnds::split_first_view`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for SplitFirst
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseSplitEnds<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<(
        <<T::View as HasBase>::Base as BaseSplitEnds<&'a <T::View as HasBase>::Base>>::Elem,
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::SubSlice,
    )>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseSplitEnds<&'a <T::View as HasBase>::Base>>::split_first_view(
            input.view().as_base(),
        )
    }
}

/// Last-element and leading-subslice splitting operator: `&'a T -> Option<(Elem, SubSlice)>`.
#[derive(Debug)]
pub struct SplitLast(());

// SAFETY: Reduces via `HasView` and `HasBase`, then delegates to `BaseSplitEnds::split_last_view`.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for SplitLast
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseSplitEnds<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<(
        <<T::View as HasBase>::Base as BaseSplitEnds<&'a <T::View as HasBase>::Base>>::Elem,
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::SubSlice,
    )>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseSplitEnds<&'a <T::View as HasBase>::Base>>::split_last_view(
            input.view().as_base(),
        )
    }
}

/// Infallible half-open range subslice operator: `&'a T -> Option<&'a SliceView<Elem>>` (slices `START..END`; compatible with `&[Cell<u8>]`).
#[derive(Debug)]
pub struct Subslice<const START: usize, const END: usize>(());

// SAFETY: Delegates to panic-free `BaseSubslice::subslice_range`.
unsafe impl<'a, const START: usize, const END: usize, T: ?Sized + HasView> PureFunc<&'a T>
    for Subslice<START, END>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseSubslice<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::SubSlice,
    >;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::subslice_range(
            input.view().as_base(),
            START,
            END,
        )
    }
}

/// Infallible suffix subslice operator: `&'a T -> Option<&'a SliceView<Elem>>` (slices `START..`; compatible with `&[Cell<u8>]`).
#[derive(Debug)]
pub struct SubsliceFrom<const START: usize>(());

// SAFETY: Delegates to panic-free `BaseSubslice::subslice_from`.
unsafe impl<'a, const START: usize, T: ?Sized + HasView> PureFunc<&'a T> for SubsliceFrom<START>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseSubslice<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::SubSlice,
    >;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::subslice_from(
            input.view().as_base(),
            START,
        )
    }
}

/// Infallible prefix subslice operator: `&'a T -> Option<&'a SliceView<Elem>>` (slices `..END`; compatible with `&[Cell<u8>]`).
#[derive(Debug)]
pub struct SubsliceTo<const END: usize>(());

// SAFETY: Delegates to panic-free `BaseSubslice::subslice_to`.
unsafe impl<'a, const END: usize, T: ?Sized + HasView> PureFunc<&'a T> for SubsliceTo<END>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseSubslice<&'a <T::View as HasBase>::Base>,
{
    type Output = Option<
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::SubSlice,
    >;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        <<T::View as HasBase>::Base as BaseSubslice<&'a <T::View as HasBase>::Base>>::subslice_to(
            input.view().as_base(),
            END,
        )
    }
}

/// First-character extraction operator for UTF-8 text: `&'a T -> Option<char>` (`O(1)`, decodes only the first code point; automatically penetrates `str` / `String` / `Box<str>` / `Cow<str>` and nested `Subset` layers).
#[derive(Debug)]
pub struct FirstChar(());

// SAFETY: `str::chars().next()` decodes at most 1 UTF-8 code point; terminating, deterministic, and side-effect free.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for FirstChar
where
    T::View: HasBase<Base = str>,
{
    type Output = Option<char>;

    #[inline]
    fn call(input: &'a T) -> Option<char> {
        input.view().as_base().chars().next()
    }
}

/// Last-character extraction operator for UTF-8 text: `&'a T -> Option<char>` (`O(1)`, decodes only the last code point in reverse; automatically penetrates `str` / `String` / `Box<str>` / `Cow<str>` and nested `Subset` layers).
#[derive(Debug)]
pub struct LastChar(());

// SAFETY: `str::chars().next_back()` decodes at most 1 UTF-8 code point from the end; terminating, deterministic, and side-effect free.
unsafe impl<'a, T: ?Sized + HasView> PureFunc<&'a T> for LastChar
where
    T::View: HasBase<Base = str>,
{
    type Output = Option<char>;

    #[inline]
    fn call(input: &'a T) -> Option<char> {
        input.view().as_base().chars().next_back()
    }
}

/// Single-pass forward split-once operator on byte delimiter `SEP`: `&'a T -> Option<(&'a SliceView<u8>, &'a SliceView<u8>)>` (excludes the delimiter byte; returns `None` if `SEP` is not found).
///
/// Covers `str`, `String`, `[u8]`, `[u8; N]`, `Vec<u8>`, `CStr`, and arbitrary nested `Subset` layers; single linear scan, zero heap allocation, and never panics.
#[derive(Debug)]
pub struct SplitOnceByte<const SEP: u8>(());

// SAFETY: Reads a read-only byte slice via `BaseAsBytes`, scans once for the first `SEP`, and splits safely via `split_at` + `split_first`; terminating and side-effect free.
unsafe impl<'a, const SEP: u8, T: ?Sized + HasView> PureFunc<&'a T> for SplitOnceByte<SEP>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseAsBytes,
{
    type Output = Option<(&'a SliceView<u8>, &'a SliceView<u8>)>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        let raw =
            <<T::View as HasBase>::Base as BaseAsBytes>::as_byte_slice_view(input.view().as_base())
                .as_raw_slice();
        let pos = raw.iter().position(|&b| b == SEP)?;
        let (left, rest) = raw.split_at(pos);
        let (_, right) = rest.split_first()?;
        Some((SliceView::from_slice(left), SliceView::from_slice(right)))
    }
}

/// Single-pass reverse split-once operator on byte delimiter `SEP`: `&'a T -> Option<(&'a SliceView<u8>, &'a SliceView<u8>)>` (excludes the delimiter byte; returns `None` if `SEP` is not found).
#[derive(Debug)]
pub struct RSplitOnceByte<const SEP: u8>(());

// SAFETY: Reads a read-only byte slice via `BaseAsBytes`, scans backwards for the last `SEP`, and splits safely; terminating and side-effect free.
unsafe impl<'a, const SEP: u8, T: ?Sized + HasView> PureFunc<&'a T> for RSplitOnceByte<SEP>
where
    T::View: HasBase,
    <T::View as HasBase>::Base: BaseAsBytes,
{
    type Output = Option<(&'a SliceView<u8>, &'a SliceView<u8>)>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        let raw =
            <<T::View as HasBase>::Base as BaseAsBytes>::as_byte_slice_view(input.view().as_base())
                .as_raw_slice();
        let pos = raw.iter().rposition(|&b| b == SEP)?;
        let (left, rest) = raw.split_at(pos);
        let (_, right) = rest.split_first()?;
        Some((SliceView::from_slice(left), SliceView::from_slice(right)))
    }
}

/// Single-pass forward split-once operator on Unicode character delimiter `SEP` for UTF-8 text: `&'a T -> Option<(&'a str, &'a str)>` (equivalent to `str::split_once(SEP)`).
#[derive(Debug)]
pub struct SplitOnceChar<const SEP: char>(());

// SAFETY: `str::split_once(char)` is a pure single-pass UTF-8 scan; terminating, deterministic, and side-effect free.
unsafe impl<'a, const SEP: char, T: ?Sized + HasView> PureFunc<&'a T> for SplitOnceChar<SEP>
where
    T::View: HasBase<Base = str>,
{
    type Output = Option<(&'a str, &'a str)>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        input.view().as_base().split_once(SEP)
    }
}

/// Single-pass reverse split-once operator on Unicode character delimiter `SEP` for UTF-8 text: `&'a T -> Option<(&'a str, &'a str)>` (equivalent to `str::rsplit_once(SEP)`).
#[derive(Debug)]
pub struct RSplitOnceChar<const SEP: char>(());

// SAFETY: `str::rsplit_once(char)` is a pure single-pass reverse UTF-8 scan; terminating, deterministic, and side-effect free.
unsafe impl<'a, const SEP: char, T: ?Sized + HasView> PureFunc<&'a T> for RSplitOnceChar<SEP>
where
    T::View: HasBase<Base = str>,
{
    type Output = Option<(&'a str, &'a str)>;

    #[inline]
    fn call(input: &'a T) -> Self::Output {
        input.view().as_base().rsplit_once(SEP)
    }
}

/// First-byte view alias for byte sequences or text: `&'a T -> Option<&'a u8>` (`O(1)`, covers `str` / `String` / `[u8]` / `[u8; N]` / `Vec<u8>` / `CStr` / `CString` and nested `Subset` layers; symmetric with [`FirstChar`]).
pub type FirstByte = Then<AsBytes, First>;

/// Last-byte view alias for byte sequences or text: `&'a T -> Option<&'a u8>` (`O(1)`, covers `str` / `String` / `[u8]` / `[u8; N]` / `Vec<u8>` / `CStr` / `CString` and nested `Subset` layers; symmetric with [`LastChar`]).
pub type LastByte = Then<AsBytes, Last>;

/// Predicate alias checking whether a byte/string carrier starts with byte `B` (covers `str` / `String` / `[u8]` / `[u8; N]` / `Vec<u8>` / `CStr` / `CString` and nested `Subset` layers; returns `false` on empty input).
pub type StartsWithByte<const B: u8> = Then<FirstByte, IsSomeAnd<EqByte<B>>>;

/// Predicate alias checking whether a byte/string carrier ends with byte `B` (covers `str` / `String` / `[u8]` / `[u8; N]` / `Vec<u8>` / `CStr` / `CString` and nested `Subset` layers; returns `false` on empty input).
pub type EndsWithByte<const B: u8> = Then<LastByte, IsSomeAnd<EqByte<B>>>;

/// Predicate alias checking whether a UTF-8 text carrier starts with Unicode character `C` (`O(1)`, decodes only the first code point; covers `str` / `String` / `Box<str>` / `Cow<str>` and nested `Subset` layers; returns `false` on empty strings).
pub type StartsWithChar<const C: char> = Then<FirstChar, IsSomeAnd<EqChar<C>>>;

/// Predicate alias checking whether a UTF-8 text carrier ends with Unicode character `C` (`O(1)`, decodes only the last code point; covers `str` / `String` / `Box<str>` / `Cow<str>` and nested `Subset` layers; returns `false` on empty strings).
pub type EndsWithChar<const C: char> = Then<LastChar, IsSomeAnd<EqChar<C>>>;

/// Predicate alias checking whether a sequence contains an element equal to constant `C` (returns `false` on empty sequences).
pub type ContainsElem<C> = AnyElem<EqConst<C>>;

#[cfg(test)]
mod tests {
    use crate::func::branch::IsSomeAnd;
    use crate::func::cmp::InRangeClosedClosed;
    use crate::func::constant::{Const, U8};
    use crate::func::iter::AllBytes;
    use crate::func::logic::AndFork;
    use crate::func::proj::Proj;
    use crate::func::wire::single::{ByRef, Then};
    use crate::pure::func::PureFunc;

    use super::{
        ContainsElem, EndsWithByte, EndsWithChar, First, FirstByte, FirstChar, Last, LastByte,
        LastChar, RSplitOnceByte, RSplitOnceChar, SplitFirst, SplitLast, SplitOnceByte,
        SplitOnceChar, StartsWithByte, StartsWithChar, Subslice, SubsliceFrom, SubsliceTo,
    };

    #[test]
    fn slice_first_last_split_subslice_and_aliases_work() {
        use crate::pure::view::SliceView;

        type ByteUpper = ByRef<InRangeClosedClosed<Const<U8<b'A'>>, Const<U8<b'Z'>>>>;
        type ByteLower = ByRef<InRangeClosedClosed<Const<U8<b'a'>>, Const<U8<b'z'>>>>;

        // Head byte in `'A'..='Z'` and all tail bytes in `'a'..='z'`: expressed with zero unsafe via `SplitFirst`
        type HeadUpperTailLower = Then<
            SplitFirst,
            IsSomeAnd<AndFork<Then<Proj<0>, ByteUpper>, Then<Proj<1>, AllBytes<ByteLower>>>>,
        >;

        let s = b"Latn";
        assert_eq!(First::call(s), Some(&b'L'));
        assert_eq!(Last::call(s), Some(&b'n'));
        assert_eq!(First::call(&b""[..]), None);

        assert!(HeadUpperTailLower::call(s));
        assert!(!HeadUpperTailLower::call(b"latn"));
        assert!(!HeadUpperTailLower::call(b"LaTn"));
        assert!(!HeadUpperTailLower::call(&b""[..]));

        let (last, init) = SplitLast::call(s).expect("non-empty");
        assert_eq!(*last, b'n');
        assert_eq!(init.len(), 3);

        assert_eq!(Subslice::<1, 3>::call(s).map(SliceView::len), Some(2));
        assert!(Subslice::<3, 1>::call(s).is_none());
        assert!(Subslice::<0, 9>::call(s).is_none());
        assert_eq!(SubsliceFrom::<1>::call(s).map(SliceView::len), Some(3));
        assert!(SubsliceFrom::<9>::call(s).is_none());
        assert_eq!(SubsliceTo::<2>::call(s).map(SliceView::len), Some(2));
        assert!(SubsliceTo::<9>::call(s).is_none());

        assert!(StartsWithByte::<b'x'>::call("x-priv"));
        assert!(!StartsWithByte::<b'x'>::call(""));
        assert!(EndsWithByte::<b'n'>::call("Latn"));
        assert!(ContainsElem::<Const<U8<b'-'>>>::call(b"en-US"));
        assert!(!ContainsElem::<Const<U8<b'-'>>>::call(b"enUS"));

        // `BaseSubslice` does not require `T: HasView`, so `&[Cell<u8>]` can be safely subsliced and measured for length
        let cells = [
            core::cell::Cell::new(1_u8),
            core::cell::Cell::new(2),
            core::cell::Cell::new(3),
        ];
        assert_eq!(Subslice::<1, 3>::call(&cells).map(SliceView::len), Some(2));
        assert_eq!(
            SubsliceFrom::<1>::call(&cells[..]).map(SliceView::len),
            Some(2)
        );
        assert_eq!(SubsliceTo::<2>::call(&cells).map(SliceView::len), Some(2));
    }

    #[test]
    fn first_last_byte_char_and_split_once_ops_work() {
        // `FirstByte` / `LastByte` / `FirstChar` / `LastChar` / `StartsWith*` / `EndsWith*`
        assert_eq!(FirstByte::call(""), None);
        assert_eq!(LastByte::call(""), None);
        assert_eq!(FirstByte::call("abc"), Some(&b'a'));
        assert_eq!(LastByte::call(c"xyz"), Some(&b'z'));
        assert!(StartsWithByte::<b'x'>::call(c"xyz"));
        assert!(EndsWithByte::<b'z'>::call(c"xyz"));

        assert_eq!(FirstChar::call(""), None);
        assert_eq!(LastChar::call(""), None);
        assert_eq!(FirstChar::call("风羊"), Some('风'));
        assert_eq!(LastChar::call("风羊"), Some('羊'));
        assert!(StartsWithChar::<'风'>::call("风羊"));
        assert!(!StartsWithChar::<'风'>::call(""));
        assert!(EndsWithChar::<'羊'>::call("风羊"));
        assert!(!EndsWithChar::<'风'>::call("风羊"));

        // `SplitOnceByte` / `RSplitOnceByte` / `SplitOnceChar` / `RSplitOnceChar` (including CStr, fixed-length arrays, and leading/trailing/consecutive delimiters)
        assert!(SplitOnceByte::<b'-'>::call("").is_none());
        assert!(SplitOnceByte::<b'-'>::call("abc").is_none());
        let (l, r) = SplitOnceByte::<b'-'>::call("a-b-c").expect("has dash");
        assert_eq!(l.as_raw_slice(), b"a");
        assert_eq!(r.as_raw_slice(), b"b-c");
        let (rl, rr) = RSplitOnceByte::<b'-'>::call("a-b-c").expect("has dash");
        assert_eq!(rl.as_raw_slice(), b"a-b");
        assert_eq!(rr.as_raw_slice(), b"c");
        let (el, er) = SplitOnceByte::<b'-'>::call("-").expect("single dash");
        assert_eq!(el.as_raw_slice(), b"");
        assert_eq!(er.as_raw_slice(), b"");
        let (dl, dr) = SplitOnceByte::<b'-'>::call("a--b").expect("double dash");
        assert_eq!(dl.as_raw_slice(), b"a");
        assert_eq!(dr.as_raw_slice(), b"-b");
        let (rdl, rdr) = RSplitOnceByte::<b'-'>::call("a--b").expect("double dash");
        assert_eq!(rdl.as_raw_slice(), b"a-");
        assert_eq!(rdr.as_raw_slice(), b"b");
        let (ll, lr) = SplitOnceByte::<b'-'>::call("-tail").expect("leading dash");
        assert_eq!(ll.as_raw_slice(), b"");
        assert_eq!(lr.as_raw_slice(), b"tail");
        let (tl, tr) = RSplitOnceByte::<b'-'>::call("head-").expect("trailing dash");
        assert_eq!(tl.as_raw_slice(), b"head");
        assert_eq!(tr.as_raw_slice(), b"");
        let (cl, cr) = SplitOnceByte::<b':'>::call(c"k:v").expect("cstr sep");
        assert_eq!(cl.as_raw_slice(), b"k");
        assert_eq!(cr.as_raw_slice(), b"v");
        let (al, ar) = RSplitOnceByte::<b':'>::call(b"a:b:c").expect("array sep");
        assert_eq!(al.as_raw_slice(), b"a:b");
        assert_eq!(ar.as_raw_slice(), b"c");
        assert!(RSplitOnceByte::<b'-'>::call(b"no_sep").is_none());

        assert_eq!(
            SplitOnceChar::<'/'>::call("owner/repo/sub"),
            Some(("owner", "repo/sub"))
        );
        assert_eq!(
            RSplitOnceChar::<'/'>::call("owner/repo/sub"),
            Some(("owner/repo", "sub"))
        );
        assert_eq!(SplitOnceChar::<'/'>::call("no-slash"), None);
        assert_eq!(RSplitOnceChar::<'/'>::call("no-slash"), None);
        assert_eq!(
            SplitOnceChar::<'：'>::call("键：值：尾"),
            Some(("键", "值：尾"))
        );
        assert_eq!(
            RSplitOnceChar::<'：'>::call("键：值：尾"),
            Some(("键：值", "尾"))
        );
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn alloc_containers_first_and_last_work() {
        extern crate alloc;
        use alloc::collections::{BTreeMap, BTreeSet, LinkedList, VecDeque};

        let mut dq = VecDeque::new();
        dq.push_back(10_u8);
        dq.push_back(20);
        assert_eq!(First::call(&dq), Some(&10));
        assert_eq!(Last::call(&dq), Some(&20));

        let mut list = LinkedList::new();
        list.push_back(3_u8);
        list.push_back(9);
        assert_eq!(First::call(&list), Some(&3));
        assert_eq!(Last::call(&list), Some(&9));

        let mut bset = BTreeSet::new();
        bset.insert(5_u8);
        bset.insert(2);
        assert_eq!(First::call(&bset), Some(&2));
        assert_eq!(Last::call(&bset), Some(&5));

        let mut bmap = BTreeMap::new();
        bmap.insert(2_u8, "two");
        bmap.insert(8_u8, "eight");
        assert_eq!(First::call(&bmap), Some((&2_u8, "two")));
        assert_eq!(Last::call(&bmap), Some((&8_u8, "eight")));
    }
}
