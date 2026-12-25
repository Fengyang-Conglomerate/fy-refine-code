//! [`Len`], [`IsEmpty`], and [`IsNonEmpty`] implementations for `core` types (`CStr`).

use core::ffi::CStr;

use crate::pure::func::BaseFunc;
use crate::pure::ty::HasBase;

use super::{IsEmpty, IsNonEmpty, Len};

// SAFETY: `CStr::count_bytes` scans in O(n) to the trailing NUL and returns the stable payload byte count; terminating, side-effect free, and covers `CStr`/`CString`/`Box<CStr>`/`Cow<CStr>` and arbitrary `Subset` layers.
// Note: prefer the O(1) [`IsEmpty`] / [`IsNonEmpty`] predicates when only checking emptiness.
unsafe impl<'a, C: ?Sized + HasBase<Base = CStr>> BaseFunc<Len, &'a C> for CStr {
    type Output = usize;
    #[inline]
    fn call(s: &'a C) -> usize {
        s.as_base().count_bytes()
    }
}

// SAFETY: `CStr::is_empty` checks in O(1) whether the first byte is NUL, strictly complementary to `IsNonEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = CStr>> BaseFunc<IsEmpty, &'a C> for CStr {
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        s.as_base().is_empty()
    }
}

// SAFETY: Strictly complementary to `IsEmpty`.
unsafe impl<'a, C: ?Sized + HasBase<Base = CStr>> BaseFunc<IsNonEmpty, &'a C> for CStr {
    type Output = bool;
    #[inline]
    fn call(s: &'a C) -> bool {
        !s.as_base().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use core::ffi::CStr;

    use crate::func::cmp::GtConst;
    use crate::func::constant::{Const, Usize};
    use crate::func::len::{IsEmpty, IsNonEmpty, Len};
    use crate::func::wire::single::{ByRef, Then};
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    #[test]
    fn core_cstr_len_and_emptiness_work() {
        type LenGt2 = Then<Len, ByRef<GtConst<Const<Usize<2>>>>>;

        assert_eq!(Len::call(c""), 0);
        assert_eq!(Len::call(c"abc"), 3);
        assert!(IsEmpty::call(c""));
        assert!(IsNonEmpty::call(c"abc"));
        let checked_cstr: &Subset<IsNonEmpty, CStr> =
            Subset::try_from_ref(c"ok").expect("non-empty cstr");
        assert_eq!(Len::call(checked_cstr), 2);
        let gt2_cstr: &Subset<LenGt2, CStr> =
            Subset::try_from_ref(c"abc").expect("cstr count_bytes 3 > 2");
        assert_eq!(gt2_cstr.as_inner(), c"abc");
    }
}
