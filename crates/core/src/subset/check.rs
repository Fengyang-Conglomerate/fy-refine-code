//! Checked construction (`try_from_*`), lossless bidirectional exact proof entry points (`try_prove_*`), and nested promise rewriting methods (`promise_*_try_add_inner` / `promise_*_drop_inner` / `promise_*_swap_nested`) for [`Subset`].

use crate::pure::pred::{Not, PredOnView};
use crate::pure::view::HasView;

use super::Subset;
use super::exact::{
    CheckErr, CheckPredOnView, HasTrace, Mut, Proof, Ref, TraceOf, UnitTrace, Val, unit_trace,
};

impl<P: CheckPredOnView<T>, T: ?Sized + HasView> Subset<P, T> {
    /// Performs single-pass short-circuiting checked construction by value: returns [`Subset<P, T>`] on success, or [`CheckErr<Not<P>, T, Val>`] carrying the full counter-execution path and original value on failure (supports `?`).
    ///
    /// When `T` is already `Subset<Q, U>`, this method directly performs outer checked nesting without needing a separate wrapper method.
    ///
    /// ```
    /// use fy_refine_core::func::cmp::Gt0;
    /// use fy_refine_core::func::int::IsEven;
    /// use fy_refine_core::func::logic::AndFork;
    /// use fy_refine_core::subset::Subset;
    /// use fy_refine_core::subset::exact::OrBranch;
    ///
    /// let ok = Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(8).expect("8 > 0 && even");
    /// assert_eq!(*ok.as_inner(), 8);
    ///
    /// // 7 > 0 but odd; failure pinpoints branch 2 (`Gt0 && IsOdd`).
    /// let err = Subset::<AndFork<Gt0, IsEven>, i32>::try_from_val(7).expect_err("odd");
    /// match err.into_branch() {
    ///     OrBranch::Second(gt0_and_odd) => assert_eq!(*gt0_and_odd.as_inner(), 7),
    ///     OrBranch::First(_) => panic!("expected step 2 failure"),
    /// }
    /// ```
    ///
    /// The two-sided supertrait bound on [`PredOnView`] (via [`Pred`](crate::pure::pred::Pred)) statically catches paired predicates implemented on only one side:
    ///
    /// ```compile_fail,E0277
    /// use fy_refine_core::pure::func::PureFunc;
    /// use fy_refine_core::pure::pred::HasNot;
    /// use fy_refine_core::pure::view::HasView;
    /// use fy_refine_core::subset::exact::{BoolLeaf, LeafPred};
    /// use fy_refine_core::subset::Subset;
    ///
    /// struct IsOdd;
    /// struct IsEven;
    /// unsafe impl HasNot for IsOdd { type Not = IsEven; }
    /// unsafe impl HasNot for IsEven { type Not = IsOdd; }
    /// impl LeafPred for IsOdd { type Mode = BoolLeaf; }
    /// impl LeafPred for IsEven { type Mode = BoolLeaf; }
    ///
    /// struct BadFloat(f64);
    /// unsafe impl HasView for BadFloat {
    ///     type View = Self;
    ///     fn view(&self) -> &Self { self }
    /// }
    /// unsafe impl<'a> PureFunc<&'a BadFloat> for IsOdd {
    ///     type Output = bool;
    ///     fn call(x: &'a BadFloat) -> bool { x.0 == 1.0 }
    /// }
    ///
    /// let _ = Subset::<IsOdd, BadFloat>::try_from_val(BadFloat(1.5));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, T, Val>`] carrying the full counter-proof and original value when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_from_val(val: T) -> Result<Self, CheckErr<Not<P>, T, Val>>
    where
        T: Sized,
    {
        Self::try_prove_val(val).map(Proof::into_subset)
    }

    /// Performs single-pass short-circuiting checked construction by shared reference (natively supports `T: ?Sized` such as `str` and `[u8]`, preserving lifetime `'a`).
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, T, Ref<'a>>`] carrying the full counter-proof and `&'a T` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_from_ref<'a>(val: &'a T) -> Result<&'a Self, CheckErr<Not<P>, T, Ref<'a>>>
    where
        T: 'a,
    {
        Self::try_prove_ref(val).map(Proof::into_subset)
    }

    /// Performs single-pass short-circuiting checked construction by exclusive mutable reference (natively supports `T: ?Sized`; on failure, `err.into_inner()` safely returns `&'a mut T` for in-place repair).
    ///
    /// # Errors
    ///
    /// Returns the owned error handle [`CheckErr<Not<P>, T, Mut<'a>>`] when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_from_mut<'a>(val: &'a mut T) -> Result<&'a mut Self, CheckErr<Not<P>, T, Mut<'a>>>
    where
        T: 'a,
    {
        Self::try_prove_mut(val).map(Proof::into_subset)
    }

    /// Performs single-pass short-circuiting lossless bidirectional exact verification by value: returns [`Proof<P, T, Val>`] on success, or [`CheckErr<Not<P>, T, Val>`] on failure.
    ///
    /// Suitable when you need to losslessly distinguish passing branches of [`OrFork`](crate::func::logic::OrFork) / [`XorFork`](crate::func::logic::XorFork) / [`IffFork`](crate::func::logic::IffFork)
    /// or drive pattern-matching control flow; convert to [`Subset<P, T>`] at zero cost via `.into_subset()` or `From`.
    ///
    /// ```
    /// use fy_refine_core::func::cmp::{Gt0, Lt0};
    /// use fy_refine_core::func::logic::OrFork;
    /// use fy_refine_core::subset::Subset;
    /// use fy_refine_core::subset::exact::OrBranch;
    ///
    /// let proof = Subset::<OrFork<Lt0, Gt0>, i32>::try_prove_val(5).expect("non-zero");
    /// match proof.into_branch() {
    ///     OrBranch::Second(ge0_and_gt0) => assert_eq!(*ge0_and_gt0.as_inner(), 5),
    ///     OrBranch::First(_) => panic!("expected positive branch"),
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, T, Val>`] carrying the full counter-proof and original value when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_prove_val(val: T) -> Result<Proof<P, T, Val>, CheckErr<Not<P>, T, Val>>
    where
        T: Sized,
    {
        match P::decide(val.view()) {
            // SAFETY: `P::decide` returning `Ok(trace)` guarantees `P` holds on `val.view()` and `trace` accurately records the path.
            Ok(trace) => Ok(unsafe { Proof::from_parts_unchecked(trace, val) }),
            // SAFETY: `P::decide` returning `Err(trace)` guarantees `Not<P>` holds on `val.view()` and `trace` accurately records the path.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }

    /// Performs single-pass short-circuiting lossless bidirectional exact verification by shared reference (natively supports `T: ?Sized`, preserving lifetime `'a`).
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<Not<P>, T, Ref<'a>>`] carrying the full counter-proof and `&'a T` when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_prove_ref<'a>(
        val: &'a T,
    ) -> Result<Proof<P, T, Ref<'a>>, CheckErr<Not<P>, T, Ref<'a>>>
    where
        T: 'a,
    {
        match P::decide(val.view()) {
            // SAFETY: `P::decide` returning `Ok(trace)` guarantees `P` holds for the borrow lifetime.
            Ok(trace) => Ok(unsafe { Proof::from_parts_unchecked(trace, val) }),
            // SAFETY: `P::decide` returning `Err(trace)` guarantees `Not<P>` holds for the borrow lifetime.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }

    /// Performs single-pass short-circuiting lossless bidirectional exact verification by exclusive mutable reference (natively supports `T: ?Sized`; on failure, `.into_inner()` returns `&'a mut T`).
    ///
    /// # Errors
    ///
    /// Returns the owned error handle [`CheckErr<Not<P>, T, Mut<'a>>`] when `P::call(val.view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn try_prove_mut<'a>(
        val: &'a mut T,
    ) -> Result<Proof<P, T, Mut<'a>>, CheckErr<Not<P>, T, Mut<'a>>>
    where
        T: 'a,
    {
        match P::decide(val.view()) {
            // SAFETY: `P::decide` returned `Ok(trace)` and the exclusive borrow prevents external mutation.
            Ok(trace) => Ok(unsafe { Proof::from_parts_unchecked(trace, val) }),
            // SAFETY: `P::decide` returned `Err(trace)` and the exclusive borrow prevents external mutation.
            Err(trace) => Err(unsafe { CheckErr::from_parts_unchecked(trace, val) }),
        }
    }
}

impl<Q: PredOnView<T>, T: ?Sized + HasView> Subset<Q, T> {
    /// Upgrades a shared borrow to an exact proof handle [`Proof<Q, T, Ref<'_>>`] at zero cost (available only when `Q` has a unique zero-sized branchless trace [`UnitTrace`],
    /// allowing already-materialized composite subsets like `Subset<Then<Proj<0>, AndFork<...>>, T>` to continue invoking `promise_as_drop_{first,second}` in safe code).
    #[inline]
    pub fn as_proof(&self) -> Proof<Q, T, Ref<'_>>
    where
        Q: HasTrace,
        TraceOf<Q>: UnitTrace,
    {
        // SAFETY: `self` statically witnesses `Q` on `self.as_inner().view()`, and `TraceOf<Q>: UnitTrace` has a unique zero-sized canonical trace.
        unsafe { Proof::from_parts_unchecked(unit_trace(), self.as_inner()) }
    }

    /// Upgrades by value to an exact proof handle [`Proof<Q, T, Val>`] at zero cost (available only when `Q` has a unique zero-sized branchless trace [`UnitTrace`]).
    #[inline]
    pub fn into_proof(self) -> Proof<Q, T, Val>
    where
        T: Sized,
        Q: HasTrace,
        TraceOf<Q>: UnitTrace,
    {
        // SAFETY: `self` statically witnesses `Q` on `self.as_inner().view()`, and `TraceOf<Q>: UnitTrace` has a unique zero-sized canonical trace.
        unsafe { Proof::from_parts_unchecked(unit_trace(), self.into_inner()) }
    }

    /// Inserts a new inner promise `P` by value while keeping outer promise `Q` intact: evaluates `P(self.as_inner().view())` once,
    /// partitioning the inner carrier `T` by excluded middle into `Subset<Q, Subset<P, T>>` or `Subset<Q, Subset<Not<P>, T>>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(Subset<Q, Subset<Not<P>, T>>)` preserving outer promise `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_into_try_add_inner<P: PredOnView<T>>(
        self,
    ) -> Result<Subset<Q, Subset<P, T>>, Subset<Q, Subset<Not<P>, T>>>
    where
        T: Sized,
        Q: PredOnView<Subset<P, T>> + PredOnView<Subset<Not<P>, T>>,
    {
        let raw = self.into_inner();
        if P::call(raw.view()) {
            // SAFETY: Just verified `P(raw.view()) == true`, and `self` witnesses `Q`; by `PureFunc` subset evaluation coherence, `Q` also holds on `Subset<P, T::View>`.
            let inner_ok: Subset<P, T> = unsafe { Subset::from_val_unchecked(raw) };
            // SAFETY: Same as above.
            Ok(unsafe { Subset::from_val_unchecked(inner_ok) })
        } else {
            // SAFETY: `P(raw.view()) == false` implies `Not<P>` by the `HasNot` complementarity contract, and `Q` also holds on `Subset<Not<P>, T::View>`.
            let inner_err: Subset<Not<P>, T> = unsafe { Subset::from_val_unchecked(raw) };
            // SAFETY: Same as above.
            Err(unsafe { Subset::from_val_unchecked(inner_err) })
        }
    }

    /// Inserts a new inner promise `P` by shared reference (supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns `Err(&Subset<Q, Subset<Not<P>, T>>)` preserving outer promise `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_try_add_inner<P: PredOnView<T>>(
        &self,
    ) -> Result<&Subset<Q, Subset<P, T>>, &Subset<Q, Subset<Not<P>, T>>>
    where
        Q: PredOnView<Subset<P, T>> + PredOnView<Subset<Not<P>, T>>,
    {
        let raw = self.as_inner();
        if P::call(raw.view()) {
            // SAFETY: Original reference witnesses `Q` and we just verified `P`; by subset evaluation coherence, `Q` continues to hold on `Subset<P, T>`.
            let inner_ok: &Subset<P, T> = unsafe { Subset::from_ref_unchecked(raw) };
            // SAFETY: Same as above.
            Ok(unsafe { Subset::from_ref_unchecked(inner_ok) })
        } else {
            // SAFETY: Same as above; the `HasNot` complementarity contract guarantees `Not<P>` holds.
            let inner_err: &Subset<Not<P>, T> = unsafe { Subset::from_ref_unchecked(raw) };
            // SAFETY: Same as above.
            Err(unsafe { Subset::from_ref_unchecked(inner_err) })
        }
    }

    /// Inserts a new inner promise `P` by exclusive mutable reference (supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns `Err(&mut Subset<Q, Subset<Not<P>, T>>)` preserving outer promise `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_mut_try_add_inner<P: PredOnView<T>>(
        &mut self,
    ) -> Result<&mut Subset<Q, Subset<P, T>>, &mut Subset<Q, Subset<Not<P>, T>>>
    where
        Q: PredOnView<Subset<P, T>> + PredOnView<Subset<Not<P>, T>>,
    {
        let ok = P::call(self.as_inner().view());
        // SAFETY: Only reinterpreting the exclusive borrow into a stronger transparent `Subset` wrapper without mutating the underlying value; existing `Q` invariant is preserved.
        let raw = unsafe { self.as_inner_mut() };
        if ok {
            // SAFETY: Just verified `P` and `self` witnesses `Q`; by subset evaluation coherence, `Q` holds on `Subset<P, T>`.
            let inner_ok: &mut Subset<P, T> = unsafe { Subset::from_mut_unchecked(raw) };
            // SAFETY: Same as above.
            Ok(unsafe { Subset::from_mut_unchecked(inner_ok) })
        } else {
            // SAFETY: Same as above; the `HasNot` complementarity contract guarantees `Not<P>` holds.
            let inner_err: &mut Subset<Not<P>, T> = unsafe { Subset::from_mut_unchecked(raw) };
            // SAFETY: Same as above.
            Err(unsafe { Subset::from_mut_unchecked(inner_err) })
        }
    }
}

impl<Q, P, T> Subset<Q, Subset<P, T>>
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
{
    /// Drops the inner promise `P` by value without runtime checks while retaining outer promise `Q`: `Subset<Q, Subset<P, T>> -> Subset<Q, T>` (zero runtime cost).
    ///
    /// Requires `Q` to also be defined on `T` (`Q: PredOnView<T>`); if `Q` is a specialized predicate that depends on inner `P` holding, the compiler statically rejects erasing `P`:
    ///
    /// ```compile_fail,E0277
    /// use fy_refine_core::func::len::IsNonEmpty;
    /// use fy_refine_core::pure::func::PureFunc;
    /// use fy_refine_core::pure::pred::AutoNot;
    /// use fy_refine_core::pure::view::SliceView;
    /// use fy_refine_core::subset::Subset;
    ///
    /// struct FirstIsZero;
    /// impl AutoNot for FirstIsZero {}
    /// // `FirstIsZero` is defined only on `&Subset<IsNonEmpty, SliceView<u8>>`, not on bare `SliceView<u8>`.
    /// unsafe impl<'a> PureFunc<&'a Subset<IsNonEmpty, SliceView<u8>>> for FirstIsZero {
    ///     type Output = bool;
    ///     fn call(s: &'a Subset<IsNonEmpty, SliceView<u8>>) -> bool { s.as_inner().first() == Some(&0) }
    /// }
    ///
    /// fn reject_dropping_prerequisite(s: &Subset<FirstIsZero, Subset<IsNonEmpty, [u8]>>) {
    ///     // Statically forbids removing prerequisite `IsNonEmpty` while retaining `FirstIsZero`.
    ///     let _ = s.promise_as_drop_inner();
    /// }
    /// ```
    #[must_use]
    #[inline]
    pub const fn promise_into_drop_inner(self) -> Subset<Q, T>
    where
        T: Sized,
        Q: PredOnView<T>,
    {
        let raw: T = self.into_inner().into_inner();
        // SAFETY: `self` witnesses `Q` on `Subset<P, T>::View`; by `PureFunc` subset evaluation coherence, `Q` also holds on `T::View`.
        unsafe { Subset::from_val_unchecked(raw) }
    }

    /// Drops the inner promise `P` by shared reference without runtime checks (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_drop_inner(&self) -> &Subset<Q, T>
    where
        Q: PredOnView<T>,
    {
        let raw: &T = self.as_inner().as_inner();
        // SAFETY: Same as above.
        unsafe { Subset::from_ref_unchecked(raw) }
    }

    /// Swaps two independent nested refinement promises by value without runtime checks: `Subset<Q, Subset<P, T>> -> Subset<P, Subset<Q, T>>` (zero runtime cost).
    #[must_use]
    #[inline]
    pub const fn promise_into_swap_nested(self) -> Subset<P, Subset<Q, T>>
    where
        T: Sized,
        P: PredOnView<Subset<Q, T>>,
        Q: PredOnView<T>,
    {
        let raw: T = self.into_inner().into_inner();
        // SAFETY: Outer `self` witnesses `Q`, which reduces to `Q` on `T` by subset evaluation coherence.
        let sub_q: Subset<Q, T> = unsafe { Subset::from_val_unchecked(raw) };
        // SAFETY: Inner `self` witnesses `P`, which lifts to `P` on `Subset<Q, T>` by subset evaluation coherence.
        unsafe { Subset::from_val_unchecked(sub_q) }
    }

    /// Swaps two independent nested refinement promises by shared reference without runtime checks (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_swap_nested(&self) -> &Subset<P, Subset<Q, T>>
    where
        P: PredOnView<Subset<Q, T>>,
        Q: PredOnView<T>,
    {
        let raw: &T = self.as_inner().as_inner();
        // SAFETY: Same as above.
        let sub_q: &Subset<Q, T> = unsafe { Subset::from_ref_unchecked(raw) };
        // SAFETY: Same as above.
        unsafe { Subset::from_ref_unchecked(sub_q) }
    }

    /// Swaps two independent nested refinement promises by exclusive mutable reference without runtime checks (logically equivalent rewrite; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_swap_nested(&mut self) -> &mut Subset<P, Subset<Q, T>>
    where
        P: PredOnView<Subset<Q, T>>,
        Q: PredOnView<T>,
    {
        // SAFETY: Only reinterpreting transparent wrappers; swapping independent promises is logically equivalent, so any valid write through the returned reference preserves both `P` and `Q`.
        let inner: &mut Subset<P, T> = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        let raw: &mut T = unsafe { inner.as_inner_mut() };
        // SAFETY: Outer `self` witnesses `Q`, which reduces to `Q` on `T` by subset evaluation coherence.
        let sub_q: &mut Subset<Q, T> = unsafe { Subset::from_mut_unchecked(raw) };
        // SAFETY: Inner `self` witnesses `P`, which lifts to `P` on `Subset<Q, T>` by subset evaluation coherence.
        unsafe { Subset::from_mut_unchecked(sub_q) }
    }
}

#[cfg(test)]
mod tests {
    use crate::func::cmp::{Ge0, GeConst, Gt0, GtConst, Le0, LeConst, LtConst};
    use crate::func::constant::{Const, U8};
    use crate::func::int::IsEven;
    use crate::func::len::IsNonEmpty;
    use crate::func::logic::OrFork;
    use crate::pure::func::PureFunc;
    use crate::pure::pred::AutoNot;
    use crate::pure::view::SliceView;
    use crate::subset::Subset;
    use crate::subset::exact::OrBranch;

    struct FirstByteNonZero;
    impl AutoNot for FirstByteNonZero {}
    // SAFETY: `s` is statically guaranteed non-empty by `Subset<IsNonEmpty, SliceView<u8>>`; reading `first()` always terminates with no side effects.
    unsafe impl<'a> PureFunc<&'a Subset<IsNonEmpty, SliceView<u8>>> for FirstByteNonZero {
        type Output = bool;
        fn call(s: &'a Subset<IsNonEmpty, SliceView<u8>>) -> bool {
            s.as_inner().first().is_some_and(|b| *b != 0)
        }
    }

    #[test]
    fn predicate_check_val_ref_mut_and_nested_try_from_work() {
        type Gt10 = GtConst<Const<U8<10>>>;
        type EvenOrGt10 = OrFork<IsEven, Gt10>;

        let ok_val: Subset<Gt10, u8> = Subset::try_from_val(25_u8).expect("25 > 10");
        assert_eq!(ok_val, 25_u8);
        assert_eq!(*ok_val.as_base(), 25_u8);

        let err_val: Subset<LeConst<Const<U8<10>>>, u8> = Subset::<Gt10, u8>::try_from_val(10_u8)
            .expect_err("10 <= 10")
            .into_subset();
        assert_eq!(err_val, 10_u8);

        // `Gt0` / `IsEven` inherit automatically across arbitrary `Subset` layers via `HasBase`.
        let pos: Subset<Gt0, i32> = Subset::try_from_val(14_i32).expect("14 > 0");
        let pos_even: Subset<IsEven, Subset<Gt0, i32>> =
            Subset::try_from_val(pos).expect("14 is even");
        assert_eq!(*pos_even.as_base(), 14);
        let swapped_pos_even: Subset<Gt0, Subset<IsEven, i32>> =
            pos_even.promise_into_swap_nested();
        assert_eq!(*swapped_pos_even.as_base(), 14);

        let data: &[u8] = &[7_u8, 8_u8];
        let non_empty_ref: &Subset<IsNonEmpty, [u8]> =
            Subset::try_from_ref(data).expect("non-empty");
        let dep_ok: &Subset<FirstByteNonZero, Subset<IsNonEmpty, [u8]>> =
            Subset::try_from_ref(non_empty_ref).expect("first != 0");
        assert_eq!(dep_ok.as_base(), &[7_u8, 8_u8][..]);

        let zero_head: &mut [u8] = &mut [0_u8, 9_u8];
        let non_empty_mut: &mut Subset<IsNonEmpty, [u8]> =
            Subset::try_from_mut(zero_head).expect("non-empty");
        let dep_err =
            Subset::<FirstByteNonZero, _>::try_from_mut(non_empty_mut).expect_err("first == 0");
        assert_eq!(dep_err.as_base(), &[0_u8, 9_u8][..]);
        // On failure, `try_from_mut` safely returns the inner `&mut Subset<IsNonEmpty, [u8]>`.
        let recovered_mut: &mut Subset<IsNonEmpty, [u8]> = dep_err.into_inner();
        assert_eq!(recovered_mut.as_base(), &[0_u8, 9_u8][..]);

        // Outer `try_prove_{val,ref,mut}` losslessly preserves positive branch proofs of composite predicates.
        let mut pos_u8: Subset<Gt0, u8> = Subset::try_from_val(15_u8).expect("15 > 0");
        match Subset::<EvenOrGt10, _>::try_prove_ref(&pos_u8)
            .expect("15 > 10")
            .into_branch()
        {
            OrBranch::Second(p) => assert_eq!(*p.into_subset().as_base(), 15_u8),
            OrBranch::First(_) => panic!("15 is odd, must hit second branch"),
        }
        {
            let proof_mut = Subset::<EvenOrGt10, _>::try_prove_mut(&mut pos_u8).expect("15 > 10");
            assert_eq!(*proof_mut.into_subset().as_base(), 15_u8);
        }
        match Subset::<EvenOrGt10, _>::try_prove_val(pos_u8)
            .expect("15 > 10")
            .into_branch()
        {
            OrBranch::Second(p) => assert_eq!(*p.into_subset().as_base(), 15_u8),
            OrBranch::First(_) => panic!("15 is odd, must hit second branch"),
        }
    }

    #[test]
    fn promise_inner_add_drop_and_swap_nested_work() {
        type Lt100 = LtConst<Const<U8<100>>>;
        type Ge100 = GeConst<Const<U8<100>>>;

        let under_100: Subset<Lt100, u8> = Subset::try_from_val(42_u8).expect("42 < 100");
        let nested: Subset<Lt100, Subset<Gt0, u8>> = under_100
            .promise_into_try_add_inner::<Gt0>()
            .expect("42 > 0");
        assert_eq!(*nested.as_base(), 42_u8);

        let zero_under_100: Subset<Lt100, u8> = Subset::try_from_val(0_u8).expect("0 < 100");
        let zero_err: Subset<Lt100, Subset<Le0, u8>> = zero_under_100
            .promise_into_try_add_inner::<Gt0>()
            .expect_err("0 <= 0");
        assert_eq!(*zero_err.as_base(), 0_u8);

        let mut raw_fifty: Subset<Lt100, u8> = Subset::try_from_val(50_u8).expect("50 < 100");
        {
            let nested_ref: &Subset<Lt100, Subset<Gt0, u8>> =
                raw_fifty.promise_as_try_add_inner::<Gt0>().expect("50 > 0");
            let swapped_ref: &Subset<Gt0, Subset<Lt100, u8>> = nested_ref.promise_as_swap_nested();
            let dropped_ref: &Subset<Gt0, u8> = swapped_ref.promise_as_drop_inner();
            assert_eq!(*dropped_ref.as_base(), 50_u8);
        }
        {
            let nested_mut: &mut Subset<Lt100, Subset<Gt0, u8>> = raw_fifty
                .promise_as_mut_try_add_inner::<Gt0>()
                .expect("50 > 0");
            let swapped_mut: &mut Subset<Gt0, Subset<Lt100, u8>> =
                nested_mut.promise_as_mut_swap_nested();
            let inner_77 = Subset::<Lt100, u8>::try_from_val(77_u8).expect("77 < 100");
            let replacement: Subset<Gt0, Subset<Lt100, u8>> =
                Subset::try_from_val(inner_77).expect("77 > 0");
            *swapped_mut = replacement;
        }
        assert_eq!(*raw_fifty.as_base(), 77_u8);

        let swapped: Subset<Gt0, Subset<Lt100, u8>> = nested.promise_into_swap_nested();
        let only_gt0: Subset<Gt0, u8> = swapped.promise_into_drop_inner();
        let over_100_check: Subset<Ge100, Subset<Ge0, u8>> = {
            let big_pos: Subset<Ge0, u8> = Subset::try_from_val(150_u8).expect("150 >= 0");
            Subset::<Lt100, _>::try_from_val(big_pos)
                .expect_err("150 >= 100")
                .into_subset()
        };
        assert_eq!(*only_gt0.as_base(), 42_u8);
        assert_eq!(*over_100_check.as_base(), 150_u8);
    }
}
