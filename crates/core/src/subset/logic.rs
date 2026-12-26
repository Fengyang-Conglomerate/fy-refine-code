//! Systematic promise rewriting methods combining [`Subset`] with [`AndFork`] / [`OrFork`] logical operators:
//!
//! - Same-layer conjunctive insertion (including exact proof variants for branchless existing promises): `promise_{into,as,as_mut}_try_add_{first,second}`, `promise_{into,as}_try_add_{first,second}_proof`;
//! - One-sided conjunctive projection: `promise_{into,as}_drop_{first,second}`;
//! - Disjunctive weakening: `promise_{into,as}_relax_or_{first,second}`;
//! - Logically equivalent commutation: `promise_{into,as,as_mut}_swap_{and,or}`;
//! - Equivalent nesting and flattening: `promise_{into,as,as_mut}_nest_{first,second}_inner`, `promise_{into,as,as_mut}_flatten_{inner,outer}_first`.

use crate::func::logic::{AndFork, OrFork};
use crate::pure::pred::{Not, PredOnView};
use crate::pure::view::HasView;
use crate::subset::Subset;
use crate::subset::exact::{
    AndTrace, CheckErr, CheckPredOnView, HasTrace, NoBranchTrace, Proof, Ref, TraceOf, Val,
    unit_trace,
};

macro_rules! impl_single_layer_retag {
    (
        $(#[$val_meta:meta])* $val_fn:ident $(<$P:ident : PredOnView<T>>)? -> $OutP:ty,
        $(#[$ref_meta:meta])* $ref_fn:ident
        $(where $($bounds:tt)+)?
    ) => {
        $(#[$val_meta])*
        #[must_use]
        #[inline]
        pub const fn $val_fn $(<$P: PredOnView<T>>)? (self) -> Subset<$OutP, T>
        where
            T: Sized,
            $($($bounds)+)?
        {
            // SAFETY: Call-site type bounds statically entail that the target predicate holds on the same underlying pure observation view.
            unsafe { Subset::from_val_unchecked(self.into_inner()) }
        }

        $(#[$ref_meta])*
        #[must_use]
        #[inline]
        pub const fn $ref_fn $(<$P: PredOnView<T>>)? (&self) -> &Subset<$OutP, T>
        $(where $($bounds)+)?
        {
            // SAFETY: Call-site type bounds statically entail that the target predicate continues to hold for the borrow lifetime.
            unsafe { Subset::from_ref_unchecked(self.as_inner()) }
        }
    };
}

macro_rules! impl_single_layer_equiv {
    (
        $(#[$val_meta:meta])* $val_fn:ident -> $OutP:ty,
        $(#[$ref_meta:meta])* $ref_fn:ident,
        $(#[$mut_meta:meta])* $mut_fn:ident
        where $($bounds:tt)+
    ) => {
        impl_single_layer_retag!(
            $(#[$val_meta])* $val_fn -> $OutP,
            $(#[$ref_meta])* $ref_fn
            where $($bounds)+
        );

        $(#[$mut_meta])*
        #[must_use]
        #[inline]
        pub const fn $mut_fn(&mut self) -> &mut Subset<$OutP, T>
        where
            $($bounds)+
        {
            // SAFETY: Logically equivalent rewrite preserves bidirectional implication, so any valid write through the returned reference preserves the original invariant.
            let raw: &mut T = unsafe { self.as_inner_mut() };
            // SAFETY: Same as above; transparent wrapper reinterpretation preserves layout and lifetime.
            unsafe { Subset::from_mut_unchecked(raw) }
        }
    };
}

impl<Q: PredOnView<T>, T: ?Sized + HasView> Subset<Q, T> {
    /// Checks and prepends a new conjunctive promise `P` at position 1 by value: keeps the single-layer carrier `T`, evaluates `P(self.as_inner().view())` once,
    /// and partitions by excluded middle into `AndFork<P, Q>` or `AndFork<Not<P>, Q>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(Subset<AndFork<Not<P>, Q>, T>)` preserving the existing promise `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_into_try_add_first<P: PredOnView<T>>(
        self,
    ) -> Result<Subset<AndFork<P, Q>, T>, Subset<AndFork<Not<P>, Q>, T>>
    where
        T: Sized,
    {
        let ok = P::call(self.as_inner().view());
        let raw = self.into_inner();
        if ok {
            // SAFETY: Just verified `P(raw.view()) == true` and the original instance witnesses `Q(raw.view()) == true`.
            Ok(unsafe { Subset::from_val_unchecked(raw) })
        } else {
            // SAFETY: `P == false` implies `Not<P>(raw.view()) == true` by the `HasNot` complementarity contract, and `Q` still holds.
            Err(unsafe { Subset::from_val_unchecked(raw) })
        }
    }

    /// Checks and prepends a new conjunctive promise `P` at position 1 by shared reference (supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns `Err(&Subset<AndFork<Not<P>, Q>, T>)` preserving `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_try_add_first<P: PredOnView<T>>(
        &self,
    ) -> Result<&Subset<AndFork<P, Q>, T>, &Subset<AndFork<Not<P>, Q>, T>> {
        let raw = self.as_inner();
        if P::call(raw.view()) {
            // SAFETY: Just verified `P` and the original borrow witnesses `Q`, so `AndFork<P, Q>` holds for the borrow lifetime.
            Ok(unsafe { Subset::from_ref_unchecked(raw) })
        } else {
            // SAFETY: Same as above; the `HasNot` complementarity contract guarantees both `Not<P>` and `Q` hold.
            Err(unsafe { Subset::from_ref_unchecked(raw) })
        }
    }

    /// Checks and prepends a new conjunctive promise `P` at position 1 by exclusive mutable reference (supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns `Err(&mut Subset<AndFork<Not<P>, Q>, T>)` preserving `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_mut_try_add_first<P: PredOnView<T>>(
        &mut self,
    ) -> Result<&mut Subset<AndFork<P, Q>, T>, &mut Subset<AndFork<Not<P>, Q>, T>> {
        let ok = P::call(self.as_inner().view());
        // SAFETY: Only reinterpreting the mutable reference into a stronger transparent `Subset` wrapper without mutating the underlying value.
        let raw = unsafe { self.as_inner_mut() };
        if ok {
            // SAFETY: Both `P` and `Q` hold on the current pure observation view and remain valid for the exclusive borrow.
            Ok(unsafe { Subset::from_mut_unchecked(raw) })
        } else {
            // SAFETY: Both `Not<P>` and `Q` hold on the current pure observation view and remain valid for the exclusive borrow.
            Err(unsafe { Subset::from_mut_unchecked(raw) })
        }
    }

    /// Checks and appends a new conjunctive promise `P` at position 2 by value: keeps the single-layer carrier `T`, evaluates `P(self.as_inner().view())` once,
    /// and partitions by excluded middle into `AndFork<Q, P>` or `AndFork<Q, Not<P>>`.
    ///
    /// # Errors
    ///
    /// Returns `Err(Subset<AndFork<Q, Not<P>>, T>)` preserving `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_into_try_add_second<P: PredOnView<T>>(
        self,
    ) -> Result<Subset<AndFork<Q, P>, T>, Subset<AndFork<Q, Not<P>>, T>>
    where
        T: Sized,
    {
        let ok = P::call(self.as_inner().view());
        let raw = self.into_inner();
        if ok {
            // SAFETY: The original instance witnesses `Q(raw.view()) == true`, and we just verified `P(raw.view()) == true`.
            Ok(unsafe { Subset::from_val_unchecked(raw) })
        } else {
            // SAFETY: The original instance witnesses `Q(raw.view()) == true`, and `P == false` implies `Not<P>(raw.view()) == true` via `HasNot`.
            Err(unsafe { Subset::from_val_unchecked(raw) })
        }
    }

    /// Checks and appends a new conjunctive promise `P` at position 2 by shared reference (supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns `Err(&Subset<AndFork<Q, Not<P>>, T>)` preserving `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_try_add_second<P: PredOnView<T>>(
        &self,
    ) -> Result<&Subset<AndFork<Q, P>, T>, &Subset<AndFork<Q, Not<P>>, T>> {
        let raw = self.as_inner();
        if P::call(raw.view()) {
            // SAFETY: The original borrow witnesses `Q` and we just verified `P`, so `AndFork<Q, P>` holds for the borrow lifetime.
            Ok(unsafe { Subset::from_ref_unchecked(raw) })
        } else {
            // SAFETY: Same as above; the `HasNot` complementarity contract guarantees `Not<P>` holds.
            Err(unsafe { Subset::from_ref_unchecked(raw) })
        }
    }

    /// Checks and appends a new conjunctive promise `P` at position 2 by exclusive mutable reference (supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns `Err(&mut Subset<AndFork<Q, Not<P>>, T>)` preserving `Q` when `P::call(self.as_inner().view()) == false`.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_mut_try_add_second<P: PredOnView<T>>(
        &mut self,
    ) -> Result<&mut Subset<AndFork<Q, P>, T>, &mut Subset<AndFork<Q, Not<P>>, T>> {
        let ok = P::call(self.as_inner().view());
        // SAFETY: Only reinterpreting the mutable reference into a stronger transparent `Subset` wrapper without mutating the underlying value.
        let raw = unsafe { self.as_inner_mut() };
        if ok {
            // SAFETY: Both `Q` and `P` hold on the current pure observation view and remain valid for the exclusive borrow.
            Ok(unsafe { Subset::from_mut_unchecked(raw) })
        } else {
            // SAFETY: Both `Q` and `Not<P>` hold on the current pure observation view and remain valid for the exclusive borrow.
            Err(unsafe { Subset::from_mut_unchecked(raw) })
        }
    }

    /// Checks and prepends a new conjunctive promise `P` at position 1 by value (bidirectional exact proof variant):
    /// available only when existing promise `Q` has a branchless trace ([`NoBranchTrace`]), synthesizing an exact [`Proof`] / [`CheckErr`] at zero cost without re-evaluating `Q`.
    ///
    /// Note: no `as_mut` variant is provided for this family because `Proof<AndFork<P, Q>, T, Mut<'_>>` can safely expose bare `&mut T` via `into_inner()`,
    /// which would bypass the existing `Q` invariant guard if constructed directly from `&mut Subset<Q, T>`; for exact verification on mutable references, use [`Subset::<P, _>::try_prove_mut`](Subset::try_prove_mut).
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<AndFork<Not<P>, Q>, T, Val>`] carrying the full `Not<P>` branch trace and existing promise `Q` when `P::decide(self.as_inner().view())` fails.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_into_try_add_first_proof<P: CheckPredOnView<T>>(
        self,
    ) -> Result<Proof<AndFork<P, Q>, T, Val>, CheckErr<AndFork<Not<P>, Q>, T, Val>>
    where
        T: Sized,
        Q: HasTrace,
        TraceOf<Q>: NoBranchTrace,
    {
        let res = P::decide(self.as_inner().view());
        let raw = self.into_inner();
        match res {
            Ok(pt) => {
                // SAFETY: `P::decide` just witnessed `P`, and `self` witnesses branchless `Q`;
                // `unit_trace::<TraceOf<Q>>()` synthesizes the unique canonical branchless trace at zero cost.
                Ok(unsafe { Proof::from_parts_unchecked(AndTrace(pt, unit_trace()), raw) })
            }
            Err(npt) => {
                // SAFETY: `P::decide` witnessed `Not<P>`, and `self` witnesses branchless `Q`.
                Err(unsafe { CheckErr::from_parts_unchecked(AndTrace(npt, unit_trace()), raw) })
            }
        }
    }

    /// Checks and prepends a new conjunctive promise `P` at position 1 by shared reference (bidirectional exact proof variant; supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<AndFork<Not<P>, Q>, T, Ref<'a>>`] when `P::decide(self.as_inner().view())` fails.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_try_add_first_proof<'a, P: CheckPredOnView<T>>(
        &'a self,
    ) -> Result<Proof<AndFork<P, Q>, T, Ref<'a>>, CheckErr<AndFork<Not<P>, Q>, T, Ref<'a>>>
    where
        T: 'a,
        Q: HasTrace,
        TraceOf<Q>: NoBranchTrace,
    {
        let raw = self.as_inner();
        match P::decide(raw.view()) {
            Ok(pt) => {
                // SAFETY: `P::decide` witnesses `P` for the borrow lifetime, and `self` witnesses branchless `Q`.
                Ok(unsafe { Proof::from_parts_unchecked(AndTrace(pt, unit_trace()), raw) })
            }
            Err(npt) => {
                // SAFETY: `P::decide` witnesses `Not<P>` for the borrow lifetime, and `self` witnesses branchless `Q`.
                Err(unsafe { CheckErr::from_parts_unchecked(AndTrace(npt, unit_trace()), raw) })
            }
        }
    }

    /// Checks and appends a new conjunctive promise `P` at position 2 by value (bidirectional exact proof variant):
    /// available only when existing promise `Q` has a branchless trace ([`NoBranchTrace`]), synthesizing an exact [`Proof`] / [`CheckErr`] at zero cost without re-evaluating `Q`.
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<AndFork<Q, Not<P>>, T, Val>`] when `P::decide(self.as_inner().view())` fails.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_into_try_add_second_proof<P: CheckPredOnView<T>>(
        self,
    ) -> Result<Proof<AndFork<Q, P>, T, Val>, CheckErr<AndFork<Q, Not<P>>, T, Val>>
    where
        T: Sized,
        Q: HasTrace,
        TraceOf<Q>: NoBranchTrace,
    {
        let res = P::decide(self.as_inner().view());
        let raw = self.into_inner();
        match res {
            Ok(pt) => {
                // SAFETY: `self` witnesses branchless `Q`, and `P::decide` just witnessed `P`.
                Ok(unsafe { Proof::from_parts_unchecked(AndTrace(unit_trace(), pt), raw) })
            }
            Err(npt) => {
                // SAFETY: `self` witnesses branchless `Q`, and `P::decide` witnessed `Not<P>`.
                Err(unsafe { CheckErr::from_parts_unchecked(AndTrace(unit_trace(), npt), raw) })
            }
        }
    }

    /// Checks and appends a new conjunctive promise `P` at position 2 by shared reference (bidirectional exact proof variant; supports `T: ?Sized`).
    ///
    /// # Errors
    ///
    /// Returns [`CheckErr<AndFork<Q, Not<P>>, T, Ref<'a>>`] when `P::decide(self.as_inner().view())` fails.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn promise_as_try_add_second_proof<'a, P: CheckPredOnView<T>>(
        &'a self,
    ) -> Result<Proof<AndFork<Q, P>, T, Ref<'a>>, CheckErr<AndFork<Q, Not<P>>, T, Ref<'a>>>
    where
        T: 'a,
        Q: HasTrace,
        TraceOf<Q>: NoBranchTrace,
    {
        let raw = self.as_inner();
        match P::decide(raw.view()) {
            Ok(pt) => {
                // SAFETY: `self` witnesses branchless `Q` and `P::decide` witnesses `P` for the borrow lifetime.
                Ok(unsafe { Proof::from_parts_unchecked(AndTrace(unit_trace(), pt), raw) })
            }
            Err(npt) => {
                // SAFETY: `self` witnesses branchless `Q` and `P::decide` witnesses `Not<P>` for the borrow lifetime.
                Err(unsafe { CheckErr::from_parts_unchecked(AndTrace(unit_trace(), npt), raw) })
            }
        }
    }

    impl_single_layer_retag!(
        /// Weakens promise `Q` to `OrFork<P, Q>` (`P || Q`) by value without runtime checks by prepending disjunctive alternative `P` at position 1 (passing `Not<P>` yields material implication [`ImpliesFork<P, Q>`](crate::func::logic::ImpliesFork)).
        promise_into_relax_or_first<P: PredOnView<T>> -> OrFork<P, Q>,
        /// Weakens promise `Q` to `OrFork<P, Q>` by shared reference without runtime checks (supports `T: ?Sized`).
        promise_as_relax_or_first
    );

    impl_single_layer_retag!(
        /// Weakens promise `Q` to `OrFork<Q, P>` (`Q || P`) by value without runtime checks by appending disjunctive alternative `P` at position 2.
        promise_into_relax_or_second<P: PredOnView<T>> -> OrFork<Q, P>,
        /// Weakens promise `Q` to `OrFork<Q, P>` by shared reference without runtime checks (supports `T: ?Sized`).
        promise_as_relax_or_second
    );
}

impl<F, S, T> Subset<AndFork<F, S>, T>
where
    T: ?Sized + HasView,
    AndFork<F, S>: PredOnView<T>,
{
    impl_single_layer_retag!(
        /// Drops conjunctive promise 1 (`F`) by value without runtime checks, keeping promise 2 (`S`): `Subset<AndFork<F, S>, T> -> Subset<S, T>`.
        promise_into_drop_first -> S,
        /// Drops conjunctive promise 1 (`F`) by shared reference without runtime checks (supports `T: ?Sized`).
        promise_as_drop_first
        where F: PredOnView<T>, S: PredOnView<T>
    );

    impl_single_layer_retag!(
        /// Drops conjunctive promise 2 (`S`) by value without runtime checks, keeping promise 1 (`F`): `Subset<AndFork<F, S>, T> -> Subset<F, T>`.
        promise_into_drop_second -> F,
        /// Drops conjunctive promise 2 (`S`) by shared reference without runtime checks (supports `T: ?Sized`).
        promise_as_drop_second
        where F: PredOnView<T>, S: PredOnView<T>
    );

    impl_single_layer_equiv!(
        /// Commutes the two conjunctive promises by value without runtime checks: `Subset<AndFork<F, S>, T> -> Subset<AndFork<S, F>, T>`.
        promise_into_swap_and -> AndFork<S, F>,
        /// Commutes the two conjunctive promises by shared reference without runtime checks (supports `T: ?Sized`).
        promise_as_swap_and,
        /// Commutes the two conjunctive promises by exclusive mutable reference without runtime checks (supports `T: ?Sized`).
        promise_as_mut_swap_and
        where F: PredOnView<T>, S: PredOnView<T>
    );

    /// Equivalently nests a conjunction by value (placing promise 1 `F` in the inner layer): `Subset<AndFork<F, S>, T> -> Subset<S, Subset<F, T>>` (zero runtime cost).
    #[must_use]
    #[inline]
    pub const fn promise_into_nest_first_inner(self) -> Subset<S, Subset<F, T>>
    where
        T: Sized,
        F: PredOnView<T>,
        S: PredOnView<T> + PredOnView<Subset<F, T>>,
    {
        // SAFETY: `AndFork<F, S>` entails `F` on `T::View`.
        let sub_f: Subset<F, T> = unsafe { Subset::from_val_unchecked(self.into_inner()) };
        // SAFETY: `AndFork<F, S>` entails `S` on `T::View`; by `PureFunc` subset evaluation coherence, `S` also holds on `Subset<F, T>::View`.
        unsafe { Subset::from_val_unchecked(sub_f) }
    }

    /// Equivalently nests a conjunction by shared reference (placing `F` in the inner layer; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_nest_first_inner(&self) -> &Subset<S, Subset<F, T>>
    where
        F: PredOnView<T>,
        S: PredOnView<T> + PredOnView<Subset<F, T>>,
    {
        // SAFETY: Same as above.
        let sub_f: &Subset<F, T> = unsafe { Subset::from_ref_unchecked(self.as_inner()) };
        // SAFETY: Same as above.
        unsafe { Subset::from_ref_unchecked(sub_f) }
    }

    /// Equivalently nests a conjunction by exclusive mutable reference (placing `F` in the inner layer; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_nest_first_inner(&mut self) -> &mut Subset<S, Subset<F, T>>
    where
        F: PredOnView<T>,
        S: PredOnView<T> + PredOnView<Subset<F, T>>,
    {
        // SAFETY: Conjunction and two-layer independent nesting are logically equivalent, so any valid write through the returned reference preserves both `F` and `S`.
        let raw: &mut T = unsafe { self.as_inner_mut() };
        // SAFETY: `AndFork<F, S>` entails `F`.
        let sub_f: &mut Subset<F, T> = unsafe { Subset::from_mut_unchecked(raw) };
        // SAFETY: `AndFork<F, S>` plus subset evaluation coherence entail `S` on `Subset<F, T>::View`.
        unsafe { Subset::from_mut_unchecked(sub_f) }
    }

    /// Equivalently nests a conjunction by value (placing promise 2 `S` in the inner layer): `Subset<AndFork<F, S>, T> -> Subset<F, Subset<S, T>>` (zero runtime cost).
    #[must_use]
    #[inline]
    pub const fn promise_into_nest_second_inner(self) -> Subset<F, Subset<S, T>>
    where
        T: Sized,
        S: PredOnView<T>,
        F: PredOnView<T> + PredOnView<Subset<S, T>>,
    {
        // SAFETY: `AndFork<F, S>` entails `S` on `T::View`.
        let sub_s: Subset<S, T> = unsafe { Subset::from_val_unchecked(self.into_inner()) };
        // SAFETY: `AndFork<F, S>` entails `F` on `T::View`; by `PureFunc` subset evaluation coherence, `F` also holds on `Subset<S, T>::View`.
        unsafe { Subset::from_val_unchecked(sub_s) }
    }

    /// Equivalently nests a conjunction by shared reference (placing `S` in the inner layer; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_nest_second_inner(&self) -> &Subset<F, Subset<S, T>>
    where
        S: PredOnView<T>,
        F: PredOnView<T> + PredOnView<Subset<S, T>>,
    {
        // SAFETY: Same as above.
        let sub_s: &Subset<S, T> = unsafe { Subset::from_ref_unchecked(self.as_inner()) };
        // SAFETY: Same as above.
        unsafe { Subset::from_ref_unchecked(sub_s) }
    }

    /// Equivalently nests a conjunction by exclusive mutable reference (placing `S` in the inner layer; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_nest_second_inner(&mut self) -> &mut Subset<F, Subset<S, T>>
    where
        S: PredOnView<T>,
        F: PredOnView<T> + PredOnView<Subset<S, T>>,
    {
        // SAFETY: Conjunction and two-layer independent nesting are logically equivalent, so any valid write through the returned reference preserves both `F` and `S`.
        let raw: &mut T = unsafe { self.as_inner_mut() };
        // SAFETY: `AndFork<F, S>` entails `S`.
        let sub_s: &mut Subset<S, T> = unsafe { Subset::from_mut_unchecked(raw) };
        // SAFETY: `AndFork<F, S>` plus subset evaluation coherence entail `F` on `Subset<S, T>::View`.
        unsafe { Subset::from_mut_unchecked(sub_s) }
    }
}

impl<F, S, T> Subset<OrFork<F, S>, T>
where
    T: ?Sized + HasView,
    OrFork<F, S>: PredOnView<T>,
{
    impl_single_layer_equiv!(
        /// Commutes the two disjunctive promises by value without runtime checks: `Subset<OrFork<F, S>, T> -> Subset<OrFork<S, F>, T>`.
        promise_into_swap_or -> OrFork<S, F>,
        /// Commutes the two disjunctive promises by shared reference without runtime checks (supports `T: ?Sized`).
        promise_as_swap_or,
        /// Commutes the two disjunctive promises by exclusive mutable reference without runtime checks (supports `T: ?Sized`).
        promise_as_mut_swap_or
        where F: PredOnView<T>, S: PredOnView<T>
    );
}

impl<Q, P, T> Subset<Q, Subset<P, T>>
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
{
    /// Equivalently flattens two nested layers into a same-layer conjunction by value (inner `P` first): `Subset<Q, Subset<P, T>> -> Subset<AndFork<P, Q>, T>` (zero runtime cost).
    #[must_use]
    #[inline]
    pub const fn promise_into_flatten_inner_first(self) -> Subset<AndFork<P, Q>, T>
    where
        T: Sized,
        Q: PredOnView<T>,
    {
        let raw: T = self.into_inner().into_inner();
        // SAFETY: Inner layer witnesses `P`, and outer layer plus subset evaluation coherence entail `Q` on `T::View`, so `AndFork<P, Q>` holds.
        unsafe { Subset::from_val_unchecked(raw) }
    }

    /// Equivalently flattens two nested layers into a same-layer conjunction by shared reference (inner `P` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_flatten_inner_first(&self) -> &Subset<AndFork<P, Q>, T>
    where
        Q: PredOnView<T>,
    {
        let raw: &T = self.as_inner().as_inner();
        // SAFETY: Same as above.
        unsafe { Subset::from_ref_unchecked(raw) }
    }

    /// Equivalently flattens two nested layers into a same-layer conjunction by exclusive mutable reference (inner `P` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_flatten_inner_first(&mut self) -> &mut Subset<AndFork<P, Q>, T>
    where
        Q: PredOnView<T>,
    {
        // SAFETY: Two-layer independent nesting and conjunction are logically equivalent, so any valid write through the returned reference preserves both `P` and `Q`.
        let inner: &mut Subset<P, T> = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        let raw: &mut T = unsafe { inner.as_inner_mut() };
        // SAFETY: Inner layer witnesses `P` and outer layer plus subset evaluation coherence entail `Q`.
        unsafe { Subset::from_mut_unchecked(raw) }
    }

    /// Equivalently flattens two nested layers into a same-layer conjunction by value (outer `Q` first): `Subset<Q, Subset<P, T>> -> Subset<AndFork<Q, P>, T>` (zero runtime cost).
    #[must_use]
    #[inline]
    pub const fn promise_into_flatten_outer_first(self) -> Subset<AndFork<Q, P>, T>
    where
        T: Sized,
        Q: PredOnView<T>,
    {
        let raw: T = self.into_inner().into_inner();
        // SAFETY: Outer layer plus subset evaluation coherence entail `Q` on `T::View`, and inner layer witnesses `P`, so `AndFork<Q, P>` holds.
        unsafe { Subset::from_val_unchecked(raw) }
    }

    /// Equivalently flattens two nested layers into a same-layer conjunction by shared reference (outer `Q` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_flatten_outer_first(&self) -> &Subset<AndFork<Q, P>, T>
    where
        Q: PredOnView<T>,
    {
        let raw: &T = self.as_inner().as_inner();
        // SAFETY: Same as above.
        unsafe { Subset::from_ref_unchecked(raw) }
    }

    /// Equivalently flattens two nested layers into a same-layer conjunction by exclusive mutable reference (outer `Q` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_flatten_outer_first(&mut self) -> &mut Subset<AndFork<Q, P>, T>
    where
        Q: PredOnView<T>,
    {
        // SAFETY: Two-layer independent nesting and conjunction are logically equivalent, so any valid write through the returned reference preserves both `Q` and `P`.
        let inner: &mut Subset<P, T> = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        let raw: &mut T = unsafe { inner.as_inner_mut() };
        // SAFETY: Outer layer plus subset evaluation coherence entail `Q` and inner layer witnesses `P`.
        unsafe { Subset::from_mut_unchecked(raw) }
    }
}

#[cfg(test)]
mod tests {
    use crate::func::cmp::{GeConst, Gt0, GtConst, LeConst, LtConst};
    use crate::func::constant::{Const, U8};
    use crate::func::int::{IsEven, IsOdd};
    use crate::func::logic::{AndFork, ImpliesFork, OrFork};
    use crate::pure::pred::Not;
    use crate::subset::Subset;
    use crate::subset::exact::OrBranch;

    #[test]
    fn promise_try_add_first_second_and_exact_proof_variants_work() {
        type Gt10 = GtConst<Const<U8<10>>>;
        type Gt20 = GtConst<Const<U8<20>>>;
        type Le20 = LeConst<Const<U8<20>>>;
        type EvenOrGt20 = OrFork<IsEven, Gt20>;

        // 1. Plain `first` / `second` variants (by value, shared ref, exclusive mut ref).
        let pos: Subset<Gt10, u8> = Subset::try_from_val(24_u8).expect("24 > 10");
        let even_and_gt10: Subset<AndFork<IsEven, Gt10>, u8> =
            pos.promise_into_try_add_first::<IsEven>().expect("24 even");
        assert_eq!(even_and_gt10, 24_u8);

        let pos2: Subset<Gt10, u8> = Subset::try_from_val(24_u8).expect("24 > 10");
        let gt10_and_even: Subset<AndFork<Gt10, IsEven>, u8> = pos2
            .promise_into_try_add_second::<IsEven>()
            .expect("24 even");
        assert_eq!(gt10_and_even, 24_u8);

        let pos_odd_cand: Subset<Gt10, u8> = Subset::try_from_val(25_u8).expect("25 > 10");
        let pos_odd: Subset<AndFork<Gt10, Not<IsEven>>, u8> = pos_odd_cand
            .promise_into_try_add_second::<IsEven>()
            .expect_err("25 odd");
        let kept_gt10: Subset<Gt10, u8> = pos_odd.promise_into_drop_second();
        assert_eq!(kept_gt10, 25_u8);

        let mut val: Subset<Gt10, u8> = Subset::try_from_val(18_u8).expect("18 > 10");
        {
            let r_ok = val.promise_as_try_add_second::<IsEven>().expect("even");
            assert_eq!(*r_ok.promise_as_drop_first(), 18_u8);
            let r_first = val.promise_as_try_add_first::<IsEven>().expect("even");
            assert_eq!(*r_first.promise_as_drop_second(), 18_u8);
        }
        {
            let m_first = val.promise_as_mut_try_add_first::<IsEven>().expect("even");
            assert_eq!(*m_first, 18_u8);
        }
        {
            let m_second = val.promise_as_mut_try_add_second::<IsEven>().expect("even");
            assert_eq!(*m_second, 18_u8);
        }

        // 2. Exact proof variants `promise_{into,as}_try_add_{first,second}_proof` (synthesizes exact branches without re-evaluating branchless `Gt10`).
        let gt10_25: Subset<Gt10, u8> = Subset::try_from_val(25_u8).expect("25 > 10");
        match gt10_25
            .promise_as_try_add_first_proof::<EvenOrGt20>()
            .expect("25 > 20")
            .into_branch()
        {
            OrBranch::Second(p) => {
                let s: &Subset<AndFork<AndFork<IsOdd, Gt20>, Gt10>, u8> = p.into_subset();
                assert_eq!(*s, 25_u8);
            }
            OrBranch::First(_) => panic!("25 is odd, must hit second branch"),
        }
        match gt10_25
            .promise_into_try_add_second_proof::<EvenOrGt20>()
            .expect("25 > 20")
            .into_branch()
        {
            OrBranch::Second(p) => {
                let s: Subset<AndFork<Gt10, AndFork<IsOdd, Gt20>>, u8> = p.into_subset();
                assert_eq!(s, 25_u8);
            }
            OrBranch::First(_) => panic!("25 is odd, must hit second branch"),
        }

        let gt10_15: Subset<Gt10, u8> = Subset::try_from_val(15_u8).expect("15 > 10");
        let err_ref = gt10_15
            .promise_as_try_add_second_proof::<EvenOrGt20>()
            .expect_err("15 is odd and <= 20");
        let _: &Subset<AndFork<Gt10, AndFork<IsOdd, Le20>>, u8> = err_ref.into_subset();

        let err_val = gt10_15
            .promise_into_try_add_first_proof::<EvenOrGt20>()
            .expect_err("15 is odd and <= 20");
        let err_sub: Subset<AndFork<AndFork<IsOdd, Le20>, Gt10>, u8> = err_val.into_subset();
        assert_eq!(err_sub, 15_u8);
    }

    #[test]
    fn promise_drop_relax_swap_nest_and_flatten_work_zero_cost() {
        type Lt50 = LtConst<Const<U8<50>>>;
        type Ge50 = GeConst<Const<U8<50>>>;

        let s: Subset<AndFork<Gt0, Lt50>, u8> = Subset::try_from_val(20_u8).expect("in (0, 50)");

        let swapped_and_ref: &Subset<AndFork<Lt50, Gt0>, u8> = s.promise_as_swap_and();
        let nested_first_ref: &Subset<Gt0, Subset<Lt50, u8>> =
            swapped_and_ref.promise_as_nest_first_inner();
        let nested_second_ref: &Subset<Lt50, Subset<Gt0, u8>> =
            swapped_and_ref.promise_as_nest_second_inner();
        let flat_inner_first_ref: &Subset<AndFork<Lt50, Gt0>, u8> =
            nested_first_ref.promise_as_flatten_inner_first();
        let flat_outer_first_ref: &Subset<AndFork<Lt50, Gt0>, u8> =
            nested_second_ref.promise_as_flatten_outer_first();
        assert_eq!(*flat_inner_first_ref.promise_as_drop_second(), 20_u8);
        assert_eq!(*flat_outer_first_ref.promise_as_drop_first(), 20_u8);

        let swapped_and: Subset<AndFork<Lt50, Gt0>, u8> = s.promise_into_swap_and();
        let nested_second: Subset<Lt50, Subset<Gt0, u8>> =
            swapped_and.promise_into_nest_second_inner();
        let flat_outer: Subset<AndFork<Lt50, Gt0>, u8> =
            nested_second.promise_into_flatten_outer_first();
        let nested_first: Subset<Gt0, Subset<Lt50, u8>> =
            flat_outer.promise_into_nest_first_inner();
        let flat_inner: Subset<AndFork<Lt50, Gt0>, u8> =
            nested_first.promise_into_flatten_inner_first();
        let only_gt0: Subset<Gt0, u8> = flat_inner.promise_into_drop_first();
        assert_eq!(only_gt0, 20_u8);

        let or_second_ref: &Subset<OrFork<Gt0, Ge50>, u8> =
            only_gt0.promise_as_relax_or_second::<Ge50>();
        let or_swapped_ref: &Subset<OrFork<Ge50, Gt0>, u8> = or_second_ref.promise_as_swap_or();
        assert_eq!(*or_swapped_ref, 20_u8);

        let implies_ref: &Subset<ImpliesFork<Lt50, Gt0>, u8> =
            only_gt0.promise_as_relax_or_first::<Not<Lt50>>();
        assert_eq!(*implies_ref, 20_u8);

        let or_first: Subset<OrFork<Ge50, Gt0>, u8> =
            only_gt0.promise_into_relax_or_first::<Ge50>();
        let mut or_second: Subset<OrFork<Gt0, Ge50>, u8> = or_first.promise_into_swap_or();
        assert_eq!(or_second, 20_u8);

        // Verify in-place mutation through logically equivalent `as_mut` variants.
        {
            let or_swapped_mut: &mut Subset<OrFork<Ge50, Gt0>, u8> =
                or_second.promise_as_mut_swap_or();
            *or_swapped_mut = Subset::try_from_val(80_u8).expect("80 >= 50");
        }
        assert_eq!(or_second, 80_u8);

        let mut and_val: Subset<AndFork<Gt0, Lt50>, u8> =
            Subset::try_from_val(12_u8).expect("in (0, 50)");
        {
            let swapped_mut: &mut Subset<AndFork<Lt50, Gt0>, u8> =
                and_val.promise_as_mut_swap_and();
            let nested_second_mut: &mut Subset<Lt50, Subset<Gt0, u8>> =
                swapped_mut.promise_as_mut_nest_second_inner();
            let flat_outer_mut: &mut Subset<AndFork<Lt50, Gt0>, u8> =
                nested_second_mut.promise_as_mut_flatten_outer_first();
            let nested_first_mut: &mut Subset<Gt0, Subset<Lt50, u8>> =
                flat_outer_mut.promise_as_mut_nest_first_inner();
            let flat_inner_mut: &mut Subset<AndFork<Lt50, Gt0>, u8> =
                nested_first_mut.promise_as_mut_flatten_inner_first();
            *flat_inner_mut = Subset::try_from_val(33_u8).expect("in (0, 50)");
        }
        assert_eq!(and_val, 33_u8);
    }
}
