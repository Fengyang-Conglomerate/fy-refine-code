//! One-way weakening and two-layer nested equivalence rewrites for dependent conjunctions [`Subset<AndThen<P, Q>, T>`].

use crate::func::branch::{AndThen, AndThenHeld};
use crate::pure::pred::PredOnView;
use crate::pure::view::HasView;
use crate::subset::Subset;

impl<P, Q, T> Subset<AndThen<P, Q>, T>
where
    T: ?Sized + HasView,
    AndThen<P, Q>: PredOnView<T>,
{
    /// One-way weakening by value: drops the dependent second promise `Q`, retaining the prerequisite promise `P` (one-way weakening, so no `as_mut`).
    #[must_use]
    #[inline]
    pub const fn promise_into_drop_second(self) -> Subset<P, T>
    where
        T: Sized,
        P: PredOnView<T>,
    {
        // SAFETY: `AndThen<P, Q>` entails `P` on `T::View`.
        unsafe { Subset::from_val_unchecked(self.into_inner()) }
    }

    /// One-way weakening by shared reference: drops the dependent second promise `Q`, retaining `P` (supports `T: ?Sized`; one-way weakening, so no `as_mut`).
    #[must_use]
    #[inline]
    pub const fn promise_as_drop_second(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        // SAFETY: `AndThen<P, Q>` entails `P` on `T::View`.
        unsafe { Subset::from_ref_unchecked(self.as_inner()) }
    }

    /// Zero-cost equivalent nesting by value (placing promise 1 `P` inner): `Subset<AndThen<P, Q>, T> -> Subset<Q, Subset<P, T>>`.
    #[must_use]
    #[inline]
    pub const fn promise_into_nest_first_inner(self) -> Subset<Q, Subset<P, T>>
    where
        T: Sized,
        P: PredOnView<T>,
        Q: PredOnView<Subset<P, T>>,
    {
        // SAFETY: `AndThen<P, Q>` entails `P` on `T::View`.
        let sub_p: Subset<P, T> = unsafe { Subset::from_val_unchecked(self.into_inner()) };
        // SAFETY: `AndThen<P, Q>` entails `Q` on `Subset<P, T>::View`.
        unsafe { Subset::from_val_unchecked(sub_p) }
    }

    /// Zero-cost equivalent nesting by shared reference (placing `P` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_nest_first_inner(&self) -> &Subset<Q, Subset<P, T>>
    where
        P: PredOnView<T>,
        Q: PredOnView<Subset<P, T>>,
    {
        // SAFETY: Same as `promise_into_nest_first_inner`.
        let sub_p: &Subset<P, T> = unsafe { Subset::from_ref_unchecked(self.as_inner()) };
        // SAFETY: Same as `promise_into_nest_first_inner`.
        unsafe { Subset::from_ref_unchecked(sub_p) }
    }

    /// Zero-cost equivalent nesting by exclusive mutable reference (placing `P` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_nest_first_inner(&mut self) -> &mut Subset<Q, Subset<P, T>>
    where
        P: PredOnView<T>,
        Q: PredOnView<Subset<P, T>>,
    {
        // SAFETY: `AndThen<P, Q>` is strictly logically equivalent to two-layer dependent nesting `Subset<Q, Subset<P, T>>`,
        // so any valid write through the returned reference preserves both `P` and dependent `Q`.
        let raw: &mut T = unsafe { self.as_inner_mut() };
        // SAFETY: `AndThen<P, Q>` entails `P`.
        let sub_p: &mut Subset<P, T> = unsafe { Subset::from_mut_unchecked(raw) };
        // SAFETY: `AndThen<P, Q>` entails `Q` on `Subset<P, T>::View`.
        unsafe { Subset::from_mut_unchecked(sub_p) }
    }

    /// Zero-cost equivalent nesting by value (placing promise 2 `Q` inner): `Subset<AndThen<P, Q>, T> -> Subset<P, Subset<Q, T>>`
    /// (available only when `Q` is defined on `T` independently of `P` and `P` is defined on `Subset<Q, T>`).
    #[must_use]
    #[inline]
    pub const fn promise_into_nest_second_inner(self) -> Subset<P, Subset<Q, T>>
    where
        T: Sized,
        P: PredOnView<T> + PredOnView<Subset<Q, T>>,
        Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    {
        // SAFETY: `AndThen<P, Q>` witnesses `Q` on `Subset<P, T>::View`; by `PureFunc` subset evaluation coherence, `Q` holds on `T::View`.
        let sub_q: Subset<Q, T> = unsafe { Subset::from_val_unchecked(self.into_inner()) };
        // SAFETY: `AndThen<P, Q>` witnesses `P` on `T::View`; by subset evaluation coherence, `P` also holds on `Subset<Q, T>::View`.
        unsafe { Subset::from_val_unchecked(sub_q) }
    }

    /// Zero-cost equivalent nesting by shared reference (placing `Q` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_nest_second_inner(&self) -> &Subset<P, Subset<Q, T>>
    where
        P: PredOnView<T> + PredOnView<Subset<Q, T>>,
        Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    {
        // SAFETY: Same as `promise_into_nest_second_inner`.
        let sub_q: &Subset<Q, T> = unsafe { Subset::from_ref_unchecked(self.as_inner()) };
        // SAFETY: Same as `promise_into_nest_second_inner`.
        unsafe { Subset::from_ref_unchecked(sub_q) }
    }

    /// Zero-cost equivalent nesting by exclusive mutable reference (placing `Q` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_nest_second_inner(&mut self) -> &mut Subset<P, Subset<Q, T>>
    where
        P: PredOnView<T> + PredOnView<Subset<Q, T>>,
        Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    {
        // SAFETY: Given subset evaluation coherence for both `P` and `Q`, `AndThen<P, Q>` is strictly logically equivalent to `Subset<P, Subset<Q, T>>`,
        // so any valid write through the returned reference preserves both `P` and `Q`.
        let raw: &mut T = unsafe { self.as_inner_mut() };
        // SAFETY: `AndThen<P, Q>` plus subset evaluation coherence entail `Q` on `T::View`.
        let sub_q: &mut Subset<Q, T> = unsafe { Subset::from_mut_unchecked(raw) };
        // SAFETY: `AndThen<P, Q>` plus subset evaluation coherence entail `P` on `Subset<Q, T>::View`.
        unsafe { Subset::from_mut_unchecked(sub_q) }
    }
}

impl<Q, P, T> Subset<Q, Subset<P, T>>
where
    T: ?Sized + HasView,
    P: PredOnView<T>,
    Q: PredOnView<Subset<P, T>>,
{
    /// Zero-cost equivalent flattening into a dependent conjunction by value (inner `P` first): `Subset<Q, Subset<P, T>> -> Subset<AndThen<P, Q>, T>`.
    #[must_use]
    #[inline]
    pub const fn promise_into_flatten_then_inner_first(self) -> Subset<AndThen<P, Q>, T>
    where
        T: Sized,
        AndThen<P, Q>: PredOnView<T>,
    {
        let raw: T = self.into_inner().into_inner();
        // SAFETY: Inner layer witnesses `P` on `T::View` and outer layer witnesses `Q` on `Subset<P, T>::View`, i.e. `AndThen<P, Q>`.
        unsafe { Subset::from_val_unchecked(raw) }
    }

    /// Zero-cost equivalent flattening into a dependent conjunction by shared reference (inner `P` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_flatten_then_inner_first(&self) -> &Subset<AndThen<P, Q>, T>
    where
        AndThen<P, Q>: PredOnView<T>,
    {
        let raw: &T = self.as_inner().as_inner();
        // SAFETY: Same as `promise_into_flatten_then_inner_first`.
        unsafe { Subset::from_ref_unchecked(raw) }
    }

    /// Zero-cost equivalent flattening into a dependent conjunction by exclusive mutable reference (inner `P` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_flatten_then_inner_first(&mut self) -> &mut Subset<AndThen<P, Q>, T>
    where
        AndThen<P, Q>: PredOnView<T>,
    {
        // SAFETY: Two-layer dependent nesting is strictly logically equivalent to single-layer `AndThen<P, Q>`.
        let inner: &mut Subset<P, T> = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        let raw: &mut T = unsafe { inner.as_inner_mut() };
        // SAFETY: Inner and outer promises together are equivalent to `AndThen<P, Q>`.
        unsafe { Subset::from_mut_unchecked(raw) }
    }

    /// Zero-cost equivalent flattening into a dependent conjunction by value (outer `Q` first): `Subset<Q, Subset<P, T>> -> Subset<AndThen<Q, P>, T>`
    /// (available only when `Q` is defined on `T` independently of `P` and `P` is defined on `Subset<Q, T>`).
    #[must_use]
    #[inline]
    pub const fn promise_into_flatten_then_outer_first(self) -> Subset<AndThen<Q, P>, T>
    where
        T: Sized,
        Q: PredOnView<T>,
        P: PredOnView<Subset<Q, T>>,
        AndThen<Q, P>: PredOnView<T>,
    {
        let raw: T = self.into_inner().into_inner();
        // SAFETY: Outer layer plus subset evaluation coherence entail `Q` on `T::View`, and inner layer plus subset evaluation coherence entail `P` on `Subset<Q, T>::View`.
        unsafe { Subset::from_val_unchecked(raw) }
    }

    /// Zero-cost equivalent flattening into a dependent conjunction by shared reference (outer `Q` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_flatten_then_outer_first(&self) -> &Subset<AndThen<Q, P>, T>
    where
        Q: PredOnView<T>,
        P: PredOnView<Subset<Q, T>>,
        AndThen<Q, P>: PredOnView<T>,
    {
        let raw: &T = self.as_inner().as_inner();
        // SAFETY: Same as `promise_into_flatten_then_outer_first`.
        unsafe { Subset::from_ref_unchecked(raw) }
    }

    /// Zero-cost equivalent flattening into a dependent conjunction by exclusive mutable reference (outer `Q` first; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_flatten_then_outer_first(&mut self) -> &mut Subset<AndThen<Q, P>, T>
    where
        Q: PredOnView<T>,
        P: PredOnView<Subset<Q, T>>,
        AndThen<Q, P>: PredOnView<T>,
    {
        // SAFETY: Given subset evaluation coherence for both `P` and `Q`, `Subset<Q, Subset<P, T>>` is strictly logically equivalent to `Subset<AndThen<Q, P>, T>`.
        let inner: &mut Subset<P, T> = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        let raw: &mut T = unsafe { inner.as_inner_mut() };
        // SAFETY: Same as `promise_into_flatten_then_outer_first`.
        unsafe { Subset::from_mut_unchecked(raw) }
    }
}

impl<P, Q, T> Subset<AndThenHeld<P, Q>, T>
where
    T: ?Sized + HasView,
    AndThenHeld<P, Q>: PredOnView<T>,
{
    /// Zero-cost equivalent conversion back to [`AndThen<P, Q>`] by value (the two predicates have identical truth semantics).
    #[must_use]
    #[inline]
    pub const fn promise_into_to_and_then(self) -> Subset<AndThen<P, Q>, T>
    where
        T: Sized,
        AndThen<P, Q>: PredOnView<T>,
    {
        // SAFETY: `AndThenHeld<P, Q>` and `AndThen<P, Q>` have identical truth semantics on `T::View`.
        unsafe { Subset::from_val_unchecked(self.into_inner()) }
    }

    /// Zero-cost equivalent conversion back to `&Subset<AndThen<P, Q>, T>` by shared reference (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_to_and_then(&self) -> &Subset<AndThen<P, Q>, T>
    where
        AndThen<P, Q>: PredOnView<T>,
    {
        // SAFETY: Same as `promise_into_to_and_then`.
        unsafe { Subset::from_ref_unchecked(self.as_inner()) }
    }

    /// Zero-cost equivalent conversion back to `&mut Subset<AndThen<P, Q>, T>` by exclusive mutable reference (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_to_and_then(&mut self) -> &mut Subset<AndThen<P, Q>, T>
    where
        AndThen<P, Q>: PredOnView<T>,
    {
        // SAFETY: `AndThenHeld<P, Q>` and `AndThen<P, Q>` are strictly logically equivalent.
        let raw: &mut T = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        unsafe { Subset::from_mut_unchecked(raw) }
    }

    /// One-way weakening by value: drops the dependent second promise `Q`, retaining prerequisite `P`.
    #[must_use]
    #[inline]
    pub const fn promise_into_drop_second(self) -> Subset<P, T>
    where
        T: Sized,
        P: PredOnView<T>,
    {
        // SAFETY: `AndThenHeld<P, Q>` entails `P` on `T::View`.
        unsafe { Subset::from_val_unchecked(self.into_inner()) }
    }

    /// One-way weakening by shared reference: drops the dependent second promise `Q`, retaining prerequisite `P` (supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_drop_second(&self) -> &Subset<P, T>
    where
        P: PredOnView<T>,
    {
        // SAFETY: `AndThenHeld<P, Q>` entails `P` on `T::View`.
        unsafe { Subset::from_ref_unchecked(self.as_inner()) }
    }

    /// Zero-cost equivalent nesting by value (placing promise 1 `P` inner): `Subset<AndThenHeld<P, Q>, T> -> Subset<Q, Subset<P, T>>`.
    #[must_use]
    #[inline]
    pub const fn promise_into_nest_first_inner(self) -> Subset<Q, Subset<P, T>>
    where
        T: Sized,
        P: PredOnView<T>,
        Q: PredOnView<Subset<P, T>>,
    {
        // SAFETY: `AndThenHeld<P, Q>` entails `P` on `T::View`.
        let sub_p: Subset<P, T> = unsafe { Subset::from_val_unchecked(self.into_inner()) };
        // SAFETY: `AndThenHeld<P, Q>` entails `Q` on `Subset<P, T>::View`.
        unsafe { Subset::from_val_unchecked(sub_p) }
    }

    /// Zero-cost equivalent nesting by shared reference (placing `P` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_nest_first_inner(&self) -> &Subset<Q, Subset<P, T>>
    where
        P: PredOnView<T>,
        Q: PredOnView<Subset<P, T>>,
    {
        // SAFETY: Same as `promise_into_nest_first_inner`.
        let sub_p: &Subset<P, T> = unsafe { Subset::from_ref_unchecked(self.as_inner()) };
        // SAFETY: Same as `promise_into_nest_first_inner`.
        unsafe { Subset::from_ref_unchecked(sub_p) }
    }

    /// Zero-cost equivalent nesting by exclusive mutable reference (placing `P` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_nest_first_inner(&mut self) -> &mut Subset<Q, Subset<P, T>>
    where
        P: PredOnView<T>,
        Q: PredOnView<Subset<P, T>>,
    {
        // SAFETY: `AndThenHeld<P, Q>` is strictly logically equivalent to `Subset<Q, Subset<P, T>>`.
        let raw: &mut T = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        let sub_p: &mut Subset<P, T> = unsafe { Subset::from_mut_unchecked(raw) };
        // SAFETY: Same as above.
        unsafe { Subset::from_mut_unchecked(sub_p) }
    }

    /// Zero-cost equivalent nesting by value (placing promise 2 `Q` inner): `Subset<AndThenHeld<P, Q>, T> -> Subset<P, Subset<Q, T>>`
    /// (available only when `Q` is defined on `T` independently of `P` and `P` is defined on `Subset<Q, T>`).
    #[must_use]
    #[inline]
    pub const fn promise_into_nest_second_inner(self) -> Subset<P, Subset<Q, T>>
    where
        T: Sized,
        P: PredOnView<T> + PredOnView<Subset<Q, T>>,
        Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    {
        // SAFETY: `AndThenHeld<P, Q>` is logically equivalent to `AndThen<P, Q>`, which by subset evaluation coherence entails `Q` on `T::View`.
        let sub_q: Subset<Q, T> = unsafe { Subset::from_val_unchecked(self.into_inner()) };
        // SAFETY: By subset evaluation coherence, `P` also holds on `Subset<Q, T>::View`.
        unsafe { Subset::from_val_unchecked(sub_q) }
    }

    /// Zero-cost equivalent nesting by shared reference (placing `Q` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_nest_second_inner(&self) -> &Subset<P, Subset<Q, T>>
    where
        P: PredOnView<T> + PredOnView<Subset<Q, T>>,
        Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    {
        // SAFETY: Same as `promise_into_nest_second_inner`.
        let sub_q: &Subset<Q, T> = unsafe { Subset::from_ref_unchecked(self.as_inner()) };
        // SAFETY: Same as `promise_into_nest_second_inner`.
        unsafe { Subset::from_ref_unchecked(sub_q) }
    }

    /// Zero-cost equivalent nesting by exclusive mutable reference (placing `Q` inner; supports `T: ?Sized`).
    #[must_use]
    #[inline]
    pub const fn promise_as_mut_nest_second_inner(&mut self) -> &mut Subset<P, Subset<Q, T>>
    where
        P: PredOnView<T> + PredOnView<Subset<Q, T>>,
        Q: PredOnView<T> + PredOnView<Subset<P, T>>,
    {
        // SAFETY: Given subset evaluation coherence for both `P` and `Q`, `AndThenHeld<P, Q>` is strictly logically equivalent to `Subset<P, Subset<Q, T>>`.
        let raw: &mut T = unsafe { self.as_inner_mut() };
        // SAFETY: Same as above.
        let sub_q: &mut Subset<Q, T> = unsafe { Subset::from_mut_unchecked(raw) };
        // SAFETY: Same as above.
        unsafe { Subset::from_mut_unchecked(sub_q) }
    }
}
