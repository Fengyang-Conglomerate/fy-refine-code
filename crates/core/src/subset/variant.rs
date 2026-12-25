//! Proof-preserving destructuring, zero-cost lifting, and equivalent promise rewriting methods for enum variants and dependent conjunctions on [`Subset`](crate::subset::Subset):
//!
//! 1. **Dependent-conjunction equivalence conversions (supports `T: ?Sized` and `as_mut`)**:
//!    - `Subset<AndThen<P, Q>, T>` → `Subset<Q, Subset<P, T>>` (`promise_{into,as,as_mut}_nest_first_inner`) or `Subset<P, Subset<Q, T>>` (`promise_{into,as,as_mut}_nest_second_inner`);
//!    - `Subset<Q, Subset<P, T>>` → `Subset<AndThen<P, Q>, T>` (`promise_{into,as,as_mut}_flatten_then_inner_first`) or `Subset<AndThen<Q, P>, T>` (`promise_{into,as,as_mut}_flatten_then_outer_first`).
//! 2. **`Option<T>` proof-preserving destructuring and lifting**:
//!    - `Subset<IsSome, Option<T>>`: `from_some`, `into_some` / `as_some` / `as_some_mut` (no runtime failure branch);
//!    - `Subset<IsSomeAnd<P>, Option<T>>` ↔ `Subset<P, T>`: `from_some_and` / `From`, `into_some` / `as_some` / `as_some_mut`;
//!    - `Subset<IsNoneOr<P>, Option<T>>` ↔ `Option<Subset<P, T>>`: `from_option` / `From`, `into_option` / `as_option` / `as_option_mut`.
//! 3. **`Result<T, E>` proof-preserving destructuring and lifting**:
//!    - `Subset<IsOk, Result<T, E>>`: `from_ok`, `into_ok` / `as_ok` / `as_ok_mut`;
//!    - `Subset<IsErr, Result<T, E>>`: `from_err`, `into_err` / `as_err` / `as_err_mut`;
//!    - `Subset<IsOkAnd<P>, Result<T, E>>` ↔ `Subset<P, T>`: `from_ok_and` / `From`, `into_ok` / `as_ok` / `as_ok_mut`;
//!    - `Subset<IsErrAnd<Q>, Result<T, E>>` ↔ `Subset<Q, E>`: `from_err_and` / `From`, `into_err` / `as_err` / `as_err_mut`;
//!    - `Subset<IsErrOr<P>, Result<T, E>>` ↔ `Result<Subset<P, T>, E>`: `from_result_ok` / `From`, `into_result` / `as_result` / `as_result_mut`;
//!    - `Subset<IsOkOr<Q>, Result<T, E>>` ↔ `Result<T, Subset<Q, E>>`: `from_result_err` / `From`, `into_result` / `as_result` / `as_result_mut`;
//!    - `Subset<MatchResOnly<P, Q>, Result<T, E>>` ↔ `Result<Subset<P, T>, Subset<Q, E>>`: `from_result` / `From`, `into_result` / `as_result` / `as_result_mut`.
//!
//! All `as_mut` methods are strictly restricted to **logically equivalent rewrites** or **payload mutable borrows orthogonal to the outer discriminant**,
//! never exposing `as_mut` for one-way widenings, preventing invariant violations at the type level.

mod and_then;
mod option;
mod result;

#[cfg(test)]
mod tests {
    use core::cell::RefCell;

    use crate::func::branch::{
        AndThen, IsErr, IsErrAnd, IsErrOr, IsNoneOr, IsOk, IsOkAnd, IsOkOr, IsSome, IsSomeAnd,
        MatchResOnly,
    };
    use crate::func::cmp::Gt0;
    use crate::func::index::Index;
    use crate::func::int::IsEven;
    use crate::func::len::IsNonEmpty;
    use crate::func::wire::single::Then;
    use crate::pure::func::PureFunc;
    use crate::subset::Subset;

    #[test]
    fn and_then_and_nested_subset_equivalence_val_ref_mut_work() {
        type DepRule = AndThen<IsNonEmpty, Then<Index<0>, Gt0>>;
        type IndepThen = AndThen<Gt0, IsEven>;

        let mut raw = [7_i32, -2];
        let slice_mut: &mut [i32] = &mut raw[..];
        let dep_mut: &mut Subset<DepRule, [i32]> =
            Subset::try_from_mut(slice_mut).expect("non-empty and head > 0");
        {
            let nested_ref: &Subset<Then<Index<0>, Gt0>, Subset<IsNonEmpty, [i32]>> =
                dep_mut.promise_as_nest_first_inner();
            assert_eq!(*Index::<0>::call(nested_ref), 7);
            let back_ref: &Subset<DepRule, [i32]> =
                nested_ref.promise_as_flatten_then_inner_first();
            assert_eq!(back_ref.as_inner(), &[7, -2]);
        }
        {
            let nested_mut = dep_mut.promise_as_mut_nest_first_inner();
            let back_mut = nested_mut.promise_as_mut_flatten_then_inner_first();
            assert_eq!(back_mut.as_inner()[0], 7);
        }

        let dep_val: Subset<DepRule, [i32; 2]> = Subset::try_from_val([9, -1]).expect("valid");
        let nested_val: Subset<Then<Index<0>, Gt0>, Subset<IsNonEmpty, [i32; 2]>> =
            dep_val.promise_into_nest_first_inner();
        let back_val: Subset<DepRule, [i32; 2]> =
            nested_val.promise_into_flatten_then_inner_first();
        assert_eq!(*back_val.as_inner(), [9, -1]);

        // Independent `AndThen<Gt0, IsEven>`: nesting second inner and flattening outer first (by value, shared ref, exclusive mut ref).
        let mut indep: Subset<IndepThen, i32> =
            Subset::try_from_val(12_i32).expect("12 > 0 && even");
        {
            let n2_ref: &Subset<Gt0, Subset<IsEven, i32>> = indep.promise_as_nest_second_inner();
            let flat_o_ref: &Subset<AndThen<Gt0, IsEven>, i32> =
                n2_ref.promise_as_flatten_then_outer_first();
            assert_eq!(*flat_o_ref.as_base(), 12);
        }
        {
            let n2_mut: &mut Subset<Gt0, Subset<IsEven, i32>> =
                indep.promise_as_mut_nest_second_inner();
            let flat_o_mut: &mut Subset<AndThen<Gt0, IsEven>, i32> =
                n2_mut.promise_as_mut_flatten_then_outer_first();
            *flat_o_mut = Subset::try_from_val(24_i32).expect("24 > 0 && even");
        }
        let n2_val: Subset<Gt0, Subset<IsEven, i32>> = indep.promise_into_nest_second_inner();
        let flat_o_val: Subset<AndThen<Gt0, IsEven>, i32> =
            n2_val.promise_into_flatten_then_outer_first();
        assert_eq!(*flat_o_val.as_base(), 24);
    }

    #[test]
    fn option_and_result_proof_preserving_destructuring_and_lifting_work() {
        // 1. `IsSome` (including mutable payload update).
        let mut s_some: Subset<IsSome, Option<i32>> = Subset::from_some(10);
        assert_eq!(*s_some.as_some(), 10);
        *s_some.as_some_mut() = 20;
        assert_eq!(s_some.into_some(), 20);

        // 2. `IsSomeAnd<Gt0>` <-> `Subset<Gt0, i32>`
        let pos = Subset::<Gt0, i32>::try_from_val(5).expect("5 > 0");
        let mut opt_pos: Subset<IsSomeAnd<Gt0>, Option<i32>> = pos.into();
        assert_eq!(*opt_pos.as_some().as_inner(), 5);
        *opt_pos.as_some_mut() = Subset::try_from_val(9).expect("9 > 0");
        assert_eq!(*opt_pos.into_some().as_inner(), 9);

        // 3. `IsNoneOr<Gt0>` <-> `Option<Subset<Gt0, i32>>`
        let mut none_or: Subset<IsNoneOr<Gt0>, Option<i32>> =
            Some(Subset::<Gt0, i32>::try_from_val(4).expect("4 > 0")).into();
        assert_eq!(none_or.as_option().map(|s| *s.as_inner()), Some(4));
        if let Some(slot) = none_or.as_option_mut() {
            *slot = Subset::try_from_val(8).expect("8 > 0");
        }
        assert_eq!(none_or.into_option().map(|s| *s.as_inner()), Some(8));

        let none_case: Subset<IsNoneOr<Gt0>, Option<i32>> = None::<Subset<Gt0, i32>>.into();
        assert!(none_case.into_option().is_none());

        // 4. `IsOk` / `IsErr` / `IsOkAnd` / `IsErrAnd` / `IsErrOr` / `IsOkOr` / `MatchResOnly`
        let mut r_ok: Subset<IsOk, Result<i32, RefCell<bool>>> = Subset::from_ok(3);
        *r_ok.as_ok_mut() = 6;
        assert_eq!(r_ok.into_ok(), 6);

        let mut r_err: Subset<IsErr, Result<RefCell<bool>, &str>> = Subset::from_err("a");
        *r_err.as_err_mut() = "b";
        assert_eq!(r_err.into_err(), "b");

        let mut r_ok_pos: Subset<IsOkAnd<Gt0>, Result<i32, RefCell<bool>>> =
            Subset::<Gt0, i32>::try_from_val(7).expect("> 0").into();
        *r_ok_pos.as_ok_mut() = Subset::try_from_val(11).expect("> 0");
        assert_eq!(*r_ok_pos.into_ok().as_inner(), 11);

        let mut r_err_ne: Subset<IsErrAnd<IsNonEmpty>, Result<RefCell<bool>, &str>> =
            Subset::<IsNonEmpty, &str>::try_from_val("err")
                .expect("non-empty")
                .into();
        *r_err_ne.as_err_mut() = Subset::try_from_val("oops").expect("non-empty");
        assert_eq!(*r_err_ne.into_err().as_inner(), "oops");

        let mut r_err_or: Subset<IsErrOr<Gt0>, Result<i32, RefCell<bool>>> =
            Ok::<_, RefCell<bool>>(Subset::<Gt0, i32>::try_from_val(12).expect("> 0")).into();
        if let Ok(slot) = r_err_or.as_result_mut() {
            *slot = Subset::try_from_val(15).expect("> 0");
        }
        assert_eq!(r_err_or.into_result().expect("ok").into_inner(), 15);

        let mut r_ok_or: Subset<IsOkOr<IsNonEmpty>, Result<RefCell<bool>, &str>> =
            Err::<RefCell<bool>, _>(Subset::<IsNonEmpty, &str>::try_from_val("e1").expect("ne"))
                .into();
        if let Err(slot) = r_ok_or.as_result_mut() {
            *slot = Subset::try_from_val("e2").expect("ne");
        }
        assert_eq!(r_ok_or.into_result().expect_err("err").into_inner(), "e2");

        let dual_ok: Subset<MatchResOnly<IsEven, IsNonEmpty>, Result<i32, &str>> =
            Ok(Subset::<IsEven, i32>::try_from_val(8).expect("even")).into();
        assert_eq!(dual_ok.as_result().expect("ok").as_inner(), &8);
        let mut dual_err: Subset<MatchResOnly<IsEven, IsNonEmpty>, Result<i32, &str>> =
            Err(Subset::<IsNonEmpty, &str>::try_from_val("bad").expect("ne")).into();
        if let Err(slot) = dual_err.as_result_mut() {
            *slot = Subset::try_from_val("worse").expect("ne");
        }
        assert_eq!(
            dual_err.into_result().expect_err("err").into_inner(),
            "worse"
        );
    }
}
