//! End-to-end integration tests for the lossless exact bidirectional proof system (`Proof` / `CheckErr` / `BranchSplit` / `AndFirstSplit` / `AndSplit`).

use core::cell::Cell;
use core::error::Error;
use core::mem::size_of;

use fy_refine_core::func::cmp::{
    Ge0, GeConst, Gt0, GtConst, GtRefFork, GtRefPair, Le0, LeConst, LeRefFork, LeRefPair, Lt0,
    LtConst, LtRefFork,
};
use fy_refine_core::func::constant::{Const, I32, Usize};
use fy_refine_core::func::float::{IsCanonical, IsInfinite, IsNaN, IsNegZero, IsRat};
use fy_refine_core::func::int::{IsEven, IsOdd};
use fy_refine_core::func::len::{IsEmpty, IsNonEmpty, Len};
use fy_refine_core::func::logic::{
    AndFork, AndPair, IffFork, ImpliesFork, OrFork, OrPair, XorFork, XorPair,
};
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::wire::pair::{PipeLeft, SplitPairRef};
use fy_refine_core::func::wire::single::{ByRef, Id, Then};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::pred::{AutoNot, Not};
use fy_refine_core::pure::ty::IsBase;
use fy_refine_core::pure::view::HasView;
use fy_refine_core::subset::Subset;
use fy_refine_core::subset::float::CanonicalF32;

use fy_refine_core::subset::exact::{
    CheckErr, IffBranch, Mut, OrBranch, Proof, Ref, Val, XorBranch,
};

#[derive(Debug, PartialEq, Eq)]
struct Triple {
    a: i32,
    b: i32,
    c: i32,
    a_reads: Cell<usize>,
}
#[repr(transparent)]
#[derive(Debug)]
struct TripleView(Triple);
impl IsBase for Triple {}
impl IsBase for TripleView {}
// SAFETY: Idempotent self-view.
unsafe impl HasView for TripleView {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}
// SAFETY: Transparent wrapper that never exposes the mutable counter via invariants (used only in tests to assert `GetA` call counts, never affecting return values).
unsafe impl HasView for Triple {
    type View = TripleView;
    fn view(&self) -> &TripleView {
        // SAFETY: `TripleView` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(self).cast::<TripleView>() }
    }
}

struct GetA;
struct GetB;
struct GetC;
struct AIsEven;
impl AutoNot for AIsEven {}
// SAFETY: Returns only the immutable `&a` field (test read counter does not affect output).
unsafe impl<'a> PureFunc<&'a TripleView> for GetA {
    type Output = &'a i32;
    fn call(v: &'a TripleView) -> &'a i32 {
        v.0.a_reads.set(v.0.a_reads.get().saturating_add(1));
        &v.0.a
    }
}
// SAFETY: Returns only the immutable `&b` field.
unsafe impl<'a> PureFunc<&'a TripleView> for GetB {
    type Output = &'a i32;
    fn call(v: &'a TripleView) -> &'a i32 {
        &v.0.b
    }
}
// SAFETY: Returns only the immutable `&c` field.
unsafe impl<'a> PureFunc<&'a TripleView> for GetC {
    type Output = &'a i32;
    fn call(v: &'a TripleView) -> &'a i32 {
        &v.0.c
    }
}
// SAFETY: Reads the immutable `a` field.
unsafe impl<'a> PureFunc<&'a TripleView> for AIsEven {
    type Output = bool;
    fn call(v: &'a TripleView) -> bool {
        v.0.a % 2 == 0
    }
}

#[test]
fn trace_sizes_and_and_or_exact_duality_work() {
    type Gt10 = GtConst<Const<I32<10>>>;
    type Le10 = LeConst<Const<I32<10>>>;
    type AndRule = AndFork<Gt0, IsEven>;
    type OrRule = OrFork<Lt0, Gt10>;

    // Pure leaf / pure conjunction traces occupy 0 bytes, matching the exact size of the inner type.
    assert_eq!(size_of::<Proof<Gt0, i32, Val>>(), size_of::<i32>());
    assert_eq!(size_of::<Proof<AndRule, i32, Val>>(), size_of::<i32>());
    assert_eq!(
        size_of::<CheckErr<Not<OrRule>, i32, Val>>(),
        size_of::<i32>()
    );
    // A single-level branch trace occupies only 1 byte.
    assert_eq!(
        size_of::<fy_refine_core::subset::exact::TraceOf<OrRule>>(),
        1
    );
    assert_eq!(
        size_of::<fy_refine_core::subset::exact::TraceOf<Not<AndRule>>>(),
        1
    );

    // 1. AndFork<Gt0, IsEven>
    let ok = Subset::<AndRule, i32>::try_prove_val(8_i32).expect("8 > 0 && even");
    assert_eq!(*ok.promise_as_drop_second().as_subset().as_inner(), 8);
    assert_eq!(*ok.promise_as_drop_first().as_subset().as_inner(), 8);
    let ok_sub: Subset<AndRule, i32> = ok.into();
    assert_eq!(*ok_sub.as_inner(), 8);

    let e1 = Subset::<AndRule, i32>::try_from_val(-3_i32).expect_err("-3 <= 0");
    assert_eq!(e1.as_subset().as_inner(), &-3);
    let e1_as_proof: Proof<Not<AndRule>, i32, Val> = e1.into();
    match e1_as_proof.into_branch() {
        OrBranch::First(le0) => {
            let s: Subset<Le0, i32> = le0.into_subset();
            assert_eq!(*s.as_inner(), -3);
        }
        OrBranch::Second(_) => panic!("expected First(Le0)"),
    }

    let e2 = Subset::<AndRule, i32>::try_from_val(7_i32).expect_err("7 > 0 but odd");
    match e2.into_branch() {
        OrBranch::First(_) => panic!("expected Second(Gt0 && IsOdd)"),
        OrBranch::Second(step2) => {
            let prev: &Subset<Gt0, i32> = step2.promise_as_drop_second().into_subset();
            let this: &Subset<IsOdd, i32> = step2.promise_as_drop_first().into_subset();
            assert_eq!(*prev.as_inner(), 7);
            assert_eq!(*this.as_inner(), 7);
            let full: Subset<AndFork<Gt0, IsOdd>, i32> = step2.into_subset();
            assert_eq!(*full.as_inner(), 7);
        }
    }

    // 2. `OrFork<Lt0, Gt10>`: lossless positive two-branch proof (via `try_prove_val`) + single conjunctive error `[0, 10]`
    let ok_l = Subset::<OrRule, i32>::try_prove_val(-5_i32).expect("-5 < 0");
    assert_eq!(*ok_l.as_subset().as_inner(), -5);
    match ok_l.into_branch() {
        OrBranch::First(lt0) => {
            let s: Subset<Lt0, i32> = lt0.into_subset();
            assert_eq!(*s.as_inner(), -5);
        }
        OrBranch::Second(_) => panic!("expected First(Lt0)"),
    }

    let ok_r = Subset::<OrRule, i32>::try_prove_val(42_i32).expect("42 > 10");
    match ok_r.into_branch() {
        OrBranch::First(_) => panic!("expected Second(Ge0 && Gt10)"),
        OrBranch::Second(ge0_and_gt10) => {
            let prev: &Subset<Ge0, i32> = ge0_and_gt10.promise_as_drop_second().into_subset();
            let this: &Subset<Gt10, i32> = ge0_and_gt10.promise_as_drop_first().into_subset();
            assert_eq!(*prev.as_inner(), 42);
            assert_eq!(*this.as_inner(), 42);
            let full: Subset<AndFork<Ge0, Gt10>, i32> = ge0_and_gt10.into_subset();
            assert_eq!(*full.as_inner(), 42);
        }
    }

    let err_or = Subset::<OrRule, i32>::try_from_val(5_i32).expect_err("5 in [0, 10]");
    let in_0_10: Subset<AndFork<Ge0, Le10>, i32> = err_or.into_subset();
    assert_eq!(*in_0_10.as_inner(), 5);
}

#[test]
fn implies_xor_and_iff_exact_duality_work() {
    type Gt10 = GtConst<Const<I32<10>>>;
    type Lt20 = LtConst<Const<I32<20>>>;
    type Ge20 = GeConst<Const<I32<20>>>;
    type Imp = ImpliesFork<Gt10, Lt20>;
    type XorRule = XorFork<Gt0, IsEven>;
    type IffRule = IffFork<Gt0, IsEven>;

    // 1. `ImpliesFork<Gt10, Lt20>` (`= OrFork<Le10, Lt20>`)
    match Subset::<Imp, i32>::try_prove_val(5_i32)
        .expect("vacuously true")
        .into_branch()
    {
        OrBranch::First(le10) => assert_eq!(*le10.into_subset().as_inner(), 5),
        OrBranch::Second(_) => panic!("expected vacuous First(Le10)"),
    }
    match Subset::<Imp, i32>::try_prove_val(15_i32)
        .expect("15 > 10 && 15 < 20")
        .into_branch()
    {
        OrBranch::Second(gt10_lt20) => {
            let s: Subset<AndFork<Gt10, Lt20>, i32> = gt10_lt20.into_subset();
            assert_eq!(*s.as_inner(), 15);
        }
        OrBranch::First(_) => panic!("expected Second(Gt10 && Lt20)"),
    }
    let imp_err: Subset<AndFork<Gt10, Ge20>, i32> = Subset::<Imp, i32>::try_from_val(25_i32)
        .expect_err("25 > 10 && 25 >= 20")
        .into_subset();
    assert_eq!(*imp_err.as_inner(), 25);

    // 2. XorFork<Gt0, IsEven> & IffFork<Gt0, IsEven>
    match Subset::<XorRule, i32>::try_prove_val(3_i32)
        .expect("pos odd")
        .into_branch()
    {
        XorBranch::TrueFalse(p) => {
            let s: Subset<AndFork<Gt0, IsOdd>, i32> = p.into_subset();
            assert_eq!(*s.as_inner(), 3);
        }
        XorBranch::FalseTrue(_) => panic!("expected TrueFalse"),
    }
    match Subset::<XorRule, i32>::try_prove_val(-4_i32)
        .expect("neg even")
        .into_branch()
    {
        XorBranch::FalseTrue(p) => {
            let s: Subset<AndFork<Le0, IsEven>, i32> = p.into_subset();
            assert_eq!(*s.as_inner(), -4);
        }
        XorBranch::TrueFalse(_) => panic!("expected FalseTrue"),
    }
    match Subset::<XorRule, i32>::try_from_val(4_i32)
        .expect_err("pos even violates xor")
        .into_branch()
    {
        IffBranch::BothTrue(e) => {
            let s: Subset<AndFork<Gt0, IsEven>, i32> = e.into_subset();
            assert_eq!(*s.as_inner(), 4);
        }
        IffBranch::BothFalse(_) => panic!("expected BothTrue"),
    }
    match Subset::<XorRule, i32>::try_from_val(-3_i32)
        .expect_err("neg odd violates xor")
        .into_branch()
    {
        IffBranch::BothFalse(e) => {
            let s: Subset<AndFork<Le0, IsOdd>, i32> = e.into_subset();
            assert_eq!(*s.as_inner(), -3);
        }
        IffBranch::BothTrue(_) => panic!("expected BothFalse"),
    }

    match Subset::<IffRule, i32>::try_prove_val(4_i32)
        .expect("both true")
        .into_branch()
    {
        IffBranch::BothTrue(p) => assert_eq!(*p.into_subset().as_inner(), 4),
        IffBranch::BothFalse(_) => panic!("expected BothTrue"),
    }
    match Subset::<IffRule, i32>::try_from_val(3_i32)
        .expect_err("true-false violates iff")
        .into_branch()
    {
        XorBranch::TrueFalse(e) => assert_eq!(*e.into_subset().as_inner(), 3),
        XorBranch::FalseTrue(_) => panic!("expected TrueFalse"),
    }
}

#[test]
fn float_is_rat_and_three_step_chain_lossless_decomposition() {
    type Lt100 = LtConst<Const<I32<100>>>;
    type Ge100 = GeConst<Const<I32<100>>>;
    type Chain3 = AndFork<Gt0, AndFork<Lt100, IsEven>>;

    // 1. Three-layer float `IsRat` automatically splits out `-0.0` / `NaN` / `±inf`, and the `±inf` branch recovers `CanonicalF32` at zero cost.
    let rat: Subset<IsRat, f32> = Subset::try_from_val(2.5_f32).expect("2.5 is rat");
    assert_eq!(*rat.as_inner(), 2.5_f32);

    match Subset::<IsRat, f32>::try_from_val(-0.0_f32)
        .expect_err("-0.0 rejected")
        .into_branch()
    {
        OrBranch::First(not_canon) => match not_canon.into_branch() {
            OrBranch::First(neg_zero) => {
                let s: Subset<IsNegZero, f32> = neg_zero.into_subset();
                assert_eq!(s.as_inner().to_bits(), (-0.0_f32).to_bits());
            }
            OrBranch::Second(_) => panic!("expected -0.0"),
        },
        OrBranch::Second(_) => panic!("expected First(Not<IsCanonical>)"),
    }

    match Subset::<IsRat, f32>::try_from_val(f32::NAN)
        .expect_err("NaN rejected")
        .into_branch()
    {
        OrBranch::First(not_canon) => match not_canon.into_branch() {
            OrBranch::Second(not_nz_nan) => {
                let s: Subset<AndFork<Not<IsNegZero>, IsNaN>, f32> = not_nz_nan.into_subset();
                assert!(s.as_inner().is_nan());
            }
            OrBranch::First(_) => panic!("expected NaN"),
        },
        OrBranch::Second(_) => panic!("expected First(Not<IsCanonical>)"),
    }

    match Subset::<IsRat, f32>::try_from_val(f32::INFINITY)
        .expect_err("+inf rejected")
        .into_branch()
    {
        OrBranch::Second(canon_and_inf) => {
            // Recover `CanonicalF32` directly and losslessly.
            let canon_inf: CanonicalF32 = *canon_and_inf.promise_as_drop_second().into_subset();
            assert_eq!(*canon_inf.as_base(), f32::INFINITY);
            let both: Subset<AndFork<IsCanonical, IsInfinite>, f32> = canon_and_inf.into_subset();
            assert_eq!(*both.as_base(), f32::INFINITY);
        }
        OrBranch::First(_) => panic!("expected Second(IsCanonical && IsInfinite)"),
    }

    // 2. Three-step chain calls `.into_branch()` uniformly all the way down while preserving every predecessor.
    match Subset::<Chain3, i32>::try_from_val(101_i32)
        .expect_err("101 >= 100")
        .into_branch()
    {
        OrBranch::Second(step2) => match step2.into_branch() {
            OrBranch::First(gt0_and_ge100) => {
                let s: Subset<AndFork<Gt0, Ge100>, i32> = gt0_and_ge100.into_subset();
                assert_eq!(*s.as_inner(), 101);
            }
            OrBranch::Second(_) => panic!("expected First(Gt0 && Ge100)"),
        },
        OrBranch::First(_) => panic!("expected Second"),
    }

    match Subset::<Chain3, i32>::try_from_val(33_i32)
        .expect_err("33 is odd")
        .into_branch()
    {
        OrBranch::Second(step2) => match step2.into_branch() {
            OrBranch::Second(gt0_lt100_odd) => {
                let s: Subset<AndFork<Gt0, AndFork<Lt100, IsOdd>>, i32> =
                    gt0_lt100_odd.into_subset();
                assert_eq!(*s.as_inner(), 33);
            }
            OrBranch::First(_) => panic!("expected Second(Gt0 && (Lt100 && IsOdd))"),
        },
        OrBranch::First(_) => panic!("expected Second"),
    }
}

#[test]
fn four_step_chain_and_dual_branch_conjunction_lossless_decomposition() {
    use fy_refine_core::func::cmp::{EqConst, NeConst};

    type Lt100 = LtConst<Const<I32<100>>>;
    type Ne42 = NeConst<Const<I32<42>>>;
    type Eq42 = EqConst<Const<I32<42>>>;
    type Chain4 = AndFork<Gt0, AndFork<Lt100, AndFork<IsEven, Ne42>>>;
    type Chain4Step4Err = AndFork<Gt0, AndFork<Lt100, AndFork<IsEven, Eq42>>>;
    type Gt10 = GtConst<Const<I32<10>>>;
    type Eq15 = EqConst<Const<I32<15>>>;
    type DualBranch = AndFork<OrFork<Lt0, Gt10>, OrFork<IsEven, Eq15>>;
    type DualSecondLeaf = AndFork<AndFork<Ge0, Gt10>, AndFork<IsOdd, Eq15>>;

    // 1. 4-step chain: step 4 (`Ne42`) fails; calling `.into_branch()` 3 times preserves all 3 preceding promises losslessly.
    match Subset::<Chain4, i32>::try_from_val(42_i32)
        .expect_err("42 == 42")
        .into_branch()
    {
        OrBranch::Second(s2) => match s2.into_branch() {
            OrBranch::Second(s3) => match s3.into_branch() {
                OrBranch::Second(s4) => {
                    let full: Subset<Chain4Step4Err, i32> = s4.into_subset();
                    assert_eq!(*full.as_inner(), 42);
                }
                OrBranch::First(_) => panic!("expected step 4 failure (Eq42)"),
            },
            OrBranch::First(_) => panic!("expected step 3+"),
        },
        OrBranch::First(_) => panic!("expected step 2+"),
    }

    // 2. Conjunction with branches on both sides: decomposes the first operand losslessly in evaluation order, then the second.
    match Subset::<DualBranch, i32>::try_prove_val(15_i32)
        .expect("15 > 10 && 15 == 15")
        .into_branch()
    {
        OrBranch::Second(after_first) => match after_first.into_branch() {
            OrBranch::Second(leaf_pair) => {
                let full: Subset<DualSecondLeaf, i32> = leaf_pair.into_subset();
                assert_eq!(*full.as_inner(), 15);
            }
            OrBranch::First(_) => panic!("expected IsOdd && Eq15"),
        },
        OrBranch::First(_) => panic!("expected Ge0 && Gt10"),
    }
}

#[test]
fn then_byref_unsized_ref_mut_and_pair_logic_work() {
    type Len1To9 = Then<Len, ByRef<AndFork<Gt0, LtConst<Const<Usize<10>>>>>>;
    type Ge10 = GeConst<Const<Usize<10>>>;
    type PairAnd = Then<SplitPairRef, AndPair<Gt0, IsNonEmpty>>;
    type PairOr = Then<SplitPairRef, OrPair<Gt0, IsNonEmpty>>;
    type PairXor = Then<SplitPairRef, XorPair<Gt0, IsNonEmpty>>;
    type PairLeftGt0 = Then<SplitPairRef, Then<Proj<0>, Gt0>>;
    type PairRightNonEmpty = Then<SplitPairRef, Then<Proj<1>, IsNonEmpty>>;
    type PairGt0Empty = Then<SplitPairRef, AndPair<Gt0, IsEmpty>>;
    type PairLe0NonEmpty = Then<SplitPairRef, AndPair<Le0, IsNonEmpty>>;

    fn ensure_pos_even(x: &mut i32) -> &mut Subset<AndFork<Gt0, IsEven>, i32> {
        match Subset::<AndFork<Gt0, IsEven>, i32>::try_prove_mut(x) {
            Ok(ok) => {
                let ok_typed: Proof<AndFork<Gt0, IsEven>, i32, Mut<'_>> = ok;
                ok_typed.into()
            }
            Err(err) => {
                let raw: &mut i32 = err.into_inner();
                *raw = 2;
                Subset::<AndFork<Gt0, IsEven>, i32>::try_from_mut(raw).expect("2 > 0 && even")
            }
        }
    }

    // 1. Penetrating decomposition through `Then<Len, ByRef<AndFork<Gt0, Lt10>>>` + `?Sized` `&str` / `&mut`
    let ok_ref: Proof<Len1To9, str, Ref<'_>> =
        Subset::<Len1To9, str>::try_prove_ref("rust").expect("len 4");
    let sub_str: &Subset<Len1To9, str> = ok_ref.into();
    assert_eq!(sub_str.as_inner(), "rust");

    let err_empty = Subset::<Len1To9, str>::try_from_ref("").expect_err("empty");
    match err_empty.into_branch() {
        OrBranch::First(e) => {
            let s: &Subset<Then<Len, ByRef<Le0>>, str> = e.into_subset();
            assert_eq!(s.as_inner(), "");
        }
        OrBranch::Second(_) => panic!("expected empty First"),
    }

    let err_long = Subset::<Len1To9, str>::try_from_ref("0123456789abc").expect_err("too long");
    match err_long.into_branch() {
        OrBranch::Second(e) => {
            let prev: &Subset<Then<Len, ByRef<Gt0>>, str> =
                e.promise_as_drop_second().into_subset();
            let this: &Subset<Then<Len, ByRef<Ge10>>, str> =
                e.promise_as_drop_first().into_subset();
            assert_eq!(prev.as_inner(), "0123456789abc");
            assert_eq!(this.as_inner(), "0123456789abc");
        }
        OrBranch::First(_) => panic!("expected too long Second"),
    }

    // 2. Under NLL, a failed `Mut<'a>` proof returns `&mut T` via `into_inner` for in-place repair.
    let mut n = -7_i32;
    let fixed = ensure_pos_even(&mut n);
    assert_eq!(*fixed.as_inner(), 2);

    // 3. Exact decomposition of `AndPair` / `OrPair` / `XorPair` (applied to 2-tuples via `SplitPairRef`)
    let p_ok = Subset::<PairAnd, (i32, &str)>::try_prove_val((5, "hi")).expect("valid");
    let left_only: &Subset<PairLeftGt0, (i32, &str)> = p_ok.promise_as_drop_second().into_subset();
    let right_only: &Subset<PairRightNonEmpty, (i32, &str)> =
        p_ok.promise_as_drop_first().into_subset();
    assert_eq!(left_only.as_inner().0, 5);
    assert_eq!(right_only.as_inner().1, "hi");

    match Subset::<PairAnd, (i32, &str)>::try_from_val((5, ""))
        .expect_err("empty str")
        .into_branch()
    {
        OrBranch::Second(e) => {
            let s: Subset<PairGt0Empty, (i32, &str)> = e.into_subset();
            assert_eq!(s.as_inner(), &(5, ""));
        }
        OrBranch::First(_) => panic!("expected Second"),
    }

    match Subset::<PairOr, (i32, &str)>::try_prove_val((-1, "ok"))
        .expect("second holds")
        .into_branch()
    {
        OrBranch::Second(p) => {
            let s: Subset<PairLe0NonEmpty, (i32, &str)> = p.into_subset();
            assert_eq!(s.as_inner(), &(-1, "ok"));
        }
        OrBranch::First(_) => panic!("expected Second"),
    }

    match Subset::<PairXor, (i32, &str)>::try_prove_val((1, ""))
        .expect("true-false")
        .into_branch()
    {
        XorBranch::TrueFalse(p) => {
            let s: Subset<PairGt0Empty, (i32, &str)> = p.into_subset();
            assert_eq!(s.as_inner(), &(1, ""));
        }
        XorBranch::FalseTrue(_) => panic!("expected TrueFalse"),
    }
}

#[test]
fn non_static_no_debug_non_puredrop_error_and_nested_refine_work() {
    struct NoDebugNonPureDrop<'a>(&'a str);
    impl Drop for NoDebugNonPureDrop<'_> {
        fn drop(&mut self) {}
    }
    impl IsBase for NoDebugNonPureDrop<'_> {}
    // SAFETY: Exposes only a read-only inner slice reference.
    unsafe impl HasView for NoDebugNonPureDrop<'_> {
        type View = str;
        fn view(&self) -> &str {
            self.0
        }
    }

    fn propagate_error(x: i32) -> Result<Subset<Gt0, i32>, CheckErr<Le0, i32>> {
        Subset::try_from_val(x)
    }

    let local = String::from("ab");
    let Err(nd_err) =
        Subset::<IsEmpty, NoDebugNonPureDrop<'_>>::try_from_val(NoDebugNonPureDrop(local.as_str()))
    else {
        panic!("not empty");
    };
    let msg = format!("{nd_err}");
    assert!(msg.contains("IsNonEmpty"));
    assert_eq!(nd_err.into_inner().0, "ab");

    let err_obj = propagate_error(-9).expect_err("neg");
    let dyn_err: &dyn Error = &err_obj;
    assert!(format!("{dyn_err}").contains("Le0"));

    let pos: Subset<Gt0, i32> = Subset::try_from_val(9_i32).expect("9 > 0");
    let nested_err = Subset::<AndFork<IsEven, LtConst<Const<I32<100>>>>, _>::try_from_val(pos)
        .expect_err("9 is odd");
    assert_eq!(*nested_err.as_base(), 9);
    let recovered_pos: Subset<Gt0, i32> = nested_err.into_inner();
    assert_eq!(*recovered_pos.as_inner(), 9);
}

#[test]
fn triple_struct_cross_field_direct_style_and_auto_not_work() {
    type AGtB = GtRefFork<GetA, GetB>;
    type AGtC = GtRefFork<GetA, GetC>;
    type BLtC = LtRefFork<GetB, GetC>;
    type DirectRule = AndFork<AGtB, AndFork<AGtC, BLtC>>;

    let ok_t = Triple {
        a: 10,
        b: 3,
        c: 7,
        a_reads: Cell::new(0),
    };
    let valid: Subset<DirectRule, Triple> =
        Subset::try_from_val(ok_t).expect("10 > 3 && 10 > 7 && 3 < 7");
    assert_eq!(valid.as_inner().a, 10);

    let fail_c = Triple {
        a: 10,
        b: 8,
        c: 5,
        a_reads: Cell::new(0),
    };
    match Subset::<DirectRule, Triple>::try_from_val(fail_c)
        .expect_err("8 >= 5")
        .into_branch()
    {
        OrBranch::Second(step2) => match step2.into_branch() {
            OrBranch::Second(e3) => {
                assert_eq!(e3.promise_as_drop_second().as_subset().as_inner().a, 10);
                let _full: Subset<AndFork<AGtB, AndFork<AGtC, Not<BLtC>>>, Triple> =
                    e3.into_subset();
            }
            OrBranch::First(_) => panic!("expected step 3 failure (b >= c)"),
        },
        OrBranch::First(_) => panic!("expected Second"),
    }

    // Explicitly assert `Not<AGtB> == LeRefFork<GetA, GetB>`.
    let fail_ab = Triple {
        a: 2,
        b: 5,
        c: 9,
        a_reads: Cell::new(0),
    };
    match Subset::<DirectRule, Triple>::try_from_val(fail_ab)
        .expect_err("2 <= 5")
        .into_branch()
    {
        OrBranch::First(e1) => {
            let s: Subset<LeRefFork<GetA, GetB>, Triple> = e1.into_subset();
            assert_eq!(s.as_inner().a, 2);
        }
        OrBranch::Second(_) => panic!("expected First(a <= b)"),
    }

    // Verify custom `AutoNot` predicates join exact checking with zero boilerplate and short-circuit `GetA`.
    let custom_err = Subset::<AndFork<AIsEven, AGtB>, Triple>::try_from_val(Triple {
        a: 9,
        b: 3,
        c: 7,
        a_reads: Cell::new(0),
    })
    .expect_err("9 is odd");
    assert_eq!(custom_err.as_inner().a_reads.get(), 0);
    match custom_err.into_branch() {
        OrBranch::First(e) => {
            let _s: Subset<Not<AIsEven>, Triple> = e.into_subset();
        }
        OrBranch::Second(_) => panic!("expected First(Not<AIsEven>)"),
    }
}

#[test]
fn triple_struct_cross_field_pipe_left_single_eval_works() {
    type BLtC = LtRefFork<GetB, GetC>;
    type AChecks = PipeLeft<GetA, AndFork<GtRefPair<Id, GetB>, GtRefPair<Id, GetC>>>;
    type AGtBAndLeC = PipeLeft<GetA, AndFork<GtRefPair<Id, GetB>, LeRefPair<Id, GetC>>>;
    type SingleARule = AndFork<AChecks, BLtC>;

    let once_ok = Triple {
        a: 10,
        b: 3,
        c: 7,
        a_reads: Cell::new(0),
    };
    let p_once = Subset::<SingleARule, Triple>::try_from_val(once_ok).expect("valid");
    assert_eq!(p_once.as_inner().a_reads.get(), 1);

    let once_fail_ac = Triple {
        a: 6,
        b: 3,
        c: 9,
        a_reads: Cell::new(0),
    };
    let err_ac = Subset::<SingleARule, Triple>::try_from_val(once_fail_ac).expect_err("6 <= 9");
    assert_eq!(err_ac.as_inner().a_reads.get(), 1);
    match err_ac.into_branch() {
        OrBranch::First(a_checks_err) => match a_checks_err.into_branch() {
            OrBranch::Second(a_gt_b_but_le_c) => {
                let s: Subset<AGtBAndLeC, Triple> = a_gt_b_but_le_c.into_subset();
                assert_eq!(s.as_inner().a, 6);
            }
            OrBranch::First(_) => panic!("expected a > b && a <= c"),
        },
        OrBranch::Second(_) => panic!("expected First(AChecks failed)"),
    }
}

#[test]
fn with_left_ref_and_with_right_ref_transparent_exact_branch_work() {
    use fy_refine_core::func::cmp::{EqRef, GtRef, LeRef, LtRef, NeRef};
    use fy_refine_core::func::wire::pair::{
        MapLeft, MapRight, UnitLeft, UnitRight, WithLeftRef, WithRightRef,
    };

    type LeftWrap =
        Then<UnitLeft, Then<MapLeft<Const<I32<10>>>, WithLeftRef<OrFork<LtRef, EqRef>>>>;
    type LeftEq10 = Then<UnitLeft, Then<MapLeft<Const<I32<10>>>, WithLeftRef<EqRef>>>;
    type RightWrap =
        Then<UnitRight, Then<MapRight<Const<I32<10>>>, WithRightRef<AndFork<GtRef, NeRef>>>>;
    type RightLe10 = Then<UnitRight, Then<MapRight<Const<I32<10>>>, WithRightRef<LeRef>>>;

    // `WithLeftRef<OrFork<LtRef, EqRef>>`: 10 < x || 10 == x
    match Subset::<LeftWrap, i32>::try_prove_val(10_i32)
        .expect("10 == 10")
        .into_branch()
    {
        OrBranch::Second(ge_and_eq) => {
            let eq_only = ge_and_eq.promise_into_drop_first();
            let s: Subset<LeftEq10, i32> = eq_only.into_subset();
            assert_eq!(*s.as_inner(), 10);
        }
        OrBranch::First(_) => panic!("expected Second(10 >= 10 && 10 == 10)"),
    }

    // `WithRightRef<AndFork<GtRef, NeRef>>`: drills into `OrFork<LeRef, EqRef>` on failure
    match Subset::<RightWrap, i32>::try_from_val(5_i32)
        .expect_err("5 <= 10")
        .into_branch()
    {
        OrBranch::First(le_err) => {
            let s: Subset<RightLe10, i32> = le_err.into_subset();
            assert_eq!(*s.as_inner(), 5);
        }
        OrBranch::Second(_) => panic!("expected First(5 <= 10)"),
    }
}

#[test]
fn try_index_option_and_result_exact_decomposition_work() {
    use core::cell::RefCell;

    use fy_refine_core::func::branch::{
        IsErr, IsErrAnd, IsErrOr, IsNone, IsOk, IsOkAnd, IsOkOr, IsSomeAnd,
    };
    use fy_refine_core::func::index::TryIndex;

    use fy_refine_core::subset::exact::{OptBranch, ResBranch};

    type ThirdPosEven = Then<TryIndex<2>, IsSomeAnd<AndFork<Gt0, IsEven>>>;
    type ThirdGt0Odd = Then<TryIndex<2>, IsSomeAnd<AndFork<Gt0, IsOdd>>>;

    assert_eq!(
        size_of::<fy_refine_core::subset::exact::TraceOf<ThirdPosEven>>(),
        0
    );
    let ok_p = Subset::<ThirdPosEven, [i32]>::try_prove_ref(&[0, 0, 8][..]).expect("8 > 0 even");
    let first_gt0: &Subset<Then<TryIndex<2>, IsSomeAnd<Gt0>>, [i32]> =
        ok_p.promise_as_drop_second().into_subset();
    let second_even: &Subset<Then<TryIndex<2>, IsSomeAnd<IsEven>>, [i32]> =
        ok_p.promise_as_drop_first().into_subset();
    assert_eq!(first_gt0.as_inner()[2], 8);
    assert_eq!(second_even.as_inner()[2], 8);

    match Subset::<ThirdPosEven, [i32]>::try_from_ref(&[1, 2][..])
        .expect_err("oob")
        .into_branch()
    {
        OptBranch::None(oob) => {
            let s: &Subset<Then<TryIndex<2>, IsNone>, [i32]> = oob.into_subset();
            assert_eq!(s.as_inner().len(), 2);
        }
        OptBranch::Some(_) => panic!("expected OptBranch::None"),
    }
    match Subset::<ThirdPosEven, [i32]>::try_from_ref(&[1, 2, -4][..])
        .expect_err("<= 0")
        .into_branch()
    {
        OptBranch::Some(bad) => match bad.into_branch() {
            OrBranch::First(le0) => {
                let s: &Subset<Then<TryIndex<2>, IsSomeAnd<Le0>>, [i32]> = le0.into_subset();
                assert_eq!(s.as_inner()[2], -4);
            }
            OrBranch::Second(_) => panic!("expected First(Le0)"),
        },
        OptBranch::None(_) => panic!("expected OptBranch::Some"),
    }
    match Subset::<ThirdPosEven, [i32]>::try_from_ref(&[1, 2, 7][..])
        .expect_err("odd")
        .into_branch()
    {
        OptBranch::Some(bad) => match bad.into_branch() {
            OrBranch::Second(gt0_odd) => {
                let s: &Subset<ThirdGt0Odd, [i32]> = gt0_odd.into_subset();
                assert_eq!(s.as_inner()[2], 7);
            }
            OrBranch::First(_) => panic!("expected Second(Gt0 && IsOdd)"),
        },
        OptBranch::None(_) => panic!("expected OptBranch::Some"),
    }

    match Subset::<IsOkAnd<Gt0>, Result<i32, RefCell<bool>>>::try_from_val(Err(RefCell::new(true)))
        .expect_err("err")
        .into_branch()
    {
        ResBranch::Err(is_err) => {
            let s: Subset<IsErr, Result<i32, RefCell<bool>>> = is_err.into_subset();
            assert!(*s.as_err().borrow());
        }
        ResBranch::Ok(_) => panic!("expected ResBranch::Err"),
    }
    match Subset::<IsErrOr<Gt0>, Result<i32, RefCell<bool>>>::try_prove_val(Ok(5))
        .expect("ok > 0")
        .into_branch()
    {
        ResBranch::Ok(ok_gt0) => {
            let s: Subset<IsOkAnd<Gt0>, Result<i32, RefCell<bool>>> = ok_gt0.into_subset();
            assert_eq!(*s.as_ok().as_inner(), 5);
        }
        ResBranch::Err(_) => panic!("expected ResBranch::Ok"),
    }
    match Subset::<IsErrAnd<IsNonEmpty>, Result<RefCell<bool>, &str>>::try_from_val(Ok(
        RefCell::new(false),
    ))
    .expect_err("ok")
    .into_branch()
    {
        ResBranch::Ok(is_ok) => {
            let s: Subset<IsOk, Result<RefCell<bool>, &str>> = is_ok.into_subset();
            assert!(!*s.as_ok().borrow());
        }
        ResBranch::Err(_) => panic!("expected ResBranch::Ok"),
    }
    match Subset::<IsOkOr<IsNonEmpty>, Result<RefCell<bool>, &str>>::try_prove_val(Err("bad"))
        .expect("err non-empty")
        .into_branch()
    {
        ResBranch::Err(err_ne) => {
            let s: Subset<IsErrAnd<IsNonEmpty>, Result<RefCell<bool>, &str>> = err_ne.into_subset();
            assert_eq!(*s.as_err().as_inner(), "bad");
        }
        ResBranch::Ok(_) => panic!("expected ResBranch::Err"),
    }
}

#[test]
fn dependent_control_flow_exact_decomposition_work() {
    use fy_refine_core::func::branch::{AndThen, IfElse, ImpliesThen, RefineIf};
    use fy_refine_core::func::index::Index;
    use fy_refine_core::func::logic::True;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::IfBranch;

    type IfRule = IfElse<Gt0, IsEven, IsOdd>;
    type RefineRule = RefineIf<IsNonEmpty, Then<Index<0>, Gt0>, Always<True>>;
    type DepBranchRule = AndThen<IsNonEmpty, Then<Index<0>, OrFork<Gt0, IsEven>>>;
    type DepLe0Even = AndThen<IsNonEmpty, Then<Index<0>, AndFork<Le0, IsEven>>>;

    match Subset::<IfRule, i32>::try_prove_val(-3_i32)
        .expect("-3 is odd")
        .into_branch()
    {
        IfBranch::Else(le0_odd) => {
            let s: Subset<AndFork<Le0, IsOdd>, i32> = le0_odd.into_subset();
            assert_eq!(*s.as_inner(), -3);
        }
        IfBranch::Then(_) => panic!("expected IfBranch::Else"),
    }
    match Subset::<IfRule, i32>::try_from_val(3_i32)
        .expect_err("3 > 0 but odd")
        .into_branch()
    {
        IfBranch::Then(gt0_odd) => {
            let s: Subset<AndFork<Gt0, IsOdd>, i32> = gt0_odd.into_subset();
            assert_eq!(*s.as_inner(), 3);
        }
        IfBranch::Else(_) => panic!("expected IfBranch::Then"),
    }

    match Subset::<RefineRule, [i32]>::try_prove_ref(&[9_i32][..])
        .expect("non-empty > 0")
        .into_branch()
    {
        IfBranch::Then(ne_gt0) => {
            let sub: &Subset<AndThen<IsNonEmpty, Then<Index<0>, Gt0>>, [i32]> =
                ne_gt0.into_subset();
            assert_eq!(*Index::<0>::call(sub.promise_as_nest_first_inner()), 9);
        }
        IfBranch::Else(_) => panic!("expected IfBranch::Then"),
    }
    match Subset::<RefineRule, [i32]>::try_from_ref(&[-2_i32][..])
        .expect_err("head <= 0")
        .into_branch()
    {
        IfBranch::Then(ne_le0) => {
            let sub: &Subset<AndThen<IsNonEmpty, Then<Index<0>, Le0>>, [i32]> =
                ne_le0.into_subset();
            assert_eq!(*Index::<0>::call(sub.promise_as_nest_first_inner()), -2);
        }
        IfBranch::Else(_) => panic!("expected IfBranch::Then"),
    }

    match Subset::<DepBranchRule, [i32]>::try_prove_ref(&[-4_i32][..])
        .expect("-4 is even")
        .into_branch()
    {
        OrBranch::Second(ne_le0_even) => {
            let sub: &Subset<DepLe0Even, [i32]> = ne_le0_even.into_subset();
            assert_eq!(*Index::<0>::call(sub.promise_as_nest_first_inner()), -4);
        }
        OrBranch::First(_) => panic!("expected Second(Le0 && IsEven)"),
    }
    match Subset::<ImpliesThen<IsNonEmpty, Then<Index<0>, Gt0>>, [i32]>::try_prove_ref(&[][..])
        .expect("vacuous empty")
        .into_branch()
    {
        OrBranch::First(empty) => {
            let s: &Subset<IsEmpty, [i32]> = empty.into_subset();
            assert_eq!(s.as_inner(), <&[i32]>::default());
        }
        OrBranch::Second(_) => panic!("expected First(IsEmpty)"),
    }
}

#[test]
fn non_static_and_then_and_option_exact_decomposition_work() {
    use fy_refine_core::func::branch::{AndThen, IsSomeAnd};
    use fy_refine_core::func::index::Index;

    use fy_refine_core::subset::exact::OptBranch;

    #[allow(clippy::ref_option_ref)]
    fn check_non_static_exact<'x>(items: &'x [&'x str], opt: &'x Option<&'x str>) {
        type NonEmptyHeadNonEmpty = AndThen<IsNonEmpty, Then<Index<0>, IsNonEmpty>>;
        match Subset::<NonEmptyHeadNonEmpty, [&'x str]>::try_from_ref(items) {
            Ok(s) => assert_ne!(s.as_inner()[0], ""),
            Err(err) => match err.into_branch() {
                OrBranch::First(empty) => assert_eq!(empty.as_inner(), <&[&str]>::default()),
                OrBranch::Second(head_empty) => {
                    let nested = head_empty.into_subset().promise_as_nest_first_inner();
                    assert_eq!(nested.as_base()[0], "");
                }
            },
        }
        match Subset::<IsSomeAnd<IsNonEmpty>, Option<&'x str>>::try_from_ref(opt) {
            Ok(s) => assert_ne!(s.as_some().as_inner(), &""),
            Err(err) => match err.into_branch() {
                OptBranch::None(n) => assert!(n.as_inner().is_none()),
                OptBranch::Some(empty_s) => {
                    assert_eq!(empty_s.into_subset().as_some().as_inner(), &"");
                }
            },
        }
    }

    let local = String::from("ok");
    let empty = String::new();
    let arr_ok = [local.as_str()];
    let arr_bad = [empty.as_str()];
    check_non_static_exact(&arr_ok, &Some(local.as_str()));
    check_non_static_exact(&arr_bad, &Some(empty.as_str()));
    check_non_static_exact(&[], &None);
}

#[derive(Debug)]
enum Color {
    Red(i32),
    Green,
    Blue(i32),
}
#[repr(transparent)]
#[derive(Debug)]
struct ColorView(Color);
impl IsBase for Color {}
impl IsBase for ColorView {}
// SAFETY: All variants hold immutable scalars; `Self` is an idempotent view.
unsafe impl HasView for ColorView {
    type View = Self;
    fn view(&self) -> &Self {
        self
    }
}
// SAFETY: `ColorView` is `#[repr(transparent)]`.
unsafe impl HasView for Color {
    type View = ColorView;
    fn view(&self) -> &ColorView {
        // SAFETY: `ColorView` is `#[repr(transparent)]`.
        unsafe { &*core::ptr::from_ref(self).cast::<ColorView>() }
    }
}
mod color {
    use fy_refine_core::pure::variant::{Next, Variant, Zero};

    pub(super) struct Enum;
    pub(super) struct Red;
    pub(super) struct Green;
    pub(super) struct Blue;

    impl Variant for Red {
        type Enum = Enum;
        type Index = Zero;
    }
    impl Variant for Green {
        type Enum = Enum;
        type Index = Next<Zero>;
    }
    impl Variant for Blue {
        type Enum = Enum;
        type Index = Next<Next<Zero>>;
    }
}
// SAFETY: Exhaustively covers all 3 mutually exclusive variants of `Color`.
unsafe impl fy_refine_core::pure::variant::BaseEnum for ColorView {
    type Enum = color::Enum;
    type Variants = fy_refine_core::pure::variant::VariantList<
        color::Red,
        i32,
        fy_refine_core::pure::variant::VariantList<
            color::Green,
            (),
            fy_refine_core::pure::variant::VariantList<
                color::Blue,
                i32,
                fy_refine_core::pure::variant::Nil,
            >,
        >,
    >;
}
// SAFETY: Checks discriminant only.
unsafe impl fy_refine_core::pure::variant::BaseVariantCheck<color::Red> for ColorView {
    fn is_variant_base(&self) -> bool {
        matches!(&self.0, Color::Red(_))
    }
}
// SAFETY: Checks discriminant only.
unsafe impl fy_refine_core::pure::variant::BaseVariantCheck<color::Green> for ColorView {
    fn is_variant_base(&self) -> bool {
        matches!(&self.0, Color::Green)
    }
}
// SAFETY: Checks discriminant only.
unsafe impl fy_refine_core::pure::variant::BaseVariantCheck<color::Blue> for ColorView {
    fn is_variant_base(&self) -> bool {
        matches!(&self.0, Color::Blue(_))
    }
}
// SAFETY: Extracts the immutable scalar view of `Red`.
unsafe impl<'a> fy_refine_core::pure::variant::BaseVariantExtract<color::Red, &'a ColorView>
    for ColorView
{
    type Payload = &'a i32;
    fn extract_base(input: &'a ColorView) -> Option<&'a i32> {
        match &input.0 {
            Color::Red(n) => Some(n),
            _ => None,
        }
    }
}
// SAFETY: Extracts the `Green` discriminant.
unsafe impl<'a> fy_refine_core::pure::variant::BaseVariantExtract<color::Green, &'a ColorView>
    for ColorView
{
    type Payload = ();
    fn extract_base(input: &'a ColorView) -> Option<()> {
        matches!(&input.0, Color::Green).then_some(())
    }
}
// SAFETY: Extracts the immutable scalar view of `Blue`.
unsafe impl<'a> fy_refine_core::pure::variant::BaseVariantExtract<color::Blue, &'a ColorView>
    for ColorView
{
    type Payload = &'a i32;
    fn extract_base(input: &'a ColorView) -> Option<&'a i32> {
        match &input.0 {
            Color::Blue(n) => Some(n),
            _ => None,
        }
    }
}

#[test]
fn match_multi_variant_and_wild_exact_decomposition_work() {
    use fy_refine_core::func::branch::{
        MatchExcept, MatchOnly, NotVariantOrOn, OnOnly, SkippedOrMatch,
    };
    use fy_refine_core::func::logic::{False, True};
    use fy_refine_core::func::wire::pair::UnitRight;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{Cons, Nil, On, Wild};

    use fy_refine_core::subset::exact::ArmBranch;

    type ColorRule = MatchOnly<(
        On<color::Green, Always<True>>,
        On<color::Red, Then<Proj<0>, AndFork<Gt0, IsEven>>>,
        On<color::Blue, Then<Proj<0>, OrFork<Gt0, IsEven>>>,
    )>;
    type RedGt0Sub = Then<UnitRight, OnOnly<color::Red, Then<Proj<0>, Gt0>>>;
    type RedEvenSub = Then<UnitRight, OnOnly<color::Red, Then<Proj<0>, IsEven>>>;
    type BlueLe0EvenSub = Then<UnitRight, OnOnly<color::Blue, Then<Proj<0>, AndFork<Le0, IsEven>>>>;
    type RedGt0OddSub = Then<UnitRight, OnOnly<color::Red, Then<Proj<0>, AndFork<Gt0, IsOdd>>>>;
    type DirectNotRedOr = Then<UnitRight, NotVariantOrOn<color::Red, Then<Proj<0>, Le0>>>;
    type DirectExcept =
        Then<UnitRight, MatchExcept<Cons<color::Green, Nil>, Cons<Wild<Always<True>>, Nil>>>;
    type DirectSkippedOr =
        Then<UnitRight, SkippedOrMatch<Cons<color::Green, Nil>, Cons<Wild<Always<False>>, Nil>>>;

    match Subset::<ColorRule, Color>::try_prove_val(Color::Red(8))
        .expect("Red(8) valid")
        .into_branch()
    {
        ArmBranch::Rest(after_green) => match after_green.into_branch() {
            ArmBranch::Hit(red_ok) => {
                let red_gt0: &Subset<RedGt0Sub, Color> =
                    red_ok.promise_as_drop_second().into_subset();
                let red_even: &Subset<RedEvenSub, Color> =
                    red_ok.promise_as_drop_first().into_subset();
                assert!(matches!(red_gt0.as_inner(), Color::Red(8)));
                assert!(matches!(red_even.as_inner(), Color::Red(8)));
            }
            ArmBranch::Rest(_) => panic!("expected Hit(Red)"),
        },
        ArmBranch::Hit(_) => panic!("expected Rest"),
    }

    match Subset::<ColorRule, Color>::try_prove_val(Color::Blue(-4))
        .expect("Blue(-4) even")
        .into_branch()
    {
        ArmBranch::Rest(after_green) => match after_green.into_branch() {
            ArmBranch::Rest(blue_ok) => match blue_ok.into_branch() {
                OrBranch::Second(blue_le0_even) => {
                    let s: Subset<BlueLe0EvenSub, Color> = blue_le0_even.into_subset();
                    assert!(matches!(s.as_inner(), Color::Blue(-4)));
                }
                OrBranch::First(_) => panic!("expected Second(Le0 && IsEven)"),
            },
            ArmBranch::Hit(_) => panic!("expected Rest(Blue)"),
        },
        ArmBranch::Hit(_) => panic!("expected Rest"),
    }

    match Subset::<ColorRule, Color>::try_from_val(Color::Red(7))
        .expect_err("Red(7) odd")
        .into_branch()
    {
        ArmBranch::Rest(after_green) => match after_green.into_branch() {
            ArmBranch::Hit(red_err) => match red_err.into_branch() {
                OrBranch::Second(red_gt0_odd) => {
                    let s: Subset<RedGt0OddSub, Color> = red_gt0_odd.into_subset();
                    assert!(matches!(s.as_inner(), Color::Red(7)));
                }
                OrBranch::First(_) => panic!("expected Second(Gt0 && IsOdd)"),
            },
            ArmBranch::Rest(_) => panic!("expected Hit(Red)"),
        },
        ArmBranch::Hit(_) => panic!("expected Rest"),
    }

    let err_not_red: CheckErr<DirectNotRedOr, Color, Val> =
        Subset::<RedGt0Sub, Color>::try_from_val(Color::Green).expect_err("not red");
    assert!(
        matches!(err_not_red.into_branch(), OrBranch::First(r) if matches!(r.as_inner(), Color::Green))
    );

    let err_skipped: CheckErr<DirectSkippedOr, Color, Val> =
        Subset::<DirectExcept, Color>::try_from_val(Color::Green).expect_err("skipped green");
    match err_skipped.into_branch() {
        OrBranch::First(r) => {
            // `FirstPred` collapses to the terminal leaf `IsSkippedVariant`, avoiding recursive expansion loops and not polluting outer conjunctions.
            let sub: Subset<
                Then<
                    UnitRight,
                    fy_refine_core::func::branch::IsSkippedVariant<Cons<color::Green, Nil>>,
                >,
                Color,
            > = r.into_subset();
            assert!(matches!(sub.as_inner(), Color::Green));
        }
        OrBranch::Second(_) => panic!("expected First(IsSkippedVariant)"),
    }
}

#[test]
fn skipped_or_match_and_then_and_binary_not_variant_work() {
    use fy_refine_core::func::branch::{
        AndThen, AndThenHeld, IsNone, IsVariant, NotVariant, SkippedOrMatch, UnwrapSome,
    };
    use fy_refine_core::func::cmp::Eq0;
    use fy_refine_core::func::float::IsCanonical;
    use fy_refine_core::func::logic::False;
    use fy_refine_core::func::wire::pair::UnitRight;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{Cons, Nil, Wild, option};
    use fy_refine_core::subset::float::CanonicalF32;

    type DirectSkippedOr =
        Then<UnitRight, SkippedOrMatch<Cons<color::Green, Nil>, Cons<Wild<Always<False>>, Nil>>>;
    type SkippedAndOr =
        AndFork<DirectSkippedOr, OrFork<IsVariant<color::Green>, IsVariant<color::Red>>>;
    type NonEmptyHeadGt0 = AndThen<IsNonEmpty, Then<fy_refine_core::func::index::Index<0>, Gt0>>;
    type BranchedAndThen = AndThen<OrFork<Lt0, IsEven>, Gt0>;
    type OuterAnd = AndFork<BranchedAndThen, OrFork<Lt0, Gt0>>;
    type OuterDonePred = AndFork<
        AndFork<AndFork<Ge0, IsEven>, AndThenHeld<OrFork<Lt0, IsEven>, Gt0>>,
        AndFork<Ge0, Gt0>,
    >;
    type NotNoneGt0 = AndThen<NotVariant<option::None>, Then<UnwrapSome, Gt0>>;
    type PosCanonicalF32 = AndThen<IsCanonical, Gt0>;
    type NonNegCanonicalF32 = AndThen<IsCanonical, OrFork<Gt0, Eq0>>;

    // 1. After splitting the first arm, `AndFork<SkippedOrMatch<...>, OrFork<...>>` becomes `NoBranch` and smoothly penetrates the second branch.
    match Subset::<SkippedAndOr, Color>::try_prove_val(Color::Green)
        .expect("green matches both")
        .into_branch()
    {
        OrBranch::First(step1) => match step1.into_branch() {
            OrBranch::First(done) => assert!(matches!(done.as_inner(), Color::Green)),
            OrBranch::Second(_) => panic!("expected IsVariant<Green>"),
        },
        OrBranch::Second(_) => panic!("expected SkippedOrMatch::First"),
    }

    // 2. `AndThen<P, Q>` supports `promise_{as,into}_drop_second` to losslessly extract premise `P` (including on failure branches).
    let ok = Subset::<NonEmptyHeadGt0, [i32]>::try_prove_ref(&[9_i32][..]).expect("ok");
    let premise: &Subset<IsNonEmpty, [i32]> = ok.promise_as_drop_second().into_subset();
    assert_eq!(premise.as_inner().len(), 1);

    match Subset::<NonEmptyHeadGt0, [i32]>::try_from_ref(&[-3_i32][..])
        .expect_err("head <= 0")
        .into_branch()
    {
        OrBranch::Second(ne_and_le0) => {
            // The failure branch also recovers the `IsNonEmpty` premise losslessly.
            let still_ne: &Subset<IsNonEmpty, [i32]> =
                ne_and_le0.promise_into_drop_second().into_subset();
            assert_eq!(still_ne.as_inner(), &[-3]);
        }
        OrBranch::First(_) => panic!("expected Second(IsNonEmpty && head <= 0)"),
    }

    // 3. `AndThen<OrFork<Lt0, IsEven>, Gt0>` with a branched premise does not pollute an outer `AndFork`:
    // first penetrates `OrFork` inside `AndThen`, then continues expanding the outer second `OrFork`.
    match Subset::<OuterAnd, i32>::try_prove_val(4_i32)
        .expect("4 is even and > 0")
        .into_branch()
    {
        OrBranch::Second(after_premise) => match after_premise.into_branch() {
            OrBranch::Second(done) => {
                let s: Subset<OuterDonePred, i32> = done.into_subset();
                assert_eq!(*s.as_inner(), 4);
            }
            OrBranch::First(_) => panic!("expected outer Second(Ge0 && Gt0)"),
        },
        OrBranch::First(_) => panic!("expected inner Second(Ge0 && IsEven)"),
    }

    // 4. Truly dependent conjunction `AndThen<IsCanonical, Gt0>` with a branched premise retains its nominal `HasCanonicalF32` marker after `BranchSplit`,
    // yielding an exact proof that supports `.into_subset()` and further inward expansion into `Q` (e.g., `OrFork<Gt0, Eq0>`).
    match Subset::<PosCanonicalF32, f32>::try_prove_val(3.5_f32)
        .expect("3.5 is canonical and > 0")
        .into_branch()
    {
        OrBranch::First(p1) => {
            let held: Subset<AndThenHeld<IsCanonical, Gt0>, f32> =
                p1.promise_into_drop_first().into_subset();
            let nested: Subset<Gt0, CanonicalF32> = held.promise_into_nest_first_inner();
            assert_eq!(*nested.as_base(), 3.5_f32);
        }
        OrBranch::Second(_) => panic!("3.5 != 0 -> expected First(Ne0 && Not<IsNaN>)"),
    }

    match Subset::<NonNegCanonicalF32, f32>::try_prove_val(0.0_f32)
        .expect("+0.0 is canonical and >= 0")
        .into_branch()
    {
        OrBranch::Second(p_pos_zero) => match p_pos_zero.into_branch() {
            OrBranch::Second(p_eq0) => {
                let held_eq0: Subset<AndThenHeld<IsCanonical, AndFork<Le0, Eq0>>, f32> =
                    p_eq0.promise_into_drop_first().into_subset();
                let back: Subset<AndThen<IsCanonical, AndFork<Le0, Eq0>>, f32> =
                    held_eq0.promise_into_to_and_then();
                assert_eq!(back.as_inner().to_bits(), 0.0_f32.to_bits());
            }
            OrBranch::First(_) => panic!("+0.0 is not > 0"),
        },
        OrBranch::First(_) => {
            panic!("+0.0 == 0 -> expected Second(Eq0 && IsSignBitPos && Not<IsNaN>)")
        }
    }

    // 5. Binary enum complement `NotVariant<option::None>` monotonically unlocks `UnwrapSome` and `Subset<IsNone, Option<T>>::from_none()`.
    let sub_opt = Subset::<NotNoneGt0, Option<i32>>::try_from_val(Some(7)).expect("Some(7)");
    let not_none: Subset<NotVariant<option::None>, Option<i32>> =
        sub_opt.promise_into_drop_second();
    assert_eq!(*UnwrapSome::call(&not_none), 7);
    assert!(IsVariant::<option::Some>::call(&not_none));

    let none_sub: Subset<IsNone, Option<i32>> = Subset::from_none();
    assert!(none_sub.as_inner().is_none());
}

#[test]
fn on_check_and_wild_exact_decomposition_work_with_interior_mutable_variants() {
    use core::cell::RefCell;

    use fy_refine_core::func::branch::{MatchExcept, MatchOnly, OnCheckOnly};
    use fy_refine_core::func::logic::{False, True};
    use fy_refine_core::func::wire::pair::UnitRight;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{Cons, Nil, On, OnCheck, Wild, result};

    use fy_refine_core::subset::exact::ArmBranch;

    type OkGt0OrWildFalse = MatchOnly<(On<result::Ok, Then<Proj<0>, Gt0>>, Wild<Always<False>>)>;
    type OkGt0OrErrCheckFalse = MatchOnly<(
        On<result::Ok, Then<Proj<0>, Gt0>>,
        OnCheck<result::Err, Always<False>>,
    )>;
    type ErrCheckTrue = Then<UnitRight, OnCheckOnly<result::Err, Always<True>>>;
    type WildAfterOkTrue =
        Then<UnitRight, MatchExcept<Cons<result::Ok, Nil>, Cons<Wild<Always<True>>, Nil>>>;

    match Subset::<OkGt0OrWildFalse, Result<i32, RefCell<bool>>>::try_from_val(Err(RefCell::new(
        true,
    )))
    .expect_err("err -> wild false")
    .into_branch()
    {
        ArmBranch::Rest(wild_branch) => {
            let s: Subset<WildAfterOkTrue, Result<i32, RefCell<bool>>> = wild_branch.into_subset();
            assert!(s.as_inner().is_err());
        }
        ArmBranch::Hit(_) => panic!("expected Rest(Wild)"),
    }

    // Exact proof decomposition for `OnCheck`: lands losslessly in `OnCheckOnly<result::Err, Always<True>>` without reading the `RefCell<bool>` payload.
    match Subset::<OkGt0OrErrCheckFalse, Result<i32, RefCell<bool>>>::try_from_val(Err(
        RefCell::new(false),
    ))
    .expect_err("err -> OnCheck false")
    .into_branch()
    {
        ArmBranch::Rest(err_check) => {
            let s: Subset<ErrCheckTrue, Result<i32, RefCell<bool>>> = err_check.into_subset();
            assert!(s.as_inner().is_err());
        }
        ArmBranch::Hit(_) => panic!("expected Rest(OnCheckOnly<result::Err>)"),
    }
}

#[test]
fn foo_cross_field_if_some_exact_decomposition_works() {
    use fy_refine_core::func::branch::{IfSome, OnOnly};
    use fy_refine_core::func::cmp::{EqRefPair, NeRefPair};
    use fy_refine_core::func::logic::True;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::option;
    use fy_refine_core::pure::view::OptionView;

    use fy_refine_core::subset::exact::ArmBranch;

    #[derive(Debug)]
    struct Foo {
        a: Option<u8>,
        b: u8,
    }
    #[repr(transparent)]
    #[derive(Debug)]
    struct FooView(Foo);
    impl IsBase for Foo {}
    impl IsBase for FooView {}
    // SAFETY: Immutable pure-value view.
    unsafe impl HasView for FooView {
        type View = Self;
        fn view(&self) -> &Self {
            self
        }
    }
    // SAFETY: Transparent view wrapper.
    unsafe impl HasView for Foo {
        type View = FooView;
        fn view(&self) -> &FooView {
            // SAFETY: `FooView` is `#[repr(transparent)]`.
            unsafe { &*core::ptr::from_ref(self).cast::<FooView>() }
        }
    }
    struct FooA;
    struct FooB;
    // SAFETY: Projects `OptionView` of `a`.
    unsafe impl<'a> PureFunc<&'a FooView> for FooA {
        type Output = &'a OptionView<u8>;
        fn call(v: &'a FooView) -> &'a OptionView<u8> {
            v.0.a.view()
        }
    }
    // SAFETY: Projects `b`.
    unsafe impl<'a> PureFunc<&'a FooView> for FooB {
        type Output = &'a u8;
        fn call(v: &'a FooView) -> &'a u8 {
            &v.0.b
        }
    }
    type FooRule = IfSome<FooA, EqRefPair<Id, FooB>, Always<True>>;
    type FooSomeEq = PipeLeft<FooA, OnOnly<option::Some, EqRefPair<Id, FooB>>>;
    type FooNoneOk = PipeLeft<FooA, OnOnly<option::None, Always<True>>>;
    type FooSomeNe = PipeLeft<FooA, OnOnly<option::Some, NeRefPair<Id, FooB>>>;

    match Subset::<FooRule, Foo>::try_prove_val(Foo { a: Some(5), b: 5 })
        .expect("5 == 5")
        .into_branch()
    {
        ArmBranch::Hit(eq_proof) => {
            let s: Subset<FooSomeEq, Foo> = eq_proof.into_subset();
            assert_eq!(s.as_inner().b, 5);
        }
        ArmBranch::Rest(_) => panic!("expected Hit(Some && a == b)"),
    }
    match Subset::<FooRule, Foo>::try_prove_val(Foo { a: None, b: 5 })
        .expect("None ok")
        .into_branch()
    {
        ArmBranch::Rest(none_proof) => {
            let s: Subset<FooNoneOk, Foo> = none_proof.into_subset();
            assert!(s.as_inner().a.is_none());
        }
        ArmBranch::Hit(_) => panic!("expected Rest(None)"),
    }
    match Subset::<FooRule, Foo>::try_from_val(Foo { a: Some(3), b: 5 })
        .expect_err("3 != 5")
        .into_branch()
    {
        ArmBranch::Hit(ne_err) => {
            let s: Subset<FooSomeNe, Foo> = ne_err.into_subset();
            assert_eq!(s.as_inner().a, Some(3));
        }
        ArmBranch::Rest(_) => panic!("expected Hit(Some && a != b)"),
    }
}

#[test]
fn and_first_split_penetrates_then_on_only_and_is_some_and() {
    use fy_refine_core::func::branch::{AndThen, IsSomeAnd, OnOnly};
    use fy_refine_core::func::cmp::{Ge0, Le0, Lt0};
    use fy_refine_core::func::index::Index;
    use fy_refine_core::func::len::IsNonEmpty;
    use fy_refine_core::func::wire::pair::UnitRight;
    use fy_refine_core::pure::variant::option;

    type DepNonEmptyGt0 = AndThen<IsNonEmpty, Then<Index<0>, Gt0>>;
    type PairDep = Then<Proj<0>, DepNonEmptyGt0>;
    type OnOnlyDep = Then<UnitRight, OnOnly<option::Some, Then<Proj<0>, DepNonEmptyGt0>>>;
    type OnOnlyFirst = Then<UnitRight, OnOnly<option::Some, Then<Proj<0>, IsNonEmpty>>>;
    type SomeAndDep = IsSomeAnd<DepNonEmptyGt0>;
    type PairNonZero = Then<Proj<0>, OrFork<Lt0, Gt0>>;

    // 1. Penetrate `Then<Proj<0>, AndThen<...>>` (generalized `AndFirstSplit` on `Proof` + direct downgrade on `Subset<AndThen<...>>`)
    let data = ([7_i32, 2].as_slice(), 99_u8);
    let p_pair = Subset::<PairDep, (&[i32], u8)>::try_prove_val(data).expect("ok");
    let borrowed_first: &Subset<Then<Proj<0>, IsNonEmpty>, (&[i32], u8)> =
        p_pair.promise_as_drop_second().into_subset();
    assert_eq!(borrowed_first.as_inner().0[0], 7);
    let owned_first: Subset<Then<Proj<0>, IsNonEmpty>, (&[i32], u8)> =
        p_pair.promise_into_drop_second().into_subset();
    assert_eq!(owned_first.as_inner().1, 99);

    let sub_direct: Subset<DepNonEmptyGt0, &[i32]> = Subset::try_from_val(data.0).expect("ok");
    let sub_first: Subset<IsNonEmpty, &[i32]> = sub_direct.promise_into_drop_second();
    assert_eq!(sub_first.as_inner().len(), 2);

    // 2. Penetrate `Then<UnitRight, OnOnly<option::Some, Then<Proj<0>, AndThen<...>>>>`
    let p_on = Subset::<OnOnlyDep, Option<&[i32]>>::try_prove_val(Some(&[5_i32][..])).expect("ok");
    let on_as: &Subset<OnOnlyFirst, Option<&[i32]>> = p_on.promise_as_drop_second().into_subset();
    assert!(on_as.as_inner().is_some());
    let on_into: Subset<OnOnlyFirst, Option<&[i32]>> =
        p_on.promise_into_drop_second().into_subset();
    assert_eq!(on_into.as_inner().unwrap()[0], 5);

    // 3. Penetrate `IsSomeAnd<AndThen<...>>`
    let p_some =
        Subset::<SomeAndDep, Option<&[i32]>>::try_prove_val(Some(&[8_i32, 3][..])).expect("ok");
    let some_as: &Subset<IsSomeAnd<IsNonEmpty>, Option<&[i32]>> =
        p_some.promise_as_drop_second().into_subset();
    assert_eq!(some_as.as_inner().unwrap().len(), 2);
    let some_into: Subset<IsSomeAnd<IsNonEmpty>, Option<&[i32]>> =
        p_some.promise_into_drop_second().into_subset();
    assert_eq!(some_into.as_inner().unwrap()[0], 8);

    // 4. `CheckErr` penetrates `Then<Proj<0>, OrFork<Lt0, Gt0>>` (negated to `Then<Proj<0>, AndFork<Ge0, Le0>>`)
    let err = Subset::<PairNonZero, (i32, u8)>::try_from_val((0, 1)).expect_err("0");
    let ge0_ref: &Subset<Then<Proj<0>, Ge0>, (i32, u8)> =
        err.promise_as_drop_second().into_subset();
    assert_eq!(ge0_ref.as_inner().0, 0);
    let le0_ref: &Subset<Then<Proj<0>, Le0>, (i32, u8)> = err.promise_as_drop_first().into_subset();
    assert_eq!(le0_ref.as_inner().1, 1);
    let ge0_owned: Subset<Then<Proj<0>, Ge0>, (i32, u8)> =
        err.promise_into_drop_second().into_subset();
    assert_eq!(ge0_owned.as_inner().0, 0);
}

#[test]
fn proof_and_check_err_as_branch_non_consuming_and_clone_copy() {
    use fy_refine_core::func::branch::{AndThen, MatchOnly};
    use fy_refine_core::func::cmp::Lt0;
    use fy_refine_core::func::index::Index;
    use fy_refine_core::func::int::IsEven;
    use fy_refine_core::func::len::IsNonEmpty;
    use fy_refine_core::func::logic::True;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{On, option};
    use fy_refine_core::subset::exact::{ArmBranch, OrBranch};

    type NonZero = OrFork<Lt0, Gt0>;
    type PosEven = AndFork<Gt0, IsEven>;
    type Dep = AndThen<IsNonEmpty, Then<Index<0>, Gt0>>;
    type OptRule = MatchOnly<(
        On<option::Some, Then<Proj<0>, Gt0>>,
        On<option::None, Always<True>>,
    )>;

    fn assert_clone<T: Clone>(x: &T) -> T {
        x.clone()
    }
    fn assert_copy<T: Copy>(x: T) -> T {
        x
    }

    // 1. Non-consuming repeated `Proof::as_branch` + `Copy` / `Clone` (both `Val` and `Ref` modes)
    let proof_val = Subset::<NonZero, i32>::try_prove_val(12).expect("12 > 0");
    let proof_copied = assert_copy(proof_val);
    let proof_cloned = assert_clone(&proof_val);
    match proof_val.as_branch() {
        OrBranch::Second(pos) => assert_eq!(*pos.as_inner(), 12),
        OrBranch::First(_) => panic!("expected Gt0"),
    }
    // `as_branch` does not consume `proof_val`, allowing another `as_branch` and a final `into_subset`.
    match proof_val.as_branch() {
        OrBranch::Second(pos) => assert_eq!(*pos.as_base(), 12),
        OrBranch::First(_) => panic!("expected Gt0"),
    }
    assert_eq!(proof_val.into_subset(), 12_i32);
    assert_eq!(proof_copied.into_subset(), 12_i32);
    assert_eq!(proof_cloned.into_subset(), 12_i32);

    let x = -5_i32;
    let proof_ref = Subset::<NonZero, i32>::try_prove_ref(&x).expect("-5 < 0");
    let proof_ref_copy = assert_copy(assert_clone(&proof_ref));
    match proof_ref_copy.as_branch() {
        OrBranch::First(neg) => assert_eq!(*neg.as_inner(), -5),
        OrBranch::Second(_) => panic!("expected Lt0"),
    }
    assert_eq!(*proof_ref.into_subset().as_inner(), -5);

    // 2. Non-consuming `CheckErr::as_branch` on `AndFork`, `AndThen`, and `MatchOnly` + `Copy` / `Clone`
    let err_val = Subset::<PosEven, i32>::try_from_val(7).expect_err("7 odd");
    let err_copy = assert_copy(err_val);
    let err_clone = assert_clone(&err_val);
    match err_val.as_branch() {
        OrBranch::Second(pos_odd) => assert_eq!(*pos_odd.as_inner(), 7),
        OrBranch::First(_) => panic!("expected Gt0 && Odd"),
    }
    match err_copy.into_branch() {
        OrBranch::Second(pos_odd) => assert_eq!(*pos_odd.as_inner(), 7),
        OrBranch::First(_) => panic!("expected Gt0 && Odd"),
    }
    assert_eq!(err_clone.into_inner(), 7);

    let arr = [-3_i32];
    let err_dep = Subset::<Dep, [i32]>::try_from_ref(&arr[..]).expect_err("-3 <= 0");
    let err_dep_copy = assert_copy(assert_clone(&err_dep));
    match err_dep.as_branch() {
        OrBranch::Second(step2_err) => assert_eq!(step2_err.as_inner()[0], -3),
        OrBranch::First(_) => panic!("expected step 2 fail"),
    }
    match err_dep_copy.into_branch() {
        OrBranch::Second(step2_err) => assert_eq!(step2_err.as_inner()[0], -3),
        OrBranch::First(_) => panic!("expected step 2 fail"),
    }

    let err_match = Subset::<OptRule, Option<i32>>::try_from_val(Some(-1)).expect_err("Some(-1)");
    match err_match.as_branch() {
        ArmBranch::Hit(some_le0) => assert_eq!(*some_le0.as_inner(), Some(-1)),
        ArmBranch::Rest(_) => panic!("expected Hit(Some && <= 0)"),
    }
    assert_eq!(err_match.into_inner(), Some(-1));
}

#[cfg(feature = "alloc")]
#[test]
fn proof_and_check_err_non_copy_clone_preserves_trace() {
    use fy_refine_core::func::cmp::InRangeClosedClosed;
    use fy_refine_core::func::constant::{Const, U8};
    use fy_refine_core::func::iter::AllBytes;
    use fy_refine_core::func::len::IsNonEmpty;
    use fy_refine_core::func::wire::single::ByRef;
    use fy_refine_core::subset::exact::OrBranch;

    type ByteLower = ByRef<InRangeClosedClosed<Const<U8<b'a'>>, Const<U8<b'z'>>>>;
    type ByteDigit = ByRef<InRangeClosedClosed<Const<U8<b'0'>>, Const<U8<b'9'>>>>;
    type LowerOrDigit = OrFork<AllBytes<ByteLower>, AllBytes<ByteDigit>>;
    type NonEmptyLower = AndFork<IsNonEmpty, AllBytes<ByteLower>>;

    let p_str = Subset::<LowerOrDigit, String>::try_prove_val(String::from("123")).expect("digits");
    let p_str_cloned = p_str.clone();
    match p_str.into_branch() {
        OrBranch::Second(digits) => assert_eq!(digits.as_inner(), "123"),
        OrBranch::First(_) => panic!("expected digits"),
    }
    match p_str_cloned.into_branch() {
        OrBranch::Second(digits) => assert_eq!(digits.as_inner(), "123"),
        OrBranch::First(_) => panic!("expected digits"),
    }

    let e_str =
        Subset::<NonEmptyLower, String>::try_from_val(String::from("Abc")).expect_err("uppercase");
    let e_str_cloned = e_str.clone();
    match e_str.into_branch() {
        OrBranch::Second(not_lower) => assert_eq!(not_lower.as_inner(), "Abc"),
        OrBranch::First(_) => panic!("expected non-empty but not lowercase"),
    }
    match e_str_cloned.into_branch() {
        OrBranch::Second(not_lower) => assert_eq!(not_lower.as_inner(), "Abc"),
        OrBranch::First(_) => panic!("expected non-empty but not lowercase"),
    }
}

#[test]
fn check_pred_on_view_negation_closure_and_subset_to_proof_work() {
    use fy_refine_core::func::branch::ImpliesThenHeld;
    use fy_refine_core::func::float::IsCanonical;
    use fy_refine_core::pure::view::HasView;
    use fy_refine_core::subset::exact::{CheckErr, CheckPredOnView, Proof, Val};

    // 1. A generic function needs only a single `P: CheckPredOnView<T>` bound for checked construction of `Not<P>` (duality closure).
    fn check_negated<P: CheckPredOnView<T>, T: HasView>(
        val: T,
    ) -> Result<Subset<Not<P>, T>, CheckErr<P, T, Val>> {
        Subset::<Not<P>, T>::try_from_val(val)
    }

    let neg_ok: Subset<Le0, i32> = check_negated::<Gt0, i32>(-5).expect("-5 <= 0");
    assert_eq!(*neg_ok.as_inner(), -5);
    let neg_err: CheckErr<Gt0, i32, Val> = check_negated::<Gt0, i32>(7).expect_err("7 > 0");
    assert_eq!(*neg_err.as_inner(), 7);

    // Composite duality closure: negation of `AndFork<Gt0, IsEven>` is `OrFork<Le0, IsOdd>`.
    let comp_neg_ok = check_negated::<AndFork<Gt0, IsEven>, i32>(3).expect("3 is odd");
    assert_eq!(*comp_neg_ok.as_inner(), 3);

    // `ImpliesThenHeld<IsCanonical, Gt0>` also supports full `CheckPredOnView` decision.
    assert!(Subset::<ImpliesThenHeld<IsCanonical, Gt0>, f32>::try_from_val(f32::NAN).is_ok());
    assert!(Subset::<ImpliesThenHeld<IsCanonical, Gt0>, f32>::try_from_val(1.5_f32).is_ok());
    assert!(Subset::<ImpliesThenHeld<IsCanonical, Gt0>, f32>::try_from_val(-1.5_f32).is_err());

    // 2. `Subset::as_proof` and `Subset::into_proof` (branchless single predicate + branchless conjunction `AndFork<Gt0, IsEven>`)
    let sub_pos_even: Subset<AndFork<Gt0, IsEven>, i32> =
        Subset::try_from_val(12_i32).expect("12 > 0 && even");
    let proof_ref = sub_pos_even.as_proof();
    assert_eq!(*proof_ref.as_inner(), 12);
    let first_ref = proof_ref.promise_as_drop_second();
    assert_eq!(*first_ref.as_inner(), 12);
    let proof_val: Proof<AndFork<Gt0, IsEven>, i32, Val> = sub_pos_even.into_proof();
    assert_eq!(*proof_val.promise_into_drop_first().as_inner(), 12);
}

#[test]
fn xor_and_iff_fork_exact_decide_and_splits_work() {
    // Full 4-cell truth-table coverage for `XorFork` / `IffFork` (including `as_branch` + `into_branch` + `Display`/`Error`)
    type XorP = XorFork<Gt0, IsEven>;
    type IffP = IffFork<Gt0, IsEven>;

    // (true, false): 3 -> Xor TrueFalse, Iff Err(TrueFalse)
    let p_tf = Subset::<XorP, i32>::try_prove_val(3).expect("3: gt0 && odd");
    assert!(matches!(p_tf.as_branch(), XorBranch::TrueFalse(_)));
    match p_tf.into_branch() {
        XorBranch::TrueFalse(tf) => assert_eq!(*tf.promise_into_drop_first().as_inner(), 3),
        XorBranch::FalseTrue(_) => panic!("expected TrueFalse"),
    }
    let e_iff_tf = Subset::<IffP, i32>::try_from_val(3).expect_err("3: not iff");
    assert!(matches!(e_iff_tf.as_branch(), XorBranch::TrueFalse(_)));
    assert!(e_iff_tf.pred_name().contains("XorFork"));
    assert!(e_iff_tf.source().is_none());

    // (false, true): -2 -> Xor FalseTrue, Iff Err(FalseTrue)
    let p_ft = Subset::<XorP, i32>::try_prove_val(-2).expect("-2: le0 && even");
    match p_ft.into_branch() {
        XorBranch::FalseTrue(ft) => assert_eq!(*ft.promise_into_drop_second().as_inner(), -2),
        XorBranch::TrueFalse(_) => panic!("expected FalseTrue"),
    }
    let e_iff_ft = Subset::<IffP, i32>::try_from_val(-2).expect_err("-2: not iff");
    assert!(matches!(e_iff_ft.into_branch(), XorBranch::FalseTrue(_)));

    // (true, true): 4 -> Xor Err(BothTrue), Iff BothTrue
    let e_xor_tt = Subset::<XorP, i32>::try_from_val(4).expect_err("4: both true");
    assert!(matches!(e_xor_tt.as_branch(), IffBranch::BothTrue(_)));
    assert!(matches!(e_xor_tt.into_branch(), IffBranch::BothTrue(_)));
    let p_iff_tt = Subset::<IffP, i32>::try_prove_val(4).expect("4: both true");
    assert!(matches!(p_iff_tt.as_branch(), IffBranch::BothTrue(_)));
    assert!(matches!(p_iff_tt.into_branch(), IffBranch::BothTrue(_)));

    // (false, false): -3 -> Xor Err(BothFalse), Iff BothFalse
    let e_xor_ff = Subset::<XorP, i32>::try_from_val(-3).expect_err("-3: both false");
    assert!(matches!(e_xor_ff.into_branch(), IffBranch::BothFalse(_)));
    let p_iff_ff = Subset::<IffP, i32>::try_prove_val(-3).expect("-3: both false");
    assert!(matches!(p_iff_ff.into_branch(), IffBranch::BothFalse(_)));
}

#[test]
fn pair_logic_and_with_ref_exact_decide_and_splits_work() {
    use fy_refine_core::func::logic::IffPair;
    use fy_refine_core::func::wire::pair::{WithLeftRef, WithRightRef};
    use fy_refine_core::pure::func::PureFunc;

    // OrPair / XorPair / IffPair + WithLeftRef / WithRightRef + AndPairStep(HasBranch / NoBranch)
    type PairOr = Then<SplitPairRef, OrPair<Gt0, IsEven>>;
    type PairXor = Then<SplitPairRef, XorPair<Gt0, IsEven>>;
    type PairIff = Then<SplitPairRef, IffPair<Gt0, IsEven>>;
    type PairAndHasBranch = Then<SplitPairRef, AndPair<OrFork<Gt0, IsEven>, IsEven>>;
    type PairAndNoBranch = Then<SplitPairRef, AndPair<Gt0, OrFork<Gt0, IsEven>>>;
    type LeftRefAnd = Then<SplitPairRef, WithLeftRef<AndPair<Then<Id, Gt0>, IsEven>>>;
    type RightRefAnd = Then<SplitPairRef, WithRightRef<AndPair<Gt0, Then<Id, IsEven>>>>;

    // OrPair: First(a > 0), Second(a <= 0 && b even), Err(a <= 0 && b odd)
    assert!(matches!(
        Subset::<PairOr, (i32, i32)>::try_prove_val((1, 3))
            .expect("first")
            .into_branch(),
        OrBranch::First(_)
    ));
    assert!(matches!(
        Subset::<PairOr, (i32, i32)>::try_prove_val((-1, 4))
            .expect("second")
            .into_branch(),
        OrBranch::Second(_)
    ));
    let err_pair_or = Subset::<PairOr, (i32, i32)>::try_from_val((-1, 3)).expect_err("both false");
    assert_eq!(*err_pair_or.promise_as_drop_first().as_inner(), (-1, 3));
    assert_eq!(*err_pair_or.promise_as_drop_second().as_inner(), (-1, 3));
    assert_eq!(*err_pair_or.promise_into_drop_first().as_inner(), (-1, 3));

    // All 4 cells for `XorPair` & `IffPair`
    for (pair, expect_xor) in [
        ((1, 3), true),
        ((-1, 4), true),
        ((1, 4), false),
        ((-1, 3), false),
    ] {
        assert_eq!(
            Subset::<PairXor, (i32, i32)>::try_prove_val(pair).is_ok(),
            expect_xor
        );
        assert_eq!(
            Subset::<PairIff, (i32, i32)>::try_prove_val(pair).is_ok(),
            !expect_xor
        );
        assert_eq!(PairXor::call(pair.view()), expect_xor);
        assert_eq!(PairIff::call(pair.view()), !expect_xor);
    }
    let xor_pair_proof = Subset::<PairXor, (i32, i32)>::try_prove_val((-1, 4)).expect("ft");
    assert!(matches!(
        xor_pair_proof.into_branch(),
        XorBranch::FalseTrue(_)
    ));
    let iff_pair_proof = Subset::<PairIff, (i32, i32)>::try_prove_val((-1, 3)).expect("ff");
    assert!(matches!(
        iff_pair_proof.into_branch(),
        IffBranch::BothFalse(_)
    ));

    // `AndPairStep`: `HasBranch` expands the first operand; `NoBranch` expands the second operand.
    let has_branch_proof =
        Subset::<PairAndHasBranch, (i32, i32)>::try_prove_val((-2, 4)).expect("second && even");
    match has_branch_proof.into_branch() {
        OrBranch::Second(b) => {
            assert_eq!(*b.promise_into_drop_second().as_inner(), (-2, 4));
        }
        OrBranch::First(_) => panic!("expected Second"),
    }
    let no_branch_proof =
        Subset::<PairAndNoBranch, (i32, i32)>::try_prove_val((1, -2)).expect("gt0 && second");
    match no_branch_proof.into_branch() {
        OrBranch::Second(b) => {
            assert_eq!(*b.promise_into_drop_first().as_inner(), (1, -2));
        }
        OrBranch::First(_) => panic!("expected Second"),
    }

    // `WithLeftRef` / `WithRightRef` decide + `AndSplit` / `AndFirstSplit` penetration
    let left_ref_proof = Subset::<LeftRefAnd, (i32, i32)>::try_prove_val((2, 4)).expect("lr ok");
    assert_eq!(*left_ref_proof.promise_as_drop_second().as_inner(), (2, 4));
    assert_eq!(*left_ref_proof.promise_into_drop_first().as_inner(), (2, 4));
    assert!(Subset::<LeftRefAnd, (i32, i32)>::try_from_val((-1, 4)).is_err());

    let right_ref_proof = Subset::<RightRefAnd, (i32, i32)>::try_prove_val((2, 4)).expect("rr ok");
    assert_eq!(*right_ref_proof.promise_as_drop_second().as_inner(), (2, 4));
    assert_eq!(
        *right_ref_proof.promise_into_drop_first().as_inner(),
        (2, 4)
    );
    assert!(Subset::<RightRefAnd, (i32, i32)>::try_from_val((2, 3)).is_err());
}

#[test]
fn conditional_exact_decide_and_splits_work() {
    use fy_refine_core::func::branch::{
        AndThen, AndThenHeld, IfElse, ImpliesThen, ImpliesThenHeld, RefineIf,
    };
    use fy_refine_core::pure::func::PureFunc;
    use fy_refine_core::pure::variant::IfBranch;

    // All 4 cells for `IfElse` / `RefineIf` / `ImpliesThen` / `AndThenHeld` / `ImpliesThenHeld`
    type IfP = IfElse<Gt0, IsEven, IsOdd>;
    type RefIfP = RefineIf<Gt0, IsEven, IsOdd>;
    type ImpP = ImpliesThen<Gt0, IsEven>;
    type AndHeldBr = AndThenHeld<Gt0, OrFork<IsEven, GtConst<Const<I32<10>>>>>;
    type AndHeldAnd = AndThenHeld<Gt0, AndFork<IsEven, GtConst<Const<I32<10>>>>>;
    type AndThenNoBranchP = AndThen<Gt0, OrFork<IsEven, GtConst<Const<I32<10>>>>>;
    type ImpHeldP = ImpliesThenHeld<Gt0, IsEven>;

    for (v, expect_if) in [(4, true), (3, false), (-3, true), (-4, false)] {
        assert_eq!(IfP::call(&v), expect_if);
        assert_eq!(RefIfP::call(&v), expect_if);
        match Subset::<IfP, i32>::try_prove_val(v) {
            Ok(ok) => {
                assert!(expect_if);
                assert_eq!(matches!(ok.into_branch(), IfBranch::Then(_)), v > 0);
            }
            Err(err) => {
                assert!(!expect_if);
                assert_eq!(matches!(err.into_branch(), IfBranch::Then(_)), v > 0);
            }
        }
        match Subset::<RefIfP, i32>::try_prove_val(v) {
            Ok(ok) => {
                assert!(expect_if);
                assert_eq!(matches!(ok.into_branch(), IfBranch::Then(_)), v > 0);
            }
            Err(err) => {
                assert!(!expect_if);
                assert_eq!(matches!(err.into_branch(), IfBranch::Then(_)), v > 0);
            }
        }
    }

    assert!(matches!(
        Subset::<ImpP, i32>::try_prove_val(-1)
            .expect("vacuous")
            .into_branch(),
        OrBranch::First(_)
    ));
    assert!(matches!(
        Subset::<ImpP, i32>::try_prove_val(4)
            .expect("4 > 0 => even")
            .into_branch(),
        OrBranch::Second(_)
    ));
    let imp_err = Subset::<ImpP, i32>::try_from_val(3).expect_err("3 > 0 && odd");
    assert_eq!(*imp_err.promise_into_drop_second().as_inner(), 3);

    let and_then_proof =
        Subset::<AndThenNoBranchP, i32>::try_prove_val(11).expect("11 > 0 && > 10");
    assert!(matches!(and_then_proof.into_branch(), OrBranch::Second(_)));

    let held_branch_proof = Subset::<AndHeldBr, i32>::try_prove_val(11).expect("held branch");
    assert!(matches!(
        held_branch_proof.into_branch(),
        OrBranch::Second(_)
    ));
    assert!(Subset::<AndHeldBr, i32>::try_from_val(-2).is_err());
    assert!(Subset::<AndHeldBr, i32>::try_from_val(3).is_err());

    let held_and_proof = Subset::<AndHeldAnd, i32>::try_prove_val(12).expect("held and");
    assert_eq!(*held_and_proof.promise_as_drop_second().as_inner(), 12);
    assert_eq!(*held_and_proof.promise_into_drop_first().as_inner(), 12);
    assert!(AndHeldAnd::call(&12));
    assert!(!AndHeldAnd::call(&-2));
    assert!(!AndHeldAnd::call(&3));

    assert!(ImpHeldP::call(&-1));
    assert!(ImpHeldP::call(&4));
    assert!(!ImpHeldP::call(&3));
    assert!(Subset::<ImpHeldP, i32>::try_from_val(-1).is_ok());
    assert!(Subset::<ImpHeldP, i32>::try_from_val(4).is_ok());
    assert!(Subset::<ImpHeldP, i32>::try_from_val(3).is_err());
}

#[test]
fn match_on_check_except_and_only_exact_decide_and_splits_work() {
    use core::cmp::Ordering;

    use fy_refine_core::func::branch::{
        Match, MatchExcept, NotVariantOrCheck, NotVariantOrOn, OnCheckOnly, OnOnly, SkippedOrMatch,
    };
    use fy_refine_core::func::constant::Const;
    use fy_refine_core::func::logic::{False, True};
    use fy_refine_core::func::wire::pair::Fork;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{Cons, Nil, OnCheck, Wild, ordering};
    use fy_refine_core::subset::exact::ArmBranch;

    type WithUnit<P> = Then<Fork<Id, Always<Const<()>>>, P>;
    type OrdCheckArms = WithUnit<
        Match<(
            OnCheck<ordering::Less, Always<True>>,
            OnCheck<ordering::Equal, Always<False>>,
            Wild<Always<True>>,
        )>,
    >;
    type OrdOnCheckOnly =
        WithUnit<OnCheckOnly<ordering::Less, AndFork<Always<True>, Always<True>>>>;
    type OrdNotCheck = WithUnit<NotVariantOrCheck<ordering::Less, Always<False>>>;
    type OrdOnOnlyAnd = WithUnit<OnOnly<ordering::Less, AndFork<Always<True>, Always<True>>>>;
    type OrdNotOn = WithUnit<NotVariantOrOn<ordering::Less, Always<False>>>;
    type OrdExcept = WithUnit<
        MatchExcept<
            Cons<ordering::Less, Nil>,
            (
                OnCheck<ordering::Equal, Always<True>>,
                OnCheck<ordering::Greater, Always<False>>,
            ),
        >,
    >;
    type OrdSkippedOr = WithUnit<
        SkippedOrMatch<
            Cons<ordering::Less, Nil>,
            (
                OnCheck<ordering::Equal, Always<True>>,
                OnCheck<ordering::Greater, Always<False>>,
            ),
        >,
    >;

    // Match(OnCheck + Wild): Less -> Hit, Equal -> Err(Rest(Hit)), Greater -> Rest(Rest)
    let less_proof = Subset::<OrdCheckArms, Ordering>::try_prove_val(Ordering::Less).expect("less");
    assert!(matches!(less_proof.into_branch(), ArmBranch::Hit(_)));
    let eq_err = Subset::<OrdCheckArms, Ordering>::try_from_val(Ordering::Equal).expect_err("eq");
    assert!(matches!(
        eq_err.into_branch(),
        ArmBranch::Rest(rest) if matches!(rest.into_branch(), ArmBranch::Hit(_))
    ));
    let greater_proof =
        Subset::<OrdCheckArms, Ordering>::try_prove_val(Ordering::Greater).expect("gt");
    assert!(matches!(
        greater_proof.into_branch(),
        ArmBranch::Rest(rest) if matches!(rest.into_branch(), ArmBranch::Rest(_))
    ));

    // OnCheckOnly / NotVariantOrCheck / OnOnly / NotVariantOrOn
    let on_check_ok =
        Subset::<OrdOnCheckOnly, Ordering>::try_prove_val(Ordering::Less).expect("less");
    assert_eq!(
        *on_check_ok.promise_as_drop_second().as_inner(),
        Ordering::Less
    );
    assert_eq!(
        *on_check_ok.promise_into_drop_first().as_inner(),
        Ordering::Less
    );
    let on_check_err =
        Subset::<OrdOnCheckOnly, Ordering>::try_from_val(Ordering::Equal).expect_err("not less");
    assert!(matches!(on_check_err.into_branch(), OrBranch::First(_)));

    let not_check_ok =
        Subset::<OrdNotCheck, Ordering>::try_prove_val(Ordering::Greater).expect("not less");
    assert!(matches!(not_check_ok.into_branch(), OrBranch::First(_)));
    assert!(Subset::<OrdNotCheck, Ordering>::try_from_val(Ordering::Less).is_err());

    let on_only_ok = Subset::<OrdOnOnlyAnd, Ordering>::try_prove_val(Ordering::Less).expect("less");
    assert_eq!(
        *on_only_ok.promise_as_drop_second().as_inner(),
        Ordering::Less
    );
    assert_eq!(
        *on_only_ok.promise_into_drop_first().as_inner(),
        Ordering::Less
    );
    let on_only_err =
        Subset::<OrdOnOnlyAnd, Ordering>::try_from_val(Ordering::Equal).expect_err("not less");
    assert!(matches!(on_only_err.into_branch(), OrBranch::First(_)));

    let not_on_ok = Subset::<OrdNotOn, Ordering>::try_prove_val(Ordering::Equal).expect("not less");
    assert!(matches!(not_on_ok.into_branch(), OrBranch::First(_)));
    assert!(Subset::<OrdNotOn, Ordering>::try_from_val(Ordering::Less).is_err());

    // MatchExcept / SkippedOrMatch
    assert!(Subset::<OrdExcept, Ordering>::try_from_val(Ordering::Less).is_err());
    let except_ok = Subset::<OrdExcept, Ordering>::try_prove_val(Ordering::Equal).expect("eq");
    assert!(matches!(except_ok.into_branch(), ArmBranch::Hit(_)));
    let except_err =
        Subset::<OrdExcept, Ordering>::try_from_val(Ordering::Greater).expect_err("gt");
    assert!(matches!(except_err.into_branch(), OrBranch::Second(_)));

    let skipped_first =
        Subset::<OrdSkippedOr, Ordering>::try_prove_val(Ordering::Less).expect("skipped");
    assert!(matches!(skipped_first.into_branch(), OrBranch::First(_)));
    let skipped_eq = Subset::<OrdSkippedOr, Ordering>::try_prove_val(Ordering::Equal).expect("eq");
    assert!(matches!(skipped_eq.into_branch(), OrBranch::Second(_)));
    assert!(Subset::<OrdSkippedOr, Ordering>::try_from_val(Ordering::Greater).is_err());
}

#[test]
fn opt_by_val_and_by_ref_exact_decide_and_splits_work() {
    use fy_refine_core::func::branch::{IsNoneOr, IsSomeAnd};
    use fy_refine_core::subset::exact::OptBranch;

    struct OptToVal;
    // SAFETY: Pure read-only unpacking of the view into by-value `Option<&'a i32>`.
    unsafe impl<'a> PureFunc<&'a fy_refine_core::pure::view::OptionView<i32>> for OptToVal {
        type Output = Option<&'a i32>;
        fn call(input: &'a fy_refine_core::pure::view::OptionView<i32>) -> Option<&'a i32> {
            input.as_view()
        }
    }

    type OptValSome = Then<OptToVal, IsSomeAnd<AndFork<Gt0, IsEven>>>;
    type OptValNoneOr = Then<OptToVal, IsNoneOr<Gt0>>;

    let opt_some_proof = Subset::<OptValSome, Option<i32>>::try_prove_val(Some(4)).expect("some 4");
    assert_eq!(*opt_some_proof.promise_as_drop_second().as_inner(), Some(4));
    assert_eq!(
        *opt_some_proof.promise_into_drop_first().as_inner(),
        Some(4)
    );
    assert!(matches!(
        Subset::<OptValSome, Option<i32>>::try_from_val(Some(-1))
            .expect_err("some -1")
            .into_branch(),
        OptBranch::Some(_)
    ));
    assert!(matches!(
        Subset::<OptValSome, Option<i32>>::try_from_val(None)
            .expect_err("none")
            .into_branch(),
        OptBranch::None(_)
    ));
    assert!(matches!(
        Subset::<OptValNoneOr, Option<i32>>::try_prove_val(None)
            .expect("none")
            .into_branch(),
        OptBranch::None(_)
    ));
    assert!(matches!(
        Subset::<OptValNoneOr, Option<i32>>::try_prove_val(Some(2))
            .expect("some 2")
            .into_branch(),
        OptBranch::Some(_)
    ));
    assert!(Subset::<OptValNoneOr, Option<i32>>::try_from_val(Some(-2)).is_err());

    assert!(matches!(
        Subset::<IsNoneOr<Gt0>, Option<i32>>::try_prove_val(Some(3))
            .expect("some 3")
            .into_branch(),
        OptBranch::Some(_)
    ));
    assert!(Subset::<IsNoneOr<Gt0>, Option<i32>>::try_from_val(Some(-3)).is_err());
}

#[test]
fn res_by_val_and_by_ref_exact_decide_and_splits_work() {
    use fy_refine_core::func::branch::{IsErrAnd, IsErrOr, IsOkAnd, IsOkOr};
    use fy_refine_core::subset::exact::ResBranch;

    struct ResToVal;
    // SAFETY: Pure read-only unpacking of the view into by-value `Result<&'a i32, &'a i32>`.
    unsafe impl<'a> PureFunc<&'a fy_refine_core::pure::view::ResultView<i32, i32>> for ResToVal {
        type Output = Result<&'a i32, &'a i32>;
        fn call(
            input: &'a fy_refine_core::pure::view::ResultView<i32, i32>,
        ) -> Result<&'a i32, &'a i32> {
            input.as_view()
        }
    }

    type ResValOk = Then<ResToVal, IsOkAnd<AndFork<Gt0, IsEven>>>;
    type ResValErrOr = Then<ResToVal, IsErrOr<Gt0>>;
    type ResValErr = Then<ResToVal, IsErrAnd<AndFork<Gt0, IsEven>>>;
    type ResValOkOr = Then<ResToVal, IsOkOr<Gt0>>;

    let res_ok_proof = Subset::<ResValOk, Result<i32, i32>>::try_prove_val(Ok(4)).expect("ok 4");
    assert_eq!(*res_ok_proof.promise_as_drop_second().as_inner(), Ok(4));
    assert_eq!(*res_ok_proof.promise_into_drop_first().as_inner(), Ok(4));
    assert!(matches!(
        Subset::<ResValOk, Result<i32, i32>>::try_from_val(Ok(-1))
            .expect_err("ok -1")
            .into_branch(),
        ResBranch::Ok(_)
    ));
    assert!(matches!(
        Subset::<ResValOk, Result<i32, i32>>::try_from_val(Err(1))
            .expect_err("err 1")
            .into_branch(),
        ResBranch::Err(_)
    ));
    assert!(matches!(
        Subset::<ResValErrOr, Result<i32, i32>>::try_prove_val(Err(1))
            .expect("err")
            .into_branch(),
        ResBranch::Err(_)
    ));
    assert!(matches!(
        Subset::<ResValErrOr, Result<i32, i32>>::try_prove_val(Ok(2))
            .expect("ok 2")
            .into_branch(),
        ResBranch::Ok(_)
    ));
    assert!(Subset::<ResValErrOr, Result<i32, i32>>::try_from_val(Ok(-2)).is_err());

    let res_err_proof =
        Subset::<ResValErr, Result<i32, i32>>::try_prove_val(Err(4)).expect("err 4");
    assert_eq!(*res_err_proof.promise_as_drop_second().as_inner(), Err(4));
    assert_eq!(*res_err_proof.promise_into_drop_first().as_inner(), Err(4));
    assert!(matches!(
        Subset::<ResValErr, Result<i32, i32>>::try_from_val(Err(-1))
            .expect_err("err -1")
            .into_branch(),
        ResBranch::Err(_)
    ));
    assert!(matches!(
        Subset::<ResValErr, Result<i32, i32>>::try_from_val(Ok(1))
            .expect_err("ok 1")
            .into_branch(),
        ResBranch::Ok(_)
    ));
    assert!(matches!(
        Subset::<ResValOkOr, Result<i32, i32>>::try_prove_val(Ok(1))
            .expect("ok")
            .into_branch(),
        ResBranch::Ok(_)
    ));
    assert!(matches!(
        Subset::<ResValOkOr, Result<i32, i32>>::try_prove_val(Err(2))
            .expect("err 2")
            .into_branch(),
        ResBranch::Err(_)
    ));
    assert!(Subset::<ResValOkOr, Result<i32, i32>>::try_from_val(Err(-2)).is_err());

    assert!(matches!(
        Subset::<IsErrOr<Gt0>, Result<i32, i32>>::try_prove_val(Err(0))
            .expect("err")
            .into_branch(),
        ResBranch::Err(_)
    ));
    assert!(Subset::<IsErrOr<Gt0>, Result<i32, i32>>::try_from_val(Ok(-1)).is_err());
    assert!(matches!(
        Subset::<IsOkOr<Gt0>, Result<i32, i32>>::try_prove_val(Ok(0))
            .expect("ok")
            .into_branch(),
        ResBranch::Ok(_)
    ));
    assert!(Subset::<IsOkOr<Gt0>, Result<i32, i32>>::try_from_val(Err(-1)).is_err());
}

#[test]
fn check_modes_ref_mut_and_alloc_ptr_from_and_prove_errors_work() {
    let mut x = -4_i32;
    let err_ref = Subset::<Gt0, i32>::try_from_ref(&x).expect_err("-4 <= 0");
    assert_eq!(*err_ref.as_proof().as_inner(), -4);
    assert_eq!(*err_ref.as_base(), -4);
    assert_eq!(*err_ref.into_proof().into_subset().as_inner(), -4);

    let err_mut = Subset::<Gt0, i32>::try_from_mut(&mut x).expect_err("-4 <= 0");
    *err_mut.into_inner() = 6;
    let ok_mut = Subset::<Gt0, i32>::try_from_mut(&mut x).expect("6 > 0");
    let sub_ref: &Subset<Gt0, i32> = ok_mut;
    assert_eq!(*sub_ref.as_inner(), 6);

    // Failure paths for `promise_as_try_add_inner` / `promise_as_mut_try_add_inner`
    let mut odd_pos = Subset::<Gt0, i32>::try_from_val(5).expect("5 > 0");
    let err_add_ref = odd_pos
        .promise_as_try_add_inner::<IsEven>()
        .expect_err("5 is odd");
    assert_eq!(*err_add_ref.as_base(), 5);
    let err_add_mut = odd_pos
        .promise_as_mut_try_add_inner::<IsEven>()
        .expect_err("5 is odd");
    assert_eq!(*err_add_mut.as_base(), 5);

    #[cfg(feature = "alloc")]
    {
        extern crate alloc;
        use alloc::boxed::Box;
        use alloc::rc::Rc;
        use alloc::sync::Arc;

        // Bidirectional zero-copy `From` conversions (`Rc` / `Arc`) and `try_prove_{box,rc,arc}` failure branches (verified leak-free under Miri)
        {
            let rc_sub: Rc<Subset<IsNonEmpty, str>> =
                Subset::try_from_rc(Rc::<str>::from("rc-ok")).expect("non-empty");
            let wrapped: Subset<IsNonEmpty, Rc<str>> = Subset::from(rc_sub);
            let rc_sub_back: Rc<Subset<IsNonEmpty, str>> = Rc::from(wrapped);
            assert_eq!(rc_sub_back.as_inner(), "rc-ok");
        }
        {
            let arc_sub: Arc<Subset<IsNonEmpty, str>> =
                Subset::try_from_arc(Arc::<str>::from("arc-ok")).expect("non-empty");
            let wrapped: Subset<IsNonEmpty, Arc<str>> = Subset::from(arc_sub);
            let arc_sub_back: Arc<Subset<IsNonEmpty, str>> = Arc::from(wrapped);
            assert_eq!(arc_sub_back.as_inner(), "arc-ok");
        }

        let box_fail =
            Subset::<IsNonEmpty, str>::try_prove_box(Box::<str>::from("")).expect_err("empty box");
        assert_eq!(&*box_fail.into_inner(), "");

        let rc_fail =
            Subset::<IsNonEmpty, str>::try_prove_rc(Rc::<str>::from("")).expect_err("empty rc");
        assert_eq!(&*rc_fail.into_inner(), "");

        let arc_fail =
            Subset::<IsNonEmpty, str>::try_prove_arc(Arc::<str>::from("")).expect_err("empty arc");
        assert_eq!(&*arc_fail.into_inner(), "");
    }
}

#[test]
fn single_arm_branch_and_and_penetration_for_is_ok_err_on_check_and_match_except_work() {
    use core::cmp::Ordering;

    use fy_refine_core::func::branch::{IsErrAnd, IsOkAnd, MatchExcept, OnCheckOnly};
    use fy_refine_core::func::constant::Const;
    use fy_refine_core::func::logic::{False, True};
    use fy_refine_core::func::wire::pair::Fork;
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{Cons, Nil, Wild, ordering};

    type WithUnit<P> = Then<Fork<Id, Always<Const<()>>>, P>;
    type OkBranchP = IsOkAnd<OrFork<Gt0, IsEven>>;
    type ErrBranchP = IsErrAnd<OrFork<Gt0, IsEven>>;
    type OnCheckBranchP =
        WithUnit<OnCheckOnly<ordering::Less, OrFork<Always<False>, Always<True>>>>;
    type ExceptWildBranchP = WithUnit<
        MatchExcept<
            Cons<ordering::Less, Nil>,
            Cons<Wild<OrFork<Always<False>, Always<True>>>, Nil>,
        >,
    >;
    type ExceptWildAndP = WithUnit<
        MatchExcept<
            Cons<ordering::Less, Nil>,
            Cons<Wild<AndFork<Always<True>, Always<True>>>, Nil>,
        >,
    >;

    // Sub-branch penetration through `IsOkAnd<OrFork>` / `IsErrAnd<OrFork>`
    let ok_br = Subset::<OkBranchP, Result<i32, i32>>::try_prove_val(Ok(-2)).expect("ok -2 even");
    assert!(matches!(ok_br.into_branch(), OrBranch::Second(_)));
    let err_br =
        Subset::<ErrBranchP, Result<i32, i32>>::try_prove_val(Err(-4)).expect("err -4 even");
    assert!(matches!(err_br.into_branch(), OrBranch::Second(_)));

    // Branch penetration through `OnCheckOnly<V, OrFork>`
    let on_check_br =
        Subset::<OnCheckBranchP, Ordering>::try_prove_val(Ordering::Less).expect("less");
    assert!(matches!(on_check_br.into_branch(), OrBranch::Second(_)));

    // Branch penetration and conjunction splitting through `MatchExcept<Cons<...>, Cons<Wild<OrFork/AndFork>, Nil>>`
    let ew_br =
        Subset::<ExceptWildBranchP, Ordering>::try_prove_val(Ordering::Greater).expect("greater");
    assert!(matches!(ew_br.into_branch(), OrBranch::Second(_)));

    let ew_and = Subset::<ExceptWildAndP, Ordering>::try_prove_val(Ordering::Equal).expect("equal");
    assert_eq!(*ew_and.promise_as_drop_second().as_inner(), Ordering::Equal);
    assert_eq!(
        *ew_and.promise_into_drop_first().as_inner(),
        Ordering::Equal
    );
}

#[test]
fn mut_ref_proof_err_pair_iff_and_match_failure_paths_work() {
    use core::cmp::Ordering;

    use fy_refine_core::func::branch::{AndThen, MatchOnly};
    use fy_refine_core::func::logic::{False, IffPair, OrPair, True};
    use fy_refine_core::func::wire::single::Always;
    use fy_refine_core::pure::variant::{On, OnCheck, ordering};
    use fy_refine_core::subset::exact::{ArmBranch, IffBranch, Ref, XorBranch};

    type PairOr = Then<SplitPairRef, OrPair<Gt0, IsNonEmpty>>;
    type PairIff = Then<SplitPairRef, IffPair<Gt0, IsNonEmpty>>;
    type OrPremThenEven = AndThen<OrFork<Gt0, IsEven>, IsEven>;
    type OrdMatch = MatchOnly<(
        On<ordering::Less, Always<False>>,
        OnCheck<ordering::Equal, Always<False>>,
        On<ordering::Greater, Always<True>>,
    )>;

    // 1. Conjunction splitting, branch splitting, and premise subset recovery for `Mut`-mode `Proof` / `CheckErr`
    let mut x = 8_i32;
    let p_mut = Subset::<AndFork<Gt0, IsEven>, i32>::try_prove_mut(&mut x).expect("8 > 0 && even");
    assert_eq!(*p_mut.promise_as_drop_first().as_inner(), 8);
    assert_eq!(*p_mut.promise_as_drop_second().as_inner(), 8);
    let gt0_mut: &mut Subset<Gt0, i32> = p_mut.promise_into_drop_second().into_subset();
    assert_eq!(*gt0_mut.as_inner(), 8);

    let mut odd_pos = 7_i32;
    let err_mut = Subset::<OrPremThenEven, i32>::try_from_mut(&mut odd_pos).expect_err("7 odd");
    match err_mut.into_branch() {
        OrBranch::Second(and_then_mut) => match and_then_mut.into_branch() {
            OrBranch::First(branch_mut) => {
                let held_mut = branch_mut.promise_into_drop_first();
                assert_eq!(*held_mut.promise_as_premise_subset().as_inner(), 7);
                let prem_mut: &mut Subset<OrFork<Gt0, IsEven>, i32> =
                    held_mut.promise_into_premise_subset();
                assert_eq!(*prem_mut.as_inner(), 7);
            }
            OrBranch::Second(_) => panic!("expected first premise branch"),
        },
        OrBranch::First(_) => panic!("expected step 2 failure"),
    }

    // 2. `Copy`/`Clone` for `Ref`-mode `Proof` / `CheckErr` and all branches of `OrPair` / `IffPair`
    let pair_fail = (-1_i32, "");
    let or_err: CheckErr<_, _, Ref<'_>> =
        Subset::<PairOr, (i32, &str)>::try_from_ref(&pair_fail).expect_err("both false");
    let or_err_copy = or_err;
    assert_eq!(or_err_copy.as_inner().0, -1);

    let pair_or_second = (-1_i32, "ok");
    let or_ok = Subset::<PairOr, (i32, &str)>::try_prove_ref(&pair_or_second).expect("second ok");
    assert!(matches!(or_ok.into_branch(), OrBranch::Second(_)));

    let iff_both_false = (-2_i32, "");
    let iff_ok =
        Subset::<PairIff, (i32, &str)>::try_prove_ref(&iff_both_false).expect("both false");
    assert!(matches!(iff_ok.into_branch(), IffBranch::BothFalse(_)));

    let iff_tf = (3_i32, "");
    let iff_err_tf = Subset::<PairIff, (i32, &str)>::try_from_ref(&iff_tf).expect_err("tf");
    assert!(matches!(iff_err_tf.into_branch(), XorBranch::TrueFalse(_)));

    let iff_ft = (-3_i32, "hi");
    let iff_err_ft = Subset::<PairIff, (i32, &str)>::try_from_ref(&iff_ft).expect_err("ft");
    assert!(matches!(iff_err_ft.into_branch(), XorBranch::FalseTrue(_)));

    // 3. Arm-by-arm lossless failure decomposition for multi-arm `Match` (with both `On` and `OnCheck`)
    let m_less = Subset::<OrdMatch, Ordering>::try_from_val(Ordering::Less).expect_err("less err");
    assert!(matches!(m_less.into_branch(), ArmBranch::Hit(_)));

    let m_eq = Subset::<OrdMatch, Ordering>::try_from_val(Ordering::Equal).expect_err("eq err");
    match m_eq.into_branch() {
        ArmBranch::Rest(rest) => assert!(matches!(rest.into_branch(), ArmBranch::Hit(_))),
        ArmBranch::Hit(_) => panic!("expected Equal arm"),
    }

    let m_gt = Subset::<OrdMatch, Ordering>::try_prove_val(Ordering::Greater).expect("gt ok");
    match m_gt.into_branch() {
        ArmBranch::Rest(rest) => assert!(matches!(rest.into_branch(), ArmBranch::Rest(_))),
        ArmBranch::Hit(_) => panic!("expected Greater arm"),
    }
}

mod evidential_fixtures {
    use fy_refine_core::pure::func::PureFunc;
    use fy_refine_core::pure::pred::HasNot;
    use fy_refine_core::pure::ty::PureDrop;
    use fy_refine_core::pure::view::SliceView;
    use fy_refine_core::subset::exact::{DecideLeaf, EvidenceLeaf, LeafPred, flip_evidence};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct DecodeError {
        pub(super) valid_up_to: usize,
        pub(super) error_len: Option<usize>,
    }
    // SAFETY: `DecodeError` is a `Copy` value type with no custom `Drop`.
    unsafe impl PureDrop for DecodeError {}

    pub(super) struct IsUtf8;
    pub(super) struct InvalidUtf8;
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for IsUtf8 {
        type Not = InvalidUtf8;
    }
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for InvalidUtf8 {
        type Not = IsUtf8;
    }
    impl LeafPred for IsUtf8 {
        type Mode = EvidenceLeaf<()>;
    }
    impl LeafPred for InvalidUtf8 {
        type Mode = EvidenceLeaf<DecodeError>;
    }
    // SAFETY: Delegates directly to `core::str::from_utf8` SIMD/SWAR fast path; pure deterministic read-only scan.
    unsafe impl<'a> DecideLeaf<&'a SliceView<u8>> for IsUtf8 {
        fn decide_leaf(input: &'a SliceView<u8>) -> Result<(), DecodeError> {
            match core::str::from_utf8(input.as_slice()) {
                Ok(_) => Ok(()),
                Err(err) => Err(DecodeError {
                    valid_up_to: err.valid_up_to(),
                    error_len: err.error_len(),
                }),
            }
        }
    }
    // SAFETY: Strict dual flip of `IsUtf8::decide_leaf`.
    unsafe impl<'a> DecideLeaf<&'a SliceView<u8>> for InvalidUtf8 {
        fn decide_leaf(input: &'a SliceView<u8>) -> Result<DecodeError, ()> {
            flip_evidence(IsUtf8::decide_leaf(input))
        }
    }
    // SAFETY: Derived from `decide_leaf`.
    unsafe impl<'a> PureFunc<&'a SliceView<u8>> for IsUtf8 {
        type Output = bool;
        fn call(input: &'a SliceView<u8>) -> bool {
            Self::decide_leaf(input).is_ok()
        }
    }
    // SAFETY: Derived from `InvalidUtf8::decide_leaf`, strictly complementary to `IsUtf8`.
    unsafe impl<'a> PureFunc<&'a SliceView<u8>> for InvalidUtf8 {
        type Output = bool;
        fn call(input: &'a SliceView<u8>) -> bool {
            Self::decide_leaf(input).is_ok()
        }
    }

    // Two-sided evidence types implementing only `PureDrop` (neither `Copy` nor `Clone`)
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct NonCloneOk(pub(super) u8);
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct NonCloneErr(pub(super) u32);
    // SAFETY: No custom `Drop`.
    unsafe impl PureDrop for NonCloneOk {}
    // SAFETY: No custom `Drop`.
    unsafe impl PureDrop for NonCloneErr {}

    pub(super) struct CheckMagic;
    pub(super) struct BadMagic;
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for CheckMagic {
        type Not = BadMagic;
    }
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for BadMagic {
        type Not = CheckMagic;
    }
    impl LeafPred for CheckMagic {
        type Mode = EvidenceLeaf<NonCloneOk>;
    }
    impl LeafPred for BadMagic {
        type Mode = EvidenceLeaf<NonCloneErr>;
    }
    // SAFETY: Pure scalar comparison.
    unsafe impl<'a> DecideLeaf<&'a i32> for CheckMagic {
        fn decide_leaf(x: &'a i32) -> Result<NonCloneOk, NonCloneErr> {
            if *x == 42 {
                Ok(NonCloneOk(42))
            } else {
                Err(NonCloneErr(x.unsigned_abs()))
            }
        }
    }
    // SAFETY: Strict dual flip.
    unsafe impl<'a> DecideLeaf<&'a i32> for BadMagic {
        fn decide_leaf(x: &'a i32) -> Result<NonCloneErr, NonCloneOk> {
            flip_evidence(CheckMagic::decide_leaf(x))
        }
    }
    // SAFETY: Consistent with `decide_leaf`.
    unsafe impl<'a> PureFunc<&'a i32> for CheckMagic {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }
    // SAFETY: Consistent complementary dual.
    unsafe impl<'a> PureFunc<&'a i32> for BadMagic {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }

    // Evidence type implementing plain `Clone + PureDrop` (without `PureClone`)
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct PlainCloneErr(pub(super) u32);
    // SAFETY: No custom `Drop`.
    unsafe impl PureDrop for PlainCloneErr {}

    pub(super) struct CheckPlain;
    pub(super) struct BadPlain;
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for CheckPlain {
        type Not = BadPlain;
    }
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for BadPlain {
        type Not = CheckPlain;
    }
    impl LeafPred for CheckPlain {
        type Mode = EvidenceLeaf<()>;
    }
    impl LeafPred for BadPlain {
        type Mode = EvidenceLeaf<PlainCloneErr>;
    }
    // SAFETY: Pure scalar comparison.
    unsafe impl<'a> DecideLeaf<&'a i32> for CheckPlain {
        fn decide_leaf(x: &'a i32) -> Result<(), PlainCloneErr> {
            if *x == 7 {
                Ok(())
            } else {
                Err(PlainCloneErr(x.unsigned_abs()))
            }
        }
    }
    // SAFETY: Strict dual flip.
    unsafe impl<'a> DecideLeaf<&'a i32> for BadPlain {
        fn decide_leaf(x: &'a i32) -> Result<PlainCloneErr, ()> {
            flip_evidence(CheckPlain::decide_leaf(x))
        }
    }
    // SAFETY: Consistent with `decide_leaf`.
    unsafe impl<'a> PureFunc<&'a i32> for CheckPlain {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }
    // SAFETY: Consistent complementary dual.
    unsafe impl<'a> PureFunc<&'a i32> for BadPlain {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }

    // Two more non-`Clone` two-sided evidence pairs to verify 3-way `AndFork` / `OrFork` aggregation and zero-clone extraction
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct NonClonePos(pub(super) i32);
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct NonCloneNonPos(pub(super) i32);
    // SAFETY: No custom `Drop`.
    unsafe impl PureDrop for NonClonePos {}
    // SAFETY: No custom `Drop`.
    unsafe impl PureDrop for NonCloneNonPos {}

    pub(super) struct CheckPosEv;
    pub(super) struct BadPosEv;
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for CheckPosEv {
        type Not = BadPosEv;
    }
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for BadPosEv {
        type Not = CheckPosEv;
    }
    impl LeafPred for CheckPosEv {
        type Mode = EvidenceLeaf<NonClonePos>;
    }
    impl LeafPred for BadPosEv {
        type Mode = EvidenceLeaf<NonCloneNonPos>;
    }
    // SAFETY: Pure scalar comparison.
    unsafe impl<'a> DecideLeaf<&'a i32> for CheckPosEv {
        fn decide_leaf(x: &'a i32) -> Result<NonClonePos, NonCloneNonPos> {
            if *x > 0 {
                Ok(NonClonePos(*x))
            } else {
                Err(NonCloneNonPos(*x))
            }
        }
    }
    // SAFETY: Strict dual flip.
    unsafe impl<'a> DecideLeaf<&'a i32> for BadPosEv {
        fn decide_leaf(x: &'a i32) -> Result<NonCloneNonPos, NonClonePos> {
            flip_evidence(CheckPosEv::decide_leaf(x))
        }
    }
    // SAFETY: Consistent with `decide_leaf`.
    unsafe impl<'a> PureFunc<&'a i32> for CheckPosEv {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }
    // SAFETY: Consistent complementary dual.
    unsafe impl<'a> PureFunc<&'a i32> for BadPosEv {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct NonCloneHalf(pub(super) i32);
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct NonCloneOdd(pub(super) i32);
    // SAFETY: No custom `Drop`.
    unsafe impl PureDrop for NonCloneHalf {}
    // SAFETY: No custom `Drop`.
    unsafe impl PureDrop for NonCloneOdd {}

    pub(super) struct CheckEvenEv;
    pub(super) struct BadEvenEv;
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for CheckEvenEv {
        type Not = BadEvenEv;
    }
    // SAFETY: Strictly involutive complements.
    unsafe impl HasNot for BadEvenEv {
        type Not = CheckEvenEv;
    }
    impl LeafPred for CheckEvenEv {
        type Mode = EvidenceLeaf<NonCloneHalf>;
    }
    impl LeafPred for BadEvenEv {
        type Mode = EvidenceLeaf<NonCloneOdd>;
    }
    // SAFETY: Pure integer parity check.
    unsafe impl<'a> DecideLeaf<&'a i32> for CheckEvenEv {
        fn decide_leaf(x: &'a i32) -> Result<NonCloneHalf, NonCloneOdd> {
            if *x % 2 == 0 {
                Ok(NonCloneHalf(*x / 2))
            } else {
                Err(NonCloneOdd(*x))
            }
        }
    }
    // SAFETY: Strict dual flip.
    unsafe impl<'a> DecideLeaf<&'a i32> for BadEvenEv {
        fn decide_leaf(x: &'a i32) -> Result<NonCloneOdd, NonCloneHalf> {
            flip_evidence(CheckEvenEv::decide_leaf(x))
        }
    }
    // SAFETY: Consistent with `decide_leaf`.
    unsafe impl<'a> PureFunc<&'a i32> for CheckEvenEv {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }
    // SAFETY: Consistent complementary dual.
    unsafe impl<'a> PureFunc<&'a i32> for BadEvenEv {
        type Output = bool;
        fn call(x: &'a i32) -> bool {
            Self::decide_leaf(x).is_ok()
        }
    }
}

#[test]
fn evidential_utf8_leaf_and_composites_preserve_decode_error_without_clone() {
    use evidential_fixtures::{DecodeError, InvalidUtf8, IsUtf8};
    use fy_refine_core::func::iter::AllElems;
    use fy_refine_core::pure::view::HasView;
    use fy_refine_core::subset::exact::EvidenceTrace;

    type NonEmptyUtf8 = AndFork<IsNonEmpty, IsUtf8>;

    // 1. Valid UTF-8: `Subset<IsUtf8, [u8]>` has zero-overhead transparent layout, and `EvidenceTrace<()>` satisfies `UnitTrace`
    let ok_utf8: &Subset<IsUtf8, [u8]> = Subset::try_from_ref("你好".as_bytes()).expect("utf8");
    assert_eq!(ok_utf8.as_inner().len(), 6);
    assert_eq!(ok_utf8.as_proof().as_evidence(), &());
    assert_eq!(b"rust".view().as_array(), b"rust");
    assert_eq!(b"rust".view().as_slice(), b"rust");

    // 2. Truncated tail (`error_len = None`) and hard error (`error_len = Some(1)`) both propagate precisely while keeping the slice
    let truncated: &[u8] = b"abc\xE4\xB8";
    let err_trunc = Subset::<IsUtf8, [u8]>::try_from_ref(truncated).expect_err("truncated");
    assert_eq!(
        *err_trunc.as_evidence(),
        DecodeError {
            valid_up_to: 3,
            error_len: None,
        }
    );
    assert_eq!(
        &err_trunc.as_inner()[..err_trunc.as_evidence().valid_up_to],
        b"abc"
    );
    assert_eq!(err_trunc.as_trace().as_evidence().valid_up_to, 3);

    let hard_bad: &[u8] = b"xy\xFFz";
    let err_hard = Subset::<IsUtf8, [u8]>::try_from_ref(hard_bad).expect_err("hard error");
    let (raw_slice, dec_err) = err_hard.into_inner_and_evidence();
    assert_eq!(raw_slice, hard_bad);
    assert_eq!(
        dec_err,
        DecodeError {
            valid_up_to: 2,
            error_len: Some(1),
        }
    );

    // 3. Dual predicate `InvalidUtf8` yields `DecodeError` on success and `()` on failure
    let inv_proof = Subset::<InvalidUtf8, [u8]>::try_prove_ref(hard_bad).expect("invalid utf8");
    assert_eq!(inv_proof.into_evidence().valid_up_to, 2);
    let inv_err = Subset::<InvalidUtf8, [u8]>::try_from_ref(b"ok".as_slice()).expect_err("valid");
    assert_eq!(inv_err.into_evidence(), ());

    // 4. Composing with `AndFork`: each branch carries its own exact evidence type
    let empty_err = Subset::<NonEmptyUtf8, [u8]>::try_from_ref(b"".as_slice()).expect_err("empty");
    assert!(matches!(empty_err.into_branch(), OrBranch::First(_)));

    let bad_non_empty = Subset::<NonEmptyUtf8, [u8]>::try_from_ref(hard_bad).expect_err("bad utf8");
    match bad_non_empty.as_branch() {
        OrBranch::Second(step2) => {
            assert_eq!(step2.promise_as_drop_first().as_evidence().valid_up_to, 2);
        }
        OrBranch::First(_) => panic!("expected step 2 utf8 error"),
    }
    match bad_non_empty.into_branch() {
        OrBranch::Second(step2) => {
            assert_eq!(
                step2.promise_into_drop_first().into_evidence(),
                DecodeError {
                    valid_up_to: 2,
                    error_len: Some(1),
                }
            );
        }
        OrBranch::First(_) => panic!("expected step 2 utf8 error"),
    }

    // 5. Composing with universal quantifier `AllElems<IsUtf8>`: pinpoints failing chunk index + exact `DecodeError`
    let chunks: &[&[u8]] = &[b"ok", b"good", b"ab\xFFc"];
    let list_err = Subset::<AllElems<IsUtf8>, [&[u8]]>::try_from_ref(chunks).expect_err("idx 2");
    assert_eq!(list_err.witness_index(), 2);
    let (orig_chunks, witness) = list_err.into_inner_and_witness();
    assert_eq!(orig_chunks.len(), 3);
    let (idx, ev_trace): (usize, EvidenceTrace<DecodeError>) = witness.into_parts();
    assert_eq!(idx, 2);
    assert_eq!(
        ev_trace.into_evidence(),
        DecodeError {
            valid_up_to: 2,
            error_len: Some(1),
        }
    );
}

#[test]
fn non_clone_and_plain_clone_evidence_satisfy_minimal_bounds() {
    use evidential_fixtures::{CheckMagic, CheckPlain, NonCloneErr, NonCloneOk, PlainCloneErr};

    type MagicRule = AndFork<Gt0, CheckMagic>;
    type PlainRule = AndFork<Gt0, CheckPlain>;

    // Non-`Clone` evidence works across `try_prove_val`, `into_branch`, `promise_into_drop_*`, `as_evidence`, and `into_evidence`
    let ok = Subset::<MagicRule, i32>::try_prove_val(42).expect("42");
    let step2 = ok.promise_into_drop_first();
    assert_eq!(step2.as_evidence(), &NonCloneOk(42));
    assert_eq!(step2.into_inner_and_evidence(), (42, NonCloneOk(42)));

    let err = Subset::<MagicRule, i32>::try_from_val(9).expect_err("not 42");
    match err.into_branch() {
        OrBranch::Second(gt0_and_bad) => {
            let bad = gt0_and_bad.promise_into_drop_first();
            assert_eq!(bad.as_evidence(), &NonCloneErr(9));
            assert_eq!(bad.into_evidence(), NonCloneErr(9));
        }
        OrBranch::First(_) => panic!("expected step 2 failure"),
    }

    // Plain `Clone + PureDrop` (without `PureClone`) suffices for `as_branch`, `promise_as_drop_*`, and `CheckErr::clone`
    let plain_err = Subset::<PlainRule, i32>::try_from_val(5).expect_err("5 != 7");
    let plain_err_cloned = plain_err.clone();
    match plain_err.as_branch() {
        OrBranch::Second(step2) => {
            assert_eq!(
                step2.promise_as_drop_first().as_evidence(),
                &PlainCloneErr(5)
            );
        }
        OrBranch::First(_) => panic!("expected step 2 failure"),
    }
    assert_eq!(plain_err_cloned.into_inner(), 5);
}

#[test]
fn quantifier_iter_all_and_iter_any_produce_exact_elem_witness_and_nested_traces() {
    use fy_refine_core::func::cmp::{EqByte, InRangeClosedClosed};
    use fy_refine_core::func::constant::{Const, U8};
    use fy_refine_core::func::iter::{AllBytes, AllElems, AnyByte, AnyElem};
    use fy_refine_core::func::wire::single::ByRef;

    type AsciiRange = ByRef<InRangeClosedClosed<Const<U8<0>>, Const<U8<127>>>>;
    type PosEven = AndFork<Gt0, IsEven>;

    // 1. `AllBytes` failure pinpoints the offending byte index + inner range bound violation
    let byte_err = Subset::<AllBytes<AsciiRange>, [u8]>::try_from_ref(b"abc\xFFdef".as_slice())
        .expect_err("0xFF > 127");
    assert_eq!(byte_err.witness_index(), 3);
    assert_eq!(byte_err.as_witness().index(), 3);
    let (_, w) = byte_err.into_inner_and_witness();
    assert!(matches!(w.into_trace().into_branch(), OrBranch::Second(_)));

    // 2. `AnyByte` success returns the first matching byte index in a single pass (empty string preserves vacuous `UnitTrace`)
    let hyphen_ok =
        Subset::<AnyByte<EqByte<b'-'>>, str>::try_prove_ref("zh-Hans-CN").expect("has hyphen");
    assert_eq!(hyphen_ok.witness_index(), 2);
    assert_eq!(hyphen_ok.as_witness().index(), 2);
    assert_eq!(hyphen_ok.into_witness().index(), 2);

    let no_hyphen_err =
        Subset::<AnyByte<EqByte<b'-'>>, str>::try_from_ref("plain").expect_err("no hyphen");
    assert_eq!(no_hyphen_err.as_inner(), "plain");

    // 3. `AllElems<AndFork<Gt0, IsEven>>` failure distinguishes element index and inner failed conjunct
    let odd_err =
        Subset::<AllElems<PosEven>, [i32]>::try_from_ref(&[2, 4, 7, 8][..]).expect_err("7 is odd");
    assert_eq!(odd_err.witness_index(), 2);
    match odd_err.into_witness().into_trace().into_branch() {
        OrBranch::Second(gt0_and_odd) => {
            let (t_gt0, t_odd) = gt0_and_odd.as_parts();
            assert_eq!(t_gt0, t_odd);
            let _ = gt0_and_odd.into_parts();
        }
        OrBranch::First(_) => panic!("7 > 0, expected step 2 odd failure"),
    }

    let neg_err =
        Subset::<AllElems<PosEven>, [i32]>::try_from_ref(&[2, -4, 6][..]).expect_err("-4 <= 0");
    assert_eq!(neg_err.witness_index(), 1);
    assert!(matches!(
        neg_err.as_witness().trace().as_branch(),
        OrBranch::First(_)
    ));

    // 4. Vacuous truth on empty slice: `AllElems<PosEven>` succeeds with `UnitTrace`, upgrading to `Proof` at zero cost
    let empty_ok: &Subset<AllElems<PosEven>, [i32]> =
        Subset::try_from_ref(&[][..]).expect("vacuous truth");
    assert_eq!(empty_ok.as_proof().as_inner(), []);

    // 5. Nested 2D quantifier `AllElems<AllElems<Gt0>>` pinpoints both row and column on failure
    let matrix: &[&[i32]] = &[&[1, 2], &[3, -5, 4]];
    let mat_err =
        Subset::<AllElems<AllElems<Gt0>>, [&[i32]]>::try_from_ref(matrix).expect_err("-5");
    let (row, inner_witness) = mat_err.into_witness().into_parts();
    assert_eq!(row, 1);
    assert_eq!(inner_witness.index(), 1);

    // 6. `AnyElem` with composite predicate returns hit index and exact element-level positive branch
    let any_ok = Subset::<AnyElem<OrFork<Lt0, IsEven>>, [i32]>::try_prove_ref(&[1, 3, 6, 7][..])
        .expect("6 is even");
    let (idx, trace) = any_ok.into_witness().into_parts();
    assert_eq!(idx, 2);
    assert!(matches!(trace.into_branch(), OrBranch::Second(_)));
}

#[test]
fn into_subset_and_trace_evidence_witness_work_without_clone() {
    use evidential_fixtures::{
        BadEvenEv, BadMagic, BadPosEv, CheckEvenEv, CheckMagic, CheckPosEv, DecodeError,
        InvalidUtf8, IsUtf8, NonCloneErr, NonCloneHalf, NonCloneNonPos, NonCloneOdd, NonCloneOk,
        NonClonePos,
    };
    use fy_refine_core::func::cmp::EqByte;
    use fy_refine_core::func::iter::{AllElems, AnyByte, AnyElem};

    type ThreeWayEv = AndFork<CheckPosEv, AndFork<CheckEvenEv, CheckMagic>>;
    type ThreeWayOrEv = OrFork<CheckPosEv, OrFork<CheckEvenEv, CheckMagic>>;
    type ThreeWayBadAnd = AndFork<BadPosEv, AndFork<BadEvenEv, BadMagic>>;

    // 1. 3-way `AndFork` carrying 3 non-`Clone` positive evidences: `into_subset_and_trace` extracts `Subset` + all 3 without cloning
    let proof_3 = Subset::<ThreeWayEv, i32>::try_prove_val(42).expect("42 satisfies all 3");
    let (sub_3, trace_3): (Subset<ThreeWayEv, i32>, _) = proof_3.into_subset_and_trace();
    assert_eq!(*sub_3.as_inner(), 42);
    let (t_pos, t_rest) = trace_3.into_parts();
    let (t_even, t_magic) = t_rest.into_parts();
    assert_eq!(
        (
            t_pos.into_evidence(),
            t_even.into_evidence(),
            t_magic.into_evidence()
        ),
        (NonClonePos(42), NonCloneHalf(21), NonCloneOk(42))
    );

    // 2. `Proof::into_inner_and_trace` (`Ref` mode) and `CheckErr::into_subset_and_trace` / `into_inner_and_trace` (3-way `OrFork` failure aggregating 3 non-`Clone` evidences)
    let mut x = 42_i32;
    let proof_ref = Subset::<ThreeWayEv, i32>::try_prove_ref(&x).expect("42 ref");
    let (raw_ref, tr_ref) = proof_ref.into_inner_and_trace();
    assert_eq!(*raw_ref, 42);
    assert_eq!(tr_ref.into_parts().0.into_evidence(), NonClonePos(42));

    let err_3 = Subset::<ThreeWayOrEv, i32>::try_from_val(-5).expect_err("-5 fails all 3");
    let (err_sub_3, err_tr_3): (Subset<ThreeWayBadAnd, i32>, _) = err_3.into_subset_and_trace();
    assert_eq!(*err_sub_3.as_inner(), -5);
    let (err_pos, err_rest) = err_tr_3.into_parts();
    let (err_even, err_magic) = err_rest.into_parts();
    assert_eq!(
        (
            err_pos.into_evidence(),
            err_even.into_evidence(),
            err_magic.into_evidence()
        ),
        (NonCloneNonPos(-5), NonCloneOdd(-5), NonCloneErr(5))
    );

    let err_3_ref = Subset::<ThreeWayOrEv, i32>::try_from_ref(&-3).expect_err("-3 fails all 3");
    let (err_raw_ref, err_tr_ref) = err_3_ref.into_inner_and_trace();
    assert_eq!(*err_raw_ref, -3);
    assert_eq!(
        err_tr_ref.into_parts().0.into_evidence(),
        NonCloneNonPos(-3)
    );

    // 3. Single-leaf `into_subset_and_evidence`: `Proof` (`Val` / `Mut`) and `CheckErr` (`Val` / `Ref`)
    let (magic_sub, magic_ok): (Subset<CheckMagic, i32>, NonCloneOk) =
        Subset::<CheckMagic, i32>::try_prove_val(42)
            .expect("42")
            .into_subset_and_evidence();
    assert_eq!((*magic_sub.as_inner(), magic_ok), (42, NonCloneOk(42)));

    let (magic_mut_sub, magic_mut_ok): (&mut Subset<CheckMagic, i32>, NonCloneOk) =
        Subset::<CheckMagic, i32>::try_prove_mut(&mut x)
            .expect("42 mut")
            .into_subset_and_evidence();
    assert_eq!(
        (*magic_mut_sub.as_inner(), magic_mut_ok),
        (42, NonCloneOk(42))
    );

    let (bad_sub, bad_ev): (Subset<BadMagic, i32>, NonCloneErr) =
        Subset::<CheckMagic, i32>::try_from_val(9)
            .expect_err("9 != 42")
            .into_subset_and_evidence();
    assert_eq!((*bad_sub.as_inner(), bad_ev), (9, NonCloneErr(9)));

    let bad_bytes: &[u8] = b"xy\xFFz";
    let (inv_utf8_sub, dec_err): (&Subset<InvalidUtf8, [u8]>, DecodeError) =
        Subset::<IsUtf8, [u8]>::try_from_ref(bad_bytes)
            .expect_err("bad utf8")
            .into_subset_and_evidence();
    assert_eq!(inv_utf8_sub.as_inner(), bad_bytes);
    assert_eq!(
        dec_err,
        DecodeError {
            valid_up_to: 2,
            error_len: Some(1),
        }
    );

    // 4. Quantifier `into_subset_and_witness`: `Proof` (`AnyByte`) and `CheckErr` (`AllElems<IsUtf8>`)
    let (hyphen_sub, hyphen_w): (&Subset<AnyByte<EqByte<b'-'>>, str>, _) =
        Subset::<AnyByte<EqByte<b'-'>>, str>::try_prove_ref("zh-Hans")
            .expect("has hyphen")
            .into_subset_and_witness();
    assert_eq!(hyphen_sub.as_inner(), "zh-Hans");
    assert_eq!(hyphen_w.index(), 2);

    let chunks: &[&[u8]] = &[b"ok", b"good", b"ab\xFFc"];
    let (bad_chunks_sub, chunk_w): (&Subset<AnyElem<InvalidUtf8>, [&[u8]]>, _) =
        Subset::<AllElems<IsUtf8>, [&[u8]]>::try_from_ref(chunks)
            .expect_err("chunk 2 invalid")
            .into_subset_and_witness();
    assert_eq!(bad_chunks_sub.as_inner().len(), 3);
    let (bad_idx, bad_chunk_trace) = chunk_w.into_parts();
    assert_eq!(bad_idx, 2);
    assert_eq!(
        bad_chunk_trace.into_evidence(),
        DecodeError {
            valid_up_to: 2,
            error_len: Some(1),
        }
    );
}

#[test]
fn non_clone_quantifier_witness_and_proof_from_modes_work() {
    use evidential_fixtures::{CheckMagic, NonCloneErr, NonCloneOk};
    use fy_refine_core::func::iter::{AllElems, AnyElem};

    type AnyMagicAndLen = AndFork<AnyElem<CheckMagic>, OrFork<IsEmpty, IsNonEmpty>>;

    let magic_all_err = Subset::<AllElems<CheckMagic>, [i32]>::try_from_ref(&[42, 42, 7, 42][..])
        .expect_err("idx 2 != 42");
    assert_eq!(magic_all_err.witness_index(), 2);
    assert_eq!(
        magic_all_err.into_trace().into_trace().into_evidence(),
        NonCloneErr(7)
    );

    let magic_any_ok = Subset::<AnyElem<CheckMagic>, [i32]>::try_prove_ref(&[1, 2, 42, 3][..])
        .expect("42 at idx 2");
    assert_eq!(magic_any_ok.as_trace().index(), 2);
    let (raw_any, witness_any) = magic_any_ok.into_inner_and_witness();
    assert_eq!(raw_any.len(), 4);
    assert_eq!(witness_any.into_trace().into_evidence(), NonCloneOk(42));

    let magic_tr_only = Subset::<CheckMagic, i32>::try_prove_val(42).expect("42");
    assert_eq!(magic_tr_only.as_trace().as_evidence(), &NonCloneOk(42));
    assert_eq!(magic_tr_only.into_trace().into_evidence(), NonCloneOk(42));

    // `AndFork<AnyElem<CheckMagic>, OrFork<IsEmpty, IsNonEmpty>>`: left-side `NoBranch` non-`Clone` witness passes through losslessly
    match Subset::<AnyMagicAndLen, [i32]>::try_prove_ref(&[5, 42][..])
        .expect("has 42 and non-empty")
        .into_branch()
    {
        OrBranch::Second(step2) => {
            let magic_part = step2.promise_into_drop_second();
            assert_eq!(magic_part.witness_index(), 1);
            assert_eq!(
                magic_part.into_witness().into_trace().into_evidence(),
                NonCloneOk(42)
            );
        }
        OrBranch::First(_) => panic!("expected non-empty branch"),
    }

    // `From` conversions for `Proof` / `CheckErr` under `Mut` and `Ref` modes
    let mut y = 10_i32;
    let p_mut = Subset::<Gt0, i32>::try_prove_mut(&mut y).expect("10 > 0");
    let sub_mut: &mut Subset<Gt0, i32> = p_mut.into();
    assert_eq!(*sub_mut.as_inner(), 10);

    let mut neg = -10_i32;
    let e_ref = Subset::<Gt0, i32>::try_from_ref(&neg).expect_err("-10 <= 0");
    let e_sub_ref: &Subset<Le0, i32> = e_ref.into();
    assert_eq!(*e_sub_ref.as_inner(), -10);

    let e_mut = Subset::<Gt0, i32>::try_from_mut(&mut neg).expect_err("-10 <= 0");
    let e_sub_mut: &mut Subset<Le0, i32> = e_mut.into();
    assert_eq!(*e_sub_mut.as_inner(), -10);
}
