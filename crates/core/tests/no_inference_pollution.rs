//! Regression test ensuring linking `fy-refine-core` never pollutes single-impl
//! `PartialEq` / `PartialOrd` type inference or deref coercions on standard-library types
//! (even in downstream crates that never import any `fy_refine_core` symbols).

// This test intentionally exercises raw `==` / `>=` and unannotated `Default::default()` inference.
#![allow(clippy::default_trait_access, clippy::manual_assert_eq)]

#[test]
fn stdlib_partial_eq_and_ord_inference_remains_unpolluted() {
    let owned = String::from("alpha");
    let owned_vec = vec![1_u8, 2];

    // 1. Right-hand-side deref coercion (`&String` -> `&str`) on `Option`, `Result`, and tuples.
    let opt: Option<&str> = Some("alpha");
    assert!(opt == Some(&owned));
    assert!(opt >= Some(&owned));

    let res: Result<&str, ()> = Ok("alpha");
    assert!(res == Ok(&owned));
    assert!(res >= Ok(&owned));

    let tup: (&str, u32) = ("alpha", 1);
    assert!(tup == (&owned, 1));
    assert!(tup >= (&owned, 1));

    // 2. Scalar `.into()` and `Default::default()` return-type inference.
    let num: u32 = 1;
    assert!(num == 1_u8.into());
    assert!(num > 0_u8.into());
    assert!(num != Default::default());
    assert!(num > Default::default());

    let flag = false;
    assert!(flag == Default::default());

    // 3. `PartialOrd` deref coercion and default inference on strings, slices, and `CStr`.
    let slice_str: &str = "alpha";
    assert!(slice_str >= &owned);
    assert!(owned > Default::default());
    assert!(owned_vec > Default::default());

    let cstr: &core::ffi::CStr = c"alpha";
    let cstring = std::ffi::CString::new("alpha").expect("valid cstring");
    assert!(cstr >= &cstring);
}
