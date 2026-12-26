//! Integration test for `#![no_std]` source compatibility and zero clippy warnings on
//! `Copy + PureClone`.
//!
//! Note: `#![no_std]` prevents the test source itself from referencing `std` (the host `#[test]`
//! runner still links `libtest`/`std`); to verify truly `std`-free compilation, run
//! `cargo check --workspace --no-default-features --target thumbv7m-none-eabi`.

#![no_std]

extern crate fy_refine_core as fy_refine;

use fy_refine_core::func::branch::{IsVariant, MatchOnly, UnwrapVariant};
use fy_refine_core::func::cmp::Gt0;
use fy_refine_core::func::logic::True;
use fy_refine_core::func::proj::Proj;
use fy_refine_core::func::wire::single::{Always, Then};
use fy_refine_core::pure::func::PureFunc;
use fy_refine_core::pure::variant::On;
use fy_refine_core::subset::Subset;
use fy_refine_macro::{PureClone, PureDrop, PureEq, PureHash, PureOrd, PureView};

/// Pure `no_std` + `Copy` struct deriving the full `Pure*` suite.
#[derive(Debug, Copy, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub struct Point {
    /// X coordinate.
    pub x: i32,
    /// Y coordinate.
    pub y: i32,
}

/// Pure `no_std` + `Copy` enum (with a named variant) deriving the full `Pure*` suite.
#[derive(Debug, Copy, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
pub enum Mode {
    /// Idle state.
    Idle,
    /// Positioned state.
    At {
        /// Coordinates.
        pos: Point,
    },
}

#[test]
fn no_std_copy_struct_and_enum_derives_work() {
    type ModeRule = MatchOnly<(
        On<mode::Idle, Always<True>>,
        On<mode::At, Then<Proj<0>, Then<mode::at_view::Pos, Then<point::X, Gt0>>>>,
    )>;

    let p = Point { x: 3, y: 4 };
    let sub_p = Subset::<Then<point::X, Gt0>, Point>::try_from_val(p).expect("x > 0");
    let copied = sub_p;
    assert_eq!(copied, sub_p);
    assert_eq!(*point::Y::call(&copied), 4);

    let m = Mode::At { pos: p };
    let sub_m = Subset::<ModeRule, Mode>::try_from_val(m).expect("mode valid");
    assert!(IsVariant::<mode::At>::call(&sub_m));

    let sub_at: Subset<IsVariant<mode::At>, Mode> = Subset::try_from_val(m).expect("is At");
    let at_view = UnwrapVariant::<mode::At>::call(&sub_at);
    assert_eq!(*point::Y::call(mode::at_view::Pos::call(&at_view)), 4);
}
