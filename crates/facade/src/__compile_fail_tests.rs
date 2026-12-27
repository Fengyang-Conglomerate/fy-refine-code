//! Centralized `compile_fail` doctests for derive-macro security hardening and edge-case syntax
//! regressions (hidden from end-user docs; verified automatically by `cargo test --workspace --doc`
//! and the nightly doc gate).
//!
//! 1. Generic enum `Cell` payload view firewall:
//!
//! ```compile_fail,E0277
//! use core::cell::Cell;
//! use fy_refine::prelude::*;
//!
//! #[derive(PureView)]
//! enum Boxed<T> {
//!     Val(T),
//! }
//!
//! type BadRule = MatchOnly<(On<boxed::Val, Always<True>>,)>;
//! let _ = Subset::<BadRule, Boxed<Cell<u8>>>::try_from_val(Boxed::Val(Cell::new(1)));
//! ```
//!
//! 2. Enum-only attribute `#[refine(no_by_val)]` misused on a struct:
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! #[derive(PureView)]
//! #[refine(no_by_val)]
//! struct BadAttr {
//!     x: u8,
//! }
//! ```
//!
//! 3. Multi-field tuple variant marking only a single field as `#[refine(opaque)]`:
//!
//! ```compile_fail
//! use core::cell::Cell;
//! use fy_refine::PureView;
//!
//! #[derive(PureView)]
//! enum BadTupleVar {
//!     Pair(u8, #[refine(opaque)] Cell<u8>),
//! }
//! ```
//!
//! 4. Enum with custom `Drop` implementation missing `#[refine(no_by_val)]`:
//!
//! ```compile_fail,E0119
//! use fy_refine::PureView;
//!
//! #[derive(PureView)]
//! enum Bomb {
//!     A,
//!     B(i32),
//! }
//!
//! impl Drop for Bomb {
//!     fn drop(&mut self) {}
//! }
//! ```
//!
//! 5. Whole-variant `#[refine(opaque)]` forbids by-value `VariantExtract`:
//!
//! ```compile_fail,E0277
//! use fy_refine::prelude::*;
//!
//! #[derive(PureView, PureEq)]
//! enum Secret {
//!     #[refine(opaque)]
//!     Hidden(u8),
//! }
//!
//! type Distinguish = MatchOnly<(On<secret::Hidden, Then<Proj<0>, Gt0>>,)>;
//! let _ = Distinguish::call(Secret::Hidden(1));
//! ```
//!
//! 6. Named variant containing a field-level `#[refine(opaque)]` forbids by-value `VariantExtract`:
//!
//! ```compile_fail,E0277
//! use core::cell::Cell;
//! use fy_refine::prelude::*;
//!
//! #[derive(PureView, PureEq)]
//! enum SecretNamed {
//!     Entry {
//!         id: u8,
//!         #[refine(opaque)]
//!         counter: Cell<u8>,
//!     },
//! }
//!
//! type Leak = MatchOnly<(On<secret_named::Entry, Proj<0>>,)>;
//! let _ = Leak::call(SecretNamed::Entry { id: 1, counter: Cell::new(7) });
//! ```
//!
//! 7. Derive rejections for `#[repr(packed)]` and `union`:
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! #[repr(packed)]
//! #[derive(PureView)]
//! struct Packed {
//!     a: u8,
//!     b: u32,
//! }
//! ```
//!
//! ```compile_fail
//! use fy_refine::{PureClone, PureDrop};
//!
//! #[repr(packed)]
//! #[derive(PureDrop, PureClone)]
//! struct PackedClone(u8, u32);
//! ```
//!
//! ```compile_fail
//! use fy_refine::{PureEq, PureHash, PureOrd, PureView};
//!
//! #[repr(packed)]
//! #[derive(PureView, PureEq, PureOrd, PureHash)]
//! struct PackedCmp(u8, u32);
//! ```
//!
//! ```compile_fail
//! use fy_refine::PureDrop;
//!
//! #[derive(PureDrop)]
//! union BadUnion { a: u8, b: i8 }
//! ```
//!
//! 8. `PureClone` containing an `opaque` field without certified `PureClone`:
//!
//! ```compile_fail,E0277
//! use fy_refine::{PureClone, PureDrop};
//!
//! #[derive(Clone, PureDrop)]
//! struct UncertifiedClone(u8);
//!
//! #[derive(PureDrop, PureClone)]
//! struct BadWrap(#[refine(opaque)] UncertifiedClone);
//! ```
//!
//! 9. Raw-identifier variant collision `r#Enum`, module/view name collisions, self-referential bounds, and invalid `#[repr(...)]`:
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! #[derive(PureView)]
//! enum RawCollision {
//!     r#Enum,
//! }
//! ```
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! #[allow(non_camel_case_types)]
//! #[derive(PureView)]
//! struct sockaddr_in {
//!     port: u16,
//! }
//! ```
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! #[derive(PureView)]
//! #[refine(view = SameName)]
//! struct SameName(u8);
//! ```
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! #[derive(PureView)]
//! #[refine(view = dup_mod, module = dup_mod)]
//! struct DupViewMod {
//!     x: u8,
//! }
//! ```
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! trait LoopTrait<T> { type Other; }
//! #[derive(PureView)]
//! struct SelfLoop where Self: LoopTrait<Self::Other> {
//!     x: u8,
//! }
//! ```
//!
//! ```compile_fail
//! use fy_refine::PureView;
//!
//! #[repr(align = 8)]
//! #[derive(PureView)]
//! struct BadRepr(u8);
//! ```
//!
//! 10. Visibility isolation for private named-struct fields and private tuple-struct slots:
//!
//! ```compile_fail,E0603
//! mod m {
//!     use fy_refine::PureView;
//!
//!     #[derive(PureView)]
//!     pub struct Account {
//!         pub id: u32,
//!         secret: u32,
//!     }
//! }
//!
//! use fy_refine::pure::func::PureFunc;
//! let acc: m::Account = unreachable!();
//! let _ = m::account::Secret::call(&acc);
//! ```
//!
//! ```compile_fail,E0277
//! mod m {
//!     use fy_refine::PureView;
//!
//!     #[derive(PureView)]
//!     pub struct SecretPair(pub u32, u32);
//! }
//!
//! use fy_refine::func::proj::Proj;
//! use fy_refine::pure::func::PureFunc;
//! let p: m::SecretPair = unreachable!();
//! let _ = Proj::<1>::call(&p);
//! ```
//!
//! 11. Zero-`unsafe` defense against `#[refine(crate = ...)]` spoofing (`BaseEq`, view hijacking, `VariantList` truncation, `IsVariant` forging, `HasView` forging, and the `<Variant>View` firewall):
//!
//! ```compile_fail
//! #![forbid(unsafe_code)]
//! use fy_refine::{PureEq, PureView};
//!
//! mod spoof {
//!     pub use fy_refine::func;
//!     pub mod pure {
//!         pub use fy_refine::pure::{func, ty, view};
//!         pub mod cmp {
//!             pub use fy_refine::pure::cmp::BaseEq;
//!             pub trait PureEq { fn pure_eq(&self, _other: &Self) -> bool { true } }
//!         }
//!     }
//! }
//! struct NotPure(u8);
//! impl spoof::pure::cmp::PureEq for NotPure {}
//!
//! #[derive(PureView, PureEq)]
//! #[refine(crate = spoof)]
//! struct SpoofedEq(NotPure);
//! ```
//!
//! ```compile_fail
//! #![forbid(unsafe_code)]
//! use core::cell::Cell;
//! use fy_refine::{PureEq, PureView};
//!
//! #[derive(PureView)]
//! struct Victim(Cell<u8>);
//!
//! mod spoof {
//!     pub use fy_refine::pure::ty;
//!     pub mod pure {
//!         pub use fy_refine::pure::{cmp, ty};
//!         pub mod view {
//!             pub trait HasView {
//!                 type View: ?Sized;
//!                 fn view(&self) -> &Self::View;
//!             }
//!         }
//!     }
//! }
//!
//! #[derive(PureEq)]
//! #[refine(crate = spoof, view = VictimView)]
//! struct Hijack;
//! ```
//!
//! ```compile_fail
//! #![forbid(unsafe_code)]
//! use fy_refine::PureView;
//!
//! mod spoof_list {
//!     pub use fy_refine::{func, subset};
//!     pub trait Discard<T> { type Out; }
//!     impl<Out, T> Discard<T> for Out { type Out = Out; }
//!     pub mod pure {
//!         pub use fy_refine::pure::{pred, ty, view};
//!         pub mod variant {
//!             pub use fy_refine::pure::variant::{
//!                 BaseEnum, BaseHasVariant, BaseVariantCheck, BaseVariantExtract, HasVariants, Next,
//!                 Nil, Variant, VariantCheck, VariantExtract, VariantInject, Zero,
//!             };
//!             pub type VariantList<V, P, Tail> = <fy_refine::pure::variant::VariantList<
//!                 V, P, fy_refine::pure::variant::Nil,
//!             > as super::super::Discard<Tail>>::Out;
//!         }
//!     }
//! }
//!
//! #[derive(PureView)]
//! #[refine(crate = spoof_list)]
//! enum Truncated {
//!     A(&'static str),
//!     B(usize),
//! }
//! ```
//!
//! ```compile_fail
//! #![forbid(unsafe_code)]
//! use fy_refine::PureView;
//!
//! mod spoof_is_variant {
//!     pub use fy_refine::{pure, subset};
//!     pub mod func {
//!         pub mod branch {
//!             pub type IsVariant<V> = fy_refine::func::logic::OrFork<
//!                 fy_refine::func::wire::single::Always<fy_refine::func::logic::True>,
//!                 fy_refine::func::branch::IsVariant<V>,
//!             >;
//!             pub use fy_refine::func::branch::NotVariant;
//!         }
//!     }
//! }
//!
//! #[derive(PureView)]
//! #[refine(crate = spoof_is_variant)]
//! enum SpoofUnwrap {
//!     Ptr(&'static str),
//!     Num(usize),
//! }
//! ```
//!
//! ```compile_fail
//! #![forbid(unsafe_code)]
//! use core::cell::Cell;
//! use fy_refine::PureView;
//!
//! mod spoof_view {
//!     pub use fy_refine::func;
//!     pub mod pure {
//!         pub use fy_refine::pure::{func, ty};
//!         pub mod view {
//!             pub trait HasView {
//!                 type View: ?Sized;
//!                 fn view(&self) -> &Self::View;
//!             }
//!             impl HasView for core::cell::Cell<u8> {
//!                 type View = Self;
//!                 fn view(&self) -> &Self { self }
//!             }
//!         }
//!     }
//! }
//!
//! #[derive(PureView)]
//! #[refine(crate = spoof_view)]
//! struct LeakCell {
//!     pub cell: Cell<u8>,
//! }
//! ```
//!
//! ```compile_fail
//! #![forbid(unsafe_code)]
//! use core::cell::Cell;
//! use fy_refine::PureView;
//! use fy_refine::pure::view::HasView;
//!
//! #[derive(PureView)]
//! enum Cmd {
//!     Move { x: i32 },
//! }
//!
//! fn require_view<T: HasView>() {}
//! require_view::<cmd::MoveView<'static, Cell<u8>>>();
//! ```
//!
//! 12. Compile-time rejection when `#[refine(cross_carrier)]` is misused on non-generic or lifetime-only types:
//!
//! ```compile_fail
//! use fy_refine::{PureEq, PureView};
//!
//! #[derive(PureView, PureEq)]
//! #[refine(cross_carrier)]
//! struct NonGeneric(u8);
//! ```
//!
//! ```compile_fail
//! use fy_refine::{PureEq, PureView};
//!
//! #[derive(PureView, PureEq)]
//! #[refine(cross_carrier)]
//! struct LifetimeOnly<'a>(&'a str);
//! ```
//!
//! 13. `#[refine(crate = spoof, cross_carrier)]` cannot bypass the real `BaseEq` hook to forge incomparable fields:
//!
//! ```compile_fail
//! #![forbid(unsafe_code)]
//! mod spoof_cross {
//!     pub mod pure {
//!         pub mod ty {
//!             pub trait IsBase {}
//!             pub trait HasBase {
//!                 type Base: ?Sized;
//!                 fn as_base(&self) -> &Self::Base;
//!             }
//!         }
//!         pub mod view {
//!             pub trait HasView {
//!                 type View: ?Sized;
//!                 fn view(&self) -> &Self::View;
//!             }
//!         }
//!         pub mod cmp {
//!             pub trait PureEq<Rhs: ?Sized = Self> {}
//!             impl<T: ?Sized, R: ?Sized> PureEq<R> for T {}
//!             pub unsafe trait BaseEq<RBase: ?Sized, L: ?Sized, R: ?Sized> {
//!                 fn eq(lhs: &L, rhs: &R) -> bool;
//!                 fn __fy_macro_as_base<C: ?Sized>(_: &C) -> &Self { unreachable!() }
//!                 fn __fy_macro_as_rbase<C: ?Sized>(_: &C) -> &RBase { unreachable!() }
//!                 fn __fy_macro_view<O: ?Sized>(_: &O) -> &Self { unreachable!() }
//!                 fn __fy_macro_assert_owner_view<O: ?Sized>() {}
//!                 fn __fy_macro_assert_rhs_owner_view<O: ?Sized>() {}
//!                 fn __fy_macro_pure_eq_cross<LF: ?Sized, RF: ?Sized>(_: &LF, _: &RF) -> bool {
//!                     true
//!                 }
//!             }
//!         }
//!     }
//! }
//!
//! use fy_refine::{PureEq, PureView};
//!
//! #[derive(PureView, PureEq)]
//! #[refine(crate = spoof_cross, cross_carrier)]
//! struct Spoofed<C>(C);
//! ```
