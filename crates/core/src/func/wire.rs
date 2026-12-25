//! Generic dataflow wiring module: provides point-free control-flow and borrow-conversion glue operators independent of concrete data types and domain contracts.
//!
//! # Submodules by Top-Level Input Arity
//!
//! | Submodule | Top-Level Input View | Core Responsibilities and Key Operators |
//! | :--- | :--- | :--- |
//! | [`single`] | **1-ary** (single slot `I`) | Identity [`Id`](single::Id), composition [`Then`](single::Then), discard [`Discard`](single::Discard), constant lift [`Always`](single::Always), empty elimination [`Absurd`](single::Absurd), cloning [`Dup`](single::Dup) / [`Cloned`](single::Cloned), temporary borrow [`ByRef`](single::ByRef), view projection [`AsView`](single::AsView) |
//! | [`pair`] | **2-ary** (pair `(A, B)`) | Structural isomorphisms [`Swap`](pair::Swap) / `Unit*` / `Assoc*`, parallel mapping [`MapPair`](pair::MapPair), forking [`Fork`](pair::Fork) / [`SplitPairRef`](pair::SplitPairRef), single-side partial borrows `With*Ref` / `Borrow*` (positional projection [`Proj`](crate::func::proj::Proj) lives in [`crate::func::proj`]) |

pub mod pair;
pub mod single;
