//! [`BaseHash`](super::BaseHash) implementation for `std` type `OsStr` and [`PureBuildHasher`] implementations for `RandomState` and `BuildHasherDefault<DefaultHasher>`.

use core::hash::BuildHasherDefault;
use std::ffi::OsStr;
use std::hash::{DefaultHasher, RandomState};

use super::PureBuildHasher;

impl_scalar_base_hash!(OsStr);

// SAFETY: Each constructed `RandomState` instance holds a fixed immutable pair of `u64` seeds; `build_hasher()` merely copies those seeds into `DefaultHasher`,
// making it total, side-effect-free, and strictly deterministic per instance; logical `contains`/`get` lookups are completely independent of seed values and bucket order.
unsafe impl PureBuildHasher for RandomState {}

// SAFETY: `BuildHasherDefault<DefaultHasher>` constructs the deterministic standard `DefaultHasher` with fixed zero seeds; total, side-effect-free, and strictly deterministic.
unsafe impl PureBuildHasher for BuildHasherDefault<DefaultHasher> {}
