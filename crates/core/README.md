# fy-refine-core

[![Crates.io](https://img.shields.io/crates/v/fy-refine-core.svg)](https://crates.io/crates/fy-refine-core)
[![docs.rs](https://img.shields.io/docsrs/fy-refine-core)](https://docs.rs/fy-refine-core)
[![Downloads](https://img.shields.io/crates/d/fy-refine-core.svg)](https://crates.io/crates/fy-refine-core)
[![CI](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code/graph/badge.svg)](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code)
[![MSRV](https://img.shields.io/badge/MSRV-1.88%2B%20(Edition%202024)-orange?logo=rust)](https://blog.rust-lang.org/)
[![no_std](https://img.shields.io/badge/no__std-default-brightgreen)](https://docs.rs/fy-refine-core)
[![Dependencies](https://img.shields.io/badge/required%20deps-0-brightgreen)](https://docs.rs/fy-refine-core)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT)

Minimal-dependency core kernel for [`fy-refine`](https://crates.io/crates/fy-refine) (pure `no_std` by default, zero required third-party dependencies).

> Most applications should depend on the unified facade crate [`fy-refine`](https://crates.io/crates/fy-refine) (which includes the `prelude`, flat combinator macros, and six derive macros). Depend on this crate directly only when you need a minimal `no_std` kernel or are building low-level extension libraries.

## Module Overview

| Module | Core Contents |
| :--- | :--- |
| `pure` | `IsBase` / `HasBase` proof peeling, `HasView` view firewall, `Base*` × `Pure*` dual-layer purity contracts, `PureIter`, and `pure::variant` exhaustive variant protocol |
| `subset` | `#[repr(transparent)]` refined carrier `Subset<P, T>`, `subset::cast` layout-transparent zero-copy casts & element-wise container conversions (`TransparentCast` × `TransparentBiject` × `Cast`, `AllElems` / `AllBytes` bidirectional isomorphisms), `subset::exact` lossless bidirectional exact proofs & evidence/quantifier witnesses (`Proof` × `CheckErr` × `DecideLeaf` × `ElemWitness`), and `subset::float` three-tier canonical floats |
| `func` | `wire` routing, `constant` values, `logic`, `branch` dependent refinement & matching, `cmp` four-state open/closed intervals & comparisons (including `EqByte`/`EqChar`), `len` / `index` / `proj` / `slice` (including `AsBytes`), `int` / `float`, `collection`, `iter` pure streams, `path` (`std`), and `subset` promise transforms |

## Quick Example

```rust
use fy_refine_core::func::cmp::Gt0;
use fy_refine_core::func::int::IsEven;
use fy_refine_core::func::logic::AndFork;
use fy_refine_core::subset::Subset;
use fy_refine_core::subset::exact::OrBranch;

type PosEven = AndFork<Gt0, IsEven>;

let ok = Subset::<PosEven, i32>::try_from_val(8).expect("8 > 0 && even");
assert_eq!(*ok.as_inner(), 8);

let err = Subset::<PosEven, i32>::try_from_val(7).expect_err("7 is odd");
assert!(matches!(err.into_branch(), OrBranch::Second(_)));
```

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| `std` | No | Enables standard library containers (`HashMap`, `HashSet`, `Path`, `OsStr`, etc.); implies `alloc` |
| `alloc` | No | Enables heap-allocated containers (`Box`, `Vec`, `String`, `VecDeque`, `BTree*`, `Rc`, `Arc`, `Cow`) and `PureToOwned` |
| `serde` | No | Enables transparent serialization and checked deserialization for `Subset<P, T>` and borrowed DSTs |

## License

Dual-licensed under either [Apache-2.0](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-APACHE) or [MIT](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT), at your option.
