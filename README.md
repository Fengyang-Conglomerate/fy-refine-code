# fy-refine

English | [简体中文](README.zh-CN.md)

[![Crates.io](https://img.shields.io/crates/v/fy-refine.svg)](https://crates.io/crates/fy-refine)
[![docs.rs](https://img.shields.io/docsrs/fy-refine)](https://docs.rs/fy-refine)
[![Downloads](https://img.shields.io/crates/d/fy-refine.svg)](https://crates.io/crates/fy-refine)
[![CI](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code/graph/badge.svg)](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code)
[![MSRV](https://img.shields.io/badge/MSRV-1.88%2B%20(Edition%202024)-orange?logo=rust)](https://blog.rust-lang.org/)
[![no_std](https://img.shields.io/badge/no__std-supported-brightgreen)](#feature-matrix)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![GitHub Stars](https://img.shields.io/github/stars/Fengyang-Conglomerate/fy-refine-code?style=flat&logo=github)](https://github.com/Fengyang-Conglomerate/fy-refine-code)

**Validate once at the system boundary and encode invariant proofs directly in the type system; inside business logic, replace redundant checks, defensive `unwrap()` calls, and handwritten `unsafe` with zero-cost `#[repr(transparent)]` static guarantees.**

---

## Architecture at a Glance

### 1. Dual-Axis Orthogonal Peeling × Pure Observation View Firewall

![Dual-axis orthogonal peeling and pure observation view firewall](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/v0.2.2/assets/dual-axis-firewall.svg)

### 2. Lossless Bidirectional Exact Proof Flow

![Lossless bidirectional exact proof flow](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/v0.2.2/assets/exact-proof-flow.svg)

### 3. Three-Tier Canonical Float Lattice & Infinite Monotonic Inheritance

![Three-tier canonical float refinement lattice and infinite monotonic inheritance](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/v0.2.2/assets/float-lattice.svg)

---

## Capability Overview

| Dimension | Core Primitives / Macros | Key Static Guarantees |
| :--- | :--- | :--- |
| **Transparent Refined Carrier** | `Subset<P, T>`, `try_from_{val,ref,mut}`, `try_prove_{val,ref,mut}`, `promise_*` | `#[repr(transparent)]`, DST support (`str`/`[T]`), no `Deref` decay, blocks implicit `Unsize` and predicate covariance |
| **Dual-Layer Purity Contracts** | `Base{Func,Eq,Ord,Hash}` × `Pure{Func,Eq,Ord,Hash,Drop,Clone,Borrow,ToOwned}` | Overcomes non-`#[fundamental]` orphan rules with built-in exact `12×12` cross-base integer comparison |
| **Ranges & Char Classification** | `InRange{Closed,Open}{Closed,Open}`, `LenInRange*`, `IsAscii*`, `No{Ascii,Unicode}{Upper,Lower}case` | Symmetric four-state open/closed intervals, white-box ASCII classification, exact logical negation |
| **Dependent Refinement & Exhaustive Match** | `AndThen`, `RefineIf`, `Match` / `MatchOnly` / `MatchExcept`, `Index<I>`, `UnwrapVariant` | Prerequisite proofs unlock branch-free access; order-independent enum matching proved exhaustive at compile time |
| **Zero-Allocation Pure Streams** | `Elems` / `Bytes` / `Chars` / `SplitByte` / `SplitChar` + `Iter{All,Any,Filter,Map,AllDistinct,IsSortedBy,...}` | Pure `no_std` with zero heap allocation; express nested grammars and uniqueness rules with zero handwritten `unsafe` |
| **Flat Macros & Derive Macros** | `and_fork!`, `or_fork!`, `then!`, `and_then!`; `#[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]` | Zero wrapper types with native exact proofs; derive macros isolate interior mutability via `#[refine(opaque)]` |

---

## Quick Start

### Dependent Refinement & Exact Failure-Path Peeling

```rust
use fy_refine::prelude::*;

type NonEmptyPosEvenHead = and_then!(IsNonEmpty, then!(Index<0>, Gt0), then!(Index<0>, IsEven));

let ok = Subset::<NonEmptyPosEvenHead, [i32]>::try_from_ref(&[8, -1][..]).expect("valid");
assert_eq!(ok.as_inner()[0], 8);

// Short-circuit failure losslessly preserves prior facts: proved non-empty and head > 0, failing only at step 3 (parity)
let err = Subset::<NonEmptyPosEvenHead, [i32]>::try_from_ref(&[7, -1][..]).expect_err("odd head");
match err.into_branch() {
    OrBranch::Second(after_non_empty) => match after_non_empty.into_branch() {
        OrBranch::Second(gt0_and_odd) => assert_eq!(gt0_and_odd.as_inner()[0], 7),
        OrBranch::First(_) => panic!("expected step 3 failure"),
    },
    OrBranch::First(_) => panic!("expected non-empty slice"),
}
```

### Zero-`unsafe` Derive Macros, `opaque` Firewall & Exhaustive Enum Matching

```rust
use core::cell::Cell;
use fy_refine::prelude::*;

#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
struct Config {
    port: u16,
    host: &'static str,
    #[refine(opaque)]
    hits: Cell<u32>,
}

#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
enum Action {
    Ping,
    Send {
        bytes: u32,
        #[refine(opaque)]
        trace_id: Cell<u64>,
    },
}

type ValidConfig = and_fork!(
    then!(config::Port, InRangeClosedClosed<Const<U16<1>>, Const<U16<65535>>>),
    then!(config::Host, and_fork!(IsNonEmpty, NoAsciiUppercase)),
);
type ValidAction = MatchOnly<(
    On<action::Ping, Always<True>>,
    On<action::Send, then!(Proj<0>, action::send_view::Bytes, Gt0)>,
)>;

let cfg = Subset::<ValidConfig, Config>::try_from_val(Config {
    port: 8080,
    host: "api.example.com",
    hits: Cell::new(0),
})
.expect("valid config");
cfg.as_inner().hits.set(42);
assert_eq!(*config::Port::call(&cfg), 8080);

let act = Subset::<ValidAction, Action>::try_from_val(Action::Send {
    bytes: 128,
    trace_id: Cell::new(7),
})
.expect("valid action");
assert!(IsVariant::<action::Send>::call(&act));
```

### `no_std` Pure Stream Grammars & Monotonic Canonical Float Inheritance

```rust
use fy_refine::prelude::*;

type DistinctSubtags = and_fork!(
    then!(
        SplitByte<b'-'>,
        IterAll<and_fork!(LenInRangeClosedClosed<3, 8>, AllBytes<IsAsciiAlphanumeric>)>
    ),
    then!(SplitByte<b'-'>, IterAllDistinct<EqIgnoreAsciiCaseRef>),
);
assert!(Subset::<DistinctSubtags, str>::try_from_ref("attr1-gregory-upper").is_ok());
assert!(Subset::<DistinctSubtags, str>::try_from_ref("attr1-ATTR1-upper").is_err());

let c = CanonicalF32::try_from_val(3.0_f32).expect("canonical");
let r = RationalF32::try_from_val(c).expect("finite rational");
let i = IntegerF32::try_from_val(r).expect("exact integer");
let odd: Subset<IsOdd, IntegerF32> = Subset::try_from_val(i).expect("3 is odd");
assert_eq!(odd, c);
```

---

## Installation & Feature Matrix

```toml
# Default setup (std + macros)
[dependencies]
fy-refine = "0.2"

# Pure no_std + derive macros + checked serde
# fy-refine = { version = "0.2", default-features = false, features = ["macros", "serde"] }
```

### Feature Matrix

| Feature | `fy-refine` | `fy-refine-core` | Description |
| :--- | :---: | :---: | :--- |
| `std` | Default ✓ | Optional | Enables standard library containers (`HashMap`, `HashSet`, `Path`, `OsStr`, etc.); implies `alloc` |
| `alloc` | via `std` | Optional | Enables heap-allocated containers (`Box`, `Vec`, `String`, `VecDeque`, `BTree*`, `Rc`, `Arc`, `Cow`) and `PureToOwned` |
| `serde` | Optional | Optional | Enables transparent serialization and checked deserialization for `Subset<P, T>` and borrowed DSTs (`&'de Subset<P, str>` / `[u8]`) |
| `macros` | Default ✓ | — | Re-exports the six zero-`unsafe` derive macros from `fy-refine-macro` |

### Workspace Crates

| Crate | Path | Role |
| :--- | :--- | :--- |
| **`fy-refine`** | `crates/facade` | Unified facade crate (**recommended entry point**): re-exports `pure`, `subset`, `func`, `prelude`, flat macros, and optional derive macros |
| **`fy-refine-core`** | `crates/core` | Minimal-dependency kernel (pure `no_std` by default, 0 required dependencies): carrier, view firewall, exact proofs, and white-box combinators |
| **`fy-refine-macro`** | `crates/macro` | Procedural derive macros: `PureView` / `PureDrop` / `PureClone` / `PureEq` / `PureOrd` / `PureHash` |

---

## Star History & Download Trends

> The `crates.io` curve below aggregates total downloads across all three workspace crates (`fy-refine`, `fy-refine-core`, `fy-refine-macro`), while the header `Downloads` badge reports downloads for the `fy-refine` facade crate alone.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/star-history/charts/star-chart.en.dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/star-history/charts/star-chart.en.light.svg" />
    <img alt="fy-refine Star History & crates.io Downloads" width="100%" src="https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/star-history/charts/star-chart.en.light.svg" />
  </picture>
</p>

---

## License

Dual-licensed under either [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
