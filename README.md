# fy-refine

English | [简体中文](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/README.zh-CN.md)

[![Crates.io](https://img.shields.io/crates/v/fy-refine.svg)](https://crates.io/crates/fy-refine)
[![docs.rs](https://img.shields.io/docsrs/fy-refine)](https://docs.rs/fy-refine)
[![Downloads](https://img.shields.io/crates/d/fy-refine.svg)](https://crates.io/crates/fy-refine)
[![CI](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code/graph/badge.svg)](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code)
[![MSRV](https://img.shields.io/badge/MSRV-1.88%2B%20(Edition%202024)-orange?logo=rust)](https://blog.rust-lang.org/)
[![no_std](https://img.shields.io/badge/no__std-supported-brightgreen)](https://docs.rs/fy-refine)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT)
[![GitHub Stars](https://img.shields.io/github/stars/Fengyang-Conglomerate/fy-refine-code?style=flat&logo=github)](https://github.com/Fengyang-Conglomerate/fy-refine-code)

**Validate once at the system boundary and encode invariant proofs directly in the type system; inside business logic, replace redundant checks, defensive `unwrap()` calls, and handwritten `unsafe` with zero-cost `#[repr(transparent)]` static guarantees.**

---

## Architecture at a Glance

### 1. Dual-Axis Orthogonal Peeling × Pure Observation View Firewall

![Dual-axis orthogonal peeling and pure observation view firewall](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/main/assets/dual-axis-firewall.svg)

### 2. Lossless Bidirectional Exact Proof Flow

![Lossless bidirectional exact proof flow](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/main/assets/exact-proof-flow.svg)

### 3. Three-Tier Canonical Float Lattice & Infinite Monotonic Inheritance

![Three-tier canonical float refinement lattice and infinite monotonic inheritance](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/main/assets/float-lattice.svg)

---

## Capability Overview

| Dimension | Core Primitives / Macros | Key Static Guarantees |
| :--- | :--- | :--- |
| **Transparent Carrier & Zero-Copy Casts** | `Subset<P, T>`, `try_from_{val,ref,mut}`, `try_prove_{val,ref,mut}`, `DecideLeaf` / `EvidenceLeaf<E>` / `ElemWitness`, `TransparentCast` / `TransparentBiject` / `Cast`, `Subset::slice_as_inner`, `AllElems` / `AllBytes` isomorphisms, `promise_*`, `to_owned_subset`, `{first,last}_inner` | `#[repr(transparent)]` zero-byte overhead, DST support (`str`/`[T]`), non-`Clone` structured diagnostic evidence, quantifier index witnesses, zero-copy slice/array/`Vec`/`Box`/`Rc`/`Arc` promise widening & isomorphic casts, zero-recheck `ToOwned` / `Cow`, generic `Borrow`, no `Deref` decay |
| **Dual-Layer Purity Contracts** | `Base{Func,Eq,Ord,Hash}` × `Pure{Func,Eq,Ord,Hash,Drop,Clone,Borrow,ToOwned}` | Overcomes non-`#[fundamental]` orphan rules with built-in exact `12×12` cross-base integer comparison |
| **Ranges & Comparisons** | `InRange{Closed,Open}{Closed,Open}`, `LenInRange*`, `Eq{Byte,Char}`, `Ne{Byte,Char}`, `Cmp{Ref,0}` | Symmetric four-state open/closed intervals, exact logical negation, and transparent white-box interval composition |
| **Dependent Refinement & Exhaustive Match** | `AndThen`, `RefineIf`, `Match` / `MatchOnly` / `MatchExcept`, `Index<I>`, `IndexFromEnd<I>`, `IndexLast`, `UnwrapVariant` | Prerequisite proofs unlock forward/reverse branch-free access; order-independent enum matching proved exhaustive at compile time |
| **Zero-Allocation Pure Streams & Splitting** | `Elems` / `Bytes` / `Chars` / `SplitByte` / `SplitChar` / `SplitOnce*` + `Iter{All,Any,SplitBefore,Count*,AllDistinct,IsSortedBy,...}` | Pure `no_std` with zero heap allocation; express lookahead chunked grammars and uniqueness rules with zero handwritten `unsafe` |
| **Flat, Constant & Derive Macros** | `and_fork!`, `or_fork!`, `then!`, `and_then!`, `define_const_{str,val}!`; `#[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]` | Zero wrapper types with native exact proofs; derive macros support `#[refine(opaque)]` and cross-carrier `#[refine(cross_carrier)]` |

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
    then!(config::Host, and_fork!(IsNonEmpty, LenLe<253>)),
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

### `no_std` Quantifier Witnesses, Zero-Copy Container Casts & Canonical Float Inheritance

```rust
use fy_refine::prelude::*;

type AllPosEven = AllElems<and_fork!(Gt0, IsEven)>;
let err = Subset::<AllPosEven, [i32]>::try_from_ref(&[2, 4, 7, 8][..]).expect_err("7 is odd");
assert_eq!(err.witness_index(), 2); // Directly pinpoints the 3rd element (index 2)
assert!(matches!(err.into_witness().into_trace().into_branch(), OrBranch::Second(_)));

// Zero-copy slice/container promise widening and unwrapping (`const fn`, `Vec`, `Box`/`Rc`/`Arc`, and `?Sized` DSTs)
let items = [
    Subset::<and_fork!(Gt0, IsEven), i32>::try_from_val(4).expect("ok"),
    Subset::<and_fork!(Gt0, IsEven), i32>::try_from_val(8).expect("ok"),
];
let gt0_slice: &[Subset<Gt0, i32>] = Cast::<PromiseDropSecond>::slice(&items);
assert_eq!(Subset::slice_as_inner(gt0_slice), &[4, 8]);

let c = CanonicalF32::try_from_val(3.0_f32).expect("canonical");
let r = RationalF32::try_from_val(c).expect("finite rational");
let i = IntegerF32::try_from_val(r).expect("exact integer");
let odd: Subset<IsOdd, IntegerF32> = Subset::try_from_val(i).expect("3 is odd");
assert_eq!(odd, c);
```

---

## Engineering Patterns & Idioms

1. **Two-Layer Monotonic Inheritance (`Has*View` + `Has*`)**: When defining domain subset towers (such as `CanonicalF32` → `RationalF32` → `IntegerF32` or custom language-tag hierarchies), define `HasMyView` on the canonical view side (recursively covering `Subset<P, C>`) so downstream `BaseFunc` combinators and predicates inherit monotonically, and define `HasMy` on the carrier side to expose safe extension methods so outer refined subsets automatically inherit all inner capabilities.
2. **Paired Derives for `Copy` Types and `#[refine(opaque)]`**: `#[derive(PureClone)]` generates both standard `Clone` and `PureClone`, so write `#[derive(Copy, PureDrop, PureClone)]` on `Copy` types without duplicating `Clone`; when a type contains `#[refine(opaque)]` fields, always derive `PureEq` / `PureOrd` / `PureHash` together and never mix in standard `PartialOrd` / `Hash`, which would break equivalence congruence.
3. **`#[derive(PureView)]` Default Module Name & `OptionView::as_view()`**: `PureView` converts struct/enum names to `snake_case` by default to generate field or variant namespaces (override via `#[refine(module = ...)]` and `#[refine(view = ...)]` if a name collides with an identifier or keyword); in low-level code reading optional field views, prefer `OptionView::as_view()` (and `ResultView::as_view()`) to safely forward inner pure observation views.
4. **Compile-Time `const` Validation + `from_*_unchecked` Dual Checking**: When providing `const fn` constructors for literal constants, write pure `const fn` validation logic and construct at zero cost via `Subset::from_ref_unchecked` / `from_val_unchecked` after assertions succeed, while cross-checking the same test corpus against `Subset::try_from_ref` in unit tests to guarantee 100% equivalence between the compile-time validator and white-box predicate.
5. **End-User Diagnostics via `#[serde(deserialize_with)]`**: Built-in `Subset` deserialization reports a generic refinement error; when exposing field-level user-friendly diagnostics, attach `#[serde(deserialize_with = "...")]` on the wrapper field, call `Subset::try_prove_val`, and map `CheckErr::into_branch()` into structured domain errors.

---

## Installation & Feature Matrix

```toml
# Default setup (std + macros)
[dependencies]
fy-refine = "0.5"

# Pure no_std + derive macros + checked serde
# fy-refine = { version = "0.5", default-features = false, features = ["macros", "serde"] }
```

### Feature Matrix

| Feature | `fy-refine` | `fy-refine-core` | Description |
| :--- | :---: | :---: | :--- |
| `std` | Default ✓ | Optional | Enables standard library containers (`HashMap`, `HashSet`, `Path`, `OsStr`, etc.); implies `alloc` |
| `alloc` | Optional (via `std`) | Optional | Enables heap-allocated containers (`Box`, `Vec`, `String`, `VecDeque`, `BTree*`, `Rc`, `Arc`, `Cow`) and `PureToOwned` |
| `serde` | Optional | Optional | Enables transparent serialization and checked deserialization for `Subset<P, T>` and borrowed DSTs (`&'de Subset<P, str>` / `[u8]`) |
| `macros` | Default ✓ | — | Re-exports the six zero-`unsafe` derive macros from `fy-refine-macro` |

### Workspace Crates

| Crate | Path | Role |
| :--- | :--- | :--- |
| **`fy-refine`** | `crates/facade` | Unified facade crate (**recommended entry point**): re-exports `pure`, `subset`, `func`, `prelude`, root-level purity traits, flat macros, constant macros, and optional derive macros |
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

Dual-licensed under either [Apache-2.0](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-APACHE) or [MIT](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT), at your option.
