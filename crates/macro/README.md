# fy-refine-macro

[![Crates.io](https://img.shields.io/crates/v/fy-refine-macro.svg)](https://crates.io/crates/fy-refine-macro)
[![docs.rs](https://img.shields.io/docsrs/fy-refine-macro)](https://docs.rs/fy-refine-macro)
[![Downloads](https://img.shields.io/crates/d/fy-refine-macro.svg)](https://crates.io/crates/fy-refine-macro)
[![CI](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code/graph/badge.svg)](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code)
[![MSRV](https://img.shields.io/badge/MSRV-1.88%2B%20(Edition%202024)-orange?logo=rust)](https://blog.rust-lang.org/)
[![Proc Macro](https://img.shields.io/badge/crate-proc--macro-blueviolet)](https://docs.rs/fy-refine-macro)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT)

Procedural derive macro crate for [`fy-refine`](https://crates.io/crates/fy-refine) (source at [Fengyang-Conglomerate/fy-refine-code](https://github.com/Fengyang-Conglomerate/fy-refine-code)), providing pure observation views, field projections, compile-time exhaustive enum matching, and purity contracts with zero handwritten `unsafe`.

> Most applications should depend directly on the facade crate [`fy-refine`](https://crates.io/crates/fy-refine) (which enables the `macros` feature by default). If you use this crate standalone with `fy-refine-core`, annotate target types with `#[refine(crate = ::fy_refine_core)]`.

## Derive Macros

| Derive Macro | Generated Items & Compile-Time Guarantees |
| :--- | :--- |
| `PureView` | Transparent view `<Name>View`, `IsBase`, `HasView`, field projection module / `Proj<I>`, and full compile-time exhaustive enum variant protocol |
| `PureDrop` | Statically rejects custom `impl Drop` and recursively certifies `PureDrop` across all fields |
| `PureClone` | Generates field-by-field `Clone` and `PureClone` together (requires `PureDrop`; statically prevents custom `Clone`) |
| `PureEq` | Ignores `#[refine(opaque)]` fields; generates `BaseEq` + `PartialEq` + `Eq` together |
| `PureOrd` | Ignores `#[refine(opaque)]` fields; generates `BaseOrd` + `PartialOrd` + `Ord` together |
| `PureHash` | Ignores `#[refine(opaque)]` fields; generates `BaseHash` + byte-for-byte consistent `Hash` together |

## `#[refine(...)]` Attributes

| Scope | Attribute | Description |
| :--- | :--- | :--- |
| Container | `crate = path` / `view = Name` / `module = mod_name` / `no_by_val` / `cross_carrier` | Customize crate path, view type name, projection module name, skip by-value enum protocols, or enable cross-carrier generic comparisons |
| Field / Variant | `opaque` | Isolate interior-mutable fields (e.g., `Cell`) or variant payloads outside the view firewall |

## Quick Example

```rust
use core::cell::Cell;
use fy_refine::prelude::*;

#[derive(Debug, PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]
struct Port {
    number: u16,
    #[refine(opaque)]
    hits: Cell<u32>,
}

let p = Subset::<then!(port::Number, Gt0), Port>::try_from_val(Port {
    number: 443,
    hits: Cell::new(0),
})
.expect("valid port");
p.as_inner().hits.set(1);
assert_eq!(*port::Number::call(&p), 443);
```

## License

Dual-licensed under either of [Apache-2.0](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-APACHE) or [MIT](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT), at your option.
