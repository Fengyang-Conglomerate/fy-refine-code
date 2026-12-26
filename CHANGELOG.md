# Changelog

English | [简体中文](CHANGELOG.zh-CN.md)

All notable changes to the `fy-refine` workspace (`fy-refine`, `fy-refine-core`, `fy-refine-macro`) are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

## [0.2.2] - 2026-12-26

### Changed

- **Chart Workflow Upgrade & Push-Concurrency Guard**: Upgraded `fy-starchart` to `v0.1.2` across `star-history.yml` and `release.yml` (restoring full static SVG visibility, accurate historical `v0.1.0` timeline placement, and single-binary caching) and unified both workflows under the `star-history` concurrency group with `cancel-in-progress: false`.
- **Download Metric Scope Note**: Clarified in the README trend section that the `crates.io` curve aggregates downloads across all three workspace crates while the top `Downloads` badge shows the `fy-refine` facade crate alone.

## [0.2.1] - 2026-12-26

### Changed

- **Unified README Badges & Responsive Chart Layout**: Reordered badges across the root and subcrate READMEs (`fy-refine`, `fy-refine-core`, `fy-refine-macro`) into a consistent four-group layout with Codecov coverage badges, and centered the Star History & download trend SVG at full container width.
- **Codecov OIDC & Automated Release Workflow**: Added tokenless `codecov/codecov-action@v5` OIDC reporting in CI, added tag-triggered bilingual GitHub Release creation chained with `star-history` chart refreshes, and upgraded `fy-starchart` to `v0.1.1`.

## [0.2.0] - 2026-12-26

`0.2.0` is a comprehensive architectural overhaul designed for long-term evolution: the core contracts, derive macros, and facade crate have been redesigned around **dual-axis orthogonal peeling**, a **physically pure observation view firewall**, **lossless bidirectional exact proofs**, and **white-box pure stream and exhaustive enum-matching combinators**.

### Architectural Overhaul & Breaking Changes

- **Dual-axis orthogonal peeling and view firewall (`HasBase` × `HasView`)**:
  - Replaced the `0.1.0` `SafeValue` / `SafeFunction` / `SafeEq` / `SafeOrd` / `SafeDrop` / `SafeClone` hierarchy with dual-axis peeling (`IsBase` / `HasBase` × `HasView`) and dual-layer symmetric purity contracts (`BaseFunc` / `BaseEq` / `BaseOrd` / `BaseHash` × `PureFunc` / `PureEq` / `PureOrd` / `PureHash` / `PureDrop` / `PureClone` / `PureBorrow` / `PureToOwned`);
  - Introduced dedicated physically pure observation views for containers and slices (`SliceView`, `ArrayView`, `TupleView`, `OptionView`, `ResultView`, `DequeView`, `BTreeMapView`, `BTreeSetView`, `HashMapView`, `HashSetView`, `PathView`, etc.), completely isolating `UnsafeCell`, capacity, segmented buffer layout, hash bucket order, reference counts, and `Cow` discriminants;
  - Enforced `T: ?Sized + HasView` and `P: PredOnView<T>` directly on `Subset<P, T>`, removed `Deref` / `DerefMut`, blocked implicit `CoerceUnsized` and predicate covariance, and introduced `try_from_{val,ref,mut}`, `try_prove_{val,ref,mut}`, and the systematic `promise_*` promise-rewriting methods.
- **Three-tier canonical float refinements replacing `NotNaNF32` / `FiniteF32`**:
  - Added canonical total-ordered floats `CanonicalF32` / `CanonicalF64` (excluding both `NaN` and `-0.0`), finite rational floats `RationalF32` / `RationalF64`, and exact integer floats `IntegerF32` / `IntegerF64`, monotonically inherited across arbitrarily nested `Subset` layers via `HasCanonical*` / `HasRational*` / `HasInteger*`;
  - Added compile-time validated bit-pattern literal carriers `CanonicalF32Bits` / `CanonicalF64Bits`.
- **Workspace layout and facade reorganization**:
  - Moved the facade crate to `crates/facade` (published as `fy-refine`) with `std` and `macros` enabled by default, while `fy-refine-core` remains pure `no_std` by default;
  - Reorganized top-level modules into `pure`, `subset`, and `func`, and exposed a high-frequency `prelude` plus flat declarative combinator macros `and_fork!`, `or_fork!`, `then!`, and `and_then!`.
- **MSRV and toolchain requirements**:
  - Removed the experimental `0.1.0` `nightly` feature; the workspace now builds entirely on stable Rust with an MSRV of **Rust 1.88.0** (Edition 2024).

### Added

- **Lossless bidirectional exact proofs (`subset::exact`)**:
  - Added `Proof<P, T, M>`, `CheckErr<P, T, M>`, and the `Val` / `Ref` / `Mut` three-mode exact evaluation protocol;
  - Added exact branch decomposition (`OrBranch`, `AndSplit`, `AndFirstSplit`, `OptBranch`, `ResBranch`, `ArmBranch`, `XorBranch`, `IffBranch`, `BranchSplit`) for short-circuit conjunction, disjunction, dependent refinement, variant matching, exclusive-or, and biconditional predicates.
- **Compile-time exhaustive enum variant protocol and matching combinators (`pure::variant`, `func::branch`)**:
  - Added an order-independent variant list and matching engine (`Match`, `MatchOnly`, `MatchExcept`, `On`, `OnCheck`, `Wild`, `IsVariant`, `UnwrapVariant`, `Inject`) statically verified to be exhaustive and duplicate-free;
  - Added built-in variant protocols for common standard library enums (`Option`, `Result`, `bool`, `Ordering`, `ControlFlow`, `Bound`, `Poll`, `FpCategory`, `IpAddr`, `SocketAddr`, `IfBranch`) along with ergonomic `Option` / `Result` combinators.
- **`no_std` zero-allocation pure iterators and stream combinators (`pure::iter`, `func::iter`)**:
  - Added pure stream sources (`Elems`, `Bytes`, `Chars`, `SplitByte`, `SplitChar`) and stream combinators (`IterAll`, `IterAny`, `IterCount`, `IterFirst`, `IterLast`, `IterNth`, `IterFilter`, `IterMap`, `IterEnumerate`, `IterTake`, `IterSkip`, `IterTakeWhile`, `IterSkipWhile`, `IterZip`, `IterWindows2`, `IterPairs`, `IterAllDistinct`, `IterIsSortedBy`, `IterFold`), enabling complex nested grammars such as BCP 47 language tags with zero handwritten `unsafe`.
- **Symmetric four-state intervals and white-box char/path/collection combinators**:
  - Added `InRange{Closed,Open}{Closed,Open}` and `LenInRange*`, refactoring ASCII byte/char predicates into transparent interval aliases; added `NoAsciiUppercase` / `NoAsciiLowercase`, `NoUnicodeUppercase` / `NoUnicodeLowercase`, Unicode character properties, ASCII case-insensitive comparisons, pure lexical `Path` combinators, and `ContainsKey` / `GetByKey` collection lookups;
  - Added statically bounds-checked indexing `Index<I>`, fallible indexing `TryIndex<I>`, and 12-tuple projection `Proj<0..12>`.
- **Six zero-`unsafe` procedural derive macros (`fy-refine-macro`)**:
  - Added `PureView`, `PureDrop`, `PureClone`, `PureEq`, `PureOrd`, and `PureHash` derive macros supporting named structs, tuple structs, unit structs, and arbitrary enums, with `#[refine(opaque)]`, `#[refine(crate = ...)]`, `#[refine(view = ...)]`, `#[refine(module = ...)]`, and `#[refine(no_by_val)]`;
  - Statically rejects unisolated interior-mutable fields, custom `Drop` / `Clone` implementations, `#[repr(packed)]`, and `union` definitions at compile time.

### Changed & Hardened

- Hardened `PureClone: Clone + PureDrop` and `PureToOwned` (`Owned: PureDrop`), sealing all parameterized internal interfaces against external bypasses;
- Aligned minimum dependency bounds for `no_std + alloc + serde` (optional `serde >= 1.0.99` in `fy-refine-core`) and configured `docs.rs` feature badges (`doc_cfg`);
- Established a multi-dimensional CI matrix covering `stable` (bare-metal `thumbv7m-none-eabi`, `cargo-hack` full feature powerset, 90% line-coverage gate, and packaging verification), `windows`, MSRV `1.88.0`, Miri strict provenance & alignment checks, PR-incremental `cargo-mutants`, and nightly `docs.rs` builds.

## [0.1.0] - 2026-11-23

- Initial public release: `Subset<P, T>`, `SafeValue` / `SafeFunction` / `SafeEq` / `SafeOrd` / `SafeDrop` / `SafeClone` contracts, core combinators, `NotNaNF32/64` and `FiniteF32/64`, optional `serde` and experimental `nightly` support, and initial derive macros.
