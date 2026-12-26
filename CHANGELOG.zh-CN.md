# 更新日志

[English](CHANGELOG.md) | 简体中文

本文件记录 `fy-refine` 工作区（`fy-refine`、`fy-refine-core`、`fy-refine-macro`）各版本的重要变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本 2.0.0](https://semver.org/lang/zh-CN/)。

## [0.2.2] - 2026-12-26

### 改进

- **升级图表工作流并消除推送竞争**：将 `star-history.yml` 与 `release.yml` 中的 `fy-starchart` 升级至 `v0.1.2`（恢复静态 SVG 渲染器终态完整可见性、还原 `v0.1.0` 真实发布时间轴位置并启用单二进制缓存），两处工作流统一接入 `star-history` 并发组（`cancel-in-progress: false`）防止推送竞争。
- **补充下载统计口径说明**：在 README 趋势图小节明确标注图表统计工作区三包总下载量与页首门面包单包下载量徽章的口径差异。

## [0.2.1] - 2026-12-26

### 改进

- **README 徽章与图表排版统一**：按“包与文档 → CI 与覆盖率 → 兼容与形态 → 协议与社区”四组规范重排根 README 与子包（`fy-refine-core`、`fy-refine-macro`）徽章并接入 Codecov 覆盖率徽章；Star 历史与下载趋势 SVG 改为居中自适应宽度呈现。
- **CI 覆盖率上报与自动发版联动**：在公开仓 CI 中新增 `codecov/codecov-action@v5` OIDC 无密覆盖率上报；新增 `v*` 标签触发的自动双语 GitHub Release 与 `star-history` 图表刷新工作流，并将 `fy-starchart` Action 升级至 `v0.1.1`。

## [0.2.0] - 2026-12-26

`0.2.0` 是面向长期演进的全面架构重构版本：围绕**双轴正交剥壳**、**物理纯观察视图防火墙**、**无信息损失双向精确证明**与**白盒纯流/穷尽匹配算子**重写了核心契约、宏与门面包。

### 架构重构与破坏性变更

- **双轴正交剥壳与视图防火墙（`HasBase` × `HasView`）**：
  - 将 `0.1.0` 的 `SafeValue` / `SafeFunction` / `SafeEq` / `SafeOrd` / `SafeDrop` / `SafeClone` 体系重构为双轴剥壳（`IsBase` / `HasBase` × `HasView`）与双层对称纯度协议（`BaseFunc` / `BaseEq` / `BaseOrd` / `BaseHash` × `PureFunc` / `PureEq` / `PureOrd` / `PureHash` / `PureDrop` / `PureClone` / `PureBorrow` / `PureToOwned`）；
  - 为容器与切片引入专用物理纯观察视图（`SliceView`、`ArrayView`、`TupleView`、`OptionView`、`ResultView`、`DequeView`、`BTreeMapView`、`BTreeSetView`、`HashMapView`、`HashSetView`、`PathView` 等），彻底屏蔽 `UnsafeCell`、容量、分段布局、哈希桶序、引用计数与 `Cow` 判别式；
  - `Subset<P, T>` 在结构体定义处静态约束 `T: ?Sized + HasView` 与 `P: PredOnView<T>`，取消 `Deref` / `DerefMut` 并阻断隐式 `CoerceUnsized` 与谓词协变，新增 `try_from_{val,ref,mut}`、`try_prove_{val,ref,mut}` 与系统化的 `promise_*` 承诺改写方法族。
- **三层规范浮点精化替代原 `NotNaNF32` / `FiniteF32`**：
  - 引入单表示严格全序浮点 `CanonicalF32` / `CanonicalF64`（同时排除 `NaN` 与 `-0.0`）、有限有理浮点 `RationalF32` / `RationalF64` 与数学整数浮点 `IntegerF32` / `IntegerF64`，并经 `HasCanonical*` / `HasRational*` / `HasInteger*` 向无穷多层外层 `Subset` 单调继承；
  - 新增编译期安全位模式字面量载体 `CanonicalF32Bits` / `CanonicalF64Bits`。
- **工作区结构与门面包重组**：
  - 门面包目录整理为 `crates/facade`（包名仍为 `fy-refine`），默认开启 `std` 与 `macros` 特性；`fy-refine-core` 默认保持纯 `no_std`；
  - 模块顶层重新划分为 `pure`、`subset`、`func` 三大职责域，并在门面包提供高频 `prelude` 与扁平声明宏 `and_fork!`、`or_fork!`、`then!`、`and_then!`。
- **MSRV 与工具链要求**：
  - 移除 `0.1.0` 的实验性 `nightly` 特性，全库全面收敛至稳定版 Rust，最低支持版本（MSRV）提升至 **Rust 1.88.0**（Edition 2024）。

### 新增

- **无信息损失双向精确证明（`subset::exact`）**：
  - 引入 `Proof<P, T, M>`、`CheckErr<P, T, M>` 与 `Val` / `Ref` / `Mut` 三模式精确求值协议；
  - 为短路合取、短路析取、依赖精化、分支匹配、互斥异或、等价双蕴含等复合谓词提供精确分支拆解（`OrBranch`、`AndSplit`、`AndFirstSplit`、`OptBranch`、`ResBranch`、`ArmBranch`、`XorBranch`、`IffBranch`、`BranchSplit`）。
- **编译期穷尽枚举变体协议与匹配算子（`pure::variant`、`func::branch`）**：
  - 引入与声明顺序无关、编译期证明穷尽且无重复的变体列表与匹配引擎（`Match`、`MatchOnly`、`MatchExcept`、`On`、`OnCheck`、`Wild`、`IsVariant`、`UnwrapVariant`、`Inject`）；
  - 内置标准库高频枚举协议（`Option`、`Result`、`bool`、`Ordering`、`ControlFlow`、`Bound`、`Poll`、`FpCategory`、`IpAddr`、`SocketAddr`、`IfBranch`）与 `Option` / `Result` 轻量语法糖。
- **`no_std` 零分配纯迭代器与流算子（`pure::iter`、`func::iter`）**：
  - 新增 `Elems`、`Bytes`、`Chars`、`SplitByte`、`SplitChar` 纯流源及 `IterAll`、`IterAny`、`IterCount`、`IterFirst`、`IterLast`、`IterNth`、`IterFilter`、`IterMap`、`IterEnumerate`、`IterTake`、`IterSkip`、`IterTakeWhile`、`IterSkipWhile`、`IterZip`、`IterWindows2`、`IterPairs`、`IterAllDistinct`、`IterIsSortedBy`、`IterFold` 等纯流算子，支持在零手写 `unsafe` 条件下完整表达 BCP 47 语言标签等复杂嵌套文法。
- **对称四态开闭区间与全白盒字符/路径/集合算子**：
  - 新增 `InRange{Closed,Open}{Closed,Open}` 与 `LenInRange*`，并将 ASCII 字节/字符分类重构为透明区间组合别名；新增 `NoAsciiUppercase` / `NoAsciiLowercase`、`NoUnicodeUppercase` / `NoUnicodeLowercase`、Unicode 字符属性、大小写不敏感 ASCII 比较、`Path` 纯词法算子与 `ContainsKey` / `GetByKey` 集合查找算子；
  - 新增定长索引 `Index<I>`（含编译期常量边界断言）与可失败索引 `TryIndex<I>`，以及 12 元组投影 `Proj<0..12>`。
- **六大零 `unsafe` 派生过程宏（`fy-refine-macro`）**：
  - 全新提供 `PureView`、`PureDrop`、`PureClone`、`PureEq`、`PureOrd`、`PureHash` 派生宏，支持命名结构体、元组结构体、单元结构体与任意枚举，支持 `#[refine(opaque)]`、`#[refine(crate = ...)]`、`#[refine(view = ...)]`、`#[refine(module = ...)]`、`#[refine(no_by_val)]`；
  - 编译期静态拦截非法内部可变字段、自定义 `Drop` / `Clone` 与 `#[repr(packed)]` / `union`。

### 改进与契约强化

- 闭环强化 `PureClone: Clone + PureDrop` 与 `PureToOwned`（`Owned: PureDrop`），封堵所有参数化密封接口的外部绕过路径；
- 对齐 `no_std + alloc + serde` 最小依赖下界（`fy-refine-core` 可选 `serde >= 1.0.99`），完善 `docs.rs` 特性标注（`doc_cfg`）；
- 建立覆盖 `stable`（裸机 `thumbv7m-none-eabi`、`cargo-hack` 全特性幂集、90% 行覆盖率门禁与打包完整性校验）、`windows`、MSRV `1.88.0`、Miri 严格来源与对齐检查、PR 增量 `cargo-mutants` 及 nightly `docs.rs` 的多维 CI 体系。

## [0.1.0] - 2026-11-23

- 首个公开发布版本：提供 `Subset<P, T>`、`SafeValue` / `SafeFunction` / `SafeEq` / `SafeOrd` / `SafeDrop` / `SafeClone` 契约、基础组合子、`NotNaNF32/64` 与 `FiniteF32/64`、可选 `serde` 与实验性 `nightly` 支持，以及初版派生宏。
