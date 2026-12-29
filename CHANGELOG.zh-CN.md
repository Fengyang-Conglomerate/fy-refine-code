# 更新日志

[English](CHANGELOG.md) | 简体中文

本文件记录 `fy-refine` 工作区（`fy-refine`、`fy-refine-core`、`fy-refine-macro`）各版本的重要变更。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本 2.0.0](https://semver.org/lang/zh-CN/)。

## [0.5.0] - 2026-12-29

`0.5.0` 聚焦内核职责纯化与两项核心能力升级：**剥离文本编码与字符分类**（回归下游专用文本库）、**引入带结构化证据的精确判定与构造性量词见证体系**，以及**新增支持 `?Sized` 的布局透明零拷贝转换抽象与元素级容器互转**。

### 破坏性变更（SemVer）

- **剥离编码与字符分类模块**：移除 `func::ascii`（`IsAscii*`、`NoAscii*`、`IsAsciiTrimmed`、`ToAscii*`、`EqIgnoreAsciiCase*` 等）与 `func::char`（`IsAscii*Char`、`IsUnicode*`、`NoUnicode*`、`IsTrimmed` 等），使 `fy-refine` 保持小而核心的精化基础设施定位，编码/字符域规则交由下游专用库承载。
  - 与编码无关的基础结构算子完整保留并归位：`BaseAsBytes` / `AsBytes` 迁移至 `func::slice`，`EqByte` / `NeByte` / `EqChar` / `NeChar` 迁移至 `func::cmp`（门面包 `prelude` 导出路径不变）；`Bytes` / `Chars` / `SplitByte` / `SplitChar` / `AllBytes` / `AllChars` / `AnyByte` / `AnyChar` 完整保留于 `func::iter`。
- **带证据叶谓词形态参数化与 `UnitTrace` 收紧**：
  - `LeafPred` 新增关联类型 `type Mode: LeafMode`（支持 `BoolLeaf` 与 `EvidenceLeaf<E>`），`LeafKind<M = BoolLeaf>` 同步参数化；实现 `AutoNot` 的单侧布尔叶谓词自动获得 `Mode = BoolLeaf`，手动成对的纯布尔 `LeafPred` 仅需补充 `type Mode = BoolLeaf;`；
  - `NoBranchTrace` 更名为 `UnitTrace`，仅对零字节唯一小纸条（`LeafTrace`、`EvidenceTrace<()>` 及纯 `AndTrace` 合取）实现，静态杜绝从裸 `Subset` 凭空伪造非 `()` 证据或量词下标；
  - `IterAll<P>` 与 `IterAny<P>` 升级为 `CompositeKind`（反向/正向分别产出携带下标与元素级子小纸条的 `ElemWitness<T>`）；
  - `TraceBranchState` 放宽为 `PureDrop + 'static`（不再强制 `Copy`），`Proof` / `CheckErr` 的非消费 `as_branch` / `promise_as_drop_{first,second}` 仅要求普通 `TraceOf<P>: Clone`（无需 `PureClone`），消费方法全线零 `Clone`。

### 新增

- **带证据精确判定与构造性量词见证（`subset::exact`）**：
  - 新增 `DecideLeaf<Input>`、`EvidenceLeaf<E>`、`EvidenceLeafMode`、`EvidenceTrace<E>`、`ElemWitness<T>` 与对偶翻转辅助 `flip_evidence`，允许变长解码（如 UTF-8 返回 `DecodeError { valid_up_to, error_len }`）在单趟 SIMD/SWAR 快路径中同时产出布尔判定与任意 `PureDrop + 'static`（无需 `Clone`）结构化证据；
  - 为 `Proof` 与 `CheckErr` 对称新增零 `Clone` 证据与量词见证提取方法族：`as_trace` / `into_trace` / `into_inner_and_trace` / `into_subset_and_trace`、`as_evidence` / `into_evidence` / `into_inner_and_evidence` / `into_subset_and_evidence`、`as_witness` / `into_witness` / `into_inner_and_witness` / `into_subset_and_witness` / `witness_index`，以及 `AndTrace::{as_parts, into_parts}` 与 `OrTrace::{as_branch, into_branch}`；
  - `IterAll<P>` 失败端与 `IterAny<P>` 成功端直接给出首个反例/命中元素的 0 起始下标及递归嵌套的元素级精确子小纸条（支持二维量词定位行列下标与内部带证据叶错误）。
- **零拷贝自视图切片访问（`pure::view`）**：
  - 新增 `SliceView<T>::as_slice(&self) -> &[T]` 与 `ArrayView<T, N>::{as_array, as_slice}`（静态约束 `T: HasView<View = T>`，物理拦截 `Cell<u8>` 与 `Vec<u8>`），为下游 `DecideLeaf` 解码器直通 SIMD/SWAR 字节切片扫描铺路。
- **布局透明零拷贝转换抽象（`subset::cast`）**：
  - 新增 `unsafe trait TransparentCast<Src: ?Sized>`、`unsafe trait TransparentBiject<Src: ?Sized>` 与统一分发器 `Cast<C>`（所有 `Sized` 路径内置编译期 `const { assert!(size_of == && align_of ==) }` 布局防火墙，`no_std` 定长切片/数组/单值方法均为 `const fn`，`as_ref` / `as_mut` / `boxed` / `rc` / `arc` 原生支持 `?Sized` DST，另提供 `vec` / `cow_slice` / `boxed_slice` / `rc_slice` / `arc_slice`）；
  - 直接为全部现有 `func::subset` 脱壳与承诺变换算子（`IntoInner`、`IntoBase`、`IntoProof`、`PromiseDrop*`、`PromiseRelaxOr*`、`PromiseSwap*`、`PromiseNest*`、`PromiseFlatten*`、`PromiseToAndThen`）、`Id`、`Then`（原生复用 `then!` 宏）、`MapSlice<C>`、`MapArray<C>` 与全称量词切片/数组算子（`Unwrap{Elem,Byte}{Slice,Array}` / `Wrap{Elem,Byte}{Slice,Array}`）实现零拷贝契约，一步支持 `[Subset<AndFork<P, Q>, T>] -> [Subset<P, T>]`、`Vec<Subset<...>> -> Vec<Subset<...>>`、`Box/Rc/Arc<Subset<..., str>> -> Box/Rc/Arc<Subset<..., str>>` 及下游 `#[repr(transparent)]` 新类型零样板复用。
- **元素级切片/数组/堆容器脱壳与 `AllElems` / `AllBytes` 双向同构（`subset::slice`）**：
  - 为 `Subset<P, T>` 新增 `slice_as_{inner,base}`、`array_{as,into}_{inner,base}`（`const fn`）、`alloc` 下的 `{vec,boxed_slice,rc_slice,arc_slice}_into_{inner,base}` 安全零拷贝脱壳，以及显式 `unsafe` 的可变脱壳与 `from_{slice,array,vec,boxed_slice,rc_slice,arc_slice}_*unchecked` 构造入口；
  - 为 `Subset<AllElems<P>, [T] / [T; N] / Vec<T> / Box<[T]> / Rc<[T]> / Arc<[T]>>` 与 `Subset<AllBytes<P>, [u8] / [u8; N] / Vec<u8> / Box<[u8]> / Rc<[u8]> / Arc<[u8]>>` 提供 100% 安全的双向零拷贝同构方法与 `From` 转换，同时为 `Subset<AllBytes<P>, str / String / CStr / CString>` 提供只读/消费字节切片提取（严守 UTF-8 与无内嵌 NUL 不变量）。

## [0.4.0] - 2026-12-27

### 破坏性变更（SemVer）

- **移除全部标准库左值反向 `PartialEq<Subset>` / `PartialOrd<Subset>` 实现**：不再为 `Option<T>`、`Result<T, E>`、整数/标量、元组、集合、智能指针及字符串/切片等标准库类型实现以 `Subset<P, R>` 为右值的反向比较，彻底消除链接 `fy-refine-core` 时对下游无关代码单实现类型推断与解引用强转（如 `Option<&str> == Some(&String)`、`u32 == 1u8.into()`、`&str < &String`）的全局污染。
  - 全部正向比较（`sub == raw`、`sub < raw`、`sub1 == sub2`、`sub1 < sub2`）、全部 `PureEq` / `PureOrd` 对称比较以及全部 `Borrow` / `PureBorrow` 零分配借用均完整保留。
  - 迁移方式：将 `raw == sub` / `raw < sub` 调整为对称写法 `sub == raw` / `sub > raw`（或 `raw == *sub.as_inner()`、`PureEq::pure_eq(&raw, &sub)`）。

## [0.3.0] - 2026-12-27

### 破坏性变更（SemVer）

- **ASCII 字节与 `char` 分类别名值/引用双态对称**：`func::ascii::IsAscii*` 与 `func::char::IsAscii*Char` 共 22 个白盒区间分类别名在各原子区间/等值叶分支中统一引入 `ByRef`（`StartsWithByte` / `EndsWithByte` 同步复用 `FirstByte` / `LastByte` 与 `EqByte`），原生同时支持按值 `u8`/`char`（可直接书写 `Then<ToAsciiLowercase, IsAsciiLowercase>`、`AllChars<IsAsciiAlphanumericChar>`、`Then<FirstChar, IsSomeAnd<IsAsciiDigitChar>>`）与共享引用 `&u8`/`&char`/`&Subset`，并保持完整 `Not<...>` 与精确证明拆解能力。
- **枚举 `PureHash` 声明索引稳定化**：`#[derive(PureHash)]` 对多变体枚举改为按变体声明索引（`usize`，与 `PureOrd` 声明序对齐）写入判别序号而非 `core::mem::discriminant`，消除不同载体单态化布局（如 `Entry<String>` 与 `Entry<&str>`）的哈希判别式差异。

### 新增

- **泛型 `Borrow` 一揽子覆盖与零重检 `ToOwned` / `Cow` 生态**：
  - 将 `Subset<P, T>` 向 `str`、`CStr`、`OsStr`、`Path`、`[Elem]`（通过内部密封切片等价根视图锚定防止 `Ord`/`Hash` 契约击穿）的 `Borrow` / `PureBorrow` 重构为面向定长载体的泛型一揽子实现，自动覆盖全部标准库容器、自定义 `no_std` 栈上字符串/切片载体与任意深度嵌套 `Subset`；
  - 新增向精化非定长视图 `Subset<P, str/[Elem]/CStr/OsStr/Path>` 以及 2 层/3 层及以上嵌套精化 DST 的 `Borrow` / `PureBorrow`（无需 `Elem: PureEq` 或 `Elem: HasView`，完整支持非 `Eq` 业务切片与弱等价 `Path`）；
  - 在 `alloc` 特性下新增 `Subset::to_owned_subset(&self)`，并为单层与两层精化 `str` / `[T]` / `CStr` / `OsStr` / `Path` 实现零重检且强异常安全的 `ToOwned`（容量充足时零分配原地复用缓冲区，不足时原子替换）与 `PureToOwned`，全面打通 `Cow<'_, Subset<P, ...>>`。
- **白盒流分块、计数与字符串切分原语**：
  - 新增零堆分配前瞻分组分块流算子 `IterSplitBefore<P>`（及其 `SplitBeforeIter` / `SplitBeforeChunkIter`，同时实现 `PureIter` 与 `PureIterClone`），以及 `IterCountEq<N>`..`IterCountGe<N>` 与四态对称区间 `IterCountInRange{Closed,Open}{Closed,Open}<LO, HI>`；
  - 新增按值与引用双兼容常量比较别名 `EqByte<B>` / `NeByte<B>` / `EqChar<C>` / `NeChar<C>`；
  - 新增 `O(1)` 首尾字节/字符观察算子 `FirstByte` / `LastByte` / `FirstChar` / `LastChar`、`StartsWithChar<C>` / `EndsWithChar<C>`、`O(1)` 首尾空白判定别名 `IsTrimmed`（Unicode）与 `IsAsciiTrimmed`（ASCII，兼容 `[u8]`），以及单遍单次分割算子 `SplitOnceByte<SEP>` / `RSplitOnceByte<SEP>` / `SplitOnceChar<SEP>` / `RSplitOnceChar<SEP>`。
- **倒序静态防越界下标与非空切片零分支首尾访问**：
  - 新增 `IndexFromEnd<const I: usize>` 与末元素别名 `IndexLast`（覆盖任意定长数组 `ArrayView` 并在 `HasNonEmptySlice` / `HasNonEmptyDeque` 上单调解锁 `IndexFromEnd<0>`）；
  - 引入密封透明连续切片载体标记 `RawSliceCarrier` 与非空连续切片/数组见证 `HasNonEmptyRawSlice`，为非空切片/向量/定长数组子集提供无需 `Elem: HasView` 的无分支访问方法 `Subset::first_inner` / `last_inner` / `split_first_inner` / `split_last_inner`，同时严守自定义封装结构体的字段隐私边界。
- **门面根路径导出、编译期常量声明宏与跨载体泛型比较派生**：
  - 门面包 `fy-refine` 根路径直接重导出 `PureClone`、`PureDrop`、`PureEq`、`PureOrd`、`PureHash` 特征，与同名派生宏在正交命名空间共存；
  - 新增一行声明宏 `define_const_str!` 与 `define_const_val!`（同时导出于 `fy-refine-core`、`func::constant`、`fy-refine` 根路径与 `prelude`，原生透传 `#[cfg(...)]` 条件编译属性并在空调用时编译期报错）；
  - 为 `#[derive(PureEq, PureOrd)]` 新增容器级 `#[refine(cross_carrier)]` 属性，自动为带泛型参数的自定义包装结构体与枚举生成跨载体 `BaseEq` / `PartialEq` / `BaseOrd` / `PartialOrd`（支持关联类型投影、默认泛型参数、原始标识符泛型、不变生命周期字段、忽略 `#[refine(opaque)]` 字段并保留同类型 `Eq` / `Ord`）。

### 改进

- **包元数据与文档一致性完善**：为工作区三包补充 `documentation = "https://docs.rs/<crate>"` 清单元数据；将 README 中的许可证链接与徽章跳转修正为绝对路径（兼容 crates.io 与 docs.rs 渲染）；修正特性矩阵中 `fy-refine` 的 `alloc` 特性表述（“可选（`std` 隐含）”）；在根 README 与门面文档补充五项工程实践与惯用模式指引。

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
