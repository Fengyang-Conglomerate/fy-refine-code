# fy-refine

[English](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/README.md) | 简体中文

[![Crates.io](https://img.shields.io/crates/v/fy-refine.svg)](https://crates.io/crates/fy-refine)
[![docs.rs](https://img.shields.io/docsrs/fy-refine)](https://docs.rs/fy-refine)
[![Downloads](https://img.shields.io/crates/d/fy-refine.svg)](https://crates.io/crates/fy-refine)
[![CI](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fengyang-Conglomerate/fy-refine-code/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code/graph/badge.svg)](https://codecov.io/gh/Fengyang-Conglomerate/fy-refine-code)
[![MSRV](https://img.shields.io/badge/MSRV-1.88%2B%20(Edition%202024)-orange?logo=rust)](https://blog.rust-lang.org/)
[![no_std](https://img.shields.io/badge/no__std-supported-brightgreen)](https://docs.rs/fy-refine)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT)
[![GitHub Stars](https://img.shields.io/github/stars/Fengyang-Conglomerate/fy-refine-code?style=flat&logo=github)](https://github.com/Fengyang-Conglomerate/fy-refine-code)

**在系统边界做一次受检构造，把不变量证明编码进类型系统；进入业务逻辑后，以零运行时开销的 `#[repr(transparent)]` 静态约束替代重复检查、防御性 `unwrap()` 与手写 `unsafe`。**

---

## 一图看懂核心架构

### 1. 双轴正交剥壳 × 纯观察视图防火墙

![双轴正交剥壳与纯观察视图防火墙](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/main/assets/dual-axis-firewall.zh-CN.svg)

### 2. 无信息损失双向精确证明流

![无信息损失双向精确证明流](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/main/assets/exact-proof-flow.zh-CN.svg)

### 3. 三层规范浮点阶梯与无穷单调继承

![三层规范浮点精化阶梯与无穷多层单调继承](https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/main/assets/float-lattice.zh-CN.svg)

---

## 能力全景速览

| 维度 | 核心原语 / 宏 | 关键静态保障 |
| :--- | :--- | :--- |
| **透明精化载体与零拷贝转换** | `Subset<P, T>`、`try_from_{val,ref,mut}`、`try_prove_{val,ref,mut}`、`DecideLeaf` / `EvidenceLeaf<E>` / `ElemWitness`、`TransparentCast` / `TransparentBiject` / `Cast`、`Subset::slice_as_inner`、`AllElems` / `AllBytes` 互转、`promise_*`、`to_owned_subset`、`{first,last}_inner` | `#[repr(transparent)]` 0 字节开销、支持 DST（`str`/`[T]`）、自定义无 `Clone` 结构化诊断证据、量词下标见证、零拷贝切片/数组/`Vec`/`Box`/`Rc`/`Arc` 承诺宽化与同构互转、零重检 `ToOwned` / `Cow`、泛型 `Borrow`、无 `Deref` 退化 |
| **双层纯度契约** | `Base{Func,Eq,Ord,Hash}` × `Pure{Func,Eq,Ord,Hash,Drop,Clone,Borrow,ToOwned}` | 突破非 `#[fundamental]` 孤儿规则，内置 `12×12` 整数跨底座精确比较 |
| **区间与比较** | `InRange{Closed,Open}{Closed,Open}`、`LenInRange*`、`Eq{Byte,Char}`、`Ne{Byte,Char}`、`Cmp{Ref,0}` | 对称四态开闭区间、严格互补取反与全透明白盒区间组合 |
| **依赖精化与穷尽匹配** | `AndThen`、`RefineIf`、`Match` / `MatchOnly` / `MatchExcept`、`Index<I>`、`IndexFromEnd<I>`、`IndexLast`、`UnwrapVariant` | 前置证明解锁正/倒序零分支访问；枚举分支顺序无关且编译期证明完备无遗漏 |
| **零分配纯流与切分** | `Elems` / `Bytes` / `Chars` / `SplitByte` / `SplitChar` / `SplitOnce*` + `Iter{All,Any,SplitBefore,Count*,AllDistinct,IsSortedBy,...}` | 纯 `no_std` 零堆分配，零手写 `unsafe` 表达前瞻分块文法与去重规则 |
| **扁平宏、常量宏与派生宏** | `and_fork!`、`or_fork!`、`then!`、`and_then!`、`define_const_{str,val}!`；`#[derive(PureView, PureDrop, PureClone, PureEq, PureOrd, PureHash)]` | 扁平宏零新增类型、原生接入精确证明；派生宏支持 `#[refine(opaque)]` 与跨载体 `#[refine(cross_carrier)]` |

---

## 快速上手

### 依赖精化与精确错误路径拆解

```rust
use fy_refine::prelude::*;

type NonEmptyPosEvenHead = and_then!(IsNonEmpty, then!(Index<0>, Gt0), then!(Index<0>, IsEven));

let ok = Subset::<NonEmptyPosEvenHead, [i32]>::try_from_ref(&[8, -1][..]).expect("valid");
assert_eq!(ok.as_inner()[0], 8);

// 短路失败无损保留前置事实：已证非空且首元素 > 0，仅第 3 步奇偶判定失败
let err = Subset::<NonEmptyPosEvenHead, [i32]>::try_from_ref(&[7, -1][..]).expect_err("odd head");
match err.into_branch() {
    OrBranch::Second(after_non_empty) => match after_non_empty.into_branch() {
        OrBranch::Second(gt0_and_odd) => assert_eq!(gt0_and_odd.as_inner()[0], 7),
        OrBranch::First(_) => panic!("expected step 3 failure"),
    },
    OrBranch::First(_) => panic!("expected non-empty slice"),
}
```

### 零 `unsafe` 派生宏、`opaque` 防火墙与穷尽枚举匹配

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

### `no_std` 纯流量词反例定位、零拷贝容器转换与规范浮点单调继承

```rust
use fy_refine::prelude::*;

type AllPosEven = AllElems<and_fork!(Gt0, IsEven)>;
let err = Subset::<AllPosEven, [i32]>::try_from_ref(&[2, 4, 7, 8][..]).expect_err("7 is odd");
assert_eq!(err.witness_index(), 2); // 直接定位第 3 个元素（下标 2）
assert!(matches!(err.into_witness().into_trace().into_branch(), OrBranch::Second(_)));

// 零拷贝切片/容器承诺宽化与脱壳（支持 const fn、Vec、Box/Rc/Arc 及 ?Sized DST）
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

## 工程实践与惯用模式

1. **`Has*View` + `Has*` 双层单调继承模式**：定义领域子集塔（如 `CanonicalF32` → `RationalF32` → `IntegerF32` 或自定义语言标签层级）时，在规范视图侧定义 `HasMyView`（递归覆盖 `Subset<P, C>`）供下游 `BaseFunc` / 谓词单调继承，在业务载体侧定义 `HasMy` 暴露安全扩展方法，使外层任意精化子集自动继承全部内层能力。
2. **`Copy` 类型与 `#[refine(opaque)]` 派生配套**：`#[derive(PureClone)]` 会同步生成标准库 `Clone` 与 `PureClone`，因此对 `Copy` 类型请写 `#[derive(Copy, PureDrop, PureClone)]` 而不要重复写 `Clone`；若类型包含 `#[refine(opaque)]` 字段，必须成套使用 `PureEq` / `PureOrd` / `PureHash`，切勿混用标准库 `PartialOrd` / `Hash` 以免破坏等价同余。
3. **`#[derive(PureView)]` 默认模块名与 `OptionView::as_view()`**：`PureView` 默认将结构体/枚举名转为 `snake_case` 生成字段或变体命名空间（若与现有标识符或关键字冲突，可通过 `#[refine(module = ...)]` 与 `#[refine(view = ...)]` 自定义）；在编写读取可选字段视图的底层代码时，优先使用 `OptionView::as_view()`（对应 `ResultView::as_view()`）安全透传内层纯观察视图。
4. **编译期 `const` 静态校验 + `from_*_unchecked` 双检模式**：若下游需要为常量字面量提供 `const fn` 构造器，可编写纯 `const fn` 校验逻辑并在断言通过后经 `Subset::from_ref_unchecked` / `from_val_unchecked` 零开销构造，同时在单元测试中对同批样本双检 `Subset::try_from_ref` 以确保编译期校验器与白盒谓词 100% 同源。
5. **面向终端用户的 `#[serde(deserialize_with)]` 诊断模式**：`Subset` 内置 `serde` 反序列化返回通用的精化失败消息；面向最终用户输出字段级友好诊断时，可在包装字段上使用 `#[serde(deserialize_with = "...")]`，内部调用 `Subset::try_prove_val` 并将 `CheckErr::into_branch()` 映射为结构化领域错误。

---

## 安装与特性矩阵

```toml
# 默认配置（std + macros）
[dependencies]
fy-refine = "0.5"

# 纯 no_std + 派生宏 + 受检 serde
# fy-refine = { version = "0.5", default-features = false, features = ["macros", "serde"] }
```

### 特性矩阵

| 特性 | `fy-refine` | `fy-refine-core` | 说明 |
| :--- | :---: | :---: | :--- |
| `std` | 默认 ✓ | 可选 | 启用标准库容器（`HashMap`、`HashSet`、`Path`、`OsStr` 等），自动隐含 `alloc` |
| `alloc` | 可选（`std` 隐含） | 可选 | 启用堆分配容器（`Box`、`Vec`、`String`、`VecDeque`、`BTree*`、`Rc`、`Arc`、`Cow`）与 `PureToOwned` |
| `serde` | 可选 | 可选 | 为 `Subset<P, T>` 与借用 DST（`&'de Subset<P, str>` / `[u8]`）提供透明序列化与受检反序列化 |
| `macros` | 默认 ✓ | — | 重导出 `fy-refine-macro` 的六个零 `unsafe` 派生宏 |

### 工作区包结构

| Crate | 路径 | 定位 |
| :--- | :--- | :--- |
| **`fy-refine`** | `crates/facade` | 统一门面包（**推荐入口**）：聚合重导出 `pure` / `subset` / `func` / `prelude`、根路径纯度特征、扁平宏、常量宏与可选派生宏 |
| **`fy-refine-core`** | `crates/core` | 最小依赖内核（默认纯 `no_std`，0 强制依赖）：载体、视图防火墙、精确证明与白盒算子 |
| **`fy-refine-macro`** | `crates/macro` | 派生过程宏：`PureView` / `PureDrop` / `PureClone` / `PureEq` / `PureOrd` / `PureHash` |

---

## Star 历史与下载趋势

> 下图中的 `crates.io` 曲线汇总统计工作区三包（`fy-refine`、`fy-refine-core`、`fy-refine-macro`）的累计总下载量，页首 `Downloads` 徽章展示门面包 `fy-refine` 单包下载量。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/star-history/charts/star-chart.zh-CN.dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/star-history/charts/star-chart.zh-CN.light.svg" />
    <img alt="fy-refine Star 历史与 crates.io 下载趋势" width="100%" src="https://raw.githubusercontent.com/Fengyang-Conglomerate/fy-refine-code/star-history/charts/star-chart.zh-CN.light.svg" />
  </picture>
</p>

---

## 许可证

双许可协议，任选其一：[Apache-2.0](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-APACHE) 或 [MIT](https://github.com/Fengyang-Conglomerate/fy-refine-code/blob/main/LICENSE-MIT)。
