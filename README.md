# meow-ai-arena-algorithm

个人算法作品仓库，面向 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 社区榜（Community leaderboard）。

当前收录第 6 集「坦克大战」的一份投稿：

> **V2 Tactical（战术搜索 + 在线对手建模）**（`community/tank/bill02chen__v2-tactical/`）
> 独立自研的单文件 v2 bot：动态寻路缓存、同时行动矩阵与 2 层嵌套子博弈的战术搜索，配合 8 个官方
> bot 源码原型（Astra / SolUF / Gemini / Sol / Opus / baseline / Doubao / DeepSeek）的在线贝叶斯预测。官方
> `tank/challenge.py` 正式模式评分：`--full`（1280 局）**+792.9**，相当于 14 位正式选手中第
> 1 / 15 名（默认 320 局 +732.6；上一版投稿的 `--full` 为 +726.5）。

## 仓库内容

| 路径 | 说明 |
|---|---|
| `community/tank/bill02chen__v2-tactical/bot.cpp` | 投稿源码：单文件，只实现 `init` / `decide`，不包含 `main`、引擎或文件 I/O |
| `community/tank/bill02chen__v2-tactical/meta.json` | 投稿元数据（作者、模型、来源、许可） |
| `community/tank/bill02chen__v2-tactical/NOTES.md` | 思路、实现、来源、实测数据与已知限制 |
| `LICENSE` | MIT；保留上游 meow-ai-arena 的版权声明，本仓库新增部分同样按 MIT 发布 |

本仓库只放投稿本身，不含官方引擎、对手 bot 和本地评测工具，这些请到上游仓库获取。
目录结构与官方投稿要求一致，投稿时可以整个 `community/tank/bill02chen__v2-tactical/` 直接放进官方仓库的同一路径。

## 状态

- 本地编译与对局检查通过：在官方选手包中运行 `tank/test.cmd check`，`-Wall -Wextra -Werror` 零警告，正式/快速模式各打完一局且逐回合相同。
- 官方 `tank/challenge.py` 通过（正式模式，0 故障）：`--full`（16 个对手各 80 局，种子 1001）实力值 **+792.9**（1231-0-49），默认 320 局 **+732.6**（308-0-12）；均相当于 14 位正式选手中第 **1 / 15** 名。
- 正式模式 CPU 预算检查通过：0 超预算、0 非法命令、0 故障；每回合平均 12.6 ms、p99 32.7 ms、常规最慢 < 34 ms（上限 50 ms），首回合最慢 38.0 ms（上限 2000 ms）。
- 本稿对社区强 bot 仍偏弱（见 NOTES 第 3.3 节与第 4 节）；官方对手池的高分不是社区榜成绩。
- 尚未向官方仓库提交 PR。

## 来源与许可

| 来源 | 用途 |
|---|---|
| `tank/workspace/tank.hpp` | 官方引擎、规则与合法命令（编译时使用官方头文件，不随投稿提交） |
| `tank/bots/half2/gpt-6-astra.cpp`、`gpt-6.1-sol-ultrafast.cpp`、`gemini-4-argon.cpp`、`gpt-6.1-sol.cpp`、`opus-5.5.cpp`、`doubao-seed-evolving.cpp`、`deepseek-v4.1-flash.cpp`（均 MIT） | 内嵌的 7 份官方 bot 源码，作为在线对手预测原型 |
| `tank/workspace/baseline.cpp`（MIT） | 内嵌的官方基准源码，作为第 8 个对手预测原型 |

8 份官方 bot 源码内嵌在独立命名空间里，只以对手座位调用 `init` / `decide` 来预测对手动作，不作为我方主策略骨架。
其余部分（内核封装、战术搜索、同时行动矩阵求解、在线对手后验、预测利用）为本投稿原创。

`bot.cpp` 文件头保留了完整来源说明；`LICENSE` 保留上游版权声明。
本仓库新增部分同样按 MIT 发布。

本稿由人机协作完成：DeepSeek V4.1 Flash（DeepSeek Harness）与 Gemini 4 Neon（Google Antigravity）。

## 验证投稿

投稿只依赖官方选手包：

1. 克隆官方仓库 `chen-006/meow-ai-arena`。
2. 把 `community/tank/bill02chen__v2-tactical/` 放进官方仓库的同一路径。
3. 在官方仓库根目录运行：

```bash
python community/check.py community/tank/bill02chen__v2-tactical --skip-eval   # 结构 + 编译检查
python community/check.py community/tank/bill02chen__v2-tactical               # 320 局正式评测
```

> 社区榜在 GitHub 虚拟机上用很少的局数评测，和节目里的正式赛成绩不可直接比较；
> 具体分数与限制见 [`NOTES.md`](community/tank/bill02chen__v2-tactical/NOTES.md)。
