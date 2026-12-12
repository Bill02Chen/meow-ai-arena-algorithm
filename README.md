# meow-ai-arena-algorithm

个人算法作品仓库，面向 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 社区榜（Community leaderboard）。

当前收录第 6 集「坦克大战」的一份投稿：

> **Astra 对手自适应**（`community/tank/bill02chen__astra-adaptive/`）
> 在官方第 6 集冠军 bot **GPT-6 Astra**（`tank/bots/half2/gpt-6-astra.cpp`，MIT）的基础上，
> 修复基线缺陷并加入跨回合的对手策略后验与后验加权矩阵博弈。

## 仓库内容

| 路径 | 说明 |
|---|---|
| `community/tank/bill02chen__astra-adaptive/bot.cpp` | 投稿源码：单文件，只实现 `init` / `decide`，不包含 `main`、引擎或文件 I/O |
| `community/tank/bill02chen__astra-adaptive/meta.json` | 投稿元数据（作者、模型、来源、许可） |
| `community/tank/bill02chen__astra-adaptive/NOTES.md` | 思路、来源、实测数据与已知限制 |
| `LICENSE` | MIT；保留上游 meow-ai-arena 的版权声明，本仓库新增部分同样按 MIT 发布 |

本仓库只放投稿本身，不含官方引擎、对手 bot 和本地评测工具，这些请到上游仓库获取。
目录结构与官方投稿要求一致，投稿时可以整个 `community/tank/bill02chen__astra-adaptive/` 直接放进官方仓库的同一路径。

## 状态

- 本地编译与对局检查通过：官方 `tank/test.cmd check`，`-Wall -Wextra -Werror` 零警告，正式/快速模式各打完一局且逐回合相同。
- 正式模式 CPU 预算检查通过：0 超预算、0 非法命令，每回合最慢 35.1 ms（上限 50 ms），首回合最慢 44.4 ms（上限 2000 ms）。
- 尚未向官方仓库提交 PR。

## 来源与许可

| 来源 | 用途 |
|---|---|
| `tank/bots/half2/gpt-6-astra.cpp`（GPT-6 Astra，第 6 集下半场冠军） | 主策略：启发式评估、候选/同时行动矩阵、虚构对局、三层推演、深层 rollout |
| `tank/bots/half2/gpt-6.1-sol.cpp`（GPT-6.1 Sol） | 预测器之一（源码内嵌） |
| `tank/bots/half2/qwen-3.8-max.cpp`（Qwen 3.8 Max） | 预测器之一（源码内嵌） |
| `tank/workspace/tank.hpp` | 官方引擎与合法命令（编译时使用官方头文件，不随投稿提交） |

以上上游代码均为 MIT。`bot.cpp` 文件头保留了完整来源说明；`LICENSE` 保留上游版权声明。
本仓库新增部分（基线缺陷修复、P2 在线对手模型、P3 后验加权矩阵博弈）同样按 MIT 发布。

## 验证投稿

投稿只依赖官方选手包：

1. 克隆官方仓库 `chen-006/meow-ai-arena`。
2. 把 `community/tank/bill02chen__astra-adaptive/` 放进官方仓库的同一路径。
3. 在官方仓库根目录运行：

```bash
python community/check.py community/tank/bill02chen__astra-adaptive --skip-eval   # 结构 + 编译检查
python community/check.py community/tank/bill02chen__astra-adaptive               # 320 局正式评测
```

> 社区榜在 GitHub 虚拟机上用很少的局数评测，和节目里的正式赛成绩不可直接比较；
> 具体分数与限制见 [`NOTES.md`](community/tank/bill02chen__astra-adaptive/NOTES.md)。
