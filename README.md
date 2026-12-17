# meow-ai-arena-algorithm

个人算法作品仓库，面向 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 社区榜（Community leaderboard）。

本仓库保留第 6 集「坦克大战」的两份投稿：**V4 Siamese NNUE + PUCT** 为当前版本，**V2 Tactical** 为保留的早期版本。

## V4（当前）：V4 Siamese NNUE + PUCT

目录：`community/tank/bill02chen__v4-nnue-puct/`

单文件自训稀疏 Siamese NNUE + 分车 PUCT：1408 维视角对称特征、int8/Base85 权重、六车异步 PUCT 与离线自对弈训练。

在官方仓库中运行 `tank/challenge.py --require-cpu`（正式模式，种子 1001 起，每张图换边）的记录：

- 默认 320 局：**320-0-0**，实力值 **+909.2**（放进 14 位正式 AI 中第 1 / 15 名）。
- `--full` 1280 局：**1272-0-8**，实力值 **+1028.8**（第 1 / 15 名）。

搜索按 CPU 预算停止，重复运行可能有小幅波动；以上是作者自测结果，不是社区榜官方成绩。思路、来源和限制见该目录的 `NOTES.md`。

## V2（保留）：V2 Tactical

目录：`community/tank/bill02chen__v2-tactical/`

早期投稿：战术搜索 + 在独立命名空间内嵌 8 份官方/基准 bot 源码与 sparring 策略改造副本，用于在线对手预测。来源、细节和实测数字见该目录的 `NOTES.md`。

## 仓库内容

| 路径 | 说明 |
|---|---|
| `community/tank/bill02chen__v4-nnue-puct/` | 当前投稿（V4）：`bot.cpp`、`meta.json`、`NOTES.md` |
| `community/tank/bill02chen__v2-tactical/` | 保留的早期投稿（V2）：`bot.cpp`、`meta.json`、`NOTES.md` |
| `source/v3/` | V4 的拆分源码与单文件打包脚本；说明见 `source/v3/README.md` |
| `source/v2/` | V2 的拆分源码与测试；说明见 `source/v2/README.md` |
| `LICENSE` | MIT；保留上游 meow-ai-arena 的版权声明，本仓库新增部分同样按 MIT 发布 |

两个投稿目录都符合官方目录结构；投稿时可把对应目录直接放进官方仓库的同一路径。

## 验证

V4 在官方仓库 `chen-006/meow-ai-arena` 中通过 `python community/check.py community/tank/bill02chen__v4-nnue-puct --skip-eval` 的结构与编译检查，`-std=c++20 -O2 -Wall -Wextra -Werror` 零警告；正式模式 320 局与 1280 局挑战无故障、无超预算。

投稿只依赖官方仓库的选手包：

1. 克隆官方仓库 `chen-006/meow-ai-arena`。
2. 把对应投稿目录放进官方仓库的 `community/tank/` 下。
3. 在官方仓库根目录运行：

```bash
python community/check.py community/tank/bill02chen__v4-nnue-puct --skip-eval   # 结构 + 编译检查
python community/check.py community/tank/bill02chen__v4-nnue-puct               # 320 局正式评测
```

## 来源与许可

| 来源 | 用途 |
|---|---|
| 官方仓库的 `tank/workspace/tank.hpp`（MIT） | 规则、状态、合法命令与结算引擎；编译时使用，不随投稿提交 |
| 官方仓库的 `tank/tournament/sparring.cpp`（MIT） | V4 的分车 PUCT 搜索骨架：约 7 段 PUCT 选招、模拟/根选择、友伤过滤代码与 sparring 相同或近似（合计约 300 个词法单元，最长约 60 个），另有一段约 35 个词法单元的换座位/旋转循环；详见 V4 的 `NOTES.md` |
| 社区 `NNUE Vanguard` 系公开说明 | V4 的架构思路参考：稀疏特征 NNUE、分车 PUCT、搜索访问蒸馏、QAT 等；未复制社区源码或权重 |

- V4 **没有内嵌完整官方或社区 bot，没有复制对手权重，没有在线对手预测**。
- V2 内嵌 9 份官方/参照策略源码做在线预测；其来源与 MIT 许可见 `community/tank/bill02chen__v2-tactical/NOTES.md`。
- 本仓库新增部分同样按 MIT 发布。本稿由人机协作完成：DeepSeek V4.1 Flash（DeepSeek Harness）与 Gemini 4 Neon（Google Antigravity）。

> 社区榜在 GitHub 虚拟机上用少量局数评测，与这里的自测分数不能直接比较；具体分数与限制见 [`community/tank/bill02chen__v4-nnue-puct/NOTES.md`](community/tank/bill02chen__v4-nnue-puct/NOTES.md)。
