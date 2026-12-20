# meow-ai-arena-algorithm

个人算法作品仓库，面向 [meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 社区榜（Community leaderboard）。

本仓库现收录：

- 第 7 集「光轮对战」：**N-Tron**、**D-Tron**（均为 TRON 投稿）。
- 第 6 集「坦克大战」：**V4 Siamese NNUE + PUCT**（坦克当前版本）与 **V2 Tactical**（保留的早期版本）。

## N-Tron — 第 7 集「光轮对战」

目录：`community/tron/bill02chen__n-tron/`

基于社区 bot 折线 cutline（Naihe0，MIT）改写的单文件光轮 bot。1v1 使用迭代加深 Race 与 DuelField 估值，其核心 Race / DuelField / Chambers / PathPlanner 沿用本仓库既有 D-Tron（同样由 cutline 改写）的实现；多人局在二部闭包局部连通分量内使用双最近源精确预测、rival2 根节点联合分支、对手非自杀过滤（保留其本回合抢格击杀我方的应手），并以 Voronoi + 块割树寿命、紧致度、多对手接触/边界风险估值；完全隔离时使用 Chambers 与 PathPlanner 收官。

在官方 `tron/challenge.py --require-cpu`（正式模式，种子 5001 起）下本机重测：

- 默认 82 局（4 次重跑）：+230.8 / +294.9 / +308.4 / +275.3，均值 **+277.4 ± 33.9**；强对手榜参照 4 次均第 2 / 13。
- `--full` 328 局：**+326.2**（1v1 +505.2、4 人 +136.6、12 人 +163.3），强对手榜参照 **第 1 / 13**。
- 全部重测首回合 CPU 最多 401.5 ms，之后每回合最多 39.4 ms；超时、不合法输出、崩溃均为 0。

搜索按 CPU 预算停止，重复运行会有波动；以上是作者自测结果，不是社区榜官方成绩。来源、策略与逐对手明细见该目录的 `NOTES.md`。

## D-Tron — 第 7 集「光轮对战」

目录：`community/tron/bill02chen__d-tron/`

基于社区 bot 折线 cutline（Naihe0，MIT）改写的单文件光轮 bot：1v1 使用迭代加深 alpha-beta（带置换表）；多人局用全盘 6 步贪心预测和最近对手搜索，叶子用 Voronoi + 块割树评估；完全隔离时用 Chambers 与 PathPlanner 收官。

在官方 `tron/challenge.py --require-cpu`（正式模式，种子 5001 起）下本机重测：

- 默认 82 局（4 次重跑）：+270.6 / +319.8 / +263.0 / +309.7，均值 **+290.8 ± 28.1**；强对手榜参照为第 2、1、2、2 / 13。
- `--full` 328 局：**+349.4**（1v1 +527.5、4 人 +199.1、12 人 +129.5），强对手榜参照 **第 1 / 13**。
- 全部重测首回合 CPU 最多 401.5 ms，之后每回合最多 39.4 ms；超时、不合法输出、崩溃均为 0。

搜索按 CPU 预算停止，重复运行会有波动；以上是作者自测结果，不是社区榜官方成绩。来源、策略与逐对手明细见该目录的 `NOTES.md`。

## V4（第 6 集坦克大战，当前）：V4 Siamese NNUE + PUCT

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
| `community/tron/bill02chen__n-tron/` | 第 7 集光轮对战投稿（N-Tron）：`bot.cpp`、`meta.json`、`NOTES.md` |
| `community/tron/bill02chen__d-tron/` | 第 7 集光轮对战投稿（D-Tron）：`bot.cpp`、`meta.json`、`NOTES.md` |
| `community/tank/bill02chen__v4-nnue-puct/` | 当前投稿（V4）：`bot.cpp`、`meta.json`、`NOTES.md` |
| `community/tank/bill02chen__v2-tactical/` | 保留的早期投稿（V2）：`bot.cpp`、`meta.json`、`NOTES.md` |
| `source/v3/` | V4 的拆分源码与单文件打包脚本；说明见 `source/v3/README.md` |
| `source/v2/` | V2 的拆分源码与测试；说明见 `source/v2/README.md` |
| `LICENSE` | MIT；保留上游 meow-ai-arena 的版权声明，本仓库新增部分同样按 MIT 发布 |

四个投稿目录都符合官方目录结构；投稿时可把对应目录直接放进官方仓库的同一路径。

## 验证

V4 在官方仓库 `chen-006/meow-ai-arena` 中通过 `python community/check.py community/tank/bill02chen__v4-nnue-puct --skip-eval` 的结构与编译检查，`-std=c++20 -O2 -Wall -Wextra -Werror` 零警告；正式模式 320 局与 1280 局挑战无故障、无超预算。

N-Tron 在本地选手包用官方 `tron/challenge.py --require-cpu` 做了默认 82 局 4 次重跑与 `--full` 328 局（结果见该目录的 `NOTES.md`），无超时、不合法输出或崩溃。结构/编译检查可在官方仓库中运行 `python community/check.py community/tron/bill02chen__n-tron --skip-eval`（Tron 社区评测只支持 Windows + g++）。

D-Tron 在本地选手包用官方 `tron/challenge.py --require-cpu` 做了默认 82 局 4 次重跑与 `--full` 328 局（结果见该目录的 `NOTES.md`），无超时、不合法输出或崩溃。结构/编译检查可在官方仓库中运行 `python community/check.py community/tron/bill02chen__d-tron --skip-eval`（Tron 社区评测只支持 Windows + g++）。

投稿只依赖官方仓库的选手包：

1. 克隆官方仓库 `chen-006/meow-ai-arena`。
2. 把对应投稿目录放进官方仓库的 `community/<集>/` 下（例如 `community/tron/bill02chen__n-tron/`、`community/tron/bill02chen__d-tron/`、`community/tank/bill02chen__v4-nnue-puct/`）。
3. 在官方仓库根目录运行：

```bash
python community/check.py community/tron/bill02chen__n-tron --skip-eval   # N-Tron：结构 + 编译检查
python community/check.py community/tron/bill02chen__n-tron               # N-Tron：82 局正式评测
python community/check.py community/tron/bill02chen__d-tron --skip-eval   # D-Tron：结构 + 编译检查
python community/check.py community/tron/bill02chen__d-tron               # D-Tron：82 局正式评测
python community/check.py community/tank/bill02chen__v4-nnue-puct --skip-eval   # 结构 + 编译检查
python community/check.py community/tank/bill02chen__v4-nnue-puct               # 320 局正式评测
```

## 来源与许可

| 来源 | 用途 |
|---|---|
| 社区投稿 `community/tron/naihe0__cutline`（MIT） | N-Tron 的骨架与 Board / Race / Crowd / Territory / PathPlanner 等组件；在其基础上修改，文件头与 `meta.json` 已注明 |
| 社区投稿 `community/tron/naihe0__cutline`（MIT） | D-Tron 的骨架与 Board / Race / Crowd / Territory / PathPlanner 等组件；在其基础上修改，文件头与 `meta.json` 已注明 |
| 本仓库既有 D-Tron（同样由 cutline 改写） | N-Tron 的 1v1 核心 Race / DuelField / Chambers / PathPlanner 沿用其实现 |
| 官方仓库 `tron/workspace/tron.hpp`（MIT） | 光轮规则、状态与结算引擎；编译时使用，不随投稿提交 |
| 主办方 `sparring_hard`、参考选手 AstraUF（GPT-6 Astra） | N-Tron 与 D-Tron 的评估/预测思路参考（文件头与各自 `NOTES.md` 已注明）；未复制其源码 |
| 官方仓库的 `tank/workspace/tank.hpp`（MIT） | 规则、状态、合法命令与结算引擎；编译时使用，不随投稿提交 |
| 官方仓库的 `tank/tournament/sparring.cpp`（MIT） | V4 的分车 PUCT 搜索骨架：约 7 段 PUCT 选招、模拟/根选择、友伤过滤代码与 sparring 相同或近似（合计约 300 个词法单元，最长约 60 个），另有一段约 35 个词法单元的换座位/旋转循环；详见 V4 的 `NOTES.md` |
| 社区 `NNUE Vanguard` 系公开说明 | V4 的架构思路参考：稀疏特征 NNUE、分车 PUCT、搜索访问蒸馏、QAT 等；未复制社区源码或权重 |

- N-Tron **没有内嵌官方或社区对手源码**；与 21 份对照源码做过 token 级比对：对官方/参考/陪练源码的原始 32-gram 重合均为 0.0%，原始 16-gram 最高 0.5%，最长相同块 33 token（通用循环）。文件头写明“评估/预测思路参考 sparring_hard 与 AstraUF”，未见代码复制；对底座 cutline 的原始 16-gram 重合 64.1%。
- D-Tron **没有内嵌官方或社区对手源码**；与 21 份对照源码做过 token 级比对：对官方/参考/陪练源码的原始 32-gram 重合均为 0.0%，原始 16-gram 最高 0.6%，最长相同块 33 token（通用循环）。文件头写明“评估/预测思路参考 sparring_hard 与 AstraUF”，未见代码复制；对底座 cutline 的原始 16-gram 重合 89.9%。
- V4 **没有内嵌完整官方或社区 bot，没有复制对手权重，没有在线对手预测**。
- V2 内嵌 9 份官方/参照策略源码做在线预测；其来源与 MIT 许可见 `community/tank/bill02chen__v2-tactical/NOTES.md`。
- 本仓库新增部分同样按 MIT 发布。V4/V2 的坦克投稿由 DeepSeek V4.1 Flash（DeepSeek Harness）与 Gemini 4 Neon（Google Antigravity）协作完成；N-Tron 由 DeepSeek V4.1 Flash（DeepSeek Harness）与 Gemini 4 Neon（Google Antigravity）协作完成；D-Tron 由 DeepSeek V4.1 Flash（DeepSeek Harness）完成。

> 社区榜在 GitHub 虚拟机上用少量局数评测，与这里的自测分数不能直接比较；具体分数与限制见 [`community/tron/bill02chen__n-tron/NOTES.md`](community/tron/bill02chen__n-tron/NOTES.md)、[`community/tron/bill02chen__d-tron/NOTES.md`](community/tron/bill02chen__d-tron/NOTES.md) 与 [`community/tank/bill02chen__v4-nnue-puct/NOTES.md`](community/tank/bill02chen__v4-nnue-puct/NOTES.md)。
