# Astra 对手自适应

第 6 集「坦克大战」社区投稿（`community/tank/bill02chen__astra-adaptive`）。

- 源码：`bot.cpp`，单文件，SHA256 `FBAEA39BD27E09CC9BFC7D29A72D4DA07A90CB247DDF1D66DCCA50C489887158`，61912 字节。
- 编译：只依赖官方 `tank/workspace/tank.hpp` 和 C++ 标准库，不包含 `main`、引擎、文件或网络访问。
- 官方命令：`g++ -O2 -std=c++20 -I<官方 tank/workspace> bot.cpp <官方 tank/workspace>/tank_main.cpp`。
- 本机检查：`tank/test.cmd check` 通过（`-Wall -Wextra -Werror` 零警告；正式/快速模式各打完一局，且逐回合相同）。

## 1. 来源与边界

这是在官方选手代码上改的，来源逐项注明：

| 来源 | 用途 | 许可 |
|---|---|---|
| `tank/bots/half2/gpt-6-astra.cpp`（GPT-6 Astra，第 6 集下半场冠军） | 主策略：启发式评估、候选生成、同时行动矩阵、虚构对局、三层推演、深层 rollout | MIT |
| `tank/bots/half2/gpt-6.1-sol.cpp`（GPT-6.1 Sol） | 预测器之一（源码内嵌于 `namespace model_sol`） | MIT |
| `tank/bots/half2/qwen-3.8-max.cpp`（Qwen 3.8 Max） | 预测器之一（源码内嵌于 `namespace model_qwen`） | MIT |
| `tank/workspace/tank.hpp` | 官方引擎与合法命令；编译时使用官方头文件，不随投稿提交 | MIT |

本投稿在原代码上新增/修改的部分：

1. 基线缺陷修复（路径代价、坦克占位、补给点数组越界等，见 §2）；
2. P2：跨回合在线对手模型（三种已知策略 + unknown，见 §3）；
3. P3：后验加权矩阵博弈、Δ 门控与 VOC（见 §4）。

`bot.cpp` 文件头保留了完整来源说明；`LICENSE` 保留上游版权声明。P1 基地安全层、F1、F2 都做过实验但未采纳，提交源码不含这些代码（§4 末）。

## 2. 基线修复（在 Astra 基础上）

- `dijkstra()` 改为按**进入目标格**计墙代价（原实现用当前格，砖/钢墙代价错位一格）；
- 普通路径加入坦克占位惩罚，并按相对座位取权重（己方车 / 敌方车 / 座位中立三种）；
- 攻击线、补给线、敌车距离分别使用不同的占位权重，避免重复计价；
- **预测器保留原 Astra 路径语义**：预测期间 `g_ref_paths=true`，`dijkstra()` 回到原语义；否则改过的路径会让预测器不再精确复现 Astra（固定搜索对 Astra 从约 81% 掉到 50.7%）；
- `util[3][8]` → `util[3][MAX_SUPPLY+4]`，修复引擎允许 5 个补给点时 `util[t][8]` 越界（ASan 可复现）；
- 删除未使用变量，保证 `-Wall -Wextra -Werror` 零警告。

## 3. 在线对手模型（P2）

目标：跨回合判断对手属于哪一种**可预测的已知策略**，只在足够可信时利用预测。

- 内置三种已知类型：Astra、Sol、Qwen；另有 `unknown` 与一个滚动可信度门控。
- 每回合在**同一个公开 State** 上，让每种已知类型以 `1-me` 座位决策，得到完整的敌方联合 Orders 预测。
- 观测到实际转移后，用确定性物理 `step_as` 重放「我方实际 Orders + 预测 Orders」，与观测 State 比较：已知类型的似然 = 转移是否完全复现；`unknown` 用「能复现转移的合法敌方联合 Orders 比例」作代理，并统计各坦克命令频率作为候选。
- 对数空间后验，带遗忘因子、`unknown` 下限与防塌缩；另用滚动预测命中率作为置信度。
- 预测不是免费的：Astra/Sol 只在后验价值其成本时运行（VOC 前置判断），Qwen 近乎免费；决定要用的预测在搜索前跑，其余探测放在搜索后，避免挤占搜索深度。
- `unknown` 的候选只进对手池，不进入 Bayes 值权重。

## 4. 后验加权矩阵博弈（P3）

- 对手动作分布改为**后验加权混合** `q = Σ_θ b(θ)·π_θ`：所有可信且已运行的已知类型都按权重进入浅层矩阵和深层 rollout 的对手池，而不是只取最高类型；
- `Δ_exploit = V_bayes(best bayes action) − V_bayes(best robust action)`，`λ = strength · saturate((Δ − Δ_min) / Δ_span)`；`strength` 是后验加权的滚动命中率，最终得分在鲁棒值与 Bayes 值之间插值。Δ 门控主要是省风险的开关，不是强度来源；
- `EXEC_SAMPLE=1` 的联合采样执行层已实现但**默认关闭**：固定搜索 A/B 里联合采样对 Astra 只有 48.8%，明显有害；
- 未采纳：P1 的 TTB/`A_safe` 基地安全层（两轮实验无确认收益）、F1 基地威胁候选注入、F2 接触速率项。对应实现没有进入提交源码。

## 5. 实测

环境：Windows 11 / GCC 16.2.0 / 官方引擎 tank 0.1 / 16 逻辑核。除特别说明外都是本机自测，**不是社区榜成绩**；社区榜在 GitHub 虚拟机上用很少的局数评测，两者不可直接比较。

### 5.1 固定搜索 A/B（确定性，最可靠的口径）

双方固定深层 rollout 数（`FIXED_CELLS=120`），同种子换边，每对 80 局：

| 版本 | vs Astra | vs Sol | vs Gemini | vs sparring |
|---|---:|---:|---:|---:|
| P2（改动前） | 81.2% | 92.5% | 67.5% | 47.5% |
| **P3（本投稿）** | **92.5%** | 91.2% | 72.5% | 47.5% |
| P3（不用 Δ 门控） | 88.8% | 97.5% | 75.0% | 50.0% |

直接头对头（固定搜索，200 局）：P3 vs P2 = **52.5% ± 6.1%**（略优，不显著）。
固定搜索只是可复现的对照口径；提交版默认 `FIXED_SEARCH=0`，按 CPU 预算停止。

### 5.2 实时提交版（快速模式，每对 20 局，种子 1–10，区间很宽）

| 对手池 | 得分率 |
|---|---:|
| 官方 14 个 bot | **89.29% ± 3.95%** |
| └ Astra | 100% |
| └ Sol / SolUF / Gemini / Opus | 85% / 50% / 60% / 75% |
| 社区三强 + sparring + baseline | 28.00% ± 11.26% |
| └ baseline | 80% |
| └ sparring | 50% |
| └ 社区三强（Overmatch / NNUE / Tandem） | 5% / 0% / 5% |

- 另一次社区三强对照（快速模式 30 局）为 1–0–29，**3.3% ± 6.5%**。
- 20–30 局样本的置信区间很大，这些数字只能说明量级。
- 结论：自适应层对「可预测的同源策略」有收益（对 Astra 最明显），对社区三强（PUCT/NNUE 深搜）基本无效。

### 5.3 时间预算（正式模式）

| 检查 | 结果 |
|---|---|
| `bench timing`（Astra/SolUF/Gemini/overmatch，各 6 局） | 0 超预算、0 非法、0 判负；每回合平均 16–19 ms，最慢回合 35.1 ms（上限 50 ms） |
| 首回合最慢 | 44.4 ms（上限 2000 ms） |
| `bench usage`（24 局、1375 回合） | p99 35.02 ms，>45 ms 0 次，>50 ms 0 次 |

## 6. 已知限制

1. **预测依赖对手与参考策略同源/同版本**。社区 bot 若基于 Astra 改过、或用 PUCT/NNUE，后验会落到 `unknown`，退化为原鲁棒搜索：一般不会比基线差，但也没有自适应收益。
2. **快速模式与正式模式不完全一致**。`FIXED_SEARCH=0` 时搜索量随预算与机器负载变化，同种子不同并行度可能不同招；固定搜索 A/B 才是确定性判据。
3. **对社区三强没有突破**。搜索/评估仍是 Astra 一档，对 PUCT + NNUE 的强 bot 只在个位数百分比。
4. **运行时只使用公开 `State`、局内历史与预算**，不读写文件、不联网、不启动其他进程、不使用线程、不跨局保存信息。
5. 本稿不声称对任意对手必胜，也不把快速模式的 89.29% 当作社区榜或正式赛名次。

## 7. 复现

在官方仓库根目录，把本文件夹放到 `community/tank/bill02chen__astra-adaptive/` 后运行：

```bash
python community/check.py community/tank/bill02chen__astra-adaptive --skip-eval   # 结构 + 编译检查
python community/check.py community/tank/bill02chen__astra-adaptive               # 320 局正式评测
```

本机开发时的命令（需要完整选手包；`test.cmd` 会从 `tank/workspace/` 解析 `.cpp` 路径）：

```bat
tank\test.cmd check
tank\test.cmd fast submission/bot.cpp ../bots/half2/gpt-6-astra.cpp --games 80
tank\test.cmd play submission/bot.cpp ../bots/half2/gpt-6-astra.cpp --seed 7 --out first
```

固定搜索 A/B 需要把 `FIXED_SEARCH` 设为 1（并固定 `FIXED_CELLS`）；提交版保持 0，按预算停止。
