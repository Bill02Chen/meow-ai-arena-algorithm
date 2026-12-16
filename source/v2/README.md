# v2 开发期拆分源码

这是当前社区投稿 `community/tank/bill02chen__v2-tactical/` 的开发期拆分源码，以及两个直接相关的测试。

## 文件

| 文件 | 说明 |
|---|---|
| `kernel.hpp` | 官方 `tank.hpp` 的薄转发层 |
| `opp_predict.hpp` | 在线对手模型与贝叶斯预测；在独立命名空间内嵌 8 份官方 bot 源码 |
| `sparring_model.hpp` | 官方 `sparring.cpp` 的公开状态改造副本 |
| `tactical_engine.hpp` | 战术搜索引擎、锁定联合枚举与预测利用 |
| `standalone_entry.cpp` | 打包当前投稿单文件用的入口 |
| `eval.hpp`、`policy.hpp` | 早期估值/策略层；`s7_policy_test.cpp` 会包含它们，当前单文件投稿入口不依赖 |
| `tests/kernel_test.cpp` | `kernel.hpp` 的转发层测试 |
| `tests/s7_policy_test.cpp` | `eval.hpp` / `policy.hpp` / `opp_predict.hpp` / `tactical_engine.hpp` 的回归测试 |

## 依赖

这些源码不是完全自包含的，需要上游 `meow-ai-arena` 仓库的官方选手包：

- `TANK` 指向官方仓库的 `tank/` 目录；
- `opp_predict.hpp` 按文件名包含 `TANK/bots/half2/` 下的 7 份官方 bot 源码，以及 `TANK/workspace/baseline.cpp`；
- 所有源码都包含官方 `TANK/workspace/tank.hpp`；
- 官方引擎、bot 源码和评测工具不在本仓库内，请从上游仓库获取（均 MIT）。

`opp_predict.hpp` 里的官方源码包含路径已改成按文件名查找，因此编译时要用 `-I` 指定官方目录。`sparring_model.hpp` 已包含在本目录，不需要上游 `sparring.cpp` 才能编译测试。

## 编译并运行测试

在仓库根目录，把 `TANK` 换成官方仓库的 `tank/` 路径（Windows 下命令加 `.exe`）：

```bash
TANK=/path/to/meow-ai-arena/tank

g++ -std=c++20 -O2 -I source/v2 -I "$TANK/workspace" -I "$TANK/bots/half2" \
    source/v2/tests/kernel_test.cpp -o /tmp/kernel_test
/tmp/kernel_test

g++ -std=c++20 -O2 -I source/v2 -I "$TANK/workspace" -I "$TANK/bots/half2" \
    source/v2/tests/s7_policy_test.cpp -o /tmp/s7_policy_test
/tmp/s7_policy_test
```

Windows PowerShell 示例：

```powershell
$TANK = "C:\path\to\meow-ai-arena\tank"
g++ -std=c++20 -O2 -I source/v2 -I "$TANK\workspace" -I "$TANK\bots\half2" source/v2/tests/kernel_test.cpp -o kernel_test.exe
.\kernel_test.exe
g++ -std=c++20 -O2 -I source/v2 -I "$TANK\workspace" -I "$TANK\bots\half2" source/v2/tests/s7_policy_test.cpp -o s7_policy_test.exe
.\s7_policy_test.exe
```

测试输出里退出码为 0 即通过；`s7_policy_test.exe` 最后会打印 `failures=...`。

本机 Windows + GCC 16.2.0 已验证：`kernel_test` 退出码 0（`failures=0`），`s7_policy_test` 输出 `failures=0`。

## 说明

- 本目录是开发期源码，注释中出现的 `RULES.md`、`ExpertAnswers.md`、`STATE.md` 等是开发环境里的文档；官方规则以上游 `TANK/workspace/RULES.md` 和 `tank.hpp` 为准。
- 当前投稿成品是 `community/tank/bill02chen__v2-tactical/bot.cpp`；把本目录的入口用上游打包工具处理即可得到该单文件。
- 所有上游源码的版权与 MIT 许可见仓库根目录 `LICENSE` 和 `community/tank/bill02chen__v2-tactical/NOTES.md`。
