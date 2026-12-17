# V4 拆分源码（目录名 v3）

本目录是当前投稿 `community/tank/bill02chen__v4-nnue-puct/` 的拆分源码。目录名 `v3` 沿用开发阶段的命名，投稿版本号为 V4。

## 文件

| 文件 | 说明 |
|---|---|
| `standalone_entry.cpp` | 单文件入口：`init` / `decide`、权重加载和运行参数 |
| `nnue_features.hpp` | 1408 维视角对称稀疏 NNUE 特征、网络推理、规则估值 `fast_tac_eval`、int8 + Base85 权重解码 |
| `puct_engine.hpp` | 六车分车 PUCT 搜索、局部转置表、根节点联合动作复核、终局/友伤过滤 |
| `v3_weights.hpp` | 当前 V4 权重的 Base85 数据块 |
| `selfplay_gen.cpp` | 自对弈数据生成器（根访问分布 + `q_root`） |
| `package_v3.py` | 把上述头文件和 `standalone_entry.cpp` 打包成单文件投稿 |

## 依赖

- 编译需要官方仓库 `chen-006/meow-ai-arena` 的 `tank/workspace/tank.hpp`（MIT）。
- `selfplay_gen.cpp` 需要作者另外生成的模型文件；这些大文件不随本仓库提交，脚本只作为流程参考。
- `selfplay_gen.cpp` 中的默认路径沿用作者开发环境的目录结构；在其他环境使用时需要按实际位置调整。

## 打包当前投稿

在仓库根目录执行（打包本身只做文本拼接；之后编译单文件时需要用官方 `tank/workspace/tank.hpp` 作为头文件路径）：

```bash
python source/v3/package_v3.py /tmp/bot.cpp \
  --nn-w 0.85 --c-puct 1.25 --root-beta 0 --strip-env --compact
```

使用上述命令生成的单文件与投稿 `bot.cpp` 的 SHA-256 一致：

`4AA5D430B3DBEEA655D95796689244A69BC89A737FE66669DE050A3B3166CDC1`。

> 目录名 `v3` 沿用开发阶段的命名，当前投稿版本为 V4。实际来源说明以投稿目录的 `NOTES.md` 为准。
