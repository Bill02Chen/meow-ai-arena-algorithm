// standalone_entry.cpp —— v2 独立单文件打包入口（不含旧 S0–S6 兼容层，专供 package_bot.py 打包 ≤256 KiB 投稿）。
//
// 打包命令：
//   python -X utf8 tank/train/package_bot.py --bot tank/workspace/dev/v2/standalone_entry.cpp --out tank/workspace/dev/results/v2_packaged.cpp
//
// 来源声明（MIT License，按 AGENTS.md 要求注明）：
//   - tactical_engine.hpp 的动态 wall_hash SPFA 缓存、主动防守阵位（HOLD）、机会成本星分配、
//     同时累计遗憾候选与 2 层嵌套同时子博弈架构参考同仓 `tank/workspace/dev/lab1215/c3.cpp`，
//     并结合 ExpertAnswers.md 与 RULES.md 扩展限伤去重、终局证书、自适应深搜、锁定联合枚举与预测利用；
//   - opp_predict.hpp 在独立命名空间内包含 8 份官方半场/基准程序（Astra / SolUF / Gemini / Sol /
//     Opus / baseline / Doubao / DeepSeek，MIT License）以及 sparring_model.hpp（基于官方
//     `tank/tournament/sparring.cpp`，MIT License，移除未使用 IBR/调试分支并拆分真实根历史同步与
//     预算中止保护）作为公开状态对手策略原型模型。
#include "kernel.hpp"
#include "opp_predict.hpp"
#include "tactical_engine.hpp"

namespace v2_standalone {

struct Runtime {
    v2::TacticalParams tp;
    bool opp_exploit = true;
    v2::OppPredictState opp;

    void init(const tank::State& s, int me) {
        tp = v2::init_tactical_params();
        opp_exploit = v2::tac_detail::env_int("V2_K_OPP_EXPLOIT", 1, 0, 1) != 0;
        v2::tactical_engine_reset();
        if (opp_exploit) opp.reset(s, me);
    }

    tank::Orders decide(const tank::State& s, int me) {
        if (opp_exploit) {
            const v2::PredInput pi = opp.prepare(s, me);
            v2::TacticalPred tp_in{pi.active, pi.pred, pi.strength_pm, pi.deterministic};
            const tank::Orders mine = v2::decide_tactical(s, me, tp, pi.active ? &tp_in : nullptr, true);
            opp.record_sent(s, mine);
            return mine;
        }
        return v2::decide_tactical(s, me, tp, nullptr, true);
    }
};

inline Runtime& rt() {
    static Runtime r;
    return r;
}

}  // namespace v2_standalone

void init(const tank::State& s, int me) { v2_standalone::rt().init(s, me); }

tank::Orders decide(const tank::State& s, int me) { return v2_standalone::rt().decide(s, me); }
