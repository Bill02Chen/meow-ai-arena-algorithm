// opp_predict.hpp —— v2 在线多原型对手建模与贝叶斯后验预测层（仅使用公开 State，无隐藏信息）。
//
// 来源声明（Source Attribution，按 AGENTS.md 与官方 MIT 许可要求注明）：
//   本文件在独立命名空间内包含以下 9 份官方公开源码（MIT License，仓库路径 tank/bots/half2/、
//   tank/workspace/baseline.cpp 与 tank/tournament/sparring.cpp）作为公开的对手策略原型模型
//   （仅用于根据公开局面 State 预测对手动作）：
//     0. GPT-6 Astra            (tank/bots/half2/gpt-6-astra.cpp)
//     1. GPT-6.1 Sol-Ultrafast  (tank/bots/half2/gpt-6.1-sol-ultrafast.cpp)
//     2. Gemini 4 Argon         (tank/bots/half2/gemini-4-argon.cpp)
//     3. GPT-6.1 Sol            (tank/bots/half2/gpt-6.1-sol.cpp)
//     4. Claude Opus 5.5        (tank/bots/half2/opus-5.5.cpp)
//     5. Official Baseline      (tank/workspace/baseline.cpp)
//     6. Doubao-Seed-Evolving   (tank/bots/half2/doubao-seed-evolving.cpp)
//     7. DeepSeek V4.1 Flash    (tank/bots/half2/deepseek-v4.1-flash.cpp)
//     8. Official Sparring      (tank/tournament/sparring.cpp，见 sparring_model.hpp)
//
// 工作原理：
//   - 首回合（RULES §10 有 2000 CPU ms 预算）：对 7 个快速模型在对手座位 (1-me) 调用 init/decide
//     （跳过最慢的 Gemini 并同步其位置历史以控制首回合 <40ms），记录首回合预测，不在首回合激进利用。
//   - 后续每回合：
//     1) 精确转移校验（~0.01 ms）：用 tank::step_as(prev_state, me, prev_mine, last_pred[k]) == s
//        判断上一回合各模型预测是否精确命中真实状态转移，以 Unknown=0 为固定锚点仅更新已校验模型的
//        对数似然比（+log(0.90/0.18) / log(0.05/0.18)，夹在 [-8, +10]）及 8 回合滚动命中窗口。
//     2) VOC/预算调度：并列消歧期（前 5 回合）按成本从低到高一次校验多个廉价模型快速破平；锁定期每回合
//        仅运行 1 个主导模型。面对未知对手（如 sparring 或社区 bot）时 1–2 回合后 Unknown 占优，此后 0
//        预测开销，100% 退回纯 v2 稳健搜索（未知对手零劣化）。
//     3) 利用门控：仅当主导模型（或本回合给出相同预测的高后验模型簇）有效后验 >= 0.45、命中校验 >= 2 次
//        且滚动命中率 >= 60% 时输出 PredInput 供 tactical_engine.hpp / policy.hpp 做聚焦深搜与
//        Delta_exploit 门控贝叶斯混合。
#pragma once

#include "tank.hpp"
#include "sparring_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wall"
#pragma clang diagnostic ignored "-Wextra"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wshadow"
#endif

namespace v2_opp_models {

namespace m_astra {
#include "gpt-6-astra.cpp"
}  // namespace m_astra

namespace m_soluf {
inline double g_start_used = 0.0;
inline double g_cap_ms = 35.0;
inline double g_virt_budget = 50.0;
inline bool g_aborted = false;
inline double budget_left() {
    const double real_left = tank::budget_left();
    const double elapsed = tank::budget_used() - g_start_used;
    if (elapsed >= g_cap_ms || real_left < 11.0) {
        g_aborted = true;
        return 0.0;
    }
    const double priv = g_virt_budget - elapsed;
    return priv > 0.0 ? priv : 0.0;
}
#include "gpt-6.1-sol-ultrafast.cpp"
}  // namespace m_soluf

namespace m_gemini {
inline double g_start_used = 0.0;
inline double g_cap_ms = 24.0;
inline double budget_left() {
    const double real_left = tank::budget_left();
    const double elapsed = tank::budget_used() - g_start_used;
    // 未达上限且剩余预算充裕时返回 30.0，避免 gemini 在 18ms 附近因 budget_left()<=10 提前关掉 3-ply 而失配；
    // 一旦到达 g_cap_ms 或实剩不足 12ms 则返回 0.0 立即收尾，确保 50ms 绝对安全。
    if (elapsed >= g_cap_ms || real_left < 12.0) return 0.0;
    return 30.0;
}
#include "gemini-4-argon.cpp"
}  // namespace m_gemini

namespace m_sol {
#include "gpt-6.1-sol.cpp"
}  // namespace m_sol

namespace m_opus {
#include "opus-5.5.cpp"
#ifdef FIXED_PASSES
#undef FIXED_PASSES
#endif
}  // namespace m_opus

namespace m_baseline {
#include "baseline.cpp"
#ifdef BL_GUARD
#undef BL_GUARD
#endif
#ifdef BL_ALLSTAR
#undef BL_ALLSTAR
#endif
#ifdef BL_NOSTAR
#undef BL_NOSTAR
#endif
#ifdef GUARD_REACH
#undef GUARD_REACH
#endif
}  // namespace m_baseline

namespace m_doubao {
#include "doubao-seed-evolving.cpp"
}  // namespace m_doubao

namespace m_deepseek {
#include "deepseek-v4.1-flash.cpp"
}  // namespace m_deepseek

}  // namespace v2_opp_models

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace v2 {

struct PredInput {
    bool active = false;
    tank::Orders pred{};
    int strength_pm = 0;  // 0..1000（posterior * rolling_accuracy）
    int model_id = -1;
    bool deterministic = false;  // 该预测模型是否为固定步数/确定性策略
};

#ifndef V2_SP_MODE_DEFAULT
#define V2_SP_MODE_DEFAULT 3
#endif

struct OppPredictState {
    static constexpr int N_MODELS = 8;
    static constexpr int HIT_WIN = 8;

    int me = 0;
    int sp_mode = V2_SP_MODE_DEFAULT;  // 0=off, 1=A1(run&discard), 2=A2(force sparring), 3=P2(online)
    bool initialized = false;
    bool has_prev = false;
    tank::State prev_state{};
    tank::Orders prev_mine{};

    double logp[N_MODELS] = {};
    double logp_unk = 0.0;
    double post[N_MODELS] = {};
    double post_unk = 1.0;

    bool has_pred[N_MODELS] = {};
    tank::Orders last_pred[N_MODELS] = {};
    int hit_buf[N_MODELS][HIT_WIN] = {};
    int hit_cnt[N_MODELS] = {};
    int hit_sum[N_MODELS] = {};
    int hit_pos[N_MODELS] = {};

    // P2 独立 Sparring 在线探测通道（不扰动前 8 模型后验归一化）
    bool sp_disabled = false;
    bool sp_locked = false;
    bool sp_has_pred = false;
    tank::Orders sp_last_pred{};
    int sp_consec_hits = 0;
    int sp_strong_hits = 0;
    int sp_reprobe_left = 0;
    int sp_hist[4] = {};
    int sp_hist_cnt = 0;
    int sp_hist_pos = 0;
    int last_other_hits = 0;

    static void init_model(int k, const tank::State& s0, int opp_seat) {
        switch (k) {
            case 0: v2_opp_models::m_astra::init(s0, opp_seat); break;
            case 1: v2_opp_models::m_soluf::init(s0, opp_seat); break;
            case 2: v2_opp_models::m_gemini::init(s0, opp_seat); break;
            case 3: v2_opp_models::m_sol::init(s0, opp_seat); break;
            case 4: v2_opp_models::m_opus::init(s0, opp_seat); break;
            case 5: v2_opp_models::m_baseline::init(s0, opp_seat); break;
            case 6: v2_opp_models::m_doubao::init(s0, opp_seat); break;
            case 7: v2_opp_models::m_deepseek::init(s0, opp_seat); break;
            default: break;
        }
    }

    tank::Orders run_model(int k, const tank::State& s, int opp_seat, bool& out_complete) const {
        out_complete = true;
        switch (k) {
            case 0: return v2_opp_models::m_astra::decide(s, opp_seat);
            case 1: {
                const uint64_t rng_before = v2_opp_models::m_soluf::bot::rng;
                v2_opp_models::m_soluf::g_start_used = tank::budget_used();
                v2_opp_models::m_soluf::g_virt_budget = (s.turn == 0) ? 2000.0 : 50.0;
                v2_opp_models::m_soluf::g_cap_ms = (s.turn == 0) ? 150.0 : ((post[1] >= 0.60) ? 35.0 : 28.0);
                v2_opp_models::m_soluf::g_aborted = false;
                const tank::Orders o = v2_opp_models::m_soluf::decide(s, opp_seat);
                if (v2_opp_models::m_soluf::g_aborted) {
                    // 提前中止若跳过了 rand01()，补齐 1 步防止与真实 SolUF 的 RNG 永久失步；并标为不完整不采用/不罚后验
                    if (v2_opp_models::m_soluf::bot::rng == rng_before)
                        (void)v2_opp_models::m_soluf::bot::random64();
                    out_complete = false;
                }
                return o;
            }
            case 2:
                v2_opp_models::m_gemini::g_start_used = tank::budget_used();
                v2_opp_models::m_gemini::g_cap_ms = (s.turn == 0) ? 100.0 : ((post[2] >= 0.60) ? 30.0 : 22.0);
                return v2_opp_models::m_gemini::decide(s, opp_seat);
            case 3: return v2_opp_models::m_sol::decide(s, opp_seat);
            case 4: return v2_opp_models::m_opus::decide(s, opp_seat);
            case 5: return v2_opp_models::m_baseline::decide(s, opp_seat);
            case 6: return v2_opp_models::m_doubao::decide(s, opp_seat);
            case 7: return v2_opp_models::m_deepseek::decide(s, opp_seat);
            default: return tank::Orders{};
        }
    }

    // 某模型本回合未实际调用 decide 时，同步其轻量每回合状态（避免 SolUF RNG / Astra hist / Sol visits 失步）
    static void sync_skipped_model(int k, const tank::State& s) {
        switch (k) {
            case 0:
                for (int i = 0; i < 6; ++i)
                    if (s.tank[i].alive) ++v2_opp_models::m_astra::ai::hist[i][s.tank[i].pos];
                break;
            case 1:
                (void)v2_opp_models::m_soluf::bot::random64();
                for (int i = 0; i < 6; ++i)
                    v2_opp_models::m_soluf::bot::previous[i] = s.tank[i].alive ? s.tank[i].pos : -1;
                break;
            case 2:
                if (s.turn != v2_opp_models::m_gemini::hist_turn) {
                    for (int i = 0; i < 6; ++i) {
                        for (int h = 5; h > 0; --h)
                            v2_opp_models::m_gemini::last_pos_hist[i][h] =
                                v2_opp_models::m_gemini::last_pos_hist[i][h - 1];
                        v2_opp_models::m_gemini::last_pos_hist[i][0] = s.tank[i].alive ? s.tank[i].pos : -1;
                    }
                    v2_opp_models::m_gemini::hist_turn = s.turn;
                }
                break;
            case 3:
                for (int i = 0; i < 6; ++i)
                    if (s.tank[i].alive) ++v2_opp_models::m_sol::visits[i][s.tank[i].pos];
                break;
            default:
                break;
        }
    }

    // 模型 CPU 开销档位（低到高）：
    // Doubao(0.02ms) < Baseline(0.06ms) < Opus(0.5ms) < DeepSeek(2.5ms) < Sol(3.5ms) < SolUF(12ms) < Astra(7ms) < Gemini(20ms)
    // 注：将 SolUF 放在 Astra 前一位并在 Turn 1 允许跑 6 个（前 5 个合计仅 ~6.6ms），防止 SolUF 被 Opus/Sol 偶然同走法遮蔽。
    static int model_cost_rank(int k) {
        static constexpr int rank[N_MODELS] = {6, 5, 7, 4, 2, 1, 0, 3};
        return rank[k];
    }

    void normalize() {
        double mx = logp_unk;
        for (int k = 0; k < N_MODELS; ++k)
            if (logp[k] > mx) mx = logp[k];
        double sum = std::exp(logp_unk - mx);
        for (int k = 0; k < N_MODELS; ++k) sum += std::exp(logp[k] - mx);
        post_unk = std::exp(logp_unk - mx) / sum;
        for (int k = 0; k < N_MODELS; ++k) post[k] = std::exp(logp[k] - mx) / sum;
    }

    static bool is_valid_game_state(const tank::State& s) {
        return s.base_pos[0] > 0 && s.base_pos[0] < tank::CELLS &&
               s.base_pos[1] > 0 && s.base_pos[1] < tank::CELLS &&
               s.grid[0] == tank::OUTSIDE;
    }

    void reset(const tank::State& s0, int my_seat) {
        me = my_seat;
        has_prev = false;
        if (!is_valid_game_state(s0)) {
            initialized = false;
            return;
        }
        initialized = true;
        const int opp = 1 - my_seat;
        // 初始先验：Unknown 0.20，8 个已知原型各 0.10（以 Unknown=0 为对数锚点）
        logp_unk = 0.0;
        const double init_ll = std::log(0.10 / 0.20);
        for (int k = 0; k < N_MODELS; ++k) {
            logp[k] = init_ll;
            has_pred[k] = false;
            last_pred[k] = tank::Orders{};
            hit_cnt[k] = 0;
            hit_sum[k] = 0;
            hit_pos[k] = 0;
            for (int i = 0; i < HIT_WIN; ++i) hit_buf[k][i] = 0;
            init_model(k, s0, opp);
        }
        sp_disabled = (sp_mode == 0);
        sp_locked = false;
        sp_has_pred = false;
        sp_last_pred = tank::Orders{};
        sp_consec_hits = 0;
        sp_strong_hits = 0;
        sp_reprobe_left = 0;
        sp_hist_cnt = 0;
        sp_hist_pos = 0;
        for (int i = 0; i < 4; ++i) sp_hist[i] = 0;
        last_other_hits = 0;
        if (sp_mode != 0) {
            v2_opp_models::m_sparring::init(s0, opp);
        }
        normalize();
    }

    // 在 prev_state 上构造去重后的对手替代集合，计算产生同一观测 s 的比例 q = n_match / n_alt。
    bool sp_is_strong_evidence(const tank::State& observed) const {
        if (last_other_hits > 0) return false;
        const int opp = 1 - me;
        tank::Orders alts[16];
        int n_alt = 0;
        auto add_alt = [&](const tank::Orders& o) {
            if (o == sp_last_pred || n_alt >= 16) return;
            for (int i = 0; i < n_alt; ++i)
                if (alts[i] == o) return;
            alts[n_alt++] = o;
        };
        for (int k = 0; k < N_MODELS; ++k)
            if (has_pred[k]) add_alt(last_pred[k]);
        add_alt(tank::Orders{});
        for (int t = 0; t < 3 && n_alt < 12; ++t) {
            const int tid = opp * 3 + t;
            if (!prev_state.tank[tid].alive) continue;
            tank::Cmd cmds[tank::N_CMDS];
            const int nc = tank::legal_commands(prev_state, tid, cmds);
            int added = 0;
            const int stride = std::max(1, nc / 4);
            for (int idx = 0; idx < nc && added < 3 && n_alt < 12; idx += stride) {
                if (cmds[idx] == sp_last_pred.cmd[t]) continue;
                tank::Orders o = sp_last_pred;
                o.cmd[t] = cmds[idx];
                const int before = n_alt;
                add_alt(o);
                if (n_alt > before) ++added;
            }
        }
        if (n_alt < 4) return false;
        int n_match = 0;
        for (int i = 0; i < n_alt; ++i) {
            tank::State sim = prev_state;
            tank::step_as(sim, me, prev_mine, alts[i]);
            if (sim == observed) ++n_match;
        }
        return 4 * n_match <= n_alt;  // q <= 0.25
    }

    int sp_recent_misses() const {
        int misses = 0;
        for (int i = 0; i < sp_hist_cnt; ++i)
            if (sp_hist[i] == 0) ++misses;
        return misses;
    }

    void update_observation(const tank::State& s) {
        if (!has_prev || s.done) return;
        // 仅相邻回合校验
        if (s.turn != prev_state.turn + 1) {
            for (int k = 0; k < N_MODELS; ++k) has_pred[k] = false;
            sp_has_pred = false;
            sp_locked = false;
            sp_disabled = true;
            return;
        }
        bool any_checked = false;
        last_other_hits = 0;
        // 以 Unknown 为固定锚点（0.0），仅对本回合实际校验过的模型加对数似然比：
        //   命中：+log(0.90 / 0.18) = +1.6094；未命中：+log(0.05 / 0.18) = -1.2809。
        // 这样正在连续命中的主导模型绝不会被未运行的模型“反向衰减超过”，同时未命中会迅速回落。
        static constexpr double LLR_HIT = 1.6094379124341003;   // log(0.90 / 0.18)
        static constexpr double LLR_MISS = -1.2809338454620642; // log(0.05 / 0.18)

        for (int k = 0; k < N_MODELS; ++k) {
            if (!has_pred[k]) continue;
            any_checked = true;
            tank::State sim = prev_state;
            tank::step_as(sim, me, prev_mine, last_pred[k]);
            const int hit = (sim == s) ? 1 : 0;
            if (hit) ++last_other_hits;
            if (hit_cnt[k] < HIT_WIN) {
                ++hit_cnt[k];
            } else {
                hit_sum[k] -= hit_buf[k][hit_pos[k]];
            }
            hit_buf[k][hit_pos[k]] = hit;
            hit_sum[k] += hit;
            hit_pos[k] = (hit_pos[k] + 1) % HIT_WIN;
            logp[k] = std::clamp(logp[k] + (hit ? LLR_HIT : LLR_MISS), -8.0, 10.0);
        }
        if (any_checked) {
            logp_unk = 0.0;
            normalize();
        }

        // P2 Sparring 通道独立校验
        if (sp_mode == 3 && !sp_disabled && sp_has_pred) {
            tank::State sim = prev_state;
            tank::step_as(sim, me, prev_mine, sp_last_pred);
            const int hit = (sim == s) ? 1 : 0;
            if (sp_hist_cnt < 4) ++sp_hist_cnt;
            sp_hist[sp_hist_pos] = hit;
            sp_hist_pos = (sp_hist_pos + 1) & 3;

            if (hit) {
                ++sp_consec_hits;
                if (sp_is_strong_evidence(s)) ++sp_strong_hits;
                if (!sp_locked && sp_consec_hits >= 3 && sp_strong_hits >= 2) {
                    sp_locked = true;
                    sp_reprobe_left = 0;
                }
            } else {
                const bool was_locked = sp_locked;
                sp_locked = false;
                sp_consec_hits = 0;
                sp_strong_hits = 0;
                if (was_locked) {
                    sp_reprobe_left = 2;
                    if (sp_recent_misses() >= 2) sp_disabled = true;
                } else {
                    if (sp_reprobe_left > 0) --sp_reprobe_left;
                    if (s.turn <= 4 || sp_reprobe_left <= 0 || sp_recent_misses() >= 2) {
                        sp_disabled = true;
                    }
                }
            }
        }
    }

    // 在我方决策前调用：观测上一回合转移、按后验/预算运行必要模型、返回本回合利用信号。
    PredInput prepare(const tank::State& s, int my_seat) {
        PredInput out;
        if (!is_valid_game_state(s) || s.done) return out;
        if (!initialized || me != my_seat) reset(s, my_seat);
        update_observation(s);
        const int opp = 1 - my_seat;

        // P1 对照：A2 已知 Sparring 强制注入（禁用其他 8 模型）
        if (sp_mode == 2) {
            bool ok = false;
            const double cap = (s.turn == 0) ? 0.0 : 24.0;
            const double min_left = (s.turn == 0) ? 200.0 : 22.0;
            const tank::Orders sp_ord = v2_opp_models::m_sparring::decide_budgeted(s, opp, cap, min_left, ok);
            if (ok) {
                out.active = true;
                out.pred = sp_ord;
                out.strength_pm = 1000;
                out.model_id = N_MODELS;
                out.deterministic = true;
            }
            return out;
        }
        // P1 对照：A1 仅运行 Sparring 副本但丢弃输出，检查纯预算扰动
        if (sp_mode == 1) {
            bool ok = false;
            const double cap = (s.turn == 0) ? 0.0 : 22.0;
            const double min_left = (s.turn == 0) ? 200.0 : 28.0;
            (void)v2_opp_models::m_sparring::decide_budgeted(s, opp, cap, min_left, ok);
        }

        // 清空本回合预测标记
        for (int k = 0; k < N_MODELS; ++k) has_pred[k] = false;
        sp_has_pred = false;

        // Turn 0（2000ms 预算）：运行全部 8 个原型（含 Gemini，首回合总耗时 ~65ms << 1500ms）+ Sparring 副本，
        // 使 Turn 1 即可直接排除不匹配的 Gemini（节省 Turn 1 20ms）并让 Gemini 提前 1 回合锁定。
        if (s.turn == 0) {
            for (int k = 0; k < N_MODELS; ++k) {
                if (tank::budget_left() < 200.0) {
                    sync_skipped_model(k, s);
                    continue;
                }
                bool complete = true;
                last_pred[k] = run_model(k, s, opp, complete);
                has_pred[k] = complete;
            }
            if (sp_mode == 3 && !sp_disabled && tank::budget_left() >= 200.0) {
                bool ok = false;
                const tank::Orders sp_ord = v2_opp_models::m_sparring::decide_budgeted(s, opp, 0.0, 200.0, ok);
                if (ok) {
                    sp_last_pred = sp_ord;
                    sp_has_pred = true;
                }
            }
            return out;
        }

        // P2 已锁定 Sparring：只运行该重模型，其余 8 个仅轻量同步；
        // 锁定期单次上限 28ms / 实剩 18ms（兼顾较慢 CPU/VM 完整度与 40ms 常规回合上限，后续战术层仍有 10ms 硬守卫）。
        if (sp_mode == 3 && !sp_disabled && sp_locked) {
            for (int k = 0; k < N_MODELS; ++k) {
                if (post[k] >= 0.02) sync_skipped_model(k, s);
            }
            if (tank::budget_left() >= 30.0) {
                bool ok = false;
                const tank::Orders sp_ord = v2_opp_models::m_sparring::decide_budgeted(s, opp, 28.0, 18.0, ok);
                if (ok) {
                    sp_last_pred = sp_ord;
                    sp_has_pred = true;
                    out.active = true;
                    out.pred = sp_ord;
                    out.strength_pm = 1000;
                    out.model_id = N_MODELS;
                    out.deterministic = true;
                }
            } else {
                if (!v2_opp_models::m_sparring::advance_history(s, opp)) sp_disabled = true;
            }
            return out;
        }

        const bool sp_want_probe = (sp_mode == 3 && !sp_disabled &&
                                    ((s.turn <= 4 && sp_consec_hits >= 1) || sp_reprobe_left > 0 ||
                                     sp_consec_hits >= 1));

        // 找后验排序：并列时优先最便宜的模型，避免昂贵的 Gemini 在并列期抢占预算。
        int order[N_MODELS] = {0, 1, 2, 3, 4, 5, 6, 7};
        std::sort(order, order + N_MODELS, [&](int a, int b) {
            if (std::abs(post[a] - post[b]) > 1e-6) return post[a] > post[b];
            return model_cost_rank(a) < model_cost_rank(b);
        });
        const double top_p = post[order[0]];
        const bool tied = (top_p >= 0.06 && post_unk < 0.72 && post[order[1]] >= 0.50 * top_p);
        const int dom0 = order[0];
        const int last_slot = (hit_pos[dom0] + HIT_WIN - 1) % HIT_WIN;
        const bool dom_just_missed = (hit_cnt[dom0] >= 1 && hit_buf[dom0][last_slot] == 0);
        const int max_run = (tied && s.turn == 1) ? 6 : ((tied && s.turn <= 5) ? 3 : (dom_just_missed ? 2 : 1));
        int ran = 0;
        bool ran_gemini = false;
        for (int idx = 0; idx < N_MODELS; ++idx) {
            const int k = order[idx];
            const bool eligible = (post_unk < 0.72 && post[k] >= 0.06 &&
                                   (post[k] >= 0.45 * top_p || (dom_just_missed && idx == 1)));
            // 与昂贵探测互斥：若 Sparring 已有相容命中（sp_want_probe）且 Gemini 尚无命中校验，优先让 Sparring 完成探测
            const bool defer_gemini = (k == 2 && sp_want_probe && hit_cnt[2] == 0);
            const bool allow_extra = (ran == 0) || (k != 2 && (k != 0 || tank::budget_left() > 36.0));
            const double min_budget = (k == 2) ? 32.0 : (ran == 0 ? 20.0 : 32.0);
            if (!defer_gemini && ran < max_run && eligible && allow_extra && tank::budget_left() > min_budget) {
                bool complete = true;
                last_pred[k] = run_model(k, s, opp, complete);
                has_pred[k] = complete;
                if (k == 2) ran_gemini = true;
                ++ran;
            } else if (post[k] >= 0.02) {
                sync_skipped_model(k, s);
            }
        }

        // 利用门控：至少 2 次精确命中校验 + 滚动命中率 >= 60% + 后验 >= 0.45
        const int dom = order[0];
        if (has_pred[dom] && hit_cnt[dom] >= 2 && hit_sum[dom] * 10 >= hit_cnt[dom] * 6) {
            double eff_post = post[dom];
            for (int idx = 1; idx < N_MODELS; ++idx) {
                const int k = order[idx];
                if (has_pred[k] && last_pred[k] == last_pred[dom] &&
                    hit_cnt[k] >= 2 && hit_sum[k] * 10 >= hit_cnt[k] * 6) {
                    eff_post += post[k];
                }
            }
            if (eff_post >= 0.45) {
                const double acc = double(hit_sum[dom]) / double(hit_cnt[dom]);
                const double str = std::clamp(eff_post * acc, 0.0, 1.0);
                out.active = true;
                out.pred = last_pred[dom];
                out.strength_pm = int(str * 1000.0 + 0.5);
                out.model_id = dom;
                out.deterministic = (dom != 1 && dom != 2);
            }
        }

        // P2 未锁定期间的 Sparring 探测（不抢占已有可靠模型，与 Gemini 互斥，受 30ms 起步与 28ms/18ms 中止保护）
        if (sp_mode == 3 && !sp_disabled) {
            if (sp_want_probe && !ran_gemini && !(out.active && out.strength_pm >= 600) &&
                tank::budget_left() >= 30.0) {
                bool ok = false;
                const tank::Orders sp_ord = v2_opp_models::m_sparring::decide_budgeted(s, opp, 28.0, 18.0, ok);
                if (ok) {
                    sp_last_pred = sp_ord;
                    sp_has_pred = true;
                }
            } else {
                if (!v2_opp_models::m_sparring::advance_history(s, opp)) sp_disabled = true;
                if (s.turn > 4 && sp_consec_hits == 0 && sp_reprobe_left == 0) sp_disabled = true;
            }
        }
        return out;
    }

    void record_sent(const tank::State& s, const tank::Orders& mine) {
        prev_state = s;
        prev_mine = mine;
        has_prev = true;
    }
};

inline OppPredictState& opp_predict_state() {
    static OppPredictState st;
    return st;
}

}  // namespace v2
