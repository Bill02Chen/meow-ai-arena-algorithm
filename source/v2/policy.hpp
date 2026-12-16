// policy.hpp —— v2 S7+ 决策层（ExpertAnswers §六 同时行动矩阵 + 候选质量优先 + Double-Oracle 细化 + 富价值深搜）。
//
// 核心流程：
//   1. 交替逐车 best response（improve × iters 轮）生成我方/对手基线联合动作与每车全合法命令排序；
//   2. 候选池 A / B：迭代过程动作 + 全不动 + 单车 top-K 替代 + 按 rank 和排序的协同组合（公平覆盖三车）；
//   3. 1 层精确同时行动收益矩阵 M_ij = evaluate_rich(step(s, A_i, B_j))；
//   4. Double-Oracle 混合策略最优应对细化（oracle_rounds 轮）：针对当前 FP 均衡混合分布，分别搜我方/对手
//      对混合策略的逐车最优应对并动态扩展矩阵，弥补单点 best-response 漏掉的对冲/反制组合；
//   5. 深层选择（默认 12×10×2，带正式模式 CPU 预算守卫）：对浅层优选行列做 2 回合 best-response 推演，
//      再在深层矩阵上用 Fictitious Play + 风险混合（默认 85% 均衡均值 + 15% 最坏值）选出最终指令。
//
// 依据：ExpertAnswers §六.1–§六.3（候选质量优先、联合压缩、小型收益矩阵 + 风险调整）；RULES §1（无随机可复现）。
// 参考（独立重写）：GPT-6 Astra (MIT) 的逐车 improve / FP / 3 回合推演结构；
// GPT-6.1 Sol-Ultrafast (MIT) 的 Double-Oracle 混合策略最优应对扩展思路。
#pragma once

#include "eval.hpp"
#include "kernel.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace v2 {

struct PolicyParams {
    bool enabled = true;     // V2_K_POLICY：0=旧 decision；1=本层（默认）
    int lambda_pm = 300;     // 风险权重 λ（仅 select_mode=0 用）
    int top_per_tank = 4;    // 每车取多少个单点替代进入候选池
    int pool_cap = 36;       // 每方基础候选池上限（留空间给 Double-Oracle 扩展）
    int iters = 4;           // 交替 best response 轮数（1 预热 + 3 迭代）
    int oracle_rounds = 2;   // Double-Oracle 混合策略最优应对扩展轮数（0=关）
    // 深层选择（EA §六/§九）：
    int deep_a = 12;         // 浅层矩阵后展开的我方行数（0=关）
    int deep_b = 10;         // 展开的对手列数
    int deep_plies = 2;      // 每格继续 best-response 的回合数
    int select_mode = 1;     // 0=风险分 (1−λ)E+λmin；1=fictitious play；2=regret matching 平均策略
    int fp_mean_pm = 850;    // FP 选行的均值权重（千分比），其余为最坏情况
    int sample_mode = 0;     // 0=确定性取最高分行；1=按 FP 混合策略采样（确定性状态种子 RNG）
    int budget_guard_ms = 10; // 深搜剩余预算保护阈值（CPU 毫秒；0=关；留 ~10ms 余量防正式赛超预算）
    bool opp_exploit = true; // V2_K_OPP_EXPLOIT：1=启用在线对手原型预测与利用；0=纯通用稳健基座
    int pred_w_pm = 650;     // V2_K_POLICY_PRED_W：预测利用最大混合权重（千分比，受 Delta 门与后验强度调制）
};

namespace policy_detail {

inline int env_int(const char* name, int def, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    int x = std::atoi(v);
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

inline constexpr int PCAP = 48;
inline constexpr int FP_ITERS = 200;

// 确定性状态种子 RNG（同状态同 me → 同随机序列；不使用墙钟/系统随机，保持 RULES §1 可复现）。
inline uint64_t state_seed(const State& s, int me) {
    uint64_t h = 1469598103934665603ULL;
    auto put = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    put(uint64_t(uint16_t(s.turn)));
    put(uint64_t(me));
    put(uint64_t(uint16_t(s.base_hp[0])));
    put(uint64_t(uint16_t(s.base_hp[1])));
    put(uint64_t(uint16_t(s.kills[0])));
    put(uint64_t(uint16_t(s.kills[1])));
    put(uint64_t(uint16_t(s.stars_eaten[0])));
    put(uint64_t(uint16_t(s.stars_eaten[1])));
    for (int i = 0; i < 6; ++i) {
        put(uint64_t(uint16_t(s.tank[i].pos)));
        put(uint64_t(uint16_t(s.tank[i].hp)));
        put(uint64_t(uint16_t(s.tank[i].level)));
        put(uint64_t(s.tank[i].alive ? 1u : 0u));
    }
    for (int b = 0; b < s.n_bullets; ++b) {
        put(uint64_t(uint16_t(s.bullet[b].pos)));
        put(uint64_t(uint8_t(s.bullet[b].dir)));
        put(uint64_t(uint8_t(s.bullet[b].owner)));
    }
    return h ? h : 1ULL;
}

inline uint64_t rng_next(uint64_t& x) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
}

inline int sample_counts(const int* w, int n, uint64_t& rng) {
    long long tot = 0;
    for (int i = 0; i < n; ++i)
        if (w[i] > 0) tot += w[i];
    if (tot <= 0) return 0;
    const unsigned long long r = rng_next(rng) % (unsigned long long)tot;
    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        if (w[i] > 0) acc += w[i];
        if (r < (unsigned long long)acc) return i;
    }
    return n - 1;
}

// Fictitious play：FP_ITERS 轮交替最佳响应，输出双方的使用计数 ca/cb。
inline void fp_counts(const int (*M)[PCAP], int nr, int nc, int* ca, int* cb) {
    for (int i = 0; i < PCAP; ++i) {
        ca[i] = 0;
        cb[i] = 0;
    }
    long long sa[PCAP] = {}, sb[PCAP] = {};
    int bi = 0, bj = 0;
    for (int it = 0; it < FP_ITERS; ++it) {
        ++ca[bi];
        ++cb[bj];
        for (int i = 0; i < nr; ++i) sa[i] += M[i][bj];
        for (int j = 0; j < nc; ++j) sb[j] += M[bi][j];
        bi = 0;
        for (int i = 1; i < nr; ++i)
            if (sa[i] > sa[bi]) bi = i;
        bj = 0;
        for (int j = 1; j < nc; ++j)
            if (sb[j] < sb[bj]) bj = j;
    }
}

// 行分 = mean_pm·E_{cb}[M] + (1000−mean_pm)·min_j M；返回最高分行。
inline int fp_row_from_counts(const int (*M)[PCAP], int nr, int nc, int mean_pm, const int* cb) {
    int best = 0;
    long long bestv = LLONG_MIN;
    for (int i = 0; i < nr; ++i) {
        long long sum = 0;
        int mn = INT_MAX;
        for (int j = 0; j < nc; ++j) {
            const int v = M[i][j];
            sum += (long long)v * cb[j];
            if (v < mn) mn = v;
        }
        const long long v = (long long)mean_pm * sum / FP_ITERS +
                            (long long)(1000 - mean_pm) * mn;
        if (v > bestv) {
            bestv = v;
            best = i;
        }
    }
    return best;
}

inline int fp_row(const int (*M)[PCAP], int nr, int nc, int mean_pm) {
    int ca[PCAP], cb[PCAP];
    fp_counts(M, nr, nc, ca, cb);
    return fp_row_from_counts(M, nr, nc, mean_pm, cb);
}

// Regret matching（双方 RM，固定迭代；返回平均策略的未归一化整数权重）。
inline void rm_solve(const int (*M)[PCAP], int nr, int nc, int iters, int* row_w, int* col_w) {
    double R[PCAP] = {}, C[PCAP] = {}, psum[PCAP] = {}, qsum[PCAP] = {};
    for (int it = 1; it <= iters; ++it) {
        double p[PCAP] = {}, q[PCAP] = {};
        double rp = 0;
        for (int i = 0; i < nr; ++i) {
            if (R[i] > 0) rp += R[i];
        }
        for (int i = 0; i < nr; ++i) p[i] = (rp > 0) ? (R[i] > 0 ? R[i] / rp : 0.0) : (1.0 / nr);
        double cq = 0;
        for (int j = 0; j < nc; ++j) {
            if (C[j] > 0) cq += C[j];
        }
        for (int j = 0; j < nc; ++j) q[j] = (cq > 0) ? (C[j] > 0 ? C[j] / cq : 0.0) : (1.0 / nc);
        double u[PCAP] = {}, w[PCAP] = {};
        for (int i = 0; i < nr; ++i)
            for (int j = 0; j < nc; ++j) u[i] += q[j] * M[i][j];
        for (int j = 0; j < nc; ++j)
            for (int i = 0; i < nr; ++i) w[j] += p[i] * M[i][j];
        double v = 0, vc = 0;
        for (int i = 0; i < nr; ++i) v += p[i] * u[i];
        for (int j = 0; j < nc; ++j) vc += q[j] * w[j];
        for (int i = 0; i < nr; ++i) {
            R[i] += u[i] - v;
            if (R[i] < 0) R[i] = 0;
        }
        for (int j = 0; j < nc; ++j) {
            C[j] += (vc - w[j]);
            if (C[j] < 0) C[j] = 0;
        }
        for (int i = 0; i < nr; ++i) psum[i] += p[i] * it;
        for (int j = 0; j < nc; ++j) qsum[j] += q[j] * it;
    }
    double ts = 0, cs = 0;
    for (int i = 0; i < nr; ++i) ts += psum[i];
    for (int j = 0; j < nc; ++j) cs += qsum[j];
    for (int i = 0; i < nr; ++i)
        row_w[i] = int((psum[i] / (ts > 0 ? ts : 1.0)) * 1000000.0);
    for (int j = 0; j < nc; ++j)
        col_w[j] = int((qsum[j] / (cs > 0 ? cs : 1.0)) * 1000000.0);
}

struct Choice {
    Cmd c = tank::STAY;
    int v = 0;
};

inline State step_orders(const State& s, int seat, const Orders& own, const Orders& opp) {
    State child = s;
    if (seat == 0) tank::step(child, own, opp);
    else tank::step(child, opp, own);
    return child;
}

// 逐车 best response：枚举该车所有合法命令，其余车保持 own，对手保持 opp。
inline Orders improve(const State& root, int seat, Orders own, const Orders& opp,
                      const RichMaps& maps, const RichParams& rp, std::vector<Choice>* rank) {
    for (int t = 0; t < 3; ++t) {
        const int tid = seat * 3 + t;
        Cmd cmds[tank::N_CMDS];
        const int n = tank::legal_commands(root, tid, cmds);
        int best_v = INT_MIN;
        Cmd best_c = tank::STAY;
        std::vector<Choice> ls;
        if (rank != nullptr) ls.reserve(n);
        for (int k = 0; k < n; ++k) {
            Orders trial = own;
            trial.cmd[t] = cmds[k];
            const State child = step_orders(root, seat, trial, opp);
            const int v = evaluate_rich(child, seat, maps, rp);
            if (rank != nullptr) ls.push_back({cmds[k], v});
            if (v > best_v) {
                best_v = v;
                best_c = cmds[k];
            }
        }
        own.cmd[t] = best_c;
        if (rank != nullptr) {
            std::sort(ls.begin(), ls.end(), [](const Choice& a, const Choice& b) {
                if (a.v != b.v) return a.v > b.v;
                return a.c < b.c;
            });
            rank[t] = std::move(ls);
        }
    }
    return own;
}

// Double-Oracle 混合策略逐车最优应对：最大化对敌方混合分布 (opps[k], w[k]) 的期望值。
inline Orders improve_vs_mix(const State& root, int seat, Orders own,
                             const Orders* opps, const int* weights, int n_opp,
                             const RichMaps& maps, const RichParams& rp) {
    if (n_opp <= 0) return own;
    for (int pass = 0; pass < 2; ++pass) {
        bool changed = false;
        for (int t = 0; t < 3; ++t) {
            const int tid = seat * 3 + t;
            Cmd cmds[tank::N_CMDS];
            const int n = tank::legal_commands(root, tid, cmds);
            long long best_v = LLONG_MIN;
            Cmd best_c = own.cmd[t];
            for (int k = 0; k < n; ++k) {
                Orders trial = own;
                trial.cmd[t] = cmds[k];
                long long sum = 0;
                for (int j = 0; j < n_opp; ++j) {
                    const State child = step_orders(root, seat, trial, opps[j]);
                    sum += (long long)weights[j] * evaluate_rich(child, seat, maps, rp);
                }
                if (sum > best_v) {
                    best_v = sum;
                    best_c = cmds[k];
                }
            }
            if (best_c != own.cmd[t]) {
                own.cmd[t] = best_c;
                changed = true;
            }
        }
        if (!changed) break;
    }
    return own;
}

inline bool add_pool(std::vector<Orders>& pool, const Orders& o, int cap) {
    if (int(pool.size()) >= cap) return false;
    for (const Orders& x : pool)
        if (x == o) return false;
    pool.push_back(o);
    return true;
}

// 用每车 rank 生成单点替代 + 按 rank 和升序的协同变体（公平覆盖三车）。
inline void add_variants(std::vector<Orders>& pool, const Orders& base, const std::vector<Choice> rank[3],
                         const PolicyParams& pp) {
    const int top = pp.top_per_tank;
    for (int t = 0; t < 3; ++t) {
        for (int k = 0; k < top && k < int(rank[t].size()); ++k) {
            Orders x = base;
            x.cmd[t] = rank[t][k].c;
            add_pool(pool, x, pp.pool_cap);
        }
    }
    // 按 r0+r1+r2 升序加入多车协同变体，避免词典序把第 3 辆车的变体截断
    for (int rsum = 1; rsum <= 4 && int(pool.size()) < pp.pool_cap; ++rsum) {
        for (int r0 = 0; r0 < 3 && r0 <= rsum; ++r0) {
            if (r0 >= int(rank[0].size())) continue;
            for (int r1 = 0; r1 < 3 && r0 + r1 <= rsum; ++r1) {
                if (r1 >= int(rank[1].size())) continue;
                const int r2 = rsum - r0 - r1;
                if (r2 < 0 || r2 >= 3 || r2 >= int(rank[2].size())) continue;
                Orders x = base;
                x.cmd[0] = rank[0][r0].c;
                x.cmd[1] = rank[1][r1].c;
                x.cmd[2] = rank[2][r2].c;
                add_pool(pool, x, pp.pool_cap);
                if (int(pool.size()) >= pp.pool_cap) return;
            }
        }
    }
}

}  // namespace policy_detail

inline PolicyParams init_policy_params() {
    using policy_detail::env_int;
    PolicyParams p;
    p.enabled = env_int("V2_K_POLICY", 1, 0, 1) != 0;
    p.lambda_pm = env_int("V2_K_POLICY_LAMBDA", 300, 0, 1000);
    p.top_per_tank = env_int("V2_K_POLICY_TOP", 4, 1, 12);
    p.pool_cap = env_int("V2_K_POLICY_POOL", 36, 4, 44);
    p.iters = env_int("V2_K_POLICY_ITERS", 4, 1, 6);
    p.oracle_rounds = env_int("V2_K_POLICY_ORACLE", 2, 0, 3);
    p.deep_a = env_int("V2_K_POLICY_DEEP_A", 12, 0, 20);
    p.deep_b = env_int("V2_K_POLICY_DEEP_B", 10, 0, 20);
    p.deep_plies = env_int("V2_K_POLICY_DEEP_PLIES", 2, 1, 3);
    p.select_mode = env_int("V2_K_POLICY_SELECT", 1, 0, 2);
    p.fp_mean_pm = env_int("V2_K_POLICY_FP_MEAN", 850, 0, 1000);
    p.sample_mode = env_int("V2_K_POLICY_SAMPLE", 0, 0, 1);
    p.budget_guard_ms = env_int("V2_K_POLICY_BUDGET_GUARD", 10, 0, 40);
    p.opp_exploit = env_int("V2_K_OPP_EXPLOIT", 1, 0, 1) != 0;
    p.pred_w_pm = env_int("V2_K_POLICY_PRED_W", 650, 0, 1000);
    return p;
}

// 可选预测输入（默认 nullptr = 纯通用模式，不依赖 opp_predict.hpp）。
struct PolicyPred {
    bool active = false;
    Orders pred{};
    int strength_pm = 0;  // 0..1000
};

// 决策入口（hist_ptr / pred_ptr 可选，默认 nullptr 保持无状态纯确定性以兼容单测）。
inline Orders decide_policy(const State& s, int me, const RichParams& rp, const PolicyParams& pp,
                            const int (*hist_ptr)[tank::CELLS] = nullptr,
                            const PolicyPred* pred_ptr = nullptr) {
    if (s.done) return Orders{};
    RichMaps maps;
    maps.build(s, rp, hist_ptr);
    uint64_t rng = policy_detail::state_seed(s, me);
    using namespace policy_detail;

    const bool use_pred = (pred_ptr != nullptr && pred_ptr->active && pred_ptr->strength_pm > 0);

    Orders a{}, b{};
    std::vector<Orders> poolA, poolB;
    poolA.reserve(PCAP);
    poolB.reserve(PCAP);
    std::vector<Choice> rankA[3], rankB[3];
    for (int it = 0; it < pp.iters; ++it) {
        a = improve(s, me, a, b, maps, rp, (it == pp.iters - 1) ? rankA : nullptr);
        add_pool(poolA, a, pp.pool_cap);
        b = improve(s, 1 - me, b, a, maps, rp, (it == pp.iters - 1) ? rankB : nullptr);
        add_pool(poolB, b, pp.pool_cap);
    }
    add_pool(poolA, Orders{}, pp.pool_cap);
    add_pool(poolB, Orders{}, pp.pool_cap);
    add_variants(poolA, a, rankA, pp);
    add_variants(poolB, b, rankB, pp);

    // 若在线对手预测激活：注入预测列到 B 池，并对预测动作求双起点 Best-Response + 单车变体注入 A 池
    int pred_col = -1;
    if (use_pred) {
        for (int j = 0; j < int(poolB.size()); ++j) {
            if (poolB[j] == pred_ptr->pred) {
                pred_col = j;
                break;
            }
        }
        if (pred_col < 0) {
            if (int(poolB.size()) >= PCAP) poolB.pop_back();
            pred_col = int(poolB.size());
            poolB.push_back(pred_ptr->pred);
        }
        std::vector<Choice> rankBR[3];
        Orders br1 = improve(s, me, a, pred_ptr->pred, maps, rp, rankBR);
        Orders br2 = improve(s, me, Orders{}, pred_ptr->pred, maps, rp, nullptr);
        add_pool(poolA, br1, PCAP - 2);
        add_pool(poolA, br2, PCAP - 2);
        for (int t = 0; t < 3; ++t) {
            for (int k = 0; k < 2 && k < int(rankBR[t].size()); ++k) {
                Orders x = br1;
                x.cmd[t] = rankBR[t][k].c;
                add_pool(poolA, x, PCAP - 2);
            }
        }
    }

    int na = int(poolA.size());
    int nb = int(poolB.size());
    if (na < 1 || nb < 1) return a;
    static constexpr int CAP = PCAP;
    int M[CAP][CAP];
    for (int i = 0; i < na; ++i)
        for (int j = 0; j < nb; ++j) {
            const State child = step_orders(s, me, poolA[i], poolB[j]);
            M[i][j] = evaluate_rich(child, me, maps, rp);
        }

    // ---- Double-Oracle 混合策略最优应对扩展 ----
    int fca[CAP] = {}, fcb[CAP] = {};
    if (pp.oracle_rounds > 0 && pp.select_mode == 1) {
        for (int rd = 0; rd < pp.oracle_rounds; ++rd) {
            if (pp.budget_guard_ms > 0 && tank::budget_left() < double(pp.budget_guard_ms + 8)) break;
            fp_counts(M, na, nb, fca, fcb);
            // 取对方混合策略 top-4 支撑列
            int idxB[CAP], idxA[CAP];
            for (int j = 0; j < nb; ++j) idxB[j] = j;
            for (int i = 0; i < na; ++i) idxA[i] = i;
            std::sort(idxB, idxB + nb, [&](int x, int y) {
                return fcb[x] != fcb[y] ? fcb[x] > fcb[y] : x < y;
            });
            std::sort(idxA, idxA + na, [&](int x, int y) {
                return fca[x] != fca[y] ? fca[x] > fca[y] : x < y;
            });
            Orders supB[4], supA[4];
            int wB[4], wA[4];
            int nSupB = 0, nSupA = 0;
            for (int k = 0; k < nb && nSupB < 4; ++k) {
                if (fcb[idxB[k]] <= 0) break;
                supB[nSupB] = poolB[idxB[k]];
                wB[nSupB] = fcb[idxB[k]];
                ++nSupB;
            }
            for (int k = 0; k < na && nSupA < 4; ++k) {
                if (fca[idxA[k]] <= 0) break;
                supA[nSupA] = poolA[idxA[k]];
                wA[nSupA] = fca[idxA[k]];
                ++nSupA;
            }
            bool added = false;
            if (nSupB > 0 && na < CAP) {
                Orders a_br = improve_vs_mix(s, me, poolA[idxA[0]], supB, wB, nSupB, maps, rp);
                if (add_pool(poolA, a_br, CAP)) {
                    for (int j = 0; j < nb; ++j) {
                        const State child = step_orders(s, me, poolA[na], poolB[j]);
                        M[na][j] = evaluate_rich(child, me, maps, rp);
                    }
                    ++na;
                    added = true;
                }
            }
            if (nSupA > 0 && nb < CAP) {
                Orders b_br = improve_vs_mix(s, 1 - me, poolB[idxB[0]], supA, wA, nSupA, maps, rp);
                if (add_pool(poolB, b_br, CAP)) {
                    for (int i = 0; i < na; ++i) {
                        const State child = step_orders(s, me, poolA[i], poolB[nb]);
                        M[i][nb] = evaluate_rich(child, me, maps, rp);
                    }
                    ++nb;
                    added = true;
                }
            }
            if (!added) break;
        }
    }

    long long row_score[CAP] = {};
    int best = -1;
    long long best_score = 0, best_min = 0, best_sum = 0;
    for (int i = 0; i < na; ++i) {
        long long sum = 0;
        int mn = INT_MAX;
        for (int j = 0; j < nb; ++j) {
            const int v = M[i][j];
            sum += v;
            if (v < mn) mn = v;
        }
        const long long l = pp.lambda_pm;
        const long long score = ((1000LL - l) * sum + l * (long long)mn * nb) / nb;
        row_score[i] = score;
        if (best < 0 || score > best_score ||
            (score == best_score && (mn > best_min || (mn == best_min && sum > best_sum)))) {
            best = i;
            best_score = score;
            best_min = mn;
            best_sum = sum;
        }
    }
    if (best < 0) return a;
    int rma[CAP] = {}, rmc[CAP] = {};
    int best_rob = best;
    int best_bay = best;
    if (pp.select_mode == 1) {
        fp_counts(M, na, nb, fca, fcb);
        best_rob = fp_row_from_counts(M, na, nb, pp.fp_mean_pm, fcb);
        best = best_rob;
        if (use_pred && pred_col >= 0 && pred_col < nb) {
            long long vr[CAP] = {}, vb[CAP] = {};
            for (int i = 0; i < na; ++i) {
                long long sum = 0;
                int mn = INT_MAX;
                for (int j = 0; j < nb; ++j) {
                    const int v = M[i][j];
                    sum += (long long)v * fcb[j];
                    if (v < mn) mn = v;
                }
                vr[i] = (long long)pp.fp_mean_pm * sum / FP_ITERS +
                        (long long)(1000 - pp.fp_mean_pm) * mn;
                vb[i] = (long long)M[i][pred_col] * 1000LL;
            }
            best_bay = 0;
            for (int i = 1; i < na; ++i)
                if (vb[i] > vb[best_bay]) best_bay = i;
            // Delta_exploit 门控（×1000 × ×10 = 10000 每 1.0 eval 分）：收益越大利用权重越高
            const long long delta = vb[best_bay] - vb[best_rob];
            long long gate_pm = 0;
            if (delta > 30000LL) {
                gate_pm = std::min(1000LL, ((delta - 30000LL) * 1000LL) / 220000LL);
                if (gate_pm < 300LL) gate_pm = 300LL;
            }
            const long long lam_pm = ((long long)pred_ptr->strength_pm * pp.pred_w_pm * gate_pm) / 1000000LL;
            long long bestv = LLONG_MIN;
            for (int i = 0; i < na; ++i) {
                const long long v = ((1000LL - lam_pm) * vr[i] + lam_pm * vb[i]) / 1000LL;
                if (v > bestv) {
                    bestv = v;
                    best = i;
                }
            }
        }
    } else if (pp.select_mode == 2) {
        rm_solve(M, na, nb, 512, rma, rmc);
        best = 0;
        for (int i = 1; i < na; ++i)
            if (rma[i] > rma[best]) best = i;
    }
    if (pp.deep_a <= 0 || pp.deep_b <= 0) {
        if (pp.sample_mode && pp.select_mode == 1) best = sample_counts(fca, na, rng);
        if (pp.sample_mode && pp.select_mode == 2) best = sample_counts(rma, na, rng);
        return poolA[best];
    }

    // ---- 深层选择：对浅层优选行列做 1..deep_plies 回合 best-response 推演 ----
    int rows[CAP], cols[CAP];
    for (int i = 0; i < na; ++i) rows[i] = i;
    for (int j = 0; j < nb; ++j) cols[j] = j;
    if (pp.select_mode != 0) {
        long long ar[CAP] = {}, br[CAP] = {};
        if (pp.select_mode == 1) {
            for (int i = 0; i < na; ++i) {
                long long sum = 0;
                int mn = INT_MAX;
                for (int j = 0; j < nb; ++j) {
                    sum += (long long)M[i][j] * fcb[j];
                    if (M[i][j] < mn) mn = M[i][j];
                }
                ar[i] = (long long)pp.fp_mean_pm * sum / FP_ITERS +
                        (long long)(1000 - pp.fp_mean_pm) * mn;
            }
            for (int j = 0; j < nb; ++j) {
                long long sum = 0;
                int mx = INT_MIN;
                for (int i = 0; i < na; ++i) {
                    sum += (long long)M[i][j] * fca[i];
                    if (M[i][j] > mx) mx = M[i][j];
                }
                br[j] = (long long)pp.fp_mean_pm * sum / FP_ITERS +
                        (long long)(1000 - pp.fp_mean_pm) * mx;
            }
        } else {
            for (int i = 0; i < na; ++i) ar[i] = rma[i];
            for (int j = 0; j < nb; ++j) br[j] = rmc[j];
        }
        std::sort(rows, rows + na, [&](int x, int y) {
            if (ar[x] != ar[y]) return ar[x] > ar[y];
            return x < y;
        });
        std::sort(cols, cols + nb, [&](int x, int y) {
            if (br[x] != br[y]) return br[x] < br[y];
            return x < y;
        });
    } else {
        std::sort(rows, rows + na, [&](int x, int y) {
            if (row_score[x] != row_score[y]) return row_score[x] > row_score[y];
            return x < y;
        });
    }
    auto move_front = [](int* arr, int len, int val) {
        int p = -1;
        for (int i = 0; i < len; ++i)
            if (arr[i] == val) { p = i; break; }
        if (p > 0) {
            for (int i = p; i > 0; --i) arr[i] = arr[i - 1];
            arr[0] = val;
        }
    };
    if (use_pred) {
        move_front(rows, na, best_rob);
        move_front(rows, na, best_bay);
    }
    move_front(rows, na, best);
    if (pp.select_mode == 0) {
        long long col_mean[CAP] = {};
        for (int j = 0; j < nb; ++j) {
            long long sum = 0;
            for (int i = 0; i < na; ++i) sum += M[i][j];
            col_mean[j] = sum;
        }
        std::sort(cols, cols + nb, [&](int x, int y) {
            if (col_mean[x] != col_mean[y]) return col_mean[x] < col_mean[y];
            return x < y;
        });
    }
    // 强制保留预测列在深搜列首位 cols[0]，保证深层 3 回合矩阵一定评估精确预测动作
    if (use_pred && pred_col >= 0 && pred_col < nb) {
        move_front(cols, nb, pred_col);
    }

    // 首回合双方都在出生点、无近战交锋，深搜用 6×4 即可（把首回合整体 CPU 压到 ~28ms 内）
    const int eff_da = (s.turn == 0) ? std::min(pp.deep_a, 6) : pp.deep_a;
    const int eff_db = (s.turn == 0) ? std::min(pp.deep_b, 4) : pp.deep_b;
    const int nr = std::min(eff_da, na);
    const int nc = std::min(eff_db, nb);
    int deep[CAP][CAP] = {};
    const int w_init = (pp.deep_plies == 1) ? 40 : (pp.deep_plies == 2 ? 25 : 15);
    const int w_step[3] = {
        (pp.deep_plies == 1) ? 60 : (pp.deep_plies == 2 ? 30 : 20),
        (pp.deep_plies == 2) ? 45 : 30,
        35
    };
    int done_rows = nr;
    for (int x = 0; x < nr; ++x) {
        bool cut = false;
        for (int y = 0; y < nc; ++y) {
            if (pp.budget_guard_ms > 0 && tank::budget_left() < double(pp.budget_guard_ms)) {
                done_rows = x;
                cut = true;
                break;
            }
            State n = step_orders(s, me, poolA[rows[x]], poolB[cols[y]]);
            if (n.done) {
                deep[x][y] = evaluate_rich(n, me, maps, rp) * 100;
                continue;
            }
            long long v = (long long)evaluate_rich(n, me, maps, rp) * w_init;
            for (int d = 0; d < pp.deep_plies; ++d) {
                Orders aa{}, bb{};
                aa = improve(n, me, aa, bb, maps, rp, nullptr);
                bb = improve(n, 1 - me, bb, aa, maps, rp, nullptr);
                aa = improve(n, me, aa, bb, maps, rp, nullptr);
                n = step_orders(n, me, aa, bb);
                if (n.done) {
                    v = (long long)evaluate_rich(n, me, maps, rp) * 100;
                    break;
                }
                v += (long long)evaluate_rich(n, me, maps, rp) * w_step[d];
            }
            deep[x][y] = int(v);
        }
        if (cut) break;
    }
    if (done_rows <= 0) return poolA[best];
    const int eff_nr = done_rows;

    int drow = 0;
    if (pp.select_mode == 1) {
        int dca[CAP] = {}, dcb[CAP] = {};
        fp_counts(deep, eff_nr, nc, dca, dcb);
        drow = fp_row_from_counts(deep, eff_nr, nc, pp.fp_mean_pm, dcb);
        if (use_pred && pred_col >= 0 && cols[0] == pred_col) {
            long long vrd[CAP] = {}, vbd[CAP] = {};
            for (int x = 0; x < eff_nr; ++x) {
                long long sum = 0;
                int mn = INT_MAX;
                for (int y = 0; y < nc; ++y) {
                    const int v = deep[x][y];
                    sum += (long long)v * dcb[y];
                    if (v < mn) mn = v;
                }
                vrd[x] = (long long)pp.fp_mean_pm * sum / FP_ITERS +
                         (long long)(1000 - pp.fp_mean_pm) * mn;
                vbd[x] = (long long)deep[x][0] * 1000LL;
            }
            int dbay = 0;
            for (int x = 1; x < eff_nr; ++x)
                if (vbd[x] > vbd[dbay]) dbay = x;
            // deep 值已乘 100，故 1.0 eval 分 = 1000000 单位
            const long long delta = vbd[dbay] - vbd[drow];
            long long gate_pm = 0;
            if (delta > 3000000LL) {
                gate_pm = std::min(1000LL, ((delta - 3000000LL) * 1000LL) / 22000000LL);
                if (gate_pm < 300LL) gate_pm = 300LL;
            }
            const long long lam_pm = ((long long)pred_ptr->strength_pm * pp.pred_w_pm * gate_pm) / 1000000LL;
            long long bestv = LLONG_MIN;
            for (int x = 0; x < eff_nr; ++x) {
                const long long v = ((1000LL - lam_pm) * vrd[x] + lam_pm * vbd[x]) / 1000LL;
                if (v > bestv) {
                    bestv = v;
                    drow = x;
                }
            }
        }
        if (pp.sample_mode) drow = sample_counts(dca, eff_nr, rng);
        return poolA[rows[drow]];
    }
    if (pp.select_mode == 2) {
        int dra[CAP] = {}, drc[CAP] = {};
        rm_solve(deep, eff_nr, nc, 512, dra, drc);
        drow = 0;
        for (int x = 1; x < eff_nr; ++x)
            if (dra[x] > dra[drow]) drow = x;
        if (pp.sample_mode) drow = sample_counts(dra, eff_nr, rng);
        return poolA[rows[drow]];
    }
    long long dbest = LLONG_MIN, dbest_min = 0, dbest_sum = 0;
    for (int x = 0; x < eff_nr; ++x) {
        long long sum = 0;
        int mn = INT_MAX;
        for (int y = 0; y < nc; ++y) {
            const int v = deep[x][y];
            sum += v;
            if (v < mn) mn = v;
        }
        const long long l = pp.lambda_pm;
        const long long score = ((1000LL - l) * sum + l * (long long)mn * nc) / nc;
        if (x == 0 || score > dbest ||
            (score == dbest && (mn > dbest_min || (mn == dbest_min && sum > dbest_sum)))) {
            drow = x;
            dbest = score;
            dbest_min = mn;
            dbest_sum = sum;
        }
    }
    return poolA[rows[drow]];
}

}  // namespace v2
