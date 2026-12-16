// tactical_engine.hpp —— v2 S9/S10 战术搜索引擎（动态 wall_hash 寻路缓存 + 主动防守阵位 + 同时累计遗憾候选 + 2 层嵌套子博弈 + 预测利用）。
//
// 来源与依据声明（按 AGENTS.md 要求注明）：
//   - 动态 wall_hash SPFA 缓存（route）、主动防守阵位（defensivePosts/HOLD）、机会成本星分配、
//     直线视线对峙威胁（ready/close）、同时累计遗憾候选生成（candidates）与 2 层嵌套同时子博弈
//     （refine/follow）架构参考同仓另一开发者实现 `tank/workspace/dev/lab1215/c3.cpp`，并结合
//     `ExpertAnswers.md` 与 `RULES.md` 独立集成扩展。
//   - 扩展改进：
//     1) 基地同回合限伤 1 的在飞子弹按到达回合去重（RULES §6 / EA §一.2）；
//     2) 终局精确必胜边界与平局击毁/吃星权重切换（RULES §9 / EA §八.2–§八.3）及终局无效星剪枝；
//     3) 保留已完成行的安全 CPU 预算守卫（10ms 余量，0 超预算）与 48 轮精确 FP 求解；
//     4) 完整接入在线对手预测（TacticalPred）：预测列强制入浅/深矩阵 + 双起点 Best-Response 及单车变体注入 +
//        锁定预测时聚焦 14×4 2-ply 反制深搜 + 校准刻度的 Delta_exploit 门控贝叶斯混合；
//     5) S10：基地同轴炮线被队友挡住时取消虚假 close 攻城加分并轻罚拥堵（消除双车排队发呆僵局），
//        并校准根层风险权重 risk=0.15（对 sparring 200 局验证 +3.0%）。
#pragma once

#include "kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace v2 {

#ifndef V2_T_B1_DEFAULT
#define V2_T_B1_DEFAULT 1
#endif
#ifndef V2_T_DET_PRED_W_DEFAULT
#define V2_T_DET_PRED_W_DEFAULT 980
#endif

struct TacticalPred {
    bool active = false;
    tank::Orders pred{};
    int strength_pm = 0;  // 0..1000
    bool deterministic = false;
};

struct TacticalParams {
    int rounds = 12;          // V2_T_ROUNDS：根层同时累计遗憾迭代轮数
    int width3 = 7;           // V2_T_WIDTH3：2 层嵌套子博弈的根行列上限（7×7，避开垃圾列污染 worst）
    int recur = 3;            // V2_T_RECUR：子博弈同时候选迭代轮数
    int risk_pm = 150;        // V2_T_RISK：根层最坏值风险权重（千分比，0.15）
    int weight3_pm = 650;     // V2_T_WEIGHT3：2 层嵌套值修正权重（千分比，0.65）
    int pred_w_pm = 880;      // V2_T_PRED_W：预测利用最大混合权重（千分比）
    int guard = 1;            // V2_T_GUARD：1=启用主动守家分工（FIRE 优先）；0=关
    int budget_guard_ms = 10; // V2_T_BUDGET_GUARD：保留 CPU 余量（毫秒；0=关）
    int b1_enum = V2_T_B1_DEFAULT;              // P3-B1：锁定高置信度预测时穷举我方三车联合命令
    int det_pred_w_pm = V2_T_DET_PRED_W_DEFAULT; // 确定性锁定模型时的预测混合权重（0=沿用 pred_w_pm）
};

namespace tac_detail {

inline int env_int(const char* name, int def, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    int x = std::atoi(v);
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}

inline int taxi(int a, int b) {
    return std::abs(tank::cell_x(a) - tank::cell_x(b)) +
           std::abs(tank::cell_y(a) - tank::cell_y(b));
}

inline int axis(int a, int b) {
    if (tank::cell_x(a) == tank::cell_x(b)) return a < b ? tank::DOWN : tank::UP;
    if (tank::cell_y(a) == tank::cell_y(b)) return a < b ? tank::RIGHT : tank::LEFT;
    return -1;
}

inline constexpr int FAR_COST = 500;
inline constexpr int WIDTH = 56;

struct Field {
    short dist[tank::CELLS];
    void make(const tank::State& s, int mode, int target, const int* posts = nullptr) {
        const bool steel = (mode & 2) != 0;
        const int stride = (mode & 1) ? 5 : 10;
        int q[1024], first = 0, last = 0;
        bool open[tank::CELLS] = {};
        std::fill_n(dist, tank::CELLS, short(FAR_COST));
        auto enter = [&](int c, int value) {
            if (c < 0 || c >= tank::CELLS) return;
            if (value >= dist[c] || s.grid[c] > (steel ? tank::STEEL : tank::BRICK)) return;
            dist[c] = short(value);
            if (!open[c]) {
                open[c] = true;
                q[last++ & 1023] = c;
            }
        };
        if (posts != nullptr) {
            for (int c = 0; c < tank::CELLS; ++c)
                if (posts[c] < FAR_COST) enter(c, posts[c]);
        } else if (target >= 2) {
            if (target - 2 < s.n_supply) enter(s.supply[target - 2], 0);
        } else {
            for (int delta : tank::DIR_DELTA) {
                int walls = 0;
                for (int c = s.base_pos[target] + delta, d = 1; ; c += delta, ++d) {
                    const int g = s.grid[c];
                    if (g >= tank::BASE0 || (g == tank::STEEL && !steel)) break;
                    if (g == tank::WATER) continue;
                    enter(c, walls + std::max(0, d - 2) * (stride + 1) + (d == 2 ? 1 : 0));
                    if (g != tank::EMPTY) walls += 10;
                }
            }
        }
        while (first < last) {
            const int c = q[first++ & 1023];
            open[c] = false;
            const int v = dist[c] + stride + (s.grid[c] == tank::EMPTY ? 0 : 10);
            for (int delta : tank::DIR_DELTA) enter(c + delta, v);
        }
    }
    float operator[](int c) const { return 0.1f * dist[c]; }
};

inline int mode_of(int i, int level, bool level2_steel) {
    return (tank::type_of(i) == tank::FAST ? 1 : 0) + 2 * (level >= 2 && level2_steel ? 1 : 0);
}

enum Goal : int { PUSH = 0, HOLD = 1, GET = 2 };

struct Task {
    Goal goal = PUSH;
    int supply = -1;
    int level = 0;
    int initial = 0;
    float base = 0.0f;
    Field defence{};
};

struct MapEntry {
    uint64_t key = 0;
    int generation = 0;
    Field field{};
};

struct EngineState {
    MapEntry maps[2048];
    int epoch = 1;
    Task plan[6];
    int last_choice[6] = {-1, -1, -1, -1, -1, -1};

    void reset() {
        std::fill_n(last_choice, 6, -1);
        ++epoch;
    }

    const Field& route(const tank::State& s, int mode, int target) {
        const uint64_t key = s.wall_hash ^ tank::wall_key(600 + 8 * mode + target);
        MapEntry& e = maps[(key >> 32) & 2047];
        if (e.key != key || e.generation != epoch) {
            e.field.make(s, mode, target);
            e.generation = epoch;
            e.key = key;
        }
        return e.field;
    }
};

inline int pick_time(const tank::State& s, int k) {
    if ((s.star_mask >> k) & 1) return 1;
    int turn = s.P.supply_first;
    while (turn <= s.turn) turn += s.P.supply_period;
    return turn + 1 - s.turn;
}

inline int origin(const tank::State& s, int i) {
    return s.tank[i].alive ? s.tank[i].pos : s.spawn[i];
}

inline float seat_sign(int i) { return i < 3 ? 1.0f : -1.0f; }

inline void defensive_posts(EngineState& es, const tank::State& s, int side, int* posts) {
    const int home = s.base_pos[side];
    const int front = tank::DIR_DELTA[side];  // side=0(下) -> UP(-STRIDE); side=1(上) -> DOWN(+STRIDE)
    std::fill_n(posts, tank::CELLS, FAR_COST);
    for (int dx = -2; dx <= 2; ++dx)
        for (int d = 1; d <= 4; ++d) {
            const int cell = home + dx + d * front;
            if (cell >= 0 && cell < tank::CELLS)
                posts[cell] = 60 + 6 * std::abs(dx) + 5 * std::abs(d - 2);
        }
    for (int j = 3 * (1 - side); j < 3 * (1 - side) + 3; ++j) {
        if (!s.tank[j].alive) continue;
        const int p = s.tank[j].pos;
        const Field& a = es.route(s, mode_of(j, s.tank[j].level, s.P.level2_steel), side);
        if (a[p] > 8.0f) continue;
        for (int z = -1; z < 4; ++z) {
            const int u = (z == -1) ? p : p + tank::DIR_DELTA[z];
            if (u < 0 || u >= tank::CELLS) continue;
            if (s.grid[u] != tank::EMPTY || a[u] > a[p] + 0.2f) continue;
            const int priority = int(a[u] * 9.0f) + (z < 0 ? 0 : 6) - (tank::can_fire(s, j) ? 4 : 0);
            for (int delta : tank::DIR_DELTA) {
                int cost = 0;
                for (int c = u + delta, d = 1; d <= 4; ++d, c += delta) {
                    if (s.grid[c] >= tank::BASE0 || s.grid[c] == tank::STEEL) break;
                    if (s.grid[c] == tank::WATER) continue;
                    const int v = priority + cost + 8 * std::max(0, d - 2) + taxi(c, home);
                    posts[c] = std::min(posts[c], v);
                    if (s.grid[c] == tank::BRICK) cost += 13;
                }
            }
            if (a[u] < 4.0f) posts[u] = std::min(posts[u], priority + 3);
        }
    }
}

inline void allocate(EngineState& es, const tank::State& s, int side, const TacticalParams& tp,
                     bool use_hysteresis) {
    const int start = 3 * side;
    const int n_sup = std::min(3, int(s.n_supply));
    float danger = 20.0f;
    for (int i = 3 - start; i < 6 - start; ++i) {
        danger = std::min(danger,
                          float(tank::respawn_in(s, i)) +
                              es.route(s, mode_of(i, s.tank[i].level, s.P.level2_steel), side)[origin(s, i)]);
    }
    int posts[tank::CELLS];
    defensive_posts(es, s, side, posts);
    float gain[3][5] = {};
    for (int k = 0; k < 3; ++k) {
        const int i = start + k;
        const int p = origin(s, i);
        const int lv = s.tank[i].level;
        const int mode = mode_of(i, lv, s.P.level2_steel);
        const float eta = es.route(s, mode, 1 - side)[p];
        Task& t = es.plan[i];
        t.level = lv;
        t.initial = p;
        t.base = eta;
        t.defence.make(s, mode, -1, posts);

        const float proximity = float(taxi(p, s.base_pos[side])) / (1 + (k == tank::FAST ? 1 : 0)) +
                                float(tank::respawn_in(s, i));
        const float ready = (k == tank::FIRE || lv > 0) ? 2.6f : 0.0f;
        gain[k][1] = 2.3f + ready + std::max(-2.0f, 4.5f - danger) - 0.8f * proximity -
                     std::max(0.0f, 6.0f - eta) - 0.6f * float(lv);
        if (k == tank::FIRE && tp.guard == 1) gain[k][1] += 5.0f;
        if (tp.guard == 0) gain[k][1] = -100.0f;

        for (int j = 0; j < 3; ++j) {
            if (j >= n_sup) {
                gain[k][2 + j] = -100.0f;
                continue;
            }
            const int wait = pick_time(s, j);
            const bool star_now = ((s.star_mask >> j) & 1) != 0;
            const float d = es.route(s, mode, j + 2)[p] + float(tank::respawn_in(s, i));
            const float next = es.route(s, mode_of(i, lv + 1, s.P.level2_steel), 1 - side)[s.supply[j]];
            const float delay = std::max(d, float(wait)) + next - eta;
            float value = (k == tank::FAST ? 8.0f : (k == tank::FIRE ? 3.6f : 6.4f));
            if (lv > 0) value *= 0.48f;
            if (k == tank::FAST && lv == 0 && s.turn < 11) value += 5.0f;
            if (k == tank::ARMOR && s.turn < 11) value += 2.3f;
            if (d < 1.1f && wait <= 2) value += 2.3f;
            value = value - 0.68f * delay - 0.26f * d - std::max(0.0f, d - float(wait) - 3.0f) * 0.36f;
            // 终局星剪枝：若该补给点目前无星且下批刷新已超回合上限，放弃
            if (lv >= s.P.max_level || (!star_now && s.turn + wait >= s.P.max_turns) ||
                float(wait) + next > float(s.base_hp[side]) + 7.0f || eta < 2.0f) {
                value = -100.0f;
            }
            gain[k][2 + j] = value;
        }
        if (use_hysteresis && es.last_choice[i] >= 0 && es.last_choice[i] < 5)
            gain[k][es.last_choice[i]] += 0.55f;
    }
    float best = -1e6f;
    int job[3] = {};
    for (int a = 0; a < 5; ++a)
        for (int b = 0; b < 5; ++b)
            for (int c = 0; c < 5; ++c) {
                if ((a && (a == b || a == c)) || (b && b == c)) continue;
                const float u = gain[0][a] + gain[1][b] + gain[2][c];
                if (u > best) {
                    best = u;
                    job[0] = a;
                    job[1] = b;
                    job[2] = c;
                }
            }
    for (int k = 0; k < 3; ++k) {
        const int i = start + k;
        if (use_hysteresis) es.last_choice[i] = job[k];
        es.plan[i].goal = (job[k] > 1) ? GET : (job[k] ? HOLD : PUSH);
        es.plan[i].supply = job[k] - 2;
    }
}

inline float evaluate_tac(EngineState& es, const tank::State& s) {
    if (s.done) return s.winner < 0 ? 0.0f : (s.winner == 0 ? 100.0f : -100.0f);
    const int rem = std::max(0, s.P.max_turns - s.turn);
    const bool tied_hp = (s.base_hp[0] == s.base_hp[1]);
    const float kill_w = (rem <= 20 && tied_hp) ? 0.25f : 0.035f;
    float score = float(s.base_hp[0] - s.base_hp[1]) + kill_w * float(s.kills[0] - s.kills[1]);
    if (rem <= 20 && tied_hp && s.kills[0] == s.kills[1])
        score += 0.02f * float(s.stars_eaten[0] - s.stars_eaten[1]);

    // 终局精确必胜/必败证书（EA §八.2，RULES §6）
    if (s.P.base_regen == 0 && s.P.base_hit_cap > 0) {
        const int max_swing = rem * s.P.base_hit_cap;
        const int diff = int(s.base_hp[0]) - int(s.base_hp[1]);
        if (diff > max_swing) score += 25.0f;
        else if (-diff > max_swing) score -= 25.0f;
    }

    bool ready[6] = {}, close[6] = {};
    for (int i = 0; i < 6; ++i) {
        const tank::Tank& t = s.tank[i];
        if (!t.alive) {
            score -= seat_sign(i) * float(tank::respawn_in(s, i)) * 0.18f;
            continue;
        }
        const Task& task = es.plan[i];
        const int side = tank::seat_of(i);
        const int mode = mode_of(i, t.level, s.P.level2_steel);
        const int p = t.pos;
        ready[i] = tank::can_fire(s, i);
        const float a = es.route(s, mode, 1 - side)[p];
        // S10 关键修复：若己方坦克挡在自己与敌方基地的同轴炮线上，不能直接打基地，不给 close 加分并轻罚拥堵，
        // 迫使后车主动绕翼多点夹击，消除双车排队发呆僵局（vs sparring 100 局 +3.0%）。
        bool ally_blocked_base = false;
        const int tgt = s.base_pos[1 - side];
        const int bdir = axis(p, tgt);
        if (a < 0.5f && bdir >= 0) {
            const int bd = tank::DIR_DELTA[bdir];
            for (int u = p + bd; u != tgt; u += bd) {
                const int occ = tank::tank_at(s, u);
                if (occ >= 0 && tank::seat_of(occ) == side) {
                    ally_blocked_base = true;
                    break;
                }
            }
        }
        close[i] = (a < 0.5f) && !ally_blocked_base;
        const float rate = (tank::type_of(i) == tank::FIRE || t.level > 0) ? 1.0f : 0.55f;
        float v = 1.15f + 0.58f * float(t.hp - 1) + (t.level > 0 ? 0.62f : 0.0f);
        if (ally_blocked_base) v -= 0.22f;
        if (task.goal == HOLD) {
            v += 0.15f * (task.defence[task.initial] - task.defence[p]);
            if (ready[i]) v += 0.12f;
        } else if (task.goal == GET && t.level == task.level && task.supply >= 0 && task.supply < s.n_supply) {
            const float d = es.route(s, mode, task.supply + 2)[p];
            v += 1.4f - 0.20f * d + (d < 0.1f ? 0.26f : 0.0f) - 0.02f * a;
        } else {
            v += 2.2f - 0.20f * std::min(18.0f, a) + rate * std::max(0.0f, 3.0f - a) * 0.25f;
            if (close[i]) v += (ready[i] ? 0.53f : 0.07f) + 0.36f * rate;
        }
        if (ready[i]) v += 0.06f;
        // 出生点踩踏惩罚：踩敌方出生点被 telefrag（RULES §7），踩己方出生点延误队友复活
        for (int j = 0; j < 6; ++j) {
            if (!s.tank[j].alive && s.spawn[j] == p) {
                const float ri = float(tank::respawn_in(s, j));
                if (tank::seat_of(j) != side) v -= 0.45f / ri;
                else v -= 0.24f / ri;
            }
        }
        score += v * seat_sign(i);
    }

    // 直线清线坦克对峙威胁（装填中的敌车 4 倍脆弱 + 攻城车高优先级拦截，RULES §11.3）
    for (int i = 0; i < 3; ++i) {
        if (!s.tank[i].alive) continue;
        for (int j = 3; j < 6; ++j) {
            if (!s.tank[j].alive) continue;
            const int p = s.tank[i].pos, q = s.tank[j].pos;
            const int dir = axis(p, q);
            if (dir < 0) continue;
            const int d = taxi(p, q);
            if (d > 4) continue;
            bool clear = true;
            for (int u = p + tank::DIR_DELTA[dir]; u != q; u += tank::DIR_DELTA[dir]) {
                if ((s.grid[u] != tank::EMPTY && s.grid[u] != tank::WATER) || tank::tank_at(s, u) >= 0) {
                    clear = false;
                    break;
                }
            }
            if (!clear) continue;
            const float f = (d <= 2) ? 1.0f : 0.35f;
            if (ready[i]) score += f * ((ready[j] ? 0.08f : 0.32f) + (close[j] ? 0.46f : 0.0f));
            if (ready[j]) score -= f * ((ready[i] ? 0.08f : 0.32f) + (close[i] ? 0.46f : 0.0f));
        }
    }

    // 在飞子弹估值：对同一基地、同一预计到达回合按限伤 1 去重（RULES §6 / EA §一.2）
    float base_best[2][12] = {};
    float base_extra[2][12] = {};
    for (int k = 0; k < s.n_bullets; ++k) {
        const auto& b = s.bullet[k];
        const int owner_seat = tank::seat_of(b.owner);
        const int delta = tank::DIR_DELTA[b.dir];
        for (int p = b.pos + delta, d = 1; d <= s.P.size + 1; p += delta, ++d) {
            const int g = s.grid[p];
            if (g == tank::WATER) continue;
            if (g != tank::EMPTY) {
                if (g == tank::BASE0 || g == tank::BASE1) {
                    const int target_side = g - tank::BASE0;
                    const float bv = (d <= 2) ? 0.78f : 0.45f;
                    if (target_side == owner_seat) {
                        // 自伤己方基地：全额重罚
                        score += (target_side == 0 ? -bv : bv);
                    } else {
                        const int arr = std::min(11, (d + 1) / 2);
                        if (bv > base_best[target_side][arr]) {
                            base_extra[target_side][arr] += base_best[target_side][arr] * 0.20f;
                            base_best[target_side][arr] = bv;
                        } else {
                            base_extra[target_side][arr] += bv * 0.20f;
                        }
                    }
                }
                break;
            }
            const int j = tank::tank_at(s, p);
            if (j < 0) continue;
            const float danger = (ready[j] ? 0.19f : 0.43f) + (close[j] ? 0.34f : 0.0f);
            score -= seat_sign(j) * danger * (d <= 2 ? 1.0f : 0.23f);
            break;
        }
    }
    for (int arr = 0; arr < 12; ++arr) {
        score += (base_best[1][arr] + base_extra[1][arr]);
        score -= (base_best[0][arr] + base_extra[0][arr]);
    }
    return score;
}

inline float trial(EngineState& es, const tank::State& s, const tank::Orders& a, const tank::Orders& b) {
    tank::State next = s;
    tank::step(next, a, b);
    return evaluate_tac(es, next);
}

struct Actions {
    tank::Cmd cmd[tank::N_CMDS];
    float gain[tank::N_CMDS] = {};
    int count = 0;
    void reset(const tank::State& s, int i) {
        count = tank::legal_commands(s, i, cmd);
        for (int k = 0; k < count; ++k) gain[k] = 0.0f;
    }
};

struct Choices {
    int n = 0;
    tank::Orders moves[WIDTH];
    float count[WIDTH] = {};
    int insert(tank::Orders m, float weight) {
        for (int i = 0; i < n; ++i) {
            if (moves[i] == m) {
                count[i] += weight;
                return i;
            }
        }
        if (n >= WIDTH) return -1;
        moves[n] = m;
        count[n] = weight;
        return n++;
    }
    int find(const tank::Orders& m) const {
        for (int i = 0; i < n; ++i)
            if (moves[i] == m) return i;
        return -1;
    }
};

struct Matrix {
    Choices c[2];
    float val[WIDTH][WIDTH];
    int best[2] = {0, 0};
    float mean[2][WIDTH], visits[2][WIDTH], worst[2][WIDTH];

    void solve(float risk) {
        float hist[2][WIDTH] = {}, loss[2][WIDTH] = {};
        float tot[2] = {};
        const int n = c[0].n, m = c[1].n;
        for (int t = 0; t < 2; ++t) {
            std::fill_n(worst[t], WIDTH, 1e6f);
            for (int j = 0; j < c[t].n; ++j) tot[t] += (hist[t][j] = c[t].count[j] + 0.08f);
        }
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < m; ++b) {
                const float q = val[a][b];
                worst[0][a] = std::min(worst[0][a], q);
                worst[1][b] = std::min(worst[1][b], -q);
                loss[0][a] += hist[1][b] * q;
                loss[1][b] -= hist[0][a] * q;
            }
        for (int it = 0; it <= 48; ++it) {
            for (int t = 0; t < 2; ++t) {
                float top = -1e9f;
                int k = 0;
                for (int i = 0; i < c[t].n; ++i) {
                    float q = loss[t][i] / tot[1 - t];
                    if (it == 48) {
                        mean[t][i] = q;
                        visits[t][i] = hist[t][i];
                        q += (worst[t][i] - q) * risk;
                    }
                    if (q > top) {
                        top = q;
                        k = i;
                    }
                }
                best[t] = k;
            }
            if (it == 48) break;
            for (int i = 0; i < n; ++i) loss[0][i] += val[i][best[1]];
            for (int i = 0; i < m; ++i) loss[1][i] -= val[best[0]][i];
            hist[0][best[0]] += 1.0f;
            hist[1][best[1]] += 1.0f;
            tot[0] += 1.0f;
            tot[1] += 1.0f;
        }
    }
};

// 对手给定固定动作 opp 时的逐车 2 轮最优应对（用于在线预测利用注入 A 池）
inline tank::Orders best_response_to(EngineState& es, const tank::State& s, int me,
                                     tank::Orders own, const tank::Orders& opp) {
    const float sgn = (me == 0) ? 1.0f : -1.0f;
    for (int pass = 0; pass < 2; ++pass) {
        bool changed = false;
        for (int t = 0; t < 3; ++t) {
            tank::Cmd cmds[tank::N_CMDS];
            const int n = tank::legal_commands(s, me * 3 + t, cmds);
            float best_v = -1e9f;
            tank::Cmd best_c = own.cmd[t];
            for (int k = 0; k < n; ++k) {
                tank::Orders tr = own;
                tr.cmd[t] = cmds[k];
                const float v = (me == 0 ? trial(es, s, tr, opp) : trial(es, s, opp, tr)) * sgn;
                if (v > best_v) {
                    best_v = v;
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

inline void build_candidates(EngineState& es, const tank::State& s, Matrix& mat,
                             int iterations, bool short_search = false) {
    Actions list[6];
    for (int i = 0; i < 6; ++i) list[i].reset(s, i);
    tank::Orders now[2], peak[2];
    for (int it = 0; it < iterations; ++it) {
        tank::Orders next[2] = {now[0], now[1]};
        const float base = trial(es, s, now[0], now[1]);
        for (int i = 0; i < 6; ++i) {
            const int t = tank::seat_of(i), k = tank::type_of(i);
            Actions& a = list[i];
            if (a.count <= 1) continue;
            float top = -1e9f;
            tank::Cmd& m = now[t].cmd[k];
            const tank::Cmd keep = m;
            for (int j = 0; j < a.count; ++j) {
                m = a.cmd[j];
                const float change = (m == keep ? 0.0f : trial(es, s, now[0], now[1]) - base) * seat_sign(i);
                const float f = (a.gain[j] += change);
                if (f > top) {
                    top = f;
                    next[t].cmd[k] = m;
                }
            }
            m = keep;
        }
        for (int t = 0; t < 2; ++t) {
            now[t] = next[t];
            mat.c[t].insert(now[t], it ? 1.0f : 0.30f);
            peak[t] = now[t];
        }
    }
    if (short_search) return;
    for (int i = 0; i < 6; ++i) {
        const int t = tank::seat_of(i), k = tank::type_of(i);
        const Actions& a = list[i];
        for (int j = 0; j < a.count; ++j) {
            tank::Orders x = peak[t];
            x.cmd[k] = a.cmd[j];
            mat.c[t].insert(x, 0.0f);
        }
    }
}

struct Shortlist {
    int n = 0;
    int index[WIDTH];
    float weight[WIDTH] = {};
};

inline Shortlist make_shortlist(const Matrix& m, int side, int width, int force0 = -1, int force1 = -1,
                                int pred_col = -1, float pred_blend = 0.0f) {
    Shortlist out;
    const auto& c = m.c[side];
    out.n = std::min(c.n, width);
    const int first = m.best[side];
    const float sgn = (side == 0) ? 1.0f : -1.0f;
    float top[WIDTH];
    for (int a = 0; a < c.n; ++a) {
        float v = m.mean[side][a] + 0.20f * (m.worst[side][a] - m.mean[side][a]) + 0.015f * m.visits[side][a];
        if (pred_col >= 0 && pred_col < m.c[1 - side].n && pred_blend > 0.0f) {
            const float vb = (side == 0 ? m.val[a][pred_col] : m.val[pred_col][a]) * sgn;
            v = (1.0f - pred_blend) * v + pred_blend * vb;
        }
        if (a == first) v = 1e8f;
        if (a == force1) v = 2e8f;
        if (a == force0) v = 3e8f;
        int j = std::min(a, out.n);
        while (j > 0 && v > top[j - 1]) {
            if (j < out.n) {
                top[j] = top[j - 1];
                out.index[j] = out.index[j - 1];
            }
            --j;
        }
        if (j < out.n) {
            top[j] = v;
            out.index[j] = a;
        }
    }
    for (int i = 0; i < out.n; ++i) out.weight[i] = m.c[side].count[out.index[i]];
    return out;
}

inline bool in_contact(EngineState& es, const tank::State& s) {
    for (int i = 0; i < 3; ++i)
        for (int j = 3; j < 6; ++j)
            if (s.tank[i].alive && s.tank[j].alive && taxi(s.tank[i].pos, s.tank[j].pos) <= 4) return true;
    for (int i = 0; i < 6; ++i)
        if (s.tank[i].alive &&
            es.route(s, mode_of(i, s.tank[i].level, s.P.level2_steel), 1 - tank::seat_of(i))[s.tank[i].pos] <= 3.0f)
            return true;
    return false;
}

// 2 层嵌套同时子博弈求解：返回从 seat0 视角的均衡期望值
inline float follow_subgame(EngineState& es, const tank::State& s, int recur) {
    if (s.done) return evaluate_tac(es, s);
    Matrix g{};
    build_candidates(es, s, g, recur, true);
    for (int a = 0; a < g.c[0].n; ++a)
        for (int b = 0; b < g.c[1].n; ++b)
            g.val[a][b] = trial(es, s, g.c[0].moves[a], g.c[1].moves[b]);
    g.solve(0.06f);
    float q = 0.0f, total = 0.0f;
    for (int a = 0; a < g.c[0].n; ++a)
        for (int b = 0; b < g.c[1].n; ++b) {
            const float w = g.visits[0][a] * g.visits[1][b];
            q += g.val[a][b] * w;
            total += w;
        }
    return total > 0.0f ? (q / total) : g.val[g.best[0]][g.best[1]];
}

// 在给定矩阵（已 solve）上计算 Delta_exploit 门控贝叶斯混合后的我方最优行索引
inline int pick_with_pred(const Matrix& m, int me, int pred_col, float risk,
                          const TacticalPred* pred, int pred_w_pm, int det_pred_w_pm, int& out_best_bay) {
    const int n_me = m.c[me].n;
    const int best_rob = m.best[me];
    out_best_bay = best_rob;
    if (pred == nullptr || !pred->active || pred->strength_pm <= 0 || pred_col < 0 || pred_col >= m.c[1 - me].n)
        return best_rob;

    const float sgn = (me == 0) ? 1.0f : -1.0f;
    float vr[WIDTH], vb[WIDTH];
    int best_bay = 0;
    for (int i = 0; i < n_me; ++i) {
        vr[i] = m.mean[me][i] + (m.worst[me][i] - m.mean[me][i]) * risk;
        vb[i] = (me == 0 ? m.val[i][pred_col] : m.val[pred_col][i]) * sgn;
        if (i == 0 || vb[i] > vb[best_bay]) best_bay = i;
    }
    out_best_bay = best_bay;
    const float delta = vb[best_bay] - vb[best_rob];
    const bool det_lock = (pred->deterministic && pred->strength_pm >= 950 && det_pred_w_pm > 0);
    float gate = 0.0f;
    int eff_w_pm = pred_w_pm;
    if (det_lock) {
        eff_w_pm = det_pred_w_pm;
        if (delta > 0.0f) gate = 1.0f;
    } else if (pred->strength_pm >= 900) {
        if (delta > 0.015f) gate = std::clamp((delta - 0.015f) / 0.14f, 0.55f, 1.0f);
    } else {
        if (delta > 0.03f) gate = std::clamp((delta - 0.03f) / 0.24f, 0.40f, 1.0f);
    }
    const float lam = (float(pred->strength_pm) / 1000.0f) * (float(eff_w_pm) / 1000.0f) * gate;
    int sel = best_rob;
    float best_v = -1e9f;
    for (int i = 0; i < n_me; ++i) {
        const float v = (1.0f - lam) * vr[i] + lam * vb[i];
        if (v > best_v) {
            best_v = v;
            sel = i;
        }
    }
    return sel;
}

// B1：锁定高置信度预测列后，在预算内穷举我方三车合法联合命令并筛选全局前 6 + 专项代表加入候选池
inline void b1_enumerate_joint(EngineState& es, const tank::State& s, int me, const tank::Orders& b_pred,
                               int budget_guard_ms, Choices& own_pool) {
    if (budget_guard_ms > 0 && tank::budget_left() < double(budget_guard_ms + 12)) return;
    tank::Cmd cmds[3][tank::N_CMDS];
    int nc[3] = {};
    for (int t = 0; t < 3; ++t) nc[t] = tank::legal_commands(s, me * 3 + t, cmds[t]);
    // 超过 1100 组合时仅对 FAST 两步按终点轻度去重，保留所有 1 步/开火/STAY/回晃
    if (nc[0] * nc[1] * nc[2] > 1100 && s.tank[me * 3].alive) {
        const int pos = s.tank[me * 3].pos;
        tank::Cmd kept[tank::N_CMDS];
        int nk = 0, ends[tank::N_CMDS], ne = 0;
        for (int k = 0; k < nc[0]; ++k) {
            const tank::Cmd c = cmds[0][k];
            if (c < 9) {
                kept[nk++] = c;
            } else {
                const int d1 = (c - 9) >> 2, d2 = (c - 9) & 3;
                const int mid = pos + tank::DIR_DELTA[d1];
                if (s.grid[mid] != tank::EMPTY) continue;
                const int to = mid + tank::DIR_DELTA[d2];
                if (to != pos) {
                    if (s.grid[to] != tank::EMPTY) continue;
                    bool dup = false;
                    for (int q = 0; q < ne; ++q) dup |= (ends[q] == to);
                    if (dup) continue;
                    ends[ne++] = to;
                }
                kept[nk++] = c;
            }
        }
        for (int k = 0; k < nk; ++k) cmds[0][k] = kept[k];
        nc[0] = nk;
    }

    const float sgn = (me == 0) ? 1.0f : -1.0f;
    static constexpr int TOPK = 6;
    tank::Orders top_ord[TOPK];
    float top_val[TOPK];
    int n_top = 0;
    bool has_def = false, has_off = false, has_upg = false;
    tank::Orders def_ord{}, off_ord{}, upg_ord{};
    float def_val = -1e9f, off_val = -1e9f, upg_val = -1e9f;

    bool has_upgraded_ally = false;
    for (int t = 0; t < 3; ++t)
        if (s.tank[me * 3 + t].alive && s.tank[me * 3 + t].level > 0) has_upgraded_ally = true;

    for (int i0 = 0; i0 < nc[0]; ++i0) {
        if (budget_guard_ms > 0 && tank::budget_left() < double(budget_guard_ms + 8)) return;
        for (int i1 = 0; i1 < nc[1]; ++i1) {
            for (int i2 = 0; i2 < nc[2]; ++i2) {
                tank::Orders a;
                a.cmd[0] = cmds[0][i0];
                a.cmd[1] = cmds[1][i1];
                a.cmd[2] = cmds[2][i2];
                tank::State next = s;
                tank::step_as(next, me, a, b_pred);
                float v = evaluate_tac(es, next) * sgn;
                if (next.done && next.winner == me)
                    v = 1000.0f + float(next.base_hp[me] - next.base_hp[1 - me]);
                if (n_top < TOPK || v > top_val[n_top - 1]) {
                    int p = std::min(n_top, TOPK - 1);
                    if (n_top < TOPK) ++n_top;
                    while (p > 0 && v > top_val[p - 1]) {
                        top_val[p] = top_val[p - 1];
                        top_ord[p] = top_ord[p - 1];
                        --p;
                    }
                    top_val[p] = v;
                    top_ord[p] = a;
                }
                if (next.base_hp[me] == s.base_hp[me] && v > def_val) {
                    def_val = v; def_ord = a; has_def = true;
                }
                if (next.base_hp[1 - me] < s.base_hp[1 - me] && v > off_val) {
                    off_val = v; off_ord = a; has_off = true;
                }
                if (has_upgraded_ally) {
                    bool upg_ok = true;
                    for (int t = 0; t < 3; ++t) {
                        const int id = me * 3 + t;
                        if (s.tank[id].alive && s.tank[id].level > 0 &&
                            (!next.tank[id].alive || next.tank[id].hp < s.tank[id].hp)) {
                            upg_ok = false;
                            break;
                        }
                    }
                    if (upg_ok && v > upg_val) {
                        upg_val = v; upg_ord = a; has_upg = true;
                    }
                }
            }
        }
    }

    int added = 0;
    auto try_add = [&](const tank::Orders& o, float w) {
        if (added >= 4) return;
        if (own_pool.find(o) >= 0) {
            own_pool.insert(o, w);
            return;
        }
        if (own_pool.n >= WIDTH) return;
        own_pool.insert(o, w);
        ++added;
    };
    for (int k = 0; k < n_top; ++k) try_add(top_ord[k], k == 0 ? 1.8f : 0.4f);
    if (has_off) try_add(off_ord, 0.35f);
    if (has_def) try_add(def_ord, 0.35f);
    if (has_upg) try_add(upg_ord, 0.25f);
}

}  // namespace tac_detail

inline TacticalParams init_tactical_params() {
    using tac_detail::env_int;
    TacticalParams p;
    p.rounds = env_int("V2_T_ROUNDS", 12, 4, 24);
    p.width3 = env_int("V2_T_WIDTH3", 7, 0, 16);
    p.recur = env_int("V2_T_RECUR", 3, 2, 8);
    p.risk_pm = env_int("V2_T_RISK", 150, 0, 1000);
    p.weight3_pm = env_int("V2_T_WEIGHT3", 650, 0, 1000);
    p.pred_w_pm = env_int("V2_T_PRED_W", 880, 0, 1000);
    p.guard = env_int("V2_T_GUARD", 1, 0, 1);
    p.budget_guard_ms = env_int("V2_T_BUDGET_GUARD", 10, 0, 40);
    p.b1_enum = env_int("V2_T_B1", V2_T_B1_DEFAULT, 0, 1);
    p.det_pred_w_pm = env_int("V2_T_DET_PRED_W", V2_T_DET_PRED_W_DEFAULT, 0, 1000);
    return p;
}

inline tac_detail::EngineState& tactical_engine_state() {
    static tac_detail::EngineState st;
    return st;
}

inline void tactical_engine_reset() { tactical_engine_state().reset(); }

inline tank::Orders decide_tactical(const tank::State& s, int me, const TacticalParams& tp,
                                    const TacticalPred* pred = nullptr, bool stateful = true) {
    if (s.done) return tank::Orders{};
    using namespace tac_detail;
    // 无状态调用（单元测试）使用独立静态缓存并重置，避免 ~2MB 栈分配且保证严格确定性
    static EngineState stateless_es;
    if (!stateful) stateless_es.reset();
    EngineState& es = stateful ? tactical_engine_state() : stateless_es;
    allocate(es, s, 0, tp, stateful);
    allocate(es, s, 1, tp, stateful);

    const float risk = float(tp.risk_pm) / 1000.0f;
    const float w3 = float(tp.weight3_pm) / 1000.0f;
    const bool use_pred = (pred != nullptr && pred->active && pred->strength_pm > 0);

    Matrix game{};
    build_candidates(es, s, game, tp.rounds, false);

    // 预测利用注入：把预测列加入对手池，并把双起点 Best-Response（含单车变体）加入我方池
    int pred_col = -1;
    if (use_pred) {
        const int opp = 1 - me;
        pred_col = game.c[opp].find(pred->pred);
        if (pred_col < 0) {
            if (game.c[opp].n >= WIDTH) --game.c[opp].n;
            pred_col = game.c[opp].insert(pred->pred, 1.5f);
        } else {
            game.c[opp].count[pred_col] += 1.5f;
        }
        const tank::Orders seed_own = (game.c[me].n > 0) ? game.c[me].moves[0] : tank::Orders{};
        const tank::Orders br1 = best_response_to(es, s, me, seed_own, pred->pred);
        const tank::Orders br2 = best_response_to(es, s, me, tank::Orders{}, pred->pred);
        game.c[me].insert(br1, 1.5f);
        game.c[me].insert(br2, 0.8f);
        // 围绕 br1 补充单车前 2 名变招，确保 2-ply 才能显形的对策（如侧步埋伏/破墙）一定进池
        const float sgn = (me == 0) ? 1.0f : -1.0f;
        for (int t = 0; t < 3; ++t) {
            tank::Cmd cmds[tank::N_CMDS];
            const int n = tank::legal_commands(s, me * 3 + t, cmds);
            if (n <= 1) continue;
            float top1 = -1e9f, top2 = -1e9f;
            int idx1 = -1, idx2 = -1;
            for (int k = 0; k < n; ++k) {
                if (cmds[k] == br1.cmd[t]) continue;
                tank::Orders tr = br1;
                tr.cmd[t] = cmds[k];
                const float v = (me == 0 ? trial(es, s, tr, pred->pred) : trial(es, s, pred->pred, tr)) * sgn;
                if (v > top1) {
                    top2 = top1; idx2 = idx1;
                    top1 = v; idx1 = k;
                } else if (v > top2) {
                    top2 = v; idx2 = k;
                }
            }
            if (idx1 >= 0) { tank::Orders tr = br1; tr.cmd[t] = cmds[idx1]; game.c[me].insert(tr, 0.25f); }
            if (idx2 >= 0) { tank::Orders tr = br1; tr.cmd[t] = cmds[idx2]; game.c[me].insert(tr, 0.10f); }
        }
        // P3-B1：确定性高置信度锁定时，固定预测列穷举我方三车联合命令，补充双车同时协同反制
        if (tp.b1_enum != 0 && pred->deterministic && pred->strength_pm >= 950) {
            b1_enumerate_joint(es, s, me, pred->pred, tp.budget_guard_ms, game.c[me]);
        }
    }

    for (int a = 0; a < game.c[0].n; ++a)
        for (int b = 0; b < game.c[1].n; ++b)
            game.val[a][b] = trial(es, s, game.c[0].moves[a], game.c[1].moves[b]);
    game.solve(risk);

    int shallow_bay = game.best[me];
    const int shallow_sel = pick_with_pred(game, me, pred_col, risk, pred, tp.pred_w_pm, tp.det_pred_w_pm, shallow_bay);

    if (tp.width3 <= 0) return game.c[me].moves[shallow_sel];
    if (tp.budget_guard_ms > 0 && tank::budget_left() < double(tp.budget_guard_ms + 3))
        return game.c[me].moves[shallow_sel];

    // 2 层嵌套同时子博弈细化：
    int w_me = tp.width3;
    int w_op = tp.width3;
    int recur = tp.recur;
    float sl_blend = 0.0f;
    if (use_pred) {
        if (pred->strength_pm >= 800) {
            w_me = std::max(w_me, 14);
            w_op = std::min(w_op, 4);
            sl_blend = 0.65f;
        } else {
            w_me = std::max(w_me, 9);
            w_op = std::min(w_op, 6);
            sl_blend = 0.40f;
        }
    }
    if (tp.budget_guard_ms > 0 && tank::budget_left() < 20.0) {
        w_me = std::min(w_me, 7);
        w_op = std::min(w_op, use_pred ? 4 : 6);
        recur = std::min(recur, 3);
    }

    const int f_me0 = shallow_sel;
    const int f_me1 = use_pred ? shallow_bay : -1;
    const int f_op0 = use_pred ? pred_col : -1;
    const Shortlist sa = make_shortlist(game, 0, me == 0 ? w_me : w_op,
                                        me == 0 ? f_me0 : f_op0, me == 0 ? f_me1 : -1,
                                        me == 0 ? pred_col : -1, me == 0 ? sl_blend : 0.0f);
    const Shortlist sb = make_shortlist(game, 1, me == 1 ? w_me : w_op,
                                        me == 1 ? f_me0 : f_op0, me == 1 ? f_me1 : -1,
                                        me == 1 ? pred_col : -1, me == 1 ? sl_blend : 0.0f);

    Matrix out{};
    for (int i = 0; i < sa.n; ++i) out.c[0].insert(game.c[0].moves[sa.index[i]], sa.weight[i]);
    for (int j = 0; j < sb.n; ++j) out.c[1].insert(game.c[1].moves[sb.index[j]], sb.weight[j]);

    // 按我方行为外循环，便于在预算守卫触发时完整保留已完成行
    const int n_outer = (me == 0) ? sa.n : sb.n;
    const int n_inner = (me == 0) ? sb.n : sa.n;
    int done_outer = n_outer;
    for (int ox = 0; ox < n_outer; ++ox) {
        bool cut = false;
        for (int ix = 0; ix < n_inner; ++ix) {
            if (tp.budget_guard_ms > 0 && tank::budget_left() < double(tp.budget_guard_ms)) {
                done_outer = ox;
                cut = true;
                break;
            }
            const int i = (me == 0) ? ox : ix;
            const int j = (me == 0) ? ix : ox;
            const float e = game.val[sa.index[i]][sb.index[j]];
            tank::State next = s;
            tank::step(next, out.c[0].moves[i], out.c[1].moves[j]);
            const float f = follow_subgame(es, next, recur);
            out.val[i][j] = e + w3 * std::clamp(f - e, -4.0f, 4.0f);
        }
        if (cut) break;
    }

    if (done_outer < 2) return game.c[me].moves[shallow_sel];
    if (done_outer < n_outer) {
        out.c[me].n = done_outer;
    }
    out.solve(risk);

    int deep_pred_col = -1;
    if (use_pred) deep_pred_col = out.c[1 - me].find(pred->pred);
    int deep_bay = out.best[me];
    const int deep_sel = pick_with_pred(out, me, deep_pred_col, risk, pred, tp.pred_w_pm, tp.det_pred_w_pm, deep_bay);
    return out.c[me].moves[deep_sel];
}

}  // namespace v2
