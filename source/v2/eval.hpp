// eval.hpp —— v2 S7+ 富估值层（ExpertAnswers §七 的价值模型 + §五 Layer1 的时间/位置地图）。
//
// 这是对旧 value.hpp 的补充而不是替换：旧 evaluate 只在启用旧 decision 时使用；
// 本文件的 RichMaps + evaluate_rich 供新决策层（policy.hpp）使用。
//
// 设计依据（ExpertAnswers / RULES）：
//   §一.1 基地血不可再生；§一.2 有效伤害回合（基地每回合限伤 1）；§二.2 贴基/清线得分位置；
//   §三 距离与弹槽/持续输出；§四 星经济与升级（含 2 级破钢）；§五 Layer1 时间距离地图与联合目标分配；
//   §七.2 未来基地血差与在飞子弹；§七.3 长期潜力（墙价值、复活节奏、行动权）；§八 终局精确边界。
//
// 实现说明（全部定点数整数，完全确定性、严格零和对称；结构参考官方 baseline.cpp / GPT-6 Astra
// (MIT) / GPT-6.1 Sol-Ultrafast (MIT) 的公开思路并结合 ExpertAnswers 独立实现）：
//   - 距离图内部使用 centi-turn（100 = 1.0 格）定点数，消除 FAST 截断导致的零梯度死结；
//   - 反向 Dijkstra 按进入格（被弹出格 c）计墙代价，保证 dist[p] - dist[c] 正确反映拆墙收益；
//   - 支持 2 级破钢双层寻路（attack/supply 各分 steel=0/1）；
//   - 评估函数内部统一使用 ×10（0.1 分精度）定点数，终局精确返回 ±win_unit；
//   - 含清线直瞄敌基地位置加分（按距离、装填与多车限伤递减）、同回合基地子弹限伤去重、
//     wall_hash 快路径拆墙计分、以及终局必胜/击毁平局权重切换。
#pragma once

#include "kernel.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <queue>
#include <utility>

namespace v2 {

struct RichParams {
    int base_hp_unit = 180;
    int kill_unit = 28;
    int star_unit = 2;
    int alive_unit = 40;
    int hp_unit = 15;
    int level_unit = 8;
    int respawn_unit = 3;
    int can_fire_bonus = 1;         // 内部按 14/10 (1.4 分) 计
    int spawn_trap_near = 100;
    int spawn_trap_far = 15;
    int win_unit = 1000000;
    // 在飞子弹价值：
    int bullet_base_unit = 135;     // 命中基地 n 格远的基础价值 / (1+0.035n)
    int bullet_tank_dmg_unit = 16;  // 命中坦克的期望伤害价值
    int bullet_tank_kill_unit = 45; // 1 血目标额外击杀价值
    // 清线直瞄敌基地位置价值（EA §二.2 / §三 / §七.2）：
    int clear_los_unit = 100;       // 100 / (1 + 0.35*d)
    // 近敌威胁（可选，默认 0）：
    int threat_near_unit = 0;
    int threat_mid_unit = 0;
    // 轨迹/探索惩罚（同一点反复经过的小幅惩罚，0.1 分刻度；外部传入历史表时生效）
    int history_pen = 1;
    // 目标分配诊断开关：0=attack/supply/hunt 全开；1=禁 hunt；2=全员 attack；3=禁 supply。
    int goal_mode = 0;
};

namespace eval_detail {
inline int env_int(const char* name, int def, int lo, int hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    int x = std::atoi(v);
    if (x < lo) x = lo;
    if (x > hi) x = hi;
    return x;
}
}  // namespace eval_detail

inline RichParams init_rich_params() {
    using eval_detail::env_int;
    RichParams p;
    p.base_hp_unit = env_int("V2_R_BASE_HP", 180, 1, 10000);
    p.kill_unit = env_int("V2_R_KILL", 28, 0, 10000);
    p.star_unit = env_int("V2_R_STAR", 2, 0, 10000);
    p.alive_unit = env_int("V2_R_ALIVE", 40, 0, 10000);
    p.hp_unit = env_int("V2_R_HP", 15, 0, 10000);
    p.level_unit = env_int("V2_R_LEVEL", 8, 0, 10000);
    p.respawn_unit = env_int("V2_R_RESPAWN", 3, 0, 10000);
    p.can_fire_bonus = env_int("V2_R_CANFIRE", 1, 0, 10000);
    p.spawn_trap_near = env_int("V2_R_SPAWN_NEAR", 100, 0, 10000);
    p.spawn_trap_far = env_int("V2_R_SPAWN_FAR", 15, 0, 10000);
    p.win_unit = env_int("V2_R_WIN", 1000000, 1, 100000000);
    p.bullet_base_unit = env_int("V2_R_BULLET_BASE", 135, 0, 10000);
    p.bullet_tank_dmg_unit = env_int("V2_R_BULLET_DMG", 16, 0, 10000);
    p.bullet_tank_kill_unit = env_int("V2_R_BULLET_KILL", 45, 0, 10000);
    p.clear_los_unit = env_int("V2_R_CLEAR_LOS", 100, 0, 10000);
    p.threat_near_unit = env_int("V2_R_THREAT_NEAR", 0, 0, 10000);
    p.threat_mid_unit = env_int("V2_R_THREAT_MID", 0, 0, 10000);
    p.history_pen = env_int("V2_R_HISTORY", 1, 0, 1000);
    p.goal_mode = env_int("V2_R_GOAL_MODE", 0, 0, 3);
    return p;
}

struct RichMaps {
    static constexpr int BIG = 1000000;      // centi-turn 无穷大
    static constexpr int EFF_CAP = 4000;     // 截断 40.0 回合（centi-turn）
    static constexpr int MAXS = tank::MAX_SUPPLY;

    int attack[2][2][tank::CELLS] = {};      // [seat][can_steel][cell] 攻击代价图（centi-turn）
    int supply[2][MAXS][tank::CELLS] = {};   // [can_steel][k][cell] 补给点代价图（centi-turn）
    int edist[6][tank::CELLS] = {};          // [tid][cell] 到“能打到 tid 的开火线”的代价图（centi-turn）
    int field[6][tank::CELLS] = {};          // [tid][cell] 位置势能（×10 分）
    int grad10[6] = {};                      // 每格位置梯度（×10 分/格，用于 wallval）
    int goal[6] = {};                        // 目标：0=攻基地；1..n_supply=补给点；n+1..n+3=猎敌
    int opening[6] = {};                     // 开局抢星目标（1..n_supply）
    int wallval[tank::CELLS] = {};           // 墙格移除后的价值（seat0 视角，×10 分）
    int walls[tank::CELLS] = {};             // 根局面所有砖/钢墙格子索引（wall_hash 快路径）
    int nw = 0;
    uint64_t root_wall_hash = 0;
    uint8_t root_grid[tank::CELLS] = {};     // 根局面地形
    int16_t root_pos[6] = {};                // 根局面各车位置
    int16_t root_level[6] = {};              // 根局面各车等级（用于 rollout 中吃星动态切目标）
    int16_t supply_pos[MAXS] = {};           // 补给点坐标缓存
    uint8_t root_star_mask = 0;              // 根局面星星掩码
    int n_supply = 0;
    const int (*hist)[tank::CELLS] = nullptr; // 可选：外部按局维护的位置访问计数（默认空=无状态）

    static int speed100(int tid) { return tank::type_of(tid) == tank::FAST ? 165 : 100; }
    static int eff(int cost_ct, int tid) {
        if (cost_ct >= BIG) return EFF_CAP;
        const int v = (cost_ct * 100) / speed100(tid);
        return v > EFF_CAP ? EFF_CAP : v;
    }
    int attack_field_at(int tid, int st, int cell) const {
        return 340 - (160 * eff(attack[tid / 3][st][cell], tid)) / 1000;
    }

private:
    static int md(int a, int b) {
        return std::abs(tank::cell_x(a) - tank::cell_x(b)) +
               std::abs(tank::cell_y(a) - tank::cell_y(b));
    }
    static bool clear_ray_to_base(const State& s, int pos, int base) {
        int dir = -1;
        if (tank::cell_x(base) == tank::cell_x(pos)) dir = base > pos ? tank::DOWN : tank::UP;
        else if (tank::cell_y(base) == tank::cell_y(pos)) dir = base > pos ? tank::RIGHT : tank::LEFT;
        if (dir < 0) return false;
        for (int c = pos + tank::DIR_DELTA[dir]; c != base; c += tank::DIR_DELTA[dir]) {
            const uint8_t g = s.grid[c];
            if (g == tank::BRICK || g == tank::STEEL || g == tank::OUTSIDE || tank::tank_at(s, c) >= 0)
                return false;
        }
        return true;
    }
    // 反向 Dijkstra：从目标向外扩展 c -> n；对应坦克正向 n -> c，故墙代价按被进入格 c 计！
    static void flood(const State& s, bool allow_steel, int* dist) {
        using P = std::pair<int, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> q;
        const int sz = s.P.size;
        for (int y = 0; y < sz; ++y) {
            for (int x = 0; x < sz; ++x) {
                const int c = tank::cell_of(x, y);
                if (dist[c] < BIG) q.push({dist[c], c});
            }
        }
        while (!q.empty()) {
            auto [v, c] = q.top();
            q.pop();
            if (v > dist[c]) continue;
            const uint8_t gc = s.grid[c];
            const int step_cost = 100 + (gc == tank::BRICK ? 180 : (gc == tank::STEEL ? 200 : 0));
            for (int d = 0; d < 4; ++d) {
                const int n = c + tank::DIR_DELTA[d];
                const uint8_t g = s.grid[n];
                if (g != tank::EMPTY && g != tank::BRICK && !(g == tank::STEEL && allow_steel))
                    continue;
                const int nv = v + step_cost;
                if (nv < dist[n]) {
                    dist[n] = nv;
                    q.push({nv, n});
                }
            }
        }
    }
    static int wait_turns(const State& s, int k) {
        if ((s.star_mask >> k) & 1) return 0;
        const int first = s.P.supply_first;
        const int period = s.P.supply_period;
        if (s.turn < first) return first + 1 - s.turn;
        const int kk = (s.turn - first) % period;
        return period + 1 - kk;
    }
    // 开局抢星分配：3 辆车互斥分配 3 个补给点（禁止 0=弃星，EA §四.1 第一波星把总血量从 4 提到 10）
    void compute_opening(const State& s) {
        const int n = s.n_supply;
        for (int seat = 0; seat < 2; ++seat) {
            if (n >= 3) {
                int best_cost = 1 << 30;
                int best[3] = {1, 2, 3};
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b)
                        for (int c = 0; c < n; ++c) {
                            if (a == b || a == c || b == c) continue;
                            const int z[3] = {a, b, c};
                            int sum = 0, mx = 0;
                            for (int t = 0; t < 3; ++t) {
                                const int tid = seat * 3 + t;
                                const int d = eff(supply[0][z[t]][s.spawn[tid]], tid);
                                sum += d;
                                if (d > mx) mx = d;
                            }
                            const int v = sum * 2 + mx;
                            if (v < best_cost) {
                                best_cost = v;
                                best[0] = a + 1;
                                best[1] = b + 1;
                                best[2] = c + 1;
                            }
                        }
                for (int t = 0; t < 3; ++t) opening[seat * 3 + t] = best[t];
            } else {
                for (int t = 0; t < 3; ++t) opening[seat * 3 + t] = (t < n ? t + 1 : 0);
            }
        }
    }
    void compute_goals(const State& s, int goal_mode) {
        const int n = s.n_supply;
        if (goal_mode == 2) {
            for (int tid = 0; tid < 6; ++tid) goal[tid] = 0;
            return;
        }
        // 预计算每方到各补给点的最快到达时间（非满级且在场的车），用于争星折减
        int min_eta[2][MAXS];
        for (int seat = 0; seat < 2; ++seat) {
            for (int k = 0; k < n; ++k) {
                int best = EFF_CAP;
                for (int t = 0; t < 3; ++t) {
                    const int tid = seat * 3 + t;
                    if (!s.tank[tid].alive || s.tank[tid].level >= s.P.max_level) continue;
                    const int st = (s.tank[tid].level >= 2 && s.P.level2_steel) ? 1 : 0;
                    const int d = eff(supply[st][k][s.tank[tid].pos], tid);
                    if (d < best) best = d;
                }
                min_eta[seat][k] = best;
            }
        }
        for (int seat = 0; seat < 2; ++seat) {
            int util[3][MAXS + 4];
            for (int t = 0; t < 3; ++t) {
                const int tid = seat * 3 + t;
                const int p = s.tank[tid].alive ? s.tank[tid].pos : s.spawn[tid];
                const int lv = int(s.tank[tid].level);
                const int st = (lv >= 2 && s.P.level2_steel) ? 1 : 0;
                // 0: 攻基地（×10 刻度：340 - 16 * d_turns）
                {
                    const int d = eff(attack[seat][st][p], tid);
                    util[t][0] = 340 - (16 * d) / 100;
                }
                // 1..n: 补给点
                for (int k = 0; k < n; ++k) {
                    const int d = eff(supply[st][k][p], tid);
                    const int wait = wait_turns(s, k);
                    if (lv >= s.P.max_level || (!(s.star_mask & (1u << k)) && s.turn + wait >= s.P.max_turns)) {
                        util[t][k + 1] = -1000000;
                        continue;
                    }
                    const int wait_ct = wait * 100;
                    int v = 330 - (225 * d) / 1000 - (36 * std::max(0, wait_ct - d)) / 100;
                    if (lv == 0) v += 70;
                    else v -= 120;
                    if (t == 0) v += 30;
                    // 非开局阶段，若敌方明显更早到该星，适当折减，避免白跑（EA §四.1）
                    if (s.turn >= 17) {
                        const int e_eta = min_eta[1 - seat][k];
                        if (e_eta + 120 < d) v -= std::min(120, (d - e_eta) / 2);
                    }
                    util[t][k + 1] = v;
                }
                // n+1..n+3: 拦截逼近我方基地的敌车（EA §八.1）
                for (int e = 0; e < 3; ++e) {
                    const int j = (1 - seat) * 3 + e;
                    int v = -1000000;
                    if (s.tank[j].alive) {
                        const int home = md(s.tank[j].pos, s.base_pos[seat]);
                        const bool los = clear_ray_to_base(s, s.tank[j].pos, s.base_pos[seat]);
                        if (home <= 7 || (los && home <= 10)) {
                            const int d = eff(edist[j][p], tid);
                            const int threat = std::max(0, 8 - home) * 45 + (los ? 120 : 0);
                            v = 400 + threat - (25 * d) / 100;
                        }
                    }
                    util[t][n + 1 + e] = v;
                }
            }
            int best = -1 << 30;
            int bg[3] = {0, 0, 0};
            for (int a = 0; a <= n + 3; ++a)
                for (int b = 0; b <= n + 3; ++b)
                    for (int c = 0; c <= n + 3; ++c) {
                        if ((a > 0 && a == b) || (a > 0 && a == c) || (b > 0 && b == c)) continue;
                        if (goal_mode == 1 && (a > n || b > n || c > n)) continue;
                        if (goal_mode == 3 && ((a > 0 && a <= n) || (b > 0 && b <= n) ||
                                               (c > 0 && c <= n)))
                            continue;
                        const int nd = (a > n) + (b > n) + (c > n);
                        const int v = util[0][a] + util[1][b] + util[2][c] -
                                      (nd > 1 ? 240 * (nd - 1) : 0);
                        if (v > best) {
                            best = v;
                            bg[0] = a; bg[1] = b; bg[2] = c;
                        }
                    }
            for (int t = 0; t < 3; ++t) {
                const int tid = seat * 3 + t;
                int g = bg[t];
                const int op = opening[tid];
                bool early = false;
                if ((goal_mode == 0 || goal_mode == 1) && op > 0) {
                    if (s.turn < 11) early = true;
                    else if (s.turn < 17 && s.tank[tid].level == 0 &&
                             ((s.star_mask >> (op - 1)) & 1))
                        early = true;
                }
                if (early) g = op;
                goal[tid] = g;
            }
        }
    }
    void compute_field(const State& s) {
        const int n = s.n_supply;
        const int sz = s.P.size;
        for (int tid = 0; tid < 6; ++tid) {
            const int seat = tid / 3;
            const int g = goal[tid];
            const int st = (s.tank[tid].level >= 2 && s.P.level2_steel) ? 1 : 0;
            const int slope100 = (g == 0 ? 160 : (g <= n ? 225 : 250));
            grad10[tid] = (slope100 * 10) / speed100(tid);  // ×10 分/格
            for (int y = 0; y < sz; ++y) {
                for (int x = 0; x < sz; ++x) {
                    const int c = tank::cell_of(x, y);
                    int v;
                    if (g == 0) {
                        v = 340 - (160 * eff(attack[seat][st][c], tid)) / 1000;
                    } else if (g <= n) {
                        v = 470 - (225 * eff(supply[st][g - 1][c], tid)) / 1000;
                    } else {
                        const int j = (1 - seat) * 3 + (g - n - 1);
                        v = 500 - (250 * eff(edist[j][c], tid)) / 1000;
                    }
                    field[tid][c] = v;
                }
            }
        }
    }
    void compute_wallval(const State& s) {
        nw = 0;
        const int sz = s.P.size;
        for (int y = 0; y < sz; ++y) {
            for (int x = 0; x < sz; ++x) {
                const int c = tank::cell_of(x, y);
                wallval[c] = 0;
                const uint8_t g = s.grid[c];
                if (g != tank::BRICK && g != tank::STEEL) continue;
                walls[nw++] = c;
                int vv[2] = {0, 0};
                for (int tid = 0; tid < 6; ++tid) {
                    if (!s.tank[tid].alive) continue;
                    if (g == tank::STEEL && !(s.tank[tid].level >= 2 && s.P.level2_steel)) continue;
                    const int p = s.tank[tid].pos;
                    const int d = md(p, c);
                    if (d > 6) continue;
                    const int gain = field[tid][c] - field[tid][p];
                    if (gain <= 0) continue;
                    const int net = gain - grad10[tid] * d;
                    if (net > 0) {
                        const int v = (net * 12) / 10 + 3;
                        if (v > vv[tid / 3]) vv[tid / 3] = v;
                    }
                }
                if (md(c, s.base_pos[0]) <= 2) vv[1] += 70;
                if (md(c, s.base_pos[1]) <= 2) vv[0] += 70;
                wallval[c] = vv[0] - vv[1];
            }
        }
    }

public:
    void build(const State& s, const RichParams& rp = RichParams{},
               const int (*hist_ptr)[tank::CELLS] = nullptr) {
        n_supply = s.n_supply;
        root_wall_hash = s.wall_hash;
        root_star_mask = s.star_mask;
        hist = hist_ptr;
        for (int k = 0; k < n_supply; ++k) supply_pos[k] = s.supply[k];
        for (int i = 0; i < 6; ++i) {
            root_pos[i] = s.tank[i].alive ? s.tank[i].pos : s.spawn[i];
            root_level[i] = s.tank[i].level;
        }
        std::memcpy(root_grid, s.grid, tank::CELLS);
        int occ[tank::CELLS];
        std::fill(occ, occ + tank::CELLS, -1);
        for (int i = 0; i < 6; ++i)
            if (s.tank[i].alive) occ[s.tank[i].pos] = i;

        // 1) 攻击代价图（分 steel=0/1）
        for (int seat = 0; seat < 2; ++seat) {
            for (int st = 0; st < 2; ++st) {
                int* dist = attack[seat][st];
                std::fill(dist, dist + tank::CELLS, BIG);
                const int base = s.base_pos[1 - seat];
                for (int d = 0; d < 4; ++d) {
                    const int delta = tank::DIR_DELTA[d];
                    int cost = 0;
                    int len = 0;
                    for (int c = base + delta; s.grid[c] != tank::OUTSIDE; c += delta) {
                        const uint8_t g = s.grid[c];
                        if (g == tank::BASE0 || g == tank::BASE1 || (g == tank::STEEL && !st))
                            break;
                        ++len;
                        if (g == tank::BRICK) cost += 190;
                        else if (g == tank::STEEL) cost += 200;
                        if (g != tank::WATER) {
                            const int sv = cost + len * 75;
                            if (sv < dist[c]) dist[c] = sv;
                        }
                        const int blocker = occ[c];
                        if (blocker >= 0) cost += (blocker / 3 == seat ? 200 : 600);
                    }
                }
                flood(s, st != 0, dist);
            }
        }
        // 2) 补给点距离图（分 steel=0/1）
        for (int st = 0; st < 2; ++st) {
            for (int k = 0; k < n_supply; ++k) {
                int* dist = supply[st][k];
                std::fill(dist, dist + tank::CELLS, BIG);
                dist[s.supply[k]] = 0;
                flood(s, st != 0, dist);
            }
        }
        // 3) 每辆坦克作为拦截目标的 edist 图
        for (int tid = 0; tid < 6; ++tid) {
            int* dist = edist[tid];
            std::fill(dist, dist + tank::CELLS, BIG);
            if (!s.tank[tid].alive) continue;
            const int tp = s.tank[tid].pos;
            dist[tp] = 100;
            for (int d = 0; d < 4; ++d) {
                const int delta = tank::DIR_DELTA[d];
                for (int k = 1; k <= 5; ++k) {
                    const int c = tp + k * delta;
                    const uint8_t g = s.grid[c];
                    if (g != tank::EMPTY && g != tank::WATER) break;
                    if (g == tank::EMPTY) {
                        const int v = k * 65;
                        if (v < dist[c]) dist[c] = v;
                    }
                }
            }
            flood(s, false, dist);
        }
        compute_opening(s);
        compute_goals(s, rp.goal_mode);
        compute_field(s);
        compute_wallval(s);
    }
};

namespace rich_detail {

inline int md(int a, int b) {
    return std::abs(tank::cell_x(a) - tank::cell_x(b)) +
           std::abs(tank::cell_y(a) - tank::cell_y(b));
}

inline int terminal_value(const State& s, int me, const RichParams& p) {
    if (!s.done) return 0;
    if (s.winner < 0) return 0;
    return s.winner == me ? p.win_unit : -p.win_unit;
}

inline int fire_line_to_cell(const State& s, int from, int target) {
    for (int d = 0; d < 4; ++d) {
        int c = from;
        for (int k = 1; k <= tank::MAX_SIZE * 2; ++k) {
            c += tank::DIR_DELTA[d];
            if (c == target) return k;
            const uint8_t g = s.grid[c];
            if (g == tank::WATER) continue;
            if (g == tank::EMPTY) {
                if (tank::tank_at(s, c) >= 0) break;
                continue;
            }
            break;
        }
    }
    return 0;
}

inline int threat_points_seat0(const State& s, const RichParams& p) {
    if (p.threat_near_unit == 0 && p.threat_mid_unit == 0) return 0;
    int danger[2] = {0, 0};
    for (int e = 0; e < 6; ++e) {
        if (!s.tank[e].alive || !tank::can_fire(s, e)) continue;
        const int es = e / 3;
        for (int j = 0; j < 6; ++j) {
            if (j == e || !s.tank[j].alive || j / 3 == es) continue;
            const int k = fire_line_to_cell(s, s.tank[e].pos, s.tank[j].pos);
            if (k <= 0) continue;
            if (k <= 2) danger[j / 3] += p.threat_near_unit * 10;
            else if (k <= 4) danger[j / 3] += p.threat_mid_unit * 10;
        }
    }
    return danger[1] - danger[0];
}

// 在飞子弹价值（×10 分，seat0 视角；对敌基地命中按到达回合应用 1 伤/回合限伤去重）
inline int bullet_points(const State& s, const RichMaps& m, const RichParams& p) {
    int z = 0;
    // base_hit_best[side][arr]: 敌方打向 base[side] 在第 arr 回合到达的最强子弹分（>0）
    int base_hit_best[2][16] = {};
    int base_hit_extra[2][16] = {};
    for (int bi = 0; bi < s.n_bullets; ++bi) {
        const tank::Bullet& b = s.bullet[bi];
        const int seat = tank::seat_of(b.owner);
        int pos = b.pos;
        for (int n = 1; n <= s.P.size + 1; ++n) {
            pos += tank::DIR_DELTA[b.dir];
            const uint8_t g = s.grid[pos];
            if (g == tank::OUTSIDE) break;
            if (g == tank::BRICK || (g == tank::STEEL && b.steel)) {
                z += m.wallval[pos];   // wallval 已是 seat0 视角 ×10
                break;
            }
            if (g == tank::STEEL) break;
            if (g == tank::BASE0 || g == tank::BASE1) {
                const int side = g - tank::BASE0;
                const int v = (p.bullet_base_unit * 10 * 1000) / (1000 + 35 * n);
                if (side == seat) {
                    z += (seat == 0 ? -v : v);
                } else {
                    const int arr = std::min(15, (n + 1) / 2);
                    if (v > base_hit_best[side][arr]) {
                        base_hit_extra[side][arr] += base_hit_best[side][arr] / 5;
                        base_hit_best[side][arr] = v;
                    } else {
                        base_hit_extra[side][arr] += v / 5;
                    }
                }
                break;
            }
            const int hit = tank::tank_at(s, pos);
            if (hit >= 0) {
                int free = 0;
                for (int k = 0; k < 4; ++k)
                    if ((k / 2) != (b.dir / 2) && s.grid[pos + tank::DIR_DELTA[k]] == tank::EMPTY &&
                        tank::tank_at(s, pos + tank::DIR_DELTA[k]) < 0)
                        ++free;
                int p1000 = (n <= 2) ? 220 : 25;
                if (free == 0) p1000 = (n <= 2) ? 700 : 120;
                if (tank::can_fire(s, hit)) p1000 = p1000 * 55 / 100;
                const int dmg = (p.bullet_tank_dmg_unit +
                                 (s.tank[hit].hp == 1 ? p.bullet_tank_kill_unit : 0)) * 10;
                const int v = (dmg * p1000) / 1000;
                z += (tank::seat_of(hit) == seat ? -v : v) * (seat == 0 ? 1 : -1);
                break;
            }
        }
    }
    // side=1 挨打利好 seat0(+)，side=0 挨打利好 seat1(-)
    for (int arr = 0; arr < 16; ++arr) {
        z += base_hit_best[1][arr] + base_hit_extra[1][arr];
        z -= base_hit_best[0][arr] + base_hit_extra[0][arr];
    }
    return z;
}

}  // namespace rich_detail

// 从 seat0 视角算总分（×10 定点数；终局精确返回 ±win_unit），再按 me 取号返回。
inline int eval_seat0(const State& s, const RichMaps& m, const RichParams& p) {
    if (s.done) return s.winner == 0 ? p.win_unit : (s.winner == 1 ? -p.win_unit : 0);
    const int rem = std::max(0, s.P.max_turns - s.turn);
    const int kill_scale = (rem <= 20 && s.base_hp[0] == s.base_hp[1]) ? 25 : 10;
    int z = p.base_hp_unit * 10 * (int(s.base_hp[0]) - int(s.base_hp[1])) +
            p.kill_unit * kill_scale * (int(s.kills[0]) - int(s.kills[1])) +
            p.star_unit * 10 * (int(s.stars_eaten[0]) - int(s.stars_eaten[1]));
    // 终局精确必胜/必败边界（EA §八.2，RULES §6 基地每回合最多扣 base_hit_cap 血）
    if (s.P.base_regen == 0 && s.P.base_hit_cap > 0) {
        const int max_swing = rem * s.P.base_hit_cap;
        const int diff = int(s.base_hp[0]) - int(s.base_hp[1]);
        if (diff > max_swing) z += 50000;
        else if (-diff > max_swing) z -= 50000;
    }

    int los_cnt[2] = {0, 0};
    for (int tid = 0; tid < 6; ++tid) {
        const int seat = tid / 3;
        const tank::Tank& t = s.tank[tid];
        int v;
        if (!t.alive) {
            v = -p.respawn_unit * 10 * tank::respawn_in(s, tid);
        } else {
            int fld = m.field[tid][t.pos];
            const int g = m.goal[tid];
            const int st = (t.level >= 2 && s.P.level2_steel) ? 1 : 0;
            // Rollout 中动态切目标（保持连续偏移，无跳变惩罚）：
            // 1) 抢星车在推演中吃完星/升级后立即切向进攻敌基地；
            // 2) 猎杀车在目标敌车被击毁后立即切向进攻敌基地。
            if (g > 0 && g <= m.n_supply) {
                const int k = g - 1;
                const bool star_gone = ((m.root_star_mask >> k) & 1) && !((s.star_mask >> k) & 1);
                if (t.level > m.root_level[tid] || t.level >= s.P.max_level || star_gone) {
                    const int anchor_c = m.supply_pos[k];
                    fld = m.field[tid][anchor_c] +
                          (m.attack_field_at(tid, st, t.pos) - m.attack_field_at(tid, st, anchor_c));
                }
            } else if (g > m.n_supply) {
                const int j = (1 - seat) * 3 + (g - m.n_supply - 1);
                if (!s.tank[j].alive) {
                    const int anchor_c = m.root_pos[tid];
                    fld = m.field[tid][anchor_c] +
                          (m.attack_field_at(tid, st, t.pos) - m.attack_field_at(tid, st, anchor_c));
                }
            }
            v = (p.alive_unit + p.hp_unit * int(t.hp) + p.level_unit * int(t.level)) * 10 + fld;
            if (tank::can_fire(s, tid)) v += p.can_fire_bonus * 14;
            // 清线直瞄敌基地位置价值（EA §二.2 / §三 / §七.2；多车同线按限伤递减）
            if (p.clear_los_unit > 0) {
                const int base = s.base_pos[1 - seat];
                int dir = -1;
                if (tank::cell_x(base) == tank::cell_x(t.pos)) dir = base > t.pos ? tank::DOWN : tank::UP;
                else if (tank::cell_y(base) == tank::cell_y(t.pos)) dir = base > t.pos ? tank::RIGHT : tank::LEFT;
                if (dir >= 0) {
                    bool clear = true;
                    for (int c = t.pos + tank::DIR_DELTA[dir]; c != base; c += tank::DIR_DELTA[dir]) {
                        const uint8_t g = s.grid[c];
                        if (g == tank::BRICK || g == tank::STEEL || tank::tank_at(s, c) >= 0) {
                            clear = false;
                            break;
                        }
                    }
                    if (clear) {
                        const int dis = rich_detail::md(base, t.pos);
                        int los = (p.clear_los_unit * 10 * 100) / (100 + 35 * dis);
                        if (t.level == 0 && tank::type_of(tid) != tank::FIRE) los = (los * 80) / 100;
                        ++los_cnt[seat];
                        if (los_cnt[seat] > 1) los = (los * 55) / 100;
                        v += los;
                    }
                }
            }
            for (int j = 0; j < 6; ++j)
                if (j / 3 != seat && !s.tank[j].alive && s.spawn[j] == t.pos)
                    v -= (tank::respawn_in(s, j) <= 1 ? p.spawn_trap_near : p.spawn_trap_far) * 10;
            if (m.hist != nullptr && p.history_pen > 0) {
                const int h = m.hist[tid][t.pos];
                v -= std::min(8, h) * p.history_pen;
            }
        }
        z += (seat == 0 ? v : -v);
    }
    // 本回合被拆掉的墙（wall_hash 快路径，仅当墙发生变化时扫描根墙列表）
    if (s.wall_hash != m.root_wall_hash) {
        for (int k = 0; k < m.nw; ++k) {
            const int c = m.walls[k];
            if (s.grid[c] == tank::EMPTY) z += m.wallval[c];
        }
    }
    z += rich_detail::bullet_points(s, m, p);
    z += rich_detail::threat_points_seat0(s, p);
    return z;
}

inline int evaluate_rich(const State& s, int me, const RichMaps& m, const RichParams& p) {
    if (s.done) return rich_detail::terminal_value(s, me, p);
    const int z = eval_seat0(s, m, p);
    return me == 0 ? z : -z;
}

}  // namespace v2
