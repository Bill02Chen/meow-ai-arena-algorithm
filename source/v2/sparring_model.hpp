// sparring_model.hpp —— 官方默认陪练策略的公开状态精确复现模块（独立命名空间，仅作对手动作预测）。
//
// 来源声明（MIT License，按 AGENTS.md 与社区投稿规则保留）：
//   基于本仓库官方文件 `tank/tournament/sparring.cpp`（MIT License，SHA-256 前缀 1a8b3c75181d，
//   赛事默认宏 SP_BUDGET=14000, SP_STARW=90, SP_LVV=70, SP_STAR_REACH=60, SP_DEPTH=6, SP_FFFIX=1）。
//   改动说明：
//     1) 封装入 `namespace v2_opp_models::m_sparring`，避免全局符号与宏污染；
//     2) 移除默认关闭的 `SP_METHOD==1`（IBR）与 `SP_DEBUG` 死代码及冗余注释以控制单文件体积；
//     3) 拆分真实根历史推进 `advance_history` 与搜索 `decide_budgeted`，加入 `last_advanced_turn` 防重入与
//        每 16 次模拟的 CPU 预算中止保护（中止时标记 incomplete 丢弃半棵树，同时保留已完成的真实根历史）。
#pragma once

#include "tank.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace v2_opp_models {
namespace m_sparring {

using namespace tank;

static constexpr int SP_BUDGET = 14000;
static constexpr int SP_DEPTH = 6;
static constexpr int SP_UCB = 80;
static constexpr int SP_PRIOR_T = 12;
static constexpr int SP_FPU = 0;
static constexpr int SP_STARW = 90;
static constexpr int SP_LVV = 70;
static constexpr int SP_STAR_REACH = 60;
static constexpr int SP_TV = 22;
static constexpr int SP_TV_FIRE = 34;
static constexpr int SP_THREAT = 40;
static constexpr int SP_MAX_HUNTERS = 1;
static constexpr int SP_GUARDS = 1;
static constexpr int SP_GUARD_RANGE = 48;
static constexpr int SP_FAR_COST = 3;
static constexpr int SP_BLOCK_STILL = 0;
static constexpr int SP_HUNT_MAX = 64;
static constexpr int SP_SQUASH = 600;
static constexpr int SP_ROLLOUT_RANDOM = 4;

static constexpr int BIG = 30000;
static constexpr int MAX_ACTS = 22;

struct Maps {
    bool valid = false;
    uint64_t wall_hash = 0;
    int16_t atk[2][CELLS];
    int16_t sup[MAX_SUPPLY][CELLS];
    int n_key[2];
    int16_t key_cell[2][24];
    int16_t key_val[2][24];
};
static Maps M;

static void flood(const State& s, int16_t* dist) {
    static int queue[CELLS * 16];
    int head = 0, tail = 0;
    for (int c = 0; c < CELLS; ++c)
        if (dist[c] < BIG) queue[tail++] = c;
    while (head < tail) {
        const int c = queue[head++ % (CELLS * 16)];
        for (int d = 0; d < 4; ++d) {
            const int n = c + DIR_DELTA[d];
            const uint8_t g = s.grid[n];
            if (g != EMPTY && g != BRICK) continue;
            const int nd = dist[c] + (g == BRICK ? 12 : 4);
            if (nd < dist[n]) { dist[n] = int16_t(nd); queue[tail++ % (CELLS * 16)] = n; }
        }
    }
}

static void build_maps(const State& s) {
    if (M.valid && M.wall_hash == s.wall_hash) return;
    M.valid = true;
    M.wall_hash = s.wall_hash;
    for (int seat = 0; seat < 2; ++seat) {
        int16_t* dist = M.atk[seat];
        for (int c = 0; c < CELLS; ++c) dist[c] = BIG;
        M.n_key[seat] = 0;
        for (int d = 0; d < 4; ++d) {
            int bricks = 0, k = 1;
            for (int c = s.base_pos[1 - seat] + DIR_DELTA[d];; c += DIR_DELTA[d], ++k) {
                const uint8_t g = s.grid[c];
                if (g == BRICK) {
                    if (M.n_key[seat] < 24) {
                        M.key_cell[seat][M.n_key[seat]] = int16_t(c);
                        M.key_val[seat][M.n_key[seat]++] = int16_t(bricks == 0 ? 16 : 8);
                    }
                    dist[c] = int16_t(8 * bricks + 12 + (k > 2 ? 2 * (k - 2) : 0));
                    ++bricks;
                    continue;
                }
                if (g == WATER) continue;
                if (g != EMPTY) break;
                dist[c] = int16_t(8 * bricks + (k > 2 ? 2 * (k - 2) : 0));
            }
        }
        flood(s, dist);
    }
    for (int k = 0; k < s.n_supply; ++k) {
        for (int c = 0; c < CELLS; ++c) M.sup[k][c] = BIG;
        M.sup[k][s.supply[k]] = 0;
        flood(s, M.sup[k]);
    }
}

static uint8_t root_grid[CELLS];
static int soon_mask;
static int16_t atk_of[6][CELLS];
static int still[6], still_pos[6];

static void build_tank_maps(const State& s) {
    for (int j = 0; j < 6; ++j) {
        if (s.tank[j].alive && s.tank[j].pos == still_pos[j]) still[j] += 1;
        else still[j] = 0;
        still_pos[j] = s.tank[j].alive ? s.tank[j].pos : -1;
    }
    for (int i = 0; i < 6; ++i) {
        const int seat = i / 3;
        int16_t* dist = atk_of[i];
        for (int c = 0; c < CELLS; ++c) dist[c] = BIG;
        for (int d = 0; d < 4; ++d) {
            int bricks = 0, k = 1;
            for (int c = s.base_pos[1 - seat] + DIR_DELTA[d];; c += DIR_DELTA[d], ++k) {
                const uint8_t g = s.grid[c];
                if (g == BRICK) {
                    dist[c] = int16_t(8 * bricks + 12 + (k > 2 ? SP_FAR_COST * (k - 2) : 0));
                    ++bricks;
                    continue;
                }
                if (g == WATER) continue;
                if (g != EMPTY) break;
                dist[c] = int16_t(8 * bricks + (k > 2 ? SP_FAR_COST * (k - 2) : 0));
                bool blocked = false;
                for (int j = 0; j < 6; ++j)
                    blocked |= j != i && s.tank[j].alive && s.tank[j].pos == c && still[j] >= SP_BLOCK_STILL;
                if (blocked) break;
            }
        }
        static int queue[CELLS * 16];
        static int16_t extra[CELLS];
        for (int c = 0; c < CELLS; ++c) extra[c] = 0;
        for (int j = 0; j < 6; ++j)
            if (j != i && s.tank[j].alive) extra[s.tank[j].pos] = int16_t(still[j] >= 3 ? 24 : 8);
        int head = 0, tail = 0;
        for (int c = 0; c < CELLS; ++c)
            if (dist[c] < BIG) queue[tail++] = c;
        while (head < tail) {
            const int c = queue[head++ % (CELLS * 16)];
            for (int d = 0; d < 4; ++d) {
                const int n = c + DIR_DELTA[d];
                const uint8_t g = s.grid[n];
                if (g != EMPTY && g != BRICK) continue;
                const int nd = dist[c] + (g == BRICK ? 12 : 4) + extra[c];
                if (nd < dist[n]) { dist[n] = int16_t(nd); queue[tail++ % (CELLS * 16)] = n; }
            }
        }
    }
}

static inline int progress_cost(int i, int pos) {
    int a = atk_of[i][pos];
    if (a > 240) a = 240;
    return i % 3 == FAST ? a * 5 / 8 : a;
}

static int root_me;
static int hunt_target[6];
static int16_t hunt_map[3][CELLS];
static int16_t post_map[CELLS];
static bool holding[6];
static int prev_target[3];

static int stale_turns;
static int stale_hp[2], stale_kills[2];
static uint64_t stale_walls;

static void assign_roles(const State& s, int me) {
    if (s.base_hp[0] != stale_hp[0] || s.base_hp[1] != stale_hp[1] || s.kills[0] != stale_kills[0] ||
        s.kills[1] != stale_kills[1] || s.wall_hash != stale_walls) {
        stale_turns = 0;
        stale_hp[0] = s.base_hp[0]; stale_hp[1] = s.base_hp[1];
        stale_kills[0] = s.kills[0]; stale_kills[1] = s.kills[1];
        stale_walls = s.wall_hash;
    } else {
        stale_turns += 1;
    }
    int max_hunters = SP_MAX_HUNTERS;
    if (stale_turns >= 10 && max_hunters > 1) max_hunters = 1;
    if (stale_turns >= 30) max_hunters = 0;
    int n_hunters = 0;
    root_me = me;
    for (int i = 0; i < 6; ++i) { hunt_target[i] = -1; holding[i] = false; }
    const int foe0 = 3 * (1 - me);
    int threat[3], threat_cost[3], n = 0;
    for (int k = 0; k < 3; ++k) {
        if (!s.tank[foe0 + k].alive) continue;
        int c = M.atk[1 - me][s.tank[foe0 + k].pos];
        if (k == FAST) c = c * 5 / 8;
        if (c > SP_THREAT) continue;
        int at = n++;
        while (at > 0 && threat_cost[at - 1] > c) {
            threat[at] = threat[at - 1];
            threat_cost[at] = threat_cost[at - 1];
            --at;
        }
        threat[at] = k;
        threat_cost[at] = c;
    }
    bool used[3] = {};
    int now_target[3] = {-1, -1, -1};
    for (int q = 0; q < n && n_hunters < max_hunters; ++q) {
        const int k = threat[q], foe = foe0 + k;
        int16_t* dist = hunt_map[k];
        for (int c = 0; c < CELLS; ++c) dist[c] = BIG;
        for (int d = 0; d < 4; ++d) {
            int steps = 1;
            for (int c = s.tank[foe].pos + DIR_DELTA[d]; s.grid[c] == EMPTY || s.grid[c] == WATER;
                 c += DIR_DELTA[d], ++steps)
                if (s.grid[c] == EMPTY) dist[c] = int16_t(steps <= 2 ? 0 : 2 * (steps - 2));
        }
        flood(s, dist);
        int best = -1, best_eta = SP_HUNT_MAX;
        for (int t = 0; t < 3; ++t) {
            if (used[t]) continue;
            const int i = 3 * me + t;
            const bool alive = s.tank[i].alive;
            const int pos = alive ? s.tank[i].pos : s.spawn[i];
            int eta = dist[pos] >= BIG ? BIG : (t == FAST ? dist[pos] * 5 / 8 : dist[pos]);
            if (!alive) eta += 4 * respawn_in(s, i);
            if (alive && progress_cost(i, pos) <= 4 && eta > 8) continue;
            if (prev_target[t] == foe) eta -= 8;
            if (!(t == ARMOR)) eta += 12;
            if (eta < best_eta) { best_eta = eta; best = t; }
        }
        if (best >= 0) {
            ++n_hunters;
            used[best] = true;
            hunt_target[3 * me + best] = foe;
            now_target[best] = foe;
        }
    }
    for (int t = 0; t < 3; ++t) prev_target[t] = now_target[t];
    {
        bool coming = false;
        for (int k = 0; k < 3; ++k) {
            if (!s.tank[foe0 + k].alive) continue;
            int c = M.atk[1 - me][s.tank[foe0 + k].pos];
            if (k == FAST) c = c * 5 / 8;
            coming |= c <= SP_GUARD_RANGE;
        }
        static const int order[3] = {ARMOR, FAST, FIRE};
        const int n_guards = SP_GUARDS;
        for (int q = 0; q < n_guards && q < 3; ++q) {
            const int i = 3 * me + order[q];
            if (coming && hunt_target[i] < 0 && stale_turns < 30) holding[i] = true;
        }
        for (int c = 0; c < CELLS; ++c) post_map[c] = BIG;
        const int fwd = me == 0 ? UP : DOWN;
        const int post = s.base_pos[me] + 3 * DIR_DELTA[fwd];
        for (int d = 0; d < 4; ++d) {
            const int c = post + DIR_DELTA[d];
            if (s.grid[c] == EMPTY) post_map[c] = 0;
        }
        if (s.grid[post] == EMPTY) post_map[post] = 0;
        flood(s, post_map);
    }
}

static inline int tank_cost(const State& s, int i, int pos) {
    const int target = hunt_target[i];
    if (holding[i]) { const int a = post_map[pos]; return a > 240 ? 240 : (i % 3 == FAST ? a * 5 / 8 : a); }
    if (target < 0) return progress_cost(i, pos);
    if (!s.tank[target].alive) return 0;
    int a = hunt_map[target % 3][pos];
    if (a > 240) a = 240;
    return i % 3 == FAST ? a * 5 / 8 : a;
}

static int evaluate(const State& s) {
    if (s.done) {
        if (s.winner < 0) return 0;
        return (s.winner == 0 ? 6000 : -6000) + 10 * (s.base_hp[0] - s.base_hp[1]);
    }
    static const int tv[3] = {SP_TV, SP_TV_FIRE, SP_TV};
    int e[2] = {0, 0};
    for (int seat = 0; seat < 2; ++seat) {
        e[seat] += 100 * s.base_hp[seat] + 8 * s.kills[seat] + 2 * s.stars_eaten[seat];
        for (int k = 0; k < M.n_key[seat]; ++k)
            if (s.grid[M.key_cell[seat][k]] != BRICK && root_grid[M.key_cell[seat][k]] == BRICK)
                e[seat] += M.key_val[seat][k];
    }
    for (int i = 0; i < 6; ++i) {
        const Tank& t = s.tank[i];
        const int seat = i / 3, type = i % 3;
        if (t.alive) {
            e[seat] -= tv[type] * tank_cost(s, i, t.pos) / 4;
            e[seat] += 15 * (t.hp - 1) + SP_LVV * t.level;
        } else {
            e[seat] -= tv[type] * (tank_cost(s, i, s.spawn[i]) + 4 * respawn_in(s, i)) / 4 + 10;
        }
    }
    const int mask = s.star_mask | soon_mask;
    if (mask) {
        for (int k = 0; k < s.n_supply; ++k) {
            if (!((mask >> k) & 1)) continue;
            for (int seat = 0; seat < 2; ++seat) {
                int best = BIG;
                for (int i = 3 * seat; i < 3 * seat + 3; ++i) {
                    if (!s.tank[i].alive || s.tank[i].level >= s.P.max_level) continue;
                    int a = M.sup[k][s.tank[i].pos];
                    if (i % 3 == FAST) a = a * 5 / 8;
                    if (a < best) best = a;
                }
                const int bonus = SP_STARW - best / 2;
                if (bonus > 0) e[seat] += bonus;
            }
        }
    }
    for (int b = 0; b < s.n_bullets; ++b) {
        const Bullet& bl = s.bullet[b];
        int c = bl.pos;
        for (int k = 1; k <= 8; ++k) {
            c += DIR_DELTA[bl.dir];
            const uint8_t g = s.grid[c];
            if (g == WATER) continue;
            if (g == BASE0 || g == BASE1) { e[g - BASE0] -= 70; break; }
            if (g != EMPTY) break;
            int v = -1;
            for (int i = 0; i < 6; ++i)
                if (s.tank[i].alive && s.tank[i].pos == c) v = i;
            if (v >= 0) {
                e[v / 3] -= k <= 2 ? 20 : 5;
                break;
            }
        }
    }
    return e[0] - e[1];
}

struct Scan { bool useful; int prior; bool danger; };

static Scan scan_dir(const State& s, int i, int d) {
    Scan r{false, 0, false};
    const int seat = i / 3;
    int bricks = 0, c = s.tank[i].pos;
    for (int k = 1; k <= 14; ++k) {
        c += DIR_DELTA[d];
        const uint8_t g = s.grid[c];
        if (g == WATER) continue;
        if (g == BRICK) {
            if (bricks == 0) {
                bool key = false;
                for (int q = 0; q < M.n_key[seat]; ++q) key |= M.key_cell[seat][q] == c;
                if (key && k <= 6) { r.useful = true; r.prior = r.prior > 62 ? r.prior : 62; }
                else if (k <= 2) { r.useful = true; r.prior = r.prior > 30 ? r.prior : 30; }
            }
            ++bricks;
            continue;
        }
        if (g == BASE0 + (1 - seat)) {
            if (k <= 6) { r.useful = true; const int p = 96 - 10 * bricks; r.prior = r.prior > p ? r.prior : p; }
            break;
        }
        if (g == STEEL) {
            if (bricks == 0 && k <= 2 && s.tank[i].level >= 2 && s.P.level2_steel) {
                r.useful = true;
                r.prior = r.prior > 25 ? r.prior : 25;
            }
            break;
        }
        if (g != EMPTY) break;
        if (bricks) continue;
        for (int b = 0; b < s.n_bullets; ++b)
            if (s.bullet[b].pos == c && s.bullet[b].dir == (d ^ 1) && k <= 6) {
                r.useful = true;
                r.danger = true;
                r.prior = r.prior > 85 ? r.prior : 85;
            }
        int v = -1;
        for (int j = 0; j < 6; ++j)
            if (s.tank[j].alive && s.tank[j].pos == c) v = j;
        if (v >= 0) {
            if (v / 3 == seat) break;
            r.useful = true;
            const bool armed = can_fire(s, v);
            if (k <= 2 && armed) r.danger = true;
            const int p = k <= 2 ? (armed ? 88 : 99) : (k <= 4 ? 64 : 44);
            r.prior = r.prior > p ? r.prior : p;
            break;
        }
        if (k <= 5 && !r.useful) {
            const int side = (d < 2) ? 1 : STRIDE;
            for (int j = 3 * (1 - seat); j < 3 * (1 - seat) + 3; ++j)
                if (s.tank[j].alive && (s.tank[j].pos == c + side || s.tank[j].pos == c - side)) {
                    r.useful = true;
                    r.prior = 36;
                }
        }
    }
    return r;
}

struct Node {
    int32_t visits;
    float total;
    int32_t child[MAX_ACTS];
    int32_t n[MAX_ACTS];
    float sum[MAX_ACTS];
    float p[MAX_ACTS];
    Cmd act[MAX_ACTS];
    uint8_t n_acts;
};

static int goal_cost(const State& s, int i, int pos) {
    if (hunt_target[i] >= 0) return hunt_map[hunt_target[i] % 3][pos];
    if (holding[i]) return post_map[pos];
    int a = atk_of[i][pos];
    if (s.tank[i].level < s.P.max_level && (s.star_mask | soon_mask)) {
        for (int k = 0; k < s.n_supply; ++k)
            if (((s.star_mask | soon_mask) >> k) & 1) {
                const int b = M.sup[k][pos] + 8;
                if (b < a && M.sup[k][pos] <= SP_STAR_REACH) a = b;
            }
    }
    return a;
}

static void build_actions(Node& nd, const State& s, int i) {
    Cmd list[N_CMDS];
    const int n = legal_commands(s, i, list);
    const Tank& t = s.tank[i];
    Scan sc[4];
    bool danger = false;
    for (int d = 0; d < 4; ++d) { sc[d] = scan_dir(s, i, d); danger |= sc[d].danger; }
    const int here = goal_cost(s, i, t.pos);
    Cmd acts[N_CMDS];
    int prior[N_CMDS], m = 0;
    int ends[N_CMDS], n_ends = 0;
    for (int k = 0; k < n; ++k) {
        const Cmd c = list[k];
        int p;
        if (c == STAY) {
            p = 46;
        } else if (is_fire(c)) {
            if (!sc[c - 5].useful) continue;
            p = sc[c - 5].prior;
        } else if (is_move(c)) {
            const int to = t.pos + DIR_DELTA[c - 1];
            p = 50 + (here - goal_cost(s, i, to)) * 2;
            if (danger && !sc[c - 1].danger && !sc[(c - 1) ^ 1].danger) p += 30;
        } else {
            const int d1 = (c - 9) >> 2, d2 = (c - 9) & 3;
            const int mid = t.pos + DIR_DELTA[d1];
            if (s.grid[mid] != EMPTY) continue;
            const int to = mid + DIR_DELTA[d2];
            if (to == t.pos) {
                if (!danger || sc[d1].danger || sc[d2].danger) continue;
                p = 70;
            } else {
                if (s.grid[to] != EMPTY) continue;
                bool dup = false;
                for (int q = 0; q < n_ends; ++q) dup |= ends[q] == to;
                if (dup) continue;
                ends[n_ends++] = to;
                p = 52 + (here - goal_cost(s, i, to)) * 2;
                if (danger) p += 20;
            }
        }
        acts[m] = c;
        prior[m++] = p;
    }
    for (int a = 1; a < m; ++a)
        for (int b = a; b > 0 && prior[b] > prior[b - 1]; --b) {
            const int tp = prior[b]; prior[b] = prior[b - 1]; prior[b - 1] = tp;
            const Cmd tc = acts[b]; acts[b] = acts[b - 1]; acts[b - 1] = tc;
        }
    if (m > MAX_ACTS) m = MAX_ACTS;
    nd.n_acts = uint8_t(m);
    float z = 0;
    for (int a = 0; a < m; ++a) {
        nd.act[a] = acts[a];
        nd.child[a] = -1;
        nd.n[a] = 0;
        nd.sum[a] = 0;
        nd.p[a] = std::exp(float(prior[a] - prior[0]) / float(SP_PRIOR_T));
        z += nd.p[a];
    }
    for (int a = 0; a < m; ++a) nd.p[a] /= z;
}

static uint64_t rng_state;
static inline uint32_t rng() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return uint32_t(rng_state >> 16);
}

static Cmd rollout_cmd(const State& s, int i) {
    const Tank& t = s.tank[i];
    const int seat = i / 3;
    const uint32_t r = rng();
    const bool armed = can_fire(s, i);
    if (armed && (r & 7) != 0) {
        for (int d = 0; d < 4; ++d) {
            int c = t.pos, bricks = 0;
            for (int k = 1; k <= 4; ++k) {
                c += DIR_DELTA[d];
                const uint8_t g = s.grid[c];
                if (g == WATER) continue;
                if (g == BRICK) { if (++bricks > 1) break; continue; }
                if (g == BASE0 + (1 - seat)) return cmd_fire(d);
                if (g != EMPTY) break;
                if (bricks) continue;
                int v = -1;
                for (int j = 0; j < 6; ++j)
                    if (s.tank[j].alive && s.tank[j].pos == c) v = j;
                if (v >= 0) {
                    if (v / 3 != seat && k <= 2) return cmd_fire(d);
                    break;
                }
            }
        }
    }
    const int16_t* dist = hunt_target[i] >= 0 ? hunt_map[hunt_target[i] % 3] : (holding[i] ? post_map : atk_of[i]);
    int pos = t.pos, dirs[2] = {-1, -1};
    const int steps = (i % 3 == FAST) ? 2 : 1;
    for (int k = 0; k < steps; ++k) {
        int best = -1, best_cost = dist[pos];
        if (((r >> (8 + 4 * k)) & 15) < 16 / SP_ROLLOUT_RANDOM) {
            const int d = (r >> (16 + 2 * k)) & 3;
            if (s.grid[pos + DIR_DELTA[d]] == EMPTY) best = d;
        } else {
            for (int d = 0; d < 4; ++d) {
                const int to = pos + DIR_DELTA[d];
                if (dist[to] < best_cost) { best_cost = dist[to]; best = d; }
            }
        }
        if (best < 0) break;
        if (s.grid[pos + DIR_DELTA[best]] == BRICK) {
            if (k == 0 && armed) return cmd_fire(best);
            break;
        }
        dirs[k] = best;
        pos += DIR_DELTA[best];
    }
    if (dirs[0] < 0) return STAY;
    if (dirs[1] < 0) return cmd_move(dirs[0]);
    return cmd_move2(dirs[0], dirs[1]);
}

static std::vector<Node> pool;
static int pool_used;
static int last_advanced_turn = -1;
static int last_advanced_seat = -1;
static bool history_broken = false;
static bool has_cached_pred = false;
static int cached_turn = -1;
static Orders cached_pred{};

static inline int new_node() {
    if (pool_used >= int(pool.size())) return -1;
    Node& nd = pool[pool_used];
    nd.visits = 0;
    nd.total = 0;
    nd.n_acts = 0;
    return pool_used++;
}

static inline int select_action(const Node& nd) {
    if (nd.visits == 0) return 0;
    const float sq = std::sqrt(float(nd.visits)) * (SP_UCB / 100.0f);
    const float fpu = nd.total / float(nd.visits) - SP_FPU / 100.0f;
    int best = 0;
    float best_u = -1e9f;
    for (int a = 0; a < nd.n_acts; ++a) {
        const float q = nd.n[a] ? nd.sum[a] / float(nd.n[a]) : fpu;
        const float u = q + sq * nd.p[a] / float(1 + nd.n[a]);
        if (u > best_u) { best_u = u; best = a; }
    }
    return best;
}

inline void init(const State& s, int me) {
    M.valid = false;
    for (int t = 0; t < 3; ++t) prev_target[t] = -1;
    for (int j = 0; j < 6; ++j) { still[j] = 0; still_pos[j] = -1; }
    stale_turns = 0;
    stale_hp[0] = stale_hp[1] = stale_kills[0] = stale_kills[1] = -1;
    stale_walls = 0;
    last_advanced_turn = -1;
    last_advanced_seat = me;
    history_broken = false;
    has_cached_pred = false;
    cached_turn = -1;
    const size_t want = size_t(SP_BUDGET) / SP_DEPTH * 6 + 64;
    if (pool.size() != (want < 600000 ? want : 600000)) pool.assign(want < 600000 ? want : 600000, Node{});
    build_maps(s);
}

inline bool advance_history(const State& s, int me) {
    if (history_broken || me != last_advanced_seat) {
        history_broken = true;
        return false;
    }
    if (s.turn == last_advanced_turn) return true;
    if (last_advanced_turn >= 0 && s.turn != last_advanced_turn + 1) {
        history_broken = true;
        return false;
    }
    build_maps(s);
    build_tank_maps(s);
    assign_roles(s, me);
    last_advanced_turn = s.turn;
    has_cached_pred = false;
    return true;
}

inline Orders decide_budgeted(const State& s, int me, double cap_ms, double min_left_ms, bool& completed) {
    completed = false;
    if (!advance_history(s, me)) return Orders{};
    if (has_cached_pred && cached_turn == s.turn) {
        completed = true;
        return cached_pred;
    }
    const double start_used = tank::budget_used();
    std::memcpy(root_grid, s.grid, sizeof(root_grid));
    soon_mask = 0;
    {
        const int t = s.turn;
        int next = s.P.supply_first;
        if (t >= next) next += ((t - s.P.supply_first) / s.P.supply_period + 1) * s.P.supply_period;
        if (next - t <= 8) soon_mask = ((1 << s.n_supply) - 1) & ~s.star_mask;
    }
    rng_state = 0x9E3779B97F4A7C15ULL ^ (uint64_t(s.turn) * 0x100000001B3ULL) ^ s.wall_hash;
    for (int k = 0; k < 4; ++k) rng();

    pool_used = 0;
    int root[6];
    for (int i = 0; i < 6; ++i) root[i] = new_node();

    int steps = 0, sims = 0;
    struct Visit { int32_t node; int8_t act; };
    Visit path[6][SP_DEPTH];
    int path_len[6];
    for (;;) {
        if (steps + SP_DEPTH > SP_BUDGET) break;
        if ((sims & 15) == 0 && (cap_ms > 0.0 || min_left_ms > 0.0)) {
            if ((cap_ms > 0.0 && tank::budget_used() - start_used >= cap_ms) ||
                (min_left_ms > 0.0 && tank::budget_left() < min_left_ms)) {
                return Orders{};
            }
        }
        State st = s;
        int cur[6];
        bool expanded[6] = {};
        for (int i = 0; i < 6; ++i) { cur[i] = root[i]; path_len[i] = 0; }
        int e_sum = 0, depth_done = 0;
        for (int depth = 0; depth < SP_DEPTH && !st.done; ++depth) {
            Orders o[2];
            for (int i = 0; i < 6; ++i) {
                if (!st.tank[i].alive) continue;
                Cmd c;
                if (cur[i] >= 0) {
                    Node& nd = pool[cur[i]];
                    if (nd.n_acts == 0) build_actions(nd, st, i);
                    const int a = select_action(nd);
                    c = nd.act[a];
                    path[i][path_len[i]++] = Visit{cur[i], int8_t(a)};
                    if (nd.child[a] < 0 && !expanded[i] && nd.n[a] > 0) {
                        nd.child[a] = new_node();
                        expanded[i] = true;
                    }
                    cur[i] = nd.child[a];
                } else {
                    c = rollout_cmd(st, i);
                }
                o[i / 3].cmd[i % 3] = c;
            }
            step(st, o[0], o[1]);
            ++steps;
            ++depth_done;
            e_sum += evaluate(st);
            if (st.done) e_sum += (SP_DEPTH - depth_done) * evaluate(st);
        }
        const int e = e_sum / SP_DEPTH;
        const float v = float(e) / (float(SP_SQUASH) + float(e < 0 ? -e : e));
        for (int i = 0; i < 6; ++i) {
            const float vi = i < 3 ? v : -v;
            for (int k = 0; k < path_len[i]; ++k) {
                Node& nd = pool[path[i][k].node];
                nd.visits += 1;
                nd.total += vi;
                nd.n[path[i][k].act] += 1;
                nd.sum[path[i][k].act] += vi;
            }
        }
        ++sims;
    }

    Orders out;
    for (int type = 0; type < 3; ++type) {
        const Node& nd = pool[root[tank_id(me, type)]];
        int best = -1;
        for (int a = 0; a < nd.n_acts; ++a)
            if (best < 0 || nd.n[a] > nd.n[best] ||
                (nd.n[a] == nd.n[best] && nd.n[a] > 0 && nd.sum[a] > nd.sum[best]))
                best = a;
        if (best >= 0) out.cmd[type] = nd.act[best];
    }
    for (int round = 0; round < 3; ++round) {
        Orders o[2];
        o[me] = out;
        for (int type = 0; type < 3; ++type) {
            const Node& nd = pool[root[tank_id(1 - me, type)]];
            int best = -1;
            for (int a = 0; a < nd.n_acts; ++a)
                if (best < 0 || nd.n[a] > nd.n[best]) best = a;
            if (best >= 0) o[1 - me].cmd[type] = nd.act[best];
        }
        State st = s;
        EventLog log;
        step(st, o[0], o[1], &log);
        int culprit = -1;
        for (const Event& e : log.list)
            if ((e.type == EV_HIT || e.type == EV_HIT_SWAP) && e.a / 3 == me && e.b / 3 == me &&
                is_fire(out.cmd[e.b % 3]))
                culprit = e.b;
        if (culprit < 0) break;
        const Node& nd = pool[root[culprit]];
        int best = -1;
        for (int a = 0; a < nd.n_acts; ++a)
            if (!is_fire(nd.act[a]) && (best < 0 || nd.n[a] > nd.n[best])) best = a;
        out.cmd[culprit % 3] = best >= 0 ? nd.act[best] : STAY;
    }
    completed = true;
    has_cached_pred = true;
    cached_turn = s.turn;
    cached_pred = out;
    return out;
}

inline Orders decide(const State& s, int me) {
    bool ok = false;
    return decide_budgeted(s, me, 0.0, 0.0, ok);
}

}  // namespace m_sparring
}  // namespace v2_opp_models
