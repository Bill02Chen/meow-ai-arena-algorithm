// nnue_features.hpp —— V4 视角对称（Siamese）稀疏 NNUE（180° 对称 + wall_hash SPFA +
// 5x5 自视角 + 4向射线 + 攻城拦截特征 + int8 量化推理 + Base85）。
// 特征、网络与推理为本稿独立实现，仅依赖官方 tank.hpp 与 C++20 标准库。
#pragma once

#include "tank.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define V3_HAS_AVX2_DISPATCH 1
#else
#define V3_HAS_AVX2_DISPATCH 0
#endif

namespace v3 {

inline constexpr int H_P = 96;          // 单视角隐层宽度（双视角合计 192 维！）
inline constexpr int H2 = 96;           // V4 交互隐层宽度（+50% 交互容量，12 x AVX2 float8！）
inline constexpr int N_POL_SEAT = 75;   // 单方 3 车 × 25 命令（双视角共享策略头）

// V4 单视角特征分区偏移（全部强泛化特征，N_PERSP = 1408）：
//   OFF_P_GLOBAL  = 0    (128): 回合/己方基地HP/血差/击毁差/星差/存活差/总血差/最快攻基/攻城数/星状态/必胜证书
//   OFF_P_MYTANK  = 128  (912): 己方 3 车 × 304 (粗位置64 + 精确x15/y15 + SPFA52 + 5x5自视角100 + 状态24 + 4向射线32)
//   OFF_P_OPPTANK = 1040 (192): 敌方 3 车 × 64  (粗位置16 + 精确x15/y15 + 攻我基ETA8 + 状态10)
//   OFF_P_DUEL    = 1232 (108): 3×3=9 对车对车战术对枪/拦截/血量差/快车突袭特征（每对 12 位）
//   OFF_P_BULLET  = 1344 (64) : 己/敌基地来弹限伤到达(12) + 弹数(12) + 粗区域方向弹(32) + 己基走廊通畅(8)
inline constexpr int OFF_P_GLOBAL = 0;
inline constexpr int OFF_P_MYTANK = 128;
inline constexpr int OFF_P_OPPTANK = 1040;
inline constexpr int OFF_P_DUEL = 1232;
inline constexpr int OFF_P_BULLET = 1344;
inline constexpr int N_PERSP = 1408;
inline constexpr int MAX_PERSP_FEAT = 340;

// 180° 中心旋转对称（Tank Battle 精确出生点对称：x -> 14-x, y -> 14-y, U<->D, L<->R, 座位 0<->1）
inline constexpr int rot180_dir(int d) { return d ^ 1; }
inline constexpr int flip_x_dir(int d) { return d >= 2 ? (d ^ 1) : d; }
inline constexpr int flip_y_dir(int d) { return d < 2 ? (d ^ 1) : d; }

inline constexpr tank::Cmd rot180_cmd(tank::Cmd c) {
    if (c == tank::STAY) return tank::STAY;
    if (c <= 4) return tank::cmd_move(rot180_dir(c - 1));
    if (c <= 8) return tank::cmd_fire(rot180_dir(c - 5));
    if (c <= 24) {
        const int d1 = (c - 9) >> 2;
        const int d2 = (c - 9) & 3;
        return tank::cmd_move2(rot180_dir(d1), rot180_dir(d2));
    }
    return tank::STAY;
}

inline constexpr tank::Cmd flip_x_cmd(tank::Cmd c) {
    if (c == tank::STAY) return tank::STAY;
    if (c <= 4) return tank::cmd_move(flip_x_dir(c - 1));
    if (c <= 8) return tank::cmd_fire(flip_x_dir(c - 5));
    if (c <= 24) {
        const int d1 = (c - 9) >> 2;
        const int d2 = (c - 9) & 3;
        return tank::cmd_move2(flip_x_dir(d1), flip_x_dir(d2));
    }
    return tank::STAY;
}

inline int rot180_cell(int c, int sz) {
    if (c == tank::NO_CELL) return tank::NO_CELL;
    return tank::cell_of(sz - 1 - tank::cell_x(c), sz - 1 - tank::cell_y(c));
}

inline int flip_x_cell(int c, int sz) {
    if (c == tank::NO_CELL) return tank::NO_CELL;
    return tank::cell_of(sz - 1 - tank::cell_x(c), tank::cell_y(c));
}

inline tank::State rot180_state(const tank::State& s) {
    tank::State m = s;
    const int sz = s.P.size;
    m.base_pos[0] = int16_t(rot180_cell(s.base_pos[1], sz));
    m.base_pos[1] = int16_t(rot180_cell(s.base_pos[0], sz));
    for (int i = 0; i < 6; ++i) {
        const int src = (i + 3) % 6;
        m.spawn[i] = int16_t(rot180_cell(s.spawn[src], sz));
        m.tank[i] = s.tank[src];
        m.tank[i].pos = int16_t(rot180_cell(s.tank[src].pos, sz));
    }
    for (int k = 0; k < s.n_supply; ++k) m.supply[k] = int16_t(rot180_cell(s.supply[k], sz));
    m.base_hp[0] = s.base_hp[1];
    m.base_hp[1] = s.base_hp[0];
    m.base_quiet[0] = s.base_quiet[1];
    m.base_quiet[1] = s.base_quiet[0];
    m.kills[0] = s.kills[1];
    m.kills[1] = s.kills[0];
    m.stars_eaten[0] = s.stars_eaten[1];
    m.stars_eaten[1] = s.stars_eaten[0];
    m.base_dmg[0] = s.base_dmg[1];
    m.base_dmg[1] = s.base_dmg[0];
    if (m.winner >= 0) m.winner = int8_t(1 - m.winner);
    for (int b = 0; b < s.n_bullets; ++b) {
        m.bullet[b] = s.bullet[b];
        m.bullet[b].pos = int16_t(rot180_cell(s.bullet[b].pos, sz));
        m.bullet[b].dir = int8_t(rot180_dir(s.bullet[b].dir));
        m.bullet[b].owner = int8_t((s.bullet[b].owner + 3) % 6);
    }
    uint64_t wh = 0;
    for (int y = 0; y < sz; ++y) {
        for (int x = 0; x < sz; ++x) {
            uint8_t g = s.grid[tank::cell_of(sz - 1 - x, sz - 1 - y)];
            if (g == tank::BASE0) g = tank::BASE1;
            else if (g == tank::BASE1) g = tank::BASE0;
            const int dst = tank::cell_of(x, y);
            m.grid[dst] = g;
            if (g == tank::BRICK || g == tank::STEEL) wh ^= tank::wall_key(dst);
        }
    }
    m.wall_hash = wh;
    return m;
}

inline tank::State flip_x_state(const tank::State& s) {
    tank::State m = s;
    const int sz = s.P.size;
    m.base_pos[0] = int16_t(flip_x_cell(s.base_pos[0], sz));
    m.base_pos[1] = int16_t(flip_x_cell(s.base_pos[1], sz));
    for (int i = 0; i < 6; ++i) {
        m.spawn[i] = int16_t(flip_x_cell(s.spawn[i], sz));
        m.tank[i].pos = int16_t(flip_x_cell(s.tank[i].pos, sz));
    }
    for (int k = 0; k < s.n_supply; ++k) m.supply[k] = int16_t(flip_x_cell(s.supply[k], sz));
    for (int b = 0; b < s.n_bullets; ++b) {
        m.bullet[b].pos = int16_t(flip_x_cell(s.bullet[b].pos, sz));
        m.bullet[b].dir = int8_t(flip_x_dir(s.bullet[b].dir));
    }
    uint64_t wh = 0;
    for (int y = 0; y < sz; ++y) {
        for (int x = 0; x < sz; ++x) {
            const uint8_t g = s.grid[tank::cell_of(sz - 1 - x, y)];
            const int dst = tank::cell_of(x, y);
            m.grid[dst] = g;
            if (g == tank::BRICK || g == tank::STEEL) wh ^= tank::wall_key(dst);
        }
    }
    m.wall_hash = wh;
    return m;
}

// 按 wall_hash 缓存的 SPFA 距离图（攻基 / 守家 / 补给点，单位 1/2 回合，支持 2 级破钢）
struct DistMaps {
    uint64_t hash = 0;
    bool valid = false;
    uint16_t atk[2][2][tank::CELLS];
    uint16_t sup[3][tank::CELLS];
    uint8_t base_line_bkt[2][4];
};

struct DistCache {
    static constexpr int N_SLOTS = 128;
    DistMaps slots[N_SLOTS];

    void reset() {
        for (auto& sl : slots) sl.valid = false;
    }

    static void run_spfa(const tank::State& s, uint16_t* dist, bool break_steel) {
        int q[1024], head = 0, tail = 0;
        bool inq[tank::CELLS] = {};
        for (int c = 0; c < tank::CELLS; ++c) {
            if (dist[c] < 500) {
                q[tail++ & 1023] = c;
                inq[c] = true;
            }
        }
        const uint8_t max_pass = break_steel ? tank::STEEL : tank::BRICK;
        while (head < tail) {
            const int c = q[head++ & 1023];
            inq[c] = false;
            const int base_v = dist[c] + 2 + (s.grid[c] == tank::EMPTY ? 0 : 4);
            for (int d = 0; d < 4; ++d) {
                const int nb = c + tank::DIR_DELTA[d];
                if (s.grid[nb] > max_pass) continue;
                if (base_v < dist[nb]) {
                    dist[nb] = uint16_t(base_v);
                    if (!inq[nb]) {
                        inq[nb] = true;
                        q[tail++ & 1023] = nb;
                    }
                }
            }
        }
    }

    // 增量局部 SPFA：仅从破砖格及其邻格松弛（单调减小，耗时 ~1.5 us，100% 实时精确！）
    static void run_spfa_seeds(const tank::State& s, uint16_t* dist, bool break_steel,
                               const int* seeds, int n_seeds) {
        int q[1024], head = 0, tail = 0;
        bool inq[tank::CELLS] = {};
        const uint8_t max_pass = break_steel ? tank::STEEL : tank::BRICK;
        for (int i = 0; i < n_seeds; ++i) {
            const int sc = seeds[i];
            if (dist[sc] < 500 && !inq[sc]) { inq[sc] = true; q[tail++ & 1023] = sc; }
            for (int d = 0; d < 4; ++d) {
                const int nb = sc + tank::DIR_DELTA[d];
                if (s.grid[nb] <= max_pass && dist[nb] < 500 && !inq[nb]) {
                    inq[nb] = true;
                    q[tail++ & 1023] = nb;
                }
            }
        }
        while (head < tail) {
            const int c = q[head++ & 1023];
            inq[c] = false;
            const int base_v = dist[c] + 2 + (s.grid[c] == tank::EMPTY ? 0 : 4);
            for (int d = 0; d < 4; ++d) {
                const int nb = c + tank::DIR_DELTA[d];
                if (s.grid[nb] > max_pass) continue;
                if (base_v < dist[nb]) {
                    dist[nb] = uint16_t(base_v);
                    if (!inq[nb]) {
                        inq[nb] = true;
                        q[tail++ & 1023] = nb;
                    }
                }
            }
        }
    }

    // 在 MCTS 叶子中按 wall_hash 增量更新 DistMaps（无破砖 0 ns；破砖走 128 槽缓存 + 局部松弛 ~1.5 us）
    const DistMaps& get_delta(const tank::State& s, const tank::State& root_s, const DistMaps& root_dm) {
        if (s.wall_hash == root_dm.hash) return root_dm;
        DistMaps& dm = slots[((s.wall_hash >> 32) ^ (s.wall_hash & 0xFFFFFFFFULL)) & (N_SLOTS - 1)];
        if (dm.valid && dm.hash == s.wall_hash) return dm;
        dm = root_dm;
        dm.hash = s.wall_hash;
        dm.valid = true;

        int broken[32];
        int nb = 0;
        const int sz = s.P.size;
        for (int y = 0; y < sz && nb < 32; ++y) {
            const int row = tank::cell_of(0, y);
            for (int x = 0; x < sz && nb < 32; ++x) {
                const int c = row + x;
                if (s.grid[c] != root_s.grid[c]) broken[nb++] = c;
            }
        }
        if (nb == 0) return dm;

        bool any_lv2 = false;
        if (s.P.level2_steel) {
            for (int i = 0; i < 6; ++i) if (s.tank[i].alive && s.tank[i].level >= 2) any_lv2 = true;
        }
        const int st_lim = any_lv2 ? 2 : 1;

        for (int tb = 0; tb < 2; ++tb) {
            const int bp = s.base_pos[tb];
            const int bpx = tank::cell_x(bp), bpy = tank::cell_y(bp);
            bool axis_changed = false;
            for (int i = 0; i < nb; ++i) {
                if (tank::cell_x(broken[i]) == bpx || tank::cell_y(broken[i]) == bpy) {
                    axis_changed = true;
                    break;
                }
            }
            if (axis_changed) {
                for (int d = 0; d < 4; ++d) {
                    int bricks = 0;
                    bool steel_near = false;
                    int c = bp;
                    for (int k = 1; k <= 6; ++k) {
                        c += tank::DIR_DELTA[d];
                        const uint8_t g = s.grid[c];
                        if (g == tank::BRICK) ++bricks;
                        else if (g == tank::STEEL || g == tank::OUTSIDE || g >= tank::BASE0) {
                            if (k <= 3) steel_near = true;
                            break;
                        }
                    }
                    dm.base_line_bkt[tb][d] = uint8_t(steel_near ? 3 : std::min(2, bricks));
                }
            }
            for (int st = 0; st < st_lim; ++st) {
                uint16_t* dist = dm.atk[tb][st];
                int seeds[64];
                int ns = 0;
                for (int i = 0; i < nb && ns < 32; ++i) seeds[ns++] = broken[i];
                if (axis_changed) {
                    const uint8_t max_pass = st ? tank::STEEL : tank::BRICK;
                    for (int d = 0; d < 4; ++d) {
                        int walls = 0;
                        for (int c = bp + tank::DIR_DELTA[d], k = 1;; c += tank::DIR_DELTA[d], ++k) {
                            const uint8_t g = s.grid[c];
                            if (g >= tank::BASE0 || (g == tank::STEEL && !st)) break;
                            if (g == tank::WATER) continue;
                            if (g <= max_pass) {
                                const int val = walls + (k > 2 ? (k - 2) : 0);
                                if (val < dist[c]) {
                                    dist[c] = uint16_t(val);
                                    if (ns < 64) seeds[ns++] = c;
                                }
                            }
                            if (g != tank::EMPTY) walls += 4;
                        }
                    }
                }
                run_spfa_seeds(s, dist, st != 0, seeds, ns);
            }
        }
        // 若有星或即将刷星，顺便局部更新补给点距离
        int next_star = s.P.supply_first;
        if (s.turn >= next_star)
            next_star += ((s.turn - s.P.supply_first) / s.P.supply_period + 1) * s.P.supply_period;
        if (s.star_mask || (next_star - s.turn <= 6)) {
            for (int k = 0; k < s.n_supply && k < 3; ++k) {
                run_spfa_seeds(s, dm.sup[k], false, broken, nb);
            }
        }
        return dm;
    }

    const DistMaps& get(const tank::State& s) {
        DistMaps& dm = slots[((s.wall_hash >> 32) ^ (s.wall_hash & 0xFFFFFFFFULL)) & (N_SLOTS - 1)];
        if (dm.valid && dm.hash == s.wall_hash) return dm;
        dm.hash = s.wall_hash;
        dm.valid = true;

        for (int tb = 0; tb < 2; ++tb) {
            const int bp = s.base_pos[tb];
            for (int d = 0; d < 4; ++d) {
                int bricks = 0;
                bool steel_near = false;
                int c = bp;
                for (int k = 1; k <= 6; ++k) {
                    c += tank::DIR_DELTA[d];
                    const uint8_t g = s.grid[c];
                    if (g == tank::BRICK) ++bricks;
                    else if (g == tank::STEEL || g == tank::OUTSIDE || g >= tank::BASE0) {
                        if (k <= 3) steel_near = true;
                        break;
                    }
                }
                dm.base_line_bkt[tb][d] = uint8_t(steel_near ? 3 : std::min(2, bricks));
            }
            for (int st = 0; st < 2; ++st) {
                uint16_t* dist = dm.atk[tb][st];
                std::fill_n(dist, tank::CELLS, uint16_t(500));
                const uint8_t max_pass = st ? tank::STEEL : tank::BRICK;
                for (int d = 0; d < 4; ++d) {
                    int walls = 0;
                    for (int c = bp + tank::DIR_DELTA[d], k = 1;; c += tank::DIR_DELTA[d], ++k) {
                        const uint8_t g = s.grid[c];
                        if (g >= tank::BASE0 || (g == tank::STEEL && !st)) break;
                        if (g == tank::WATER) continue;
                        if (g <= max_pass) {
                            const int val = walls + (k > 2 ? (k - 2) : 0);
                            if (val < dist[c]) dist[c] = uint16_t(val);
                        }
                        if (g != tank::EMPTY) walls += 4;
                    }
                }
                run_spfa(s, dist, st != 0);
            }
        }
        for (int k = 0; k < 3; ++k) {
            uint16_t* dist = dm.sup[k];
            std::fill_n(dist, tank::CELLS, uint16_t(500));
            if (k < s.n_supply && s.supply[k] > 0) {
                dist[s.supply[k]] = 0;
                run_spfa(s, dist, false);
            }
        }
        return dm;
    }
};

// 单视角稀疏特征编码（seat=0 原坐标；seat=1 做精确 180° 旋转，保证 encode_persp(rot180(s), 0) == encode_persp(s, 1)！）
inline int encode_persp_with_dm(const tank::State& s, const DistMaps& dm, int seat, uint16_t* out) {
    int n = 0;
    auto push = [&](int idx) {
        if (n < MAX_PERSP_FEAT) out[n++] = uint16_t(idx);
    };
    const int opp = 1 - seat;
    const int sz = s.P.size;
    auto px = [&](int x) { return seat == 0 ? x : (sz - 1 - x); };
    auto py = [&](int y) { return seat == 0 ? y : (sz - 1 - y); };
    auto pdir = [&](int d) { return seat == 0 ? d : rot180_dir(d); };  // world dir -> persp dir (involution!)

    int8_t occ[tank::CELLS];
    std::memset(occ, -1, sizeof(occ));
    int alive_cnt[2] = {0, 0}, hp_sum[2] = {0, 0};
    for (int i = 0; i < 6; ++i) {
        if (s.tank[i].alive) {
            occ[s.tank[i].pos] = int8_t(i);
            ++alive_cnt[i / 3];
            hp_sum[i / 3] += s.tank[i].hp;
        }
    }

    int next_star = s.P.supply_first;
    if (s.turn >= next_star)
        next_star += ((s.turn - s.P.supply_first) / s.P.supply_period + 1) * s.P.supply_period;
    const bool star_soon = (next_star - s.turn <= 4);
    const uint8_t eff_stars = star_soon ? uint8_t((1u << s.n_supply) - 1u) : s.star_mask;

    // 1) 全局特征最先编码（绝无截断可能！）
    push(OFF_P_GLOBAL + std::min(11, int(s.turn) / 25));                                      // 0..11
    push(OFF_P_GLOBAL + 12 + std::clamp(int(s.base_hp[seat]), 0, 24));                        // 12..36
    push(OFF_P_GLOBAL + 37 + std::clamp(int(s.base_hp[seat]) - int(s.base_hp[opp]), -16, 16) + 16); // 37..69
    push(OFF_P_GLOBAL + 70 + std::clamp(int(s.kills[seat]) - int(s.kills[opp]), -6, 6) + 6);  // 70..82
    push(OFF_P_GLOBAL + 83 + std::clamp(int(s.stars_eaten[seat]) - int(s.stars_eaten[opp]), -4, 4) + 4); // 83..91
    push(OFF_P_GLOBAL + 92 + std::clamp(alive_cnt[seat] - alive_cnt[opp], -3, 3) + 3);        // 92..98
    push(OFF_P_GLOBAL + 99 + std::clamp(hp_sum[seat] - hp_sum[opp], -5, 5) + 5);              // 99..109
    if (s.star_mask) push(OFF_P_GLOBAL + 122);
    if (star_soon) push(OFF_P_GLOBAL + 123);
    const int rem = std::max(0, s.P.max_turns - s.turn);
    if (int(s.base_hp[seat]) - int(s.base_hp[opp]) > rem) push(OFF_P_GLOBAL + 124);
    else if (int(s.base_hp[opp]) - int(s.base_hp[seat]) > rem) push(OFF_P_GLOBAL + 125);

    // 子弹与基地来弹统计
    uint8_t bmask[tank::CELLS] = {};
    int bcnt[2] = {0, 0};
    bool base_hit_arr[2][6] = {};
    for (int b = 0; b < s.n_bullets; ++b) {
        const tank::Bullet& bl = s.bullet[b];
        bmask[bl.pos] |= uint8_t(1u << bl.dir);
        ++bcnt[bl.owner / 3];
        const int bx = px(tank::cell_x(bl.pos));
        const int by = py(tank::cell_y(bl.pos));
        if (bx >= 0 && bx < 15 && by >= 0 && by < 15) {
            push(OFF_P_BULLET + 24 + pdir(bl.dir) * 8 + (by / 4) * 2 + (bx / 8));
        }
        int c = bl.pos;
        for (int k = 1; k <= 12; ++k) {
            c += tank::DIR_DELTA[bl.dir];
            const uint8_t g = s.grid[c];
            if (g == tank::WATER) continue;
            if (g == tank::BASE0 || g == tank::BASE1) {
                const int arr = std::min(5, (k + 1) / 2 - 1);
                base_hit_arr[g - tank::BASE0][arr] = true;
                break;
            }
            if (g != tank::EMPTY) break;
        }
    }
    for (int a = 0; a < 6; ++a) {
        if (base_hit_arr[seat][a]) push(OFF_P_BULLET + a);
        if (base_hit_arr[opp][a]) push(OFF_P_BULLET + 6 + a);
    }
    push(OFF_P_BULLET + 12 + std::min(5, bcnt[seat]));
    push(OFF_P_BULLET + 18 + std::min(5, bcnt[opp]));
    for (int pd = 0; pd < 4; ++pd) {
        const int wd = pdir(pd);
        const int bkt = dm.base_line_bkt[seat][wd];
        if (bkt == 0) push(OFF_P_BULLET + 56 + pd * 2);
        else if (bkt == 1) push(OFF_P_BULLET + 56 + pd * 2 + 1);
    }

    // 2) 己方 3 车详细视角特征 [OFF_P_MYTANK .. +911]
    int min_atk_my = 7;
    int n_siege_my = 0;
    const uint8_t opp_base = uint8_t(tank::BASE0 + opp);
    for (int type = 0; type < 3; ++type) {
        const int k = seat * 3 + type;
        const tank::Tank& t = s.tank[k];
        const int tb = OFF_P_MYTANK + type * 304;
        const int pos = t.alive ? t.pos : s.spawn[k];
        const int st_idx = (t.alive && t.level >= 2 && s.P.level2_steel) ? 1 : 0;
        const uint16_t* atk_m = dm.atk[opp][st_idx];
        const uint16_t* def_m = dm.atk[seat][0];

        const int raw_atk = atk_m[pos];
        const int eta_atk = std::min(15, (type == tank::FAST ? (raw_atk * 5 / 16) : (raw_atk / 2)) +
                                             (t.alive ? 0 : tank::respawn_in(s, k)));
        const int raw_def = def_m[pos];
        const int eta_def = std::min(11, (type == tank::FAST ? (raw_def * 5 / 16) : (raw_def / 2)) +
                                             (t.alive ? 0 : tank::respawn_in(s, k)));
        int best_sup = -1, best_sup_raw = 500;
        if (t.level < s.P.max_level && eff_stars) {
            for (int sp = 0; sp < s.n_supply && sp < 3; ++sp) {
                if (!((eff_stars >> sp) & 1)) continue;
                if (dm.sup[sp][pos] < best_sup_raw) {
                    best_sup_raw = dm.sup[sp][pos];
                    best_sup = sp;
                }
            }
        }
        const int eta_star = (best_sup >= 0)
                                 ? std::min(11, (type == tank::FAST ? (best_sup_raw * 5 / 16) : (best_sup_raw / 2)))
                                 : 11;
        if (eta_atk < min_atk_my) min_atk_my = eta_atk;

        const int spfa_b = tb + 94;
        push(spfa_b + eta_atk);
        push(spfa_b + 16 + eta_def);
        push(spfa_b + 28 + eta_star);

        const int sb = tb + 246;
        if (!t.alive) {
            push(sb + 0);
            push(sb + 10 + std::clamp(tank::respawn_in(s, k), 0, 3));
            continue;
        }

        // 4向最短路梯度（视角方向 pd = 0..3）
        for (int pd = 0; pd < 4; ++pd) {
            const int nb = pos + tank::DIR_DELTA[pdir(pd)];
            if (atk_m[nb] < raw_atk) push(spfa_b + 40 + pd * 3 + 0);
            if (def_m[nb] < raw_def) push(spfa_b + 40 + pd * 3 + 1);
            if (best_sup >= 0 && dm.sup[best_sup][nb] < best_sup_raw) push(spfa_b + 40 + pd * 3 + 2);
        }

        const int wtx = tank::cell_x(pos);
        const int wty = tank::cell_y(pos);
        const int ptx = px(wtx);
        const int pty = py(wty);
        if (ptx >= 0 && ptx < 15 && pty >= 0 && pty < 15) {
            push(tb + (pty / 2) * 8 + (ptx / 2));
            push(tb + 64 + ptx);
            push(tb + 79 + pty);
        }

        // 5x5 自视角局部块（严格按视角旋转 dx/dy，4通道：砖 / 不可通行 / 敌车 / 子弹）
        const int ego_b = tb + 146;
        const int sgn_xy = (seat == 0) ? 1 : -1;
        for (int pdy = -2; pdy <= 2; ++pdy) {
            for (int pdx = -2; pdx <= 2; ++pdx) {
                if (pdx == 0 && pdy == 0) continue;
                const int wx = wtx + pdx * sgn_xy;
                const int wy = wty + pdy * sgn_xy;
                const int cell_idx = (pdy + 2) * 5 + (pdx + 2);
                if (wx < 0 || wx >= 15 || wy < 0 || wy >= 15) {
                    push(ego_b + cell_idx * 4 + 1);
                    continue;
                }
                const int cc = tank::cell_of(wx, wy);
                const uint8_t g = s.grid[cc];
                if (g == tank::BRICK) push(ego_b + cell_idx * 4 + 0);
                else if (g != tank::EMPTY) push(ego_b + cell_idx * 4 + 1);
                if (occ[cc] >= 0 && occ[cc] / 3 != seat) push(ego_b + cell_idx * 4 + 2);
                if (bmask[cc] != 0) push(ego_b + cell_idx * 4 + 3);
            }
        }

        push(sb + std::clamp(int(t.hp), 1, 6));
        push(sb + 7 + std::clamp(int(t.level), 0, 2));
        push(sb + 14 + std::clamp(tank::reload_left(s, k), 0, 3));
        push(sb + 18 + std::clamp(tank::bullets_out(s, k), 0, 2));
        if (tank::can_fire(s, k)) push(sb + 21);
        if (best_sup >= 0 && best_sup_raw <= 2) push(sb + 23);

        bool clear_enemy_base = false;
        for (int pd = 0; pd < 4; ++pd) {
            const int wd = pdir(pd);
            const int rb = tb + 270 + pd * 8;
            const int step_c = pos + tank::DIR_DELTA[wd];
            const uint8_t g1 = s.grid[step_c];
            if (g1 == tank::EMPTY && occ[step_c] < 0) push(rb + 0);
            else if (g1 == tank::BRICK) push(rb + 1);

            int bricks = 0;
            bool got_ebase0 = false, got_ebase1 = false, got_enear = false, got_emid = false;
            bool got_ally = false, got_inc = false;
            int c = pos;
            const uint8_t opp_bbit = uint8_t(1u << (wd ^ 1));
            for (int dist = 1; dist <= 8; ++dist) {
                c += tank::DIR_DELTA[wd];
                const uint8_t g = s.grid[c];
                if (g == tank::WATER) {
                    if (bricks == 0 && dist <= 4 && (bmask[c] & opp_bbit)) got_inc = true;
                    continue;
                }
                if (g == tank::BRICK) { ++bricks; continue; }
                if (g == opp_base) {
                    if (bricks == 0) { got_ebase0 = true; clear_enemy_base = true; }
                    else if (bricks == 1 && dist <= 6) got_ebase1 = true;
                    break;
                }
                if (g != tank::EMPTY) break;
                if (bricks == 0) {
                    if (dist <= 4 && (bmask[c] & opp_bbit)) got_inc = true;
                    const int8_t o = occ[c];
                    if (o >= 0) {
                        if (o / 3 != seat) {
                            if (dist <= 2) got_enear = true;
                            else if (dist <= 6) got_emid = true;
                        } else if (dist <= 4) {
                            got_ally = true;
                        }
                        break;
                    }
                }
            }
            if (got_ebase0) push(rb + 2);
            if (got_ebase1) push(rb + 3);
            if (got_enear) push(rb + 4);
            if (got_emid) push(rb + 5);
            if (got_ally) push(rb + 6);
            if (got_inc) push(rb + 7);
        }
        if (clear_enemy_base) {
            push(sb + 22);
            ++n_siege_my;
        }
    }
    push(OFF_P_GLOBAL + 110 + std::min(7, min_atk_my));
    push(OFF_P_GLOBAL + 118 + std::min(3, n_siege_my));

    // 3) 敌方 3 车精确坐标与攻城态势 [OFF_P_OPPTANK .. +191]
    bool opp_clear_my_base[3] = {false, false, false};
    const int my_bp = s.base_pos[seat];
    for (int etype = 0; etype < 3; ++etype) {
        const int ek = opp * 3 + etype;
        const tank::Tank& et = s.tank[ek];
        const int eb = OFF_P_OPPTANK + etype * 64;
        if (!et.alive) continue;
        push(eb + 54);
        const int epos = et.pos;
        const int wex = tank::cell_x(epos), wey = tank::cell_y(epos);
        const int pex = px(wex), pey = py(wey);
        if (pex >= 0 && pex < 15 && pey >= 0 && pey < 15) {
            push(eb + (pey / 4) * 4 + (pex / 4));
            push(eb + 16 + pex);
            push(eb + 31 + pey);
        }
        const int st_idx = (et.level >= 2 && s.P.level2_steel) ? 1 : 0;
        const int raw_e_atk = dm.atk[seat][st_idx][epos];
        const int eta_e_atk = std::min(7, (etype == tank::FAST ? (raw_e_atk * 5 / 16) : (raw_e_atk / 2)));
        push(eb + 46 + eta_e_atk);
        push(eb + 55 + std::clamp(int(et.hp) - 1, 0, 2));
        push(eb + 58 + std::clamp(int(et.level), 0, 2));
        if (tank::can_fire(s, ek)) push(eb + 61);

        bool clear_my_base = false;
        int bdir = -1;
        if (wex == tank::cell_x(my_bp)) bdir = (epos < my_bp) ? tank::DOWN : tank::UP;
        else if (wey == tank::cell_y(my_bp)) bdir = (epos < my_bp) ? tank::RIGHT : tank::LEFT;
        if (bdir >= 0) {
            clear_my_base = true;
            for (int u = epos + tank::DIR_DELTA[bdir]; u != my_bp; u += tank::DIR_DELTA[bdir]) {
                if (s.grid[u] != tank::EMPTY && s.grid[u] != tank::WATER) { clear_my_base = false; break; }
            }
        }
        opp_clear_my_base[etype] = clear_my_base;
        if (clear_my_base) {
            push(eb + 62);
            if (s.base_hp[seat] <= s.base_hp[opp]) push(eb + 63);
        }
    }

    // 4) 3x3 车对车精细对枪与拦截交互特征 [OFF_P_DUEL .. +107]
    for (int mt = 0; mt < 3; ++mt) {
        const int mk = seat * 3 + mt;
        const tank::Tank& myt = s.tank[mk];
        if (!myt.alive) continue;
        const int mp = myt.pos;
        const int wmx = tank::cell_x(mp), wmy = tank::cell_y(mp);
        const bool m_fire = tank::can_fire(s, mk);
        for (int et = 0; et < 3; ++et) {
            const int ek = opp * 3 + et;
            const tank::Tank& etnk = s.tank[ek];
            if (!etnk.alive) continue;
            const int ep = etnk.pos;
            const int wex = tank::cell_x(ep), wey = tank::cell_y(ep);
            const int md = std::abs(wmx - wex) + std::abs(wmy - wey);
            if (md > 8 && !opp_clear_my_base[et]) continue;
            const int pb = OFF_P_DUEL + (mt * 3 + et) * 12;
            if (md <= 2) push(pb + 0);
            else if (md <= 4) push(pb + 1);
            else if (md <= 6) push(pb + 2);

            bool clear_los = false, brick1_los = false;
            if ((wmx == wex || wmy == wey) && md <= 8) {
                const int d = (wmx == wex) ? ((mp < ep) ? tank::DOWN : tank::UP) : ((mp < ep) ? tank::RIGHT : tank::LEFT);
                const int dd = tank::DIR_DELTA[d];
                int br = 0;
                bool blk = false;
                for (int u = mp + dd; u != ep; u += dd) {
                    const uint8_t g = s.grid[u];
                    if (g == tank::BRICK) { if (++br > 1) { blk = true; break; } }
                    else if (g != tank::EMPTY && g != tank::WATER) { blk = true; break; }
                    else if (occ[u] >= 0) { blk = true; break; }
                }
                if (!blk) {
                    if (br == 0) clear_los = true;
                    else if (br == 1 && md <= 6) brick1_los = true;
                }
            }
            if (clear_los) {
                push(pb + 3);
                if (m_fire) push(pb + 5);
                if (tank::can_fire(s, ek)) push(pb + 6);
            } else if (brick1_los) {
                push(pb + 4);
            }
            if (clear_los || md <= 3) {
                if (myt.hp > etnk.hp) push(pb + 7);
                else if (etnk.hp > myt.hp) push(pb + 8);
            }
            if (et == tank::FAST && md <= 4) push(pb + 9);
            if (opp_clear_my_base[et]) {
                if (md <= 4) push(pb + 10);
                else if (md <= 7) push(pb + 11);
            }
        }
    }
    return n;
}

// 根部攻城拦截精确 0-1-2 BFS：每回合根部仅算 1 次（<4 us），为贴近基地的攻城车计算绕开障碍/基地的精确拦截射程图
struct RootSiegeBfs {
    int16_t target_pos[6] = {tank::NO_CELL, tank::NO_CELL, tank::NO_CELL,
                             tank::NO_CELL, tank::NO_CELL, tank::NO_CELL};
    uint8_t dist[6][tank::CELLS];

    void build(const tank::State& s, const DistMaps& dm) {
        for (int e = 0; e < 6; ++e) {
            target_pos[e] = tank::NO_CELL;
            if (!s.tank[e].alive) continue;
            const int eside = e / 3;
            const int etype = e % 3;
            const int st_idx = (s.tank[e].level >= 2 && s.P.level2_steel) ? 1 : 0;
            const float ae = (etype == tank::FAST) ? (dm.atk[1 - eside][st_idx][s.tank[e].pos] * 0.3125f)
                                                   : (dm.atk[1 - eside][st_idx][s.tank[e].pos] * 0.5f);
            if (ae > 3.5f) continue;
            const int ep = s.tank[e].pos;
            target_pos[e] = int16_t(ep);
            uint8_t* d = dist[e];
            std::memset(d, 255, tank::CELLS);
            int q[512];
            int head = 0, tail = 0;
            d[ep] = 0;
            q[tail++ & 511] = ep;
            for (int dir = 0; dir < 4; ++dir) {
                const int dd = tank::DIR_DELTA[dir];
                int bricks = 0;
                for (int u = ep + dd, step = 1; step <= 8; u += dd, ++step) {
                    const uint8_t g = s.grid[u];
                    if (g == tank::OUTSIDE || g == tank::STEEL || g == tank::BASE0 || g == tank::BASE1) break;
                    if (g == tank::BRICK) {
                        if (++bricks > 1) break;
                        continue;
                    }
                    if (g == tank::EMPTY) {
                        const uint8_t nd = uint8_t(bricks == 0 ? 0 : 2);
                        if (nd < d[u]) {
                            d[u] = nd;
                            q[tail++ & 511] = u;
                        }
                    }
                }
            }
            while (head != tail) {
                const int u = q[head++ & 511];
                const int du = d[u];
                if (du >= 24) continue;
                for (int dir = 0; dir < 4; ++dir) {
                    const int v = u + tank::DIR_DELTA[dir];
                    const uint8_t g = s.grid[v];
                    if (g != tank::EMPTY && g != tank::BRICK) continue;
                    const int w = (g == tank::EMPTY) ? 1 : 3;
                    if (du + w < int(d[v])) {
                        d[v] = uint8_t(du + w);
                        q[tail++ & 511] = v;
                    }
                }
            }
        }
    }
};

// 轻量规则局势分（0 号座位视角，单位=基地血；100% 精确 180° 对称，耗时 < 0.7 us，零官方代码）
inline float fast_tac_eval(const tank::State& s, const DistMaps& dm, const RootSiegeBfs* siege = nullptr) {
    if (s.done) return s.winner < 0 ? 0.0f : (s.winner == 0 ? 100.0f : -100.0f);
    const int rem = std::max(0, s.P.max_turns - s.turn);
    const bool tied_hp = (s.base_hp[0] == s.base_hp[1]);
    const float kill_w = (rem <= 20 && tied_hp) ? 0.25f : 0.04f;
    float score = float(s.base_hp[0] - s.base_hp[1]) + kill_w * float(s.kills[0] - s.kills[1]);
    if (rem <= 20 && tied_hp && s.kills[0] == s.kills[1])
        score += 0.02f * float(s.stars_eaten[0] - s.stars_eaten[1]);
    if (s.P.base_regen == 0 && s.P.base_hit_cap > 0) {
        const int max_swing = rem * s.P.base_hit_cap;
        const int diff = int(s.base_hp[0]) - int(s.base_hp[1]);
        if (diff > max_swing) score += 25.0f;
        else if (-diff > max_swing) score -= 25.0f;
    }

    int8_t occ[tank::CELLS];
    std::memset(occ, -1, sizeof(occ));
    bool ready[6] = {}, close[6] = {}, ally_blk[6] = {};
    float atk_a[6] = {20.f, 20.f, 20.f, 20.f, 20.f, 20.f};
    float t_rate[6] = {};
    for (int i = 0; i < 6; ++i)
        if (s.tank[i].alive) occ[s.tank[i].pos] = int8_t(i);

    int next_star = s.P.supply_first;
    if (s.turn >= next_star)
        next_star += ((s.turn - s.P.supply_first) / s.P.supply_period + 1) * s.P.supply_period;
    const bool star_soon = (next_star - s.turn <= 6);
    const uint8_t eff_stars = star_soon ? uint8_t((1u << s.n_supply) - 1u) : s.star_mask;

    bool side_has_close[2] = {false, false};
    for (int i = 0; i < 6; ++i) {
        const tank::Tank& t = s.tank[i];
        const int side = i / 3;
        const int type = i % 3;
        if (!t.alive) {
            score -= ((side == 0) ? 1.0f : -1.0f) * float(tank::respawn_in(s, i)) * 0.20f;
            continue;
        }
        const int p = t.pos;
        ready[i] = tank::can_fire(s, i);
        const int st_idx = (t.level >= 2 && s.P.level2_steel) ? 1 : 0;
        const uint16_t raw_a = dm.atk[1 - side][st_idx][p];
        float a = std::min(20.0f, (type == tank::FAST ? (raw_a * 0.3125f) : (raw_a * 0.5f)));

        bool ally_blocked = false;
        const int tgt = s.base_pos[1 - side];
        int bdir = -1;
        if (tank::cell_x(p) == tank::cell_x(tgt)) bdir = (p < tgt) ? tank::DOWN : tank::UP;
        else if (tank::cell_y(p) == tank::cell_y(tgt)) bdir = (p < tgt) ? tank::RIGHT : tank::LEFT;
        if (bdir >= 0) {
            const int bd = tank::DIR_DELTA[bdir];
            int wall_cnt = 0;
            bool steel_hit = false;
            bool ally_hit = false;
            for (int u = p + bd; u != tgt; u += bd) {
                const uint8_t g = s.grid[u];
                if (g == tank::STEEL || (g != tank::EMPTY && g != tank::WATER && g != tank::BRICK)) {
                    steel_hit = true;
                    break;
                }
                if (g == tank::BRICK) ++wall_cnt;
                if (occ[u] >= 0 && occ[u] / 3 == side) ally_hit = true;
            }
            if (!steel_hit && wall_cnt == 0) {
                a = 0.0f;
                ally_blocked = ally_hit;
            } else if (a < 0.6f) {
                ally_blocked = true;
            }
        }
        atk_a[i] = a;
        ally_blk[i] = ally_blocked;
        close[i] = (a < 0.6f) && !ally_blocked;
        if (close[i]) side_has_close[side] = true;
        t_rate[i] = (type == tank::FIRE || t.level > 0) ? 1.0f : 0.58f;
    }

    int primary_atk[2] = {-1, -1};
    for (int side = 0; side < 2; ++side) {
        const float sgn = (side == 0) ? 1.0f : -1.0f;
        int ord[3] = {side * 3, side * 3 + 1, side * 3 + 2};
        auto key_of = [&](int id) -> float { return s.tank[id].alive ? (atk_a[id] + (ally_blk[id] ? 0.5f : 0.0f)) : 99.0f; };
        if (key_of(ord[1]) < key_of(ord[0])) std::swap(ord[0], ord[1]);
        if (key_of(ord[2]) < key_of(ord[1])) std::swap(ord[1], ord[2]);
        if (key_of(ord[1]) < key_of(ord[0])) std::swap(ord[0], ord[1]);
        if (s.tank[ord[0]].alive) primary_atk[side] = ord[0];

        // 仅在己方基地已被直射且血量落后/打平时适度释放第 2/3 车回防，保持对 Astra/SolUF 的满攻势！
        const bool need_def_release = side_has_close[side] && side_has_close[1 - side] && (s.base_hp[side] <= s.base_hp[1 - side]);
        for (int rk = 0; rk < 3; ++rk) {
            const int i = ord[rk];
            const tank::Tank& t = s.tank[i];
            if (!t.alive) continue;
            const int p = t.pos;
            const int type = i % 3;
            const float a = atk_a[i];
            const float rate = t_rate[i];
            float atk_w = 1.0f;
            if (need_def_release) {
                if (rk == 1) atk_w = 0.65f;
                else if (rk == 2) atk_w = 0.30f;
            }

            float v = 1.15f + 0.55f * float(t.hp - 1) + 0.65f * float(t.level);
            if (ally_blk[i]) v -= 0.22f;
            v += atk_w * (2.2f - 0.18f * a + rate * std::max(0.0f, 3.0f - a) * 0.24f);
            if (close[i]) v += atk_w * ((ready[i] ? 0.52f : 0.08f) + 0.35f * rate);
            if (ready[i]) v += 0.06f;

            // 未满级靠近星星奖励（0级车首轮抢星强化，防止对 SolUF/Astra 丢双星）
            if (t.level < s.P.max_level && eff_stars && a >= 1.5f) {
                int best_s = 500;
                for (int sp = 0; sp < s.n_supply && sp < 3; ++sp)
                    if (((eff_stars >> sp) & 1) && dm.sup[sp][p] < best_s) best_s = dm.sup[sp][p];
                const float sd = (type == tank::FAST ? best_s * 0.3125f : best_s * 0.5f);
                if (sd < 6.0f) v += (6.0f - sd) * (t.level == 0 ? 0.19f : 0.08f);
            }
            for (int j = 0; j < 6; ++j) {
                if (!s.tank[j].alive && s.spawn[j] == p) {
                    const float ri = float(tank::respawn_in(s, j));
                    v -= (j / 3 != side ? 0.45f : 0.22f) / ri;
                }
            }
            score += v * sgn;
        }
    }

    // 攻城拦截梯度：仅当敌车已贴家直射（close[e]）时激活精确绕障拦截，不干扰正常强攻节奏
    for (int side = 0; side < 2; ++side) {
        const float sgn = (side == 0) ? 1.0f : -1.0f;
        const int hp_diff = int(s.base_hp[side]) - int(s.base_hp[1 - side]);
        for (int e = (1 - side) * 3; e < (1 - side) * 3 + 3; ++e) {
            if (!s.tank[e].alive || !close[e]) continue;
            float urg = 0.70f;
            if (hp_diff < 0 || !side_has_close[side]) urg = 1.65f;
            else if (hp_diff == 0) urg = 1.15f;

            const int ep = s.tank[e].pos;
            const int ex = tank::cell_x(ep), ey = tank::cell_y(ep);
            const bool have_bfs = (siege != nullptr && siege->target_pos[e] != tank::NO_CELL &&
                                   (std::abs(tank::cell_x(siege->target_pos[e]) - ex) +
                                    std::abs(tank::cell_y(siege->target_pos[e]) - ey)) <= 1);
            float best_d = 18.0f;
            for (int i = side * 3; i < side * 3 + 3; ++i) {
                if (!s.tank[i].alive) continue;
                const float role_pen = (i == primary_atk[side] && close[i]) ? 2.5f : 0.0f;
                const int ip = s.tank[i].pos;
                float d_raw = (have_bfs && siege->dist[e][ip] < 200)
                                  ? float(siege->dist[e][ip])
                                  : float(std::abs(tank::cell_x(ip) - ex) + std::abs(tank::cell_y(ip) - ey));
                const float eff_d = ((i % 3 == tank::FAST) ? d_raw * 0.65f : d_raw) + role_pen;
                if (eff_d < best_d) best_d = eff_d;
            }
            score -= sgn * urg * 0.32f;
            if (best_d < 14.0f) score += sgn * urg * (14.0f - best_d) * 0.048f;
        }
    }

    // 直线清线对峙威胁
    for (int i = 0; i < 3; ++i) {
        if (!s.tank[i].alive) continue;
        for (int j = 3; j < 6; ++j) {
            if (!s.tank[j].alive) continue;
            const int p = s.tank[i].pos, q = s.tank[j].pos;
            int dir = -1;
            if (tank::cell_x(p) == tank::cell_x(q)) dir = (p < q) ? tank::DOWN : tank::UP;
            else if (tank::cell_y(p) == tank::cell_y(q)) dir = (p < q) ? tank::RIGHT : tank::LEFT;
            if (dir < 0) continue;
            const int d = std::abs(tank::cell_x(p) - tank::cell_x(q)) + std::abs(tank::cell_y(p) - tank::cell_y(q));
            if (d > 4) continue;
            bool clear = true;
            for (int u = p + tank::DIR_DELTA[dir]; u != q; u += tank::DIR_DELTA[dir]) {
                if ((s.grid[u] != tank::EMPTY && s.grid[u] != tank::WATER) || occ[u] >= 0) { clear = false; break; }
            }
            if (!clear) continue;
            const float f = (d <= 2) ? 1.0f : 0.35f;
            if (ready[i]) score += f * ((ready[j] ? 0.08f : 0.32f) + (close[j] ? 0.45f : 0.0f));
            if (ready[j]) score -= f * ((ready[i] ? 0.08f : 0.32f) + (close[i] ? 0.45f : 0.0f));
        }
    }

    // 在飞子弹（基地按到达回合限伤 1 去重）
    float base_best[2][12] = {}, base_extra[2][12] = {};
    for (int k = 0; k < s.n_bullets; ++k) {
        const auto& b = s.bullet[k];
        const int owner_seat = b.owner / 3;
        const int delta = tank::DIR_DELTA[b.dir];
        for (int p = b.pos + delta, d = 1; d <= 16; p += delta, ++d) {
            const uint8_t g = s.grid[p];
            if (g == tank::WATER) continue;
            if (g != tank::EMPTY) {
                if (g == tank::BASE0 || g == tank::BASE1) {
                    const int ts = g - tank::BASE0;
                    const float bv = (d <= 2) ? 0.78f : 0.45f;
                    if (ts == owner_seat) {
                        score += (ts == 0 ? -bv : bv);
                    } else {
                        const int arr = std::min(11, (d + 1) / 2);
                        if (bv > base_best[ts][arr]) {
                            base_extra[ts][arr] += base_best[ts][arr] * 0.20f;
                            base_best[ts][arr] = bv;
                        } else {
                            base_extra[ts][arr] += bv * 0.20f;
                        }
                    }
                }
                break;
            }
            const int8_t j = occ[p];
            if (j >= 0) {
                const float danger = (ready[j] ? 0.19f : 0.43f) + (close[j] ? 0.34f : 0.0f);
                score -= (j < 3 ? 1.0f : -1.0f) * danger * (d <= 2 ? 1.0f : 0.23f);
                break;
            }
        }
    }
    for (int arr = 0; arr < 12; ++arr) {
        score += (base_best[1][arr] + base_extra[1][arr]);
        score -= (base_best[0][arr] + base_extra[0][arr]);
    }
    return score;
}

// 视角对称（Siamese）NNUE：数学保证 v(rot180(s)) == -v(s)（零偏差）且双方 3 车共享全部 W1/W2/Wpol 权重！
struct NnueNet {
    static constexpr int N_POL_PAD = 80;  // 75 -> 80 (10 x AVX2 float8)
    alignas(32) int8_t W1[N_PERSP * H_P] = {};
    int8_t W2_self[H_P * H2] = {};
    int8_t W2_opp[H_P * H2] = {};
    int8_t Wpol[H2 * N_POL_SEAT] = {};
    alignas(32) float W2f_self[H_P * H2] = {};
    alignas(32) float W2f_opp[H_P * H2] = {};
    alignas(32) float Wpolf[H2 * N_POL_PAD] = {};
    alignas(32) float b1[H_P] = {};
    alignas(32) float b2[H2] = {};
    alignas(32) float wval[H2] = {};
    alignas(32) float bpol[N_POL_PAD] = {};
    float s1 = 1.0f;
    float s2 = 1.0f;
    float spol = 1.0f;
    bool loaded = false;
    bool use_avx2 = false;

    static void decode_b85(const char* src, uint8_t* dst, size_t nbytes) {
        static int8_t lut[128];
        static bool init = false;
        if (!init) {
            std::memset(lut, -1, sizeof(lut));
            static constexpr char ALPH[86] =
                "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>.@^_`{|}~";
            for (int i = 0; i < 85; ++i) lut[uint8_t(ALPH[i])] = int8_t(i);
            init = true;
        }
        size_t out = 0;
        uint32_t acc = 0;
        int cnt = 0;
        for (const char* p = src; *p && out < nbytes; ++p) {
            const uint8_t ch = uint8_t(*p);
            if (ch >= 128 || lut[ch] < 0) continue;
            acc = acc * 85u + uint32_t(lut[ch]);
            if (++cnt == 5) {
                for (int k = 3; k >= 0 && out < nbytes; --k)
                    dst[out++] = uint8_t((acc >> (k * 8)) & 0xFFu);
                acc = 0;
                cnt = 0;
            }
        }
        if (cnt > 1 && out < nbytes) {
            for (int k = cnt; k < 5; ++k) acc = acc * 85u + 84u;
            for (int k = 3; k >= 4 - (cnt - 1) && out < nbytes; --k)
                dst[out++] = uint8_t((acc >> (k * 8)) & 0xFFu);
        }
    }

    void load_from_blob(const uint8_t* blob) {
        size_t off = 0;
        auto rd = [&](void* dst, size_t bytes) {
            std::memcpy(dst, blob + off, bytes);
            off += bytes;
        };
        rd(&s1, sizeof(float));
        rd(&s2, sizeof(float));
        rd(&spol, sizeof(float));
        rd(b1, sizeof(b1));
        rd(b2, sizeof(b2));
        rd(wval, sizeof(wval));
        std::memset(bpol, 0, sizeof(bpol));
        rd(bpol, N_POL_SEAT * sizeof(float));
        rd(W1, sizeof(W1));
        rd(W2_self, sizeof(W2_self));
        rd(W2_opp, sizeof(W2_opp));
        rd(Wpol, sizeof(Wpol));
        // 预解包 float32 权重（仅 72 KB，全驻 L2 缓存，消除热循环 int8->float 转换）
        for (int i = 0; i < H_P * H2; ++i) {
            W2f_self[i] = float(W2_self[i]) * s2;
            W2f_opp[i] = float(W2_opp[i]) * s2;
        }
        std::memset(Wpolf, 0, sizeof(Wpolf));
        for (int i = 0; i < H2; ++i) {
            for (int o = 0; o < N_POL_SEAT; ++o)
                Wpolf[i * N_POL_PAD + o] = float(Wpol[i * N_POL_SEAT + o]) * spol;
        }
#if V3_HAS_AVX2_DISPATCH
        use_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
#else
        use_avx2 = false;
#endif
        loaded = true;
    }

#if V3_HAS_AVX2_DISPATCH
    __attribute__((target("avx2,fma")))
    float forward_avx2(const uint16_t* f0, int n0, const uint16_t* f1, int n1,
                       float out_pol[6][25], bool need_pol) const {
        // L1: H_P=96 = 6 x 16 int16 (单视角 active<=220, |w|<=127, 220*127=27940 < 32767 无溢出)
        __m256i a0_0 = _mm256_setzero_si256(), a0_1 = _mm256_setzero_si256(), a0_2 = _mm256_setzero_si256();
        __m256i a0_3 = _mm256_setzero_si256(), a0_4 = _mm256_setzero_si256(), a0_5 = _mm256_setzero_si256();
        for (int i = 0; i < n0; ++i) {
            const int8_t* w = W1 + size_t(f0[i]) * H_P;
            a0_0 = _mm256_add_epi16(a0_0, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 0))));
            a0_1 = _mm256_add_epi16(a0_1, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16))));
            a0_2 = _mm256_add_epi16(a0_2, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 32))));
            a0_3 = _mm256_add_epi16(a0_3, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 48))));
            a0_4 = _mm256_add_epi16(a0_4, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 64))));
            a0_5 = _mm256_add_epi16(a0_5, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 80))));
        }
        __m256i a1_0v = _mm256_setzero_si256(), a1_1v = _mm256_setzero_si256(), a1_2v = _mm256_setzero_si256();
        __m256i a1_3v = _mm256_setzero_si256(), a1_4v = _mm256_setzero_si256(), a1_5v = _mm256_setzero_si256();
        for (int i = 0; i < n1; ++i) {
            const int8_t* w = W1 + size_t(f1[i]) * H_P;
            a1_0v = _mm256_add_epi16(a1_0v, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 0))));
            a1_1v = _mm256_add_epi16(a1_1v, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16))));
            a1_2v = _mm256_add_epi16(a1_2v, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 32))));
            a1_3v = _mm256_add_epi16(a1_3v, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 48))));
            a1_4v = _mm256_add_epi16(a1_4v, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 64))));
            a1_5v = _mm256_add_epi16(a1_5v, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 80))));
        }

        alignas(32) float a1_0[H_P], a1_1[H_P];
        const __m256 vs1 = _mm256_set1_ps(s1);
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vfour = _mm256_set1_ps(4.0f);
#define V3_UNPACK_ACT(vreg, off, dst) do { \
            __m128i lo_ = _mm256_castsi256_si128(vreg); \
            __m128i hi_ = _mm256_extracti128_si256(vreg, 1); \
            __m256 flo_ = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo_)), vs1, _mm256_load_ps(b1 + (off))); \
            __m256 fhi_ = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi_)), vs1, _mm256_load_ps(b1 + (off) + 8)); \
            _mm256_store_ps((dst) + (off), _mm256_min_ps(vfour, _mm256_max_ps(vzero, flo_))); \
            _mm256_store_ps((dst) + (off) + 8, _mm256_min_ps(vfour, _mm256_max_ps(vzero, fhi_))); \
        } while (0)
        V3_UNPACK_ACT(a0_0, 0, a1_0); V3_UNPACK_ACT(a0_1, 16, a1_0); V3_UNPACK_ACT(a0_2, 32, a1_0);
        V3_UNPACK_ACT(a0_3, 48, a1_0); V3_UNPACK_ACT(a0_4, 64, a1_0); V3_UNPACK_ACT(a0_5, 80, a1_0);
        V3_UNPACK_ACT(a1_0v, 0, a1_1); V3_UNPACK_ACT(a1_1v, 16, a1_1); V3_UNPACK_ACT(a1_2v, 32, a1_1);
        V3_UNPACK_ACT(a1_3v, 48, a1_1); V3_UNPACK_ACT(a1_4v, 64, a1_1); V3_UNPACK_ACT(a1_5v, 80, a1_1);
#undef V3_UNPACK_ACT

        // L2: H2=96 = 12 x float8
        static constexpr int H2_V = H2 / 8;
        __m256 z0[H2_V], z1[H2_V];
        for (int k = 0; k < H2_V; ++k) {
            z0[k] = _mm256_load_ps(b2 + k * 8);
            z1[k] = z0[k];
        }
        for (int i = 0; i < H_P; ++i) {
            const float x0 = a1_0[i], x1 = a1_1[i];
            if (x0 == 0.0f && x1 == 0.0f) continue;
            const float* ws = W2f_self + size_t(i) * H2;
            const float* wo = W2f_opp + size_t(i) * H2;
            if (x0 != 0.0f && x1 != 0.0f) {
                const __m256 vx0 = _mm256_set1_ps(x0), vx1 = _mm256_set1_ps(x1);
                for (int k = 0; k < H2_V; ++k) {
                    const __m256 sw = _mm256_load_ps(ws + k * 8);
                    const __m256 ow = _mm256_load_ps(wo + k * 8);
                    z0[k] = _mm256_fmadd_ps(vx0, sw, _mm256_fmadd_ps(vx1, ow, z0[k]));
                    z1[k] = _mm256_fmadd_ps(vx1, sw, _mm256_fmadd_ps(vx0, ow, z1[k]));
                }
            } else if (x0 != 0.0f) {
                const __m256 vx0 = _mm256_set1_ps(x0);
                for (int k = 0; k < H2_V; ++k) {
                    z0[k] = _mm256_fmadd_ps(vx0, _mm256_load_ps(ws + k * 8), z0[k]);
                    z1[k] = _mm256_fmadd_ps(vx0, _mm256_load_ps(wo + k * 8), z1[k]);
                }
            } else {
                const __m256 vx1 = _mm256_set1_ps(x1);
                for (int k = 0; k < H2_V; ++k) {
                    z0[k] = _mm256_fmadd_ps(vx1, _mm256_load_ps(wo + k * 8), z0[k]);
                    z1[k] = _mm256_fmadd_ps(vx1, _mm256_load_ps(ws + k * 8), z1[k]);
                }
            }
        }

        alignas(32) float a2_0[H2], a2_1[H2];
        __m256 vsum = _mm256_setzero_ps();
        for (int k = 0; k < H2_V; ++k) {
            const __m256 u0 = _mm256_min_ps(vfour, _mm256_max_ps(vzero, z0[k]));
            const __m256 u1 = _mm256_min_ps(vfour, _mm256_max_ps(vzero, z1[k]));
            _mm256_store_ps(a2_0 + k * 8, u0);
            _mm256_store_ps(a2_1 + k * 8, u1);
            vsum = _mm256_fmadd_ps(_mm256_sub_ps(u0, u1), _mm256_load_ps(wval + k * 8), vsum);
        }
        alignas(32) float vbuf[8];
        _mm256_store_ps(vbuf, vsum);
        const float v = (vbuf[0] + vbuf[1]) + (vbuf[2] + vbuf[3]) + (vbuf[4] + vbuf[5]) + (vbuf[6] + vbuf[7]);

        if (need_pol && out_pol != nullptr) {
            __m256 p0[10], p1[10];
            for (int k = 0; k < 10; ++k) {
                p0[k] = _mm256_load_ps(bpol + k * 8);
                p1[k] = p0[k];
            }
            for (int i = 0; i < H2; ++i) {
                const float x0 = a2_0[i], x1 = a2_1[i];
                if (x0 == 0.0f && x1 == 0.0f) continue;
                const float* w = Wpolf + size_t(i) * N_POL_PAD;
                if (x0 != 0.0f && x1 != 0.0f) {
                    const __m256 vx0 = _mm256_set1_ps(x0), vx1 = _mm256_set1_ps(x1);
                    for (int k = 0; k < 10; ++k) {
                        const __m256 wv = _mm256_load_ps(w + k * 8);
                        p0[k] = _mm256_fmadd_ps(vx0, wv, p0[k]);
                        p1[k] = _mm256_fmadd_ps(vx1, wv, p1[k]);
                    }
                } else if (x0 != 0.0f) {
                    const __m256 vx0 = _mm256_set1_ps(x0);
                    for (int k = 0; k < 10; ++k) p0[k] = _mm256_fmadd_ps(vx0, _mm256_load_ps(w + k * 8), p0[k]);
                } else {
                    const __m256 vx1 = _mm256_set1_ps(x1);
                    for (int k = 0; k < 10; ++k) p1[k] = _mm256_fmadd_ps(vx1, _mm256_load_ps(w + k * 8), p1[k]);
                }
            }
            alignas(32) float o0[N_POL_PAD], o1[N_POL_PAD];
            for (int k = 0; k < 10; ++k) {
                _mm256_store_ps(o0 + k * 8, p0[k]);
                _mm256_store_ps(o1 + k * 8, p1[k]);
            }
            for (int t = 0; t < 3; ++t) {
                for (int c = 0; c < 25; ++c) {
                    out_pol[t][c] = o0[t * 25 + c];
                    out_pol[3 + t][rot180_cmd(tank::Cmd(c))] = o1[t * 25 + c];
                }
            }
        }
        return std::tanh(v);
    }
#endif

    float forward_dm(const tank::State& s, const DistMaps& dm, float out_pol[6][25], bool need_pol) const {
        uint16_t f0[MAX_PERSP_FEAT], f1[MAX_PERSP_FEAT];
        const int n0 = encode_persp_with_dm(s, dm, 0, f0);
        const int n1 = encode_persp_with_dm(s, dm, 1, f1);
#if V3_HAS_AVX2_DISPATCH
        if (use_avx2 && n0 <= 250 && n1 <= 250) {
            return forward_avx2(f0, n0, f1, n1, out_pol, need_pol);
        }
#endif

        int32_t acc0[H_P] = {}, acc1[H_P] = {};
        for (int i = 0; i < n0; ++i) {
            const int8_t* w = W1 + size_t(f0[i]) * H_P;
            for (int h = 0; h < H_P; ++h) acc0[h] += w[h];
        }
        for (int i = 0; i < n1; ++i) {
            const int8_t* w = W1 + size_t(f1[i]) * H_P;
            for (int h = 0; h < H_P; ++h) acc1[h] += w[h];
        }

        float a1_0[H_P], a1_1[H_P];
        for (int h = 0; h < H_P; ++h) {
            const float z0 = float(acc0[h]) * s1 + b1[h];
            const float z1 = float(acc1[h]) * s1 + b1[h];
            a1_0[h] = z0 > 0.0f ? (z0 < 4.0f ? z0 : 4.0f) : 0.0f;
            a1_1[h] = z1 > 0.0f ? (z1 < 4.0f ? z1 : 4.0f) : 0.0f;
        }

        float z2_0[H2], z2_1[H2];
        for (int j = 0; j < H2; ++j) { z2_0[j] = b2[j]; z2_1[j] = b2[j]; }
        for (int i = 0; i < H_P; ++i) {
            const float x0 = a1_0[i];
            const float x1 = a1_1[i];
            const float* ws = W2f_self + size_t(i) * H2;
            const float* wo = W2f_opp + size_t(i) * H2;
            if (x0 != 0.0f && x1 != 0.0f) {
                for (int j = 0; j < H2; ++j) {
                    z2_0[j] += x0 * ws[j] + x1 * wo[j];
                    z2_1[j] += x1 * ws[j] + x0 * wo[j];
                }
            } else if (x0 != 0.0f) {
                for (int j = 0; j < H2; ++j) {
                    z2_0[j] += x0 * ws[j];
                    z2_1[j] += x0 * wo[j];
                }
            } else if (x1 != 0.0f) {
                for (int j = 0; j < H2; ++j) {
                    z2_0[j] += x1 * wo[j];
                    z2_1[j] += x1 * ws[j];
                }
            }
        }

        float a2_0[H2], a2_1[H2];
        float v = 0.0f;
        for (int j = 0; j < H2; ++j) {
            const float u0 = z2_0[j] > 0.0f ? (z2_0[j] < 4.0f ? z2_0[j] : 4.0f) : 0.0f;
            const float u1 = z2_1[j] > 0.0f ? (z2_1[j] < 4.0f ? z2_1[j] : 4.0f) : 0.0f;
            a2_0[j] = u0;
            a2_1[j] = u1;
            v += (u0 - u1) * wval[j];
        }

        if (need_pol && out_pol != nullptr) {
            float p0[N_POL_SEAT], p1[N_POL_SEAT];
            std::memcpy(p0, bpol, sizeof(p0));
            std::memcpy(p1, bpol, sizeof(p1));
            for (int i = 0; i < H2; ++i) {
                const float x0 = a2_0[i];
                const float x1 = a2_1[i];
                if (x0 == 0.0f && x1 == 0.0f) continue;
                const float* w = Wpolf + size_t(i) * N_POL_PAD;
                for (int o = 0; o < N_POL_SEAT; ++o) {
                    p0[o] += x0 * w[o];
                    p1[o] += x1 * w[o];
                }
            }
            for (int t = 0; t < 3; ++t) {
                for (int c = 0; c < 25; ++c) {
                    out_pol[t][c] = p0[t * 25 + c];
                    out_pol[3 + t][rot180_cmd(tank::Cmd(c))] = p1[t * 25 + c];
                }
            }
        }
        return std::tanh(v);
    }

    float forward(const tank::State& s, DistCache& dc, float out_pol[6][25], bool need_pol) const {
        return forward_dm(s, dc.get(s), out_pol, need_pol);
    }
};

}  // namespace v3
