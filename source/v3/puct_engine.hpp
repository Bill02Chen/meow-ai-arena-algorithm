// puct_engine.hpp —— V4 去中心化 PUCT MCTS 搜索引擎。
// 搜索选招、模拟、根选择与友伤过滤中有若干短片段沿用官方 tank/tournament/sparring.cpp（MIT）；
// 其余搜索、NNUE 先验与预算逻辑为本稿实现。
//
// 设计要点：
//   - 6 辆车各自维护独立 PUCT 搜索树，每次模拟同步选招并用官方 tank::step 精确前推（最大深度 16）；
//   - 惰性扩展：首次访问某动作仅走 1 次 value-only NNUE 前向（~1.8 us），二次访问才分配子节点并用
//     value+policy NNUE 前向初始化全部 6 车先验；
//   - 根节点 1 步前推先验精修（~0.4 ms）：按 NNUE 基准动作逐车替换合法命令，用 NNUE Value 修正先验；
//   - 出手安全检查：终局 1 步必杀检查 + 友军误伤/自伤基地反事实过滤（不改写官方引擎）；
//   - 严格 CPU 预算守卫：常规回合留 7 ms 余量（~42 ms 截止），首回合最多使用 800 ms，0 超预算。
#pragma once

#include "nnue_features.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace v3 {

struct PuctParams {
    int max_depth = 12;          // 最大搜索深度
    int min_depth = 2;           // 非终局模拟最小推进深度
    int fixed_sims = 0;          // >0 时按固定模拟数停（自对弈/离线对照用）；0=按 CPU 预算停
    double turn_margin_ms = 6.2; // 常规回合保留 CPU 余量（ms，安全截止 ~43.8ms，p99 < 44.5ms）
    double first_cap_ms = 1150.0; // 首回合搜索耗时上限（ms，预算 2000ms）
    float c_puct = 0.75f;        // PUCT 探索系数
    float fpu_root = 0.05f;      // 根节点未试动作 FPU 惩罚
    float fpu_inner = 0.15f;     // 内部节点未试动作 FPU 惩罚
    float pol_temp = 0.75f;      // 策略先验 softmax 温度
    float root_beta = 3.0f;      // 根节点 1 步前推价值修正系数
    float root_uni = 0.02f;      // 根节点均匀探索混合比例
    float nn_val_w = 0.45f;      // 非终局叶估值中 NNUE 价值占比（其余为精确规则 fast_tac_eval 压缩值）
    float tac_scale = 6.5f;      // fast_tac_eval 压缩尺度 tanh(score / tac_scale)
    int path_avg = 1;            // 1 = 0.25*路径均值 + 0.75*叶值
};

struct PuctNode {
    int32_t visits = 0;
    float total = 0.0f;
    uint8_t n_acts = 0;
    tank::Cmd act[25] = {};
    float prior[25] = {};
    int32_t n[25] = {};
    float sum[25] = {};
};

struct PuctEngine {
    static constexpr int POOL_CAP = 120000;
    static constexpr int TT_BITS = 17;
    static constexpr int TT_SIZE = 1 << TT_BITS;  // 131072 槽精确局部状态转置表（无全图 wall_hash 碎片化）
    std::vector<PuctNode> pool;
    std::vector<uint64_t> tt_key;
    std::vector<int32_t> tt_val;
    int pool_used = 0;
    DistCache dc;
    RootSiegeBfs root_siege;
    int last_sims = 0;
    float last_root_q0 = 0.0f;
    double last_avg_depth = 0.0;
    int last_max_depth = 0;
    int last_root_nodes[6] = {-1, -1, -1, -1, -1, -1};

    void init() {
        if (int(pool.size()) != POOL_CAP) pool.resize(POOL_CAP);
        if (int(tt_key.size()) != TT_SIZE) {
            tt_key.assign(TT_SIZE, 0);
            tt_val.assign(TT_SIZE, -1);
        }
        pool_used = 0;
        dc.reset();
    }

    static inline uint64_t local_state_key(const tank::State& st, int tid, int depth) {
        const tank::Tank& t = st.tank[tid];
        const int p = t.pos;
        // 精确 12-bit 局部地形可通行掩码（100% 决定 legal_commands(st, tid)，且不被远处破砖打碎转置表！）
        uint32_t lmask = 0;
        for (int d = 0; d < 4; ++d) {
            if (st.grid[p + tank::DIR_DELTA[d]] == tank::EMPTY) lmask |= (1u << d);
        }
        if (tid % 3 == tank::FAST) {
            static constexpr int OFF8[8] = {
                -2 * tank::STRIDE, 2 * tank::STRIDE, -2, 2,
                -tank::STRIDE - 1, -tank::STRIDE + 1, tank::STRIDE - 1, tank::STRIDE + 1
            };
            for (int k = 0; k < 8; ++k) {
                const int c = p + OFF8[k];
                if (c >= 0 && c < tank::CELLS && st.grid[c] == tank::EMPTY) lmask |= (1u << (4 + k));
            }
        }
        // 4-bit 近敌方向上下文（曼哈顿 <= 3），区分贴身对枪与常规赶路
        uint32_t emask = 0;
        const int tx = tank::cell_x(p), ty = tank::cell_y(p);
        const int eb = (1 - tid / 3) * 3;
        for (int e = eb; e < eb + 3; ++e) {
            if (!st.tank[e].alive) continue;
            const int dx = tank::cell_x(st.tank[e].pos) - tx;
            const int dy = tank::cell_y(st.tank[e].pos) - ty;
            if (std::abs(dx) + std::abs(dy) <= 3) {
                if (dy < 0) emask |= 1u;
                if (dy > 0) emask |= 2u;
                if (dx < 0) emask |= 4u;
                if (dx > 0) emask |= 8u;
            }
        }
        uint64_t k = uint64_t(tid) | (uint64_t(depth) << 3) | (uint64_t(uint16_t(p)) << 8) |
                     (uint64_t(t.hp & 7) << 17) | (uint64_t(t.level & 3) << 20) |
                     (uint64_t(tank::can_fire(st, tid) ? 1 : 0) << 22) |
                     (uint64_t(tank::reload_left(st, tid) & 3) << 23) |
                     (uint64_t(tank::bullets_out(st, tid) & 3) << 25) |
                     (uint64_t(st.star_mask & 7) << 27) |
                     (uint64_t(lmask) << 30) | (uint64_t(emask) << 42);
        k ^= k >> 30;
        k *= 0xBF58476D1CE4E5B9ULL;
        k ^= k >> 27;
        return k ? k : 1ULL;
    }

    inline int lookup_tt_only(const tank::State& st, int tid, int depth) const {
        const uint64_t key = local_state_key(st, tid, depth);
        const int slot = int(key & uint64_t(TT_SIZE - 1));
        return (tt_key[slot] == key) ? tt_val[slot] : -1;
    }

    int lookup_or_alloc_tt(const tank::State& st, int tid, int depth) {
        const uint64_t key = local_state_key(st, tid, depth);
        const int slot = int(key & uint64_t(TT_SIZE - 1));
        if (tt_key[slot] == key && tt_val[slot] >= 0) return tt_val[slot];
        const int idx = alloc_node();
        if (idx >= 0) {
            tt_key[slot] = key;
            tt_val[slot] = idx;
        }
        return idx;
    }

    int alloc_node() {
        if (pool_used >= POOL_CAP) return -1;
        PuctNode& nd = pool[pool_used];
        nd.visits = 0;
        nd.total = 0.0f;
        nd.n_acts = 0;
        return pool_used++;
    }

    static inline float terminal_val_seat0(const tank::State& s) {
        if (s.winner < 0) return 0.0f;
        return (s.winner == 0) ? 1.0f : -1.0f;
    }

    static void init_node_from_logits(PuctNode& nd, const tank::State& s, int tid,
                                      const float logits[25], float temp, float uni_mix) {
        tank::Cmd list[tank::N_CMDS];
        const int n = tank::legal_commands(s, tid, list);
        nd.n_acts = uint8_t(n);
        float mx = -1e9f;
        const float inv_t = 1.0f / std::max(0.1f, temp);
        for (int a = 0; a < n; ++a) {
            nd.act[a] = list[a];
            nd.n[a] = 0;
            nd.sum[a] = 0.0f;
            const float lg = logits[list[a]] * inv_t;
            if (lg > mx) mx = lg;
        }
        float z = 0.0f;
        for (int a = 0; a < n; ++a) {
            nd.prior[a] = std::exp(logits[list[a]] * inv_t - mx);
            z += nd.prior[a];
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : (1.0f / float(std::max(1, n)));
        const float uni = uni_mix / float(std::max(1, n));
        for (int a = 0; a < n; ++a) nd.prior[a] = (1.0f - uni_mix) * (nd.prior[a] * inv_z) + uni;
    }

    static inline int select_act(const PuctNode& nd, float c_puct, float fpu_pen) {
        if (nd.visits == 0) {
            int best = 0;
            for (int a = 1; a < nd.n_acts; ++a)
                if (nd.prior[a] > nd.prior[best]) best = a;
            return best;
        }
        const float sq = c_puct * std::sqrt(float(nd.visits));
        const float fpu = nd.total / float(nd.visits) - fpu_pen;
        int best = 0;
        float best_u = -1e9f;
        for (int a = 0; a < nd.n_acts; ++a) {
            const float q = nd.n[a] ? (nd.sum[a] / float(nd.n[a])) : fpu;
            const float u = q + sq * nd.prior[a] / float(1 + nd.n[a]);
            if (u > best_u) { best_u = u; best = a; }
        }
        return best;
    }

    // 超轻量出树续推策略（~0.05 us）：避免仅因 1 辆出树车而在中间层重复调用整套 NNUE 策略前向，吞吐翻倍！
    static inline tank::Cmd fast_rollout_cmd(const tank::State& st, const DistMaps& dm, int tid) {
        const tank::Tank& t = st.tank[tid];
        const int p = t.pos;
        const int seat = tid / 3;
        const int st_idx = (t.level >= 2 && st.P.level2_steel) ? 1 : 0;
        const uint16_t* atk = dm.atk[1 - seat][st_idx];
        const uint8_t opp_base = uint8_t(tank::BASE0 + (1 - seat));

        if (tank::can_fire(st, tid)) {
            int fire_brick_d = -1;
            for (int d = 0; d < 4; ++d) {
                const int dd = tank::DIR_DELTA[d];
                for (int c = p + dd, step = 1; step <= 6; c += dd, ++step) {
                    const uint8_t g = st.grid[c];
                    if (g == tank::WATER) continue;
                    if (g == opp_base) return tank::cmd_fire(d);
                    if (g == tank::BRICK) {
                        if (step == 1 && atk[c] < atk[p]) fire_brick_d = d;
                        break;
                    }
                    if (g != tank::EMPTY) break;
                    // 检查直线上是否有敌车（且前方无友车）
                    for (int e = (1 - seat) * 3; e < (1 - seat) * 3 + 3; ++e)
                        if (st.tank[e].alive && st.tank[e].pos == c) return tank::cmd_fire(d);
                    for (int a = seat * 3; a < seat * 3 + 3; ++a)
                        if (a != tid && st.tank[a].alive && st.tank[a].pos == c) { step = 99; break; }
                }
            }
            if (fire_brick_d >= 0) return tank::cmd_fire(fire_brick_d);
        }

        // 否则沿最短攻基梯度走（快速车考虑 2 步）
        tank::Cmd best_c = tank::STAY;
        int best_d = int(atk[p]);
        const bool is_fast = (tid % 3 == tank::FAST);
        for (int d1 = 0; d1 < 4; ++d1) {
            const int p1 = p + tank::DIR_DELTA[d1];
            if (st.grid[p1] != tank::EMPTY) continue;
            if (int(atk[p1]) < best_d) { best_d = int(atk[p1]); best_c = tank::cmd_move(d1); }
            if (is_fast) {
                for (int d2 = 0; d2 < 4; ++d2) {
                    const int p2 = p1 + tank::DIR_DELTA[d2];
                    if (st.grid[p2] != tank::EMPTY) continue;
                    if (int(atk[p2]) < best_d) { best_d = int(atk[p2]); best_c = tank::cmd_move2(d1, d2); }
                }
            }
        }
        return best_c;
    }

    // 执行搜索并返回我方三车联合命令（可选输出 6 车根访问分布供自对弈蒸馏）
    tank::Orders search(const tank::State& s, int me, const NnueNet& net, const PuctParams& pp,
                        float out_root_pi[6][25] = nullptr) {
        if (s.done) return tank::Orders{};
        pool_used = 0;
        std::fill(tt_key.begin(), tt_key.end(), 0ULL);
        const double start_used = tank::budget_used();

        // 根节点预取 DistMaps（拷贝一份根快照供深度<=3 与终叶的增量破砖 SPFA 使用）与攻城拦截 BFS
        const DistMaps root_dm = dc.get(s);
        root_siege.build(s, root_dm);
        auto eval_leaf = [&](const tank::State& st, float pol[6][25], bool need_p, bool allow_delta) -> float {
            if (st.done) return terminal_val_seat0(st);
            const DistMaps& dm = allow_delta ? dc.get_delta(st, s, root_dm) : root_dm;
            const float vn = net.forward_dm(st, dm, pol, need_p);
            if (pp.nn_val_w >= 0.999f) return vn;
            const float vt = std::tanh(fast_tac_eval(st, dm, &root_siege) / pp.tac_scale);
            return pp.nn_val_w * vn + (1.0f - pp.nn_val_w) * vt;
        };

        // 1) 根节点初始化 + NNUE 初始先验
        float root_logits[6][25];
        (void)net.forward_dm(s, root_dm, root_logits, true);

        int root[6];
        tank::Orders base_ord[2];
        for (int i = 0; i < 6; ++i) {
            root[i] = alloc_node();
            last_root_nodes[i] = root[i];
            if (!s.tank[i].alive) continue;
            init_node_from_logits(pool[root[i]], s, i, root_logits[i], pp.pol_temp, pp.root_uni);
            int ba = 0;
            for (int a = 1; a < pool[root[i]].n_acts; ++a)
                if (pool[root[i]].prior[a] > pool[root[i]].prior[ba]) ba = a;
            base_ord[i / 3].cmd[i % 3] = pool[root[i]].act[ba];
        }

        // 2) 根节点 1 步前推先验精修（~0.4ms，消除明面送死/漏杀）
        if (pp.root_beta > 0.0f && (pp.fixed_sims > 0 || tank::budget_left() > pp.turn_margin_ms + 4.0)) {
            const float inv_t = 1.0f / std::max(0.1f, pp.pol_temp);
            for (int i = 0; i < 6; ++i) {
                if (!s.tank[i].alive) continue;
                PuctNode& nd = pool[root[i]];
                if (nd.n_acts <= 1) continue;
                const int seat = i / 3, type = i % 3;
                const float sgn = (seat == 0) ? 1.0f : -1.0f;
                float adj[25];
                float mx = -1e9f;
                for (int a = 0; a < nd.n_acts; ++a) {
                    tank::Orders o0 = base_ord[0], o1 = base_ord[1];
                    if (seat == 0) o0.cmd[type] = nd.act[a];
                    else o1.cmd[type] = nd.act[a];
                    tank::State z = s;
                    tank::step(z, o0, o1);
                    const float vz = eval_leaf(z, nullptr, false, true) * sgn;
                    adj[a] = root_logits[i][nd.act[a]] * inv_t + pp.root_beta * vz;
                    if (adj[a] > mx) mx = adj[a];
                }
                float sum = 0.0f;
                for (int a = 0; a < nd.n_acts; ++a) {
                    adj[a] = std::exp(adj[a] - mx);
                    sum += adj[a];
                }
                const float inv_s = (sum > 0.0f) ? (1.0f / sum) : (1.0f / float(nd.n_acts));
                const float uni = pp.root_uni / float(nd.n_acts);
                for (int a = 0; a < nd.n_acts; ++a)
                    nd.prior[a] = (1.0f - pp.root_uni) * (adj[a] * inv_s) + uni;
            }
        }

        // 3) 去中心化 PUCT 主循环
        struct Visit { int32_t node; int8_t act; };
        Visit path[6][24];
        int path_len[6];
        const int max_d = std::min(20, pp.max_depth);
        const bool is_first = (s.turn == 0);
        int sims = 0;
        const int sim_cap = (pp.fixed_sims > 0) ? pp.fixed_sims : (is_first ? 95000 : 18000);
        long long depth_sum = 0;
        int max_d_seen = 0;
        // 根部联合动作统计表（防止去中心化边际 argmax 选出两车抢格/互卡的未协同组合）
        static constexpr int JTAB_SZ = 2048;
        uint32_t jkey[JTAB_SZ];
        int32_t jn[JTAB_SZ];
        float jsum[JTAB_SZ];
        std::memset(jkey, 0, sizeof(jkey));
        double root_v_sum = 0.0;

        for (; sims < sim_cap; ++sims) {
            if (pp.fixed_sims <= 0 && (sims & 15) == 0 && sims > 0) {
                if (tank::budget_left() < pp.turn_margin_ms) break;
                if (is_first && (tank::budget_used() - start_used) >= pp.first_cap_ms) break;
            }

            tank::State st = s;
            int cur[6];
            bool expanded[6] = {};
            for (int i = 0; i < 6; ++i) { cur[i] = root[i]; path_len[i] = 0; }

            float leaf_v = 0.0f;
            float path_sum = 0.0f;
            int path_cnt = 0;
            bool got_val = false;
            const int min_d = std::min(max_d, pp.min_depth);

            int sim_d = 0;
            for (int depth = 0; depth < max_d; ++depth) {
                sim_d = depth;
                if (st.done) {
                    leaf_v = terminal_val_seat0(st);
                    got_val = true;
                    break;
                }
                int n_new_node = 0;
                int n_in_tree = 0;
                for (int i = 0; i < 6; ++i) {
                    if (!st.tank[i].alive) continue;
                    if (cur[i] >= 0) {
                        ++n_in_tree;
                        if (pool[cur[i]].n_acts == 0) ++n_new_node;
                    }
                }
                const bool any_new_node = (n_new_node > 0);
                // 当至少 4 辆车已出树（n_in_tree <= 2）或到达新节点且已达 min_d 时停止；
                // 中间层出树车走 0.05 us 快速续推，仅在新节点扩展与终叶调用 NNUE（深度 5-8 层且吞吐翻倍！）
                const bool stop_here = (depth >= min_d) && (n_in_tree <= 2 || any_new_node);
                float pol[6][25];
                if (any_new_node || stop_here) {
                    const bool need_p = any_new_node;
                    const bool use_delta = (depth <= 1);
                    leaf_v = eval_leaf(st, need_p ? pol : nullptr, need_p, use_delta);
                    if (any_new_node) {
                        for (int i = 0; i < 6; ++i) {
                            if (st.tank[i].alive && cur[i] >= 0 && pool[cur[i]].n_acts == 0) {
                                init_node_from_logits(pool[cur[i]], st, i, pol[i], pp.pol_temp, 0.0f);
                            }
                        }
                    }
                    if (stop_here) {
                        got_val = true;
                        break;
                    }
                    if (pp.path_avg && depth >= 1) {
                        path_sum += leaf_v;
                        ++path_cnt;
                    }
                }

                tank::Orders o[2];
                const float fpu_p = (depth == 0) ? pp.fpu_root : pp.fpu_inner;
                int8_t chosen_act[6] = {-1, -1, -1, -1, -1, -1};
                int32_t parent_nd[6] = {-1, -1, -1, -1, -1, -1};
                for (int i = 0; i < 6; ++i) {
                    if (!st.tank[i].alive) continue;
                    if (cur[i] >= 0) {
                        PuctNode& nd = pool[cur[i]];
                        const int a = select_act(nd, pp.c_puct, fpu_p);
                        o[i / 3].cmd[i % 3] = nd.act[a];
                        path[i][path_len[i]++] = Visit{cur[i], int8_t(a)};
                        parent_nd[i] = cur[i];
                        chosen_act[i] = int8_t(a);
                        cur[i] = -1;
                    } else {
                        o[i / 3].cmd[i % 3] = fast_rollout_cmd(st, root_dm, i);
                    }
                }
                tank::step(st, o[0], o[1]);
                // 精确按局部状态查表复用/惰性扩展（深度>=1 需访问>=2次才扩展，聚焦主变深入 6-10 层！）
                if (!st.done && depth + 1 < max_d) {
                    const int exp_thr = (depth == 0) ? 1 : 2;
                    for (int i = 0; i < 6; ++i) {
                        if (!st.tank[i].alive || parent_nd[i] < 0) continue;
                        int cid = lookup_tt_only(st, i, depth + 1);
                        if (cid < 0 && !expanded[i] && pool[parent_nd[i]].n[chosen_act[i]] >= exp_thr) {
                            cid = lookup_or_alloc_tt(st, i, depth + 1);
                            if (cid >= 0) expanded[i] = true;
                        }
                        cur[i] = cid;
                    }
                }
            }
            depth_sum += sim_d;
            if (sim_d > max_d_seen) max_d_seen = sim_d;

            if (!got_val) {
                leaf_v = eval_leaf(st, nullptr, false, false);
            }
            const float backup_v = (pp.path_avg && path_cnt > 0 && !st.done)
                                       ? (0.75f * leaf_v + 0.25f * (path_sum / float(path_cnt)))
                                       : leaf_v;

            // 回传 6 棵树 + 记录我方根联合动作统计
            root_v_sum += double(backup_v);
            {
                const int b0 = me * 3;
                const uint32_t c0 = (s.tank[b0].alive && path_len[b0] > 0) ? uint32_t(pool[root[b0]].act[path[b0][0].act]) : 0u;
                const uint32_t c1 = (s.tank[b0 + 1].alive && path_len[b0 + 1] > 0) ? uint32_t(pool[root[b0 + 1]].act[path[b0 + 1][0].act]) : 0u;
                const uint32_t c2 = (s.tank[b0 + 2].alive && path_len[b0 + 2] > 0) ? uint32_t(pool[root[b0 + 2]].act[path[b0 + 2][0].act]) : 0u;
                const uint32_t jk = ((c0 << 10) | (c1 << 5) | c2) + 1u;
                uint32_t slot = (jk * 2654435761u) & uint32_t(JTAB_SZ - 1);
                const float vme = (me == 0) ? backup_v : -backup_v;
                for (int probe = 0; probe < 16; ++probe) {
                    const uint32_t idx = (slot + uint32_t(probe)) & uint32_t(JTAB_SZ - 1);
                    if (jkey[idx] == 0u) { jkey[idx] = jk; jn[idx] = 1; jsum[idx] = vme; break; }
                    if (jkey[idx] == jk) { jn[idx] += 1; jsum[idx] += vme; break; }
                }
            }
            for (int i = 0; i < 6; ++i) {
                const float vi = (i < 3) ? backup_v : -backup_v;
                for (int k = 0; k < path_len[i]; ++k) {
                    PuctNode& nd = pool[path[i][k].node];
                    const int a = path[i][k].act;
                    nd.visits += 1;
                    nd.total += vi;
                    nd.n[a] += 1;
                    nd.sum[a] += vi;
                }
            }
        }
        last_sims = sims;
        last_root_q0 = (sims > 0) ? float(root_v_sum / double(sims)) : 0.0f;
        last_avg_depth = (sims > 0) ? (double(depth_sum) / double(sims)) : 0.0;
        last_max_depth = max_d_seen;

        // 可选导出根访问分布（自对弈蒸馏用）
        if (out_root_pi != nullptr) {
            for (int i = 0; i < 6; ++i) {
                std::memset(out_root_pi[i], 0, 25 * sizeof(float));
                if (!s.tank[i].alive) continue;
                const PuctNode& nd = pool[root[i]];
                if (nd.visits > 0) {
                    const float inv = 1.0f / float(nd.visits);
                    for (int a = 0; a < nd.n_acts; ++a) out_root_pi[i][nd.act[a]] = float(nd.n[a]) * inv;
                } else {
                    for (int a = 0; a < nd.n_acts; ++a) out_root_pi[i][nd.act[a]] = nd.prior[a];
                }
            }
        }

        // 4) 根选择：按访问数最高（平手看均值）
        auto pick_best_for = [&](int seat) {
            tank::Orders ord;
            for (int type = 0; type < 3; ++type) {
                const int tid = tank::tank_id(seat, type);
                if (!s.tank[tid].alive) continue;
                const PuctNode& nd = pool[root[tid]];
                int best = -1;
                for (int a = 0; a < nd.n_acts; ++a) {
                    if (best < 0 || nd.n[a] > nd.n[best] ||
                        (nd.n[a] == nd.n[best] && nd.n[a] > 0 && nd.sum[a] > nd.sum[best]) ||
                        (nd.n[a] == nd.n[best] && nd.n[a] == 0 && nd.prior[a] > nd.prior[best]))
                        best = a;
                }
                if (best >= 0) ord.cmd[type] = nd.act[best];
            }
            return ord;
        };

        tank::Orders out = pick_best_for(me);
        const tank::Orders opp_top = pick_best_for(1 - me);

        // 4a) 根部联合支撑复核：若边际组合在 PUCT 中很少共同出现或被高支撑联合组合明显 LCB 压制，则切到最佳协同组合
        if (sims >= 80) {
            auto lookup_joint = [&](const tank::Orders& o, int& out_n, float& out_q) {
                const int b0 = me * 3;
                const uint32_t c0 = s.tank[b0].alive ? uint32_t(o.cmd[0]) : 0u;
                const uint32_t c1 = s.tank[b0 + 1].alive ? uint32_t(o.cmd[1]) : 0u;
                const uint32_t c2 = s.tank[b0 + 2].alive ? uint32_t(o.cmd[2]) : 0u;
                const uint32_t jk = ((c0 << 10) | (c1 << 5) | c2) + 1u;
                uint32_t slot = (jk * 2654435761u) & uint32_t(JTAB_SZ - 1);
                for (int probe = 0; probe < 16; ++probe) {
                    const uint32_t idx = (slot + uint32_t(probe)) & uint32_t(JTAB_SZ - 1);
                    if (jkey[idx] == 0u) break;
                    if (jkey[idx] == jk) { out_n = jn[idx]; out_q = jsum[idx] / float(jn[idx]); return; }
                }
                out_n = 0; out_q = -2.0f;
            };
            int marg_n = 0;
            float marg_q = -2.0f;
            lookup_joint(out, marg_n, marg_q);
            const float marg_lcb = (marg_n > 0) ? (marg_q - 0.20f / std::sqrt(float(marg_n))) : -2.0f;
            // 取每车 top-3 候选动作做最多 27 组联合复核
            tank::Cmd top3[3][3];
            int kcnt[3] = {1, 1, 1};
            for (int type = 0; type < 3; ++type) {
                const int tid = tank::tank_id(me, type);
                top3[type][0] = out.cmd[type];
                if (!s.tank[tid].alive) continue;
                const PuctNode& nd = pool[root[tid]];
                int idx[25];
                for (int a = 0; a < nd.n_acts; ++a) idx[a] = a;
                const int kk = std::min<int>(3, nd.n_acts);
                std::partial_sort(idx, idx + kk, idx + nd.n_acts, [&](int x, int y) {
                    return nd.n[x] != nd.n[y] ? (nd.n[x] > nd.n[y]) : (nd.sum[x] > nd.sum[y]);
                });
                kcnt[type] = kk;
                for (int j = 0; j < kk; ++j) top3[type][j] = nd.act[idx[j]];
            }
            const int min_sup = std::max(24, sims / 35);
            float best_lcb = marg_lcb + 0.035f;
            tank::Orders best_j = out;
            for (int a0 = 0; a0 < kcnt[0]; ++a0)
                for (int a1 = 0; a1 < kcnt[1]; ++a1)
                    for (int a2 = 0; a2 < kcnt[2]; ++a2) {
                        tank::Orders cand;
                        cand.cmd[0] = top3[0][a0]; cand.cmd[1] = top3[1][a1]; cand.cmd[2] = top3[2][a2];
                        int cn = 0; float cq = -2.0f;
                        lookup_joint(cand, cn, cq);
                        if (cn < min_sup) continue;
                        const float lcb = cq - 0.20f / std::sqrt(float(cn));
                        if (lcb > best_lcb) { best_lcb = lcb; best_j = cand; }
                    }
            out = best_j;
        }

        // 4b) 终局 1 步必杀检查：敌基地 1 血时优先寻找能当回合直接获胜的合法单车替换
        if (s.base_hp[1 - me] <= 1) {
            tank::State z0 = s;
            tank::step_as(z0, me, out, opp_top);
            if (!(z0.done && z0.winner == me)) {
                bool found_win = false;
                for (int type = 0; type < 3 && !found_win; ++type) {
                    const int tid = tank::tank_id(me, type);
                    if (!s.tank[tid].alive) continue;
                    tank::Cmd cmds[tank::N_CMDS];
                    const int nc = tank::legal_commands(s, tid, cmds);
                    for (int k = 0; k < nc; ++k) {
                        tank::Orders cand = out;
                        cand.cmd[type] = cmds[k];
                        tank::State z = s;
                        tank::step_as(z, me, cand, opp_top);
                        if (z.done && z.winner == me) {
                            out = cand;
                            found_win = true;
                            break;
                        }
                    }
                }
            }
        }

        // 5) 友军误伤与自伤基地安全过滤（最多 3 轮）
        for (int round = 0; round < 3; ++round) {
            tank::State st = s;
            tank::EventLog log;
            tank::step_as(st, me, out, opp_top, &log);
            if (st.done && st.winner == me) break;  // 本回合直接获胜不撤炮
            int culprit = -1;
            for (const tank::Event& e : log.list) {
                if ((e.type == tank::EV_HIT || e.type == tank::EV_HIT_SWAP) &&
                    e.a / 3 == me && e.b / 3 == me && tank::is_fire(out.cmd[e.b % 3])) {
                    culprit = e.b;
                    break;
                }
                if (e.type == tank::EV_BASE_HIT && e.a == me && e.b / 3 == me &&
                    tank::is_fire(out.cmd[e.b % 3])) {
                    culprit = e.b;
                    break;
                }
            }
            if (culprit < 0) break;
            const PuctNode& nd = pool[root[culprit]];
            int best = -1;
            for (int a = 0; a < nd.n_acts; ++a) {
                if (!tank::is_fire(nd.act[a]) &&
                    (best < 0 || nd.n[a] > nd.n[best] || (nd.n[a] == nd.n[best] && nd.sum[a] > nd.sum[best])))
                    best = a;
            }
            out.cmd[culprit % 3] = (best >= 0) ? nd.act[best] : tank::STAY;
        }
        return out;
    }
};

}  // namespace v3
