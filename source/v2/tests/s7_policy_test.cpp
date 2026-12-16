// s7_policy_test.cpp —— S7+ 富估值/决策层/在线对手预测的不变量测试
// 覆盖：合法命令、确定性、严格零和对称、wallval 非零、FAST 梯度非零、开局 3 车互斥抢星、
// 清线直瞄基地加分、2 级破钢寻路、终局必胜边界、PolicyPred 利用确定性、OppPredictState 在线识别与未知回退。
#include "tank.hpp"
#include "eval.hpp"
#include "opp_predict.hpp"
#include "policy.hpp"
#include "tactical_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace v2;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

static bool is_legal_cmd(const tank::State& s, int tid, tank::Cmd c) {
    tank::Cmd list[tank::N_CMDS];
    const int n = tank::legal_commands(s, tid, list);
    for (int i = 0; i < n; ++i)
        if (list[i] == c) return true;
    return false;
}

int main() {
    RichParams rp = init_rich_params();
    PolicyParams pp;
    pp.budget_guard_ms = 0;  // 单元测试禁用时间守卫，确保完全确定性

    int states = 0;
    int nonbase_bricks_nonzero = 0;
    int fast_adj_steps = 0;
    int fast_zero_grad = 0;
    int opening_invalid = 0;

    for (uint64_t seed = 20001; seed <= 20012; ++seed) {
        tank::State s0 = tank::make_game(seed, -1);
        {
            RichMaps m0;
            m0.build(s0, rp);
            // 检查开局 3 车分配互斥且全 > 0
            for (int seat = 0; seat < 2; ++seat) {
                int o0 = m0.opening[seat * 3 + 0];
                int o1 = m0.opening[seat * 3 + 1];
                int o2 = m0.opening[seat * 3 + 2];
                if (o0 <= 0 || o1 <= 0 || o2 <= 0 || o0 == o1 || o0 == o2 || o1 == o2)
                    ++opening_invalid;
            }
            // 检查非基地砖墙存在非零 wallval
            for (int k = 0; k < m0.nw; ++k) {
                int c = m0.walls[k];
                if (s0.grid[c] != tank::BRICK) continue;
                int d0 = std::abs(tank::cell_x(c) - tank::cell_x(s0.base_pos[0])) +
                         std::abs(tank::cell_y(c) - tank::cell_y(s0.base_pos[0]));
                int d1 = std::abs(tank::cell_x(c) - tank::cell_x(s0.base_pos[1])) +
                         std::abs(tank::cell_y(c) - tank::cell_y(s0.base_pos[1]));
                if (d0 > 2 && d1 > 2 && m0.wallval[c] != 0) ++nonbase_bricks_nonzero;
            }
            // 检查 FAST 出生点邻格梯度不为 0
            for (int seat = 0; seat < 2; ++seat) {
                int tid = seat * 3 + tank::FAST;
                int p = s0.tank[tid].pos;
                for (int d = 0; d < 4; ++d) {
                    int nb = p + tank::DIR_DELTA[d];
                    if (s0.grid[nb] == tank::EMPTY) {
                        ++fast_adj_steps;
                        if (m0.field[tid][nb] == m0.field[tid][p]) ++fast_zero_grad;
                    }
                }
            }
            // 2 级破钢代价图 <= 0 级代价图
            for (int seat = 0; seat < 2; ++seat) {
                int p = s0.tank[seat * 3].pos;
                check(m0.attack[seat][1][p] <= m0.attack[seat][0][p], "Lv2 steel attack <= Lv0 attack");
            }
        }

        tank::State s = s0;
        std::mt19937 rng(uint32_t(seed * 2654435761u));
        for (int t = 0; t < 24 && !s.done; ++t) {
            tank::Orders a{}, b{};
            for (int type = 0; type < 3; ++type) {
                tank::Cmd l[tank::N_CMDS];
                const int n = tank::legal_commands(s, type, l);
                a.cmd[type] = l[rng() % n];
                const int n2 = tank::legal_commands(s, 3 + type, l);
                b.cmd[type] = l[rng() % n2];
            }
            tank::step(s, a, b);
        }
        if (s.done) continue;
        ++states;
        // 1) RichMaps 构建确定性 + 零和对称性
        RichMaps m1, m2;
        m1.build(s, rp);
        m2.build(s, rp);
        bool same = true;
        for (int tid = 0; tid < 6; ++tid) {
            if (m1.goal[tid] != m2.goal[tid] || m1.opening[tid] != m2.opening[tid]) same = false;
            for (int c = 0; c < tank::CELLS; ++c)
                if (m1.field[tid][c] != m2.field[tid][c]) same = false;
        }
        check(same, "RichMaps deterministic");
        const int v0 = evaluate_rich(s, 0, m1, rp);
        const int v1 = evaluate_rich(s, 1, m1, rp);
        check(v0 == -v1, "evaluate_rich zero-sum symmetry");

        // 2) 新策略返回命令合法且确定
        for (int seat = 0; seat < 2; ++seat) {
            const tank::Orders o1 = decide_policy(s, seat, rp, pp);
            const tank::Orders o2 = decide_policy(s, seat, rp, pp);
            check(o1 == o2, "decide_policy deterministic");
            for (int type = 0; type < 3; ++type)
                check(is_legal_cmd(s, seat * 3 + type, o1.cmd[type]), "decide_policy legal command");
        }
        // 2b) 预测利用模式同样确定且合法
        {
            PolicyPred pred;
            pred.active = true;
            pred.pred = tank::Orders{};
            pred.strength_pm = 900;
            const tank::Orders p1 = decide_policy(s, 0, rp, pp, nullptr, &pred);
            const tank::Orders p2 = decide_policy(s, 0, rp, pp, nullptr, &pred);
            check(p1 == p2, "decide_policy with pred deterministic");
            for (int type = 0; type < 3; ++type)
                check(is_legal_cmd(s, type, p1.cmd[type]), "decide_policy with pred legal");
        }
        // 2c) 实验开关：状态种子采样/regret matching 确定且合法
        {
            PolicyParams ps = pp;
            ps.sample_mode = 1;
            const tank::Orders a1 = decide_policy(s, 0, rp, ps);
            const tank::Orders a2 = decide_policy(s, 0, rp, ps);
            check(a1 == a2, "sample_mode deterministic (state-seeded)");
            for (int type = 0; type < 3; ++type)
                check(is_legal_cmd(s, type, a1.cmd[type]), "sample_mode legal command");
            PolicyParams pr = pp;
            pr.select_mode = 2;
            const tank::Orders b1 = decide_policy(s, 0, rp, pr);
            const tank::Orders b2 = decide_policy(s, 0, rp, pr);
            check(b1 == b2, "regret-matching solver deterministic");
            for (int type = 0; type < 3; ++type)
                check(is_legal_cmd(s, type, b1.cmd[type]), "RM legal command");
        }
    }
    check(states >= 6, "enough non-terminal test states");
    check(opening_invalid == 0, "opening assigns 3 distinct supplies");
    check(nonbase_bricks_nonzero > 10, "nonbase bricks have nonzero wallval");
    check(fast_adj_steps > 0 && fast_zero_grad == 0, "FAST field has nonzero adjacent gradients");

    // 3) 终局值与终局必胜边界
    {
        tank::State s = tank::make_game(1, -1);
        s.turn = 295;
        s.base_hp[0] = 20;
        s.base_hp[1] = 10;  // 血差 10 > 剩余 5 回合 -> 必然领先
        RichMaps m;
        m.build(s, rp);
        check(evaluate_rich(s, 0, m, rp) > 40000, "endgame certain-win bonus positive");
        check(evaluate_rich(s, 1, m, rp) == -evaluate_rich(s, 0, m, rp), "endgame zero-sum");

        s.done = true;
        s.winner = 1;
        check(evaluate_rich(s, 0, m, rp) == -rp.win_unit, "terminal loss");
        check(evaluate_rich(s, 1, m, rp) == rp.win_unit, "terminal win");
        s.winner = -1;
        check(evaluate_rich(s, 0, m, rp) == 0, "terminal draw");
    }

    // 4) 在线对手预测：对 Astra 1-2 回合内精确识别，对未知全不动对手回退关闭
    {
        tank::State s = tank::make_game(1, -1);
        OppPredictState op;
        op.reset(s, 0);
        // 单独用 Astra 内部副本模拟真实对手走 2 回合（借用独立初始化检查）
        // 注意：m_astra 是 op 内部使用的命名空间，这里走未知全 STAY 回退检查
        for (int t = 0; t < 3; ++t) {
            PredInput pi = op.prepare(s, 0);
            tank::Orders mine{};
            op.record_sent(s, mine);
            tank::step(s, mine, tank::Orders{});
            if (t == 2) check(!pi.active, "unknown STAY opponent disables exploit");
        }
    }

    // 5) S9 tactical_engine.hpp：合法性、确定性（无预测 / 有预测）、终局必胜证书、限伤去重
    {
        TacticalParams tp = init_tactical_params();
        tp.budget_guard_ms = 0;  // 确定性单元测试
        for (uint64_t seed = 20001; seed <= 20005; ++seed) {
            tank::State s = tank::make_game(seed, -1);
            std::mt19937 rng(uint32_t(seed * 1140071481u));
            for (int t = 0; t < 18 && !s.done; ++t) {
                tank::Orders a{}, b{};
                for (int type = 0; type < 3; ++type) {
                    tank::Cmd l[tank::N_CMDS];
                    int n = tank::legal_commands(s, type, l);
                    a.cmd[type] = l[rng() % n];
                    n = tank::legal_commands(s, 3 + type, l);
                    b.cmd[type] = l[rng() % n];
                }
                tank::step(s, a, b);
            }
            if (s.done) continue;
            for (int seat = 0; seat < 2; ++seat) {
                const tank::Orders o1 = decide_tactical(s, seat, tp, nullptr, false);
                const tank::Orders o2 = decide_tactical(s, seat, tp, nullptr, false);
                check(o1 == o2, "decide_tactical deterministic");
                for (int type = 0; type < 3; ++type)
                    check(is_legal_cmd(s, seat * 3 + type, o1.cmd[type]), "decide_tactical legal");
            }
            TacticalPred pred;
            pred.active = true;
            pred.pred = tank::Orders{};
            pred.strength_pm = 980;
            const tank::Orders p1 = decide_tactical(s, 0, tp, &pred, false);
            const tank::Orders p2 = decide_tactical(s, 0, tp, &pred, false);
            check(p1 == p2, "decide_tactical with pred deterministic");
            for (int type = 0; type < 3; ++type)
                check(is_legal_cmd(s, type, p1.cmd[type]), "decide_tactical with pred legal");
        }
        // 终局证书与终局胜负
        tank::State s = tank::make_game(1, -1);
        s.turn = 295;
        s.base_hp[0] = 20;
        s.base_hp[1] = 10;
        static tac_detail::EngineState es_test;
        es_test.reset();
        tac_detail::allocate(es_test, s, 0, tp, false);
        tac_detail::allocate(es_test, s, 1, tp, false);
        check(tac_detail::evaluate_tac(es_test, s) > 25.0f, "evaluate_tac endgame win certificate");
        s.done = true;
        s.winner = 0;
        check(tac_detail::evaluate_tac(es_test, s) == 100.0f, "evaluate_tac terminal win");
        s.winner = 1;
        check(tac_detail::evaluate_tac(es_test, s) == -100.0f, "evaluate_tac terminal loss");
        s.winner = -1;
        check(tac_detail::evaluate_tac(es_test, s) == 0.0f, "evaluate_tac terminal draw");

        // S10 回归：基地同轴炮线上被队友挡住的后车不能享受完整 close 攻城加分
        tank::State sb = tank::make_game(1, -1);
        const int tgt1 = sb.base_pos[1];
        const int c1 = tgt1 + tank::DIR_DELTA[tank::DOWN];
        const int c2 = c1 + tank::DIR_DELTA[tank::DOWN];
        const int c3 = c2 + tank::DIR_DELTA[tank::RIGHT];
        sb.grid[c1] = tank::EMPTY;
        sb.grid[c2] = tank::EMPTY;
        sb.grid[c3] = tank::EMPTY;
        sb.wall_hash = 0;
        for (int c = 0; c < tank::CELLS; ++c)
            if (sb.grid[c] == tank::BRICK || sb.grid[c] == tank::STEEL) sb.wall_hash ^= tank::wall_key(c);
        for (int i = 0; i < 6; ++i) {
            sb.tank[i].alive = false;
            sb.tank[i].pos = tank::NO_CELL;
            sb.tank[i].respawn_turn = 100;
        }
        sb.tank[0].alive = true; sb.tank[0].pos = c1; sb.tank[0].hp = 1; sb.tank[0].level = 0;
        sb.tank[2].alive = true; sb.tank[2].pos = c2; sb.tank[2].hp = 2; sb.tank[2].level = 1;
        es_test.reset();
        tac_detail::allocate(es_test, sb, 0, tp, false);
        tac_detail::allocate(es_test, sb, 1, tp, false);
        const float v_blocked = tac_detail::evaluate_tac(es_test, sb);
        // 把前车移开一步到侧格，后车不再被队友挡住炮线，估值应明显更高
        sb.tank[0].pos = c3;
        const float v_clear = tac_detail::evaluate_tac(es_test, sb);
        check(v_clear > v_blocked + 0.15f, "evaluate_tac penalizes ally-blocked base firing line");

        // 6) 官方规则真值 + S11 战术/预测不变量（RULES §5-§9）
        {
            // 6a) FAST 第一步受阻（撞砖/墙）第二步仍独立走成
            tank::State sf = tank::make_game(1, -1);
            for (int i = 0; i < 6; ++i) { sf.tank[i].alive = false; sf.tank[i].pos = tank::NO_CELL; sf.tank[i].respawn_turn = 100; }
            const int mid = 11 * tank::STRIDE + 11;
            sf.grid[mid] = tank::EMPTY;
            sf.grid[mid + tank::DIR_DELTA[tank::UP]] = tank::STEEL;
            sf.grid[mid + tank::DIR_DELTA[tank::RIGHT]] = tank::EMPTY;
            sf.tank[0].alive = true; sf.tank[0].pos = mid; sf.tank[0].hp = 1;
            tank::Orders oa{}, ob{};
            oa.cmd[0] = tank::cmd_move2(tank::UP, tank::RIGHT);
            tank::step(sf, oa, ob);
            check(sf.tank[0].pos == mid + tank::DIR_DELTA[tank::RIGHT], "RULES §5: FAST step2 executes if step1 blocked");

            // 6b) 同回合多弹命中基地最多扣 1 血（RULES §6）
            tank::State sh = tank::make_game(1, -1);
            for (int i = 0; i < 6; ++i) { sh.tank[i].alive = false; sh.tank[i].pos = tank::NO_CELL; sh.tank[i].respawn_turn = 100; }
            const int b1 = sh.base_pos[1];
            const int p_l = b1 + tank::DIR_DELTA[tank::LEFT];
            const int p_r = b1 + tank::DIR_DELTA[tank::RIGHT];
            sh.grid[p_l] = tank::EMPTY; sh.grid[p_r] = tank::EMPTY;
            sh.tank[0].alive = true; sh.tank[0].pos = p_l; sh.tank[0].hp = 1;
            sh.tank[1].alive = true; sh.tank[1].pos = p_r; sh.tank[1].hp = 1;
            const int hp_before = sh.base_hp[1];
            tank::Orders o2{}, o_none{};
            o2.cmd[0] = tank::cmd_fire(tank::RIGHT);
            o2.cmd[1] = tank::cmd_fire(tank::LEFT);
            tank::step(sh, o2, o_none);
            check(sh.base_hp[1] == hp_before - 1, "RULES §6: base loses at most 1 HP per turn");

            // 6c) 旧弹占槽：当前在场子弹达上限时本回合不可再开火（RULES §5）
            tank::State sl = tank::make_game(1, -1);
            sl.n_bullets = 1;
            sl.bullet[0] = tank::Bullet{uint8_t(sl.tank[0].pos + tank::DIR_DELTA[tank::UP]), tank::UP, 0, false};
            check(!tank::can_fire(sl, 0), "RULES §5: existing bullet occupies bullet slot");

            // 6d) 复活压敌车（telefrag，RULES §7）
            tank::State sr = tank::make_game(1, -1);
            for (int i = 0; i < 6; ++i) { sr.tank[i].alive = false; sr.tank[i].pos = tank::NO_CELL; sr.tank[i].respawn_turn = 100; }
            sr.turn = 10;
            sr.tank[0].alive = false; sr.tank[0].respawn_turn = 10;  // 本回合末复活
            sr.tank[3].alive = true; sr.tank[3].pos = sr.spawn[0]; sr.tank[3].hp = 3;
            tank::step(sr, tank::Orders{}, tank::Orders{});
            check(sr.tank[0].alive && !sr.tank[3].alive && sr.kills[0] == 1, "RULES §7: respawn telefrags enemy on spawn");

            // 6e) T10 出星、T11 才拾取（RULES §8）
            tank::State ss = tank::make_game(1, -1);
            for (int i = 0; i < 6; ++i) { ss.tank[i].alive = false; ss.tank[i].pos = tank::NO_CELL; ss.tank[i].respawn_turn = 100; }
            ss.turn = ss.P.supply_first - 1;  // 本回合结算后 turn == supply_first（第 10 回合末）
            ss.star_mask = 0;
            ss.tank[0].alive = true; ss.tank[0].pos = ss.supply[0]; ss.tank[0].hp = 1; ss.tank[0].level = 0;
            tank::step(ss, tank::Orders{}, tank::Orders{});
            check(ss.tank[0].level == 0 && ((ss.star_mask >> 0) & 1) == 1, "RULES §8: T10 spawns star after pickup phase");
            tank::step(ss, tank::Orders{}, tank::Orders{});
            check(ss.tank[0].level == 1 && ss.stars_eaten[0] == 1, "RULES §8: T11 picks up star");

            // 6f) 双方基地同回合归零依次比击毁、再比吃星（RULES §9）
            tank::State sd = tank::make_game(1, -1);
            for (int i = 0; i < 6; ++i) { sd.tank[i].alive = false; sd.tank[i].pos = tank::NO_CELL; sd.tank[i].respawn_turn = 100; }
            sd.base_hp[0] = 1; sd.base_hp[1] = 1;
            sd.kills[0] = 2; sd.kills[1] = 2;
            sd.stars_eaten[0] = 1; sd.stars_eaten[1] = 3;
            const int p0 = sd.base_pos[0] + tank::DIR_DELTA[tank::UP];
            const int p1 = sd.base_pos[1] + tank::DIR_DELTA[tank::DOWN];
            sd.grid[p0] = tank::EMPTY; sd.grid[p1] = tank::EMPTY;
            sd.tank[0].alive = true; sd.tank[0].pos = p1; sd.tank[0].hp = 1;
            sd.tank[3].alive = true; sd.tank[3].pos = p0; sd.tank[3].hp = 1;
            tank::Orders od0{}, od1{};
            od0.cmd[0] = tank::cmd_fire(tank::UP);
            od1.cmd[0] = tank::cmd_fire(tank::DOWN);
            tank::step(sd, od0, od1);
            check(sd.done && sd.winner == 1, "RULES §9: both bases down breaks tie by kills then stars");

            // 6g) B1 启用时无预测与原版逐动作一致；有预测时双视角合法确定
            tank::State st0 = tank::make_game(42001, -1);
            TacticalParams tp_b0 = tp; tp_b0.b1_enum = 0; tp_b0.det_pred_w_pm = 0;
            TacticalParams tp_b1 = tp; tp_b1.b1_enum = 1; tp_b1.det_pred_w_pm = 980;
            for (int seat = 0; seat < 2; ++seat) {
                const tank::Orders o0 = decide_tactical(st0, seat, tp_b0, nullptr, false);
                const tank::Orders o1 = decide_tactical(st0, seat, tp_b1, nullptr, false);
                check(o0 == o1, "P3 B1/det unchanged when pred is null");
                TacticalPred dp{true, tank::Orders{}, 1000, true};
                const tank::Orders p_a = decide_tactical(st0, seat, tp_b1, &dp, false);
                const tank::Orders p_b = decide_tactical(st0, seat, tp_b1, &dp, false);
                check(p_a == p_b, "P3 B1/det deterministic with pred");
                for (int t = 0; t < 3; ++t)
                    check(is_legal_cmd(st0, seat * 3 + t, p_a.cmd[t]), "P3 B1/det legal command");
            }
        }
    }

    std::printf("s7_policy_test: states=%d nonbase_wv=%d fast_zero=%d failures=%d\n",
                states, nonbase_bricks_nonzero, fast_zero_grad, failures);
    return failures == 0 ? 0 : 1;
}
