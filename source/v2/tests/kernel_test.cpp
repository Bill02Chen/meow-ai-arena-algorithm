// kernel_test.cpp —— v2 内核层测试（S0 验收；STATE.md §2.1）。
//
// 验证目标（wrapper 必须与官方引擎逐字一致，规则一律以 tank.hpp 为准）：
//   1. 随机合法对局 ≥ 50 局（种子逐局打印）。每回合 6 辆车都只从 legal 表里按种子随机挑一条命令；
//   2. 每回合取两个相同的 State 副本：v2::step 一个、tank::step 另一个，要求 tank::turn_text() 完全相同；
//      另外顺带比较完整 State（turn_text 不含 wall_hash / base_pos / spawn / supply，全量比较更强）；
//   3. 每回合对 6 辆车断言 v2::legal 与 tank::legal_commands 返回的序列逐条相同（条数 + 值 + 顺序）；
//   4. 每回合每个基地最多掉 1 血（ExpertAnswers §一.2「有效伤害回合」；RULES §6「基地每回合最多损失 1 HP」）；
//   5. 已结束局面的 step 不再改变状态（tank.hpp：`if (s.done) return;`）。
//   6. 每回合把 kernel.hpp 的全部转发查询 wrapper（can_fire / reload_turns / reload_left / bullet_cap /
//      bullets_out / respawn_in / tank_at / tank_id / type_of / seat_of / is_fire / is_move / is_move2 /
//      cmd_text / turn_text）与 tank:: 逐一对照（S0 复核 L6：S1 的 ETA 大量依赖这些 wrapper）。
//
// 依据：ExpertAnswers §一.2 / §七.1 / §九（P0 精确单回合模拟、规则别理解错）；
//       RULES §5 回合结算顺序、§6 基地限伤、§9 胜负；tank.hpp 的 step / legal_commands / turn_text 是权威实现。
//
// 注意：这是"包装层等价"测试，不是强度测试。随机合法命令打出来的对局只用来制造各种边界状态
// （开炮/装填/子弹抵消/拆墙/复活/吃星/终局），不关心谁赢。

#include "../kernel.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

// SplitMix64：固定、可复现的随机数生成器（不依赖标准库实现，跨编译器结果一致）。
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // [0, n) 的均匀随机下标；n ≤ 0 时返回 0（调用方会先报错）。
    int below(int n) { return n > 0 ? int(next() % uint64_t(n)) : 0; }
};

struct Totals {
    long long games = 0;
    long long turns = 0;
    long long legal_checks = 0;      // 每回合每车一次（6/回合）
    long long step_text_checks = 0;  // 每回合一次
    long long state_checks = 0;      // 每回合一次（完整 State 比较）
    long long base_hp_checks = 0;    // 每回合每基地一次（2/回合）
    long long base_hp_drops = 0;     // 其中真的掉血的基地·回合数（证明"限伤"检查不是空跑）
    long long wrapper_checks = 0;    // 每回合对 kernel.hpp 全部转发查询 wrapper 的等价对照（S0 复核 L6）
    long long post_done_checks = 0;  // 每局一次
};

constexpr long long kMaxPrintedFailures = 20;
long long g_failures = 0;

// 统一失败输出：全部计数，只打印前若干条，避免刷屏但不会漏计。
void fail(const char* kind, uint64_t seed, int turn, const std::string& detail) {
    ++g_failures;
    if (g_failures <= kMaxPrintedFailures) {
        std::printf("FAIL [%s] seed=%llu turn=%d %s\n", kind, static_cast<unsigned long long>(seed), turn,
                    detail.c_str());
    } else if (g_failures == kMaxPrintedFailures + 1) {
        std::printf("...（只打印前 %lld 条失败，后面的只计数）\n", kMaxPrintedFailures);
    }
}

// 两个字符串第一处不一致的位置（找不到返回 -1），失败信息里带上一小段上下文。
std::string first_diff(const std::string& a, const std::string& b) {
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    size_t at = 0;
    while (at < n && a[at] == b[at]) ++at;
    if (at == n && a.size() == b.size()) return "（相同）";
    const size_t begin = at > 40 ? at - 40 : 0;
    auto context = [&](const std::string& s) {
        if (at >= s.size()) return std::string("<EOF>");
        const size_t end = at + 80 < s.size() ? at + 80 : s.size();
        return s.substr(begin, end - begin);
    };
    return "a.size=" + std::to_string(a.size()) + " b.size=" + std::to_string(b.size()) +
           " first_diff=" + std::to_string(at) + " a[" + std::to_string(at) + "]=" + context(a) + " b[" +
           std::to_string(at) + "]=" + context(b);
}

// 1 + 3：legal 序列逐车逐条一致。
bool check_legal(const tank::State& s, uint64_t seed, Totals& t) {
    bool ok = true;
    for (int i = 0; i < 6; ++i) {
        tank::Cmd mine[tank::N_CMDS];
        tank::Cmd ref[tank::N_CMDS];
        const int nm = v2::legal(s, i, mine);              // v2 包装层
        const int nr = tank::legal_commands(s, i, ref);    // 官方引擎
        ++t.legal_checks;
        bool same = nm == nr;
        int first_bad = -1;
        for (int k = 0; same && k < nm; ++k) {
            if (mine[k] != ref[k]) {
                same = false;
                first_bad = k;
            }
        }
        if (!same) {
            ok = false;
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "tank=%d seat=%d type=%d v2::legal n=%d tank::legal_commands n=%d first_bad=%d", i, i / 3,
                          i % 3, nm, nr, first_bad);
            fail("legal", seed, s.turn, buf);
        }
    }
    return ok;
}

// 6（S0 复核 L6）：kernel.hpp 的"转发查询"（can_fire / reload_* / bullet_* / respawn_in / tank_at /
// 命令谓词 / cmd_text）全部和官方引擎逐值对照。S1 的六张 ETA 会大量依赖这些 wrapper，先在这里钉住。
void check_wrappers(const tank::State& s, uint64_t seed, Totals& t) {
    char buf[256];
    auto check_eq = [&](const char* what, long long mine, long long ref) {
        ++t.wrapper_checks;
        if (mine != ref) {
            std::snprintf(buf, sizeof buf, "%s：v2=%lld tank=%lld", what, mine, ref);
            fail("wrapper", seed, s.turn, buf);
        }
    };
    for (int i = 0; i < 6; ++i) {
        check_eq("can_fire", v2::can_fire(s, i), tank::can_fire(s, i));
        check_eq("reload_turns", v2::reload_turns(s, i), tank::reload_turns(s, i));
        check_eq("reload_left", v2::reload_left(s, i), tank::reload_left(s, i));
        check_eq("bullet_cap", v2::bullet_cap(s, i), tank::bullet_cap(s, i));
        check_eq("bullets_out", v2::bullets_out(s, i), tank::bullets_out(s, i));
        check_eq("respawn_in", v2::respawn_in(s, i), tank::respawn_in(s, i));
        check_eq("tank_id", v2::tank_id(i / 3, i % 3), tank::tank_id(i / 3, i % 3));
        check_eq("type_of", v2::type_of(i), tank::type_of(i));
        check_eq("seat_of", v2::seat_of(i), tank::seat_of(i));
    }
    for (int c = 0; c < tank::CELLS; ++c) check_eq("tank_at", v2::tank_at(s, c), tank::tank_at(s, c));
    for (int c = 0; c < tank::N_CMDS; ++c) {
        check_eq("is_fire", v2::is_fire(tank::Cmd(c)), tank::is_fire(tank::Cmd(c)));
        check_eq("is_move", v2::is_move(tank::Cmd(c)), tank::is_move(tank::Cmd(c)));
        check_eq("is_move2", v2::is_move2(tank::Cmd(c)), tank::is_move2(tank::Cmd(c)));
        ++t.wrapper_checks;
        const std::string mine = v2::cmd_text(tank::Cmd(c));
        const std::string ref = tank::cmd_text(tank::Cmd(c));
        if (mine != ref) fail("wrapper", seed, s.turn, "cmd_text：" + first_diff(mine, ref));
    }
    ++t.wrapper_checks;
    if (v2::turn_text(s) != tank::turn_text(s)) {
        fail("wrapper", seed, s.turn, "turn_text：" + first_diff(v2::turn_text(s), tank::turn_text(s)));
    }
}

// 2 + 4：同一局面两个副本分别用 wrapper / 引擎结算，比 turn_text、完整 State、基地限伤。
void check_step(const tank::State& before, const tank::Orders& seat0, const tank::Orders& seat1, uint64_t seed,
                Totals& t) {
    tank::State with_wrapper = before;
    tank::State with_engine = before;
    v2::step(with_wrapper, seat0, seat1);
    tank::step(with_engine, seat0, seat1);

    ++t.step_text_checks;
    const std::string text_wrapper = tank::turn_text(with_wrapper);
    const std::string text_engine = tank::turn_text(with_engine);
    if (text_wrapper != text_engine) {
        fail("step_text", seed, before.turn, first_diff(text_wrapper, text_engine));
    }

    ++t.state_checks;
    if (!(with_wrapper == with_engine)) {
        fail("state", seed, before.turn, "v2::step 与 tank::step 的完整 State 不一致");
    }

    // RULES §6：每个基地每回合最多掉 1 血（敌我子弹、两个小步合计）。基地不会回血，所以掉血只能是 0/1。
    const int cap = before.P.base_hit_cap;   // 本届规则是 1；用参数而不是硬编码，换参数时测试仍然成立
    for (int seat = 0; seat < 2; ++seat) {
        ++t.base_hp_checks;
        const int drop_wrapper = int(before.base_hp[seat]) - int(with_wrapper.base_hp[seat]);
        const int drop_engine = int(before.base_hp[seat]) - int(with_engine.base_hp[seat]);
        if (drop_wrapper > 0) ++t.base_hp_drops;
        if (drop_wrapper < 0 || drop_wrapper > cap) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "seat=%d 本回合掉血 %d（规则上限 %d），hp %d→%d，turn_text:\n%s", seat, drop_wrapper, cap,
                          int(before.base_hp[seat]), int(with_wrapper.base_hp[seat]), text_wrapper.c_str());
            fail("base_hp", seed, before.turn, buf);
        }
        if (drop_engine != drop_wrapper) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "seat=%d wrapper 掉血 %d、引擎掉血 %d", seat, drop_wrapper, drop_engine);
            fail("base_hp_copy", seed, before.turn, buf);
        }
    }
}

// 一局随机合法对局。返回结算的回合数。
long long play_one(uint64_t seed, int game_no, Totals& t) {
    tank::State s = tank::make_game(seed, -1);   // style -1 = 按种子轮换（和 arena 默认一致）
    const int style = int(seed % uint64_t(tank::N_STYLES));
    Rng rng(seed ^ 0x0E3779B97F4A7C15ULL);

    long long turns = 0;
    while (!s.done) {
        if (turns > 2 * s.P.max_turns + 8) {   // 安全阀：规则上不会发生，发生了要报出来而不是死循环
            fail("runaway", seed, s.turn, "超过 2*max_turns 还没结束");
            break;
        }
        check_legal(s, seed, t);
        check_wrappers(s, seed, t);

        // 只从合法命令里随机挑（0 号位走 v2::legal 包装层，1 号位走官方 tank::legal_commands）。
        tank::Orders side[2];
        for (int i = 0; i < 6; ++i) {
            tank::Cmd list[tank::N_CMDS];
            const int n = (i < 3) ? v2::legal(s, i, list) : tank::legal_commands(s, i, list);
            if (n <= 0) {
                fail("no_legal", seed, s.turn, "legal 表为空");
                return turns;
            }
            side[i / 3].cmd[i % 3] = list[rng.below(n)];
        }

        check_step(s, side[0], side[1], seed, t);
        s = [&] {
            tank::State next = s;
            v2::step(next, side[0], side[1]);
            return next;
        }();
        ++turns;
    }

    // 5：已结束的局面再 step 不应改变状态（tank.hpp 的 step 开头 `if (s.done) return;`）。
    {
        ++t.post_done_checks;
        tank::State with_wrapper = s;
        tank::State with_engine = s;
        const tank::Orders none;
        v2::step(with_wrapper, none, none);
        tank::step(with_engine, none, none);
        if (!(with_wrapper == s) || !(with_engine == s)) {
            fail("post_done", seed, s.turn, "done 之后 step 改变了状态");
        } else if (tank::turn_text(with_wrapper) != tank::turn_text(with_engine)) {
            fail("post_done", seed, s.turn, "done 之后两个 step 的 turn_text 不一致");
        }
    }

    std::printf("GAME %d seed=%llu style=%d turns=%lld winner=%d reason=%s\n", game_no,
                static_cast<unsigned long long>(seed), style, turns, int(s.winner), tank::reason_text(s).c_str());
    ++t.games;
    t.turns += turns;
    return turns;
}

uint64_t arg_u64(const char* text) { return std::strtoull(text, nullptr, 10); }

}  // namespace

int main(int argc, char** argv) {
    int games = 60;              // 任务要求 ≥ 50
    uint64_t seed = 1001;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--games" && i + 1 < argc) {
            games = int(std::strtol(argv[++i], nullptr, 10));
        } else if (a == "--seed" && i + 1 < argc) {
            seed = arg_u64(argv[++i]);
        } else {
            std::printf("用法：%s [--games N>=50] [--seed S]\n", argv[0]);
            return 2;
        }
    }
    if (games < 1) {
        std::printf("--games 至少为 1\n");
        return 2;
    }
    if (games < 50) {
        std::printf("（警告：任务要求 ≥ 50 局随机合法对局，当前 --games %d）\n", games);
    }

    Totals t;
    std::printf("kernel-test：games=%d seed=%llu–%llu（每局种子逐一打印）\n", games,
                static_cast<unsigned long long>(seed), static_cast<unsigned long long>(seed + uint64_t(games) - 1));
    for (int k = 0; k < games; ++k) play_one(seed + uint64_t(k), k + 1, t);

    const bool ok = g_failures == 0;
    if (ok) {
        std::printf("\nPASS kernel-test：games=%lld turns=%lld legal_checks=%lld step_text_checks=%lld "
                    "state_checks=%lld wrapper_checks=%lld base_hp_checks=%lld base_hp_drops=%lld "
                    "post_done_checks=%lld failures=0\n",
                    t.games, t.turns, t.legal_checks, t.step_text_checks, t.state_checks, t.wrapper_checks,
                    t.base_hp_checks, t.base_hp_drops, t.post_done_checks);
    } else {
        std::printf("\nFAIL kernel-test：failures=%lld（games=%lld turns=%lld legal_checks=%lld "
                    "step_text_checks=%lld state_checks=%lld wrapper_checks=%lld base_hp_checks=%lld "
                    "base_hp_drops=%lld post_done_checks=%lld）\n",
                    g_failures, t.games, t.turns, t.legal_checks, t.step_text_checks, t.state_checks,
                    t.wrapper_checks, t.base_hp_checks, t.base_hp_drops, t.post_done_checks);
    }
    return ok ? 0 : 1;
}
