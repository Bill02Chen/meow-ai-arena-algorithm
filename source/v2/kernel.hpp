// kernel.hpp —— v2 内核层：官方 tank.hpp 的薄封装。
//
// 规则/状态/结算一律来自官方引擎（tank.hpp），这一层不复制任何规则，只做：
//   * 类型别名（State/Orders/Cmd/Cell/EventLog）；
//   * 把常用入口收成 v2:: 命名空间，方便上层只依赖 kernel，不直接散落 tank:: 调用；
//   * 给测试留一个"wrapper 必须与引擎逐字一致"的替换点。
//
// 依赖方向：kernel 不依赖 features/value/candidates/decision（只被它们依赖）。
// 改动纪律：这一层只允许"转发"，不允许出现规则判断（`if (base_hp ...)` 这类逻辑）。
#pragma once

#include "tank.hpp"

#include <string>

namespace v2 {

using tank::BUDGET_CPU;
using tank::BUDGET_FIRST_MS;
using tank::BUDGET_TURN_MS;
using tank::Bullet;
using tank::Cell;
using tank::Cmd;
using tank::Event;
using tank::EventLog;
using tank::N_CMDS;
using tank::Orders;
using tank::State;
using tank::Tank;

// ---- 查询（全部转发）----
inline int legal(const State& s, int tank_id, Cmd* out) { return tank::legal_commands(s, tank_id, out); }
inline bool can_fire(const State& s, int tank_id) { return tank::can_fire(s, tank_id); }
inline int tank_at(const State& s, int cell) { return tank::tank_at(s, cell); }
inline int tank_id(int me, int type) { return tank::tank_id(me, type); }
inline int type_of(int tank_id) { return tank_id % 3; }
inline int seat_of(int tank_id) { return tank_id / 3; }
inline int respawn_in(const State& s, int tank_id) { return tank::respawn_in(s, tank_id); }
inline int bullet_cap(const State& s, int tank_id) { return tank::bullet_cap(s, tank_id); }
inline int reload_turns(const State& s, int tank_id) { return tank::reload_turns(s, tank_id); }
inline int reload_left(const State& s, int tank_id) { return tank::reload_left(s, tank_id); }
inline int bullets_out(const State& s, int tank_id) { return tank::bullets_out(s, tank_id); }
inline bool is_fire(Cmd c) { return tank::is_fire(c); }
inline bool is_move(Cmd c) { return tank::is_move(c); }
inline bool is_move2(Cmd c) { return tank::is_move2(c); }
inline std::string cmd_text(Cmd c) { return tank::cmd_text(c); }
inline std::string turn_text(const State& s) { return tank::turn_text(s); }

// ---- 结算（唯一入口）----
// 所有前推都必须经过这里；测试会用它和 tank::step 逐状态比对。
inline void step(State& s, const Orders& a, const Orders& b, EventLog* log = nullptr) {
    tank::step(s, a, b, log);
}

}  // namespace v2
