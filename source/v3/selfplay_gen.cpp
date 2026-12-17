// selfplay_gen.cpp —— 16 线程 C++ 预算匹配自对弈数据生成器（记录精确 State、执行命令、真实胜负与根 PUCT 访问分布 pi）。
// 编译：g++ -std=c++20 -O3 -march=native -static -I tank/workspace -I tank/workspace/dev/v3 tank/workspace/dev/v3/selfplay_gen.cpp -o tank/workspace/dev/v3/build/selfplay_gen.exe
#include "tank.hpp"
#include "nnue_features.hpp"
#include "v3_weights.hpp"
#include "puct_engine.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace v3;

#pragma pack(push, 1)
struct RawRec {
    int16_t turn;
    int8_t winner;
    uint8_t star_mask;
    int16_t base_hp[2];
    int16_t kills[2];
    int16_t stars_eaten[2];
    int16_t base_dmg[2];
    int8_t bases[2][2];
    int8_t spawns[6][2];
    int8_t supply[3][2];
    uint8_t map[225];
    int8_t tank_arr[6][8];
    int8_t bullet_arr[24][5];
    uint8_t act[6];
    float weight;
};
struct SelfPlayRecV2 {
    RawRec base;
    uint8_t pi_q[6][25];
    int16_t q_root_q;
};
#pragma pack(pop)

static RawRec pack_state(const tank::State& s, const tank::Orders& o0, const tank::Orders& o1) {
    RawRec r{};
    r.turn = s.turn;
    r.winner = -1;
    r.star_mask = s.star_mask;
    for (int i = 0; i < 2; ++i) {
        r.base_hp[i] = s.base_hp[i];
        r.kills[i] = s.kills[i];
        r.stars_eaten[i] = s.stars_eaten[i];
        r.base_dmg[i] = s.base_dmg[i];
        r.bases[i][0] = int8_t(tank::cell_x(s.base_pos[i]));
        r.bases[i][1] = int8_t(tank::cell_y(s.base_pos[i]));
    }
    for (int k = 0; k < 6; ++k) {
        r.spawns[k][0] = int8_t(tank::cell_x(s.spawn[k]));
        r.spawns[k][1] = int8_t(tank::cell_y(s.spawn[k]));
    }
    for (int k = 0; k < 3; ++k) {
        if (k < s.n_supply) {
            r.supply[k][0] = int8_t(tank::cell_x(s.supply[k]));
            r.supply[k][1] = int8_t(tank::cell_y(s.supply[k]));
        } else {
            r.supply[k][0] = r.supply[k][1] = -1;
        }
    }
    for (int y = 0; y < 15; ++y)
        for (int x = 0; x < 15; ++x)
            r.map[y * 15 + x] = s.grid[tank::cell_of(x, y)];
    for (int k = 0; k < 6; ++k) {
        const tank::Tank& t = s.tank[k];
        if (t.alive) {
            r.tank_arr[k][0] = int8_t(tank::cell_x(t.pos));
            r.tank_arr[k][1] = int8_t(tank::cell_y(t.pos));
            r.tank_arr[k][2] = int8_t(t.hp);
            r.tank_arr[k][3] = int8_t(t.level);
            r.tank_arr[k][4] = 1;
            r.tank_arr[k][5] = 0;
            r.tank_arr[k][6] = int8_t(tank::reload_left(s, k));
            r.tank_arr[k][7] = int8_t(tank::bullets_out(s, k));
        } else {
            r.tank_arr[k][0] = r.tank_arr[k][1] = -1;
            r.tank_arr[k][2] = 0;
            r.tank_arr[k][3] = 0;
            r.tank_arr[k][4] = 0;
            r.tank_arr[k][5] = int8_t(tank::respawn_in(s, k));
            r.tank_arr[k][6] = 0;
            r.tank_arr[k][7] = int8_t(tank::bullets_out(s, k));
        }
    }
    std::memset(r.bullet_arr, -1, sizeof(r.bullet_arr));
    for (int b = 0; b < s.n_bullets && b < 24; ++b) {
        const tank::Bullet& bl = s.bullet[b];
        r.bullet_arr[b][0] = int8_t(tank::cell_x(bl.pos));
        r.bullet_arr[b][1] = int8_t(tank::cell_y(bl.pos));
        r.bullet_arr[b][2] = bl.dir;
        r.bullet_arr[b][3] = bl.owner;
        r.bullet_arr[b][4] = bl.steel ? 1 : 0;
    }
    for (int t = 0; t < 3; ++t) {
        r.act[t] = o0.cmd[t];
        r.act[3 + t] = o1.cmd[t];
    }
    r.weight = 1.0f;
    return r;
}

static tank::Cmd sample_from_pi(const float pi[25], std::mt19937& rng, float power) {
    float w[25], sum = 0.0f;
    for (int c = 0; c < 25; ++c) {
        w[c] = (pi[c] > 1e-6f) ? std::pow(pi[c], power) : 0.0f;
        sum += w[c];
    }
    if (sum <= 0.0f) return tank::STAY;
    std::uniform_real_distribution<float> dist(0.0f, sum);
    float u = dist(rng), acc = 0.0f;
    for (int c = 0; c < 25; ++c) {
        if (w[c] <= 0.0f) continue;
        acc += w[c];
        if (acc >= u) return tank::Cmd(c);
    }
    return tank::STAY;
}

int main(int argc, char** argv) {
    int games = 1200;
    int start_seed = 60001;
    int sims = 1800;
    int n_threads = std::max(1, int(std::thread::hardware_concurrency()));
    std::string out_path = "tank/train/data/v3-bin/selfplay_gen1.bin";
    float nn_val_w = 0.45f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() { return std::string(argv[++i]); };
        if (a == "--games") games = std::stoi(nxt());
        else if (a == "--seed") start_seed = std::stoi(nxt());
        else if (a == "--sims") sims = std::stoi(nxt());
        else if (a == "--threads") n_threads = std::stoi(nxt());
        else if (a == "--out") out_path = nxt();
        else if (a == "--nn-w") nn_val_w = std::stof(nxt());
    }

    NnueNet net;
    std::vector<uint8_t> blob(WEIGHT_BLOB_BYTES);
    NnueNet::decode_b85(WEIGHT_B85, blob.data(), blob.size());
    net.load_from_blob(blob.data());

    std::ofstream out_file(out_path, std::ios::binary);
    if (!out_file) {
        std::fprintf(stderr, "Cannot open output %s\n", out_path.c_str());
        return 1;
    }

    std::atomic<int> next_game{0};
    std::atomic<int> done_games{0};
    std::atomic<long long> total_samples{0};
    std::mutex file_mtx;
    auto t0 = std::chrono::steady_clock::now();

    std::printf("Generating %d selfplay games (seeds %d.., sims=%d, nn_w=%.2f, threads=%d) -> %s\n",
                games, start_seed, sims, nn_val_w, n_threads, out_path.c_str());
    std::fflush(stdout);

    std::vector<std::thread> workers;
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            PuctEngine eng;
            eng.init();
            PuctParams pp;
            pp.fixed_sims = sims;
            pp.nn_val_w = nn_val_w;
            pp.c_puct = 1.25f;
            pp.root_beta = 0.0f;
            pp.root_uni = 0.04f;
            std::mt19937 rng(uint32_t(20261217u + tid * 7919u + start_seed));
            std::vector<SelfPlayRecV2> buf;
            buf.reserve(160);

            for (;;) {
                const int g = next_game.fetch_add(1);
                if (g >= games) break;
                const int seed = start_seed + g;
                tank::State s = tank::make_game(uint64_t(seed), -1);
                buf.clear();

                while (!s.done && s.turn < s.P.max_turns) {
                    float pi[6][25];
                    // 共享一次对称 6 车 PUCT 搜索，同时得到双方 6 车的根访问分布与最优招！
                    tank::Orders o0 = eng.search(s, 0, net, pp, pi);
                    tank::Orders o1;
                    for (int t = 0; t < 3; ++t) {
                        if (!s.tank[3 + t].alive) continue;
                        int best = 0;
                        for (int c = 1; c < 25; ++c)
                            if (pi[3 + t][c] > pi[3 + t][best]) best = c;
                        o1.cmd[t] = tank::Cmd(best);
                    }
                    // 前 8 回合按温度轻度采样增加开局多样性
                    if (s.turn < 8) {
                        const float pwr = (s.turn < 4) ? 1.5f : 2.5f;
                        for (int t = 0; t < 3; ++t) {
                            if (s.tank[t].alive) o0.cmd[t] = sample_from_pi(pi[t], rng, pwr);
                            if (s.tank[3 + t].alive) o1.cmd[t] = sample_from_pi(pi[3 + t], rng, pwr);
                        }
                    }

                    SelfPlayRecV2 sr{};
                    sr.base = pack_state(s, o0, o1);
                    for (int k = 0; k < 6; ++k) {
                        for (int c = 0; c < 25; ++c) {
                            int q = int(std::lround(pi[k][c] * 255.0f));
                            if (q < 0) q = 0;
                            if (q > 255) q = 255;
                            sr.pi_q[k][c] = uint8_t(q);
                        }
                    }
                    sr.q_root_q = int16_t(std::clamp<long>(std::lround(eng.last_root_q0 * 10000.0f), -10000L, 10000L));
                    buf.push_back(sr);
                    tank::step(s, o0, o1);
                }

                const int8_t win = s.done ? s.winner : int8_t(-1);
                for (auto& sr : buf) sr.base.winner = win;

                {
                    std::lock_guard<std::mutex> lk(file_mtx);
                    out_file.write(reinterpret_cast<const char*>(buf.data()),
                                   std::streamsize(buf.size() * sizeof(SelfPlayRecV2)));
                }
                total_samples.fetch_add(static_cast<long long>(buf.size()));
                const int dg = done_games.fetch_add(1) + 1;
                if (dg % 100 == 0 || dg == games) {
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("  [%4d/%4d] samples=%lld elapsed=%.1fs (%.1f games/s)\n",
                                dg, games, total_samples.load(), el, double(dg) / std::max(0.1, el));
                    std::fflush(stdout);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    out_file.close();
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Done: %d games, %lld samples in %.1fs\n", games, total_samples.load(), el);
    return 0;
}
