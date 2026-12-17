// standalone_entry.cpp —— V4 Siamese NNUE + PUCT 单文件投稿入口。
//
// 来源与许可（MIT License）：
//   - 仅依赖官方仓库 tank.hpp（MIT License）、C++20 标准库与编译器 <immintrin.h>；
//   - 分车 PUCT 搜索骨架中有若干短片段沿用官方 tank/tournament/sparring.cpp（MIT）；
//   - 稀疏 NNUE 特征、网络、训练器与权重为本稿独立实现；权重由本稿离线训练导出；
//   - 未内嵌完整官方/社区 bot 源码或权重，没有在线对手预测；完整来源见 NOTES.md。
#include "tank.hpp"
#include "nnue_features.hpp"
#include "v3_weights.hpp"
#include "puct_engine.hpp"

#include <cstdlib>
#include <vector>

namespace v3_app {

struct Runtime {
    v3::NnueNet net;
    v3::PuctEngine eng;
    v3::PuctParams pp;

    static int env_int(const char* name, int def, int lo, int hi) {
        const char* v = std::getenv(name);
        if (!v || !*v) return def;
        int x = std::atoi(v);
        if (x < lo) x = lo;
        if (x > hi) x = hi;
        return x;
    }

    void ensure_loaded() {
        if (net.loaded) return;
        std::vector<uint8_t> blob(v3::WEIGHT_BLOB_BYTES);
        v3::NnueNet::decode_b85(v3::WEIGHT_B85, blob.data(), blob.size());
        net.load_from_blob(blob.data());
    }

    void init(const tank::State&, int) {
        ensure_loaded();
        eng.init();
        pp = v3::PuctParams{};
        pp.fixed_sims = env_int("V3_FIXED_SIMS", 0, 0, 50000);
        pp.max_depth = env_int("V3_MAX_DEPTH", 14, 4, 20);
        pp.c_puct = float(env_int("V3_CPUCT_PM", 850, 200, 3000)) / 1000.0f;
        pp.root_beta = float(env_int("V3_ROOT_BETA_PM", 2200, 0, 6000)) / 1000.0f;
    }

    tank::Orders decide(const tank::State& s, int me) {
        ensure_loaded();
        return eng.search(s, me, net, pp);
    }
};

inline Runtime& rt() {
    static Runtime r;
    return r;
}

}  // namespace v3_app

void init(const tank::State& s, int me) { v3_app::rt().init(s, me); }

tank::Orders decide(const tank::State& s, int me) { return v3_app::rt().decide(s, me); }
