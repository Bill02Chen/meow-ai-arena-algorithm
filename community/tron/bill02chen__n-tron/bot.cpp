// 光轮对战（Tron）bot —— N-Tron
//
// 策略概要：
//   * 1v1（count == 1 且存活 2 人）：沿用本仓库 D-Tron 的 Race / DuelField /
//     Chambers / PathPlanner（无重复代码副本，无分支开销与阈值漂移）。
//   * 多人局（Crowd / Territory）：
//     - 二部闭包连通分量（bipartite-closure compMask）保证 compMask 与
//       disconnectedMask 之间无任何桥接边；不连通存活对手使用根节点估算的
//       staticLife - ply，仅在全盘只剩自己时返回终局胜。
//     - 预测层（forecasts）使用精确的双最近源多源 BFS + 按三角不等式剪枝的逐方向 BFS，
//       与全盘 BFS 数学等价；配合 32768 项 Zobrist 叶子缓存供迭代加深复用。
//     - 根节点在 gap2 <= 6 时联合展开 rival2（每分支重置 baseDir），并用统一的
//       rivalLosesTurn 过滤非反杀自杀应手（保留本回合抢格击杀）；加强 ply=1/2 危险惩罚。
//     - Territory 估值增加紧致度奖励（excessLinks/24）、多对手交叉与边界暴露惩罚，
//       并下调额外单对手压制权重（/4）。
//   * 完全隔离（无对手可达）：沿用本仓库 D-Tron 的 Chambers 与 PathPlanner（保留
//     20 / 15 / 14 / 12.5ms 安全收官余量）。
//   * 所有决策均按 CPU 预算检查点收手并保证合法兜底，首回合单独设上限。
//
// 来源与致谢：
//   * 骨架与 Race / Crowd / Territory / PathPlanner 来自社区 bot
//     Naihe0 的 cutline（MIT），本文件在其基础上修改。
//   * 1v1 核心 Race / DuelField / Chambers / PathPlanner 沿用本仓库 D-Tron 的实现。
//   * 评估与预测思路参考了主办方 sparring_hard 与参考选手 AstraUF（GPT-6 Astra）；
//     多人局改进基于通用 Tron 博弈论、图拓扑分析与自身对局复盘，未使用任何对手源码。
#include "tron.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int side = tron::MAXW + 2;
constexpr int cells = side * side;
constexpr int inf = 30000;
constexpr int victory = 20000;

struct Board {
    int step[4], size, seats, me, turn;
    bool open[cells]{};
    std::array<int, tron::MAXN> heads{};

    explicit Board(const tron::State& s)
        : size((s.W + 2) * (s.H + 2)), seats(s.N), me(s.me), turn(s.turn) {
        const int stride = s.W + 2;
        step[0] = -stride;
        step[1] = 1;
        step[2] = stride;
        step[3] = -1;
        for (int y = 0; y < s.H; ++y)
            for (int x = 0; x < s.W; ++x)
                open[(y + 1) * stride + x + 1] = s.cell[y][x] == tron::EMPTY;
        for (int k = 0; k < seats; ++k)
            if (s.alive[k]) heads[k] = (s.y[k] + 1) * stride + s.x[k] + 1;
    }

    int degree(int p) const {
        return open[p + step[0]] + open[p + step[1]] + open[p + step[2]] + open[p + step[3]];
    }
    int priority(int k, int time) const {
        return (k + seats - time % seats) % seats;
    }
};

using Distances = std::array<short, cells>;

void distances(const Board& b, const int* sources, int n, Distances& ds) {
    std::fill_n(ds.begin(), b.size, short(inf));
    short queue[cells];
    int tail = 0;
    for (int i = 0; i < n; ++i) {
        int p = sources[i];
        if (p) {
            ds[p] = 0;
            queue[tail++] = short(p);
        }
    }
    for (int front = 0; front < tail; ++front) {
        const int p = queue[front];
        const short next = short(ds[p] + 1);
        for (int d : b.step) {
            const int q = p + d;
            if (b.open[q] && ds[q] == inf) {
                ds[q] = next;
                queue[tail++] = short(q);
            }
        }
    }
}

// Removing a cut vertex makes its branches mutually exclusive for a simple path.
// On the block-cut tree a trail can use one chain of blocks from its starting head.
struct Chambers {
    const Board& b;
    const Distances& us;
    const Distances& them;
    short seen[cells], low[cells], stack[cells];
    int branch[cells];
    int top = 0, number = 0, area = 0, start = 0;
    bool alone;

    Chambers(const Board& board, const Distances& mine, const Distances& others, bool isolated)
        : b(board), us(mine), them(others), alone(isolated) {
        std::fill_n(seen, b.size, short(0));
    }

    int weight(int p) const {
        if (alone || us[p] < them[p]) return 4;
        return 2;
    }

    void visit(int p, int parent) {
        seen[p] = low[p] = short(++number);
        stack[top++] = short(p);
        branch[p] = 0;
        for (int d : b.step) {
            const int q = p + d;
            if (q == parent || (!b.open[q] && q != start) || (!alone && us[q] > them[q])) continue;
            if (seen[q]) {
                low[p] = std::min(low[p], seen[q]);
                continue;
            }
            visit(q, p);
            low[p] = std::min(low[p], low[q]);
            if (low[q] < seen[p]) continue;
            int colors[2]{}, tail = 0, v;
            do {
                v = stack[--top];
                colors[v & 1] += weight(v);
                tail = std::max(tail, branch[v]);
            } while (v != q);
            area += colors[0] + colors[1];
            // Every grid path alternates colors. One extra square can be an endpoint.
            int room = std::min(colors[0] + colors[1], 2 * std::min(colors[0], colors[1]) + 4);
            branch[p] = std::max(branch[p], room + tail);
        }
    }

    int value(int root) {
        start = root;
        visit(root, 0);
        return branch[root];
    }
};

int passage(const Board& b, const Distances& ds, int p) {
    int answer = inf;
    for (int d : b.step)
        if (b.open[p+d]) answer = std::min(answer, int(ds[p+d]) + 1);
    return answer;
}

struct DuelField {
    const Board& board;
    int nextTime, opponent;
    signed char owner[cells]{}, weight[cells]{};
    short distance[cells], queue[cells], order[cells]{}, low[cells], stack[cells];
    short continuation[cells];
    int top = 0, serial = 0;
    int total[2]{}, links[2]{}, oneWay[2]{};
    bool joined = false;

    DuelField(const Board& b, int a, int e, int other, int time)
        : board(b), nextTime(time), opponent(other) {
        std::fill_n(distance, b.size, short(inf));
        queue[0] = short(a);
        queue[1] = short(e);
        distance[a] = distance[e] = 0;
        owner[e] = 1;
        int count = 2, start = 0;
        unsigned char tieWinner[tron::MAXN];
        for (int i = 0; i < b.seats; ++i)
            tieWinner[i] = b.priority(b.me, i) > b.priority(other, i);
        int priorityTurn = time % b.seats;
        while (start < count) {
            const int end = count;
            for (; start < end; ++start) {
                int p = queue[start], k = owner[p], depth = distance[p] + 1;
                for (int d : b.step) {
                    int q = p + d;
                    if (!b.open[q]) continue;
                    if (distance[q] == inf) {
                        distance[q] = short(depth);
                        owner[q] = (signed char)k;
                        weight[q] = 4;
                        queue[count++] = short(q);
                    } else if (owner[q] != k) {
                        joined = true;
                        if (distance[q] == depth) {
                            owner[q] = (signed char)tieWinner[priorityTurn];
                            weight[q] = 3;
                        }
                    }
                }
            }
            priorityTurn = (priorityTurn + 1) % b.seats;
        }
    }

    void cut(int p, int parent, int k, int root) {
        order[p] = low[p] = short(++serial);
        continuation[p] = 0;
        stack[top++] = short(p);
        int degree = 0;
        for (int d : board.step) {
            const int q = p + d;
            if ((!board.open[q] && q != root) || owner[q] != k) continue;
            ++degree;
            if (q == parent) continue;
            if (order[q]) {
                low[p] = std::min(low[p], order[q]);
                continue;
            }
            cut(q, p, k, root);
            low[p] = std::min(low[p], low[q]);
            if (low[q] < order[p]) continue;
            int colors[2]{}, extension = 0, v;
            do {
                v = stack[--top];
                colors[v&1] += weight[v];
                extension = std::max(extension, int(continuation[v]));
            } while (v != q);
            int area = colors[0]+colors[1];
            total[k] += area;
            int cap = std::min(area, 2 * std::min(colors[0],colors[1]) + 4);
            continuation[p] = short(std::max(int(continuation[p]), cap+extension));
        }
        links[k] += degree;
        oneWay[k] += degree == 1;
    }

    int score(int a, int e) {
        cut(a, 0, 0, a);
        cut(e, 0, 1, e);
        int strength[2];
        for (int k = 0; k < 2; ++k) {
            const int root = k == 0 ? a : e;
            strength[k] = 9*continuation[root] + 2*total[k] + links[k] - 4*oneWay[k];
        }
        int edge = strength[0]-strength[1];
        int denominator = 160 + (strength[0]+strength[1])/5;
        int score = 520*edge / denominator;
        if (!joined) {
            score += 25;
            if (score > 35) score += 270;
            if (score < -35) score -= 270;
        }
        return score + 3*(board.degree(a)-board.degree(e));
    }
};

std::uint64_t scramble(std::uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct CachedRace {
    std::uint64_t key;
    short value;
    signed char depth, flag, own, enemy;
};

struct CachedField {
    std::uint64_t key;
    short value;
    bool split;
};

struct Race {
    Board& b;
    int other, work = 0, nodes = 0, limit;
    bool stopped = false;
    int rootTurn = 0;
    static constexpr int cacheMask = 65535;
    inline static std::array<CachedRace, cacheMask+1> games{};
    inline static std::array<CachedField, cacheMask+1> fields{};
    inline static std::uint64_t occupy[cells], selfHead[cells], enemyHead[cells];
    inline static bool initialized = false;
    std::uint64_t base = 0;
    int answer = 0;

    Race(Board& board, int opponent) : b(board), other(opponent) {
        if (!initialized) {
            for (int i = 0; i < cells; ++i) {
                occupy[i] = scramble(1+i);
                selfHead[i] = scramble(4096+i);
                enemyHead[i] = scramble(8192+i);
            }
            initialized = true;
        }
        for (int p = 0; p < b.size; ++p) if (!b.open[p]) base ^= occupy[p];
        base ^= scramble(16384 + 512*b.seats + 16*b.me + other);
        limit = b.turn == 0 ? 36000 : 12000;
        rootTurn = b.turn;
    }

    int estimated(int a, int e, int time, std::uint64_t key) {
        auto& cached = fields[key & cacheMask];
        if (cached.key == key) return cached.value;
        DuelField board(b, a, e, other, time);
        int value = board.score(a,e);
        cached = {key, short(value), !board.joined};
        if (++work >= limit) stopped = true;
        return value;
    }

    void order(int p, int target, int hint, int result[4]) const {
        int value[4];
        const int stride = b.step[2];
        for (int d=0; d<4; ++d) {
            result[d]=d;
            int q=p+b.step[d];
            if (!b.open[q]) value[d] = -1000;
            else {
                int gap=std::abs(q/stride-target/stride)+std::abs(q%stride-target%stride);
                value[d] = (d==hint ? 200 : 0) - 3*gap + std::min(2,b.degree(q));
            }
        }
        for(int i=1;i<4;++i)
            for(int j=i;j>0 && value[result[j]]>value[result[j-1]];--j)
                std::swap(result[j],result[j-1]);
    }

    int search(int a, int e, int time, int depth, int alpha, int beta, std::uint64_t occupied, bool root) {
        if ((++nodes & 63) == 0 &&
            (tron::budget_left() < 12 || (rootTurn == 0 && tron::budget_used() > 400))) {
            stopped = true;
            return 0;
        }
        int na=b.degree(a), ne=b.degree(e);
        if (!na || !ne) return na==ne ? 0 : na ? victory-time : time-victory;
        std::uint64_t key=occupied^selfHead[a]^enemyHead[e]^scramble(24000+time);
        if (!depth) return estimated(a,e,time,key);
        auto& previous=games[key&cacheMask];
        int hintA=-1, hintE=-1;
        if(previous.key==key) {
            hintA=previous.own; hintE=previous.enemy;
            if(previous.depth>=depth) {
                int saved=previous.value;
                if(previous.flag==0 || (previous.flag==1 && saved>=beta) || (previous.flag==-1 && saved<=alpha)) {
                    if(root) answer=hintA;
                    return saved;
                }
            }
        }
        auto& leaf=fields[key&cacheMask];
        if(!root && leaf.key==key && leaf.split) return leaf.value;
        int first[4], second[4]; order(a,e,hintA,first); order(e,a,hintE,second);
        int best=-victory-1,bestA=first[0],bestE=second[0];
        const int initialAlpha=alpha;
        for(int da:first) {
            const int x=a+b.step[da];
            if(!b.open[x]) continue;
            int worst=victory+1, reply=second[0];
            for(int de:second) {
                const int y=e+b.step[de];
                if(!b.open[y]) continue;
                int outcome;
                if(x==y) outcome=b.priority(b.me,time)<b.priority(other,time) ? victory-time : time-victory;
                else {
                    b.open[x]=b.open[y]=false;
                    outcome=search(x,y,time+1,depth-1,std::max(alpha,best),std::min(beta,worst),occupied^occupy[x]^occupy[y],false);
                    b.open[x]=b.open[y]=true;
                    if(stopped) return 0;
                }
                if(outcome<worst) { worst=outcome; reply=de; }
                if(worst<=std::max(alpha,best)) break;
            }
            if(worst>best) {
                best=worst; bestA=da; bestE=reply;
                if(best>=beta) break;
            }
        }
        signed char flag = best<=initialAlpha ? -1 : best>=beta ? 1 : 0;
        previous={key,short(best),(signed char)depth,flag,(signed char)bestA,(signed char)bestE};
        if(root) answer=bestA;
        return best;
    }

    int move() {
        int choice=0;
        for (int d=0; d<4; ++d)
            if (b.open[b.heads[b.me]+b.step[d]]) { choice=d; break; }
        for(int depth=1; depth<=18; ++depth) {
            int value=search(b.heads[b.me],b.heads[other],b.turn,depth,-victory-1,victory+1,base,true);
            if(stopped) break;
            choice=answer;
            if(std::abs(value)>victory-2000 || tron::budget_left()<17) break;
        }
        return choice;
    }
};

constexpr int forecastSteps = 6;
using Heads = std::array<int, tron::MAXN>;
using Directions = std::array<int, tron::MAXN>;
using Preferences = std::array<std::array<int, 4>, tron::MAXN>;

struct Territory {
    const Board& b;
    short tick[cells], queue[cells], disc[cells], low[cells], stack[cells], downstream[cells];
    signed char owner[cells], mass[cells];
    int length[tron::MAXN]{}, reach[tron::MAXN]{}, fringe[tron::MAXN]{};
    int cellCount[tron::MAXN]{}, links[tron::MAXN]{}, touchMask[tron::MAXN]{}, frontierEdges[tron::MAXN]{};
    int serial = 0, top = 0;
    int activeMask;

    explicit Territory(const Board& board, int mask = -1)
        : b(board), activeMask(mask < 0 ? ((1 << board.seats) - 1) : mask) {
        std::fill_n(tick, b.size, short(-1));
        std::fill_n(disc, b.size, short(0));
        int head = 0, tail = 0;
        for (int k = 0; k < b.seats; ++k) if (((activeMask >> k) & 1) && b.heads[k]) {
            int p = b.heads[k];
            queue[tail++] = short(p); tick[p] = 0; owner[p] = (signed char)k; mass[p] = 0;
        }
        int priority = b.turn % b.seats;
        for (int depth = 1; head < tail; ++depth) {
            int end = tail;
            for (; head < end; ++head) {
                const int p = queue[head], k = owner[p];
                for (int offset : b.step) {
                    const int q = p + offset;
                    if (!b.open[q]) continue;
                    if (tick[q] < 0) {
                        queue[tail++] = short(q); tick[q] = short(depth);
                        owner[q] = (signed char)k; mass[q] = 4;
                    } else if (tick[q] == depth && k != owner[q]) {
                        int incumbent = owner[q];
                        int ourPriority = k >= priority ? k - priority : k + b.seats - priority;
                        int theirPriority = incumbent >= priority ? incumbent - priority : incumbent + b.seats - priority;
                        if (ourPriority < theirPriority) owner[q] = (signed char)k;
                        mass[q] = 3;
                    }
                }
            }
            if (++priority == b.seats) priority = 0;
        }
        for (int k = 0; k < b.seats; ++k) if (((activeMask >> k) & 1) && b.heads[k]) {
            visit(b.heads[k], 0, k);
            length[k] = downstream[b.heads[k]];
        }
    }

    void visit(int p, int parent, int k) {
        disc[p] = low[p] = short(++serial);
        stack[top++] = short(p); downstream[p] = 0;
        int ownNeighbors = 0;
        for (int offset : b.step) {
            int q = p + offset;
            if (!b.open[q] && q != b.heads[k]) {
                if (tick[q] >= 0 && owner[q] >= 0 && owner[q] != k && q == b.heads[owner[q]]) {
                    touchMask[k] |= (1 << owner[q]);
                    ++frontierEdges[k];
                }
                continue;
            }
            if (owner[q] != k) {
                if (tick[q] >= 0 && owner[q] >= 0) {
                    touchMask[k] |= (1 << owner[q]);
                    ++frontierEdges[k];
                }
                continue;
            }
            ++ownNeighbors;
            if (q == parent) continue;
            if (disc[q]) { low[p] = std::min(low[p], disc[q]); continue; }
            visit(q, p, k);
            low[p] = std::min(low[p], low[q]);
            if (low[q] < disc[p]) continue;
            int colors[2]{}, extension = 0, v;
            do {
                v = stack[--top];
                colors[v & 1] += mass[v];
                extension = std::max(extension, int(downstream[v]));
            } while (v != q);
            const int area = colors[0] + colors[1];
            reach[k] += area;
            const int space = std::min(area, 2 * std::min(colors[0], colors[1]) + 4);
            downstream[p] = short(std::max(int(downstream[p]), space + extension));
        }
        fringe[k] += ownNeighbors <= 1;
        links[k] += ownNeighbors;
        if (p != b.heads[k]) ++cellCount[k];
    }

    int lifespan(int k) const {
        if (!b.heads[k]) return 0;
        return std::max(0, (8 * length[k] + 2 * reach[k]) / 40 - fringe[k] / 5 + std::max(0, links[k] - 2 * cellCount[k]) / 24);
    }

    int score(int rival, int disconnectedMask, const int* staticLife, int ply) const {
        int me = b.me;
        const int ours = lifespan(me);
        int points = 0;

        for (int k = 0; k < b.seats; ++k) if (k != me) {
            int theirs;
            if ((activeMask >> k) & 1) {
                if (!b.heads[k]) { points += 200; continue; }
                theirs = lifespan(k);
            } else if ((disconnectedMask >> k) & 1) {
                if (ply > 0 && staticLife[k] - ply <= 0) { points += 200; continue; }
                theirs = std::max(0, staticLife[k] - ply);
            } else {
                points += 200;
                continue;
            }

            int gap = ours - theirs;
            points += 100 + 100 * gap / (std::abs(gap) + 12 + (ours + theirs) / 8);
        }
        int adj = 0;
        if (touchMask[me] != 0) {
            int wt = (b.seats > 4) ? 12 : 16;
            int wf = (b.seats > 4) ? 3 : 4;
            int threats = std::popcount(unsigned(touchMask[me]));
            adj -= wt * std::max(0, threats - 1) + (wf * frontierEdges[me]) / 4;
        }
        int rivalLife = (rival >= 0 && ((activeMask >> rival) & 1)) ? lifespan(rival) : 0;
        int rivPen = std::min(rivalLife, 250) / 4;
        return 3 * std::min(ours, 400) + (8 * points) / (b.seats - 1)
               - rivPen + 2 * b.degree(b.heads[me]) + adj;
    }
};

struct CrowdCacheEntry {
    std::uint64_t key;
    int value;
};

struct Crowd {
    Board& b;
    int rival = -1, rival2 = -1, gap = inf, gap2 = inf, maxDepth = 0, work = 0, nodes = 0, ceiling, answer = 0;
    bool stopped = false;
    int rootTurn = 0;
    int compMask = 0, disconnectedMask = 0, disconnectedAlive = 0;
    int staticLife[tron::MAXN]{};
    Preferences prediction[forecastSteps]{};

    static constexpr int leafMask = 32767;
    inline static std::array<CrowdCacheEntry, leafMask + 1> leafCache{};
    inline static std::uint64_t occZ[cells], headZ[tron::MAXN][cells], turnZ[forecastSteps + 4], rivZ[tron::MAXN + 2];
    inline static bool zInit = false;
    std::uint64_t occHash = 0;

    explicit Crowd(Board& board) : b(board), ceiling(board.seats > 4 ? 400 : 3000) {
        if (!zInit) {
            std::uint64_t s = 100003;
            for (int i = 0; i < cells; ++i) occZ[i] = scramble(s++);
            for (int k = 0; k < tron::MAXN; ++k)
                for (int i = 0; i < cells; ++i) headZ[k][i] = scramble(s++);
            for (int t = 0; t < forecastSteps + 4; ++t) turnZ[t] = scramble(s++);
            for (int r = 0; r < tron::MAXN + 2; ++r) rivZ[r] = scramble(s++);
            zInit = true;
        }
        rootTurn = b.turn;
        occHash = scramble(700001ULL + 1024ULL * b.seats + 32ULL * b.me + std::uint64_t(rootTurn));
        for (int p = 0; p < b.size; ++p) if (!b.open[p]) occHash ^= occZ[p];
        const int self = b.heads[b.me];
        Distances walk;
        distances(b, &self, 1, walk);
        for (int k = 0; k < b.seats; ++k) if (k != b.me && b.heads[k]) {
            int distance = passage(b, walk, b.heads[k]);
            if (distance < gap) { gap2 = gap; rival2 = rival; gap = distance; rival = k; }
            else if (distance < gap2) { gap2 = distance; rival2 = k; }
        }
        // Bipartite closure over (open cells <-> alive heads) guarantees zero bridge edges
        // between compMask and disconnectedMask in both forecasts() and Territory().
        static signed char headOwner[cells];
        static unsigned char seen[cells];
        static short bfsQ[cells];
        std::fill_n(headOwner, b.size, (signed char)-1);
        std::fill_n(seen, b.size, (unsigned char)0);
        for (int k = 0; k < b.seats; ++k) if (b.heads[k]) headOwner[b.heads[k]] = (signed char)k;
        compMask = 1 << b.me;
        seen[self] = 1;
        int qh = 0, qt = 0;
        bfsQ[qt++] = short(self);
        while (qh < qt) {
            const int cur = bfsQ[qh++];
            for (int off : b.step) {
                const int nxt = cur + off;
                if (b.open[nxt]) {
                    if (!seen[nxt]) { seen[nxt] = 1; bfsQ[qt++] = short(nxt); }
                } else if (headOwner[nxt] >= 0) {
                    const int k = headOwner[nxt];
                    if (!((compMask >> k) & 1)) {
                        compMask |= 1 << k;
                        if (!seen[nxt]) { seen[nxt] = 1; bfsQ[qt++] = short(nxt); }
                    }
                }
            }
        }
        for (int k = 0; k < b.seats; ++k) if (k != b.me && b.heads[k] && !((compMask >> k) & 1)) {
            disconnectedMask |= 1 << k;
            ++disconnectedAlive;
        }
        if (disconnectedAlive > 0) {
            Territory rootTerr(b);
            for (int k = 0; k < b.seats; ++k)
                if ((disconnectedMask >> k) & 1) staticLife[k] = rootTerr.lifespan(k);
        }
        if (b.turn == 0) ceiling *= 4;
    }

    // Exact 2-closest-source BFS + triangle-inequality pruned per-direction BFS.
    // Because compMask is closed under head bridges, this is mathematically identical
    // to running full-board rivals()+ours() BFS for every active player.
    Preferences forecasts() const {
        Preferences order{};
        for (int k = 0; k < b.seats; ++k)
            for (int d = 0; d < 4; ++d) order[k][d] = d;

        static short d1[cells], d2[cells];
        static signed char o1[cells], o2[cells];
        static short qPos[cells * 2], qDist[cells * 2];
        static signed char qWho[cells * 2];

        std::fill_n(d1, b.size, short(inf));
        std::fill_n(d2, b.size, short(inf));
        std::fill_n(o1, b.size, (signed char)-1);
        std::fill_n(o2, b.size, (signed char)-1);

        int head = 0, tail = 0;
        for (int k = 0; k < b.seats; ++k) {
            if (!((compMask >> k) & 1) || !b.heads[k]) continue;
            int p = b.heads[k];
            d1[p] = 0;
            o1[p] = (signed char)k;
            qPos[tail] = short(p);
            qWho[tail] = (signed char)k;
            qDist[tail] = 0;
            ++tail;
        }
        while (head < tail) {
            const int p = qPos[head];
            const int k = qWho[head];
            const int nd = qDist[head] + 1;
            ++head;
            for (int off : b.step) {
                const int q = p + off;
                if (!b.open[q]) continue;
                if (o1[q] < 0) {
                    d1[q] = short(nd);
                    o1[q] = (signed char)k;
                    qPos[tail] = short(q);
                    qWho[tail] = (signed char)k;
                    qDist[tail] = short(nd);
                    ++tail;
                } else if (o1[q] != k && o2[q] < 0) {
                    d2[q] = short(nd);
                    o2[q] = (signed char)k;
                    qPos[tail] = short(q);
                    qWho[tail] = (signed char)k;
                    qDist[tail] = short(nd);
                    ++tail;
                }
            }
        }

        static unsigned vis[cells];
        static unsigned stamp = 0;
        static short oq[cells], od[cells];

        for (int k = 0; k < b.seats; ++k) {
            if (!((compMask >> k) & 1) || !b.heads[k]) continue;
            int p = b.heads[k];
            int openCnt = 0, onlyDir = 0;
            for (int d = 0; d < 4; ++d)
                if (b.open[p + b.step[d]]) { ++openCnt; onlyDir = d; }
            if (openCnt <= 1) {
                if (openCnt == 1) {
                    for (int i = 0; i < 4; ++i) order[k][i] = (i == 0) ? onlyDir : (i <= onlyDir ? i - 1 : i);
                }
                continue;
            }
            int value[4];
            for (int d = 0; d < 4; ++d) {
                int q = p + b.step[d];
                if (!b.open[q]) { value[d] = -100000; continue; }
                if (++stamp == 0) { std::fill_n(vis, b.size, 0u); stamp = 1; }
                int oh = 0, ot = 0;
                vis[q] = stamp;
                oq[ot] = short(q);
                od[ot] = 0;
                ++ot;
                int eq = (o1[q] == k) ? d2[q] : d1[q];
                int score = (1 < eq) ? 4 : ((0 <= eq) ? 2 : 0);
                while (oh < ot) {
                    const int cur = oq[oh];
                    const int nd = od[oh] + 1;
                    ++oh;
                    for (int off : b.step) {
                        const int r = cur + off;
                        if (!b.open[r] || vis[r] == stamp) continue;
                        const int er = (o1[r] == k) ? d2[r] : d1[r];
                        if (nd > er) continue;
                        vis[r] = stamp;
                        oq[ot] = short(r);
                        od[ot] = short(nd);
                        ++ot;
                        score += (nd + 1 < er) ? 4 : 2;
                    }
                }
                int deg = b.degree(q);
                score += 3 * deg;
                if (!deg) score -= 120;
                if (eq == 1)
                    for (int i = 0; i < b.seats; ++i)
                        if (i != k && ((compMask >> i) & 1) && b.heads[i] && b.priority(i, b.turn) < b.priority(k, b.turn))
                            for (int off : b.step) if (b.heads[i] + off == q) score -= 350;
                value[d] = score;
            }
            for (int i = 1; i < 4; ++i)
                for (int j = i; j > 0 && value[order[k][j]] > value[order[k][j - 1]]; --j)
                    std::swap(order[k][j], order[k][j - 1]);
        }
        return order;
    }

    Directions probable(const Preferences& order) const {
        Directions result{};
        for (int k = 0; k < b.seats; ++k) if (((compMask >> k) & 1) && b.heads[k])
            for (int d : order[k]) if (b.open[b.heads[k] + b.step[d]]) { result[k] = d; break; }
        return result;
    }

    Heads advance(const Directions& plan) {
        Heads next{};
        for (int k = 0; k < b.seats; ++k)
            if (!((compMask >> k) & 1)) next[k] = b.heads[k];
        int i = b.turn % b.seats;
        for (int n = 0; n < b.seats; ++n) {
            if (((compMask >> i) & 1) && b.heads[i]) {
                int q = b.heads[i] + b.step[plan[i]];
                if (b.open[q]) { b.open[q] = false; occHash ^= occZ[q]; next[i] = q; }
            }
            if (++i == b.seats) i = 0;
        }
        return next;
    }

    void undo(const Heads& next) {
        for (int k = 0; k < b.seats; ++k)
            if (((compMask >> k) & 1) && next[k]) {
                b.open[next[k]] = true;
                occHash ^= occZ[next[k]];
            }
    }

    int estimate(int ply) {
        std::uint64_t key = occHash ^ turnZ[std::min(ply, forecastSteps + 3)] ^ rivZ[rival + 1];
        for (int k = 0; k < b.seats; ++k)
            if ((compMask >> k) & 1) key ^= headZ[k][b.heads[k]];
        auto& ent = leafCache[key & leafMask];
        if (ent.key == key) return ent.value;
        ++work;
        if (work >= ceiling || ((work & 7) == 0 &&
            (tron::budget_left() < 12 || (rootTurn == 0 && tron::budget_used() > 120)))) stopped = true;
        int val = Territory(b, compMask).score(rival, disconnectedMask, staticLife, ply);
        ent = {key, val};
        return val;
    }

    int nearestRival() const {
        static unsigned mark[cells];
        static unsigned stamp = 0;
        static short qq[cells];
        if (++stamp == 0) { std::fill_n(mark, cells, 0u); stamp = 1; }
        int hq = 0, tq = 0;
        int start = b.heads[b.me];
        if (!start) return -1;
        mark[start] = stamp; qq[tq++] = short(start);
        while (hq < tq) {
            int p = qq[hq++];
            for (int k = 0; k < b.seats; ++k) if (k != b.me && ((compMask >> k) & 1) && b.heads[k]) {
                for (int off : b.step) if (b.heads[k] + off == p) return k;
            }
            for (int off : b.step) {
                int q = p + off;
                if (b.open[q] && mark[q] != stamp) { mark[q] = stamp; qq[tq++] = short(q); }
            }
        }
        return -1;
    }

    int search(int ply, int alpha, int beta) {
        if ((++nodes & 63) == 0 &&
            (tron::budget_left() < 12 || (rootTurn == 0 && tron::budget_used() > 120))) {
            stopped = true;
            return 0;
        }
        struct RivalGuard {
            int& slot;
            int old;
            ~RivalGuard() { slot = old; }
        } guard{rival, rival};
        int me = b.me, p = b.heads[me];
        if (!p || !b.degree(p)) return -8000 + 100 * ply;
        if (rival < 0 || !b.heads[rival]) {
            int nr = nearestRival();
            if (nr >= 0) rival = nr;
            else return estimate(ply);
        }
        if (ply == maxDepth) return estimate(ply);
        const Heads before = b.heads;
        const Preferences& order = prediction[ply];
        const Directions baseDir = probable(order);
        const int enemy = b.heads[rival], enemyDegree = enemy ? b.degree(enemy) : 0;
        int best = -20000;
        for (int da : order[me]) {
            int q = p + b.step[da];
            if (!b.open[q]) continue;
            int danger = 0;
            const bool branchR2 = (ply == 0 && rival2 >= 0 && gap2 <= 6 && ((compMask >> rival2) & 1)
                                   && before[rival2] && b.degree(before[rival2]) > 0);
            for (int k = 0; k < b.seats; ++k)
                if (k != me && k != rival && !(branchR2 && k == rival2) && ((compMask >> k) & 1) && before[k]
                    && b.priority(k, b.turn) < b.priority(me, b.turn)) {
                    for (int off : b.step)
                        if (before[k] + off == q) danger = ply == 0 ? 5000 : (ply == 1 ? 1400 : 250);
                }
            Directions directions = baseDir;
            directions[me] = da;
            int r2Moves[4], r2Count = 0;
            if (branchR2) {
                const int r2Head = before[rival2];
                const int topR2Dir = baseDir[rival2];
                for (int d2 : order[rival2]) {
                    const int q2 = r2Head + b.step[d2];
                    if (!b.open[q2]) continue;
                    bool keep = (gap2 <= 4) || (d2 == topR2Dir) || (q2 == q);
                    if (!keep) {
                        for (int off : b.step) if (q2 + off == q) { keep = true; break; }
                    }
                    if (keep) r2Moves[r2Count++] = d2;
                }
            }
            if (r2Count == 0) { r2Moves[0] = (rival2 >= 0 ? baseDir[rival2] : 0); r2Count = 1; }
            int worst = 10000;
            for (int ri = 0; ri < r2Count; ++ri) {
                if (branchR2) directions[rival2] = r2Moves[ri];
                auto rivalLosesTurn = [&](int eq) {
                    // Never treat a cell where rival beats us in a same-turn head-on as a suicide filter:
                    // rival kills us this turn even if b.degree(eq) == 0.
                    if (eq == q) return b.priority(me, b.turn) < b.priority(rival, b.turn);
                    if (b.degree(eq) == 0) return true;
                    for (int k = 0; k < b.seats; ++k) {
                        if (k == me || k == rival || !((compMask >> k) & 1) || !before[k]) continue;
                        const int kq = before[k] + b.step[directions[k]];
                        if (kq == eq && b.priority(k, b.turn) < b.priority(rival, b.turn)) return true;
                    }
                    return false;
                };
                bool rivalCanSurvive = false;
                if (enemyDegree) {
                    for (int de : order[rival]) {
                        const int eq = enemy + b.step[de];
                        if (b.open[eq] && !rivalLosesTurn(eq)) { rivalCanSurvive = true; break; }
                    }
                }
                for (int de : order[rival]) {
                    const int eq = enemy + b.step[de];
                    if (enemyDegree && !b.open[eq]) continue;
                    if (enemyDegree && rivalCanSurvive && rivalLosesTurn(eq)) continue;
                    directions[rival] = de;
                    Heads after = advance(directions);
                    b.heads = after; ++b.turn;
                    int score;
                    if (!after[me]) score = -8500 + 100 * ply;
                    else {
                        int aliveInComp = 0;
                        for (int k = 0; k < b.seats; ++k)
                            if (((compMask >> k) & 1) && after[k]) ++aliveInComp;
                        if (aliveInComp == 1 && disconnectedAlive == 0)
                            score = 8000 - ply;
                        else if (aliveInComp == 1)
                            score = estimate(ply + 1);
                        else
                            score = search(ply + 1, std::max(alpha, best) + danger, std::min(beta, worst) + danger);
                    }
                    --b.turn; b.heads = before; undo(after);
                    if (stopped) return 0;
                    score -= danger;
                    worst = std::min(worst, score);
                    if (!enemyDegree || worst <= std::max(alpha, best)) break;
                    if (gap > 12 && ply > 0) break;
                }
                if (worst <= std::max(alpha, best)) break;
            }
            if (worst > best) { best = worst; if (!ply) answer = da; }
            if (best >= beta) break;
        }
        return best;
    }

    int move() {
        Heads saved[forecastSteps + 1]; saved[0] = b.heads;
        int computed = 0;
        for (int i = 0; i < forecastSteps; ++i) {
            if (tron::budget_left() < 14 || (rootTurn == 0 && tron::budget_used() > 110)) break;
            prediction[i] = forecasts();
            saved[i + 1] = advance(probable(prediction[i])); b.heads = saved[i + 1]; ++b.turn;
            computed = i + 1;
        }
        for (int i = computed; i > 0; --i) { undo(saved[i]); --b.turn; }
        b.heads = saved[0];
        Preferences identity;
        for (int k = 0; k < tron::MAXN; ++k) for (int d = 0; d < 4; ++d) identity[k][d] = d;
        for (int i = computed; i < forecastSteps; ++i)
            prediction[i] = (computed > 0 ? prediction[computed - 1] : identity);
        int chosen = probable(prediction[0])[b.me];
        if (rival < 0) return chosen;
        for (maxDepth = 1; maxDepth <= forecastSteps; ++maxDepth) {
            search(0, -20000, 20000);
            if (stopped) break;
            chosen = answer;
            auto& ord = prediction[0][b.me];
            for (int i = 0; i < 4; ++i) if (ord[i] == chosen) {
                for (int j = i; j > 0; --j) ord[j] = ord[j - 1];
                ord[0] = chosen;
                break;
            }
            if (tron::budget_left() < 16) break;
        }
        return chosen;
    }
};

struct PathPlanner {
    Board& board;
    const int start, bound;
    std::uint32_t rng;
    std::vector<int> path, best;
    short index[cells], queue[cells];
    unsigned short visited[cells]{}, stamp=0;
    int nodes=0;

    PathPlanner(Board& b,const std::vector<int>& previous,int upper)
        : board(b),start(b.heads[b.me]),bound(upper),rng(0xc2b2ae35u+239u*start+17351u*b.turn) {
        auto found=std::find(previous.begin(),previous.end(),start);
        best.push_back(start);
        if(found!=previous.end()) {
            for(++found;found!=previous.end() && board.open[*found];++found) best.push_back(*found);
        }
        best.reserve(board.size);path.reserve(board.size);
    }

    unsigned random() {
        rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;
    }

    bool unused(int p) const { return board.open[p] && index[p]<0; }
    int exits(int p) const {
        int count=0;
        for(int offset:board.step) count+=unused(p+offset);
        return count;
    }
    void record() { if(path.size()>best.size()) best=path; }

    void reset(int attempt) {
        int keep=1;
        int length=int(best.size());
        if(length>1 && attempt%5!=3) {
            if(attempt%5==0) keep=length;
            else if(attempt%5==1) keep=1+random()%length;
            else keep=std::max(1,length-int(random()%std::max(3,length/4))-1);
        }
        path.assign(best.begin(),best.begin()+keep);
        std::fill_n(index,board.size,short(-1));
        for(int i=0;i<keep;++i) index[path[i]]=short(i);
    }

    int component(int first,int colors[]) {
        int front=0,tail=1;
        queue[0]=short(first);visited[first]=stamp;
        while(front<tail) {
            int p=queue[front++];++colors[p&1];
            for(int offset:board.step) {
                int q=p+offset;
                if(unused(q) && visited[q]!=stamp) {
                    visited[q]=stamp;queue[tail++]=short(q);
                }
            }
        }
        return tail;
    }

    void fresh() {
        if(++stamp==0) {
            std::fill_n(visited,board.size,0);++stamp;
        }
    }

    // When a trail seals a neck, the next step commits it to one of the components.
    int choices(int p,int dirs[],int sizes[]) {
        int count=0, mask=0;
        for(int d=0;d<4;++d) if(unused(p+board.step[d])) {
            dirs[count++]=d;mask|=1<<d;
        }
        std::fill_n(sizes,4,0);
        if(count<=1) return count;
        int unions=0;
        for(int d=0;d<4;++d) {
            int n=(d+1)&3;
            if((mask&(1<<d)) && (mask&(1<<n)) && unused(p+board.step[d]+board.step[n])) ++unions;
        }
        if(unions>=count-1) return count;
        bool assigned[4]{};
        for(int i=0;i<count;++i) {
            if(assigned[i]) continue;
            fresh();int colors[2]{};
            int size=component(p+board.step[dirs[i]],colors);
            for(int j=i;j<count;++j) if(visited[p+board.step[dirs[j]]]==stamp) {
                assigned[j]=true;
                sizes[dirs[j]]=std::min(size,2*std::min(colors[0],colors[1])+1);
            }
        }
        return count;
    }

    bool extend() {
        int dirs[4],sizes[4],p=path.back();
        int n=choices(p,dirs,sizes);
        if(n==0) return false;
        int picked=dirs[0], top=-10000;
        if(n>1) for(int i=0;i<n;++i) {
            int d=dirs[i],q=p+board.step[d],degree=exits(q);
            int score=64*sizes[d]-(degree?degree*16:70)+int(random()%26);
            if(score>top) {picked=d;top=score;}
        }
        int q=p+board.step[picked];
        index[q]=short(path.size());path.push_back(q);return true;
    }

    void reverse(int from,int to) {
        std::reverse(path.begin()+from,path.begin()+to+1);
        for(int i=from;i<=to;++i) index[path[i]]=short(i);
    }

    bool rotateEnd() {
        int last=int(path.size())-1, pivot=-1, value=-1;
        for(int offset:board.step) {
            int i=index[path.back()+offset];
            if(i<0 || i>=last-1) continue;
            int score=(exits(path[i+1])?20:0)+int(random()%11);
            if(score>value) {pivot=i;value=score;}
        }
        if(pivot<0) return false;
        reverse(pivot+1,last);return true;
    }

    bool growSideways() {
        int n=int(path.size());
        if(n<2) return false;
        for(int j=0, i=1+random()%(n-1);j<n-1;++j) {
            if(i==n) i=1;
            int a=path[i-1],c=path[i];
            int side=std::abs(a-c)==1?board.step[2]:1;
            for(int offset:{side,-side}) if(unused(a+offset) && unused(c+offset)) {
                path.insert(path.begin()+i,{a+offset,c+offset});
                for(int k=i;k<int(path.size());++k) index[path[k]]=short(k);
                return true;
            }
            ++i;
        }
        return false;
    }

    // An internal plaquette can either move a corner or reverse a strip of the path.
    // Both operations keep the endpoints and the number of visited cells.
    bool rearrange() {
        int n=int(path.size());
        if(n<4) return false;
        for(int k=0;k<12;++k) {
            int i=1+random()%(n-2);
            int a=path[i-1],p=path[i],c=path[i+1];
            if(std::abs(a-p)!=std::abs(c-p)) {
                int q=a+c-p;
                if(unused(q)) {
                    index[p]=-1;index[q]=short(i);path[i]=q;
                    return true;
                }
            }
            int off=std::abs(c-p)==1?board.step[2]:1;
            if(random()&1) off=-off;
            int j=index[p+off];
            if(j>i+1 && j+1<n && path[j+1]==c+off) {reverse(i+1,j);return true;}
            if(j>=0 && j<i-1 && path[j+1]==c+off) {reverse(j+1,i);return true;}
        }
        return false;
    }

    void exact() {
        record();
        if(int(best.size())>bound || ++nodes>80000) return;
        if((nodes&255)==0 && tron::budget_left()<12.5) {nodes=80001;return;}
        int p=path.back(),dirs[4],sizes[4],n=choices(p,dirs,sizes);
        if(n>=2 && (path.size()&1)==0) {
            fresh();int colors[2]{},count=0;
            for(int i=0;i<n;++i) {
                int q=p+board.step[dirs[i]];
                if(visited[q]!=stamp) count+=component(q,colors);
            }
            int upper=std::min(count,2*std::min(colors[0],colors[1])+1);
            if(int(path.size())+upper<=int(best.size())) return;
        }
        for(int i=0;i<n;++i) {
            int q=p+board.step[dirs[i]];
            if(sizes[dirs[i]] && int(path.size())+sizes[dirs[i]]<=int(best.size())) continue;
            index[q]=short(path.size());path.push_back(q);exact();path.pop_back();index[q]=-1;
            if(nodes>80000 || int(best.size())>bound) return;
        }
    }

    int move(std::vector<int>& previous) {
        for(int attempt=0;attempt<5000 && int(best.size())<=bound;++attempt) {
            if(attempt && tron::budget_left()<20) break;
            reset(attempt);
            int stale=0,lastLength=int(path.size());
            for(int iter=0;iter<800 && stale<56;++iter) {
                if((iter&15)==0 && tron::budget_left()<15) break;
                while(extend()) {}
                record();
                if(int(best.size())>bound) break;
                if(int(path.size())!=lastLength) {stale=0;lastLength=int(path.size());}
                if(stale%6==0 && growSideways()) continue;
                bool moved=(stale%3!=2 && rotateEnd());
                if(!moved) moved=rearrange();
                ++stale;
                if(!moved && stale>=8) break;
            }
        }
        if(int(best.size())<=bound && tron::budget_left()>14) {
            reset(3);
            exact();
        }
        previous=best;
        if(best.size()>=2)
            for(int d=0;d<4;++d) if(start+board.step[d]==best[1]) return d;
        for(int d=0;d<4;++d) if(board.open[start+board.step[d]]) return d;
        return 0;
    }
};

}  // namespace

int decide(const tron::State& s) {
    static std::vector<int> route;
    if (s.turn == 0) route.clear();
    Board board(s);
    const int head = board.heads[s.me];
    if (board.degree(head) <= 1) {
        for (int d = 0; d < 4; ++d) if (board.open[head + board.step[d]]) return d;
        return s.last_dir[s.me];
    }
    Distances reachable, empty;
    distances(board, &head, 1, reachable);
    int opponent = -1, count = 0;
    for (int k = 0; k < s.N; ++k) {
        if (k == s.me || !board.heads[k]) continue;
        if (passage(board, reachable, board.heads[k]) < inf) {
            ++count;
            opponent = k;
        }
    }
    if (!count) {
        Chambers room(board, reachable, empty, true);
        int upper = room.value(head) / 4;
        return PathPlanner(board, route, upper).move(route);
    }
    route.clear();
    if (count == 1 && tron::alive_count(s) == 2) return Race(board, opponent).move();
    return Crowd(board).move();
}
