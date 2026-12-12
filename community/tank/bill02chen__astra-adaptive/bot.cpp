// Community development entry.
// Source: meow-ai-arena tank/bots/half2/gpt-6-astra.cpp (GPT-6 Astra,
// Episode 6 final entry, MIT license). Imported as the reference policy;
// this version adds an online opponent model on top of it.
//
// P2 opponent-adaptive layer (ours):
//   * Three independent policy types: the Astra reference (this core, kept in
//     g_ref_paths mode), Sol (source copy of bots/half2/gpt-6.1-sol.cpp) and
//     Qwen (source copy of bots/half2/qwen-3.8-max.cpp), plus unknown.
//   * Each active type predicts joint Orders for the opposite seat on the
//     public State.  The observed transition is compared with those Orders
//     (deterministic transition-equivalence likelihood).  The unknown type
//     measures the fraction of legal enemy joint Orders that reproduce the
//     transition and keeps per-tank command frequencies from the matching
//     Orders, so an unmodelled opponent can still contribute candidates.
//   * Log-space posterior with forgetting, an unknown floor and anti-collapse;
//     a rolling reliability window (same shape as the previous gate) decides
//     when a type is predictable enough to exploit.  Only the dominant reliable
//     type is blended into the simultaneous-action matrix; otherwise the search
//     falls back to the robust kernel.
//   * CPU is scheduled around our own search: only the prediction needed by the
//     decision runs before it; probes for the next likelihood run afterwards
//     and are skipped when the remaining budget is low.
//
// P3 posterior-weighted matrix game + Delta/VOC + execution layer (ours):
//   * Opponent action distribution is the type mixture q_t = sum_theta b(theta)
//     pi_theta: every credible known type with a valid prediction enters the
//     opponent pool and the deep grid as a weighted column, so the matrix uses
//     the whole posterior instead of only the dominant type.
//   * Exploit gate: Delta_exploit = V_bayes(best bayes action) - V_bayes(best
//     robust action); lambda = strength * saturate((Delta-Delta_min)/span) and
//     the final score interpolates V_robust with V_bayes.  strength is the
//     posterior-weighted rolling prediction accuracy, so lambda is continuous
//     in confidence instead of the old binary gate.
//   * VOC precheck: each predictor has a CPU cost, so Astra/Sol run only when
//     their posterior justifies the time (Qwen is ~free); scheduled probes keep
//     the likelihood alive when we are not exploiting.
//   * Execution layer: EXEC_SAMPLE=1 samples one joint Orders (deterministic
//     state-seeded RNG, so fixed-search games stay reproducible) from the
//     maximin counts, mixed with the Bayes exploit action by lambda.  It is
//     implemented but OFF: A/B showed joint sampling drops to ~49% vs Astra.
//   * Base safety: the P1 TTB / A_safe layer is not re-added; it was measured
//     and removed in notes/2026-12-11-P1基地安全层.md.
//
// Fixed-search mode (for reproducible A/B tests, submission keeps it 0):
//   #define FIXED_SEARCH 1  and FIXED_CELLS controls the rollout count.
#ifndef BOT_TRACE
#define BOT_TRACE 0
#endif
#ifndef FIXED_SEARCH
#define FIXED_SEARCH 0
#endif
#ifndef FIXED_CELLS
#define FIXED_CELLS 120
#endif
// Deep-search grid: DEEP_A own candidates x DEEP_B opponent candidates, DEEP_PLIES
// continuation plies. Defaults reproduce the original 12x10x2 search; the fixed
// variants under dev/ sweep these to measure how much extra CPU time is worth.
#ifndef DEEP_A
#define DEEP_A 12
#endif
#ifndef DEEP_B
#define DEEP_B 10
#endif
#ifndef DEEP_PLIES
#define DEEP_PLIES 2
#endif
// P3: posterior-weighted mixture over known types, Delta_exploit gating, and the
// solve->execute layer. P3_DELTA_GATE=0 ablates the Delta gate (always exploit
// when confident, like P2 but with the full mixture); EXEC_SAMPLE=1 samples a
// joint Orders from the maximin counts (deterministic RNG seeded by the state).
#ifndef P3_MIX
#define P3_MIX 1
#endif
#ifndef P3_DELTA_GATE
#define P3_DELTA_GATE 1
#endif
#ifndef EXEC_SAMPLE
#define EXEC_SAMPLE 0
#endif
#ifndef DELTA_MIN
#define DELTA_MIN 12.0f
#endif
#ifndef DELTA_SPAN
#define DELTA_SPAN 40.0f
#endif
#include "tank.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <queue>
#include <vector>
#include <cstdio>
#include <cstring>
#include <utility>
using namespace tank;
// The predictor is a model of the reference Astra policy, so it must keep the
// original path semantics. Our own search uses the corrected entry-cost /
// occupancy-aware paths below. Set only around the predictor call.
bool g_ref_paths=false;
namespace ai {
constexpr float INF=10000;
#ifndef PRED_W
#define PRED_W 0.50f
#endif
#ifndef PRED_W2
#define PRED_W2 0.50f
#endif
struct Context { float field[6][CELLS]; float grad[6]; float attack[2][2][CELLS]; float sd[2][MAX_SUPPLY][CELLS]; float ed[6][CELLS]; int occ[CELLS]; float wallval[CELLS]; int walls[CELLS],nw; uint64_t wh; int me; } ctx;
int hist[6][CELLS];int opening[6];
unsigned rng=7123671;
unsigned rnd(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
int md(int a,int b){return std::abs(cell_x(a)-cell_x(b))+std::abs(cell_y(a)-cell_y(b));}
// mover_seat: -2 = do not charge tank occupancy (attack lines already price
// blockers while seeding); -1 = seat-neutral occupancy penalty; 0/1 = relative
// penalty (2 for own tanks, 6 for enemy tanks), matching the attack-line seed.
void dijkstra(const State&s,float* d,bool steel,float speed,int mover_seat=-2){
 using P=std::pair<float,int>;std::priority_queue<P,std::vector<P>,std::greater<P>>q;
 for(int y=0;y<s.P.size;y++)for(int x=0;x<s.P.size;x++){int c=cell_of(x,y);if(d[c]<INF)q.push({d[c],c});}
 while(!q.empty()){auto [v,c]=q.top();q.pop();if(v>d[c]+.001)continue;
  for(int k=0;k<4;k++){int n=c+DIR_DELTA[k],g=s.grid[n];if(g!=EMPTY&&g!=BRICK&&!(g==STEEL&&steel))continue;
   float cost;
   if(g_ref_paths){
    // Exact reference behavior: exit cost, no tank occupancy.
    int gc=s.grid[c];cost=1/speed+(gc==BRICK?1.8f:gc==STEEL?2.0f:0);
   }else{
    // Charge the cell being entered, not the cell being left, so wall costs
    // are not shifted by one step.
    cost=1/speed+(g==BRICK?1.8f:g==STEEL?2.0f:0);
    if(mover_seat!=-2&&ctx.occ[n]>=0)
     cost+=mover_seat<0?4.0f:(ctx.occ[n]/3==mover_seat?2.0f:6.0f);
   }
   float nv=v+cost;if(nv<d[n]){d[n]=nv;q.push({nv,n});}}
 }
}
void setup(const State&s,int me){
 ctx.me=me;ctx.nw=0;ctx.wh=s.wall_hash;std::fill(ctx.occ,ctx.occ+CELLS,-1);for(int i=0;i<6;i++)if(s.tank[i].alive)ctx.occ[s.tank[i].pos]=i;
 for(int seat=0;seat<2;seat++)for(int st=0;st<2;st++){
  float* d=ctx.attack[seat][st];std::fill(d,d+CELLS,INF);
  int base=s.base_pos[1-seat];
  for(int dir=0;dir<4;dir++){float cost=0;int len=0;for(int c=base+DIR_DELTA[dir];s.grid[c]!=OUTSIDE;c+=DIR_DELTA[dir]){
   int g=s.grid[c];if(g==BASE0||g==BASE1||(g==STEEL&&!st))break;len++;cost+=(g==BRICK||g==STEEL)?1.9f:0;
   if(g!=WATER)d[c]=cost+len*.75f;
   int blocker=ctx.occ[c];if(blocker>=0)cost+=(blocker/3==seat?2.0f:6.0f);}}
  dijkstra(s,d,st,1,-2);
 }
 for(int st=0;st<2;st++)for(int k=0;k<s.n_supply;k++){float*d=ctx.sd[st][k];std::fill(d,d+CELLS,INF);d[s.supply[k]]=0;dijkstra(s,d,st,1,-1);}

 if(s.turn==0){for(int seat=0;seat<2;seat++){
  float best=1e9;for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++)if(a!=b&&a!=c&&b!=c){
   int z[3]={a,b,c};float sum=0,mx=0;
   for(int t=0;t<3;t++){float d=ctx.sd[0][z[t]][s.spawn[seat*3+t]]/(t==0?1.65f:1.f);sum+=d;mx=std::max(mx,d);}
   if(sum+.5f*mx<best){best=sum+.5f*mx;for(int t=0;t<3;t++)opening[seat*3+t]=z[t]+1;}
  }
 }}
 for(int j=0;j<6;j++){
  float*d=ctx.ed[j];std::fill(d,d+CELLS,INF);if(!s.tank[j].alive)continue;
  int p=s.tank[j].pos;d[p]=1;
  for(int k=0;k<4;k++)for(int n=1,c=p+DIR_DELTA[k];n<=5;n++,c+=DIR_DELTA[k]){
   if(s.grid[c]!=EMPTY&&s.grid[c]!=WATER)break;
   if(s.grid[c]==EMPTY)d[c]=n*.65f;
  }
  dijkstra(s,d,false,1,j/3);
 }
 for(int seat=0;seat<2;seat++){
  float util[3][MAX_SUPPLY+4]; // 0 (attack) + supplies + 3 enemy tanks
  for(int t=0;t<3;t++){int i=3*seat+t;const Tank&a=s.tank[i];int p=a.alive?a.pos:s.spawn[i];float speed=t==0?1.65f:1;
   util[t][0]=34-1.6f*ctx.attack[seat][a.level>=2][p]/speed;
   for(int k=0;k<s.n_supply;k++){
    float dis=ctx.sd[a.level>=2][k][p]/speed;
    int wait=(s.star_mask>>k&1)?0:(s.turn<10?11-s.turn:21-(s.turn-10)%20);
    float val=33-2.25f*dis-3.6f*std::max(0.0f,wait-dis);
    if(a.level>=2)val=-1000;
    if(a.level==0)val+=7;else val-=12;
    if(t==0)val+=3;
    util[t][k+1]=val;
   }
   for(int e=0;e<3;e++){
    int j=(1-seat)*3+e;
    int home=md(s.tank[j].pos,s.base_pos[seat]);float threat=std::max(0,8-home)*4.5f;
    float dis=ctx.ed[j][p]/speed;
    util[t][s.n_supply+1+e]=s.tank[j].alive&&home<=7?40+threat-2.5f*dis:-1000;
   }
  }
  int goals[3]={};float best=-1e9;
  for(int a=0;a<=s.n_supply+3;a++)for(int b=0;b<=s.n_supply+3;b++)for(int c=0;c<=s.n_supply+3;c++){
   if((a&&a==b)||(a&&a==c)||(b&&b==c))continue;
   int nd=(a>s.n_supply)+(b>s.n_supply)+(c>s.n_supply);
   float v=util[0][a]+util[1][b]+util[2][c]-std::max(0,nd-1)*24;if(v>best){best=v;goals[0]=a;goals[1]=b;goals[2]=c;}}
  for(int t=0;t<3;t++){int i=seat*3+t;const Tank&a=s.tank[i];float speed=t==0?1.65f:1;int goal=goals[t];if(s.turn<11||(s.turn<17&&a.level==0&&(s.star_mask>>(opening[i]-1)&1)))goal=opening[i];ctx.grad[i]=(goal==0?1.6f:goal<=s.n_supply?2.25f:2.5f)/speed;
   for(int c=0;c<CELLS;c++){
    float atk=34-1.6f*std::min(40.f,ctx.attack[seat][a.level>=2][c]/speed);
    float v=atk;
    if(goal&&goal<=s.n_supply){int k=goal-1;float dis=ctx.sd[a.level>=2][k][c]/speed;v=47-2.25f*std::min(40.f,dis);}
    if(goal>s.n_supply){int j=(1-seat)*3+goal-s.n_supply-1;v=50-2.5f*std::min(40.f,ctx.ed[j][c]/speed);}
    ctx.field[i][c]=v;
   }
#if BOT_TRACE
   if(seat==me){
    std::fprintf(stderr,"GOAL setup_me=%d t=%d tank=%c%d pos=%d lvl=%d goal=%d fieldHere=%.1f\n",
      me,s.turn,"FRV"[t],i,a.alive?a.pos:-1,a.level,goal,ctx.field[i][a.alive?a.pos:s.spawn[i]]);
   }
#endif
  }
 }
 // Credit terrain changes immediately, including bullets consumed this turn.
 for(int c=0;c<CELLS;c++)if(s.grid[c]==BRICK||s.grid[c]==STEEL){
  ctx.walls[ctx.nw++]=c;float vv[2]={};
  for(int i=0;i<6;i++)if(s.tank[i].alive){int p=s.tank[i].pos;int d=md(p,c);float gain=ctx.field[i][c]-ctx.field[i][p];
   if(d<=6&&gain>0)vv[i/3]=std::max(vv[i/3],std::max(0.f,(gain-ctx.grad[i]*d)*1.2f+.3f));
  }
  if(md(c,s.base_pos[0])<=2)vv[1]+=7;
  if(md(c,s.base_pos[1])<=2)vv[0]+=7;
  ctx.wallval[c]=vv[0]-vv[1];
 }
}
float bulletval(const State&s,const Bullet&b){
 int seat=seat_of(b.owner),pos=b.pos;
 float val=0;
 for(int n=1;n<=s.P.size+1;n++){
  pos+=DIR_DELTA[b.dir];int g=s.grid[pos];if(g==OUTSIDE)break;
  if(g==BRICK||(g==STEEL&&b.steel)){
   float gain=ctx.wallval[pos]*(seat==0?1:-1);
   val=gain;break;
  }
  if(g==STEEL)break;
  if(g==BASE0||g==BASE1){int side=g-BASE0;val=(side!=seat?1.f:-1.f)*135.f/(1+.035f*n);break;}
  int hit=tank_at(s,pos);
  if(hit>=0){
   int free=0;for(int k=0;k<4;k++)if((k/2)!=(b.dir/2)&&s.grid[pos+DIR_DELTA[k]]==EMPTY&&tank_at(s,pos+DIR_DELTA[k])<0)free++;
   float p=(n<=2?.22f:.025f);if(free==0)p=(n<=2?.7f:.12f);
   if(can_fire(s,hit))p*=.55f;
   float damage=16+(s.tank[hit].hp==1?45.f:0);
   val=damage*p*(seat_of(hit)==seat?-1.f:1.f);break;
  }
 }
 return seat==0?val:-val;
}
float eval(const State&s){
 if(s.done)return s.winner==0?1e6f:s.winner==1?-1e6f:0;
 float z=(s.base_hp[0]-s.base_hp[1])*180.f+(s.kills[0]-s.kills[1])*28.f+(s.stars_eaten[0]-s.stars_eaten[1])*2;
 for(int i=0;i<6;i++){
  const Tank&t=s.tank[i];float v;
  if(!t.alive)v=-3*respawn_in(s,i);
  else {
   v=40+t.hp*15+t.level*8+ctx.field[i][t.pos];
   if(can_fire(s,i))v+=1.4f;
   int base=s.base_pos[1-i/3];int dir=-1;
   if(cell_x(base)==cell_x(t.pos))dir=base>t.pos?DOWN:UP;
   if(cell_y(base)==cell_y(t.pos))dir=base>t.pos?RIGHT:LEFT;
   if(dir>=0){
    bool clear=true;int dis=md(base,t.pos);
    for(int c=t.pos+DIR_DELTA[dir];c!=base;c+=DIR_DELTA[dir])if(s.grid[c]==BRICK||s.grid[c]==STEEL||tank_at(s,c)>=0){clear=false;break;}
    if(clear)v+=100.f/(1+dis*.35f)*(t.level==0&&i%3!=FIRE?.8f:1.f);
   }
   for(int j=0;j<6;j++)if(seat_of(j)!=seat_of(i)&&!s.tank[j].alive&&s.spawn[j]==t.pos)v-=respawn_in(s,j)<=1?100:15;
   // Only a modest exploration penalty; do not abandon productive siege squares.
   v-=std::min(8,hist[i][t.pos])*.11f;
  }
  z+=(i<3?v:-v);
 }
 if(s.wall_hash!=ctx.wh)for(int k=0;k<ctx.nw;k++){int c=ctx.walls[k];if(s.grid[c]==EMPTY)z+=ctx.wallval[c];}
 for(int k=0;k<s.n_bullets;k++)z+=bulletval(s,s.bullet[k]);
 return z;
}
float value(const State&s,int seat,const Orders&a,const Orders&b){State n=s;step_as(n,seat,a,b);float v=eval(n);return seat==0?v:-v;}
struct Choice {Cmd c;float v;};
struct Pool{std::vector<Orders> a;void add(Orders x){for(auto y:a)if(x==y)return;a.push_back(x);}};
Orders improve(const State&s,int seat,Orders own,const Orders&enemy, std::array<std::vector<Choice>,3>*rank=nullptr){
 for(int t=0;t<3;t++){
  Cmd cmds[N_CMDS];int n=legal_commands(s,seat*3+t,cmds);float best=-1e20;Cmd bc=0;std::vector<Choice>ls;
  for(int k=0;k<n;k++){Orders a=own;a.cmd[t]=cmds[k];float v=value(s,seat,a,enemy);ls.push_back({cmds[k],v});if(v>best+1e-4){best=v;bc=cmds[k];}}
  own.cmd[t]=bc;
  if(rank){std::sort(ls.begin(),ls.end(),[](Choice a,Choice b){return a.v>b.v;});(*rank)[t]=ls;}
 }
 return own;
}
}
// The reference decision core.  pred == nullptr is the plain policy (also used
// to predict the opponent); pred != nullptr enables the exploit blend.
bool g_predicting=false;
double g_minLeft=6.0;
State gLast;bool gHave=false;Orders gLastMine,gLastPred;
int gHit[8]={};int gCount=0,gPos=0,gHits=0;

namespace p2 { void reset(const State&,int); void set_meta(double,double,double); }
void init(const State&s0,int me){using namespace ai;for(auto &row:hist)std::fill(row,row+CELLS,0);rng=7123671+me;g_predicting=false;g_ref_paths=false;gHave=false;g_minLeft=6.0;p2::reset(s0,me);}
// P3: posterior-weighted set of opponent predictions (joint Orders + weight).
// np/pool are extra candidates added to the opponent pool only (no Bayesian
// value weight), e.g. the unknown type's candidate action.
struct PredMix { int n=0; const Orders* p[4]={}; float w[4]={}; float strength=0; int np=0; const Orders* pool[2]={}; };
// Deterministic joint-action sampling RNG (state-seeded: same position -> same
// draw, so fixed-search A/B and replays stay reproducible).
inline uint64_t exec_seed(const State&s,int me){
 uint64_t h=1469598103934665603ULL;
 auto put=[&](uint64_t v){h^=v;h*=1099511628211ULL;};
 put((uint64_t)(uint16_t)s.turn);put((uint64_t)me);
 put((uint64_t)(uint16_t)s.base_hp[0]);put((uint64_t)(uint16_t)s.base_hp[1]);
 put((uint64_t)(uint16_t)s.kills[0]);put((uint64_t)(uint16_t)s.kills[1]);
 put((uint64_t)(uint16_t)s.stars_eaten[0]);put((uint64_t)(uint16_t)s.stars_eaten[1]);
 for(int i=0;i<6;i++){const Tank&t=s.tank[i];put((uint64_t)(uint16_t)t.pos);put((uint64_t)(uint16_t)t.hp);
  put((uint64_t)(uint16_t)t.level);put((uint64_t)t.alive);}
 for(int k=0;k<s.n_bullets;k++){const Bullet&b=s.bullet[k];put((uint64_t)(uint16_t)b.pos);
  put((uint64_t)(uint8_t)b.dir);put((uint64_t)(uint8_t)b.owner);}
 return h?h:1ULL;
}
inline uint64_t exec_next(uint64_t&x){x^=x<<13;x^=x>>7;x^=x<<17;return x;}
Orders decide_core(const State&s,int me,const PredMix* mix,bool allowDeep){
 using namespace ai;setup(s,me);
#if BOT_TRACE
 double tSetup=budget_used();
#endif
 for(int i=0;i<6;i++)if(s.tank[i].alive)hist[i][s.tank[i].pos]++;
 Orders a,b;
 a=improve(s,me,a,b);b=improve(s,1-me,b,a);
 Pool pa,pb;pa.add(a);pb.add(b);pb.add(Orders{});
 std::array<std::vector<Choice>,3> ra,rb;
 for(int it=0;it<3;it++){
  a=improve(s,me,a,b,&ra);pa.add(a);
  b=improve(s,1-me,b,a,&rb);pb.add(b);
 }
 for(int t=0;t<3;t++){
  for(int k=0;k<std::min(4,(int)ra[t].size());k++){Orders x=a;x.cmd[t]=ra[t][k].c;pa.add(x);}
  for(int k=0;k<std::min(4,(int)rb[t].size());k++){Orders x=b;x.cmd[t]=rb[t][k].c;pb.add(x);}
 }
 // Include coordinated variants; a single best reply cannot express simultaneous dodges.
 for(int k=0;k<9;k++){
  Orders x=a,y=b;for(int t=0;t<3;t++){int r=(k/(t==0?1:t==1?3:1)+t)%3;if(r<(int)ra[t].size())x.cmd[t]=ra[t][r].c;if(r<(int)rb[t].size())y.cmd[t]=rb[t][r].c;}pa.add(x);pb.add(y);
 }
 if(mix&&mix->n>0){
  for(int k=0;k<mix->n;k++){if(!mix->p[k])continue;Orders br=improve(s,me,Orders{},*mix->p[k]);pa.add(br);pb.add(*mix->p[k]);}
 }
 if(mix)for(int k=0;k<mix->np;k++)if(mix->pool[k])pb.add(*mix->pool[k]);
#if BOT_TRACE
 double tCand=budget_used();
#endif
 int na=pa.a.size(),nb=pb.a.size();float mat[32][32];
 for(int i=0;i<na;i++)for(int j=0;j<nb;j++)mat[i][j]=value(s,me,pa.a[i],pb.a[j]);
 // P3: locate each mixture prediction's column in the opponent pool, so the
 // Bayesian value can reuse the matrix instead of re-evaluating Q.
 int predCol[4]={-1,-1,-1,-1};
 if(mix)for(int k=0;k<mix->n;k++){if(!mix->p[k])continue;
  for(int j=0;j<nb;j++)if(pb.a[j]==*mix->p[k]){predCol[k]=j;break;}}
#if BOT_TRACE
 double tMat=budget_used();
#endif
 // Fictitious play gives a robust mixed policy for the simultaneous-action game.
 float sa[32]={},sb[32]={};int ca[32]={},cb[32]={};int bi=0,bj=0;
 for(int it=0;it<160;it++){
  ca[bi]++;cb[bj]++;
  for(int i=0;i<na;i++)sa[i]+=mat[i][bj];
  for(int j=0;j<nb;j++)sb[j]+=mat[bi][j];
  bi=0;bj=0;for(int i=1;i<na;i++)if(sa[i]>sa[bi])bi=i;for(int j=1;j<nb;j++)if(sb[j]<sb[bj])bj=j;
 }
 // P3 decision layer: bayes value V_bayes (posterior mixture) vs robust value
 // V_robust (maximin-style FP value). Delta_exploit = V_bayes(best bayes) -
 // V_bayes(best robust) tells whether exploitation is worth any risk; lambda
 // interpolates the two, and execution samples a joint action when enabled.
 float vr[32],vb[32];
 float availw=0.f;
 if(mix)for(int k=0;k<mix->n;k++)if(mix->p[k]&&predCol[k]>=0)availw+=mix->w[k];
 for(int i=0;i<na;i++){
  float r=0,w=1e20;for(int j=0;j<nb;j++){r+=mat[i][j]*cb[j]/160.f;w=std::min(w,mat[i][j]);}
  vr[i]=.85f*r+.15f*w;
  float bq=0;
  if(mix&&availw>1e-6f)for(int k=0;k<mix->n;k++)if(mix->p[k]&&predCol[k]>=0)bq+=mix->w[k]*mat[i][predCol[k]];
  vb[i]=availw>1e-6f?bq/availw:vr[i];
 }
 int abest=0,arob=0;
 for(int i=1;i<na;i++){if(vb[i]>vb[abest])abest=i;if(vr[i]>vr[arob])arob=i;}
 float deltaS=vb[abest]-vb[arob];
 float lam=0.f;
 if(mix&&mix->strength>0.f){
#if P3_DELTA_GATE
  lam=mix->strength*std::clamp((deltaS-DELTA_MIN)/DELTA_SPAN,0.f,1.f);
#else
  lam=mix->strength;
#endif
 }
 int sel=0;float bv=-1e20;
 for(int i=0;i<na;i++){
  float v=(1.f-lam)*vr[i]+lam*vb[i];
  if(v>bv){bv=v;sel=i;}
 }
#if EXEC_SAMPLE
 {
  uint64_t xs=exec_seed(s,me);
  bool exploit=lam>0.001f&&(int)(exec_next(xs)%1000)<int(lam*1000.f);
  if(exploit)sel=abest;
  else{
   int tot=0;for(int i=0;i<na;i++)tot+=ca[i];
   if(tot>0){int r=int(exec_next(xs)%(uint64_t)tot),acc=0;
    for(int i=0;i<na;i++){acc+=ca[i];if(r<acc){sel=i;break;}}}
  }
 }
#endif
 p2::set_meta((double)deltaS,(double)lam,(double)(mix?mix->strength:0.f));
 if(!allowDeep){
#if BOT_TRACE
  double tEnd=budget_used();
  std::fprintf(stderr,"DEEP_CTX t=%d me=%d allow=0 cut=0 done=0 na=%d nb=%d nr=0 nc=0 setup=%.2f cand=%.2f mat=%.2f deep=%.2f used=%.2f left=%.1f\n",
   s.turn,me,na,nb,tSetup,tCand-tSetup,tEnd-tCand,0.0,tEnd,budget_left());
#endif
  return pa.a[sel];
 }

 // Extend the most relevant simultaneous choices through three full turns.
 std::vector<int> ia,ib;
 for(int i=0;i<na;i++)ia.push_back(i);
 for(int j=0;j<nb;j++)ib.push_back(j);
 float ar[64]={},br[64]={};
 for(int i=0;i<na;i++){float w=1e20;for(int j=0;j<nb;j++){ar[i]+=mat[i][j]*cb[j]/160.f;w=std::min(w,mat[i][j]);}ar[i]=ar[i]*.85f+.15f*w;}
 for(int j=0;j<nb;j++){float w=-1e20;for(int i=0;i<na;i++){br[j]+=mat[i][j]*ca[i]/160.f;w=std::max(w,mat[i][j]);}br[j]=br[j]*.85f+.15f*w;}
 std::sort(ia.begin(),ia.end(),[&](int x,int y){return ar[x]>ar[y];});
 std::sort(ib.begin(),ib.end(),[&](int x,int y){return br[x]<br[y];});
 ia.erase(std::remove(ia.begin(),ia.end(),sel),ia.end());ia.insert(ia.begin(),sel);
 ia.resize(std::min(DEEP_A,(int)ia.size()));ib.resize(std::min(DEEP_B,(int)ib.size()));
 // P3: make sure the mixture prediction columns are part of the deep grid.
 if(mix)for(int k=0;k<mix->n;k++){
  int pc=predCol[k];if(pc<0)continue;
  bool in=false;for(int y=0;y<(int)ib.size();y++)if(ib[y]==pc){in=true;break;}
  if(in)continue;
  if((int)ib.size()<DEEP_B)ib.push_back(pc);else ib.back()=pc;
 }
 float deep[DEEP_A][DEEP_B];int nr=ia.size(),nc=ib.size();
 int fixedDone=0;bool cut=false;
 for(int x=0;x<nr&&!cut;x++)for(int y=0;y<nc;y++){
  if(FIXED_SEARCH){if(fixedDone>=FIXED_CELLS){cut=true;break;}}
  else if(budget_left() < g_minLeft){cut=true;break;}
  fixedDone++;
  State n=s;step_as(n,me,pa.a[ia[x]],pb.a[ib[y]]);
  float v=eval(n)*(me==0?1:-1)*.25f;
  for(int depth=0;depth<DEEP_PLIES&&!n.done;depth++){
   Orders aa,bb;
   aa=improve(n,me,aa,bb);bb=improve(n,1-me,bb,aa);
   Orders aa2=improve(n,me,aa,bb);
   step_as(n,me,aa2,bb);
   v+=eval(n)*(me==0?1:-1)*(depth==0?.30f:.45f);
  }
  deep[x][y]=n.done?eval(n)*(me==0?1:-1):v;
 }
 if(cut){
  // 预算/格子数用尽：只保留已经算完的整行（行内全部算完才会进下一行），
  // 继续用这些深层结果做矩阵选择。旧行为是直接丢掉深层结果、退回浅层选择：
  // 在慢机器或按墙上时钟计时的环境里，等于白烧掉已经花掉的预算。
  nr=fixedDone/nc;
  if(nr<=0){
#if BOT_TRACE
   double tEnd=budget_used();
   std::fprintf(stderr,"DEEP_CTX t=%d me=%d allow=1 cut=2 done=%d na=%d nb=%d nr=0 nc=%d setup=%.2f cand=%.2f mat=%.2f deep=%.2f used=%.2f left=%.1f\n",
    s.turn,me,fixedDone,na,nb,nc,tSetup,tCand-tSetup,tMat-tCand,tEnd-tMat,tEnd,budget_left());
#endif
   return pa.a[sel];
  }
 }
 std::fill(sa,sa+32,0);std::fill(sb,sb+32,0);std::fill(ca,ca+32,0);std::fill(cb,cb+32,0);bi=bj=0;
 for(int it=0;it<200;it++){
  ca[bi]++;cb[bj]++;
  for(int i=0;i<nr;i++)sa[i]+=deep[i][bj];
  for(int j=0;j<nc;j++)sb[j]+=deep[bi][j];
  bi=bj=0;for(int i=1;i<nr;i++)if(sa[i]>sa[bi])bi=i;for(int j=1;j<nc;j++)if(sb[j]<sb[bj])bj=j;
 }
 // P3 deep layer: same bayes/robust blend, evaluated on the 3-ply rollouts.
 int dpc[4]={-1,-1,-1,-1};
 if(mix)for(int k=0;k<mix->n;k++){int pc=predCol[k];if(pc<0)continue;
  for(int y=0;y<nc;y++)if(ib[y]==pc){dpc[k]=y;break;}}
 float vrd[DEEP_A],vbd[DEEP_A];
 float availwD=0.f;
 if(mix)for(int k=0;k<mix->n;k++)if(mix->p[k]&&dpc[k]>=0)availwD+=mix->w[k];
 for(int i=0;i<nr;i++){
  float r=0,w=1e20;for(int j=0;j<nc;j++){r+=deep[i][j]*cb[j]/200.f;w=std::min(w,deep[i][j]);}
  vrd[i]=.85f*r+.15f*w;
  float bq=0;
  if(mix&&availwD>1e-6f)for(int k=0;k<mix->n;k++)if(mix->p[k]&&dpc[k]>=0)bq+=mix->w[k]*deep[i][dpc[k]];
  vbd[i]=availwD>1e-6f?bq/availwD:vrd[i];
 }
 int abest2=0,arob2=0;
 for(int i=1;i<nr;i++){if(vbd[i]>vbd[abest2])abest2=i;if(vrd[i]>vrd[arob2])arob2=i;}
 float deltaD=vbd[abest2]-vbd[arob2];
 float lam2=0.f;
 if(mix&&mix->strength>0.f){
#if P3_DELTA_GATE
  lam2=mix->strength*std::clamp((deltaD-DELTA_MIN)/DELTA_SPAN,0.f,1.f);
#else
  lam2=mix->strength;
#endif
 }
 int row=0;float bestv=-1e20;
 for(int i=0;i<nr;i++){
  float v=(1.f-lam2)*vrd[i]+lam2*vbd[i];
  if(v>bestv){bestv=v;row=i;}
 }
#if EXEC_SAMPLE
 {
  uint64_t xs=exec_seed(s,me);
  bool exploit=lam2>0.001f&&(int)(exec_next(xs)%1000)<int(lam2*1000.f);
  if(exploit)row=abest2;
  else{
   int tot=0;for(int i=0;i<nr;i++)tot+=ca[i];
   if(tot>0){int r=int(exec_next(xs)%(uint64_t)tot),acc=0;
    for(int i=0;i<nr;i++){acc+=ca[i];if(r<acc){row=i;break;}}}
  }
 }
#endif
 sel=ia[row];
 p2::set_meta((double)deltaD,(double)lam2,(double)(mix?mix->strength:0.f));
#if BOT_TRACE
 double tEnd=budget_used();
 std::fprintf(stderr,"DEEP_CTX t=%d me=%d allow=1 cut=%d done=%d na=%d nb=%d nr=%d nc=%d setup=%.2f cand=%.2f mat=%.2f deep=%.2f used=%.2f left=%.1f\n",
  s.turn,me,cut?1:0,fixedDone,na,nb,nr,nc,tSetup,tCand-tSetup,tMat-tCand,tEnd-tMat,tEnd,budget_left());
#endif
 return pa.a[sel];
}


// ---- Opponent type policies (independent copies, P2) ----------------
// Source: bots/half2/qwen-3.8-max.cpp (rule/siege style) and
// bots/half2/gpt-6.1-sol.cpp (search/defense style).  Kept in their own
// namespaces so changes to our own policy cannot contaminate the models.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmisleading-indentation"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#endif
namespace model_qwen {
// bot.cpp —— 坦克大战（策略型，不做搜索）
//
// 上半场的教训：带 max-min 搜索的版本每回合烧 26 CPU 毫秒却排在基准之下，而成绩表里
// 第 5 名每回合只用 0.5 毫秒。这个游戏的胜负手是"攻城竞速 + 星星等级差"，是长期规划
// 问题，2~3 层的战术搜索看不见它，反而让车变得畏缩（任何动作都被假想的全知对手惩罚）。
// 所以这一版完全不做搜索：分工 + 明确的优先级规则，每回合只用几十微秒。
//
// 三条主线：
//   攻城 —— 一辆车去对方基地的炮位（<=2 格且炮线通 = 每回合稳定 1 点伤害），路上先用炮开砖。
//   防守 —— 对方有车瞄着我方基地时，派一辆车去挡炮线 / 打那辆车。
//   争星 —— 场上有星就派一辆确实更近的车去吃；2 级快速型（5 血、不装填、两步）能碾压 1 血车。
#include "tank.hpp"

#include <algorithm>
#include <cstring>

using namespace tank;

static const int INF = 9999;

// ---------------------------------------------------------------- 场
static int g_datt[2][CELLS];          // [seat] 到"能打到对方基地的炮位"的代价（砖算 3 步）
static int g_dsup[CELLS];             // 到最近补给点的步数
static int g_dsp[MAX_SUPPLY][CELLS];  // 到第 k 个补给点的步数（分工时按点分配，避免都挤一个点）
static int g_tgt[6];                  // R_STAR 的车去哪个补给点
static int g_dhunt[2][CELLS];         // [seat] 到最近敌方坦克的步数
static int g_ddef[2][CELLS];          // [seat] 到拦截点（挡炮线 / 打攻城车）的步数
static bool g_need_def[2];
static int g_attacker_dist[2];        // [seat] 对方攻城车到我方基地的距离（没有则 INF）
static unsigned char g_threat[CELLS]; // 本回合会有子弹飞到这格
static unsigned char g_exp[2][CELLS]; // [seat] 这格在对方能开炮的车的炮线上
static unsigned char g_mine[CELLS];   // 这格有我方车
static bool g_has_star;

enum Role { R_SIEGE = 0, R_DEF, R_STAR, R_HUNT };
static int g_role[6];

// ---------------------------------------------------------------- 基础几何
// 连坦克一起看：从 pos 到 base 的炮线是否通，返回距离。
static int shot_now(const State& s, int pos, int base) {
    int best = INF;
    for (int d = 0; d < 4; ++d) {
        int c = pos, n = 0;
        for (;;) {
            c += DIR_DELTA[d];
            if (++n > 8) break;
            if (c == base) { if (n < best) best = n; break; }
            const uint8_t g = s.grid[c];
            if (g != EMPTY && g != WATER) break;
            if (tank_at(s, c) >= 0) break;
        }
    }
    return best;
}

// 只看地形：从 pos 打到 base 的攻城代价（最多允许一堵砖），打不到返回 INF。
static int ray_cost(const State& s, int pos, int base) {
    int best = INF;
    for (int d = 0; d < 4; ++d) {
        int c = pos, n = 0, nb = 0;
        for (;;) {
            c += DIR_DELTA[d];
            if (++n > 5) break;
            if (c == base) {
                const int cost = 3 * nb + 2 * (n > 2 ? n - 2 : 0);
                if (cost < best) best = cost;
                break;
            }
            const uint8_t g = s.grid[c];
            if (g == EMPTY || g == WATER) continue;
            if (g == BRICK) { if (++nb > 1) break; continue; }
            break;
        }
    }
    return best;
}

// ---------------------------------------------------------------- 场计算
static void bfs_cost(const State& s, const unsigned char* src, int* dist) {
    static int q[CELLS];
    for (int c = 0; c < CELLS; ++c) dist[c] = INF;
    int head = 0, tail = 0;
    for (int c = 0; c < CELLS; ++c)
        if (src[c]) { dist[c] = 0; q[tail++] = c; }
    while (head < tail) {
        const int c = q[head++];
        for (int k = 0; k < 4; ++k) {
            const int nb = c + DIR_DELTA[k];
            const uint8_t g = s.grid[nb];
            if (g != EMPTY && g != BRICK) continue;
            if (dist[nb] > dist[c] + 1) { dist[nb] = dist[c] + 1; q[tail++] = nb; }
        }
    }
}

static void compute_fields(const State& s, int me) {
    static unsigned char src[CELLS];
    for (int c = 0; c < CELLS; ++c) {
        g_threat[c] = 0; g_exp[0][c] = 0; g_exp[1][c] = 0; g_mine[c] = 0; src[c] = 0;
    }
    for (int i = 0; i < 6; ++i)
        if (s.tank[i].alive && seat_of(i) == me) g_mine[s.tank[i].pos] = 1;

    // 已在飞的子弹：本回合两个小步会飞到哪
    for (int k = 0; k < s.n_bullets; ++k) {
        const Bullet& b = s.bullet[k];
        int c = b.pos;
        for (int st = 0; st < 2; ++st) {
            c += DIR_DELTA[b.dir];
            if (c < 0 || c >= CELLS) break;
            g_threat[c] = 1;
            const uint8_t g = s.grid[c];
            if (g != EMPTY && g != WATER) break;
            if (tank_at(s, c) >= 0) break;
        }
    }
    // 对方能开炮的车，炮线前 5 格是危险格（站上去就是面对面互射，子弹互相抵消、白送节奏）
    for (int i = 0; i < 6; ++i) {
        if (!s.tank[i].alive || !can_fire(s, i)) continue;
        const int victim = 1 - seat_of(i);
        for (int d = 0; d < 4; ++d) {
            int c = s.tank[i].pos;
            for (int n = 0; n < 5; ++n) {
                c += DIR_DELTA[d];
                if (c < 0 || c >= CELLS) break;
                const uint8_t g = s.grid[c];
                if (g == BRICK || g == STEEL || g == OUTSIDE || g == BASE0 || g == BASE1) break;
                g_exp[victim][c] = 1;
                if (tank_at(s, c) >= 0) break;
            }
        }
    }

    // 攻城场：炮位 = 从这格沿某方向最多 5 格、途中最多一堵砖就能打到对方基地
    for (int seat = 0; seat < 2; ++seat) {
        const int base = s.base_pos[1 - seat];
        for (int c = 0; c < CELLS; ++c) src[c] = 0;
        const int n = s.P.size;
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                const int c = cell_of(x, y);
                if (s.grid[c] != EMPTY) continue;
                if (ray_cost(s, c, base) < INF) src[c] = 1;
            }
        bfs_cost(s, src, g_datt[seat]);
    }

    // 补给点场：既算"到最近补给点"，也算"到第 k 个补给点"
    for (int c = 0; c < CELLS; ++c) src[c] = 0;
    for (int k = 0; k < s.n_supply; ++k) src[s.supply[k]] = 1;
    bfs_cost(s, src, g_dsup);
    for (int k = 0; k < s.n_supply; ++k) {
        for (int c = 0; c < CELLS; ++c) src[c] = 0;
        src[s.supply[k]] = 1;
        bfs_cost(s, src, g_dsp[k]);
    }
    g_has_star = s.star_mask != 0;

    // 猎杀场：到最近的敌方坦克
    for (int seat = 0; seat < 2; ++seat) {
        for (int c = 0; c < CELLS; ++c) src[c] = 0;
        for (int i = 0; i < 6; ++i)
            if (s.tank[i].alive && seat_of(i) != seat) src[s.tank[i].pos] = 1;
        bfs_cost(s, src, g_dhunt[seat]);
    }

    // 拦截场：对方有车瞄着 seat 的基地时，把那些车和它们炮线上的格子当目标
    for (int seat = 0; seat < 2; ++seat) {
        for (int c = 0; c < CELLS; ++c) src[c] = 0;
        const int mybase = s.base_pos[seat];
        int nd = 0, bestd = INF;
        for (int i = 0; i < 6; ++i) {
            if (!s.tank[i].alive || seat_of(i) == seat) continue;
            const int d = shot_now(s, s.tank[i].pos, mybase);
            if (d > 5) continue;
            ++nd;
            if (d < bestd) bestd = d;
            src[s.tank[i].pos] = 1;
            for (int k = 0; k < 4; ++k) {   // 炮线上、我和它之间的空格：站上去就挡住这一炮
                int c = s.tank[i].pos, n = 0;
                for (;;) {
                    c += DIR_DELTA[k];
                    if (++n >= d) break;
                    if (s.grid[c] != EMPTY) break;
                    src[c] = 1;
                }
            }
        }
        g_need_def[seat] = nd > 0;
        g_attacker_dist[seat] = bestd;
        if (nd) bfs_cost(s, src, g_ddef[seat]);
        else for (int c = 0; c < CELLS; ++c) g_ddef[seat][c] = INF;
    }
}

// ---------------------------------------------------------------- 打分
// 这一炮打出去会打到什么。
static int fire_score(const State& s, int i, int d) {
    const int me = seat_of(i), foe = 1 - me;
    int c = s.tank[i].pos;
    int n = 0, bricks = 0;
    for (;;) {
        c += DIR_DELTA[d];
        if (++n > 16) break;
        const int v = tank_at(s, c);
        if (v >= 0) {
            if (seat_of(v) != me) {
                int sc = 900 - 40 * n;
                if (s.tank[v].hp <= 1) sc += 500;          // 一发带走
                if (s.tank[v].level >= 1) sc += 200;       // 打掉对面的等级更值
                return sc;
            }
            return -4000;                                  // 打队友
        }
        if (c == s.base_pos[foe]) return bricks == 0 ? (20000 - 300 * n) : 1200;
        if (c == s.base_pos[me]) return -20000;            // 打自己基地
        const uint8_t g = s.grid[c];
        if (g == BRICK) {
            if (++bricks > 1) return 40;
            // 打掉这堵砖之后炮线就通了？继续往前看能不能到对方基地
            int cc = c, nn = n;
            for (;;) {
                cc += DIR_DELTA[d];
                if (++nn > 6) break;
                if (cc == s.base_pos[foe]) return 1700 - 120 * nn;
                if (cc == s.base_pos[me]) return -3000;
                const uint8_t g2 = s.grid[cc];
                if (g2 == EMPTY || g2 == WATER) continue;
                if (tank_at(s, cc) >= 0) break;
                break;
            }
            return 90;
        }
        if (g == STEEL) return (s.tank[i].level >= 2) ? 60 : -60;
        if (g == OUTSIDE) return -30;
        // 空地 / 水：继续飞
    }
    return -20;
}

static inline int goal_dist(const State& s, int i, int c) {
    int g;
    switch (g_role[i]) {
        case R_DEF:   g = g_ddef[seat_of(i)][c]; break;
        case R_STAR:  g = (g_tgt[i] < s.n_supply) ? g_dsp[g_tgt[i]][c] : g_dsup[c]; break;
        case R_HUNT:  g = g_dhunt[seat_of(i)][c]; break;
        default:      g = g_datt[seat_of(i)][c]; break;
    }
    if (g >= INF) g = 120;
    if (g > 120) g = 120;
    return g;
}

static int score_cmd(const State& s, int i, Cmd cmd) {
    const Tank& t = s.tank[i];
    const int me = seat_of(i);

    if (is_fire(cmd)) return fire_score(s, i, cmd - 5);

    if (cmd == STAY) {
        int sc = 0;
        if (g_threat[t.pos]) sc -= 700;
        if (g_exp[me][t.pos]) sc -= 90;
        if (g_has_star && star_at(s, t.pos) && t.level < s.P.max_level) sc += 3000;
        // 已经占住补给点、就等这批星出在脚下：别动
        if (g_role[i] == R_STAR && g_tgt[i] < s.n_supply && t.pos == s.supply[g_tgt[i]]) sc += 1500;
        return sc;
    }

    const int d1 = is_move(cmd) ? cmd - 1 : (cmd - 9) >> 2;
    const int p = t.pos;
    const int p1 = p + DIR_DELTA[d1];
    int mid = p1, fin = p1;
    if (s.grid[p1] != EMPTY) { mid = p; fin = p; }        // 第一步走不成
    if (is_move2(cmd)) {
        const int d2 = (cmd - 9) & 3;
        const int p2 = mid + DIR_DELTA[d2];
        if (s.grid[p2] == EMPTY) fin = p2;
    }

    int sc = 130 * (goal_dist(s, i, p) - goal_dist(s, i, fin));

    if (g_threat[fin]) sc -= 900;                          // 走进子弹的落点（必中，一定要躲）
    if (g_threat[mid]) sc -= 500;
    if (g_threat[p]) sc += 400;                            // 离开子弹的落点
    // 面对面互射 = 子弹互相抵消、谁也不赚。但这只是"不划算"，不能压过推进：
    // 上半场就是这一项给得太大，结果三辆车在原地横着挪、永远到不了对方基地。
    if (g_exp[me][fin]) sc -= 0;
    if (g_exp[me][p]) sc += 0;

    if (g_mine[fin]) sc -= 200;                            // 和队友抢格（会双双走不成）
    if (g_has_star && star_at(s, fin) && t.level < s.P.max_level) sc += 2500;
    if (is_move2(cmd) && fin != mid) sc += 25;             // 快速型一回合两步
    return sc;
}

// ---------------------------------------------------------------- 分工
// 下一批星星还要几个回合末才出（已经出在场上则返回 0）。
static int star_wait(const State& s) {
    if (s.star_mask) return 0;
    const int nt = s.turn + 1;
    if (nt < s.P.supply_first) return s.P.supply_first - nt;
    const int k = (nt - s.P.supply_first) % s.P.supply_period;
    return k == 0 ? 0 : s.P.supply_period - k;
}

static void assign_roles(const State& s, int me) {
    for (int k = 0; k < 6; ++k) { g_role[k] = R_HUNT; g_tgt[k] = 0; }
    int alive[3], na = 0;
    for (int t = 0; t < 3; ++t) {
        const int i = tank_id(me, t);
        if (s.tank[i].alive) alive[na++] = i;
    }
    if (na == 0) return;

    auto tt = [&](int i, const int* field) {
        int d = field[s.tank[i].pos];
        if (d >= INF) d = 200;
        return double(d) / s.P.types[type_of(i)].speed;
    };
    bool used[6] = {};

    // ---- 1) 攻城永远先留一辆 ----
    // 基地每回合最多掉 1 血，两边都在攻城就是平局节奏；只有我攻城、对方不攻才是赢。
    // 所以哪怕基地正挨打，也必须留一辆去啃对方基地，否则会输在基地血量这个第一顺位比较项上。
    {
        int best = -1; double bv = 1e18;
        for (int k = 0; k < na; ++k) { const int i = alive[k]; const double v = tt(i, g_datt[me]); if (v < bv) { bv = v; best = i; } }
        if (best >= 0) { g_role[best] = R_SIEGE; used[best] = true; }
    }

    // ---- 2) 防守：对方有车瞄着我方基地 ----
    if (g_need_def[me]) {
        int best = -1; double bv = 1e18;
        for (int k = 0; k < na; ++k) { const int i = alive[k]; if (used[i]) continue; const double v = tt(i, g_ddef[me]); if (v < bv) { bv = v; best = i; } }
        if (best >= 0) { g_role[best] = R_DEF; used[best] = true; }
    }

    // ---- 3) 争星：只用剩下的一辆 ----
    // 这是本局的胜负手（2 级车能碾压 1 血车），而且必须按"点"分配，否则几辆车挤同一个点。
    // 没出星但一批快到了也要提前占位：出星那回合站在点上，下一回合末就吃到。
    const int wait = star_wait(s);
    if (wait <= 12) {
        int nk = 0, ks[MAX_SUPPLY];
        for (int k = 0; k < s.n_supply; ++k) {
            const bool has = (s.star_mask >> k) & 1;
            if (has || wait <= 12) ks[nk++] = k;
        }
        bool taken[MAX_SUPPLY] = {}; int sent = 0;
        for (int a = 0; a < na; ++a) {
            const int i = alive[a];
            if (used[i] || s.tank[i].level >= s.P.max_level) continue;
            int bk = -1; double bv = 1e18;
            for (int q = 0; q < nk; ++q) {
                const int k = ks[q];
                if (taken[k]) continue;
                const double v = tt(i, g_dsp[k]);
                const double adj = ((s.star_mask >> k) & 1) ? v : v + 1.0;   // 已出星的点更急
                if (adj < bv) { bv = adj; bk = k; }
            }
            if (bk < 0) continue;
            taken[bk] = true;
            g_role[i] = R_STAR; g_tgt[i] = bk; used[i] = true;
            if (++sent >= 2) break;
        }
    }
    // 剩下的：也去攻城（打基地才是胜负），别在中路和对面换命
    for (int k = 0; k < na; ++k) if (!used[alive[k]]) g_role[alive[k]] = R_SIEGE;
}

// ---------------------------------------------------------------- 对外接口
void init(const State& s, int me) { (void)s; (void)me; }

Orders decide(const State& s, int me) {
    Orders orders;
    compute_fields(s, me);
    assign_roles(s, me);

    for (int t = 0; t < 3; ++t) {
        const int i = tank_id(me, t);
        if (!s.tank[i].alive) { orders.cmd[t] = STAY; continue; }
        Cmd list[N_CMDS];
        const int n = legal_commands(s, i, list);
        int bestk = 0, bestsc = score_cmd(s, i, list[0]);
        for (int k = 1; k < n; ++k) {
            const int sc = score_cmd(s, i, list[k]);
            if (sc > bestsc) { bestsc = sc; bestk = k; }
        }
        orders.cmd[t] = list[bestk];
    }
    return orders;
}

}
namespace model_sol {
// Final second-half bot. Rapid upgrade and siege, two flexible defenders.
// Supply assignment distinguishes travel from waiting, including before turn 10.
// A destructible cell can itself be a future firing position: seed its ray cost
// BEFORE charging for that wall, then charge demolition when walking into it.
// Enemy-occupied firing cells are excluded, and blockers add siege-ray cost.
// Distant shots at mobile tanks have exponentially declining expected value.
// Weighted path fields include the cost of opening brick/steel corridors.
// All tactical transitions use the authoritative simultaneous-action engine.
// Opponent response weights come from regret matching; risk tolerance follows
// its demonstrated upgrade progress. The final choice includes a second turn.
#include "tank.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>
#include <vector>
using namespace tank;
namespace {
constexpr float INF=10000;
struct Context { const State* root; float attack[6][CELLS],supply[6][MAX_SUPPLY][CELLS],wall[2][CELLS],defend[6][CELLS]; int goal[6],threat[6]; };
static Context ctx;
static int priorGoal[6],visits[6][CELLS];
float walkCost(const State&s,int i,int c){int g=s.grid[c];float v=i%3==FAST?.56f:1.f;if(g==EMPTY)return v;if(g==BRICK||(g==STEEL&&s.tank[i].level>=2))return v+3.4f;return INF;}
void flood(const State&s,int i,float*dis){using Node=std::pair<float,int>;std::priority_queue<Node,std::vector<Node>,std::greater<Node>>q;for(int y=0;y<s.P.size;y++)for(int x=0;x<s.P.size;x++){int c=cell_of(x,y);if(dis[c]<INF)q.push({dis[c],c});}while(!q.empty()){auto[v,c]=q.top();q.pop();if(v!=dis[c])continue;float cost=walkCost(s,i,c);if(cost>=INF)continue;for(int d=0;d<4;d++){int n=c+DIR_DELTA[d];if(walkCost(s,i,n)>=INF)continue;float z=v+cost;if(z<dis[n]){dis[n]=z;q.push({z,n});}}}}
// Goals: -1 attacks the base; -2 intercepts an assigned threat; 0..2 seek supplies.
void prepare(const State&s){ctx.root=&s;for(int i=0;i<6;i++){float*a=ctx.attack[i];std::fill(a,a+CELLS,INF);int base=s.base_pos[1-i/3];for(int d=0;d<4;d++){float walls=0;int r=0;for(int c=base+DIR_DELTA[d];s.grid[c]!=OUTSIDE;c+=DIR_DELTA[d]){r++;int g=s.grid[c];if(g==BASE0||g==BASE1||(g==STEEL&&s.tank[i].level<2))break;int j=tank_at(s,c);
if((g==EMPTY||g==BRICK||g==STEEL)&&(j<0||j==i))a[c]=walls+.85f*r;
if(g==BRICK||g==STEEL)walls+=3.4f;
if(j>=0&&j!=i)walls+=j/3==i/3?2.f:5.f+1.5f*s.tank[j].hp;}}flood(s,i,a);for(int k=0;k<s.n_supply;k++){float*b=ctx.supply[i][k];std::fill(b,b+CELLS,INF);b[s.supply[k]]=0;flood(s,i,b);}}
int wait=s.turn<10?10-s.turn:20-(s.turn-10)%20;
for(int seat=0;seat<2;seat++){float best=-1e9;int bg[3]={-1,-1,-1};for(int a=-1;a<s.n_supply;a++)for(int b=-1;b<s.n_supply;b++)for(int c=-1;c<s.n_supply;c++){int gs[3]={a,b,c};if((a>=0&&a==b)||(a>=0&&a==c)||(b>=0&&b==c))continue;float v=0;bool valid=true;for(int t=0;t<3;t++){int i=3*seat+t,k=gs[t];const auto&tk=s.tank[i];int p=tk.alive?tk.pos:s.spawn[i];float av=18-1.35f*ctx.attack[i][p];if(k<0){v+=av*(t==0?2.5f:1.f);continue;}if(tk.level>=2||(t==0&&tk.level>=1)){valid=false;break;}float dis=ctx.supply[i][k][p];int w=(s.star_mask>>k&1)?0:wait;float sv=(tk.level==0?30.f:24.f)-2.4f*dis-(s.turn<10?.7f:2.4f)*std::max(0.f,float(w)-dis)-.6f*dis;if(priorGoal[i]==k)sv+=1.1f;if(!tk.alive)sv-=4;v+=sv*(t==0?2.5f:1.f);}if(valid&&v>best){best=v;for(int t=0;t<3;t++)bg[t]=gs[t];}}for(int t=0;t<3;t++)ctx.goal[3*seat+t]=bg[t];}
for(int seat=0;seat<2;seat++) {
 std::vector<std::pair<float,int>> threats;
 for(int i=3*seat;i<3*seat+3;i++)ctx.threat[i]=-1;
 for(int j=3*(1-seat);j<3*(1-seat)+3;j++)if(s.tank[j].alive) {
  int p=s.tank[j].pos,base=s.base_pos[seat],dy=std::abs(cell_y(p)-cell_y(base));float severity=8-dy;
  if(cell_x(p)==cell_x(base)||cell_y(p)==cell_y(base)) {
   int de=cell_x(p)==cell_x(base)?(base>p?STRIDE:-STRIDE):(base>p?1:-1);int walls=0;
   for(int c=p+de;c!=base;c+=de){if(s.grid[c]==BRICK)walls++;if(s.grid[c]==STEEL)walls+=5;}if(walls<=1)severity+=9;
  }if(dy<8&&severity>0)threats.push_back({severity,j});
 }std::sort(threats.rbegin(),threats.rend());
 for(int k=0;k<std::min(2,int(threats.size()));k++){
  int threat=threats[k].second;if(k>0&&threats[k].first<4)break;
  int besti=-1;float bestcost=1e9;
  for(int i=3*seat;i<3*seat+3;i++)if(ctx.goal[i]!=-2){
   float dis[CELLS];std::fill(dis,dis+CELLS,INF);int target=s.tank[threat].pos;
   for(int d=0;d<4;d++){float walls=0;for(int c=target+DIR_DELTA[d],r=1;r<=8;c+=DIR_DELTA[d],r++) {
    int g=s.grid[c];if(g==OUTSIDE||g==BASE0||g==BASE1||(g==STEEL&&s.tank[i].level<2))break;
    if(g==BRICK||g==STEEL)walls+=3.4f;if(g==EMPTY)dis[c]=walls+.6f*r;
   }}flood(s,i,dis);int p=s.tank[i].alive?s.tank[i].pos:s.spawn[i];float cost=dis[p];
   if(!s.tank[i].alive)cost+=respawn_in(s,i);if(ctx.attack[i][p]<2.5f&&s.tank[i].level>=1)cost+=16;if(i%3==FAST)cost+=20;
   if(cost<bestcost){bestcost=cost;besti=i;std::copy(dis,dis+CELLS,ctx.defend[i]);}
  }if(besti>=0&&bestcost<20){ctx.goal[besti]=-2;ctx.threat[besti]=threat;}
 }
}
for(int seat=0;seat<2;seat++){std::fill(ctx.wall[seat],ctx.wall[seat]+CELLS,0);for(int i=3*seat;i<3*seat+3;i++){int p=s.tank[i].alive?s.tank[i].pos:s.spawn[i];const float*dis=ctx.goal[i]==-2?ctx.defend[i]:(ctx.goal[i]<0?ctx.attack[i]:ctx.supply[i][ctx.goal[i]]);for(int d=0;d<4;d++){int n=p+DIR_DELTA[d];if(s.grid[n]==BRICK||(s.grid[n]==STEEL&&s.tank[i].level>=2))ctx.wall[seat][n]=std::max(ctx.wall[seat][n],std::max(0.f,dis[p]-dis[n])*.85f);}int base=ctx.goal[i]==-2?s.tank[ctx.threat[i]].pos:s.base_pos[1-seat];if(cell_x(p)==cell_x(base)||cell_y(p)==cell_y(base)){int delta=cell_x(p)==cell_x(base)?(base>p?STRIDE:-STRIDE):(base>p?1:-1);for(int c=p+delta;c!=base;c+=delta){if(s.grid[c]==OUTSIDE||(s.grid[c]==STEEL&&s.tank[i].level<2))break;if(s.grid[c]==BRICK||s.grid[c]==STEEL)ctx.wall[seat][c]=std::max(ctx.wall[seat][c],ctx.goal[i]==-2?12.f:4.5f);}}}}}
float position(const State&s,int i){const auto&t=s.tank[i];if(!t.alive)return -3.f*respawn_in(s,i);float v=18-1.35f*ctx.attack[i][t.pos];int k=ctx.goal[i];if(k==-2)v=60-4.2f*ctx.defend[i][t.pos];if(k>=0&&t.level<2&&t.level==ctx.root->tank[i].level)v=(t.level==0?30.f:24.f)-2.4f*ctx.supply[i][k][t.pos];v=std::max(-35.f,v);if(t.pos!=ctx.root->tank[i].pos)v-=std::min(2.f,visits[i][t.pos]*.12f);for(int j=3*(1-i/3);j<3*(1-i/3)+3;j++)if(!s.tank[j].alive&&s.spawn[j]==t.pos&&respawn_in(s,j)<=2)v-=280;return v;}
float evaluation(const State&s,int me){if(s.done)return s.winner<0?0:(s.winner==me?100000.f:-100000.f);float vals[2]={};for(int seat=0;seat<2;seat++){vals[seat]=70.f*s.base_hp[seat]+10.f*s.kills[seat]+1.5f*s.stars_eaten[seat];for(int i=3*seat;i<3*seat+3;i++){const Tank&t=s.tank[i];if(t.alive)vals[seat]+=35+48.f*t.level+18.f*t.hp+position(s,i);else vals[seat]+=position(s,i);}}
int occ[CELLS];std::fill(occ,occ+CELLS,-1);for(int i=0;i<6;i++)if(s.tank[i].alive)occ[s.tank[i].pos]=i;for(int b=0;b<s.n_bullets;b++){const auto&bl=s.bullet[b];int seat=bl.owner/3;for(int c=bl.pos+DIR_DELTA[bl.dir],r=1;r<=s.P.size+1;c+=DIR_DELTA[bl.dir],r++){int g=s.grid[c];if(g==OUTSIDE)break;if(g==BRICK||g==STEEL){if(g==BRICK||bl.steel)vals[seat]+=ctx.wall[seat][c]/(1+.12f*r);break;}if(g==BASE0||g==BASE1){int target=g-BASE0;vals[target]-=30.f/(1+.18f*r);break;}int j=occ[c];if(j>=0){float danger=(s.tank[j].hp<=1?25.f:12.f)*std::pow(.55f,float(r-1));int exits=0;for(int d=0;d<4;d++)if((d/2)!=(bl.dir/2)&&s.grid[c+DIR_DELTA[d]]==EMPTY&&occ[c+DIR_DELTA[d]]<0)exits++;if(exits==0)danger=std::max(danger,(s.tank[j].hp<=1?20.f:10.f)/(1+.25f*r));vals[j/3]-=danger;break;}}}
if(s.wall_hash!=ctx.root->wall_hash)for(int c=0;c<CELLS;c++)if((ctx.root->grid[c]==BRICK||ctx.root->grid[c]==STEEL)&&s.grid[c]==EMPTY)for(int seat=0;seat<2;seat++)vals[seat]+=ctx.wall[seat][c];return vals[me]-vals[1-me];}
struct Choice{Orders o;float value;};
std::vector<Choice>choices(const State&s,int seat,int limit,const Orders&other){std::vector<std::pair<float,Cmd>>ls[3];for(int t=0;t<3;t++){Cmd legal[N_CMDS];int n=legal_commands(s,3*seat+t,legal);for(int j=0;j<n;j++){Orders o;o.cmd[t]=legal[j];State z=s;step_as(z,seat,o,other);ls[t].push_back({evaluation(z,seat),legal[j]});}std::stable_sort(ls[t].begin(),ls[t].end(),[](auto a,auto b){return a.first>b.first;});if(ls[t].size()>7)ls[t].resize(7);}std::vector<Choice>out;for(auto a:ls[0])for(auto b:ls[1])for(auto c:ls[2]){Orders o;o.cmd[0]=a.second;o.cmd[1]=b.second;o.cmd[2]=c.second;State z=s;step_as(z,seat,o,other);out.push_back({o,evaluation(z,seat)});}std::stable_sort(out.begin(),out.end(),[](const Choice&a,const Choice&b){return a.value>b.value;});if(int(out.size())>limit)out.resize(limit);return out;}
Orders greedy(const State&s,int seat,const Orders&other){Orders o;for(int pass=0;pass<2;pass++)for(int t=0;t<3;t++){Cmd legal[N_CMDS];int n=legal_commands(s,3*seat+t,legal);float best=-1e9;Cmd bc=0;for(int k=0;k<n;k++){Orders a=o;a.cmd[t]=legal[k];State z=s;step_as(z,seat,a,other);float v=evaluation(z,seat);if(v>best){best=v;bc=legal[k];}}o.cmd[t]=bc;}return o;}
}
void init(const State&,int){std::fill(priorGoal,priorGoal+6,-1);for(auto&row:visits)std::fill(row,row+CELLS,0);}
Orders decide(const State&s,int me){prepare(s);float sophistication=std::clamp((s.stars_eaten[1-me]-1)*.5f,0.f,1.f); float rootRisk=.75f-.45f*sophistication, continuationRisk=.8f-.4f*sophistication;Orders idle;auto enemy=choices(s,1-me,24,idle);auto seeds=enemy;
for(int b=0;b<std::min(2,int(seeds.size()));b++)for(int t=0;t<3;t++) {
 Cmd legal[N_CMDS];int n=legal_commands(s,3*(1-me)+t,legal);
 for(int k=0;k<n;k++){Orders o=seeds[b].o;o.cmd[t]=legal[k];
  if(std::none_of(enemy.begin(),enemy.end(),[&](const Choice&z){return z.o==o;}))enemy.push_back({o,0});
 }
}
auto mine=choices(s,me,60,enemy[0].o);auto quiet=choices(s,me,10,idle);for(auto a:quiet)if(std::none_of(mine.begin(),mine.end(),[&](const Choice&b){return a.o==b.o;}))mine.push_back(a);struct Ranked{int index;float value;int response;};std::vector<Ranked>rank;
 int n=mine.size(),m=enemy.size();std::vector<float> matrix(n*m);
 for(int a=0;a<n;a++)for(int b=0;b<m;b++){State z=s;step_as(z,me,mine[a].o,enemy[b].o);matrix[a*m+b]=evaluation(z,me);}
 std::vector<float> r1(n),r2(m),p1(n),p2(m),avg2(m),u1(n),u2(m);
 for(int iter=0;iter<80;iter++) {
  float sum1=0,sum2=0;for(int a=0;a<n;a++)sum1+=std::max(0.f,r1[a]);for(int b=0;b<m;b++)sum2+=std::max(0.f,r2[b]);
  for(int a=0;a<n;a++)p1[a]=sum1>1e-5?std::max(0.f,r1[a])/sum1:1.f/n;
  for(int b=0;b<m;b++){p2[b]=sum2>1e-5?std::max(0.f,r2[b])/sum2:1.f/m;avg2[b]+=p2[b];}
  std::fill(u1.begin(),u1.end(),0);std::fill(u2.begin(),u2.end(),0);float v=0;
  for(int a=0;a<n;a++)for(int b=0;b<m;b++){float x=matrix[a*m+b];u1[a]+=p2[b]*x;u2[b]-=p1[a]*x;}
  for(int a=0;a<n;a++)v+=p1[a]*u1[a];for(int a=0;a<n;a++)r1[a]+=u1[a]-v;for(int b=0;b<m;b++)r2[b]+=u2[b]+v;
 }
 for(int a=0;a<n;a++){float worst=1e9,sum=0;int wi=0;for(int b=0;b<m;b++){float v=matrix[a*m+b];if(v<worst){worst=v;wi=b;}sum+=v*avg2[b]/80;}
 rank.push_back({a,rootRisk*worst+(1-rootRisk)*sum,wi});}
 std::stable_sort(rank.begin(),rank.end(),[](auto a,auto b){return a.value>b.value;});Orders result=mine[rank[0].index].o;float best=-1e9;for(int k=0;k<std::min(8,int(rank.size()));k++){if(budget_left()<12)break;auto r=rank[k];float worst=1e9,sum=0;int responses[3]={r.response,0,int(enemy.size())>1?1:0};for(int b:responses){if(budget_left()<6)return result;State z=s;step_as(z,me,mine[r.index].o,enemy[b].o);float v=evaluation(z,me);if(!z.done){Orders eo=greedy(z,1-me,idle),mo=greedy(z,me,eo);eo=greedy(z,1-me,mo);mo=greedy(z,me,eo);State q=z;step_as(q,me,mo,eo);v=.35f*v+.65f*evaluation(q,me);}worst=std::min(worst,v);sum+=v;}float value=.8f*(continuationRisk*worst+(1-continuationRisk)*sum/3)+.2f*r.value;if(value>best){best=value;result=mine[r.index].o;}}for(int i=0;i<6;i++){priorGoal[i]=ctx.goal[i];if(s.tank[i].alive)visits[i][s.tank[i].pos]++;}return result;}

}
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

// ---- P2: multi-type posterior + online unknown candidate model ----------
namespace p2 {
using namespace tank;
constexpr int NA=3;                 // known types: 0=Astra, 1=Sol, 2=Qwen
constexpr int U=3;                  // unknown
constexpr double EPS_MISS=0.001;    // deterministic model that missed
constexpr double GAMMA=0.90;        // forgetting
constexpr double UNKFLOOR=0.10;     // minimum unknown probability
constexpr double LUNKFLOOR=0.03;    // unknown likelihood floor (catch-all)
constexpr double P_TOP=0.50;        // exploit only when a known type is this likely
constexpr double P_CONF=0.45;       // and unknown mass is below 1-P_CONF
struct Prev { Orders o; bool valid=false; };
Prev prev[NA];
Orders prevUnk; bool prevUnkValid=false;
double lb[4]={};
float freq[3][N_CMDS]={};           // per enemy type command frequency (online)
int hitCnt[NA]={},hitSum[NA]={},hitRing[NA][8]={},hitPos[NA]={};
int unkCnt=0,unkSum=0,unkRing[8]={},unkPos=0;
int obsCount=0;
double lastL[4]={1,1,1,1};
long long lastMatch=0,lastTested=0;
bool lastUnkHit=false,lastTimeout=false;
// P3 metadata written by the decision core (read by the next turn's VOC gate).
double lastDelta=0,lastLam=0,lastStrength=0;
void set_meta(double delta,double lam,double strength){lastDelta=delta;lastLam=lam;lastStrength=strength;}

void reset(const State&s,int me){
 lb[0]=std::log(0.30);lb[1]=std::log(0.10);lb[2]=std::log(0.10);lb[3]=std::log(0.50);
 for(int k=0;k<NA;k++){prev[k].valid=false;prev[k].o=Orders{};}
 prevUnk=Orders{};prevUnkValid=false;
 std::memset(freq,0,sizeof(freq));
 for(int k=0;k<NA;k++){hitCnt[k]=hitSum[k]=hitPos[k]=0;for(int q=0;q<8;q++)hitRing[k][q]=0;}
 unkCnt=unkSum=unkPos=0;for(int q=0;q<8;q++)unkRing[q]=0;
 obsCount=0;
 for(int k=0;k<4;k++)lastL[k]=1;
 lastMatch=lastTested=0;lastUnkHit=false;lastTimeout=false;
 lastDelta=lastLam=lastStrength=0;
 model_sol::init(s,1-me);
 model_qwen::init(s,1-me);
}
void normalize(){
 double m=lb[0];for(int k=1;k<4;k++)m=std::max(m,lb[k]);
 double sum=0;for(int k=0;k<4;k++){lb[k]=std::exp(lb[k]-m);sum+=lb[k];}
 if(sum<=0){for(int k=0;k<4;k++)lb[k]=0.25;}
 else for(int k=0;k<4;k++)lb[k]/=sum;
 // unknown floor + anti-collapse
 if(lb[U]<UNKFLOOR){double rest=1.0-UNKFLOOR;double s2=0;for(int k=0;k<3;k++)s2+=lb[k];
  for(int k=0;k<3;k++)lb[k]=s2>1e-12?lb[k]/s2*rest:rest/3;
  lb[U]=UNKFLOOR;}
 double mx=lb[0];for(int k=1;k<4;k++)mx=std::max(mx,lb[k]);
 if(mx>0.90){const double prior[4]={0.30,0.10,0.10,0.50};for(int k=0;k<4;k++)lb[k]=0.9*lb[k]+0.1*prior[k];}
 double s3=0;for(int k=0;k<4;k++)s3+=lb[k];if(s3>0)for(int k=0;k<4;k++)lb[k]/=s3;
 for(int k=0;k<4;k++)lb[k]=std::log(std::max(1e-12,lb[k]));
}
bool reliable(int k){
 return hitCnt[k]>=2&&(hitSum[k]==hitCnt[k]||(hitCnt[k]>=4&&hitSum[k]*10>=hitCnt[k]*6));
}
bool unkReliable(){
 return unkCnt>=3&&unkSum*10>=unkCnt*4;
}
void weights(double b[4]){
 double m=lb[0];for(int k=1;k<4;k++)m=std::max(m,lb[k]);
 double sum=0;for(int k=0;k<4;k++){b[k]=std::exp(lb[k]-m);sum+=b[k];}
 if(sum<=0)for(int k=0;k<4;k++)b[k]=0.25;else for(int k=0;k<4;k++)b[k]/=sum;
}
Orders astra_predict(const State&s,int me){
 using namespace ai;
 static int saveHist[6][CELLS];static int saveOpen[6];
 for(int i=0;i<6;i++){std::copy(hist[i],hist[i]+CELLS,saveHist[i]);saveOpen[i]=opening[i];}
 g_predicting=true;g_ref_paths=true;g_minLeft=24.0;
 Orders p=decide_core(s,me,nullptr,true);
 g_minLeft=6.0;g_ref_paths=false;g_predicting=false;
 for(int i=0;i<6;i++){std::copy(saveHist[i],saveHist[i]+CELLS,hist[i]);opening[i]=saveOpen[i];}
 return p;
}
Orders unknown_predict(const State&s,int me){
 Orders up;
 for(int t=0;t<3;t++){
  Cmd legal[N_CMDS];int n=legal_commands(s,3*(1-me)+t,legal);
  int best=legal[0];double bv=freq[t][best];
  for(int k=1;k<n;k++)if(freq[t][legal[k]]>bv+1e-9){bv=freq[t][legal[k]];best=legal[k];}
  up.cmd[t]=best;
 }
 return up;
}
void observe(const State&s,int me){
 double L[4]={1,1,1,1};double obsSum=0;int obsN=0;
 for(int k=0;k<NA;k++){
  if(prev[k].valid){
   State t=gLast;step_as(t,me,gLastMine,prev[k].o);
   L[k]=(t==s)?1.0:EPS_MISS;
   obsSum+=L[k];++obsN;
   int hit=(L[k]>=1.0)?1:0;
   if(hitCnt[k]<8){hitRing[k][hitPos[k]]=hit;hitCnt[k]++;hitSum[k]+=hit;hitPos[k]=(hitPos[k]+1)%8;}
   else{hitSum[k]+=hit-hitRing[k][hitPos[k]];hitRing[k][hitPos[k]]=hit;hitPos[k]=(hitPos[k]+1)%8;}
  }
 }
 double neutral=obsN>0?std::max(EPS_MISS,obsSum/obsN):1.0;
 for(int k=0;k<NA;k++)if(!prev[k].valid)L[k]=neutral;
 // test last unknown prediction (metric only)
 lastUnkHit=false;
 if(prevUnkValid){
  State t=gLast;step_as(t,me,gLastMine,prevUnk);lastUnkHit=(t==s);
  int h=lastUnkHit?1:0;
  if(unkCnt<8){unkRing[unkPos]=h;unkCnt++;unkSum+=h;unkPos=(unkPos+1)%8;}
  else{unkSum+=h-unkRing[unkPos];unkRing[unkPos]=h;unkPos=(unkPos+1)%8;}
 }
 Cmd lists[3][N_CMDS];int ne[3];
 for(int t=0;t<3;t++)ne[t]=legal_commands(gLast,3*(1-me)+t,lists[t]);
 long long tested=0,match=0;int nm=0;Orders mlist[4];
 static float cnt[3][N_CMDS];std::memset(cnt,0,sizeof(cnt));
 bool to=false;
 for(int a=0;a<ne[0]&&!to;a++)for(int b=0;b<ne[1]&&!to;b++)for(int c=0;c<ne[2];c++){
  Orders th;th.cmd[0]=lists[0][a];th.cmd[1]=lists[1][b];th.cmd[2]=lists[2][c];
  State t=gLast;step_as(t,me,gLastMine,th);++tested;
  if(t==s){++match;if(nm<4)mlist[nm++]=th;for(int q=0;q<3;q++)cnt[q][th.cmd[q]]+=1.f;}
  if((tested&255)==0&&!FIXED_SEARCH&&budget_left()<12.0){to=true;break;}
 }
 L[U]=std::max(LUNKFLOOR,(double(match)+1.0)/(double(tested)+2.0));
 // online command-frequency model for the unknown type
 float tot[3]={};
 for(int q=0;q<3;q++)for(int c=0;c<N_CMDS;c++)tot[q]+=cnt[q][c];
 if(match>0){
  for(int q=0;q<3;q++)if(tot[q]>0)for(int c=0;c<N_CMDS;c++)freq[q][c]=0.7f*freq[q][c]+0.3f*cnt[q][c]/tot[q];
 }else{
  for(int q=0;q<3;q++)for(int c=0;c<N_CMDS;c++)freq[q][c]*=0.9f;
 }
 bool hasInfo=false;for(int q=0;q<3;q++)if(tot[q]>0)hasInfo=true;
 for(int q=0;q<3;q++){double s2=0;for(int c=0;c<N_CMDS;c++)s2+=freq[q][c];if(s2>1e-6)hasInfo=true;}
 prevUnk=unknown_predict(s,me);prevUnkValid=hasInfo;
 for(int k=0;k<4;k++)lastL[k]=L[k];
 lastMatch=match;lastTested=tested;lastTimeout=to;
 for(int k=0;k<4;k++)lb[k]=GAMMA*lb[k]+std::log(std::max(1e-12,L[k]));
 normalize();
 ++obsCount;
}
} // namespace p2

Orders decide(const State&s,int me){
 using namespace ai;
 if(g_predicting)return decide_core(s,me,nullptr,true);
 if(gHave)p2::observe(s,me);
 double b[4];p2::weights(b);
 int top=0;for(int k=1;k<3;k++)if(b[k]>b[top])top=k;
 double known=1.0-b[p2::U];
 // P3 confidence: expected prediction accuracy under the posterior = posterior-
 // weighted rolling hit rate of the credible known types.
 double acc=0,ww=0;
 for(int k=0;k<p2::NA;k++)if(b[k]>=0.02){
  double rate=p2::hitCnt[k]>0?((double)p2::hitSum[k]/p2::hitCnt[k]):0.5;
  acc+=b[k]*rate;ww+=b[k];
 }
 float strength=(float)(known*(ww>0?acc/ww:0.5));
 bool ready=gHave&&p2::obsCount>=2&&known>=p2::P_CONF&&strength>=0.30f;
 // P3 VOC: each predictor has a CPU cost, so run it only when its posterior can
 // justify that cost (Qwen is ~free; Astra/Sol are milliseconds). Periodic
 // probes keep the likelihood alive when we are not exploiting.
 bool runA=ready&&b[0]>=0.02,runS=ready&&b[1]>=0.05;
 bool activeA=FIXED_SEARCH||s.turn<3||b[0]>=0.02||(s.turn%4)==0;
 bool activeS=FIXED_SEARCH||s.turn==1||s.turn==2||b[1]>=0.05||(s.turn%10)==0;
 bool probeA=activeA&&(s.turn<3||(s.turn%4)==0);
 bool probeS=activeS&&(s.turn==1||s.turn==2);
 Orders cur[p2::NA];bool curValid[p2::NA]={false,false,false};
 // Predictions needed by the decision run before the search; the rest are
 // probes cached after it so they do not reduce search depth.
 bool beforeA=runA||probeA;
 bool beforeS=(runS||probeS)&&(FIXED_SEARCH||budget_left()>28.0);
 if(beforeA&&(FIXED_SEARCH||budget_left()>34.0)){cur[0]=p2::astra_predict(s,1-me);curValid[0]=true;}
 if(beforeS){cur[1]=model_sol::decide(s,1-me);curValid[1]=true;}
 cur[2]=model_qwen::decide(s,1-me);curValid[2]=true;
 PredMix mix;
 if(P3_MIX&&ready){
  double norm=0;int n=0;
  for(int k=0;k<p2::NA;k++)if(curValid[k]&&b[k]>=0.02)norm+=b[k];
  if(norm>1e-9)for(int k=0;k<p2::NA;k++)if(curValid[k]&&b[k]>=0.02){
   mix.p[n]=&cur[k];mix.w[n]=(float)(b[k]/norm);n++;
  }
  mix.strength=strength;
  mix.n=n;
 }
 if(b[p2::U]>=0.55&&p2::prevUnkValid&&p2::unkReliable()){
  // Unknown candidate: opponent pool only, never in the Bayesian value.
  mix.pool[mix.np++]=&p2::prevUnk;
 }
 bool enough=FIXED_SEARCH?true:(budget_left()>22.0);
#if BOT_TRACE
 std::fprintf(stderr,"P3_CTX t=%d bA=%.3f bS=%.3f bQ=%.3f bU=%.3f known=%.3f top=%d ready=%d runA=%d runS=%d strength=%.3f lastD=%.1f lastLam=%.3f mixN=%d w0=%.2f w1=%.2f w2=%.2f enough=%d budget=%.1f\n",
  s.turn,b[0],b[1],b[2],b[3],known,top,ready?1:0,runA?1:0,runS?1:0,strength,
  p2::lastDelta,p2::lastLam,mix.n,mix.w[0],mix.w[1],mix.w[2],enough?1:0,budget_left());
#endif
 g_minLeft=15.0;
 Orders mine=decide_core(s,me,(mix.n||mix.np)?&mix:nullptr,enough);
 g_minLeft=6.0;
 if(!curValid[0]&&activeA&&(FIXED_SEARCH||budget_left()>10.0)){cur[0]=p2::astra_predict(s,1-me);curValid[0]=true;}
 if(!curValid[1]&&activeS&&(FIXED_SEARCH||budget_left()>12.0)){cur[1]=model_sol::decide(s,1-me);curValid[1]=true;}
 for(int k=0;k<p2::NA;k++){p2::prev[k].o=cur[k];p2::prev[k].valid=curValid[k];}
 gLast=s;gLastMine=mine;gHave=true;
 return mine;
}
