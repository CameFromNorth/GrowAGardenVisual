// Shrink chess: move generator with dead squares, alpha-beta, self-play and story filter.
//   g++ -O3 -march=native -o ../../build/edits/shrink-chess/search search.cpp
//   search play SEED GAMES [opening moves in uci ...]     self-play, prints one line per game that fits the story
//   search eval DEPTH moves...                            value of every move in the position after the moves (centipawns for the side to move)
// Rules: normal chess; after every 10 single moves (5 by each side) the outer ring of what is left is gone with everything on it.
// A king on it loses, both kings: draw.  Mate counts before the ring goes.  Promotion only on the real last ranks (1 and 8), which
// burn with the first ring, so after move 5 no pawn can become a queen; a pawn at the edge of what is left stands still.  Castling is left out.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <random>
#include <unordered_map>
#include <chrono>
using namespace std;
typedef unsigned long long u64;
enum{P=1,N,B,R,Q,K};
static const int PER=10, INF=30000, WIN=20000;
struct Pos{ signed char b[64]; int ply, ep, k[2]; };          // ply = single moves played; white to move when even; piece>0 white
struct Mv{ unsigned char a,b,promo; };
static u64 Z[13][64], ZP[64], ZE[65];
static int lvl(int ply){ return min(ply/PER,3); }
static inline int ringOf(int s){ int f=s&7,r=s>>3; return min(min(f,7-f),min(r,7-r)); }
static const int KD[8][2]={{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}}, ND[8][2]={{1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}};
static bool attacked(const Pos&p,int s,int by,int L){           // by: +1 white, -1 black
  int f=s&7,r=s>>3; auto in=[&](int x,int y){return x>=L&&x<8-L&&y>=L&&y<8-L;};
  for(int d=-1;d<=1;d+=2){int y=r-by; if(in(f+d,y)&&p.b[y*8+f+d]==by*P)return true;}
  for(auto&d:ND){int x=f+d[0],y=r+d[1]; if(in(x,y)&&p.b[y*8+x]==by*N)return true;}
  for(int i=0;i<8;i++){int x=f+KD[i][0],y=r+KD[i][1]; int n=0; while(in(x,y)){int q=p.b[y*8+x]*by; n++; if(p.b[y*8+x]){ if(q==Q||(q==K&&n==1)||(i<4?q==R:q==B))return true; break;} x+=KD[i][0];y+=KD[i][1];}}
  return false; }
static int gen(const Pos&p,Mv*m,bool caps){
  int L=lvl(p.ply),c=p.ply&1?-1:1,n=0; auto in=[&](int x,int y){return x>=L&&x<8-L&&y>=L&&y<8-L;};
  int last=c>0?7:0;  // the real last ranks only: they burn with the first ring
  for(int r=L;r<8-L;r++)for(int f=L;f<8-L;f++){ int s=r*8+f,q=p.b[s]*c; if(q<=0)continue;
    if(q==P){ int y=r+c; if(!in(f,y))continue; int t=y*8+f; int pr=y==last?Q:0;
      if(!p.b[t]){ if(!caps||pr)m[n++]={(unsigned char)s,(unsigned char)t,(unsigned char)pr};
        if(!caps&&r==(c>0?1:6)&&in(f,y+c)&&!p.b[t+8*c]){m[n++]={(unsigned char)s,(unsigned char)(t+8*c),(unsigned char)(y+c==last?Q:0)};} }
      for(int d=-1;d<=1;d+=2)if(in(f+d,y)){int u=t+d; if(p.b[u]*c<0||(u==p.ep))m[n++]={(unsigned char)s,(unsigned char)u,(unsigned char)pr};}
    } else if(q==N||q==K){ auto D=q==N?ND:KD; for(int i=0;i<8;i++){int x=f+D[i][0],y=r+D[i][1]; if(!in(x,y))continue; int o=p.b[y*8+x]*c; if(o>0||(caps&&!o))continue; m[n++]={(unsigned char)s,(unsigned char)(y*8+x),0};}
    } else for(int i=(q==B?4:0);i<(q==R?4:8);i++){int x=f+KD[i][0],y=r+KD[i][1]; while(in(x,y)){int o=p.b[y*8+x]*c; if(o>0)break; if(!caps||o)m[n++]={(unsigned char)s,(unsigned char)(y*8+x),0}; if(o)break; x+=KD[i][0];y+=KD[i][1];}}
  } return n; }
static bool domove(const Pos&p,Mv m,Pos&q){                     // false if the own king is left in check; the ring is not burnt here
  q=p; int c=p.ply&1?-1:1,L=lvl(p.ply); int pc=q.b[m.a]; q.b[m.a]=0; if(pc*c==P&&m.b==p.ep)q.b[m.b-8*c]=0; q.b[m.b]=m.promo?m.promo*c:pc; q.ep=-1;
  if(pc*c==P&&abs(m.b-m.a)==16)q.ep=(m.a+m.b)/2; if(pc*c==K)q.k[c<0]=m.b;
  if(attacked(q,q.k[c<0],-c,L))return false; q.ply++; return true; }
static bool shrinkDue(const Pos&q){return q.ply%PER==0&&q.ply<=3*PER;}
static bool legalAny(const Pos&q,int L){ Pos t=q; Mv m[256]; // legal move for the side to move on level L (before the ring goes)
  Pos u=q; u.ply=q.ply; int keep=q.ply; (void)keep;
  // use a ply with the same side to move but the old level
  u.ply=L*PER+(q.ply&1); int n=gen(u,m,false); for(int i=0;i<n;i++)if(domove(u,m[i],t))return true; return false; }
static int burn(Pos&q){ // returns 2 none, else result for white +1/-1/0
  int L=lvl(q.ply); for(int s=0;s<64;s++)if(ringOf(s)<L)q.b[s]=0; if(q.ep>=0&&(ringOf(q.ep)<L||ringOf(q.ep+((q.ply&1)?8:-8))<L))q.ep=-1;
  bool w=ringOf(q.k[0])<L,b=ringOf(q.k[1])<L; if(w&&b)return 0; if(w)return -1; if(b)return 1; return 2; }
static int VAL[7]={0,100,310,320,500,900,0};
static int greedy[2]={0,0};                                      // a greedy side counts wood and nothing else
static int persp=0;                                              // whose evaluation is used in this search
static int evalW(const Pos&p){
  int L=lvl(p.ply),left=PER-p.ply%PER,s=0; bool g=greedy[persp];
  for(int r=L;r<8-L;r++)for(int f=L;f<8-L;f++){int q=p.b[r*8+f]; if(!q)continue; int c=q>0?1:-1; q*=c; int d=min(min(f,7-f),min(r,7-r))-L; 
    if(q==K){ if(!g){ int ring=ringOf(r*8+f); s+=c*(ring*(L==2?160:L==1?110:40)) - c*(d==0?(PER-left)*(L?45:35):0);} else s+=c*ringOf(r*8+f)*25; continue; }
    int v=VAL[q]; if(q==P&&(c>0?r>=7-L:r<=L))v/=3; if(!g){ if(d==0)v-=v*(PER-left+2)/ (PER+4); v+= (ringOf(r*8+f)-L)*6; } else v+=ringOf(r*8+f)*4; s+=c*v; }
  return s; }
struct TT{u64 k;short v;signed char d,f;Mv m;}; static vector<TT> tt(1<<21); static u64 nodes;
static u64 key(const Pos&p){u64 k=ZP[p.ply]^ZE[p.ep+1]^(greedy[persp]?0x9e3779b97f4a7c15ull:0);for(int s=0;s<64;s++)if(p.b[s])k^=Z[p.b[s]+6][s];return k;}
static int qs(const Pos&p,int a,int b,int h);
static int ab(Pos p,int d,int a,int b,int h);
static int after(Pos&q,int d,int a,int b,int h,bool quiet){                 // value for the side that has just moved
  if(shrinkDue(q)){ int c=q.ply&1?1:-1; /*side that moved: ply odd now => white moved*/ int Lold=lvl(q.ply-1);
    if(attacked(q,q.k[q.ply&1],c,Lold)&&!legalAny(q,Lold))return WIN-h;
    int r=burn(q); if(r!=2)return r*c*(WIN-h); }
  return quiet?-qs(q,-b,-a,h):-ab(q,d,-b,-a,h); }
static int mvv(const Pos&p,Mv m){return p.b[m.b]?VAL[abs(p.b[m.b])]*10-VAL[abs(p.b[m.a])]+10000:m.promo?9000:0;}
static int qs(const Pos&p,int a,int b,int h){ nodes++; int e=evalW(p)*(p.ply&1?-1:1); if(e>=b)return e; if(e>a)a=e; if(h>40)return e; Mv m[256]; int n=gen(p,m,true); 
  sort(m,m+n,[&](Mv x,Mv y){return mvv(p,x)>mvv(p,y);}); Pos q; for(int i=0;i<n;i++){ if(!domove(p,m[i],q))continue; int v=after(q,0,a,b,h+1,true); if(v>a){a=v;if(a>=b)break;} } return a; }
static int hist[2][64][64];
static int ab(Pos p,int d,int a,int b,int h){ nodes++; int c=p.ply&1,L=lvl(p.ply); bool chk=attacked(p,p.k[c],c?1:-1,L); if(chk&&h<30)d++; if(d<=0)return qs(p,a,b,h);
  u64 k=key(p); TT&t=tt[k&(tt.size()-1)]; Mv tm={0,0,0}; if(t.k==k){tm=t.m; if(t.d>=d){int v=t.v; if(v>WIN-200)v-=h; else if(v<-WIN+200)v+=h; if(t.f==0||(t.f==1&&v>=b)||(t.f==2&&v<=a))return v;}}
  Mv m[256]; int n=gen(p,m,false); vector<pair<int,int>> o(n); for(int i=0;i<n;i++){int s=mvv(p,m[i]); if(!s)s=min(hist[c][m[i].a][m[i].b],8000); if(m[i].a==tm.a&&m[i].b==tm.b)s=1<<20; o[i]={-s,i};} sort(o.begin(),o.end());
  int best=-INF,a0=a; Mv bm={0,0,0}; Pos q; int cnt=0; for(auto&x:o){ if(!domove(p,m[x.second],q))continue; cnt++; bool cap=p.b[m[x.second].b]; int v;
    if(cnt==1)v=after(q,d-1,a,b,h+1,false); else {Pos q2=q; int r=(cnt>5&&d>=3&&!cap&&!chk&&L<2&&PER-p.ply%PER>d)?1:0; v=after(q2,d-1-r,a,a+1,h+1,false); if(v>a&&(r||v<b))v=after(q,d-1,a,b,h+1,false);}
    if(v>best){best=v;bm=m[x.second];} if(v>a)a=v; if(a>=b){if(!cap)hist[c][bm.a][bm.b]+=d*d;break;} }
  if(!cnt)return chk?-(WIN-h):0; int v=best; if(v>WIN-200)v+=h; else if(v<-WIN+200)v-=h; t={k,(short)v,(signed char)d,(signed char)(best>=b?1:best<=a0?2:0),bm}; return best; }
struct RM{Mv m;int v;};
static vector<RM> root(const Pos&p,int depth,int margin=INF){  // values of all moves (exact inside the margin of the best)
  persp=p.ply&1; Mv m[256]; int n=gen(p,m,false); vector<RM> r; Pos q; for(int i=0;i<n;i++)if(domove(p,m[i],q))r.push_back({m[i],0});
  for(int d=1;d<=depth;d++){ int best=-INF; for(auto&x:r){ domove(p,x.m,q); int lo=best==-INF?-INF:max(-INF,best-margin); x.v=after(q,d-1,lo,INF,1,false); best=max(best,x.v);} stable_sort(r.begin(),r.end(),[](const RM&x,const RM&y){return x.v>y.v;}); }
  return r; }
static Pos start(){Pos p; memset(&p,0,sizeof p); int o[8]={R,N,B,Q,K,B,N,R}; for(int i=0;i<8;i++){p.b[i]=o[i];p.b[8+i]=P;p.b[48+i]=-P;p.b[56+i]=-o[i];} p.ep=-1;p.k[0]=4;p.k[1]=60;return p;}
static string uci(Mv m){string s; s+=char('a'+(m.a&7));s+=char('1'+(m.a>>3));s+=char('a'+(m.b&7));s+=char('1'+(m.b>>3)); if(m.promo)s+='q';return s;}
static int wood(const Pos&p,int c){int s=0;for(int i=0;i<64;i++)if(p.b[i]*c>0)s+=(VAL[abs(p.b[i])]+20)/100;return s;}
static Mv parse(const Pos&p,const string&s){Mv m[256];int n=gen(p,m,false);Pos q;for(int i=0;i<n;i++)if(uci(m[i])==s&&domove(p,m[i],q))return m[i];fprintf(stderr,"illegal %s\n",s.c_str());exit(1);}
// result: 2 going on, 3 stalemate, else for white
static int step(Pos&p,Mv m){Pos q;domove(p,m,q);int c=q.ply&1?1:-1,L=lvl(q.ply-1);bool any=legalAny(q,L);if(!any)return attacked(q,q.k[q.ply&1],c,L)?c*10:3; p=q; if(shrinkDue(p)){int r=burn(p);if(r!=2)return r; if(!legalAny(p,lvl(p.ply)))return attacked(p,p.k[p.ply&1],(p.ply&1)?1:-1,lvl(p.ply))?((p.ply&1)?10:-10):3;} return 2;}
int main(int ac,char**av){
  mt19937_64 z(7); for(auto&a:Z)for(auto&x:a)x=z(); for(auto&x:ZP)x=z(); for(auto&x:ZE)x=z();
  string mode=av[1];
  if(mode=="eval"){ Pos p=start(); int d=atoi(av[2]); for(int i=3;i<ac;i++){int r=step(p,parse(p,av[i])); if(r!=2){printf("over %d\n",r);return 0;}} for(auto&x:root(p,d))printf("%s %d\n",uci(x.m).c_str(),x.v); return 0; }
  int seed=atoi(av[2]),games=atoi(av[3]); mt19937 rng(seed);
  for(int g=0;g<games;g++){ Pos p=start(); vector<string> mv; int res=2; string log; int gs=rng()%3; // greedy side 0,1 or none
    int burnt[3][2]={}; int woodBefore[2]={0,0}; Pos last=p; memset(hist,0,sizeof hist);
    for(int i=0;res==2&&p.ply<30;i++){ Mv m; if(i+4<ac)m=parse(p,av[4+i]); else { int side=p.ply&1; greedy[0]=gs==0; greedy[1]=gs==1; bool gr=greedy[side]; int L=lvl(p.ply);
        int d=gr?(L==2?2+rng()%2:3):(L==2?9:L==1?6:5); int mar=p.ply<8?40:p.ply<20?25:gr?30:0; if(p.ply==0)d=3;
        auto r=root(p,d,mar+30); vector<RM> c; for(auto&x:r)if(x.v>=r[0].v-mar&&abs(r[0].v-x.v)<=mar)c.push_back(x); m=c[rng()%c.size()].m;
        if(r[0].v<-WIN+200){ greedy[side]=1; int d1=min(2,30-p.ply); int far=0; for(auto&x:r)far=max(far,x.v+WIN); vector<RM> k; Pos q; for(auto&x:r)if(x.v+WIN>=far-1){domove(p,x.m,q);int c0=side?-1:1;int e=evalW(q)*c0; if(d1>1&&!shrinkDue(q))e=-qs(q,-INF,INF,1); k.push_back({x.m,e});} stable_sort(k.begin(),k.end(),[](const RM&a,const RM&b){return a.v>b.v;}); m=k[0].m; } }
      mv.push_back(uci(m)); last=p; Pos q; domove(p,m,q); woodBefore[0]=wood(q,1);woodBefore[1]=wood(q,-1); res=step(p,m); }
    // print everything decided
    string s; for(auto&x:mv)s+=x+" "; int w=res>0?0:1; int diff=(res==1||res==-1||res==10||res==-10)?woodBefore[1-w]-woodBefore[w]:-99;
    int turn=-1,tcap=0,forced=0; int w0=w; if(diff>=3&&(int)mv.size()>20){ greedy[0]=greedy[1]=0; Pos t=start(); for(int i=0;i<(int)mv.size();i++){ Mv m=parse(t,mv[i]); int L=min(i/10,2); if(L==2&&(i&1)!=w0){ auto r=root(t,30-i); int me=0; for(auto&x:r)if(x.m.a==m.a&&x.m.b==m.b)me=x.v; if(r[0].v>-WIN+200&&me<-WIN+200){turn=i+1;tcap=t.b[m.b]?abs(t.b[m.b]):0;forced=r[0].v>WIN-200;} } if(i+1<(int)mv.size())step(t,m);} }
    if(diff<3&&ac<900&&!getenv("ALL"))continue;
    printf("turn %d cap %d hadwin %d ",turn,tcap,forced);
    printf("res %d plies %d greedy %d loser_up %d wood %d %d | %s\n",res,(int)mv.size(),gs,diff,woodBefore[0],woodBefore[1],s.c_str()); fflush(stdout); }
}
