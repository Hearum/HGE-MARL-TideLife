#include "../../v72/sim.cpp"
#include <omp.h>
#include <cstring>

constexpr Config C{140,12,6};
constexpr int D_OBS=192;
constexpr int D_PRIV=56; // 4 seats * 14 privileged features (ego-aligned)
static int threads=8;

// Immutable V72 CEM parameter archive: [single/team][seed][method][36]
static float bank[2][5][6][36];
static bool bank_loaded=false;

extern "C" void weights74(const float* values){
    std::memcpy(bank,values,sizeof bank);
    bank_loaded=true;
}

inline Policy transfer_partner(U id,int seat,int focus,int group){
    const U split=0xc3db17b5u+0x9e3779b9u*U(seat);
    const int seed=int(rnd(id^split)%5);
    const int pos=(seat-focus+3)%4;
    const int shift=int(rnd(id^0x7c3815a3u)%3);
    constexpr int mixed[3]={0,5,4}; // adaptive / light / triage
    const int which=group==0?1:group==1?0:mixed[(pos+shift)%3];
    const int index=group==1?1:0;
    Policy q=fixed(1);
    std::copy_n(bank[index][seed][which],ND,q.w);
    q.memory=which==1?0:2;
    q.variant=which==5?2:which==4?4:0;
    return q;
}

struct Stats {
    Counts cnt{};
    int hits[4]{},kills[4]{};
    int aid=0,big=0,expense=0,gifts=0,returns=0,saved=0,risky=0,plays=0;
};

struct WorldMA {
    State s;
    History history;
    Pref p[4];
    Policy z[4];
    U key,game,k;
    int ego,ep,level,paired;
    int ctrl_mask,npc_type,group;
    float coop_param[4];
    Stats a;

    void deal(){
        k=rnd(game+17011*s.round+980047*s.room);
        turn(s,k,C,key,ep);
    }
    void begin(){
        a=Stats{};
        game=rnd(key+7919u*(ep+1));
        setup(s,key,ep,level,C);
        enter(s,C);deal();
    }
    void initialize(int start,int row,int cmask,int ntype,int grp){
        ego=row%4;
        U id=U(start)+U(row);
        key=rnd(id);
        ep=level=0;
        history={};
        ctrl_mask=cmask;
        npc_type=ntype;
        group=grp;
        constexpr int pairs[6]={3,5,9,6,10,12};
        paired=pairs[rnd(key+1015591u)%6];
        for(int i=0;i<4;i++){
            p[i]=style(key,i);
            float aa=u01(key+1489*i+13);
            if(group==1)aa*=aa;
            if(group==2)aa=1-(1-aa)*(1-aa);
            coop_param[i]=((ctrl_mask>>i)&1)?0.5f:aa;
            if((ctrl_mask>>i)&1){
                z[i]=fixed(1);
            }else if(npc_type==1){
                assert(bank_loaded);
                z[i]=transfer_partner(id,i,ego,group);
            }else{
                z[i]=behavior(key,i,group);
            }
        }
        begin();
    }
    void finish(int rooms,float* out,float* phys_scores,float* rew4){
        bool won=rooms==3;
        float sc[4];
        for(int i=0;i<4;i++){
            auto q=p[i];
            float pace=rooms?s.time/rooms:.5f;
            float merit=q.hp*s.hp[i]/34+q.credit*(.5f*min(1.f,a.hits[i]/150.f)+.5f*a.kills[i]/3)+q.en*s.en[i]/3+q.time*(q.slow?pace:1-pace);
            sc[i]=won?1.f+1.15f*merit:.30f*(rooms/3.f)*merit;
            phys_scores[i]=sc[i];
            rew4[i]+=sc[i];
        }
        for(int j=0;j<4;j++)out[j]=sc[(ego+j)%4];
        int data[]={won,level,rooms,a.aid,a.big,a.expense,a.gifts,a.returns,a.saved,a.risky,a.plays,
                    a.hits[ego],a.kills[ego],s.hp[ego],a.cnt.bonus,a.cnt.later};
        for(int j=0;j<16;j++)out[4+j]=data[j];
        level=min(3,level+int(won));
        if(++ep<10)begin();
    }
    void play(int move,float* result,float* phys,B* trace,float* rew4){
        int i=s.next(0);
        int u=slip(s,i,move,C,k+4000+67*i+1109*s.late[i]);
        trace[ep*168+(s.room*7+s.round)*8+s.pos]=16*move+u;
        int harm=min(s.boss,dmg(s,i,u,C));a.hits[i]+=harm;a.kills[i]+=harm>=s.boss;
        if(i==ego){a.plays++;a.gifts+=u>=7&&u<=9;}
        if((u>=4&&u<=6)||u>=13){
            int r=s.target(i,u);
            if(i==ego){a.aid++;a.big+=u>=13;a.expense+=u>=13?4:1;
                a.saved+=s.hp[r]<=s.remaining(r);a.risky+=s.hp[i]-s.remaining(i)-(u>=13?4:1)<6;}
            else if(r==ego)a.returns++;
        }
        act(s,i,u,C,history,a.cnt);
        if(s.boss&&s.pos<s.end)return;
        bool alive=close_turn(s);
        if(alive&&s.boss){s.round++;deal();return;}
        if(alive&&s.room<2){s.room++;enter(s,C);deal();return;}
        float* out=result+20*ep;
        float* psc=phys+4*ep;
        finish(alive?3:s.room,out,psc,rew4);
    }
    void advance(float* result,float* phys,B* trace,float* rew4){
        while(ep<10){
            int i=s.next(0);
            if((ctrl_mask>>i)&1)break;
            play(choose(s,i,p[i],history,z[i],C),result,phys,trace,rew4);
        }
    }
    void obs_for(int i,float* x,float* priv)const {
        std::fill_n(x,D_OBS,0.f);
        std::fill_n(priv,D_PRIV,0.f);
        if(ep==10||i<0)return;
        auto me=p[i];
        for(int u=0;u<16;u++){
            x[u]=legal(s,i,u,C);
            int power=dmg(s,i,u,C);
            x[32+u]=power/18.f;x[48+u]=power>=s.boss;
        }
        x[16+choose(s,i,me,history,fixed(1),C)]=1;
        int remain=s.limit()-1-s.round,left=4*remain+s.end-s.pos;
        float g[24]={s.room*.5f,s.round/6.f,s.level/3.f,ep/9.f,s.boss/180.f,s.vuln/3.f,
          left/28.f,s.boss/float(left)/18.f,(s.boss-9*left)/100.f,s.time/3.f,
          me.hp,me.credit,me.en,me.time,float(me.slow),float(s.donated),float(!remain),
          s.pos/7.f,(s.end-s.pos)/4.f,float(s.room==2),a.hits[i]/150.f,a.kills[i]/3.f,
          (s.hp[i]-s.remaining(i))/34.f,s.hurt[i]/100.f};
        std::copy_n(g,24,x+64);
        const auto& h=history;
        for(int j=0;j<4;j++){
            int who=(i+j)%4;
            float* y=x+88+14*j;
            y[s.job[who]]=1;
            y[4]=s.hp[who]/34.f;y[5]=s.en[who]/3.f;y[6]=s.block[who]/20.f;
            y[7]=s.incoming[who]/10.f;y[8]=s.remaining(who)/10.f;
            y[9]=s.special[who];y[10]=s.held[who]>=0;y[11]=s.late[who];
            y[12]=s.next(1)==who;y[13]=s.next(2)==who;
            int n=h.acts[who],m=h.seen[who];
            float* b=x+144+12*j;
            b[0]=n/170.f;b[1]=h.marked[who]/(n+2.f);b[2]=m/60.f;b[3]=h.spent[who]/(m+2.f);
            b[4]=h.grant[who]/20.f;b[5]=h.used[who]/(h.grant[who]+1.f);
            b[6]=h.save[who]/(n+2.f);b[7]=h.given[who][i]/(n+2.f);
            b[8]=h.given[i][who]/(h.acts[i]+2.f);
            b[9]=(h.spent[who]-.45f*m)/(m+5);b[10]=(h.marked[who]-.15f*n)/(n+12);
            b[11]=(h.given[who][i]-.06f*n)/(n+10);

            // Privileged global info (training-only CTDE critic & partner belief targets)
            float* pr=priv+14*j;
            pr[0]=p[who].hp; pr[1]=p[who].credit; pr[2]=p[who].en; pr[3]=p[who].time; pr[4]=float(p[who].slow);
            pr[5]=float((paired>>who)&1);
            pr[6]=float(bool(s.deal[who]&1));
            pr[7]=float(bool(s.deal[who]&2));
            pr[8]=float(bool(s.deal[who]&4));
            pr[9]=a.hits[who]/150.f;
            pr[10]=a.kills[who]/3.f;
            pr[11]=s.hurt[who]/100.f;
            pr[12]=float(!((ctrl_mask>>who)&1));
            pr[13]=coop_param[who];
        }
    }
};

extern "C" int bytes74(){return sizeof(WorldMA);}
extern "C" void set74(int n){threads=n;omp_set_dynamic(0);}

extern "C" void reset74(
    WorldMA* w,int n,int first,const int* cmasks,const int* ntypes,const int* groups,
    float* x,float* priv,int* seat,int* ep_out,float* out,float* phys,B* log
){
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int j=0;j<n;j++){
        auto& a=w[j];
        a.initialize(first,j,cmasks[j],ntypes[j],groups[j]);
        float rew4[4]{};
        a.advance(out+200*j,phys+40*j,log+1680*j,rew4);
        assert(a.ep==0);
        int act_seat=a.ep<10?a.s.next(0):-1;
        seat[j]=act_seat;
        ep_out[j]=a.ep;
        a.obs_for(act_seat,x+D_OBS*j,priv+D_PRIV*j);
    }
}

extern "C" int step74(
    WorldMA* w,int n,const int* moves,
    float* x,float* priv,int* seat,int* ep_out,float* rew4_out,B* done,
    float* out,float* phys,B* log
){
    int invalid=0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(max:invalid)
    for(int j=0;j<n;j++){
        auto& a=w[j];
        float* rw=rew4_out+4*j;
        rw[0]=rw[1]=rw[2]=rw[3]=0.f;
        if(a.ep<10){
            int cur=a.s.next(0);
            int u=moves[j];
            if(u<0||u>=16||!legal(a.s,cur,u,C)){invalid=max(invalid,j+1);continue;}
            a.play(u,out+200*j,phys+40*j,log+1680*j,rw);
            a.advance(out+200*j,phys+40*j,log+1680*j,rw);
        }
        done[j]=a.ep==10;
        int next_seat=a.ep<10?a.s.next(0):-1;
        seat[j]=next_seat;
        ep_out[j]=a.ep;
        a.obs_for(next_seat,x+D_OBS*j,priv+D_PRIV*j);
    }
    return invalid;
}
