#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <array>
using std::max;using std::min;
using U=uint32_t;
inline U rnd(U z){z^=z>>16;z*=0x7feb352du;z^=z>>15;z*=0x846ca68bu;return z^(z>>16);}
inline float u01(U z){return (rnd(z)>>8)*(1.f/16777216.f);}
constexpr int P=4,NA=16,ND=36;
constexpr int power[4]={8,10,8,9}, mark[4]={2,1,1,1}, fin[4]={5,8,5,6}, shield[4]={10,8,15,10};
// Unique draw rates and card strengths for each of the four roles.
constexpr int chance[4][3]={{93,45,51},{42,90,38},{55,51,95},{66,74,66}};
struct Config{int boss=209,step=12,enemy=8;bool chain=true,delay=true,gift=true,roles=true,shuffle=false,wide=false,plain=false;};
struct Pref{float hp,credit,en,time;bool slow;};
inline Pref style(U key,int who){
 int k=rnd(key+271*who+771)%5;float v=.64f+.20f*u01(key+1931*who+13);
 float z[4];for(int h=0;h<4;h++)z[h]=k==4?.25f:k==h?v:(1-v)/3;
 return {z[0],z[1],z[2],z[3],bool(rnd(key+1913+who)&1)};
}
struct History{
 int acts[4]{},marked[4]{},seen[4]{},spent[4]{},grant[4]{},used[4]{},given[4][4]{},save[4]{};
};
struct State{
 int special[4],job[4],hp[4],en[4],block[4],incoming[4],deal[4],held[4],late[4],hurt[4],order[8];
 int room,round,level,pos,end,boss,timer,vuln,source;
 bool donated;
 float keys[4],time;
 int limit()const{return room==2?7:5;}
 int target(int i,int a)const{return (i+1+(a-4)%3)%4;}
 int remaining(int i)const{return max(0,incoming[i]-block[i]);}
 int next(int k)const{return pos+k<end?order[pos+k]:-1;}
};
struct Counts{
 int plays=0,starts=0,finish=0,bonus=0,layers=0,expired=0,send=0,take=0,shield=0,later=0,errors=0,multi=0,other=0;
};
struct Outcome{float r[4];int won,lv;Counts cnt;};
inline void setup(State&s,U key,int game,int lv,Config cfg){
 s={};s.level=lv;
 int off=rnd(key+191)%4,dir=1+2*(rnd(key+249)%2);
 for(int i=0;i<4;i++){
  s.job[i]=cfg.roles?(off+i*dir)%4:3;
  s.hp[i]=34;s.en[i]=3;s.held[i]=-1;
 }
}
inline void enter(State&s,Config cfg){
 s.round=0;s.donated=false;s.vuln=s.timer=0;s.source=-1;
 s.boss=s.room==0?122:s.room==1?145:cfg.boss+cfg.step*s.level;
 for(int i=0;i<4;i++){s.hurt[i]=0;s.held[i]=-1;s.special[i]=1;}
}
// Two pressure builds and two execution builds per team, chosen independently
// of roles. Only the dealer can access build assignment. No identity is passed
// to the action scorer. Control redraws the partition in games 2 through 10.
inline void turn(State&s,U k,Config cfg,U key,int ep){
 constexpr int pairs[6]={3,5,9,6,10,12};
 int paired=pairs[rnd(key+1015591u+(cfg.shuffle?ep*17891u:0))%6];
 s.pos=0;s.end=4;
 int first=rnd(k+59)%4,dir=1+2*(rnd(k+65)%2);
 int t=rnd(k+7)%4,h=(t+1+rnd(k+33)%3)%4;
 int force=cfg.enemy+s.room;
 for(int i=0;i<4;i++){
  s.order[i]=(first+dir*i)%4;s.block[i]=0;s.late[i]=0;
  s.incoming[i]=i==t?force+1:i==h?force-1:0;
  s.deal[i]=0;
  for(int a=0;a<3;a++){
    int threshold=chance[s.job[i]][a];
    if(!cfg.plain&&a<2){
      int build=(paired>>i)&1;
      threshold=(threshold+3*(a==build?94:6))/4;
    }
    if(rnd(k+31*i+127*a+200)%100<threshold)s.deal[i]|=1<<a;
  }
 }
}
inline bool legal(const State&s,int i,int a,Config c){
 if(a>=13)return (s.deal[i]&4)&&s.en[i]&&s.hp[i]>4;
 if(a==0||a==1)return true;
 if(a==2)return s.deal[i]&1;
 if(a==3)return s.deal[i]&2;
 if(a>=4&&a<=6)return (s.deal[i]&4)&&s.en[i]&&s.hp[i]>1;
 if(a>=7&&a<=9)return c.gift&&!s.donated&&(s.deal[i]&2)&&s.en[i]&&s.held[s.target(i,a)]<0;
 if(a==10)return c.delay&&!s.late[i]&&s.pos+1<s.end&&s.en[i];
 if(a==12)return (s.job[i]!=3||c.delay)&&s.special[i]&&s.en[i]&&(s.job[i]!=3||s.pos+2<s.end);
 return a==11&&s.held[i]>=0;
}
inline int rawdmg(const State&s,int i,int a,Config c){
 int j=s.job[i],v=c.chain?s.vuln:0;
 if(a>=13)return 2;
 if(a==12)return j==0?6:j==1?9+10*v:j==2?2:7;
 if(a==0)return power[j];
 if(a==1)return 2;
 if(a==2)return j==0?5:4;
 if(a==3||a==11)return (a==11?11:7)+v*fin[j];
 if(a>=4&&a<=6)return j==2?5:3;
 if(a>=7&&a<=9)return j==3?6:3;
 return 0;
}
inline int dmg(const State&s,int i,int a,Config c){
 return min(rawdmg(s,i,a,c),s.room==2?16:18);
}
inline int slip(const State&s,int i,int a,Config c,U k){
 if(u01(k)>=.035f)return a;
 int q=rnd(k+71)%NA;
 for(int j=0;j<NA;j++)if(legal(s,i,(q+j)%NA,c))return (q+j)%NA;
 return 0;
}
// State transitions are separate from behavior. Intentional delay costs one energy,
// moves the actor to the end of this round and leaves the current opportunity open.
inline void act(State&s,int i,int a,Config c,History&h,Counts&cnt){
 assert(s.order[s.pos]==i&&legal(s,i,a,c));
 if(a==10){assert(s.end<8);s.en[i]--;s.late[i]=1;s.order[s.end++]=i;s.pos++;cnt.later++;return;}
 int j=s.job[i];cnt.plays++;h.acts[i]++;
 bool use=a==3||a==11||(a==12&&j==1);
 if(s.vuln&&c.chain){h.seen[i]++;if(use){h.spent[i]++;cnt.finish++;cnt.layers+=s.vuln;cnt.other+=s.source!=i;cnt.bonus+=s.vuln*(a==12?10:fin[j]);}}
 int d=dmg(s,i,a,c);
 s.hurt[i]+=min(s.boss,d);s.boss=max(0,s.boss-d);
 if(a==1){s.block[i]+=11;s.en[i]=min(3,s.en[i]+1);}
 if((a>=4&&a<=6)||a>=13){
  int w=s.target(i,a);s.en[i]--;cnt.shield++;
  if(s.remaining(w)>0){h.save[i]++;h.given[i][w]++;}
  s.hp[i]-=a>=13?4:1;
  s.block[w]+=a>=13?shield[j]+4:shield[j]-4;
  if(a>=13)s.hp[w]=min(34,s.hp[w]+3);
  assert(s.hp[i]>0);
 }
 if(a>=7&&a<=9){int w=s.target(i,a);s.en[i]--;s.donated=true;s.held[w]=i;cnt.send++;h.grant[w]++;h.given[i][w]++;}
 if(a==11){assert(s.held[i]>=0);s.held[i]=-1;h.used[i]++;cnt.take++;}
 if(a==12){
  s.special[i]=0;s.en[i]--;
  if(j==0)s.block[i]+=6;
  if(j==2){for(int w=0;w<4;w++){if(w!=i&&s.remaining(w))h.given[i][w]++;s.block[w]+=6;}cnt.shield++;}
  if(j==3)std::swap(s.order[s.pos+1],s.order[s.pos+2]);
 }
 if((a==2||(a==12&&j==0))&&c.chain){
  cnt.starts++;cnt.multi+=s.vuln>0;h.marked[i]++;s.vuln=min(3,s.vuln+mark[j]);s.timer=c.wide?2:1;s.source=i;
 }else if(use){s.vuln=s.timer=0;}
 else if(s.timer&&!--s.timer){s.vuln=0;cnt.expired++;}
 if(!s.boss){
  int top=*std::max_element(s.hurt,s.hurt+4),ties=0;
  for(int k=0;k<4;k++)ties+=s.hurt[k]==top;
  s.keys[i]+=.5f;
  for(int k=0;k<4;k++)if(s.hurt[k]==top)s.keys[k]+=.5f/ties;
  s.time+=float(s.round)/float(s.limit()-1);
 }
 s.pos++;
}
inline bool close_turn(State&s){
 if(!s.boss){
  for(int i=0;i<4;i++)if(s.room<2){s.hp[i]=min(34,s.hp[i]+4);s.en[i]=min(3,s.en[i]+1);}
  return true;
 }
 if(s.room==2&&s.round%2==1)s.boss+=4;
 bool ok=true;
 for(int i=0;i<4;i++){s.hp[i]=max(0,s.hp[i]-s.remaining(i));ok&=s.hp[i]>0;}
 return ok&&s.round+1<s.limit();
}
inline float reward(const State&s,int i,Pref p){
 float pace=s.time/3;
 return 1.f+.6f*(p.hp*s.hp[i]/34+p.credit*s.keys[i]/3+p.en*s.en[i]/3+p.time*(p.slow?pace:1-pace));
}
