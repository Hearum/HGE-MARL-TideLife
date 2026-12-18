#pragma once
#include "relay.h"
struct Policy{
 float w[ND];
 int memory; // 0 none, 1 pooled, 2 specific, 3 mismatched, 4 cleared between games
 int restrict_aid; int variant;
};
// Parameterized ranking policy. No access to other hands, preferences or random seeds.
inline Policy fixed(int kind){
 Policy z{{1.07f,1.01f,.86f,.56f,.95f,1.5f,1.1f,1.7f,1.2f,1.f,.65f,1.f,1.f,.35f,1.3f,.8f,1.2f,.5f,0,0,0,0,0,0,1,1,1,.5f,.7f,.8f,0,0,0,0,0,0},0,kind==0,0};
 if(kind==0){z.w[0]=.25f;z.w[2]=0;z.w[3]=0;z.w[4]=0;z.w[12]=0;z.w[13]=0;z.w[15]=0;}
 return z;
}
struct Public {
 int reserve[4],offer[4];
 float share[4],burst[4],assist[4],returning[4];
};
inline Public observe(const State&s,int i,const History&h,int mode){
 Public p{};
 for(int j=0;j<4;j++)if(j!=i){
    float acts=0,marks=0,seen=0,spent=0,got=0,taken=0,gave=0,back=0;
    int id=mode==3?(i+1+(j-i+4)%4%3)%4:j;
    if(mode)for(int k=0;k<4;k++)if(k!=i&&(mode==1||id==k)){
      acts+=h.acts[k];marks+=h.marked[k];seen+=h.seen[k];spent+=h.spent[k];
      got+=h.grant[k];taken+=h.used[k];gave+=h.save[k];back+=h.given[k][i];
    }
    p.share[j]=(taken-.6f*got)/(got+2);
    p.burst[j]=(spent-.45f*seen)/(seen+5);
    p.assist[j]=(marks-.15f*acts)/(acts+12);
    p.returning[j]=(back-.06f*acts)/(acts+10);
 }
 return p;
}
inline int choose(const State&s,int i,const Pref&p,const History&h,const Policy&z,const Config&c){
 const auto&w=z.w;
 const int j=s.job[i],next=s.next(1),second=s.next(2),left=s.end-s.pos;
 const float near=s.room==2?1.f:.5f;
 const float rush=max(-.5f,min(1.f,s.boss/(float)(left+4*(s.limit()-1-s.round))/9-1));
 const float hp=1+w[5]*p.hp;
 const float cost=w[6]*(.45f+4.f*p.en*near+.8f*(s.en[i]==1));
 const float pressure=1+w[7]*rush*.35f+w[8]*p.time*(p.slow?-.32f:.32f);
 auto obs=observe(s,i,h,z.memory);
 float top=-1.e6f;int best=0;
 for(int a=0;a<NA;a++)if(legal(s,i,a,c)){
   if(z.restrict_aid&&(a>=13||(a>=4&&a<=10)||(a==12&&j!=1)))continue;
   int d=dmg(s,i,a,c);
   bool spend=(a==3||a==11||(a==12&&j==1));
   float score=d*pressure+min(d,s.boss)*p.credit*w[9]*.4f;
   if(d>=s.boss)score+=32.f+w[10]*p.credit*12;
   if(a==1){
     score+=w[0]*min(s.remaining(i),11)*hp+(s.en[i]<3?cost:0);
     if(s.remaining(i)>=s.hp[i])score+=32;
   }
   if((a==2||(a==12&&j==0))&&c.chain){
     int value=min(mark[j],3-s.vuln);
     float op=.65f;
     if(next>=0)op=.54f+.09f*(fin[s.job[next]]-5)+w[18]*obs.burst[next];
     if(second>=0)op+=.1f*(s.job[second]==1)+.5f*w[18]*obs.burst[second];
     score+=w[2]*(value*7+1)*op+w[11]*s.vuln*.55f;
     if(a==12)score+=w[0]*min(s.remaining(i),6)*hp;
   }
   if(spend&&s.vuln&&c.chain&&next>=0){
     score-=s.vuln*w[12]*max(0,fin[s.job[next]]-fin[j])*.63f;
     score-=s.vuln*w[19]*obs.burst[next];
   }
   if((a>=4&&a<=6)||a>=13){
      int r=s.target(i,a);bool full=a>=13;
      int strength=full?shield[j]+4:shield[j]-4;
      int gain=min(strength,s.remaining(r));
      int heal=full?min(3,34-s.hp[r]):0;
      int selfcost=full?4:1;
      int risk=s.hp[i]-s.remaining(i)-selfcost;
      score+=w[24]*heal-w[25]*selfcost*hp;
      score+=w[26]*(s.remaining(r)>=s.hp[r]&&s.remaining(r)-gain<s.hp[r]+heal)*27;
      score-=w[27]*selfcost*max(0,10-risk)*.35f;
      score-=w[28]*gain*(s.next(1)==r);
      score+=w[29]*gain*(s.hp[r]<8);
      score+=w[30]*gain*obs.burst[r]+w[31]*heal*obs.assist[r]*4;
      score+=w[32]*gain*obs.share[r]+w[33]*selfcost*obs.returning[r]*4;
      if(risk<=0)score-=70;
      if(z.variant==1 && s.remaining(r)<s.hp[r]&&s.hp[r]>=8)continue;
      if(z.variant==2 && full)continue;
      if(z.variant==3 && !full)continue;
      score+=w[1]*gain*(w[3]+.7f*(s.hp[r]<14)+w[20]*obs.returning[r]*4)+w[21]*obs.assist[r]*5;
      
   }
   if(a>=7&&a<=9){
      int r=s.target(i,a);
      score+=w[4]*(3.6f+1.3f*(fin[s.job[r]]-5)+1.7f*(r==next)+1.f*s.vuln*(r==next))+w[22]*obs.share[r]*10+w[20]*obs.returning[r]*12;
   }
   if(a==10){
     score=w[13]*3+w[14]*(j==1&&s.vuln==0&&((s.deal[i]&2)||s.held[i]>=0))*(next>=0&&s.job[next]==0?7:3);
     if(next>=0)score+=w[23]*obs.assist[next]*16;
     score-=s.vuln*3;
   }
   if(a==12&&j==2){
     for(int k=0;k<4;k++){
       score+=w[15]*min(6,s.remaining(k))*(k==i?hp:1.f);
       if(s.remaining(k)>=s.hp[k])score+=30;
     }
   }
   if(a==12&&j==3&&second>=0)score+=w[16]*s.vuln*(fin[s.job[second]]-fin[s.job[next]]);
   if(a==3&&!s.vuln)score-=w[17];
   if((a>=4&&a<=10)||a>=12)score-=cost;
   if(a==2&&next>=0)score+=w[34]*obs.returning[next]*6;
   if(a==1)score+=w[35]*max(0,10-s.hp[i]);
   if(score>top){top=score;best=a;}
 }
 if(z.variant==4||z.variant==5){
   if(dmg(s,i,best,c)>=s.boss)return best;
   if(s.remaining(i)>=s.hp[i])return 1;
   int choice=-1;float topaid=0;
   for(int u=4;u<7;u++)if(legal(s,i,u,c)){
      int r=s.target(i,u);int need=s.remaining(r);
      bool critical=need>=s.hp[r];
      if(!critical&&(z.variant==5||need<6||s.hp[r]>=s.hp[i]))continue;
      int full=u+9;
      bool heavy=need>shield[j]-4&&legal(s,i,full,c)&&s.hp[i]-s.remaining(i)>7;
      if(!need||s.hp[i]-s.remaining(i)<3)continue;
      float urge=100*critical+need-s.hp[r]*.1f;
      if(urge>topaid){choice=heavy?full:u;topaid=urge;}
   }
   if(choice>=0)return choice;
 }
 return best;
}
inline Policy partner(U key,int i,int population){
 Policy z=fixed(1);float a=u01(key+8311*i+917),b=u01(key+671*i+728),d=u01(key+993*i+2);
 if(population==1)a=a*a;
 if(population==2){a=1-a;b=d;}
 z.w[1]=.45f+1.1f*a;z.w[2]=.32f+1.2f*b;z.w[3]=.2f+1.05f*a;
 z.w[4]=.55f+.9f*a;z.w[5]=.6f+2.2f*d;z.w[6]=.65f+1.2f*d;
 z.w[9]=.7f+2.1f*(1-a);z.w[14]=.6f+1.3f*b;
 z.w[20]=a*1.7f;z.memory=2;
 return z;
}
