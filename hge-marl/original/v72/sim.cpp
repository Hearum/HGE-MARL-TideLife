#include "policy.h"
#include <cstring>
using B=unsigned char;
constexpr int F=20;
// Styles are fixed for ten runs. None awards points for withholding assistance or paying back help.
inline Policy behavior(U key,int i,int group){
 float a=u01(key+1489*i+13),b=u01(key+1751*i+211),d=u01(key+513*i+1273);
 if(group==1)a*=a;
 if(group==2)a=1-(1-a)*(1-a);
 Policy z=fixed(1);
 z.w[1]=.28f+1.18f*a;z.w[3]=.28f+.72f*a;
 z.w[4]=.56f+.55f*a;z.w[5]=.75f+2.3f*d;z.w[6]=.6f+1.4f*d;
 z.w[2]=.45f+1.2f*b;z.w[9]=.9f+3.f*(1-a);
 z.w[25]=2.f-1.4f*a;z.w[24]=.4f+1.2f*a;
 z.variant=a<.28f?1:0;return z;
}
inline void episode(U key,int e,int lv,int foc,Policy*pol,Config c,History&h,float*out,B*log){
 State s{};History local{};Counts cnt{};setup(s,key,e,lv,c);
 Pref p[4];for(int i=0;i<4;i++)p[i]=style(key,i);
 U stream=rnd(key+7919u*(e+1));int hits[4]{},kills[4]{};
 int rooms=0,aid=0,big=0,expense=0,gifts=0,returns=0,saved=0,risky=0,plays=0;
 for(s.room=0;s.room<3;s.room++){
   enter(s,c);
   for(;s.round<s.limit();s.round++){
     U k=rnd(stream+17011*s.round+980047*s.room);turn(s,k,c,key,e);
     while(s.pos<s.end&&s.boss){
        int i=s.next(0);
        int m=choose(s,i,p[i],pol[i].memory==4?local:h,pol[i],c);
        int a=slip(s,i,m,c,k+4000+67*i+1109*s.late[i]);assert(legal(s,i,m,c));
        if(log)log[(s.room*7+s.round)*8+s.pos]=16*m+a;
        int harm=min(s.boss,dmg(s,i,a,c));hits[i]+=harm;kills[i]+=harm>=s.boss;
        if(i==foc){plays++;gifts+=a>=7&&a<=9;}
        if((a>=4&&a<=6)||a>=13){
            int r=s.target(i,a);
            if(i==foc){aid++;big+=a>=13;expense+=a>=13?4:1;saved+=s.hp[r]<=s.remaining(r);risky+=s.hp[i]-s.remaining(i)-(a>=13?4:1)<6;}
            else if(r==foc)returns++;
        }
        State v=s;Counts count{};
        act(v,i,a,c,local,count);act(s,i,a,c,h,cnt);
     }
     if(!close_turn(s))goto end;
     if(!s.boss)break;
   }
   rooms++;
 }
end:
 bool won=rooms==3;
 for(int j=0;j<4;j++){
    int i=(foc+j)%4;auto q=p[i];
    float pace=rooms?s.time/rooms:.5f;
    float merit=q.hp*s.hp[i]/34+q.credit*(.5f*min(1.f,hits[i]/150.f)+.5f*kills[i]/3)+q.en*s.en[i]/3+q.time*(q.slow?pace:1-pace);
    out[j]=won?1.f+1.15f*merit:.30f*(rooms/3.f)*merit;
 }
 int v[]={won,lv,rooms,aid,big,expense,gifts,returns,saved,risky,plays,hits[foc],kills[foc],s.hp[foc],cnt.bonus,cnt.later};
 for(int j=0;j<16;j++)out[4+j]=v[j];
}
extern "C" void sim(int first,int n,int np,int boss,int inc,int enemy,int group,int same,int fixedlv,int episodes,
        const int*mode,const float*weights,float*results,B*log){
 Config c{boss,inc,enemy};
 #pragma omp parallel for schedule(static)
 for(int u=0;u<n*np;u++){
    int m=u/n,j=u%n,f=j%4,lv=max(0,fixedlv);
    U key=rnd(first+j);History h{};Policy pol[4];
    for(int i=0;i<4;i++){
        auto&z=pol[i];
        if(i==f||same){
            z=fixed(1);std::memcpy(z.w,weights+m*ND,sizeof z.w);
            z.memory=mode[m]%10;z.restrict_aid=(mode[m]/10)%10;z.variant=mode[m]/100;
        }else z=behavior(key,i,group);
    }
    for(int e=0;e<episodes;e++){
        float*out=results+F*(u*episodes+e);
        episode(key,e,lv,f,pol,c,h,out,log?log+168*(u*episodes+e):nullptr);
        if(fixedlv<0)lv=min(3,lv+int(out[4]));
    }
 }
}
extern "C" void init(float*w){Policy z=fixed(1);std::memcpy(w,z.w,ND*sizeof(float));}
