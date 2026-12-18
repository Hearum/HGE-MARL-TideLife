// TideLife. One tick is a decision interval, unrelated to real biological time.
export const W=120, H=72, N=W*H, PERIOD=360, LIMIT=18000;
export const names=['绒鳍','蓝梭','赤鳐','砂星'];
export const options={seed:1214,learning:true,vertical:0.72,mutation:0.075,noise:false,response:true,policy:'mixed',climate:'clear'};
export const clans=['独行','普惠','同族','互惠','搭便车'];
export const policies=['mixed','solo','open','kin','reciprocal','rider','food','watch'];
export const climates=['clear','murky','famine','dark'];
export const HORIZON=240;
export const census=()=>({alive:520,founders:520,at120:0,rm:0,years:0,birth:0,dead:0,eaten:0,
  aid:0,receive:0,alert:0,warned:0,returned:0,refused:0,extinct:0,energy:0});
export const fields=['tick','kelp','plankton','carrion','sym','mutual','drain','neutral',
 'a','b','pred','scav','pop','share','birth','dead','kills','gifts','losses','evict','vertical','contact','cross','moves','qUpdates','generation','families','hostSpeed','hostArmor','avgReturn','shock','bornSym','deadSym','mutated','keepBad','keepGood','rejectBad','rejectGood','bonus','tests','delta','responsive','react','repaid','taxed','liveGen'];
export function generator(seed) {
  let a=seed|0;
  return ()=>{a=a+0x6d2b79f5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296};
}
const clip=x=>Math.min(1,Math.max(0,x));
export const nearby=Array.from({length:N},(_,i)=>{
  const n=[]; for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++)
    n.push(((i%W+W+dx)%W)+W*((Math.floor(i/W)+H+dy)%H));
  return n;
});
function landscape(seed){
  const rnd=generator(seed^0xbec48), out=new Float32Array(N);
  for(const [w,h,k] of [[4,3,.68],[9,6,.26],[21,12,.13],[43,26,.055]]){
    const d=Array.from({length:w*h},()=>rnd()-.5);
    for(let i=0;i<N;i++){
      let u=i%W*w/W, v=Math.floor(i/W)*h/H, x=Math.floor(u),y=Math.floor(v);
      u-=x;v-=y;u=u*u*(3-2*u);v=v*v*(3-2*v);
      const r=(x,y)=>d[x%w+(y%h)*w];
      out[i]+=k*((1-u)*((1-v)*r(x,y)+v*r(x,y+1))+u*((1-v)*r(x+1,y)+v*r(x+1,y+1)));
    }
  }
  for(let i=0;i<N;i++)out[i]=clip(.5+1.78*out[i]);
  return out;
}
const zero=()=>({birth:0,dead:0,kills:0,gifts:0,losses:0,evict:0,vertical:0,contact:0,cross:0,moves:0,qUpdates:0,bornSym:0,deadSym:0,mutated:0,keepBad:0,keepGood:0,rejectBad:0,rejectGood:0,bonus:0,tests:0,delta:0,repaid:0,taxed:0});
const FEE=.105, WINDOW=6, DISMISS=.065;
export function exchange(g,light=1,extra=0){
  // Energy investment unlocks light. Report *net* transfer, including the host fee.
  return [FEE*(2.25*light*g-1-extra),FEE*(1-g+extra)-.008];
}
export const relation=s=>!s||!s.age||s.profit<=0?0:Math.sign(s.net);
export function terms(s,light,response,offer){
  const g=clip(s.g+(response&&offer?s.rho:0));
  return exchange(g,light,offer?.32:0);
}
export class World{
  constructor(config={}){
    this.cfg={...options,...config};
    if(!policies.includes(this.cfg.policy)||!climates.includes(this.cfg.climate))throw Error('unknown scenario');
    const {seed}=this.cfg;
    this.r=generator(seed);this.extra=generator(seed^0x4541a);
    this.top=0;this.t=0;this.id=0;this.sid=0;this.c=zero();this.shockEnd=0;this.limited=false;
    this.land=landscape(seed); this.k=new Float32Array(N);this.p=new Float32Array(N);this.d=new Float32Array(N);
    this.head=new Int32Array(N);this.hunt=new Uint8Array(N);this.food=new Uint16Array(N);
    this.tribes=clans.map(census);this.a=[];this.events=[];this.flashes=[];
    for(let i=0;i<N;i++){this.k[i]=.22+this.land[i]*.53;this.p[i]=.75-this.land[i]*.53;this.d[i]=this.r()<.06?2.4:0;}
    for(const [sp,n] of [1450,1150,150,250].entries()){
      for(let i=0;i<n;i++){
        const a=this.make(sp,Math.floor(this.r()*N),5+this.r()*9,null,null);
        if(sp<2){
          a.clan=i%5;
          a.rule=this.cfg.policy==='mixed'?a.clan:policies.indexOf(this.cfg.policy)-1;
        }
        a.age=Math.floor(a.life*.43*this.r());
        if(sp<2 && i%2===0){a.s=this.sym(null);a.s.store=.2*this.r()}
        this.a.push(a);
      }
    }
  }
  gene(x){
    if(this.r()>=this.cfg.mutation)return x;
    const y=clip(x+.24*(this.r()+this.r()-1));if(y!==x)this.c.mutated++;return y;
  }
  make(sp,pos,e,m,f){
    const r=this.r, inherit=k=>m?this.gene(f&&r()<.5?f[k]:m[k]):.12+.76*r();
    const speed=inherit('speed'),armor=inherit('armor'),trust=inherit('trust'),id=++this.id;
    return {id,sp,pos,e,age:0,clan:m?m.clan:-1,rule:m?m.rule:-1,helped:0,received:0,used:-1,
      book:null,life:Math.floor((sp===2?380:220)*(1+r()*.65)),speed,armor,trust,
      family:m?m.family:id,gen:m?m.gen+1:0,children:0,next:-1,cool:0,s:null,
      // State 0 = last interaction cost energy, 1 = gained energy. Columns: keep / release / offer.
      q:[0,0,0,0,0,0],n:[0,0,0,0,0,0],heading:Math.floor(r()*8)};
  }
  sym(parent){
    const g=parent?this.gene(parent.g):.06+.84*this.r(), [net,profit]=exchange(g);
    const id=++this.sid,rho=parent?this.gene(parent.rho+.5)-.5:this.r()-.5;
    return {id,g,rho,offer:false,net,profit,store:0,age:0,block:0,last:-1,family:parent?parent.family:id,gen:parent?parent.gen+1:0};
  }
  drought(){this.shockEnd=this.t+120;this.events.push({t:this.t,event:'drought'});}
  index(){
    this.head.fill(-1);this.hunt.fill(0);this.food.fill(0);
    const a=this.a;
    for(let i=0;i<a.length;i++){
      const z=a[i],j=z.pos;z.next=this.head[j];this.head[j]=i;
      if(z.sp===2)this.hunt[j]++;else if(z.sp<2)this.food[j]++;
    }
  }
  neighbor(z,mode){
    // Randomize which neighboring cell is tried first.
    const loc=nearby[z.pos],off=Math.floor(this.r()*9);
    for(let i=0;i<9;i++){
      const j=loc[(off+i)%9];
      if(!this.food[j])continue;
      for(let k=this.head[j];k>=0;k=this.a[k].next){
        const b=this.a[k];if(b===z||b.e<=0||b.sp>=2)continue;
        if(mode===0?b.sp===z.sp:!b.s)return b;
      }
    }
    return null;
  }
  move(a){
    const r=this.r,sp=a.sp,pos=a.pos;
    if(r()>.30+.65*a.speed)return;
    const ns=nearby[pos];let best=-Infinity,target=pos;
    // Choose locally, before any harvest. Different species compete for part of the same resources.
    for(let k=0;k<6;k++){
      const j=k===0?pos:ns[Math.floor(r()*9)];
      let v;
      if(sp<2){
        const f=sp===0?this.k[j]:this.p[j];
        v=f-.10*this.food[j]-.32*this.hunt[j]+.23*r();
      }else if(sp===2)v=(this.food[j]?1:0)+.32*r()-.10*this.hunt[j];
      else v=Math.min(1.2,this.d[j])+.24*r();
      if(v>best){best=v;target=j;}
    }
    if(target!==pos){
      a.pos=target;this.c.moves++;
      const dx=(target%W-pos%W+W+1)%W-1,dy=(Math.floor(target/W)-Math.floor(pos/W)+H+1)%H-1;
      a.heading=[5,6,7,4,0,0,3,2,1][dx+1+3*(dy+1)];
      a.e-=.027+.023*a.armor;
    }
  }
  flash(kind,a){if(this.flashes.length<230)this.flashes.push([kind,a.pos,a.id]);}
  update(a,k,reward){
    if(!this.cfg.learning)return;
    a.n[k]++;a.q[k]+=.36*(reward-a.q[k]);this.c.qUpdates++;
  }
  host(a){
    const s=a.s;if(!s)return;
    const light=.50+.72*this.land[a.pos]+.18*this.sun;
    [s.net,s.profit]=terms(s,light,this.cfg.response,s.offer);
    if(s.offer){
      const diff=s.net-FEE*(2.25*light*s.g-1);
      this.c.tests++;this.c.delta+=diff;
      if(diff>0)this.c.repaid++;else this.c.taxed++;
    }
    a.e+=s.net;s.store+=s.profit;s.age++;s.block+=s.net;
    if(s.net>0)this.c.gifts+=s.net; else this.c.losses-=s.net;
    if(s.store<-.10){a.s=null;this.c.deadSym++;return}
    // Six intervals of compulsory sampling, then an epsilon-soft contextual bandit.
    // No access to the symbiont's heritable g or to the other agent's utility.
    if(s.age%WINDOW===0){
      if(s.last!==-1)this.update(a,s.last,s.block);
      const good=s.block>0;
      const state=this.cfg.noise?Number(this.extra()<.5):Number(good);
      const k=3*state;
      const prior=1.6*(a.trust-.5);
      const keep=Math.exp(prior+6*a.q[k]),drop=Math.exp(6*a.q[k+1]),give=Math.exp(prior-.6+6*a.q[k+2]);
      const x=this.r(),sum=keep+drop+give;
      const choice=x<.09?Math.floor(x/.03):((x-.09)/.91)*sum<keep?0:((x-.09)/.91)*sum<keep+drop?1:2;
      if(choice!==1){
        s.offer=choice===2;
        if(s.offer)this.c.bonus++;
        if(good)this.c.keepGood++;else this.c.keepBad++;
        s.last=k+choice;s.block=0;
      }else{
        if(good)this.c.rejectGood++;else this.c.rejectBad++;
        this.update(a,k+1,-DISMISS);a.e-=DISMISS;a.s=null;this.c.evict++;this.c.deadSym++;return;
      }
    }
    if(s.store>=.22&&this.r()<.32){
      const b=this.neighbor(a,1);
      if(b){s.store-=.22;b.s=this.sym(s);this.c.contact++;this.c.bornSym++;this.flash(s.net>0?1:2,b);}
    }
  }
  // An individual can provide one service per tick. No group reward or population floor.
  assist(z,alarm){
    if(z.rule===0)return false;
    const loc=nearby[z.pos],off=(this.t+z.id)%9;
    for(let i=0;i<9;i++){
      const j=loc[(off+i)%9];
      if(!this.food[j])continue;
      for(let k=this.head[j];k>=0;k=this.a[k].next){
        const a=this.a[k],u=a.rule;
        if(a===z||a.sp>=2||a.e<(alarm?3:7)||a.used===this.t||u===0||u===4)continue;
        if((alarm&&u===5)||(!alarm&&u===6)||(u===2&&a.clan!==z.clan))continue;
        const t=this.tribes[a.clan],b=this.tribes[z.clan];
        if(u===3 && a.book?.get(z.id)===-1){t.refused++;continue;}
        if(u===3){
          if(!a.book)a.book=new Map();
          if(a.book.get(z.id)===1)t.returned++;
          a.book.set(z.id,-1);
        }
        if(z.rule===3){
          if(!z.book)z.book=new Map();
          z.book.set(a.id,1);
        }
        a.used=this.t;a.helped++;z.received++;
        if(alarm){a.e-=.12;t.alert++;b.warned++;}
        else{a.e-=.90;z.e+=.81;t.aid++;b.receive++;}
        if(this.flashes.length<230)this.flashes.push([alarm?3:4,z.pos,z.id,a.pos]);
        return true;
      }
    }
    return false;
  }
  die(a,eaten=false){
    if(a.sp<2){
      const t=this.tribes[a.clan];t.dead++;t.alive--;
      if(a.gen===0)t.founders--;
      if(eaten)t.eaten++;
      if(t.alive===0)t.extinct=this.t;
    }
    if(a.e>0)this.d[a.pos]+=a.e*.83;
    if(a.s)this.c.deadSym++;
    this.c.dead++;a.e=-1;
  }
  step(){
    const r=this.r,A=this.a,n=A.length,c=this.c;
    this.t++;this.flashes.length=0;this.sun=Math.cos(Math.PI*2*this.t/PERIOD);
    for(const t of this.tribes){
      if(this.t<=HORIZON)t.rm+=t.founders;
      t.years+=t.alive;
    }
    const cycle=(this.t-1)%PERIOD;
    this.scarce=this.t<=this.shockEnd||((this.cfg.climate==='famine'||this.cfg.climate==='dark')&&cycle>=60&&cycle<180);
    const wave=Math.sin(Math.PI*2*this.t/PERIOD),scarce=this.scarce?.28:1;
    for(let j=0;j<N;j++){
      const v=this.land[j];
      this.k[j]+=(1-this.k[j])*(.008+.041*v)*(1+.42*wave)*scarce;
      this.p[j]+=(1-this.p[j])*(.008+.041*(1-v))*(1-.42*wave)*scarce;
      this.d[j]*=.985;
    }
    for(let i=n-1;i>0;i--){const j=Math.floor(r()*(i+1)),b=A[i];A[i]=A[j];A[j]=b;}
    this.index();
    for(let i=0;i<n;i++)this.move(A[i]);
    this.index();
    for(let i=0;i<n;i++){
      const z=A[i],j=z.pos,sp=z.sp;
      if(z.e<=0){this.die(z);continue;}
      z.age++;if(z.age>z.life){this.die(z);continue;}
      z.e-=(sp<2?.12:sp===2?.135:.078)+.083*z.speed*z.speed+.055*z.armor*z.armor;
      if(sp<2){
        const f=sp===0?this.k:this.p,g=sp===0?this.p:this.k;
        const v=Math.min(f[j],.60),w=Math.min(g[j],(.60-v)*.45);
        z.e+=v+.76*w;f[j]-=v;g[j]-=w;
        this.host(z);
      }else if(sp===3){
        const v=Math.min(.82,this.d[j]);z.e+=.87*v;this.d[j]-=v;
      }
      if(z.e<=0)this.die(z);
    }
    for(let i=0;i<n;i++){
      const a=A[i];if(a.sp<2&&a.e>0&&a.e<4)this.assist(a,false);
    }
    for(let i=0;i<n;i++){
      const z=A[i];if(z.sp!==2||z.e<=0||(z.cool>0&&z.cool-- > 0)||z.e>16)continue;
      const j=z.pos;
      for(let k=this.head[j];k>=0;k=A[k].next){
        const b=A[k];if(b.e<=0||b.sp>=2)continue;
        const warned=this.assist(b,true);
        const risk=(.37+.30*z.speed)*(1-.68*b.armor);
        if(r()<risk*(warned&&this.cfg.climate!=='murky'&&this.cfg.climate!=='dark' ? .36 : 1)){
          const prey=b.e; z.e+=.55*prey; b.e=.45*prey; this.die(b,true);c.kills++;
          z.cool=3;this.flash(0,z);
        }
        break;
      }
    }
    for(let i=0;i<n;i++){
      const a=A[i];if(a.e<16||a.age<24)continue;
      let f=null;
      if(a.sp===1){f=this.neighbor(a,0);if(!f)continue;}
      if(A.length>=LIMIT){this.limited=true;break;}
      a.e=(a.e-.65)/2;a.children++;
      const b=this.make(a.sp,nearby[a.pos][Math.floor(r()*9)],a.e,a,f);
      if(a.s&&a.s.store>=.08&&r()<this.cfg.vertical){
        b.s=this.sym(a.s);a.s.store-=.08;c.vertical++;c.bornSym++;
      }
      if(f)c.cross++;
      if(b.sp<2){const t=this.tribes[b.clan];t.birth++;t.alive++}
      A.push(b);c.birth++;this.top=Math.max(this.top,b.gen);
    }
    let w=0;for(let i=0;i<A.length;i++)if(A[i].e>0)A[w++]=A[i];A.length=w;
    if(this.t===120)for(const t of this.tribes)t.at120=t.founders;
  }
  groups(){
    const groups=this.tribes.map(t=>({...t,rmst:t.rm/520,personTime:t.years/520}));
    for(const a of this.a)if(a.sp<2)groups[a.clan].energy+=a.e;
    return groups;
  }
  metrics(){
    const counts=[0,0,0,0],fam=new Set();let speed=0,armor=0,mutual=0,drain=0,sym=0,share=0,generation=0,net=0,responsive=0,react=0;
    for(const a of this.a){
      counts[a.sp]++;fam.add(a.family);generation=Math.max(generation,a.gen);
      if(a.sp<2){speed+=a.speed;armor+=a.armor;}
      if(a.s){
        sym++;share+=a.s.g;net+=a.s.net;react+=a.s.rho;if(a.s.rho>0)responsive++;const rel=relation(a.s);
        if(rel>0)mutual++;if(rel<0)drain++;
      }
    }
    const mean=a=>a.reduce((s,x)=>s+x,0)/N, hosts=counts[0]+counts[1]||1;
    return {tick:this.t,kelp:mean(this.k),plankton:mean(this.p),carrion:mean(this.d),
      sym,mutual,drain,neutral:sym-mutual-drain,a:counts[0],b:counts[1],pred:counts[2],scav:counts[3],
      pop:this.a.length+sym,share:share/(sym||1),...this.c,generation:this.top,liveGen:generation,responsive,react:react/(sym||1),families:fam.size,hostSpeed:speed/hosts,
      hostArmor:armor/hosts,avgReturn:net/(sym||1),shock:Math.max(0,this.shockEnd-this.t),scarce:!!this.scarce};
  }
}
