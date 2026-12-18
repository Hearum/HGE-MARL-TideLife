// A separate six-clan protocol. Keep the five-clan engine and its archived hash intact.
import {World,nearby,census,generator,terms,clans} from './ecology.mjs';
export const sixth=5, sixNames=[...clans,'学习族'];
export const rules=['solo','open','kin','reciprocal','rider','food','watch','learn'];
export const headSpecs=[[8,8,6,36],[9,12,3,0],[10,12,2,0],[16,16,2,0]];
const bounded=x=>Math.min(1,x);
export const emptyBrain=()=>headSpecs.map(([i,h,o])=>({w:Array(i*h).fill(0),b:Array(h).fill(0),v:Array(o*h).fill(0),d:Array(o).fill(0)}));
const tempHidden=new Float64Array(16),tempLogits=new Float64Array(6),tempChoices=new Float64Array(6);
export function scores(net,x,board){
  const {w,b,v,d}=net,H=b.length,O=d.length;
  for(let i=0;i<H;i++){
    let s=b[i];for(let j=0;j<x.length;j++)s+=x[j]*w[j*H+i];
    tempHidden[i]=Math.tanh(s);
  }
  for(let i=0;i<O;i++){
    let s=d[i];for(let j=0;j<H;j++)s+=v[j*O+i]*tempHidden[j];
    tempLogits[i]=s;
  }
  if(!board)return tempLogits;
  for(let i=0;i<6;i++){
    let s=0;for(let j=0;j<O;j++)s+=tempLogits[j]*board[i*O+j];
    tempChoices[i]=s;
  }
  return tempChoices;
}
export class SixWorld extends World{
  constructor(config={},brain=null,log=null){
    const {control='learn',...base}=config;
    super({...base,policy:'mixed'});
    const rule=rules.indexOf(control);
    if(rule<0||(!brain&&rule===7))throw Error('invalid sixth clan controller');
    this.cfg.control=control;this.brain=brain;this.log=log;
    this.draw=generator((this.cfg.seed^0x73abc09)>>>0);
    this.tribes.push(census());
    this.actions={move:0,sym:[0,0,0],seek:[0,0],give:[0,0],kin:[0,0],out:[0,0],guard:[0,0],share:[0,0]};
    for(let i=0;i<520;i++){
      const a=this.make(i<290?0:1,Math.floor(this.r()*this.land.length),5+9*this.r(),null,null);
      a.age=Math.floor(this.r()*a.life*.43);a.clan=sixth;a.rule=rule;
      if(i%2===0){a.s=this.sym(null);a.s.store=this.r()*.2}
      this.a.push(a);
    }
    this.candidates=new Float64Array(36);this.sites=new Int32Array(6);
    this.clearSignal=Number(this.cfg.climate==='clear'||this.cfg.climate==='famine');
  }
  step(){
    this.log?.begin(this);
    super.step();
    this.log?.finish();
  }
  choose(a,k,x,board=null,partner=null){
    const logits=scores(this.brain[k],x,board),n=headSpecs[k][2];
    let best=0;for(let i=1;i<n;i++)if(logits[i]>logits[best])best=i;
    if(!this.log)return best;
    let sum=0;const top=logits[best];
    for(let i=0;i<n;i++)sum+=Math.exp(logits[i]-top);
    let u=this.draw()*sum,index=0;
    for(;index<n-1;index++){u-=Math.exp(logits[index]-top);if(u<=0)break;}
    this.log.write(a,k,index,logits[index]-top-Math.log(sum),x,board,partner);
    return index;
  }
  move(a){
    if(a.clan!==sixth||!this.brain)return super.move(a);
    const pos=a.pos;
    if(this.r()>.30+.65*a.speed)return;
    const ns=nearby[pos],q=this.candidates,sites=this.sites;
    for(let k=0;k<6;k++){
      const j=k===0?pos:ns[Math.floor(this.r()*9)],i=6*k;sites[k]=j;
      const f=a.sp===0?this.k[j]:this.p[j],g=a.sp===0?this.p[j]:this.k[j];
      q[i]=f;q[i+1]=g;q[i+2]=bounded(this.food[j]/3);
      q[i+3]=bounded(this.hunt[j]);q[i+4]=Number(pos===j);q[i+5]=this.land[j];
    }
    const act=this.choose(a,0,[a.e/10,a.armor,a.speed,a.sp,Number(!!a.s),Number(this.scarce),this.clearSignal,1],q);
    this.actions.move++;
    const j=sites[act];
    if(j!==pos){
      a.pos=j;this.c.moves++;a.e-=.027+.023*a.armor;
      const dx=(j%120-pos%120+121)%120-1,dy=((j/120|0)-(pos/120|0)+73)%72-1;
      a.heading=[5,6,7,4,0,0,3,2,1][dx+1+3*(dy+1)];
    }
  }
  host(a){
    if(a.clan!==sixth||!this.brain)return super.host(a);
    const s=a.s;if(!s)return;
    const light=.50+.72*this.land[a.pos]+.18*this.sun;
    [s.net,s.profit]=terms(s,light,this.cfg.response,s.offer);
    if(s.offer){
      const diff=s.net-.105*(2.25*light*s.g-1);
      this.c.tests++;this.c.delta+=diff;
      if(diff>0)this.c.repaid++;else this.c.taxed++;
    }
    a.e+=s.net;s.store+=s.profit;s.age++;s.block+=s.net;
    if(s.net>0)this.c.gifts+=s.net;else this.c.losses-=s.net;
    if(s.store<-.10){a.s=null;this.c.deadSym++;return}
    if(s.age%6===0){
      const act=this.choose(a,1,[a.e/10,a.armor,light,s.block*2,s.net*10,Number(s.offer),
        bounded(s.age/36),Number(this.scarce),a.trust]);
      this.actions.sym[act]++;
      if(act===1){
        if(s.block>0)this.c.rejectGood++;else this.c.rejectBad++;
        a.e-=.065;a.s=null;this.c.evict++;this.c.deadSym++;return;
      }
      if(s.block>0)this.c.keepGood++;else this.c.keepBad++;
      s.offer=act===2;if(s.offer)this.c.bonus++;s.block=0;
    }
    if(s.store>=.22&&this.r()<.32){
      const b=this.neighbor(a,1);
      if(b){s.store-=.22;b.s=this.sym(s);this.c.contact++;this.c.bornSym++;this.flash(s.net>0?1:2,b)}
    }
  }
  assist(z,alarm){
    if(this.cfg.control!=='learn')return super.assist(z,alarm);
    if(z.rule===0)return false;
    if(z.rule===7){
      const request=this.choose(z,2,[Number(alarm),z.e/10,z.armor,z.speed,this.clearSignal,
        Number(this.scarce),bounded(z.received/5),bounded(z.helped/5),z.sp,Number(!!z.s)]);
      this.actions.seek[request]++;if(!request)return false;
    }
    const loc=nearby[z.pos],off=(this.t+z.id)%9;
    for(let i=0;i<9;i++){
      const j=loc[(off+i)%9];if(!this.food[j])continue;
      for(let k=this.head[j];k>=0;k=this.a[k].next){
        const a=this.a[k],u=a.rule;
        if(a===z||a.sp>=2||a.e<(alarm?3:7)||a.used===this.t||u===0||u===4)continue;
        if((alarm&&u===5)||(!alarm&&u===6)||(u===2&&a.clan!==z.clan))continue;
        const t=this.tribes[a.clan],b=this.tribes[z.clan];
        if(u===3&&a.book?.get(z.id)===-1){t.refused++;continue}
        if(u===7){
          const same=a.clan===z.clan;
          const give=this.choose(a,3,[Number(alarm),Number(same),a.e/10,z.e/10,a.armor,z.armor,
            a.sp,z.sp,this.clearSignal,Number(this.scarce),a.book?.get(z.id)??0,
            bounded(a.received/5),bounded(a.helped/5),bounded(this.food[j]/3),
            bounded(this.hunt[j]),Number(a.pos===z.pos)],null,z);
          const d=this.actions;
          d.give[give]++;d[same?'kin':'out'][give]++;d[alarm?'guard':'share'][give]++;
          if(!give){t.refused++;continue}
        }
        if(u===3||u===7){
          if(!a.book)a.book=new Map();
          if(a.book.get(z.id)===1)t.returned++;
          a.book.set(z.id,-1);
        }
        if(z.rule===3||z.rule===7){
          if(!z.book)z.book=new Map();z.book.set(a.id,1);
        }
        a.used=this.t;a.helped++;z.received++;
        if(alarm){a.e-=.12;t.alert++;b.warned++}
        else{a.e-=.90;z.e+=.81;t.aid++;b.receive++}
        if(this.flashes.length<230)this.flashes.push([alarm?3:4,z.pos,z.id,a.pos]);
        return true;
      }
    }
    return false;
  }
}
