// The multi-recipient branch. All lineages have the same spatial matching and capacity rules.
// Local inference mirrors rl/hge.py. No critic variables or supervision targets enter these functions.
import {SixWorld} from './six.mjs';
import {nearby,N,HORIZON,PERIOD,LIMIT} from './ecology.mjs';
export const K=7, D=8, X=12, P=12, OBS=X*2+K*P*2+K;
const zeros=n=>new Float64Array(n),sig=v=>1/(1+Math.exp(-v));
function lin(l,x,silu=false){
  const [W,b]=l,h=b.length,v=zeros(h);
  for(let j=0;j<h;j++){let z=b[j];for(let i=0;i<x.length;i++)z+=W[j*x.length+i]*x[i];v[j]=silu?z*sig(z):z}
  return v;
}
function cat(...list){const x=zeros(list.reduce((a,b)=>a+b.length,0));let i=0;for(const z of list){x.set(z,i);i+=z.length}return x}
function norm(l,x,y){
  const [a,b]=l,n=a.length,v=zeros(n);let m=0,s=0;
  for(let i=0;i<n;i++){v[i]=x[i]+y[i];m+=v[i]}m/=n;
  for(let i=0;i<n;i++)s+=(v[i]-m)**2;
  s=1/Math.sqrt(s/n+1e-5);
  for(let i=0;i<n;i++)v[i]=(v[i]-m)*s*a[i]+b[i];return v;
}
function recur(m,key,x){
  const n=x.length/2,h=zeros(D);
  for(let i=0;i<2;i++){
    const e=lin(m[key+'Enc'],x.subarray(i*n,i*n+n),true);
    const v=lin(m[key+'I'],e),u=lin(m[key+'H'],h);
    for(let j=0;j<D;j++){
      const r=sig(v[j]+u[j]),g=sig(v[j+D]+u[j+D]);
      h[j]=g*h[j]+(1-g)*Math.tanh(v[j+2*D]+r*u[j+2*D]);
    }
  }
  return h;
}
function relate(m,tokens){
  const n=tokens.length,qkv=tokens.map(x=>lin(m.qkv,x));
  return tokens.map((x,i)=>{
    const o=zeros(D),w=zeros(n);
    for(let h=0;h<D;h+=2){
      let top=-Infinity,sum=0;
      for(let j=0;j<n;j++){
        const q=qkv[i],k=qkv[j];
        w[j]=(q[h]*k[D+h]+q[h+1]*k[D+h+1])*Math.SQRT1_2;top=Math.max(w[j],top);
      }
      for(let j=0;j<n;j++){w[j]=Math.exp(w[j]-top);sum+=w[j]}
      for(let j=0;j<n;j++){const f=w[j]/sum;o[h]+=f*qkv[j][h+2*D];o[h+1]+=f*qkv[j][h+2*D+1]}
    }
    const y=norm(m.ln1,x,lin(m.proj,o));
    return norm(m.ln2,y,lin(m.ff2,lin(m.ff1,y,true)));
  });
}
export function reefScores(m,x,n){
  if(m.flat)return lin(m.last,lin(m.mid,lin(m.flat,x,true),true));
  const me=recur(m,'s',x.subarray(0,X*2)),peers=[];
  for(let i=0;i<n;i++){const j=2*X+i*2*P;peers.push(recur(m,'p',x.subarray(j,j+P*2)))}
  const r=m.qkv?relate(m,peers):peers;
  const pool=zeros(D);for(const p of r)for(let j=0;j<D;j++)pool[j]+=p[j]/n;
  const z=lin(m.fuse,cat(me,pool),true),v=zeros(n+1);v[0]=lin(m.pass,z)[0];
  for(let i=0;i<n;i++){
    const belief=m.belief?lin(m.belief,r[i]).map(sig):zeros(2);
    const j=2*X+i*2*P+P;
    v[i+1]=lin(m.out,lin(m.pointer,cat(z,r[i],x.subarray(j,j+P),belief),true))[0];
  }
  return v;
}
export class ReefWorld extends SixWorld{
  constructor(cfg,model,recorder=null){
    const {players=4,...base}=cfg;
    super({...base,control:'learn'},model.slice(0,4),recorder);
    if(![4,8].includes(players))throw Error('unknown group size');
    this.cfg.players=players;this.limit=players-1;this.social=model[4];
    this.hist=Array(K+1).fill(0);this.coalitions=Array(K+1).fill(0);
    this.socialLog=recorder;this.inbox=Array.from({length:9},()=>[]);
    this.givers=Array.from({length:9},()=>[]);
    this.mask=cfg.mask||'';
  }
  ballot(a,peers,alarm){
    const n=peers.length,t=this.t;
    this.hist[n]++;
    if(!a.seen)a.seen=new Map();
    const x=new Float32Array(OBS),actors=this.actions;
    if(a.pastSelf)x.set(a.pastSelf);
    const s=[+alarm,a.e/10,a.armor,a.speed,a.sp,+!!a.s,this.clearSignal,+this.scarce,
      Math.min(a.helped/6,1),Math.min(a.received/6,1),n/K,1];
    x.set(s,X);a.pastSelf=s;
    let kins=0;
    for(let i=0;i<n;i++){
      const z=peers[i],same=z.clan===5,prev=a.seen.get(z.id);
      let j=X*2+i*2*P;
      if(prev)x.set(prev,j);
      const p=[+same,z.e/10,z.armor,z.speed,z.sp,a.book?.get(z.id)??0,+alarm,
        Math.min(this.food[z.pos]/3,1),Math.min(this.hunt[z.pos],1),this.land[z.pos],+!!prev,1];
      x.set(p,j+P);a.seen.set(z.id,p);x[OBS-K+i]=1;
      if(same)kins++;
    }
    this.coalitions[kins]++;
    const logits=reefScores(this.social,x,n);
    let index=0;
    for(let j=1;j<=n;j++)if(logits[j]>logits[index])index=j;
    if(this.log){
      let sum=0;const top=logits[index];
      for(let i=0;i<=n;i++)sum+=Math.exp(logits[i]-top);
      let u=this.draw()*sum;index=0;
      for(;index<n;index++){u-=Math.exp(logits[index]-top);if(u<=0)break}
      this.log.offer(a,index,logits[index]-top-Math.log(sum),x,peers);
    }
    actors.give[+!!index]++;actors[alarm?'guard':'share'][+!!index]++;
    for(let i=0;i<n;i++)actors[peers[i].clan===5?'kin':'out'][+(index===i+1)]++;
    return index-1;
  }
  request(z,alarm){
    if(z.rule!==7)return z.rule!==0;
    const ask=this.choose(z,2,[+alarm,z.e/10,z.armor,z.speed,this.clearSignal,
      +this.scarce,Math.min(1,z.received/5),Math.min(1,z.helped/5),z.sp,+!!z.s]);
    this.actions.seek[ask]++;return !!ask;
  }
  distribute(needy,alarm){
    // Nine 40 x 24 shoals. Only matching uses the shoal; movement and feeding remain local.
    const region=j=>Math.floor((j%120)/40)+3*Math.floor(j/2880);
    const requests=this.inbox,donors=this.givers;
    for(let i=0;i<9;i++){requests[i].length=0;donors[i].length=0}
    for(const z of needy)if(this.request(z,alarm))requests[region(z.pos)].push(z);
    for(const a of this.a){
      if(a.sp>=2||a.e<(alarm?3:7)||a.used===this.t||a.rule===0||a.rule===4)continue;
      donors[region(a.pos)].push(a);
    }
    const served=new Set();
    for(let i=0;i<9;i++){
      const pool=requests[i];
      // Independent of the policy sampling stream. Every donor gets a random ordering.
      for(const a of donors[i]){
        if(!pool.length)break;
        const n=Math.min(pool.length,this.limit+1);
        for(let k=0;k<n;k++){const j=k+Math.floor(this.r()*(pool.length-k)),tmp=pool[j];pool[j]=pool[k];pool[k]=tmp}
        const peers=[];
        for(let k=0;k<n&&peers.length<this.limit;k++)if(pool[k]!==a)peers.push(pool[k]);
        if(!peers.length)continue;
        let pick;
        if(a.rule===7)pick=this.ballot(a,peers,alarm);
        else pick=peers.findIndex(z=>a.rule===1||(a.rule===2&&a.clan===z.clan)||(a.rule===3&&a.book?.get(z.id)!==-1));
        const g=this.tribes[a.clan];
        if(pick<0){g.refused++;continue}
        const z=peers[pick],b=this.tribes[z.clan];
        pool.splice(pool.indexOf(z),1);
        if(a.rule===3||a.rule===7){
          if(!a.book)a.book=new Map();
          if(a.book.get(z.id)===1)g.returned++;
          a.book.set(z.id,-1);
        }
        if(z.rule===3||z.rule===7){
          if(!z.book)z.book=new Map();z.book.set(a.id,1)
        }
        a.used=this.t;a.helped++;z.received++;served.add(z);
        if(alarm){a.e-=.12;g.alert++;b.warned++}
        else{a.e-=.90;z.e+=.81;g.aid++;b.receive++}
        if(this.flashes.length<230)this.flashes.push([alarm?3:4,z.pos,z.id,a.pos]);
      }
    }
    return served;
  }
  tick(){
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
    this.distribute(A.filter(a=>a.sp<2&&a.e>0&&a.e<4),false);
    const contacts=[],atRisk=new Set();
    for(let i=0;i<n;i++){
      const z=A[i];if(z.sp!==2||z.e<=0||(z.cool>0&&z.cool-- > 0)||z.e>16)continue;
      for(let k=this.head[z.pos];k>=0;k=A[k].next){
        const b=A[k];if(b.e<=0||b.sp>=2)continue;
        contacts.push([z,b]);atRisk.add(b);break;
      }
    }
    const warned=this.distribute(atRisk,true);
    for(const [z,b] of contacts){
      if(b.e<=0)continue;
      const risk=(.37+.30*z.speed)*(1-.68*b.armor);
      if(r()<risk*(warned.delete(b)&&this.clearSignal ? .36 : 1)){
        const prey=b.e;z.e+=.55*prey;b.e=.45*prey;this.die(b,true);c.kills++;
        z.cool=3;this.flash(0,z);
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
  step(){this.log?.begin(this);this.tick();this.log?.finish()}
}
