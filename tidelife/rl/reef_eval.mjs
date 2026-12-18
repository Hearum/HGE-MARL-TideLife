import {ReefWorld} from '../reef.mjs';
import {climates} from '../ecology.mjs';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync,renameSync,existsSync,mkdirSync} from 'node:fs';
import {Worker,isMainThread,workerData,parentPort} from 'node:worker_threads';
const arms=['hge','mappo','ptr','ippo','hgeSelf','mappoSelf'],training=[103,211,307,419];
const hash=data=>createHash('sha256').update(data).digest('hex');
const engine=hash(['ecology.mjs','six.mjs','reef.mjs'].map(p=>readFileSync(p)).join(''));
class Cross extends ReefWorld{
  constructor(cfg,models){
    super(cfg,models[0]);this.ensemble=models;
    this.heads=models.map(m=>m.slice(0,4));
  }
  choose(a,...args){this.brain=this.heads[a.family%4];return super.choose(a,...args)}
  ballot(a,...args){this.social=this.ensemble[a.family%4][4];return super.ballot(a,...args)}
}
function evaluate(job){
  const {seed,climate,arm,run,players,files,file}=job;
  const raw=files.map(p=>readFileSync(p));
  const models=raw.map(x=>JSON.parse(x)),cfg={seed,climate,players};
  const w=run?new ReefWorld(cfg,models[0]):new Cross(cfg,models);
  if(job.probe==='noGive'){
    w.ballot=function(a,p,alarm){
      this.hist[p.length]++;this.coalitions[p.filter(z=>z.clan===5).length]++;
      this.actions.give[0]++;this.actions[alarm?'guard':'share'][0]++;
      for(const z of p)this.actions[z.clan===5?'kin':'out'][0]++;
      return -1;
    }
  }
  if(job.probe==='noSeek'){
    const request=w.request.bind(w);
    w.request=(z,alarm)=>{if(z.clan!==5)return request(z,alarm);w.actions.seek[0]++;return false};
  }
  const signature=hash(JSON.stringify(w.a)).slice(0,24);
  const groups=w.groups();
  if(groups.length!==6||groups.some(a=>a.alive!==520)||w.metrics().pop!==5080)throw Error('initialization');
  const snap=[],found=[];let short,count,early;
  for(let t=1;t<=job.ticks;t++){
    w.step();
    if(w.limited)throw Error('overflow');
    if(t===240){short=w.groups()[5];count=w.hist.slice();early=structuredClone(w.actions)}
    if(t%job.interval===0){snap.push(w.groups().map(g=>g.alive));found.push(new Set(w.a.filter(a=>a.clan===5).map(a=>a.family)).size)}
  }
  const g=w.groups(),m=w.metrics(),v=g[5],sum=k=>g.reduce((n,a)=>n+a[k],0);
  const total=w.hist.reduce((a,b)=>a+b,0),actions=w.actions;
  if(m.a+m.b!==sum('alive')||m.pop!==5080+m.birth+m.bornSym-m.dead-m.deadSym
     ||sum('alert')!==sum('warned')||sum('aid')!==sum('receive')||sum('eaten')!==m.kills
     ||g.some(t=>t.alive!==520+t.birth-t.dead||Boolean(t.extinct)!==(t.alive===0))
     ||total!==actions.give[0]+actions.give[1]||v.alert+v.aid!==actions.give[1]
     ||w.hist.slice(players).some(Boolean))throw Error('accounting');
  const r={probe:job.probe,seed,climate,arm,run,players,signature,engine,sha:raw.map(hash),...v,short,count,early,
    ticks:job.ticks,families:found.at(-1),pop:m.pop,hosts:m.a+m.b,pred:m.pred,scav:m.scav,sym:m.sym,
    actions,snap,found,hist:w.hist,mates:w.coalitions};
  writeFileSync(file+'.part',JSON.stringify(r));renameSync(file+'.part',file);
}
if(!isMainThread){
  parentPort.on('message',job=>{evaluate(job);parentPort.postMessage(job.file)});
}else{
  const [dir='runs/reef-v1',out='runs/reef-test',count='8',threads='36',duration='3600',mode='main']=process.argv.slice(2);
  const ticks=Number(duration);if(![240,3600].includes(ticks))throw Error("240 or 3600");
  mkdirSync(out,{recursive:true});
  const jobs=[];
  for(let i=0;i<Number(count);i++)for(const players of [4,8])for(const climate of climates){
    const seed=41001+i;
    for(const probe of (mode==='probes'?['noGive','noSeek']:['main']))
    for(const arm of (mode==='extra'?['a2c','a2cSelf','ippoSelf']:probe==='main'?arms:['hge','mappo']))for(const run of (probe==='main'&&['hge','mappo'].includes(arm)?[...training,0]:training)){
      const file=out+'/'+(probe==='main'?'':probe+'-')+[arm,run,seed,climate,players].join('-')+'.json';
      const files=(run?[run]:training).map(r=>dir+'/'+arm+'-'+r+'/actor.json');
      if(!existsSync(file))jobs.push({probe,ticks,interval:ticks/10,seed,climate,arm,run,players,file,files});
    }
  }
  let n=0;
  console.log(new Date(),jobs.length,engine);
  const ready=new Set();
  function dispatch(w){
    if(!jobs.length){w.terminate();return}
    const j=jobs.findIndex(q=>q.files.every(p=>ready.has(p)||existsSync(p)&&ready.add(p)));
    if(j<0){setTimeout(()=>dispatch(w),3000);return}
    w.postMessage(jobs.splice(j,1)[0]);
  }
  for(let i=0;i<Number(threads);i++){
    const w=new Worker(new URL(import.meta.url));
    w.on('message',f=>{n++;if(n%40===0)console.log(new Date(),n,f);dispatch(w)});
    dispatch(w);
  }
}
