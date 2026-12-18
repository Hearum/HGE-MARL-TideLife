import {SixWorld,rules} from '../six.mjs';
import {climates} from '../ecology.mjs';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync,renameSync,existsSync,mkdirSync} from 'node:fs';
import {Worker,isMainThread,workerData} from 'node:worker_threads';
const models=['ippo','mappo','pair','a2c'],training=[103,211,307,419],fixed=rules.slice(0,5);
const hash=data=>createHash('sha256').update(data).digest('hex');
const code=hash(readFileSync('ecology.mjs')+readFileSync('six.mjs'));
// Inference-time diagnostics, applied only to donor logits. Requests and all other networks stay intact.
class Probe extends SixWorld{
  choose(a,k,x,board,partner){
    if(k===3){
      if(this.mask==='noGive')return 0;
      if(this.mask==='noTag')x[1]=0;
      if(this.mask==='noHistory')x[10]=0;
    }
    return super.choose(a,k,x,board,partner);
  }
}
function evaluate({seed,climate,model,control,run,dir,mask}){
  const bytes=model==='native'?null:readFileSync(dir+'/'+(model==='init'?'pair':model)+'-'+run+'/'+(model==='init'?'init':'actor')+'.json');
  const Engine=mask?Probe:SixWorld;
  const w=new Engine({seed,climate,control},bytes?JSON.parse(bytes):null);if(mask)w.mask=mask;
  const signature=hash(JSON.stringify(w.a,(k,v)=>k==='rule'?undefined:v)).slice(0,20);
  const initial=w.a.filter(a=>a.clan===5),snap=[],found=[];
  const actionsAt240={};
  let short,at0;
  for(let step=1;step<=3600;step++){
    w.step();
    if(w.limited)throw Error('reached population cap');
    if(step===240){short=w.groups()[5];Object.assign(actionsAt240,structuredClone(w.actions))}
    if(step===120)at0=w.tribes[5].alive;
    if(step%360===0){
      snap.push(w.groups().map(g=>g.alive));found.push(new Set(w.a.filter(a=>a.clan===5).map(a=>a.family)).size);
    }
  }
  const g=w.groups(),m=w.metrics(),v=g[5],sum=k=>g.reduce((n,a)=>n+a[k],0);
  if(initial.length!==520||m.a+m.b!==sum('alive')||m.pop!==5080+m.birth+m.bornSym-m.dead-m.deadSym
    ||sum('alert')!==sum('warned')||sum('aid')!==sum('receive')||sum('eaten')!==m.kills
    ||g.some(t=>t.alive!==520+t.birth-t.dead||Boolean(t.extinct)!==(t.alive===0)))throw Error('accounting failed');
  return {seed,climate,model,control,run,mask,signature,code,sha:bytes?hash(bytes):null,
    ...v,s120:v.at120/520,at0,count240:short.alive,ownBorn:initial.reduce((s,a)=>s+a.children,0)/520,
    share10:v.alive/Math.max(1,sum('alive')),families10:found.at(-1),pop:m.pop,
    host:m.a+m.b,pred:m.pred,scav:m.scav,sym:m.sym,short,actionsAt240,actions:w.actions,snap,found};
}
if(!isMainThread){
  for(const job of workerData){
    const {file}=job;
    const r=evaluate(job);
    writeFileSync(file+'.part',JSON.stringify(r));
    renameSync(file+'.part',file);
  }
}else{
  const [dir='runs/rl',out='runs/six',count='8',workers='36']=process.argv.slice(2);
  mkdirSync(out,{recursive:true});
  const jobs=[];
  for(let i=0;i<Number(count);i++)for(const climate of climates){
    const seed=31001+i;
    const add=(model,run,control,mask)=>{
      const file=out+'/'+[seed,climate,model,run,mask||control].join('-')+'.json';
      if(!existsSync(file))jobs.push({seed,climate,model,run,control,dir,file,mask});
    };
    if(process.argv[6]==='probe'){
      for(const run of training)for(const mask of ['noGive','noTag','noHistory'])add('pair',run,'learn',mask);
      continue;
    }
    for(const control of fixed)add('native',0,control);
    for(const run of training){
      for(const name of [...models,'init'])add(name,run,'learn');
      for(const control of fixed)add('pair',run,control);
    }
  }
  const total=jobs.length,n=Math.min(Number(workers),total);
  console.log(new Date(),total,n,code);
  // Interleave arms across lanes to avoid all slow worlds ending up on one worker.
  const buckets=Array.from({length:n},()=>[]);
  jobs.forEach((job,i)=>buckets[(i+Math.floor(i/n)*7)%n].push(job));
  await Promise.all(buckets.map(b=>new Promise((ok,fail)=>{
    const w=new Worker(new URL(import.meta.url),{workerData:b});
    w.on('error',fail);w.on('exit',code=>code?fail(Error(String(code))):ok());
  })));
  console.log(new Date(),'finished',total);
}
