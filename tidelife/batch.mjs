import {World,climates,clans,HORIZON} from './ecology.mjs';
import {createHash} from 'node:crypto';
import {writeFileSync,renameSync,readFileSync,mkdirSync} from 'node:fs';
import {availableParallelism} from 'node:os';
import {Worker,isMainThread,workerData} from 'node:worker_threads';
export const arms=['solo','open','kin','reciprocal','food','watch','mixed'];
const codeHash=createHash('sha256').update(readFileSync(new URL('ecology.mjs',import.meta.url))).digest('hex');
const sum=(a,k)=>a.reduce((s,x)=>s+x[k],0);
function run(config) {
  const w=new World(config);
  const signature=createHash('sha256').update(JSON.stringify(w.a,(k,v)=>k==='rule'?undefined:v)).digest('hex').slice(0,20);
  const end=config.policy==='mixed'?3600:1440;
  const short=[];
  for(let t=1;t<=end;t++){
    w.step();
    if(w.limited)throw Error('population limit');
    if(t===HORIZON||t%360===0){
      const m=w.metrics(),g=w.groups();
      if(m.pop!==4300+m.birth+m.bornSym-m.dead-m.deadSym||m.a+m.b!==sum(g,'alive')||
        sum(g,'aid')!==sum(g,'receive')||sum(g,'alert')!==sum(g,'warned')||m.kills!==sum(g,'eaten'))
        throw Error('accounting failure');
      short.push([t,m.a,m.b,m.pred,m.scav,m.sym,m.mutual,m.drain,...g.map(x=>x.alive)]);
    }
  }
  const g=w.groups(),m=w.metrics();
  const row={...config,signature,end,rmst:sum(g,'rm')/2600,s120:sum(g,'at120')/2600,
    time:sum(g,'years')/2600,host:m.a+m.b,birth:sum(g,'birth'),eaten:sum(g,'eaten'),alerts:sum(g,'alert'),
    aid:sum(g,'aid'),returned:sum(g,'returned'),...m};
  return {row,groups:g,short};
}
if(!isMainThread){
  const {jobs,ix,out}=workerData;
  const raw=jobs.map(run);
  const dest=out+'/part-'+ix+'.json';
  writeFileSync(dest+'.tmp', JSON.stringify({codeHash,raw}));
  renameSync(dest+'.tmp',dest);
}else{
  const count=Number(process.argv[2]||32),out=process.argv[4]||'runs/latest';
  const jobs=Array.from({length:count},(_,i)=>climates.flatMap(climate=>arms.map(policy=>({seed:7181+i,climate,policy}))));
  const n=Math.min(count,Number(process.argv[3]||4),availableParallelism());
  mkdirSync(out,{recursive:true});
  let next=0;
  async function lane(){
    while(next<jobs.length){
      const ix=next++;
      await new Promise((ok,fail)=>{
        const w=new Worker(new URL(import.meta.url),{workerData:{ix,out,jobs:jobs[ix]}});
        w.on('error',fail);w.on('exit',c=>c?fail(Error(String(c))):ok());
      });
      console.log('ready',ix,Date.now());
    }
  }
  console.log({count,n,out,codeHash,start:Date.now()});
  await Promise.all(Array.from({length:n},lane));
  console.log('completed',count*arms.length*climates.length);
}
