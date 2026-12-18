import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {ReefWorld,reefScores,OBS,K,P,X} from '../reef.mjs';
const read=k=>readFileSync(new URL('../'+k,import.meta.url),'utf8');
const actors=JSON.parse(read('results/reef/actors.json'));
const table=k=>read('results/'+k).trim().split(/\r?\n/).map(line=>line.split(','));
const digest=paths=>createHash('sha256').update(paths.map(read).join('')).digest('hex');
test('HGE scores follow candidate identity when the list is permuted and ignore padded slots',()=>{
  for(const n of [2,3,7])for(const key of ['hge-103','hgeSelf-419','ptr-211']){
    const x=Float32Array.from({length:OBS},(_,i)=>Math.sin(i));
    x.fill(0,OBS-K);x.fill(1,OBS-K,OBS-K+n);
    const y=x.slice(),m=actors[key][4];
    const start=i=>2*X+i*2*P;
    for(let i=0;i<n;i++)y.set(x.subarray(start(n-1-i),start(n-i)),start(i));
    y.fill(8,start(n),OBS-K);
    const a=reefScores(m,x,n),b=reefScores(m,y,n);
    assert.equal(a.length,n+1);
    for(let i=0;i<=n;i++)assert.ok(Math.abs(a[i]-b[i?n-i+1:0])<1e-9);
  }
});
test('unobserved partner type and symbiont are unavailable as actor inputs',()=>{
  const build=flag=>{
    let input;
    const w=new ReefWorld({players:8},actors['hge-211'],{offer:(a,k,lp,x)=>{input=x}});
    const a=w.a[3000],b=w.a[1];b.rule=flag?4:1;b.s=flag?{store:.3}:null;
    w.scarce=false;w.ballot(a,[b],true);return input;
  };
  assert.deepEqual(build(true),build(false));
});
test('a single donor can serve at most one of several simultaneous requests',()=>{
  const model=structuredClone(actors['mappo-103']);
  const w=new ReefWorld({players:4},model);
  model[4].last[0].fill(0);model[4].last[1]=[0,1,2,3,100,100,100,100];
  w.a=w.a.slice(3000,3009);
  const [a,...others]=w.a;
  for(const z of w.a){z.e=2;z.pos=100;z.rule=1}
  a.e=9;a.rule=7;w.t=1;w.scarce=false;
  assert.equal(w.distribute(others,false).size,1);
  assert.equal(w.distribute(others,true).size,0);
  assert.equal(w.hist[3],1);assert.equal(w.coalitions[3],1);assert.equal(a.e,8.1);
  assert.equal(others.filter(z=>z.received===1).length,1);
});
test('complete engine, independent training and evaluation records',()=>{
  const g=JSON.parse(read('results/reef/summary.json'));
  assert.equal(g.engine,digest(['ecology.mjs','six.mjs','reef.mjs']));
  assert.ok(g.maxErr<.0002);assert.equal(Object.keys(actors).length,24);
  assert.equal(table('reef/learning.csv').length,865);
  assert.equal(table('reef/worlds.csv').length,2689);
  for(const [dir,n] of [['shoal',129024],['shoal-check',65536]]){
    const data=JSON.parse(read('results/'+dir+'/summary.json'));
    assert.equal(data.n,n);assert.equal(data.engine,digest(['rl/shoal.py','rl/hge.py']));
    assert.equal(table(dir+'/worlds.csv').length,n+1);
    assert.equal(table(dir+'/learning.csv').length,16*80+1);
  }
});
test('replay matches the complete short horizon on sa1 with both participant limits',()=>{
  const [head,...data]=table('reef/worlds.csv');
  for(const [arm,run,seed,climate,players] of [['hge',419,41006,'clear',8],['mappo',211,41005,'dark',4]]){
    const r=data.find(row=>[players,climate,seed,arm,run].every((v,i)=>row[i]===String(v))&&row[head.indexOf('probe')]==='main');
    const w=new ReefWorld({seed,climate,players},actors[arm+'-'+run]);
    assert.equal(w.metrics().pop,5080);
    assert.deepEqual(Array.from({length:4},(_,k)=>w.a.filter(z=>z.clan===5&&z.family%4===k).length),[130,130,130,130]);
    for(let i=1;i<=240;i++){
      w.step();if(i%24===0)assert.equal(w.tribes[5].alive,+r[head.indexOf('t'+i)]);
    }
    for(const k of ['alive','rmst','birth','dead','alert','aid','receive','warned'])assert.equal(w.groups()[5][k],+r[head.indexOf(k)]);
    for(let i=1;i<=7;i++)assert.equal(w.hist[i],+r[head.indexOf('candidates'+i)]);
    assert.ok(w.hist[players-1]>0);
  }
});
test('simultaneous replay has valid targets, energy conservation, and exact scores in held-out CSV',()=>{
  const traces=JSON.parse(read('results/shoal-check/trace.json'));
  const [, ...data]=table('shoal-check/worlds.csv');
  assert.equal(Object.keys(traces).length,16);
  for(const [key,trace] of Object.entries(traces)){
    const [n,arm,probe]=key.split('-');
    const r=data.find(z=>z[0]===arm&&z[1]==='523'&&z[2]===probe&&z[3]===n&&z[4]==='0');
    let steps=0,sent=0,extra=0;
    for(const {target,before,after,cost} of trace){
      sent+=target.filter(Boolean).length;
      for(let i=0;i<+n;i++){
        if(target[i])assert.ok(target[i]!==i+1&&before[i]>1.2&&before[target[i]-1]>0);
        const count=target.filter(x=>x===i+1).length;
        extra+=Math.max(0,count-1);
        const e=Math.max(0,Math.min(2.4,before[i]-(target[i]?.72:0)+.67*count)-cost[i]);
        assert.ok(Math.abs(e-after[i])<1e-5);
        steps+=Number(after[i]>0);
      }
    }
    assert.deepEqual([steps/+n,sent,extra],[+r[5],+r[8],+r[9]]);
  }
});
