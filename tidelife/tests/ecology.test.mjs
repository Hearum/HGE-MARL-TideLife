import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {World,nearby,N,W,terms,relation} from '../ecology.mjs';
import {replaceRule} from '../focal.mjs';

test('paired worlds, equal founders and locations, opposite edges meet',()=>{
  const w=new World(),v=new World({climate:'dark',policy:'watch'});
  assert.deepEqual(w.land,v.land);
  assert.ok(nearby[0].includes(N-1)&&nearby[0].includes(W-1));
  assert.equal(w.metrics().pop,4300);
  for(let i=0;i<5;i++){
    const a=w.a.filter(z=>z.clan===i);
    assert.equal(a.length,520);
    assert.equal(a.filter(z=>z.s).length,260);
    assert.equal(a.filter(z=>z.sp===0).length,290);
  }
  assert.deepEqual(w.a.map(a=>[a.id,a.pos,a.e]),v.a.map(a=>[a.id,a.pos,a.e]));
  replaceRule(w,4);assert.equal(w.a.filter(a=>a.rule===4).length,1040);
});
test('births, deaths, symbionts, and first cohort are accounted for at every tick',()=>{
  const w=new World({seed:7181});let survived=0;
  for(let i=0;i<400;i++){
    if(i<240)survived+=w.a.filter(a=>a.sp<2&&a.gen===0).length;
    w.step();
    const g=w.groups(),m=w.metrics(),sum=k=>g.reduce((s,x)=>s+x[k],0);
    assert.equal(m.pop,4300+m.birth-m.dead+m.bornSym-m.deadSym);
    assert.equal(m.sym,m.neutral+m.mutual+m.drain);
    assert.equal(m.a+m.b,sum('alive'));assert.equal(sum('eaten'),m.kills);
    assert.equal(sum('aid'),sum('receive'));assert.equal(sum('alert'),sum('warned'));
    assert.equal(sum('rm'),survived);assert.equal(g[4].aid+g[4].alert+g[0].receive+g[0].warned,0);
    assert.ok(w.a.every(a=>a.e>0&&a.pos>=0&&a.pos<N&&Number.isFinite(a.e)));
    for(const t of g)assert.equal(t.alive,520+t.birth-t.dead);
  }
  assert.ok(w.c.cross && w.c.mutated && w.c.qUpdates && w.c.vertical && w.c.contact);
});
test('reciprocity requires a returned service and aid consumes energy',()=>{
  const w=new World(),a=w.a[3],b=w.a[1];
  w.a=[a,b];a.e=10;b.e=9;a.pos=b.pos=0;w.index();
  assert.ok(w.assist(b,false));assert.equal(a.e,9.1);assert.equal(b.e,9.81);
  w.t++;assert.equal(w.assist(b,true),false);
  assert.ok(w.assist(a,true));w.t++;assert.ok(w.assist(b,true));assert.equal(w.tribes[3].returned,1);
  w.t++;a.rule=2;assert.equal(w.assist(b,true),false);
  b.clan=a.clan;assert.ok(w.assist(b,true));
});
test('exchange sign changes with context and response, independently of identity',()=>{
  const s={g:.55,rho:.28,age:1};
  [s.net,s.profit]=terms(s,1,true,false);assert.equal(relation(s),1);
  [s.net,s.profit]=terms(s,.4,true,false);assert.equal(relation(s),-1);
  assert.ok(terms(s,1,true,true)[0]>terms(s,1,false,true)[0]);
});
test('switches disable learning, mutation, vertical carry and renewal after drought',()=>{
  const w=new World({learning:false,vertical:0,mutation:0});w.drought();
  for(let i=0;i<120;i++){w.step();assert.equal(w.scarce,true)}
  w.step();assert.equal(w.scarce,false);
  assert.equal(w.c.qUpdates+w.c.vertical+w.c.mutated,0);
  w.a=[];w.step();assert.equal(w.a.length,0);
});
test('paired solo control unaffected by signal efficacy, deterministic state',()=>{
  const a=new World({policy:'solo'}),b=new World({policy:'solo',climate:'murky'});
  for(let i=0;i<230;i++){a.step();b.step()}
  assert.deepEqual(a.metrics(),b.metrics());
  assert.deepEqual(a.groups(),b.groups());
});
test('published results correspond to this engine and a local rerun',()=>{
  const report=JSON.parse(readFileSync(new URL('../results/summary.json',import.meta.url)));
  assert.equal(report.hash,createHash('sha256').update(readFileSync(new URL('../ecology.mjs',import.meta.url))).digest('hex'));
  const rows=readFileSync(new URL('../results/worlds.csv',import.meta.url),'utf8').trim().split('\n');
  const keys=rows.shift().trim().split(',');
  assert.equal(rows.length,report.worlds);
  const row=rows.find(r=>r.startsWith('7181,clear,mixed,')).split(',');
  const w=new World({seed:7181});
  for(let t=0;t<3600;t++)w.step();
  for(const k of ['pop','generation','sym','a','b','pred','scav','mutual','drain','kills','qUpdates'])
    assert.equal(w.metrics()[k],+row[keys.indexOf(k)],k);
});
