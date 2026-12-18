import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {World} from '../ecology.mjs';
import {SixWorld,emptyBrain,headSpecs} from '../six.mjs';
const read=k=>readFileSync(new URL('../'+k,import.meta.url),'utf8');
const brains=JSON.parse(read('results/six/actors.json'));
const stats=JSON.parse(read('results/six/summary.json'));
test('sixth founders preserve the full five-clan initial state',()=>{
  const a=new World(),b=new SixWorld({control:'kin'}),c=new SixWorld({},brains['pair-103']);
  assert.deepEqual(a.a,b.a.slice(0,3000));
  assert.equal(b.metrics().pop,5080);
  assert.equal(b.a.filter(x=>x.clan===5&&x.s).length,260);
  assert.equal(b.a.filter(x=>x.clan===5&&x.sp===1).length,230);
  assert.deepEqual(b.a.map(x=>x.pos),c.a.map(x=>x.pos));
  assert.ok(b.groups().every(x=>x.alive===520));
});
test('neural actions can refuse or support either clan, without changing the physical cost',()=>{
  const brain=emptyBrain(),w=new SixWorld({},brain);
  const donor=w.a[3000],request=w.a[1],kin=w.a[3001];
  donor.pos=request.pos=kin.pos=42;donor.e=11;request.e=kin.e=3;
  w.t=1;w.scarce=false;w.a=[donor,request,kin];w.index();
  assert.equal(w.assist(request,false),false);
  brain[3].d[1]=1;
  assert.ok(w.assist(request,false));assert.equal(donor.e,10.1);
  brain[2].d[1]=1;assert.equal(w.assist(kin,false),false);w.t++;
  assert.equal(kin.received,0);
  assert.ok(w.assist(kin,false));
  assert.equal(kin.book.get(donor.id),1);assert.equal(donor.book.get(kin.id),-1);
});
test('neural movement, host, request, and donor decisions are all invoked',()=>{
  const w=new SixWorld({},brains['pair-103']);
  for(let i=0;i<150;i++)w.step();
  const {move,sym,seek,give}=w.actions;
  assert.ok(move>0&&[sym,seek,give].every(a=>a.some(n=>n)));
  assert.equal(w.tribes[5].aid+w.tribes[5].alert,give[1]);
  assert.ok(w.a.some(a=>a.clan===5&&a.gen>0&&a.rule===7));
});
test('actor shapes, run coverage, training budgets and source hash',()=>{
  assert.equal(stats.engine,createHash('sha256').update(read('ecology.mjs')+read('six.mjs')).digest('hex'));
  assert.equal(Object.keys(brains).length,20);
  for(const net of Object.values(brains))for(const [k,[i,h,o]] of headSpecs.entries()){
    const {w,b,v,d}=net[k];assert.deepEqual([w.length,b.length,v.length,d.length],[i*h,h,h*o,o]);
    assert.ok([...w,...b,...v,...d].every(Number.isFinite));
  }
  assert.equal(read('results/six/learning.csv').trim().split('\n').length,577);
  assert.equal(read('results/six/worlds.csv').trim().split('\n').length,1825);
});
test('exported weights reproduce full 10-year trajectories from sa1 on this machine',()=>{
  const [header,...rows]=read('results/six/worlds.csv').trim().split('\n').map(r=>r.trim().split(','));
  for(const [model,climate,seed,run] of [['pair','clear',31001,103],['ippo','dark',31004,307]]){
    const row=rows.find(z=>z[0]===String(seed)&&z[1]===climate&&z[2]===model&&z[4]===String(run)&&z[header.indexOf('arm')]===model);
    assert.ok(row);
    const w=new SixWorld({seed,climate},brains[model+'-'+run]);
    for(let i=1;i<=3600;i++){
      w.step();
      if(i%360===0)assert.equal(w.tribes[5].alive,+row[header.indexOf('y'+i/360)]);
    }
    for(const k of ['rmst','birth','dead','alive','aid','alert','eaten'])assert.equal(w.groups()[5][k],+row[header.indexOf(k)]);
  }
});
