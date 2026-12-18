// Post-hoc intervention. Change only the strategy of the 520 founders in clan 2.
// Newborns inherit the rule of their reproducing parent, as in the main experiment.
import {World} from './ecology.mjs';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
const hash=createHash('sha256').update(readFileSync(new URL('ecology.mjs',import.meta.url))).digest('hex');
export function replaceRule(world,rule){
  let changed=0;
  for(const a of world.a)if(a.clan===2){a.rule=rule;changed++}
  if(changed!==520||world.t!==0)throw Error('apply once before running');
}
if(process.argv[2]){
  const seed=Number(process.argv[2]);
  for(const climate of ['clear','murky']){
    for(const [policy,rule] of [['rider',4],['open',1]]){
      const w=new World({seed,climate});
      replaceRule(w,rule);
      const signature=createHash('sha256').update(JSON.stringify(w.a,(k,v)=>k==='rule'?undefined:v)).digest('hex').slice(0,20);
      const counts=[520];
      for(let i=1;i<=3600;i++){w.step();if(i%360===0)counts.push(w.tribes[2].alive)}
      const m=w.metrics(),g=w.groups()[2];
      if(w.limited||m.pop!==4300+m.birth+m.bornSym-m.dead-m.deadSym||g.alive!==520+g.birth-g.dead)
        throw Error('invalid accounting');
      console.log(JSON.stringify({hash,signature,seed,climate,policy,tick:w.t,...g,counts}));
    }
  }
}
