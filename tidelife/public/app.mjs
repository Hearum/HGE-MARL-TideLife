import {ReefWorld} from '/reef.mjs';
import {SixWorld,sixNames} from '/six.mjs';
import {World,options,clans,names,relation,policies,climates,HORIZON,PERIOD} from '/ecology.mjs';
import {Atlas,hues,bond,species,adapt,fish} from './atlas.mjs';
const $=id=>document.getElementById(id), all=sel=>Array.from(document.querySelectorAll(sel));
const path={
  scope:'M22 12H17M2 12H7M12 2V7M12 17V22 M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12 M14 12A2 2 0 1 1 10 12A2 2 0 1 1 14 12',
  chart:'M3 3V21H21 M7 16V11 M12 16V6 M17 16V9',
  book:'M12 6Q6 3 2 5V20Q7 18 12 21Q17 18 22 20V5Q18 3 12 6V21',
  tune:'M3 6H8M12 6H21 M3 17H13M17 17H21 M12 6A2 2 0 1 1 8 6A2 2 0 1 1 12 6 M17 17A2 2 0 1 1 13 17A2 2 0 1 1 17 17',
  play:'M6 4L19 12L6 20Z',pause:'M8 5V19M16 5V19',step:'M5 5L15 12L5 19ZM19 5V19',
  sun:'M17 12A5 5 0 1 1 7 12A5 5 0 1 1 17 12M12 1V4M12 20V23M1 12H4M20 12H23M4 4L6 6M18 18L20 20M4 20L6 18M18 6L20 4',
  reset:'M3 11A9 9 0 1 1 6 19M3 4V11H10',plus:'M4 12H20M12 4V20',minus:'M4 12H20',
  fit:'M3 9V3H9 M15 3H21V9 M21 15V21H15 M9 21H3V15',
  arrow:'M3 12H21M14 5L21 12L14 19',export:'M12 3V16M6 10L12 16L18 10M3 16V21H21V16',close:'M5 5L19 19M19 5L5 19',
  eye:'M2 12 Q12 -3 22 12 Q12 27 2 12 M15 12A3 3 0 1 1 9 12A3 3 0 1 1 15 12',
  pulse:'M1 12H6L10 4L14 20L18 12H23',
  aid:'M5 8H21L17 4M19 16H3L7 20',growth:'M5 20Q5 6 20 4Q21 19 5 20L15 10M5 20L3 22'
};
const icon=n=>'<svg viewBox="0 0 24 24" aria-hidden="true"><path '+(n==='pause'?'stroke-width="3.5"':'')+' d="'+path[n]+'"/></svg>';
for(const el of all('[data-icon]'))el.outerHTML=icon(el.dataset.icon);
const num=x=>x.toLocaleString('en-US'), dec=x=>x.toFixed(1), sign=x=>(x>0?'+':'')+dec(x);
const tag=(label,col)=>'<span class="name"><i class="dot" style="--color:'+col+'"></i>'+label+'</span>';
const climatesCN=['清水','浑水','清水 · 旱季','浑水 · 旱季'],rulesCN=['五族共栖','全体独行','全体普惠','仅助同族','全体互惠','全体只收不助','仅分食','仅预警'];
const behavior=['独自行动，不送也不接受援助。','不分族群，向附近个体分食或预警。','只帮助本族成员，接受其他族群的帮助。','先帮一次，对方回助后才再次帮它。','接受帮助，从不付出。'];
const story=['以浅滩的藻丛为主食，可携带共栖体。','主要摄取深水浮游藻，与附近同类重组性状。','追逐两种食藻者，以捕食获得能量。','以死亡个体和捕食者留下的残余为食。','由宿主供给能量，能将一部分转为回馈。'];
const labels=[...names,'共栖体'];
$('creatures').innerHTML=story.map((desc,i)=>'<div class="item">'+tag(labels[i],species[i])+desc+'</div>').join('');
$('strategy').innerHTML=behavior.map((desc,i)=>'<div class="item">'+tag(clans[i],hues[i])+desc+'</div>').join('');
const choices=(opt,cn)=>opt.map((v,i)=>'<option value="'+v+'">'+cn[i]+'</option>').join('');
$('climate').innerHTML=choices(climates,climatesCN);$('policy').innerHTML=choices(policies,rulesCN);
const models=await fetch('/results/six/actors.json').then(r=>r.json());
const modelKeys=['pair','mappo','ippo','a2c','init','native'],modelNames=['双人回报','MAPPO','IPPO','A2C','未训练','原生规则'];
const ruleKeys=['learn','solo','open','kin','reciprocal','rider'];
const ruleNames=['由网络决策',...clans];
const isSix=()=>w instanceof SixWorld;
const reefModels=await fetch('/results/reef/actors.json').then(r=>r.json());
const hKeys=['hge','mappo','ippo','ptr','hgeSelf','mappoSelf'];
const hNames=['HGE-MARL · Ours','MAPPO','IPPO','共享打分简版','HGE 个人回报','MAPPO 个人回报'];
const hColors=[hues[5],hues[1],hues[0],hues[2],'#c2baf8','#8da3b4'];
const isReef=()=>w instanceof ReefWorld;
$('hModel').innerHTML=choices(hKeys,hNames);
const modelTitle=()=>isReef()?hNames[hKeys.indexOf(w.cfg.alg)]:modelNames[modelKeys.indexOf(w.cfg.alg)];
$('policy').innerHTML=choices(['reef','six',...policies],['六族 · 多人选目标','六族 · 单目标',...rulesCN]);
$('model').innerHTML=choices(modelKeys,modelNames);
$('train').innerHTML=choices([103,211,307,419],[103,211,307,419]);
$('rule').innerHTML=choices(ruleKeys,ruleNames);
function setupFields(){
  const multi=$('policy').value==='reef',six=multi||$('policy').value==='six',native=!multi&&$('model').value==='native';
  for(const k of ['hModel','players'])$(k).parentElement.hidden=!multi;
  for(const k of ['model','rule'])$(k).parentElement.hidden=multi;
  $('sixControls').hidden=!six;
  $('train').disabled=native;
  $('rule').options[0].disabled=native;
  if(native&&$('rule').value==='learn')$('rule').value='kin';
  $('launch').textContent=six?'投放 5,080 个生命':'投放 4,300 个生命';
}
$('policy').onchange=setupFields;$('model').onchange=setupFields;
const tribeLabels=()=>isSix()?[...clans,w.cfg.control==='learn'?'学习族':'第六族']:clans.map((v,i)=>w.cfg.policy==='mixed'?v:'族群 '+(i+1));
const dots=(arr,cols)=>arr.map((s,i)=>tag(s,cols[i])).join('');
let w,history=[],stats,groups,selected=null,tab='o',pause=false,series=0,env='clear',report=null;
let lastStep=0,lastFrame=0,chartX=null;
const atlas=new Atlas($('atlas'),a=>{selected=a;atlas.chosen=a?.id||-1;panel()},(a,x,y)=>{
  const el=$('hover');el.hidden=!a;
  if(a){
    el.textContent=names[a.sp]+' #'+a.id+(a.clan>=0?' · '+tribeLabels()[a.clan]:'')+' · 能量 '+dec(a.e);
    el.style.left=Math.max(4,Math.min(x+12,$('water').clientWidth-218))+'px';
    el.style.top=Math.max(5,y-44)+'px';
  }
});
function titled(v,k){return '<div><span>'+k+'</span><b>'+v+'</b></div>'}
function key(){
  $('mapKey').innerHTML=atlas.layer===0?names.map((s,i)=>'<span><img alt="" src="'+fish(i).toDataURL()+'">'+s+'</span>').join(''):atlas.layer===1?dots(tribeLabels(),hues):dots(['寄生','待定 / 其他','互利'],bond);
}
function mark(attr,value){
  for(const el of all('[data-'+attr+']')){const yes=el.dataset[attr]===String(value);el.classList.toggle('sel',yes);el.setAttribute('aria-pressed',yes)}
}
function alignControls(){
  const running=!pause&&tab==='o'&&!$('setup').open;
  $('play').innerHTML=icon(pause?'play':'pause');$('status').classList.toggle('idle',!running);
  $('status').textContent=tab==='o'?(running?'模拟中':'已暂停'):'模拟已暂停';
}
function toTab(v){
  tab=v;mark('tab',v);for(const el of all('.tab'))el.hidden=el.id!==tab;
  if(v==='x')experiment();if(v==='r')renderRL();if(v==='h')renderH();
  if(v==='o')drawChart();
  alignControls();window.scrollTo(0,0);
}
for(const el of all('[data-tab]'))el.onclick=()=>toTab(el.dataset.tab);
$('toX').onclick=()=>{env=w.cfg.climate;rlEnv=w.cfg.climate;if(isReef()){hMode='open';hCap=String(w.cfg.players);hEnv=env}toTab(isReef()?'h':isSix()?'r':'x')};
$('plus').onclick=()=>atlas.zoomBy(1.45);$('minus').onclick=()=>atlas.zoomBy(1/1.45);$('fit').onclick=()=>atlas.reset();
function layer(v){
  atlas.layer=v;if(v!==1)atlas.clan=-1;
  mark('layer',v);key();panel()
}
for(const el of all('[data-layer]'))el.onclick=()=>layer(+el.dataset.layer);
for(const el of all('[data-series]'))el.onclick=()=>{series=+el.dataset.series;mark('series',series);drawChart()};
for(const el of all('[data-speed]'))el.onclick=()=>{atlas.speed=+el.dataset.speed;mark('speed',atlas.speed);pause=false;alignControls()};
$('play').onclick=()=>{pause=!pause;alignControls()};
$('step').onclick=()=>{pause=true;advance(performance.now());alignControls()};
$('reset').onclick=()=>start(w.cfg,0,true);
$('drought').onclick=()=>{w.drought();pause=false;alignControls();$('drought').disabled=true};
document.onkeydown=e=>{if(tab==='o'&&!$('setup').open&&e.code==='Space'&&!e.repeat&&!e.defaultPrevented){e.preventDefault();$('play').click()}};
$('new').onclick=()=>{
  for(const k of ['climate','seed','policy','mutation','vertical'])$(k).value=w.cfg[k];
  for(const k of ['learning','response'])$(k).checked=w.cfg[k];
  if(isSix())$('policy').value=isReef()?'reef':'six';
  $('hModel').value=isReef()?w.cfg.alg:'hge';$('players').value=w.cfg.players||8;
  $('model').value=isReef()?'pair':w.cfg.alg||'pair';$('rule').value=w.cfg.control||'learn';$('train').value=w.cfg.train||103;
  setupFields();$('setup').showModal();alignControls()
};
$('cancel').onclick=()=>$('setup').close();
$('setup').onclose=alignControls;
$('settings').onsubmit=e=>{
  e.preventDefault();$('setup').close();toTab('o');
  start({...($('policy').value==='reef'?{protocol:'reef',alg:$('hModel').value,train:+$('train').value,players:+$('players').value}:$('policy').value==='six'?{alg:$('model').value,train:+$('train').value,control:$('rule').value}:{}),seed:+$('seed').value,climate:$('climate').value,policy:$('policy').value,mutation:+$('mutation').value,
    vertical:+$('vertical').value,learning:$('learning').checked,response:$('response').checked},0,false)
};
function observe(){
  stats=w.metrics();groups=w.groups();
  const m=stats;history.push({t:w.t,sp:[m.a,m.b,m.pred,m.scav,m.sym],cl:groups.map(t=>t.alive),
    kills:m.kills,alert:groups.reduce((s,g)=>s+g.alert,0),aid:groups.reduce((s,g)=>s+g.aid,0),born:m.birth,scarce:m.scarce,
    mutual:m.mutual,drain:m.drain,speed:m.hostSpeed,armor:m.hostArmor,share:m.share});
  if(history.length>5400)history.shift();
}
function start(cfg,skip=0,wait=false){
  w=cfg.protocol==='reef'?new ReefWorld(cfg,reefModels[cfg.alg+'-'+cfg.train]):cfg.alg?new SixWorld(cfg,models[cfg.alg+'-'+cfg.train]):new World(cfg);atlas.load(w);
  atlas.layer=series=isSix()?1:0;mark('layer',atlas.layer);mark('series',series);
  $('activeBrain').hidden=!isSix();
  $('activeBrain').innerHTML=isSix()?tag(modelTitle()+(w.brain?' · '+w.cfg.train:''),hues[5])+'<span>'+(isReef()?'最多 '+w.cfg.players+' 人':ruleNames[ruleKeys.indexOf(w.cfg.control)])+'</span>':'';
  $('toX').innerHTML=(isReef()?'查看 Ours 多人对照':isSix()?'查看单目标对照':'查看 32 组种子对照')+icon('arrow');
  selected=null;pause=wait;history=[];observe();
  for(let i=0;i<skip;i++){w.step();observe()}
  lastStep=performance.now();atlas.speed=1;mark('speed',1);
  $('over').textContent=climatesCN[climates.indexOf(w.cfg.climate)]+' 海域　/　SEED '+w.cfg.seed;
  $('title').textContent=isReef()?'多人共栖':isSix()?'六族共栖':rulesCN[policies.indexOf(w.cfg.policy)];alignControls();key();display();atlas.draw(lastStep);
}
function advance(t){
  atlas.before();w.step();atlas.after(t);observe();lastStep=t;
  if(w.limited||!w.a.length){pause=true;alignControls()}
  display();
}
function panel(){
  const mixed=w.cfg.policy==='mixed',labels=tribeLabels();
  $('group').hidden=!!selected;$('inspect').hidden=!selected;
  if(selected){
    const a=selected,z=a.s,dead=a.e<=0;
    const line=(l,r)=>'<div class="line"><span>'+l+'</span><strong>'+r+'</strong></div>';
    $('inspect').innerHTML='<div class="heading"><h2>'+tag(names[a.sp]+' #'+a.id,species[a.sp])+'</h2><button id="close" aria-label="返回族群">'+icon('close')+'</button></div>'+
      line('谱系 #'+a.family,'第 '+a.gen+' 代 · 后代 '+a.children)+line('年龄 · 能量',a.age+' 步　'+(dead?'已死亡':dec(a.e)))+
      line('速度 · 护甲',a.speed.toFixed(2)+'　'+a.armor.toFixed(2))+
      (a.clan>=0?line(labels[a.clan],'帮助 '+a.helped+' 次 · 受助 '+a.received+' 次')+(a.clan===5&&w.brain?line('控制模型',modelTitle()+' · '+w.cfg.train):line('共栖决策更新',a.n.reduce((s,v)=>s+v,0)+' 次')):'')+
      '<p>'+(dead?'个体的生命已结束。关闭面板后可继续追踪其他居民。':z?'共栖体 #'+z.id+' · '+['寄生','待定 / 其他','互利'][relation(z)+1]+'<br>相处 '+z.age+' 步 · '+(z.age?'宿主净得 '+z.net.toFixed(3):'尚未结算')+'<br>投入比例 '+Math.round(z.g*100)+'% · 响应 '+z.rho.toFixed(2):story[a.sp])+'</p>';
    $('close').onclick=()=>{selected=null;atlas.chosen=-1;panel()};return;
  }
  const max=Math.max(520,...groups.map(t=>t.alive));
  const focus=document.activeElement?.dataset?.clan;
  const body=groups.map((g,i)=>'<button data-clan="'+i+'" class="row '+(i===atlas.clan?'focus':'')+'" style="--color:'+hues[i]+'">'+tag(labels[i],hues[i])+
    '<span class="qty"><i class="barbox"><b style="width:'+100*g.alive/max+'%"></b></i><strong>'+g.alive+'</strong></span><span class="num">'+dec(g.rmst)+'</span></button>').join('');
  $('table').innerHTML='<div class="row head"><span>族群</span><span>当前数量</span><span>存活步数</span></div>'+body;
  if(focus!==undefined)$('table').querySelector('[data-clan="'+focus+'"]')?.focus({preventScroll:true});
  const i=atlas.clan,g=groups[i];
  $('groupnote').textContent=g?(i===5?(w.cfg.control==='learn'?'网络自主求助与施助。':'互助规则为'+ruleNames[ruleKeys.indexOf(w.cfg.control)]+'。'):mixed?behavior[i]:rulesCN[policies.indexOf(w.cfg.policy)]+'。')+'分食 '+num(g.aid)+' 次，预警 '+num(g.alert)+' 次。'+(g.extinct?'第 '+g.extinct+' 步灭绝。':''):
     '存活步数取首批个体前 240 步内的平均值。'+(w.t<HORIZON?'当前已观察 '+w.t+' 步。':'当前数量包含后代。');
}
$('table').onpointerdown=e=>{
  const b=e.target.closest('button');if(!b)return;
  const v=+b.dataset.clan;atlas.clan=atlas.clan===v?-1:v;layer(1);series=1;mark('series',1);drawChart();
};
$('table').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('table').onpointerdown(e)}};
function display(){
  const m=stats;
  $('meters').innerHTML=titled(num(m.tick),'演化步数')+titled(num(m.pop),'生命总数')+titled(m.generation,'最深代数')+titled(num(m.families),'游动谱系');
  const phase=Math.floor((w.t%PERIOD)/90);
  $('season').innerHTML='<i></i>'+(m.scarce?'干旱中':['丰藻期','退潮期','浮游期','回暖期'][phase])+'<em>第 '+num(1+Math.floor(w.t/PERIOD))+' 年</em>';
  $('season').classList.toggle('dry',!!m.scarce);
  $('drought').disabled=m.shock>0;$('drought').innerHTML=icon('sun')+(m.shock?m.shock+' 步':'干旱');
  const counts=[m.mutual,m.drain,m.neutral],cols=[bond[2],bond[0],bond[1]];
  $('sym').textContent=num(m.sym)+' 对';$('rel').innerHTML='<div class="ratio">'+counts.map((v,i)=>v?'<div style="--color:'+cols[i]+';flex:'+v+'"></div>':'').join('')+
    '</div><div class="relrow">'+counts.map((v,i)=>'<div>'+tag(['互利','寄生','其他'][i],cols[i])+'<b>'+num(v)+'</b></div>').join('')+'</div>';
  const now=history.at(-1),then=history[Math.max(0,history.length-61)];
  $('counts').innerHTML=['alert','aid','kills','born'].map((k,i)=>'<section><div class="badge" style="--color:'+['#ffcd79','#80e8c9','#ff9082','#83c6fc'][i]+'">'+icon(['eye','aid','pulse','growth'][i])+'</div><div><span class="muted">'+['协同预警','分享食物','成功捕食','游动新生'][i]+'</span><strong>'+num(now[k]-then[k])+'</strong></div></section>').join('');
  $('ledgerTime').textContent='近 '+(w.t-then.t)+' 步';
  panel();drawChart();
}
function drawChart(){
  if(tab!=='o')return;
  const [c,b,h]=adapt($('trend'));if(!b)return;
  const list=history.slice(-361),k=series?'cl':'sp',colors=series?hues:species,which=series?tribeLabels():labels;
  const peak=Math.ceil(Math.max(100,...list.map(v=>Math.max(...v[k])))/200)*200;
  const v=list.at(-1),n=list.length-1,x=i=>35+(b-53)*i/Math.max(1,n),y=q=>10+(h-30)*(1-q/peak);
  c.clearRect(0,0,b,h);c.textAlign='left';c.font='10px -apple-system, sans-serif';c.fillStyle='#8ba6b0';
  for(let i=0;i<=2;i++){
    const t=i*peak/2;c.strokeStyle='#293d46';c.beginPath();c.moveTo(35,y(t));c.lineTo(b-14,y(t));c.stroke();
    c.fillText(t,0,y(t)+4)
  }
  c.textAlign='center';
  for(let i=0;i<=Math.min(4,n);i++){const j=Math.round(i*n/Math.min(4,n||1));c.fillText(list[j].t,x(j),h-3)}
  for(let j=1;j<=n;j++)if(list[j].scarce){c.fillStyle='#ffb64518';c.fillRect(x(j-1),10,x(j)-x(j-1),h-30)}
  for(let i=0;i<which.length;i++){
    c.strokeStyle=colors[i];c.lineWidth=1.65;c.lineJoin='round';c.beginPath();
    list.forEach((v,j)=>{if(j===0)c.moveTo(x(j),y(v[k][i]));else c.lineTo(x(j),y(v[k][i]))});
    c.stroke();c.fillStyle=colors[i];c.beginPath();c.arc(x(n),y(v[k][i]),2.6,0,7);c.fill()
  }
  if(chartX!==null){
    const j=Math.max(0,Math.min(n,Math.round(n*(chartX-35)/(b-53))));
    c.strokeStyle='#9bb8c2';c.lineWidth=1;c.beginPath();c.moveTo(x(j),8);c.lineTo(x(j),h-20);c.stroke();
    $('tip').hidden=false;$('tip').style.left=Math.max(0,Math.min(x(j)+10,b-155))+'px';$('tip').style.top='-20px';
    $('tip').innerHTML='第 '+list[j].t+' 步'+which.map((k2,i)=>'<br>'+k2+'　'+list[j][k][i]).join('')
  }else $('tip').hidden=true;
  $('legend').innerHTML=which.map((name,i)=>'<span><i style="--color:'+colors[i]+'"></i>'+name+' <b>'+num(v[k][i])+'</b></span>').join('');
  $('window').textContent='近 '+n+' 步';
}
$('trend').onpointermove=e=>{chartX=e.offsetX;drawChart()};
$('trend').onpointerleave=()=>{chartX=null;drawChart()};
$('save').onclick=()=>{
  const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify({cfg:w.cfg,tick:w.t,events:w.events,
    history,metrics:stats,groups,clans:tribeLabels(),candidates:w.hist,sameClan:w.coalitions,actions:w.actions,labels,historyLimit:5400})],{type:'application/json'}));
  a.href=u;a.download='tidelife-'+w.cfg.seed+'-'+w.t+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),3000)
};
$('env').innerHTML=climatesCN.map((n,i)=>'<button data-env="'+climates[i]+'">'+n+'</button>').join('');
for(const el of all('[data-env]'))el.onclick=()=>{env=el.dataset.env;experiment()};
const channel=['预警有效，藻类按季节正常再生。','预警者仍消耗能量，信号无法降低被捕风险。','预警有效，每年有 120 步的资源再生率降到 28%。','预警失效，每年有 120 步的资源再生率降到 28%。'];
function rail(v,col,max){return '<div class="rail" style="--color:'+col+'"><b style="width:'+v*100/max+'%"></b></div>'}
function timeline(mixed,ids){
  const mobile=innerWidth<680,b=mobile?370:1100,h=mobile?204:196,left=42,right=b-22,
    ceiling=Math.ceil(Math.max(...Object.values(mixed).flatMap(v=>v.tide))/200)*200,
    x=i=>left+(right-left)*i/10,y=v=>12+(h-42)*(1-v/ceiling);
  let svg='<svg width="100%" viewBox="0 0 '+b+' '+h+'" role="img" aria-label="十年混居平均数量曲线">';
  for(let i=0;i<=4;i++){
    const v=i*ceiling/4;
    svg+='<path stroke="#29404a" d="M'+left+' '+y(v)+'H'+right+'"/><text x="0" y="'+(y(v)+4)+'">'+v+'</text>';
  }
  for(let i=0;i<=10;i++)if(!mobile||i%2===0)svg+='<text x="'+x(i)+'" y="'+(h-7)+'" text-anchor="middle">'+i+' 年</text>';
  ids.forEach((id,j)=>{
    const d=mixed[id].tide;
    svg+='<polyline fill="none" stroke="'+hues[j]+'" stroke-width="2.2" stroke-linejoin="round" points="'+d.map((a,k)=>[x(k),y(a)].join(',')).join(' ')+'"/>';
    d.forEach((v,i)=>svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="3" fill="'+hues[j]+'"><title>'+clans[j]+' · 第 '+i+' 年 · '+dec(v)+' 只</title></circle>');
  });
  return '<article class="panel timeline"><div class="heading"><h2>十年混居 · 每年末的族群数量</h2><div>'+dots(clans,hues)+'</div></div>'+svg+'</svg><p class="note">每条线取 32 个世界的平均值。族群续存时间按首次归零统计，观察结束仍存活的群体计 3,600 步。各族平均续存 '+ids.map((p,i)=>clans[i]+' '+Math.round(mixed[p].lifespan)+' 步').join('，')+'。</p></article>';
}
function changeRule(){
  const set=report.focal?.data?.[env];if(!set)return '';
  const body=['kin','rider','open'].map((id,i)=>{
    const z=set[id],v=z.alive;
    return '<div><span>'+tag(['只帮同族','改为只收不助','改为普惠'][i],[hues[2],hues[4],hues[1]][i])+'</span>'+
      '<b>'+num(Math.round(v.avg))+' 只</b><span>首批平均存活 '+dec(z.rmst.avg)+' 步</span>'+
      '<span>'+(i?'原策略数量差 '+sign(v.diff)+' 只，区间 ['+dec(v.lo)+', '+dec(v.hi)+']':'原策略 · 第 10 年末平均数量')+'</span></div>'
  }).join('');
  return '<article class="panel posthoc"><h2>追加实验 · 只改变一个族群</h2><p class="note">固定其余四族的行为规则，改写原本只帮同族的 520 只及其后代。清水和浑水各追加 64 个世界，沿用相同的 32 组种子。</p><div class="postgrid">'+body+'</div><p class="note">'+(env==='clear'?'改成普惠后，首批个体平均多活约 9 步，十年后族群却更小。原策略的期末数量在 32 组中均高于两种替代策略。':'预警失效后，两个期末数量差的 95% 配对区间都跨过零，当前数据不足以确定哪种更好。')+'本组为观察到混居结果后追加的探索性对照。</p></article>';
}
function experiment(){
  mark('env',env);if(!report)return;
  const {pure,mixed}=report.data[env],delta=pure.open.delta;
  const ids=['solo','open','kin','reciprocal','rider'],pk=['solo','open','kin','reciprocal','watch','food'];
  const peak=Math.max(...ids.map(n=>mixed[n].alive)),winner=ids.findIndex(n=>mixed[n].alive===peak);
  const pureRows=pk.map((n,i)=>{
    const z=pure[n],col=i<4?hues[i]:['#86cde2','#cecbab'][i-4],d=z.delta;
    return '<tr><td>'+tag([...clans.slice(0,4),'仅预警','仅分食'][i],col)+'</td><td>'+rail(z.rmst,col,240)+'</td><td>'+dec(z.rmst)+'</td><td>'+(i?sign(d.avg)+' <small>['+dec(d.lo)+', '+dec(d.hi)+']</small>':'基准')+'</td></tr>';
  }).join('');
  const mixRows=ids.map((n,i)=>{
    const z=mixed[n];return '<tr><td>'+tag(clans[i],hues[i])+'</td><td>'+rail(z.alive,hues[i],peak)+'</td><td>'+dec(z.alive)+'</td><td>'+dec(z.rmst)+'</td><td>'+z.extinctions+'/32</td></tr>'
  }).join('');
  $('results').innerHTML='<div class="finding"><b>'+sign(delta.avg)+' 步</b><p>全体普惠相比全体独行，首批个体的平均存活时间变化。'+channel[climates.indexOf(env)]+'<br><span>同一水域混居 3,600 步后，'+clans[winner]+'策略的族群平均数量最多。首批活得久与后代留下得多是两个不同指标。</span></p></div>'+
    '<div class="resultsGrid"><article class="panel"><h2>相同开局 · 全体采用一种规则</h2><p class="note">每个世界有 2,600 只食藻者。对最初投放的每一只，从投放时开始计时，最多计 240 步。横条的满刻度为 240 步。</p>'+
    '<table><thead><tr><th>策略</th><th></th><th>存活步数</th><th>与独行差值 [95% 区间]</th></tr></thead><tbody>'+pureRows+'</tbody></table>'+
    '<p class="note">普惠同时分食和预警。仅预警、仅分食分别保留一种行为。同族组保留五个身份标签。单策略世界各运行 1,440 步。</p></article>'+
    '<article class="panel"><h2>五族混居 · 谁留下的后代更多？</h2><p class="note">同一片海中每族 520 只，比较第 3,600 步存量、首批 240 步内平均存活和灭绝次数。横条按本水域最大均值缩放。</p>'+
    '<table><thead><tr><th>族群</th><th></th><th>存量</th><th>存活步数</th><th>灭绝</th></tr></thead><tbody>'+mixRows+'</tbody></table>'+
    '<p class="note">同族只援助同族，但能接受外族帮助。互惠只对同一个体记账。灭绝后不会重投，均值包含已灭绝世界中的零。</p></article></div>'+
    timeline(mixed,ids)+changeRule()+'<p class="note">主实验覆盖 '+num(report.worlds)+' 个世界，数据来自预先运行的模拟，不受当前观测页干预影响。同种子共享初始个体和地形。以种子为单位做 4,000 次配对自助重采样，展示 95% 百分位区间。预警效力由场景设定，长期种群结构来自模拟。</p>';
}
fetch('/results/summary.json').then(r=>r.json()).then(data=>{report=data;experiment()}).catch(()=>{$('results').textContent='尚无汇总。请先运行批量实验。'});
const bench=await fetch('/results/six/summary.json').then(r=>r.json());
let rlEnv='all';
$('rlEnv').innerHTML=['全部水域',...climatesCN].map((s,i)=>'<button data-rl="'+['all',...climates][i]+'">'+s+'</button>').join('');
for(const el of all('[data-rl]'))el.onclick=()=>{rlEnv=el.dataset.rl;renderRL()};
$('try').onclick=()=>{
  $('new').click();$('policy').value='six';
  if(rlEnv!=='all')$('climate').value=rlEnv;
  setupFields()
};
const learnerColors=[hues[5],hues[1],hues[0],hues[2],'#8da3b4'];
const learnerIDs=['pair','mappo','ippo','a2c','init'];
const learnerList=learnerIDs,learnerPalette=learnerColors,modelList=modelNames;
function rlPlot(g,learnerIDs=learnerList,learnerColors=learnerPalette,modelNames=modelList,early=false){
  const small=innerWidth<680,width=small?350:1060,height=small?186:170;
  const x=j=>42+j*(width-64)/10,mx=Math.ceil(Math.max(...learnerIDs.map(id=>Math.max(...g[id].curve)))/200)*200;
  const y=n=>height-24-(height-36)*n/mx;
  let svg='<svg role="img" aria-label="各算法第六族数量变化" viewBox="0 0 '+width+' '+height+'" width="100%">';
  for(let i=0;i<=4;i++){
    const v=i*mx/4;
    svg+='<path stroke="#2c4249" d="M42 '+y(v)+' H'+(width-20)+'"/><text x="0" y="'+(y(v)+4)+'">'+v+'</text>';
  }
  for(let j=0;j<=10;j++)if(!small||j%2===0)svg+='<text x="'+x(j)+'" y="'+(height-4)+'" text-anchor="middle">'+(early?j*24+' 步':j+' 年')+'</text>';
  learnerIDs.forEach((id,i)=>{
    const series=g[id].curve;
    svg+='<polyline fill="none" stroke-width="'+(i?1.8:2.8)+'" stroke="'+learnerColors[i]+'" stroke-linejoin="round" points="'+series.map((v,j)=>x(j)+','+y(v)).join(' ')+'"/>';
    series.forEach((v,j)=>svg+='<circle fill="'+learnerColors[i]+'" cx="'+x(j)+'" cy="'+y(v)+'" r="3"><title>'+modelNames[i]+' · 第 '+(early?j*24+' 步':j+' 年')+' · '+dec(v)+' 只</title></circle>')
  });
  return '<article class="panel timeline"><div class="heading"><h2>'+(early?'第六族数量 · 前 240 步':'第六族的十年')+'</h2><div>'+dots(modelNames.slice(0,5),learnerColors)+'</div></div>'+svg+'</svg></article>'
}
const pct=x=>x==null?'—':x===0?'0%':x<.0005?'&lt;0.1%':(100*x).toFixed(1)+'%';
function renderRL(){
  mark('rl',rlEnv);
  const g=bench.data[rlEnv],a=g.pair,d=g.mappo.diff.alive,lo=d.lo,hi=d.hi;
  const fmtDiff=x=>sign(x.delta)+' ['+dec(x.lo)+', '+dec(x.hi)+']';
  const rows=learnerIDs.map((key,i)=>{
    const v=g[key];
    return '<tr><td>'+tag(modelNames[i],learnerColors[i])+'</td><td>'+rail(v.alive,learnerColors[i],Math.max(1,...learnerIDs.map(n=>g[n].alive)))+'</td><td>'+dec(v.alive)+'</td><td>'+dec(v.rmst)+'</td><td>'+dec(v.families10)+'</td><td>'+v.loss+'/'+v.n+'</td></tr>'
  }).join('');
  const help=learnerIDs.map((key,i)=>{
    const v=g[key];
    return '<tr><td>'+tag(modelNames[i],learnerColors[i])+'</td><td>'+pct(v.seekRate)+'</td><td>'+pct(v.kinRate)+'</td><td>'+pct(v.outRate)+'</td><td>'+num(Math.round(v.alert))+'</td></tr>'
  }).join('');
  const swaps=ruleKeys.slice(1).map((k,i)=>{
    const v=g['swap.'+k],v0=g['native.'+k];
    return '<tr><td>'+tag(clans[i],hues[i])+'</td><td>'+dec(v0.alive)+'</td><td>'+dec(v.alive)+'</td><td>'+dec(v.rmst)+'</td></tr>'
  }).join('');
  const probes=['noGive','noTag','noHistory'].map((k,i)=>{
    const v=g[k];return '<tr><td>'+['禁止施助','同族标记置零','清空对象记录'][i]+'</td><td>'+dec(v.alive)+'</td><td>'+pct(v.kinRate)+'</td><td>'+pct(v.outRate)+'</td></tr>'
  }).join('');
  $('rlResult').innerHTML='<div class="finding"><b>'+sign(d.delta)+' 只</b><p>双人回报相对 MAPPO 的十年末数量差，95% 配对区间 ['+dec(lo)+', '+dec(hi)+']。'+(lo<=0&&hi>=0?'区间跨零，尚难确定长期优势。':lo>0?'本水域中双人回报留下更多个体。':'本水域中 MAPPO 留下更多个体。')+'<br><span>首批存活差为 '+fmtDiff(g.mappo.diff.rmst)+' 步。双人回报在同族求助时，把该对象的后续收益也纳入训练。</span></p></div>'+
    '<div class="resultsGrid"><article class="panel"><h2>相同行动网络 · 不同训练方法</h2><table><thead><tr><th>模型</th><th></th><th>年末数量</th><th>存活步数</th><th>谱系</th><th>灭绝</th></tr></thead><tbody>'+rows+'</tbody></table><p class="note">存活步数只统计首批 520 只，最多 240 步。数量和创始谱系取第 10 年末。未训练网络使用对应种子的初始权重。</p></article>'+
    '<article class="panel"><h2>有机会时，它会帮忙吗？</h2><table><thead><tr><th>模型</th><th>求助率</th><th>帮同族</th><th>帮外族</th><th>预警次数</th></tr></thead><tbody>'+help+'</tbody></table><p class="note">比例按实际决策机会合并，求助不代表一定获助。预警次数是每局累计均值。高频帮助某个族群，不足以说明学会了根据过往回报调整行为。</p></article></div>'+
    rlPlot(g)+'<div class="resultsGrid subgrid"><article class="panel"><h2>保留移动和共栖网络，只改互助规则</h2><table><thead><tr><th>固定规则</th><th>原生数量</th><th>替换后数量</th><th>替换后存活</th></tr></thead><tbody>'+swaps+'</tbody></table><p class="note">原生组沿用旧引擎的移动和共栖机制。替换组保留双人回报模型的这两项能力，只替换求助和施助。完整模型为 '+dec(a.alive)+' 只，首批存活 '+dec(a.rmst)+' 步。</p></article>'+
    '<article class="panel"><h2>只干预双人回报模型的施助决策</h2><table><thead><tr><th>干预</th><th>年末数量</th><th>帮同族</th><th>帮外族</th></tr></thead><tbody><tr><td>原模型</td><td>'+dec(a.alive)+'</td><td>'+pct(a.kinRate)+'</td><td>'+pct(a.outRate)+'</td></tr>'+probes+'</tbody></table><p class="note">另跑 384 个世界。在施助时分别强制拒绝、将所有请求视作外族，或将与该对象上次互助的方向置零。保留个人的累计互助次数。</p></article></div>'+
    '<p class="note">4 个训练种子 × 8 个留出种子 × 4 种水域。最终权重冻结，取最高分动作。每个方法每个种子训练 34,560 个环境步。区间来自训练种子与留出种子的交叉重采样。原生规则没有训练种子。五族实验独立保留。</p>';
}

const [hStudy,hTeam,hCheck,hTrace]=await Promise.all([
  fetch('/results/reef/summary.json').then(r=>r.json()),
  fetch('/results/shoal/summary.json').then(r=>r.json()),
  fetch('/results/shoal-check/summary.json').then(r=>r.json()),
  fetch('/results/shoal-check/trace.json').then(r=>r.json())
]);
let hMode='team',hCap='8',hEnv='all',hPick='normal';
$('hWaters').innerHTML=['全部水域',...climatesCN].map((s,i)=>'<button data-water="'+['all',...climates][i]+'">'+s+'</button>').join('');
$('replayArm').innerHTML=choices(hKeys.slice(0,4),hNames.slice(0,4));
for(const el of all('[data-hmode]'))el.onclick=()=>{hMode=el.dataset.hmode;renderH()};
for(const el of all('[data-cap]'))el.onclick=()=>{hCap=el.dataset.cap;renderH()};
for(const el of all('[data-pick]'))el.onclick=()=>{hPick=el.dataset.pick;renderH()};
for(const el of all('[data-water]'))el.onclick=()=>{hEnv=el.dataset.water;renderH()};
$('hTry').onclick=()=>{
  $('new').click();$('policy').value='reef';$('players').value=hCap;
  if(hEnv!=='all')$('climate').value=hEnv;
  setupFields();
};
const fmtH=x=>x.toFixed(2),rangeH=d=>'['+fmtH(d.lo)+', '+fmtH(d.hi)+']';
const signedH=x=>(x>0?'+':'')+fmtH(x);
const hTag=i=>tag(i===0?'Ours · HGE':hNames[i],hColors[i]);
function hCard(title,head,rows,foot){
  return '<article class="panel"><h2>'+title+'</h2><table><thead><tr>'+head.map(t=>'<th>'+t+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+
    '</tbody></table><p class="note">'+foot+'</p></article>';
}
const hGrid=(...cards)=>'<div class="resultsGrid">'+cards.join('')+'</div>';
const hNote=(d,text,caption,unit)=>'<div class="finding'+(d.delta<0?' lower':'')+'"><b>'+signedH(d.delta)+' '+unit+
    '</b><p>'+text+'，95% 配对区间 '+rangeH(d)+'。<br><span>'+caption+'</span></p></div>';
function renderH(){
  mark('hmode',hMode);mark('pick',hPick);mark('cap',hCap);mark('water',hEnv);
  const fixed=hMode==='team';
  $('hPick').hidden=$('replay').hidden=!fixed;
  $('hWaters').hidden=$('hTry').hidden=fixed;
  for(const t of all('[data-cap]'))t.textContent=(fixed?'':'最多 ')+t.dataset.cap+' 人';
  if(fixed)renderTeam();else renderOpen();
}
function renderTeam(){
  const v=hCheck.data[hCap],b=hTeam.data[hCap],sample=hPick==='sample',ext=sample?'sample':'',keys=hKeys.slice(0,4);
  const d=sample?v.mapposample.headToHead:v.mappo.diff,ptr=sample?v.ptrsample.headToHead:v.ptr.diff;
  $('hTitle').textContent='同伴都去帮同一条鱼，会发生什么？';
  $('hSub').textContent='每轮随机一半位置有食物。所有存活成员同时决策，能量充足时可以把一份食物送给任一同伴，或留给自己。全队共享存活奖励，最多 24 轮。';
  const explain='相对共享打分简版，Ours 的差值为 '+signedH(ptr.delta)+' 步，区间 '+rangeH(ptr)+'。';
  $('hResult').innerHTML=hNote(d,hCap+' 人队 · '+(sample?'按概率采样':'取最高分')+'时，Ours 相对 MAPPO 的人均存活差',explain,'步')+
    hGrid(hCard('独立复核 · 存活表现',['方法','','存活步数','末轮存活率','全员存活率'],keys.map((id,i)=>{
      const m=v[id+ext];return [hTag(i),rail(m.steps,hColors[i],24),fmtH(m.steps),pct(m.alive),pct(m.allAlive)]
    }),'每个方法 4 个新训练种子 × 1,024 个新世界。存活步数按全体初始队员计算，末轮存活率按个体计算。'),
    hCard('同一套权重 · 两种行动方式',['方法','最高分','采样','转移次数','重复占比'],keys.map((id,i)=>{
      const m=v[id+ext];return [hTag(i),fmtH(v[id].steps),fmtH(v[id+'sample'].steps),dec(m.transfers),pct(m.duplicate)]
    }),'前两列为人均存活步数。后两列随上方选项变化，显示每队平均转移次数及同一轮同一对象收到的第二份及以后所占比例。'));
  $('hExtra').innerHTML=hGrid(hCard('首批测试 · 按最高分行动',['方法','原队','跨种子混编','随机改派','只收一份'],keys.map((id,i)=>[hTag(i),fmtH(b[id].steps),fmtH(b[id+'Mix'].steps),b[id+'shuffle']?fmtH(b[id+'shuffle'].steps):'—',fmtH(b[id+'refund'].steps)]),
    '混编让四套权重同时上场。随机改派保留当下是否分食的决定，随机指定存活同伴。只收一份会退回同轮给同一对象的其他转移。均报告存活步数。'),
    hCard('首批测试 · 学习与固定规则',['方法','存活步数','末轮存活率','每队转移'],['hgesample','mapposample','pass','random','lowest'].map((k,i)=>[['Ours · 采样','MAPPO · 采样','从不分食','随机分食','优先最低能量'][i],fmtH(b[k].steps),pct(b[k].alive),dec(b[k].transfers)]),
    '首批测试后增加采样和只收一份的诊断。上方独立复核同时检验了最高分和采样，训练及测试种子全部更换。'));
  drawReplay();
}
function drawReplay(){
  const t=+$('teamT').value,r=hTrace[hCap+'-'+$('replayArm').value+'-'+hPick][t-1],n=+hCap;
  const inFlow=r.target.map((_,i)=>r.target.filter(j=>j===i+1).length);
  const shipments=r.target.filter(Boolean).length,extra=inFlow.reduce((a,x)=>a+Math.max(0,x-1),0);
  $('tideNo').textContent='第 '+t+' / 24 轮';$('prevT').disabled=t===1;$('nextT').disabled=t===24;
  $('fishTeam').style.setProperty('--count',n);
  $('fishTeam').innerHTML=r.target.map((to,i)=>{
    const dead=r.after[i]===0,many=inFlow[i]>1;
    return '<div class="'+(dead?'lost ':'')+(many?'many':'')+'"><b><img alt="" src="'+fish(i%2).toDataURL()+'"> #'+(i+1)+'</b>'+
      '<span>'+(to?'送给 #'+to:r.before[i]?'未送出':'已退出')+'</span><strong>收到 '+inFlow[i]+' 份</strong>'+
      rail(r.after[i],dead?'#ff9082':many?'#ffcd79':'#6be5c4',2.4)+'<small>'+(dead?'未存活':'能量 '+fmtH(r.after[i]))+'</small></div>'
  }).join('');
  $('teamEvent').textContent='本轮转移 '+shipments+' 份，覆盖 '+(shipments-extra)+' 个对象，重复 '+extra+' 份。结算后还剩 '+r.after.filter(Boolean).length+' 个成员。拖动进度条逐轮查看，切换方法可对照相同的食物分布。';
}
$('teamT').oninput=$('replayArm').onchange=drawReplay;
$('prevT').onclick=()=>{$('teamT').stepDown();drawReplay()};
$('nextT').onclick=()=>{$('teamT').stepUp();drawReplay()};
function renderOpen(){
  const g=hStudy.data[hCap][hEnv],a=g.hge,d=g.mappo.diff.alive;
  $('hTitle').textContent='六族共栖时，帮助谁更有利？';
  $('hSub').textContent='每局从 5,080 个生命开始。第六族的 520 只食藻者及后代共用一套策略，每次可拒绝或选择一名求助者。人数上限包括施助者，其他五族按各自的规则行动。';
  $('hResult').innerHTML=hNote(d,'第 240 步，Ours 相对 MAPPO 的族群数量差','Ours 每次平均看到 '+fmtH(a.avgPeers)+' 个有效请求。'+pct(a.multi)+' 的决策有多个对象，'+pct(a.twoKin)+' 有至少两名同族候选。','只')+
    hGrid(hCard('第六族 · 每种方法 '+a.n+' 局',['方法','存量','首批寿命','出生','死亡'],hKeys.map((id,i)=>{
      const v=g[id];return [hTag(i),dec(v.alive),fmtH(v.rmst),dec(v.birth),dec(v.dead)]
    }),'存量包含后代。首批寿命只计创始个体，最多 240 步。前四种方法按自己和候选同族的合计回报训练施助决策，最后两种只用个人回报。'),
    hCard('每局互助次数',['方法','给同族','给外族','收到食物','收到预警'],hKeys.map((id,i)=>{
      const v=g[id];return [hTag(i),dec(v.kin),dec(v.other),dec(v.receive),dec(v.warned)]
    }),'统计整族实际发生的分食和预警。浑水中发出预警仍要消耗能量，接收者无法因此降低被捕风险。'))+
    rlPlot(g,hKeys.slice(0,4),hColors.slice(0,4),hNames.slice(0,4),true);
  $('hExtra').innerHTML=hGrid(hCard('冻结权重 · 只改互助行为',['方法','原策略','禁止施助','禁止求助','混编'],['hge','mappo'].map((id,i)=>[hTag(i),...[id,id+'noGive',id+'noSeek',id+'XP'].map(k=>dec(g[k].alive))]),
    '表中为第 240 步平均存量。混编按创始谱系分配四套不同训练种子的策略。其余干预均对所有训练种子单独评测。'),
    hCard('配对差值 · Ours 减对照',['对照','数量差','95% 区间','寿命差'],['mappo','ippo','ptr','hgenoGive','hgenoSeek'].map((k,i)=>{
      const c=g[k].diff;return [['MAPPO','IPPO','共享打分简版','自身禁止施助','自身禁止求助'][i],signedH(c.alive.delta),rangeH(c.alive),signedH(c.rmst.delta)]
    }),'按训练种子和留出世界交叉重采样。首批寿命差以步计。这里仅报告前 240 步，旧版单目标的十年统计单独展示。'));
}

function loop(t){
  if(tab==='o'&&!$('setup').open&&!document.hidden){
    if(!pause&&t-lastStep>=1000/(3*atlas.speed)-1){
      const delta=1000/(3*atlas.speed),n=Math.max(1,Math.floor((t-lastStep+1)/delta));
      if(n>3)advance(t);
      else for(let i=0;i<n;i++)advance(lastStep+delta);
    }
    if(t-lastFrame>=1000/40){atlas.draw(t);lastFrame=t}
  }
  requestAnimationFrame(loop);
}
start({...options,protocol:'reef',alg:'hge',train:103,players:8,control:'learn'},90);
if(location.hash==='#ours')toTab('h');
if(location.hash==='#six')toTab('r');
window.onresize=()=>{if(tab==='h')renderH();if(tab==='r')renderRL();if(tab==='x')experiment();if(tab==='o'){atlas.draw(performance.now());drawChart()}};
requestAnimationFrame(loop);
