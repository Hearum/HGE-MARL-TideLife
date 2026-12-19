const $=id=>document.getElementById(id);
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const configs={
  smax:{kicker:'SCENARIO 01 / TACTICAL COORDINATION',title:'SMAX <span>3s5z vs 3s6z</span>',description:'观察 8 名友军如何在局部视野下移动、集火并击败 9 名敌军。',result:'VICTORY',resultSub:'8v9 · HGE-MARL',stage:'TACTICAL MAP',interval:340},
  hanabi:{kicker:'SCENARIO 02 / HIDDEN INFORMATION',title:'Hanabi <span>Four-player cooperation</span>',description:'逐回合查看提示、弃牌与出牌决策，以及信念模型对可打性的估计。',result:'22 POINTS',resultSub:'60 turns · cooperative play',stage:'COOPERATIVE TABLE',interval:650},
  sts2:{kicker:'SCENARIO 03 / LONG-HORIZON TEAMWORK',title:'StS2 <span>Four-player · Eight floors</span>',description:'沿八层爬塔轨迹查看队伍状态、关键协作操作、遗物分配与累计得分。',result:'CLEARED',resultSub:'74.73 points · 8 / 8 floors',stage:'EXPEDITION REPLAY',interval:700},
  tidelife:{kicker:'SCENARIO 04 / OPEN ECOLOGY',title:'TideLife <span>潮生 · 人工生态</span>',description:'在完整生态模拟器中观察捕食、共生、互助、繁殖和族群竞争。',result:'LIVE SIM',resultSub:'interactive ecosystem',stage:'ECOSYSTEM OBSERVATORY',interval:1000}
};
const state={game:'smax',index:0,playing:false,speed:1,selectedUnit:0};
const data={};let smaxView=null,resizeObserver=null,lastTick=0;
const colors={red:'#ff6178',yellow:'#f8cf67',green:'#68d89b',white:'#e8edf2',blue:'#68a8ff',teal:'#68e0cf'};
const hanabiColors=[['红','red'],['黄','yellow'],['绿','green'],['白','white'],['蓝','blue']];
const stsEvents=[];

function metric(label,value,unit,detail,tone=''){
  return `<article class="metric ${tone}"><div class="metric-label">${esc(label)}<i>●</i></div><div class="metric-value">${esc(value)}${unit?`<small>${esc(unit)}</small>`:''}</div><div class="metric-detail">${esc(detail)}</div></article>`;
}
function legend(rows){return `<div class="legend-list">${rows.map(([name,color])=>`<div class="legend-row"><i class="legend-swatch" style="--swatch:${color}"></i>${esc(name)}</div>`).join('')}</div>`;}
function inspectorSection(title,body,tag=''){return `<section class="inspector-section"><h3 class="inspector-title">${esc(title)}${tag?`<span>${esc(tag)}</span>`:''}</h3>${body}</section>`;}
function maxIndex(){return state.game==='smax'?data.smax.frames.length-1:state.game==='hanabi'?data.hanabi.turns.length-1:state.game==='sts2'?stsEvents.length-1:0;}
function currentSts(){return stsEvents[state.index];}
function buildStsEvents(){
  data.sts2.floors.forEach((floor,fi)=>{
    stsEvents.push({floor:fi,play:-1});
    floor.key_plays.forEach((_,pi)=>stsEvents.push({floor:fi,play:pi}));
  });
}
function setOutcome(config){$('outcome').innerHTML=`<span>EPISODE RESULT</span><b>${esc(config.result)}</b><small>${esc(config.resultSub)}</small>`;}
function cleanupScene(){if(resizeObserver){resizeObserver.disconnect();resizeObserver=null;}smaxView=null;$('stage').className='stage';$('inspector').onclick=null;}
function mountScene(){
  cleanupScene();const stage=$('stage');
  if(state.game==='smax'){
    stage.innerHTML='<div class="smax-wrap"><canvas id="smaxCanvas" aria-label="SMAX 战场回放，点击单位查看状态"></canvas><div class="map-caption"><span>HEURISTIC ENEMY</span><span>LOCAL OBSERVATION</span></div><div class="map-legend"><span><i></i>ALLY</span><span><i></i>ENEMY</span></div></div>';
    setupSmaxCanvas();
  }else if(state.game==='hanabi')stage.innerHTML='<div class="hanabi-scene" id="hanabiScene"></div>';
  else if(state.game==='sts2')stage.innerHTML='<div class="sts2-scene" id="sts2Scene"></div>';
  else{
    stage.classList.add('tidelife-stage');
    stage.innerHTML='<iframe class="tidelife-frame" id="tidelifeFrame" src="/tidelife/" title="TideLife 完整生态模拟器"></iframe>';
  }
}
function setupSmaxCanvas(){
  const canvas=$('smaxCanvas'),ctx=canvas.getContext('2d');smaxView={canvas,ctx,width:0,height:0,project:null};
  const resize=()=>{const rect=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;smaxView.width=rect.width;smaxView.height=rect.height;canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);drawSmax(data.smax.frames[state.index]);};
  resizeObserver=new ResizeObserver(resize);resizeObserver.observe(canvas);resize();
  canvas.onclick=event=>{
    const frame=data.smax.frames[state.index],rect=canvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;
    let best=-1,distance=28;
    frame.pos.forEach((pos,i)=>{if(!frame.alive[i])return;const p=smaxView.project(pos),d=Math.hypot(x-p.x,y-p.y);if(d<distance){best=i;distance=d;}});
    if(best>=0){state.selectedUnit=best;render();}
  };
}
function makeProject(w,h){
  const size=Math.min(w-76,h-68),ox=(w-size)/2,oy=(h-size)/2+4;
  return pos=>({x:ox+pos[0]/32*size,y:oy+(1-pos[1]/32)*size,size});
}
function polygon(ctx,x,y,r,sides,rotation=0){ctx.beginPath();for(let k=0;k<sides;k++){const a=rotation+Math.PI*2*k/sides;ctx.lineTo(x+Math.cos(a)*r,y+Math.sin(a)*r);}ctx.closePath();}
function drawSmax(frame){
  if(!smaxView||!frame)return;const {ctx,width:w,height:h,canvas}=smaxView;if(!w||!h)return;
  const project=makeProject(w,h);smaxView.project=project;ctx.clearRect(0,0,w,h);
  const glow=ctx.createRadialGradient(w*.5,h*.45,10,w*.5,h*.45,Math.max(w,h)*.65);glow.addColorStop(0,'#182c3c');glow.addColorStop(1,'#091019');ctx.fillStyle=glow;ctx.fillRect(0,0,w,h);
  const a=project([0,0]),b=project([32,32]);ctx.strokeStyle='#20303e';ctx.lineWidth=1;ctx.strokeRect(b.x,b.y,a.x-b.x,a.y-b.y);
  ctx.setLineDash([2,7]);ctx.strokeStyle='#1b2936';for(let i=4;i<32;i+=4){const p=project([i,0]),q=project([i,32]),r=project([0,i]),s=project([32,i]);ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.moveTo(r.x,r.y);ctx.lineTo(s.x,s.y);ctx.stroke();}ctx.setLineDash([]);
  // Attack edges expose target selection and focus fire without inventing extra events.
  frame.acts.forEach((act,i)=>{if(act<5||!frame.alive[i])return;const target=8+act-5;if(target>=frame.pos.length||!frame.alive[target])return;const p=project(frame.pos[i]),q=project(frame.pos[target]);ctx.strokeStyle='#ff8a6266';ctx.lineWidth=1.2;ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#ffab82';ctx.beginPath();ctx.arc(q.x,q.y,3,0,Math.PI*2);ctx.fill();});
  frame.pos.forEach((pos,i)=>{
    const p=project(pos),ally=i<data.smax.n_ally,alive=frame.alive[i];if(!alive){ctx.strokeStyle=ally?'#68e0cf25':'#ff617825';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(p.x-4,p.y-4);ctx.lineTo(p.x+4,p.y+4);ctx.moveTo(p.x+4,p.y-4);ctx.lineTo(p.x-4,p.y+4);ctx.stroke();return;}
    const color=ally?colors.teal:colors.red,r=frame.types[i]===2?8:7;
    if(i===state.selectedUnit){ctx.strokeStyle='#f4f7fb';ctx.lineWidth=1;ctx.beginPath();ctx.arc(p.x,p.y,r+6,0,Math.PI*2);ctx.stroke();}
    ctx.shadowColor=color;ctx.shadowBlur=10;ctx.fillStyle=color;polygon(ctx,p.x,p.y,r,frame.types[i]===2?4:6,frame.types[i]===2?Math.PI/4:0);ctx.fill();ctx.shadowBlur=0;ctx.fillStyle='#0a1219';polygon(ctx,p.x,p.y,r*.42,frame.types[i]===2?4:6,frame.types[i]===2?Math.PI/4:0);ctx.fill();
    const maxHp=frame.types[i]===2?160:150,hp=clamp(frame.hp[i]/maxHp,0,1);ctx.fillStyle='#1a2530';ctx.fillRect(p.x-12,p.y+r+6,24,3);ctx.fillStyle=color;ctx.fillRect(p.x-12,p.y+r+6,24*hp,3);
    ctx.fillStyle=ally?'#a4c8c6':'#c49aa4';ctx.font='8px Inter, sans-serif';ctx.textAlign='center';ctx.fillText((ally?'A':'E')+(ally?i+1:i-7),p.x,p.y-r-5);
    if(ally&&frame.acts[i]>=1&&frame.acts[i]<=4){const dirs={1:[0,-1],2:[0,1],3:[1,0],4:[-1,0]},d=dirs[frame.acts[i]];ctx.strokeStyle='#b7fff088';ctx.beginPath();ctx.moveTo(p.x+d[0]*12,p.y+d[1]*12);ctx.lineTo(p.x+d[0]*19,p.y+d[1]*19);ctx.stroke();}
  });
  ctx.textAlign='left';ctx.fillStyle='#4f6375';ctx.font='8px Inter, sans-serif';ctx.fillText('N',b.x-10,b.y+13);
}
function smaxAction(act,enemy=false){if(enemy)return '由环境策略控制';if(act>=5)return `攻击敌方 E${act-4}`;return ['保持位置','向上移动','向下移动','向右移动','向左移动'][act]||'等待';}
function renderSmax(){
  const frame=data.smax.frames[state.index],allies=frame.hp.slice(0,8),allyMax=frame.types.slice(0,8).reduce((s,t)=>s+(t===2?160:150),0),hpPct=allies.reduce((a,b)=>a+b,0)/allyMax*100;
  drawSmax(frame);$('stageMeta').textContent=`32 × 32 · ${frame.ally_alive} 友军 / ${frame.enemy_alive} 敌军`;
  $('metrics').innerHTML=metric('ALLY UNITS',frame.ally_alive,'/ 8','友方存活单位','teal')+metric('ENEMY UNITS',frame.enemy_alive,'/ 9','敌方存活单位')+metric('TEAM HP',hpPct.toFixed(0),'%','队伍剩余总生命')+metric('SIMULATION TICK',String(frame.t).padStart(2,'0'),'','当前环境步','accent');
  const i=state.selectedUnit,ally=i<8,type=frame.types[i]===2?'Stalker · 追猎者':'Zealot · 狂热者',maxHp=frame.types[i]===2?160:150,hp=clamp(frame.hp[i]/maxHp*100,0,100),act=ally?frame.acts[i]:null;
  const selected=`<div class="unit-tag">${ally?'ALLY':'ENEMY'} ${ally?i+1:i-7} · ${frame.alive[i]?'ACTIVE':'DOWN'}</div><div class="detail-grid"><div class="detail-item"><span>单位类型</span><b>${type}</b></div><div class="detail-item"><span>阵营</span><b class="${ally?'teal':'orange'}">${ally?'友方':'敌方'}</b></div><div class="detail-item"><span>当前生命</span><b>${frame.hp[i].toFixed(0)} / ${maxHp}</b></div><div class="detail-item"><span>位置</span><b>${frame.pos[i][0].toFixed(1)}, ${frame.pos[i][1].toFixed(1)}</b></div></div><div class="health-track"><i style="width:${hp}%;background:${ally?colors.teal:colors.red}"></i></div>`;
  const action=`<div class="action-card"><b>当前动作</b><br>${esc(smaxAction(act,!ally))}</div>`;
  $('inspector').innerHTML=inspectorSection('UNIT INSPECTOR',selected,'点击地图切换')+inspectorSection('ACTION STATE',action,`T = ${frame.t}`)+inspectorSection('UNIT LEGEND',legend([['友方 · 追猎者 / 狂热者',colors.teal],['敌方 · Heuristic Enemy',colors.red],['攻击目标连线','#ff9b73']]),'8 + 9 UNITS');
}
function parseHanabiAction(turn){
  const play=turn.act.match(/打出槽(\d+)\(([^)]+)\).*预测可打率=(\d+)%/),hint=turn.act.match(/提示(P\d)(点数|颜色)\[([^\]]+)\]/),discard=turn.act.match(/弃掉槽(\d+)\(([^)]+)\)/);
  return {play,hint,discard};
}
function effectiveHanabi(turn){
  const fw=[...turn.fw],parsed=parseHanabiAction(turn);let info=turn.info,life=turn.life;
  if(parsed.hint)info=Math.max(0,info-1);if(parsed.discard)info=Math.min(8,info+1);
  if(parsed.play){if(turn.rew>0){const color=parsed.play[2][0],idx=hanabiColors.findIndex(x=>x[0]===color);if(idx>=0)fw[idx]=Math.min(5,fw[idx]+1);}else life=Math.max(0,life-1);}
  return {fw,info,life};
}
function shortAction(text){return text.replace(/\[预测可打率=[^\]]+\]/,'').trim();}
function renderHanabi(){
  const turn=data.hanabi.turns[state.index],effective=effectiveHanabi(turn),parsed=parseHanabiAction(turn),lastByPlayer={};
  data.hanabi.turns.slice(0,state.index+1).forEach(t=>lastByPlayer[t.player]=shortAction(t.act));
  const players=['P1','P2','P3','P4'].map((p,i)=>`<div class="player-seat p${i+1} ${turn.player===p?'active':''} ${parsed.hint?.[1]===p?'target':''}"><div class="seat-id">${p}</div><div class="seat-state">${turn.player===p?'当前行动':parsed.hint?.[1]===p?'收到提示':'等待中'}</div><div class="seat-action" title="${esc(lastByPlayer[p]||'尚未行动')}">${esc(lastByPlayer[p]||'尚未行动')}</div></div>`).join('');
  const piles=hanabiColors.map(([cn,color],i)=>{const value=effective.fw[i];return `<div class="firework-pile"><div class="pile-cards">${value?Array.from({length:value},(_,k)=>`<div class="pile-card" style="--card:${colors[color]}">${k+1}</div>`).join(''):'<div class="pile-empty">+</div>'}</div><div class="pile-name">${cn}色</div></div>`;}).join('');
  $('hanabiScene').innerHTML=`<div class="hanabi-layout">${players}<div class="firework-table"><div class="table-label">FIREWORKS</div><div class="fireworks">${piles}</div><div class="table-score">TEAM SCORE <b>${turn.score}</b></div></div></div><div class="action-banner"><b>${esc(turn.player)}</b>${esc(shortAction(turn.act))}</div>`;
  $('stageMeta').textContent=`TURN ${String(turn.t).padStart(2,'0')} / 60 · ${turn.player}`;
  $('metrics').innerHTML=metric('TEAM SCORE',turn.score,'/ 25','当前烟花总得分','accent')+metric('INFO TOKENS',effective.info,'/ 8','行动后提示令牌','teal')+metric('LIVES',effective.life,'/ 3','剩余团队生命')+metric('PLAYABILITY',Math.round(turn.pred_play_max*100),'%','信念模型最高可打率');
  const confidence=Math.round(turn.pred_play_max*100),history=data.hanabi.turns.slice(Math.max(0,state.index-6),state.index+1).reverse().map(t=>`<button class="event-item ${t.t===turn.t?'current':''}" data-turn="${t.t-1}"><span>${String(t.t).padStart(2,'0')}</span><div><b>${esc(t.player)}</b> · ${esc(shortAction(t.act))}</div></button>`).join('');
  const current=`<div class="action-card"><b>${esc(turn.player)} · TURN ${turn.t}</b><br>${esc(turn.act)}</div><div class="token-row"><span class="token"><i></i>信息 ${effective.info}</span><span class="token life"><i></i>生命 ${effective.life}</span><span class="token">奖励 +${turn.rew}</span></div><div class="confidence-track"><i style="width:${confidence}%;background:${confidence>70?colors.teal:colors.yellow}"></i></div><p class="inspector-note" style="margin-top:7px">最高预测可打率 ${confidence}% · 烟花进度为当前行动后状态</p>`;
  $('inspector').innerHTML=inspectorSection('CURRENT DECISION',current,'BELIEF-GUIDED')+inspectorSection('TURN HISTORY',`<div class="event-list">${history}</div>`,'点击跳转')+inspectorSection('FIREWORK ORDER',legend(hanabiColors.map(([cn,c])=>[`${cn}色烟花`,colors[c]])),'R · Y · G · W · B');
  $('inspector').onclick=event=>{const button=event.target.closest('[data-turn]');if(button){pause();state.index=Number(button.dataset.turn);render();}};
}
function renderSts2(){
  const event=currentSts(),floor=data.sts2.floors[event.floor],fi=event.floor,play=event.play,currentAction=play>=0?floor.key_plays[play]:`进入第 ${floor.floor} 层 · ${floor.enemies.map(e=>e.role).join(' / ')}`;
  const track=data.sts2.floors.map((f,i)=>`<div class="floor-node ${i<fi?'done':i===fi?'current':''}"><i>${i<fi?'✓':f.floor}</i>${i<7?'<span></span>':''}</div>`).join('');
  const enemies=floor.enemies.map((e,i)=>`<div class="enemy-card"><div class="enemy-avatar">${i===floor.enemies.length-1&&fi>3?'♛':'♞'}</div><b>${esc(e.role)}</b><div class="enemy-hp">ENEMY ${i+1} · ${e.hp} HP</div><div class="health-track"><i style="width:100%"></i></div></div>`).join('');
  const actor=play>=0?floor.key_plays[play].match(/^P(\d)/):null;
  const party=data.sts2.party.map((p,i)=>{const hp=floor.hp_start[i];return `<div class="party-card ${actor&&Number(actor[1])===i+1?'active':''}"><div class="party-head"><b>${esc(p.seat)}</b><span>${hp} HP</span></div><div class="party-build">${esc(p.build)} · ${esc(p.persona)}</div><div class="party-hp"><span>楼层起始状态</span><span>${Math.round(hp/48*100)}%</span></div><div class="health-track"><i style="width:${clamp(hp/48*100,0,100)}%"></i></div></div>`;}).join('');
  const dots=floor.key_plays.map((_,i)=>`<i class="${i<play?'done':i===play?'current':''}"></i>`).join('');
  $('sts2Scene').innerHTML=`<div class="floor-track">${track}</div><div class="battle-title"><span>FLOOR ${floor.floor} / 8</span><h3>${floor.floor===8?'终极 Boss 战':floor.enemies.some(e=>e.role.includes('精英'))?'精英遭遇':'团队遭遇战'}</h3></div><div class="enemies">${enemies}</div><div class="battle-action"><span class="${play>=0?'active':''}">${esc(currentAction)}</span></div><div class="play-progress">${dots}</div><div class="party-row">${party}</div>`;
  const totalHp=floor.hp_start.reduce((a,b)=>a+b,0);$('stageMeta').textContent=`FLOOR ${floor.floor} · ${play+1} / ${floor.key_plays.length} KEY PLAYS`;
  $('metrics').innerHTML=metric('CURRENT FLOOR',floor.floor,'/ 8',fi===7?'终极 Boss 战':'连续爬塔进度','accent')+metric('SCORE AFTER FLOOR',floor.score_after.toFixed(2),'','本层完成后的累计得分')+metric('PARTY HP',totalHp,'','四名成员楼层起始总生命','teal')+metric('KEY PLAY',String(play+1),`/ ${floor.key_plays.length}`,'当前关键操作');
  const plays=floor.key_plays.map((text,i)=>{const eventIndex=stsEvents.findIndex(e=>e.floor===fi&&e.play===i);return `<button class="event-item ${i===play?'current':''}" data-event="${eventIndex}"><span>${String(i+1).padStart(2,'0')}</span><div>${esc(text)}</div></button>`;}).join('');
  const floorInfo=`<div class="floor-summary"><span>本层累计得分</span><b>${floor.score_after.toFixed(2)}</b></div><div class="detail-grid"><div class="detail-item"><span>Skip 次数</span><b>${floor.skips}</b></div><div class="detail-item"><span>篝火事件</span><b>${floor.campfire.length}</b></div></div><div class="relic-box" style="margin-top:12px">${floor.relic?esc(floor.relic):'本层无遗物分配记录'}</div>`;
  $('inspector').innerHTML=inspectorSection('FLOOR KEY PLAYS',`<div class="event-list">${plays}</div>`,'点击跳转')+inspectorSection('FLOOR REWARDS',floorInfo,`FLOOR ${floor.floor}`)+inspectorSection('PARTY BUILDS',legend(data.sts2.party.map((p,i)=>[`${p.seat} · ${p.build}`,[colors.teal,colors.yellow,colors.blue,colors.red][i]])),` relic match ${data.sts2.relic_match_pct}%`);
  $('inspector').onclick=e=>{const button=e.target.closest('[data-event]');if(button){pause();state.index=Number(button.dataset.event);render();}};
}
function renderTideLife(){
  $('stageMeta').textContent='120 × 72 · 完整交互生态模拟器';
  $('metrics').innerHTML=metric('INITIAL LIFE','4,300','','五种基础生命类群','teal')+metric('WORLD SIZE','120 × 72','','环形生态网格')+metric('STEPS / YEAR','360','','季节与资源更新')+metric('SOCIAL CLANS','5','','独行 / 普惠 / 同族 / 互惠 / 搭便车','accent');
  const guide='<p class="inspector-note">在模拟器中拖动平移、滚轮缩放，点选个体查看能量、谱系、帮助记录与共栖对象。内部控制栏支持播放、加速和干旱干预。</p>';
  $('inspector').innerHTML=inspectorSection('INTERACTION GUIDE',guide,'完整交互模拟')+inspectorSection('ECOLOGICAL RELATIONS',legend([['食藻者与资源',colors.teal],['捕食者与食腐者',colors.red],['寄生 / 互利共生',colors.yellow],['五族社会行为',colors.blue]]),'120 × 72 WORLD')+inspectorSection('OPEN FULL SIMULATOR','<div class="tidelife-links"><a href="/tidelife/" target="_blank">在新标签中打开 TideLife ↗</a><a href="/report" target="_blank">查看课程项目报告 ↗</a></div>','NODE-FREE FRONTEND');
}
function render(){
  const config=configs[state.game],max=maxIndex();state.index=clamp(state.index,0,max);
  if(state.game==='smax')renderSmax();else if(state.game==='hanabi')renderHanabi();else if(state.game==='sts2')renderSts2();else renderTideLife();
  $('timeline').max=max;$('timeline').value=state.index;$('timeline').style.setProperty('--progress',`${max?state.index/max*100:0}%`);
  $('progressLabel').textContent=state.game==='hanabi'?`TURN ${String(state.index+1).padStart(2,'0')} / ${max+1}`:state.game==='sts2'?`EVENT ${String(state.index+1).padStart(2,'0')} / ${max+1}`:`FRAME ${String(state.index).padStart(2,'0')} / ${max}`;
  $('timeLabel').textContent=state.game==='smax'?`T = ${data.smax.frames[state.index].t}`:state.game==='hanabi'?data.hanabi.turns[state.index].player:state.game==='sts2'?`FLOOR ${currentSts().floor+1}`:'';
  $('prevButton').disabled=state.index===0;$('nextButton').disabled=state.index===max;$('playButton').textContent=state.playing?'❚❚':'▶';$('playButton').classList.toggle('playing',state.playing);$('playButton').setAttribute('aria-label',state.playing?'暂停':'播放');
  $('stageLabel').textContent=config.stage;
}
function pause(){state.playing=false;lastTick=0;updatePlayButton();}
function updatePlayButton(){$('playButton').textContent=state.playing?'❚❚':'▶';$('playButton').classList.toggle('playing',state.playing);$('playButton').setAttribute('aria-label',state.playing?'暂停':'播放');}
function togglePlay(){if(state.game==='tidelife')return;if(state.index>=maxIndex())state.index=0;state.playing=!state.playing;lastTick=0;render();}
function step(delta){pause();state.index=clamp(state.index+delta,0,maxIndex());render();}
function setGame(game){
  pause();state.game=game;state.index=0;state.selectedUnit=0;document.querySelectorAll('[data-game]').forEach(b=>b.classList.toggle('active',b.dataset.game===game));
  const config=configs[game];$('gameKicker').textContent=config.kicker;$('gameTitle').innerHTML=config.title;$('gameDescription').textContent=config.description;setOutcome(config);
  const url=new URL(location.href);if(game==='smax')url.searchParams.delete('game');else url.searchParams.set('game',game);history.replaceState(null,'',url);
  $('playback').hidden=game==='tidelife';$('embeddedNotice').hidden=game!=='tidelife';mountScene();render();window.scrollTo({top:0,behavior:'smooth'});
}
function loop(time){
  if(state.playing){const interval=configs[state.game].interval/state.speed;if(!lastTick)lastTick=time;if(time-lastTick>=interval){lastTick=time;if(state.index>=maxIndex())pause();else{state.index++;render();}}}
  requestAnimationFrame(loop);
}
for(const button of document.querySelectorAll('[data-game]'))button.onclick=()=>setGame(button.dataset.game);
$('playButton').onclick=togglePlay;$('prevButton').onclick=()=>step(-1);$('nextButton').onclick=()=>step(1);$('resetButton').onclick=()=>{pause();state.index=0;render();};
$('timeline').oninput=event=>{pause();state.index=Number(event.target.value);render();};$('speedSelect').onchange=event=>state.speed=Number(event.target.value);
$('reloadTideLife').onclick=()=>{const frame=$('tidelifeFrame');if(frame)frame.src='/tidelife/?reset='+Date.now();};
document.addEventListener('keydown',event=>{
  if(event.target.matches('input,select,textarea')||event.ctrlKey||event.metaKey||event.altKey)return;
  if(event.code==='Space'&&state.game!=='tidelife'){event.preventDefault();togglePlay();}
  if(event.key==='ArrowLeft'&&state.game!=='tidelife'){event.preventDefault();step(-1);}
  if(event.key==='ArrowRight'&&state.game!=='tidelife'){event.preventDefault();step(1);}
  const shortcut={'1':'smax','2':'hanabi','3':'sts2','4':'tidelife'}[event.key];if(shortcut)setGame(shortcut);
});
async function init(){
  try{
    const names=['smax','hanabi','sts2'];await Promise.all(names.map(async name=>{const response=await fetch(`/data/${name}.json`);if(!response.ok)throw new Error(`${name}: HTTP ${response.status}`);data[name]=await response.json();}));
    buildStsEvents();const initial=new URLSearchParams(location.search).get('game');setGame(configs[initial]?initial:'smax');requestAnimationFrame(loop);
  }catch(error){$('stage').innerHTML=`<div class="loading"><span>回放载入失败：${esc(error.message)}</span></div>`;$('inspector').innerHTML=inspectorSection('START SERVER','<p class="inspector-note">请通过 node visualization/server.mjs 启动本地服务，不要直接双击 HTML 文件。</p>');console.error(error);}
}
init();
