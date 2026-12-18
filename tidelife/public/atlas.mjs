import {W,H,N,nearby,generator,relation} from '/ecology.mjs';
export const species=['#7ef2bc','#72c8ff','#ff8378','#ffd280','#c3a3ff'];
export const hues=['#77b8fe','#6be5c4','#faca75','#c6a2ff','#fc917f','#ff8adc'];
export const bond=['#ff93a8','#91a6b5','#6de8bc'];
const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
function tile(w,h=w){const e=document.createElement('canvas');e.width=w;e.height=h;return e}
function paintFish(sp,col){
  const e=tile(96),c=e.getContext('2d');c.translate(48,48);
  const path=(s,color)=>{c.fillStyle=color;c.fill(new Path2D(s))};
  const spot=(x,y,r,color)=>{c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill()};
  if(sp===0){
    path('M-9 0 Q-20 -14 -33 -15 L-28 0 -33 15 Q-20 14 -9 0',col);
    path('M-20 0 Q0 -31 32 0 Q0 31 -20 0',col);
    path('M-6 1 Q6 -5 4 -23 Q-13 -15 -6 1M-6 -1 Q6 5 4 23 Q-13 15 -6 -1',col+'b8');
    path('M-10 -2 Q2 -14 24 -2 Q2 -8 -10 -2','#ffffffbc');spot(17,0,3.3,'#083630');
  }else if(sp===1){
    path('M-20 0 L-33 -13 -32 0 -33 13Z M-23 0 Q16 -24 37 0 Q16 24 -23 0',col);
    path('M-4 0 -17 -19 12 -7 15 0 12 7 -17 19Z',col+'cb');
    path('M-12 1 25 0 3 5Z','#dcfcfe');spot(21,-2,3,'#0d2e48');
  }else if(sp===2){
    path('M-42 0 Q-2 4 -12 -10 L10 -35 Q10 -16 27 -10 L35 -8 30 0 35 8 27 10 Q10 16 10 35 L-12 10 Q-2 -4 -42 2Z',col);
    path('M-19 0 Q2 -16 31 0 Q2 16 -19 0','#ffffff5c');spot(20,-4,2.4,'#621f29');spot(20,4,2.4,'#621f29');
  }else{
    for(let i=0;i<5;i++){c.rotate(2*Math.PI/5);path('M-7 0 Q0 -66 9 0Z',col)}
    spot(0,0,12,col);spot(0,0,6,'#fff5cb');
  }
  return e;
}
const sprites=new Map();
export function fish(s,col=species[s]){
  const k=s+col;if(!sprites.has(k))sprites.set(k,paintFish(s,col));return sprites.get(k)
}
function reef(w){
  const rnd=generator(w.cfg.seed+32),S=12,B=W*S,L=H*S;
  const cvs=tile(B,L),c=cvs.getContext('2d'),a=c.createImageData(B,L);
  const colors=[[5,24,43],[7,41,62],[10,62,78],[17,81,87],[43,103,101],[81,130,115]];
  for(let y=0;y<L;y++)for(let x=0;x<B;x++){
    const q=x/S+.099*Math.sin(y*.039+x*.059)+.045*Math.cos(y*.23-x*.034)+1;
    const r=y/S+.08*Math.cos(x*.064-y*.035)+.031*Math.sin(x*.13+y*.17)+1;
    const j=((q|0)+W-1)%W+W*(((r|0)+H-1)%H),u=q%1,v=r%1,m=nearby[j],z=w.land;
    let h=(1-v)*(z[j]*(1-u)+z[m[5]]*u)+v*(z[m[7]]*(1-u)+z[m[8]]*u);
    h=clamp(.055+.90*h+.014*Math.sin(x*.03+y*.018)*Math.cos(y*.046)+.006*Math.sin(x*.10-y*.12),0,.999);
    const l=h*5,s=l|0,t=l-s,ix=(y*B+x)*4;
    const noise=(rnd()-.5)*6+(h*12%1<.038?10:0)+Math.floor(h*12)*.3;
    for(let k=0;k<3;k++)a.data[ix+k]=colors[s][k]*(1-t)+colors[s+1][k]*t+noise;
    a.data[ix+3]=255;
  }
  c.putImageData(a,0,0);
  for(let i=0;i<N;i++){
    const x=(i%W+rnd())*S,y=((i/W|0)+rnd())*S,h=w.land[i];
    c.fillStyle=rnd()<.5?'#a6dacc36':'#051b2b27';
    c.beginPath();c.ellipse(x,y,.4+rnd()*1.7,.35+rnd(),-.42,0,7);c.fill();
    if(h>.56 && rnd()<.115){
      for(let k=0;k<13;k++){
        const d=rnd()*21,b=rnd()*22;
        c.beginPath();c.moveTo(x+d,y);c.quadraticCurveTo(x+d-4,y-b*.7,x+d+b*.28,y-b);
        c.strokeStyle=k%2?'#82c59f55':'#08373155';c.lineWidth=1+rnd()*2.2;c.stroke();
      }
    }else if(h<.41&&rnd()<.022){
      c.strokeStyle='#bde7ec25';c.lineWidth=.9;
      for(let k=0;k<3;k++){
        c.beginPath();c.moveTo(x-13,y+4*k);c.quadraticCurveTo(x-2,y+4*k-5,x+12,y+4*k-4);c.stroke()
      }
    }
  }
  c.lineWidth=1;c.strokeStyle='#b1e3ed1a';c.beginPath();
  for(let i=0;i<=W;i+=12){c.moveTo(i*S,0);c.lineTo(i*S,L)}
  for(let i=0;i<=H;i+=12){c.moveTo(0,i*S);c.lineTo(B,i*S)}
  c.stroke();
  return cvs;
}
export function adapt(canvas){
  const dpr=Math.min(2,devicePixelRatio||1),w=canvas.clientWidth,h=canvas.clientHeight;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)}
  const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);return [c,w,h];
}
const xy=pos=>[pos%W+.5,(pos/W|0)+.5];
const jitter=k=>((Math.imul(k,2654435761)>>>8)/16777216-.5)*.58;
export class Atlas{
  constructor(canvas,select,hover){
    this.canvas=canvas;this.select=select;this.hover=hover;
    this.layer=0;this.speed=1;this.points=[];
    const coord=e=>{const r=canvas.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]};
    canvas.addEventListener('wheel',e=>{e.preventDefault();this.zoomBy(Math.exp(-e.deltaY*.002),...coord(e))},{passive:false});
    canvas.onpointerdown=e=>{this.drag={xy:coord(e),x:this.x,y:this.y,moved:false};canvas.setPointerCapture(e.pointerId)};
    canvas.onpointermove=e=>{
      const [x,y]=coord(e),d=this.drag;
      if(d){
        if(Math.hypot(d.xy[0]-x,d.xy[1]-y)>4)d.moved=true;
        this.x=d.x+(d.xy[0]-x)/this.sx;this.y=d.y+(d.xy[1]-y)/this.sy;
        this.hover(null);return;
      }
      const a=this.pick(x,y);this.hover(a,x,y);canvas.style.cursor=a?'pointer':'grab';
    };
    canvas.onpointerup=e=>{if(this.drag&&!this.drag.moved)this.select(this.pick(...coord(e)));this.drag=null};
    canvas.onpointercancel=()=>this.drag=null;
    canvas.onpointerleave=()=>this.hover(null);
  }
  pick(x,y){
    let closest=null,d=16**2;
    for(const [a,u,v] of this.points){const t=(u-x)**2+(v-y)**2;if(t<d){d=t;closest=a}}
    return closest;
  }
  load(w){
    this.world=w;this.terrain=reef(w);this.reset();if(this.canvas.clientWidth<550)this.zoom=1.55;this.prev=new Map();this.frames=[];
    this.clan=-1;this.chosen=-1;this.points=[];this.last=0;this.hover(null)
  }
  reset(){this.x=W/2;this.y=H/2;this.zoom=1}
  zoomBy(f,u=this.canvas.clientWidth/2,v=this.canvas.clientHeight/2){
    const after=clamp(this.zoom*f,1,7);
    this.x+=(u-this.canvas.clientWidth/2)/this.sx*(1-this.zoom/after);
    this.y+=(v-this.canvas.clientHeight/2)/this.sy*(1-this.zoom/after);this.zoom=after;
  }
  before(){this.prev.clear();for(const a of this.world.a)this.prev.set(a.id,a.pos)}
  after(t){this.last=t;this.frames=this.world.flashes.slice()}
  draw(now){
    const [c,B,L]=adapt(this.canvas);if(!B||!L)return;
    const {world:w,zoom:z,layer}=this;
    this.x=clamp(this.x,W*.5/z,W-W*.5/z);this.y=clamp(this.y,H*.5/z,H-H*.5/z);
    const sx=this.sx=B*z/W,sy=this.sy=L*z/H,ox=B/2-this.x*sx,oy=L/2-this.y*sy;
    const size=Math.sqrt(sx*sy),t=now*.001,alpha=clamp((now-this.last)*.003*this.speed,0,1),blend=alpha*alpha*(3-2*alpha);
    c.imageSmoothingQuality='medium';
    c.drawImage(this.terrain,ox,oy,B*z,L*z);
    c.fillStyle=w.scarce?'#70432039':'#0412212c';c.fillRect(0,0,B,L);
    for(let i=0;i<N;i+=2){
      const x=ox+sx*(i%W+.5+jitter(i)),y=oy+sy*((i/W|0)+.5+jitter(i+29));
      if(x<0||x>B||y<0||y>L)continue;
      const f=w.p[i]+w.k[i];
      if(f<.3)continue;
      c.fillStyle=w.k[i]>w.p[i]?'#acffab66':'#8cedf360';c.beginPath();c.arc(x+Math.sin(t+i)*1.3,y,Math.min(3,.09*size*f),0,7);c.fill();
    }
    const rad=Math.min(43,Math.max(2.5,.71*size));
    this.points.length=0;
    for(const a of w.a){
      let [x,y]=xy(a.pos);const old=this.prev.get(a.id);
      if(blend<1&&old!==undefined&&old!==a.pos){
        const [px,py]=xy(old);
        if(Math.abs(px-x)<=1&&Math.abs(py-y)<=1){x=px+blend*(x-px);y=py+blend*(y-py)}
      }
      x=ox+sx*(x+jitter(a.id));y=oy+sy*(y+jitter(a.id+392));
      if(x< -rad||y< -rad||x>B+rad||y>L+rad)continue;
      const focused=a.id===this.chosen;
      const dim=!focused&&((this.clan>=0&&this.clan!==a.clan)||(layer===1&&a.sp>=2)||(layer===2&&!a.s));
      if(!dim)this.points.push([a,x,y]);
      const s=a.sp,S=rad*(s===2?1.68:s===3?1.02:1.11)*(.82+.2*clamp(a.e/11,0,1));
      const hue=layer===2&&a.s?bond[relation(a.s)+1]:layer===1&&s<2?hues[a.clan]:species[s];
      c.save();c.translate(x,y);c.globalAlpha=dim?.13:s===2?.96:.94;
      if((layer===2&&a.s)||focused){
        c.strokeStyle=focused?'white':hue+'cc';c.lineWidth=focused?2:1;c.beginPath();c.arc(0,0,focused?S+5:S,0,7);c.stroke()
      }
      c.rotate((a.heading*Math.PI/4)+(s===3?t*.14:Math.sin(t*4+a.id)*.16));
      c.drawImage(fish(s,hue),-S,-S,2*S,2*S);
      if(a.s&&(layer===2||z>1.8)){
        c.fillStyle=bond[relation(a.s)+1];c.beginPath();c.arc(-S*.38,-S*.34,Math.max(1.2,S*.14),0,7);c.fill()
      }
      c.restore();
    }
    if(blend<1)for(const [e,pos,,from] of this.frames){
      if(e===1||e===2)continue;
      const [px,py]=xy(pos),x=ox+px*sx,y=oy+py*sy;
      if(x<0||y<0||x>B||y>L)continue;
      c.strokeStyle=e===0?'#ffac93':e===3?'#ffdf86':'#afffca';
      c.globalAlpha=.75*(1-blend);c.lineWidth=1.25;c.beginPath();
      if(e===0)c.arc(x,y,rad*(.55+blend*1.25),0,7);
      else{let [a,b]=xy(from);if(Math.abs(a-px)<2&&Math.abs(b-py)<2){c.moveTo(ox+a*sx,oy+b*sy);c.lineTo(x,y)}}
      c.stroke();c.globalAlpha=1;
    }
    const fade=c.createLinearGradient(0,0,0,L);
    fade.addColorStop(0,'#061b2a6e');fade.addColorStop(.19,'#061b2a00');fade.addColorStop(.8,'#061b2a00');fade.addColorStop(1,'#0516226e');
    c.fillStyle=fade;c.fillRect(0,0,B,L);
    document.getElementById('scale').textContent=(W/z).toFixed(0)+' 格宽  '+z.toFixed(1)+'×';
  }
}
