import {ReefWorld,OBS,K} from '../reef.mjs';
import {SixWorld,headSpecs} from '../six.mjs';
import {createInterface} from 'node:readline';
import {openSync,closeSync,writeSync} from 'node:fs';
// Record physical time separately from the variable number of decisions in each tick.
const ctx=8;
class Roll {
  constructor(){
    this.rows=headSpecs.map(([x,h,y,m])=>4+x+m+ctx);
    this.rows[3]=4+OBS+ctx+3*K;
    this.data=this.rows.map((size,i)=>new Float32Array((i?24576:100000)*size));
    this.returns=new Float32Array(256000);this.forward=new Int32Array(256000);
    this.beginEpisode();
  }
  beginEpisode(){this.n=0;this.used=[0,0,0,0];this.list=[]}
  begin(w){
    this.list.length=0;let energy=0,sym=0,pred=0;
    for(const a of w.a){
      if(a.sp===2)pred++;
      if(a.clan!==5)continue;
      this.list.push(a);energy+=a.e;if(a.s)sym++;
      const i=++this.n;
      if(i>=this.returns.length)throw Error('trajectory overflow');
      if(a.row)this.forward[a.row]=i;
      a.row=i;this.forward[i]=0;a.startE=a.e;a.startC=a.children;
    }
    const n=this.list.length||1;
    this.state=[w.t/240,w.a.length/3000,n/520,energy/n/10,sym/n,pred/150,w.tribes[2].alive/520,w.tribes[4].alive/520];
  }
  finish(){
    for(const a of this.list){
      this.returns[a.row]=a.e<=0?-1:.04+.12*(a.e-a.startE+8.5*(a.children-a.startC));
    }
  }
  write(a,k,act,lp,x,board,peer){
    let d=this.data[k],j=this.used[k];
    if(j+this.rows[k]>d.length){this.data[k]=new Float32Array(2*d.length);this.data[k].set(d);d=this.data[k]}
    d[j++]=a.row;d[j++]=peer?.clan===5?peer.row:0;d[j++]=act;d[j++]=lp;
    for(const v of x)d[j++]=v;
    if(board)for(let r=0;r<36;r++)d[j++]=board[r];
    for(const v of this.state)d[j++]=v;
    this.used[k]=j;
  }
  offer(a,index,lp,x,peers){
    const k=3;
    let d=this.data[k],j=this.used[k];
    if(j+this.rows[k]>d.length){this.data[k]=new Float32Array(2*d.length);this.data[k].set(d);d=this.data[k]}
    d[j++]=a.row;d[j++]=0;d[j++]=index;d[j++]=lp;
    d.set(x,j);j+=x.length;
    for(const v of this.state)d[j++]=v;
    for(let i=0;i<K;i++){const p=peers[i];d[j++]=+(p?.rule===4);d[j++]=+!!p?.s}
    for(let i=0;i<K;i++)d[j++]=peers[i]?.clan===5?peers[i].row:0;
    if(this.used[k]+this.rows[k]!==j)throw Error('record length');
    this.used[k]=j;
  }
  save(file){
    for(let i=this.n;i>0;i--)this.returns[i]+=.965*this.returns[this.forward[i]];
    const fd=openSync(file,'w',0o600);
    for(let k=0;k<4;k++){
      const d=this.data[k],size=this.rows[k];
      for(let j=0;j<this.used[k];j+=size){
        d[j]=this.returns[d[j]];
        if(k===3){
          for(let r=j+size-K;r<j+size;r++)d[j+1]+=this.returns[d[r]];
        }else d[j+1]=this.returns[d[j+1]];
      }
      const buf=Buffer.from(d.buffer,0,this.used[k]*4);let lo=0;
      while(lo<buf.length)lo+=writeSync(fd,buf,lo,buf.length-lo);
    }
    closeSync(fd);
    return this.used.map((n,i)=>n/this.rows[i]);
  }
}
const roll=new Roll();
for await(const line of createInterface({input:process.stdin})){
  const {seed,climate,model,file,ticks,players}=JSON.parse(line);
  roll.beginEpisode();
  const w=new ReefWorld({seed,climate,players},model,roll);
  for(let i=0;i<ticks;i++)w.step();
  if(w.limited)throw Error('population limit');
  console.log(JSON.stringify({sizes:roll.save(file),count:roll.n,end:w.groups()[5],actions:w.actions,hist:w.hist,mates:w.coalitions}));
}
