import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';

// Reuse the TideLife static-server pattern: bind locally and serve an explicit whitelist.
const root=new URL('../',import.meta.url);
const routes={
  '/':'visualization/index.html','/index.html':'visualization/index.html',
  '/app.mjs':'visualization/app.mjs','/style.css':'visualization/style.css','/mark.svg':'visualization/mark.svg',
  '/data/smax.json':'hge-marl/original/final_report_bundle/replay_smax.json',
  '/data/hanabi.json':'hge-marl/original/final_report_bundle/replay_hanabi.json',
  '/data/sts2.json':'hge-marl/original/final_report_bundle/replay_sts2.json',
  '/tidelife':'tidelife/TideLife.html','/tidelife/':'tidelife/TideLife.html','/tidelife/TideLife.html':'tidelife/TideLife.html',
  '/report':'docs/RESEARCH_REPORT_ZH.md'
};
const mime={'.html':'text/html','.css':'text/css','.mjs':'text/javascript','.svg':'image/svg+xml','.json':'application/json','.md':'text/plain; charset=utf-8'};
const port=Number(process.env.PORT||8750);
createServer(async(req,res)=>{
  const path=new URL(req.url,'http://localhost').pathname;
  if(path==='/health'){
    res.writeHead(200,{'Content-Type':'application/json','Cache-Control':'no-store'}).end(JSON.stringify({ok:true,scenes:4}));return;
  }
  const name=routes[path];
  if(!name){res.writeHead(404,{'Content-Type':'text/plain; charset=utf-8'}).end('Not found');return;}
  try{
    const bytes=await readFile(new URL(name,root));
    res.writeHead(200,{
      'Content-Type':(mime[extname(name)]||'application/octet-stream')+(extname(name)==='.md'?'':'; charset=utf-8'),
      'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',
      'Content-Security-Policy':"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-src 'self'; object-src 'none'; frame-ancestors 'self'"
    }).end(bytes);
  }catch(error){res.writeHead(404,{'Content-Type':'text/plain; charset=utf-8'}).end('Unavailable: '+error.message);}
}).listen(port,'127.0.0.1',()=>console.log(`HGE Lab  http://127.0.0.1:${port}/`));
