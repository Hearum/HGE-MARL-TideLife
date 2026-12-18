import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';
import {extname} from 'node:path';
const mime={'.html':'text/html','.css':'text/css','.mjs':'text/javascript','.svg':'image/svg+xml','.json':'application/json','.csv':'text/csv','.md':'text/plain'};
const files=['index.html','app.mjs','atlas.mjs','style.css','mark.svg'];
const shared=['HGE.md','reef.mjs','results/reef/actors.json','results/reef/learning.csv','results/shoal-check/trace.json',
  ...['reef','shoal','shoal-check'].flatMap(d=>['results/'+d+'/worlds.csv','results/'+d+'/summary.json']),
  'SIX.md','six.mjs','results/six/worlds.csv','results/six/learning.csv','results/six/actors.json','results/six/summary.json','ecology.mjs','results/summary.json','results/worlds.csv','results/seasons.csv','results/clans.csv','results/focal.csv','README.md'];
const port=Number(process.env.PORT||8741);
createServer(async(req,res)=>{
  let name=new URL(req.url,'http://localhost').pathname.slice(1)||'index.html';
  if(files.includes(name))name='public/'+name;
  else if(!shared.includes(name))return res.writeHead(404).end('Not found');
  try{
    const bytes=await readFile(new URL('./'+name,import.meta.url));
    res.writeHead(200,{'Content-Type':mime[extname(name)]+'; charset=utf-8','Cache-Control':'no-store',
      'X-Content-Type-Options':'nosniff','Content-Security-Policy':"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"}).end(bytes);
  }catch{res.writeHead(404).end('Unavailable')}
}).listen(port,'127.0.0.1',()=>console.log('TideLife  http://127.0.0.1:'+port+'/'));
