"""Distill the learned joint teacher from its training views only, no test-time search."""
import os,sys,json,time,torch
from pathlib import Path
from torch.nn import functional as F
from mixed_eval import sha
from mixed_direct import Pointer
from rel_env import world
from rel_models import model
from rel_train import keys,source

@torch.no_grad()
def bank(root,s,device):
    path=root/f'rel_hge-{s}'/'final.pt'
    guide=model('rel_hge')
    guide.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['actor'])
    guide=guide.to(device).eval()
    data=[]
    sensor_rng=torch.Generator(device=device).manual_seed(1310000+s)
    for i,n in enumerate((4,8)):
        xs=[];ys=[]
        for j in range(100):
            w=world(n,64,keys(s,j)[i],'mix',device)
            v=w['views']
            row=torch.arange(len(v),device=device)
            x=v[row,torch.randint(n//2,(len(v),),device=device,generator=sensor_rng)]
            # Frames use the canonical public badge order, independent of pressure.
            xs.append(x);ys.append(guide.plan(x))
        data.append((torch.cat(xs),torch.cat(ys),torch.arange(n//2,device=device)))
    return data,sha(path)

def run(root,s,device='cuda'):
    start=time.perf_counter()
    data,teacher=bank(root,s,device)
    torch.manual_seed(s)
    net=Pointer().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.001)
    hist=[]
    for e in range(6):
        batches=[torch.randperm(len(x),device=device).split(512) for x,_,_ in data]
        total=0
        for j,indices in enumerate(zip(*batches)):
            for g in opt.param_groups:g['lr']=.0025*(1-.94*(e+j/len(batches[0]))/6)
            loss=0
            for (x,y,ids),r in zip(data,indices):
                z=net(x[r],y[r],ids)
                loss=loss+.5*F.cross_entropy(z.flatten(0,1),y[r].flatten())
            total+=loss.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        hist.append((total/len(batches[0])).item())
        print(s,e,hist[-1],time.perf_counter()-start,flush=True)
    p=root/f'direct-{s}';p.mkdir(exist_ok=False)
    torch.save({'actor':net.state_dict()},p/'final.pt')
    meta=dict(arm='direct',s=s,source=source(),teacher=teacher,sha=sha(p/'final.pt'),params=sum(t.numel() for t in net.parameters()),
              seconds=time.perf_counter()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],ce=hist)
    (p/'meta.json').write_text(json.dumps(meta,allow_nan=False))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    run(Path(sys.argv[1]),int(sys.argv[4]))
