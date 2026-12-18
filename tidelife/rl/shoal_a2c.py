"""Extra synchronous A2C control using the same flat actor, rewards and episodes as IPPO."""
from shoal import Social,episode,evaluate
import torch,sys,time,pathlib,json,argparse
from torch import nn
from hge import OBS
def train(opt):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(opt.seed)
    actor=Social('ippo').to(opt.device)
    vf=nn.Sequential(nn.Linear(OBS,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1)).to(opt.device)
    optim=torch.optim.Adam([*actor.parameters(),*vf.parameters()],lr=.0135,eps=1e-5)
    path=pathlib.Path(opt.out)/('a2c-'+str(opt.seed))
    path.mkdir(parents=True,exist_ok=False)
    (path/'config.json').write_text(json.dumps(vars(opt)))
    start=time.time()
    for j in range(opt.updates):
        batch=[episode(actor,n,opt.batch,1000000+opt.seed*1000+2*j+i,opt.device,True) for i,n in enumerate((4,8))]
        x,c,l,a,old,ret=[torch.cat(v) for v in zip(*batch)]
        lp=actor(x)[0].log_softmax(-1)
        pred=vf(x)[:,0]
        adv=ret-pred.detach()
        adv=(adv-adv.mean())/(adv.std()+1e-6)
        logp=lp.gather(1,a[:,None]).flatten()
        assert (logp-old).abs().max()<.0002
        ent=-(lp.exp()*lp).sum(1).mean()
        loss=.1*(pred-ret).square().mean()-(logp*adv).mean()-.008*ent
        for g in optim.param_groups:g['lr']=.0135*(1-.85*j/opt.updates)
        optim.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),.5);nn.utils.clip_grad_norm_(vf.parameters(),.5)
        optim.step()
        assert torch.isfinite(loss)
        with (path/'progress.jsonl').open('a') as f:
            f.write(json.dumps(dict(update=j+1,events=len(x),ret=ret.mean().item(),entropy=ent.item(),elapsed=time.time()-start))+'\n')
    torch.save(dict(actor=actor.state_dict(),critic=vf.state_dict(),adam=optim.state_dict()),path/'final.pt')
    (path/'actor.json').write_text(json.dumps(actor.export(),allow_nan=False))
    evaluate(opt,path,actor,('normal','sample'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True);p.add_argument('--out',required=True)
    args=p.parse_args()
    args.arm='a2c';args.device='cuda';args.batch=64;args.updates=80
    args.diagnostic=False;args.confirm=args.seed>=500
    train(args)
