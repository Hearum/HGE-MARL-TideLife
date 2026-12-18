"""Replay exported public actors in the unmodified shoal episode implementation."""
import argparse, json
from pathlib import Path
import torch
from coord import MatchPolicy
from hge import Social
from shoal import episode
from coord_eval import evaluate

def load_actor(data,seed,device):
    actor=MatchPolicy(Social('hge'),'predict')
    actor.load_state_dict({k:torch.tensor(v) for k,v in data[str(seed)].items()})
    return actor.to(device).eval()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'results/coord')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    exported=json.loads((args.out/'actors.json').read_text())
    assert len(exported)==8
    if args.device=='cuda':
        import numpy as np
        primary=np.load(args.out/'worlds.npz')['predict_hge']
        six=np.load(args.out/'transfer_worlds.npz')['predict_hge']
    count=0
    for i,seed in enumerate(exported):
        a=load_actor(exported,seed,args.device)
        for n in (4,6,8):
            key=110601 if n==6 else 99001+n*100
            for k,mode in enumerate(('normal','sample')):
                v=episode(a,n,128,key,args.device,False,mode)
                z=evaluate(a,n,128,key,args.device,mode)
                assert torch.equal(v,z[:,:5])
                if args.device=='cuda':
                    ref=six[i,k,:128] if n==6 else primary[i,1,int(n==8),k,:128]
                    assert np.array_equal(z.cpu().numpy(),ref)
                count+=len(v)
    print('Verified original simulator vs instrumented evaluation',count,'rollouts on',args.device)
