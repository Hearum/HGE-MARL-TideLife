"""Replay saved estimates and vary the number of legal plans offered to the scorer."""
from pathlib import Path
import sys,os,json,importlib.util,csv
import numpy as np
import torch
from mixed_eval import N,B,T,tape,suite,per_world,sha,load_model
from mixed_env import SEEDS,tide,diagnostics,settle
from mixed_joint import canonical,unpermute,ParcelValue,TeamValue,JOINT
root=Path(__file__).resolve().parents[1]
dest=Path(os.environ.get('MIXED_RESULTS',root/'results/mixed'))

def before(path):
    spec=importlib.util.spec_from_file_location('historical_env',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

@torch.no_grad()
def run(path,s):
    device='cuda'
    exported=json.loads((dest/'actors.json').read_text())
    report={}
    for variable,env in [(False,'equal'),(True,'variable')]:
        folder=path.parent if variable else Path(os.getenv('MIXED_EQUAL_ROOT','runs/mixed-v1'))
        original=folder/'src/mixed_env.py'
        identical=0
        if original.is_file():
            historic=before(original)
            for i in range(200):
                n=4 if i%2==0 else 8
                key=5000000+s*1000+i
                w=tide(n,64,key,device,variable=variable)
                orig=historic.tide(n,64,key,device,**({'variable':True} if variable else {}))
                for f in ('public','x','label','ctx','pre','need','perm','mode'):
                    assert torch.equal(w[f],orig[f]),(i,n,key,f)
                act=torch.randint(n,(len(w['pre']),n//2),device=device)
                assert torch.equal(settle(w,act)[0],historic.settle(orig,act)[0])
                identical+=1
        stored=np.load(folder/'eval'/f'{s}.npz')
        for arm in JOINT:
            net=(ParcelValue if variable else TeamValue)(arm)
            net.load_state_dict({k:torch.tensor(t) for k,t in exported[f'{env}-{arm}-{s}'].items()})
            net=net.to(device).eval()
            for block,n,modes in suite():
                w,key=tape(block,n,modes,0,variable,device)
                plan=net.plan(w['public'])
                meas=per_world(diagnostics(w,plan),modes,w['mode']).cpu().numpy()
                ref=stored[f'{block}_{n}__{arm}__greedy'][:B]
                assert np.array_equal(meas,ref),(env,arm,n)
        torch.manual_seed(s)
        untrained=(ParcelValue if variable else TeamValue)('joint_hge').to(device).eval()
        trained=load_model(folder,'joint_hge',s,variable,device)
        assert len(stored['standard_8__joint_hge__greedy'])==N
        budgets=[1,64,256,1024,4096]
        blocks=[]
        for j in range(N//B):
            w,key=tape('standard',8,[0,1,2,3],j,variable,device)
            x,order=canonical(w['public'])
            code,mat=trained.choices(8,x.device)
            scores=trained.table(x).flatten(1)@mat
            # Nested uniform subsets, no reward or policy information used to draw them.
            rng=torch.Generator(device=device).manual_seed(key+3000000)
            order_plan=torch.rand(scores.shape,device=device,generator=rng).argsort(1)
            results=[]
            for k in budgets:
                if k==4096:ind=scores.argmax(1)
                else:
                    options=order_plan[:,:k]
                    ind=options.gather(1,scores.gather(1,options).argmax(1,keepdim=True)).flatten()
                act=unpermute(order,code[ind])
                results.append(diagnostics(w,act)[:,1].reshape(B,T).mean(1))
            pre=untrained.plan(w['public'])
            results.append(diagnostics(w,pre)[:,1].reshape(B,T).mean(1))
            blocks.append(torch.stack(results,1))
        v=torch.cat(blocks).cpu().numpy()
        assert np.array_equal(v[:,4],stored['standard_8__joint_hge__greedy'][:,0,1])
        report[env]=dict(keysMatched=identical,exportBatches=len(JOINT)*8,levels=budgets+['untrained4096'],
                         p=v.mean(0,dtype=np.float64).tolist())
        np.save(path/f'{env}-{s}.npy',v)
    report['seed']=s; report['gpu']=os.environ.get('CUDA_VISIBLE_DEVICES')
    (path/f'{s}.json').write_text(json.dumps(report))

def finish(path):
    data=[json.loads((path/f'{s}.json').read_text()) for s in SEEDS]
    assert [z['seed'] for z in data]==list(SEEDS)
    rows=[]
    for env in ('equal','variable'):
        for i,k in enumerate(data[0][env]['levels']):
            vec=[z[env]['p'][i] for z in data]
            rows.append([env,k,np.mean(vec),*vec])
    with (dest/'search.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['env','budget','all_alive',*SEEDS]);writer.writerows(rows)
    (dest/'verification.json').write_text(json.dumps(data))
    print([(z[0],z[1],round(z[2]*100,2)) for z in rows])
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if len(sys.argv)==2:finish(Path(sys.argv[1]))
    else:run(Path(sys.argv[1])/sys.argv[2],int(sys.argv[4]))
