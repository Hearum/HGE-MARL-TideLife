"""Zero-shot six-member teams, evaluated on new random keys. No updates or fine-tuning."""
import sys,csv,os,json
from pathlib import Path
import torch,numpy as np
from coord_eval import load,evaluate,COLS,checksum
from coord_analysis import ARMS,SEEDS,PLAYS,aggregate,comparisons,path_for,write,dump,HERE
def shard(root,stage,s):
    out=root/stage
    arr=[]
    weights={}
    for a in ARMS:
        policy,weights[a]=load(root,a,s,'cuda')
        modes=[]
        for pick in PLAYS:
            z=torch.cat([evaluate(policy,6,128,110601+k,'cuda',pick) for k in range(8)])
            assert z.shape==(1024,len(COLS)) and torch.isfinite(z).all()
            modes.append(z.cpu().numpy())
        arr.append(np.stack(modes))
    np.save(out/f'{s}.npy',np.stack(arr))
    dump(out/f'{s}.json',dict(weights=weights,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),seed=s,
        keys=list(range(110601,110609)),arms=ARMS,cols=COLS))
def finish(root):
    folder=root/'eval-transfer'
    dest=HERE.parent/'results/coord'
    dest.mkdir(exist_ok=True,parents=True)
    assert len(list(folder.glob('*.npy')))==8
    gpus=set()
    values=[]
    for s in SEEDS:
        meta=json.loads((folder/f'{s}.json').read_text())
        assert meta['seed']==s and meta['keys']==list(range(110601,110609)) and meta['arms']==ARMS
        gpus.add(meta['gpu'])
        for a,h in meta['weights'].items():
            if a!='rule':assert checksum(path_for(root,a,s))==h
        values.append(np.load(folder/f'{s}.npy'))
    z=np.stack(values).astype(float)
    assert z.shape==(8,len(ARMS),2,1024,len(COLS)) and np.isfinite(z).all()
    assert (z[...,0]<=24).all() and (z>=0).all() and (z[...,4]<=z[...,3]).all()
    assert (z[...,5]==z[...,7]+z[...,10]).all() and (z[...,6]<=z[...,7]).all()
    summary=[];paired=[];seeds=[]
    for i,k in enumerate(PLAYS):
        mats={a:z[:,j,i] for j,a in enumerate(ARMS)}
        for a,v in mats.items():
            meta=dict(panel='transfer',players=6,pick=k,arm=a)
            summary.append(dict(**meta,block='all',**aggregate(v)))
            for s,run in zip(SEEDS,v):seeds.append(dict(**meta,train=s,**aggregate(run)))
        paired.extend(comparisons(mats,6,k))
    for name,data in [('summary',summary),('by_seed',seeds),('paired',paired)]:
        write(dest/f'transfer_{name}.csv',data)
        with (dest/f'{name}.csv').open() as fp:orig=list(csv.DictReader(fp))
        write(dest/f'all_{name}.csv',orig+data)
    np.savez_compressed(dest/'transfer_worlds.npz',**{a:z[:,j].astype('float32') for j,a in enumerate(ARMS)})
    dump(dest/'transfer_audit.json',dict(devices=sorted(gpus),train=SEEDS,arms=ARMS,
          dimensions=['train','pick','world','metric'],metrics=COLS,keys=meta_keys(),players=6,
          picks=PLAYS,rows=z.size//len(COLS)))
    print('verified',z.shape,flush=True)
def meta_keys():return list(range(110601,110609))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if len(sys.argv)==2:finish(Path(sys.argv[1]))
    else:shard(Path(sys.argv[1]),sys.argv[2],int(sys.argv[4]))
