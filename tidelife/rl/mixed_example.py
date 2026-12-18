"""Replay a fixed switch panel from the exported actors and record actions, never select by success."""
from pathlib import Path
import csv,json,sys
import torch,numpy as np
from mixed_eval import N,B,tape,load_model,per_world,local_choice
from mixed_env import SEEDS,diagnostics,settle
from mixed_direct import Pointer
from mixed_joint import ParcelValue
from mixed_analysis import OUT
from reef_analysis import write

@torch.no_grad()
def example(root,path,s):
    modes=[0,1,2,3]
    w,key=tape('switch',8,modes,0,True,'cuda')
    ref=np.load(root/'eval'/f'{s}.npz')
    controls=np.load(root/'direct'/f'{s}.npz')
    methods={}
    for name,net,file in [('joint_hge',ParcelValue('joint_hge'),'actors'),('direct',Pointer(),'students')]:
        tag=f'variable-joint_hge-{s}' if name=='joint_hge' else f'variable-{s}'
        net.load_state_dict({k:torch.tensor(v) for k,v in json.loads((OUT/(file+'.json')).read_text())[tag].items()})
        methods[name]=net.cuda().eval().plan(w['public'])
    for name in ['hge','predict_hge','ptr','joint_mlp']:
        model=load_model(root,name,s,True,'cuda')
        methods[name]=model.plan(w['public']) if name.startswith('joint') else local_choice(model,w)
    rows=[]
    for name,act in methods.items():
        meas=per_world(diagnostics(w,act),modes,w['mode']).cpu().numpy()
        expected=controls['switch_8__direct'] if name=='direct' else ref[f'switch_8__{name}__greedy']
        assert np.array_equal(meas,expected[:B]),name
        alive=settle(w,act)[1]
        for i,pattern in enumerate(['1+1+1+1','4','3+1','2+1+1']):
            row=dict(seed=s,world=0,key=key,pattern=pattern,arm=name)
            for a in range(4):
                row[f'parcel_{a+1}']=float(w['parcel'][i,a])
                row[f'energy_{a+5}']=float(w['pre'][i,a+4])
                row[f'target_{a+1}']=int(act[i,a])+1 if int(act[i,a])!=a else 0
            row['alive']=int(alive[i].sum())
            rows.append(row)
    (path/f'{s}.json').write_text(json.dumps(rows))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    if len(sys.argv)>2:example(Path(sys.argv[1]),Path(sys.argv[1])/sys.argv[2],int(sys.argv[4]))
    else:
        rows=sum([json.loads((Path(sys.argv[1])/f'{s}.json').read_text()) for s in SEEDS],[])
        assert len(rows)==8*6*4
        write(OUT/'examples.csv',rows)
