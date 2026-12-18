"""Validate post-hoc non-enumerative controls against the same held-out worlds."""
import sys,json,hashlib
import numpy as np
import torch
from pathlib import Path
from mixed_eval import SEEDS,suite,MODES,N,sha,B,tape
from mixed_direct import Pointer
from mixed_env import diagnostics,METRICS
from mixed_analysis import score,OUT,paired
from reef_analysis import write,dump

def main(paths):
    rng=np.random.default_rng(1216)
    w=rng.multinomial(8,np.ones(8)/8,4096)/8
    v=rng.multinomial(N,np.ones(N)/N,4096)/N
    audit=json.loads((OUT/'audit.json').read_text())
    report=[];ci=[];metadata={};models={}
    for path in paths:
        root=Path(path);folder=root/'direct'
        variable=root.name.startswith('parcel')
        env='variable' if variable else 'equal'
        main=np.load(OUT/f'{env}.npz')
        mats=[];info=[]
        arms=('direct','energy_rule')
        for s in SEEDS:
            ref=json.loads((folder/f'{s}.json').read_text())
            assert ref['seed']==s and ref['variable']==variable
            assert ref['states']==audit[env]['states']
            assert ref['teacher']==sha(root/f'joint_hge-{s}'/'final.pt')
            assert ref['sha']==sha(folder/f'{s}.pt')
            info.append(ref)
            data=np.load(folder/f'{s}.npz')
            keys={f'{k}_{n}__{a}' for k,n,m in suite() for a in arms}
            assert len(data.files)==len(keys) and set(data.files)==keys
            mats.append(data)
            state=torch.load(folder/f'{s}.pt',map_location='cpu',weights_only=True)
            model=Pointer()
            model.load_state_dict(state)
            models[f'{env}-{s}']={k:t.tolist() for k,t in state.items()}
        metadata[env]=info
        for block,n,modes in suite():
            name=f'{block}_{n}'
            teacher=main[name+'__joint_hge__greedy'].astype(float)
            methods={a:np.stack([pack[name+'__'+a] for pack in mats]).astype(float) for a in arms}
            assert all(z.shape==(8,N,len(modes)+1,len(METRICS)) and np.isfinite(z).all() for z in methods.values())
            assert np.all(methods['energy_rule']==methods['energy_rule'][:1])
            for i,label in enumerate(['all']+[MODES[m] for m in modes]+(['all_patterns'] if block=='switch' else [])):
                switch=label=='all_patterns'
                common=dict(env=env,block=block,n=n,condition=label)
                column=lambda t:(t[:,:,0,1]==1).astype(float) if switch else t[:,:,i,1]
                comp={('joint_hge','greedy'):column(teacher)}
                for a,z in methods.items():
                    x=column(z)
                    res=dict(complete=x.mean()) if switch else score(z[:,:,i])
                    report.append(dict(**common,arm=a,**res))
                    comp[a,'greedy']=x
                ci+=paired(comp,dict(**common,metric='switch' if switch else 'complete'),w,v)
        main.close()
        for item in mats:item.close()
    write(OUT/'controls.csv',report);write(OUT/'controls_paired.csv',ci)
    dump(OUT/'controls_info.json',metadata);dump(OUT/'students.json',models)
    for r in report:
        if r['n']==8 and r['condition']==('all_patterns' if r['block']=='switch' else 'all'):
            print(r['env'],r['block'],r['arm'],round(100*r['complete'],3))

if __name__=='__main__':main(sys.argv[1:])
