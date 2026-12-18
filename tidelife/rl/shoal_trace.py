"""Capture the first held-out world without changing batch shape or policy RNG."""
from shoal import episode, Social, torch
import csv,json,sys
from pathlib import Path
runs=Path(sys.argv[1])
dest=Path(__file__).resolve().parents[1]/'results/shoal-check'
dest.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
out={}
for arm in ['hge','mappo','ptr','ippo']:
    path=runs/(arm+'-523')
    model=Social(arm).to('cuda')
    model.load_state_dict(torch.load(path/'final.pt',map_location='cuda',weights_only=True)['actor'])
    with (path/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    for n in (4,8):
        for k in ('normal','sample'):
            log=[]
            z=episode(model,n,128,79001+100*n,'cuda',probe=k,trace=log)
            check=[v for v in rows if v['probe']==k and v['players']==str(n)][:128]
            assert z[:,0].tolist()==[float(v['steps']) for v in check]
            out[f'{n}-{arm}-{k}']=log
(dest/'trace.json').write_text(json.dumps(out,separators=(',',':')))
