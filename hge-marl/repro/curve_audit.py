"""Compare each JAX evaluation interval with the team's text logs."""
import json
import re
from pathlib import Path

root=Path(__file__).resolve().parents[1]
orig=root/'original'
out={}
for task in ('3s5z','smacv2','hanabi'):
    for s in range(3):
        if task=="hanabi":
            path=orig/"hanabi_hge/runs/hanabi4p_v1/logs/hge_marl.log"
            every=150
            end=1200
        else:
            folder=orig/'smax_hge/runs'
            pref='3s5z' if task=='3s5z' else 'smacv2_10'
            path=folder/(f'smax_v1_parallel/logs/{pref}_hge_s{s}.log' if s else f'smax_v1/logs/{pref}_hge_marl.log')
            every=100
            end=1000
        def parse(p):
            rows={}
            for line in p.read_text().splitlines():
                match=re.search(r'\bs(\d+)\s+(\d+)/(\d+)\s+',line)
                if not match or int(match[1])!=s: continue
                step=int(match[2])
                assert step not in rows
                vals={k:float(v) for k,v in re.findall(r'(WIN|RET|tr_win|vl|ent|bl|kl|p_acc|EVAL|bomb)=\s*([+-]?[0-9.]+)',line)}
                assert {'vl','ent','bl','kl'}<=vals.keys()
                rows[step]=vals
            assert sorted(rows)==list(range(every,end+1,every))
            return rows
        old=parse(path)
        new=parse(root/f'jobs/{task}-s{s}/job.log')
        changes=sorted(set(k for i in old for k in old[i] if old[i][k]!=new[i][k]))
        out[f"{task}-s{s}"]=dict(source=str(path.relative_to(root)),steps=sorted(old),changed_fields=changes)
        if task!='hanabi':out[f"{task}-s{s}"]["wins"]=[r['WIN'] for r in new.values()]
(root/'results/curve_audit.json').write_text(json.dumps(out,indent=2)+"\n")
print({k:v["changed_fields"] for k,v in out.items()})
