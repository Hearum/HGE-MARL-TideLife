"""Summarize disjoint job directories without loading any model."""
from pathlib import Path
import re
from datetime import datetime

root=Path(__file__).resolve().parents[1]
print(datetime.now().astimezone().isoformat(timespec="seconds"))
for job in sorted((root/"jobs").glob("*")):
    if not job.is_dir():
        continue
    def field(name):
        p=job/name
        return p.read_text().strip() if p.exists() else ""
    gpu=field("pid_gpu").split()
    state={"":"RUN","0":"OK"}.get(field("exit"),"ERROR")
    if field("cancelled"): state="STOP"
    lines=field("job.log").splitlines()
    results=[s for s in lines if re.search(r'\d+/(?:1000|1200|350)\b',s)]
    if results:
        last=results[-1].split(" |")[0]
    elif field("metrics.json"):
        last=f'{sum(line.startswith("{") for line in lines)} evaluations'
    elif lines:
        last=lines[-1][:110]
    else:
        last="starting"
    print(f"{job.name:25s} {state:5s} {('GPU'+gpu[1]) if gpu else 'CPU ':4s} {last}")
