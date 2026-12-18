"""Check an episode reset against different prior storage without launching a GPU."""
import numpy as np
from sts2_real import env
import json

env.set_threads(4)
n=2048
a,b = env.StS2RealBatch(n),env.StS2RealBatch(n)
a._buf.fill(0)
b._buf.fill(1)
x=a.reset(9500000)
y=b.reset(9500000)
for i in range(1100):
    diff = {}
    for j,(l,r) in enumerate(zip(x,y)):
        if not np.array_equal(l,r):
            diff[str(j)]=dict(entries=int((l!=r).sum()),cols=np.unique(np.where(l!=r)[-1])[:25].tolist(),
                first_left=float(l[l!=r][0]),first_right=float(r[l!=r][0]))
    if diff:
        print(json.dumps(dict(pass_test=False,n=n,first_difference=i,diff=diff)))
        raise SystemExit(1)
    if i and x[-1].all():
        assert np.array_equal(a.stats(),b.stats())
        print(json.dumps(dict(pass_test=True,n=n,steps=i)))
        break
    act=a.heuristic_actions(1)
    x=a.step(act)
    y=b.step(act)
else:
    raise RuntimeError("incomplete episodes")
