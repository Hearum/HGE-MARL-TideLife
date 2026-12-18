"""Standalone evaluations. Only policy inputs, legal moves and recurrent state enter net.apply."""
import argparse
import hashlib
import json
import os
from load_params import Params
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

root = Path(__file__).resolve().parents[1]
out = Path(os.environ["OUT"])
parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["3s5z_vs_3s6z", "smacv2_10_units", "hanabi"])
parser.add_argument("--arms", nargs="+", default=["hge_marl","mappo","ippo_rnn","liam"])
parser.add_argument("--fresh", action="store_true")
parser.add_argument("--key-base", type=int)
args = parser.parse_args()
hanabi = args.task == "hanabi"
if args.fresh:
    assert args.arms == ["hge_marl"]
if hanabi:
    import train_hanabi as tr
    env = tr.Hanabi(num_agents=4)
    n, players, horizon = 1024, 4, 100
    legal = jax.vmap(env.get_legal_moves)
else:
    import train_smax as tr
    env = tr.HeuristicEnemySMAX(scenario=tr.map_name_to_scenario(args.task))
    n, players, horizon = 512, env.num_allies, env.max_steps+2
    legal = jax.vmap(env.get_avail_actions)
reset, step = jax.vmap(env.reset), jax.vmap(env.step_env)
base = args.key_base if args.key_base is not None else (99999 if hanabi else 55555)
print(args, jax.devices(), "vendor", tr.__file__, "horizon", horizon)
rows = []


def load(arm, s):
    name = f"{arm}-s{s}.pkl"
    if args.fresh:
        folder = {"hanabi":"hanabi","smacv2_10_units":"smacv2","3s5z_vs_3s6z":"3s5z"}[args.task]
        file = root/f"jobs/{folder}-s{s}"
        paths = [file/name if hanabi else file/args.task/name]
    elif hanabi:
        paths = [root/"original/hanabi_hge/runs/hanabi4p_v1"/name]
    else:
        paths = sorted((root/"original/smax_hge/runs").glob(f"smax_v1*/{args.task}/{name}"))
    assert paths and len({hashlib.sha256(p.read_bytes()).digest() for p in paths})==1, paths
    with paths[0].open("rb") as f:
        v=Params(f).load()
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(v))
    return jax.device_put(v)


def pack(d):
    return jnp.stack([d[a] for a in env.agents], axis=1).reshape(n*players,-1)


def make_eval(arm, cross):
    net, width = tr.build_hanabi_net(arm) if hanabi else tr.build_smax_net(arm,env)
    def policy(params, obs, mask, carry):
        logits, _, new_h, aux, _ = net.apply(params, obs[None], mask[None], None, carry)
        return jnp.argmax(logits[0], axis=-1),new_h,aux if hanabi and arm=="hge_marl" else None

    @jax.jit
    def rollout(params, key):
        rk, sk=jax.random.split(key)
        obs,st=reset(jax.random.split(rk,n))
        def tick(c,_):
            st,obs,h,done,score,aux_count,hits,cnt,key=c
            x,mask=pack(obs),pack(legal(st)).astype(jnp.float32)
            if cross:
                def seats(p,o,m,mem):
                    return policy(p,o,m,mem)
                a,h,_=jax.vmap(seats,in_axes=(0,1,1,1),out_axes=(1,1,None if arm!="hge_marl" else 1))(
                    params,x.reshape(n,players,-1),mask.reshape(n,players,-1),h.reshape(n,players,-1))
                h=h.reshape(n*players,width)
            else:
                a,h,belief=policy(params,x,mask,h)
                a=a.reshape(n,players)
                if hanabi and belief is not None:
                    _,_,v,play=jax.vmap(lambda state: tr.get_priv_and_targets(env,state))(st)
                    active=(mask[:,-1]<0.5).reshape(n,players,1) & ~done[:,None,None]
                    valid=active & (v>0)
                    pred=(belief[0,:,:,25]>0).reshape(n,players,4)
                    hits=hits+((pred==play)&valid).sum()
                    cnt=cnt+valid.sum()
            key,ek=jax.random.split(key)
            obs,st,reward,ds,_=step(jax.random.split(ek,n),st,{ag:a[:,i] for i,ag in enumerate(env.agents)})
            end=(~done) & ds["__all__"]
            if hanabi:
                value=jnp.where(st.bombed,0,st.score)
                aux_count=jnp.where(end,st.bombed.astype(jnp.float32),aux_count)
            else:
                value=~st.state.unit_alive[:,players:].any(-1)
                aux_count=aux_count+jnp.where(done,0.,reward[env.agents[0]])
            score=jnp.where(end,value.astype(jnp.float32),score)
            return (st,obs,h,done|end,score,aux_count,hits,cnt,key),None
        init=(st,obs,jnp.zeros((n*players,width)),jnp.zeros(n,bool),jnp.zeros(n),jnp.zeros(n),0,0,sk)
        (_,_,_,done,score,aux,hits,cnt,_),_=jax.lax.scan(tick,init,None,length=horizon)
        return done,score,aux,hits,cnt
    return rollout


for arm in args.arms:
    pool=[load(arm,s) for s in range(3)]
    for cross in ([False,True] if hanabi else [False]):
        run=make_eval(arm,cross)
        for s in range(3):
            seats=[(s+i)%3 for i in range(4)] if cross else [s]*players
            params=jax.tree.map(lambda *xs:jnp.stack(xs),*(pool[i] for i in seats)) if cross else pool[s]
            key=base+s
            done,score,aux,hits,cnt=jax.device_get(run(params,jax.random.PRNGKey(key)))
            assert done.shape==(n,) and done.all() and np.isfinite(score).all()
            metric=("xp" if cross else "sp") if hanabi else "win_pct"
            assert np.all((score>=0)&(score<=(25 if hanabi else 1)))
            np.savez_compressed(out/f"{arm}_{metric}_{s}.npz",episode=np.arange(n),done=done,score=score,aux=aux)
            row=dict(task=args.task,arm=arm,seed_idx=s,key=key,seats=seats,n=n,done=int(done.sum()),
                     metric=metric,value=float(score.mean())*(1 if hanabi else 100),
                     aux_mean=float(aux.mean()),playable_acc=100*int(hits)/int(cnt) if cnt else None)
            print(json.dumps(row),flush=True)
            rows.append(row)
            (out/"metrics.json").write_text(json.dumps(rows,indent=2))
