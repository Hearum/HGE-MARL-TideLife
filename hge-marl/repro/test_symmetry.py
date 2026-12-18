"""Probe the claim of exact equivariance at the first decision. No training."""
from pathlib import Path
import json
import jax
import jax.numpy as jnp
import numpy as np
from load_params import Params
import train_hanabi as ha
import train_smax as sm

n=256
key=20261216
keys=jax.random.split(jax.random.PRNGKey(key),n)
source=Path("original")
result=[]

def probe(task,net,width,x,m,x2,m2,permutation,priv_dim,folder):
    batch=x.shape[0]
    h=jnp.zeros((batch,width))
    assert np.array_equal(np.array(m[:,permutation]),np.array(m2))
    @jax.jit
    def apply(par,x,m):
        logits=net.apply(par,x[None],m[None],None,h)[0][0]
        return jax.nn.softmax(logits,-1)
    @jax.jit
    def priv_probe(par,x,m,priv):
        logits=net.apply(par,x[None],m[None],priv,h)[0][0]
        return jax.nn.softmax(logits,-1)
    for i in range(3):
        path=folder/f"hge_marl-s{i}.pkl"
        if task=="smax_enemy_slots" and i:
            path=folder.parent.parent/"smax_v1_parallel"/folder.name/path.name
        with path.open("rb") as f:
            par=Params(f).load()
        p=np.asarray(apply(par,x,m))
        q=np.asarray(apply(par,x2,m2))
        a=np.asarray(priv_probe(par,x,m,jnp.zeros((1,batch,priv_dim))))
        b=np.asarray(priv_probe(par,x,m,jax.random.normal(jax.random.PRNGKey(i),(1,batch,priv_dim))))
        diffs=0.5*np.abs(p[:,permutation]-q).sum(1)
        assert np.isfinite(diffs).all() and np.isfinite(a).all() and np.isfinite(b).all()
        result.append(dict(task=task,key=key,n_env=n,seed_idx=i,decisions=batch,
           masks_changed=int((np.asarray(m)!=np.asarray(m2)).any(-1).sum()),
           max_tv=float(diffs.max()),mean_tv=float(diffs.mean()),
           tv_over_1e_5=int((diffs>1e-5).sum()),
           greedy_changed=int((p[:,permutation].argmax(-1)!=q.argmax(-1)).sum()),
           max_priv_change=float(np.abs(a-b).max()),max_none_change=float(np.abs(a-p).max())))


def smax():
    name="smacv2_10_units"
    env=sm.HeuristicEnemySMAX(scenario=sm.map_name_to_scenario(name))
    obs,st=jax.vmap(env.reset)(keys)
    legal=jax.vmap(env.get_avail_actions)(st)
    def pack(d):return jnp.stack([d[a] for a in env.agents],1).reshape(n*10,-1).astype(jnp.float32)
    x,m=pack(obs),pack(legal)
    x2=x.at[:,117:247].set(x[:,117:247].reshape(n*10,10,13)[:,::-1,:].reshape(n*10,130))
    perm=jnp.array([*range(5),*range(14,4,-1)])
    net,width=sm.build_smax_net("hge_marl",env)
    # Seed 0 is in the primary folder. Seeds 1 and 2 use separate output paths.
    folder=Path("original/smax_hge/runs/smax_v1")/name
    probe("smax_enemy_slots",net,width,x,m,x2,m[:,perm],perm,obs["world_state"].shape[-1],folder)


def hanabi():
    env=ha.Hanabi(num_agents=4)
    obs,st=jax.vmap(env.reset)(keys)
    assert np.all(np.asarray(st.cur_player_idx[:,0])==1)
    st2=st.replace(player_hands=st.player_hands.at[:,1].set(st.player_hands[:,1,::-1]))
    other=jax.vmap(lambda s:env.get_obs(s,s,env.num_moves-1))(st2)
    m=jax.vmap(env.get_legal_moves)(st)["agent_0"]
    m2=jax.vmap(env.get_legal_moves)(st2)["agent_0"]
    net,width=ha.build_hanabi_net("hge_marl")
    probe("hanabi_reverse_one_visible_hand",net,width,obs["agent_0"],m,other["agent_0"],m2,
          jnp.arange(39),416,source/"hanabi_hge/runs/hanabi4p_v1")


smax()
hanabi()
print(json.dumps(result))
