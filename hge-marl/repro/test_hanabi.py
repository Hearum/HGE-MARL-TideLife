"""Check terminal logging and the training reward under identical legal actions."""
import json
from pathlib import Path
from load_params import Params
import jax
import jax.numpy as jnp
import numpy as np
import train_hanabi as tr

env = tr.Hanabi(num_agents=4)
n = 256
net,width=tr.build_hanabi_net("hge_marl")
with Path("original/hanabi_hge/runs/hanabi4p_v1/hge_marl-s0.pkl").open("rb") as f:
    params=Params(f).load()
first = 48216
reset = jax.vmap(env.reset)
legal = jax.vmap(env.get_legal_moves)
auto = jax.vmap(env.step)
direct = jax.vmap(env.step_env)


@jax.jit
def compare(key, params):
    rk, key = jax.random.split(key)
    obs, initial = reset(jax.random.split(rk,n))
    def tick(carry,_):
        st,obs,hidden,done,key = carry
        key,ak,ek = jax.random.split(key,3)
        mask = jnp.stack([legal(st)[a] for a in env.agents],axis=1)
        x=jnp.stack([obs[a] for a in env.agents],axis=1)
        logits,_,hidden,_,_=net.apply(params,x.reshape(1,4*n,-1),mask.reshape(1,4*n,-1),None,hidden)
        choices=jnp.argmax(logits[0],axis=-1).reshape(n,4)
        actions = {a:choices[:,i] for i,a in enumerate(env.agents)}
        keys=jax.random.split(ek,n)
        obs,post,rew,d,_=auto(keys,st,actions)
        # MultiAgentEnv.step uses the first half for step_env, the second to reset.
        _,raw,raw_rew,rd,_=direct(jax.vmap(lambda k:jax.random.split(k)[0])(keys),st,actions)
        terminal=d["__all__"] & (~done)
        delta=rew[env.agents[0]]
        ok=(rd["__all__"]==d["__all__"]) & (raw_rew[env.agents[0]]==delta)
        recovered=jnp.where(st.bombed,0.,st.score+delta)
        final=jnp.where(raw.bombed,0.,raw.score)
        return (post,obs,hidden,done|terminal,key), (terminal,post.score,final,recovered,ok|done,raw.bombed)
    _,rows=jax.lax.scan(tick,(initial,obs,jnp.zeros((4*n,width)),jnp.zeros(n,bool),key),None,length=100)
    return rows


t,logged,final,recovered,same,bombs=jax.device_get(compare(jax.random.PRNGKey(first),params))
print("logged / terminal / recovered / bombs",logged[t].sum(),final[t].sum(),recovered[t].sum(),bombs[t].sum())
assert same.all() and (t.sum(0)==1).all()
assert (logged[t]==0).all() and (final[t]>0).any()
assert np.array_equal(recovered[t],final[t])
print(json.dumps(dict(n=n,first=first,nonzero_terminal=int((final[t]>0).sum()),
    auto_reset_nonzero=int((logged[t]>0).sum()),bombed=int(bombs[t].sum()),
    all_terminal_scores_recovered=True,all_training_rewards_equal=True)))
