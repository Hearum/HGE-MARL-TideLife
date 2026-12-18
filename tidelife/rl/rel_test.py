"""Audit information boundaries, paired counterfactuals and search equivalence."""
import torch,unittest,sys
from rel_env import world,settle,coordinate,CONDITIONS,T,SLOTS
from rel_models import model,plans,ENCODERS
from rel_eval import optimum,metric,actions
from mixed_joint import edges,subset_catalogue
from mixed_local import make
from hge import K
from mixed_direct import Pointer
torch.set_num_threads(1)

class Tests(unittest.TestCase):
    def test_factorial(self):
        allw={c:world(8,8,77,c,'cpu') for c in CONDITIONS}
        for c,w in allw.items():
            for k in ('pre','need','parcel','perm','mode'):
                self.assertTrue(torch.equal(w[k],allw['000'][k]))
            self.assertTrue(torch.equal(w['strength'],allw['00'+c[2]]['strength']))
            self.assertTrue(torch.equal(w['strength'][::T],allw['000']['strength'][::T]))
            self.assertEqual(w['changed'].any().item(),c[-1]=='1')
            self.assertTrue(torch.equal(w['views'][:,:,4:,21].sum(-1),torch.full((8*T,4),2. if c[0]=='1' else 4.)))
            self.assertEqual(w['views'][:,:,:,23].max().item()==0,c[1]=='1')
            self.assertTrue(torch.equal(w['views'][::T,:,:,:12],torch.zeros_like(w['views'][::T,:,:,:12])))
            self.assertTrue(torch.equal(w['views'].reshape(8,T,4,8,24)[:,1:,:,:,:12],
                                        w['views'].reshape(8,T,4,8,24)[:,:-1,:,:,12:]))
        self.assertTrue(torch.equal(world(8,64,1,'mix','cpu')['cell'].bincount(),torch.full((8,),8)))

    def test_private_views(self):
        for n in [4,6,8]:
            w=world(n,3,55,'111','cpu')
            d=n//2;v=w['views'];peer=w['x'][:,:,24:24+24*(n-1)].reshape(-1,d,n-1,24)
            self.assertTrue(torch.equal(v.gather(2,w['perm'][:,:,:,None].expand(-1,-1,-1,24)),peer))
            self.assertTrue((v[:,:,:,[3,11,15,23]]==0).all())
            self.assertTrue((v[:,:,:,12][v[:,:,:,21]==0]==0).all())
            self.assertTrue((v[:,:,:,0][v[:,:,:,9]==0]==0).all())
            self.assertTrue((v[:,0]!=v[:,1]).any())
            for i in range(d):
                own=w['x'][:,i,:24].clone()
                own[:,[3,15]]=0
                self.assertTrue(torch.equal(own,v[:,i,i]))

    def test_no_other_observer(self):
        w=world(8,1,128,'111','cpu')
        for arm in ('rel_hge','mlp_size','mlp_pool','joint_hge','joint_mlp'):
            net=model(arm).eval()
            first=coordinate(plans(net,w))
            alt=w['views'].clone()
            alt[:,1:,:,:5]=23
            alt[:,1:,:,12:17]=-75
            second=coordinate(plans(net,dict(w,views=alt)))
            self.assertTrue(torch.equal(first[:,0],second[:,0]))
            self.assertTrue(torch.equal(first[:,0],net.plan(w['views'][:,0])[:,0]))

    def test_fast_scoring(self):
        for n in [4,6,8]:
            w=world(n,1,9182,'111','cpu')
            x=w['views'][:1,0]
            code,lookup,_=subset_catalogue(n,'cpu')
            for arm in ENCODERS:
                net=model(arm)
                explicit=net(x.expand(len(code),-1,-1),edges(code,n))
                fast=(net.table(x).flatten(1)@lookup).flatten()/n
                torch.testing.assert_close(explicit,fast,atol=4e-6,rtol=1e-5)
                torch.testing.assert_close(net(x,edges(net.plan(x),n))[0],explicit.max(),atol=4e-6,rtol=1e-5)

    def test_oracle(self):
        for n in (4,6,8):
            w=world(n,1,309,'111','cpu')
            acts=subset_catalogue(n,'cpu')[0]
            state={k:v.repeat_interleave(len(acts),0) if k in ('parcel','need','strength','pre') else v for k,v in w.items()}
            exact=settle(state,acts.repeat(T,1))[0].reshape(T,-1).max(1).values
            torch.testing.assert_close(exact,optimum(w))
            damp=dict(w,strength=w['strength']*.5)
            self.assertTrue((optimum(damp)<=exact).all())

    def test_common_head(self):
        nets=[]
        for a in ('rel_hge','mlp_size','mlp_pool'):
            torch.manual_seed(523)
            nets.append(model(a))
        for block in ('node','action','message','read'):
            for z in zip(*[getattr(t,block).parameters() for t in nets]):
                self.assertTrue(all(torch.equal(z[0],k) for k in z[1:]))
        sizes=[sum(p.numel() for p in n.parameters()) for n in nets]
        self.assertLess(max(sizes)/min(sizes),1.01)

    def test_all_actions(self):
        w=world(8,2,103,'111','cpu')
        actors={a:model(a) for a in ENCODERS}
        actors.update({a:make(a) for a in ['hge','predict_hge','ptr','predict_ptr','mappo','predict_mappo','ippo','a2c']})
        actors['direct']=Pointer()
        opt=optimum(w)
        for a,act,c in actions(w,actors,torch.zeros(2*T,4,K+1),'111',False):
            m=metric(w,act,opt,c)
            self.assertTrue((m[:,1]<=opt).all())
            self.assertTrue((m[:,0]<=m[:,7]).all())
            self.assertTrue((act>=0).all() and (act<8).all())

if __name__=='__main__':
    with torch.no_grad():unittest.main()
