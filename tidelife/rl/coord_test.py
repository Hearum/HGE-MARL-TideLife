"""Invariants for the decentralized matching input, masking, and unchanged physics."""
from pathlib import Path
import sys, unittest, torch
from hge import Social,OBS,K
from coord import MatchPolicy, public_view, opposite_rank
from coord_eval import evaluate, load
from shoal import episode

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
class TestMatch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(223)
        self.model=MatchPolicy(Social('hge'),'predict').eval()
        self.x=torch.randn(11,OBS)
        self.x[:,-K:]=torch.tensor([1,1,0,1,0,1,0])
        self.x[:,27:OBS-K:24]=0
        self.x[:,39:OBS-K:24]=0
    def test_privacy(self):
        z=self.x.clone()
        z[:,3]+=5;z[:,15]-=5
        z[:,27:OBS-K:24]+=7;z[:,39:OBS-K:24]-=7
        self.assertTrue(torch.equal(self.model.affinity(z),self.model.affinity(self.x)))
        self.assertTrue(torch.equal(public_view(z)[0],public_view(self.x)[0]))
    def test_permutation_padding(self):
        x=self.x
        idx=torch.randperm(K)
        p=x.clone()
        p[:,24:OBS-K]=x[:,24:OBS-K].reshape(-1,K,24)[:,idx].flatten(1)
        p[:,-K:]=x[:,-K:][:,idx]
        p[:,24:OBS-K].reshape(-1,K,24)[p[:,-K:]==0]=99
        y=self.model(x)[0]
        predicted=self.model(p)[0]
        torch.testing.assert_close(predicted,torch.cat((y[:,:1],y[:,1:][:,idx]),1),atol=1e-5,rtol=1e-6)
        self.assertTrue((predicted[:,1:][p[:,-7:]==0]==-1e9).all())
    def test_public_agreement(self):
        for n in (4,8):
            features=torch.rand(n,24)
            features[:,12]=torch.arange(n)/2
            for i in range(n):
                x=torch.zeros(1,OBS)
                others=[j for j in reversed(range(n)) if j!=i]
                x[0,:24*n]=features[[i]+others].flatten()
                x[0,OBS-K:OBS-K+n-1]=1
                m=self.model.affinity(x)
                self.assertEqual(m.sum().item(),1)
                self.assertEqual(others[m.argmax().item()],n-1-i)
    def test_ties(self):
        a=torch.tensor([[2.,2.,1.,1.]])
        res=opposite_rank(a,torch.ones_like(a),False)
        self.assertEqual(res.tolist(),[[0.,1.,1.]])
    def test_refusal_and_override(self):
        x=self.x
        model=MatchPolicy(Social('mappo'),'predict')
        with torch.no_grad():
            model.core.last.weight.zero_()
            model.core.last.bias.zero_()
            model.core.last.bias[0]=7
            self.assertTrue((model(x)[0].argmax(-1)==0).all())
            model.core.last.bias[1]=30
            self.assertTrue((model(x)[0].argmax(-1)==1).all())
    def test_physics_and_replay(self):
        for k in ['predict','prior','energy','learn','plain']:
            model=MatchPolicy(Social('hge'),k).eval()
            for n in (4,8):
                for pick in ('normal','sample'):
                    y=episode(model,n,16,23011,'cpu',False,pick)
                    z=evaluate(model,n,16,23011,'cpu',pick)
                    self.assertTrue(torch.equal(y,z[:,:5]))
                    self.assertTrue(torch.equal(z[:,5],z[:,7]+z[:,10]))
                    self.assertTrue((z[:,6]<=z[:,7]).all())
                    self.assertTrue((z[:,4]<=z[:,3]).all())
                    self.assertTrue((z[:,9]<=z[:,4]).all())
if __name__=='__main__':unittest.main()
