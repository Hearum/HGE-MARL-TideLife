"""Audit that scoring uses public features only and matches explicit joint decisions."""
import unittest,torch,sys
from mixed_env import *
from mixed_joint import catalogue,subset_catalogue,TeamValue,ParcelValue,edges,canonical
from mixed_eval import tape,load_model,local_choice
from pathlib import Path
torch.set_num_threads(1)
class Tests(unittest.TestCase):
    def test_student_has_no_access_to_future(self):
        from mixed_direct import Pointer
        model=Pointer().eval()
        for n in [4,6,8]:
            d=n//2
            public=tide(n,1,441,'cpu',variable=True)['public']
            x,order=canonical(public)
            y=torch.randint(n,(len(x),d))
            steps=torch.arange(d)
            full=model(x,y,steps)
            for i in range(d):
                y2=y.clone()
                y2[:,i:]=(y2[:,i:]+1)%n
                torch.testing.assert_close(model(x,y2,steps)[:,:i+1],full[:,:i+1])
            plan=model.plan(public)
            selected=order.argsort(1).gather(1,plan.gather(1,order[:,:d]))
            self.assertTrue(torch.equal(model(x,selected,steps).argmax(-1),selected))
    def test_full_action_set(self):
        for n in [4,6,8]:
            d=n//2
            code,mat=catalogue(n,'cpu')
            self.assertEqual(len(code),n**d)
            self.assertEqual(code.unique(dim=0).shape[0],n**d)
            amounts,costs=counts(code,n)
            self.assertTrue(torch.equal(amounts.sum(1),costs.sum(1)))
            self.assertEqual(amounts.max().item(),d)
            self.assertTrue((costs.sum(1)==0).any())
    def test_correct_aggregate(self):
        for n in (4,6,8):
            for variable in (False,True):
                w=tide(n,2,123,'cpu',variable=variable)
                public=w['public'][:1]
                model=(ParcelValue if variable else TeamValue)('joint_hge')
                plans,mat=model.choices(n,'cpu')
                state,order=canonical(public)
                table_score=(model.table(state).flatten(1)@mat).squeeze(0)/n
                a=edges(plans,n) if variable else torch.stack(counts(plans,n),2)
                direct=model(state.expand(len(plans),-1,-1),a)
                torch.testing.assert_close(direct,table_score,atol=5e-6,rtol=1e-5)
                best=model.plan(public)
                actual=edges(best,n) if variable else torch.stack(counts(best,n),2)
                torch.testing.assert_close(model(public,actual),direct.amax().view(1),atol=5e-6,rtol=1e-5)
    def test_unlabeled_observation(self):
        for variable in (True,False):
            w=tide(8,3,489,'cpu',variable=variable)
            public=w['public']
            self.assertTrue((public[:,:,[3,15]]==0).all())
            self.assertTrue((w['x'][:,:,39:192:24]==0).all())
            # Each donor reconstructs exactly the same roster from its own x alone.
            for i in range(4):
                roster=w['x'][:,i,:192].reshape(-1,8,24).clone()
                roster[:,:,3]=0;roster[:,:,15]=0
                self.assertTrue(torch.equal(canonical(roster)[0],canonical(public)[0]))
    def test_switch_tape(self):
        for variable in (True,False):
            w,_=tape('switch',8,[0,1,2,3],0,variable,'cpu')
            for k in ('parcel','perm','need'):
                z=w[k].reshape(64,4,-1)
                self.assertTrue(torch.equal(z,z[:,:1].expand_as(z)))
            z=w['pre'].sum(1).reshape(64,4)
            torch.testing.assert_close(z,z[:,:1].expand_as(z),atol=5e-6,rtol=0.)
            z=(w['need']>=w['pre']).sum(1).reshape(64,4)
            self.assertTrue((z==torch.tensor([4,1,2,3])).all())
    def test_feasible_and_local_actions(self):
        for variable in (True,False):
            for n in (4,6,8):
                w=tide(n,1,494,'cpu',variable=variable)
                plans=catalogue(n,'cpu')[0]
                v={k:t.repeat_interleave(len(plans),0) if isinstance(t,torch.Tensor) and k in ('need','pre','parcel') else t for k,t in w.items()}
                outcomes=settle(v,plans.repeat(T,1))[0].view(T,-1)
                self.assertTrue((outcomes.max(1).values==1).all())
                self.assertTrue((outcomes.min(1).values<1).all())
                for a in range(n):
                    take=torch.full((T,n//2),a,dtype=torch.long)
                    target=to_target(w,take)
                    self.assertTrue(((target==torch.arange(n//2))==(a==0)).all())
    def test_shuffled_roster(self):
        for variable in (True,False):
            w=tide(8,2,231,'cpu',variable=variable)
            model=(ParcelValue if variable else TeamValue)('joint_hge')
            ids=torch.tensor([3,1,0,2,5,6,4,7])
            first=model.plan(w['public'])
            second=model.plan(w['public'][:,ids])
            self.assertTrue(torch.equal(first[:,ids[:4]],ids[second]))
if __name__=='__main__':unittest.main()
