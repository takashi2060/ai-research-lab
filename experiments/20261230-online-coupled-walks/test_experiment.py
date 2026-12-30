"""Tests independent of reported primary comparisons."""
import unittest
import itertools
import numpy as np
from experiment import *

class Tests(unittest.TestCase):
    def test_marginal_uniform_all_orders(self):
        perms=np.array(list(itertools.permutations(range(D))))
        for x in perms:
            for y in perms:
                u=np.arange(D)
                v=opposite(np.broadcast_to(x,(D,D)),np.broadcast_to(y,(D,D)),u)
                np.testing.assert_array_equal(np.sort(v),u)
        # Sorted ties also give a permutation.
        self.assertEqual(len(set(opposite(np.ones((D,D)),np.zeros((D,D)),np.arange(D)))),D)
    def test_partial_model_and_full_truth(self):
        nb,dist,targets=graph("modular",24,391)
        start,mask,h=targets["random"]
        q,prob=oracle_scores(nb,mask,h)
        full=model_scores(nb[None],mask,h)[:,0]
        np.testing.assert_allclose(full,q,atol=1e-7,rtol=0)
        unknown=model_scores(np.full((2,len(nb),D),-1,np.int16),mask,h)
        np.testing.assert_array_equal(unknown,np.full(unknown.shape,mask.mean()))
        P=np.eye(len(nb))[nb].mean(1)
        np.testing.assert_allclose(np.linalg.matrix_power(P,h)@mask,prob,atol=1e-12,rtol=0)
    def test_one_step_marginal_exact(self):
        # Full graph of four vertices, four distinct actions, half target.
        nb=np.tile(np.arange(D,dtype=np.int16),(D,1));mask=np.array([0,0,1,1],bool)
        uniforms=np.zeros((1,4,1,2),np.uint8)
        uniforms[0,:,0,0]=np.arange(D)
        q,_=oracle_scores(nb,mask,1)
        _,a,y=simulate_block(nb,0,mask,uniforms,q[:,None])
        self.assertEqual(y[:,:,0].mean(),.5)
        self.assertEqual(y[:,:,1].mean(),.5)
        np.testing.assert_array_equal(y.mean(-1),.5)
    def test_updates_only_observed(self):
        nb,dist,targets=graph("chord",24,43)
        start,mask,h=targets["half"]
        uniforms=np.zeros((2,3,h,2),np.uint8)
        states,actions,y=simulate_block(nb,start,mask,uniforms,None)
        known=np.full((2,len(nb),D),-1,np.int16)
        update_known(known,states,actions)
        for i in range(2):
            visited={(int(states[t,i,j,k]),int(actions[t,i,j,k])) for t in range(h) for j in range(3) for k in range(2)}
            self.assertEqual(visited,set(map(tuple,np.argwhere(known[i]>=0))))
            for a,b in visited:self.assertEqual(known[i,a,b],nb[a,b])
        cnt=np.zeros((h,2,len(nb),D),np.uint16)
        success=np.zeros_like(cnt);update_return(cnt,success,states,actions,y)
        self.assertEqual(cnt.sum(),2*3*h*2)
        self.assertEqual(success.sum(),h*y.sum())
    def test_replay_budget_and_pilot(self):
        nb,dist,targets=graph("ladder",24,901)
        start,mask,h=targets["half"];_,val=oracle_scores(nb,mask,h);p=val[start]
        u=np.random.default_rng(93).integers(D,size=(16,32,h,2),dtype=np.uint8)
        pilots=[]
        for m in METHODS:
            a,z=run_policy(nb,start,mask,h,dist,u,m,p,(32,64),True)
            b,w=run_policy(nb,start,mask,h,dist,u,m,p,(32,64),True)
            for x,j in zip(a,b):
                for k in x:
                    if k!="seconds":
                        self.assertTrue(x[k]==j[k] or (np.isnan(x[k]) and np.isnan(j[k])))
                self.assertEqual(x["transitions"],16*x["budget"]*h)
            np.testing.assert_array_equal(z,w)
            if m not in ("distance","oracle-rank"):
                pilots.append(z[0][0])
        for x in pilots[1:]:np.testing.assert_array_equal(x,pilots[0])

if __name__=="__main__":unittest.main(verbosity=2)
