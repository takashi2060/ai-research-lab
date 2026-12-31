import unittest
import itertools
import numpy as np
from experiment import (conditional_sample,verify_marginals,graph,oracle_q,exact_scores,
                        scores_from_known,simulate,run,MODES)

class Verify(unittest.TestCase):
    def test_all_conditional_marginals(self):
        verify_marginals()

    def test_rearrangement_all_orders(self):
        rng=np.random.default_rng(441)
        u=np.arange(80)
        for k in (3,10):
            for a,b in itertools.product(range(4),repeat=2):
                v,w=rng.normal(size=(2,4))
                ox=np.argsort(v);oy=np.argsort(w)
                sx=conditional_sample(np.full(80,a),u,np.broadcast_to(ox,(80,4)),k)
                sy=conditional_sample(np.full(80,b),79-u,np.broadcast_to(oy,(80,4)),k)
                optimum=(v[sx]*w[sy]).mean()
                # Enumerate all CDF orders on the second side, both orientations.
                for perm in itertools.permutations(range(4)):
                    for u1 in (u,79-u):
                        z=conditional_sample(np.full(80,b),u1,np.broadcast_to(perm,(80,4)),k)
                        self.assertLessEqual(optimum,(v[sx]*w[z]).mean()+1e-12)
                self.assertAlmostEqual(v[sx].mean(),(1-k/20)*v[a]+k/20*v.mean())
                self.assertAlmostEqual(w[sy].mean(),(1-k/20)*w[b]+k/20*w.mean())

    def test_known_model_no_unobserved_leakage(self):
        nb,targets=graph("modular",24,15)
        _,mask,h=targets["half"]
        known=np.full((2,24,4),-1,np.int16)
        known[0,0,1]=nb[0,1]
        scores=scores_from_known(known,mask,h)
        expected=np.full(known.shape,mask.mean());expected[0,0,1]=mask[nb[0,1]]
        np.testing.assert_allclose(scores[-1],expected,atol=1e-7)
        # Full observation exactly recovers continuation values on both replicas.
        np.testing.assert_allclose(scores_from_known(np.broadcast_to(nb,(2,24,4)),mask,h),
                                   np.broadcast_to(exact_scores(nb,mask,h)[:,None],(h,2,24,4)),atol=1e-7)

    def test_oracle_cv_theory(self):
        # Exact dynamic evaluation of expected squared transition residual.
        nb,targets=graph("chord",24,11)
        start,mask,h=targets["random"]
        os=exact_scores(nb,mask,h)
        for delta in (.15,.5):
            oq,val=oracle_q(nb,mask,h,delta)
            P=np.eye(len(nb))[nb].mean(1); dist=np.eye(len(nb))[start]
            tot=0.
            for t in range(h):
                variance=(1-delta)*os[t]**2+delta*(os[t]**2).mean(-1,keepdims=True)-oq[t]**2
                tot+=dist@variance.mean(-1)
                dist=dist@P
            p=val[start]
            self.assertAlmostEqual(tot/(p*(1-p)),2*delta-delta**2,places=13)

    def test_simulated_pilot_and_reproducibility(self):
        nb,targets=graph("ladder",24,12)
        start,mask,h=targets["half"]
        delta=.5;oq,val=oracle_q(nb,mask,h,delta);os=exact_scores(nb,mask,h)
        rng=np.random.default_rng(19);shape=(8,64,h,2)
        a=rng.integers(4,size=shape,dtype=np.uint8);u=rng.integers(80,size=shape,dtype=np.uint8)
        pilot=None
        for mode in MODES:
            result,states=run(nb,start,mask,h,delta,a,u,mode,val[start],oq,os,budgets=(64,128))
            if pilot is not None:np.testing.assert_array_equal(states,pilot)
            pilot=states
            repeat,_=run(nb,start,mask,h,delta,a,u,mode,val[start],oq,os,budgets=(64,128))
            for x,y in zip(result,repeat):
                self.assertEqual({k:v for k,v in x.items() if k!="seconds"},{k:v for k,v in y.items() if k!="seconds"})
            self.assertEqual(result[-1]["transitions"],8*128*h)
            self.assertEqual(result[0]["ratio"],result[1]["ratio"])

if __name__=="__main__":unittest.main(verbosity=2)
