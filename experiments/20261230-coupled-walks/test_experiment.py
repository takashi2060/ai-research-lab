"""Independent checks on exact coupling and implementation."""
import unittest
import numpy as np
from scipy.optimize import linprog
from experiment import *

class Tests(unittest.TestCase):
    def test_permutation_lp(self):
        # Independent continuous optimization over all 16 coupling probabilities.
        rng=np.random.default_rng(76)
        A=np.concatenate((np.repeat(np.eye(D),D,axis=1),np.tile(np.eye(D),(1,D))))
        for _ in range(100):
            C=rng.normal(size=(D,D))
            r=linprog(C.ravel(),A_eq=A,b_eq=np.full(2*D,1/D),bounds=(0,None),method="highs")
            self.assertTrue(r.success)
            self.assertAlmostEqual(r.fun,min(np.mean(C[np.arange(D),p]) for p in PERMS),places=10)
    def test_rank_mapping(self):
        nb,dist,targets=graph("modular",602800)
        rng=np.random.default_rng(55)
        score=rng.normal(size=len(nb))
        mapping=reverse_rank(score,nb)
        self.assertTrue((np.sort(mapping,axis=-1)==np.arange(D)).all())
        for i,j in itertools.product(range(len(nb)),repeat=2):
            c=np.outer(score[nb[i]],score[nb[j]])
            self.assertAlmostEqual(c[np.arange(D),mapping[i,j]].mean(),min(c[np.arange(D),p].mean() for p in PERMS),places=12)
    def test_small_exact(self):
        # K4 including self: uniformly distributed after one step; half-target.
        nb=np.tile(np.arange(4),(4,1))
        dist=np.ones((4,4))-np.eye(4)
        mask=np.array([0,0,1,1],dtype=bool)
        sn,plans=evaluate(nb,dist,mask,1)
        p,q=sn[1]
        self.assertTrue(np.allclose(p,.5))
        self.assertTrue(np.allclose(q["iid"],.25))
        self.assertTrue(np.allclose(q["optimal"],0))
        for m,plan in plans.items():
            joint=forward(nb,0,1,plan)
            self.assertTrue(np.allclose(joint.sum(0),.25))
            self.assertTrue(np.allclose(joint.sum(1),.25))
            self.assertAlmostEqual(joint[np.ix_(mask,mask)].sum(),q[m][0,0])
    def test_full_state_bounds(self):
        nb,dist,targets=graph("chord",602703)
        start,mask=targets["random"]
        sn,plans=evaluate(nb,dist,mask,16)
        for h,(p,q) in sn.items():
            bound=np.maximum(0,p[:,None]+p[None,:]-1)
            for m in METHODS:
                self.assertTrue((q[m]>=bound-1e-12).all())
                self.assertTrue((q[m]<=np.minimum(p[:,None],p[None,:])+1e-12).all())
                self.assertTrue((q["optimal"]<=q[m]+1e-12).all())
            for m,plan in plans.items():
                for step in plan[:h]:
                    self.assertTrue((np.sort(step,axis=-1)==np.arange(D)).all())

if __name__=="__main__": unittest.main(verbosity=2)
