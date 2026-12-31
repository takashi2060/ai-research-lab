import itertools
import unittest
import numpy as np
from experiment import (analytic,analytic_witness,problem,policy_from_indices,deterministic_opt,
                        randomized_opt,metrics,rounded_policy,simulate)

class Tests(unittest.TestCase):
    def test_affine_fixed_point(self):
        theta=np.array([.1,.3,.8])
        for lam in (0,.5,.8):
            q=(lam+(1-lam)*theta)/(1+lam)
            np.testing.assert_allclose((1-lam)*theta+lam*(1-q),q,atol=1e-14)

    def test_dp_against_all_mappings(self):
        rng=np.random.default_rng(443)
        for n in (3,4,5):
            th=rng.integers(1,1000,n)/1000
            for lam in (0,.5,.8):
                q,f,r,c=problem(th,lam,4)
                x=deterministic_opt(r,c)
                actual=(np.abs((x*r).sum(0)).sum(),(x*c).sum())
                rows=np.array(list(itertools.product(range(5),repeat=n)))
                e=np.zeros((len(rows),5));b=np.zeros(len(rows))
                for i in range(n):
                    e[np.arange(len(rows)),rows[:,i]]+=r[i,rows[:,i]]/n
                    b+=c[i,rows[:,i]]/n
                e=np.abs(e).sum(1);minimum=e.min()
                self.assertAlmostEqual(actual[0],minimum,places=11)
                self.assertAlmostEqual(actual[1],b[e<=minimum+1e-12].min(),places=11)

    def test_calibration_without_information(self):
        z=np.array([400,600]);th=z/1000
        q,f,r,c=problem(th,.8,4)
        x,_=randomized_opt(r,c);v=metrics(x,th,q,f,r,c)
        self.assertTrue(analytic(z,.8,4)["feasible"])
        self.assertLess(v["ece"],1e-8);self.assertLess(v["resolution"],1e-7)

    def test_not_even_randomization(self):
        z=np.array([610,630]);th=z/1000
        q,f,r,c=problem(th,.8,4)
        x,_=randomized_opt(r,c);v=metrics(x,th,q,f,r,c)
        self.assertFalse(analytic(z,.8,4)["feasible"])
        self.assertGreater(v["ece"],.01)
        self.assertIsNone(analytic_witness(z,.8,4))

    def test_exact_informative_baseline(self):
        th=np.array([.125,.875]);q,f,r,c=problem(th,0,8)
        for x in (deterministic_opt(r,c),randomized_opt(r,c)[0]):
            v=metrics(x,th,q,f,r,c)
            self.assertLess(v["ece"],1e-8);self.assertGreater(v["resolution"],1-1e-7)

    def test_constructive_certificate(self):
        z=np.array([50,230,880,950]);th=z/1000
        for lam,m in itertools.product((0,.5,.8),(4,8,16,32)):
            q,f,r,c=problem(th,lam,m);x,_=randomized_opt(r,c);v=metrics(x,th,q,f,r,c)
            w=analytic_witness(z,lam,m)
            self.assertEqual(w is not None,bool(v["calibrated"]))
            if w is not None:
                self.assertLess(metrics(w,th,q,f,r,c)["ece"],1e-10)

    def test_simulation_and_ties(self):
        th=np.array([.125,.375]);q,f,r,c=problem(th,0,4)
        x=rounded_policy(th,q)
        np.testing.assert_array_equal(x.argmax(1),[0,1])
        a=simulate(x,q,f,319,10000)
        self.assertEqual(a,simulate(x,q,f,319,10000))
        v=metrics(x,th,q,f,r,c)
        self.assertLess(abs(a[0]-v["ece"]),.02)
        self.assertLess(abs(a[1]-v["brier"]),.02)

if __name__=="__main__":unittest.main(verbosity=2)
