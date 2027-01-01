import itertools
import unittest
from fractions import Fraction as F
import numpy as np
from scipy.stats import binom,beta
from experiment import (distribution,endpoints,fixedpoints,model,brier_cost,rational_model,
                        rational_grid,certificate,optimize,bound_value,resolution,metrics,
                        fit,cp_intervals,learn_grid,evaluation_stream,evaluate_sample)

class Tests(unittest.TestCase):
    def test_weighted_transform_arbitrary_policy(self):
        _,ti,ls=distribution(0,12);th=ti/1000;ep=endpoints(th,ls[1]/1000)
        q=np.linspace(0,1,9);z=fixedpoints(ep);b=1+ep[:,0]-ep[:,1];B=b.mean()
        x=np.random.default_rng(203).dirichlet(np.ones(9),size=8)/8
        y=x*b[:,None]/B
        r=model(ep,q)-q
        np.testing.assert_allclose((x*r).sum(0),B*(y*(z[:,None]-q)).sum(0),atol=1e-14)
        np.testing.assert_allclose(y.sum(1),b/(8*B),atol=1e-14)

    def test_weighted_certificate_counterexample(self):
        z=[F(1,5),F(4,5)];q=[F(1,2)]
        self.assertTrue(certificate(z,[F(1,2)]*2,q)[0])
        self.assertFalse(certificate(z,[F(1,5),F(4,5)],q)[0])
        v=np.array([float(a) for a in z])[:,None]-.5
        _,e=optimize(v,v,weights=np.array([.2,.8]))
        self.assertAlmostEqual(e,.18,places=13)

    def test_certificate_constructive_random_weighted(self):
        rng=np.random.default_rng(91)
        for k in range(50):
            z=[F(int(x),100) for x in rng.integers(1,100,5)]
            ww=[int(x) for x in rng.integers(1,21,5)];w=[F(x,sum(ww)) for x in ww]
            q=[F(j,8) for j in range(9)]
            ok,y,_,_=certificate(z,w,q)
            zz=np.array([float(x) for x in z]);qq=np.array([float(x) for x in q])
            _,opt=optimize(zz[:,None]-qq,zz[:,None]-qq,weights=np.array([float(x) for x in w]))
            self.assertEqual(ok,opt<=1e-8)
            if ok:
                self.assertTrue(all(sum(y[i])==w[i] for i in range(5)))
                self.assertTrue(all(sum(y[i][j]*(z[i]-q[j]) for i in range(5))==0 for j in range(9)))

    def test_true_fixedpoint_grid(self):
        th=np.array([.13,.34,.74,.9]);ep=endpoints(th,np.array([.2,.8,.4,.9]))
        q=np.sort(fixedpoints(ep));f=model(ep,q);r=f-q
        x,opt=optimize(r,r,brier_cost(f,q))
        self.assertLess(opt,1e-10)
        met=metrics(x,th,ep,q)
        # Individually calibrated mapping exists, Brier secondary need not maximize Rz in heterogeneous model.
        perm=np.argmin(abs(fixedpoints(ep)[:,None]-q),axis=1)
        y=np.zeros_like(x);y[np.arange(len(th)),perm]=1/len(th)
        self.assertLess(metrics(y,th,ep,q)["ece"],1e-14)
        self.assertAlmostEqual(metrics(y,th,ep,q)["r_z"],1.,places=12)

    def test_robust_interval_upper_enumeration(self):
        ep=np.array([[.75,.20],[.85,.55]])
        lo=ep-.10;hi=ep+.10;q=np.array([.35,.5,.65])
        r=model(ep,q)-q;lr=model(lo,q)-q;hr=model(hi,q)-q
        p,_=optimize(r,r,brier_cost(model(ep,q),q))
        x,opt=optimize(lr,hr,brier_cost(model(ep,q),q))
        self.assertLessEqual(bound_value(x,lr,hr),bound_value(p,lr,hr)+1e-8)
        for bits in itertools.product((0,1),repeat=4):
            end=np.where(np.asarray(bits).reshape(2,2),hi,lo)
            rr=model(end,q)-q
            self.assertLessEqual(bound_value(x,rr,rr),bound_value(x,lr,hr)+1e-12)

    def test_exact_cp_nominal_tail(self):
        # Univariate exact coverage by direct enumeration of Binomial outcomes.
        for n in (8,32,128):
            k=np.arange(n+1);tail=.10/32
            lo=np.where(k==0,0,beta.ppf(tail,k,n-k+1))
            hi=np.where(k==n,1,beta.ppf(1-tail,k+1,n-k))
            for p in np.linspace(0,1,51):
                covered=(p>=lo-1e-13)&(p<=hi+1e-13)
                self.assertGreaterEqual(binom.pmf(k,n,p)[covered].sum(),1-.1/16-1e-12)

    def test_fit_and_interval_grid(self):
        n=8
        counts=np.array([[0,8],[8,0],[4,5],[6,2],[1,0],[7,5],[4,4],[1,1]])
        hat,lo,hi,inverse,fallback=fit(counts,n)
        self.assertEqual(inverse,2)
        self.assertEqual(fallback,0)  # At n=8 even the extreme CP intervals overlap.
        _,_,_,_,fallback32=fit(counts*4,n*4)
        self.assertGreaterEqual(fallback32,1)
        self.assertTrue(np.all(hat[:,0]>=hat[:,1]))
        self.assertTrue(np.all(lo<=hi))
        true=(lo+hi)/2;z=fixedpoints(true)
        q=learn_grid("interval",hat,lo,hi)
        self.assertLessEqual(q[0],z.min()+1e-12)
        self.assertGreaterEqual(q[-1],z.max()-1e-12)

    def test_holdout_reproducible(self):
        _,ti,ls=distribution(1,0);ep=endpoints(ti/1000,ls[1]/1000)
        q=np.linspace(.2,.8,9);f=model(ep,q);r=f-q;x,_=optimize(r,r,brier_cost(f,q))
        stream=evaluation_stream(13)
        self.assertEqual(evaluate_sample(x,ep,q,stream),evaluate_sample(x,ep,q,evaluation_stream(13)))
        self.assertFalse(np.array_equal(stream[1],evaluation_stream(14)[1]))

if __name__=="__main__":unittest.main(verbosity=2)
