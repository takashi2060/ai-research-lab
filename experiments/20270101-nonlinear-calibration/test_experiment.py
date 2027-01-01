import unittest
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
import experiment as e

class Tests(unittest.TestCase):
    def test_shapes_roots_endpoints(self):
        for fi in range(4):
            _,_,_,_,worlds=e.cohort(fi,0)
            for p in worlds:
                q=np.linspace(0,1,1001);f=e.curve(p,q)
                self.assertGreaterEqual(f.min(),-1e-10)
                self.assertLessEqual(f.max(),1+1e-10)
                self.assertLessEqual(np.diff(f,axis=1).max(),1e-10)
                self.assertLess(np.max(abs(e.roots(p)-(p*e.coef(e.roots(p)).T).sum(1))),1e-10)
                self.assertTrue(np.allclose(p[:,[0,2]],worlds[0][:,[0,2]]))
    def test_vertices_against_independent_lp(self):
        rng=np.random.default_rng(709)
        _,_,_,_,worlds=e.cohort(0,0)
        for p in worlds[1][:5]:
            lo=np.maximum(0,p-rng.uniform(0,.3,3))
            hi=np.minimum(1,p+rng.uniform(0,.3,3))
            vertices=e.vertices(lo,hi)
            self.assertGreater(len(vertices),0)
            for q in [0,.17,.5,.83,1]:
                c=e.coef(q)
                args=dict(A_ub=e.G[-2:],b_ub=[0,0],bounds=list(zip(lo,hi)),method='highs')
                a=linprog(c,**args);b=linprog(-c,**args)
                self.assertTrue(a.success and b.success)
                self.assertAlmostEqual(a.fun,(vertices@c).min(),places=8)
                self.assertAlmostEqual(-b.fun,(vertices@c).max(),places=8)
    def test_cp_exact_nominal_marginal(self):
        for ns in [(12,0,12),(8,8,8),(6,12,6),(192,0,192)]:
            n=ns[0];alpha=.1/(8*np.count_nonzero(ns))
            for prob in [.02,.1,.23,.5,.91,.98]:
                inside=[]
                for k in range(n+1):
                    counts=np.zeros((e.N,3),int);counts[:,0]=k
                    l,h=e.cp(counts,np.array(ns))
                    inside.append(l[0,0]<=prob<=h[0,0])
                self.assertGreaterEqual(np.sum(binom.pmf(np.arange(n+1),n,prob)[inside])+1e-10,1-alpha)
    def test_twin_identity_and_lower(self):
        seed,_,_,mag,worlds=e.cohort(1,4)
        f,g=e.curve(worlds[1]),e.curve(worlds[2]);x,v=e.twin_lp(f,g)
        self.assertGreater(v,0)
        self.assertAlmostEqual(max(e.err(x,f),e.err(x,g)),v,places=8)
        lower=2*np.sum(x*mag[:,None]*e.Q*(1-e.Q))
        self.assertGreaterEqual(e.err(x,f)+e.err(x,g)+1e-9,lower)
        for B in e.BUDGETS:
            c,n=e.training(seed,worlds[1],B,'endpoint');d,m=e.training(seed,worlds[2],B,'endpoint')
            self.assertTrue(np.array_equal(c,d));self.assertTrue(np.array_equal(n,m))
    def test_interval_bound_random_feasible(self):
        seed,_,_,_,worlds=e.cohort(3,4)
        count,ns=e.training(seed,worlds[2],768,'equal')
        lo,hi=e.cp(count,ns);L,H,_=e.interval(lo,hi)
        rng=np.random.default_rng(230)
        for _ in range(50):
            parameters=[]
            for l,h in zip(lo,hi):
                v=e.vertices(l,h)
                if not len(v):v=e.vertices(np.zeros(3),np.ones(3))
                parameters.append(rng.dirichlet(np.ones(len(v)))@v)
            f=e.curve(np.array(parameters))
            self.assertGreaterEqual(np.min(f-L),-1e-8)
            self.assertGreaterEqual(np.min(H-f),-1e-8)
            x=rng.dirichlet(np.ones(e.K),size=e.N)/e.N
            self.assertLessEqual(e.err(x,f),e.upper(x,L,H)+1e-8)
    def test_frontier_constraints(self):
        seed,_,_,_,worlds=e.cohort(0,3)
        count,ns=e.training(seed,worlds[1],192,'equal')
        p=e.fit(count,ns);point=e.curve(p);L,H,_=e.interval(*e.cp(count,ns))
        P=e.solve(point,point,point);R=e.solve(L,H,point);T=(P+R)/2
        D=(e.Q-e.roots(p)[:,None])**2;limit=np.sum(D*T)
        F=e.solve(L,H,point,D,limit+1e-10)
        self.assertLessEqual(e.upper(F,L,H),e.upper(T,L,H)+1e-8)
        self.assertLessEqual(np.sum(F*D),limit+1e-8)
    def test_budgets_and_seeds(self):
        for B in e.BUDGETS:
            for design in e.DESIGNS:self.assertEqual(sum(e.sizes(B,design))*e.N,B)
        seeds=[e.cohort(fi,r)[0] for fi in range(4) for r in range(12)]
        self.assertEqual(len(set(seeds)),48)
        self.assertFalse(set(seeds)&{s+20_000_000 for s in seeds})
        self.assertFalse(set(s+20_000_000 for s in seeds)&{s+40_000_000+B for s in seeds for B in e.BUDGETS})
        seed,_,_,_,worlds=e.cohort(2,1)
        for design in e.DESIGNS:
            small,_=e.training(seed,worlds[1],192,design);large,_=e.training(seed,worlds[1],768,design)
            self.assertTrue(np.all(small<=large))
    def test_empty_interval_fallback(self):
        lo=np.tile([.1,.9,.3],(e.N,1));hi=np.tile([.2,1.,.4],(e.N,1))
        L,H,n=e.interval(lo,hi)
        self.assertEqual(n,e.N);self.assertTrue(np.allclose(L,0));self.assertTrue(np.allclose(H,1))
if __name__=='__main__':unittest.main(verbosity=2)
