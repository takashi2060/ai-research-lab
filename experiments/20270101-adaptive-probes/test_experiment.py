import unittest
import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
import experiment as e
class Tests(unittest.TestCase):
    def test_shapes(self):
        for fi in range(4):
            _,_,worlds=e.cohort(fi,0)
            for p in worlds:
                vals=e.curve(p,np.linspace(0,1,1001));z=e.roots(p)
                self.assertGreaterEqual(vals.min(),0);self.assertLessEqual(vals.max(),1)
                self.assertLessEqual(np.diff(vals,axis=1).max(),1e-10)
                self.assertLess(np.max(abs((p*e.basis(z)).sum(1)-z)),1e-10)
    def test_twin_probes(self):
        seed,_,worlds=e.cohort(2,2)
        for B in e.BUDGETS:
            a=e.training(seed,worlds[0],B,'three')
            for world in worlds[3:5]:
                b=e.training(seed,world,B,'three')
                self.assertTrue(all(np.array_equal(x,y) for x,y in zip(a,b)))
    def test_budget_and_split(self):
        seed,_,worlds=e.cohort(1,1)
        for B in e.BUDGETS:
            for design in e.DESIGNS:
                pc,pn,mc,mn=e.training(seed,worlds[4],B,design)
                self.assertEqual((pn+mn).sum(),B)
                self.assertTrue(np.all((pn+mn).sum(1)==B//8))
                self.assertTrue(np.all(pc<=pn) and np.all(mc<=mn))
                if design not in ('three','five'):
                    self.assertEqual(pn.sum(),B//4)
                    self.assertTrue(np.all(mn>0))
    def test_design_objectives(self):
        self.assertEqual(len(e.WEIGHTS),126)
        p=np.array([.8,.65,.5,.4,.1]);z=.42
        for kind in ('shape','root'):
            w=e.choose_weights(p,z,kind)
            def objective(ww):
                m=np.zeros((4,4))
                for q,weight,prob in zip(e.PROBES,ww,p):
                    v=e.basis(q);m+=weight*np.outer(v,v)/(prob*(1-prob))
                inv=np.linalg.inv(m)
                if kind=='shape':return inv[3,3]+.25*inv[2,2]
                return np.mean([e.basis(q)@inv@e.basis(q) for q in [z-.1,z,z+.1]])
            self.assertAlmostEqual(objective(w),min(map(objective,e.WEIGHTS)),places=8)
    def test_shape_fit(self):
        raw=np.array([[.1,.9,.8,.5],[.7,.3,.9,-.6]])
        b=e.safe_shape(raw)
        self.assertTrue(np.all(b[:,0]>=b[:,1]))
        self.assertTrue(np.all(np.abs(b[:,2:]).sum(1)<=b[:,0]-b[:,1]+1e-12))
        # Exact probability-rate WLS recovers known cubic coefficients before shape projection.
        a=np.array([[.8,.2,.1,.2]]*8);n=np.full((8,5),10000);c=np.round(e.curve(a,e.PROBES)*n).astype(int)
        self.assertLess(np.max(abs(e.raw_fit(c,n,3)[0]-a)),.001)
    def test_vertices_independent_lp(self):
        _,_,worlds=e.cohort(0,2);b=worlds[4]
        f=e.curve(b,e.PROBES)
        for i in range(4):
            lo=np.maximum(0,f[i]-.09);hi=np.minimum(1,f[i]+.11)
            v=e.vertices(lo,hi);self.assertGreater(len(v),0)
            rhs=np.r_[1.,0.,0.,0.,0.,0.,hi,-lo]
            for q in [0,.17,.5,.83,1]:
                c=e.basis(q)
                a=linprog(c,A_ub=e.G,b_ub=rhs,bounds=[(None,None)]*4,method='highs')
                b=linprog(-c,A_ub=e.G,b_ub=rhs,bounds=[(None,None)]*4,method='highs')
                self.assertTrue(a.success and b.success)
                self.assertAlmostEqual(a.fun,(v@c).min(),places=8)
                self.assertAlmostEqual(-b.fun,(v@c).max(),places=8)
    def test_conditional_cp(self):
        # Exact probability coverage for several possible stage-2 counts; no dependence on pilot sample.
        for n in [5,9,18,57,144]:
            for p in [.02,.1,.37,.5,.91,.98]:
                covered=[]
                for k in range(n+1):
                    c=np.full((8,5),k);nn=np.full((8,5),n)
                    l,h=e.cp(c,nn)
                    covered.append(l[0,0]<=p<=h[0,0])
                self.assertGreaterEqual(binom.pmf(np.arange(n+1),n,p)[covered].sum()+1e-10,1-.1/40)
    def test_bounds_and_frontier(self):
        seed,_,worlds=e.cohort(3,2);p=worlds[5]
        pc,pn,mc,mn=e.training(seed,p,1920,'adapt-root')
        point=e.curve(e.safe_shape(e.raw_fit(pc+mc,pn+mn,3)[0]))
        lo,hi=e.cp(mc,mn);L,H,fb=e.interval(lo,hi)
        PP=e.solve(point,point,point);RR=e.solve(L,H,point);T=(PP+RR)/2
        D=(e.Q-e.roots(e.safe_shape(e.raw_fit(pc+mc,pn+mn,3)[0]))[:,None])**2
        limit=np.sum(T*D);F=e.solve(L,H,point,D,limit+1e-10)
        self.assertLessEqual(e.upper(F,L,H),e.upper(T,L,H)+1e-8)
        self.assertLessEqual(np.sum(F*D),limit+1e-8)
        rng=np.random.default_rng(73)
        for _ in range(20):
            pars=[]
            for l,h in zip(lo,hi):
                v=e.vertices(l,h)
                if not len(v):v=e.vertices(np.zeros(5),np.ones(5))
                pars.append(rng.dirichlet(np.ones(len(v)))@v)
            f=e.curve(np.array(pars))
            self.assertLessEqual(e.err(F,f),e.upper(F,L,H)+1e-8)
    def test_fallback(self):
        lo=np.tile([.1,.2,.8,.9,.9],(8,1));hi=lo+.05
        L,H,fb=e.interval(lo,hi)
        self.assertEqual(fb,8);self.assertTrue(np.allclose(L,0) and np.allclose(H,1))
if __name__=='__main__':unittest.main(verbosity=2)
