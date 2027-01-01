import csv
import unittest
import numpy as np
from experiment import (ROOT, endpoints,fixedpoints,model,brier_cost,optimize,bound_value,resolution)
from supplement import frontier

class FrontierTests(unittest.TestCase):
    def test_frontier_vs_discretized_brute_force(self):
        ep=np.array([[.78,.22],[.72,.48]])
        lo=ep-.07;hi=ep+.07;q=np.array([.4,.65])
        f=model(ep,q);r=f-q;lr=model(lo,q)-q;hr=model(hi,q)-q
        p,_=optimize(r,r,brier_cost(f,q));rob,_=optimize(lr,hr,brier_cost(f,q))
        z=fixedpoints(ep);b=1+ep[:,0]-ep[:,1];d=b[:,None]/b.mean()*(q-z[:,None])**2
        mix=(p+rob)/2;cap=float((mix*d).sum())
        x=frontier(lr,hr,brier_cost(f,q),d,cap)
        obj=bound_value(x,lr,hr)
        self.assertLessEqual(obj,bound_value(mix,lr,hr)+1e-8)
        self.assertLessEqual((x*d).sum(),cap+1e-8)
        # All 101^2 two-context policies at step .01, no LP.
        a,c=np.meshgrid(np.linspace(0,.5,101),np.linspace(0,.5,101))
        xx=np.stack((np.stack((a,.5-a),-1),np.stack((c,.5-c),-1)),-2)
        valid=(xx*d).sum((-2,-1))<=cap+1e-12
        self.assertTrue(valid.any())
        u=np.maximum((xx*hr).sum(-2),-(xx*lr).sum(-2)).sum(-1)
        self.assertLessEqual(obj,u[valid].min()+1e-8)

    def test_distortion_identity_under_weighted_calibration(self):
        th=np.array([.13,.34,.74,.9]);ep=endpoints(th,np.array([.2,.8,.4,.9]))
        b=1+ep[:,0]-ep[:,1];z=fixedpoints(ep);w=b/b.sum()
        q=np.array([np.dot(w[:2],z[:2])/w[:2].sum(),np.dot(w[2:],z[2:])/w[2:].sum()])
        x=np.array([[.25,0],[.25,0],[0,.25],[0,.25]])
        r=model(ep,q)-q
        self.assertLess(bound_value(x,r,r),1e-14)
        y=x*b[:,None]/b.mean()
        D=(y*(z[:,None]-q)**2).sum()
        var=np.dot(w,(z-np.dot(w,z))**2)
        self.assertAlmostEqual(D,var*(1-resolution(y,z)),places=13)

    def test_seed_and_nested_budget_audit(self):
        with (ROOT/"training_counts.csv").open() as f:a=list(csv.DictReader(f))
        with (ROOT/"frontier_counts.csv").open() as f:b=list(csv.DictReader(f))
        self.assertEqual(len(a),576);self.assertEqual(len(b),576)
        self.assertFalse({r["seed"] for r in a}&{r["seed"] for r in b})
        all_rows=a+b
        self.assertFalse({r["train_seed"] for r in all_rows}&{r["eval_seed"] for r in all_rows})
        self.assertEqual(len({r["eval_seed"] for r in all_rows}),len(all_rows))
        groups={}
        for r in all_rows:groups.setdefault((r["seed"],r["pattern"]),[]).append(r)
        for rows in groups.values():
            r=sorted(rows,key=lambda x:int(x["budget"]))
            counts=np.array([[int(v[f"c{j}_{i}"]) for j in (0,1) for i in range(8)] for v in r])
            budgets=np.array([int(v["budget"])//16 for v in r])
            self.assertTrue(np.all((counts>=0)&(counts<=budgets[:,None])))
            self.assertTrue(np.all((np.diff(counts,axis=0)>=0)&(np.diff(counts,axis=0)<=np.diff(budgets)[:,None])))

if __name__=="__main__":unittest.main(verbosity=2)
