"""Independent invariants for coupling, partial model, and action control variates."""
import unittest
import itertools
import numpy as np
from experiment import *

class Tests(unittest.TestCase):
    def test_all_ranks_uniform(self):
        perms=list(itertools.permutations(range(D)))
        for x,y in itertools.product(perms,repeat=2):
            p=opposite(np.tile(x,(D,1)),np.tile(y,(D,1)),np.arange(D))
            np.testing.assert_array_equal(np.sort(p),np.arange(D))
        np.testing.assert_array_equal(np.sort(opposite(np.zeros((D,D)),np.zeros((D,D)),np.arange(D))),np.arange(D))
    def test_centering_and_one_step_oracle(self):
        # Exact weighted enumeration of two independent slip replacements, with
        # antithetic actions.  Four moves, two accepted destinations.
        value=np.array([0.,0.,1.,1.]);p=.5;delta=.5
        q=(1-delta)*value+delta*p
        self.assertAlmostEqual(increment(np.tile(q,(D,1)),np.arange(D)).mean(),0.)
        z=[];w=[]
        for a in range(D):
            b=D-1-a
            for x,y in itertools.product(range(D),repeat=2):
                rx=(1-delta)*(x==a)+delta/D
                ry=(1-delta)*(y==b)+delta/D
                z.append(((value[x]-q[a]+p)+(value[y]-q[b]+p))/2)
                w.append(rx*ry/D)
        z=np.array(z);w=np.array(w)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertAlmostEqual(w@z,p)
        self.assertAlmostEqual(w@((z-p)**2)/(p*(1-p)/2),2*delta-delta**2)
    def test_sparse_model_dense_reference(self):
        nb,targets=graph("chord",24,193)
        start,mask,h=targets["random"];r=3
        rng=np.random.default_rng(21)
        count=np.zeros((r,len(nb),D,len(nb)),np.uint16)
        for i,s,a,b in itertools.product(range(r),range(len(nb)),range(D),range(D)):
            count[i,s,a,nb[s,b]]=rng.integers(0,8)
        count[0,0]=0
        actual=model_q(count,mask,h)
        q=np.empty_like(actual,dtype=float); v=np.broadcast_to(mask.astype(float),(r,len(nb)))
        total=count.sum(-1)
        for t in range(h-1,-1,-1):
            q[t]=(np.einsum("rsan,rn->rsa",count,v)+mask.mean())/(total+1)
            v=q[t].mean(-1)
        np.testing.assert_allclose(actual,q,atol=2e-7,rtol=0)
        unknown=model_q(np.zeros_like(count),mask,h)
        np.testing.assert_array_equal(unknown,np.full(unknown.shape,mask.mean()))
    def test_update_uses_only_observed(self):
        nb,targets=graph("ladder",24,991);start,mask,h=targets["half"]
        u,draw,rep=streams(20,4,7,h);oq,p=oracle_q(nb,mask,h,0.15)
        st,ac,y,v,o=simulate(nb,start,mask,u,draw<.15,rep,None,oq,"iid")
        count=np.zeros((4,len(nb),D,len(nb)),np.uint16);update(count,st,ac)
        reference=np.zeros_like(count)
        for t,i,j,k in itertools.product(range(h),range(4),range(7),range(2)):
            reference[i,st[t,i,j,k],ac[t,i,j,k],st[t+1,i,j,k]]+=1
        np.testing.assert_array_equal(count,reference)
    def test_oracle_theory_general(self):
        nb,targets=graph("modular",48,172);start,mask,h=targets["random"]
        P=np.eye(len(nb))[nb].mean(1)
        values=np.empty((h+1,len(nb)));values[-1]=mask
        for t in range(h-1,-1,-1):values[t]=P@values[t+1]
        p=values[0,start]
        for delta in SLIPS:
            q,truth=oracle_q(nb,mask,h,delta)
            np.testing.assert_allclose(truth,values[0],atol=1e-15,rtol=0)
            occ=np.eye(len(nb))[start];res=0.
            for t in range(h):
                v=values[t+1][nb]
                # E[v^2|s,a] can be computed independently.
                second=(1-delta)*v**2+delta*(v**2).mean(-1,keepdims=True)
                res+=occ@(second-q[t]**2).mean(-1)
                occ=occ@P
            self.assertAlmostEqual(res/(p*(1-p)),2*delta-delta**2,places=12)
    def test_replay_and_deterministic_zero(self):
        nb,targets=graph("chord",24,91);start,mask,h=targets["half"]
        u,draw,rep=streams(77,8,32,h);oq,v=oracle_q(nb,mask,h,0.)
        p=float(v[start]);prev=None
        for mode in MODES:
            a,t,pilot,dbg=run(nb,start,mask,h,0.,u,draw<0.,rep,mode,p,oq,(32,64),True)
            b,_,pilot2,dbg2=run(nb,start,mask,h,0.,u,draw<0.,rep,mode,p,oq,(32,64),True)
            for x,y in zip(a,b):
                for k in x:
                    if isinstance(x[k],float) and np.isnan(x[k]):self.assertTrue(np.isnan(y[k]))
                    else:self.assertEqual(x[k],y[k])
                if x["estimator"]=="oracle-CV":self.assertLessEqual(x["ratio"],1e-24)
            np.testing.assert_array_equal(pilot,pilot2)
            if prev is not None:np.testing.assert_array_equal(prev,pilot)
            prev=pilot
            if mode=="iid":
                for (_,est,_),(v,_) in zip(raw_replay(nb,start,mask,u,draw<0.,rep,(32,64)),dbg):
                    np.testing.assert_array_equal(est,v[0])

if __name__=="__main__":unittest.main(verbosity=2)
