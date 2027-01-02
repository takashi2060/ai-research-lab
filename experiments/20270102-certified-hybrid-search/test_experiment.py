"""Deterministic invariant and pruning checks (standard library only)."""
import unittest
from experiment import *

class TestSearch(unittest.TestCase):
    def test_bound_exhaustive(self):
        # All 4-tuples of signatures in GF(2)^2, plus the relation generator.
        for s in itertools.product(range(4),repeat=4):
            rel=[1<<i for i,x in enumerate(s) if not x]
            rel += [(1<<i)|(1<<j) for i,j in itertools.combinations(range(4),2) if s[i]==s[j]]
            self.assertEqual(q_obs(s),rank(rel,4))
            self.assertLessEqual(q_obs(s),d_obs(s,2))

    def test_row_column_rank(self):
        for n in (12,48,96,192):
            g=encode(n,layers(n,4,7,'fresh','test')); cc=output_columns(g,n//2)
            for mask in all_burst(n,n//3):
                self.assertEqual(d_obs(obs(cc,keep(n,mask)),n),n//2-rank([g[i] for i in range(n) if not mask>>i&1],n//2))

    def test_exact_prune(self):
        rr=random.Random(3)
        for _ in range(1000):
            n=8; cols=[rr.randrange(256) for i in range(4)]
            keeps=[rr.randrange(256) for i in range(6)]
            inc=[rr.randrange(5) for i in keeps]
            weight=sum(c.bit_count() for c in cols)
            key=objective(inc,rr.randrange(33))
            defs=full(n,cols,keeps,Cost())
            for q in (False,True):
                result=screen(n,cols,keeps,Cost(),inc,key,weight,q)
                self.assertEqual(result,defs if objective(defs,weight)>key else None)

    def test_search_equal(self):
        for n in (12,48,96):
            tr=train_masks(n,19); props=proposal_list(n,4,19,48)
            for origin in ('periodic','fresh'):
                bas=layers(n,4,19,origin,'test')
                state,res=search(n,bas,tr,props,'rank','count',fixed_count=48)
                for method in ('early','cert'):
                    s,r=search(n,bas,tr,props,method,'count',fixed_count=48)
                    self.assertEqual((s,r['trace']),(state,res['trace']))
                    self.assertLessEqual(r['ranks'],res['ranks'])

    def test_budget(self):
        n=48; bas=layers(n,R,19,'fresh','test'); tr=train_masks(n,19)
        props=proposal_list(n,R,19,100)
        for method in METHODS:
            _,res=search(n,bas,tr,props,method,'rankcap',rank_cap=50,fixed_count=100)
            self.assertLessEqual(res['ranks'],50)
            self.assertEqual(res['completed'],len(res['trace']))
            if method=='short':
                self.assertEqual(res['ranks'],0)
                self.assertEqual(res['completed'],100)

    def test_geometry(self):
        for n in SIZES:
            tr=train_masks(n,10); sets=test_sets(n,10,tr)
            for (m,kind),masks in sets.items():
                for mask in masks:
                    self.assertEqual(mask.bit_count(),m)
                    if m==3*n//8 and kind!='burst_all': self.assertNotIn(mask,tr)
                    if kind in ('burst','double','triple','burst_all'):
                        self.assertEqual(components(n,mask),{'burst':1,'burst_all':1,'double':2,'triple':3}[kind])
            state=layers(n,R,10,'fresh','test')
            state=mutation(state,(0,2,False))
            seq=list(layer_schedule(n,state));check_seq(n,R,seq)
            self.assertEqual(depth(n,seq),32)

    def test_exact_distance(self):
        for n in (12,16):
            c=get_cols(n,layers(n,4,9,'fresh','test')); k=n//2
            def word(x):
                out=0
                for i in range(k):
                    if x>>i&1: out^=c[i]
                return out
            d,w=min_dist(c)
            self.assertEqual(d,min(word(x).bit_count() for x in range(1,1<<k)))
            self.assertEqual(word(w).bit_count(),d)
            self.assertGreater(d_obs(obs(c,keep(n,word(w))),n),0)
            self.assertGreaterEqual(d2(c),d)

    def test_light_cone(self):
        n=192
        for seed in range(3):
            c=get_cols(n,layers(n,R,seed,'fresh','test'))
            for i,col in enumerate(c):
                self.assertEqual(col & ~burst(n,65,2*i-32),0)
            z=exact_metrics(n,c,all_burst(n,72))
            self.assertEqual(z['success'],0)

if __name__=='__main__': unittest.main(verbosity=2)
