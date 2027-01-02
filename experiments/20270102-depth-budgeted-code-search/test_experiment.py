import unittest
import itertools
from experiment import *

class Tests(unittest.TestCase):
    def test_rank_vs_linear_span(self):
        for rows in itertools.product(range(8),repeat=3):
            span={0}
            for row in rows:
                span |= {x^row for x in span}
            self.assertEqual(len(span),1<<rank(rows,3))

    def test_depth_and_layer_semantics(self):
        for n in (8,12,48):
            for r in (1,2,8):
                for method in ("periodic","fresh"):
                    state=layers(n,r,7,method,"test")
                    seq=list(layer_schedule(n,state))
                    check_seq(n,r,seq)
                    d,assigned=depth(n,seq,True)
                    self.assertEqual(d,4*r)
                    for t in range(1,d+1):
                        endpoints=[v for edge,layer in zip(seq,assigned) if layer==t for v in edge]
                        self.assertEqual(len(endpoints),n)
                        self.assertEqual(len(set(endpoints)),n)
                    self.assertEqual(encode(n,state),apply(initial(n),seq))
                    self.assertEqual(apply(encode(n,state),seq[::-1]),initial(n))

    def test_depth_free_layer_reordering(self):
        n=12
        for method in ("periodic","fresh","shuffled"):
            seq=free_schedule(n,4,3,method)
            check_seq(n,4,seq)
            d,ls=depth(n,seq,True)
            self.assertGreaterEqual(d,16)
            order=sorted(range(len(seq)),key=ls.__getitem__)
            self.assertEqual(apply(initial(n),seq),apply(initial(n),[seq[i] for i in order]))
            for t in range(1,d+1):
                endpoints=[v for i in order if ls[i]==t for v in seq[i]]
                self.assertEqual(len(endpoints),len(set(endpoints)))

    def test_mutation(self):
        n=12;state=layers(n,4,8,"periodic","test")
        for p in ((3,2,False),(3,2,True)):
            mutated=mutation(state,p)
            self.assertEqual(mutation(mutated,p),state)
            seq=list(layer_schedule(n,mutated))
            check_seq(n,4,seq)
            self.assertEqual(depth(n,seq),16)
            self.assertNotEqual(mutated,state)

    def test_mask_partitions(self):
        for n in SIZES:
            m=3*n//8
            tr=train_masks(n,12)
            te=test_sets(n,12,tr)
            self.assertEqual(len(set(tr)),24)
            for (count,kind),mm in te.items():
                self.assertTrue(all(v.bit_count()==count for v in mm))
                self.assertEqual(len(set(mm)),len(mm))
                if kind!="burst_all":
                    self.assertFalse(set(tr)&set(mm))
                if kind=="double":
                    self.assertTrue(all(components(n,v)==2 for v in mm))
                if kind in ("burst","burst_all"):
                    self.assertTrue(all(components(n,v)==1 for v in mm))

    def test_min_distance_and_erasure_direct(self):
        n,k=8,4
        for seed in range(6):
            g=encode(n,layers(n,2,seed,"fresh","test"))
            cols=output_columns(g,k)
            words=[sum(((x&row).bit_count()%2)<<i for i,row in enumerate(g)) for x in range(1,1<<k)]
            d,wit=min_dist(cols)
            self.assertEqual(d,min(w.bit_count() for w in words))
            self.assertEqual(words[wit-1].bit_count(),d)
            self.assertGreaterEqual(d2(cols),d)
            for m in range(n+1):
                for erased in itertools.combinations(range(n),m):
                    mask=sum(1<<i for i in erased)
                    s=survivors(n,[mask])
                    is_ambiguous=any(word&~mask==0 for word in words)
                    self.assertEqual(evaluate(g,k,s)[0]==0,is_ambiguous)
                    if m<d:
                        self.assertFalse(is_ambiguous)

    def test_search_budget_and_best_keys(self):
        n=48;seed=1
        base=layers(n,8,seed,"periodic","test")
        tr=survivors(n,train_masks(n,seed))
        ps=[(i,0,i%2==0) for i in range(16)]
        before=score_state(n,base,tr)
        for meth in ("spread","rank","random-best"):
            state,score,trace=search(n,base,tr,ps,meth,seed,before)
            key=spread_key if meth=="spread" else rank_key
            self.assertGreaterEqual(key(score),key(before))
            self.assertEqual(trace[-1]["candidates"],len(ps))
            self.assertEqual(score,score_state(n,state,tr))
            self.assertEqual(depth(n,list(layer_schedule(n,state))),32)

    def test_light_cone_impossibility(self):
        n=192; d=32; m=72
        for a in range(n):
            erased=burst(n,m,a)
            guaranteed=[j for j in range(0,n,2) if burst(n,2*d+1,(j-d)%n)&~erased==0]
            self.assertTrue(guaranteed)
        g=encode(n,layers(n,8,1,"fresh","test"))
        self.assertEqual(evaluate(g,n//2,survivors(n,all_burst(n,m)))[0],0)

if __name__=="__main__":
    unittest.main()
