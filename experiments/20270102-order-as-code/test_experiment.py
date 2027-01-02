import unittest
import itertools
from collections import Counter
from experiment import *


class Tests(unittest.TestCase):
    def test_schedule_multisets(self):
        for n in (8,24):
            for r in (1,2,4):
                ss=[schedule(n,r,12,m) for m in METHODS]
                for s in ss:
                    self.assertEqual(Counter(s),Counter(gates(n)*r))
                self.assertEqual(ss[0][:2*n],ss[1][:2*n])
                self.assertEqual(ss[0][:2*n],ss[0][-2*n:])
    def test_reversal(self):
        for method in METHODS:
            s=schedule(24,4,13,method)
            for v in range(24):
                g=initial(24,"interleaved")
                g[v]^=1
                self.assertEqual(apply(apply(g,s),s[::-1]),g)
    def test_rank_known(self):
        self.assertEqual(rank([],3),0)
        self.assertEqual(rank([0,1,2,3],3),2)
        self.assertEqual(rank([1,2,4,7],3),3)
        self.assertEqual(rank([5,3,6],3),2)
    def test_rank_exhaustive_independent(self):
        # For every set of 3 of the 8 outputs, count distinct codewords directly.
        for method in METHODS:
            for layout in LAYOUTS:
                g=apply(initial(8,layout),schedule(8,2,7,method))
                for survivors in itertools.combinations(range(8),3):
                    words={tuple((g[i]&x).bit_count()%2 for i in survivors) for x in range(16)}
                    self.assertEqual(len(words),2**rank((g[i] for i in survivors),4))
                for j,w in enumerate(weights(g,4)):
                    self.assertEqual(sum((row&(1<<j)).bit_count() for row in g),w)
                self.assertEqual(rank(g,4),4)
    def test_masks(self):
        mm=masks(24,9,1)
        self.assertEqual(len(mm["random"]),32)
        self.assertEqual(len(set(mm["burst"])),24)
        for s in mm["random"]+mm["burst"]:
            self.assertEqual(len(set(s)),15)
        self.assertEqual(mm,masks(24,9,1))
    def test_dense(self):
        for n in (8,24,48):
            self.assertEqual(rank(dense(n,n//2,3),n//2),n//2)
    def test_no_information_loss_no_erasure(self):
        for method in METHODS:
            g=apply(initial(8,"block"),schedule(8,4,11,method))
            self.assertEqual(score(g,4,[tuple(range(8)),()]),(1,4,4))
    def test_small_rank_against_span(self):
        for a,b,c in itertools.product(range(8),repeat=3):
            span={((a if mask&1 else 0)^(b if mask&2 else 0)^(c if mask&4 else 0)) for mask in range(8)}
            self.assertEqual(len(span),2**rank([a,b,c],3))


if __name__=="__main__":
    unittest.main()
