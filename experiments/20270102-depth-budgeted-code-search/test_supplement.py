import unittest
from supplement import *

class Supplement(unittest.TestCase):
    def test_kernel_span(self):
        # Enumerate all short-witness vectors and compare exact span dimension.
        for seed in range(8):
            n,k=8,4
            g=encode(n,layers(n,2,seed,"fresh","test-k"))
            cols=output_columns(g,k)
            for erased in range(1<<n):
                keep=((1<<n)-1)^erased
                sig=[x&keep for x in cols]
                short=[1<<i for i in range(k) if sig[i]==0]
                short.extend((1<<i)^(1<<j) for i in range(k) for j in range(i+1,k) if sig[i]==sig[j])
                q=ordered_q(cols,keep)
                d=col_def(cols,keep,n)
                self.assertEqual(q,rank(short,k))
                self.assertGreaterEqual(d,q)
                self.assertEqual(d,k-rank((g[i] for i in range(n) if keep>>i&1),k))
    def test_high_order_counterexample(self):
        # Observed signatures 01,10,11: no 1/2-input collision, but a 3-input dependence.
        cols=[1,2,3]
        self.assertEqual(ordered_q(cols,3),0)
        self.assertEqual(col_def(cols,3,2),1)
    def test_objectives_use_correct_metrics(self):
        # A true rank improvement need not be a short-witness improvement.
        a=(1,1,6,6,100)
        b=(2,0,5,8,110)
        self.assertGreater(key(a,"rank"),key(b,"rank"))
        self.assertGreater(key(b,"short"),key(a,"short"))

if __name__=="__main__":
    unittest.main()
