import unittest
import numpy as np
import experiment as e
from supplement import shrink,hard_bonf
class Tests(unittest.TestCase):
    def test_exact_affine_shrinks(self):
        b=np.tile([.8,.2,0,0],(8,1));n=np.full((8,5),1000);c=np.round(e.curve(b,e.PROBES)*n).astype(int)
        fit,factors=shrink(c,n)
        self.assertTrue(np.allclose(fit,b,atol=1e-10))
        self.assertEqual(factors,[0,0]);self.assertEqual(hard_bonf(c,n),1)
    def test_higher_threshold_and_shape(self):
        for fi in range(4):
            seed,_,worlds=e.cohort(fi,6)
            for b in worlds:
                pc,pn,mc,mn=e.training(seed,b,7680,'adapt-shape')
                self.assertLessEqual(hard_bonf(mc,mn),e.degree_select(mc,mn,3))
                est,g=shrink(pc+mc,pn+mn)
                self.assertTrue(all(0<=x<=1 for x in g))
                self.assertTrue(np.all(np.abs(est[:,2:]).sum(1)<=est[:,0]-est[:,1]+1e-12))
                self.assertLessEqual(np.diff(e.curve(est,np.linspace(0,1,201)),axis=1).max(),1e-10)
if __name__=='__main__':unittest.main(verbosity=2)
