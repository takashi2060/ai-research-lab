import unittest
import numpy as np
from experiment import cohort, Q, twin_lp, err, resolution
from supplement import h,cubic,cubic_roots
class CubicTests(unittest.TestCase):
    def test_cubic_interpolation_and_monotonicity(self):
        _,theta,lam,mag,_=cohort(0,12)
        a=(1-lam)*theta+lam;d=(1-lam)*theta
        self.assertTrue(np.allclose(cubic(a,d,mag,np.array([0,.5,1])),cubic(a,d,-mag,np.array([0,.5,1]))))
        self.assertTrue(np.allclose(abs(cubic(a,d,mag,np.array([.25]))-cubic(a,d,-mag,np.array([.25])))[:,0],3*mag/16))
        z=cubic_roots(a,d,mag)
        self.assertTrue(np.allclose(a*(1-z)+d*z+mag*h(z),z))
        for sign in [-1,1]:
            f=cubic(a,d,sign*mag,np.linspace(0,1,1001))
            self.assertTrue(np.all(np.diff(f,axis=1)<=0))
    def test_symmetric_constant_exact(self):
        theta=np.array([.15,.33,.67,.85,.22,.4,.6,.78]);lam=np.array([.5,.7,.7,.5,.8,.4,.4,.8]);mag=.8*lam
        a=(1-lam)*theta+lam;d=(1-lam)*theta
        fp=cubic(a,d,mag,Q);fm=cubic(a,d,-mag,Q);x,t=twin_lp(fp,fm)
        self.assertLessEqual(t,1e-8)
        self.assertLessEqual(resolution(x,cubic_roots(a,d,mag)),1e-8)
        self.assertAlmostEqual(x[:,np.argmin(abs(Q-.5))].sum(),1.,places=8)
        self.assertLessEqual(max(err(x,fp),err(x,fm)),1e-8)
    def test_asymmetric_cubic_not_jointly_calibrated(self):
        theta=np.full(8,.75);lam=np.full(8,.6);mag=.8*lam
        a=(1-lam)*theta+lam;d=(1-lam)*theta
        fp=cubic(a,d,mag,Q);fm=cubic(a,d,-mag,Q);x,t=twin_lp(fp,fm)
        self.assertGreater(t,1e-5)
        self.assertGreaterEqual(err(x,fp)+err(x,fm)+1e-9,2*np.sum(x*mag[:,None]*abs(h(Q))))
if __name__=='__main__':unittest.main(verbosity=2)
