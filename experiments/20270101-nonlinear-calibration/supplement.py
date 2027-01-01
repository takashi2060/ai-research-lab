"""Oracle-only cubic twins, separate prior cohort; no data collection from people."""
import numpy as np
from experiment import cohort, Q, FAMILIES, solve, twin_lp, err, resolution, save_csv, roots, params_of, curve

def h(q):return q*(1-q)*(2*q-1)
def cubic(a,d,k,q):
    return a[:,None]*(1-q)+d[:,None]*q+k[:,None]*h(q)
def cubic_roots(a,d,k):
    l=np.zeros(len(a));r=np.ones(len(a))
    for _ in range(48):
        m=(l+r)/2;f=a*(1-m)+d*m+k*h(m)
        l=np.where(f>m,m,l);r=np.where(f>m,r,m)
    return (l+r)/2
def main():
    raw=[]
    for fi,family in enumerate(FAMILIES):
        for rep in range(12,20):
            seed,theta,lam,mag,_=cohort(fi,rep)
            for symmetric in (False,True):
                if symmetric:
                    th=np.r_[theta[:4],1-theta[:4]]
                    la=np.tile(lam[:4],2);ma=np.tile(mag[:4],2)
                else:th,la,ma=theta,lam,mag
                a=(1-la)*th+la;d=(1-la)*th
                fp=cubic(a,d,ma,Q);fm=cubic(a,d,-ma,Q);aff=cubic(a,d,np.zeros_like(ma),Q)
                probes=np.array([0.,.5,1.]);off=np.array([.25])
                assert np.max(abs(cubic(a,d,ma,probes)-cubic(a,d,-ma,probes)))<1e-12
                assert np.max(abs(abs(cubic(a,d,ma,off)-cubic(a,d,-ma,off))[:,0]-3*ma/16))<1e-12
                for k in (ma,-ma):
                    ff=cubic(a,d,k,np.linspace(0,1,1001))
                    assert ff.min()>=0 and ff.max()<=1 and np.diff(ff,axis=1).max()<1e-12
                xp=solve(fp,fp,fp);xm=solve(fm,fm,fm);xa=solve(aff,aff,aff);xt,t=twin_lp(fp,fm)
                zp=cubic_roots(a,d,ma);zm=cubic_roots(a,d,-ma)
                eplus=err(xt,fp);eminus=err(xt,fm)
                l=2*np.sum(xt*ma[:,None]*abs(h(Q)))
                assert eplus+eminus+1e-8>=l
                assert abs(max(eplus,eminus)-t)<1e-8
                raw.append(dict(seed=seed,family=family,symmetric=int(symmetric),mean_mid=np.mean((a+d)/2),gap_at_quarter=np.mean(3*ma/16),minimax=t,common_rz_plus=resolution(xt,zp),common_rz_minus=resolution(xt,zm),oracle_e_plus=err(xp,fp),oracle_e_minus=err(xm,fm),oracle_rz_plus=resolution(xp,zp),oracle_rz_minus=resolution(xm,zm),affine_true_e_plus=err(xa,fp),affine_true_e_minus=err(xa,fm),lower=l))
    save_csv('cubic_twins.csv',raw)
    for sym in (0,1):
        r=[x for x in raw if x['symmetric']==sym]
        print('symmetric',sym,'n',len(r),'avg minimax',np.mean([x['minimax'] for x in r]),'min/max',min(x['minimax'] for x in r),max(x['minimax'] for x in r),'mean abs midpoint offset',np.mean([abs(x['mean_mid']-.5) for x in r]),'mean quarter gap',np.mean([x['gap_at_quarter'] for x in r]))
        for key in ('common_rz_plus','common_rz_minus','oracle_e_plus','oracle_e_minus','oracle_rz_plus','oracle_rz_minus','affine_true_e_plus','affine_true_e_minus'):
            print(key,np.mean([x[key] for x in r]))
    sym=[x for x in raw if x['symmetric']];nonsym=[x for x in raw if not x['symmetric']]
    checks=[dict(hypothesis='S1',value=64,supported=1),dict(hypothesis='S2a',value=max(x['minimax'] for x in sym),supported=int(max(x['minimax'] for x in sym)<=1e-8)),dict(hypothesis='S2b',value=max(max(x['common_rz_plus'],x['common_rz_minus']) for x in sym),supported=int(max(max(x['common_rz_plus'],x['common_rz_minus']) for x in sym)<=1e-8)),dict(hypothesis='S2c',value=min(x['minimax'] for x in nonsym),supported=int(min(x['minimax'] for x in nonsym)>1e-8)),dict(hypothesis='S3',value=np.mean([(x['oracle_rz_plus']+x['oracle_rz_minus'])/2 for x in sym]),supported=int(np.mean([(x['oracle_rz_plus']+x['oracle_rz_minus'])/2 for x in sym])>=.3))]
    save_csv('cubic_hypotheses.csv',checks);print(checks)
if __name__=='__main__':main()
