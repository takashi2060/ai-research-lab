"""Independent cohort correction of multiplicity and block shrinkage."""
import numpy as np
from scipy.stats import chi2
import time
import experiment as e

def hard_bonf(c,n):
    crit=chi2.ppf(.975,e.N)
    b,v=e.raw_fit(c,n,3)
    if np.sum(b[:,3]**2/v[:,3,3])>crit:return 3
    b,v=e.raw_fit(c,n,2)
    return 2 if np.sum(b[:,2]**2/v[:,2,2])>crit else 1
def shrink(c,n):
    b,v=e.raw_fit(c,n,3)
    factors=[]
    for j in (2,3):
        w=np.sum(b[:,j]**2/v[:,j,j]);factor=max(0,1-(e.N-2)/max(w,1e-12))
        b[:,j]*=factor;factors.append(factor)
    p=((c+.5)/(n+1)).clip(.05,.95);weight=n/(p*(1-p))
    y=np.divide(c,n,out=np.zeros_like(c,float),where=n>0)-b[:,2:]@e.A[:,2:].T
    X=e.A[:,:2];info=np.einsum('ij,jk,jl->ikl',weight,X,X)
    b[:,:2]=np.linalg.solve(info,np.einsum('ij,jk->ik',weight*y,X)[...,None])[...,0]
    return e.safe_shape(b),factors
def main():
    start=time.monotonic();rows=[]
    for fi,family in enumerate(e.FAMILIES):
        for rep in range(6,10):
            seed,theta,worlds=e.cohort(fi,rep)
            for wi,(world,b) in enumerate(zip(e.WORLDS,worlds)):
                f=e.curve(b);z=e.roots(b);degree=(1,2,2,3,3,3)[wi]
                for B in (480,7680):
                    rng=np.random.default_rng(seed+70000000+B);base=(rng.integers(e.N,size=e.HOLD),rng.random(e.HOLD),rng.random(e.HOLD))
                    for design in ('five','adapt-shape'):
                        pc,pn,mc,mn=e.training(seed,b,B,design);c=pc+mc;n=pn+mn
                        h=e.degree_select(mc,mn,3);bh=hard_bonf(mc,mn)
                        soft,factors=shrink(c,n);sd=3 if factors[1]>0 else 2 if factors[0]>0 else 1
                        lo,hi=e.cp(mc,mn);L,H,_=e.interval(lo,hi);probes=e.curve(b,e.PROBES)
                        covered=bool(np.all((probes>=lo-1e-12)&(probes<=hi+1e-12)))
                        for name,d,est in [('full',3,e.safe_shape(e.raw_fit(c,n,3)[0])),('H',h,e.safe_shape(e.raw_fit(c,n,h)[0])),('Bonferroni-H',bh,e.safe_shape(e.raw_fit(c,n,bh)[0])),('soft',sd,soft)]:
                            point=e.curve(est);x=e.solve(point,point,point);E=e.err(x,f);u=e.upper(x,L,H);he,hb=e.holdout(x,f,base)
                            assert not covered or E<=u+1e-8
                            rows.append(dict(family=family,seed=seed,world=world,budget=B,design=design,method=name,degree=d,correct=int(d==degree),e=E,u=u,covered=int(covered),rz=e.resolve(x,z),rtheta=e.resolve(x,theta),curve_mae=np.mean(abs(point-f)),hold_e=he,hold_brier=hb,soft2=factors[0],soft3=factors[1]))
    assert len(rows)==1536
    e.csv_save('shrinkage_results.csv',rows)
    def pick(**kw):return [r for r in rows if all(r[k]==v for k,v in kw.items())]
    def avg(rr,k):return float(np.mean([x[k] for x in rr]))
    def mean(method,keys,k):return avg([r for r in rows if r['method']==method and keys(r)],k)
    affine=lambda x:x['budget']==7680 and x['design']=='five' and x['world']=='affine'
    low=lambda x:x['budget']==480
    highcube=lambda x:x['budget']==7680 and x['world'] in ('cubic+','cubic-','mixed')
    s1=mean('Bonferroni-H',affine,'correct')-mean('H',affine,'correct')
    s2=1-mean('soft',low,'e')/mean('H',low,'e')
    s3=mean('soft',highcube,'e')/mean('H',highcube,'e')-1
    s4=sum(x['covered'] and x['e']>x['u']+1e-8 for x in rows)
    tests=[dict(hypothesis='S1',value=s1,supported=int(s1>=0)),dict(hypothesis='S2',value=s2,supported=int(s2>=.05)),dict(hypothesis='S3',value=s3,supported=int(s3<=.1)),dict(hypothesis='S4',value=s4,supported=int(s4==0))]
    e.csv_save('shrinkage_hypotheses.csv',tests);print('hypotheses',tests)
    out=[]
    for group,test in [('all',lambda x:True),('affine',lambda x:x['world']=='affine'),('cubic',lambda x:x['world'] in ('cubic+','cubic-','mixed')),('quad',lambda x:x['world'].startswith('quad'))]:
        for B in (480,7680):
            for design in ('five','adapt-shape'):
                for method in ('full','H','Bonferroni-H','soft'):
                    r=[x for x in pick(budget=B,design=design,method=method) if test(x)]
                    o=dict(group=group,budget=B,design=design,method=method,n=len(r),**{k:avg(r,k) for k in ('correct','e','u','rz','rtheta','curve_mae','hold_e','hold_brier')})
                    out.append(o);print(o)
    e.csv_save('shrinkage_summary.csv',out)
    print(f'rows={len(rows)}, heldout outcomes={len(rows)*e.HOLD}, elapsed={time.monotonic()-start:.2f}s, PASS')
if __name__=='__main__':main()
