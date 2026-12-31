"""A response-aware grid, tested on held-out synthetic priors."""
from fractions import Fraction as F
import time
import numpy as np
from experiment import (FAMILIES,distribution,problem,randomized_opt,metrics,write_csv,analytic,TOL)

def grid_exact(h,m):
    h=F(str(h))
    return [(h+(1-h)*F(j,m))/(1+h) for j in range(m+1)]

def rational_possible(theta_int,qf,lam):
    la=F(str(lam));th=sorted(F(int(z),1000) for z in theta_int);n=len(th);mu=sum(th)/n
    t=[((1+la)*q-la)/(1-la) for q in qf]
    if mu in t:return True
    if not t[0]<mu<t[-1]:return False
    lo=max(x for x in t if x<mu);hi=min(x for x in t if x>mu)
    a=(mu-lo)/(hi-lo);left=a;top=F(0)
    for z in reversed(th):
        w=min(left,F(1,n));top+=w*z;left-=w
        if not left:break
    assert left==0
    return top>=a*hi

def main():
    t0=time.perf_counter();rows=[];maxdiff=0.;count=0;lam=.8
    for fi,fam in enumerate(FAMILIES):
        for rep in range(20,40):
            seed,ti=distribution(fi,rep);theta=ti/1000
            for m in (8,16):
                q0,f0,r0,c0=problem(theta,0,m)
                _,opt0=randomized_opt(r0,c0)
                for h in (0.,.5,.65,.8,.9,.95):
                    qe=grid_exact(h,m);q=np.array([float(x) for x in qe])
                    f=(1-lam)*theta[:,None]+lam*(1-q[None,:])
                    r=f-q;c=f*(1-2*q)+q*q
                    x,opt=randomized_opt(r,c)
                    v=metrics(x,theta,q,f,r,c)
                    yes=rational_possible(ti,qe,lam)
                    assert bool(v["calibrated"])==yes,(seed,m,h,v,yes)
                    if h==lam:
                        diff=abs(opt-(1-lam)*opt0);maxdiff=max(maxdiff,diff)
                        assert diff<1e-8
                        assert yes==analytic(ti,0,m)["feasible"]
                        count+=1
                    rows.append(dict(family=fam,rep=rep,seed=seed,lam=lam,m=m,design=h,analytic_possible=int(yes),qmin=q[0],qmax=q[-1],**v))
        print(f"{fam} held-out done",flush=True)
    assert len(rows)==960 and count==160
    write_csv("supplement.csv",rows)
    print(f"cells={len(rows)}, matched={count}, maximum scaled ECE optimum difference={maxdiff:.12g}, elapsed {time.perf_counter()-t0:.2f}s; PASS")
if __name__=="__main__":main()
