"""Discrete performative calibration with exact subset DP, LP and rational certificates."""
import csv
import itertools
import time
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import scipy

ROOT=Path(__file__).resolve().parent
FAMILIES=("wide","polarized","narrow","shifted")
LAMBDAS=(0.,.5,.8)
GRIDS=(4,8,16,32)
METHODS=("naive","fixed","deterministic-opt","randomized-opt")
TOL=1e-8
N=8
REPS=20

def distribution(f,s):
    seed=20261231000+100*f+s
    rng=np.random.default_rng(seed)
    if f==0:x=rng.integers(50,951,N)
    elif f==1:x=np.r_[rng.integers(20,221,N//2),rng.integers(780,981,N//2)]
    elif f==2:x=rng.integers(400,601,N)
    elif f==3:x=rng.integers(580,761,N)
    else:raise ValueError(f)
    return seed,np.sort(x)

def problem(theta,lam,m):
    q=np.arange(m+1)/m
    f=(1-lam)*theta[:,None]+lam*(1-q[None,:])
    residual=f-q
    cost=f*(1-2*q)+q*q
    return q,f,residual,cost

def policy_from_indices(ind,g):
    n=len(ind);x=np.zeros((n,g));x[np.arange(n),ind]=1/n
    return x

def rounded_policy(values,q):
    # A tiny tolerance resolves exact ties to the lower index.
    diff=np.abs(values[:,None]-q[None,:])
    ind=np.argmax(diff<=diff.min(axis=1,keepdims=True)+1e-13,axis=1)
    return policy_from_indices(ind,len(q))

@lru_cache(None)
def subset_tables(n):
    size=1<<n
    subsets=np.arange(size)
    bits=((subsets[:,None]>>np.arange(n))&1).astype(float)
    rows=[];taken=[];prev=[]
    for mask in range(size):
        s=mask
        while True:
            rows.append(mask);taken.append(s);prev.append(mask^s)
            if not s:break
            s=(s-1)&mask
    return bits,np.array(rows),np.array(taken),np.array(prev)

def deterministic_opt(residual,cost):
    """Enumerate all subset allocations by dynamic programming, not greedy rounding."""
    n,g=residual.shape
    bits,rows,taken,prev=subset_tables(n);size=len(bits)
    ec=np.abs(bits@residual/n);bc=bits@cost/n
    d=np.full(size,np.inf);d[0]=0
    b=d.copy();history=[]
    ix=np.arange(len(rows))
    for j in range(g):
        c=d[prev]+ec[taken,j]
        new=np.full(size,np.inf)
        np.minimum.at(new,rows,c)
        allowed=np.isfinite(c)&(c<=new[rows]+1e-12)
        bb=b[prev]+bc[taken,j]
        bn=np.full(size,np.inf)
        np.minimum.at(bn,rows[allowed],bb[allowed])
        candidates=allowed&(bb<=bn[rows]+1e-12)
        chosen=np.full(size,len(rows),int)
        np.minimum.at(chosen,rows[candidates],ix[candidates])
        history.append(chosen)
        d=new;b=bn
    mask=size-1;ind=np.full(n,-1,int)
    for j in range(g-1,-1,-1):
        i=history[j][mask];assert i<len(rows)
        s=taken[i]
        ind[bits[s].astype(bool)]=j
        mask=prev[i]
    assert mask==0 and np.all(ind>=0)
    x=policy_from_indices(ind,g)
    assert abs(np.abs((x*residual).sum(0)).sum()-d[-1])<2e-10
    assert abs((x*cost).sum()-b[-1])<2e-10
    return x

def randomized_opt(residual,cost):
    n,g=residual.shape
    size=n*g;v=size+2*g
    ae=np.zeros((n+g,v));be=np.r_[np.full(n,1/n),np.zeros(g)]
    for i in range(n):ae[i,i*g:(i+1)*g]=1
    for j in range(g):
        ae[n+j,j:size:g]=residual[:,j]
        ae[n+j,size+j]=-1
        ae[n+j,size+g+j]=1
    primary=np.r_[np.zeros(size),np.ones(2*g)]
    options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    a=linprog(primary,A_eq=ae,b_eq=be,bounds=(0,None),method="highs",options=options)
    assert a.success,a.message
    # Lexicographic second stage (numerical tolerance); no Brier/accuracy leakage.
    c=np.r_[cost.ravel(),np.zeros(2*g)]
    b=linprog(c,A_eq=ae,b_eq=be,A_ub=primary[None,:],b_ub=[a.fun+1e-10],
              bounds=(0,None),method="highs",options=options)
    assert b.success,b.message
    x=np.maximum(b.x[:size].reshape(n,g),0)
    x/=x.sum(1,keepdims=True)*n
    e=np.abs((x*residual).sum(0)).sum()
    assert abs(e-a.fun)<1e-8,(e,a.fun)
    return x,float(a.fun)

def analytic(theta_int,lam,m):
    """Exact rational feasibility certificate, independent of LP."""
    n=len(theta_int);x=sorted(F(int(i),1000) for i in theta_int)
    la=F(str(lam));mu=sum(x)/n
    grid=[((1+la)*F(j,m)-la)/(1-la) for j in range(m+1)]
    if mu in grid:
        return dict(feasible=True,kind="constant",mu=float(mu),low=float(mu),high=float(mu),
                    alpha=0.,top=0.,required=0.,gap=0.)
    lo=max(t for t in grid if t<mu);hi=min(t for t in grid if t>mu)
    alpha=(mu-lo)/(hi-lo);remaining=alpha;top=F(0)
    for z in reversed(x):
        mass=min(remaining,F(1,n));top+=mass*z;remaining-=mass
        if not remaining:break
    assert remaining==0
    need=alpha*hi
    return dict(feasible=top>=need,kind="split",mu=float(mu),low=float(lo),high=float(hi),
                alpha=float(alpha),top=float(top),required=float(need),gap=float(top-need))

def analytic_witness(theta_int,lam,m):
    """Construct a calibrated two-bin policy explicitly from the certificate."""
    th=np.asarray(theta_int)/1000;n=len(th);q,_,r,_=problem(th,lam,m)
    c=analytic(theta_int,lam,m)
    if not c["feasible"]:return None
    target=((1+lam)*q-lam)/(1-lam)
    if c["kind"]=="constant":
        j=int(np.argmin(abs(target-c["mu"])))
        return policy_from_indices(np.full(n,j),len(q))
    a=c["alpha"];top=np.zeros(n);left=a
    for i in np.argsort(th)[::-1]:
        top[i]=min(left,1/n);left-=top[i]
        if left<1e-15:break
    inde=np.full(n,a/n)
    want=c["required"]
    mix=(want-a*th.mean())/(np.dot(top,th)-a*th.mean())
    high=mix*top+(1-mix)*inde
    assert np.min(high)>-1e-12 and np.max(high)<=1/n+1e-12
    x=np.zeros((n,len(q)))
    j0=np.argmin(abs(target-c["low"]));j1=np.argmin(abs(target-c["high"]))
    x[:,j0]=1/n-high;x[:,j1]=high
    assert np.abs((x*r).sum(0)).sum()<1e-10
    return x

def metrics(x,theta,q,f,residual,cost):
    assert np.min(x)>=-1e-10 and np.max(abs(x.sum(1)-1/len(theta)))<1e-9
    mass=x.sum(0)
    latent=np.divide(x.T@theta,mass,out=np.zeros_like(mass),where=mass>1e-14)
    mu=theta.mean();var=theta.var()
    resolution=float(np.dot(mass,(latent-mu)**2)/var) if var else 0.
    e=float(np.abs((x*residual).sum(0)).sum())
    return dict(ece=e,calibrated=int(e<=TOL),brier=float((x*cost).sum()),resolution=resolution,
                distortion=float((x*abs(f-theta[:,None])).sum()),event_rate=float((x*f).sum()),
                used=int((mass>1e-8).sum()),randomized_contexts=int(((x>1e-8).sum(1)>1).sum()))

def simulate(x,q,f,seed,ns=100000):
    rng=np.random.default_rng(seed)
    n,g=x.shape
    i=rng.integers(n,size=ns);u=rng.random(ns);v=rng.random(ns)
    c=np.cumsum(x*n,axis=1);c[:,-1]=1
    j=(u[:,None]>=c[i]).sum(1)
    y=v<f[i,j];emp_e=np.abs(np.bincount(j,weights=(y-q[j]),minlength=g)).sum()/ns
    emp_b=np.mean((y-q[j])**2)
    return float(emp_e),float(emp_b)

def write_csv(name,rows):
    with (ROOT/name).open("w",newline="") as o:
        w=csv.DictWriter(o,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:(f"{v:.12g}" if isinstance(v,(float,np.floating)) else v) for k,v in r.items()})

def main():
    start=time.perf_counter();data=[];rows=[];cert=[];mc=[];policies=[]
    for fi,fam in enumerate(FAMILIES):
        for rep in range(REPS):
            seed,ti=distribution(fi,rep);th=ti/1000
            data.append(dict(family=fam,rep=rep,seed=seed,**{f"theta{i}":int(x) for i,x in enumerate(ti)}))
            for lam in LAMBDAS:
                for m in GRIDS:
                    q,f,r,c=problem(th,lam,m)
                    det=deterministic_opt(r,c);lp,opt=randomized_opt(r,c)
                    ana=analytic(ti,lam,m);w=analytic_witness(ti,lam,m)
                    rec=dict(family=fam,rep=rep,seed=seed,lam=lam,m=m)
                    cert.append(dict(**rec,**ana,lp_opt=opt))
                    ps=(rounded_policy(th,q),rounded_policy((lam+(1-lam)*th)/(1+lam),q),det,lp)
                    vals=[]
                    for method,x in zip(METHODS,ps):
                        v=metrics(x,th,q,f,r,c);rows.append(dict(**rec,method=method,**v));vals.append(v)
                        if rep==0 and lam==.8 and m in (4,32) and method in METHODS[2:]:
                            ee,bb=simulate(x,q,f,seed+900000)
                            mc.append(dict(**rec,method=method,n=100000,ece=v["ece"],emp_ece=ee,brier=v["brier"],emp_brier=bb,
                                           ece_diff=abs(ee-v["ece"]),brier_diff=abs(bb-v["brier"])))
                            for i,j in zip(*np.nonzero(x>1e-10)):
                                policies.append(dict(**rec,method=method,i=i,theta=th[i],q=q[j],joint_mass=x[i,j],outcome_prob=f[i,j]))
                    assert vals[3]["ece"]<=min(v["ece"] for v in vals[:3])+TOL
                    assert vals[2]["ece"]<=min(v["ece"] for v in vals[:2])+TOL
                    assert bool(vals[3]["calibrated"])==ana["feasible"],(rec,vals[3],ana)
                    assert (w is not None)==ana["feasible"]
            if (rep+1)%5==0:print(f"{fam} completed {rep+1}/{REPS}, elapsed {time.perf_counter()-start:.2f}s",flush=True)
    assert len(rows)==960*4 and len(cert)==960 and len(mc)==16
    write_csv("distributions.csv",data)
    # Split by family for convenient inspection.
    for fam in FAMILIES:write_csv(f"results-{fam}.csv",[r for r in rows if r["family"]==fam])
    write_csv("certificates.csv",cert);write_csv("monte_carlo.csv",mc);write_csv("example_policies.csv",policies)
    print(f"cells={len(cert)}, policies={len(rows)}, independent synthetic priors={len(data)}, MC draws={sum(r['n'] for r in mc)}")
    print(f"checks: all 960 LP/analytic agreements, DP/LP order, explicit witnesses; MC max ECE diff={max(r['ece_diff'] for r in mc):.8f}, Brier diff={max(r['brier_diff'] for r in mc):.8f}")
    assert max(r['ece_diff'] for r in mc)<=.01 and max(r['brier_diff'] for r in mc)<=.005
    print(f"numpy={np.__version__} scipy={scipy.__version__} time={time.perf_counter()-start:.2f}s; PASS")

if __name__=="__main__":main()
