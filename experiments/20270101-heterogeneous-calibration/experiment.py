"""Heterogeneous performative calibration, weighted reduction, finite endpoint sampling."""
import csv
import time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta
import scipy

ROOT=Path(__file__).resolve().parent
FAMILIES=("wide","polarized","narrow","shifted")
PATTERNS=("homogeneous","mixed","aligned","reversed")
KNOWN_GRIDS=("uniform","pooled","envelope","span")
LEARN_GRIDS=("uniform","pooled","span","interval")
METHODS=("plug-in","interval-robust")
BUDGETS=(128,512,2048)
REPS=16
N=8
TOL=1e-8
HOLDOUT=4096
ALPHA=.10

def distribution(fi,rep):
    seed=20270101000+100*fi+rep
    rng=np.random.default_rng(seed)
    if fi==0:t=rng.integers(50,951,N)
    elif fi==1:t=np.r_[rng.integers(20,221,N//2),rng.integers(780,981,N//2)]
    elif fi==2:t=rng.integers(400,601,N)
    elif fi==3:t=rng.integers(580,761,N)
    else:raise ValueError(fi)
    t=np.sort(t)
    mix=np.random.default_rng(seed+9000001).permutation(np.r_[[350]*4,[950]*4])
    grade=np.arange(350,946,85)
    return seed,t,(np.full(N,800),mix,grade,grade[::-1])

def endpoints(th,lam):
    return np.stack(((1-lam)*th+lam,(1-lam)*th),axis=1)
def fixedpoints(ep):
    return ep[:,0]/(1+ep[:,0]-ep[:,1])
def model(ep,q):
    return ep[:,0,None]*(1-q[None,:])+ep[:,1,None]*q[None,:]
def brier_cost(f,q):
    return f*(1-2*q)+q*q

def rational_model(t,l):
    th=[F(int(x),1000) for x in t];la=[F(int(x),1000) for x in l]
    b=[1+x for x in la];z=[((1-l)*t+l)/(1+l) for t,l in zip(th,la)]
    B=sum(b)/len(b);w=[x/(len(b)*B) for x in b]
    return la,z,B,w

def rational_grid(kind,la,z,m):
    if kind=="uniform":lo,hi=F(0),F(1)
    elif kind in ("pooled","envelope"):
        h=sum(la)/len(la) if kind=="pooled" else min(la)
        lo,hi=h/(1+h),1/(1+h)
    elif kind=="span":
        lo,hi=min(z),max(z)
        if lo==hi:lo,hi=max(F(0),lo-F(1,100)),min(F(1),hi+F(1,100))
    else:raise ValueError(kind)
    return [lo+(hi-lo)*F(j,m) for j in range(m+1)]

def certificate(z,w,q):
    """Exact weighted bracket certificate and explicit feasible mass if possible."""
    n=len(z);mu=sum(v*p for v,p in zip(z,w))
    if mu in q:
        j=q.index(mu);y=[[F(0)]*len(q) for _ in z]
        for i in range(n):y[i][j]=w[i]
        return True,y,"constant",F(0)
    if mu<q[0] or mu>q[-1]:return False,None,"outside",F(0)
    lo=max(v for v in q if v<mu);hi=min(v for v in q if v>mu)
    a=(mu-lo)/(hi-lo);left=a;top=[F(0)]*n
    for i in sorted(range(n),key=lambda i:z[i],reverse=True):
        top[i]=min(left,w[i]);left-=top[i]
        if not left:break
    assert left==0
    mass=sum(top[i]*z[i] for i in range(n));need=a*hi;gap=mass-need
    if gap<0:return False,None,"split",gap
    mix=(need-a*mu)/(mass-a*mu)
    y=[[F(0)]*len(q) for _ in z];j0=q.index(lo);j1=q.index(hi)
    for i in range(n):
        h=mix*top[i]+(1-mix)*a*w[i]
        y[i][j0]=w[i]-h;y[i][j1]=h
    assert all(sum(y[i])==w[i] and min(y[i])>=0 for i in range(n))
    assert all(sum(y[i][j]*(z[i]-q[j]) for i in range(n))==0 for j in range(len(q)))
    return True,y,"split",gap

def bound_value(x,lo,hi):
    return float(np.maximum((x*hi).sum(0),-(x*lo).sum(0)).sum())

def optimize(lo,hi,cost=None,weights=None):
    """Lexicographic min binwise interval bound, then expected cost."""
    n,g=lo.shape;assert np.all(lo<=hi+1e-14)
    if weights is None:weights=np.full(n,1/n)
    size=n*g;v=size+g
    ae=np.zeros((n,v))
    for i in range(n):ae[i,i*g:(i+1)*g]=1
    ub=np.zeros((2*g,v))
    for j in range(g):
        ub[j,j:size:g]=hi[:,j];ub[g+j,j:size:g]=-lo[:,j]
        ub[j,size+j]=ub[g+j,size+j]=-1
    objective=np.r_[np.zeros(size),np.ones(g)]
    opt=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    a=linprog(objective,A_eq=ae,b_eq=weights,A_ub=ub,b_ub=np.zeros(2*g),
              bounds=(0,None),method="highs",options=opt)
    assert a.success,a.message
    if cost is None:return None,float(a.fun)
    c=np.r_[cost.ravel(),np.zeros(g)]
    v2=linprog(c,A_eq=ae,b_eq=weights,A_ub=np.vstack((ub,objective)),
               b_ub=np.r_[np.zeros(2*g),a.fun+1e-10],bounds=(0,None),method="highs",options=opt)
    assert v2.success,v2.message
    x=np.maximum(v2.x[:size].reshape(n,g),0)
    x=x/x.sum(1,keepdims=True)*weights[:,None]
    assert abs(bound_value(x,lo,hi)-a.fun)<TOL
    assert np.max(abs(x.sum(1)-weights))<1e-10
    return x,float(a.fun)

def resolution(x,t):
    mass=x.sum(0);w=x.sum(1);mu=np.dot(w,t);var=np.dot(w,(t-mu)**2)
    if var<1e-20:return 0.
    avg=np.divide(x.T@t,mass,out=np.zeros_like(mass),where=mass>1e-14)
    return float(np.dot(mass,(avg-mu)**2)/var)

def metrics(x,th,ep,q):
    f=model(ep,q);z=fixedpoints(ep);b=1+ep[:,0]-ep[:,1];B=np.mean(b)
    e=bound_value(x,f-q,f-q)
    return dict(ece=e,calibrated=int(e<=TOL),brier=float((x*brier_cost(f,q)).sum()),
                r_theta=resolution(x,th),r_z=resolution(x*b[:,None]/B,z),
                used=int((x.sum(0)>1e-8).sum()),distortion=float((x*abs(f-th[:,None])).sum()))

def cp_intervals(count,n):
    """Bonferroni simultaneous 90% endpoint confidence box, known monotonicity."""
    tail=ALPHA/(2*count.size)
    lo=np.where(count==0,0.,beta.ppf(tail,count,n-count+1))
    hi=np.where(count==n,1.,beta.ppf(1-tail,count+1,n-count))
    fallback=hi[:,0]<lo[:,1]
    lo[fallback]=0;hi[fallback]=1
    lo[:,0]=np.maximum(lo[:,0],lo[:,1])
    hi[:,1]=np.minimum(hi[:,1],hi[:,0])
    assert np.all(lo<=hi)
    return lo,hi,int(fallback.sum())

def fit(count,n):
    ep=count.astype(float)/n
    inverse=ep[:,0]<ep[:,1]
    ep[inverse]=ep[inverse].mean(1,keepdims=True)
    lo,hi,fallback=cp_intervals(count,n)
    return ep,lo,hi,int(inverse.sum()),fallback

def learn_grid(kind,ep,lo,hi,m=8):
    if kind=="uniform":a,b=0.,1.
    elif kind=="pooled":
        h=np.mean(ep[:,0]-ep[:,1]);a,b=h/(1+h),1/(1+h)
    elif kind=="span":
        z=fixedpoints(ep);a,b=z.min(),z.max()
    elif kind=="interval":a,b=fixedpoints(lo).min(),fixedpoints(hi).max()
    else:raise ValueError(kind)
    if b-a<1e-12:a,b=max(0.,a-.01),min(1.,b+.01)
    assert 0<=a<b<=1
    return np.linspace(a,b,m+1)

def evaluation_stream(seed,n=HOLDOUT):
    rng=np.random.default_rng(seed)
    return rng.integers(N,size=n),rng.random(n),rng.random(n)

def evaluate_sample(x,ep,q,stream):
    i,u,v=stream
    c=np.cumsum(x*N,axis=1);c[:,-1]=1
    j=(u[:,None]>=c[i]).sum(1)
    f=ep[i,0]*(1-q[j])+ep[i,1]*q[j]
    y=v<f
    e=np.abs(np.bincount(j,weights=y-q[j],minlength=len(q))).sum()/len(i)
    return float(e),float(np.mean((y-q[j])**2))

def write_csv(name,rows):
    with (ROOT/name).open("w",newline="") as o:
        w=csv.DictWriter(o,fieldnames=list(rows[0]));w.writeheader()
        for row in rows:w.writerow({k:(f"{v:.12g}" if isinstance(v,(float,np.floating)) else v) for k,v in row.items()})

def main():
    t0=time.perf_counter();known=[];learn=[];data=[];samples=[];examples=[]
    theory_diff=0.;bound_fail=0;total_training=0;total_holdout=0;uncov=0
    for fi,fam in enumerate(FAMILIES):
        for rep in range(REPS):
            seed,ti,ls=distribution(fi,rep);th=ti/1000
            for pi,pattern in enumerate(PATTERNS):
                li=ls[pi];lam=li/1000;ep=endpoints(th,lam);z=fixedpoints(ep)
                la,zf,B,w=rational_model(ti,li)
                assert np.max(abs(z-np.array([float(v) for v in zf])))<1e-14
                meta=dict(family=fam,rep=rep,seed=seed,pattern=pattern)
                data.append(dict(**meta,**{f"theta{i}":int(x) for i,x in enumerate(ti)},**{f"lambda{i}":int(x) for i,x in enumerate(li)}))
                for m in (8,16):
                    for kind in KNOWN_GRIDS:
                        qf=rational_grid(kind,la,zf,m);q=np.array([float(v) for v in qf])
                        f=model(ep,q);r=f-q
                        x,opt=optimize(r,r,brier_cost(f,q))
                        v=metrics(x,th,ep,q)
                        feasible,y,reason,gap=certificate(zf,w,qf)
                        naive,_,_,_=certificate(zf,[F(1,N)]*N,qf)
                        assert feasible==bool(v["calibrated"])
                        if y is not None:
                            xp=np.array([[float(a*B/(1+la[i])) for a in row] for i,row in enumerate(y)])
                            assert np.max(abs(xp.sum(1)-1/N))<1e-12
                            assert bound_value(xp,r,r)<1e-12
                        rz=z[:,None]-q
                        _,opt_weight=optimize(rz,rz,weights=np.array([float(p) for p in w]))
                        diff=abs(opt-float(B)*opt_weight);theory_diff=max(theory_diff,diff);assert diff<TOL
                        known.append(dict(**meta,m=m,grid=kind,qmin=q[0],qmax=q[-1],weighted_feasible=int(feasible),
                                          naive_feasible=int(naive),reason=reason,certificate_gap=float(gap),
                                          weighted_lp_ece=opt_weight,transform_scale=float(B),transform_diff=diff,**v))
                if pi==0:continue
                train_seed=seed*100+pi+17001
                draws=np.random.default_rng(train_seed).random((N,2,max(BUDGETS)//(2*N)))<ep[:,:,None]
                total_training+=draws.size
                for bi,budget in enumerate(BUDGETS):
                    n=budget//(2*N);count=draws[:,:,:n].sum(2);assert n*2*N==budget
                    hat,lo,hi,inverse,fallback=fit(count,n)
                    covered=bool(np.all((ep>=lo-1e-14)&(ep<=hi+1e-14)));uncov+=not covered
                    eval_seed=seed*100+pi*10+bi+710001003
                    assert eval_seed!=train_seed
                    stream=evaluation_stream(eval_seed)
                    s=dict(**meta,budget=budget,n_per_endpoint=n,train_seed=train_seed,eval_seed=eval_seed,
                           covered=int(covered),inverse=inverse,fallback=fallback,
                           endpoint_mae=float(np.abs(hat-ep).mean()),lambda_mae=float(np.abs(hat[:,0]-hat[:,1]-lam).mean()),
                           mean_interval_width=float((hi-lo).mean()),
                           **{f"c0_{i}":int(count[i,0]) for i in range(N)},**{f"c1_{i}":int(count[i,1]) for i in range(N)})
                    samples.append(s)
                    for kind in LEARN_GRIDS:
                        q=learn_grid(kind,hat,lo,hi)
                        f=model(ep,q);r=f-q;_,floor=optimize(r,r)
                        fh=model(hat,q);rh=fh-q
                        rlo=model(lo,q)-q;rhi=model(hi,q)-q
                        zr=bool(z.min()>=q[0]-1e-12 and z.max()<=q[-1]+1e-12)
                        if covered and kind=="interval":assert zr
                        for method in METHODS:
                            if method=="plug-in":x,_=optimize(rh,rh,brier_cost(fh,q))
                            else:x,_=optimize(rlo,rhi,brier_cost(fh,q))
                            v=metrics(x,th,ep,q);u=bound_value(x,rlo,rhi)
                            if covered:
                                assert v["ece"]<=u+TOL,(meta,budget,kind,method,v["ece"],u)
                            bound_fail+=int(v["ece"]>u+TOL)
                            assert v["ece"]>=floor-TOL
                            em_e,em_b=evaluate_sample(x,ep,q,stream);total_holdout+=HOLDOUT
                            learn.append(dict(**meta,budget=budget,grid=kind,method=method,qmin=q[0],qmax=q[-1],
                                              z_covered=int(zr),cp_covered=int(covered),estimated_ece=bound_value(x,rh,rh),
                                              bound=u,oracle_floor=floor,excess=max(0.,v["ece"]-floor),
                                              empirical_ece=em_e,empirical_brier=em_b,**v))
                            if rep==0 and pi==1 and kind in ("span","interval"):
                                for i,j in zip(*np.nonzero(x>1e-10)):
                                    examples.append(dict(**meta,budget=budget,grid=kind,method=method,i=i,q=q[j],mass=x[i,j],
                                                         fitted_f=fh[i,j],true_f=f[i,j],lo_f=rlo[i,j]+q[j],hi_f=rhi[i,j]+q[j]))
            if (rep+1)%4==0:print(f"{fam} {rep+1}/{REPS} elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    assert len(known)==2048 and len(learn)==4608 and len(samples)==576 and len(data)==256
    for fam in FAMILIES:
        write_csv(f"known-{fam}.csv",[r for r in known if r["family"]==fam])
        write_csv(f"learn-{fam}.csv",[r for r in learn if r["family"]==fam])
    write_csv("models.csv",data);write_csv("training_counts.csv",samples);write_csv("example_policies.csv",examples)
    print(f"known={len(known)} learned={len(learn)} train-condition rows={len(samples)} models={len(data)}")
    print(f"unique endpoint observations={total_training} (nested budgets), held-out policy outcomes={total_holdout} (shared base draws within each dataset/budget)")
    print(f"max LP transform difference={theory_diff:.12g}; confidence noncoverage={uncov}; bound violations across all (covered or not)={bound_fail}")
    print(f"numpy={np.__version__} scipy={scipy.__version__} elapsed={time.perf_counter()-t0:.2f}s; PASS")

if __name__=="__main__":main()
