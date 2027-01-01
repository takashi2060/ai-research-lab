"""Synthetic nonlinear performative calibration; no external data or code."""
import csv, itertools, math, time
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.stats import beta

ROOT=Path(__file__).resolve().parent
Q=np.r_[0., np.linspace(.2,.8,17),1.]
N=8
K=len(Q)
P=1/N
FAMILIES=("wide","polarized","narrow","shifted")
WORLDS=("affine","plus","minus","mixed")
BUDGETS=(192,768,3072)
DESIGNS=("endpoint","equal","center")
POLICIES=("P","R","T","F")
TOL=1e-9
HOLD=4096
# coefficients for [a,m,d] where m=f(.5)
def coef(q):
    q=np.asarray(q)
    return np.array([(1-q)*(1-2*q),4*q*(1-q),q*(2*q-1)])
CQ=coef(Q)
def curve(params,q=Q):
    return params @ coef(q)
def params_of(a,d,k):
    return np.column_stack((a,(a+d)/2+k/4,d))
def kappa(params):
    return 4*params[:,1]-2*(params[:,0]+params[:,2])
def roots(params):
    lo=np.zeros(len(params)); hi=np.ones(len(params))
    for _ in range(48):
        mid=(lo+hi)/2
        f=(params*coef(mid).T).sum(axis=1)
        lo=np.where(f>mid,mid,lo);hi=np.where(f>mid,hi,mid)
    return (lo+hi)/2

def cohort(fam,rep):
    seed=202701011000+100*fam+rep
    r=np.random.default_rng(seed)
    theta=np.sort(np.r_[r.uniform(.02,.22,4),r.uniform(.78,.98,4)] if fam==1 else r.uniform(*{0:(.05,.95),2:(.4,.6),3:(.58,.76)}[fam],8))
    lam=r.uniform(.35,.95,N); mag=lam*r.uniform(.55,.95,N)
    signs=r.permutation(np.array([1]*4+[-1]*4))
    a=(1-lam)*theta+lam;d=(1-lam)*theta
    worlds=[params_of(a,d,k) for k in (np.zeros(N),mag,-mag,mag*signs)]
    return seed,theta,lam,mag,worlds
def sizes(B,design):
    n=B//N
    return {"endpoint":(n//2,0,n//2),"equal":(n//3,n//3,n//3),"center":(n//4,n//2,n//4)}[design]
def training(seed,params,B,design):
    # independent base draws by context and probe; shared across worlds/design/budget.
    rng=np.random.default_rng(seed+20_000_000)
    u=rng.random((N,3,192))
    ns=np.array(sizes(B,design))
    counts=np.array([(u[:,j,:n]<params[:,j,None]).sum(axis=1) if n else np.zeros(N,int) for j,n in enumerate(ns)]).T
    return counts,ns
def fit(count,ns):
    a=count[:,0]/ns[0];d=count[:,2]/ns[2]
    a,d=np.where(a<d,(a+d)/2,a),np.where(a<d,(a+d)/2,d)
    m=np.clip(count[:,1]/ns[1],(a+3*d)/4,(3*a+d)/4) if ns[1] else (a+d)/2
    return np.column_stack([a,m,d])
def cp(count,ns):
    t=.1/(2*N*np.count_nonzero(ns))
    lo=np.zeros((N,3));hi=np.ones((N,3))
    for j,n in enumerate(ns):
        if n:
            k=count[:,j]
            ix=k>0;lo[ix,j]=beta.ppf(t,k[ix],n-k[ix]+1)
            ix=k<n;hi[ix,j]=beta.ppf(1-t,k[ix]+1,n-k[ix])
    return lo,hi
# G x <= b for the box and a+3d<=4m<=3a+d.
G=np.vstack((np.eye(3),-np.eye(3),[1,-4,3],[-3,4,-1]))
IDS=np.array([c for c in itertools.combinations(range(8),3) if abs(np.linalg.det(G[list(c)]))>1e-10])
INV=np.linalg.inv(G[IDS])
def vertices(lo,hi):
    rhs=np.r_[hi,-lo,0.,0.]
    v=np.einsum('kij,kj->ki',INV,rhs[IDS])
    return v[(v@G.T<=rhs+1e-9).all(axis=1)]
def interval(lo,hi):
    outlo=[];outhi=[];fallback=0
    for l,h in zip(lo,hi):
        v=vertices(l,h)
        if not len(v):
            fallback+=1
            v=vertices(np.zeros(3),np.ones(3))
        f=v@CQ
        outlo.append(f.min(axis=0));outhi.append(f.max(axis=0))
    return np.array(outlo),np.array(outhi),fallback
def affine_interval(lo,hi):
    l=lo[:,[0,2]].copy();h=hi[:,[0,2]].copy()
    bad=h[:,0]<l[:,1]
    l[bad]=0;h[bad]=1
    l[:,0]=np.maximum(l[:,0],l[:,1]);h[:,1]=np.minimum(h[:,0],h[:,1])
    return (1-Q)*l[:,0,None]+Q*l[:,1,None],(1-Q)*h[:,0,None]+Q*h[:,1,None]
# policy LP: x>=0 and row sums P, z_j bounds both signed residuals.
Aeq=np.zeros((N,N*K+K))
for i in range(N): Aeq[i,i*K:(i+1)*K]=1
C0=np.r_[np.zeros(N*K),np.ones(K)]
def residual_rows(lo,hi):
    out=np.zeros((2*K,N*K+K))
    for j in range(K):
        out[j,j:N*K:K]=hi[:,j]-Q[j]
        out[K+j,j:N*K:K]=Q[j]-lo[:,j]
        out[j,N*K+j]=out[K+j,N*K+j]=-1
    return out
def brier_coeff(f):
    return f*(1-2*Q)+Q**2
def solve(lo,hi,point,D=None,limit=None):
    A=residual_rows(lo,hi); b=np.zeros(2*K)
    if D is not None:
        A=np.vstack((A,np.r_[D.ravel(),np.zeros(K)])); b=np.r_[b,limit]
    res=linprog(C0,A_ub=A,b_ub=b,A_eq=Aeq,b_eq=np.full(N,P),bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success: raise RuntimeError(res.message)
    # Lexicographic tie break, allow only floating tolerance on primary optimum.
    A=np.vstack((A,C0));b=np.r_[b,res.fun+1e-10]
    r=linprog(np.r_[brier_coeff(point).ravel(),np.zeros(K)],A_ub=A,b_ub=b,A_eq=Aeq,b_eq=np.full(N,P),bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not r.success: raise RuntimeError(r.message)
    x=r.x[:N*K].reshape(N,K)
    assert np.max(np.abs(x.sum(axis=1)-P))<1e-8 and x.min()>-1e-8
    x=np.maximum(x,0);x*=P/x.sum(axis=1,keepdims=True)
    return x
def err(x,f):return float(np.abs((x*(f-Q)).sum(axis=0)).sum())
def upper(x,lo,hi):return float(np.maximum((x*(hi-Q)).sum(axis=0),(x*(Q-lo)).sum(axis=0)).sum())
def resolution(x,z):
    mass=x.sum(0);nz=mass>1e-14;mu=np.mean(z);var=np.var(z)
    if var<1e-15:return 0.
    return float(np.sum(((z@x[:,nz])/mass[nz]-mu)**2*mass[nz])/var)
def twin_lp(fp,fm):
    # exact finite-grid minimax for TWO entire models, not per-bin independently.
    n=N*K+2*K+1; A=np.zeros((4*K+2,n));eq=np.zeros((N,n));eq[:,:N*K]=Aeq[:,:N*K]
    for s,f in enumerate((fp,fm)):
        for j in range(K):
            u=2*s*K+j;v=u+K;t=N*K+s*K+j
            A[u,j:N*K:K]=f[:,j]-Q[j];A[v,j:N*K:K]=Q[j]-f[:,j]
            A[u,t]=A[v,t]=-1
        A[4*K+s,N*K+s*K:N*K+(s+1)*K]=1
        A[4*K+s,-1]=-1
    c=np.zeros(n);c[-1]=1
    res=linprog(c,A_ub=A,b_ub=np.zeros(len(A)),A_eq=eq,b_eq=np.full(N,P),bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success:raise RuntimeError(res.message)
    return res.x[:N*K].reshape(N,K),float(res.fun)

def holdout(x,f,base):
    i,u,v=base
    cdf=np.cumsum(x[i],axis=1)/P
    j=np.minimum((u[:,None]>cdf).sum(1),K-1)
    y=v<f[i,j]
    ee=np.abs(np.bincount(j,weights=y-Q[j],minlength=K)).sum()/len(i)
    return float(ee),float(np.mean((y-Q[j])**2))
def save_csv(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as fo:
        w=csv.DictWriter(fo,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    start=time.monotonic()
    known=[];twins=[];trains=[];total=0;all_examples=[]
    for fi,family in enumerate(FAMILIES):
        raw=[]
        for rep in range(12):
            seed,theta,lam,mag,worlds=cohort(fi,rep)
            fs=[curve(w) for w in worlds]
            affX=solve(fs[0],fs[0],fs[0])
            twinX,twinValue=twin_lp(fs[1],fs[2])
            ep,em=err(twinX,fs[1]),err(twinX,fs[2])
            lower=2*np.sum(twinX*mag[:,None]*Q*(1-Q))
            assert ep+em>=lower-1e-8 and abs(max(ep,em)-twinValue)<1e-8
            twins.append(dict(family=family,seed=seed,minimax=twinValue,eplus=ep,eminus=em,lower=lower,affine_plus=err(affX,fs[1]),affine_minus=err(affX,fs[2]),affine_pair_bound=2*np.sum(affX*mag[:,None]*Q*(1-Q))))
            endpoint_policy={}
            for wi,(world,params,f) in enumerate(zip(WORLDS,worlds,fs)):
                z=roots(params)
                oracle=solve(f,f,f);efloor=err(oracle,f)
                known.append(dict(family=family,seed=seed,world=world,oracle_e=efloor,oracle_rz=resolution(oracle,z),affine_e=err(affX,f),affine_rz=resolution(affX,z),affine_estimated_e=err(affX,fs[0]),kappa_abs=np.mean(abs(kappa(params)))))
                for B in BUDGETS:
                    rng=np.random.default_rng(seed+40_000_000+B)
                    base=(rng.integers(N,size=HOLD),rng.random(HOLD),rng.random(HOLD))
                    for design in DESIGNS:
                        count,ns=training(seed,params,B,design)
                        hats=fit(count,ns);point=curve(hats);zhat=roots(hats)
                        lo,hi=cp(count,ns);L,H,fb=interval(lo,hi)
                        covered=bool(np.all((params>=lo-1e-12)&(params<=hi+1e-12)))
                        assert not covered or (np.min(f-L)>=-1e-8 and np.min(H-f)>=-1e-8)
                        D=(Q-zhat[:,None])**2
                        PP=solve(point,point,point);RR=solve(L,H,point);TT=.5*(PP+RR)
                        dt=float(np.sum(D*TT));FF=solve(L,H,point,D,dt+1e-10)
                        assert upper(FF,L,H)<=upper(TT,L,H)+1e-8 and np.sum(D*FF)<=dt+1e-8
                        if design=="endpoint":
                            if wi==0:endpoint_policy[B]=PP.copy()
                            else:assert np.max(abs(endpoint_policy[B]-PP))<=1e-8
                        methods=list(zip(POLICIES,(PP,RR,TT,FF)))
                        al,ah=affine_interval(lo,hi)
                        if design=="endpoint":methods.append(("A",solve(al,ah,point)))
                        trains.append(dict(family=family,seed=seed,world=world,budget=B,design=design,n0=ns[0],nm=ns[1],n1=ns[2],s0=';'.join(map(str,count[:,0])),sm=';'.join(map(str,count[:,1])),s1=';'.join(map(str,count[:,2])),theta=';'.join(map(str,theta)),a=';'.join(map(str,params[:,0])),m=';'.join(map(str,params[:,1])),d=';'.join(map(str,params[:,2])),covered=int(covered),fallback=fb,kappa_mae=np.mean(abs(kappa(hats)-kappa(params))),root_mae=np.mean(abs(zhat-z)),width=np.mean(H-L)))
                        for name,x in methods:
                            e=err(x,f);u=upper(x,L,H);emp,eb=holdout(x,f,base)
                            assert not covered or e<=u+1e-8
                            raw.append(dict(family=family,seed=seed,world=world,budget=B,design=design,policy=name,e=e,est_e=err(x,point),oracle_e=efloor,u=u,affine_u=upper(x,al,ah) if design=="endpoint" else '',covered=int(covered),fallback=fb,rz=resolution(x,z),rtheta=resolution(x,theta),dist=float(np.sum(D*x)),mix_dist=dt,brier=float(np.sum(x*brier_coeff(f))),hold_e=emp,hold_brier=eb))
                            if rep==0 and wi==1 and B==3072:
                                for i in range(N):
                                    for j in range(K):
                                        if x[i,j]>1e-10:all_examples.append(dict(seed=seed,design=design,policy=name,context=i,q=Q[j],mass=x[i,j],f=f[i,j],estimate=point[i,j],lower=L[i,j],upper=H[i,j]))
        save_csv('results-'+family+'.csv',raw);total+=len(raw)
        print(f"{family}: {len(raw)} policy rows, elapsed={time.monotonic()-start:.2f}s",flush=True)
    save_csv('twins.csv',twins);save_csv('known.csv',known);[save_csv('training-'+fam+'.csv',[row for row in trains if row['family']==fam]) for fam in FAMILIES];save_csv('policy_examples.csv',all_examples)
    print(f"rows={total}, twins={len(twins)}, known={len(known)}, training rows={len(trains)}, heldout outcomes={total*HOLD}, numpy={np.__version__}, scipy={scipy.__version__}, elapsed={time.monotonic()-start:.2f}s")
    assert total==7488 and len(twins)==48 and len(known)==192 and len(trains)==1728
    print("PASS: endpoint policy identity, two-model minimax, CP-covered bounds, F constraints, counts")
if __name__=='__main__':main()
