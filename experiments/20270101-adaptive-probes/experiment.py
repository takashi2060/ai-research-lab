"""Budget-matched two-stage synthetic response probes. All data generated locally."""
import csv,itertools,time
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import beta,chi2
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parent
N=8; MASS=1/N; Q=np.r_[0.,np.linspace(.2,.8,17),1.]; K=len(Q)
PROBES=np.linspace(0,1,5)
FAMILIES=('wide','polarized','narrow','shifted')
WORLDS=('affine','quad+','quad-','cubic+','cubic-','mixed')
DESIGNS=('three','five','split','static-root','adapt-root','adapt-shape')
BUDGETS=(480,1920,7680)
HOLD=4096
OPT={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
def basis(q):
    q=np.asarray(q)
    return np.stack((1-q,q,q*(1-q),q*(1-q)*(2*q-1)),axis=-1)
A=basis(PROBES); V=basis(Q)
def curve(b,q=Q): return b@basis(q).T
def roots(b):
    l=np.zeros(len(b)); h=np.ones(len(b))
    for _ in range(44):
        m=(l+h)/2
        f=(b*basis(m)).sum(axis=1)
        l=np.where(f>m,m,l);h=np.where(f>m,h,m)
    return (l+h)/2
def cohort(fi,rep):
    seed=202701018000+100*fi+rep;r=np.random.default_rng(seed)
    t=np.sort(np.r_[r.uniform(.02,.22,4),r.uniform(.78,.98,4)] if fi==1 else r.uniform(*{0:(.05,.95),2:(.4,.6),3:(.58,.76)}[fi],N))
    lam=r.uniform(.35,.95,N);mag=lam*r.uniform(.55,.95,N)
    a=(1-lam)*t+lam;d=(1-lam)*t;z=np.zeros(N)
    sg=r.permutation([1]*4+[-1]*4);sh=r.permutation([1]*4+[-1]*4)
    return seed,t,[np.column_stack([a,d,k2,k3]) for k2,k3 in [(z,z),(mag,z),(-mag,z),(z,mag),(z,-mag),(.35*mag*sg,.65*mag*sh)]]
def safe_shape(b):
    b=b.copy(); b[:,:2]=b[:,:2].clip(0,1)
    bad=b[:,0]<b[:,1];b[bad,:2]=b[bad,:2].mean(1)[:,None]
    denom=np.abs(b[:,2:]).sum(1); ratio=np.ones(len(b))
    nz=denom>0;ratio[nz]=np.minimum(1,(b[nz,0]-b[nz,1])/denom[nz])
    b[:,2:]*=ratio[:,None];return b
def raw_fit(count,n,degree):
    n=np.asarray(n);count=np.asarray(count);dim=degree+1
    # unused observations have weight zero, so no signal.
    p=((count+.5)/(n+1)).clip(.05,.95)
    weight=n/(p*(1-p)); y=np.divide(count,n,out=np.zeros_like(count,float),where=n>0)
    X=A[:,:dim];info=np.einsum('ij,jk,jl->ikl',weight,X,X)
    cov=np.linalg.inv(info)
    coef=np.einsum('ikl,il->ik',cov,np.einsum('ij,jk->ik',weight*y,X))
    out=np.zeros((len(count),4));out[:,:dim]=coef
    return out,cov
CRIT=chi2.ppf(.95,N)
def degree_select(count,n,max_degree):
    if max_degree==3:
        b,c=raw_fit(count,n,3)
        if np.sum(b[:,3]**2/c[:,3,3])>CRIT:return 3
    b,c=raw_fit(count,n,2)
    if np.sum(b[:,2]**2/c[:,2,2])>CRIT:return 2
    return 1

WEIGHTS=np.array([x for x in itertools.product(range(1,7),repeat=5) if sum(x)==10],float)/10
def choose_weights(p,z,kind):
    p=np.asarray(p).clip(.05,.95)
    inv=np.linalg.inv(np.einsum('wj,jk,jl->wkl',WEIGHTS/(p*(1-p)),A,A))
    if kind=='shape':
        score=inv[:,3,3]+.25*inv[:,2,2]
    else:
        B=basis(np.clip(np.array([z-.1,z,z+.1]),0,1))
        score=np.einsum('jk,wkl,jl->w',B,inv,B)/3
    return WEIGHTS[int(np.argmin(score))]
def integerize(w,n):
    x=w*n;k=np.floor(x+1e-9).astype(int)
    for j in np.argsort(-(x-k),kind='stable')[:n-k.sum()]:k[j]+=1
    assert k.sum()==n
    return k
def counts(u,f,n):
    # n: N×5 integer arrays, each probe has its own independent stream.
    return ((u<f[:,:,None])&(np.arange(u.shape[2])[None,None,:]<n[:,:,None])).sum(2)
def training(seed,b,B,design):
    n=B//N
    rng=np.random.default_rng(seed+50000000)
    p_u=rng.random((N,5,48))
    m_u=np.random.default_rng(seed+60000000).random((N,5,960))
    f=curve(b,PROBES)
    pn=np.zeros((N,5),int)
    if design in ('three','five'):
        w=np.array([1/3,0,1/3,0,1/3]) if design=='three' else np.full(5,.2)
        mn=np.tile(integerize(w,n),(N,1));pc=np.zeros_like(pn)
    else:
        pn[:]=n//20;pc=counts(p_u,f,pn);rem=n-pn[0].sum()
        if design=='split':ws=np.tile(np.full(5,.2),(N,1))
        elif design=='static-root':ws=np.tile(choose_weights(np.full(5,.5),.5,'root'),(N,1))
        else:
            p=(pc+.5)/(pn+1);z=roots(safe_shape(raw_fit(pc,pn,3)[0]))
            ws=np.array([choose_weights(pi,zi,'shape' if design=='adapt-shape' else 'root') for pi,zi in zip(p,z)])
        mn=np.array([integerize(w,rem) for w in ws])
    mc=counts(m_u,f,mn)
    assert np.all((pn+mn).sum(1)==n) and (pn+mn).sum()==B
    return pc,pn,mc,mn

def cp(count,n):
    # same number of candidate observed points in each context by design.
    assert np.all(np.count_nonzero(n,axis=1)==np.count_nonzero(n[0]))
    t=.1/(2*N*np.count_nonzero(n[0]))
    lo=np.zeros_like(count,float);hi=np.ones_like(count,float)
    j=(n>0)&(count>0);lo[j]=beta.ppf(t,count[j],n[j]-count[j]+1)
    j=(n>0)&(count<n);hi[j]=beta.ppf(1-t,count[j]+1,n[j]-count[j])
    return lo,hi
# shape polytope in (a,d,k2,k3): a<=1,d>=0, +/-k2 +/-k3<=a-d, probe box.
G0=np.array([[1,0,0,0],[0,-1,0,0]]+[[-1,1,s,t] for s in [-1,1] for t in [-1,1]],float)
G=np.vstack((G0,A,-A))
IDS=np.array([c for c in itertools.combinations(range(len(G)),4) if abs(np.linalg.det(G[list(c)]))>1e-10])
INV=np.linalg.inv(G[IDS])
def vertices(lo,hi):
    rhs=np.r_[1.,0.,0.,0.,0.,0.,hi,-lo]
    vs=np.einsum('ijk,ik->ij',INV,rhs[IDS])
    return vs[(vs@G.T<=rhs+1e-9).all(1)]
def interval(lo,hi):
    L=[];H=[];fallback=0
    for l,h in zip(lo,hi):
        v=vertices(l,h)
        if not len(v):
            fallback+=1;v=vertices(np.zeros(5),np.ones(5))
        f=v@V.T
        L.append(f.min(0));H.append(f.max(0))
    return np.array(L),np.array(H),fallback

# LP routines adapted from the lab's own preceding nonlinear-calibration experiment.
AEQ=np.zeros((N,N*K+K))
for i in range(N):AEQ[i,i*K:(i+1)*K]=1
C0=np.r_[np.zeros(N*K),np.ones(K)]
def brier_coef(f):return f*(1-2*Q)+Q**2
def solve(lo,hi,point,D=None,limit=None):
    mat=np.zeros((2*K,N*K+K));rhs=np.zeros(2*K)
    for j in range(K):
        mat[j,j:N*K:K]=hi[:,j]-Q[j];mat[K+j,j:N*K:K]=Q[j]-lo[:,j]
        mat[j,N*K+j]=mat[K+j,N*K+j]=-1
    if D is not None:
        mat=np.vstack((mat,np.r_[D.ravel(),np.zeros(K)]));rhs=np.r_[rhs,limit]
    kw=dict(A_eq=AEQ,b_eq=np.full(N,MASS),bounds=(0,None),method='highs',options=OPT)
    res=linprog(C0,A_ub=mat,b_ub=rhs,**kw)
    if not res.success:raise RuntimeError(res.message)
    r=linprog(np.r_[brier_coef(point).ravel(),np.zeros(K)],A_ub=np.vstack((mat,C0)),b_ub=np.r_[rhs,res.fun+1e-10],**kw)
    if not r.success:raise RuntimeError(r.message)
    x=r.x[:N*K].reshape(N,K)
    assert np.max(abs(x.sum(1)-MASS))<1e-8 and x.min()>-1e-8
    x=np.maximum(x,0);x*=MASS/x.sum(1,keepdims=True)
    return x
def err(x,f):return float(np.abs((x*(f-Q)).sum(0)).sum())
def upper(x,L,H):return float(np.maximum((x*(H-Q)).sum(0),(x*(Q-L)).sum(0)).sum())
def resolve(x,z):
    mass=x.sum(0);nz=mass>1e-14;var=np.var(z)
    if var<1e-15:return 0.
    return float(np.sum(((z@x[:,nz])/mass[nz]-np.mean(z))**2*mass[nz])/var)
def holdout(x,f,base):
    i,u,v=base
    j=np.minimum((u[:,None]>np.cumsum(x[i],axis=1)/MASS).sum(1),K-1)
    y=v<f[i,j]
    return float(np.abs(np.bincount(j,weights=y-Q[j],minlength=K)).sum()/len(i)),float(np.mean((y-Q[j])**2))
def flat(a):return ';'.join(map(str,np.asarray(a).ravel()))
def csv_save(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader()
        for row in rows:w.writerow({k:format(v,'.12g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})

def main():
    start=time.monotonic();total=0;train_total=0;known=[];world_data=[];twin_checks=0;maxdu=-1.;maxdd=-1.;covered_viol=0;all_viol=0
    for fi,family in enumerate(FAMILIES):
        results=[];training_rows=[]
        for rep in range(6):
            seed,theta,worlds=cohort(fi,rep);twins={}
            for wi,(world,b) in enumerate(zip(WORLDS,worlds)):
                f=curve(b);z=roots(b);oracle=solve(f,f,f);oe=err(oracle,f);degree=(1,2,2,3,3,3)[wi]
                known.append(dict(seed=seed,family=family,world=world,oracle_e=oe,oracle_rz=resolve(oracle,z),true_degree=degree))
                world_data.append(dict(seed=seed,family=family,world=world,theta=flat(theta),params=flat(b)))
                for B in BUDGETS:
                    rng=np.random.default_rng(seed+70000000+B);base=(rng.integers(N,size=HOLD),rng.random(HOLD),rng.random(HOLD))
                    for design in DESIGNS:
                        pc,pn,mc,mn=training(seed,b,B,design);maxdeg=2 if design=='three' else 3
                        selected=degree_select(mc,mn,maxdeg)
                        full=safe_shape(raw_fit(pc+mc,pn+mn,maxdeg)[0]);est=safe_shape(raw_fit(pc+mc,pn+mn,selected)[0])
                        sf=curve(est);ff=curve(full);zhat=roots(est);zfull=roots(full)
                        lo,hi=cp(mc,mn);L,H,fb=interval(lo,hi)
                        probes=curve(b,PROBES);covered=bool(np.all((probes>=lo-1e-12)&(probes<=hi+1e-12)))
                        assert not covered or (np.min(f-L)>=-1e-8 and np.min(H-f)>=-1e-8)
                        PP=solve(sf,sf,sf);FULL=solve(ff,ff,ff);RR=solve(L,H,sf);TT=(PP+RR)/2
                        D=(Q-zhat[:,None])**2;dt=float(np.sum(TT*D));FF=solve(L,H,sf,D,dt+1e-10)
                        du=upper(FF,L,H)-upper(TT,L,H);dd=float(np.sum(FF*D)-dt)
                        maxdu=max(maxdu,du);maxdd=max(maxdd,dd)
                        assert du<=1e-8 and dd<=1e-8
                        if design=='three':
                            # All observable data and learned policies coincide for affine and cubic twins.
                            if wi==0:twins[B]=(mc.copy(),selected,PP.copy(),FULL.copy(),RR.copy(),FF.copy())
                            elif wi in (3,4):
                                c,s,*xs=twins[B];assert np.array_equal(mc,c) and selected==s and all(np.max(abs(x-y))<=1e-8 for x,y in zip(xs,(PP,FULL,RR,FF)))
                                twin_checks+=1
                        training_rows.append(dict(family=family,seed=seed,world=world,budget=B,design=design,degree=selected,correct=int(selected==degree),covered=int(covered),fallback=fb,mean_width=np.mean(H-L),k3_mae=np.mean(abs(full[:,3]-b[:,3])),k2_mae=np.mean(abs(full[:,2]-b[:,2])),root_full_mae=np.mean(abs(zfull-z)),root_selected_mae=np.mean(abs(zhat-z)),pilot_n=flat(pn),pilot_counts=flat(pc),main_n=flat(mn),main_counts=flat(mc)))
                        for name,x,point in [('P',PP,sf),('full',FULL,ff),('R',RR,sf),('T',TT,sf),('F',FF,sf)]:
                            e=err(x,f);u=upper(x,L,H);he,hb=holdout(x,f,base)
                            covered_viol+=int(covered and e>u+1e-8);all_viol+=int(e>u+1e-8)
                            assert not covered or e<=u+1e-8
                            results.append(dict(family=family,seed=seed,world=world,budget=B,design=design,policy=name,e=e,est_e=err(x,point),u=u,rz=resolve(x,z),rtheta=resolve(x,theta),dist=np.sum(x*D),mixdist=dt,brier=np.sum(x*brier_coef(f)),hold_e=he,hold_brier=hb,oracle_e=oe,covered=int(covered)))
        # Split raw artifacts by family, then by half where necessary.
        for i in range(2):
            half=range(i*3,(i+1)*3)
            csv_save(f'results-{family}-{i+1}.csv',[r for r in results if int(r['seed'])%100 in half])
            csv_save(f'training-{family}-{i+1}.csv',[r for r in training_rows if int(r['seed'])%100 in half])
        total+=len(results);train_total+=len(training_rows)
        print(f'{family}: policies={len(results)}, training={len(training_rows)}, elapsed={time.monotonic()-start:.2f}s',flush=True)
    csv_save('known.csv',known);csv_save('worlds.csv',world_data)
    print(f'policies={total}, training={train_total}, oracle={len(known)}, twin comparisons={twin_checks}, heldout policy outcomes={total*HOLD}, max_du={maxdu}, max_dd={maxdd}, covered violations={covered_viol}, total violations={all_viol}')
    print(f'numpy={np.__version__}, scipy={scipy.__version__}, elapsed={time.monotonic()-start:.2f}s')
    assert (total,train_total,len(known),twin_checks)==(12960,2592,144,144)
    print('PASS: budget, twin identity, confidence-covered bounds, F constraints and output counts')
if __name__=='__main__':main()
