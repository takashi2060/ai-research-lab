"""Conditional transition-noise coupling, with online action CV."""
import csv
import json
import time
import itertools
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
FAMILIES=("ladder","chord","modular")
SIZES=(24,48)
SLIPS=(.15,.50)
BUDGETS=(64,256,1024)
R=96
D=4
BLOCK=32
MODES=("opaque","independent","common-id","reverse-id","rank-noise","oracle-rank")
ESTIMATORS=("raw","CV","oracle-CV")

def graph(family,n,seed):
    rng=np.random.default_rng(seed)
    g=np.zeros((n,n),bool)
    def edge(a,b,on=True): g[a,b]=g[b,a]=on
    def cycle(k,m):
        for i in range(m): edge(k+i,k+(i+1)%m)
    def match(k,m):
        for _ in range(10000):
            pairs=rng.permutation(m).reshape(-1,2)+k
            if not g[pairs[:,0],pairs[:,1]].any():
                for a,b in pairs: edge(a,b)
                return pairs
        raise RuntimeError("matching")
    if family=="ladder":
        cycle(0,n//2);cycle(n//2,n//2)
        for j in range(n//2):edge(j,j+n//2)
    elif family=="chord":
        cycle(0,n);match(0,n)
    elif family=="modular":
        cycle(0,n//2);cycle(n//2,n//2)
        a,b=match(0,n//2)[0];c,d=match(n//2,n//2)[0]
        edge(a,b,False);edge(c,d,False);edge(a,c);edge(b,d)
    else:raise ValueError(family)
    assert (g.sum(1)==3).all() and np.array_equal(g,g.T)
    order=rng.permutation(n);g=g[np.ix_(order,order)]
    nb=np.array([rng.permutation(np.flatnonzero(g[i] | (np.arange(n)==i))) for i in range(n)],dtype=np.int16)
    return nb,{"half":(int(rng.integers(n)),order<n//2,8),
               "random":(int(rng.integers(n)),np.isin(np.arange(n),rng.choice(n,n//4,replace=False)),16)}

def oracle_q(nb,mask,h,delta):
    v=mask.astype(np.float64)
    q=np.empty((h,len(nb),D),np.float64)
    for t in range(h-1,-1,-1):
        raw=v[nb]
        q[t]=(1-delta)*raw+delta*raw.mean(-1,keepdims=True)
        v=raw.mean(-1) # unconditional action-uniform marginal independent of delta
        np.testing.assert_allclose(q[t].mean(-1),v,atol=1e-15,rtol=0)
    return q,v

def model_q(count,mask,h,alpha=1.):
    # Compact observed support: only counts from actual transitions, never nb.
    r,n,_,_=count.shape
    support=count.sum(axis=2,dtype=np.uint32)>0
    assert support.sum(-1).max()<=D
    ids=np.argsort(~support,axis=-1,kind="stable")[:,:,:D]
    c=np.take_along_axis(count,ids[:,:,None,:],axis=-1).astype(np.float32)
    total=c.sum(-1,keepdims=True)
    denom=total+alpha
    weights=np.divide(c,denom,out=np.zeros_like(c),where=denom>0)
    missing=np.where(denom[...,0]>0,alpha/np.maximum(denom[...,0],1e-20),1.)
    ri=np.arange(r)[:,None,None]
    v=np.broadcast_to(mask.astype(np.float32),(r,n))
    out=np.empty((h,r,n,D),np.float32)
    for t in range(h-1,-1,-1):
        nextv=v[ri,ids]
        out[t]=np.einsum("rnab,rnb->rna",weights,nextv)+missing*mask.mean()
        v=out[t].mean(-1)
    return out

def conditional_sample(a,u,order,k):
    """Each ordering is a permutation of latent simulator inputs b."""
    weights=k+(80-4*k)*(a[...,None]==order)
    index=(u[...,None]>=np.cumsum(weights,axis=-1)).sum(-1)
    return np.take_along_axis(order,index[...,None],axis=-1)[...,0]

def scores_from_known(known,mask,h):
    r,n,d=known.shape
    ri=np.arange(r)[:,None,None]
    v=np.broadcast_to(mask.astype(np.float32),(r,n))
    out=np.empty((h,r,n,d),np.float32)
    for t in range(h-1,-1,-1):
        out[t]=np.where(known>=0,v[ri,np.maximum(known,0)],mask.mean())
        v=out[t].mean(-1)
    return out

def exact_scores(nb,mask,h):
    v=mask.astype(np.float64)
    out=np.empty((h,len(nb),D),np.float64)
    for t in range(h-1,-1,-1):
        out[t]=v[nb];v=out[t].mean(-1)
    return out

def increment(q,a):
    return np.take_along_axis(q,a[...,None],axis=-1)[...,0]-q.mean(-1,dtype=np.float64)

def simulate(nb,start,mask,actions,tickets,delta,k,q,scores,oq,os,mode):
    r,m,h,_=actions.shape
    x=np.full((r,m,2),start,np.int16)
    st=np.empty((h+1,r,m,2),np.int16);st[0]=x
    bs=np.empty((h,r,m,2),np.uint8)
    cv=np.zeros((r,m,2),np.float64);oracle=np.zeros_like(cv)
    ri=np.arange(r)[:,None,None]
    ids=np.broadcast_to(np.arange(D),x.shape+(D,))
    for t in range(h):
        a=actions[:,:,t,:]
        u=tickets[:,:,t,:].copy()
        order=ids
        if q is not None:
            values=q[t,ri,x]
            cv+=increment(values,a)
            if mode=="common-id":u[:,:,1]=u[:,:,0]
            elif mode in ("reverse-id","rank-noise","oracle-rank"):
                u[:,:,1]=79-u[:,:,0]
                if mode=="rank-noise":order=np.argsort(scores[t,ri,x],axis=-1,kind="stable")
                elif mode=="oracle-rank":order=np.argsort(os[t,x],axis=-1,kind="stable")
        oracle+=increment(oq[t,x],a)
        b=conditional_sample(a,u,order,k);bs[t]=b
        x=nb[x,b];st[t+1]=x
    y=mask[x].astype(np.float64)
    return st,bs,(y,y-cv,y-oracle)

def run(nb,start,mask,h,delta,actions,tickets,mode,p,oq,os,budgets=BUDGETS):
    r,m,_,_=actions.shape;n=len(nb)
    ri=np.arange(r)[:,None,None]
    known=np.full((r,n,D),-1,np.int16)
    count=np.zeros((r,n,D,n),np.uint16) if mode=="opaque" else None
    sums=np.zeros((3,r));moments=np.zeros_like(sums)
    rows=[];pilot=None;transitions=0
    t0=time.perf_counter()
    for off in range(0,m,BLOCK):
        kk=min(BLOCK,m-off);k=round(delta*20)
        scores=q=None
        if off:
            if count is not None:q=model_q(count,mask,h)
            else:
                scores=scores_from_known(known,mask,h)
                q=(1-delta)*scores+delta*scores.mean(-1,keepdims=True)
        a=actions[:,off:off+kk];u=tickets[:,off:off+kk]
        st,bs,arr=simulate(nb,start,mask,a,u,delta,k,q,scores,oq,os,mode)
        if off==0:pilot=st.copy()
        for j,z in enumerate(arr):
            z=z.mean(-1)
            sums[j]+=z.sum(1);moments[j]+=((z-p)**2).sum(1)
        for t,b in enumerate(bs):
            if count is None:
                known[ri,st[t],b]=st[t+1]
            else:
                np.add.at(count,(ri,st[t],a[:,:,t,:],st[t+1]),1)
        transitions+=r*kk*2*h
        B=2*(off+kk)
        if B in budgets:
            assert transitions==r*B*h
            if count is not None:assert count.sum(dtype=np.uint64)==transitions
            else:
                # Diagnostic only; never used in learning.
                assert np.array_equal(known[known>=0],np.broadcast_to(nb,known.shape)[known>=0])
            est=sums/(B//2);ref=p*(1-p)/B
            coverage=float((known>=0).mean()) if count is None else float((count.sum(-1)>0).mean())
            for j,name in enumerate(ESTIMATORS):
                proxy=moments[j].mean()/(B//2)**2
                direct=np.mean((est[j]-p)**2)
                rows.append(dict(budget=B,estimator=name,ratio=proxy/ref if ref else float("nan"),
                                 direct_ratio=direct/ref if ref else float("nan"),bias=est[j].mean()-p,
                                 mse=direct,proxy=proxy,coverage=coverage,seconds=time.perf_counter()-t0,
                                 transitions=transitions))
    return rows,pilot

def verify_marginals():
    u=np.arange(80)
    for k in (3,10):
        for a in range(D):
            for perm in itertools.permutations(range(D)):
                order=np.broadcast_to(perm,(80,D));a0=np.full(80,a)
                for u0 in (u,79-u):
                    b=conditional_sample(a0,u0,order,k)
                    wanted=np.full(D,k);wanted[a]=80-3*k
                    np.testing.assert_array_equal(np.bincount(b,minlength=4),wanted)

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    verify_marginals()
    rows=[];graphs=[];t0=time.perf_counter();total=0
    for fi,fam in enumerate(FAMILIES):
        for ni,n in enumerate(SIZES):
            for gi in range(2):
                seed=202612319000+1000*fi+100*ni+gi
                nb,targets=graph(fam,n,seed)
                target=("half","random")[gi];start,mask,h=targets[target]
                rngseed=seed*10+gi
                rng=np.random.default_rng(rngseed)
                shape=(R,max(BUDGETS)//2,h,2)
                actions=rng.integers(D,size=shape,dtype=np.uint8)
                tickets=rng.integers(80,size=shape,dtype=np.uint8)
                os=exact_scores(nb,mask,h)
                graphs.append(dict(family=fam,n=n,seed=seed,target=target,start=start,
                                    mask=np.flatnonzero(mask).tolist(),h=h,neighbors=nb.tolist()))
                P=np.eye(n)[nb].mean(1)
                for delta in SLIPS:
                    oq,val=oracle_q(nb,mask,h,delta);p=float(val[start])
                    assert abs((np.linalg.matrix_power(P,h)@mask)[start]-p)<1e-12
                    meta=dict(family=fam,n=n,seed=seed,target=target,start=start,h=h,
                              delta=delta,rngseed=rngseed,reps=R,p=p,eligible=int(.1<=p<=.9))
                    prev=None
                    for mode in MODES:
                        rr,pilot=run(nb,start,mask,h,delta,actions,tickets,mode,p,oq,os)
                        if prev is not None:np.testing.assert_array_equal(pilot,prev)
                        prev=pilot
                        rows.extend(dict(**meta,mode=mode,**x) for x in rr)
                        total+=R*max(BUDGETS)*h
                print(f"{fam} n={n} seed={seed} p={p:.5f} elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    assert len(rows)==24*6*3*3
    write_csv(ROOT/"results.csv",rows)
    (ROOT/"graphs.json").write_text(json.dumps(graphs,separators=(",",":"))+"\n")
    print(f"rows={len(rows)}, cells=24, reps={R}, total transition calls={total}, elapsed={time.perf_counter()-t0:.1f}s numpy={np.__version__}; assertions passed")

if __name__=="__main__":main()
