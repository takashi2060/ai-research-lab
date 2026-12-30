"""Original finite-horizon antithetic-walk experiment. Python + NumPy."""
import csv
import itertools
import json
import time
from pathlib import Path
import numpy as np

D = 4
N = 24
HORIZONS = (4, 8, 16)
FAMILIES = ("ladder", "chord", "modular")
METHODS = ("iid", "reverse", "local", "distance", "rank", "optimal")
PERMS = np.array(list(itertools.permutations(range(D))), dtype=np.int64)
PERM_MAT = np.eye(D)[PERMS]

def graph(family, seed):
    rng = np.random.default_rng(seed)
    g = np.zeros((N,N), dtype=bool)
    def edge(a,b, value=True):
        g[a,b] = g[b,a] = value
    def cycle(offset, size):
        for i in range(size): edge(offset+i, offset+(i+1)%size)
    def matching(offset, size):
        for _ in range(10000):
            pairs=rng.permutation(size).reshape(-1,2)+offset
            if not g[pairs[:,0],pairs[:,1]].any():
                for a,b in pairs: edge(a,b)
                return pairs
        raise RuntimeError("matching not found")
    if family=="ladder":
        cycle(0,12);cycle(12,12)
        for i in range(12): edge(i,i+12)
    elif family=="chord":
        cycle(0,N);matching(0,N)
    elif family=="modular":
        cycle(0,12);cycle(12,12)
        a,b=matching(0,12)[0];c,d=matching(12,12)[0]
        edge(a,b,False);edge(c,d,False);edge(a,c);edge(b,d)
    else: raise ValueError(family)
    assert (g.sum(1)==3).all()
    order=rng.permutation(N)
    g=g[np.ix_(order,order)]
    nb=np.array([np.flatnonzero(g[i] | (np.arange(N)==i)) for i in range(N)])
    dist=np.where(g,1,N+1)
    np.fill_diagonal(dist,0)
    for k in range(N): dist=np.minimum(dist,dist[:,k,None]+dist[None,k,:])
    assert dist.max()<N
    targets={}
    start=int(rng.integers(N)); targets["half"]=(start,order<12)
    start=int(rng.integers(N)); far=np.argsort(dist[start],kind="stable")[-6:]
    targets["far"]=(start,np.isin(np.arange(N),far))
    start=int(rng.integers(N)); targets["random"]=(start,np.isin(np.arange(N),rng.choice(N,6,replace=False)))
    return nb,dist,targets

def matrix(nb):
    return np.eye(len(nb))[nb].mean(axis=1)

def costs(v, nb):
    return v[nb[:,None,:,None], nb[None,:,None,:]]

def reverse_rank(score, nb):
    # mapping[i,j,a] = choice index for j, given choice a for i.
    order=np.argsort(score[nb],axis=1,kind="stable")
    inverse=np.argsort(order,axis=1)
    return order[np.arange(len(nb))[None,:,None], (D-1-inverse)[:,None,:]]

def evaluate(nb, dist, mask, max_h):
    n=len(nb)
    p=mask.astype(float)
    v={m:np.outer(p,p) for m in METHODS}
    history={m:[] for m in METHODS if m!="iid"}
    snapshots={}
    local=reverse_rank(p,nb)
    distance=reverse_rank(-dist[:,mask].min(axis=1),nb)
    reverse=np.broadcast_to(np.arange(D)[::-1],(n,n,D))
    ii=np.arange(n)[:,None,None]
    jj=np.arange(n)[None,:,None]
    k=np.arange(D)
    for h in range(1,max_h+1):
        rank=reverse_rank(p,nb)
        plans={"reverse":reverse,"local":local,"distance":distance,"rank":rank}
        # Bellman step: all 24 vertices of the doubly stochastic coupling polytope.
        options=np.einsum("ijab,pab->ijp",costs(v["optimal"],nb),PERM_MAT)/D
        arg=options.argmin(axis=-1)
        plans["optimal"]=PERMS[arg]
        v["iid"]=costs(v["iid"],nb).mean(axis=(-2,-1))
        for m, plan in plans.items():
            v[m]=costs(v[m],nb)[ii,jj,k,plan].mean(axis=-1)
            history[m].append(plan.copy())
        p=p[nb].mean(axis=1)
        if h in HORIZONS or h==max_h:
            snapshots[h]=(p.copy(),{m:x.copy() for m,x in v.items()})
    return snapshots,history

def metrics(p,q):
    vi=p*(1-p)/2
    var=vi+(q-p*p)/2
    assert q>=max(0,2*p-1)-1e-12 and q<=p+1e-12
    ratio=var/vi if vi>1e-14 else float("nan")
    bound=(vi+(max(0,2*p-1)-p*p)/2)/vi if vi>1e-14 else float("nan")
    return var,ratio,bound

def forward(nb,start,h,plan=None):
    """Independent forward probability mass propagation, not Bellman recursion."""
    n=len(nb)
    joint=np.zeros((n,n));joint[start,start]=1
    for t in range(h):
        nxt=np.zeros_like(joint)
        for i,j in np.argwhere(joint>0):
            if plan is None:
                for a in nb[i]:
                    for b in nb[j]: nxt[a,b]+=joint[i,j]/(D*D)
            else:
                for a,b in zip(nb[i],nb[j,plan[h-1-t][i,j]]):
                    nxt[a,b]+=joint[i,j]/D
        joint=nxt
    return joint

def simulate(nb,start,h,mask,plan,seed,n_trials=20000):
    rng=np.random.default_rng(seed)
    x=np.full(n_trials,start);y=x.copy()
    for t in range(h):
        u=rng.integers(D,size=n_trials)
        w=rng.integers(D,size=n_trials) if plan is None else plan[h-1-t][x,y,u]
        x,y=nb[x,u],nb[y,w]
    a,b=mask[x].astype(float),mask[y].astype(float)
    return (a+b)*.5, a*b

def write_csv(path,rows):
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def main():
    out=Path(__file__).resolve().parent
    rows=[];audits=[]; graphs=[];start_time=time.perf_counter()
    max_err=0
    for fi,family in enumerate(FAMILIES):
        for gi in range(10):
            seed=602600+100*fi+gi
            nb,dist,targets=graph(family,seed)
            graphs.append(dict(family=family,seed=seed,neighbors=nb.tolist(),targets={k:dict(start=s,mask=np.flatnonzero(m).tolist()) for k,(s,m) in targets.items()}))
            P=matrix(nb)
            for target,(start,mask) in targets.items():
                snaps,plans=evaluate(nb,dist,mask,max(HORIZONS))
                for h in HORIZONS:
                    ps,v=snaps[h];p=float(ps[start])
                    exact_p=(np.linalg.matrix_power(P,h)@mask)[start]
                    assert abs(p-exact_p)<1e-12
                    assert np.max(np.abs(v["iid"]-np.outer(ps,ps)))<1e-12
                    for m in METHODS:
                        q=float(v[m][start,start])
                        var,ratio,bound=metrics(p,q)
                        assert v["optimal"][start,start]<=q+1e-12
                        rows.append(dict(family=family,seed=seed,target=target,start=start,horizon=h,method=m,p=p,q=q,variance=var,ratio=ratio,bound_ratio=bound,eligible=int(.1<=p<=.9)))
                        if gi<2 and target=="half" and h==8:
                            plan=None if m=="iid" else plans[m]
                            j=forward(nb,start,h,plan)
                            single=np.linalg.matrix_power(P,h)[start]
                            err=max(np.max(np.abs(j.sum(axis=0)-single)),np.max(np.abs(j.sum(axis=1)-single)),abs(j[np.ix_(mask,mask)].sum()-q))
                            max_err=max(max_err,err)
                            assert err<1e-12 and abs(j.sum()-1)<1e-12
                            samples,both=simulate(nb,start,h,mask,plan,seed+999)
                            # Raw second moment has support {0,.25,1}; verify separately.
                            expected2=var+p*p
                            for observed,expected in [(samples,p),(samples**2,expected2),(both,q)]:
                                assert abs(observed.mean()-expected)<=4*observed.std(ddof=1)/np.sqrt(len(observed))+.002
                            audits.append(dict(family=family,seed=seed,target=target,horizon=h,method=m,p=p,q=q,var=var,mc_p=float(samples.mean()),mc_q=float(both.mean()),mc_var=float(samples.var()),forward_error=float(err),n_trials=len(samples)))
    write_csv(out/"results.csv",rows);write_csv(out/"audits.csv",audits)
    (out/"graphs.json").write_text(json.dumps(graphs,separators=(",",":"))+"\n")
    assert len(rows)==270*len(METHODS) and len(audits)==36
    print(f"rows={len(rows)}, cells={len(rows)//len(METHODS)}, forward + Monte Carlo audits={len(audits)}, simulated pairs={sum(a['n_trials'] for a in audits)}")
    print(f"max forward discrepancy={max_err:.3g}, elapsed={time.perf_counter()-start_time:.3f}s")
    print(f"Python + NumPy {np.__version__}; all assertions passed")
if __name__=="__main__":
    main()
