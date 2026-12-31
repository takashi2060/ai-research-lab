"""Predictable action control variates for synthetic random walks."""
import csv
import json
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
FAMILIES=("ladder","chord","modular")
SIZES=(24,48)
SLIPS=(0.,.15,.5)
BUDGETS=(64,256,1024)
R=128
D=4
BLOCK=16
MODES=("iid","anti")
ESTIMATORS=("raw","CV","plugin","oracle-CV")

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

def opposite(sx,sy,u):
    ox=np.argsort(sx,axis=-1,kind="stable")
    oy=np.argsort(sy,axis=-1,kind="stable")
    rx=(ox==u[...,None]).argmax(-1)
    return np.take_along_axis(oy,(D-1-rx)[...,None],axis=-1)[...,0]

def increment(q,a):
    # Mean in float64 ensures centered arithmetic even for learned float32 Q.
    return np.take_along_axis(q,a[...,None],axis=-1)[...,0]-q.mean(-1,dtype=np.float64)

def simulate(nb,start,mask,u,slip,replacement,q,oq,mode):
    r,k,h,_=u.shape
    x=np.full((r,k,2),start,np.int16)
    st=np.empty((h+1,r,k,2),np.int16);st[0]=x
    ac=np.empty((h,r,k,2),np.uint8)
    cv=np.zeros((r,k,2),np.float64);oracle=np.zeros_like(cv)
    ri=np.arange(r)[:,None,None]
    for t in range(h):
        a=u[:,:,t,:].copy()
        if q is not None:
            values=q[t,ri,x]
            if mode=="anti": a[:,:,1]=opposite(values[:,:,0],values[:,:,1],a[:,:,0])
            cv+=increment(values,a)
        oracle+=increment(oq[t][x],a)
        ac[t]=a
        chosen=np.where(slip[:,:,t,:],replacement[:,:,t,:],a)
        x=nb[x,chosen];st[t+1]=x
    y=mask[x].astype(np.float64)
    return st,ac,y,y-cv,y-oracle

def update(count,st,ac):
    ri=np.arange(count.shape[0])[:,None,None]
    for t,a in enumerate(ac):
        np.add.at(count,(ri,st[t],a,st[t+1]),1)

def streams(seed,r,m,h):
    rng=np.random.default_rng(seed)
    shape=(r,m,h,2)
    return rng.integers(D,size=shape,dtype=np.uint8),rng.random(shape,dtype=np.float32),rng.integers(D,size=shape,dtype=np.uint8)

def run(nb,start,mask,h,delta,u,slip,rep,mode,p,oq,budgets=BUDGETS,debug=False):
    r,m,ht,_=u.shape;assert ht==h and m*2==max(budgets)
    n=len(nb);count=np.zeros((r,n,D,n),np.uint16)
    names=("raw","CV","oracle-CV")
    sums=np.zeros((3,r));moments=np.zeros_like(sums)
    rows=[];timings=[];fit_time=sim_time=update_time=0.;transitions=0;pilot=None
    t0=time.perf_counter();q=None
    debug_arrays=[]
    for off in range(0,m,BLOCK):
        k=min(BLOCK,m-off)
        if off:
            t=time.perf_counter();q=model_q(count,mask,h);fit_time+=time.perf_counter()-t
        t=time.perf_counter()
        st,ac,y,adj,oracle=simulate(nb,start,mask,u[:,off:off+k],slip[:,off:off+k],rep[:,off:off+k],q,oq,mode)
        sim_time+=time.perf_counter()-t
        if off==0:pilot=y.copy()
        for j,arr in enumerate((y,adj,oracle)):
            z=arr.mean(-1)
            sums[j]+=z.sum(1);moments[j]+=((z-p)**2).sum(1)
        t=time.perf_counter();update(count,st,ac);update_time+=time.perf_counter()-t
        transitions+=r*k*2*h
        b=2*(off+k)
        if b in budgets:
            assert transitions==r*b*h
            assert int(count.sum(dtype=np.uint64))==transitions
            pairs=b//2;est=sums/pairs;ref=p*(1-p)/b
            for j,name in enumerate(names):
                direct=np.mean((est[j]-p)**2)
                proxy=moments[j].mean()/pairs**2
                rows.append(dict(budget=b,estimator=name,ratio=float(proxy/ref) if ref else float("nan"),
                                 direct_ratio=float(direct/ref) if ref else float("nan"),
                                 bias=float(est[j].mean()-p),mse=float(direct),proxy=float(proxy)))
            t=time.perf_counter();final_q=model_q(count,mask,h);fit_time+=time.perf_counter()-t
            plug=final_q[0,:,start].mean(-1,dtype=np.float64)
            direct=np.mean((plug-p)**2)
            rows.append(dict(budget=b,estimator="plugin",ratio=float("nan"),direct_ratio=float(direct/ref) if ref else float("nan"),
                             bias=float(plug.mean()-p),mse=float(direct),proxy=float("nan")))
            timings.append(dict(budget=b,transitions=transitions,seconds=time.perf_counter()-t0,fit_seconds=fit_time,
                                simulate_seconds=sim_time,update_seconds=update_time,known_action_fraction=float((count.sum(-1)>0).mean())))
            if debug:debug_arrays.append((est.copy(),plug.copy()))
    return rows,timings,pilot,debug_arrays

def raw_replay(nb,start,mask,u,slip,rep,budgets=BUDGETS):
    r,m,h,_=u.shape;sums=np.zeros(r);t0=time.perf_counter();out=[]
    for off in range(0,m,BLOCK):
        k=min(BLOCK,m-off)
        x=np.full((r,k,2),start,np.int16)
        for t in range(h):
            a=np.where(slip[:,off:off+k,t,:],rep[:,off:off+k,t,:],u[:,off:off+k,t,:])
            x=nb[x,a]
        sums+=mask[x].mean(-1).sum(1)
        if 2*(off+k) in budgets:out.append((2*(off+k),sums.copy()/(off+k),time.perf_counter()-t0))
    return out

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    rows=[];times=[];graphs=[];t0=time.perf_counter();transition_count=0;replay_count=0
    for fi,fam in enumerate(FAMILIES):
        for ni,n in enumerate(SIZES):
            for gi in range(2):
                seed=202612310+1000*fi+100*ni+gi
                nb,targets=graph(fam,n,seed)
                graphs.append(dict(family=fam,n=n,seed=seed,neighbors=nb.tolist(),targets={k:dict(start=s,mask=np.flatnonzero(v).tolist(),h=h) for k,(s,v,h) in targets.items()}))
                for ti,(target,(start,mask,h)) in enumerate(targets.items()):
                    rngseed=seed*10+ti
                    u,draw,replace=streams(rngseed,R,max(BUDGETS)//2,h)
                    for delta in SLIPS:
                        oq,val=oracle_q(nb,mask,h,delta);p=float(val[start])
                        P=np.eye(n)[nb].mean(1)
                        assert abs((np.linalg.matrix_power(P,h)@mask)[start]-p)<1e-12
                        slip=draw<delta
                        meta=dict(family=fam,n=n,seed=seed,target=target,start=start,h=h,delta=delta,rngseed=rngseed,reps=R,p=p,eligible=int(.1<=p<=.9))
                        prevpilot=None
                        for mode in MODES:
                            a,b,pilot,debug=run(nb,start,mask,h,delta,u,slip,replace,mode,p,oq,debug=(mode=="iid"))
                            if prevpilot is not None:np.testing.assert_array_equal(pilot,prevpilot)
                            prevpilot=pilot
                            rows.extend(dict(**meta,mode=mode,**x) for x in a)
                            times.extend(dict(**meta,mode=mode,**x) for x in b)
                            transition_count+=b[-1]["transitions"]
                            if mode=="iid":
                                rr=raw_replay(nb,start,mask,u,slip,replace)
                                for (budget,est,secs),(v,plug) in zip(rr,debug):
                                    np.testing.assert_array_equal(est,v[0])
                                    times.append(dict(**meta,mode="iid-raw-only",budget=budget,transitions=R*budget*h,seconds=secs,fit_seconds=0.,simulate_seconds=secs,update_seconds=0.,known_action_fraction=float("nan")))
                                    replay_count+=1
                print(f"{fam} n={n} seed={seed} elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    assert len(rows)==72*8*3 and replay_count==72*3
    write_csv(ROOT/"results.csv",rows);write_csv(ROOT/"timings.csv",times)
    (ROOT/"graphs.json").write_text(json.dumps(graphs,separators=(",",":"))+"\n")
    print(f"rows={len(rows)}, cells=72, reps={R}, collection transitions={transition_count}, raw replay budgets={replay_count}, raw replay transitions={transition_count//2}")
    print(f"numpy={np.__version__}, elapsed={time.perf_counter()-t0:.1f}s; all assertions passed")
if __name__=="__main__":main()
