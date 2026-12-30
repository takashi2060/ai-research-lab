"""Budgeted adaptive antithetic endpoint estimation; synthetic deterministic actions."""
from pathlib import Path
import csv
import json
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
FAMILIES=("ladder","chord","modular")
SIZES=(24,48,96)
METHODS=("iid","distance","oracle-rank","frozen-return","online-return","frozen-model","online-model")
BUDGETS=(64,256,1024)
R=256
BLOCK=16
D=4

def graph(family,n,seed):
    rng=np.random.default_rng(seed)
    g=np.zeros((n,n),bool)
    def edge(a,b,on=True): g[a,b]=g[b,a]=on
    def cycle(k,m):
        for i in range(m): edge(k+i,k+(i+1)%m)
    def matching(k,m):
        for _ in range(10000):
            pairs=rng.permutation(m).reshape(-1,2)+k
            if not g[pairs[:,0],pairs[:,1]].any():
                for a,b in pairs: edge(a,b)
                return pairs
        raise RuntimeError("matching")
    if family=="ladder":
        cycle(0,n//2);cycle(n//2,n//2)
        for j in range(n//2): edge(j,j+n//2)
    elif family=="chord":
        cycle(0,n);matching(0,n)
    elif family=="modular":
        cycle(0,n//2);cycle(n//2,n//2)
        a,b=matching(0,n//2)[0];c,d=matching(n//2,n//2)[0]
        edge(a,b,False);edge(c,d,False);edge(a,c);edge(b,d)
    else: raise ValueError(family)
    assert (g.sum(1)==3).all() and np.array_equal(g,g.T)
    order=rng.permutation(n);g=g[np.ix_(order,order)]
    nb=np.array([rng.permutation(np.flatnonzero(g[i] | (np.arange(n)==i))) for i in range(n)],dtype=np.int16)
    dist=np.where(g,1,n+1);np.fill_diagonal(dist,0)
    for k in range(n): dist=np.minimum(dist,dist[:,k,None]+dist[None,k,:])
    assert dist.max()<n
    half=(int(rng.integers(n)),order<n//2,8)
    rand=(int(rng.integers(n)),np.isin(np.arange(n),rng.choice(n,n//4,replace=False)),16)
    return nb,dist,{"half":half,"random":rand}

def oracle_scores(nb,mask,h):
    val=mask.astype(float)
    scores=np.empty((h,len(nb),D),float)
    for t in range(h-1,-1,-1):
        scores[t]=val[nb]
        val=scores[t].mean(-1)
    return scores,val

def model_scores(known,mask,h):
    # Only the partial table enters. Any unobserved action has fixed baseline continuation.
    r,n,_=known.shape
    ri=np.arange(r)[:,None,None]
    idx=np.maximum(known,0)
    val=np.broadcast_to(mask.astype(np.float32),(r,n))
    out=np.empty((h,r,n,D),np.float32)
    observed=known>=0
    for t in range(h-1,-1,-1):
        out[t]=np.where(observed,val[ri,idx],mask.mean())
        val=out[t].mean(-1)
    return out

def opposite(score_x,score_y,u):
    # u is uniform over action IDs, independent of both score arrays.
    ox=np.argsort(score_x,axis=-1,kind="stable")
    oy=np.argsort(score_y,axis=-1,kind="stable")
    rx=(ox==u[...,None]).argmax(-1)
    return np.take_along_axis(oy,(D-1-rx)[...,None],axis=-1)[...,0]

def simulate_block(nb,start,mask,uniforms,scores=None):
    r,k,h,_=uniforms.shape
    x=np.full((r,k,2),start,dtype=np.int16)
    states=np.empty((h+1,r,k,2),np.int16)
    actions=np.empty((h,r,k,2),np.uint8)
    ri=np.arange(r)[:,None]
    states[0]=x
    for t in range(h):
        a=uniforms[:,:,t,0]
        b=uniforms[:,:,t,1] if scores is None else opposite(
            scores[t,ri,x[:,:,0]],scores[t,ri,x[:,:,1]],a)
        actions[t,:,:,0]=a;actions[t,:,:,1]=b
        x=nb[x,actions[t]]
        states[t+1]=x
    return states,actions,mask[x]

def update_known(known,states,actions):
    ri=np.arange(known.shape[0])[:,None,None]
    for t,a in enumerate(actions):
        known[ri,states[t],a]=states[t+1]

def update_return(cnt,success,states,actions,y):
    ri=np.arange(cnt.shape[1])[:,None,None]
    for t,a in enumerate(actions):
        np.add.at(cnt[t],(ri,states[t],a),1)
        np.add.at(success[t],(ri,states[t],a),y)

def run_policy(nb,start,mask,h,dist,uniforms,method,p,budgets=BUDGETS,checksum=False):
    r,m,ht,_=uniforms.shape
    assert ht==h and 2*m==max(budgets)
    n=len(nb);ri=np.arange(r)
    learned=method.startswith(("online","frozen"))
    model=method.endswith("model")
    online=method.startswith("online")
    if learned:
        if model: known=np.full((r,n,D),-1,dtype=np.int16)
        else:
            cnt=np.zeros((h,r,n,D),np.uint16);success=np.zeros_like(cnt)
        score=None
    elif method=="iid": score=None
    elif method=="distance":
        distance=-dist[:,mask].min(1)[nb]
        score=np.broadcast_to(distance[None,None,:,:],(h,r,n,D))
    elif method=="oracle-rank":
        exact,_=oracle_scores(nb,mask,h)
        score=np.broadcast_to(exact[:,None,:,:],(h,r,n,D))
    else: raise ValueError(method)
    moments=np.zeros(r);sums=np.zeros(r);out=[]
    transitions=0;timing=time.perf_counter();pilot_checksum=None;pair_moment=[]
    for off in range(0,m,BLOCK):
        k=min(BLOCK,m-off)
        if learned and off>0 and (off==BLOCK or online):
            score=model_scores(known,mask,h) if model else (success.astype(np.float32)+1)/(cnt.astype(np.float32)+2)
        states,actions,y=simulate_block(nb,start,mask,uniforms[:,off:off+k],score)
        transitions+=r*k*2*h
        z=y.mean(-1);sums+=z.sum(1);moments+=((z-p)**2).sum(1)
        if off==0: pilot_checksum=int(y.sum())
        if learned and (off==0 or online):
            if model: update_known(known,states,actions)
            else: update_return(cnt,success,states,actions,y)
        if 2*(off+k) in budgets:
            b=2*(off+k);pairs=b//2
            est=sums/pairs;iid=p*(1-p)/b
            proxy=float(moments.mean()/pairs**2);direct=float(np.mean((est-p)**2))
            knownfrac=float((known>=0).mean()) if learned and model else float("nan")
            coverage=float((cnt>0).mean()) if learned and not model else float("nan")
            out.append(dict(budget=b,proxy_mse=proxy,direct_mse=direct,
                            ratio=proxy/iid if iid else float("nan"),direct_ratio=direct/iid if iid else float("nan"),
                            bias=float(est.mean()-p),known_fraction=knownfrac,return_coverage=coverage,
                            transitions=transitions,seconds=time.perf_counter()-timing,pilot_success=pilot_checksum))
            assert transitions==r*b*h
            if checksum: pair_moment.append((est.copy(),moments.copy()))
    return (out,pair_moment) if checksum else out

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    all_rows=[];graphs=[];t0=time.perf_counter()
    for fi,fam in enumerate(FAMILIES):
        for ni,n in enumerate(SIZES):
            for gi in range(3):
                seed=202612301+1000*fi+100*ni+gi
                nb,dist,targets=graph(fam,n,seed)
                graphs.append(dict(family=fam,n=n,seed=seed,neighbors=nb.tolist(),targets={k:dict(start=s,mask=np.flatnonzero(v).tolist(),h=h) for k,(s,v,h) in targets.items()}))
                for ti,(target,(start,mask,h)) in enumerate(targets.items()):
                    _,val=oracle_scores(nb,mask,h);p=float(val[start])
                    P=np.eye(n)[nb].mean(1)
                    assert abs((np.linalg.matrix_power(P,h)@mask)[start]-p)<1e-12
                    rngseed=seed*10+ti
                    rng=np.random.default_rng(rngseed)
                    uniforms=rng.integers(D,size=(R,max(BUDGETS)//2,h,2),dtype=np.uint8)
                    pilots=[]
                    for method in METHODS:
                        rows=run_policy(nb,start,mask,h,dist,uniforms,method,p)
                        for row in rows:
                            all_rows.append(dict(family=fam,n=n,seed=seed,target=target,start=start,h=h,rngseed=rngseed,reps=R,p=p,eligible=int(.1<=p<=.9),method=method,**row))
                        if method=="iid" or method.startswith(("frozen","online")):
                            pilots.append(rows[0]["pilot_success"])
                    assert len(set(pilots))==1
                print(f"{fam} n={n} seed={seed} elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    assert len(all_rows)==54*len(METHODS)*len(BUDGETS)
    write_csv(ROOT/"results.csv",all_rows)
    (ROOT/"graphs.json").write_text(json.dumps(graphs,separators=(",",":"))+"\n")
    print(f"rows={len(all_rows)}, cells=54, methods=7, reps={R}, maximum paths per repetition={max(BUDGETS)}")
    print(f"actual simulated transitions (max budget each cell/method)={sum(row['transitions'] for row in all_rows if row['budget']==max(BUDGETS))}")
    print(f"numpy={np.__version__}, elapsed={time.perf_counter()-t0:.1f}s; assertions passed")
if __name__=="__main__": main()
