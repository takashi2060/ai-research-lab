"""Post-protocol audit: can a partial model estimate p without sampling error?"""
import numpy as np
from experiment import *

def estimate_known(known,mask,h,start):
    r,n,_=known.shape
    ri=np.arange(r)[:,None,None]
    idx=np.maximum(known,0)
    seen=known>=0
    vals=np.broadcast_to(mask.astype(float),(3,r,n)).copy()
    fills=(mask.mean(),0.,1.)
    for _ in range(h):
        vals=np.array([np.where(seen,vals[i][ri,idx],fill).mean(-1) for i,fill in enumerate(fills)])
    return vals[:, :, start]

def audit(nb,start,mask,h,dist,uniforms,mode,p):
    r,m,_,_=uniforms.shape
    known=np.full((r,len(nb),D),-1,np.int16);sums=np.zeros(r)
    out=[]
    for off in range(0,m,BLOCK):
        k=min(BLOCK,m-off)
        score=model_scores(known,mask,h) if off and mode=="online-model" else None
        st,ac,y=simulate_block(nb,start,mask,uniforms[:,off:off+k],score)
        update_known(known,st,ac)
        sums+=y.sum(axis=(1,2))
        b=2*(off+k)
        if b in BUDGETS:
            plug,lo,hi=estimate_known(known,mask,h,start)
            assert np.all(lo<=p+1e-12) and np.all(hi>=p-1e-12)
            assert np.all((lo<=plug+1e-12)&(plug<=hi+1e-12))
            assert np.all(np.abs(plug[hi==lo]-p)<1e-12)
            iid=p*(1-p)/b
            exp=sums/b
            out.append(dict(budget=b,plug_ratio=float(np.mean((plug-p)**2)/iid) if iid else float("nan"),
                            plug_bias=float(np.mean(plug-p)),
                            sample_direct_ratio=float(np.mean((exp-p)**2)/iid) if iid else float("nan"),
                            exact_fraction=float((hi==lo).mean()),
                            interval_width=float((hi-lo).mean()),known_frac=float((known>=0).mean())))
    return out

def main():
    rows=[]
    for fi,fam in enumerate(FAMILIES):
        for ni,n in enumerate(SIZES):
            seed=202612301+1000*fi+100*ni
            nb,dist,targets=graph(fam,n,seed)
            for ti,(target,(start,mask,h)) in enumerate(targets.items()):
                _,v=oracle_scores(nb,mask,h);p=float(v[start])
                rngseed=seed*10+ti
                u=np.random.default_rng(rngseed).integers(D,size=(R,max(BUDGETS)//2,h,2),dtype=np.uint8)
                for mode in ("iid","online-model"):
                    for result in audit(nb,start,mask,h,dist,u,mode,p):
                        rows.append(dict(family=fam,n=n,seed=seed,target=target,h=h,p=p,eligible=int(.1<=p<=.9),mode=mode,**result))
    write_csv(ROOT/"exploratory.csv",rows)
    for b in BUDGETS:
        for mode in ("iid","online-model"):
            a=[r for r in rows if r["budget"]==b and r["mode"]==mode and r["eligible"]]
            print(b,mode,len(a),{k:round(float(np.mean([r[k] for r in a])),6) for k in ("plug_ratio","sample_direct_ratio","plug_bias","exact_fraction","interval_width","known_frac")})
    print("All partial-model probability bounds contain true p; exact collapse verified.")
if __name__=="__main__":main()
