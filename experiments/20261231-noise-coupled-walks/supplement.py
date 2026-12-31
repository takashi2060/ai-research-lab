import csv
import numpy as np
from experiment import (ROOT,R,BLOCK,BUDGETS,SLIPS,graph,oracle_q,exact_scores,
                        scores_from_known,simulate,increment,write_csv)

def main():
    with (ROOT/"results.csv").open() as f:
        baserows=list(csv.DictReader(f))
    base={(r["seed"],float(r["delta"]),int(r["budget"]),r["mode"],r["estimator"]):r for r in baserows}
    rows=[];total=0;maxerr=0.;replay_diff=0
    for seed in sorted({int(r["seed"]) for r in baserows}):
        meta=next(r for r in baserows if int(r["seed"])==seed)
        nb,targets=graph(meta["family"],int(meta["n"]),seed)
        start,mask,h=targets[meta["target"]]
        os=exact_scores(nb,mask,h)
        rng=np.random.default_rng(int(meta["rngseed"]));shape=(R,max(BUDGETS)//2,h,2)
        actions=rng.integers(4,size=shape,dtype=np.uint8)
        tickets=rng.integers(80,size=shape,dtype=np.uint8)
        for delta in SLIPS:
            oq,v=oracle_q(nb,mask,h,delta);p=v[start]
            for mode in ("independent","rank-noise"):
                known=np.full((R,len(nb),4),-1,np.int16);ri=np.arange(R)[:,None,None]
                sums=np.zeros((4,R));moments=np.zeros_like(sums)
                for off in range(0,shape[1],BLOCK):
                    k=round(delta*20);scores=None;q=None
                    if off:
                        scores=scores_from_known(known,mask,h)
                        q=(1-delta)*scores+delta*scores.mean(-1,keepdims=True)
                    a=actions[:,off:off+BLOCK];u=tickets[:,off:off+BLOCK]
                    st,bs,arr=simulate(nb,start,mask,a,u,delta,k,q,scores,oq,os,mode)
                    full=np.zeros_like(arr[0]);oracle=np.zeros_like(full)
                    for t,b in enumerate(bs):
                        if scores is not None:
                            full+=increment(scores[t,ri,st[t]],b)
                        oracle+=increment(os[t,st[t]],b)
                        known[ri,st[t],b]=st[t+1]
                    adj=arr[0]-full
                    err=float(np.max(np.abs(arr[0]-oracle-p)));maxerr=max(maxerr,err)
                    assert err<1e-12
                    for j,z in enumerate((*arr,adj)):
                        z=z.mean(-1);sums[j]+=z.sum(1);moments[j]+=((z-p)**2).sum(1)
                    B=2*(off+BLOCK)
                    total+=R*BLOCK*2*h
                    if B in BUDGETS:
                        ref=p*(1-p)/B
                        for j,est in enumerate(("raw","CV","oracle-CV","full-CV")):
                            ratio=moments[j].mean()/(B//2)**2/ref
                            direct=np.mean((sums[j]/(B//2)-p)**2)/ref
                            if j<3:
                                old=base[str(seed),delta,B,mode,est]
                                diff=max(abs(ratio-float(old["ratio"])),abs(direct-float(old["direct_ratio"])))
                                replay_diff=max(replay_diff,diff);assert diff<1e-12
                            else:
                                rows.append(dict(seed=seed,delta=delta,mode=mode,budget=B,eligible=int(.1<=p<=.9),
                                                 p=p,action_CV=float(base[str(seed),delta,B,mode,"CV"]["ratio"]),
                                                 ratio=ratio,direct_ratio=direct,bias=(sums[j]/(B//2)).mean()-p))
    write_csv(ROOT/"supplement.csv",rows)
    out=[]
    for d in SLIPS:
        for b in BUDGETS:
            for m in ("independent","rank-noise"):
                z=[r for r in rows if r["eligible"] and r["delta"]==d and r["budget"]==b and r["mode"]==m]
                out.append(dict(delta=d,budget=b,mode=m,cells=len(z),
                                action_CV=np.mean([r["action_CV"] for r in z]),
                                full_CV=np.mean([r["ratio"] for r in z]),direct=np.mean([r["direct_ratio"] for r in z]),
                                worst=np.max([r["ratio"] for r in z])))
    write_csv(ROOT/"supplement_summary.csv",out)
    for r in out:print(r)
    print(f"main replay max difference={replay_diff:.3g}, oracle full-CV maximum per-path error={maxerr:.3g}, transitions={total}; passed")
if __name__=="__main__":main()
