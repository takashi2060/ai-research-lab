"""Exploratory prior-weight ablation on exactly replayed IID observations."""
import csv
import numpy as np
from experiment import *
def main():
    primary={(x["seed"],x["target"],float(x["delta"]),int(x["budget"])):x for x in csv.DictReader((ROOT/"results.csv").open()) if x["mode"]=="iid" and x["estimator"]=="plugin"}
    rows=[];maxerr=0.
    for fi,fam in enumerate(FAMILIES):
        for ni,n in enumerate(SIZES):
            seed=202612310+1000*fi+100*ni
            nb,targets=graph(fam,n,seed)
            for ti,(target,(start,mask,h)) in enumerate(targets.items()):
                u,draw,rep=streams(seed*10+ti,R,512,h)
                for d in SLIPS:
                    oq,v=oracle_q(nb,mask,h,d);p=float(v[start])
                    count=np.zeros((R,n,D,n),np.uint16);ri=np.arange(R)[:,None,None]
                    for off in range(0,512,BLOCK):
                        k=BLOCK;x=np.full((R,k,2),start,np.int16)
                        for t in range(h):
                            a=u[:,off:off+k,t,:]
                            actual=np.where(draw[:,off:off+k,t,:]<d,rep[:,off:off+k,t,:],a)
                            nxt=nb[x,actual]
                            np.add.at(count,(ri,x,a,nxt),1)
                            x=nxt
                        b=2*(off+k)
                        if b in BUDGETS:
                            ref=p*(1-p)/b
                            for alpha in (0.,.25,1.,4.):
                                est=model_q(count,mask,h,alpha)[0,:,start].mean(-1,dtype=np.float64)
                                ratio=float(np.mean((est-p)**2)/ref) if ref else float("nan")
                                bias=float(est.mean()-p)
                                if alpha==1 and ref:
                                    previous=primary[(str(seed),target,d,b)]
                                    err=max(abs(ratio-float(previous["direct_ratio"])),abs(bias-float(previous["bias"])))
                                    maxerr=max(maxerr,err);assert err<1e-12
                                rows.append(dict(family=fam,n=n,seed=seed,target=target,h=h,delta=d,p=p,eligible=int(.1<=p<=.9),budget=b,alpha=alpha,direct_ratio=ratio,bias=bias))
    write_csv(ROOT/"shrinkage.csv",rows)
    for d in SLIPS:
        for b in BUDGETS:
            print(d,b,[(alpha,round(float(np.mean([x["direct_ratio"] for x in rows if x["eligible"] and x["delta"]==d and x["budget"]==b and x["alpha"]==alpha])),6)) for alpha in (0.,.25,1.,4.)])
    print(f"alpha=1 replay matched primary; maximum discrepancy {maxerr}")
if __name__=="__main__":main()
