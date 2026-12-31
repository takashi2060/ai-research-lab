"""Exploratory residual-rank oracle and orthogonal variance components."""
import csv
import numpy as np
from experiment import *

def audit_sim(nb,start,mask,u,slip,replace,q,oq,mode):
    r,k,h,_=u.shape;x=np.full((r,k,2),start,np.int16)
    st=np.empty((h+1,r,k,2),np.int16);st[0]=x
    ac=np.empty((h,r,k,2),np.uint8)
    cv=np.zeros((r,k,2));oracle=np.zeros_like(cv);ri=np.arange(r)[:,None,None]
    for t in range(h):
        a=u[:,:,t,:].copy()
        true=oq[t][x]
        if q is not None:
            values=q[t,ri,x]
            if mode!="iid":
                order=true-values if mode=="residual-oracle" else values
                a[:,:,1]=opposite(order[:,:,0],order[:,:,1],a[:,:,0])
            cv+=increment(values,a)
        oracle+=increment(true,a)
        ac[t]=a
        actual=np.where(slip[:,:,t,:],replace[:,:,t,:],a)
        x=nb[x,actual];st[t+1]=x
    y=mask[x].astype(float)
    return st,ac,y-cv,y-oracle

def audit(nb,start,mask,h,delta,u,slip,replace,mode,p,oq):
    r,m,_,_=u.shape;n=len(nb)
    count=np.zeros((r,n,D,n),np.uint16);sq=np.zeros(4);total=np.zeros(r)
    for off in range(0,m,BLOCK):
        q=model_q(count,mask,h) if off else None
        st,ac,adj,oracle=audit_sim(nb,start,mask,u[:,off:off+BLOCK],slip[:,off:off+BLOCK],replace[:,off:off+BLOCK],q,oq,mode)
        z=adj.mean(-1);N=oracle.mean(-1)-p;E=z-oracle.mean(-1)
        total+=z.sum(1)
        sq+=np.array([np.sum((z-p)**2),np.sum(E**2),np.sum(N**2),np.sum(2*E*N)])
        update(count,st,ac)
    ref=p*(1-p)/(2*m)
    if ref==0:vals=np.full(4,float("nan"));direct=float("nan")
    else:vals=sq/(r*m*m*ref);direct=np.mean((total/m-p)**2)/ref
    if ref:assert abs(vals[0]-vals[1:].sum())<1e-12
    return dict(cv_ratio=float(vals[0]),model_error_ratio=float(vals[1]),noise_ratio=float(vals[2]),
                cross_ratio=float(vals[3]),direct_ratio=float(direct),bias=float(total.mean()/m-p))

def main():
    rows=[];primary={(x["seed"],x["target"],float(x["delta"]),x["mode"]):x for x in csv.DictReader((ROOT/"results.csv").open()) if x["budget"]=="1024" and x["estimator"]=="CV"}
    maxerr=0.;checked=0
    for fi,fam in enumerate(FAMILIES):
        seed=202612310+1000*fi+100
        nb,targets=graph(fam,48,seed)
        for ti,(target,(start,mask,h)) in enumerate(targets.items()):
            u,draw,replace=streams(seed*10+ti,R,512,h)
            for d in (.15,.5):
                oq,v=oracle_q(nb,mask,h,d);p=float(v[start])
                for mode in ("iid","anti","residual-oracle"):
                    result=audit(nb,start,mask,h,d,u,draw<d,replace,mode,p,oq)
                    if mode!="residual-oracle":
                        prior=primary[(str(seed),target,d,mode)]
                        err=max(abs(result["cv_ratio"]-float(prior["ratio"])),abs(result["direct_ratio"]-float(prior["direct_ratio"])))
                        maxerr=max(maxerr,err);assert err<1e-12;checked+=1
                    rows.append(dict(family=fam,n=48,seed=seed,target=target,h=h,delta=d,p=p,eligible=int(.1<=p<=.9),mode=mode,**result))
        print(f"{fam} audit completed",flush=True)
    write_csv(ROOT/"exploratory.csv",rows)
    for d in (.15,.5):
        for m in ("iid","anti","residual-oracle"):
            a=[x for x in rows if x["eligible"] and x["mode"]==m and x["delta"]==d]
            print(d,m,len(a),{k:round(float(np.mean([x[k] for x in a])),6) for k in ("cv_ratio","model_error_ratio","noise_ratio","cross_ratio","direct_ratio")})
    print(f"{checked} independent primary replays matched, max difference {maxerr:.3g}; decomposition all checked")
if __name__=="__main__":main()
