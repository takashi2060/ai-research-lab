"""Held-out repair of the calibration-resolution tradeoff via linear distortion constraints."""
import time
import numpy as np
from scipy.optimize import linprog
from experiment import (FAMILIES,PATTERNS,BUDGETS,N,HOLDOUT,TOL,distribution,endpoints,
                        fit,learn_grid,model,brier_cost,fixedpoints,optimize,metrics,
                        bound_value,evaluation_stream,evaluate_sample,write_csv)

def frontier(lo,hi,cost,dcost,dmax):
    n,g=lo.shape;size=n*g;v=size+g
    ae=np.zeros((n,v))
    for i in range(n):ae[i,i*g:(i+1)*g]=1
    ub=np.zeros((2*g+1,v))
    for j in range(g):
        ub[j,j:size:g]=hi[:,j];ub[g+j,j:size:g]=-lo[:,j]
        ub[j,size+j]=ub[g+j,size+j]=-1
    ub[-1,:size]=dcost.ravel()
    rhs=np.r_[np.zeros(2*g),dmax+1e-10]
    primary=np.r_[np.zeros(size),np.ones(g)]
    opt=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    a=linprog(primary,A_eq=ae,b_eq=np.full(n,1/n),A_ub=ub,b_ub=rhs,
              bounds=(0,None),method="highs",options=opt)
    assert a.success,a.message
    b=linprog(np.r_[cost.ravel(),np.zeros(g)],A_eq=ae,b_eq=np.full(n,1/n),
              A_ub=np.vstack((ub,primary)),b_ub=np.r_[rhs,a.fun+1e-10],
              bounds=(0,None),method="highs",options=opt)
    assert b.success,b.message
    x=np.maximum(0,b.x[:size].reshape(n,g));x/=x.sum(1,keepdims=True)*n
    assert abs(bound_value(x,lo,hi)-a.fun)<TOL
    assert (x*dcost).sum()<=dmax+TOL
    return x

def main():
    t0=time.perf_counter();rows=[];counts=[];reverse=0;max_regret=0.;total_train=total_test=0
    for fi,fam in enumerate(FAMILIES):
        for rep in range(16,32):
            seed,ti,ls=distribution(fi,rep);theta=ti/1000
            for pi in (1,2,3):
                ep=endpoints(theta,ls[pi]/1000)
                train_seed=seed*100+pi+17001
                draw=np.random.default_rng(train_seed).random((N,2,max(BUDGETS)//(2*N)))<ep[:,:,None]
                total_train+=draw.size
                for bi,b in enumerate(BUDGETS):
                    n=b//(2*N);count=draw[:,:,:n].sum(2)
                    hat,lo,hi,inverse,fallback=fit(count,n)
                    covered=bool(np.all((ep>=lo-1e-14)&(ep<=hi+1e-14)))
                    eval_seed=seed*100+pi*10+bi+710001003
                    stream=evaluation_stream(eval_seed)
                    meta=dict(family=fam,rep=rep,seed=seed,pattern=PATTERNS[pi],budget=b,covered=int(covered))
                    counts.append(dict(**meta,train_seed=train_seed,eval_seed=eval_seed,
                                       **{f"c0_{i}":int(count[i,0]) for i in range(N)},**{f"c1_{i}":int(count[i,1]) for i in range(N)}))
                    q=learn_grid("span",hat,lo,hi);f=model(hat,q);r=f-q;cost=brier_cost(f,q)
                    lr=model(lo,q)-q;hr=model(hi,q)-q
                    p,_=optimize(r,r,cost);rob,_=optimize(lr,hr,cost)
                    z=fixedpoints(hat);bb=1+hat[:,0]-hat[:,1];d=bb[:,None]/bb.mean()*(q-z[:,None])**2
                    dp=float((p*d).sum());dr=float((rob*d).sum())
                    reverse+=int(dr<dp-1e-12)
                    pol=[("plug-in",0.,p,dp),("interval-robust",1.,rob,dr)]
                    for t in (.25,.50,.75):
                        mix=(1-t)*p+t*rob;dm=float((mix*d).sum())
                        front=frontier(lr,hr,cost,d,dm)
                        reg=bound_value(front,lr,hr)-bound_value(mix,lr,hr)
                        max_regret=max(max_regret,reg);assert reg<=TOL
                        pol.extend([("mix",t,mix,dm),("frontier",t,front,dm)])
                    for method,t,x,dcap in pol:
                        v=metrics(x,theta,ep,q);u=bound_value(x,lr,hr)
                        if covered:assert v["ece"]<=u+TOL
                        actual_d=float((x*d).sum());assert actual_d<=dcap+TOL
                        e,brier=evaluate_sample(x,ep,q,stream);total_test+=HOLDOUT
                        rows.append(dict(**meta,method=method,t=t,estimate_d=actual_d,d_cap=dcap,
                                         bound=u,estimated_ece=bound_value(x,r,r),empirical_ece=e,
                                         empirical_brier=brier,**v))
        print(f"{fam} held-out frontier done, elapsed={time.perf_counter()-t0:.1f}s",flush=True)
    assert len(rows)==4608 and len(counts)==576
    for fam in FAMILIES:write_csv(f"frontier-{fam}.csv",[r for r in rows if r["family"]==fam])
    write_csv("frontier_counts.csv",counts)
    print(f"rows={len(rows)}, training observations={total_train}, heldout outcomes={total_test}, D_R<D_P cases={reverse}, max positive U(F)-U(M)={max_regret:.12g}, elapsed={time.perf_counter()-t0:.2f}s; PASS")

if __name__=="__main__":main()
