import csv
import json
import itertools
from collections import defaultdict
import numpy as np
from experiment import ROOT,SLIPS,BUDGETS,MODES,ESTIMATORS,write_csv

def main():
    with (ROOT/"results.csv").open() as f: rows=list(csv.DictReader(f))
    all_cells={(r["seed"],r["delta"]) for r in rows}
    cells={(r["seed"],r["delta"]) for r in rows if r["eligible"]=="1"}
    assert len(all_cells)==24
    index={(r["seed"],float(r["delta"]),int(r["budget"]),r["mode"],r["estimator"]):r for r in rows if r["eligible"]=="1"}
    ids=sorted({s for s,d in cells});assert all((s,str(d)) in cells for s in ids for d in SLIPS)
    rng=np.random.default_rng(971)
    sample=rng.integers(len(ids),size=(5000,len(ids)))
    def values(d,b,m,e,field="ratio"):return np.array([float(index[s,d,b,m,e][field]) for s in ids])
    def ci(v):return tuple(float(x) for x in np.quantile(v[sample].mean(1),[.025,.975]))
    out=[]
    for d,b,m,e in itertools.product(SLIPS,BUDGETS,MODES,ESTIMATORS):
        v=values(d,b,m,e);lo,hi=ci(v)
        out.append(dict(delta=d,budget=b,mode=m,estimator=e,cells=len(ids),ratio=v.mean(),lo=lo,hi=hi,
                        direct_ratio=values(d,b,m,e,"direct_ratio").mean(),signed_bias=values(d,b,m,e,"bias").mean(),
                        worst=v.max(),coverage=values(d,b,m,e,"coverage").mean(),
                        total_seconds=sum(float(r["seconds"]) for r in rows if float(r["delta"])==d and int(r["budget"])==b and r["mode"]==m and r["estimator"]==e)))
    write_csv(ROOT/"summary.csv",out)
    hyp=[]
    def difference(name,d,m1,m2,e,threshold):
        v=values(d,1024,m1,e)-values(d,1024,m2,e);lo,hi=ci(v)
        hyp.append(dict(hypothesis=name,delta=d,metric=f"{m1}−{m2} {e}",effect=v.mean(),lo=lo,hi=hi,
                        threshold=threshold,supported=bool(v.mean()>=threshold)))
    for d in SLIPS:
        v=values(d,1024,"independent","oracle-CV")-(2*d-d*d);lo,hi=ci(v)
        hyp.append(dict(hypothesis="H1",delta=d,metric="oracle-CV−theory",effect=v.mean(),lo=lo,hi=hi,threshold=.025,supported=bool(abs(v.mean())<=.025)))
    difference("H2",.5,"independent","rank-noise","CV",.10)
    difference("H3",.5,"reverse-id","rank-noise","CV",.05)
    difference("H4",.5,"independent","oracle-rank","oracle-CV",.10)
    difference("H5",.15,"independent","rank-noise","CV",.04)
    write_csv(ROOT/"hypotheses.csv",hyp)
    print("primary graph cells per delta",len(ids),"excluded",sorted(set(s for s,d in all_cells)-set(ids)))
    for d in SLIPS:
        print(f"\ndelta={d}")
        for m in MODES:
            a=[r for r in out if r["delta"]==d and r["budget"]==1024 and r["mode"]==m]
            print(m, " ".join(f'{r["estimator"]}={r["ratio"]:.5f} direct={r["direct_ratio"]:.5f}' for r in a),f'coverage={a[1]["coverage"]:.4f}',f'sec={a[1]["total_seconds"]:.2f}')
    print("\nhypotheses")
    for h in hyp:print(h)
    for d in SLIPS:
        for b in BUDGETS:
            print("curve",d,b,*(f"{m}={values(d,b,m,'CV').mean():.5f}" for m in MODES))
    print("excluded data retained; analysis complete")

if __name__=="__main__":main()
