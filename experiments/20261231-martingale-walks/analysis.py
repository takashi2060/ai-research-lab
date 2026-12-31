"""Graph-cluster bootstrap and fixed hypothesis evaluation."""
import csv,json
import numpy as np
from experiment import *
def main():
    rows=list(csv.DictReader((ROOT/"results.csv").open()))
    ts=list(csv.DictReader((ROOT/"timings.csv").open()))
    e=[r for r in rows if int(r["eligible"])]
    keys=sorted({(r["seed"],r["target"]) for r in e})
    seeds=sorted({s for s,t in keys})
    data={(r["seed"],r["target"],float(r["delta"]),int(r["budget"]),r["mode"],r["estimator"]):r for r in e}
    rng=np.random.default_rng(77193)
    boot=rng.integers(len(seeds),size=(5000,len(seeds)))
    ids=np.array([s for s,_ in keys])
    def interval(values):
        a=np.asarray(values);tot=np.array([a[ids==s].sum() for s in seeds]);num=np.array([(ids==s).sum() for s in seeds])
        b=tot[boot].sum(1)/num[boot].sum(1)
        return dict(mean=float(a.mean()),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)))
    def val(delta,b,mode,est,field):
        return np.array([float(data[(s,t,delta,b,mode,est)][field]) for s,t in keys])
    summary=[]
    for d,b,m,est in itertools_product(SLIPS,BUDGETS,MODES,ESTIMATORS):
        field="direct_ratio" if est=="plugin" else "ratio"
        stats=interval(val(d,b,m,est,field))
        summary.append(dict(delta=d,budget=b,mode=m,estimator=est,cells=len(keys),metric=field,**stats,
                            direct_mean=float(val(d,b,m,est,"direct_ratio").mean()),bias=float(val(d,b,m,est,"bias").mean())))
    write_csv(ROOT/"summary.csv",summary)
    h1=interval(val(.15,1024,"iid","CV","ratio"))
    h2=interval(val(.5,1024,"iid","CV","ratio")-val(0.,1024,"iid","CV","ratio"))
    h3=interval(val(.15,1024,"iid","CV","ratio")-val(.15,1024,"anti","CV","ratio"))
    h4=interval(val(.5,1024,"iid","plugin","direct_ratio")-val(.5,1024,"iid","CV","direct_ratio"))
    h5=[]
    for d,m in itertools_product(SLIPS,MODES):
        for b in BUDGETS:
            a=val(d,b,m,"oracle-CV","ratio")
            h5.append(dict(delta=d,mode=m,budget=b,theory=2*d-d*d,observed=float(a.mean()),abs_mean_error=float(abs(a.mean()-(2*d-d*d))),mean_abs_cell_error=float(np.mean(abs(a-(2*d-d*d)))),max_cell=float(a.max())))
    time_summary=[]
    for d,b,m in itertools_product(SLIPS,BUDGETS,(*MODES,"iid-raw-only")):
        group=[r for r in ts if float(r["delta"])==d and int(r["budget"])==b and r["mode"]==m]
        time_summary.append(dict(delta=d,budget=b,mode=m,**{field:sum(float(r[field]) for r in group) for field in ("seconds","fit_seconds","simulate_seconds","update_seconds","transitions")}))
    write_csv(ROOT/"timing_summary.csv",time_summary)
    subgroup=[]
    for d,b,m,est in itertools_product(SLIPS,BUDGETS,MODES,ESTIMATORS):
        if est=="oracle-CV":continue
        field="direct_ratio" if est=="plugin" else "ratio"
        for group in ("family","n","target"):
            members=sorted({r[group] for r in e})
            for x in members:
                a=[float(r[field]) for r in e if r[group]==x and float(r["delta"])==d and int(r["budget"])==b and r["mode"]==m and r["estimator"]==est]
                subgroup.append(dict(delta=d,budget=b,mode=m,estimator=est,group=group,value=x,cells=len(a),mean=float(np.mean(a))))
    write_csv(ROOT/"subgroups.csv",subgroup)
    extreme=[]
    for d in SLIPS:
        rs=[r for r in e if float(r["delta"])==d and int(r["budget"])==1024 and r["estimator"]=="CV"]
        for mode in MODES:
            a=[r for r in rs if r["mode"]==mode]
            extreme.append(dict(delta=d,mode=mode,worst=max(a,key=lambda r:float(r["ratio"])),best=min(a,key=lambda r:float(r["ratio"])),worse_than_iid=sum(float(r["ratio"])>1 for r in a)))
    result=dict(eligible_graph_target=len(keys),eligible_cells=len(keys)*3,clusters=len(seeds),hypotheses=dict(H1=h1,H2=h2,H3=h3,H4=h4),oracle=h5,extremes=extreme)
    (ROOT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="extremes" and k!="oracle"},indent=2))
    for d in SLIPS:
        for b in BUDGETS:
            print(f"delta={d} B={b}")
            for r in summary:
                if r["delta"]==d and r["budget"]==b:print(f" {r['mode']:4s} {r['estimator']:9s} {r['mean']:.5f} [{r['lo']:.5f},{r['hi']:.5f}] direct={r['direct_mean']:.5f} bias={r['bias']:.6f}")
    print("Oracle theory comparison:",h5)

def itertools_product(*args):
    import itertools
    return itertools.product(*args)
if __name__=="__main__":main()
