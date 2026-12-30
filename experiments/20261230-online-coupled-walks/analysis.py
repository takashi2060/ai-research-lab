"""Summarize fixed experiment and graph-cluster bootstrap."""
import csv
import json
from collections import defaultdict
import numpy as np
from experiment import ROOT,METHODS,BUDGETS,write_csv

def main():
    rows=list(csv.DictReader((ROOT/"results.csv").open()))
    eligible=[r for r in rows if int(r["eligible"])]
    cells=defaultdict(dict)
    for r in eligible:
        k=(int(r["seed"]),r["target"],int(r["budget"]))
        cells[k][r["method"]]=r
    rng=np.random.default_rng(63209)
    seeds=np.array(sorted({k[0] for k in cells}))
    bootstrap=rng.integers(len(seeds),size=(5000,len(seeds)))
    def interval(vals,ids):
        vals=np.asarray(vals);ids=np.asarray(ids)
        totals=np.array([vals[ids==s].sum() for s in seeds])
        counts=np.array([(ids==s).sum() for s in seeds])
        boot=totals[bootstrap].sum(1)/counts[bootstrap].sum(1)
        return dict(mean=float(vals.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)))
    summary=[]
    for b in BUDGETS:
        for m in METHODS:
            group=[r for r in eligible if r["method"]==m and int(r["budget"])==b]
            d=interval([float(r["ratio"]) for r in group],[int(r["seed"]) for r in group])
            summary.append(dict(budget=b,method=m,cells=len(group),**d,
                                direct_mean=float(np.mean([float(r["direct_ratio"]) for r in group])),
                                avg_bias=float(np.mean([float(r["bias"]) for r in group])),
                                seconds_total=float(sum(float(r["seconds"]) for r in rows if r["method"]==m and int(r["budget"])==b)),
                                avg_known=float(np.mean([float(r["known_fraction"]) for r in group])),
                                avg_return_coverage=float(np.mean([float(r["return_coverage"]) for r in group]))))
    write_csv(ROOT/"summary.csv",summary)
    h={}
    for name,b,m1,m2 in [("H1",256,"online-model",None),("H2",256,"online-return","online-model"),("H3",1024,"frozen-model","online-model"),("H4",64,"online-model",None)]:
        ks=[k for k in cells if k[2]==b]
        vals=[float(cells[k][m1]["ratio"])-(float(cells[k][m2]["ratio"]) if m2 else 0.) for k in ks]
        h[name]=interval(vals,[k[0] for k in ks])
    groups=[]
    for attr in ("family","n","target"):
        for value in sorted({r[attr] for r in eligible}):
            for b in BUDGETS:
                for m in METHODS:
                    a=[r for r in eligible if r[attr]==value and int(r["budget"])==b and r["method"]==m]
                    if a:
                        groups.append(dict(group=attr,value=value,budget=b,method=m,cells=len(a),ratio=float(np.mean([float(r["ratio"]) for r in a])),direct_ratio=float(np.mean([float(r["direct_ratio"]) for r in a]))))
    write_csv(ROOT/"subgroups.csv",groups)
    extrem={}
    for b in BUDGETS:
        d=[r for r in eligible if r["method"]=="online-model" and int(r["budget"])==b]
        extrem[str(b)]=dict(worst=max(d,key=lambda r:float(r["ratio"])),best=min(d,key=lambda r:float(r["ratio"])),
                            worse_than_1_05=sum(float(r["ratio"])>1.05 for r in d))
    all_cells=len({(r["seed"],r["target"]) for r in rows})
    eligible_cells=len({(r["seed"],r["target"]) for r in eligible})
    result=dict(all_cells=all_cells,eligible_cells=eligible_cells,graphs=len(seeds),hypotheses=h,extremes=extrem)
    (ROOT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="extremes"},indent=2))
    for row in summary:
        print(f"{row['budget']:4d} {row['method']:14s} proxy {row['mean']:.4f} [{row['lo']:.4f},{row['hi']:.4f}] direct {row['direct_mean']:.4f} wall {row['seconds_total']:.2f}s")
    print(f"All eligible cells: {eligible_cells}/{all_cells}; bootstrap over {len(seeds)} graph clusters.")
if __name__=="__main__":main()
