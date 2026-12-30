"""Aggregate prespecified cells and cluster-bootstrap; exploratory relabelling."""
import csv
import json
import numpy as np
from pathlib import Path
from experiment import FAMILIES, METHODS, graph, evaluate, metrics, write_csv
ROOT=Path(__file__).resolve().parent

def main():
    rows=list(csv.DictReader(open(ROOT/"results.csv")))
    cells={}
    for r in rows:
        if int(r["eligible"]):
            k=tuple(r[s] for s in ("family","seed","target","horizon"))
            cells.setdefault(k,{})[r["method"]]=float(r["ratio"])
            cells[k]["bound"]=float(r["bound_ratio"])
    keys=list(cells); array=np.array([[cells[k][m] for m in (*METHODS,"bound")] for k in keys])
    ids=np.array([int(k[1]) for k in keys])
    a=array
    idx={m:i for i,m in enumerate((*METHODS,"bound"))}
    metrics_by_cell=np.column_stack((a[:,1:],a[:,5]-a[:,6],a[:,4]-a[:,5],a[:,2]>1.05,a[:,1]>1.05))
    labels=[*METHODS[1:],"bound","optimal_minus_bound","rank_minus_optimal","local_above_1_05","reverse_above_1_05"]
    unique=np.unique(ids)
    sums=np.array([metrics_by_cell[ids==s].sum(0) for s in unique])
    counts=np.array([(ids==s).sum() for s in unique])
    rng=np.random.default_rng(97813)
    b=rng.integers(len(unique),size=(5000,len(unique)))
    boot=sums[b].sum(1)/counts[b].sum(1)[:,None]
    summary={lab:dict(mean=float(metrics_by_cell[:,i].mean()),lo=float(np.quantile(boot[:,i],.025)),hi=float(np.quantile(boot[:,i],.975))) for i,lab in enumerate(labels)}
    summary["eligible_cells"]=len(a)
    summary["graphs"]=len(unique)
    summary["rank_optimal_equal"]=int(np.sum(np.abs(a[:,4]-a[:,5])<1e-12))
    summary["optimal_bound_equal"]=int(np.sum(np.abs(a[:,5]-a[:,6])<1e-12))
    summary["rank_max_gap"]=float(np.max(a[:,4]-a[:,5]))
    summary["rank_max_gap_case"]=list(keys[int(np.argmax(a[:,4]-a[:,5]))])
    summary["local_worst_case"]=list(keys[int(np.argmax(a[:,2]))])
    summary["local_above_1_count"]=int(np.sum(a[:,2]>1+1e-12))
    grouped=[]
    for field,j,values in [("family",0,FAMILIES),("target",2,("half","far","random")),("horizon",3,("4","8","16"))]:
        for value in values:
            sub=a[[k[j]==value for k in keys]]
            grouped.append(dict(group=field,value=value,cells=len(sub),**{m:float(sub[:,i].mean()) for m,i in idx.items()}))
    write_csv(ROOT/"subgroups.csv",grouped)
    # Prespecified post-result exploratory relabelling; same graph, same target, same start.
    relabel=[]
    for fi,family in enumerate(FAMILIES):
        seed=602600+100*fi
        nb,dist,targets=graph(family,seed);start,mask=targets["half"]
        rng=np.random.default_rng(309459+fi)
        for rep in range(128):
            order=rng.permutation(len(nb))
            inv=np.argsort(order)
            nb2=np.sort(inv[nb[order]],axis=1)
            dist2=dist[np.ix_(order,order)]
            start2=int(inv[start]);mask2=mask[order]
            snaps,_=evaluate(nb2,dist2,mask2,8);p,q=snaps[8];p=float(p[start2])
            for m in METHODS:
                _,ratio,b=metrics(p,float(q[m][start2,start2]))
                relabel.append(dict(family=family,seed=seed,rep=rep,method=m,p=p,ratio=ratio,bound=b))
    write_csv(ROOT/"relabel.csv",relabel)
    relabel_summary=[]
    for family in FAMILIES:
        subset=[r for r in relabel if r["family"]==family]
        assert np.ptp([r["p"] for r in subset])<1e-12
        assert np.ptp([r["ratio"] for r in subset if r["method"]=="optimal"])<1e-12
        for m in METHODS:
            sub=np.array([r["ratio"] for r in subset if r["method"]==m])
            relabel_summary.append(dict(family=family,method=m,min=float(sub.min()),max=float(sub.max()),mean=float(sub.mean()),above_1=int(np.sum(sub>1+1e-12))))
    write_csv(ROOT/"relabel_summary.csv",relabel_summary)
    print(json.dumps(summary,indent=2))
    print("Relabelling: 384 equivalent labellings, p and optimal invariant; all assertions passed.")
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")

if __name__=="__main__": main()
