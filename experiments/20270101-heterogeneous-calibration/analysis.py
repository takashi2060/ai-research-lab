import csv
import itertools
import numpy as np
from experiment import ROOT,FAMILIES,PATTERNS,KNOWN_GRIDS,LEARN_GRIDS,METHODS,BUDGETS,write_csv,TOL

def load(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))
def mean(rows,key):return float(np.mean([float(x[key]) for x in rows]))
def count(rows,key):return sum(int(x[key]) for x in rows)
def getvec(rows,key):return np.array([float(x[key]) for x in rows])
def paired_boot(d):
    # d sorted family, rep, pattern; cluster by the underlying theta prior.
    d=np.asarray(d).reshape(4,16,3).mean(2)
    rng=np.random.default_rng(721);idx=rng.integers(16,size=(4,5000,16))
    a=d[np.arange(4)[:,None,None],idx].mean((0,2))
    return np.quantile(a,[.025,.975])

def main():
    known=[r for f in FAMILIES for r in load(f"known-{f}.csv")]
    learn=[r for f in FAMILIES for r in load(f"learn-{f}.csv")]
    samples=load("training_counts.csv")
    assert len(known)==2048 and len(learn)==4608 and len(samples)==576
    hetero=PATTERNS[1:]
    def K(m,grid,pat=hetero,fs=FAMILIES):return [r for r in known if int(r["m"])==m and r["grid"]==grid and r["pattern"] in pat and r["family"] in fs]
    def L(b,grid,method,pat=hetero,fs=FAMILIES):return [r for r in learn if int(r["budget"])==b and r["grid"]==grid and r["method"]==method and r["pattern"] in pat and r["family"] in fs]
    ks=[]
    for f,p,m,g in itertools.product(FAMILIES,PATTERNS,(8,16),KNOWN_GRIDS):
        rr=K(m,g,(p,),(f,))
        ks.append(dict(family=f,pattern=p,m=m,grid=g,n=len(rr),possible=count(rr,"calibrated"),
                       naive_mismatch=sum(r["naive_feasible"]!=r["weighted_feasible"] for r in rr),
                       **{k:mean(rr,k) for k in ("ece","r_theta","r_z","brier")}))
    write_csv("known_summary.csv",ks)
    ls=[]
    keys=("ece","estimated_ece","oracle_floor","excess","bound","r_theta","r_z","z_covered","cp_covered","brier","empirical_ece","empirical_brier")
    for f,p,b,g,m in itertools.product(FAMILIES,hetero,BUDGETS,LEARN_GRIDS,METHODS):
        rr=L(b,g,m,(p,),(f,))
        ls.append(dict(family=f,pattern=p,budget=b,grid=g,method=m,n=len(rr),**{k:mean(rr,k) for k in keys}))
    write_csv("learn_summary.csv",ls)
    ka=K(8,"span");kb=K(8,"uniform")
    plug128=L(128,"span","plug-in");plug2048=L(2048,"span","plug-in")
    rob128=L(128,"span","interval-robust")
    mismatch=sum(r["naive_feasible"]!=r["weighted_feasible"] for r in known if r["pattern"]!="homogeneous")
    correct=sum(r["calibrated"]!=r["weighted_feasible"] for r in known)
    falsepos=sum(r["naive_feasible"]=="1" and r["weighted_feasible"]=="0" for r in known)
    falseneg=sum(r["naive_feasible"]=="0" and r["weighted_feasible"]=="1" for r in known)
    transform=max(float(r["transform_diff"]) for r in known)
    coverages=[mean([r for r in samples if int(r["budget"])==b],"covered") for b in BUDGETS]
    violations=sum(r["cp_covered"]=="1" and float(r["ece"])>float(r["bound"])+TOL for r in learn)
    interval_misses=sum(r["grid"]=="interval" and r["cp_covered"]=="1" and r["z_covered"]=="0" for r in learn)
    optimism=float(np.mean(getvec(plug128,"ece")-getvec(plug128,"estimated_ece")>TOL))
    dh2=mean(ka,"calibrated")-mean(kb,"calibrated")
    h3=1-mean(plug2048,"ece")/mean(plug128,"ece")
    h4=1-mean(rob128,"ece")/mean(plug128,"ece")
    hh=[
        dict(hypothesis="H1a",value=correct,threshold="=0",supported=int(correct==0)),
        dict(hypothesis="H1b",value=transform,threshold="<=1e-8",supported=int(transform<=TOL)),
        dict(hypothesis="H1c",value=mismatch,threshold=">=1",supported=int(mismatch>=1)),
        dict(hypothesis="H2",value=dh2,threshold=">=.15",supported=int(dh2>=.15)),
        dict(hypothesis="H3",value=h3,threshold=">=.20",supported=int(h3>=.20)),
        dict(hypothesis="H4",value=h4,threshold=">=.05",supported=int(h4>=.05)),
        dict(hypothesis="H5a",value=min(coverages),threshold=">=.90",supported=int(min(coverages)>=.90)),
        dict(hypothesis="H5b",value=violations+interval_misses,threshold="=0",supported=int(violations+interval_misses==0)),
        dict(hypothesis="H6",value=optimism,threshold=">=.80",supported=int(optimism>=.80)),
    ]
    write_csv("hypotheses.csv",hh)
    print("hypotheses",hh)
    print(f"weighted certificate vs LP discrepancies={correct}; unweighted disagreements={mismatch} (false positive {falsepos}, false negative {falseneg}), max scale discrepancy={transform:.12g}")
    print(f"H2 known m8: span={count(ka,'calibrated')}/192 uniform={count(kb,'calibrated')}/192 difference={dh2:.5f}")
    for m in (8,16):
        for g in KNOWN_GRIDS:
            rr=K(m,g)
            print("known",m,g,"feasible",count(rr,"calibrated"),"mean E",mean(rr,"ece"),"Rtheta",mean(rr,"r_theta"),"Rz",mean(rr,"r_z"))
    print(f"H3 plugin span B128={mean(plug128,'ece'):.8f} B2048={mean(plug2048,'ece'):.8f} reduction={h3:.6f}; improvement diff CI",paired_boot(getvec(plug128,"ece")-getvec(plug2048,"ece")))
    print(f"H4 same grid plugin={mean(plug128,'ece'):.8f} robust={mean(rob128,'ece'):.8f} reduction={h4:.6f}; improvement diff CI",paired_boot(getvec(plug128,"ece")-getvec(rob128,"ece")))
    print("H5 coverages",coverages,"covered violations",violations,"covered span misses",interval_misses)
    print("H6 optimism",optimism,"estimated E",mean(plug128,"estimated_ece"),"true E",mean(plug128,"ece"))
    print("training")
    for b in BUDGETS:
        rr=[r for r in samples if int(r["budget"])==b]
        print(b,"cp",count(rr,"covered"),"of",len(rr),"MAE",mean(rr,"endpoint_mae"),"lambda MAE",mean(rr,"lambda_mae"),"interval width",mean(rr,"mean_interval_width"),"fallback",sum(int(r["fallback"]) for r in rr))
    aggregates=[]
    for b,g,m in itertools.product(BUDGETS,LEARN_GRIDS,METHODS):
        z=L(b,g,m)
        row=dict(budget=b,grid=g,method=m,n=len(z),**{k:mean(z,k) for k in keys})
        aggregates.append(row)
        print("learn",b,g,m," ".join(f"{k}={row[k]:.6f}" for k in ("ece","estimated_ece","oracle_floor","bound","r_theta","r_z","z_covered","empirical_ece")))
    write_csv("aggregate.csv",aggregates)
    # Empirical held-out measurement is noisy, not the population criterion.
    print("holdout max abs E diff",max(abs(float(r["empirical_ece"])-float(r["ece"])) for r in learn),
          "mean abs E diff",np.mean([abs(float(r["empirical_ece"])-float(r["ece"])) for r in learn]),
          "mean abs Brier diff",np.mean([abs(float(r["empirical_brier"])-float(r["brier"])) for r in learn]))
    # Representative actual misclassification witness
    wit=[r for r in known if r["naive_feasible"]!=r["weighted_feasible"]]
    if wit:write_csv("unweighted_disagreements.csv",wit)

if __name__=="__main__":main()
