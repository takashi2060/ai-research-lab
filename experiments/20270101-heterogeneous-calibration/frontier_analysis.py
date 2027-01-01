import csv
import itertools
import numpy as np
from experiment import ROOT,FAMILIES,BUDGETS,TOL,write_csv
from analysis import paired_boot,mean,getvec

def main():
    rows=[]
    for f in FAMILIES:
        with (ROOT/f"frontier-{f}.csv").open() as o:rows.extend(csv.DictReader(o))
    assert len(rows)==4608
    def get(b,m,t):return [r for r in rows if int(r["budget"])==b and r["method"]==m and float(r["t"])==t]
    keys=("ece","r_z","r_theta","estimate_d","bound","estimated_ece","empirical_ece","brier")
    out=[]
    for b in BUDGETS:
        for m,t in [("plug-in",0.),("interval-robust",1.)]+[(m,t) for t in (.25,.50,.75) for m in ("mix","frontier")]:
            rr=get(b,m,t);assert len(rr)==192
            row=dict(budget=b,method=m,t=t,n=len(rr),**{k:mean(rr,k) for k in keys})
            out.append(row)
            print(b,m,t," ".join(f"{k}={row[k]:.7f}" for k in keys))
    write_csv("frontier_summary.csv",out)
    p=get(128,"plug-in",0.);f=get(128,"frontier",.5);m=get(128,"mix",.5)
    s1=0
    for b,t in itertools.product(BUDGETS,(.25,.50,.75)):
        a=get(b,"frontier",t);c=get(b,"mix",t)
        s1+=sum(float(x["bound"])>float(y["bound"])+TOL or float(x["estimate_d"])>float(x["d_cap"])+TOL for x,y in zip(a,c))
    e_reduction=1-mean(f,"ece")/mean(p,"ece")
    r_retention=mean(f,"r_z")/mean(p,"r_z")
    effect=mean(m,"ece")-mean(f,"ece")
    s4=sum(r["covered"]=="1" and float(r["ece"])>float(r["bound"])+TOL for r in rows)
    ss=[dict(hypothesis="S1",value=s1,threshold="=0",supported=int(s1==0)),
        dict(hypothesis="S2a",value=e_reduction,threshold=">=.20",supported=int(e_reduction>=.20)),
        dict(hypothesis="S2b",value=r_retention,threshold=">=.60",supported=int(r_retention>=.60)),
        dict(hypothesis="S3",value=effect,threshold=">=0",supported=int(effect>=0)),
        dict(hypothesis="S4",value=s4,threshold="=0",supported=int(s4==0))]
    write_csv("frontier_hypotheses.csv",ss);print("hypotheses",ss)
    print("B128 t=.50 F vs P E diff CI",paired_boot(getvec(p,"ece")-getvec(f,"ece")))
    print("B128 t=.50 F vs M E diff CI",paired_boot(getvec(m,"ece")-getvec(f,"ece")))
    print("B128 t=.50 F vs P Rz",mean(f,"r_z"),mean(p,"r_z"))
    print("B128 t=.50 F vs M bound",mean(f,"bound"),mean(m,"bound"))
    print("holdout population E difference mean",np.mean([abs(float(r["empirical_ece"])-float(r["ece"])) for r in rows]))

if __name__=="__main__":main()
