import csv
import itertools
import numpy as np
from experiment import ROOT,FAMILIES,LAMBDAS,GRIDS,METHODS,write_csv

def load(name):
    return list(csv.DictReader((ROOT/name).open()))
def av(rows,key):return float(np.mean([float(r[key]) for r in rows]))
def count(rows):return sum(int(r["calibrated"]) for r in rows)
def med(rows,key):return float(np.median([float(r[key]) for r in rows])) if rows else float("nan")

def main():
    rows=[r for f in FAMILIES for r in load(f"results-{f}.csv")]
    cert=load("certificates.csv")
    assert len(rows)==3840 and len(cert)==960
    index={(r["family"],int(r["rep"]),float(r["lam"]),int(r["m"]),r["method"]):r for r in rows}
    def get(fams,la,m,method):
        return [index[f,i,la,m,method] for f in fams for i in range(20)]
    wide=FAMILIES[:2];narrow=FAMILIES[2:]
    summary=[]
    for f,l,m,method in itertools.product(FAMILIES,LAMBDAS,GRIDS,METHODS):
        rr=get([f],l,m,method);ok=[r for r in rr if r["calibrated"]=="1"]
        summary.append(dict(family=f,lam=l,m=m,method=method,n=len(rr),possible=count(rr),rate=av(rr,"calibrated"),
                            ece=av(rr,"ece"),brier=av(rr,"brier"),resolution=av(rr,"resolution"),
                            calibrated_resolution_median=med(ok,"resolution"),distortion=av(rr,"distortion"),
                            randomized_contexts=av(rr,"randomized_contexts")))
    write_csv("summary.csv",summary)
    h1a=get(wide,.5,8,"randomized-opt");h1b=get(wide,.5,8,"deterministic-opt")
    dif=np.array([float(b["ece"])-float(a["ece"]) for a,b in zip(h1a,h1b)])
    rng=np.random.default_rng(1009)
    boot=(dif[:20][rng.integers(20,size=(5000,20))].mean(1)+dif[20:][rng.integers(20,size=(5000,20))].mean(1))/2
    lo,hi=np.quantile(boot,[.025,.975])
    h2=[r for r in cert if float(r["lam"])==.8 and int(r["m"])==4 and abs(float(r["mu"])-.5)>1e-12]
    h3a=get(wide,.8,32,"randomized-opt");h3b=get(wide,.8,4,"randomized-opt");h4=get(narrow,.8,32,"randomized-opt")
    h6=[r for r in h3a+h4 if r["calibrated"]=="1"]
    mismatches=sum((r["feasible"]=="True")!=bool(int(index[r["family"],int(r["rep"]),float(r["lam"]),int(r["m"]),"randomized-opt"]["calibrated"])) for r in cert)
    hh=[
        dict(hypothesis="H1a",value=av(h1a,"calibrated"),threshold=">=0.5",supported=int(av(h1a,"calibrated")>=.5)),
        dict(hypothesis="H1b",value=float(dif.mean()),threshold=">=0.002",supported=int(dif.mean()>=.002)),
        dict(hypothesis="H2",value=sum(r["feasible"]=="True" for r in h2),threshold="=0",supported=int(not any(r["feasible"]=="True" for r in h2))),
        dict(hypothesis="H3",value=av(h3a,"calibrated")-av(h3b,"calibrated"),threshold=">=0.5",supported=int(av(h3a,"calibrated")-av(h3b,"calibrated")>=.5)),
        dict(hypothesis="H4",value=av(h3a,"calibrated")-av(h4,"calibrated"),threshold=">=0.5",supported=int(av(h3a,"calibrated")-av(h4,"calibrated")>=.5)),
        dict(hypothesis="H5",value=mismatches,threshold="=0",supported=int(mismatches==0)),
        dict(hypothesis="H6",value=med(h6,"resolution"),threshold=">=0.5",supported=int(med(h6,"resolution")>=.5)),
    ]
    write_csv("hypotheses.csv",hh)
    print("main hypotheses",hh)
    print(f"H1 counts LP={count(h1a)}/40, DP={count(h1b)}/40, ECE LP={av(h1a,'ece'):.8f}, DP={av(h1b,'ece'):.8f}, paired mean improvement={dif.mean():.8f} descriptive 95% [{lo:.8f},{hi:.8f}]")
    print(f"H2 {len(h2)} distributions, H3 m4={count(h3b)}/40 m32={count(h3a)}/40, H4 narrow={count(h4)}/40, H6 n={len(h6)} median={med(h6,'resolution'):.8f} mean={av(h6,'resolution'):.8f}")
    for la in LAMBDAS:
        for m in GRIDS:
            print("grid",la,m, " ".join(f"{f}={count(get([f],la,m,'randomized-opt'))}/20" for f in FAMILIES))
    for method in METHODS:
        rr=get(wide,.8,32,method);print("wide+polarized .8 m32",method,count(rr),av(rr,"ece"),av(rr,"resolution"),av(rr,"brier"),av(rr,"distortion"))
    print("global calibrated totals",[(method,count([r for r in rows if r['method']==method])) for method in METHODS])
    mc=load("monte_carlo.csv")
    print("MC max differences",max(float(r["ece_diff"]) for r in mc),max(float(r["brier_diff"]) for r in mc))
    supp=load("supplement.csv");assert len(supp)==960
    ss=[]
    for f,m,h in itertools.product(FAMILIES,(8,16),(0.,.5,.65,.8,.9,.95)):
        rr=[r for r in supp if r["family"]==f and int(r["m"])==m and float(r["design"])==h]
        ok=[r for r in rr if r["calibrated"]=="1"]
        ss.append(dict(family=f,m=m,design=h,n=len(rr),possible=count(rr),rate=av(rr,"calibrated"),ece=av(rr,"ece"),
                       resolution=av(rr,"resolution"),calibrated_resolution_median=med(ok,"resolution"),brier=av(rr,"brier")))
    write_csv("supplement_summary.csv",ss)
    def sub(fams,m,h):return [r for r in supp if r["family"] in fams and int(r["m"])==m and float(r["design"])==h]
    for m in (8,16):
        for h in (0.,.5,.65,.8,.9,.95):
            rr=sub(wide,m,h);ok=[r for r in rr if r["calibrated"]=="1"]
            print("supp",m,h, " ".join(f"{f}={count(sub([f],m,h))}/20" for f in FAMILIES),
                  "wide+polarized R median",med(ok,"resolution"))
    s1=sub(wide,8,.8);s1b=sub(wide,8,0.)
    s1r=med([r for r in s1 if r["calibrated"]=="1"],"resolution")
    s2=av(sub(narrow,16,.8),"calibrated")-av(sub(narrow,8,.8),"calibrated")
    s3=av(sub(["shifted"],16,.8),"calibrated")-av(sub(["shifted"],16,.95),"calibrated")
    sh=[dict(hypothesis="S1a",value=av(s1,"calibrated"),threshold=">=0.9",supported=int(av(s1,"calibrated")>=.9)),
        dict(hypothesis="S1b",value=av(s1b,"calibrated"),threshold="<=0.1",supported=int(av(s1b,"calibrated")<=.1)),
        dict(hypothesis="S1c",value=s1r,threshold=">=0.7",supported=int(s1r>=.7)),
        dict(hypothesis="S2",value=s2,threshold=">=0.5",supported=int(s2>=.5)),
        dict(hypothesis="S3",value=s3,threshold=">=0.5",supported=int(s3>=.5))]
    write_csv("supplement_hypotheses.csv",sh);print("supplement hypotheses",sh)

if __name__=="__main__":main()
