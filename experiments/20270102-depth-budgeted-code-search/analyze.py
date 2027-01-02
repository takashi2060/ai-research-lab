"""Summaries, pairing by circuit seed, and exact small-code diagnostic."""
import csv
import itertools
import statistics as st
from collections import defaultdict
from pathlib import Path
from experiment import SIZES, rng, write_csv, OUT


def read(name,out=OUT):
    with (out/name).open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    labels={"model","method","kind"}
    for row in rows:
        for key in row.keys()-labels:
            row[key]=int(row[key])
        row["full"]=row["success"]/row["trials"]
        row["deficiency"]=row["defsum"]/row["trials"]
        row["mean_weight"]=row["weight_sum"]/(row["n"]//2)
    return rows


def groupby(rows,params):
    grouped=defaultdict(list)
    for row in rows:
        grouped[tuple(row[p] for p in params)].append(row)
    return grouped


def mean(rows,key):
    return st.mean(x[key] for x in rows)


def percentile(values,p):
    v=sorted(values)
    at=(len(v)-1)*p
    i=int(at)
    return v[i]+(at-i)*(v[min(i+1,len(v)-1)]-v[i])


def paired(a,b,tag):
    assert set(a)==set(b)
    delta=[a[s]-b[s] for s in sorted(a)]
    r=rng("bootstrap",tag)
    boot=[st.mean(r.choices(delta,k=len(delta))) for _ in range(2000)]
    return st.mean(delta),percentile(boot,.025),percentile(boot,.975)


def metric(rows,key):
    assert len({x["seed"] for x in rows})==len(rows)
    return {x["seed"]:x[key] for x in rows}


def ranks(xs):
    result=[0.0]*len(xs)
    inds=sorted(range(len(xs)),key=xs.__getitem__)
    i=0
    while i<len(xs):
        j=i+1
        while j<len(xs) and xs[inds[i]]==xs[inds[j]]:
            j+=1
        for k in inds[i:j]:
            result[k]=(i+j-1)/2
        i=j
    return result


def rho(a,b):
    return st.correlation(ranks(a),ranks(b)) if len(set(a))>1 and len(set(b))>1 else float("nan")


def main(out=OUT):
    a=[x for n in SIZES for x in read(f"A_{n}.csv",out)]
    ag=groupby(a,("n","model","method","kind"))
    a_summary=[]
    a_diffs=[]
    for key,rr in sorted(ag.items()):
        assert len(rr)==24
        a_summary.append(dict(zip(("n","model","method","kind"),key),seeds=len(rr),
                              trials=sum(x["trials"] for x in rr),
                              depth_mean=mean(rr,"depth"),depth_min=min(x["depth"] for x in rr),
                              depth_max=max(x["depth"] for x in rr),
                              full=mean(rr,"full"),deficiency=mean(rr,"deficiency"),
                              mean_weight=mean(rr,"mean_weight")))
    for n in SIZES:
        for model in ("free","layer"):
            p=ag[n,model,"periodic","uniform"]
            f=ag[n,model,"fresh","uniform"]
            df,lo,hi=paired(metric(p,"full"),metric(f,"full"),f"A-{n}-{model}")
            dd,dlo,dhi=paired(metric(p,"depth"),metric(f,"depth"),f"Adep-{n}-{model}")
            a_diffs.append(dict(n=n,model=model,p=mean(p,"full"),f=mean(f,"full"),
                                delta=df,lo95=lo,hi95=hi,depth_delta=dd,
                                depth_lo95=dlo,depth_hi95=dhi))
        for row in a_summary:
            if row["n"]==n:
                print("A",row["n"],row["model"],row["method"],row["kind"],
                      "depth",round(row["depth_mean"],2),f"({row['depth_min']}..{row['depth_max']})",
                      "full",round(row["full"],5),"def",round(row["deficiency"],3),"w",round(row["mean_weight"],2))
    write_csv("A_summary.csv",a_summary,out)
    write_csv("A_diffs.csv",a_diffs,out)
    band_rows=[]
    for n in SIZES:
        r=[x for x in a if x["n"]==n and x["model"]=="free" and x["kind"]=="uniform" and x["method"] in ("periodic","fresh")]
        for band in sorted(set(x["depth"]//4*4 for x in r)):
            p=[x for x in r if x["method"]=="periodic" and band<=x["depth"]<band+4]
            f=[x for x in r if x["method"]=="fresh" and band<=x["depth"]<band+4]
            row=dict(n=n,depth_lo=band,depth_hi=band+3,p_count=len(p),f_count=len(f),
                     p_full=mean(p,"full") if p else "",f_full=mean(f,"full") if f else "",
                     eligible=len(p)>=4 and len(f)>=4)
            band_rows.append(row)
            if row["eligible"]:
                print("A common depth band",row)
    write_csv("depth_bands.csv",band_rows,out)
    for n in SIZES:
        print("eligible depth bands",n,sum(row["eligible"] for row in band_rows if row["n"]==n))
    free=next(x for x in a_diffs if (x["n"],x["model"])==(96,"free"))
    layer=next(x for x in a_diffs if (x["n"],x["model"])==(96,"layer"))
    h1=free["depth_delta"]>0 and free["delta"]>=.20 and abs(layer["delta"])<=free["delta"]/2
    checks=[dict(hypothesis="H1",passed=h1,statistic=f"free difference={free['delta']:.8f}; depth delta={free['depth_delta']:.8f}; layer difference={layer['delta']:.8f}",ci="see A_diffs.csv")]

    b=[x for n in SIZES for x in read(f"B_{n}.csv",out)]
    bg=groupby(b,("n","method","m","kind"))
    b_summary=[]
    for key,rr in sorted(bg.items()):
        assert len(rr)==16
        b_summary.append(dict(zip(("n","method","m","kind"),key),seeds=len(rr),
                              trials=sum(x["trials"] for x in rr),full=mean(rr,"full"),
                              deficiency=mean(rr,"deficiency"),worst=max(x["worst"] for x in rr),
                              mean_weight=mean(rr,"mean_weight"),
                              training_deficiency=mean(rr,"training_defsum")/24,
                              training_full=mean(rr,"training_success")/24))
    write_csv("B_summary.csv",b_summary,out)
    mix={}
    for n in SIZES:
        m=3*n//8
        for method in ("periodic","spread","rank","random-best"):
            rr=[x for x in b if x["n"]==n and x["method"]==method and x["m"]==m and x["kind"] in ("uniform","burst","double")]
            by=groupby(rr,("seed",))
            assert all(len(z)==3 for z in by.values())
            mix[n,method]={s[0]:mean(z,"deficiency") for s,z in by.items()}
            print("B",n,method,"heldout mix",round(st.mean(mix[n,method].values()),5),
                  "train",round(mean(rr,"training_defsum")/24,4),
                  "weight",round(mean(rr,"mean_weight"),3),
                  "families",[(x["kind"],round(x["full"],5),round(x["deficiency"],4)) for x in b_summary if x["n"]==n and x["method"]==method and x["m"]==m and x["kind"] in ("uniform","burst","double","burst_all")])
    b_diff=[]
    for n in SIZES:
        for comp in ("periodic","spread","random-best"):
            delta,lo,hi=paired(mix[n,comp],mix[n,"rank"],f"B-{n}-{comp}")
            b_diff.append(dict(n=n,comparison=comp,comparator=st.mean(mix[n,comp].values()),
                               rank=st.mean(mix[n,"rank"].values()),delta=delta,lo95=lo,hi95=hi))
            print("B delta comparator minus rank",b_diff[-1])
            if n==48 and comp in ("periodic","spread"):
                threshold=.5 if comp=="periodic" else .25
                checks.append(dict(hypothesis="H2" if comp=="periodic" else "H3",
                                   passed=delta>=threshold and lo>0,
                                   statistic=f"{delta:.8f} bits, threshold {threshold}",ci=f"[{lo:.8f},{hi:.8f}]"))
    write_csv("B_diffs.csv",b_diff,out)
    for n in SIZES:
        for m in (n//4,7*n//16):
            for kind in ("uniform","burst","double"):
                print("B unknown rate",n,m,kind,[(x["method"],round(x["full"],5),round(x["deficiency"],4)) for x in b_summary if x["n"]==n and x["m"]==m and x["kind"]==kind])

    c=read("C_small.csv",out)
    c_summary=[]
    for n in (12,16):
        rr=[x for x in c if x["n"]==n]
        stat=dict(n=n,circuits=len(rr),rank_evals=sum(x["trials"] for x in rr),
                  exact_d_mean=mean(rr,"d"),min_d=min(x["d"] for x in rr),max_d=max(x["d"] for x in rr),
                  d_equals_d2=sum(x["d"]==x["d2"] for x in rr),
                  corr_d_d2=rho([x["d"] for x in rr],[x["d2"] for x in rr]),
                  corr_d_weight=rho([x["d"] for x in rr],[x["mean_weight"] for x in rr]),
                  corr_full_d=rho([x["full"] for x in rr],[x["d"] for x in rr]),
                  corr_full_weight=rho([x["full"] for x in rr],[x["mean_weight"] for x in rr]))
        c_summary.append(stat)
        print("C",stat)
        if n==16:
            diff=stat["corr_d_d2"]-stat["corr_d_weight"]
            checks.append(dict(hypothesis="H4",passed=diff>=.1,statistic=f"{diff:.8f}, threshold .1",ci="descriptive exact enumeration of sampled codes"))
    write_csv("C_summary.csv",c_summary,out)
    write_csv("hypotheses.csv",checks,out)
    print("hypotheses",checks)
    print("main evaluation counts",sum(x["trials"] for x in a),sum(x["trials"] for x in b),sum(x["trials"] for x in c))
    
if __name__=="__main__":
    main()
