"""Aggregate each circuit seed first; bootstrap pairs, not masks."""
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path
from experiment import NS, rng, write_csv

OUT=Path(__file__).resolve().parent


def quantile(values,p):
    a=sorted(values)
    i=(len(a)-1)*p
    j=int(i)
    return a[j]+(i-j)*(a[min(j+1,len(a)-1)]-a[j])


def paired(a,b,tag):
    d=[a[s]-b[s] for s in sorted(a)]
    r=rng("bootstrap",tag)
    draws=[st.mean(r.choices(d,k=len(d))) for _ in range(2000)]
    return st.mean(d),quantile(draws,.025),quantile(draws,.975)


def ranks(x):
    order=sorted(range(len(x)),key=x.__getitem__)
    out=[0.0]*len(x)
    i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]:
            j+=1
        for t in order[i:j]:
            out[t]=(i+j-1)/2
        i=j
    return out


def corr(x,y):
    if len(set(x))<2 or len(set(y))<2:
        return float("nan")
    return st.correlation(ranks(x),ranks(y))


def fullprob(n,k):
    return math.prod(1-2**(i-n) for i in range(k)) if n>=k else 0


def load():
    data=[]
    for n in NS:
        with (OUT/f"raw_{n}.csv").open() as f:
            for row in csv.DictReader(f):
                for key in row.keys()-{"method","layout","kind"}:
                    row[key]=int(row[key])
                row["full"]=row["success"]/row["trials"]
                row["deficiency"]=row["deficiency_sum"]/row["trials"]
                row["mean_weight"]=row["weight_sum"]/row["k"]
                data.append(row)
    return data


def main():
    data=load()
    grouped=defaultdict(list)
    cols=("n","rounds","method","layout","erasures","kind")
    for row in data:
        grouped[tuple(row[k] for k in cols)].append(row)
    summaries=[]
    for keys,rows in sorted(grouped.items()):
        assert len(rows)==24
        assert {row["seed"] for row in rows}==set(range(24))
        summaries.append(dict(zip(cols,keys),seeds=len(rows),
                              evaluations=sum(x["trials"] for x in rows),
                              full=round(st.mean(x["full"] for x in rows),8),
                              mean_deficiency=round(st.mean(x["deficiency"] for x in rows),8),
                              worst_deficiency=max(x["worst_deficiency"] for x in rows),
                              mean_weight=round(st.mean(x["mean_weight"] for x in rows),8),
                              min_weight=min(x["min_weight"] for x in rows),
                              mean_zero_rows=round(st.mean(x["zero_rows"] for x in rows),8),
                              mean_unique_nonzero=round(st.mean(x["unique_nonzero"] for x in rows),8)))
    write_csv(OUT/"summary.csv",summaries)
    print("rows",len(data),"evaluations",sum(row["trials"] for row in data))
    print("local circuits",sum(1 for row in data if row["rounds"]>0)//6)
    def get(n,r,meth,layout,m,kind):
        return grouped[n,r,meth,layout,m,kind]
    def metric(n,r,meth,layout,m,kind):
        return {row["seed"]:row["full"] for row in get(n,r,meth,layout,m,kind)}
    checks=[]
    for tag, a,b,threshold in [
        ("H1",metric(48,8,"fresh","interleaved",18,"random"),metric(48,8,"periodic","interleaved",18,"random"),.10),
        ("H2",metric(48,4,"fresh","interleaved",12,"burst"),metric(48,4,"fresh","block",12,"burst"),.20),
    ]:
        delta,lo,hi=paired(a,b,tag)
        row=dict(hypothesis=tag,mean_a=st.mean(a.values()),mean_b=st.mean(b.values()),delta=delta,lo95=lo,hi95=hi,threshold=threshold,passed=delta>=threshold and lo>0)
        checks.append(row)
        print(row)
    write_csv(OUT/"hypotheses.csv",checks)
    for r in (2,4,8,16):
        print("n48 r",r)
        for method in ("periodic","fresh","shuffled","brick"):
            rs=[get(48,r,method,"interleaved",18,kind) for kind in ("random","burst")]
            print(method,"random/burst",*[round(st.mean(x["full"] for x in v),4) for v in rs],"mean_weight",round(st.mean(x["mean_weight"] for x in rs[0]),3),"def",*[round(st.mean(x["deficiency"] for x in v),3) for v in rs])
    for n in NS:
        for m in (n//4,3*n//8,n//2):
            rows=get(n,0,"dense","interleaved",m,"random")
            print("dense",n,m,"observed",round(st.mean(x["full"] for x in rows),5),"expected",round(fullprob(n-m,n//2)/fullprob(n,n//2),5))
    rs=[x for x in data if x["n"]==48 and x["rounds"]==8 and x["layout"]=="interleaved" and x["erasures"]==18 and x["kind"]=="random"]
    print("Spearman weight vs random success all local methods",corr([x["mean_weight"] for x in rs],[x["full"] for x in rs]))
    for method in ("periodic","fresh","shuffled"):
        sub=[x for x in rs if x["method"]==method]
        print("Spearman",method,corr([x["mean_weight"] for x in sub],[x["full"] for x in sub]))
    print("n48 r4 burst m12 layouts")
    for meth in ("periodic","fresh","shuffled","brick"):
        print(meth,*[round(st.mean(x["full"] for x in get(48,4,meth,l,12,"burst")),4) for l in ("interleaved","block")])


if __name__=="__main__":
    main()
