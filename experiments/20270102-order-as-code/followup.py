"""Independent schedule persistence replication; post-primary diagnostics."""
import statistics as st
import json
from collections import Counter,defaultdict
from experiment import *
from analyze import paired

def make(n,r,seed,method):
    first=gates(n)
    rng("round",n,seed,0).shuffle(first)
    if method=="rotate":
        seq=[]
        for t in range(r):
            offset=0 if t==0 else rng("rotation",n,seed,t).randrange(2*n)
            seq.extend(first[offset:]+first[:offset])
        return seq
    if method=="reverse":
        return (first+first[::-1])*(r//2)
    q=int(method.removeprefix("refresh"))
    seq=[]
    for t in range(0,r,q):
        block=gates(n)
        rng("round",n,seed,t).shuffle(block)
        seq.extend(block*q)
    return seq

def trial():
    rows=[]
    for n in (48,96):
        k,m=n//2,3*n//8
        for seed in range(24,48):
            mm=masks(n,m,seed)
            for meth in ("refresh1","refresh2","refresh4","refresh8","rotate","reverse"):
                seq=make(n,8,seed,meth)
                assert Counter(seq)==Counter(gates(n)*8)
                g=apply(initial(n,"interleaved"),seq)
                assert rank(g,k)==k
                if meth=="reverse":
                    assert g==initial(n,"interleaved")
                w=weights(g,k)
                for kind,surv in mm.items():
                    success,df,worst=score(g,k,surv)
                    rows.append(dict(n=n,seed=seed,method=meth,kind=kind,trials=len(surv),
                                     success=success,deficiency_sum=df,worst=worst,
                                     weight_sum=sum(w),min_weight=min(w),zero_rows=g.count(0),
                                     unique_nonzero=len(set(g)-{0})))
    write_csv(OUT/"followup_raw.csv",rows)
    group=defaultdict(list)
    for x in rows:
        group[x["n"],x["method"],x["kind"]].append(x)
    summary=[]
    for (n,meth,kind),vv in sorted(group.items()):
        summary.append(dict(n=n,method=meth,kind=kind,seeds=len(vv),
                            full=st.mean(x["success"]/x["trials"] for x in vv),
                            mean_deficiency=st.mean(x["deficiency_sum"]/x["trials"] for x in vv),
                            mean_weight=st.mean(x["weight_sum"]/(n//2) for x in vv)))
    write_csv(OUT/"followup_summary.csv",summary)
    for n in (48,96):
        a,b=({x["seed"]:x["success"]/x["trials"] for x in group[n,meth,"random"]}
             for meth in ("refresh8","refresh1"))
        print("S1",n,"mean pair-diff, 95% CI",paired(a,b,f"S1-{n}"))
        for meth in ("refresh1","refresh2","refresh4","refresh8","rotate","reverse"):
            print(n,meth,[(x["kind"],round(x["full"],5),round(x["mean_weight"],3)) for x in summary if x["n"]==n and x["method"]==meth])
    print("followup",len(rows),"rows",sum(x["trials"] for x in rows),"rank evaluations")

def diagnostics():
    n,k,m=48,24,12
    cases=[]
    for seed in SEEDS:
        g=apply(initial(n,"block"),schedule(n,4,seed,"fresh"))
        for a in range(n):
            erased={(a+i)%n for i in range(m)}
            touches=len(erased&set(range(k)))
            succ=int(rank((g[i] for i in range(n) if i not in erased),k)==k)
            cases.append(dict(seed=seed,start=a,initial_information_erased=touches,success=succ))
    write_csv(OUT/"burst_diagnostic.csv",cases)
    for label,rows in [("no initial source",[x for x in cases if x["initial_information_erased"]==0]),
                       ("some initial source",[x for x in cases if x["initial_information_erased"]>0])]:
        print(label,len(rows),sum(x["success"] for x in rows),st.mean(x["success"] for x in rows))
    for n in NS:
        for r in ROUNDS:
            initial_g=initial(n,"interleaved")
            g=apply(initial_g,schedule(n,r,0,"brick"))
            assert g==[initial_g[(i-2*r)%n] for i in range(n)]
    print("brick interleaved exactly shift +2 per round at all tested sizes and rounds")
    for p in json.loads((OUT/"counterexample.json").read_text())["pair"]:
        g=apply(initial(8,"interleaved"),p["gate_order"])
        count=0
        for surv in exact_random(8,3):
            words={tuple((g[i]&x).bit_count()%2 for i in surv) for x in range(16)}
            count+=len(words)==16
        assert count==p["random_success"]
        print("direct codeword enumeration seed",p["seed"],"recovery",count,"/56")

if __name__=="__main__":
    trial()
    diagnostics()
