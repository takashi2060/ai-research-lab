"""Post-primary kernel decomposition and independent short-witness search."""
from pathlib import Path
import argparse
import json
import csv
import statistics as st
import time
from experiment import *
from analyze import paired

def ordered_q(cols,keep):
    signatures={c&keep for c in cols}
    signatures.discard(0)
    return len(cols)-len(signatures)

def col_def(cols,keep,n):
    return len(cols)-rank((c&keep for c in cols),n)

def keepmasks(n,mm):
    full=(1<<n)-1
    return [full^m for m in mm]

def witness_eval(cols,n,kk):
    ds=qs=success=qzero=unexplained=worst=0
    for keep in kk:
        d=col_def(cols,keep,n)
        q=ordered_q(cols,keep)
        assert 0<=q<=d
        ds+=d; qs+=q
        success+=d==0; qzero+=q==0
        unexplained+=(q==0 and d>0)
        worst=max(worst,d)
    return ds,qs,success,qzero,unexplained,worst

def diagnostic(out):
    rows=[]
    for n in SIZES:
        m=3*n//8
        for seed in A_SEEDS:
            mm={"uniform":draw_masks(n,m,48,"uniform",rng("A-mask",n,seed)),
                "burst":all_burst(n,m)}
            for meth in ("periodic","fresh"):
                g=encode(n,layers(n,R,seed,meth,"A-layer"))
                cols=output_columns(g,n//2)
                for kind,ms in mm.items():
                    d,q,ok,qzero,un,worst=witness_eval(cols,n,keepmasks(n,ms))
                    check=evaluate(g,n//2,survivors(n,ms))
                    assert check==(ok,d,worst)
                    rows.append(dict(n=n,seed=seed,method=meth,kind=kind,trials=len(ms),
                                     defsum=d,qsum=q,qzero=qzero,success=ok,q0_dpos=un,
                                     pair_bound=d2(cols),mean_weight=sum(c.bit_count() for c in cols)/(n//2)))
    write_csv("kernel_diagnostic.csv",rows,out)
    for n in SIZES:
        for kind in ("uniform","burst"):
            v={}
            for meth in ("periodic","fresh"):
                rr=[x for x in rows if (x["n"],x["method"],x["kind"])==(n,meth,kind)]
                cnt=sum(x["trials"] for x in rr)
                v[meth]=(sum(x["defsum"] for x in rr)/cnt,sum(x["qsum"] for x in rr)/cnt)
                print("D/Q",n,meth,kind,v[meth],"Q=0,D>0",sum(x["q0_dpos"] for x in rr),"/",cnt,
                      "d2 mean",st.mean(x["pair_bound"] for x in rr))
            dd=v["periodic"][0]-v["fresh"][0];dq=v["periodic"][1]-v["fresh"][1]
            if n==48 and kind=="uniform":
                s1=dd>0 and dq/dd>=.5
                print("S1",s1,"D diff",dd,"Q diff",dq,"fraction",dq/dd if dd else None)
    # Choose a small distance counterexample by exact recorded d2-d.
    with (out/"C_small.csv").open() as f:
        allrows=list(csv.DictReader(f))
    row=max(allrows,key=lambda x:int(x["d2"])-int(x["d"]))
    n,r,seed,d,dp=(int(row[x]) for x in ("n","rounds","seed","d","d2"))
    state=layers(n,r,seed,row["method"],"C-layer")
    g=encode(n,state)
    cols=output_columns(g,n//2)
    found,wit=min_dist(cols)
    direct=[sum(((x&v).bit_count()%2)<<i for i,v in enumerate(g)) for x in range(1,1<<(n//2))]
    assert found==d==min(x.bit_count() for x in direct)
    assert dp==d2(cols)
    erased=direct[wit-1]
    keep=((1<<n)-1)^erased
    assert ordered_q(cols,keep)==0 if dp>d else True
    assert col_def(cols,keep,n)>0
    case=dict(n=n,r=r,seed=seed,method=row["method"],d=d,d2=dp,
              input_witness=wit,input_weight=wit.bit_count(),erase_mask=hex(erased),
              Q=ordered_q(cols,keep),D=col_def(cols,keep,n),
              orientation=[hex(x) for x in state],generator_rows=[hex(x) for x in g])
    (out/"distance_counterexample.json").write_text(json.dumps(case,indent=2)+"\n")
    print("distance counterexample",case)

def s_score(n,state,keep):
    g=encode(n,state)
    cols=output_columns(g,n//2)
    d,q,ok,qzero,un,worst=witness_eval(cols,n,keep)
    total=sum(c.bit_count() for c in cols)
    return (d,q,ok,qzero,total)

def key(score,method):
    d,q,ok,qzero,w=score
    return (-d,ok,w) if method=="rank" else (-q,qzero,w)

def s_search(n,base,keep,proposals,method,init):
    curr=base;s=init;accepted=0
    for p in proposals:
        cand=mutation(curr,p)
        cs=s_score(n,cand,keep)
        if key(cs,method)>key(s,method):
            curr,s=cand,cs
            accepted+=1
    return curr,s,accepted

def replicate(n,out):
    rows=[];states=[]
    for seed in range(400,416):
        train=train_masks(n,seed)
        keep=keepmasks(n,train)
        r=rng("supp-mut",n,seed)
        proposals=[(r.randrange(n),r.randrange(R),r.random()<.5) for _ in range(BUDGET)]
        selected={}
        for start in ("periodic","fresh"):
            base=layers(n,R,seed,start,"S-layer")
            initialscore=s_score(n,base,keep)
            selected[start,"base"]=(base,initialscore,0)
            for meth in ("rank","short"):
                selected[start,meth]=s_search(n,base,keep,proposals,meth,initialscore)
        tests=test_sets(n,seed,train)
        for (start,meth),(state,score,acc) in selected.items():
            seq=list(layer_schedule(n,state))
            check_seq(n,R,seq)
            assert depth(n,seq)==32
            g=apply(initial(n),seq)
            cols=output_columns(g,n//2)
            assert rank(g,n//2)==n//2
            d,q,ok,qzero,w=score
            states.append(dict(n=n,seed=seed,start=start,method=meth,orientations=[hex(x) for x in state],
                               accepted=acc,train_D=d,train_Q=q,train_success=ok,train_qzero=qzero,weight_sum=w))
            for (m,kind),ms in tests.items():
                dd,qq,success,z,un,worst=witness_eval(cols,n,keepmasks(n,ms))
                assert evaluate(g,n//2,survivors(n,ms))==(success,dd,worst)
                rows.append(dict(n=n,seed=seed,start=start,method=meth,m=m,kind=kind,
                                 trials=len(ms),success=success,defsum=dd,qsum=qq,q0_dpos=un,
                                 train_D=d,train_Q=q,train_success=ok,weight_sum=w,accepted=acc))
    write_csv(f"supp_{n}.csv",rows,out)
    (out/f"supp_states_{n}.json").write_text(json.dumps(states,separators=(",",":"))+"\n")
    print("supp",n,"final",len(states),"candidate eval",16*2*2*BUDGET,
          "candidate rank and Q evaluations",16*2*2*BUDGET*24,
          "test masks",sum(x["trials"] for x in rows),flush=True)
    summary=[]
    mix={}
    for start in ("periodic","fresh"):
        for meth in ("base","rank","short"):
            rr=[x for x in rows if x["start"]==start and x["method"]==meth and x["m"]==3*n//8 and x["kind"] in ("uniform","burst","double")]
            mix[start,meth]={seed:st.mean(x["defsum"]/x["trials"] for x in rr if x["seed"]==seed) for seed in range(400,416)}
            print("S",n,start,meth,"Dmix",st.mean(mix[start,meth].values()),"Qmix",st.mean(x["qsum"]/x["trials"] for x in rr),"trainD",st.mean(x["train_D"]/24 for x in rr),"trainQ",st.mean(x["train_Q"]/24 for x in rr))
            for m in (n//4,3*n//8,7*n//16):
                for kind in ("uniform","burst","double"):
                    vv=[x for x in rows if x["start"]==start and x["method"]==meth and x["m"]==m and x["kind"]==kind]
                    summary.append(dict(n=n,start=start,method=meth,m=m,kind=kind,
                                        success=st.mean(x["success"]/x["trials"] for x in vv),
                                        D=st.mean(x["defsum"]/x["trials"] for x in vv),
                                        Q=st.mean(x["qsum"]/x["trials"] for x in vv)))
    write_csv(f"supp_summary_{n}.csv",summary,out)
    for start in ("periodic","fresh"):
        rg=paired(mix[start,"base"],mix[start,"rank"],f"s-{n}-{start}-rank")
        sg=paired(mix[start,"base"],mix[start,"short"],f"s-{n}-{start}-short")
        print("S pair base minus rank/short",n,start,rg,sg,"short/rank",sg[0]/rg[0] if rg[0]>0 else None)
        if n==48 and start=="periodic":
            print("S2",rg[0]>0 and sg[0]/rg[0]>=.8)
        if n==48 and start=="fresh":
            print("S3",rg[0]>=.25 and rg[1]>0)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--size",type=int,choices=(48,96),nargs="+",default=(48,96))
    p.add_argument("--skip-diagnostic",action="store_true")
    a=p.parse_args()
    start=time.monotonic()
    if not a.skip_diagnostic:
        diagnostic(a.out)
    for n in a.size:
        replicate(n,a.out)
    print("seconds",round(time.monotonic()-start,3))

if __name__=="__main__":
    main()
