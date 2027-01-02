"""Exact-depth classical XOR schedule search, Python stdlib, synthetic data."""
from collections import Counter
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import random
import time

OUT = Path(__file__).resolve().parent
SIZES = (48, 96, 192)
R = 8
A_SEEDS = range(100,124)
B_SEEDS = range(200,216)
C_SEEDS = range(300,332)
BUDGET = 128


def rng(*keys):
    return random.Random(":".join(map(str,(2027010213,*keys))))


def base_gates(n):
    return [(i,(i+d)%n) for i in range(n) for d in (1,-1)]


def free_schedule(n,r,seed,method):
    base=base_gates(n)
    first=base[:]
    rng("free",n,seed,0).shuffle(first)
    if method=="periodic":
        return first*r
    if method=="fresh":
        result=first[:]
        for t in range(1,r):
            block=base[:]
            rng("free",n,seed,t).shuffle(block)
            result.extend(block)
        return result
    if method=="shuffled":
        seq=base*r
        rng("free-all",n,seed,r).shuffle(seq)
        return seq
    raise ValueError(method)


def layers(n,r,seed,method,tag):
    first=rng(tag,n,seed,0).getrandbits(n)
    if method=="periodic":
        return (first,)*r
    if method=="fresh":
        return (first,)+tuple(rng(tag,n,seed,t).getrandbits(n) for t in range(1,r))
    raise ValueError(method)


def layer_schedule(n,state):
    """For each round E,O,E,O; each matching is disjoint; inverse directions."""
    for pattern in state:
        for phase in range(4):
            for e in range(phase%2,n,2):
                b=(e+1)%n
                reverse=((pattern>>e)&1) ^ (phase//2)
                yield (b,e) if reverse else (e,b)


def depth(n, seq, return_layers=False):
    last=[0]*n
    assigned=[]
    for i,j in seq:
        t=max(last[i],last[j])+1
        last[i]=last[j]=t
        if return_layers:
            assigned.append(t)
    return (max(last),assigned) if return_layers else max(last)


def initial(n):
    return [1<<(i//2) if i%2==0 else 0 for i in range(n)]


def apply(g,seq):
    g=list(g)
    for i,j in seq:
        g[j]^=g[i]
    return g


def encode(n,state):
    return apply(initial(n),layer_schedule(n,state))


def rank(rows,k):
    pivots=[0]*k
    count=0
    for x in rows:
        while x:
            j=x.bit_length()-1
            if pivots[j]:
                x^=pivots[j]
            else:
                pivots[j]=x
                count+=1
                break
        if count==k:
            return count
    return count


def output_columns(g,k):
    cols=[0]*k
    for i,word in enumerate(g):
        while word:
            bit=word & -word
            cols[bit.bit_length()-1] |= 1<<i
            word ^= bit
    return cols


def weights(g,k):
    w=[c.bit_count() for c in output_columns(g,k)]
    return sum(w),min(w)


def min_dist(cols):
    # Gray code visits all nonzero messages with exactly one column XOR.
    previous=0
    y=0
    d=len(cols)*2
    witness=0
    for i in range(1,1<<len(cols)):
        x=i^(i>>1)
        y ^= cols[(x^previous).bit_length()-1]
        w=y.bit_count()
        if w<d:
            d,witness=w,x
        previous=x
    return d,witness


def d2(cols):
    return min([c.bit_count() for c in cols]+[(a^b).bit_count() for a,b in itertools.combinations(cols,2)])


def burst(n,m,start):
    return sum(1<<((start+i)%n) for i in range(m))


def all_burst(n,m):
    return [burst(n,m,a) for a in range(n)]


def components(n, mask):
    rotated=((mask<<1)&((1<<n)-1)) | (mask>>(n-1))
    return (mask & ~rotated).bit_count()


def draw_masks(n,m,count,kind,rr,excluded=()):
    seen=set(excluded)
    result=[]
    for _ in range(100000):
        if len(result)==count:
            return result
        if kind=="uniform":
            mask=sum(1<<i for i in rr.sample(range(n),m))
        elif kind=="burst":
            mask=burst(n,m,rr.randrange(n))
        elif kind=="double":
            a=burst(n,m//2,rr.randrange(n))
            b=burst(n,m-m//2,rr.randrange(n))
            if a&b or components(n,a|b)!=2:
                continue
            mask=a|b
        else:
            raise ValueError(kind)
        if mask not in seen:
            seen.add(mask)
            result.append(mask)
    raise RuntimeError("mask sampling exhausted")


def survivors(n,masks):
    return [tuple(i for i in range(n) if not (mask>>i)&1) for mask in masks]


def evaluate(g,k,ss):
    total=success=worst=0
    for s in ss:
        d=k-rank((g[i] for i in s),k)
        total+=d
        success+=d==0
        worst=max(worst,d)
    return success,total,worst


def write_csv(name,rows,out):
    with (out/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def record(g,k,ss,**kwargs):
    success,defsum,worst=evaluate(g,k,ss)
    return dict(**kwargs,trials=len(ss),success=success,defsum=defsum,worst=worst)


def check_seq(n,r,seq):
    assert Counter(seq)==Counter(base_gates(n)*r)


def a_run(n,out):
    rows=[]
    m=3*n//8
    for seed in A_SEEDS:
        mask_sets={"uniform":draw_masks(n,m,48,"uniform",rng("A-mask",n,seed)),
                   "burst":all_burst(n,m)}
        ss={kind:survivors(n,mm) for kind,mm in mask_sets.items()}
        for model,meth in [("free",x) for x in ("periodic","fresh","shuffled")]+[("layer",x) for x in ("periodic","fresh")]:
            seq=free_schedule(n,R,seed,meth) if model=="free" else list(layer_schedule(n,layers(n,R,seed,meth,"A-layer")))
            check_seq(n,R,seq)
            d=depth(n,seq)
            if model=="layer":
                assert d==4*R
            g=apply(initial(n),seq)
            assert rank(g,n//2)==n//2
            w,wmin=weights(g,n//2)
            for kind,s in ss.items():
                rows.append(record(g,n//2,s,n=n,seed=seed,model=model,method=meth,
                                   depth=d,gate_count=len(seq),weight_sum=w,min_weight=wmin,
                                   m=m,kind=kind))
    write_csv(f"A_{n}.csv",rows,out)
    print("A",n,"circuits",len(rows)//2,"rank eval",sum(x["trials"] for x in rows),flush=True)


def train_masks(n,seed):
    m=3*n//8
    a=draw_masks(n,m,12,"uniform",rng("train-u",n,seed))
    b=draw_masks(n,m,12,"burst",rng("train-b",n,seed),a)
    assert len(set(a+b))==24
    return a+b


def test_sets(n,seed,train):
    result={}
    for m in (n//4,3*n//8,7*n//16):
        excluded=set(train) if m==3*n//8 else set()
        for kind in ("uniform","double"):
            result[m,kind]=draw_masks(n,m,48,kind,rng("TEST",n,m,seed,kind),excluded)
        full=all_burst(n,m)
        result[m,"burst"]=[mask for mask in full if mask not in excluded]
        if excluded:
            result[m,"burst_all"]=full
        for (mm,kind),values in result.items():
            if mm==m and kind!="burst_all":
                assert not (set(values)&excluded)
                assert all(x.bit_count()==m for x in values)
                assert len(set(values))==len(values)
    return result


def mutation(state,proposal):
    edge,t,global_flip=proposal
    bit=1<<edge
    if global_flip:
        return tuple(x^bit for x in state)
    return tuple(x^bit if i==t else x for i,x in enumerate(state))


def score_state(n,state,ss):
    g=encode(n,state)
    total,minw=weights(g,n//2)
    ok,df,worst=evaluate(g,n//2,ss)
    return (df,ok,total,minw,worst)


def rank_key(s):
    return (-s[0],s[1],s[2])


def spread_key(s):
    return (s[2],s[3])


def search(n,base,ss,proposals,method,seed,initial_score=None):
    current=best=base
    cs=bs=score_state(n,base,ss) if initial_score is None else initial_score
    key=spread_key if method=="spread" else rank_key
    accepted=improved=0
    trace=[]
    for i,p in enumerate(proposals,1):
        cand=mutation(current,p)
        s=score_state(n,cand,ss)
        if method=="random-best" or key(s)>key(cs):
            current,cs=cand,s
            accepted+=1
        if key(cs)>key(bs):
            best,bs=current,cs
            improved+=1
        if i%16==0 or i==len(proposals):
            trace.append(dict(n=n,seed=seed,method=method,candidates=i,accepted=accepted,
                              best_updates=improved,best_train_defsum=bs[0],
                              best_train_success=bs[1],best_weight_sum=bs[2],best_min_weight=bs[3],
                              current_train_defsum=cs[0],current_weight_sum=cs[2]))
    return best,bs,trace


def b_run(n,out):
    rows=[]; traces=[]; states=[]
    for seed in B_SEEDS:
        base=layers(n,R,seed,"periodic","B-layer")
        train=train_masks(n,seed)
        ss=survivors(n,train)
        init_score=score_state(n,base,ss)
        rand=rng("proposal",n,seed)
        proposals=[(rand.randrange(n),rand.randrange(R),rand.random()<.5) for _ in range(BUDGET)]
        chosen={"periodic":(base,init_score)}
        for method in ("spread","rank","random-best"):
            state,bs,trace=search(n,base,ss,proposals,method,seed,init_score)
            chosen[method]=(state,bs)
            traces.extend(trace)
        # No held-out information is used above this line.
        mm=test_sets(n,seed,train)
        holdout={key:survivors(n,ms) for key,ms in mm.items()}
        for method,(state,ts) in chosen.items():
            seq=list(layer_schedule(n,state))
            check_seq(n,R,seq)
            d=depth(n,seq)
            assert d==4*R
            g=apply(initial(n),seq)
            assert rank(g,n//2)==n//2
            cols=output_columns(g,n//2)
            # Verify actual support of each input column is inside its depth light cone.
            for j,col in enumerate(cols):
                support=[i for i in range(n) if (col>>i)&1]
                assert all(min((i-2*j)%n,(2*j-i)%n)<=d for i in support)
            states.append(dict(n=n,seed=seed,method=method,depth=d,gates=len(seq),
                               orientations=[hex(p) for p in state],
                               train_masks=[hex(x) for x in train],
                               train_defsum=ts[0],train_success=ts[1],
                               weight_sum=ts[2],min_weight=ts[3]))
            for (m,kind),s in holdout.items():
                row=record(g,n//2,s,n=n,seed=seed,method=method,depth=d,gate_count=len(seq),
                           m=m,kind=kind,weight_sum=ts[2],min_weight=ts[3],
                           training_defsum=ts[0],training_success=ts[1])
                if n==192 and m==3*n//8 and kind in ("burst","burst_all"):
                    assert row["success"]==0
                rows.append(row)
        if (seed-B_SEEDS.start+1)%4==0:
            print("B",n,"seed",seed,"done",flush=True)
    write_csv(f"B_{n}.csv",rows,out)
    write_csv(f"trace_{n}.csv",traces,out)
    (out/f"states_{n}.json").write_text(json.dumps(states,separators=(",",":"))+"\n")
    print("B",n,"selected circuits",len(states),"candidates",len(B_SEEDS)*3*BUDGET,
          "candidate rank eval",len(B_SEEDS)*3*BUDGET*24,
          "initial rank eval",len(B_SEEDS)*24,"test rank eval",sum(x["trials"] for x in rows),flush=True)


def c_run(out):
    rows=[]
    for n in (12,16):
        k=n//2
        m=3*n//8
        masks=[sum(1<<i for i in comb) for comb in itertools.combinations(range(n),m)]
        ss=survivors(n,masks)
        for r in (2,4):
            for seed in C_SEEDS:
                for method in ("periodic","fresh"):
                    g=encode(n,layers(n,r,seed,method,"C-layer"))
                    assert rank(g,k)==k
                    cols=output_columns(g,k)
                    d,wit=min_dist(cols)
                    d_pair=d2(cols)
                    assert 1<=d<=d_pair<=min(c.bit_count() for c in cols)
                    # Exact certificate: erase the minimum codeword support.
                    erased=sum(((row&wit).bit_count()%2)<<i for i,row in enumerate(g))
                    assert erased.bit_count()==d
                    assert evaluate(g,k,survivors(n,[erased]))[0]==0
                    row=record(g,k,ss,n=n,rounds=r,seed=seed,method=method,m=m,
                               d=d,d2=d_pair,weight_sum=sum(c.bit_count() for c in cols),
                               min_weight=min(c.bit_count() for c in cols),witness=wit)
                    rows.append(row)
    write_csv("C_small.csv",rows,out)
    print("C circuits",len(rows),"exhaustive rank eval",sum(x["trials"] for x in rows),
          "nonzero codewords",sum((1<<(x["n"]//2))-1 for x in rows),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--phase",choices=("A","B","C","all"),default="all")
    p.add_argument("--size",type=int,choices=SIZES,nargs="+",default=SIZES)
    arg=p.parse_args()
    arg.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    if arg.phase in ("A","all"):
        for n in arg.size:
            a_run(n,arg.out)
    if arg.phase in ("B","all"):
        for n in arg.size:
            b_run(n,arg.out)
    if arg.phase in ("C","all"):
        c_run(arg.out)
    print("elapsed seconds",round(time.monotonic()-start,3),flush=True)

if __name__=="__main__":
    main()
