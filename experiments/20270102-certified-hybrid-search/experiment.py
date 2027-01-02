"""Certified and adaptive multi-fidelity XOR schedule search."""
import argparse
import itertools
import json
import random
import time
from pathlib import Path
from dataclasses import dataclass
from model import *

OUT=Path(__file__).resolve().parent
SIZES=(48,96,192)
SEEDS=range(500,512)
METHODS=("rank","early","cert","short","switch","random-best")
MODES=("count","rankcap","cpu")
R=8
CAPS={"count":128,"rankcap":512,"cpu":1024}
CPU_NS=120_000_000
RANK_CAP=1536

def keep(n,erasures):
    return ((1<<n)-1)^erasures

def mask_draw(n,m,count,kind,rr,excluded=()):
    seen=set(excluded); result=[]
    for _ in range(200000):
        if len(result)==count: return result
        if kind=="uniform":
            mask=sum(1<<i for i in rr.sample(range(n),m))
        else:
            blocks={"burst":1,"double":2,"triple":3}[kind]
            sizes=[m//blocks+(j<m%blocks) for j in range(blocks)]
            parts=[burst(n,sz,rr.randrange(n)) for sz in sizes]
            mask=0
            for p in parts: mask|=p
            if mask.bit_count()!=m or components(n,mask)!=blocks: continue
        if mask not in seen:
            seen.add(mask); result.append(mask)
    raise RuntimeError("mask draw exhausted")

def train_masks(n,seed):
    m=3*n//8
    a=mask_draw(n,m,12,"uniform",rng("train-u",n,seed))
    b=mask_draw(n,m,12 if n>=48 else n//2,"burst",rng("train-b",n,seed),a)
    return a+b

def test_sets(n,seed,train):
    m0=3*n//8; out={}
    for m in (n//4,m0,7*n//16):
        excl=set(train) if m==m0 else set()
        for kind in ("uniform","double","triple"):
            out[m,kind]=mask_draw(n,m,48,kind,rng("test",n,seed,m,kind),excl)
        bb=all_burst(n,m)
        out[m,"burst"]=[x for x in bb if x not in excl]
        if m==m0: out[m,"burst_all"]=bb
        for (mm,kind),masks in out.items():
            if mm!=m: continue
            assert len(set(masks))==len(masks) and all(x.bit_count()==m for x in masks)
            if kind!="burst_all": assert not set(masks)&excl
    return out

def get_cols(n,state):
    return output_columns(encode(n,state),n//2)

def obs(cols,keepmask):
    return [c&keepmask for c in cols]

def q_obs(s):
    signatures=set(s)
    signatures.discard(0)
    return len(s)-len(signatures)

def d_obs(s,n):
    return len(s)-rank(s,n)

def objective(defs,weight):
    return (-sum(defs),sum(d==0 for d in defs),weight)

class Stop(Exception): pass

@dataclass
class Cost:
    cap: int|None=None
    ranks: int=0
    qs: int=0
    encodes: int=0
    pre_reject: int=0
    partial_reject: int=0
    full_candidates: int=0
    diagnostics: int=0
    def d(self,s,n):
        if self.cap is not None and self.ranks>=self.cap: raise Stop
        self.ranks+=1
        return d_obs(s,n)
    def q(self,s):
        self.qs+=1
        return q_obs(s)
    def cols(self,n,state):
        self.encodes+=1
        return get_cols(n,state)

def full(n,cols,keeps,cost):
    return [cost.d(obs(cols,m),n) for m in keeps]

def q_full(cols,keeps,cost):
    return [cost.q(obs(cols,m)) for m in keeps]

def screen(n,cols,keeps,cost,inc_d,inc_key,weight,use_q):
    """Upper bound on full lexicographic key; None = certified non-improvement."""
    if use_q:
        sig=[obs(cols,m) for m in keeps]
        lb=[cost.q(s) for s in sig]
    else:
        sig=None
        lb=[0]*len(keeps)
    bound=sum(lb); upper=sum(q==0 for q in lb)
    if (-bound,upper,weight)<=inc_key:
        cost.pre_reject+=1
        return None
    ds=[None]*len(keeps)
    # Same order for early and cert. True incumbent is fully evaluated.
    order=sorted(range(len(keeps)),key=lambda j:(-inc_d[j],j))
    for pos,j in enumerate(order):
        d=cost.d(sig[j] if sig is not None else obs(cols,keeps[j]),n)
        assert d>=lb[j]
        bound+=d-lb[j]
        upper+=(d==0)-(lb[j]==0)
        ds[j]=d
        if (-bound,upper,weight)<=inc_key:
            if pos+1<len(order): cost.partial_reject+=1
            else: cost.full_candidates+=1
            return None
    cost.full_candidates+=1
    assert all(x is not None for x in ds)
    return ds

def proposal_list(n,r,seed,num):
    rr=rng("proposals",n,r,seed)
    return [(rr.randrange(n),rr.randrange(r),rr.random()<.5) for _ in range(num)]

def search(n,base,train,proposals,method,mode,*,fixed_count=None,cpu_ns=CPU_NS,rank_cap=RANK_CAP):
    start=time.process_time_ns()
    keeps=[keep(n,x) for x in train]
    cost=Cost(cap=rank_cap if mode=="rankcap" else None)
    current=best=base
    cols=cost.cols(n,base)
    weight=sum(c.bit_count() for c in cols)
    active="short" if method in ("short","switch") else method
    d_cur=None; q_cur=None
    if active=="short":
        q_cur=q_full(cols,keeps,cost)
        curr_key=objective(q_cur,weight)
    else:
        d_cur=full(n,cols,keeps,cost)
        curr_key=objective(d_cur,weight)
    best_key=curr_key
    complete=attempts=accepted=0; trace=[]; stall=0; switched=-1; switch_reason=""
    stop_reason="candidate_cap"; diagnostic_at=-1
    def diagnostic(idx,why):
        nonlocal active,d_cur,curr_key,best_key,switched,switch_reason,diagnostic_at
        # No held-out data, and no change to the chosen state at switch.
        cost.diagnostics+=1
        diag=full(n,cols,keeps,cost)
        diagnostic_at=idx
        residual=sum(diag)-sum(q_cur)
        if residual>=.5*len(keeps) or stall>=12 or idx>=64:
            active="cert";d_cur=diag;curr_key=objective(diag,weight);best_key=curr_key
            switched=idx
            switch_reason="residual" if residual>=.5*len(keeps) else ("stall" if stall>=12 else "64cap")
    try:
        if method=="switch": diagnostic(0,"initial")
        cap=fixed_count if fixed_count is not None else CAPS[mode]
        for p in proposals[:cap]:
            if mode=="cpu" and time.process_time_ns()-start>=cpu_ns:
                stop_reason="cpu";break
            attempts+=1
            state=mutation(current,p)
            cc=cost.cols(n,state)
            ww=sum(c.bit_count() for c in cc)
            ds=qs=None
            if active=="short":
                qs=q_full(cc,keeps,cost)
                ck=objective(qs,ww)
                good=ck>curr_key
            elif active in ("early","cert"):
                ds=screen(n,cc,keeps,cost,d_cur,curr_key,ww,active=="cert")
                good=ds is not None
                if good: ck=objective(ds,ww)
            else:
                ds=full(n,cc,keeps,cost)
                cost.full_candidates+=1
                ck=objective(ds,ww)
                good=ck>(best_key if method=="random-best" else curr_key)
            if method=="random-best":
                current=state
                if good: best,best_key=state,ck
            elif good:
                current=best=state
                cols,weight=cc,ww
                curr_key=best_key=ck
                if active=="short": q_cur=qs
                else: d_cur=ds
            accepted+=good
            trace.append("1" if good else "0")
            complete+=1
            stall=0 if good else stall+1
            if method=="switch" and active=="short" and diagnostic_at!=complete and (complete%16==0 or stall>=12 or complete>=64):
                diagnostic(complete,"checkpoint")
    except Stop:
        stop_reason="rank_cap"
    cpu=time.process_time_ns()-start
    if mode=="cpu" and stop_reason=="candidate_cap" and complete<CAPS[mode]:
        stop_reason="cpu"
    return best,dict(attempted=attempts,completed=complete,accepted=accepted,
                     ranks=cost.ranks,qs=cost.qs,encodes=cost.encodes,
                     pre_reject=cost.pre_reject,partial_reject=cost.partial_reject,
                     full_candidates=cost.full_candidates,diagnostics=cost.diagnostics,
                     switched=switched,switch_reason=switch_reason,stop_reason=stop_reason,
                     cpu_ns=cpu,trace="".join(trace))

def exact_metrics(n,cols,masks):
    ds=[];qs=[]
    for mask in masks:
        s=obs(cols,keep(n,mask)); d=d_obs(s,n);q=q_obs(s)
        assert 0<=q<=d
        ds.append(d);qs.append(q)
    return dict(trials=len(ds),success=sum(d==0 for d in ds),defsum=sum(ds),qsum=sum(qs),
                high=sum(ds)-sum(qs),q0_dpos=sum(q==0 and d>0 for q,d in zip(qs,ds)),
                worst=max(ds))

def run_size(n,mode,out,seedrange=SEEDS):
    rows=[];stats=[];states=[]
    for seed in seedrange:
        train=train_masks(n,seed)
        proposals=proposal_list(n,R,seed,max(CAPS.values()))
        for origin in ("periodic","fresh"):
            base=layers(n,R,seed,origin,"init")
            order=list(METHODS)
            rng("methodorder",n,seed,origin,mode).shuffle(order)
            selected={}
            for meth in order:
                state,res=search(n,base,train,proposals,meth,mode)
                selected[meth]=(state,res)
            if mode=="count":
                s0,t0=selected["rank"]
                for meth in ("early","cert"):
                    state,res=selected[meth]
                    assert state==s0 and res["trace"]==t0["trace"]
                assert t0["completed"]==128
            # Test masks generated after all methods' search.
            masks=test_sets(n,seed,train)
            for meth in METHODS:
                state,res=selected[meth]
                seq=list(layer_schedule(n,state));check_seq(n,R,seq)
                assert depth(n,seq)==32
                g=encode(n,state);assert rank(g,n//2)==n//2
                cc=output_columns(g,n//2)
                tm=exact_metrics(n,cc,train)
                stats.append(dict(n=n,mode=mode,seed=seed,origin=origin,method=meth,
                                  **res,train_D=tm["defsum"],train_Q=tm["qsum"],
                                  train_success=tm["success"],weight=sum(c.bit_count() for c in cc)))
                states.append(dict(n=n,mode=mode,seed=seed,origin=origin,method=meth,
                                   orientations=[hex(x) for x in state]))
                for (m,kind),mm in masks.items():
                    z=exact_metrics(n,cc,mm)
                    # Independent row-rank verification for all selected final matrices.
                    ok,df,worst=evaluate(g,n//2,survivors(n,mm))
                    assert (ok,df,worst)==(z["success"],z["defsum"],z["worst"])
                    if n==192 and m==72 and kind in ("burst","burst_all"): assert not ok
                    rows.append(dict(n=n,mode=mode,seed=seed,origin=origin,method=meth,m=m,kind=kind,**z))
        if (seed-seedrange.start+1)%4==0:
            print(n,mode,"seed",seed,"done",flush=True)
    write_csv(f"search_{n}_{mode}.csv",stats,out)
    write_csv(f"hold_{n}_{mode}.csv",rows,out)
    (out/f"states_{n}_{mode}.json").write_text(json.dumps(states,separators=(",",":"))+"\n")
    print("main",n,mode,"searches",len(stats),"candidates",sum(r["completed"] for r in stats),
          "rank calls",sum(r["ranks"] for r in stats),"Q calls",sum(r["qs"] for r in stats),
          "heldout",sum(r["trials"] for r in rows),flush=True)

def small(out):
    rows=[]
    for n in (12,16):
        r=4;m=3*n//8
        raw=[sum(1<<i for i in cs) for cs in itertools.combinations(range(n),m)]
        for seed in range(700,716):
            train=train_masks(n,seed)
            masks=[x for x in raw if x not in set(train)]
            props=proposal_list(n,r,seed,128)
            for origin in ("periodic","fresh"):
                base=layers(n,r,seed,origin,"small")
                selected={meth:search(n,base,train,props,meth,"count") for meth in METHODS}
                for meth in ("early","cert"):
                    assert selected[meth][0]==selected["rank"][0] and selected[meth][1]["trace"]==selected["rank"][1]["trace"]
                for meth,(state,res) in selected.items():
                    seq=list(layer_schedule(n,state));check_seq(n,r,seq);assert depth(n,seq)==16
                    g=encode(n,state);cols=output_columns(g,n//2)
                    d,w=min_dist(cols); d_pair=d2(cols)
                    assert 1<=d<=d_pair
                    erased=sum(((row&w).bit_count()%2)<<i for i,row in enumerate(g))
                    assert erased.bit_count()==d and d_obs(obs(cols,keep(n,erased)),n)>0
                    z=exact_metrics(n,cols,masks)
                    rows.append(dict(n=n,seed=seed,origin=origin,method=meth,d=d,d2=d_pair,witness=w,
                                     witness_Q=q_obs(obs(cols,keep(n,erased))),ranks=res["ranks"],qs=res["qs"],**z))
    write_csv("small.csv",rows,out)
    print("small",len(rows),"circuits","exact holdout masks",sum(x["trials"] for x in rows),flush=True)

def measure(out):
    rows=[]
    for n in SIZES:
        states=[layers(n,R,seed,origin,"micro") for seed in range(600,608) for origin in ("periodic","fresh")]
        tables=[]
        for i,state in enumerate(states):
            cols=get_cols(n,state)
            masks=train_masks(n,600+i//2)
            tables.extend(obs(cols,keep(n,m)) for m in masks)
        for rep in range(5):
            order=["Q","rank","encode_cols"] if rep%2==0 else ["encode_cols","rank","Q"]
            for method in order:
                checksum=0
                start=time.process_time_ns()
                if method=="encode_cols":
                    for _ in range(10):
                        for st in states: checksum+=sum(c.bit_count() for c in get_cols(n,st))
                    calls=10*len(states)
                else:
                    fn=q_obs if method=="Q" else lambda s:d_obs(s,n)
                    for _ in range(10):
                        for s in tables: checksum+=fn(s)
                    calls=10*len(tables)
                cpu=time.process_time_ns()-start
                rows.append(dict(n=n,rep=rep,method=method,calls=calls,cpu_ns=cpu,ns_per_call=cpu/calls,checksum=checksum))
    write_csv("micro.csv",rows,out)
    print("micro done",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--phase",choices=("main","small","micro","all"),default="all")
    p.add_argument("--size",type=int,choices=SIZES,nargs="+",default=SIZES)
    p.add_argument("--mode",choices=MODES,nargs="+",default=MODES)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    if a.phase in ("main","all"):
        for mode in a.mode:
            for n in a.size: run_size(n,mode,a.out)
    if a.phase in ("small","all"): small(a.out)
    if a.phase in ("micro","all"): measure(a.out)
    print("seconds",time.monotonic()-start,flush=True)

if __name__=="__main__":main()
