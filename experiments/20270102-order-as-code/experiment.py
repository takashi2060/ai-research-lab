"""Classical reversible XOR circuits; all inputs and masks synthesized locally."""
import argparse
import csv
import itertools
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

NS = (24, 48, 96)
ROUNDS = (2, 4, 8, 16)
SEEDS = range(24)
LAYOUTS = ("interleaved", "block")
METHODS = ("periodic", "fresh", "shuffled", "brick")
OUT = Path(__file__).resolve().parent


def rng(*keys):
    return random.Random(":".join(map(str, (20270102, *keys))))


def gates(n):
    return [(u, v) for u in range(n) for v in ((u+1)%n, (u-1)%n)]


def schedule(n, r, seed, method):
    base = gates(n)
    first = base[:]
    rng("round", n, seed, 0).shuffle(first)
    if method == "periodic":
        return first*r
    if method == "fresh":
        all_gates = first[:]
        for t in range(1, r):
            block = base[:]
            rng("round", n, seed, t).shuffle(block)
            all_gates.extend(block)
        return all_gates
    if method == "shuffled":
        all_gates = base*r
        rng("all", n, r, seed).shuffle(all_gates)
        return all_gates
    if method == "brick":
        return [(u, v) for parity in (0, 1) for reverse in (False, True)
                for a in range(parity, n, 2)
                for u, v in [((a+1)%n, a) if reverse else (a, (a+1)%n)]]*r
    raise ValueError(method)


def initial(n, layout):
    g = [0]*n
    for j in range(n//2):
        g[2*j if layout == "interleaved" else j] = 1 << j
    return g


def apply(g, seq):
    g = list(g)
    for u, v in seq:
        g[v] ^= g[u]
    return g


def rank(rows, k):
    pivots = [0]*k
    count = 0
    for word in rows:
        while word:
            i = word.bit_length()-1
            if pivots[i]:
                word ^= pivots[i]
            else:
                pivots[i] = word
                count += 1
                break
        if count == k:
            return count
    return count


def dense(n, k, seed):
    randomizer = rng("dense", n, seed)
    while True:
        g = [randomizer.getrandbits(k) for _ in range(n)]
        if rank(g, k) == k:
            return g


def weights(g, k):
    return tuple(sum((x >> j)&1 for x in g) for j in range(k))


def masks(n, m, seed):
    rr = rng("mask", n, m, seed)
    random_masks = []
    allpos = set(range(n))
    for _ in range(32):
        erased = set(rr.sample(range(n), m))
        random_masks.append(tuple(sorted(allpos-erased)))
    burst_masks = [tuple((start+i)%n for i in range(m, n))
                   for start in range(n)]
    return {"random": random_masks, "burst": burst_masks}


def score(g, k, survivors):
    deficiency = [k-rank((g[i] for i in s), k) for s in survivors]
    return sum(d == 0 for d in deficiency), sum(deficiency), max(deficiency)


def exact_random(n, m):
    return tuple(itertools.combinations(range(n), n-m))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def small(out):
    n, k, m = 8, 4, 3
    survivors = exact_random(n, m)
    burst = masks(n, m, 0)["burst"]
    groups = {}
    records = []
    best = None
    for seed in range(2000):
        seq = gates(n)
        rng("small", seed).shuffle(seq)
        g = apply(initial(n, "interleaved"), seq)
        w = weights(g, k)
        success, deficiency, worst = score(g, k, survivors)
        bsuccess, bdef, bworst = score(g, k, burst)
        row = dict(seed=seed, weights="-".join(map(str,w)), random_success=success,
                   random_trials=len(survivors), burst_success=bsuccess,
                   burst_trials=len(burst), deficiency_sum=deficiency,
                   worst_deficiency=worst)
        records.append(row)
        if w not in groups:
            groups[w] = [row, row]
        else:
            if success < groups[w][0]["random_success"]:
                groups[w][0] = row
            if success > groups[w][1]["random_success"]:
                groups[w][1] = row
        lo, hi = groups[w]
        gap = hi["random_success"]-lo["random_success"]
        if best is None or gap > best[0]:
            best = (gap, lo, hi)
    write_csv(out/"small.csv", records)
    gap, lo, hi = best
    pair = []
    for row in (lo, hi):
        seq = gates(n)
        rng("small", row["seed"]).shuffle(seq)
        g = apply(initial(n, "interleaved"), seq)
        failed = [list(s) for s in survivors if rank((g[i] for i in s), k) != k]
        pair.append(dict(**row, gate_order=seq, generator_rows=[format(x,"04b") for x in g],
                         failed_survivor_sets=failed))
    data = dict(n=n,k=k,m=m,sampled=2000,distinct_weight_vectors=len(groups),
                gap_count=gap,gap=gap/len(survivors),pair=pair)
    (out/"counterexample.json").write_text(json.dumps(data,indent=2)+"\n")
    print("small", {key: data[key] for key in ("sampled","distinct_weight_vectors","gap")}, flush=True)


def run_size(n, out):
    k = n//2
    rows=[]
    start=time.monotonic()
    for seed in SEEDS:
        mm=[(m,masks(n,m,seed)) for m in (n//4,3*n//8,n//2)]
        dd=dense(n,k,seed)
        runs=[(r,method,schedule(n,r,seed,method)) for r in ROUNDS for method in METHODS]
        runs += [(0,"identity",[]),(0,"dense",[])]
        for r,method,seq in runs:
            if method in METHODS:
                assert Counter(seq)==Counter(gates(n)*r)
            for layout in LAYOUTS:
                g=dd if method=="dense" else apply(initial(n,layout),seq)
                assert rank(g,k)==k
                w=weights(g,k)
                for m, md in mm:
                    for kind, surv in md.items():
                        success,defsum,worst=score(g,k,surv)
                        rows.append(dict(n=n,k=k,seed=seed,rounds=r,method=method,layout=layout,
                                         erasures=m,kind=kind,trials=len(surv),success=success,
                                         deficiency_sum=defsum,worst_deficiency=worst,
                                         weight_sum=sum(w),min_weight=min(w),
                                         zero_rows=g.count(0),unique_nonzero=len(set(g)-{0})))
    write_csv(out/f"raw_{n}.csv",rows)
    print(f"n={n} rows={len(rows)} evaluations={sum(x['trials'] for x in rows)} seconds={time.monotonic()-start:.2f}",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--size",type=int,choices=NS,nargs="+",default=NS)
    p.add_argument("--skip-small",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.skip_small:
        small(a.out)
    for n in a.size:
        run_size(n,a.out)


if __name__=="__main__":
    main()
