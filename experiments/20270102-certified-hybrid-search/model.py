"""Primitives adapted from the lab-owned 20270102-depth-budgeted-code-search experiment."""
from collections import Counter
import itertools
import csv
import random

def rng(*keys):
    return random.Random(":".join(map(str,(2027010218,*keys))))

def base_gates(n):
    return [(i,(i+d)%n) for i in range(n) for d in (1,-1)]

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

def check_seq(n,r,seq):
    assert Counter(seq)==Counter(base_gates(n)*r)

def mutation(state,proposal):
    edge,t,global_flip=proposal
    bit=1<<edge
    if global_flip:
        return tuple(x^bit for x in state)
    return tuple(x^bit if i==t else x for i,x in enumerate(state))
