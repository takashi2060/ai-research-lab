"""Summaries and paired, seed-level bootstrap; no external dependencies."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict
import csv,random,json,sys
from experiment import SIZES,MODES,METHODS,write_csv
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent

def table(name):
    def number(x):
        try:return int(x)
        except ValueError:
            try:return float(x)
            except ValueError:return x
    with (P/name).open() as f:
        return [{k:(v if k=='trace' else number(v)) for k,v in r.items()} for r in csv.DictReader(f)]

def ci(diffs,tag):
    rr=random.Random('bootstrap-2027010218:'+tag)
    n=len(diffs)
    bs=sorted(mean(rr.choices(diffs,k=n)) for _ in range(2000))
    return mean(diffs),bs[49],bs[1949]

S=[]; H=[]; states=[]
for n in SIZES:
    for mode in MODES:
        S+=table(f'search_{n}_{mode}.csv')
        H+=table(f'hold_{n}_{mode}.csv')
        states+=json.loads((P/f'states_{n}_{mode}.json').read_text())
assert len(S)==1296 and len(H)==16848 and len(states)==1296
key=lambda r:(r['n'],r['mode'],r['origin'],r['method'],r['seed'])
smap={key(r):r for r in S}
stmap={key(r):r['orientations'] for r in states}
hp=defaultdict(list)
for r in H:
    if r['m']==3*r['n']//8 and r['kind']!='burst_all':hp[key(r)].append(r)
assert len(smap)==len(hp)==len(stmap)==1296 and all(len(v)==4 for v in hp.values())
def hold(k):
    rr=hp[k]
    return dict(D=mean(x['defsum']/x['trials'] for x in rr),Q=mean(x['qsum']/x['trials'] for x in rr),
                success=mean(x['success']/x['trials'] for x in rr),gap=mean(x['high']/x['trials'] for x in rr),
                false_rate=mean(x['q0_dpos']/x['trials'] for x in rr),worst=max(x['worst'] for x in rr))
hm={k:hold(k) for k in hp}
summ=[]; contrasts=[]
for n in SIZES:
    for mode in MODES:
        for origin in ('periodic','fresh'):
            group={}
            for meth in METHODS:
                keys=[(n,mode,origin,meth,seed) for seed in range(500,512)]
                rs=[smap[k] for k in keys]; hs=[hm[k] for k in keys]
                group[meth]=dict(n=n,mode=mode,origin=origin,method=meth,
                    **{i:mean(r[i] for r in rs) for i in ('completed','ranks','qs','encodes','accepted','pre_reject','partial_reject','train_D','train_Q')},
                    cpu_ms=mean(r['cpu_ns']/1e6 for r in rs),max_cpu_ms=max(r['cpu_ns']/1e6 for r in rs),
                    **{i:mean(r[i] for r in hs) for i in hs[0]})
                summ.append(group[meth])
            for a,b in [('rank','early'),('rank','cert'),('early','cert'),('short','switch'),('random-best','rank')]:
                x=[hm[n,mode,origin,a,s]['D']-hm[n,mode,origin,b,s]['D'] for s in range(500,512)]
                mid,lo,hi=ci(x,f'{n}:{mode}:{origin}:{a}:{b}')
                contrasts.append(dict(n=n,mode=mode,origin=origin,control=a,treatment=b,improvement_D=mid,lo95=lo,hi95=hi,positive=sum(d>0 for d in x),pairs=len(x)))
write_csv('summary.csv',summ,P);write_csv('comparisons.csv',contrasts,P)
hs=defaultdict(list)
for r in H:hs[key(r)[:-1]+(r['m'],r['kind'])].append(r)
rows=[]
for (n,mode,origin,meth,m,kind),rr in sorted(hs.items()):
    trials=sum(r['trials'] for r in rr)
    rows.append(dict(n=n,mode=mode,origin=origin,method=meth,m=m,kind=kind,trials=trials,
        success=sum(r['success'] for r in rr)/trials,D=sum(r['defsum'] for r in rr)/trials,
        Q=sum(r['qsum'] for r in rr)/trials,Q0_Dpos=sum(r['q0_dpos'] for r in rr)/trials,worst=max(r['worst'] for r in rr)))
write_csv('hold_summary.csv',rows,P)
exact=0
for n in SIZES:
    for origin in ('periodic','fresh'):
        for seed in range(500,512):
            a=(n,'count',origin,'rank',seed)
            assert all(smap[a]['trace']==smap[n,'count',origin,b,seed]['trace'] and stmap[a]==stmap[n,'count',origin,b,seed] for b in ('early','cert'))
            exact+=1
sm={(r['n'],r['mode'],r['origin'],r['method']):r for r in summ}
co={(r['n'],r['mode'],r['origin'],r['control'],r['treatment']):r for r in contrasts}
save=1-sm[96,'count','periodic','cert']['ranks']/sm[96,'count','periodic','rank']['ranks']
hyp=[dict(hypothesis='H1',effect=save,lower95='',upper95='',supported=exact==72 and save>=.25,detail=f'{exact}/72 exact trajectories; rank reduction')]
for name,kk,threshold in [('H2',(96,'cpu','periodic','rank','cert'),.3),('H3',(96,'rankcap','periodic','early','cert'),.3),('H4',(48,'count','fresh','short','switch'),.15)]:
    r=co[kk];hyp.append(dict(hypothesis=name,effect=r['improvement_D'],lower95=r['lo95'],upper95=r['hi95'],supported=r['improvement_D']>=threshold and r['lo95']>0,detail='held-out mean D improvement in bits'))
mi=table('micro.csv');mr=[]
for n in SIZES:
    med={m:median(r['ns_per_call'] for r in mi if r['n']==n and r['method']==m) for m in ('Q','rank','encode_cols')}
    mr.append(dict(n=n,**med,Q_over_rank=med['Q']/med['rank']))
write_csv('micro_summary.csv',mr,P)
hyp.append(dict(hypothesis='H5',effect=mr[1]['Q_over_rank'],lower95='',upper95='',supported=mr[1]['Q_over_rank']<=1/3,detail='Q/rank median micro cost'))
write_csv('hypotheses.csv',hyp,P)
small=table('small.csv');ss=[]
for n in (12,16):
    for origin in ('periodic','fresh'):
        for meth in METHODS:
            rr=[r for r in small if (r['n'],r['origin'],r['method'])==(n,origin,meth)]
            ss.append(dict(n=n,origin=origin,method=meth,circuits=len(rr),mean_d=mean(r['d'] for r in rr),mean_d2=mean(r['d2'] for r in rr),d2_gt_d=sum(r['d2']>r['d'] for r in rr),Q0_witness=sum(r['witness_Q']==0 for r in rr),
                           success=sum(r['success'] for r in rr)/sum(r['trials'] for r in rr),D=sum(r['defsum'] for r in rr)/sum(r['trials'] for r in rr),Q0_Dpos=sum(r['q0_dpos'] for r in rr)/sum(r['trials'] for r in rr)))
write_csv('small_summary.csv',ss,P)
assert all(r['ranks']<=1536 for r in S if r['mode']=='rankcap')
assert all(r['success']==0 for r in H if r['n']==192 and r['m']==72 and r['kind'] in ('burst','burst_all'))
print('searches',len(S),'completed candidates',sum(r['completed'] for r in S),'ranks',sum(r['ranks'] for r in S),'Q',sum(r['qs'] for r in S))
print('heldout excluding burst_all',sum(r['trials'] for r in H if r['kind']!='burst_all'),'burst_all incl train',sum(r['trials'] for r in H if r['kind']=='burst_all'))
print('small',len(small),'masks',sum(r['trials'] for r in small),'d2>d',sum(r['d2']>r['d'] for r in small),'Q0 witness',sum(r['witness_Q']==0 for r in small))
print('H1..H5',hyp)
for n,mode,origin in [(96,'count','periodic'),(96,'rankcap','periodic'),(96,'cpu','periodic'),(48,'count','fresh'),(192,'cpu','periodic')]:
    print(n,mode,origin)
    for meth in METHODS:
        r=sm[n,mode,origin,meth]
        print(meth, ' '.join(f'{k}={r[k]:.3f}' for k in ('completed','ranks','qs','cpu_ms','D','success','gap','false_rate')))
print('micro',mr)
print('switch reasons (all)',{reason:sum(r['switch_reason']==reason for r in S if r['method']=='switch') for reason in ('residual','stall','64cap','')})
print('cpu max overshoot ms',max(r['cpu_ns']/1e6-120 for r in S if r['mode']=='cpu'))
print('all main rank equality validated')
