"""Independent post-hoc lazy Q-prefix refinement; main protocol unchanged."""
import experiment as e
from experiment import *
from statistics import mean
from collections import defaultdict

def lazy_screen(n,cols,keeps,cost,inc_d,inc_key,weight,use_q):
    if not use_q:return e.original_screen(n,cols,keeps,cost,inc_d,inc_key,weight,use_q)
    order=sorted(range(len(keeps)),key=lambda j:(-inc_d[j],j))
    sig=[None]*len(keeps);lb=[0]*len(keeps)
    bound=0;upper=len(keeps)
    if (-bound,upper,weight)<=inc_key:
        cost.pre_reject+=1;return None
    for j in order:
        sig[j]=obs(cols,keeps[j])
        lb[j]=cost.q(sig[j]);bound+=lb[j];upper-=lb[j]>0
        if (-bound,upper,weight)<=inc_key:
            cost.pre_reject+=1;return None
    ds=[None]*len(keeps)
    for pos,j in enumerate(order):
        d=cost.d(sig[j],n);assert d>=lb[j]
        bound+=d-lb[j];upper+=(d==0)-(lb[j]==0);ds[j]=d
        if (-bound,upper,weight)<=inc_key:
            if pos+1<len(order):cost.partial_reject+=1
            else:cost.full_candidates+=1
            return None
    cost.full_candidates+=1
    return ds

def main():
    e.original_screen=e.screen;rows=[]
    n=96;methods=('rank','early','cert','cert-lazy')
    for mode in ('count','cpu'):
        for seed in range(800,812):
            tr=train_masks(n,seed); pp=proposal_list(n,R,seed,1024)
            for origin in ('periodic','fresh'):
                base=layers(n,R,seed,origin,'supp-init')
                order=list(methods);rng('supp-order',seed,mode,origin).shuffle(order)
                sel={}
                for meth in order:
                    e.screen=lazy_screen if meth=='cert-lazy' else e.original_screen
                    sel[meth]=search(n,base,tr,pp,'cert' if meth=='cert-lazy' else meth,mode)
                if mode=='count':
                    for meth in methods[1:]:
                        assert (sel[meth][0],sel[meth][1]['trace'])==(sel['rank'][0],sel['rank'][1]['trace'])
                    assert sel['cert'][1]['ranks']==sel['cert-lazy'][1]['ranks']
                masks=test_sets(n,seed,tr)
                hold=[v for (m,kind),v in masks.items() if m==36 and kind!='burst_all']
                for meth in methods:
                    st,res=sel[meth];c=get_cols(n,st);g=encode(n,st)
                    zs=[exact_metrics(n,c,h) for h in hold]
                    for h,z in zip(hold,zs):assert evaluate(g,n//2,survivors(n,h))==(z['success'],z['defsum'],z['worst'])
                    rows.append(dict(mode=mode,seed=seed,origin=origin,method=meth,**res,
                                     D=mean(z['defsum']/z['trials'] for z in zs),
                                     success=mean(z['success']/z['trials'] for z in zs),
                                     masks=sum(z['trials'] for z in zs),
                                     state=';'.join(hex(x) for x in st)))
        print(mode,'done',flush=True)
    e.screen=e.original_screen
    write_csv('supplement.csv',rows,OUT)
    by={(r['mode'],r['seed'],r['origin'],r['method']):r for r in rows}
    sums=[]
    for mode in ('count','cpu'):
        for origin in ('periodic','fresh'):
            for meth in methods:
                rr=[by[mode,s,origin,meth] for s in range(800,812)]
                sums.append(dict(mode=mode,origin=origin,method=meth,**{k:mean(r[k] for r in rr) for k in ('completed','ranks','qs','cpu_ns','D','success')}))
    write_csv('supplement_summary.csv',sums,OUT)
    su={(r['mode'],r['origin'],r['method']):r for r in sums}
    save=1-su['count','periodic','cert-lazy']['qs']/su['count','periodic','cert']['qs']
    gain=su['cpu','periodic','cert-lazy']['completed']/su['cpu','periodic','cert']['completed']-1
    diffs=[by['cpu',s,'periodic','cert']['D']-by['cpu',s,'periodic','cert-lazy']['D'] for s in range(800,812)]
    rr=random.Random('supp-bootstrap')
    bs=sorted(mean(rr.choices(diffs,k=12)) for _ in range(2000))
    print('S1 exact 24/24 Q save',save,'supported',save>=.1)
    print('S2 candidate gain',gain,'D improvement',mean(diffs),'CI',bs[49],bs[1949],'supported',gain>=.05 and bs[49]>0)
    print('searches',len(rows),'candidates',sum(r['completed'] for r in rows),'ranks',sum(r['ranks'] for r in rows),'Q',sum(r['qs'] for r in rows),'holdout',sum(r['masks'] for r in rows))
    for r in sums:print(r)
if __name__=='__main__':main()
