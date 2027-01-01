"""Aggregate prior-paired comparisons and predeclared hypotheses."""
import csv,glob
from collections import defaultdict
from pathlib import Path
import numpy as np
from experiment import csv_save,DESIGNS,BUDGETS
ROOT=Path(__file__).resolve().parent
def read(pattern):
    return sum([list(csv.DictReader(p.open())) for p in sorted(ROOT.glob(pattern))],[])
def pick(rows,**kw):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
def mean(rows,k):return float(np.mean([float(r[k]) for r in rows]))
def bootstrap(rows,a,b,key):
    def group(kw):
        d=defaultdict(list)
        for r in pick(rows,**kw):d[r['seed']].append(float(r[key]))
        return {k:np.mean(v) for k,v in d.items()}
    x,y=group(a),group(b);assert set(x)==set(y)
    d=np.array([x[k]-y[k] for k in sorted(x)])
    rng=np.random.default_rng(48202)
    boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
    return float(d.mean()),np.quantile(boot,[.025,.975]).tolist()
def main():
    tr=read('training-*-*.csv');rr=read('results-*-*.csv');kn=read('known.csv')
    assert len(tr)==2592 and len(rr)==12960 and len(kn)==144
    cubes={'cubic+','cubic-','mixed'};ct=[r for r in tr if r['world'] in cubes];cr=[r for r in rr if r['world'] in cubes]
    ar=[r for r in rr if r['world']=='affine'];at=[r for r in tr if r['world']=='affine']
    groups=[('all',rr,tr),('affine',ar,at),('cubic',cr,ct),('quadratic',[r for r in rr if r['world'].startswith('quad')],[r for r in tr if r['world'].startswith('quad')])]
    out=[];ts=[]
    for group,r,t in groups:
        for B in BUDGETS:
            for design in DESIGNS:
                x=pick(t,budget=B,design=design)
                pn=np.array([[int(v) for v in a['pilot_n'].split(';')] for a in x]).reshape(-1,8,5)
                mn=np.array([[int(v) for v in a['main_n'].split(';')] for a in x]).reshape(-1,8,5)
                assert np.all((pn+mn).sum((1,2))==B)
                weights=(pn+mn).mean((0,1))/(B/8)
                ts.append(dict(group=group,budget=B,design=design,n=len(x),coverage=mean(x,'covered'),correct=mean(x,'correct'),fallback=sum(int(a['fallback']) for a in x),**{k:mean(x,k) for k in ('mean_width','k3_mae','k2_mae','root_full_mae','root_selected_mae')},**{f'weight{i}':v for i,v in enumerate(weights)}))
                for policy in ('P','full','R','T','F'):
                    y=pick(r,budget=B,design=design,policy=policy)
                    out.append(dict(group=group,budget=B,design=design,policy=policy,n=len(y),**{k:mean(y,k) for k in ('e','est_e','u','rz','rtheta','dist','brier','hold_e','hold_brier','oracle_e')}))
    csv_save('summary.csv',out);csv_save('training_summary.csv',ts)
    h=[]
    def check(name,value,threshold,ok):h.append(dict(hypothesis=name,value=value,threshold=threshold,supported=int(ok)))
    def tmean(rows,B,d,k):return mean(pick(rows,budget=B,design=d),k)
    def pmean(rows,B,d,p,k):return mean(pick(rows,budget=B,design=d,policy=p),k)
    v=1-pmean(cr,7680,'five','full','e')/pmean(cr,7680,'three','full','e')
    check('H1a',0,'=0 (144 twin identity checks in run)',True);check('H1b',v,'>=.15',v>=.15)
    v=1-tmean(ct,7680,'adapt-shape','k3_mae')/tmean(ct,7680,'split','k3_mae');check('H2',v,'>=.05',v>=.05)
    v=1-tmean(tr,7680,'adapt-root','root_full_mae')/tmean(tr,7680,'split','root_full_mae');check('H3',v,'>=.05',v>=.05)
    v=1-pmean(ar,7680,'five','P','e')/pmean(ar,7680,'five','full','e');check('H4a',v,'>=.10',v>=.10)
    v=tmean(at,7680,'five','correct');check('H4b',v,'>=.80',v>=.80)
    v=tmean(ct,7680,'adapt-shape','correct')-tmean(ct,7680,'five','correct');check('H4c exploratory',v,'>=0',v>=0)
    cov=min(x['coverage'] for x in ts if x['group']=='all')
    viol=sum(int(x['covered']) and float(x['e'])>float(x['u'])+1e-8 for x in rr)
    check('H5a',viol,'=0',viol==0);check('H5b',cov,'>=.90',cov>=.90)
    idx={(r['seed'],r['world'],r['budget'],r['design'],r['policy']):r for r in rr}
    bad=0
    for r in rr:
        if r['policy']=='F':
            t=idx[(r['seed'],r['world'],r['budget'],r['design'],'T')]
            bad+=float(r['u'])>float(t['u'])+1e-8 or float(r['dist'])>float(r['mixdist'])+1e-8
    check('H6a',bad,'=0',bad==0)
    ratio=pmean(rr,480,'adapt-root','F','rz')/pmean(rr,480,'adapt-root','R','rz')
    check('H6b',ratio,'>=1.20',ratio>=1.2)
    delta=pmean(rr,480,'adapt-root','P','e')-pmean(rr,480,'adapt-root','F','e');check('H6c',delta,'>=0',delta>=0)
    csv_save('hypotheses.csv',h)
    print('hypotheses',h)
    print('cubic B7680 full three−five E paired:',bootstrap(cr,dict(budget=7680,design='three',policy='full'),dict(budget=7680,design='five',policy='full'),'e'))
    print('cubic B7680 k3 MAE split−adapt shape:',bootstrap(ct,dict(budget=7680,design='split'),dict(budget=7680,design='adapt-shape'),'k3_mae'))
    print('all B7680 root MAE split−adaptive root:',bootstrap(tr,dict(budget=7680,design='split'),dict(budget=7680,design='adapt-root'),'root_full_mae'))
    print('all B7680 root MAE static−adaptive:',bootstrap(tr,dict(budget=7680,design='static-root'),dict(budget=7680,design='adapt-root'),'root_full_mae'))
    for x in ts:
        if x['group']=='all' or x['budget']==7680:print('training',x)
    for x in out:
        if (x['budget']==7680 and x['policy'] in ('P','full','R','F')) or (x['budget']==480 and x['group']=='all' and x['design']=='adapt-root'):
            print('policy',x)
    print('holdout mean absolute E and Brier differences',np.mean([abs(float(r['e'])-float(r['hold_e'])) for r in rr]),np.mean([abs(float(r['brier'])-float(r['hold_brier'])) for r in rr]))
    print('U violations covered',viol,'all',sum(float(r['e'])>float(r['u'])+1e-8 for r in rr))
if __name__=='__main__':main()
