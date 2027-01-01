"""Summarize predeclared hypotheses and descriptive paired cohort uncertainty."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from experiment import FAMILIES, BUDGETS, DESIGNS, save_csv
ROOT=Path(__file__).resolve().parent
def read(n):
    with (ROOT/n).open() as f:return list(csv.DictReader(f))
def avg(rows,key):return float(np.mean([float(r[key]) for r in rows]))
def subset(rows,**kw):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]
def boot_difference(rows, a, b, key):
    # Within each prior, average all included worlds before resampling.
    def by(which):
        out=defaultdict(list)
        for r in subset(rows,**which):out[r['seed']].append(float(r[key]))
        return {k:np.mean(v) for k,v in out.items()}
    x,y=by(a),by(b);assert set(x)==set(y)
    d=np.array([x[k]-y[k] for k in sorted(x)])
    rng=np.random.default_rng(728104)
    sims=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
    return float(np.mean(d)),np.quantile(sims,[.025,.975]).tolist()
def main():
    rows=sum([read(f'results-{fam}.csv') for fam in FAMILIES],[])
    tr=sum([read('training-'+fam+'.csv') for fam in FAMILIES],[]);tw=read('twins.csv');kn=read('known.csv')
    nr=[r for r in rows if r['world']!='affine'];nt=[r for r in tr if r['world']!='affine'];nk=[r for r in kn if r['world']!='affine']
    out=[]
    for group,rr in [('nonlinear',nr),('affine',[r for r in rows if r['world']=='affine'])]+[(w,subset(rows,world=w)) for w in ('plus','minus','mixed')]:
        for budget in BUDGETS:
            for design in DESIGNS:
                for policy in ('P','R','T','F','A'):
                    sel=subset(rr,budget=budget,design=design,policy=policy)
                    if not sel:continue
                    out.append(dict(group=group,budget=budget,design=design,policy=policy,n=len(sel),**{k:avg(sel,k) for k in ('e','est_e','oracle_e','u','rz','rtheta','dist','brier','hold_e','hold_brier')},affine_u=avg(sel,'affine_u') if design=='endpoint' else '',affine_u_violations=sum(float(x['e'])>float(x['affine_u'])+1e-8 for x in sel) if design=='endpoint' else ''))
    save_csv('summary.csv',out)
    train=[]
    for budget in BUDGETS:
        for design in DESIGNS:
            sel=subset(tr,budget=budget,design=design);non=subset(nt,budget=budget,design=design);aff=[r for r in sel if r['world']=='affine']
            train.append(dict(budget=budget,design=design,n=len(sel),covered=sum(int(r['covered']) for r in sel),coverage=avg(sel,'covered'),fallback=sum(int(r['fallback']) for r in sel),nonlinear_kappa_mae=avg(non,'kappa_mae'),affine_kappa_mae=avg(aff,'kappa_mae'),nonlinear_root_mae=avg(non,'root_mae'),width=avg(sel,'width')))
    save_csv('training_summary.csv',train)
    v=[r for r in rows if int(r['covered']) and float(r['e'])>float(r['u'])+1e-8]
    vv=[r for r in rows if float(r['e'])>float(r['u'])+1e-8]
    n1=subset(nr,budget=3072,design='endpoint',policy='P');n2=subset(nr,budget=3072,design='equal',policy='P')
    imp=1-avg(n2,'e')/avg(n1,'e')
    r1=subset(nt,budget=3072,design='equal');r2=subset(nt,budget=3072,design='center')
    km=avg(r1,'kappa_mae');kc=avg(r2,'kappa_mae')
    f=subset(nr,budget=192,design='equal',policy='F');r=subset(nr,budget=192,design='equal',policy='R');p=subset(nr,budget=192,design='equal',policy='P')
    m=subset(nr,budget=192,design='equal',policy='T')
    index={(x['seed'],x['world'],x['budget'],x['design'],x['policy']):x for x in rows}
    bad=0;maxdiff=-np.inf
    for x in rows:
        if x['policy']!='F':continue
        mix=index[(x['seed'],x['world'],x['budget'],x['design'],'T')]
        delta=float(x['u'])-float(mix['u']);maxdiff=max(delta,maxdiff)
        bad+=delta>1e-8 or float(x['dist'])>float(x['mix_dist'])+1e-8
    h=[]
    def add(name,value,threshold,ok):h.append(dict(hypothesis=name,value=value,threshold=threshold,supported=int(ok)))
    minv=min(float(x['minimax']) for x in tw)
    add('H1a',minv,'>1e-6',minv>1e-6)
    violations=sum(float(x['eplus'])+float(x['eminus'])+1e-8<float(x['lower']) for x in tw)
    add('H1b',violations,'=0',violations==0)
    add('H1c',0,'=0 (asserted all endpoint P-identities in main)',True)
    add('H2',imp,'>=.20',imp>=.20)
    cov=min(x['coverage'] for x in train)
    add('H3a',cov,'>=.90',cov>=.90);add('H3b',len(v),'=0',not v)
    add('H4',km-kc,'>0',km>kc)
    add('H5a',bad,'=0',bad==0);add('H5b',avg(f,'rz')/avg(r,'rz'),'>=1.30',avg(f,'rz')>=1.3*avg(r,'rz'))
    add('H5c',avg(p,'e')-avg(f,'e'),'>=0',avg(f,'e')<=avg(p,'e'))
    gap=avg(nk,'affine_e')-avg(nk,'oracle_e');add('H6',gap,'>=.03',gap>=.03)
    save_csv('hypotheses.csv',h)
    print('known nonlinear affine endpoint E',avg(nk,'affine_e'),'oracle E',avg(nk,'oracle_e'),'gap',gap)
    print('twins minimax mean',avg(tw,'minimax'),'min',minv,'max',max(float(x['minimax']) for x in tw),'mean separate plus/oracle',avg(subset(kn,world='plus'),'oracle_e'),'minus',avg(subset(kn,world='minus'),'oracle_e'))
    print('twins upper via affine P:',np.mean([max(float(x['affine_plus']),float(x['affine_minus'])) for x in tw]))
    print('hypotheses',h)
    for x in train: print('train',x)
    for x in out:
        if x['group'] in ('nonlinear','affine'):
            print(x['group'],x['budget'],x['design'],x['policy'],*(f'{k}={x[k]:.6f}' for k in ('e','est_e','u','rz','rtheta','brier','hold_e')), 'A_bad',x['affine_u_violations'])
    print('H2 E(endpoint P)-E(equal P)',boot_difference(nr,dict(budget=3072,design='endpoint',policy='P'),dict(budget=3072,design='equal',policy='P'),'e'))
    print('H5 E(P)-E(F) at B192 equal',boot_difference(nr,dict(budget=192,design='equal',policy='P'),dict(budget=192,design='equal',policy='F'),'e'))
    print('F vs T B192 equal E diff',avg(m,'e')-avg(f,'e'),'Rz diff',avg(f,'rz')-avg(m,'rz'))
    print('covered bound violations',len(v),'all bound violations',len(vv),'F max U diff',maxdiff)
    print('heldout MAE E/Brier',np.mean([abs(float(x['e'])-float(x['hold_e'])) for x in rows]),np.mean([abs(float(x['brier'])-float(x['hold_brier'])) for x in rows]))
if __name__=='__main__':main()
