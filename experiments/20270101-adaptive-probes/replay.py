"""Replay a fixed cross-section of saved results and audit raw counts/metrics."""
import csv
import numpy as np
import experiment as e
def read(pattern):
    return sum([list(csv.DictReader(p.open())) for p in sorted(e.ROOT.glob(pattern))],[])
def main():
    tr=read('training-*-*.csv');rr=read('results-*-*.csv')
    ti={(int(x['seed']),x['world'],int(x['budget']),x['design']):x for x in tr}
    ri={(int(x['seed']),x['world'],int(x['budget']),x['design'],x['policy']):x for x in rr}
    n=0;worst=0.
    for fi in range(4):
        seed,theta,worlds=e.cohort(fi,0);B=1920
        rng=np.random.default_rng(seed+70000000+B);base=(rng.integers(e.N,size=e.HOLD),rng.random(e.HOLD),rng.random(e.HOLD))
        for wi in (0,1,3):
            world=e.WORLDS[wi];b=worlds[wi];true=e.curve(b);z=e.roots(b)
            for design in e.DESIGNS:
                pc,pn,mc,mn=e.training(seed,b,B,design);r=ti[(seed,world,B,design)]
                for k,a in [('pilot_n',pn),('pilot_counts',pc),('main_n',mn),('main_counts',mc)]:
                    assert r[k]==e.flat(a)
                md=2 if design=='three' else 3;d=e.degree_select(mc,mn,md)
                assert d==int(r['degree'])
                est=e.safe_shape(e.raw_fit(pc+mc,pn+mn,d)[0]);full=e.safe_shape(e.raw_fit(pc+mc,pn+mn,md)[0])
                sf=e.curve(est);ff=e.curve(full);L,H,_=e.interval(*e.cp(mc,mn))
                P=e.solve(sf,sf,sf);R=e.solve(L,H,sf);T=(P+R)/2
                D=(e.Q-e.roots(est)[:,None])**2;limit=np.sum(T*D)
                F=e.solve(L,H,sf,D,limit+1e-10);FULL=e.solve(ff,ff,ff)
                for name,x in [('P',P),('full',FULL),('R',R),('T',T),('F',F)]:
                    row=ri[(seed,world,B,design,name)];he,hb=e.holdout(x,true,base)
                    actual=dict(e=e.err(x,true),u=e.upper(x,L,H),rz=e.resolve(x,z),rtheta=e.resolve(x,theta),dist=np.sum(x*D),brier=np.sum(x*e.brier_coef(true)),hold_e=he,hold_brier=hb)
                    worst=max(worst,max(abs(float(row[k])-v) for k,v in actual.items()))
                    assert all(abs(float(row[k])-v)<1e-9 for k,v in actual.items())
                    n+=1
    print(f'PASS: 72 training cells (all recorded observation counts), {n} policies, 8 metrics; max rounding discrepancy={worst:.4g}')
if __name__=='__main__':main()
