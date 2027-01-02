"""Repeat deterministic searches and compare published results (no CPU timings)."""
import csv,json,tempfile
from pathlib import Path
from experiment import run_size,SIZES
P=Path(__file__).resolve().parent
def rows(path):
    with path.open() as f:
        a=list(csv.DictReader(f))
    return [{k:v for k,v in r.items() if k!='cpu_ns'} for r in a if int(r['seed']) in (500,501)]
with tempfile.TemporaryDirectory() as d:
    q=Path(d)
    for mode in ('count','rankcap'):
        for n in SIZES:
            run_size(n,mode,q,range(500,502))
            for p in (f'search_{n}_{mode}.csv',f'hold_{n}_{mode}.csv'):
                assert rows(q/p)==rows(P/p)
            p=f'states_{n}_{mode}.json'
            assert json.loads((q/p).read_text())==[r for r in json.loads((P/p).read_text()) if r['seed'] in (500,501)]
            print(n,mode,'replayed 24 searches, identical traces, states and heldout',flush=True)
print('144 deterministic paired searches reproduced; CPU timings excluded')
