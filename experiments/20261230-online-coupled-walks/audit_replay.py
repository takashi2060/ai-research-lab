"""Cross-check exploratory independent replays of terminal means vs primary runs."""
import csv
import numpy as np
from experiment import ROOT
def key(row): return (row["seed"],row["target"],row["budget"],row.get("mode",row.get("method")))
primary={key(r):r for r in csv.DictReader((ROOT/"results.csv").open())}
diff=[]
for row in csv.DictReader((ROOT/"exploratory.csv").open()):
    a=float(row["sample_direct_ratio"]);b=float(primary[key(row)]["direct_ratio"])
    if np.isfinite(a): diff.append(abs(a-b))
    else: assert np.isnan(a) and np.isnan(b)
assert len(diff)==108 and max(diff)<1e-12
print(f"Independent audit trajectory replays: {len(diff)} matched rows, maximum direct ratio discrepancy {max(diff)}")
