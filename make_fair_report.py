"""Table from results/fair.json: accuracy (mean +/- std over outer folds x seeds) per optimizer, vs the paper."""
import json, sys
from paper_reference import PAPER_ACC
res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/fair.json"))
print("config:", res.pop("_config"), "\n")
rows = ["dataset,classifier,optimizer,acc_mean,acc_std,f1_mean,paper_acc,diff_vs_paper"]
for key, r in res.items():
    ds, kind = key.split("|")
    for opt in ("MOQPSO", "MOPSO", "GWO", "ACO"):
        o = r[opt]
        rows.append(f"{ds},{kind},{opt},{100*o['acc_mean']:.1f},{100*o['acc_std']:.1f},{100*o['f1_mean']:.1f},"
                    f"{PAPER_ACC[ds][opt][kind]},{100*o['acc_mean']-PAPER_ACC[ds][opt][kind]:+.1f}")
open("results/fair_summary.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
print("\nMOQPSO rank by accuracy among the 4 optimizers (1 = best):")
for key, r in res.items():
    order = sorted(("MOQPSO", "MOPSO", "GWO", "ACO"), key=lambda o: -r[o]["acc_mean"])
    print(f"  {key:16s}", " > ".join(f"{o} {100*r[o]['acc_mean']:.1f}" for o in order))
