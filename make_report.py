"""Turn results/results.json into tables and a comparison with the paper's accuracy table."""
import json, sys
from collections import Counter
from paper_reference import PAPER_ACC, PAPER_BEST
from moqpso_ann.evaluation import ACTIVATIONS

path = sys.argv[1] if len(sys.argv) > 1 else "results/results.json"
res = json.load(open(path))
cfg = res.pop("_config")
print("config:", cfg, "\n")
lines = ["dataset,optimizer,classifier,acc,prec,rec,f1,paper_acc,diff_vs_paper"]
for key, r in res.items():
    ds, opt, kind = key.split("|")
    paper = PAPER_ACC[ds][opt][kind]
    acc = 100 * r["mean"][0]
    lines.append(f"{ds},{opt},{kind},{acc:.1f},{100*r['mean'][1]:.1f},{100*r['mean'][2]:.1f},{100*r['mean'][3]:.1f},{paper},{acc-paper:+.1f}")
open("results/summary.csv", "w").write("\n".join(lines) + "\n")
print("\n".join(lines), "\n")
print("MOQPSO+ANN chosen architectures (most common over outer folds) vs paper:")
for key, r in res.items():
    ds, opt, kind = key.split("|")
    if opt == "MOQPSO" and kind == "ann":
        hs = [f["h"] for f in r["folds"]]
        a = Counter(ACTIVATIONS[f["a"]] for f in r["folds"]).most_common(1)[0][0]
        print(f"  {ds:11s} H={hs} act={a}   paper: {PAPER_BEST[ds]}")
