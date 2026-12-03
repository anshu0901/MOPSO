"""Equal-budget, equal-tuning comparison of MOQPSO, MOPSO, GWO and ACO.

Fairness rules (identical for all four optimizers):
  * same nested CV folds, same inner-CV scoring, same population and iteration budget;
  * all optimizers share one score cache per (dataset, classifier, outer fold), i.e. they see the same
    scoring function and a candidate (H, activation) is scored once;
  * each optimizer gets 3 hyper-parameter settings (GRIDS in optimizers.py); the setting is chosen ONLY by the
    best inner-validation accuracy it reached (never by test data);
  * every optimizer is repeated with several random seeds; mean and std over seeds and outer folds are reported.

  python run_fair.py --datasets zoo breast german yeast arrhythmia --classifiers ann svm
"""
import argparse, json, os, time
import numpy as np
from moqpso_ann.data import DATASETS, load_dataset
from moqpso_ann.evaluation import cv_metrics, fit_test, splitter
from moqpso_ann.optimizers import Evaluator, FUNCS, GRIDS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--classifiers", nargs="+", default=["ann", "svm"], choices=["ann", "svm"])
    ap.add_argument("--outer", type=int, default=5); ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--pop", type=int, default=10); ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--max-iter", type=int, default=150, dest="max_iter")
    ap.add_argument("--reps", type=int, default=3, help="optimizer random seeds")
    ap.add_argument("--out", default="results/fair.json")
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in ("outer", "inner", "pop", "iters", "max_iter", "reps")}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res["_config"] = cfg
    part = json.load(open(a.out + ".partial")) if os.path.exists(a.out + ".partial") else {}
    for ds in a.datasets:
        X, y = load_dataset(ds)
        folds = list(splitter(y, a.outer, 0).split(X, y))
        for kind in a.classifiers:
            key0 = f"{ds}|{kind}"
            if key0 in res:
                continue
            t0 = time.time()
            acc = {o: [] for o in FUNCS}; f1 = {o: [] for o in FUNCS}; chosen = {o: [] for o in FUNCS}
            for i, (tr, te) in enumerate(folds):
                pk = f"{key0}|fold{i}"
                if pk in part:  # fold already done in an earlier (interrupted) run
                    for o in FUNCS:
                        acc[o] += part[pk][o]["acc"]; f1[o] += part[pk][o]["f1"]; chosen[o] += part[pk][o]["chosen"]
                    continue
                Xtr, ytr = X[tr], y[tr]
                fold_out = {o: dict(acc=[], f1=[], chosen=[]) for o in FUNCS}
                cache = {}  # shared by all optimizers for this fold
                fit = lambda h, aa: cv_metrics(Xtr, ytr, kind, h, aa, a.inner, 100 + i, a.max_iter)
                for opt, fn in FUNCS.items():
                    for rep in range(a.reps):
                        best = None
                        for gi, params in enumerate(GRIDS[opt]):
                            ev = Evaluator(fit, cache)
                            rng = np.random.default_rng(1000 * rep + 10 * i + gi)
                            h, aa = fn(ev, a.pop, a.iters, rng, **params)
                            sc = cache[(h, aa)]
                            if best is None or (sc[0], sc[3]) > (best[2][0], best[2][3]):
                                best = (h, aa, sc)
                        m = fit_test(Xtr, ytr, X[te], y[te], kind, best[0], best[1], 100 + i, a.max_iter)
                        acc[opt].append(m[0]); f1[opt].append(m[3]); chosen[opt].append([best[0], best[1]])
                        fold_out[opt]["acc"].append(m[0]); fold_out[opt]["f1"].append(m[3]); fold_out[opt]["chosen"].append([best[0], best[1]])
                part[pk] = fold_out
                json.dump(part, open(a.out + ".partial", "w"))
            res[key0] = {o: dict(acc_mean=float(np.mean(acc[o])), acc_std=float(np.std(acc[o])),
                                 f1_mean=float(np.mean(f1[o])), f1_std=float(np.std(f1[o])),
                                 chosen=chosen[o]) for o in FUNCS}
            res[key0]["_seconds"] = round(time.time() - t0, 1)
            res[key0]["_unique_candidates_last_fold"] = len(cache)
            json.dump(res, open(a.out, "w"), indent=1)
            print(key0, {o: round(100 * res[key0][o]["acc_mean"], 1) for o in FUNCS}, f"{res[key0]['_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
