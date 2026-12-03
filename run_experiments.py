"""Run the nested-CV experiment: optimizer (GWO/ACO/MOPSO/MOQPSO) x classifier (ANN/SVM) x dataset.

Protocol (as in the paper): outer K-fold CV for testing; inside each outer training set the optimizer
searches (hidden size, activation) using inner K-fold CV scores; the chosen architecture is retrained
on the outer training set and scored on the untouched outer test fold.

Examples:
  python run_experiments.py --preset quick                      # minutes, for checking the pipeline
  python run_experiments.py --preset paper --n-jobs 8           # full protocol (very slow, see README)
  python run_experiments.py --datasets zoo breast --optimizers MOQPSO --classifiers ann
"""
import argparse, json, os, time
import numpy as np
from joblib import Parallel, delayed
from moqpso_ann.data import DATASETS, load_dataset
from moqpso_ann.evaluation import cv_metrics, fit_test, splitter
from moqpso_ann.optimizers import OPTIMIZERS

PRESETS = {  # outer folds, inner folds, population, iterations, MLP max_iter
    "quick":  dict(outer=3,  inner=3,  pop=6,  iters=5,   max_iter=100),
    "medium": dict(outer=5,  inner=3,  pop=15, iters=20,  max_iter=200),
    "paper":  dict(outer=10, inner=10, pop=75, iters=100, max_iter=200),
}


def one_outer_fold(X, y, tr, te, kind, opt, cfg, seed):
    Xtr, ytr = X[tr], y[tr]
    fitness = lambda h, a: cv_metrics(Xtr, ytr, kind, h, a, cfg["inner"], seed, cfg["max_iter"])
    rng = np.random.default_rng(seed)
    h, a = OPTIMIZERS[opt](fitness, cfg["pop"], cfg["iters"], rng)
    m = fit_test(Xtr, ytr, X[te], y[te], kind, h, a, seed, cfg["max_iter"])
    return dict(h=h, a=a, metrics=m.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="quick")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--optimizers", nargs="+", default=list(OPTIMIZERS), choices=list(OPTIMIZERS))
    ap.add_argument("--classifiers", nargs="+", default=["ann", "svm"], choices=["ann", "svm"])
    ap.add_argument("--outer", type=int); ap.add_argument("--inner", type=int)
    ap.add_argument("--pop", type=int); ap.add_argument("--iters", type=int)
    ap.add_argument("--max-iter", type=int, dest="max_iter", help="MLP training epochs per candidate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1, help="parallel outer folds")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    for k in ("outer", "inner", "pop", "iters", "max_iter"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res["_config"] = dict(cfg, seed=args.seed, preset=args.preset)

    for ds in args.datasets:
        X, y = load_dataset(ds)
        folds = list(splitter(y, cfg["outer"], args.seed).split(X, y))
        for kind in args.classifiers:
            for opt in args.optimizers:
                key = f"{ds}|{opt}|{kind}"
                if key in res:
                    continue
                t0 = time.time()
                out = Parallel(n_jobs=args.n_jobs)(
                    delayed(one_outer_fold)(X, y, tr, te, kind, opt, cfg, args.seed + i)
                    for i, (tr, te) in enumerate(folds))
                M = np.array([o["metrics"] for o in out])
                res[key] = dict(mean=M.mean(axis=0).tolist(), std=M.std(axis=0).tolist(),
                                folds=out, seconds=round(time.time() - t0, 1))
                json.dump(res, open(args.out, "w"), indent=1)
                print(f"{key:28s} acc={100*M[:,0].mean():5.1f} f1={100*M[:,3].mean():5.1f} ({res[key]['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
