"""Optimizers over particle = [H, A]: H hidden size (continuous, rounded), A activation index (0..2).

fitness(h, a) -> np.array([accuracy, precision, recall, f1]) (all to be maximised).
Every optimizer returns the best (h, a) found.
  - MOQPSO : multi-objective quantum-behaved PSO (proposed)
  - MOPSO  : multi-objective PSO with classical velocity update
  - GWO    : grey wolf optimizer (single objective: accuracy)
  - ACO    : continuous ant colony optimisation, ACO_R (single objective: accuracy)
"""
import numpy as np
from .evaluation import H_MIN, H_MAX

LO = np.array([H_MIN, 0.0])
HI = np.array([H_MAX, 2.999])


def decode(x):
    x = np.clip(x, LO, HI)
    return int(round(x[0])), int(np.floor(x[1]))


class Evaluator:
    """Caches fitness by decoded (h, a) so repeated candidates are not re-trained."""
    def __init__(self, fitness, cache=None):
        self.fitness, self.cache = fitness, ({} if cache is None else cache)

    def __call__(self, x):
        key = decode(x)
        if key not in self.cache:
            self.cache[key] = np.asarray(self.fitness(*key), dtype=float)
        return self.cache[key]


def dominates(a, b):
    return np.all(a >= b) and np.any(a > b)


def nondominated(F):
    return [i for i in range(len(F)) if not any(dominates(F[j], F[i]) for j in range(len(F)) if j != i)]


def crowding(F):
    n, m = F.shape
    d = np.zeros(n)
    for k in range(m):
        o = np.argsort(F[:, k])
        d[o[0]] = d[o[-1]] = np.inf
        rng_ = F[o[-1], k] - F[o[0], k]
        if rng_ > 0:
            for i in range(1, n - 1):
                d[o[i]] += (F[o[i + 1], k] - F[o[i - 1], k]) / rng_
    return d


def _update_archive(arch_x, arch_f, xs, fs, cap):
    X = list(arch_x) + [x.copy() for x in xs]
    F = list(arch_f) + [f.copy() for f in fs]
    keep = nondominated(np.array(F))
    X, F = [X[i] for i in keep], [F[i] for i in keep]
    # drop duplicates
    seen, X2, F2 = set(), [], []
    for x, f in zip(X, F):
        k = decode(x)
        if k not in seen:
            seen.add(k); X2.append(x); F2.append(f)
    if len(X2) > cap:
        c = crowding(np.array(F2))
        idx = np.argsort(-c)[:cap]
        X2, F2 = [X2[i] for i in idx], [F2[i] for i in idx]
    return X2, F2


def _pick_leader(arch_x, arch_f, rng):
    """Binary tournament on crowding distance (favours sparse regions of the Pareto front)."""
    if len(arch_x) == 1:
        return arch_x[0]
    c = crowding(np.array(arch_f))
    i, j = rng.integers(len(arch_x), size=2)
    return arch_x[i] if c[i] >= c[j] else arch_x[j]


def _best_of_archive(arch_x, arch_f):
    # final architecture: highest accuracy on the Pareto set, ties broken by F1
    order = sorted(range(len(arch_x)), key=lambda i: (arch_f[i][0], arch_f[i][3]), reverse=True)
    return decode(arch_x[order[0]])


def mo_pso(fitness, pop, iters, rng, quantum=True, c1=1.5, c2=2.5, w=0.7,
           beta_start=1.0, beta_end=0.5, archive_cap=20):
    ev = fitness if isinstance(fitness, Evaluator) else Evaluator(fitness)
    x = rng.uniform(LO, HI, size=(pop, 2))
    v = np.zeros_like(x)
    f = np.array([ev(p) for p in x])
    pb, pf = x.copy(), f.copy()
    ax, af = _update_archive([], [], x, f, archive_cap)
    for t in range(iters):
        beta = beta_start - (beta_start - beta_end) * t / max(1, iters - 1)
        for i in range(pop):
            g = _pick_leader(ax, af, rng)
            r1, r2 = rng.random(2)
            v[i] = w * v[i] + c1 * r1 * (pb[i] - x[i]) + c2 * r2 * (g - x[i])
            if quantum:
                # quantum-behaved move around the personal best, scaled by |gbest - pbest| and ln(1/u)
                u = max(rng.random(), 1e-12)
                sign = 1.0 if rng.random() < 0.5 else -1.0
                y = pb[i] + sign * beta * np.abs(g - pb[i]) * np.log(1.0 / u)
                x[i] = y + v[i]
            else:
                x[i] = x[i] + v[i]
            x[i] = np.clip(x[i], LO, HI)
            f[i] = ev(x[i])
            # personal best: replace if the new point dominates, or (when mutually non-dominated) with prob 0.5
            if dominates(f[i], pf[i]) or (not dominates(pf[i], f[i]) and rng.random() < 0.5):
                pb[i], pf[i] = x[i].copy(), f[i].copy()
        ax, af = _update_archive(ax, af, x, f, archive_cap)
    return _best_of_archive(ax, af)


def gwo(fitness, pop, iters, rng, a_start=2.0):
    ev = fitness if isinstance(fitness, Evaluator) else Evaluator(fitness)
    x = rng.uniform(LO, HI, size=(pop, 2))
    s = np.array([ev(p)[0] for p in x])
    for t in range(iters):
        order = np.argsort(-s)
        al, be, de = x[order[0]].copy(), x[order[1 % pop]].copy(), x[order[2 % pop]].copy()
        a = a_start * (1 - t / max(1, iters))
        for i in range(pop):
            new = np.zeros(2)
            for leader in (al, be, de):
                A = a * (2 * rng.random(2) - 1)
                C = 2 * rng.random(2)
                new += leader - A * np.abs(C * leader - x[i])
            x[i] = np.clip(new / 3.0, LO, HI)
            s[i] = ev(x[i])[0]
    best = max(ev.cache.items(), key=lambda kv: kv[1][0])[0]
    return best


def aco(fitness, pop, iters, rng, q=0.5, xi=0.85):
    ev = fitness if isinstance(fitness, Evaluator) else Evaluator(fitness)
    k = max(pop, 3)
    arch = rng.uniform(LO, HI, size=(k, 2))
    sc = np.array([ev(p)[0] for p in arch])
    for _ in range(iters):
        order = np.argsort(-sc)
        arch, sc = arch[order], sc[order]
        ranks = np.arange(k)
        w = np.exp(-ranks ** 2 / (2 * (q * k) ** 2))
        w /= w.sum()
        new, new_s = [], []
        for _ant in range(pop):
            l = rng.choice(k, p=w)
            sigma = xi * np.abs(arch - arch[l]).sum(axis=0) / (k - 1) + 1e-9
            p = np.clip(rng.normal(arch[l], sigma), LO, HI)
            new.append(p); new_s.append(ev(p)[0])
        arch = np.vstack([arch, new]); sc = np.concatenate([sc, new_s])
        keep = np.argsort(-sc)[:k]
        arch, sc = arch[keep], sc[keep]
    best = max(ev.cache.items(), key=lambda kv: kv[1][0])[0]
    return best


OPTIMIZERS = {
    "MOQPSO": lambda fit, pop, it, rng: mo_pso(fit, pop, it, rng, quantum=True),
    "MOPSO": lambda fit, pop, it, rng: mo_pso(fit, pop, it, rng, quantum=False),
    "GWO": gwo,
    "ACO": aco,
}


# Hyper-parameter settings tried per optimizer in the tuned protocol (3 each = equal tuning effort).
GRIDS = {
    "MOQPSO": [dict(beta_start=1.0, beta_end=0.5), dict(beta_start=0.8, beta_end=0.4), dict(beta_start=1.2, beta_end=0.6)],
    "MOPSO": [dict(w=0.7), dict(w=0.5), dict(w=0.9)],
    "GWO": [dict(a_start=2.0), dict(a_start=1.5), dict(a_start=1.0)],
    "ACO": [dict(q=0.5, xi=0.85), dict(q=0.1, xi=0.85), dict(q=0.5, xi=0.5)],
}
FUNCS = {
    "MOQPSO": lambda ev, pop, it, rng, **kw: mo_pso(ev, pop, it, rng, quantum=True, **kw),
    "MOPSO": lambda ev, pop, it, rng, **kw: mo_pso(ev, pop, it, rng, quantum=False, **kw),
    "GWO": gwo,
    "ACO": aco,
}
