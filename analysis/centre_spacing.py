#!/usr/bin/env python
"""
Spacing of the cluster centres under the two sampling mechanisms of
clustaudit.generators.hypercube (no clustering is run; about two minutes).

    python analysis/centre_spacing.py [--out analysis/tables_paper] [--results-root .]

Up to d = 15 the generator enumerates the 2^d vertices and draws each new centre with
probability proportional to (mean Hamming distance to the centres already placed) ** p_connect.
Beyond d = 15 it flips about m + p_connect (d - m) coordinates of an existing centre
(m = floor(h_min d)).  For K = 5 centres and h_min = 0.3, this script reports the mean and the
minimum pairwise Hamming distance divided by d, averaged over seeds, for the mechanism the
generator uses at each d and, at d = 16 and d = 20, for the enumeration rule applied at that d
(vectorized here; same rule as the d <= 15 branch).

-> tab_centre_spacing.tex, and centre_spacing.csv in benchmarks/classical/results/
"""
from __future__ import annotations
import argparse, itertools, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from clustaudit.generators.hypercube import sample_hypercube_centers   # noqa: E402

K, HMIN, DIMS, PCS = 5, 0.3, (10, 15, 16, 20, 30, 50), (0.3, 0.5, 0.8)
SEEDS_USED, SEEDS_ENUM = 200, {16: 60, 20: 25}
_V = {}


def enumeration_rule(d, p, rs):
    """The d <= 15 branch of sample_hypercube_centers, vectorized so that it also runs at d = 16 and 20."""
    if d not in _V: _V[d] = ((np.arange(2 ** d)[:, None] >> np.arange(d)) & 1).astype(np.int8)
    V = _V[d]; n = len(V); mh = int(HMIN * d)
    first = rs.randint(n); C = [first]; avail = np.ones(n, bool); avail[first] = False; Hs = []
    for _ in range(K - 1):
        Hs.append((V != V[C[-1]]).sum(1)); H = np.stack(Hs, 1)
        ok = avail & (H.min(1) >= mh)
        cand = np.where(ok)[0] if ok.any() else np.where(avail)[0]
        w = H[cand].mean(1).astype(float) ** p; w /= w.sum()
        c = rs.choice(cand, p=w); C.append(c); avail[c] = False
    return V[C] * 2 - 1


def spacing(C):
    d = C.shape[1]; h = [(a != b).sum() / d for a, b in itertools.combinations(C, 2)]
    return np.mean(h), np.min(h)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="analysis/tables_paper"); ap.add_argument("--results-root", default=".")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in PCS:
        for d in DIMS:
            if d <= 15:
                v = np.array([spacing(enumeration_rule(d, p, np.random.RandomState(s))) for s in range(SEEDS_USED)])
                rows.append(dict(p_connect=p, d=d, mechanism="enumeration", used=True, mean=v[:, 0].mean(), min=v[:, 1].mean(), seeds=SEEDS_USED))
            else:
                v = np.array([spacing(np.asarray(sample_hypercube_centers(d, K, p, HMIN, np.random.RandomState(s)))) for s in range(SEEDS_USED)])
                rows.append(dict(p_connect=p, d=d, mechanism="constructive", used=True, mean=v[:, 0].mean(), min=v[:, 1].mean(), seeds=SEEDS_USED))
                if d in SEEDS_ENUM:
                    e = np.array([spacing(enumeration_rule(d, p, np.random.RandomState(s))) for s in range(SEEDS_ENUM[d])])
                    rows.append(dict(p_connect=p, d=d, mechanism="enumeration", used=False, mean=e[:, 0].mean(), min=e[:, 1].mean(), seeds=SEEDS_ENUM[d]))
    df = pd.DataFrame(rows)
    rdir = os.path.join(a.results_root, "benchmarks/classical/results"); os.makedirs(rdir, exist_ok=True)
    df.to_csv(os.path.join(rdir, "centre_spacing.csv"), index=False, float_format="%.10g")
    lines = []
    for d in DIMS:
        for mech in ("enumeration", "constructive"):
            sub = df[(df.d == d) & (df.mechanism == mech)]
            if sub.empty: continue
            used = bool(sub.used.iloc[0])
            cells = " & ".join(f"{r['mean']:.2f} / {r['min']:.2f}" for _, r in sub.sort_values("p_connect").iterrows())
            lines.append(f"{d} & {mech}{'' if used else ' (not used at this $d$)'} & {cells} \\\\")
    txt = ("\\begin{tabular}{@{}rlccc@{}}\n\\toprule\n$d$ & mechanism & $p_{\\text{connect}} = 0.3$ & $0.5$ & $0.8$ \\\\\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open(os.path.join(a.out, "tab_centre_spacing.tex"), "w").write(txt); print("  tab_centre_spacing.tex"); print(txt)


if __name__ == "__main__":
    main()
