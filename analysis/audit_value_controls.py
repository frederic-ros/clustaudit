#!/usr/bin/env python
"""
Controls for the predictive comparison of audit_value_v2.py (no clustering is re-run).

    python analysis/audit_value_controls.py [--results-root .] [--out analysis/tables_paper]

audit_value_v2.py compares three predictors of a method's inlier ARI on the 70 MDCGen and
HAWKS datasets: the suite mean (75 datasets), a linear fit on the reference Silhouette
(suite + sweeps, 250 datasets) and the operating envelope (7 distance-weighted nearest
neighbours in the standardized profile, same 250 datasets).  Three things differ between
them: the information (one number, the Silhouette, the profile), the model (constant,
linear, nearest neighbours) and the training data (75 or 250 datasets).  This script
varies one at a time, on exactly the same training and test rows:

  mean, 75     the suite mean (the leaderboard score of audit_value_v2.py)
  mean, 250    the mean over the 250 datasets of the envelope
  Sil, linear  the linear fit on 1 - Silhouette of audit_value_v2.py
  Sil, k-NN    7 distance-weighted nearest neighbours on 1 - Silhouette (ties between equidistant
               neighbours broken by training-row order, so that every platform gives the same result)
  profile, ridge  ridge regression (internal CV over alpha) on the standardized profile
  profile, k-NN   the operating envelope of audit_value_v2.py

-> tab_audit_predictive_controls.tex, and predictive_controls_summary.csv next to the
   cross-generator results.  The bootstrap resamples the 70 external datasets (2000 draws,
   seed 0), as in audit_value_v2.py.
"""
from __future__ import annotations
import argparse, itertools, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV

import importlib.util, sys
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("audit_value_v2", os.path.join(_here, "audit_value_v2.py"))
av = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(av)          # same loaders, same rows

PRED = [("mean75", "mean, suite (75)"), ("mean250", "mean, envelope data (250)"),
        ("sil_lin", "Silhouette, linear"), ("sil_knn", "Silhouette, 7-NN"),
        ("prof_ridge", "profile, ridge"), ("prof_knn", "profile, 7-NN (envelope)")]


def knn7():
    return KNeighborsRegressor(n_neighbors=7, weights="distance")


def knn7_stable(x_train, y_train, x_test, k=7):
    """Seven distance-weighted nearest neighbours on ONE feature, with ties broken by training-row order.

    The reference Silhouette has exact ties (the noise-placement sweep leaves it unchanged across its
    levels).  scikit-learn picks among equidistant neighbours through numpy's partition, whose order of
    ties depends on the processor, so the same data gave slightly different predictions on Linux and on
    Windows.  Here the k nearest are taken by a stable sort of the distances (ties: lower training row
    first), which every platform computes identically.  The weights are those of scikit-learn's
    weights="distance": 1/d, and, when some selected neighbours are at distance 0, those alone with equal
    weight."""
    xtr = np.asarray(x_train, float).ravel(); ytr = np.asarray(y_train, float); xte = np.asarray(x_test, float).ravel()
    out = np.empty(len(xte))
    for i, v in enumerate(xte):
        d = np.abs(xtr - v)
        nn = np.argsort(d, kind="stable")[:k]
        dn, yn = d[nn], ytr[nn]
        zero = dn == 0
        out[i] = yn[zero].mean() if zero.any() else float(np.sum(yn / dn) / np.sum(1.0 / dn))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results-root", default="."); ap.add_argument("--out", default="analysis/tables_paper")
    a = ap.parse_args(); R, out = a.results_root, a.out; os.makedirs(out, exist_ok=True)
    C = "benchmarks/classical/results"
    suite = av.with_dpc(av.load(R, f"{C}/exp1_difficulty_validation/exp1_results_fixed.csv"), av.load(R, f"{C}/exp1_difficulty_validation/exp1_results_fixed_DPC.csv"))
    sweeps = av.cat(*[av.with_dpc(av.load(R, f"{C}/sweeps_v2/sweep_{k}_fixed.csv"), av.load(R, f"{C}/sweeps_v2/sweep_{k}_fixed_DPC.csv")) for k in ["overlap", "imbalance", "inter_density", "intra_density", "connectivity"]],
                    av.load(R, f"{C}/sweeps_v2/sweep_eta_int_fixed_eta0.3.csv"), av.load(R, f"{C}/exp2_sensitivity_analysis/exp2_results_fixed_anisotropy.csv"))
    XG = av.load(R, "benchmarks/cross-generator/results/crossgen_results.csv")
    for d in (suite, sweeps, XG):
        d["knn_noise_proximity"] = d["knn_noise_proximity"].fillna(0.0)
    xg = XG[XG.protocol == "fixed"]
    SIL = ["base_one_minus_silhouette"]; P = av.PROF

    per_method, n_train = {}, {}
    for alg in av.ORDER:
        tr = av.cat(suite[suite.algorithm == alg], sweeps[sweeps.algorithm == alg]).dropna(subset=["ARI"])
        te = xg[xg.algorithm == alg].dropna(subset=["ARI"])
        if len(tr) < 20 or len(te) < 5: continue
        n_train[alg] = len(tr)
        p = {}
        p["mean75"] = np.full(len(te), suite[suite.algorithm == alg].ARI.mean())
        p["mean250"] = np.full(len(te), tr.ARI.mean())
        p["sil_lin"] = np.clip(LinearRegression().fit(tr[SIL], tr.ARI).predict(te[SIL]), 0, 1)
        p["sil_knn"] = knn7_stable(tr[SIL].values, tr.ARI.values, te[SIL].values)   # ties broken explicitly: see knn7_stable
        sc = StandardScaler().fit(tr[P])
        p["prof_ridge"] = np.clip(RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(sc.transform(tr[P]), tr.ARI).predict(sc.transform(te[P])), 0, 1)
        p["prof_knn"] = knn7().fit(sc.transform(tr[P]), tr.ARI).predict(sc.transform(te[P]))
        p["true"] = te.ARI.values; p["keys"] = list(zip(te.generator, te.native_param, te.seed))
        per_method[alg] = p

    keys = sorted(set(k for v in per_method.values() for k in v["keys"]))
    err = {name: {} for name, _ in PRED}
    for alg, v in per_method.items():
        for name, _ in PRED:
            for k, e in zip(v["keys"], np.abs(v[name] - v["true"])): err[name].setdefault(k, []).append(e)
    per_key = {name: np.array([np.mean(err[name][k]) for k in keys]) for name, _ in PRED}

    rng = np.random.RandomState(0); B = 2000
    idx_all = [rng.randint(0, len(keys), len(keys)) for _ in range(B)]
    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    summary, rows = {}, []
    gens = {"all": list(range(len(keys))), "mdcgen": [i for i, k in enumerate(keys) if k[0] == "mdcgen"], "hawks": [i for i, k in enumerate(keys) if k[0] == "hawks"]}
    for gname, kk in gens.items():
        kk = np.array(kk); boots = {name: [] for name, _ in PRED}
        rg = np.random.RandomState(0)
        for _ in range(B):
            idx = kk[rg.randint(0, len(kk), len(kk))]
            for name, _ in PRED: boots[name].append(per_key[name][idx].mean())
        for name, _ in PRED:
            summary[f"{gname}_mae_{name}"] = float(per_key[name][kk].mean())
            lo, hi = ci(boots[name]); summary[f"{gname}_mae_{name}_lo"] = lo; summary[f"{gname}_mae_{name}_hi"] = hi
        # the two paired contrasts that isolate the model and the information
        for a_, b_ in (("sil_knn", "prof_knn"), ("sil_lin", "sil_knn"), ("mean250", "prof_knn"), ("mean75", "mean250"), ("prof_ridge", "prof_knn")):
            g = np.array(boots[a_]) - np.array(boots[b_])
            summary[f"{gname}_gain_{b_}_over_{a_}"] = float(np.mean(g)); lo, hi = ci(g)
            summary[f"{gname}_gain_{b_}_over_{a_}_lo"] = lo; summary[f"{gname}_gain_{b_}_over_{a_}_hi"] = hi

    # ordering accuracy, as in audit_value_v2.py (close pairs: suite means within 0.1)
    algs = list(per_method)
    for label, close in (("all", False), ("close", True)):
        wins = {name: [0, 0] for name, _ in PRED}
        for a1, a2 in itertools.combinations(algs, 2):
            if close and abs(per_method[a1]["mean75"][0] - per_method[a2]["mean75"][0]) >= 0.1: continue
            k1 = {k: i for i, k in enumerate(per_method[a1]["keys"])}
            for j, k in enumerate(per_method[a2]["keys"]):
                if k not in k1: continue
                i = k1[k]; t = per_method[a1]["true"][i] - per_method[a2]["true"][j]
                if abs(t) < 0.05: continue
                for name, _ in PRED:
                    pred = per_method[a1][name][i] - per_method[a2][name][j]
                    wins[name][0] += int(np.sign(pred) == np.sign(t)); wins[name][1] += 1
        for name, _ in PRED:
            summary[f"order_{label}_{name}"] = wins[name][0] / max(wins[name][1], 1)
        summary[f"order_{label}_n"] = wins["prof_knn"][1]

    for name, label in PRED:
        s = summary
        rows.append(f"{label} & {s[f'all_mae_{name}']:.3f} [{s[f'all_mae_{name}_lo']:.3f}, {s[f'all_mae_{name}_hi']:.3f}] & "
                    f"{s[f'mdcgen_mae_{name}']:.3f} & {s[f'hawks_mae_{name}']:.3f} & {s[f'order_all_{name}']:.2f} & {s[f'order_close_{name}']:.2f} \\\\")
    header = ("Predictor (information, model) & \\shortstack{MAE, 70 datasets\\\\{}[95\\% CI]} & MDCGen & HAWKS & "
              f"\\shortstack{{ordering,\\\\all pairs ({summary['order_all_n']})}} & \\shortstack{{ordering,\\\\close pairs ({summary['order_close_n']})}}")
    av.write(out, "tab_audit_predictive_controls.tex", header, rows, "@{}lccccc@{}")
    sdir = os.path.join(R, "benchmarks/cross-generator/results"); os.makedirs(sdir, exist_ok=True)
    pd.Series(summary).to_csv(os.path.join(sdir, "predictive_controls_summary.csv"), header=["value"], float_format="%.10g")
    print("  training rows per method:", n_train)


if __name__ == "__main__":
    main()
