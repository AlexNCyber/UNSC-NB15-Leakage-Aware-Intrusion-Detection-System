"""Experiment E: bootstrap confidence intervals on test metrics, plus PAIRED model differences.

Resamples TEST rows (the same resample is applied to every model, so differences are paired).
Reflects test-sampling uncertainty only; seed-to-seed training variance is reported separately by tune.py.
Uses seed-0 scores of the tuned configs saved by tune.py. Usage: python bootstrap.py [--n 1000]
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--cfg", default="tuned")
args = ap.parse_args()

y = np.load(f"{args.dir}/scores/y_test.npy")
models = ["rf", "xgb", "lgbm", "mlp"]
S = {m: np.load(f"{args.dir}/scores/{args.cfg}_{m}_seed0.npz") for m in models}
rng = np.random.RandomState(0)
N = len(y)
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]

stats = {m: {"roc_auc": [], "recall": [], "fpr": []} for m in models}
for b in range(args.n):
    # stratified resample keeps the attack share fixed, so AUC/recall/FPR are well defined
    idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
    yb = y[idx]
    for m in models:
        s = S[m]["test"][idx]
        pred = s >= float(S[m]["thr_f1"])
        stats[m]["roc_auc"].append(roc_auc_score(yb, s))
        stats[m]["recall"].append(pred[yb == 1].mean())
        stats[m]["fpr"].append(pred[yb == 0].mean())

rows = []
for m in models:
    for k, v in stats[m].items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append(dict(kind="metric", model=m, metric=k, mean=np.mean(v), lo=lo, hi=hi))
pd.DataFrame(rows).to_csv(f"{args.dir}/E_bootstrap_ci_{args.cfg}.csv", index=False)

drows = []
for a, b_ in [("xgb", "mlp"), ("lgbm", "mlp"), ("rf", "mlp"), ("xgb", "rf"), ("xgb", "lgbm")]:
    for k in ["roc_auc", "recall", "fpr"]:
        d = np.array(stats[a][k]) - np.array(stats[b_][k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        drows.append(dict(a=a, b=b_, metric=k, diff_mean=d.mean(), lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
pd.DataFrame(drows).to_csv(f"{args.dir}/E_paired_differences_{args.cfg}.csv", index=False)
print(pd.DataFrame(rows).pivot(index="model", columns="metric", values="mean").round(4))
print(pd.DataFrame(drows).round(4).to_string())
