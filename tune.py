"""Experiment D: validation-only hyperparameter search, then default-vs-tuned test evaluation.

  * Search: 20 random-search trials per model (trial 0 = the default config), scored by PR-AUC on the
    grouped VALIDATION split (seed 0) of official_dedup. The test set is never touched during search.
  * Final: default and tuned configs trained with 3 seeds; test scores saved for bootstrap.py.
Usage: python tune.py --data DIR --out results [--trials 20] [--smoke]
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from ids_lib import *

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results")
ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
os.makedirs(f"{args.out}/scores", exist_ok=True)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

train, test = load_official(args.data)
if args.smoke:
    train, test = train.sample(8000, random_state=0), test.sample(4000, random_state=0)
F = all_feats(train)
tr, te, _ = build_regime("official_dedup", train, test, 0)
fit0, va0 = group_val_split(tr, F, 0)

DEFAULTS = {
    "xgb": {},
    "lgbm": {},
    "rf": {},
    "mlp": {},
}


def sample(model, rng):
    if model == "xgb":
        return dict(max_depth=int(rng.randint(3, 11)), learning_rate=float(10 ** rng.uniform(-1.5, -0.5)),
                    subsample=float(rng.uniform(0.5, 1)), colsample_bytree=float(rng.uniform(0.5, 1)),
                    min_child_weight=float(rng.randint(1, 11)), reg_lambda=float(10 ** rng.uniform(-1, 1)))
    if model == "lgbm":
        return dict(num_leaves=int(rng.choice([15, 31, 63, 127, 255])), learning_rate=float(10 ** rng.uniform(-1.5, -0.5)),
                    subsample=float(rng.uniform(0.5, 1)), colsample_bytree=float(rng.uniform(0.5, 1)),
                    min_child_samples=int(rng.randint(5, 101)), reg_lambda=float(10 ** rng.uniform(-1, 1)))
    if model == "rf":
        return dict(n_estimators=int(rng.choice([100, 150, 200])), max_depth=[None, 12, 20, 30][rng.randint(4)],
                    min_samples_leaf=int(rng.randint(1, 6)), max_features=[ "sqrt", 0.3, 0.5][rng.randint(3)])
    if model == "mlp":
        h1 = int(rng.choice([32, 64, 128, 256]))
        return dict(h1=h1, h2=max(h1 // 2, 16), p=float(rng.choice([0.0, 0.1, 0.2, 0.3])),
                    lr=float(10 ** rng.uniform(-3, -2.3)), wd=float(10 ** rng.uniform(-5, -3)),
                    bs=int(rng.choice([256, 512, 1024])))


# ---------------------------------------------------------------- search (validation only)
best, trial_rows = {}, []
for model in ["xgb", "lgbm", "rf", "mlp"]:
    rng = np.random.RandomState(0)
    best_score = -1
    for t in range(args.trials):
        params = {} if t == 0 else sample(model, rng)
        m = Model(model, F, 0, params=params).fit(fit0, va0)
        score = average_precision_score(va0.label.values, m.score(va0))
        trial_rows.append(dict(model=model, trial=t, val_pr_auc=score, params=json.dumps(params)))
        if score > best_score:
            best_score, best[model] = score, params
        log(f"search {model:4s} trial {t:2d} val PR-AUC={score:.4f} best={best_score:.4f}")
    pd.DataFrame(trial_rows).to_csv(f"{args.out}/D_search_trials.csv", index=False)
json.dump(best, open(f"{args.out}/D_best_params.json", "w"), indent=2)

# ---------------------------------------------------------------- final evaluation (test)
np.save(f"{args.out}/scores/y_test.npy", te.label.values)
rows = []
for seed in range(1 if args.smoke else args.seeds):
    fit_tr, va = group_val_split(tr, F, seed)
    for model in ["xgb", "lgbm", "rf", "mlp"]:
        for cfg, params in [("default", {}), ("tuned", best[model])]:
            m = Model(model, F, seed, params=params).fit(fit_tr, va)
            sv, st = m.score(va), m.score(te)
            tf1, tfpr = thr_f1(va.label.values, sv), thr_fpr(va.label.values, sv)
            np.savez_compressed(f"{args.out}/scores/{cfg}_{model}_seed{seed}.npz", test=st, thr_f1=tf1, thr_fpr=tfpr)
            for rule, thr in [("f1_val", tf1), ("fpr1_val", tfpr)]:
                rows.append(dict(config=cfg, model=model, seed=seed, thr_rule=rule, **metrics(te.label.values, st, thr)))
            pd.DataFrame(rows).to_csv(f"{args.out}/D_tuned.csv", index=False)
            log(f"final {model:4s} {cfg:7s} seed{seed} auc={rows[-2]['roc_auc']:.4f} recall={rows[-2]['recall']:.3f} fpr={rows[-2]['fpr']:.3f}")
log("done")
