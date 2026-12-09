"""Run the experiments. Usage:
  python run_experiments.py --data DIR --out results --exp A B C [--seeds 3] [--smoke]

A  regimes      : official / official_dedup / pooled_random / pooled_random_dedup x {rf,xgb,lgbm,mlp}
                  + test performance bucketed by distance-to-nearest-train-row
B  features     : shortcut-feature and 'what a rule-based firewall can see' ablations (official_dedup)
C  imbalance    : train prevalence x handling x model, scored at natural and 1% deployment prevalence
"""
import argparse, os, time, json
import numpy as np
import pandas as pd
from ids_lib import *

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results")
ap.add_argument("--exp", nargs="+", default=["A", "B", "C"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

train, test = load_official(args.data)
FEATS = all_feats(train)
if args.smoke:
    train, test = train.sample(8000, random_state=0), test.sample(4000, random_state=0)
SEEDS = list(range(1 if args.smoke else args.seeds))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def save(rows, name):
    pd.DataFrame(rows).to_csv(f"{args.out}/{name}.csv", index=False)


# ------------------------------------------------------------------ A: regimes + distance buckets
def exp_A():
    rows, brows, info_rows = [], [], []
    for regime in ["official", "official_dedup", "pooled_random", "pooled_random_dedup"]:
        for seed in SEEDS:
            tr, te, info = build_regime(regime, train, test, seed)
            if seed == 0:
                info_rows.append(dict(regime=regime, n_train=len(tr), n_test=len(te),
                                      train_attack=tr.label.mean(), test_attack=te.label.mean(), **info))
                save(info_rows, "A_regime_info")
            fit_tr, va = group_val_split(tr, FEATS, seed)
            scores = {}
            for model in ["rf", "xgb", "lgbm", "mlp"]:
                t = time.time()
                m = Model(model, FEATS, seed).fit(fit_tr, va)
                sv, st = m.score(va), m.score(te)
                scores[model] = (sv, st)
                for rule, thr in [("f1_val", thr_f1(va.label.values, sv)), ("fpr1_val", thr_fpr(va.label.values, sv))]:
                    rows.append(dict(exp="A", regime=regime, model=model, seed=seed, thr_rule=rule,
                                     n_train=len(fit_tr), n_test=len(te), **metrics(te.label.values, st, thr)))
                save(rows, "A_regimes")
                log(f"A {regime:20s} seed{seed} {model:5s} f1={rows[-2]['f1']:.4f} auc={rows[-2]['roc_auc']:.4f} ({time.time()-t:.0f}s)")
            if seed == 0 and regime in ("official", "official_dedup", "pooled_random"):
                d = nn_distance(Prep(FEATS).fit(tr), tr, te)
                nz = d[d > 1e-3]
                edges = np.quantile(nz, [1 / 3, 2 / 3]) if len(nz) else [0, 0]
                bucket = np.where(d <= 1e-3, "0_exact_copy", np.where(d <= edges[0], "1_near", np.where(d <= edges[1], "2_mid", "3_far")))
                for model, (sv, st) in scores.items():
                    thr = thr_f1(va.label.values, sv)
                    for b in sorted(set(bucket)):
                        k = bucket == b
                        yk = te.label.values[k]
                        r = metrics(yk, st[k], thr)
                        brows.append(dict(regime=regime, model=model, bucket=b, n=int(k.sum()), attack_share=float(yk.mean()),
                                          recall=r["recall"], fpr=r["fpr"], accuracy=r["accuracy"], f1=r["f1"]))
                save(brows, "A_distance_buckets")
    return rows


# ------------------------------------------------------------------ B: feature ablations
def exp_B():
    rows = []
    sets = {
        "all": FEATS,
        "no_ttl": [f for f in FEATS if f not in TTL],
        "no_ct": [f for f in FEATS if f not in ct_feats(FEATS)],
        "no_ttl_no_ct": [f for f in FEATS if f not in TTL and f not in ct_feats(FEATS)],
        "proto_service": ["xProt", "xServ"],
        "proto_service_state": ["xProt", "xServ", "xState"],
    }
    for seed in SEEDS:
        tr, te, _ = build_regime("official_dedup", train, test, seed)
        for sname, fs in sets.items():
            fit_tr, va = group_val_split(tr, fs, seed)
            for model in ["xgb", "mlp", "dt4"]:
                m = Model(model, fs, seed).fit(fit_tr, va)
                sv, st = m.score(va), m.score(te)
                for rule, thr in [("f1_val", thr_f1(va.label.values, sv)), ("fpr1_val", thr_fpr(va.label.values, sv))]:
                    rows.append(dict(exp="B", feat_set=sname, n_feats=len(fs), model=model, seed=seed, thr_rule=rule,
                                     **metrics(te.label.values, st, thr)))
                save(rows, "B_features")
                log(f"B {sname:20s} seed{seed} {model:4s} f1={rows[-2]['f1']:.4f} auc={rows[-2]['roc_auc']:.4f}")
        if seed == 0:  # human-readable rules from the depth-4 tree, for the README
            from sklearn.tree import export_text
            fit_tr, va = group_val_split(tr, FEATS, 0)
            m = Model("dt4", FEATS, 0).fit(fit_tr, va)
            open(f"{args.out}/B_dt4_rules.txt", "w").write(export_text(m.m, feature_names=FEATS))
    return rows


# ------------------------------------------------------------------ C: class imbalance
def exp_C():
    rows = []
    for seed in SEEDS:
        tr0, te, _ = build_regime("official_dedup", train, test, seed)
        for prev in [None, 0.10, 0.01]:
            tr = set_attack_prevalence(tr0, prev, seed)
            fit_tr, va = group_val_split(tr, FEATS, seed)
            for model in ["xgb", "mlp"]:
                for handling in ["none", "weight", "under"]:
                    t = time.time()
                    m = Model(model, FEATS, seed, handling).fit(fit_tr, va)
                    sv, st = m.score(va), m.score(te)
                    thr = thr_fpr(va.label.values, sv)  # 1% FPR on validation benign, independent of prevalence
                    for pi in [None, 0.01]:
                        rows.append(dict(exp="C", train_attack_prev=float(tr.label.mean()), handling=handling, model=model,
                                         seed=seed, thr_rule="fpr1_val", eval_pi=pi if pi else float(te.label.mean()),
                                         **metrics(te.label.values, st, thr, pi)))
                    save(rows, "C_imbalance")
                    log(f"C prev={tr.label.mean():.3f} {model:4s} {handling:6s} seed{seed} "
                        f"rec={rows[-2]['recall']:.3f} fpr={rows[-2]['fpr']:.4f} prec@1%={rows[-1]['precision']:.3f} ({time.time()-t:.0f}s)")
    return rows


for e in args.exp:
    log("=== experiment", e)
    {"A": exp_A, "B": exp_B, "C": exp_C}[e]()
log("done")
