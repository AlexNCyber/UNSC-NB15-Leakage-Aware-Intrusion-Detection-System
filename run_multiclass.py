"""Experiment F: multi-class attack-family classification (needs the official `attack_cat` column).

Compares XGBoost, Random Forest and the small MLP, each with no imbalance handling vs inverse-frequency
class weights, on the official split and on the deduplicated official split. Predictions are plain argmax,
so nothing is tuned on test. Per-class RECALL is the headline (it does not depend on class prevalence in
the test set; precision and macro-F1 do).
Usage: python run_multiclass.py --data DIR --out results [--seeds 3] [--smoke]
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from ids_lib import load_official, all_feats, row_hash, group_val_split, Prep

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="results")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

train, test = load_official(args.data, keep_cat=True)
if "attack_cat" not in train.columns:
    raise SystemExit("attack_cat not found: multi-class needs the official CSVs")
if args.smoke:
    train, test = train.sample(12000, random_state=0), test.sample(5000, random_state=0)
F = all_feats(train)
CLASSES = sorted(train.attack_cat.unique(), key=lambda c: (c != "Normal", c))  # Normal first
K = len(CLASSES)
cid = {c: i for i, c in enumerate(CLASSES)}
SEEDS = list(range(1 if args.smoke else args.seeds))


def build(name):
    if name == "official":
        return train, test
    key = F + ["attack_cat"]
    tr, te = train.drop_duplicates(key).reset_index(drop=True), test.drop_duplicates(key).reset_index(drop=True)
    te = te[~np.isin(row_hash(te, F), row_hash(tr, F))].reset_index(drop=True)
    return tr, te


def class_weights(y):
    n = np.bincount(y, minlength=K).astype(float)
    return len(y) / (K * np.maximum(n, 1))


class MCNet(nn.Module):
    def __init__(self, d, k, h1=64, h2=32, p=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Dropout(p), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, k))

    def forward(self, x):
        return self.f(x)


def fit_predict(model, handling, fit_tr, va, te, seed):
    prep = Prep(F).fit(fit_tr)
    ytr, yva = fit_tr.attack_cat.map(cid).values, va.attack_cat.map(cid).values
    w = class_weights(ytr) if handling == "weight" else np.ones(K)
    if model == "xgb":
        assert len(np.unique(ytr)) == K, "a class is missing from the fit split"
        m = xgb.XGBClassifier(objective="multi:softprob", n_estimators=300, learning_rate=0.15, max_depth=6, subsample=0.8,
                              colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=seed,
                              early_stopping_rounds=25, eval_metric="mlogloss")
        m.fit(prep.tree(fit_tr), ytr, sample_weight=w[ytr], eval_set=[(prep.tree(va), yva)], verbose=False)
        return m.predict_proba(prep.tree(te)).argmax(1)
    if model == "rf":
        m = RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=seed,
                                   class_weight="balanced_subsample" if handling == "weight" else None)
        m.fit(prep.tree(fit_tr), ytr)
        return m.predict(prep.tree(te))
    torch.manual_seed(seed)
    Xtr, Xva, Xte = (torch.tensor(prep.nn(d)) for d in (fit_tr, va, te))
    ytr_t, yva_t = torch.tensor(ytr), torch.tensor(yva)
    net = MCNet(Xtr.shape[1], K)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    best, state, bad = 1e9, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(40):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), 512):
            idx = perm[i:i + 512]
            opt.zero_grad(); lossf(net(Xtr[idx]), ytr_t[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(Xva), yva_t).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return net(Xte).argmax(1).numpy()


rows, crows, conf = [], [], {}
for regime in ["official", "official_dedup"]:
    tr, te = build(regime)
    yte = te.attack_cat.map(cid).values
    log(f"{regime}: train {len(tr)}, test {len(te)}; test class counts {dict(zip(CLASSES, np.bincount(yte, minlength=K)))}")
    for seed in SEEDS:
        fit_tr, va = group_val_split(tr, F, seed)
        for model in ["xgb", "rf", "mlp"]:
            for handling in ["none", "weight"]:
                t = time.time()
                pred = fit_predict(model, handling, fit_tr, va, te, seed)
                p, r, f, s = precision_recall_fscore_support(yte, pred, labels=range(K), zero_division=0)
                rows.append(dict(regime=regime, model=model, handling=handling, seed=seed, accuracy=accuracy_score(yte, pred),
                                 macro_f1=f1_score(yte, pred, average="macro", zero_division=0),
                                 weighted_f1=f1_score(yte, pred, average="weighted", zero_division=0), macro_recall=r.mean()))
                for k, c in enumerate(CLASSES):
                    crows.append(dict(regime=regime, model=model, handling=handling, seed=seed, cls=c, support=int(s[k]),
                                      precision=p[k], recall=r[k], f1=f[k]))
                if seed == 0 and model == "xgb":
                    conf[f"{regime}_{handling}"] = confusion_matrix(yte, pred, labels=range(K))
                pd.DataFrame(rows).to_csv(f"{args.out}/F_multiclass_summary.csv", index=False)
                pd.DataFrame(crows).to_csv(f"{args.out}/F_multiclass_per_class.csv", index=False)
                log(f"F {regime:14s} {model:4s} {handling:6s} seed{seed} acc={rows[-1]['accuracy']:.3f} macroF1={rows[-1]['macro_f1']:.3f} "
                    f"recall[Worms]={r[cid['Worms']]:.2f} ({time.time() - t:.0f}s)")
np.savez(f"{args.out}/F_confusion_xgb_seed0.npz", classes=np.array(CLASSES), **conf)
log("done")
