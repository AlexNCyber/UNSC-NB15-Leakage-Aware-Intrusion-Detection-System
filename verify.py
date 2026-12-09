"""Independent checks on the pipeline. Run: python verify.py"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix
from ids_lib import *

train, test = load_official(sys.argv[1] if len(sys.argv) > 1 else "data")
F = all_feats(train)
ok = True
def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, extra)

# 1. duplicate statistics quoted in the write-up
d_tr, d_te = train.duplicated(F).sum(), test.duplicated(F).sum()
print(f"train dup rows {d_tr}/{len(train)} = {d_tr/len(train):.1%};  test dup rows {d_te}/{len(test)} = {d_te/len(test):.1%}")
in_tr = np.isin(row_hash(test, F), row_hash(train, F)).sum()
print(f"test rows whose features appear verbatim in train: {in_tr} = {in_tr/len(test):.1%}")
g = train.groupby(F).label.nunique()
print("feature-identical train groups with CONFLICTING labels:", int((g > 1).sum()), "of", len(g))

# 2. leakage guards
tr, te, info = build_regime("official_dedup", train, test, 0)
check("official_dedup: no test row has features seen in train", not np.isin(row_hash(te, F), row_hash(tr, F)).any())
fit_tr, va = group_val_split(tr, F, 0)
check("group val split: no feature-identical row in both fit and val", not np.isin(row_hash(va, F), row_hash(fit_tr, F)).any())
fit_o, va_o = group_val_split(train, F, 0)
check("official (dups kept): val still shares no rows with fit", not np.isin(row_hash(va_o, F), row_hash(fit_o, F)).any())
check("'id' column not used as a feature", "id" not in F)

# 3. recompute one headline number with sklearn from scratch and compare with the CSV
m = Model("xgb", F, 0).fit(fit_tr, va)
sv, st = m.score(va), m.score(te)
thr = thr_f1(va.label.values, sv)
pred = (st >= thr).astype(int); y = te.label.values
mine = metrics(y, st, thr)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
check("F1 matches sklearn", abs(mine["f1"] - f1_score(y, pred)) < 1e-9, f"{mine['f1']:.4f}")
check("recall matches sklearn", abs(mine["recall"] - recall_score(y, pred)) < 1e-9)
check("FPR matches confusion matrix", abs(mine["fpr"] - fp / (fp + tn)) < 1e-9)
csv = pd.read_csv("results/A_regimes.csv")
row = csv[(csv.regime == "official_dedup") & (csv.model == "xgb") & (csv.seed == 0) & (csv.thr_rule == "f1_val")].iloc[0]
check("refit reproduces the stored CSV row (seed 0)", abs(row.f1 - mine["f1"]) < 5e-3, f"stored {row.f1:.4f} vs refit {mine['f1']:.4f}")

# 4. prevalence-reweighting identity: precision@pi = rec*pi / (rec*pi + fpr*(1-pi))
r = metrics(y, st, thr, 0.01)
expect = mine["recall"] * 0.01 / (mine["recall"] * 0.01 + mine["fpr"] * 0.99)
check("prevalence-reweighted precision matches closed form", abs(r["precision"] - expect) < 1e-9, f"{r['precision']:.4f}")

# 5. does the validation-tuned threshold transfer? (val FPR vs test FPR at the 1%-FPR rule)
t1 = thr_fpr(va.label.values, sv)
print(f"1%-FPR rule: val FPR = {metrics(va.label.values, sv, t1)['fpr']:.4f}  test FPR = {metrics(y, st, t1)['fpr']:.4f}")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
