"""Shared code for the UNSW-NB15 leakage-aware IDS experiments.

Design rules (the point of the project):
  * Thresholds are chosen on a validation split carved out of TRAIN, never on test.
  * The validation split is grouped by identical feature rows, so exact duplicates
    cannot straddle train/val (that would make early stopping / thresholds optimistic).
  * Scalers / encoders are fit on train only.
"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

torch.set_num_threads(2)

CAT = ["xProt", "xServ", "xState"]
TTL = ["sttl", "dttl", "ct_state_ttl"]

# ----------------------------------------------------------------------------- data


def _encode(train, test):
    """Official CSVs carry string proto/service/state. Integer-code them under the x* names the
    pipeline uses. Codes are fit on TRAIN only; categories unseen in train become -1."""
    unseen = {}
    for src, dst in [("proto", "xProt"), ("service", "xServ"), ("state", "xState")]:
        cats = {c: i for i, c in enumerate(sorted(train[src].astype(str).unique()))}
        for df in (train, test):
            df[dst] = df[src].astype(str).map(cats).fillna(-1).astype(int)
        unseen[dst] = int((test[dst] == -1).sum())
        train.drop(columns=src, inplace=True)
        test.drop(columns=src, inplace=True)
    return train, test, unseen


def load_official(data_dir, keep_cat=False):
    """Load UNSW-NB15 train/test. Handles the official format (string proto/service/state, attack_cat)
    and the label-encoded GitHub copy (xProt/xServ/xState, no attack_cat, file names swapped).
    Train/test are assigned by row count, not file name. keep_cat=True keeps `attack_cat`
    (never used as a feature: see all_feats)."""
    a = pd.read_csv(f"{data_dir}/UNSW_NB15_training-set.csv")
    b = pd.read_csv(f"{data_dir}/UNSW_NB15_testing-set.csv")
    big, small = (a, b) if len(a) > len(b) else (b, a)
    big, small = big.drop(columns="id"), small.drop(columns="id")
    if "proto" in big.columns:
        big, small, _ = _encode(big, small)
    if not keep_cat:
        big, small = big.drop(columns="attack_cat", errors="ignore"), small.drop(columns="attack_cat", errors="ignore")
    return big.reset_index(drop=True), small.reset_index(drop=True)


def all_feats(df):
    return [c for c in df.columns if c not in ("label", "attack_cat")]


def ct_feats(feats):
    return [c for c in feats if c.startswith("ct_")]


def row_hash(df, feats):
    return pd.util.hash_pandas_object(df[feats], index=False).values


def dedup(df, feats):
    return df.drop_duplicates(feats + ["label"]).reset_index(drop=True)


def build_regime(name, train, test, seed):
    """Return (tr, te, info) for a named evaluation regime."""
    feats = all_feats(train)
    info = {}
    if name == "official":
        return train, test, info
    if name == "official_dedup":
        tr = dedup(train, feats)
        te = dedup(test, feats)
        n0 = len(te)
        te = te[~np.isin(row_hash(te, feats), row_hash(tr, feats))].reset_index(drop=True)
        info = dict(test_rows_in_train_removed=n0 - len(te))
        return tr, te, info
    if name in ("pooled_random", "pooled_random_dedup"):
        pool = pd.concat([train, test], ignore_index=True)
        if name.endswith("dedup"):
            pool = dedup(pool, feats)
        tr, te = train_test_split(pool, test_size=0.3, stratify=pool["label"], random_state=seed)
        return tr.reset_index(drop=True), te.reset_index(drop=True), info
    raise ValueError(name)


def group_val_split(tr, feats, seed, frac=0.2):
    g = row_hash(tr, feats)
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    i_tr, i_va = next(gss.split(tr, groups=g))
    return tr.iloc[i_tr].reset_index(drop=True), tr.iloc[i_va].reset_index(drop=True)


def set_attack_prevalence(df, p, seed):
    """Keep all benign rows; subsample attacks so attacks/(all) == p. No-op if p is None
    or already below the natural prevalence."""
    if p is None:
        return df
    ben, att = df[df.label == 0], df[df.label == 1]
    n_att = int(round(p * len(ben) / (1 - p)))
    if n_att >= len(att):
        return df
    att = att.sample(n=n_att, random_state=seed)
    return pd.concat([ben, att]).sample(frac=1, random_state=seed).reset_index(drop=True)


def undersample_majority(df, seed):
    c = df.label.value_counts()
    maj = c.idxmax()
    n_min = c.min()
    keep = pd.concat([df[df.label != maj], df[df.label == maj].sample(n=n_min, random_state=seed)])
    return keep.sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------- features


class Prep:
    """log-scale + standardise numerics, one-hot categoricals (for the NN). Fit on train only."""

    def __init__(self, feats):
        self.feats = feats
        self.cat = [c for c in CAT if c in feats]
        self.num = [c for c in feats if c not in self.cat]

    def _num(self, df):
        x = df[self.num].values.astype("float64")
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, df):
        self.sc = StandardScaler().fit(self._num(df)) if self.num else None
        self.oh = (OneHotEncoder(handle_unknown="ignore", min_frequency=100, sparse_output=False).fit(df[self.cat])
                   if self.cat else None)
        return self

    def nn(self, df):
        parts = []
        if self.num:
            parts.append(np.clip(self.sc.transform(self._num(df)), -10, 10))
        if self.oh is not None:
            parts.append(self.oh.transform(df[self.cat]))
        return np.hstack(parts).astype("float32")

    def tree(self, df):
        return df[self.feats].values.astype("float32")


# ----------------------------------------------------------------------------- models


class Net(nn.Module):
    def __init__(self, d, h1=64, h2=32, p=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Dropout(p),
                               nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


class Model:
    """name in {rf, xgb, lgbm, mlp, dt4}; handling in {none, weight, under}."""

    def __init__(self, name, feats, seed, handling="none", params=None):
        self.name, self.feats, self.seed, self.handling = name, feats, seed, handling
        self.params = dict(params or {})  # overrides of the default hyperparameters (see tune.py)
        self.prep = Prep(feats)

    def fit(self, tr, va):
        if self.handling == "under":
            tr = undersample_majority(tr, self.seed)
        ytr, yva = tr.label.values, va.label.values
        n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
        ratio = n_neg / max(n_pos, 1) if self.handling == "weight" else 1.0
        self.prep.fit(tr)
        s = self.seed
        if self.name == "xgb":
            kw = dict(n_estimators=500, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8)
            kw.update(self.params)
            self.m = xgb.XGBClassifier(tree_method="hist", n_jobs=2, random_state=s, early_stopping_rounds=30,
                                       eval_metric="aucpr", scale_pos_weight=ratio, **kw)
            self.m.fit(self.prep.tree(tr), ytr, eval_set=[(self.prep.tree(va), yva)], verbose=False)
        elif self.name == "lgbm":
            kw = dict(n_estimators=500, learning_rate=0.1, num_leaves=63, subsample=0.8, colsample_bytree=0.8)
            kw.update(self.params)
            self.m = lgb.LGBMClassifier(subsample_freq=1, n_jobs=2, random_state=s, verbose=-1,
                                        scale_pos_weight=ratio, **kw)
            self.m.fit(self.prep.tree(tr), ytr, eval_set=[(self.prep.tree(va), yva)], eval_metric="average_precision",
                       callbacks=[lgb.early_stopping(30, verbose=False)])
        elif self.name == "rf":
            kw = dict(n_estimators=100)
            kw.update(self.params)
            self.m = RandomForestClassifier(n_jobs=2, random_state=s,
                                            class_weight="balanced_subsample" if self.handling == "weight" else None, **kw)
            self.m.fit(self.prep.tree(tr), ytr)
        elif self.name == "dt4":
            self.m = DecisionTreeClassifier(max_depth=4, random_state=s,
                                            class_weight="balanced" if self.handling == "weight" else None)
            self.m.fit(self.prep.tree(tr), ytr)
        elif self.name == "mlp":
            self._fit_mlp(tr, va, ratio)
        else:
            raise ValueError(self.name)
        return self

    def _fit_mlp(self, tr, va, ratio, max_epochs=40, patience=6):
        P = dict(h1=64, h2=32, p=0.1, lr=2e-3, wd=1e-4, bs=512)
        P.update(self.params)
        bs = P["bs"]
        torch.manual_seed(self.seed)
        Xtr = torch.tensor(self.prep.nn(tr)); ytr = torch.tensor(tr.label.values, dtype=torch.float32)
        Xva = torch.tensor(self.prep.nn(va)); yva = torch.tensor(va.label.values, dtype=torch.float32)
        self.net = Net(Xtr.shape[1], P["h1"], P["h2"], P["p"])
        opt = torch.optim.AdamW(self.net.parameters(), lr=P["lr"], weight_decay=P["wd"])
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(ratio)))
        best, best_state, bad = 1e9, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(max_epochs):
            self.net.train()
            perm = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(Xtr), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                lossf(self.net(Xtr[idx]), ytr[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = lossf(self.net(Xva), yva).item()
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        self.net.load_state_dict(best_state)
        self.epochs = ep + 1
        self.net.eval()

    def score(self, df):
        if self.name == "mlp":
            with torch.no_grad():
                return torch.sigmoid(self.net(torch.tensor(self.prep.nn(df)))).numpy()
        return self.m.predict_proba(self.prep.tree(df))[:, 1]


# ----------------------------------------------------------------------------- metrics


def thr_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[np.argmax(f)])


def thr_fpr(y, s, fpr=0.01):
    """Score threshold giving ~`fpr` false-positive rate on VALIDATION benign traffic."""
    q = np.quantile(s[y == 0], 1 - fpr)
    return float(np.nextafter(q, np.inf))


def metrics(y, s, thr, pi=None):
    """Threshold metrics. If pi is given, reweight benign/attack so attack prevalence == pi
    (deployment-prevalence view). Predict attack when s >= thr."""
    y = np.asarray(y); s = np.asarray(s)
    n1 = y.sum(); n0 = len(y) - n1
    w = np.ones(len(y))
    if pi is not None:
        w = np.where(y == 1, pi * n0 / ((1 - pi) * n1), 1.0)
    pred = s >= thr
    both = n1 > 0 and n0 > 0
    tp = w[(pred) & (y == 1)].sum(); fp = w[(pred) & (y == 0)].sum()
    fn = w[(~pred) & (y == 1)].sum(); tn = w[(~pred) & (y == 0)].sum()
    prec = tp / max(tp + fp, 1e-12); rec = tp / max(tp + fn, 1e-12)
    mcc_d = np.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12))
    return dict(
        prevalence=float(w[y == 1].sum() / w.sum()),
        roc_auc=roc_auc_score(y, s) if both else np.nan,
        pr_auc=average_precision_score(y, s, sample_weight=w) if both else np.nan,
        precision=prec, recall=rec, fpr=fp / max(fp + tn, 1e-12),
        f1=2 * prec * rec / max(prec + rec, 1e-12), mcc=(tp * tn - fp * fn) / mcc_d,
        accuracy=(tp + tn) / w.sum(),
    )


# ----------------------------------------------------------------------------- distance to train


def nn_distance(prep, train_df, test_df, chunk=256):
    """Euclidean distance (in the NN-standardised space) from each test row to its nearest
    DISTINCT train row. Used to ask: how much of the score comes from near-copies of train?"""
    A = torch.tensor(prep.nn(train_df.drop_duplicates(prep.feats)))
    B = torch.tensor(prep.nn(test_df))
    a2 = (A * A).sum(1)
    out = []
    for i in range(0, len(B), chunk):
        b = B[i:i + chunk]
        d2 = (b * b).sum(1, keepdim=True) + a2[None, :] - 2 * b @ A.T
        out.append(d2.min(1).values.clamp_min(0).sqrt())
    return torch.cat(out).numpy()
