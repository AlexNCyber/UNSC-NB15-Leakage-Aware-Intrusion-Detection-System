"""Render README figures (light + dark PNGs) from results/*.csv. Usage: python make_figures.py"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = "results/", "figures/"
import os
os.makedirs(OUT, exist_ok=True)

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s=["#338ced", "#e76624", "#00a888"]),
}
MARK = ["o", "s", "^"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def style(ax, th):
    ax.set_facecolor(th["surface"])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(th["axis"])
    ax.tick_params(colors=th["ink2"], length=0)
    ax.grid(axis="x", color=th["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def finish(fig, name, mode, th, title, sub, note):
    fig.patch.set_facecolor(th["surface"])
    fig.text(0.02, 0.965, title, color=th["ink"], fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.905, sub, color=th["ink2"], fontsize=9.5, va="top")
    fig.text(0.02, 0.012, note, color=th["ink2"], fontsize=8, va="bottom")
    suffix = "" if mode == "light" else "_dark"
    fig.savefig(f"{OUT}{name}{suffix}.png", dpi=200, facecolor=th["surface"])
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1: regimes
def fig_regimes(mode):
    th = THEMES[mode]
    a = pd.read_csv(R + "A_regimes.csv")
    a = a[(a.thr_rule == "f1_val") & (a.model == "xgb")]
    order = [("official", "Official split, as published"), ("official_dedup", "Official split, deduplicated"),
             ("pooled_random", "Pooled, random 70/30"), ("pooled_random_dedup", "Pooled, deduplicated, random 70/30")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    fig.subplots_adjust(left=0.30, right=0.96, top=0.72, bottom=0.2, wspace=0.12)
    for ax, (col, ttl, fmt) in zip(axes, [("roc_auc", "ROC-AUC (higher is better)", "{:.3f}"),
                                          ("fpr", "False-positive rate (lower is better)", "{:.1%}")]):
        style(ax, th)
        for i, (reg, _) in enumerate(order):
            v = a[a.regime == reg][col]
            ax.plot([v.min(), v.max()], [i, i], color=th["s"][0], linewidth=2, solid_capstyle="round")
            ax.plot(v.mean(), i, "o", color=th["s"][0], markersize=9, markeredgecolor=th["surface"], markeredgewidth=2)
            ax.annotate(fmt.format(v.mean()), (v.mean(), i), xytext=(0, 11), textcoords="offset points",
                        ha="center", color=th["ink"], fontsize=9.5)
        ax.set_title(ttl, color=th["ink2"], fontsize=9.5, loc="left", pad=22)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([o[1] for o in order], color=th["ink"])
        ax.set_ylim(len(order) - 0.5, -0.8)
        ax.margins(x=0.12)
    axes[0].set_xlim(0.95, 1.0)
    axes[1].set_xlim(0, 0.32)
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    finish(fig, "fig_regimes", mode, th, "Same model, different split: the false-positive rate is 3x higher",
           "XGBoost on UNSW-NB15. Random pooled splits flatter the model; duplicates matter less than the split.",
           "Threshold chosen on a validation split of train. Dots are means of 3 seeds, lines the seed range.")


# ------------------------------------------------------------------ Fig 2: imbalance
def fig_imbalance(mode):
    th = THEMES[mode]
    c = pd.read_csv(R + "C_imbalance.csv")
    c = c[c.eval_pi < 0.02].copy()
    c["tp"] = c.train_attack_prev.round(2)
    names = {"none": "No handling", "weight": "Class weights", "under": "Undersample"}
    xs = sorted(c.tp.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.72, bottom=0.2, wspace=0.1)
    for ax, model, ttl in zip(axes, ["xgb", "mlp"], ["XGBoost", "MLP"]):
        style(ax, th)
        ax.grid(axis="y", color=th["grid"], linewidth=0.8)
        ax.grid(axis="x", visible=False)
        for k, h in enumerate(["none", "weight", "under"]):
            d = c[(c.model == model) & (c.handling == h)].groupby("tp").pr_auc.agg(["mean", "std"]).loc[xs]
            ax.errorbar(range(len(xs)), d["mean"], yerr=d["std"], color=th["s"][k], linewidth=2, marker=MARK[k],
                        markersize=9, markeredgecolor=th["surface"], markeredgewidth=2, capsize=0, elinewidth=1.2, label=names[h])
            ax.annotate(names[h], (0, d["mean"].iloc[0]), xytext=(-12, 0), textcoords="offset points", va="center",
                        ha="right", color=th["ink"], fontsize=8.5)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([f"{x:.0%}" if x < 0.2 else f"{x:.0%}\n(natural)" for x in xs], color=th["ink2"])
        ax.set_xlim(-0.85, len(xs) - 0.85)
        ax.set_title(ttl, color=th["ink"], fontsize=10.5, loc="left", pad=8, fontweight="bold")
        ax.set_xlabel("Attack share in training data", color=th["ink2"])
    axes[0].set_ylim(0, 0.8)
    axes[0].set_ylabel("PR-AUC at 1% attack prevalence", color=th["ink2"])
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.02, 0.855), ncol=3, frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(th["ink"])
    finish(fig, "fig_imbalance", mode, th, "Imbalance handling did not beat plain training",
           "Attacks subsampled in train; evaluated on deduplicated official test reweighted to 1% prevalence.",
           "Mean of 3 seeds, error bars one standard deviation. Undersampling hurts most when attacks are rare.")


# ------------------------------------------------------------------ Fig 3: bootstrap CIs (default vs tuned)
def fig_ci(mode):
    th = THEMES[mode]
    mnames = {"xgb": "XGBoost", "lgbm": "LightGBM", "rf": "Random forest", "mlp": "MLP"}
    cfgs = [("default", "Default config"), ("tuned", "Tuned config")]
    cis = {c: pd.read_csv(f"{R}E_bootstrap_ci_{c}.csv").query("metric == 'roc_auc'").set_index("model") for c, _ in cfgs}
    dfs = {c: pd.read_csv(f"{R}E_paired_differences_{c}.csv").query("metric == 'roc_auc'") for c, _ in cfgs}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1]))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.70, bottom=0.17, wspace=0.72)

    def row(ax, y, lo, hi, mean, k):
        yy = y + (k - 0.5) * 0.3
        ax.plot([lo, hi], [yy, yy], color=th["s"][k], linewidth=2, solid_capstyle="round")
        ax.plot(mean, yy, MARK[k], color=th["s"][k], markersize=8, markeredgecolor=th["surface"], markeredgewidth=1.5)

    ax = axes[0]; style(ax, th)
    order = ["lgbm", "xgb", "rf", "mlp"]
    for i, m in enumerate(order):
        for k, (c, _) in enumerate(cfgs):
            r = cis[c].loc[m]; row(ax, i, r.lo, r.hi, r["mean"], k)
    ax.set_yticks(range(4)); ax.set_yticklabels([mnames[m] for m in order], color=th["ink"]); ax.set_ylim(3.6, -0.8)
    ax.set_title("ROC-AUC, 95% bootstrap interval", color=th["ink2"], fontsize=9.5, loc="left", pad=22)
    ax.margins(x=0.08)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.005)); ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax = axes[1]; style(ax, th)
    pairs = [("lgbm", "mlp"), ("xgb", "mlp"), ("rf", "mlp"), ("xgb", "rf"), ("xgb", "lgbm")]
    for i, (a_, b_) in enumerate(pairs):
        for k, (c, _) in enumerate(cfgs):
            r = dfs[c][(dfs[c].a == a_) & (dfs[c].b == b_)].iloc[0]; row(ax, i, r.lo, r.hi, r.diff_mean, k)
    ax.axvline(0, color=th["ink2"], linewidth=1, linestyle=(0, (3, 3)))
    ax.set_yticks(range(len(pairs))); ax.set_yticklabels([f"{mnames[a]} \u2212 {mnames[b]}" for a, b in pairs], color=th["ink"])
    ax.set_ylim(len(pairs) - 0.4, -0.8)
    ax.set_title("Paired ROC-AUC difference (same resamples)", color=th["ink2"], fontsize=9.5, loc="left", pad=22)
    ax.margins(x=0.08)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.005)); ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    handles = [plt.Line2D([], [], color=th["s"][k], marker=MARK[k], markersize=8, linewidth=2, label=l) for k, (_, l) in enumerate(cfgs)]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.855), ncol=2, frameon=False, fontsize=9)
    for t in leg.get_texts(): t.set_color(th["ink"])
    finish(fig, "fig_ci", mode, th, "Is the tree-vs-neural-net gap real, and does tuning change it?",
           "Intervals that exclude the dashed zero line indicate a reliable difference on this test set.",
           "Seed-0 models, 1000 stratified test resamples. Rows treated as independent; correlated flows make intervals optimistic.")


# ------------------------------------------------------------------ Fig 4: per-class recall
def fig_multiclass(mode):
    th = THEMES[mode]
    pc = pd.read_csv(R + "F_multiclass_per_class.csv")
    pc = pc[(pc.regime == "official_dedup")]
    sup = pc[(pc.model == "xgb") & (pc.handling == "none") & (pc.seed == 0)].set_index("cls").support
    order = sup.sort_values(ascending=False).index.tolist()
    hn = [("none", "No handling"), ("weight", "Class weights")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.70, bottom=0.17, wspace=0.08)
    for ax, model, ttl in zip(axes, ["xgb", "mlp"], ["XGBoost", "MLP"]):
        style(ax, th)
        for i, c in enumerate(order):
            vals = []
            for k, (h, _) in enumerate(hn):
                v = pc[(pc.model == model) & (pc.handling == h) & (pc.cls == c)].recall
                vals.append(v.mean())
                yy = i + (k - 0.5) * 0.28
                ax.plot([v.min(), v.max()], [yy, yy], color=th["s"][k], linewidth=2, solid_capstyle="round")
                ax.plot(v.mean(), yy, MARK[k], color=th["s"][k], markersize=7.5, markeredgecolor=th["surface"], markeredgewidth=1.5)
        ax.set_title(ttl, color=th["ink"], fontsize=10.5, loc="left", pad=8, fontweight="bold")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("Per-class recall (deduplicated official test)", color=th["ink2"])
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([f"{c}  (n={int(sup[c])})" for c in order], color=th["ink"])
    axes[0].set_ylim(len(order) - 0.4, -0.7)
    handles = [plt.Line2D([], [], color=th["s"][k], marker=MARK[k], markersize=8, linewidth=2, label=l) for k, (_, l) in enumerate(hn)]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.855), ncol=2, frameon=False, fontsize=9)
    for t in leg.get_texts(): t.set_color(th["ink"])
    finish(fig, "fig_multiclass", mode, th, "Several attack families are poorly detected, rare or not",
           "Per-class recall by attack family, rarest at the bottom. Dots are 3-seed means, lines the seed range.",
           "Class weights raise rare-class recall but lower Normal recall and overall accuracy; see the README tables.")


for mode in ["light", "dark"]:
    fig_regimes(mode)
    fig_imbalance(mode)
    if os.path.exists(R + "E_bootstrap_ci_tuned.csv"):
        fig_ci(mode)
    if os.path.exists(R + "F_multiclass_per_class.csv"):
        fig_multiclass(mode)
print("figures written to", OUT)
