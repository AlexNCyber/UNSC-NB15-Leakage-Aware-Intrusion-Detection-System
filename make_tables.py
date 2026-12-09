"""Build markdown summary tables from results/*.csv -> results/summary_tables.md"""
import pandas as pd
R='results/'
def ms(s,d=3): return f"{s.mean():.{d}f} ± {s.std():.{d}f}"
out=[]
a=pd.read_csv(R+'A_regimes.csv'); a=a[a.thr_rule=='f1_val']
info=pd.read_csv(R+'A_regime_info.csv').set_index('regime')
out.append("### A. Same models, four evaluation regimes (threshold = val-F1, mean ± sd over 3 seeds)\n")
out.append("| regime | test rows | test attack share | model | ROC-AUC | recall | FPR | F1 |\n|---|---|---|---|---|---|---|---|")
for reg in ['official','official_dedup','pooled_random','pooled_random_dedup']:
    for m in ['rf','xgb','lgbm','mlp']:
        d=a[(a.regime==reg)&(a.model==m)]
        out.append(f"| {reg} | {int(info.loc[reg,'n_test'])} | {info.loc[reg,'test_attack']:.2f} | {m} | {ms(d.roc_auc)} | {ms(d.recall)} | {ms(d.fpr)} | {ms(d.f1)} |")
b=pd.read_csv(R+'A_distance_buckets.csv'); b=b[b.model=='xgb']
out.append("\n### A2. XGBoost test performance by distance to nearest distinct training row (seed 0)\n")
out.append("| regime | bucket | rows | attack share | recall | FPR |\n|---|---|---|---|---|---|")
for _,r in b.iterrows(): out.append(f"| {r.regime} | {r.bucket} | {r.n} | {r.attack_share:.2f} | {r.recall:.3f} | {r.fpr:.3f} |")
f=pd.read_csv(R+'B_features.csv'); f=f[f.thr_rule=='fpr1_val']
out.append("\n### B. Feature ablations on official_dedup (threshold = 1% FPR on val benign)\n")
out.append("| feature set | #feat | model | ROC-AUC | PR-AUC | recall | test FPR |\n|---|---|---|---|---|---|---|")
for fs in ['all','no_ttl','no_ct','no_ttl_no_ct','proto_service','proto_service_state']:
    for m in ['xgb','mlp','dt4']:
        d=f[(f.feat_set==fs)&(f.model==m)]
        out.append(f"| {fs} | {d.n_feats.iloc[0]} | {m} | {ms(d.roc_auc)} | {ms(d.pr_auc)} | {ms(d.recall)} | {ms(d.fpr)} |")
c=pd.read_csv(R+'C_imbalance.csv'); c['tp']=c.train_attack_prev.round(2)
out.append("\n### C. Class imbalance: train prevalence × handling (official_dedup, threshold = 1% FPR on val benign)\n")
out.append("Precision/PR-AUC are reweighted to a 1% attack prevalence in deployment.\n")
out.append("| train attack share | model | handling | ROC-AUC | recall | test FPR | precision @1% prev | PR-AUC @1% prev |\n|---|---|---|---|---|---|---|---|")
n=c[c.eval_pi>0.02].set_index(['tp','model','handling','seed']); p=c[c.eval_pi<0.02].set_index(['tp','model','handling','seed'])
for tp in sorted(c.tp.unique()):
    for m in ['xgb','mlp']:
        for h in ['none','weight','under']:
            dn=n.loc[(tp,m,h)]; dp=p.loc[(tp,m,h)]
            out.append(f"| {tp:.2f} | {m} | {h} | {ms(dn.roc_auc)} | {ms(dn.recall)} | {ms(dn.fpr)} | {ms(dp.precision)} | {ms(dp.pr_auc)} |")
d=pd.read_csv(R+'D_tuned.csv'); d=d[d.thr_rule=='f1_val']
tr=pd.read_csv(R+'D_search_trials.csv'); gain=(tr.groupby('model').val_pr_auc.max()-tr[tr.trial==0].set_index('model').val_pr_auc)
out.append("\n### D. Default vs tuned configuration (official_dedup, threshold = val-F1)\n")
out.append("| model | ROC-AUC default | ROC-AUC tuned | recall default | recall tuned | FPR default | FPR tuned | val PR-AUC gain from search |\n|---|---|---|---|---|---|---|---|")
for m in ['xgb','lgbm','rf','mlp']:
    a_=d[(d.model==m)&(d.config=='default')]; b_=d[(d.model==m)&(d.config=='tuned')]
    out.append(f"| {m} | {ms(a_.roc_auc,4)} | {ms(b_.roc_auc,4)} | {ms(a_.recall)} | {ms(b_.recall)} | {ms(a_.fpr)} | {ms(b_.fpr)} | {gain[m]:+.4f} |")
out.append("\n### E. Paired bootstrap differences in ROC-AUC (seed 0, 1000 resamples; 95% interval)\n")
out.append("| config | pair | difference | 95% interval |\n|---|---|---|---|")
for cfg in ['default','tuned']:
    pdiff=pd.read_csv(R+f'E_paired_differences_{cfg}.csv'); pdiff=pdiff[pdiff.metric=='roc_auc']
    for _,r in pdiff.iterrows(): out.append(f"| {cfg} | {r.a} − {r.b} | {r.diff_mean:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] |")
import os
if os.path.exists(R+'F_multiclass_summary.csv'):
    fs=pd.read_csv(R+'F_multiclass_summary.csv')
    out.append("\n### F. Multi-class (10 classes): overall metrics (argmax, no tuning on test; mean ± sd over 3 seeds)\n")
    out.append("| regime | model | handling | accuracy | macro-F1 | macro recall |\n|---|---|---|---|---|---|")
    for reg in ['official','official_dedup']:
        for m in ['xgb','rf','mlp']:
            for h in ['none','weight']:
                x=fs[(fs.regime==reg)&(fs.model==m)&(fs.handling==h)]
                out.append(f"| {reg} | {m} | {h} | {ms(x.accuracy)} | {ms(x.macro_f1)} | {ms(x.macro_recall)} |")
    pc=pd.read_csv(R+'F_multiclass_per_class.csv'); pc=pc[pc.regime=='official_dedup']
    sup=pc[(pc.seed==0)&(pc.model=='xgb')&(pc.handling=='none')].set_index('cls').support.sort_values(ascending=False)
    out.append("\n### F2. Per-class recall, official_dedup test (mean of 3 seeds)\n")
    out.append("| class | test n | xgb none | xgb weight | rf none | rf weight | mlp none | mlp weight |\n|---|---|---|---|---|---|---|---|")
    for c in sup.index:
        cells=[f"{pc[(pc.cls==c)&(pc.model==m)&(pc.handling==h)].recall.mean():.2f}" for m in ['xgb','rf','mlp'] for h in ['none','weight']]
        out.append(f"| {c} | {sup[c]} | "+" | ".join(cells)+" |")
open(R+'summary_tables.md','w').write("\n".join(out)+"\n")
