# Leakage-Aware Network Intrusion Detection on UNSW-NB15

![Python](https://img.shields.io/badge/python-3.13%20tested-blue)
![Models](https://img.shields.io/badge/models-RF%20%7C%20XGBoost%20%7C%20LightGBM%20%7C%20MLP-informational)
![Data](https://img.shields.io/badge/data-official%20UNSW--NB15%20partitions-lightgrey)

A reproducible comparison of tree ensembles and a small neural network for flow-based intrusion detection on
[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (UNSW Canberra, Australian Centre for Cyber
Security). The aim is not a leaderboard number. UNSW-NB15 is known for train/test leakage, so every result is
reported under evaluation regimes that show how much of the headline accuracy survives. It covers both the binary
task (attack vs normal) and the 10-class attack-family task.

Companion to [**Firewall**](https://github.com/AlexNCyber/Firewall), a rule-based Python firewall. This project
quantifies what a rule engine matching on protocol, port and IP can and cannot see, compared with a model using flow statistics.

## Key findings

| Question | Finding |
|---|---|
| How leaky is the data? | **42.4%** of train rows and **34.5%** of test rows are exact duplicates; **10.4%** of test rows appear verbatim in train. |
| Do duplicates explain the inflated scores? | Only partly. Deduplication lowers XGBoost ROC-AUC from 0.983 to 0.966. F1 appears to fall from 0.89 to 0.80, but at equal attack prevalence it is 0.871 vs 0.870. |
| What matters more than duplicates? | **The split.** A random pooled split gives an 8% false-positive rate (FPR) for XGBoost; the official split gives 26–28%, with or without dedup. |
| Do validation-tuned thresholds hold up? | No. A threshold set for 1% FPR on validation produced **5.3% FPR** on the official test set. |
| Trees vs neural net? | Trees are ahead, but modestly and not uniformly. Default ROC-AUC: LightGBM 0.9685, XGBoost 0.9659, MLP 0.9622, random forest 0.9618. Random forest is statistically tied with the MLP. |
| Does hyperparameter tuning help? | Barely, and not reliably. 20 validation-scored trials per model moved test ROC-AUC by -0.004 to +0.003; the tuned MLP got worse. |
| Does imbalance handling help (binary)? | No. With attacks subsampled to 1% of train, plain training beat class weights and undersampling on PR-AUC. |
| Can it identify attack families? | Poorly for some. Overall accuracy is 0.73–0.77; DoS, Backdoor, Analysis and Worms have low recall. Class weights raise rare-class recall but cost accuracy and cause more false alarms on normal traffic. |
| What can a protocol/port rule see? | Protocol + service alone: **ROC-AUC 0.47–0.50, i.e. chance**. Flow statistics: **0.96**. |

### Results across evaluation regimes (XGBoost, mean of 3 seeds, threshold = val-F1)

| Regime | Test rows | Attack share | ROC-AUC | Recall | FPR |
|---|---|---|---|---|---|
| Official split, as published | 82,332 | 0.55 | 0.983 | 0.985 | 0.278 |
| Official split, deduplicated, train-overlap removed | 52,648 | 0.36 | 0.966 | 0.967 | 0.257 |
| Pooled, random 70/30 | 77,302 | 0.64 | 0.992 | 0.963 | 0.080 |
| Pooled, deduplicated, random 70/30 | 46,230 | 0.44 | 0.981 | 0.910 | 0.076 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_regimes_dark.png">
  <img alt="XGBoost ROC-AUC and false-positive rate under four evaluation regimes" src="figures/fig_regimes.png">
</picture>

Even on the official split, ROC-AUC 0.98 comes with a ~28% false-positive rate at the F1-optimal threshold.
High AUC does not mean deployable. Full tables with standard deviations for all models are in
[`results/summary_tables.md`](results/summary_tables.md).

**How to read it honestly**

1. **F1 is not comparable across these regimes.** It depends on attack prevalence, and dedup moves the test attack
   share from 55% to 36%. Recomputed at an equal 50% share from recall and FPR, XGBoost F1 is 0.871 (official) vs 0.870
   (deduplicated). What really changed is ROC-AUC (0.983 to 0.966) and recall (about -2 points). Compare regimes on ROC-AUC, or on recall and FPR together.
2. **Exact copies are easy.** Test rows within a hair of a training row (7,006 rows, 8.5%) are 84% attacks with
   recall 0.999. They flatter the official-split numbers a little, but the large effect comes from the split design.
3. **The split design matters most.** A random pooled split lets near-identical flows from the same attack run land on
   both sides. I can't say whether the official partition's difficulty comes from time or from how it was built, because the partitioned CSVs carry no timestamps.
   Either way, random-split numbers should not be quoted as expected field performance.
4. **Thresholds don't transfer.** Train-to-test shift is real, and a validation split carved from train hides it.

## Trees vs a small neural net, with uncertainty

Models: Random Forest, XGBoost, LightGBM, and a small MLP (default input → 64 → 32 → 1, dropout 0.1, AdamW, early
stopping) with log-scaling, standardisation and one-hot categoricals. Each is run with a default configuration and
with a configuration chosen by 20-trial random search (trial 0 is the default). The search is scored on the grouped
validation split only; the test set never influences it.

Default vs tuned, deduplicated official split (threshold = val-F1, mean ± sd over 3 seeds):

| Model | ROC-AUC default | ROC-AUC tuned | Val PR-AUC gain from search |
|---|---|---|---|
| LightGBM | 0.9685 ± 0.0003 | 0.9682 ± 0.0008 | +0.0005 |
| XGBoost | 0.9659 ± 0.0003 | 0.9680 ± 0.0006 | +0.0005 |
| MLP | 0.9622 ± 0.0015 | 0.9584 ± 0.0026 | +0.0009 |
| Random forest | 0.9618 ± 0.0007 | 0.9647 ± 0.0004 | +0.0013 |

- **Tuning is mixed.** Validation gains under 0.002 PR-AUC did not reliably carry over to test, and the MLP got worse.
  Validation is drawn from the training distribution, so it cannot reward robustness to the train/test shift.
- **With default settings,** LightGBM beats the MLP by +0.0064 ROC-AUC [0.0055, 0.0072] (paired bootstrap, 95%), XGBoost beats it by
  +0.0034 [0.0026, 0.0043], and random forest is tied with it (+0.0001 [-0.0009, 0.0010]). LightGBM edges XGBoost by 0.0029 [0.0025, 0.0034].
- **With tuned configurations** the gaps to the MLP look larger (XGBoost +0.0105), but that is mostly because the tuned MLP got worse, so I treat the default-config comparison as the headline.
- **Read the intervals sceptically.** Resampling rows treats flows as independent, but flows from one attack run are correlated, so the true uncertainty is wider.
  They also exclude training variance and any different split. Take "trees ≥ MLP by roughly 0.003–0.006 AUC" as a modest, split-specific result.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_ci_dark.png">
  <img alt="Bootstrap intervals and paired differences in ROC-AUC between models, default and tuned" src="figures/fig_ci.png">
</picture>

## Class imbalance

### Binary task

The binary task is not naturally imbalanced (attacks are 68% of train), so the problem is simulated. All benign train rows are
kept and attacks are subsampled to 10% and 1%. No handling, class weights and majority undersampling are compared. Models are scored
with a threshold fixed at 1% FPR on validation benign traffic, and precision and PR-AUC are reweighted to a **1% attack prevalence** in deployment.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_imbalance_dark.png">
  <img alt="PR-AUC at 1% prevalence versus training attack share for three imbalance strategies" src="figures/fig_imbalance.png">
</picture>

- With a 1% train share, XGBoost PR-AUC at 1% prevalence is 0.636 (none), 0.554 (weights), 0.248 (undersample); the MLP shows the same ordering (0.505, 0.311, 0.184).
- Class weights mostly trade recall for FPR without improving threshold-free metrics. Undersampling discards most of the data when benign traffic dominates, and clearly hurts at 1%.
- **Operational reality at 1% prevalence:** mean precision across configurations is only **12–22%**, so roughly 4 in 5 alerts are false. The cause is the threshold-transfer problem (mean realised test FPR of 2.7–5.2% against a 1% target), not the imbalance handling.

### Multi-class attack families

Ten classes (Normal plus nine families). Predictions are plain argmax, so nothing is tuned on test. **Per-class recall is the headline**:
unlike precision and macro-F1, it does not depend on how common each class is in the test set. Deduplicated official split, mean of 3 seeds:

| Model | Handling | Accuracy | Macro-F1 | Macro recall |
|---|---|---|---|---|
| XGBoost | none | 0.768 | 0.553 | 0.586 |
| XGBoost | class weights | 0.686 | 0.565 | 0.686 |
| Random forest | none | 0.765 | 0.526 | 0.555 |
| Random forest | class weights | 0.771 | 0.553 | 0.592 |
| MLP | none | 0.732 | 0.473 | 0.534 |
| MLP | class weights | 0.613 | 0.425 | 0.651 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig_multiclass_dark.png">
  <img alt="Per-class recall by attack family with and without class weights, XGBoost and MLP" src="figures/fig_multiclass.png">
</picture>

- **Several families are poorly detected, rare or not.** Without weights, XGBoost recall is 0.26 for DoS (n=1,481), 0.29 for Backdoor, 0.19 for Analysis and 0.30 for Worms (n=44).
- **Class weights are a trade-off, not a fix.** For XGBoost they lift Worms recall 0.30 → 0.65 and Backdoor 0.29 → 0.52, but accuracy falls 0.768 → 0.686 and Normal recall falls 0.77 → 0.63, meaning more benign flows flagged as attacks.
  For the MLP they hurt macro-F1 (0.473 → 0.425). Random forest is the one model where weights help on both accuracy and macro-F1.
- Worms has only 44 test rows, so its recall moves in steps of about 2 points and is noisy across seeds.
- Normal recall is only 0.77, consistent with the ~26% binary FPR: roughly a quarter of benign test flows are flagged as some attack family.

## Which features carry the signal, and what a rule firewall can see

Deduplicated official split, threshold = 1% FPR on validation benign:

| Feature set | XGBoost ROC-AUC | MLP ROC-AUC |
|---|---|---|
| All 42 | 0.966 | 0.962 |
| No TTL features (`sttl`, `dttl`, `ct_state_ttl`) | 0.963 | 0.960 |
| No `ct_*` connection-count features | 0.962 | 0.949 |
| No TTL and no `ct_*` | 0.961 | 0.945 |
| Protocol + service only (≈ what `rules.json` can express) | 0.500 | 0.467 |
| Protocol + service + state | 0.658 | 0.695 |

- Dropping the TTL and `ct_*` features costs XGBoost only 0.005 ROC-AUC, so there is no single dominant shortcut feature on the deduplicated split. The MLP is more sensitive (0.962 → 0.945). The depth-4 tree's root split is `sttl <= 61` (`results/B_dt4_rules.txt`).
- **What `rules.json` can express** is protocol, port and IP. The dataset exposes protocol and a service code (a proxy for destination port). Rules over those are at chance. The signal is in flow statistics: sizes, packet counts, rates, timings.
  Caveat: UNSW-NB15's attacks are synthetic and run against the same services as the benign traffic, so this understates what port-based rules do on real networks.
- **Integration gap, not built:** these are flow-level (Argus/Zeek-style) features, while `firewall.py` sniffs packets with scapy. Using a model there needs a flow aggregator first.
  A cautious path is the existing `alert` action: score flows and log them, with no auto-blocking until the false-positive rate is understood.

## Methodology

**Data.** The two official partitioned CSVs from UNSW (`UNSW_NB15_training-set.csv`, 175,341 rows; `UNSW_NB15_testing-set.csv`, 82,332 rows). `proto`, `service` and `state` are integer-coded with codes fit on
train only (categories unseen in train become -1; this affects 5 test rows). `id` is dropped. `attack_cat` is kept only for the multi-class experiment and is never a feature.

**Leakage controls**
- The validation split for early stopping and thresholding is **grouped by identical feature rows**, so duplicates never straddle fit and validation.
- Thresholds are chosen on validation only, never on test. Scalers and encoders are fit on train only.
- Four evaluation regimes: official split, official + dedup (test rows that match any training row are removed), pooled random, pooled random + dedup.
- `verify.py` asserts the overlap guards and recomputes one headline metric independently with scikit-learn.
- Deduplication is on all 42 features plus the label (plus `attack_cat` for multi-class). 229 feature-identical groups in train carry conflicting labels, which sets a floor on label noise.

**Uncertainty.** Paired bootstrap over test rows (1,000 stratified resamples, the same resample for every model) for intervals and model differences, plus the seed-to-seed spread from 3 training seeds.

**Diagnostics.** Feature-group ablations, a depth-4 decision tree as a rule-like baseline, and test performance bucketed by distance to the nearest training row (`results/A_distance_buckets.csv`).

## Reproduce

```bash
pip install -r requirements.txt
# put UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv in ./data  (official files from UNSW)
./run_all.sh data
```

`run_all.sh` runs, in order: `run_experiments.py` (experiments A, B, C), `tune.py` (D), `bootstrap.py` (E), `run_multiclass.py` (F), `verify.py`, then rebuilds the tables and figures.
On 2 CPU cores the whole pipeline takes roughly 50 minutes. Run one job at a time, because concurrent jobs slow each other down badly on small machines.

## Cross-check on a re-encoded copy

I first ran everything on a third-party label-encoded copy ([InitRoot/UNSW_NB15](https://github.com/InitRoot/UNSW_NB15); binary labels only, train/test file names swapped).
Those outputs are kept in `results_encoded_copy/` as a replication check. The leakage statistics matched the official data almost exactly (74,310 vs 74,301 duplicate train rows; the same 8,541 test rows appearing verbatim in train),
and the conclusions held (official-split XGBoost FPR 26.7% vs 27.8%; deduplicated ROC-AUC 0.968 vs 0.966). The copy had merged some protocol categories (117 distinct values where the official data has 131–133), so it is not exactly equivalent.

## Limitations

- **No timestamps, IPs or ports** in the partitioned CSVs, so no session-grouped or time-ordered split. The full four-file capture has them and would allow the strongest leakage control; that is future work.
- Three training seeds, and bootstrap intervals that treat flows as independent, so uncertainty is understated.
- Hyperparameters were tuned with only 20 random-search trials per model, scored on a validation split that does not reflect the train/test shift.
- Per-class results for the smallest families (Worms: 44 test rows) are noisy.
- The distance-bucket analysis is a diagnostic: the buckets differ in attack share, so it is not a controlled comparison.
- A 2015 lab capture with synthetic attacks says little about modern production traffic.

## Repository layout

```
ids_lib.py           data loading (official format and encoded copy), splits, preprocessing, models, metrics
run_experiments.py   experiments A (regimes), B (features), C (binary imbalance)
tune.py              experiment D: validation-only hyperparameter search, default vs tuned
bootstrap.py         experiment E: bootstrap intervals and paired model differences
run_multiclass.py    experiment F: 10-class attack families, per-class recall, class weights
verify.py            leakage guards and independent metric recomputation
run_all.sh           runs everything in order
make_tables.py       builds results/summary_tables.md
make_figures.py      renders figures/ (light and dark variants)
figures/             PNG figures used in this README
results/             CSVs, run logs, summary tables, decision-tree rules, best hyperparameters
results_encoded_copy/  replication run on the re-encoded copy
```

## Data and citation

Dataset: Moustafa, N. and Slay, J. "UNSW-NB15: a comprehensive data set for network intrusion detection systems
(UNSW-NB15 network data set)." *Military Communications and Information Systems Conference (MilCIS)*, IEEE, 2015.

Moustafa, N. and Slay, J. "The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 data
set and the comparison with the KDD99 data set." *Information Security Journal: A Global Perspective*, 2016.

The dataset is not redistributed here. Download it from UNSW and follow their usage terms.
