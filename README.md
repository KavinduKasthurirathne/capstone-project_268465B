# Fraud Detection Under Analyst Capacity Limits

Evaluating fraud detection models by daily alert budget, monetary savings and performance drift.

**CS5998 Capstone Project** | Master of Data Science & Artificial Intelligence
**Author:** K.K.I. Kasthurirathne (268465B)
**Supervisor:** Dr. Sandareka Wickramanayake
**Status:** Milestone 3 (Final Submission) in progress: see the [Milestone 3 plan](docs/M3_PLAN.md)

---

## Project Scope

| Dimension | Choice |
|---|---|
| Problem type | Detection (binary classification under a fixed review budget) |
| Data type | Tabular, time-stamped transactions |
| Technique category | Supervised ML + unsupervised anomaly detection |
| System context | End-to-end pipeline, comparative analysis, decision-support dashboard |
| LLM used inside the system | **None** |

---

## Overview

Card fraud is not stopped by a model alone. It is stopped by a small team of analysts working through a queue of alerts the model has ranked, and that team can only review a limited number of cases per day. What matters in practice is not overall accuracy but how many of the cases reviewed tomorrow are genuinely fraud, and how much money they represent.

Most public work on the IEEE-CIS dataset ranks models by ROC-AUC on a random split. That measures ordering across the whole dataset and says nothing about the top of a short daily queue, nothing about money saved, and nothing about how fast a model goes stale. A random split also lets future transactions influence a model tested on earlier ones, which cannot happen in deployment.

This project builds a complete fraud detection pipeline and evaluates it the way a fraud operations team would experience it: under a fixed daily alert budget, scored in both detection and financial terms, and tracked month by month.

### Research questions

- **RQ1** Under a fixed daily alert budget, how much does LightGBM improve on a logistic regression baseline, and does that gap match what ROC-AUC suggests?
- **RQ2** Does adding an unsupervised anomaly score produce measurable lift under the same budget?
- **RQ3** Is it better to rank alerts by fraud probability or by expected monetary loss?
- **RQ4** How fast does a frozen model decay month over month, and how much does retraining recover?

---

## Dataset

**Primary:** IEEE-CIS Fraud Detection (Vesta Corporation, hosted on Kaggle)

- 590,540 labelled transactions, 20,663 fraudulent (~3.5%)
- Two tables joined on `TransactionID`; around 430 columns combined
- Time field spans roughly 182 days, giving six 30-day blocks
- Most column names are masked by the provider
- Only the labelled training files are used, as the competition test file has no public labels

**Raw data is not committed to this repository.** To get it:

1. Sign in to Kaggle, open the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) competition and accept its rules.
2. On its Data tab, download `train_transaction.csv` and `train_identity.csv` (about 710 MB together; unzip them if they arrive as `.zip`). No other file is needed.
3. Put both files in `data/raw/` inside the project folder (create the folder if it is missing).

**Or, with the Kaggle CLI.** Step 1 is still needed, because Kaggle allows the download only after the rules are accepted in the browser. The CLI also needs an API token from your Kaggle account settings, saved as `kaggle.json` in `~/.kaggle/` (never commit it; `.gitignore` excludes it). Then, from the project folder:

```bash
pip install kaggle   # not in requirements.txt: the pipeline itself never uses it
kaggle competitions download ieee-fraud-detection -f train_transaction.csv -p data/raw
kaggle competitions download ieee-fraud-detection -f train_identity.csv -p data/raw
```

Unzip both in `data/raw/` if they arrive as `.zip`. The two files are downloaded one at a time, so the competition's unlabelled test files never reach the machine.

**Fallback:** Bank Account Fraud suite (Feedzai, NeurIPS 2022), used only if access to the primary dataset fails.

---

## Method

**Evaluation design.** Strict time-based split into six 30-day blocks. Train on blocks 1 to 3, tune on block 4, test once on blocks 5 and 6. A 7-day gap sits before each evaluation window to reflect real label delay. No random splitting at any stage.

**Models.**
1. Class-weighted logistic regression (baseline)
2. LightGBM on time-safe engineered features (improved)
3. LightGBM + Isolation Forest anomaly score, run with and without it as an ablation (hybrid)

**Alert policies.** Three ways of turning scores into daily work, each tested at budgets of 30, 60, 100 and 150 alerts per day:
- **A** Top-k by fraud probability
- **B** Top-k by expected loss (probability × amount)
- **C** No cap, flag whenever expected loss exceeds review cost

**Metrics.** PR-AUC and ROC-AUC for ranking; daily precision@k and recall@k at transaction and card level for operations; savings (fraud prevented minus review costs) for financial impact; monthly scores and PSI for drift. Bootstrap confidence intervals and paired tests confirm differences are real.

**Architecture.** See the [system architecture](docs/architecture.md): one diagram of the whole system, from the raw CSVs to the final test and the dashboard, one of the inside of stages 1-4, and a table of what each command reads and writes. Thick borders mark where the time split and the final test are protected from leakage.

---

## Final results (test, blocks 5-6)

**These are the final test results**: blocks 5 and 6 (days 120-179: 170,505 transactions, 5,822 frauds), scored once, after the code, settings and decision rules were frozen under the `m3-freeze` tag. Every model was fitted on days 0-82, exactly as in Milestone 2, and nothing was tuned on the test blocks. Unless stated otherwise: Policy A (each day's top k transactions by score), k = 100 alerts a day, a review cost of $5, and 95% day-level paired bootstrap intervals, written as [lower to upper].

| Model | ROC-AUC | PR-AUC | Precision@100 | Recall@100 | Savings over the 60 days |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.8274 | 0.2183 | 0.362 | 0.367 | $221,492 |
| LightGBM | 0.8583 | 0.4704 | 0.445 | 0.455 | $271,919 |
| LightGBM + anomaly score | 0.8503 | 0.4610 | 0.436 | 0.446 | $247,683 |
| Isolation Forest score alone | 0.7667 | 0.1250 | 0.227 | 0.225 | $86,058 |

| RQ | Comparison fixed before the test | Difference [95% interval] | Answer |
|---|---|---|---|
| RQ1 | LightGBM - baseline, precision@100 | +0.082 [+0.061 to +0.106] | LightGBM is better, at every budget |
| RQ2 | LightGBM + anomaly score - LightGBM, precision@100 | -0.009 [-0.015 to -0.003] | Measurable, but a loss: no lift |
| RQ3 | Policy B - Policy A, savings | +$187,217 [+140,557 to +235,159] | Rank by expected loss (Policy B) |
| RQ4 | Retrained - frozen LightGBM, precision@100 | +0.052 [+0.041 to +0.063] | Retraining recovers performance |

- **RQ1.** ROC-AUC closes 17.9% of the room to a perfect ranking, inside the 12.2% to 50.1% that precision@k closes across the four budgets, so by the decision rule the gaps match. As a relative change, though, ROC-AUC moves by only +3.7%, against +22.8% for precision@100, so ROC-AUC alone makes the gain at a small budget look much smaller than it is.
- **RQ2.** The anomaly score does carry information (on its own it reaches precision@100 0.227, against 0.035 for a random ranking), but it adds nothing that LightGBM's supervised features do not already give.
- **RQ3.** Policy B catches larger frauds, not more of them: its precision@100 is 0.308, against 0.445 for Policy A. It saves more at every budget and every friction cost tested. Policy C (no daily cap) saves $621,690, but sends 458.5 alerts a day on average, far above any budget.
- **RQ4.** The frozen model's precision@100 goes 0.585, 0.429, 0.460 over blocks 4, 5 and 6 (block 4 is the validation month). The PSI of its score stayed at 0.0049 and 0.0079, far below the 0.1 rule of thumb, so the score's drift gave little warning of the drop.
- **What drives LightGBM.** On block 4, the V, D, card and C feature families carry 17.1%, 16.6%, 12.8% and 12.6% of the mean absolute SHAP value ([table](reports/m3_shap_families.csv)).

![Savings of Policies A, B and C on the final test against alerts per day](reports/figures/m3_test_policies.png)

![Precision@100 and PR-AUC by block, frozen vs retrained LightGBM](reports/figures/m3_test_drift.png)

Each RQ answered in full: [reports/m3_answers.md](reports/m3_answers.md). Every table with its intervals, card-level results and the calibration check: [reports/m3_test.md](reports/m3_test.md). The same analysis on the validation month (block 4): [reports/m3_validation.md](reports/m3_validation.md). Milestone 2 comparison: [reports/m2_comparison.md](reports/m2_comparison.md).

---

## Reproducing the results

The [reproducibility checklist](docs/reproducibility.md) (Student Guide, Appendix A) lists the dependencies, hardware, seeds, data access, splits, preprocessing, settings and model structure, each with where to check it.

**Needs:** Python 3.11, about 10 GB of free RAM (the final test, which reads all six blocks, peaks at 9.1 GiB; every other step stays under 7 GiB) and about 2 GB of free disk (about 1 GB for the data and outputs, 0.75 GB for the virtual environment). All settings, including the seed (42), are in [configs/config.yaml](configs/config.yaml).

**1. Set up**, from the project folder, after putting the data in `data/raw/` (see [Dataset](#dataset)):

```powershell
# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, first run `Set-ExecutionPolicy -Scope Process Bypass`, which lasts only for that window.

**2. Run**, with the virtual environment active (the same commands work in PowerShell and bash):

```bash
pytest -q                                            # unit tests on small synthetic data, no real data needed
python -m src.data.make_dataset                      # stage 1: raw CSVs -> data/interim/
python -m src.features.build_features                # stage 2: training and block-4 tables -> data/processed/
python -m src.models.train --model baseline          # stage 3, RQ1: logistic regression, validation on block 4
python -m src.models.train --model lgbm              # stage 3, RQ1: LightGBM
python -m src.models.train --model iforest           # stage 3, RQ2: the anomaly score alone
python -m src.models.train --model lgbm_if           # stage 3, RQ2: LightGBM + the anomaly score
python -m src.evaluation.compare                     # stage 4: reports/m2_comparison.md (Milestone 2)
python -m src.models.calibrate                       # Platt calibrator for Policies B and C
python -m src.models.drift --rehearsal               # RQ4 rehearsal on blocks 3-4
python -m src.evaluation.results --split validation  # reports/m3_validation.md (block 4)
python -m src.models.final_test                      # the final test: frozen models score blocks 5-6
python -m src.evaluation.results --split test        # reports/m3_test.md (blocks 5-6)
python -m src.evaluation.explain                     # SHAP by feature family on block 4
```

Each command reads the files saved by the ones before it, so run them in this order the first time. From a fresh clone they took about 50 minutes on the author's laptop (Intel Core i7-13650HX, 24 GB RAM), after a 4.5-minute install. Most of that is the two results commands (6 and 30 minutes) and the final test (5 minutes). The results commands spend their time on 2,000 bootstrap resamples per scoring, so their time depends on how busy the machine is: the test one took 12 minutes when it was first run. With the pinned versions, the run rewrites every results table, report and figure in `reports/` byte for byte the same as the committed files. Pillow, the PNG encoder installed with matplotlib, is not pinned, so another version may change a figure's bytes; when that happened at Milestone 2 (Pillow 13.0), the pixels stayed identical.

**The final test is a reproduction, not a new test.** Blocks 5-6 were scored once, after the `m3-freeze` tag. Until then a lock kept every step after stage 1 from reading them: while `final_test.unlocked` in config is not `true`, the loader refuses blocks 5 and 6 before opening the file (stage 1 only builds the blocked file and logs its row counts). The committed config has the lock open, so `python -m src.models.final_test` runs from a fresh clone; with no change to the code or config it writes the same files, byte for byte. To see the code as it was frozen, with the lock still on, run `git checkout m3-freeze`.

**3. Dashboard.** After the commands above:

```bash
python -m streamlit run app/dashboard.py
```

It opens in the browser (http://localhost:8501). Pick the model, the period (block 4 or blocks 5-6), the policy, the daily budget k and the costs; the page shows precision, recall, frauds caught, savings, a daily chart and one day's alert list, which can be downloaded as CSV. For LightGBM on block 4 it also shows which feature families raised a chosen alert. It fits nothing: it reads the final test's scores (`data/processed/test_scores.parquet`) and the SHAP values (`data/processed/shap_families.parquet`). Stop it with Ctrl+C.

Optional: rerun the EDA notebook. This rewrites the notebook's outputs and the four `reports/figures/eda_*.png` figures; only the notebook's run metadata changes.

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

---

## Milestones

- [x] **Milestone 1** (Week 4, 25%) Project Definition
- [x] **Milestone 2** (Week 8, 25%) Technical Checkpoint: preprocessing, EDA, baseline + improved model, architecture diagram, demo video
- [ ] **Milestone 3** (Week 12, 50%) Final report, code, reproducibility checklist

---

## References

- Dal Pozzolo et al. (2018). *Credit card fraud detection: a realistic modeling and a novel learning strategy.* IEEE TNNLS.
- Carcillo et al. (2021). *Combining unsupervised and supervised learning in credit card fraud detection.* Information Sciences.
- Bahnsen et al. (2015). *Example-dependent cost-sensitive decision trees.* Expert Systems with Applications.
- Le Borgne et al. (2022). *Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook.*

---