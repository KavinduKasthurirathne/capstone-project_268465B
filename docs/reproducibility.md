# Reproducibility Checklist

The checklist from Appendix A of the CS5998 Student Guide, for the final submission. Each item gives the answer and
where to check it:
- a file in this repository;
- a config key, written `section.key`, in [configs/config.yaml](../configs/config.yaml);
- or a line the command prints when it runs, quoted as printed.

Printed lines were taken from a fresh-clone run of the README commands on the author's laptop on 2026-12-19
(see [Verified](#verified) at the end); a rerun prints them again. The commands are in the README's
[Reproducing the results](../README.md#reproducing-the-results).

## 1. Code & Environment

- [x] **Dependencies listed.**
  [requirements.txt](../requirements.txt) pins every library the code imports with `==`: numpy 2.2.6,
  pyyaml 6.0.2, pandas 2.2.3, pyarrow 20.0.0, matplotlib 3.10.3, scikit-learn 1.6.1, lightgbm 4.6.0, scipy 1.15.3
  and streamlit 1.45.1, plus ipykernel 6.29.5 and nbconvert 7.17.2 for the notebook and pytest 8.3.5 for the tests.
  Python 3.11 (3.11.4 was used). Packages that these install for themselves are not pinned. One of them, Pillow,
  writes the PNG figures, so another Pillow version may change a figure's bytes, but not any number.

- [x] **Hardware specified.**
  One laptop, CPU only (no GPU): Intel Core i7-13650HX (14 cores, 20 logical processors), 24 GB RAM, Windows 11
  Pro. Needs about 10 GB of free RAM and 2 GB of disk. Measured in the fresh-clone run (time; peak memory of
  the command's largest process):

  | Command | Time | Peak memory |
  |---|---|---|
  | `pip install -r requirements.txt` | 267 s | - |
  | `pytest -q` | 85 s | 0.30 GiB |
  | `python -m src.data.make_dataset` | 25 s | 6.88 GiB |
  | `python -m src.features.build_features` | 11 s | 5.18 GiB |
  | `python -m src.models.train --model baseline` / `lgbm` / `iforest` / `lgbm_if` | 33 / 28 / 13 / 51 s | 6.04 / 3.70 / 6.03 / 6.03 GiB |
  | `python -m src.evaluation.compare` | 3 s | 0.24 GiB |
  | `python -m src.models.calibrate` | 2 s | 0.17 GiB |
  | `python -m src.models.drift --rehearsal` | 66 s | 6.05 GiB |
  | `python -m src.evaluation.results --split validation` | 363 s | 0.41 GiB |
  | `python -m src.models.final_test` | 314 s | 9.12 GiB |
  | `python -m src.evaluation.results --split test` | 1,814 s | 0.53 GiB |
  | `python -m src.evaluation.explain` | 250 s | 3.43 GiB |

  The two results commands spend their time on 2,000 bootstrap resamples per scoring, so their time depends on
  how busy the machine is; the test one took 736 s when it was first run. LightGBM and the Isolation Forest use
  every logical processor (`lgbm.n_jobs` and `iforest.n_jobs`: -1). LightGBM is set to give the same trees for
  the same data, seed and number of threads ([src/models/lgbm.py](../src/models/lgbm.py), `make_classifier`:
  `deterministic=True`, `force_row_wise=True`), so on a machine with another number of logical processors its
  trees can differ slightly. Setting `lgbm.n_jobs: 20` keeps the thread count used here. The Isolation Forest's
  scores do not depend on the thread count ([tests/test_iforest.py](../tests/test_iforest.py)).

- [x] **Random seeds.**
  One seed, `seed`: 42. Every entry point calls `set_seed(cfg["seed"])`, which seeds Python's and NumPy's random
  number generators ([src/utils/config.py](../src/utils/config.py)). The seed is also passed directly where
  randomness is used:
  - LightGBM: `random_state` ([src/models/lgbm.py](../src/models/lgbm.py));
  - the Isolation Forest: `random_state` ([src/models/iforest.py](../src/models/iforest.py));
  - the logistic regression: `random_state` ([src/models/baseline.py](../src/models/baseline.py)), although
    its solver uses no randomness;
  - the day-level bootstrap: `np.random.default_rng(seed)` ([src/evaluation/stats.py](../src/evaluation/stats.py));
  - the random ranking that RQ2 compares the anomaly score with
    ([src/evaluation/results.py](../src/evaluation/results.py), `random_scores`).

  With this seed, rerunning every command reproduces every output byte for byte (see [Verified](#verified)).

## 2. Data

- [x] **Data availability.**
  Public: IEEE-CIS Fraud Detection (Vesta Corporation), on Kaggle. Downloading needs a free Kaggle account and
  the competition's rules accepted in the browser. Only the two labelled training files are used,
  `files.transaction` (train_transaction.csv) and `files.identity` (train_identity.csv); the competition's test
  files have no labels and are never downloaded or read ([src/data/load.py](../src/data/load.py)). Download steps,
  in the browser or with the Kaggle CLI: README, [Dataset](../README.md#dataset). The data is not in the
  repository ([.gitignore](../.gitignore): `data/*`). Stage 1 prints:
  `train_transaction.csv: 590540 rows x 394 columns` and `train_identity.csv: 144233 rows x 41 columns`.

- [x] **Splits defined.**
  A strict time split, with no random splitting anywhere ([src/data/split.py](../src/data/split.py)).
  day = (TransactionDT - its minimum) // 86,400 seconds; blocks of `split.block_days` (30) days; a gap of
  `split.gap_days` (7) days for label delay before every evaluation window.

  | Part | Days | Rows | Frauds | Share of kept rows | Used for |
  |---|---|---|---|---|---|
  | Training: blocks 1-3 (`split.train_blocks`) before the gap | 0-82 | 294,193 | 9,854 (3.35%) | 50.3% | fitting every model and every fitted step |
  | Gap (label delay) | 83-89 | 21,734 | - | 3.7% | nothing |
  | Validation: block 4 (`split.tune_blocks`) | 90-119 | 98,615 | 3,898 (3.95%) | 16.9% | the validation results (Milestone 2 and reports/m3_validation.md) and the calibrator (days 90-112) |
  | Final test: blocks 5-6 (`split.test_blocks`) | 120-179 | 170,505 (83,571 + 86,934) | 5,822 (2,850 + 2,972) | 29.1% | scored once |
  | Dropped: the incomplete block 7 | 180-181 | 5,493 | - | - | nothing |

  Where the numbers come from: stage 1 prints `blocked: 585047 rows kept, 5493 dropped in the incomplete last block`
  and `rows per block: 1: 134339, 2: 89399, 3: 92189, 4: 98615, 5: 83571, 6: 86934`; stage 2 prints
  `train: 294193 rows, days 0-82 | tune: 98615 rows, days 90-119 | 21734 gap rows in neither`. The training frauds
  are in the EDA notebook's block table ([notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)), block 4's in the
  `frauds` column of [reports/results_lgbm.csv](../reports/results_lgbm.csv), and blocks 5 and 6 in the `frauds`
  column of [reports/test_results_lgbm.csv](../reports/test_results_lgbm.csv).

  Inside these parts:
  - LightGBM chooses its number of trees by early stopping on the last `lgbm.holdout_days` (14) training days,
    after its own 7-day gap, then is refitted on all training rows. `python -m src.models.train --model lgbm` prints
    `early stopping: fit part 229906 rows, days 0-61 | holdout 40691 rows, days 69-82 | 23596 gap rows in neither`.
  - The Platt calibrator is fitted on block-4 days 90-112, so its labels end 7 days before block 5, and checked on
    days 113-119. `python -m src.models.calibrate` prints `fitted on lgbm days 90-112: 76823 rows, 2809 frauds` and
    `check rows (days 113-119, not seen by the calibrator): 21792 rows, 1089 frauds`.
  - The RQ4 rehearsal uses validation data only: a model frozen on days 0-52, evaluated on blocks 3 and 4.
    `python -m src.models.drift --rehearsal` prints `frozen: fitting on days 0-52 (204091 rows)`.
  - RQ4's retrained model is refitted on every day up to the gap before each test block. `python -m src.models.final_test`
    prints `block 5: refitting on days 0-112 (392750 rows)` and
    `block 6: refitting on days 0-142 (479461 rows)`.

  Blocks 5-6 were locked until the final test: while `final_test.unlocked` is not true, the loader refuses them
  before opening the file ([src/data/split.py](../src/data/split.py), `load_blocks`). The code, settings and
  decision rules were frozen under the git tag `m3-freeze` before the lock was opened.

- [x] **Preprocessing.**
  In order; every fitted step is fitted on the training rows only.
  1. Load (stage 1, [src/data/load.py](../src/data/load.py)): both CSVs are read, float64 columns stored as
     float32 and text columns as categories, and the identity table is left-joined on TransactionID. Stage 1
     prints `merged: 590540 rows x 434 columns`. Values are not cleaned or changed: missing values stay missing.
     Day and block are added ([src/data/make_dataset.py](../src/data/make_dataset.py)).
  2. Engineered features ([src/features/engineer.py](../src/features/engineer.py)), from the row itself or the
     same card's earlier rows, never from `isFraud`: `log_amount` = log(1 + TransactionAmt); `hour` and `weekday`
     from TransactionDT; a proxy card ID, `uid` = card1 + addr1 + (day - D1), which is not a model input; and
     three card-history features (`card_prev_count`, `card_prev_mean_amount`, `card_secs_since_prev`).
  3. Column pruning and encoding ([src/features/preprocess.py](../src/features/preprocess.py)): columns more
     than `preprocess.max_missing` (95%) missing in the training rows are dropped, and each text column is
     replaced by how common each value is in the training rows (`<column>_freq`). Stage 2 prints
     `dropped 9 columns more than 95% missing in training rows: id_07, id_08, id_21, id_22, id_23, id_24, id_25, id_26, id_27`
     and `features: 427 (29 frequency-encoded text columns)`. The fitted result is saved as
     `files.preprocess_state` (data/processed/preprocess_state.json).
  4. For each model:
     - Logistic regression ([src/models/baseline.py](../src/models/baseline.py)): missing values filled with the
       training median, plus a 0/1 missing-value flag; every numeric column scaled to mean 0 and standard
       deviation 1 (normalisation); text columns with at most `baseline.max_onehot_levels` (10) training values
       one-hot encoded. `python -m src.models.train --model baseline` prints
       `baseline: 23 one-hot columns, converged in 8 iterations`.
     - LightGBM ([src/models/lgbm.py](../src/models/lgbm.py)): no imputation or scaling: trees handle missing
       values, and a split does not depend on a column's scale.
     - Isolation Forest ([src/models/iforest.py](../src/models/iforest.py)): missing values filled with the
       training median; no scaling, as each split stays inside one feature's range.
  5. Class imbalance: `class_weight="balanced"` in the logistic regression and LightGBM; no resampling (no SMOTE).

## 3. Model & Training

- [x] **Hyperparameters.**
  All settings are fixed in config and none was tuned on block 4 or later: block 4 is only used to evaluate.

  | Model | Settings (config key) | Learned in training (printed line) |
  |---|---|---|
  | Logistic regression | L2 penalty with C = 1.0 (`baseline.C`); solver newton-cholesky (`baseline.solver`); at most 100 iterations (`baseline.max_iter`); balanced class weights | `converged in 8 iterations` |
  | LightGBM | learning rate 0.05 (`lgbm.learning_rate`); 31 leaves per tree (`lgbm.num_leaves`); at most 2,000 trees (`lgbm.max_rounds`); stop after 100 trees without a gain in holdout average precision (`lgbm.early_stopping_rounds`); 14-day holdout (`lgbm.holdout_days`); balanced class weights; other settings LightGBM 4.6.0's defaults | `best number of trees: 552 of at most 2000 (holdout average precision 0.6012)` |
  | LightGBM + anomaly score | as LightGBM | `best number of trees: 840 of at most 2000 (holdout average precision 0.6065)` |
  | Isolation Forest | 100 trees (`iforest.n_estimators`); 256 rows per tree (`iforest.max_samples`) | - |
  | Platt calibrator | unpenalised logistic regression on the log-odds of the LightGBM score (`calibration.model`: lgbm) | `slope 1.0291, intercept -2.3100` |
  | RQ4 retrained LightGBM | as LightGBM | `best number of trees: 407` (block 5) and `1229` (block 6) |
  | RQ4 stable LightGBM | as LightGBM, without the features whose PSI was above `psi.large_shift` (0.25) inside the training window | `the screen dropped 277 of 427 features`; `best number of trees: 404` |

  Learning rate, batch size and epochs: only LightGBM has a learning rate. Neither model trains in batches:
  LightGBM and the logistic regression use every training row at every step. LightGBM's counterpart of an epoch
  count is its number of trees, chosen by early stopping as above; the logistic regression stops when it has
  converged.

  Evaluation settings: daily budgets k = 30, 60, 100, 150 (`evaluation.budgets`); review cost $5
  (`evaluation.review_cost`) and friction cost $0 (`evaluation.friction_cost`) as the headline, with the grid
  `evaluation.review_costs` and `evaluation.friction_costs`; 2,000 bootstrap resamples (`stats.n_resamples`) for
  95% intervals (`stats.level`); decision rules at k = 100 (`results.decision_k`); PSI with at most 10 bins
  (`psi.bins`).

- [x] **Architecture.**
  No model is a neural network, so there are no layers or units. Each model's structure:
  - Logistic regression baseline: a weighted sum of 842 inputs (427 features, 336 missing-value flags and
    79 one-hot columns from the 23 encoded text columns), passed through a sigmoid. Pipeline in
    [src/models/baseline.py](../src/models/baseline.py).
  - LightGBM: 552 gradient-boosted decision trees with at most 31 leaves each, on the 427 features; the sum of
    the trees' outputs is the score's log-odds (Ke et al., 2017).
  - LightGBM + anomaly score: the same, on 428 inputs (the 427 features plus the Isolation Forest score), with
    840 trees. Stage 3 prints `lgbm_if: anomaly score added as feature 428`.
  - Isolation Forest: 100 trees, each grown on 256 rows drawn from the training rows, on the 427 features; the
    anomaly score is the negative of scikit-learn's `score_samples`, so higher means more unusual (Liu, Ting and
    Zhou, 2008).
  - Platt scaling: p = 1 / (1 + exp(-(1.0291 x logit(score) - 2.3100))) (Platt, 1999).
  - Explanations: LightGBM's own TreeSHAP (`pred_contrib=True`), summed by feature family (Lundberg et al., 2020).

  How the parts connect: [docs/architecture.md](architecture.md).

  References: Ke, G. et al. (2017), LightGBM: A highly efficient gradient boosting decision tree, NeurIPS. Liu,
  F. T., Ting, K. M. and Zhou, Z.-H. (2008), Isolation Forest, IEEE ICDM. Platt, J. (1999), Probabilistic outputs
  for support vector machines and comparisons to regularized likelihood methods, in Advances in Large Margin
  Classifiers. Lundberg, S. M. et al. (2020), From local explanations to global understanding with explainable AI
  for trees, Nature Machine Intelligence.

## Verified

On 2026-12-19, a fresh `git clone` of commit 11fc887, with the two raw CSVs copied in and a new virtual
environment from requirements.txt, ran every README command once, as written. All 15 commands (the tests, the
pipeline, the final test, the two results commands, the SHAP step and the EDA notebook) exited without error, in
51 minutes. Afterwards:
- every results table, report and figure in `reports/` was byte-identical to the committed file;
- every file in `data/interim` and `data/processed` had the same sha256 as the author's copy;
- the notebook's outputs were identical, and only its run metadata changed;
- the dashboard (`python -m streamlit run app/dashboard.py`) started on the clone's files, and its default view
  showed the final test's LightGBM numbers from reports/m3_test.md.

The final test ran in the clone with no change to the code or config, so it was a reproduction of the one scoring,
not a second test. Its own checks passed: `tune block: all 4 models reproduce stage 3's scores exactly`,
`calibrator refitted on lgbm, days 90-112: equal to the saved one (slope 1.0291, intercept -2.3100)` and
`the drift run's frozen arm equals the final test's lgbm scores on all 269120 rows`.
