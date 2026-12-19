# System Architecture

The system is a chain of commands, each a script run with `python -m` (the dashboard with
`python -m streamlit run`). Each command reads the files saved by the ones before it, so a later step can be
rerun without repeating the slow earlier ones. Every box is built and has been run. Boxes with a thick border
are where the time split or the final test is protected from leakage.

The first diagram shows the whole system. The second shows the inside of stages 1-4, which were built in
Milestone 2.

## The whole system

```mermaid
flowchart TD
    CFG["configs/config.yaml + seed<br>read by every command"]

    subgraph DATA["Data: stages 1-2"]
        RAW[("data/raw<br>the two labelled<br>training CSVs")]
        MAKE["src.data.make_dataset<br>merge, add day and<br>30-day blocks 1-6"]
        BLOCKED[("data/interim<br>train_blocked.parquet")]
        LOCK["Locked loader (D12)<br>src.data.split.load_blocks<br>refuses blocks 5-6 while<br>final_test.unlocked<br>is not true"]
        EDA["notebooks/01_eda.ipynb<br>EDA on training rows"]
        BUILD["src.features.build_features<br>blocks 1-4: features,<br>time split, preprocessing"]
        S2OUT[("data/processed<br>train and tune features,<br>preprocess_state.json")]
        RAW --> MAKE --> BLOCKED --> LOCK
        LOCK -->|blocks 1-4| EDA
        LOCK -->|blocks 1-4| BUILD --> S2OUT
    end

    subgraph VAL["Validation on block 4, blocks 5-6 locked"]
        TRAIN["src.models.train --model<br>baseline, lgbm,<br>iforest, lgbm_if"]
        S3OUT[("results_{model}.csv<br>scores_{model}.parquet")]
        COMPARE["src.evaluation.compare<br>baseline vs LightGBM (M2)"]
        M2OUT[("m2_comparison.md<br>m2_*.png")]
        CAL["src.models.calibrate<br>Platt on LightGBM,<br>block-4 days 90-112"]
        CALJ[("calibrator.json")]
        REH["src.models.drift --rehearsal<br>frozen, retrained and<br>stable arms on<br>blocks 3-4; feature PSI"]
        REHOUT[("drift_*_rehearsal")]
        RESV["src.evaluation.results<br>--split validation"]
        RESVOUT[("m3_validation.md<br>m3_val_*.png")]
        EXPLAIN["src.evaluation.explain<br>SHAP by feature family,<br>frozen LightGBM, block 4"]
        EXOUT[("shap_families.parquet<br>m3_shap_families.csv/.png")]
        TRAIN --> S3OUT
        S3OUT --> COMPARE --> M2OUT
        S3OUT --> CAL --> CALJ
        REH --> REHOUT
        S3OUT --> RESV
        CALJ --> RESV
        REHOUT --> RESV --> RESVOUT
        S3OUT -->|check| EXPLAIN --> EXOUT
    end

    subgraph TEST["Final test on blocks 5-6, scored once"]
        GATE{{"Author: tag m3-freeze,<br>then set<br>final_test.unlocked: true"}}
        FINAL["src.models.final_test<br>refit the frozen models,<br>score blocks 4-6;<br>drift run on blocks 4-6"]
        FTOUT[("test_scores.parquet<br>test_results_{model}.csv<br>drift_*_test")]
        REST["src.evaluation.results<br>--split test"]
        RESTOUT[("m3_test.md<br>m3_test_*.png")]
        ANSWERS["RQ1-RQ4 answers<br>reports/m3_answers.md"]
        GATE --> FINAL --> FTOUT --> REST --> RESTOUT --> ANSWERS
    end

    DASH["Dashboard (D23)<br>python -m streamlit run<br>app/dashboard.py<br>reads saved files,<br>fits nothing"]

    S2OUT --> TRAIN
    S2OUT --> EXPLAIN
    LOCK -->|blocks 1-4| REH
    LOCK -->|blocks 1-6,<br>once unlocked| FINAL
    S3OUT -->|check| FINAL
    CALJ -->|check| FINAL
    CALJ --> REST
    RESVOUT -.->|then| GATE
    FTOUT -->|test_scores.parquet| DASH
    EXOUT -->|shap_families.parquet| DASH

    classDef guard stroke-width: 3px
    class LOCK,CAL,REH,GATE,FINAL guard
```

## Inside stages 1-4 (Milestone 2)

```mermaid
flowchart TD
    CFG["configs/config.yaml + seed<br>read by every stage"]

    subgraph S1["Stage 1: src.data.make_dataset"]
        RAW[("data/raw<br>train_transaction.csv<br>train_identity.csv")]
        LOAD["Downcast each table,<br>left-join on TransactionID"]
        MERGED[("data/interim<br>train_merged.parquet")]
        BLOCK["Add day and 30-day<br>blocks 1-6, drop the<br>partial block 7"]
        BLOCKED[("data/interim<br>train_blocked.parquet")]
        RAW --> LOAD --> MERGED
        LOAD --> BLOCK --> BLOCKED
    end

    EDA["notebooks/01_eda.ipynb<br>EDA on training rows"]

    subgraph S2["Stage 2: src.features.build_features"]
        READ4["Read blocks 1-4 only,<br>through the locked<br>loader (D12)"]
        FEAT["Features from the current<br>or earlier rows only:<br>log amount, hour, weekday,<br>card ID uid, card history"]
        SPLIT["Time split + leakage check<br>train: days 0-82<br>gap: days 83-89, unused<br>tune: block 4, days 90-119"]
        PREP["Fitted on train rows only:<br>drop columns more than<br>95% missing, and<br>frequency-encode text"]
        TRAINF[("data/processed<br>train_features.parquet")]
        TUNEF[("data/processed<br>tune_features.parquet")]
        STATE[("data/processed<br>preprocess_state.json")]
        READ4 --> FEAT --> SPLIT --> PREP
        PREP --> TRAINF
        PREP --> STATE
        PREP --> TUNEF
    end

    subgraph S3["Stage 3: src.models.train, one run per model"]
        FIT["Fit on train rows:<br>logistic regression or<br>LightGBM, class-weighted,<br>time-ordered early<br>stopping (D2); Isolation<br>Forest without labels"]
        SCORE["Score block 4"]
        POLA["Policy A: top k per day<br>by score<br>k = 30, 60, 100, 150"]
        MET["precision@k, recall@k,<br>savings, PR-AUC, ROC-AUC"]
        RES[("reports<br>results_{model}.csv")]
        SC[("data/processed<br>scores_{model}.parquet")]
        FIT --> SCORE --> POLA --> MET --> RES
        SCORE --> SC
    end

    subgraph S4["Stage 4: src.evaluation.compare"]
        CMP["Baseline vs LightGBM<br>on block 4 (validation)"]
        CMPOUT[("reports/m2_comparison.md<br>reports/figures/m2_*.png")]
        NOTE["RQ1 note by the author<br>reports/m2_results.md"]
        CMP --> CMPOUT --> NOTE
    end

    BLOCKED --> EDA
    BLOCKED --> READ4
    TRAINF --> FIT
    STATE --> FIT
    TUNEF --> SCORE
    RES --> CMP
    SC --> CMP

    classDef guard stroke-width: 3px
    class READ4,FEAT,SPLIT,PREP,FIT guard
```

Stage 3's four models are the logistic baseline and LightGBM (RQ1), and for RQ2 the Isolation Forest
anomaly score alone (`iforest`) and LightGBM with that score as one more feature (`lgbm_if`). Stage 4
compares only the two RQ1 models; the four are compared with intervals by the results script.

## Commands, in the order they were run

| # | Command | Reads | Writes |
|---|---|---|---|
| 1 | `python -m src.data.make_dataset` | the two raw training CSVs | `data/interim/train_merged.parquet`, `data/interim/train_blocked.parquet` |
| 2 | `python -m src.features.build_features` | blocks 1-4 of `train_blocked.parquet`, through the locked loader | `data/processed/train_features.parquet`, `tune_features.parquet`, `preprocess_state.json` |
| 3 | `python -m src.models.train --model baseline` (then `lgbm`, `iforest`, `lgbm_if`) | the stage 2 files | `reports/results_{model}.csv`, `data/processed/scores_{model}.parquet` |
| 4 | `python -m src.evaluation.compare` | the stage 3 files of the baseline and LightGBM | `reports/m2_comparison.md`, `reports/figures/m2_*.png` |
| 5 | `python -m src.models.calibrate` | `scores_lgbm.parquet`, days 90-112 | `data/processed/calibrator.json` |
| 6 | `python -m src.models.drift --rehearsal` | blocks 1-4, through the locked loader | `data/processed/drift_scores_rehearsal.parquet`, `drift_psi_rehearsal.csv`, `drift_screen_rehearsal.csv` |
| 7 | `python -m src.evaluation.results --split validation` | the stage 3 files of all four models, `calibrator.json`, the rehearsal drift files | `reports/m3_validation.md`, `reports/figures/m3_val_policies.png`, `m3_val_drift.png` |
| - | Author: tag `m3-freeze`, then set `final_test.unlocked: true` in config | | |
| 8 | `python -m src.models.final_test` | blocks 1-6, through the loader; the stage 3 score files and `calibrator.json`, as checks | `data/processed/test_scores.parquet`, `reports/test_results_{model}.csv`, and from its drift run `data/processed/drift_scores_test.parquet`, `drift_psi_test.csv`, `drift_screen_test.csv` |
| 9 | `python -m src.evaluation.results --split test` | the final test's files, `calibrator.json`, the test drift files | `reports/m3_test.md`, `reports/figures/m3_test_policies.png`, `m3_test_drift.png` |
| 10 | `python -m src.evaluation.explain` | the stage 2 files; `scores_lgbm.parquet`, as a check | `data/processed/shap_families.parquet`, `reports/m3_shap_families.csv`, `reports/figures/m3_shap_families.png` |
| 11 | `python -m streamlit run app/dashboard.py` | `test_scores.parquet`, `shap_families.parquet` | nothing: a page in the browser |

Stage 1 is the only code that reads the raw CSVs. The competition test files have no labels and are never read.
Step 10 needs only stages 2 and 3 and reads nothing from blocks 5-6, so it can run at any point after step 3.
The page in step 11 reuses `src/evaluation` for Policies A-C, the metrics and savings, so its numbers come from
the same code as the reports.

## Leakage guards (thick borders)

In stages 1-4:

- **Read blocks 1-4 only.** Stage 2 asks the locked loader for blocks 1-4 only, so the final test blocks 5-6
  are never loaded by it.
- **Time split.** Training rows end 7 days before block 4 starts, for label delay. `check_no_leak` checks this
  in stages 1, 2 and 3.
- **Fitted on train rows only.** Column pruning, frequency encoding, the baseline's imputation, scaling and
  one-hot encoding, LightGBM's early stopping and the Isolation Forest use training rows only. LightGBM's
  early-stopping holdout is the last 14 days of the training window, after its own 7-day gap, so block 4 stays
  unseen by every model (decision D2).
- **Current or earlier rows only.** Each feature uses only the row itself or the card's earlier transactions,
  and no feature uses `isFraud`. Features are added to blocks 1-4 before the split, so block-4 rows keep their
  card's earlier transactions (decision D7). This is safe because a transaction is known when it happens; the
  7-day gap is for label delay, and labels are never used.

In Milestone 3:

- **Locked loader (D12).** After stage 1, every command that reads blocks (stage 2, the EDA notebook, the drift
  run and the final test) goes through `load_blocks` in `src/data/split.py`. While `final_test.unlocked` is not
  true in config, asking for block 5 or 6 raises an error before the file is opened. Stage 1 is the only other
  code that sees blocks 5-6: it builds the blocked file and logs only row counts per block.
- **Freeze, then score once (D13).** The author tagged `m3-freeze` (all code, settings and decision rules)
  before setting `final_test.unlocked: true`, and the final test was then run once. Nothing was tuned on
  blocks 5-6.
- **The final test proves it uses the same models.** No model file is saved, so the final test refits the
  frozen models on days 0-82 with stage 3's own code. Block 4 is scored first, and every model's scores must
  equal its stage 3 score file exactly; the refitted calibrator must equal `calibrator.json`. Both checks
  stop the run before anything is written. Last, the drift run's frozen arm must equal the final test's
  LightGBM on every row.
- **Calibration rows (D14).** The Platt calibrator is fitted on block-4 days 90-112 only, so its labels end
  7 days before block 5 starts (day 120). Days 113-119 check it on rows it has not seen.
- **Drift windows (D20).** Each training window ends 8 days before its block (days 0-82, 0-112 and 0-142 for
  blocks 4, 5 and 6; days 0-52 for block 3 in the rehearsal), and each window refits its own preprocessing
  state.
- **Saved files only.** The results script and the dashboard fit nothing. The results script checks the files
  against each other before using them: the drift run's block-4 scores against stage 3's, and the calibrator's
  fit rows against the score file. The SHAP step refits the frozen LightGBM from the stage 2 files, must
  reproduce `scores_lgbm.parquet` exactly, and never reads block 4's labels.

There is no LLM anywhere in the pipeline.
