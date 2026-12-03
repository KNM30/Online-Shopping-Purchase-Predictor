# Online Shopping Purchase Predictor

At the moment a shopper first adds an item to their cart, predict whether that shopper will make any purchase within the next 24 hours. The purchase can occur in another session. The pipeline audits clickstream data with DuckDB, builds features from the cart event, earlier views, and completed sessions, and compares logistic regression and LightGBM with a constant base-rate model.

## Results

The April 2020 holdout contains 1,745,867 eligible cart sessions, of which 50.9% converted. LightGBM ranked purchases best. About 82% of the top-scored 10% converted, for 1.61× lift over the holdout rate. Early stopping on March validation average precision ended LightGBM training at 1,553 trees, below the 5,000-tree cap.

| Model | Average precision | ROC AUC | Lift at 10% |
| --- | ---: | ---: | ---: |
| Training base rate | 0.509 | 0.500 | 1.00× |
| Logistic regression | 0.665 | 0.659 | 1.52× |
| **LightGBM** | **0.698** | **0.691** | **1.61×** |

![Precision–recall curves for LightGBM, logistic regression, and the base rate](outputs/figures/02_pr_curve.png)

[Evaluation report](outputs/handoffs/phase_4.json) · [SHAP summary](outputs/figures/05_shap_summary.png) · [Monthly conversion rates](outputs/figures/04_monthly_conversion_drift.png) · [Confusion matrix](outputs/figures/03_confusion_matrix.png)

## Run the demo

From the repository root, use a Python 3.14 virtual environment. The demo uses the models, April sample, and evaluation artifacts included in the repository.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Evaluation design

- October 2019 supplies shopper history. November through February is training, March is validation, and April is the test period.
- The pipeline checks that views precede the first cart and that each historical session ends before the current session starts. A 24-hour buffer at each split boundary gives each included label a full observation window.
- Model selection uses validation average precision. Decision thresholds maximize validation F1 and stay fixed on the test set.
- These results describe one marketplace and one held-out month. The positive rate applies to eligible cart sessions in that holdout.

## Reproduce the run

Use Python 3.14. The reported run used Python 3.14.6. Install `requirements.txt` in a virtual environment. Download the seven monthly `.csv.gz` files for **October 2019 through April 2020** from the [REES46 multi-category dataset archive](https://data.rees46.com/) and place them in `data/raw/` with their original filenames. The compressed input is about 16.5 GiB. Allow additional space for processed Parquet and temporary files. The DuckDB stages are configured for eight threads and a 14 GB memory limit.

```sh
python -m pip install -r requirements.txt
python 01_data_audit.py
python 02_feature_engineering.py
python 03_train_models.py
python 04_evaluate_models.py
python prepare_app_data.py
python sync_model_gitignore.py
```

`prepare_app_data.py` rescores the April sample used by the demo with the new model. `sync_model_gitignore.py` updates the `.gitignore` allow-list so git tracks the new model directory. The app finds the model through `outputs/handoffs/phase_3.json`, so it needs no edits after a retrain.

For a smaller end-to-end run, download only `2019-Nov.csv.gz` and pass `--smoke` to all four scripts. Smoke mode uses three chronological windows within November and writes to separate `smoke/` subdirectories.

Training writes a new model directory and a manifest. Evaluation uses that manifest and saves metrics and figures in `outputs/`. The published full-run [LightGBM model](models/phase_3-ed194114c269/lightgbm.txt) and [feature metadata](models/phase_3-ed194114c269/metadata.json) are included.

Data provided by the REES46 Marketing Platform. [Dataset description](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
