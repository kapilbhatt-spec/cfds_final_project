# Smartphone Addiction Predictor

Predicts whether a person is addicted to their smartphone (`addicted_label`, binary) from usage habits, using the [Kaggle Playground Series S6E8](https://www.kaggle.com/competitions/playground-series-s6e8) dataset.

The repository contains:

1. **`smart_phone_addiction_app`**: a Python library with preprocessing, features, models, metrics and the training pipeline.
2. **`scripts/train.py`**: runs the pipeline end to end and saves the trained model.
3. **`api/`**: a FastAPI service that serves predictions from the saved model.
4. **`frontend/`**: a Streamlit app that collects one datapoint and calls the API.

```
Streamlit (frontend/app.py) ──HTTP──▶ FastAPI (api/main.py) ──▶ models/model.joblib
                                                                     ▲
                                        scripts/train.py ──▶ library pipeline
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras                      # install library + API + frontend + dev tools
# put train.csv and test.csv from Kaggle in data/
uv run python scripts/train.py            # tune, train, evaluate -> models/
uv run uvicorn api.main:app --reload      # API on http://localhost:8000 (docs at /docs)
uv run streamlit run frontend/app.py      # UI on http://localhost:8501 (in a second terminal)
uv run pytest                             # tests
```

By default the frontend calls `http://localhost:8000`. Set `API_URL` to use a different API address.

## Library structure

```
src/smart_phone_addiction_app/
├── config.py         # paths, column names, input ranges and categories (single source of truth)
├── data.py           # load_data, split (stratified train/test), to_frame (records -> DataFrame)
├── preprocessing.py  # imputer, one_hot_encoder: sklearn's SimpleImputer / OneHotEncoder on chosen columns
├── features.py       # @feature registry + FeatureBuilder transformer
├── models.py         # MODELS registry: estimator factory + hyperparameter space
├── metrics.py        # PROBA_METRICS, LABEL_METRICS, evaluate()
└── pipeline.py       # build_pipeline, tune, run, save, load_model
api/main.py           # FastAPI: GET /health, POST /predict, POST /predict/batch
frontend/app.py       # Streamlit UI: 3-step questionnaire -> risk + quick wins (styles: style.css, photo: static/background.jpg, theme: .streamlit/config.toml)
scripts/train.py      # CLI entry point for training
notebooks/            # walkthrough of the pipeline step by step
tests/                # pytest: preprocessing, features, pipeline, API
data/                 # train.csv, test.csv (not committed)
models/               # model.joblib, metrics.json (generated, not committed)
```

### Pipeline

`build_pipeline()` returns one scikit-learn `Pipeline`, so the same object is tuned, trained, saved and served:

| Step | What it does |
|---|---|
| `impute_numeric` | `imputer(strategy="median")` (sklearn `SimpleImputer`) on the numeric columns |
| `impute_categorical` | `imputer(strategy="most_frequent")` on the categorical columns |
| `features` | `FeatureBuilder` adds every registered feature (see below) |
| `encode` | `one_hot_encoder` (sklearn `OneHotEncoder`) turns each categorical column into 0/1 columns; unseen categories become all zeros |
| `scale` | `StandardScaler` (needed by linear models, harmless for trees) |
| `model` | an estimator from the `MODELS` registry |

`run()` then:

1. Splits `train.csv` 80/20, stratified on the target.
2. Tunes hyperparameters with `RandomizedSearchCV` (3-fold CV, ROC AUC) on a 50k-row sample (the `tune_sample` argument of `run()`).
3. Refits the best configuration on the full train split.
4. Evaluates it on the hold-out split.
5. Saves `models/model.joblib` and `models/metrics.json`.

Options: `uv run python scripts/train.py --model logistic_regression --n-iter 5 --cv 3`.

### Features

| Feature | Definition |
|---|---|
| `leisure_hours` | social media hours + gaming hours |
| `social_media_share` | social media hours / daily screen time |
| `weekend_increase` | weekend screen time − daily screen time |
| `screen_sleep_ratio` | daily screen time / sleep hours |
| `notifications_per_open` | notifications per day / app opens per day |
| `stress_score` | stress level as 0 (Low), 1 (Medium), 2 (High) |

### Metrics

ROC AUC (the competition metric) and PR AUC (average precision) are computed on probabilities. Accuracy, precision, recall and F1 are computed on labels at a 0.5 threshold.

Current results for `hist_gb` on the hold-out set: ROC AUC 0.960, PR AUC 0.984, accuracy 0.897, F1 0.928 (CV ROC AUC 0.950). The full report is in `models/metrics.json`.

## API

`POST /predict` takes a JSON object with one datapoint, in the same format as a row of the dataset. All fields are optional: missing values are imputed. An `id` key is accepted and ignored.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 24, "daily_screen_time_hours": 9.1, "social_media_hours": 1.83, "gaming_hours": 1.59,
  "work_study_hours": 2.11, "sleep_hours": 7.46, "notifications_per_day": 122,
  "app_opens_per_day": 38, "weekend_screen_time": 8.63,
  "gender": "Male", "stress_level": "Medium", "academic_work_impact": "No"
}'
# {"probability": 0.92, "addicted_label": 1}
```

`POST /predict/batch` takes a JSON list of up to 1000 such datapoints and returns a list of predictions. The frontend uses it to score the current profile and its quick-win variants in one request.

The request schema is generated from `config.py`, which sets the numeric ranges and the allowed category levels. Invalid input returns `422`.

## Extending the library

The rule throughout: **add one entry in one place**. The pipeline, API, UI and tests pick it up from there.

**New feature.** Add a function to `features.py`:

```python
@feature
def total_screen_week(df: pd.DataFrame) -> pd.Series:
    return 5 * df["daily_screen_time_hours"] + 2 * df["weekend_screen_time"]
```

The function receives imputed data, with categoricals still as strings. It must return a Series and must not modify `df`. Add a test in `tests/test_features.py`.

**New preprocessor.** First check whether scikit-learn already has it. If it does, wrap it with `on_columns` in `preprocessing.py` so it only touches the columns you choose and keeps a DataFrame output:

```python
from sklearn.preprocessing import OrdinalEncoder

def ordinal_encoder(columns):
    return on_columns(OrdinalEncoder(), columns)
```

If scikit-learn has nothing suitable, write a `BaseEstimator, TransformerMixin` class that follows these rules:

- `__init__` only stores its arguments.
- `fit` learns state into attributes ending in `_`.
- `transform` returns a new DataFrame.

Then add it as a step in `pipeline.build_pipeline` and add tests in `tests/test_preprocessing.py`.

**New model.** Add an entry to `MODELS` in `models.py`:

```python
"random_forest": {
    "estimator": lambda: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "params": {"n_estimators": [200, 400], "max_depth": [8, 12, None]},
},
```

The model must implement `predict_proba`. It becomes available as `--model random_forest` and is covered by the parametrised test in `tests/test_pipeline.py`.

**New metric.** Add a `(y_true, y) -> float` function to `PROBA_METRICS` (it receives probabilities) or `LABEL_METRICS` (it receives 0/1 labels) in `metrics.py`.

**New or changed input column.** Edit `NUMERIC_RANGES` or `CATEGORIES` in `config.py`. The preprocessing, the API schema and the Streamlit form all read from these.

## Credits

Background photo by [Adrian Swancar](https://unsplash.com/@a_d_s_w) on [Unsplash](https://unsplash.com/photos/man-holding-smartphone-in-close-up-photography-JXXdS4gbCTI), used under the [Unsplash License](https://unsplash.com/license).
