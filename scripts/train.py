"""Train, tune, evaluate and save the model.

    uv run python scripts/train.py                     # default: hist_gb
    uv run python scripts/train.py --model logistic_regression --n-iter 5
"""

import argparse
import json

import pandas as pd

from smart_phone_addiction_app.config import FEATURE_COLS, ID_COL, SUBMISSION_PATH, TARGET, TEST_PATH
from smart_phone_addiction_app.data import load_data
from smart_phone_addiction_app.models import MODELS
from smart_phone_addiction_app.pipeline import load_model, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(MODELS), default="hist_gb")
    parser.add_argument("--n-iter", type=int, default=10, help="hyperparameter combinations to try")
    parser.add_argument("--cv", type=int, default=3, help="cross-validation folds")
    parser.add_argument("--tune-sample", type=int, default=50_000, help="rows used for tuning")
    args = parser.parse_args()

    report = run(args.model, n_iter=args.n_iter, cv=args.cv, tune_sample=args.tune_sample)
    print(json.dumps(report, indent=2, default=str))

    # Kaggle submission for test.csv (no labels there, so this is predictions only).
    if TEST_PATH.exists():
        test = load_data(TEST_PATH)
        proba = load_model().predict_proba(test[FEATURE_COLS])[:, 1]
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: proba}).to_csv(SUBMISSION_PATH, index=False)
        print(f"Submission written to {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()
