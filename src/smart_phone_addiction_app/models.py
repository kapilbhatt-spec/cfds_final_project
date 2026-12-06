"""Model registry: name -> estimator factory + hyperparameter search space.

To add a model, add an entry. Parameter names are those of the estimator
itself (the pipeline prefixes them with `model__`).
"""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from .config import RANDOM_STATE

MODELS = {
    "hist_gb": {
        "estimator": lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        "params": {
            "learning_rate": [0.03, 0.05, 0.1],
            "max_iter": [200, 400],
            "max_leaf_nodes": [15, 31, 63],
            "min_samples_leaf": [20, 50, 100],
            "l2_regularization": [0.0, 0.1, 1.0],
        },
    },
    "logistic_regression": {
        "estimator": lambda: LogisticRegression(max_iter=1000),
        "params": {"C": [0.01, 0.1, 1.0, 10.0]},
    },
}
