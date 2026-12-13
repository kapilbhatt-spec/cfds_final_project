# Train and save the model: uv run python scripts/train.py --model hist_gb

import argparse
import json

from smart_phone_addiction_app.models import MODELS
from smart_phone_addiction_app.pipeline import run

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=list(MODELS), default="hist_gb")
parser.add_argument("--n-iter", type=int, default=10)
parser.add_argument("--cv", type=int, default=3)
args = parser.parse_args()

print(json.dumps(run(args.model, n_iter=args.n_iter, cv=args.cv), indent=2))
