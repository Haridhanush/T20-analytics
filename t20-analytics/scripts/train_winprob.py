"""Train the T20 win-probability model on a folder of Cricsheet JSON files.

Usage:
    python scripts/train_winprob.py --data data/t20s_json --out models/winprob.joblib
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t20analytics.parser import load_folder, training_matches  # noqa: E402
from t20analytics.winprob import WinProbModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder of Cricsheet *.json files")
    ap.add_argument("--out", default="models/winprob.joblib")
    ap.add_argument("--cache", default="data/deliveries.parquet",
                    help="where to save the parsed per-delivery table (csv if no pyarrow)")
    args = ap.parse_args()

    matches, deliveries = load_folder(args.data)
    ids = training_matches(matches)
    print(f"parsed {len(matches)} T20 matches, {len(deliveries):,} deliveries; "
          f"{len(ids)} usable for training")

    Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
    try:
        deliveries.to_parquet(args.cache, index=False)
    except ImportError:
        deliveries.to_csv(Path(args.cache).with_suffix(".csv"), index=False)

    model = WinProbModel()
    report = model.fit(deliveries, ids)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)

    print(json.dumps({k: v for k, v in report.items()}, indent=2))
    print(f"saved model -> {args.out}")


if __name__ == "__main__":
    main()
