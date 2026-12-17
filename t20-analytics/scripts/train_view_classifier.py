"""Train the camera-view classifier from labelled frames.

Expects <labels>/<class>/*.jpg (folders starting with '_' are ignored).
Evaluates with cross-validation grouped by source video, so frames from the
same match are never in both train and test.

Usage:
    python scripts/train_view_classifier.py --labels labels/ --out models/view_clf.joblib
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import GroupKFold, StratifiedKFold  # noqa: E402

from t20analytics.video.views import ViewClassifier, load_labelled_folder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="models/view_clf.joblib")
    args = ap.parse_args()

    X, y, paths = load_labelled_folder(args.labels)
    y = np.array(y)
    groups = np.array([Path(p).stem.rsplit("_", 1)[0] for p in paths])  # source video
    print(f"{len(y)} labelled frames from {len(set(groups))} video(s):")
    print(pd.Series(y).value_counts().to_string())

    if len(set(groups)) >= 3:
        splitter, split_args = GroupKFold(n_splits=min(5, len(set(groups)))), dict(groups=groups)
        print("\ncross-validation grouped by video")
    else:
        splitter, split_args = StratifiedKFold(5, shuffle=True, random_state=0), {}
        print("\nfewer than 3 videos: plain 5-fold CV (optimistic - label more matches)")
    pred = np.empty(len(y), dtype=object)
    for tr, te in splitter.split(X, y, **split_args):
        pred[te] = ViewClassifier().fit(X[tr], y[tr]).predict(X[te])
    labels = sorted(set(y))
    print(classification_report(y, pred, labels=labels, zero_division=0))
    print("confusion matrix (rows = true, cols = predicted)")
    print(pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels))

    clf = ViewClassifier().fit(X, y)
    clf.save(args.out)
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
