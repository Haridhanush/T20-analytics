"""Ball-by-ball T20 win-probability model.

Two gradient-boosted models (one per innings), trained on match state with
monotonic constraints so the curves behave sensibly:
  innings 1: P(batting team wins | runs, wickets, balls_left)
  innings 2: P(chasing team wins | runs_needed, wickets, balls_left, target)

Probabilities are converted to the perspective of the team batting first
("team1") so a whole match can be drawn as one curve.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupShuffleSplit

INN1_FEATURES = ["runs", "wkts", "balls_left"]
INN1_MONOTONIC = [1, -1, 1]
INN2_FEATURES = ["runs_needed", "wkts", "balls_left", "target", "req_rate"]
INN2_MONOTONIC = [-1, -1, 1, 0, -1]
N_BAGS = 5  # bootstrap-by-match ensemble: smoother curves, better calibration


def _state_features(df: pd.DataFrame, when: str) -> pd.DataFrame:
    """Build model features from the 'before' or 'after' state columns."""
    out = pd.DataFrame(index=df.index)
    out["runs"] = df[f"runs_{when}"]
    out["wkts"] = df[f"wkts_{when}"]
    out["balls_left"] = df[f"balls_left_{when}"]
    out["target"] = df["target"]
    out["runs_needed"] = df["target"] - df[f"runs_{when}"]
    out["req_rate"] = (out["runs_needed"] / out["balls_left"].clip(lower=1) * 6).clip(upper=36)
    return out


def _make_model(monotonic, seed=0):
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.03, max_leaf_nodes=31,
        min_samples_leaf=400, l2_regularization=1.0,
        monotonic_cst=monotonic, random_state=seed,
    )


class BaggedModel:
    """Average of N gradient-boosted models, each trained on a bootstrap sample
    of whole matches (balls from one match are highly correlated)."""

    def __init__(self, monotonic, n_bags=N_BAGS):
        self.monotonic, self.n_bags, self.models = monotonic, n_bags, []

    def fit(self, X, y, groups, seed=0):
        rng = np.random.default_rng(seed)
        ids = groups.unique()
        self.models = []
        for k in range(self.n_bags):
            pick = rng.choice(ids, len(ids), replace=True)
            counts = pd.Series(pick).value_counts()
            w = groups.map(counts).fillna(0).to_numpy()
            m = _make_model(self.monotonic, seed + k)
            m.fit(X[w > 0], y[w > 0], sample_weight=w[w > 0])
            self.models.append(m)
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1 - p, p])


class WinProbModel:
    def __init__(self):
        self.m1 = BaggedModel(INN1_MONOTONIC)
        self.m2 = BaggedModel(INN2_MONOTONIC)

    # ---------- training ----------
    def fit(self, deliveries: pd.DataFrame, match_ids, test_size=0.2, seed=0) -> dict:
        """Train on matches in match_ids; hold out matches (not balls) for evaluation."""
        d = deliveries[deliveries["match_id"].isin(set(match_ids))].copy()
        d = d[d["batting_team_won"].notna()]
        groups = d["match_id"]
        tr_idx, te_idx = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed)
                              .split(d, groups=groups))
        train, test = d.iloc[tr_idx], d.iloc[te_idx]

        report = {}
        for inn, model, feats in [(1, self.m1, INN1_FEATURES), (2, self.m2, INN2_FEATURES)]:
            tr = train[train["innings"] == inn]
            te = test[test["innings"] == inn]
            Xtr, ytr = _state_features(tr, "before")[feats], tr["batting_team_won"].astype(int)
            Xte, yte = _state_features(te, "before")[feats], te["batting_team_won"].astype(int)
            model.fit(Xtr, ytr, tr["match_id"], seed=seed)
            p = model.predict_proba(Xte)[:, 1]
            report[f"innings{inn}"] = {
                "train_balls": len(tr), "test_balls": len(te),
                "log_loss": round(log_loss(yte, p, labels=[0, 1]), 4),
                "brier": round(brier_score_loss(yte, p), 4),
                "calibration": calibration_table(yte, p),
            }
        report["train_matches"] = train["match_id"].nunique()
        report["test_matches"] = test["match_id"].nunique()
        return report

    # ---------- inference ----------
    def _predict_state(self, df: pd.DataFrame, when: str) -> np.ndarray:
        """P(team batting first wins) for each row's before/after state."""
        X = _state_features(df, when)
        p = np.full(len(df), np.nan)
        i1 = (df["innings"] == 1).to_numpy()
        i2 = ~i1
        if i1.any():
            p[i1] = self.m1.predict_proba(X.loc[i1, INN1_FEATURES])[:, 1]
        if i2.any():
            chase = self.m2.predict_proba(X.loc[i2, INN2_FEATURES])[:, 1]
            p[i2] = 1 - chase
            # exact terminal states in the chase
            sub = df[i2]
            runs = sub[f"runs_{when}"].to_numpy()
            wk = sub[f"wkts_{when}"].to_numpy()
            bl = sub[f"balls_left_{when}"].to_numpy()
            tgt = sub["target"].to_numpy()
            exact = np.full(len(sub), np.nan)
            exact[runs >= tgt] = 0.0                          # chase complete
            done = (wk >= 10) | (bl <= 0)
            exact[done & (runs < tgt - 1)] = 1.0              # defended
            exact[done & (runs == tgt - 1)] = 0.5             # tie
            p2 = p[i2]
            p2[~np.isnan(exact)] = exact[~np.isnan(exact)]
            p[i2] = p2
        return p

    def score_match(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add wp_before / wp_after / wpa (team1 perspective) and batting-team WPA."""
        df = df.copy()
        df["wp_before"] = self._predict_state(df, "before")
        df["wp_after"] = self._predict_state(df, "after")
        # chain consecutive balls so the curve is continuous
        df["wp_before"] = df["wp_after"].shift(1).fillna(df["wp_before"])
        # start of the 2nd innings: use the model's own pre-chase estimate
        first2 = df.index[df["innings"] == 2]
        if len(first2):
            df.loc[first2[0], "wp_before"] = self._predict_state(df.loc[[first2[0]]], "before")[0]
        df["wpa_team1"] = df["wp_after"] - df["wp_before"]
        sign = np.where(df["innings"] == 1, 1, -1)
        df["wpa_batting"] = df["wpa_team1"] * sign
        return df

    def save(self, path):
        joblib.dump({"m1": self.m1, "m2": self.m2}, path)

    @classmethod
    def load(cls, path):
        obj = cls()
        d = joblib.load(path)
        obj.m1, obj.m2 = d["m1"], d["m2"]
        return obj


def calibration_table(y, p, bins=10) -> list[dict]:
    """Predicted vs observed win rate per probability bucket."""
    y = np.asarray(y)
    p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                        "predicted": round(float(p[m].mean()), 3),
                        "observed": round(float(y[m].mean()), 3)})
    return out
