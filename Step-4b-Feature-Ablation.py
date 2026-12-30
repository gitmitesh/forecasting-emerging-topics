"""
Step 4b - Feature-group ablation.

Question: does XGBoost learn anything beyond "recent growth"?

Uses the same temporal panel, purged rolling-origin split, feature selection, models and seeds as
Step-4-Temporal-Evaluation.ipynb. Only the candidate feature set changes. The "full" set must reproduce
the Step 4 PR-AUC values (Table 5), which is checked at the end.

Feature sets
  full         all 24 candidate features (the Step 4 setting)
  growth_only  growth_1y, growth_2y, growth_5y, acceleration and their within-cutoff ranks
  no_growth    full set minus every growth feature (growth_*, acceleration, growth_volatility and their ranks).
               Still contains trajectory-shape features (recent_share_3of10, ratio_to_peak, years_since_peak).
  size_oa_collab  only log_papers_c, log_papers_2y, open-access and collaboration features and ranks.
               Contains no trajectory information at all.

Run:  python Step-4b-Feature-Ablation.py
Writes: output/results/step4b_feature_ablation.csv and step4b_final_test_paired.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PANEL_FILE = Path("output/temporal_panel.csv")
RESULTS_DIR = Path("output/results")
HORIZON = 2
EVAL_CUTOFFS = [2019, 2020, 2021, 2022, 2023]
FINAL_TEST = 2023
N_BOOT = 500
SEED = 42

BASE = [
    "log_papers_c", "log_papers_2y", "growth_1y", "growth_2y", "growth_5y", "acceleration",
    "recent_share_3of10", "ratio_to_peak", "years_since_peak", "growth_volatility",
    "oa_share_2y", "oa_share_change_3y", "collab_share_2y", "collab_share_change_3y",
]
panel = pd.read_csv(PANEL_FILE)
PCT = [c for c in panel.columns if c.endswith("_pct")]
FULL = BASE + PCT

GROWTH_BASE = ["growth_1y", "growth_2y", "growth_5y", "acceleration"]
GROWTH_ALL = set(GROWTH_BASE + ["growth_volatility"] + [f"{g}_pct" for g in GROWTH_BASE + ["growth_volatility"]])
SIZE_OA_COLLAB = [c for c in FULL if c.split("_pct")[0] in {
    "log_papers_c", "log_papers_2y", "oa_share_2y", "oa_share_change_3y", "collab_share_2y", "collab_share_change_3y"}]

FEATURE_SETS = {
    "full": FULL,
    "growth_only": [c for c in FULL if c in set(GROWTH_BASE) | {f"{g}_pct" for g in GROWTH_BASE}],
    "no_growth": [c for c in FULL if c not in GROWTH_ALL],
    "size_oa_collab": SIZE_OA_COLLAB,
}
for k, v in FEATURE_SETS.items():
    print(f"{k:15s} {len(v):2d} candidates: {v}")
print()


def temporal_split(e):
    train = panel[panel["cutoff"] + HORIZON <= e]
    test = panel[panel["cutoff"] == e]
    assert len(train) > 0 and len(test) > 0
    assert train["cutoff"].max() + HORIZON <= e
    return train, test


def select_features(train, candidates, min_edge=0.02):
    y = train["is_emerging"].values
    keep = [f for f in candidates if abs(roc_auc_score(y, train[f].values) - 0.5) >= min_edge]
    return keep if len(keep) >= 3 else candidates[: max(3, min(len(candidates), 3))]


def fit(train, candidates):
    feats = select_features(train, candidates)
    X, y = train[feats].values, train["is_emerging"].values
    pos = max(y.sum(), 1)
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=(len(y) - pos) / pos, eval_metric="logloss", random_state=SEED, n_jobs=2),
    }
    for m in models.values():
        m.fit(X, y)
    return models, feats


rows, final_scores = [], {}
for e in EVAL_CUTOFFS:
    train, test = temporal_split(e)
    y = test["is_emerging"].values
    for set_name, cands in FEATURE_SETS.items():
        models, feats = fit(train, cands)
        for mname, m in models.items():
            s = m.predict_proba(test[feats].values)[:, 1]
            rows.append({"cutoff": e, "feature_set": set_name, "model": mname, "n_features_used": len(feats),
                         "AP": average_precision_score(y, s), "ROC_AUC": roc_auc_score(y, s)})
            if e == FINAL_TEST:
                final_scores[(set_name, mname)] = s
    for g in ("growth_1y", "growth_2y", "growth_5y"):
        rows.append({"cutoff": e, "feature_set": "rule", "model": g, "n_features_used": 1,
                     "AP": average_precision_score(y, test[g].values), "ROC_AUC": roc_auc_score(y, test[g].values)})
    rows.append({"cutoff": e, "feature_set": "rule", "model": "random", "n_features_used": 0,
                 "AP": y.mean(), "ROC_AUC": 0.5})

res = pd.DataFrame(rows)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
res.to_csv(RESULTS_DIR / "step4b_feature_ablation.csv", index=False)

res["label"] = res["feature_set"] + " / " + res["model"]
tab = res.pivot(index="label", columns="cutoff", values="AP")
tab["mean"] = tab.mean(axis=1)
order = [f"{s} / {m}" for m in ("xgboost", "logreg") for s in FEATURE_SETS] + [
    "rule / growth_1y", "rule / growth_2y", "rule / growth_5y", "rule / random"]
print("PR-AUC by evaluation cutoff")
print(tab.loc[order].round(3).to_string())
print()

# Sanity: the full set must reproduce Step 4 (Table 5)
ref = pd.read_csv(RESULTS_DIR / "step4_temporal_results.csv")
for mname, ref_name in (("xgboost", "xgboost"), ("logreg", "logreg")):
    for e in EVAL_CUTOFFS:
        a = res[(res.feature_set == "full") & (res.model == mname) & (res.cutoff == e)]["AP"].iloc[0]
        b = ref[(ref.method == ref_name) & (ref.cutoff == e)]["AP"].iloc[0]
        assert abs(a - b) < 1e-6, (mname, e, a, b)
print("PASS: the full feature set reproduces the Step 4 results exactly")
print()

# Paired bootstrap at the final test cutoff
_, test = temporal_split(FINAL_TEST)
y = test["is_emerging"].values
rng = np.random.default_rng(SEED)
idxs = []
while len(idxs) < N_BOOT:
    idx = rng.integers(0, len(y), len(y))
    if y[idx].sum() > 0:
        idxs.append(idx)
series = dict(final_scores)
for g in ("growth_1y", "growth_2y", "growth_5y"):
    series[("rule", g)] = test[g].values
boot = {k: np.array([average_precision_score(y[i], s[i]) for i in idxs]) for k, s in series.items()}

out = []
def paired(a, b):
    d = boot[a] - boot[b]
    out.append({"a": "/".join(a), "b": "/".join(b),
                "ap_a": average_precision_score(y, series[a]), "ap_b": average_precision_score(y, series[b]),
                "diff_mean": d.mean(), "lo95": np.percentile(d, 2.5), "hi95": np.percentile(d, 97.5),
                "a_better_share": (d > 0).mean()})

print(f"Final test cutoff {FINAL_TEST}: AP and 95% bootstrap interval")
for k in series:
    print(f"  {'/'.join(k):28s} {average_precision_score(y, series[k]):.3f}  [{np.percentile(boot[k], 2.5):.3f}, {np.percentile(boot[k], 97.5):.3f}]")
print()
for s in ("growth_only", "no_growth", "size_oa_collab"):
    paired(("full", "xgboost"), (s, "xgboost"))
paired(("growth_only", "xgboost"), ("rule", "growth_1y"))
paired(("no_growth", "xgboost"), ("rule", "growth_1y"))
paired(("growth_only", "logreg"), ("rule", "growth_1y"))
paired(("full", "xgboost"), ("rule", "growth_1y"))
pr = pd.DataFrame(out)
pr.to_csv(RESULTS_DIR / "step4b_final_test_paired.csv", index=False)
print("Paired bootstrap differences at 2023 (a minus b)")
print(pr.round(3).to_string(index=False))
