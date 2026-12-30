"""
STEP 6: Forward ranking of topics for 2026-2027

What this does
--------------
Steps 3-5 evaluate the model at past cutoffs, where the outcome is already known. This script
applies the same method to the most recent cutoff (2025), where the outcome is NOT known yet:

    features at cutoff 2025 (years <= 2025)  ->  score = likelihood of being among the
                                                  fastest-growing topics in 2026-2027

Training uses every labelled cutoff whose label window has already ended by 2025
(cutoffs 2017-2023; the 2023 label uses 2024-2025). That is the same purging rule as Step 4
(train cutoff c needs c + HORIZON <= evaluation year).

Nothing here can be scored against reality until 2026 and 2027 counts exist. The ranking is a
forecast, not a result. Its reliability is only what Steps 4-5 measured at past cutoffs
(PR-AUC about 0.6 at cutoff 2023).

Inputs
------
output/time_series_features_groupby.csv   exact yearly counts (Step 2c)
output/temporal_panel.csv                 labelled training rows (Step 3)

Outputs
-------
output/results/step6_forward_ranking_2025.csv   one row per eligible topic, ranked

Usage (from this folder):  python Step-6-Forward-Ranking.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

DATA_FILE = Path("output/time_series_features_groupby.csv")
PANEL_FILE = Path("output/temporal_panel.csv")
RESULTS_DIR = Path("output/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / "step6_forward_ranking_2025.csv"

FIRST_YEAR, LAST_YEAR = 2005, 2025
FORWARD_CUTOFF = 2025
HORIZON = 2                      # must match Step 3
MIN_PAPERS_RECENT = 100          # must match Step 3
EPS = 1.0
SEEDS = [42, 43, 44, 45, 46]     # scores are averaged over these XGBoost seeds
TOP_N = 25

BASE_FEATURES = [
    "log_papers_c", "log_papers_2y", "growth_1y", "growth_2y", "growth_5y", "acceleration",
    "recent_share_3of10", "ratio_to_peak", "years_since_peak", "growth_volatility",
    "oa_share_2y", "oa_share_change_3y", "collab_share_2y", "collab_share_change_3y",
]
RANK_FEATURES = ["growth_1y", "growth_2y", "growth_5y", "acceleration", "log_papers_c", "recent_share_3of10",
                 "oa_share_2y", "oa_share_change_3y", "collab_share_2y", "collab_share_change_3y"]
LABEL_COLUMNS = {"is_emerging", "future_growth", "label_cut"}


# ---------------------------------------------------------------- data (same checks as Step 3)
raw = pd.read_csv(DATA_FILE, usecols=["topic_id", "topic_name", "subfield_name", "field_name", "year", "papers_count",
                                      "papers_count_source", "oa_count", "intl_collab_count", "oa_collab_source"])
assert (raw["papers_count_source"] == "exact_group_by").all()
assert (raw["oa_collab_source"] == "exact_group_by").all()
assert not raw.duplicated(["topic_id", "year"]).any()
assert (raw["oa_count"] <= raw["papers_count"]).all() and (raw["intl_collab_count"] <= raw["papers_count"]).all()

meta = raw.drop_duplicates("topic_id").set_index("topic_id")[["topic_name", "subfield_name", "field_name"]]


def to_wide(col):
    return (raw[raw["year"].between(FIRST_YEAR, LAST_YEAR)]
            .pivot(index="topic_id", columns="year", values=col).sort_index(axis=1))


wide = to_wide("papers_count")
oa_wide = to_wide("oa_count").reindex(wide.index)
ic_wide = to_wide("intl_collab_count").reindex(wide.index)
assert wide.notna().all().all() and oa_wide.notna().all().all() and ic_wide.notna().all().all()


# ---------------------------------------------------------------- features (identical to Step 3)
def build_features(wide_all, cutoff, oa_all, ic_all):
    """Features for every topic as of `cutoff`, using years <= cutoff only."""
    w = wide_all.loc[:, wide_all.columns <= cutoff].astype(float)
    oa = oa_all.loc[:, oa_all.columns <= cutoff].astype(float)
    ic = ic_all.loc[:, ic_all.columns <= cutoff].astype(float)
    c = cutoff

    p0, p1, p2 = w[c], w[c - 1], w[c - 2]
    last2 = w[[c - 1, c]].mean(axis=1)
    prev2 = w[[c - 3, c - 2]].mean(axis=1)
    last3 = w[[c - 2, c - 1, c]].sum(axis=1)
    last10 = w[[y for y in range(c - 9, c + 1)]].sum(axis=1)

    g1 = (p0 - p1) / (p1 + EPS)
    g1_prev = (p1 - p2) / (p2 + EPS)
    g2 = (last2 - prev2) / (prev2 + EPS)
    g5 = (p0 - w[c - 5]) / (w[c - 5] + EPS)

    window = w[[y for y in range(c - 9, c + 1)]]
    peak = window.max(axis=1)
    years_since_peak = (c - window.values.argmax(axis=1) - (c - 9)).astype(float)

    yearly_growth = pd.concat([(w[y] - w[y - 1]) / (w[y - 1] + EPS) for y in range(c - 4, c + 1)], axis=1)

    feats = pd.DataFrame({
        "log_papers_c": np.log1p(p0),
        "log_papers_2y": np.log1p(last2),
        "growth_1y": g1,
        "growth_2y": g2,
        "growth_5y": g5,
        "acceleration": g1 - g1_prev,
        "recent_share_3of10": last3 / (last10 + EPS),
        "ratio_to_peak": p0 / (peak + EPS),
        "years_since_peak": years_since_peak,
        "growth_volatility": yearly_growth.std(axis=1),
    })

    def share(num, years):
        return num[years].sum(axis=1) / (w[years].sum(axis=1) + EPS)

    now, before = [c - 1, c], [c - 4, c - 3]
    feats["oa_share_2y"] = share(oa, now)
    feats["oa_share_change_3y"] = feats["oa_share_2y"] - share(oa, before)
    feats["collab_share_2y"] = share(ic, now)
    feats["collab_share_change_3y"] = feats["collab_share_2y"] - share(ic, before)
    feats["papers_2y_mean"] = last2
    return feats


# ---------------------------------------------------------------- training rows (labelled, purged)
panel = pd.read_csv(PANEL_FILE)
train = panel[panel["cutoff"] + HORIZON <= FORWARD_CUTOFF]
assert train["cutoff"].max() + HORIZON <= FORWARD_CUTOFF          # every training label window has ended
pct_features = [c for c in panel.columns if c.endswith("_pct")]
candidates = BASE_FEATURES + pct_features
assert not (set(candidates) & LABEL_COLUMNS)                       # no label column can be an input


def select_features(df, min_edge=0.02):
    """Univariate AUC on the TRAINING rows only (same rule as Step 4)."""
    y = df["is_emerging"].values
    keep = [f for f in candidates if abs(roc_auc_score(y, df[f].values) - 0.5) >= min_edge]
    return keep if len(keep) >= 3 else BASE_FEATURES


# ---------------------------------------------------------------- features at the forward cutoff
fw = build_features(wide, FORWARD_CUTOFF, oa_wide, ic_wide)
eligible = fw.index[fw["papers_2y_mean"] * 2 >= MIN_PAPERS_RECENT]
fw = fw.loc[eligible].copy()
for col in RANK_FEATURES:
    fw[f"{col}_pct"] = fw[col].rank(pct=True)
assert not (set(fw.columns) & LABEL_COLUMNS)

feats = select_features(train)
missing = [f for f in feats if f not in fw.columns]
assert not missing, missing

X, y = train[feats].values, train["is_emerging"].values
pos = max(y.sum(), 1)
scores = []
for seed in SEEDS:
    m = XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=(len(y) - pos) / pos, eval_metric="logloss", random_state=seed, n_jobs=2,
    )
    m.fit(X, y)
    scores.append(m.predict_proba(fw[feats].values)[:, 1])
scores = np.array(scores)
fw["score_xgboost"] = scores.mean(axis=0)
fw["score_seed42"] = scores[0]

out = fw[["score_xgboost", "score_seed42", "growth_1y", "growth_2y", "growth_5y", "acceleration"]].copy()
out["papers_2024"] = wide.loc[out.index, 2024]
out["papers_2025"] = wide.loc[out.index, 2025]
out = out.join(meta).reset_index().rename(columns={"index": "topic_id"})
out = out.sort_values("score_xgboost", ascending=False).reset_index(drop=True)
out.insert(0, "rank", out.index + 1)
out["forecast_window"] = "2026-2027"
cols = ["rank", "topic_id", "topic_name", "subfield_name", "field_name", "score_xgboost", "score_seed42",
        "growth_1y", "growth_2y", "growth_5y", "acceleration", "papers_2024", "papers_2025", "forecast_window"]
out[cols].to_csv(OUT_FILE, index=False)

# ---------------------------------------------------------------- report
top = out.head(TOP_N)
overlap_seed = len(set(out.head(50)["topic_id"]) & set(out.sort_values("score_seed42", ascending=False).head(50)["topic_id"]))
overlap_rule = len(set(out.head(50)["topic_id"]) & set(out.sort_values("growth_1y", ascending=False).head(50)["topic_id"]))

print(f"Training rows: {len(train):,} (cutoffs {sorted(train['cutoff'].unique().tolist())}), "
      f"{int(y.sum())} emerging ({y.mean():.1%})")
print(f"Features selected ({len(feats)} of {len(candidates)}): {feats}")
print(f"Eligible topics at cutoff {FORWARD_CUTOFF}: {len(out):,}")
print(f"Top-50 overlap: seed-42 model vs 5-seed average = {overlap_seed}/50; "
      f"model vs growth_1y rule = {overlap_rule}/50")
print(f"Saved {OUT_FILE}")
print()
print(f"Top {TOP_N} topics by score (forecast window 2026-2027):")
show = top[["rank", "topic_name", "field_name", "score_xgboost", "growth_1y", "growth_2y", "papers_2025"]].copy()
show["topic_name"] = show["topic_name"].str.slice(0, 52)
print(show.round(3).to_string(index=False))
print()
print("Field counts in the top 50:")
print(out.head(50)["field_name"].value_counts().to_string())
