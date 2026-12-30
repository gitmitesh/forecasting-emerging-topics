"""
Step 4d - Does the topic-universe filter leak the future? Size floor computed only from data up to each cutoff.

The topic list keeps topics with works_count >= 5,000 as of 2026, a total that includes papers published after the
2017-2023 cutoffs. This script adds a second filter that uses only information available at each cutoff: a topic
enters the panel at cutoff c only if its cumulative paper count over 2000..c reaches a floor. Everything else is
identical to Step 4c (same features, same label rule, same purged rolling-origin evaluation).

    baseline          no extra filter (reproduces Step 4 exactly)
    cumulative floor  1,000 / 2,500 / 5,000 papers over 2000..c

The filter can only remove topics from the current pool; it cannot add small topics that the 2026 list dropped.

Run:  python Step-4d-Universe-Floor.py
Writes: output/results/step4d_universe_floor.csv (per cutoff) and step4d_universe_floor_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_FILE = Path("output/time_series_features_groupby.csv")
PANEL_FILE = Path("output/temporal_panel.csv")
RESULTS_DIR = Path("output/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIRST_YEAR, LAST_YEAR, FIRST_CUTOFF = 2005, 2025, 2017
EPS = 1.0
N_BOOT = 500
SEED = 42

raw = pd.read_csv(DATA_FILE, usecols=["topic_id", "year", "papers_count", "oa_count", "intl_collab_count"])
CUM = raw.pivot(index="topic_id", columns="year", values="papers_count").sort_index(axis=1).fillna(0).cumsum(axis=1)   # papers 2000..year
raw = raw[raw["year"].between(FIRST_YEAR, LAST_YEAR)]


def to_wide(col):
    return raw.pivot(index="topic_id", columns="year", values=col).sort_index(axis=1)


wide = to_wide("papers_count")
oa_wide, ic_wide = to_wide("oa_count").reindex(wide.index), to_wide("intl_collab_count").reindex(wide.index)


def build_features(cutoff):
    w, oa, ic = (d.loc[:, d.columns <= cutoff].astype(float) for d in (wide, oa_wide, ic_wide))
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
    f = pd.DataFrame({
        "log_papers_c": np.log1p(p0), "log_papers_2y": np.log1p(last2),
        "growth_1y": g1, "growth_2y": g2, "growth_5y": g5, "acceleration": g1 - g1_prev,
        "recent_share_3of10": last3 / (last10 + EPS), "ratio_to_peak": p0 / (peak + EPS),
        "years_since_peak": years_since_peak, "growth_volatility": yearly_growth.std(axis=1),
    })

    def share(num, years):
        return num[years].sum(axis=1) / (w[years].sum(axis=1) + EPS)

    now, before = [c - 1, c], [c - 4, c - 3]
    f["oa_share_2y"] = share(oa, now)
    f["oa_share_change_3y"] = f["oa_share_2y"] - share(oa, before)
    f["collab_share_2y"] = share(ic, now)
    f["collab_share_change_3y"] = f["collab_share_2y"] - share(ic, before)
    f["papers_2y_mean"] = last2
    return f


FEATURE_CACHE = {c: build_features(c) for c in range(FIRST_CUTOFF, LAST_YEAR)}   # features do not depend on the label settings

RANK_FEATURES = ["growth_1y", "growth_2y", "growth_5y", "acceleration", "log_papers_c", "recent_share_3of10",
                 "oa_share_2y", "oa_share_change_3y", "collab_share_2y", "collab_share_change_3y"]
BASE_FEATURES = ["log_papers_c", "log_papers_2y", "growth_1y", "growth_2y", "growth_5y", "acceleration",
                 "recent_share_3of10", "ratio_to_peak", "years_since_peak", "growth_volatility",
                 "oa_share_2y", "oa_share_change_3y", "collab_share_2y", "collab_share_change_3y"]
CANDIDATES = BASE_FEATURES + [f"{c}_pct" for c in RANK_FEATURES if c not in ()]


def build_panel(horizon, top_share, min_growth, min_papers, min_cum=0):
    frames = []
    for c in range(FIRST_CUTOFF, LAST_YEAR - horizon + 1):
        f = FEATURE_CACHE[c]
        elig = f.index[(f["papers_2y_mean"] * 2 >= min_papers) & (CUM.reindex(f.index)[c] >= min_cum)]
        f = f.loc[elig].copy()
        past = wide.loc[elig, [c - 1, c]].mean(axis=1)
        future = wide.loc[elig, [c + k for k in range(1, horizon + 1)]].mean(axis=1)
        growth = (future - past) / (past + EPS)
        cut = max(growth.quantile(1 - top_share), min_growth)
        for col in RANK_FEATURES:
            f[f"{col}_pct"] = f[col].rank(pct=True)
        f = f.drop(columns=["papers_2y_mean"])
        f["future_growth"] = growth
        f["is_emerging"] = (growth >= cut).astype(int)
        f.insert(0, "cutoff", c)
        frames.append(f)
    return pd.concat(frames).reset_index().rename(columns={"index": "topic_id"})


def select_features(train, min_edge=0.02):
    y = train["is_emerging"].values
    keep = [f for f in CANDIDATES if abs(roc_auc_score(y, train[f].values) - 0.5) >= min_edge]
    return keep if len(keep) >= 3 else BASE_FEATURES


def fit(train):
    feats = select_features(train)
    X, y = train[feats].values, train["is_emerging"].values
    pos = max(y.sum(), 1)
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)),
        "xgboost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                 scale_pos_weight=(len(y) - pos) / pos, eval_metric="logloss", random_state=SEED, n_jobs=2),
    }
    for m in models.values():
        m.fit(X, y)
    return models, feats


def evaluate_variant(name, horizon, top_share, min_growth, min_papers, min_cum=0):
    panel = build_panel(horizon, top_share, min_growth, min_papers, min_cum)
    cutoffs = sorted(panel["cutoff"].unique())
    eval_cutoffs = [e for e in cutoffs if e - horizon >= cutoffs[0]]
    rows, last = [], None
    for e in eval_cutoffs:
        train = panel[panel["cutoff"] + horizon <= e]
        test = panel[panel["cutoff"] == e]
        assert train["cutoff"].max() + horizon <= e
        y = test["is_emerging"].values
        models, feats = fit(train)
        scores = {g: test[g].values for g in ("growth_1y", "growth_2y", "growth_5y")}
        scores["logreg"] = models["logreg"].predict_proba(test[feats].values)[:, 1]
        scores["xgboost"] = models["xgboost"].predict_proba(test[feats].values)[:, 1]
        for m, s in scores.items():
            rows.append({"variant": name, "cutoff": e, "method": m, "AP": average_precision_score(y, s)})
        rows.append({"variant": name, "cutoff": e, "method": "random", "AP": y.mean()})
        rows.append({"variant": name, "cutoff": e, "method": "_n_test", "AP": len(y)})
        rows.append({"variant": name, "cutoff": e, "method": "_n_pos", "AP": int(y.sum())})
        last = (y, scores)
    return panel, pd.DataFrame(rows), last


VARIANTS = [
    ("baseline (no cumulative floor)", 0),
    ("cumulative floor 1,000 papers", 1000),
    ("cumulative floor 2,500 papers", 2500),
    ("cumulative floor 5,000 papers", 5000),
]

all_rows, summary = [], []
for i, (name, mc) in enumerate(VARIANTS):
    h = 2
    panel, res, (y, scores) = evaluate_variant(name, 2, 0.10, 0.20, 100, mc)
    all_rows.append(res)
    if i == 0:      # the baseline variant must reproduce the saved panel and the saved Step 4 results
        saved = pd.read_csv(PANEL_FILE)
        m = panel.merge(saved[["topic_id", "cutoff", "is_emerging"]], on=["topic_id", "cutoff"], suffixes=("", "_saved"))
        assert len(m) == len(saved) == len(panel) and (m["is_emerging"] == m["is_emerging_saved"]).all(), "panel differs"
        ref = pd.read_csv(RESULTS_DIR / "step4_temporal_results.csv")
        for meth in ("xgboost", "logreg", "growth_1y", "growth_2y", "growth_5y"):
            for e in (2019, 2020, 2021, 2022, 2023):
                a = res[(res.method == meth) & (res.cutoff == e)]["AP"].iloc[0]
                b = ref[(ref.method == meth) & (ref.cutoff == e)]["AP"].iloc[0]
                assert abs(a - b) < 1e-9, (meth, e, a, b)
        print("PASS: baseline variant reproduces the saved panel and the Step 4 PR-AUC values exactly\n")

    ap = res[~res.method.str.startswith("_")].pivot(index="method", columns="cutoff", values="AP")
    mean = ap.mean(axis=1)
    rules = ["growth_1y", "growth_2y", "growth_5y"]
    best_rule = mean[rules].idxmax()
    wins = int((ap.loc["xgboost"] > ap.loc[rules].max()).sum())
    # paired bootstrap at the last evaluation cutoff: XGBoost minus the best rule at that cutoff
    last_best = max(rules, key=lambda g: average_precision_score(y, scores[g]))
    rng = np.random.default_rng(SEED)
    diffs = []
    while len(diffs) < N_BOOT:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() > 0:
            diffs.append(average_precision_score(y[idx], scores["xgboost"][idx]) - average_precision_score(y[idx], scores[last_best][idx]))
    n_pos = res[res.method == "_n_pos"]["AP"]
    summary.append({
        "variant": name, "eval_cutoffs": f"{ap.columns.min()}-{ap.columns.max()}", "n_cutoffs": ap.shape[1],
        "positives_per_cutoff": f"{int(n_pos.min())}-{int(n_pos.max())}",
        "prevalence_mean": ap.loc["random"].mean(), "topics_per_cutoff": f"{panel.groupby('cutoff').size().min()}-{panel.groupby('cutoff').size().max()}", "panel_rows": len(panel),
        "xgboost_mean": mean["xgboost"], "logreg_mean": mean["logreg"], f"best_rule": best_rule, "best_rule_mean": mean[best_rule],
        "xgb_minus_best_rule": mean["xgboost"] - mean[best_rule],
        "xgb_beats_all_rules_at": f"{wins} of {ap.shape[1]}",
        "last_cutoff": int(ap.columns.max()), "last_xgb": ap.loc["xgboost"].iloc[-1], "last_best_rule": last_best,
        "last_best_rule_ap": ap.loc[last_best].iloc[-1], "last_diff": np.mean(diffs),
        "last_diff_lo95": np.percentile(diffs, 2.5), "last_diff_hi95": np.percentile(diffs, 97.5),
    })
    s = summary[-1]
    print(f"{name:45s} cutoffs {s['eval_cutoffs']}  pos/cutoff {s['positives_per_cutoff']:>7s}  "
          f"XGB {s['xgboost_mean']:.3f}  LR {s['logreg_mean']:.3f}  best rule {best_rule} {s['best_rule_mean']:.3f}  "
          f"random {s['prevalence_mean']:.3f}  XGB wins {s['xgb_beats_all_rules_at']}  "
          f"last({s['last_cutoff']}) diff {s['last_diff']:+.3f} [{s['last_diff_lo95']:+.3f}, {s['last_diff_hi95']:+.3f}]")

pd.concat(all_rows).to_csv(RESULTS_DIR / "step4d_universe_floor.csv", index=False)
pd.DataFrame(summary).to_csv(RESULTS_DIR / "step4d_universe_floor_summary.csv", index=False)
print("\nSaved step4d_universe_floor.csv and step4d_universe_floor_summary.csv in", RESULTS_DIR.resolve())
