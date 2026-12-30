"""
Builds the figures and tables used in the paper from files already on disk.
No API calls and no model training: it only reads saved results.

Outputs
-------
output/figures/fig*.png        report figures
output/figures/report_tables.md  markdown tables (topic universe, forward ranking)

Usage (from the project folder):  python reporting/Make-Report-Assets.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("output/results")
R0 = Path("output/results_counts_only")
FIG = Path("output/figures")
FIG.mkdir(parents=True, exist_ok=True)

COL = {"random": "#999999", "persistence": "#bc6c25", "growth_1y": "#a8dadc", "growth_2y": "#457b9d",
       "growth_5y": "#1d3557", "logreg": "#2a9d8f", "xgboost": "#e63946"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("saved", FIG / name)


# ---------------------------------------------------------------- fig 1: PR-AUC by cutoff
res = pd.read_csv(R / "step4_temporal_results.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for m in ["random", "persistence", "growth_1y", "growth_2y", "growth_5y", "logreg", "xgboost"]:
    d = res[res["method"] == m].sort_values("cutoff")
    ax.plot(d["cutoff"], d["AP"], marker="o", label=m, color=COL[m], lw=2.4 if m in ("xgboost", "logreg") else 1.3,
            ls="--" if m == "random" else "-")
ax.set_xticks(sorted(res["cutoff"].unique()))
ax.set_xlabel("evaluation cutoff (label = the following two years)")
ax.set_ylabel("PR-AUC (average precision)")
ax.set_title("PR-AUC by evaluation cutoff")
ax.legend(fontsize=8, ncol=2, frameon=False)
save(fig, "fig1_prauc_by_cutoff.png")

# ---------------------------------------------------------------- fig 2: final test with intervals
ci = pd.read_csv(R / "step4_final_test_ap_ci.csv", index_col=0)
order = ["persistence", "growth_2y", "growth_5y", "growth_1y", "logreg", "xgboost"]
ci = ci.loc[order]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
y = np.arange(len(ci))
ax.barh(y, ci["AP"], xerr=[ci["AP"] - ci["lo95"], ci["hi95"] - ci["AP"]], color=[COL[m] for m in ci.index],
        error_kw={"lw": 1.2, "capsize": 3})
prev = res[(res["cutoff"] == 2023) & (res["method"] == "random")]["AP"].iloc[0]
ax.axvline(prev, color="k", ls="--", lw=1, label=f"random ({prev:.2f})")
ax.set_yticks(y)
ax.set_yticklabels(ci.index)
ax.set_xlabel("PR-AUC at the final test cutoff 2023 (bars show 95% bootstrap interval)")
ax.set_title("Final test cutoff 2023")
ax.legend(frameon=False)
save(fig, "fig2_final_test_2023.png")

# ---------------------------------------------------------------- fig 3: feature importance
imp = pd.read_csv(R / "step4_feature_importance.csv", index_col=0).sort_values("xgb_gain_share").tail(12)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.barh(imp.index, imp["xgb_gain_share"], color="#2a6f97")
ax.set_xlabel("share of XGBoost gain (2023 test model)")
ax.set_title("Largest feature importances")
save(fig, "fig3_feature_importance.png")

# ---------------------------------------------------------------- fig 4: OA/collab ablation
with_oa = res[res["method"] == "xgboost"].set_index("cutoff")["AP"]
without = pd.read_csv(R0 / "step4_temporal_results.csv")
without = without[without["method"] == "xgboost"].set_index("cutoff")["AP"]
x = np.arange(len(with_oa))
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.bar(x - 0.2, without.reindex(with_oa.index), 0.4, label="paper counts only", color="#a8dadc")
ax.bar(x + 0.2, with_oa, 0.4, label="with open-access / collaboration", color="#e63946")
ax.set_xticks(x)
ax.set_xticklabels(with_oa.index)
ax.set_xlabel("evaluation cutoff")
ax.set_ylabel("XGBoost PR-AUC")
ax.set_title("Effect of open-access and collaboration features")
ax.legend(frameon=False, fontsize=8)
save(fig, "fig4_oa_collab_ablation.png")

# ---------------------------------------------------------------- fig 5: forecast skill
acc = pd.read_csv(R / "step5_forecast_accuracy.csv")
acc = acc[(acc["horizon"] == 2) & (acc["method"] != "naive")]
fc_col = {"mean3": "#a8dadc", "drift5": "#e63946", "logtrend5": "#457b9d", "damped": "#2a9d8f"}
fig, ax = plt.subplots(figsize=(7.5, 4.0))
for m, c in fc_col.items():
    d = acc[acc["method"] == m].sort_values("cutoff")
    ax.plot(d["cutoff"], d["skill_MALE"], marker="o", label=m, color=c)
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("cutoff")
ax.set_ylabel("skill versus naive (log error)")
ax.set_title("Count forecasts versus repeating the last year (2 years ahead)\nabove 0 = better than naive")
ax.legend(frameon=False, fontsize=8)
save(fig, "fig5_forecast_skill.png")

# ---------------------------------------------------------------- fig 6: panel size and positives
panel = pd.read_csv("output/temporal_panel.csv", usecols=["cutoff", "is_emerging"])
s = panel.groupby("cutoff")["is_emerging"].agg(["size", "sum"])
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.bar(s.index.astype(str), s["sum"], color="#2a6f97")
for i, (c, row) in enumerate(s.iterrows()):
    ax.text(i, row["sum"] + 2, f"{row['sum'] / row['size']:.1%}", ha="center", fontsize=8)
ax.set_xlabel("cutoff")
ax.set_ylabel("emerging topics")
ax.set_title("Emerging topics per cutoff (share of eligible topics above each bar)")
save(fig, "fig6_emerging_per_cutoff.png")

# ---------------------------------------------------------------- fig 7: forward ranking
fwd_file = R / "step6_forward_ranking_2025.csv"
if fwd_file.exists():
    fwd = pd.read_csv(fwd_file).head(20).iloc[::-1]
    field_col = {f: c for f, c in zip(sorted(fwd["field_name"].unique()),
                                      ["#e63946", "#2a9d8f", "#457b9d", "#bc6c25", "#6a994e", "#8d6a9f"])}
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.barh(fwd["topic_name"].str.slice(0, 48), fwd["score_xgboost"], color=[field_col[f] for f in fwd["field_name"]])
    ax.set_xlim(fwd["score_xgboost"].min() - 0.03, 1.0)
    ax.set_xlabel("model score (ranking score, not a calibrated probability)")
    ax.set_title("Top 20 topics for 2026-2027 (features as of 2025)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in field_col.values()]
    ax.legend(handles, field_col.keys(), fontsize=7, frameon=False, loc="lower right")
    save(fig, "fig7_forward_top20.png")

# ---------------------------------------------------------------- tables (markdown)
topics = pd.read_csv("output/topics_Physical_Sciences.csv")
ts = pd.read_csv("output/time_series_features_groupby.csv", usecols=["topic_id", "field_name", "year", "papers_count"])
final_topics = ts.drop_duplicates("topic_id")[["topic_id", "field_name"]]
in_panel = set(pd.read_csv("output/temporal_panel.csv", usecols=["topic_id"])["topic_id"])
final_topics = final_topics.assign(in_panel=final_topics["topic_id"].isin(in_panel))
papers = ts.groupby("field_name")["papers_count"].sum()

f = topics.groupby("field_name").agg(topics_file=("id", "size"), works=("works_count", "sum"), cites=("cited_by_count", "sum"))
f["topics_final"] = final_topics.groupby("field_name").size()
f["topics_panel"] = final_topics.groupby("field_name")["in_panel"].sum()
f["papers_filtered"] = papers
f = f.fillna(0).astype(int).sort_values("topics_file", ascending=False)
tot = f.sum()

lines = []
lines.append("| Field | Topics in topic file | Topics in final dataset | Topics in panel | Works (Topics endpoint) | Filtered papers 2000-2025 (exact) |")
lines.append("|:--|--:|--:|--:|--:|--:|")
for name, r in f.iterrows():
    lines.append(f"| {name} | {r.topics_file:,} | {r.topics_final:,} | {r.topics_panel:,} | {r.works:,} | {r.papers_filtered:,} |")
lines.append(f"| **Total** | **{tot.topics_file:,}** | **{tot.topics_final:,}** | **{tot.topics_panel:,}** | **{tot.works:,}** | **{tot.papers_filtered:,}** |")
field_table = "\n".join(lines)

top20 = topics.sort_values(["works_count", "cited_by_count"], ascending=False).head(20)
lines = ["| Topic | Field | Works (Topics endpoint) | Cited by |", "|:--|:--|--:|--:|"]
for _, r in top20.iterrows():
    lines.append(f"| {r.display_name} | {r.field_name} | {r.works_count:,} | {r.cited_by_count:,} |")
top20_table = "\n".join(lines)

fwd_table = ""
if fwd_file.exists():
    fw = pd.read_csv(fwd_file).head(25)
    lines = ["| Rank | Topic | Field | Score | Growth 1y | Growth 2y | Papers 2025 |", "|--:|:--|:--|--:|--:|--:|--:|"]
    for _, r in fw.iterrows():
        lines.append(f"| {r['rank']} | {r.topic_name} | {r.field_name} | {r.score_xgboost:.3f} | {r.growth_1y:.2f} | {r.growth_2y:.2f} | {r.papers_2025:,} |")
    fwd_table = "\n".join(lines)

(FIG / "report_tables.md").write_text(
    "## FIELD TABLE\n\n" + field_table + "\n\n## TOP20\n\n" + top20_table + "\n\n## FORWARD\n\n" + fwd_table + "\n"
    + f"\n## NOTES\n\nTopics in file: {len(topics)}; works_count min: {topics['works_count'].min()}\n",
    encoding="utf-8",
)
print("saved", FIG / "report_tables.md")
