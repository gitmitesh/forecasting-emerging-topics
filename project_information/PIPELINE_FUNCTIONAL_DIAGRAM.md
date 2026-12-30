# Functional Diagram of the Research Files

How the files in `forecasting_emerging_topics` connect, from the OpenAlex download to the figures and tables of the paper. Each box shows the file name, what it does, and what it writes.

Paths are relative to `forecasting_emerging_topics`.

## 1. Overview

![Research pipeline: files run and what each one does](PIPELINE_FUNCTIONAL_DIAGRAM.png)

The picture shows the stages in order. The table below lists what each file reads and writes.

## 2. File reference

| File | Type | What it does | Reads | Writes |
|---|---|---|---|---|
| `Step-1-FetchTopics.py` | Data collection | Fetches Physical Sciences topics from the OpenAlex Topics endpoint, keeping topics with at least 5,000 works. Needs a free OpenAlex API key (`OPENALEX_API_KEY`) for paging | OpenAlex API | `output/topics_Physical_Sciences.csv` (1,543 topics) and a JSON copy of the list |
| `Step-2a-FetchPapers-Sampled.py` | Data collection | Downloads a sample of papers per topic and aggregates them by year. Optional. Processes all topics in one run and can be resumed. Needs `OPENALEX_API_KEY`. Source of the citation and author columns, which are biased and not used for modeling | `output/topics_Physical_Sciences.csv`, OpenAlex API | `output/time_series_features_triple_sorting_complete.csv` |
| `Step-2b-FetchPapers-Papercount.py` | Data collection | Asks OpenAlex to count papers per topic and year (`group_by=publication_year`). Resumable | `output/topics_Physical_Sciences.csv`, OpenAlex API | `output/paper_counts_by_year.csv` |
| `Step-2c-Build-Dataset.py` | Data cleaning | Run twice. First run puts exact paper counts into the dataset. Second run adds the exact open-access and collaboration counts and drops the 17 empty topics. No API calls | `time_series_features_triple_sorting_complete.csv`, `paper_counts_by_year.csv`, `other_counts_by_year.csv` | `output/time_series_features_groupby.csv`, `output/excluded_topics_groupby.csv` |
| `Step-2d-FetchPapers-Othercounts.py` | Data collection | Exact yearly open-access and international-collaboration counts per topic | Topic list from `time_series_features_groupby.csv`, OpenAlex API | `output/other_counts_by_year.csv` |
| `Step-3-Temporal-Panel.ipynb` | Panel and tests | Builds features at each cutoff and the 2-year-ahead label, applies the eligibility rule, runs four automated leakage tests | `time_series_features_groupby.csv` | `output/temporal_panel.csv` |
| `Step-4-Temporal-Evaluation.ipynb` | Main evaluation | Purged rolling-origin evaluation of XGBoost and logistic regression against growth rules and a random ranking, with bootstrap intervals | `temporal_panel.csv` | `output/results/step4_*.csv` |
| `Step-5-Forecast-Benchmark.ipynb` | Evaluation | Tests whether forecasts of paper counts beat repeating the last year, and whether forecast features help the classifier | `temporal_panel.csv`, `time_series_features_groupby.csv` | `output/results/step5_*.csv` |
| `Step-4b-Feature-Ablation.py` | Robustness | Refits the models on feature subsets to see how much rests on recent growth. Reproduces Step 4 exactly for the full set | `temporal_panel.csv` | `step4b_*.csv` |
| `Step-4c-Label-Sensitivity.py` | Robustness | Rebuilds the panel for nine variants of the label, eligibility rule and horizon and repeats the evaluation | `time_series_features_groupby.csv` | `step4c_*.csv` |
| `Step-4d-Universe-Floor.py` | Robustness | Adds a size floor computed only from data up to each cutoff, to test the 2026 works-count filter | `time_series_features_groupby.csv` | `step4d_*.csv` |
| `Step-6-Forward-Ranking.py` | Forecast | Trains on all labeled cutoffs and scores cutoff 2025 to rank topics for 2026-2027 | `temporal_panel.csv`, `time_series_features_groupby.csv` | `step6_forward_ranking_2025.csv` |
| `reporting/Make-Report-Assets.py` | Reporting | Draws the result figures and tables from saved results | `output/results/`, data files | `output/figures/fig*.png`, `report_tables.md` |
| `reporting/Make-Pipeline-Figure.py` | Reporting | Draws the pipeline diagram used as Figure 1 | none | `output/figures/fig0_pipeline.png` |
