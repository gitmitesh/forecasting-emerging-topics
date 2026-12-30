# Forecasting Emerging Research Topics Using OpenAlex

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25809641.svg)](https://doi.org/10.5281/zenodo.25809641)

Code, data and results for the study *Forecasting Emerging Research Topics Using OpenAlex: A Temporal Benchmark of Machine Learning and Bibliometric Growth Indicators*.

The study asks whether the research topics that will grow fastest over the next two years can be identified from information available today, and whether a learned model does this better than simple growth rules. It uses exact yearly paper counts from OpenAlex for 1,526 Physical Sciences topics (2000-2025).

## Main results

| Setting | PR-AUC |
|---|---|
| Random ranking (share of emerging topics) | 0.100 |
| Best growth rule at the final test cutoff (2023) | 0.505 |
| Logistic regression at 2023 | 0.520 |
| XGBoost at 2023 | 0.620 (95% interval 0.533-0.699) |
| XGBoost, mean over cutoffs 2019-2023 | 0.643 (best rule 0.565) |

A topic is labeled emerging if its growth over the next two years is in the top 10% of eligible topics, with a minimum growth of 0.20. Most of the model's skill comes from recent-growth features. Open-access, collaboration and forecast-derived features add no reliable gain, and the advantage over the growth rules holds under alternative label thresholds, horizons, eligibility rules and a topic-size floor computed at each cutoff. A forward ranking of 1,518 topics for 2026-2027 is included. It cannot be validated until those years are observed.

## Repository layout

```text
Step-1-FetchTopics.py                  topic list from the OpenAlex Topics endpoint
Step-2a-FetchPapers-Sampled.py         optional sampled download (columns not used in the models)
Step-2b-FetchPapers-Papercount.py      exact yearly paper counts per topic
Step-2c-Build-Dataset.py               builds the topic-year table (run twice, see below)
Step-2d-FetchPapers-Othercounts.py     exact yearly open-access and collaboration counts
Step-3-Temporal-Panel.ipynb            features, label, eligibility rule and leakage tests
Step-4-Temporal-Evaluation.ipynb       purged rolling-origin evaluation of the models
Step-4b-Feature-Ablation.py            feature-group ablation
Step-4c-Label-Sensitivity.py           sensitivity to label, horizon and eligibility rule
Step-4d-Universe-Floor.py              topic-size floor computed from data up to each cutoff
Step-5-Forecast-Benchmark.ipynb        forecasts of paper counts versus the naive forecast
Step-6-Forward-Ranking.py              forward ranking of topics for 2026-2027
reporting/                             figures and tables for the paper
  Make-Report-Assets.py                result figures and tables from the saved results
  Make-Pipeline-Figure.py              pipeline figure
requirements.txt                       pinned package versions
LICENSE                                MIT license for the code
project_information/                   pipeline diagram and notes
output/                                data, results and figures (see below)
```

A diagram of how the files connect is in [project_information/PIPELINE_FUNCTIONAL_DIAGRAM.md](project_information/PIPELINE_FUNCTIONAL_DIAGRAM.md).

### Contents of `output/`

| File or folder | Description |
|---|---|
| `topics_Physical_Sciences.csv` | The 1,543 Physical Sciences topics with at least 5,000 works |
| `paper_counts_by_year.csv` | Exact yearly paper counts per topic |
| `other_counts_by_year.csv` | Exact yearly open-access and international-collaboration counts |
| `time_series_features_groupby.csv` | Final topic-year table: 39,676 rows, 1,526 topics, 2000-2025 |
| `excluded_topics_groupby.csv` | The 17 topics with no works at retrieval, excluded from the table |
| `temporal_panel.csv` | Model panel: 10,619 rows, 1,520 topics, cutoffs 2017-2023 |
| `results/` | All result tables (`step4_*` to `step6_*`), including the full forward ranking `step6_forward_ranking_2025.csv` |
| `results_counts_only/` | Results with open-access and collaboration features removed, used for the ablation table |
| `figures/` | Figures used in the paper |
| `time_series_features_triple_sorting_complete.csv` | Sampled topic-year table from the optional Step 2a. Step 2c replaces its paper counts with the exact counts and adds the open-access and collaboration counts |

## Setup

Python 3.11. The pinned versions in `requirements.txt` are those used to produce the saved results.

```text
git clone https://github.com/gitmitesh/forecasting-emerging-topics.git
cd forecasting-emerging-topics
python -m venv .venv
```

Activate the environment:

```text
# Windows (PowerShell)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Then install the packages:

```text
pip install -r requirements.txt
```

The notebooks need a Jupyter-compatible environment such as VS Code or JupyterLab with the `ipykernel` kernel installed above.

All paths are relative, so run every script and notebook from this folder.

## Reproducing the results

With the data files in `output/`, no OpenAlex access is needed. Run the steps below in order.

| Step | Command | Writes |
|---|---|---|
| 3 | run `Step-3-Temporal-Panel.ipynb` | `output/temporal_panel.csv` |
| 4 | run `Step-4-Temporal-Evaluation.ipynb` | `output/results/step4_*.csv` |
| 5 | run `Step-5-Forecast-Benchmark.ipynb` | `output/results/step5_*.csv` |
| 4b | `python Step-4b-Feature-Ablation.py` | `output/results/step4b_*.csv` |
| 4c | `python Step-4c-Label-Sensitivity.py` | `output/results/step4c_*.csv` |
| 4d | `python Step-4d-Universe-Floor.py` | `output/results/step4d_*.csv` |
| 6 | `python Step-6-Forward-Ranking.py` | `output/results/step6_forward_ranking_2025.csv` |
| figures | `python reporting/Make-Report-Assets.py` | `output/figures/` (fig1-fig7, `report_tables.md`) |
| pipeline figure | `python reporting/Make-Pipeline-Figure.py` | `output/figures/fig0_pipeline.png` |

Notes:

- Steps 4b, 4c and 4d rebuild the baseline and stop with an error unless it matches the saved Step 4 values exactly.
- Setting `USE_OA_COLLAB = False` in Steps 4 and 5 writes the paper-count-only results to `output/results_counts_only/`.
- Random seed 42 is used for the evaluation, ablation, sensitivity and benchmark steps. The forward ranking (Step 6) averages XGBoost predictions across five fixed seeds: 42, 43, 44, 45 and 46.

### Rebuilding the data from OpenAlex

The data steps need internet access and are limited by the daily OpenAlex request budget, which resets at midnight UTC. Steps 2b and 2d can be resumed. Set the optional environment variable `OPENALEX_EMAIL` to send a contact address with requests (the OpenAlex polite pool). No address is stored in the code.

Steps 1 and 2a page through results with a cursor, which OpenAlex allows only with a free API key (copy yours from <https://openalex.org/settings/api-key>). Set it as an environment variable before running them. The key is sent in a request header and is never stored in the code or written to the output files. Do not commit it.

```text
# Windows (PowerShell)
$env:OPENALEX_API_KEY = "your-key"

# macOS / Linux
export OPENALEX_API_KEY="your-key"
```

1. `python Step-1-FetchTopics.py`
2. `python Step-2b-FetchPapers-Papercount.py`
3. `python Step-2c-Build-Dataset.py` (first run, creates the topic list used by Step 2d)
4. `python Step-2d-FetchPapers-Othercounts.py`
5. `python Step-2c-Build-Dataset.py` (second run, adds the open-access and collaboration counts)

Step 2a is optional. Its columns (citations, authors, institutions, countries) come from a biased sample and are not used in any model. It reads `output/topics_Physical_Sciences.csv`, processes all topics in one run and can be resumed. Its result file is `output/time_series_features_triple_sorting_complete.csv`, which Step 2c reads.

OpenAlex is not versioned, so a new retrieval will give somewhat different counts because of late indexing and taxonomy revisions. The files in `output/` are the data on which the reported results are based: topic list retrieved in April 2026, paper counts on 21-22 November 2026, and open-access and collaboration counts on 25 November 2026.

## Data source

Topic metadata and counts come from the [OpenAlex](https://openalex.org) API, which is released under the CC0 license.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The data in `output/` is derived from OpenAlex, which is released under CC0.

## Citation

If you use this code or data, please cite the repository:

```bibtex
@misc{singh2026forecasting,
  author = {Singh, Mitesh},
  title  = {Forecasting Emerging Research Topics Using OpenAlex: Code, Data and Results},
  year   = {2026},
  doi    = {10.5281/zenodo.25809641},
  url    = {https://github.com/gitmitesh/forecasting-emerging-topics}
}
```

## Author

Mitesh Singh, Data Scientist and Independent Researcher, Novi, Michigan, USA.
- [ORCID](https://orcid.org/0009-0008-6042-9059)
- [GitHub Profile](https://github.com/gitmitesh)
