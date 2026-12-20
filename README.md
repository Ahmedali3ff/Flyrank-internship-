# Identifying Declining Content from Historical Search Signals

Can historical search, traffic, engagement and content-freshness signals tell you which pages are
trending down, so a human reviewer knows where to look first?

This is my FlyRank ML internship capstone: 30,000 anonymized content observations, one logistic
regression classifier, and a validation design that changes what the headline number means.

**[Read the paper](https://ahmedali3ff.github.io/Flyrank-internship-/)** ·
[capstone report](work/capstone_report.md) ·
[notebook](work/notebooks/capstone.ipynb)

![Random split vs client-grouped validation](work/figures/validation-gap.gif)

---

## The result

On a test set of **7 clients the model never saw during training** (6,163 observations), logistic
regression reached **0.8497 ROC-AUC** and **74.22% F1**, against **0.5000 ROC-AUC** for a
majority-class baseline.

The same model, same features, same seed scores **0.9124 ROC-AUC** under a random 80/20 split. That
gap is the point of the project: a random split lets the same client sit on both sides of the
split, so the model partly memorises client-level patterns and reports a number it could never
reproduce on a new client. Holding whole clients out costs **0.0627 ROC-AUC and 9.17 F1 points**,
and it is the number I would defend.

![ROC-AUC by validation design](work/figures/validation-gap.png)

## What I did

- **Target.** `is_declining_label = 1` when `trend_direction == "down"`, else `0`. That is
  **16,262 of 30,000 observations (54.21%)**, so the target is close to balanced and a
  majority-class baseline is a meaningful floor.

  ![Target distribution](work/figures/target-distribution.png)

- **Features.** **28 non-label-derived features** across search demand and competition, content
  characteristics, 90-day and last/previous-30-day traffic, engagement and freshness.
  `trend_direction` and `trend_pct` are excluded because they define the label; keeping them would
  be target leakage, not signal. `client_id` is used only for grouping.
- **Model.** Median imputation → standardisation → logistic regression (`max_iter=1000`,
  seed 42). Chosen for transparency: the coefficients are readable evidence, not a black box.
- **Validation.** `GroupShuffleSplit` on `client_id`, 20% test, seed 42 → **23,837 train / 6,163
  test observations, 25 / 7 clients, zero client overlap**. This is the primary evaluation.
- **Baseline.** Majority-class classifier on the same grouped test set.
- **Error analysis.** Confusion matrix, false-negative rate, and the standardised coefficients
  behind the predictions.

## Results

| Metric | Logistic regression | Majority baseline |
|---|---:|---:|
| ROC-AUC | **0.8497** | 0.5000 |
| Accuracy | **75.61%** | 51.09% |
| Precision | **80.71%** | 51.09% |
| Recall | 68.69% | 100.00% |
| F1 | **74.22%** | 67.63% |

![Metrics vs baseline](work/figures/results-by-metric.png)

The baseline's perfect recall is an artefact of predicting "declining" for every row, which is
exactly why precision, F1 and ROC-AUC are the metrics that matter here.

|  | Predicted not declining | Predicted declining |
|---|---:|---:|
| **Actually not declining** | 2,497 | 517 |
| **Actually declining** | 986 | 2,163 |

![Confusion matrix](work/figures/confusion-matrix.png)

**986 declining pages were missed and 517 were false alarms.** That false-negative count is the
reason this is framed as review prioritisation and not as a detection or alerting system.

## What the model leans on

![Top standardised coefficients](work/figures/model-signals.png)

Recent versus previous 30-day impressions dominate the standardised coefficients: a drop in
`impressions_last_30d` relative to `impressions_prev_30d` is the strongest pattern the model finds.
Clicks, sessions, pageviews and 90-day impressions follow at a much smaller scale.

Two honest caveats, both carried into the paper: these are **associations, not causes**, and the
recent-window features sit close in time to the label, so part of their power is proximity to the
labelling window rather than long-horizon forecasting.

## From a score to an action

A probability alone is not an action plan, so the capstone turns the model output into reason codes
a reviewer can act on:

| Signal | Review priority | Next check |
|---|---|---|
| Low search position | High | Search visibility and content/query alignment |
| Recent impression decline | High | Compare recent vs previous search exposure |
| Recent session decline | Medium/high | Inspect traffic changes and engagement |
| Stale content | Medium | Check factual freshness and update need |
| No recent impressions | Verification | Confirm the page still gets search exposure |

## Repo map

| Path | What it is |
|---|---|
| `work/notebooks/` | The assignment trail, week 1 → capstone. `capstone.ipynb` holds the full analysis. |
| `work/capstone_report.md` | The written capstone: question, method, results, limitations, recommendations. |
| `work/retrospective.md` | What changed in how I work, and what I would do differently. |
| `work/scripts/reproduce_capstone.py` | Re-runs the whole pipeline on the bundled CSV and writes the metrics. |
| `work/scripts/make_figures.py` | Renders every figure above from the committed results. |
| `work/results/` | `reproduction_check.json` (metrics) and `logistic_coefficients.json`. |
| `work/figures/` | The PNG/GIF charts embedded in this README. |
| `index.html` | The deployed paper (GitHub Pages). |
| `data/raw/` | The bundled anonymized sample: 30,000 rows, 44 columns, no client-identifying fields. |
| `notebooks/`, `docs/`, `outputs/` | FlyRank's starter material: first-win notebooks, the intern guides, reference outputs. |

### The assignment notebooks

| Week | Assignment | Notebook |
|---|---|---|
| 1 | Research question | [`w01_research_question`](work/notebooks/w01_research_question.ipynb) |
| 2 | ML task framing | [`w02_ml_task_framing`](work/notebooks/w02_ml_task_framing.ipynb) |
| 3 | Data contract + leakage check | [`w03_data_contract`](work/notebooks/w03_data_contract.ipynb) · [`w03_feature_leakage_check`](work/notebooks/w03_feature_leakage_check.ipynb) |
| 4 | Signal audit + baseline score | [`w04_signal_audit`](work/notebooks/w04_signal_audit.ipynb) · [`w04_baseline_score`](work/notebooks/w04_baseline_score.ipynb) |
| 5 | Model | [`w05_model`](work/notebooks/w05_model.ipynb) |
| 6 | Validation audit | [`w06_validation_audit`](work/notebooks/w06_validation_audit.ipynb) |
| 7 | Action playbook | [`w07_action_playbook`](work/notebooks/w07_action_playbook.ipynb) |
| 8 | Capstone | [`capstone`](work/notebooks/capstone.ipynb) |

## Run it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ahmedali3ff/Flyrank-internship-/blob/main/work/notebooks/capstone.ipynb?flush_cache=true)

Locally, from a fresh clone:

```bash
pip install -r requirements.txt
python work/scripts/reproduce_capstone.py   # metrics -> work/results/
python work/scripts/make_figures.py         # figures -> work/figures/
```

`reproduce_capstone.py` re-runs the pipeline and prints its numbers next to the ones recorded in
the notebook. On the bundled CSV it reproduces **0.8497 ROC-AUC** exactly; accuracy and F1 land
within 0.05 percentage points of the recorded run (75.58% vs 75.61%, 74.17% vs 74.22%) because
scikit-learn's solver changed between versions. Same split, same conclusion.

## Limitations

- **Seven held-out clients** is stronger than client overlap, but it is still a small sample of
  independent groups.
- **Recent-window features** are close in time to the label; predictive power partly reflects that.
- **986 false negatives** on the grouped test set. Not a monitoring system.
- **No causal claim.** These are measured associations with an observed label, not reasons pages
  decline.
- **No autonomous action.** The output supports human review priority; it does not justify
  deleting, rewriting or publishing anything automatically.

## Data & credit

Built on the **FlyRank ML Internship** dataset — anonymized search-performance data released for
this programme ([flyrank.ai](https://flyrank.ai)). The public slice carries no client names,
domains, URLs, titles or keywords; see [`DATA_USE.md`](DATA_USE.md). Every number here is
aggregate and directional.

The repository started as FlyRank's internship template. The analysis, figures and write-up in
`work/` are my own.
