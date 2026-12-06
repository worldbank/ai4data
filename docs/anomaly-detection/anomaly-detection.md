# Anomaly Detection in Development Data

Timeseries development indicators—GDP growth rates, poverty headcounts, child mortality, school enrollment—carry the weight of policy decisions and resource allocation across hundreds of countries and decades. When these series exhibit anomalies, whether abrupt reversals, implausible gaps, or sudden discontinuities, the consequences of misinterpretation are real: misinformed budgets, misaligned programs, and eroded trust in data systems.

This section covers **detection** and **explanation** of anomalies in timeseries indicator data. The package prepares the series and flags unusual values with several statistical and machine-learning methods ([Detection](detection.md)), or reads the scores of the organization's own detector. It then applies **LLM elicitation** to the flagged values to produce structured explanations, with a classification, evidence citations, and a confidence score, that support human review and data quality assurance.

---

## Background: The Scale of the Problem

The World Bank's World Development Indicators (WDI) database contains over 1,400 indicators spanning 217 economies, some with annual records going back to the 1960s. The Corporate Scorecard adds its own series. Across this breadth of data, statistical anomaly detectors flag thousands of data points per review cycle as potential outliers.

The deeper challenge is **explanation**. Identifying that a value is statistically unusual is the beginning of a quality assurance workflow. The critical question is: *why* did this happen? Is it a data entry error, a major external event (conflict, pandemic, economic shock), a legitimate methodological revision (rebasing, new census), or something else entirely?

Answering that question historically required a domain expert with institutional knowledge about the specific country, indicator, and time period. At the scale of thousands of anomalies across hundreds of indicators and countries, that approach does not scale. This program automates the first pass—systematically generating structured hypotheses about causes that reviewers can validate or reject.

---

## Detection vs. Explanation

This pipeline has two distinct phases:

**Detection** flags data points that deviate from expected patterns. `ai4data.anomaly.detection` rebuilds the workflow of the World Bank's `macroanomaly` R package: it fills gaps, imputes missing values, removes the trend, and runs a z-score rule, Tukey fences, a Hampel filter, CAPA, and an isolation forest. Teams with their own detector can instead pass its scores to the adapter. Detection produces a score for each data point (`anomaly_score`) and the number of methods that agree (`outlier_count`). It says: *this value is unusual relative to its series*.

**Explanation** uses LLMs to classify the cause of flagged anomalies and provide evidence. It says: *this value is probably unusual because of X, based on evidence Y*. The explanation is structured—classification, confidence, evidence source, verifiability—so it can be reviewed, audited, and exported.

The two phases share one format. The output of `detect_anomalies` is the canonical long-format table that the explanation pipeline reads, so a detected series goes to explanation without an adapter. The phases are also decoupled: the pipeline accepts anomaly scores from any detection system, provided the data is in canonical format, so teams can use their own algorithms and still use the LLM explanation layer.

---

## End-to-End Workflow

```
Raw Indicator Data (wide CSV, scorecard, or custom format)
        │
        ▼
[1] Detection (ai4data.anomaly.detection, or the organization's own detector)
        │  anomaly_score per (indicator, geography, year)
        ▼
[2] Adapter (only for scores from outside: ScorecardWideAdapter or ConfigurableAdapter)
        │  canonical long-format DataFrame
        ▼
[3] Context Extraction (extract_anomaly_contexts)
        │  per-anomaly context: timeseries snippet + indicator def + geography
        ▼
[4] LLM Elicitation (batch_builder → batch_runner → output_parser)
        │  structured JSON: classification, confidence, evidence, explanation
        ▼
[5] Judge / Arbiter (optional, for multi-model runs)
        │  harmonized single classification per anomaly
        ▼
[6] Review Export (export_for_review)
        │  JSON review payload for the web app
        ▼
[7] Human Review (FastAPI web app)
        │  approve / reject / suggest correction
        ▼
[8] Feedback Export (CSV)
        │  audit trail, retraining data, coverage metrics
```

---

## Quick Start

```python
from ai4data.anomaly.detection import detect_anomalies
from ai4data.anomaly.explanation import run_batch

# Step 1: Detect. df has one row per indicator, geography, and year; mapping="auto" guesses the columns.
result = detect_anomalies(df, mapping="auto")
print(result.summary())

# Step 2: Build the batch file for the series flagged by at least three methods (OpenAI, Gemini, or Anthropic)
path, count = result.build_explanation_batch("batch_input.jsonl", provider="openai", min_outlier_count=3)
run_batch("openai", path, "batch_output.jsonl", poll_interval=60)

# Step 3: Parse responses into a DataFrame of explanations
anomalies_df = result.parse_explanations("batch_output.jsonl", "openai", batch_path=path)

# Step 4: Export for human review, with the series around each anomaly
result.export_for_review(anomalies_df, "review.json")
```

Scores from a detector outside the package go in through the adapter instead:

```python
from ai4data.anomaly.explanation import ScorecardWideAdapter, build_batch_file

canonical_df = ScorecardWideAdapter().load("scorecard_wide.csv", "anomaly_scores.csv")
# shortlist, name maps, and source_df as in the notebook, then build_batch_file(...) as above
```

`build_batch_file` extracts the context of each series with `extract_anomaly_contexts` and writes one request per series, plus a sidecar file that maps the request ids back to the series. `run_batch` submits the file, polls until the batch completes, and downloads the output; `submit_batch`, `wait_for_batch`, and `download_batch_output` are the same steps as separate calls.

Then start the review application:

```bash
uv run python -m apps.anomaly_review review.json feedback.json
# Navigate to http://localhost:8000
```

See the [methodology handbook](../anomaly/explanation/index.md) and the [step-by-step notebook](../notebooks/data-anomaly/timeseries-anomaly-explanation-with-llms.md) for the full pipeline with all options.

---

## Contents

- [Detection](detection.md) — Prepare series, run the methods, read the result, and hand it to explanation
- [Anomaly Explanation Methodology Handbook](../anomaly/explanation/index.md) — Full methodology: non-technical summary, motivation, pipeline, schema, and review process
- [Motivation: Why LLM Elicitation](../anomaly/explanation/motivation.md) — The problem, why LLMs, and the elicitation design choice
- [Elicitation Pipeline](../anomaly/explanation/elicitation-pipeline.md) — Detailed pipeline, schema reference, code examples
- [Reviewer Feedback System](feedback-system.md) — Collecting and using reviewer feedback
- [Cookbook: Detecting and Explaining Anomalies in Indicator Data](/cookbook/anomaly-detection-and-explanation/) — Recipes for a team, from preparation to review
- [Anomaly Detection Suite notebook](../notebooks/data-anomaly/anomaly-detection-suite.md) — Animated walkthrough of detection and the hand-over to explanation
- [Timeseries Anomaly Explanation with LLMs](../notebooks/data-anomaly/timeseries-anomaly-explanation-with-llms.md) — Step-by-step implementation notebook

---

## Limitations

- An explanation is a hypothesis with cited evidence. The reviewer decides whether the value is an error, an event, or a revision, and the feedback export is the record of the decision.
- Evidence quality depends on what the model can retrieve for a country, an indicator, and a period. Sparse contexts produce low-confidence explanations, and the confidence score is the model's own.
- The choice of methods and thresholds decides what is flagged. The methods work on one indicator series at a time (the isolation forest on all series together), and a series needs about ten observations for the flags to mean much; treat the flags on short series as a way to prioritize review.
- Batch runs through the providers' asynchronous APIs take hours for large sets, and the pipeline needs an API key for a hosted provider or a local model served through a compatible endpoint.
- Status on the [tools catalogue](/tools#anomaly): pre-release.
