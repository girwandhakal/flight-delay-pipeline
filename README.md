# Scalable Flight Delay Prediction Pipeline

An end-to-end **PySpark** machine learning pipeline that predicts whether U.S. domestic flights will arrive at least 15 minutes late (`ArrDel15`) using only information available **at scheduled departure**. It combines Bureau of Transportation Statistics (BTS) flight records, NOAA surface weather, aviation forecasts/advisories (TAF/SIGMET), and aircraft tail-number rotations under strict chronological splitting.

---

## What This Project Does

* **Exploratory Data Analysis (EDA):** Inspects BTS flight schedules, delay prevalence, and NOAA weather coverage in `notebooks/`.
* **End-to-End Medallion Pipeline:** Ingests, cleans, and joins multi-source data (Bronze $\rightarrow$ Silver $\rightarrow$ Gold) with cryptographic caching and cohort-identity checks.
* **Machine Learning & Validation:** Fits `LogisticRegression` (unweighted and class-weighted) and `RandomForestClassifier` on training data, then tunes $F_1$ decision thresholds on validation data.
* **Frozen Test Evaluation & Reporting:** Scores held-out test flights with saved `PipelineModel` artifacts and publishes metrics, subgroup slices, and stage timings to `results/`.

See the [model feature reference](features.md) for predictor definitions, data sources, units, and examples.

---

## Pipeline Flowchart

```mermaid
flowchart LR
    subgraph Bronze["Bronze (Raw Archives)"]
        B1["BTS On-Time CSVs"]
        B2["NOAA LCDv2 Weather"]
        B3["TAF & SIGMET Bulletins"]
    end

    subgraph Silver["Silver (Cleaned & Verified)"]
        S1["BTS Eligible Flights"]
        S2["QC Surface Weather"]
        S3["Parsed TAF & SIGMETs"]
    end

    subgraph Gold["Gold (Point-in-Time Features)"]
        G1["Schedule & Airport Activity"]
        G2["Origin & Dest Weather (15-120m)"]
        G3["Aircraft Rotation & Slack"]
        G4["En-Route TAF & SIGMET"]
    end

    subgraph Modeling["Modeling & Evaluation"]
        M1["Train Split<br/>(first 70% of months)"]
        M2["Val Split: F1 Threshold<br/>(next 15% of months)"]
        M3["Test Split: Frozen Score<br/>(last 15% of months)"]
    end

    B1 --> S1 --> G1
    B2 --> S2 --> G2
    S1 --> G3
    B3 --> S3 --> G4
    G1 --> G2 --> G3 --> G4
    G4 --> M1 --> M2 --> M3
```

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Distributed Engine** | Apache Spark 3.5 / PySpark | Large-scale ETL, temporal joins, and MLlib pipelines |
| **Runtime** | Python 3.11 / Java 17 | Core pipeline logic and JVM Spark execution |
| **Storage** | Apache Parquet (Snappy) | Partitioned Bronze $\rightarrow$ Silver $\rightarrow$ Gold tables |
| **ML & Evaluation** | Spark MLlib / Pandas | `LogisticRegression`, `RandomForestClassifier`, threshold tuning |
| **Testing** | Pytest | Unit tests and synthetic Spark integration/smoke tests |
| **Environment** | Conda / Hadoop 3.3 (`winutils`) | Reproducible dependencies and Windows local Spark I/O |

---

## Requirements & Setup

### Prerequisites
* [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/) (recommended; installs Python 3.11 and OpenJDK 17 automatically)
* Git
* **Memory & Disk:** At least 8–16 GB RAM (`scripts/common/spark.py` allocates `6g` Spark driver memory by default; `--benchmark` uses `8g`) and sufficient free disk space for downloaded BTS CSVs, NOAA LCDv2 weather CSVs, IEM TAF/SIGMET archives, `.spark_tmp/`, and Silver/Gold Parquet datasets
* **Network:** Active internet access on first run to download public BTS, NOAA, and IEM data (pre-built airport/station references for the default date range are already included under `data/reference/weather/`)
* **Windows:** `curl.exe` on `PATH` (included in Windows 10/11; used for IEM downloads in `scripts/enroute_weather/download.py`). `envs/hadoop/bin/` (`winutils.exe` and `hadoop.dll`) is included in the repository and configured automatically by `scripts/common/spark.py`.

### Installation
Run all setup and pipeline commands from the repository root (`flight-delay-pipeline/`):

```bash
git clone https://github.com/girwandhakal/flight-delay-pipeline.git
cd flight-delay-pipeline

conda env create -f envs/environment.yml
conda activate cs523_project_env
```

To update an existing environment (or install into a non-Conda Python 3.11 environment where **Java 17** and `JAVA_HOME` are already configured):
```bash
python -m pip install -r envs/requirements.txt
```

Verify the environment before running the pipeline:
```bash
java -version
python -m pytest -m unit
```

---

## How to Run

The pipeline runs straight out of the box with the default configuration:

```bash
python pipeline/main.py
```

This single command automatically downloads any missing datasets, runs Stages 1–6 (cleaning, feature engineering, model training and validation, feature importance, frozen test scoring, and report figure generation), saves the run under `models/flight_delay/<RUN_ID>/`, and writes metrics and figures to `results/`.

### Additional Commands & Tests

| Task | Command | Notes |
| :--- | :--- | :--- |
| **Full Pipeline + Benchmarks & Ablation** | `python pipeline/main.py --benchmark --ablation` | Also runs Phase 2 Spark scaling benchmarks and Phase 3 feature-group ablation (required to generate Figures 4 and 5) |
| **Force Retrain** | `python pipeline/main.py --force-retrain` | Bypasses the Phase 1 model cache and retrains models from scratch (combinable with `--benchmark` and `--ablation`) |
| **Report Figures Only** | `python pipeline/main.py --reporting-only` | Regenerates figures from existing `results/` files without starting Spark (only `figure-1-workflow.png` is produced before a pipeline run) |
| **Frozen Test Scoring** | `python -m scripts.modeling.evaluate <RUN_ID>` | Re-scores a completed run on the held-out test split and publishes test metrics |
| **Fast Unit Tests** | `python -m pytest -m unit` | Pure-Python checks (no Spark JVM) |
| **Pipeline & Modeling Tests** | `python -m pytest tests/test_pipeline.py tests/test_modeling.py` | Orchestration, caching, training, ablation, feature importance, and test-scoring checks |
| **Full Test Suite** | `python -m pytest` | Runs all unit and Spark integration tests |

Report figures are written to `results/figures/report_figures/` using the report's figure numbers and filenames. Figures that depend on optional results are generated when their saved inputs are available, and any obsolete or unavailable figure outputs are cleaned up automatically.

<details>
<summary>Run individual Stage 1–2 data commands separately (Stages 3–5 run via pipeline/main.py)</summary>

```bash
python -m scripts.bts.download
python -m scripts.bts.clean
python -m scripts.bts.build_features
python -m scripts.origin_weather.download
python -m scripts.origin_weather.clean
python -m scripts.origin_weather.build_features
```

</details>

### Customizing the Pipeline (`config.json`)

If you want to change the study window, split ratios, storage paths, or benchmark settings, edit `config.json`:

* **Study period (`datasets.bts.start_month`, `datasets.bts.end_month`):** Choose the inclusive `YYYY-MM` range to download and model (default `2024-01` to `2026-01`; at least 3 months are required when using `split_percentages`).
* **Chronological splits (`split_percentages` or `splits`):** By default, `split_percentages` assigns about 70% of calendar months to training, 15% to validation, and 15% to testing, rounded to whole months with at least one month per split. Configs with an explicit `splits` block use those exact date boundaries instead.
* **Benchmarking (`benchmark`):** Adjust `workers`, `data_fractions`, `fixed_worker_for_size_scaling`, and `seed` used by `python pipeline/main.py --benchmark`.

---

## Project Directory

```text
├── config.json                 # Study dates, data sources, and weather/split policy
├── pipeline/main.py            # Sequential stage orchestrator (Stages 1–6)
├── scripts/
│   ├── common/                 # Config, Spark session, I/O, caching, and results
│   ├── bts/                    # Stage 1: BTS ingestion, cleaning, and features
│   ├── origin_weather/         # Stage 2: NOAA LCDv2 ingestion, QC, and origin matching
│   ├── destination_weather/    # Stage 3: Destination weather at scheduled departure
│   ├── aircraft_rotation/      # Stage 4: Tail-number linkage and turnaround slack
│   ├── enroute_weather/        # Stage 5: TAF and SIGMET enrichment
│   └── modeling/               # Stage 6: Training, validation, and frozen test scoring
├── notebooks/                  # Exploratory data analysis (BTS & origin weather)
├── tests/                      # Unit, integration, and pipeline smoke tests
├── envs/                       # Conda environment, pip requirements, and winutils
├── data/                       # Bronze, Silver, Gold, Quarantine, and Reference data
├── models/flight_delay/        # Saved PipelineModels, thresholds, and run manifests
└── results/                    # Published metrics (results.json) and stage timings
```

---

## Author
**Girwan Dhakal** — The University of Alabama (CS 523: Python for Big Data)  
GitHub: [@girwandhakal](https://github.com/girwandhakal)
