"""Essential tests for report figure generation and systems benchmark runner."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from pipeline import main as pipeline
from scripts.common.benchmark import _resolve_gold_train_dir, compute_speedup, run_benchmark_suite
from scripts.common.context import PipelineContext
from scripts.reporting import figures

pytestmark = pytest.mark.unit


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _seed_synthetic_results(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "flight_delay": {
            "training": {
                "algorithm_comparison": {
                    "logistic_regression": {"validation_metrics_at_selected_threshold": {"pr_auc": 0.58, "roc_auc": 0.81, "f1": 0.54}},
                    "random_forest": {"validation_metrics_at_selected_threshold": {"pr_auc": 0.59, "roc_auc": 0.80, "f1": 0.53}},
                }
            },
            "test": {
                "models": {
                    "logistic_regression": {
                        "selected_threshold": 0.35,
                        "metrics_at_selected_threshold": {
                            "pr_auc": 0.66, "roc_auc": 0.82, "f1": 0.59,
                            "confusion_matrix": {"tn": 71, "fp": 9, "fn": 8, "tp": 12},
                        },
                        "reference_baselines": {"always_ontime": {"pr_auc": 0.20}, "always_delayed": {"f1": 0.33}},
                        "subgroups": [
                            {"subgroup_type": "departure_hour", "subgroup_value": "5", "total_flights": 30000, "prevalence": 0.12, "f1": 0.18},
                            {"subgroup_type": "departure_hour", "subgroup_value": "17", "total_flights": 70000, "prevalence": 0.24, "f1": 0.66},
                        ],
                    },
                    "random_forest": {"metrics_at_selected_threshold": {"pr_auc": 0.67, "roc_auc": 0.82, "f1": 0.58}},
                }
            },
        },
        "ablation": {
            "feature_groups": {
                "bts_only": {
                    "vector_dimension": 783,
                    "algorithms": {
                        "logistic_regression": {
                            "validation_metrics_at_selected_threshold": {"pr_auc": 0.29, "roc_auc": 0.67, "f1": 0.33},
                            "test_metrics_at_selected_threshold": {"pr_auc": 0.41, "roc_auc": 0.69, "f1": 0.42},
                        }
                    },
                },
                "full": {
                    "vector_dimension": 892,
                    "algorithms": {
                        "logistic_regression": {
                            "validation_metrics_at_selected_threshold": {"pr_auc": 0.58, "roc_auc": 0.81, "f1": 0.54},
                            "test_metrics_at_selected_threshold": {"pr_auc": 0.66, "roc_auc": 0.82, "f1": 0.59},
                        }
                    },
                },
            }
        },
    }
    (results_dir / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    (results_dir / "benchmark_results.json").write_text(
        json.dumps({
            "data_size_scaling": [
                {"data_fraction": 0.1, "wall_time_seconds": 100.0, "peak_memory_gb": 4.5},
                {"data_fraction": 1.0, "wall_time_seconds": 280.0, "peak_memory_gb": 7.5},
            ],
            "worker_scaling": [
                {"workers": "local[2]", "wall_time_seconds": 390.0, "speedup": 1.0},
                {"workers": "local[4]", "wall_time_seconds": 280.0, "speedup": 1.4},
            ],
        }),
        encoding="utf-8",
    )
    _write_csv(
        results_dir / "feature_importance_groups.csv",
        ["model", "feature_group", "total", "share", "feature_count"],
        [
            {"model": "logistic_regression", "feature_group": "bts_schedule", "total": 10.0, "share": 0.89, "feature_count": 781},
            {"model": "random_forest", "feature_group": "aircraft_rotation_slack", "total": 0.69, "share": 0.69, "feature_count": 10},
        ],
    )
    _write_csv(
        results_dir / "feature_importance_random_forest.csv",
        ["index", "feature_name", "base_column", "feature_group", "attr_type", "importance"],
        [
            {"index": 1, "feature_name": "rotation_outcome_missing", "base_column": "rotation_outcome_missing", "feature_group": "aircraft_rotation_slack", "attr_type": "numeric", "importance": 0.18},
        ],
    )
    _write_csv(
        results_dir / "root_cause" / "cohort_overview.csv",
        ["cohort", "flights", "delayed_flights", "delay_rate", "mean_arr_delay_min", "share_of_total"],
        [{"cohort": "usable_clean", "flights": 1000, "delayed_flights": 100, "delay_rate": 0.10, "mean_arr_delay_min": -4.0, "share_of_total": 0.60}],
    )
    _write_csv(
        results_dir / "root_cause" / "bts_causes_by_cohort.csv",
        ["cohort_group", "LateAircraftDelay_primary_share", "CarrierDelay_primary_share", "NASDelay_primary_share", "WeatherDelay_primary_share", "SecurityDelay_primary_share"],
        [{"cohort_group": "usable_clean", "LateAircraftDelay_primary_share": 0.06, "CarrierDelay_primary_share": 0.44, "NASDelay_primary_share": 0.46, "WeatherDelay_primary_share": 0.04, "SecurityDelay_primary_share": 0.00}],
    )


def test_pipeline_reporting_only_creates_all_seven_pngs_without_spark(tmp_path: Path, monkeypatch) -> None:
    _seed_synthetic_results(tmp_path / "results")
    spark_mock = Mock(side_effect=AssertionError("Spark must not start in --reporting-only mode"))
    monkeypatch.setattr(pipeline, "spark_session", spark_mock)
    monkeypatch.setattr(
        pipeline.PipelineContext,
        "create",
        staticmethod(lambda: PipelineContext(root=tmp_path, config={}, settings={}, run_id="report_only_001", sources={})),
    )

    assert pipeline.main(["--reporting-only"]) == 0
    report_dir = tmp_path / "results" / "figures" / "report_figures"
    expected = {
        "figure-1-workflow.png",
        "figure-2-model-performance.png",
        "figure-3-test-confusion-matrix.png",
        "figure-4-local-spark-scaling.png",
        "figure-5-ablation.png",
        "figure-6-feature-importance.png",
        "figure-7-departure-hour.png",
    }
    created = {p.name: p for p in report_dir.glob("figure-*.png")}
    assert set(created) == expected
    assert all(p.stat().st_size > 0 for p in created.values())
    spark_mock.assert_not_called()


def test_reporting_skips_missing_and_stale_run_artifacts(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_results"
    empty_dir.mkdir()
    assert [p.name for p in figures.generate_all_figures(empty_dir)] == ["figure-1-workflow.png"]

    results_dir = tmp_path / "stale_results"
    _seed_synthetic_results(results_dir)
    results_path = results_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    results["flight_delay"]["run_id"] = "latest"
    results["ablation"]["run_id"] = "previous"
    results_path.write_text(json.dumps(results), encoding="utf-8")
    (results_dir / "feature_importance.json").write_text('{"run_id": "previous"}', encoding="utf-8")

    report_dir = results_dir / "figures" / "report_figures"
    report_dir.mkdir(parents=True)
    obsolete = [
        "figure-5-ablation.png", "figure-6-feature-importance.png",
        "fig1_model_comparison.png", "figure-3-departure-hour.png", "test-set-confusion-matrix.png",
    ]
    for name in obsolete + ["slide04_pyspark_pipeline.png"]:
        (report_dir / name).touch()

    names = {path.name for path in figures.generate_all_figures(results_dir)}
    assert "figure-2-model-performance.png" in names
    assert "figure-5-ablation.png" not in names and "figure-6-feature-importance.png" not in names
    assert all(not (report_dir / name).exists() for name in obsolete)
    assert (report_dir / "slide04_pyspark_pipeline.png").is_file()


def test_run_benchmark_suite_deduplicates_and_computes_speedup(tmp_path: Path, monkeypatch) -> None:
    assert compute_speedup(100.0, 25.0) == 4.0
    assert compute_speedup(0.0, 25.0) is None
    assert compute_speedup(100.0, 0.0) is None

    calls: list[list[str]] = []

    def fake_monitor(cmd, poll_interval=0.25, cwd=None):
        calls.append(cmd)
        return {
            "wall_time_seconds": 10.0 if "local[2]" in cmd else 5.0,
            "peak_memory_gb": 1.25,
            "stdout": "BENCHMARK_ROW_COUNT=1000\n",
        }

    monkeypatch.setattr("scripts.common.benchmark.run_with_memory_monitor", fake_monitor)
    cfg = {
        "benchmark": {
            "workers": ["local[2]", "local[4]", "local[8]"],
            "data_fractions": [0.1, 0.5, 1.0],
            "fixed_worker_for_size_scaling": "local[4]",
            "seed": 42,
        }
    }
    out = run_benchmark_suite(config=cfg, results_dir=tmp_path)
    data = json.loads(out.read_text(encoding="utf-8"))

    # (local[4], 1.0) overlaps between size scaling and worker scaling and must run only once.
    assert len(calls) == 5
    assert len(data["data_size_scaling"]) == 3
    assert all("speedup" not in row for row in data["data_size_scaling"])
    assert data["worker_scaling"][0]["speedup"] == 1.0
    assert data["worker_scaling"][1]["speedup"] == 2.0


def test_resolve_gold_train_dir_prefers_explicit_then_active_enroute(tmp_path: Path) -> None:
    explicit = tmp_path / "explicit_gold"
    (explicit / "train").mkdir(parents=True)
    assert _resolve_gold_train_dir(gold_dir=explicit, root=tmp_path) == explicit / "train"

    enroute_gen = tmp_path / "data" / "gold" / "enroute" / "gen_abc"
    (enroute_gen / "train").mkdir(parents=True)
    (enroute_gen / "_SUCCESS").touch()
    assert _resolve_gold_train_dir(gold_dir=None, root=tmp_path) == enroute_gen / "train"
