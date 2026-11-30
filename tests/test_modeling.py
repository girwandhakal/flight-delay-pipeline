"""Essential tests for model training, ablation, feature importance, frozen test scoring, and model cache."""

import csv
from datetime import date
import json
from pathlib import Path
import shutil
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import DataFrameReader, Row, functions as F

from scripts.common.context import PipelineContext
from scripts.common.io import sha256, write_json
from scripts.common.results import update_results
from scripts.common.stage_cache import resolve_stage
from scripts.enroute_weather import build_features as enroute_features
from scripts.modeling import ablation, evaluate as scoring, feature_importance, run as modeling_run, train


def _build_fake_gold(root: Path) -> Path:
    def build(directory: Path) -> dict:
        for split in ("train", "val", "test"):
            split_dir = directory / split
            split_dir.mkdir()
            (split_dir / "part-00000.parquet").write_bytes(b"fixture")
            (split_dir / "_SUCCESS").touch()
        return {}

    return resolve_stage(root / modeling_run.GOLD_DIR, lambda: {}, ("train", "val", "test"), (), build)


def _build_fake_cached_run(
    root: Path, run_id: str, gold_dir: Path, splits: dict, *, include_cache_key: bool = True, cache_key: str = ""
) -> Path:
    run_dir = root / modeling_run.RUNS_DIR / run_id
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "metadata").write_text("{}", encoding="utf-8")
    write_json(run_dir / "threshold.json", {"threshold": 0.25})
    write_json(run_dir / "validation.json", {"run_id": run_id, "algorithm_comparison": {}})

    gold_id = modeling_run.gold_identity(gold_dir, ("train", "val", "test"))
    manifest = {
        "run_id": run_id,
        "splits": splits,
        "gold": gold_dir.relative_to(root.resolve()).as_posix(),
        "gold_identity": gold_id,
        "input_columns": list(train.INPUT_COLUMNS),
        "sources": {"sha256": {}},
        "variants": {
            "logistic_regression": {
                "model": "model",
                "threshold_file": "threshold.json",
                "threshold": 0.25,
                "sha256": modeling_run.inference_hashes(run_dir, "model", "threshold.json"),
            }
        },
    }
    if include_cache_key:
        manifest["training_cache_key"] = cache_key or modeling_run.training_cache_key(gold_id, splits)
    write_json(run_dir / "run.json", manifest)
    (run_dir / "_SUCCESS").touch()
    write_json(root / "results" / "results.json", {modeling_run.RESULT_KEY: {"run_id": run_id}})
    return run_dir


@pytest.fixture
def frozen_run(tmp_path: Path):
    def build_gold(directory: Path):
        test = directory / "test"
        test.mkdir()
        (test / "_SUCCESS").touch()
        (test / "part.parquet").write_bytes(b"fixture")
        return {}

    gold = resolve_stage(tmp_path / modeling_run.GOLD_DIR, lambda: {}, ("test",), (), build_gold)
    run_dir = tmp_path / modeling_run.RUNS_DIR / "current"
    variants = {}
    for name, parent in (("unweighted", run_dir), ("weighted", run_dir / "weighted_logistic")):
        model = parent / "model"
        model.mkdir(parents=True)
        (model / "metadata").write_bytes(b"frozen model")
        threshold = parent / "threshold.json"
        write_json(threshold, {"threshold": 0.25})
        model_path, threshold_path = (file.relative_to(run_dir).as_posix() for file in (model, threshold))
        variants[name] = {
            "model": model_path,
            "threshold_file": threshold_path,
            "threshold": 0.25,
            "sha256": modeling_run.inference_hashes(run_dir, model_path, threshold_path),
        }
    (run_dir / "_SUCCESS").touch()
    write_json(run_dir / "run.json", {
        "run_id": run_dir.name,
        "gold": gold.relative_to(tmp_path).as_posix(),
        "gold_identity": modeling_run.gold_identity(gold, ("test",)),
        "variants": variants,
    })
    update_results({
        "historical": {"test": {"f1": 0.1}},
        modeling_run.RESULT_KEY: {"run_id": run_dir.name, "run_sha256": sha256(run_dir / "run.json"), "test": {"attempt_id": "old"}},
    }, tmp_path / "results")
    return run_dir, gold


@pytest.mark.unit
def test_model_cache_hit_invalidation_and_force_retrain(tmp_path: Path, monkeypatch) -> None:
    gold_dir = _build_fake_gold(tmp_path)
    splits = {"train": {"start_date": "2024-01-01", "end_date": "2024-09-30"}}

    # Legacy run without training_cache_key and modern cached run both skip training.
    _build_fake_cached_run(tmp_path, "legacy_run_001", gold_dir, splits, include_cache_key=False)
    monkeypatch.setattr(train, "train", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not train")))

    ctx = PipelineContext(root=tmp_path, config={"splits": splits}, settings={}, run_id="fresh_run", gold_dir=gold_dir)
    assert modeling_run.run(ctx) == tmp_path / "models" / "flight_delay" / "legacy_run_001" / "validation.json"
    assert ctx.run_id == "legacy_run_001"
    shutil.rmtree(tmp_path / modeling_run.RUNS_DIR / "legacy_run_001")

    run_dir = _build_fake_cached_run(tmp_path, "modern_run_002", gold_dir, splits, include_cache_key=True)
    ctx2 = PipelineContext(root=tmp_path, config={"splits": splits}, settings={}, run_id="fresh_run_2", gold_dir=gold_dir)
    assert modeling_run.run(ctx2) == tmp_path / "models" / "flight_delay" / "modern_run_002" / "validation.json"
    assert ctx2.run_id == "modern_run_002"

    # Key mismatch or tampered model artifact invalidates the cached run.
    gold_id = modeling_run.gold_identity(gold_dir, ("train", "val", "test"))
    expected_key = modeling_run.training_cache_key(gold_id, splits)
    assert modeling_run._find_cached_run(tmp_path, gold_id, splits, "wrong_key") is None
    (run_dir / "model" / "metadata").write_text("tampered", encoding="utf-8")
    assert modeling_run._find_cached_run(tmp_path, gold_id, splits, expected_key) is None

    # force_retrain=True bypasses even a valid cache.
    _build_fake_cached_run(tmp_path, "cached_run_003", gold_dir, splits, include_cache_key=True)
    called = []
    monkeypatch.setattr(train, "train", lambda *a, **kw: called.append(True) or (_ for _ in ()).throw(RuntimeError("retrain_invoked")))
    with pytest.raises(RuntimeError, match="retrain_invoked"):
        modeling_run.train_and_publish(None, tmp_path, "new_run_004", gold_dir, splits, {}, {}, force_retrain=True)
    assert called == [True]


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["run_id", "stale", "threshold", "gold_escape", "missing_model", "missing_test_gold"])
def test_frozen_scoring_rejects_invalid_inputs(tmp_path: Path, frozen_run, kind: str) -> None:
    run_dir, gold = frozen_run
    current = tmp_path / "results/results.json"
    run_id = run_dir.name
    if kind == "run_id":
        run_id = "../escape"
    elif kind == "stale":
        update_results({modeling_run.RESULT_KEY: {"run_id": "newer"}}, tmp_path / "results")
    elif kind == "gold_escape":
        manifest = run_dir / "run.json"
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        payload["gold"] = "data/gold/other"
        write_json(manifest, payload)
    elif kind == "threshold":
        write_json(run_dir / "threshold.json", {"threshold": 0.99})
    elif kind == "missing_model":
        shutil.rmtree(run_dir / "weighted_logistic/model")
    else:
        (gold / "test/_SUCCESS").unlink()

    previous = current.read_bytes()
    spark = Mock()
    with pytest.raises(ValueError):
        scoring.evaluate(spark, tmp_path, run_id)
    spark.read.parquet.assert_not_called()
    assert current.read_bytes() == previous


@pytest.mark.unit
def test_scoring_publishes_all_variants_together_and_retries(tmp_path: Path, frozen_run, monkeypatch) -> None:
    run_dir, _ = frozen_run
    current = tmp_path / "results/results.json"
    previous = current.read_bytes()
    monkeypatch.setattr(scoring, "validate_weather", Mock())
    monkeypatch.setattr(scoring, "predict", Mock())
    monkeypatch.setattr(scoring.PipelineModel, "load", Mock())
    score = Mock(side_effect=[{"total_records": 2}, OSError("second variant failed")])
    monkeypatch.setattr(scoring, "score_variant", score)

    with pytest.raises(OSError, match="second variant failed"):
        scoring.evaluate(Mock(), tmp_path, run_dir.name)
    assert current.read_bytes() == previous
    failed_attempt, = (run_dir / "test").iterdir()

    score.side_effect = None
    score.return_value = {"total_records": 2}
    completed = scoring.evaluate(Mock(), tmp_path, run_dir.name)
    assert completed["attempt_id"] != failed_attempt.name
    assert set(completed["models"]) == {"unweighted", "weighted"}
    assert json.loads(current.read_text(encoding="utf-8"))[modeling_run.RESULT_KEY]["test"] == completed


def test_evaluation_metrics_and_threshold_tie_rule(spark) -> None:
    data = spark.createDataFrame(
        [(1, 0.9, 1), (0, 0.8, 1), (1, 0.6, 1), (0, 0.2, 0), (1, 0.1, 0)],
        [train.TARGET_COL, "p_delayed", "prediction"],
    )
    result = train.evaluate_predictions(data)
    assert result["confusion_matrix"] == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(0.6)
    assert 0 <= result["pr_auc"] and result["roc_auc"] <= 1
    assert train.confusion_metrics(0, 0, 3, 2)["precision"] == 0.0
    assert train.confusion_metrics(0, 0, 0, 0)["accuracy"] == 0.0
    single_class = train.evaluate_predictions(data.filter("ArrDel15 = 1"))
    assert single_class["pr_auc"] is None and single_class["roc_auc"] is None

    # Threshold tuning must evaluate in a single Spark aggregation and pick the highest tied threshold.
    tied = spark.createDataFrame([(1, 0.8), (1, 0.8), (0, 0.2), (0, 0.2)], [train.TARGET_COL, "p_delayed"])
    with patch.object(tied, "agg", wraps=tied.agg) as aggregate:
        threshold, search = train.tune_threshold(tied)
    assert aggregate.call_count == 1
    assert threshold == 0.8
    assert search.loc[search["threshold"] == threshold].iloc[0]["f1"] == 1.0


def test_preprocessor_ablation_groups_and_training_medians(spark) -> None:
    assert tuple(train.ABLATION_GROUPS) == ("bts_only", "bts_surface_weather", "bts_surface_rotation", "full")
    dims = {
        group: len(train.build_preprocessor(feature_group=group).getStages()[-1].getInputCols())
        for group in train.ABLATION_GROUPS
    }
    assert dims["bts_only"] < dims["bts_surface_weather"] < dims["bts_surface_rotation"] < dims["full"]
    with pytest.raises(ValueError, match="Unknown feature_group"):
        train.build_preprocessor(feature_group="invalid_group")

    empty = "enroute_sigmet_max_top_fl"
    data = spark.range(3).select(
        *[F.lit("AA").alias(name) for name in train.CATEGORICAL_FEATURES],
        F.lit(1).alias("Month"),
        *[F.lit(1.0).alias(name) for name in train.NUMERIC_FEATURES + train.ROLLING_FEATURES + train.SURFACE_NUMERIC + list(train.ROTATION_NUMERIC)],
        *[F.lit(0).alias(name) for name in train.HOLIDAY_FEATURES + train.SURFACE_FLAGS + list(train.ROTATION_FLAGS) + list(enroute_features.ENROUTE_FLAGS)],
        *[F.lit(None).cast("double").alias(pair[0]) for pair in (train.SLACK_FEATURES, train.RECOVERY_FEATURES)],
        *[F.lit(1).alias(pair[1]) for pair in (train.SLACK_FEATURES, train.RECOVERY_FEATURES)],
        *[F.when(F.col("id") < 2, 30.0).alias(name) if name != empty else F.lit(None).cast("double").alias(name) for name in enroute_features.ENROUTE_NUMERIC],
        "id",
    )
    model = train.build_preprocessor(empty_enroute=(empty,)).fit(data.where("id < 2"))
    row = model.transform(data.where("id = 2")).first()
    assert row.dest_taf_ceiling_m_filled == 30.0
    assert row.enroute_sigmet_max_top_fl_filled == 0.0
    assert list(row.features)[-4:] == [0.0, 1.0, 0.0, 1.0]


def test_training_reads_only_development_and_persists_all_variants(spark, tmp_path: Path, monkeypatch, full_feature_rows) -> None:
    data = {
        "train": full_feature_rows("train", date(2024, 1, 5)),
        "val": full_feature_rows("val", date(2024, 10, 5)),
    }
    reads = []

    def read_data(_reader, path):
        reads.append(Path(path).name)
        return data[Path(path).name]

    monkeypatch.setattr(DataFrameReader, "parquet", read_data)
    monkeypatch.setattr(train, "LOGISTIC_PARAMS", {**train.LOGISTIC_PARAMS, "maxIter": 1})
    monkeypatch.setattr(train, "MLP_PARAMS", {**train.MLP_PARAMS, "maxIter": 1})
    summary = train.train(spark, tmp_path / "gold", tmp_path / "model", {})

    assert set(reads) == {"train", "val"}
    algorithms = summary["algorithm_comparison"]
    assert set(algorithms) == {"logistic_regression", train.WEIGHTED_LOGISTIC, train.RANDOM_FOREST, train.MLP}
    assert algorithms[train.MLP]["layers"][0] > 0 and algorithms[train.MLP]["layers"][-1] == 2
    assert algorithms[train.WEIGHTED_LOGISTIC]["class_weights"] == pytest.approx({"on_time": 0.75, "delayed": 1.5})
    for reports in algorithms.values():
        model = Path(reports["models_dir"])
        assert (model / "model").is_dir() and (model / "validation_predictions").is_dir() and (model / "threshold.json").is_file()
        assert set(reports["validation_per_class_at_selected_threshold"]) == {"on_time", "delayed"}


def test_frozen_scoring_subgroups_and_variant_outputs(spark, tmp_path: Path) -> None:
    subgroup_input = spark.createDataFrame(
        [("AA", "ORD", 8, 1, 1), ("AA", "DFW", 8, 0, 0), ("DL", "ORD", 14, 1, 0), ("DL", "ATL", 14, 0, 1), ("UA", "ATL", 20, 0, 0)],
        ["Reporting_Airline", "Origin", "DepHour", scoring.TARGET_COL, "prediction"],
    )
    subgroup_df = scoring.compute_subgroups(subgroup_input)
    assert isinstance(subgroup_df, pd.DataFrame)
    airline_slice = subgroup_df[subgroup_df["subgroup_type"] == "airline"]
    assert airline_slice["total_flights"].sum() == 5 and set(airline_slice["subgroup_value"]) == {"AA", "DL", "UA"}
    for _, row in subgroup_df.iterrows():
        assert row["tp"] + row["fp"] + row["tn"] + row["fn"] == row["total_flights"]

    day = date(2025, 1, 5)
    scores = spark.createDataFrame(
        [("a", day, 1, 0.4, 1, "AA", "ORD", 8), ("b", day, 0, 0.1, 0, "AA", "ORD", 8)],
        ["flight_id", "FlightDate", "ArrDel15", "p_delayed", "prediction", "Reporting_Airline", "Origin", "DepHour"],
    )
    output = tmp_path / "predictions"
    report = scoring.score_variant(scores, output, 0.25)
    assert report["metrics_at_selected_threshold"]["confusion_matrix"] == {"tp": 1, "fp": 0, "tn": 1, "fn": 0}
    assert report["metrics_at_default_0_5"]["confusion_matrix"] == {"tp": 0, "fp": 0, "tn": 1, "fn": 1}
    saved = spark.read.parquet(str(output)).orderBy("flight_id").collect()
    assert [(r.flight_id, r.FlightDate, r.ArrDel15, r.threshold) for r in saved] == [("a", day, 1, 0.25), ("b", day, 0, 0.25)]


def test_run_ablation_reuses_phase1_full_and_publishes(spark, tmp_path: Path, full_feature_rows, monkeypatch) -> None:
    gold_dir = tmp_path / "data" / "gold" / "enroute" / "gen_001"
    for split, day in [("train", date(2024, 1, 5)), ("val", date(2024, 10, 5)), ("test", date(2025, 1, 5))]:
        full_feature_rows(split, day).coalesce(1).write.parquet(str(gold_dir / split))
    (gold_dir / "_SUCCESS").touch()

    monkeypatch.setattr(train, "LOGISTIC_PARAMS", {**train.LOGISTIC_PARAMS, "maxIter": 1})
    phase1_val = {"f1": 0.61, "precision": 0.6, "recall": 0.62, "accuracy": 0.7, "tp": 6, "fp": 4, "tn": 7, "fn": 3, "pr_auc": 0.65, "roc_auc": 0.72}
    phase1_test = {"f1": 0.59, "precision": 0.58, "recall": 0.6, "accuracy": 0.68, "tp": 6, "fp": 4, "tn": 6, "fn": 4, "pr_auc": 0.63, "roc_auc": 0.7}
    update_results(
        {
            "flight_delay": {
                "run_id": "run_ablation_test",
                "training": {
                    "vector_dimension": 123,
                    "algorithm_comparison": {
                        ablation.ABLATION_MODEL: {
                            "best_threshold": 0.45,
                            "validation_metrics_at_selected_threshold": phase1_val,
                            "validation_metrics_at_default_0_5": phase1_val,
                        }
                    },
                },
                "test": {
                    "models": {
                        ablation.ABLATION_MODEL: {
                            "selected_threshold": 0.45,
                            "metrics_at_selected_threshold": phase1_test,
                            "metrics_at_default_0_5": phase1_test,
                        }
                    }
                },
            }
        },
        tmp_path / "results",
    )

    ctx = PipelineContext(root=tmp_path, config={}, settings={}, run_id="run_ablation_test", spark=spark, gold_dir=gold_dir)
    payload = ablation.run_ablation(ctx)
    assert payload["reused_phase1_full"] is True
    assert payload["feature_groups"]["full"]["vector_dimension"] == 123
    assert payload["feature_groups"]["full"]["algorithms"][ablation.ABLATION_MODEL]["test_metrics_at_selected_threshold"] == phase1_test
    assert "ablation" in ctx.timings
    published = json.loads((tmp_path / "results" / "results.json").read_text(encoding="utf-8"))
    assert set(published["ablation"]["feature_groups"]) == set(train.ABLATION_GROUPS)


def test_feature_importance_extraction_and_export(spark, tmp_path: Path) -> None:
    df = spark.createDataFrame([
        Row(Origin="ORD", CRSElapsedTime=120.0, origin_departure_delay_rate_2h=0.45, origin_temperature_c=15.0, outbound_schedule_slack_minutes=30.0, dest_taf_ceiling_m=0.0, ArrDel15=1),
        Row(Origin="ATL", CRSElapsedTime=90.0, origin_departure_delay_rate_2h=0.10, origin_temperature_c=22.0, outbound_schedule_slack_minutes=50.0, dest_taf_ceiling_m=1.5, ArrDel15=0),
        Row(Origin="DFW", CRSElapsedTime=150.0, origin_departure_delay_rate_2h=0.35, origin_temperature_c=18.0, outbound_schedule_slack_minutes=20.0, dest_taf_ceiling_m=2.0, ArrDel15=1),
        Row(Origin="ORD", CRSElapsedTime=60.0, origin_departure_delay_rate_2h=0.05, origin_temperature_c=25.0, outbound_schedule_slack_minutes=75.0, dest_taf_ceiling_m=0.0, ArrDel15=0),
    ])
    numeric_cols = ["CRSElapsedTime", "origin_departure_delay_rate_2h", "origin_temperature_c", "outbound_schedule_slack_minutes", "dest_taf_ceiling_m"]

    lr_model = Pipeline(stages=[
        StringIndexer(inputCol="Origin", outputCol="Origin_idx", handleInvalid="keep"),
        OneHotEncoder(inputCols=["Origin_idx"], outputCols=["Origin_vec"], handleInvalid="keep", dropLast=False),
        VectorAssembler(inputCols=["Origin_vec", *numeric_cols], outputCol="features"),
        LogisticRegression(featuresCol="features", labelCol="ArrDel15", regParam=0.1, maxIter=10),
    ]).fit(df)
    rf_model = Pipeline(stages=[
        StringIndexer(inputCol="Origin", outputCol="Origin_idx", handleInvalid="keep"),
        VectorAssembler(inputCols=["Origin_idx", *numeric_cols], outputCol="features"),
        RandomForestClassifier(featuresCol="features", labelCol="ArrDel15", numTrees=5, maxDepth=3, seed=42),
    ]).fit(df)

    run_id = "test_run_001"
    run_dir = tmp_path / "models" / "flight_delay" / run_id
    lr_model.write().overwrite().save(str(run_dir / "model"))
    rf_model.write().overwrite().save(str(run_dir / "random_forest" / "model"))

    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(json.dumps({"flight_delay": {"run_id": run_id}}), encoding="utf-8")

    ctx = PipelineContext(root=tmp_path, config={}, settings={}, run_id=run_id, spark=spark)
    out_json = feature_importance.run(ctx)
    assert out_json == results_dir / "feature_importance.json" and "feature_importance" in ctx.timings
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(payload["models"]) == {"logistic_regression", "random_forest"}

    lr_groups = {g["feature_group"]: g for g in payload["models"]["logistic_regression"]["group_totals"]}
    assert set(lr_groups) == {"bts_schedule", "surface_weather", "aircraft_rotation_slack", "enroute_weather"}
    assert abs(sum(g["share"] for g in lr_groups.values()) - 1.0) < 1e-6
    assert abs(sum(g["total"] for g in payload["models"]["random_forest"]["group_totals"]) - 1.0) < 1e-6

    with (results_dir / "feature_importance_logistic_regression.csv").open("r", encoding="utf-8", newline="") as handle:
        assert any(row["feature_name"].startswith("Origin=") for row in csv.DictReader(handle))
    assert (results_dir / "feature_importance_random_forest.csv").is_file()
    assert (results_dir / "feature_importance_groups.csv").is_file()
