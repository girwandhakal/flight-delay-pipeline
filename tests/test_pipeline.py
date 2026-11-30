"""Essential tests for pipeline orchestration, run retention, rollback, and atomic results publication."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from pipeline import main as pipeline
from scripts.common.context import PipelineContext
from scripts.common.results import record_stage_timings, update_results
from scripts.common.stage_cache import resolve_stage
from scripts.modeling import run, train

pytestmark = pytest.mark.unit

SPLITS = {
    "train": {"start_date": "2024-01-01", "end_date": "2024-09-30"},
    "val": {"start_date": "2024-10-01", "end_date": "2024-11-30"},
    "test": {"start_date": "2024-12-01", "end_date": "2025-01-31"},
}
SOURCES = {"sha256": {}, "rotation": {"raw": []}}


def _fake_gold(root: Path) -> Path:
    def build(directory: Path):
        for split in SPLITS:
            partition = directory / split
            partition.mkdir()
            (partition / "_SUCCESS").touch()
            (partition / "part.parquet").write_bytes(b"fixture")
        return {}

    return resolve_stage(root / run.GOLD_DIR, lambda: {}, tuple(SPLITS), (), build)


def _fake_fit(_spark, _gold, output: Path, _splits):
    model = output / "model"
    model.mkdir()
    (model / "metadata").write_text("fixture", encoding="utf-8")
    (output / "threshold.json").write_text('{"threshold": 0.25}', encoding="utf-8")
    selected = {
        "best_threshold": 0.25,
        "validation_metrics_at_selected_threshold": {"f1": 0.54},
        "validation_metrics_at_default_0_5": {"f1": 0.44},
    }
    return {
        "selected_model": selected,
        "input_columns": [],
        "block_time": {},
        "algorithm_comparison": {"logistic_regression": {**selected, "models_dir": str(output)}},
    }


def test_main_publishes_validation_and_rolls_back_on_failure(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    config = {"splits": SPLITS}
    spark = Mock()
    gold = _fake_gold(tmp_path)
    trainer = Mock(side_effect=_fake_fit)

    @contextmanager
    def fake_spark_session(_app_name="flight_delay"):
        try:
            yield spark
        finally:
            spark.stop()

    def make_context(run_id="test_run_001"):
        return lambda: PipelineContext(
            root=tmp_path, config=config, settings={"reference_directory": tmp_path},
            run_id=run_id, sources={"sha256": {}},
        )

    bts_run = Mock(side_effect=lambda ctx: setattr(ctx, "gold_dir", tmp_path / "bts"))
    origin_run = Mock(side_effect=lambda ctx: setattr(ctx, "origin_gold_dir", tmp_path / "origin"))
    enroute_run = Mock(side_effect=lambda ctx: setattr(ctx, "gold_dir", gold))
    fi_run, eval_run = Mock(), Mock()

    monkeypatch.setattr(pipeline.PipelineContext, "create", staticmethod(make_context("test_run_001")))
    monkeypatch.setattr(pipeline, "spark_session", fake_spark_session)
    monkeypatch.setattr(pipeline.bts, "run", bts_run)
    monkeypatch.setattr(pipeline.origin_weather, "run", origin_run)
    monkeypatch.setattr(pipeline.destination_weather, "run", Mock())
    monkeypatch.setattr(pipeline.aircraft_rotation, "run", Mock())
    monkeypatch.setattr(pipeline.enroute_weather, "run", enroute_run)
    monkeypatch.setattr(pipeline.feature_importance, "run", fi_run)
    monkeypatch.setattr(pipeline.evaluate, "run", eval_run)
    monkeypatch.setattr(train, "train", trainer)

    assert pipeline.main([]) == 0
    report, = (tmp_path / run.RUNS_DIR).glob("*/validation.json")
    assert (report.parent / "_SUCCESS").is_file()
    assert json.loads(report.read_text(encoding="utf-8"))["validation"]["selected"] == {"f1": 0.54, "threshold": 0.25}
    current = tmp_path / "results/results.json"
    saved = current.read_bytes()
    trainer.assert_called_once_with(spark, gold, report.parent, SPLITS)
    fi_run.assert_called_once()
    eval_run.assert_called_once()
    spark.stop.assert_called_once()

    # Early stage failure must stop downstream stages while still stopping Spark.
    bts_run.side_effect = RuntimeError("bts failed")
    with pytest.raises(RuntimeError, match="bts failed"):
        pipeline.main([])
    origin_run.assert_called_once()
    assert spark.stop.call_count == 2

    # Publication failure must delete the aborted run directory while preserving prior outputs.
    bts_run.side_effect = None
    monkeypatch.setattr(pipeline.PipelineContext, "create", staticmethod(make_context("test_run_002")))
    monkeypatch.setattr(run, "update_results", Mock(side_effect=OSError("publication failed")))
    with pytest.raises(OSError, match="publication failed"):
        pipeline.main([])
    assert current.read_bytes() == saved
    assert not (tmp_path / run.RUNS_DIR / "test_run_002").exists()
    assert list((tmp_path / run.RUNS_DIR).iterdir()) == [report.parent]
    assert spark.stop.call_count == 3

    # Stage timings append cleanly across runs.
    timings_file = tmp_path / "results/stage_timings.json"
    record_stage_timings("test_run_003", "2026-11-25T15:00:00-06:00", {"Stage 1": 12.345}, 17.0, tmp_path / "results")
    history = json.loads(timings_file.read_text(encoding="utf-8"))
    assert len(history) == 2 and history[1]["stages"] == {"Stage 1": 12.35}


def test_model_retention_rollback_and_legacy_cleanup(tmp_path: Path, monkeypatch) -> None:
    spark = Mock()
    enroute_gold = _fake_gold(tmp_path)

    models_root = tmp_path / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    (models_root / ".gitkeep").write_text("", encoding="utf-8")
    (models_root / "custom_keep").mkdir()
    for name in run.LEGACY_MODEL_DIRS:
        legacy = models_root / name / "old_run"
        legacy.mkdir(parents=True)
        (legacy / "weights.bin").write_bytes(b"legacy")

    deep_dir = models_root / "destination_weather_comparison" / ("nested_" * 20) / "metadata"
    os.makedirs(run.fs_path(deep_dir), exist_ok=True)
    with open(run.fs_path(deep_dir / "part-00000.snappy.parquet"), "wb") as handle:
        handle.write(b"deep")

    with pytest.raises(ValueError, match="active flight_delay run"):
        run.prune_legacy_models(tmp_path, require_active_run=True)

    monkeypatch.setattr(train, "train", Mock(side_effect=RuntimeError("fit failed")))
    with pytest.raises(RuntimeError, match="fit failed"):
        run.train_and_publish(spark, tmp_path, "run_fail", enroute_gold, SPLITS, {}, SOURCES)
    assert not (tmp_path / run.RUNS_DIR / "run_fail").exists()
    assert (models_root / "dw").is_dir()

    monkeypatch.setattr(train, "train", Mock(side_effect=_fake_fit))
    run.train_and_publish(spark, tmp_path, "run_001", enroute_gold, SPLITS, {}, SOURCES)
    assert [p.name for p in (tmp_path / run.RUNS_DIR).iterdir()] == ["run_001"]
    assert (models_root / ".gitkeep").is_file() and (models_root / "custom_keep").is_dir()
    for name in run.LEGACY_MODEL_DIRS:
        assert not (models_root / name).exists()

    run.train_and_publish(spark, tmp_path, "run_002", enroute_gold, SPLITS, {}, SOURCES)
    assert [p.name for p in (tmp_path / run.RUNS_DIR).iterdir()] == ["run_002"]
    assert json.loads((tmp_path / "results/results.json").read_text(encoding="utf-8"))[run.RESULT_KEY]["run_id"] == "run_002"
    with pytest.raises(ValueError):
        run.prune_model_runs(tmp_path, "../escape")


@pytest.mark.parametrize(
    ("argv", "expect_benchmark", "expect_ablation", "expected_sessions"),
    [
        ([], False, False, ["flight_delay"]),
        (["--benchmark"], True, False, ["flight_delay"]),
        (["--ablation"], False, True, ["flight_delay"]),
        (["--benchmark", "--ablation"], True, True, ["flight_delay", "flight_delay_ablation"]),
    ],
)
def test_pipeline_four_flag_combinations(
    tmp_path: Path, monkeypatch, argv: list[str], expect_benchmark: bool, expect_ablation: bool, expected_sessions: list[str]
) -> None:
    sessions_opened: list[str] = []
    call_order: list[str] = []
    spark = Mock()

    @contextmanager
    def fake_spark_session(app_name="flight_delay"):
        sessions_opened.append(app_name)
        call_order.append(f"spark_enter:{app_name}")
        try:
            yield spark
        finally:
            spark.stop()
            call_order.append(f"spark_exit:{app_name}")

    gold_dir = tmp_path / "data" / "gold" / "enroute" / "gen_001"
    gold_dir.mkdir(parents=True)
    report_path = tmp_path / "models" / "flight_delay" / "run_001" / "validation.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        pipeline.PipelineContext,
        "create",
        staticmethod(lambda: PipelineContext(
            root=tmp_path,
            config={"splits": SPLITS, "benchmark": {"workers": ["local[2]"], "data_fractions": [1.0], "fixed_worker_for_size_scaling": "local[2]", "seed": 42}},
            settings={"reference_directory": tmp_path},
            run_id="run_001",
            sources={"sha256": {}},
        )),
    )
    monkeypatch.setattr(pipeline, "spark_session", fake_spark_session)
    for stage in ("bts", "origin_weather", "destination_weather", "aircraft_rotation"):
        monkeypatch.setattr(getattr(pipeline, stage), "run", lambda ctx, s=stage: call_order.append(s))
    monkeypatch.setattr(pipeline.enroute_weather, "run", lambda ctx: (setattr(ctx, "gold_dir", gold_dir), call_order.append("enroute_weather")))
    monkeypatch.setattr(pipeline.modeling, "run", lambda ctx: (call_order.append("modeling"), report_path)[1])
    monkeypatch.setattr(pipeline.feature_importance, "run", lambda ctx: call_order.append("feature_importance"))
    monkeypatch.setattr(pipeline.evaluate, "run", lambda ctx: call_order.append("evaluate"))

    bench_mock = Mock(side_effect=lambda **kwargs: call_order.append("benchmark"))
    ablation_mock = Mock(side_effect=lambda ctx: call_order.append("ablation"))
    monkeypatch.setattr(pipeline, "run_benchmark_suite", bench_mock)
    monkeypatch.setattr(pipeline.ablation, "run_ablation", ablation_mock)

    assert pipeline.main(argv) == 0
    assert sessions_opened == expected_sessions
    assert spark.stop.call_count == len(expected_sessions)
    assert bench_mock.called is expect_benchmark
    assert ablation_mock.called is expect_ablation

    if expect_benchmark:
        assert call_order.index("spark_exit:flight_delay") < call_order.index("benchmark")
        assert bench_mock.call_args.kwargs["gold_dir"] == gold_dir
    if expect_benchmark and expect_ablation:
        assert call_order.index("benchmark") < call_order.index("spark_enter:flight_delay_ablation") < call_order.index("ablation")
    elif expect_ablation:
        assert call_order.index("evaluate") < call_order.index("ablation") < call_order.index("spark_exit:flight_delay")


def test_pipeline_force_retrain_flag_and_cache_hit_skips(tmp_path: Path, monkeypatch) -> None:
    assert pipeline.parse_args([]).force_retrain is False
    assert pipeline.parse_args(["--force-retrain"]).force_retrain is True

    spark = Mock()

    @contextmanager
    def fake_spark_session(app_name="flight_delay"):
        yield spark

    gold_dir = tmp_path / "data" / "gold" / "enroute" / "gen_001"
    gold_dir.mkdir(parents=True)
    cached_run_id = "cached_run_999"
    report_path = tmp_path / "models" / "flight_delay" / cached_run_id / "validation.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("{}", encoding="utf-8")

    (tmp_path / "results").mkdir(parents=True)
    (tmp_path / "results" / "feature_importance.json").write_text(json.dumps({"run_id": cached_run_id}), encoding="utf-8")
    (tmp_path / "results" / "results.json").write_text(
        json.dumps({"flight_delay": {"run_id": cached_run_id, "test": {"run_id": cached_run_id}}}), encoding="utf-8"
    )

    seen_flags = []

    def fake_modeling_run(ctx):
        seen_flags.append(ctx.force_retrain)
        ctx.run_id = cached_run_id
        return report_path

    fi_mock, eval_mock, ablation_mock = Mock(), Mock(), Mock()
    monkeypatch.setattr(
        pipeline.PipelineContext,
        "create",
        staticmethod(lambda: PipelineContext(root=tmp_path, config={"splits": SPLITS}, settings={"reference_directory": tmp_path}, run_id="fresh_run_001", sources={"sha256": {}})),
    )
    monkeypatch.setattr(pipeline, "spark_session", fake_spark_session)
    for stage in ("bts", "origin_weather", "destination_weather", "aircraft_rotation"):
        monkeypatch.setattr(getattr(pipeline, stage), "run", lambda ctx: None)
    monkeypatch.setattr(pipeline.enroute_weather, "run", lambda ctx: setattr(ctx, "gold_dir", gold_dir))
    monkeypatch.setattr(pipeline.modeling, "run", fake_modeling_run)
    monkeypatch.setattr(pipeline.feature_importance, "run", fi_mock)
    monkeypatch.setattr(pipeline.evaluate, "run", eval_mock)
    monkeypatch.setattr(pipeline.ablation, "run_ablation", ablation_mock)

    assert pipeline.main(["--ablation"]) == 0
    assert seen_flags[-1] is False
    fi_mock.assert_not_called()
    eval_mock.assert_not_called()
    assert ablation_mock.call_args.args[0].run_id == cached_run_id

    assert pipeline.main(["--force-retrain"]) == 0
    assert seen_flags[-1] is True
    fi_mock.assert_called_once()
    eval_mock.assert_called_once()


def test_results_updates_preserve_others_clear_stale_test_and_recover(tmp_path: Path, monkeypatch) -> None:
    results_dir = tmp_path / "results"
    update_results({"bts": {"training": {"fit": 1}, "validation": {"f1": 0.2}}, "bts_origin_weather": {"validation": {"f1": 0.3}}}, results_dir)
    for run_idx in range(3):
        update_results({"bts": {"test": {"run": run_idx, "subgroups": [{"run": run_idx}]}}}, results_dir)

    path = results_dir / "results.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["bts"]["test"] == {"run": 2, "subgroups": [{"run": 2}]}
    assert result["bts"]["training"] == {"fit": 1}
    assert result["bts_origin_weather"] == {"validation": {"f1": 0.3}}
    assert list(results_dir.iterdir()) == [path]

    # Retraining clears only the retrained model's stale test/run_id fields.
    update_results({"bts": {"test": {"f1": 0.1}, "run_id": "old"}, "bts_origin_weather": {"test": {"f1": 0.2}}}, results_dir)
    update_results({"bts": {"training": {"fit": 2}, "validation": {}}}, results_dir)
    after_retrain = json.loads(path.read_text(encoding="utf-8"))
    assert "test" not in after_retrain["bts"] and "run_id" not in after_retrain["bts"]
    assert "test" in after_retrain["bts_origin_weather"]

    # Failed serialization, replace failure, or corrupt file must preserve existing bytes.
    previous = path.read_bytes()
    with pytest.raises(ValueError):
        update_results({"bts": {"test": float("nan")}}, results_dir)
    monkeypatch.setattr(Path, "replace", Mock(side_effect=OSError("publication failed")))
    with pytest.raises(OSError, match="publication failed"):
        update_results({"bts": {"test": {"run": 99}}}, results_dir)
    assert path.read_bytes() == previous

    corrupt = tmp_path / "corrupt_dir" / "results.json"
    corrupt.parent.mkdir()
    corrupt.write_text("broken", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        update_results({"bts": {"validation": {}}}, corrupt.parent)
    assert corrupt.read_text(encoding="utf-8") == "broken"
