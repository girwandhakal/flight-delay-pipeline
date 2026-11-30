"""Essential tests for stage caching, generation integrity, warm skips, and workspace cleanup."""

from datetime import date
import json
import os
from pathlib import Path
import shutil
import stat
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import pytest

from scripts.aircraft_rotation import run as rotation
from scripts.common import cleanup, stage_cache as cache
from scripts.common.config import read_config, weather_reference_path
from scripts.common.io import rmtree_retry, sha256, write_json
from scripts.enroute_weather import run as aviation
from scripts.origin_weather import clean


def _partition(path: Path, value: bytes = b"fixture") -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "part.parquet").write_bytes(value)
    (path / "_SUCCESS").touch()


def _touch_stage(directory: Path, *, provenance: dict | None = None, mtime_ns: int | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "_stage.json", {"provenance": provenance or {}})
    if mtime_ns is not None:
        os.utime(directory, ns=(mtime_ns, mtime_ns))
    return directory


def _touch_weather_gold(directory: Path, *, metadata: dict | None = None, mtime_ns: int | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "train").mkdir(exist_ok=True)
    (directory / "train/part.parquet").write_bytes(b"parquet")
    write_json(directory / "_reuse.json", {"inputs": {}})
    if metadata is not None:
        write_json(directory / "_metadata.json", metadata)
    if mtime_ns is not None:
        os.utime(directory, ns=(mtime_ns, mtime_ns))
    return directory


@pytest.mark.unit
def test_weather_reference_paths_follow_study_dates(tmp_path: Path) -> None:
    config = {
        "origin_weather": {"reference_directory": "refs/origin"},
        "destination_weather": {"reference_directory": "refs/destination"},
        "splits": {"train": {"start_date": "2024-01-01"}, "test": {"end_date": "2025-01-31"}},
    }
    seed = tmp_path / "refs/origin"
    seed.mkdir(parents=True)
    write_json(seed / "sources.json", {"scope": ["2024-01-01", "2025-01-31"]})
    original_destination = weather_reference_path(tmp_path, config, "destination")
    assert weather_reference_path(tmp_path, config, "origin") == seed

    config["splits"]["test"]["end_date"] = "2026-01-31"
    expanded = weather_reference_path(tmp_path, config, "origin")
    assert expanded == seed.with_name("origin-2024-01-01-to-2026-01-31")
    assert weather_reference_path(tmp_path, config, "destination") != original_destination


@pytest.mark.unit
def test_resolve_stage_rollback_and_invalidation(tmp_path: Path) -> None:
    base = tmp_path / "gold"

    # Failed build must leave no partial generation directory behind.
    def failing_build(path: Path):
        (path / "partial.txt").write_text("incomplete", encoding="utf-8")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        cache.resolve_stage(base, lambda: {"k": 1}, ["train"], [], failing_build)
    assert not base.exists() or list(base.iterdir()) == []

    # Complete build hits cache on warm call and invalidates on missing _SUCCESS or output edits.
    source = {"input": "A"}
    resolve = lambda builder: cache.resolve_stage(base, source.copy, ["train"], [], builder)
    original = resolve(lambda path: _partition(path / "train"))
    assert resolve(lambda _: pytest.fail("warm builder")) == original

    (original / "train/_SUCCESS").unlink()
    repaired = resolve(lambda path: _partition(path / "train"))
    assert repaired != original
    (repaired / "train/part.parquet").write_bytes(b"changed output")
    with pytest.raises(ValueError, match="Changed stage output"):
        cache.consumed(repaired, ["train"])
    assert resolve(lambda path: _partition(path / "train")) != repaired


@pytest.mark.unit
def test_weather_gold_and_silver_cache_reuse_and_invalidation(tmp_path: Path) -> None:
    config = {"splits": {"train": {}, "val": {}, "test": {}}}
    inputs = {"splits": config["splits"], "policy": {"max_age_minutes": 120}}
    directory = tmp_path / "data/gold/bts_origin_weather/001"
    for split in config["splits"]:
        _partition(directory / split)
    (directory / "_metadata.json").write_text("{}", encoding="utf-8")
    cache.save_gold(directory, inputs)

    with patch.object(cache, "input_identity", return_value=inputs):
        assert cache.find_gold(tmp_path, {}, {}, config, None) == directory.resolve()
        with patch.object(cache, "input_identity", return_value={**inputs, "policy": {"max_age_minutes": 90}}):
            assert cache.find_gold(tmp_path, {}, {}, config, None) is None
        (directory / "test/_SUCCESS").unlink()
        assert cache.find_gold(tmp_path, {}, {}, config, None) is None

    # Silver cleaning reuse skips CSV parsing when fingerprints match.
    raw = tmp_path / "bronze/2024/LCD_USW00094846_2024.csv"
    raw.parent.mkdir(parents=True)
    raw.write_text("fixture", encoding="utf-8")
    silver = tmp_path / "silver/first"
    _partition(silver)
    output = silver / "part.parquet"
    manifest = {"complete": True, "files": {"fixture": {
        "status": "downloaded", "station_id": "USW00094846", "year": 2024, "time_zone": "America/Chicago",
    }}}
    cleaning_inputs = {
        "files": clean.file_fingerprints([raw]),
        "stations": [["USW00094846", 2024, "America/Chicago"]],
        "code": {name: clean.sha256(Path(clean.__file__).with_name(name)) for name in ("clean.py", "measurements.py", "download.py")},
        "spark": "3.5.7",
    }
    meta = {
        "quality": {"retained_observations": 1},
        "station_quality": [],
        "source_contract": {},
        "cleaning_cache": {"inputs": cleaning_inputs, "outputs": clean.file_fingerprints([output])},
    }
    (silver / "_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    spark_mock = MagicMock()
    spark_mock.version = "3.5.7"
    spark_mock.createDataFrame.side_effect = RuntimeError("cleaning started")
    clean.clean_weather(
        spark_mock, tmp_path / "bronze", tmp_path / "silver/next", tmp_path / "quarantine", manifest, tmp_path / "reports",
    )
    spark_mock.read.parquet.assert_called_once_with(str(silver), pathGlobFilter="*.parquet")


@pytest.mark.unit
def test_cleanup_workspace_preserves_pinned_and_prunes_obsolete(tmp_path: Path) -> None:
    root = tmp_path
    bronze_file = root / "data/bronze/bts/2024/sample.csv"
    bronze_file.parent.mkdir(parents=True)
    bronze_file.write_text("raw", encoding="utf-8")
    ref_file = root / "data/reference/weather/airports.csv"
    ref_file.parent.mkdir(parents=True)
    ref_file.write_text("ref", encoding="utf-8")
    (root / "data/silver/.gitkeep").parent.mkdir(parents=True, exist_ok=True)
    (root / "data/silver/.gitkeep").touch()

    silver_curr = _touch_stage(root / "data/silver/bts_generations/gen_curr", mtime_ns=100)
    silver_old = _touch_stage(root / "data/silver/bts_generations/gen_old", mtime_ns=50)
    silver_new = _touch_stage(root / "data/silver/bts_generations/gen_new", mtime_ns=200)
    write_json(root / "data/silver/bts_generations/_current.json", "gen_curr")

    ts_pinned, ts_old, ts_new = "20261120T000000Z", "20261119T000000Z", "20261125T000000Z"
    orig_pinned = _touch_weather_gold(root / "data/gold/bts_origin_weather" / ts_pinned, mtime_ns=100)
    orig_old = _touch_weather_gold(root / "data/gold/bts_origin_weather" / ts_old, mtime_ns=50)
    dest_pinned = _touch_weather_gold(root / "data/gold/bts_origin_destination_weather" / ts_pinned, metadata={"parent_gold_dir": str(orig_pinned)}, mtime_ns=100)
    dest_old = _touch_weather_gold(root / "data/gold/bts_origin_destination_weather" / ts_old, mtime_ns=50)

    taf_pinned = _touch_stage(root / "data/silver/taf/taf_pinned", mtime_ns=100)
    taf_old = _touch_stage(root / "data/silver/taf/taf_old", mtime_ns=50)
    sig_pinned = _touch_stage(root / "data/silver/sigmets/sig_pinned", mtime_ns=100)
    rot_pinned = _touch_stage(root / "data/gold/rotation/rot_pinned", provenance={"destination": str(dest_pinned)}, mtime_ns=100)
    rot_old = _touch_stage(root / "data/gold/rotation/rot_old", mtime_ns=50)

    enr_pinned = _touch_stage(
        root / "data/gold/enroute/enr_pinned",
        provenance={"destination": str(dest_pinned), "rotation": str(rot_pinned / "gold"), "aviation": {"taf": str(taf_pinned / "table"), "sigmets": str(sig_pinned / "table")}},
        mtime_ns=100,
    )
    enr_old = _touch_stage(root / "data/gold/enroute/enr_old", mtime_ns=50)

    run_active = root / "models/flight_delay/run_active"
    run_active.mkdir(parents=True)
    (run_active / "_SUCCESS").touch()
    write_json(run_active / "run.json", {"gold": "data/gold/enroute/enr_pinned"})
    os.utime(run_active, ns=(100, 100))

    run_aborted = root / "models/flight_delay/run_aborted"
    run_aborted.mkdir(parents=True)
    (run_aborted / "partial.bin").write_bytes(b"x")
    write_json(root / "results/results.json", {"flight_delay": {"run_id": "run_active"}})

    summary = cleanup.cleanup_workspace(root)
    assert summary.removed_dirs > 0 and summary.reclaimed_bytes > 0
    for preserved in (bronze_file, ref_file, root / "data/silver/.gitkeep", silver_curr, silver_new, orig_pinned, dest_pinned, taf_pinned, sig_pinned, rot_pinned, enr_pinned, run_active):
        assert preserved.exists()
    for pruned in (silver_old, orig_old, dest_old, taf_old, rot_old, enr_old, run_aborted):
        assert not pruned.exists()

    # rmtree_retry must clear read-only files cleanly.
    locked = root / "readonly_tree/locked.bin"
    locked.parent.mkdir()
    locked.write_bytes(b"data")
    os.chmod(locked, stat.S_IREAD)
    rmtree_retry(locked.parent)
    assert not locked.parent.exists()


def test_warm_aviation_skips_spark_actions_and_preserves_splits(tmp_path: Path, spark, monkeypatch) -> None:
    project = Path(rotation.__file__).resolve().parents[2]
    root = tmp_path
    config = read_config(project / "config.json")
    shutil.copytree(project / config["destination_weather"]["reference_directory"], weather_reference_path(root, config, "destination"))
    shutil.copytree(project / "scripts", root / "scripts", ignore=shutil.ignore_patterns("__pycache__"))

    from scripts.bts.cache import months as bts_months

    bronze_bts = root / config["datasets"]["bts"]["output_directory"]
    for month in bts_months(config):
        month_dir = bronze_bts / month
        month_dir.mkdir(parents=True, exist_ok=True)
        (month_dir / "flights.csv").write_text("Dest\nJFK\n", encoding="utf-8")

    destination = root / "destination"
    taf = root / "taf.zip"
    sigmet = root / "sigmet.kml"
    with ZipFile(taf, "w") as archive:
        archive.writestr("TAFJFK_202401050900.txt", "TAF KJFK 050900Z 0509/0609 22004KT P6SM SCT050=")
    sigmet.write_text('<kml xmlns="http://www.opengis.net/kml/2.2"/>', encoding="utf-8")
    monkeypatch.setattr(aviation, "download", lambda *a, **kw: ({taf: sha256(taf)}, {sigmet: sha256(sigmet)}))

    splits = config["splits"]
    for split, day in zip(splits, (date(2024, 1, 5), date(2024, 10, 5), date(2025, 1, 5))):
        spark.createDataFrame(
            [(split, day, 0, "ORD", "JFK", 120.0, "1000", "1300", 200.0)],
            "flight_id string, FlightDate date, ArrDel15 int, Origin string, Dest string, CRSElapsedTime double, CRSDepTime string, CRSArrTime string, destination_cloud_ceiling_m double",
        ).write.parquet(str(destination / split))
    write_json(destination / "_metadata.json", {})
    cache.save_gold(destination, {"splits": splits})

    def build_rotation_fixture(path: Path):
        from pyspark.sql import functions as F
        from scripts.aircraft_rotation.build_features import ROTATION_FLAGS, ROTATION_NUMERIC

        for split in splits:
            rows = spark.read.parquet(str(destination / split))
            for name in ROTATION_NUMERIC:
                rows = rows.withColumn(name, F.lit(12.0 if split != "test" else None).cast("double"))
            for name in ROTATION_FLAGS:
                rows = rows.withColumn(name, F.lit(int(split == "test")))
            rows.write.parquet(str(path / "gold" / split))

    rotation_dir = cache.resolve_stage(root / "rotation", lambda: {}, tuple(f"gold/{split}" for split in splits), (), build_rotation_fixture)
    cold = aviation.prepare(spark, root, config)
    gold, coverage = aviation.prepare_gold(spark, root, rotation_dir / "gold", destination, cold)
    assert coverage["train"]["taf_observed"] == 1
    for split in splits:
        stored = spark.read.parquet(str(gold / split))
        assert [(r.flight_id, r.ArrDel15) for r in stored.select("flight_id", "ArrDel15").collect()] == [(split, 0)]

    # Warm reuse must skip CSV/XML/Spark writer actions during prepare and skip all Spark reads during prepare_gold.
    from pyspark.sql import Row

    warm_spark = MagicMock()
    warm_spark.read.csv.side_effect = AssertionError("unexpected warm Spark CSV read")
    warm_spark.sparkContext.parallelize.side_effect = AssertionError("unexpected warm Spark parallelize")
    warm_spark.createDataFrame.side_effect = AssertionError("unexpected warm Spark writer")
    warm_spark.read.parquet.return_value.select.return_value.distinct.return_value.collect.return_value = [Row(station="KJFK")]
    warm = aviation.prepare(warm_spark, root, config)
    assert warm["tables"] == cold["tables"]

    warm_spark.read.parquet.side_effect = AssertionError("unexpected warm Spark read")
    assert aviation.prepare_gold(warm_spark, root, rotation_dir / "gold", destination, warm) == (gold, coverage)
