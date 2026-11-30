"""Essential tests for surface weather decoding, reference provenance, LCDv2 cleaning, and origin/destination joins."""

import csv
from datetime import date, datetime, timedelta, timezone
import io
import json
import math
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest
from pyspark.sql import functions as F

from scripts.common import io as io_utils
from scripts.common.config import project_path
from scripts.common.io import sha256, write_json
from scripts.destination_weather import build_features as dest_features
from scripts.origin_weather import build_features as origin_features, clean, download
from scripts.origin_weather.measurements import (
    FEATURE_COLUMNS,
    INDICATOR_FLAGS,
    MISSING_FLAGS,
    NUMERIC_FEATURES,
    SOURCE_FIELDS,
    decode_weather,
)


HEADER = ["STATION", "DATE", "REPORT_TYPE", "REM", *SOURCE_FIELDS]


def _raw_csv(rows):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(HEADER)
    writer.writerows(list(row) + [""] * (len(HEADER) - len(row)) for row in rows)
    return stream.getvalue().encode("utf-8")


def _decode_report(**changes):
    values = dict(zip(SOURCE_FIELDS, [
        "20", "4", "16.093", "0.3", "8", "360", "70", "-2", "1013.2",
        "-RA:02 BR:1 |RA BR |RA", "FEW:02 15.24 BKN:07 6.1 OVC:08 12.19",
    ]))
    return decode_weather({**values, **changes})


def _origin_references():
    return (
        [{"Origin": "ORD", "time_zone": "America/Chicago", "valid_from": "2024-01-01", "valid_to": "2025-02-01"}],
        [{"Origin": "ORD", "station_id": "USW00094846", "valid_from": "2024-01-01", "valid_to": "2025-02-01", "method": "exact_icao_wban"}],
    )


def _dest_references():
    return (
        [{"Origin": "LAX", "time_zone": "America/Los_Angeles", "valid_from": "2023-01-01", "valid_to": "2026-01-01"}],
        [{"Origin": "LAX", "station_id": "USW00023174", "method": "exact", "valid_from": "2023-01-01", "valid_to": "2026-01-01"}],
    )


@pytest.mark.unit
def test_weather_decoder_fields_ranges_and_missing_defaults() -> None:
    result = _decode_report()
    assert len(SOURCE_FIELDS) == 11
    assert set(result) == set(FEATURE_COLUMNS)
    assert all(result[name] is not None and math.isfinite(result[name]) for name in NUMERIC_FEATURES)
    assert all(result[name] == 0 for name in MISSING_FLAGS)
    assert all(result[name] in (0, 1) for name in INDICATOR_FLAGS)
    assert result["origin_dew_point_c"] == -2
    assert result["origin_weather_rain"] == result["origin_weather_mist"] == 1
    assert result["origin_weather_snow"] == 0
    assert result["origin_cloud_cover_oktas"] == 8 and result["origin_cloud_ceiling_m"] == 610

    # Empty report must keep numeric values None rather than inventing zeros.
    empty = decode_weather({})
    assert all(empty[name] is None for name in NUMERIC_FEATURES)
    assert all(empty[name] == 1 for name in MISSING_FLAGS)
    assert all(empty[name] == 0 for name in INDICATOR_FLAGS)

    # Field-specific bounds and trace vs zero precipitation.
    ranged = _decode_report(
        HourlyDryBulbTemperature="-10",
        HourlyDewPointTemperature="-20",
        HourlyRelativeHumidity="101",
        HourlySeaLevelPressure="0",
    )
    assert (ranged["origin_temperature_c"], ranged["origin_dew_point_c"]) == (-10, -20)
    assert ranged["origin_relative_humidity_missing"] == 1 and ranged["origin_sea_level_pressure_missing"] == 1

    trace = _decode_report(HourlyPrecipitation="T")
    zero = _decode_report(HourlyPrecipitation="0.0")
    missing = _decode_report(HourlyPrecipitation="")
    assert trace["origin_precipitation_mm"] == zero["origin_precipitation_mm"] == 0
    assert trace["origin_precipitation_trace"] == 1 and zero["origin_precipitation_trace"] == 0
    assert missing["origin_precipitation_mm"] is None and missing["origin_precipitation_missing"] == 1


@pytest.mark.unit
@pytest.mark.parametrize("token", [None, "", "12.3s", "*", "NaN", "inf", "1e2", "-1"])
def test_weather_decoder_rejects_bad_numeric_tokens(token) -> None:
    result = _decode_report(HourlyWindGustSpeed=token)
    assert result["origin_wind_gust_speed_ms"] is None
    assert result["origin_wind_gust_speed_missing"] == 1


@pytest.mark.unit
def test_weather_decoder_wind_codes_and_sky_ceilings() -> None:
    north = _decode_report(HourlyWindDirection="360")
    east = _decode_report(HourlyWindDirection="090")
    calm = _decode_report(HourlyWindDirection="000", HourlyWindSpeed="0")
    variable = _decode_report(HourlyWindDirection="VRB")
    assert north["origin_wind_direction_sin"] == pytest.approx(0, abs=1e-12) and north["origin_wind_direction_cos"] == 1
    assert east["origin_wind_direction_sin"] == 1
    for val, flag in ((calm, "origin_wind_calm"), (variable, "origin_wind_variable")):
        assert val[flag] == 1 and val["origin_wind_direction_missing"] == 0
        assert val["origin_wind_direction_sin"] == val["origin_wind_direction_cos"] == 0
    for bad in ("", "000", "361", "-1", "90s"):
        res = _decode_report(HourlyWindDirection=bad)
        assert res["origin_wind_direction_missing"] == 1 and res["origin_wind_direction_cos"] is None

    # Simultaneous weather conditions, automated vs manual numeric codes, and partial tokens.
    multi = _decode_report(HourlyPresentWeatherType="-TSRASN:03 FZFG:2 |TS RA SN FG |")
    for name in ("rain", "snow", "thunderstorm", "freezing", "fog"):
        assert multi["origin_weather_" + name] == 1
    assert _decode_report(HourlyPresentWeatherType="|41|")["origin_weather_unknown_precipitation"] == 1
    assert _decode_report(HourlyPresentWeatherType="||41")["origin_weather_fog"] == 1
    mixed = _decode_report(HourlyPresentWeatherType="||RA:68")
    assert mixed["origin_weather_rain"] == mixed["origin_weather_snow"] == 1
    partial = _decode_report(HourlyPresentWeatherType="RA |03|")
    assert partial["origin_weather_rain"] == 1 and partial["origin_weather_type_missing"] == 1 and partial["origin_weather_snow"] is None

    # Clear sky / no-ceiling is distinct from missing ceiling or bad cloud tokens.
    clear = _decode_report(HourlySkyConditions="CLR:00")
    few = _decode_report(HourlySkyConditions="FEW:02 76.2 SCT:04 91.44")
    for res in (clear, few):
        assert res["origin_cloud_no_ceiling"] == 1 and res["origin_cloud_ceiling_m"] is None
        assert res["origin_sky_conditions_missing"] == res["origin_cloud_ceiling_missing"] == 0
    obscured = _decode_report(HourlySkyConditions="VV:09 0.91")
    assert obscured["origin_cloud_obscured"] == 1 and obscured["origin_cloud_ceiling_m"] == 91
    assert _decode_report(HourlySkyConditions="BKN:07")["origin_cloud_ceiling_missing"] == 1
    for bad_sky in ("", "BKN:07 1.0s", "OVC:02 1.0", "garbage"):
        res = _decode_report(HourlySkyConditions=bad_sky)
        assert res["origin_sky_conditions_missing"] == 1 and res["origin_cloud_no_ceiling"] == 0


@pytest.mark.unit
def test_reference_checksums_dst_clocks_and_download_resume(tmp_path: Path, monkeypatch) -> None:
    # CRLF/LF changes preserve reference checksums while content edits fail validation.
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    target = ref_dir / "airports.csv"
    target.write_bytes(b"Origin\r\nORD\r\n")
    write_json(ref_dir / "sources.json", {"origins": ["ORD"], "scope": ["2024-01-01", "2025-01-31"], "files": {"airports.csv": sha256(target)}})
    monkeypatch.setattr(download, "fetch", Mock(side_effect=AssertionError("unexpected fetch")))
    target.write_bytes(b"Origin\nORD\n")
    download.prepare_references(["ORD"], ref_dir, "2024-01-01", "2025-01-31")
    target.write_bytes(b"Origin\nLAX\n")
    with pytest.raises(ValueError, match="Reference changed: airports.csv"):
        download.prepare_references(["ORD"], ref_dir, "2024-01-01", "2025-01-31")

    # Destination parent validation also detects mutated origin reference files.
    parent = tmp_path / "data/gold/bts_origin_weather/fixture"
    for split in ("train", "val", "test"):
        (parent / split).mkdir(parents=True)
        (parent / split / "_SUCCESS").touch()
    metadata = {
        "policy": {},
        "splits": dict.fromkeys(("train", "val", "test")),
        "weather_columns": origin_features.WEATHER_NUMERIC + origin_features.WEATHER_FLAGS,
        "bts_input_files": [],
        "reference_sources": json.loads((ref_dir / "sources.json").read_text(encoding="utf-8")),
        "source_contract": {"timestamp_basis": "metar_verified_utc_or_local_standard"},
    }
    write_json(parent / "_metadata.json", metadata)
    monkeypatch.setattr(dest_features, "ROOT", tmp_path)
    monkeypatch.setattr(dest_features, "bts_fingerprints", lambda *a, **kw: [])
    with pytest.raises(ValueError, match="Origin reference changed: airports.csv"):
        dest_features.validate_parent(parent, {"reference_directory": ref_dir}, {}, metadata)
    monkeypatch.undo()

    # DST gap/repeat/2400/invalid local_cutoff rules.
    assert origin_features.local_cutoff(date(2024, 7, 1), "1200", "America/Chicago")[0] == datetime(2024, 7, 1, 17)
    assert origin_features.local_cutoff(date(2024, 12, 31), "2400", "America/Chicago")[0] == datetime(2025, 1, 1, 6)
    assert origin_features.local_cutoff(date(2024, 3, 10), "0230", "America/Chicago")[1] == "invalid_cutoff"
    assert origin_features.local_cutoff(date(2024, 11, 3), "0130", "America/Chicago")[1] == "invalid_cutoff"
    assert origin_features.local_cutoff(date(2024, 1, 1), "2460", "America/Chicago")[1] == "invalid_cutoff"

    # Download resume skips checksum/CSV scans and distinguishes 404 from transfer failure.
    dl_dir = tmp_path / "dl"
    req = [("USW00094846", 2024, "America/Chicago")]
    payload = b"CSV content is checked during cleaning"

    def response(*args, **kwargs):
        stream = io.BytesIO(payload)
        stream.headers = {"Content-Length": str(len(payload))}
        return stream

    net_mock = Mock(side_effect=response)
    monkeypatch.setattr(io_utils, "urlopen", net_mock)
    monkeypatch.setattr(io_utils, "sha256", Mock(side_effect=AssertionError("Unexpected checksum scan")))
    assert download.download_weather(req, dl_dir)["complete"]
    assert download.download_weather(req, dl_dir)["complete"]
    assert net_mock.call_count == 1

    err_dir = tmp_path / "dl_err"
    monkeypatch.setattr(download, "fetch", Mock(side_effect=HTTPError("url", 404, "missing", {}, None)))
    res_404 = download.download_weather(req, err_dir)
    assert next(iter(res_404["files"].values()))["status"] == "unavailable"
    monkeypatch.setattr(download, "fetch", Mock(side_effect=OSError("transfer failed")))
    with pytest.raises(OSError, match="transfer failed"):
        download.download_weather(req, err_dir)
    with pytest.raises(ValueError, match="inside"):
        project_path(tmp_path, "../escape")


@pytest.mark.unit
def test_prepare_references_caps_isd_end_at_history_freeze_date(tmp_path: Path, monkeypatch) -> None:
    ref_dir = tmp_path / "refs_isd"
    payloads = {
        download.SOURCES["airports.dat"]: (
            '1,"Allentown","Allentown","US","ABE","KABE",40.6521,-75.4408,0,0,"A","America/New_York"\n'
            '2,"Closed Airport","Nowhere","US","XYZ","KXYZ",35.0,-80.0,0,0,"A","America/New_York"\n'
        ).encode("utf-8"),
        download.SOURCES["isd_history.csv"]: (
            "USAF,WBAN,STATION NAME,CTRY,STATE,ICAO,LAT,LON,ELEV(M),BEGIN,END\n"
            "725170,14737,ALLENTOWN,US,PA,KABE,40.652,-75.441,118.9,19950101,20250825\n"
            "999999,03047,NON AIRPORT,US,AK,,60.000,-150.000,10.0,20000101,20250828\n"
            "723000,99998,OLD STATION,US,NC,KXYZ,35.000,-80.000,100.0,19950101,20200101\n"
        ).encode("utf-8"),
        download.SOURCES["lcd_stations.txt"]: (
            "USW00014737  40.6520  -75.4410  118.9    ALLENTOWN\n"
            "USW00099998  35.0000  -80.0000  100.0    OLD STATION\n"
        ).encode("utf-8"),
    }

    def fake_fetch(url, target):
        temp = target.with_suffix(".tmp")
        temp.parent.mkdir(parents=True, exist_ok=True)
        temp.write_bytes(payloads[url])
        return temp

    monkeypatch.setattr(download, "fetch", fake_fetch)
    download.prepare_references(["ABE", "XYZ"], ref_dir, "2024-01-01", "2026-01-31")
    _, mappings = origin_features.load_references(ref_dir)
    assert [(m["Origin"], m["station_id"]) for m in mappings] == [("ABE", "USW00014737")]
    sources = json.loads((ref_dir / "sources.json").read_text(encoding="utf-8"))
    assert sources["isd_history_max_end"] == "20250828"


def test_origin_cleaning_quarantine_and_station_year_cache(spark, tmp_path: Path) -> None:
    rows = [
        ["USW00094846", "2024-07-01T00:51:00", "FM-15", "METAR KORD 010651Z", "20.0", "0", "16.093"],
        ["USW00094846", "2024-07-01T00:51:00", "FM-16", "SPECI KORD 010651Z", "21.0", "3", "1.5V"],
        ["USW00094846", "2024-07-01T01:51:00", "FM-15", "KORD 010751Z", "20.0s", "1", "2.5V"],
        ["USW00094846", "2024-07-01T02:51:00", "FM-15", "KORD 010951Z", "20.0", "1", "3"],
        ["USW00094846", "2024-07-01T08:51:00", "FM-15", "METAR KORD 010851Z", "19.0", "2", "3"],
        ["USW00094846", "2024-07-01T00:00:00", "SOD", "", "", "", ""],
    ]
    bronze = tmp_path / "bronze"
    (bronze / "2024").mkdir(parents=True)
    (bronze / "2024/LCD_USW00094846_2024.csv").write_bytes(_raw_csv(rows))
    manifest = {
        "complete": True,
        "timestamp_basis": "local_standard",
        "units": {"temperature": "C", "wind_speed": "m/s", "visibility": "km"},
        "files": {"ord": {"status": "verified", "station_id": "USW00094846", "year": 2024, "time_zone": "America/Chicago"}},
    }
    clean_data = clean.clean_weather(
        spark, bronze, tmp_path / "silver/s1", tmp_path / "quarantine/q1", manifest, tmp_path / "report"
    )
    result = clean_data.orderBy("observation_utc").collect()
    assert len(result) == 3
    utc_clocks = [r.utc for r in clean_data.select(F.date_format("observation_utc", "yyyy-MM-dd HH:mm").alias("utc")).orderBy("utc").collect()]
    assert utc_clocks == ["2024-07-01 06:51", "2024-07-01 07:51", "2024-07-01 08:51"]
    assert result[0].origin_wind_speed_ms == 0
    assert result[1].origin_temperature_c is None
    quality = json.loads((tmp_path / "report/_metadata.json").read_text(encoding="utf-8"))["quality"]
    assert (quality["invalid_rows"], quality["duplicate_observations"]) == (1, 1)

    # Incremental station additions must reuse cached station-years without re-quarantining prior stations.
    (bronze / "2024/LCD_USW00014732_2024.csv").write_bytes(_raw_csv([
        ["USW00014732", "2024-01-01T17:50:00", "FM-15", "METAR KLGA 011750Z", "20.0", "4", "16.093"],
    ]))
    dest_manifest = {
        **manifest,
        "files": {
            **manifest["files"],
            "lga": {"status": "downloaded", "station_id": "USW00014732", "year": 2024, "time_zone": "America/New_York"},
        },
    }
    expanded = clean.clean_weather(
        spark, bronze, tmp_path / "silver/s2", tmp_path / "quarantine/q2", dest_manifest, tmp_path / "report2"
    )
    assert expanded.count() == 4
    assert spark.read.parquet(str(tmp_path / "quarantine/q2")).count() == 0


def test_origin_left_join_boundaries_expanded_fields_and_cohort(spark, tmp_path: Path, monkeypatch) -> None:
    flights = spark.createDataFrame(
        [
            ("a", date(2024, 1, 1), "ORD", "1200", "train", 0),
            ("b", date(2024, 1, 1), "ORD", "1200", "train", 1),
            ("c", date(2024, 1, 1), "XXX", "1200", "train", 0),
        ],
        "flight_id string, FlightDate date, Origin string, CRSDepTime string, split string, ArrDel15 int",
    )
    cutoffs = origin_features.build_flight_cutoffs(spark, flights, _origin_references()).withColumn(
        "parent_payload", F.repeat(F.col("flight_id"), 4096)
    )
    weather = spark.createDataFrame(
        [
            ("USW00094846", datetime(2024, 1, 1, 16, tzinfo=timezone.utc), "old", 1.0, 2.0, 3.0),
            ("USW00094846", datetime(2024, 1, 1, 17, 45, tzinfo=timezone.utc), "eligible", 4.0, 5.0, None),
            ("USW00094846", datetime(2024, 1, 1, 17, 46, tzinfo=timezone.utc), "within_15_minutes", 9.0, 9.0, 9.0),
            ("USW00094846", datetime(2024, 1, 1, 18, tzinfo=timezone.utc), "at_departure", 6.0, 7.0, None),
            ("USW00094846", datetime(2024, 1, 1, 18, 1, tzinfo=timezone.utc), "future", 9.0, 9.0, 9.0),
        ],
        "station_id string, observation_utc timestamp, source_file string, origin_temperature_c double, origin_wind_speed_ms double, origin_visibility_km double",
    )
    decoded = decode_weather({"HourlyDryBulbTemperature": "4", "HourlyWindSpeed": "5"})
    for name in FEATURE_COLUMNS:
        if name not in weather.columns:
            weather = weather.withColumn(name, F.lit(decoded[name]).cast("double" if name in NUMERIC_FEATURES else "int"))

    joined = origin_features.build_origin_features(cutoffs, weather, {"files": {}}).cache()
    try:
        origin_features.validate_cohort(flights, joined)
        rows = {row.flight_id: row for row in joined.collect()}
        assert rows["a"].source_file == "at_departure"
        assert rows["a"].origin_available_utc == rows["a"].scheduled_departure_utc
        assert rows["a"].origin_visibility_missing == 1
        assert rows["b"].origin_weather_age_minutes == 0
        assert rows["c"].origin_weather_missing == 1
        assert {k: r.parent_payload for k, r in rows.items()} == {k: k * 4096 for k in ("a", "b", "c")}
        with pytest.raises(ValueError, match="cohort"):
            origin_features.validate_cohort(flights, joined.withColumn("ArrDel15", F.lit(1)))
    finally:
        joined.unpersist()

    # Verify station-year spanning across UTC/local midnight boundaries.
    boundary_cutoffs = spark.createDataFrame(
        [("USW00003937", "America/Chicago", datetime(2025, 1, 1, 1))],
        "origin_station_id string, origin_time_zone string, scheduled_departure_utc timestamp",
    )
    assert origin_features.required_station_years(boundary_cutoffs, 120, "origin") == [
        ("USW00003937", 2024, "America/Chicago"),
        ("USW00003937", 2025, "America/Chicago"),
    ]

    # End-to-end flow from CSV cleaning (plus warm reuse) into finite training features.
    values = dict(zip(SOURCE_FIELDS, ["20", "4", "16.093", "T", "8", "090", "70", "-2", "1013.2", "-RA:02 FG:2 |RA FG |RA", "BKN:07 0.91"]))
    source = tmp_path / "flow/bronze/2024/LCD_USW00094846_2024.csv"
    source.parent.mkdir(parents=True)
    source.write_bytes(_raw_csv([["USW00094846", "2024-01-01T17:50:00", "FM-15", "METAR KORD 011750Z", *[values[n] for n in SOURCE_FIELDS]]]))
    manifest = {
        "complete": True,
        "timestamp_basis": "unvalidated",
        "units": {},
        "files": {"fixture": {"station_id": "USW00094846", "year": 2024, "time_zone": "America/Chicago", "status": "downloaded"}},
    }
    obs = clean.clean_weather(spark, tmp_path / "flow/bronze", tmp_path / "flow/silver", tmp_path / "flow/q", manifest, tmp_path / "flow/silver")
    monkeypatch.setattr(spark, "createDataFrame", Mock(side_effect=AssertionError("Unexpected reclean")))
    reused = clean.clean_weather(spark, tmp_path / "flow/bronze", tmp_path / "flow/reused", tmp_path / "flow/unused_q", manifest, tmp_path / "flow/reused")
    assert reused.collect() == obs.collect() and not (tmp_path / "flow/unused_q").exists()


def test_destination_cutoffs_bounds_sort_merge_and_cohort(spark) -> None:
    flights = spark.createDataFrame(
        [
            ("west", "LAX", date(2024, 1, 1), datetime(2024, 1, 1, 1, tzinfo=timezone.utc)),
            ("transition", "LAX", date(2024, 1, 1), datetime(2024, 1, 1, 8, 30, tzinfo=timezone.utc)),
            ("east", "TKO", date(2023, 12, 31), datetime(2023, 12, 31, 20, tzinfo=timezone.utc)),
            ("invalid", "LAX", date(2024, 1, 1), None),
            ("missing", "XXX", date(2024, 1, 1), datetime(2024, 1, 1, 1)),
            ("badzone", "BAD", date(2024, 1, 1), datetime(2024, 1, 1, 1)),
        ],
        "flight_id string, Dest string, FlightDate date, scheduled_departure_utc timestamp",
    )
    airports, mappings = _dest_references()
    mappings[0]["valid_to"] = "2024-01-01"
    for code, zone in (("TKO", "Asia/Tokyo"), ("BAD", "Invalid/Zone")):
        airports.append({**airports[0], "Origin": code, "time_zone": zone})
        mappings.append({**mappings[0], "Origin": code, "valid_from": "2024-01-01", "valid_to": "2026-01-01"})

    rows = {row.flight_id: row for row in dest_features.build_destination_cutoffs(spark, flights, (airports, mappings)).collect()}
    assert rows["west"].destination_station_id == "USW00023174"
    assert rows["east"].destination_time_zone == "Asia/Tokyo"
    for key in ("invalid", "missing", "badzone", "transition"):
        assert rows[key].destination_station_id is None

    # Bounds [0, 120] minutes, SortMergeJoin plan enforcement, and cohort preservation.
    instant = datetime(2024, 1, 1, 18)
    ages = (0, 14, 15, 120, 121, -1)
    flight_rows = [(f"ok_{age}", "LAX", instant + timedelta(minutes=age), "keep origin", 123.0) for age in ages] + [
        ("unmapped", "XXX", instant, "keep missing", 456.0),
        ("null_destination", None, instant, "keep null destination", 456.0),
        ("invalid", "LAX", None, "keep invalid", 789.0),
    ]
    parent = spark.createDataFrame(
        flight_rows, "flight_id string, Dest string, scheduled_departure_utc timestamp, source_file string, origin_temperature_c double"
    )
    cutoffs = dest_features.build_destination_cutoffs(spark, parent, _dest_references())
    decoded = decode_weather({"HourlyPresentWeatherType": "AU:RA SN", "HourlySkyConditions": "BKN:02 10", "HourlyPrecipitation": "T"})
    schema = "station_id string, observation_utc timestamp, source_file string, REM string, " + ", ".join(
        f"{name} {'double' if name in NUMERIC_FEATURES else 'int'}" for name in FEATURE_COLUMNS
    )
    observations = spark.createDataFrame([("USW00023174", instant, "selected", "raw", *[decoded[n] for n in FEATURE_COLUMNS])], schema)
    enriched = dest_features.build_destination_features(cutoffs, observations, {"files": {}}).cache()
    try:
        plan = enriched._jdf.queryExecution().executedPlan().toString()
        assert "SortMergeJoin" in plan and "BroadcastHashJoin" not in plan and "BroadcastNestedLoopJoin" not in plan
        out = {row.flight_id: row for row in enriched.collect()}
        for age in ages:
            row = out[f"ok_{age}"]
            matched = 0 <= age <= 120
            assert row.destination_weather_missing == int(not matched)
            assert row.origin_temperature_c == 123.0
            if matched:
                assert row.destination_weather_age_minutes == age
            else:
                assert all(row[name] is None for name in dest_features.DESTINATION_WEATHER_NUMERIC)
        assert out["invalid"].destination_weather_match_status == "invalid_cutoff"
        assert out["unmapped"].destination_weather_match_status == "unmapped_airport"
        assert out["null_destination"].destination_weather_match_status == "unmapped_airport"
        dest_features.validate_destination_cohort(parent, enriched)
        with pytest.raises(ValueError, match="observation"):
            dest_features.validate_destination_cohort(
                parent,
                enriched.withColumn("destination_observation_utc", F.col("scheduled_departure_utc") + F.expr("INTERVAL 1 MINUTE")),
            )
    finally:
        enriched.unpersist()
