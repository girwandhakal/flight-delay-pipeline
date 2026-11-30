"""Essential tests for BTS splits, download safety, cleaning, rolling events, block slack, and feature builds."""

from datetime import date, datetime, timedelta, timezone
import io
import json
from pathlib import Path
import zipfile

import pytest
from pyspark.sql import DataFrame, Row, functions as F

from scripts.bts import block_time as block
from scripts.bts import build_features as features_mod
from scripts.bts import clean as cleaning
from scripts.bts import download as bts_download
from scripts.bts import recent_delays as recent
from scripts.common.config import ROOT, read_config
from scripts.common.io import sha256, write_json


SPLITS = {
    "train": {"start_date": "2024-01-01", "end_date": "2024-09-30"},
    "val": {"start_date": "2024-10-01", "end_date": "2024-11-30"},
}


def _utc(*parts):
    return datetime(*parts, tzinfo=timezone.utc)


def _airports():
    return {
        code: [{"Origin": code, "time_zone": zone, "valid_from": "2023-01-01", "valid_to": "2026-01-01"}]
        for code, zone in (("JFK", "America/New_York"), ("LAX", "America/Los_Angeles"))
    }


def _raw_event(**changes):
    row = dict(
        FlightDate=date(2024, 1, 31),
        Reporting_Airline="AA",
        Flight_Number_Reporting_Airline="1",
        Origin="JFK",
        Dest="LAX",
        CRSDepTime="2300",
        CRSElapsedTime="360",
        DepTime="2330",
        DepDelay="30",
        ArrTime="0230",
        ArrDelay="30",
        Diverted="0",
        TaxiOut="40",
        WheelsOff="0010",
        Cancelled="0",
    )
    row.update(changes)
    return row


@pytest.mark.unit
@pytest.mark.parametrize(
    ("start_month", "end_month", "expected"),
    [
        ("2024-01", "2025-01", ("2024-09-30", "2024-11-30", "2025-01-31")),
        ("2024-01", "2026-01", ("2025-05-31", "2025-09-30", "2026-01-31")),
        ("2024-01", "2024-03", ("2024-01-31", "2024-02-29", "2024-03-31")),
    ],
)
def test_automatic_splits(tmp_path: Path, start_month: str, end_month: str, expected: tuple[str, str, str]) -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    config["datasets"]["bts"].update(start_month=start_month, end_month=end_month)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    splits = read_config(path)["splits"]
    assert tuple(splits) == ("train", "val", "test")
    assert tuple(split["end_date"] for split in splits.values()) == expected
    assert splits["train"]["start_date"] == f"{start_month}-01"
    for previous, following in (("train", "val"), ("val", "test")):
        day_after = date.fromisoformat(splits[previous]["end_date"]) + timedelta(days=1)
        assert splits[following]["start_date"] == day_after.isoformat()


@pytest.mark.unit
def test_automatic_splits_require_three_months(tmp_path: Path) -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    config["datasets"]["bts"].update(start_month="2024-01", end_month="2024-02")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="at least three BTS months"):
        read_config(path)


@pytest.mark.unit
def test_download_safety_resume_and_failure_isolation(tmp_path: Path, monkeypatch) -> None:
    # Verify zip-slip paths flatten safely, existing CSVs are skipped, and layer directories are initialized.
    settings = {"start_month": "2024-12", "end_month": "2025-01"}
    (tmp_path / "config.json").write_text(json.dumps({"datasets": {"bts": settings}}), encoding="utf-8")
    loaded = bts_download.load_config(tmp_path)

    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr("../../escape.csv", "a,b\n1,2\n")
    payload = content.getvalue()

    def response(*args, **kwargs):
        stream = io.BytesIO(payload)
        stream.headers = {"Content-Length": str(len(payload))}
        return stream

    calls = []
    monkeypatch.setattr(bts_download, "ROOT", tmp_path)
    monkeypatch.setattr(bts_download, "load_config", lambda *a, **kw: loaded)
    monkeypatch.setattr(bts_download, "urlopen", lambda *a, **kw: (calls.append(1), response())[1])

    assert bts_download.main() == 0
    assert len(calls) == 2
    for layer in ("bronze", "silver", "gold", "quarantine"):
        assert (tmp_path / "data" / layer / "bts").is_dir()
    assert len(list(tmp_path.rglob("*.csv"))) == 2
    assert bts_download.main() == 0
    assert len(calls) == 2

    # Failed extraction must leave the ZIP intact without partial CSVs.
    archive_path = tmp_path / "flights.zip"
    destination = archive_path.with_suffix(".csv")
    archive_path.write_bytes(payload)
    monkeypatch.setattr(bts_download.shutil, "copyfileobj", lambda *a, **kw: (_ for _ in ()).throw(OSError("write failed")))
    with pytest.raises(OSError):
        bts_download.extract_csv(archive_path, destination)
    assert archive_path.exists()
    assert not destination.exists()
    assert not destination.with_suffix(".csv.part").exists()

    # Month iteration validation and partial-month download continuation.
    assert list(bts_download.iter_months("2023-11", "2024-02")) == [(2023, 11), (2023, 12), (2024, 1), (2024, 2)]
    with pytest.raises(ValueError):
        list(bts_download.iter_months("2024-03", "2024-01"))


@pytest.mark.unit
def test_feature_freshness_checks_sources_references_policy_and_splits(tmp_path: Path) -> None:
    reference = tmp_path / "refs"
    reference.mkdir()
    (reference / "airports.csv").write_text("Origin,time_zone\nJFK,America/New_York\n", encoding="utf-8")
    sources = {"scope": ["2024-01-01", "2024-01-31"], "files": {"airports.csv": sha256(reference / "airports.csv")}}
    write_json(reference / "sources.json", sources)
    config = {
        "bts_features": {"rolling_window_minutes": 120},
        "splits": {"train": {"start_date": "2024-01-01", "end_date": "2024-01-31"}, "test": {"end_date": "2024-01-31"}},
        "datasets": {"bts": {"output_directory": "bronze", "start_month": "2024-01", "end_month": "2024-01"}},
        "origin_weather": {"reference_directory": "refs"},
    }
    bronze = tmp_path / "bronze/2024/01/events.csv"
    bronze.parent.mkdir(parents=True)
    bronze.write_text("events", encoding="utf-8")
    gold = tmp_path / "data/gold/bts"
    for split in config["splits"]:
        (gold / split).mkdir(parents=True)
        (gold / split / "_SUCCESS").touch()
    assert not recent.features_current(tmp_path, config)

    lookup = gold / recent.TAXI_BASELINE_FILE
    write_json(lookup, [])
    block_sidecar = gold / recent.BLOCK_TIME_SIDECAR
    write_json(block_sidecar, {})

    def save_manifest():
        write_json(
            gold / "_features.json",
            {
                **recent.feature_manifest(tmp_path, config),
                "block_time_sha256": sha256(block_sidecar),
                "taxi_baselines_sha256": sha256(lookup),
            },
        )

    save_manifest()
    assert recent.features_current(tmp_path, config)

    bronze.write_text("changed events", encoding="utf-8")
    assert not recent.features_current(tmp_path, config)
    save_manifest()

    silver = tmp_path / "data/silver/bts/2024/01/part.parquet"
    silver.parent.mkdir(parents=True)
    silver.write_bytes(b"synthetic fingerprint only")
    assert not recent.features_current(tmp_path, config)
    save_manifest()
    assert recent.features_current(tmp_path, config)

    write_json(lookup, [{"changed": True}])
    assert not recent.features_current(tmp_path, config)
    config["splits"]["val"] = {}
    assert not recent.features_current(tmp_path, config)

    config["bts_features"]["rolling_window_minutes"] = 60
    with pytest.raises(ValueError, match="must be 120"):
        recent.feature_policy(tmp_path, config)

    config["bts_features"]["rolling_window_minutes"] = 120
    (reference / "airports.csv").write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="Reference changed"):
        recent.feature_manifest(tmp_path, config)


def test_bts_cleaning_rules_and_quiet_mode(spark, tmp_path: Path, monkeypatch) -> None:
    bronze = tmp_path / "bronze" / "2024" / "01"
    bronze.mkdir(parents=True, exist_ok=True)
    silver = tmp_path / "silver"
    results = tmp_path / "results"

    lines = [
        "FlightDate,Reporting_Airline,Flight_Number_Reporting_Airline,Origin,Dest,CRSDepTime,CRSArrTime,CRSElapsedTime,Distance,Cancelled,Diverted,ArrDel15\n",
        "2024-01-01, AA , 101 , JFK , LAX , 600 , 930 , 330.0 , 2475.0 , 0.0 , 0.0 , 0.0 \n",
        "2024-01-01, AA , 102 , JFK , LAX , 700 , 1030 , 330.0 , 2475.0 , 1.0 , 0.0 ,     \n",
        "2024-01-01, AA , 103 , JFK , LAX , 800 , 1130 , 330.0 , 2475.0 , 0.0 , 1.0 ,     \n",
        "2024-01-01, AA , 104 , JFK , LAX , 900 , 1230 , 330.0 , 2475.0 , 0.0 , 0.0 ,     \n",
        "2024-01-01, AA ,     , JFK , LAX , 1000 , 1330 , 330.0 , 2475.0 , 0.0 , 0.0 , 0.0 \n",
        "2024-01-01, DL , 201 , ATL , ORD , 1200 , 1315 , 135.0 , 606.0 , 0.0 , 0.0 , 1.0 \n",
    ]
    (bronze / "sample.csv").write_text("".join(lines), encoding="utf-8")

    summary = cleaning.clean_bts_data(spark=spark, bronze_dir=tmp_path / "bronze", silver_dir=silver, results_dir=results)
    saved = json.loads((results / "results.json").read_text(encoding="utf-8"))["bts"]["cleaning"]
    assert len(saved) == len(summary) == 1
    assert [p.name for p in results.iterdir()] == ["results.json"]

    row = summary.iloc[0]
    assert (row["raw_records"], row["excluded_cancelled"], row["excluded_diverted"], row["excluded_missing_flight_num"], row["retained_records"]) == (6, 1, 1, 1, 2)

    cleaned_df = spark.read.parquet(str(silver / "*/*"))
    assert cleaned_df.count() == 2
    records = {r["Reporting_Airline"]: r for r in cleaned_df.collect()}
    assert records["AA"]["flight_id"] == "2024-01-01_AA_101_JFK_LAX_0600"
    assert records["AA"]["CRSDepTime"] == "0600"
    assert records["AA"]["ArrDel15"] == 0
    assert records["DL"]["ArrDel15"] == 1

    # Quiet mode must avoid writing or updating results.json.
    called = []
    monkeypatch.setattr(cleaning, "ROOT", tmp_path)
    monkeypatch.setattr(cleaning, "update_results", lambda *a, **kw: called.append(True))
    quiet = cleaning.clean_bts_data(
        spark, bronze_dir=tmp_path / "bronze", silver_dir=tmp_path / "quiet_silver",
        results_dir=tmp_path / "quiet_results", publish_results=False,
    )
    assert called == []
    assert quiet.iloc[0]["retained_records"] == 2
    assert not (tmp_path / "quiet_results").exists()


def test_rolling_boundaries_roles_self_exclusion_and_future_invariance(spark) -> None:
    cutoff = _utc(2024, 10, 1, 0, 30)
    epoch = int(cutoff.timestamp())
    flights = spark.createDataFrame(
        [("target", "JFK", "LAX", cutoff), ("empty", "XXX", "YYY", cutoff), ("invalid", "JFK", "LAX", None)],
        "flight_id string, Origin string, Dest string, _cutoff timestamp",
    )
    events = spark.createDataFrame(
        [
            ("lower", "JFK", "departure", epoch - 7200, 200.0),
            ("old", "JFK", "departure", epoch - 7201, 200.0),
            ("a", "JFK", "departure", epoch - 7199, -10.0),
            ("b", "JFK", "departure", epoch, 15.0),
            ("target", "JFK", "departure", epoch - 60, -1.0),
            ("future", "JFK", "departure", epoch + 1, 300.0),
            ("wrong-role", "JFK", "arrival", epoch, 100.0),
            ("c", "LAX", "arrival", epoch - 60, 30.0),
            ("d", "LAX", "arrival", epoch, 14.0),
            ("taxi-lower", "JFK", "taxi", epoch - 7200, 45.0),
            ("taxi-near", "JFK", "taxi", epoch - 7199, 10.0),
            ("taxi-at", "JFK", "taxi", epoch, 30.0),
            ("taxi-late", "JFK", "taxi", epoch - 60, 100.0),
            ("target", "JFK", "taxi", epoch - 960, 90.0),
            ("future", "JFK", "taxi", epoch + 1, 100.0),
        ],
        "flight_id string, airport string, role string, event_seconds long, minutes double",
    )
    rows = {r.flight_id: r for r in recent.add_recent_delays(flights, events).collect()}
    target = rows["target"]
    assert {"origin_departure_count_2h", "destination_arrival_count_2h", "origin_departure_taxi_out_count_2h"}.isdisjoint(target.asDict())
    assert target.origin_departure_delay_rate_2h == 0.5
    assert target.origin_departure_mean_delay_minutes_2h == 7.5
    assert target.destination_arrival_delay_rate_2h == 0.5
    assert target.destination_arrival_mean_delay_minutes_2h == 22.0
    assert target[recent.TAXI_MEAN] == pytest.approx(185 / 4)
    assert rows["empty"][recent.TAXI_MEAN] is None
    assert rows["empty"].origin_departure_delay_rate_2h is None
    assert all(rows["invalid"][c] is None for c in recent.ROLLING_FEATURES if c != recent.TAXI_SURGE)

    without_future = recent.add_recent_delays(flights, events.filter("flight_id != 'future'")).collect()
    assert {r.flight_id: r.asDict() for r in without_future} == {k: v.asDict() for k, v in rows.items()}


def test_raw_events_clocks_dst_and_holidays(spark) -> None:
    raw_rows = [
        _raw_event(),
        _raw_event(),
        _raw_event(Flight_Number_Reporting_Airline="2", Diverted="1"),
        _raw_event(Flight_Number_Reporting_Airline="3", ArrDelay=None),
        _raw_event(Flight_Number_Reporting_Airline="4", DepTime="9999", ArrTime="9999"),
        _raw_event(Flight_Number_Reporting_Airline="5", DepDelay="NaN", ArrDelay="Infinity"),
        _raw_event(Flight_Number_Reporting_Airline="6", DepTime="2331", ArrTime="0231"),
        _raw_event(Flight_Number_Reporting_Airline="7", CRSDepTime="23000"),
        _raw_event(Flight_Number_Reporting_Airline="8", ArrDelay=None),
        _raw_event(Flight_Number_Reporting_Airline="8", DepTime="0000", DepDelay="60", ArrDelay=None),
        _raw_event(Reporting_Airline=None),
        _raw_event(Flight_Number_Reporting_Airline=""),
        _raw_event(Flight_Number_Reporting_Airline="9", WheelsOff="0009", ArrDelay=None),
        _raw_event(Flight_Number_Reporting_Airline="10", Cancelled="1", ArrDelay=None),
    ]
    raw = spark.createDataFrame([{k: str(v) if v is not None else None for k, v in row.items()} for row in raw_rows])
    result = recent.build_events(raw, _airports()).collect()
    departures = [r for r in result if r.role == "departure"]
    arrivals = [r for r in result if r.role == "arrival"]
    taxis = [r for r in result if r.role == "taxi"]
    assert len(departures) == 5 and len(arrivals) == 1 and len(taxis) == 3
    assert all(r.minutes == 30 for r in departures + arrivals)
    assert all(r.minutes == 40 for r in taxis)
    assert all(r.event_seconds == int(_utc(2024, 2, 1, 5, 10).timestamp()) for r in taxis)
    assert arrivals[0].event_seconds == int(_utc(2024, 2, 1, 10, 30).timestamp())
    with pytest.raises(ValueError, match="BTS event columns missing"):
        recent.build_events(raw.drop("DepDelay"), _airports())

    # DST gap/repeat/2400 cutoff handling and historical airport validity windows.
    cutoff_rows = [
        ("gap", date(2024, 3, 10), "0230", "JFK"),
        ("repeat", date(2024, 11, 3), "0130", "JFK"),
        ("midnight", date(2024, 1, 1), "2400", "JFK"),
        ("unknown", date(2024, 1, 1), "1200", "XXX"),
    ]
    flights = spark.createDataFrame(cutoff_rows, "flight_id string, FlightDate date, CRSDepTime string, Origin string")
    cutoffs = {r.flight_id: r._cutoff.timestamp() if r._cutoff else None for r in recent.add_cutoffs(flights, _airports()).collect()}
    assert cutoffs == {"gap": None, "repeat": None, "midnight": _utc(2024, 1, 2, 5).timestamp(), "unknown": None}

    refs = _airports()
    refs["LAX"] = [{"time_zone": "America/Los_Angeles", "valid_from": "2024-02-01", "valid_to": "2025-01-01"}]
    assert recent.event_clocks(Row(**_raw_event()), refs) == ("2024-02-01T04:30:00Z", "2024-02-01T10:30:00Z")
    assert recent.event_clocks(Row(**_raw_event(CRSElapsedTime="10", ArrTime="2010", ArrDelay="0")), _airports()) == (
        "2024-02-01T04:30:00Z",
        None,
    )

    # Federal holidays including observed and year-boundary adjacent days.
    dates = [
        date(2024, 6, 19), date(2024, 7, 3), date(2024, 7, 4), date(2024, 7, 5),
        date(2024, 11, 28), date(2024, 2, 6), date(2021, 12, 31), date(2022, 1, 1),
        date(2021, 7, 4), date(2021, 7, 5),
    ]
    h_rows = {
        r.FlightDate: r
        for r in recent.add_holidays(spark.createDataFrame([(d,) for d in dates], "FlightDate date"), "2021-01-01", "2024-12-31").collect()
    }
    for d in (dates[0], dates[2], dates[4], *dates[6:]):
        assert h_rows[d].is_federal_holiday == 1
    assert h_rows[date(2024, 7, 3)].is_day_before_federal_holiday == 1
    assert h_rows[date(2024, 7, 5)].is_day_after_federal_holiday == 1
    assert all(h_rows[date(2024, 2, 6)][c] == 0 for c in recent.HOLIDAY_FEATURES)
    assert h_rows[date(2021, 12, 31)].is_day_before_federal_holiday == 1


def test_taxi_baselines_use_prior_training_snapshots(spark) -> None:
    data = [
        ("jan", date(2024, 1, 3), "train", "2024-01-03T20:00:00+00:00", 25.0),
        ("feb", date(2024, 2, 3), "train", "2024-02-03T20:00:00+00:00", 12.0),
        ("late", date(2024, 2, 29), "train", "2024-03-01T06:00:00+00:00", 2.0),
        ("pending", date(2024, 2, 29), "train", "2024-03-01T04:50:00+00:00", 3.0),
        ("val", date(2024, 3, 3), "val", "2024-03-03T20:00:00+00:00", 1.0),
    ]
    flights = spark.createDataFrame(data, "flight_id string, FlightDate date, split string, taken_off string, minutes double")
    events = flights.select(
        "flight_id", "minutes", F.lit("JFK").alias("airport"), F.lit("taxi").alias("role"),
        F.to_timestamp("taken_off").cast("long").alias("event_seconds"),
    )
    splits = {"train": {"start_date": "2024-01-01", "end_date": "2024-02-29"}, "val": {"start_date": "2024-03-01"}}
    rows = recent.compute_taxi_baselines(events, flights, splits, _airports()).collect()
    assert {row.taxi_snapshot: row.median_taxi_minutes for row in rows} == {"2024-02": 25.0, "evaluation": 12.0}


def test_block_duration_and_outbound_schedule_slack(spark) -> None:
    airports = {
        "JFK": [{"time_zone": "America/New_York", "valid_from": "2000-01-01", "valid_to": "2100-01-01"}],
        "ORD": [{"time_zone": "America/Chicago", "valid_from": "2000-01-01", "valid_to": "2100-01-01"}],
    }
    fields = [*recent.EVENT_COLUMNS, "CRSArrTime", "Cancelled", "_source_month"]
    base = dict(zip(fields, (
        "2024-01-05", "AA", "1", "JFK", "ORD", "2330", "120",
        "2330", "0", "0030", "0", "0", "0030", "0", "2024-01",
    )))
    cases = [
        {}, {}, {"Flight_Number_Reporting_Airline": "2"},
        {"Flight_Number_Reporting_Airline": "2", "ArrTime": "BAD"},
        {"Flight_Number_Reporting_Airline": "3", "Cancelled": "1"},
        {"Flight_Number_Reporting_Airline": "4", "Diverted": "1"},
        {"Flight_Number_Reporting_Airline": "6", "FlightDate": "2024-02-01"},
        {"Flight_Number_Reporting_Airline": "7", "FlightDate": "2024-03-10", "_source_month": "2024-03", "CRSDepTime": "0230", "DepTime": "0230"},
        {"Flight_Number_Reporting_Airline": "8", "ArrDelay": "-115", "ArrTime": "2235"},
        {"Flight_Number_Reporting_Airline": "9", "ArrDelay": "-110", "ArrTime": "2240"},
        {"Flight_Number_Reporting_Airline": "10", "ArrDelay": "1320", "ArrTime": "2230"},
        {"Flight_Number_Reporting_Airline": "11", "ArrDelay": "1321", "ArrTime": "2231"},
    ]
    raw = spark.createDataFrame([tuple((base | changes)[name] for name in fields) for changes in cases], fields)
    history, rejected = block.build_block_duration_history(raw, airports, SPLITS["train"])
    assert {r.flight_id.split("_")[2]: (r.reason, r._duration) for r in history.collect()} == {
        "1": ("usable", 120.0), "2": ("conflicting_identity", None),
        "3": ("invalid_or_ineligible_operation", None), "4": ("invalid_or_ineligible_operation", None),
        "7": ("invalid_or_ineligible_operation", None), "8": ("invalid_duration", 5.0),
        "9": ("usable", 10.0), "10": ("usable", 1440.0), "11": ("invalid_duration", 1441.0),
    }
    assert sum(r["count"] for r in rejected.collect()) == 1

    ny_airports = {
        origin: [{"time_zone": "America/New_York", "valid_from": "2000-01-01", "valid_to": "2100-01-01"}]
        for origin in ("JFK", "ORD")
    }
    hist_df = spark.createDataFrame(
        [(f"jan-{i}", "AA", "JFK", "ORD", date(2024, 1, 5), _utc(2024, 1, 5, 12), 80.0 if i < 40 else 100.0, "usable") for i in range(100)]
        + [(f"apr-{i}", "AA", "JFK", "ORD", date(2024, 4, 5), _utc(2024, 4, 5, 12), 160.0, "usable") for i in range(101)]
        + [(f"may-{i}", "AA", "JFK", "ORD", date(2024, 5, 5), _utc(2024, 5, 5, 12), 200.0, "usable") for i in range(203)]
        + [(f"sep-{i}", "AA", "JFK", "ORD", date(2024, 9, 29), _utc(2024, 9, 29, 12), 250.0, "usable") for i in range(405)]
        + [(f"overnight-{i}", "AA", "JFK", "ORD", date(2024, 9, 30), _utc(2024, 10, 1, 5), 300.0, "usable") for i in range(810)],
        "flight_id string, Reporting_Airline string, Origin string, Dest string, FlightDate date, _arrived timestamp, _duration double, reason string",
    )
    targets = spark.createDataFrame(
        [
            ("first", "AA", "JFK", "ORD", "train", date(2024, 1, 15), _utc(2024, 1, 15), 120.0, 0),
            ("feb", "AA", "JFK", "ORD", "train", date(2024, 2, 15), _utc(2024, 2, 15), 100.0, 1),
            ("may", "AA", "JFK", "ORD", "train", date(2024, 5, 15), _utc(2024, 5, 15), 170.0, 0),
            ("jun", "DL", "JFK", "ORD", "train", date(2024, 6, 15), _utc(2024, 6, 15), 195.0, 1),
            ("val", "AA", "JFK", "ORD", "val", date(2024, 10, 1), _utc(2024, 10, 1, 12), 260.0, 1),
            ("frozen", "AA", "JFK", "ORD", "test", date(2024, 12, 1), _utc(2024, 12, 1, 12), 260.0, 0),
            ("reverse", "AA", "ORD", "JFK", "val", date(2024, 10, 1), _utc(2024, 10, 1, 12), 100.0, 0),
            ("invalid", "AA", "JFK", "ORD", "val", date(2024, 10, 1), _utc(2024, 10, 1, 12), float("nan"), 0),
            ("null", "AA", "JFK", "ORD", "val", date(2024, 10, 1), None, 100.0, 0),
        ],
        "flight_id string, Reporting_Airline string, Origin string, Dest string, split string, FlightDate date, _cutoff timestamp, CRSElapsedTime double, ArrDel15 int",
    )
    value, flag = block.SLACK_FEATURES
    rows = block.add_outbound_schedule_slack(targets, hist_df, SPLITS, ny_airports).collect()
    assert {row.flight_id: (row[value], row[flag], row._block_reason, row.ArrDel15) for row in rows} == {
        "first": (None, 1, "no_prior_history", 0),
        "feb": (0.0, 0, "carrier_route", 1),
        "may": (10.0, 0, "carrier_route", 0),
        "jun": (-5.0, 0, "route", 1),
        "val": (10.0, 0, "carrier_route", 1),
        "frozen": (10.0, 0, "carrier_route", 0),
        "reverse": (None, 1, "insufficient_history", 0),
        "invalid": (None, 1, "invalid_scheduled_duration", 0),
        "null": (None, 1, "invalid_cutoff", 0),
    }


def test_bts_build_features_derivation_splitting_and_quiet_mode(spark, tmp_path: Path, monkeypatch) -> None:
    silver = tmp_path / "silver"
    gold = tmp_path / "gold"
    results = tmp_path / "results"
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    config["datasets"]["bts"].update(start_month="2024-01", end_month="2025-01")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    lines = [
        "flight_id,FlightDate,Reporting_Airline,Flight_Number_Reporting_Airline,Origin,Dest,CRSDepTime,CRSArrTime,CRSElapsedTime,Distance,ArrDel15,Cancelled,Diverted,source_file,Year,Month\n",
        "2024-01-01_AA_101_JFK_LAX_0600,2024-01-01,AA,101,JFK,LAX,0600,0930,330.0,2475.0,0,0,0,test.csv,2024,1\n",
        "2024-01-07_DL_202_ATL_ORD_2400,2024-01-07,DL,202,ATL,ORD,2400,0115,135.0,606.0,1,0,0,test.csv,2024,1\n",
        "2024-10-15_UA_303_JFK_DEN_1415,2024-10-15,UA,303,JFK,DEN,1415,1745,150.0,967.0,0,0,0,test.csv,2024,10\n",
        "2025-01-10_WN_404_MDW_BWI_2130,2025-01-10,WN,404,MDW,BWI,2130,0020,110.0,607.0,1,0,0,test.csv,2025,1\n",
    ]
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("".join(lines), encoding="utf-8")

    raw_df = (
        spark.read.csv(str(csv_file), header=True)
        .withColumn("FlightDate", F.to_date("FlightDate", "yyyy-MM-dd"))
        .withColumn("CRSElapsedTime", F.col("CRSElapsedTime").cast("double"))
        .withColumn("Distance", F.col("Distance").cast("double"))
        .withColumn("ArrDel15", F.col("ArrDel15").cast("int"))
        .withColumn("Cancelled", F.col("Cancelled").cast("int"))
        .withColumn("Diverted", F.col("Diverted").cast("int"))
        .withColumn("Year", F.col("Year").cast("int"))
        .withColumn("Month", F.col("Month").cast("int"))
    )
    silver_month = silver / "2024" / "01"
    silver_month.mkdir(parents=True, exist_ok=True)
    raw_df.write.mode("overwrite").parquet(str(silver_month))

    bronze = tmp_path / "bronze"
    raw_month = bronze / "2024/01"
    raw_month.mkdir(parents=True)
    raw_events = raw_df
    for name in ("DepTime", "DepDelay", "ArrTime", "ArrDelay", "TaxiOut", "WheelsOff"):
        raw_events = raw_events.withColumn(name, F.lit(None).cast("string"))
    earlier = (
        raw_events.filter("Flight_Number_Reporting_Airline = '101'")
        .withColumn("Flight_Number_Reporting_Airline", F.lit("999"))
        .withColumn("CRSDepTime", F.lit("0430"))
        .withColumn("CRSArrTime", F.lit("0700"))
        .withColumn("DepTime", F.lit("0500"))
        .withColumn("DepDelay", F.lit("30"))
        .withColumn("TaxiOut", F.lit("20"))
        .withColumn("WheelsOff", F.lit("0520"))
        .withColumn("ArrTime", F.lit("0730"))
        .withColumn("ArrDelay", F.lit("30"))
        .withColumn("ArrDel15", F.lit(None).cast("int"))
    )
    training_taxi = (
        raw_events.filter("Flight_Number_Reporting_Airline = '101'")
        .withColumn("DepTime", F.lit("0600"))
        .withColumn("DepDelay", F.lit("0"))
        .withColumn("TaxiOut", F.lit("10"))
        .withColumn("WheelsOff", F.lit("0610"))
    )
    validation_taxi = (
        raw_events.filter("Flight_Number_Reporting_Airline = '303'")
        .withColumn("Flight_Number_Reporting_Airline", F.lit("998"))
        .withColumn("CRSDepTime", F.lit("1300"))
        .withColumn("DepTime", F.lit("1300"))
        .withColumn("DepDelay", F.lit("0"))
        .withColumn("TaxiOut", F.lit("35"))
        .withColumn("WheelsOff", F.lit("1335"))
    )
    raw_events = raw_events.unionByName(earlier).unionByName(training_taxi).unionByName(validation_taxi)
    raw_events.coalesce(1).write.option("header", True).csv(str(raw_month / "events"))
    next((raw_month / "events").glob("*.csv")).rename(raw_month / "events.csv")

    summary = features_mod.build_features(
        spark=spark, silver_dir=silver, bronze_dir=bronze, gold_dir=gold, results_dir=results, config_path=config_path,
    )
    assert summary["split"].tolist() == ["train", "val", "test"]
    assert summary["total_flights"].tolist() == [2, 1, 1]

    train_df = spark.read.parquet(str(gold / "train"))
    val_df = spark.read.parquet(str(gold / "val"))
    test_df = spark.read.parquet(str(gold / "test"))
    assert val_df.first()["origin_departure_taxi_out_surge_2h"] == 25.0

    # Cohort identity must remain unchanged across splits.
    identity = ["flight_id", "FlightDate", "ArrDel15"]
    original = raw_df.select(*identity)
    enriched = train_df.unionByName(val_df).unionByName(test_df).select(*identity)
    assert original.exceptAll(enriched).count() == 0
    assert enriched.exceptAll(original).count() == 0

    train_records = {r["flight_id"]: r for r in train_df.collect()}
    aa = train_records["2024-01-01_AA_101_JFK_LAX_0600"]
    assert (aa["Month"], aa["DayOfWeek"], aa["DepHour"], aa["ArrHour"], aa["is_federal_holiday"]) == (1, 1, 6, 9, 1)
    assert aa["origin_departure_delay_rate_2h"] == 1.0
    assert aa["origin_departure_mean_delay_minutes_2h"] == 30.0
    assert aa["origin_departure_taxi_out_surge_2h"] == 8.0
    assert aa["destination_arrival_delay_rate_2h"] is None

    dl = train_records["2024-01-07_DL_202_ATL_ORD_2400"]
    assert (dl["DayOfWeek"], dl["DepHour"], dl["ArrHour"], dl["ArrDel15"]) == (7, 0, 1, 1)

    # Quiet mode must not aggregate labels or publish results.
    original_agg = DataFrame.agg
    aggregates = []

    def track_agg(frame, *expressions):
        aggregates.extend(str(expression) for expression in expressions)
        return original_agg(frame, *expressions)

    monkeypatch.setattr(DataFrame, "agg", track_agg)
    monkeypatch.setattr(features_mod, "update_results", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not publish")))
    quiet = features_mod.build_features(
        spark, silver_dir=silver, bronze_dir=bronze, gold_dir=tmp_path / "quiet_gold",
        results_dir=tmp_path / "quiet_results", config_path=config_path, publish_results=False,
    )
    assert quiet["total_flights"].tolist() == [2, 1, 1]
    assert "delayed_flights" not in quiet.columns
    assert all("ArrDel15" not in expr for expr in aggregates)
    assert not (tmp_path / "quiet_results").exists()
