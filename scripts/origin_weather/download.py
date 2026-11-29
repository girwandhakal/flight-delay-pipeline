"""Acquire airport references and NOAA LCDv2 station-year files."""

import csv
from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Union
from urllib.error import HTTPError
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tqdm import tqdm

from scripts.common.config import ROOT, load_config, project_path
from scripts.common.io import fetch, reference_matches, sha256, write_json
from scripts.common.spark import get_spark_session
from .measurements import SOURCE_FIELDS, UNITS

BASE_URL = "https://www.ncei.noaa.gov/oa/local-climatological-data/v2"
SOURCES = {
    "airports.dat": "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat",
    "isd_history.csv": "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv",
    "lcd_stations.txt": BASE_URL + "/doc/lcdv2-station-list.txt",
}
REPORTS = ["FM-15", "FM-16"]


def haversine_distance_km(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
) -> float:
    """Calculate the great-circle distance between two coordinate pairs in kilometers."""
    lat1, lat2 = math.radians(lat1_deg), math.radians(lat2_deg)
    dlat = lat2 - lat1
    dlon = math.radians(lon2_deg - lon1_deg)
    arc = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 12742 * math.asin(min(1.0, math.sqrt(arc)))


def prepare_references(
    origins: list[str],
    directory: Union[str, Path],
    start_date: str,
    end_date: str,
    prefix: str = "origin",
) -> None:
    """Download OpenFlights and NOAA metadata to construct airport-to-station mappings."""
    if prefix not in ("origin", "destination"):
        raise ValueError("Weather role must be origin or destination.")
    directory = Path(directory)
    if (directory / "sources.json").exists():
        evidence = json.loads((directory / "sources.json").read_text())
        if evidence["origins"] != sorted(origins) or evidence["scope"] != [
            start_date,
            end_date,
        ]:
            raise ValueError("Reference scope changed; use a new reference_directory.")
        for name, checksum in evidence["files"].items():
            if not reference_matches(directory / name, checksum):
                raise ValueError(f"Reference changed: {name}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    evidence = {}
    for name, url in SOURCES.items():
        target = directory / name
        temporary = fetch(url, target)
        temporary.replace(target)
        evidence[name] = {"url": url, "sha256": sha256(target)}
    with (directory / "airports.dat").open(encoding="utf-8", newline="") as stream:
        airports = list(csv.reader(stream))
    with (directory / "isd_history.csv").open(encoding="utf-8", newline="") as stream:
        history = list(csv.DictReader(stream))
    # NOAA froze isd-history.csv in late Aug 2025 (US airports end 20250825-20250827, a few non-airports 20250828).
    max_history_end = max((row["END"] for row in history if row.get("END")), default="")
    freeze_floor = (
        (datetime.strptime(max_history_end, "%Y%m%d").date() - timedelta(days=7)).strftime("%Y%m%d")
        if max_history_end
        else ""
    )
    required_end = (
        min(end_date.replace("-", ""), freeze_floor)
        if max_history_end
        else end_date.replace("-", "")
    )
    stations = {
        line[:11]: line
        for line in (directory / "lcd_stations.txt").read_text().splitlines()
    }
    end_exclusive = (date.fromisoformat(end_date) + timedelta(days=1)).isoformat()
    airport_rows, mapping_rows = [], []
    for origin in sorted(origins):
        # OpenFlights airports.dat fields:
        # [1]=Name, [4]=IATA/Origin, [5]=ICAO, [6]=Latitude, [7]=Longitude, [11]=Timezone
        candidates = [row for row in airports if row[4] == origin and row[11] != "\\N"]
        if len(candidates) != 1:
            continue
        airport = candidates[0]
        airport_name, airport_icao = airport[1], airport[5]
        airport_lat, airport_lon = float(airport[6]), float(airport[7])
        airport_tz = airport[11]
        try:
            ZoneInfo(airport_tz)
        except (ZoneInfoNotFoundError, ValueError):
            if prefix == "destination":
                continue
            raise
        airport_rows.append(
            [
                origin,
                airport_name,
                airport_icao,
                airport[6],
                airport[7],
                airport_tz,
                start_date,
                end_exclusive,
            ]
        )
        matches = {}
        for station in history:
            if station["ICAO"] != airport_icao or station["WBAN"] == "99999":
                continue
            station_id = "USW000" + station["WBAN"]
            if (
                station_id not in stations
                or station["BEGIN"] > start_date.replace("-", "")
                or station["END"] < required_end
            ):
                continue
            # NOAA LCD station inventory fixed-width format:
            # line[12:20] = latitude, line[21:30] = longitude
            line = stations[station_id]
            st_lat, st_lon = float(line[12:20]), float(line[21:30])
            distance = haversine_distance_km(airport_lat, airport_lon, st_lat, st_lon)
            # Exact ICAO linkage and a <= 5 km distance check avoid a nearest-station fallback.
            if distance <= 5:
                matches[station_id] = round(distance, 3)
        if len(matches) == 1:
            station_id, distance = next(iter(matches.items()))
            mapping_rows.append(
                [
                    origin,
                    station_id,
                    start_date,
                    end_exclusive,
                    "exact_icao_wban",
                    distance,
                ]
            )
    for name, fields, rows in [
        (
            "airports.csv",
            [
                "Origin",
                "name",
                "icao",
                "latitude",
                "longitude",
                "time_zone",
                "valid_from",
                "valid_to",
            ],
            airport_rows,
        ),
        (
            "airport_station.csv",
            ["Origin", "station_id", "valid_from", "valid_to", "method", "distance_km"],
            mapping_rows,
        ),
    ]:
        with (directory / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
    write_json(
        directory / "sources.json",
        {
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "sources": evidence,
            "origins": sorted(origins),
            "scope": [start_date, end_date],
            "files": {
                name: sha256(directory / name)
                for name in ("airports.csv", "airport_station.csv")
            },
            "isd_history_max_end": max_history_end,
            "mapping_policy": "Unique exact ICAO/WBAN linkage, LCD inventory location within 5 km, ISD history covering study dates (capped at max ISD END date when study extends past ISD freeze); ambiguous mappings stay absent.",
            "limitations": "Current OpenFlights airport/time-zone metadata does not establish historical metadata publication availability; ISD history stopped updating after its max END date while LCDv2 station files continue. OpenFlights data is ODbL; NOAA data is public domain.",
        },
    )


def standard_offset(zone: str, year: int) -> int:
    """Return local standard time offset (seconds) for Northern Hemisphere airports.

    Compares Jan 1 (winter) and Jul 1 (summer) offsets; standard time is the minimum.
    """
    return int(
        min(
            datetime(year, month, 1, tzinfo=ZoneInfo(zone)).utcoffset().total_seconds()
            for month in (1, 7)
        )
    )


def download_weather(
    requests: list[tuple[str, int, str]],
    directory: Union[str, Path],
) -> dict[str, Any]:
    """Download NOAA LCDv2 CSV files for the requested station-years and write manifest."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {
            "provider": "NOAA",
            "product": "LCDv2",
            "timestamp_basis": "local_standard",
            "units": {"temperature": "C", "wind_speed": "m/s", "visibility": "km"},
            "files": {},
        }
    )
    requests = sorted(set(requests))
    zones = {(entry["station_id"], entry["year"]): entry["time_zone"] for entry in manifest["files"].values()}
    for station, year, zone in requests:
        if not re.fullmatch(r"[A-Z0-9]{11}", station) or not 1900 <= year <= 2100:
            raise ValueError("Invalid station/year request.")
        ZoneInfo(zone)
        previous = zones.setdefault((station, year), zone)
        if previous != zone:
            raise ValueError(f"Conflicting station time zones: {station}/{year}")
    manifest["timestamp_basis"] = "unvalidated"
    manifest["units"] = UNITS.copy()
    manifest["weather_fields"] = SOURCE_FIELDS
    manifest["complete"] = False
    write_json(manifest_path, manifest)
    for station_id, year, time_zone in tqdm(
        requests, desc="Weather files", unit="file"
    ):
        name = f"{year}/LCD_{station_id}_{year}.csv"
        target = directory / name
        url = f"{BASE_URL}/access/{year}/LCD_{station_id}_{year}.csv"
        entry = {
            "station_id": station_id,
            "year": year,
            "time_zone": time_zone,
            "url": url,
        }
        if target.exists():
            entry.update(status="downloaded", bytes=target.stat().st_size)
            manifest["files"][name] = entry
            tqdm.write(f"Reusing weather file {target} because it already exists.")
            continue
        temporary = None
        started = time.monotonic()
        tqdm.write(f"Downloading weather file {target} from {url}")
        try:
            temporary = fetch(url, target)
            entry.update(
                status="downloaded",
                bytes=temporary.stat().st_size,
            )
            temporary.replace(target)
        except HTTPError as error:
            if error.code != 404:
                raise
            entry["status"] = "unavailable"
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        entry["retrieved_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["files"][name] = entry
        write_json(manifest_path, manifest)
        elapsed = time.monotonic() - started
        if entry["status"] == "unavailable":
            tqdm.write(f"Weather file {target} is unavailable from NOAA (HTTP 404; {elapsed:.1f}s).")
        else:
            tqdm.write(f"Downloaded weather file {target} in {elapsed:.1f}s.")
    manifest["complete"] = True
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    """Download weather reference tables and NOAA LCDv2 station files for all flight cohorts."""
    from scripts.bts.cache import active
    from .build_features import (
        build_flight_cutoffs,
        load_references,
        required_station_years,
    )

    settings, policy, config = load_config()
    spark = get_spark_session("weather_download")
    try:
        flights = spark.read.parquet(
            *[str(active(ROOT, "gold") / name) for name in config["splits"]]
        )
        origins = [row.Origin for row in flights.select("Origin").distinct().collect()]
        prepare_references(
            origins,
            settings["reference_directory"],
            config["splits"]["train"]["start_date"],
            config["splits"]["test"]["end_date"],
        )
        references = load_references(settings["reference_directory"])
        cutoffs = build_flight_cutoffs(spark, flights, references)
        download_weather(
            required_station_years(cutoffs, policy["max_age_minutes"]),
            settings["output_directory"],
        )
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    raise SystemExit(main())
