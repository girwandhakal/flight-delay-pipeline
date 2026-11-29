"""Normalize domestic convective SIGMET polygons and cloud tops."""

from bisect import bisect_right
from datetime import datetime, timezone
import math
import re
from xml.etree import ElementTree
from zipfile import ZipFile


SCHEMA = ("sigmet_id string, issue long, expire long, west double, south double, "
          "east double, north double, top_fl double")


def polygon_bounds(wkt: str) -> tuple[float, float, float, float]:
    """Extract a geographic bounding box from a polygon or multipolygon WKT."""
    if not re.fullmatch(r"(?:MULTI)?POLYGON\s*\([\dEe+.,()\s-]+\)", wkt.strip(), re.IGNORECASE):
        raise ValueError("Expected polygon WKT")
    points = []
    for ring in re.findall(r"\(([^()]+)\)", wkt):
        vertices = [tuple(map(float, point.split())) for point in ring.split(",")]
        if len(vertices) < 4 or vertices[0] != vertices[-1] or any(
            len(point) != 2 or not all(map(math.isfinite, point))
            or not -180 <= point[0] <= 180 or not -90 <= point[1] <= 90 for point in vertices
        ):
            raise ValueError("Invalid SIGMET polygon ring")
        points.extend(vertices)
    if not points:
        raise ValueError("SIGMET polygon is empty")
    lon, lat = zip(*points)
    return min(lon), min(lat), max(lon), max(lat)


def stamp(value: str) -> int:
    utc = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if utc.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError(f"SIGMET time is not UTC: {value}")
    return int(utc.timestamp())


def read_bulletins(path: str) -> list[tuple[str, int]]:
    """Read scheduled regional issuance times confirmed by the bulletin text."""
    regions = {"E": "31", "C": "32", "W": "33"}
    with ZipFile(path) as archive:
        if len(archive.infolist()) >= 9999:
            raise ValueError(f"SIGMET bulletin export reached IEM's product limit: {path}")
        bulletins = []
        for member in archive.infolist():
            if member.is_dir():
                continue
            match = re.fullmatch(r"SIG([ECW])\s*_(\d{12})(?:_[A-Z]{3})?\.txt", member.filename)
            if not match or member.file_size > 65536:
                raise ValueError(f"Unexpected IEM SIGMET bulletin member: {member.filename}")
            region, clock = match.groups()
            issued = datetime.strptime(clock, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
            if issued.minute != 55:
                continue
            body = archive.read(member).decode("ascii", errors="replace")
            header = rf"^WSUS{regions[region]}\s+KKCI\s+{clock[-6:]}(?:\s+[A-Z]{{3}})?\s*$"
            if re.search(header, body, re.MULTILINE) and re.search(r"^CONVECTIVE SIGMET\b", body, re.MULTILINE):
                bulletins.append((region, int(issued.timestamp())))
        if not bulletins:
            raise ValueError(f"No scheduled SIGMET bulletins found in {path}")
        return bulletins


def read_archive(
    path: str, bulletins: dict[str, list[int]] | None = None, *, validate_duration: bool = True,
) -> list[tuple]:
    """Read IEM KML, which carries geometries omitted from its CSV export."""
    root = ElementTree.parse(path).getroot()
    if not root.tag.endswith("}kml"):
        raise ValueError(f"Expected IEM SIGMET KML: {path}")
    rows = []
    for item in root.findall(".//{*}Placemark"):
        attrs = {node.attrib.get("name"): node.text or "" for node in item.findall(".//{*}SimpleData")}
        if attrs.get("TYPE") != "C" or not re.fullmatch(r"\d+[ECW]", attrs.get("LABEL", "")):
            continue
        issue, expire = stamp(attrs["ISSUE"]), stamp(attrs["EXPIRE"])
        if expire <= issue:
            raise ValueError(f"Invalid active interval for {attrs['PROD_ID']}")
        if validate_duration:
            regional = (bulletins or {}).get(attrs["LABEL"][-1], [])
            index = bisect_right(regional, issue)
            next_issue = regional[index] if index < len(regional) else None
            effective_end = min(expire, next_issue) if next_issue is not None else expire
            if effective_end - issue > 2 * 3600:
                raise ValueError(f"SIGMET exceeds two hours without a verified successor: {attrs['PROD_ID']}")
            if next_issue == effective_end:
                # The earlier advisory is inactive at the instant its replacement is issued.
                expire = effective_end - 1
        tops = re.findall(r"\bTOPS?\s+(?:(?:TO|ABV|ABOVE|BLW|BELOW)\s+)?FL(\d{2,3})\b", attrs.get("TEXT", ""))
        identity = f"{attrs['PROD_ID']}:{attrs['LABEL']}"
        polygons = item.findall(".//{*}Polygon")
        if not polygons:
            raise ValueError(f"Missing convective SIGMET geometry: {identity}")
        for polygon in polygons:
            rings = []
            for coords in polygon.findall(".//{*}coordinates"):
                rings.append("(" + ",".join(" ".join(point.split(",")[:2])
                                             for point in (coords.text or "").split()) + ")")
            bounds = polygon_bounds("POLYGON (" + ",".join(rings) + ")")
            rows.append((identity, issue, expire, *bounds, float(max(map(int, tops))) if tops else None))
    return rows
