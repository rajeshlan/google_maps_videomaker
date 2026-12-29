from __future__ import annotations

import bisect
import datetime as dt
import hashlib
import io
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio
import imageio_ffmpeg
import numpy as np
import requests
import streamlit as st
from PIL import ExifTags, Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Constants & Styling
# ---------------------------------------------------------------------------
APP_NAME = "MyLifeInMotionStudio"
APP_VERSION = "1.0"
TILE_CACHE_DIR = Path("./tile_cache")
RENDER_DIR = Path("./renders")
PORTABILITY_DIR = Path("./portability_downloads")
PORTABILITY_JOBS_FILE = Path("./portability_jobs.json")
TOKEN_FILE = Path("./google_token.json")
CHECKPOINT_DIR = Path("./checkpoints")
PARSE_CHECKPOINT_DIR = CHECKPOINT_DIR / "parse"
RENDER_CHECKPOINT_DIR = CHECKPOINT_DIR / "renders"

TILE_CACHE_TTL_SEC = 7 * 24 * 3600  # >= 7 days per OSM tile policy
OSM_USER_AGENT = f"{APP_NAME}/{APP_VERSION} (local personal timeline renderer; python-requests)"

MODE_STYLES: Dict[str, Dict[str, Any]] = {
    "WALKING": {"label": "WALKING", "color": (52, 211, 153)},
    "ON_FOOT": {"label": "WALKING", "color": (52, 211, 153)},
    "RUNNING": {"label": "RUNNING", "color": (16, 185, 129)},
    "CYCLING": {"label": "CYCLING", "color": (45, 212, 191)},
    "ON_BICYCLE": {"label": "CYCLING", "color": (45, 212, 191)},
    "MOTORCYCLING": {"label": "MOTORCYCLE", "color": (251, 146, 60)},
    "IN_PASSENGER_VEHICLE": {"label": "VEHICLE", "color": (96, 165, 250)},
    "IN_VEHICLE": {"label": "VEHICLE", "color": (96, 165, 250)},
    "IN_BUS": {"label": "BUS", "color": (250, 204, 21)},
    "IN_TRAIN": {"label": "TRAIN", "color": (167, 139, 250)},
    "IN_SUBWAY": {"label": "SUBWAY", "color": (192, 132, 252)},
    "IN_TRAM": {"label": "TRAM", "color": (192, 132, 252)},
    "IN_FERRY": {"label": "FERRY", "color": (56, 189, 248)},
    "FLYING": {"label": "FLIGHT", "color": (244, 114, 182)},
    "STILL": {"label": "STOPPED", "color": (148, 163, 184)},
    "PATH": {"label": "MOVING", "color": (59, 130, 246)},
    "RAW_GPS": {"label": "RAW GPS", "color": (96, 165, 250)},
    "UNKNOWN_ACTIVITY_TYPE": {"label": "UNKNOWN", "color": (148, 163, 184)},
    "UNKNOWN": {"label": "UNKNOWN", "color": (148, 163, 184)},
}

# Verified Google Data Portability API resource groups & OAuth scopes for Maps.
# Note: Google does NOT expose a Timeline / Location History scope here.
DATA_PORTABILITY_MAPS_RESOURCES: Dict[str, str] = {
    "maps.aliased_places": "https://www.googleapis.com/auth/dataportability.maps.aliased_places",
    "maps.commute_routes": "https://www.googleapis.com/auth/dataportability.maps.commute_routes",
    "maps.commute_settings": "https://www.googleapis.com/auth/dataportability.maps.commute_settings",
    "maps.reviews": "https://www.googleapis.com/auth/dataportability.maps.reviews",
    "maps.starred_places": "https://www.googleapis.com/auth/dataportability.maps.starred_places",
    "maps.photos_videos": "https://www.googleapis.com/auth/dataportability.maps.photos_videos",
    "mymaps.maps": "https://www.googleapis.com/auth/dataportability.mymaps.maps",
}

COORD_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
FONT_CACHE: Dict[Tuple[int, bool], ImageFont.ImageFont] = {}


# ---------------------------------------------------------------------------
# Atomic Persistence & Hashing Helpers (Crash-Safe Resume Support)
# ---------------------------------------------------------------------------
def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    raw = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
    atomic_write_bytes(path, raw)


def read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def atomic_save_pickle(path: Path, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    atomic_write_bytes(path, data)


def load_pickle_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def compute_dataset_sig(file_hashes: List[str]) -> str:
    joined = "|".join(sorted(file_hashes)).encode("utf-8")
    return sha256_bytes(joined)[:20]


def compute_parse_key(
    dataset_sig: str,
    include_raw_signals: bool,
    max_acc_m: float,
    gap_threshold_hours: float,
    load_photo_thumbs: bool,
) -> str:
    payload = {
        "dataset_sig": dataset_sig,
        "include_raw_signals": bool(include_raw_signals),
        "max_acc_m": round(float(max_acc_m), 3),
        "gap_threshold_hours": round(float(gap_threshold_hours), 3),
        "load_photo_thumbs": bool(load_photo_thumbs),
    }
    return sha256_bytes(json.dumps(payload, sort_keys=True).encode("utf-8"))[:20]


def compute_render_key(
    dataset_sig: str,
    d_start: dt.date,
    d_end: dt.date,
    title: str,
    width: int,
    height: int,
    fps: int,
    duration_sec: float,
    tile_style: str,
    custom_tile_url: str,
    compressed_pacing: bool,
    gap_threshold_hours: float,
    max_zoom_cap: float,
    privacy_mode: bool,
    privacy_radius_m: float,
    show_context_pins: bool,
    show_photos: bool,
    add_ambient_audio: bool,
    chunk_sec: float,
) -> str:
    # Note: carto_key and offline_only are intentionally excluded so you can
    # resume offline from cached tiles or re-enter your API key safely.
    payload = {
        "dataset_sig": dataset_sig,
        "d_start": d_start.isoformat(),
        "d_end": d_end.isoformat(),
        "title": title,
        "width": int(width if width % 2 == 0 else width - 1),
        "height": int(height if height % 2 == 0 else height - 1),
        "fps": int(fps),
        "duration_sec": round(float(duration_sec), 3),
        "tile_style": tile_style,
        "custom_tile_url": custom_tile_url.strip(),
        "compressed_pacing": bool(compressed_pacing),
        "gap_threshold_hours": round(float(gap_threshold_hours), 3),
        "max_zoom_cap": round(float(max_zoom_cap), 3),
        "privacy_mode": bool(privacy_mode),
        "privacy_radius_m": round(float(privacy_radius_m), 3),
        "show_context_pins": bool(show_context_pins),
        "show_photos": bool(show_photos),
        "add_ambient_audio": bool(add_ambient_audio),
        "chunk_sec": round(float(chunk_sec), 3),
    }
    return sha256_bytes(json.dumps(payload, sort_keys=True).encode("utf-8"))[:20]


def list_render_checkpoints() -> List[Dict[str, Any]]:
    if not RENDER_CHECKPOINT_DIR.exists():
        return []
    items: List[Dict[str, Any]] = []
    for state_file in RENDER_CHECKPOINT_DIR.glob("*/state.json"):
        st_obj = read_json_safe(state_file)
        if isinstance(st_obj, dict) and st_obj.get("render_key"):
            items.append(st_obj)
    items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return items


def delete_render_checkpoint(render_key: str) -> None:
    target = RENDER_CHECKPOINT_DIR / render_key
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def load_cached_bundle_by_parse_key(parse_key: str) -> Optional["DatasetBundle"]:
    if not parse_key:
        return None
    bundle_path = PARSE_CHECKPOINT_DIR / f"bundle_{parse_key}.pkl"
    obj = load_pickle_safe(bundle_path)
    return obj if isinstance(obj, DatasetBundle) else None


def find_incomplete_checkpoints_for_dataset(dataset_sig: str) -> List[Dict[str, Any]]:
    if not dataset_sig:
        return []
    return [
        cp
        for cp in list_render_checkpoints()
        if cp.get("status") != "complete" and cp.get("dataset_sig") == dataset_sig
    ]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class TrackPoint:
    epoch: float
    local_str: str
    year: int
    month: int
    lat: float
    lon: float
    source: str
    mode: str = "PATH"
    prob: Optional[float] = None
    accuracy_m: Optional[float] = None
    is_sparse_anchor: bool = False
    is_gap_break: bool = False


@dataclass
class VisitEvent:
    start_epoch: float
    end_epoch: float
    local_start: str
    local_end: str
    lat: float
    lon: float
    place_id: str = ""
    semantic_type: str = "UNKNOWN"
    name: str = ""
    address: str = ""
    prob: Optional[float] = None


@dataclass
class ActivityEvent:
    start_epoch: float
    end_epoch: float
    mode: str
    prob: Optional[float]
    distance_m: Optional[float]
    distance_source: str
    start_lat: Optional[float]
    start_lon: Optional[float]
    end_lat: Optional[float]
    end_lon: Optional[float]


@dataclass
class ContextPin:
    lat: float
    lon: float
    label: str
    category: str  # saved, review, labelled, kml (never treated as proof of visit)


@dataclass
class PhotoPin:
    epoch: float
    local_str: str
    lat: float
    lon: float
    filename: str
    thumb_bytes: Optional[bytes] = None


@dataclass
class DatasetBundle:
    points: List[TrackPoint] = field(default_factory=list)
    visits: List[VisitEvent] = field(default_factory=list)
    activities: List[ActivityEvent] = field(default_factory=list)
    memory_trips: List[Dict[str, Any]] = field(default_factory=list)
    context_pins: List[ContextPin] = field(default_factory=list)
    photos: List[PhotoPin] = field(default_factory=list)
    home_coord: Optional[Tuple[float, float]] = None
    stats: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    dataset_sig: str = ""
    parse_key: str = ""
    source_names: List[str] = field(default_factory=list)


def merge_partial_bundle(dst: DatasetBundle, src: DatasetBundle) -> None:
    dst.points.extend(src.points)
    dst.visits.extend(src.visits)
    dst.activities.extend(src.activities)
    dst.memory_trips.extend(src.memory_trips)
    dst.context_pins.extend(src.context_pins)
    dst.photos.extend(src.photos)
    if src.home_coord is not None and dst.home_coord is None:
        dst.home_coord = src.home_coord
    dst.warnings.extend(src.warnings)


# ---------------------------------------------------------------------------
# Geospatial & Parsing Helpers
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def lon_to_wx(lon: float, zoom: float) -> float:
    return (lon + 180.0) / 360.0 * (256.0 * (2.0 ** zoom))


def lat_to_wy(lat: float, zoom: float) -> float:
    lat = max(-85.05112878, min(85.05112878, float(lat)))
    s = math.sin(math.radians(lat))
    return (0.5 - math.log((1.0 + s) / (1.0 - s)) / (4.0 * math.pi)) * (256.0 * (2.0 ** zoom))


def valid_latlon(lat: float, lon: float) -> bool:
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    if abs(lat) > 90.0 or abs(lon) > 180.0:
        return False
    if abs(lat) < 1e-6 and abs(lon) < 1e-6:
        return False
    return True


def parse_coord_pair(obj: Any) -> Optional[Tuple[float, float]]:
    if obj is None:
        return None
    if isinstance(obj, dict):
        if "latLng" in obj:
            return parse_coord_pair(obj["latLng"])
        if "LatLng" in obj:
            return parse_coord_pair(obj["LatLng"])
        if "latitudeE7" in obj and "longitudeE7" in obj:
            try:
                lat = float(obj["latitudeE7"]) / 1e7
                lon = float(obj["longitudeE7"]) / 1e7
                return (lat, lon) if valid_latlon(lat, lon) else None
            except (TypeError, ValueError):
                return None
        if "latitude" in obj and "longitude" in obj:
            try:
                lat, lon = float(obj["latitude"]), float(obj["longitude"])
                return (lat, lon) if valid_latlon(lat, lon) else None
            except (TypeError, ValueError):
                return None
        if "lat" in obj and "lng" in obj:
            try:
                lat, lon = float(obj["lat"]), float(obj["lng"])
                return (lat, lon) if valid_latlon(lat, lon) else None
            except (TypeError, ValueError):
                return None
        if "lat" in obj and "lon" in obj:
            try:
                lat, lon = float(obj["lat"]), float(obj["lon"])
                return (lat, lon) if valid_latlon(lat, lon) else None
            except (TypeError, ValueError):
                return None
        return None
    if isinstance(obj, str):
        cleaned = obj.replace("geo:", "").replace("°", " ")
        nums = COORD_NUM_RE.findall(cleaned)
        if len(nums) >= 2:
            try:
                lat, lon = float(nums[0]), float(nums[1])
                return (lat, lon) if valid_latlon(lat, lon) else None
            except ValueError:
                return None
    return None


def parse_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def parse_timestamp(val: Any, offset_minutes: Optional[Any] = None) -> Optional[Tuple[float, str, int, int]]:
    if val is None or val == "":
        return None
    tz_fallback = dt.timezone.utc
    if offset_minutes is not None:
        try:
            tz_fallback = dt.timezone(dt.timedelta(minutes=int(offset_minutes)))
        except (TypeError, ValueError):
            pass

    if isinstance(val, (int, float)):
        ep = float(val) / 1000.0 if abs(float(val)) > 1e11 else float(val)
        d = dt.datetime.fromtimestamp(ep, tz=tz_fallback)
        return ep, d.strftime("%Y-%m-%d %H:%M"), d.year, d.month

    s = str(val).strip()
    if s.lstrip("-").isdigit():
        num = float(s)
        ep = num / 1000.0 if abs(num) > 1e11 else num
        d = dt.datetime.fromtimestamp(ep, tz=tz_fallback)
        return ep, d.strftime("%Y-%m-%d %H:%M"), d.year, d.month

    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        d = dt.datetime.fromisoformat(iso)
        if d.tzinfo is None:
            d = d.replace(tzinfo=tz_fallback)
        ep = d.timestamp()
        return ep, d.strftime("%Y-%m-%d %H:%M"), d.year, d.month
    except ValueError:
        return None


def mode_label_color(mode: str) -> Tuple[str, Tuple[int, int, int]]:
    info = MODE_STYLES.get(mode.upper(), MODE_STYLES["UNKNOWN"])
    return info["label"], info["color"]


def extract_exif_gps_and_time(img_bytes: bytes) -> Tuple[Optional[Tuple[float, float]], Optional[float]]:
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            exif = im.getexif()
            if not exif:
                return None, None
            ts_ep = None
            for tag_name in ("DateTimeOriginal", "DateTime"):
                for k, v in exif.items():
                    if ExifTags.TAGS.get(k) == tag_name and isinstance(v, str):
                        try:
                            d = dt.datetime.strptime(v.strip(), "%Y:%m:%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
                            ts_ep = d.timestamp()
                            break
                        except ValueError:
                            pass
                if ts_ep is not None:
                    break

            gps_ifd = exif.get_ifd(34853)
            if not gps_ifd:
                return None, ts_ep

            def _dms(vals: Any, ref: str) -> Optional[float]:
                if not vals or len(vals) < 3:
                    return None
                deg = float(vals[0]) + float(vals[1]) / 60.0 + float(vals[2]) / 3600.0
                if ref in ("S", "W"):
                    deg = -deg
                return deg

            lat = _dms(gps_ifd.get(2), str(gps_ifd.get(1, "N")))
            lon = _dms(gps_ifd.get(4), str(gps_ifd.get(3, "E")))
            if lat is not None and lon is not None and valid_latlon(lat, lon):
                return (lat, lon), ts_ep
            return None, ts_ep
    except Exception:
        return None, None


def make_thumbnail_bytes(img_bytes: bytes, size: Tuple[int, int] = (220, 145)) -> Optional[bytes]:
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im = im.convert("RGB")
            im.thumbnail(size, Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Multi-Format Google Maps Timeline & Takeout Parser (With Checkpoints)
# ---------------------------------------------------------------------------
def _parse_semantic_segments_list(
    segments: List[Any],
    source_name: str,
    bundle: DatasetBundle,
    counts: Counter,
) -> None:
    counts["format_semantic_segments"] += 1
    for seg in segments:
        if not isinstance(seg, dict):
            counts["skipped_entries"] += 1
            continue

        start_off = seg.get("startTimeTimezoneUtcOffsetMinutes")
        end_off = seg.get("endTimeTimezoneUtcOffsetMinutes", start_off)
        st_parsed = parse_timestamp(seg.get("startTime"), start_off)
        en_parsed = parse_timestamp(seg.get("endTime"), end_off)

        # Visit payload
        if "visit" in seg and isinstance(seg["visit"], dict):
            vis = seg["visit"]
            cand = vis.get("topCandidate", {}) or {}
            coord = parse_coord_pair(cand.get("placeLocation"))
            if coord and st_parsed:
                s_ep, s_str, _, _ = st_parsed
                e_ep, e_str = (en_parsed[0], en_parsed[1]) if en_parsed else (s_ep, s_str)
                bundle.visits.append(
                    VisitEvent(
                        start_epoch=s_ep,
                        end_epoch=e_ep,
                        local_start=s_str,
                        local_end=e_str,
                        lat=coord[0],
                        lon=coord[1],
                        place_id=str(cand.get("placeId") or cand.get("placeID") or ""),
                        semantic_type=str(cand.get("semanticType") or "UNKNOWN"),
                        prob=parse_float(cand.get("probability") or vis.get("probability")),
                    )
                )
            else:
                counts["skipped_entries"] += 1

        # Activity payload
        if "activity" in seg and isinstance(seg["activity"], dict):
            act = seg["activity"]
            cand = act.get("topCandidate", {}) or {}
            s_coord = parse_coord_pair(act.get("start"))
            e_coord = parse_coord_pair(act.get("end"))
            dist_m = parse_float(act.get("distanceMeters"))
            act_type = str(cand.get("type") or "UNKNOWN_ACTIVITY_TYPE")
            prob = parse_float(cand.get("probability"))
            if st_parsed:
                s_ep = st_parsed[0]
                e_ep = en_parsed[0] if en_parsed else s_ep
                dist_src = "google" if (dist_m is not None and dist_m > 0) else "none"
                if dist_src == "none" and s_coord and e_coord:
                    dist_m = haversine_km(s_coord[0], s_coord[1], e_coord[0], e_coord[1]) * 1000.0
                    dist_src = "haversine"
                bundle.activities.append(
                    ActivityEvent(
                        start_epoch=s_ep,
                        end_epoch=e_ep,
                        mode=act_type,
                        prob=prob,
                        distance_m=dist_m,
                        distance_source=dist_src,
                        start_lat=s_coord[0] if s_coord else None,
                        start_lon=s_coord[1] if s_coord else None,
                        end_lat=e_coord[0] if e_coord else None,
                        end_lon=e_coord[1] if e_coord else None,
                    )
                )
            else:
                counts["skipped_entries"] += 1

        # timelinePath payload (Android uses "time"; iOS uses "durationMinutesOffsetFromStartTime")
        if "timelinePath" in seg and isinstance(seg["timelinePath"], list):
            for p_obj in seg["timelinePath"]:
                if not isinstance(p_obj, dict):
                    counts["skipped_entries"] += 1
                    continue
                coord = parse_coord_pair(p_obj.get("point"))
                if not coord:
                    counts["skipped_entries"] += 1
                    continue
                t_parsed = parse_timestamp(p_obj.get("time"), start_off)
                if not t_parsed and st_parsed and "durationMinutesOffsetFromStartTime" in p_obj:
                    mins = parse_float(p_obj.get("durationMinutesOffsetFromStartTime")) or 0.0
                    ep = st_parsed[0] + mins * 60.0
                    tz_use = dt.timezone(dt.timedelta(minutes=int(start_off))) if start_off is not None else dt.timezone.utc
                    d = dt.datetime.fromtimestamp(ep, tz=tz_use)
                    t_parsed = (ep, d.strftime("%Y-%m-%d %H:%M"), d.year, d.month)
                if not t_parsed:
                    counts["skipped_entries"] += 1
                    continue
                bundle.points.append(
                    TrackPoint(
                        epoch=t_parsed[0],
                        local_str=t_parsed[1],
                        year=t_parsed[2],
                        month=t_parsed[3],
                        lat=coord[0],
                        lon=coord[1],
                        source="timelinePath",
                    )
                )

        # timelineMemory trip summary
        if "timelineMemory" in seg and isinstance(seg["timelineMemory"], dict):
            trip = seg["timelineMemory"].get("trip")
            if isinstance(trip, dict) and st_parsed:
                bundle.memory_trips.append(
                    {
                        "start": st_parsed[1],
                        "end": en_parsed[1] if en_parsed else st_parsed[1],
                        "distance_kms": parse_float(trip.get("distanceFromOriginKms")),
                        "destinations": len(trip.get("destinations") or []),
                        "source": source_name,
                    }
                )


def _parse_raw_signals(raw_signals: List[Any], bundle: DatasetBundle, counts: Counter, max_acc_m: float) -> None:
    counts["format_raw_signals"] += 1
    for sig in raw_signals:
        if not isinstance(sig, dict):
            continue
        pos = sig.get("position")
        if not isinstance(pos, dict):
            continue
        acc = parse_float(pos.get("accuracyMeters"))
        if acc is not None and acc > max_acc_m:
            counts["filtered_low_accuracy"] += 1
            continue
        coord = parse_coord_pair(pos.get("LatLng") or pos.get("latLng"))
        t_parsed = parse_timestamp(pos.get("timestamp"))
        if coord and t_parsed:
            bundle.points.append(
                TrackPoint(
                    epoch=t_parsed[0],
                    local_str=t_parsed[1],
                    year=t_parsed[2],
                    month=t_parsed[3],
                    lat=coord[0],
                    lon=coord[1],
                    source="rawSignals",
                    mode="RAW_GPS",
                    accuracy_m=acc,
                )
            )


def _parse_legacy_records(locations: List[Any], bundle: DatasetBundle, counts: Counter, max_acc_m: float) -> None:
    counts["format_records_json"] += 1
    for loc in locations:
        if not isinstance(loc, dict):
            continue
        acc = parse_float(loc.get("accuracy"))
        if acc is not None and acc > max_acc_m:
            counts["filtered_low_accuracy"] += 1
            continue
        coord = parse_coord_pair(loc)
        t_parsed = parse_timestamp(loc.get("timestamp") or loc.get("timestampMs"))
        if not (coord and t_parsed):
            counts["skipped_entries"] += 1
            continue
        mode = "RAW_GPS"
        prob = None
        acts = loc.get("activity")
        if isinstance(acts, list) and acts:
            first_act = acts[0]
            if isinstance(first_act, dict) and first_act.get("activity"):
                top = first_act["activity"][0]
                if isinstance(top, dict):
                    mode = str(top.get("type") or "RAW_GPS")
                    conf = parse_float(top.get("confidence"))
                    prob = conf / 100.0 if conf is not None else None
        bundle.points.append(
            TrackPoint(
                epoch=t_parsed[0],
                local_str=t_parsed[1],
                year=t_parsed[2],
                month=t_parsed[3],
                lat=coord[0],
                lon=coord[1],
                source="Records.json",
                mode=mode,
                prob=prob,
                accuracy_m=acc,
            )
        )


def _parse_legacy_semantic_objects(objects: List[Any], bundle: DatasetBundle, counts: Counter) -> None:
    counts["format_legacy_semantic"] += 1
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if "placeVisit" in obj and isinstance(obj["placeVisit"], dict):
            pv = obj["placeVisit"]
            loc = pv.get("location", {}) or {}
            dur = pv.get("duration", {}) or {}
            coord = parse_coord_pair(loc)
            st_p = parse_timestamp(dur.get("startTimestamp") or dur.get("startTimestampMs"))
            en_p = parse_timestamp(dur.get("endTimestamp") or dur.get("endTimestampMs"))
            if coord and st_p:
                s_ep, s_str, _, _ = st_p
                e_ep, e_str = (en_p[0], en_p[1]) if en_p else (s_ep, s_str)
                bundle.visits.append(
                    VisitEvent(
                        start_epoch=s_ep,
                        end_epoch=e_ep,
                        local_start=s_str,
                        local_end=e_str,
                        lat=coord[0],
                        lon=coord[1],
                        place_id=str(loc.get("placeId") or ""),
                        semantic_type=str(loc.get("semanticType") or "UNKNOWN"),
                        name=str(loc.get("name") or ""),
                        address=str(loc.get("address") or ""),
                        prob=parse_float(pv.get("centerLatE7") and pv.get("placeConfidence")),
                    )
                )
        elif "activitySegment" in obj and isinstance(obj["activitySegment"], dict):
            aseg = obj["activitySegment"]
            dur = aseg.get("duration", {}) or {}
            st_p = parse_timestamp(dur.get("startTimestamp") or dur.get("startTimestampMs"))
            en_p = parse_timestamp(dur.get("endTimestamp") or dur.get("endTimestampMs"))
            s_coord = parse_coord_pair(aseg.get("startLocation"))
            e_coord = parse_coord_pair(aseg.get("endLocation"))
            mode = str(aseg.get("activityType") or "UNKNOWN_ACTIVITY_TYPE")
            dist_m = parse_float(aseg.get("distance"))
            dist_src = "google" if (dist_m is not None and dist_m > 0) else "none"
            if dist_src == "none" and s_coord and e_coord:
                dist_m = haversine_km(s_coord[0], s_coord[1], e_coord[0], e_coord[1]) * 1000.0
                dist_src = "haversine"

            if st_p:
                s_ep = st_p[0]
                e_ep = en_p[0] if en_p else s_ep
                bundle.activities.append(
                    ActivityEvent(
                        start_epoch=s_ep,
                        end_epoch=e_ep,
                        mode=mode,
                        prob=None,
                        distance_m=dist_m,
                        distance_source=dist_src,
                        start_lat=s_coord[0] if s_coord else None,
                        start_lon=s_coord[1] if s_coord else None,
                        end_lat=e_coord[0] if e_coord else None,
                        end_lon=e_coord[1] if e_coord else None,
                    )
                )
                # Extract detailed points when available
                raw_path = (aseg.get("simplifiedRawPath") or {}).get("points") or []
                wp_path = (aseg.get("waypointPath") or {}).get("waypoints") or []
                if raw_path:
                    for rp in raw_path:
                        c = parse_coord_pair(rp)
                        tp = parse_timestamp(rp.get("timestamp") or rp.get("timestampMs"))
                        if c and tp:
                            bundle.points.append(
                                TrackPoint(
                                    epoch=tp[0],
                                    local_str=tp[1],
                                    year=tp[2],
                                    month=tp[3],
                                    lat=c[0],
                                    lon=c[1],
                                    source="simplifiedRawPath",
                                    mode=mode,
                                )
                            )
                elif wp_path:
                    n = len(wp_path)
                    for idx, wp in enumerate(wp_path):
                        c = parse_coord_pair(wp)
                        if c:
                            frac = idx / max(1, n - 1)
                            ep = s_ep + frac * max(0.0, e_ep - s_ep)
                            d = dt.datetime.fromtimestamp(ep, tz=dt.timezone.utc)
                            bundle.points.append(
                                TrackPoint(
                                    epoch=ep,
                                    local_str=d.strftime("%Y-%m-%d %H:%M"),
                                    year=d.year,
                                    month=d.month,
                                    lat=c[0],
                                    lon=c[1],
                                    source="waypointPath",
                                    mode=mode,
                                )
                            )


def _parse_geojson_context(data: Dict[str, Any], filename: str, bundle: DatasetBundle) -> None:
    low = filename.lower()
    if "review" in low:
        cat = "review"
    elif "labelled" in low or "aliased" in low:
        cat = "labelled"
    elif "commute" in low:
        cat = "commute"
    else:
        cat = "saved"

    for feat in data.get("features") or []:
        if not isinstance(feat, dict):
            continue
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        if geom.get("type") == "Point" and isinstance(coords, list) and len(coords) >= 2:
            try:
                lon, lat = float(coords[0]), float(coords[1])
            except (TypeError, ValueError):
                continue
            if not valid_latlon(lat, lon):
                continue
            props = feat.get("properties") or {}
            loc_props = props.get("location") or {}
            label = str(
                props.get("name")
                or loc_props.get("name")
                or props.get("Title")
                or loc_props.get("address")
                or cat.title()
            )
            bundle.context_pins.append(ContextPin(lat=lat, lon=lon, label=label[:60], category=cat))


def _parse_kml_bytes(raw: bytes, bundle: DatasetBundle, source_name: str) -> None:
    try:
        root = ET.fromstring(raw)
        for elem in root.iter():
            if elem.tag.split("}")[-1] == "Placemark":
                name = ""
                coord_text = ""
                for child in elem.iter():
                    tag = child.tag.split("}")[-1]
                    if tag == "name" and child.text and not name:
                        name = child.text.strip()
                    elif tag == "coordinates" and child.text:
                        coord_text += " " + child.text.strip()
                for token in coord_text.split():
                    parts = token.split(",")
                    if len(parts) >= 2:
                        try:
                            lon, lat = float(parts[0]), float(parts[1])
                            if valid_latlon(lat, lon):
                                bundle.context_pins.append(
                                    ContextPin(lat=lat, lon=lon, label=(name or Path(source_name).stem)[:60], category="kml")
                                )
                                break
                        except ValueError:
                            pass
    except ET.ParseError:
        bundle.warnings.append(f"Could not parse KML XML in {source_name}")


def _process_json_bytes(
    raw: bytes,
    filename: str,
    bundle: DatasetBundle,
    counts: Counter,
    include_raw_signals: bool,
    max_acc_m: float,
) -> None:
    low = filename.lower()
    if low.endswith("settings.json") or low.endswith("vehicle profiles.json") or low.endswith("electric vehicle settings.json"):
        return
    try:
        text = raw.decode("utf-8", errors="replace")
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        bundle.warnings.append(f"Invalid or truncated JSON in {filename}: {exc}")
        return

    if isinstance(data, list):
        # iOS location-history.json format (top-level array of segments)
        if data and isinstance(data[0], dict) and ("visit" in data[0] or "activity" in data[0] or "timelinePath" in data[0]):
            _parse_semantic_segments_list(data, filename, bundle, counts)
        return

    if not isinstance(data, dict):
        return

    if "semanticSegments" in data and isinstance(data["semanticSegments"], list):
        _parse_semantic_segments_list(data["semanticSegments"], filename, bundle, counts)
    if include_raw_signals and "rawSignals" in data and isinstance(data["rawSignals"], list):
        _parse_raw_signals(data["rawSignals"], bundle, counts, max_acc_m)
    if "userLocationProfile" in data and isinstance(data["userLocationProfile"], dict):
        for fp in data["userLocationProfile"].get("frequentPlaces") or []:
            if isinstance(fp, dict) and str(fp.get("label", "")).upper() == "HOME":
                c = parse_coord_pair(fp.get("placeLocation"))
                if c:
                    bundle.home_coord = c
    if "locations" in data and isinstance(data["locations"], list):
        _parse_legacy_records(data["locations"], bundle, counts, max_acc_m)
    if "timelineObjects" in data and isinstance(data["timelineObjects"], list):
        _parse_legacy_semantic_objects(data["timelineObjects"], bundle, counts)
    if data.get("type") == "FeatureCollection":
        _parse_geojson_context(data, filename, bundle)


def _process_zip_bytes(
    raw_or_path: Any,
    zip_name: str,
    zip_cache_key: str,
    bundle: DatasetBundle,
    counts: Counter,
    include_raw_signals: bool,
    max_acc_m: float,
    load_photo_thumbs: bool,
    max_photos: int = 80,
    force_reparse: bool = False,
    progress_cb: Any = None,
) -> None:
    zip_ckpt_dir = PARSE_CHECKPOINT_DIR / f"zip_{zip_cache_key}"
    prog_file = zip_ckpt_dir / "progress.json"
    if force_reparse and zip_ckpt_dir.exists():
        shutil.rmtree(zip_ckpt_dir, ignore_errors=True)

    prog_state = read_json_safe(prog_file, default={}) if not force_reparse else {}
    completed_entries: List[str] = list(prog_state.get("completed_entries") or [])
    completed_set = set(completed_entries)
    shard_files: List[str] = list(prog_state.get("shard_files") or [])
    resumed_photo_count = int(prog_state.get("photo_count") or 0)

    # Validate existing shard files before resuming
    valid_shards: List[str] = []
    for sf in shard_files:
        if (zip_ckpt_dir / sf).exists():
            valid_shards.append(sf)
    if len(valid_shards) != len(shard_files):
        # Reset partially missing shard set safely
        completed_entries = []
        completed_set = set()
        valid_shards = []
        resumed_photo_count = 0

    try:
        zf = zipfile.ZipFile(raw_or_path, "r")
    except Exception as exc:
        bundle.warnings.append(f"Failed to open ZIP {zip_name}: {exc}")
        return

    with zf:
        entries = zf.namelist()
        names = set(entries)
        total_entries = len(entries)
        has_timeline_data = any(
            any(k in e.lower() for k in ("records.json", "semantic location history", "timeline.json", "location-history.json"))
            for e in entries
        )
        has_only_encrypted_backup = any("encrypted backups.txt" in e.lower() for e in entries)

        pending_bundle = DatasetBundle()
        pending_counts: Counter = Counter()
        pending_entries: List[str] = []
        photos_loaded_in_zip = resumed_photo_count

        def _flush_shard(force_write: bool = False) -> None:
            nonlocal pending_bundle, pending_counts, pending_entries
            if not pending_entries and not force_write:
                return
            if pending_entries:
                shard_idx = len(valid_shards)
                shard_name = f"shard_{shard_idx:05d}.pkl"
                atomic_save_pickle(zip_ckpt_dir / shard_name, (pending_bundle, pending_counts))
                valid_shards.append(shard_name)
                completed_entries.extend(pending_entries)
                completed_set.update(pending_entries)
                pending_bundle = DatasetBundle()
                pending_counts = Counter()
                pending_entries = []
                atomic_write_json(
                    prog_file,
                    {
                        "zip_name": zip_name,
                        "completed_entries": completed_entries,
                        "shard_files": valid_shards,
                        "photo_count": photos_loaded_in_zip,
                        "updated_at": dt.datetime.now().isoformat(),
                    },
                )

        if completed_set and progress_cb:
            progress_cb(
                len(completed_set) / max(1, total_entries),
                f"Resuming {zip_name}: skipping {len(completed_set)}/{total_entries} cached entries...",
            )

        for idx, entry in enumerate(entries):
            if entry in completed_set:
                continue
            low = entry.lower()
            is_heavy = False

            if not entry.endswith("/"):
                if low.endswith(".json"):
                    if "answers to automated questions" not in low:
                        if "photos and videos" in low:
                            if load_photo_thumbs and (len(bundle.photos) + photos_loaded_in_zip) < max_photos:
                                try:
                                    meta = json.loads(zf.read(entry).decode("utf-8", errors="replace"))
                                    geo = meta.get("geoData") or meta.get("geoDataExif") or {}
                                    lat = parse_float(geo.get("latitude"))
                                    lon = parse_float(geo.get("longitude"))
                                    ts_obj = meta.get("photoTakenTime") or meta.get("creationTime") or {}
                                    tp = parse_timestamp(ts_obj.get("timestamp"))
                                    sibling = entry[:-5]
                                    thumb = None
                                    if sibling in names:
                                        img_bytes = zf.read(sibling)
                                        if (lat is None or lon is None or not valid_latlon(lat, lon)) or not tp:
                                            exif_c, exif_ep = extract_exif_gps_and_time(img_bytes)
                                            if exif_c and (lat is None or lon is None or not valid_latlon(lat, lon)):
                                                lat, lon = exif_c
                                            if exif_ep and not tp:
                                                tp = parse_timestamp(exif_ep)
                                        thumb = make_thumbnail_bytes(img_bytes)
                                    if lat is not None and lon is not None and valid_latlon(lat, lon) and tp:
                                        pending_bundle.photos.append(
                                            PhotoPin(
                                                epoch=tp[0],
                                                local_str=tp[1],
                                                lat=lat,
                                                lon=lon,
                                                filename=Path(sibling).name,
                                                thumb_bytes=thumb,
                                            )
                                        )
                                        photos_loaded_in_zip += 1
                                        is_heavy = True
                                except Exception:
                                    pass
                        else:
                            pending_counts["zip_json_files"] += 1
                            entry_raw = zf.read(entry)
                            if len(entry_raw) > 100_000:
                                is_heavy = True
                            _process_json_bytes(entry_raw, entry, pending_bundle, pending_counts, include_raw_signals, max_acc_m)

                elif low.endswith(".kml"):
                    is_heavy = True
                    _parse_kml_bytes(zf.read(entry), pending_bundle, entry)
                elif low.endswith(".kmz"):
                    is_heavy = True
                    try:
                        with zipfile.ZipFile(io.BytesIO(zf.read(entry)), "r") as kmz:
                            for ke in kmz.namelist():
                                if ke.lower().endswith(".kml"):
                                    _parse_kml_bytes(kmz.read(ke), pending_bundle, f"{entry}:{ke}")
                    except Exception:
                        pass

            pending_entries.append(entry)
            if is_heavy or len(pending_entries) >= 10 or idx == total_entries - 1:
                _flush_shard()
                if progress_cb:
                    progress_cb(
                        (idx + 1) / max(1, total_entries),
                        f"Parsing {zip_name}: entry {idx + 1}/{total_entries}",
                    )

        _flush_shard()

        # Merge all saved shards back into the aggregate bundle
        for sf in valid_shards:
            loaded = load_pickle_safe(zip_ckpt_dir / sf)
            if isinstance(loaded, tuple) and len(loaded) == 2:
                sb, sc = loaded
                merge_partial_bundle(bundle, sb)
                counts.update(sc)

        if has_only_encrypted_backup and not has_timeline_data:
            bundle.warnings.append(
                f"'{zip_name}' contains only Timeline Settings / Encrypted Backups metadata (no Timeline GPS history inside). "
                "Export Timeline.json directly from your phone and upload it alongside this ZIP."
            )

    # Shards are superseded by the per-file cache written by caller
    if zip_ckpt_dir.exists():
        shutil.rmtree(zip_ckpt_dir, ignore_errors=True)


def finalize_bundle(bundle: DatasetBundle, counts: Counter, gap_threshold_hours: float) -> DatasetBundle:
    # Deduplicate visits
    seen_v = set()
    uniq_visits: List[VisitEvent] = []
    dup_v = 0
    for v in sorted(bundle.visits, key=lambda x: (x.start_epoch, x.end_epoch)):
        key = (round(v.start_epoch), round(v.end_epoch), v.place_id, round(v.lat, 4), round(v.lon, 4))
        if key in seen_v:
            dup_v += 1
            continue
        seen_v.add(key)
        uniq_visits.append(v)
    bundle.visits = uniq_visits

    # Deduplicate activities
    seen_a = set()
    uniq_acts: List[ActivityEvent] = []
    dup_a = 0
    for a in sorted(bundle.activities, key=lambda x: (x.start_epoch, x.end_epoch)):
        key = (round(a.start_epoch), round(a.end_epoch), a.mode, round(a.start_lat or 0, 4), round(a.start_lon or 0, 4))
        if key in seen_a:
            dup_a += 1
            continue
        seen_a.add(key)
        uniq_acts.append(a)
    bundle.activities = uniq_acts

    # Ensure sparse activities (no overlapping timelinePath points) still show honest start/end anchors
    existing_times = sorted(p.epoch for p in bundle.points)

    for a in bundle.activities:
        idx_l = bisect.bisect_left(existing_times, a.start_epoch)
        idx_r = bisect.bisect_right(existing_times, a.end_epoch)
        if idx_l == idx_r and a.start_lat is not None and a.start_lon is not None and a.end_lat is not None and a.end_lon is not None:
            ds = dt.datetime.fromtimestamp(a.start_epoch, tz=dt.timezone.utc)
            de = dt.datetime.fromtimestamp(a.end_epoch, tz=dt.timezone.utc)
            bundle.points.append(
                TrackPoint(
                    epoch=a.start_epoch,
                    local_str=ds.strftime("%Y-%m-%d %H:%M"),
                    year=ds.year,
                    month=ds.month,
                    lat=a.start_lat,
                    lon=a.start_lon,
                    source="activityAnchor",
                    mode=a.mode,
                    prob=a.prob,
                    is_sparse_anchor=True,
                )
            )
            bundle.points.append(
                TrackPoint(
                    epoch=a.end_epoch,
                    local_str=de.strftime("%Y-%m-%d %H:%M"),
                    year=de.year,
                    month=de.month,
                    lat=a.end_lat,
                    lon=a.end_lon,
                    source="activityAnchor",
                    mode=a.mode,
                    prob=a.prob,
                    is_sparse_anchor=True,
                )
            )

    # Also ensure visits with zero nearby track points still appear as anchors if timelinePath is completely empty
    if not bundle.points and bundle.visits:
        bundle.warnings.append("No path/GPS points found; plotting recorded visit locations chronologically instead.")
        for v in bundle.visits:
            d = dt.datetime.fromtimestamp(v.start_epoch, tz=dt.timezone.utc)
            bundle.points.append(
                TrackPoint(
                    epoch=v.start_epoch,
                    local_str=v.local_start,
                    year=d.year,
                    month=d.month,
                    lat=v.lat,
                    lon=v.lon,
                    source="visitAnchor",
                    mode="STILL",
                    prob=v.prob,
                    is_sparse_anchor=True,
                )
            )

    # Deduplicate track points chronologically
    bundle.points.sort(key=lambda p: p.epoch)
    seen_p = set()
    uniq_pts: List[TrackPoint] = []
    dup_p = 0
    for p in bundle.points:
        key = (round(p.epoch), round(p.lat, 6), round(p.lon, 6))
        if key in seen_p:
            dup_p += 1
            continue
        seen_p.add(key)
        uniq_pts.append(p)
    bundle.points = uniq_pts

    # Tag points with overlapping activity mode (sweep line)
    if bundle.activities and bundle.points:
        ai = 0
        na = len(bundle.activities)
        for p in bundle.points:
            while ai < na and bundle.activities[ai].end_epoch < p.epoch:
                ai += 1
            if ai < na and bundle.activities[ai].start_epoch <= p.epoch <= bundle.activities[ai].end_epoch:
                p.mode = bundle.activities[ai].mode
                p.prob = bundle.activities[ai].prob

    # Mark honest data gaps (never fabricate roads across missing periods)
    gap_sec = gap_threshold_hours * 3600.0
    max_gap_hours = 0.0
    for i in range(1, len(bundle.points)):
        prev_p, cur_p = bundle.points[i - 1], bundle.points[i]
        dt_s = cur_p.epoch - prev_p.epoch
        dist_km = haversine_km(prev_p.lat, prev_p.lon, cur_p.lat, cur_p.lon)
        if dt_s / 3600.0 > max_gap_hours:
            max_gap_hours = dt_s / 3600.0
        if (dt_s > gap_sec and dist_km > 1.0) or (cur_p.is_sparse_anchor and dist_km > 10.0):
            cur_p.is_gap_break = True

    # Determine HOME center for optional privacy masking
    if bundle.home_coord is None:
        home_visits = [v for v in bundle.visits if v.semantic_type.upper() == "HOME"]
        if home_visits:
            c = Counter((round(v.lat, 4), round(v.lon, 4)) for v in home_visits)
            (hlat, hlon), _ = c.most_common(1)[0]
            bundle.home_coord = (hlat, hlon)

    # Sort photos chronologically
    bundle.photos.sort(key=lambda ph: ph.epoch)

    # Compute summary stats cleanly (never conflating visits, activities, points, saved pins)
    unique_places = {v.place_id if v.place_id else (round(v.lat, 4), round(v.lon, 4)) for v in bundle.visits}
    active_days = {p.local_str[:10] for p in bundle.points} | {v.local_start[:10] for v in bundle.visits}
    year_counts = Counter(p.year for p in bundle.points)
    mode_counts = Counter(a.mode for a in bundle.activities)

    google_dist_km = sum((a.distance_m or 0.0) / 1000.0 for a in bundle.activities if a.distance_source == "google")
    haversine_act_km = sum((a.distance_m or 0.0) / 1000.0 for a in bundle.activities if a.distance_source == "haversine")

    bundle.stats = {
        "earliest": bundle.points[0].local_str if bundle.points else "N/A",
        "latest": bundle.points[-1].local_str if bundle.points else "N/A",
        "earliest_epoch": bundle.points[0].epoch if bundle.points else 0.0,
        "latest_epoch": bundle.points[-1].epoch if bundle.points else 0.0,
        "total_points": len(bundle.points),
        "total_visits": len(bundle.visits),
        "unique_places": len(unique_places),
        "total_activities": len(bundle.activities),
        "active_days": len(active_days),
        "context_pins": len(bundle.context_pins),
        "photo_pins": len(bundle.photos),
        "duplicates_removed": dup_p + dup_v + dup_a,
        "skipped_entries": counts["skipped_entries"],
        "filtered_low_accuracy": counts["filtered_low_accuracy"],
        "google_dist_km": round(google_dist_km, 1),
        "haversine_fallback_km": round(haversine_act_km, 1),
        "max_gap_hours": round(max_gap_hours, 1),
        "year_counts": dict(sorted(year_counts.items())),
        "mode_counts": dict(mode_counts.most_common()),
        "formats_found": [
            k.replace("format_", "") for k, v in counts.items() if k.startswith("format_") and v > 0
        ],
    }
    return bundle


def load_all_sources(
    uploaded_files: List[Any],
    local_paths_text: str,
    include_raw_signals: bool,
    max_acc_m: float,
    gap_threshold_hours: float,
    load_photo_thumbs: bool,
    force_reparse: bool = False,
    progress_cb: Any = None,
) -> Tuple[DatasetBundle, bool]:
    PARSE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    file_specs: List[Tuple[str, str, Any, str]] = []
    pre_warnings: List[str] = []

    if progress_cb:
        progress_cb(0.02, "Fingerprinting input files for resume cache...")

    for uf in uploaded_files or []:
        data = uf.getvalue()
        fhash = sha256_bytes(data)
        file_specs.append((uf.name, "upload", data, fhash))

    for line in (local_paths_text or "").splitlines():
        p = Path(line.strip().strip('"').strip("'"))
        if not str(p) or not p.exists():
            if line.strip():
                pre_warnings.append(f"Local path not found: {line.strip()}")
            continue
        fhash = sha256_file(p)
        file_specs.append((p.name, "path", p, fhash))

    if not file_specs:
        empty = DatasetBundle(warnings=pre_warnings)
        return finalize_bundle(empty, Counter(), gap_threshold_hours), False

    dataset_sig = compute_dataset_sig([spec[3] for spec in file_specs])
    parse_key = compute_parse_key(dataset_sig, include_raw_signals, max_acc_m, gap_threshold_hours, load_photo_thumbs)
    final_cache_path = PARSE_CHECKPOINT_DIR / f"bundle_{parse_key}.pkl"

    # Instant cache hit when the exact same files + settings were already finalized
    if not force_reparse and final_cache_path.exists():
        cached_bundle = load_pickle_safe(final_cache_path)
        if isinstance(cached_bundle, DatasetBundle):
            if pre_warnings:
                cached_bundle.warnings = list(dict.fromkeys(cached_bundle.warnings + pre_warnings))
            if progress_cb:
                progress_cb(1.0, "Loaded finalized dataset immediately from saved parse cache.")
            return cached_bundle, True

    bundle = DatasetBundle(warnings=pre_warnings)
    counts: Counter = Counter()
    total_files = len(file_specs)

    for fi, (name, kind, payload, fhash) in enumerate(file_specs):
        low = name.lower()
        file_cache_key = sha256_bytes(
            json.dumps(
                {
                    "fhash": fhash,
                    "raw": bool(include_raw_signals),
                    "acc": round(float(max_acc_m), 3),
                    "photos": bool(load_photo_thumbs),
                },
                sort_keys=True,
            ).encode("utf-8")
        )[:20]
        file_pkl = PARSE_CHECKPOINT_DIR / f"file_{file_cache_key}.pkl"

        if not force_reparse and file_pkl.exists():
            cached_part = load_pickle_safe(file_pkl)
            if isinstance(cached_part, tuple) and len(cached_part) == 2:
                sb, sc = cached_part
                merge_partial_bundle(bundle, sb)
                counts.update(sc)
                if progress_cb:
                    progress_cb((fi + 1) / total_files, f"Skipped already-parsed file ({fi + 1}/{total_files}): {name}")
                continue

        part_bundle = DatasetBundle()
        part_counts: Counter = Counter()

        def _zip_cb(frac: float, msg: str) -> None:
            if progress_cb:
                overall = (fi + frac) / total_files
                progress_cb(overall, f"[{fi + 1}/{total_files}] {msg}")

        if progress_cb:
            progress_cb(fi / total_files, f"Parsing ({fi + 1}/{total_files}): {name}...")

        if low.endswith(".zip"):
            src_obj = io.BytesIO(payload) if kind == "upload" else payload
            _process_zip_bytes(
                src_obj,
                name,
                file_cache_key,
                part_bundle,
                part_counts,
                include_raw_signals,
                max_acc_m,
                load_photo_thumbs,
                force_reparse=force_reparse,
                progress_cb=_zip_cb,
            )
        elif low.endswith(".json"):
            raw_bytes = payload if kind == "upload" else payload.read_bytes()
            _process_json_bytes(raw_bytes, name, part_bundle, part_counts, include_raw_signals, max_acc_m)
        elif low.endswith(".kml"):
            raw_bytes = payload if kind == "upload" else payload.read_bytes()
            _parse_kml_bytes(raw_bytes, part_bundle, name)
        elif low.endswith(".kmz"):
            raw_bytes = payload if kind == "upload" else payload.read_bytes()
            try:
                with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as kmz:
                    for ke in kmz.namelist():
                        if ke.lower().endswith(".kml"):
                            _parse_kml_bytes(kmz.read(ke), part_bundle, f"{name}:{ke}")
            except Exception as exc:
                part_bundle.warnings.append(f"Could not read KMZ {name}: {exc}")

        atomic_save_pickle(file_pkl, (part_bundle, part_counts))
        merge_partial_bundle(bundle, part_bundle)
        counts.update(part_counts)

    if progress_cb:
        progress_cb(0.95, "Finalizing & deduplicating complete timeline...")

    finalized = finalize_bundle(bundle, counts, gap_threshold_hours)
    finalized.dataset_sig = dataset_sig
    finalized.parse_key = parse_key
    finalized.source_names = sorted(spec[0] for spec in file_specs)

    atomic_save_pickle(final_cache_path, finalized)
    atomic_write_json(
        PARSE_CHECKPOINT_DIR / "latest_parse.json",
        {
            "dataset_sig": dataset_sig,
            "parse_key": parse_key,
            "source_names": finalized.source_names,
            "total_points": finalized.stats.get("total_points", 0),
            "earliest": finalized.stats.get("earliest", "N/A"),
            "latest": finalized.stats.get("latest", "N/A"),
            "updated_at": dt.datetime.now().isoformat(),
        },
    )
    if progress_cb:
        progress_cb(1.0, "Parsing complete & saved to local checkpoint cache.")
    return finalized, False


# ---------------------------------------------------------------------------
# Polite Disk-Cached Slippy-Map Tile Engine
# ---------------------------------------------------------------------------
class TileManager:
    def __init__(self, style: str, carto_api_key: str = "", custom_url: str = "", offline_only: bool = False):
        self.style = style
        self.carto_api_key = carto_api_key.strip()
        self.custom_url = custom_url.strip()
        self.offline_only = offline_only
        self.mem_cache: OrderedDict[Tuple[str, int, int, int], Image.Image] = OrderedDict()
        self.max_mem_tiles = 240
        self.lock = threading.Lock()
        self.failed_tiles: set = set()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": OSM_USER_AGENT})
        TILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.provider_key = re.sub(r"[^a-zA-Z0-9_-]", "_", style.lower())

    def _tile_url(self, z: int, x: int, y: int) -> Optional[str]:
        if self.style.startswith("OSM"):
            return f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        if self.style.startswith("CARTO"):
            if not self.carto_api_key:
                return None
            variant = "dark_all" if "Dark" in self.style else "voyager"
            return f"https://basemaps.cartocdn.com/{variant}/{z}/{x}/{y}.png?key={self.carto_api_key}"
        if self.style == "Custom XYZ" and self.custom_url:
            return self.custom_url.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y))
        return None

    def _apply_style(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        if self.style == "OSM Cinematic Dark":
            arr = np.asarray(img, dtype=np.float32) / 255.0
            # Invert into sleek slate-blue night map with muted road contrast
            inv = 1.0 - arr
            lum = 0.299 * inv[:, :, 0] + 0.587 * inv[:, :, 1] + 0.114 * inv[:, :, 2]
            dark = np.zeros_like(arr)
            dark[:, :, 0] = np.clip(lum * 0.62 + 0.055, 0.0, 1.0)
            dark[:, :, 1] = np.clip(lum * 0.72 + 0.075, 0.0, 1.0)
            dark[:, :, 2] = np.clip(lum * 0.92 + 0.115, 0.0, 1.0)
            return Image.fromarray((dark * 255.0).astype(np.uint8), mode="RGB")
        return img

    def _fallback_tile(self, z: int, x: int, y: int) -> Image.Image:
        bg = (14, 22, 36) if "Dark" in self.style else (232, 236, 242)
        grid = (28, 42, 66) if "Dark" in self.style else (200, 210, 224)
        im = Image.new("RGB", (256, 256), bg)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 255, 255], outline=grid, width=1)
        d.line([(128, 0), (128, 255)], fill=grid, width=1)
        d.line([(0, 128), (255, 128)], fill=grid, width=1)
        return im

    def get_tile(self, z: int, x: int, y: int) -> Image.Image:
        n = 1 << z
        x_wrap = x % n
        if y < 0 or y >= n:
            return self._fallback_tile(z, x_wrap, y)
        mkey = (self.provider_key, z, x_wrap, y)

        with self.lock:
            if mkey in self.mem_cache:
                self.mem_cache.move_to_end(mkey)
                return self.mem_cache[mkey]

        cache_path = TILE_CACHE_DIR / self.provider_key / str(z) / str(x_wrap) / f"{y}.png"
        img: Optional[Image.Image] = None

        if cache_path.exists():
            age = time.time() - cache_path.stat().st_mtime
            if age < TILE_CACHE_TTL_SEC or self.offline_only:
                try:
                    img = Image.open(cache_path).convert("RGB")
                except Exception:
                    img = None

        if img is None and not self.offline_only and mkey not in self.failed_tiles:
            url = self._tile_url(z, x_wrap, y)
            if url:
                try:
                    resp = self.session.get(url, timeout=8)
                    if resp.status_code == 200 and resp.content:
                        cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_path.write_bytes(resp.content)
                        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    else:
                        self.failed_tiles.add(mkey)
                except Exception:
                    self.failed_tiles.add(mkey)

        if img is None:
            styled = self._fallback_tile(z, x_wrap, y)
        else:
            styled = self._apply_style(img)

        with self.lock:
            self.mem_cache[mkey] = styled
            if len(self.mem_cache) > self.max_mem_tiles:
                self.mem_cache.popitem(last=False)
        return styled

    def render_viewport(self, center_lat: float, center_lon: float, zoom_f: float, width: int, height: int) -> Tuple[Image.Image, int, float, float, float]:
        tile_z = max(1, min(16, int(round(zoom_f))))
        scale = 2.0 ** (zoom_f - tile_z)
        vw = width / scale
        vh = height / scale

        cx_t = lon_to_wx(center_lon, tile_z)
        cy_t = lat_to_wy(center_lat, tile_z)
        left = cx_t - vw / 2.0
        top = cy_t - vh / 2.0
        right = cx_t + vw / 2.0
        bottom = cy_t + vh / 2.0

        tx_min = math.floor(left / 256.0)
        tx_max = math.floor((right - 1e-6) / 256.0)
        ty_min = math.floor(top / 256.0)
        ty_max = math.floor((bottom - 1e-6) / 256.0)

        coords = [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]
        # Max 2 download threads per OSM Tile Usage Policy
        fetched: Dict[Tuple[int, int], Image.Image] = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {pool.submit(self.get_tile, tile_z, tx, ty): (tx, ty) for (tx, ty) in coords}
            for fut in as_completed(futs):
                fetched[futs[fut]] = fut.result()

        canvas_w = (tx_max - tx_min + 1) * 256
        canvas_h = (ty_max - ty_min + 1) * 256
        mosaic = Image.new("RGB", (canvas_w, canvas_h), (14, 22, 36) if "Dark" in self.style else (232, 236, 242))
        for (tx, ty), tile_im in fetched.items():
            mosaic.paste(tile_im, ((tx - tx_min) * 256, (ty - ty_min) * 256))

        crop_box = (
            left - tx_min * 256.0,
            top - ty_min * 256.0,
            right - tx_min * 256.0,
            bottom - ty_min * 256.0,
        )
        cropped = mosaic.crop((int(math.floor(crop_box[0])), int(math.floor(crop_box[1])),
                               int(math.ceil(crop_box[2])), int(math.ceil(crop_box[3]))))
        out = cropped.resize((width, height), Image.Resampling.BILINEAR)
        return out, tile_z, left, top, scale


# ---------------------------------------------------------------------------
# Procedural Ambient Documentary Audio Generator (Chunked Low-RAM)
# ---------------------------------------------------------------------------
def generate_ambient_wav(wav_path: Path, duration_sec: float, sr: int = 44100) -> None:
    chords = [
        [130.81, 196.00, 246.94, 293.66],  # Cmaj9
        [110.00, 164.81, 196.00, 261.63],  # Am7
        [87.31, 130.81, 174.61, 220.00],   # Fmaj7
        [98.00, 146.83, 196.00, 246.94],   # G6
    ]
    total_samples = max(1, int(duration_sec * sr))
    chunk_samples = sr * 10
    chord_len = 8.0
    fade_in = min(2.0, duration_sec * 0.15)
    fade_out = min(2.5, duration_sec * 0.18)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)

        for start in range(0, total_samples, chunk_samples):
            end = min(total_samples, start + chunk_samples)
            t = (np.arange(start, end, dtype=np.float64) / sr)
            left = np.zeros_like(t)
            right = np.zeros_like(t)

            # Smooth chord blend using overlapping cosine windows
            chord_idx = (t / chord_len).astype(np.int64)
            phase_in_chord = np.mod(t, chord_len) / chord_len
            env = np.sin(phase_in_chord * math.pi) ** 0.7

            unique_chords = np.unique(chord_idx)
            for ci in unique_chords:
                mask = chord_idx == ci
                tm = t[mask]
                notes = chords[int(ci) % len(chords)]
                sig_l = np.zeros_like(tm)
                sig_r = np.zeros_like(tm)
                for ni, freq in enumerate(notes):
                    detune = 1.0 + (ni - 1.5) * 0.0018
                    w = np.sin(2.0 * math.pi * freq * tm) + 0.35 * np.sin(2.0 * math.pi * freq * 2.0 * tm)
                    pan = 0.25 + 0.5 * (ni / max(1, len(notes) - 1))
                    sig_l += w * (1.0 - pan) * 0.16
                    sig_r += np.sin(2.0 * math.pi * freq * detune * tm) * pan * 0.16 + w * pan * 0.06
                left[mask] = sig_l * env[mask]
                right[mask] = sig_r * env[mask]

            # Gentle breathing LFO
            lfo = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.08 * t)
            left *= lfo
            right *= lfo

            # Master fade in/out
            fade = np.ones_like(t)
            if fade_in > 0:
                fade = np.minimum(fade, np.clip(t / fade_in, 0.0, 1.0))
            if fade_out > 0:
                fade = np.minimum(fade, np.clip((duration_sec - t) / fade_out, 0.0, 1.0))
            left = np.clip(left * fade * 0.65, -0.95, 0.95)
            right = np.clip(right * fade * 0.65, -0.95, 0.95)

            stereo = np.column_stack((left, right))
            wf.writeframes((stereo * 32767.0).astype(np.int16).tobytes())


# ---------------------------------------------------------------------------
# Font & Drawing Helpers
# ---------------------------------------------------------------------------
def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    key = (size, bold)
    if key in FONT_CACHE:
        return FONT_CACHE[key]
    candidates = (
        [
            "DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
        if bold
        else [
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    )
    font = None
    for path in candidates:
        try:
            font = ImageFont.truetype(path, size=size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    FONT_CACHE[key] = font
    return font


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font: ImageFont.ImageFont, fill: Tuple[int, ...]) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2.0, cy - th / 2.0), text, font=font, fill=fill)


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    fill: Tuple[int, ...],
    width: int,
    dash_px: float = 12.0,
    gap_px: float = 8.0,
) -> None:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_px)
        draw.line([(p1[0] + ux * pos, p1[1] + uy * pos), (p1[0] + ux * end, p1[1] + uy * end)], fill=fill, width=width)
        pos = end + gap_px


def fit_bbox_zoom(lats: np.ndarray, lons: np.ndarray, width: int, height: int, pad: float = 0.78) -> Tuple[float, float, float]:
    min_lat, max_lat = float(np.min(lats)), float(np.max(lats))
    min_lon, max_lon = float(np.min(lons)), float(np.max(lons))
    c_lat = (min_lat + max_lat) / 2.0
    c_lon = (min_lon + max_lon) / 2.0
    wx0_span = max(1e-4, abs(lon_to_wx(max_lon, 0) - lon_to_wx(min_lon, 0)))
    wy0_span = max(1e-4, abs(lat_to_wy(min_lat, 0) - lat_to_wy(max_lat, 0)))
    zx = math.log2((width * pad) / wx0_span)
    zy = math.log2((height * pad) / wy0_span)
    return c_lat, c_lon, max(2.2, min(14.5, min(zx, zy)))


# ---------------------------------------------------------------------------
# Chunked Crash-Safe Resumable Video Renderer
# ---------------------------------------------------------------------------
def build_timeline_curve(points: List[TrackPoint], gap_hours: float, compressed: bool) -> np.ndarray:
    n = len(points)
    if n <= 1:
        return np.array([0.0], dtype=np.float64)
    epochs = np.array([p.epoch for p in points], dtype=np.float64)
    if not compressed:
        span = max(1.0, epochs[-1] - epochs[0])
        return (epochs - epochs[0]) / span

    gap_sec = gap_hours * 3600.0
    weights = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        dt_s = max(0.0, epochs[i] - epochs[i - 1])
        if points[i].is_gap_break or dt_s > gap_sec:
            w = 2.0  # brisk glide across missing-data periods
        else:
            w = max(0.15, min(dt_s / 60.0, 12.0))
        weights[i] = weights[i - 1] + w
    total = max(1e-6, weights[-1])
    return weights / total


def render_documentary_video(
    bundle: DatasetBundle,
    output_path: Path,
    title: str,
    width: int,
    height: int,
    fps: int,
    duration_sec: float,
    tile_style: str,
    carto_key: str,
    custom_tile_url: str,
    offline_only: bool,
    compressed_pacing: bool,
    gap_threshold_hours: float,
    max_zoom_cap: float,
    privacy_mode: bool,
    privacy_radius_m: float,
    show_context_pins: bool,
    show_photos: bool,
    add_ambient_audio: bool,
    progress_cb: Any = None,
    render_key: Optional[str] = None,
    chunk_sec: float = 3.0,
    resume_config: Optional[Dict[str, Any]] = None,
    force_restart: bool = False,
) -> Tuple[Path, Optional[str], bool]:
    pts = bundle.points
    if not pts:
        raise ValueError("No recorded GPS/Timeline points available in the selected range.")

    # Make sure output dimensions are even for libx264 yuv420p
    width = width if width % 2 == 0 else width - 1
    height = height if height % 2 == 0 else height - 1
    ui_scale = min(width / 1280.0, height / 720.0)

    lats = np.array([p.lat for p in pts], dtype=np.float64)
    lons = np.array([p.lon for p in pts], dtype=np.float64)
    wx0 = np.array([lon_to_wx(p.lon, 0) for p in pts], dtype=np.float64)
    wy0 = np.array([lat_to_wy(p.lat, 0) for p in pts], dtype=np.float64)
    is_gap = np.array([p.is_gap_break for p in pts], dtype=bool)
    is_sparse = np.array([p.is_sparse_anchor for p in pts], dtype=bool)
    curve = build_timeline_curve(pts, gap_threshold_hours, compressed_pacing)

    # Pre-project visits & context pins at zoom 0
    visit_wx0 = np.array([lon_to_wx(v.lon, 0) for v in bundle.visits], dtype=np.float64) if bundle.visits else np.empty(0)
    visit_wy0 = np.array([lat_to_wy(v.lat, 0) for v in bundle.visits], dtype=np.float64) if bundle.visits else np.empty(0)
    visit_start = np.array([v.start_epoch for v in bundle.visits], dtype=np.float64) if bundle.visits else np.empty(0)
    visit_end = np.array([v.end_epoch for v in bundle.visits], dtype=np.float64) if bundle.visits else np.empty(0)

    ctx_wx0 = np.array([lon_to_wx(c.lon, 0) for c in bundle.context_pins], dtype=np.float64) if bundle.context_pins else np.empty(0)
    ctx_wy0 = np.array([lat_to_wy(c.lat, 0) for c in bundle.context_pins], dtype=np.float64) if bundle.context_pins else np.empty(0)

    # Decode photo thumbnails once
    photo_imgs: List[Tuple[float, str, float, float, Image.Image]] = []
    if show_photos and bundle.photos:
        for ph in bundle.photos:
            if ph.thumb_bytes:
                try:
                    pim = Image.open(io.BytesIO(ph.thumb_bytes)).convert("RGB")
                    photo_imgs.append((ph.epoch, ph.local_str, ph.lat, ph.lon, pim))
                except Exception:
                    pass

    # Precompute cumulative segment distance (straight-line visual counter where GPS exists; skips long gaps)
    cum_dist_km = np.zeros(len(pts), dtype=np.float64)
    for i in range(1, len(pts)):
        if pts[i].is_gap_break:
            cum_dist_km[i] = cum_dist_km[i - 1]
        else:
            cum_dist_km[i] = cum_dist_km[i - 1] + haversine_km(pts[i - 1].lat, pts[i - 1].lon, pts[i].lat, pts[i].lon)

    fit_lat, fit_lon, fit_z = fit_bbox_zoom(lats, lons, width, height)
    home_coord = bundle.home_coord

    tm = TileManager(tile_style, carto_api_key=carto_key, custom_url=custom_tile_url, offline_only=offline_only)

    total_frames = max(1, int(round(duration_sec * fps)))
    intro_sec = min(3.5, max(1.2, duration_sec * 0.12))
    outro_sec = min(4.2, max(1.4, duration_sec * 0.12))
    active_sec = max(1.0, duration_sec - intro_sec - outro_sec)

    # Fonts
    f_title = load_font(max(18, int(44 * ui_scale)), bold=True)
    f_sub = load_font(max(12, int(20 * ui_scale)), bold=False)
    f_hud_lg = load_font(max(14, int(24 * ui_scale)), bold=True)
    f_hud = load_font(max(10, int(15 * ui_scale)), bold=False)
    f_hud_b = load_font(max(10, int(15 * ui_scale)), bold=True)
    f_sm = load_font(max(9, int(12 * ui_scale)), bold=False)

    # Default initial smooth camera state
    cam_lat, cam_lon, cam_z = fit_lat, fit_lon, max(3.5, fit_z - 1.2)
    alpha_fast = 1.0 - math.exp(-(1.0 / fps) * 4.0)
    alpha_slow = 1.0 - math.exp(-(1.0 / fps) * 1.8)

    attribution = "© OpenStreetMap contributors" if tile_style.startswith("OSM") else (
        "© CARTO · © OpenStreetMap contributors" if tile_style.startswith("CARTO") else "Map tiles © configured provider"
    )
    is_dark = "Dark" in tile_style

    # Setup persistent chunk checkpoint directory
    if not render_key:
        render_key = sha256_bytes(f"{output_path.name}|{total_frames}|{width}x{height}|{fps}".encode("utf-8"))[:20]

    job_dir = RENDER_CHECKPOINT_DIR / render_key
    state_file = job_dir / "state.json"
    if force_restart and job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    job_dir.mkdir(parents=True, exist_ok=True)
    RENDER_DIR.mkdir(parents=True, exist_ok=True)

    # Clean up any interrupted temporary artifacts from an abrupt exit
    for leftover in list(job_dir.glob("*.tmp.mp4")) + list(job_dir.glob("*.tmp.wav")) + list(job_dir.glob("*.tmp.*")):
        try:
            leftover.unlink()
        except OSError:
            pass

    chunk_frames = max(fps, int(round(max(1.0, float(chunk_sec)) * fps)))
    completed_chunks: List[str] = []
    camera_after_chunk: Dict[str, Dict[str, float]] = {}
    next_frame_idx = 0
    was_resumed = False
    target_output_path = output_path

    saved_state = read_json_safe(state_file)
    if isinstance(saved_state, dict) and not force_restart:
        if saved_state.get("status") == "complete" and saved_state.get("output_path"):
            prev_out = Path(saved_state["output_path"])
            if prev_out.exists() and prev_out.stat().st_size > 0:
                if progress_cb:
                    progress_cb(1.0, f"Loaded completed video from checkpoint: {prev_out.name}")
                return prev_out, None, True

        if saved_state.get("total_frames") == total_frames:
            chunk_frames = int(saved_state.get("chunk_frames") or chunk_frames)
            saved_chunks = list(saved_state.get("completed_chunks") or [])
            camera_after_chunk = dict(saved_state.get("camera_after_chunk") or {})
            if saved_state.get("output_path"):
                target_output_path = Path(saved_state["output_path"])

            # Verify every recorded chunk still exists and is non-empty
            valid_chunks: List[str] = []
            for cname in saved_chunks:
                cpath = job_dir / cname
                if cpath.exists() and cpath.stat().st_size > 0:
                    valid_chunks.append(cname)
                else:
                    break
            completed_chunks = valid_chunks
            next_frame_idx = min(total_frames, len(completed_chunks) * chunk_frames)

            if completed_chunks:
                last_cam = camera_after_chunk.get(str(len(completed_chunks) - 1)) or saved_state.get("camera_state")
                if isinstance(last_cam, dict):
                    cam_lat = float(last_cam.get("cam_lat", cam_lat))
                    cam_lon = float(last_cam.get("cam_lon", cam_lon))
                    cam_z = float(last_cam.get("cam_z", cam_z))
                was_resumed = True

    def _persist_state(status: str, last_date: str = "") -> None:
        atomic_write_json(
            state_file,
            {
                "render_key": render_key,
                "dataset_sig": bundle.dataset_sig,
                "parse_key": bundle.parse_key,
                "source_names": bundle.source_names,
                "status": status,
                "output_path": str(target_output_path),
                "total_frames": total_frames,
                "chunk_frames": chunk_frames,
                "total_chunks": int(math.ceil(total_frames / chunk_frames)),
                "next_frame_idx": next_frame_idx,
                "completed_chunks": completed_chunks,
                "camera_state": {"cam_lat": cam_lat, "cam_lon": cam_lon, "cam_z": cam_z},
                "camera_after_chunk": camera_after_chunk,
                "last_date": last_date,
                "config": resume_config or {},
                "updated_at": dt.datetime.now().isoformat(),
            },
        )

    _persist_state("rendering", last_date=pts[0].local_str[:10] if next_frame_idx == 0 else "")

    if was_resumed and progress_cb:
        progress_cb(
            next_frame_idx / total_frames,
            f"Resuming render from frame {next_frame_idx + 1}/{total_frames} (chunk {len(completed_chunks) + 1}/{int(math.ceil(total_frames / chunk_frames))})...",
        )

    # Consistent libx264 parameters so FFmpeg concat -c copy stays frame-accurate
    chunk_ffmpeg_params = [
        "-movflags", "+faststart",
        "-crf", "21",
        "-preset", "veryfast",
        "-g", str(fps),
        "-keyint_min", str(fps),
        "-sc_threshold", "0",
        "-video_track_timescale", "90000",
    ]

    # Render remaining chunks sequentially with atomic checkpointing after each chunk
    total_chunks = int(math.ceil(total_frames / chunk_frames))
    while next_frame_idx < total_frames:
        chunk_idx = len(completed_chunks)
        chunk_start = next_frame_idx
        chunk_end = min(total_frames, chunk_start + chunk_frames)
        final_chunk_name = f"chunk_{chunk_idx:05d}.mp4"
        final_chunk_path = job_dir / final_chunk_name
        tmp_chunk_path = job_dir / f"chunk_{chunk_idx:05d}.tmp.mp4"

        writer = imageio.get_writer(
            str(tmp_chunk_path),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=2,
            ffmpeg_params=chunk_ffmpeg_params,
        )
        last_date_in_chunk = ""
        chunk_ok = False
        try:
            for fi in range(chunk_start, chunk_end):
                t = fi / fps
                if t < intro_sec:
                    phase = "intro"
                    p_norm = 0.0
                    cur_idx = 0
                    frac = 0.0
                elif t < intro_sec + active_sec:
                    phase = "active"
                    p_norm = (t - intro_sec) / active_sec
                    pos = int(np.searchsorted(curve, p_norm, side="right")) - 1
                    cur_idx = max(0, min(len(pts) - 1, pos))
                    if cur_idx < len(pts) - 1 and curve[cur_idx + 1] > curve[cur_idx]:
                        frac = (p_norm - curve[cur_idx]) / (curve[cur_idx + 1] - curve[cur_idx])
                        frac = max(0.0, min(1.0, frac))
                    else:
                        frac = 0.0
                else:
                    phase = "outro"
                    p_norm = 1.0
                    cur_idx = len(pts) - 1
                    frac = 0.0

                p_cur = pts[cur_idx]
                last_date_in_chunk = p_cur.local_str[:10]
                if cur_idx < len(pts) - 1 and not pts[cur_idx + 1].is_gap_break:
                    p_nxt = pts[cur_idx + 1]
                    cur_lat = p_cur.lat + (p_nxt.lat - p_cur.lat) * frac
                    cur_lon = p_cur.lon + (p_nxt.lon - p_cur.lon) * frac
                    cur_ep = p_cur.epoch + (p_nxt.epoch - p_cur.epoch) * frac
                    cur_dist = cum_dist_km[cur_idx] + (cum_dist_km[cur_idx + 1] - cum_dist_km[cur_idx]) * frac
                else:
                    cur_lat, cur_lon, cur_ep, cur_dist = p_cur.lat, p_cur.lon, p_cur.epoch, cum_dist_km[cur_idx]

                # Determine target camera
                if phase == "intro":
                    t_zoom = max(4.2, fit_z - 1.5)
                    t_lat, t_lon = fit_lat, fit_lon
                    cam_lat += (t_lat - cam_lat) * alpha_slow
                    cam_lon += (t_lon - cam_lon) * alpha_slow
                    cam_z += (t_zoom - cam_z) * alpha_slow
                elif phase == "outro":
                    cam_lat += (fit_lat - cam_lat) * alpha_slow
                    cam_lon += (fit_lon - cam_lon) * alpha_slow
                    cam_z += (fit_z - cam_z) * alpha_slow
                else:
                    # Adaptive zoom from local movement radius
                    w_l = max(0, cur_idx - 12)
                    w_r = min(len(pts), cur_idx + 13)
                    r_lat_span = float(np.max(lats[w_l:w_r]) - np.min(lats[w_l:w_r]))
                    r_lon_span = float(np.max(lons[w_l:w_r]) - np.min(lons[w_l:w_r]))
                    span_deg = max(r_lat_span, r_lon_span)
                    if p_cur.mode.upper() == "FLYING" or span_deg > 2.5:
                        t_zoom = min(max_zoom_cap, 6.2)
                    elif span_deg > 0.4:
                        t_zoom = min(max_zoom_cap, 8.8)
                    elif span_deg > 0.08:
                        t_zoom = min(max_zoom_cap, 11.2)
                    else:
                        t_zoom = min(max_zoom_cap, 13.6)

                    # Home privacy zoom cap
                    if privacy_mode and home_coord is not None:
                        d_home_m = haversine_km(cur_lat, cur_lon, home_coord[0], home_coord[1]) * 1000.0
                        if d_home_m < privacy_radius_m * 2.5:
                            t_zoom = min(t_zoom, 13.0)

                    cam_lat += (cur_lat - cam_lat) * alpha_fast
                    cam_lon += (cur_lon - cam_lon) * alpha_fast
                    cam_z += (t_zoom - cam_z) * alpha_fast

                # Render map base layer
                base_rgb, tile_z, left_t, top_t, scale = tm.render_viewport(cam_lat, cam_lon, cam_z, width, height)
                base_rgba = base_rgb.convert("RGBA")
                overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)

                z_mult = (2.0 ** tile_z) * scale
                left_wx0 = left_t / (2.0 ** tile_z)
                top_wy0 = top_t / (2.0 ** tile_z)

                def _to_px(x0_val: float, y0_val: float) -> Tuple[float, float]:
                    return (x0_val - left_wx0) * z_mult, (y0_val - top_wy0) * z_mult

                # 1. Context pins (saved / reviews / kml) — clearly styled hollow rings
                if show_context_pins and len(ctx_wx0) > 0:
                    cx_arr = (ctx_wx0 - left_wx0) * z_mult
                    cy_arr = (ctx_wy0 - top_wy0) * z_mult
                    r_ctx = max(3, int(4 * ui_scale))
                    for x, y in zip(cx_arr, cy_arr):
                        if -20 <= x <= width + 20 and -20 <= y <= height + 20:
                            draw.ellipse([x - r_ctx, y - r_ctx, x + r_ctx, y + r_ctx], outline=(251, 191, 36, 140), width=max(1, int(1.5 * ui_scale)))

                # 2. Cumulative GPS trail up to cur_idx (screen-space simplified for speed)
                max_draw_idx = len(pts) - 1 if phase == "outro" else cur_idx
                trail_color_glow = (56, 189, 248, 55) if is_dark else (37, 99, 235, 55)
                trail_color_main = (59, 130, 246, 215) if is_dark else (29, 78, 216, 215)
                gap_color = (251, 191, 36, 130)
                w_glow = max(3, int(6 * ui_scale))
                w_main = max(2, int(2.6 * ui_scale))

                px_all = (wx0[: max_draw_idx + 1] - left_wx0) * z_mult
                py_all = (wy0[: max_draw_idx + 1] - top_wy0) * z_mult

                seg_buf: List[Tuple[float, float]] = []
                last_kept: Optional[Tuple[float, float]] = None
                for i in range(max_draw_idx + 1):
                    pt_px = (float(px_all[i]), float(py_all[i]))
                    if i > 0 and (is_gap[i] or is_sparse[i]):
                        if len(seg_buf) >= 2:
                            draw.line(seg_buf, fill=trail_color_glow, width=w_glow, joint="curve")
                            draw.line(seg_buf, fill=trail_color_main, width=w_main, joint="curve")
                        seg_buf = []
                        p_prev = (float(px_all[i - 1]), float(py_all[i - 1]))
                        draw_dashed_line(draw, p_prev, pt_px, gap_color, width=max(1, int(2 * ui_scale)))
                        last_kept = pt_px
                        seg_buf.append(pt_px)
                        continue

                    if last_kept is None or abs(pt_px[0] - last_kept[0]) + abs(pt_px[1] - last_kept[1]) >= 2.0 or i == max_draw_idx:
                        seg_buf.append(pt_px)
                        last_kept = pt_px

                if len(seg_buf) >= 2:
                    draw.line(seg_buf, fill=trail_color_glow, width=w_glow, joint="curve")
                    draw.line(seg_buf, fill=trail_color_main, width=w_main, joint="curve")

                # Connect tail smoothly to interpolated active marker
                cur_px = _to_px(lon_to_wx(cur_lon, 0), lat_to_wy(cur_lat, 0))
                if phase == "active" and cur_idx < len(pts) - 1 and not is_gap[cur_idx + 1]:
                    p_prev_px = (float(px_all[-1]), float(py_all[-1]))
                    _, m_col = mode_label_color(p_cur.mode)
                    draw.line([p_prev_px, cur_px], fill=(m_col[0], m_col[1], m_col[2], 240), width=max(2, int(3.2 * ui_scale)))

                # 3. Stop / Visit markers for visits encountered up to current epoch
                active_visit_label = ""
                if len(visit_start) > 0:
                    seen_v_idx = np.where(visit_start <= cur_ep)[0]
                    r_v = max(2, int(3.5 * ui_scale))
                    # Limit rendered static pins to keep high-year frames crisp
                    step_v = max(1, len(seen_v_idx) // 350)
                    for vi in seen_v_idx[::step_v]:
                        vx, vy = _to_px(float(visit_wx0[vi]), float(visit_wy0[vi]))
                        if -20 <= vx <= width + 20 and -20 <= vy <= height + 20:
                            vobj = bundle.visits[int(vi)]
                            col_v = (244, 63, 94, 175) if vobj.semantic_type.upper() == "HOME" else (56, 189, 248, 170)
                            draw.ellipse([vx - r_v, vy - r_v, vx + r_v, vy + r_v], fill=col_v)

                    # Active stop badge check
                    live_hits = np.where((visit_start <= cur_ep) & (visit_end >= cur_ep))[0]
                    if len(live_hits) > 0:
                        lv = bundle.visits[int(live_hits[-1])]
                        sem = lv.semantic_type.upper()
                        if privacy_mode and sem == "HOME":
                            active_visit_label = "HOME · Masked Area"
                        elif lv.name:
                            active_visit_label = lv.name[:38]
                        elif sem != "UNKNOWN":
                            active_visit_label = sem.replace("_", " ").title()
                        else:
                            active_visit_label = "Recorded Visit Stop"

                # 4. Pulsing Google-Maps-style position marker
                if phase == "active":
                    _, m_col = mode_label_color(p_cur.mode)
                    pulse = 0.5 + 0.5 * math.sin(t * 6.0)
                    r_halo = int((11 + 10 * pulse) * ui_scale)
                    r_ring = int(9 * ui_scale)
                    r_dot = int(5.5 * ui_scale)
                    cx, cy = cur_px
                    draw.ellipse([cx - r_halo, cy - r_halo, cx + r_halo, cy + r_halo], fill=(m_col[0], m_col[1], m_col[2], int(85 * (1.0 - 0.55 * pulse))))
                    draw.ellipse([cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring], fill=(255, 255, 255, 245))
                    draw.ellipse([cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot], fill=(m_col[0], m_col[1], m_col[2], 255))

                # 5. Optional photo popup card when a timestamped photo falls close to current time
                if phase == "active" and photo_imgs:
                    for ph_ep, ph_str, _, _, ph_im in photo_imgs:
                        if abs(ph_ep - cur_ep) < 12 * 3600:
                            pw, ph_h = ph_im.size
                            tw = int(pw * ui_scale * 0.9)
                            th = int(ph_h * ui_scale * 0.9)
                            resized_ph = ph_im.resize((max(40, tw), max(30, th)), Image.Resampling.BILINEAR)
                            px_card = width - resized_ph.width - int(28 * ui_scale)
                            py_card = int(28 * ui_scale)
                            draw.rounded_rectangle(
                                [px_card - 8, py_card - 8, px_card + resized_ph.width + 8, py_card + resized_ph.height + int(28 * ui_scale)],
                                radius=10,
                                fill=(15, 23, 42, 220),
                                outline=(148, 163, 184, 160),
                                width=1,
                            )
                            base_rgba.paste(resized_ph, (px_card, py_card))
                            draw.text((px_card, py_card + resized_ph.height + int(4 * ui_scale)), f"Maps Photo · {ph_str[:10]}", font=f_sm, fill=(226, 232, 240, 240))
                            break

                # 6. Top-left minimal HUD badge (date, mode, distance, gap warning)
                if phase in ("active", "outro"):
                    pad_m = int(22 * ui_scale)
                    card_w = int(370 * ui_scale)
                    card_h = int((112 if active_visit_label or (phase == "active" and pts[cur_idx].is_gap_break) else 90) * ui_scale)
                    draw.rounded_rectangle(
                        [pad_m, pad_m, pad_m + card_w, pad_m + card_h],
                        radius=int(12 * ui_scale),
                        fill=(10, 16, 30, 212),
                        outline=(71, 85, 105, 180),
                        width=1,
                    )
                    mode_lbl, mode_col = mode_label_color(p_cur.mode)
                    draw.text((pad_m + int(16 * ui_scale), pad_m + int(12 * ui_scale)), p_cur.local_str, font=f_hud_lg, fill=(248, 250, 252, 255))
                    badge_y = pad_m + int(48 * ui_scale)
                    draw.ellipse([pad_m + int(16 * ui_scale), badge_y + int(3 * ui_scale), pad_m + int(26 * ui_scale), badge_y + int(13 * ui_scale)], fill=(mode_col[0], mode_col[1], mode_col[2], 255))
                    conf_note = ""
                    if p_cur.prob is not None and p_cur.prob < 0.5:
                        conf_note = " (low conf.)"
                    draw.text((pad_m + int(34 * ui_scale), badge_y), f"{mode_lbl}{conf_note}   ·   ~{cur_dist:,.1f} km", font=f_hud, fill=(203, 213, 225, 255))
                    if phase == "active" and pts[cur_idx].is_gap_break:
                        draw.text((pad_m + int(16 * ui_scale), pad_m + int(76 * ui_scale)), "▲ NO RECORDED DATA GAP (dashed connector)", font=f_sm, fill=(251, 191, 36, 245))
                    elif active_visit_label:
                        draw.text((pad_m + int(16 * ui_scale), pad_m + int(76 * ui_scale)), f"● {active_visit_label}", font=f_hud_b, fill=(125, 211, 252, 250))

                # 7. Bottom timeline scrubber HUD bar
                bar_h = int(58 * ui_scale)
                draw.rectangle([0, height - bar_h, width, height], fill=(8, 13, 24, 215))
                s_x0 = int(28 * ui_scale)
                s_x1 = width - int(28 * ui_scale)
                s_y = height - int(22 * ui_scale)
                draw.rounded_rectangle([s_x0, s_y - 3, s_x1, s_y + 3], radius=3, fill=(51, 65, 85, 255))
                fill_x = s_x0 + (s_x1 - s_x0) * p_norm
                draw.rounded_rectangle([s_x0, s_y - 3, fill_x, s_y + 3], radius=3, fill=(56, 189, 248, 255))
                r_knob = max(4, int(6 * ui_scale))
                draw.ellipse([fill_x - r_knob, s_y - r_knob, fill_x + r_knob, s_y + r_knob], fill=(248, 250, 252, 255))

                draw.text((s_x0, height - int(48 * ui_scale)), f"{pts[0].local_str[:10]}", font=f_sm, fill=(148, 163, 184, 255))
                draw_centered_text(draw, width / 2.0, height - int(42 * ui_scale), f"{p_cur.year} · {dt.date(p_cur.year, p_cur.month, 1).strftime('%B').upper()}", f_hud_b, (226, 232, 240, 255))
                end_txt = pts[-1].local_str[:10]
                eb = draw.textbbox((0, 0), end_txt, font=f_sm)
                draw.text((s_x1 - (eb[2] - eb[0]), height - int(48 * ui_scale)), end_txt, font=f_sm, fill=(148, 163, 184, 255))

                # Attribution pill (required by OSM / CARTO terms)
                ab = draw.textbbox((0, 0), attribution, font=f_sm)
                draw.text((width - (ab[2] - ab[0]) - int(14 * ui_scale), height - bar_h - int(20 * ui_scale)), attribution, font=f_sm, fill=(203, 213, 225, 195))

                # 8. Opening cinematic title card
                if phase == "intro":
                    fade = 1.0 - max(0.0, (t - intro_sec * 0.65) / max(0.1, intro_sec * 0.35))
                    alpha_bg = int(175 * fade)
                    alpha_tx = int(255 * fade)
                    draw.rectangle([0, 0, width, height], fill=(4, 8, 16, alpha_bg))
                    draw_centered_text(draw, width / 2.0, height * 0.43, title.upper(), f_title, (248, 250, 252, alpha_tx))
                    draw_centered_text(draw, width / 2.0, height * 0.53, "EVERY JOURNEY LEAVES A TRACE.", f_sub, (56, 189, 248, alpha_tx))
                    draw_centered_text(draw, width / 2.0, height * 0.61, f"{pts[0].local_str[:10]}  →  {pts[-1].local_str[:10]}", f_hud, (203, 213, 225, alpha_tx))

                # 9. Closing summary & fade to black
                elif phase == "outro":
                    ot = (t - (intro_sec + active_sec)) / max(0.1, outro_sec)
                    fade_in = min(1.0, ot / 0.35)
                    fade_blk = max(0.0, (ot - 0.78) / 0.22)
                    draw.rectangle([0, 0, width, height], fill=(4, 8, 16, int(195 * fade_in)))
                    a_tx = int(255 * fade_in)
                    draw_centered_text(draw, width / 2.0, height * 0.38, "MY LIFE IN MOTION", f_title, (248, 250, 252, a_tx))
                    draw_centered_text(draw, width / 2.0, height * 0.48, "THOUSANDS OF MOVEMENTS. YEARS OF MEMORIES. ONE JOURNEY.", f_sub, (56, 189, 248, a_tx))
                    summary_line = (
                        f"{pts[0].local_str[:10]} → {pts[-1].local_str[:10]}   |   "
                        f"{bundle.stats['total_points']:,} path pts · {bundle.stats['total_visits']:,} visits · {bundle.stats['active_days']:,} active days"
                    )
                    draw_centered_text(draw, width / 2.0, height * 0.56, summary_line, f_hud, (203, 213, 225, a_tx))
                    if fade_blk > 0:
                        draw.rectangle([0, 0, width, height], fill=(0, 0, 0, int(255 * fade_blk)))

                # Composite & emit RGB frame
                frame_img = Image.alpha_composite(base_rgba, overlay).convert("RGB")
                writer.append_data(np.asarray(frame_img, dtype=np.uint8))

                if progress_cb and (fi % max(1, total_frames // 100) == 0 or fi == total_frames - 1):
                    progress_cb(
                        (fi + 1) / total_frames,
                        f"Rendering frame {fi + 1}/{total_frames} · Chunk {chunk_idx + 1}/{total_chunks} ({p_cur.local_str[:10]})",
                    )
            chunk_ok = True
        finally:
            writer.close()
            if not chunk_ok and tmp_chunk_path.exists():
                try:
                    tmp_chunk_path.unlink()
                except OSError:
                    pass

        # Atomically finalize this chunk and persist state for crash-safe resume
        os.replace(tmp_chunk_path, final_chunk_path)
        completed_chunks.append(final_chunk_name)
        camera_after_chunk[str(chunk_idx)] = {"cam_lat": cam_lat, "cam_lon": cam_lon, "cam_z": cam_z}
        next_frame_idx = chunk_end
        _persist_state("rendering", last_date=last_date_in_chunk)

    # Concatenate all completed H.264 chunks cleanly (zero re-encoding)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    silent_mp4 = job_dir / "silent_full.mp4"
    if not (silent_mp4.exists() and silent_mp4.stat().st_size > 0):
        if progress_cb:
            progress_cb(0.97, f"Joining {len(completed_chunks)} saved video chunks...")
        concat_list = job_dir / "concat_list.txt"
        concat_list.write_text("\n".join(f"file '{name}'" for name in completed_chunks) + "\n", encoding="utf-8")
        silent_tmp = job_dir / "silent_full.tmp.mp4"
        concat_cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", concat_list.name,
            "-c", "copy",
            "-movflags", "+faststart",
            silent_tmp.name,
        ]
        res_cat = subprocess.run(concat_cmd, cwd=str(job_dir), capture_output=True, text=True)
        if res_cat.returncode != 0:
            raise RuntimeError(f"Failed to concatenate chunks: {res_cat.stderr[-300:]}")
        os.replace(silent_tmp, silent_mp4)
        _persist_state("muxing", last_date=pts[-1].local_str[:10])

    # Optional audio mux via imageio-ffmpeg binary (atomic final output write)
    warn_msg: Optional[str] = None
    out_tmp = target_output_path.with_name(f"{target_output_path.stem}.tmp.mp4")
    if add_ambient_audio:
        wav_path = job_dir / "ambient.wav"
        wav_tmp = job_dir / "ambient.tmp.wav"
        try:
            if not (wav_path.exists() and wav_path.stat().st_size > 0):
                if progress_cb:
                    progress_cb(0.99, "Synthesizing ambient soundtrack & muxing MP4...")
                generate_ambient_wav(wav_tmp, duration_sec)
                os.replace(wav_tmp, wav_path)
            else:
                if progress_cb:
                    progress_cb(0.99, "Muxing cached ambient soundtrack into MP4...")
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i", str(silent_mp4),
                "-i", str(wav_path),
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                str(out_tmp),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                warn_msg = f"Audio mux skipped ({res.stderr[-200:]}); saved silent MP4 instead."
                shutil.copy2(silent_mp4, out_tmp)
        except Exception as exc:
            warn_msg = f"Audio mux skipped ({exc}); saved silent MP4 instead."
            shutil.copy2(silent_mp4, out_tmp)
    else:
        shutil.copy2(silent_mp4, out_tmp)

    os.replace(out_tmp, target_output_path)
    if not (target_output_path.exists() and target_output_path.stat().st_size > 0):
        raise RuntimeError("Final MP4 output file was empty after assembly.")

    _persist_state("complete", last_date=pts[-1].local_str[:10])

    # Clean up intermediate chunks now that final MP4 is verified
    for cname in completed_chunks:
        cpath = job_dir / cname
        if cpath.exists():
            try:
                cpath.unlink()
            except OSError:
                pass
    for extra_name in ("silent_full.mp4", "ambient.wav", "concat_list.txt"):
        ep = job_dir / extra_name
        if ep.exists():
            try:
                ep.unlink()
            except OSError:
                pass

    return target_output_path, warn_msg, was_resumed


# ---------------------------------------------------------------------------
# Google Account OAuth 2.0 + Data Portability API Helper
# ---------------------------------------------------------------------------
def _load_saved_jobs() -> List[Dict[str, Any]]:
    if PORTABILITY_JOBS_FILE.exists():
        try:
            return json.loads(PORTABILITY_JOBS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_jobs(jobs: List[Dict[str, Any]]) -> None:
    PORTABILITY_JOBS_FILE.write_text(json.dumps(jobs, indent=2), encoding="utf-8")


def google_oauth_authorize(client_secrets_bytes: bytes, scopes: List[str]) -> Any:
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise RuntimeError(
            "Install optional Google auth libraries first:\n"
            "pip install google-auth google-auth-oauthlib google-auth-httplib2"
        ) from exc

    creds = None
    if TOKEN_FILE.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), scopes)
        except Exception:
            creds = None

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tf.write(client_secrets_bytes)
                tmp_secret = tf.name
            try:
                flow = InstalledAppFlow.from_client_secrets_file(tmp_secret, scopes)
                creds = flow.run_local_server(port=0)
            finally:
                try:
                    os.unlink(tmp_secret)
                except OSError:
                    pass
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return creds


def portability_initiate(token: str, resource: str) -> Dict[str, Any]:
    url = "https://dataportability.googleapis.com/v1/portabilityArchive:initiate"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    resp = requests.post(url, headers=headers, json={"resources": [resource]}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def portability_poll(token: str, job_id_or_name: str) -> Dict[str, Any]:
    name = job_id_or_name if job_id_or_name.startswith("archiveJobs/") else f"archiveJobs/{job_id_or_name}"
    if not name.endswith("/portabilityArchiveState"):
        name = f"{name}/portabilityArchiveState"
    url = f"https://dataportability.googleapis.com/v1/{name}"
    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.json()


def portability_reset(token: str) -> None:
    url = "https://dataportability.googleapis.com/v1/authorization:reset"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    resp = requests.post(url, headers=headers, json={}, timeout=30)
    resp.raise_for_status()
    if TOKEN_FILE.exists():
        TOKEN_FILE.unlink()


# ---------------------------------------------------------------------------
# Filter Dataset by Date Range (for 10s clip or full 2013–2026 chapters)
# ---------------------------------------------------------------------------
def slice_bundle_by_dates(bundle: DatasetBundle, start_date: dt.date, end_date: dt.date) -> DatasetBundle:
    s_ep = dt.datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp() - 14 * 3600
    e_ep = dt.datetime(end_date.year, end_date.month, end_date.day, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp() + 14 * 3600

    pts = [p for p in bundle.points if start_date.isoformat() <= p.local_str[:10] <= end_date.isoformat()]
    vis = [v for v in bundle.visits if start_date.isoformat() <= v.local_start[:10] <= end_date.isoformat()]
    acts = [a for a in bundle.activities if s_ep <= a.start_epoch <= e_ep]
    phs = [ph for ph in bundle.photos if start_date.isoformat() <= ph.local_str[:10] <= end_date.isoformat()]

    sub = DatasetBundle(
        points=pts,
        visits=vis,
        activities=acts,
        memory_trips=bundle.memory_trips,
        context_pins=bundle.context_pins,
        photos=phs,
        home_coord=bundle.home_coord,
        warnings=bundle.warnings,
        dataset_sig=bundle.dataset_sig,
        parse_key=bundle.parse_key,
        source_names=bundle.source_names,
    )
    unique_places = {v.place_id if v.place_id else (round(v.lat, 4), round(v.lon, 4)) for v in vis}
    active_days = {p.local_str[:10] for p in pts} | {v.local_start[:10] for v in vis}
    sub.stats = {
        **bundle.stats,
        "total_points": len(pts),
        "total_visits": len(vis),
        "unique_places": len(unique_places),
        "total_activities": len(acts),
        "active_days": len(active_days),
        "earliest": pts[0].local_str if pts else "N/A",
        "latest": pts[-1].local_str if pts else "N/A",
    }
    return sub


# ---------------------------------------------------------------------------
# UI Helper to Run or Resume a Render Job
# ---------------------------------------------------------------------------
def _run_render_with_ui(
    ds: DatasetBundle,
    cfg: Dict[str, Any],
    render_key: str,
    carto_key: str,
    offline_only: bool,
    output_path: Path,
    force_restart: bool = False,
) -> None:
    d_start = dt.date.fromisoformat(cfg["d_start"])
    d_end = dt.date.fromisoformat(cfg["d_end"])
    sliced = slice_bundle_by_dates(ds, d_start, d_end)
    if not sliced.points:
        st.error("No points found inside the chosen date range.")
        return

    pbar = st.progress(0.0, text="Starting renderer...")

    def _cb(frac: float, msg: str) -> None:
        try:
            pbar.progress(min(1.0, max(0.0, frac)), text=msg)
        except Exception:
            # Keep flushing completed chunks cleanly even if browser tab closed
            pass

    t0 = time.time()
    try:
        final_path, warn_msg, was_resumed = render_documentary_video(
            bundle=sliced,
            output_path=output_path,
            title=cfg["title"],
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            fps=int(cfg["fps"]),
            duration_sec=float(cfg["duration_sec"]),
            tile_style=cfg["tile_style"],
            carto_key=carto_key,
            custom_tile_url=cfg.get("custom_tile_url", ""),
            offline_only=offline_only,
            compressed_pacing=bool(cfg["compressed_pacing"]),
            gap_threshold_hours=float(cfg["gap_threshold_hours"]),
            max_zoom_cap=float(cfg["max_zoom_cap"]),
            privacy_mode=bool(cfg["privacy_mode"]),
            privacy_radius_m=float(cfg.get("privacy_radius_m", 500.0)),
            show_context_pins=bool(cfg["show_context_pins"]),
            show_photos=bool(cfg["show_photos"]),
            add_ambient_audio=bool(cfg["add_ambient_audio"]),
            progress_cb=_cb,
            render_key=render_key,
            chunk_sec=float(cfg.get("chunk_sec", 3.0)),
            resume_config=cfg,
            force_restart=force_restart,
        )
        elapsed = time.time() - t0
        size_mb = final_path.stat().st_size / (1024 * 1024)
        mode_note = " (resumed from saved checkpoint)" if was_resumed else ""
        try:
            pbar.progress(1.0, text=f"Done in {elapsed:.1f}s{mode_note} — {size_mb:.1f} MB")
        except Exception:
            pass
        st.success(f"Saved MP4 to: `{final_path.resolve()}` ({size_mb:.1f} MB){mode_note}")
        if warn_msg:
            st.warning(warn_msg)
        if size_mb < 220:
            st.video(str(final_path))
            with open(final_path, "rb") as fh:
                st.download_button("Download MP4", data=fh, file_name=final_path.name, mime="video/mp4")
        else:
            st.info("Video exceeds 220 MB, so preview/download is skipped in browser memory. Open it directly from the saved disk path above.")
    except Exception as exc:
        st.error(f"Render interrupted or failed (progress saved in ./checkpoints/renders/{render_key}): {exc}")


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="My Life in Motion — Video Studio", layout="wide")
    st.title("MY LIFE IN MOTION — Google Maps Timeline Video Studio")
    st.caption(
        "Local Python renderer: upload your .json / .zip exports (or read from disk) and render 10s–10m+ H.264 MP4 videos "
        "with automatic crash-safe parsing and chunked render resume."
    )

    tab_studio, tab_google = st.tabs(["1. Upload Files & Render Video", "2. Connect Google Account (Supplementary Maps Data)"])

    # ---- TAB 1: UPLOAD & RENDER ----
    with tab_studio:
        # Show any unfinished saved render checkpoints right away on launch
        incomplete_all = [cp for cp in list_render_checkpoints() if cp.get("status") != "complete"]
        if incomplete_all:
            with st.expander(f"Saved Unfinished Render Checkpoints ({len(incomplete_all)}) — Resume anytime", expanded=True):
                for cp in incomplete_all:
                    rk = cp["render_key"]
                    n_done = len(cp.get("completed_chunks") or [])
                    n_tot = max(1, int(cp.get("total_chunks") or 1))
                    f_done = int(cp.get("next_frame_idx") or 0)
                    f_tot = max(1, int(cp.get("total_frames") or 1))
                    pct = (f_done / f_tot) * 100.0
                    cp_cfg = cp.get("config") or {}
                    src_lbl = ", ".join(cp.get("source_names") or []) or "uploaded files"
                    st.markdown(
                        f"**{cp_cfg.get('title', 'My Life in Motion')}** · `{cp_cfg.get('d_start', '?')} → {cp_cfg.get('d_end', '?')}` · "
                        f"`{cp_cfg.get('width', '?')}×{cp_cfg.get('height', '?')}` @ `{cp_cfg.get('fps', '?')} fps` · "
                        f"`{cp_cfg.get('duration_sec', '?')}s`  \n"
                        f"Progress: **{pct:.1f}%** (frame `{f_done}/{f_tot}`, chunk `{n_done}/{n_tot}`, last date: `{cp.get('last_date') or 'intro'}`)  \n"
                        f"Files: `{src_lbl}`"
                    )
                    b_col1, b_col2 = st.columns([1, 1])
                    cached_ds = load_cached_bundle_by_parse_key(cp.get("parse_key", ""))
                    if cached_ds and cached_ds.points:
                        if b_col1.button("Resume Directly from Cache", key=f"top_res_{rk}", type="primary"):
                            st.session_state["dataset"] = cached_ds
                            st.session_state["auto_resume_key"] = rk
                            st.rerun()
                    else:
                        b_col1.caption("Re-upload the matching files below and click Parse to resume.")
                    if b_col2.button("Discard Checkpoint", key=f"top_del_{rk}"):
                        delete_render_checkpoint(rk)
                        st.rerun()
                    st.divider()

        col_l, col_r = st.columns([1.05, 1.0])

        with col_l:
            st.subheader("Source Files")
            uploads = st.file_uploader(
                "Upload Timeline.json, location-history.json, Records.json, Takeout .zip, or KML/KMZ",
                type=["json", "zip", "kml", "kmz"],
                accept_multiple_files=True,
            )
            local_paths = st.text_area(
                "Or paste local file path(s) (one per line — best for huge 500 MB+ files)",
                height=78,
                placeholder=r"C:\Users\You\Downloads\Timeline.json" + "\n" + r"C:\Users\You\Downloads\takeout.zip",
            )
            c_opt1, c_opt2, c_opt3 = st.columns(3)
            with c_opt1:
                include_raw = st.checkbox("Include raw GPS signals", value=True)
            with c_opt2:
                load_photos = st.checkbox("Load Takeout Maps photos", value=True)
            with c_opt3:
                max_acc = st.number_input("Max GPS accuracy (m)", min_value=20, max_value=5000, value=250, step=50)

            gap_hours = st.slider("Data gap threshold (hours before dashed connector)", 1.0, 72.0, 6.0, 0.5)
            force_reparse = st.checkbox("Force re-parse (ignore saved parse checkpoints)", value=False)

            if st.button("Parse & Analyze Files", type="primary", use_container_width=True):
                if not uploads and not local_paths.strip():
                    st.error("Upload at least one .json/.zip file or enter a local path.")
                else:
                    ppbar = st.progress(0.0, text="Preparing parser...")

                    def _pcb(frac: float, msg: str) -> None:
                        try:
                            ppbar.progress(min(1.0, max(0.0, frac)), text=msg)
                        except Exception:
                            pass

                    ds, from_cache = load_all_sources(
                        uploads,
                        local_paths,
                        include_raw,
                        float(max_acc),
                        float(gap_hours),
                        load_photos,
                        force_reparse=force_reparse,
                        progress_cb=_pcb,
                    )
                    st.session_state["dataset"] = ds
                    if from_cache:
                        st.info("Loaded parsed dataset directly from saved checkpoint cache.")

        with col_r:
            st.subheader("Video Settings")
            video_title = st.text_input("Documentary title", value="My Life in Motion")
            dur_col, fps_col, res_col = st.columns(3)
            with dur_col:
                duration_sec = st.number_input("Duration (seconds)", min_value=10, max_value=1800, value=60, step=10,
                                               help="10 seconds for a quick reel, 600 for a 10-minute film.")
            with fps_col:
                fps = st.selectbox("FPS", [24, 30, 60], index=1)
            with res_col:
                res_label = st.selectbox(
                    "Resolution",
                    ["1280×720 (HD)", "1920×1080 (Full HD)", "3840×2160 (4K)", "1080×1920 (Vertical Reel)"],
                    index=1,
                )
            res_map = {
                "1280×720 (HD)": (1280, 720),
                "1920×1080 (Full HD)": (1920, 1080),
                "3840×2160 (4K)": (3840, 2160),
                "1080×1920 (Vertical Reel)": (1080, 1920),
            }
            out_w, out_h = res_map[res_label]

            tile_style = st.selectbox(
                "Map basemap",
                ["OSM Cinematic Dark", "OSM Standard Light", "CARTO Dark Matter (Key Required)", "CARTO Voyager (Key Required)", "Custom XYZ"],
                index=0,
            )
            carto_key = ""
            custom_url = ""
            if tile_style.startswith("CARTO"):
                carto_key = st.text_input("CARTO Basemaps API Key (free tier key required since Sept 25, 2026)", type="password")
            elif tile_style == "Custom XYZ":
                custom_url = st.text_input("XYZ Tile URL template", placeholder="https://your-tile-host/{z}/{x}/{y}.png")

            s1, s2, s3 = st.columns(3)
            with s1:
                compressed_pacing = st.checkbox("Compress long empty gaps", value=True)
            with s2:
                add_audio = st.checkbox("Ambient soundtrack", value=True)
            with s3:
                offline_only = st.checkbox("Offline cached tiles only", value=False)

            p1, p2, p3 = st.columns(3)
            with p1:
                privacy_mode = st.checkbox("Mask HOME zoom/label", value=True)
            with p2:
                show_ctx = st.checkbox("Show saved/review pins", value=True)
            with p3:
                show_ph = st.checkbox("Show Maps photo cards", value=True)

            z_col, c_col = st.columns([2, 1])
            with z_col:
                max_zoom_cap = st.slider("Max camera zoom level (lower = fewer tile downloads)", 6.0, 16.0, 14.0, 0.5)
            with c_col:
                chunk_sec = st.number_input("Checkpoint chunk (s)", min_value=1, max_value=30, value=3, step=1,
                                            help="Saves finished MP4 chunk & camera state every N seconds for resume.")

        ds: Optional[DatasetBundle] = st.session_state.get("dataset")

        # Handle direct resume triggered from top checkpoint panel
        auto_resume_key = st.session_state.pop("auto_resume_key", None)
        if auto_resume_key and ds and ds.points:
            st_obj = read_json_safe(RENDER_CHECKPOINT_DIR / auto_resume_key / "state.json")
            if isinstance(st_obj, dict) and st_obj.get("config"):
                st.divider()
                st.info(f"Resuming saved render checkpoint `{auto_resume_key}` from frame {int(st_obj.get('next_frame_idx', 0)) + 1}/{st_obj.get('total_frames')}...")
                out_p = Path(st_obj.get("output_path") or (RENDER_DIR / f"life_in_motion_resumed_{auto_resume_key}.mp4"))
                _run_render_with_ui(ds, st_obj["config"], auto_resume_key, carto_key, offline_only, out_p, force_restart=False)

        if ds:
            st.divider()
            for w in ds.warnings:
                st.warning(w)

            m = ds.stats
            mc = st.columns(6)
            mc[0].metric("Date Range", f"{m['earliest'][:4]}–{m['latest'][:4]}" if m["total_points"] else "Empty")
            mc[1].metric("Path Points", f"{m['total_points']:,}")
            mc[2].metric("Visits", f"{m['total_visits']:,}")
            mc[3].metric("Unique Places", f"{m['unique_places']:,}")
            mc[4].metric("Activities", f"{m['total_activities']:,}")
            mc[5].metric("Active Days", f"{m['active_days']:,}")

            st.caption(
                f"Earliest: **{m['earliest']}** · Latest: **{m['latest']}** · "
                f"Google activity dist: **{m['google_dist_km']:,} km** (+{m['haversine_fallback_km']:,} km Haversine fallback) · "
                f"Duplicates removed: **{m['duplicates_removed']:,}** · Low-accuracy filtered: **{m['filtered_low_accuracy']:,}** · "
                f"Max gap: **{m['max_gap_hours']:,} h** · Formats: **{', '.join(m['formats_found']) or 'none'}** · "
                f"Context pins (Saved/Reviews/KML): **{m['context_pins']:,}** · Geo-tagged photos: **{m['photo_pins']:,}**"
            )

            if m["year_counts"]:
                with st.expander("Yearly & Activity Mode Breakdown"):
                    ycol, acol = st.columns(2)
                    with ycol:
                        st.write("**Recorded path points by year**")
                        st.bar_chart(m["year_counts"])
                    with acol:
                        st.write("**Recorded activity segments by mode**")
                        st.json(m["mode_counts"])

            if ds.points:
                # Offer immediate resume banner for any unfinished render matching these uploaded files
                matching_incomplete = find_incomplete_checkpoints_for_dataset(ds.dataset_sig)
                if matching_incomplete:
                    cp = matching_incomplete[0]
                    rk = cp["render_key"]
                    cp_cfg = cp.get("config") or {}
                    f_done = int(cp.get("next_frame_idx") or 0)
                    f_tot = max(1, int(cp.get("total_frames") or 1))
                    n_done = len(cp.get("completed_chunks") or [])
                    n_tot = max(1, int(cp.get("total_chunks") or 1))
                    st.info(
                        f"**Unfinished render found for these exact files!** "
                        f"Saved at **{(f_done / f_tot) * 100:.1f}%** (frame `{f_done}/{f_tot}`, chunk `{n_done}/{n_tot}`, "
                        f"last date `{cp.get('last_date') or 'intro'}`). "
                        f"Settings: `{cp_cfg.get('d_start', '?')} → {cp_cfg.get('d_end', '?')}`, "
                        f"`{cp_cfg.get('width', '?')}×{cp_cfg.get('height', '?')}`, `{cp_cfg.get('fps', '?')} fps`, `{cp_cfg.get('duration_sec', '?')}s`."
                    )
                    rc1, rc2 = st.columns([2, 1])
                    if rc1.button("Resume Saved Render Where It Stopped", key=f"ds_res_{rk}", type="primary", use_container_width=True):
                        out_p = Path(cp.get("output_path") or (RENDER_DIR / f"life_in_motion_resumed_{rk}.mp4"))
                        _run_render_with_ui(ds, cp_cfg, rk, carto_key, offline_only, out_p, force_restart=False)
                    if rc2.button("Discard Saved Progress", key=f"ds_del_{rk}", use_container_width=True):
                        delete_render_checkpoint(rk)
                        st.rerun()

                min_d = dt.date.fromisoformat(ds.points[0].local_str[:10])
                max_d = dt.date.fromisoformat(ds.points[-1].local_str[:10])
                date_range = st.date_input("Filter video date range (full timeline or single chapter)", value=(min_d, max_d), min_value=min_d, max_value=max_d)
                if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
                    d_start, d_end = date_range[0], date_range[1]
                else:
                    d_start, d_end = min_d, max_d

                if tile_style.startswith("OSM"):
                    st.info(
                        "OSM community tile servers discourage heavy bulk prefetching and may rate-limit big 4K renders. "
                        "This script caches tiles in ./tile_cache (>=7 days) using max 2 threads. For frequent 4K renders, add a free CARTO key or Custom XYZ URL."
                    )

                force_restart_render = st.checkbox("Start fresh render from frame 0 (ignore saved checkpoint for current settings)", value=False)

                render_key_now = compute_render_key(
                    dataset_sig=ds.dataset_sig,
                    d_start=d_start,
                    d_end=d_end,
                    title=video_title,
                    width=out_w,
                    height=out_h,
                    fps=int(fps),
                    duration_sec=float(duration_sec),
                    tile_style=tile_style,
                    custom_tile_url=custom_url,
                    compressed_pacing=compressed_pacing,
                    gap_threshold_hours=float(gap_hours),
                    max_zoom_cap=float(max_zoom_cap),
                    privacy_mode=privacy_mode,
                    privacy_radius_m=500.0,
                    show_context_pins=show_ctx,
                    show_photos=show_ph,
                    add_ambient_audio=add_audio,
                    chunk_sec=float(chunk_sec),
                )

                btn_label = "Render MP4 Video"
                existing_cp = read_json_safe(RENDER_CHECKPOINT_DIR / render_key_now / "state.json")
                if not force_restart_render and isinstance(existing_cp, dict) and existing_cp.get("status") != "complete":
                    btn_label = f"Resume MP4 Render ({int(existing_cp.get('next_frame_idx', 0))}/{existing_cp.get('total_frames', 1)} frames saved)"

                if st.button(btn_label, type="primary", use_container_width=True):
                    cfg_now: Dict[str, Any] = {
                        "d_start": d_start.isoformat(),
                        "d_end": d_end.isoformat(),
                        "title": video_title,
                        "width": out_w,
                        "height": out_h,
                        "fps": int(fps),
                        "duration_sec": float(duration_sec),
                        "tile_style": tile_style,
                        "custom_tile_url": custom_url,
                        "compressed_pacing": compressed_pacing,
                        "gap_threshold_hours": float(gap_hours),
                        "max_zoom_cap": float(max_zoom_cap),
                        "privacy_mode": privacy_mode,
                        "privacy_radius_m": 500.0,
                        "show_context_pins": show_ctx,
                        "show_photos": show_ph,
                        "add_ambient_audio": add_audio,
                        "chunk_sec": float(chunk_sec),
                    }
                    if not force_restart_render and isinstance(existing_cp, dict) and existing_cp.get("output_path"):
                        out_file = Path(existing_cp["output_path"])
                    else:
                        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                        out_file = RENDER_DIR / f"life_in_motion_{d_start.year}_{d_end.year}_{int(duration_sec)}s_{stamp}.mp4"

                    _run_render_with_ui(
                        ds,
                        cfg_now,
                        render_key_now,
                        carto_key,
                        offline_only,
                        out_file,
                        force_restart=force_restart_render,
                    )

    # ---- TAB 2: GOOGLE ACCOUNT OAUTH (DATA PORTABILITY API) ----
    with tab_google:
        st.warning(
            "**Important:** Because Google moved Maps Timeline to on-device storage, Google's **Data Portability API does NOT include Timeline / Location History** "
            "(there is no OAuth scope for it). Connecting your Google account here can fetch **supplementary** Maps data only "
            "(Starred places, Aliased places, Reviews, Commute routes, Maps photos/videos, and My Maps). "
            "Export your core `Timeline.json` directly from your phone for the full GPS movement history."
        )
        st.markdown(
            "1. Create a **Google Cloud project**, enable the **Data Portability API**, configure the OAuth consent screen (External + add yourself as a Test User for personal use), "
            "and create an **OAuth 2.0 Client ID → Desktop app**.\n"
            "2. Download the JSON file as `credentials.json` and upload it below.\n"
            "3. Initiate archive jobs (one per resource group, per Google's guidance). Archives can take minutes, hours, or days to finish; "
            "once `COMPLETE`, download them here and load them in Tab 1 alongside `Timeline.json`."
        )

        cred_file = st.file_uploader("Upload Google OAuth Desktop credentials.json", type=["json"], key="gcp_cred")
        selected_res = st.multiselect(
            "Select Maps resource groups to request via Data Portability API",
            options=list(DATA_PORTABILITY_MAPS_RESOURCES.keys()),
            default=["maps.starred_places", "maps.reviews", "maps.aliased_places"],
        )

        if st.button("Sign In with Google & Initiate Archive Jobs"):
            if not cred_file:
                st.error("Upload credentials.json first.")
            elif not selected_res:
                st.error("Select at least one resource group.")
            else:
                scopes = [DATA_PORTABILITY_MAPS_RESOURCES[r] for r in selected_res]
                try:
                    with st.spinner("Opening browser for Google OAuth sign-in..."):
                        creds = google_oauth_authorize(cred_file.getvalue(), scopes)
                    jobs = _load_saved_jobs()
                    for res_name in selected_res:
                        out = portability_initiate(creds.token, res_name)
                        jid = out.get("archiveJobId") or out.get("name") or ""
                        jobs.append({"resource": res_name, "job_id": jid, "created": dt.datetime.now().isoformat(), "state": "IN_PROGRESS", "downloaded": []})
                    _save_jobs(jobs)
                    st.success(f"Initiated {len(selected_res)} Data Portability job(s). Poll status below.")
                except Exception as exc:
                    st.error(f"Google OAuth / API error: {exc}")

        jobs = _load_saved_jobs()
        if jobs:
            st.subheader("Saved Archive Jobs")
            st.json(jobs)
            if st.button("Check Status & Download Completed Archives"):
                if not TOKEN_FILE.exists():
                    st.error("No saved Google token found. Sign in first.")
                else:
                    try:
                        from google.auth.transport.requests import Request
                        from google.oauth2.credentials import Credentials

                        all_scopes = [DATA_PORTABILITY_MAPS_RESOURCES[j["resource"]] for j in jobs if j["resource"] in DATA_PORTABILITY_MAPS_RESOURCES]
                        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), list(set(all_scopes)))
                        if creds.expired and creds.refresh_token:
                            creds.refresh(Request())
                            TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

                        PORTABILITY_DIR.mkdir(parents=True, exist_ok=True)
                        downloaded_paths: List[str] = []
                        for job in jobs:
                            if not job.get("job_id"):
                                continue
                            state_resp = portability_poll(creds.token, job["job_id"])
                            job["state"] = state_resp.get("state", "UNKNOWN")
                            if job["state"] == "COMPLETE":
                                for idx, signed_url in enumerate(state_resp.get("urls") or []):
                                    dest = PORTABILITY_DIR / f"{job['resource'].replace('.', '_')}_{idx}.zip"
                                    r = requests.get(signed_url, timeout=120)
                                    r.raise_for_status()
                                    dest.write_bytes(r.content)
                                    downloaded_paths.append(str(dest.resolve()))
                                job["downloaded"] = downloaded_paths
                        _save_jobs(jobs)
                        if downloaded_paths:
                            st.success("Downloaded files (paste into Tab 1 local path box):\n" + "\n".join(downloaded_paths))
                        else:
                            st.info("No completed archives ready yet. Check again in a few minutes/hours.")
                    except Exception as exc:
                        st.error(f"Poll/download error: {exc}")

            if st.button("Reset Google Authorization Token"):
                if TOKEN_FILE.exists():
                    try:
                        from google.oauth2.credentials import Credentials

                        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE))
                        portability_reset(creds.token)
                        st.success("Authorization reset and local token removed.")
                    except Exception as exc:
                        st.error(f"Reset failed: {exc}")


if __name__ == "__main__":
    main()