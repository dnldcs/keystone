"""Seed reference face photos into UniFi Protect as native AI Port face detections.

Protect only builds a face template from faces that arrive as detections from an AI device
(an uploaded photo gives a name and a cover picture, but nothing it can match against). This
module turns a handful of vetted reference crops of one person into a single face-only
``EventSmartDetect`` event (``enter`` then ``leave``) on a paired AI Port camera: one face track
per crop, each carrying the crop as its snapshot and Keystone's ArcFace ``faceEmbed``, the same
wire format live AI Port face tracks use. The detections then show up unassigned under
Find Anything -> Faces, ready to be named in Protect.

Only ``face`` objects are published: no person/vehicle/animal descriptors and no audio events,
so person alarms do not fire.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from PIL import Image

from .face import DetectedFace, FaceDetection, load_image
from .native_face import build_face_track_attributes, face_mask

# Seeded face tracks get their own tracker range, clear of live AI Port tracks (counting up from
# 1000), AI Key face tracks (910_000+) and LPR plate tracks (920_000+).
SEED_TRACKER_ID_BASE = 950_000
SEED_TRACKER_ID_LIMIT = 960_000
SEED_IDS_PER_EVENT = 10  # tracker block reserved per seeded person (max 8 faces used)
MAX_SEED_FACES = 8

# Face tiles sit in the lower centre of the composed frame (the top strip is often outside
# the camera's detection zone): up to 4 columns x 2 rows.
_TILE_COLS = 4
_TILE_FRAC = 0.22  # tile side as a share of the frame height
_GAP_FRAC = 0.015
_BOTTOM_MARGIN_FRAC = 0.04


@dataclass
class SeedFace:
    """One reference crop: its accepted face (bbox in crop pixels) and where it sits in the frame."""

    name: str
    face: DetectedFace  # image = the reference crop JPEG, detection.bbox in crop pixels
    tile: tuple[int, int, int, int] = (0, 0, 0, 0)  # (left, top, side, side) in frame pixels
    box_1000: tuple[int, int, int, int] = (0, 0, 1, 1)  # face box in the frame, Protect 0..1000 xywh


def seed_tracker_ids(seed_index: int, count: int) -> list[int]:
    """Tracker IDs for the ``seed_index``-th seeded person (a block of ``SEED_IDS_PER_EVENT``)."""
    if not 0 < count <= MAX_SEED_FACES:
        raise ValueError(f"count must be 1..{MAX_SEED_FACES}")
    if seed_index < 0:
        raise ValueError("seed_index must be >= 0")
    start = SEED_TRACKER_ID_BASE + seed_index * SEED_IDS_PER_EVENT + 1
    ids = list(range(start, start + count))
    if ids[-1] >= SEED_TRACKER_ID_LIMIT:
        raise ValueError("seed tracker ID range exhausted")
    return ids


def select_single_face(detections: Sequence[FaceDetection]) -> tuple[FaceDetection | None, str]:
    """The one quality-gated, embedded face in a reference crop, or ``(None, reason)``."""
    good = [d for d in detections if d.quality_ok and d.embedding is not None]
    if not good:
        reasons = sorted({d.reject_reason for d in detections if d.reject_reason})
        return None, "no quality face" + (f" ({', '.join(reasons)})" if reasons else "")
    if len(good) > 1:
        return None, f"{len(good)} quality faces (need exactly one)"
    return good[0], ""


def layout_tiles(
    count: int,
    frame_w: int,
    frame_h: int,
    *,
    region: tuple[float, float, float, float] | None = None,
    scale: float = 1.0,
) -> list[tuple[int, int, int, int]]:
    """Square ``(left, top, side, side)`` tiles, centred horizontally in the lower part of the frame.

    ``region`` (``x1, y1, x2, y2`` frame pixels, e.g. a detection zone's bounds) confines the grid;
    ``scale`` shrinks the tiles. Raises ``ValueError`` when the grid does not fit.
    """
    if count <= 0:
        return []
    rx1, ry1, rx2, ry2 = region if region is not None else (0.0, 0.0, float(frame_w), float(frame_h))
    side = max(16, round(frame_h * _TILE_FRAC * scale))
    gap = max(2, round(frame_h * _GAP_FRAC * scale))
    cols = min(_TILE_COLS, count)
    rows = -(-count // cols)
    bottom = round(ry2 - (ry2 - ry1) * _BOTTOM_MARGIN_FRAC)
    top0 = bottom - rows * side - (rows - 1) * gap
    if top0 < ry1 or cols * side + (cols - 1) * gap > rx2 - rx1:
        raise ValueError("face tiles do not fit in the region")
    tiles = []
    for i in range(count):
        r, c = divmod(i, cols)
        in_row = min(cols, count - r * cols)
        row_w = in_row * side + (in_row - 1) * gap
        left0 = round((rx1 + rx2 - row_w) / 2)
        tiles.append((left0 + c * (side + gap), top0 + r * (side + gap), side, side))
    return tiles


def _box_1000(x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    x = max(0, min(999, round(x1 / frame_w * 1000)))
    y = max(0, min(999, round(y1 / frame_h * 1000)))
    w = max(1, min(1000 - x, round((x2 - x1) / frame_w * 1000)))
    h = max(1, min(1000 - y, round((y2 - y1) / frame_h * 1000)))
    return (x, y, w, h)


def place_faces(
    faces: Sequence[SeedFace],
    frame_w: int,
    frame_h: int,
    *,
    region: tuple[float, float, float, float] | None = None,
    scale: float = 1.0,
) -> None:
    """Assign each face a tile and its face box (crop bbox mapped into the tile) in frame coords."""
    tiles = layout_tiles(len(faces), frame_w, frame_h, region=region, scale=scale)
    for sf, tile in zip(faces, tiles, strict=True):
        left, top, side, _ = tile
        cw, ch = sf.face.detection.image_size
        scale = side / max(1, max(cw, ch))
        x1, y1, x2, y2 = sf.face.detection.bbox
        sf.tile = tile
        sf.box_1000 = _box_1000(
            left + x1 * scale, top + y1 * scale, left + x2 * scale, top + y2 * scale, frame_w, frame_h
        )


def face_centres(faces: Sequence[SeedFace]) -> list[tuple[float, float]]:
    """Face box centres in Protect 0..1000 coordinates."""
    return [(x + w / 2.0, y + h / 2.0) for x, y, w, h in (sf.box_1000 for sf in faces)]


def compose_frame(faces: Sequence[SeedFace], frame_w: int, frame_h: int, *, quality: int = 85) -> bytes:
    """Full-FoV JPEG: neutral background with each reference crop pasted into its tile."""
    canvas = Image.new("RGB", (frame_w, frame_h), (64, 64, 64))
    for sf in faces:
        left, top, side, _ = sf.tile
        crop = load_image(sf.face.image).convert("RGB")
        cw, ch = crop.size
        scale = side / max(1, max(cw, ch))
        crop = crop.resize((max(1, round(cw * scale)), max(1, round(ch * scale))), Image.Resampling.LANCZOS)
        canvas.paste(crop, (left, top))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def face_snapshot_name(device_id: str, tracker_id: int, start_ms: int) -> str:
    return f"smartdetectsnap_face_{device_id}_{tracker_id}_{start_ms}.jpg"


def _conf(face: DetectedFace) -> int:
    return max(1, min(99, round(face.score * 100)))


def _descriptor(tracker_id: int, sf: SeedFace, *, wall_ms: int, first_ms: int, zones: Sequence[int]) -> dict[str, Any]:
    """AI Port ``objectType: "face"`` descriptor (same shape as live face descriptors)."""
    return {
        "attributes": {"color": None, "faceMask": face_mask(sf.face.score), "vehicleType": None},
        "confidenceLevel": _conf(sf.face),
        "coord": [int(v) for v in sf.box_1000],
        "coord3d": [-1, -1],
        "depth": None,
        "duration": max(500, wall_ms - first_ms),
        "firstShownTimeMs": first_ms,
        "idleSinceTimeMs": 0,
        "intelligenceZones": [],
        "licensePlate": None,
        "lines": [],
        "loiterZones": [],
        "matchedId": None,
        "name": "",
        "objectType": "face",
        "speed": None,
        "stationary": False,
        "timestamp": wall_ms,
        "trackerID": int(tracker_id),
        "zones": [int(z) for z in zones],
    }


def build_seed_payloads(
    device_id: str,
    faces: Sequence[SeedFace],
    tracker_ids: Sequence[int],
    *,
    enter_clocks: tuple[int, int],
    leave_clocks: tuple[int, int],
    zones: Sequence[int] = (1,),
    frame_size: tuple[int, int] = (1920, 1080),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes]]:
    """Face-only ``EventSmartDetect`` enter + leave payloads and the snapshot files they name.

    ``faces`` must already be placed (:func:`place_faces`). ``*_clocks`` are ``(wall_ms,
    stream_ms)``. Each face track carries its square crop snapshot and a ``trackerIDAttrMap``
    entry with the 512-dim ``faceEmbed`` in both edges, as live AI Port face tracks do.
    """
    if len(faces) != len(tracker_ids) or not faces:
        raise ValueError("need one tracker ID per face (and at least one face)")
    if len(set(tracker_ids)) != len(tracker_ids):
        raise ValueError("tracker IDs must be distinct")
    enter_wall, enter_stream = enter_clocks
    leave_wall, leave_stream = leave_clocks
    frame_w, frame_h = frame_size
    files: dict[str, bytes] = {}
    snaps: list[dict[str, Any]] = []
    attr_map: dict[str, dict[str, Any]] = {}
    for tid, sf in zip(tracker_ids, faces, strict=True):
        crop = sf.face.crop_jpeg()
        with Image.open(BytesIO(crop)) as im:
            cw, ch = im.size
        fname = face_snapshot_name(device_id, tid, enter_wall)
        files[fname] = crop
        snaps.append(
            {
                "trackerID": int(tid),
                "clockBestWall": enter_wall,
                "clockBestMonotonic": enter_stream,
                "smartDetectSnapshot": fname,
                "smartDetectSnapshotType": "face",
                "smartDetectSnapshotWidth": cw,
                "smartDetectSnapshotHeight": ch,
                "smartDetectHeatmap": "",
                "boundingBox": [int(v) for v in sf.box_1000],
            }
        )
        attr_map[str(tid)] = build_face_track_attributes(tid, sf.face, zones=zones)

    best_conf = max(_conf(sf.face) for sf in faces)

    def _zones_status(edge: str) -> dict[str, Any]:
        return {str(int(z)): {"level": best_conf, "status": edge} for z in zones}

    def _payload(edge: str, wall_ms: int, stream_ms: int) -> dict[str, Any]:
        return {
            "deviceID": device_id,
            "clockWall": wall_ms,
            "clockStream": stream_ms,
            "clockStreamRate": 1000,
            "edgeType": edge,
            "descriptors": [
                _descriptor(tid, sf, wall_ms=wall_ms, first_ms=enter_wall, zones=zones)
                for tid, sf in zip(tracker_ids, faces, strict=True)
            ],
            "zonesStatus": _zones_status(edge),
            "linesStatus": {},
            "loiterZonesStatus": {},
            "intelligenceZonesStatus": None,
            "tamperStatus": None,
            "smartDetectSnapshots": [dict(s) for s in snaps],
            "smartDetectSnapshotFullFoV": "",
            "trackerIDAttrMap": {k: dict(v) for k, v in attr_map.items()},
        }

    enter = _payload("enter", enter_wall, enter_stream)
    leave = _payload("leave", leave_wall, leave_stream)
    full_name = f"smartdetectsnap_zone_fullfov_{tracker_ids[0]}_{enter_wall}.jpg"
    files[full_name] = compose_frame(faces, frame_w, frame_h)
    leave["smartDetectSnapshotFullFoV"] = full_name
    leave["smartDetectSnapshotFullFoVWidth"] = frame_w
    leave["smartDetectSnapshotFullFoVHeight"] = frame_h
    return enter, leave, files


def redact_payload(payload: dict[str, Any], *, keep: int = 4) -> dict[str, Any]:
    """Copy of a payload with each ``faceEmbed`` truncated (for dry-run output and logs)."""
    out = dict(payload)
    attr_map = payload.get("trackerIDAttrMap") or {}
    out["trackerIDAttrMap"] = {
        k: {
            **v,
            "faceEmbed": [*v["faceEmbed"][:keep], f"... ({len(v['faceEmbed'])} floats)"]
            if isinstance(v.get("faceEmbed"), list)
            else v.get("faceEmbed"),
        }
        for k, v in attr_map.items()
    }
    return out
