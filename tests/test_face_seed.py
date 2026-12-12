"""Seeding reference face crops into Protect as face-only AI Port detections."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import SmartZone
from keystone.config import Config
from keystone.face import ARCFACE_TEMPLATE, DetectedFace, FaceDetection
from keystone.face_seed import (
    SEED_TRACKER_ID_BASE,
    SEED_TRACKER_ID_LIMIT,
    SeedFace,
    build_seed_payloads,
    layout_tiles,
    place_faces,
    redact_payload,
    seed_tracker_ids,
    select_single_face,
)
from keystone.native_face import FACE_TRACKER_ID_LIMIT
from keystone.web_ui import create_status_app

CROP = 320


def _crop_jpeg(colour: tuple[int, int, int] = (150, 120, 100)) -> bytes:
    img = Image.new("RGB", (CROP, CROP), colour)
    for x in range(0, CROP, 12):
        img.paste((x % 255, 60, 180), (x, 0, x + 3, CROP))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=512)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _det(seed: int = 1, *, ok: bool = True, embed: bool = True, reason: str = "") -> FaceDetection:
    x1, y1, x2, y2 = 100.0, 80.0, 220.0, 220.0
    kps = ARCFACE_TEMPLATE / 112.0 * (x2 - x1) + np.array([x1, y1])
    return FaceDetection(
        bbox=(x1, y1, x2, y2),
        score=0.88,
        landmarks=kps,
        image_size=(CROP, CROP),
        embedding=_unit(seed) if embed else None,
        sharpness=150.0,
        yaw=0.0,
        quality_ok=ok,
        reject_reason=reason,
    )


def _seed_faces(n: int) -> list[SeedFace]:
    return [SeedFace(name=f"{i:02d}.jpg", face=DetectedFace(_det(i), _crop_jpeg())) for i in range(n)]


def test_seed_tracker_ids_stay_in_their_own_range():
    assert seed_tracker_ids(0, 8) == list(range(SEED_TRACKER_ID_BASE + 1, SEED_TRACKER_ID_BASE + 9))
    assert seed_tracker_ids(3, 2) == [SEED_TRACKER_ID_BASE + 31, SEED_TRACKER_ID_BASE + 32]
    assert SEED_TRACKER_ID_BASE >= FACE_TRACKER_ID_LIMIT + 10_000  # clear of AI Key faces and LPR
    with pytest.raises(ValueError):
        seed_tracker_ids(0, 9)
    with pytest.raises(ValueError):
        seed_tracker_ids((SEED_TRACKER_ID_LIMIT - SEED_TRACKER_ID_BASE) // 10, 1)


def test_select_single_face_requires_exactly_one_quality_face():
    face, reason = select_single_face([_det(1)])
    assert face is not None and reason == ""
    assert select_single_face([])[0] is None
    face, reason = select_single_face([_det(1, ok=False, reason="blurry")])
    assert face is None and "blurry" in reason
    face, reason = select_single_face([_det(1), _det(2)])
    assert face is None and "2 quality faces" in reason
    face, _ = select_single_face([_det(1), _det(2, ok=False, reason="small")])
    assert face is not None
    assert select_single_face([_det(1, embed=False)])[0] is None


@pytest.mark.parametrize("count", [1, 3, 4, 5, 8])
def test_layout_tiles_lower_centre_inside_frame(count):
    tiles = layout_tiles(count, 1920, 1080)
    assert len(tiles) == count
    for left, top, side, side2 in tiles:
        assert side == side2
        assert 0 <= left and left + side <= 1920
        assert top >= 1080 * 0.4 and top + side <= 1080  # lower part of the frame
    # Rows are centred horizontally.
    first_row = [t for t in tiles if t[1] == tiles[0][1]]
    left_edge = first_row[0][0]
    right_edge = first_row[-1][0] + first_row[-1][2]
    assert abs((1920 - right_edge) - left_edge) <= 1
    # No overlaps.
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            assert a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]


def test_build_seed_payloads_face_only_enter_and_leave():
    faces = _seed_faces(3)
    place_faces(faces, 1920, 1080)
    tids = seed_tracker_ids(0, 3)
    enter, leave, files = build_seed_payloads(
        "CAM1", faces, tids, enter_clocks=(10_000, 500), leave_clocks=(12_000, 2_500), zones=[2],
    )
    assert enter["edgeType"] == "enter" and leave["edgeType"] == "leave"
    assert (enter["clockWall"], enter["clockStream"]) == (10_000, 500)
    assert (leave["clockWall"], leave["clockStream"]) == (12_000, 2_500)
    for payload in (enter, leave):
        assert payload["deviceID"] == "CAM1"
        descs = payload["descriptors"]
        assert [d["objectType"] for d in descs] == ["face"] * 3  # never person/vehicle/animal
        assert [d["trackerID"] for d in descs] == tids
        for d, sf in zip(descs, faces, strict=True):
            assert d["coord"] == list(sf.box_1000)
            assert d["zones"] == [2]
            assert d["firstShownTimeMs"] == 10_000
            assert d["coord"][1] >= 400  # lower part of the frame
        assert payload["zonesStatus"] == {"2": {"level": 88, "status": payload["edgeType"]}}
        attrs = payload["trackerIDAttrMap"]
        assert set(attrs) == {str(t) for t in tids}
        for tid, sf in zip(tids, faces, strict=True):
            entry = attrs[str(tid)]
            assert entry["objectType"] == "face" and entry["trackerId"] == tid
            assert "linkedPersonTrackerID" not in entry
            assert len(entry["faceEmbed"]) == 512
            np.testing.assert_allclose(entry["faceEmbed"], sf.face.embedding, atol=1e-5)
        snaps = payload["smartDetectSnapshots"]
        assert [s["trackerID"] for s in snaps] == tids
        for s, sf in zip(snaps, faces, strict=True):
            assert s["smartDetectSnapshotType"] == "face"
            assert s["smartDetectSnapshot"] == f"smartdetectsnap_face_CAM1_{s['trackerID']}_10000.jpg"
            assert files[s["smartDetectSnapshot"]] == sf.face.crop_jpeg()
            assert s["boundingBox"] == list(sf.box_1000)
    assert enter["smartDetectSnapshotFullFoV"] == ""
    full = leave["smartDetectSnapshotFullFoV"]
    assert full in files and leave["smartDetectSnapshotFullFoVWidth"] == 1920
    with Image.open(io.BytesIO(files[full])) as im:
        assert im.size == (1920, 1080)
    assert len(files) == 4


def test_place_faces_maps_crop_box_into_tile():
    faces = _seed_faces(1)
    place_faces(faces, 1920, 1080)
    left, top, side, _ = faces[0].tile
    x, y, w, h = faces[0].box_1000
    scale = side / CROP
    assert x == round((left + 100 * scale) / 1920 * 1000)
    assert y == round((top + 80 * scale) / 1080 * 1000)
    assert w == round(120 * scale / 1920 * 1000)


def test_build_seed_payloads_rejects_bad_tracker_ids():
    faces = _seed_faces(2)
    place_faces(faces, 1920, 1080)
    with pytest.raises(ValueError):
        build_seed_payloads("CAM1", faces, [1], enter_clocks=(1, 1), leave_clocks=(2, 2))
    with pytest.raises(ValueError):
        build_seed_payloads("CAM1", faces, [5, 5], enter_clocks=(1, 1), leave_clocks=(2, 2))


def test_redact_payload_truncates_embeddings_only():
    faces = _seed_faces(1)
    place_faces(faces, 1920, 1080)
    enter, _, _ = build_seed_payloads("CAM1", faces, [950_001], enter_clocks=(1, 1), leave_clocks=(2, 2))
    red = redact_payload(enter)
    emb = red["trackerIDAttrMap"]["950001"]["faceEmbed"]
    assert len(emb) == 5 and emb[-1] == "... (512 floats)"
    assert len(enter["trackerIDAttrMap"]["950001"]["faceEmbed"]) == 512  # original untouched


# ------------------------------------------------------------------ service + endpoint


class _FakeAnalyzer:
    ready = True

    def __init__(self, per_image: dict[bytes, list[FaceDetection]]) -> None:
        self.per_image = per_image

    def detect_and_embed(self, data: bytes) -> list[FaceDetection]:
        return list(self.per_image.get(data, []))


class _FakeRecognizer:
    def __init__(self, analyzer: _FakeAnalyzer) -> None:
        self.analyzer = analyzer


class _BusyTracker:
    def __init__(self, busy_polls: int) -> None:
        self.busy_polls = busy_polls

    @property
    def active(self) -> bool:
        self.busy_polls -= 1
        return self.busy_polls >= 0


def _service(tmp_path: Path, analyzer: _FakeAnalyzer) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.faces.enabled = True
    cfg.faces.native_protect = True
    cfg.resolve_defaults()
    return AiPortService(cfg, expected_fingerprint="0" * 64, face_recognizer=_FakeRecognizer(analyzer))  # type: ignore[arg-type]


def _images() -> tuple[list[tuple[str, bytes]], dict[bytes, list[FaceDetection]]]:
    good1, good2, two, none = (_crop_jpeg((c, 100, 100)) for c in (10, 20, 30, 40))
    per = {good1: [_det(1)], good2: [_det(2)], two: [_det(3), _det(4)], none: []}
    return [("a.jpg", good1), ("b.jpg", two), ("c.jpg", good2), ("d.jpg", none)], per


async def test_seed_faces_sends_one_face_only_event(tmp_path, monkeypatch):
    images, per = _images()
    svc = _service(tmp_path, _FakeAnalyzer(per))
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.zones = [
        SmartZone(zone_id=1, polygon=[(0, 0), (1000, 0), (1000, 300), (0, 300)]),  # top strip
        SmartZone(zone_id=2, polygon=[(0, 300), (1000, 300), (1000, 1000), (0, 1000)]),
    ]
    cam.tracker = _BusyTracker(busy_polls=1)  # type: ignore[assignment]
    svc._cameras["CAM1"] = cam
    sent: list[tuple[str, dict[str, Any]]] = []

    async def send(name, payload):
        sent.append((name, payload))
        return 1

    monkeypatch.setattr(svc, "_send_msg", send)
    monkeypatch.setattr("keystone.aiport.asyncio.sleep", _no_sleep)
    result = await svc.seed_faces("ca:m1", images, seed_index=2, event_seconds=2.0)
    assert result["status"] == "sent"
    assert result["accepted"] == ["a.jpg", "c.jpg"]
    assert {s["file"] for s in result["skipped"]} == {"b.jpg", "d.jpg"}
    assert result["trackerIds"] == [SEED_TRACKER_ID_BASE + 21, SEED_TRACKER_ID_BASE + 22]
    assert result["zones"] == [2]
    assert result["eventEndMs"] - result["eventStartMs"] == 2000
    assert [p["edgeType"] for _, p in sent] == ["enter", "leave"]
    assert all(name == "EventSmartDetect" for name, _ in sent)
    for _, payload in sent:
        assert {d["objectType"] for d in payload["descriptors"]} == {"face"}
        for snap in payload["smartDetectSnapshots"]:
            assert svc.snapshots.get(snap["smartDetectSnapshot"])  # Protect can fetch it
    assert svc.snapshots.get(sent[1][1]["smartDetectSnapshotFullFoV"])


async def _no_sleep(_s: float) -> None:
    return None


async def test_seed_faces_dry_run_sends_nothing(tmp_path, monkeypatch):
    images, per = _images()
    svc = _service(tmp_path, _FakeAnalyzer(per))
    svc._cameras["CAM1"] = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"face"})

    async def send(name, payload):  # pragma: no cover - must not be called
        raise AssertionError("dry run sent a message")

    monkeypatch.setattr(svc, "_send_msg", send)
    result = await svc.seed_faces("CAM1", images, seed_index=0, dry_run=True)
    assert result["status"] == "dry-run"
    emb = result["leave"]["trackerIDAttrMap"][str(SEED_TRACKER_ID_BASE + 1)]["faceEmbed"]
    assert emb[-1] == "... (512 floats)"
    assert not svc.snapshots.get(next(iter(result["snapshots"])))


async def test_seed_faces_refuses_unknown_camera_or_face_disabled(tmp_path):
    images, per = _images()
    svc = _service(tmp_path, _FakeAnalyzer(per))
    with pytest.raises(LookupError):
        await svc.seed_faces("NOPE", images, seed_index=0)
    svc._cameras["CAM1"] = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person"})
    with pytest.raises(RuntimeError):
        await svc.seed_faces("CAM1", images, seed_index=0)


async def test_seed_faces_times_out_while_camera_is_busy(tmp_path, monkeypatch):
    images, per = _images()
    svc = _service(tmp_path, _FakeAnalyzer(per))
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"face"})
    cam.tracker = _BusyTracker(busy_polls=10**6)  # type: ignore[assignment]
    svc._cameras["CAM1"] = cam
    monkeypatch.setattr("keystone.aiport.asyncio.sleep", _no_sleep)
    with pytest.raises(TimeoutError):
        await svc.seed_faces("CAM1", images, seed_index=0, idle_timeout_s=0.0)


async def test_admin_face_seed_endpoint_is_loopback_only():
    calls: list[dict[str, Any]] = []

    async def handler(body):
        calls.append(body)
        return {"status": "dry-run"}

    app = create_status_app(lambda: {}, lambda: [], face_seed_handler=handler)
    body = {"camera_mac": "CAM1", "dry_run": True, "images": [{"name": "a", "jpeg_b64": base64.b64encode(b"x").decode()}]}
    async with TestClient(TestServer(app)) as client:
        resp = await client.post("/api/admin/faces/seed-protect", json=body)
        assert resp.status == 200 and (await resp.json()) == {"status": "dry-run"}
        assert calls == [body]
        assert (await client.get("/api/admin/faces/seed-protect")).status == 405
        resp = await client.post("/api/admin/faces/seed-protect", data="not json")
        assert resp.status == 400

    remote_app = create_status_app(lambda: {}, lambda: [], face_seed_handler=handler)

    @web.middleware
    async def _remote(request, handler):
        return await handler(request.clone(remote="192.0.2.10"))

    remote_app.middlewares.insert(0, _remote)

    async with TestClient(TestServer(remote_app)) as client:
        resp = await client.post("/api/admin/faces/seed-protect", json=body)
        assert resp.status == 403
    assert len(calls) == 1


async def test_admin_face_seed_route_absent_without_handler():
    app = create_status_app(lambda: {}, lambda: [])
    async with TestClient(TestServer(app)) as client:
        assert (await client.post("/api/admin/faces/seed-protect", json={})).status in {404, 405}


def test_layout_tiles_fits_region_or_raises():
    region = (960.0, 540.0, 1920.0, 1080.0)  # bottom-right quarter
    tiles = layout_tiles(8, 1920, 1080, region=region, scale=0.5)
    for left, top, side, _ in tiles:
        assert left >= 960 and left + side <= 1920 and top >= 540 and top + side <= 1080
    with pytest.raises(ValueError):
        layout_tiles(8, 1920, 1080, region=(0.0, 900.0, 300.0, 1080.0))


async def test_seed_faces_fits_faces_into_a_small_zone(tmp_path, monkeypatch):
    images, per = _images()
    svc = _service(tmp_path, _FakeAnalyzer(per))
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"face"})
    cam.zones = [
        SmartZone(zone_id=1, polygon=[(0, 0), (1000, 0), (1000, 150), (0, 150)], object_types={"vehicle"}),
        SmartZone(zone_id=3, polygon=[(600, 500), (950, 500), (950, 950), (600, 950)], object_types={"person"}),
    ]
    svc._cameras["CAM1"] = cam
    result = await svc.seed_faces("CAM1", images, seed_index=0, dry_run=True)
    assert result["zones"] == [3]
    for d in result["enter"]["descriptors"]:
        x, y, w, h = d["coord"]
        assert 600 <= x + w / 2 <= 950 and 500 <= y + h / 2 <= 950
    cam.zones = [SmartZone(zone_id=1, polygon=[(0, 0), (1000, 0), (1000, 150), (0, 150)], object_types={"vehicle"})]
    with pytest.raises(RuntimeError, match="zones="):
        await svc.seed_faces("CAM1", images, seed_index=0, dry_run=True)
