from __future__ import annotations

import base64
import math
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from breath_vis.config import AppConfig, FilterConfig, RoiConfig, ServerConfig, StreamConfig
from breath_vis.server import create_app
from breath_vis.tuning import (
    BufferedSample,
    FrozenClip,
    OverviewSample,
    autotune_clip,
    detect_breathing_roi,
    render_frozen_playback_frame,
    replay_clip,
)


def _make_synthetic_clip(duration_s: float = 16.0, fps: float = 10.0) -> FrozenClip:
    """Create a 16s in-memory FrozenClip with a 24 BPM chest patch + quiet ref corner."""
    rng = np.random.default_rng(17)
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.full((h, w), 80.0, dtype=np.float32)
    patch = np.exp(-(((xx - w * 0.5) ** 2) / 26.0**2 + ((yy - h * 0.5) ** 2) / 22.0**2))

    ref_h, ref_w = 60, 60
    ref_base = np.full((ref_h, ref_w), 75.0, dtype=np.float32)

    samples: list[BufferedSample] = []
    n_frames = int(round(duration_s * fps))
    last_u8 = None
    for i in range(n_frames):
        t = i / fps
        mod = 4.2 * patch * math.sin(2.0 * math.pi * 0.40 * t)
        noise = rng.normal(0.0, 0.8, size=(h, w)).astype(np.float32)
        roi_u8 = np.clip(base + mod + noise, 0, 255).astype(np.uint8)
        ref_noise = rng.normal(0.0, 0.6, size=(ref_h, ref_w)).astype(np.float32)
        ref_u8 = np.clip(ref_base + ref_noise, 0, 255).astype(np.uint8)
        last_u8 = roi_u8
        samples.append(
            BufferedSample(
                roi_u8=roi_u8,
                global_median=80.0,
                timestamp=t,
                is_keyframe=(i % 10 == 0),
                ref_u8=ref_u8,
            )
        )

    assert last_u8 is not None
    preview_bgr = cv2.cvtColor(last_u8, cv2.COLOR_GRAY2BGR)
    return FrozenClip(
        samples=samples,
        preview_bgr=preview_bgr,
        roi=RoiConfig(x=0.3, y=0.3, w=0.25, h=0.25),
        ref_roi=RoiConfig(x=0.05, y=0.05, w=0.1, h=0.1),
        created_monotonic=time.monotonic(),
    )


def test_replay_clip_returns_bpm_diagnostics_ref_stats_and_preview() -> None:
    clip = _make_synthetic_clip(duration_s=16.0)
    cfg = FilterConfig(pyramid_level=0, low_hz=0.20, high_hz=0.85, gain=45.0, noise_floor=0.18)

    rep = replay_clip(clip, cfg, include_preview=True, store_for_playback=True)
    assert rep["frames"] == 160
    assert rep["bpm"] is not None
    assert 21.5 <= rep["bpm"] <= 26.5
    assert rep["bpm_lock_pct"] >= 60.0

    # Playback renderer produces valid looping JPEG frames from stored replay results
    frame_jpg = render_frozen_playback_frame(clip, 10)
    assert frame_jpg is not None
    assert frame_jpg[:2] == b"\xff\xd8"

    diag = rep["diagnostics"]
    assert diag["reject_reason"] == "ok"
    assert len(diag["gates"]) == 7
    assert all(g["passed"] for g in diag["gates"])
    assert len(diag["spectrum"]["freqs"]) > 10

    ref = rep["ref_stats"]
    assert ref is not None
    assert ref["false_bpm_ticks"] == 0
    assert ref["ratio_p99"] > 1.5

    assert rep["preview_jpeg_b64"] is not None
    decoded = base64.b64decode(rep["preview_jpeg_b64"])
    assert decoded[:2] == b"\xff\xd8"


def test_autotune_clip_ranks_presets_cleanly() -> None:
    clip = _make_synthetic_clip(duration_s=15.0)
    base = FilterConfig(pyramid_level=1, low_hz=0.20, high_hz=0.85)
    ranked = autotune_clip(clip, base)
    assert 1 <= len(ranked) <= 6
    # Scores must be sorted descending and top candidate must detect ~24 BPM with 0 ref false BPMs
    scores = [r["score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)
    top = ranked[0]
    assert top["bpm"] is not None
    assert 21.0 <= top["bpm"] <= 27.0
    assert top["ref_stats"]["false_bpm_ticks"] == 0
    assert "lit_pct" in top["ref_stats"]


def test_autotune_empty_shimmer_clip_prefers_quiet_damped_preset() -> None:
    """On an empty scene with 1.0 Hz H.264 I-frame shimmer, Auto-Suggest should quiet the glow."""
    rng = np.random.default_rng(29)
    h, w = 120, 160
    base = np.full((h, w), 115.0, dtype=np.float32)
    ref_h, ref_w = 64, 64
    ref_base = np.full((ref_h, ref_w), 110.0, dtype=np.float32)

    samples: list[BufferedSample] = []
    roi_blk = np.zeros((h, w), dtype=np.float32)
    ref_blk = np.zeros((ref_h, ref_w), dtype=np.float32)
    last_u8 = None
    for i in range(160):
        t = i / 10.0
        is_kf = i % 10 == 0
        if is_kf:
            rc = rng.normal(0.0, 2.2, size=(h // 8, w // 8)).astype(np.float32)
            roi_blk = np.repeat(np.repeat(rc, 8, axis=0), 8, axis=1)
            fc = rng.normal(0.0, 2.2, size=(ref_h // 8, ref_w // 8)).astype(np.float32)
            ref_blk = np.repeat(np.repeat(fc, 8, axis=0), 8, axis=1)
        roi_u8 = np.clip(base + roi_blk + rng.normal(0.0, 0.2, size=(h, w)), 0, 255).astype(
            np.uint8
        )
        ref_u8 = np.clip(
            ref_base + ref_blk + rng.normal(0.0, 0.2, size=(ref_h, ref_w)), 0, 255
        ).astype(np.uint8)
        last_u8 = roi_u8
        samples.append(
            BufferedSample(
                roi_u8=roi_u8,
                global_median=115.0,
                timestamp=t,
                is_keyframe=is_kf,
                ref_u8=ref_u8,
            )
        )

    assert last_u8 is not None
    clip = FrozenClip(
        samples=samples,
        preview_bgr=cv2.cvtColor(last_u8, cv2.COLOR_GRAY2BGR),
        roi=RoiConfig(x=0.3, y=0.3, w=0.25, h=0.25),
        ref_roi=RoiConfig(x=0.05, y=0.05, w=0.1, h=0.1),
        created_monotonic=time.monotonic(),
    )

    noisy_base = FilterConfig(
        pyramid_level=1,
        low_hz=0.20,
        high_hz=0.85,
        keyframe_damp=0.0,
        noise_floor=0.18,
    )
    baseline_rep = replay_clip(clip, noisy_base, include_preview=False)
    ranked = autotune_clip(clip, noisy_base)
    assert len(ranked) >= 2
    top = ranked[0]
    assert top["bpm"] is None
    assert top["lit_pct"] < baseline_rep["lit_pct"]
    assert top["filter"]["keyframe_damp"] > 0.0 or top["filter"]["noise_floor"] > 0.18


def test_detect_breathing_roi_locates_chest_and_rejects_empty_scene() -> None:
    """Motion-Guided Auto-ROI locates an off-center chest and stays quiet on an empty scene."""
    rng = np.random.default_rng(41)
    h, w = 180, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.full((h, w), 100.0, dtype=np.float32)
    cfg = FilterConfig(
        pyramid_level=1,
        low_hz=0.20,
        high_hz=0.85,
        keyframe_damp=0.0,
        spatial_blur_ksize=5,
    )

    # 1. Off-center 24 BPM chest at (0.68, 0.36) over 1.0 Hz GOP shimmer
    cx_true, cy_true = 0.68, 0.36
    patch = np.exp(-(((xx - cx_true * w) ** 2) / 14.0**2 + ((yy - cy_true * h) ** 2) / 10.0**2))
    chest_samples: list[OverviewSample] = []
    empty_samples: list[OverviewSample] = []
    gop_chest = np.zeros((h, w), dtype=np.float32)
    gop_empty = np.zeros((h, w), dtype=np.float32)

    for i in range(160):
        t = i / 10.0
        is_kf = i % 10 == 0
        if is_kf:
            b1 = rng.normal(0.0, 0.5, size=(h // 6, w // 6)).astype(np.float32)
            gop_chest = cv2.resize(b1, (w, h), interpolation=cv2.INTER_NEAREST)
            b2 = rng.normal(0.0, 1.8, size=(h // 6, w // 6)).astype(np.float32)
            gop_empty = cv2.resize(b2, (w, h), interpolation=cv2.INTER_NEAREST)
        mod = 1.8 * patch * math.sin(2.0 * math.pi * 0.40 * t)
        f_chest = np.clip(base + mod + gop_chest + rng.normal(0.0, 0.3, (h, w)), 0, 255).astype(
            np.uint8
        )
        f_empty = np.clip(base + gop_empty + rng.normal(0.0, 0.3, (h, w)), 0, 255).astype(np.uint8)
        chest_samples.append(
            OverviewSample(
                luma_u8=f_chest,
                global_median=float(np.median(f_chest[::4, ::4])),
                timestamp=t,
                is_keyframe=is_kf,
            )
        )
        empty_samples.append(
            OverviewSample(
                luma_u8=f_empty,
                global_median=float(np.median(f_empty[::4, ::4])),
                timestamp=t,
                is_keyframe=is_kf,
            )
        )

    found = detect_breathing_roi(chest_samples, cfg)
    assert found["found"] is True
    assert found["roi"] is not None
    assert found["ref_roi"] is not None
    assert 21.0 <= found["bpm"] <= 27.0
    roi = found["roi"]
    cx_est = roi["x"] + roi["w"] / 2.0
    cy_est = roi["y"] + roi["h"] / 2.0
    assert abs(cx_est - cx_true) < 0.08
    assert abs(cy_est - cy_true) < 0.08

    empty = detect_breathing_roi(empty_samples, cfg)
    assert empty["found"] is False
    assert empty["roi"] is None


def test_auto_roi_api_endpoint_and_ui_button() -> None:
    cfg = AppConfig(
        server=ServerConfig(idle_shutdown_seconds=5.0),
        streams={
            "demo": StreamConfig(
                url="synthetic://breathing?bpm=24&fps=20&width=240&height=160",
                label="Demo",
                roi=RoiConfig(x=0.25, y=0.20, w=0.50, h=0.60),
            )
        },
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        html = client.get("/").text
        assert "btn-auto-roi" in html
        resp = client.post("/api/streams/demo/auto-roi")
        assert resp.status_code == 200
        body = resp.json()
        assert body["found"] is False
        assert "10s" in body["reason"]


def test_tuning_api_freeze_replay_autotune_and_ref_roi_lifecycle() -> None:
    cfg = AppConfig(
        server=ServerConfig(idle_shutdown_seconds=5.0),
        streams={
            "camera_b": StreamConfig(
                url="synthetic://breathing?bpm=24&fps=20&width=240&height=160",
                label="Camera B",
                roi=RoiConfig(x=0.25, y=0.20, w=0.50, h=0.60),
            )
        },
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        # Before freezing, replay and frozen.mjpg both return 409
        r409 = client.post(
            "/api/streams/camera_b/tuning/replay",
            json=FilterConfig().model_dump(),
        )
        assert r409.status_code == 409
        assert client.get("/stream/camera_b/frozen.mjpg").status_code == 409

        # Set and clear ref_roi via PATCH
        r_ref = client.patch(
            "/api/streams/camera_b/config",
            json={"ref_roi": {"x": 0.05, "y": 0.05, "w": 0.12, "h": 0.12}},
        )
        assert r_ref.status_code == 200
        assert r_ref.json()["ref_roi"]["x"] == 0.05

        # Wake worker via snapshot and wait ~0.8s so >= 12 frames enter ring buffer
        assert client.get("/stream/camera_b/snapshot.jpg").status_code == 200
        time.sleep(0.8)

        # Freeze clip, replay with different gain, run autotune, and clear freeze
        frz = client.post("/api/streams/camera_b/tuning/freeze")
        assert frz.status_code == 200
        frz_json = frz.json()
        assert frz_json["status"] == "frozen"
        assert frz_json["frames"] >= 10
        assert frz_json["has_ref_roi"] is True
        assert frz_json["replay"]["preview_jpeg_b64"] is not None

        rep = client.post(
            "/api/streams/camera_b/tuning/replay",
            json=FilterConfig(pyramid_level=0, gain=60.0).model_dump(),
        )
        assert rep.status_code == 200
        assert rep.json()["frames"] == frz_json["frames"]

        auto = client.post(
            "/api/streams/camera_b/tuning/autotune",
            json=FilterConfig().model_dump(),
        )
        assert auto.status_code == 200
        assert len(auto.json()["candidates"]) >= 1

        # Frozen MJPEG stream yields a real looping JPEG frame
        with client.stream("GET", "/stream/camera_b/frozen.mjpg") as stream_resp:
            assert stream_resp.status_code == 200
            first_bytes = next(stream_resp.iter_bytes())
            assert b"Content-Type: image/jpeg" in first_bytes
            assert b"\xff\xd8" in first_bytes

        unfrz = client.delete("/api/streams/camera_b/tuning/freeze")
        assert unfrz.status_code == 200
        assert unfrz.json()["status"] == "live"

        # Clear ref_roi works cleanly
        r_clr = client.patch(
            "/api/streams/camera_b/config",
            json={"clear_ref_roi": True},
        )
        assert r_clr.status_code == 200
        assert r_clr.json()["ref_roi"] is None
