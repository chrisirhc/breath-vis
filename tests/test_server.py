from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from breath_vis.__main__ import main
from breath_vis.config import AppConfig, RoiConfig, ServerConfig, StreamConfig, load_config
from breath_vis.server import create_app


def test_demo_port_precedence() -> None:
    with patch.dict("os.environ", {}, clear=True), patch("uvicorn.run") as run:
        main(["--demo"])
        assert run.call_args.kwargs["port"] == 8092
        with patch.dict("os.environ", {"BREATH_VIS_PORT": "9090"}):
            main(["--demo"])
            assert run.call_args.kwargs["port"] == 9090
            main(["--demo", "--port", "9091"])
            assert run.call_args.kwargs["port"] == 9091


def _demo_config() -> AppConfig:
    return AppConfig(
        server=ServerConfig(max_clients_per_stream=1),
        streams={
            "camera_a": StreamConfig(
                url="synthetic://breathing?bpm=24&fps=20&width=320&height=180",
                label="Camera A",
                roi=RoiConfig(x=0.2, y=0.2, w=0.6, h=0.6),
            ),
            "camera_b": StreamConfig(
                url="synthetic://breathing?bpm=28&fps=20&width=320&height=180",
                label="Camera B",
                roi=RoiConfig(x=0.2, y=0.2, w=0.6, h=0.6),
            ),
        },
    )


def test_default_cameras_config_contains_both_feeds() -> None:
    cfg = AppConfig.default_cameras()
    assert list(cfg.streams.keys()) == ["camera_a", "camera_b"]
    assert cfg.streams["camera_a"].url == "rtsp://example.invalid:8554/camera_a"
    assert cfg.streams["camera_b"].url == "rtsp://example.invalid:8554/camera_b"


def test_api_routes_feed_selector_healthz_snapshot_and_save(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    app = create_app(_demo_config(), config_path=cfg_path)

    with TestClient(app) as client:
        # Index page loads with feed selector, iOS Safari touch ROI, and visibility reconnect
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Breath Vis" in resp.text
        assert 'id="feed-tabs"' in resp.text
        assert "touch-action: none;" in resp.text
        assert '"touchstart"' in resp.text
        assert "passive: false" in resp.text
        assert "visibilitychange" in resp.text
        assert 'id="btn-tool-pan"' in resp.text
        assert 'id="btn-zoom-roi"' in resp.text
        assert 'id="btn-copy-link"' in resp.text
        assert 'id="btn-tool-ref"' in resp.text
        assert 'id="btn-freeze"' in resp.text
        assert 'id="btn-autotune"' in resp.text
        assert 'id="tuning-guide"' in resp.text
        assert 'id="btn-toggle-guide"' in resp.text
        assert 'id="fft-canvas"' in resp.text
        assert "syncUrlHash" in resp.text
        assert "parseHashState" in resp.text
        assert "startPinch" in resp.text

        # /healthz works without waking idle workers or leaking stream URLs
        health = client.get("/healthz")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["service"] == "breath-vis"
        assert h_json["status"] == "ok"
        assert h_json["streams"]["camera_a"]["status"] == "idle"
        assert h_json["streams"]["camera_b"]["status"] == "idle"
        assert "synthetic://" not in health.text

        # Stream listing exposes both feeds without raw stream URLs
        resp = client.get("/api/streams")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["can_save"] is True
        assert [(s["name"], s["label"]) for s in payload["streams"]] == [
            ("camera_a", "Camera A"),
            ("camera_b", "Camera B"),
        ]
        assert "url" not in payload["streams"][0]

        # Live config update via PATCH on Camera B feed
        resp = client.patch(
            "/api/streams/camera_b/config",
            json={
                "roi": {"x": 0.15, "y": 0.15, "w": 0.7, "h": 0.7},
                "filter": {
                    "display_mode": "amplified",
                    "gain": 32.0,
                    "low_hz": 0.25,
                    "high_hz": 1.1,
                },
            },
        )
        assert resp.status_code == 200
        updated = resp.json()
        assert updated["filter"]["display_mode"] == "amplified"
        assert updated["filter"]["gain"] == 32.0
        assert updated["roi"]["w"] == 0.7

        # Snapshot endpoint produces a real JPEG frame for Camera A
        snap = client.get("/stream/camera_a/snapshot.jpg")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert snap.content[:2] == b"\xff\xd8"  # JPEG SOI marker

        # Telemetry endpoint reports streaming state and advancing frame_seq
        tel = client.get("/api/streams/camera_a/telemetry")
        assert tel.status_code == 200
        tel_json = tel.json()
        assert tel_json["stream"] == "camera_a"
        assert tel_json["frame_size"] == [320, 180]
        assert tel_json["frame_seq"] >= 1

        # Atomic save YAML round-trips cleanly
        save_resp = client.post("/api/config/save")
        assert save_resp.status_code == 200
        reloaded = load_config(cfg_path)
        assert reloaded.streams["camera_b"].filter.display_mode == "amplified"
        assert reloaded.streams["camera_b"].filter.gain == 32.0

        # Tight zoomed-in ROI (down to 3% x 3%) is accepted cleanly
        tight = client.patch(
            "/api/streams/camera_a/config",
            json={"roi": {"x": 0.45, "y": 0.42, "w": 0.03, "h": 0.03}},
        )
        assert tight.status_code == 200
        assert tight.json()["roi"]["w"] == 0.03

        # Unknown stream returns 404
        assert client.get("/api/streams/missing/config").status_code == 404


def test_worker_stays_idle_without_viewers_and_shuts_down_when_unwatched() -> None:
    cfg = AppConfig(
        server=ServerConfig(idle_shutdown_seconds=0.6),
        streams={
            "camera_a": StreamConfig(
                url="synthetic://breathing?bpm=24&fps=20&width=160&height=120",
                label="Camera A",
                roi=RoiConfig(x=0.2, y=0.2, w=0.6, h=0.6),
            )
        },
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        # Telemetry and healthz alone must NEVER start background processing
        tel0 = client.get("/api/streams/camera_a/telemetry").json()
        assert tel0["status"] == "idle"
        assert tel0["frame_seq"] == 0

        # Waking via snapshot produces frames, then with 0 viewers it shuts down to idle
        snap = client.get("/stream/camera_a/snapshot.jpg")
        assert snap.status_code == 200

        deadline = time.monotonic() + 3.0
        final_status = None
        while time.monotonic() < deadline:
            h = client.get("/healthz").json()["streams"]["camera_a"]
            final_status = h
            if h["status"] == "idle":
                break
            time.sleep(0.1)

        assert final_status is not None
        assert final_status["status"] == "idle"
        assert final_status["active_clients"] == 0
        assert final_status["fps"] == 0.0
