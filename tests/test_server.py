from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from breath_vis.config import AppConfig, RoiConfig, StreamConfig, load_config
from breath_vis.server import create_app


def _demo_config() -> AppConfig:
    return AppConfig(
        streams={
            "synthetic": StreamConfig(
                url="synthetic://breathing?bpm=24&fps=20&width=320&height=180",
                label="Test Synthetic",
                roi=RoiConfig(x=0.2, y=0.2, w=0.6, h=0.6),
            )
        }
    )


def test_api_routes_snapshot_config_and_save(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    app = create_app(_demo_config(), config_path=cfg_path)

    with TestClient(app) as client:
        # Index page loads with iOS Safari touch ROI support
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Breath Vis" in resp.text
        assert "touch-action: none;" in resp.text
        assert '"touchstart"' in resp.text
        assert "passive: false" in resp.text

        # Stream listing works
        resp = client.get("/api/streams")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["can_save"] is True
        assert [s["name"] for s in payload["streams"]] == ["synthetic"]

        # Live config update via PATCH
        resp = client.patch(
            "/api/streams/synthetic/config",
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

        # Snapshot endpoint produces a real JPEG frame
        snap = client.get("/stream/synthetic/snapshot.jpg")
        assert snap.status_code == 200
        assert snap.headers["content-type"] == "image/jpeg"
        assert snap.content[:2] == b"\xff\xd8"  # JPEG SOI marker

        # Telemetry endpoint reports streaming state
        tel = client.get("/api/streams/synthetic/telemetry")
        assert tel.status_code == 200
        tel_json = tel.json()
        assert tel_json["stream"] == "synthetic"
        assert tel_json["frame_size"] == [320, 180]

        # Save YAML round-trips cleanly
        save_resp = client.post("/api/config/save")
        assert save_resp.status_code == 200
        reloaded = load_config(cfg_path)
        assert reloaded.streams["synthetic"].filter.display_mode == "amplified"
        assert reloaded.streams["synthetic"].filter.gain == 32.0

        # Unknown stream returns 404
        assert client.get("/api/streams/missing/config").status_code == 404
