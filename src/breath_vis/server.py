from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, StreamingResponse

from .config import AppConfig, StreamUpdate
from .ingest import StreamManager

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    app_config: AppConfig,
    *,
    config_path: Path | None = None,
) -> FastAPI:
    """Create the FastAPI app serving the Eulerian breathing overlay UI and MJPEG streams."""
    manager = StreamManager(app_config, config_path=config_path)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            manager.shutdown()

    app = FastAPI(
        title="Breath Vis",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.manager = manager

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    @app.get("/api/streams")
    def list_streams() -> dict[str, Any]:
        return {
            "can_save": manager.config_path is not None,
            "streams": manager.list_streams(),
        }

    @app.get("/api/streams/{name}/config")
    def get_stream_config(name: str) -> dict[str, Any]:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        cfg = worker.config
        return {
            "name": name,
            "label": cfg.label or name,
            "roi": cfg.roi.model_dump(),
            "filter": cfg.filter.model_dump(),
        }

    @app.patch("/api/streams/{name}/config")
    def update_stream_config(name: str, patch: StreamUpdate) -> dict[str, Any]:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        cfg = worker.update_config(roi=patch.roi, filter_cfg=patch.filter)
        return {
            "name": name,
            "label": cfg.label or name,
            "roi": cfg.roi.model_dump(),
            "filter": cfg.filter.model_dump(),
        }

    @app.post("/api/streams/{name}/reset")
    def reset_stream_filter(name: str) -> dict[str, str]:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        worker.reset_filter()
        return {"status": "reset", "stream": name}

    @app.get("/api/streams/{name}/telemetry")
    def get_telemetry(name: str) -> dict[str, Any]:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        return worker.get_telemetry()

    @app.post("/api/config/save")
    def persist_config() -> dict[str, str]:
        try:
            saved = manager.save()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "saved", "path": str(saved)}

    @app.get("/stream/{name}.mjpg")
    def stream_mjpeg(name: str) -> StreamingResponse:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        return StreamingResponse(
            worker.iter_mjpeg(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/stream/{name}/snapshot.jpg")
    def stream_snapshot(name: str) -> Response:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        jpeg = worker.get_snapshot(timeout=5.0)
        if jpeg is None:
            raise HTTPException(status_code=503, detail="No frame available yet")
        return Response(content=jpeg, media_type="image/jpeg")

    return app
