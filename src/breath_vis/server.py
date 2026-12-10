from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from .config import AppConfig, StreamUpdate
from .ingest import StreamManager, TooManyViewersError, format_mjpeg_chunk

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_NO_STORE = {"Cache-Control": "no-store"}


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
        return HTMLResponse(content=html, headers=_NO_STORE)

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        return JSONResponse(content=manager.health_snapshot(), headers=_NO_STORE)

    @app.get("/api/streams")
    def list_streams() -> JSONResponse:
        return JSONResponse(
            content={
                "can_save": manager.config_path is not None,
                "streams": manager.list_streams(),
            },
            headers=_NO_STORE,
        )

    @app.get("/api/streams/{name}/config")
    def get_stream_config(name: str) -> JSONResponse:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        cfg = worker.config
        return JSONResponse(
            content={
                "name": name,
                "label": cfg.label or name,
                "roi": cfg.roi.model_dump(),
                "filter": cfg.filter.model_dump(),
            },
            headers=_NO_STORE,
        )

    @app.patch("/api/streams/{name}/config")
    def update_stream_config(name: str, patch: StreamUpdate) -> JSONResponse:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        cfg = worker.update_config(roi=patch.roi, filter_cfg=patch.filter)
        return JSONResponse(
            content={
                "name": name,
                "label": cfg.label or name,
                "roi": cfg.roi.model_dump(),
                "filter": cfg.filter.model_dump(),
            },
            headers=_NO_STORE,
        )

    @app.post("/api/streams/{name}/reset")
    def reset_stream_filter(name: str) -> JSONResponse:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        worker.reset_filter()
        return JSONResponse(content={"status": "reset", "stream": name}, headers=_NO_STORE)

    @app.get("/api/streams/{name}/telemetry")
    def get_telemetry(name: str) -> JSONResponse:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        return JSONResponse(content=worker.get_telemetry(), headers=_NO_STORE)

    @app.post("/api/config/save")
    def persist_config() -> JSONResponse:
        try:
            saved = manager.save()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content={"status": "saved", "path": str(saved)}, headers=_NO_STORE)

    @app.get("/stream/{name}.mjpg")
    async def stream_mjpeg(name: str, request: Request) -> StreamingResponse:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        try:
            worker.reserve_viewer()
        except TooManyViewersError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        async def _chunks() -> AsyncIterator[bytes]:
            last_seq = -1
            worker.ensure_running()
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    jpeg, last_seq, stopped = await anyio.to_thread.run_sync(
                        worker.wait_for_frame, last_seq, 0.5
                    )
                    if stopped:
                        break
                    if jpeg is None:
                        continue
                    yield format_mjpeg_chunk(jpeg)
            finally:
                worker.release_viewer()

        return StreamingResponse(
            _chunks(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers=_NO_STORE,
        )

    @app.get("/stream/{name}/snapshot.jpg")
    def stream_snapshot(name: str) -> Response:
        worker = manager.get_worker(name)
        if worker is None:
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        jpeg = worker.get_snapshot(timeout=5.0)
        if jpeg is None:
            raise HTTPException(status_code=503, detail="No frame available yet")
        return Response(content=jpeg, media_type="image/jpeg", headers=_NO_STORE)

    return app
