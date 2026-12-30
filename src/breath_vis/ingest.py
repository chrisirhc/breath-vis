from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import av
import cv2
import numpy as np

from .config import AppConfig, FilterConfig, RoiConfig, StreamConfig, save_config
from .overlay import render_overlay
from .processor import EulerianLumaProcessor, ProcessedFrame
from .tuning import (
    FROZEN_CLIP_TTL_SECONDS,
    BufferedSample,
    FrozenClip,
    OverviewSample,
    autotune_clip,
    detect_breathing_roi,
    downscale_patch_if_large,
    make_overview_luma,
    render_frozen_playback_frame,
    replay_clip,
)

logger = logging.getLogger(__name__)


class TooManyViewersError(RuntimeError):
    """Raised when a stream reaches its configured concurrent viewer cap."""


def format_mjpeg_chunk(jpeg: bytes) -> bytes:
    """Wrap one JPEG frame as a multipart/x-mixed-replace MJPEG chunk."""
    return (
        b"--frame\r\n"
        b"Content-Type: image/jpeg\r\n"
        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
        + jpeg
        + b"\r\n"
    )


@dataclass(slots=True)
class RawFrame:
    bgr: np.ndarray
    luma: np.ndarray
    timestamp: float
    is_keyframe: bool


def extract_luma_and_bgr(frame: av.VideoFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract (luma_u8, bgr_u8) from a PyAV VideoFrame with minimal redundant conversion."""
    bgr = frame.to_ndarray(format="bgr24")
    # For YUV420p/NV12/gray streams, reading plane 0 directly avoids extra BGR->Gray math
    # while handling stride padding safely.
    fmt_name = frame.format.name
    if fmt_name.startswith(("yuv", "nv12", "nv21", "gray")) and len(frame.planes) >= 1:
        plane = frame.planes[0]
        raw = np.frombuffer(plane, dtype=np.uint8)
        stride = plane.line_size
        if raw.size >= frame.height * stride and stride >= frame.width:
            luma = raw[: frame.height * stride].reshape(frame.height, stride)[:, : frame.width]
            return luma.copy(), bgr
    luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return luma, bgr


def iter_synthetic_frames(
    url: str,
    stop_event: threading.Event,
    *,
    realtime: bool = True,
) -> Iterator[RawFrame]:
    """Generate a synthetic 10 fps noisy IR crib video with a subtle breathing torso."""
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    bpm = float(params.get("bpm", ["24"])[0])
    fps = max(2.0, min(30.0, float(params.get("fps", ["10"])[0])))
    width = max(160, min(1280, int(params.get("width", ["640"])[0])))
    height = max(120, min(720, int(params.get("height", ["360"])[0])))

    freq_hz = bpm / 60.0
    rng = np.random.default_rng(42)

    # Static IR crib background: mattress + subtle crib bars + baby silhouette.
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.full((height, width), 62.0, dtype=np.float32)

    # Crib rail border
    border = max(12, width // 28)
    base[:border, :] = 105.0
    base[-border:, :] = 105.0
    base[:, :border] = 105.0
    base[:, -border:] = 105.0

    # Baby head & torso silhouette (slightly brighter under IR)
    head = np.exp(
        -(
            ((xx - width * 0.50) ** 2) / (width * 0.065) ** 2
            + ((yy - height * 0.30) ** 2) / (height * 0.10) ** 2
        )
    )
    torso = np.exp(
        -(
            ((xx - width * 0.50) ** 2) / (width * 0.11) ** 2
            + ((yy - height * 0.56) ** 2) / (height * 0.17) ** 2
        )
    )
    base += 42.0 * head + 52.0 * torso

    # Breathing modulation localized to upper/mid torso (including a faint opposite-phase
    # shadow edge at the bottom of the torso to test sign-aligned projection).
    breath_pos = np.exp(
        -(
            ((xx - width * 0.50) ** 2) / (width * 0.085) ** 2
            + ((yy - height * 0.52) ** 2) / (height * 0.12) ** 2
        )
    )
    breath_shadow = np.exp(
        -(
            ((xx - width * 0.50) ** 2) / (width * 0.075) ** 2
            + ((yy - height * 0.68) ** 2) / (height * 0.05) ** 2
        )
    )
    breath_pattern = (2.6 * breath_pos - 1.1 * breath_shadow).astype(np.float32)

    dt = 1.0 / fps
    t0 = time.monotonic()
    idx = 0
    while not stop_event.is_set():
        sim_t = idx * dt
        phase = math.sin(2.0 * math.pi * freq_hz * sim_t)

        # Mild whole-frame IR flicker + sensor grain to verify rejection.
        global_flicker = 1.4 * math.sin(2.0 * math.pi * 0.11 * sim_t)
        noise = rng.normal(0.0, 1.3, size=(height, width)).astype(np.float32)
        frame_f = np.clip(base + global_flicker + breath_pattern * phase + noise, 0.0, 255.0)
        luma = frame_f.astype(np.uint8)
        bgr = cv2.cvtColor(luma, cv2.COLOR_GRAY2BGR)

        ts = t0 + sim_t if realtime else sim_t
        yield RawFrame(
            bgr=bgr,
            luma=luma,
            timestamp=ts,
            is_keyframe=(idx % int(max(1, round(fps * 2))) == 0),
        )
        idx += 1
        if realtime:
            next_wall = t0 + idx * dt
            sleep_s = next_wall - time.monotonic()
            if sleep_s > 0:
                stop_event.wait(sleep_s)


def iter_av_frames(
    url: str,
    stop_event: threading.Event,
    *,
    loop: bool = True,
    realtime: bool = True,
    stall_timeout_seconds: float = 8.0,
) -> Iterator[RawFrame]:
    """Yield decoded frames from an RTSP stream or local video file using PyAV."""
    is_network = url.startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://"))
    source = url[7:] if url.startswith("file://") else url

    options: dict[str, str] = {}
    if url.startswith(("rtsp://", "rtsps://")):
        timeout_us = str(int(max(2.0, stall_timeout_seconds) * 1_000_000))
        options = {
            "rtsp_transport": "tcp",
            "fflags": "nobuffer",
            "flags": "low_delay",
            "timeout": timeout_us,
        }

    av_timeout: tuple[float, float] | None = (
        (6.0, max(2.0, stall_timeout_seconds)) if is_network else None
    )

    while not stop_event.is_set():
        container = av.open(source, options=options, timeout=av_timeout)
        try:
            video_stream = next((s for s in container.streams if s.type == "video"), None)
            if video_stream is None:
                raise RuntimeError("No video stream found in configured source")
            video_stream.cctx.thread_type = "AUTO"

            avg_fps = float(video_stream.average_rate) if video_stream.average_rate else 10.0
            frame_period = 1.0 / max(1.0, min(60.0, avg_fps))
            wall_start = time.monotonic()
            first_pts_s: float | None = None
            frame_idx = 0

            for frame in container.decode(video_stream):
                if stop_event.is_set():
                    break

                luma, bgr = extract_luma_and_bgr(frame)
                now = time.monotonic()

                if is_network:
                    ts = now
                else:
                    if frame.pts is not None and frame.time_base is not None:
                        pts_s = float(frame.pts * frame.time_base)
                        if first_pts_s is None:
                            first_pts_s = pts_s
                        rel_t = max(0.0, pts_s - first_pts_s)
                    else:
                        rel_t = frame_idx * frame_period

                    if realtime:
                        target_wall = wall_start + rel_t
                        sleep_s = target_wall - now
                        if sleep_s > 0:
                            if stop_event.wait(sleep_s):
                                break
                        ts = time.monotonic()
                    else:
                        ts = rel_t

                yield RawFrame(
                    bgr=bgr,
                    luma=luma,
                    timestamp=ts,
                    is_keyframe=bool(frame.key_frame),
                )
                frame_idx += 1
        finally:
            container.close()

        if is_network or not loop:
            break


class StreamWorker:
    """Manages lazy background decoding, Eulerian processing, and JPEG fan-out for one stream."""

    def __init__(
        self,
        name: str,
        config: StreamConfig,
        *,
        jpeg_quality: int = 80,
        max_output_width: int = 1280,
        idle_shutdown_seconds: float = 30.0,
        stall_timeout_seconds: float = 8.0,
        max_clients: int = 8,
    ) -> None:
        self.name = name
        self._config = config.model_copy(deep=True)
        self._jpeg_quality = jpeg_quality
        self._max_output_width = max_output_width
        self._idle_shutdown_seconds = idle_shutdown_seconds
        self._stall_timeout_seconds = stall_timeout_seconds
        self._max_clients = max_clients

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._processor = EulerianLumaProcessor(
            roi=self._config.roi,
            config=self._config.filter,
        )
        self._ref_processor: EulerianLumaProcessor | None = (
            EulerianLumaProcessor(roi=self._config.ref_roi, config=self._config.filter)
            if self._config.ref_roi is not None
            else None
        )

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_clients = 0
        self._last_touch = time.monotonic()

        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._last_frame_monotonic: float | None = None
        self._reconnects: int = 0
        self._status: str = "idle"
        self._last_error: str | None = None
        self._fps_ema: float = 0.0
        self._frame_size: tuple[int, int] | None = None
        self._last_result: ProcessedFrame | None = None
        self._last_ref_result: ProcessedFrame | None = None

        # Ephemeral RAM-only 20s ROI ring buffer, full-frame overview buffer for Auto-ROI,
        # and optional frozen tuning snapshot.
        self._ring_buffer: deque[BufferedSample] = deque(maxlen=220)
        self._overview_buffer: deque[OverviewSample] = deque(maxlen=220)
        self._last_roi_bgr: np.ndarray | None = None
        self._last_full_bgr: np.ndarray | None = None
        self._frozen_clip: FrozenClip | None = None

    @property
    def config(self) -> StreamConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def ensure_running(self) -> None:
        """Start the background processing thread if not already running."""
        with self._lock:
            self._last_touch = time.monotonic()
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._status = "connecting"
            self._last_error = None
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"eulerian-{self.name}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        with self._lock:
            self._stop_event.set()
            self._frame_cond.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._status = "idle"

    def update_config(
        self,
        *,
        roi: RoiConfig | None = None,
        ref_roi: RoiConfig | None = None,
        clear_ref_roi: bool = False,
        filter_cfg: FilterConfig | None = None,
    ) -> StreamConfig:
        with self._lock:
            roi_changed = roi is not None and roi != self._config.roi
            ref_changed = False
            if roi is not None:
                self._config.roi = roi
            if clear_ref_roi:
                if self._config.ref_roi is not None:
                    ref_changed = True
                self._config.ref_roi = None
                self._ref_processor = None
                self._last_ref_result = None
            elif ref_roi is not None:
                if ref_roi != self._config.ref_roi:
                    ref_changed = True
                self._config.ref_roi = ref_roi
                if self._ref_processor is None:
                    self._ref_processor = EulerianLumaProcessor(
                        roi=ref_roi,
                        config=filter_cfg or self._config.filter,
                    )
                else:
                    self._ref_processor.update_config(roi=ref_roi, config=filter_cfg)
            if filter_cfg is not None:
                self._config.filter = filter_cfg
                if self._ref_processor is not None:
                    self._ref_processor.update_config(config=filter_cfg)
            self._processor.update_config(roi=roi, config=filter_cfg)
            if roi_changed or ref_changed:
                self._ring_buffer.clear()
                self._last_roi_bgr = None
                self._last_full_bgr = None
            return self._config.model_copy(deep=True)

    def reset_filter(self) -> None:
        with self._lock:
            self._processor.reset()
            self._last_result = None
            if self._ref_processor is not None:
                self._ref_processor.reset()
                self._last_ref_result = None

    def freeze_clip(self) -> tuple[FrozenClip, dict[str, Any]]:
        """Snapshot the live in-memory ROI ring buffer for instant replay/autotune."""
        with self._lock:
            if len(self._ring_buffer) < 10 or self._last_roi_bgr is None:
                raise RuntimeError("Need at least ~1s of live video buffered before freezing")
            clip = FrozenClip(
                samples=list(self._ring_buffer),
                preview_bgr=self._last_roi_bgr.copy(),
                full_frame_bgr=(
                    self._last_full_bgr.copy() if self._last_full_bgr is not None else None
                ),
                roi=self._config.roi.model_copy(deep=True),
                ref_roi=(
                    self._config.ref_roi.model_copy(deep=True)
                    if self._config.ref_roi is not None
                    else None
                ),
                created_monotonic=time.monotonic(),
            )
            self._frozen_clip = clip
            cfg = self._config.filter.model_copy(deep=True)
        rep = replay_clip(clip, cfg, include_preview=True, store_for_playback=True)
        return clip, rep

    def clear_frozen_clip(self) -> None:
        with self._lock:
            self._frozen_clip = None

    def _get_valid_frozen_clip(self) -> FrozenClip:
        with self._lock:
            clip = self._frozen_clip
            if clip is None:
                raise RuntimeError("No frozen tuning clip; click Freeze 20s first")
            if (time.monotonic() - clip.created_monotonic) > FROZEN_CLIP_TTL_SECONDS:
                self._frozen_clip = None
                raise RuntimeError("Frozen clip expired; freeze a fresh clip to continue tuning")
            return clip

    def replay_frozen(self, filter_cfg: FilterConfig) -> dict[str, Any]:
        clip = self._get_valid_frozen_clip()
        return replay_clip(clip, filter_cfg, include_preview=True, store_for_playback=True)

    def render_frozen_frame(self, index: int) -> tuple[bytes | None, float]:
        """Render frame `index` of the active frozen clip and return (jpeg, delay_s)."""
        clip = self._get_valid_frozen_clip()
        n = len(clip.samples)
        if n == 0:
            return None, 0.1
        idx = index % n
        nxt = (idx + 1) % n
        if nxt > idx:
            dt_step = clip.samples[nxt].timestamp - clip.samples[idx].timestamp
            delay = float(np.clip(dt_step, 0.04, 0.25))
        else:
            delay = 0.12
        jpeg = render_frozen_playback_frame(clip, idx, jpeg_quality=self._jpeg_quality)
        return jpeg, delay

    def autotune_frozen(self, base_cfg: FilterConfig | None = None) -> dict[str, Any]:
        clip = self._get_valid_frozen_clip()
        if base_cfg is None:
            with self._lock:
                base_cfg = self._config.filter.model_copy(deep=True)
        candidates = autotune_clip(clip, base_cfg)
        return {
            "frames": len(clip.samples),
            "duration_s": clip.duration_s,
            "has_ref_roi": clip.ref_roi is not None,
            "candidates": candidates,
        }

    def auto_detect_roi(
        self,
        *,
        apply: bool = True,
        set_ref: bool = True,
    ) -> dict[str, Any]:
        """Run Motion-Guided Auto-ROI on the RAM-only overview buffer."""
        with self._lock:
            samples = list(self._overview_buffer)
            cfg = self._config.filter.model_copy(deep=True)

        result = detect_breathing_roi(samples, cfg)
        if result["found"] and apply and result["roi"] is not None:
            new_roi = RoiConfig(**result["roi"])
            new_ref = (
                RoiConfig(**result["ref_roi"])
                if set_ref and result.get("ref_roi") is not None
                else None
            )
            self.update_config(roi=new_roi, ref_roi=new_ref)
        return result

    def health_snapshot(self) -> dict[str, Any]:
        """Non-mutating status snapshot for /healthz (does not start idle workers)."""
        with self._lock:
            now = time.monotonic()
            age = (
                round(max(0.0, now - self._last_frame_monotonic), 2)
                if self._last_frame_monotonic is not None
                else None
            )
            return {
                "status": self._status,
                "active_clients": self._active_clients,
                "frame_seq": self._frame_seq,
                "frame_age_seconds": age,
                "fps": round(self._fps_ema, 1),
                "reconnects": self._reconnects,
            }

    def get_telemetry(self) -> dict[str, Any]:
        """Read-only telemetry snapshot (never wakes an idle worker)."""
        with self._lock:
            now = time.monotonic()
            res = self._last_result
            ref_res = self._last_ref_result
            age = (
                round(max(0.0, now - self._last_frame_monotonic), 2)
                if self._last_frame_monotonic is not None
                else None
            )
            buf_s = (
                round(max(0.0, self._ring_buffer[-1].timestamp - self._ring_buffer[0].timestamp), 1)
                if len(self._ring_buffer) >= 2
                else 0.0
            )
            overview_s = (
                round(
                    max(
                        0.0,
                        self._overview_buffer[-1].timestamp - self._overview_buffer[0].timestamp,
                    ),
                    1,
                )
                if len(self._overview_buffer) >= 2
                else 0.0
            )
            if (
                self._frozen_clip is not None
                and (now - self._frozen_clip.created_monotonic) > FROZEN_CLIP_TTL_SECONDS
            ):
                self._frozen_clip = None

            ref_stats: dict[str, Any] | None = None
            if ref_res is not None and res is not None:
                ref_stats = {
                    "energy": round(ref_res.energy, 4),
                    "band_p99": round(ref_res.band_p99, 4),
                    "bpm": ref_res.bpm,
                    "ratio_energy": round(res.energy / (ref_res.energy + 1e-6), 2),
                    "ratio_p99": round(res.band_p99 / (ref_res.band_p99 + 1e-6), 2),
                }

            return {
                "stream": self.name,
                "label": self._config.label or self.name,
                "status": self._status,
                "error": self._last_error,
                "frame_seq": self._frame_seq,
                "frame_age_seconds": age,
                "fps": round(self._fps_ema, 1),
                "frame_size": list(self._frame_size) if self._frame_size else None,
                "bpm": res.bpm if res else None,
                "bpm_confidence": res.bpm_confidence if res else 0.0,
                "signal": round(res.signal, 4) if res else 0.0,
                "energy": round(res.energy, 4) if res else 0.0,
                "band_p99": round(res.band_p99, 4) if res else 0.0,
                "noise_sigma": round(res.noise_sigma, 4) if res else 0.0,
                "coherence": round(res.coherence, 3) if res else 0.0,
                "motion_metric": round(res.motion_metric, 3) if res else 0.0,
                "gross_motion": bool(res.gross_motion) if res else False,
                "diagnostics": res.diagnostics.to_dict() if res else None,
                "ref_stats": ref_stats,
                "buffer_seconds": buf_s,
                "buffer_frames": len(self._ring_buffer),
                "overview_seconds": overview_s,
                "frozen": {
                    "active": self._frozen_clip is not None,
                    "frames": len(self._frozen_clip.samples) if self._frozen_clip else 0,
                    "duration_s": self._frozen_clip.duration_s if self._frozen_clip else 0.0,
                },
                "waveform": self._processor.get_waveform(max_points=240),
            }

    def get_snapshot(self, timeout: float = 4.0) -> bytes | None:
        self.ensure_running()
        deadline = time.monotonic() + timeout
        with self._lock:
            self._last_touch = time.monotonic()
            while self._latest_jpeg is None and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._frame_cond.wait(timeout=remaining)
            return self._latest_jpeg

    def reserve_viewer(self) -> None:
        """Reserve a viewer slot before starting an MJPEG response; raises if at capacity."""
        with self._lock:
            if self._active_clients >= self._max_clients:
                raise TooManyViewersError(
                    f"Stream {self.name} reached max viewers ({self._max_clients})"
                )
            self._active_clients += 1
            self._last_touch = time.monotonic()

    def release_viewer(self) -> None:
        """Release a previously reserved viewer slot and start the idle countdown."""
        with self._lock:
            self._active_clients = max(0, self._active_clients - 1)
            self._last_touch = time.monotonic()
            self._frame_cond.notify_all()

    def wait_for_frame(
        self,
        last_seq: int,
        timeout: float = 0.5,
    ) -> tuple[bytes | None, int, bool]:
        """Wait up to timeout seconds for a frame newer than last_seq.

        Returns (jpeg_or_none, current_seq, stopped).
        """
        with self._lock:
            self._last_touch = time.monotonic()
            if self._stop_event.is_set():
                return None, last_seq, True
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            if self._stop_event.is_set():
                return None, last_seq, True
            if self._latest_jpeg is None or self._frame_seq == last_seq:
                return None, last_seq, False
            return self._latest_jpeg, self._frame_seq, False

    def iter_mjpeg(self, *, already_reserved: bool = False) -> Iterator[bytes]:
        """Yield MJPEG multipart chunks for one connected HTTP client."""
        if not already_reserved:
            self.reserve_viewer()

        last_seq = -1
        self.ensure_running()

        try:
            while True:
                jpeg, last_seq, stopped = self.wait_for_frame(last_seq, timeout=0.5)
                if stopped:
                    break
                if jpeg is None:
                    continue
                yield format_mjpeg_chunk(jpeg)
        finally:
            self.release_viewer()

    def _is_idle_expired_locked(self, now: float) -> bool:
        return (
            self._active_clients == 0
            and (now - self._last_touch) >= self._idle_shutdown_seconds
        )

    def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            with self._lock:
                if self._is_idle_expired_locked(time.monotonic()):
                    self._stop_event.set()
                    break
                url = self._config.url
                loop = self._config.loop
                realtime = self._config.realtime
                self._status = "connecting"

            try:
                if url.startswith("synthetic://"):
                    frame_iter = iter_synthetic_frames(url, self._stop_event, realtime=realtime)
                else:
                    frame_iter = iter_av_frames(
                        url,
                        self._stop_event,
                        loop=loop,
                        realtime=realtime,
                        stall_timeout_seconds=self._stall_timeout_seconds,
                    )

                for raw in frame_iter:
                    if self._stop_event.is_set():
                        break

                    with self._lock:
                        now = time.monotonic()
                        if self._is_idle_expired_locked(now):
                            self._stop_event.set()
                            break

                        self._status = "streaming"
                        self._last_error = None
                        backoff = 1.0

                        result = self._processor.process(
                            raw.luma,
                            raw.timestamp,
                            is_keyframe=raw.is_keyframe,
                        )
                        ref_result: ProcessedFrame | None = None
                        ref_u8_sample: np.ndarray | None = None
                        if self._ref_processor is not None:
                            ref_result = self._ref_processor.process(
                                raw.luma,
                                raw.timestamp,
                                is_keyframe=raw.is_keyframe,
                            )
                            rx0, ry0, rx1, ry1 = ref_result.roi_pixels
                            ref_u8_sample = downscale_patch_if_large(raw.luma[ry0:ry1, rx0:rx1])

                        x0, y0, x1, y1 = result.roi_pixels
                        global_median = float(np.median(raw.luma[::8, ::8]))
                        self._ring_buffer.append(
                            BufferedSample(
                                roi_u8=downscale_patch_if_large(raw.luma[y0:y1, x0:x1]),
                                global_median=global_median,
                                timestamp=raw.timestamp,
                                is_keyframe=raw.is_keyframe,
                                ref_u8=ref_u8_sample,
                            )
                        )
                        self._overview_buffer.append(
                            OverviewSample(
                                luma_u8=make_overview_luma(raw.luma),
                                global_median=global_median,
                                timestamp=raw.timestamp,
                                is_keyframe=raw.is_keyframe,
                            )
                        )
                        self._last_roi_bgr = downscale_patch_if_large(raw.bgr[y0:y1, x0:x1])
                        self._last_full_bgr = downscale_patch_if_large(
                            raw.bgr, max_width=self._max_output_width
                        )

                        filter_cfg = self._config.filter
                        waveform = (
                            self._processor.get_waveform(max_points=160)
                            if filter_cfg.show_hud
                            else None
                        )
                        if result.dt > 0:
                            inst_fps = 1.0 / result.dt
                            self._fps_ema = (
                                inst_fps
                                if self._fps_ema <= 0.0
                                else 0.85 * self._fps_ema + 0.15 * inst_fps
                            )
                        self._frame_size = (raw.bgr.shape[1], raw.bgr.shape[0])
                        self._last_result = result
                        self._last_ref_result = ref_result
                        ref_roi_pixels = ref_result.roi_pixels if ref_result is not None else None

                    rendered = render_overlay(
                        raw.bgr,
                        result,
                        filter_cfg,
                        waveform=waveform,
                        ref_roi_pixels=ref_roi_pixels,
                    )
                    if rendered.shape[1] > self._max_output_width:
                        scale = self._max_output_width / float(rendered.shape[1])
                        new_h = max(16, int(round(rendered.shape[0] * scale)))
                        rendered = cv2.resize(
                            rendered,
                            (self._max_output_width, new_h),
                            interpolation=cv2.INTER_AREA,
                        )

                    ok, encoded = cv2.imencode(
                        ".jpg",
                        rendered,
                        [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality],
                    )
                    if not ok:
                        continue

                    jpeg_bytes = encoded.tobytes()
                    with self._lock:
                        self._latest_jpeg = jpeg_bytes
                        self._frame_seq += 1
                        self._last_frame_monotonic = time.monotonic()
                        self._frame_cond.notify_all()

                # Clean exit if non-looping local file ended or idle shutdown triggered.
                if not url.startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://")):
                    break

            except Exception as exc:
                logger.warning("Stream %s error (%s)", self.name, type(exc).__name__)
                with self._lock:
                    if self._is_idle_expired_locked(time.monotonic()) or self._active_clients == 0:
                        self._stop_event.set()
                        break
                    self._status = "reconnecting"
                    self._reconnects += 1
                    self._last_error = type(exc).__name__
                if self._stop_event.wait(backoff):
                    break
                backoff = min(10.0, backoff * 1.8)

        with self._lock:
            self._status = "idle"
            self._fps_ema = 0.0
            self._latest_jpeg = None
            self._last_result = None
            self._last_ref_result = None
            self._ring_buffer.clear()
            self._overview_buffer.clear()
            self._last_roi_bgr = None
            self._last_full_bgr = None
            self._processor.reset()
            if self._ref_processor is not None:
                self._ref_processor.reset()
            self._frame_cond.notify_all()


class StreamManager:
    """Registry of StreamWorkers backed by AppConfig."""

    def __init__(self, app_config: AppConfig, config_path: Path | None = None) -> None:
        self.app_config = app_config
        self.config_path = config_path
        self._workers: dict[str, StreamWorker] = {
            name: StreamWorker(
                name,
                stream_cfg,
                jpeg_quality=app_config.server.jpeg_quality,
                max_output_width=app_config.server.max_output_width,
                idle_shutdown_seconds=app_config.server.idle_shutdown_seconds,
                stall_timeout_seconds=app_config.server.stall_timeout_seconds,
                max_clients=app_config.server.max_clients_per_stream,
            )
            for name, stream_cfg in app_config.streams.items()
        }

    def list_streams(self) -> list[dict[str, Any]]:
        result = []
        for name, worker in self._workers.items():
            cfg = worker.config
            result.append(
                {
                    "name": name,
                    "label": cfg.label or name,
                    "roi": cfg.roi.model_dump(),
                    "ref_roi": cfg.ref_roi.model_dump() if cfg.ref_roi is not None else None,
                    "filter": cfg.filter.model_dump(),
                }
            )
        return result

    def health_snapshot(self) -> dict[str, Any]:
        return {
            "service": "breath-vis",
            "status": "ok",
            "streams": {name: worker.health_snapshot() for name, worker in self._workers.items()},
        }

    def get_worker(self, name: str) -> StreamWorker | None:
        return self._workers.get(name)

    def save(self) -> Path:
        if self.config_path is None:
            raise RuntimeError("No config file path was provided; start with --config to save.")
        updated = self.app_config.model_copy(deep=True)
        for name, worker in self._workers.items():
            updated.streams[name] = worker.config
        save_config(updated, self.config_path)
        self.app_config = updated
        return self.config_path

    def shutdown(self) -> None:
        for worker in self._workers.values():
            worker.stop()
