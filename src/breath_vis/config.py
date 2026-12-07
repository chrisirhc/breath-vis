from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DisplayMode = Literal["phase", "magnitude", "amplified"]


class RoiConfig(BaseModel):
    """Normalized region of interest in [0, 1] frame coordinates."""

    x: float = Field(default=0.0, ge=0.0, lt=1.0)
    y: float = Field(default=0.0, ge=0.0, lt=1.0)
    w: float = Field(default=1.0, gt=0.02, le=1.0)
    h: float = Field(default=1.0, gt=0.02, le=1.0)

    @model_validator(mode="after")
    def _clamp_bounds(self) -> RoiConfig:
        if self.x + self.w > 1.0:
            self.w = max(0.05, 1.0 - self.x)
        if self.y + self.h > 1.0:
            self.h = max(0.05, 1.0 - self.y)
        return self

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Return (x0, y0, x1, y1) pixel bounds clamped inside (width, height)."""
        x0 = max(0, min(width - 16, int(round(self.x * width))))
        y0 = max(0, min(height - 16, int(round(self.y * height))))
        x1 = max(x0 + 16, min(width, int(round((self.x + self.w) * width))))
        y1 = max(y0 + 16, min(height, int(round((self.y + self.h) * height))))
        return x0, y0, x1, y1


class FilterConfig(BaseModel):
    """Parameters controlling the Eulerian luma bandpass filter and overlay."""

    pyramid_level: int = Field(default=1, ge=0, le=4)
    low_hz: float = Field(default=0.20, ge=0.05, le=2.0)
    high_hz: float = Field(default=0.75, ge=0.20, le=4.5)
    gain: float = Field(default=35.0, ge=1.0, le=120.0)
    auto_gain: bool = Field(default=True)
    noise_floor: float = Field(default=0.08, ge=0.0, le=10.0)
    alpha: float = Field(default=0.60, ge=0.0, le=1.0)
    gross_motion_threshold: float = Field(default=6.5, ge=1.0, le=50.0)
    keyframe_damp: float = Field(default=0.0, ge=0.0, le=1.0)
    spatial_blur_ksize: int = Field(default=5, ge=1, le=31)
    display_mode: DisplayMode = Field(default="phase")
    show_roi_box: bool = Field(default=True)
    show_hud: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_band_and_kernel(self) -> FilterConfig:
        if self.high_hz <= self.low_hz + 0.05:
            self.high_hz = round(min(4.5, self.low_hz + 0.15), 3)
        if self.spatial_blur_ksize % 2 == 0:
            self.spatial_blur_ksize += 1
        return self


class StreamConfig(BaseModel):
    """Configuration for a single RTSP, file, or synthetic video stream."""

    url: str
    label: str | None = None
    loop: bool = True
    realtime: bool = True
    roi: RoiConfig = Field(default_factory=RoiConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)


class StreamUpdate(BaseModel):
    """Partial runtime update for a stream's ROI or filter parameters."""

    roi: RoiConfig | None = None
    filter: FilterConfig | None = None


class ServerConfig(BaseModel):
    """HTTP server and streaming behavior settings."""

    host: str = "127.0.0.1"
    port: int = Field(default=8092, ge=1, le=65535)
    jpeg_quality: int = Field(default=80, ge=30, le=98)
    idle_shutdown_seconds: float = Field(default=30.0, ge=2.0, le=3600.0)


class AppConfig(BaseModel):
    """Top-level application configuration."""

    server: ServerConfig = Field(default_factory=ServerConfig)
    streams: dict[str, StreamConfig] = Field(default_factory=dict)

    @classmethod
    def default_demo(cls) -> AppConfig:
        return cls(
            streams={
                "synthetic": StreamConfig(
                    url="synthetic://breathing?bpm=24&fps=10",
                    label="Synthetic Demo (24 BPM)",
                    roi=RoiConfig(x=0.25, y=0.20, w=0.50, h=0.60),
                )
            }
        )


def load_config(path: Path | None) -> AppConfig:
    """Load YAML configuration from disk, or return the built-in synthetic demo config."""
    if path is None:
        return AppConfig.default_demo()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(data)


def save_config(config: AppConfig, path: Path) -> None:
    """Persist configuration to YAML."""
    payload = config.model_dump(mode="json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
