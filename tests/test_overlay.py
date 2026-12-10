from __future__ import annotations

import numpy as np
import pytest

from breath_vis.config import DisplayMode, FilterConfig
from breath_vis.overlay import render_overlay
from breath_vis.processor import ProcessedFrame


@pytest.mark.parametrize("mode", ["phase", "magnitude", "amplified"])
def test_render_overlay_modes_modify_only_roi(mode: DisplayMode) -> None:
    frame = np.full((180, 240, 3), 64, dtype=np.uint8)
    band = np.zeros((20, 30), dtype=np.float32)
    band[4:10, 8:22] = 3.5
    band[11:17, 8:22] = -3.5

    result = ProcessedFrame(
        band=band,
        roi_pixels=(60, 40, 180, 120),
        signal=1.2,
        energy=1.5,
        band_p99=3.5,
        noise_sigma=0.1,
        coherence=0.8,
        motion_metric=0.4,
        gross_motion=False,
        bpm=24.0,
        bpm_confidence=0.85,
        dt=0.1,
    )
    cfg = FilterConfig(
        display_mode=mode,
        gain=25.0,
        noise_floor=0.2,
        alpha=0.7,
        show_roi_box=False,
        show_hud=False,
    )

    rendered = render_overlay(frame, result, cfg)
    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8

    # Outside ROI must remain untouched
    assert np.array_equal(rendered[:40, :, :], frame[:40, :, :])
    assert np.array_equal(rendered[120:, :, :], frame[120:, :, :])

    # Inside ROI must reflect overlay change
    roi_rendered = rendered[40:120, 60:180].astype(np.int16)
    roi_original = frame[40:120, 60:180].astype(np.int16)
    roi_diff = np.abs(roi_rendered - roi_original)
    assert int(roi_diff.max()) > 15


def test_render_overlay_with_hud_and_gross_motion() -> None:
    frame = np.full((240, 320, 3), 50, dtype=np.uint8)
    band = np.zeros((30, 40), dtype=np.float32)
    result = ProcessedFrame(
        band=band,
        roi_pixels=(40, 40, 280, 200),
        signal=0.0,
        energy=0.0,
        band_p99=0.5,
        noise_sigma=0.1,
        coherence=0.0,
        motion_metric=12.0,
        gross_motion=True,
        bpm=26.0,
        bpm_confidence=0.6,
        dt=0.1,
    )
    cfg = FilterConfig(show_roi_box=True, show_hud=True)
    waveform = [{"t": i * 0.1, "v": float(np.sin(i * 0.3))} for i in range(40)]

    rendered = render_overlay(frame, result, cfg, waveform=waveform)
    assert rendered.shape == frame.shape
    # Bottom HUD strip should be darkened / drawn over
    assert not np.array_equal(rendered[-40:, :, :], frame[-40:, :, :])


def test_auto_gain_lifts_subtle_low_contrast_signal() -> None:
    """Subtle ~0.6 luma band signal should produce strong visibility under auto_gain."""
    frame = np.full((180, 240, 3), 80, dtype=np.uint8)
    band = np.zeros((20, 30), dtype=np.float32)
    band[6:14, 10:20] = 0.65

    result = ProcessedFrame(
        band=band,
        roi_pixels=(40, 30, 200, 150),
        signal=0.2,
        energy=0.25,
        band_p99=0.65,
        noise_sigma=0.05,
        coherence=0.75,
        motion_metric=0.1,
        gross_motion=False,
        bpm=22.0,
        bpm_confidence=0.7,
        dt=0.1,
    )
    cfg_auto = FilterConfig(
        display_mode="phase",
        auto_gain=True,
        gain=35.0,
        noise_floor=0.08,
        alpha=0.60,
        show_roi_box=False,
    )
    cfg_manual = cfg_auto.model_copy(update={"auto_gain": False, "gain": 18.0})

    out_auto = render_overlay(frame, result, cfg_auto)
    out_manual = render_overlay(frame, result, cfg_manual)

    diff_auto = int(np.abs(out_auto.astype(np.int16) - frame.astype(np.int16)).max())
    diff_manual = int(np.abs(out_manual.astype(np.int16) - frame.astype(np.int16)).max())
    assert diff_auto > diff_manual
    assert diff_auto > 30


def test_auto_gain_suppresses_empty_crib_uniform_noise() -> None:
    """Empty-crib H.264 shimmer matching p90 noise_sigma should produce near-zero overlay glow."""
    rng = np.random.default_rng(11)
    frame = np.full((180, 240, 3), 100, dtype=np.uint8)
    band = rng.normal(0.0, 0.27, size=(40, 60)).astype(np.float32)
    sigma_p90 = float(np.percentile(np.abs(band), 90))

    result = ProcessedFrame(
        band=band,
        roi_pixels=(40, 30, 200, 150),
        signal=0.04,
        energy=float(np.sqrt(np.mean(band * band))),
        band_p99=float(np.percentile(np.abs(band), 99)),
        noise_sigma=sigma_p90,
        coherence=0.18,
        motion_metric=0.1,
        gross_motion=False,
        bpm=None,
        bpm_confidence=0.0,
        dt=0.1,
    )
    cfg = FilterConfig(
        display_mode="phase",
        auto_gain=True,
        gain=35.0,
        noise_floor=0.08,
        alpha=0.60,
        show_roi_box=False,
    )
    out = render_overlay(frame, result, cfg)
    roi_diff = np.abs(out[30:150, 40:200].astype(np.int16) - frame[30:150, 40:200].astype(np.int16))
    # Over 95% of empty-crib pixels should be completely untouched (zero glow)
    assert float(np.mean(roi_diff.max(axis=2) == 0)) > 0.95
