from __future__ import annotations

import cv2
import numpy as np

from .config import FilterConfig
from .processor import ProcessedFrame

# Night-friendly BGR palette for signed inhale/exhale phase glow:
# positive band -> cool teal/cyan, negative band -> warm amber/orange
_POS_COLOR_BGR = np.array([220.0, 210.0, 45.0], dtype=np.float32)  # teal/cyan
_NEG_COLOR_BGR = np.array([35.0, 155.0, 245.0], dtype=np.float32)  # warm amber


def render_overlay(
    frame_bgr: np.ndarray,
    result: ProcessedFrame,
    config: FilterConfig,
    *,
    waveform: list[dict[str, float]] | None = None,
    ref_roi_pixels: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Render the Eulerian luma overlay onto a copy of frame_bgr."""
    out = frame_bgr.copy()
    x0, y0, x1, y1 = result.roi_pixels
    roi_h = y1 - y0
    roi_w = x1 - x0

    if roi_w > 0 and roi_h > 0 and result.band.size > 0 and config.alpha > 0.0:
        band_up = cv2.resize(
            result.band,
            (roi_w, roi_h),
            interpolation=cv2.INTER_LINEAR,
        )

        # Deadzone suppression removes low-level IR/H.264 noise floor before nonlinear gain.
        # In auto_gain mode, adapt the deadzone to 2.2 * p90 background noise (floored at
        # max(noise_floor, 0.18)) so quiet empty corners stay clean while subtle chest folds
        # (~0.5-0.9 luma) still pop vividly.
        effective_floor = (
            max(config.noise_floor, 0.18, 2.2 * result.noise_sigma)
            if config.auto_gain
            else config.noise_floor
        )
        mag = np.abs(band_up)
        effective = np.maximum(0.0, mag - effective_floor)
        signed = np.sign(band_up) * effective

        roi_bgr = out[y0:y1, x0:x1].astype(np.float32)

        # In auto_gain mode, normalize by active signal above the deadzone (floored at 0.45
        # so empty-crib noise never scales up), while Gain acts as a live multiplier around 35.
        if config.auto_gain:
            active_p99 = max(0.0, result.band_p99 - effective_floor)
            scale_ref = max(0.45, active_p99, effective_floor * 1.3)
            norm_signed = (signed / scale_ref) * (config.gain / 35.0)
            norm_eff = (effective / scale_ref) * (config.gain / 35.0)
        else:
            norm_signed = (signed * config.gain) / 25.0
            norm_eff = (effective * config.gain) / 25.0

        if config.display_mode == "phase":
            # Soft tanh compression avoids harsh clipping on striped sleepwear / bands.
            scaled = np.tanh(norm_signed)
            pos = np.clip(scaled, 0.0, 1.0)[..., None]
            neg = np.clip(-scaled, 0.0, 1.0)[..., None]
            strength = np.clip(np.abs(scaled), 0.0, 1.0)[..., None] * config.alpha

            tint = pos * _POS_COLOR_BGR + neg * _NEG_COLOR_BGR
            # Normalize tint color direction where active, blend by strength.
            color_unit = np.where(
                scaled[..., None] >= 0.0,
                _POS_COLOR_BGR,
                _NEG_COLOR_BGR,
            )
            blended = roi_bgr * (1.0 - strength) + color_unit * strength
            # Subtle boost where tint is strong for visibility on dark IR cribs.
            blended = np.clip(blended + tint * (0.12 * config.alpha), 0.0, 255.0)
            out[y0:y1, x0:x1] = blended.astype(np.uint8)

        elif config.display_mode == "magnitude":
            norm_mag = np.tanh(norm_eff)
            heat_u8 = np.clip(norm_mag * 255.0, 0.0, 255.0).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO).astype(np.float32)
            weight = (norm_mag * config.alpha)[..., None]
            blended = roi_bgr * (1.0 - weight) + heat_bgr * weight
            out[y0:y1, x0:x1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)

        elif config.display_mode == "amplified":
            # Classic Eulerian video magnification: add amplified band directly to luma.
            delta = np.tanh(norm_signed * 0.65) * (90.0 * config.alpha)
            blended = np.clip(roi_bgr + delta[..., None], 0.0, 255.0)
            out[y0:y1, x0:x1] = blended.astype(np.uint8)

    if config.show_roi_box:
        box_color = (40, 150, 245) if result.gross_motion else (140, 165, 130)
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), box_color, 1, cv2.LINE_AA)
        if ref_roi_pixels is not None:
            rx0, ry0, rx1, ry1 = ref_roi_pixels
            cv2.rectangle(out, (rx0, ry0), (rx1 - 1, ry1 - 1), (155, 160, 175), 1, cv2.LINE_AA)
            cv2.putText(
                out,
                "REF",
                (rx0 + 4, max(16, ry0 + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (170, 175, 190),
                1,
                cv2.LINE_AA,
            )

    if result.gross_motion:
        cv2.putText(
            out,
            "GROSS MOTION (GATED)",
            (x0 + 8, max(24, y0 + 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 165, 250),
            2,
            cv2.LINE_AA,
        )

    if config.show_hud:
        _draw_compact_hud(out, result, waveform or [])

    return out


def _draw_compact_hud(
    frame_bgr: np.ndarray,
    result: ProcessedFrame,
    waveform: list[dict[str, float]],
) -> None:
    """Optional burned-in bottom strip (useful when consumed directly in Frigate/go2rtc)."""
    h, w = frame_bgr.shape[:2]
    strip_h = min(68, max(44, h // 10))
    y_top = h - strip_h

    overlay = frame_bgr[y_top:h, 0:w].astype(np.float32) * 0.35
    frame_bgr[y_top:h, 0:w] = overlay.astype(np.uint8)

    label = (
        f"Est: {result.bpm:.0f} BPM (exp)"
        if result.bpm is not None
        else "Est: -- BPM"
    )
    cv2.putText(
        frame_bgr,
        label,
        (12, y_top + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 225, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame_bgr,
        "Visual aid only",
        (12, y_top + strip_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (150, 155, 165),
        1,
        cv2.LINE_AA,
    )

    if len(waveform) >= 2:
        plot_x0 = min(w - 40, 195)
        plot_x1 = w - 12
        plot_w = plot_x1 - plot_x0
        if plot_w > 30:
            vals = np.array([p["v"] for p in waveform[-160:]], dtype=np.float32)
            scale = max(0.5, float(np.percentile(np.abs(vals), 95)) * 1.4)
            mid_y = y_top + strip_h // 2
            amp_y = (strip_h // 2) - 6
            xs = np.linspace(plot_x0, plot_x1, len(vals)).astype(np.int32)
            ys = np.clip(mid_y - (vals / scale) * amp_y, y_top + 4, h - 4).astype(np.int32)
            pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
            cv2.polylines(frame_bgr, [pts], False, (215, 205, 65), 1, cv2.LINE_AA)
