from __future__ import annotations

import base64
import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .config import FilterConfig, RoiConfig
from .overlay import render_overlay
from .processor import EulerianLumaProcessor, ProcessedFrame

MAX_BUFFER_WIDTH = 640
OVERVIEW_SIZE = (320, 180)
FROZEN_CLIP_TTL_SECONDS = 600.0


@dataclass(slots=True)
class OverviewSample:
    """One downscaled full-frame luma sample for RAM-only Motion-Guided Auto-ROI."""

    luma_u8: np.ndarray
    global_median: float
    timestamp: float
    is_keyframe: bool


@dataclass(slots=True)
class BufferedSample:
    """One in-memory cropped ROI luma frame for zero-disk 20s replay tuning."""

    roi_u8: np.ndarray
    global_median: float
    timestamp: float
    is_keyframe: bool
    ref_u8: np.ndarray | None = None


@dataclass(slots=True)
class FrozenClip:
    """In-memory snapshot of up to ~20s of ROI frames for instant replay."""

    samples: list[BufferedSample]
    preview_bgr: np.ndarray
    roi: RoiConfig
    ref_roi: RoiConfig | None
    created_monotonic: float
    full_frame_bgr: np.ndarray | None = None
    replay_results: list[ProcessedFrame] | None = field(default=None, repr=False)
    replay_config: FilterConfig | None = None
    replay_rev: int = 0

    @property
    def duration_s(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        return round(max(0.0, self.samples[-1].timestamp - self.samples[0].timestamp), 2)


def downscale_patch_if_large(patch_u8: np.ndarray, max_width: int = MAX_BUFFER_WIDTH) -> np.ndarray:
    """Keep tight chest ROIs 1:1 while bounding full-frame ring-buffer RAM."""
    h, w = patch_u8.shape[:2]
    if w <= max_width:
        return patch_u8.copy()
    scale = max_width / float(w)
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(patch_u8, (max_width, new_h), interpolation=cv2.INTER_AREA)


def replay_clip(
    clip: FrozenClip,
    config: FilterConfig,
    *,
    include_preview: bool = True,
    store_for_playback: bool = False,
) -> dict[str, Any]:
    """Re-run EulerianLumaProcessor over a frozen in-memory clip in ~100ms."""
    if len(clip.samples) < 2:
        raise ValueError("Frozen clip has fewer than 2 frames")

    proc = EulerianLumaProcessor(roi=clip.roi, config=config)
    has_ref = clip.ref_roi is not None and all(s.ref_u8 is not None for s in clip.samples)
    ref_proc = EulerianLumaProcessor(roi=clip.ref_roi, config=config) if has_ref else None

    t0 = clip.samples[0].timestamp
    last_res: ProcessedFrame | None = None
    peak_res: ProcessedFrame | None = None
    peak_energy = -1.0
    all_results: list[ProcessedFrame] | None = [] if store_for_playback else None

    post_warmup_ticks = 0
    valid_bpms: list[float] = []
    energies: list[float] = []

    ref_energies: list[float] = []
    ref_p99s: list[float] = []
    ref_false_bpms = 0
    last_ref_res: ProcessedFrame | None = None
    peak_ref_res: ProcessedFrame | None = None
    peak_ref_energy = -1.0
    last_ref_u8: np.ndarray | None = None

    for idx, sample in enumerate(clip.samples):
        res = proc.process_patch(
            sample.roi_u8,
            sample.global_median,
            sample.timestamp,
            is_keyframe=sample.is_keyframe,
        )
        if all_results is not None:
            all_results.append(res)
        last_res = res
        elapsed = sample.timestamp - t0
        if elapsed >= 3.0:
            energies.append(res.energy)
            if not res.gross_motion and res.energy > peak_energy:
                peak_energy = res.energy
                peak_res = res
        if elapsed >= 10.0 and idx % 5 == 0:
            post_warmup_ticks += 1
            if res.bpm is not None:
                valid_bpms.append(res.bpm)

        if ref_proc is not None and sample.ref_u8 is not None:
            r_ref = ref_proc.process_patch(
                sample.ref_u8,
                sample.global_median,
                sample.timestamp,
                is_keyframe=sample.is_keyframe,
            )
            last_ref_res = r_ref
            last_ref_u8 = sample.ref_u8
            if elapsed >= 3.0:
                ref_energies.append(r_ref.energy)
                ref_p99s.append(r_ref.band_p99)
                if not r_ref.gross_motion and r_ref.energy > peak_ref_energy:
                    peak_ref_energy = r_ref.energy
                    peak_ref_res = r_ref
            if elapsed >= 10.0 and idx % 5 == 0 and r_ref.bpm is not None:
                ref_false_bpms += 1

    assert last_res is not None
    if store_for_playback and all_results is not None:
        clip.replay_results = all_results
        clip.replay_config = config.model_copy(deep=True)
        clip.replay_rev += 1

    render_res = peak_res or last_res
    preview_bgr = clip.preview_bgr
    ph, pw = preview_bgr.shape[:2]
    render_frame = ProcessedFrame(
        band=render_res.band,
        roi_pixels=(0, 0, pw, ph),
        signal=render_res.signal,
        energy=render_res.energy,
        band_p99=last_res.band_p99,
        noise_sigma=last_res.noise_sigma,
        coherence=last_res.coherence,
        motion_metric=render_res.motion_metric,
        gross_motion=render_res.gross_motion,
        bpm=last_res.bpm,
        bpm_confidence=last_res.bpm_confidence,
        dt=render_res.dt,
        diagnostics=last_res.diagnostics,
    )
    rendered = render_overlay(
        preview_bgr,
        render_frame,
        config.model_copy(update={"show_roi_box": False, "show_hud": False}),
    )
    diff = np.abs(rendered.astype(np.int16) - preview_bgr.astype(np.int16)).max(axis=2)
    lit_pct = round(float(np.mean(diff > 10)) * 100.0, 1)

    preview_b64: str | None = None
    if include_preview:
        out_img = rendered
        if out_img.shape[1] > 480:
            scale = 480.0 / float(out_img.shape[1])
            out_img = cv2.resize(
                out_img,
                (480, max(16, int(round(out_img.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if ok:
            preview_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    bpm_lock_pct = (
        round((len(valid_bpms) / float(post_warmup_ticks)) * 100.0, 1)
        if post_warmup_ticks > 0
        else 0.0
    )
    bpm_std = round(float(np.std(valid_bpms)), 2) if len(valid_bpms) >= 2 else 0.0
    mean_energy = float(np.mean(energies)) if energies else last_res.energy

    ref_stats: dict[str, Any] | None = None
    if last_ref_res is not None:
        ref_e = float(np.mean(ref_energies)) if ref_energies else last_ref_res.energy
        ref_p99 = float(np.mean(ref_p99s)) if ref_p99s else last_ref_res.band_p99
        ref_lit_pct = 0.0
        if last_ref_u8 is not None:
            ref_render_src = peak_ref_res or last_ref_res
            ref_bgr = cv2.cvtColor(last_ref_u8, cv2.COLOR_GRAY2BGR)
            rh, rw = ref_bgr.shape[:2]
            ref_frame = ProcessedFrame(
                band=ref_render_src.band,
                roi_pixels=(0, 0, rw, rh),
                signal=ref_render_src.signal,
                energy=ref_render_src.energy,
                band_p99=last_ref_res.band_p99,
                noise_sigma=last_ref_res.noise_sigma,
                coherence=last_ref_res.coherence,
                motion_metric=ref_render_src.motion_metric,
                gross_motion=ref_render_src.gross_motion,
                bpm=last_ref_res.bpm,
                bpm_confidence=last_ref_res.bpm_confidence,
                dt=ref_render_src.dt,
                diagnostics=last_ref_res.diagnostics,
            )
            ref_rendered = render_overlay(
                ref_bgr,
                ref_frame,
                config.model_copy(update={"show_roi_box": False, "show_hud": False}),
            )
            ref_diff = np.abs(ref_rendered.astype(np.int16) - ref_bgr.astype(np.int16)).max(axis=2)
            ref_lit_pct = round(float(np.mean(ref_diff > 10)) * 100.0, 1)
        ref_stats = {
            "energy": round(ref_e, 4),
            "band_p99": round(ref_p99, 4),
            "bpm": last_ref_res.bpm,
            "false_bpm_ticks": ref_false_bpms,
            "lit_pct": ref_lit_pct,
            "ratio_energy": round(mean_energy / (ref_e + 1e-6), 2),
            "ratio_p99": round(last_res.band_p99 / (ref_p99 + 1e-6), 2),
        }

    return {
        "frames": len(clip.samples),
        "duration_s": clip.duration_s,
        "bpm": last_res.bpm,
        "bpm_confidence": last_res.bpm_confidence,
        "bpm_lock_pct": bpm_lock_pct,
        "bpm_std": bpm_std,
        "energy": round(mean_energy, 4),
        "band_p99": round(last_res.band_p99, 4),
        "noise_sigma": round(last_res.noise_sigma, 4),
        "coherence": last_res.coherence,
        "lit_pct": lit_pct,
        "diagnostics": last_res.diagnostics.to_dict(),
        "waveform": proc.get_waveform(max_points=240),
        "ref_stats": ref_stats,
        "preview_jpeg_b64": preview_b64,
    }


def _extract_gate_value(diagnostics: dict[str, Any], gate_id: str, default: float = 0.0) -> float:
    for gate in diagnostics.get("gates", []):
        if gate.get("id") == gate_id:
            try:
                return float(gate["value"])
            except (TypeError, ValueError):
                return default
    return default


def _score_replay(res: dict[str, Any]) -> float:
    diag = res["diagnostics"]
    snr = _extract_gate_value(diag, "snr", 0.0)
    lobe = _extract_gate_value(diag, "lobe_purity", 0.0)
    sub = _extract_gate_value(diag, "sub_drift", 1.0)
    lit = float(res["lit_pct"])
    ref = res.get("ref_stats")
    has_lock = float(res["bpm_lock_pct"]) > 0.0

    score = 0.0
    if has_lock:
        score += 55.0 * (res["bpm_lock_pct"] / 100.0)
        score -= min(20.0, 2.5 * res["bpm_std"])
        score += 10.0 * min(3.0, math.log10(max(1.0, snr + 1.0)))
        score += 20.0 * lobe
        if sub > 0.45:
            score -= 12.0
        if 2.0 <= lit <= 35.0:
            score += 8.0
        elif lit > 60.0:
            score -= 10.0

        if ref is not None:
            if ref["false_bpm_ticks"] > 0:
                score -= 60.0
            score += 10.0 * min(3.0, max(-1.0, ref["ratio_p99"] - 1.0))
            ref_lit = float(ref.get("lit_pct", 0.0))
            if ref_lit <= 1.5:
                score += 6.0
            else:
                score -= min(25.0, (ref_lit - 1.5) * 1.2)
    else:
        # Quiet / empty scene (no periodic breathing locked): prefer presets that
        # suppress residual shimmer rather than rewarding empty-scene glow.
        score -= min(30.0, lit * 1.5)
        score -= min(10.0, float(res.get("band_p99", 0.0)) * 4.0)
        if ref is not None:
            if ref["false_bpm_ticks"] > 0:
                score -= 60.0
            ref_lit = float(ref.get("lit_pct", 0.0))
            score -= min(20.0, ref_lit * 1.2)

    return round(score, 1)


def _format_candidate_result(
    label: str,
    cfg: FilterConfig,
    rep: dict[str, Any],
) -> dict[str, Any]:
    diag = rep["diagnostics"]
    return {
        "label": label,
        "score": _score_replay(rep),
        "bpm": rep["bpm"],
        "candidate_bpm": diag.get("candidate_bpm"),
        "bpm_lock_pct": rep["bpm_lock_pct"],
        "bpm_std": rep["bpm_std"],
        "snr": _extract_gate_value(diag, "snr", 0.0),
        "lobe_purity": _extract_gate_value(diag, "lobe_purity", 0.0),
        "lit_pct": rep["lit_pct"],
        "reject_reason": diag.get("reject_reason"),
        "ref_stats": rep["ref_stats"],
        "filter": cfg.model_dump(mode="json"),
    }


def autotune_clip(
    clip: FrozenClip,
    base_config: FilterConfig,
) -> list[dict[str, Any]]:
    """Evaluate a bounded grid of filter presets on the frozen 20s clip and rank them."""
    patch_w = clip.samples[0].roi_u8.shape[1]
    pyr_levels = [0, 1] if patch_w <= 300 else [0, 1, 2]
    base_floor = round(base_config.noise_floor, 2)
    base_lvl = base_config.pyramid_level

    # Evaluate Current first so noise_floor candidates can calibrate from measured p99/Ref.
    base_rep = replay_clip(clip, base_config, include_preview=False)
    results: list[dict[str, Any]] = [_format_candidate_result("Current", base_config, base_rep)]

    def _spec_key(
        lvl: int, lo: float, hi: float, blur: int, damp: float, floor: float
    ) -> tuple[Any, ...]:
        return (lvl, round(lo, 2), round(hi, 2), blur, round(damp, 2), round(floor, 2))

    seen: set[tuple[Any, ...]] = {
        _spec_key(
            base_config.pyramid_level,
            base_config.low_hz,
            base_config.high_hz,
            base_config.spatial_blur_ksize,
            base_config.keyframe_damp,
            base_config.noise_floor,
        )
    }

    grid_specs: list[tuple[int, float, float, int, float, float]] = []
    for lvl in pyr_levels:
        grid_specs.append((lvl, 0.20, 0.75, 5, 0.0, base_floor))
        grid_specs.append((lvl, 0.20, 0.85, 5, 0.0, base_floor))
        grid_specs.append((lvl, 0.22, 0.85, 3, 0.0, base_floor))
        grid_specs.append((lvl, 0.22, 0.85, 7, 0.0, base_floor))

    # Keyframe-damped variants for streams where 1.0 Hz H.264 I-frame shimmer dominates.
    grid_specs.append((base_lvl, 0.20, 0.85, 5, 0.45, base_floor))
    grid_specs.append((base_lvl, 0.20, 0.85, 5, 0.75, base_floor))
    grid_specs.append((pyr_levels[0], 0.20, 0.75, 5, 0.50, base_floor))

    # Noise-floor suppression variants calibrated from the frozen clip (and Ref Box if set).
    base_ref = base_rep.get("ref_stats")
    if base_ref is not None:
        ref_p99 = float(base_ref.get("band_p99", 0.0))
        if ref_p99 > base_floor + 0.05:
            ref_floor = min(1.80, round(ref_p99 * 1.10, 2))
            grid_specs.append(
                (
                    base_lvl,
                    base_config.low_hz,
                    base_config.high_hz,
                    base_config.spatial_blur_ksize,
                    0.0,
                    ref_floor,
                )
            )
            damped_ref_floor = min(1.80, max(base_floor, round(ref_p99 * 0.85, 2)))
            grid_specs.append((base_lvl, 0.20, 0.85, 5, 0.50, damped_ref_floor))

    cur_p99 = float(base_rep.get("band_p99", 0.0))
    quiet_floor = min(1.60, max(0.55, round(cur_p99 * 0.95, 2)))
    grid_specs.append((base_lvl, 0.20, 0.85, 5, 0.50, max(base_floor, 0.45)))
    grid_specs.append((base_lvl, 0.20, 0.85, 5, 0.75, max(base_floor, quiet_floor)))

    candidates: list[tuple[str, FilterConfig]] = []
    for lvl, lo, hi, blur, damp, floor in grid_specs:
        key = _spec_key(lvl, lo, hi, blur, damp, floor)
        if key in seen:
            continue
        seen.add(key)
        cfg = base_config.model_copy(
            update={
                "pyramid_level": lvl,
                "low_hz": lo,
                "high_hz": hi,
                "spatial_blur_ksize": blur,
                "keyframe_damp": damp,
                "noise_floor": floor,
            }
        )
        damp_tag = f" damp={damp:.2f}" if damp > 0 else ""
        floor_tag = f" floor={floor:.2f}" if abs(floor - base_floor) >= 0.03 else ""
        label = f"L{lvl} {lo:.2f}-{hi:.2f}Hz b{blur}{damp_tag}{floor_tag}"
        candidates.append((label, cfg))

    for label, cfg in candidates:
        rep = replay_clip(clip, cfg, include_preview=False)
        results.append(_format_candidate_result(label, cfg, rep))

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:6]


def render_frozen_playback_frame(
    clip: FrozenClip,
    index: int,
    *,
    jpeg_quality: int = 80,
) -> bytes | None:
    """Render frame `index` of the frozen 20s clip with its latest replayed overlay."""
    results = clip.replay_results
    cfg = clip.replay_config
    if not results or cfg is None or not clip.samples:
        return None

    idx = index % len(results)
    sample = clip.samples[idx]
    res = results[idx]

    if clip.full_frame_bgr is not None:
        canvas = clip.full_frame_bgr.copy()
        fh, fw = canvas.shape[:2]
        roi_pixels = clip.roi.to_pixels(fw, fh)
        ref_pixels = clip.ref_roi.to_pixels(fw, fh) if clip.ref_roi is not None else None
    else:
        canvas = clip.preview_bgr.copy()
        fh, fw = canvas.shape[:2]
        roi_pixels = (0, 0, fw, fh)
        ref_pixels = None

    x0, y0, x1, y1 = roi_pixels
    rw, rh = x1 - x0, y1 - y0
    if rw > 0 and rh > 0:
        roi_bgr = cv2.cvtColor(sample.roi_u8, cv2.COLOR_GRAY2BGR)
        if roi_bgr.shape[1] != rw or roi_bgr.shape[0] != rh:
            roi_bgr = cv2.resize(roi_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas[y0:y1, x0:x1] = roi_bgr

    frame_res = ProcessedFrame(
        band=res.band,
        roi_pixels=roi_pixels,
        signal=res.signal,
        energy=res.energy,
        band_p99=res.band_p99,
        noise_sigma=res.noise_sigma,
        coherence=res.coherence,
        motion_metric=res.motion_metric,
        gross_motion=res.gross_motion,
        bpm=res.bpm,
        bpm_confidence=res.bpm_confidence,
        dt=res.dt,
        diagnostics=res.diagnostics,
    )
    rendered = render_overlay(
        canvas,
        frame_res,
        cfg.model_copy(update={"show_hud": False}),
        ref_roi_pixels=ref_pixels,
    )

    rel_s = max(0.0, sample.timestamp - clip.samples[0].timestamp)
    badge = f"FROZEN REPLAY {rel_s:04.1f}s / {clip.duration_s:04.1f}s"
    cv2.rectangle(rendered, (10, 10), (268, 34), (16, 20, 28), -1)
    cv2.rectangle(rendered, (10, 10), (268, 34), (45, 155, 245), 1)
    cv2.putText(
        rendered,
        badge,
        (18, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (90, 195, 250),
        1,
        cv2.LINE_AA,
    )

    ok, encoded = cv2.imencode(
        ".jpg",
        rendered,
        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
    )
    return encoded.tobytes() if ok else None


def make_overview_luma(luma_u8: np.ndarray) -> np.ndarray:
    """Downscale a full luma frame to 320x180 via area averaging for Auto-ROI."""
    w, h = OVERVIEW_SIZE
    if luma_u8.shape[1] == w and luma_u8.shape[0] == h:
        return luma_u8.copy()
    return cv2.resize(luma_u8, (w, h), interpolation=cv2.INTER_AREA)


def _select_quiet_ref_roi(
    cell_rms: np.ndarray,
    roi: RoiConfig,
    *,
    mx: int,
    my: int,
) -> RoiConfig | None:
    gh, gw = cell_rms.shape
    ref_w = max(5, int(round(gw * 0.10)))
    ref_h = max(4, int(round(gh * 0.12)))
    excl = np.zeros((gh, gw), dtype=bool)
    ex0 = max(0, int(roi.x * gw) - 4)
    ex1 = min(gw, int((roi.x + roi.w) * gw) + 4)
    ey0 = max(0, int(roi.y * gh) - 4)
    ey1 = min(gh, int((roi.y + roi.h) * gh) + 4)
    excl[ey0:ey1, ex0:ex1] = True

    best_ref: RoiConfig | None = None
    best_e = float("inf")
    for ry in range(my, gh - my - ref_h + 1, 2):
        for rx in range(mx, gw - mx - ref_w + 1, 2):
            if np.any(excl[ry : ry + ref_h, rx : rx + ref_w]):
                continue
            energy = float(np.mean(cell_rms[ry : ry + ref_h, rx : rx + ref_w]))
            if energy < best_e:
                best_e = energy
                best_ref = RoiConfig(
                    x=round(rx / gw, 4),
                    y=round(ry / gh, 4),
                    w=round(ref_w / gw, 4),
                    h=round(ref_h / gh, 4),
                )
    return best_ref


def detect_breathing_roi(
    samples: list[OverviewSample],
    config: FilterConfig,
    *,
    search_roi: RoiConfig | None = None,
) -> dict[str, Any]:
    """Locate a localized periodic breathing region and quiet Ref Box via pure DSP."""
    t_start = time.perf_counter()
    if len(samples) < 50:
        return {
            "found": False,
            "roi": None,
            "ref_roi": None,
            "bpm": None,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "reason": "Need at least ~10s of live video buffered first",
        }

    ts = np.asarray([s.timestamp for s in samples], dtype=np.float64)
    span = float(ts[-1] - ts[0])
    if span < 10.0:
        return {
            "found": False,
            "roi": None,
            "ref_roi": None,
            "bpm": None,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "reason": f"Need at least 10s buffered (currently {span:.1f}s)",
        }

    gw, gh = 80, 45
    small = np.stack(
        [
            cv2.resize(s.luma_u8, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32)
            for s in samples
        ],
        axis=0,
    )
    gmed = np.asarray([s.global_median for s in samples], dtype=np.float32)[:, None, None]
    centered = small - gmed

    n_frames = centered.shape[0]
    ema_low = centered[0].copy()
    ema_high = centered[0].copy()
    ema_hp2 = np.zeros_like(ema_low)
    prev = centered[0].copy()
    gross_hold = 0.0
    band_seq = np.zeros((n_frames, gh, gw), dtype=np.float32)
    t0 = ts[0]

    for i in range(1, n_frames):
        dt = float(np.clip(ts[i] - ts[i - 1], 0.01, 0.5))
        cur = centered[i]
        step = np.abs(cur - prev)
        motion = float(np.percentile(step, 90))
        if samples[i].is_keyframe and config.keyframe_damp > 0.0:
            delta = (cur - prev) * config.keyframe_damp
            ema_low += delta
            ema_high += delta
        if motion > config.gross_motion_threshold:
            gross_hold = 0.6
            ema_low += 0.65 * (cur - ema_low)
            ema_high += 0.65 * (cur - ema_high)
            ema_hp2 *= 0.2
            band = np.zeros_like(ema_low)
        elif gross_hold > 0.0:
            gross_hold = max(0.0, gross_hold - dt)
            ema_low += 0.45 * (cur - ema_low)
            ema_high += 0.45 * (cur - ema_high)
            ema_hp2 *= 0.4
            band = np.zeros_like(ema_low)
        else:
            a_low = 1.0 - math.exp(-2.0 * math.pi * config.low_hz * dt)
            a_high = 1.0 - math.exp(-2.0 * math.pi * config.high_hz * dt)
            ema_low += a_low * (cur - ema_low)
            ema_high += a_high * (cur - ema_high)
            raw_b = ema_high - ema_low
            ema_hp2 += a_low * (raw_b - ema_hp2)
            band = cv2.GaussianBlur(raw_b - ema_hp2, (3, 3), 0)
        prev = cur
        band_seq[i] = band

    valid_mask = (ts - t0) >= 2.0
    ts_v = ts[valid_mask]
    bv = band_seq[valid_mask]
    span_v = float(ts_v[-1] - ts_v[0]) if len(ts_v) >= 2 else 0.0
    if len(ts_v) < 40 or span_v < 8.0:
        return {
            "found": False,
            "roi": None,
            "ref_roi": None,
            "bpm": None,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "reason": "Need at least ~10s of steady video after warmup",
        }

    fs = 10.0
    n_s = int(round(span_v * fs))
    ut = np.linspace(ts_v[0], ts_v[-1], n_s)
    idx_hi = np.clip(np.searchsorted(ts_v, ut, side="right"), 1, len(ts_v) - 1)
    idx_lo = idx_hi - 1
    denom = np.maximum(ts_v[idx_hi] - ts_v[idx_lo], 1e-9)
    frac = ((ut - ts_v[idx_lo]) / denom).astype(np.float32)[:, None, None]
    resamp = bv[idx_lo] * (1.0 - frac) + bv[idx_hi] * frac
    resamp -= np.mean(resamp, axis=0, keepdims=True)

    cell_rms = np.sqrt(np.mean(resamp * resamp, axis=0))
    win = np.hanning(n_s).astype(np.float32)[:, None, None]
    raw_spec = np.abs(np.fft.rfft(resamp * win, axis=0)) ** 2
    freqs = np.fft.rfftfreq(n_s, d=1.0 / fs)

    dt_nom = float(np.clip(np.median(np.diff(ts_v)), 0.01, 0.5))
    a_low = 1.0 - math.exp(-2.0 * math.pi * config.low_hz * dt_nom)
    a_high = 1.0 - math.exp(-2.0 * math.pi * config.high_hz * dt_nom)
    z_inv = np.exp(-2j * np.pi * freqs * dt_nom)
    h_low = a_low / (1.0 - (1.0 - a_low) * z_inv)
    h_high = a_high / (1.0 - (1.0 - a_high) * z_inv)
    h_pow = np.abs((h_high - h_low) * (1.0 - h_low)) ** 2
    h_pow = np.maximum(h_pow, max(1e-6, float(np.max(h_pow)) * 1e-3)).astype(np.float32)
    w_spec = raw_spec / h_pow[:, None, None]

    band_idx = np.where((freqs >= config.low_hz) & (freqs <= config.high_hz))[0]
    if band_idx.size < 3:
        return {
            "found": False,
            "roi": None,
            "ref_roi": None,
            "bpm": None,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "reason": "Bandpass range too narrow for spectral search",
        }

    band_spec = w_spec[band_idx]
    pk_idx = band_idx[np.argmax(band_spec, axis=0)]
    yy, xx = np.mgrid[0:gh, 0:gw]
    pk_pow = w_spec[pk_idx, yy, xx]
    pk_freq = freqs[pk_idx]

    prev_pow = w_spec[np.maximum(0, pk_idx - 1), yy, xx]
    next_pow = w_spec[np.minimum(len(freqs) - 1, pk_idx + 1), yy, xx]
    is_local = (pk_idx > 0) & (pk_idx < len(freqs) - 1) & (pk_pow > prev_pow) & (pk_pow > next_pow)

    sub_m = (freqs >= 0.05) & (freqs < config.low_hz)
    sub_max = (
        np.max(w_spec[sub_m], axis=0) if np.any(sub_m) else np.zeros((gh, gw), dtype=np.float32)
    )
    sub_ratio = sub_max / (pk_pow + 1e-12)

    snr_hi = (
        min(max(config.high_hz + 0.10, 0.85), 0.92)
        if config.high_hz <= 0.95
        else min(config.high_hz, 2.0)
    )
    near_idx = np.where((freqs >= 0.10) & (freqs <= snr_hi))[0]
    near_floor = np.percentile(w_spec[near_idx], 40, axis=0)
    snr = pk_pow / (near_floor + 1e-12)

    lobe_lo = np.maximum(int(band_idx[0]), pk_idx - 1)
    lobe_hi = np.minimum(int(band_idx[-1]), pk_idx + 1)
    lobe_pow = w_spec[lobe_lo, yy, xx] + pk_pow + w_spec[lobe_hi, yy, xx]
    lobe_pow -= np.where(lobe_lo == pk_idx, pk_pow, 0.0)
    lobe_pow -= np.where(lobe_hi == pk_idx, pk_pow, 0.0)
    purity = lobe_pow / (np.sum(band_spec, axis=0) + 1e-12)

    mx, my = max(2, int(round(gw * 0.05))), max(2, int(round(gh * 0.05)))
    search_mask = np.zeros((gh, gw), dtype=bool)
    if search_roi is not None:
        sx0 = max(mx, int(round(search_roi.x * gw)))
        sy0 = max(my, int(round(search_roi.y * gh)))
        sx1 = min(gw - mx, int(round((search_roi.x + search_roi.w) * gw)))
        sy1 = min(gh - my, int(round((search_roi.y + search_roi.h) * gh)))
        if sx1 > sx0 + 2 and sy1 > sy0 + 2:
            search_mask[sy0:sy1, sx0:sx1] = True
    if not np.any(search_mask):
        search_mask[my : gh - my, mx : gw - mx] = True

    bg_rms = float(np.median(cell_rms[search_mask]))
    rms_floor = max(0.04, bg_rms * 1.25)
    active = (
        search_mask
        & is_local
        & (sub_ratio <= 0.45)
        & (snr >= 10.0)
        & (purity >= 0.35)
        & (cell_rms >= rms_floor)
    )

    score_map = np.where(active, cell_rms * np.log1p(np.minimum(snr, 500.0)), 0.0).astype(
        np.float32
    )
    smooth = cv2.GaussianBlur(score_map, (5, 5), 0)

    if int(np.sum(active)) < 3 or float(np.max(smooth)) <= 1e-4:
        return {
            "found": False,
            "roi": None,
            "ref_roi": None,
            "bpm": None,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "reason": "No localized breathing signal detected (scene looks empty or quiet)",
        }

    # Evaluate up to 3 distinct spatial hotspots with the real EulerianLumaProcessor.
    work_smooth = smooth.copy()
    val_cfg = config.model_copy(update={"pyramid_level": 0})
    best_result: dict[str, Any] | None = None
    best_rank = -1.0

    for _ in range(3):
        peak_val = float(np.max(work_smooth))
        if peak_val <= 1e-4:
            break
        by, bx = np.unravel_index(int(np.argmax(work_smooth)), work_smooth.shape)
        # Non-maximum suppression around this hotspot for subsequent iterations.
        work_smooth[max(0, by - 5) : min(gh, by + 6), max(0, bx - 8) : min(gw, bx + 9)] = 0.0

        dom_freq = float(pk_freq[by, bx])
        local_score_max = float(
            np.max(score_map[max(0, by - 4) : min(gh, by + 5), max(0, bx - 6) : min(gw, bx + 7)])
        )
        if local_score_max <= 1e-4:
            continue
        freq_match = (
            active
            & (np.abs(pk_freq - dom_freq) <= 0.10)
            & (score_map >= 0.35 * local_score_max)
        )
        _, labels = cv2.connectedComponents(freq_match.astype(np.uint8))
        target_lbl = int(labels[by, bx])
        if target_lbl == 0:
            ys, xs = np.where(freq_match)
            if len(xs) == 0:
                continue
            nearest = int(np.argmin((ys - by) ** 2 + (xs - bx) ** 2))
            if (ys[nearest] - by) ** 2 + (xs[nearest] - bx) ** 2 > 36:
                continue
            target_lbl = int(labels[ys[nearest], xs[nearest]])

        comp = labels == target_lbl
        ys, xs = np.where(comp)
        x0_n, x1_n = float(xs.min()) / gw, float(xs.max() + 1) / gw
        y0_n, y1_n = float(ys.min()) / gh, float(ys.max() + 1) / gh
        pad_x = max(0.02, (x1_n - x0_n) * 0.25)
        pad_y = max(0.02, (y1_n - y0_n) * 0.25)
        rx0, rx1 = max(0.0, x0_n - pad_x), min(1.0, x1_n + pad_x)
        ry0, ry1 = max(0.0, y0_n - pad_y), min(1.0, y1_n + pad_y)
        if (rx1 - rx0) < 0.08:
            cx = 0.5 * (rx0 + rx1)
            rx0 = max(0.0, cx - 0.04)
            rx1 = min(1.0, rx0 + 0.08)
        if (ry1 - ry0) < 0.10:
            cy = 0.5 * (ry0 + ry1)
            ry0 = max(0.0, cy - 0.05)
            ry1 = min(1.0, ry0 + 0.10)
        if (rx1 - rx0) > 0.28:
            cx = (bx + 0.5) / gw
            rx0 = max(0.0, cx - 0.10)
            rx1 = min(1.0, rx0 + 0.20)
        if (ry1 - ry0) > 0.28:
            cy = (by + 0.5) / gh
            ry0 = max(0.0, cy - 0.10)
            ry1 = min(1.0, ry0 + 0.20)

        cand_roi = RoiConfig(
            x=round(rx0, 4),
            y=round(ry0, 4),
            w=round(rx1 - rx0, 4),
            h=round(ry1 - ry0, 4),
        )
        vproc = EulerianLumaProcessor(roi=cand_roi, config=val_cfg)
        last_v: ProcessedFrame | None = None
        for s in samples:
            last_v = vproc.process(s.luma_u8, s.timestamp, is_keyframe=s.is_keyframe)
        if last_v is None or last_v.diagnostics.reject_reason != "ok":
            continue
        cand_bpm = last_v.bpm or last_v.diagnostics.candidate_bpm
        if cand_bpm is None:
            continue

        cand_diag = last_v.diagnostics.to_dict()
        cand_rms = _extract_gate_value(cand_diag, "rms", 0.0)
        cand_snr = _extract_gate_value(cand_diag, "snr", 0.0)

        ref_roi = _select_quiet_ref_roi(cell_rms, cand_roi, mx=mx, my=my)
        ratio_p99 = 1.0
        ratio_rms = 2.0
        if ref_roi is not None:
            rproc = EulerianLumaProcessor(roi=ref_roi, config=val_cfg)
            last_r: ProcessedFrame | None = None
            for s in samples:
                last_r = rproc.process(s.luma_u8, s.timestamp, is_keyframe=s.is_keyframe)
            if last_r is not None:
                if last_r.bpm is not None:
                    continue
                ratio_p99 = last_v.band_p99 / (last_r.band_p99 + 1e-6)
                ref_rms = _extract_gate_value(last_r.diagnostics.to_dict(), "rms", 0.0)
                ratio_rms = cand_rms / (ref_rms + 1e-6)
                if ratio_rms < 1.25:
                    continue

        rank = cand_snr * min(4.0, ratio_rms)
        if rank > best_rank:
            best_rank = rank
            best_result = {
                "found": True,
                "roi": cand_roi.model_dump(),
                "ref_roi": ref_roi.model_dump() if ref_roi is not None else None,
                "bpm": round(float(cand_bpm), 1),
                "snr": round(cand_snr, 1),
                "ratio_p99": round(ratio_p99, 2),
                "ratio_rms": round(ratio_rms, 2),
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                "reason": "ok",
            }

    if best_result is not None:
        return best_result

    return {
        "found": False,
        "roi": None,
        "ref_roi": None,
        "bpm": None,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        "reason": "No localized breathing signal passed quality gates (bed looks empty or quiet)",
    }
