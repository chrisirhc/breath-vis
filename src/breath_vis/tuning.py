from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .config import FilterConfig, RoiConfig
from .overlay import render_overlay
from .processor import EulerianLumaProcessor, ProcessedFrame

MAX_BUFFER_WIDTH = 640
FROZEN_CLIP_TTL_SECONDS = 600.0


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
