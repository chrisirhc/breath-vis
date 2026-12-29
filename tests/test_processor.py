from __future__ import annotations

import math

import numpy as np

from breath_vis.config import FilterConfig, RoiConfig
from breath_vis.processor import EulerianLumaProcessor


def _make_scene(
    width: int = 320,
    height: int = 240,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.full((height, width), 70.0, dtype=np.float32)
    # Two opposing-polarity patches (simulating bright chest top + darker shadow fold)
    pos_patch = np.exp(
        -(((xx - width * 0.50) ** 2) / 28.0**2 + ((yy - height * 0.48) ** 2) / 24.0**2)
    )
    neg_patch = np.exp(
        -(((xx - width * 0.50) ** 2) / 24.0**2 + ((yy - height * 0.66) ** 2) / 14.0**2)
    )
    return base, pos_patch.astype(np.float32), neg_patch.astype(np.float32)


def test_detects_in_band_breathing_and_estimates_bpm() -> None:
    """A 0.40 Hz (24 BPM) torso oscillation with opposing shadow edge should yield ~24 BPM."""
    base, pos_patch, neg_patch = _make_scene()
    pattern = 4.0 * pos_patch - 2.0 * neg_patch
    rng = np.random.default_rng(7)

    proc = EulerianLumaProcessor(
        roi=RoiConfig(x=0.2, y=0.2, w=0.6, h=0.6),
        config=FilterConfig(
            pyramid_level=2,
            low_hz=0.20,
            high_hz=1.20,
            noise_floor=0.25,
            spatial_blur_ksize=3,
        ),
    )

    fps = 10.0
    freq_hz = 0.40  # 24 BPM
    last_res = None
    center_peak = 0.0
    corner_peak = 0.0

    for i in range(160):  # 16 seconds
        t = i / fps
        # Include slow whole-frame IR drift and sensor noise.
        global_drift = 3.0 * math.sin(2.0 * math.pi * 0.08 * t)
        breath = math.sin(2.0 * math.pi * freq_hz * t)
        noise = rng.normal(0.0, 1.0, size=base.shape).astype(np.float32)
        frame = np.clip(base + global_drift + pattern * breath + noise, 0, 255).astype(np.uint8)
        res = proc.process(frame, t)
        last_res = res

        if i > 40:
            h, w = res.band.shape
            center_slice = res.band[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
            center_peak = max(center_peak, float(np.max(np.abs(center_slice))))
            corner_peak = max(corner_peak, float(np.mean(np.abs(res.band[:4, :4]))))

    assert last_res is not None
    assert center_peak > corner_peak * 4.0
    assert last_res.bpm is not None
    assert 21.5 <= last_res.bpm <= 26.5
    assert last_res.bpm_confidence > 0.3


def test_rejects_whole_frame_flicker_and_keyframe_jumps() -> None:
    """Global flicker and H.264 keyframe jumps should not create strong band output."""
    rng = np.random.default_rng(123)
    base = np.full((240, 320), 80.0, dtype=np.float32)

    proc = EulerianLumaProcessor(
        roi=RoiConfig(x=0.25, y=0.25, w=0.5, h=0.5),
        config=FilterConfig(
            pyramid_level=2,
            low_hz=0.20,
            high_hz=1.20,
            keyframe_damp=0.9,
        ),
    )

    energies: list[float] = []
    for i in range(80):
        t = i / 10.0
        # Strong 0.5 Hz whole-frame brightness flicker (would fool an un-centered filter!)
        flicker = 12.0 * math.sin(2.0 * math.pi * 0.5 * t)
        # Simulated keyframe spatial compression step every 20 frames
        is_kf = i > 0 and i % 20 == 0
        kf_step = rng.normal(0.0, 1.2, size=base.shape).astype(np.float32) if is_kf else 0.0
        frame = np.clip(base + flicker + kf_step, 0, 255).astype(np.uint8)
        res = proc.process(frame, t, is_keyframe=is_kf)
        if i > 10:
            energies.append(res.energy)

    assert max(energies) < 0.35


def test_gross_motion_gate_suppresses_ringing_and_recovers() -> None:
    """A sudden shift (baby rolling) should trigger gating and settle without ringing."""
    base = np.full((240, 320), 75.0, dtype=np.float32)
    shifted = base.copy()
    shifted[60:180, 80:240] = 145.0

    proc = EulerianLumaProcessor(
        roi=RoiConfig(x=0.2, y=0.2, w=0.6, h=0.6),
        config=FilterConfig(
            pyramid_level=2,
            gross_motion_threshold=6.0,
        ),
    )

    # Warm up on static base
    for i in range(15):
        proc.process(base.astype(np.uint8), i / 10.0)

    # Trigger big roll/movement at frame 15
    res_move = proc.process(shifted.astype(np.uint8), 1.5)
    assert res_move.gross_motion is True
    assert res_move.energy == 0.0

    # Hold new position for 1.5s; after the ~0.6s hold window, residual ringing should be tiny.
    post_energies: list[float] = []
    for i in range(16, 35):
        res = proc.process(shifted.astype(np.uint8), i / 10.0)
        if not res.gross_motion:
            post_energies.append(res.energy)

    assert len(post_energies) > 5
    assert max(post_energies) < 1.5
    assert post_energies[-1] < 0.5


def test_out_of_band_frequencies_are_attenuated() -> None:
    """In-band 0.4 Hz oscillation should produce much stronger response than 0.02 Hz drift."""
    base, pos_patch, _ = _make_scene()

    def run_freq(freq_hz: float) -> float:
        proc = EulerianLumaProcessor(
            roi=RoiConfig(x=0.2, y=0.2, w=0.6, h=0.6),
            config=FilterConfig(pyramid_level=2, low_hz=0.20, high_hz=1.20),
        )
        peak = 0.0
        for i in range(150):
            t = i / 10.0
            mod = 5.0 * pos_patch * math.sin(2.0 * math.pi * freq_hz * t)
            frame = np.clip(base + mod, 0, 255).astype(np.uint8)
            res = proc.process(frame, t)
            if i > 40:
                peak = max(peak, res.energy)
        return peak

    in_band = run_freq(0.45)
    very_slow = run_freq(0.02)
    assert in_band > very_slow * 2.5


def test_empty_crib_noise_and_slow_drift_report_no_bpm() -> None:
    """Empty crib with sensor noise and 0.12 Hz room exposure drift must not hallucinate BPM."""
    rng = np.random.default_rng(99)
    base = np.full((240, 320), 115.0, dtype=np.float32)
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    # Non-uniform slow daylight/curtain gradient at 0.12 Hz (below low_hz=0.20 Hz)
    gradient = (xx / 320.0 - 0.5) * 4.0

    proc = EulerianLumaProcessor(
        roi=RoiConfig(x=0.25, y=0.20, w=0.50, h=0.60),
        config=FilterConfig(
            pyramid_level=1,
            low_hz=0.20,
            high_hz=0.75,
            noise_floor=0.08,
        ),
    )

    false_bpms: list[float] = []
    for i in range(180):
        t = i / 10.0
        slow_drift = gradient * math.sin(2.0 * math.pi * 0.12 * t)
        noise = rng.normal(0.0, 1.4, size=base.shape).astype(np.float32)
        frame = np.clip(base + slow_drift + noise, 0, 255).astype(np.uint8)
        res = proc.process(frame, t)
        if res.bpm is not None:
            false_bpms.append(res.bpm)

    assert false_bpms == []


def test_rejects_1hz_keyframe_quantization_shimmer_without_damping() -> None:
    """1.0 Hz H.264 I-frame macroblock re-quantization must not fabricate a 20-25 BPM lock."""
    rng = np.random.default_rng(11)
    base = np.full((240, 320), 115.0, dtype=np.float32)

    proc = EulerianLumaProcessor(
        roi=RoiConfig(x=0.20, y=0.20, w=0.60, h=0.60),
        config=FilterConfig(
            pyramid_level=1,
            low_hz=0.20,
            high_hz=0.85,
            keyframe_damp=0.0,
            spatial_blur_ksize=5,
        ),
    )

    gop_blocks = np.zeros_like(base)
    false_bpms: list[float] = []
    for i in range(200):
        t = i / 10.0
        is_kf = i % 10 == 0
        if is_kf:
            coarse = rng.normal(0.0, 1.8, size=(30, 40)).astype(np.float32)
            gop_blocks = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
        frame = np.clip(
            base + gop_blocks + rng.normal(0.0, 0.2, size=base.shape), 0, 255
        ).astype(np.uint8)
        res = proc.process(frame, t, is_keyframe=is_kf)
        if res.bpm is not None:
            false_bpms.append(res.bpm)

    assert false_bpms == []


def test_detects_faint_breathing_over_1hz_keyframe_shimmer() -> None:
    """Whitened spectral gating should still lock onto faint breathing over 1.0 Hz GOP shimmer."""
    rng = np.random.default_rng(11)
    base, pos_patch, neg_patch = _make_scene()
    pattern = 1.2 * pos_patch - 0.6 * neg_patch

    proc = EulerianLumaProcessor(
        roi=RoiConfig(x=0.35, y=0.30, w=0.30, h=0.35),
        config=FilterConfig(
            pyramid_level=1,
            low_hz=0.20,
            high_hz=0.85,
            keyframe_damp=0.0,
            spatial_blur_ksize=5,
        ),
    )

    gop_blocks = np.zeros_like(base)
    last_res = None
    for i in range(200):
        t = i / 10.0
        is_kf = i % 10 == 0
        if is_kf:
            coarse = rng.normal(0.0, 0.35, size=(30, 40)).astype(np.float32)
            gop_blocks = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
        breath = math.sin(2.0 * math.pi * 0.37 * t)  # 22.2 BPM
        frame = np.clip(
            base + pattern * breath + gop_blocks + rng.normal(0.0, 0.3, size=base.shape),
            0,
            255,
        ).astype(np.uint8)
        last_res = proc.process(frame, t, is_keyframe=is_kf)

    assert last_res is not None
    assert last_res.bpm is not None
    assert 19.5 <= last_res.bpm <= 25.0
