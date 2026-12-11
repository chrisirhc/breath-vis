from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import FilterConfig, RoiConfig


@dataclass(slots=True)
class TelemetryPoint:
    timestamp: float
    signal: float
    energy: float


@dataclass(slots=True)
class ProcessedFrame:
    """Output of one Eulerian luma processing step."""

    band: np.ndarray  # float32 (h_pyr, w_pyr) bandpassed luma inside ROI
    roi_pixels: tuple[int, int, int, int]  # (x0, y0, x1, y1) in source frame coords
    signal: float  # sign-aligned respiratory waveform sample (luma units)
    energy: float  # RMS band energy inside ROI
    band_p99: float  # Smoothed 99th-percentile |band| inside ROI for auto-gain
    noise_sigma: float  # Adaptive background noise floor estimate (MAD)
    coherence: float  # Spatial coherence ratio (sig_rms / energy) in [0, 1]
    motion_metric: float  # 90th-percentile frame-to-frame step inside ROI
    gross_motion: bool  # True when gross motion gate is suppressing output
    bpm: float | None  # Experimental spectral-peak BPM inside [low_hz, high_hz]
    bpm_confidence: float  # [0, 1] heuristic spectral peak prominence
    dt: float


class EulerianLumaProcessor:
    """Streaming Eulerian luma temporal-bandpass processor for subtle periodic motion.

    Designed for overhead IR camera streams (~10 fps, 1080p, H.264 compressed):
    - Operates on a user-selected ROI at a configurable Gaussian pyramid level.
    - Removes whole-frame auto-exposure / IR flicker via full-frame spatial median subtraction.
    - Absorbs H.264 keyframe baseline jumps without injecting fake breathing pulses.
    - Uses a dt-aware difference-of-EMAs bandpass filter targeting [low_hz, high_hz].
    - Gates gross motion (rolling over, parent reaching in) by fast-tracking baseline
      to avoid multi-second filter ringing once motion stops.
    - Extracts a sign-aligned 1D respiratory waveform via online rank-1 spatial projection.
    """

    def __init__(
        self,
        roi: RoiConfig | None = None,
        config: FilterConfig | None = None,
        history_seconds: float = 18.0,
    ) -> None:
        self.roi = roi or RoiConfig()
        self.config = config or FilterConfig()
        self.history_seconds = history_seconds

        self._ema_low: np.ndarray | None = None
        self._ema_high: np.ndarray | None = None
        self._ema_hp2: np.ndarray | None = None
        self._prev: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._last_ts: float | None = None
        self._start_ts: float | None = None
        self._gross_hold_s: float = 0.0
        self._history: deque[TelemetryPoint] = deque()
        self._bpm_recent: deque[float] = deque(maxlen=5)
        self._bpm: float | None = None
        self._bpm_confidence: float = 0.0
        self._bpm_miss_count: int = 0
        self._coherence: float = 0.0
        self._band_p99_ema: float = 0.6
        self._noise_sigma_ema: float = 0.0
        self._frame_count: int = 0

    def reset(self) -> None:
        """Clear filter states and waveform history."""
        self._ema_low = None
        self._ema_high = None
        self._ema_hp2 = None
        self._prev = None
        self._weights = None
        self._last_ts = None
        self._start_ts = None
        self._gross_hold_s = 0.0
        self._history.clear()
        self._bpm_recent.clear()
        self._bpm = None
        self._bpm_confidence = 0.0
        self._bpm_miss_count = 0
        self._coherence = 0.0
        self._band_p99_ema = 0.6
        self._noise_sigma_ema = 0.0
        self._frame_count = 0

    def update_config(
        self,
        *,
        roi: RoiConfig | None = None,
        config: FilterConfig | None = None,
    ) -> None:
        """Update ROI and/or filter settings live; resets states if geometry changes."""
        geometry_changed = False
        if roi is not None and roi != self.roi:
            self.roi = roi
            geometry_changed = True
        if config is not None:
            if config.pyramid_level != self.config.pyramid_level:
                geometry_changed = True
            self.config = config
        if geometry_changed:
            self.reset()

    def get_waveform(self, max_points: int = 240) -> list[dict[str, float]]:
        """Return recent waveform samples as JSON-serializable dicts."""
        items = list(self._history)[-max_points:]
        return [{"t": round(p.timestamp, 3), "v": round(p.signal, 4)} for p in items]

    def process(
        self,
        luma_u8: np.ndarray,
        timestamp_s: float,
        *,
        is_keyframe: bool = False,
    ) -> ProcessedFrame:
        """Process one grayscale/luma uint8 frame and return filtered band + telemetry."""
        if luma_u8.ndim != 2:
            raise ValueError(f"Expected 2D luma frame, got shape {luma_u8.shape}")

        height, width = luma_u8.shape
        x0, y0, x1, y1 = self.roi.to_pixels(width, height)
        roi_pixels = (x0, y0, x1, y1)

        # Whole-frame subsampled median cancels global IR / auto-exposure flicker even
        # when the ROI is tightly cropped over the baby's chest.
        global_median = float(np.median(luma_u8[::8, ::8]))

        patch = luma_u8[y0:y1, x0:x1]
        pyr = self._build_pyramid_level(patch, self.config.pyramid_level)
        centered = pyr - global_median

        self._frame_count += 1

        # Initialize or reset on shape change, backwards timestamps, or long stream gap.
        if (
            self._ema_low is None
            or self._ema_high is None
            or self._ema_hp2 is None
            or self._prev is None
            or self._ema_low.shape != centered.shape
            or self._last_ts is None
            or timestamp_s <= self._last_ts
            or (timestamp_s - self._last_ts) > 1.5
        ):
            self._ema_low = centered.copy()
            self._ema_high = centered.copy()
            self._ema_hp2 = np.zeros_like(centered, dtype=np.float32)
            self._prev = centered.copy()
            self._weights = None
            self._last_ts = timestamp_s
            self._start_ts = timestamp_s
            self._gross_hold_s = 0.0
            self._noise_sigma_ema = 0.0
            zeros = np.zeros_like(centered, dtype=np.float32)
            return ProcessedFrame(
                band=zeros,
                roi_pixels=roi_pixels,
                signal=0.0,
                energy=0.0,
                band_p99=self._band_p99_ema,
                noise_sigma=0.0,
                coherence=0.0,
                motion_metric=0.0,
                gross_motion=False,
                bpm=self._bpm,
                bpm_confidence=self._bpm_confidence,
                dt=0.0,
            )

        dt = float(np.clip(timestamp_s - self._last_ts, 0.01, 0.5))
        self._last_ts = timestamp_s

        step = np.abs(centered - self._prev)
        motion_metric = float(np.percentile(step, 90))

        # Absorb H.264 I-frame step artifacts into the common baseline so they do not
        # excite the temporal bandpass filter.
        if is_keyframe and self.config.keyframe_damp > 0.0:
            delta = (centered - self._prev) * self.config.keyframe_damp
            self._ema_low += delta
            self._ema_high += delta

        # Gross-motion gate: rapidly converge both EMAs during big body movements so
        # there is no multi-second filter ringing after the baby settles.
        gross_motion = False
        if motion_metric > self.config.gross_motion_threshold:
            gross_motion = True
            self._gross_hold_s = 0.6
            fast_alpha = 0.65
            self._ema_low += fast_alpha * (centered - self._ema_low)
            self._ema_high += fast_alpha * (centered - self._ema_high)
            self._ema_hp2 *= 0.2
            band = np.zeros_like(centered, dtype=np.float32)
        elif self._gross_hold_s > 0.0:
            gross_motion = True
            self._gross_hold_s = max(0.0, self._gross_hold_s - dt)
            settle_alpha = 0.45
            self._ema_low += settle_alpha * (centered - self._ema_low)
            self._ema_high += settle_alpha * (centered - self._ema_high)
            self._ema_hp2 *= 0.4
            band = np.zeros_like(centered, dtype=np.float32)
        else:
            a_low = 1.0 - math.exp(-2.0 * math.pi * self.config.low_hz * dt)
            a_high = 1.0 - math.exp(-2.0 * math.pi * self.config.high_hz * dt)
            self._ema_low += a_low * (centered - self._ema_low)
            self._ema_high += a_high * (centered - self._ema_high)
            raw_band = (self._ema_high - self._ema_low).astype(np.float32, copy=False)
            # Second-stage high-pass (-12 dB/oct) suppresses slow room/exposure 1/f drift.
            self._ema_hp2 += a_low * (raw_band - self._ema_hp2)
            band = (raw_band - self._ema_hp2).astype(np.float32, copy=False)

            ksize = self.config.spatial_blur_ksize
            if ksize >= 3:
                band = cv2.GaussianBlur(band, (ksize, ksize), 0)

        self._prev = centered

        energy = float(np.sqrt(np.mean(band * band)))
        if not gross_motion and band.size > 0:
            abs_band = np.abs(band)
            raw_p99 = float(np.percentile(abs_band, 99))
            p99_alpha = 0.12 if raw_p99 > self._band_p99_ema else 0.03
            self._band_p99_ema = (1.0 - p99_alpha) * self._band_p99_ema + p99_alpha * raw_p99

            # Asymmetric 90th-percentile noise-floor tracker: handles H.264 skip-block
            # streams (where median is ~0 even when textured macroblocks shimmer) while
            # dropping quickly during breath zero-crossings on a tight torso ROI.
            raw_sigma = float(np.percentile(abs_band, 90))
            if self._noise_sigma_ema <= 0.0:
                self._noise_sigma_ema = raw_sigma
            else:
                sigma_alpha = 0.03 if raw_sigma > self._noise_sigma_ema else 0.15
                self._noise_sigma_ema = (
                    (1.0 - sigma_alpha) * self._noise_sigma_ema + sigma_alpha * raw_sigma
                )

        signal = self._extract_signed_signal(band, energy, gross_motion=gross_motion)

        # Skip the first 2s of filter/weight warmup so startup transients don't pollute the FFT.
        if self._start_ts is not None and (timestamp_s - self._start_ts) >= 2.0:
            self._history.append(
                TelemetryPoint(timestamp=timestamp_s, signal=signal, energy=energy)
            )
            cutoff_t = timestamp_s - self.history_seconds
            while self._history and self._history[0].timestamp < cutoff_t:
                self._history.popleft()

        # Recompute rough spectral BPM roughly every 5 frames (~2 Hz at 10 fps).
        if self._frame_count % 5 == 0:
            raw_bpm, raw_conf, self._coherence = self._estimate_bpm()
            if raw_bpm is not None:
                self._bpm_miss_count = 0
                self._bpm_recent.append(raw_bpm)
                self._bpm = round(float(np.median(self._bpm_recent)), 1)
                self._bpm_confidence = raw_conf
            else:
                # Hold last valid reading briefly (~2.5s = 5 ticks) across a single sigh
                # or brief pause, then clear cleanly to None if signal stays absent.
                self._bpm_miss_count += 1
                if self._bpm_miss_count >= 5:
                    self._bpm_recent.clear()
                    self._bpm = None
                    self._bpm_confidence = 0.0

        return ProcessedFrame(
            band=band,
            roi_pixels=roi_pixels,
            signal=signal,
            energy=energy,
            band_p99=self._band_p99_ema,
            noise_sigma=self._noise_sigma_ema,
            coherence=self._coherence,
            motion_metric=motion_metric,
            gross_motion=gross_motion,
            bpm=self._bpm,
            bpm_confidence=self._bpm_confidence,
            dt=dt,
        )

    @staticmethod
    def _build_pyramid_level(patch_u8: np.ndarray, levels: int) -> np.ndarray:
        img = patch_u8.astype(np.float32)
        for _ in range(levels):
            h, w = img.shape
            if h < 24 or w < 24:
                break
            img = cv2.pyrDown(img)
        return img

    def _extract_signed_signal(
        self,
        band: np.ndarray,
        energy: float,
        *,
        gross_motion: bool,
    ) -> float:
        if gross_motion:
            return 0.0

        flat = band.ravel()
        norm = float(np.linalg.norm(flat))
        if norm < 1e-6:
            return 0.0

        if self._weights is None or self._weights.shape != flat.shape:
            self._weights = (flat / norm).astype(np.float32)
            return float(norm / math.sqrt(flat.size))

        proj = float(np.dot(flat, self._weights))

        # Slowly adapt spatial polarity weights via online rank-1 power iteration so
        # bright + shadow halves of a rising chest reinforce instead of cancelling.
        if energy > max(0.05, self.config.noise_floor * 0.25):
            sign = 1.0 if proj >= 0.0 else -1.0
            updated = 0.96 * self._weights + 0.04 * sign * (flat / norm)
            w_norm = float(np.linalg.norm(updated))
            if w_norm > 1e-6:
                self._weights = (updated / w_norm).astype(np.float32)

        return float(proj / math.sqrt(flat.size))

    def _estimate_bpm(self) -> tuple[float | None, float, float]:
        if len(self._history) < 40:
            return None, 0.0, 0.0

        times = np.array([p.timestamp for p in self._history], dtype=np.float64)
        vals = np.array([p.signal for p in self._history], dtype=np.float64)
        energies = np.array([p.energy for p in self._history], dtype=np.float64)
        span = float(times[-1] - times[0])
        if span < 8.0:
            return None, 0.0, 0.0

        # Resample onto a uniform 10 Hz grid so variable-fps drops don't warp frequencies.
        fs = 10.0
        n_samples = int(round(span * fs))
        if n_samples < 60:
            return None, 0.0, 0.0

        uniform_t = np.linspace(times[0], times[-1], n_samples)
        resampled = np.interp(uniform_t, times, vals)
        resampled -= np.mean(resampled)

        rms = float(np.sqrt(np.mean(resampled * resampled)))
        mean_energy = float(np.mean(energies))
        coherence = round(float(np.clip(rms / (mean_energy + 1e-6), 0.0, 1.0)), 3)

        # Reject empty-crib noise on both dark IR (low rms / low p99) and bright daylight
        # (low spatial coherence), while allowing low-bitrate signals.
        if rms < 0.028 or self._band_p99_ema < 0.42 or coherence < 0.14:
            return None, 0.0, coherence

        window = np.hanning(n_samples)
        spectrum = np.abs(np.fft.rfft(resampled * window)) ** 2
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)

        band_indices = np.where((freqs >= self.config.low_hz) & (freqs <= self.config.high_hz))[0]
        if band_indices.size < 3:
            return None, 0.0, coherence

        peak_local = int(np.argmax(spectrum[band_indices]))
        peak_idx = int(band_indices[peak_local])
        peak_power = float(spectrum[peak_idx])

        # Require a true interior local maximum in the full spectrum so 1/f slow room
        # drift sitting on the left cutoff boundary is never mistaken for breathing.
        if peak_idx <= 0 or peak_idx >= len(spectrum) - 1:
            return None, 0.0, coherence
        if not (
            spectrum[peak_idx] > spectrum[peak_idx - 1]
            and spectrum[peak_idx] > spectrum[peak_idx + 1]
        ):
            return None, 0.0, coherence

        # Reject if sub-band slow drift (< low_hz) dominates the candidate peak.
        sub_mask = (freqs >= 0.04) & (freqs < self.config.low_hz)
        if np.any(sub_mask) and float(np.max(spectrum[sub_mask])) > 0.55 * peak_power:
            return None, 0.0, coherence

        # Measure narrowband prominence against median broadband power (excluding main lobe).
        broad_mask = (freqs >= 0.10) & (freqs <= 2.50)
        broad_mask[max(0, peak_idx - 1) : min(len(broad_mask), peak_idx + 2)] = False
        if not np.any(broad_mask):
            return None, 0.0, coherence

        noise_floor_power = float(np.median(spectrum[broad_mask]))
        snr_broad = peak_power / (noise_floor_power + 1e-12)

        # Sum the Hann 3-bin main lobe [peak-1..peak+1] rather than a single bin so natural
        # breath-rate variability over 16-18s windows does not artificially fail band purity.
        lobe_start = max(int(band_indices[0]), peak_idx - 1)
        lobe_end = min(int(band_indices[-1]) + 1, peak_idx + 2)
        lobe_power = float(np.sum(spectrum[lobe_start:lobe_end]))
        lobe_fraction = lobe_power / (float(np.sum(spectrum[band_indices])) + 1e-12)

        if snr_broad < 12.0 or lobe_fraction < 0.38:
            return None, 0.0, coherence

        # Parabolic interpolation around peak bin for smoother BPM readout.
        peak_freq = float(freqs[peak_idx])
        p0 = math.log(spectrum[peak_idx - 1] + 1e-12)
        p1 = math.log(spectrum[peak_idx] + 1e-12)
        p2 = math.log(spectrum[peak_idx + 1] + 1e-12)
        denom = p0 - 2.0 * p1 + p2
        if abs(denom) > 1e-9:
            delta = float(np.clip(0.5 * (p0 - p2) / denom, -0.5, 0.5))
            df = float(freqs[1] - freqs[0])
            peak_freq += delta * df

        confidence = float(np.clip((snr_broad - 8.0) / 25.0, 0.0, 1.0))
        return round(peak_freq * 60.0, 1), round(confidence, 2), coherence
