# Building breath-vis with Antigravity

Selected excerpts in chronological order, not a complete transcript. Personal details,
measurements from private video, deployment work, tools and progress updates are
omitted. Headings are editorial. Features discussed here changed during development;
these exchanges are not evidence of medical accuracy.

## Why start with luminance?

**User**

would you suggest just going with eulerian luma first?

**Antigravity**

**Yes — I'd strongly recommend starting with Eulerian Luma for v1.**
1. **Overhead geometry favors luminance over `(x, y)` flow.** Because Nanit mounts directly above the crib, chest rise is largely along the Z-axis (toward/away from the camera and IR LEDs). Optical flow only sees lateral `(x, y)` pixel shifts (parallax and fabric folds), whereas Eulerian luma picks up **both** subtle edge shifts *and* the subtle IR shading / brightness change as the chest rises and tilts.
2. **You get signed inhale/exhale phase for free.** Bandpassed luma `ΔI(x, y, t)` is already a signed scalar—positive maps to one tint (e.g., teal), negative to the opposite (e.g., amber). With 2D optical flow `(vx, vy)`, you have to solve for a dominant motion axis to get a clean alternating phase glow.
3. **Works on solid-color sleep sacks.** Optical flow suffers on low-texture fabric; coarse-level luma bandpass still catches subtle shading gradients.

## Drawing a region of interest on a phone

**User**

update the app to allow ios safari touch for creating the ROI box

**Antigravity**

- Added `touch-action: none`, `-webkit-user-select: none`, `-webkit-touch-callout: none`, and `-webkit-tap-highlight-color: transparent` to `#roi-canvas`.
- Added `pointer-events: none` and `-webkit-touch-callout: none` to `#stream-img` so long-pressing doesn't pop up Safari's Save/Copy image menu.
- Added `touchstart`, `touchmove`, `touchend`, and `touchcancel` listeners with `{ passive: false }` and `evt.preventDefault()` for single-finger ROI drawing (while cancelling cleanly if a second finger touches down so pinch-zoom still works).

## Idle processing and false positives in an empty scene

**User**

It should not be running processing when nobody is viewing the site.

**Antigravity**

- Added a **2nd-stage EMA high-pass** (`-12 dB/oct`) to crush slow room/exposure `1/f` drift.
- Added an **asymmetric 90th-percentile background noise-floor tracker** (handles H.264 skip-blocks while still tracking down during breath pauses on a tight torso ROI) with adaptive deadzone (`3.0 × noise_sigma`) and `scale_ref` in Auto-Gain mode.
- Made `/api/streams/{name}/telemetry` **read-only** (polling can never wake or keep an idle RTSP worker alive).
- Switched `/stream/{name}.mjpg` to an **async generator** checking `await request.is_disconnected()` every `0.5s` so viewer disconnects release immediately even if a stream stalls.
- Lowered default `idle_shutdown_seconds` from `30s` → **`5s`**, enforced idle shutdown across reconnect loops as well, and cleared filter/JPEG buffers when returning to `idle`.
- Updated the browser UI to **drop the MJPEG connection immediately** on `visibilitychange === "hidden"` / `pagehide` (locking iPhone or switching tabs) and reconnect cleanly when returning.

## Selecting a smaller area

**User**

allow me to pan and zoom on the video to select smaller areas

**Antigravity**

- **`Draw ROI` / `Pan / Zoom`** mode switcher
- **`−` / `1.0×` / `+`** zoom buttons, **`Zoom ROI`** (frames your current ROI up close), and **`Reset View`** (resets view to `1.0×` without losing your tight ROI)
- **iOS Safari:** Two-finger **pinch-to-zoom + two-finger pan** works at any time (even while in `Draw ROI` mode). Single-finger drag draws the ROI in `Draw ROI` mode or pans in `Pan / Zoom` mode.

## Bookmarking the region

**User**

save the roi box as url hash state on every update of roi box so i can bookmark and also share the roi box so there can be some tuning help i can get here

**Antigravity**

- **Auto-synced hash on every ROI update & feed switch** via `history.replaceState` (no Back-button clutter):
- **Restores automatically** on page load and on `hashchange` (switches to the named stream and applies the exact `x,y,w,h` ROI box immediately).

## Saving settings

**User**

what does "save" do?

**Antigravity**

- **Without clicking Save:** ROI drags and slider tweaks apply **immediately in memory** (and the ROI updates your URL `#hash`), but revert to the last saved values if the container restarts or redeploys.

## Tuning without changing the code

**User**

whats it take to build this type of live tuning/tweaking/optimization into the client/browser app so that i can see the tweaking live and make changes as needed?

**Antigravity**

You don't need to rewrite the DSP in JavaScript/WebGL to get fast, visual live tuning—keeping the math in Python on the existing container and exposing the right telemetry + an in-memory replay buffer gives you the exact workflow we just ran, right in the browser, with zero disk retention.
### Tier 1 — Live Diagnostics HUD ("See *Why* It Passes or Fails")
Right now the UI is a black box: you only see `-- BPM` or `~21 BPM`, not which gate tripped or where drift sits in the spectrum. Tier 1 adds a collapsible **Diagnostics** drawer in the browser:
### Tier 2 — Instant "Freeze 20s & Tune / Auto-Suggest" Loop

**User**

build both

**Antigravity**

- **Live FFT Spectrum (`0.04–1.50 Hz`)**: shaded active `[low_hz, high_hz]` passband (updates live as you drag the Hz sliders), red dashed **`1.0 Hz GOP`** marker for Nanit's I-frame cadence, and candidate BPM peak marker.
- **7 Live Gate Pills**: `RMS`, `p99`, `Coherence`, `Local Peak`, `Sub-Drift`, `SNR`, and `3-Bin Purity` — green when passing, amber with exact value vs. threshold when blocking BPM.
- **Empty Reference Box (`Ref Box`)**: draw a second box on an empty crib corner to see live **`Chest/Ref`** energy & `p99` contrast ratios (and sync `#ref=x,y,w,h` into the shareable URL hash).
- Maintains a zero-disk RAM-only rolling ~20s ROI buffer (capped at `640px` wide, cleared automatically when idle).
- Click **`Freeze 20s`** to snapshot the buffer and pause live MJPEG (so RTSP idles while you tune): every slider adjustment re-runs all 20s in ~100ms and updates the **peak-motion ROI preview**, waveform, FFT spectrum, lock %, and gate pills immediately.
- Click **`Auto-Suggest`** to sweep pyramid levels, bandpass cutoffs, blur, and keyframe damping against the frozen clip (penalizing any false BPM on the `Ref Box`), with 1-click **`Apply`** buttons.

## Why did the viewer go black?

**User**

in the 20 second freeze mode, the live view turns black. should i see the 20 seconds of the recorded live view with the overlay?

**Antigravity**

- Loops your recorded 20-second ROI frames at their real timestamps on top of the frozen crib frame (100% RAM-only, cleared on `Resume Live` or TTL), with a **`FROZEN REPLAY 04.2s / 20.0s`** badge.
- Because live RTSP still has 0 viewers during Freeze mode, the RTSP worker idles out after 5s while you tune.
