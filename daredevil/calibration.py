"""Device calibration: direct-path template, microphone-channel mapping, stereo sanity.

1. ``direct-path``: hold the phone exactly as during the walks (landscape, arm
   extended, rear camera forward) in an open area -- nothing but your own body
   within ~1.5 m -- for ~5 s.  The coherent average of the aligned matched-filter
   output becomes the template that is subtracted from every frame.  It contains
   speaker->mic leakage through air and chassis, case/hand reflections and the
   torso echo, i.e. all "self-clutter" that would otherwise mask close obstacles.

2. ``channels``: rub a finger near the TOP-edge microphone hole for ~3 s.  The
   channel with more low-frequency (1-8 kHz) energy is the top microphone.
   Together with the gravity direction this maps recorded channels to the
   canonical [left-end, right-end] order at runtime.

3. ``stereo_diagnostics``: detects "pseudo stereo" (both channels from the same
   microphone), which some capture paths produce; with pseudo stereo the
   left/right discrimination is impossible and the README explains what to change.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .chirp import DOWN, UP, ChirpBank
from .config import Config
from .dsp import DirectPathTemplate, FrameWindow, _frac_shift


def capture_template(frames: list[FrameWindow], bank: ChirpBank, cfg: Config,
                     cal_range_m: float = 0.30, min_frames: int = 20) -> DirectPathTemplate:
    fs = cfg.audio.sample_rate
    c = cfg.geometry.speed_of_sound()
    pre = cfg.dsp.pre_samples          # lags before the DP that exist in every runtime window
    post = int(np.ceil(2 * cal_range_m / c * fs)) + bank.n_chirp
    span = pre + post
    acc = {UP: None, DOWN: None}
    count = {UP: 0, DOWN: 0}
    for fw in frames:
        if fw.valid_fraction < 0.99:
            continue
        n_ch, n_l = fw.y.shape
        seg = np.zeros((n_ch, span), complex)
        ok = True
        for ch in range(n_ch):
            k0 = int(np.floor(fw.dp_lag[ch]))
            frac = fw.dp_lag[ch] - k0
            a, b = k0 - pre - 8, k0 + post + 8
            if a < 0 or b > n_l:
                ok = False
                break
            s = _frac_shift(fw.y[ch, a:b], -frac)[8:8 + span]   # DP now exactly at index `pre`
            ref = s[pre]
            if abs(ref) < 1e-9:
                ok = False
                break
            seg[ch] = s * (np.exp(-1j * np.angle(ref)))          # remove frame-to-frame phase drift
        if not ok:
            continue
        p = fw.polarity
        acc[p] = seg if acc[p] is None else acc[p] + seg
        count[p] += 1
    if min(count.values()) < min_frames // 2:
        raise RuntimeError(f"not enough clean frames for calibration: {count}")
    k_ir = int(np.ceil(2 * cal_range_m / c * fs))            # impulse-response support (one-way cal_range)
    data = {}
    for p in (UP, DOWN):
        avg = acc[p] / count[p]
        data[p] = np.stack([_short_support_fit(avg[ch], bank.pulse[p], bank.pulse_center, pre, k_ir)
                            for ch in range(avg.shape[0])])
    return DirectPathTemplate(data, pre)


def _short_support_fit(avg: np.ndarray, pulse: np.ndarray, pc: int, pre: int, k_ir: int,
                       k_neg: int = 4, ridge: float = 1e-3) -> np.ndarray:
    """Least-squares impulse response h(k), k in [-k_neg, k_ir], with avg ~= sum_k h(k) pulse(l - k).

    Restricting the support to the direct path and chassis ringing (<= cal_range)
    keeps the template from absorbing real echoes (floor, torso) that happened
    to be present during calibration, while the full compressed-pulse shape
    still models the direct path's sidelobes across the whole frame.
    """
    span = len(avg)
    lags = np.arange(span) - pre                               # lag relative to the DP peak
    ks = np.arange(-k_neg, k_ir + 1)
    idx = lags[:, None] - ks[None, :] + pc                     # index into the pulse array
    valid = (idx >= 0) & (idx < len(pulse))
    A = np.where(valid, pulse[np.clip(idx, 0, len(pulse) - 1)], 0)
    hw = 30                                                   # ~ compressed-pulse main lobe
    fit_rows = (lags >= -k_neg - hw) & (lags <= k_ir + hw)    # fit where the support dominates
    Af, yf = A[fit_rows], avg[fit_rows]
    AhA = Af.conj().T @ Af
    lam = ridge * np.trace(AhA).real / AhA.shape[0]
    h = np.linalg.solve(AhA + lam * np.eye(AhA.shape[0]), Af.conj().T @ yf)
    return A @ h


def find_self_clutter(broad_per_frame: list[list[float]], min_frac: float = 0.5,
                      max_range: float = 0.9, tol: float = 0.05) -> list[float]:
    """Broadside ranges present in most calibration frames (the user's torso, arm, case).

    Calibration is done in an open area, so any persistent broadside echo closer
    than ``max_range`` belongs to the user's own body.
    """
    vals = sorted(r for fr in broad_per_frame for r in fr if r <= max_range)
    out: list[float] = []
    n = max(len(broad_per_frame), 1)
    for r in vals:
        if any(abs(r - o) < 2 * tol for o in out):
            continue
        support = sum(any(abs(r - x) <= tol for x in fr) for fr in broad_per_frame)
        if support >= min_frac * n:
            cluster = [x for fr in broad_per_frame for x in fr if abs(x - r) <= tol]
            out.append(float(np.median(cluster)))
    return out


def top_mic_channel_from_rub(audio: np.ndarray, fs: int) -> tuple[int, float]:
    """Return (channel index of the top mic, energy ratio in dB) from a 'rub the top mic' recording."""
    sos = butter(4, [1000, 8000], btype="bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, audio.astype(float), axis=0)
    e = np.sum(x * x, axis=0) + 1e-20
    ch = int(np.argmax(e))
    ratio_db = float(10 * np.log10(e[ch] / e[1 - ch]))
    return ch, ratio_db


def stereo_diagnostics(frames: list[FrameWindow], audio: np.ndarray | None = None) -> dict:
    """Detect pseudo-stereo and report direct-path statistics per channel."""
    out: dict = {}
    if frames:
        lags = np.array([f.dp_lag for f in frames if f.valid_fraction > 0])
        amps = np.array([f.dp_amp for f in frames if f.valid_fraction > 0])
        out["dp_lag_mean"] = lags.mean(0).tolist()
        out["dp_lag_std"] = lags.std(0).tolist()
        out["dp_amp_db"] = (20 * np.log10(amps.mean(0) + 1e-12)).tolist()
    if audio is not None and audio.shape[1] == 2:
        a = audio.astype(float)
        a -= a.mean(0)
        same = float(np.max(np.abs(a[:, 0] - a[:, 1]))) == 0.0
        corr = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
        out["identical_channels"] = same
        out["channel_correlation"] = corr
        out["pseudo_stereo_suspected"] = bool(same or corr > 0.995)
    return out


def calibrate_from_audio(audio: np.ndarray, cfg: Config, top_left: bool = True) -> tuple[DirectPathTemplate, dict]:
    """Full direct-path calibration from a raw int16 [N, 2] recording in walking posture."""
    from .classical import ClassicalEstimator
    from .dsp import AudioRing, CIRProcessor, FrameSynchronizer
    from .geometry import PhoneGeometry, canonical_channel_order, detect_emitter

    bank = ChirpBank(cfg)
    ring = AudioRing(2, cfg.audio.sample_rate * 6)
    sync = FrameSynchronizer(cfg, bank)
    frames: list[FrameWindow] = []
    step = cfg.audio.frames_per_packet
    for i in range(0, len(audio) - step + 1, step):
        ring.write(i, audio[i:i + step])
        while (fw := sync.step(ring)) is not None:
            frames.append(fw)
    frames = frames[3:]                                   # skip lock-in transients
    tpl = capture_template(frames, bank, cfg)
    # second pass with the template: find the user's own persistent broadside echoes
    cir = CIRProcessor(cfg, bank, sync, tpl)
    est = ClassicalEstimator(cfg)
    order = canonical_channel_order(cfg.geometry.top_mic_channel, top_left)
    broad = []
    for fw in frames:
        em = detect_emitter(fw.dp_lag[order], cfg, fw.dp_amp[order])
        geom = PhoneGeometry.for_emitters(cfg, em)
        dl = np.empty(2)
        dl[order] = geom.direct_path_lengths()
        cir.set_dp_lengths(dl)
        prof = cir.process(fw)
        out = est(prof.abs_db[order], geom)
        broad.append([d.distance for d in out.broad])
    tpl.self_clutter = find_self_clutter(broad)
    report = {"frames": len(frames), "self_clutter_m": tpl.self_clutter,
              **stereo_diagnostics(frames, audio)}
    return tpl, report


def range_offset_from_session(session_dir, cfg: Config, template, left: float | None = None,
                              right: float | None = None, search_m: float = 0.15) -> dict:
    """Constant ranging bias from a still recording at tape-measured wall distances.

    The session is replayed through the live DSP (with the device's direct-path
    calibration); the median range profile of every emitter configuration is
    searched, at the microphone facing each measured wall, for the strongest echo
    within ``search_m`` of where the image-source geometry puts that wall.  The
    bias is the median of (measured - expected) over all such echoes.
    """
    from .geometry import LEFT, RIGHT
    from .session import replay
    truth = {s: d for s, d in ((LEFT, left), (RIGHT, right)) if d is not None}
    if not truth:
        raise ValueError("give at least one tape-measured wall distance")
    pl, outs = replay(session_dir, cfg, template=template)
    dr = cfg.dsp.range_bin_m
    groups: dict[str, list] = {}
    for o in outs:
        if o.valid and o.aux_imu.speed < 0.15:
            groups.setdefault(o.emitter, []).append(o.canonical_abs)
    found = []
    for em, profs in groups.items():
        if len(profs) < 20:
            continue
        med = np.median(np.stack(profs), axis=0)
        geom = pl.geoms[em]
        for side, dist in truth.items():
            mic = 0 if side == LEFT else 1
            expect = dist + float(geom.side_offsets(side)[mic])
            k0 = int(round(expect / dr - 0.5))
            w = int(np.ceil(search_m / dr))
            lo, hi = max(k0 - w, 1), min(k0 + w + 1, med.shape[1] - 1)
            k = lo + int(np.argmax(med[mic, lo:hi]))
            v = float(med[mic, k])
            if v < cfg.classical.min_peak_db or not (med[mic, k] >= med[mic, k - 1] and med[mic, k] >= med[mic, k + 1]):
                continue
            a, b, c = med[mic, k - 1], med[mic, k], med[mic, k + 1]
            den = a - 2 * b + c
            frac = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0
            r = (k + 0.5 + frac) * dr
            found.append({"emitter": em, "side": side, "mic": mic, "frames": len(profs),
                          "expected_m": round(expect, 4), "measured_m": round(r, 4),
                          "echo_db": round(v, 1), "bias_m": round(r - expect, 4)})
    if not found:
        raise RuntimeError("no echo found near the expected wall ranges - check the distances and the recording")
    bias = float(np.median([f["bias_m"] for f in found]))
    return {"range_offset_m": round(bias, 4), "echoes": found}
