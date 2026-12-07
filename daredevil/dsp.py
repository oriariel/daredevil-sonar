"""Acoustic signal processing: ring buffer, frame sync, matched filter, CIR features.

Pipeline per chirp frame (25 Hz)::

    UDP audio -> AudioRing -> FrameSynchronizer (locks onto the direct path)
              -> 15 kHz high-pass -> analytic matched filter (pulse compression)
              -> direct-path / self-clutter cancellation (calibrated template or CLEAN)
              -> per-mic range profiles in dB above the clutter floor
              -> motion ("diff") profiles vs a slow background

Time reference.  The phone's speaker and microphones share one audio clock
but Android gives no sample-accurate playback-to-capture alignment, so the
direct speaker->mic arrival inside every recorded frame *is* the time zero.
Echo ranges are measured relative to it (self-synchronising sonar).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt

from .chirp import DOWN, UP, ChirpBank
from .config import Config
from .geometry import PhoneGeometry


# =====================================================================  ring
class AudioRing:
    """Stereo ring buffer addressed by the phone's absolute frame (sample) index.

    Packets are placed by their ``first_frame`` so reordering is harmless and
    lost packets leave zero-filled, *invalid* samples that the synchroniser
    accounts for.
    """

    def __init__(self, channels: int, capacity: int):
        self.channels = channels
        self.capacity = capacity
        self.buf = np.zeros((capacity, channels), np.float32)
        self.valid = np.zeros(capacity, bool)
        self.origin: int | None = None
        self.end = 0                      # one past the newest absolute index written
        self.samples_written = 0
        self.samples_lost = 0

    def reset(self) -> None:
        self.buf[:] = 0
        self.valid[:] = False
        self.origin = None
        self.end = 0

    def write(self, first_frame: int, samples: np.ndarray) -> None:
        n = samples.shape[0]
        if n == 0:
            return
        if self.origin is None:
            self.origin = first_frame
            self.end = first_frame
        if first_frame + n <= self.end - self.capacity:
            return                        # far too late, already overwritten
        if first_frame > self.end:        # gap: invalidate the hole
            gap_lo = max(self.end, first_frame - self.capacity)
            idx = np.arange(gap_lo, first_frame) % self.capacity
            self.buf[idx] = 0
            self.valid[idx] = False
            self.samples_lost += first_frame - self.end
        data = samples.astype(np.float32)
        if samples.dtype == np.int16:
            data /= 32768.0
        idx = np.arange(first_frame, first_frame + n) % self.capacity
        self.buf[idx] = data
        self.valid[idx] = True
        self.end = max(self.end, first_frame + n)
        self.samples_written += n

    def available(self, start: int, stop: int) -> bool:
        return self.origin is not None and stop <= self.end and start >= self.end - self.capacity

    def valid_fraction(self, start: int, stop: int) -> float:
        if self.origin is None or stop <= start:
            return 0.0
        idx = np.arange(max(start, self.origin), stop) % self.capacity
        return float(self.valid[idx].sum()) / (stop - start)

    def read(self, start: int, stop: int) -> tuple[np.ndarray, float]:
        """Samples [start, stop) and the fraction that are valid."""
        if self.origin is None:
            raise ValueError("ring is empty")
        idx = np.arange(start, stop) % self.capacity
        before = start < self.origin
        data = self.buf[idx].copy()
        valid = self.valid[idx].copy()
        if before:
            k = min(stop, self.origin) - start
            data[:k] = 0
            valid[:k] = False
        return data, float(valid.mean()) if len(valid) else 0.0


# ============================================================ matched filter
class MatchedFilter:
    """FFT correlation of a real multichannel window with an analytic template."""

    def __init__(self, bank: ChirpBank, window_len: int):
        self.bank = bank
        self.window_len = window_len
        self.nfft = sfft.next_fast_len(window_len)
        self.n_lags = window_len - bank.n_chirp + 1
        self._spec = {p: np.conj(sfft.fft(bank.template[p], self.nfft)) / bank.template_energy[p]
                      for p in (UP, DOWN)}

    def __call__(self, x: np.ndarray, polarity: int) -> np.ndarray:
        """x: [n, ch] real -> y: [ch, n_lags] complex, lag 0 aligned with x[0]."""
        X = sfft.fft(x.T, self.nfft, axis=1)
        y = sfft.ifft(X * self._spec[polarity][None, :], axis=1)
        return y[:, : self.n_lags]


def parabolic_peak(env: np.ndarray, k: int) -> float:
    """Sub-sample peak location by a parabola through (k-1, k, k+1)."""
    if k <= 0 or k >= len(env) - 1:
        return float(k)
    a, b, c = env[k - 1], env[k], env[k + 1]
    den = a - 2 * b + c
    if den >= 0 or b < a or b < c:        # not a local maximum: no interpolation
        return float(k)
    return float(k + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)))


# ============================================================ synchroniser
@dataclass
class FrameWindow:
    index: int                    # running frame counter since lock
    polarity: int
    start: int                    # absolute sample index of y[:, 0]
    y: np.ndarray                 # complex matched-filter output [ch, n_lags]
    dp_lag: np.ndarray            # per recorded channel, fractional lag of the direct path
    dp_amp: np.ndarray            # per recorded channel |y| at the direct path
    valid_fraction: float
    last_sample: int              # absolute index of the newest sample used
    lock_quality_db: float


class FrameSynchronizer:
    """Locks onto the direct-path arrival and slices the stream into chirp frames."""

    ACQUIRING, TRACKING = "acquiring", "tracking"

    def __init__(self, cfg: Config, bank: ChirpBank):
        self.cfg = cfg
        self.bank = bank
        d = cfg.dsp
        fs = cfg.audio.sample_rate
        c = cfg.geometry.speed_of_sound()
        self.P = bank.n_period
        self.L = bank.n_chirp
        self.warm = 256                                   # high-pass settling samples (discarded)
        self.pre = d.pre_samples
        self.search = d.sync_search_samples
        self.max_lag = int(np.ceil(2 * d.max_range_m / c * fs)) + 8
        # Window: [dp - pre - search - warm, dp + max_lag + search + L)
        self.win_len = self.pre + 2 * self.search + self.max_lag + self.L
        self.mf = MatchedFilter(bank, self.win_len)
        self.acq_len = 3 * self.P + self.L          # always contains one complete DP pair
        self.mf_acq = MatchedFilter(bank, self.acq_len)
        self.sos = butter(d.highpass_order, d.highpass_hz, btype="highpass", fs=fs, output="sos")
        self.jitter_wait = int(d.jitter_wait_ms * 1e-3 * fs)
        g = cfg.geometry
        # far-mic direct path trails the near mic by (b - 2e)/c when only one end emits
        self.far_delay = (g.mic_baseline_m - 2 * g.speaker_mic_offset_m) / c * fs
        self.state = self.ACQUIRING
        self.n_pred = 0.0
        self.rate = 0.0
        self.polarity = UP
        self.misses = 0
        self.frame_index = 0
        self.frames_dropped_for_latency = 0
        self.reacquisitions = 0
        self.last_quality_db = 0.0

    # --------------------------------------------------------------- helpers
    def _hp(self, x: np.ndarray) -> np.ndarray:
        return sosfilt(self.sos, x, axis=0)

    def reset(self) -> None:
        self.state = self.ACQUIRING
        self.misses = 0
        self.rate = 0.0

    # ----------------------------------------------------------------- step
    def step(self, ring: AudioRing) -> FrameWindow | None:
        if ring.origin is None:
            return None
        if self.state == self.ACQUIRING:
            if not self._acquire(ring):
                return None
        return self._track(ring)

    def _acquire(self, ring: AudioRing) -> bool:
        stop = ring.end
        start = stop - self.acq_len - self.warm
        if start < ring.origin:
            return False
        x, vf = ring.read(start, stop)
        if vf < 0.98:
            return False
        xh = self._hp(x)[self.warm:]
        env = {p: np.abs(self.mf_acq(xh, p)).sum(axis=0) for p in (UP, DOWN)}
        # A real direct path is a compressed pulse (narrow, sidelobes < -27 dB); the opposite sweep
        # leaking through this filter is a broad smear only ~12 dB down.  Keep sharp peaks only, so
        # the comparison below is between true direct paths of each sweep direction.
        sharp = {p: np.where(env[p] >= 4.0 * median_filter(env[p], 241, mode="nearest"), env[p], 0.0)
                 for p in (UP, DOWN)}
        P = self.P
        n_lags = len(env[UP])
        # Require TWO consecutive direct paths one period apart with alternating sweep
        # direction: a noise burst or footstep cannot satisfy that, a real DP pair can.
        best = (-1.0, 0, UP, 0.0)
        for p in (UP, DOWN):
            q_pol = (p ^ 1) if self.cfg.chirp.pattern == "updown" else p
            a = sharp[p][: n_lags - P]
            b = sharp[q_pol][P:]
            score = np.minimum(a, b)
            k = int(np.argmax(score))
            med = 0.5 * (np.median(env[p]) + np.median(env[q_pol])) + 1e-12
            q = score[k] / med
            if score[k] > best[0]:
                best = (score[k], k, p, q)
        _, k, p, q = best
        if best[0] <= 0 or 20 * np.log10(q) < self.cfg.dsp.sync_acquire_db:
            return False
        # each half of the pair must be (close to) the strongest direct path of ITS OWN sweep
        # direction.  (Comparing both with the overall maximum rejected every real pair on the
        # Galaxy S26, whose bottom speaker plays the down-sweep ~10 dB below the earpiece's up-sweep.)
        q_pol = (p ^ 1) if self.cfg.chirp.pattern == "updown" else p
        if sharp[p][k] < 0.5 * sharp[p].max() or sharp[q_pol][k + P] < 0.5 * sharp[q_pol].max():
            return False
        self.n_pred = float(start + self.warm + k)
        self.polarity = p
        self.state = self.TRACKING
        self.misses = 0
        self.rate = 0.0
        self.reacquisitions += 1
        return True

    def _track(self, ring: AudioRing) -> FrameWindow | None:
        n0 = int(round(self.n_pred))
        start = n0 - self.pre - self.search
        stop = start + self.win_len
        if stop > ring.end:
            return None
        # Latency guard: if we fell more than 3 periods behind real time, skip frames.
        behind = ring.end - stop
        if behind > 3 * self.P:
            skip = int(behind // self.P) - 1
            self.n_pred += skip * (self.P + self.rate)
            if self.cfg.chirp.pattern == "updown":
                self.polarity = (self.polarity + skip) % 2
            self.frames_dropped_for_latency += skip
            return self._track(ring)
        if start - self.warm < ring.end - ring.capacity:
            self.reset()
            return None
        # Jitter buffer: a late (re-ordered) Wi-Fi packet leaves a hole in the window; wait up
        # to `jitter_wait` samples of newer audio for it before declaring the samples lost.
        if ring.valid_fraction(start - self.warm, stop) < 1.0 and ring.end < stop + self.jitter_wait:
            return None
        x, vf = ring.read(start - self.warm, stop)
        xh = self._hp(x)[self.warm:]
        y = self.mf(xh, self.polarity)
        env = np.abs(y)
        joint = env.sum(axis=0)
        lo, hi = self.pre, self.pre + 2 * self.search + 1          # search region around prediction
        k = lo + int(np.argmax(joint[lo:hi]))
        q_db = 20 * np.log10(joint[k] / (np.median(joint) + 1e-12))
        self.last_quality_db = float(q_db)
        ok = q_db >= self.cfg.dsp.sync_min_peak_db and vf > 0.5
        n_ch = env.shape[0]
        dp_lag = np.zeros(n_ch)
        dp_amp = np.zeros(n_ch)
        half = self.search
        for ch in range(n_ch):
            a, b = max(k - half, 1), min(k + half + 1, env.shape[1] - 1)
            kc = a + int(np.argmax(env[ch, a:b]))
            dp_lag[ch] = parabolic_peak(env[ch], kc)
            dp_amp[ch] = env[ch, kc]
        if n_ch == 2 and min(dp_amp) > 0:
            # One end emitting: the far microphone's direct path can be ~30 dB down and its own peak
            # is then noise (S26 down-sweep: 29 dB contrast, 7.7-sample lag jitter; the up-sweep at
            # 17 dB contrast measures the geometric 17.7 samples fine, so only override beyond that).  Place it at the geometric delay behind the
            # near microphone instead; this sets both its range zero and its leakage cancellation.
            strong = int(np.argmax(dp_amp))
            if 20 * np.log10(dp_amp[strong] / dp_amp[1 - strong]) >= self.cfg.dsp.far_lag_override_db:
                dp_lag[1 - strong] = dp_lag[strong] + self.far_delay
        if ok:
            k_frac = parabolic_peak(joint, k)
            err = (start + k_frac) - self.n_pred
            self.rate += self.cfg.dsp.sync_pll_rate_gain * err
            self.n_pred += self.cfg.dsp.sync_pll_gain * err
            self.misses = 0
        else:
            self.misses += 1
            # fall back to the predicted direct-path position
            pred_lag = self.n_pred - start
            dp_lag[:] = pred_lag
            if self.misses > self.cfg.dsp.sync_max_misses:
                self.reset()
        frame = FrameWindow(index=self.frame_index, polarity=self.polarity, start=start, y=y,
                            dp_lag=dp_lag, dp_amp=dp_amp,
                            valid_fraction=vf if ok else min(vf, 0.0),
                            last_sample=stop - 1, lock_quality_db=float(q_db))
        self.frame_index += 1
        self.n_pred += self.P + self.rate
        if self.cfg.chirp.pattern == "updown":
            self.polarity ^= 1
        return frame


# ============================================================ CIR features
@dataclass
class Profiles:
    """Per-frame range profiles in *recorded* channel order."""
    polarity: int
    abs_db: np.ndarray            # [ch, R]  dB above clutter floor, clipped to [0, db_ceiling]
    diff_db: np.ndarray           # [ch, R]  dB above slow background, clipped to [0, diff_ceiling]
    floor: np.ndarray             # [ch] linear clutter floor
    residual_dp_db: np.ndarray    # [ch] direct-path suppression achieved (dB, negative is better)
    env: np.ndarray = field(repr=False, default=None)  # [ch, n_lags] cancelled envelope (debug/viz)


class DirectPathTemplate:
    """Calibrated direct-path + self-clutter impulse response (per channel, per polarity).

    Captured with ``daredevil calibrate direct-path``: phone held in walking
    posture, facing an open area, so the template contains the speaker->mic
    leakage, chassis ringing, the hand/case and the user's torso echo.
    """

    def __init__(self, data: dict[int, np.ndarray], pre: int, self_clutter: list[float] | None = None):
        self.data = data          # polarity -> complex [ch, span], DP peak at index `pre`
        self.pre = pre
        self.self_clutter = list(self_clutter or [])   # broadside ranges of the user's own body

    @classmethod
    def load(cls, path) -> "DirectPathTemplate":
        z = np.load(path, allow_pickle=False)
        sc = z["self_clutter"].tolist() if "self_clutter" in z.files else []
        return cls({UP: z["up"], DOWN: z["down"]}, int(z["pre"]), sc)

    def save(self, path, meta: dict | None = None) -> None:
        import json
        np.savez(path, up=self.data[UP], down=self.data[DOWN], pre=self.pre,
                 self_clutter=np.array(self.self_clutter, float), meta=json.dumps(meta or {}))


def _frac_shift(x: np.ndarray, delta: float) -> np.ndarray:
    """Delay a complex sequence by `delta` samples (band-limited, via FFT phase ramp)."""
    n = len(x)
    nf = sfft.next_fast_len(2 * n)
    X = sfft.fft(x, nf)
    f = sfft.fftfreq(nf)
    return sfft.ifft(X * np.exp(-2j * np.pi * f * delta))[:n]


class CIRProcessor:
    def __init__(self, cfg: Config, bank: ChirpBank, sync: FrameSynchronizer,
                 template: DirectPathTemplate | None = None):
        self.cfg = cfg
        self.bank = bank
        self.sync = sync
        self.template = template
        d = cfg.dsp
        self.fs = cfg.audio.sample_rate
        self.c = cfg.geometry.speed_of_sound()
        self.geom = PhoneGeometry.from_config(cfg)
        self.R = d.n_bins()
        self.bin_centers = (np.arange(self.R) + 0.5) * d.range_bin_m
        self.blind = self.bin_centers < d.blind_range_m
        self.floor_sel = self.bin_centers >= 0.3
        self.bg: dict[int, np.ndarray | None] = {UP: None, DOWN: None}
        frames_per_pol_update = 2 if cfg.chirp.pattern == "updown" else 1
        self.bg_alpha = 1.0 - np.exp(-frames_per_pol_update * cfg.chirp.period_s / d.background_tau_s)
        self.hw = bank.mainlobe_halfwidth()
        self.near_lag = int(np.ceil(2 * d.near_zone_m / self.c * self.fs))
        self.dp_len_m: np.ndarray | None = None   # per *recorded* channel, set by set_channel_map

    def set_dp_lengths(self, recorded_dp_len_m: np.ndarray) -> None:
        self.dp_len_m = np.asarray(recorded_dp_len_m, float)

    # ------------------------------------------------------ DP cancellation
    def _cancel_template(self, y: np.ndarray, fw: FrameWindow) -> np.ndarray:
        tpl = self.template.data[fw.polarity]
        out = y.copy()
        for ch in range(y.shape[0]):
            t = tpl[ch]
            k0 = int(np.floor(fw.dp_lag[ch]))
            frac = fw.dp_lag[ch] - k0
            ts = _frac_shift(t, frac)
            a = k0 - self.template.pre
            b = a + len(ts)
            ta, tb = max(0, -a), len(ts) - max(0, b - y.shape[1])
            a, b = max(a, 0), min(b, y.shape[1])
            if b <= a:
                continue
            seg_t = ts[ta:tb]
            # LS complex gain fitted on the direct-path core only
            core = slice(max(0, self.template.pre - ta - self.hw // 2),
                         min(len(seg_t), self.template.pre - ta + self.hw // 2 + 1))
            num = np.vdot(seg_t[core], y[ch, a:b][core])
            den = np.vdot(seg_t[core], seg_t[core]).real + 1e-20
            out[ch, a:b] -= (num / den) * seg_t
        return out

    def _cancel_clean(self, y: np.ndarray, fw: FrameWindow) -> np.ndarray:
        """CLEAN: iteratively subtract ideal compressed pulses inside the near zone."""
        pulse = self.bank.pulse[fw.polarity]
        pc = self.bank.pulse_center
        out = y.copy()
        for ch in range(y.shape[0]):
            lo = max(int(fw.dp_lag[ch]) - 4, 0)
            hi = min(int(fw.dp_lag[ch]) + self.near_lag + 2, y.shape[1] - 1)
            ref = np.abs(out[ch, int(round(fw.dp_lag[ch]))]) + 1e-20
            for _ in range(self.cfg.dsp.clean_iterations):
                env = np.abs(out[ch, lo:hi])
                k = lo + int(np.argmax(env))
                if np.abs(out[ch, k]) < ref * 10 ** (-40 / 20):
                    break
                kf = parabolic_peak(np.abs(out[ch]), k)
                k0 = int(np.floor(kf))
                ps = _frac_shift(pulse, kf - k0)
                a = k0 - pc
                b = a + len(ps)
                pa, pb = max(0, -a), len(ps) - max(0, b - y.shape[1])
                a, b = max(a, 0), min(b, y.shape[1])
                seg = ps[pa:pb]
                core = slice(max(0, k0 - a - self.hw // 2), min(len(seg), k0 - a + self.hw // 2 + 1))
                num = np.vdot(seg[core], out[ch, a:b][core])
                den = np.vdot(seg[core], seg[core]).real + 1e-20
                out[ch, a:b] -= (num / den) * seg
        return out

    # ------------------------------------------------------------- profiles
    def process(self, fw: FrameWindow) -> Profiles:
        y = fw.y
        if self.template is not None:
            yc = self._cancel_template(y, fw)
            yc = self._cancel_clean(yc, fw)        # mop up any residual inside the near zone
        else:
            yc = self._cancel_clean(y, fw)
        env = np.abs(yc)
        n_ch = env.shape[0]
        dp_len = self.dp_len_m if self.dp_len_m is not None else np.full(n_ch, self.cfg.geometry.speaker_mic_offset_m)
        prof = np.empty((n_ch, self.R))
        resid = np.empty(n_ch)
        edges_r = np.arange(self.R + 1) * self.cfg.dsp.range_bin_m
        for ch in range(n_ch):
            lag_edges = fw.dp_lag[ch] + (2 * edges_r - dp_len[ch]) / self.c * self.fs
            starts = np.clip(np.ceil(lag_edges[:-1]).astype(int), 0, env.shape[1] - 1)
            stops = np.clip(np.ceil(lag_edges[1:]).astype(int), 1, env.shape[1])
            stops = np.maximum(stops, starts + 1)
            # max-pool the envelope inside each range bin (no aliasing of narrow peaks)
            if np.all(np.diff(starts) > 0) and stops[-1] < env.shape[1]:
                idx = np.append(starts, stops[-1])
                prof[ch] = np.maximum.reduceat(env[ch], idx)[: self.R]
            else:
                prof[ch] = np.array([env[ch, s:e].max() for s, e in zip(starts, stops)])
            k = int(round(fw.dp_lag[ch]))
            k = min(max(k, 0), env.shape[1] - 1)
            resid[ch] = 20 * np.log10((env[ch, k] + 1e-20) / (fw.dp_amp[ch] + 1e-20))
        floor = np.percentile(prof[:, self.floor_sel], self.cfg.dsp.floor_percentile, axis=1) + 1e-12
        db = 20 * np.log10(prof / floor[:, None] + 1e-12)
        db[:, self.blind] = 0.0
        db = np.clip(db, 0.0, self.cfg.dsp.db_ceiling)
        bg = self.bg[fw.polarity]
        if bg is None or fw.valid_fraction <= 0:
            bg = db.copy() if bg is None else bg
            diff = np.zeros_like(db)
        else:
            diff = np.clip(db - bg, 0.0, self.cfg.dsp.diff_ceiling_db)
            bg = bg + self.bg_alpha * (db - bg)
        self.bg[fw.polarity] = bg
        return Profiles(polarity=fw.polarity, abs_db=db, diff_db=diff, floor=floor,
                        residual_dp_db=resid, env=env)
