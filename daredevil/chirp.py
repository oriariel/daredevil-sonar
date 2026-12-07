"""Chirp (LFM sweep) design shared by the phone, the simulator and the server.

The phone plays a *static looping* buffer of two periods: an up-sweep
(18 -> 21.5 kHz) followed by silence, then a down-sweep (21.5 -> 18 kHz)
followed by silence.  Alternating sweep direction gives two benefits:

* the cross-correlation between an up and a down sweep is low, so late
  reverberation from the previous chirp (range aliasing beyond 6.9 m) is
  suppressed by ~15 dB instead of folding back as a ghost echo;
* LFM range-Doppler coupling biases the range of a moving reflector by
  ``f_d * T / B`` with opposite sign for up and down sweeps, so the bias
  averages out over two consecutive frames (and in the tracker).

The Android client re-implements :func:`tx_waveform` in Kotlin
(``ChirpGenerator.kt``); ``tests/test_kotlin_parity.py`` checks both produce the
same samples.
"""
from __future__ import annotations

import numpy as np
from scipy.signal.windows import hann, tukey

from .config import Config

UP, DOWN = 0, 1


def tx_waveform(fs: int, f_start: float, f_end: float, duration_s: float, taper: float,
                amplitude: float) -> np.ndarray:
    """Tukey-tapered linear FM sweep, float64 in [-amplitude, amplitude]."""
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    k = (f_end - f_start) / duration_s
    phase = 2.0 * np.pi * (f_start * t + 0.5 * k * t * t)
    return amplitude * tukey(n, taper) * np.sin(phase)


def tx_waveform_continuous(t: np.ndarray, f_start: float, f_end: float, duration_s: float,
                           taper: float, amplitude: float,
                           tilt_db: float = 0.0, fs: int = 48_000) -> np.ndarray:
    """Same sweep evaluated at arbitrary (fractional) times ``t`` in seconds.

    Used by the simulator for exact fractional delays and Doppler time-warping.
    ``tilt_db`` applies a linear-in-frequency amplitude slope that models the
    loudspeaker's high-frequency roll-off (because instantaneous frequency is
    linear in time for an LFM sweep).
    """
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros_like(t)
    inside = (t >= 0.0) & (t < duration_s)
    if not np.any(inside):
        return out
    ti = t[inside]
    k = (f_end - f_start) / duration_s
    phase = 2.0 * np.pi * (f_start * ti + 0.5 * k * ti * ti)
    # continuous version of scipy's symmetric Tukey window (sample k -> x = k / (n - 1))
    n = int(round(duration_s * fs))
    x = np.clip(ti / ((n - 1) / fs), 0.0, 1.0)
    w = np.ones_like(x)
    if taper > 0:
        edge = taper / 2.0
        lo = x < edge
        hi = x > 1.0 - edge
        w[lo] = 0.5 * (1 - np.cos(np.pi * x[lo] / edge))
        w[hi] = 0.5 * (1 - np.cos(np.pi * (1.0 - x[hi]) / edge))
    if tilt_db:
        f_inst = f_start + k * ti
        frac = (f_inst - min(f_start, f_end)) / abs(f_end - f_start)
        w = w * 10.0 ** (-tilt_db * frac / 20.0)
    out[inside] = amplitude * w * np.sin(phase)
    return out


class ChirpBank:
    """TX waveforms, receive templates and compressed-pulse models for both polarities."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        c = cfg.chirp
        self.fs = cfg.audio.sample_rate
        self.n_chirp = c.n_chirp(self.fs)
        self.n_period = c.n_period(self.fs)
        self.sweeps = {UP: (c.f0_hz, c.f1_hz), DOWN: (c.f1_hz, c.f0_hz)}
        self.tx = {p: tx_waveform(self.fs, a, b, c.duration_s, c.taper, c.amplitude)
                   for p, (a, b) in self.sweeps.items()}
        self.template: dict[int, np.ndarray] = {}
        self.template_energy: dict[int, float] = {}
        rx_w = hann(self.n_chirp, sym=False) if c.rx_window == "hann" else np.ones(self.n_chirp)
        for p, s in self.tx.items():
            analytic = _analytic(s * rx_w)
            self.template[p] = analytic
            # Normalise so that a received copy g*s(t - tau) yields |y(tau)| == |g|.
            self.template_energy[p] = float(np.sum(s * (s * rx_w)))
        # Compressed-pulse model (matched-filter output of the ideal TX), centred at index `pulse_center`.
        self.pulse: dict[int, np.ndarray] = {}
        self.pulse_center = self.n_chirp - 1
        for p, s in self.tx.items():
            # Real input, analytic template -- exactly what the runtime matched filter computes.
            # np.correlate(a, v)[k] = sum_n a[n+k] conj(v[n]); 'full' index n-1 is zero lag.
            full = np.correlate(s.astype(complex), self.template[p], mode="full")
            self.pulse[p] = full / self.template_energy[p]

    def period_buffer(self) -> np.ndarray:
        """Two-period mono loop buffer the phone plays: [up, silence, down, silence]."""
        buf = np.zeros(2 * self.n_period)
        buf[: self.n_chirp] = self.tx[UP]
        buf[self.n_period: self.n_period + self.n_chirp] = self.tx[DOWN]
        return buf

    def polarity_of_frame(self, k: int, k0_polarity: int) -> int:
        return (k0_polarity + k) % 2 if self.cfg.chirp.pattern == "updown" else UP

    # ------------------------------------------------------------ diagnostics
    def mainlobe_halfwidth(self, p: int = UP) -> int:
        """Samples from the compressed-pulse peak to its first null."""
        env = np.abs(self.pulse[p])
        c = self.pulse_center
        k = c + 1
        while k + 1 < len(env) and env[k + 1] < env[k]:
            k += 1
        return k - c

    def peak_sidelobe_db(self, p: int = UP) -> float:
        """Peak sidelobe level outside the main lobe, relative to the peak (dB)."""
        env = np.abs(self.pulse[p])
        c = self.pulse_center
        h = self.mainlobe_halfwidth(p)
        side = np.concatenate([env[: c - h], env[c + h + 1:]])
        return float(20 * np.log10(side.max() / env[c]))

    def cross_polarity_db(self) -> float:
        """Peak of |up (x) down-template| relative to the matched peak (aliasing suppression)."""
        cross = np.abs(np.correlate(self.tx[UP].astype(complex), self.template[DOWN], mode="full"))
        cross /= self.template_energy[DOWN]
        return float(20 * np.log10(cross.max() / np.abs(self.pulse[UP]).max()))


def _analytic(x: np.ndarray) -> np.ndarray:
    """Analytic signal via FFT (equivalent to scipy.signal.hilbert, kept local for speed)."""
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[0] = 1
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h)
