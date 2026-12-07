"""Server time base and phone<->server clock synchronisation.

Server time: one high-resolution monotonic counter (``perf_counter_ns``)
anchored once to the wall clock, so it can be compared with the browser's
``Date.now()`` (same PC) for render latency, without wall-clock jumps.

Phone clock: CLOCK_BOOTTIME nanoseconds.  The phone sends SYNC_REQ(t1); the
server answers SYNC_RESP(t1, t2, t3); the phone sends SYNC_REPORT(t1..t4).
Each exchange yields an offset sample ``theta = ((t2-t1) + (t3-t4)) / 2`` and
round-trip ``delta = (t4-t1) - (t3-t2)``.  Wi-Fi delay is asymmetric and bursty,
so only the lowest-RTT exchanges are trusted, and a line ``theta(t) = a + b t``
is fitted through them (crystal drift is 10-50 ppm, i.e. up to 3 ms per minute,
which would otherwise corrupt the network-latency measurement).
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

_EPOCH0 = time.time_ns()
_PERF0 = time.perf_counter_ns()


def server_now_ns() -> int:
    return _EPOCH0 + (time.perf_counter_ns() - _PERF0)


class ClockSync:
    def __init__(self, window: int = 120, keep_fraction: float = 0.3):
        self.samples: deque = deque(maxlen=window)      # (t_phone, theta, rtt)
        self.keep_fraction = keep_fraction
        self.a = 0.0
        self.b = 0.0
        self.t_ref = 0
        self.valid = False
        self.last_rtt_ms = None

    def add(self, t1: int, t2: int, t3: int, t4: int) -> None:
        theta = ((t2 - t1) + (t3 - t4)) / 2.0
        rtt = (t4 - t1) - (t3 - t2)
        if rtt < 0 or rtt > 500e6:
            return
        self.samples.append((t1, theta, rtt))
        self.last_rtt_ms = rtt / 1e6
        self._fit()

    def _fit(self) -> None:
        s = np.array(self.samples, dtype=np.float64)
        if len(s) < 3:
            if len(s):
                self.t_ref = int(s[0, 0])
                self.a, self.b, self.valid = float(s[np.argmin(s[:, 2]), 1]), 0.0, True
            return
        k = max(3, int(len(s) * self.keep_fraction))
        best = s[np.argsort(s[:, 2])[:k]]
        self.t_ref = int(s[0, 0])
        tt = (best[:, 0] - self.t_ref) / 1e9
        if np.ptp(tt) > 5.0:
            self.b, self.a = np.polyfit(tt, best[:, 1], 1)
        else:
            self.a, self.b = float(np.median(best[:, 1])), 0.0
        self.valid = True

    def offset_ns(self, t_phone: int) -> float | None:
        if not self.valid:
            return None
        return self.a + self.b * (t_phone - self.t_ref) / 1e9

    def to_server(self, t_phone: int) -> int | None:
        off = self.offset_ns(t_phone)
        return None if off is None else int(t_phone + off)

    @property
    def drift_ppm(self) -> float:
        return float(self.b / 1e3)          # ns per s -> ppm
