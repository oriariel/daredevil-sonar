"""Cross-language check: Android Kotlin core (Chirp.kt, Protocol.kt) vs the Python server.

Compiles the pure-Kotlin core with a local Kotlin compiler if one is available
(set KOTLIN_COMPILER_CP to the compiler classpath, or have Gradle 8.x installed
at /opt/gradle-*); skipped otherwise.
"""
import glob
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from daredevil import protocol as P
from daredevil.chirp import DOWN, UP, ChirpBank

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "android/app/src/main/java/com/daredevil/sonar/core"
DUMP = ROOT / "android/app/src/test/java/com/daredevil/sonar/core/ParityDump.kt"


def _compiler():
    cp = os.environ.get("KOTLIN_COMPILER_CP")
    if cp:
        return cp, os.environ.get("KOTLIN_STDLIB", "")
    libs = sorted(glob.glob("/opt/gradle-*/lib"))
    for lib in libs:
        if glob.glob(f"{lib}/kotlin-compiler-embeddable-*.jar"):
            return ":".join(glob.glob(f"{lib}/*.jar")), glob.glob(f"{lib}/kotlin-stdlib-[0-9]*.jar")[0]
    return None, None


@pytest.fixture(scope="module")
def dump(tmp_path_factory):
    cp, std = _compiler()
    if not cp:
        pytest.skip("no Kotlin compiler available")
    out = tmp_path_factory.mktemp("kt")
    cls = out / "classes"
    r = subprocess.run(["java", "-cp", cp, "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler", str(CORE / "Protocol.kt"),
                        str(CORE / "Chirp.kt"), str(DUMP), "-d", str(cls), "-no-reflect", "-no-stdlib", "-cp", std],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    r = subprocess.run(["java", "-cp", f"{cls}:{std}", "com.daredevil.sonar.core.ParityDumpKt", str(out / "d")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return out / "d"


def test_chirp_parity(dump, cfg):
    b = ChirpBank(cfg)
    up = np.loadtxt(dump / "up.txt")
    down = np.loadtxt(dump / "down.txt")
    assert np.max(np.abs(up - b.tx[UP])) < 1e-9 and np.max(np.abs(down - b.tx[DOWN])) < 1e-9
    alt = np.loadtxt(dump / "loop_alternate.txt").reshape(-1, 2)
    mono = b.period_buffer()
    s16 = np.round(mono * 32767).astype(int)
    assert alt.shape == (2 * 1920, 2)
    assert np.array_equal(alt[:1920, 0], s16[:1920]) and np.all(alt[:1920, 1] == 0)    # up on left channel
    assert np.array_equal(alt[1920:, 1], s16[1920:]) and np.all(alt[1920:, 0] == 0)    # down on right channel
    both = np.loadtxt(dump / "loop_both.txt").reshape(-1, 2)
    assert np.array_equal(both[:, 0], s16) and np.array_equal(both[:, 1], s16)


def test_protocol_parity(dump):
    a = P.parse((dump / "audio.bin").read_bytes())
    assert a.header.flags == P.FLAG_LIVE and a.header.session == 7 and a.header.seq == 3 and a.header.t_send_ns == 123
    assert a.first_frame == 4800 and a.capture_ns == 999
    assert np.array_equal(a.samples.reshape(-1), np.arange(480) - 200)
    i = P.parse((dump / "imu.bin").read_bytes())
    assert list(i.sensor) == [1, 2] and list(i.t_ns) == [10, 11] and np.allclose(i.xyz, [[1, 2, 3], [4, 5, 6]])
    e = P.parse((dump / "event.bin").read_bytes())
    assert (e.code, e.value, e.t_ns, e.text) == (1, 5, 77, "hi")
    h = P.parse((dump / "hello.bin").read_bytes())
    assert h.payload == {"a": 1} and h.header.flags == P.FLAG_COLLECT
    s = P.parse((dump / "sync.bin").read_bytes())
    assert s.times == (1, 2, 3, 4) and s.header.ptype == P.PacketType.SYNC_REPORT
    raw = (dump / "frame.bin").read_bytes()
    f = P.decode_frame_body(raw[4:])
    assert (f.width, f.height, f.rotation_deg, f.fx, f.cy, f.jpeg) == (640, 480, 90, 500.0, 240.0, b"\xff\xd8\x01\x02")
    assert (dump / "sync_resp_parsed.txt").read_text() == "10,20,30"
