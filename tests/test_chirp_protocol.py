import numpy as np
import pytest

from daredevil import protocol as P
from daredevil.chirp import DOWN, UP, ChirpBank, tx_waveform, tx_waveform_continuous


def test_chirp_band_and_sidelobes(cfg):
    b = ChirpBank(cfg)
    assert b.n_chirp == 480 and b.n_period == 1920
    # energy confined to 18-21.5 kHz (Tukey taper keeps audible splatter low)
    spec = np.abs(np.fft.rfft(b.tx[UP], 8192)) ** 2
    f = np.fft.rfftfreq(8192, 1 / 48000)
    inband = spec[(f >= 17500) & (f <= 22000)].sum() / spec.sum()
    assert inband > 0.99
    assert spec[f < 15000].sum() / spec.sum() < 1e-3
    assert b.peak_sidelobe_db(UP) < -25        # Hann receive weighting
    assert b.cross_polarity_db() < -10          # up/down sweeps decorrelate range aliasing
    assert np.isclose(np.abs(b.pulse[UP]).max(), 1.0, atol=1e-3)


def test_continuous_matches_discrete(cfg):
    c = cfg.chirp
    fs = cfg.audio.sample_rate
    t = np.arange(480) / fs
    a = tx_waveform(fs, c.f0_hz, c.f1_hz, c.duration_s, c.taper, c.amplitude)
    bb = tx_waveform_continuous(t, c.f0_hz, c.f1_hz, c.duration_s, c.taper, c.amplitude)
    assert np.max(np.abs(a - bb)) < 1e-3


def test_period_buffer(cfg):
    b = ChirpBank(cfg)
    buf = b.period_buffer()
    assert len(buf) == 2 * 1920
    assert np.allclose(buf[:480], b.tx[UP]) and np.allclose(buf[1920:2400], b.tx[DOWN])
    assert np.all(buf[480:1920] == 0)


def test_protocol_roundtrip():
    smp = (np.arange(480).reshape(240, 2) - 200).astype(np.int16)
    d = P.encode_audio(P.FLAG_LIVE, 7, 3, 123, 4800, 999, smp)
    assert len(d) == 24 + 20 + 960
    pk = P.parse(d)
    assert pk.first_frame == 4800 and pk.capture_ns == 999 and np.array_equal(pk.samples, smp)
    assert pk.header.session == 7 and pk.header.seq == 3 and pk.header.flags == P.FLAG_LIVE
    imu = P.parse(P.encode_imu(0, 1, 2, 3, [1, 2], [10, 11], np.array([[1, 2, 3], [4, 5, 6]], np.float32)))
    assert list(imu.sensor) == [1, 2] and imu.xyz[1, 2] == 6
    ev = P.parse(P.encode_event(0, 1, 2, 3, P.EventCode.MARK, 5, 77, "hi"))
    assert ev.code == 1 and ev.value == 5 and ev.text == "hi"
    js = P.parse(P.encode_json(P.PacketType.HELLO, 0, 1, 2, 3, {"a": 1}))
    assert js.payload == {"a": 1}
    for t, n in ((P.PacketType.SYNC_REQ, 1), (P.PacketType.SYNC_RESP, 3), (P.PacketType.SYNC_REPORT, 4)):
        assert P.parse(P.encode_sync(t, 0, 1, 2, 3, tuple(range(n)))).times == tuple(range(n))
    fr = P.CameraFrame(1, 2, 3, 640, 480, 90, 1, 500.0, 501.0, 320.0, 240.0, b"\xff\xd8jpeg")
    enc = P.encode_frame(fr)
    assert P.decode_frame_body(enc[4:]) == fr


def test_protocol_rejects_garbage():
    with pytest.raises(P.ProtocolError):
        P.parse(b"xxxx" + bytes(40))
    good = P.encode_audio(0, 1, 1, 1, 0, 0, np.zeros((240, 2), np.int16))
    with pytest.raises(P.ProtocolError):
        P.parse(good[:-2])
