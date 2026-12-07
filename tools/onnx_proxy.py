"""Dependency-free ONNX writer used for tests and latency benchmarking.

Why: the production model is exported from PyTorch (training/train.py ->
torch.onnx.export).  To test the ONNX Runtime integration and measure
inference latency on machines *without* PyTorch (CI, the Docker runtime image),
this module hand-encodes ONNX protobufs for

* ``build_constant_model``: a tiny graph whose logits are a fixed bias - a
  known answer for end-to-end pipeline tests;
* ``build_architecture_proxy``: the exact DaredevilNet layer graph (same convs,
  strides, dilations, FiLM, U-Net skips, pooled absent head; BatchNorm folded
  into conv biases, GELU as erf) with random weights - the same FLOPs and
  memory traffic as the trained model, so its ONNX Runtime latency is the
  latency the trained model will have.

Usage:  python tools/onnx_proxy.py --out /tmp/proxy.onnx && python -m daredevil bench --model /tmp/proxy.onnx
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

FLOAT, INT64 = 1, 7


# ------------------------------------------------------------ protobuf wire
def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field: int, wt: int) -> bytes:
    return _varint((field << 3) | wt)


def f_int(field: int, v: int) -> bytes:
    return _key(field, 0) + _varint(int(v))


def f_bytes(field: int, b: bytes) -> bytes:
    return _key(field, 2) + _varint(len(b)) + b


def f_str(field: int, s: str) -> bytes:
    return f_bytes(field, s.encode())


def f_float(field: int, v: float) -> bytes:
    return _key(field, 5) + struct.pack("<f", v)


# ---------------------------------------------------------------- messages
def tensor(name: str, arr: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr)
    dt = FLOAT if arr.dtype == np.float32 else INT64
    msg = b"".join(f_int(1, d) for d in arr.shape) + f_int(2, dt) + f_str(8, name) + f_bytes(9, arr.tobytes())
    return msg


def value_info(name: str, shape: list, elem: int = FLOAT) -> bytes:
    dims = b"".join(f_bytes(1, f_str(2, d) if isinstance(d, str) else f_int(1, d)) for d in shape)
    tensor_type = f_int(1, elem) + f_bytes(2, dims)
    return f_str(1, name) + f_bytes(2, f_bytes(1, tensor_type))


def attr(name: str, v) -> bytes:
    if isinstance(v, float):
        return f_str(1, name) + f_float(2, v) + f_int(20, 1)
    if isinstance(v, int):
        return f_str(1, name) + f_int(3, v) + f_int(20, 2)
    if isinstance(v, (list, tuple)):
        return f_str(1, name) + b"".join(f_int(8, int(x)) for x in v) + f_int(20, 7)
    if isinstance(v, str):
        return f_str(1, name) + f_bytes(4, v.encode()) + f_int(20, 3)
    raise TypeError(v)


def node(op: str, inputs: list[str], outputs: list[str], name: str, **attrs) -> bytes:
    return (b"".join(f_str(1, i) for i in inputs) + b"".join(f_str(2, o) for o in outputs) + f_str(3, name)
            + f_str(4, op) + b"".join(f_bytes(5, attr(k, v)) for k, v in attrs.items()))


class Graph:
    def __init__(self):
        self.nodes: list[bytes] = []
        self.inits: list[bytes] = []
        self.n = 0

    def const(self, arr: np.ndarray, hint: str = "c") -> str:
        self.n += 1
        name = f"{hint}_{self.n}"
        self.inits.append(tensor(name, arr))
        return name

    def op(self, op: str, inputs: list[str], hint: str = "t", **attrs) -> str:
        self.n += 1
        out = f"{hint}_{self.n}"
        self.nodes.append(node(op, inputs, [out], f"n{self.n}", **attrs))
        return out

    def model(self, inputs: list[bytes], outputs: list[bytes], opset: int = 17) -> bytes:
        g = (b"".join(f_bytes(1, n) for n in self.nodes) + f_str(2, "daredevil")
             + b"".join(f_bytes(5, i) for i in self.inits) + b"".join(f_bytes(11, i) for i in inputs)
             + b"".join(f_bytes(12, o) for o in outputs))
        return f_int(1, 8) + f_str(2, "daredevil-onnx-proxy") + f_bytes(7, g) + f_bytes(8, f_str(1, "") + f_int(2, opset))


# ------------------------------------------------------------------ models
def build_constant_model(history: int, n_bins: int, aux_dim: int, bias: np.ndarray) -> bytes:
    """logits = 0 * f(acoustic, aux) + bias   (bias: [3, n_bins+1])."""
    g = Graph()
    flat = g.op("Flatten", ["acoustic"], axis=1)
    w = g.const(np.zeros((4 * history * n_bins, 3 * (n_bins + 1)), np.float32), "w")
    wa = g.const(np.zeros((aux_dim, 3 * (n_bins + 1)), np.float32), "wa")
    y = g.op("Add", [g.op("MatMul", [flat, w]), g.op("MatMul", ["aux", wa])])
    y = g.op("Add", [y, g.const(bias.reshape(-1).astype(np.float32), "b")])
    out = g.op("Reshape", [y, g.const(np.array([-1, 3, n_bins + 1], np.int64), "shape")])
    g.nodes.append(node("Identity", [out], ["logits"], "out"))
    return g.model([value_info("acoustic", ["B", 4 * history, n_bins]), value_info("aux", ["B", aux_dim])],
                   [value_info("logits", ["B", 3, n_bins + 1])])


def build_architecture_proxy(history: int = 8, n_bins: int = 160, aux_dim: int = 10, width: int = 64,
                             seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    g = Graph()
    w = width

    def conv(x, cin, cout, k, stride=1, dil=1):
        W = g.const((rng.standard_normal((cout, cin, k)) / np.sqrt(cin * k)).astype(np.float32), "W")
        B = g.const(np.zeros(cout, np.float32), "B")          # BatchNorm folded into the bias
        y = g.op("Conv", [x, W, B], kernel_shape=[k], strides=[stride], dilations=[dil],
                 pads=[(k // 2) * dil, (k // 2) * dil])
        return gelu(y)

    def gelu(x):
        e = g.op("Erf", [g.op("Div", [x, g.const(np.array(np.sqrt(2), np.float32), "s2")])])
        return g.op("Mul", [g.op("Mul", [x, g.op("Add", [e, g.const(np.array(1, np.float32), "one")])]),
                            g.const(np.array(0.5, np.float32), "half")])

    def linear(x, cin, cout):
        W = g.const((rng.standard_normal((cin, cout)) / np.sqrt(cin)).astype(np.float32), "L")
        return g.op("Add", [g.op("MatMul", [x, W]), g.const(np.zeros(cout, np.float32), "lb")])

    def up2(x):
        return g.op("Resize", [x, "", g.const(np.array([1, 1, 2], np.float32), "sc")], mode="nearest")

    ax = g.const(np.array([2], np.int64), "ax")
    x0 = conv(conv("acoustic", 4 * history, w, 7), w, w, 5)
    x1 = conv(x0, w, 2 * w, 5, stride=2)
    x2 = conv(x1, 2 * w, 2 * w, 5, stride=2)
    film = linear("aux", aux_dim, 4 * w)
    gam = g.op("Slice", [film, g.const(np.array([0], np.int64)), g.const(np.array([2 * w], np.int64)),
                         g.const(np.array([1], np.int64))])
    bet = g.op("Slice", [film, g.const(np.array([2 * w], np.int64)), g.const(np.array([4 * w], np.int64)),
                         g.const(np.array([1], np.int64))])
    one = g.const(np.array(1, np.float32), "one")
    x2 = g.op("Add", [g.op("Mul", [x2, g.op("Unsqueeze", [g.op("Add", [gam, one]), ax])]),
                      g.op("Unsqueeze", [bet, ax])])
    x2 = g.op("Add", [conv(conv(x2, 2 * w, 2 * w, 3, dil=2), 2 * w, 2 * w, 3, dil=4), x2])
    gvec = g.op("Concat", [g.op("ReduceMean", [x2], axes=[2], keepdims=0),
                           g.op("ReduceMax", [x2], axes=[2], keepdims=0), "aux"], axis=1)
    u1 = conv(g.op("Concat", [up2(x2), x1], axis=1), 4 * w, 2 * w, 3)
    u2 = conv(g.op("Concat", [up2(u1), x0], axis=1), 3 * w, w, 3)
    Wh = g.const((rng.standard_normal((3, w, 1)) / np.sqrt(w)).astype(np.float32), "Wh")
    per_bin = g.op("Conv", [u2, Wh, g.const(np.zeros(3, np.float32), "bh")], kernel_shape=[1])
    a = linear(gelu(linear(gvec, 4 * w + aux_dim, 2 * w)), 2 * w, 3)
    a = g.op("Unsqueeze", [a, ax])
    out = g.op("Concat", [per_bin, a], axis=2)
    g.nodes.append(node("Identity", [out], ["logits"], "out"))
    return g.model([value_info("acoustic", ["B", 4 * history, n_bins]), value_info("aux", ["B", aux_dim])],
                   [value_info("logits", ["B", 3, n_bins + 1])])


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from daredevil.config import Config
    from daredevil.neural import AUX_FEATURES
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/proxy_random.onnx")
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = Config.load(a.config)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build_architecture_proxy(cfg.neural.history, cfg.dsp.n_bins(), AUX_FEATURES))
    out.with_suffix(".json").write_text(json.dumps({"feature_hash": cfg.feature_hash(), "proxy": True,
                                                    "note": "random weights - latency benchmarking only"}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
