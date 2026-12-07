"""Train DaredevilNet and export it to ONNX for the live server.

    # 1) pre-train on simulation
    python -m training.train --data data/sim --out models/pretrain --epochs 30
    # 2) fine-tune on real pseudo-labelled S26 walks (validation = held-out SESSIONS)
    python -m training.train --data data/real --init models/pretrain/model.pt --out models/s26 \
        --epochs 25 --lr 5e-4 --val-sessions 2
    # 3) run live
    python -m daredevil serve --model models/s26/model.onnx

Outputs: model.pt (weights + config), model.onnx + model.json (feature hash,
metrics) - the server refuses a model whose feature hash differs from its config.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from daredevil.config import Config  # noqa: E402
from daredevil.neural import AUX_FEATURES  # noqa: E402
from training.data import SessionArrays, augment, stack_history  # noqa: E402
from training.model import DaredevilNet, decode, distribution_loss  # noqa: E402


class FrameDataset(Dataset):
    def __init__(self, sessions: list[SessionArrays], history: int, train: bool, seed: int = 0):
        self.s = sessions
        self.K = history
        self.train = train
        self.index = [(si, i) for si, s in enumerate(sessions) for i in range(len(s)) if s.valid[i].any()]
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int):
        si, i = self.index[k]
        s = self.s[si]
        a = stack_history(s.rows, i, self.K)
        x, d, p, v = s.aux[i].copy(), s.dist[i].copy(), s.present[i].copy(), s.valid[i].copy()
        if self.train:
            a, x, d, p, v = augment(a, x, d, p, v, self.rng)
        return (torch.from_numpy(np.ascontiguousarray(a, np.float32)), torch.from_numpy(x),
                torch.from_numpy(np.nan_to_num(d, nan=0.0).astype(np.float32)), torch.from_numpy(p),
                torch.from_numpy(v))


@torch.no_grad()
def evaluate(model, loader, bin_m: float, device) -> dict:
    model.eval()
    tot, n = 0.0, 0
    err = {k: [] for k in range(3)}
    tp, fp, fn, tn = (np.zeros(3) for _ in range(4))
    for a, x, d, p, v in loader:
        a, x, d, p, v = a.to(device), x.to(device), d.to(device), p.to(device), v.to(device)
        logits = model(a, x)
        tot += float(distribution_loss(logits, d, p, v, bin_m)) * len(a)
        n += len(a)
        pres, mu, _ = decode(logits, bin_m)
        det = pres > 0.5
        for j in range(3):
            m = v[:, j]
            tp[j] += float((det[:, j] & p[:, j] & m).sum())
            fp[j] += float((det[:, j] & ~p[:, j] & m).sum())
            fn[j] += float((~det[:, j] & p[:, j] & m).sum())
            tn[j] += float((~det[:, j] & ~p[:, j] & m).sum())
            hit = det[:, j] & p[:, j] & m
            err[j] += (mu[hit, j] - d[hit, j]).abs().cpu().tolist()
    names = ("left", "right", "front")
    out = {"loss": tot / max(n, 1)}
    for j, nm in enumerate(names):
        out[f"{nm}_mae_m"] = float(np.mean(err[j])) if err[j] else None
        out[f"{nm}_recall"] = float(tp[j] / max(tp[j] + fn[j], 1))
        out[f"{nm}_false_pos_rate"] = float(fp[j] / max(fp[j] + tn[j], 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="directories / files of dataset .npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--init", help="model.pt to fine-tune from")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--val-sessions", type=int, default=0, help="hold out this many sessions (default 15%%)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cfg = Config.load(a.config if Path(a.config).exists() else None)
    files = []
    for d in a.data:
        p = Path(d)
        files += sorted(p.glob("*.npz")) if p.is_dir() else [p]
    sessions = [SessionArrays(f) for f in files]
    bad = [s.name for s in sessions if s.feature_hash != cfg.feature_hash()]
    if bad:
        sys.exit(f"feature hash mismatch (rebuild datasets with this config): {bad[:5]}")
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(sessions))
    n_val = a.val_sessions or max(1, int(round(0.15 * len(sessions))))
    val = [sessions[i] for i in order[:n_val]]
    tr = [sessions[i] for i in order[n_val:]] or val
    print(f"{len(tr)} train / {len(val)} val sessions; validation sessions: {[s.name for s in val]}")
    K, R = cfg.neural.history, cfg.dsp.n_bins()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DaredevilNet(K, R, AUX_FEATURES, a.width).to(device)
    if a.init:
        ck = torch.load(a.init, map_location=device)
        model.load_state_dict(ck["state_dict"])
        print(f"initialised from {a.init}")
    dl_tr = DataLoader(FrameDataset(tr, K, True, a.seed), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                       drop_last=True, persistent_workers=a.workers > 0)
    dl_va = DataLoader(FrameDataset(val, K, False), batch_size=a.batch, num_workers=a.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * max(len(dl_tr), 1))
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    for ep in range(a.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for acoustic, aux, d, p, v in dl_tr:
            acoustic, aux, d, p, v = (t.to(device, non_blocking=True) for t in (acoustic, aux, d, p, v))
            with torch.autocast(device.type, enabled=use_amp):
                loss = distribution_loss(model(acoustic, aux), d, p, v, cfg.dsp.range_bin_m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
            nb += 1
        m = evaluate(model, dl_va, cfg.dsp.range_bin_m, device)
        m.update({"epoch": ep, "train_loss": tot / max(nb, 1), "sec": round(time.time() - t0, 1)})
        history.append(m)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}))
        if best is None or m["loss"] < best["loss"]:
            best = m
            torch.save({"state_dict": model.state_dict(), "width": a.width, "history": K, "bins": R,
                        "aux": AUX_FEATURES, "feature_hash": cfg.feature_hash()}, out / "model.pt")
    # ---------------------------------------------------------------- export
    ck = torch.load(out / "model.pt", map_location="cpu")
    model = DaredevilNet(K, R, AUX_FEATURES, a.width)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    torch.onnx.export(model, (torch.zeros(1, 4 * K, R), torch.zeros(1, AUX_FEATURES)), str(out / "model.onnx"),
                      input_names=["acoustic", "aux"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"acoustic": {0: "B"}, "aux": {0: "B"}, "logits": {0: "B"}})
    meta = {"feature_hash": cfg.feature_hash(), "history": K, "bins": R, "aux": AUX_FEATURES, "width": a.width,
            "best_val": best, "train_sessions": [s.name for s in tr], "val_sessions": [s.name for s in val],
            "sources": sorted({s.source for s in sessions}), "epochs": a.epochs, "created": time.time()}
    (out / "model.json").write_text(json.dumps(meta, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    # sanity check: ONNX Runtime output equals PyTorch output
    try:
        import onnxruntime as ort
        xa, xx = torch.rand(2, 4 * K, R), torch.rand(2, AUX_FEATURES)
        ref = model(xa, xx).detach().numpy()
        got = ort.InferenceSession(str(out / "model.onnx")).run(["logits"], {"acoustic": xa.numpy(), "aux": xx.numpy()})[0]
        print(f"ONNX parity max |diff| = {np.abs(ref - got).max():.2e}")
    except ImportError:
        pass
    print(f"exported {out / 'model.onnx'}  best val: {best}")


if __name__ == "__main__":
    main()
