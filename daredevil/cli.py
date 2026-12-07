"""Command-line entry point:  ``python -m daredevil <command> ...``  (or ``daredevil ...``).

    serve        run the live compute server + visualiser
    sim-phone    stream a simulated walk to a running server (demo / test without a phone)
    simulate     render a simulated session to disk (packets.bin + gt.csv) and process it
    replay       re-run the pipeline over a recorded session (new config / model / calibration)
    calibrate    direct-path | channels | range-offset | step-length
    evaluate     corridor | door | doorway | obstacle | latency | sim
    bench        per-stage compute latency on simulated data
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from .config import Config

DEVICE_YAML = Path("calibration/device.yaml")


def load_config(args) -> Config:
    overrides: dict = {}
    if DEVICE_YAML.exists() and not getattr(args, "no_device", False):
        overrides = _deep_merge(overrides, yaml.safe_load(DEVICE_YAML.read_text()) or {})
    for kv in getattr(args, "set", None) or []:
        key, val = kv.split("=", 1)
        node = overrides
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return Config.load(getattr(args, "config", None), overrides)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def _template(cfg: Config, path: str | None):
    from .dsp import DirectPathTemplate
    p = Path(path or cfg.server.calibration_path)
    if p.exists():
        logging.info("loaded direct-path calibration %s", p)
        return DirectPathTemplate.load(p)
    logging.warning("no calibration at %s - using the CLEAN fallback (run `daredevil calibrate direct-path`)", p)
    return None


def _write_device_yaml(update: dict) -> None:
    DEVICE_YAML.parent.mkdir(parents=True, exist_ok=True)
    cur = yaml.safe_load(DEVICE_YAML.read_text()) if DEVICE_YAML.exists() else {}
    DEVICE_YAML.write_text(yaml.safe_dump(_deep_merge(cur or {}, update), sort_keys=False))
    print(f"updated {DEVICE_YAML}")


# ==================================================================== commands
def cmd_serve(args) -> None:
    from .server import SonarServer
    cfg = load_config(args)
    srv = SonarServer(cfg, template=_template(cfg, args.calibration), model_path=args.model,
                      record=not args.no_record)
    try:
        asyncio.run(srv.serve_forever())
    except KeyboardInterrupt:
        pass


def cmd_sim_phone(args) -> None:
    from .sim.acoustics import DeviceModel
    from .sim.phone import stream_live
    from .sim.scenarios import make_scenario, render_session
    cfg = load_config(args)
    dev = DeviceModel.from_config(cfg, emitters=args.tx)
    print(f"rendering scenario '{args.scenario}' ...")
    sess = render_session(make_scenario(args.scenario, cfg, args.seed), cfg, args.seed, device=dev)
    print(f"streaming to {args.host}:{args.port} in real time (Ctrl+C to stop)")
    try:
        asyncio.run(stream_live(sess, cfg, args.host, args.port, loop_forever=args.loop))
    except KeyboardInterrupt:
        pass


def simulate_session(cfg: Config, scenario: str, out: Path, seed: int = 0, tx: str = "alternate",
                     template=None, model_path=None, process: bool = True) -> Path:
    """Render a scenario into a session folder exactly as the live server would record it."""
    from .clock import ClockSync
    from .session import replay, write_packets
    from .sim.acoustics import DeviceModel
    from .sim.phone import session_packets
    from .sim.scenarios import make_scenario, render_session
    out.mkdir(parents=True, exist_ok=True)
    dev = DeviceModel.from_config(cfg, emitters=tx)
    spec = make_scenario(scenario, cfg, seed)
    sess = render_session(spec, cfg, seed, device=dev)
    pk = session_packets(sess, cfg, seed=seed)
    server_offset = 1_700_000_000 * 10 ** 9            # fake server epoch: recv = phone time + offset + delay
    write_packets(out / "packets.bin", [(tp.t_send_phone + server_offset + tp.net_delay_ns, tp.data) for tp in pk])
    with open(out / "events.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_phone_ns", "t_recv_ns", "code", "value", "text"])
        for t, code, value in sess.events:
            w.writerow([sess.phone_ns(t), sess.phone_ns(t) + server_offset, code, value, ""])
    with open(out / "gt.csv", "w", newline="") as fh:
        keys = ["t_phone_ns", "d_left", "d_right", "d_front", "left_present", "right_present", "front_present",
                "x", "y", "yaw", "speed", "corridor_width", "polarity"]
        w = csv.writer(fh)
        w.writerow(keys)
        for g in sess.gt:
            w.writerow([sess.phone_ns(g["t"])] + [g[k] for k in keys[1:]])
    meta = {"simulated": True, "scenario": scenario, "seed": seed, "tx": tx, "scenario_meta": sess.meta,
            "config": cfg.to_dict(), "feature_hash": cfg.feature_hash()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if scenario == "corridor_walk":
        (out / "gt_corridor.yaml").write_text(yaml.safe_dump(
            {"corridor_width_m": sess.meta["corridor_width"], "trim_s": 0.4, "segments": sess.meta["segments"]}))
    if process:
        pl, outs = replay(out, cfg, template=template, model_path=model_path)
        _write_estimates(out / "estimates.csv", [o.state for o in outs])
    return out


def _write_estimates(path: Path, states: list[dict]) -> None:
    from .session import ESTIMATE_COLUMNS, flatten_state
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, ESTIMATE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for s in states:
            w.writerow(flatten_state(s))


def cmd_simulate(args) -> None:
    cfg = load_config(args)
    tpl = None
    if not args.no_calibration:
        cal_dir = Path(args.out).parent / "sim_calibration"
        cal_path = cal_dir / "device_sim.npz"
        if not cal_path.exists():
            simulate_session(cfg, "calibration", cal_dir, seed=11, tx=args.tx, process=False)
            _calibrate_dp(cfg, cal_dir, cal_path)
        from .dsp import DirectPathTemplate
        tpl = DirectPathTemplate.load(cal_path)
    out = simulate_session(cfg, args.scenario, Path(args.out), args.seed, args.tx, tpl, args.model)
    print(f"wrote {out}")


def cmd_replay(args) -> None:
    from .session import replay
    cfg = load_config(args)
    t0 = time.time()
    pl, outs = replay(args.session, cfg, template=_template(cfg, args.calibration), model_path=args.model)
    name = args.out or "estimates_replay.csv"
    _write_estimates(Path(args.session) / name, [o.state for o in outs])
    print(f"{len(outs)} frames in {time.time() - t0:.1f} s -> {Path(args.session) / name}  (mode={pl.mode})")


def _calibrate_dp(cfg: Config, session: Path, out: Path) -> dict:
    from .calibration import calibrate_from_audio
    from .geometry import top_end_is_left
    from .session import load_audio_imu
    data = load_audio_imu(session)
    top_left = True
    imu = data["imu"]
    if imu:
        acc = imu["xyz"][imu["sensor"] == 1]
        if len(acc):
            tl = top_end_is_left(np.median(acc, axis=0), cfg.geometry.screen_faces_user)
            top_left = True if tl is None else tl
    tpl, report = calibrate_from_audio(data["audio"], cfg, top_left=top_left)
    out.parent.mkdir(parents=True, exist_ok=True)
    tpl.save(out, meta={"session": str(session), "report": report, "feature_hash": cfg.feature_hash()})
    return report


def cmd_calibrate(args) -> None:
    cfg = load_config(args)
    sess = Path(args.session)
    if args.what == "direct-path":
        out = Path(args.out or cfg.server.calibration_path)
        report = _calibrate_dp(cfg, sess, out)
        print(json.dumps(report, indent=2))
        print(f"saved {out}")
        if report.get("pseudo_stereo_suspected"):
            print("WARNING: the two channels look identical - left/right discrimination is impossible. "
                  "Try another audio source in the app (UNPROCESSED -> CAMCORDER).")
    elif args.what == "channels":
        from .calibration import top_mic_channel_from_rub
        from .session import load_audio_imu
        data = load_audio_imu(sess)
        ch, ratio = top_mic_channel_from_rub(data["audio"], cfg.audio.sample_rate)
        print(f"top (earpiece-end) microphone = recorded channel {ch}  ({ratio:.1f} dB louder)")
        if ratio < 6:
            print("WARNING: weak contrast; rub closer to the top microphone hole and repeat")
        _write_device_yaml({"geometry": {"top_mic_channel": ch}})
    elif args.what == "range-offset":
        from .calibration import range_offset_from_session
        if args.left is None and args.right is None:
            sys.exit("give the tape-measured distances, e.g. --left 1.00 --right 1.60 (phone centre to wall, m)")
        cfg.geometry.range_offset_m = 0.0
        rep = range_offset_from_session(sess, cfg, _template(cfg, None), args.left, args.right)
        for e in rep["echoes"]:
            print(f"  {e['side']:5s} wall, {e['emitter']:9s} frames, mic {e['mic']}: expected {e['expected_m']:.3f} m, "
                  f"measured {e['measured_m']:.3f} m ({e['echo_db']:.0f} dB) -> bias {100 * e['bias_m']:+.1f} cm")
        off = rep["range_offset_m"]
        print(f"range offset = {100 * off:+.1f} cm (median of {len(rep['echoes'])} echoes)")
        spread = max(e["bias_m"] for e in rep["echoes"]) - min(e["bias_m"] for e in rep["echoes"])
        if spread > 0.05:
            print(f"WARNING: the echoes disagree by {100 * spread:.0f} cm - re-check the tape measurements")
        _write_device_yaml({"geometry": {"range_offset_m": off}})
    elif args.what == "step-length":
        from .imu import ImuProcessor
        from .session import load_audio_imu
        data = load_audio_imu(sess)
        imu = data["imu"]
        proc = ImuProcessor(cfg)
        for s, t, v in zip(imu["sensor"], imu["t_ns"], imu["xyz"]):
            proc.push(int(s), int(t), v)
        est = float(np.linalg.norm(proc.state.pos_xy))
        if est <= 0:
            sys.exit("no steps detected")
        k = cfg.imu.weinberg_k * args.distance / est
        print(f"steps={proc.state.step_count} PDR distance={est:.2f} m (true {args.distance} m) -> weinberg_k={k:.3f}")
        _write_device_yaml({"imu": {"weinberg_k": round(k, 4)}})


def cmd_evaluate(args) -> None:
    from . import evaluate as E
    est = args.estimates
    if args.what == "corridor":
        gt = args.gt or str(Path(args.session) / "gt_corridor.yaml")
        E.corridor(args.session, gt, est)
    elif args.what == "door":
        E.door(args.session, args.stop, est)
    elif args.what == "doorway":
        E.door(args.session, estimates=est, doorway=True)
    elif args.what == "obstacle":
        E.obstacle(args.session, est)
    elif args.what == "latency":
        E.latency(args.session, est)
    elif args.what == "sim":
        evaluate_sim(args.session, est)


def evaluate_sim(session, estimates="estimates.csv") -> dict:
    """Compare a simulated session's estimates with the simulator's exact ground truth."""
    from .evaluate import load
    d, est, _ = load(session, estimates)
    with open(Path(session) / "gt.csv") as fh:
        rows = list(csv.DictReader(fh))
    gt_t = np.array([float(r["t_phone_ns"]) for r in rows])
    res = {}
    t = est["t_phone_ns"]
    idx = np.clip(np.searchsorted(gt_t, t), 0, len(gt_t) - 1)
    for side in ("left", "right"):
        g = np.array([float(rows[i][f"d_{side}"]) if rows[i][f"{side}_present"] == "True" else np.nan for i in idx])
        e = est[f"d_{side}"]
        have = np.isfinite(g)
        err = np.abs(e[have] - g[have])
        res[f"{side}_coverage"] = float(np.mean(np.isfinite(err))) if have.any() else None
        err = err[np.isfinite(err)]
        res[f"{side}_mae_m"] = float(err.mean()) if len(err) else None
        res[f"{side}_p90_m"] = float(np.percentile(err, 90)) if len(err) else None
    gf = np.array([float(rows[i]["d_front"]) for i in idx])
    ef = est["d_front"]
    present = gf <= 3.8
    hit = present & np.isfinite(ef)
    res["front_detect_rate"] = float(hit.sum() / max(present.sum(), 1)) if present.any() else None
    res["front_mae_when_detected_m"] = float(np.mean(np.abs(ef[hit] - gf[hit]))) if hit.any() else None
    absent = ~present
    res["front_false_alarm_rate"] = float(np.mean(np.isfinite(ef[absent]) & (ef[absent] < 2.0))) if absent.any() else None
    print(json.dumps(res, indent=2))
    (Path(session) / "eval_sim.json").write_text(json.dumps(res, indent=2))
    return res


def cmd_bench(args) -> None:
    from .chirp import ChirpBank
    cfg = load_config(args)
    root = Path(args.workdir)
    tpl_path = root / "sim_calibration" / "device_sim.npz"
    if not tpl_path.exists():
        simulate_session(cfg, "calibration", root / "sim_calibration", seed=11, process=False)
        _calibrate_dp(cfg, root / "sim_calibration", tpl_path)
    from .dsp import DirectPathTemplate
    from .session import replay
    out = root / f"bench_{args.scenario}"
    simulate_session(cfg, args.scenario, out, 0, "alternate", process=False)
    pl, outs = replay(out, cfg, template=DirectPathTemplate.load(tpl_path), model_path=args.model)
    lat = [o.state["latency"] for o in outs[25:]]
    print(f"{len(outs)} frames, mode={pl.mode}, chirp TB={cfg.chirp.duration_s * (cfg.chirp.f1_hz - cfg.chirp.f0_hz):.0f}, "
          f"PSL={ChirpBank(cfg).peak_sidelobe_db():.1f} dB")
    print("| Stage (server compute) | p50 (ms) | p95 (ms) | p99 (ms) |\n|---|---|---|---|")
    for k in ("matched_filter_ms", "neural_ms", "estimator_ms", "filter_ms", "acoustic_window_ms"):
        v = np.array([x[k] for x in lat if k in x])
        print(f"| {k} | {np.percentile(v, 50):.3f} | {np.percentile(v, 95):.3f} | {np.percentile(v, 99):.3f} |")


# ====================================================================== parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="daredevil", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml" if Path("configs/default.yaml").exists() else None)
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config value, e.g. dsp.max_range_m=3.5")
    ap.add_argument("--no-device", action="store_true", help="ignore calibration/device.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="run the live server")
    p.add_argument("--model", help="model.onnx (default: neural.model_path)")
    p.add_argument("--calibration", help="direct-path calibration .npz")
    p.add_argument("--no-record", action="store_true")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("sim-phone", help="stream a simulated walk to a server")
    p.add_argument("--scenario", default="corridor_walk",
                   choices=["corridor_walk", "door_approach", "doorway_pass", "dynamic_obstacle", "board_approach",
                            "calibration", "random"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tx", default="alternate", choices=["alternate", "both"])
    p.add_argument("--loop", action="store_true")
    p.set_defaults(fn=cmd_sim_phone)

    p = sub.add_parser("simulate", help="render a simulated session to disk and process it")
    p.add_argument("scenario")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tx", default="alternate", choices=["alternate", "both"])
    p.add_argument("--model")
    p.add_argument("--no-calibration", action="store_true")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("replay", help="re-run the pipeline over a recorded session")
    p.add_argument("session")
    p.add_argument("--model")
    p.add_argument("--calibration")
    p.add_argument("--out", help="output csv name inside the session (default estimates_replay.csv)")
    p.set_defaults(fn=cmd_replay)

    p = sub.add_parser("calibrate", help="device calibration from a recorded session")
    p.add_argument("what", choices=["direct-path", "channels", "range-offset", "step-length"])
    p.add_argument("session")
    p.add_argument("--out")
    p.add_argument("--distance", type=float, default=10.0, help="step-length: true walked distance (m)")
    p.add_argument("--left", type=float, help="range-offset: tape-measured phone-centre-to-left-wall distance (m)")
    p.add_argument("--right", type=float, help="range-offset: tape-measured phone-centre-to-right-wall distance (m)")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("evaluate", help="acceptance-test metrics from a session")
    p.add_argument("what", choices=["corridor", "door", "doorway", "obstacle", "latency", "sim"])
    p.add_argument("session")
    p.add_argument("--gt", help="corridor ground-truth YAML")
    p.add_argument("--stop", type=float, default=0.40, help="door: tape-measured stop distance (m)")
    p.add_argument("--estimates", default="estimates.csv")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("bench", help="per-stage compute latency on simulated data")
    p.add_argument("--scenario", default="corridor_walk")
    p.add_argument("--model")
    p.add_argument("--workdir", default="sessions/sim")
    p.set_defaults(fn=cmd_bench)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.fn(args)


if __name__ == "__main__":
    main()
