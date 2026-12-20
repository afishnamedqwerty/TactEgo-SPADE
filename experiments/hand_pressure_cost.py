"""Pressure-only comparison on the synthetic 24-command hand demo. Offline audit only."""

import argparse
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from tactile_spade.hand.audit import metrics
from tactile_spade.hand.corpus import Session, targets
from tactile_spade.hand.native import SUB, Scene, compile_hand, replay


def pressure_branch(robot, model, q0, plan):
    """Cache the prefix and pad lookup. Batch the sensor projection after stepping."""
    start = len(plan) // 2
    d = mj.MjData(model)
    d.qpos[:-1] = d.ctrl[:] = q0
    mj.mj_forward(model, d)
    for cmd in plan[:start]:
        d.ctrl[:] = cmd
        mj.mj_step(model, d, nstep=SUB)
    obj = model.geom("contact_object").id
    tax = robot.taxels
    pads = [(model.body(p.link_name).id, np.flatnonzero(tax.pad_ids == p.pad_id))
            for p in robot.pads]

    def run():
        state = copy(d)
        force = np.empty(6)
        ids, ticks, points, loads, normals = [], [], [], [], []
        for t in range((len(plan) - start) * SUB):
            state.ctrl[:] = plan[start + t // SUB]
            mj.mj_step(model, state)
            for k, c in enumerate(state.contact):
                if c.efc_address < 0:
                    continue
                a, b = c.geom
                if obj not in (a, b):
                    raise ValueError("unexpected collision pair")
                mj.mj_contactForce(model, state, k, force)
                if force[0] <= 0:
                    continue
                body = model.geom_bodyid[a if b == obj else b]
                rot = state.xmat[body].reshape(3, 3)
                f = (1 if b == obj else -1) * (force[:3] @ c.frame.reshape(3, 3))
                ids.append(body)
                ticks.append(t)
                points.append((c.pos - state.xpos[body]) @ rot)
                loads.append(f @ rot)
                normals.append(force[0])
        if any(w.number for w in state.warning):
            raise RuntimeError("solver warning")
        n = len(ids)
        best = np.full(n, .0035)
        assigned = np.full(n, -1)
        ids, ticks, points, loads, normals = map(np.asarray, (ids, ticks, points, loads, normals))
        for body, idx in pads:
            rows = np.flatnonzero(ids == body)
            if not len(rows):
                continue
            dist = np.linalg.norm(points[rows, None] - tax.local_positions[idx], axis=2)
            js = idx[dist.argmin(axis=1)]
            distance = dist.min(axis=1)
            facing = (loads[rows] * tax.local_normals[js]).sum(axis=1) > .5 * normals[rows]
            use = facing & (distance < best[rows])
            best[rows[use]] = distance[use]
            assigned[rows[use]] = js[use]
        # Group simultaneous points before the temporal mean and peak.
        valid = assigned >= 0
        cell, inv = np.unique(ticks[valid].astype(int)*tax.num_taxels + assigned[valid],
                              return_inverse=True)
        if not len(cell):
            zeros = np.zeros((len(plan) - start, tax.num_taxels))
            return zeros, zeros.copy()
        taxel = cell % tax.num_taxels
        interval = cell // tax.num_taxels // SUB
        pressure = np.bincount(inv, weights=normals[valid]) / tax.areas[taxel]
        avg = np.zeros((len(plan) - start, tax.num_taxels))
        peak = np.zeros_like(avg)
        np.add.at(avg, (interval, taxel), pressure / SUB)
        np.maximum.at(peak, (interval, taxel), pressure)
        return avg, peak

    return run


def check(branch, raw):
    avg, peak = branch()
    ref = raw[len(raw)//2:].reshape(len(avg), SUB, -1)
    error = []
    for x, y in [(avg, ref.mean(1)), (peak, ref.max(1))]:
        np.testing.assert_array_equal(x > 0, y > 0)
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-3)
        error.append(float(abs(x - y).max()))
    return error


def controls(s, folder):
    """Evaluate baselines on the same six paired trials as the restored model."""
    a = json.loads((folder / "audit.json").read_text())
    if a["source"] != s.info["capture"] or a["urdf"] != s.info["urdf"]:
        raise ValueError("wrong audit identity")
    scores = {k: [] for k in ("model", "nominal_replay", "persist", "command_zero_load")}
    for row in a["paired"]:
        for part in row["branches"]:
            mode, task = part["mode"], row["scene"]["task"]
            name = f"{task}-{mode}"
            _, nominal = s.read(task, mode)
            with np.load(folder / (name + ".npz")) as raw:
                if (json.loads(raw["scene"].item()) != row["scene"]
                        or raw["capture"].item() != a["source"] or raw["urdf"].item() != a["urdf"]):
                    raise ValueError("incorrect audit trace")
                actual = targets(s.robot, s.capture, raw)
            # Mode 0 in the audit subtracts and re-adds q0. Tolerate roundoff only.
            np.testing.assert_allclose(actual["action"], nominal["action"], atol=1e-14, rtol=0)
            start = len(actual["action"]) // 2
            with np.load(folder / (name + "-forecast.npz")) as pred:
                measured = metrics(s.robot, pred, actual, start)
                for k, v in measured.items():
                    np.testing.assert_equal(v, part["metrics"][k])
                scores["model"].append(measured)
            baselines = {
                "nominal_replay": {k: x[start:] for k, x in nominal.items()},
                "persist": {k: np.broadcast_to(x[start-1], x[start:].shape) for k, x in actual.items()},
                "command_zero_load": {k: np.zeros_like(x[start:]) for k, x in actual.items()},
            }
            baselines["command_zero_load"]["q"] = actual["action"][start:]
            for key, pred in baselines.items():
                scores[key].append(metrics(s.robot, pred, actual, start))
    fields = ["position_mae_m", "position_mae_rad", "pressure_mae_pa", "loaded_mae_pa",
              "contact_iou", "effort_mae_n", "effort_mae_nm", "force_mae_n", "moment_mae_nm"]
    return {k: {f: float(np.mean([row[f] for row in rows])) for f in fields}
            for k, rows in scores.items()}


def audit(root):
    s = Session(root / "session")
    if not s.info["fixture"] or len(s.capture.q_ref) != 25:
        raise ValueError("expected generated 24-command demo")
    q0 = s.capture.q_ref[0]
    errors = []
    files = sorted(s.root.glob("*.npz")) + sorted((root / "loop").glob("*.npz"))
    for path in files:
        if path.name == "capture.npz":
            continue
        with np.load(path, allow_pickle=False) as trace:
            if trace["capture"].item() != s.info["capture"] or trace["urdf"].item() != s.info["urdf"]:
                raise ValueError("mismatched archive")
            model = mj.MjModel.from_xml_string(str(trace["xml"].item()))
            fn = pressure_branch(s.robot, model, q0, trace["accepted"])
            errors.append(check(fn, trace["pressure_pa"]))
    scene = Scene("press", 105., .002, .6)
    plan = s.capture.q_ref[1:]
    raw, _ = replay(s.robot, s.capture, scene, plan)
    model, _ = compile_hand(s.robot, s.capture, scene)
    fn = pressure_branch(s.robot, model, q0, plan)
    errors.append(check(fn, raw["pressure_pa"]))
    elapsed = []
    for i in range(28):
        t = perf_counter()
        fn()
        if i >= 3:
            elapsed.append(1000 * (perf_counter() - t))
    return dict(capture=s.info["capture"], urdf=s.info["urdf"], mujoco=mj.__version__,
                checked=len(errors), max_abs_error_pa_mean_and_peak=np.max(errors, axis=0).tolist(),
                suffix_ms=dict(median=float(np.median(elapsed)), p90=float(np.percentile(elapsed, 90)),
                               samples=elapsed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", type=Path, help="Paired forecast audit of this demo")
    args = parser.parse_args()
    result = audit(args.demo)
    if args.audit:
        result["branch_means"] = controls(Session(args.demo / "session"), args.audit)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result)
