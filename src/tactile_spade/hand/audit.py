"""Paired interventions using common prefix, scene, forecast noise and commanded branches."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .corpus import write
from .learning import chunk, fork
from .native import GOALS, Scene


def metrics(robot, pred, actual, start):
    def mae(key, cols=slice(None)):
        return float(np.abs(pred[key][:, cols]-actual[key][start:, cols]).mean())

    slide = np.array([j.joint_type == "prismatic" for j in robot.joints])
    real = actual["pressure"][start:]
    active = real > 1000
    forecast = pred["pressure"] > 1000
    support = (active | forecast).sum()
    result = dict(pressure_mae_pa=mae("pressure"),
                  loaded_mae_pa=float(abs(pred["pressure"]-real)[active].mean()) if active.any() else None,
                  loaded_count=int(active.sum()), zero_baseline_pa=float(real.mean()),
                  contact_iou=float((active & forecast).sum()/support) if support else None,
                  peak_error_pa=float(pred["peak"].max()-actual["peak"][start:].max()),
                  force_mae_n=mae("wrench", slice(None, 3)), moment_mae_nm=mae("wrench", slice(3, None)),
                  vertex_mae_n=mae("vertex_force"), closure_mae_n=float(abs(
                      pred["vertex_force"].sum(1)-pred["wrench"][:, :3]).mean()))
    for mask, pos, effort in [(slide, "position_mae_m", "effort_mae_n"),
                              (~slide, "position_mae_rad", "effort_mae_nm")]:
        if mask.any():
            result[pos], result[effort] = mae("q", mask), mae("effort", mask)
    return result


@torch.no_grad()
def audit(session, model, out, steps, seed):
    """Measure branch effects on unseen physical variants of the same recorded motion."""
    n = len(session.capture.q_ref)-1
    if not 12 <= n <= 48:
        raise ValueError("audit expects 12..48 commands")
    start = n//2
    model.eval()
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    for task in GOALS:
        scene = Scene(task, 72., .0006, .67)
        branch, prior = fork(session, scene, start)
        branches = []
        for mode in (0, 2):
            u = chunk(session, start, mode)
            inputs = model.prepare(session.capture, scene, dict(prior, action=u, external=np.zeros(n)), start, n-start)
            forecast = model.sample(inputs, n-start, steps, seed)
            verdict, data = session.execute(out, f"{task}-{mode}", scene, u, branch)
            if any(not np.array_equal(prior[k], data[k][:start]) for k in prior):
                raise ValueError("unmatched branch")
            np.savez_compressed(out/f"{task}-{mode}-forecast.npz", **forecast)
            ratio = .04 if task == "turn" else 1.
            branches.append(dict(mode=mode, verdict=verdict, metrics=metrics(session.robot, forecast, data, start),
                                 predicted_endpoint_m=float(forecast["task_axis"][-1, 0]*ratio),
                                 actual_endpoint_m=float(data["task_axis"][-1, 0]*ratio)))
        rows.append(dict(scene=asdict(scene), branches=branches,
                         predicted_change_m=branches[1]["predicted_endpoint_m"]-branches[0]["predicted_endpoint_m"],
                         actual_change_m=branches[1]["actual_endpoint_m"]-branches[0]["actual_endpoint_m"]))
    report = dict(seed=seed, sampling_steps=steps, source=session.info["capture"],
                  urdf=session.robot.urdf_hash, base=model.identity, paired=rows)
    write(out/"audit.json", report)
    return report
