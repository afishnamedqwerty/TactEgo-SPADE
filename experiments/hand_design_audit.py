"""Frozen hand designer controls. See thesis_review.md for the estimands and exclusions."""

import argparse
from copy import copy
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import diffusers
import mujoco as mj
import numpy as np
import torch

from tactile_spade.hand.commands import MODES, chunk
from tactile_spade.hand.corpus import Session, targets
from tactile_spade.hand.cosmos import World
from tactile_spade.hand.learning import prefix
from tactile_spade.hand.native import GOALS, SUB, Scene, compile_hand, judge, replay
from tactile_spade.hand.recording import sha


def brancher(session, scene, plan, start):
    """Cache the full MuJoCo midpoint. Return only the axis used by the ranker."""
    m, _ = compile_hand(session.robot, session.capture, scene)
    d = mj.MjData(m)
    d.qpos[:-1] = d.ctrl[:] = session.capture.q_ref[0]
    mj.mj_forward(m, d)
    for u in plan[:start]:
        d.ctrl[:] = u
        mj.mj_step(m, d, nstep=SUB)

    def travel(commands):
        state = copy(d)
        x = np.empty(len(commands) - start)
        for i, u in enumerate(commands[start:]):
            state.ctrl[:] = u
            mj.mj_step(m, state, nstep=SUB)
            x[i] = state.qpos[-1]
        if any(w.number for w in state.warning):
            raise RuntimeError("branch solver warning")
        return x

    return travel


def margin(task, mm):
    if task == "release":
        return float(min(mm.max() - 4, 1 - abs(mm[-1])))
    return float(mm[-1] - 4)


def timing(probes, device, repeats):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    elapsed = {key: [] for key in probes}
    rng = np.random.default_rng(7)
    for i in range(repeats + 3):
        for key in rng.permutation(list(probes)):
            sync()
            t0 = perf_counter()
            probes[key]()
            sync()
            if i >= 3:
                elapsed[key].append(1000 * (perf_counter() - t0))
    return {key: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)),
                      samples=v) for key, v in elapsed.items()}


def summarize(rows):
    groups = {}
    scenes = {}
    for r in rows:
        groups.setdefault((r["round"], r["task"], r["mode"]), []).append(r)
        scenes.setdefault((r["round"], r["task"], r["level"]), []).append(r)
    results = {}
    for task in GOALS:
        sets = [[r["mode"] for r in scene if r["success"]]
                for (_, name, _), scene in scenes.items() if name == task]
        results[task] = dict(feasible=sum(bool(s) for s in sets),
                             passes_by_mode=[sum(m in s for s in sets) for m in range(len(MODES))],
                             successful_modes=sets)

    uniform_excess = [np.mean([r["axis"] for r in g]) - min(r["axis"] for r in g)
                      for g in groups.values()]
    scores = {"uniform": dict(expected_excess_mm=float(np.mean(uniform_excess)))}
    for method in ["axis", "center", "sample", "stiffer_first"]:
        # All comparisons are within one task, fixed action mode and round.
        correct = pairs = top = 0
        excess = []
        for group in groups.values():
            selected = min(group, key=lambda x: x[method])
            hardest = min(group, key=lambda x: x["axis"])
            top += int(selected["level"] == hardest["level"])
            excess.append(selected["axis"] - hardest["axis"])
            for a, b in combinations(group, 2):
                diff = a["axis"] - b["axis"]
                if abs(diff) > 1e-6:
                    correct += int(diff * (a[method] - b[method]) > 0)
                    pairs += 1
        scores[method] = dict(top=top, groups=len(groups), pairs=pairs, concordant=correct,
                              mean_excess_mm=float(np.mean(excess)))
        if method != "stiffer_first":
            scores[method].update(
                margin_mae_mm=float(np.mean([abs(r[method] - r["axis"]) for r in rows])),
                verdict_matches=sum((r[method] >= 0) == r["success"] for r in rows),
                false_passes=sum(r[method] >= 0 and not r["success"] for r in rows),
                false_rejects=sum(r[method] < 0 and r["success"] for r in rows))
    active = sum(r["active"] for r in rows)
    cells = sum(r["cells"] for r in rows)
    pressure = dict(active=active, cells=cells,
                    all_mae_pa=sum(r["pressure_error_sum_pa"] for r in rows) / cells,
                    zero_mae_pa=sum(r["zero_error_sum_pa"] for r in rows) / cells,
                    loaded_mae_pa=sum(r["loaded_error_sum_pa"] for r in rows) / active if active else None)
    return dict(by_task=results, success_count=sum(r["success"] for r in rows), ranking=scores,
                pressure=pressure, candidate_count=len(scenes),
                goal_only_ceiling=sum(max(x["passes_by_mode"]) for x in results.values()),
                scene_aware_ceiling=sum(x["feasible"] for x in results.values()))


@torch.no_grad()
def run(root, device, repeats):
    s = Session(root / "session")
    if not s.info["fixture"] or len(s.capture.q_ref) != 25:
        raise ValueError("requires the 24-command generated hand demo")
    torch.set_num_threads(2)
    fit = root / "fit/world.pt"
    world = World(s.robot, "tiny", device).eval()
    world.restore(fit)
    start = h = 12
    plans = [chunk(s, start, mode) for mode in range(len(MODES))]
    meta = dict(urdf=s.info["urdf"], capture=s.info["capture"], fit=sha(fit),
                training=json.loads((root / "fit/training.json").read_text()),
                cpu=next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text()
                          .splitlines() if line.startswith("model name")), "unknown"),
                device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                torch=torch.__version__, diffusers=diffusers.__version__, numpy=np.__version__,
                mujoco=mj.__version__, threads=torch.get_num_threads(), horizon=h, substeps=SUB,
                noise_seed=7, sampling_steps=2, warmups=3, repeats=repeats, rounds=[])
    scene = Scene("press", 105., .002, .6)
    prior = prefix(s, scene, start)
    travel = brancher(s, scene, plans[0], start)
    axis = 3 * s.robot.num_dof
    if list(world.spec)[:4] != ["q", "qd", "effort", "task_axis"]:
        raise ValueError("changed mechanical layout")

    def prepare(sc, obs, plan):
        return world.prepare(s.capture, sc, dict(obs, action=plan), start, h)

    def center(inputs):
        return (inputs[2][:, axis] * world.scale[axis]).cpu().numpy() * 1000

    def full():
        trace, _ = replay(s.robot, s.capture, scene, plans[0])
        return judge(trace, scene), targets(s.robot, s.capture, trace)

    def forecast(plan, steps=2, obs=prior):
        return world.sample(prepare(scene, obs, plan), h, steps, 7)

    # The benchmark isolates suffix scoring from acquiring the shared prefix.
    profiles = timing(dict(prefix=lambda: prefix(s, scene, start), full=full,
                           native_axis=lambda: travel(plans[0]),
                           center=lambda: center(prepare(scene, prior, plans[0])),
                           sample2=lambda: forecast(plans[0]),
                           sample8=lambda: forecast(plans[0], 8)), device, repeats)
    hold, withdraw = forecast(plans[0]), forecast(plans[2])
    common = int(np.flatnonzero(np.any(plans[0] != plans[2], axis=1))[0]) - start
    blank = forecast(plans[0], obs=dict(prior, pressure=np.zeros_like(prior["pressure"])))
    tests = dict(shared_commands=common, observed_peak_mean_pa=float(prior["pressure"][-1].max()),
                 identical_command_max_axis_diff_mm=1000 * float(np.max(abs(
                     hold["task_axis"][:common] - withdraw["task_axis"][:common]))),
                 zero_touch_max_axis_diff_mm=1000 * float(np.max(abs(
                     hold["task_axis"] - blank["task_axis"]))),
                 zero_touch_max_contact_score_diff=float(np.max(abs(
                     hold["contact_score"] - blank["contact_score"]))))
    rows = []
    for i in range(3):
        path = root / f"loop/round-{i}.json"
        meta["rounds"].append(sha(path))
        for logged in json.loads(path.read_text())["tasks"]:
            for j, candidate in enumerate(logged["candidates"]):
                sc = Scene(**candidate)
                obs = prefix(s, sc, start)
                native = brancher(s, sc, plans[0], start)
                factor = 40 if sc.task == "turn" else 1000
                for mode, plan in enumerate(plans):
                    inputs = prepare(sc, obs, plan)
                    sample = world.sample(inputs, h, 2, 7)
                    trace, _ = replay(s.robot, s.capture, sc, plan)
                    actual = targets(s.robot, s.capture, trace)
                    if any(not np.array_equal(obs[k], actual[k][:start]) for k in obs):
                        raise ValueError("branch mismatch")
                    x = native(plan)
                    np.testing.assert_allclose(x, actual["task_axis"][start:, 0], rtol=0, atol=1e-12)
                    verdict = judge(trace, sc)
                    if j == logged["selected"] and mode == logged["mode"]:
                        if logged["blind"]["success"] != verdict["success"]:
                            raise ValueError("archived trial mismatch")
                    truth = actual["pressure"][start:]
                    loaded = truth > 1000
                    err = abs(sample["pressure"] - truth)
                    rows.append(dict(round=i, **candidate, level=j, mode=mode,
                                     success=verdict["success"], axis=margin(sc.task, factor*x),
                                     stiffer_first=-j, center=margin(sc.task, center(inputs)),
                                     sample=margin(sc.task, factor*sample["task_axis"][:, 0]),
                                     active=int(loaded.sum()), loaded_error_sum_pa=float(err[loaded].sum()),
                                     pressure_error_sum_pa=float(err.sum()),
                                     zero_error_sum_pa=float(truth.sum()), cells=int(truth.size)))
    if len(rows) != 135:
        raise ValueError("expected three rounds, three goals, three levels and five modes")
    return dict(metadata=meta, timing_ms=profiles, probes=tests, summary=summarize(rows), trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1 or args.out.exists():
        parser.error("provide positive repeats and a fresh output path")
    report = run(args.demo, args.device, args.repeats)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["summary"], report["probes"])
    print({k: v["median"] for k, v in report["timing_ms"].items()})
