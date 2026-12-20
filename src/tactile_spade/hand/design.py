"""Offline adaptive design. Each round freezes proposal, actor and world versions."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch

from .agent import Actor, Batch, update
from .corpus import targets, write
from .designer import Events, select
from .learning import optimize, trainer
from .programs import ACTIONS, Episode, Sensor, candidates
from .recording import sha

VIEWS = ("goal", "proprio", "touch")


def build(session, pairs, sensor, workers):
    """Independent simulation slots, batched policy evaluations. Preserve input order."""
    def compile_slot(program):
        env = Episode(session, program, sensor)
        env.witnesses()
        return env

    programs = [p for pair in pairs for p in pair]
    if workers == 1:
        envs = list(map(compile_slot, programs))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            envs = list(pool.map(compile_slot, programs))
    return envs, Batch.build(envs)


def evaluate(batch, actors):
    return {view: batch.evaluate(actor) for view, actor in actors.items()} | {
        "swapped": batch.evaluate(actors["touch"], swap=True)}


def evidence(root, env, slot):
    """Store each physical edge once, including controls and raw pressure at solver rate."""
    files = []
    nodes = {"probe": env.probe}
    nodes.update({f"first-{i}": node for i, node in env.nodes.items()})
    nodes.update({f"end-{i}-{j}": node for (i, j), node in env.leaves.items()})
    for key, node in nodes.items():
        parts = node.segments[1:] if key.startswith("first") else node.segments[-1:]
        for index, segment in enumerate(parts):
            path = root/f"slot-{slot}-{key}-{index}.npz"
            np.savez_compressed(path, **segment, capture=env.session.info["capture"],
                                urdf=env.session.info["urdf"], xml=node.xml)
            files.append(dict(edge=key, part=index, path=path.name, sha256=sha(path)))
    return env.record() | dict(files=files)


def teacher_batch(envs, paths, world, optimizer, iteration, seed):
    """Forecast only the actual second action at its decision time. Refit after scoring."""
    samples, stats, windows = [], [], []
    world.eval()
    for env, path in zip(envs, paths):
        leaf = env.leaves[ACTIONS[path]]
        data = targets(leaf.robot, env.session.capture, leaf.trace())
        data["observed_pressure"], mask = env.sensor.history(leaf)
        data["touch_valid"] = np.full(env.n, mask.mean())
        start = env.second
        h = len(data["action"])-start
        windows.append((env.session.capture, env.program.scene, data, start, h))
        with torch.no_grad():
            history = world.prepare(*windows[-1])
            pred = world.sample(history, h, 2, seed+iteration)
        pressure = data["pressure"][start:]
        active = pressure > 1000
        err = np.abs(pred["pressure"]-pressure)
        peak = float(pred["peak"].max())
        samples.append((path, peak))
        stats.append(dict(path=path, start=start, horizon=h, pressure_mae_pa=float(err.mean()),
                          loaded_mae_pa=float(err[active].mean()) if active.any() else None,
                          forecast_peak_pa=peak, native_peak_pa=float(data["peak"][start:].max()),
                          force_closure_n=float(abs(pred["vertex_force"].sum(1)
                                                  -pred["wrench"][:, :3]).mean())))
    for row, window, env in zip(stats, windows, envs):
        row["first_update"] = optimize(world, optimizer, *window[:3],
                                      env.start, env.second-env.start)
        row["update"] = optimize(world, optimizer, *window)
    return samples, stats


def learners(robot):
    actors = {key: Actor(robot, key) for key in VIEWS}
    for name in ("goal", "proprio"):
        actors[name].load_state_dict(actors["touch"].state_dict())
    return actors, {name: torch.optim.Adam(actor.parameters(), lr=.018)
                    for name, actor in actors.items()}


@torch.no_grad()
def risk_audit(row, batch, actor):
    """Score the preselection forecast against all actions of the frozen current actor."""
    first, second = batch.probabilities(actor)
    expected = float(((first[:, :, None]*second).flatten(1)*batch.success).sum(1).mean())
    return dict(predicted=row["predicted_success"], expected=expected,
                absolute_error=abs(expected-row["predicted_success"]))


def controlled_gain(before, after, baseline, family_index):
    """Paired fork advantage on the family, penalizing additional losses elsewhere."""
    a, b, c = (np.asarray(x).reshape(-1, 2).mean(1) for x in (before, after, baseline))
    forgetting = np.maximum(a-b, 0) - np.maximum(a-c, 0)
    return float(b[family_index]-c[family_index]-np.delete(forgetting, family_index).mean())


def design(session, world, out, rounds, seed, *, resume=None, arm="guided", stiffness=(38., 128.),
           workers=1, sensor=Sensor()):
    if (rounds < 1 or workers < 1 or len(stiffness) != 2
            or not 11 <= stiffness[0] < stiffness[1] <= 290 or seed < 0):
        raise ValueError("invalid round count, workers, stiffness pair or seed")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(seed)
    world.enable_feedback()
    actors, optimizers = learners(session.robot)
    model_opt = trainer(world)
    events = Events()
    event_opt = torch.optim.AdamW(events.parameters(), lr=.012)
    config = dict(schema="design-2", capture=session.info["capture"], urdf=session.robot.urdf_hash,
                  seed=seed, arm=arm, stiffness=list(stiffness), sensor=asdict(sensor),
                  engine=mj.__version__, device=world.device.type, base=world.identity)
    memory, history, replay = {}, [], {}
    offset = 0
    parent = None
    if resume:
        resume = Path(resume)
        state = torch.load(resume/"design.pt", weights_only=True, map_location="cpu")
        if state["config"] != config or state["world"] != sha(resume/"world.pt"):
            raise ValueError("design checkpoint mismatch")
        world.restore(resume/"world.pt")
        model_opt.load_state_dict(state["model_opt"])
        for name, actor in actors.items():
            actor.load_state_dict(state["actors"][name])
            optimizers[name].load_state_dict(state["optimizers"][name])
        events.load_state_dict(state["events"])
        event_opt.load_state_dict(state["event_opt"])
        memory, history, offset = state["memory"], state["history"], state["rounds"]
        replay = state["replay"]
        torch.set_rng_state(state["rng"])
        if world.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        parent = sha(resume/"design.pt")
    write(out/"manifest.json", dict(config=config, parent=parent, hardware_eligible=False))
    # Domain-separated scenario streams keep test and development out of the training data.
    def scenarios(stream, i, levels):
        return candidates(np.random.default_rng([seed, stream, i]), stiffness, levels)

    dev_pairs = scenarios(1, 0, 4)
    families = [pair[0].family for pair in dev_pairs]
    dev_envs, dev = build(session, dev_pairs, sensor, workers)
    dev_ticks = sum(e.ticks for e in dev_envs)
    write(out/"development.json", dict(ceilings=dev.ceilings(), families=families,
                                       slots=[e.record() for e in dev_envs]))
    del dev_envs
    initial = evaluate(dev, actors)
    if history and initial != history[-1]:
        raise ValueError("development mismatch on restart")
    if not history:
        history.append(initial)
    ticks = 0
    for i in range(offset, offset+rounds):
        rng = np.random.default_rng([seed, 2, i])
        pairs = scenarios(0, 0 if arm == "frozen" else i, min(4, i+1))
        selected, reference, candidates_log = select(pairs, events, memory, i, rng, arm)
        pair = pairs[selected]
        family = pair[0].family
        root = out/f"round-{i}"
        root.mkdir()
        envs, batch = build(session, [pair], sensor, workers)
        alt, control = build(session, [pairs[reference]], sensor, workers)
        tick_count = sum(e.ticks for e in envs+alt)
        ticks += tick_count
        draws = torch.tensor(rng.random((2, 2)), dtype=torch.float32)
        student = actors["touch"]
        paired = batch.paired(student, draws)
        risk = dict(selected=risk_audit(candidates_log[selected], batch, student),
                    skipped=risk_audit(candidates_log[reference], control, student))
        with torch.no_grad():
            first, second = batch.probabilities(student)
            behavior = (first[:, :, None]*second).flatten(1).tolist()
        # Fork weights AND optimizer moments on a different random candidate.
        ref_actor, ref_opt = deepcopy((student, optimizers["touch"]))
        update(ref_actor, ref_opt, Batch.replay(control, replay))
        baseline = dev.evaluate(ref_actor)
        train = Batch.replay(batch, replay)
        losses = {key: update(actor, optimizers[key], train) for key, actor in actors.items()}
        if batch.informative.all():
            replay[family] = asdict(batch)
        after = evaluate(dev, actors)
        idx = families.index(family)
        gain = controlled_gain(history[-1]["touch"], after["touch"], baseline, idx)
        history.append(after)
        teacher, diagnostics = teacher_batch(envs, paired["blind"]["path"], world, model_opt, i, seed)
        event_loss = events.learn(event_opt, envs, teacher)
        good = bool(batch.informative.all())
        if not batch.eligible.all():
            route = "unresolved"
        elif not good:
            route = "review_observability"
        elif all(paired["blind"]["success"]):
            route = "rehearse"
        else:
            route = "practice"
        memory[family] = dict(iteration=i, visits=memory.get(family, {}).get("visits", 0)+1,
                              signed_gap=float(np.mean(paired["gap"])) if good else 0.,
                              gain=gain if good else 0., policy=behavior, ticks=tick_count,
                              unresolved=float(not good), route=route,
                              passed=good and all(after["touch"][2*idx:2*idx+2]))
        write(root/"round.json", dict(iteration=i, selected=selected, reference=reference,
                                      candidates=candidates_log, policy=behavior, paired=paired, risk=risk,
                                      primary=[evidence(root, e, j) for j, e in enumerate(envs)],
                                      control=[e.record() for e in alt], ceilings=batch.ceilings(),
                                      reference_development=baseline, development=after, gain=gain,
                                      route=route, actor_loss=losses, teacher=diagnostics,
                                      event_loss=event_loss, ticks=tick_count))
    world.save(out/"world.pt")
    torch.save(dict(config=config, world=sha(out/"world.pt"), model_opt=model_opt.state_dict(),
                    actors={k: v.state_dict() for k, v in actors.items()},
                    optimizers={k: v.state_dict() for k, v in optimizers.items()},
                    events=events.state_dict(), event_opt=event_opt.state_dict(), memory=memory, replay=replay,
                    rounds=offset+rounds, history=history, rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if world.device.type == "cuda" else None),
               out/"design.pt")
    result = dict(config=config, families=families, memory=memory, development=history,
                  ceilings=dev.ceilings(), steps_this_run=ticks, development_steps=dev_ticks,
                  elapsed_s=perf_counter()-started, promoted=False)
    write(out/"result.json", result)
    return result


def examine(session, checkpoint, out, workers=1):
    """Separate, read-only evaluation call. No test outcomes enter the sampler or checkpoint."""
    state = torch.load(Path(checkpoint)/"design.pt", weights_only=True, map_location="cpu")
    cfg = state["config"]
    if (cfg["capture"] != session.info["capture"] or cfg["urdf"] != session.robot.urdf_hash
            or cfg["engine"] != mj.__version__ or cfg["schema"] != "design-2"):
        raise ValueError("test session mismatch")
    actors, _ = learners(session.robot)
    for name, actor in actors.items():
        actor.load_state_dict(state["actors"][name])
    pairs = candidates(np.random.default_rng([cfg["seed"], 3, 0]), cfg["stiffness"], 4)
    out.mkdir(parents=True, exist_ok=False)
    envs, batch = build(session, pairs, Sensor(**cfg["sensor"]), workers)
    result = dict(config=cfg, checkpoint=sha(Path(checkpoint)/"design.pt"),
                  ceilings=batch.ceilings(), outcomes=evaluate(batch, actors),
                  families=[pair[0].family for pair in pairs], ticks=sum(e.ticks for e in envs),
                  promoted=False)
    write(out/"test.json", dict(**result, slots=[e.record() for e in envs]))
    return result
