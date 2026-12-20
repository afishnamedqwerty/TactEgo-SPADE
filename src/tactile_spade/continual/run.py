"""Bounded offline curriculum experiment. No device, network or production corpus access."""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import torch
from torch.nn import functional as F

from contact_task_designer import Scene, paired_hint_gap, proposals
from .evaluation import evaluate
from .fixture import (DT, HORIZON, ROBOT, STEPS, Task, approach, digest, execute, xml)
from .models import Actor, Forecast, LEVELS, command, context, frames, history, targets, tensor
from .transfer import retarget

ARMS = ("uniform", "stratified", "frozen", "regret", "guided")
PARENT = Scene(.12, .5, 0.)


def write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


class Experiment:
    """Append-only record of simulator calls. Development data bypass training buffers."""

    def __init__(self, directory, seed):
        self.root = Path(directory)
        self.root.mkdir(exist_ok=False, parents=True)
        self.rows = []
        self.train = {}
        self.prefixes = {}
        self.rng = np.random.default_rng(seed)
        self.actor = Actor()
        self.world = Forecast()
        self.step = 0
        self.physics_ticks = 0
        self.start = perf_counter()

    def log(self, **row):
        row.update(round=self.step, physics_ticks=self.physics_ticks)
        self.rows.append(row)
        with (self.root/"archive.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False)+"\n")

    def observe(self, task):
        if task not in self.prefixes:
            trace = approach(task)
            self.physics_ticks += STEPS
            trace["rgb"] = frames(trace, task)
            self.prefixes[task] = history(trace)
        return self.prefixes[task]

    def rollout(self, task, index, role, *, train=False, **meta):
        action = command(LEVELS[index])
        key = digest([task.key, action.tolist()])
        path = self.root/f"{key}.npz"
        self.physics_ticks += HORIZON*STEPS
        provenance = dict(id=key, scenario=task.key, task=asdict(task), role=role,
                          withdrawal_tick=task.withdrawal, level=index, **meta)
        try:
            trace = execute(task, action)
            score = evaluate(task, trace)
            trace["rgb"] = frames(trace, task)
            obs = history(trace)
            if not torch.equal(self.prefixes.setdefault(task, obs), obs):
                raise ValueError("nondeterministic observation prefix")
        except ValueError as exc:
            self.log(**provenance, status="quarantine", reason=str(exc))
            raise
        if not path.exists():
            np.savez_compressed(path, **trace, scene_xml=xml(task.scene),
                                scenario=task.key, urdf_hash=ROBOT.urdf_hash)
        self.log(**provenance, status="simulation_only", verdict=asdict(score),
                 eligible_for_forecast=train)
        if train:
            self.train[key] = (obs, tensor(action[1:]), context(task), targets(trace),
                               tensor(float(score.success)), tensor(trace["rgb"][2:].reshape(HORIZON-1, -1)/255),
                               tensor(trace["contact_graph_n"][STEPS:]))
        return score, trace

    def fit_world(self, updates=16):
        self.world.train()
        optimizer = torch.optim.Adam(self.world.parameters(), lr=.004)
        records = list(self.train.values())
        for _ in range(updates):
            batch = self.rng.choice(len(records), min(len(records), 24), replace=False)
            obs, commands, scene, *labels = [torch.stack(x) for x in zip(*(records[i] for i in batch))]
            loss = self.world.loss(self.world(obs, commands, scene), *labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.world.parameters(), 1.)
            optimizer.step()
        self.world.eval()
        self.log(role="fit_forecast", distinct_executions=len(records), last_loss=loss.item())

    def initialize(self, seed, prior):
        parent = Task(PARENT, seed)
        demos = []
        for i in range(len(LEVELS)):
            verdict, trace = self.rollout(parent, i, "parent", train=True)
            if verdict.success:
                # Rank independently successful references by economy and optional geometry.
                cost = LEVELS[i]
                if prior is not None:
                    weights = prior.importance * validate_prior(prior)[:, None]
                    fit = np.abs(trace["state"][-1, :2]-prior.q_ref)
                    cost += float(np.average(fit, weights=weights))/.00001
                demos.append((cost, i))
        if not demos:
            raise ValueError("no feasible parent")
        demo = min(demos)[1]
        obs = self.observe(parent)[None]
        opt = torch.optim.Adam(self.actor.parameters(), lr=.005)
        for _ in range(6):
            loss = F.cross_entropy(self.actor(obs), torch.tensor([demo]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        # Interventions include rejected holds and overloads. Never imitate those.
        for proposal in proposals(.82, seed):
            task = Task(Scene(**proposal["scene"]), seed)
            for i in (1, 4):
                self.rollout(task, i, "branch", train=True)
        self.fit_world(30)
        self.log(role="imitation", demo=demo, human_source=None if prior is None else prior.source_id)

    @torch.no_grad()
    def forecast(self, tasks):
        obs = torch.stack([self.observe(t) for t in tasks])
        scenes = torch.stack([context(t) for t in tasks])
        actions = tensor(np.stack([command(level)[1:] for level in LEVELS]))
        out = self.world(obs.repeat_interleave(len(LEVELS), 0), actions.repeat(len(tasks), 1, 1),
                         scenes.repeat_interleave(len(LEVELS), 0))
        prob = out["success"].sigmoid().reshape(len(tasks), -1)
        return prob.numpy(), self.actor(obs).softmax(-1).numpy()

    def pair(self, task, prediction, family, uniform):
        obs = self.observe(task)[None]
        trials = {}
        for hinted in (False, True):
            with torch.no_grad():
                probs = self.actor(obs, hinted).double().softmax(1)[0].numpy()
            idx = min(int(probs.cumsum().searchsorted(uniform)), len(probs)-1)
            score, _ = self.rollout(task, idx, "hint" if hinted else "blind", train=True,
                                    probability=float(probs[idx]), draw=uniform, family=family,
                                    predicted_success=float(prediction[idx]))
            trials[hinted] = score.success
            if not hinted:
                blind = (obs[0], idx, score.success)
                error = abs(float(prediction[idx])-score.success)
        route = ("forecast_correction" if error > .75 else
                 "rehearsal" if trials[False] else "skill")
        self.log(role="route", scenario=task.key, destination=route, family=family)
        return (task.key, trials[True], trials[False]), blind

    def develop(self, actor, role, seed):
        results = []
        for p in proposals(.875, seed):
            task = Task(Scene(**p["scene"]), seed)
            idx = int(actor(self.observe(task)[None]).argmax())
            score, _ = self.rollout(task, idx, role, family=p["mutation"])
            results.append(int(score.success))
        return np.array(results)

    @torch.no_grad()
    def audit(self, seed):
        """Post-training branch audit. Predictions are frozen before either rollout."""
        rows = []
        for p in proposals(.90, seed):
            task = Task(Scene(**p["scene"]), seed)
            actions = [command(LEVELS[i]) for i in (2, 4)]
            pred = self.world.decode(self.world(self.observe(task)[None].expand(2, -1, -1),
                                     tensor(np.stack(actions)[:, 1:]), context(task)[None].expand(2, -1)))
            results = [self.rollout(task, i, "audit", family=p["mutation"]) for i in (2, 4)]
            scores, traces = zip(*results)
            if not np.array_equal(traces[0]["state"][:STEPS+1], traces[1]["state"][:STEPS+1]):
                raise ValueError("unmatched branch")
            obs = np.stack([r["pressure_pa"][STEPS:] for r in traces])
            wrench = np.stack([r["hand_wrench"][STEPS:] for r in traces])
            residual = pred["hand_wrench"].numpy()-wrench
            pressure = pred["pressure_pa"].numpy()
            measured = obs[:, -STEPS:].mean((1, 2))
            estimated = pressure[:, -STEPS:].mean((1, 2))
            row = dict(scenario=task.key, family=p["mutation"],
                       predicted_success=pred["success_probability"].tolist(),
                       held=[s.success for s in scores],
                       measured_delta_pa=float(measured[1]-measured[0]),
                       predicted_delta_pa=float(estimated[1]-estimated[0]),
                       pressure_mae_pa=float(np.abs(pressure-obs).mean()),
                       force_mae_n=float(np.abs(residual[..., :3]).mean()),
                       moment_mae_nm=float(np.abs(residual[..., 3:]).mean()))
            rows.append(row)
            self.log(role="intervention", **row)
        write(self.root/"audit.json", rows)

    def checkpoint(self):
        torch.save(dict(actor=self.actor.state_dict(), world=self.world.state_dict(),
                        torch_rng=torch.get_rng_state(), numpy_rng=self.rng.bit_generator.state,
                        step=self.step, robot=ROBOT.urdf_hash), self.root/f"snapshot-{self.step}.pt")


def update(actor, records):
    """One on-policy contextual-bandit update. Use only the sampled blind actions."""
    if not records:
        return
    obs, action, outcome = zip(*records)
    logits = actor(torch.stack(obs))
    log_prob = F.log_softmax(logits, -1)[torch.arange(len(action)), list(action)]
    loss = -(log_prob * (tensor(outcome)-.5)).mean()
    actor.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.)
    with torch.no_grad():
        for param in actor.parameters():
            param.add_(param.grad, alpha=-.35)


def distribution(arm, pool, predicted, policy, memory, step):
    """Mixture probabilities for one independent draw, including random audit mass."""
    scores = []
    for p, future, pi in zip(pool, predicted, policy):
        past = memory[p["mutation"]]
        if arm in ("uniform", "frozen"):
            score = 0.
        elif arm == "stratified":
            score = -abs(p["target"] - min(.94, .76+.045*step))*15
        elif arm == "regret":
            score = past[-1]["spade"] if past else .5
        else:
            failure = 1 - float(pi @ future)
            progress = np.mean([x["gain"] for x in past]) if past else 0.
            regret = past[-1]["gap"] if past else 0.
            score = failure + progress + .4*regret + .3/np.sqrt(1+len(past))
        scores.append(score)
    prob = np.exp(4*(np.array(scores)-max(scores)))
    return .8*prob/prob.sum() + .2/len(prob)


def catalog(seed):
    return [dict(p, target=target) for target in (.76, .85, .94) for p in proposals(target, seed)]


def validate_prior(prior):
    """Only use frames that plausibly realize a simultaneous opposing pinch."""
    if prior.urdf_hash != ROBOT.urdf_hash or prior.joint_names != ROBOT.joint_names:
        raise ValueError("wrong embodiment")
    eligible = ((prior.importance > 0) & (prior.pad_error_m <= .002)).all(axis=1)
    if not eligible.any():
        raise ValueError("no registered two-pad contact within 2 mm")
    return eligible


def run(directory, *, arm="guided", rounds=3, pairs=2, seed=7, prior=None):
    if rounds < 1 or pairs < 1 or seed < 0 or arm not in ARMS:
        raise ValueError("invalid experiment settings")
    if prior is not None:
        validate_prior(prior)
    torch.manual_seed(seed)
    exp = Experiment(directory, seed)
    write(exp.root/"manifest.json", dict(schema="pinch_v1", arm=arm, rounds=rounds, pairs=pairs,
          seed=seed, urdf_hash=ROBOT.urdf_hash, joints=ROBOT.joint_names, engine=mj.__version__,
          solver="MuJoCo Newton elliptic condim=3 Euler", dt=DT, steps_per_command=STEPS,
          skin="uncalibrated bilinear normal force / lumped area", camera="orthographic_v1",
          policy_levels_n=list(LEVELS), training_scope="fixture_only", hardware_eligible=False))
    if prior is not None:
        np.savez_compressed(exp.root/"human_prior.npz", **asdict(prior))
    exp.initialize(seed, prior)
    exp.checkpoint()
    memory = defaultdict(list)
    pool = catalog(seed)
    # Fixed development support, never fed to forecast training. No final test selection.
    dev_seed = seed + 1_000_000
    initial = exp.develop(exp.actor, "development", dev_seed)
    curve = [initial.mean().item()]
    frozen = None
    for step in range(1, rounds+1):
        exp.step = step
        scenarios = [Task(Scene(**p["scene"]), seed+step*pairs) for p in pool]
        predicted, policy = exp.forecast(scenarios)
        if arm == "frozen" and frozen is None:
            # Freeze the initial predictor's top six candidates for all subsequent rounds.
            frozen = np.argsort((predicted*policy).sum(1))[:6]
        prob = distribution(arm, pool, predicted, policy, memory, step)
        if frozen is not None:
            prob[:] = 0
            prob[frozen] = 1/len(frozen)
        selected = int(exp.rng.choice(len(pool), p=prob))
        p = pool[selected]
        family = p["mutation"]
        exp.log(role="selection", family=family, selected=selected, probabilities=prob.tolist(),
                programs=[asdict(s) for s in scenarios], candidates=[s.key for s in scenarios], target=p["target"], source=p["id"],
                forecast=predicted.tolist(), blind_policy=policy.tolist())
        trials, records, reference = [], [], []
        for draw in range(pairs):
            reset = seed + step*pairs + draw
            task = Task(scenarios[selected].scene, reset)
            witness, _ = exp.rollout(task, 4, "witness", train=True)
            negative, _ = exp.rollout(task, 0, "negative_control", train=True)
            if not witness.success or negative.success:
                exp.log(role="unresolved", scenario=task.key)
                continue
            pred = exp.forecast([task])[0][0]
            uniform = exp.rng.random()
            trial, record = exp.pair(task, pred, family, uniform)
            trials.append(trial)
            records.append(record)
            # Matched reference learner trains on the centered parent.
            parent = Task(PARENT, reset)
            parent_pred = exp.forecast([parent])[0][0]
            reference.append(exp.pair(parent, parent_pred, "parent", uniform)[1])
        if trials:
            gap = paired_hint_gap(trials)
            before = deepcopy(exp.actor)
            update(before, reference)
            update(exp.actor, records)
            control = exp.develop(before, "reference_development", dev_seed)
            evaluated = exp.develop(exp.actor, "development", dev_seed)
            gain = (evaluated-control).mean().item()
            difficulty = min(1., gap["blind_rate"]/.4, (1-gap["blind_rate"])/.4)
            spade = .4*max(0., gap["signed_gap"]) + .6*difficulty
            memory[family].append(dict(spade=spade, gain=gain, gap=gap["signed_gap"]))
            exp.log(role="progress", family=family, **gap, gain=gain, spade=spade,
                    development=evaluated.tolist(), reference=control.tolist())
            curve.append(evaluated.mean().item())
        else:
            curve.append(curve[-1])
        exp.fit_world()
        exp.checkpoint()
    exp.audit(seed + 2_000_000)
    result = dict(arm=arm, seed=seed, development_success=curve,
                  physics_ticks=exp.physics_ticks, distinct_training_rollouts=len(exp.train),
                  seconds=perf_counter()-exp.start, promotion=False)
    write(exp.root/"summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=(*ARMS, "all"), default="guided")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--human-zarr", type=Path)
    parser.add_argument("--world-from-object", type=Path, help="registered [T,4,4] NPY")
    args = parser.parse_args()
    torch.set_num_threads(1)
    prior = None
    if args.human_zarr or args.world_from_object:
        if not (args.human_zarr and args.world_from_object):
            parser.error("human transfer needs both a Stage 1 episode and registration")
        from tactile_spade.storage import TactileZarrParquetStore
        source = args.human_zarr
        if not source.is_dir() or source.parent.name != "human_episodes" or source.suffix != ".zarr":
            parser.error("expected store/human_episodes/<id>.zarr")
        ep = TactileZarrParquetStore(source.parent.parent).load_human_episode(source.stem)
        prior = retarget(ep, ROBOT, np.load(args.world_from_object), np.zeros(2))
        if not prior.importance.any():
            parser.error("no supported contacts")
    for arm in ARMS if args.arm == "all" else [args.arm]:
        path = args.out/arm if args.arm == "all" else args.out
        print(json.dumps(run(path, arm=arm, rounds=args.rounds, pairs=args.pairs,
                             seed=args.seed, prior=prior)), flush=True)


if __name__ == "__main__":
    main()
