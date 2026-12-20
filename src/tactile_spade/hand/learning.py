"""Flow matching, sampled forecasts and a residual contextual policy over robot references."""

from dataclasses import asdict
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .corpus import Session, targets, write
from .cosmos import HISTORY, World
from .native import GOALS, Scene, judge, reset
from .commands import MODES, check_rates, chunk


def optimize(model, optimizer, capture, scene, data, start, horizon):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    history = model.prepare(capture, scene, data, start, horizon)
    loss = model.loss(history, data, start, horizon)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=loss.item(), gradient_norm=norm.item(), start=start, horizon=horizon)


def trainer(model):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                             lr=3e-4 if model.base == "tiny" else 2e-5)


def train(paths, out, base, device, steps, horizon, seed, *, feedback=False):
    if steps <= 0 or horizon < 1 or horizon > 24:
        raise ValueError("positive training steps and horizon 1..24 required")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Bound memory by active sessions and derived windows, not by corpus size.
    open_session = lru_cache(maxsize=2)(Session)
    first = open_session(paths[0])
    for path in paths:
        if json.loads((Path(path)/"manifest.json").read_text())["urdf"] != first.robot.urdf_hash:
            raise ValueError("mixed hand identities")

    @lru_cache(maxsize=12)
    def record(path, task, mode):
        session = open_session(path)
        if session.robot.urdf_hash != first.robot.urdf_hash:
            raise ValueError("mixed hand identities")
        return session.read(task, mode)
    model = World(first.robot, base, device)
    if feedback:
        model.enable_feedback()
    optimizer = trainer(model)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with (out/"train.jsonl").open("w") as log:
        for i in range(steps):
            path = paths[0] if len(paths) == 1 else paths[int(rng.integers(len(paths)))]
            s = open_session(path)
            task = GOALS[i % len(GOALS)]
            branch = (i//len(GOALS)) % len(s.info["branches"])
            mode = s.info["branches"][branch]
            scene, data = record(path, task, mode)
            n = len(data["action"])
            h = min(n-HISTORY+1, horizon)
            start = int(rng.integers(HISTORY-1, n-h+1))
            row = optimize(model, optimizer, s.capture, scene, data, start, h)
            log.write(json.dumps(dict(step=i, task=task, branch=branch, mode=mode, capture=s.info["capture"], **row))+"\n")
    model.save(out/"world.pt")
    report = dict(base=model.identity, version=model.version, steps=steps, seed=seed, urdf=first.robot.urdf_hash,
                  last_step=row, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    write(out/"training.json", report)
    return report


@torch.no_grad()
def predict(model, session, task, start, horizon, steps, seed, out, actions=None):
    scene, data = session.read(task)
    if actions is not None:
        # Branch only after the shared prefix. Preserve recorded states up to the branch.
        actions = np.load(actions, allow_pickle=False)
        if actions.shape != (horizon, session.robot.num_dof):
            raise ValueError("expected one future position vector per command")
        data["action"][start:start+horizon] = actions
    check_rates(session, data["action"][:start+horizon])
    model.eval()
    history = model.prepare(session.capture, scene, data, start, horizon)
    fields = model.sample(history, horizon, steps, seed)
    with Path(out).open("xb") as f:
        np.savez_compressed(f, **fields, accepted=data["action"][start:start+horizon],
                            time_s=session.capture.time_s[start+1:start+horizon+1],
                            urdf=session.robot.urdf_hash, capture=session.info["capture"],
                            task=task, start=start, prediction_only=True)
    return {key: list(value.shape) for key, value in fields.items()}


def fork(session, scene, start):
    branch = reset(session.robot, session.capture, scene).advance(session.capture.q_ref[1:start+1])
    return branch, targets(session.robot, session.capture, branch.segments[0])


def prefix(session, scene, start):
    return fork(session, scene, start)[1]


def observation(scene, history):
    """The actor knows its task and the actual prefix. It cannot read the scene parameters."""
    return torch.tensor(np.r_[np.eye(len(GOALS))[GOALS.index(scene.task)],
                               history["q"][-1], history["qd"][-1],
                               history["pressure"][-1]/1e5], dtype=torch.float32)


def choose(actor, obs, draw, hint=None):
    logits = actor(obs)
    if hint is not None:
        cue = torch.zeros_like(logits)
        cue[hint] = 2.
        logits = logits+cue
    logp = logits.log_softmax(-1)
    mode = int(np.searchsorted(logp.detach().double().softmax(0).numpy().cumsum(), draw))
    return mode, logp[mode]


def greedy_development(s, actor, start):
    scores = {}
    for task in GOALS:
        scene = Scene(task, 96., .001, .55)
        branch, prior = fork(s, scene, start)
        obs = observation(scene, prior)
        mode = int(actor(obs).argmax())
        trace = branch.advance(chunk(s, start, mode)[start:]).trace()
        scores[task] = judge(trace, scene)["success"]
    return scores


def curriculum(session, model, out, rounds, seed, sampling_steps, resume=None):
    """Bounded training rounds. No hardware I/O. One blind policy update per task per round."""
    if rounds <= 0:
        raise ValueError("positive rounds required")
    s = session
    n = len(s.capture.q_ref)-1
    if not 12 <= n <= 48:
        raise ValueError("use a registered 12..48 command skill segment")
    start = n//2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor = nn.Sequential(nn.Linear(3+2*s.robot.num_dof+s.robot.taxels.num_taxels, 64),
                          nn.Tanh(), nn.Linear(64, len(MODES)))
    policy = torch.optim.Adam(actor.parameters(), lr=.01)
    fit = trainer(model)
    archive = {}
    first_round = 0
    if resume is not None:
        state = torch.load(resume/"learner.pt", weights_only=True, map_location="cpu")
        if state["capture"] != s.info["capture"]:
            raise ValueError("resume requires the original capture")
        model.restore(resume/"world.pt")
        actor.load_state_dict(state["actor"])
        policy.load_state_dict(state["optimizer"])
        fit.load_state_dict(state["fit"])
        archive = state["archive"]
        first_round = state["rounds"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if model.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
    history = [greedy_development(s, actor, start)]
    for iteration in range(first_round, first_round+rounds):
        model.eval()
        updates, evidence, rows = [], [], []
        for task in GOALS:
            candidates = []
            draw = float(rng.random())
            for level, (k, gap) in enumerate(((45., 0.), (105., .002), (155., .003))):
                scene = Scene(task, k, gap, float(rng.uniform(.4, .8)))
                branch, prior = fork(s, scene, start)
                obs = observation(scene, prior)
                mode, logp = choose(actor, obs, draw)
                plan = chunk(s, start, mode)
                with torch.no_grad():
                    features = model.prepare(s.capture, scene, dict(prior, action=plan, external=np.zeros(n)), start, n-start)
                    sample = model.sample(features, n-start, sampling_steps, seed+iteration)
                travel = sample["task_axis"][:, 0]*(.04 if task == "turn" else 1.)
                margin = min(travel.max()-.004, .001-abs(travel[-1])) if task == "release" else travel[-1]-.004
                key = task+str(level)
                old = archive.get(key, dict(visits=0, regret=0., progress=0.))
                score = (float(np.clip(-margin/.004, -1., 1.)) + old["regret"]
                         + old["progress"] + 1/(1+old["visits"]))
                candidates.append((score, scene, key, obs, mode, logp, prior, old, float(margin), branch))
            scores = np.array([c[0] for c in candidates])
            prob = np.exp(scores-scores.max())
            prob = .8*prob/prob.sum()+.2/len(prob)
            selected = int(rng.choice(len(prob), p=prob))
            _, scene, key, obs, mode, logp, prior, old, margin, branch = candidates[selected]
            trials = {}

            def realize(index):
                if index not in trials:
                    verdict, data = s.execute(out, f"{iteration}-{task}-{index}", scene, chunk(s, start, index), branch)
                    if not all(np.array_equal(prior[k], data[k][:start]) for k in prior):
                        raise ValueError("branch did not preserve the measured prefix")
                    trials[index] = verdict
                    evidence.append((scene, data))
                return trials[index]

            blind = realize(mode)
            witness = next((i for i in range(len(MODES)) if realize(i)["success"]), None)
            row = dict(task=task, scene=asdict(scene), selected=selected, probabilities=prob.tolist(),
                       candidates=[asdict(c[1]) for c in candidates], scores=scores.tolist(),
                       margin_m=margin, mode=mode, draw=draw, likelihood=logp.exp().item(),
                       blind=blind, witness=witness, key=key)
            if witness is not None:
                guided, _ = choose(actor, obs, draw, witness)
                hint = realize(guided)
                gap = int(hint["success"])-int(blind["success"])
                # The log-probability belongs to the sampled blind action only.
                updates.append(-logp*(float(blind["success"])-.5))
                row.update(hinted_mode=guided, hint=hint, signed_gap=gap, status="eligible")
                archive[key] = dict(visits=old["visits"]+1, regret=gap, progress=0.)
            else:
                row.update(status="unresolved")
            rows.append(row)
        if updates:
            policy.zero_grad()
            torch.stack(updates).mean().backward()
            policy.step()
        losses = [optimize(model, fit, s.capture, scene, data, start, n-start)["loss"]
                  for scene, data in evidence]
        dev = greedy_development(s, actor, start)
        for row in rows:
            task = row["task"]
            if row["status"] == "eligible":
                archive[row["key"]]["progress"] = int(dev[task])-int(history[-1][task])
        history.append(dev)
        write(out/f"round-{iteration}.json", dict(tasks=rows, development=dev, losses=losses))
    model.save(out/"world.pt")
    torch.save(dict(actor=actor.state_dict(), optimizer=policy.state_dict(), fit=fit.state_dict(),
                    archive=archive, rounds=first_round+rounds, capture=s.info["capture"],
                    rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if model.device.type=="cuda" else None), out/"learner.pt")
    return dict(development=history, memory=archive, promoted=False)
