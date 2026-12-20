"""Batched finite-horizon RL and independent controls on native contact decision trees."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .programs import ACTIONS


class Actor(nn.Module):
    """One shared network at both phase boundaries, restricted to public sensors."""

    def __init__(self, robot, view):
        super().__init__()
        if view not in ("goal", "proprio", "touch"):
            raise ValueError("unsupported observation")
        self.view = view
        p = 2*robot.num_dof
        t = 6+len(robot.pads)
        self.net = nn.Sequential(nn.Linear(5+2*(p+t), 48), nn.Tanh(), nn.Linear(48, 6))

    def forward(self, inputs, swap=False):
        public, motion, touch = inputs
        if self.view == "goal":
            motion = torch.zeros_like(motion)
        if self.view != "touch":
            touch = torch.zeros_like(touch)
        if swap:
            # Swap the two hidden worlds at identical public goal and action history.
            touch = touch.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        scores = self.net(torch.cat((public, motion, touch), dim=-1))
        return torch.where(public[..., 3:4].bool(), scores[..., 3:], scores[..., :3])


def features(probe, now):
    goal, motion, touch = now
    def skin(x):
        y = x.copy()
        y[0] = 5*(x[0]-.4)
        return y
    return goal, np.r_[probe[1], motion], np.r_[skin(probe[2]), skin(touch)]


@dataclass
class Batch:
    """Every row is a scene. Each branch was actually executed in that scene."""
    inputs: tuple
    success: torch.Tensor
    regulated: torch.Tensor
    witnesses: torch.Tensor
    eligible: torch.Tensor
    informative: torch.Tensor

    @classmethod
    def build(cls, envs):
        if len(envs) % 2 or not envs:
            raise ValueError("paired scenes required")
        rows, successes, partial = [], [], []
        for e in envs:
            e.witnesses()
            probe = e.observation()
            rows.append([features(probe, probe)] +
                        [features(probe, e.observation(i)) for i in range(2)])
            successes.append([e.scores[a]["success"] for a in ACTIONS])
            partial.append([e.scores[a]["regulated"]["success"] and not e.scores[a]["overload"]
                            for a in ACTIONS])
        inputs = tuple(torch.tensor(np.array([[r[k] for r in row] for row in rows]),
                                    dtype=torch.float32) for k in range(3))
        valid = torch.tensor(successes, dtype=torch.float32)
        witness = valid.argmax(1)
        good = valid.any(1)
        # Pairs must have a viable action on both sides. No common successful path
        # and distinct measured probes are necessary, but do not establish generalization.
        common = (valid[::2]*valid[1::2]).any(1)
        both = good[::2] & good[1::2]
        separation = abs(inputs[2][::2, 0, 0]-inputs[2][1::2, 0, 0]) / 5
        useful = both & ~common & (separation > .025)
        return cls(inputs, valid, torch.tensor(partial, dtype=torch.float32), witness,
                   good, useful.repeat_interleave(2))

    @staticmethod
    def replay(new, archive):
        """Each archived tree includes all native interventions, so probabilities can be recomputed."""
        rows = [new] + [Batch(**x) for x in archive.values()]
        fields = ["success", "regulated", "witnesses", "eligible", "informative"]
        return Batch(tuple(torch.cat(xs) for xs in zip(*(r.inputs for r in rows))),
                     *(torch.cat([getattr(r, k) for r in rows]) for k in fields))

    def probabilities(self, actor, hint=False, swap=False):
        # Three possible observation histories: the probe, then one after each first move.
        logits = actor(self.inputs, swap)
        if hint:
            cue = torch.zeros_like(logits)
            idx = torch.arange(len(logits))
            first = self.witnesses // 3
            cue[idx, 0, first] = self.eligible.float()*2
            cue[idx, first+1, self.witnesses % 3] = self.eligible.float()*2
            logits = logits+cue
        return logits[:, 0, :2].softmax(-1), logits[:, 1:].softmax(-1)

    @torch.no_grad()
    def evaluate(self, actor, swap=False):
        first, second = self.probabilities(actor, swap=swap)
        f = first.argmax(-1)
        ids = torch.arange(len(f))
        modes = f*3 + second[ids, f].argmax(-1)
        return self.success[ids, modes].tolist()

    @torch.no_grad()
    def paired(self, actor, draws):
        records = []
        for hint in (False, True):
            first, second = self.probabilities(actor, hint=hint)
            idx = torch.arange(len(first))
            i = (first.cumsum(-1) < draws[:, :1]).sum(1).clamp(max=1)
            p = second[idx, i]
            j = (p.cumsum(-1) < draws[:, 1:]).sum(1).clamp(max=2)
            records.append(dict(path=(3*i+j).tolist(), success=self.success[idx, 3*i+j].tolist(),
                                likelihood=(first[idx, i]*p[idx, j]).tolist()))
        blind, hinted = records
        return dict(blind=blind, hinted=hinted, draw=draws.tolist(),
                    gap=[int(h-b) if ok else None for b, h, ok in zip(
                        blind["success"], hinted["success"], self.eligible.tolist())])

    def ceilings(self):
        return dict(scene=float(self.eligible.float().mean()),
                    goal=float(self.success.reshape(-1, 2, 6).mean(1).amax(1).mean()),
                    informative=self.informative.tolist())


def update(actor, optimizer, batch, steps=6):
    """Two-stage soft Bellman backup and policy projection on the native action tree."""
    if not batch.informative.any():
        return None
    # Fit the distribution induced by terminal rewards, including rare branches
    # whose current policy probability is close to zero. No hints or future states
    # enter the deployed policy. All six returns come from independent execution.
    q2 = (.8*batch.success+.2*batch.regulated).reshape(-1, 2, 3)
    temperature = .15
    q1 = temperature*torch.logsumexp(q2/temperature, dim=-1)
    p1 = (q1/temperature).softmax(-1)
    p2 = (q2/temperature).softmax(-1)
    for _ in range(steps):
        pred = actor(batch.inputs)
        first = -(p1*pred[:, 0, :2].log_softmax(-1)).sum(-1)
        second = -(p2*pred[:, 1:].log_softmax(-1)).sum(-1)
        loss = (first + (p1*second).sum(-1))[batch.informative].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return float(loss.detach())
