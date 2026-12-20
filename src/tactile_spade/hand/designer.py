"""Proposal-side event model. It never generates a simulator force or a policy reward."""

from dataclasses import asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .programs import ACTIONS

ARMS = ("uniform", "stratified", "frozen", "regret", "guided")


def descriptors(program):
    sc = program.scene
    context = [sc.task == "turn", program.release, program.pulse_n*5, sc.stiffness/100,
               sc.gap_m*1000, sc.friction]
    return torch.tensor([context+[i, j == 0, j == 1, j == 2] for i, j in ACTIONS],
                        dtype=torch.float32)


class Events(nn.Module):
    """Compact privileged proposal model. Predict every command pair before any physics."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 48), nn.Tanh(), nn.Linear(48, 32),
                                 nn.Tanh(), nn.Linear(32, 7))

    def forward(self, x):
        return self.net(x)

    def learn(self, optimizer, envs, teacher):
        x = torch.stack([descriptors(e.program) for e in envs])
        rows = []
        for e in envs:
            labels = []
            for path in ACTIONS:
                v = e.scores[path]
                end = v["terminal"]
                labels.append([v["success"], v["regulated"]["success"], v["overload"],
                               v["exposed"], end["force_min_n"], end["peak_pa"]/2e5])
            rows.append(labels)
        y = torch.tensor(rows, dtype=torch.float32)
        # The final head distills only a diagnostic from the frozen world model.
        # Native execution supplies the other six targets, including all failed paths.
        for _ in range(12):
            pred = self(x)
            loss = F.binary_cross_entropy_with_logits(pred[..., :4], y[..., :4])
            loss = loss + F.smooth_l1_loss(pred[..., 4:6], y[..., 4:])
            for i, (mode, peak) in enumerate(teacher):
                loss = loss + .05*F.smooth_l1_loss(pred[i, mode, 6], pred.new_tensor(peak/2e5))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        return float(loss.detach())


@torch.no_grad()
def select(pairs, events, memory, iteration, rng, arm):
    if arm not in ARMS:
        raise ValueError("unknown design arm")
    forecast = events(torch.stack([descriptors(p) for pair in pairs for p in pair]))
    forecast = forecast.reshape(len(pairs), 2, len(ACTIONS), -1)
    rows = []
    for pair, output in zip(pairs, forecast):
        family = pair[0].family
        past = memory.get(family, {})
        visits = past.get("visits", 0)
        # Use the last blind policy distribution on this family, uniform at cold start.
        belief = torch.tensor(past.get("policy", [[1/6]*6]*2))
        prob = output[:, :, :4].sigmoid()
        success = float((prob[:, :, 0]*belief).sum(1).mean())
        difficulty = 1-abs(2*success-1)
        overload = float((prob[:, :, 2]*belief).sum(1).mean())
        disagreement = float((output[:, :, 5]-output[:, :, 6]).abs().mean().clamp(max=1))
        gap = past.get("signed_gap", 0.)
        gain = past.get("gain", 0.)
        # Costs use counted native steps, independent of host scheduling.
        cost = past.get("ticks", 0)/4096
        score = (difficulty + gap + 2*gain + 1/(1+visits) - overload - .15*cost
                 - past.get("unresolved", 0.) - .25*disagreement)
        if arm == "regret":
            score = max(0., gap)
        if arm in ("uniform", "frozen"):
            score = 0.
        rows.append(dict(family=family, programs=[asdict(p) for p in pair], score=score,
                         predicted_success=success, overload_risk=overload,
                         teacher_disagreement=disagreement, visits=visits))
    n = len(rows)
    logits = np.array([r["score"] for r in rows])
    weights = np.exp(logits-logits.max())
    probs = .8*weights/weights.sum()+.2/n
    if arm == "stratified":
        probs = np.eye(n)[iteration % n]
    if arm == "guided":
        # Replay the least recently visited mastered family with explicit probability.
        revisit = [i for i, r in enumerate(rows) if memory.get(r["family"], {}).get("passed")]
        if revisit:
            oldest = min(revisit, key=lambda i: memory[rows[i]["family"]]["iteration"])
            probs = .8*probs+.2*np.eye(n)[oldest]
    selected = int(rng.choice(n, p=probs))
    # An independently drawn alternative provides reference training and a random
    # audit of scenes the selector skipped. Never add it to the main actor batch.
    reference = int(rng.choice([i for i in range(n) if i != selected]))
    for row, p in zip(rows, probs):
        row["probability"] = float(p)
    return selected, reference, rows
