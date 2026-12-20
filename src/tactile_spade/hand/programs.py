"""Trusted compiler and evaluator for paired, two-decision contact programs."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from .commands import chunk
from .recording import FPS
from .native import SUB, Scene, reset


# Fixed evaluator contract. All limits are synthetic fixture diagnostics.
LOAD_BAND = (.33, .59)
SETTLE = 3  # Additional terminal commands after the reference ends.
ACTIONS = tuple(product(range(2), range(3)))


@dataclass(frozen=True)
class Program:
    scene: Scene
    release: bool
    pulse_n: float

    def __post_init__(self):
        if (self.scene.task not in ("press", "turn") or type(self.release) is not bool
                or not np.isfinite(self.pulse_n) or abs(self.pulse_n) > .25):
            raise ValueError("unsupported contact program")

    @property
    def family(self):
        return (self.scene.task + ("-recover" if self.pulse_n else "")
                + ("-release" if self.release else "-hold"))

    @property
    def ratio(self):
        return .04 if self.scene.task == "turn" else 1.


def candidates(rng, stiffness, levels):
    """The twins share public instructions, reset geometry, material and disturbance."""
    pairs = []
    for task in ("press", "turn"):
        for level in range(levels):
            gap = rng.uniform(.0008, .0012)
            friction = rng.uniform(.43, .77)
            pulse = float(rng.choice([-1, 1])*rng.uniform(.18, .24)) if level >= 2 else 0.
            pairs.append(tuple(Program(Scene(task, k*rng.uniform(.98, 1.02), gap, friction),
                                       bool(level % 2), pulse) for k in stiffness))
    return pairs


def event(segment, ratio, release=False):
    """Score all ticks of the final command. No predicted fields enter this function."""
    travel = segment["q"][-SUB:, -1]*ratio
    normal = segment["contacts"]
    # Include uncovered points in the load predicate, even with missing taxels.
    last = int(len(segment["effort"]) - SUB)
    end = normal[normal[:, 0] >= last]
    load = np.bincount(end[:, 0].astype(int)-last, weights=end[:, -1], minlength=SUB)
    force = np.linalg.norm(segment["hand_wrench"][:, :3], axis=1)
    peak = float(segment["pressure_pa"].max())
    overload = bool(force.max() > 12 or peak > 600000)
    if release:
        achieved = abs(travel).max() <= .001 and not load.any()
    else:
        achieved = (travel.min() >= .0015 and load.min() >= LOAD_BAND[0]
                    and load.max() <= LOAD_BAND[1])
    return dict(success=bool(achieved and not overload), overload=overload,
                min_travel_mm=float(travel.min()*1000), max_abs_travel_mm=float(abs(travel).max()*1000),
                force_min_n=float(load.min()), force_max_n=float(load.max()),
                peak_pa=peak, peak_resultant_n=float(force.max()),
                contact_ticks=int((load > 0).sum()))


def verdict(branch, program, control_axis=None):
    probe, first, *rest = branch.segments
    initial = event(probe, program.ratio)
    regulated = event(first, program.ratio)
    last = event(rest[-1], program.ratio, program.release)
    pulse_shift = 0.
    overload = initial["overload"] or regulated["overload"] or last["overload"]
    if program.pulse_n:
        pulse = rest[0]
        pulse_shift = float(abs(pulse["q"][-1, -1]-control_axis)*program.ratio*1000)
        overload |= event(pulse, program.ratio)["overload"]
    exposed = not program.pulse_n or pulse_shift >= .1
    return dict(success=bool(regulated["success"] and last["success"] and exposed and not overload),
                regulated=regulated, terminal=last, overload=overload, pulse_shift_mm=pulse_shift,
                exposed=bool(exposed))


@dataclass(frozen=True)
class Sensor:
    """Optional first-order pad response. Defaults are an ideal observation of the simulation."""
    gain: float = 1.
    tau_s: float = 0.
    delay_ticks: int = 0
    disabled: tuple = ()

    def history(self, branch):
        tax = branch.robot.taxels
        if (not 0 < self.gain <= 10 or not 0 <= self.tau_s <= 1
                or type(self.delay_ticks) is not int or not 0 <= self.delay_ticks < SUB
                or any(i not in tax.pad_ids for i in self.disabled)):
            raise ValueError("invalid sensor response")
        # Filter the available history with
        # an initially unloaded sensor, including the prefix on every fork.
        p = np.concatenate([x["pressure_pa"] for x in branch.segments])
        if self.tau_s or self.delay_ticks:
            from .calibration import response
            p = response(p, self.tau_s, self.delay_ticks)
        reading = self.gain*p.reshape(-1, SUB, p.shape[1]).mean(1)
        valid = ~np.isin(tax.pad_ids, self.disabled)
        return np.where(valid, reading, 0.), valid

    def observe(self, branch):
        history, valid = self.history(branch)
        return history[-1], valid


def observe(branch, program, sensor, phase, previous):
    """Public goal, actual proprioception, and spatial pressure summaries. No scene parameters."""
    segment = branch.segments[-1]
    tax = branch.robot.taxels
    pressure, mask = sensor.observe(branch)
    normal = pressure*tax.areas
    total = normal.sum()
    loads = np.bincount(tax.pad_ids, weights=normal, minlength=len(branch.robot.pads))
    center = normal @ tax.local_positions / max(1e-8, total)
    touch = np.r_[total, pressure.max()/2e5, mask.mean(), loads, center*10]
    q = segment["q"][-1, :-1]
    qd = segment["qd"][-1, :-1]
    public = np.array([program.scene.task == "turn", program.release, bool(program.pulse_n),
                       phase, previous], dtype=np.float32)
    return (public, np.r_[q*5, qd], touch)


class Episode:
    """Lazy two-stage tree. A previously executed edge is reused only within its own reset."""

    def __init__(self, session, program, sensor=Sensor()):
        self.session, self.program, self.sensor = session, program, sensor
        self.n = len(session.capture.q_ref)-1
        if not 20 <= self.n <= 48:
            raise ValueError("design requires 20..48 registered commands")
        self.start = self.n//2
        self.mid = self.start+(self.n-self.start)//2
        self.second = self.mid+int(bool(program.pulse_n))
        self.root = reset(session.robot, session.capture, program.scene)
        self.probe = self.root.advance(session.capture.q_ref[1:self.start+1])
        self.nodes, self.leaves, self.scores, self.controls = {}, {}, {}, {}
        self.ticks = self.start*SUB

    def observation(self, first=None):
        branch = self.probe if first is None else self.step(first)
        return observe(branch, self.program, self.sensor, int(first is not None),
                       -1 if first is None else first)

    def step(self, first):
        if first not in (0, 1):
            raise ValueError("unknown regulation action")
        if first not in self.nodes:
            plan = chunk(self.session, self.start, first)
            branch = self.probe.advance(plan[self.start:self.mid])
            if self.program.pulse_n:
                # Apply an actual generalized fixture load before the next decision.
                self.controls[first] = float(branch.advance(
                    plan[self.mid:self.second], travel_only=True)[0])
                self.ticks += SUB
                branch = branch.advance(plan[self.mid:self.second],
                                        [self.program.pulse_n*self.program.ratio])
            self.nodes[first] = branch
            self.ticks += (self.second-self.start)*SUB
        return self.nodes[first]

    def finish(self, actions):
        if actions not in ACTIONS:
            raise ValueError("invalid motion pair")
        if actions not in self.leaves:
            first, second = actions
            branch = self.step(first)
            ref = self.session.capture.q_ref
            robot = self.session.robot
            target = ref[0] + (ref[self.second+1:]-ref[0])*(1., 1.35, 0.)[second]
            # Blend the first commands at the boundary and enforce per-axis rates.
            previous = branch.state.ctrl.copy()
            delta = np.array([j.velocity for j in robot.joints])/FPS
            boundary = previous.copy()
            for i in range(len(target)):
                u = boundary + min(1., (i+1)/3)*(target[i]-boundary)
                target[i] = np.clip(u, np.maximum(previous-delta, robot.q_min),
                                    np.minimum(previous+delta, robot.q_max))
                previous = target[i]
            # Execute an explicit final hold, with no invented future camera exposures.
            target = np.concatenate((target, np.repeat(target[-1:], SETTLE, axis=0)))
            leaf = branch.advance(target)
            self.ticks += len(target)*SUB
            self.leaves[actions] = leaf
            self.scores[actions] = verdict(leaf, self.program, self.controls.get(first))
        return self.leaves[actions]

    def witnesses(self):
        for a in ACTIONS:
            self.finish(a)
        return [a for a in ACTIONS if self.scores[a]["success"]]

    def record(self):
        return dict(program=asdict(self.program), family=self.program.family, ticks=self.ticks,
                    outcomes=[dict(actions=k, **v) for k, v in self.scores.items()])
