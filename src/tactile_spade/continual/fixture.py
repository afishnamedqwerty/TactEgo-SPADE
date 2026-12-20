"""Trusted compiler and offline MuJoCo execution for one support-withdrawal task."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from contact_task_designer import Interface, Scene, demand
from tactile_spade.stage2 import RobotHandURDFModel

HAND = Interface()
ROBOT = RobotHandURDFModel(Path(__file__).with_name("pinch.urdf"))
RADIUS = .01  # ideal rack transmission, m/rad
DT = 1 / 960
STEPS = 32
HORIZON = 6
HALF = np.array([HAND.half_span_m, .012, .018])



def digest(record):
    return sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Task:
    scene: Scene
    seed: int
    goal: str = "withdraw_and_hold_v1"

    def __post_init__(self):
        s = self.scene
        if (self.goal != "withdraw_and_hold_v1" or type(self.seed) is not int
                or self.seed < 0 or not .04 <= s.mass_kg <= .2
                or not .25 <= s.friction <= .9 or abs(s.com_x_m) > .015
                or abs(s.external_torque_y_nm) > .02):
            raise ValueError("unsupported task or reset")
        if not demand(HAND, s)["within_ideal_bounds"]:
            raise ValueError("outside the analytic pinch envelope")

    @property
    def withdrawal(self):
        return 2 * STEPS + int(np.random.default_rng(self.seed).integers(-8, 9))

    @property
    def key(self):
        return digest(dict(task=asdict(self), robot=ROBOT.urdf_hash,
                           engine=mj.__version__, xml=xml(self.scene), withdrawal=self.withdrawal))


def vector(x):
    return " ".join(map(str, x))


def xml(s):
    # Half uniform block, half internal point ballast at x=2d. Parallel-axis shift to COM.
    d, m = s.com_x_m, s.mass_kg
    inertia = m / 6 * (HALF @ HALF - HALF**2) + m * np.array([0., d*d, d*d])
    pads, drives = [], []
    for j, p in zip(ROBOT.joints, ROBOT.pads, strict=True):
        size = [abs(p.origin_local[0]), *(np.array(p.size_uv) / 2)]
        pads.append(f"""
        <body name="{p.name}" pos="{vector(j.origin_xyz)}">
          <joint name="{j.name}" type="slide" axis="{vector(j.axis)}"
                 range="{j.lower} {j.upper}" damping="4"/>
          <geom name="{p.name}" type="box" size="{vector(size)}" mass=".04"/>
        </body>""")
        drives.append(f'<motor joint="{j.name}" gear="{1/RADIUS}" ctrlrange="0 {RADIUS*j.effort}"/>')
    return f"""<mujoco>
      <compiler autolimits="true"/>
      <option timestep="{DT}" gravity="0 0 -{HAND.gravity_m_s2}" solver="Newton"
              cone="elliptic" tolerance="1e-10" iterations="80"/>
      <default><geom condim="3" friction="{s.friction} .001 .001"
                 solref=".003 1" solimp=".98 .995 .001"/></default>
      <worldbody>
        {''.join(pads)}
        <body name="block"><freejoint/>
          <inertial pos="{d} 0 0" mass="{m}" diaginertia="{vector(inertia)}"/>
          <geom name="object" type="box" size="{vector(HALF)}"/>
        </body>
        <body mocap="true" pos="0 0 -.023">
          <geom name="support" type="box" size=".025 .02 .005"/>
        </body>
      </worldbody>
      <actuator>{''.join(drives)}</actuator>
    </mujoco>"""


@lru_cache(maxsize=128)
def compile_scene(scene):
    model = mj.MjModel.from_xml_string(xml(scene))
    if ([model.geom(i).name for i in range(model.ngeom)] != ["L", "R", "object", "support"]
            or model.body(3).name != "block"):
        raise ValueError("collision or body order changed")
    return model


def contacts(model, data):
    """Signed forces on the object, world axes, moments about the instantaneous COM."""
    hand = np.zeros(6)
    support = np.zeros(6)
    edges = []
    for k, c in enumerate(data.contact):
        if c.efc_address < 0:
            continue
        a, b = c.geom
        if 2 not in (a, b):
            raise ValueError("unexpected collision pair")
        partner = a if b == 2 else b
        local = np.empty(6)
        mj.mj_contactForce(model, data, k, local)
        if local[0] <= 0:
            continue
        frame = c.frame.reshape(3, 3)
        force = (1 if b == 2 else -1) * (local[:3] @ frame)
        wrench = support if partner == 3 else hand
        wrench[:3] += force
        wrench[3:] += np.cross(c.pos - data.xipos[3], force)
        # Source and destination anchors in their own material coordinates.
        uv = (c.pos - data.geom_xpos[partner]) @ data.geom_xmat[partner].reshape(3, 3)
        xyz = (c.pos - data.geom_xpos[2]) @ data.geom_xmat[2].reshape(3, 3)
        edges.append([partner, *c.pos, *uv, *xyz, *force, c.dist, local[0]])
    return hand, support, edges


def rasterize(edges, ticks):
    """Bilinear pad and trilinear block vertex force reconstructions from point loads."""
    pads = np.zeros((ticks, 2, 4, 3))
    block = np.zeros((ticks, 8, 3))
    touch = np.zeros((ticks, 2, 4))
    hp = edges[edges[:, 1] < 2]
    t, p = hp[:, :2].astype(int).T
    sizes = np.array([pad.size_uv for pad in ROBOT.pads]) / 2
    offsets = ROBOT.taxels.local_positions.reshape(2, 4, 3)[:, :, 1:]
    coord = np.clip(hp[:, 6:8] / sizes[p], -1, 1)
    weights = ((1 + np.sign(offsets[p]) * coord[:, None]) / 2).prod(axis=2)
    forces = hp[:, None, 11:14]
    np.add.at(pads, (t, p), weights[..., None] * forces)
    np.add.at(touch, (t, p), weights * hp[:, -1, None])
    signs = 2 * np.indices((2, 2, 2)).reshape(3, 8).T - 1
    xyz = np.clip(hp[:, 8:11] / HALF, -1, 1)
    bary = ((1 + signs * xyz[:, None]) / 2).prod(axis=2)
    np.add.at(block, t, bary[..., None] * forces)
    # Sparse point contacts become coupled interpolation weights on BOTH surfaces.
    graph = np.zeros((ticks, 2, 4, 8))
    np.add.at(graph, (t, p), weights[..., None] * bary[:, None, :] * hp[:, -1, None, None])
    vertex = np.concatenate([pads.reshape(ticks, 8, 3), block], axis=1)
    return touch.reshape(ticks, 8) / ROBOT.taxels.areas, vertex, graph.reshape(ticks, 8, 8)


def execute(task: Task, torque_nm):
    """One unassisted rollout. Only commanded shaft torques enter the actuators."""
    u = np.asarray(torque_nm, dtype=float)
    if (u.shape != (HORIZON, 2) or not np.isfinite(u).all()
            or (u < 0).any() or (u > HAND.per_pad_force_limit_n * RADIUS).any()):
        raise ValueError("invalid command")
    model = compile_scene(task.scene)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    withdrawal = task.withdrawal
    ticks = HORIZON * STEPS
    states = [np.r_[data.qpos, data.qvel]]
    edges, loads = [], []
    for t, cmd in enumerate(u.repeat(STEPS, axis=0)):
        if t == withdrawal:
            data.mocap_pos[0, 2] = -1.
            data.xfrc_applied[3, 4] = task.scene.external_torque_y_nm
        data.ctrl[:] = cmd
        mj.mj_step(model, data)
        # Euler keeps contacts, xipos and actuator forces at the start of the interval.
        hand, support, points = contacts(model, data)
        edges.extend([t, *point] for point in points)
        loads.append(np.r_[hand, support, data.actuator_force, data.qfrc_actuator[:2]])
        states.append(np.r_[data.qpos, data.qvel])
    if any(w.number for w in data.warning):
        raise ValueError("solver warning")
    edges = np.asarray(edges, dtype=float).reshape(-1, 16)
    pressure, vertex, graph = rasterize(edges, ticks)
    loads = np.stack(loads)
    trace = dict(state=np.stack(states), edges=edges, hand_wrench=loads[:, :6],
                 support_wrench=loads[:, 6:12], shaft_nm=loads[:, 12:14],
                 effort_n=loads[:, 14:], accepted_nm=u.copy(), pressure_pa=pressure,
                 vertex_force_n=vertex, contact_graph_n=graph, time_s=np.arange(ticks+1)*DT)
    return trace


def approach(task):
    """Run the shared prefix for candidate scoring without executing a future action."""
    model = compile_scene(task.scene)
    data = mj.MjData(model)
    data.ctrl[:] = .16 * RADIUS
    states = [np.r_[data.qpos, data.qvel]]
    points = []
    for t in range(STEPS):
        mj.mj_step(model, data)
        points.extend([t, *e] for e in contacts(model, data)[2])
        states.append(np.r_[data.qpos, data.qvel])
    pressure, _, _ = rasterize(np.asarray(points).reshape(-1, 16), STEPS)
    return dict(state=np.stack(states), pressure_pa=pressure,
                shaft_nm=np.tile(data.ctrl, (STEPS, 1)))
