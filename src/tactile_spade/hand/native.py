"""Compile a supported URDF tree and execute position references in native MuJoCo."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .recording import FPS

SUB = 32
GOALS = ("press", "release", "turn")
CORNERS = 2*np.indices((2, 2, 2)).reshape(3, 8).T-1


@dataclass(frozen=True)
class Scene:
    task: str = "press"
    stiffness: float = 80.
    gap_m: float = 0.
    friction: float = .6

    def __post_init__(self):
        if (self.task not in GOALS or not 10 <= self.stiffness <= 300
                or not -.002 <= self.gap_m <= .01 or not .2 <= self.friction <= 1.):
            raise ValueError("unsupported program")


def vec(x):
    return " ".join(map(str, x))


def quat(rpy):
    return vec(np.roll(Rotation.from_euler("xyz", rpy).as_quat(), 1))


def compile_hand(robot, capture, scene):
    """Explicit drive and inertial assumptions for simulation, including a driven wrist."""
    source = ET.parse(Path(robot.urdf_path)).getroot()
    links = {link.get("name"): link for link in source.findall("link")}
    if len(source.findall("joint")) != robot.num_dof or source.findall(".//mimic"):
        raise ValueError("only independent prismatic and revolute joints supported")
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=str(1/FPS/SUB), gravity="0 0 -9.81",
                  solver="Newton", cone="elliptic", tolerance="1e-10", integrator="implicitfast")
    world = ET.SubElement(root, "worldbody")
    bases = set(links)-{j.child_link for j in robot.joints}
    if len(bases) != 1 or links[next(iter(bases))].find("collision") is not None:
        raise ValueError("requires a single noncolliding root")
    bodies = {next(iter(bases)): world}
    actuator = ET.SubElement(root, "actuator")
    for j in robot.joints:
        if j.parent_link not in bodies or j.child_link in bodies:
            raise ValueError("expected joints in topological order")
        body = ET.SubElement(bodies[j.parent_link], "body", name=j.child_link, gravcomp="1",
                             pos=vec(j.origin_xyz), quat=quat(j.origin_rpy))
        bodies[j.child_link] = body
        slide = j.joint_type == "prismatic"
        ET.SubElement(body, "joint", name=j.name, type="slide" if slide else "hinge",
                      range=vec([j.lower, j.upper]), axis=vec(j.axis), armature=".01" if slide else ".0002")
        link = links[j.child_link]
        inert = link.find("inertial")
        if inert is not None:
            origin = inert.find("origin")
            inertia = inert.find("inertia")
            if any(float(inertia.get(k, "0")) for k in ("ixy", "ixz", "iyz")):
                raise ValueError("non-diagonal inertia needs principal-axis conversion")
            ET.SubElement(body, "inertial", pos=origin.get("xyz", "0 0 0") if origin is not None else "0 0 0",
                          quat=quat(np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)),
                          mass=inert.find("mass").get("value"),
                          diaginertia=vec([inertia.get(k) for k in ("ixx", "iyy", "izz")]))
        elif not link.findall("collision") and j.name.startswith("wrist_"):
            ET.SubElement(body, "inertial", pos="0 0 0", mass=".01", diaginertia=".0001 .0001 .0001")
        else:
            raise ValueError(f"missing inertia on {j.child_link}")
        for coll in link.findall("collision"):
            geo = coll.find("geometry")[0]
            if geo.tag in ("capsule", "cylinder"):
                size = [geo.get("radius"), float(geo.get("length"))/2]
            elif geo.tag == "sphere":
                size = [geo.get("radius")]
            elif geo.tag == "box":
                size = np.fromstring(geo.get("size"), sep=" ")/2
            else:
                raise ValueError(f"unsupported collision {geo.tag}")
            origin = coll.find("origin")
            attrs = origin.attrib if origin is not None else {}
            ET.SubElement(body, "geom", type=geo.tag, size=vec(size), pos=attrs.get("xyz", "0 0 0"),
                          quat=quat(np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")),
                          contype="1", conaffinity="2", friction=f"{scene.friction} .001 .001")
        ET.SubElement(actuator, "position", joint=j.name, kp="1600" if slide else "5",
                      kv="55" if slide else ".08", ctrlrange=vec([j.lower, j.upper]),
                      forcerange=vec([-j.effort, j.effort]))
    center = capture.center_m + [scene.gap_m, 0, 0]
    target = ET.SubElement(world, "body", name="task_object", pos=vec(center), gravcomp="1")
    turn = scene.task == "turn"
    ET.SubElement(target, "joint", name="task_axis", type="hinge" if turn else "slide",
                  axis="0 1 0" if turn else "1 0 0", pos="0 0 -.04" if turn else "0 0 0",
                  stiffness=str(scene.stiffness*(.04**2 if turn else 1.)),
                  damping=".004" if turn else "2", range="0 .7" if turn else "0 .03")
    ET.SubElement(target, "geom", type="box", size=vec(capture.half_m), mass=".08",
                  contype="2", conaffinity="1", friction=f"{scene.friction} .001 .001",
                  name="contact_object")
    xml = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    if [model.joint(i).name for i in range(model.njnt-1)] != robot.joint_names:
        raise ValueError("URDF order differs from native joint order")
    return model, xml


def project(tax, lookup, length, edges, local_forces):
    """Assign loaded points in link-local batches. Preserve uncovered force in the ledger."""
    normal = np.zeros((length, tax.num_taxels), np.float32)
    best = np.full(len(edges), .0035)
    for hand, pads in lookup.items():
        rows = np.flatnonzero(edges[:, 1] == hand)
        if not len(rows):
            continue
        for idx in pads:
            distance = np.linalg.norm(edges[rows, None, 3:6] - tax.local_positions[idx], axis=2)
            nearest = idx[distance.argmin(axis=1)]
            gap = distance.min(axis=1)
            facing = (local_forces[rows] * tax.local_normals[nearest]).sum(axis=1)
            use = (gap < best[rows]) & (facing > .5 * edges[rows, -1])
            best[rows[use]] = gap[use]
            edges[rows[use], 2] = nearest[use]
    covered = edges[edges[:, 2] >= 0]
    np.add.at(normal, (covered[:, 0].astype(int), covered[:, 2].astype(int)), covered[:, -1])
    return normal


def _validate(robot, previous, actions, external):
    if (actions.ndim != 2 or actions.shape[1] != robot.num_dof or not len(actions)
            or not np.isfinite(actions).all() or (actions > robot.q_max).any()
            or (actions < robot.q_min).any()
            or (np.abs(np.diff(np.vstack([previous, actions]), axis=0))*FPS >
                np.array([j.velocity for j in robot.joints])+1e-5).any()):
        raise ValueError("invalid or rate-infeasible position references")
    if external.shape != (len(actions),) or not np.isfinite(external).all():
        raise ValueError("invalid fixture load schedule")


@dataclass(frozen=True)
class Branch:
    """A read-only decision boundary. Each child owns a full copy of MuJoCo state."""
    robot: object
    scene: Scene
    model: mj.MjModel
    xml: str
    state: mj.MjData
    lookup: dict
    segments: tuple = ()

    def advance(self, commands, external=None, *, travel_only=False):
        commands = np.asarray(commands).copy()
        loads = np.zeros(len(commands)) if external is None else np.asarray(external).copy()
        _validate(self.robot, self.state.ctrl, commands, loads)
        d = copy(self.state)
        if travel_only:
            # For ranking only. This omits pressure, contact and effort validation.
            axis = np.empty(len(commands))
            for i, u in enumerate(commands):
                d.ctrl[:] = u
                d.qfrc_applied[-1] = loads[i]
                mj.mj_step(self.model, d, nstep=SUB)
                axis[i] = d.qpos[-1]
            if not np.isfinite(axis).all() or any(w.number for w in d.warning):
                raise ValueError("invalid native preview")
            return axis
        segment = _integrate(self, d, commands, loads)
        return Branch(self.robot, self.scene, self.model, self.xml, d, self.lookup,
                      self.segments + (segment,))

    def trace(self):
        if not self.segments:
            raise ValueError("no executed commands")
        result = {}
        for key in self.segments[0]:
            if key in ("time_s", "contacts"):
                continue
            result[key] = np.concatenate([seg[key][int(i > 0 and key in ("q", "qd")):]
                                          for i, seg in enumerate(self.segments)])
        edges = []
        offset = 0
        for seg in self.segments:
            points = seg["contacts"].copy()
            points[:, 0] += offset
            edges.append(points)
            offset += len(seg["effort"])
        result["contacts"] = np.concatenate(edges)
        result["time_s"] = np.arange(offset+1)/(FPS*SUB)
        return result


def reset(robot, capture, scene):
    n = robot.num_dof
    model, xml = compile_hand(robot, capture, scene)
    d = mj.MjData(model)
    d.qpos[:n] = capture.q_ref[0]
    d.ctrl[:] = capture.q_ref[0]
    mj.mj_forward(model, d)
    if any(c.dist < -1e-5 for c in d.contact):
        raise ValueError("penetrating reset")
    transforms = robot.forward_kinematics_np(d.qpos[:n])[0]
    for joint in robot.joints:
        expected = transforms[robot.link_to_id[joint.child_link]]
        actual = d.body(joint.child_link)
        if (not np.allclose(actual.xpos, expected[:3, 3], atol=1e-6)
                or not np.allclose(actual.xmat.reshape(3, 3), expected[:3, :3], atol=1e-6)):
            raise ValueError("FK disagreement")
    tax = robot.taxels
    lookup = {}
    for pad in robot.pads:
        link = model.body(pad.link_name).id
        lookup.setdefault(link, []).append(np.flatnonzero(tax.pad_ids == pad.pad_id))
    return Branch(robot, scene, model, xml, d, lookup)


def _integrate(branch, d, actions, external):
    robot, scene, model, lookup = branch.robot, branch.scene, branch.model, branch.lookup
    tax, n = robot.taxels, robot.num_dof
    obj = model.geom("contact_object").id
    body = model.body("task_object").id
    length = len(actions)*SUB
    q, qd = np.empty((2, length+1, n+1))
    q[0], qd[0] = d.qpos, d.qvel
    effort = np.empty((length, n))
    pose = np.empty((length, 7))
    wrench = np.zeros((length, 6))
    local_forces = []
    residual = np.zeros(length)
    records = []
    for tick in range(length):
        d.ctrl[:] = actions[tick//SUB]
        d.qfrc_applied[-1] = external[tick//SUB]
        mj.mj_step(model, d)
        q[tick+1], qd[tick+1] = d.qpos, d.qvel
        effort[tick] = d.actuator_force
        pose[tick] = np.r_[d.xpos[body], d.xquat[body]]
        for k, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            a, b = c.geom
            if obj not in (a, b):
                raise ValueError("unmodeled collision")
            hand = model.geom_bodyid[a if b == obj else b]
            load = np.empty(6)
            mj.mj_contactForce(model, d, k, load)
            if load[0] <= 0:
                continue
            f = (1 if b == obj else -1)*(load[:3] @ c.frame.reshape(3, 3))
            wrench[tick, :3] += f
            wrench[tick, 3:] += np.cross(c.pos-d.xipos[body], f)
            local = (c.pos-d.xpos[hand]) @ d.xmat[hand].reshape(3, 3)
            point = (c.pos-d.xpos[body]) @ d.xmat[body].reshape(3, 3)
            local_forces.append(f @ d.xmat[hand].reshape(3, 3))
            records.append([tick, hand, -1, *local, *point, *c.pos, *f, load[0]])
        # Compare with generalized contact forces excluding stop/limit reaction.
        axis_moment = wrench[tick, 3:] + np.cross(d.xipos[body]-d.xanchor[-1], wrench[tick, :3])
        projected = axis_moment[1] if scene.task == "turn" else wrench[tick, 0]
        rows = np.flatnonzero(d.efc_type >= int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
        if model.opt.jacobian == mj.mjtJacobian.mjJAC_SPARSE or model.nv >= 60:
            raise ValueError("requires dense constraint Jacobian")
        native = (d.efc_J.reshape(d.nefc, model.nv)[rows, -1] @ d.efc_force[rows])
        residual[tick] = projected-native
    edges = np.asarray(records).reshape(-1, 16)
    normal = project(tax, lookup, length, edges, np.asarray(local_forces))
    trace = dict(q=q, qd=qd, effort=effort, object_pose=pose, hand_wrench=wrench,
                 pressure_pa=normal/tax.areas, contacts=edges, external=external,
                 accepted=actions, time_s=np.arange(length+1)/(FPS*SUB), closure=residual)
    if (not all(np.isfinite(x).all() for x in trace.values()) or any(w.number for w in d.warning)
            or np.max(abs(residual)) > 1e-5 or np.any(abs(effort) > robot.tau_max+1e-6)):
        raise ValueError("native solver, telemetry or force closure failure")
    return trace


def replay(robot, capture, scene, actions, external=None):
    if np.shape(actions) != capture.q_ref[1:].shape:
        raise ValueError("expected one command per interval")
    child = reset(robot, capture, scene).advance(actions, external)
    return child.segments[0], child.xml


def judge(trace, scene):
    """Task thresholds are fixture diagnostics. Count success only after actual hand contact."""
    travel = trace["q"][1:, -1]*(.04 if scene.task == "turn" else 1.)
    terminal = travel[-SUB:].mean()
    reached = travel.max() >= .004
    held = travel[-SUB:].min() >= .004
    released = abs(travel[-SUB:]).max() <= .001 and not trace["hand_wrench"][-SUB:].any()
    peak = float(np.linalg.norm(trace["hand_wrench"][:, :3], axis=1).max())
    success = bool(0 < peak <= 12 and (reached and released if scene.task == "release" else held))
    return dict(success=success, peak_force_n=peak, max_travel_m=float(travel.max()),
                final_travel_m=float(terminal), max_closure=float(np.max(abs(trace["closure"]))),
                peak_taxel_pa=float(trace["pressure_pa"].max()), contact_points=len(trace["contacts"]))
