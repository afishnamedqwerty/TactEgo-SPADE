"""Versioned single-session corpus. Keep raw solver steps and derived model targets separate."""

from dataclasses import asdict
import json
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np

from .commands import chunk
from .native import CORNERS, GOALS, SUB, Scene, judge, replay
from .recording import FPS, Capture, hand_model, register, sha


def write(path, row):
    path.write_text(json.dumps(row, indent=2, allow_nan=False)+"\n")


def targets(robot, cap, trace):
    """Command endpoints and interval means. Contact coordinates are normal-load weighted."""
    n = len(trace["accepted"])
    size = robot.taxels.num_taxels
    edges = trace["contacts"]
    frame = edges[:, 0].astype(int)//SUB
    taxel = edges[:, 2].astype(int)
    force = edges[:, 12:15]/SUB
    xyz = np.clip(edges[:, 6:9]/cap.half_m, -1, 1)
    bary = ((1+CORNERS*xyz[:, None, :])/2).prod(2)
    vertices = np.zeros((n, 8, 3))
    np.add.at(vertices, frame, bary[..., None]*force[:, None])
    material = np.zeros((n, size, 3))
    traction = np.zeros_like(material)
    covered = taxel >= 0
    dest = (frame[covered], taxel[covered])
    np.add.at(traction, dest, force[covered])
    np.add.at(material, dest, (xyz*edges[:, -1:]/SUB)[covered])
    pressure = trace["pressure_pa"].reshape(n, SUB, size)
    normal = pressure.mean(1)*robot.taxels.areas
    material /= np.maximum(normal[..., None], 1e-9)
    wrench = trace["hand_wrench"].reshape(n, SUB, 6).mean(1)
    if not np.allclose(vertices.sum(1), wrench[:, :3], atol=1e-5):
        raise ValueError("object vertex reconstruction loses force")
    return dict(q=trace["q"][SUB::SUB, :-1], qd=trace["qd"][SUB::SUB, :-1],
                effort=trace["effort"].reshape(n, SUB, -1).mean(1),
                task_axis=trace["q"][SUB::SUB, -1:], wrench=wrench, vertex_force=vertices,
                pressure=pressure.mean(1), peak=pressure.max(1), taxel_force=traction,
                anchor=material, action=trace["accepted"],
                external=trace["external"] if "external" in trace else np.zeros(n))


class Session:
    def __init__(self, path):
        self.root = Path(path)
        self.info = json.loads((self.root/"manifest.json").read_text())
        self.robot = hand_model(self.root/"hand.urdf")
        if (self.info["schema"] != "hand-1" or self.robot.urdf_hash != self.info["urdf"]
                or sha(self.root/"capture.npz") != self.info["capture"]):
            raise ValueError("capture or hand identity mismatch")
        with np.load(self.root/"capture.npz") as data:
            self.capture = Capture(**dict(data))

    @classmethod
    def prepare(cls, root, video, mocap, urdf, count=300, fixture=False):
        robot = hand_model(urdf)
        cap = register(robot, video, mocap, count)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(urdf, root/"hand.urdf")
        np.savez_compressed(root/"capture.npz", **asdict(cap))
        with np.load(mocap) as f:
            channels = f["pad_names"].tolist()
            source = ("registered_uv_vertex" if "uv_rel" in f else
                      "relative_sidecar" if "load_rel" in f else "proximity_prior")
        manifest = dict(schema="hand-1", branches=[0, 2, 1, 3] if len(cap.q_ref) >= 13 else [0], video=sha(video), mocap=sha(mocap), urdf=robot.urdf_hash,
                        capture=sha(root/"capture.npz"), fixture=fixture, human_prior=source,
                        pressure="simulated_point_force_over_nominal_area", engine=mj.__version__,
                        names=robot.joint_names, pads=channels, fps=FPS, physics_hz=FPS*SUB,
                        max_marker_error_m=float(cap.error_m.max()), hardware_eligible=False)
        write(root/"manifest.json", manifest)
        session = cls(root)
        for task in GOALS:
            for mode in manifest["branches"]:
                label = task if mode == 0 else f"{task}-{mode}"
                actions = cap.q_ref[1:] if mode == 0 else chunk(session, (len(cap.q_ref)-1)//2, mode)
                session.execute(root, label, Scene(task), actions)
        return session

    def execute(self, out, label, scene, action, branch=None):
        if branch is None:
            trace, xml = replay(self.robot, self.capture, scene, action)
        else:
            if branch.robot is not self.robot or branch.scene != scene:
                raise ValueError("wrong scene or hand for branch")
            start = sum(len(x["accepted"]) for x in branch.segments)
            trace, xml = branch.advance(action[start:]).trace(), branch.xml
            if not np.array_equal(trace["accepted"], action):
                raise ValueError("branch prefix mismatch")
        result = judge(trace, scene)
        fields = targets(self.robot, self.capture, trace)
        path = Path(out)/(label+".npz")
        np.savez_compressed(path, **trace, xml=xml, capture=self.info["capture"],
                            scene=json.dumps(asdict(scene)), urdf=self.robot.urdf_hash)
        write(path.with_suffix(".json"), dict(scene=asdict(scene), verdict=result, sha256=sha(path)))
        return result, fields

    def read(self, task, mode=0):
        path = self.root/((task if mode == 0 else f"{task}-{mode}")+".npz")
        row = json.loads(path.with_suffix(".json").read_text())
        if row["sha256"] != sha(path):
            raise ValueError("altered rollout")
        with np.load(path) as trace:
            if (trace["capture"].item() != self.info["capture"]
                    or trace["urdf"].item() != self.robot.urdf_hash
                    or json.loads(trace["scene"].item()) != row["scene"] or row["scene"]["task"] != task):
                raise ValueError("incorrect rollout join")
            expected = (self.capture.q_ref[1:] if mode == 0 else
                        chunk(self, (len(self.capture.q_ref)-1)//2, mode))
            if not np.array_equal(trace["accepted"], expected):
                raise ValueError("command branch mismatch")
            return Scene(**row["scene"]), targets(self.robot, self.capture, trace)
