"""Time registration of an ego stream and optical hand/object markers, in SI."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from tactile_spade.stage2 import RobotHandURDFModel

FPS = 30
SIZE = 192


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_video(path, count):
    """Use presentation time, retaining the original timestamp of each sampled frame."""
    if count < 6:
        raise ValueError("too few requested frames")
    path = str(Path(path).resolve(strict=True))
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
                                   "-of", "json", "-read_intervals", f"%+#{count}", path])
    times = np.array([float(f["best_effort_timestamp_time"]) for f in json.loads(raw)["frames"]])
    if len(times) < 6 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("need at least six video frames with increasing PTS")
    frames = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0", "-frames:v", str(len(times)),
        "-vf", f"scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2",
        "-vsync", "0", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    return times, np.frombuffer(frames, np.uint8).reshape(len(times), SIZE, SIZE, 3)


def hand_model(path):
    tree = ET.parse(path)
    links = {link.get("name") for link in tree.findall("link")}
    children = [j.find("child").get("link") for j in tree.findall("joint")]
    known = links-set(children)
    if len(known) != 1:
        raise ValueError("expected a single rooted hand tree")
    for j, child in zip(tree.findall("joint"), children):
        if child in known or child not in links or j.find("parent").get("link") not in known:
            raise ValueError("expected acyclic URDF in topological order")
        known.add(child)
    robot = RobotHandURDFModel(path)
    if (not robot.pads or len(set(robot.joint_names)) != robot.num_dof
            or [p.pad_id for p in robot.pads] != list(range(len(robot.pads)))
            or len(set(p.name for p in robot.pads)) != len(robot.pads)
            or not np.all(robot.taxels.areas > 0) or np.any(robot.q_min >= robot.q_max)
            or not np.all(robot.tau_max > 0) or any(j.velocity <= 0 for j in robot.joints)):
        raise ValueError("invalid tactile hand layout or limits")
    return robot


@dataclass
class Capture:
    rgb: np.ndarray
    frame_pts_s: np.ndarray
    time_s: np.ndarray
    q_ref: np.ndarray
    error_m: np.ndarray
    weight: np.ndarray
    anchors_m: np.ndarray
    human_load_rel: np.ndarray
    center_m: np.ndarray
    half_m: np.ndarray


def dense_prior(arrays, shape):
    """Fuse externally estimated UV pressure and vertex loads in a registered layout."""
    keys = {"uv_rel", "vertex_uv", "vertex_contact", "vertex_force_rel", "vertex_to_marker"}
    if not keys.intersection(arrays):
        return arrays.get("load_rel")
    if not keys.issubset(arrays) or "load_rel" in arrays:
        raise ValueError("supply either a complete dense prior or load_rel")
    uv = arrays["uv_rel"]
    coords = arrays["vertex_uv"]
    mapping = arrays["vertex_to_marker"]
    probability = arrays["vertex_contact"]
    force = np.linalg.norm(arrays["vertex_force_rel"], axis=-1)
    if (uv.ndim != 3 or uv.shape[0] != shape[0] or min(uv.shape[1:]) < 2
            or mapping.ndim != 1 or not np.issubdtype(mapping.dtype, np.integer)
            or coords.shape != (len(mapping), 2) or probability.shape != (shape[0], len(mapping))
            or arrays["vertex_force_rel"].shape != (*probability.shape, 3)
            or np.any(mapping < -1) or np.any(mapping >= shape[1])
            or not all(np.all((x >= 0) & (x <= 1.00001)) for x in [probability, coords, uv, force])):
        raise ValueError("invalid UV or vertex layout")
    u, v = np.rint(coords*(np.array(uv.shape[1:][::-1])-1)).astype(int).T
    importance = probability*(uv[:, v, u]+force)/2
    result = np.empty(shape)
    for index in range(shape[1]):
        if not np.any(mapping == index):
            raise ValueError("every marker needs mapped surface evidence")
        result[:, index] = importance[:, mapping == index].max(1)
    return result.clip(0, 1)


def register(robot, video, mocap, count=300):
    """Mocap clock in seconds relative to the first exposure. Markers map to named pads."""
    pts, rgb = read_video(video, count)
    with np.load(mocap, allow_pickle=False) as src:
        a = dict(src)
    t = a["time_s"].astype(float)
    names = list(a["pad_names"])
    lookup = {p.name: p.pad_id for p in robot.pads}
    if not names or len(names) != len(set(names)) or set(names) - set(lookup):
        raise ValueError("need unique pad names matching the URDF")
    ix = np.array([lookup[k] for k in names])
    shape = (len(t), len(ix))
    poses, markers, valid = a["mocap_from_object"], a["markers_m"], a["confidence"]
    center, half, q = a["center_m"], a["half_m"], a["q0"].astype(float)
    load = dense_prior(a, shape)
    if (t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0)
            or markers.shape != (*shape, 3) or valid.shape != shape or poses.shape != (len(t), 4, 4)
            or center.shape != (3,) or half.shape != (3,) or np.any(half <= 0)
            or q.shape != (robot.num_dof,) or (q < robot.q_min).any() or (q > robot.q_max).any()
            or not all(np.isfinite(x).all() for x in [markers, valid, poses, t, center, half, q])
            or np.any((valid < 0) | (valid > 1))
            or (load is not None and (load.shape != shape or not np.all((0 <= load) & (load <= 1))))):
        raise ValueError("invalid mocap arrays, confidence, load, or initial pose")
    r = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1]) or not np.allclose(np.linalg.det(r), 1, atol=1e-4)
            or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-4)):
        raise ValueError("mocap_from_object must be rigid")
    # Dropout or excessive latency cannot become an unobserved zero-force label.
    start = max(0., t[0])
    clock = np.arange(start, min(pts[-1]-pts[0], t[-1])+1e-8, 1/FPS)
    if len(clock) < 6:
        raise ValueError("insufficient synchronized video and motion")
    f = np.searchsorted(pts-pts[0], clock+1e-8, side="right")-1
    if np.max(clock-(pts[f]-pts[0])) > .055:
        raise ValueError("stale exposure")
    hi = np.searchsorted(t, clock).clip(1, len(t)-1)
    lo = hi-1
    if np.max(t[hi]-t[lo]) > .055:
        raise ValueError("mocap dropout")
    alpha = (clock-t[lo])/(t[hi]-t[lo])

    def interp(x):
        w = alpha.reshape((-1,)+(1,)*(x.ndim-1))
        return x[lo]*(1-w)+x[hi]*w

    rot = Slerp(t, Rotation.from_matrix(r))(clock.clip(t[0], t[-1])).as_matrix()
    position = interp(markers)
    local = np.einsum("tpi,tij->tpj", position-interp(poses[:, None, :3, 3]), rot)
    surface = np.clip(local, -half, half)
    inside = np.all(abs(local) <= half, axis=-1)
    i, j = np.where(inside)
    k = np.argmin(half-abs(local[i, j]), axis=-1)
    surface[i, j, k] = np.where(local[i, j, k] >= 0, 1., -1.)*half[k]
    gap = np.linalg.norm(surface-local, axis=-1)
    # Relative salience from proximity if no registered UV/3D estimate is supplied.
    relative = np.exp(-gap/.004) if load is None else interp(load)
    confidence = np.minimum(valid[lo], valid[hi])
    contact = relative * np.maximum(0., 1-gap/.012)
    # Map offsets to the object's initial axes. Preserve subsequent object motion.
    initial_origin = interp(poses[:, :3, 3])[0]
    robot_xyz = (position-initial_origin) @ rot[0] + center
    anchor_xyz = (surface @ rot.transpose(0, 2, 1) + interp(poses[:, None, :3, 3])
                  - initial_origin) @ rot[0] + center
    goals = robot_xyz + contact[..., None]*(anchor_xyz-robot_xyz)
    weights = confidence*(1+3*contact)
    if (weights.sum(1) <= 0).any():
        raise ValueError("missing hand evidence")
    delta = np.array([joint.velocity/FPS for joint in robot.joints])
    path, errors = [], []
    for goal, weight in zip(goals, weights):
        scale = np.sqrt(weight[:, None])/.003

        def residual(x):
            pos = robot.pad_centers_and_jacobians_np(x)[0][ix]
            return np.r_[((pos-goal)*scale).ravel(), .2*(x-q)/delta]

        def jac(x):
            J = robot.pad_centers_and_jacobians_np(x)[2][ix]
            return np.vstack([(J*scale[..., None]).reshape(-1, len(x)), np.diag(.2/delta)])

        sol = least_squares(residual, q, jac=jac, bounds=(np.maximum(q-delta, robot.q_min),
                                                        np.minimum(q+delta, robot.q_max)))
        if not sol.success:
            raise ValueError("IK did not converge")
        q = sol.x
        err = np.linalg.norm(robot.pad_centers_and_jacobians_np(q)[0][ix]-goal, axis=-1)
        if np.sqrt(np.average(err**2, weights=weight)) > .012:
            raise ValueError("registered marker fit exceeds 12 mm RMS")
        errors.append(err)
        path.append(q)
    return Capture(rgb[f], pts[f], clock, np.array(path), np.array(errors), weights,
                   surface, relative, center, half)
