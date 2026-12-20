"""Read-only export worker for completed physical trials. No second dynamics integration for images."""

import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .corpus import targets, write
from .native import SUB, Scene
from .programs import ACTIONS, Episode, Program, Sensor
from .recording import FPS, sha


def render(xml, q, camera_path):
    """Render the exact accepted states at command endpoints from a calibrated optical camera."""
    with np.load(camera_path, allow_pickle=False) as camera:
        poses, times = camera["world_from_camera"], camera["time_s"]
        fovy = float(camera["vertical_fov_deg"].item())
    if (not 1 <= fovy <= 175 or poses.shape != (len(q), 4, 4)
            or times.shape != (len(q),) or not np.isfinite(poses).all()
            or not np.allclose(times, np.arange(1, len(q)+1)/FPS, atol=1e-6, rtol=0)
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])):
        raise ValueError("expected aligned command-end optical poses")
    rotations = poses[:, :3, :3]
    if (not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rotations), 1, atol=1e-5)):
        raise ValueError("invalid optical rotation")
    # MJCF cameras look along -Z with Y up. Input optical axes use +Z and Y down.
    quats = Rotation.from_matrix(rotations @ np.diag([1, -1, -1])).as_quat()
    source = ET.fromstring(xml)
    ET.SubElement(source.find("worldbody"), "camera", name="ego", fovy=str(fovy))
    model = mj.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))
    state = mj.MjData(model)
    frames, depths, segments = [], [], []
    with mj.Renderer(model, height=192, width=192) as renderer:
        for pose, quat, position in zip(poses, quats, q):
            model.cam_pos[0] = pose[:3, 3]
            model.cam_quat[0] = np.roll(quat, 1)
            state.qpos[:] = position
            mj.mj_forward(model, state)
            renderer.update_scene(state, camera="ego")
            frames.append(renderer.render().copy())
            renderer.enable_depth_rendering()
            depths.append(renderer.render().copy())
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            segments.append(renderer.render().copy())
            renderer.disable_segmentation_rendering()
    masks = np.asarray(segments)
    visible = (masks[..., 0] == model.geom("contact_object").id) & (masks[..., 1] == int(mj.mjtObj.mjOBJ_GEOM))
    if not visible.any() or not np.isfinite(depths).all():
        raise ValueError("camera has no verified object pixels or invalid depth")
    return dict(rgb=np.asarray(frames), depth_m=np.asarray(depths), segmentation=masks,
                world_from_camera=poses, time_s=times, vertical_fov_deg=fovy)


def export(session, design_dir, iteration, slot, path_index, out, camera=None):
    """Reconstruct a branch using its original commands, verify the ledger, then publish."""
    cfg = json.loads((design_dir/"manifest.json").read_text())["config"]
    if (cfg["capture"] != session.info["capture"] or cfg["urdf"] != session.robot.urdf_hash
            or cfg["engine"] != mj.__version__ or slot not in (0, 1) or path_index not in range(6)):
        raise ValueError("invalid replay identity")
    root = design_dir/f"round-{iteration}"
    record = json.loads((root/"round.json").read_text())
    original = record["primary"][slot]
    params = original["program"]
    program = Program(Scene(**params["scene"]), params["release"], params["pulse_n"])
    if record["iteration"] != iteration or record["candidates"][record["selected"]]["programs"][slot] != params:
        raise ValueError("mismatched proposal and execution")
    env = Episode(session, program, Sensor(**cfg["sensor"]))
    a, b = ACTIONS[path_index]
    leaf = env.finish((a, b))
    keys = ["probe", f"first-{a}", f"end-{a}-{b}"]
    files = [f for f in original["files"] if f["edge"] in keys]
    if len(files) != len(leaf.segments):
        raise ValueError("missing branch data")
    for segment, entry in zip(leaf.segments, files):
        path = root/entry["path"]
        if path.resolve().parent != root.resolve() or sha(path) != entry["sha256"]:
            raise ValueError("changed branch file")
        with np.load(path, allow_pickle=False) as stored:
            if (stored["xml"].item() != leaf.xml or stored["capture"].item() != cfg["capture"]
                    or stored["urdf"].item() != cfg["urdf"]):
                raise ValueError("solver identity mismatch")
            for field, value in segment.items():
                if not np.array_equal(stored[field], value):
                    raise ValueError(f"failed native reproduction of {field}")
    expected = next(item for item in original["outcomes"] if item["actions"] == [a, b])
    if expected != dict(actions=[a, b], **env.scores[a, b]):
        raise ValueError("inconsistent verdict")
    trace = leaf.trace()
    fields = targets(session.robot, session.capture, trace)
    fields["observed_pressure"], fields["valid_taxels"] = env.sensor.history(leaf)
    time_s = trace["time_s"][SUB::SUB]
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/"trajectory.npz", **fields, time_s=time_s, contacts=trace["contacts"])
    parent = sha(out/"trajectory.npz")
    visual = None
    if camera is not None:
        images = render(leaf.xml, trace["q"][SUB::SUB], camera)
        np.savez_compressed(out/"views.npz", **images, parent=parent)
        visual = dict(camera=sha(camera), views=sha(out/"views.npz"))
    manifest = dict(trajectory=parent, capture=cfg["capture"], urdf=cfg["urdf"],
                    source=sha(root/"round.json"), edges=files, scene=params, sensor=cfg["sensor"],
                    iteration=iteration, slot=slot, outcome=expected, visual=visual,
                    physics_hz=FPS*SUB, commands=len(time_s), hardware_eligible=False)
    write(out/"manifest.json", manifest)
    return manifest
