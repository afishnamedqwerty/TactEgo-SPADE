"""Independent resolution and constant-action controls for the two-pad pilot.

Run from the project root with the continual extra installed. The common event time
is exactly 1/15 s. Replay the compiled scene in a fresh native simulation per draw.
"""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from contact_task_designer import Scene, proposals
from tactile_spade.continual.fixture import HAND, HORIZON, contacts, xml
from tactile_spade.continual.models import command


def check(scene, level, substeps):
    model = mj.MjModel.from_xml_string(xml(scene))
    model.opt.timestep = 1/(30*substeps)
    data = mj.MjData(model)
    peak = displacement = angle = 0.
    drive_limit = False
    for k, cmd in enumerate(command(level).repeat(substeps, axis=0)):
        data.ctrl[:] = cmd
        if k == 2*substeps:
            data.mocap_pos[0, 2] = -1.
            data.xfrc_applied[3, 4] = scene.external_torque_y_nm
        mj.mj_step(model, data)
        forces = np.zeros(2)
        for partner, *load in contacts(model, data)[2]:
            if partner < 2:
                forces[partner] += load[-1]
        peak = max(peak, float(forces.max()/HAND.patch_area_m2))
        if (min(data.qpos[:2]) < -.003 or max(data.qpos[:2]) > .005
                or np.abs(data.qvel[:2]).max() > .5):
            drive_limit = True
        if k >= 2*substeps:
            displacement = max(displacement, float(np.linalg.norm(data.qpos[2:5])))
            angle = max(angle, float(Rotation.from_quat(data.qpos[[6, 7, 8, 5]]).magnitude()))
    if any(w.number for w in data.warning) or abs(data.time-HORIZON/30) > 1e-10:
        raise RuntimeError("invalid simulation")
    held = displacement <= .002 and angle <= .08 and peak <= HAND.pressure_limit_pa and not drive_limit
    return dict(held=held, max_displacement_m=displacement, max_rotation_rad=angle, peak_pad_mean_pa=peak)


if __name__ == "__main__":
    rows = []
    for p in proposals(.90, 7):
        for level in [1.25, 1.6]:
            metrics = {str(hz): check(Scene(**p["scene"]), level, hz//30)
                       for hz in [960, 1920, 3840]}
            rows.append(dict(scene=p["scene"], family=p["mutation"], level_n=level, rates_hz=metrics))
    Path(sys.argv[1]).write_text(json.dumps(rows, allow_nan=False, indent=2)+"\n")
