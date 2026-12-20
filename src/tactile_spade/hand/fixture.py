"""Synthetic registered file fixture. No claims of recorded human measurements."""

import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .recording import FPS, SIZE


def example(robot, root):
    """Produce a real video container and matching 120 Hz markers for an offline test."""
    root.mkdir(exist_ok=False, parents=True)
    q0 = np.clip(np.zeros(robot.num_dof), robot.q_min, robot.q_max)
    finger = [p.name for p in robot.pads].index("index_tip_pad")
    initial = robot.pad_centers_and_jacobians_np(q0)[0]
    half = np.array([.008, .009, .009])
    center = initial[finger] + [.015, 0, 0]
    seconds = np.arange(97)/120
    distance = np.interp(seconds, [0, .14, .38, .8], [0, 0, .018, .018])
    poses = np.repeat(np.eye(4)[None], len(seconds), axis=0)
    poses[:, :3, 3] = center
    poses[:, 0, 3] += np.maximum(0, distance-.007)
    markers = np.tile(initial, (len(seconds), 1, 1))
    markers[:, :, 0] += distance[:, None]
    load = np.zeros(markers.shape[:2])
    load[:, finger] = np.clip((distance-.006)*300, 0, 1)
    np.savez(root/"markers.npz", time_s=seconds, markers_m=markers, confidence=np.ones_like(load),
             load_rel=load, mocap_from_object=poses, pad_names=[p.name for p in robot.pads],
             center_m=center, half_m=half, q0=q0)
    video = []
    for points, transform in zip(markers[::4], poses[::4]):
        image = Image.new("RGB", (SIZE, SIZE), (25, 34, 45))
        draw = ImageDraw.Draw(image)
        x = transform[0, 3]*950+45
        draw.rectangle((x-8, 24, x+8, 42), fill=(221, 146, 50))
        for p in points:
            u, v = p[0]*950+45, 170-p[2]*600
            draw.ellipse((u-4, v-4, u+4, v+4), fill=(60, 193, 170))
        video.append(image.tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{SIZE}x{SIZE}", "-r", str(FPS), "-i", "-", "-c:v", "ffv1", str(root/"ego.mkv")],
                   input=b"".join(video), check=True)
