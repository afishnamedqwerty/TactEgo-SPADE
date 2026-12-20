"""Small temporal baseline with different conditioning sets for control and design."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from .fixture import HALF, HAND, HORIZON, RADIUS, ROBOT, STEPS

LEVELS = (.90, 1.10, 1.25, 1.42, 1.60, 1.80)
TICKS = (HORIZON-1)*STEPS
SIDE = 12


def command(level):
    """Single decision after a fixed gentle approach. Piecewise constant torque in Nm."""
    torque = np.full((HORIZON, 2), level * RADIUS)
    torque[0] = .16 * RADIUS
    return torque


def render(state, supported):
    """Orthographic fixture camera looking along +y, 100 mm field of view."""
    im = Image.new("RGB", (96, 96), (15, 23, 36))
    draw = ImageDraw.Draw(im)
    if supported:
        draw.rectangle((24, 65, 72, 75), fill=(100, 100, 100))
    rot = Rotation.from_quat(state[[6, 7, 8, 5]])
    corners = np.array([[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]) * HALF
    points = (rot.apply(corners) + state[2:5])[:, [0, 2]] * [960, -960] + 48
    draw.polygon(list(map(tuple, points)), fill=(211, 158, 64))
    for sign, q in zip((-1, 1), state[:2]):
        x = 48 + sign * (.0335-q)*960
        draw.rectangle((x-3, 42, x+3, 54), fill=(54, 199, 190))
    return np.asarray(im.resize((SIDE, SIDE), Image.Resampling.BOX))


def frames(trace, task):
    return np.stack([render(trace["state"][t], t < task.withdrawal)
                     for t in range(0, len(trace["state"]), STEPS)])


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def history(trace):
    # Only the two exposures and four causal samples available by tick 32.
    times = np.arange(STEPS//4, STEPS+1, STEPS//4)
    rgb = trace["rgb"][[0, 0, 0, 1]].reshape(4, -1)/255
    q = trace["state"][times]
    return tensor(np.c_[q[:, :2]*1000, q[:, 9:11]*10, trace["pressure_pa"][times-1]/14000,
                        trace["shaft_nm"][times-1]*50, rgb])


def context(task):
    """Privileged scenario parameters for proposal search only."""
    s = task.scene
    return tensor([s.mass_kg/.12, s.friction/.5, s.com_x_m/.01,
                   s.external_torque_y_nm/.01, (task.withdrawal-2*STEPS)/8])


class Actor(nn.Module):
    """Categorical distribution over a finite library of open-loop torque chunks."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(14 + SIDE*SIDE*3, 24, batch_first=True)
        self.head = nn.Linear(24, len(LEVELS))
        # Cue means 'try more squeeze'. It conveys no scene ID or optimal command.
        self.register_buffer("cue", torch.linspace(-2., 2., len(LEVELS)))

    def forward(self, obs, hint=False):
        state = self.encoder(obs)[0][:, -1]
        return self.head(state) + self.cue * float(hint)


# Per-tick SI output layout. Scale groups independently before likelihood training.
SCALES = {
    "q_m": [.001]*2, "qd_m_s": [.1]*2, "shaft_nm": [.02]*2, "effort_n": [2.]*2,
    "pressure_pa": [HAND.pressure_limit_pa]*8, "vertex_force_n": [.5]*48,
    "object_pose": [.01]*3 + [1.]*4, "object_velocity": [.5]*3 + [10.]*3,
    "hand_wrench": [2.]*3 + [.02]*3,
}
WIDTH = sum(map(len, SCALES.values()))


def targets(trace):
    # Mechanics are interval quantities. State targets are right endpoints.
    q = trace["state"][STEPS+1:]
    return tensor(np.c_[q[:, :2], q[:, 9:11], trace["shaft_nm"][STEPS:],
                        trace["effort_n"][STEPS:], trace["pressure_pa"][STEPS:],
                        trace["vertex_force_n"][STEPS:].reshape(TICKS, -1),
                        q[:, 2:9], q[:, 11:17], trace["hand_wrench"][STEPS:]])


class Forecast(nn.Module):
    """Action-clamped GRU dynamics. Diagonal Gaussian baseline and Bernoulli events."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(14 + SIDE*SIDE*3, 48, batch_first=True)
        self.step = nn.GRU(2 + 5 + 2, 48, batch_first=True)
        self.fields = nn.Linear(48, WIDTH*2)
        self.occupancy = nn.Linear(48, 16)
        self.outcome = nn.Linear(48, 1)
        self.vision = nn.Linear(48, SIDE*SIDE*3)
        self.correspondence = nn.Linear(48, 64)
        self.register_buffer("area", tensor(ROBOT.taxels.areas))
        self.register_buffer("scale", tensor(sum(SCALES.values(), [])))

    def forward(self, obs, accepted_nm, scene):
        if accepted_nm.shape != (len(obs), HORIZON-1, 2):
            raise ValueError("supply the five future torque pairs")
        tick = torch.arange(TICKS, device=obs.device)
        clock = torch.stack((tick/TICKS, (tick % STEPS)/STEPS), -1)
        x = torch.cat([accepted_nm.repeat_interleave(STEPS, dim=1)*50,
                       scene[:, None].expand(-1, TICKS, -1),
                       clock.expand(len(obs), -1, -1)], dim=-1)
        z = self.step(x, self.encoder(obs)[1])[0]
        mean, log_std = self.fields(z).chunk(2, -1)
        rgb = self.vision(z[:, STEPS-1::STEPS]).sigmoid()
        return dict(mean=mean, log_std=log_std.clamp(-3, 2), occupancy=self.occupancy(z),
                    links=self.correspondence(z).unflatten(-1, (8, 8)),
                    success=self.outcome(z[:, -1]).squeeze(-1), rgb=rgb)

    def loss(self, out, y, success, rgb, graph):
        err = y/self.scale - out["mean"]
        log_std = out["log_std"]
        nll = .5*(err*torch.exp(-log_std)).square() + log_std
        groups = nll.split([len(v) for v in SCALES.values()], -1)
        vertex = y[..., 16:64].reshape(*y.shape[:2], 16, 3)
        occupied = (vertex.norm(dim=-1) > 1e-5).float()
        return (sum(g.mean() for g in groups)/len(groups)
                + F.binary_cross_entropy_with_logits(out["occupancy"], occupied)
                + F.binary_cross_entropy_with_logits(out["success"], success)
                + F.mse_loss(out["rgb"], rgb)
                - .2*(graph*F.log_softmax(out["links"], -1)).sum()/graph.sum().clamp_min(1e-8))

    def decode(self, out, sample=False):
        x = out["mean"]
        if sample:
            x = x + torch.randn_like(x)*out["log_std"].exp()
        parts = (x*self.scale).split([len(v) for v in SCALES.values()], dim=-1)
        fields = dict(zip(SCALES, parts))
        fields["vertex_force_n"] = fields["vertex_force_n"].unflatten(-1, (16, 3))
        fields["pressure_pa"] = fields["pressure_pa"].clamp_min(0)
        pose = fields["object_pose"]
        fields["object_pose"] = torch.cat([pose[..., :3], F.normalize(pose[..., 3:], dim=-1)], -1)
        # Marginalize to the predicted normal force on each pad vertex by construction.
        fields["contact_graph_n"] = ((fields["pressure_pa"]*self.area)[..., None]
                                      * out["links"].softmax(-1))
        return dict(**fields, occupancy_probability=out["occupancy"].sigmoid(),
                    success_probability=out["success"].sigmoid(),
                    rgb=out["rgb"].unflatten(-1, (SIDE, SIDE, 3)))
