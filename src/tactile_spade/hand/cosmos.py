"""Cosmos-Predict2 flow post-training on explicit SI trajectories with clamped actions."""

from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .native import CORNERS, GOALS
from .recording import FPS, sha

SIDE = 24
WIDTH = 16*SIDE**2
HISTORY = 5


class CausalAttention:
    """Allow spatial attention within frames, block future commands and future noise."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None):
        tokens = hidden_states.shape[1]
        per_frame = (SIDE // 2)**2
        if tokens % per_frame or attention_mask is not None:
            raise ValueError("unexpected attention layout")
        frames = torch.arange(tokens, device=hidden_states.device) // per_frame
        if encoder_hidden_states is None:
            keys = frames
        else:
            # One observed touch token, then one causal command token per future frame.
            count = encoder_hidden_states.shape[1]
            keys = torch.arange(count, device=frames.device) + tokens // per_frame - count
            keys[0] = -1
        return self.processor(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                              attention_mask=frames[:, None] >= keys[None, :],
                              image_rotary_emb=image_rotary_emb)


class Adapter(nn.Module):
    """Low-rank update of a frozen attention projection."""

    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x.float())).to(x.dtype)


def layout(robot):
    count = robot.taxels.num_taxels
    # q is the servo tracking error around the known position reference.
    span = [.002 if j.joint_type == "prismatic" else .05 for j in robot.joints]
    return dict(q=span, qd=[x*20 for x in span], effort=robot.tau_max*.05,
                task_axis=[.008], wrench=[1.]*3+[.01]*3, vertex_force=[.25]*24,
                pressure=[1e5]*count, peak=[2e5]*count, taxel_force=[.5]*(3*count),
                anchor=[1.]*(3*count))


class World(nn.Module):
    """Only observed RGB prefixes reach the VAE. The command chunk is a condition."""

    def __init__(self, robot, base, device="cpu"):
        super().__init__()
        from diffusers import AutoencoderKLWan, CosmosTransformer3DModel
        self.robot = robot
        self.spec = layout(robot)
        scale = np.concatenate(list(self.spec.values()))
        if len(scale) > WIDTH:
            raise ValueError("hand exceeds the 24x24 mechanical token budget")
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.base = str(base)
        self.vae = None
        if self.base == "tiny":
            self.identity = "random-cosmos-smoke-v2"
            self.core = CosmosTransformer3DModel(
                in_channels=17, out_channels=16, num_attention_heads=2, attention_head_dim=32,
                num_layers=2, mlp_ratio=2, text_embed_dim=64, adaln_lora_dim=16,
                max_size=(64, 48, 48), concat_padding_mask=False, extra_pos_embed_type=None)
            self.visual = nn.Conv3d(3, 16, kernel_size=(1, 8, 8), stride=(1, 8, 8))
            self.sigma = 1.
        else:
            path = Path(base)
            # Use a local, authorized Diffusers snapshot. Never substitute synthetic weights.
            files = [path/folder/name for folder in ("transformer", "vae")
                     for name in ("config.json", "diffusion_pytorch_model.safetensors")]
            files.append(path/"scheduler/scheduler_config.json")
            if not all(f.is_file() for f in files):
                raise ValueError("incomplete local Predict2 snapshot")
            self.identity = [sha(f) for f in files]
            cfg = json.loads(files[0].read_text())
            if (cfg.get("in_channels") != 17 or cfg.get("out_channels") != 16
                    or cfg.get("patch_size") != [1, 2, 2]):
                raise ValueError("expected Predict2 Video2World 16-channel VAE plus condition mask")
            self.sigma = float(json.loads(files[-1].read_text()).get("sigma_data", 1.))
            dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
            opts = dict(local_files_only=True, torch_dtype=dtype, use_safetensors=True)
            self.vae = AutoencoderKLWan.from_pretrained(path/"vae", **opts).requires_grad_(False).eval()
            self.core = CosmosTransformer3DModel.from_pretrained(path/"transformer", **opts)
            self.core.requires_grad_(False)
            self.core.enable_gradient_checkpointing()
            for block in self.core.transformer_blocks:
                for attn in (block.attn1, block.attn2):
                    attn.to_q = Adapter(attn.to_q)
                    attn.to_v = Adapter(attn.to_v)
            self.core.proj_out.requires_grad_(True)
        # Diffusers' automatic padding mask resizes with torchvision. Our input has
        # fixed dimensions, so concatenate the identical all-zero plane directly.
        self.padding = self.core.config.concat_padding_mask
        self.core.register_to_config(concat_padding_mask=False)
        dim = self.core.config.text_embed_dim
        self.motion = nn.GRU(3*robot.num_dof+14+16, 128, batch_first=True)
        self.control = nn.Linear(128, dim)
        self.center = nn.Linear(128, len(scale))
        self.contact = nn.Linear(128, robot.taxels.num_taxels)
        nn.init.constant_(self.contact.bias, -3.)
        self.register_buffer("motion_scale", torch.tensor(
            [.01 if j.joint_type == "prismatic" else .2 for j in robot.joints]))
        self.skin = nn.Linear(robot.taxels.num_taxels, dim)
        self.version = 2
        self.to(device)

    def enable_feedback(self):
        """Upgrade a legacy fit before creating the optimizer."""
        if self.version == 3:
            return
        if tuple(self.core.config.patch_size) != (1, 2, 2):
            raise ValueError("expected frame-local Predict2 patches")
        for block in self.core.transformer_blocks:
            for attention in (block.attn1, block.attn2):
                attention.set_processor(CausalAttention(attention.processor))
        self.sense = nn.GRU(self.skin.out_features + self.robot.num_dof + 1, 128).to(self.device)
        self.disturbance = nn.Linear(1, 128, bias=False).to(self.device)
        self.version = 3

    @property
    def device(self):
        return self.scale.device

    def tensor(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device, dtype=torch.float32)

    def prepare(self, cap, scene, data, start, horizon):
        if start < HISTORY-1 or start+horizon > len(data["action"]) or horizon < 1:
            raise ValueError("invalid causal window")
        rgb = self.tensor(cap.rgb[start-HISTORY+1:start+1]).permute(3, 0, 1, 2)[None]/127.5-1
        if self.vae is None:
            video = self.visual(rgb)
        else:
            with torch.no_grad():
                self.vae.eval()
                code = self.vae.encode(rgb.to(self.vae.dtype)).latent_dist.mode().float()
                mean = self.tensor(self.vae.config.latents_mean)[None, :, None, None, None]
                std = self.tensor(self.vae.config.latents_std)[None, :, None, None, None]
                video = (code-mean)/std*self.sigma
        if video.shape[-2:] != (SIDE, SIDE) or video.shape[1] != 16:
            raise ValueError("unexpected visual tokenizer dimensions")
        task = np.eye(len(GOALS))[GOALS.index(scene.task)]
        pars = np.r_[task, scene.stiffness/100, scene.friction, scene.gap_m*100,
                     cap.center_m*5, cap.half_m*50, data["task_axis"][start-1, 0]*10]
        q0 = self.tensor(data["q"][start-1])
        u = self.tensor(data["action"][start:start+horizon])
        du = torch.diff(u, dim=0, prepend=self.tensor(data["action"][start-1:start]))
        context = self.tensor(np.c_[np.tile(pars, (horizon, 1)), np.arange(horizon)/horizon])
        visual = video.mean((2, 3, 4)).expand(horizon, -1)
        commands = torch.cat([(u-q0)/self.motion_scale, du*5/self.motion_scale,
                              q0.expand(horizon, -1), context, visual], -1)
        if self.version == 3:
            past = slice(max(0, start-HISTORY), start)
            valid = self.tensor(data.get("touch_valid", np.ones(start))[past]).reshape(-1, 1)
            tactile = self.tensor(data.get("observed_pressure", data["pressure"])[past]) / 1e5
            touch = self.skin(torch.where(valid.bool(), tactile, 0.))
            vel = self.tensor(data["qd"][past]) / (FPS * self.motion_scale)
            state = self.sense(torch.cat([touch, vel, valid], dim=1))[1]
            code = self.motion(commands, state)[0]
            load = self.tensor(data.get("external", np.zeros(start+horizon))[start:start+horizon])
            if load.shape != (horizon,):
                raise ValueError("missing future external command schedule")
            code = code + self.disturbance(load[:, None] / (.04 if scene.task == "turn" else 1.))
            touch = touch[-1:]
        else:
            code = self.motion(commands)[0]
            touch = self.skin(self.tensor(data["pressure"][start-1:start])/1e5)
        cond = torch.cat((touch, self.control(code)), dim=0)
        return video, cond[None], self.center(code), self.contact(code), u, .04 if scene.task == "turn" else 1.

    def pack(self, data, start, horizon, axis_scale):
        arrays = [data[key][start:start+horizon].reshape(horizon, -1) for key in self.spec]
        arrays[3] = arrays[3]*axis_scale
        arrays[0] = arrays[0]-data["action"][start:start+horizon]
        x = self.tensor(np.concatenate(arrays, axis=1))/self.scale
        return F.pad(x, (0, WIDTH-x.shape[1])).reshape(1, horizon, 16, SIDE, SIDE).transpose(1, 2)

    def velocity(self, history, x, t):
        video, cond = history[:2]
        b, _, h, _, _ = x.shape
        z = torch.cat([video, x], 2)
        mask = torch.zeros_like(z[:, :1])
        mask[:, :, :-h] = 1
        steps = t.expand(b, 1, z.size(2), 1, 1).clone()
        steps[:, :, :-h] = 1e-4
        dtype = self.core.patch_embed.proj.weight.dtype
        z = torch.cat([z, mask], 1)
        if self.padding:
            z = torch.cat([z, torch.zeros_like(mask)], 1)
        out = self.core(z.to(dtype), steps.to(dtype), cond.to(dtype), fps=FPS).sample
        # Gaussian conditional path with a learned residual. Under the reference
        # distribution x0 ~ N(mu, .15^2 I) the first two terms are the exact flow.
        mu = F.pad(history[2], (0, WIDTH-len(self.scale))).reshape(1, h, 16, SIDE, SIDE).transpose(1, 2)
        variance = .15**2
        a = (t-(1-t)*variance)/(t*t+(1-t)**2*variance)
        return a*(x-(1-t)*mu)-mu + out[:, :, -h:].float()

    def loss(self, history, data, start, horizon):
        x = self.pack(data, start, horizon, history[5])
        noise = torch.randn_like(x)
        t = torch.rand((), device=self.device)
        pred = self.velocity(history, x.lerp(noise, t), t)
        err = (pred - (noise-x)).square().transpose(1, 2).flatten(2)[..., :len(self.scale)]
        truth = x.transpose(1, 2).flatten(2)[..., :len(self.scale)]
        err = err + (history[2]-truth).square()
        parts = err.split([len(v) for v in self.spec.values()], dim=-1)
        active = self.tensor(data["pressure"][start:start+horizon] > 0)[None]
        terms = []
        for key, value in zip(self.spec, parts):
            if key in ("pressure", "peak", "anchor", "taxel_force"):
                weight = active.repeat_interleave(value.size(-1)//active.size(-1), -1)
                if key != "anchor":
                    weight = weight+.005
                terms.append((value*weight).sum()/weight.sum().clamp_min(1))
            else:
                terms.append(value.mean())
        # Balance empty skin and the small set of loaded vertices per window.
        logit = history[3][None]
        positive = (F.softplus(-logit)*active).sum()/active.sum().clamp_min(1)
        negative = (F.softplus(logit)*(1-active)).sum()/(1-active).sum().clamp_min(1)
        loss = torch.stack(terms).mean()+.25*(positive+negative)
        if self.version == 3:
            # Every contact, including those outside tactile coverage, enters the vertices.
            means = dict(zip(self.spec, (history[2]*self.scale).split(
                [len(v) for v in self.spec.values()], dim=-1)))
            net = means["vertex_force"].reshape(horizon, 8, 3).sum(1)
            loss = loss + .1*F.smooth_l1_loss(net, means["wrench"][:, :3])
        return loss

    @torch.no_grad()
    def sample(self, history, horizon, steps=8, seed=0):
        if steps < 1:
            raise ValueError("positive integration budget required")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(1, 16, horizon, SIDE, SIDE, device=self.device, generator=rng)
        for k in range(steps, 0, -1):
            x -= self.velocity(history, x, x.new_tensor(k/steps))/steps
        fields = x.transpose(1, 2).flatten(2)[0, :, :len(self.scale)]*self.scale
        if not fields.isfinite().all():
            raise ValueError("nonfinite forecast")
        parts = fields.split([len(v) for v in self.spec.values()], dim=-1)
        result = {k: v.cpu().numpy() for k, v in zip(self.spec, parts)}
        result["task_axis"] /= history[5]
        result["q"] += history[4].cpu().numpy()
        result["contact_score"] = history[3].sigmoid().cpu().numpy()
        occupied = result["contact_score"] >= .5
        for key in ("pressure", "peak"):
            result[key] = result[key].clip(min=0)*occupied
        result["peak"] = np.maximum(result["pressure"], result["peak"])
        for key in ("anchor", "taxel_force", "vertex_force"):
            result[key] = result[key].reshape(horizon, -1, 3)
        result["taxel_force"] *= occupied[..., None]
        coord = result["anchor"] = result["anchor"].clip(-1, 1)*occupied[..., None]
        weights = ((1+CORNERS*coord[:, :, None])/2).prod(-1)
        result["graph_n"] = weights*(self.robot.taxels.areas*result["pressure"])[..., None]
        return result

    def save(self, path):
        trainable = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        torch.save(dict(version=self.version, base=self.identity, urdf=self.robot.urdf_hash, params=trainable), path)

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["version"] not in (2, 3) or state["version"] < self.version or state["base"] != self.identity or state["urdf"] != self.robot.urdf_hash):
            raise ValueError("checkpoint base or embodiment mismatch")
        if state["version"] == 3:
            self.enable_feedback()
        keys = {k for k, v in self.named_parameters() if v.requires_grad}
        if keys != state["params"].keys():
            raise ValueError("incomplete adapter")
        self.load_state_dict(state["params"], strict=False)
